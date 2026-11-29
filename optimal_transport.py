import math
import numpy as np 
from scipy import interpolate
import torch
from pykeops.torch import LazyTensor
from tqdm import tqdm

# Data type for the GPU or CPU (it works on both)
use_cuda = torch.cuda.is_available()
dtype = torch.float32 if use_cuda else torch.float32
device = "cuda" if use_cuda else "cpu"

# This function compute support points of source and target images
def extract_support(source, target, X, Y):
    X_ravel, Y_ravel = np.ravel(X), np.ravel(Y)
    source_ravel = np.ravel(source)
    target_ravel = np.ravel(target)
    #Delete points except for support of velocity
    ind_s = []
    ind_t = []
    for i in range(len(source_ravel)):
        if source_ravel[i] == 0:
            ind_s.append(True)
        else:
            ind_s.append(False)
        if target_ravel[i] == 0:
            ind_t.append(True)
        else:
            ind_t.append(False)
    x_num = np.vstack((np.delete(X_ravel, ind_s, 0), np.delete(Y_ravel, ind_s, 0))).T
    y_num = np.vstack((np.delete(X_ravel, ind_t, 0), np.delete(Y_ravel, ind_t, 0))).T
    return x_num, y_num
    
# This function compute cost matrix as LazyTensor
def cost_matrix(x_tensor, y_tensor):
    N, M = len(x_tensor[:,0]), len(y_tensor[:,0])
    #x_tensor = torch.from_numpy(x_num.astype(np.float32)).clone().to(device).contiguous()
    #y_tensor = torch.from_numpy(y_num.astype(np.float32)).clone().to(device).contiguous()
    
    a = torch.ones(len(x_tensor[:,0]), device=device)
    a /= a.sum() # weight
    b = torch.ones(len(y_tensor[:,0]), device=device)
    b /= b.sum() # weights
    
    # Create the transport cost C(x,y) = |x-y|^2 as a LazyTensor
    x_i = LazyTensor(x_tensor.view(N, 1, 2))  # (N, 1, D)
    y_j = LazyTensor(y_tensor.view(1, M, 2))  # (1, M, D)
    C_xy = ((y_j - x_i) ** 2).sum(-1) # (N,M)-LazyTensor symbolic cost matrix
    return a, b, C_xy

# This function computes a sequence of decreasing scales
def annealing_schedule(n_iter, eps=0.01, p=2, device=device, dtype=dtype):
    # We start from 4 (> diameter of the unit cube) and decrease to the sampling length:
    #log_scales = torch.linspace(np.log(4), 1/p*np.log(eps), n_iter, device=device, dtype=dtype)
    log_scales = torch.linspace(np.log(2.0), np.log(eps), n_iter, device=device, dtype=dtype)
    scales = log_scales.exp()
    # To be on the safe side, we add a few extra iterations at the end:
    #scales = torch.cat((scales, eps ** (1/p) * torch.ones(10,device=device,dtype=dtype)))
    scales = torch.cat((scales, eps * torch.ones(10,device=device,dtype=dtype)))
    return scales

# This function computes the optimal transport plan using the Sinkhorn algorithm. 
def ot_plan(C_xy, n_iter, eps, a=None, b=None, show_progress=False, **kwargs):
    N, M = C_xy.shape
    if a is None:
        a = torch.ones(N,device=scales.device,dtype=scales.dtype)/N
    if b is None:
        b = torch.ones(M,device=scales.device,dtype=scales.dtype)/M
        
    # Dual potentials, (N,) and (M,):
    f_x, g_y = torch.zeros_like(a), torch.zeros_like(b)
    
    # Log of the weights, (B, N) and (B, M):
    a_logs, b_logs = a.log(), b.log()
    
    # Encoding as symbolic tensors:
    # Dual potentials:
    f_i = LazyTensor(f_x.view(N, 1, 1))  # (N, 1, 1)
    g_j = LazyTensor(g_y.view(1, M, 1))  # (1, M, 1)
    # Log-weights:
    log_a_i = LazyTensor(a_logs.view(N, 1, 1))  # (N, 1, 1)
    log_b_j = LazyTensor(b_logs.view(1, M, 1))  # (1, M, 1)
    
    scales = annealing_schedule(n_iter, eps)
    scales_prog = tqdm(scales) if show_progress else scales
    
    # Symmetric Sinkhorn iterations, written in the log-domain:
    for scale in scales_prog:
        eps = scale**2
        ft_x = -eps * ((g_j - C_xy) / eps + log_b_j).logsumexp(dim=1).squeeze(-1)
        gt_y = -eps * ((f_i - C_xy) / eps + log_a_i).logsumexp(dim=0).squeeze(-1)
        # Use in-place updates to keep a small memory footprint:
        f_x[:] = (f_x + ft_x) / 2
        g_y[:] = (g_y + gt_y) / 2
    Plan_ij = (log_a_i + log_b_j + (f_i + g_j - C_xy) / eps).exp()
    return Plan_ij

# This function compute velocity field using barycenteric projection map
def velocity_vector(C_xy, n_iter, eps, a, b, x_tensor, y_tensor):
    LazyPlan = ot_plan(C_xy, n_iter, eps, a, b, show_progress=True)
    
    # Set barycentric map
    coeff1 = torch.vstack((a, a)).T
    barycentric_map = 1 / coeff1 * (LazyPlan @ y_tensor)
    #V = barycentric_map - x_tensor
    Vx = (barycentric_map[:,0] - x_tensor[:,0]).cpu().numpy()
    Vy = (barycentric_map[:,1] - x_tensor[:,1]).cpu().numpy()
    return Vx, Vy

# # Set probability distributions
# source = np.flipud(plt.imread('Phase-field_OT/main2/input/' + '0000_ThCOOC.png'))
# target = np.flipud(plt.imread('Phase-field_OT/main2/input/' + '0008_ThCOOC.png'))
# source_ravel = np.ravel(source)
# target_ravel = np.ravel(target)

# Lx, Ly = 5.0, 10.0
# Nx, Ny = source.shape
# x, y = np.linspace(0.0, Lx, Nx), np.linspace(0.0, Ly, Ny)
# X, Y = np.meshgrid(y, x)
# X_ravel, Y_ravel = np.ravel(X), np.ravel(Y)

# #Delete points except for support of velocity
# ind_s = []
# ind_t = []
# for i in range(len(source_ravel)):
#     if source_ravel[i] == 0:
#         ind_s.append(True)
#     else:
#         ind_s.append(False)
#     if target_ravel[i] == 0:
#         ind_t.append(True)
#     else:
#         ind_t.append(False)
# x_num = np.vstack((np.delete(X_ravel, ind_s, 0), np.delete(Y_ravel, ind_s,0))).T
# y_num = np.vstack((np.delete(X_ravel, ind_t, 0), np.delete(Y_ravel, ind_t,0))).T

# N, M = len(x_num[:,0]), len(y_num[:,0])

# x_tensor = torch.from_numpy(x_num.astype(np.float32)).clone().to(device).contiguous()
# y_tensor = torch.from_numpy(y_num.astype(np.float32)).clone().to(device).contiguous()

# a = torch.ones(len(x_tensor[:,0]), device=device)
# a /= a.sum() # weight
# b = torch.ones(len(y_tensor[:,0]), device=device)
# b /= b.sum() # weights

# # Create the transport cost C(x,y) = |x-y|^2 as a LazyTensor
# x_i = LazyTensor(x_tensor.view(N, 1, 2))  # (N, 1, D)
# y_j = LazyTensor(y_tensor.view(1, M, 2))  # (1, M, D)
# C_xy = ((y_j - x_i) ** 2).sum(-1)  # (N,M)-LazyTensor symbolic cost matrix

# n_iter = 1000  # Number of iterations in the Sinkhorn loop
# eps = 0.0001  # Final epsilon
# scales = annealing_schedule(n_iter,eps=eps)  # Decreasing scales from epsilon large to the final epsilon
# print(scales.device)

# # Compute the optimal transport plan
# LazyPlan = ot_plan(C_xy,scales,a=a,b=b,show_progress=True)  # (N,M)-LazyTensor
# # Plan = LazyPlan @ torch.eye(M,M, device=device)  # (N,M)-Tensor

# coeff1 = torch.vstack((a, a)).T
# coeff1

# # Set barycentric map
# barycentric_map = 1 / coeff1 * (LazyPlan @ y_tensor)

# Vx = (barycentric_map[:,0] - x_tensor[:,0]).cpu().numpy()
# Vy = (barycentric_map[:,1] - x_tensor[:,1]).cpu().numpy()

# Vx_grid = interpolate.griddata(x_num, Vx, (X, Y), method = 'nearest')
# Vy_grid = interpolate.griddata(x_num, Vy, (X, Y), method = 'nearest')