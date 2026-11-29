import matplotlib.pyplot as plt
import numpy as np
from scipy import interpolate
from numba import jit


# ベクトル場を描画する
def plot_velocity(X, Y, vx, vy, figsize):
    plt.figure(figsize = figsize)
    plt.quiver(X, Y, vx, vy, np.sqrt(pow(vx, 2) + pow(vy, 2)), cmap = "jet")
    plt.colorbar()
    plt.clim(0.0, 0.1)
    plt.show()
    
# 各ベクトルのノルムの最大値を計算する
def max_velocity(vx, vy):
    return np.max(np.sqrt(vx ** 2 + vy **2))

# 二値化する
def extract_cellshape(u, thresh, maxval):
    source = (u > thresh) * maxval
    return source

# ベクトル場をグリッドに補間する
def change_velocity(Vx, Vy, t, X, Y, time_step, med):
    final_x = X + Vx
    final_y = Y + Vy
    present_x = (1.0 - t / time_step) * X +  t / time_step * final_x
    present_y = (1.0 - t / time_step) * Y +  t / time_step * final_y
    Vx_ravel = np.ravel(Vx)
    Vy_ravel = np.ravel(Vy)
    present_points = np.array([present_x.ravel(), present_y.ravel()]).T

    # Delete points except for support of velocity
    ind = []
    for i in range(len(Vx_ravel)):
        if Vx_ravel[i] * Vx_ravel[i] + Vy_ravel[i] * Vy_ravel[i] == 0:
            ind.append(True)
        else:
            ind.append(False)
    present_points = np.delete(present_points, ind, 0)
    Vx_ravel = np.delete(Vx_ravel, ind, 0)
    Vy_ravel = np.delete(Vy_ravel, ind, 0)
    
    Vx_grid = interpolate.griddata(present_points, Vx_ravel / time_step, (X, Y), method = med, fill_value=0.0)
    Vy_grid = interpolate.griddata(present_points, Vy_ravel / time_step, (X, Y), method = med, fill_value=0.0)
    
    return Vx_grid, Vy_grid

def change_velocity2(support, V, t, X, Y, time_step, med="nearest"):
    final_position = support + V
    present_position = (1.0 - t / time_step) * support +  t / time_step * final_position
    
    Vx_grid = interpolate.griddata(present_position, V[:,0] / time_step, (X, Y), method = med)
    Vy_grid = interpolate.griddata(present_position, V[:,1] / time_step, (X, Y), method = med)
    
    return Vx_grid, Vy_grid

@jit(nopython=True, cache=True)
def set_grad(u, dx, dy):
	grad_x = np.zeros_like(u)
	grad_y = np.zeros_like(u)
	N = u.shape[0]
	M = u.shape[1]
	# Interior points
	for i in range(1, N - 1):
		for j in range(1, M - 1):
			grad_x[i, j] = (u[i+1, j] - u[i-1, j]) / (2.0 * dx)
			grad_y[i, j] = (u[i, j+1] - u[i, j-1]) / (2.0 * dy)
	
	# Corner points
	grad_x[  0,   0] = grad_x[  0, M-1] = grad_x[N-1,   0] = grad_x[N-1, M-1] = 0.0
	grad_y[  0,   0] = grad_y[  0, M-1] = grad_y[N-1,   0] = grad_y[N-1, M-1] = 0.0

	# Left and right points
	for j in range(1, M - 1):
		grad_x[  0, j] = grad_x[N-1, j] = 0.0
		grad_y[  0, j] = (u[  0, j+1] - u[  0, j-1]) / (2.0 * dy)
		grad_y[N-1, j] = (u[N-1, j+1] - u[N-1, j-1]) / (2.0 * dy)

	# Top and down points
	for i in range(1, N - 1):
		grad_x[i,   0] = (u[i+1,   0] - u[i-1,   0]) / (2.0 * dx)
		grad_x[i, M-1] = (u[i+1, M-1] - u[i-1, M-1]) / (2.0 * dx)
		grad_y[i,   0] = grad_y[i, M-1] = 0.0
	return grad_x, grad_y

def set_grad_new(u, dx, dy):
    grad_x = np.zeros_like(u)
    grad_y = np.zeros_like(u)
    grad_x = (np.roll(u, -1, axis = 0) - np.roll(u, 1, axis = 0)) / (2.0 * dx)
    grad_y = (np.roll(u, -1, axis = 1) - np.roll(u, 1, axis = 1)) / (2.0 * dy)
    return grad_x, grad_y

# Aを計算する
@jit(nopython=True, cache=True)
def set_A(u, vx, vy, dx, dy, tau):
	N, M = u.shape
	grad_x = np.zeros_like(u)
	grad_y = np.zeros_like(u)
	new_A = np.zeros_like(u)
	speed = 0.0
	# Set gradient of u
	grad_x, grad_y = set_grad_new(u, dx, dy)
	
	# Set A
	for i in range(1, N-1):
		for j in range(1, M-1):
			if(grad_x[i, j] * grad_x[i, j] + grad_y[i, j] * grad_y[i, j] == 0.0):
				new_A[i, j] = 0.0

			else:
				speed = (- grad_y[i, j] * vx[i, j] - grad_x[i, j] * vy[i, j]) / np.sqrt(grad_x[i, j] * grad_x[i, j] + grad_y[i, j] * grad_y[i, j])
				new_A[i, j] = tau * np.sqrt(2.0) / 2.0 * speed
	
	return new_A

def set_A_new(u, vx, vy, dx, dy, tau):
    grad_x = np.zeros_like(u)
    grad_y = np.zeros_like(u)
    grad_x, grad_y = set_grad_new(u, dx, dy)
    return np.where(grad_x**2 + grad_y**2 > 0.0, tau / np.sqrt(2.0) * (- grad_x * vy - grad_y * vx) / np.sqrt(grad_x**2 + grad_y**2), 0.0)

#@jit(nopython=True, cache=True)
# 反応項を計算する．uは配列でも大丈夫
def func(u, tau, eps, A):
	return 1.0 / tau / eps * u * (1.0 - u) * (u - 0.5 + A)


@jit(nopython=True, cache=True)
def calc_neumann(u, u_new, D, dt, dx, dy, A, tau, eps):
	N, M = u.shape
	rx = D * dt / dx / dx
	ry = D * dt / dy / dy
	for i in range(1, N - 1):
		for j in range(1, M - 1):
			u_new[i, j] = u[i, j] + rx * (u[i-1, j] - 2.0 * u[  i,  j] + u[i+1,  j]) + ry * (u[  i, j-1] - 2.0 * u[  i,  j] + u[  i, j+1]) + dt * func(u[i, j], tau, eps, A[i, j])
	
    # Case(i=0, N-1, j = 0, M-1)
	u_new[   0,   0] = u[   0,   0] + 2.0 * ( rx * (u[   1,   0] - u[   0,   0]) + ry * (u[   0,   1] - u[   0,   0])) + dt * func(u[0,       0], tau, eps, A[0, 0])
	u_new[   0,M-1] = u[   0,M-1] + 2.0 * ( rx * (u[   1,M-1] - u[   0,M-1]) + ry * (u[   0,M-2] - u[   0,M-1])) + dt * func(u[0,    M-1], tau, eps, A[0, M-1])
	u_new[N-1,   0] = u[N-1,   0] + 2.0 * ( rx * (u[N-2,   0] - u[N-1,   0]) + ry * (u[N-1,   1] - u[N-1,   0])) + dt * func(u[N-1,    0], tau, eps, A[N-1, 0])
	u_new[N-1,M-1] = u[N-1,M-1] + 2.0 * ( rx * (u[N-2,M-1] - u[N-1,M-1]) + ry * (u[N-1,M-2] - u[N-1,M-1])) + dt * func(u[N-1, M-1], tau, eps, A[N-1,M-1])

	# Case(0 < i < N-1, j = 0 or M-1)
	for i in range(1, N-1):
		u_new[   i,   0] = u[   i,   0] + rx * (u[i-1,   0] - 2.0 * u[  i,   0] + u[i+1,   0]) + 2.0 * ry * (u[i,   1] - u[i,   0]) + dt * func(u[i, 0], tau, eps, A[i, 0])
		u_new[   i,M-1] = u[   i,M-1] + rx * (u[i-1,M-1] - 2.0 * u[  i,M-1] + u[i+1,M-1]) + 2.0 * ry * (u[i,M-2] - u[i,M-1]) + dt * func(u[i, M-1], tau, eps, A[i,M-1])

	# Case(i = 0 or N-1, 0 < j < M-1)
	for j in range(1, M-1):
		u_new[   0,   j] = u[   0,   j] + rx * 2.0 * (u[   1,   j] - u[   0,   j]) + ry * (u[   0, j-1] - 2.0 * u[   0, j] + u[   0, j+1]) + dt * func(u[0,    j], tau, eps, A[0,    j])
		u_new[N-1,   j] = u[N-1,   j] + rx * 2.0 * (u[N-2,   j] - u[N-1,   j]) + ry * (u[N-1, j-1] - 2.0 * u[N-1, j] + u[N-1, j+1]) + dt * func(u[N-1, j], tau, eps, A[N-1, j])

@jit(nopython=True, cache=True)
def calc_periodic(u, u_new, D, dt, dx, dy, A, tau, eps):
	N, M = u.shape
	rx = D * dt / dx / dx
	ry = D * dt / dy / dy
	for i in range(1, N - 1):
		for j in range(1, M - 1):
			u_new[i, j] = u[i, j] + rx * (u[i-1,  j] - 2.0 * u[  i,  j] + u[i+1,  j]) + ry * (u[  i,j-1] - 2.0 * u[  i,  j] + u[  i,j+1]) + dt * func(u[i, j], tau, eps, A[i, j])
	
    # Case(i=0, N-1, j = 0, M-1)
	u_new[  0,  0] = u[  0,  0] + rx * (u[N-1,  0] - 2.0 * u[  0,  0] + u[  1,  0]) + ry * (u[  0,M-1] - 2.0 * u[  0,  0] + u[  0,  1]) + dt * func(u[  0,  0], tau, eps, A[  0,  0])
	u_new[  0,M-1] = u[  0,M-1] + rx * (u[N-1,M-1] - 2.0 * u[  0,M-1] + u[  1,M-1]) + ry * (u[  0,M-2] - 2.0 * u[  0,M-1] + u[  0,  0]) + dt * func(u[  0,M-1], tau, eps, A[  0,M-1])
	u_new[N-1,  0] = u[N-1,  0] + rx * (u[N-2,  0] - 2.0 * u[N-1,  0] + u[  0,  0]) + ry * (u[N-1,M-1] - 2.0 * u[N-1,  0] + u[N-1,  1]) + dt * func(u[N-1,  0], tau, eps, A[N-1,  0])
	u_new[N-1,M-1] = u[N-1,M-1] + rx * (u[N-2,M-1] - 2.0 * u[N-1,M-1] + u[  0,M-1]) + ry * (u[N-1,M-2] - 2.0 * u[N-1,M-1] + u[N-1,  0]) + dt * func(u[N-1,M-1], tau, eps, A[N-1,M-1])

	# Case(0 < i < N-1, j = 0 or M-1)
	for i in range(1, N-1):
		u_new[  i,  0] = u[  i,  0] + rx * (u[i-1,  0] - 2.0 * u[  i,  0] + u[i+1,  0]) + ry * (u[  i,M-1] - 2.0 * u[  i,  0] + u[  i,  1]) + dt * func(u[i, 0], tau, eps, A[i, 0])
		u_new[  i,M-1] = u[  i,M-1] + rx * (u[i-1,M-1] - 2.0 * u[  i,M-1] + u[i+1,M-1]) + ry * (u[  i,M-2] - 2.0 * u[  i,M-1] + u[  i,  0]) + dt * func(u[i, M-1], tau, eps, A[i,M-1])

	# Case(i = 0 or N-1, 0 < j < M-1)
	for j in range(1, M-1):
		u_new[  0,  j] = u[  0,  j] + rx * (u[N-1,  j] - 2.0 * u[  0,  j] + u[  1,  j]) + ry * (u[  0,j-1] - 2.0 * u[  0,  j] + u[  0,j+1]) + dt * func(u[0,    j], tau, eps, A[0,    j])
		u_new[N-1,  j] = u[N-1,  j] + rx * (u[N-2,  j] - 2.0 * u[N-1,  j] + u[  0,  j]) + ry * (u[N-1,j-1] - 2.0 * u[N-1,  j] + u[N-1,j+1]) + dt * func(u[N-1, j], tau, eps, A[N-1, j])


#@jit(nopython=True, cache=True)
def calc_new(u, dt, rx, ry, A, tau, eps):
    return (1.0 - 2.0 * rx - 2.0 * ry) * u + rx * (np.roll(u, 1, axis=0) + np.roll(u, -1, axis=0)) + ry * (np.roll(u, 1, axis=1) + np.roll(u, -1, axis=1)) + dt * func(u, tau, eps, A) 

def calc_integ(u, dx, dy):
	return dx * dy * np.sum(u)

# ターゲットgとの相対誤差を計算する
def l1_relative_error(f, g):
    if np.sum(np.abs(f)) == 0 and np.sum(np.abs(g)) == 0:
        print("True data is 0!!")
    else:
        return np.sum(np.abs(f - g)) / (np.sum(np.abs(f)) + np.sum(np.abs(g)))
def l2_relative_error(f, g):
    if np.sum(np.abs(f)) == 0 and np.sum(np.abs(g)) == 0:
        print("True data is 0!!")
    else:
        return np.sqrt(np.sum((f - g) * (f - g))) / (np.sqrt(np.sum(f * f)) + np.sqrt(np.sum(g * g)))

# 重心を計算する
def barycenter(shape, X, Y):
    X_ravel, Y_ravel = np.ravel(X), np.ravel(Y)
    shape_ravel = np.ravel(shape)
    shape_sum = np.sum(shape_ravel)
    x_num = np.vstack((X_ravel, Y_ravel)).T
    d = x_num.shape[1]
    
    # 重心の初期化
    point = np.zeros(d)
    for k in range(d):
        point[k] = np.sum(x_num[:,k] * shape_ravel)
    return point / shape_sum

def barycenter_binary(shape, X, Y):
    X_ravel, Y_ravel = np.ravel(X), np.ravel(Y)
    shape_ravel = np.ravel(shape)
    #Delete points except for support of velocity
    ind_s = []
    for i in range(len(shape_ravel)):
        if shape_ravel[i] == 0:
            ind_s.append(True)
        else:
            ind_s.append(False)
    x_num = np.vstack((np.delete(X_ravel, ind_s, 0), np.delete(Y_ravel, ind_s, 0))).T
    
    # 重心の計算
    N, d = x_num.shape # 点の個数N, 空間次元d
    
    barycenter = np.zeros(d) # 重心の初期化
    for k in range(d):
        barycenter[k] = np.sum(x_num[:,k])
    
    return barycenter / N

# 二点間の距離を計算する
def lp_dist(x, y, p):
    if p < 1:
        print("pが1より小さいです．引数を確認して下さい．")
    else:
        sum = 0.0
        for j in range(len(x)):
            sum += (x[j] - y[j])**p
        return sum**(1.0/p)

def generate_circle_grid(grid_x, grid_y, center, radius, inner_value, outer_value):
    """
    グリッドと円の情報に基づいて、円の内部・外部を指定した数値とする配列を生成します。
    
    Parameters:
        grid_x (numpy.ndarray): グリッドのx座標。
        grid_y (numpy.ndarray): グリッドのy座標。
        center (tuple): 円の中心 (x, y)。
        radius (float): 円の半径。
        
    Returns:
        numpy.ndarray: 円の内部が1、外部が-1の2次元配列。
    """
    center_x, center_y = center
    # 距離を計算
    distances = np.sqrt((grid_x - center_x)**2 + (grid_y - center_y)**2)
    # 円の内部を1、外部を-1に分類
    return np.where(distances <= radius, inner_value, outer_value)

def generate_ellipse_grid(grid_x, grid_y, center, xaxis_length, yaxis_length, inner_value, outer_value):
    """
    グリッドと円の情報に基づいて、楕円の内部・外部を指定した数値とする配列を生成します。
    
    Parameters:
        grid_x (numpy.ndarray): グリッドのx座標。
        grid_y (numpy.ndarray): グリッドのy座標。
        center (tuple): 楕円の中心 (x, y)。
        xaxis_length(float): 楕円のx軸方向の長さ。
        yaxis_length(float): 楕円のy軸方向の長さ。
        
    Returns:
        numpy.ndarray: 円の内部が1、外部が-1の2次元配列。
    """
    center_x, center_y = center
    # 陰関数を計算
    distances = np.sqrt(((grid_x - center_x)/xaxis_length)**2 + ((grid_y - center_y)/yaxis_length)**2)
    # 楕円の内部をinner_value、外部をouter_valueに分類
    return np.where(distances <= 1.0, inner_value, outer_value)

def generate_rectangle_grid(grid_x, grid_y, center, width, height, inner_value, outer_value):
    """
    グリッドと長方形の情報に基づいて、長方形の内部・外部を指定した数値とする配列を生成します。

    Parameters:
        grid_x (numpy.ndarray): グリッドのx座標。
        grid_y (numpy.ndarray): グリッドのy座標。
        center (tuple): 長方形の中心 (x, y)。
        width (float): 長方形の幅。
        height (float): 長方形の高さ。

    Returns:
        numpy.ndarray: 長方形の内部が1、外部が-1の2次元配列。
    """
    center_x, center_y = center
    # 長方形の境界を計算
    x_min = center_x - width / 2
    x_max = center_x + width / 2
    y_min = center_y - height / 2
    y_max = center_y + height / 2

    # 各点が長方形の内部かどうかを判定
    inside = (grid_x >= x_min) & (grid_x <= x_max) & (grid_y >= y_min) & (grid_y <= y_max)
    return np.where(inside, inner_value, outer_value)