"""
Auto-generated from main2.ipynb on 2025-12-22.

Usage
-----
  python main.py
  python main.py --section phase_field_with_ot
  python main.py --section all --show

Notes
-----
- This script is a pragmatic conversion of the original notebook into a runnable Python program.
- Relative paths are resolved from the directory containing this file.
- The notebook referenced an external `utility.py` module; a compatible `utility.py` is provided.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--section", default="phase_field_with_ot",
                   choices=["phase_field_with_ot", "双方向の補間", "双方向の補間の可視化", "中間の画像データとの比較", "all"],
                   help="Which notebook section to run.")
    p.add_argument("--show", action="store_true", help="Enable interactive plotting (plt.show). Default: disabled.")
    p.add_argument("--workdir", default=None,
                   help="Working directory to resolve relative paths. Default: the directory containing main.py.")
    return p.parse_args()

def configure_matplotlib(show: bool) -> None:
    # Use a non-interactive backend by default so `python main.py` does not block.
    if not show:
        import matplotlib
        matplotlib.use("Agg", force=True)

def maybe_show() -> None:
    """Safe replacement for plt.show()."""
    try:
        import matplotlib.pyplot as plt
        plt.show()
    except Exception:
        # Never fail due to interactive plotting issues.
        return

def run_phase_field_with_ot(args):
    # Numerical libraries
    import numpy as np
    from scipy.ndimage import gaussian_filter
    # Optimal transport library
    try:
        import ot  # POT (Python Optimal Transport)
        # import ot.plot (optional; requires POT)
    except ModuleNotFoundError:
        ot = None
    # Visualization
    import matplotlib.pyplot as plt
    # Others
    import warnings
    import copy
    from tqdm import tqdm
    from utility import plot_velocity, max_velocity, change_velocity2, change_velocity, extract_cellshape, calc_integ

    warnings.filterwarnings('ignore')

    # パスの初期化
    input_path = ''
    shape_path = '../input/hl-60/1000x500/COOC/'
    #shape_path = "../input/c.elegans/768x512/COOC/"
    # ファイルを開く (読み込みモードで)
    with open(shape_path + 'shape_info.txt', 'r', encoding='utf-8') as file:
        # ファイルを行ごとに読み込む
        for line in file:
            print(line.strip())  # 各行を出力（末尾の改行を削除
            input_path = input_path + line.strip() + "/" 

    print("Input path:", input_path)        

    # 数値計算で使用する画像の選択．ここは手動で設定する．
    start = 0
    final = 15
    total = final - start + 1
    mod   = 5
    use   = int(final / mod) + 1

    print(str(start) + "番画像から" + str(final) + "番画像までを" + str(mod) + "飛ばしで選びます。")
    print("使用する画像は合計で" + str(use) + "枚です。")

    # Store image data as list of ndarrays
    img_all, img_clip = [], []

    # Input the experimental data
    for i in list(range(start, final+1)):
        img_all.append(np.flipud(plt.imread(f"../input/{input_path}" + f"{i}.png")))

    # Check the data
    for i in range(total-1):
        # Show the informations
        print("img{} shape:".format(i), img_all[i].shape, "type of image:", np.unique(img_all[i]))
    
        # Check shapes of data
        if not img_all[i].shape == img_all[i+1].shape:
            print("The sizes of {}th and {}th images vary!!".format(i, i+1))
    
        # Check if it is binary data
        if not all(np.unique(img_all[i]) == [0.0, 1.0]):
            print("The {}th data is not binary!!".format(i))
        else:
            print("データは全てバイナリです")
    
    

    # Clip data and make trajectory
    trajectory_sequence = ""
    print("{}枚中，{}枚の画像を使います".format(total, use))
    for i in range(total):
        if i % mod == 0:
            img_clip.append(img_all[i])
            print("{}番目の形状データをクリップしました".format(i))
            trajectory_sequence = trajectory_sequence + str(i) + "_"

    trajectory_sequence = str(start) + "_" + str(final) + "c" + str(mod) + "/"

    print(trajectory_sequence)

    f_th = copy.deepcopy(img_clip)

    # 共通パスの設定
    # 細胞種，画像サイズ，使用する画像の番号
    common_path = input_path + trajectory_sequence
    print(common_path)


    # Set grid
    Nx, Ny = f_th[0].shape
    if Nx==Ny:    # Lx:Ly = Nx:Ny
        Lx, Ly = 1.0, 1.0
    elif Nx < Ny: 
        Ly = 1.0  # Normalize longer length as 1
        Lx = Nx / Ny
    else:
        Lx = 1.0
        Ly = Ny / Nx
    x, y = np.linspace(0.0, Lx, Nx, dtype=np.float32), np.linspace(0.0, Ly, Ny, dtype=np.float32)
    X, Y = np.meshgrid(y, x)

    # Check
    print(Nx, Ny)
    print(Lx, Ly)
    print(X.shape, Y.shape)

    common_path

    #vel_path = "velocity/" + common_path + "method1/max=500/nearest/"
    vel_path = "velocity/" + "hl-60/1000x500/COOC/0_30c5/method1/max=500/nearest/"
    print(vel_path)

    V_list = []
    support_list = []

    for k in range(use-1):
        V_list.append(np.load(vel_path + "velocity{}.npy".format(k)))
        support_list.append(np.load(vel_path + "support{}.npy".format(k)))
    

    speed_max_list = []    # max sppeds of forward velocity

    for k in range(use-1):
        plot_velocity(support_list[k][:,0], support_list[k][:,1], V_list[k][:,0], V_list[k][:,1], (5.0*Ly,5.0*Lx))
        speed_max_list.append(max_velocity(V_list[k][:,0], V_list[k][:,1]))

    print("tau must be <", 1.0 / np.sqrt(2) / max(speed_max_list))

    r = 0.95
    tau_list = r * 1.0 / np.sqrt(2.0) / speed_max_list

    print(tau_list)

    # Parameter set
    dx = Lx / (Nx - 1)
    dy = Ly / (Ny - 1)
    w = 1.0
    eps  = w * dx   # width of interface

    r = 0.95               # 時定数上限との比
    tau  = r * (1.0 / np.sqrt(2) / max(speed_max_list))    # fixed tau
    tau_list = r * 1.0 / np.sqrt(2.0) / speed_max_list     # change tau

    D = eps / tau              # 時間刻みを変えると可視化の設定が面倒なので最初はfixed tauの方でDを決める

    # Set smoothed data
    f_filt = copy.deepcopy(f_th)
    for i in range(len(f_filt)):
        f_filt[i] = gaussian_filter(f_filt[i], sigma = 3.0)

    # time and spatial step
    T = 1.0
    dt = 0.0005
    total_count = 2000 # simulation time count per time series interval
    reduction_rate = 8 # 削減率
    file_count = int(total_count / reduction_rate) # 各区間で記録する数値データの数

    print("eps = ", eps, "dx = ", dx, "dy =", dy)
    print("D = ", D, "r = ", r)
    print("dt = ", dt, "upper bound = ", 0.25 * dx * dx / D)
    print("total time:", dt * total_count)

    for i in range(len(img_clip)):
        plt.figure(figsize = (5.0*Ly,5.0*Lx))
        plt.pcolor(X, Y, f_filt[i])
        maybe_show()
    plt.clf()
    plt.cla()
    plt.close()

    def l1_relative_error(f, g):
        if np.sum(np.abs(g)) == 0:
            print("True data is 0!!")
        else:
            return np.sum(np.abs(f - g)) / (np.sum(np.abs(f)) + np.sum(np.abs(g)))

    def l2_relative_error(f, g):
        if np.sum(np.abs(g)) == 0:
            print("True data is 0!!")
        else:
            return np.sqrt(np.sum((f - g) * (f - g))) / (np.sqrt(np.sum(f * f)) + np.sqrt(np.sum(g * g)))

    # Initial condition
    u = np.zeros((Nx, Ny), dtype = np.float64)
    u_new = np.zeros((Nx, Ny), dtype = np.float64)
    A = np.zeros((Nx, Ny), dtype = np.float64)

    # Setting of animation
    check_num = 10
    check_interval = int(total_count / check_num)
    print("total_count = ", total_count, "check_num = ", check_num, "check_interval = ", check_interval)

    # Forward direction
    u = copy.deepcopy(f_filt[0]) # ガウシアンフィルタをかけた初期細胞形状
    # Setting velocity
    ot_eps = 0.0
    #max_speed = speed_max_f[0]
    rx = D * dt / dx / dx
    ry = D * dt / dy / dy

    interp_method = "nearest"   # 速度ベクトルのグリッドへの補間方法
    tau_method = "fixed_tau"   # 時定数の扱い
    calc_method = "forward"

    drive_path = "/mnt/d/cut/"
    simulation_path = "without_sigma/"  + "eps=" + str(w) + "dx/" + "r=" + str(r) + "/"

    file_path = drive_path + common_path + simulation_path + interp_method + "/" + tau_method + "/" + calc_method + "/"
    print(file_path)

    # 数値データ保存フォルダ名表示
    print(file_path)

    import os

    # 保存フォルダ作成
    if not os.path.exists(file_path):
        os.makedirs(file_path)
        print(f"パス '{file_path}' を作成しました。")
    else:
        print(f"パス '{file_path}' は既に存在しています。")

    from utility import set_A_new, calc_new, calc_integ

    u = copy.deepcopy(f_filt[0]) # 初期細胞形状

    for k in range(use-1):
    
        # 各ベクトル場読み込み
        V = V_list[k]
        support = support_list[k]
    
        if tau_method=="change_tau":
            print("Change tau")
            tau = tau_list[k]
            print(tau)
    
        D = eps / tau
        rx = D * dt / dx / dx
        ry = D * dt / dy / dy
    
        for i in tqdm(range(total_count)):
            t = float(i * dt)
        
            # A(x,t)計算
            vx, vy = change_velocity2(support, V, t, X, Y, T, interp_method)
            A = set_A_new(u, vx, vy, dx, dy, tau)
        
            # 数値データ保存
            if(i % reduction_rate == 0):
                np.save((file_path + "ph{}.npy").format(int(i/reduction_rate) + file_count * k), u)
        
            # 途中経過表示
            if((i % check_interval) == 0):
                # Set binary data
                u_shape = extract_cellshape(u, 0.5, 1.0)
                # Showing indicators
                print("t = ", t + k * T)
                print("A_max  = ", np.max(A), "A_min = ", np.min(A))
                print("l1_error=", l1_relative_error(u_shape, f_th[k+1]), "l2_error=", l2_relative_error(u_shape, f_th[k+1]))
            
            # 次のステップ計算
            u = calc_new(u, dt, rx, ry, A, tau, eps)
        
            # 数値解が発散してないか確認
            if(np.isnan(calc_integ(u, dx, dy))==True):
                print("value go to NaN!!")
                break
    i = (use-1) * total_count
    t = i * dt
    u_shape = extract_cellshape(u, 0.5, 1.0)
    # Showing indicators
    print("t = ", t)
    print("A_max  = ", np.max(A), "A_min = ", np.min(A))
    print("l1_error=", l1_relative_error(u_shape, f_th[use-1]), "l2_error=", l2_relative_error(u_shape, f_th[use-1]))

    np.save(file_path + "ph{}".format(int(i/reduction_rate)), u)

    # 使用する数値データの場所を再確認
    print(file_path)

    # 描画のパラメータ
    figsize=(5,5)
    extent = (0.0, 1.0*Ly, 0.0, 1.0*Lx)
    tick_labelsize = 12
    title_fontsize = 16
    title_position = [0.45, 0.7]
    #title_position = [0.45, 0.75]
    shrink = Lx*0.8

    # 描画設定の調整
    fig1, ax1 = plt.subplots(figsize=figsize)
    fig2, ax2 = plt.subplots(figsize=figsize)
    ax1.tick_params(labelsize=tick_labelsize)
    ax2.tick_params(labelsize=tick_labelsize)

    # カラーバー作成
    u = np.load(file_path + "ph0.npy")
    u_shape = extract_cellshape(u, 0.5, 1.0)
    im1 = ax1.imshow(u, extent = extent, origin = "lower", cmap='jet', vmin = 0.0, vmax = 1.0)
    im2 = ax2.imshow(f_th[1] - u_shape, extent = extent, origin = "lower", cmap='jet', vmin = -1.0, vmax = 1.0)
    ax1.grid(False)
    ax2.grid(False)

    t = 0.0
    fig1.suptitle(f't = {t:.2f}', x=title_position[0], y=title_position[1], fontsize = title_fontsize)
    fig2.suptitle(f't = {t:.2f}', x=title_position[0], y=title_position[1], fontsize = title_fontsize)



    cbar1 = fig1.colorbar(im1, shrink=shrink) # 縦軸のスケールに合わせてカラーバーの長さを決める
    cbar2 = fig2.colorbar(im2, shrink=shrink)
    cbar1.ax.tick_params(labelsize=tick_labelsize)
    cbar2.ax.tick_params(labelsize=tick_labelsize)


    output_common_path = file_path[len(drive_path):]
    print(output_common_path) # 数値データの保存先からドライブの情報を削除

    # 画像を保存するパスを設定する
    fig_path = "output/" + output_common_path +  "figure/"
    print(fig_path)

    # 変数の再確認
    frame = 50 # 各区間ごとの画像ファイルの枚数(初期値を除く)
    total_frame = int((use-1)*frame) # 全ての画像ファイルの枚数(初期値を除く)
    interval = int(file_count / frame)
    print("T=", T, "dt=", dt, "file_count=", file_count, "interval=", interval, "use=", use)
    print("frame=",  frame, "total frame=", total_frame)

    # パスが存在しない場合は作成
    if not os.path.exists(fig_path):
        os.makedirs(fig_path)
        print(f"パス '{fig_path}' を作成しました。")
    else:
        print(f"パス '{fig_path}' は既に存在しています。")

    from utility import barycenter
    l1_errors = []
    l2_errors = []
    positions = []

    fig1, ax1 = plt.subplots(figsize=figsize)
    fig2, ax2 = plt.subplots(figsize=figsize)

    ax1.tick_params(labelsize=tick_labelsize)
    ax2.tick_params(labelsize=tick_labelsize)

    # カラーバー作成
    u = np.load(file_path + "ph0.npy")
    im1 = ax1.imshow(u,           extent = extent, origin = "lower", cmap='jet', vmin = 0.0, vmax = 1.0)
    im2 = ax2.imshow(f_th[1] - u, extent = extent, origin = "lower", cmap='jet', vmin =-1.0, vmax = 1.0)

    cbar1 = fig1.colorbar(im1, shrink=shrink) # 縦軸の長さに合わせてカラーバーの長さを設定
    cbar2 = fig2.colorbar(im2, shrink=shrink)
    cbar1.ax.tick_params(labelsize=tick_labelsize)
    cbar2.ax.tick_params(labelsize=tick_labelsize)

    for k in range(use - 1):
        for i in tqdm(range(0, file_count, interval)):
            t = float(i * dt * reduction_rate + k * T)
            u = np.load(file_path + "ph{}.npy".format(i + k * file_count))
        
            # フェーズフィールド関数を二値化
            u_shape = extract_cellshape(u, 0.5, 1.0)
        
            # 画像作成
            im1 = ax1.imshow(u,           extent = extent, origin = "lower", cmap='jet', vmin = 0.0, vmax = 1.0)
            im2 = ax2.imshow(f_th[k+1] - u_shape, extent = extent, origin = "lower", cmap='jet', vmin =-1.0, vmax = 1.0)
            ax1.grid(False)
            ax2.grid(False)
            #cb = plt.colorbar(im1) # カラーバーを追加
            fig1.suptitle(f'Phase-field function, t = {t:.2f}', x=title_position[0], y=title_position[1], fontsize = title_fontsize)
            fig2.suptitle(f'Difference to target, t = {t:.2f}', x=title_position[0], y=title_position[1], fontsize = title_fontsize)
            fig1.savefig(fig_path + 'ph{}.png'.format(int(i/interval) + k * frame), format = 'png')
            fig2.savefig(fig_path + 'diff{}.png'.format(int(i/interval + k * frame)), format = 'png')
            l1_errors.append(l1_relative_error(u_shape, f_th[k+1]))
            l2_errors.append(l2_relative_error(u_shape, f_th[k+1]))
            positions.append(barycenter(u_shape, X, Y))
        
            # Showing indicators
            #print("t = ", t)
            #print("l1_error=", l1_relative_error(u_shape, f_th[1]), "l2_error=", l2_relative_error(u_shape, f_th[1]))
        
            plt.cla()

    i = (use - 1) * file_count
    t = (use - 1) * T
    u = np.load(file_path + "ph{}.npy".format(i))
    u_shape = extract_cellshape(u, 0.5, 1.0)
    im1 = ax1.imshow(u,           extent = extent, origin = "lower", cmap='jet', vmin = 0.0, vmax = 1.0)
    im2 = ax2.imshow(f_th[k+1] - u_shape, extent = extent, origin = "lower", cmap='jet', vmin =-1.0, vmax = 1.0)
    ax1.grid(False)
    ax2.grid(False)
    fig1.suptitle(f't = {t:.2f}', x=title_position[0], y=title_position[1], fontsize = title_fontsize)
    fig2.suptitle(f't = {t:.2f}', x=title_position[0], y=title_position[1], fontsize = title_fontsize)
    fig1.savefig(fig_path + 'ph{}.png'.format(total_frame), format = 'png')
    fig2.savefig(fig_path + 'diff{}.png'.format(total_frame), format = 'png')
    l1_errors.append(l1_relative_error(u_shape, f_th[k+1]))
    l2_errors.append(l2_relative_error(u_shape, f_th[k+1]))
    positions.append(barycenter(u_shape, X, Y))
    plt.cla()
    plt.close()

    print(len(positions))
    print(positions[0])

    barycenters = copy.deepcopy(positions[0])
    for i in range(len(positions)-1):
        barycenters = np.vstack((barycenters, positions[i+1]))
    

    print(barycenters)

    text_path = "output/" + output_common_path + "error/text/"
    print(text_path)

    name1 = "l1_error.txt"
    name2 = "l2_error.txt"

    np.savetxt(text_path + name1, l1_errors, fmt="%lf")
    np.savetxt(text_path + name2, l2_errors, fmt="%lf")

    # テキストデータの読み込み
    plot_y1 = np.loadtxt(text_path + name1)
    plot_y2 = np.loadtxt(text_path + name2)
    plot_x = np.linspace(0, (use-1)*T, len(plot_y1))

    # グラフを保存するパス
    error_graph_path = "output/" + output_common_path + "error/graph/"
    error_graph_name = "error.png"

    print(error_graph_path)

    fig = plt.figure(figsize = (8, 8))
    ax = fig.add_subplot(111)
    ax.set_ylim(-0.1, 1.1)
    ax.plot(plot_x, plot_y1, label='l1 relative', linewidth=4, linestyle='solid', color = "darkorange")
    #ax.plot(plot_x, plot_y2, label='l2 relative', linewidth=2, linestyle='solid', color = "darkorange")

    # 各要素で使用した文字列の格納
    xticklabels = ax.get_xticklabels()
    yticklabels = ax.get_yticklabels()

    ax.set_xticklabels(xticklabels, fontsize = 24)
    ax.set_yticklabels(yticklabels, fontsize = 24)

    plt.legend(loc='best', fontsize=24)
    # save as png
    plt.savefig(error_graph_path + error_graph_name)
    maybe_show()

    # 各実験画像に対応する数値計算結果のインデックスを作る
    def set_interval(mod):
        return int(1.0 / dt / mod)

    print(list(range(0, total_count+1, set_interval(mod))))

    l1_multi_errors = []
    l2_multi_errors = []
    dk = set_interval(mod)

    file_folder = "/mnt/e/fixed-support/768x512/" # 数値計算結果を保存しているフォルダ

    for k in range(0, total_count+1, dk):
        u = np.load(file_folder + "vagg{}.npy".format(k))
        # Set binary data
        u_shape = extract_cellshape(u, 0.5, 1.0)
        l1_multi_errors.append(l1_relative_error(u_shape, img_all[int(k / dk)]))
        l2_multi_errors.append(l2_relative_error(u_shape, img_all[int(k / dk)]))
    
    

    #folder = "output/error/test/"
    #name1 = "l1_multi_error_eps=" + str(eps) + "_tau=" + str(tau) + ".txt"
    #name2 = "l2_multi_error_eps=" + str(eps) + "_tau=" + str(tau) + ".txt"

    folder = "temp/"
    name1 = "fixed_support_l1_multi_error.txt"
    name2 = "fixed_support_l2_multi_error.txt"


    np.savetxt(folder+name1, l1_multi_errors, fmt="%lf")
    np.savetxt(folder+name2, l2_multi_errors, fmt="%lf")

    # テキストデータの読み込み
    plot_y1 = np.loadtxt("output/error/text/l1_multi_error_eps=0.03_tau=1.0.txt")
    plot_y2 = np.loadtxt("output/error/text/l2_multi_error_eps=0.03_tau=1.0.txt")
    plot_y3 = np.loadtxt("temp/fixed_support_l1_multi_error.txt")
    plot_y4 = np.loadtxt("temp/fixed_support_l2_multi_error.txt")

    plot_x = list(range(9))

    # Set file name
    folder = "temp/"
    name = "fixed_support_multi_errors.png"

    # Set matplotlib objects
    fig, ax = plt.subplots(figsize = (8,8), tight_layout = True)

    # 描画
    ax.scatter(plot_x, plot_y1, label='Phase-field l1 relative', s=40, marker="D", color="royalblue", facecolor=None)
    ax.scatter(plot_x, plot_y2, label='Phase-field l2 relative', s=40, marker="o", color="darkorange", facecolor=None)
    ax.scatter(plot_x, plot_y3, label='Fixed support l1 relative', s=40, marker="D", color="royalblue", facecolor="white")
    ax.scatter(plot_x, plot_y4, label='Fixed support l2 relative', s=40, marker="o", color="darkorange", facecolor="white")

    fig.show()

    # 各要素で使用した文字列の格納
    xticklabels = ax.get_xticklabels()
    yticklabels = ax.get_yticklabels()
    print(yticklabels)
    xlabel = "number of image"
    ylabel = "error"
    #title = "Inference result with Fixed support OT"

    ax.set_xticklabels(xticklabels, fontsize = 12)
    ax.set_yticklabels(yticklabels, fontsize = 12)
    ax.set_xlabel(xlabel, fontsize = 18)
    ax.set_ylabel(ylabel, fontsize = 18)
    #ax.set_title(title, fontsize = 20)
    ax.legend(loc='best', fontsize = 12)
    ax.grid(True)
    # save as png
    plt.savefig(folder + name)
    maybe_show()
    plt.cla()



def run_双方向の補間(args):
    # 共通パスの設定 細胞種，画像サイズ，使用する画像の番号
    common_path = "c.elegans/768x512/8_0/" # 速度ベクトル、出力データ全てで共通のパス．共通パスからフォルダを作るのもやりたい

    vel_path = "velocity/" + common_path +"med1/"
    V_list = []

    for k in range(use-1):
        V_list.append(np.load(vel_path + "velocity{}.npy".format(k)))
    speed_max_list = []    # max sppeds of forward velocity
    for k in range(use-1):
        plot_velocity(X, Y, V_list[k][:,:,0], V_list[k][:,:,1], (6,4))
        speed_max_list.append(max_velocity(V_list[k][:,:,0], V_list[k][:,:,1]))
    print("tau must be <", 1.0 / np.sqrt(2) / max(speed_max_list))

    # Initial condition
    u = np.zeros((Nx, Ny), dtype = np.float64)
    u_new = np.zeros((Nx, Ny), dtype = np.float64)
    A = np.zeros((Nx, Ny), dtype = np.float64)
    file_path = "/mnt/e/cut/" + common_path + "eps=" + str(int(w)) + "dx/"
    print(file_path)
    method = "nearest"


    # Setting of animation
    frame = 10
    interval = int(total_count / frame)
    print("total_count = ", total_count, "frame = ", frame, "interval = ", interval)

    # Forward direction
    u = copy.deepcopy(f_filt[1]) # ガウシアンフィルタをかけた初期細胞形状
    # Setting velocity
    ot_eps = 0.0
    #max_speed = speed_max_f[0]
    rx = D * dt / dx / dx
    ry = D * dt / dy / dy

    ### パラメータ
    # Parameter set
    dx = Lx / (Nx - 1)
    dy = Ly / (Ny - 1)
    w = 3.0
    eps  = w * dx   # width of interface
    tau  = 1.0 / np.sqrt(2) / max(speed_max_list) - 0.000000000001   # time constant
    D = eps / tau

    # Set smoothed data
    f_filt = copy.deepcopy(f_th)
    for i in range(len(f_filt)):
        f_filt[i] = gaussian_filter(f_filt[i], sigma = 3.0)

    # time and spatial step
    T = 1.0
    dt = 0.0005
    total_count = 2000 # simulation time per cellshape

    print("eps = ", eps, "dx = ", dx, "dy =", dy)
    print("D = ", D)
    print("dt = ", dt, "upper bound = ", 0.25 * dx * dx / D)
    print("total time:", dt * total_count)

    for i in range(len(img_clip)):
        plt.figure(figsize = (6,6))
        plt.pcolor(X, Y, f_filt[i])
        maybe_show()
    plt.clf()
    plt.cla()
    plt.close()

    print(file_path)

    from utility import set_A_new, calc_new, calc_integ

    for k in range(use-1):
    
        # 各時間間隔におけるベクトル場を読み込む
        Vx = V_list[k][:,:,0] # Nx, Ny, d <- axis
        Vy = V_list[k][:,:,1]
    
        for i in tqdm(range(total_count)):
            t = float(i * dt)
        
            # A(x,t)の計算
            vx, vy = change_velocity(Vx, Vy, t, X, Y, T, method)
            A = set_A_new(u, vx, vy, dx, dy, tau)
        
            # 数値データを保存
            np.save((file_path + "ph{}.npy").format(i + total_count * k), u)
        
            # 評価関数の経過観察
            if((i % interval) == 0):
                # Set binary data
                u_shape = extract_cellshape(u, 0.5, 1.0)
                # Showing indicators
                print("t = ", t + k * T)
                print("A_max  = ", np.max(A), "A_min = ", np.min(A))
                print("l1_error=", l1_relative_error(u_shape, f_th[0]), "l2_error=", l2_relative_error(u_shape, f_th[0]))
            
            u = calc_new(u, dt, rx, ry, A, tau, eps)
            if(np.isnan(calc_integ(u, dx, dy))==True):
                print("value go to NaN!!")
                break
    i = (use-1) * total_count
    t = i * dt
    u_shape = extract_cellshape(u, 0.5, 1.0)
    # Showing indicators
    print("t = ", t)
    print("A_max  = ", np.max(A), "A_min = ", np.min(A))
    print("l1_error=", l1_relative_error(u_shape, f_th[0]), "l2_error=", l2_relative_error(u_shape, f_th[0]))

    np.save(file_path + "ph{}".format(i), u)



def run_双方向の補間の可視化(args):
    file_path1 = "/mnt/e/cut/c.elegans/768x512/0_8/eps=" + str(int(w)) + "dx/"
    file_path2 = "/mnt/e/cut/c.elegans/768x512/8_0/eps=" + str(int(w)) + "dx/"
    fig_path = "output/c.elegans/768x512/0<->8/figure/eps="  + str(int(w)) + "dx/"

    print(file_path1, file_path2)

    # 変数の再確認
    frame = 100
    interval = int(total_count / frame)

    print("T=", T, "dt=", dt, "total_count=", total_count, "interval=", interval, "use=", use)

    l1_errors = []
    l2_errors = []


    fig1, ax1 = plt.subplots(figsize=(10,5))
    fig2, ax2 = plt.subplots(figsize=(10,5))

    ax1.tick_params(labelsize=tick_labelsize)
    ax2.tick_params(labelsize=tick_labelsize)


    # カラーバー作成
    u1 = np.load(file_path1 + "ph0.npy")
    im1 = ax1.imshow(u,           extent = extent, origin = "lower", cmap='jet', vmin = 0.0, vmax = 1.0)
    im2 = ax2.imshow(f_th[1] - u, extent = extent, origin = "lower", cmap='jet', vmin =-1.0, vmax = 1.0)

    cbar1 = fig1.colorbar(im1) # 最初の画像に合わせてカラーバーを設定
    cbar2 = fig2.colorbar(im2)
    cbar1.ax.tick_params(labelsize=tick_labelsize)
    cbar2.ax.tick_params(labelsize=tick_labelsize)

    for k in range(use - 1):
        for i in tqdm(range(0, total_count, interval)):
            t = float(i * dt + k * T)
            u1 = np.load(file_path1 + "ph{}.npy".format(i + k * total_count))
            u2 = np.load(file_path2 + "ph{}.npy".format((k+1) * total_count - i))
            u = (1.0 - (t - k * T)) * u1 + (t - k * T) * u2
            # Set binary data
            u_shape = extract_cellshape(u, 0.5, 1.0)
        
            # 画像を生成
            im1 = ax1.imshow(u,           extent = extent, origin = "lower", cmap='jet', vmin = 0.0, vmax = 1.0)
            im2 = ax2.imshow(f_th[k+1] - u_shape, extent = extent, origin = "lower", cmap='jet', vmin =-1.0, vmax = 1.0)
            ax1.grid(False)
            ax2.grid(False)
            #cb = plt.colorbar(im1) # カラーバーを追加
            fig1.suptitle(f'Phase-field function, t = {t:.2f}', x=title_position[0], y=title_position[1], fontsize = title_fontsize)
            fig2.suptitle(f'Difference to target, t = {t:.2f}', x=title_position[0], y=title_position[1], fontsize = title_fontsize)
            fig1.savefig(fig_path + 'ph{}.png'.format(int(i/interval) + k * frame), format = 'png')
            fig2.savefig(fig_path + 'diff{}.png'.format(int(i/interval + k * frame)), format = 'png')
            l1_errors.append(l1_relative_error(u_shape, f_th[k+1]))
            l2_errors.append(l2_relative_error(u_shape, f_th[k+1]))
        
            # Showing indicators
            #print("t = ", t)
            #print("l1_error=", l1_relative_error(u_shape, f_th[1]), "l2_error=", l2_relative_error(u_shape, f_th[1]))
        
            plt.cla()

    t = float((use - 1) * T)
    u = np.load(file_path2 + "ph{}.npy".format(0))
    u_shape = extract_cellshape(u, 0.5, 1.0)
    im1 = ax1.imshow(u,           extent = extent, origin = "lower", cmap='jet', vmin = 0.0, vmax = 1.0)
    im2 = ax2.imshow(f_th[k+1] - u_shape, extent = extent, origin = "lower", cmap='jet', vmin =-1.0, vmax = 1.0)
    ax1.grid(False)
    ax2.grid(False)
    #fig1.suptitle(f'Phase-field function, t = {t:.2f}', x=title_position[0], y=title_position[1], fontsize = title_fontsize)
    #fig2.suptitle(f'Difference to target, t = {t:.2f}', x=title_position[0], y=title_position[1], fontsize = title_fontsize)
    fig1.savefig(fig_path + 'ph{}.png'.format((k+1) * frame), format = 'png')
    fig2.savefig(fig_path + 'diff{}.png'.format((k+1) * frame), format = 'png')
    l1_errors.append(l1_relative_error(u_shape, f_th[k+1]))
    l2_errors.append(l2_relative_error(u_shape, f_th[k+1]))
    plt.cla()


    plt.close()
    #HTML(anim1.to_jshtml())
    #anim1.save("test1.gif", writer='imagemagick')

    text_path = "output/c.elegans/768x512/0<->8/error/text/"
    print(text_path)

    name1 = "l1_error.txt"
    name2 = "l2_error.txt"

    np.savetxt(text_path + name1, l1_errors, fmt="%lf")
    np.savetxt(text_path + name2, l2_errors, fmt="%lf")

    name1 = "l1_error.txt"
    name2 = "l2_error.txt"

    # 固定サポートで計算した場合の誤差
    plot_y1 = np.loadtxt("temp/fixed_support_l1_error.txt")
    plot_y2 = np.loadtxt("temp/fixed_support_l2_error.txt")

    # 順方向の誤差の読み込み
    plot_y3 = np.loadtxt("output/c.elegans/768x512/0_8/error/text/eps=3dx/" + name1)
    plot_y4 = np.loadtxt("output/c.elegans/768x512/0_8/error/text/eps=3dx/" + name2)

    # 双方向の誤差の読み込み
    plot_y5 = np.loadtxt("output/c.elegans/768x512/0<->8/error/text/eps=3dx/" + name1)
    plot_y6 = np.loadtxt("output/c.elegans/768x512/0<->8/error/text/eps=3dx/" + name2)


    plot_x = np.linspace(0, T, len(plot_y3))

    fig = plt.figure(figsize = (8, 8))
    ax = fig.add_subplot(111)
    ax.set_ylim(0.0, 0.5)
    ax.plot(plot_x, plot_y1, label='Fixed support l1 relative', linewidth=2, linestyle='solid')
    ax.plot(plot_x, plot_y2, label='Fixed support l2 relative', linewidth=2, linestyle='solid')
    ax.plot(plot_x, plot_y3, label='Forward l1 relative', linewidth=2, linestyle='solid')
    ax.plot(plot_x, plot_y4, label='Forward l2 relative', linewidth=2, linestyle='solid')
    ax.plot(plot_x, plot_y5, label='Bidirection l1 relative', linewidth=2, linestyle='solid')
    ax.plot(plot_x, plot_y6, label='Bidirection l2 relative', linewidth=2, linestyle='solid')

    ax.set_xlabel('t', fontsize = "16")
    ax.set_ylabel('error', fontsize = "16")
    #ax.set_title('Fixed support', fontsize = "20")
    plt.legend(loc='best')
    # save as png
    plt.savefig("output/c.elegans/768x512/0<->8/error/graph/eps=3dx/" + "errors.png")
    maybe_show()

    error_graph_path = "output/" + common_path + "error/graph/"
    error_graph_name = "error.png"

    fig = plt.figure(figsize = (8, 8))
    ax = fig.add_subplot(111)
    ax.set_ylim(0.0, 1.0)
    ax.plot(plot_x, plot_y1, label='PH l1 relative', linewidth=2, linestyle='solid', color = "royalblue")
    ax.plot(plot_x, plot_y2, label='PH l2 relative', linewidth=2, linestyle='solid', color = "darkorange")

    ax.set_xlabel('t', fontsize = "16")
    ax.set_ylabel('error', fontsize = "16")
    #ax.set_title('Fixed support', fontsize = "20")
    plt.legend(loc='best')
    # save as png
    plt.savefig(error_graph_path + error_graph_name)
    maybe_show()



def run_中間の画像データとの比較(args):
    # 各実験画像に対応する数値計算結果のインデックスを作る
    def set_interval(mod):
        return int(1.0 / dt / mod)

    print("mod=", mod)

    print(list(range(0, total_count+1, set_interval(mod))))

    # 固定サポートについて
    l1_multi_errors1 = []
    l2_multi_errors2 = []
    l1_multi_errors3 = [] # 順方向
    l2_multi_errors4 = []
    l1_multi_errors5 = [] # 逆方向
    l2_multi_errors6 = [] 


    dk = set_interval(mod)

    file_folder1 = "/mnt/e/cut/c.elegans/fixed-support/768x512/" # 数値計算結果を保存しているフォルダ
    file_folder2 = "/mnt/e/cut/c.elegans/768x512/0_8/eps=3dx/" # 数値計算結果を保存しているフォルダ
    file_folder3 = "/mnt/e/cut/c.elegans/768x512/8_0/eps=3dx/" # 数値計算結果を保存しているフォルダ

    for k in range(0, total_count+1, dk):
        t = float(k * dt)
        u1 = np.load(file_folder1 + "vagg{}.npy".format(k))
        u2 = np.load(file_folder2 + "ph{}.npy".format(k))
        u3 = np.load(file_folder3 + "ph{}.npy".format(total_count - k))
    
        u = (1.0 - t) * u2 + t * u3
    
        # Set binary data
        u_shape1 = extract_cellshape(u1, 0.5, 1.0)
        u_shape2 = extract_cellshape(u2, 0.5, 1.0)
        u_shape3 = extract_cellshape(u , 0.5, 1.0) # 双方向
    
        l1_multi_errors1.append(l1_relative_error(u_shape1, img_all[int(k / dk)]))
        l2_multi_errors2.append(l2_relative_error(u_shape1, img_all[int(k / dk)]))
    
        l1_multi_errors3.append(l1_relative_error(u_shape2, img_all[int(k / dk)]))
        l2_multi_errors4.append(l2_relative_error(u_shape2, img_all[int(k / dk)]))
    
        l1_multi_errors5.append(l1_relative_error(u_shape3, img_all[int(k / dk)]))
        l2_multi_errors6.append(l2_relative_error(u_shape3, img_all[int(k / dk)]))

    plot_y1 = np.array(l1_multi_errors1)
    plot_y2 = np.array(l2_multi_errors2)
    plot_y3 = np.array(l1_multi_errors3)
    plot_y4 = np.array(l2_multi_errors4)
    plot_y5 = np.array(l1_multi_errors5)
    plot_y6 = np.array(l2_multi_errors6)
    plot_x = list(range(len(l1_multi_errors1)))


    # Set matplotlib objects
    fig, ax = plt.subplots(figsize = (8,8), tight_layout = True)

    # 描画
    ax.scatter(plot_x, plot_y1, label='Fixed support l1 relative', s=40, marker="D", color="royalblue", facecolor="white")
    ax.scatter(plot_x, plot_y2, label='Fixed support l2 relative', s=40, marker="o", color="darkorange", facecolor="white")
    ax.scatter(plot_x, plot_y3, label='Forward l1 relative', s=40, marker="D", color="royalblue", facecolor=None)
    ax.scatter(plot_x, plot_y4, label='Forward l2 relative', s=40, marker="o", color="darkorange", facecolor=None)
    ax.scatter(plot_x, plot_y5, label='Bidirection l1 relative', s=40, marker="X", color="royalblue", facecolor=None)
    ax.scatter(plot_x, plot_y6, label='Bidirection l2 relative', s=40, marker="x", color="darkorange", facecolor=None)


    fig.show()

    # 各要素で使用した文字列の格納
    xticklabels = ax.get_xticklabels()
    yticklabels = ax.get_yticklabels()
    print(yticklabels)
    xlabel = "number of image"
    ylabel = "error"
    #title = "Inference result with Fixed support OT"

    ax.set_xticklabels(xticklabels, fontsize = 12)
    ax.set_yticklabels(yticklabels, fontsize = 12)
    ax.set_xlabel(xlabel, fontsize = 18)
    ax.set_ylabel(ylabel, fontsize = 18)
    #ax.set_title(title, fontsize = 20)
    ax.legend(loc='best', fontsize = 12)
    ax.grid(True)
    # save as png
    #plt.savefig(folder + name)
    maybe_show()
    plt.cla()

    #folder = "output/error/test/"
    #name1 = "l1_multi_error_eps=" + str(eps) + "_tau=" + str(tau) + ".txt"
    #name2 = "l2_multi_error_eps=" + str(eps) + "_tau=" + str(tau) + ".txt"

    folder = "temp/"
    name1 = "fixed_support_l1_multi_error.txt"
    name2 = "fixed_support_l2_multi_error.txt"


    np.savetxt(folder+name1, l1_multi_errors, fmt="%lf")
    np.savetxt(folder+name2, l2_multi_errors, fmt="%lf")

    # テキストデータの読み込み
    plot_y1 = np.loadtxt("output/error/text/l1_multi_error_eps=0.03_tau=1.0.txt")
    plot_y2 = np.loadtxt("output/error/text/l2_multi_error_eps=0.03_tau=1.0.txt")
    plot_y3 = np.loadtxt("temp/fixed_support_l1_multi_error.txt")
    plot_y4 = np.loadtxt("temp/fixed_support_l2_multi_error.txt")

    plot_x = list(range(9))

    # Set file name
    folder = "temp/"
    name = "fixed_support_multi_errors.png"

    # Set matplotlib objects
    fig, ax = plt.subplots(figsize = (8,8), tight_layout = True)

    # 描画
    ax.scatter(plot_x, plot_y1, label='Phase-field l1 relative', s=40, marker="D", color="royalblue", facecolor=None)
    ax.scatter(plot_x, plot_y2, label='Phase-field l2 relative', s=40, marker="o", color="darkorange", facecolor=None)
    ax.scatter(plot_x, plot_y3, label='Fixed support l1 relative', s=40, marker="D", color="royalblue", facecolor="white")
    ax.scatter(plot_x, plot_y4, label='Fixed support l2 relative', s=40, marker="o", color="darkorange", facecolor="white")


    fig.show()

    # 各要素で使用した文字列の格納
    xticklabels = ax.get_xticklabels()
    yticklabels = ax.get_yticklabels()
    print(yticklabels)
    xlabel = "number of image"
    ylabel = "error"
    #title = "Inference result with Fixed support OT"

    ax.set_xticklabels(xticklabels, fontsize = 12)
    ax.set_yticklabels(yticklabels, fontsize = 12)
    ax.set_xlabel(xlabel, fontsize = 18)
    ax.set_ylabel(ylabel, fontsize = 18)
    #ax.set_title(title, fontsize = 20)
    ax.legend(loc='best', fontsize = 12)
    ax.grid(True)
    # save as png
    plt.savefig(folder + name)
    maybe_show()
    plt.cla()

    area1 = []
    area2 = []
    area3 = []
    path1 = "/mnt/e/cut/c.elegans/256x256/0_1_2_3_4/eps=1dx/" # file_pathの代わり
    path2 = "/mnt/e/cut/c.elegans/256x256/0_1_2_3_4/eps=2dx/" # file_pathの代わり
    path3 = "/mnt/e/cut/c.elegans/256x256/0_1_2_3_4/eps=3dx/" # file_pathの代わり


    for k in range(use - 1):
        for i in tqdm(range(0, total_count)):
            t = float(i * dt + k * T)
            u1 = np.load(path1 + "ph{}.npy".format(i + k * total_count))
            u2 = np.load(path2 + "ph{}.npy".format(i + k * total_count))
            u3 = np.load(path3 + "ph{}.npy".format(i + k * total_count))
            area1.append(calc_integ(u1, dx, dy))
            area2.append(calc_integ(u2, dx, dy))
            area3.append(calc_integ(u3, dx, dy))
        

    num_area1 = np.array(area1)
    num_area2 = np.array(area2)
    num_area3 = np.array(area3)

    # path = "output/c.elegans/256x256/0_1_2_3_4/figure/eps=3dx/" # fig_pathの代わり

    fig, ax = plt.subplots(figsize=(10,10))
    t = np.linspace(0.0, (use-1)*T, len(num_area1))
    y1 = np.array(num_area1)
    y2 = np.array(num_area2)
    y3 = np.array(num_area3)
    c1,c2,c3,c4 = "blue","green","red","black" 
    # 描画のパラメータ
    tick_labelsize = 12
    title_fontsize = 16
    ax.tick_params(labelsize=tick_labelsize)
    ax.plot(t, y1, color=c1, linewidth = 1.0, label = "1dx")
    ax.plot(t, y2, color=c2, linewidth = 1.0, label = "2dx")
    ax.plot(t, y3, color=c3, linewidth = 1.0, label = "3dx")
    ax.legend(loc=0)
    maybe_show()

    #fig.savefig(path + "area.png")

    area = np.vstack((num_area1, num_area2, num_area3))
    print(area)
    for i in range(len(area[:,0])):
        print(np.roll(area[i,:], -1))

    def diff_1d_array(u, dt):
        N = len(u)
        diff_u = (np.roll(u,-1) - np.roll(u, 1)) / (2.0 * dt) # 中間の点は中心差分
        diff_u[0]   = (u[1]-u[0]) / dt     # 最初の点は前進差分
        diff_u[N-1] = (u[N-1]-u[N-2]) / dt # 最後の点は後退差分
        return diff_u

    # 面積の時間微分
    diff_area1 = diff_1d_array(num_area1, dt)
    diff_area2 = diff_1d_array(num_area2, dt)
    diff_area3 = diff_1d_array(num_area3, dt)

    fig, ax = plt.subplots(figsize=(10,10))
    t = np.linspace(0.0, (use-1)*T, len(num_area1))
    y1 = np.array(diff_area1)
    y2 = np.array(diff_area2)
    y3 = np.array(diff_area3)
    c1,c2,c3,c4 = "blue","green","red","black" 
    # 描画のパラメータ
    tick_labelsize = 12
    title_fontsize = 16
    ax.tick_params(labelsize=tick_labelsize)
    ax.plot(t, y1, color=c1, linewidth = 1.0, label = "1dx")
    ax.plot(t, y2, color=c2, linewidth = 1.0, label = "2dx")
    ax.plot(t, y3, color=c3, linewidth = 1.0, label = "3dx")
    ax.legend(loc=0)
    maybe_show()

    total_variation1 = []
    total_variation2 = []
    total_variation3 = []

    from utility import set_grad_new, calc_integ

    path1 = "/mnt/e/cut/c.elegans/256x256/0_1_2_3_4/eps=1dx/" # file_pathの代わり
    path2 = "/mnt/e/cut/c.elegans/256x256/0_1_2_3_4/eps=2dx/" # file_pathの代わり
    path3 = "/mnt/e/cut/c.elegans/256x256/0_1_2_3_4/eps=3dx/" # file_pathの代わり

    for k in range(use - 1):
        for i in tqdm(range(0, total_count)):
            t = float(i * dt + k * T)
            u1 = np.load(path1 + "ph{}.npy".format(i + k * total_count))
            u2 = np.load(path2 + "ph{}.npy".format(i + k * total_count))
            u3 = np.load(path3 + "ph{}.npy".format(i + k * total_count))
        
            gradx1, grady1 = set_grad_new(u1, dx, dy)
            gradx2, grady2 = set_grad_new(u2, dx, dy)
            gradx3, grady3 = set_grad_new(u3, dx, dy)
            grad_norm1 = np.sqrt(gradx1**2.0 + grady1**2.0)
            grad_norm2 = np.sqrt(gradx2**2.0 + grady2**2.0)
            grad_norm3 = np.sqrt(gradx3**2.0 + grady3**2.0)
            tv_u1 = calc_integ(grad_norm1, dx, dy)
            tv_u2 = calc_integ(grad_norm2, dx, dy)
            tv_u3 = calc_integ(grad_norm3, dx, dy)
            total_variation1.append(tv_u1)
            total_variation2.append(tv_u2)
            total_variation3.append(tv_u3)
        

    num_tv1 = np.array(total_variation1)
    num_tv2 = np.array(total_variation2)
    num_tv3 = np.array(total_variation3)

    # path = "output/c.elegans/256x256/0_1_2_3_4/figure/eps=3dx/" # fig_pathの代わり

    fig, ax = plt.subplots(figsize=(10,10))
    t = np.linspace(0.0, (use-1)*T, len(num_area1))
    y1 = np.array(num_tv1)
    y2 = np.array(num_tv2)
    y3 = np.array(num_tv3)
    c1,c2,c3,c4 = "blue","green","red","black" 
    # 描画のパラメータ
    tick_labelsize = 12
    title_fontsize = 16
    ax.tick_params(labelsize=tick_labelsize)
    ax.plot(t, y1, color=c1, linewidth = 1.0, label = "1dx")
    ax.plot(t, y2, color=c2, linewidth = 1.0, label = "2dx")
    ax.plot(t, y3, color=c3, linewidth = 1.0, label = "3dx")
    ax.legend(loc=0)
    maybe_show()

    #fig.savefig(path + "area.png")

    # 面積の時間微分
    diff_tv1 = diff_1d_array(num_tv1, dt)
    diff_tv2 = diff_1d_array(num_tv2, dt)
    diff_tv3 = diff_1d_array(num_tv3, dt)

    fig, ax = plt.subplots(figsize=(10,10))
    t = np.linspace(0.0, (use-1)*T, len(num_area1))
    y1 = np.array(diff_tv1)
    y2 = np.array(diff_tv2)
    y3 = np.array(diff_tv3)
    c1,c2,c3,c4 = "blue","green","red","black" 
    # 描画のパラメータ
    tick_labelsize = 12
    title_fontsize = 16
    ax.tick_params(labelsize=tick_labelsize)
    ax.plot(t, y1, color=c1, linewidth = 1.0, label = "1dx")
    ax.plot(t, y2, color=c2, linewidth = 1.0, label = "2dx")
    ax.plot(t, y3, color=c3, linewidth = 1.0, label = "3dx")
    ax.legend(loc=0)
    maybe_show()


def main() -> None:
    args = parse_args()

    base = Path(args.workdir).expanduser().resolve() if args.workdir else Path(__file__).resolve().parent
    os.makedirs(base, exist_ok=True)
    os.chdir(base)

    configure_matplotlib(args.show)

    try:
        if args.section == "phase_field_with_ot":
            run_phase_field_with_ot(args)
        elif args.section == "双方向の補間":
            run_双方向の補間(args)
        elif args.section == "双方向の補間の可視化":
            run_双方向の補間の可視化(args)
        elif args.section == "中間の画像データとの比較":
            run_中間の画像データとの比較(args)
        elif args.section == "all":
            run_phase_field_with_ot(args)
            run_双方向の補間(args)
            run_双方向の補間の可視化(args)
            run_中間の画像データとの比較(args)
        else:
            raise ValueError(f"Unknown section: {args.section}")
    except FileNotFoundError as e:
        raise FileNotFoundError(
            f"{e}\n\n"
            "A required input file was not found.\n"
            "Tips:\n"
            "  - Run with --workdir pointing to the project root where ../input and velocity/ exist.\n"
            "  - Or change relative paths inside main.py to match your local folder layout.\n"
        ) from e


if __name__ == "__main__":
    main()

