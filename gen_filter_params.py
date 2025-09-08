import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from scipy import stats
from tqdm import tqdm

from mgf import get_mgf


def float_array_mode(x):
    if not isinstance(x, np.ndarray):
        x = np.array(x)
    x2 = np.array([int(x_i) for x_i in x])
    x2_mode = stats.mode(x2)[0]
    x2_idx_l = np.where(x2 == x2_mode)
    x = x[x2_idx_l]
    x.sort()
    return x[int(len(x)/2)]


def tnum(spectrum, ne_raise=True):
    x = spectrum['mz_array']
    y = spectrum['intensity_array']
    if not isinstance(y, np.ndarray):
        y = np.array(y)

    mz_itst = list(zip(x, y))
    mz_itst = list(filter(lambda mi: mi[1] > 0, mz_itst))
    mz_itst.sort(key=lambda mi: mi[1])
    # print('len', 'ori', len(y), 'non_zero', len(mz_itst))
    # x2, y2 = zip(*mz_itst)
    x2 = np.arange(len(mz_itst))
    # print('x2', x2)
    y2 = [mi[1] for mi in mz_itst]
    y2 = np.array(y2)
    # print('y2', y2)

    # print('mean', np.mean(y2))
    y2_median = np.median(y2)
    # print('median', y2_median)
    y2_mode = stats.mode(y2)
    # print('y_mode', y2_mode, y2_mode[0])
    y2_float_mode = float_array_mode(y2)
    # print('y2_float_mode', y2_float_mode)
    if abs(y2_mode[0]-y2_float_mode) > 3:
        if ne_raise:
            raise Exception(f'y_mode != y2_float_mode: {y2_mode[0]}!={y2_float_mode}')
        else:
            return y2_median, y2_mode[0], y2_float_mode, 'mode!=float_mode'
    if abs(y2_mode[0]-y2_median) > 3:
        if ne_raise:
            raise Exception(f'y_mode != y2_median: {y2_mode[0]}!={y2_median}')
        else:
            return y2_median, y2_mode[0], y2_float_mode, 'mode!=median'
    return y2_median, y2_mode[0], y2_float_mode, None


def plt_mgf(spectrum, save_fpath=None):
    x = spectrum['mz_array']
    y = spectrum['intensity_array']
    max_x = max(x)
    max_x_int = int(max_x*1.25)
    # x = list(map(float, x))
    # y = list(map(float, y))
    max_y = max(y)
    # y = np.array(y)*100/max_y
    min_y = int(0.005 * max_y)

    mz_itst = list(zip(x, y))
    mz_itst = list(filter(lambda mi: mi[1] > 0, mz_itst))
    mz_itst.sort(key=lambda mi: mi[1])
    print('len', 'ori', len(y), 'non_zero', len(mz_itst))
    # x2, y2 = zip(*mz_itst)
    x2 = np.arange(len(mz_itst))
    print('x2', x2)
    y2 = [mi[1] for mi in mz_itst]
    y2 = np.array(y2)
    print('y2', y2)
    # x2_min = len([mi[1] for mi in mz_itst if mi[1] < min_y])

    y2_1 = np.concat(((y2[0],), y2))[:-1]
    # print(y2_1)
    y2_1 = y2 - y2_1
    print('y2_1', y2_1)
    print('y2_1', 'non_zero', len([y2_1_i for y2_1_i in y2_1 if y2_1_i > 0]))
    y2_1_idx_l_l0 = []
    y2_1_idx_l_r0 = []
    for i in range(1, len(y2_1)-1):
        if abs(y2_1[i]) < 1e-6:
            if abs(y2_1[i-1]) > 1e-6:
                y2_1_idx_l_l0.append(i)
            if abs(y2_1[i+1]) > 1e-6:
                y2_1_idx_l_r0.append(i)
    print('y2_1_idx_l_l0', y2_1_idx_l_l0)
    print('y2_1_idx_l_r0', y2_1_idx_l_r0)
    y2_1_idx_l_l0 = np.array(y2_1_idx_l_l0)
    y2_1_idx_l_r0 = np.array(y2_1_idx_l_r0)
    if y2_1_idx_l_l0[0] > y2_1_idx_l_r0[0]:
        y2_1_idx_l_r0 = y2_1_idx_l_r0[1:]
        y2_1_idx_l_l0 =  y2_1_idx_l_l0[0:len(y2_1_idx_l_r0)]
        y2_1_idx_lr0_cnt = y2_1_idx_l_r0-y2_1_idx_l_l0
    else:
        y2_1_idx_lr0_cnt = y2_1_idx_l_r0 - y2_1_idx_l_l0
    print('y2_1_idx_lr0_cnt', 'max', max(y2_1_idx_lr0_cnt), 'max_idx', np.argmax(y2_1_idx_lr0_cnt), 'avg', np.mean(y2_1_idx_lr0_cnt), y2_1_idx_lr0_cnt)
    y2_1_idx_lr0_max_idx = np.argmax(y2_1_idx_lr0_cnt)
    y2_1_idx_l_r0_value = y2_1_idx_l_r0[y2_1_idx_lr0_max_idx]
    y2_1_idx_l_l0_value = y2_1_idx_l_l0[y2_1_idx_lr0_max_idx]
    print('idx_left', y2_1_idx_l_l0_value, 'idx_rignt', y2_1_idx_l_r0_value, 'cnt', y2_1_idx_l_r0_value-y2_1_idx_l_l0_value)
    print('around', 'left', y2_1[y2_1_idx_l_l0_value-3:y2_1_idx_l_l0_value+3], 'right', y2_1[y2_1_idx_l_r0_value-3:y2_1_idx_l_r0_value+3])
    y2_value = y2[y2_1_idx_l_r0_value]
    print('y2_value', y2_value)
    print('around', 'left', y2[y2_1_idx_l_l0_value-3:y2_1_idx_l_l0_value+3], 'right', y2[y2_1_idx_l_r0_value-3:y2_1_idx_l_r0_value+3])

    y2_2 = np.concat(((y2_1[0],), y2_1))[:-1]
    # print('y2_2', y2_2)
    y2_2 = y2_1 - y2_2
    print('y2_2', y2_2)
    print('y2_2', 'non_zero', len([y2_2_i for y2_2_i in y2_2 if y2_2_i > 0]))

    y2_2_idx = np.where(abs(y2_2-0)<1e-6)[0]
    if len(y2_2_idx) > 5:
        y2_2_idx = y2_2_idx[-5:]
    # y2_2_idx = np.array(y2_2_idx)
    print('y2_2_idx', y2_2_idx)
    print('y2_2[idx+1]', y2_2[y2_2_idx+1])
    y2_2_idx_last = y2_2_idx[-1]+1
    y2_2_last = y2_2[y2_2_idx_last]
    y2_1_last = y2_1[y2_2_idx_last]
    y2_last = y2[y2_2_idx_last]
    mz_itst_last = mz_itst[y2_2_idx_last]
    print('y2_2_idx', y2_2_idx_last, y2_2_last, y2_1_last, y2_last, mz_itst_last)

    y2_2_avg = np.zeros(len(y2_2))
    y2_2_avg[0] = y2_2[0]
    for i in range(1, len(y2_2_avg)):
        y2_2_avg[i] = (y2_2_avg[i-1]*i + y2_2[i])/(i+1.0)
    print('y2_2_avg', y2_2_avg)
    x2_min = int(len(x2)*0.05)
    print('x2_min', x2_min)
    for i in range(0, x2_min+1):
        y2_2_avg[i] = 0

    y2_2_avg_1 = y2_2 - y2_2_avg
    print('y2_2_avg_1', y2_2_avg_1)
    y2_2_avg_1_idx = []
    for i in range(1, len(y2_2_avg_1)):
        if y2_2_avg_1[i-1]>0 and y2_2_avg_1[i] > 3*y2_2_avg_1[i-1]:
            y2_2_avg_1_idx.append(i)
    print('y2_2_avg_1_idx', y2_2_avg_1_idx)
    print('y2_2_avg_1[idx]', y2_2_avg_1[y2_2_avg_1_idx])

    y2_3 = np.concat(((y2_2[0],), y2_2))[:-1]
    # print('y2_3', y2_3)
    y2_3 = y2_2 - y2_3
    print('y2_3', y2_3)
    return

    plt_y2_3 = False
    fig = plt.figure()
    if plt_y2_3:
        fig_x = 7
    else:
        fig_x = 4
    fig_y = 1
    ax = fig.add_subplot(fig_x, fig_y, 1)
    ax: Axes
    ax.set_xlim(0, max_x_int)
    ax.set_ylabel('y')
    # ax.set_xlim(0, 2000)
    ax.bar(x, y, width = 1)
    ax.axhline(y2_last, color='r', linestyle='--', linewidth=1)

    ax2 = fig.add_subplot(fig_x, fig_y, 2)
    ax2.set_ylabel('y2')
    ax2.bar(x2, y2, width = 1)
    ax2.axhline(y2_last, color='r', linestyle='--', linewidth=1)

    ax2_1 = fig.add_subplot(fig_x, fig_y, 3)
    ax2_1.set_ylabel('y2_1')
    ax2_1.plot(x2, y2_1, linewidth=1)

    ax2_2 = fig.add_subplot(fig_x, fig_y, 4)
    ax2_2.set_ylabel('y2_2')
    ax2_2.plot(x2, y2_2, linewidth=1)

    if plt_y2_3:
        ax2_3 = fig.add_subplot(fig_x, fig_y, 5)
        ax2_3.set_ylabel('y2_3')
        ax2_3.plot(x2, y2_3, linewidth=1)

        ax2_2_avg = fig.add_subplot(fig_x, fig_y, 6)
        ax2_2_avg.set_ylabel('y2_2_avg')
        ax2_2_avg.plot(x2, y2_2_avg, linewidth=1)

        ax2_2_avg_1 = fig.add_subplot(fig_x, fig_y, 7)
        ax2_2_avg_1.set_ylabel('y2_2_avg_1')
        ax2_2_avg_1.plot(x2, y2_2_avg_1, linewidth=1)


    fig.show()
    if save_fpath is not None:
        fig.savefig(save_fpath)
    else:
        fig.show()
    pass


def show_mgf():
    mgf_fpath = './data/test.mgf'
    print('mgf_fpath', mgf_fpath)
    spectrums = get_mgf(mgf_fpath, use_index=False, show_progress=True)
    print('len(spectrums)', len(spectrums))
    ne_l = []
    for i in tqdm(range(len(spectrums))):
        spectrum = spectrums[i]
        params = spectrum.get('params', None)
        if params is None:
            raise Exception("no params")
        # print('params', params)
        tnum_ret = tnum(spectrum, ne_raise=False)
        y_median, y_mode, y_float_mode, ne_str = tnum_ret
        if ne_str is not None:
            ne_l.append((params, tnum_ret))
        # plt_mgf(spectrum, save_fpath=f'{mgf_fpath}-{i}.svg')
        # plt_mgf(spectrum)
        # break
    print('ne_l', 'len', len(ne_l))
    for params, tnum_ret in ne_l:
        print('title', params['title'], tnum_ret)
    plt.show()
    plt.close()
    pass

if __name__ == '__main__':
    show_mgf()
