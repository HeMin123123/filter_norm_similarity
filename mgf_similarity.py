import os.path

import numpy as np
from tqdm import tqdm

import mgf_filter
from gen_filter_params import tnum
from mgf import get_mgf
from mgf_filter import merge_group
from g_config import config, update_config_on_main


def np_array_of_spectrum(spectrum):
    mz_l = spectrum['mz_array']
    intensity_l = spectrum['intensity_array']
    if not isinstance(mz_l, np.ndarray):
        mz_l = np.array(mz_l)
    if not isinstance(intensity_l, np.ndarray):
        intensity_l = np.array(intensity_l)
    return mz_l, intensity_l


def filter_mz_intensity(spectrum):
    # hm
    # filter
    mz_l, intensity_l = np_array_of_spectrum(spectrum)
    intensity_max = intensity_l.max()
    intensity_sum = intensity_l.sum()

    if config['filter_intensity_type'] in ('rate_sum', 'rate_max'):
        if config['filter_intensity_type'] == 'rate_sum':
            intensity_rate = intensity_l / intensity_sum
        elif config['filter_intensity_type'] == 'rate_max':
            intensity_rate = intensity_l / intensity_max
        else:
            raise Exception(f"wrong config['filter_intensity_type']={config['filter_intensity_type']}")
        intensity_rate_ok_index = np.where(intensity_rate >= config['filter_intensity_min_rate'])
        intensity_l = intensity_l[intensity_rate_ok_index]
        mz_l = mz_l[intensity_rate_ok_index]
    elif config['filter_intensity_type'] == 'mode-':
        tnum_ret = tnum(spectrum, ne_raise=False)
        y_median, y_mode, y_float_mode, ne_str = tnum_ret
        if ne_str is not None:
            print('tnum_ret', tnum_ret)
        float_mode = y_float_mode
        if float_mode >= intensity_max:
            print(f'float_mode >= intensity_max, {float_mode} >= {intensity_max}')
            pass
        else:
            intensity_ok_index = np.where(intensity_l > float_mode)
            intensity_l = intensity_l[intensity_ok_index]
            mz_l = mz_l[intensity_ok_index]
    else:
        raise Exception(f"wrong config['filter_intensity_type']={config['filter_intensity_type']}")

    spectrum['mz_array_old_filter_mi'] = spectrum['mz_array']
    spectrum['intensity_array_old_filter_mi'] = spectrum['intensity_array']
    spectrum['mz_array'] = mz_l
    spectrum['intensity_array'] = intensity_l
    pass


def norm_mz_intensity(spectrum):
    # hm
    # norm
    mz_l, intensity_l = np_array_of_spectrum(spectrum)
    intensity_max = intensity_l.max()
    intensity_sum = intensity_l.sum()
    if config['norm_intensity_type'] == 'sum':
        intensity_l = intensity_l / intensity_sum
    elif config['norm_intensity_type'] == 'max':
        intensity_l = intensity_l / intensity_max
    else:
        raise Exception(f"wrong config['norm_intensity_type']={config['norm_intensity_type']}")
    spectrum['mz_array_old_norm_mi'] = spectrum['mz_array']
    spectrum['intensity_array_old_norm_mi'] = spectrum['intensity_array']
    spectrum['mz_array'] = mz_l
    spectrum['intensity_array'] = intensity_l
    pass


def id_of_spectrum(spectrum):
    title = spectrum['params']['title']
    return title.split(' ')[0]


def copy_of_spectrum(spectrum):
    spectrum_copy = {}
    for k, v in spectrum.items():
        if isinstance(v, (np.ndarray, list, dict)):
            v = v.copy()
        spectrum_copy[k] = v
    return spectrum_copy


def mz_has_value_intensity_gt_zero(value, diff=1e-3, spectrum=None, mz_l=None, intensity_l=None):
    if spectrum is not None:
        mz_l, intensity_l = np_array_of_spectrum(spectrum)
    find_a_idx = np.where(abs(mz_l - value) <= diff)
    if find_a_idx[0].size != 0:
        find_b = intensity_l[find_a_idx[0]]
        if np.any(find_b > 0):
            return True
    return False


def has_mz_sp1(spectrum):
    # hm
    # filter 2
    mz_l, intensity_l = np_array_of_spectrum(spectrum)
    value_l_l = config['filter_2_has_mz_sp1_values']
    diff = config['filter_2_has_mz_sp1_diff']
    bool_l_l = []
    for value_l in value_l_l:
        bool_l = []
        for value in value_l:
            sub_bool = mz_has_value_intensity_gt_zero(value, diff, mz_l=mz_l, intensity_l=intensity_l)
            bool_l.append(sub_bool)
        bool_l_l.append(bool_l)
    value_and_l = value_l_l
    bool_and_l = bool_l_l
    for value_or_l, bool_or_l in zip(value_and_l, bool_and_l):
        sub_bool = False
        for value_i, bool_i in zip(value_or_l, bool_or_l):
            if sub_bool:
                break
            if bool_i:
                sub_bool = True
                break
        if not sub_bool:
            return False
    return True


def has_mz_sp2(spectrum):
    # hm
    # filter 2
    mz_l, intensity_l = np_array_of_spectrum(spectrum)
    value_l_l = config['filter_2_has_mz_sp2_values']
    diff = config['filter_2_has_mz_sp2_diff']
    bool_l_l = []
    for value_l in value_l_l:
        bool_l = []
        for value in value_l:
            sub_bool = mz_has_value_intensity_gt_zero(value, diff, mz_l=mz_l, intensity_l=intensity_l)
            bool_l.append(sub_bool)
        bool_l_l.append(bool_l)
    value_or_l = value_l_l
    bool_or_l = bool_l_l
    for value_and_l, bool_and_l in zip(value_or_l, bool_or_l):
        sub_bool = True
        for value_i, bool_i in zip(value_and_l, bool_and_l):
            if not sub_bool:
                break
            if not bool_i:
                sub_bool = False
                break
        if sub_bool:
            return True
    return False


def is_in_pepmass_range(spectrum):
    # hm
    # filter 2
    left_include, pepmass_min, pepmass_max, right_include, need_int_odd = config['filter_2_pepmass_range']
    pepmass = spectrum['params']['pepmass'][0]
    range_ok = False
    if left_include and right_include:
        range_ok = pepmass_min <= pepmass <= pepmass_max
    elif left_include and not right_include:
        range_ok = pepmass_min <= pepmass < pepmass_max
    elif not left_include and right_include:
        range_ok = pepmass_min < pepmass <= pepmass_max
    elif not left_include and not right_include:
        range_ok = pepmass_min < pepmass < pepmass_max
    if not range_ok:
        return False
    if need_int_odd:
        if int(pepmass) % 2 == 0:
            return False
    return True


def is_in_pepmass_sp1_values(spectrum):
    values = config['filter_2_pepmass_sp1_values']
    diff = config['filter_2_pepmass_sp1_diff']
    pepmass = spectrum['params']['pepmass'][0]
    for value in values:
        if abs(pepmass - value) <= diff:
            return True
    return False


def spectrum_extend(spectrum, merged):
    spectrum_new = {
        'params': spectrum['params'],
        'mz_array': [],
        'intensity_array': [],
        'charge_array': spectrum['charge_array'],
    }
    mz_its_l = []
    for mz in merged['mz_array']:
        its = 0
        for j, mz_1 in enumerate(spectrum['mz_array']):
            if abs(mz - mz_1) < config['merge_mz_delta']:
                its = spectrum['intensity_array'][j]
                break
        mz_its_l.append((mz, its))
    mz_its_l.sort(key=lambda x: x[0])
    spectrum_new['mz_array'] = [x[0] for x in mz_its_l]
    spectrum_new['intensity_array'] = [x[1] for x in mz_its_l]
    return spectrum_new


def spectrum_v_similarity(vec1, vec2):
    if len(vec1) != len(vec2):
        raise ValueError(f'len(vec1) != len(vec2)')
    sum_1, sum_21, sum_22 = 0.0, 0.0, 0.0
    for i in range(len(vec1)):
        sum_1 += vec1[i] * vec2[i]
        sum_21 += vec1[i] * vec1[i]
        sum_22 += vec2[i] * vec2[i]
    if sum_21 == 0 or sum_22 == 0:
        return 0.0
    return sum_1 / (np.sqrt(sum_21) * np.sqrt(sum_22))


def write_similarity(spectrums, similarity_m):
    mgf_fpath = config['mgf_fpath']
    mgf_result_dpath = config.get('mgf_result_dpath', None)
    if not mgf_result_dpath:
        ofpath = f'{mgf_fpath}.similarity.txt'
        ofpath_csv = f'{mgf_fpath}.similarity.csv'
    else:
        ofpath = os.path.join(mgf_result_dpath, 'similarity.txt')
        ofpath_csv = os.path.join(mgf_result_dpath, 'similarity.csv')
    id_l = [id_of_spectrum(spectrum) for spectrum in spectrums]
    with (open(ofpath, 'w') as ofd,
          open(ofpath_csv, 'w') as ofd_csv):
        ofd_csv.write(f'\\,')
        ofd_csv.write(f'{','.join(id_l)}\n')
        for i, spectrum_a in enumerate(spectrums):
            id_1 = id_l[i]
            ofd_csv.write(f'{id_1}')
            for j, spectrum_b in enumerate(spectrums):
                id_2 = id_l[j]
                if i == j:
                    ofd_csv.write(f',1')
                    continue
                similarity_data = similarity_m[i, j]
                ofd.write(f'{id_1} {id_2} {similarity_data}\n')
                ofd_csv.write(f',{similarity_data}')
            ofd_csv.write(f'\n')
    pass


def main_mgf_similarity():
    debug_cnt = None
    mgf_fpath = config['mgf_fpath']
    print('mgf_fpath', mgf_fpath)
    spectrums = get_mgf(mgf_fpath, use_index=config['use_index'], show_progress=True, count=debug_cnt)
    print('len(spectrums)', len(spectrums))

    print('filter, norm, filter_2', 'len(spectrums)', len(spectrums))
    spectrums_filtered = []
    spectrums_lost = []
    debug_id_of = None
    # debug_id_of = 'JHT-2-JHZ-2.138.138.'
    for i in tqdm(range(len(spectrums))):
        spectrum = spectrums[i]
        id_of = id_of_spectrum(spectrum)
        filter_mz_intensity(spectrum)
        norm_mz_intensity(spectrum)
        if config['filter_2_has_mz_sp1_value_diff_enable']:
            has_mz = has_mz_sp1(spectrum)
            if id_of == debug_id_of:
                print(f'{i} {id_of_spectrum(spectrum)} max intensity:{max(spectrum['intensity_array'])}')
                for mz, intensity in zip(spectrum['mz_array'], spectrum['intensity_array']):
                    print(f'{mz} {intensity}')
                    if intensity/max(spectrum['intensity_array']) < 0.005:
                        raise Exception(f'rate error: mz {mz} intensity {intensity} rate:{intensity/max(spectrum['intensity_array'])}')
                print(f'{i} {id_of_spectrum(spectrum)} has_mz_sp1={has_mz}')
                raise Exception('debug')
            if not has_mz:
                # print(f'{i} {id_of_spectrum(spectrum)} has_mz_sp1={has_mz}')
                spectrums_lost.append(spectrum)
                continue
        if config['filter_2_pepmass_range_enable']:
            is_in_pepmass_s = is_in_pepmass_range(spectrum)
            if not is_in_pepmass_s:
                # print(f'{i} {id_of_spectrum(spectrum)} is_in_pepmass_s={is_in_pepmass_s}')
                spectrums_lost.append(spectrum)
                continue
        if config['filter_2_has_mz_sp2_value_diff_enable']:
            has_mz = has_mz_sp2(spectrum)
            if id_of == debug_id_of:
                print(f'{i} {id_of_spectrum(spectrum)} max intensity:{max(spectrum['intensity_array'])}')
                for mz, intensity in zip(spectrum['mz_array'], spectrum['intensity_array']):
                    print(f'{mz} {intensity}')
                    if intensity/max(spectrum['intensity_array']) < 0.005:
                        raise Exception(f'rate error: mz {mz} intensity {intensity} rate:{intensity/max(spectrum['intensity_array'])}')
                print(f'{i} {id_of_spectrum(spectrum)} has_mz_sp2={has_mz}')
                raise Exception('debug')
            if not has_mz:
                # print(f'{i} {id_of_spectrum(spectrum)} has_mz_sp2={has_mz}')
                spectrums_lost.append(spectrum)
                continue
        if config['filter_2_pepmass_sp1_values_enable']:
            is_in_pepmass_s = is_in_pepmass_sp1_values(spectrum)
            if not is_in_pepmass_s:
                # print(f'{i} {id_of_spectrum(spectrum)} is_in_pepmass_s={is_in_pepmass_s}')
                spectrums_lost.append(spectrum)
                continue
        spectrums_filtered.append(spectrum)
    print('spectrums_lost', len(spectrums_lost))
    # for spectrum in spectrums_lost:
    #     print(f'{id_of_spectrum(spectrum)}')

    N = len(spectrums_filtered)
    print('merge, similarity', 'len(spectrums_filtered)', N, N*(N-1))
    # for spectrum in spectrums_filtered:
    #     print(f'{id_of_spectrum(spectrum)}  pepmass={spectrum['params']['pepmass']}')
    similarity_m = np.zeros((N, N))
    for tqdm_idx in tqdm(range(N*N)):
        i, j = tqdm_idx // N, tqdm_idx % N
    # for i, spectrum_a in enumerate(spectrums_filtered):
    #     for j, spectrum_b in enumerate(spectrums_filtered):
        spectrum_a = spectrums_filtered[i]
        spectrum_b = spectrums_filtered[j]
        if i == j:
            similarity_m[i, j] = 1.0
        elif j < i:
            similarity_m[i, j] = similarity_m[j, i]
        else:
            merged = merge_group([spectrum_a, spectrum_b])
            spectrum_a_extend = spectrum_extend(spectrum_a, merged)
            spectrum_b_extend = spectrum_extend(spectrum_b, merged)
            similarity_m[i, j] = spectrum_v_similarity(spectrum_a_extend['intensity_array'], spectrum_b_extend['intensity_array'])
            # raise Exception('debug')
        pass

    print('write similarity')
    write_similarity(spectrums_filtered, similarity_m)
    pass


if __name__ == '__main__':
    cfg = {
        'mgf_fpath': './data/test.mgf',
        'mgf_fpaths_only_filter_norm_merge': None,
        'filter_intensity_min_rate': 0.005,
        'filter_intensity_type': 'mode-',  # rate_max, rate_sum, mode-
        'norm_intensity_type': 'sum',  # sum, max
        'merge_mz_delta': 0.01,
        'filter_2_has_mz_sp1_values': ((81.0699, 83.0491), (55.0542, 57.0699)),  # ((OR) AND (OR))
        'filter_2_has_mz_sp1_diff': 0.005,
        'filter_2_has_mz_sp1_value_diff_enable': False,
        'filter_2_pepmass_range': (True, 200, 700, True, True),
        'filter_2_pepmass_range_enable': False,
        'filter_2_has_mz_sp2_values': ((157.1012, 159.1168), (159.1168, 161.1325)),  # ((AND) OR (AND))
        'filter_2_has_mz_sp2_diff': 0.005,
        'filter_2_has_mz_sp2_value_diff_enable': False,
        'filter_2_pepmass_sp1_values': (287.2369, 289.2526,),
        'filter_2_pepmass_sp1_diff': 0.005,
        'filter_2_pepmass_sp1_values_enable': True,
    }
    update_config_on_main(cfg)
    # print('config', config)
    # print('mgf_fpath', config['mgf_fpath'])
    print('filter_2_has_mz_sp1_values', config['filter_2_has_mz_sp1_values'])

    # filter: intensity/
    # similarity: xx

    main_mgf_similarity()
    pass
