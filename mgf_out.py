import os.path

import numpy as np
from tqdm import tqdm

from g_config import config, update_config_on_main
import mgf_filter
from mgf import get_mgf
from mgf_filter import merge_group
from mgf_similarity import filter_mz_intensity, norm_mz_intensity, copy_of_spectrum, is_in_pepmass_sp1_values, \
    spectrum_extend, spectrum_v_similarity, write_similarity


def main_out():
    debug_cnt = None
    mgf_fpath = config['mgf_fpath']
    print('mgf_fpath', mgf_fpath)
    spectrums = get_mgf(mgf_fpath, use_index=config['use_index'], show_progress=True, count=debug_cnt)
    print('len(spectrums)', len(spectrums))

    print('filter, norm, filter_2', 'len(spectrums)', len(spectrums))
    spectrums_filtered = []
    spectrums_normed = []
    spectrums_lost = []
    spectrums_2 = []
    for i in tqdm(range(len(spectrums))):
        spectrum = spectrums[i]
        # id_of = id_of_spectrum(spectrum)
        filter_mz_intensity(spectrum)
        spectrum_filtered = spectrum
        spectrum_normed = copy_of_spectrum(spectrum)
        norm_mz_intensity(spectrum_normed)
        spectrums_filtered.append(spectrum_filtered)
        spectrums_normed.append(spectrum_normed)
        spectrum = spectrum_normed

        if config['filter_2_pepmass_sp1_values_enable']:
            is_in_pepmass_s = is_in_pepmass_sp1_values(spectrum)
            if not is_in_pepmass_s:
                # print(f'{i} {id_of_spectrum(spectrum)} is_in_pepmass_s={is_in_pepmass_s}')
                spectrums_lost.append(spectrum)
                continue
        spectrums_2.append(spectrum)
    print('spectrums_lost', len(spectrums_lost))
    # for spectrum in spectrums_lost:
    #     print(f'{id_of_spectrum(spectrum)}')
    mgf_result_dpath = config['mgf_result_dpath']
    ofpath_filter = os.path.join(mgf_result_dpath, 'filter.mgf')
    ofpath_norm = os.path.join(mgf_result_dpath, 'norm.mgf')
    mgf_filter.write_mgf_l(spectrums_filtered, ofpath=ofpath_filter)
    mgf_filter.write_mgf_l(spectrums_normed, ofpath=ofpath_norm)

    N = len(spectrums_2)
    print('merge, similarity', 'len(spectrums_2)', N, N*(N-1))
    # for spectrum in spectrums_2:
    #     print(f'{id_of_spectrum(spectrum)}  pepmass={spectrum['params']['pepmass']}')
    similarity_m = np.zeros((N, N))
    for tqdm_idx in tqdm(range(N*N)):
        i, j = tqdm_idx // N, tqdm_idx % N
    # for i, spectrum_a in enumerate(spectrums_2):
    #     for j, spectrum_b in enumerate(spectrums_2):
        spectrum_a = spectrums_2[i]
        spectrum_b = spectrums_2[j]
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
    write_similarity(spectrums_2, similarity_m)
    pass


if __name__ == '__main__':
    cfg = {
        'mgf_fpath': './data/test.mgf',
        'mgf_result_dpath': './data/test',
        # 'filter_intensity_min_rate': 0.005,
        'filter_intensity_type': 'mode-',  # rate_max, rate_sum, mode-
        'norm_intensity_type': 'max',  # sum, max
        'merge_mz_delta': 0.01,
        'filter_2_pepmass_sp1_values': (287.2369, 289.2526,),
        'filter_2_pepmass_sp1_diff': 0.005,
        'filter_2_pepmass_sp1_values_enable': True,
    }
    update_config_on_main(cfg)
    # print('config', config)
    # print('mgf_fpath', config['mgf_fpath'])
    # print('filter_2_has_mz_sp1_values', config['filter_2_has_mz_sp1_values'])
    print('norm_intensity_type', config['norm_intensity_type'])

    mgf_result_dpath = config['mgf_result_dpath']
    if not os.path.exists(mgf_result_dpath):
        os.makedirs(mgf_result_dpath)

    main_out()
    pass
