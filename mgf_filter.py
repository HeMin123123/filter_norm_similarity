import os.path

from tqdm import tqdm

from mgf import get_mgf, write_mgf
import numpy as np

from g_config import config, update_config_on_main


def eq_pepmass_0(a, b):
    return abs(a - b) < config['eq_pepmass_0_delta']


def group_by_pepmass0(spectrums):
    ret = []  # [{'pepmass_0': int, 'spectrums': [spectrum]}, ]
    pepmass_0 = None
    print('group_by_pepmass0', 'len(spectrums)', len(spectrums))
    for i in tqdm(range(len(spectrums))):
        spectrum = spectrums[i]
        pepmass = spectrum['params']['pepmass']
        if pepmass_0 is None:
            pepmass_0 = pepmass[0]
            spectrum_group = {
                'pepmass_0': pepmass_0,
                'spectrums': [spectrum]
            }
            ret.append(spectrum_group)
        elif eq_pepmass_0(pepmass[0], pepmass_0):
            spectrum_group = ret[-1]
            spectrum_group['spectrums'].append(spectrum)
        else:
            pepmass_0 = pepmass[0]
            spectrum_group = {
                'pepmass_0': pepmass_0,
                'spectrums': [spectrum]
            }
            ret.append(spectrum_group)
    print('len(spectrums_result)', len(ret))
    return ret


def group_by_cnt(spectrums, pepmass_0=None, pepmass_group_cnt=None):
    if len(spectrums) <= 0:
        return []
    ret = [{
        'len_this_group': 0,
        'spectrums': [],
    },]  # [{'len_this_group': int, 'spectrums': [spectrum]}, ]
    if pepmass_group_cnt is None:
        pepmass_group_cnt = config['pepmass_group_cnt']
    if len(spectrums) % pepmass_group_cnt != 0:
        print('spectrum_group', f'pepmass_0={pepmass_0}', len(spectrums), len(spectrums) % pepmass_group_cnt)
    for spectrum in spectrums:
        group = ret[-1]
        l = group['spectrums']
        if len(l) >= pepmass_group_cnt:
            l = [spectrum,]
            group = {
                'len_this_group': 0,
                'spectrums': l
            }
            ret.append(group)
        else:
            l.append(spectrum)
    for group in ret:
        group['len_this_group'] = len(group['spectrums'])
    return ret


def filter_mz_intensity(spectrum):
    # hm
    # filter
    mz_array = []
    intensity_array = []
    intensity_max = spectrum['intensity_array'].max()
    intensity_sum = spectrum['intensity_array'].sum()
    # print('spectrum', 'intensity_max', intensity_max, 'intensity_sum', intensity_sum)
    for i in range(len(spectrum['mz_array'])):
        mz = spectrum['mz_array'][i]
        intensity = spectrum['intensity_array'][i]
        if config['filter_intensity_type'] == 'rate_sum':
            intensity_rate = intensity / intensity_sum
        elif config['filter_intensity_type'] == 'rate_max':
            intensity_rate = intensity / intensity_max
        else:
            raise Exception(f"wrong config['filter_intensity_type']={config['filter_intensity_type']}")
        if intensity_rate < config['filter_intensity_min_rate']:
            continue
        mz_array.append(mz)
        intensity_array.append(intensity)
    spectrum['mz_array_old_filter_mi'] = spectrum['mz_array']
    spectrum['intensity_array_old_filter_mi'] = spectrum['intensity_array']
    spectrum['mz_array'] = mz_array
    spectrum['intensity_array'] = intensity_array
    # print('spectrum', 'arr old', len(spectrum['mz_array_old_filter_mi']), 'arr now', len(spectrum['mz_array']))
    pass


def norm_mz_intensity(spectrum):
    # hm
    # norm
    mz_array = []
    intensity_array = []
    intensity_max = max(spectrum['intensity_array'])
    intensity_sum = sum(spectrum['intensity_array'])
    # print('spectrum', 'intensity_max', intensity_max, 'intensity_sum', intensity_sum)
    for i in range(len(spectrum['mz_array'])):
        mz = spectrum['mz_array'][i]
        intensity = spectrum['intensity_array'][i]
        if config['norm_intensity_type'] == 'sum':
            intensity_rate = intensity / intensity_sum
        elif config['norm_intensity_type'] == 'max':
            intensity_rate = intensity / intensity_max
        else:
            raise Exception(f"wrong config['norm_intensity_type']={config['norm_intensity_type']}")
        mz_array.append(mz)
        intensity_array.append(intensity_rate)
    spectrum['mz_array_old_norm_mi'] = spectrum['mz_array']
    spectrum['intensity_array_old_norm_mi'] = spectrum['intensity_array']
    spectrum['mz_array'] = mz_array
    spectrum['intensity_array'] = intensity_array
    # print('spectrum', 'arr old', len(spectrum['mz_array_old_norm_mi']), 'arr now', len(spectrum['mz_array']))
    pass


def merge_group(spectrums):
    # hm
    # merge
    if len(spectrums) <= 0:
        return None
    spectrum = spectrums[0]
    spectrum_new = {
        'ori_data': None,
        'params': spectrum['params'],
        'mz_array': [],
        'mz_array_cnt': [],
        'intensity_array': [],
        'charge_array': spectrum['charge_array'],
    }
    for i in range(len(spectrums)):
        spectrum = spectrums[i]
        for j in range(len(spectrum['mz_array'])):
            mz = spectrum['mz_array'][j]
            intensity = spectrum['intensity_array'][j]
            is_found = False
            for k in range(len(spectrum_new['mz_array'])):
                if abs(mz - spectrum_new['mz_array'][k]) < config['merge_mz_delta']:
                    mz_new = spectrum_new['mz_array'][k]
                    mz_new_cnt = spectrum_new['mz_array_cnt'][k]
                    mz_new = (mz_new*mz_new_cnt + mz) / (mz_new_cnt + 1)
                    spectrum_new['intensity_array'][k] += intensity
                    spectrum_new['mz_array_cnt'][k] = mz_new_cnt + 1
                    spectrum_new['mz_array'][k] = mz_new
                    is_found = True
                    break
            if not is_found:
                spectrum_new['mz_array'].append(mz)
                spectrum_new['mz_array_cnt'].append(1)
                spectrum_new['intensity_array'].append(intensity)
        mz_intensity_array = []
        for j in range(len(spectrum_new['mz_array'])):
            mz = spectrum_new['mz_array'][j]
            intensity = spectrum_new['intensity_array'][j]
            mz_intensity_array.append((mz, intensity))
        mz_intensity_array.sort(key=lambda x: x[0])
        spectrum_new['mz_array'] = [x[0] for x in mz_intensity_array]
        spectrum_new['intensity_array'] = [x[1] for x in mz_intensity_array]
    # print('spectrum', 'arr old', len(pepmass_group_2[0]['mz_array_old']), 'arr now', len(pepmass_group_2[0]['mz_array']))
    return spectrum_new


def has_mz_sp0(spectrum):
    # hm
    # filter 2
    mz_min, mz_max = config['filter_2_has_mz_sp0_range']
    for mz in spectrum['mz_array']:
        if mz_min <= mz <= mz_max:
            return True, mz
    return False, None


def has_mz_diff_sp0(spectrum):
    # hm
    # filter 2
    mz_diff_min, mz_diff_max = config['filter_2_has_mz_diff_sp0_range']
    for i in range(0, len(spectrum['mz_array'])-1):
        mz1 = spectrum['mz_array'][i]
        for j in range(i+1, len(spectrum['mz_array'])):
            mz2 = spectrum['mz_array'][j]
            mz_diff = abs(mz2 - mz1)
            if mz_diff_min <= mz_diff <= mz_diff_max:
                return True, mz1, mz2
    return False, None, None


def write_mgf_all(groups_pepmass0, ofpath_base=None):
    # output
    if ofpath_base is None:
        mgf_result_dpath = config.get('mgf_result_dpath', None)
        if not mgf_result_dpath:
            ofpath = f'{config['mgf_fpath']}.hm_all.mgf'
        else:
            ofpath = os.path.join(mgf_result_dpath, 'hm_all.mgf')
    else:
        ofpath = ofpath_base + ".hm_all.mgf"
    print('output all', 'ofpath', ofpath, 'len(groups_pepmass0)', len(groups_pepmass0))
    with open(ofpath, 'w') as ofd:
        for i in tqdm(range(len(groups_pepmass0))):
            group_pepmass0 = groups_pepmass0[i]
            ofd.write(f'group_pepmass0, {i}, pepmass_0={group_pepmass0['pepmass_0']}\n')
            ofd.write(f'len(spectrums)={len(group_pepmass0['spectrums'])}, len(groups_small)={len(group_pepmass0['groups_small'])}\n')
            for group_small in group_pepmass0['groups_small']:
                len_this_group = group_small['len_this_group']
                ofd.write(f'group_small, len_this_group={len_this_group}, len(spectrums)={len(group_small['spectrums'])}\n')
                ofd.write(f'has_mz_sp0={group_small.get('has_mz_sp0', None)}, has_mz_diff_sp0={group_small.get('has_mz_diff_sp0', None)}\n')
                ofd.write(f'spectrum_merged\n')
                write_mgf(ofd, group_small['spectrum_merged'])
                for spectrum in group_small['spectrums']:
                    write_mgf(ofd, spectrum)
                pass
            pass
    pass


def write_mgf_l(spectrums, ofpath=None, ofpath_base=None):
    # output
    if ofpath is None:
        if ofpath_base is not None:
            ofpath = ofpath_base + ".hm.mgf"
        else:
            mgf_result_dpath = config.get('mgf_result_dpath', None)
            if not mgf_result_dpath:
                ofpath = config['mgf_fpath'] + ".hm.mgf"
            else:
                ofpath = os.path.join(mgf_result_dpath, 'hm.mgf')
    print('output', 'ofpath', ofpath, 'len(spectrums)', len(spectrums))
    with open(ofpath, 'w') as ofd:
        for i in tqdm(range(len(spectrums))):
            spectrum = spectrums[i]
            write_mgf(ofd, spectrum)
    pass


def mgf_filter_hm():
    mgf_fpath = config['mgf_fpath']
    print('mgf_fpath', mgf_fpath)
    spectrums = get_mgf(mgf_fpath, use_index=config['use_index'], show_progress=True)
    print('len(spectrums)', len(spectrums))

    groups_pepmass0 = group_by_pepmass0(spectrums)
    print('group_by_cnt', 'len(groups_pepmass0)', len(groups_pepmass0))
    for i in tqdm(range(len(groups_pepmass0))):
        group_pepmass0 = groups_pepmass0[i]
        group_pepmass0['groups_small'] = group_by_cnt(group_pepmass0['spectrums'], pepmass_0=group_pepmass0['pepmass_0'])
        pass
    print('filter, norm, merge, filter', 'len(groups_pepmass0)', len(groups_pepmass0))
    for i in tqdm(range(len(groups_pepmass0))):
        group_pepmass0 = groups_pepmass0[i]
        for group_small in group_pepmass0['groups_small']:
            len_this_group = group_small['len_this_group']
            for spectrum in group_small['spectrums']:
                filter_mz_intensity(spectrum)
            for spectrum in group_small['spectrums']:
                norm_mz_intensity(spectrum)
            group_small['spectrum_merged'] = merge_group(group_small['spectrums'])
            group_small['has_mz_sp0'] = has_mz_sp0(group_small['spectrum_merged'])
            group_small['has_mz_diff_sp0'] = has_mz_diff_sp0(group_small['spectrum_merged'])
            pass
        pass
    write_mgf_all(groups_pepmass0)
    spectrums_out = []
    for group_pepmass0 in groups_pepmass0:
        for group_small in group_pepmass0['groups_small']:
            if group_small['has_mz_sp0'][0]:
                if config['filter_2_has_mz_diff_sp0_range_enable']:
                    if group_small['has_mz_diff_sp0'][0]:
                        spectrums_out.append(group_small['spectrum_merged'])
                else:
                    spectrums_out.append(group_small['spectrum_merged'])
    write_mgf_l(spectrums_out)
    pass


def out_per_pepmass_percent():
    ifpath = config['mgf_fpath'] + ".hm.mgf"
    print('ifpath', ifpath)
    spectrums = get_mgf(ifpath, use_index=config['use_index'], show_progress=True)
    print('len(spectrums)', len(spectrums))

    spectrums.sort(key=lambda x: x['params']['pepmass'][1])
    ofpath = config['mgf_fpath'] + ".hm_part.pepmass.txt"
    with open(ofpath, 'w') as ofd:
        ofd.write(f'mgf_fpath={ifpath}\n')
        ofd.write(f'len(spectrums)={len(spectrums)}\n')
        for spectrum in spectrums:
            pepmass = spectrum['params']['pepmass']
            ofd.write(f'pepmass={pepmass[0]} {pepmass[1]}\n')
            # print(pepmass)
    cnt = int(len(spectrums) * config['out_per_pepmass_percent'])
    print('cnt', cnt)
    spectrums_out = spectrums[-cnt:]
    print('len(spectrums_out)', len(spectrums_out))
    ofpath = config['mgf_fpath'] + ".hm_part.mgf"
    write_mgf_l(spectrums_out, ofpath=ofpath)
    pass


def mgf_only_filter_norm_merge():
    fpaths = config['mgf_fpaths_only_filter_norm_merge']
    for fpath in fpaths:
        print('mgf_fpath', fpath)
        spectrums = get_mgf(fpath, use_index=config['use_index'], show_progress=True)
        print('len(spectrums)', len(spectrums))

        groups_pepmass0 = group_by_pepmass0(spectrums)
        print('group_by_cnt', 'len(groups_pepmass0)', len(groups_pepmass0))
        for i in tqdm(range(len(groups_pepmass0))):
            group_pepmass0 = groups_pepmass0[i]
            group_pepmass0['groups_small'] = group_by_cnt(
                group_pepmass0['spectrums'],
                pepmass_0=group_pepmass0['pepmass_0'],
                pepmass_group_cnt=len(group_pepmass0['spectrums'])
            )
            pass
        print('filter, norm, merge, filter', 'len(groups_pepmass0)', len(groups_pepmass0))
        for i in tqdm(range(len(groups_pepmass0))):
            group_pepmass0 = groups_pepmass0[i]
            for group_small in group_pepmass0['groups_small']:
                len_this_group = group_small['len_this_group']
                for spectrum in group_small['spectrums']:
                    filter_mz_intensity(spectrum)
                for spectrum in group_small['spectrums']:
                    norm_mz_intensity(spectrum)
                group_small['spectrum_merged'] = merge_group(group_small['spectrums'])
                pass
            pass
        write_mgf_all(groups_pepmass0, ofpath_base=fpath)
        spectrums_out = []
        for group_pepmass0 in groups_pepmass0:
            for group_small in group_pepmass0['groups_small']:
                spectrums_out.append(group_small['spectrum_merged'])
        write_mgf_l(spectrums_out, ofpath_base=fpath)
        pass
    pass


if __name__ == '__main__':
    cfg = {
        'mgf_fpaths_only_filter_norm_merge': [
            './data/test.mgf',
            './data/test_2.mgf'
        ],
        'use_index': False,
        'eq_pepmass_0_delta': 0.001,
        'pepmass_group_cnt': 5,
        'filter_intensity_min_rate': 0.005,
        'filter_intensity_type': 'rate_max',  # rate_sum, rate_max
        'norm_intensity_type': 'sum',  # sum, max
        'merge_mz_delta': 0.01,
        'filter_2_has_mz_sp0_range': (72.0758, 72.0858),  # (72.0308, 72.1308),
        'filter_2_has_mz_diff_sp0_range_enable': True,
        'filter_2_has_mz_diff_sp0_range': (46.0005, 46.0105),
        'out_per_pepmass_percent': 0.05,
    }
    update_config_on_main(cfg)

    # mgf_filter_hm()
    # out_per_pepmass_percent()
    mgf_only_filter_norm_merge()
    pass