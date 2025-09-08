from pyteomics import mgf


def get_mgf(fpath, use_index, show_progress=False, count=None):
    spectrums = []
    cnt = 0
    for spectrum in mgf.read(fpath, use_index=use_index):
        # print(type(spectrum), 'keys', spectrum.keys())
        cnt += 1
        if count is not None:
            if cnt > count:
                break
        if show_progress:
            if cnt % 500 == 0:
                print('cnt', cnt)
        spectrum_i = {}
        spectrum_i['ori_data'] = spectrum
        params = spectrum.get('params', None)
        if params is None:
            raise Exception("no params")
        # print(params)
        spectrum_i['params'] = params
        mz_array = spectrum.get('m/z array', None)
        if mz_array is None:
            raise Exception("no mz_array")
        # print('len', len(mz_array), type(mz_array), mz_array.shape)
        spectrum_i['mz_array'] = mz_array
        intensity_array = spectrum.get('intensity array', None)
        if intensity_array is None:
            raise Exception("no intensity_array")
        # print('len', len(intensity_array), type(intensity_array), intensity_array.shape)
        spectrum_i['intensity_array'] = intensity_array
        charge_array = spectrum.get('charge array', None)
        if charge_array is None:
            raise Exception("no charge_array")
        spectrum_i['charge_array'] = charge_array
        # print('len', len(mz_array), len(intensity_array), len(charge_array))
        spectrums.append(spectrum_i)
    return spectrums


def write_mgf(ofd, spectrum):
    ofd.write(f"BEGIN IONS\n")
    # for key, value in spectrum['params'].items():
    #     ofd.write(f"{key}: {value}\n")
    s_1 = f"TITLE={spectrum['params']['title']}\n"
    ofd.write(s_1)
    s_2 = f"RTINSECONDS={spectrum['params']['rtinseconds']}\n"
    ofd.write(s_2)
    pepmass = spectrum['params']['pepmass']
    if pepmass is None or len(pepmass) <= 0 or pepmass[0] is None:
        s_3 = None
    elif len(pepmass) == 1 or pepmass[1] is None:
        s_3 = f"PEPMASS={pepmass[0]}\n"
    else:
        s_3 = f"PEPMASS={pepmass[0]} {pepmass[1]}\n"
    if s_3:
        ofd.write(s_3)
    charge = spectrum['params'].get('charge', None)
    if charge is not None:
        # raise Exception(f"no charge, {s_1}{s_2}{s_3}")
        if len(charge) != 1:
            raise Exception(f"len(charge)={len(charge)} != 1")
        if charge[0] != 1:
            print(f"charge[0]={charge[0]} != 1")
            # raise Exception(f"charge[0]={charge[0]} != 1")
        s_4 = f"CHARGE={spectrum['params']['charge'][0]}"
        if s_4[-1] != '+':
            s_4 = s_4 + '+'
        s_4 += '\n'
        ofd.write(s_4)
    for i in range(len(spectrum['mz_array'])):
        ofd.write(f"{spectrum['mz_array'][i]} {spectrum['intensity_array'][i]}\n")
    ofd.write(f"END IONS\n")
    pass
