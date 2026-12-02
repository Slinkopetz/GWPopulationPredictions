import numpy as np
from astropy.cosmology import Planck18
from pycbc.population.population_models import *
from scipy import interpolate
from scipy import integrate
from py_packages.cosmology_op import covol_term_R_mpc3
from py_packages.saving import import_funcs, save_funcs

def get_cumrate(merger_rate, z_arr):
    cum_rate = [0]
    for n in range(len(z_arr) - 1):
        cum_int_rate = integrate.quad(merger_rate, z_arr[n], z_arr[n+1], epsabs= 0.1 * (1/len(z_arr)), limit=1000)
        cum_rate.append(cum_rate[n] + cum_int_rate[0])
    cum_rate = np.array(cum_rate)
    cum_rate_interp = interpolate.interp1d(z_arr, cum_rate)
    return cum_rate_interp

def cal_enter_fun(spec, z_arr, rate_string, den_string, cum_string):
    rate_mpc3 = merger_rate_density(sfr_func = sfr_madau_dickinson_2014, td_model = 'inverse', rho_local = getattr(spec,rate_string) , z_array=z_arr, H0 = Planck18.H0.value , Om0 = Planck18.Om0)    
    rate = lambda z, rate=rate_mpc3: rate(z) * covol_term_R_mpc3(z).value
    #test = coalescence_rate(rate_den=rate_low_fullpop4_mpc3, z_array=z_arr, H0 = Planck18.H0.value , Om0 = Planck18.Om0) 
    #total_rate_upto_redshift(10, rate_high_fullpop4)   #this is the implemented pycbc version of this
    setattr(spec, den_string, rate)
    setattr(spec, cum_string, get_cumrate(rate, z_arr))

def set_mergerspec_functions(saved_func):
    z_arr = np.linspace(0, saved_func.max_z, saved_func.num_points)
    saved_func.init_function_groups('BBH')
    saved_func.init_function_groups('BNS')
    saved_func.init_function_groups('NSBH')
    used_spec = ['BBH', 'BNS', 'NSBH']

    #Values from GWTC 4.0 Population catalogue Table 2, in Mpc⁻3 yr⁻1 https://arxiv.org/abs/2508.18083, 
    saved_func.BBH.low_localrate_gwtc4_fullpop4 = (19 - 5) * 10**(-9)
    saved_func.BBH.low_localrate_gwtc4_bgp = (19 - 5) * 10**(-9)
    saved_func.BBH.med_localrate_gwtc4_fullpop4 = 19 * 10**(-9)
    saved_func.BBH.med_localrate_gwtc4_bgp = 19 * 10**(-9)
    saved_func.BBH.high_localrate_gwtc4_fullpop4 = (19 + 7) * 10**(-9)
    saved_func.BBH.high_localrate_gwtc4_bgp = (19 + 7) * 10**(-9)

    saved_func.BNS.low_localrate_gwtc4_fullpop4 = (89 - 67) * 10**(-9)
    saved_func.BNS.low_localrate_gwtc4_bgp = (49 - 42) * 10**(-9)
    saved_func.BNS.med_localrate_gwtc4_fullpop4 = 89 * 10**(-9)
    saved_func.BNS.med_localrate_gwtc4_bgp = 49 * 10**(-9)
    saved_func.BNS.high_localrate_gwtc4_fullpop4 = (89 + 159) * 10**(-9)
    saved_func.BNS.high_localrate_gwtc4_bgp = (49 + 121) * 10**(-9)

    saved_func.NSBH.low_localrate_gwtc4_fullpop4 = (23 - 13) * 10**(-9)
    saved_func.NSBH.low_localrate_gwtc4_bgp = (30 - 21) * 10**(-9)
    saved_func.NSBH.med_localrate_gwtc4_fullpop4 = 23 * 10**(-9)
    saved_func.NSBH.med_localrate_gwtc4_bgp = 30 * 10**(-9)
    saved_func.NSBH.high_localrate_gwtc4_fullpop4 = (23 + 20) * 10**(-9)
    saved_func.NSBH.high_localrate_gwtc4_bgp = (30 + 54)  * 10**(-9)

    #Values from GWTC 5.0 Population catalogue Table 2, in Mpc⁻3 yr⁻1 https://arxiv.org/abs/2605.27226, 
    saved_func.BBH.low_localrate_gwtc5_fullpop = (36.0 - 8.5) * 10**(-9)
    saved_func.BBH.low_localrate_gwtc5_pxlpop = (37.5 - 9.1) * 10**(-9)
    saved_func.BBH.med_localrate_gwtc5_fullpop = 36.0 * 10**(-9)
    saved_func.BBH.med_localrate_gwtc5_pxlpop = 37.5 * 10**(-9)
    saved_func.BBH.high_localrate_gwtc5_fullpop = (36.0 + 11.1) * 10**(-9)
    saved_func.BBH.high_localrate_gwtc5_pxlpop = (37.5 + 11.9) * 10**(-9)

    saved_func.BNS.low_localrate_gwtc5_fullpop = (59.3 - 43.9) * 10**(-9)
    saved_func.BNS.low_localrate_gwtc5_pxlpop = (23.4 - 18.2) * 10**(-9)
    saved_func.BNS.med_localrate_gwtc5_fullpop = 59.3 * 10**(-9)
    saved_func.BNS.med_localrate_gwtc5_pxlpop = 23.4 * 10**(-9)
    saved_func.BNS.high_localrate_gwtc5_fullpop = (59.3 + 95.4) * 10**(-9)
    saved_func.BNS.high_localrate_gwtc5_pxlpop = (23.4 + 54.7) * 10**(-9)

    saved_func.NSBH.low_localrate_gwtc5_fullpop = (14.2 - 7.5) * 10**(-9)
    saved_func.NSBH.low_localrate_gwtc5_pxlpop = (15.9 - 8.9) * 10**(-9)
    saved_func.NSBH.med_localrate_gwtc5_fullpop = 14.2 * 10**(-9)
    saved_func.NSBH.med_localrate_gwtc5_pxlpop = 15.9 * 10**(-9)
    saved_func.NSBH.high_localrate_gwtc5_fullpop = (14.2 + 12.0) * 10**(-9)
    saved_func.NSBH.high_localrate_gwtc5_pxlpop = (15.9 + 16.9)  * 10**(-9)

    for species in used_spec:
        spec = getattr(saved_func, species)

        cal_enter_fun(spec, z_arr, 'low_localrate_gwtc4_fullpop4', 'den_dstarform_low_gwtc4_fullpop4', 'cum_dstarform_low_gwtc4_fullpop4')
        cal_enter_fun(spec, z_arr, 'low_localrate_gwtc4_bgp', 'den_dstarform_low_gwtc4_bgp', 'cum_dstarform_low_gwtc4_bgp')
        cal_enter_fun(spec, z_arr, 'low_localrate_gwtc5_fullpop', 'den_dstarform_low_gwtc5_fullpop', 'cum_dstarform_low_gwtc5_fullpop')
        cal_enter_fun(spec, z_arr, 'low_localrate_gwtc5_pxlpop', 'den_dstarform_low_gwtc5_pxlpop', 'cum_dstarform_low_gwtc5_pxlpop')
        
        cal_enter_fun(spec, z_arr, 'med_localrate_gwtc4_fullpop4', 'den_dstarform_med_gwtc4_fullpop4', 'cum_dstarform_med_gwtc4_fullpop4')
        cal_enter_fun(spec, z_arr, 'med_localrate_gwtc4_bgp', 'den_dstarform_med_gwtc4_bgp', 'cum_dstarform_med_gwtc4_bgp')
        cal_enter_fun(spec, z_arr, 'med_localrate_gwtc5_fullpop', 'den_dstarform_med_gwtc5_fullpop', 'cum_dstarform_med_gwtc5_fullpop')
        cal_enter_fun(spec, z_arr, 'med_localrate_gwtc5_pxlpop', 'den_dstarform_med_gwtc5_pxlpop', 'cum_dstarform_med_gwtc5_pxlpop')

        cal_enter_fun(spec, z_arr, 'high_localrate_gwtc4_fullpop4', 'den_dstarform_high_gwtc4_fullpop4', 'cum_dstarform_high_gwtc4_fullpop4')
        cal_enter_fun(spec, z_arr, 'high_localrate_gwtc4_bgp', 'den_dstarform_high_gwtc4_bgp', 'cum_dstarform_high_gwtc4_bgp')
        cal_enter_fun(spec, z_arr, 'high_localrate_gwtc5_fullpop', 'den_dstarform_high_gwtc5_fullpop', 'cum_dstarform_high_gwtc5_fullpop')
        cal_enter_fun(spec, z_arr, 'high_localrate_gwtc5_pxlpop', 'den_dstarform_high_gwtc5_pxlpop', 'cum_dstarform_high_gwtc5_pxlpop')

def check_func(merger_uni):
    func = import_funcs('functions')
    if func.max_z < merger_uni.redshift:
        print('Info: Redshift is bigger than implemented. Recalculation might take some time.')
        func.max_z = merger_uni.redshift
        func.num_points = 1000
        set_mergerspec_functions(func)
        save_funcs('functions', func)
    else:
        pass