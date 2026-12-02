import numpy as np
import popsummary
from scipy import integrate
from scipy import interpolate
from scipy.optimize import minimize_scalar
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from astropy.cosmology import Planck18
import astropy.constants as const
from pycbc.population.population_models import *
from lal import gpstime
from datetime import timedelta
from py_packages.paper_fun import gwtc4_get_params, gwtc4_spindata_trans
from py_packages.cosmology_op import covol_term_R_gpc3
import os
import logging
import warnings

def disable_warnings():
    logging.getLogger().setLevel(logging.ERROR)
    warnings.filterwarnings("ignore", category=integrate.IntegrationWarning)
    warnings.filterwarnings("ignore", "Wswiglal-redir-stdio")

def uniform_pdf(x):
    return(np.ones(len(x)))

def invtrans_sampling(number_samples, pdf, begin, end, n_vals):
    x = np.linspace(begin, end, n_vals)
    pdf_val = pdf(x)
    dx = x[1] - x[0]
    #cdf = np.zeros_like(x) #right riemannian sum as integral approximation
    #cdf[1:] = np.cumsum(pdf_val[1:]) * dx
    pdf_val = np.array(pdf_val)
    cdf = np.concatenate(([0.0],  np.cumsum(0.5 * (pdf_val[1:] + pdf_val[:-1]) * dx)))  #Use of trapezoid rule/dx as linspace
    cdf /= cdf[-1]
    inv_cdf = interpolate.interp1d(cdf, x, bounds_error=False, fill_value=(x[0],x[-1]))
    sample_list = np.array(inv_cdf(np.random.uniform(0, 1, number_samples))).astype(np.float64)
    return sample_list, pdf, begin, end

#random numbers in CBC sys

def merger_number_starform(merger_uni, functions, all_sys, estimate, model, sim_dur_yr):
    imp_models = {'gwtc4_fullpop4', 'gwtc4_bgp', 'gwtc5_fullpop', 'gwtc5_pxlpop'}
    if model not in imp_models:
        raise ValueError(f"Model '{model} not implemented: Use {', '.join(imp_models)}")

    if estimate == 'low':
        for species in merger_uni.used_species:
            spec = getattr(merger_uni, species)
            spec_func = getattr(functions, species)
            if model == 'gwtc4_fullpop4':
                cum_rate = getattr(spec_func, 'cum_dstarform_low_gwtc4_fullpop4')
            elif model == 'gwtc4_bgp':
                cum_rate = getattr(spec_func, 'cum_dstarform_low_gwtc4_bgp')
            elif model == 'gwtc5_fullpop':
                cum_rate = getattr(spec_func, 'cum_dstarform_low_gwtc5_fullpop')
            elif model == 'gwtc5_pxlpop':
                cum_rate = getattr(spec_func, 'cum_dstarform_low_gwtc5_pxlpop') 
            setattr(spec, 'merger_total_number', np.int32(np.round(cum_rate(merger_uni.redshift))))

    elif estimate== 'med':
        for species in merger_uni.used_species:
            spec = getattr(merger_uni, species)
            spec_func = getattr(functions, species)
            if model == 'gwtc4_fullpop4':
                cum_rate = getattr(spec_func, 'cum_dstarform_med_gwtc4_fullpop4')
            elif model == 'gwtc4_bgp':
                cum_rate = getattr(spec_func, 'cum_dstarform_med_gwtc4_bgp')
            elif model == 'gwtc5_fullpop':
                cum_rate = getattr(spec_func, 'cum_dstarform_med_gwtc5_fullpop')
            elif model == 'gwtc5_pxlpop':
                cum_rate = getattr(spec_func, 'cum_dstarform_med_gwtc5_pxlpop') 
            setattr(spec, 'merger_total_number', np.int32(np.round(cum_rate(merger_uni.redshift))))

    elif estimate == 'high':
        for species in merger_uni.used_species:
            spec = getattr(merger_uni, species)
            spec_func = getattr(functions, species)
            if model == 'gwtc4_fullpop4':
                cum_rate = getattr(spec_func, 'cum_dstarform_high_gwtc4_fullpop4')
            elif model == 'gwtc4_bgp':
                cum_rate = getattr(spec_func, 'cum_dstarform_high_gwtc4_bgp')
            elif model == 'gwtc5_fullpop':
                cum_rate = getattr(spec_func, 'cum_dstarform_high_gwtc5_fullpop')
            elif model == 'gwtc5_pxlpop':
                cum_rate = getattr(spec_func, 'cum_dstarform_high_gwtc5_pxlpop') 
            setattr(spec, 'merger_total_number', np.int32(np.round(cum_rate(merger_uni.redshift))))
    else:
        raise(ValueError('Estimate not implemented: Use low, med, high'))
    merger_uni.merger_total_number = merger_uni.contain_BBH * merger_uni.BBH.merger_total_number + merger_uni.contain_BNS * merger_uni.BNS.merger_total_number + merger_uni.contain_NSBH * merger_uni.NSBH.merger_total_number
     
    if all_sys:
        merger_uni.BBH.merger_simnumber = np.int32(np.round(sim_dur_yr * (merger_uni.contain_BBH * merger_uni.BBH.merger_total_number)))
        merger_uni.BNS.merger_simnumber = np.int32(np.round(sim_dur_yr * (merger_uni.contain_BNS * merger_uni.BNS.merger_total_number)))
        merger_uni.NSBH.merger_simnumber = np.int32(np.round(sim_dur_yr * (merger_uni.contain_NSBH * merger_uni.NSBH.merger_total_number)))

    else:
        merger_uni.BBH.merger_simnumber = np.int32(np.round(sim_dur_yr * (merger_uni.simnumber * (merger_uni.contain_BBH * merger_uni.BBH.merger_total_number / merger_uni.merger_total_number))))
        merger_uni.BNS.merger_simnumber = np.int32(np.round(sim_dur_yr * (merger_uni.simnumber * (merger_uni.contain_BNS * merger_uni.BNS.merger_total_number / merger_uni.merger_total_number))))
        merger_uni.NSBH.merger_simnumber = np.int32(np.round(sim_dur_yr * (merger_uni.simnumber * (merger_uni.contain_NSBH * merger_uni.NSBH.merger_total_number / merger_uni.merger_total_number))))
    merger_uni.simnumber = merger_uni.BBH.merger_simnumber + merger_uni.BNS.merger_simnumber + merger_uni.NSBH.merger_simnumber

def generate_random_config_R(merger_uni, functions, estimate, model, data, all_sys_data, its_nval):
    if data == 'starformation':
        imp_models = {'gwtc4_fullpop4', 'gwtc4_bgp', 'gwtc5_fullpop', 'gwtc5_pxlpop'}
        if model not in imp_models:
            raise ValueError(f"Model '{model} not implemented: Use {', '.join(imp_models)}")
    
        if estimate == 'low':
            for species in merger_uni.used_species:
                spec = getattr(merger_uni, species)
                spec_func = getattr(functions, species)
                if model == 'gwtc4_fullpop4':
                    dist_z = invtrans_sampling(getattr(spec, 'merger_simnumber'), getattr(spec_func, 'den_dstarform_low_gwtc4_fullpop4'), 0, merger_uni.redshift, its_nval)
                elif model== 'gwtc4_bgp':
                    dist_z = invtrans_sampling(getattr(spec, 'merger_simnumber'), getattr(spec_func, 'den_dstarform_low_gwtc4_bgp'), 0, merger_uni.redshift, its_nval)
                elif model== 'gwtc5_fullpop':
                    dist_z = invtrans_sampling(getattr(spec, 'merger_simnumber'), getattr(spec_func, 'den_dstarform_low_gwtc5_fullpop'), 0, merger_uni.redshift, its_nval)
                elif model== 'gwtc5_pxlpop':
                    dist_z = invtrans_sampling(getattr(spec, 'merger_simnumber'), getattr(spec_func, 'den_dstarform_low_gwtc5_pxlpop'), 0, merger_uni.redshift, its_nval)
                setattr(spec, 'dist_in_z', dist_z)

        elif estimate == 'med':
            for species in merger_uni.used_species:
                spec = getattr(merger_uni, species)
                spec_func = getattr(functions, species)
                if model == 'gwtc4_fullpop4':
                    dist_z = invtrans_sampling(getattr(spec, 'merger_simnumber'), getattr(spec_func, 'den_dstarform_med_gwtc4_fullpop4'), 0, merger_uni.redshift, its_nval)
                elif model== 'gwtc4_bgp':
                    dist_z = invtrans_sampling(getattr(spec, 'merger_simnumber'), getattr(spec_func, 'den_dstarform_med_gwtc4_bgp'), 0, merger_uni.redshift, its_nval)
                elif model== 'gwtc5_fullpop':
                    dist_z = invtrans_sampling(getattr(spec, 'merger_simnumber'), getattr(spec_func, 'den_dstarform_med_gwtc5_fullpop'), 0, merger_uni.redshift, its_nval)
                elif model== 'gwtc5_pxlpop':
                    dist_z = invtrans_sampling(getattr(spec, 'merger_simnumber'), getattr(spec_func, 'den_dstarform_med_gwtc5_pxlpop'), 0, merger_uni.redshift, its_nval)
                setattr(spec, 'dist_in_z', dist_z)
        
        elif estimate == 'high':
            for species in merger_uni.used_species:
                spec = getattr(merger_uni, species)
                spec_func = getattr(functions, species)
                if model == 'gwtc4_fullpop4':
                    dist_z = invtrans_sampling(getattr(spec, 'merger_simnumber'), getattr(spec_func, 'den_dstarform_high_gwtc4_fullpop4'), 0, merger_uni.redshift, its_nval)
                elif model== 'gwtc4_bgp':
                    dist_z = invtrans_sampling(getattr(spec, 'merger_simnumber'), getattr(spec_func, 'den_dstarform_high_gwtc4_bgp'), 0, merger_uni.redshift, its_nval)
                elif model== 'gwtc5_fullpop':
                    dist_z = invtrans_sampling(getattr(spec, 'merger_simnumber'), getattr(spec_func, 'den_dstarform_high_gwtc5_fullpop'), 0, merger_uni.redshift, its_nval)
                elif model== 'gwtc5_pxlpop':
                    dist_z = invtrans_sampling(getattr(spec, 'merger_simnumber'), getattr(spec_func, 'den_dstarform_high_gwtc5_pxlpop'), 0, merger_uni.redshift, its_nval)
                setattr(spec, 'dist_in_z', dist_z)


    else:
        script_dir = os.path.dirname(os.path.abspath(__file__))
        if merger_uni.used_species == ['BBH']:

            if data == 'gwtc4_bspline': #wm
                bs_file = os.path.join(script_dir, '..', 'GWTC4','data_release', 'BBHMassSpinRedshift_BSplineIID.h5')
                bs_result = popsummary.popresult.PopulationResult(fname=bs_file)
                bs_z_list, bs_R_z = bs_result.get_rates_on_grids('rate_vs_redshift')
                bs_z_list = bs_z_list[0]
                if merger_uni.redshift < 0:
                    raise(ValueError('z-value negative'))
                elif merger_uni.redshift > bs_z_list[-1]:
                    raise(ValueError('Chose max z-value smaller than', bs_z_list[-1]))
                elif merger_uni.redshift < bs_z_list[0]:
                        raise(ValueError('Redshift to small and not in data'))
                else:
                    #R(z)~z B-Spline GWTC 4.0
                    if estimate == 'low':
                        R_val = np.percentile(bs_R_z, 5, axis=0)
                    elif estimate == 'med':
                        R_val = np.percentile(bs_R_z, 50, axis=0)
                    elif estimate == 'high':
                        R_val = np.percentile(bs_R_z, 95, axis=0)
                    R_func = interpolate.interp1d(bs_z_list, R_val, kind ='zero')
                    dN_dtDdz = lambda z: R_func(z) * covol_term_R_gpc3(z).value
                    number_merger = integrate.quad(dN_dtDdz, bs_z_list[0], merger_uni.redshift)[0]
                    begin_z = bs_z_list[0]

            elif data == 'gwtc4_madau_star':
                print('Only med Version in Paper, low and high are normed to l/h BPL values.')
                powerlaw_file = os.path.join(script_dir, '..', 'GWTC4', 'data_release', 'BBHMassSpinRedshift_BrokenPowerLawTwoPeaks_GaussianComponentSpins_PowerLawRedshift.h5')
                result = popsummary.popresult.PopulationResult(fname=powerlaw_file)
                m_z_list, R_z = result.get_rates_on_grids('redshift')
                m_z_list = m_z_list[0]
                if merger_uni.redshift < 0:
                    raise(ValueError('z-value negative'))
                elif merger_uni.redshift > m_z_list[-1]:
                    raise(ValueError('Chose max z-value smaller than', m_z_list[-1]))
                elif merger_uni.redshift < m_z_list[0]:
                    raise(ValueError('Redshift to small and not in data'))
                else:
                    madau_dickinson = (1 + m_z_list)**2.7 / (1 + ((1+m_z_list)/2.9)**5.6)   #starformation Madau and Dickinson: https://doi.org/10.1146/annurev-astro-081811-125615 p. 48
                    madau_dickinson /= madau_dickinson[0]
                    if estimate == 'low':
                        norm = np.percentile(R_z, 5, axis=0)[0]
                    elif estimate == 'med':
                        norm = np.percentile(R_z, 50, axis=0)[0]
                    elif estimate == 'high':
                        norm = np.percentile(R_z, 95, axis=0)[0]
                    madau_dickinson_paper_normed = madau_dickinson * norm
                    madau_dickinson_paper_normed_interp = interpolate.interp1d(m_z_list, madau_dickinson_paper_normed)
                    dN_dtDdz = lambda z: madau_dickinson_paper_normed_interp(z) * covol_term_R_gpc3(z).value    #starformation paper
                    number_merger = integrate.quad(dN_dtDdz, m_z_list[0], merger_uni.redshift)[0]
                    begin_z = m_z_list[0]

            elif data == 'gwtc4_bpl':
                powerlaw_file = os.path.join(script_dir, '..', 'GWTC4','data_release', 'BBHMassSpinRedshift_BrokenPowerLawTwoPeaks_GaussianComponentSpins_PowerLawRedshift.h5')
                result = popsummary.popresult.PopulationResult(fname=powerlaw_file)
                z_list, R_z_BPL = result.get_rates_on_grids('redshift')
                z_list = z_list[0]
                if merger_uni.redshift < 0:
                    raise(ValueError('z-value negative'))
                elif merger_uni.redshift > z_list[-1]:
                    raise(ValueError('Chose max z-value smaller than', z_list[-1]))
                elif merger_uni.redshift < z_list[0]:
                    raise(ValueError('Redshift to small and not in data'))
                else:
                    if estimate == 'low':
                        R_val_BPL = np.percentile(R_z_BPL, 5, axis=0)
                    elif estimate == 'med':
                        R_val_BPL = np.percentile(R_z_BPL, 50, axis=0)
                    elif estimate == 'high':
                        R_val_BPL = np.percentile(R_z_BPL, 95, axis=0)
                R_func_BPL = interpolate.interp1d(z_list, R_val_BPL)
                dN_dtDdz = lambda z: R_func_BPL(z) * covol_term_R_gpc3(z).value 
                number_merger = integrate.quad(dN_dtDdz, z_list[0], merger_uni.redshift)[0]
                begin_z = z_list[0]

            else:
                raise(NameError('No data available: Use starformation, gwtc4_bspline, gwtc4_madau_star or gwtc4_bpl'))
            
            merger_uni.BBH.merger_total_number = np.int32(np.round(number_merger))
            if all_sys_data:
                merger_uni.BBH.merger_simnumber = merger_uni.BBH.merger_total_number
            else:
                merger_uni.BBH.merger_simnumber = merger_uni.simnumber
            dist_z = invtrans_sampling(merger_uni.BBH.merger_simnumber, dN_dtDdz, begin_z, merger_uni.redshift, its_nval)
            merger_uni.BBH.dist_in_z = dist_z

        else:
            raise(NameError('Only BBH data available: Use starformation instead.'))
        
def ndim_inverse_transform_sampling(sample_number, pdf, pdf_domain, indexing='xy'):#only use if cell volume remains the same
    pdf_domain = np.array(pdf_domain, dtype=np.float64) #assure numpy
    pdf = np.array(pdf, dtype=np.float64)
    ndim = pdf.ndim
    pdf_flat = np.ravel(pdf) #flat pdf
    begin = 0
    end = len(pdf_flat)
    pdf_flat_interp = interpolate.interp1d(np.linspace(begin, end, len(pdf_flat)), pdf_flat, kind='linear')
    cdf = np.cumsum(pdf_flat)   #cdf from pdf (no int as indexes)
    cdf = cdf / cdf[-1]  #norm CDF
    pre_zero = False
    if cdf[0] != 0.0:
        cdf = np.append([0.0], cdf) #puts extra zero in the beginning of cdf
        pre_zero = True
    if cdf[-1] != 1:
        print('Error: CDF was not normed.')
        cdf[-1] = 1.0   #ensure summation to one
    x = np.linspace(0, len(cdf), len(cdf))
    cdf_interp = interpolate.interp1d(x, cdf, kind='linear')    #give cdf out/difficult to integrate
    #plt.plot(x,cdf)
    random_numbers = np.random.uniform(0, 1, sample_number)
    index_random_gridpoint_flat = np.searchsorted(cdf, random_numbers, side='right')    #searches where value is bigger/equal to cdf value between 0 and one/gives out flat index
    #searches the indexes where cdf >= random numbers first/basically inverts cdf when applied to domain
    if pre_zero:
        index_random_gridpoint_flat -= 1 #correct for pre zero
    index_random_gridpoint = np.vstack(np.unravel_index(index_random_gridpoint_flat, pdf.shape)).astype(int)    #back to previous shape
    if indexing == 'xy':    #domain depends on indexing
        if ndim < 2:
            pass
        else:
            index_random_gridpoint[[0,1]] = index_random_gridpoint[[1,0]]   #change dim (fancy ind)
    elif indexing != 'ij':
        raise ValueError("Index either 'ij' or 'xy'")
    samples = np.empty((sample_number, ndim))
    for d in range(ndim):
        ind_clip_last = np.clip(index_random_gridpoint[d], 0, len(pdf_domain[d]) - 2)   #-2 because last cell goes to N, and we start at 0
        cell_start = pdf_domain[d][ind_clip_last]   #cell extent in one dimesion
        cell_end = pdf_domain[d][ind_clip_last + 1]
        delta = cell_end - cell_start
        samples[:,d] = cell_start +  np.random.uniform(0, delta, sample_number) #in the cell uniform distribution
    return samples, pdf_flat_interp, begin, end, index_random_gridpoint_flat, cdf_interp

def generate_random_config_masses(simnum, merger_species, model = 'gwtc4_fullpop4', plot= True):
    #script_dir = os.getcwd()
    script_dir = os.path.dirname(os.path.abspath(__file__))
    if model == 'gwtc4_fullpop4':
        indexing='xy'
        pdb_file = os.path.join(script_dir, '..', 'GWTC4', 'data_release', 'AllCBC_FullPop.h5')
        #pdb_file = os.path.join(script_dir, 'GWTC4', 'data_release', 'AllCBC_FullPop.h5')
        pdb_result = popsummary.popresult.PopulationResult(fname=pdb_file)
        (m1, m2), R = pdb_result.get_rates_on_grids('primary_mass_secondary_mass_joint_median')
        max_mass = 180
        max_ind = np.digitize(max_mass, m1) + 1 #up to first bigger
        R = R[:max_ind, :max_ind]
        m1 = m1[:max_ind]
        m2 = m2[:max_ind]
        R *= np.outer(m1, m2)
        m1_log = np.log(m1)
        m2_log = np.log(m2)
        pdf = R.copy()

    elif model =='gwtc4_bgp':
        indexing='xy'
        bgp_file = os.path.join(script_dir, '..', 'GWTC4','data_release', 'AllCBC_FullPopBGP.h5')
        #bgp_file = os.path.join(script_dir, 'GWTC4','data_release', 'AllCBC_FullPopBGP.h5')
        bgp_result = popsummary.popresult.PopulationResult(fname=bgp_file)
        (bgp_m1, bgp_m2), bgp_R = bgp_result.get_rates_on_grids('ppd_primary_and_secondary_mass')
        max_mass = 180  #no need to cut 179.60167118 is max val
        m1_log = np.log(bgp_m1)
        m2_log = np.log(bgp_m2)
        pdf = bgp_R.copy()

    elif model =='gwtc5_fullpop':   #very high resolution, reading takes some time
        indexing='xy'
        fullpop_dir = os.path.join(script_dir, '..', 'GWTC5', 'popsummary_files', 'production_1_mass_NotchFilterBinnedPairingMassDistribution_redshift_powerlaw_mag_iid_spin_magnitude_gaussian_tilt_iid_spin_orientation_popsummary.h5')
        #fullpop_dir = os.path.join(script_dir, 'GWTC5', 'popsummary_files', 'production_1_mass_NotchFilterBinnedPairingMassDistribution_redshift_powerlaw_mag_iid_spin_magnitude_gaussian_tilt_iid_spin_orientation_popsummary.h5')
        m1m2_fullpop_o4b = popsummary.popresult.PopulationResult(fname=(f'{fullpop_dir}'))
        fullpop_m1m2_grid, fullpop_Rm1m2l, num_hyperpe_draws = m1m2_fullpop_o4b.get_rates_on_grids('primary_mass_secondary_mass_joint_full_posterior', return_attributes='num_hyperpe_draws')
        fullpop_Rm1m2l = fullpop_Rm1m2l.reshape((600, 600, num_hyperpe_draws['num_hyperpe_draws']))
        m1 = fullpop_m1m2_grid[0,:]
        m2 = fullpop_m1m2_grid[1,:]
        m1_grid_fullpop, m2_grid_fullpop = np.meshgrid(fullpop_m1m2_grid[0, :], fullpop_m1m2_grid[1, :])
        fullpop_dRdlogm_rates = fullpop_Rm1m2l * m1_grid_fullpop[:, :, None] * m2_grid_fullpop[:, :, None]
        fullpop_median = np.quantile(fullpop_dRdlogm_rates, 0.5, axis=2)
        #fullpop_uncertainty = (np.quantile(fullpop_dRdlogm_rates, 0.95, axis=2) - np.quantile(fullpop_dRdlogm_rates, 0.05, axis=2))/ fullpop_median 
        #need to cut gwtc5 data (more data then plotted)
        max_mass = 200
        max_ind = np.digitize(max_mass, m1) + 1
        m1 = m1[:max_ind]
        m2 = m2[:max_ind]
        m1_log = np.log(m1)
        m2_log = np.log(m2)
        fullpop_median = fullpop_median[:max_ind, :max_ind]
        pdf = fullpop_median.copy()
        #fullpop_uncertainty = fullpop_uncertainty[:max_ind, :max_ind]
        #unc = fullpop_uncertainty.T

    elif model =='gwtc5_pxlpop':
        indexing='xy'
        pxlpop_dir = os.path.join(script_dir, '..', 'GWTC5','popsummary_files', 'may26_datarelease', 'all_cbc_varcut1', 'all_cbc_varcut1_popsummary.h5')
        #pxlpop_dir = os.path.join(script_dir, 'GWTC5','popsummary_files', 'may26_datarelease', 'all_cbc_varcut1', 'all_cbc_varcut1_popsummary.h5')
        m1m2_pixelpop = popsummary.popresult.PopulationResult(fname=f'{pxlpop_dir}')
        (m1_grid_pixelpop, m2_grid_pixelpop), pixelpop_Rm1m2 = m1m2_pixelpop.get_rates_on_grids('joint_pixelpop_rate')

        #linear scaled/ends at mass 200
        m1_log = m1_grid_pixelpop.reshape(101,101)[:,0]
        m2_log = m2_grid_pixelpop.reshape(101,101)[0,:]
        pixelpop_median = np.quantile(pixelpop_Rm1m2, 0.5, axis=0).reshape(100,100)
        #pixelpop_uncertainty = (np.quantile(pixelpop_Rm1m2, 0.95, axis=0).reshape(100,100) - np.quantile(pixelpop_Rm1m2, 0.05, axis=0).reshape(100,100)) / pixelpop_median

        ## remove regions with m1 > 60 and m2 < 3
        unphysical_inj_indx = np.logical_and(m1_grid_pixelpop.reshape(101,101)>np.log(60), m2_grid_pixelpop.reshape(101,101)<np.log(3))
        pixelpop_median[unphysical_inj_indx[1:, 1:]] = 0
        #pixelpop_uncertainty[unphysical_inj_indx[1:, 1:]] = 0
        #unc = pixelpop_uncertainty.copy()

        max_mass =  200
        pdf = pixelpop_median.T.copy()

    else: 
        imp_models = {'gwtc4_fullpop4', 'gwtc4_bgp', 'gwtc5_fullpop', 'gwtc5_pxlpop'}
        raise(ValueError(f"No model available: Use {', '.join(imp_models)}"))

    pdf_BBH = pdf.copy()
    pdf_BNS = pdf.copy()
    pdf_NSBH = pdf.copy()
        
    NS_cut = np.log(2.5)    #everything bigger than 2.5 is not a Neutron Star/gwtc4 page 18
    ind_m1_NS = np.searchsorted(m1_log, NS_cut, side='right')   #first ind above 2.5 solar masses in m1
    ind_m2_NS = np.searchsorted(m2_log, NS_cut, side='right')

    if indexing=='xy':
        pdf_BBH[:,:ind_m1_NS] = 0
        pdf_BBH[:ind_m2_NS] = 0
        pdf_BNS[:,ind_m1_NS -1:] = 0
        pdf_NSBH[ind_m2_NS - 1:] = 0
        pdf_NSBH[:,:ind_m1_NS - 1] = 0

    elif indexing=='ij':    #m1 oder m2??
        pdf_BBH[:ind_m1_NS] = 0
        pdf_BBH[:,:ind_m2_NS] = 0
        pdf_BNS[ind_m1_NS-1:] = 0
        pdf_NSBH[:,ind_m2_NS-1:] = 0
        pdf_NSBH[:ind_m1_NS - 1] = 0

    else:
        print('method needs indexing info, choose xy or ij')
    if merger_species =='BBH':
        pdf = pdf_BBH
    elif merger_species =='BNS':
        pdf = pdf_BNS
    elif merger_species =='NSBH':
        pdf = pdf_NSBH
    elif merger_species =='total':
        pass
    else:
        raise ValueError('No merger_species defined')
    
    sampling = ndim_inverse_transform_sampling(simnum, pdf, (m1_log, m2_log), indexing=indexing)
    samples_log = sampling[0]
    pdf_flat = np.ravel(pdf)
    begin = 0
    end = len(pdf_flat)
    pdf_flat_interp = interpolate.interp1d(np.linspace(begin, end, len(pdf_flat)), pdf_flat, kind='linear')
    samples = np.exp(samples_log)

    if plot:
        majors = [1,3,10,30,100]
        major_names = ['1','3','10','30','100']
        #xticks=np.log(np.concatenate((np.arange(1,10), np.arange(10,110,10))))
        #m1_log_mesh, m2_log_mesh = np.meshgrid(m1_log, m2_log, indexing=indexing)
        plt.figure()
        plt.title('2d-PDF with random samples')
        plt.xlabel(r'$m_1$ [$M_\odot$]')
        plt.ylabel(r'$m_2$ [$M_\odot$]')
        #plt.pcolormesh(m1_log_mesh, m2_log_mesh, pdf, cmap='inferno',norm=LogNorm(vmin=1e-3, vmax=1e3))
        plt.imshow(pdf, cmap = 'inferno', norm=LogNorm(vmin=1e-3, vmax=1e3), origin='lower', extent=(0,np.log(max_mass),0,np.log(max_mass)))
        plt.colorbar(label=r'$\frac{\mathrm{d}\mathcal{R}}{\mathrm{d}(\ln m_1)\mathrm{d}(\ln m_2)}$ [Gpc${}^{-3}$ yr${}^{-1}$]')
        #plt.xticks(xticks, minor=True)
        #plt.yticks(xticks, minor=True)
        plt.xticks(np.log(np.array(majors)), major_names, minor=False)
        plt.yticks(np.log(np.array(majors)), major_names, minor=False)
        plt.scatter(samples_log[:,0], samples_log[:,1], s=1, alpha=0.5, color= 'turquoise')
    return samples, pdf_flat_interp, begin, end, sampling[4], sampling[5]

#Spin
def generate_random_config_chi_magn(simnum, its_nval=10000, model='gwtc4_gcs'):
    script_dir = os.path.dirname(os.path.abspath(__file__))
    #script_dir = os.getcwd()
    if model =='gwtc4_bsp':
        bps_path = os.path.join(script_dir, '..', 'GWTC4', 'data_release', 'BBHMassSpinRedshift_BSplineIID.h5')
        #bps_path = os.path.join(script_dir, 'GWTC4', 'data_release', 'BBHMassSpinRedshift_BSplineIID.h5')
        result_bspline = popsummary.popresult.PopulationResult(fname=bps_path)
        chi_grid_bspline, chi_rates_bspline   = result_bspline.get_rates_on_grids('p(a)')
        chi, p = gwtc4_spindata_trans(chi_grid_bspline, chi_rates_bspline)

    elif model=='gwtc4_gcs':#gaussian comp spin called default in docs
        default_path = os.path.join(script_dir, '..', 'GWTC4', 'data_release', 'BBHSpin_MagTruncnormIidTiltIsotropicTruncnormNid.h5')
        #default_path = os.path.join(script_dir, 'GWTC4', 'data_release', 'BBHSpin_MagTruncnormIidTiltIsotropicTruncnormNid.h5')
        result_default = popsummary.popresult.PopulationResult(fname=default_path)
        chi_grid_default, chi_rates_default   = result_default.get_rates_on_grids('a')
        chi, p = gwtc4_spindata_trans(chi_grid_default, chi_rates_default)

    elif model=='gwtc5_pxlpop':
        zeval = 0.2
        pixelpop_file = os.path.join(script_dir, '..', 'GWTC5', 'popsummary_files', 'may26_datarelease', 'at_varcut1', 'at_varcut1_popsummary.h5')
        #pixelpop_file = os.path.join(script_dir, 'GWTC5', 'popsummary_files', 'may26_datarelease', 'at_varcut1', 'at_varcut1_popsummary.h5')
        pixelpop_o4b = popsummary.popresult.PopulationResult(fname=f'{pixelpop_file}')
        pixelpop_a_grid, pixelpop_Ra = pixelpop_o4b.get_rates_on_grids('a')
        pixelpop_a_grid = pixelpop_a_grid.reshape(pixelpop_a_grid.size, )
        redshift_factor_pp = (1 + zeval)**(pixelpop_o4b.get_hyperparameter_samples(hyperparameters=['lamb']))
        p = np.quantile(pixelpop_Ra * redshift_factor_pp, 0.5, axis = 0)
        chi = pixelpop_a_grid

    elif model=='gwtc5_default':#this time the name is really default?!
        zeval = 0.2
        o4b_file = os.path.join(script_dir, '..', 'GWTC5', 'popsummary_files', 'gwtc5_updated_default_mmax_mass_TwoPeakBrokenPowerLawSmoothedMassDistribution_redshift_PowerLawRedshift_magnitude_iid_spin_magnitude_gaussian_tilt_iid_spin_orientation_popsummary_result.h5')
        #o4b_file = os.path.join(script_dir, 'GWTC5', 'popsummary_files', 'gwtc5_updated_default_mmax_mass_TwoPeakBrokenPowerLawSmoothedMassDistribution_redshift_PowerLawRedshift_magnitude_iid_spin_magnitude_gaussian_tilt_iid_spin_orientation_popsummary_result.h5')
        strong_bbh_O4b = popsummary.popresult.PopulationResult(fname=f'{o4b_file}')
        strong_bbh_O4b_a_grid, strong_bbh_O4b_Ra = strong_bbh_O4b.get_rates_on_grids('a_1')
        strong_bbh_O4b_a_grid = strong_bbh_O4b_a_grid.reshape((strong_bbh_O4b_a_grid.size, ))
        redshift_factor_strong_bbh_o4b = (1 + zeval)**(strong_bbh_O4b.get_hyperparameter_samples(hyperparameters=['lamb']))
        p = np.quantile(strong_bbh_O4b_Ra * redshift_factor_strong_bbh_o4b, 0.5, axis = 0)
        chi = strong_bbh_O4b_a_grid

    else: 
        imp_models = {'gwtc4_bsp', 'gwtc4_gcs', 'gwtc5_default', 'gwtc5_pxlpop'}
        raise(ValueError(f"No model available: Use {', '.join(imp_models)}"))
    
    chi_start = min(chi)
    chi_end = max(chi)
    pdf_func = interpolate.interp1d(chi, p)
    chi_magn = invtrans_sampling(simnum, pdf_func, chi_start, chi_end, its_nval)
    return chi_magn

def generate_random_config_chi_phi(simnum):
    begin = 0
    end = 2 * np.pi
    chi_phi = np.float64(np.random.uniform(0, 2*np.pi, simnum))
    return chi_phi, uniform_pdf, begin, end

def generate_random_config_chi_theta(simnum): 
    begin = 0
    end = np.pi
    chi_theta = np.arccos(np.float64(np.random.uniform(-1, 1, simnum)))
    pdf = lambda x: np.sin(x)#intinv method: int sin = cos ->inv cos = arccos 
    return chi_theta, pdf, begin, end 

#random numbers system orientation
def generate_random_config_coa(simnum):   #phi_ref/coalescing phase
    begin = 0
    end = 2 * np.pi
    coa_phase = np.float64(np.random.uniform(0, 2*np.pi, simnum))
    return coa_phase, uniform_pdf, begin, end   

def generate_random_config_inc(simnum):  #inclination
    begin = 0
    end = np.pi
    inclination = np.arccos(np.float64(np.random.uniform(-1, 1, simnum)))
    pdf = lambda x: np.sin(x)#intinv method: int sin = cos ->inv cos = arccos 
    return inclination, pdf, begin, end   

def generate_random_config_la(simnum):  #long ascending code 
    begin = 0
    end = 2 * np.pi
    long_asc = np.float64(np.random.uniform(0, 2*np.pi, simnum))
    return long_asc, uniform_pdf, begin, end  

#random numbers for event coordinates
def generate_random_config_gpstime(merger_uni, simnum):
    begin = merger_uni.start_gpstime
    end = merger_uni.end_gpstime
    times = np.float64(np.random.uniform(begin, end, simnum))
    return times, uniform_pdf, begin, end

def generate_random_config_dec(simnum):
    begin = -np.pi/2
    end = np.pi/2
    right_ascension = np.arcsin(np.float64(np.random.uniform(-1, 1, simnum)))
    pdf = lambda x: np.cos(x)#intinv method: int cos = sin ->inv sin = arcsin 
    return right_ascension, pdf, begin, end

def generate_random_config_ra(simnum):
    begin = 0
    end = 2 * np.pi
    declination = np.float64(np.random.uniform(0, 2*np.pi, simnum))
    return declination, uniform_pdf, begin, end

def coa_freq(m1, m2):
    m1 = (m1 * (const.M_sun * const.G / const.c**3)).value#sunmass in geometrized units (sec)
    m2 = (m2 * (const.M_sun * const.G / const.c**3)).value
    chirp_m = (m1*m2)**(3/5) / ((m1+m2)**(1/5))
    tot_mass = m1 + m2
    sym_mass_ratio = m1*m2 / (tot_mass**2)
    return 1 / (8 * chirp_m**(5/8)) * (16 * sym_mass_ratio / tot_mass)**(3/8)

def get_f_start(merger_uni, coa_freq, snr_cont):    #snr contribution from 0 to 1
    f_min = np.inf * np.ones(len(coa_freq))
    for det in merger_uni.used_detectors:
        det_spec = getattr(merger_uni, det)
        freq = getattr(det_spec, 'used_PSD_freq')
        cum_int = getattr(det_spec, 'SNR_intf')
        ind_coafreq_infreq = np.clip(np.searchsorted(freq, coa_freq, side='right') - 1, 0, len(freq) - 1) #coa_freq at these vals in freq
        end_val = cum_int[ind_coafreq_infreq]
        snr_part = (1 - snr_cont) * end_val
        ind_f_min_det = np.clip(np.searchsorted(cum_int, snr_part, side='left') - 1, 0, len(cum_int) - 1)
        f_min_det = freq[ind_f_min_det]
        f_min_det = np.array(f_min_det)
        f_min = np.minimum(f_min, f_min_det)
    return f_min

#set new detectors for simulation in the following way (e.g.):
#set new detectors, psds and psd_allocation(). Then set_adaptive
#(function just for this purpose -> readability of one loop)

def set_adaptive(merger_uni, snr_contribution, max_freq_det): #used if same simulated data with other detector
    for species in merger_uni.used_species:
        spec = getattr(merger_uni, species)
        coa_frequency = coa_freq((1 + getattr(spec, 'dist_in_z')[0])*getattr(spec, 'm1'),(1 + getattr(spec, 'dist_in_z')[0])*getattr(spec, 'm2'))
        f_lower = get_f_start(merger_uni, coa_frequency, snr_cont=snr_contribution)
        max_freq_det_cal = 500 #minimum value
        min_df = 0.1
        for detector in merger_uni.used_detectors:
            det_spec = getattr(merger_uni, detector)
            max_freq_det_cal = max(max_freq_det_cal, getattr(det_spec, 'used_PSD_freq')[-1])
            min_df = min(min_df, min(np.diff(getattr(det_spec, 'used_PSD_freq'))))
        if max_freq_det == None:
            max_freq_det = max_freq_det_cal
        setattr(merger_uni, 'max_freq_det', max_freq_det)
        dt = [1/1000 if freq < 500 else 1/(2 * freq) if freq < max_freq_det else 1/(2*max_freq_det) for freq in coa_frequency]  #max freq is 10000 Hz for psd ET data
        f_final = [freq if freq < max_freq_det else max_freq_det for freq in coa_frequency]   #end of signal at coa_freq
        setattr(spec, 'f_lower', np.array(f_lower, dtype=np.float64))
        setattr(spec, 'delta_t', np.array(dt, dtype=np.float64))
        setattr(spec, 'f_final', np.array(f_final, dtype=np.float64))
        setattr(spec, 'delta_f', min_df * np.ones(getattr(spec, 'merger_simnumber')))

def create_merger_universe(merger_uni, functions, all_sys=False, sim_dur_yr=1.0, estimate ='med', its_nval=10000, data = 'starformation',\
                            model_R = 'gwtc4_fullpop4', model_m = 'gwtc4_fullpop4', model_chi='gwtc4_gcs', adaptive=True, snr_contribution=0.9,\
                                  max_freq_det=None, f_lower=10, delta_t =1/1000, f_final=20000, delta_f=0.005):
    disable_warnings()
    merger_uni.init_merger_species('BBH')
    merger_uni.init_merger_species('BNS')
    merger_uni.init_merger_species('NSBH')
    used_species = []
    if merger_uni.contain_BBH:
        used_species.append('BBH')
    if merger_uni.contain_BNS:
        used_species.append('BNS')
    if merger_uni.contain_NSBH:
        used_species.append('NSBH')
    merger_uni.used_species = used_species
    realsim_number = 0
    merger_total_number = 0
    merger_uni.sim_years = sim_dur_yr
    merger_uni.end_utctime = merger_uni.start_utctime + timedelta(days = (sim_dur_yr * 365))
    merger_uni.end_gpstime = gpstime.utc_to_gps(merger_uni.end_utctime)
    if data =='starformation':
        merger_number_starform(merger_uni, functions, all_sys, estimate, model_R, sim_dur_yr)
    else:
        pass
    generate_random_config_R(merger_uni, functions=functions, estimate=estimate, model=model_R, data=data, all_sys_data = all_sys, its_nval=its_nval)
    for species in used_species:
        spec = getattr(merger_uni, species)
        setattr(spec, 'merger_starttime', generate_random_config_gpstime(merger_uni, getattr(spec, 'merger_simnumber')))
        masses = generate_random_config_masses(getattr(spec, 'merger_simnumber'), species, plot=False, model=model_m)
        setattr(spec, 'masses', masses) #only there to check distribution of random masses
        #test_randomnumber_gen(masses, True, False)BPL_gtwc4.0
        #For the edge cases, caused by rectangular pdf m2 can be > than m1/ Ensure m1>m2 for these edge cases
        setattr(spec, 'm1', np.maximum(masses[0][:,0], masses[0][:,1]))
        setattr(spec, 'm2', np.minimum(masses[0][:,0], masses[0][:,1]))
        #setattr(spec, 'm1', masses[0][:,0])
        #setattr(spec, 'm2', masses[0][:,1])
        if adaptive:
            coa_frequency = coa_freq((1 + getattr(spec, 'dist_in_z')[0]) * masses[0][:,0], (1 + getattr(spec, 'dist_in_z')[0]) * masses[0][:,1])
            f_lower = get_f_start(merger_uni, coa_frequency, snr_cont=snr_contribution)
            #f_lower = [5 if freq < 20 else 10 if freq < 70 else 20 for freq in coa_frequency]  #when coa freq is to small, f_lower gets smaller. Try some values (70Hz is m1,m2=180, z=2) 
            max_freq_det_cal = 500 #minimum value
            min_df = 0.1
            for detector in merger_uni.used_detectors:
                det_spec = getattr(merger_uni, detector)
                max_freq_det_cal = max(max_freq_det_cal, getattr(det_spec, 'used_PSD_freq')[-1])
                min_df = min(min_df, min(np.diff(getattr(det_spec, 'used_PSD_freq'))))
            if max_freq_det == None:
                max_freq_det = max_freq_det_cal
            setattr(merger_uni, 'max_freq_det', max_freq_det)

            dt = [1/1000 if freq < 500 else 1/(2 * freq) if freq < max_freq_det else 1/(2*max_freq_det) for freq in coa_frequency]  #max freq is 10000 Hz for psd ET data
            f_final = [freq if freq < max_freq_det else max_freq_det for freq in coa_frequency]   #end of signal at coa_freq
            setattr(spec, 'f_lower', np.array(f_lower, dtype=np.float64))
            setattr(spec, 'delta_t', np.array(dt, dtype=np.float64))
            setattr(spec, 'f_final', np.array(f_final, dtype=np.float64))
            setattr(spec, 'delta_f', min_df * np.ones(getattr(spec, 'merger_simnumber')))
        else:
            setattr(spec, 'delta_t', delta_t * np.ones(getattr(spec, 'merger_simnumber')))
            setattr(spec, 'f_lower', f_lower * np.ones(getattr(spec, 'merger_simnumber')))
            setattr(spec, 'delta_f', delta_f * np.ones(getattr(spec, 'merger_simnumber')))
            setattr(spec, 'f_final', f_final * np.ones(getattr(spec, 'merger_simnumber')))

        if species=='BBH':
            setattr(spec, 'spin1', [generate_random_config_chi_magn(getattr(spec, 'merger_simnumber'), its_nval=its_nval, model=model_chi), generate_random_config_chi_theta(getattr(spec, 'merger_simnumber')), generate_random_config_chi_phi(getattr(spec, 'merger_simnumber'))])
            setattr(spec, 'spin2', [generate_random_config_chi_magn(getattr(spec, 'merger_simnumber'), its_nval=its_nval, model=model_chi), generate_random_config_chi_theta(getattr(spec, 'merger_simnumber')), generate_random_config_chi_phi(getattr(spec, 'merger_simnumber'))])
        
        else:   #no spin in gwtc4.0 for bns and nsbh
            setattr(spec, 'spin1', [[np.zeros(getattr(spec, 'merger_simnumber')), 0], [np.zeros(getattr(spec, 'merger_simnumber')), 0], [np.zeros(getattr(spec, 'merger_simnumber')), 0]])
            setattr(spec, 'spin2', [[np.zeros(getattr(spec, 'merger_simnumber')), 0], [np.zeros(getattr(spec, 'merger_simnumber')), 0], [np.zeros(getattr(spec, 'merger_simnumber')), 0]])

        setattr(spec, 'dir_ra', generate_random_config_ra(getattr(spec, 'merger_simnumber')))
        setattr(spec, 'dir_dec', generate_random_config_dec(getattr(spec, 'merger_simnumber')))
        setattr(spec, 'ori_coa', generate_random_config_coa(getattr(spec, 'merger_simnumber')))
        setattr(spec, 'ori_inc', generate_random_config_inc(getattr(spec, 'merger_simnumber')))
        setattr(spec, 'ori_la', generate_random_config_la(getattr(spec, 'merger_simnumber')))  

        realsim_number += np.int32(getattr(spec, 'merger_simnumber'))
        merger_total_number += np.int32(getattr(spec, 'merger_total_number'))
    merger_uni.simnumber = realsim_number
    merger_uni.merger_total_number = merger_total_number

