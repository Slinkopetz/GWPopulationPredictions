import warnings
warnings.filterwarnings("ignore", "Wswiglal-redir-stdio")
from py_packages import*
import numpy as np
import matplotlib.pyplot as plt

#Putting the factors in
merger_uni1 = merger_universe()
merger_uni1.redshift = np.float64(100)
check_func(merger_uni1)
func = import_funcs('functions')
merger_uni1.contain_BBH = np.bool(True)
merger_uni1.contain_BNS = np.bool(True)
merger_uni1.contain_NSBH = np.bool(True)
merger_uni1.detection_SNR = np.float64(8)
merger_uni1.used_detectors = ['H1', 'L1', 'V1', 'K1']
merger_uni1.PSD_names = ['O4_pred_ligo', 'O4_pred_ligo', 'O4_pred_virgo', 'O4_pred_kagra']
psd_allocation(merger_uni1)
create_merger_universe(merger_uni1, func, all_sys=True, estimate='med', data='starformation', model_R='gwtc5_fullpop', model_m='gwtc5_fullpop', model_chi='gwtc5_default', max_freq_det=500, adaptive=True, snr_contribution=0.75, its_nval=int(1e6))
simulator(merger_uni1, domain='time', spin ='spin_xyz', m_z_shift=True)
save_as_dill('MA_GWTC5_BaselineSim_O4_med_z100_snrcon75_maxfreq500', merger_uni1)

print('O4 Simulation finished')

merger_uni1.used_detectors = ['E1', 'E2', 'E3']
merger_uni1.PSD_names = ['ET_pred']
psd_allocation(merger_uni1)
set_adaptive(merger_uni1, snr_contribution=0.75, max_freq_det=500)
simulator(merger_uni1, domain='time', spin ='spin_xyz', m_z_shift=True)
save_as_dill('MA_GWTC5_BaselineSim_ET_med_z100_snrcon75_maxfreq500', merger_uni1)

print('ET Simulation finished.')