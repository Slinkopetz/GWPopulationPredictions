import warnings
warnings.filterwarnings("ignore", "Wswiglal-redir-stdio")
from py_packages import*
import numpy as np
import matplotlib.pyplot as plt
from pycbc.detector import Detector, add_detector_on_earth

#load old simulation for population
merger_uni1 = import_dill('MA_BaselineSim_O4_med_spinxzy_starlow_z100_snrcon75_maxfreq500')
d_o = Detector('C1')
add_detector_on_earth("C2", d_o.longitude, d_o.latitude, yangle=0, xlength=40000, ylength=40000)   #poiting north at 40m prototype site

merger_uni1.used_detectors = ['C2']
merger_uni1.PSD_names = ['CE40_pred']
psd_allocation(merger_uni1)
set_adaptive(merger_uni1, snr_contribution=0.75, max_freq_det=500)
simulator(merger_uni1, domain='time', spin ='spin_xyz', m_z_shift=True)
save_as_dill('MA_Sim_CE_med_z100_snrcon75_maxfreq500', merger_uni1)

print('CE Simulation finished')
