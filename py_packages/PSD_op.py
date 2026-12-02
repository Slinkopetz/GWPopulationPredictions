import numpy as np
import os


def get_psd(psd_name):
    if psd_name=='O1':
        used_PSD_freq, used_PSD_val = load_O1_psd()
    elif psd_name=='O3_L1':
        used_PSD_freq, used_PSD_val = load_O3_L1_psd()
    elif psd_name=='O3_H1':
        used_PSD_freq, used_PSD_val = load_O3_H1_psd()
    elif psd_name=='O4_pred_ligo':
        used_PSD_freq, used_PSD_val = load_O4_pred_ligo_psd()
    elif psd_name=='O4_pred_virgo':
        used_PSD_freq, used_PSD_val = load_O4_pred_virgo_psd()
    elif psd_name=='O4_pred_kagra':
        used_PSD_freq, used_PSD_val = load_O4_pred_kagra_psd()
    elif psd_name=='O5_pred_ligo':
        used_PSD_freq, used_PSD_val = load_O5_ligo_c_psd()
    elif psd_name=='O5_pred_virgo':
        used_PSD_freq, used_PSD_val = load_O5_virgo_psd()
    elif psd_name=='O5_pred_kagra':
        used_PSD_freq, used_PSD_val = load_O5_kagra_psd()
    elif psd_name=='ET_pred':
        used_PSD_freq, used_PSD_val = load_ET_psd(config='ET_sum')
    elif psd_name=='ET_HF_pred':
        used_PSD_freq, used_PSD_val = load_ET_psd(config='ET_HF')
    elif psd_name=='ET_LF_pred':
        used_PSD_freq, used_PSD_val = load_ET_psd(config='ET_LF')
    elif psd_name=='CE40_pred':
        used_PSD_freq, used_PSD_val = load_CE40_psd()
    else:
        raise ValueError("No PSD data available.")
    return used_PSD_freq, used_PSD_val

def psd_allocation(merger_uni):
    if len(merger_uni.PSD_names)==1:    #if only one psd is given use this for all det
        merger_uni.PSD_names = merger_uni.PSD_names * len(merger_uni.used_detectors)
    i = 0
    for det in merger_uni.used_detectors:
        merger_uni.init_merger_species(det)
        det_spec = getattr(merger_uni, det)
        PSD_freq, PSD_val = get_psd(merger_uni.PSD_names[i])
        strain_prop = PSD_freq**(-7/3) / PSD_val
        cum_int = np.concatenate(([0.0], np.sqrt(np.cumsum(0.5 * (strain_prop[1:] + strain_prop[:-1]) * np.diff(PSD_freq)))))  #trapezoid formula/sqrt for SNR prop
        setattr(det_spec, 'used_PSD_freq', PSD_freq)
        setattr(det_spec, 'used_PSD_val', PSD_val)
        setattr(det_spec, 'SNR_intf', cum_int)   
        i +=1

def load_O1_psd():#https://dcc.ligo.org/public/0158/P1900011/001/GWTC1_GW150914_PSDs.dat
    script_dir = os.path.dirname(os.path.abspath(__file__))
    file_path = os.path.join(script_dir, '..', 'PSD_data', 'O1_publicdata', 'GWTC1_GW150914_PSDs.dat')
    data = np.loadtxt(file_path)
    frequencies_PSD = np.array(data[:,0],dtype=np.float64)
    PSD_LH = np.array(data[:,1], dtype=np.float64)
    #PSD_LL = np.array(data[:,2], dtype=np.float64)
    return frequencies_PSD, PSD_LH

def load_O3_L1_psd():#https://dcc.ligo.org/public/0170/G2001365/001/O3-L1-C01-1262141640.0_sensitivity_strain_asd.txt
    script_dir = os.path.dirname(os.path.abspath(__file__))
    file_path = os.path.join(script_dir, '..','PSD_data', 'O3b_L1_publicdata', 'O3-L1-C01-1262141640.0_sensitivity_strain_asd.txt')
    data = np.loadtxt(file_path)
    frequencies_PSD = np.array(data[:,0],dtype=np.float64)
    PSD_O3_L1 = np.array(data[:,1]**2,dtype=np.float64)#asd given so sq
    return frequencies_PSD, PSD_O3_L1

def load_O3_H1_psd():#https://dcc.ligo.org/public/0170/G2001364/001/O3-H1-C01-1262197260.0_sensitivity_strain_asd.txt
    script_dir = os.path.dirname(os.path.abspath(__file__))
    file_path = os.path.join(script_dir, '..','PSD_data', 'O3b_H1_publicdata', 'O3-H1-C01-1262197260.0_sensitivity_strain_asd.txt')
    data = np.loadtxt(file_path)
    frequencies_PSD = np.array(data[:,0],dtype=np.float64)
    PSD_O3_H1 = np.array(data[:,1]**2,dtype=np.float64)#asd given so sq
    return frequencies_PSD, PSD_O3_H1

def load_O4_pred_ligo_psd():#https://dcc.ligo.org/public/0180/T2200043/003/aligo_O4high.txt
    script_dir = os.path.dirname(os.path.abspath(__file__))
    file_path = os.path.join(script_dir, '..','PSD_data', 'O4_publicdata_proj', 'aligo_O4high.txt')
    data = np.loadtxt(file_path)
    frequencies_PSD = np.array(data[:,0],dtype=np.float64)
    PSD_O4_pred_ligo = np.array(data[:,1]**2,dtype=np.float64)#asd given so sq
    return frequencies_PSD, PSD_O4_pred_ligo

def load_O4_pred_virgo_psd():#https://dcc.ligo.org/public/0180/T2200043/003/avirgo_O4high_NEW.txt
    script_dir = os.path.dirname(os.path.abspath(__file__))
    file_path = os.path.join(script_dir, '..','PSD_data', 'O4_publicdata_proj', 'avirgo_O4high_NEW.txt')
    data = np.loadtxt(file_path)
    frequencies_PSD = np.array(data[:,0],dtype=np.float64)
    PSD_O4_pred_virgo = np.array(data[:,1]**2,dtype=np.float64)#asd given so sq
    return frequencies_PSD, PSD_O4_pred_virgo

def load_O4_pred_kagra_psd():#https://dcc.ligo.org/public/0180/T2200043/003/kagra_10Mpc.txt
    script_dir = os.path.dirname(os.path.abspath(__file__))
    file_path = os.path.join(script_dir, '..','PSD_data', 'O4_publicdata_proj', 'kagra_10Mpc.txt')#10Mpc used for high sen simulations
    data = np.loadtxt(file_path)
    frequencies_PSD = np.array(data[:,0],dtype=np.float64)
    PSD_O4_pred_kagra = np.array(data[:,1]**2,dtype=np.float64)#asd given so sq
    return frequencies_PSD, PSD_O4_pred_kagra

def load_O5_virgo_psd():#https://dcc.ligo.org/public/0180/T2200043/003/avirgo_O5low_NEW.txt low noise, high range
    script_dir = os.path.dirname(os.path.abspath(__file__))
    file_path = os.path.join(script_dir, '..','PSD_data', 'O5_publicdata_proj', 'avirgo_O5low_NEW.txt')
    data = np.loadtxt(file_path)
    frequencies_PSD = np.array(data[:,0],dtype=np.float64)
    PSD_O5_virgo = np.array(data[:,1]**2,dtype=np.float64)#asd given so sq/last run with best psd
    return frequencies_PSD, PSD_O5_virgo

def load_O5_ligo_c_psd():#https://dcc.ligo.org/cgi-bin/DocDB/ShowDocument?.submit=Identifier&docid=T2500310&version= 
    script_dir = os.path.dirname(os.path.abspath(__file__))
    file_path = os.path.join(script_dir, '..','PSD_data', 'O5_publicdata_proj', 'O5StrainCurves_freqabc_ligo.txt')
    data = np.loadtxt(file_path)
    frequencies_PSD = np.array(data[:,0],dtype=np.float64)
    #PSD_O5_a = np.array(data[:,1]**2,dtype=np.float64)
    #PSD_O5_b = np.array(data[:,2]**2,dtype=np.float64)
    PSD_O5_c = np.array(data[:,3]**2,dtype=np.float64)#asd given so sq/last run with best psd
    return frequencies_PSD, PSD_O5_c

def load_O5_kagra_psd():#https://dcc.ligo.org/public/0180/T2200043/003/kagra_80Mpc.txt
    script_dir = os.path.dirname(os.path.abspath(__file__))
    file_path = os.path.join(script_dir, '..','PSD_data', 'O5_publicdata_proj', 'kagra_80Mpc.txt')
    data = np.loadtxt(file_path)
    frequencies_PSD = np.array(data[:,0],dtype=np.float64)
    PSD_O5_kagra = np.array(data[:,1]**2,dtype=np.float64)#asd given so sq/last run with best psd
    return frequencies_PSD, PSD_O5_kagra

def load_ET_psd(config):#https://www.et-gw.eu/index.php/etsensitivities#references or rather https://apps.et-gw.eu/tds/?r=14065
    script_dir = os.path.dirname(os.path.abspath(__file__))
    file_path = os.path.join(script_dir, '..','PSD_data', 'ET_publicdata', 'ET-0000A-18_ETDSensitivityCurveTxtFile.txt')
    data = np.loadtxt(file_path)
    frequencies_PSD = np.array(data[:,0],dtype=np.float64)
    PSD_ET_D_LF = np.array(data[:,1]**2,dtype=np.float64)
    PSD_ET_D_HF = np.array(data[:,2]**2,dtype=np.float64)
    PSD_ET_D_sum = np.array(data[:,3]**2,dtype=np.float64)#asd given so sq/last the sum of all noise
    if config == 'ET_sum':
        PSD_val = PSD_ET_D_sum
    elif config == 'ET_LF':
        PSD_val = PSD_ET_D_LF
    elif config == 'ET_HF':
        PSD_val = PSD_ET_D_HF
    else:
        raise(ValueError("ET configuration not implemented: Use 'ET_sum', 'ET_LF' or 'ET_HF'"))
    return frequencies_PSD, PSD_val


def load_CE40_psd():    #https://dcc.cosmicexplorer.org/cgi-bin/DocDB/ShowDocument?.submit=Identifier&docid=T2000017&version=
    script_dir = os.path.dirname(os.path.abspath(__file__))
    file_path = os.path.join(script_dir, '..','PSD_data', 'CE_publicdata', 'cosmic_explorer_strain.txt')
    data = np.loadtxt(file_path)
    frequencies_PSD = np.array(data[:,0],dtype=np.float64)
    PSD_CE_val = np.array(data[:,1]**2,dtype=np.float64)#asd given so sq/last the sum of all noise
    return frequencies_PSD, PSD_CE_val