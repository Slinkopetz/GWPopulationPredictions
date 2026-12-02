import numpy as np
import matplotlib.pyplot as plt
from pycbc.waveform import get_td_waveform, get_fd_waveform
import astropy.units as u
import astropy.constants as const 
from astropy.cosmology import Planck18
from pycbc.detector import add_detector_on_earth, Detector
from pycbc.coordinates import spherical_to_cartesian
import lalsimulation as lalsim
from scipy import interpolate
from scipy import integrate
from scipy.signal import hilbert
import os
from contextlib import redirect_stderr
from tqdm import tqdm

def generate_td_waveform(merger_uni, merger_species, sys_number, spin, m_z_shift, model, wavegen_problem_spinz=False):
    spec = getattr(merger_uni, merger_species)
    if m_z_shift:
        m1 = (1 + getattr(spec, 'dist_in_z')[0][sys_number]) * getattr(spec, 'm1')[sys_number]
        m2 = (1 + getattr(spec, 'dist_in_z')[0][sys_number]) * getattr(spec, 'm2')[sys_number]
    else:
        m1 = getattr(spec, 'm1')[sys_number]
        m2 = getattr(spec, 'm2')[sys_number]

    #if m1+m2 < 20:    #spinxyz is not working for high masses
        #spin =='spin_z'
    #else:
        #pass
    if wavegen_problem_spinz == True:
        spin='spin_z'
    else:
        pass

    if spin=='spin_xyz':
        spin1_x, spin1_y, spin1_z = spherical_to_cartesian(getattr(spec, 'spin1')[0][0][sys_number], getattr(spec, 'spin1')[2][0][sys_number], getattr(spec, 'spin1')[1][0][sys_number])
        spin2_x, spin2_y, spin2_z = spherical_to_cartesian(getattr(spec, 'spin2')[0][0][sys_number], getattr(spec, 'spin2')[2][0][sys_number], getattr(spec, 'spin2')[1][0][sys_number])

    elif spin=='spin_z':#same trafo & set x, y to zero.
        spin1_x, spin1_y, spin1_z = spherical_to_cartesian(getattr(spec, 'spin1')[0][0][sys_number], getattr(spec, 'spin1')[2][0][sys_number], getattr(spec, 'spin1')[1][0][sys_number])
        spin2_x, spin2_y, spin2_z = spherical_to_cartesian(getattr(spec, 'spin2')[0][0][sys_number], getattr(spec, 'spin2')[2][0][sys_number], getattr(spec, 'spin2')[1][0][sys_number])
        spin1_x, spin1_y, spin2_x, spin2_y = 0, 0, 0, 0 

    elif spin =='no_spin':
        spin1_x, spin1_y, spin1_z = 0, 0, 0
        spin2_x, spin2_y, spin2_z = 0, 0, 0
    
    else:
        raise(NameError('Spin variant not implemented'))

    signal_duration = np.float64(lalsim.SimIMRPhenomXASDuration(m1*const.M_sun.value, m2*const.M_sun.value, spin1_z, spin2_z, getattr(spec, 'f_lower')[sys_number]))
    with open(os.devnull, "w") as devnull, redirect_stderr(devnull):    #throws XLAL Errors away, errors get saved elsewhere
        hp, hc = get_td_waveform(approximant = model,
                             mass1 = m1,
                             mass2 = m2,
                             spin1x = spin1_x,
                             spin1y = spin1_y,
                             spin1z = spin1_z,
                             spin2x = spin2_x,
                             spin2y = spin2_y,
                             spin2z = spin2_z,
                             distance = Planck18.luminosity_distance(getattr(spec, 'dist_in_z')[0][sys_number]).value,#distance in mpc (astropy gives mpc and pycbc needs mpc)
                             coa_phase = getattr(spec, 'ori_coa')[0][sys_number],
                             inclination = getattr(spec, 'ori_inc')[0][sys_number],
                             long_asc_nodes = getattr(spec, 'ori_la')[0][sys_number],
                             delta_t = getattr(spec, 'delta_t')[sys_number], #signal_duration/1e+3,   delta t depends now on signal_duration??
                             f_lower = getattr(spec, 'f_lower')[sys_number])
    #signal_duration = np.float64(np.mean((get_duration_from_waveform(hp, hp.delta_t, getattr(spec, 'f_lower')[sys_number]), get_duration_from_waveform(hc, hc.delta_t, getattr(spec, 'f_lower')[sys_number]))))
    #print(m1,m2, spin1_z, spin2_z,getattr(spec, 'f_lower')[sys_number] )
    #print('LALest',lalsim.SimIMRPhenomXASDuration(m1*const.M_sun.value, m2*const.M_sun.value, spin1_z, spin2_z, getattr(spec, 'f_lower')[sys_number]))
    #print('self_est',signal_duration)
    #print('hp_dur', get_duration_from_waveform(hp, hp.delta_t, getattr(spec, 'f_lower')[sys_number]))
    coa_time = np.float64(-(hp.start_time + hc.start_time)/2.0)
    hp.start_time = hc.start_time = getattr(spec, 'merger_starttime')[0][sys_number]   #real starttime now start of 'real signal' below/Rotation Earth
    signal_end = getattr(spec, 'merger_starttime')[0][sys_number] + signal_duration
    declination = getattr(spec, 'dir_dec')[0][sys_number]
    right_ascension = getattr(spec, 'dir_ra')[0][sys_number]
    polarization = 0
    proj_wave_coll = []
    for detector in range(len(merger_uni.used_detectors)):
        det = Detector(merger_uni.used_detectors[detector])
        proj_wave = det.project_wave(hp, hc,  right_ascension, declination, polarization, reference_time=getattr(spec, 'merger_starttime')[0][sys_number])  #reference time only interesting if not lal, but i leave it here
        proj_wave_coll.append(proj_wave)
    return proj_wave_coll, signal_end, coa_time

def generate_fd_waveform(merger_uni, merger_species, sys_number, spin, m_z_shift, model, wavegen_problem_spinz=False):
    spec = getattr(merger_uni, merger_species)
    if m_z_shift:
        m1 = (1 + getattr(spec, 'dist_in_z')[0][sys_number]) * getattr(spec, 'm1')[sys_number]
        m2 = (1 + getattr(spec, 'dist_in_z')[0][sys_number]) * getattr(spec, 'm2')[sys_number]
    else:
        m1 = getattr(spec, 'm1')[sys_number]
        m2 = getattr(spec, 'm2')[sys_number]

    if wavegen_problem_spinz == True:
        spin='spin_z'
    else:
        pass

    if spin=='spin_xyz':
        spin1_x, spin1_y, spin1_z = spherical_to_cartesian(getattr(spec, 'spin1')[0][0][sys_number], getattr(spec, 'spin1')[2][0][sys_number], getattr(spec, 'spin1')[1][0][sys_number])
        spin2_x, spin2_y, spin2_z = spherical_to_cartesian(getattr(spec, 'spin2')[0][0][sys_number], getattr(spec, 'spin2')[2][0][sys_number], getattr(spec, 'spin2')[1][0][sys_number])

    elif spin=='spin_z':#same trafo & set x, y to zero.
        spin1_x, spin1_y, spin1_z = spherical_to_cartesian(getattr(spec, 'spin1')[0][0][sys_number], getattr(spec, 'spin1')[2][0][sys_number], getattr(spec, 'spin1')[1][0][sys_number])
        spin2_x, spin2_y, spin2_z = spherical_to_cartesian(getattr(spec, 'spin2')[0][0][sys_number], getattr(spec, 'spin2')[2][0][sys_number], getattr(spec, 'spin2')[1][0][sys_number])
        spin1_x, spin1_y, spin2_x, spin2_y = 0, 0, 0, 0 

    elif spin =='no_spin':
        spin1_x, spin1_y, spin1_z = 0, 0, 0
        spin2_x, spin2_y, spin2_z = 0, 0, 0
    
    else:
        raise(NameError('Spin variant not implemented'))

    signal_duration = np.float64(lalsim.SimIMRPhenomXASDuration(m1*const.M_sun.value, m2*const.M_sun.value, spin1_z, spin2_z, getattr(spec, 'f_lower')[sys_number]))
    with open(os.devnull, "w") as devnull, redirect_stderr(devnull):    #throws XLAL Errors away, errors get saved elsewhere
        hp, hc = get_fd_waveform(approximant = model,
                             mass1 = m1,
                             mass2 = m2,
                             spin1x = spin1_x,
                             spin1y = spin1_y,
                             spin1z = spin1_z,
                             spin2x = spin2_x,
                             spin2y = spin2_y,
                             spin2z = spin2_z,
                             distance = Planck18.luminosity_distance(getattr(spec, 'dist_in_z')[0][sys_number]).value,#distance in mpc (astropy gives mpc and pycbc needs mpc)
                             coa_phase = getattr(spec, 'ori_coa')[0][sys_number],
                             inclination = getattr(spec, 'ori_inc')[0][sys_number],
                             long_asc_nodes = getattr(spec, 'ori_la')[0][sys_number],
                             delta_f = getattr(spec, 'delta_f')[sys_number], 
                             f_lower = getattr(spec, 'f_lower')[sys_number],
                             f_final = getattr(spec, 'f_final')[sys_number])
    #no coa_time given in fd
    hp.start_time = hc.start_time = getattr(spec, 'merger_starttime')[0][sys_number]   #real starttime now start of 'real signal' below/Rotation Earth
    signal_end = getattr(spec, 'merger_starttime')[0][sys_number] + signal_duration
    declination = getattr(spec, 'dir_dec')[0][sys_number]
    right_ascension = getattr(spec, 'dir_ra')[0][sys_number]
    polarization = 0
    proj_wave_coll = []
    for detector in range(len(merger_uni.used_detectors)):
        det = Detector(merger_uni.used_detectors[detector])
        fp, fc = det.antenna_pattern(right_ascension, declination, polarization, getattr(spec, 'merger_starttime')[0][sys_number])  #detector angle is already included
        proj_wave = (fp * hp + fc * hc)   
        proj_wave_coll.append(proj_wave)
    return proj_wave_coll, signal_end

def get_duration_from_waveform(signal, dt, f_lower, plot=False):
    ana_signal = hilbert(signal)    #hilbert trafo from scipy signal gives analytical signal -> ana = s + ih
    phase = np.unwrap(np.angle(ana_signal))
    frequency = 1/(2 * np.pi) * np.gradient(phase, dt)    #2pif=dphi/dt
    time = np.arange(0, dt*len(signal), dt)
    amp = np.abs(ana_signal)
    cut = int(len(signal)/10)
    frequency_c = frequency[cut:]
    time_c = time[cut:]
    amp_c = amp[cut:]
    f_cut = np.where(frequency_c > f_lower)[0][0]   #to first freq > f_lower delete
    frequency_c = frequency_c[f_cut:]
    time_c = time_c[f_cut:]
    amp_c = amp_c[f_cut:]
    try:
        end_cut = np.where(np.sign(frequency_c)== -1)[0][0]    #from first neg delete
    except:
        try:
            end_cut = np.where(amp_c < 0.1 * amp[0])[0][0]
        except:
            end_cut = len(frequency_c)
    frequency_c = frequency_c[:end_cut]
    time_c = time_c[:end_cut]
    duration = time_c[-1] - time_c[0]

    if plot:
        fig, ax1 = plt.subplots(figsize=(10,5))
        c_ax2 = 'navy'
        ax1.plot(time, frequency, color='red', label='Generated Waveform')
        ax1.plot(time_c, frequency_c, color='green', label='Part with Signal')
        ax1.axhline(f_lower, color='grey', linestyle='--', label='f_lower')
        ax1.plot(np.nan, color=c_ax2, linestyle='--',label='Signal Amplitude')
        ax1.set_ylim(0, max(frequency_c))
        ax1.set_title('Signal in Generated Waveform')
        ax1.set_xlabel('Time [s]')
        ax1.set_ylabel('Frequency [Hz]')
        ax1.legend()
        ax2 = ax1.twinx()
        ax2.plot(time, amp, color=c_ax2, linestyle='--')
        ax2.set_ylabel('Signal Amplitude', color=c_ax2)
        ax2.tick_params(axis='y', labelcolor=c_ax2)
        fig.tight_layout()
    return duration

def DTFT_fft_abs_posfreq(signal, t, withoutzero = True, eq_sp = True,factor2 = False):
    N = len(signal)
    if eq_sp:
        delta_t = t[1] - t[0] #only valid for equal spacing
        fft_values = np.fft.fft(signal) * delta_t #Also shifting to correct order
        freqs = np.fft.fftfreq(N, delta_t)
        if factor2:
            fft_magnitude = 2.0 * np.abs(fft_values[:int(N/2)])
            fft_magnitude[0] = fft_magnitude[0]/2 #correction for zero value
        else:
             fft_magnitude = np.abs(fft_values[:int(N/2)])
        freqs_half = freqs[:int(N/2)]
        if withoutzero:
            freqs_half = freqs_half [1:]
            fft_magnitude = fft_magnitude[1:]
        else: 
            pass
    else:
        print('Not Implemented')
    return np.array(freqs_half,dtype=np.float64), np.array(fft_magnitude,dtype=np.float64)

def interpolate_for_SNR(signal_val, signal_freq, PSD_val, PSD_freq, d_freq_set = False):# interpolation of both to take more percise values
        start_freq = max(signal_freq[0], PSD_freq[0])
        end_freq = min(signal_freq[-1], PSD_freq[-1])
        if d_freq_set:
              d_freq = d_freq_set
        else:
                d_freq = min((signal_freq[1] - signal_freq[0]), (PSD_freq[1] - PSD_freq[0]))
        new_freq = np.linspace(start_freq, end_freq, np.int32(np.abs((end_freq - start_freq) / d_freq) + 1) , endpoint=True)    #linspace, because arange is not stable
        interpolate_signal = interpolate.interp1d(signal_freq, signal_val, kind = 'zero', bounds_error = False, fill_value = 0.0)#else: real val for one and bar for loss precise (basically Riem int)
        interpolate_PSD = interpolate.interp1d(PSD_freq, PSD_val, kind = 'zero', bounds_error = False, fill_value = np.inf)#linear int makes nearly id to PyCBC
        signal_interp = interpolate_signal(new_freq)
        PSD_interp = interpolate_PSD(new_freq)
        return new_freq, signal_interp, PSD_interp

def SNR(FT_signal_abs, signal_freq, PSD_val, PSD_freq):
    freq, signal, PSD = interpolate_for_SNR(FT_signal_abs, signal_freq, PSD_val, PSD_freq)
    Signal_to_Noise_Ratio = np.sqrt(integrate.trapezoid(4 * (signal)**2 / PSD, freq))
    return Signal_to_Noise_Ratio  

def low_freq_factor(merger_uni, species, sys_number, detector):
    spec = getattr(merger_uni, species)
    det_spec = getattr(merger_uni, detector)
    PSD_freq = getattr(det_spec, 'used_PSD_freq')
    cum_int = getattr(det_spec, 'SNR_intf')
    ind_f_lower = np.clip(np.searchsorted(PSD_freq, getattr(spec, 'f_lower')[sys_number], side='left') -1, 0, len(PSD_freq) -1) #one before ind f_lower
    ind_max_freq_det = np.clip(np.searchsorted(PSD_freq, getattr(merger_uni, 'max_freq_det'), side='right') -1, 0, len(PSD_freq) -1)
    val_eval_interv = cum_int[ind_max_freq_det] - cum_int[ind_f_lower]
    if val_eval_interv > 0:
        low_freq_factor = cum_int[ind_f_lower] / (val_eval_interv) #non-eval / eval
    else:   #for the case that we start at the beginning
        low_freq_factor = 0
    return low_freq_factor  

def simulator(merger_uni, domain='time',spin='spin_xyz', m_z_shift=True, waveform_model='IMRPhenomXO4a'):
    if spin=='no_spin':
        print('Info: Spin is set to zero')
    elif spin == 'spin_z':
        print('Info: Spin x and y components are set to zero')
    elif spin =='spin_xyz':
        pass
    else:
        raise(NameError('Spin not implemented'))
    
    for species in merger_uni.used_species:
        print(f'Info: Now starting with mergertype:{species}')
        spec = getattr(merger_uni, species)
        SNR_spec = []
        SNR_spec_corr = []
        detection_spec = []
        wavegen_problem_spinz_coll = []
        wavegen_problem_coll = []
        signal_end = []
        coa_time = []
        if domain =='time':
            for sys_number in tqdm(range(getattr(spec, 'merger_simnumber'))):
                SNR_diff_det_coll = []
                SNR_diff_det_coll_corr = []
                wavegen_problem_spinz = False
                wavegen_problem = False
                try:    #Problem with IMRPhenomXPNR, but works with 'spin_z', so generate_waveform ignores spins in x,y direction
                    gen_wave = generate_td_waveform(merger_uni, species, sys_number, spin, m_z_shift, model=waveform_model)
                except: 
                    try:
                        wavegen_problem_spinz = True
                        gen_wave = generate_td_waveform(merger_uni, species, sys_number, spin, m_z_shift, model=waveform_model, wavegen_problem_spinz=wavegen_problem_spinz)
                    except: #if this still does not work we set the snr to zero and save the info that there is a problem
                        wavegen_problem = True
                if wavegen_problem:
                    SNR_alldet = np.float64(0.0)
                else:
                    signal_end.append(gen_wave[1])
                    coa_time.append(gen_wave[2])
                    proj_waveform_coll = gen_wave[0]
                    det_num = 0
                    for detector in merger_uni.used_detectors:
                        det_spec = getattr(merger_uni, detector)
                        time = np.asarray(proj_waveform_coll[det_num].sample_times,dtype=np.float64)
                        strain = np.asarray(proj_waveform_coll[det_num],dtype=np.float64)
                        freq, fft_magn = DTFT_fft_abs_posfreq(strain, time)
                        SNR_sys = SNR(fft_magn, freq, getattr(det_spec, 'used_PSD_val'), getattr(det_spec, 'used_PSD_freq'))
                        SNR_diff_det_coll.append(SNR_sys)
                        SNR_factor_low = low_freq_factor(merger_uni, species, sys_number, detector)
                        SNR_diff_det_coll_corr.append((1 + SNR_factor_low) * SNR_sys)   #in thesis: (1 + non-eval / eval) = total / eval
                        det_num += 1
                    SNR_diff_det_coll = np.array(SNR_diff_det_coll, dtype=np.float64)
                    SNR_diff_det_coll_corr = np.array(SNR_diff_det_coll_corr, dtype=np.float64)
                    SNR_alldet = np.linalg.norm(SNR_diff_det_coll)
                    SNR_alldet_corr = np.linalg.norm(SNR_diff_det_coll_corr)
                wavegen_problem_spinz_coll.append(wavegen_problem_spinz)
                wavegen_problem_coll.append(wavegen_problem)
                SNR_spec.append(SNR_alldet)
                SNR_spec_corr.append(SNR_alldet_corr)
                if SNR_alldet >= merger_uni.detection_SNR:
                    detection_spec.append(True)
                else:
                    detection_spec.append(False)
            setattr(spec, 'merger_coatime', np.array(coa_time))
        elif domain == 'frequency':
            for sys_number in tqdm(range(getattr(spec, 'merger_simnumber'))):
                SNR_diff_det_coll = []
                SNR_diff_det_coll_corr = []
                wavegen_problem_spinz = False
                wavegen_problem = False
                try:    
                    gen_wave = generate_fd_waveform(merger_uni, species, sys_number, spin, m_z_shift, model=waveform_model)
                except: 
                    try:
                        wavegen_problem_spinz = True
                        gen_wave = generate_fd_waveform(merger_uni, species, sys_number, spin, m_z_shift, model=waveform_model, wavegen_problem_spinz=wavegen_problem_spinz)
                    except:
                        wavegen_problem = True
                if wavegen_problem:
                    SNR_alldet = np.float64(0.0)
                else:
                    signal_end.append(gen_wave[1])
                    proj_waveform_coll = gen_wave[0]
                    det_num = 0
                    for detector in merger_uni.used_detectors:
                        det_spec = getattr(merger_uni, detector)
                        freq = np.asarray(proj_waveform_coll[det_num].sample_frequencies,dtype=np.float64)
                        strain_f = np.asarray(np.abs(proj_waveform_coll[det_num]),dtype=np.float64)
                        SNR_sys = SNR(strain_f, freq, getattr(det_spec, 'used_PSD_val'), getattr(det_spec, 'used_PSD_freq'))
                        SNR_diff_det_coll.append(SNR_sys)
                        SNR_factor_low = low_freq_factor(merger_uni, species, sys_number, detector)
                        SNR_diff_det_coll_corr.append((1 + SNR_factor_low) * SNR_sys)
                        det_num += 1
                    SNR_diff_det_coll = np.array(SNR_diff_det_coll, dtype=np.float64)
                    SNR_diff_det_coll_corr = np.array(SNR_diff_det_coll_corr, dtype=np.float64)
                    SNR_alldet = np.linalg.norm(SNR_diff_det_coll)
                    SNR_alldet_corr = np.linalg.norm(SNR_diff_det_coll_corr)
                wavegen_problem_spinz_coll.append(wavegen_problem_spinz)
                wavegen_problem_coll.append(wavegen_problem)
                SNR_spec.append(SNR_alldet)
                SNR_spec_corr.append(SNR_alldet_corr)
                if SNR_alldet >= merger_uni.detection_SNR:
                    detection_spec.append(True)
                else:
                    detection_spec.append(False)
        else:
            raise(NameError('For the use of time domain wave generation use time and for frequency domain use frequency'))
        
        #saving the values
        setattr(spec, 'SNR', np.array(SNR_spec,dtype=np.float64))
        setattr(spec, 'SNR_corr', np.array(SNR_spec_corr, dtype=np.float64))
        setattr(spec, 'detection', np.array(detection_spec,dtype=np.float64))
        setattr(spec, 'wavegen_problem_spinz', wavegen_problem_spinz_coll)
        setattr(spec, 'wavegen_problem', wavegen_problem_coll)
        setattr(spec, 'merger_endtime', np.array(signal_end))
        print(f'The simulation of mergertype {species} ended with', sum(wavegen_problem_spinz_coll) + sum(wavegen_problem_coll), 'total errors.')
    

def potential_detection(merger_uni, merger_species):
    spec = getattr(merger_uni, merger_species)
    detected = 0
    not_detected = 0
    for sys_number in range(getattr(spec, 'merger_simnumber')):
        if getattr(spec, 'detection')[sys_number]:
            detected += 1
        else:                   #not reallly needed
            not_detected += 1
    ratio_det = detected / getattr(spec, 'merger_simnumber')
    potential_detected = getattr(spec, 'merger_total_number') * ratio_det   #Uncertainties??
    print('Total median number of merger to z:', int(getattr(spec, 'merger_total_number')))
    print('Ratio simulated and total Systems:', getattr(spec, 'merger_simnumber')/getattr(spec, 'merger_total_number'))
    return int(potential_detected)

#do not really need this for ex ET:
def deg_to_rad(deg, min=0):
    return (deg / 180.0 * np.pi) + ((min/60) / 180.0 * np.pi)

def test_det():
    #also possible to change height
    det_long = deg_to_rad(9)#west is neg and east is pos
    det_lat =  deg_to_rad(52)#90deg is north pole and -90 southpole
    det_rot = deg_to_rad(0) #north is 0, then clockwise, if det has not 90 deg xangle
    add_detector_on_earth("Test", det_long, det_lat, yangle=det_rot, xlength=10000, ylength=10000)
    print('added Test detector')