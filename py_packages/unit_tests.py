import numpy as np
import matplotlib.pyplot as plt 
from scipy import integrate
from scipy import stats
from scipy import interpolate
from pycbc.psd.read import from_numpy_arrays
from pycbc.filter.matchedfilter import sigma
from py_packages.wave_geneval import generate_td_waveform, DTFT_fft_abs_posfreq, SNR

def calc_rval(y_rand, y_fun): #for formula see: https://en.wikipedia.org/wiki/Coefficient_of_determination
    ss_res = np.sum((y_rand - y_fun)**2)
    ss_tot = np.sum((y_rand - np.mean(y_rand))**2)
    return np.sqrt(1 - (ss_res / ss_tot))

def test_randomnumber_gen(rand_arr, showplot=False, interp = True): #Ks-test: https://de.wikipedia.org/wiki/Kolmogorow-Smirnow-Test
    test_passed = True
    random_numbers_n = np.array(rand_arr[0])
    ndim = random_numbers_n.ndim
    theo_dist = rand_arr[1]
    theo_start = rand_arr[2]
    theo_end = rand_arr[3]
    if ndim == 1:
        random_numbers = random_numbers_n.copy()
        xlabel = 'random number value'
        if random_numbers[0] < theo_start or random_numbers[-1]>theo_end:
            raise ValueError('Random numbers in wrong domain')
            test_passed = False
        else:
            pass
    else:
        random_numbers = rand_arr[4].copy()
        xlabel = 'index'
    if test_passed: #no need if already failed
        cdf_emp = stats.ecdf(random_numbers)
        x_val = np.array(cdf_emp.cdf.quantiles,dtype=np.float64)
        #we put a start at theo_start at zero by hand in
        cdf_emp_val = np.array(cdf_emp.cdf.probabilities,dtype=np.float64)
        x_val = np.append(np.array([theo_start], dtype=np.float64), x_val)
        cdf_emp_val = np.append(np.array([0], dtype=np.float64), cdf_emp_val)
        x_val = np.append(x_val, np.array([theo_end], dtype=np.float64))
        cdf_emp_val = np.append(cdf_emp_val, np.array([1], dtype=np.float64))
        #if ndim !=1:
        #    x_val -= 1
        #    x_val = np.clip(x_val, 0, x_val[-1])
        cdf_values = []
        x_val_fun = []
        n = int(len(x_val)/100)
        if ndim!= 1:
            norm_cdf = rand_arr[5](x_val)
        elif interp and len(x_val)>100:
            i = 0
            while i < len(x_val):
                x_val_fun.append(x_val[i])
                x_val_int = x_val[:i+1]#goes through all values and int every step
                y_val_int = theo_dist(x_val_int)
                cdf_values.append(integrate.trapezoid(y_val_int,x_val_int))
                #cdf_values.append(integrate.quad(theo_dist, theo_start,x_val[i])[0])
                i += n 
            cdf_values.append(integrate.trapezoid(theo_dist(x_val),x_val))#end values per hand
            x_val_fun.append(x_val[-1])   
            cdf_val = np.asarray(cdf_values)
            x_val_fun = np.asarray(x_val_fun)
            interp_cdf = interpolate.interp1d(x_val_fun, cdf_val, kind='linear')
            cdf_values = interp_cdf(x_val)
            norm_cdf = cdf_values/cdf_values[-1]  
        else:
            for i in range(len(x_val)):
                x_val_int = x_val[:i+1]#goes through all values and int every step
                y_val_int = theo_dist(x_val_int)
                cdf_values.append(integrate.trapezoid(y_val_int,x_val_int))
                #cdf_values.append(integrate.quad(theo_dist, theo_start,x_val[i])[0])
            cdf_values = np.asarray(cdf_values)
            norm_cdf = cdf_values/cdf_values[-1]

        if showplot:
                fig, ax = plt.subplots(figsize=(6,6))
                ax.plot(x_val, norm_cdf, label='CDF from PDF')
                ax.plot(x_val, cdf_emp_val, label='CDF from samples')
                ax.set_title('CDF of PDF and random numbers')
                ax.set_xlabel(xlabel)
                ax.set_ylabel('CDF')
                ax.legend()
                plt.show()
        r = calc_rval(cdf_emp_val, norm_cdf)
        print('Coeffiecient of Determination r:',r)
        ks_test = stats.kstest(cdf_emp_val, norm_cdf)
        print('p-Wert Kolmogorov-Smirnov-Test',ks_test.pvalue)#test normal distribution
        if r < 0.7 or ks_test.pvalue < 0.05:#numbers?
            test_passed = False
            print('Possible Error detected')
        else:
            pass
    else:
        pass
    return test_passed, x_val, norm_cdf, cdf_emp_val

def PyCBC_SNR(proj_waveform, merger_uni, detector, merger_species):
    spec = getattr(merger_uni, merger_species)
    det_spec = getattr(merger_uni, detector)
    freq_len = int(len(proj_waveform)/2) + int(1)
    delta_f = 1.0 / proj_waveform.duration
    if getattr(spec, 'f_lower') < merger_uni.used_PSD_freq[0]:
        print('Error: No PSD data at lowest frequency of signal')
    else:
        pass
    psd = from_numpy_arrays(getattr(det_spec, 'used_PSD_freq'), getattr(det_spec, 'used_PSD_val'), freq_len, delta_f, getattr(spec,'f_lower'))
    h_freqd = proj_waveform.to_frequencyseries()
    SNR = sigma(h_freqd, psd=psd, low_frequency_cutoff=getattr(spec, 'f_lower'))
    return SNR

def test_sim_PyCBC_SNR(merger_uni, domain='td', waveform_model='IMRPhenomXO4a',all_sys = False, ret = False, spin = False):
     test_passed = False
     SNR_all = np.array([])
     PyCBC_SNR_all = np.array([])
     for species in (merger_uni.used_species):
        spec = getattr(merger_uni, species)
        if getattr(spec, 'f_lower') < merger_uni.used_PSD_freq[0]:
            print('Change of f_lower: No PSD data at lowest frequency of signal')
            setattr(spec, 'f_lower', np.float64(merger_uni.used_PSD_freq[0]))
        else:
            pass
        SNR_collection = []
        SNR_coll_PyCBC = []
        #wavegen_problem_spinz_coll = []
        #wavegen_problem_coll = []
        if domain == 'time':
            for sys_number in range(getattr(spec, 'merger_simnumber')):
                SNR_diff_det_coll = []
                SNR_diff_det_coll_PyCBC = []
                wavegen_problem_spinz = False
                wavegen_problem = False
                try:    
                    gen_wave = generate_td_waveform(merger_uni, species, sys_number, spin, model=waveform_model)
                except: 
                    try:
                        wavegen_problem_spinz = True
                        gen_wave = generate_td_waveform(merger_uni, species, sys_number, spin, model=waveform_model, wavegen_problem_spinz=wavegen_problem_spinz)
                    except:
                        wavegen_problem = True
                if wavegen_problem:
                    SNR_alldet = np.float64(0.0)
                    SNR_alldet_PyCBC = np.float64(0.0)
                else:
                    proj_waveform_coll = gen_wave[0]
                    det_num = 0
                    for detector in merger_uni.used_detectors:
                        det_spec = getattr(merger_uni, detector)
                        SNR_diff_det_coll_PyCBC.append(PyCBC_SNR(proj_waveform_coll[det_num], merger_uni, detector, species))
                        time = np.asarray(proj_waveform_coll[det_num].sample_times,dtype=np.float64)
                        strain = np.asarray(proj_waveform_coll[det_num],dtype=np.float64)
                        freq, fft_magn = DTFT_fft_abs_posfreq(strain, time)
                        SNR_sys = SNR(fft_magn, freq, getattr(det_spec, 'used_PSD_val'), getattr(det_spec, 'used_PSD_freq'))
                        SNR_diff_det_coll.append(SNR_sys)
                        det_num += 1
                    SNR_diff_det_coll = np.array(SNR_diff_det_coll, dtype=np.float64)
                #wavegen_problem_spinz_coll.append(wavegen_problem_spinz)
                #wavegen_problem_coll.append(wavegen_problem)
                SNR_alldet = np.linalg.norm(SNR_diff_det_coll)
                SNR_alldet_PyCBC = np.linalg.norm(SNR_diff_det_coll_PyCBC)
                SNR_collection.append(SNR_alldet)    #right combination of SNRs?coincident snr
                SNR_coll_PyCBC.append(SNR_alldet_PyCBC)
        elif domain == 'frequency':
            print('Not implemented')
        else:
            raise(NameError('For the use of time domain wave generation use td and for frequency domain use fd'))
        SNR_collection = np.array(SNR_collection, dtype=np.float64)
        SNR_coll_PyCBC = np.array(SNR_coll_PyCBC,dtype=np.float64)
        SNR_all = np.append(SNR_all, SNR_collection)
        PyCBC_SNR_all = np.append(PyCBC_SNR_all, SNR_coll_PyCBC)
     r = calc_rval(SNR_all, PyCBC_SNR_all)#calc r value of SNR wrt PyCBC snr
     rel_diff = np.abs(PyCBC_SNR_all - SNR_all) / PyCBC_SNR_all
     max_rel_diff = max(rel_diff)
     diff_rel_std = np.std(rel_diff)
     print('Maximum relative difference is:', max_rel_diff)
     print('The standard deviation of relative difference is:', diff_rel_std)
     print('The coeff of determination r is:', r)
     if r > 0.9:
          test_passed = True
     else:
          print('Possible Error in method detected')
     if ret:
          return SNR_all, PyCBC_SNR_all
     else:
          return test_passed
        
#older not used Code, throw out next update

def test_randomnumber_gen_own(rand_arr, showplot=False):#Ks-test: https://de.wikipedia.org/wiki/Kolmogorow-Smirnow-Test
    random_numbers = rand_arr[0]
    theo_dist = rand_arr[1]
    theo_start = rand_arr[2]
    theo_end = rand_arr[3]
    test_passed = True
    if min(random_numbers) < theo_start or max(random_numbers) > theo_end:
        test_passed = False
        print('Error: Numbers are in the wrong region')
    else:
        pass
    if test_passed: #no need if already failed
        x_val = np.sort(random_numbers)
        counts = np.ones(len(random_numbers))
        cumnum_samples = np.cumsum(counts)
        norm_csamples = cumnum_samples/cumnum_samples[-1]
        cdf_values = []
        for i in range(len(x_val)):
            x_val_int = x_val[:i+1]#goes through all values and int every step
            y_val_int = theo_dist(x_val_int)
            cdf_values.append(integrate.trapezoid(y_val_int,x_val_int))
            #cdf_values.append(integrate.quad(theo_dist, theo_start,x_val[i])[0])
        cdf_values = np.asarray(cdf_values)
        norm_cdf = cdf_values/cdf_values[-1]
        if showplot:
                fig = plt.figure(figsize=(6,6))
                plt.plot(x_val, norm_cdf, label='CDF from PDF')
                plt.plot(x_val,norm_csamples, label='CDF from samples')
                plt.title('CDF of PDF and random numbers')
                plt.xlabel('random number value')
                plt.ylabel('CDF')
                plt.legend()
        r = calc_rval(norm_csamples, norm_cdf)
        print('Coeffiecient of Determination r:',r)
        if r < 0.7:
            test_passed = False
            print('Possible Error detected')
        else:
            pass
    else:
        pass
    return test_passed