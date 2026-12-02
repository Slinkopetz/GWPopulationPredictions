import numpy as np
import matplotlib.pyplot as plt
from py_packages.saving import import_funcs

#function for all mergers no snr dependency!
def ov_time_problems(func=None, years=1, print_out=False, rate=None, samples=10000, redshift=100): #thresholds for BBH and BNS in Paper: https://journals.aps.org/prd/pdf/10.1103/PhysRevD.104.044010
    if func == None:
        func = import_funcs('functions')
    #start at zero and end at seconds in time (years)
    t_start = 0
    t_end = years * (60 * 60 * 24 * 365)
    species_arr = ['BBH', 'BNS']
    #species_arr =['BBH']
    timesep_problem = [10**(-1), 10**(-2)]  #BBH, BNS
    if rate == None:
        rate = ['low', 'median', 'high']
        #rate = ['medium']

    problems_all = []
    bins_all = []
    for i,species in enumerate(species_arr):
        spec = getattr(func, species)
        problems_lmh = []
        bins_lmh = []
        for ests in rate:
            if ests == 'low':
                cum_merger = np.int32(years * getattr(spec, 'cum_dstarform_low_fullpop4')(redshift))
            elif ests == 'median':
                cum_merger = np.int32(years * getattr(spec, 'cum_dstarform_med_fullpop4')(redshift))
            elif ests == 'high':
                cum_merger = np.int32(years * getattr(spec, 'cum_dstarform_high_fullpop4')(redshift))
            else:
                raise(ValueError("Mergerate must be: 'low', 'med' or 'high' "))
            
            max_problem_count = 0
            problems = []
            for j in range(samples):
                mergertime_rand = np.sort(np.random.uniform(t_start, t_end, cum_merger))
                mergertime_tdist = np.diff(mergertime_rand)
                problem_count = np.sum(mergertime_tdist < timesep_problem[i])
                problems.append(problem_count/(cum_merger - 1)) #cum_merger-1 is maximum number of problems 
                if max_problem_count < problem_count:
                    max_problem_count = problem_count
            problems_lmh.append(problems)
            bins = np.arange(-0.5, max_problem_count+1, 1) / (cum_merger - 1)
            bins_lmh.append(bins)
        problems_all.append(problems_lmh)
        bins_all.append(bins_lmh)
    
    fig, ax = plt.subplots()
    for i in range(len(problems_all)):
        for j in range(len(rate)):
            H, bine = np.histogram(problems_all[i][j], bins=bins_all[i][j])
            bin_mid = 0.5 * (bins_all[i][j][1:] + bins_all[i][j][:-1])
            ax.plot(bin_mid, H, marker='.', label=f"{species_arr[i]} { rate[j]} rate")
            #ax.hist(problems_all[i][j], bins=bins_all[i][j], histtype='step', lw=2, alpha=1.0, label=f"{species_arr[i]} { rate[j]} rate")
            if print_out:
                ind_max = np.argmax(H)
                print(f"{species_arr[i]} {rate[j]} rate max count at ratio: {bin_mid[ind_max]}")
                print(f"{species_arr[i]} {rate[j]} rate mean ratio: {np.mean(problems_all[i][j]):.5e}")

    ax.legend(fontsize=13)
    ax.grid(True)
    ax.set_axisbelow(True)
    ax.set_xlabel('Ratio Problematic Mergers', fontsize=17)
    ax.set_ylabel('Count', fontsize=17)
    ax.set_title(f"Problems in Merger Time Overlap {samples} samples", fontsize=19)
    ax.tick_params('both', labelsize=14)
    ax.xaxis.get_offset_text().set_fontsize(14)
    ax.yaxis.get_offset_text().set_fontsize(14)
    return ax