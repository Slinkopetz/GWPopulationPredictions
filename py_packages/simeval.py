import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as col
import matplotlib.cm as cm
import matplotlib.patches as mpatches
import matplotlib.ticker as mticker
from matplotlib.lines import Line2D
from matplotlib.gridspec import GridSpec
import matplotlib.axes as mplax
from mpl_toolkits.axes_grid1 import make_axes_locatable
import os
from gwpy.table import EventTable
from scipy.stats import gaussian_kde
from scipy.optimize import minimize_scalar
from scipy.optimize import curve_fit
from scipy import interpolate
from scipy.signal import windows
from functools import partial
from pycbc.waveform import get_td_waveform
from pycbc.detector import Detector
from pycbc.coordinates import spherical_to_cartesian
from astropy.cosmology import Planck18
from pycbc.noise import noise_from_psd
from pycbc.types import FrequencySeries
from py_packages.PSD_op import get_psd
from astropy.cosmology import Planck18
import copy
from lal import gpstime

def set_plotparams():
    plt.rcParams.update({

    "text.usetex": True,
    "font.family": "serif",
    "text.latex.preamble": r"""
        \usepackage[T1]{fontenc}
        \usepackage{amsmath}
        \usepackage{amssymb}
        \usepackage{siunitx}
        \sisetup{separate-uncertainty = true}
    """,
    "font.size": 11,
    "axes.labelsize": 10,
    "axes.titlesize": 11,
    "axes.titleweight": "normal",
    
    "figure.figsize": (5.7, 5.7 * 2 / (1 + 5**0.5)), 
    "figure.constrained_layout.use": True,
    "figure.titlesize": 11,

    "figure.constrained_layout.use": True,    
    "figure.constrained_layout.w_pad": 0.1,    
    "figure.constrained_layout.h_pad": 0.1,    
    "figure.constrained_layout.wspace": 0.0,   
    "figure.constrained_layout.hspace": 0.0, 

    "lines.linewidth": 0.8,

    "legend.fontsize": 9,
    "legend.title_fontsize": 10,
    "legend.handlelength": 1.0,   
    "legend.handleheight": 0.7,

    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "xtick.major.width": 0.2,     
    "ytick.major.width": 0.2,    
    "xtick.minor.width": 0.2,    
    "ytick.minor.width": 0.2,
    "xtick.major.size": 1.5,      
    "ytick.major.size": 1.5,

    "axes.linewidth": 0.2,

    "axes.grid": True,            
    "grid.linewidth": 0.2,       
    "grid.color": "gray",         
    "grid.alpha": 0.5,            
    "axes.axisbelow": True})

def get_figsize(scaling=1.0, aspect_ratio=None, text_width= 5.7):
    width = scaling * text_width
    if aspect_ratio is None:
        aspect_ratio = 2 / (1 + 5**0.5) #golden ratio
    height = width * aspect_ratio
    return (width, height)

def default_legend():
    plt.style.use('default') 
    current_legend = mplax.Axes.legend
    def insert_defaults(self, *args, **kwargs):
        try:
            self.ticklabel_format(axis='both', style='sci', scilimits=(-3, 4), useMathText=True)
            x_tick_labels = self.get_xticklabels()
            if x_tick_labels:
                tick_fontsize = x_tick_labels[0].get_fontsize()
                self.xaxis.get_offset_text().set_fontsize(tick_fontsize)
                self.yaxis.get_offset_text().set_fontsize(tick_fontsize)
        except AttributeError:
            pass
        kwargs.setdefault('fontsize', 10)
        leg = current_legend(self, *args, **kwargs)
        if leg is not None:
            leg.handlelength = 1.0
            leg.handleheight = 0.7
            for line in leg.get_lines():
                line.set_linewidth(0.8)
        return leg
    mplax.Axes.legend = insert_defaults

def total(merger_uni, attr_name):
    collection = []
    for species in merger_uni.used_species:
        spec = getattr(merger_uni, species)
        attr = getattr(spec, attr_name)
        collection.append(attr)
    return collection

def SNR_arrsort(merger_uni):
    measured_SNR = np.array([],dtype=np.float64)
    SNR_coll = np.array([],dtype=np.float64)
    for species in merger_uni.used_species:
        spec = getattr(merger_uni, species)
        SNRs = getattr(spec, 'SNR')
        SNR_coll = np.append(SNR_coll, SNRs)
        for i in SNRs:
            if i >= merger_uni.detection_SNR:
                measured_SNR = np.append(measured_SNR, i)
            else:
                pass
    return SNR_coll, measured_SNR

def append_sim(merger_uni1, merger_uni2, adaptive=True):    #appends merger_uni2 data to merger_uni1 object
    sim_dur = merger_uni1.sim_years + merger_uni2.sim_years
    setattr(merger_uni1, 'sim_years', sim_dur)
    merger_uni1.sim_years = sim_dur
    merger_uni1_dur = (merger_uni1.end_utctime - merger_uni1.start_utctime)
    merger_uni1_durs = merger_uni1_dur.total_seconds()
    end_utc = merger_uni1.start_utctime + merger_uni1_dur + (merger_uni2.end_utctime - merger_uni2.start_utctime)
    setattr(merger_uni1, 'end_utctime', end_utc)
    setattr(merger_uni1, 'end_gpstime', gpstime.utc_to_gps(end_utc))
    merger_uni1.end_gpstime = gpstime.utc_to_gps(merger_uni1.end_utctime)
    simnumber = np.int32(merger_uni1.simnumber + merger_uni2.simnumber)
    setattr(merger_uni1, 'simnumber', simnumber)
    merger_total_number = np.int32((merger_uni1.merger_total_number + merger_uni2.merger_total_number))
    setattr(merger_uni1, 'merger_total_number', merger_total_number)
    for species in merger_uni1.used_species:
        spec1 = getattr(merger_uni1, species)
        spec2 = getattr(merger_uni2, species)
        merger_starttime2 = getattr(spec2, 'merger_starttime')[0] + merger_uni1_durs
        merger_starttimes = np.concatenate([getattr(spec1, 'merger_starttime')[0], merger_starttime2])
        
        setattr(spec1, 'merger_starttime', [merger_starttimes, 0])
        merger_coatime2 = getattr(spec2, 'merger_coatime') + merger_uni1_durs
        merger_coatimes = np.concatenate([getattr(spec1, 'merger_coatime'), merger_coatime2])
        setattr(spec1, 'merger_coatime', merger_coatimes)
        merger_endtime2 = getattr(spec2, 'merger_endtime') + merger_uni1_durs
        merger_endtimes = np.concatenate([getattr(spec1, 'merger_endtime'), merger_endtime2])
        setattr(spec1, 'merger_endtime', merger_endtimes)
        merger_simnumber = np.int32(getattr(spec1, 'merger_simnumber') + getattr(spec2, 'merger_simnumber'))
        setattr(spec1, 'merger_simnumber', merger_simnumber)
        merger_total_number = getattr(spec1, 'merger_total_number') + getattr(spec2, 'merger_total_number')
        setattr(spec1, 'merger_total_number', merger_total_number)
        dist_in_z = np.concatenate((getattr(spec1, 'dist_in_z')[0], getattr(spec2, 'dist_in_z')[0]))
        setattr(spec1, 'dist_in_z', [dist_in_z, 0])
        setattr(spec1, 'masses', [])    #every validation should be done for individual sims, arr only for validation
        m1 = np.concatenate((getattr(spec1, 'm1'), getattr(spec2, 'm1')))
        setattr(spec1, 'm1', m1)
        m2 = np.concatenate((getattr(spec1, 'm2'), getattr(spec2, 'm2')))
        setattr(spec1, 'm2', m2)

        spin1_magn = np.concatenate((getattr(spec1, 'spin1')[0][0], getattr(spec2, 'spin1')[0][0]))
        spin1_theta = np.concatenate((getattr(spec1, 'spin1')[1][0], getattr(spec2, 'spin1')[1][0]))
        spin1_phi = np.concatenate((getattr(spec1, 'spin1')[2][0], getattr(spec2, 'spin1')[2][0]))
        setattr(spec1, 'spin1', [[spin1_magn, 0], [spin1_theta, 0], [spin1_phi, 0]])

        spin2_magn = np.concatenate((getattr(spec1, 'spin2')[0][0], getattr(spec2, 'spin2')[0][0]))
        spin2_theta = np.concatenate((getattr(spec1, 'spin2')[1][0], getattr(spec2, 'spin2')[1][0]))
        spin2_phi = np.concatenate((getattr(spec1, 'spin2')[2][0], getattr(spec2, 'spin2')[2][0]))
        setattr(spec1, 'spin2', [[spin2_magn, 0], [spin2_theta, 0], [spin2_phi, 0]])

        dir_dec = np.concatenate((getattr(spec1, 'dir_dec')[0], getattr(spec2, 'dir_dec')[0]))
        setattr(spec1, 'dir_dec', [dir_dec, 0])
        dir_ra = np.concatenate((getattr(spec1, 'dir_ra')[0], getattr(spec2, 'dir_ra')[0]))
        setattr(spec1, 'dir_ra', [dir_ra, 0])
        ori_coa = np.concatenate((getattr(spec1, 'ori_coa')[0], getattr(spec2, 'ori_coa')[0]))
        setattr(spec1, 'ori_coa', [ori_coa, 0])
        ori_inc = np.concatenate((getattr(spec1, 'ori_inc')[0], getattr(spec2, 'ori_inc')[0]))
        setattr(spec1, 'ori_inc', [ori_inc, 0])
        ori_la = np.concatenate((getattr(spec1, 'ori_la')[0], getattr(spec2, 'ori_la')[0]))
        setattr(spec1, 'ori_la', [ori_la, 0])
        SNR = np.concatenate((getattr(spec1, 'SNR'), getattr(spec2, 'SNR')))
        setattr(spec1, 'SNR', SNR)
        SNR_corr = np.concatenate((getattr(spec1, 'SNR_corr'), getattr(spec2, 'SNR_corr')))
        setattr(spec1, 'SNR_corr', SNR_corr)
        detection = np.concatenate((getattr(spec1, 'detection'), getattr(spec2, 'detection')))
        setattr(spec1, 'detection', detection)
        wavegen_problem_spinz = getattr(spec1, 'wavegen_problem_spinz') + getattr(spec2, 'wavegen_problem_spinz')
        setattr(spec1, 'wavegen_problem_spinz', wavegen_problem_spinz)
        wavegen_problem = getattr(spec1, 'wavegen_problem') + getattr(spec2, 'wavegen_problem')
        setattr(spec1, 'wavegen_problem', wavegen_problem)

        if adaptive:
            f_lower = np.concatenate((getattr(spec1, 'f_lower'), getattr(spec2, 'f_lower')))
            delta_t = np.concatenate((getattr(spec1, 'delta_t'), getattr(spec2, 'delta_t')))
            f_final = np.concatenate((getattr(spec1, 'f_final'), getattr(spec2, 'f_final')))
            delta_f = np.concatenate((getattr(spec1, 'delta_f'), getattr(spec2, 'delta_f')))
        else:
            f_lower = [getattr(spec1, 'f_lower'), getattr(spec2, 'f_lower')]
            delta_t = [getattr(spec1, 'delta_t'), getattr(spec2, 'delta_t')]
            f_final = [getattr(spec1, 'f_final'), getattr(spec2, 'f_final')]
            delta_f = [getattr(spec1, 'delta_f'), getattr(spec2, 'delta_f')]
        setattr(spec1, 'f_lower', f_lower)
        setattr(spec1, 'delta_t', delta_t)
        setattr(spec1, 'f_final', f_final)
        setattr(spec1, 'delta_f', delta_f)
    
def append_list(merger_unis):
    for i in range(len(merger_unis)-1):
        append_sim(merger_unis[0], merger_unis[i+1])

def plot_violin_speclen(merger_uni, SNR_corr=True, SNR_thr=0):
    if SNR_corr:
        SNR_string = 'SNR_corr'
    else:
        SNR_string = 'SNR'
    SNR_coll = []
    duration_coll = []
    for species in merger_uni.used_species:
        spec = getattr(merger_uni, species)
        duration_coll.append(getattr(spec, 'merger_endtime') - getattr(spec, 'merger_starttime')[0])
        SNR_coll.append(getattr(spec, SNR_string))
    fig, ax = plt.subplots()
    pos = np.linspace(0 , len(merger_uni.used_species)-1, len(merger_uni.used_species))
    violins = ax.violinplot(duration_coll, pos, showmeans=False, showextrema=True, showmedians=True)
    
    if len(merger_uni.used_species)==3:
        color = ['blue', 'red', 'green']

        for i, body in enumerate(violins['bodies']):
            body.set_facecolor(color[i])
            body.set_alpha(0.7)
    
        for key in ['cmedians', 'cmins', 'cmaxes', 'cbars']:
            violins[key].set_color('black')
    else:
        raise(ValueError("Please use BBH, BNS and NSBH"))
    
    ax.set_xticks(pos, merger_uni.used_species)
    ax.set_title(r'Signal Duration by Merger Type')
    ax.set_ylabel(r'Signal Duration [\unit{\second}]')
    return ax

def two_ov_specplot(counts, species):
    species_coll = []
    for i in range(len(counts)):
        if counts[i] == 2:
            species_coll.append(species[i])
    count_dic = {}
    for spec1, spec2 in species_coll:
        if spec1 <= spec2:
            z = (spec1, spec2)
        else:
            z = (spec2, spec1)
        count_dic[z]= count_dic.get(z, 0) + 1
    combins = list(count_dic.keys())    # all possible combinations
    combins = sorted(combins, key=lambda x: count_dic[x], reverse=True) #sorts them from high to low
    count_combin_arr = [count_dic[i] for i in combins]

    fig, ax = plt.subplots()
    labels = [r' \& '.join(i) for i in combins]   #labels for all combinations
    ax.bar(labels, count_combin_arr, color='green')
    ax.tick_params(axis='x', labelrotation=45)
    ax.set_yscale('log')
    ax.set_title(r'Overlapping Merger Types') #for two overlaps
    ax.set_ylabel(r'Count')
    ax.grid(True)
    #ax.grid(axis='y')
    ax.set_axisbelow(False)
    return ax

def get_overlapdata_idx(merger_uni, merger_spec=['BBH', 'BNS', 'NSBH'], SNR_corr=True, SNR_thr=0): #div in intervals
    signal_start = np.array([],dtype=np.float64)
    signal_end = np.array([],dtype=np.float64)
    SNR_coll = np.array([],dtype=np.float64)
    species_arr = np.array([], dtype=np.int16)
    spec_ind = np.array([], dtype=np.int32)
    species_dict = []
    if SNR_corr:
        SNR_string = 'SNR_corr'
    else:
        SNR_string = 'SNR'
    i = 0
    for species in merger_spec:
        spec = getattr(merger_uni, species)
        signal_start = np.append(signal_start, getattr(spec, 'merger_starttime')[0])
        signal_end = np.append(signal_end, getattr(spec, 'merger_endtime'))
        SNR_coll = np.append(SNR_coll, getattr(spec, SNR_string))
        species_arr = np.append(species_arr, np.array(getattr(spec, 'merger_simnumber')*[i], dtype=np.int32))    #kind of merger saved as int
        species_dict.append(species)
        spec_ind = np.append(spec_ind, np.array(np.arange(0, getattr(spec, 'merger_simnumber'), 1), dtype=np.int32))
        i += 1
    ind = np.array(np.arange(0, len(signal_start), 1), dtype=np.int32)
    start = []
    end = []
    species = []
    spec_evind = [] #species dependend index
    evind = []  #index in large set
    for i in range(len(SNR_coll)):
        if SNR_coll[i] >= SNR_thr:
            start.append(signal_start[i])
            end.append(signal_end[i])
            species.append(species_arr[i])
            spec_evind.append(spec_ind[i])
            evind.append(ind[i])
    intervals = np.column_stack((start, end, species, spec_evind, evind))
    intervals = intervals[np.argsort(intervals[: , 0])] #sort for starttimes
    events = []
    event_number = 0
    for s, e, spe, spe_idx, idx in intervals:
        #print(getattr(getattr(merger_uni, species_dict[int(spe)]), SNR_string)[int(spe_idx)])
        events.append((s, +1, spe, spe_idx, idx, event_number))
        events.append((e, -1, spe, spe_idx, idx, event_number))
        event_number +=1
    events.sort()

    times = [np.float64(merger_uni.start_gpstime), ]
    current = 0
    spe_current = {}
    spe_idx_current = {}
    idx_current = {}
    counts = [0, ]
    species = [[], ]
    spe_idx = [[], ]
    idx =[[], ]
    for t, delta, spe, spe_ind, ind, event_number in events:  #use of dictionary with event_number
        if delta==1:
            spe_current[event_number] = int(spe)
            spe_idx_current[event_number] = int(spe_ind)
            idx_current[event_number] = int(ind)
        elif delta==-1:
            spe_current.pop(event_number, None)
            spe_idx_current.pop(event_number, None)
            idx_current.pop(event_number, None)
        else:
            raise ValueError('Problem in delta generation')
        current += delta
        times.append(t)
        counts.append(current)
        species.append([species_dict[i] for i in spe_current.values()])
        spe_idx.append(np.fromiter(spe_idx_current.values(), dtype=np.int32))
        idx.append(np.fromiter(idx_current.values(), dtype=np.int32))
    times.append(np.float64(merger_uni.end_gpstime))
    times = np.array(times)
    counts = np.array(counts)
    return counts, times, species, spe_idx, idx, SNR_coll

def chirp_mass(m1, m2):
    return (m1 * m2)**(3/5) / (m1 + m2)**(1/5)

def read_ov_data_plots(merger_uni, ov_data, SNR_corr=True, m_z=True):  #fetches relevant data, based on older funcs
    if SNR_corr:
        snr_string ='SNR_corr'
    else:
        snr_string = 'SNR'
    counts = ov_data[0]
    times = ov_data[1]
    spec_arr = ov_data[2]
    spec_idx = ov_data[3]
    SNR_coll = ov_data[5]
    snrs = []
    durs = []
    Ms_chirp = []
    for i in range(len(spec_arr)):
        snr_arr = []
        dur_arr = []
        M_chirp_arr = []
        for j in range(len(spec_arr[i])):
            snr_arr.append(getattr(getattr(merger_uni, spec_arr[i][j]), snr_string)[spec_idx[i][j]])
            dur_arr.append(getattr(getattr(merger_uni, spec_arr[i][j]), 'merger_endtime')[spec_idx[i][j]] - getattr(getattr(merger_uni, spec_arr[i][j]), 'merger_starttime')[0][spec_idx[i][j]])
            M_chirp_arr.append((1 + getattr(getattr(merger_uni, spec_arr[i][j]), 'dist_in_z')[0][spec_idx[i][j]])*chirp_mass(getattr(getattr(merger_uni, spec_arr[i][j]), 'm1')[spec_idx[i][j]], getattr(getattr(merger_uni, spec_arr[i][j]), 'm2')[spec_idx[i][j]]))
            #redshifted chirp mass
        snrs.append(snr_arr)
        durs.append(dur_arr)
        Ms_chirp.append(M_chirp_arr)
    return counts, times, snrs, spec_arr, durs, Ms_chirp, SNR_coll

def plot_overlap(counts_list, times_list, labels=None, cmap='viridis'):
    fig, ax = plt.subplots()
    #fig, ax = plt.subplots(figsize=(9, 1 + 1*len(counts_list)))
    n = len(counts_list)
    if labels is None:
        labels = [f"counts {i}" for i in range(n)]


    #find max/min for plot color
    count_min = np.inf
    count_max = 0
    tmin = np.inf
    tmax  = -np.inf
    for i in range(n):
        count_max = max(count_max, np.max(counts_list[i]))
        count_min = min(count_min, np.min(counts_list[i]))
        tmin = min(tmin, times_list[i][0])
        tmax = max(tmax, times_list[i][-1])

    cmap = plt.get_cmap(cmap)
    #continous and discrete colormaps
    if count_max < 50:
        norm = col.BoundaryNorm(np.arange(-0.5, count_max + 1.5, 1), cmap.N) #half shift of color vals
    else:
        norm = col.Normalize(vmin=count_min-0.5, vmax=count_max+0.5)
    #plot distances
    bar_thickness = 0.5
    gap = 0.2
    updown_gap = 0.2

    #create bars
    y_centers = []
    for i in range(n):
        y_low = updown_gap + i * (bar_thickness + gap)
        y_high = y_low + bar_thickness
        y_centers.append((y_low + y_high) / 2)
        ax.pcolormesh(np.asarray(times_list[i]), np.array([y_low, y_high]), [np.asarray(counts_list[i])], cmap=cmap, norm=norm, rasterized=True)

    ax.set_title('Overlap of Signals')
    ax.set_xlim(tmin, tmax)
    ax.set_ylim(0,2*updown_gap + n*(bar_thickness + gap) - gap)  
    ax.set_yticks(y_centers)
    ax.set_yticklabels(labels)
    ax.set_xlabel(r'Time [\unit{\second}]')
    ax.grid(False)

    cax = ax.inset_axes([1.02, 0.0, 0.02, 1.0]) 
    #colorbar
    sm = cm.ScalarMappable(norm=norm, cmap=cmap)
    ticknum = min(6, count_max)
    cbar = fig.colorbar(sm, cax=cax, ax=ax, ticks=np.arange(0, count_max + 1, int(count_max/ticknum)))
    cbar.solids.set_rasterized(True)
    cbar.set_label(r"Count")
    return ax

def plot_overlap_hist(counts_list, log=True, labels=None):
    n = len(counts_list)
    if labels is None:
        labels = [f"counts {i}" for i in range(n)]
    
    hist_maxs = []
    hist_coll = []
    bin_edges_coll = []
    fig, ax = plt.subplots()
    for i in range(n):
        counts = counts_list[i]
        counts = counts[counts > 0]
        bin = np.arange(0.5, np.int32(max(counts)) + 1.5, 1)
        hist, bin_edges = np.histogram(counts, bins=bin)
        hist_coll.append(hist)
        bin_edges_coll.append(bin_edges)
        hist_maxs.append(max(hist))
    ind_sort = np.flip(np.argsort(hist_maxs))   #plot highest bar first
    for i in ind_sort:
        ax.stairs(hist_coll[i], bin_edges_coll[i], fill=True, alpha=0.5, label=labels[i])
    if log:
        ax.set_yscale('log')
    else:
        pass
    #yticks = np.int32(np.logspace(1, np.log(max(hist_maxs)), 10, base=np.e))
    #plt.yticks(yticks, yticks)
    ax.set_title('Histogram of Signalcounts')
    ax.set_xlabel('Number of Present Signals')
    ax.set_ylabel('Count') #count of single Singals and overlaps
    ax.legend()
    return ax

def plot_overlap_bar(counts_list, log=True, labels=None, cols=None, handle_order=None, sort=True, maxnum_ticks=10, alpha=0.5):
    n = len(counts_list)
    if labels is None:
        labels = [f"counts {i}" for i in range(n)]
    else:
        if len(labels) != n:
            raise(ValueError(f"You need to give {n} labels!"))
        else:
            pass

    hist_maxs = []
    hist_coll = []
    bar_x_coll = []
    fig, ax = plt.subplots()
    maxnum_bars = 0
    for i in range(n):
        counts = counts_list[i]
        counts = np.int32(counts[counts > 0])
        bin = np.arange(0.5, np.int32(max(counts)) + 1.5, 1)
        hist, bin_edges = np.histogram(counts, bins=bin)
        bar_x = np.arange(1, np.int32(max(counts)) + 1, 1)
        hist_coll.append(hist)
        bar_x_coll.append(bar_x)
        hist_maxs.append(max(hist))
        max_bar_x = np.max(bar_x)
        if maxnum_bars < max_bar_x:
            maxnum_bars = max_bar_x

    if sort:
        ind_sort = np.flip(np.argsort(hist_maxs))   #plot highest bar first
        for i in ind_sort:
            ax.bar(bar_x_coll[i], hist_coll[i], width=0.5, label=labels[i], alpha=alpha)
    else:
        for i in range(len(hist_coll)):
            if cols == None:
                ax.bar(bar_x_coll[i], hist_coll[i], width=0.5, label=labels[i], alpha=alpha)
            else:
                ax.bar(bar_x_coll[i], hist_coll[i], width=0.5, label=labels[i], alpha=alpha, color=cols[i])

    if maxnum_bars <= maxnum_ticks:
        ax.set_xticks(np.arange(1, maxnum_bars+1))
    ax.xaxis.set_major_locator(mticker.MaxNLocator(integer=True))

    if log:
        ax.set_yscale('log')
    else:
        pass
    #yticks = np.int32(np.logspace(1, np.log(max(hist_maxs)), 10, base=np.e))
    #plt.yticks(yticks, yticks)
    ax.set_title(r'Histogram of Signalcounts')
    ax.set_xlabel(r'Number of Present Signals')
    ax.set_ylabel(r'Count') #count of single Singals and overlaps

    if handle_order == None:
        ax.legend()
    else:
        handles, labels = ax.get_legend_handles_labels()
        ax.legend([handles[idx] for idx in handle_order], [labels[idx] for idx in handle_order], title="List of Simulations:")

    ax.grid(True)
    ax.set_axisbelow(True)
    return ax

def my_kde_bandwidth(obj, fac=1./5):   #from https://docs.scipy.org/doc/scipy/tutorial/stats/kernel_density_estimation.html

    """We use Scott's Rule, multiplied by a constant factor."""

    return np.power(obj.n, -1./(obj.d+4)) * fac


def Kde_SNR_vals(merger_uni, SNR_corr=True, merger_species=['BBH', 'BNS', 'NSBH'], kde_fac=1, to_max_kde_fac=None, data_kde_fac=None, ndata_points=10000):
    script_dir = os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(script_dir, '..', 'GWTC4','GWTC4.0ParaestdataO4', 'IGWN-GWTC4p0-1a206db3d_721-PESummaryTable.hdf5')
    Summary_Table = EventTable.read(path)
    SNR_med_table = Summary_Table['gw_name', 'network_matched_filter_snr_median']
    SNR_data_mean = SNR_med_table.group_by('gw_name').groups.aggregate(np.mean) #Event snr mean overr all waveform models
    SNR_data_mean = SNR_data_mean['network_matched_filter_snr_median'].value
    SNR_measured = []
    SNR_all = np.array([],dtype=np.float64)
    if SNR_corr:
        SNR_string = 'SNR_corr'
    else:
        SNR_string = 'SNR'
    for species in merger_species:
        spec = getattr(merger_uni, species)
        SNRs = getattr(spec, SNR_string)
        SNR_all = np.append(SNR_all, SNRs)
        for SNR in SNRs:
            if SNR >= merger_uni.detection_SNR:
                SNR_measured.append(SNR)
            else:
                pass
    SNR_measured = np.array(SNR_measured)
    SNR_max = max((max(SNR_measured), max(SNR_data_mean)))
    kde_sim_measured = gaussian_kde(SNR_measured, bw_method=partial(my_kde_bandwidth, fac= kde_fac))

    if to_max_kde_fac:
        kde_sim_all = gaussian_kde(SNR_all, bw_method=partial(my_kde_bandwidth, fac=to_max_kde_fac))
    else:
        kde_sim_all = gaussian_kde(SNR_all, bw_method=partial(my_kde_bandwidth, fac= kde_fac))

    if data_kde_fac:
        kde_data_mean = gaussian_kde(SNR_data_mean, bw_method=partial(my_kde_bandwidth, fac= data_kde_fac))
    else:
        kde_data_mean = gaussian_kde(SNR_data_mean, bw_method=partial(my_kde_bandwidth, fac= kde_fac))
        
    neg_kde_sim_measured = lambda snr: -kde_sim_measured(snr)
    max_kde_sim_measured = minimize_scalar(neg_kde_sim_measured, method='Brent')
    #max_kde_sim_measured = shgo(neg_kde_sim_measured, bounds=[(0, SNR_max)],  n=200,  sampling_method='sobol') #global method
    #max_kde_sim_measured = minimize_scalar(neg_kde_sim_measured, bounds=[0, SNR_max],method='bounded') #method that had problems
    #kde_sim_all_normed = lambda snr: kde_sim_all(snr) * kde_sim_measured(merger_uni.detection_SNR)/kde_sim_all(merger_uni.detection_SNR)
    kde_sim_all_normed = lambda snr: kde_sim_all(snr) * kde_sim_measured(max_kde_sim_measured.x[0])/kde_sim_all(max_kde_sim_measured.x[0])    #normed on maximum not on detection
    SNR_plot_vals = np.linspace(0, SNR_max*1.1, ndata_points)
    SNR_plot_tomax = np.linspace(0, max_kde_sim_measured.x[0], ndata_points)
    kde_val_sim_all_normed = kde_sim_all_normed(SNR_plot_tomax)
    kde_val_sim_all_normed[0] = 0.0 #set first val to zero (norm big factor)
    kde_val_sim_measured = kde_sim_measured(SNR_plot_vals)
    kde_val_data_mean = kde_data_mean(SNR_plot_vals)

    return [SNR_plot_vals, SNR_plot_tomax], [kde_val_sim_measured, kde_val_sim_all_normed, kde_val_data_mean]

def Plot_Kde_SNR(Kde_xvals, Kde_yvals, merger_uni, plot_data=True, to_max=True, log=False, plt_thr=True, labels=None):
    if labels is None:
        labels = [f'Simulation with SNR threshold: {merger_uni.detection_SNR}', 'Simulation without threshold (normed on maximum)', 'Data of measured Events', f'SNR threshold: {merger_uni.detection_SNR}']
    else:
        pass
    fig, ax = plt.subplots()
    ax.plot(Kde_xvals[0], Kde_yvals[0], label=labels[0], color='darkblue')
    if to_max:
        ax.plot(Kde_xvals[1], Kde_yvals[1], linestyle='--', color='grey', label=labels[1])
    if plot_data:
        ax.plot(Kde_xvals[0], Kde_yvals[2], label=labels[2], color='orange')
    if log:
        ax.set_yscale('log')
    else:
        pass
    if plt_thr:
        ax.axvline(merger_uni.detection_SNR, linestyle='--', color='maroon', label=labels[3])
    else:
        pass
    ax.legend()
    ax.set_title('KDE for PDF of SNR')
    ax.set_xlabel('SNR')
    ax.set_ylabel('KDE PDF value')
    return ax

def Plot_Kde_SNR_multspec(Kde_xvals_coll, Kde_yvals_coll, merger_uni, merger_spec=['BBH', 'NSBH', 'BNS'], cols=['blue', 'green', 'red'], plot_data=True, to_max=True, plt_thr=True, labels=None): #want input [Kde_xvals1, Kde_xvals2, ...], [Kde_yvals1, Kde_yvals2, ...]
    if labels is None:
        labels = ['Data from GWTC-4.0 (O4a)', f'SNR threshold: {merger_uni.detection_SNR}']
    fig, ax = plt.subplots()
    for i in range(len(merger_spec)):
        ax.plot(Kde_xvals_coll[i][0], Kde_yvals_coll[i][0], label=f'{merger_spec[i]} w/ thr', color=cols[i], lw=0.6)
        if to_max:
            ax.plot(Kde_xvals_coll[i][1], Kde_yvals_coll[i][1], linestyle='--', color=cols[i], alpha=0.3, label=f'{merger_spec[i]} w/o thr', lw=0.6)
    if plot_data:
        ax.plot(Kde_xvals_coll[0][0], Kde_yvals_coll[0][2], label=labels[0], color='orange', lw=0.6)
    if plt_thr:
        ax.axvline(merger_uni.detection_SNR, linestyle='--', color='maroon', label=labels[1])
    else:
        pass
    ax.legend()
    ax.set_title(r'KDE for PDF of SNR')
    ax.set_xlabel(r'SNR')
    ax.set_ylabel(r'KDE PDF value')
    ax.tick_params('both')
    return ax

def SNR_Pdf_histo(merger_uni, bin_number, SNR_corr=True, SNR_thr=8.0, plot_data=True, all=False, log=False, labels=None):
    if labels == None:
        labels=['SNR Simulation', 'SNR Data']
    script_dir = os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(script_dir, '..', 'GWTC4', 'GWTC4.0ParaestdataO4', 'IGWN-GWTC4p0-1a206db3d_721-PESummaryTable.hdf5')
    Summary_Table = EventTable.read(path)
    SNR_med_table = Summary_Table['gw_name', 'network_matched_filter_snr_median']
    SNR_data_mean = SNR_med_table.group_by('gw_name').groups.aggregate(np.mean) #Event snr mean over all waveform models
    SNR_data_mean = SNR_data_mean['network_matched_filter_snr_median'].value
    SNR_measured = []
    SNR_all = np.array([],dtype=np.float64)
    if SNR_corr:
        SNR_string = 'SNR_corr'
    else:
        SNR_string = 'SNR'
    for species in merger_uni.used_species:
        spec = getattr(merger_uni, species)
        SNRs = getattr(spec, SNR_string)
        SNR_all = np.append(SNR_all, SNRs)
        for SNR in SNRs:
            if SNR >= SNR_thr:
                SNR_measured.append(SNR)
            else:
                pass
    SNR_measured = np.array(SNR_measured)
    SNR_max = max((max(SNR_measured), max(SNR_data_mean)))
    bin = np.linspace(SNR_thr*0.9999, SNR_max*1.0001, bin_number)
    #bin = np.linspace(0, SNR_max, bin_number)  #all bins and bin_edges are the same
    hist_SNR_measured, bin_edges_SNR_measured = np.histogram(SNR_measured, bins=bin)
    hist_SNR_data_mean, bin_edges_SNR_data_mean = np.histogram(SNR_data_mean, bins=bin)
    fig, ax = plt.subplots()
    if all:
        hist_SNR_measured, bin_edges_SNR_measured = np.histogram(SNR_all, bins=bin)
    else:
        hist_SNR_measured, bin_edges_SNR_measured = np.histogram(SNR_measured, bins=bin)
    if max(hist_SNR_measured) > max(hist_SNR_data_mean):
        ax.stairs(hist_SNR_measured, bin_edges_SNR_measured, fill=True, alpha=0.5, label=labels[0])
        if plot_data:
            ax.stairs(hist_SNR_data_mean, bin_edges_SNR_data_mean, fill=True, alpha=0.5, label=labels[1])
    else:
        if plot_data:
            ax.stairs(hist_SNR_data_mean, bin_edges_SNR_data_mean, fill=True, alpha=0.5, label=labels[1])
        ax.stairs(hist_SNR_measured, bin_edges_SNR_measured, fill=True, alpha=0.5, label=labels[0])
    if log:
        ax.set_yscale('log')
    else:
        pass
    ax.set_title(f'Histogramm of SNR {bin_number} bins')
    ax.set_xlabel('SNR')
    ax.set_ylabel('Count')
    ax.legend()
    return ax

def data_to_z(merger_uni, z_end, SNR_corr=True): 
    if SNR_corr:
        SNR_string = 'SNR_corr'
    else:
        SNR_string = 'SNR'
    SNR_specdiv = []
    SNR_coll = np.array([], dtype=np.float64)
    for species in merger_uni.used_species:
        spec = getattr(merger_uni, species)
        z_smaller_end = np.where(getattr(spec, 'dist_in_z')[0] < z_end)
        SNRs = getattr(spec, SNR_string)[z_smaller_end]
        SNR_specdiv.append(SNRs)
        SNR_coll = np.append(SNR_coll, SNRs)
    SNR_det = np.where(SNR_coll > merger_uni.detection_SNR)
    ratio_det = len(SNR_coll[SNR_det]) / len(SNR_coll)
    print('Ratio detected and Total Signals is:', ratio_det)
    return SNR_specdiv, SNR_coll, ratio_det

def time_divide_hist(merger_uni, division, high_SNR_prob_cut=None,labels=None, data=True,SNR_thr=True, conf_int=90, log=False, stairs=True, SNR_corr=True, bin_num=1000): #division is sim_time/time_wanted
    if labels is None:
        labels = ['Simulation Median', 'Simulation Confidence Interval', 'Data from GWTC-4.0']
    if data:
        script_dir = os.path.dirname(os.path.abspath(__file__))
        path = os.path.join(script_dir, '..', 'GWTC4','GWTC4.0ParaestdataO4', 'IGWN-GWTC4p0-1a206db3d_721-PESummaryTable.hdf5')
        Summary_Table = EventTable.read(path)
        SNR_med_table = Summary_Table['gw_name', 'network_matched_filter_snr_median']
        SNR_data_mean = SNR_med_table.group_by('gw_name').groups.aggregate(np.mean) #Event snr mean overr all waveform models
        SNR_data_mean = SNR_data_mean['network_matched_filter_snr_median'].value
    if conf_int < 0 or conf_int > 100:
        raise ValueError('Confidence Intervals have to be in range 0 to 100')
    if SNR_corr:
        SNR_string = 'SNR_corr'
    else:
        SNR_string = 'SNR'
    time_step = (np.float64(merger_uni.end_gpstime) -  np.float64(merger_uni.start_gpstime)) / division
    time_interv = time_step * np.arange(0, int(division) + 1, 1) + np.float64(merger_uni.start_gpstime)   #create n+1 time boundaries or bin_edges
    SNRs_all = np.array([])
    times_all = np.array([])
    for species in merger_uni.used_species:
        spec = getattr(merger_uni, species)
        start_time = getattr(spec, 'merger_starttime')[0]
        SNRs = getattr(spec, SNR_string)
        times_all = np.append(times_all, start_time)
        SNRs_all = np.append(SNRs_all, SNRs)
    ind_tsort_all = np.argsort(times_all)
    SNRs_all_tsort = SNRs_all[ind_tsort_all]
    times_all_tsort = times_all[ind_tsort_all]
    if SNR_thr:
        ind_SNR_thr = np.where(SNRs_all_tsort > merger_uni.detection_SNR)
        SNRs_all_tsort = SNRs_all_tsort[ind_SNR_thr]
        times_all_tsort = times_all_tsort[ind_SNR_thr]
    old_cut = 0
    SNR_min = min(SNRs_all_tsort)
    SNR_max = max(SNRs_all_tsort)
    SNR_tbinned = []
    for i in range(int(division)):
        ind_cut = np.searchsorted(times_all_tsort, time_interv[i+1], side='left')
        SNR_tbinned.append(SNRs_all_tsort[old_cut:ind_cut])
        old_cut = ind_cut
    conf_low = (50 - 0.5*(conf_int))
    num_highSNR_tbinned = []
    if high_SNR_prob_cut:
        for tbins in SNR_tbinned:
            num_high_snrs = 0
            for snrs in tbins:
                if snrs >= high_SNR_prob_cut:
                    num_high_snrs += 1
                else:
                    pass
            num_highSNR_tbinned.append(num_high_snrs)
        num_highSNR_tbinned = np.array(num_highSNR_tbinned)
        h_num_h_SNR = np.percentile(num_highSNR_tbinned, (100 - conf_low))
        m_num_h_SNR = np.percentile(num_highSNR_tbinned, 50)
        l_num_h_SNR = np.percentile(num_highSNR_tbinned, conf_low)
        print(f'The number of mergers with SNR higher than {high_SNR_prob_cut} is: ', m_num_h_SNR, '(+', np.round(h_num_h_SNR -m_num_h_SNR, 1), '-', np.round(m_num_h_SNR-l_num_h_SNR,1), ')')
    hists = []
    bin_e = np.linspace(SNR_min*0.9999, SNR_max*1.0001, bin_num +1)
    bin_cen = 1/2 * (bin_e[:-1] + bin_e[1:])
    for SNRs in SNR_tbinned:
        hist, bin_e = np.histogram(SNRs, bins = bin_e)
        hists.append(hist)
    hists = np.stack(hists, axis=0)
    hist_low = np.percentile(hists, conf_low, axis=0)
    hist_med = np.percentile(hists, 50, axis=0)
    hist_high = np.percentile(hists, (100 - conf_low), axis=0)

    fig, ax = plt.subplots()
    if stairs:
        ax.stairs(hist_med, bin_e, color='darkgreen', label=labels[0])
        ax.stairs(hist_low, bin_e, color='green', alpha=0.5)
        ax.stairs(hist_high, bin_e, color='green', alpha=0.5)
        #Stairs explcit to make it work with fill_between
        se_x = np.repeat(bin_e, 2)[1:-1]
        se_ylow = np.repeat(hist_low, 2)
        se_yhigh = np.repeat(hist_high, 2)
        ax.fill_between(se_x, se_ylow, se_yhigh, color='green', alpha=0.5, label=labels[1])
        if data:
            hist_data, bin_e = np.histogram(SNR_data_mean, bins=bin_e)
            ax.stairs(hist_data, bin_e, color='orange', lw=1.2, label=labels[2])
        else:
            pass
    else:
        ax.plot(bin_cen, hist_med, color='darkgreen', label=labels[0])
        ax.plot(bin_cen, hist_low, color='green', alpha=0.5)
        ax.plot(bin_cen, hist_high, color='green', alpha=0.5)
        ax.fill_between(bin_cen, hist_low, hist_high, color='green', alpha=0.5, label=labels[1])
        if data:
            hist_data, bin_e = np.histogram(SNR_data_mean, bins=bin_e)
            ax.plot(bin_cen, hist_data, color='orange', lw=1.2, label=labels[2])
        else:
            pass
    if log:
        ax.set_yscale('log')
    else:
        pass
    ax.set_title(f'Histogram of SNR with {conf_int}% Coindence Intervals')
    ax.set_xlabel('SNR')
    ax.set_ylabel('Count')
    ax.legend()
    return ax

def two_ov_attrplot_hist(counts, attrs, labels=None, sorting=False, bin_num=2000 ,cmap='inferno', contour_lvlperc=None, dia_l=False):
    if labels==None:
        labels=[r"Attr 1",r"Attr 2"]
    ATTR_pair_coll = []
    for i in range(len(counts)):
        if counts[i] == 2:
            if sorting:
                s_attrs = sorted(attrs[i])[::-1]  #sorted and reversed
            else:
                s_attrs = attrs[i]
            ATTR_pair_coll.append(s_attrs)
    ATTR_pair_coll = np.array(ATTR_pair_coll)
    attr1 = ATTR_pair_coll[:, 0]
    attr2 = ATTR_pair_coll[:, 1]
    attr_triu = min(max(attr1), max(attr2))
    attr_tril =max(min(attr1), min(attr2))
    fig, ax = plt.subplots()
    H, xedges, yedges = np.histogram2d(attr1, attr2, bins=bin_num)   # In this way bins are often rectangular!/If not given explicitly
    m = ax.pcolormesh(xedges, yedges, H.T ,cmap=cmap, norm=col.SymLogNorm(linthresh=1, vmin=0, vmax=H.max()), rasterized=True)
    ax.grid(None)
    if sorting:
        x = np.linspace(attr_tril, attr_triu, 100)
        plt.plot(x, x, color='white', lw=1.0)
    else:
        if dia_l:
            x = np.linspace(attr_tril, attr_triu, 100)
            plt.plot(x, x, color='white', lw=0.8, linestyle='--')
        else:
            pass

    cbar = plt.colorbar(m, ax=ax)
    cbar.solids.set_rasterized(True)
    cbar.set_label(r'Count')

    if contour_lvlperc == None:
        pass
    else:
        H2, xedges2, yedges2 = np.histogram2d(attr1, attr2, bins=int(bin_num/5), density=True)
        Z = H2.T
        Z = np.ma.masked_where(Z <= 0, Z)
        xc = 0.5 * (xedges2[:-1] + xedges2[1:])
        yc = 0.5 * (yedges2[:-1] + yedges2[1:])
        Xc, Yc = np.meshgrid(xc, yc, indexing="xy")
        levels = np.percentile(Z.compressed(), contour_lvlperc) #compressed executes the mask ->only pos vals/no error in percentile
        ax.contour(Xc, Yc, Z, levels=levels, colors='white', linewidths=1.2)
        if len(contour_lvlperc) < 4:
            ax.plot(np.nan, np.nan, color='white', label = "Contour with percentiles: " + ", ".join(f"{c}%" for c in contour_lvlperc))
        else:
            print('Contour list to long for legend')
        ax.legend(loc='upper center')

    ax.set_title("Distribution of Attr's")
    ax.set_xlabel(labels[0])
    ax.set_ylabel(labels[1])
    ax.grid(False)
    return ax

def two_ov_attrplot(counts, attrs, log_attr1=False, log_attr2=False, density_mode='interpolation', print_allvalsinterp=True, labels=None, sorting=False, snr_thr_line=False, snr_thr=8, dia_l=False, dia_l_col='black', bin_num=300, cmap='turbo', contour_lvlperc=None, col_cp='brown', mark_size=2.0):
    if labels==None:
        labels=["Attr 1","Attr 2"]
    ATTR_pair_coll = []
    for i in range(len(counts)):
        if counts[i] == 2:
            if sorting:
                s_attrs = sorted(attrs[i])[::-1]  #sorted and reversed
            else:
                s_attrs = attrs[i]
            ATTR_pair_coll.append(s_attrs)
    ATTR_pair_coll = np.array(ATTR_pair_coll)
    attr1 = ATTR_pair_coll[:, 0]
    attr2 = ATTR_pair_coll[:, 1]
    attr_min = min(min(attr1), min(attr2))
    attr_max = max(max(attr1), max(attr2))
        
    if log_attr1:
        attr1_lh = np.log10(attr1)
    else:
        attr1_lh = attr1
    if log_attr2:
            attr2_lh = np.log10(attr2)
    else:
        attr2_lh = attr2

    #create histogram and interpolate for smoother visual
    h, bine_x, bine_y = np.histogram2d(attr1_lh, attr2_lh, bins=bin_num)

    if density_mode == 'interpolation':
        bin_mid_x = 0.5 * (bine_x[1:] + bine_x[:-1])
        bin_mid_y = 0.5 * (bine_y[1:] + bine_y[:-1])
        interp_h =  interpolate.interpn((bin_mid_x, bin_mid_y), h, np.vstack([attr1_lh, attr2_lh]).T, method='linear',bounds_error=False, fill_value=0)
    
    elif density_mode == 'histogram':
        ind_x = np.clip(np.digitize(attr1_lh, bine_x) - 1, 0, h.shape[0] - 1)
        ind_y = np.clip(np.digitize(attr2_lh, bine_y) - 1, 0, h.shape[1] - 1)
        interp_h = h[ind_x, ind_y]

    else:
        raise(ValueError("density_mode must be 'histogram' or 'interpolation'"))

    #plot points with lower density first
    ind_sort = np.argsort(interp_h)
    attr1_s = attr1[ind_sort]
    attr2_s = attr2[ind_sort]
    interp_h_s = interp_h[ind_sort]

    #count needs to be bigger than zero for log scale/if all should be printed takes small number
    pos_den = interp_h_s > 0
    pos_denvals = interp_h_s[pos_den]
    if print_allvalsinterp:
        min_pos = pos_denvals.min()
        interp_h_s[interp_h_s <= 0] = min_pos * 0.5
    else:
        interp_h_s = pos_denvals
        attr1_s = attr1_s[pos_den]
        attr2_s = attr2_s[pos_den]

    fig, ax = plt.subplots()
    scat = ax.scatter(attr1_s, attr2_s, c=interp_h_s, cmap=cmap, marker='.', linewidths=0, edgecolors='none', s=mark_size, norm=col.LogNorm(vmin=interp_h_s.min(), vmax=interp_h_s.max()), rasterized=True) 

    if sorting and dia_l:
        x = np.linspace(attr_min, attr_max, 100)
        ax.plot(x, x, color=dia_l_col, lw=0.8)
    else:
        if dia_l:
            x = np.linspace(attr_min, attr_max, 100)
            ax.plot(x, x, color=dia_l_col, lw=0.8, linestyle='--', label='Diagonal')
        else:
            pass
        
    if snr_thr_line:
        ax.axvline(snr_thr, color='black', lw=0.6)
        ax.axhline(snr_thr, color='black', label=f'SNR threshold: {snr_thr}', lw=0.6)
    else: 
        pass

    if contour_lvlperc == None:
        if dia_l:
            ax.legend(loc='upper center')
        else:
            pass
    else:
        H_cp, xedges2, yedges2 = np.histogram2d(attr1, attr2, bins=int(bin_num/5), density=True)
        Z = H_cp.T
        Z = np.ma.masked_where(Z <= 0, Z)
        xc = 0.5 * (xedges2[:-1] + xedges2[1:])
        yc = 0.5 * (yedges2[:-1] + yedges2[1:])
        Xc, Yc = np.meshgrid(xc, yc, indexing="xy")
        levels = np.percentile(Z.compressed(), contour_lvlperc) #compressed executes the mask ->only pos vals/no error in percentile
        ax.contour(Xc, Yc, Z, levels=levels, colors=col_cp, linewidths=0.8)
        if len(contour_lvlperc) < 4:
            ax.plot(np.nan, np.nan, color=col_cp, label = "Contour with Percentiles: " + ", ".join(f"{c}%" for c in contour_lvlperc))
        else:
            print('Contour list to long for legend')
        ax.legend(loc='upper center')

    if log_attr1:
        ax.set_xscale('log')
    if log_attr2:
        ax.set_yscale('log')

    cax = ax.inset_axes([1.02, 0.0, 0.03, 1.0]) 
    cbar = ax.figure.colorbar(scat, ax=ax, cax=cax)
    cbar.set_label(r'Count')
    cbar.solids.set_rasterized(True)
    ax.grid(True)
    ax.set_axisbelow(True)
    ax.set_xlim(min(attr1), max(attr1))
    ax.set_ylim(min(attr2), max(attr2))
    ax.set_title("Distribution of Attr's")
    ax.set_xlabel(labels[0])
    ax.set_ylabel(labels[1])
    ax.grid(False)
    return ax


def ov_2d_histplot(counts, snrs, labels=None, snr_bin_num=1000, cmap='inferno'):
    min_counts = np.inf
    max_counts = 0
    min_snr = np.inf
    max_snr = 0
    if labels==None:
        labels = [f'SNR overlap data {i}' for i in range(len(counts))]
    snrs_coll = []
    counts_coll = []
    for i in range(len(counts)):
        min_c = min(counts[i])
        max_c = max(counts[i])
        min_counts = min(min_counts, min_c)
        max_counts = max(max_counts, max_c)
        for j in range(len(counts[i])):
            for el in snrs[i][j]:
                snrs_coll.append(el)
                counts_coll.append(counts[i][j])
                min_snr = min(min_snr, el)
                max_snr = max(max_snr, el)
    bins_2d = [np.linspace(min_snr, max_snr, snr_bin_num), np.arange(max(min_counts-0.5, 0.5), max_counts+1.5, 1)]
    fig, ax = plt.subplots()
    H, xedges, yedges = np.histogram2d(snrs_coll, counts_coll, bins=bins_2d)
    m = ax.pcolormesh(xedges, yedges, H.T, shading="auto", cmap=cmap, norm=col.SymLogNorm(linthresh=1, vmin=0, vmax=H.max()), rasterized=True)   #log scale but linear thr until 1
    for i in yedges:
        ax.axhline(i, color="white", lw=0.8)
    ax.grid(None)
    ax.yaxis.set_major_locator(mticker.MaxNLocator(integer=True))

    cbar = plt.colorbar(m, ax=ax)
    cbar.set_label(r'Count')
    cbar.solids.set_rasterized(True)

    ax.set_title(r'Overlap SNR Distribution')
    ax.set_xlabel(r'SNR')
    ax.set_ylabel(r'Simultaneous Signal Count')
    ax.grid(False)
    return ax

def violin_plot_ov(counts, snrs, labels=None):
    if labels==None:
        labels = [f'SNR overlap data {i}' for i in range(len(counts))]
    snrs_binned_coll = []
    count_bins_coll = []
    for i in range(len(counts)):
        count_bins = np.arange(min(counts[i]), max(counts[i])+1, 1)
        snrs_binned = [[] for j in range(max(counts[i])+1)]
        for j in range(len(counts[i])):
        #print(counts[i])
            for el in snrs[i][j]:
                snrs_binned[counts[i][j]].append(el)
        snrs_binned_coll.append(snrs_binned[1:])
        count_bins_coll.append(count_bins[1:])
    fig, ax = plt.subplots()
    labels_arr =[]
    viol_col=[]
    for i in range(len(counts)):
        snrsi_log = [np.log10(sb) for sb in snrs_binned_coll[i]]
        viol = ax.violinplot(snrsi_log, count_bins_coll[i], widths=1.0, orientation='vertical', showmeans=True, showmedians=False, showextrema=True, points=200)   #without zero signal(first bin)
        viol_col = viol["bodies"][0].get_facecolor().flatten()
        labels_arr.append((mpatches.Patch(color=viol_col), labels[i]))
    ax.legend(*zip(*labels_arr))
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda y, _: f"$10^{{{y:.0f}}}$"))   #places log ticks (lambda val and pos (leave pos)), at position with int exponents
    ax.xaxis.set_major_locator(mticker.MaxNLocator(integer=True))
    ax.set_title('Violinplot of SNRs of Overlaps')
    ax.set_xlabel('Signal Count')
    ax.set_ylabel('SNR')
    return ax

def plot_ov_snr_hist(counts, snrs_c, bin_num, snr_coll=None,labels=None, scale=None, pdf=True): #create Histogram of SNRs for every overlap
    if labels==None:
        labels = []
        for i in range(len(snrs_c)):
            labels.append(f'SNR Overlap Data {i}')
        labels.append('SNR PDF')
    snr_ov_coll = []
    min_snr = np.inf
    max_snr = 0
    for i in range(len(counts)):
        snr_ov = []
        for j in range(len(counts[i])):    #goes through every overlap and saves the snrs/one snr can be there multiple times (in different overlaps)
            if counts[i][j] > 1:   #more than one signal = 2 or more signals = overlap
                min_snr = min(min_snr, min(snrs_c[i][j]))
                max_snr = max(max_snr, max(snrs_c[i][j]))
                for el in snrs_c[i][j]:
                    snr_ov.append(el)
            else:
                pass
        snr_ov_coll.append(snr_ov)

    fig, ax = plt.subplots()
    bin_e = np.linspace(min_snr, max_snr, bin_num + 1)
    for i in range(len(snr_ov_coll)):
        hist, bin = np.histogram(snr_ov_coll[i], bins=bin_e)
        ax.stairs(hist, bin_e, label=labels[i])
    if snr_coll is not None:
        hist, bin = np.histogram(snr_coll, bins=bin_e)
        ax.stairs(hist, bin_e, label=labels[-1], alpha=0.5)
    if scale=='log':
        ax.set_yscale('log')
    elif scale=='loglog':
        ax.set_yscale('log')
        ax.set_xscale('log')
    else:
        pass
    ax.set_title('Histogramm of SNRs in every Overlap')
    ax.set_xlabel('SNR')
    ax.set_ylabel('Count')
    ax.tick_params('both')
    ax.legend()
    return ax

def get_noise_from_psd(psd_name, delta_t, duration, f_lower=1): #delta_t controls highest freq (nyq. f) and f_lower controlled itself/important which part is rel.
    freqs, vals = get_psd(psd_name)
    if f_lower > freqs[-1]:
        raise(ValueError('f_lower to big, f_lower > psd_freq[-1] !'))
    cut_f_lower = np.searchsorted(freqs, f_lower, side='left')  #one can cut away the low frequency oscillations/ lsmeq
    freqs = freqs[cut_f_lower:]
    vals = vals[cut_f_lower:]

    num_sam = int(np.round(duration / delta_t)) + 1
    time = np.arange(num_sam) * delta_t

    delta_f = 1.0 / duration
    f_len = num_sam // 2 + 1

    psd_interp = interpolate.interp1d(freqs, vals, kind='linear', bounds_error=False, fill_value=0)
    freqs_for_series = np.arange(f_len) * delta_f 
    psd_v = psd_interp(freqs_for_series)
    psd = FrequencySeries(psd_v, delta_f=delta_f)

    noise = noise_from_psd(num_sam, delta_t, psd)
    noise_interp = interpolate.interp1d(time, noise, kind='linear', bounds_error=False, fill_value=0)
    return noise_interp

def find_idx_ovwaveform(idx_counts, species, spe_idx):
    species_i = [] 
    spe_idx_i = []
    for i in range(len(idx_counts)):
        for j in range(len(spe_idx[idx_counts[i]])):
            species_i.append(species[idx_counts[i]][j])
            spe_idx_i.append(spe_idx[idx_counts[i]][j])
    species_i = np.array(species_i)
    spe_idx_i = np.array(spe_idx_i)
    pair = np.column_stack((species_i, spe_idx_i))
    _, pair_idx = np.unique(pair, axis=0, return_index=True)
    species_i = species_i[pair_idx]
    spe_idx_i = spe_idx_i[pair_idx]
    return species_i, spe_idx_i

def gaussian_edge_window(N, frac=0.1, sigma_frac=0.3):
    window = np.ones(N)
    edge_N = int(frac * N)
    
    if edge_N == 0:
        print('frac=0, returning np.ones')
        return window
    
    sigma = sigma_frac * edge_N

    x_g = np.arange(edge_N)
    gaussian_left = np.exp(- 1/2 * ((x_g - (edge_N - 1))**2 / (sigma)**2) )  #mu at edge_N point/do not need prefactor, cause of norm
    gaussian_left = (gaussian_left - gaussian_left[0]) / (gaussian_left[-1] - gaussian_left[0]) #first entry to zero, the normalized

    #apply fun on window
    window[:edge_N] = gaussian_left
    window[-edge_N:] = gaussian_left[::-1]  #last edge_N points will be reversed gaussian_left
    return window

def fft_windowed(signal, t, window_name='gaussian_edge_window', neg_freq=True, plot_window=False):
    N = len(signal)
    delta_t = t[1] - t[0]
    
    #selfmade window functions
    if window_name == 'gaussian_edge_window':
        window = gaussian_edge_window(N)

    #np implemented window functions
    elif window_name == 'blackman':
        window = np.blackman(N)

    elif window_name == 'hanning':
        window = np.hanning(N)

    elif window_name == 'hamming':
        window = np.hamming(N)

    elif window_name == 'tukey':
        window = windows.tukey(N, alpha=0.2)

    else:
        raise(NameError("No window function, choose: ['gaussian_edge_window', 'blackmann', 'hanning', 'hamming', 'tukey']"))
    
    if plot_window:
        fig, ax = plt.subplots()
        ax.plot(t, window)
        ax.set_title('Window Function Used')
        ax.set_xlabel('Time')
        ax.set_ylabel('Value of Window')
    fft_val = np.fft.fft(signal * window) * delta_t
    freqs = np.fft.fftfreq(N, delta_t)
    if neg_freq is not True:
            n_fftf = len(freqs)
            freqs = freqs[:int(n_fftf/2)] #only include freq >= 0
            fft_val = fft_val[:int(n_fftf/2)]
    return np.array(fft_val, dtype=np.complex128), np.array(freqs, dtype=np.float64)


def plot_ov_waveforms(ov_data, merger_uni, ov_data_nothr=None, labels=None, domain='time', t_samples=int(1e6), t_long=0, idx=None, detector='H1', m_z_shift=True, model='IMRPhenomXO4a', fft_neg_freqs=False ,noise_psd=None, noise_f_lower=1):
    counts = ov_data[0]
    times = ov_data[1]
    species = ov_data[2]
    spe_idx = ov_data[3]

    if idx is not None: #One can look at one interesting index or at most signals
        if len(idx) == 1:
            s = idx[0]
            e = s + 1
            print(f'Signal Count above thr at single interval is: {counts[s]}')
        elif len(idx) == 2:
            s, e = idx
            print(f'Multiple Intervals choosen: Signal Count is not sensible number')
        else:
            raise(ValueError('Wrong index format, please use [idx] or [start_idx, end_idx]'))
        idx_counts = np.arange(s, e+1, 1) #endpoint inc.
        time_bine = [times[s], times[e]]

    else:
        idx_counts = np.argmax(counts)
        time_bine = [times[idx_counts], times[idx_counts+1]]
        print(f'Most Counts ({counts[idx_counts]}) at idx: {idx_counts}, for mutiple slots: idx as [start_idx, end_idx]')
        idx_counts = [idx_counts]
    
    species_t, spe_idx_t = find_idx_ovwaveform(idx_counts, species, spe_idx)
    pair_t = np.column_stack((species_t, spe_idx_t))
    if ov_data_nothr:
        #counts_nt = ov_data_nothr[0]
        #times_nt = ov_data_nothr[1]
        species_nt = ov_data_nothr[2]
        spe_idx_nt = ov_data_nothr[3]
        start_set = set(zip(species[idx_counts[0]], spe_idx[idx_counts[0]]))
        end_set = set(zip(species[idx_counts[-1]], spe_idx[idx_counts[-1]]))
        idx_start_subset = []
        idx_end_subset = []
        for i in range(len(spe_idx_nt)):
            nt_set = set(zip(species_nt[i], spe_idx_nt[i]))
            if start_set.issubset(nt_set):
                idx_start_subset.append(i)
            else:
                pass
            if end_set.issubset(nt_set):
                idx_end_subset.append(i)
        idx_counts_nt = np.arange(idx_start_subset[0], idx_end_subset[-1] + 1)  #all idx from nothr arr
        species_nt, spe_idx_nt = find_idx_ovwaveform(idx_counts_nt, species_nt, spe_idx_nt)
        pair_nt = np.column_stack((species_nt, spe_idx_nt))
        pos_t_in_nt =[np.where((pair_nt == pair).all(axis=1))[0][0] for pair in pair_t] #through and search for: same pair -> bool table -> one row all True
        
    #   Deciding which one to generate
    if ov_data_nothr is not None:
        species_g, spe_idx_g = species_nt, spe_idx_nt
        print(f"Total number of printed signals (multiple idx -> no SNR thr info): {len(spe_idx_g)}")
    else:
        species_g, spe_idx_g = species_t, spe_idx_t
    time_plot = np.linspace(time_bine[0] - t_long, time_bine[1] + t_long, t_samples)
    proj_wave_add = np.zeros_like(time_plot)
    proj_wave_t_coll = []
    for i in range(len(spe_idx_g)):
        spec = getattr(merger_uni, species_g[i])
        m1 = getattr(spec, 'm1')[spe_idx_g[i]]
        m2 = getattr(spec, 'm2')[spe_idx_g[i]]
        if m_z_shift:   #should be same as simulation, otherwise duration and overlap not the same
            m1 = (1 + getattr(spec, 'dist_in_z')[0][spe_idx_g[i]]) * m1
            m2 = (1 + getattr(spec, 'dist_in_z')[0][spe_idx_g[i]]) * m2
        spin1_x, spin1_y, spin1_z = spherical_to_cartesian( getattr(spec, 'spin1')[0][0][spe_idx_g[i]], getattr(spec, 'spin1')[2][0][spe_idx_g[i]], getattr(spec, 'spin1')[1][0][spe_idx_g[i]])
        spin2_x, spin2_y, spin2_z = spherical_to_cartesian( getattr(spec, 'spin2')[0][0][spe_idx_g[i]], getattr(spec, 'spin2')[2][0][spe_idx_g[i]], getattr(spec, 'spin2')[1][0][spe_idx_g[i]])

        hp, hc = get_td_waveform(approximant = model,
                             mass1 = m1,
                             mass2 = m2,
                             spin1x = spin1_x,
                             spin1y = spin1_y,
                             spin1z = spin1_z,
                             spin2x = spin2_x,
                             spin2y = spin2_y,
                             spin2z = spin2_z,
                             distance = Planck18.luminosity_distance(getattr(spec, 'dist_in_z')[0][spe_idx_g[i]]).value,#distance in mpc (astropy gives mpc and pycbc needs mpc)
                             coa_phase = getattr(spec, 'ori_coa')[0][spe_idx_g[i]],
                             inclination = getattr(spec, 'ori_inc')[0][spe_idx_g[i]],
                             long_asc_nodes = getattr(spec, 'ori_la')[0][spe_idx_g[i]],
                             delta_t = getattr(spec, 'delta_t')[spe_idx_g[i]],
                             f_lower = getattr(spec, 'f_lower')[spe_idx_g[i]])
        
        #To make it the same (not same but small error) time as in the duration evaluation, remember for the SNR in Simulation the merger_starttime is the starttime for detector projection
        hp.start_time = hc.start_time = getattr(spec, 'merger_endtime')[spe_idx_g[i]] - hp.duration
        declination = getattr(spec, 'dir_dec')[0][spe_idx_g[i]]
        right_ascension = getattr(spec, 'dir_ra')[0][spe_idx_g[i]]
        polarization = 0
        det = Detector(detector)
        proj_wave = det.project_wave(hp, hc,  right_ascension, declination, polarization, reference_time=getattr(spec, 'merger_endtime')[spe_idx_g[i]] - hp.duration)
        proj_wave_interp = interpolate.interp1d(proj_wave.sample_times, proj_wave, kind='linear', bounds_error=False, fill_value=0)
        proj_wave_t = proj_wave_interp(time_plot)
        proj_wave_add += proj_wave_t
        proj_wave_t_coll.append(proj_wave_t)

    labels_o = [r'Full Strain', r'Full Strain with Noise', r'Noise', r'Individual Signals', r'Individual Signals above SNR threshold', r'Interval from Duration']
    if labels is None:
        labels = labels_o
    num_labels = len(labels_o)
    if len(labels) < num_labels:
        labels = labels + (num_labels-len(labels)) * ['']
    if len(labels) > num_labels:    #just give to many labels to see order 
        print('Deposited labels are:', labels_o)
        raise(ValueError(f'To many labels! Use: {num_labels}'))
    
    if domain == 'time':
        fig, ax = plt.subplots()
        if noise_psd:   #noise_psd name of psd eg 'ET_pred'
            noise_i = get_noise_from_psd(noise_psd, 1/20000, (np.ceil(time_plot[-1]-time_plot[0])), f_lower=noise_f_lower)    #delta_t thus includes highest possbile det freq/round to int (no float errs)
            noise = noise_i(time_plot - time_plot[0]) #uses dur and set start to zero
            ax.plot(time_plot, proj_wave_add+noise, color='forestgreen', label=labels[1], rasterized=True)
        else:
            pass
        ax.plot(time_plot, proj_wave_add, color='lightsalmon', label=labels[0], rasterized=True)
        if ov_data_nothr is not None:
            ax.plot(np.nan, np.nan, alpha=0.2, color='navy', label=labels[4])
            #for i in range(len(proj_wave_t_coll)):  #prints very signal
                #ax.plot(time_plot, proj_wave_t_coll[i], alpha=0.2, color='navy')
            for idx_t in pos_t_in_nt:   #print signal only with threshold
                ax.plot(time_plot, proj_wave_t_coll[idx_t], alpha=0.2, color='navy', rasterized=True)
        else:
            ax.plot(np.nan, np.nan, alpha=0.2, color='navy', label=labels[3])
            for i in range(len(proj_wave_t_coll)):  #prints very signal
                ax.plot(time_plot, proj_wave_t_coll[i], alpha=0.2, color='navy', rasterized=True)
        if t_long is not None:  #intervals through method where params were taken from
            ax.axvline(time_bine[0], linestyle='--', color='lightgrey', label=labels[5])
            ax.axvline(time_bine[1], linestyle='--', color='lightgrey')
        #ax.set_yscale('symlog', linthresh=1e-26)
        ax.set_xlabel(r'GPS Time [\unit{\second}]')
        ax.set_ylabel(r'Strain h')
        ax.set_title(r'Multiple Source Overlap without Noise')
        ax.legend(loc='upper left')

    elif domain == 'frequency':
        fig, ax = plt.subplots()
        if noise_psd:   #noise_psd name of psd eg 'ET_pred'
            noise_i = get_noise_from_psd(noise_psd, 1/20000, (np.ceil(time_plot[-1]-time_plot[0])), f_lower=noise_f_lower)
            noise = noise_i(time_plot - time_plot[0])
            fft_val_n, fft_freq_n = fft_windowed(noise, time_plot, neg_freq=fft_neg_freqs, window_name='gaussian_edge_window')
            ax.plot(fft_freq_n, np.abs(fft_val_n), color='darkmagenta', label=labels[2], rasterized=True)
            fft_val_ns, fft_freq_ns = fft_windowed(proj_wave_add+noise, time_plot, neg_freq=fft_neg_freqs, window_name='gaussian_edge_window')
            ax.plot(fft_freq_ns, np.abs(fft_val_ns), color='forestgreen', label=labels[1], rasterized=True)
        else:
            pass
        fft_val_pwa, fft_freq_pwa = fft_windowed(proj_wave_add, time_plot, neg_freq=fft_neg_freqs, window_name='gaussian_edge_window')
        ax.plot(fft_freq_pwa, np.abs(fft_val_pwa), color='lightsalmon', label=labels[0], rasterized=True)

        if ov_data_nothr is not None:
            ax.plot(np.nan, np.nan, alpha=0.2, color='navy', label=labels[4])
            for idx_t in pos_t_in_nt:
                fft_val_t, fft_freq_t = fft_windowed(proj_wave_t_coll[idx_t], time_plot, neg_freq=fft_neg_freqs, window_name='gaussian_edge_window')
                ax.plot(fft_freq_t, np.abs(fft_val_t), alpha=0.2, color='navy', rasterized=True)
        else:
            ax.plot(np.nan, np.nan, alpha=0.2, color='navy', label=labels[3])
            for i in range(len(proj_wave_t_coll)):  #very signal
                fft_val_i, fft_freq_i = fft_windowed(proj_wave_t_coll[i], time_plot, neg_freq=fft_neg_freqs, window_name='gaussian_edge_window')
                ax.plot(fft_freq_i, np.abs(fft_val_i), alpha=0.2, color='navy', rasterized=True)
        ax.set_xlabel(r'Frequency [\unit{\hertz}]')
        ax.set_ylabel(r'$\left | \tilde{h} \right|$')
        ax.set_title(r'Fourier Tranform Multiple Overlaps')
        ax.legend(loc='upper right')
        ax.set_xscale('log')
        ax.set_yscale('log')

    else:
        raise(NameError("Please choose: 'time' or 'frequency'"))
    
    return ax


##--Relation_Plots--##

#older method
def latex_exponent(x, digits=2):
    if x==0:
        return "0"
    else:
        exponent = np.int32(np.floor(np.log10(np.abs(x))))
        if exponent < digits:
            return rf"{x:.{digits}f}"
        number = x/ 10**exponent
        return rf"{number:.{digits}f} \cdot 10^{{{exponent}}}"

#new
def format_fit_parameters(a_fit, a_err):
    exponent = int(np.floor(np.log10(abs(a_fit))))

    #just fully write them
    #if exponent in [1, 0, -1]:
    if exponent == 0:
        factor = 1.0
        use_exponent = False
    else:
        factor = 10**exponent
        use_exponent = True

    a_scaled = a_fit / factor
    a_err_scaled = a_err / factor

    #calculate first decimal where error is not zero
    scaled_err_exponent = int(np.floor(np.log10(abs(a_err_scaled))))
    digits = -scaled_err_exponent if scaled_err_exponent < 0 else 0

    a_string = f"{a_scaled:.{digits}f}"
    a_err_string = f"{a_err_scaled:.{digits}f}"

    #Latex output
    if use_exponent:
        return rf'({a_string} \pm {a_err_string}) \times 10^{{{exponent}}}'
    else:
        return rf'{a_string} \pm {a_err_string}'

def fun_dist_snr(dist_in_z, a):
    dist_mpc = Planck18.luminosity_distance(dist_in_z).value
    return a * (((1 + dist_in_z)**(5/6)) / dist_mpc)
    #return a * (1 / dist_mpc)

def plot_dist_snr(merger_uni, SNR_corr=True, SNR_thr_line=True, bin_num=100, cmap='turbo', fit=True, markersize=1.0, legend_label=None):
    if SNR_corr:
        snr_string = 'SNR_corr'
    else:
        snr_string = 'SNR'
    if legend_label==None:
        legend_label = f'SNR thr: {merger_uni.detection_SNR}'
    snr = np.array([])
    dist = np.array([])
    for species in merger_uni.used_species:
        spec = getattr(merger_uni, species)
        snr = np.append(snr, getattr(spec, snr_string))
        dist = np.append(dist, getattr(spec, 'dist_in_z')[0])
    snr_log = np.log10(snr)
    
    #create histogram and interpolate for smoother visual https://stackoverflow.com/a/53865762/3015186
    h, bine_x, bine_y = np.histogram2d(dist, snr_log, bins=bin_num)
    bin_mid_x = 0.5 * (bine_x[1:] + bine_x[:-1])
    bin_mid_y = 0.5 * (bine_y[1:] + bine_y[:-1])
    interp_h =  interpolate.interpn((bin_mid_x, bin_mid_y), h, np.vstack([dist, snr_log]).T, method='linear',bounds_error=False, fill_value=0)

    #plot points with lower density first
    ind_sort = np.argsort(interp_h)
    dist_s = dist[ind_sort]
    snr_s = snr[ind_sort]
    interp_h_s = interp_h[ind_sort]

    #count needs to be bigger than zero for log scale
    pos_den = interp_h_s > 0
    dist_s = dist_s[pos_den]
    snr_s = snr_s[pos_den]
    interp_h_s = interp_h_s[pos_den]

    #fit curve that goes with SNR:
    if fit:
        ind_fits = np.argsort(dist)
        dist_fits = dist[ind_fits]
        snr_fits = snr[ind_fits]
        popt, pcov = curve_fit(fun_dist_snr, dist_fits, snr_fits)
        a_fit = popt[0]
        a_err = np.sqrt(pcov[0][0]) #only one entry as just one parameter

    fig, ax = plt.subplots()
    #ax.plot(dist, snr, c=interp_h)
    scat = ax.scatter(dist_s, snr_s, c=interp_h_s, cmap=cmap, s=markersize, marker='.', linewidths=0, edgecolors='none', norm=col.LogNorm(vmin=interp_h_s.min(), vmax=interp_h_s.max()), rasterized=True)
    if fit:
        a_string = format_fit_parameters(a_fit, a_err)
        ax.plot(dist_fits, fun_dist_snr(dist_fits, a_fit), color='black', label='Fit')
        #ax.plot(dist_fits, fun_dist_snr(dist_fits, a_fit), color='black', label=rf'Fit: $a \cdot \frac{{1}}{{d_l(z)}}; a={a_string}$')
        #confidence intervals of 1-sigma
        #ax.fill_between(dist_fits, fun_dist_snr(dist_fits, (a_fit - a_err)), fun_dist_snr(dist_fits, (a_fit + a_err)), color='black', alpha= 0.3, label=r"$1 \sigma $-band")

    if SNR_thr_line:
        ax.plot(np.linspace(min(dist_fits), max(dist_fits), 1000), merger_uni.detection_SNR*np.ones(1000), color='grey', alpha=0.8, linestyle='--', label=legend_label)
        
    ax.set_yscale('log')
    ax.yaxis.set_major_formatter(mticker.LogFormatterMathtext())
    cax = ax.inset_axes([1.02, 0.0, 0.05, 1.0]) 
    cbar = ax.figure.colorbar(scat, ax=ax, cax=cax)
    cbar.set_label(r'Count')
    cbar.solids.set_rasterized(True)
    ax.set_xlabel(r'Redshift $z$')
    ax.set_ylabel(r'SNR')
    ax.set_title(r'Distance SNR Relation')
    ax.legend()
    print(rf'Fit: $a \cdot \frac{{(1 + z)^{{\frac{{5}}{{6}}}}}}{{d_l(z)}}; a={a_string}$')
    return ax

def plot_dist_dur(merger_uni, used_species=['BNS', 'BBH', 'NSBH'], log_dur=True, log_dist=True, bin_num=100, cmap=['Reds', 'Blues', 'Greens'], alpha=0.3, markersize=0.5):
    fig, ax = plt.subplots()

    species_data = []
    all_densities = []
    legend_handles = []

    for i,species in enumerate(used_species):
        spec = getattr(merger_uni, species)
        dur = getattr(spec, 'merger_endtime') - getattr(spec, 'merger_starttime')[0]
        dist_z = getattr(spec, 'dist_in_z')[0]
        
        if log_dur:
            dur_lh = np.log10(dur)
        else:
            dur_lh = dur
        if log_dist:
            dist_z_lh = np.log10(dist_z)
        else:
            dist_z_lh = dist_z

        #create histogram and interpolate for smoother visual
        h, bine_x, bine_y = np.histogram2d(dist_z_lh, dur_lh, bins=bin_num)
        bin_mid_x = 0.5 * (bine_x[1:] + bine_x[:-1])
        bin_mid_y = 0.5 * (bine_y[1:] + bine_y[:-1])
        interp_h =  interpolate.interpn((bin_mid_x, bin_mid_y), h, np.vstack([dist_z_lh, dur_lh]).T, method='linear',bounds_error=False, fill_value=0)


        #plot points with lower density first
        ind_sort = np.argsort(interp_h)
        dur_s = dur[ind_sort]
        dist_z_s = dist_z[ind_sort]
        interp_h_s = interp_h[ind_sort]

        #count needs to be bigger than zero for log scale
        pos_den = interp_h_s > 0
        dur_s = dur_s[pos_den]
        dist_z_s = dist_z_s[pos_den]
        interp_h_s = interp_h_s[pos_den]


        species_data.append((i, species, dist_z_s, dur_s, interp_h_s))
        all_densities.append(interp_h_s)

    #normalizing
    all_densities = np.concatenate(all_densities)   #find mins and maxs
    common_norm = col.LogNorm(vmin=all_densities.min(), vmax=all_densities.max())
    #common_norm = Normalize(vmin=all_densities.min(), vmax=all_densities.max())

    #Sort data after maximal values
    #species_data.sort(key=lambda item: item[4].max())

    for i, species, dist_z_s, dur_s, interp_h_s in species_data:
        scat = ax.scatter(dist_z_s, dur_s, c=interp_h_s, cmap=cmap[i], s=markersize, marker='.', linewidths=0, edgecolors='none', alpha=alpha, norm=common_norm, rasterized=True)
        c = plt.get_cmap(cmap[i])(0.75)
        legend_handles.append(Line2D([], [], marker='o', linestyle='None', markerfacecolor=c, markeredgecolor=c, markersize=5, label=species))

    if log_dur:
        ax.set_yscale('log')
        ax.yaxis.set_major_formatter(mticker.LogFormatterMathtext())
    if log_dist:
        ax.set_xscale('log')
        ax.xaxis.set_major_formatter(mticker.LogFormatterMathtext())

    cax = ax.inset_axes([1.02, 0.0, 0.05, 1.0]) 
    sm = cm.ScalarMappable(norm=common_norm, cmap='Greys')
    cbar = ax.figure.colorbar(sm, ax=ax, cax=cax)
    cbar.set_label(r'Count Common Norm')
    cbar.solids.set_rasterized(True)
    ax.grid(True)
    ax.set_axisbelow(True)
    ax.set_xlabel(r'Redshift $z$')
    ax.set_ylabel(r'Signal Duration [\unit{\second}]')
    ax.set_title(r'Distance Signal Duration Relation')
    ax.legend(handles=legend_handles, numpoints=1)
    return ax

def plot_duration_snr(merger_uni, used_species=['BNS', 'BBH', 'NSBH'], SNR_corr=True, SNR_thr_line=True, bin_num=100, cmap=['Reds', 'Blues', 'Greens'], alpha=0.3, markersize=0.5, legend_label=None):
    if SNR_corr:
        snr_string = 'SNR_corr'
    else:
        snr_string = 'SNR'
    if legend_label==None:
        legend_label = f'SNR thr: {merger_uni.detection_SNR}'
    fig, ax = plt.subplots()

    species_data = []
    all_densities = []
    legend_handles = []

    for i,species in enumerate(used_species):
        spec = getattr(merger_uni, species)
        snr = getattr(spec, snr_string)
        dur = getattr(spec, 'merger_endtime') - getattr(spec, 'merger_starttime')[0]
        snr_log = np.log10(snr)

        #create histogram and interpolate for smoother visual
        h, bine_x, bine_y = np.histogram2d(dur, snr_log, bins=bin_num)
        bin_mid_x = 0.5 * (bine_x[1:] + bine_x[:-1])
        bin_mid_y = 0.5 * (bine_y[1:] + bine_y[:-1])
        interp_h =  interpolate.interpn((bin_mid_x, bin_mid_y), h, np.vstack([dur, snr_log]).T, method='linear',bounds_error=False, fill_value=0)

        #plot points with lower density first
        ind_sort = np.argsort(interp_h)
        dur_s = dur[ind_sort]
        snr_s = snr[ind_sort]
        interp_h_s = interp_h[ind_sort]

        #count needs to be bigger than zero for log scale
        pos_den = interp_h_s > 0
        dur_s = dur_s[pos_den]
        snr_s = snr_s[pos_den]
        interp_h_s = interp_h_s[pos_den]

        species_data.append((i, species, dur_s, snr_s, interp_h_s))
        all_densities.append(interp_h_s)

    #normalizing
    all_densities = np.concatenate(all_densities)   #find mins and maxs
    common_norm = col.LogNorm(vmin=all_densities.min(), vmax=all_densities.max())
    #common_norm = Normalize(vmin=all_densities.min(), vmax=all_densities.max())

    #Sort data after maximal values
    #species_data.sort(key=lambda item: item[4].max())

    for i, species, dur_s, snr_s, interp_h_s in species_data:
        scat = ax.scatter(dur_s, snr_s, c=interp_h_s, cmap=cmap[i], s=markersize, marker='.', linewidths=0, edgecolors='none', alpha=alpha, norm=common_norm, rasterized=True)
        c = plt.get_cmap(cmap[i])(0.75)
        legend_handles.append(Line2D([], [], marker='o', linestyle='None', markerfacecolor=c, markeredgecolor=c, markersize=5, label=species))

    if SNR_thr_line:
        all_dur = np.concatenate([d[2] for d in species_data])
        thr_line, = ax.plot(np.linspace(all_dur.min(), all_dur.max(), 1000), merger_uni.detection_SNR * np.ones(1000), color='grey', alpha=0.8, linestyle='--', label=legend_label)
        legend_handles.insert(0, thr_line)

    ax.set_yscale('log')
    ax.yaxis.set_major_formatter(mticker.LogFormatterMathtext())
    cax = ax.inset_axes([1.02, 0.0, 0.05, 1.0]) 
    sm = cm.ScalarMappable(norm=common_norm, cmap='Greys')
    cbar = ax.figure.colorbar(sm, ax=ax, cax=cax)
    cbar.set_label(r'Count Common Norm')
    cbar.solids.set_rasterized(True)
    ax.set_xlabel(r'Signal Duration [\unit{\second}]')
    ax.set_ylabel(r'SNR')
    ax.set_title(r'Signal Duration SNR Relation')
    ax.legend(handles=legend_handles, numpoints=1)
    return ax

def fun_chirp_snr(chirp_mass, a):
    return a * chirp_mass**(5/6)

def plot_rchirpmass_snr(merger_uni, SNR_corr=True, SNR_thr_line=True, bin_num=100, cmap='turbo', fit=True, markersize=1.0, legend_label=None):
    if SNR_corr:
        snr_string = 'SNR_corr'
    else:
        snr_string = 'SNR'
    if legend_label==None:
        legend_label = f'SNR thr: {merger_uni.detection_SNR}'
    snr = np.array([])
    rchirp_m = np.array([])
    for species in merger_uni.used_species:
        spec = getattr(merger_uni, species)
        snr = np.append(snr, getattr(spec, snr_string))
        redshifted_chirp_m = (1 + getattr(spec, 'dist_in_z')[0]) * chirp_mass(getattr(spec, 'm1'), getattr(spec, 'm2'))
        rchirp_m = np.append(rchirp_m, redshifted_chirp_m)
    snr_log = np.log10(snr)

    #create histogram and interpolate for smoother visual
    h, bine_x, bine_y = np.histogram2d(rchirp_m, snr_log, bins=bin_num)
    bin_mid_x = 0.5 * (bine_x[1:] + bine_x[:-1])
    bin_mid_y = 0.5 * (bine_y[1:] + bine_y[:-1])
    interp_h =  interpolate.interpn((bin_mid_x, bin_mid_y), h, np.vstack([rchirp_m, snr_log]).T, method='linear',bounds_error=False, fill_value=0)

    #plot points with lower density first
    ind_sort = np.argsort(interp_h)
    rchirp_m_s = rchirp_m[ind_sort]
    snr_s = snr[ind_sort]
    interp_h_s = interp_h[ind_sort]

    #count needs to be bigger than zero for log scale
    pos_den = interp_h_s > 0
    rchirp_m_s = rchirp_m_s[pos_den]
    snr_s = snr_s[pos_den]
    interp_h_s = interp_h_s[pos_den]

    if fit:
        ind_fits = np.argsort(rchirp_m)
        rchirp_m_fits = rchirp_m[ind_fits]
        snr_fits = snr[ind_fits]
        popt, pcov = curve_fit(fun_chirp_snr, rchirp_m_fits, snr_fits)
        a_fit = popt[0]
        a_err = np.sqrt(pcov[0][0]) #only one entry as just one parameter

    fig, ax = plt.subplots()
    scat = ax.scatter(rchirp_m_s, snr_s, c=interp_h_s, cmap=cmap, s=markersize, marker='.', linewidths=0, edgecolors='none', norm=col.LogNorm(vmin=interp_h_s.min(), vmax=interp_h_s.max()), rasterized=True) 
    
    if fit:
        a_string = format_fit_parameters(a_fit, a_err)
        ax.plot(rchirp_m_fits, fun_chirp_snr(rchirp_m_fits, a_fit), color='black', label=rf'Fit')

    if SNR_thr_line:
        ax.plot(np.linspace(min(rchirp_m), max(rchirp_m), 1000), merger_uni.detection_SNR*np.ones(1000), color='grey', alpha=0.8, linestyle='--', label=legend_label)
        
    ax.set_yscale('log')
    cax = ax.inset_axes([1.02, 0.0, 0.05, 1.0]) 
    cbar = ax.figure.colorbar(scat, ax=ax, cax=cax)
    cbar.set_label(r'Count')
    cbar.solids.set_rasterized(True)
    ax.set_xlabel(r'$\mathcal{M}^z [M_{\odot}]$')
    ax.set_ylabel(r'SNR')
    ax.set_title(r'$\mathcal{M}^z$ SNR Relation')
    ax.legend()
    print(rf'Fit: $a \cdot (\mathcal{{M}}^{{z}})^{{\frac{{5}}{{6}}}}; a={a_string}$')
    return ax

def plot_rchirpmass_duration(merger_uni, log_m=True, log_dur=True, bin_num=100, cmap='turbo', markersize=1.0): 
    rchirp_m = np.array([])
    dur = np.array([])
    for species in merger_uni.used_species:
        spec = getattr(merger_uni, species)
        redshifted_chirp_m = (1 + getattr(spec, 'dist_in_z')[0]) * chirp_mass(getattr(spec, 'm1'), getattr(spec, 'm2'))
        rchirp_m = np.append(rchirp_m, redshifted_chirp_m)
        duration = getattr(spec, 'merger_endtime') - getattr(spec, 'merger_starttime')[0]
        dur = np.append(dur, duration)

    if log_m:
        rchirp_m_lh = np.log10(rchirp_m)
    else:
        rchirp_m_lh = rchirp_m
    if log_dur:
        dur_lh = np.log10(dur)
    else:
        dur_lh = dur

    #create histogram and interpolate for smoother visual
    h, bine_x, bine_y = np.histogram2d(rchirp_m_lh, dur_lh, bins=bin_num)
    bin_mid_x = 0.5 * (bine_x[1:] + bine_x[:-1])
    bin_mid_y = 0.5 * (bine_y[1:] + bine_y[:-1])
    interp_h =  interpolate.interpn((bin_mid_x, bin_mid_y), h, np.vstack([rchirp_m_lh, dur_lh]).T, method='linear',bounds_error=False, fill_value=0)

    #plot points with lower density first
    ind_sort = np.argsort(interp_h)
    dur_s = dur[ind_sort]
    rchirp_m_s = rchirp_m[ind_sort]
    interp_h_s = interp_h[ind_sort]

    #count needs to be bigger than zero for log scale
    pos_den = interp_h_s > 0
    dur_s = dur_s[pos_den]
    rchirp_m_s = rchirp_m_s[pos_den]
    interp_h_s = interp_h_s[pos_den]

    fig, ax = plt.subplots()
    scat = ax.scatter(rchirp_m_s, dur_s, c=interp_h_s, cmap=cmap, s=markersize, marker='.', linewidths=0, edgecolors='none', norm=col.LogNorm(vmin=interp_h_s.min(), vmax=interp_h_s.max()), rasterized=True) 

    if log_dur:
        ax.set_yscale('log')
    if log_m:
        ax.set_xscale('log')

    cax = ax.inset_axes([1.02, 0.0, 0.05, 1.0]) 
    cbar = ax.figure.colorbar(scat, ax=ax, cax=cax)
    cbar.set_label(r'Count')
    cbar.solids.set_rasterized(True)
    ax.set_xlabel(r'$\mathcal{M}^z [M_{\odot}]$')
    ax.set_ylabel(r'Signal Duration [\unit{\second}]')
    ax.set_title(r'$\mathcal{M}^z$ Signal Duration Relation')
    #ax.legend()
    return ax

def plot_chi_eff_snr(merger_uni, m_z_shift=False, bin_num=100, other_hists=True, cmap='turbo', SNR_corr=True, SNR_thr_line=True, markersize=2.0, legend_label=None):
    if SNR_corr:
        snr_string = 'SNR_corr'
    else:
        snr_string = 'SNR'

    if legend_label==None:
        legend_label = f'SNR thr: {merger_uni.detection_SNR}'

    spec = getattr(merger_uni, 'BBH') #only interesting for BBH as other systems have no spin

    snr = getattr(spec, snr_string)
    snr_log = np.log(snr)


    if m_z_shift:
        mass1 = (1 + getattr(spec, 'dist_in_z')[0]) * getattr(spec, 'm1')
        mass2 = (1 + getattr(spec, 'dist_in_z')[0]) * getattr(spec, 'm2')
    else:
        mass1 = getattr(spec, 'm1')
        mass2 = getattr(spec, 'm2')

    spin_magn1 = getattr(spec, 'spin1')[0][0]
    spin_tilt1 = getattr(spec, 'spin1')[1][0]   #spin tilt is just theta of spin in spherical coords.
    spin_magn2 = getattr(spec, 'spin2')[0][0]
    spin_tilt2 = getattr(spec, 'spin2')[1][0]
    chi_eff = (mass1 * spin_magn1 * np.cos(spin_tilt1) + mass2 * spin_magn2 * np.cos(spin_tilt2)) / (mass1 + mass2)

    #create histogram and interpolate for smoother visual
    h, bine_x, bine_y = np.histogram2d(chi_eff, snr_log, bins=bin_num)
    bin_mid_x = 0.5 * (bine_x[1:] + bine_x[:-1])
    bin_mid_y = 0.5 * (bine_y[1:] + bine_y[:-1])
    interp_h =  interpolate.interpn((bin_mid_x, bin_mid_y), h, np.vstack([chi_eff, snr_log]).T, method='linear', bounds_error=False, fill_value=0)

    #plot points with lower density first
    ind_sort = np.argsort(interp_h)
    snr_s = snr[ind_sort]
    chi_eff_s = chi_eff[ind_sort]
    interp_h_s = interp_h[ind_sort]

    #count needs to be bigger than zero for log scale
    pos_den = interp_h_s > 0
    snr_s = snr_s[pos_den]
    chi_eff_s = chi_eff_s[pos_den]
    interp_h_s = interp_h_s[pos_den]
    
    if other_hists:

        fig = plt.figure()

        gs = GridSpec(nrows=3, ncols=3, width_ratios=[4, 1, 0.15], height_ratios=[1, 4, 0.3], wspace=0.01, hspace=0.01, figure=fig)

        ax_main = fig.add_subplot(gs[1, 0])        
        ax_hist_1 = fig.add_subplot(gs[0, 0], sharex=ax_main)
        ax_hist_2 = fig.add_subplot(gs[1, 1], sharey=ax_main)
        ax_cbar = fig.add_subplot(gs[1, 2])      

        chi_eff_mean = np.mean(h, axis=1)
        snr_mean = np.mean(h, axis=0)

        scat = ax_main.scatter(chi_eff_s, snr_s, c=interp_h_s, cmap=cmap, s=markersize, marker='.', linewidths=0, edgecolors='none', norm=col.LogNorm(vmin=interp_h_s.min(), vmax=interp_h_s.max()), rasterized=True) 
        ax_hist_1.stairs(chi_eff_mean, bine_x, orientation='vertical')
        #ax_hist_1.plot(bin_mid_x, chi_eff_mean)
        ax_hist_1.set_ylabel(r'$\overline{hist}$')  #mean of histogram
        ax_hist_2.stairs(snr_mean, np.exp(bine_y), orientation='horizontal')
        #ax_hist_2.plot(snr_mean, np.exp(bin_mid_y))
        ax_hist_2.set_xlabel(r'$\overline{hist}$')  #mean of histogram

        if SNR_thr_line:
            ax_main.plot(np.linspace(min(chi_eff), max(chi_eff), 1000), merger_uni.detection_SNR*np.ones(1000), color='grey', alpha=0.8, linestyle='--', label=legend_label)
        
        ax_main.set_yscale('log')
        cbar = fig.colorbar(scat, cax=ax_cbar, label='h')
        cbar.set_label(r'Count')
        cbar.solids.set_rasterized(True)

        ax_main.grid(True)
        ax_main.set_axisbelow(True)
        ax_main.set_xlabel(r'$\chi_{\text{eff}}$')
        ax_main.set_ylabel(r'SNR')
        fig.suptitle(r'Effective Aligned Spin SNR Relation')
        ax_main.legend()
        plt.setp(ax_hist_1.get_xticklabels(), visible=False)
        #plt.setp(ax_hist_1.get_yticklabels(), visible=False)
        #plt.setp(ax_hist_2.get_xticklabels(), visible=False)
        plt.setp(ax_hist_2.get_yticklabels(), visible=False)
        return fig, ax_main, ax_hist_1, ax_hist_2, ax_cbar 

    else:
        fig, ax = plt.subplots()
        scat = ax.scatter(chi_eff_s, snr_s, c=interp_h_s, cmap=cmap, s=0.1, norm=col.LogNorm(vmin=interp_h_s.min(), vmax=interp_h_s.max()), rasterized=True) 
        if SNR_thr_line:
            ax.plot(np.linspace(min(chi_eff), max(chi_eff), 1000), merger_uni.detection_SNR*np.ones(1000), color='grey', alpha=0.8, linestyle='--', label=legend_label)
        
        ax.set_yscale('log')
        ax.yaxis.set_major_formatter(mticker.LogFormatterMathtext())

        cbar = ax.figure.colorbar(scat, ax=ax)
        cbar.set_label(r'Count')
        cbar.solids.set_rasterized(True)
        ax.grid(True)
        ax.set_axisbelow(True)
        ax.set_xlabel(r'$\chi_{\text{eff}}$')
        ax.set_ylabel(r'SNR')
        ax.set_title(r'Effective Aligned Spin SNR Relation')
        ax.legend()
        return ax

def plot_dur_chi_eff(merger_uni, m_z_shift=False, bin_num=100, cmap='turbo', markersize=1.0): 
    spec = getattr(merger_uni, 'BBH') #only interesting for BBH as other systems have no spin
    dur = getattr(spec, 'merger_endtime') - getattr(spec, 'merger_starttime')[0]

    if m_z_shift:
        mass1 = (1 + getattr(spec, 'dist_in_z')[0]) * getattr(spec, 'm1')
        mass2 = (1 + getattr(spec, 'dist_in_z')[0]) * getattr(spec, 'm2')
    else:
        mass1 = getattr(spec, 'm1')
        mass2 = getattr(spec, 'm2')

    spin_magn1 = getattr(spec, 'spin1')[0][0]
    spin_tilt1 = getattr(spec, 'spin1')[1][0]   #spin tilt is just theta of spin in spherical coords.
    spin_magn2 = getattr(spec, 'spin2')[0][0]
    spin_tilt2 = getattr(spec, 'spin2')[1][0]
    chi_eff = (mass1 * spin_magn1 * np.cos(spin_tilt1) + mass2 * spin_magn2 * np.cos(spin_tilt2)) / (mass1 + mass2)

    #create histogram and interpolate for smoother visual
    h, bine_x, bine_y = np.histogram2d(chi_eff, dur, bins=bin_num)
    bin_mid_x = 0.5 * (bine_x[1:] + bine_x[:-1])
    bin_mid_y = 0.5 * (bine_y[1:] + bine_y[:-1])
    interp_h =  interpolate.interpn((bin_mid_x, bin_mid_y), h, np.vstack([chi_eff, dur]).T, method='linear', bounds_error=False, fill_value=0)

    #plot points with lower density first
    ind_sort = np.argsort(interp_h)
    dur_s = dur[ind_sort]
    chi_eff_s = chi_eff[ind_sort]
    interp_h_s = interp_h[ind_sort]

    #count needs to be bigger than zero for log scale
    pos_den = interp_h_s > 0
    dur_s = dur_s[pos_den]
    chi_eff_s = chi_eff_s[pos_den]
    interp_h_s = interp_h_s[pos_den]

    fig, ax = plt.subplots()
    scat = ax.scatter(chi_eff_s, dur_s, c=interp_h_s, cmap=cmap, s=markersize, marker='.', linewidths=0, edgecolors='none', norm=col.LogNorm(vmin=interp_h_s.min(), vmax=interp_h_s.max()), rasterized=True) 

    cax = ax.inset_axes([1.02, 0.0, 0.05, 1.0]) 
    cbar = ax.figure.colorbar(scat, ax=ax, cax=cax)
    cbar.set_label(r'Count')
    cbar.solids.set_rasterized(True)
    ax.set_xlabel(r'$\chi_{\text{eff}}$')
    ax.set_ylabel(r'Signal Duration [\unit{\second}]')
    ax.set_title(r'Effective Aligned Spin Signal Duration Relation')
    #ax.legend(fontsize=13)
    return ax

def plot_chi_p_snr(merger_uni, m_z_shift=False ,bin_num=100, cmap='turbo', SNR_corr=True, SNR_thr_line=True, markersize=1.0, legend_label=None): #tannenbaum, -zapfen
    if SNR_corr:
        snr_string = 'SNR_corr'
    else:
        snr_string = 'SNR'

    if legend_label==None:
        legend_label = f'SNR thr: {merger_uni.detection_SNR}'

    spec = getattr(merger_uni, 'BBH') #only interesting for BBH as other systems have no spin

    snr = getattr(spec, snr_string)
    snr_log = np.log(snr)


    if m_z_shift:
        mass1 = (1 + getattr(spec, 'dist_in_z')[0]) * getattr(spec, 'm1')
        mass2 = (1 + getattr(spec, 'dist_in_z')[0]) * getattr(spec, 'm2')
    else:
        mass1 = getattr(spec, 'm1')
        mass2 = getattr(spec, 'm2')
    q = mass2 / mass1

    spin_magn1 = getattr(spec, 'spin1')[0][0]
    spin_tilt1 = getattr(spec, 'spin1')[1][0]
    chi1_inp = spin_magn1 * np.sin(spin_tilt1)
    spin_magn2 = getattr(spec, 'spin2')[0][0]
    spin_tilt2 = getattr(spec, 'spin2')[1][0]
    chi2_inp = spin_magn2 * np.sin(spin_tilt2)
    rat_frac = (q*(4*q + 3)) / (4 + 3*q)
    chi_p = np.maximum(chi1_inp, rat_frac * chi2_inp)

    #create histogram and interpolate for smoother visual
    h, bine_x, bine_y = np.histogram2d(chi_p, snr_log, bins=bin_num)
    bin_mid_x = 0.5 * (bine_x[1:] + bine_x[:-1])
    bin_mid_y = 0.5 * (bine_y[1:] + bine_y[:-1])
    interp_h =  interpolate.interpn((bin_mid_x, bin_mid_y), h, np.vstack([chi_p, snr_log]).T, method='linear', bounds_error=False, fill_value=0)

    #plot points with lower density first
    ind_sort = np.argsort(interp_h)
    snr_s = snr[ind_sort]
    chi_p_s = chi_p[ind_sort]
    interp_h_s = interp_h[ind_sort]

    #count needs to be bigger than zero for log scale
    pos_den = interp_h_s > 0
    snr_s = snr_s[pos_den]
    chi_p_s = chi_p_s[pos_den]
    interp_h_s = interp_h_s[pos_den]

    fig, ax = plt.subplots()
    scat = ax.scatter(chi_p_s, snr_s, c=interp_h_s, cmap=cmap, s=markersize, marker='.', linewidths=0, edgecolors='none', norm=col.LogNorm(vmin=interp_h_s.min(), vmax=interp_h_s.max()), rasterized=True) 

    if SNR_thr_line:
        ax.plot(np.linspace(min(chi_p), max(chi_p), 1000), merger_uni.detection_SNR*np.ones(1000), color='grey', alpha=0.8, linestyle='--', label=legend_label)
        
    ax.set_yscale('log')

    cax = ax.inset_axes([1.02, 0.0, 0.05, 1.0]) 
    cbar = ax.figure.colorbar(scat, ax=ax, cax=cax)
    cbar.set_label(r'Count')
    cbar.solids.set_rasterized(True)
    ax.set_xlabel(r'$\chi_{\text{p}}$')
    ax.set_ylabel(r'SNR')
    ax.set_title(r'Effective Precessing Spin SNR Relation')
    ax.legend()
    return ax

def num_detstat_display(merger_uni, SNR_corr=True, merger_species = ['BBH', 'NSBH', 'BNS']):

    if SNR_corr:
        SNR_string = 'SNR_corr'
    else:
        SNR_string = 'SNR'

    amount_total = []
    amount_det = []

    for species in merger_species:
        spec = getattr(merger_uni, species)
        SNRs = getattr(spec, SNR_string)
        amount_total.append(len(SNRs))
        amount_det.append(len(SNRs[SNRs>merger_uni.detection_SNR]))

    amount_total = np.array(amount_total)
    amount_det = np.array(amount_det)

    print('Order of merger types:', merger_species)

    print('Total amount of signal of this type:', amount_total)

    print('Total number all:', np.sum(amount_total))

    print('Total number of detected signals of this type:', amount_det)

    print('Total number detected:', np.sum(amount_det))

    print('Ratio detected of Total Number:', np.sum(amount_det)/np.sum(amount_total))

    print('Ratio detected of total population:', amount_det/amount_total)

    print('Ratio of merger type for detected signals:', amount_det/(np.sum(amount_det)))
    
    #return amount_total, amount_det

def analytical_exp_std_timesep(num_samples, sep_crit, sim_time=31536000):#sim_time is standard seconds in year 60*60*24*365 = 31536000
    if 2*sep_crit > sim_time:
        raise ValueError('Separation limit is too small for sim time 2tau>T!')
    p = 1 - (1 - sep_crit/sim_time)**num_samples
    expectation_val = (num_samples - 1) * p
    variance = (num_samples - 1) * p * (1 - p) + (((num_samples - 1)**2 - (num_samples - 2)) * (2 * p - 1 + (1 - 2*sep_crit/sim_time)**num_samples - p**2))
    std = np.sqrt(variance)
    std_rat = std/(num_samples - 1)

    return p, std_rat, expectation_val, std

def count_pairproblems(variable, delta_p):
    variable.sort() #only works if sorted
    num = len(variable)
    problem_pairs = 0
    if num < 2:
        raise(ValueError("Only one element in array!"))
    j = 1
    for i in range(num-1):
        j = max(j, i + 1)   #j could be to small
        while j < num and variable[j] - variable[i] < delta_p:
            j += 1
        problem_pairs += (j - i - 1)    #from (j-1) to (i+1)
    total_num = num * (num - 1) // 2    #for two index pair there are N over 2 combinations
    return problem_pairs, total_num

def ov_rchirpmass_problems(merger_uni, SNR_corr=True, SNR_thr=0):  #thresholds for BBH and BNS in Paper: https://journals.aps.org/prd/pdf/10.1103/PhysRevD.104.044010
    if SNR_corr:
        snr_string ='SNR_corr'
    else:
        snr_string = 'SNR'
    species_arr = ['BBH', 'BNS']
    rchirpmass_sep_problem = [10**(-1), 10**(-4)]   #BBH, BNS

    problems_rat_coll = []

    for i, species in enumerate(species_arr):
        spec = getattr(merger_uni, species)
        SNR = getattr(spec, snr_string)
        SNR_mask = SNR > SNR_thr
        rchirp_mass = (1 + getattr(spec, 'dist_in_z')[0]) * chirp_mass(getattr(spec, 'm1'), getattr(spec, 'm2'))
        rchirp_mass = rchirp_mass[SNR_mask]
        rchirp_mass.sort()

        problems, total_num = count_pairproblems(rchirp_mass, rchirpmass_sep_problem[i])
        problems_rat = problems / total_num
        problems_rat_coll.append(problems_rat)
        print(f"Problematic cases ratio for {species}: {problems_rat}" )

    return problems_rat_coll

def plot_frange_histogram(merger_uni, SNR_corr=True, rat=0.5, bin_num=200, den_bin_num=100, markersize=1, alpha=0.5):
    if SNR_corr:
        snr_string = 'SNR_corr'
    else:
        snr_string = 'SNR'
    totmass_source = np.array([])
    dist_z = np.array([])
    snr = np.array([])
    for species in merger_uni.used_species:
        spec = getattr(merger_uni, species)

        totmass_source = np.append(totmass_source, (getattr(spec, 'm1') + getattr(spec, 'm2')))
        dist_z = np.append(dist_z, getattr(spec, 'dist_in_z')[0])
        snr = np.append(snr, getattr(spec, snr_string))

    thr_filter = snr > merger_uni.detection_SNR

    #totmass_bine = np.logspace(np.log(min(totmass_source))*0.999, np.log(max(totmass_source))*1.001, bin_num, base=np.e)
    totmass_bine = np.linspace(np.log10(min(totmass_source))*0.999, np.log10(max(totmass_source))*1.001, bin_num)

    bin_assign = np.searchsorted(totmass_bine, np.log10(totmass_source), side='left') - 1 

    bin_cen_rat = []
    thr_dist_rat = []

    bin_cen_ndf = []
    non_det_first = []  #first that is not detected

    bin_cen_dl = []
    det_last = []   #last one that was detected

    for i in range(len(totmass_bine) - 1):
        in_bin = (bin_assign == i)

        # no empty bins
        if np.sum(in_bin) == 0:
            continue

        dists_in_bin = dist_z[in_bin]
        #snr_in_bin = snr[in_bin]
        thrf_in_bin = thr_filter[in_bin]

        # sort events after distance
        ind_s = np.argsort(dists_in_bin)
        dist_s = dists_in_bin[ind_s]
        #snr_s = snr_in_bin[ind_s]
        #thrf_s = snr_s > SNR_threshold
        thrf_s = thrf_in_bin[ind_s]

        if np.any(thrf_s == False): #argmax/min faster than where
            ind_ndf = np.argmin(thrf_s) #first that is not true
            non_det_first.append(dist_s[ind_ndf])
            bin_cen_ndf.append(0.5 * (totmass_bine[i] + totmass_bine[i+1]))
            #bin_cen_ndf.append(np.sqrt(totmass_bine[i] * totmass_bine[i+1]))

        if np.any(thrf_s):
            ind_dl = len(thrf_s) - 1 - np.argmax(thrf_s[::-1])    #last that is True/count from reverse direction and calculate back to foward array len - 1 - ind (-1 because start at zero)
            det_last.append(dist_s[ind_dl])
            bin_cen_dl.append(0.5 * (totmass_bine[i] + totmass_bine[i+1]))
            #bin_cen_dl.append(np.sqrt(totmass_bine[i] * totmass_bine[i+1]))

        #window_size = max(3, min(10, len(thrf_s) // 5))
        window_size = 10
        
        #if low point count
        if len(thrf_s) < window_size:
            if np.mean(thrf_s) < rat:
                continue
                #dist_crit = 0.0
            else:
                dist_crit = dist_s[-1]
            thr_dist_rat.append(dist_crit)
            bin_cen_rat.append(0.5 * (totmass_bine[i] + totmass_bine[i+1]))
            #bin_cen_50.append(np.sqrt(totmass_bine[i] * totmass_bine[i+1]))
            continue

        local_above_thr = np.convolve(thrf_s, np.ones(window_size), mode='valid')
        ratio_in_window = local_above_thr / window_size

        #find the last window where rate below rat: e.g. 0.5
        fbelow_rat = np.where(ratio_in_window >= rat)[0]

        if len(fbelow_rat) > 0:
            #last window bigger/eq rat
            idx_crit = fbelow_rat[-1]
            if idx_crit == 0:#none under rat take largest distance
                dist_crit = dist_s[-1]
                #dist_crit = 0.0
            else:
                dist_crit = dist_s[idx_crit]
        else:   #no ratio above or eq. rat -> next bin
            continue
        
        thr_dist_rat.append(dist_crit)
        bin_cen_rat.append(0.5 * (totmass_bine[i] + totmass_bine[i+1]))
        #bin_cen_rat.append(np.sqrt(totmass_bine[i] * totmass_bine[i+1]))


    plot_data = []
    all_densities = []

    for i in range(2):
        if i ==0:
            tomass = totmass_source[thr_filter]
            tomass_dlog = np.log10(totmass_source[thr_filter])
            disz = dist_z[thr_filter]
            disz_dlog = np.log10(dist_z[thr_filter])
        elif i==1:
            tomass = totmass_source[~thr_filter]
            tomass_dlog = np.log10(totmass_source[~thr_filter])
            disz = dist_z[~thr_filter]
            disz_dlog = np.log10(dist_z[~thr_filter])
        else:
            raise(ValueError('Problem in Loop?!'))

            
        #create histogram and interpolate for smoother visual
        h, bine_x, bine_y = np.histogram2d(tomass_dlog, disz_dlog, bins=den_bin_num)
        bin_mid_x = 0.5 * (bine_x[1:] + bine_x[:-1])
        bin_mid_y = 0.5 * (bine_y[1:] + bine_y[:-1])
        interp_h =  interpolate.interpn((bin_mid_x, bin_mid_y), h, np.vstack([tomass_dlog, disz_dlog]).T, method='linear',bounds_error=False, fill_value=0)

        #plot points with lower density first
        ind_sort = np.argsort(interp_h)
        tomass_s = tomass[ind_sort]
        disz_s = disz[ind_sort]
        interp_h_s = interp_h[ind_sort]

        #count needs to be bigger than zero for log scale
        pos_den = interp_h_s > 0
        tomass_s = tomass_s[pos_den]
        disz_s = disz_s[pos_den]
        interp_h_s = interp_h_s[pos_den]

        plot_data.append((tomass_s, disz_s, interp_h_s))
        all_densities.append(interp_h_s)

    #normalizing
    all_densities = np.concatenate(all_densities)   #find mins and maxs
    common_norm = col.LogNorm(vmin=all_densities.min(), vmax=all_densities.max())

    legend_handles = []

    fig, ax = plt.subplots()

    scat_det = ax.scatter(plot_data[0][0], plot_data[0][1], c=plot_data[0][2], cmap='Blues', s=markersize, marker='.', linewidths=0, edgecolors='none', alpha=alpha, norm=common_norm, rasterized=True)
    c_blue = plt.get_cmap('Blues')(0.75)
    legend_handles.append(Line2D([], [], marker='o', linestyle='None', markerfacecolor=c_blue, markeredgecolor=c_blue, markersize=5, label='Detected'))
    scat_ndet = ax.scatter(plot_data[1][0], plot_data[1][1], c=plot_data[1][2], cmap='Reds', s=markersize, marker='.', linewidths=0, edgecolors='none', alpha=alpha, norm=common_norm, rasterized=True)
    c_red = plt.get_cmap('Reds')(0.75)
    legend_handles.append(Line2D([], [], marker='o', linestyle='None', markerfacecolor=c_red, markeredgecolor=c_red, markersize=5, label='Not Detected'))


    #ax.plot(totmass_source[thr_filter], dist_z[thr_filter], linestyle='', marker='.', markersize=1)
    #ax.plot(totmass_source[~thr_filter], dist_z[~thr_filter], linestyle='', marker='.', color='r', alpha=1.0, markersize=1)
    lw=0.8
    ax.plot(10**np.array(bin_cen_ndf), non_det_first, color='deeppink', linewidth=lw)
    legend_handles.append(Line2D([0, 0], [0, 1], linewidth=lw, color='deeppink', label=r'Closest Non-Detection'))
    ax.plot(10**np.array(bin_cen_dl), det_last, color='goldenrod', linewidth=lw)
    legend_handles.append(Line2D([0, 0], [0, 1], linewidth=lw, color='goldenrod', label=r'Farthest Detection'))
    ax.plot(10**np.array(bin_cen_rat), thr_dist_rat, color='green', linewidth=lw)
    legend_handles.append(Line2D([0, 0], [0, 1], linewidth=lw, color='green', label=rf'{rat*100:g}\% Detection Limit'))
    
    #implemented as log, because of the histogram scaling
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.grid(True)
    ax.set_axisbelow(True)

    cax = ax.inset_axes([1.02, 0.0, 0.02, 1.0]) 
    sm = cm.ScalarMappable(norm=common_norm, cmap='Greys')
    cbar = ax.figure.colorbar(sm, ax=ax, cax=cax)
    cbar.set_label(r'Count Common Norm')
    cbar.solids.set_rasterized(True)
    
    ax.set_title(r'Range Plot from ET Simulation')
    ax.set_xlabel(r'Total Mass $[M_{\odot}]$')
    ax.set_ylabel(r'Redshift $z$')#distance
    ax.legend(handles=legend_handles)
    return ax

def SNR_Pdf_mrates(merger_unis, SNR_corr=True, SNR_threshold=8, stairs=False, fill=True, bin_num=500, merger_spec=['BBH', 'NSBH', 'BNS']):

    if SNR_corr:
        SNR_string = 'SNR_corr'
    else:
        SNR_string = 'SNR'

    SNR_all = []

    if len(merger_unis)!=3:
        raise(ValueError('Need exactly three merger universes low, med, high.'))

    for i in range(3):#works only for these three rates
        merger_uni = merger_unis[i]
        SNR_mu = np.array([],dtype=np.float64)

        for species in merger_spec:
            spec = getattr(merger_uni, species)
            SNRs = getattr(spec, SNR_string)
            SNR_mu = np.append(SNR_mu, SNRs)

        SNR_all.append(SNR_mu)

    SNR_all.sort(key=len) #always starts low

    SNR_all = [snr[snr >= SNR_threshold] for snr in SNR_all]    #filter out every SNR below threshold

    SNR_max = max(snr.max() for snr in SNR_all)
    #bin = np.linspace(0, SNR_max*1.0001, bin_num)
    bin = np.linspace(SNR_threshold*0.9999, SNR_max*1.0001, bin_num)

    fig, ax = plt.subplots()

    h_low, bine = np.histogram(SNR_all[0], bins=bin)    #same bins same bine
    h_med, bine = np.histogram(SNR_all[1], bins=bin)
    h_high, bine = np.histogram(SNR_all[2], bins=bin)

    if stairs:
        if fill:
            h_high_fill = np.append(h_high[0], h_high)
            h_low_fill = np.append(h_low[0], h_low)
            ax.fill_between(bine, h_low_fill, h_high_fill, step='pre', color='rosybrown', alpha=0.5, linewidth=0)

        ax.stairs(h_high, bine, alpha=0.5, color='red', linewidth=0.6, label='High')
        ax.stairs(h_med, bine, alpha=0.5, color='green', linewidth=0.8, label='Median')
        ax.stairs(h_low, bine, alpha=0.5, color='blue', linewidth=0.6, label='Low')
        #ax.stairs(h_high, bine, fill=True, alpha=0.5, color='red', label='High')
        #ax.stairs(h_med, bine, fill=True, alpha=0.5, color='green', label='Median')
        #ax.stairs(h_low, bine, fill=True, alpha=0.5, color='blue', label='Low')

    else:
        bin_cen = 0.5 * (bine[1:] + bine[:-1])
        if fill:
            ax.fill_between(bin_cen, h_low, h_high, color='rosybrown', alpha=0.5, linewidth=0)
        ax.plot(bin_cen, h_med, color='green', linewidth=0.8, label='Median')
        ax.plot(bin_cen, h_low, color='blue', linewidth=0.6, label='Low')
        ax.plot(bin_cen, h_high, color='red', linewidth=0.6, label='High')
        
    
    ax.set_yscale('log')
    ax.set_title(f'Histogramm of SNR Merger Rate Bounds')
    ax.set_xlabel(r'SNR')
    ax.set_ylabel(r'Count')
    ax.legend()
    return ax

def SNR_Pdf_histocomp(merger_unis, labels=None, cols=None, handle_order=None, SNR_corr=True, SNR_threshold=8, bin_num=500, merger_spec=['BBH', 'NSBH', 'BNS']):
    if labels == None:
        labels = [f"Merger Uni {i}" for i in range(1, len(merger_unis) + 1)]

    if SNR_corr:
        SNR_string = 'SNR_corr'
    else:
        SNR_string = 'SNR'

    SNR_all = []

    for i in range(len(merger_unis)):#works only for these three rates
        merger_uni = merger_unis[i]
        SNR_mu = np.array([],dtype=np.float64)

        for species in merger_spec:
            spec = getattr(merger_uni, species)
            SNRs = getattr(spec, SNR_string)
            SNR_mu = np.append(SNR_mu, SNRs)

        SNR_all.append(SNR_mu)

    SNR_all = [snr[snr >= SNR_threshold] for snr in SNR_all]    #filter out every SNR below threshold

    SNR_max = max(snr.max() for snr in SNR_all)
    #bin = np.linspace(0, SNR_max*1.0001, bin_num)
    bin = np.linspace(SNR_threshold*0.9999, SNR_max*1.0001, bin_num)

    fig, ax = plt.subplots()

    if cols==None:
        for i in range(len(merger_unis)):
            h, bine = np.histogram(SNR_all[i], bins=bin)
            ax.stairs(h, bine, label=labels[i], lw=0.6)

    else:
        for i in range(len(merger_unis)):
            h, bine = np.histogram(SNR_all[i], bins=bin)
            ax.stairs(h, bine, label=labels[i], color=cols[i], lw=0.6)
            ax.stairs(h, bine, fill=True, alpha=0.1, color=cols[i])

    ax.set_yscale('log')
    ax.set_title(r'Histogramm of SNR Comparison')
    ax.set_xlabel(r'SNR')
    ax.set_ylabel(r'Count')

    if handle_order == None:
        ax.legend()
    else:
        handles, labels = ax.get_legend_handles_labels()
        ax.legend([handles[idx] for idx in handle_order], [labels[idx] for idx in handle_order], title="List of Simulations:")

    return ax

def Plot_Kde_SNR_mult(Kde_xvals_coll, Kde_yvals_coll, names, cols=None, SNR_thr=8.0, handle_order=None,plot_data=False, to_max=True, plt_thr=True, labels=None):
    if labels is None:
        labels = ['Data from GWTC-4.0 (O4a)', f'SNR threshold: {SNR_thr}']

    fig, ax = plt.subplots()

    if cols==None:
        for i in range(len(names)):
            ax.plot(Kde_xvals_coll[i][0], Kde_yvals_coll[i][0], label=f'{names[i]} w/ thr')
            if to_max:
                ax.plot(Kde_xvals_coll[i][1], Kde_yvals_coll[i][1], linestyle='--', alpha=0.3, label=f'{names[i]} w/o thr')
    else:
        for i in range(len(names)):
            ax.plot(Kde_xvals_coll[i][0], Kde_yvals_coll[i][0], label=f'{names[i]} w/ thr', color=cols[i])
            if to_max:
                ax.plot(Kde_xvals_coll[i][1], Kde_yvals_coll[i][1], linestyle='--', color=cols[i], alpha=0.3, label=f'{names[i]} w/o thr')
    if plot_data:
        ax.plot(Kde_xvals_coll[0][0], Kde_yvals_coll[0][2], label=labels[0], color='orange')
    if plt_thr:
        ax.axvline(SNR_thr, linestyle='--', color='maroon', label=labels[1])

    if handle_order == None:
        ax.legend()
    else:
        handles, labels = ax.get_legend_handles_labels()
        ax.legend([handles[idx] for idx in handle_order], [labels[idx] for idx in handle_order], title="List of Simulations:")

    ax.set_title(r'KDE for PDF of SNR')
    ax.set_xlabel(r'SNR')
    ax.set_ylabel(r'KDE PDF value')
    return ax

def SNR_CCDF_comp(merger_unis, labels=None, cols=None, handle_order=None, SNR_corr=True, SNR_threshold=0, SNR_thr_line=True, bin_num=500, merger_spec=['BBH', 'NSBH', 'BNS']):
    #complementary cumulative distribtution function.
    if labels == None:
        labels = [f"Merger Uni {i}" for i in range(1, len(merger_unis) + 1)]

    if SNR_corr:
        SNR_string = 'SNR_corr'
    else:
        SNR_string = 'SNR'

    SNR_all = []

    for i in range(len(merger_unis)):#works only for these three rates
        merger_uni = merger_unis[i]
        SNR_mu = np.array([],dtype=np.float64)

        for species in merger_spec:
            spec = getattr(merger_uni, species)
            SNRs = getattr(spec, SNR_string)
            SNR_mu = np.append(SNR_mu, SNRs)

        SNR_all.append(SNR_mu)

    SNR_all = [snr[snr >= SNR_threshold] for snr in SNR_all]    #filter out every SNR below threshold

    SNR_max = max(snr.max() for snr in SNR_all)
    SNR_min = min(snr.min() for snr in SNR_all)

    #bin = np.linspace(SNR_threshold*0.9999, SNR_max*1.0001, bin_num)

    SNR_all_log = [np.log10(snr) for snr in SNR_all]
    bin = np.linspace(np.log10(SNR_min*0.9999), np.log10(SNR_max*1.0001), bin_num)

    fig, ax = plt.subplots()

    if cols==None:
        for i in range(len(merger_unis)):

            h, bine = np.histogram(SNR_all_log[i], bins=bin)
            h_ccdf = np.cumsum(h[::-1])[::-1]   #first invert to count from high to low/second invert for original sequence
            ax.stairs(h_ccdf, 10**(bine), label=labels[i])

    else:
        for i in range(len(merger_unis)):
            h, bine = np.histogram(SNR_all_log[i], bins=bin)
            h_ccdf = np.cumsum(h[::-1])[::-1] 
            ax.stairs(h_ccdf, 10**(bine), label=labels[i], colors=cols[i])
    if SNR_thr_line:
        ax.axvline(8.0, color='maroon', linestyle='--',label='SNR threshold: 8')

    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_title(r'CCDF of SNR Comparison')
    ax.set_xlabel(r'SNR')
    ax.set_ylabel(r'Cumulative Number of Events')

    if handle_order == None:
        ax.legend()
    else:
        handles, labels = ax.get_legend_handles_labels()
        ax.legend([handles[idx] for idx in handle_order], [labels[idx] for idx in handle_order], title="List of Simulations:")

    ax.grid(True, which='major', color='gray', linestyle='-', linewidth=0.3)
    ax.grid(True, which='minor', color='lightgray', linestyle='--', linewidth=0.18)
    ax.grid(True)
    ax.set_axisbelow(True)
    return ax