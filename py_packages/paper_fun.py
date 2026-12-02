import numpy as np
from scipy.integrate import trapezoid
import h5py
from bilby.core.result import read_in_result
from popsummary.popresult import PopulationResult
from scipy.integrate import cumulative_trapezoid, trapezoid


#functions for reading gwtc4 data https://zenodo.org/records/16911563
def gwtc4_get_params(dataset, param, rate = True):
    param = [param] if not isinstance(param, list) else param
    for p in param:
        dat = dataset.get_rates_on_grids(p)
        x = dat[0][0]
        pdf = dat[1]
    if rate:
        lamb = dataset.get_hyperparameter_samples(hyperparameters = 'lamb')
        pdf = pdf * (1 + 0.2)**lamb.reshape(-1,1)
    return x, pdf

def gwtc4_spindata_trans(pos, traces):
    pos_plot = pos.flatten()
    if len(pos_plot) == traces.shape[0]: 
        traces = np.transpose(traces)
    traces = traces[~np.isnan(traces).any(axis=-1)]
    dx = pos_plot[1] - pos_plot[0]
    traces_ = [y/(np.sum(y) * dx) for y in traces]
    traces = traces_
    quants = np.quantile(traces, (0.05, 0.5, 0.95), axis=0)    
    return pos_plot, quants[1]
