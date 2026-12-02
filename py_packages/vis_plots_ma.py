
import popsummary
from matplotlib import pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm
import os

from py_packages.random_number_generator import ndim_inverse_transform_sampling


def plot_gen_masses(simnum, NS_cut_vis=True, cmap = 'inferno',model = 'fullpop4', plot_unc=True, markersize=5, alpha=1.0):
    #script_dir = os.getcwd()
    script_dir = os.path.dirname(os.path.abspath(__file__))
    if model == 'fullpop4':
        pdb_file = os.path.join(script_dir, '..', 'GWTC4', 'data_release', 'AllCBC_FullPop.h5')
        #pdb_file = os.path.join(script_dir, 'GWTC4, 'data_release', 'AllCBC_FullPop.h5')
        pdb_result = popsummary.popresult.PopulationResult(fname=pdb_file)
        (m1, m2), R = pdb_result.get_rates_on_grids('primary_mass_secondary_mass_joint_median')
        max_ind = np.digitize(180, m1) + 1
        R = R[:max_ind, :max_ind]
        m1 = m1[:max_ind]
        m2 = m2[:max_ind]
        R *= np.outer(m1, m2)
        m1_log = np.log(m1)
        m2_log = np.log(m2)
        pdf = R.copy()
        (_, _), pdb_U = pdb_result.get_rates_on_grids('primary_mass_secondary_mass_joint_uncertainty')
        pdb_U = np.nan_to_num(pdb_U)
        pdb_U = pdb_U + pdb_U.T - np.diag(np.diag(pdb_U))
        pdb_U = pdb_U[:max_ind, :max_ind]
        unc = pdb_U


    elif model =='bgp':
        bgp_file = os.path.join(script_dir, '..', 'GWTC4', 'data_release', 'AllCBC_FullPopBGP.h5')
        #bgp_file = os.path.join(script_dir, 'GWTC4, 'data_release', 'AllCBC_FullPopBGP.h5')
        bgp_result = popsummary.popresult.PopulationResult(fname=bgp_file)
        (bgp_m1, bgp_m2), bgp_R = bgp_result.get_rates_on_grids('ppd_primary_and_secondary_mass')
        m1_log = np.log(bgp_m1)
        m2_log = np.log(bgp_m2)
        pdf = bgp_R.copy()
        (_, _), bgp_U = bgp_result.get_rates_on_grids('uncert_ppd_primary_and_secondary_mass')
        unc = bgp_U

    else: 
        raise(NameError('No model available: Use fullpop4 or bgp'))
    
    sampling = ndim_inverse_transform_sampling(simnum, pdf, (m1_log, m2_log), indexing='xy')
    samples_log = sampling[0]
    #for edge cases ensure that m1>m2/especially important for low res
    m1_log = np.maximum(samples_log[:,0], samples_log[:,1])
    m2_log = np.minimum(samples_log[:,0], samples_log[:,1])

    majors = [1,3,10,30,100]
    major_names = ['1','3','10','30','100']
    xticks=np.log(np.concatenate((np.arange(1,10), np.arange(10,110,10))))
    #m1_log_mesh, m2_log_mesh = np.meshgrid(m1_log, m2_log, indexing=indexing)
    figure, ax = plt.subplots()

    if plot_unc:
        uncmin = 0.5
        uncmax = 50
        #cax2 = ax.inset_axes([-0.18, 0.0, 0.03, 1.0]) 
        cax2 = ax.inset_axes([-0.28, 0.0, 0.03, 1.0]) 
        im_unc = ax.imshow(unc.T, cmap='Reds',  norm=LogNorm(vmin=uncmin, vmax=uncmax), origin='lower', extent=(0,np.log(180),0,np.log(180)))
        cbar_unc = figure.colorbar(im_unc, ax=ax, cax=cax2, location='left', pad=0.14)
        #cbar_unc.ax.tick_params(labelsize=14)
        cbar_unc.set_label(r'Fractional Uncertainty')
        cbar_unc.solids.set_rasterized(True)

    ax.set_title(r'2d-PDF of Binary Masses')
    ax.set_xlabel(r'$m_1$ [$M_\odot$]')
    ax.set_ylabel(r'$m_2$ [$M_\odot$]')
    im = ax.imshow(pdf, cmap = cmap, norm=LogNorm(vmin=1e-3, vmax=1e3), origin='lower', extent=(0,np.log(180),0,np.log(180)), rasterized=True)
    cax1 = ax.inset_axes([1.02, 0.0, 0.03, 1.0]) 
    cbar = figure.colorbar(im, ax=ax, cax=cax1, location='right')
    #cbar.ax.tick_params()
    cbar.set_label(r'$\frac{\mathrm{d}^{2}\mathcal{R}}{\mathrm{d}(\ln m_1)\mathrm{d}(\ln m_2)} [\text{Gpc}^{-3} \ \text{yr}^{-1}]$')
    cbar.solids.set_rasterized(True)
    ax.set_xticks(xticks, minor=True)
    ax.set_yticks(xticks, minor=True)
    ax.set_xticks(np.log(np.array(majors)), major_names, minor=False)
    ax.set_yticks(np.log(np.array(majors)), major_names, minor=False)
    ax.scatter(m1_log, m2_log, s=markersize, alpha=alpha, color= 'black', label=r'Random Samples', marker='.', linewidths=0, edgecolors='none', rasterized=True)
    ax.grid(True)
    ax.set_axisbelow(True)

    if NS_cut_vis:
        NS_cut_log = np.log(2.5)
        n = 100
        ax.plot(NS_cut_log*np.ones(n), np.linspace(0, NS_cut_log, n), linestyle='--', color='fuchsia', lw=1.0, label=r'NS Border')
        ax.plot(np.linspace(NS_cut_log, np.log(180),n), NS_cut_log*np.ones(n), linestyle='--', color='fuchsia', lw=1.0)

    ax.legend(loc='upper left')
    return ax
