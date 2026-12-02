import numpy as np
from astropy.cosmology import Planck18
from astropy import units as u

def covol_term_R_mpc3 (z):
    diff_covol_mpc3 =  (Planck18.differential_comoving_volume(z) * 4 * np.pi*u.sr) * (1 / (1 + z))
    return diff_covol_mpc3

def covol_term_R_gpc3 (z):
    diff_covol_mpc3 =  (Planck18.differential_comoving_volume(z) * 4 * np.pi*u.sr) * (1 / (1 + z))
    diff_covol_gpc3 = diff_covol_mpc3.to(u.Gpc**3)
    return diff_covol_gpc3