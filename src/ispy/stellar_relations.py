"""M dwarf mass, radius and temperature relations. **Work in progress.**

Moved out of `spectra.py`, unchanged, so that module holds only spectrum handling. Nothing in
ispy uses these functions yet, and they are not exported from the package. Known issues to
resolve before relying on them:

* `sphinx_from_parameters` ignores its `mass` argument (it is overwritten with 0.24), and
  its `logg` argument is unused (the packaged SPHINX models all have logg 5.0).
  Its Teff is rounded up to a multiple of 100 K, which may not be on the packaged grid
  (`ispy.SPHINX_TEMPERATURES`), in which case `load_sphinx_spectrum` raises ValueError.
* `mann_mk_to_mass` appears to take M_K and return a mass, but `sphinx_from_parameters`
  passes it a mass and treats the result as M_K.
"""
import numpy as np
from scipy.optimize import fsolve

from .spectra import load_sphinx_spectrum


# Function to calculate mass from mK
def mann_mk_to_mass(mk, feh=None):
    zp = 7.5
    if feh is None:
        # Coefficients
        f=0.
        ffeh=0.
        a0 = -0.642
        a1 = -0.208
        a2 = -8.43e-4
        a3 = 7.87e-3
        a4 = 1.42e-4
        a5 = -2.13e-4
    else:
        # Coefficients
        f = -0.0035
        ffeh = feh
        a0 = -0.647
        a1 = -0.207
        a2 = -6.53e-4
        a3 = 7.13e-3
        a4 = 1.84e-4
        a5 = -1.60e-4
        
    coeff = a0 + a1 * (mk - zp) + a2 * (mk - zp)**2 + \
            a3 * (mk - zp)**3 + a4 * (mk - zp)**4 + \
            a5 * (mk - zp)**5
    return 10.0 ** (coeff * (1.0 + ffeh * f))

def mk_to_radius(mk):

    # Coefficients
    zp = 0
    a0 = 1.9515
    a1 = -0.3520
    a2 = .01680
        
    coeff = a0 + a1 * (mk - zp) + a2 * (mk - zp)**2
    return coeff #10.0 ** (coeff)

def teff_to_radius(teff, feh=None):
    
    t3 = teff/3500.
    
    if feh is None:
        # Coefficients   
        f=0.
        ffeh=0.
        a0 = 10.5440
        a1 = -33.7546
        a2 = 35.1909
        a3 =  -11.5928
    else:
        # Coefficients 
        f = 0.4565
        ffeh = feh
        a0 = 16.7700
        a1 = -54.3210
        a2 = 57.6627
        a3 = -19.6994
        
    coeff = a0 + a1 * t3 + a2 * t3**2 + \
            a3 * t3**3 
    return coeff * (1.0 + ffeh * f)


# Function to find the inverse: mK from mass
def mk_to_teff(mk, feh):
    
    # Define the equation to solve
    def equation_to_solve(teff, feh):
        rad_mk = mk_to_radius(mk)
        rad_teff = teff_to_radius(teff, feh)
        return rad_teff - rad_mk

    # Initial guess for mK
    teff_initial_guess = 3000. 

    teff_solution = fsolve(equation_to_solve, teff_initial_guess, args=feh)[0]
    return teff_solution

def sphinx_from_parameters(mass, feh=0.0, logg=4.5):
    """Load the packaged SPHINX spectrum nearest the Teff implied by stellar parameters."""
    mass = 0.24
    absks_from_mass = mann_mk_to_mass(mass, feh=feh) # the absolute K magnitude for a given solar mass
    teff_from_feh = mk_to_teff(absks_from_mass, feh) # the teff given the abs K mag and metallicity
    
    teff = teff_from_feh - teff_from_feh % -100

    return load_sphinx_spectrum(teff)


# M dwarf spectral type and effective temperature (K), hard-coded from a dwarf-star
# Mamajek spectral type / Teff table.
_SPTYPE_TEFF = (
    ('M0V', 3850), ('M0.5V', 3770), ('M1V', 3660), ('M1.5V', 3620), ('M2V', 3560),
    ('M2.5V', 3470), ('M3V', 3430), ('M3.5V', 3270), ('M4V', 3210), ('M4.5V', 3110),
    ('M5V', 3060), ('M5.5V', 2930), ('M6V', 2810), ('M6.5V', 2740), ('M7V', 2680),
    ('M7.5V', 2630), ('M8V', 2570), ('M8.5V', 2420), ('M9V', 2380), ('M9.5V', 2350),
)


def teff_to_sptype(teff):
    """
    Approximate spectral type for an effective temperature: the M dwarf type in the table
    above whose Teff is closest to `teff`.

    Temperatures more than 100 K hotter than M0V (3850 K) return '<M0V' (earlier than M0),
    and more than 100 K cooler than M9.5V (2350 K) return '>M9.5V' (later than M9.5).

    Parameters:
    teff (float or array-like): Effective temperature in K

    Returns:
    str, or a numpy array of str if `teff` is an array.
    """
    types = np.array([s for s, _ in _SPTYPE_TEFF])
    temps = np.array([t for _, t in _SPTYPE_TEFF], dtype=float)
    teff_arr = np.asarray(teff, dtype=float)
    flat = teff_arr.ravel()
    nearest = types[np.abs(flat[:, None] - temps).argmin(axis=1)].astype(object)
    nearest[flat > temps.max() + 100] = '<M0V'
    nearest[flat < temps.min() - 100] = '>M9.5V'
    nearest = nearest.astype(str).reshape(teff_arr.shape)
    return nearest.item() if nearest.ndim == 0 else nearest
