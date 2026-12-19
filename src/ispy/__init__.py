"""ispy: synthetic photometry and flare simulations in TESS and Roman bandpasses.

Note: stsynphot needs the PYSYN_CDBS reference data to be available for the
Roman and 2MASS bandpasses.
"""
from .spectra import (
    load_sphinx_spectrum,
    build_star_spectrum,
    SPHINX_TEMPERATURES,
    SPHINX_PARAMS,
    DEFAULT_TEFF,
    normalize_spectrum,
    as_ab_mag,
    apply_extinction,
    place_at_distance,
)
from .photometry import (get_bandpass, synthesize_photometry, measure_magnitude,
                         ROMAN_FILTERS, FILTERS)
from .flare_spectrum import (make_flare, add_flare, flare_amplitudes, flare_ratios,
                             plot_flare_spectrum)
from .impulsive_model import (flare_flux, flare_fluence, flare_fwhm,
                              flare_equivalent_duration, impulsive_lightcurve)
from .simulate import (
    simulate_flare_lightcurve,
    simulate_impulsive_flare,
    amplitude_scale_factors,
)
from .noise import roman_noise_model, ROMAN_EXPOSURE_TIME
from .lightcurve_io import read_lightcurve

__all__ = [
    "load_sphinx_spectrum",
    "normalize_spectrum",
    "as_ab_mag",
    "apply_extinction",
    "place_at_distance",
    "get_bandpass",
    "ROMAN_FILTERS",
    "FILTERS",
    "synthesize_photometry",
    "measure_magnitude",
    "make_flare",
    "add_flare",
    "flare_amplitudes",
    "flare_ratios",
    "plot_flare_spectrum",
    "simulate_flare_lightcurve",
    "simulate_impulsive_flare",
    "flare_flux",
    "flare_fluence",
    "flare_fwhm",
    "flare_equivalent_duration",
    "impulsive_lightcurve",
    "amplitude_scale_factors",
    "build_star_spectrum",
    "SPHINX_TEMPERATURES",
    "SPHINX_PARAMS",
    "DEFAULT_TEFF",
    "read_lightcurve",
    "roman_noise_model",
    "ROMAN_EXPOSURE_TIME",
]
