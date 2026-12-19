"""Bandpasses and synthetic photometry in TESS, Roman and 2MASS filters.

Every function in ispy that needs a bandpass gets it from `get_bandpass`, so filter names
are handled in one place: 'TESS', 'F146', 'J', 'H', 'Ks', ...
"""
import os
from functools import lru_cache

import astropy.units as u
import stsynphot as stsyn
import synphot as syn
from synphot import SpectralElement

_TESS_FILTER_FILE = os.path.join(os.path.dirname(__file__), 'data', 'TESS_TESS.Red.dat')

#: Roman WFI filters. Note there is no F148.
ROMAN_FILTERS = ('F062', 'F087', 'F106', 'F129', 'F146', 'F158', 'F184', 'F213')

#: 2MASS filters.
TWOMASS_FILTERS = ('J', 'H', 'Ks')

#: Every short filter name ispy knows.
FILTERS = ('TESS',) + ROMAN_FILTERS + TWOMASS_FILTERS

# stsynphot band strings for the short names
_STSYN_BANDS = {**{f: f'roman, wfi,{f}' for f in ROMAN_FILTERS},
                'J': '2mass, j', 'H': '2mass, h', 'Ks': '2mass, ks'}


def check_filter(name):
    """Raise ValueError unless `name` is one of the short filter names in `FILTERS`."""
    if name not in FILTERS:
        raise ValueError(f"Unknown filter {name!r}. Choose one of {', '.join(FILTERS)}.")
    return name


@lru_cache(maxsize=None)
def get_bandpass(name):
    """
    The bandpass for a filter name (read once and cached; do not modify the returned object).

    Parameters:
    name (str): 'TESS', a Roman WFI filter ('F146'), a 2MASS filter ('J', 'H', 'Ks'), or a
        full stsynphot band string such as 'roman, wfi, f146'.

    Returns:
    synphot.SpectralElement: The bandpass.
    """
    if name == 'TESS':
        return SpectralElement.from_file(_TESS_FILTER_FILE)
    band_string = name if ',' in name else _STSYN_BANDS[check_filter(name)]
    try:
        return stsyn.band(band_string)
    except Exception as exc:
        raise RuntimeError(
            f"Could not build the {name!r} bandpass ({exc}). Roman and 2MASS bandpasses "
            "need the stsynphot reference data; set the PYSYN_CDBS environment variable."
        ) from exc


def measure_magnitude(sed, bandpass='TESS', unit=u.ABmag):
    """Effective stimulus of `sed` in `bandpass` (any name `get_bandpass` accepts)."""
    return syn.Observation(sed, get_bandpass(bandpass)).effstim(unit)


def synthesize_photometry(sed, unit=u.ABmag):
    """
    Synthetic photometry in every Roman, 2MASS and TESS filter.

    Parameters:
    sed (synphot.SourceSpectrum): The spectrum
    unit: Unit for the effective stimulus (default AB magnitudes)

    Returns:
    dict: Magnitudes keyed 'F062' ... 'F213', 'J', 'H', 'Ks' and 'TESS'.
    """
    return {name: measure_magnitude(sed, name, unit) for name in FILTERS}
