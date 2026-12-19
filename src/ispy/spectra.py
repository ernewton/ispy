"""Loading, normalizing and reddening stellar spectra."""
import glob
import math
import os
import re

import astropy.units as u
import synphot as syn
from astropy.table import Table

from .photometry import get_bandpass

_DATA_DIR = os.path.join(os.path.dirname(__file__), 'data')
_SPHINX_DIR = os.path.join(_DATA_DIR, 'sphinx')

#: SPHINX parameters shared by every model packaged with ispy; only Teff varies.
SPHINX_PARAMS = dict(logg=5.0, logZ=0.0, CtoO=0.3)

#: Stellar effective temperature (K) used when none is given.
DEFAULT_TEFF = 3200.0


def _find_sphinx_models(directory=_SPHINX_DIR):
    """Map each packaged model's Teff (float, K) to its file, sorted by temperature."""
    models = {}
    for path in glob.glob(os.path.join(directory, 'Teff_*.txt')):
        match = re.match(r'Teff_(\d+(?:\.\d*)?)_', os.path.basename(path))
        if match:
            models[float(match.group(1))] = path
    return dict(sorted(models.items()))


_SPHINX_MODELS = _find_sphinx_models()

#: Effective temperatures (K) of the SPHINX models packaged with ispy.
SPHINX_TEMPERATURES = tuple(_SPHINX_MODELS)


def _format_temperatures(temps):
    return ', '.join(f'{t:g}' for t in temps)


def load_sphinx_spectrum(Teff):
    """
    Load the SPHINX model packaged with ispy for an effective temperature.

    The models are in `ispy/data/sphinx` and share logg, logZ and C/O (`SPHINX_PARAMS`); the
    available temperatures are `SPHINX_TEMPERATURES`. A temperature not on that grid raises
    ValueError rather than falling back to a neighbouring model. To use any other spectrum,
    load it yourself as a `synphot.SourceSpectrum` and pass it as `star_spec`.

    Parameters:
    Teff (float): Effective temperature in K; must be one of `SPHINX_TEMPERATURES`

    Returns:
    synphot.SourceSpectrum: The stellar spectrum, in surface-flux units.
    """
    try:
        teff = float(Teff)
    except (TypeError, ValueError):
        raise TypeError(f"`Teff` must be a temperature in K; got {Teff!r}.") from None
    filename = _SPHINX_MODELS.get(teff)
    if filename is None:
        raise ValueError(
            f"No packaged SPHINX model for Teff = {Teff} K. Allowed temperatures (K): "
            f"{_format_temperatures(SPHINX_TEMPERATURES)}. For any other spectrum, load it "
            "yourself and pass it as `star_spec`.")

    spectrum_table = Table.read(filename, format='ascii', comment='#', names=('Wavelength', 'Flux'))
    star_spec = syn.SourceSpectrum(syn.models.Empirical1D, points=spectrum_table['Wavelength']*u.um,
                                   lookup_table=spectrum_table['Flux']*(u.W / (u.m**2 * u.m)))

    return star_spec


def build_star_spectrum(t_star=DEFAULT_TEFF, *, blackbody=False):
    """
    Build a stellar spectrum for an effective temperature.

    By default this is the packaged SPHINX model at `t_star` (see `load_sphinx_spectrum`);
    a temperature not in `SPHINX_TEMPERATURES` raises ValueError. A blackbody at `t_star` is
    used only when `blackbody=True` is passed explicitly.

    Parameters:
    t_star (float): Stellar effective temperature in K (default `DEFAULT_TEFF`, 3200 K)
    blackbody (bool): Model the star as a blackbody instead of a SPHINX spectrum. This is a
        poor match to an M dwarf, so it must be requested. Any positive `t_star` is allowed.

    Returns:
    synphot.SourceSpectrum: The stellar spectrum, in surface-flux units.
    """
    if t_star is None:
        raise ValueError("`t_star` is required: give the stellar effective temperature in K "
                         f"(allowed for SPHINX: {_format_temperatures(SPHINX_TEMPERATURES)}).")
    t_star = float(t_star)
    if not math.isfinite(t_star) or t_star <= 0:
        raise ValueError(f"`t_star` must be positive; got {t_star}.")
    if blackbody:
        return syn.SourceSpectrum(syn.models.BlackBodyNorm1D, temperature=t_star)
    return load_sphinx_spectrum(t_star)


def as_ab_mag(value, name='ab_mag'):
    """
    An AB magnitude as a plain float.

    ispy works only in AB magnitudes. A plain number is taken to be AB; a Quantity must be
    in `u.ABmag`. Other magnitude systems (Vega, ST, or a bare `u.mag`) are refused rather
    than silently treated as AB.
    """
    if isinstance(value, u.Quantity):
        if value.unit != u.ABmag:
            raise TypeError(f"`{name}` must be an AB magnitude: a number, or a Quantity in "
                            f"u.ABmag such as 22*u.ABmag; got {value!r}.")
        value = value.value
    try:
        value = float(value)
    except (TypeError, ValueError):
        raise TypeError(f"`{name}` must be an AB magnitude (a number); got {value!r}.") from None
    if not math.isfinite(value):
        raise ValueError(f"`{name}` must be finite; got {value}.")
    return value


def normalize_spectrum(star_spec, ab_mag=22.5, bandpass='F146'):
    """
    Renormalize the spectrum to have apparent AB magnitude `ab_mag` in `bandpass`.

    `ab_mag` is a number (taken as AB) or a Quantity in `u.ABmag`; see `as_ab_mag`.
    `bandpass` is any name `ispy.get_bandpass` accepts, such as 'TESS' or 'F146'.
    """
    ab_mag = as_ab_mag(ab_mag, 'ab_mag')
    return star_spec.normalize(ab_mag * u.ABmag, band=get_bandpass(bandpass))


def _as_quantity(value, name, unit):
    if not isinstance(value, u.Quantity):
        raise TypeError(f"`{name}` must be an astropy Quantity with units, e.g. 1*u.{unit}.")
    return value


#: synphot extinction model used by `apply_extinction`: the Milky Way curve with R_V = 2.1.
EXTINCTION_LAW = 'mwrv21'


def apply_extinction(norm_spec, ebv=None, distance=0*u.kpc):
    """
    Redden the spectrum with the `EXTINCTION_LAW` curve (Milky Way, R_V = 2.1).
    https://synphot.readthedocs.io/en/latest/synphot/spectrum.html#synphot-reddening

    Give either `ebv`, or a `distance` from which E(B-V) is taken to be 0.3 per kpc. With
    neither, there is no extinction (distance 0). With zero extinction the spectrum is
    returned unchanged (the same object).
    """
    if ebv is None:
        distance = _as_quantity(distance, 'distance', 'kpc')
        ebv = 0.3 * distance.to(u.kpc).value
    if ebv == 0:
        return norm_spec    # skips a compound model that would slow every later integral
    extincted = syn.ReddeningLaw.from_extinction_model(EXTINCTION_LAW).extinction_curve(ebv)
    return norm_spec * extincted


def place_at_distance(spec, distance, radius, redden=False):
    """
    Scale a model surface flux to the observed flux at `distance` for a star of `radius`,
    i.e. multiply by (radius/distance)**2, and optionally redden it for that distance.

    Parameters:
    spec (synphot.SourceSpectrum): Spectrum in surface-flux units (e.g. a SPHINX model),
        a composite star+flare spectrum, or any spectrum scaled the same way
    distance (astropy Quantity): Distance to the star
    radius (astropy Quantity): Stellar radius
    redden (bool): Also apply `apply_extinction` for `distance`
    """
    distance = _as_quantity(distance, 'distance', 'pc')
    radius = _as_quantity(radius, 'radius', 'Rsun')
    placed = spec * ((radius/distance).decompose().value)**2
    if redden:
        placed = apply_extinction(placed, distance=distance)
    return placed
