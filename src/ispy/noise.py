"""Roman photometric noise, from the tabulated signal-to-noise in `data/roman_noise_model.dat`.

The table is the Roman imaging S/N calculator output
(https://science.nasa.gov/mission/roman-space-telescope/signal-to-noise/) for a point
source in one exposure, zodiacal light at 1.2x minimum, 2-pixel aperture radius, for AB
magnitudes 17 to 25 in steps of 0.2. The calculator's effective exposure is 54.7 s; ispy
treats this as the nominal Roman exposure, `ROMAN_EXPOSURE_TIME` = 55 s. Between the tabulated magnitudes, log10(S/N) is
interpolated linearly in magnitude, which follows the table closely.

The magnitude you pass is the star's observed (apparent) magnitude, so extinction is
included by using the reddened magnitude.
"""
import os
from functools import lru_cache

import astropy.units as u
import numpy as np

_NOISE_TABLE_FILE = os.path.join(os.path.dirname(__file__), 'data', 'roman_noise_model.dat')

#: The Roman exposure time used throughout ispy: the noise table, the default exposure in
#: `impulsive_lightcurve` and `simulate_impulsive_flare`, and the metadata.
ROMAN_EXPOSURE_TIME = 55 * u.s

# 2.5 / ln(10): converts a fractional flux error into a magnitude error.
_MAG_PER_FRACTIONAL_FLUX = 2.5 / np.log(10)


@lru_cache(maxsize=None)
def _noise_table():
    """The S/N table as (AB magnitudes, {filter: S/N}), read once."""
    with open(_NOISE_TABLE_FILE) as f:
        lines = f.read().splitlines()
    start = next(i for i, line in enumerate(lines) if line.split()[:2] == ['Src', 'AB'])
    filters = lines[start].split()[2:]
    rows = []
    for line in lines[start + 1:]:
        if not line.strip() or line.startswith('---'):
            break
        rows.append([float(v) for v in line.split()])
    rows = np.array(rows)
    return rows[:, 0], {name: rows[:, i + 1] for i, name in enumerate(filters)}


def roman_noise_model(mag, output_filter='F146'):
    """
    Photometric uncertainty of one Roman exposure (55 s), from the tabulated S/N.

    Pass the star's quiescent magnitude for its typical error, or an array of magnitudes
    (e.g. a lightcurve) for an error at each point.

    Parameters:
    mag (float or array): Apparent AB magnitude(s) in `output_filter`, between 17 and 25
    output_filter (str): Roman WFI filter (default 'F146')

    Returns:
    tuple: (mag_err, flux_err), each a float or an array matching `mag`. `mag_err` is the
        one-sigma error in magnitudes, 2.5/ln(10) / (S/N). `flux_err` is the fractional
        flux error sigma_F / F = 1 / (S/N); multiply by the flux (e.g. F/F0) to get the
        error in those units.
    """
    table_mags, table_snr = _noise_table()
    if output_filter not in table_snr:
        raise ValueError(f"No Roman noise data for {output_filter!r}; the table covers "
                         f"{', '.join(sorted(table_snr))}.")

    mag = np.asarray(mag, dtype=float)
    finite = mag[np.isfinite(mag)]
    if finite.size and (finite.min() < table_mags[0] or finite.max() > table_mags[-1]):
        raise ValueError(
            f"Magnitudes from {finite.min():.2f} to {finite.max():.2f} fall outside the noise "
            f"table ({table_mags[0]:g} to {table_mags[-1]:g} AB mag in {output_filter}). Brighter "
            "stars may saturate, and fainter ones are not tabulated.")

    snr = 10 ** np.interp(mag, table_mags, np.log10(table_snr[output_filter]))
    flux_err = 1.0 / snr
    mag_err = _MAG_PER_FRACTIONAL_FLUX * flux_err
    if mag.ndim == 0:
        return float(mag_err), float(flux_err)
    return mag_err, flux_err
