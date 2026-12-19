"""Synthetic flare lightcurves: take a flare observed in one band and predict it in another.

The input is a flare lightcurve observed in the TESS band. The output is the same flare
as it would appear in one or more Roman filters.

The star is the SPHINX model packaged with ispy for `t_star` (default 3200 K; the grid is
`ispy.SPHINX_TEMPERATURES`, and any other temperature raises ValueError). A blackbody star is
used only if you pass `blackbody_star=True`; for any other spectrum, pass it as `star_spec`. The flare is a blackbody at `flare_temp`, exactly as in
`ispy.make_flare`. Band-integrated fluxes come from `synphot.Observation`,
which integrates in photon-counting units through the TESS and Roman bandpasses.

Because the flare spectrum has a fixed shape, the flare-to-star flux ratio in a band scales
linearly with the input amplitude. The whole lightcurve is therefore converted with a single
scale factor,

    dF/F_out(t) = dF/F_in(t) * (A_out / A_in)

where A_out / A_in is computed once by `amplitude_scale_factors`. This is exact, not a
small-amplitude approximation: the ratio is constant to one part in 1e5 over amplitudes from
0.01 to 5.

Magnitudes are AB throughout. Give the star's AB magnitude once, as `star_mag` in
`star_band`: the star spectrum is normalized to it, and the star's magnitude in each output
filter is then measured from that spectrum. Without `star_mag` the output is in
delta-magnitudes.

Extinction: the star spectrum and `star_mag` must be UNREDDENED, and the input amplitude is
taken as intrinsic (as for a nearby TESS star). Pass `ebv` and the star and the star+flare
composite are reddened together, so the output amplitudes and the star's magnitudes in each
output filter are what would be observed through that extinction. Reddening only the star
(a reddened `star_mag` or spectrum) would leave the flare unreddened, which is wrong. To
work with reddened spectra directly, use the building blocks (`ispy.apply_extinction`,
`ispy.place_at_distance`, `ispy.flare_amplitudes`).

Noise (`add_noise=True`) comes from `ispy.noise.roman_noise_model`, evaluated at the star's
observed (reddened) magnitude in each output filter.

The result is an astropy Table with a `time` column, one magnitude column per output
filter (named by the filter, e.g. `lc['F146']`), a `<filter>_err` column per filter when
noise is added, and every assumption recorded in `lc.meta`. With `output_path`, it is written
as ECSV, which keeps the metadata: read it back with `astropy.table.Table.read(path)`.

Example
-------
>>> import numpy as np, ispy
>>> time = np.linspace(0, 0.05, 200)                      # days
>>> flux = 1 + 0.4 * np.exp(-(time - 0.005) / 0.004)      # F/F0 in TESS
>>> flux[time < 0.005] = 1.0
>>> lc = ispy.simulate_flare_lightcurve(time, flux, flare_temp=9000,
...                                     output_filter='F146', output_path='flare_F146.ecsv')
>>> lc['time'], lc['F146']                               # doctest: +SKIP
"""
import os
import warnings

import numpy as np
import astropy.units as u
from astropy.table import Table

from .flare_spectrum import flare_amplitudes, make_flare
from .impulsive_model import _as_time_value, impulsive_lightcurve
from .noise import ROMAN_EXPOSURE_TIME, roman_noise_model
from .lightcurve_io import read_lightcurve
from .photometry import check_filter, measure_magnitude
from .spectra import (DEFAULT_TEFF, EXTINCTION_LAW, apply_extinction, as_ab_mag,
                      build_star_spectrum, normalize_spectrum)

#: Accepted meanings for the input flux column.
FLUX_TYPES = ('F/F0', 'dF/F')

# The star's overall flux scale cancels in the amplitude ratio; it is normalized to this
# fiducial magnitude only to keep the synphot integrals at a sane numerical scale.
_FIDUCIAL_MAG = 15 * u.ABmag


# --------------------------------------------------------------------------------------
# Band-to-band amplitude ratio
# --------------------------------------------------------------------------------------

def amplitude_scale_factors(star_spec, flare_temp, input_filter='TESS',
                            output_filters=('F146',), ebv=0.0):
    """
    Amplitude ratios A_out / A_in for several output filters at once.

    The ratio does not depend on the amplitude (see the module docstring), so it is
    computed once, for a flare with amplitude 1 in `input_filter`. The input amplitude is
    intrinsic (unreddened). With `ebv`, the star and the star+flare composite are both
    reddened before the output amplitudes are measured.

    Parameters:
    star_spec (synphot.SourceSpectrum): Quiescent star, unreddened
    flare_temp (float): Flare blackbody temperature in K
    input_filter (str): Band the input amplitude is defined in (default 'TESS')
    output_filters (sequence of str): Bands to convert to (default ('F146',))
    ebv (float): E(B-V) applied to star and flare in the output bands (default 0)

    Returns:
    dict: A_out / A_in, keyed by output filter.
    """
    flare = make_flare(star_spec, flare_amplitude=1.0,
                       flare_temp=flare_temp, flare_bandpass=input_filter)
    composite = star_spec + flare
    amp_in = flare_amplitudes(star_spec, composite, return_mags=False,
                              band_list=(input_filter,))[input_filter]
    amps = flare_amplitudes(apply_extinction(star_spec, ebv=ebv),
                            apply_extinction(composite, ebv=ebv),
                            return_mags=False, band_list=output_filters)
    return {name: float(amps[name] / amp_in) for name in output_filters}


# --------------------------------------------------------------------------------------
# Main entry point
# --------------------------------------------------------------------------------------

def _star_mags(star_spec, star_mag, star_band, output_filters, ebv=0.0):
    """The star's observed AB magnitude in each output filter (None for each if no
    `star_mag`).

    The unreddened spectrum is normalized to the unreddened `star_mag` in `star_band`,
    reddened by `ebv`, and every output filter is measured from it, so every filter
    describes the same star.
    """
    if star_mag is None:
        return {f: None for f in output_filters}
    star_spec = apply_extinction(normalize_spectrum(star_spec, star_mag, star_band), ebv=ebv)
    return {f: float(measure_magnitude(star_spec, f).value) for f in output_filters}


def _output_grid(shifted, cadence, output_times, time_unit):
    """The output timestamps: a regular `cadence` grid over the shifted input times, or
    `output_times` as given. Output times outside the input range are kept; the caller
    pads them with the quiescent star."""
    t_start, t_end = shifted[0], shifted[-1]
    if output_times is None:
        # The 1e-9 keeps a final point that lands on the end of the range from being lost
        # to floating-point error.
        n_points = int(np.floor((t_end - t_start) / cadence + 1e-9)) + 1
        return t_start + cadence * np.arange(n_points)

    out_times = np.asarray(output_times, dtype=float).ravel()
    if out_times.size == 0:
        raise ValueError("`output_times` is empty.")
    if not np.all(np.isfinite(out_times)):
        raise ValueError("`output_times` must be finite.")
    if not np.any((out_times >= t_start) & (out_times <= t_end)):
        # Legal (the result is a flat quiescent lightcurve), but usually a `start_time`
        # mistake. stacklevel=3 points at the caller of simulate_flare_lightcurve.
        warnings.warn(
            f"None of the {out_times.size} output time(s) fall inside the input range "
            f"[{t_start:.10g}, {t_end:.10g}] {time_unit}, so the output is the quiescent "
            "star only. Check `start_time` and `output_times`.", stacklevel=3)
    return out_times


def _to_magnitudes(rel_flux, star_mag, filter_name):
    """Convert relative flux F / F_quiescent to magnitudes (delta magnitudes if `star_mag`
    is None). Points with zero or negative flux have no magnitude and are set to NaN."""
    undefined = rel_flux <= 0
    if np.any(undefined):
        warnings.warn(
            f"{np.count_nonzero(undefined)} of {rel_flux.size} output point(s) in "
            f"{filter_name} have zero or negative flux (from the input or from the added "
            "noise), where the magnitude is undefined; these are set to NaN.", stacklevel=3)
        rel_flux = np.where(undefined, np.nan, rel_flux)
    delta_mag = -2.5 * np.log10(rel_flux)
    return delta_mag if star_mag is None else float(star_mag) + delta_mag


def simulate_flare_lightcurve(
        time, flux=None, t_star=DEFAULT_TEFF, flare_temp=9000, *,
        flux_type='F/F0',
        input_filter='TESS',
        output_filter='F146',
        start_time=0.0,
        output_times=None,
        cadence=12 * u.min,
        time_unit=u.day,
        star_mag=None,
        star_band='F146',
        ebv=0.0,
        add_noise=False,
        seed=None,
        star_spec=None,
        blackbody_star=False,
        output_path=None):
    """
    Convert a flare lightcurve observed in one band into another band.

    The input is interpolated at the output times; it is not re-integrated over the output
    exposure, so the input and output exposure times are in effect assumed equal.

    Parameters:
    time (array or str): Timestamps, or the path to a text lightcurve with time and flux
        in the first two columns (then `flux` is read from the file, and any further
        columns are ignored). For other columns, read the file with
        `ispy.read_lightcurve(path, time_column, flux_column)` and pass the arrays
    flux (array): Flux column, interpreted according to `flux_type`
    t_star (float): Stellar effective temperature in K (default 3200). Selects the packaged
        SPHINX model, so it must be one of `ispy.SPHINX_TEMPERATURES` unless
        `blackbody_star=True`. Ignored if `star_spec` is given, and then recorded as None
        in `meta`, since the spectrum's temperature is unknown
    flare_temp (float): Flare blackbody temperature in K (default 9000)
    flux_type (str): 'F/F0' for normalized flux (default) or 'dF/F' for the amplitude
        relative to quiescence
    input_filter (str): Band the input lightcurve was observed in (default 'TESS')
    output_filter (str or list of str): Band to simulate (default 'F146'). Give a list to
        simulate several at once; the table has one magnitude column per filter
    star_mag (float): The star's quiescent apparent AB magnitude in `star_band` WITHOUT
        extinction (a number, or a Quantity in u.ABmag). The star spectrum is normalized
        to it, reddened by `ebv`, and its magnitude in each output filter is measured from
        that, so `meta['star_mags']` holds the observed magnitudes. If given, apparent AB
        magnitudes are returned; otherwise delta magnitudes
    star_band (str): Filter `star_mag` is given in: 'TESS', a Roman filter, or a 2MASS
        filter ('J', 'H', 'Ks'); see `ispy.FILTERS` (default 'F146')
    ebv (float): E(B-V) of the extinction to the star (default 0, none), applied with
        `ispy.apply_extinction` to the star and the star+flare composite together. This
        changes both the output amplitudes and the star's magnitudes. Do not also pass a
        reddened `star_mag` or `star_spec`
    start_time (float): Time of the first input sample in the output. The input times are
        shifted so that the first sample lands here (default 0). This is the start of the
        input lightcurve, not the flare peak
    output_times (array): Timestamps to output, in the shifted frame. Times outside the
        input range are padded with the quiescent star (dF/F = 0): the magnitude there is
        the star's baseline (`star_mag` in that filter, or 0 for delta magnitudes), plus
        noise if `add_noise`. If the input does not start and end at quiescence, the
        padding makes a step at its ends. Default: a regular `cadence` grid
    cadence (Quantity or float): Output sampling (default 12 minutes)
    time_unit (Quantity or str): Unit of the time column (default days)
    add_noise (bool): Add Roman noise. The error comes from `roman_noise_model` at the
        star's quiescent magnitude, one value per filter for the whole lightcurve, and is
        stored in the `<filter>_err` column. The magnitudes are also scattered by a
        Gaussian draw in flux with that error (a constant flux error,
        sigma_F = F_quiescent / (S/N)). Points scattered to zero or negative flux are set to
        NaN. Needs `star_mag`, and only Roman output filters. The input lightcurve's own
        noise is still present
    seed (int or numpy.random.Generator): Random seed for `add_noise`, for reproducible draws
    star_spec (synphot.SourceSpectrum): Use this spectrum instead of building one; it
        supersedes `t_star`. This is how to use any spectrum other than the packaged SPHINX
        models: load it with your own function and pass it here. It must be unreddened
        (use `ebv` for extinction). Only its shape is used: its flux scale is ignored, and
        `star_mag` sets the magnitudes
    blackbody_star (bool): Model the star as a blackbody at `t_star`, which may then be any
        positive temperature. Without this, a `t_star` off the SPHINX grid raises
        ValueError.
    output_path (str): Also write the table here, as ECSV (overwriting any existing file)

    Returns:
    astropy.table.Table: Columns `time`, one magnitude column per output filter, and
        `<filter>_err` columns if `add_noise`. `meta` records the assumptions.
    """
    # --- inputs ------------------------------------------------------------------------
    if isinstance(time, (str, os.PathLike)):
        time, flux = read_lightcurve(time)

    if flux_type not in FLUX_TYPES:
        raise ValueError(f"`flux_type` must be one of {FLUX_TYPES}; got {flux_type!r}.")

    output_filters = ((output_filter,) if isinstance(output_filter, str)
                      else tuple(output_filter))
    if not output_filters:
        raise ValueError("`output_filter` is an empty list.")
    for f in output_filters + (input_filter, star_band):
        check_filter(f)
    if star_mag is not None:
        star_mag = as_ab_mag(star_mag, 'star_mag')
    ebv = float(ebv)
    if not np.isfinite(ebv) or ebv < 0:
        raise ValueError(f"`ebv` must be zero or positive; got {ebv}.")

    time = np.asarray(time, dtype=float)
    flux = np.asarray(flux, dtype=float)
    if time.shape != flux.shape:
        raise ValueError(f"`time` and `flux` must be the same length; got {time.shape} "
                         f"and {flux.shape}.")
    # Worth checking because np.interp returns nonsense rather than complaining: this is
    # the difference between an error and a plausible-looking wrong answer.
    if not np.all(np.isfinite(time)) or np.any(np.diff(time) <= 0):
        raise ValueError("`time` must be finite and strictly increasing.")

    # --- temperatures ------------------------------------------------------------------
    flare_temp = float(flare_temp)
    # A supplied spectrum supersedes t_star, which is then ignored and recorded as None.
    if star_spec is not None:
        t_star = None
    elif t_star is None:
        raise ValueError("`t_star` is required unless `star_spec` is given.")
    else:
        t_star = float(t_star)
    if flare_temp <= 0 or (t_star is not None and t_star <= 0):
        raise ValueError(f"Temperatures must be positive; got t_star={t_star}, "
                         f"flare_temp={flare_temp}.")
    # --- units -------------------------------------------------------------------------
    time_unit = u.Unit(time_unit)
    cadence_value = _as_time_value(cadence, time_unit)
    if cadence_value <= 0:
        raise ValueError(f"`cadence` must be positive; got {cadence!r}.")
    start_time = float(start_time)

    # --- amplitude relative to quiescence ----------------------------------------------
    dff_in = flux - 1.0 if flux_type == 'F/F0' else flux

    good = np.isfinite(dff_in)
    if not np.all(good):
        warnings.warn(f"Dropping {np.count_nonzero(~good)} input sample(s) with "
                      "non-finite flux before interpolating.", stacklevel=2)
        if np.count_nonzero(good) < 2:
            raise ValueError("Fewer than two finite flux samples remain.")
        time, dff_in = time[good], dff_in[good]

    # --- place the flare ---------------------------------------------------------------
    shifted = time - time[0] + start_time
    out_times = _output_grid(shifted, cadence_value, output_times, time_unit)

    # --- interpolate, then rescale to the output band ----------------------------------
    # Outside the input range the star is quiescent: dF/F = 0.
    dff_interp = np.interp(out_times, shifted, dff_in, left=0.0, right=0.0)

    model = 'supplied'
    if star_spec is None:
        star_spec = build_star_spectrum(t_star, blackbody=blackbody_star)
        model = 'blackbody' if blackbody_star else 'sphinx'
        star_spec = normalize_spectrum(star_spec, _FIDUCIAL_MAG,
                                       bandpass=input_filter)

    # One synphot pass covers every requested filter.
    scales = amplitude_scale_factors(star_spec, flare_temp, input_filter=input_filter,
                                     output_filters=output_filters, ebv=ebv)
    star_mags = _star_mags(star_spec, star_mag, star_band, output_filters, ebv=ebv)
    # Relative flux F / F_quiescent in each output band. Noise is added to this, in flux,
    # and it is converted to magnitudes once, at the end.
    rel_flux = {f: 1.0 + dff_interp * scales[f] for f in output_filters}

    # --- uncertainties -----------------------------------------------------------------
    mag_errs, noise_model = {}, 'none'
    if add_noise:
        if star_mag is None:
            raise ValueError(
                "`add_noise` needs `star_mag`: the Roman noise model derives the "
                "signal-to-noise ratio from the star's magnitude in each band.")
        rng = np.random.default_rng(seed)
        for f in output_filters:
            # One error per filter, from the quiescent magnitude, used for every point.
            mag_err, flux_err = roman_noise_model(star_mags[f], output_filter=f)
            mag_errs[f] = np.full(len(out_times), mag_err)
            # Noise in flux: F_noisy / F_q = F / F_q + flux_err * N(0, 1).
            rel_flux[f] = rel_flux[f] + flux_err * rng.standard_normal(len(out_times))
        noise_model = ('roman_noise_model at the quiescent magnitude (tabulated Roman S/N '
                       f'for one {ROMAN_EXPOSURE_TIME:g} exposure); Gaussian noise drawn in flux '
                       f'(seed={seed})')

    mags = {f: _to_magnitudes(rel_flux[f], star_mags[f], f) for f in output_filters}

    # --- the table ---------------------------------------------------------------------
    lc = Table()
    lc['time'] = out_times
    lc['time'].unit = time_unit
    for f in output_filters:
        lc[f] = mags[f]
    for f in mag_errs:
        lc[f + '_err'] = mag_errs[f]
    lc.meta.update(
        t_star=t_star, flare_temp=flare_temp, star_model=model,
        input_filter=input_filter, output_filters=list(output_filters),
        amplitude_scales=scales, star_mag=star_mag, star_band=star_band,
        star_mags=star_mags, flux_type=flux_type,
        magnitudes=('delta magnitude (negative = brighter)' if star_mag is None
                    else 'apparent AB magnitude'),
        start_time=start_time, cadence=cadence_value, time_unit=str(time_unit),
        sampling=('input interpolated at the output times, padded with the quiescent star '
                  'outside the input range; exposure times not modelled'),
        noise_model=noise_model, ebv=ebv,
        extinction=EXTINCTION_LAW if ebv else 'not applied',
    )

    if output_path is not None:
        lc.write(output_path, format='ascii.ecsv', overwrite=True)
    return lc


def simulate_impulsive_flare(times, amplitude, t_rise, tau, t_star=DEFAULT_TEFF,
                             flare_temp=9000,
                             *, tpeak=None,
                             exposure_time=ROMAN_EXPOSURE_TIME, **kwargs):
    """
    Simulate a Roman lightcurve for a modelled impulsive flare, with no input file.

    The flare is the linear-rise, exponential-decay model in `ispy.impulsive_model`,
    evaluated directly at `times`. Because the model is continuous, there is no input grid
    and no interpolation: every output point is computed from the model itself.

    By default the model is averaged over a Roman exposure (`ROMAN_EXPOSURE_TIME`, 55 s)
    centred on each timestamp, so to represent Roman's 55 s exposures at a 12-minute cadence
    just give 12-minute `times`. Pass `exposure_time=None` to sample instantaneously.

    Parameters:
    times (array): Output timestamps, in days by default. Used as given; not shifted
    amplitude (float): Peak dF/F in the input band, reached exactly at `tpeak`
    t_rise (float or Quantity): Duration of the rise
    tau (float or Quantity): E-folding time of the decay
    t_star (float): Stellar effective temperature in K (default 3200; one of
        `ispy.SPHINX_TEMPERATURES` unless `blackbody_star`; ignored if `star_spec` is given)
    flare_temp (float): Flare blackbody temperature in K (default 9000)
    tpeak (float or Quantity): Time of the peak (default `times[0] + t_rise`)
    exposure_time (float or Quantity): Average the model over an exposure of this length
        centred on each timestamp (default the Roman 55 s). None samples instantaneously
    **kwargs: Passed to `simulate_flare_lightcurve` (output_filter, star_mag, star_band,
        output_path, time_unit, ...)

    Returns:
    astropy.table.Table, as from `simulate_flare_lightcurve`, with the parameters the
        model used (the `meta` of `impulsive_lightcurve`) in `meta['model']`.
    """
    # `flux_type`, `output_times` and `start_time` are set below, so Python already rejects
    # them as duplicate keywords. `cadence` would just be ignored, so say so.
    if 'cadence' in kwargs:
        raise TypeError("`cadence` does not apply to a modelled flare: the model is "
                        "evaluated directly at `times`, and `tpeak` places the flare.")
    output_path = kwargs.pop('output_path', None)

    model = impulsive_lightcurve(times, amplitude, t_rise, tau, tpeak=tpeak,
                                 exposure_time=exposure_time,
                                 time_unit=kwargs.get('time_unit', u.day))
    times = np.asarray(model['time'])

    lc = simulate_flare_lightcurve(
        times, np.asarray(model['flux']), t_star=t_star, flare_temp=flare_temp,
        flux_type='F/F0', output_times=times, start_time=times[0], **kwargs)
    lc.meta['model'] = dict(model.meta)        # the parameters the model actually used
    lc.meta['sampling'] = ('model sampled instantaneously at each timestamp'
                           if exposure_time is None else
                           'model integrated exactly over the exposure centred on each '
                           'timestamp')
    if output_path is not None:
        lc.write(output_path, format='ascii.ecsv', overwrite=True)
    return lc
