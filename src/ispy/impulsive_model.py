"""A simple, transparent impulsive flare: a linear rise and an exponential decay.

The flare amplitude relative to quiescence is

    dF/F(t) =  0                                   t < tpeak - t_rise
               amplitude * (t - t0) / t_rise       t0 <= t <= tpeak,  t0 = tpeak - t_rise
               amplitude * exp(-(t - tpeak) / tau) t > tpeak

Three parameters, each meaning exactly what it says:

* `amplitude` is the peak of `dF/F`, reached exactly at `tpeak`.
* `t_rise` is the duration of the rise, from zero to the peak.
* `tau` is the e-folding time of the decay.

Everything else follows in closed form, with no fitted coefficients anywhere:

* Full width at half maximum: `t_rise / 2 + tau * ln 2`  (`flare_fwhm`)
* Equivalent duration (the area): `amplitude * (t_rise / 2 + tau)`
  (`flare_equivalent_duration`)
* Fraction of the energy after the peak: `tau / (t_rise / 2 + tau)`

This is deliberately less accurate than a fitted template such as Tovar Mendoza et al.
(2022). Real flares have a rounded peak, a rise that is not linear, and a decay that needs
at least two exponentials. What this model offers instead is that every number it produces
can be checked by hand.

Finite exposures
----------------
Roman samples at a long cadence but integrates for a short exposure. Pass `exposure_time` 
and each point is the average of the model over that exposure. The average is computed from 
the exact analytic integral in `flare_fluence`, so there is no sub-sampling and no quadrature
error. The default is the Roman exposure, 55 s. Pass exposure_time=None to sample
instantaneously.
"""

import astropy.units as u
import numpy as np
from astropy.table import Table

from .noise import ROMAN_EXPOSURE_TIME


# --------------------------------------------------------------------------------------
# The model and its exact integral
# --------------------------------------------------------------------------------------

def flare_flux(times, tpeak, amplitude, t_rise, tau):
    """
    The flare amplitude dF/F at each time: a linear rise to `amplitude`, then a decay.

    Parameters:
    times (array): Times to evaluate at, in the same units as `t_rise` and `tau`
    tpeak (float): Time of the peak
    amplitude (float): Peak dF/F, reached exactly at `tpeak`
    t_rise (float): Duration of the rise
    tau (float): E-folding time of the decay

    Returns:
    array: dF/F, zero before the flare starts.
    """
    t = np.asarray(times, dtype=float)
    t0 = tpeak - t_rise
    # np.maximum keeps the decay branch from overflowing where it is discarded anyway.
    decay = amplitude * np.exp(-np.maximum(t - tpeak, 0.0) / tau)
    rise = amplitude * (t - t0) / t_rise
    return np.where(t <= t0, 0.0, np.where(t <= tpeak, rise, decay))


def flare_fluence(times, tpeak, amplitude, t_rise, tau):
    """
    The exact integral of `flare_flux` from before the flare up to each time.

    Differencing this at two times gives the flux integrated over that interval, which is
    how finite exposures are handled. Analytic, so it is exact for any exposure length.

    Returns:
    array: Integrated dF/F, rising from 0 to `amplitude * (t_rise/2 + tau)`.
    """
    t = np.asarray(times, dtype=float)
    t0 = tpeak - t_rise
    rise_area = amplitude * t_rise / 2.0

    during_rise = amplitude * (t - t0) ** 2 / (2.0 * t_rise)
    after_peak = rise_area + amplitude * tau * (
        1.0 - np.exp(-np.maximum(t - tpeak, 0.0) / tau))
    return np.where(t <= t0, 0.0, np.where(t <= tpeak, during_rise, after_peak))


def flare_fwhm(t_rise, tau):
    """Full width at half maximum: `t_rise / 2 + tau * ln 2`. Exact."""
    return t_rise / 2.0 + tau * np.log(2.0)


def flare_equivalent_duration(amplitude, t_rise, tau):
    """Area under the flare: `amplitude * (t_rise / 2 + tau)`. Exact."""
    return amplitude * (t_rise / 2.0 + tau)


# --------------------------------------------------------------------------------------
# A ready-made lightcurve
# --------------------------------------------------------------------------------------

def _as_time_value(value, time_unit):
    """Convert a Quantity or a bare number to a float in `time_unit`."""
    if isinstance(value, u.Quantity):
        return float(value.to_value(time_unit))
    return float(value)


def impulsive_lightcurve(times, amplitude, t_rise, tau, tpeak=None,
                         exposure_time=ROMAN_EXPOSURE_TIME, time_unit=u.day):
    """
    Build an impulsive flare lightcurve in normalized flux, at times you supply.

    The flux is `F/F0`, ready to pass to `ispy.simulate_flare_lightcurve` with the
    default `flux_type='F/F0'`. There is no internal time grid: you choose the timestamps.

    Parameters:
    times (array): Timestamps to evaluate at (days by default)
    amplitude (float): Peak dF/F, reached exactly at `tpeak`
    t_rise (float or Quantity): Duration of the rise
    tau (float or Quantity): E-folding time of the decay
    tpeak (float or Quantity): Time of the peak. Default `times[0] + t_rise`, which starts
        the rise at the first timestamp
    exposure_time (float or Quantity): Each point is the average of the model over an
        exposure of this length centred on the timestamp, computed from the exact
        integral (default the Roman 55 s). If None, the model is sampled instantaneously
    time_unit (Quantity or str): Unit for any of the above given as a bare number, and the
        unit Quantities are converted to (default days)

    Returns:
    astropy.table.Table: Columns `time` (as given, in `time_unit`) and `flux` (F/F0).
        `meta` holds the parameters the model used, as numbers in `time_unit` (including
        the default `tpeak` if none was given), and the FWHM and equivalent duration:
        type, amplitude, t_rise, tau, tpeak, exposure_time (None if instantaneous), fwhm,
        equivalent_duration, time_unit.
    """
    time_unit = u.Unit(time_unit)

    times = np.asarray(times, dtype=float).ravel()
    if times.size == 0:
        raise ValueError("`times` is empty; supply the timestamps to evaluate at.")
    if not np.all(np.isfinite(times)):
        raise ValueError("`times` contains NaN or infinite values.")

    t_rise = _as_time_value(t_rise, time_unit)
    tau = _as_time_value(tau, time_unit)
    if not np.isfinite(t_rise) or t_rise <= 0:
        raise ValueError(f"`t_rise` must be positive; got {t_rise!r}.")
    if not np.isfinite(tau) or tau <= 0:
        raise ValueError(f"`tau` must be positive; got {tau!r}.")

    amplitude = float(amplitude)
    if not np.isfinite(amplitude):
        raise ValueError(f"`amplitude` must be finite; got {amplitude!r}.")

    tpeak = times[0] + t_rise if tpeak is None else _as_time_value(tpeak, time_unit)

    if exposure_time is None:
        exposure = None
        delta_flux = flare_flux(times, tpeak, amplitude, t_rise, tau)
    else:
        exposure = _as_time_value(exposure_time, time_unit)
        if not np.isfinite(exposure) or exposure <= 0:
            raise ValueError(f"`exposure_time` must be positive; got {exposure_time!r}.")
        half = exposure / 2.0
        delta_flux = (flare_fluence(times + half, tpeak, amplitude, t_rise, tau)
                      - flare_fluence(times - half, tpeak, amplitude, t_rise, tau)
                      ) / exposure

    lc = Table({'time': times, 'flux': 1.0 + delta_flux})
    lc['time'].unit = time_unit
    lc.meta.update(
        type='impulsive: linear rise, exponential decay',
        amplitude=amplitude, t_rise=t_rise, tau=tau, tpeak=float(tpeak),
        exposure_time=exposure,
        fwhm=float(flare_fwhm(t_rise, tau)),                              # t_rise/2 + tau*ln2
        equivalent_duration=float(flare_equivalent_duration(amplitude, t_rise, tau)),
        time_unit=str(time_unit),
    )
    return lc
