"""Tests for ispy.impulsive_model and the impulsive option in ispy.simulate.

Every property of this model has a closed form, so most of these tests compare the code
against an expression written out by hand rather than against a stored number.
"""
import os
import sys

import numpy as np
import pytest
import astropy.units as u
from astropy.table import Table

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from ispy import impulsive_model as im  # noqa: E402
from ispy import simulate as sim  # noqa: E402

MINUTE = 1.0 / 1440.0
SECOND = 1.0 / 86400.0

# A flare with a 3-minute rise and a 10-minute decay, peaking at t = 0.1 d
PEAK, RISE, TAU, AMP = 0.1, 3 * MINUTE, 10 * MINUTE, 0.4


@pytest.fixture
def fixed_scale(monkeypatch):
    """Replace the photometric scale factor with a constant 0.25 in every filter."""
    def fake(star_spec, flare_temp, input_filter=None, output_filters=('F146',), **kw):
        return {f: 0.25 for f in output_filters}
    monkeypatch.setattr(sim, 'amplitude_scale_factors', fake)
    return 0.25


# --------------------------------------------------------------------------------------
# The model itself
# --------------------------------------------------------------------------------------

def test_flux_is_zero_before_the_flare():
    t = np.array([PEAK - 2 * RISE, PEAK - RISE - 1e-9, PEAK - RISE])
    assert np.all(im.flare_flux(t, PEAK, AMP, RISE, TAU) == 0.0)


def test_peak_is_exactly_the_amplitude_at_exactly_tpeak():
    """No fitted normalization: the peak is the amplitude, at the peak time."""
    assert im.flare_flux(PEAK, PEAK, AMP, RISE, TAU) == pytest.approx(AMP, rel=1e-12)
    # The peak is a cusp, so put a sample exactly on it rather than hoping a grid lands there
    t = np.sort(np.append(np.linspace(PEAK - 2 * RISE, PEAK + 20 * TAU, 20001), PEAK))
    flux = im.flare_flux(t, PEAK, AMP, RISE, TAU)
    assert flux.max() == pytest.approx(AMP, rel=1e-12)
    assert t[np.argmax(flux)] == PEAK
    assert np.all(flux <= AMP + 1e-12)


def test_rise_is_linear():
    """Halfway up the rise the flux is exactly half the amplitude."""
    assert im.flare_flux(PEAK - RISE / 2, PEAK, AMP, RISE, TAU) == pytest.approx(AMP / 2)
    assert im.flare_flux(PEAK - RISE / 4, PEAK, AMP, RISE, TAU) == pytest.approx(
        0.75 * AMP)


def test_decay_is_exponential():
    """One e-folding after the peak the flux is amplitude / e."""
    assert im.flare_flux(PEAK + TAU, PEAK, AMP, RISE, TAU) == pytest.approx(AMP / np.e)
    assert im.flare_flux(PEAK + 3 * TAU, PEAK, AMP, RISE, TAU) == pytest.approx(
        AMP * np.exp(-3))


def test_fwhm_matches_the_closed_form():
    """t_rise/2 + tau*ln2, checked against the curve."""
    t = np.linspace(PEAK - 2 * RISE, PEAK + 30 * TAU, 2000001)
    flux = im.flare_flux(t, PEAK, AMP, RISE, TAU)
    above = t[flux >= AMP / 2]
    assert (above.max() - above.min()) == pytest.approx(im.flare_fwhm(RISE, TAU),
                                                        rel=1e-4)
    assert im.flare_fwhm(RISE, TAU) == pytest.approx(RISE / 2 + TAU * np.log(2))


def test_equivalent_duration_matches_the_integral():
    """amplitude * (t_rise/2 + tau), checked by integrating the curve."""
    t = np.linspace(PEAK - 2 * RISE, PEAK + 60 * TAU, 2000001)
    area = np.trapezoid(im.flare_flux(t, PEAK, AMP, RISE, TAU), t)
    assert area == pytest.approx(im.flare_equivalent_duration(AMP, RISE, TAU), rel=1e-5)
    assert im.flare_equivalent_duration(AMP, RISE, TAU) == pytest.approx(
        AMP * (RISE / 2 + TAU))


def test_fluence_is_the_antiderivative_of_the_flux():
    """Differentiating the fluence must return the flux."""
    t = np.linspace(PEAK - 2 * RISE, PEAK + 10 * TAU, 100001)
    fluence = im.flare_fluence(t, PEAK, AMP, RISE, TAU)
    derivative = np.gradient(fluence, t)
    flux = im.flare_flux(t, PEAK, AMP, RISE, TAU)
    # Skip the two kinks, where the derivative is undefined
    smooth = (np.abs(t - PEAK) > 1e-4) & (np.abs(t - (PEAK - RISE)) > 1e-4)
    assert np.allclose(derivative[smooth], flux[smooth], atol=1e-4 * AMP)


def test_total_fluence_is_the_equivalent_duration():
    total = im.flare_fluence(PEAK + 500 * TAU, PEAK, AMP, RISE, TAU)
    assert total == pytest.approx(im.flare_equivalent_duration(AMP, RISE, TAU), rel=1e-9)


def test_no_overflow_far_before_the_flare():
    """The decay branch must not blow up where it is discarded."""
    with np.errstate(over='raise'):
        assert im.flare_flux(np.array([-1e4]), PEAK, AMP, RISE, TAU)[0] == 0.0
        assert im.flare_fluence(np.array([-1e4]), PEAK, AMP, RISE, TAU)[0] == 0.0


# --------------------------------------------------------------------------------------
# Finite exposures
# --------------------------------------------------------------------------------------

def test_exposure_average_of_a_linear_section_is_the_midpoint():
    """Averaging a straight line over a symmetric window gives the central value exactly."""
    t = np.array([PEAK - RISE / 2])          # middle of the linear rise
    exposure = RISE / 4                      # window stays inside the rise
    flux = im.impulsive_lightcurve(t, AMP, RISE, TAU, tpeak=PEAK,
                                      exposure_time=exposure)['flux']
    assert (flux[0] - 1) == pytest.approx(AMP / 2, rel=1e-12)


def test_exposure_average_on_the_decay_matches_the_closed_form():
    """The average of an exponential over a window is instantaneous * sinh(x)/x."""
    t = np.array([PEAK + 5 * TAU])
    exposure = TAU / 3
    flux = im.impulsive_lightcurve(t, AMP, RISE, TAU, tpeak=PEAK,
                                      exposure_time=exposure)['flux']
    x = exposure / (2 * TAU)
    expected = AMP * np.exp(-5) * np.sinh(x) / x
    assert (flux[0] - 1) == pytest.approx(expected, rel=1e-12)


def test_a_short_exposure_approaches_instantaneous_sampling():
    t = np.linspace(PEAK - RISE, PEAK + 5 * TAU, 50)
    instant = im.impulsive_lightcurve(t, AMP, RISE, TAU, tpeak=PEAK,
                                         exposure_time=None)['flux']
    brief = im.impulsive_lightcurve(t, AMP, RISE, TAU, tpeak=PEAK,
                                       exposure_time=1e-6 * TAU)['flux']
    assert np.allclose(instant, brief, atol=1e-9)


def test_a_long_exposure_lowers_the_peak():
    """Integrating across the peak dilutes it, which is the point of the option."""
    t = np.array([PEAK])
    instant = im.impulsive_lightcurve(t, AMP, RISE, TAU, tpeak=PEAK,
                                         exposure_time=None)['flux']
    smeared = im.impulsive_lightcurve(t, AMP, RISE, TAU, tpeak=PEAK,
                                         exposure_time=4 * TAU)['flux']
    assert smeared[0] < instant[0]
    assert instant[0] == pytest.approx(1 + AMP)


def test_exposure_conserves_fluence():
    """Exposure averaging redistributes flux, it does not create or destroy it."""
    exposure = 55 * SECOND
    t = np.arange(PEAK - 5 * RISE, PEAK + 40 * TAU, exposure)   # contiguous exposures
    flux = im.impulsive_lightcurve(t, AMP, RISE, TAU, tpeak=PEAK,
                                      exposure_time=exposure)['flux']
    area = np.sum(flux - 1) * exposure
    assert area == pytest.approx(im.flare_equivalent_duration(AMP, RISE, TAU), rel=1e-3)


def test_exposure_accepts_a_quantity():
    t = np.array([PEAK + TAU])
    from_quantity = im.impulsive_lightcurve(t, AMP, RISE, TAU, tpeak=PEAK,
                                               exposure_time=55 * u.s)['flux']
    from_days = im.impulsive_lightcurve(t, AMP, RISE, TAU, tpeak=PEAK,
                                           exposure_time=55 * SECOND)['flux']
    assert from_quantity[0] == pytest.approx(from_days[0], rel=1e-12)


def test_timescales_accept_quantities():
    t = np.linspace(0.09, 0.2, 30)
    from_quantity = im.impulsive_lightcurve(t, AMP, 3 * u.min, 10 * u.min, tpeak=PEAK)['flux']
    from_days = im.impulsive_lightcurve(t, AMP, RISE, TAU, tpeak=PEAK)['flux']
    assert np.allclose(from_quantity, from_days)


# --------------------------------------------------------------------------------------
# impulsive_lightcurve bookkeeping
# --------------------------------------------------------------------------------------

def test_times_are_returned_unchanged():
    """The caller supplies the timestamps; nothing is resampled or shifted."""
    t = np.array([0.0, 0.013, 0.1, 0.4])
    model = im.impulsive_lightcurve(t, AMP, RISE, TAU, tpeak=PEAK)  # default 55 s
    assert np.array_equal(model['time'], t)
    assert len(model['flux']) == len(t)


def test_default_tpeak_starts_the_rise_at_the_first_timestamp():
    t = np.linspace(0, 0.2, 500)
    flux = im.impulsive_lightcurve(t, AMP, RISE, TAU, exposure_time=None)['flux']
    assert flux[0] == pytest.approx(1.0)
    assert t[np.argmax(flux)] == pytest.approx(RISE, abs=t[1] - t[0])


def test_flux_is_normalized_flux():
    """Quiescence is exactly 1, and a sample on the peak reaches exactly 1 + amplitude."""
    t = np.sort(np.append(np.linspace(0, 0.3, 200), RISE))   # RISE is the default tpeak
    flux = im.impulsive_lightcurve(t, AMP, RISE, TAU, exposure_time=None)['flux']
    assert flux[0] == 1.0
    assert flux.min() >= 1.0
    assert flux.max() == pytest.approx(1 + AMP, rel=1e-12)


def test_meta_records_the_parameters_the_model_used():
    """Quantities are converted to `time_unit`, the default tpeak is filled in, and
    rebuilding the model from `meta` alone gives the same flux."""
    t = np.linspace(0.01, 0.3, 40)
    model = im.impulsive_lightcurve(t, AMP, 3 * u.min, 10 * u.min, exposure_time=55 * u.s)
    meta = model.meta
    assert meta['t_rise'] == pytest.approx(RISE) and meta['tau'] == pytest.approx(TAU)
    assert meta['tpeak'] == pytest.approx(t[0] + RISE)           # the default
    assert meta['exposure_time'] == pytest.approx(55 * SECOND)
    assert meta['fwhm'] == pytest.approx(im.flare_fwhm(RISE, TAU))
    rebuilt = im.impulsive_lightcurve(t, meta['amplitude'], meta['t_rise'], meta['tau'],
                                      tpeak=meta['tpeak'], exposure_time=meta['exposure_time'])
    assert np.array_equal(rebuilt['flux'], model['flux'])


def test_wrapper_meta_is_the_model_meta(fixed_scale):
    """simulate_impulsive_flare records exactly what impulsive_lightcurve used."""
    times = _times()
    lc = sim.simulate_impulsive_flare(times, AMP, RISE, TAU, t_star=3200, flare_temp=9000,
                                      star_spec=object())
    assert lc.meta['model'] == im.impulsive_lightcurve(times, AMP, RISE, TAU).meta


@pytest.mark.parametrize('kwargs, message', [
    (dict(t_rise=0), 't_rise'),
    (dict(t_rise=-1), 't_rise'),
    (dict(tau=0), 'tau'),
    (dict(tau=-1), 'tau'),
    (dict(exposure_time=0), 'exposure_time'),
    (dict(exposure_time=-5), 'exposure_time'),
    (dict(amplitude=np.nan), 'amplitude'),
])
def test_invalid_parameters_are_rejected(kwargs, message):
    call = dict(times=np.linspace(0, 0.2, 10), amplitude=AMP, t_rise=RISE, tau=TAU)
    call.update(kwargs)
    with pytest.raises(ValueError, match=message):
        im.impulsive_lightcurve(**call)


def test_empty_times_is_rejected():
    with pytest.raises(ValueError, match='empty'):
        im.impulsive_lightcurve([], AMP, RISE, TAU)


def test_non_finite_times_are_rejected():
    with pytest.raises(ValueError, match='NaN'):
        im.impulsive_lightcurve([0.0, np.nan], AMP, RISE, TAU)


# --------------------------------------------------------------------------------------
# simulate_impulsive_flare
# --------------------------------------------------------------------------------------

def _times():
    """Twelve-minute sampling over four hours."""
    return np.arange(0, 20) * 12 * MINUTE


def test_simulation_matches_the_two_step_route(fixed_scale):
    times = _times()
    model = im.impulsive_lightcurve(times, AMP, RISE, TAU, tpeak=0.05)  # 55 s
    direct = sim.simulate_flare_lightcurve(model['time'], model['flux'], t_star=3200,
                                           flare_temp=9000,
                                           star_spec=object(), output_times=times,
                                           start_time=times[0])
    wrapped = sim.simulate_impulsive_flare(times, AMP, RISE, TAU, t_star=3200,
                                           flare_temp=9000, star_spec=object(),
                                           tpeak=0.05)
    assert np.allclose(wrapped['time'], direct['time'])
    assert np.allclose(wrapped['F146'], direct['F146'])


def test_output_times_are_the_requested_times(fixed_scale):
    """No shifting and no resampling: what you ask for is what you get."""
    times = _times() + 2458325.0
    lc = sim.simulate_impulsive_flare(times, AMP, RISE, TAU, t_star=3200,
                                      flare_temp=9000, star_spec=object(),
                                      tpeak=2458325.05)
    assert np.array_equal(lc['time'], times)


def test_amplitude_is_scaled_to_the_output_band(fixed_scale):
    """Sampling the peak exactly gives amplitude * scale, with no interpolation loss."""
    times = np.array([0.0, 0.05, 0.1, 0.2])
    lc = sim.simulate_impulsive_flare(times, AMP, RISE, TAU, t_star=3200,
                                      flare_temp=9000, star_spec=object(), tpeak=0.05,
                                      exposure_time=None)
    expected = -2.5 * np.log10(1 + AMP * fixed_scale)
    assert lc['F146'].min() == pytest.approx(expected, rel=1e-9)


def test_exposure_time_reaches_the_model(fixed_scale):
    times = np.array([0.0, 0.05, 0.1, 0.2])
    sharp = sim.simulate_impulsive_flare(times, AMP, RISE, TAU, t_star=3200,
                                         flare_temp=9000, star_spec=object(), tpeak=0.05,
                                         exposure_time=None)
    smeared = sim.simulate_impulsive_flare(times, AMP, RISE, TAU, t_star=3200,
                                           flare_temp=9000, star_spec=object(),
                                           tpeak=0.05, exposure_time=4 * TAU)
    assert smeared['F146'].min() > sharp['F146'].min()      # less bright once smeared


def test_header_records_the_model_and_the_exposure(fixed_scale, tmp_path):
    path = tmp_path / 'impulsive.ecsv'
    sim.simulate_impulsive_flare(_times(), AMP, RISE, TAU, t_star=3200, flare_temp=9000,
                                 star_spec=object(), tpeak=0.05,
                                 exposure_time=55 * u.s, output_path=str(path))
    meta = Table.read(path).meta
    model = meta['model']
    assert 'linear rise, exponential decay' in model['type']
    assert model['t_rise'] == pytest.approx(RISE)
    assert model['tau'] == pytest.approx(TAU)
    assert model['fwhm'] == pytest.approx(RISE / 2 + TAU * np.log(2))
    assert model['equivalent_duration'] == pytest.approx(AMP * (RISE / 2 + TAU))
    assert model['exposure_time'] == pytest.approx(55 * SECOND)
    assert 'integrated exactly over' in meta['sampling']


def test_header_says_when_no_exposure_was_applied(fixed_scale, tmp_path):
    path = tmp_path / 'impulsive.ecsv'
    sim.simulate_impulsive_flare(_times(), AMP, RISE, TAU, t_star=3200, flare_temp=9000,
                                 star_spec=object(), tpeak=0.05, exposure_time=None,
                                 output_path=str(path))
    meta = Table.read(path).meta
    assert 'sampled instantaneously' in meta['sampling']
    assert meta['model']['exposure_time'] is None


def test_observed_path_reports_its_sampling(fixed_scale, tmp_path):
    path = tmp_path / 'observed.ecsv'
    times = _times()
    sim.simulate_flare_lightcurve(times, np.ones_like(times) * 1.01, t_star=3200,
                                  flare_temp=9000, star_spec=object(),
                                  output_path=str(path))
    assert 'exposure times not modelled' in Table.read(path).meta['sampling']


@pytest.mark.parametrize('kwarg, message', [
    # cadence would otherwise be silently ignored, so it gets its own message
    ('cadence', 'does not apply'),
    # these two are set internally, so Python rejects them as duplicate keywords
    ('output_times', 'multiple values'),
    ('start_time', 'multiple values'),
])
def test_grid_arguments_are_refused(fixed_scale, kwarg, message):
    with pytest.raises(TypeError, match=message):
        sim.simulate_impulsive_flare(_times(), AMP, RISE, TAU, t_star=3200,
                                     flare_temp=9000, star_spec=object(),
                                     **{kwarg: _times()})


def test_conflicting_flux_type_is_refused(fixed_scale):
    with pytest.raises(TypeError, match='flux_type'):
        sim.simulate_impulsive_flare(_times(), AMP, RISE, TAU, t_star=3200,
                                     flare_temp=9000, star_spec=object(),
                                     flux_type='dF/F')
