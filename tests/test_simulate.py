"""Tests for ispy.simulate.

The tests that need real synthetic photometry are marked `needs_cdbs` and skip when the
stsynphot reference data (PYSYN_CDBS) is unavailable. The rest replace the band-to-band
scale factor with a constant, so they exercise the bookkeeping without the synphot cost.
"""
import os
import sys
import warnings

import numpy as np
import pytest
import astropy.units as u
from astropy.table import Table

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from ispy import simulate as sim  # noqa: E402
from ispy.photometry import ROMAN_FILTERS  # noqa: E402
from ispy.spectra import SPHINX_TEMPERATURES  # noqa: E402


def _roman_available():
    try:
        import stsynphot as stsyn
        stsyn.band('roman, wfi,F146')
        return True
    except Exception:
        return False


needs_cdbs = pytest.mark.skipif(
    not _roman_available(),
    reason="Roman bandpasses need the stsynphot reference data (PYSYN_CDBS).")

DAY = 1.0
MINUTE = 1.0 / 1440.0


@pytest.fixture
def flare():
    """A simple exponential-decay flare in F/F0, sampled every 2 minutes over 2 hours."""
    time = np.arange(0, 120) * 2 * MINUTE
    flux = np.ones_like(time)
    rise = time >= 10 * 2 * MINUTE
    flux[rise] += 0.4 * np.exp(-(time[rise] - 10 * 2 * MINUTE) / (20 * MINUTE))
    return time, flux


# AB colours of the stand-in star used when the photometry is patched: its magnitude in
# each band, relative to F146.
FAKE_COLOURS = {'TESS': 1.5, 'F062': 2.0, 'F087': 1.0, 'F106': 0.6, 'F129': 0.2,
                'F146': 0.0, 'F158': -0.1, 'F184': -0.3, 'F213': -0.5}


@pytest.fixture
def fixed_scale(monkeypatch):
    """Replace the photometric scale factor with a constant 0.25 in every filter, and the
    star's magnitudes with the fixed colours FAKE_COLOURS."""
    def fake(star_spec, flare_temp, input_filter=None, output_filters=('F146',), **kw):
        return {f: 0.25 for f in output_filters}

    def fake_star_mags(star_spec, star_mag, star_band, output_filters, ebv=0.0):
        return {f: None if star_mag is None
                else star_mag + FAKE_COLOURS[f] - FAKE_COLOURS[star_band]
                for f in output_filters}
    monkeypatch.setattr(sim, 'amplitude_scale_factors', fake)
    monkeypatch.setattr(sim, '_star_mags', fake_star_mags)
    return 0.25


def run(time, flux, **kwargs):
    """Call the simulator with a dummy star spectrum (ignored when the scale is patched)."""
    kwargs.setdefault('star_spec', object())
    kwargs.setdefault('t_star', 3200)
    kwargs.setdefault('flare_temp', 9000)
    return sim.simulate_flare_lightcurve(time, flux, **kwargs)


# --------------------------------------------------------------------------------------
# Physics
# --------------------------------------------------------------------------------------

def _scale(star, flare_temp, input_filter='TESS', output_filter='F146', **kwargs):
    """Single-filter A_out / A_in via `amplitude_scale_factors`."""
    return sim.amplitude_scale_factors(star, flare_temp, input_filter, (output_filter,),
                                       **kwargs)[output_filter]


@needs_cdbs
def test_identical_temperatures_leave_the_amplitude_unchanged():
    """A blackbody star with a flare at the same temperature has the same amplitude in
    every band, so the scale factor is 1."""
    import synphot as syn
    star = syn.SourceSpectrum(syn.models.BlackBodyNorm1D, temperature=5000)
    scale = _scale(star, flare_temp=5000, output_filter='F146')
    assert scale == pytest.approx(1.0, rel=1e-3)


@needs_cdbs
def test_hotter_flares_are_relatively_brighter_in_the_bluer_band():
    """TESS (0.8 um) is bluer than F146 (1.44 um), so A_F146 / A_TESS falls as the flare
    gets hotter: the flare moves relatively more of its light into the blue."""
    import synphot as syn
    star = syn.SourceSpectrum(syn.models.BlackBodyNorm1D, temperature=3200)
    scales = [_scale(star, flare_temp=t, output_filter='F146')
              for t in (5000, 9000, 15000)]
    assert scales[0] > scales[1] > scales[2]


@needs_cdbs
def test_scale_factor_decreases_towards_redder_filters():
    """At fixed flare temperature, the relative amplitude is largest in the bluest filter."""
    import synphot as syn
    star = syn.SourceSpectrum(syn.models.BlackBodyNorm1D, temperature=3200)
    scales = [_scale(star, flare_temp=9000, output_filter=f)
              for f in ('F062', 'F146', 'F213')]
    assert scales[0] > scales[1] > scales[2]


@needs_cdbs
def test_scale_factor_is_independent_of_amplitude_and_normalization():
    """The flare spectrum has a fixed shape, so one scale factor converts any amplitude,
    and the star's overall flux scale cancels."""
    import synphot as syn
    from ispy.flare_spectrum import add_flare, flare_amplitudes
    from ispy.spectra import normalize_spectrum
    star = syn.SourceSpectrum(syn.models.BlackBodyNorm1D, temperature=3200)
    reference = _scale(star, 9000, output_filter='F146')
    for amplitude in (0.01, 1.0, 5.0):
        composite = add_flare(star, flare_amplitude=amplitude, flare_temp=9000)
        amps = flare_amplitudes(star, composite, ('TESS', 'F146'), return_mags=False)
        assert amps['F146'] / amps['TESS'] == pytest.approx(reference, rel=1e-4)
    rescaled = normalize_spectrum(star, ab_mag=22, bandpass='TESS')
    assert _scale(
        rescaled, 9000, output_filter='F146') == pytest.approx(reference, rel=1e-4)


# --------------------------------------------------------------------------------------
# Extinction
# --------------------------------------------------------------------------------------

EBV = 1.8


@needs_cdbs
def test_reddened_scale_factors_match_the_building_blocks():
    """With ebv, A_out comes from the reddened star and composite, A_in from the
    unreddened ones: the same as doing it by hand with apply_extinction."""
    from ispy.spectra import apply_extinction, build_star_spectrum
    from ispy.flare_spectrum import add_flare, flare_amplitudes
    star = build_star_spectrum()
    bands = ('F062', 'F146', 'F213')
    scales = sim.amplitude_scale_factors(star, 9000, output_filters=bands, ebv=EBV)

    composite = add_flare(star, flare_amplitude=1.0, flare_temp=9000)
    a_in = flare_amplitudes(star, composite, ('TESS',), return_mags=False)['TESS']
    a_out = flare_amplitudes(apply_extinction(star, ebv=EBV),
                             apply_extinction(composite, ebv=EBV), bands, return_mags=False)
    for f in bands:
        assert scales[f] == pytest.approx(a_out[f] / a_in, rel=1e-10)


def test_zero_extinction_returns_the_spectrum_unchanged():
    import synphot as syn
    from ispy.spectra import apply_extinction
    star = syn.SourceSpectrum(syn.models.BlackBodyNorm1D, temperature=3200)
    assert apply_extinction(star, ebv=0) is star
    assert apply_extinction(star, distance=0 * u.kpc) is star
    assert apply_extinction(star) is star          # the default is no extinction


@needs_cdbs
def test_extinction_lowers_the_blue_amplitude():
    """Reddening weights each band towards its red edge, where the flare is relatively
    fainter, so the F062 amplitude drops noticeably while F213 barely changes."""
    from ispy.spectra import build_star_spectrum
    star = build_star_spectrum()
    clear = sim.amplitude_scale_factors(star, 9000, output_filters=('F062', 'F213'))
    red = sim.amplitude_scale_factors(star, 9000, output_filters=('F062', 'F213'), ebv=EBV)
    assert red['F062'] < 0.85 * clear['F062']
    assert red['F213'] == pytest.approx(clear['F213'], rel=0.02)


@needs_cdbs
def test_reddened_star_mags_match_the_building_blocks(flare):
    """star_mag is unreddened; every output filter, star_band included, is observed."""
    from ispy.spectra import apply_extinction, build_star_spectrum, normalize_spectrum
    from ispy.photometry import measure_magnitude
    time, flux = flare
    star = build_star_spectrum()
    lc = sim.simulate_flare_lightcurve(time, flux, star_spec=star, output_filter=BANDS,
                                       star_mag=20.0, star_band='F146', ebv=EBV)
    observed = apply_extinction(normalize_spectrum(star, 20.0, 'F146'), ebv=EBV)
    for f in BANDS:
        assert lc.meta['star_mags'][f] == pytest.approx(
            measure_magnitude(observed, f).value, abs=1e-6)
        assert lc[f][0] == pytest.approx(lc.meta['star_mags'][f])     # before the flare
    assert lc.meta['star_mags']['F146'] > 20.0                         # extinction dims it
    assert lc.meta['ebv'] == EBV
    assert lc.meta['extinction'] == 'mwrv21'


@pytest.mark.parametrize('ebv', [-0.1, np.nan])
def test_bad_ebv_is_rejected(flare, fixed_scale, ebv):
    time, flux = flare
    with pytest.raises(ValueError, match='ebv'):
        run(time, flux, ebv=ebv)


@needs_cdbs
def test_end_to_end_with_real_photometry(flare, tmp_path):
    time, flux = flare
    path = tmp_path / 'flare_F146.ecsv'
    lc = sim.simulate_flare_lightcurve(time, flux, flare_temp=9000, output_path=str(path))
    assert lc.meta['output_filters'] == ['F146']
    assert lc.meta['star_model'] == 'sphinx'   # no t_star: the default packaged model
    assert lc.meta['t_star'] == sim.DEFAULT_TEFF == 3200
    assert 0 < lc.meta['amplitude_scales']['F146'] < 1
    assert np.nanmin(lc['F146']) < 0              # the flare brightens the star
    assert path.exists()


# --------------------------------------------------------------------------------------
# Sampling
# --------------------------------------------------------------------------------------

def test_default_grid_is_twelve_minutes(flare, fixed_scale):
    time, flux = flare
    lc = run(time, flux)
    spacing = np.diff(lc['time'])
    assert np.allclose(spacing, 12 * MINUTE)
    assert lc['time'][0] == pytest.approx(0.0)
    assert lc['time'][-1] <= time[-1] + 1e-12
    assert lc.meta['cadence'] == pytest.approx(12 * MINUTE)


def test_cadence_can_be_set_as_a_quantity(flare, fixed_scale):
    time, flux = flare
    lc = run(time, flux, cadence=30 * u.min)
    assert np.allclose(np.diff(lc['time']), 30 * MINUTE)


def test_start_time_shifts_the_output(flare, fixed_scale):
    time, flux = flare
    reference = run(time, flux)
    shifted = run(time, flux, start_time=2458000.0)
    assert shifted['time'][0] == pytest.approx(2458000.0)
    assert np.allclose(shifted['time'] - 2458000.0, reference['time'])
    assert np.allclose(shifted['F146'], reference['F146'])


def test_explicit_output_times_are_interpolated(flare, fixed_scale):
    time, flux = flare
    wanted = np.array([0.0, 0.01, 0.02])
    lc = run(time, flux, output_times=wanted)
    assert np.allclose(lc['time'], wanted)


def test_out_of_range_output_times_are_padded_with_the_quiescent_star(flare, fixed_scale):
    time, flux = flare
    wanted = np.array([-1.0, 0.0, 0.01, 99.0])
    inside = run(time, flux, output_times=wanted[1:3])
    with warnings.catch_warnings():
        warnings.simplefilter('error')          # partial overlap is normal: no warning
        lc = run(time, flux, output_times=wanted)
    assert np.allclose(lc['time'], wanted)
    assert lc['F146'][0] == 0.0 and lc['F146'][-1] == 0.0     # delta mag of quiescence
    assert np.allclose(lc['F146'][1:3], inside['F146'])        # inside is unchanged


def test_padding_is_the_star_magnitude(flare, fixed_scale):
    time, flux = flare
    lc = run(time, flux, output_times=np.array([-1.0, 0.0, 99.0]), star_mag=18.0)
    assert np.allclose(lc['F146'][[0, 2]], lc.meta['star_mags']['F146'])


def test_all_output_times_out_of_range_warns_and_is_flat(flare, fixed_scale):
    time, flux = flare
    with pytest.warns(UserWarning, match='quiescent star only'):
        lc = run(time, flux, output_times=np.array([50.0, 60.0]))
    assert np.all(lc['F146'] == 0.0)


@pytest.mark.parametrize('bad', [np.array([]), np.array([0.0, np.nan])])
def test_empty_or_non_finite_output_times_are_an_error(flare, fixed_scale, bad):
    time, flux = flare
    with pytest.raises(ValueError, match='output_times'):
        run(time, flux, output_times=bad)


# --------------------------------------------------------------------------------------
# Flux conventions and magnitudes
# --------------------------------------------------------------------------------------

def test_flux_conventions_agree(flare, fixed_scale):
    time, flux = flare
    from_norm = run(time, flux, flux_type='F/F0')
    from_delta = run(time, flux - 1.0, flux_type='dF/F')
    assert np.allclose(from_norm['F146'], from_delta['F146'])
    assert np.allclose(from_norm['time'], from_delta['time'])


def test_unknown_flux_type_is_rejected(flare, fixed_scale):
    time, flux = flare
    with pytest.raises(ValueError, match='flux_type'):
        run(time, flux, flux_type='counts')


def test_delta_magnitudes_by_default(flare, fixed_scale):
    time, flux = flare
    lc = run(time, flux)
    assert lc.meta['star_mag'] is None
    assert lc['F146'][0] == pytest.approx(0.0)     # quiescent before the flare
    assert lc['F146'].min() < 0                    # brightening is negative


def test_star_mag_gives_apparent_magnitudes(flare, fixed_scale):
    time, flux = flare
    delta = run(time, flux)
    absolute = run(time, flux, star_mag=21.0)
    assert absolute.meta['star_mag'] is not None
    assert np.allclose(absolute['F146'], 21.0 + delta['F146'])


def test_amplitude_is_scaled_by_the_band_ratio(flare, fixed_scale):
    """The output amplitude is the input amplitude times the scale factor."""
    time, flux = flare
    peak_time = time[int(np.argmax(flux))]
    lc = run(time, flux, output_times=np.array([peak_time]))
    expected = -2.5 * np.log10(1 + (flux - 1.0).max() * fixed_scale)
    assert lc['F146'][0] == pytest.approx(expected, rel=1e-6)


def test_deep_dips_become_nan_with_a_warning(fixed_scale):
    """1 + dF/F <= 0 has no magnitude; those points are NaN, not an error."""
    time = np.arange(0, 60) * 2 * MINUTE
    flux = np.ones_like(time)
    flux[20:25] = -20.0          # scaled by 0.25 this still pushes 1 + dF/F below zero
    with pytest.warns(UserWarning, match='undefined'):
        lc = run(time, flux)
    assert np.isnan(lc['F146']).any()
    assert np.isfinite(lc['F146']).any()


def test_shallow_dips_are_kept(fixed_scale):
    """A dip that stays above -1 gives a positive delta magnitude, not a NaN."""
    time = np.arange(0, 60) * 2 * MINUTE
    flux = np.ones_like(time)
    flux[20:40] = 0.5
    lc = run(time, flux)
    assert np.all(np.isfinite(lc['F146']))
    assert lc['F146'].max() > 0


# --------------------------------------------------------------------------------------
# Validation
# --------------------------------------------------------------------------------------

@pytest.mark.parametrize('kwargs', [
    dict(t_star=-100, flare_temp=9000, star_spec=None),   # checked before the star is built
    dict(t_star=3200, flare_temp=0),
])
def test_nonpositive_temperatures_are_rejected(flare, fixed_scale, kwargs):
    time, flux = flare
    with pytest.raises(ValueError, match='must be positive'):
        run(time, flux, **kwargs)


def test_supplied_spectrum_supersedes_t_star(flare, fixed_scale):
    """With star_spec, t_star is ignored and recorded as None."""
    time, flux = flare
    assert run(time, flux, t_star=3200).meta['t_star'] is None
    assert run(time, flux, t_star=-100).meta['t_star'] is None    # not even validated


def test_flare_temperature_defaults_to_9000_k(flare, fixed_scale):
    time, flux = flare
    lc = sim.simulate_flare_lightcurve(time, flux, star_spec=object())
    assert lc.meta['flare_temp'] == 9000.0


def test_mismatched_lengths_are_rejected(fixed_scale):
    with pytest.raises(ValueError, match='`time` and `flux` must be the same length'):
        run(np.arange(10.0), np.ones(9))
    flux = np.ones(9)
    flux[3] = np.nan          # used to fail with an IndexError from the NaN mask
    with pytest.raises(ValueError, match='`time` and `flux` must be the same length'):
        run(np.arange(10.0), flux)


def test_non_monotonic_times_are_rejected(fixed_scale):
    time = np.array([0.0, 0.002, 0.001, 0.003])
    with pytest.raises(ValueError, match='strictly increasing'):
        run(time, np.ones(4))


def test_non_finite_flux_is_dropped(fixed_scale):
    time = np.arange(0, 60) * 2 * MINUTE
    flux = np.ones_like(time)
    flux[5] = np.nan
    with pytest.warns(UserWarning, match='non-finite flux'):
        lc = run(time, flux)
    assert np.all(np.isfinite(lc['F146']))


def test_unknown_filter_is_rejected():
    from ispy.photometry import check_filter
    with pytest.raises(ValueError, match='Unknown filter'):
        check_filter('F999')


def test_f148_error_mentions_f146():
    """F148 does not exist; the error should point at the Roman wide filter."""
    from ispy.photometry import check_filter
    with pytest.raises(ValueError, match='F146'):
        check_filter('F148')


# --------------------------------------------------------------------------------------
# Noise model
# --------------------------------------------------------------------------------------

def test_noise_without_a_star_mag_is_an_error(flare, fixed_scale):
    time, flux = flare
    with pytest.raises(ValueError, match='star_mag'):
        run(time, flux, add_noise=True)


def test_noise_model_reproduces_the_table():
    from ispy.noise import roman_noise_model
    mag_err, flux_err = roman_noise_model(20.0, 'F146')    # tabulated S/N = 209.35
    assert flux_err == pytest.approx(1 / 209.35, rel=1e-6)
    assert mag_err == pytest.approx(2.5 / np.log(10) / 209.35, rel=1e-6)


def test_noise_model_takes_a_scalar_or_an_array():
    from ispy.noise import roman_noise_model
    mags = np.array([19.0, 21.0, 23.0])
    mag_err, flux_err = roman_noise_model(mags, 'F087')
    assert mag_err.shape == mags.shape
    assert np.all(np.diff(mag_err) > 0)                    # fainter is noisier
    assert mag_err[1] == pytest.approx(roman_noise_model(21.0, 'F087')[0])


def test_noise_model_interpolates_between_table_rows():
    from ispy.noise import roman_noise_model
    lo, mid, hi = (roman_noise_model(m)[1] for m in (20.0, 20.1, 20.2))
    assert lo < mid < hi


@pytest.mark.parametrize('mag, band', [(16.0, 'F146'), (25.5, 'F146'), (21.0, 'TESS')])
def test_noise_model_refuses_what_the_table_does_not_cover(mag, band):
    from ispy.noise import roman_noise_model
    with pytest.raises(ValueError):
        roman_noise_model(mag, band)


def test_add_noise_uses_one_error_from_the_quiescent_magnitude(flare, fixed_scale, tmp_path):
    from ispy.noise import roman_noise_model
    time, flux = flare
    path = tmp_path / 'noisy.ecsv'
    lc = run(time, flux, add_noise=True, star_mag=21.0, seed=1, output_path=str(path))
    assert np.allclose(lc['F146_err'], roman_noise_model(21.0, 'F146')[0])
    assert Table.read(path).colnames == ['time', 'F146', 'F146_err']


def test_add_noise_draws_a_constant_flux_error(flare, fixed_scale):
    from ispy.noise import roman_noise_model
    time, flux = flare
    clean = run(time, flux, star_mag=21.0)
    noisy = run(time, flux, star_mag=21.0, add_noise=True, seed=1)
    flux_err = roman_noise_model(21.0, 'F146')[1]
    draw = np.random.default_rng(1).standard_normal(len(clean))
    relative = lambda lc: 10 ** (-0.4 * (lc['F146'] - 21.0))    # F / F_quiescent
    assert np.allclose(relative(noisy), relative(clean) + flux_err * draw)


def test_add_noise_is_reproducible_with_a_seed(flare, fixed_scale):
    time, flux = flare
    a = run(time, flux, star_mag=21.0, add_noise=True, seed=42)
    b = run(time, flux, star_mag=21.0, add_noise=True, seed=42)
    c = run(time, flux, star_mag=21.0, add_noise=True, seed=43)
    assert np.array_equal(a['F146'], b['F146'])
    assert not np.array_equal(a['F146'], c['F146'])


def test_add_noise_works_for_a_star_at_the_bright_edge_of_the_table(flare, fixed_scale):
    """The flare peak is brighter than 17, but only the quiescent magnitude must be tabulated."""
    time, flux = flare
    lc = run(time, flux, star_mag=17.0, add_noise=True, seed=1)
    assert np.all(np.isfinite(lc['F146_err']))


def test_add_noise_is_recorded_in_the_header(flare, fixed_scale, tmp_path):
    time, flux = flare
    path = tmp_path / 'noisy.ecsv'
    run(time, flux, star_mag=21.0, add_noise=True, seed=7, output_path=str(path))
    noise_model = Table.read(path).meta['noise_model']
    assert 'quiescent magnitude' in noise_model
    assert 'Gaussian noise drawn in flux (seed=7)' in noise_model


def test_no_error_column_without_the_noise_model(flare, fixed_scale):
    time, flux = flare
    assert 'F146_err' not in run(time, flux).colnames


# --------------------------------------------------------------------------------------
# Output file
# --------------------------------------------------------------------------------------

def test_header_records_the_assumptions(flare, fixed_scale, tmp_path):
    time, flux = flare
    path = tmp_path / 'lc.ecsv'
    run(time, flux, output_path=str(path))
    meta = Table.read(path).meta
    assert meta['t_star'] is None          # run() supplies star_spec, which supersedes t_star
    assert meta['flare_temp'] == 9000.0
    assert meta['output_filters'] == ['F146']
    assert meta['input_filter'] == 'TESS'
    assert meta['flux_type'] == 'F/F0'
    assert 'delta magnitude' in meta['magnitudes']
    assert 'exposure times not modelled' in meta['sampling']
    assert meta['extinction'] == 'not applied'


def test_header_records_the_star_magnitude(flare, fixed_scale, tmp_path):
    time, flux = flare
    path = tmp_path / 'lc.ecsv'
    run(time, flux, star_mag=22.0, star_band='TESS', output_path=str(path))
    meta = Table.read(path).meta
    assert meta['star_mag'] == 22.0 and meta['star_band'] == 'TESS'
    assert meta['star_mags']['F146'] == pytest.approx(20.5)
    assert meta['magnitudes'] == 'apparent AB magnitude'


def test_output_round_trips_through_ecsv(flare, fixed_scale, tmp_path):
    time, flux = flare
    path = tmp_path / 'lc.ecsv'
    lc = run(time, flux, output_path=str(path))
    table = Table.read(path)
    assert table.colnames == ['time', 'F146']
    assert table['time'].unit == u.day
    assert np.array_equal(table['time'], lc['time'])
    assert np.array_equal(table['F146'], lc['F146'])
    assert table.meta == lc.meta


def test_nan_round_trips(fixed_scale, tmp_path):
    time = np.arange(0, 60) * 2 * MINUTE
    flux = np.ones_like(time)
    flux[20:25] = -20.0
    path = tmp_path / 'lc.ecsv'
    with pytest.warns(UserWarning):
        lc = run(time, flux, output_path=str(path))
    table = Table.read(path)
    assert np.isnan(table['F146']).sum() == np.isnan(lc['F146']).sum()


# --------------------------------------------------------------------------------------
# Reading input files
# --------------------------------------------------------------------------------------

def test_read_lightcurve_ignores_extra_columns(tmp_path):
    path = tmp_path / 'in.txt'
    np.savetxt(path, np.column_stack([np.arange(5.0), np.ones(5), np.full(5, 0.01)]))
    time, flux = sim.read_lightcurve(str(path))
    assert len(time) == 5 and np.allclose(flux, 1.0)


def test_simulate_accepts_a_file_path(flare, fixed_scale, tmp_path):
    time, flux = flare
    path = tmp_path / 'in.txt'
    np.savetxt(path, np.column_stack([time, flux]))
    from_file = run(str(path), None)
    from_arrays = run(time, flux)
    assert np.allclose(from_file['F146'], from_arrays['F146'])


# --------------------------------------------------------------------------------------
# Several output filters at once
# --------------------------------------------------------------------------------------

BANDS = ['F087', 'F146', 'F213']


def test_a_list_of_filters_gives_one_magnitude_array_per_filter(flare, fixed_scale):
    time, flux = flare
    lc = run(time, flux, output_filter=BANDS)
    assert lc.meta['output_filters'] == BANDS
    assert all(len(lc[f]) == len(lc) for f in BANDS)


def test_multiband_matches_running_each_filter_separately(flare, fixed_scale):
    time, flux = flare
    multi = run(time, flux, output_filter=BANDS)
    for f in BANDS:
        single = run(time, flux, output_filter=f)
        assert np.allclose(multi['time'], single['time'])
        assert np.allclose(multi[f], single[f])


def test_multiband_file_has_one_column_per_filter(flare, fixed_scale, tmp_path):
    time, flux = flare
    path = tmp_path / 'multi.ecsv'
    run(time, flux, output_filter=BANDS, output_path=str(path))
    table = Table.read(path)
    assert table.colnames == ['time'] + BANDS
    assert table.meta['output_filters'] == BANDS
    assert set(table.meta['amplitude_scales']) == set(BANDS)


def test_star_mag_sets_every_filter_through_the_spectrum(flare, fixed_scale):
    """One star_mag; each output filter gets the star's magnitude in that band."""
    time, flux = flare
    delta = run(time, flux, output_filter=BANDS)
    absolute = run(time, flux, output_filter=BANDS, star_mag=22.0, star_band='TESS')
    assert absolute.meta['star_mag'] is not None
    for f in BANDS:
        expected = 22.0 + FAKE_COLOURS[f] - FAKE_COLOURS['TESS']
        assert absolute.meta['star_mags'][f] == pytest.approx(expected)
        assert np.allclose(absolute[f], expected + delta[f])


def test_star_band_defaults_to_f146(flare, fixed_scale):
    time, flux = flare
    lc = run(time, flux, output_filter=BANDS, star_mag=21.0)
    assert lc.meta['star_band'] == 'F146'
    assert lc.meta['star_mags']['F146'] == pytest.approx(21.0)


@pytest.mark.parametrize('value', [21.0, 21, np.float64(21.0), 21.0 * u.ABmag])
def test_star_mag_accepts_numbers_and_abmag(flare, fixed_scale, value):
    time, flux = flare
    assert run(time, flux, star_mag=value).meta['star_mag'] == pytest.approx(21.0)


@pytest.mark.parametrize('value', [21.0 * u.mag, 21.0 * u.STmag, 'twenty-one'])
def test_star_mag_refuses_anything_but_ab(flare, fixed_scale, value):
    time, flux = flare
    with pytest.raises(TypeError, match='AB magnitude'):
        run(time, flux, star_mag=value)


def test_star_band_must_be_a_known_filter(flare, fixed_scale):
    time, flux = flare
    with pytest.raises(ValueError, match='Unknown filter'):
        run(time, flux, star_mag=21.0, star_band='V')


@needs_cdbs
def test_star_mags_match_the_normalized_spectrum(flare):
    """star_mag in TESS gives each Roman filter the magnitude of the spectrum normalized to
    it, i.e. what normalize_spectrum and measure_magnitude give by hand."""
    from ispy.spectra import build_star_spectrum, normalize_spectrum
    from ispy.photometry import measure_magnitude
    time, flux = flare
    star = build_star_spectrum()
    lc = sim.simulate_flare_lightcurve(time, flux, flare_temp=9000, star_spec=star,
                                       output_filter=BANDS, star_mag=22, star_band='TESS')
    by_hand = normalize_spectrum(star, 22, 'TESS')
    for f in BANDS:
        assert lc.meta['star_mags'][f] == pytest.approx(
            measure_magnitude(by_hand, f).value, abs=1e-6)
        assert lc[f][0] == pytest.approx(lc.meta['star_mags'][f])  # before the flare


@pytest.mark.parametrize('bad, message', [
    ([], 'empty'),
])
def test_bad_filter_lists_are_rejected(flare, fixed_scale, bad, message):
    time, flux = flare
    with pytest.raises(ValueError, match=message):
        run(time, flux, output_filter=bad)


def test_unknown_filter_in_a_list_is_caught(flare, fixed_scale):
    time, flux = flare
    with pytest.raises(ValueError, match='Unknown filter'):
        run(time, flux, output_filter=['F146', 'F999'])


@needs_cdbs
def test_scale_factors_for_many_filters_match_one_at_a_time():
    """The single-pass result must equal the per-filter result exactly."""
    import synphot as syn
    star = syn.SourceSpectrum(syn.models.BlackBodyNorm1D, temperature=3200)
    many = sim.amplitude_scale_factors(star, 9000, output_filters=ROMAN_FILTERS)
    for f in ('F062', 'F146', 'F213'):
        assert many[f] == pytest.approx(
            _scale(star, 9000, output_filter=f), rel=1e-12)
    # bluer filters carry relatively more of the flare
    assert many['F062'] > many['F146'] > many['F213']


def test_packaged_sphinx_grid():
    """Every file in data/sphinx is found, and all share SPHINX_PARAMS."""
    import glob, os, re
    from ispy.spectra import SPHINX_PARAMS, SPHINX_TEMPERATURES, _SPHINX_DIR
    files = glob.glob(os.path.join(_SPHINX_DIR, 'Teff_*.txt'))
    assert len(SPHINX_TEMPERATURES) == len(files) > 0
    assert list(SPHINX_TEMPERATURES) == sorted(SPHINX_TEMPERATURES)
    assert sim.DEFAULT_TEFF in SPHINX_TEMPERATURES
    for path in files:
        m = re.match(r'Teff_[\d.]+_logg_([-+\d.]+)_logZ_([-+\d.]+)_CtoO_(\d+\.\d+)',
                     os.path.basename(path))
        assert m, path
        assert tuple(float(x) for x in m.groups()) == (
            SPHINX_PARAMS['logg'], SPHINX_PARAMS['logZ'], SPHINX_PARAMS['CtoO'])


@pytest.mark.parametrize('teff', SPHINX_TEMPERATURES)
def test_every_listed_temperature_loads(teff):
    from ispy.spectra import load_sphinx_spectrum
    star = load_sphinx_spectrum(teff)
    assert star(1 * u.um) > 0


@pytest.mark.parametrize('teff', [2200, 3100, 3700, 3250, 4200])   # outside, and gaps in, the grid
def test_off_grid_temperature_raises_and_lists_the_grid(teff):
    from ispy.spectra import SPHINX_TEMPERATURES
    with pytest.raises(ValueError, match='Allowed temperatures') as err:
        sim.build_star_spectrum(teff)
    for t in SPHINX_TEMPERATURES:
        assert f'{t:g}' in str(err.value)
    assert 'star_spec' in str(err.value)


def test_off_grid_temperature_raises_in_the_simulator(flare):
    time, flux = flare
    with pytest.raises(ValueError, match='Allowed temperatures'):
        sim.simulate_flare_lightcurve(time, flux, t_star=3700)


def test_t_star_is_required_unless_a_spectrum_is_given(flare):
    time, flux = flare
    with pytest.raises(ValueError, match='`t_star` is required'):
        sim.build_star_spectrum(None)
    with pytest.raises(ValueError, match='`t_star` is required'):
        sim.simulate_flare_lightcurve(time, flux, t_star=None)


@pytest.mark.parametrize('kwargs', [dict(sphinx_library='/some/dir'), dict(logg=4.0)])
def test_old_sphinx_options_are_gone(flare, kwargs):
    time, flux = flare
    with pytest.raises(TypeError):
        sim.build_star_spectrum(3200, **kwargs)
    with pytest.raises(TypeError):
        sim.simulate_flare_lightcurve(time, flux, **kwargs)


@needs_cdbs
def test_blackbody_star_must_be_requested():
    import synphot as syn
    star = sim.build_star_spectrum(2500, blackbody=True)   # off the SPHINX grid: allowed
    blackbody = syn.SourceSpectrum(syn.models.BlackBodyNorm1D, temperature=2500)
    assert star(1 * u.um) == blackbody(1 * u.um)


@needs_cdbs
def test_default_temperature_is_3200_k():
    from ispy.spectra import load_sphinx_spectrum
    star = sim.build_star_spectrum()
    assert star(1 * u.um) == load_sphinx_spectrum(3200)(1 * u.um)


# --------------------------------------------------------------------------------------
# Bandpasses
# --------------------------------------------------------------------------------------

def test_get_bandpass_rejects_an_unknown_short_name():
    from ispy.photometry import get_bandpass
    with pytest.raises(ValueError, match='Unknown filter'):
        get_bandpass('F148')


def test_get_bandpass_tess_needs_no_reference_data():
    from ispy.photometry import get_bandpass
    assert get_bandpass('TESS').waveset is not None


@needs_cdbs
def test_short_and_full_band_names_agree():
    from ispy.photometry import get_bandpass
    for short, full in (('F146', 'roman, wfi, f146'), ('Ks', '2mass, ks')):
        a, b = get_bandpass(short), get_bandpass(full)
        assert np.allclose(a(a.waveset), b(a.waveset))


@needs_cdbs
def test_synthesize_photometry_reports_every_band():
    import synphot as syn
    from ispy.photometry import ROMAN_FILTERS, synthesize_photometry
    star = syn.SourceSpectrum(syn.models.BlackBodyNorm1D, temperature=3200)
    mags = synthesize_photometry(star)
    assert set(mags) == set(ROMAN_FILTERS) | {'J', 'H', 'Ks', 'TESS'}


@needs_cdbs
def test_flare_amplitudes_are_plain_floats_in_both_modes():
    """Magnitudes come back as plain numbers, not astropy Magnitude objects, so that
    comparisons and float() act on the magnitude itself rather than a flux ratio."""
    from ispy.flare_spectrum import add_flare, flare_amplitudes
    from ispy.spectra import build_star_spectrum
    star = build_star_spectrum()
    composite = add_flare(star, flare_amplitude=0.4)
    mags = flare_amplitudes(star, composite)
    fracs = flare_amplitudes(star, composite, return_mags=False)
    for band in mags:
        assert type(mags[band]) is float and type(float(fracs[band])) is float
        assert mags[band] < 0                                    # brighter
        assert mags[band] == pytest.approx(-2.5 * np.log10(1 + fracs[band]), rel=1e-10)
    assert fracs['TESS'] == pytest.approx(0.4, rel=1e-5)


@needs_cdbs
def test_star_mag_can_be_given_in_2mass_ks(flare):
    """A 2MASS Ks magnitude, often the one known for an M dwarf, sets the star's brightness."""
    from ispy.photometry import measure_magnitude
    from ispy.spectra import build_star_spectrum, normalize_spectrum
    time, flux = flare
    star = build_star_spectrum()
    lc = sim.simulate_flare_lightcurve(time, flux, star_spec=star, star_mag=12.0,
                                       star_band='Ks')
    expected = measure_magnitude(normalize_spectrum(star, 12.0, 'Ks'), 'F146').value
    assert lc.meta['star_mags']['F146'] == pytest.approx(expected)
