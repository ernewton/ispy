"""Simulate a flare as a blackbody added to a stellar spectrum."""
import numpy as np
import astropy.units as u
import matplotlib.pyplot as plt
import synphot as syn

from .photometry import get_bandpass, measure_magnitude
from .spectra import normalize_spectrum


def make_flare(star_spec, flare_amplitude=0.4, flare_temp=9000, flare_bandpass='TESS'):
    """
    Build the blackbody flare spectrum for a star.

    The star's own magnitude in `flare_bandpass` is measured from `star_spec`, and the
    blackbody is normalized to `star_mag + 2.5*log10(1/flare_amplitude)` in AB magnitudes,
    so the flare is tied to the star it is added to. Extinction is not applied here;
    apply it to the star and the composite afterwards.

    Parameters:
    star_spec (synphot.SourceSpectrum): Stellar spectrum on its final flux scale
    flare_amplitude (float): Nominal flare/star flux ratio in `flare_bandpass` (0.4 = 40%)
    flare_temp (float): Blackbody temperature of the flare in K
    flare_bandpass (str): Band in which the amplitude is defined (any name
        `ispy.get_bandpass` accepts, e.g. 'TESS' or 'F146')

    Returns:
    synphot.SourceSpectrum: The flare spectrum.
    """

    # Measure the star's magnitude in the bandpass
    star_mag = measure_magnitude(star_spec, flare_bandpass)

    # Build a blackbody spectrum and normalize it to the desired flare amplitude
    bb = syn.SourceSpectrum(syn.models.BlackBodyNorm1D, temperature=flare_temp)
    return normalize_spectrum(bb, ab_mag=star_mag.value + 2.5*np.log10(1./flare_amplitude),
                              bandpass=flare_bandpass)


def add_flare(star_spec, flare_amplitude=0.4, flare_temp=9000, flare_bandpass='TESS'):
    """Return the composite spectrum `star_spec + make_flare(...)`."""
    return star_spec + make_flare(star_spec, flare_amplitude, flare_temp, flare_bandpass)


def flare_amplitudes(star_spec, composite_spec, band_list=('TESS', 'F087', 'F146', 'F213'), 
                     return_mags=True):
    """
    Flare amplitude in each band of `band_list`.

    Parameters:
    star_spec (synphot.SourceSpectrum): Quiescent star
    composite_spec (synphot.SourceSpectrum): Star plus flare
    band_list (sequence of str): Bands to report, any names `ispy.get_bandpass` accepts
        (default TESS, F087, F146, F213)
    return_mags (bool): If True (default), return the change in magnitude, composite minus
        quiescent (negative = brighter). If False, return the fractional increase in count
        rate, (flare - quiescent) / quiescent

    Returns:
    dict: Amplitudes keyed by band, as plain floats in either case.
    """
    amps = {}
    for band in band_list:
        dmag = measure_magnitude(composite_spec, band) - measure_magnitude(star_spec, band)
        amps[band] = float(dmag.value) if return_mags else 10**(-0.4 * dmag.value) - 1
    return amps


def flare_ratios(star_spec, composite_spec):
    """
    Compare flare amplitudes across bandpasses.

    Parameters:
    star_spec (synphot.SourceSpectrum): Quiescent star
    composite_spec (synphot.SourceSpectrum): Star plus flare. If reddened, redden the
        star identically.

    Returns:
    dict: TESS flare amplitude divided by the Roman flare amplitude, keyed
        'TESS/F087', 'TESS/F146', 'TESS/F213'.
    """
    amps = flare_amplitudes(star_spec, composite_spec, return_mags=False)
    return {f'TESS/{band}': amps['TESS'] / amps[band] for band in ('F087', 'F146', 'F213')}


def plot_flare_spectrum(star_spec, flare_spec, composite_spec, save_path,
                        star_label='Star', flare_label='Flare'):
    """Plot the star, flare and composite spectra over the TESS and Roman filters and save to `save_path`."""
    rc = {'lines.linewidth': 1, 'font.size': 12, 'axes.labelsize': 12, 'axes.linewidth': 1,
          'xtick.labelsize': 12, 'ytick.labelsize': 12}
    with plt.rc_context(rc):
        fig = plt.figure(figsize=(6, 4))

        # Filter throughputs behind the spectra: name, label, label position, line, fill
        filters = [
            ('TESS', 'TESS', (0.5, 0.8),
             dict(color='#0072B2', linestyle=':', zorder=2), None),
            ('F146', 'Roman F146', (1.22, 0.03),
             dict(color='k', lw=4, alpha=0.8), dict(color='k', alpha=0.1)),
            ('F087', 'F087', (0.78, 0.03),
             dict(color='#56B4E9', zorder=2), dict(color='#CBD5EC')),
            ('F213', 'F213', (2.04, 0.03),
             dict(color='#CC79A7', zorder=2), dict(color='#E9CDCD')),
        ]
        for name, label, (x, y), line_style, fill_style in filters:
            band = get_bandpass(name)
            wave, throughput = band.waveset, band(band.waveset)
            wave = wave.to(u.micron).value
            if fill_style is not None:
                plt.fill_between(wave, throughput, 0., **fill_style)
            plt.plot(wave, throughput, **line_style)
            plt.text(x, y, label, color=line_style['color'])

        # plotting the spectra
        wave, flux = composite_spec.waveset, composite_spec(composite_spec.waveset)
        norm = np.max(flux)
        plt.plot(wave.to(u.micron), flux/norm, c='#EE9A57', lw=2, label='Composite spectrum')

        wave, flux = flare_spec.waveset, flare_spec(flare_spec.waveset)
        plt.plot(wave.to(u.micron), flux/norm, '--', lw=1.5, c='#ffba7d', label=flare_label)

        wave, flux = star_spec.waveset, star_spec(star_spec.waveset)
        plt.plot(wave.to(u.micron), flux/norm, lw=1.5, c='#ffba7d', label=star_label)

        plt.xlim(0.4, 2.8)
        plt.ylim(0, 1.05)
        plt.ylabel('Scaled Flux', fontsize=16)
        plt.xlabel(r'Wavelength [$\mu m$]', fontsize=16)
        plt.legend(loc='upper right')
        plt.tight_layout()

        plt.savefig(save_path)
        plt.close(fig)
