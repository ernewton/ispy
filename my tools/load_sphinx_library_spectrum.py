def load_sphinx_spectrum(Teff=None, logg=None, logZ=None, CtoO=None,
                         *, library=None, filename=None):
    """
    Load a SPHINX spectrum, either from a single file or from a model library.

    The library file name is
    Teff_{Teff}_logg_{logg}_logZ_{logZ}_CtoO_{CtoO}_spectra.txt

    Parameters:
    Teff (float): Effective temperature
    logg (float): Surface gravity
    logZ (float): Metallicity
    CtoO (float): Carbon to Oxygen ratio
    library (str): Directory containing the SPHINX spectra (uses Teff, logg, logZ, CtoO)
    filename (str): Path to a single spectrum file (stellar parameters are ignored)
    Give exactly one of `library` and `filename`.

    Returns:
    synphot.SourceSpectrum: The stellar spectrum.
    """
    if (filename is None) == (library is None):
        raise ValueError("Provide exactly one of `filename` or `library`.")

    if library is not None:
        requested = dict(Teff=Teff, logg=logg, logZ=logZ, CtoO=CtoO)
        adopted = {k: float(f"{v:.1f}") for k, v in requested.items()}
        if not all(math.isclose(requested[k], adopted[k], abs_tol=1e-9) for k in requested):
            warnings.warn(
                "SPHINX file names use one decimal place, so the parameters were rounded: "
                f"requested {requested}, adopted {adopted}.",
                stacklevel=2)
        filename = os.path.join(
            library, f"Teff_{Teff:.1f}_logg_{logg:.1f}_logZ_{logZ:+.1f}_CtoO_{CtoO:.1f}_spectra.txt")

    if not os.path.isfile(filename):
        raise FileNotFoundError(f"The file {filename} does not exist.")

    spectrum_table = Table.read(filename, format='ascii', comment='#', names=('Wavelength', 'Flux'))
    star_spec = syn.SourceSpectrum(syn.models.Empirical1D, points=spectrum_table['Wavelength']*u.um,
                                   lookup_table=spectrum_table['Flux']*(u.W / (u.m**2 * u.m)))

    return star_spec
