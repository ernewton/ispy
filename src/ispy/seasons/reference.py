"""Small public reference downloads. All mission data stay outside the checkout."""

import hashlib
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import requests

from .model import DATA, KINDS

IOP = "https://content.cld.iop.org/journals/1538-3881/168/6/234/revision1/ajad7956t"
TRDS = "https://ssb.stsci.edu/trds/"
# A coarse solar-metallicity dwarf sequence. Radius is in solar units.
SEQUENCE = (
    ("M", 3000, 0.16),
    ("M", 3200, 0.24),
    ("M", 3400, 0.34),
    ("M", 3600, 0.45),
    ("M", 3800, 0.57),
    ("K", 4000, 0.63),
    ("K", 4250, 0.68),
    ("K", 4500, 0.72),
    ("K", 4750, 0.76),
    ("K", 5000, 0.81),
    ("G", 5250, 0.87),
    ("G", 5500, 0.93),
    ("G", 5750, 1.0),
    ("G", 6000, 1.1),
)
URLS = {
    **{f"lin{i}.txt": f"{IOP}{i}_mrt.txt" for i in [9, 10]},
    "F146.xml": "https://svo2.cab.inta-csic.es/theory/fps/fps.php?ID=Roman/WFI.F146",
    "vega.fits": TRDS + "calspec/alpha_lyr_stis_011.fits",
    "rv21.fits": TRDS + "extinction/milkyway_rv21_001.fits",
    **{
        f"{t}.fits": TRDS + f"grid/ck04models/ckp00/ckp00_{t}.fits"
        for _, t, _ in SEQUENCE
        if t > 4000
    },
}


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def download(path, url):
    if not path.exists():
        with requests.get(url, timeout=(15, 120), stream=True) as response:
            response.raise_for_status()
            tmp = path.with_suffix(".partial")
            with tmp.open("wb") as f:
                for block in response.iter_content(65536):
                    f.write(block)
            if path.suffix == ".fits":
                with tmp.open("rb") as f:
                    if f.read(6) != b"SIMPLE":
                        raise ValueError(f"Invalid FITS response from {url}")
            tmp.replace(path)


def rows(path, columns):
    with path.open(encoding="latin-1") as f:
        for line in f:
            if line[:10].strip().isdigit():
                yield [float(line[i - 1 : j].strip() or "nan") for i, j in columns]


LIN_DIGESTS = {
    "lin9.txt": "72bbe5be00c6b91d7c14893b1ae2ea4f86a44249d8a61ad27c8b5602873727fc",
    "lin10.txt": "7eef4eb56f616c5a2748ebc69b44a8d7f9ac903ec43b04e9c67cfa5354701d7f",
}


def lin(folder):
    """Parse the published fixed-width tables, never whitespace-split missing values."""
    for filename, expected in LIN_DIGESTS.items():
        if checksum(folder / filename) != expected:
            raise ValueError(
                f"Unexpected Lin release in {filename}. Verify before assigning row IDs."
            )
    stars = np.array(
        list(
            rows(
                folder / "lin10.txt",
                [(1, 10), (12, 20), (22, 30), (32, 39), (41, 48), (73, 82), (120, 127)],
            )
        )
    )
    flares = np.array(
        list(
            rows(
                folder / "lin9.txt", [(1, 10), (57, 65), (81, 89), (91, 99), (101, 109)]
            )
        )
    )
    if (len(stars), len(flares)) != (18032, 249562):
        raise ValueError(
            "Unexpected Lin release. Check Tables 9 and 10 before proceeding."
        )
    tic, energy, start, peak, end = flares.T
    index = np.argsort(stars[:, 0])
    ids, ra, dec, bp, g, d, contam = stars[
        index[np.searchsorted(stars[index, 0], tic)]
    ].T
    if not np.array_equal(ids, tic):
        raise ValueError("Unmatched TIC")
    mg = g - 5 * np.log10(d / 10)
    dwarf = ((mg >= 4) & ((mg <= 10) | (bp >= 1.5))) | ((mg < 4) & (bp <= 1))
    usable = (
        dwarf
        & np.isfinite(energy + start + peak + end + ra + dec)
        & (energy > 0)
        & (end > peak)
        & (peak > start)
    )
    result = {}
    for k, (lo, hi) in zip(KINDS, [(1.95, 5.3), (1, 1.95), (0.63, 1)]):
        sel = np.flatnonzero(usable & (bp >= lo) & (bp < hi))
        sel = sel[np.argsort(energy[sel], kind="stable")]
        # Immutable 1-based release row distinguishes simultaneous events on different TICs.
        result[k] = np.column_stack(
            (
                sel + 1,
                tic[sel],
                ra[sel],
                dec[sel],
                np.log10(energy[sel]),
                start[sel],
                peak[sel],
                end[sel],
                contam[sel],
            )
        )
    return result


def photometry(folder, flare_temp):
    """Use ispy's stellar spectra and TESS normalization, integrating the SVO F146 response.

    Precompute once on an extinction grid. No observatory-wide CDBS installation required.
    """
    import astropy.units as u
    import synphot as syn
    from astropy.constants import R_sun
    from astropy.io import fits
    from synphot.units import FLAM

    from ispy import get_bandpass, load_sphinx_spectrum, make_flare, place_at_distance

    root = ET.parse(folder / "F146.xml")
    values = np.array(
        [[float(c.text) for c in row] for row in root.findall(".//{*}TR")]
    )
    wave, response = values.T
    roman = syn.SpectralElement(
        syn.models.Empirical1D, points=wave * u.AA, lookup_table=response
    )
    tess = get_bandpass("TESS")
    vega = syn.SourceSpectrum.from_file(str(folder / "vega.fits"))
    vega_ab = syn.Observation(vega, tess).effstim(u.ABmag).value
    red = syn.ReddeningLaw.from_file(str(folder / "rv21.fits"))
    ebv = np.linspace(0, 6, 61)
    # Average f_nu in a photon-counting band, using the same weights in the ratios.
    grid = np.linspace(wave.min(), wave.max(), 1200) * u.AA
    weights = roman(grid).value / grid.value
    transmission = np.array([red.extinction_curve(x)(grid).value for x in ebv])

    def band(spec):
        return (
            transmission @ (weights * spec(grid, flux_unit=u.Jy).value)
        ) / weights.sum()

    result = {}
    for k, t, r in SEQUENCE:
        if t <= 4000:
            spec = load_sphinx_spectrum(t)
        else:
            table = fits.getdata(folder / f"{t}.fits", 1)
            spec = syn.SourceSpectrum(
                syn.models.Empirical1D,
                points=table["WAVELENGTH"] * u.AA,
                lookup_table=table["g45"] * FLAM,
            )
        star = place_at_distance(spec, 10 * u.pc, r * R_sun)
        flare = make_flare(star, flare_amplitude=1.0, flare_temp=flare_temp)
        f = band(star)
        # Lin Eq. 15 uses TESS Vega magnitude and a band flux zero point.
        # Calibrate the Vega-to-AB offset using CALSPEC Vega through the ispy bandpass.
        t_ab = syn.Observation(star, tess).effstim(u.ABmag).value
        t_vega = t_ab - vega_ab
        lum = (
            4
            * np.pi
            * (10 * u.pc).to_value(u.cm) ** 2
            * 4.03e-6
            * 10 ** (-0.4 * t_vega)
        )
        result[str(t)] = np.column_stack(
            (ebv, -2.5 * np.log10(f / 3631.0), band(flare) / f, np.full(len(f), lum))
        )
    return result


def prepare(folder, flare_temp=9000, *, source="seli"):
    """Download common references and optionally compile the Seli profile library."""
    if source not in ("seli", "tess"):
        raise ValueError("Expected source 'seli' or 'tess'")
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    if not 0 < flare_temp < 1e6:
        raise ValueError("Invalid flare temperature")
    for name, url in URLS.items():
        download(folder / name, url)
    catalog = lin(folder)
    np.savez(folder / "templates.npz", **catalog)
    np.savez(folder / "spectra.npz", **photometry(folder, flare_temp))
    paths = [folder / key for key in [*URLS, "templates.npz", "spectra.npz"]]
    meta = dict(
        urls=URLS,
        flare_temp=flare_temp,
        sha256={p.name: checksum(p) for p in paths},
        wilson={p.name: checksum(p) for p in DATA.glob("*.csv")},
        usable={k: len(v) for k, v in catalog.items()},
    )
    (folder / "reference.json").write_text(json.dumps(meta, indent=2))
    if source == "seli":
        from .seli import prepare_profiles

        return dict(meta, seli=prepare_profiles(folder, catalog))
    return meta
