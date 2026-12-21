# ispy

This project was developed to assist in preparations for exoplanet detection via microlensing using the Roman Galactic Bulge Time Domain Survey. ispy uses stellar flares from TESS (or simulated flares) to predict what flares will look like in the RGBTDS.

## Roman flare seasons

See the [example notebook](tutorials/ispy%20Flare%20Seasons.ipynb) and [AWS run guide](FLARE_SEASONS.md) for the optional M, K and G dwarf injection generator. Start with a storage preview from the repository root.

```bash
python -m pip install -e '.[seasons]'
roman-flares simulate --n-flares 5 --dry-run
```

Choose a fixed number of qualifying flares or a fraction of the survey. The generator writes light curves only for hosts that meet the four-visit screen. Run `roman-flares setup` once to prepare the Lin catalog and [Seli et al. profiles](https://zenodo.org/records/14179313). Generation then runs offline. By default it samples paired flare energies and durations from Lin stars of similar temperature and TESS luminosity. It tracks every draw and reports reuse of both Lin events and Seli profiles. An optional pixel and SkyBoT audit shares donor classifications through the [classifications branch](https://github.com/ernewton/ispy/tree/classifications).

## Getting started

Eventually, you should pip install. For now or for development version, please clone this repo.

Requirements:
python >3.9
numpy, scipy, matplotlib
astropy, synphot, stsynphot

stynphot requires reference data (PYSYN_CDBS) installation. Please see: https://stsynphot.readthedocs.io/en/latest/index.html

## References  

Please cite Newton, Greenberg, and DeRocco (in prep). 

Additionally, you may want to cite:

Stellar flare compilation from Lin et al. 

SPHINX model atmospheres for basic parameter sets are included for convenience. Temperatures 2800-3600 are from SPHINX II (Iyer et al. 2025) graycloud_MLT0.5 (https://zenodo.org/records/17810674). 3800 and 4000 are from SPHINX I (https://iopscience.iop.org/article/10.3847/1538-4357/acabc2/meta) cloud-free models (https://zenodo.org/records/11392341). Solar metallicity, logg=5, and CtO=0.3 are included as representative of the solar neighborhood. Selection based on Results section of SPHINX II paper.

The Mamajek colors table has historically been available here: https://www.pas.rochester.edu/~emamajek/EEM_dwarf_UBVIJHK_colors_Teff.txt and include results presented in Pecaut & Mamajek (2013, ApJS, 208, 9) and http://adsabs.harvard.edu/abs/2013ApJS..208....9P) and Pecaut, Mamajek, & Bubar (2012, ApJ 756, 154)

stsynphot: Lim, P. L., et al. 2016, stsynphot User's Guide (Baltimore, MD: STScI), https://stsynphot.readthedocs.io/en/latest/


## AI usage  

Claude code (Sonnet 5.5) was used in code development and to package that someone else could plausibly actually use.
