# Roman flare injections on AWS

Generate a set of F146 light curves for an independent recovery study. Start with the [walkthrough notebook](tutorials/ispy%20Flare%20Seasons.ipynb) or the commands below. The preview needs no mission downloads. Use a persistent volume for the cache and outputs.

## Install and size a pilot

```bash
git clone --branch feature/flare-seasons https://github.com/ernewton/ispy.git
cd ispy
conda create -n ispy -c conda-forge python=3.12 pip git -y
conda activate ispy
python -m pip install -e '.[seasons]' jupyterlab
export ISPY_CACHE="$HOME/ispy-data/cache"
roman-flares simulate --n-flares 5 --format both --dry-run
```

For a writable public catalog, configure an HTTPS Git credential helper on the server, for example with `gh auth login` and `gh auth setup-git` if GitHub CLI is installed. Public reads work without write permission. Avoid embedding a token in a URL. See [shared classifications](#shared-classifications) before starting a run.

```bash
roman-flares setup
roman-flares simulate --n-flares 5 --seasons 1 --seed 42 --format both \
    --max-disk-gb 10 --output "$HOME/ispy-data/pilot"
```

Setup downloads the published Lin tables, the SVO F146 response, CALSPEC Vega, an extinction law and Castelli–Kurucz atmospheres. It builds small lookup tables and records source URLs and SHA-256 digests. It needs about 50 MB. An import warning about a missing default Vega spectrum can occur without a full CDBS installation. The season code loads its own Vega file. Repeat setup in a separate cache to try a different `--flare-temp` in kelvin.

A run writes its checkpoint after initialization, every 2,500 active hosts or ten minutes at host boundaries, and on handled interruptions. For a stopped run repeat the identical command with `--resume`. Increase the resource limits if needed. A changed seed, format, scientific setting or reference set requires a new output directory. Use one writer per cache and output directory. A completed run has a `COMPLETE` marker.

## Running the notebook on the Roman Research Nexus

Use a persistent checkout and the [Nexus kernel tools](https://spacetelescope.github.io/roman_notebooks/markdown/software.html). From a JupyterLab terminal in the repository root, create a new kernel only if you do not already have one.

```bash
kernel-list
# For a new environment only
kernel-create ispy 3.12 "Python (ispy)"
source kernel-activate ispy
conda install --yes pip ipython ipykernel
python -m pip install -e '.[seasons]'
```

Open the tutorial and select **Python (ispy)** from the notebook kernel menu. After a code update, restart the kernel and rerun the notebook with the same settings, `RUN = True`, cache and output paths. The notebook checks for the saved checkpoint automatically. A zero host count at startup means no complete host has been processed yet. With an empty cache, screening TESS donors can take many minutes before that count advances.

### Recovering from service interruptions

- SkyBoT occasionally returns an HTTP success code with an error about an epoch outside its database. The generator retries that timestamp up to five times using [equivalent TESS observer codes](https://ssp.imcce.fr/webservices/skybot/howto/conesearch/). A persistent coverage error defers the donor for the current session. The generator looks for another vetted donor in the same class under the original energy constraints. No error response is accepted as a clean search or written to the classification cache.
- After three new coverage gaps in a single donor search, only already loaded candidates are considered. If the issue blocks selection, generation pauses at the last completed host. Resume later. Unresolved service failures do not count as undetectable or unsupported draws. The summary's `skybot_unavailable_donors` reports distinct deferred candidates in the final session, including prefetches.
- A Git classification sync warning is independent of the simulation. Keep the cache. Verify Git access on the Nexus and retry with `roman-flares sync --cache /path/to/cache`, using the notebook's value of `CACHE`. The two-minute data quality warnings describe points filtered from TESS pixel files. The optional Lightkurve `tpfmodel` package is unused.

## Preparing donors for repeated or large runs

The first run spends most of its time fetching TESS data and vetting donor shapes. A single vetted donor can be used many times. The default pool with seed 42 and a log-energy range of 32–36 has 2,000 candidate donors including the wider matching margin. A change in the simulated population seed would normally select a new pool too. Set `--pool-seed 42` to reuse the same one across different population draws.

After setup, use the same persistent cache as the notebook. Avoid simultaneous writers. The following commands inspect the current state, benchmark up to 32 new attempts and then fill the remaining pool. The last command can take hours and is optional. For a small sample, running the simulation directly may require fewer donors.

```bash
roman-flares warmup --status-only
roman-flares warmup --limit 32 --workers 4 --max-disk-gb 10
roman-flares warmup --workers 4 --max-disk-gb 10
```

With the notebook's existing `settings` and `CACHE`, the equivalent Python calls are

```python
from ispy.seasons import warmup

print(warmup(settings, CACHE, status_only=True))
trial = warmup(settings, CACHE, limit=32, workers=4, max_disk_gb=10)
if trial["attempts"]:
    print("Estimated hours remaining", trial["remaining"] * trial["seconds"] / trial["attempts"] / 3600)
# Optional full preparation
# print(warmup(settings, CACHE, workers=4, max_disk_gb=10))
```

Status reads the local index without network calls. Class totals partition into rejected, ready, need_pixels and unclassified. The ready_long_enough count is the subset of ready donors whose duration could span four F146 exposures at some phase. It is an upper bound before accounting for phase, color visits and S/N. A pool with no such donors cannot produce an alert. A pool with very few eligible shapes can repeatedly inject the same donor, so inspect the event truth table for diversity before scaling up.

Warmup uses the same donor pool, pixel checks and SkyBoT veto as simulation. It honors the same Git sync policy and retains pending classifications locally. Interrupting and rerunning reuses completed work. If the cache is incomplete, the simulator still checks missing donors on demand. Warmup never changes the star, energy or alert rules. Keep the same cache, pool seed, template count per bin and energy interval for production. Avoid changing settings on an existing checkpoint.

For example, a separate timing run after a seed-42 warmup could use

```bash
roman-flares simulate --pool-seed 42 --seed 43 --n-flares 100 --output "$HOME/ispy-data/timing"
```

Read `report["session"]` in Python or `session` in `summary.json`. The measured wall time per new qualifying event includes selection, waiting for donors and final export. Donor wait is part of selection. This measurement excludes setup, initial catalog sync and any separate warmup. A resumed session exports earlier retained hosts as well. For an end-to-end cost estimate, add one-time preparation time divided by the total planned number of qualifying events. Use measurements from the target machine. The first few hosts on a cold cache are a poor predictor of throughput once the pool is ready.

## What to sample

- **Fixed size** — `--n-flares 5` requests five qualifying events. The number of output stars can be smaller. Events on the same star share its noise, and retained stars include all modeled companions. A history that would overshoot the target counts as overflow for its qualifying events. Skipping it can bias the last few draws against high multiplicities.
- **Population fraction** — `--season-fraction 0.00001` independently includes that fraction of stars in expectation. Each included star receives the full observing window. Poisson thinning and a zero-truncated count avoid constructing zero-flare histories. The resulting number of qualified events can be zero. This mode is preferable for estimating selection and yield.
- **Six seasons** — `--seasons 6` uses the same stars across six high-cadence windows. The fraction applies to stars once. Fixed mode counts qualifying events across all six windows together.

```bash
roman-flares simulate --season-fraction 0.00001 --seasons 6 --format parquet \
    --seed 43 --output "$HOME/ispy-data/six" --max-disk-gb 10
```

Run several independent fractions first. Check the `by_class` split in `summary.json`, including how much of the sample comes from magnitudes above 21. The projected number per season is the number passing the screen, including overflow, divided by the number of sampled stars and seasons, times the total star count. Small fixed runs have stopping bias. The older 210,000 figure is used **only to size fractional dry runs**. A full field at the default assumed rates would entail about 333 million hosts with events to process in one season. Timing a pilot is strongly recommended.

### Disk use

Approximate final photometry allowances in decimal MB for **100 retained hosts** are shown below. Compression, FITS padding and metadata affect actual sizes.

| Format | One season | Six seasons |
| --- | ---: | ---: |
| Parquet | 25 | 151 |
| FITS | 47 | 282 |
| Both | 80 | 478 |

Allow another 6.4 MB per 100 one-season hosts for staging, plus truth, classification and donor caches. Setup and first-time donor vetting can dominate a small pilot. A fixed-pool setting of `--templates-per-bin 16` can still require hundreds of downloads. A smaller pool reduces diversity and can increase the unsupported count. The pixel cache evicts older downloads after each batch above the smaller of 2 GB and 20% of `--max-disk-gb`. Compressed snippets remain for reuse.

The disk check includes the current run and cache. It checks free space, leaves 20% headroom within the requested budget (default 50 GB), and reserves space for export at checkpoints. Downloads and writes between checks may temporarily go over budget. This is a guard, not an OS quota. Setup, other run directories and unrelated files on the volume need separate space. Inspect `output_bytes` and `cache_bytes` in the summary or use `du -sh` for actual usage. Control concurrency with `--workers` (default 2) and checkpoint intervals with `--checkpoint`. Use `--max-hosts` to bound the number of hosts with events processed before pausing.

## Model and limitations

### Sources and noise

The packaged `data/stars.csv` contains approximate 0.1 mag counts obtained by differencing the cumulative vector curves in [Wilson et al. Fig. 15](https://arxiv.org/pdf/2305.16204#page=44). Counts are scaled by 1.7/1.966 to an assumed 1.7 square degree footprint. Draw uniformly inside each bin from 17 to 25 AB. Totals are about 301 million M, 180 million K and 20 million G dwarfs. This is a histogram model. Positions, distances, stellar subtypes and blending are not drawn from an underlying Wilson catalog.

The default per-visit fractional noise follows the digitized crowded [Wilson Fig. 9](https://arxiv.org/pdf/2305.16204#page=27) curve to 21 AB. The packaged `crowded.csv` values already include a factor of two from four independent exposures per hour. The isolated [Fig. 4](https://arxiv.org/pdf/2305.16204#page=16) values in `isolated.csv` are interpolated in log rms. Both files use parts per thousand. Beyond 21 AB assume a fixed additional variance in absolute flux, so the fractional variance becomes

```text
sigma(m)^2 = sigma_iso(m)^2 + (sigma(21)^2 - sigma_iso(21)^2) * 10^(0.8*(m-21))
```

The default rms goes from 1.28% at 21 to about 42% at 25. This extrapolation is particularly uncertain. Compare against `--isolated` and use the extrapolation flag in the star truth table. The model draws independent Gaussian noise at the quiescent level. It omits time-correlated errors, instrumental artifacts, extra flare photon noise, rotational variability and real gaps.

### Event rates and donor matching

[Lin et al. Sections 5–6 and Fig. 18](https://arxiv.org/pdf/2409.02540#page=34) motivate a provisional rate model. The annual normalizations before cuts are 12, 3.2 and 1 events per star for M, K and G respectively, estimated from the low-energy plateaus. Their interpretation as per-surveyed-star rates is an assumption. The published flare and host tables alone cannot reconstruct the exposure of every non-flaring target. The TESS sample may also differ markedly from the bulge in age and activity.

For each type the rate in an energy bin is the normalization times the fraction of its usable calibrated TESS energies in that bin, times `--activity`. This empirical distribution retains catalogue incompleteness. No completeness correction is applied. We use the differential slopes 1.93, 1.79 and 1.76 only **within** each 0.1 dex bin. The default `--log-min 32 --log-max 36` uses log10 energy in erg, with the upper endpoint excluded. Poisson counts assume independent flares and no star-to-star activity scatter within each class. These choices make this a pilot population with uncertain absolute yields.

The parser joins [Table 9](https://content.cld.iop.org/journals/1538-3881/168/6/234/revision1/ajad7956t9_mrt.txt) to [Table 10](https://content.cld.iop.org/journals/1538-3881/168/6/234/revision1/ajad7956t10_mrt.txt) on TIC ID. It applies approximate Gaia color and absolute-magnitude cuts in `reference.lin`, requires finite positive energies and ordered start, peak and end times. The resulting M/K/G donor pools contain 150,879 / 47,754 / 33,903 rows before vetting. These are pipeline counts, which differ from the paper's sample totals. The class boundaries in BP−RP are 0.63, 1.0, 1.95 and 5.3 from G through M.

Choose donors from a seeded random pool in each stratum, first within 0.1 dex and then within a factor of two. The stellar class is always held fixed. A wider match is flagged. When the pool contains no usable event, the draw counts as `unsupported`. It contributes no injected flux. A TESS event can appear multiple times. Consider splitting by donor ID to avoid leakage in downstream analyses.

### Vetting and conversion

A sector index in `sectors.csv` uses filename patterns from the [MAST SPOC download scripts](https://archive.stsci.edu/tess/bulk_downloads/bulk_downloads_ffi-tp-lc-dv.html) for sectors 1–72. The code first reuses any local file. Otherwise it requests FITS headers, a time window and the aperture via HTTP byte ranges from the [public AWS TESS mirror](https://registry.opendata.aws/tess/). It checks the TIC, sector and actual timestamp coverage. If a slice cannot be verified, the code falls back to the full MAST file and then a Lightkurve archive search. It extracts quality-filtered two-minute aperture photometry, fits a local linear baseline on both sides of the event, smooths with a 0.7-cadence Gaussian, clips negative excesses and tapers to zero at the edges.

The local pixel test runs first. A weak, ambiguous or off-target signal that would be rejected regardless of the ephemeris needs no SkyBoT lookup. For each possible clean donor and each moving centroid that needs identification, the code removes the TESS barycentric correction and queries [SkyBoT](https://ssp.imcce.fr/webservices/skybot/howto/conesearch/) for observer C57 at intervals of at most an hour. Linear tracks are compared to the pipeline aperture with a 1.5 pixel margin plus position uncertainty. Pointing-corrected difference-image centroids are fit with constant and linear models. The motion score uses the weighted improvement in squared residuals. A score of at least 5 and displacement of at least 0.75 pixels flags motion. An offset over one pixel flags a neighbor. Marginal motion, a nearby predicted track, weak centroids or incomplete coverage can make a result ambiguous. Only clean donors are eligible. These cuts are heuristics. They have no measured contamination or completeness calibration. Network failures trigger retries and a resumable stop instead of a clean label.

Each class samples uniformly from a coarse dwarf temperature and radius sequence in `reference.py`. Use the packaged SPHINX models through 4000 K and solar-metallicity Castelli–Kurucz spectra at log g = 4.5 for warmer hosts. Solve for distance at the drawn F146 with E(B−V) = 0.3 per kpc capped at 6, using the ispy extinction law with R_V = 2.1. Compute the host's unextinguished TESS luminosity with the Lin TESS zero point. Scale the observed template to unit area in seconds, multiply by E_TESS/L_TESS, then convert the flare-to-star contrast using ispy's 9000 K blackbody and the reddened F146 responses. This preserves the sampled TESS equivalent duration before color conversion. The donor's temporal shape and duration remain fixed.

### Visits and screen

Each idealized season starts at JD 2461447.76 plus a multiple of 365.25/2 days (multipliers 0, 1, 2, 7, 8, 9). A 70.7 day window has 8,385 slots spaced by 12.1418 minutes. Slots 2 and 19 of each zero-based 34-slot cycle are F213 and F087. The 7,891 remaining visits are F146. Exposure integration uses 55 s to approximate the Wilson noise model. These are simulation assumptions, not an official Roman ephemeris.

Peaks are uniform in the selected windows. Fluxes from simultaneous events add. Require four consecutive measured F146 excesses of at least three times the quiescent rms within a flare's support. Color visits, invalid samples and seasonal gaps break runs. Coincident flares can help one another pass and are flagged. Noise is drawn in blocks so the screening values are exactly the ones in the exported series. This screen does not run a recovery pipeline or create negative controls.

## Shared classifications

The separate [classifications branch](https://github.com/ernewton/ispy/tree/classifications) holds append-only CSV batches with a checksum in each filename. Keys such as `lin24-3` are one-based data-row numbers in the pinned Table 9 release. Git stores IDs, sector, peak time, decision, motion score, SkyBoT match, reason, revision and timestamp. No pixel files, snippets or simulated light curves are shared.

The default run fetches the branch on startup, checks a local SQLite index before each new template, syncs after 100 new records or ten minutes at sync points, and flushes on shutdown. Previously rejected donors need no downloads. A clean label with no local snippet still requires extracting its photometry, with the classification checks skipped. If a push fails, results remain pending locally. Read-only users can still reuse the shared cache. The code retries racing pushes without force. Conflicting labels at the same revision are withheld locally for review.

```bash
roman-flares sync
# Only after deliberate review, to check a specific event again and append a revision
roman-flares revet --flare-id lin24-3
```

Run `simulate --no-sync` with the usual sampling arguments for local-only Git behavior. New records then stay pending and a later sync can publish them. For a separate catalog set `ISPY_CATALOG_REMOTE` to another repository with a classifications branch and use a **separate cache directory**. Seeded draws depend on the available donor labels. Save the manifest, summary and event revisions, and preserve a copy of the cache when reproducing an exact study.

## Output and handoff

| Path | Contents |
| --- | --- |
| `fl.parquet` | One row per visit, with name, JD, mag, mag_error and filter. Magnitudes and errors are NaN on color visits and nonpositive fluxes. |
| `meta.parquet` | Name, filename and vartype = fl. This reveals the class. |
| `fits/FL_*.fits` | F146 only. Normalized flux bsf = F/F0 and dia_flux = bsf − 1, with errors in the same units. Negative fluxes are preserved. Unavailable x, y, gain and color fields use −999. |
| `truth/stars.parquet` | Retained hosts, temperatures in K, radii in solar units, distances in pc, extinction, luminosities in erg/s, noise and conversion factors. |
| `truth/events.parquet` | Modeled events on retained hosts including subthreshold companions, donor revision, energy, duration, peak, overlap and measured and noiseless run lengths. |
| `truth/selection.parquet` | Counts across **all** draws by class, 1 mag bin, 0.1 dex bin, duration in minutes and outcome. |
| `summary.json`, `manifest.json`, `checkpoint.json` | Counts, resources, configuration, reference digests, software versions and resume state. |

Photometry follows the column layouts of [RGES-PIT FalsePositives](https://huggingface.co/datasets/RGES-PIT/FalsePositives) and the [light curve FITS definition](https://github.com/rges-pit/lightcurve_format_definition). FITS fluxes are relative, without detector ADU calibration. Provide only the requested photometry and appropriate metadata to the recovery team.

For every completed run, `intrinsic = qualified + overflow + unsupported + undetectable`, where `undetectable = coverage + below_threshold`. The selection table preserves the full denominator without writing individual failed light curves. `retained` counts stars. For offline regression tests install pytest and run `python -m pytest tests/test_seasons.py -q`.
