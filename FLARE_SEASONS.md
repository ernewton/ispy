# Roman flare injections on the Nexus and AWS

Generate a set of F146 light curves for an independent recovery study. Start with the [walkthrough notebook](tutorials/ispy%20Flare%20Seasons.ipynb) or the commands below. The preview needs no mission downloads. Use a persistent volume for the cache and outputs. Default generation uses precomputed TESS profiles from Seli et al. After the one-time setup, it runs offline without TESS pixel downloads, SkyBoT requests or Git operations.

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

If you already have an editable install, update the checkout and restart Python. A complete Seli cache already includes `reference/lin10.txt` and requires no new downloads. Run setup if the reference files are missing. Choose a **new** output directory for conditional sampling. For checkpoints made before conditional sampling was added, pass `--sampling class` with the original settings. Older TESS pixel runs also require `--source tess`.

```bash
roman-flares setup
roman-flares simulate --n-flares 5 --seasons 1 --seed 42 --format both \
    --max-disk-gb 10 --output "$HOME/ispy-data/seli-conditional-pilot-42"
```

Setup downloads the published Lin tables, Seli Table 3 and original scaled time and flux files, the SVO F146 response, CALSPEC Vega, an extinction law and Castelli–Kurucz atmospheres. It verifies the pinned Lin and Seli inputs, builds lookup tables and records source URLs and SHA-256 digests. Allow **about 185 MB** for the reference directory, plus any previous pixel cache. An import warning about a missing default Vega spectrum can occur without a full CDBS installation. The season code loads its own Vega file. Use a separate cache to try a different `--flare-temp` in kelvin.

Run `roman-flares warmup --status-only` to see the local profile counts. For the default source, setup has already prepared the full library. To include the latest public vetoes, run `roman-flares sync` before starting a new run. It can also publish pending classifications. See [shared classifications](#shared-classifications).

A run writes its checkpoint after initialization, every 2,500 active hosts or ten minutes at host boundaries, and on handled interruptions. For a stopped run repeat the identical command with `--resume`. A changed seed, scientific setting or reference set requires a new output directory. Before export you can [resume a two-format run with one format](#resuming-after-a-disk-stop). Use one writer per cache and output directory. A completed run has a `COMPLETE` marker.

## Running the notebook on the Roman Research Nexus

Keep the repository, cache and runs in your [persistent home or team directory](https://spacetelescope.github.io/roman_notebooks/markdown/jupyter.html). An environment under `/opt/conda` can disappear on a server restart. Use the [Nexus kernel tools](https://spacetelescope.github.io/roman_notebooks/markdown/software.html) to create a persistent environment. The name `ispy-rrn` keeps it separate from any older `ispy` installation.

From **File → New → Terminal**, go to the repository root. When updating an existing feature checkout, close the tutorial first. If you have edits or saved outputs in the tracked notebook, save a copy and stash just that file before pulling.

```bash
git status --short --branch
# Only if the tutorial has local changes
git stash push -m "Save my previous flare tutorial" -- 'tutorials/ispy Flare Seasons.ipynb'
git switch feature/flare-seasons
git pull --ff-only origin feature/flare-seasons
```

Create the environment once. The [environment file](environment-nexus.yml) supplies Python 3.12 and the Jupyter kernel tools. The editable install reads the package from this checkout.

```bash
kernel-list
# Skip creation if ispy-rrn already exists
kernel-create ispy-rrn ./environment-nexus.yml "Python (ispy Nexus)"
source kernel-activate ispy-rrn
python -m pip install -e '.[seasons]'
python -c 'import sys, ispy; from ispy.seasons import Settings; print(sys.executable, ispy.__file__, Settings(n_flares=5).source)'
```

In later sessions select your persistent kernel in the notebook. If you registered **ISPY Persistent** manually, keep using it. Check the printed Python path against the environment where you installed ispy. Kernel selection in the notebook is independent of terminal activation. For terminal work with a Nexus-managed environment, run `source kernel-activate ispy-rrn` in each new terminal. If the kernel is missing, refresh JupyterLab and check `kernel-list` before recreating anything.

1. Open [ispy Flare Seasons](tutorials/ispy%20Flare%20Seasons.ipynb), select the kernel and restart it after any code update. The first code cell should show the same Python and ispy paths as the terminal check. The default source should be `seli`.
2. Set `RUN = True`, keep `N_FLARES = 5` and run all cells. The first run prepares missing reference files. Look for five qualified events, zero session donor fetches, and a `COMPLETE` marker in `runs/seli-conditional-pilot-42`. The default cache is `.ispy-cache` in the checkout. Use the same path for terminal commands.
3. For a larger run, set `N_FLARES = 1000` and run all cells again. This creates `runs/seli-conditional-1000-42` and reuses the cache. Both runs start with the same seed, so the pilot overlaps the larger sample. Keep the pilot separate.
4. To compare the new model to the original 1% benchmark, set `FRACTION = 0.01`, `SEED = 42`, `SEASONS = 1` and `SAMPLING = "conditional"`. A fraction overrides `N_FLARES` and selects Parquet. Preview with `RUN = False` before generating. The new run uses `runs/seli-conditional-fraction-0.01-42`. The notebook displays the earlier class-wide results for comparison.

## Speed and diversity

A five-flare conditional pilot using seed 42 and no local vetoes sampled 11,029 intrinsic flares. Of these, 9,948 missed cadence coverage, 1,075 fell below the threshold, one lacked a supported shape and five qualified using five distinct profiles. Measure throughput and reuse on your target machine before scaling up.

```bash
roman-flares simulate --seed 43 --n-flares 100 --format parquet \
    --output "$HOME/ispy-data/seli-timing" --max-disk-gb 10
```

Read `session.seconds_per_qualified` in `summary.json` for the latest session's selection and export time per new qualifying event. It excludes setup and initialization. A resumed session exports earlier retained hosts too. The default source should show zero donor fetches and zero wait for donors. Use `donor_reuse.qualified` for the number of distinct passing profiles, maximum uses and ten most frequent IDs. The `retained` entry also counts subthreshold companions on saved hosts. The per-donor table is in `truth/donor_reuse.parquet`. Report reuse for the actual qualifying sample, since the cadence and noise cuts favor a subset of the library.

## What to sample

- **Fixed size** — `--n-flares 5` requests five qualifying events. The number of output stars can be smaller. Events on the same star share its noise, and retained stars include all modeled companions. A history that would overshoot the target counts as overflow for its qualifying events. Skipping it can bias the last few draws against high multiplicities.
- **Population fraction** — `--season-fraction 0.00001` independently includes that fraction of stars in expectation. Each included star receives the full observing window. Poisson thinning and a zero-truncated count avoid constructing zero-flare histories. The resulting number of qualified events can be zero. This mode is preferable for estimating selection and yield.
- **Six seasons** — `--seasons 6` uses the same stars across six high-cadence windows. The fraction applies to stars once. Fixed mode counts qualifying events across all six windows together.

```bash
roman-flares simulate --season-fraction 0.00001 --seasons 6 --format parquet \
    --seed 43 --output "$HOME/ispy-data/six" --max-disk-gb 10
```

Run several independent fractions first. Check the `by_class` split in `summary.json`, including how much of the sample comes from magnitudes above 21. The projected number per season is the number passing the screen, including overflow, divided by the number of sampled stars and seasons, times the total star count. Small fixed runs have stopping bias. **Fractional runs process stars in class and magnitude order.** Their first several thousand alerts can all be on M dwarfs. Finish a fraction before estimating a yield or using its light curves as a representative sample.

### Comparing the samplers

The same single-season 1% sample with seed 42, crowded noise, a 9,000 K flare spectrum and no local vetoes contains 5,012,016 stars and 6,308,921 intrinsic flares in both runs. These are simulated passes through the four-visit screen. Neither run measures pipeline recovery.

| Sampling | M passes | K passes | G passes | Total passes | Retained hosts |
| --- | ---: | ---: | ---: | ---: | ---: |
| Conditional (default) | 2,966 | 812 | 118 | 3,896 | 3,868 |
| Class-wide (`--sampling class`) | 13,589 | 2,288 | 271 | 16,148 | 16,026 |

The conditional run used 1,352 distinct passing profiles and 993 distinct Lin target rows. The most frequent shape appeared 45 times and the most frequent Lin target appeared 219 times. Check `donor_reuse.qualified_targets` for the latter statistic and `by_temperature` for draw outcomes at each grid temperature. An independent seed 43 gave 3,974 conditional passes on 3,940 hosts. These checks measure Monte Carlo variation under the same model assumptions.

For roughly 1,000 qualifying events use `--season-fraction 0.0025` or specify `--n-flares 1000` for an exact target. A counts-only test of the fixed target with seed 42 used 611 distinct Seli profiles (at most 13 uses each) and 434 Lin target rows (at most 47 uses each) on 991 simulated hosts.

### Disk use

Use `RUN = False` or the CLI to estimate disk use before starting. The preview assumes one saved host per qualifying flare. The 1% benchmarks give rounded storage planning scales of 400,000 conditional or 1.62 million class-wide passes per full season. These scale linearly with fraction, seasons and activity. Changes to noise, templates, energy range or activity can change the actual yield. These estimates never set the number drawn or the alert threshold.

```bash
roman-flares simulate --season-fraction 0.01 --seasons 1 --format parquet --max-disk-gb 10 --dry-run
```

Approximate final photometry allowances in decimal MB for **100 retained hosts** are shown below. Compression, FITS padding and metadata affect actual sizes.

| Format | One season | Six seasons |
| --- | ---: | ---: |
| Parquet | 25 | 151 |
| FITS | 47 | 282 |
| Both | 80 | 478 |

Allow about 7.5 MB per 100 one-season hosts for staging including event metadata, plus truth tables and the shared cache. The default source needs no growing pixel cache. For optional audits and legacy pixel runs, the pixel cache evicts older downloads after each batch above the smaller of 2 GB and 20% of `--max-disk-gb`. Compressed snippets remain for reuse.

The preview's `planning_budget_gb` already includes 20% headroom. It counts the cache plus simultaneous staging and export. The export reserve covers the final photometry, so do not add the photometry allowance again. For 1% of a single season and a fresh 185 MB cache, the conditional planning budgets are about 2.1 GB for Parquet, 3.4 GB for FITS and 4.8 GB for both. Class-wide budgets are 7.3, 12.7 and 18.2 GB respectively. Previous downloads in your cache increase these numbers.

The disk check includes the current run and cache. It checks free space, leaves 20% headroom within the requested budget (default 50 GB), and reserves space for export at checkpoints. Downloads and writes between checks may temporarily go over budget. This is a periodic estimate. Setup, other run directories and unrelated files on the volume need separate space. Inspect `output_bytes` and `cache_bytes` in the summary or use `du -sh` for actual usage. Use `--workers` for concurrent pixel checks (default 2) and `--checkpoint` for simulation checkpoint intervals. Use `--max-hosts` to bound the number of hosts with events processed before pausing.

### Resuming after a disk stop

Keep `checkpoint.json`, `staging/` and the original cache. The notebook uses `MAX_DISK_GB = 10` by default, with an 8 GB working limit. The disk check can stop the run while the filesystem still has free space. Check your actual account quota before adjusting the budget. Use the original `OUT` and `CACHE` paths and restart the kernel after updating ispy.

```python
import json
from dataclasses import replace
from ispy.seasons import Settings, estimate, simulate

saved = json.loads((OUT / "checkpoint.json").read_text())
saved["config"].setdefault("sampling", "class")
saved["config"].setdefault("source", "tess")
settings = Settings(**saved["config"])
print(settings, saved["processed"], saved["retained"])
# Optional if the original request was "both" and export has not started
# settings = replace(settings, format="parquet")
print(estimate(settings, cache=CACHE))
```

If the planned size fits the available quota and budget, resume with `report = simulate(settings, OUT, CACHE, resume=True, max_disk_gb=10)` or rerun the notebook with the same settings. A checkpoint that has only staging and no exported files can switch from `both` to `parquet` or `fits`. The new output choice persists in the checkpoint. Changing the target count or fraction requires a fresh run.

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

For both models, multiply each class normalization by the fraction of all usable Lin events of that class in the selected energy range, then by `--activity`. The default `--log-min 32 --log-max 36` uses log10 TESS energy in erg, with the upper endpoint excluded. Scale by the observing time in years to obtain the Poisson mean. All temperatures within a class have the same mean. Lin's flaring-host table does not include the full exposure of stars with zero detections. The empirical model retains TESS selection effects and assumes independent flares without activity scatter.

The parser joins [Table 9](https://content.cld.iop.org/journals/1538-3881/168/6/234/revision1/ajad7956t9_mrt.txt) to [Table 10](https://content.cld.iop.org/journals/1538-3881/168/6/234/revision1/ajad7956t10_mrt.txt) on TIC ID. It applies approximate Gaia color and absolute-magnitude cuts in `reference.lin`, requires finite positive energies and ordered start, peak and end times. The resulting M/K/G donor pools contain 150,879 / 47,754 / 33,903 rows before vetting. These are pipeline counts, which differ from the paper's sample totals. The class boundaries in BP−RP are 0.63, 1.0, 1.95 and 5.3 from G through M.

### Matching energy and duration to a host

The default `sampling="conditional"` for Seli builds small in-memory indices from the existing cache at startup. It joins the Lin rows to Table 10 by TIC. Following [Lin Eq. 15](https://arxiv.org/pdf/2409.02540#page=13), the host's quiescent TESS luminosity in erg/s is `4π d² × 4.03e-6 × 10^(-0.4 Tmag)` with distance in cm. For each grid point we keep host stars of the same class within **200 K** and within a **factor of two** in TESS luminosity. Missing temperatures, invalid photometry and local ambiguous or rejected events are excluded. A row may belong to more than one grid point. These tolerances are modeling choices. Pool sizes, tolerances and a digest of the selected row IDs are recorded in `reference.conditioning`.

Each flare draws a single eligible Lin row uniformly with replacement. Its calibrated TESS energy and observed start-to-end duration stay together. Lin rows without a Seli match remain eligible. This avoids assigning the brightest early-M flares indiscriminately to faint late-M hosts. It can undersample rare energies when the pool is small. At 3,000 K the default pool without local vetoes contains 3,028 events, only 17 at or above 10³⁴ erg and none at or above 10³⁵ erg. Those counts give the empirical support of the model, not physical upper limits.

An empty pool counts as `unsupported` with a null energy and missing duration. The code never silently widens the host criteria. The event rate and conditional pool both use the configured energy interval. For a high-energy subset of a reference population, filter a run at the original bounds. Changing the bounds renormalizes the class rate and each host pool separately and can change the subtype mix.

To reproduce the previous sampling law use `--sampling class` or `Settings(..., sampling="class")`. This draws class-wide empirical 0.1 dex energy bins with the differential slopes 1.93, 1.79 and 1.76 for M, K and G only within each bin. It samples a Lin duration in that class and bin for Seli. TESS pixel runs always use the class-wide model and retain the pixel snippet's duration. A checkpoint cannot switch between sampling models.

### Default empirical profiles

We use the [Seli et al. flare catalog and shapes](https://zenodo.org/records/14179313) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Please cite [Seli et al.](https://arxiv.org/abs/2412.12989), Lin and Wilson when using these simulations. The following transformations apply to the Seli data.

1. Join 121,895 visually vetted profiles to usable Lin rows by TIC and peak BTJD within 120 s. Each side must have exactly one candidate. In the default energy interval, 70,301 pairs meet this criterion.
2. Restore seconds from the original scaled times using the Seli half-maximum width in minutes. Crop about the Seli peak to the donor's Lin start and end. Reject inconsistent arrays, missing peak samples, fewer than three samples, gaps over 181 s, edges missing by over 125 s or no positive signal. Smooth with a 0.7-cadence Gaussian, clip negative flux excesses and add 60 s zero-ended tapers. The resulting library has **69,431 profiles** in the default energy interval before local vetoes. Totals in `seli.json` cover all energies.

| Lin stellar class | Usable profiles | Long enough at native duration for four visits at some phase |
| --- | ---: | ---: |
| M | 48,421 | 7,917 |
| K | 15,256 | 2,870 |
| G | 5,754 | 1,132 |

3. Draw the target energy and duration from Lin as described above. The Seli match rate never weights those draws.
4. Select uniformly with replacement among eligible profiles in the same class, within 0.1 dex in **both** Lin energy and duration. If empty, widen both tolerances to a factor of two and flag the wider match. Hold the stellar class fixed. If no match exists, count the event as `unsupported` and inject no flux. There is no per-bin cap.
5. Stretch the donor time axis about peak to match the target duration, keeping the two 60 s tapers fixed. Normalize the area after stretching. The native-duration counts above ignore time scaling, phase, color visits and S/N. A qualifying profile can come from outside this native-duration subset.

Visual inspection and profile extraction in [Seli et al. §2](https://arxiv.org/pdf/2412.12989#page=4) can preferentially remove complex flares. Matching the Lin duration distribution helps preserve long events but cannot restore missing morphologies. Residual moving-object and neighbor contamination is uncalibrated. Existing local rejections and ambiguities exclude donors. An unexamined shape can be used and has a null `vetting_version`. The simulator never assigns it a clean classification. Consider splitting by donor ID or TIC to avoid leakage in downstream analyses.

### Optional pixel audit

The sample is drawn without replacement from the matched library before applying local verdicts. Existing decisions count toward the sample and need no network recheck. A sample size of 300–500 is a starting point. Use a large enough sample for the desired statistical precision.

```bash
roman-flares audit --count 300 --strategy random --seed 42 --output audits/random-42.csv
roman-flares audit --count 300 --strategy stratified --seed 43 --output audits/stratified-43.csv
roman-flares audit --count 100 --strategy risk --seed 44 --output audits/risk-44.csv
```

- **Random** samples profiles uniformly. This estimates label frequencies among library profiles. A separate weighting is needed to describe the injected or qualifying population.
- **Stratified** cycles through groups defined by class, energy decade and Lin duration with breaks at 36, 60 and 120 minutes. This improves coverage of sparse groups.
- **Risk** alternates the most symmetric profiles by integrated excess before and after peak with the most energetic donors. It is a diagnostic for suspicious events. Neither targeted strategy is representative of overall contamination.

Audits can take hours. The CSV records the donor ID, Seli row, selection variables, cached status, verdict and reason. Keep `ambiguous` and `unresolved` separate from clean or confirmed contamination. Service failures stay unresolved and never enter the public index. Retry the same seed and strategy with a new output filename to reuse completed checks. Different strategies can overlap. Run audits between simulations, since changes in donor eligibility or revision invalidate a checkpoint.

### Pixel checks and legacy mode

To use the earlier, slower pixel-only generator, specify `--source tess` on setup, warmup and simulation. The default legacy pool samples up to 16 candidates per 0.1 dex and class, including an energy margin. Set `--pool-seed` to reuse the pool across population seeds. It selects only pixel-vetted clean events in the same class, tries 0.1 dex in energy then a factor of two, and preserves the native duration.

```bash
roman-flares warmup --source tess --status-only
roman-flares warmup --source tess --limit 32 --workers 4 --max-disk-gb 10
```

The following checks apply to audits and the legacy source.

A sector index in `sectors.csv` uses filename patterns from the [MAST SPOC download scripts](https://archive.stsci.edu/tess/bulk_downloads/bulk_downloads_ffi-tp-lc-dv.html) for sectors 1–72. The code first reuses any local file. Otherwise it requests FITS headers, a time window and the aperture via HTTP byte ranges from the [public AWS TESS mirror](https://registry.opendata.aws/tess/). It checks the TIC, sector and actual timestamp coverage. If a slice cannot be verified, the code falls back to the full MAST file and then a Lightkurve archive search. It extracts quality-filtered two-minute aperture photometry, fits a local linear baseline on both sides of the event, smooths with a 0.7-cadence Gaussian, clips negative excesses and tapers to zero at the edges.

The local pixel test runs first. A weak, ambiguous or off-target signal that would be rejected regardless of the ephemeris needs no SkyBoT lookup. For each possible clean donor and each moving centroid that needs identification, the code removes the TESS barycentric correction and queries [SkyBoT](https://ssp.imcce.fr/webservices/skybot/howto/conesearch/) for observer C57 at intervals of at most an hour. Linear tracks are compared to the pipeline aperture with a 1.5 pixel margin plus position uncertainty. Pointing-corrected difference-image centroids are fit with constant and linear models. The motion score uses the weighted improvement in squared residuals. A score of at least 5 and displacement of at least 0.75 pixels flags motion. An offset over one pixel flags a neighbor. Marginal motion, a nearby predicted track, weak centroids or incomplete coverage can make a result ambiguous. Only the legacy generator requires a clean pixel verdict for every donor. These cuts are heuristics. They have no measured contamination or completeness calibration. For a persistent SkyBoT coverage failure, legacy generation defers that donor. If no alternate is available it can stop at a recoverable host boundary. Resume the run when coverage returns.

### Conversion to Roman

Each class samples uniformly from a coarse dwarf temperature and radius sequence in `reference.py`. Use the packaged SPHINX models through 4000 K and solar-metallicity Castelli–Kurucz spectra at log g = 4.5 for warmer hosts. Solve for distance at the drawn F146 with E(B−V) = 0.3 per kpc capped at 6, using the ispy extinction law with R_V = 2.1. Compute the host's unextinguished TESS luminosity with the Lin TESS zero point. Scale the observed template to unit area in seconds, multiply by E_TESS/L_TESS, then convert the flare-to-star contrast using ispy's 9000 K blackbody and the reddened F146 responses. This preserves the sampled TESS equivalent duration before color conversion. The selected empirical shape sets the relative rise and decay times.

### Visits and screen

Each idealized season starts at JD 2461447.76 plus a multiple of 365.25/2 days (multipliers 0, 1, 2, 7, 8, 9). A 70.7 day window has 8,385 slots spaced by 12.1418 minutes. Slots 2 and 19 of each zero-based 34-slot cycle are F213 and F087. The 7,891 remaining visits are F146. Exposure integration uses 55 s to approximate the Wilson noise model. The calendar is idealized.

Peaks are uniform in the selected windows. Fluxes from simultaneous events add. Require four consecutive measured F146 excesses of at least three times the quiescent rms within a flare's support. Color visits, invalid samples and seasonal gaps break runs. Coincident flares can help one another pass and are flagged. Noise is drawn in blocks so the screening values are exactly the ones in the exported series. This screen does not run a recovery pipeline or create negative controls.

## Shared classifications

The separate [classifications branch](https://github.com/ernewton/ispy/tree/classifications) holds append-only CSV batches with a checksum in each filename. Keys such as `lin24-3` are one-based data-row numbers in the pinned Table 9 release. Git stores IDs, sector, peak time, decision, motion score, SkyBoT match, reason, revision and timestamp. No pixel files, snippets or simulated light curves are shared.

The default simulator reads a frozen snapshot of the local SQLite index and records the eligible ID and revision digest. Run `roman-flares sync` once to refresh that index from GitHub if desired. A new cache with no sync has no pixel verdicts. The optional audit and legacy pixel generator fetch the branch on startup, sync after 100 new records or ten minutes at sync points, and flush on shutdown. A clean label with no local snippet still requires photometry extraction for the legacy generator only.

For a writable public catalog configure an HTTPS Git credential helper, for example with `gh auth login` and `gh auth setup-git`. Avoid embedding a token in a URL. If a push fails the local records remain pending. Read-only users can reuse the shared cache. The code retries racing pushes without force. Conflicting labels at the same revision are withheld locally for review.

```bash
roman-flares sync
# Only after deliberate review, to check a specific event again and append a revision
roman-flares revet --flare-id lin24-3
```

Add `--no-sync` to an audit or legacy simulation for local-only Git behavior. New records then stay pending and a later sync can publish them. For a separate catalog set `ISPY_CATALOG_REMOTE` to another repository with a classifications branch and use a **separate cache directory**. Seeded draws depend on the available donor labels. Save the manifest, summary and event revisions, and preserve a copy of the cache when reproducing an exact study.

## Output and handoff

| Path | Contents |
| --- | --- |
| `fl.parquet` | One row per visit, with name, JD, mag, mag_error and filter. Magnitudes and errors are NaN on color visits and nonpositive fluxes. |
| `meta.parquet` | Name, filename and vartype = fl. This reveals the class. |
| `fits/FL_*.fits` | F146 only. Normalized flux bsf = F/F0 and dia_flux = bsf − 1, with errors in the same units. Negative fluxes are preserved. Unavailable x, y, gain and color fields use −999. |
| `truth/stars.parquet` | Retained hosts, temperatures in K, radii in solar units, distances in pc, extinction, luminosities in erg/s, noise and conversion factors. |
| `truth/events.parquet` | Modeled events on retained hosts including subthreshold companions. The Lin row supplying energy and duration is identified by `target_flare_id`, `target_tic`, `target_temperature` (K) and `target_L_TESS` (erg/s), null in class mode. The shape has a separate `flare_id`, `donor_tic`, one-based Seli row, peak offset, width and optional audit revision. Includes energies, durations, time scaling, overlap and measured and noiseless run lengths. |
| `truth/donor_reuse.parquet` | Counts per Lin flare ID for all events on retained hosts and the qualifying subset. |
| `truth/selection.parquet` | Counts across **all** draws by class, 1 mag bin, 0.1 dex bin, duration in minutes and outcome. |
| `summary.json`, `manifest.json`, `checkpoint.json` | Counts, resources, configuration, reference digests, software versions and resume state. |

Photometry follows the column layouts of [RGES-PIT FalsePositives](https://huggingface.co/datasets/RGES-PIT/FalsePositives) and the [light curve FITS definition](https://github.com/rges-pit/lightcurve_format_definition). FITS fluxes are relative, without detector ADU calibration. Provide only the requested photometry and appropriate metadata to the recovery team.

For every completed run, `intrinsic = qualified + overflow + unsupported + undetectable`, where `undetectable = coverage + below_threshold`. The selection table preserves the full denominator without writing individual failed light curves. `retained` counts stars. For offline regression tests install pytest and run `python -m pytest tests/test_seasons.py tests/test_seli.py -q`.
