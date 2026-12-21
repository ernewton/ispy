"""Draw a thinned host population and render qualifying hosts. No recovery model."""

import json
import math
import time as wall
from dataclasses import asdict, dataclass
from importlib.metadata import version
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

from .catalog import REMOTE, Catalog
from .library import Library
from .model import (
    COUNTS,
    DAYS,
    KINDS,
    MAGS,
    STARTS,
    STEP,
    integrate,
    noise,
    schedule,
    select,
    support,
)
from .output import (
    BUFFER_BYTES,
    WORKING_FRACTION,
    budget,
    export,
    export_reserve,
    save_json,
    size,
)
from .reference import DATA, SEQUENCE, checksum
from .seli import ProfileLibrary, load_profiles

# Approximate annual rates at the observed low-energy plateaus of Lin Fig 18.
# Not derived from the flaring-host count! Include all surveyed stars.
PLATEAUS = np.array([12.0, 3.2, 1.0])
SLOPES = np.array([1.93, 1.79, 1.76])


@dataclass(frozen=True)
class Settings:
    n_flares: int = None
    season_fraction: float = None
    seasons: int = 1
    seed: int = 42
    format: str = "both"
    log_min: float = 32.0
    log_max: float = 36.0
    activity: float = 1.0
    isolated: bool = False
    templates_per_bin: int = 16
    pool_seed: int = None
    source: str = "seli"
    sampling: str = None

    @property
    def donor_seed(self):
        return self.seed if self.pool_seed is None else self.pool_seed

    def __post_init__(self):
        if any(
            type(value) is not int
            for value in (self.seasons, self.seed, self.templates_per_bin)
        ) or (self.n_flares is not None and type(self.n_flares) is not int):
            raise ValueError("Counts and seed must be integers")
        if self.source not in ("seli", "tess"):
            raise ValueError("Expected source 'seli' or 'tess'")
        if self.sampling is None:
            object.__setattr__(
                self, "sampling", "conditional" if self.source == "seli" else "class"
            )
        if self.sampling not in ("conditional", "class"):
            raise ValueError("Expected sampling 'conditional' or 'class'")
        if self.sampling == "conditional" and self.source != "seli":
            raise ValueError("Conditional sampling requires source='seli'.")
        if self.source == "seli" and (
            self.pool_seed is not None or self.templates_per_bin != 16
        ):
            raise ValueError("Pool seeds and caps apply only to source='tess'.")
        if type(self.donor_seed) is not int or self.donor_seed < 0:
            raise ValueError("pool_seed must be a nonnegative integer")
        if (self.n_flares is None) == (self.season_fraction is None):
            raise ValueError("Specify exactly one of n_flares or season_fraction")
        if self.n_flares is not None and self.n_flares < 1:
            raise ValueError("n_flares must be positive")
        if self.season_fraction is not None and not 0 < self.season_fraction <= 1:
            raise ValueError("season_fraction must lie in (0,1]")
        if self.seasons not in (1, 6) or self.format not in ("parquet", "fits", "both"):
            raise ValueError("Invalid season count or format")
        if not (
            0 < self.activity < 1e4
            and self.seed >= 0
            and self.templates_per_bin > 0
            and 28 <= self.log_min < self.log_max <= 39
        ):
            raise ValueError("Invalid activity, seed, template pool or energy limits")


class Population:
    def __init__(self, settings, rows, spectra):
        self.settings, self.spectra = settings, spectra
        self.bins = []
        rates = []
        # Empirical dN in log-energy bins; use the fitted Lin slopes *within* bins.
        edges = np.unique(
            np.r_[
                settings.log_min,
                np.arange(
                    math.floor(10 * settings.log_min) + 1,
                    math.ceil(10 * settings.log_max),
                )
                / 10,
                settings.log_max,
            ]
        )
        for i, k in enumerate(KINDS):
            energy = rows[k][:, 4]
            hist = np.diff(np.searchsorted(energy, edges))
            if not hist.sum():
                raise ValueError(f"No Lin support for {k} in this energy interval")
            self.bins.append((edges, hist.cumsum() / hist.sum()))
            rates.append(PLATEAUS[i] * hist.sum() / len(energy))
        self.rates = np.array(rates) * settings.activity
        self.mu = self.rates * DAYS * settings.seasons / 365.25
        self.active = -np.expm1(-self.mu)
        self.weights = COUNTS * self.active[:, None]
        self.probability = self.weights.sum() / COUNTS.sum()
        self.cdf = self.weights.ravel().cumsum() / self.weights.sum()

    def count(self, rng, i):
        # Zero-truncated Poisson. Avoid repeatedly evaluating the inverse CDF
        # when rejection sampling needs only a few inexpensive Poisson draws.
        if self.active[i] >= 0.1:
            n = 0
            while n == 0:
                n = rng.poisson(self.mu[i])
        else:
            from scipy.stats import poisson

            n = max(
                1,
                int(
                    poisson.isf(max(1e-150, rng.random()) * self.active[i], self.mu[i])
                ),
            )
        return n

    def draw(self, rng, i):
        """Original class-wide energy law for comparisons and pixel runs."""
        n = self.count(rng, i)
        edges, cdf = self.bins[i]
        j = np.searchsorted(cdf, rng.random(n), side="right")
        slope = 1 - SLOPES[i]
        # Invert the truncated differential law dN/dE ~ E^-alpha.
        return (
            edges[j]
            + np.log10(
                1 + rng.random(n) * (10 ** (slope * (edges[j + 1] - edges[j])) - 1)
            )
            / slope
        )

    def star(self, rng, i, j):
        k = KINDS[i]
        mag = MAGS[j] + rng.random() * 0.1
        options = [(t, r) for kind, t, r in SEQUENCE if kind == k]
        t, r = options[rng.integers(len(options))]
        eb, abs_mag, color, lum = self.spectra[str(t)].T

        def dust(pc):
            return min(0.0003 * pc, 6.0)

        def residual(pc):
            return np.interp(dust(pc), eb, abs_mag) + 5 * np.log10(pc / 10) - mag

        pc = brentq(residual, 0.1, 1e6)
        return dict(
            kind=k,
            F146=float(mag),
            temperature=t,
            radius=r,
            ebv=dust(pc),
            distance_pc=pc,
            L_TESS=float(lum[0]),
            color_factor=float(np.interp(dust(pc), eb, color)),
            sigma=float(noise(mag, self.settings.isolated)),
            extrapolated=bool(mag > 21 and not self.settings.isolated),
        )

    def fraction_plan(self):
        rng = np.random.default_rng([self.settings.seed, 1])
        # The first binomial thins whole stars. The second skips zero-event hosts exactly.
        all_hosts = rng.binomial(COUNTS, self.settings.season_fraction)
        nonempty = rng.binomial(all_hosts, self.active[:, None])
        return int(all_hosts.sum()), nonempty.ravel().cumsum().tolist()


def history(pop, library, rng, i, j, time, filters):
    star = pop.star(rng, i, j)
    targets = None
    if pop.settings.sampling == "conditional":
        n = pop.count(rng, i)
        pool = library.pools[star["temperature"]]
        if not len(pool):
            return star, [], [(None, None, "unsupported")] * n, None
        # One row supplies both the calibrated energy and the Lin time span.
        targets = library.targets[star["kind"]][pool[rng.integers(len(pool), size=n)]]
        energies = targets[:, 4]
    else:
        energies = pop.draw(rng, i)
    events, windows, reasons = [], [], []
    pieces = []
    for index, e in enumerate(energies):
        peak = float(rng.choice(STARTS[: pop.settings.seasons]) + rng.uniform(0, DAYS))
        if pop.settings.source == "seli":
            if targets is None:
                duration = library.duration(star["kind"], e, rng)
            else:
                target = targets[index]
                duration = float((target[7] - target[5]) * 86400)
            item = library.choose(star["kind"], e, duration, rng)
            if item is None:
                reasons.append((float(e), duration + 120, "unsupported"))
                continue
            row, (t, y), meta = item
            if targets is not None:
                tic = int(target[1])
                temp, lum = library.hosts[tic]
                meta.update(
                    target_flare_id=f"lin24-{int(target[0])}",
                    target_tic=tic,
                    target_temperature=temp,
                    target_L_TESS=lum,
                )
        else:
            item = library.choose(star["kind"], e, rng)
            if item is None:
                reasons.append((float(e), None, "unsupported"))
                continue
            row, (t, y) = item
            meta = dict(wider_match=bool(abs(e - row[4]) > 0.1))
        idx = support(time, filters, peak, -t[0], t[-1])
        events.append(
            dict(
                flare_id=f"lin24-{int(row[0])}",
                vetting_version=library.versions[f"lin24-{int(row[0])}"],
                peak_jd=peak,
                log_energy=float(e),
                donor_log_energy=float(row[4]),
                donor_tic=int(row[1]),
                source=pop.settings.source,
                **meta,
                duration_s=float(t[-1] - t[0]),
            )
        )
        windows.append(idx)
        pieces.append((idx, t, y, peak, e))
    # Use one shared noise stream and add all flare excesses in flux before screening.
    if any(len(w) >= 4 for w in windows):
        signal = np.zeros(len(time))
        for idx, t, y, peak, e in pieces:
            ed = 10**e / star["L_TESS"]
            signal[idx] += (
                star["color_factor"] * ed * integrate(t, y, (time[idx] - peak) * 86400)
            )
        runs, curve = select(
            time, filters, signal, windows, star["sigma"], int(rng.integers(2**63))
        )
    else:
        runs, curve = [(0, 0)] * len(events), None
    for n, (ev, (length, model), idx) in enumerate(zip(events, runs, windows)):
        possible = len(idx) >= 4 and np.any(
            (idx[3:] - idx[:-3] == 3) & (time[idx[3:]] - time[idx[:-3]] < 3.5 * STEP)
        )
        ev.update(
            longest_run=length,
            noiseless_run=model,
            qualifies=length >= 4,
            overlap=any(
                idx.size > 0
                and other.size > 0
                and idx[0] <= other[-1]
                and other[0] <= idx[-1]
                for m, other in enumerate(windows)
                if m != n
            ),
        )
        result = (
            "qualified"
            if length >= 4
            else ("below_threshold" if possible else "coverage")
        )
        reasons.append((ev["log_energy"], ev["duration_s"], result))
    return star, events, reasons, curve


def tally(state, star, reasons, overflow):
    for e, seconds, result in reasons:
        if overflow and result == "qualified":
            result = "overflow"
        state[result] += 1
        if "by_temperature" in state:
            counts = state["by_temperature"].setdefault(str(star["temperature"]), {})
            counts[result] = counts.get(result, 0) + 1
        duration = (
            "missing"
            if seconds is None
            else ["<36", "36-60", "60-120", "120+"][
                int(np.searchsorted([36, 60, 120], seconds / 60, side="right"))
            ]
        )
        energy = "missing" if e is None else math.floor(e * 10) / 10
        key = f"{star['kind']}/{int(star['F146'])}/{energy}/{duration}/{result}"
        counts = state["selection"]
        counts[key] = counts.get(key, 0) + 1


def summary(state):
    result = {k: v for k, v in state.items() if k not in ("selection", "schedule")}
    result["intrinsic"] = sum(
        result[k]
        for k in ("qualified", "overflow", "unsupported", "below_threshold", "coverage")
    )
    result["undetectable"] = result["coverage"] + result["below_threshold"]
    result["projected_per_season"] = (
        (result["qualified"] + result["overflow"])
        * int(COUNTS.sum())
        / max(1, result["stars_sampled"])
        / result["config"]["seasons"]
    )
    result["by_class"] = {k: {"17-21": {}, "21-25": {}} for k in KINDS}
    for key, count in state["selection"].items():
        k, m, _, _, category = key.split("/")
        d = result["by_class"][k]["17-21" if int(m) < 21 else "21-25"]
        d[category] = d.get(category, 0) + count
    return result


# Storage only. Seed 42 with no local vetoes produced 3,896 conditional
# and 16,148 class-wide passes in the same 1% single-season population.
REFERENCE_PASSES = {"conditional": 400_000, "class": 1_620_000}


def estimate(s, *, cache=None):
    """Plan for a fresh run, including simultaneous staging and export.

    Fractional estimates are a planning scale, never a limit on the draw.
    Do not extrapolate from a partial fraction, which is ordered by class
    and magnitude. The runtime guard uses actual retained counts instead.
    """
    n = s.n_flares or math.ceil(
        REFERENCE_PASSES[s.sampling] * s.season_fraction * s.seasons * s.activity
    )
    time, filters = schedule(s.seasons)
    visits = len(time)
    # A staged host stores one float64 per F146 visit and a variable
    # amount of JSON metadata for the star and all its flares.
    per_stage = 8 * int(np.count_nonzero(filters == "F146")) + 12_000 * s.seasons
    reference = 185_000_000 if s.source == "seli" else 50_000_000
    cache_bytes = reference
    if cache is not None:
        root = Path(cache).expanduser()
        cache_bytes = size(root) + max(0, reference - size(root / "reference"))
    reserve = export_reserve(visits, s.format, n + 1) + BUFFER_BYTES
    peak = cache_bytes + per_stage * n + reserve
    note = "Allows one saved light curve per qualifying flare."
    if s.season_fraction is not None:
        note += (
            f" Fractional planning estimate from the {s.sampling} one-season Lin-Seli "
            "model, scaled linearly by fraction, seasons and activity. "
            "The actual yield can differ, especially with other model settings."
        )
    return {
        "reference_curves": n,
        "reference_only": s.n_flares is None,
        "storage_allowance_gb": n
        * visits
        * {"parquet": 30, "fits": 56, "both": 95}[s.format]
        / 1e9,
        "cache_allowance_gb": cache_bytes / 1e9,
        "staging_allowance_gb": per_stage * n / 1e9,
        "export_reserve_gb": reserve / 1e9,
        "peak_allowance_gb": peak / 1e9,
        "planning_budget_gb": peak / WORKING_FRACTION / 1e9,
        "note": note,
    }


def simulate(
    settings,
    output,
    cache,
    *,
    resume=False,
    workers=2,
    max_disk_gb=50.0,
    remote=REMOTE,
    max_hosts=1_000_000_000,
    checkpoint=2500,
):
    """Generate a run. Transient archive failures stop at a recoverable host boundary."""
    out, cache = Path(output).resolve(), Path(cache).resolve()
    if out == cache or out in cache.parents:
        raise ValueError("Use separate run and cache directories")
    if workers < 1 or checkpoint < 1 or max_hosts < 1 or not 0 < max_disk_gb < 1e6:
        raise ValueError("Invalid resource limits")
    ref = cache / "reference"
    reference = json.loads((ref / "reference.json").read_text())
    for key in ("spectra.npz", "templates.npz"):
        if checksum(ref / key) != reference["sha256"][key]:
            raise ValueError(f"Changed {key}. Rerun setup.")
    for key, digest in reference["wilson"].items():
        if checksum(DATA / key) != digest:
            raise ValueError("Wilson references changed. Rerun setup.")
    with np.load(ref / "templates.npz") as f:
        rows = dict(f)
    with np.load(ref / "spectra.npz") as f:
        pop = Population(settings, rows, dict(f))
    check = out / "checkpoint.json"
    if resume:
        state = json.loads(check.read_text())
        state["config"].setdefault("pool_seed", None)
        state["config"].setdefault("source", "tess")
        state["config"].setdefault("sampling", "class")
        if state["config"]["source"] != settings.source:
            raise ValueError(
                "Cannot mix profile sources. Use a new output directory, or resume the previous run with source="
                + state["config"]["source"]
            )
        if state["config"]["sampling"] != settings.sampling:
            raise ValueError(
                "Cannot mix sampling models. Choose a new output directory or resume with sampling="
                + state["config"]["sampling"]
            )
    local = settings.source == "seli"
    catalog = Catalog(cache, None if local else remote)
    if local:
        info, bank = load_profiles(ref, reference)
        library = ProfileLibrary(rows, bank, settings, catalog)
        reference = dict(reference, seli=info, donors=library.snapshot)
        if settings.sampling == "conditional":
            reference["conditioning"] = library.condition(
                ref / "lin10.txt", pop.spectra
            )
        if settings.n_flares and not library.can_span_four:
            raise ValueError(
                "No available Seli profiles can span four visits for this energy interval."
            )
    out.mkdir(parents=True, exist_ok=True)
    if resume:
        # Before export, all staged histories are independent of the
        # requested photometry files. A smaller export can reuse them.
        if (
            state["config"]["format"] == "both"
            and settings.format in ("parquet", "fits")
            and (out / "staging").is_dir()
            and not any(
                (out / name).exists()
                for name in (
                    "truth",
                    "fits",
                    "fl.partial",
                    "fl.parquet",
                    "meta.parquet",
                    "COMPLETE",
                )
            )
        ):
            state["config"]["format"] = settings.format
        if state["config"] != asdict(settings) or state["reference"] != reference:
            raise ValueError(
                "Resume requires identical settings and reference files. "
                "Only a staged run with no export can switch from both formats to one."
            )
        if (out / "COMPLETE").exists():
            return json.loads((out / "summary.json").read_text())
    else:
        if any(out.iterdir()):
            raise FileExistsError(
                f"{out} is not empty. Use --resume or choose another directory."
            )
        total, plan = pop.fraction_plan() if settings.season_fraction else (0, None)
        state = dict(
            config=asdict(settings),
            reference=reference,
            stars_sampled=total,
            schedule=plan,
            processed=0,
            retained=0,
            qualified=0,
            overflow=0,
            unsupported=0,
            coverage=0,
            below_threshold=0,
            selection={},
            annual_rates=pop.rates.tolist(),
            by_temperature={},
        )
    stage = out / "staging"
    stage.mkdir(exist_ok=True)
    time, filters = schedule(settings.seasons)
    limit = max_disk_gb * 1e9
    initial_commit = catalog.sync(force=True)
    state.setdefault("catalog_commit", initial_commit)
    if not local:
        library = Library(
            cache,
            rows,
            catalog,
            settings.donor_seed,
            workers,
            settings.templates_per_bin,
            limit=int(min(limit * 0.2, 2e9)),
        )
    plan = state["schedule"]

    started = wall.monotonic()
    initial_passes = state["qualified"]
    initial_hosts = state["processed"]
    last_message = None

    def save(force=False):
        nonlocal last_message
        save_json(check, state)
        elapsed = wall.monotonic() - started
        if not force and last_message is not None and elapsed - last_message < 60:
            return
        last_message = elapsed
        passed = state["qualified"] - initial_passes
        rate = f"{elapsed / passed:.2f} s/pass" if passed else "no new passes yet"
        progress = f"{state['processed']:,}"
        if plan is not None:
            progress += f" of {plan[-1]:,} (ordered by class and magnitude)"
        print(
            f"Hosts with events: {progress}, qualifying flares: {state['qualified']:,}, "
            f"saved hosts: {state['retained']:,}. Session: {rate}, "
            f"{library.wait_seconds:.1f}s waiting for donors.",
            flush=True,
        )

    try:
        save()
        last = wall.monotonic()
        last_scan = 0
        tracked = None
        scanned_requests = -1
        staged_bytes = 0
        last_staged_check = 0
        while (
            state["qualified"] < settings.n_flares
            if plan is None
            else state["processed"] < plan[-1]
        ):
            n = state["processed"]
            if n >= max_hosts:
                raise RuntimeError(
                    "Active host limit reached. Increase --max-hosts and --resume."
                )
            now = wall.monotonic()
            periodic = (n and n % checkpoint == 0) or now - last >= 600
            if periodic:
                save()
                catalog.sync()
                last = now
            # Avoid repeatedly walking thousands of mostly unchanged files on
            # a network volume. Account for each new staged file immediately.
            if (
                tracked is None
                or periodic
                or library.requests - scanned_requests >= 16
                or staged_bytes - last_staged_check >= 32_000_000
            ):
                if (
                    tracked is None
                    or scanned_requests != library.requests
                    or now - last_scan >= 600
                ):
                    tracked = None
                    staged_bytes = 0
                    last_scan = now
                    scanned_requests = library.requests
                last_staged_check = staged_bytes
                usage = budget(
                    out,
                    cache,
                    limit,
                    export_reserve(len(time), settings.format, state["retained"] + 1)
                    + BUFFER_BYTES,
                    tracked=None if tracked is None else tracked + staged_bytes,
                )
                if tracked is None:
                    tracked = usage
            rng = np.random.default_rng([settings.seed, 2, n])
            if plan is None:
                cell = np.searchsorted(pop.cdf, rng.random(), side="right")
                represented = int(rng.geometric(pop.probability))
            else:
                cell = np.searchsorted(plan, n, side="right")
                represented = 0
            i, j = divmod(int(cell), len(MAGS))
            star, events, reasons, curve = history(
                pop, library, rng, i, j, time, filters
            )
            count = sum(e["qualifies"] for e in events)
            overflow = plan is None and count + state["qualified"] > settings.n_flares
            if count and not overflow:
                # A star is atomic. Never truncate additional flares on a retained host.
                path = stage / f"FL_{state['retained'] + 1:09d}.npz"
                np.savez(path, info=json.dumps((star, events)), excess=curve)
                staged_bytes += path.stat().st_size
                state["retained"] += 1
            tally(state, star, reasons, overflow)
            state["stars_sampled"] += represented
            state["processed"] += 1
    finally:
        save(force=True)
        library.close()
    selection_time = wall.monotonic() - started
    budget(
        out, cache, limit, export_reserve(len(time), settings.format, state["retained"])
    )
    reuse = export(out, state, time, filters, settings.format)
    report = summary(state)
    session_passes = state["qualified"] - initial_passes
    elapsed = wall.monotonic() - started
    report.update(
        donor_reuse=reuse,
        session=dict(
            active_hosts=state["processed"] - initial_hosts,
            qualified=session_passes,
            selection_seconds=selection_time,
            donor_wait_seconds=library.wait_seconds,
            donor_fetches=library.requests,
            export_seconds=elapsed - selection_time,
            seconds_per_qualified=elapsed / session_passes if session_passes else None,
        ),
        skybot_unavailable_donors=len(library.unavailable),
        final_catalog_commit=catalog.head,
        cache_hits=catalog.hits,
        pending_classifications=catalog.pending(),
        output_bytes=size(out) - size(stage),
        cache_bytes=size(cache),
    )
    save_json(out / "summary.json", report)
    save_json(
        out / "manifest.json",
        dict(
            settings=asdict(settings),
            reference=reference,
            final_catalog_commit=catalog.head,
            packages={
                p: version(p)
                for p in (
                    "ispy",
                    "numpy",
                    "synphot",
                    "pyarrow",
                    "astropy",
                    "lightkurve",
                )
            },
        ),
    )
    (out / "COMPLETE").write_text("Export complete\n")
    for p in stage.glob("FL_*.npz"):
        p.unlink()
    stage.rmdir()
    return report
