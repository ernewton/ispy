"""Prepare a reproducible donor pool independently of the population draws."""

import json
import time
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, wait
from pathlib import Path

import numpy as np

from .catalog import REMOTE, Catalog
from .library import Library, evict
from .model import EXPOSURE, KINDS, STEP
from .output import budget, size
from .reference import checksum
from .vetting import EpochUnavailable
from .seli import ProfileLibrary, load_profiles


def inventory(library, settings):
    """Count only current revisions. Stale or disputed decisions cannot supply a snippet."""
    counts = {
        kind: Counter(
            total=0,
            ready=0,
            ready_long_enough=0,
            rejected=0,
            need_pixels=0,
            unclassified=0,
        )
        for kind in KINDS
    }
    missing = []
    for k, row in library.pool_rows(settings.log_min, settings.log_max):
        key = f"lin24-{int(row[0])}"
        rec = library.catalog.lookup(key)
        if not rec:
            status = "unclassified"
        elif rec["classification"] != "clean":
            status = "rejected"
        elif (library.snips / f"{key}-v{int(rec['vetting_version'])}.npz").is_file():
            status = "ready"
            # The duration and two 60 s endpoint pads are fixed by inspect().
            if (row[7] - row[5]) * 86400 + 120 + EXPOSURE >= 3 * STEP * 86400:
                counts[k]["ready_long_enough"] += 1
        else:
            status = "need_pixels"
        counts[k]["total"] += 1
        counts[k][status] += 1
        if status in ("unclassified", "need_pixels"):
            missing.append(row)
    return counts, missing


def warmup(
    settings,
    cache,
    *,
    workers=2,
    remote=REMOTE,
    max_disk_gb=50.0,
    status_only=False,
    limit=None,
):
    """Fill the same deterministic pool used by simulate. No synthetic hosts are drawn.

    status_only makes no network calls. Set limit to bound new donor attempts for
    a benchmark. Run again to fill remaining gaps without rechecking completed work.
    """
    if workers < 1 or (limit is not None and limit < 1) or not 0 < max_disk_gb < 1e6:
        raise ValueError("Invalid resource limits")
    cache = Path(cache).resolve()
    path = cache / "reference/templates.npz"
    meta = json.loads((path.parent / "reference.json").read_text())
    if checksum(path) != meta["sha256"][path.name]:
        raise ValueError("Changed template reference. Rerun setup.")
    with np.load(path) as f:
        rows = dict(f)
    if settings.source == "seli":
        db = Catalog(cache, None)
        info, bank = load_profiles(path.parent, meta)
        library = ProfileLibrary(rows, bank, settings, db)
        return dict(
            source="seli",
            catalog_rows=info["catalog_rows"],
            **library.snapshot,
            remaining=0,
            attempts=0,
            cache_bytes=size(cache),
            note="Seli profiles are ready. Use audit for optional TESS pixel checks.",
        )
    catalog = Catalog(cache, None if status_only else remote)
    disk = max_disk_gb * 1e9
    library = Library(
        cache,
        rows,
        catalog,
        settings.donor_seed,
        workers,
        settings.templates_per_bin,
        limit=int(min(disk * 0.2, 2e9)),
    )
    started = time.monotonic()
    attempts = gaps = 0
    try:
        catalog.sync(force=True)
        _, pending = inventory(library, settings)
        # Interleave classes/energies so a partial warmup samples the entire pool.
        np.random.default_rng([settings.donor_seed, 17]).shuffle(pending)
        if status_only:
            pending = []
        elif limit:
            pending = pending[:limit]
        target = len(pending)
        if target:
            print(
                f"Checking {target} donors. Completed checks persist across restarts.",
                flush=True,
            )
        next_print = started + 60
        while pending:
            budget(cache, cache, disk, 100_000_000)
            # Refill idle workers during slow ephemeris lookups. Drain a small
            # wave before touching cached files to avoid evicting active writes.
            wave = pending[-16:]
            del pending[-16:]
            active = {}
            while wave or active:
                for i in range(len(wave) - 1, -1, -1):
                    if len(active) >= workers:
                        break
                    # One full-file fallback writer per TIC.
                    if wave[i][1] not in active.values():
                        row = wave.pop(i)
                        active[library.executor.submit(library.fetch, row)] = row[1]
                finished, _ = wait(active, return_when=FIRST_COMPLETED)
                for future in finished:
                    del active[future]
                    try:
                        future.result()
                    except EpochUnavailable:
                        gaps += 1
                    attempts += 1
            evict(library.raw, library.limit)
            catalog.sync()
            now = time.monotonic()
            if now >= next_print or not pending:
                print(
                    f"Donors attempted {attempts}/{target}, unresolved epochs {gaps}, "
                    f"{(now - started) / attempts:.2f} wall seconds per donor.",
                    flush=True,
                )
                next_print = now + 60
    finally:
        library.close()
    counts, remaining = inventory(library, settings)
    return dict(
        pool_seed=settings.donor_seed,
        by_class=counts,
        remaining=len(remaining),
        attempts=attempts,
        skybot_gaps=gaps,
        seconds=time.monotonic() - started,
        cache_bytes=size(cache),
        pending_classifications=catalog.pending(),
    )
