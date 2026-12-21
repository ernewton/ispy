"""Optional, independent pixel and SkyBoT audit of the matched Seli library."""

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .catalog import REMOTE, Catalog, FIELDS
from .library import Library, evict
from .output import budget
from .reference import checksum
from .seli import load_profiles, profile_rows


def select_audit(rows, bank, settings, count, strategy):
    """Sample before consulting cached judgments, so repeat audits use the same IDs."""
    candidates = list(profile_rows(rows, bank, settings.log_min, settings.log_max))
    if type(count) is not int or count < 1 or count > len(candidates):
        raise ValueError(f"Choose an audit size between 1 and {len(candidates)}")
    rng = np.random.default_rng(settings.seed)
    rng.shuffle(candidates)
    if strategy == "random":
        return candidates[:count]
    if strategy == "stratified":
        groups = defaultdict(list)
        for candidate in candidates:
            k, row, _ = candidate
            duration = (row[7] - row[5]) * 1440
            groups[
                k, int(np.floor(row[4])), np.searchsorted([36, 60, 120], duration)
            ].append(candidate)
        # Round robin in random stratum order. Each list was already shuffled.
        sample = []
        while len(sample) < count:
            bins = list(groups)
            rng.shuffle(bins)
            for key in bins:
                sample.append(groups[key].pop())
                if len(sample) == count:
                    break
                if not groups[key]:
                    del groups[key]
        return sample
    if strategy == "risk":

        def symmetry(candidate):
            i = candidate[2]
            lo, hi = bank["offsets"][i : i + 2]
            t = bank["seconds"][lo:hi]
            y = bank["excess"][lo:hi]
            area = np.diff(t) * (y[:-1] + y[1:])
            return abs(area[t[1:] <= 0].sum() / area.sum() - 0.5)

        # Equal emphasis on unusually symmetric and high-energy profiles.
        unique = {}
        for pair in zip(
            sorted(candidates, key=symmetry), sorted(candidates, key=lambda c: -c[1][4])
        ):
            for c in pair:
                unique[c[2]] = c
                if len(unique) == count:
                    return list(unique.values())
    raise ValueError("Expected random, stratified or risk sampling")


def audit(
    settings,
    cache,
    output,
    *,
    count=300,
    strategy="random",
    remote=REMOTE,
    workers=2,
    max_disk_gb=50.0,
):
    """Audit distinct Seli donors. Only completed pixel decisions enter the public cache."""
    if settings.source != "seli":
        raise ValueError("Audit requires source='seli'")
    if workers < 1 or not 0 < max_disk_gb < 1e6:
        raise ValueError("Invalid resource limits")
    cache, output = Path(cache), Path(output)
    if output.exists():
        raise FileExistsError(f"Choose a new audit CSV path. {output} already exists.")
    ref = cache / "reference"
    reference = json.loads((ref / "reference.json").read_text())
    if checksum(ref / "templates.npz") != reference["sha256"]["templates.npz"]:
        raise ValueError("Changed Lin release. Rerun setup.")
    with np.load(ref / "templates.npz") as f:
        rows = dict(f)
    _, bank = load_profiles(ref, reference)
    chosen = select_audit(rows, bank, settings, count, strategy)
    db = Catalog(cache, remote)
    disk = max_disk_gb * 1e9
    lib = Library(
        cache, rows, db, settings.seed, workers, limit=int(min(disk * 0.2, 2e9))
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    totals = Counter()
    reused = 0
    try:
        db.sync(force=True)
        with output.open("x", newline="") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=[
                    "strategy",
                    "seed",
                    "kind",
                    "seli_row",
                    "log_energy",
                    "lin_duration_s",
                    "cached",
                    *FIELDS,
                ],
            )
            writer.writeheader()
            pending = chosen.copy()
            next_check = 0
            while pending:
                # Never write the same TIC's full-file fallback concurrently.
                batch = []
                used = set()
                if count - len(pending) >= next_check:
                    budget(cache, cache, disk, 100_000_000)
                    next_check += 16
                for candidate in pending:
                    tic = int(candidate[1][1])
                    if tic not in used:
                        batch.append(candidate)
                        used.add(tic)
                    if len(batch) == workers:
                        break
                selected = {c[2] for c in batch}
                pending = [c for c in pending if c[2] not in selected]
                futures = {}
                for _, row, i in batch:
                    if not db.lookup(f"lin24-{int(row[0])}"):
                        futures[i] = lib.executor.submit(lib.fetch, row)
                for k, row, i in batch:
                    key = f"lin24-{int(row[0])}"
                    if i in futures:
                        try:
                            futures[i].result()
                        except (OSError, ValueError, RuntimeError) as exc:
                            # A failed service call is never a classification.
                            if isinstance(exc, OSError) and exc.errno is not None:
                                raise
                            result = dict(
                                classification="unresolved", reason=type(exc).__name__
                            )
                        else:
                            result = db.lookup(key)
                    else:
                        reused += 1
                        result = db.lookup(key)
                    totals[result["classification"]] += 1
                    writer.writerow(
                        dict(
                            result,
                            flare_id=key,
                            tic_id=int(row[1]),
                            strategy=strategy,
                            seed=settings.seed,
                            kind=k,
                            seli_row=int(bank["seli"][i]),
                            log_energy=row[4],
                            lin_duration_s=(row[7] - row[5]) * 86400,
                            cached=i not in futures,
                        )
                    )
                handle.flush()
                evict(lib.raw, lib.limit)
                db.sync()
                if (
                    not pending
                    or (count - len(pending)) // 20
                    != (count - len(pending) - len(batch)) // 20
                ):
                    print(
                        f"Audited {count - len(pending)}/{count}, {reused} from cache.",
                        flush=True,
                    )
    finally:
        lib.close()
    return dict(
        audited=count,
        strategy=strategy,
        counts=dict(totals),
        reused=reused,
        pending_classifications=db.pending(),
        output=str(output),
    )
