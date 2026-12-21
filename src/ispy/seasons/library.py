"""Seeded same-class template selection and bounded archive cache."""

import time
import warnings
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .model import KINDS
from .vetting import EpochUnavailable, SkybotError, inspect


def evict(folder, limit):
    files = sorted(
        (p for p in folder.rglob("*") if p.is_file() and not p.is_symlink()),
        key=lambda p: p.stat().st_mtime,
    )
    size = sum(p.stat().st_size for p in files)
    for p in files:
        if size <= limit:
            return
        size -= p.stat().st_size
        p.unlink()


class Library:
    def __init__(
        self, folder, rows, catalog, seed, workers=2, pool=16, limit=2_000_000_000
    ):
        self.catalog, self.rows, self.seed = catalog, rows, seed
        self.pool, self.limit = pool, limit
        self.wait_seconds = 0.0
        self.requests = 0
        self.raw = folder / "spoc"
        self.snips = folder / "snippets"
        for p in [self.raw, self.snips]:
            p.mkdir(exist_ok=True, parents=True)
        self.workers = workers
        self.executor = ThreadPoolExecutor(max_workers=workers)
        self.loaded = {}
        self.pools = {}
        self.versions = {}
        self.unavailable = {}
        self.last_progress = time.monotonic()
        self.head = catalog.head

    def fetch(self, row):
        key = f"lin24-{int(row[0])}"
        known = self.catalog.lookup(key)
        if known and known["classification"] != "clean":
            return None
        version = int(known["vetting_version"]) if known else 1
        self.versions[key] = version
        path = self.snips / f"{key}-v{version}.npz"
        if known and path.exists():
            with np.load(path) as f:
                return f["seconds"], f["excess"]
        for trial in range(3):
            try:
                rec, snippet = inspect(row, self.raw, known)
                break
            except SkybotError:
                # The failed epoch was already retried. Do not replay the entire track.
                raise
            except (ValueError, RuntimeError, OSError):
                if trial == 2:
                    raise
                time.sleep(2**trial)
        if not known:
            self.catalog.add(rec)
        if rec["classification"] != "clean":
            return None
        tmp = path.with_suffix(".partial.npz")
        np.savez_compressed(tmp, seconds=snippet[0], excess=snippet[1])
        tmp.replace(path)
        return snippet

    def stratum(self, k, b):
        key = k, b
        if key not in self.pools:
            lo, hi = np.searchsorted(self.rows[k][:, 4], [b / 10, (b + 1) / 10])
            rng = np.random.default_rng([self.seed, b, KINDS.index(k)])
            self.pools[key] = rng.choice(
                np.arange(lo, hi), min(self.pool, hi - lo), replace=False
            )
        return self.pools[key]

    def pool_rows(self, lo, hi):
        """Superset of all donors the matching rule can request in [lo,hi)."""
        margin = np.log10(2.0)
        for k in KINDS:
            for b in range(
                int(np.floor(10 * (lo - margin))), int(np.floor(10 * (hi + margin))) + 1
            ):
                for i in self.stratum(k, b):
                    row = self.rows[k][i]
                    if lo - margin - 1e-10 <= row[4] <= hi + margin + 1e-10:
                        yield k, row

    def candidates(self, k, e):
        # A reproducible random reservoir in each 0.1 dex stratum. The exact
        # energy test below still applies at the edges of a stratum.
        rows = self.rows[k]
        for distance in [0.1, np.log10(2.0)]:
            groups = []
            for b in range(
                int(np.floor((e - distance) * 10)),
                int(np.floor((e + distance) * 10)) + 1,
            ):
                groups.extend(self.stratum(k, b))
            yield [i for i in groups if abs(rows[i, 4] - e) <= distance + 1e-10]

    def choose(self, k, e, rng):
        rows = self.rows[k]
        if self.head != self.catalog.head:
            self.loaded.clear()
            self.head = self.catalog.head
        seen = set()
        missing = []
        prior_gaps = len(self.unavailable)
        for group in self.candidates(k, e):
            for i in rng.permutation(group):
                if i in seen:
                    continue
                seen.add(i)
                j = (k, int(i))
                if j in self.unavailable:
                    missing.append(self.unavailable[j])
                    continue
                if j not in self.loaded:
                    # If the service appears down, finish checking already loaded
                    # candidates without starting another batch of pixel downloads.
                    if len(self.unavailable) - prior_gaps >= 3:
                        missing.append(next(iter(self.unavailable.values())))
                        continue
                    # Prefetch a small group. Each worker writes only its own snippet.
                    todo = [int(i)]
                    used = {rows[i, 1]}
                    for v in group:
                        if len(todo) >= self.workers:
                            break
                        if (
                            rows[v, 1] not in used
                            and (k, int(v)) not in self.loaded
                            and (k, int(v)) not in self.unavailable
                        ):
                            todo.append(int(v))
                            used.add(rows[v, 1])
                    started = time.monotonic()
                    self.requests += len(todo)
                    futures = {
                        v: self.executor.submit(self.fetch, rows[v]) for v in todo
                    }
                    for v, future in futures.items():
                        try:
                            self.loaded[k, v] = future.result()
                        except EpochUnavailable as exc:
                            # A gap in the ephemeris is not a classification.
                            self.unavailable[k, v] = f"lin24-{int(rows[v, 0])} ({exc})"
                            if len(self.unavailable) == 1:
                                warnings.warn(
                                    "SkyBoT epoch unavailable after retries. Trying other same-class donors."
                                )
                        except SkybotError:
                            # An optional prefetch must not abort a valid selection.
                            if v == i:
                                raise
                    self.wait_seconds += time.monotonic() - started
                    if time.monotonic() - self.last_progress >= 60:
                        print(
                            f"Checking TESS donors for {k} dwarfs. "
                            f"{len(self.versions)} examined, {len(self.unavailable)} with SkyBoT gaps in this session.",
                            flush=True,
                        )
                        self.last_progress = time.monotonic()
                    evict(self.raw, self.limit)
                    self.catalog.sync()
                    if self.head != self.catalog.head:
                        self.loaded.clear()
                        self.head = self.catalog.head
                        # A concurrent classification update may invalidate this choice.
                        if j not in self.unavailable:
                            self.loaded[j] = self.fetch(rows[i])
                if j in self.unavailable:
                    missing.append(self.unavailable[j])
                    continue
                if self.loaded[j] is not None:
                    return rows[i], self.loaded[j]
        if missing:
            raise EpochUnavailable(
                f"Could not verify a suitable {k} donor. {missing[0]}"
            )
        return None

    def close(self):
        self.executor.shutdown()
        self.catalog.sync(force=True)


def revet(cache, key, remote):
    """Explicitly recheck one release row, keeping the previous revision on file."""
    from .catalog import Catalog
    from .reference import checksum
    import json

    ref = cache / "reference"
    path = ref / "templates.npz"
    if (
        checksum(path)
        != json.loads((ref / "reference.json").read_text())["sha256"][path.name]
    ):
        raise ValueError("Template reference has changed. Rerun setup.")
    with np.load(path) as tables:
        for k in KINDS:
            rows = tables[k]
            matches = rows[rows[:, 0] == int(key.removeprefix("lin24-"))]
            if len(matches):
                break
        else:
            raise ValueError("No eligible Lin source with that ID")
    row = matches[0]
    if key != f"lin24-{int(row[0])}":
        raise ValueError("Use the canonical ID lin24-<row>")
    db = Catalog(cache, remote)
    if remote and db.sync(force=True) is None:
        raise RuntimeError(
            "Cannot establish current public revision. Retry sync first."
        )
    raw = cache / "spoc"
    raw.mkdir(exist_ok=True)
    record, _ = inspect(row, raw)
    record["vetting_version"] = str(db.revision(key) + 1)
    db.add(record)
    db.sync(force=True)
    return dict(record=record, pending=db.pending())
