"""Offline TESS profiles from Seli et al. (2025), Zenodo 14179313, CC BY 4.0.

Cross-match to the Lin et al. (2024) release. Never treat a profile match
as evidence that a TESS pixel or ephemeris audit has passed.
"""

import hashlib
import json
from collections import Counter
from itertools import zip_longest

import numpy as np
from scipy.constants import parsec
from scipy.ndimage import gaussian_filter1d

from .model import EXPOSURE, KINDS, STEP
from .output import save_json
from .reference import LIN_DIGESTS, SEQUENCE, checksum, download
from .reference import rows as read_rows

RELEASE = "https://zenodo.org/records/14179313"
FILES = {
    "Table3_flare_catalog.csv": "aaa98c8626c18a7fcf9766c6e2ee35b2bfcea0f3265e6dec4312fd44c5dfbb8c",
    "TESS_original_flare_shapes_time.dat": "42054ecfa03528642b7aa45aa3912f1bfb16ee9394a8eb11eeaf8c268705a6dd",
    "TESS_original_flare_shapes_flux.dat": "f3a054d75ea0e7d85728251477ce05cbc9d8e75442a017145d2d14cf1eb4da7e",
}
SCHEMA = 1
TEMPERATURE_WINDOW = 200  # K on either side of each ispy grid point
LUMINOSITY_FACTOR = 2.0


def _unique(left, right):
    """Index of a unique right-side candidate within two minutes, or -1."""
    order = np.lexsort((right[:, 1], right[:, 0]))

    def keys(a, offset=0):
        return np.rec.fromarrays([a[:, 0], a[:, 1] + offset], names="tic,btjd")

    ordered = keys(right[order])
    lo = ordered.searchsorted(keys(left, -1 / 720))
    hi = ordered.searchsorted(keys(left, 1 / 720), side="right")
    result = np.full(len(left), -1, dtype=int)
    ok = hi - lo == 1
    result[ok] = order[lo[ok]]
    return result


def match(rows, profiles):
    """Return zero-based Lin array indices by Seli row, unique on both sides."""
    lin = rows[:, [1, 6]]
    seli = profiles[:, :2]
    if not len(lin):
        return np.full(len(seli), -1, dtype=int)
    to_seli = _unique(lin, seli)
    to_lin = _unique(seli, lin)
    ok = (to_lin >= 0) & (to_seli[to_lin] == np.arange(len(seli)))
    return np.where(ok, to_lin, -1)


def extract(row, profile, x, y):
    """Crop original scaled samples to the Lin start/end about the Seli peak."""
    _, peak, minutes = profile
    if (
        not np.isfinite(minutes)
        or minutes <= 0
        or x.size != y.size
        or not np.isfinite(x).all()
        or not np.isfinite(y).all()
        or np.any(np.diff(x) <= 0)
    ):
        return None
    t = x * minutes * 60
    start, end = (row[[5, 7]] - peak) * 86400
    # Allow the 4-decimal BTJD rounding of Lin event boundaries.
    keep = (t >= start - 5.2) & (t <= end + 5.2)
    t, y = t[keep], y[keep]
    if (
        len(t) < 3
        or start >= 0
        or end <= 0
        or not np.any(t == 0)
        or t[0] - start > 125
        or end - t[-1] > 125
        or np.diff(t).max() > 181
    ):
        return None
    # Same smoothing as ispy's native TESS extraction. Remove negative
    # excursions and taper the two edges. integrate() later sets unit area.
    pulse = np.maximum(gaussian_filter1d(y, 0.7), 0)
    if pulse.max() <= 0:
        return None
    return np.r_[start - 60, t, end + 60], np.r_[0.0, pulse, 0.0]


def compile_profiles(folder, rows):
    """Pack ragged time series into flat numeric arrays without pickle."""
    table, times, fluxes = [folder / name for name in FILES]
    profiles = np.loadtxt(table, delimiter=",", skiprows=1, usecols=(0, 2, 3), ndmin=2)
    joined = np.vstack([rows[k] for k in KINDS])
    index = match(joined, profiles)
    keys, ids, delta, scales = [], [], [], []
    offsets = [0]
    ts, ys = [], []
    n = 0
    with times.open() as tx, fluxes.open() as fy:
        for n, (a, b) in enumerate(zip_longest(tx, fy), 1):
            if a is None or b is None or n > len(index):
                raise ValueError("Seli time, flux and catalog row counts differ")
            i = index[n - 1]
            if i < 0:
                continue
            row = joined[i]
            profile = profiles[n - 1]
            answer = extract(
                row, profile, np.fromstring(a, sep=" "), np.fromstring(b, sep=" ")
            )
            if answer is None:
                continue
            t, y = answer
            keys.append(int(row[0]))
            ids.append(n)
            delta.append((row[6] - profile[1]) * 86400)
            scales.append(profile[2])
            offsets.append(offsets[-1] + len(t))
            ts.append(t)
            ys.append(y)
    if n != len(index) or not keys:
        raise ValueError("Seli profiles are incomplete or no usable matches were found")
    tmp = folder / "seli.partial.npz"
    np.savez(
        tmp,
        lin=keys,
        seli=ids,
        offsets=offsets,
        delta_s=delta,
        half_minutes=scales,
        seconds=np.concatenate(ts),
        excess=np.concatenate(ys),
    )
    tmp.replace(folder / "seli.npz")
    matched = joined[index[index >= 0], 0]

    def by_class(which):
        return {k: int(np.isin(rows[k][:, 0], which).sum()) for k in KINDS}

    return dict(catalog_rows=n, matched=by_class(matched), usable=by_class(keys))


def prepare_profiles(folder, rows):
    template_digest = checksum(folder / "templates.npz")
    info = folder / "seli.json"
    bank = folder / "seli.npz"
    if info.exists() and bank.exists():
        cached = json.loads(info.read_text())
        if (
            cached.get("schema") == SCHEMA
            and cached.get("files") == FILES
            and cached.get("lin_sha256") == template_digest
            and cached.get("sha256") == checksum(bank)
        ):
            return cached
    for name, digest in FILES.items():
        path = folder / name
        if not path.exists() or checksum(path) != digest:
            tmp = folder / (name + ".download")
            if tmp.exists() and checksum(tmp) != digest:
                tmp.unlink()
            print(f"Downloading {name} for the shared profile cache.", flush=True)
            download(tmp, f"{RELEASE}/files/{name}?download=1")
            if checksum(tmp) != digest:
                raise ValueError(f"Unexpected Seli file {name}. Retry setup.")
            tmp.replace(path)
    print("Matching Lin and Seli and checking profile coverage.", flush=True)
    counts = compile_profiles(folder, rows)
    meta = dict(
        schema=SCHEMA,
        source=RELEASE,
        files=FILES,
        lin_sha256=template_digest,
        sha256=checksum(bank),
        **counts,
    )
    save_json(info, meta)
    return meta


def load_profiles(folder, reference):
    path = folder / "seli.npz"
    if not path.exists() or not (folder / "seli.json").exists():
        raise ValueError(
            "Run roman-flares setup once to add the Seli profiles to this cache."
        )
    info = json.loads((folder / "seli.json").read_text())
    if (
        info.get("schema") != SCHEMA
        or info.get("files") != FILES
        or info["lin_sha256"] != reference["sha256"]["templates.npz"]
        or checksum(path) != info["sha256"]
    ):
        raise ValueError("Seli cache or Lin release changed. Rerun setup.")
    with np.load(path) as arrays:
        return info, dict(arrays)


def profile_rows(rows, bank, lo, hi):
    """Yield all usable profile rows in the requested Lin energy interval."""
    by_id = {int(n): i for i, n in enumerate(bank["lin"])}
    for k in KINDS:
        a, b = np.searchsorted(rows[k][:, 4], [lo, hi])
        for row in rows[k][a:b]:
            pos = by_id.get(int(row[0]))
            if pos is not None:
                yield k, row, pos


class ProfileLibrary:
    """No network operations. Respect a frozen local snapshot of legacy audit decisions."""

    requests = 0
    wait_seconds = 0.0
    unavailable = ()

    def __init__(self, rows, bank, settings, catalog):
        self.bank = bank
        self.targets = {}
        self.donors = {}
        self.versions = {}
        self.index = {}
        pool = {k: [] for k in KINDS}
        self.limits = {}
        self.span = {}
        self.energy = {}
        self.disallowed = Counter()
        for k in KINDS:
            src = rows[k]
            inside = (src[:, 4] >= settings.log_min) & (src[:, 4] < settings.log_max)
            # Durations are sampled within the same (possibly clipped) 0.1 dex
            # bin used to draw the energy, from the full Lin distribution.
            target = src[inside]
            self.targets[k] = target
            self.limits[k] = self._bins(target[:, 4])
        audited = catalog.decisions()
        self.vetoed = {key for key, (_, label) in audited.items() if label != "clean"}
        for k, row, i in profile_rows(rows, bank, settings.log_min, settings.log_max):
            key = f"lin24-{int(row[0])}"
            version, label = audited.get(key, (None, None))
            if label is not None and label != "clean":
                self.disallowed[label] += 1
                continue
            self.versions[key] = version
            self.index[int(row[0])] = i
            pool[k].append(row)
        for k in KINDS:
            donors = np.asarray(pool[k]).reshape(-1, 9)
            self.donors[k] = donors
            self.energy[k] = donors[:, 4].copy()
            self.span[k] = np.log10((donors[:, 7] - donors[:, 5]) * 86400)
        self.can_span_four = any(
            self._has_long_match(k, settings) for k in KINDS if len(self.donors[k])
        )
        self.snapshot = dict(
            available={k: len(d) for k, d in self.donors.items()},
            native_long_enough={
                k: int(
                    np.sum(
                        (d[:, 7] - d[:, 5]) * 86400 + 120 + EXPOSURE >= 3 * STEP * 86400
                    )
                )
                for k, d in self.donors.items()
            },
            audited_clean=sum(v is not None for v in self.versions.values()),
            excluded=dict(self.disallowed),
            sha256=hashlib.sha256(
                json.dumps(self.versions, sort_keys=True).encode()
            ).hexdigest(),
        )

    def condition(self, path, spectra):
        """Index joint Lin energy-duration draws by the synthetic host grid.

        Table 10 is already cached by setup. Keep the original Table 9 rows
        (including targets without a Seli counterpart) and index them only once.
        """
        if not path.is_file() or checksum(path) != LIN_DIGESTS["lin10.txt"]:
            raise ValueError(
                "Missing or changed lin10.txt. Restore the pinned Lin table or rerun setup in a fresh cache."
            )
        # Lin Eq. 15, TESS Vega magnitude and distance in cm.
        columns = [(1, 10), (50, 55), (57, 63), (73, 82)]
        self.hosts = {
            int(tic): (
                temp,
                4 * np.pi * (pc * parsec * 100) ** 2 * 4.03e-6 * 10 ** (-0.4 * mag),
            )
            for tic, mag, temp, pc in read_rows(path, columns)
            if pc > 0 and np.isfinite(mag + temp + pc)
        }
        self.pools = {}
        digest = hashlib.sha256()
        for k in KINDS:
            targets = self.targets[k]
            valid = np.ones(len(targets), dtype=bool)
            if self.vetoed:
                valid = np.array(
                    [f"lin24-{int(n)}" not in self.vetoed for n in targets[:, 0]],
                    dtype=bool,
                )
            temp, lum = (
                np.array(
                    [
                        self.hosts.get(int(tic), (np.nan, np.nan))
                        for tic in targets[:, 1]
                    ]
                )
                .reshape(-1, 2)
                .T
            )
            for kind, t, _ in SEQUENCE:
                if kind != k:
                    continue
                target_lum = spectra[str(t)][0, 3]
                idx = np.flatnonzero(
                    valid
                    & (np.abs(temp - t) <= TEMPERATURE_WINDOW)
                    & (lum >= target_lum / LUMINOSITY_FACTOR)
                    & (lum <= target_lum * LUMINOSITY_FACTOR)
                )
                self.pools[t] = idx
                digest.update(targets[idx, 0].astype("<i8").tobytes())
        # A class-wide long target may no longer be reachable in any pool.
        if self.can_span_four:
            self.can_span_four = any(
                self._conditional_long_match(k, t)
                for k, t, _ in SEQUENCE
                if len(self.donors[k])
            )
        return {
            "temperature_window_K": TEMPERATURE_WINDOW,
            "luminosity_factor": LUMINOSITY_FACTOR,
            "pool_sizes": {str(t): len(pool) for t, pool in self.pools.items()},
            "sha256": digest.hexdigest(),
        }

    def _conditional_long_match(self, k, t):
        pool = self.pools[t]
        rows = self.targets[k]
        seconds = (rows[pool, 7] - rows[pool, 5]) * 86400
        long = seconds + 120 + EXPOSURE >= 3 * STEP * 86400
        for idx, duration in zip(pool[long], seconds[long]):
            if len(self._matches(k, rows[idx, 4], duration, np.log10(2.0))):
                return True
        return False

    def _has_long_match(self, k, settings):
        """Check whether any target can span four visits and has a donor in range."""
        rows = self.targets[k]
        duration = (rows[:, 7] - rows[:, 5]) * 86400
        long = duration + 120 + EXPOSURE >= 3 * STEP * 86400
        width = np.log10(2.0)
        for b, (start, end) in self.limits[k].items():
            targets = duration[start:end][long[start:end]]
            if not len(targets):
                continue
            # An energy anywhere in the target bin can be drawn.
            lo = max(b / 10, settings.log_min)
            hi = min((b + 1) / 10, settings.log_max)
            a, z = self.energy[k].searchsorted([lo - width, hi + width])
            spans = np.sort(self.span[k][a:z])
            if len(spans):
                d = np.log10(targets)
                if np.any(
                    spans.searchsorted(d - width - 1e-10)
                    < spans.searchsorted(d + width + 1e-10)
                ):
                    return True
        return False

    @staticmethod
    def _bins(energies):
        bins, starts = np.unique(np.floor(10 * energies).astype(int), return_index=True)
        return dict(zip(bins, zip(starts, np.r_[starts[1:], len(energies)])))

    def duration(self, k, e, rng):
        a, b = self.limits[k][int(np.floor(10 * e))]
        target = self.targets[k][rng.integers(a, b)]
        return float((target[7] - target[5]) * 86400)

    def _matches(self, k, e, duration, width):
        a, b = self.energy[k].searchsorted([e - width, e + width + 1e-10])
        return a + np.flatnonzero(
            np.abs(self.span[k][a:b] - np.log10(duration)) <= width + 1e-10
        )

    def choose(self, k, e, duration, rng):
        # Uniform sampling over the matching rectangle in log E and log duration.
        # No donor cap. Only widen if both coordinates are within a factor of two.
        for width in (0.1, np.log10(2.0)):
            matches = self._matches(k, e, duration, width)
            if not len(matches):
                continue
            j = matches[rng.integers(len(matches))]
            row = self.donors[k][j]
            i = self.index[int(row[0])]
            low, high = self.bank["offsets"][i : i + 2]
            # Keep the observed shape, stretching its Lin interval to the target
            # duration. Preserve 60s endpoint tapers independent of this scaling.
            t = self.bank["seconds"][low:high].copy()
            original = float((row[7] - row[5]) * 86400)
            scale = duration / original
            t[0] += 60
            t[-1] -= 60
            t *= scale
            t[0] -= 60
            t[-1] += 60
            meta = dict(
                seli_row=int(self.bank["seli"][i]),
                lin_minus_seli_s=float(self.bank["delta_s"][i]),
                seli_half_minutes=float(self.bank["half_minutes"][i]),
                time_scale=scale,
                target_duration_s=duration,
                donor_duration_s=original,
                wider_match=bool(width > 0.1),
            )
            return row, (t, self.bank["excess"][low:high]), meta
        return None

    def close(self):
        pass
