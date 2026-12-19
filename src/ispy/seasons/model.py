"""Wilson source counts, survey clock, and flux-space selection."""

from pathlib import Path

import numpy as np

DATA = Path(__file__).with_name("data")
KINDS = "MKG"
DAYS = 70.7
STEP = 12.1418 / 1440
EXPOSURE = 55.0
FIRST_JD = 2461447.76
# Seasons 1-3 and 8-10. This is a synthetic calendar, not an ephemeris.
STARTS = FIRST_JD + np.array([0, 1, 2, 7, 8, 9]) * 365.25 / 2
MAGS, *COUNTS = np.loadtxt(DATA / "stars.csv", delimiter=",", skiprows=1).T
COUNTS = np.array(COUNTS, dtype=np.int64)
ISO, CROWD = (
    np.loadtxt(DATA / (key + ".csv"), delimiter=",", skiprows=1).T
    for key in ("isolated", "crowded")
)


def noise(m, isolated=False):
    """Fractional quiescent flux rms per exposure. Figure 9 already scaled by sqrt(4)."""
    m = np.asarray(m)
    if not np.all((m >= 17) & (m <= 25)):
        raise ValueError("Wilson model requires F146 in [17,25]")

    def iso(x):
        return np.exp(np.interp(x, ISO[0], np.log(ISO[1])))

    if isolated:
        return iso(m) / 1000
    excess = CROWD[1, -1] ** 2 - iso(21) ** 2
    return (
        np.where(
            m <= 21,
            np.interp(m, *CROWD),
            np.sqrt(iso(m) ** 2 + excess * 10 ** (0.8 * (m - 21))),
        )
        / 1000
    )


def schedule(n=1):
    if n not in (1, 6):
        raise ValueError("Choose 1 or 6 seasons")
    t = np.arange(0, DAYS, STEP)
    slots = np.arange(t.size) % 34
    filters = np.where(slots == 2, "F213", np.where(slots == 19, "F087", "F146"))
    return (STARTS[:n, None] + t).ravel(), np.tile(filters, n)


def longest_run(indices, excess, sigma, time):
    """Indices refer to the full visit grid including color / missing visits."""
    idx = indices[np.isfinite(excess) & (excess >= 3 * sigma)]
    if not len(idx):
        return 0
    split = (np.diff(idx) != 1) | (np.diff(time[idx]) > 1.5 * STEP)
    return int(np.max(np.diff(np.r_[0, np.flatnonzero(split) + 1, len(idx)])))


def support(time, filters, peak, rise, fall):
    lo, hi = np.searchsorted(
        time,
        [peak - (rise + EXPOSURE / 2) / 86400, peak + (fall + EXPOSURE / 2) / 86400],
    )
    return lo + np.flatnonzero(filters[lo:hi] == "F146")


def integrate(t, y, seconds):
    """Exact exposure averages of a piecewise-linear unit-area template."""
    slopes = np.diff(y) / np.diff(t)
    area = np.r_[0.0, np.cumsum((y[1:] + y[:-1]) * np.diff(t) / 2)]
    if area[-1] <= 0 or np.any(np.diff(t) <= 0):
        raise ValueError("Invalid flare template")

    def primitive(x):
        x = np.clip(x, t[0], t[-1])
        i = np.clip(np.searchsorted(t, x) - 1, 0, len(t) - 2)
        dt = x - t[i]
        return area[i] + dt * (y[i] + 0.5 * slopes[i] * dt)

    return (primitive(seconds + EXPOSURE / 2) - primitive(seconds - EXPOSURE / 2)) / (
        area[-1] * EXPOSURE
    )


def select(time, filters, signal, windows, sigma, seed):
    """Draw only in event windows. Per-block streams make full export identical."""
    if not windows:
        return [], None
    indices = np.unique(np.concatenate(windows))

    def measured(idx):
        out = signal[idx].copy()
        blocks = idx // 256
        for b in np.unique(blocks):
            take = blocks == b
            rng = np.random.default_rng([seed, int(b)])
            out[take] += rng.normal(0, sigma, 256)[idx[take] % 256]
        return out

    local = measured(indices)
    lengths = [
        (
            longest_run(w, local[np.searchsorted(indices, w)], sigma, time),
            longest_run(w, signal[w], sigma, time),
        )
        for w in windows
    ]
    if not any(k >= 4 for k, _ in lengths):
        return lengths, None
    return lengths, measured(np.flatnonzero(filters == "F146"))
