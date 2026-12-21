"""RGES-PIT export contracts. Only truth/ contains simulation parameters."""

import json
import shutil
from collections import Counter

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from astropy.io import fits

# Reserve space for final photometry and truth while staging still exists.
# Parquet writes three float64 columns plus dictionary-encoded name/filter.
# FITS writes seven float64 columns at F146 visits. Round up for overhead.
EXPORT_BYTES_PER_VISIT = {"parquet": 32, "fits": 64, "both": 96}
WORKING_FRACTION = 0.8
BUFFER_BYTES = 100_000_000


def export_reserve(visits, fmt, hosts):
    return hosts * visits * EXPORT_BYTES_PER_VISIT[fmt]


LIGHT = pa.schema(
    [
        ("name", pa.large_string()),
        ("JD", pa.float64()),
        ("mag", pa.float64()),
        ("mag_error", pa.float64()),
        ("filter", pa.large_string()),
    ]
)
META = pa.schema([(k, pa.large_string()) for k in ("name", "filename", "vartype")])
STARS = pa.schema(
    [
        (
            k,
            pa.string()
            if k in ("name", "kind")
            else pa.bool_()
            if k == "extrapolated"
            else pa.float64(),
        )
        for k in (
            "name",
            "kind",
            "F146",
            "temperature",
            "radius",
            "ebv",
            "distance_pc",
            "L_TESS",
            "color_factor",
            "sigma",
            "extrapolated",
        )
    ]
)
EVENTS = pa.schema(
    [
        ("name", pa.string()),
        ("flare_id", pa.string()),
        ("source", pa.string()),
        ("donor_tic", pa.int64()),
        ("seli_row", pa.int32()),
        ("lin_minus_seli_s", pa.float64()),
        ("seli_half_minutes", pa.float64()),
        ("donor_duration_s", pa.float64()),
        ("target_flare_id", pa.string()),
        ("target_tic", pa.int64()),
        ("target_temperature", pa.float64()),
        ("target_L_TESS", pa.float64()),
        ("target_duration_s", pa.float64()),
        ("time_scale", pa.float64()),
        ("vetting_version", pa.int32()),
        ("peak_jd", pa.float64()),
        ("log_energy", pa.float64()),
        ("donor_log_energy", pa.float64()),
        ("wider_match", pa.bool_()),
        ("duration_s", pa.float64()),
        ("longest_run", pa.int32()),
        ("noiseless_run", pa.int32()),
        ("qualifies", pa.bool_()),
        ("overlap", pa.bool_()),
    ]
)


def save_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False))
    tmp.replace(path)


def size(root):
    return sum(
        p.stat().st_size for p in root.rglob("*") if p.is_file() and not p.is_symlink()
    )


def budget(out, cache, limit, extra=0, *, tracked=None):
    roots = set([out.resolve(), cache.resolve()])
    usage = (
        tracked
        if tracked is not None
        else sum(size(p) for p in roots if not any(q in p.parents for q in roots))
    )
    working_limit = WORKING_FRACTION * limit
    free = min(shutil.disk_usage(x).free for x in roots)
    reasons = []
    if usage + extra > working_limit:
        reasons.append(
            f"Disk budget reached. {usage / 1e9:.3f} GB used by run and cache + "
            f"{extra / 1e9:.3f} GB reserved exceeds {working_limit / 1e9:.3f} GB "
            f"({WORKING_FRACTION:.0%} of max_disk_gb={limit / 1e9:g})."
        )
    if free < extra:
        reasons.append(
            f"Insufficient filesystem space. {free / 1e9:.3f} GB free, "
            f"{extra / 1e9:.3f} GB reserved."
        )
    if reasons:
        raise RuntimeError(
            " ".join(reasons) + " Check storage quota before increasing --max-disk-gb. "
            "Keep the checkpoint and staging files to resume a simulation."
        )
    return usage


def write_fits(path, jd, excess, sigma):
    sentinel = np.full(len(jd), -999.0)
    err = np.full(len(jd), sigma)
    arrays = (jd, sentinel, sentinel, 1 + excess, err, excess, err)
    keys = ("datetime", "x", "y", "bsf", "bsf_err", "dia_flux", "dia_flux_err")
    table = fits.BinTableHDU.from_columns(
        [fits.Column(name=k, format="D", array=a) for k, a in zip(keys, arrays)]
    )
    for key in ("GAIN", "ECOLOR", "BASECOL", "EDIFFCOL"):
        table.header[key] = (-999.0, "Unavailable in normalized synthetic photometry")
    table.header["FILTER"] = "F146"
    table.header["FLUXUNIT"] = (
        "RELATIVE",
        "bsf = F/F0, dia_flux = (F-F0)/F0. Not ADU.",
    )
    table.header["TIMESYS"] = "UTC"
    tmp = path.with_suffix(".partial")
    fits.HDUList([fits.PrimaryHDU(), table]).writeto(tmp, overwrite=True)
    tmp.replace(path)


def photometry(name, time, filters, excess, star):
    flux = 1 + excess
    m = np.full(len(time), np.nan)
    err = m.copy()
    ok = np.flatnonzero(filters == "F146")[flux > 0]
    m[ok] = star["F146"] - 2.5 * np.log10(flux[flux > 0])
    err[ok] = (2.5 / np.log(10)) * star["sigma"] / flux[flux > 0]
    return pa.Table.from_arrays(
        [[name] * len(time), time, m, err, filters.tolist()], schema=LIGHT
    )


def export(out, state, time, filters, fmt):
    truth = out / "truth"
    truth.mkdir(exist_ok=True)
    n = state["retained"]
    meta, stars, events = [], [], []
    if fmt != "parquet":
        (out / "fits").mkdir(exist_ok=True)
    writer = None
    if fmt != "fits":
        writer = pq.ParquetWriter(out / "fl.partial", LIGHT, compression="zstd")
    try:
        for i in range(n):
            name = f"FL_{i + 1:09d}"
            with np.load(out / "staging" / (name + ".npz")) as f:
                excess = f["excess"]
                star, ev = json.loads(f["info"].item())
            filename = f"fits/{name}.fits"
            if fmt != "parquet":
                write_fits(
                    out / filename, time[filters == "F146"], excess, star["sigma"]
                )
            if writer:
                writer.write_table(photometry(name, time, filters, excess, star))
                meta.append(
                    dict(
                        name=name,
                        filename=filename if fmt == "both" else "fl.parquet",
                        vartype="fl",
                    )
                )
            stars.append(dict(name=name, **star))
            for e in ev:
                e.setdefault("source", "tess")
                events.append(dict(name=name, **e))
    finally:
        if writer:
            writer.close()
    if writer:
        (out / "fl.partial").replace(out / "fl.parquet")
        pq.write_table(pa.Table.from_pylist(meta, schema=META), out / "meta.parquet")
    pq.write_table(pa.Table.from_pylist(stars, schema=STARS), truth / "stars.parquet")
    pq.write_table(
        pa.Table.from_pylist(events, schema=EVENTS), truth / "events.parquet"
    )
    bins = []
    # Checkpoint JSON sorts keys. Keep the same bin order on fresh runs.
    for key, count in sorted(state["selection"].items()):
        k, m, e, d, result = key.split("/")
        bins.append(
            dict(
                kind=k,
                mag_lower=float(m),
                log_energy_lower=None if e == "missing" else float(e),
                duration_bin=d,
                result=result,
                count=count,
            )
        )
    schema = pa.schema(
        [
            ("kind", pa.string()),
            ("mag_lower", pa.float64()),
            ("log_energy_lower", pa.float64()),
            ("duration_bin", pa.string()),
            ("result", pa.string()),
            ("count", pa.int64()),
        ]
    )
    pq.write_table(
        pa.Table.from_pylist(bins, schema=schema), truth / "selection.parquet"
    )

    all_uses = Counter(e["flare_id"] for e in events)
    passes = Counter(e["flare_id"] for e in events if e["qualifies"])
    uses = [
        dict(flare_id=key, retained_events=count, qualified_events=passes[key])
        for key, count in sorted(all_uses.items())
    ]
    schema = pa.schema(
        [
            ("flare_id", pa.string()),
            ("retained_events", pa.int64()),
            ("qualified_events", pa.int64()),
        ]
    )
    pq.write_table(
        pa.Table.from_pylist(uses, schema=schema), truth / "donor_reuse.parquet"
    )

    def stats(counts):
        total = sum(counts.values())
        return dict(
            events=total,
            unique=len(counts),
            max_uses=max(counts.values(), default=0),
            top=[dict(flare_id=k, uses=n) for k, n in counts.most_common(10)],
        )

    result = {"retained": stats(all_uses), "qualified": stats(passes)}
    if state["config"].get("sampling") == "conditional":
        # One Lin target can be rendered with several different Seli shapes.
        result["qualified_targets"] = stats(
            Counter(e["target_flare_id"] for e in events if e["qualifies"])
        )
    return result
