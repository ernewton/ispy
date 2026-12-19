"""TESS template extraction and conservative contamination tests."""

import csv
import time
from datetime import datetime, timezone

import numpy as np
import requests
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.time import Time
from scipy.ndimage import gaussian_filter1d, shift

from .catalog import VERSION
from .cutout import remote_pixels
from .model import DATA
from .reference import download

SKYBOT = "https://ssp.imcce.fr/webservices/skybot/api/conesearch.php"


class SkybotError(ValueError):
    """The service did not provide a reliable result for this epoch."""


class EpochUnavailable(SkybotError):
    """SkyBoT explicitly reported a gap in its epoch coverage."""


def _skybot_epoch(params):
    """Retry one epoch, preserving all other successful queries for the donor."""
    # The same JD can intermittently return an error under HTTP 200, then a
    # valid list or 204. All three documented aliases refer to TESS.
    observers = ("C57", "@tess", "@-95", "C57", "@tess")
    for attempt, observer in enumerate(observers):
        delay = 2**attempt
        try:
            response = requests.get(
                SKYBOT, params={**params, "-observer": observer}, timeout=45
            )
            if response.status_code == 204:
                return []
            response.raise_for_status()
            objects = response.json()
            if isinstance(objects, list):
                return objects
            if isinstance(objects, dict):
                message = str(objects.get("message", "Unexpected SkyBoT error object"))
                if (
                    objects.get("flag") == -1
                    and "not spanned by skybot database" in message.lower()
                ):
                    raise EpochUnavailable(message)
                raise SkybotError(message)
            raise SkybotError("Unexpected JSON response")
        except (requests.RequestException, ValueError) as exc:
            detail = str(exc)[:250]
            stop = attempt == len(observers) - 1
            if isinstance(exc, requests.HTTPError) and exc.response is not None:
                status = exc.response.status_code
                if 400 <= status < 500 and status not in (408, 429):
                    stop = True
                retry_after = exc.response.headers.get("Retry-After", "")
                if retry_after.isdigit():
                    delay = max(delay, int(retry_after))
                    if delay > 60:
                        stop = True
                        detail += f" (retry after {delay} seconds)"
            if stop:
                error = (
                    EpochUnavailable
                    if isinstance(exc, EpochUnavailable)
                    else SkybotError
                )
                raise error(
                    f"SkyBoT failed at JD {params['-ep']:.8f} after {attempt + 1} attempt(s). "
                    f"{detail}. No classification saved. Retry with the same checkpoint."
                ) from exc
            time.sleep(delay)


def skybot(ra, dec, utc, wcs, aperture):
    """Hourly or finer tangent-plane tracks, with padding for uncertainty and PSF."""
    y, x = np.nonzero(aperture)
    hits = set()
    times = np.linspace(
        utc.min(), utc.max(), max(2, int(np.ceil(np.ptp(utc) * 24)) + 1)
    )
    for epoch in times:
        params = {
            "-ra": ra,
            "-dec": dec,
            "-ep": float(epoch),
            "-rd": max(0.15, max(aperture.shape) * 0.01),
            "-mime": "json",
            "-filter": 0,
            "-output": "basic",
            "-from": "ispy",
        }
        objects = _skybot_epoch(params)
        dt = (utc[abs(utc - epoch) <= 1 / 24] - epoch) * 24
        for obj in objects:
            pos = SkyCoord(
                obj.get("RA (hms)", obj.get("RA (hour)")),
                obj.get("DEC (dms)", obj.get("DEC (deg)")),
                unit=(u.hourangle, u.deg),
            )
            track = pos.spherical_offsets_by(
                float(obj["dRA (arcsec/h)"]) * dt * u.arcsec,
                float(obj["dDEC (arcsec/h)"]) * dt * u.arcsec,
            )
            cx, cy = wcs.world_to_pixel(track)
            margin = 1.5 + abs(float(obj["Err (arcsec)"])) / 21
            if not np.isfinite(margin) or not np.all(np.isfinite(cx + cy)):
                raise ValueError("Invalid SkyBoT positions or uncertainty")
            if ((cx[:, None] - x) ** 2 + (cy[:, None] - y) ** 2 <= margin**2).any():
                hits.add(str(obj["Name"]))
    return ",".join(sorted(hits))


def motion(cube, in_event, target, times, match):
    """Weighted linear vs fixed fit to difference-image centroids in aligned pixels."""
    ref = np.nanmedian(cube[~in_event], axis=0)
    diff = cube - ref
    scatter = 1.4826 * np.nanmedian(np.abs(diff[~in_event]), axis=0)
    y, x = np.indices(ref.shape)
    centroids = []
    for j in np.flatnonzero(in_event):
        mask = (diff[j] > 4 * scatter) & (scatter > 0) & np.isfinite(diff[j])
        if mask.sum() < 2:
            continue
        weights = diff[j][mask]
        snr = weights.sum() / np.linalg.norm(scatter[mask])
        centroids.append(
            (
                times[j],
                np.average(x[mask], weights=weights),
                np.average(y[mask], weights=weights),
                min(snr, 15.0),
            )
        )
    if len(centroids) < 3 or not np.all(np.isfinite(target)):
        return "ambiguous", 0.0, "weak or incomplete pixel signal"
    t, cx, cy, w = np.array(centroids).T
    a = np.column_stack((np.ones(len(t)), (t - t.mean()) / np.ptp(t)))
    c = np.column_stack((cx, cy))
    fixed = np.average(c, axis=0, weights=w**2)
    fit = np.linalg.lstsq(a * w[:, None], c * w[:, None], rcond=None)[0]
    chi0 = np.sum(((c - fixed) * w[:, None]) ** 2)
    chi1 = np.sum(((c - a @ fit) * w[:, None]) ** 2)
    significance = np.sqrt(max(0, chi0 - chi1) / max(1, chi1 / (2 * len(t) - 4)))
    if significance >= 5 and np.linalg.norm(fit[1]) >= 0.75:
        label = "known_moving_object" if match else "unknown_moving_object"
        return label, significance, "moving centroid"
    if np.linalg.norm(fixed - target) > 1:
        return "neighbor_contamination", significance, "off-target signal"
    if match or significance > 3:
        return "ambiguous", significance, "nearby object or possible motion"
    return "clean", significance, "stationary target"


def pixels(cache, tic, peak, sector=None, width=None):
    import lightkurve as lk

    # The published SPOC sector index avoids a MAST portal search per template.
    with (DATA / "sectors.csv").open() as handle:
        sectors = list(csv.reader(handle))[1:]
    n = sector or int(np.searchsorted([float(r[1]) for r in sectors], peak + 0.02))
    if 1 <= n <= len(sectors):
        _, _, prefix, suffix = sectors[n - 1]
        name = f"{prefix}{tic:016d}{suffix}"
        path = cache / name
        if width is not None and not path.exists():
            cutout = remote_pixels(name, int(tic), n, peak, width)
            if cutout is not None:
                return cutout
        url = (
            "https://mast.stsci.edu/api/v0.1/Download/file?uri=mast:TESS/product/"
            + name
        )
        try:
            download(path, url)
            tpf = lk.TessTargetPixelFile(str(path), quality_bitmask="hard")
            if (
                int(tpf.targetid) == tic
                and tpf.time.btjd.min() <= peak <= tpf.time.btjd.max()
            ):
                return tpf
        except (requests.RequestException, OSError, ValueError):
            pass
    found = lk.search_targetpixelfile(
        f"TIC {tic}", mission="TESS", author="SPOC", exptime=120, sector=sector
    )
    for i, row in enumerate(found.table):
        # MAST t_min/t_max are MJD. Allow for barycentric correction.
        if "t_min" in row.colnames and "t_max" in row.colnames:
            if (
                not float(row["t_min"]) - 0.05
                <= peak + 56999.5
                <= float(row["t_max"]) + 0.05
            ):
                continue
        tpf = found[i].download(download_dir=str(cache), quality_bitmask="hard")
        if (
            tpf is not None
            and int(tpf.targetid) == tic
            and tpf.time.btjd.min() <= peak <= tpf.time.btjd.max()
        ):
            return tpf
    raise RuntimeError(f"No suitable 120 s SPOC TPF for TIC {tic} at BTJD {peak}")


def inspect(row, cache, known=None):
    number, tic, ra, dec, _, start, peak, end, _ = row
    key = f"lin24-{int(number)}"
    width = max(2 * (end - start), 0.03)
    tpf = pixels(cache, int(tic), peak, int(known["sector"]) if known else None, width)
    t = tpf.time.btjd
    region = np.flatnonzero((abs(t - peak) <= width) & np.isfinite(t))
    times = t[region]
    event = (times >= start - 0.00006) & (times <= end + 0.00006)
    cube = tpf.flux.value[region].astype(float)
    mask = tpf.pipeline_mask
    label, sig, match, reason = "ambiguous", 0.0, "", "inadequate coverage"
    snippet = None
    baseline = np.abs(times - peak) > max(peak - start, end - peak) + 0.0015
    if (
        event.sum() >= 3
        and baseline.sum() >= 8
        and times[event][0] - start < 0.002
        and end - times[event][-1] < 0.002
        and np.diff(times[event]).max() <= 0.0021
        and mask.any()
        and (times[baseline] < start).any()
        and (times[baseline] > end).any()
    ):
        flux = np.nansum(cube[:, mask], axis=1)
        trend = np.polyval(
            np.polyfit(times[baseline] - peak, flux[baseline], 1), times - peak
        )
        y = gaussian_filter1d(flux[event] / trend[event] - 1, 0.7)
        if np.isfinite(y).all() and np.max(y) > 0:
            snippet = (
                np.r_[
                    (start - peak) * 86400 - 60,
                    (times[event] - peak) * 86400,
                    (end - peak) * 86400 + 60,
                ],
                np.r_[0.0, np.maximum(y, 0), 0.0],
            )
            if known:
                return known, snippet
            for frame, dx, dy in zip(
                cube, tpf.pos_corr1[region], tpf.pos_corr2[region]
            ):
                if np.isfinite(dx + dy):
                    frame[:] = shift(frame, (-dy, -dx), order=1, mode="nearest")
            target = np.array(tpf.wcs.all_world2pix(ra, dec, 0))
            # Test the pixels first. A track cannot rescue weak, off-target
            # or ambiguous signals. Only passing and moving cases need SkyBoT.
            label, sig, reason = motion(cube, event, target, times, "")
            if label in ("clean", "unknown_moving_object"):
                # Undo the per-cadence barycentric correction before querying a spacecraft observer.
                corr = tpf.hdu[1].data["TIMECORR"][tpf.quality_mask][region]
                utc = Time(times + 2457000 - corr, format="jd", scale="tdb").utc.jd
                if not np.isfinite(utc).all():
                    raise RuntimeError(f"Invalid timing for {key}")
                match = skybot(ra, dec, utc, tpf.wcs, mask)
                if match:
                    label, sig, reason = motion(cube, event, target, times, match)
            else:
                reason += " (pixel veto before SkyBoT)"
    record = dict(
        flare_id=key,
        tic_id=int(tic),
        sector=int(tpf.sector),
        peak_btjd=float(peak),
        classification=label,
        skybot_match=match,
        motion_significance=round(float(sig), 4),
        vetting_version=VERSION,
        classified_at=datetime.now(timezone.utc).isoformat(),
        reason=reason,
    )
    if known and snippet is None:
        raise RuntimeError(f"Previously vetted snippet now unavailable: {key}")
    return record, snippet
