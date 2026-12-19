"""Read a verified subset of rows from a public SPOC target pixel FITS file."""

from io import BytesIO

import numpy as np
import requests
from astropy.io import fits


def _block(n):
    return ((n + 2879) // 2880) * 2880


def _read(session, url, lo, hi):
    # Streaming prevents servers ignoring Range from sending the entire file.
    header = {"Range": f"bytes={lo}-{hi - 1}", "Accept-Encoding": "identity"}
    with session.get(url, headers=header, timeout=(5, 15), stream=True) as response:
        interval = response.headers.get("Content-Range", "")
        if response.status_code != 206 or not interval.startswith(
            f"bytes {lo}-{hi - 1}/"
        ):
            raise ValueError("Archive does not support the requested FITS interval")
        chunk = response.content
        if len(chunk) != hi - lo:
            raise ValueError("Incomplete archive response")
        return chunk, int(interval.split("/")[-1])


def window(url, tic, sector, peak, width):
    """Fetch headers, local cadences and aperture. Return None if full file is needed.

    Row locations are estimates only. Accept a slice only when the actual raw
    times bracket the entire requested baseline, or reach the ends of the file.
    """
    with requests.Session() as session:
        raw, size = _read(session, url, 0, 32768)
        stream = BytesIO(raw)
        primary = fits.Header.fromfile(stream)
        table = fits.Header.fromfile(stream)
        offset = stream.tell()
        if (
            primary["TICID"] != tic
            or primary["SECTOR"] != sector
            or primary["NAXIS"] != 0
            or table["XTENSION"] != "BINTABLE"
            or table["PCOUNT"]
            or abs(table["TIMEDEL"] * 86400 - 120) > 0.1
        ):
            return None
        count, stride = table["NAXIS2"], table["NAXIS1"]
        aperture_start = offset + _block(count * stride)
        if not 0 < size - aperture_start <= 1024**2:
            return None
        dt = table["TIMEDEL"]
        center = int((peak - table["TSTART"]) / dt)
        pad = int(np.ceil(width / dt)) + 24
        first, last = max(0, center - pad), min(count, center + pad + 1)
        if first >= last or last - first >= count // 2:
            return None
        rows, size2 = _read(
            session, url, offset + first * stride, offset + last * stride
        )
        tail, size3 = _read(session, url, aperture_start, size)
        if size != size2 or size != size3:
            return None

    table["NAXIS2"] = last - first
    for name in ("CHECKSUM", "DATASUM"):
        table.remove(name, ignore_missing=True)
    payload = primary.tostring().encode("ascii") + table.tostring().encode("ascii")
    payload += rows.ljust(_block(len(rows)), b"\0") + tail
    hdus = fits.open(BytesIO(payload), memmap=False)
    t = hdus[1].data["TIME"]
    good = t[np.isfinite(t)]
    if (
        len(hdus) < 3
        or not len(good)
        or np.any(np.diff(good) <= 0)
        or (first and good[0] > peak - width)
        or (last < count and good[-1] < peak + width)
    ):
        hdus.close()
        return None
    return hdus


def remote_pixels(name, tic, sector, peak, width):
    """Use the AWS public TESS mirror, with the ordinary MAST path as fallback."""
    import lightkurve as lk

    digits = f"{tic:016d}"
    parts = "/".join(digits[i : i + 4] for i in range(0, 16, 4))
    url = f"https://stpubdata.s3.amazonaws.com/tess/public/tid/s{sector:04d}/{parts}/{name}"
    try:
        hdus = window(url, tic, sector, peak, width)
        if hdus is not None:
            tpf = lk.TessTargetPixelFile(hdus, quality_bitmask="hard")
            times = tpf.time.btjd
            if len(times) and times.min() <= peak <= times.max():
                return tpf
    except (
        requests.RequestException,
        OSError,
        ValueError,
        KeyError,
        IndexError,
        EOFError,
    ):
        pass
    return None
