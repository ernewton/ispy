"""Offline tests. All pixel data, Git remotes, and templates here are synthetic."""

import json
import subprocess

import numpy as np
import pytest
from astropy.io import fits

pq = pytest.importorskip("pyarrow.parquet")
from ispy.seasons import Settings, simulate
from ispy.seasons.catalog import Catalog, FIELDS
from ispy.seasons.library import Library
from ispy.seasons.model import (
    COUNTS,
    KINDS,
    noise,
    integrate,
    longest_run,
    schedule,
    select,
)
from ispy.seasons.reference import SEQUENCE, checksum
from ispy.seasons.vetting import EpochUnavailable, SkybotError, motion, skybot
from ispy.seasons.output import photometry


def test_wilson():
    assert np.allclose(COUNTS.sum(axis=1) / 1e6, [301, 180, 20], atol=0.6)
    assert noise(21) == pytest.approx(0.0128355)
    assert noise(21.0000001) == pytest.approx(noise(21))
    assert noise(25) == pytest.approx(0.424, abs=0.001)
    assert np.all(np.diff(noise(np.linspace(17, 25, 500))) > 0)
    assert noise(23) > noise(23, True)


def test_schedule():
    time, f = schedule(6)
    assert len(time) == 8385 * 6 and (f == "F146").sum() == 7891 * 6
    assert f[2] == "F213" and f[19] == "F087"
    assert longest_run(np.array([0, 1, 3, 4]), np.ones(4), 0.1, time) == 2
    assert longest_run(np.arange(8383, 8387), np.ones(4), 0.1, time) == 2
    assert longest_run(np.arange(3, 7), np.array([3.0, 3, 3, 3]), 1.0, time) == 4
    assert longest_run(np.arange(3, 7), np.array([4.0, np.nan, 4, 4]), 1.0, time) == 2


def test_integral_and_measured():
    t = np.array([-60.0, 0.0, 160.0, 1900.0])
    y = np.array([0.0, 3.0, 0.9, 0.0])
    assert integrate(t, y, np.arange(-550, 2500, 55)).sum() * 55 == pytest.approx(1.0)
    time, f = schedule()
    x = np.zeros_like(time)
    x[3:7] = 1.0
    lengths, m = select(time, f, x, [np.arange(3, 7)], 0.01, 7)
    assert lengths == [(4, 4)]
    assert np.all(m[2:6] > 0.03)
    assert select(time, f, x, [np.arange(3, 6)], 0.01, 7)[1] is None
    _, m2 = select(time, f, x, [np.arange(3, 7), np.arange(10, 13)], 0.01, 7)
    np.testing.assert_array_equal(m, m2)


def test_photometry_nan():
    table = photometry(
        "x",
        np.arange(4.0),
        np.array(["F146", "F146", "F213", "F087"]),
        np.array([0.1, -1.2]),
        {"F146": 19.0, "sigma": 0.01},
    )
    assert table["mag"][0].as_py() == pytest.approx(19 - 2.5 * np.log10(1.1))
    assert np.isnan(table["mag"].to_numpy()[1:]).all()


def test_motion():
    t = np.arange(41)
    ev = (t >= 15) & (t <= 25)
    y, x = np.indices((11, 11))

    def classify(v, offset=0, match=""):
        cube = np.random.default_rng(5).normal(0, 0.1, (41, 11, 11))
        for j in t[ev]:
            cube[j] += 50 * np.exp(
                -((x - 5 - offset - v * (j - 20)) ** 2 + (y - 5) ** 2) / 1.8
            )
        return motion(cube, ev, [5, 5], t, match)[0]

    assert classify(0) == "clean"
    assert classify(0.3) == "unknown_moving_object"
    assert classify(0.3, match="asteroid") == "known_moving_object"
    assert classify(0, 2) == "neighbor_contamination"
    assert classify(0, match="asteroid") == "ambiguous"


def record(key, label="clean"):
    return dict(
        zip(
            FIELDS,
            [key, "42", "1", "1454.1", label, "", "0", "1", "2026-01-01", "test"],
        )
    )


def test_git_catalog(tmp_path):
    remote = tmp_path / "remote"
    subprocess.run(["git", "init", "-q", "-b", "classifications", remote], check=True)
    subprocess.run(
        [
            "git",
            "-C",
            remote,
            "-c",
            "user.name=test",
            "-c",
            "user.email=test@example.org",
            "commit",
            "-q",
            "--allow-empty",
            "-m",
            "init",
        ],
        check=True,
    )
    subprocess.run(["git", "-C", remote, "checkout", "-q", "--detach"], check=True)
    a, b = [Catalog(tmp_path / name, str(remote)) for name in ("a", "b")]
    a.add(record("one"))
    b.add(record("two"))
    assert a.sync(True) and not a.pending()
    assert b.sync(True) and b.lookup("one")["classification"] == "clean"
    assert a.sync(True) and a.lookup("two")["tic_id"] == "42"
    a.add(record("three", "ambiguous"))
    b.add(record("three"))
    a.sync(True)
    with pytest.warns(UserWarning, match="Conflicting"):
        b.sync(True)
    assert b.lookup("three")["reason"] == "conflicting records"
    assert b.pending() == 1
    revision = record("three", "ambiguous")
    revision["vetting_version"] = "2"
    b.add(revision)
    assert b.sync(True) and not b.pending()
    assert a.sync(True) and a.lookup("three")["vetting_version"] == "2"


@pytest.fixture
def fixture_cache(tmp_path):
    ref = tmp_path / "cache" / "reference"
    ref.mkdir(parents=True)
    rows = {}
    db = Catalog(ref.parent, None)
    snips = ref.parent / "snippets"
    snips.mkdir()
    for n, k in enumerate(KINDS):
        key = f"lin24-{n + 1}"
        db.add(record(key), False)
        # Deliberately bright, long synthetic pulses, so the unit test needs few draws.
        np.savez(
            snips / (key + "-v1.npz"),
            seconds=[-100.0, 0.0, 6000.0, 6800.0],
            excess=[0.0, 1.0, 0.8, 0.0],
        )
        rows[k] = np.array([[n + 1, 42, 12.0, 1.0, 35.45, 1454.0, 1454.1, 1454.2, 0.0]])
    np.savez(ref / "templates.npz", **rows)
    np.savez(
        ref / "spectra.npz",
        **{
            str(t): np.array([[0.0, 6.0, 0.6, 1.0e29], [6.0, 8.0, 0.5, 1.0e29]])
            for _, t, _ in SEQUENCE
        },
    )
    (ref / "reference.json").write_text(
        json.dumps(
            {"wilson": {}, "sha256": {p.name: checksum(p) for p in ref.glob("*.npz")}}
        )
    )
    return ref.parent


def test_exact_resume_and_formats(fixture_cache, tmp_path):
    s = Settings(source="tess", n_flares=8, seed=7)
    out = tmp_path / "resume"
    with pytest.raises(RuntimeError, match="host limit"):
        simulate(s, out, fixture_cache, max_hosts=1, remote=None)
    stats = simulate(s, out, fixture_cache, resume=True, remote=None)
    simulate(s, tmp_path / "full", fixture_cache, remote=None)
    assert stats["qualified"] == 8 and stats["retained"] <= 8
    assert (
        stats["intrinsic"]
        == stats["undetectable"] + 8 + stats["overflow"] + stats["unsupported"]
    )
    assert stats["intrinsic"] == sum(
        pq.read_table(out / "truth/selection.parquet")["count"].to_pylist()
    )
    events = pq.read_table(out / "truth/events.parquet")
    assert events["qualifies"].to_pylist().count(True) == 8
    assert events.equals(pq.read_table(tmp_path / "full/truth/events.parquet"))
    f = pq.read_table(out / "fl.parquet")
    assert f.column_names == ["name", "JD", "mag", "mag_error", "filter"]
    assert len(f) == 8385 * stats["retained"]
    assert pq.read_table(out / "meta.parquet").column_names == [
        "name",
        "filename",
        "vartype",
    ]
    with fits.open(out / "fits/FL_000000001.fits") as hdus:
        assert len(hdus) == 2 and hdus[1].header["ECOLOR"] == -999
        d = hdus[1].data
        assert d.names == [
            "datetime",
            "x",
            "y",
            "bsf",
            "bsf_err",
            "dia_flux",
            "dia_flux_err",
        ]
        assert len(d) == 7891
        np.testing.assert_allclose(d["bsf"], 1 + d["dia_flux"])
        mag = pq.read_table(out / "truth/stars.parquet")["F146"][0].as_py()
        m = f["mag"].to_numpy()[:8385][schedule()[1] == "F146"]
        np.testing.assert_allclose(10 ** (-0.4 * (m - mag)), d["bsf"], atol=1e-12)


def test_fraction(fixture_cache, tmp_path):
    s = Settings(source="tess", season_fraction=1e-8, seasons=6, format="parquet")
    stats = simulate(s, tmp_path / "six", fixture_cache, remote=None)
    assert stats["processed"] <= stats["stars_sampled"]
    assert stats["qualified"] >= stats["retained"]
    assert (
        len(pq.read_table(tmp_path / "six/fl.parquet")) == stats["retained"] * 6 * 8385
    )


def test_same_class_and_cache(fixture_cache):
    with np.load(fixture_cache / "reference/templates.npz") as f:
        lib = Library(fixture_cache, dict(f), Catalog(fixture_cache, None), 3)
    rng = np.random.default_rng(123)
    assert lib.choose("K", 35.2, rng)[0][0] == 2
    assert lib.choose("K", 35.0, rng) is None
    assert lib.catalog.hits == 1
    lib.close()


def test_skybot(monkeypatch):
    from unittest.mock import Mock
    from astropy.wcs import WCS

    wcs = WCS(naxis=2)
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    wcs.wcs.crpix = [3.0, 3.0]
    wcs.wcs.crval = [15.0, -1.0]
    wcs.wcs.cdelt = [-21 / 3600.0, 21 / 3600.0]
    fake = Mock()
    fake.return_value.status_code = 200
    fake.return_value.json.return_value = [
        {
            "RA (hms)": "01 00 00",
            "DEC (dms)": "-01 00 00",
            "Name": "example",
            "Err (arcsec)": 0.1,
            "dRA (arcsec/h)": 4.0,
            "dDEC (arcsec/h)": 2.0,
        }
    ]
    monkeypatch.setattr("ispy.seasons.vetting.requests.get", fake)
    args = (15.0, -1.0, np.array([2459000.0, 2459000.01]), wcs, np.eye(5, dtype=bool))
    assert skybot(*args) == "example"
    assert fake.call_args.kwargs["params"]["-observer"] == "C57"
    monkeypatch.setattr("ispy.seasons.vetting.time.sleep", lambda _: None)
    fake.return_value.json.return_value = {"error": "test"}
    with pytest.raises(ValueError, match="SkyBoT"):
        skybot(*args)
    fake.return_value.status_code = 204
    assert skybot(*args) == ""


def test_revet(fixture_cache, monkeypatch):
    from ispy.seasons.library import revet
    from unittest.mock import Mock

    check = Mock(return_value=(record("lin24-1", "ambiguous"), None))
    monkeypatch.setattr("ispy.seasons.library.inspect", check)
    result = revet(fixture_cache, "lin24-1", None)
    assert result["record"]["vetting_version"] == "2"
    db = Catalog(fixture_cache, None)
    assert db.lookup("lin24-1")["classification"] == "ambiguous"
    with np.load(fixture_cache / "reference/templates.npz") as f:
        lib = Library(fixture_cache, dict(f), db, 3)
    assert lib.choose("M", 35.45, np.random.default_rng(42)) is None
    lib.close()
    check.assert_called_once()
    assert (
        db.db.execute(
            "SELECT COUNT(*) FROM records WHERE flare_id='lin24-1'"
        ).fetchone()[0]
        == 2
    )


def test_failed_inspection_not_cached(fixture_cache, monkeypatch):
    from unittest.mock import Mock

    check = Mock(side_effect=OSError("archive offline"))
    monkeypatch.setattr("ispy.seasons.library.inspect", check)
    monkeypatch.setattr("ispy.seasons.library.time.sleep", lambda *_: None)
    db = Catalog(fixture_cache, None)
    lib = Library(fixture_cache, {}, db, 3)
    with pytest.raises(OSError):
        lib.fetch([5])
    lib.close()
    assert check.call_count == 3 and db.lookup("lin24-5") is None


def test_resource_and_resume_guards(fixture_cache, tmp_path):
    out = tmp_path / "stop"
    with pytest.raises(ValueError):
        Settings(source="tess", n_flares=1.5)
    with pytest.raises(ValueError):
        Settings(source="tess", n_flares=4, season_fraction=0.01)
    with pytest.raises(RuntimeError, match="Disk budget"):
        simulate(
            Settings(source="tess", n_flares=4),
            out,
            fixture_cache,
            remote=None,
            max_disk_gb=0.01,
        )
    with pytest.raises(ValueError, match="identical"):
        simulate(
            Settings(source="tess", n_flares=5),
            out,
            fixture_cache,
            remote=None,
            resume=True,
        )
    with pytest.raises(FileExistsError):
        simulate(Settings(source="tess", n_flares=4), out, fixture_cache, remote=None)


def test_six_empty(fixture_cache, tmp_path):
    out = tmp_path / "empty"
    stats = simulate(
        Settings(source="tess", season_fraction=1e-30, seasons=6),
        out,
        fixture_cache,
        remote=None,
    )
    assert stats["processed"] == stats["intrinsic"] == 0
    assert len(pq.read_table(out / "truth/selection.parquet")) == 0
    assert len(pq.read_table(out / "fl.parquet")) == 0


def test_skybot_retries_only_incomplete_epoch(monkeypatch):
    from unittest.mock import Mock

    missing = Mock(status_code=200)
    missing.json.return_value = {
        "status": 200,
        "flag": -1,
        "message": "SkyBoT asteroid conesearch -> Bad request: Epoch 2459065.1974 not spanned by SkyBoT database",
    }
    empty = Mock(status_code=204)
    get = Mock(side_effect=[empty, missing, missing, empty])
    sleep = Mock()
    monkeypatch.setattr("ispy.seasons.vetting.requests.get", get)
    monkeypatch.setattr("ispy.seasons.vetting.time.sleep", sleep)
    times = np.array([2459065.168, 2459065.1974])
    assert skybot(121.0, -63.0, times, None, np.eye(4)) == ""
    assert [c.kwargs["params"]["-ep"] for c in get.call_args_list] == [times[0]] + [
        times[1]
    ] * 3
    assert sleep.call_count == 2


def test_skybot_gap_is_not_a_veto_or_clean_label(tmp_path, monkeypatch):
    from unittest.mock import Mock

    bad = Mock(status_code=200)
    bad.json.return_value = {
        "flag": -1,
        "message": "Epoch 2459516.6157 not spanned by SkyBoT database",
    }
    get = Mock(return_value=bad)
    monkeypatch.setattr("ispy.seasons.vetting.requests.get", get)
    monkeypatch.setattr("ispy.seasons.vetting.time.sleep", lambda _: None)
    db = Catalog(tmp_path, None)
    rows = {"K": np.array([[99, 10, 0, 0, 34.0]])}
    lib = Library(tmp_path, rows, db, 3)

    def inspect(*_):
        skybot(56.0, 24.0, np.array([2459516.6157]), None, np.eye(4))
        pytest.fail("No successful query")

    monkeypatch.setattr("ispy.seasons.library.inspect", inspect)
    with (
        pytest.warns(UserWarning, match="SkyBoT epoch"),
        pytest.raises(EpochUnavailable, match="lin24-99"),
    ):
        lib.choose("K", 34.0, np.random.default_rng(3))
    lib.close()
    assert get.call_count == 5 and db.lookup("lin24-99") is None and db.pending() == 0


@pytest.mark.parametrize("first_missing", [True, False])
def test_skybot_other_donor(tmp_path, monkeypatch, first_missing):
    db = Catalog(tmp_path, None)
    rows = {"M": np.array([[51, 1, 0, 0, 34.0], [52, 2, 0, 0, 34.0]])}
    lib = Library(tmp_path, rows, db, 3, workers=2)
    rng = np.random.default_rng(42)
    group = next(lib.candidates("M", 34.0))
    first = np.random.default_rng(42).permutation(group)[0]
    missing = rows["M"][first if first_missing else 1 - first, 0]

    def inspect(row, folder, known):
        if row[0] == missing:
            if first_missing:
                raise EpochUnavailable("test")
            raise SkybotError("unavailable prefetch")
        return record(f"lin24-{int(row[0])}"), (
            np.array([0, 1, 2]),
            np.array([0, 1, 0]),
        )

    monkeypatch.setattr("ispy.seasons.library.inspect", inspect)
    if first_missing:
        with pytest.warns(UserWarning, match="SkyBoT epoch"):
            chosen = lib.choose("M", 34.0, rng)
    else:
        chosen = lib.choose("M", 34.0, rng)
    lib.close()
    assert chosen[0][0] != missing and db.lookup(f"lin24-{int(missing)}") is None
    assert db.pending() == 1


def test_skybot_resume_does_not_count_failures(fixture_cache, tmp_path, monkeypatch):
    from unittest.mock import Mock

    out = tmp_path / "paused"
    settings = Settings(source="tess", n_flares=5)
    real_fetch = Library.fetch
    monkeypatch.setattr(
        Library, "fetch", Mock(side_effect=EpochUnavailable("temporary gap"))
    )
    with (
        pytest.warns(UserWarning, match="SkyBoT epoch"),
        pytest.raises(EpochUnavailable),
    ):
        simulate(settings, out, fixture_cache, remote=None)
    saved = json.loads((out / "checkpoint.json").read_text())
    assert saved["processed"] == 0 and not saved["selection"]
    monkeypatch.setattr(Library, "fetch", real_fetch)
    result = simulate(settings, out, fixture_cache, resume=True, remote=None)
    assert result["qualified"] == 5 and result["unsupported"] == 0
    assert (
        result["intrinsic"]
        == result["qualified"] + result["overflow"] + result["undetectable"]
    )


def test_cutout_uses_only_verified_rows(monkeypatch):
    from io import BytesIO
    from ispy.seasons import cutout

    t = 1000.0 + (np.arange(2000) + 0.5) / 720
    primary = fits.PrimaryHDU()
    primary.header.update(TICID=42, SECTOR=1)
    table = fits.BinTableHDU.from_columns(
        [
            fits.Column(name="TIME", format="D", array=t),
            fits.Column(name="FLUX", format="10E", array=np.zeros((len(t), 10))),
        ]
    )
    table.header.update(TSTART=1000.0, TIMEDEL=1 / 720)
    aperture = fits.ImageHDU(np.eye(5))
    stream = BytesIO()
    fits.HDUList([primary, table, aperture]).writeto(stream)
    raw = stream.getvalue()
    calls = []

    def read(session, url, lo, hi):
        calls.append(hi - lo)
        return raw[lo:hi], len(raw)

    monkeypatch.setattr(cutout, "_read", read)
    with cutout.window("test", 42, 1, 1001.0, 0.05) as hdus:
        subset = hdus[1].data["TIME"]
        np.testing.assert_array_equal(
            subset[abs(subset - 1001.0) <= 0.05], t[abs(t - 1001.0) <= 0.05]
        )
        np.testing.assert_array_equal(hdus[2].data, aperture.data)
    assert len(calls) == 3 and sum(calls) < len(raw)
    assert cutout.window("test", 43, 1, 1001.0, 0.05) is None
    # A bad row-time estimate must trigger full-file fallback.
    table.header.update(TSTART=1000.2)
    stream = BytesIO()
    fits.HDUList([primary, table, aperture]).writeto(stream)
    raw = stream.getvalue()
    assert cutout.window("test", 42, 1, 1001.0, 0.05) is None


def test_warmup_reuse_and_legacy_checkpoint(fixture_cache, monkeypatch, tmp_path):
    from ispy.seasons import warmup
    from unittest.mock import Mock

    settings = Settings(source="tess", n_flares=5, seed=42)
    db = Catalog(fixture_cache, None)
    with db.db:
        db.db.execute("DELETE FROM records WHERE flare_id='lin24-1'")
        db.db.execute("DELETE FROM records WHERE flare_id='lin24-2'")

    def inspect(row, cache, known):
        return record(f"lin24-{int(row[0])}"), (
            np.array([-100.0, 0.0, 6000.0, 6800.0]),
            np.array([0.0, 1.0, 0.8, 0.0]),
        )

    check = Mock(side_effect=inspect)
    monkeypatch.setattr("ispy.seasons.library.inspect", check)
    assert warmup(settings, fixture_cache, status_only=True)["remaining"] == 2
    check.assert_not_called()
    assert warmup(settings, fixture_cache, remote=None, limit=1)["remaining"] == 1
    summary = warmup(settings, fixture_cache, remote=None)
    assert summary["remaining"] == 0 and check.call_count == 2
    assert sum(c["ready"] for c in summary["by_class"].values()) == 3
    other = Settings(source="tess", n_flares=5, seed=53, pool_seed=42)
    assert warmup(other, fixture_cache, remote=None)["attempts"] == 0
    out = tmp_path / "legacy"
    with pytest.raises(RuntimeError, match="host limit"):
        simulate(settings, out, fixture_cache, max_hosts=1, remote=None)
    path = out / "checkpoint.json"
    state = json.loads(path.read_text())
    del state["config"]["pool_seed"]
    del state["config"]["source"]
    path.write_text(json.dumps(state))
    result = simulate(settings, out, fixture_cache, remote=None, resume=True)
    assert result["qualified"] == 5 and result["session"]["seconds_per_qualified"] > 0
    assert check.call_count == 2


def test_pool_matches_live_candidates(tmp_path):
    rng = np.random.default_rng(4)
    rows = {k: np.zeros((1200, 9)) for k in KINDS}
    for r in rows.values():
        r[:, 0] = np.arange(len(r))
        r[:, 4] = np.sort(rng.uniform(31.0, 37.0, len(r)))
    lib = Library(tmp_path, rows, Catalog(tmp_path, None), 42, pool=4)
    pool = {(k, int(row[0])) for k, row in lib.pool_rows(32, 36)}
    assert all(
        (k, i) in pool
        for k in KINDS
        for e in np.linspace(32.0, 36.0, 50)
        for group in lib.candidates(k, e)
        for i in group
    )
    lib.close()


@pytest.mark.parametrize(
    "decision,queries",
    [
        ("clean", 1),
        ("ambiguous", 0),
        ("neighbor_contamination", 0),
        ("unknown_moving_object", 1),
    ],
)
def test_only_conclusive_pixel_rejections_skip_skybot(
    tmp_path, monkeypatch, decision, queries
):
    from types import SimpleNamespace
    from unittest.mock import Mock
    from ispy.seasons import vetting

    t = 1500.0 + np.arange(-40, 41) / 720.0
    data = np.ones((len(t), 3, 3))
    data[40, 1, 1] += 1.0
    pixels = SimpleNamespace(
        time=SimpleNamespace(btjd=t),
        flux=SimpleNamespace(value=data),
        pipeline_mask=np.ones((3, 3), dtype=bool),
        quality_mask=np.ones(len(t), dtype=bool),
        hdu=[None, SimpleNamespace(data={"TIMECORR": np.zeros(len(t))})],
        pos_corr1=np.zeros(len(t)),
        pos_corr2=np.zeros(len(t)),
        sector=7,
        wcs=SimpleNamespace(all_world2pix=lambda *_: (1, 1)),
    )
    query = Mock(return_value="")
    monkeypatch.setattr(vetting, "pixels", lambda *_: pixels)
    monkeypatch.setattr(vetting, "skybot", query)
    monkeypatch.setattr(vetting, "motion", lambda *_: (decision, 0.0, "pixel test"))
    rec, _ = vetting.inspect(
        [4, 42, 15.0, 10.0, 34.0, 1499.995, 1500.0, 1500.005, 0.0], tmp_path
    )
    assert rec["classification"] == decision
    assert query.call_count == queries
