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
from ispy.seasons.vetting import motion, skybot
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
    s = Settings(n_flares=8, seed=7)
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
    s = Settings(season_fraction=1e-8, seasons=6, format="parquet")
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
        Settings(n_flares=1.5)
    with pytest.raises(ValueError):
        Settings(n_flares=4, season_fraction=0.01)
    with pytest.raises(RuntimeError, match="Disk budget"):
        simulate(
            Settings(n_flares=4), out, fixture_cache, remote=None, max_disk_gb=0.01
        )
    with pytest.raises(ValueError, match="identical"):
        simulate(Settings(n_flares=5), out, fixture_cache, remote=None, resume=True)
    with pytest.raises(FileExistsError):
        simulate(Settings(n_flares=4), out, fixture_cache, remote=None)


def test_six_empty(fixture_cache, tmp_path):
    out = tmp_path / "empty"
    stats = simulate(
        Settings(season_fraction=1e-30, seasons=6), out, fixture_cache, remote=None
    )
    assert stats["processed"] == stats["intrinsic"] == 0
    assert len(pq.read_table(out / "truth/selection.parquet")) == 0
    assert len(pq.read_table(out / "fl.parquet")) == 0
