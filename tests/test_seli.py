"""Small offline Lin and Seli releases. No live archive or public Git access."""

import csv
import filecmp
import json
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

pq = pytest.importorskip("pyarrow.parquet")

from ispy.seasons import Settings, audit, estimate, seli, simulate, warmup
from ispy.seasons.catalog import FIELDS, Catalog
from ispy.seasons.cli import main
from ispy.seasons.generator import Population, history
from ispy.seasons.model import KINDS, integrate, schedule
from ispy.seasons.output import BUFFER_BYTES, budget, export_reserve
from ispy.seasons.reference import LIN_DIGESTS, SEQUENCE, checksum
from ispy.seasons.vetting import SkybotError


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def blocked(*args, **kwargs):
        pytest.fail("Unexpected network operation")

    monkeypatch.setattr("requests.sessions.Session.request", blocked)
    monkeypatch.setattr(Catalog, "git", blocked)


def record(key, label="clean", version="1"):
    return dict(
        zip(
            FIELDS,
            [key, "42", "1", "1454.1", label, "", "0", version, "2026-01-01", "test"],
        )
    )


def host_line(tic, temperature, mag=14.205, distance=10):
    # Fixed-width Table 10. These defaults give L_TESS near 10^29 erg/s.
    return f"{tic:10}{'':39}{mag:6.3f} {temperature:>7}{'':9}{distance:10.5f}\n"


@pytest.fixture
def release(tmp_path, monkeypatch):
    ref = tmp_path / "cache" / "reference"
    ref.mkdir(parents=True)
    rows = {}
    x = np.arange(-18, 26)
    y = np.exp(-abs(x) / 12)
    table, times, fluxes = [ref / name for name in seli.FILES]
    with table.open("w") as f, times.open("w") as t, fluxes.open("w") as p:
        print("TIC,sector,peak_time,timescale,amplitude,ED,TESS_energy", file=f)
        for n, k in enumerate(KINDS):
            group = []
            for j in range(21):
                i = 100 * n + j + 1
                # The last event in each class appears only in Lin.
                end = 1454.075 if j == 20 else 1454.06
                group.append([i, 42 + i, 12.0, 1.0, 35.45, 1454.0, 1454.025, end, 0.0])
                if j == 20:
                    continue
                print(f"{42 + i},1,1454.025,2,1,1,1", file=f)
                print(*x, file=t)
                print(*y, file=p)
            rows[k] = np.array(group)
    monkeypatch.setattr(
        seli, "FILES", {p.name: checksum(p) for p in [table, times, fluxes]}
    )
    np.savez(ref / "templates.npz", **rows)
    hosts = ref / "lin10.txt"
    with hosts.open("w") as f:
        for k in KINDS:
            temps = [t for kind, t, _ in SEQUENCE if kind == k]
            for j, row in enumerate(rows[k]):
                f.write(host_line(int(row[1]), temps[j % len(temps)]))
    monkeypatch.setitem(LIN_DIGESTS, "lin10.txt", checksum(hosts))
    np.savez(
        ref / "spectra.npz",
        **{
            str(t): np.array([[0.0, 6.0, 0.6, 1.0e29], [6.0, 8.0, 0.5, 1.0e29]])
            for _, t, _ in SEQUENCE
        },
    )
    meta = {"wilson": {}, "sha256": {p.name: checksum(p) for p in ref.glob("*.npz")}}
    (ref / "reference.json").write_text(json.dumps(meta))
    info = seli.prepare_profiles(ref, rows)
    assert info["usable"] == info["matched"] == dict.fromkeys(KINDS, 20)
    assert seli.prepare_profiles(ref, rows) == info
    return ref.parent, rows, seli.load_profiles(ref, meta)[1]


def test_mutual_unique_tic_and_time():
    rows = np.zeros((5, 9))
    rows[:, 1] = [1, 2, 2, 3, 4]
    rows[:, 6] = [100, 101, 101.001, 102, 103]
    profiles = np.array(
        [
            [1, 100 + 119.99 / 86400],
            [2, 101],
            [3, 102],
            [3, 102.001],
            [4, 103 + 120.01 / 86400],
            [5, 100],
        ]
    )
    np.testing.assert_array_equal(seli.match(rows, profiles), [0, -1, -1, -1, -1, -1])
    assert (seli.match(rows[:0], profiles) == -1).all()


def test_scaled_profile_quality():
    row = np.zeros(9)
    row[[5, 7]] = [-240 / 86400, 240 / 86400]
    profile = [1, 0.0, 2.0]
    x = np.arange(-4, 5)
    y = np.maximum(0, 1 - np.abs(x) / 3)
    t, pulse = seli.extract(row, profile, x, y)
    np.testing.assert_allclose(t, [-300, -240, -120, 0, 120, 240, 300])
    assert pulse[0] == pulse[-1] == 0 and pulse[3] == pulse.max()
    for bad in (x[x != 0], x[x != 1], x[4:], x[::-1]):
        assert seli.extract(row, profile, bad, np.ones_like(bad)) is None
    assert seli.extract(row, profile, x, y * 0) is None
    assert seli.extract(row, [1, 0, 0], x, y) is None


def test_uncapped_library_and_conditional_durations(release):
    cache, rows, bank = release
    db = Catalog(cache, None)
    db.add(record("lin24-1", "ambiguous"))
    db.add(record("lin24-2", "unknown_moving_object"))
    db.add(record("lin24-2", "clean", "2"))
    s = Settings(n_flares=5)
    lib = seli.ProfileLibrary(rows, bank, s, db)
    assert warmup(s, cache)["available"] == {"M": 19, "K": 20, "G": 20}
    assert lib.snapshot["audited_clean"] == 1 and lib.versions["lin24-2"] == 2
    assert lib.snapshot["excluded"] == {"ambiguous": 1}
    rng = np.random.default_rng(123)
    assert {round(lib.duration("K", 35.45, rng)) for _ in range(500)} == {5184, 6480}
    assert lib.choose("M", 35.45, 15000, rng) is None
    assert lib.choose("K", 35.05, 5184, rng) is None
    row, (t, y), meta = lib.choose("K", 35.25, 6480, rng)
    assert 101 <= row[0] <= 120 and meta["wider_match"]
    assert meta["time_scale"] == pytest.approx(1.25)
    assert (t[-1] - t[0]) == pytest.approx(6480 + 120)
    assert integrate(t, y, np.arange(-5000, 5050, 55)).sum() * 55 == pytest.approx(1.0)
    assert not lib.choose("G", 35.45, 5184, rng)[2]["wider_match"]
    with pytest.raises(ValueError, match="only"):
        Settings(n_flares=5, templates_per_bin=1)


def test_offline_run_and_snapshot_guard(release, tmp_path):
    cache, rows, _ = release
    s = Settings(n_flares=5)
    out = tmp_path / "pilot"
    with pytest.raises(RuntimeError, match="host limit"):
        simulate(s, out, cache, max_hosts=1)
    report = simulate(s, out, cache, resume=True)
    assert (
        report["session"]["donor_fetches"]
        == report["session"]["donor_wait_seconds"]
        == 0
    )
    assert report["qualified"] == 5
    assert report["config"]["sampling"] == "conditional"
    assert all(report["reference"]["conditioning"]["pool_sizes"].values())
    assert (
        report["intrinsic"]
        == 5 + report["overflow"] + report["undetectable"] + report["unsupported"]
    )
    assert report["intrinsic"] == sum(
        pq.read_table(out / "truth/selection.parquet")["count"].to_pylist()
    )
    events = pq.read_table(out / "truth/events.parquet").to_pylist()
    assert sum(e["qualifies"] for e in events) == 5
    assert all(
        e["source"] == "seli" and e["seli_row"] and e["vetting_version"] is None
        for e in events
    )
    assert all(
        e["duration_s"] == pytest.approx(e["target_duration_s"] + 120) for e in events
    )
    stars = {
        s["name"]: s for s in pq.read_table(out / "truth/stars.parquet").to_pylist()
    }
    for e in events:
        star = stars[e["name"]]
        assert abs(e["target_temperature"] - star["temperature"]) <= 200
        assert e["target_L_TESS"] == pytest.approx(star["L_TESS"], rel=0.01)
        target_id = int(e["target_flare_id"].split("-")[-1])
        row = rows[star["kind"]][target_id % 100 - 1]
        assert e["target_tic"] == row[1] and e["log_energy"] == row[4]
        assert e["target_duration_s"] == pytest.approx(86400 * (row[7] - row[5]))
    reuse = pq.read_table(out / "truth/donor_reuse.parquet").to_pylist()
    assert sum(e["retained_events"] for e in reuse) == len(events)
    assert sum(e["qualified_events"] for e in reuse) == 5
    assert report["donor_reuse"]["qualified"]["max_uses"] == max(
        e["qualified_events"] for e in reuse
    )
    assert report["donor_reuse"]["retained"]["unique"] == len(reuse)
    assert report["donor_reuse"]["qualified_targets"]["events"] == 5
    assert (
        sum(sum(x.values()) for x in report["by_temperature"].values())
        == report["intrinsic"]
    )
    assert simulate(s, out, cache, resume=True) == report
    with pytest.raises(ValueError, match="Cannot mix"):
        simulate(Settings(n_flares=5, source="tess"), out, cache, resume=True)
    Catalog(cache, None).add(record("lin24-1", "neighbor_contamination"))
    with pytest.raises(ValueError, match="identical settings"):
        simulate(s, out, cache, resume=True)


def test_conditional_draws_keep_joint_rows(release, monkeypatch):
    cache, rows, bank = release
    db = Catalog(cache, None)
    db.add(record("lin24-6", "ambiguous"))
    ref = cache / "reference"
    table = ref / "lin10.txt"
    table.write_text(
        host_line(43, 3200)  # inclusive 200 K boundary
        + host_line(44, 3201)
        + host_line(45, 3000, mag=12)  # too luminous
        + host_line(46, 3000, mag=16)  # too faint
        + host_line(47, "")  # unmeasured temperature
        + host_line(48, 3000)  # veto
        + host_line(63, 3000)  # Lin event with no corresponding Seli profile
        + host_line(143, 3000)  # wrong class
    )
    monkeypatch.setitem(LIN_DIGESTS, "lin10.txt", checksum(table))
    rows["M"][-1, 4] = 35.49
    settings = Settings(n_flares=1)
    pop = Population(settings, rows, dict(np.load(ref / "spectra.npz")))
    lib = seli.ProfileLibrary(rows, bank, settings, db)
    info = lib.condition(table, pop.spectra)
    assert info["pool_sizes"]["3000"] == 2
    assert lib.pools[3000].tolist() == [0, 20]
    assert info["pool_sizes"]["3800"] == 0
    assert lib.can_span_four
    rng = np.random.default_rng(7)
    monkeypatch.setattr(
        pop,
        "star",
        lambda *args: {
            "kind": "M",
            "temperature": 3000,
            "L_TESS": 1e29,
            "color_factor": 0.5,
            "sigma": 0.01,
        },
    )
    monkeypatch.setattr(pop, "count", lambda *args: 30)
    _, events, _, _ = history(pop, lib, rng, 0, 0, *schedule())
    assert len(events) == 30
    assert {
        (e["target_tic"], e["log_energy"], round(e["target_duration_s"]))
        for e in events
    } == {(43, 35.45, 5184), (63, 35.49, 6480)}
    assert all(e["donor_tic"] != 63 for e in events)


def test_empty_target_pools_keep_denominator(release, tmp_path, monkeypatch):
    cache, _, _ = release
    path = cache / "reference/lin10.txt"
    path.write_text(host_line(43, 3000, mag=7))
    with pytest.raises(ValueError, match="lin10.txt"):
        simulate(Settings(n_flares=1), tmp_path / "changed", cache)
    monkeypatch.setitem(LIN_DIGESTS, "lin10.txt", checksum(path))
    with pytest.raises(ValueError, match="span four"):
        simulate(Settings(n_flares=1), tmp_path / "empty", cache)
    out = tmp_path / "fraction"
    result = simulate(Settings(season_fraction=1e-7), out, cache)
    assert result["unsupported"] == result["intrinsic"] > 0
    counts = pq.read_table(out / "truth/selection.parquet").to_pylist()
    assert all(row["log_energy_lower"] is None for row in counts)
    assert result["donor_reuse"]["qualified_targets"]["unique"] == 0


def test_previous_sampling_checkpoint(release, tmp_path):
    cache, _, _ = release
    out = tmp_path / "legacy"
    s = Settings(n_flares=5, sampling="class")
    (cache / "reference/lin10.txt").unlink()
    with pytest.raises(RuntimeError, match="host limit"):
        simulate(s, out, cache, max_hosts=1)
    checkpoint = out / "checkpoint.json"
    state = json.loads(checkpoint.read_text())
    state["config"].pop("sampling")
    state.pop("by_temperature")
    checkpoint.write_text(json.dumps(state))
    with pytest.raises(ValueError, match="Cannot mix sampling"):
        simulate(replace(s, sampling="conditional"), out, cache, resume=True)
    assert json.loads(checkpoint.read_text()) == state
    report = simulate(s, out, cache, resume=True)
    assert report["config"]["sampling"] == "class"
    events = pq.read_table(out / "truth/events.parquet").to_pylist()
    assert all(e["target_flare_id"] is None for e in events)
    assert any(e["log_energy"] != 35.45 for e in events)
    with pytest.raises(ValueError, match="sampling"):
        Settings(n_flares=1, sampling="other")
    with pytest.raises(ValueError, match="requires"):
        Settings(n_flares=1, source="tess", sampling="conditional")


def test_six_season_fraction_cli(release, tmp_path):
    cache, _, _ = release
    out = tmp_path / "fraction"
    main(
        [
            "simulate",
            "--cache",
            str(cache),
            "--output",
            str(out),
            "--format",
            "parquet",
            "--season-fraction",
            "0.00000005",
            "--seasons",
            "6",
        ]
    )
    summary = json.loads((out / "summary.json").read_text())
    assert summary["config"]["source"] == "seli"
    assert summary["stars_sampled"] >= summary["processed"] > 0
    assert (
        pq.read_metadata(out / "fl.parquet").num_rows == summary["retained"] * 8385 * 6
    )


def test_disk_preview_and_fraction_cli(tmp_path, capsys):
    fraction = Settings(season_fraction=0.01)
    assert estimate(fraction)["reference_curves"] == 4000
    assert estimate(fraction)["planning_budget_gb"] < 10
    fraction = replace(fraction, sampling="class")
    plan = estimate(fraction)
    assert 15_000 < plan["reference_curves"] < 17_000
    assert plan["reference_only"] and plan["planning_budget_gb"] > 10
    assert plan["peak_allowance_gb"] == pytest.approx(
        plan["cache_allowance_gb"]
        + plan["staging_allowance_gb"]
        + plan["export_reserve_gb"]
    )
    assert plan["planning_budget_gb"] * 0.8 == pytest.approx(plan["peak_allowance_gb"])
    assert estimate(Settings(n_flares=1000))["reference_curves"] == 1000
    assert estimate(replace(fraction, format="parquet"))["planning_budget_gb"] < 10
    (tmp_path / "old-pixels").write_bytes(b"x" * 100_000)
    main(
        [
            "simulate",
            "--dry-run",
            "--sampling",
            "class",
            "--season-fraction",
            "0.01",
            "--max-disk-gb",
            "10",
            "--cache",
            str(tmp_path),
        ]
    )
    preview = json.loads(capsys.readouterr().out)
    assert preview["over_planning_budget"]
    assert preview["cache_allowance_gb"] == pytest.approx(
        plan["cache_allowance_gb"] + 0.0001
    )


def test_format_reserve_and_disk_errors(tmp_path, monkeypatch):
    # Reproduce the interrupted 1% run without writing gigabytes.
    monkeypatch.setattr(
        "shutil.disk_usage", lambda _: SimpleNamespace(free=100_000_000_000)
    )

    def check(used, extra):
        return budget(tmp_path, tmp_path, 10e9, extra, tracked=used)

    used = 2_586_258_565
    with pytest.raises(RuntimeError, match="Disk budget reached.*8.000 GB"):
        check(used, 5_415_503_050)
    assert check(used, export_reserve(8385, "parquet", 5763) + BUFFER_BYTES) == used
    projected = 3_300_000_000
    assert (
        check(projected, export_reserve(8385, "parquet", 16000) + BUFFER_BYTES)
        == projected
    )
    for fmt in ("fits", "both"):
        with pytest.raises(RuntimeError, match="Disk budget"):
            check(projected, export_reserve(8385, fmt, 16000) + BUFFER_BYTES)
    monkeypatch.setattr("shutil.disk_usage", lambda _: SimpleNamespace(free=1))
    with pytest.raises(RuntimeError, match="Insufficient filesystem space") as exc:
        check(0, BUFFER_BYTES)
    assert "Disk budget reached" not in str(exc.value)


@pytest.mark.parametrize("fmt", ["parquet", "fits"])
def test_resume_fraction_with_one_format(release, tmp_path, fmt):
    cache, _, _ = release
    out = tmp_path / "paused"
    original = Settings(season_fraction=1e-7, format="both")
    with pytest.raises(RuntimeError, match="host limit"):
        simulate(original, out, cache, max_hosts=6)
    before = json.loads((out / "checkpoint.json").read_text())
    assert before["retained"] > 0
    target = replace(original, format=fmt)
    with pytest.raises(ValueError, match="identical"):
        simulate(replace(target, seed=32), out, cache, resume=True)
    assert json.loads((out / "checkpoint.json").read_text()) == before
    report = simulate(target, out, cache, resume=True)
    assert report["session"]["active_hosts"] == report["processed"] - 6
    assert report["config"]["format"] == fmt
    assert (out / "fits").exists() == (fmt == "fits")
    assert (out / "fl.parquet").exists() == (fmt == "parquet")
    fresh = tmp_path / "fresh"
    full = simulate(target, fresh, cache)
    for key in ("intrinsic", "qualified", "retained", "donor_reuse", "by_class"):
        assert report[key] == full[key]
    for name in ("stars", "events", "selection", "donor_reuse"):
        path = f"truth/{name}.parquet"
        assert pq.read_table(out / path).equals(pq.read_table(fresh / path))
    curves = list(out.glob("fits/*.fits")) if fmt == "fits" else [out / "fl.parquet"]
    assert curves
    for path in curves:
        assert filecmp.cmp(path, fresh / path.relative_to(out), shallow=False)


def test_no_format_change_after_export_starts(release, tmp_path):
    cache, _, _ = release
    out = tmp_path / "partial-export"
    s = Settings(n_flares=5)
    with pytest.raises(RuntimeError, match="host limit"):
        simulate(s, out, cache, max_hosts=1)
    (out / "fl.partial").touch()
    with pytest.raises(ValueError, match="identical"):
        simulate(replace(s, format="parquet"), out, cache, resume=True)


def test_cache_integrity(release):
    cache, _, _ = release
    path = cache / "reference/seli.npz"
    path.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="changed"):
        warmup(Settings(n_flares=1), cache)
    path.unlink()
    with pytest.raises(ValueError, match="setup"):
        warmup(Settings(n_flares=1), cache)


@pytest.mark.parametrize("strategy", ["random", "stratified", "risk"])
def test_audit_reuses_decisions(release, tmp_path, monkeypatch, strategy):
    cache, _, _ = release
    calls = []

    def inspect(row, raw, known):
        assert known is None
        key = f"lin24-{int(row[0])}"
        calls.append(key)
        return record(key, "ambiguous"), None

    monkeypatch.setattr("ispy.seasons.library.inspect", inspect)
    s = Settings(n_flares=1, seed=3)

    def run(i):
        path = tmp_path / f"{i}.csv"
        result = audit(s, cache, path, count=9, strategy=strategy, remote=None)
        with path.open() as f:
            data = list(csv.DictReader(f))
        assert result["counts"] == {"ambiguous": 9}
        assert len({r["seli_row"] for r in data}) == 9
        if strategy == "stratified":
            assert {r["kind"] for r in data} == set(KINDS)
        return result["reused"], {r["flare_id"] for r in data}

    first = run(1)
    second = run(2)
    assert first[0] == 0 and second[0] == 9
    assert first[1] == second[1] == set(calls) and len(calls) == 9
    assert warmup(s, cache)["excluded"] == {"ambiguous": 9}


def test_audit_missing_service_is_unresolved(release, tmp_path, monkeypatch):
    cache, _, _ = release

    def unavailable(*args):
        raise SkybotError("offline test")

    monkeypatch.setattr("ispy.seasons.library.inspect", unavailable)
    report = audit(
        Settings(n_flares=1), cache, tmp_path / "offline.csv", count=2, remote=None
    )
    assert (
        report["counts"] == {"unresolved": 2} and report["pending_classifications"] == 0
    )
    assert warmup(Settings(n_flares=1), cache)["excluded"] == {}


def test_no_profiles_in_fraction_and_exact_guard(release, tmp_path):
    cache, _, bank = release
    db = Catalog(cache, None)
    for key in bank["lin"]:
        db.add(record(f"lin24-{key}", "neighbor_contamination"))
    with pytest.raises(ValueError, match="span four"):
        simulate(Settings(n_flares=5), tmp_path / "pilot", cache)
    report = simulate(Settings(season_fraction=1e-7), tmp_path / "fraction", cache)
    assert report["intrinsic"] == report["unsupported"] > 0
    assert report["qualified"] == report["undetectable"] == 0
    assert report["donor_reuse"]["qualified"]["max_uses"] == 0


def test_no_long_match(release):
    cache, rows, bank = release
    # All paired profiles are short. Only the unmatched targets are long.
    for k in KINDS:
        rows[k][:-1, 6:8] = [1454.001, 1454.003]
    library = seli.ProfileLibrary(
        rows, bank, Settings(n_flares=1), Catalog(cache, None)
    )
    assert not library.can_span_four


def test_clean_audit_without_local_snippets(release, tmp_path, monkeypatch):
    cache, _, bank = release
    db = Catalog(cache, None)
    for key in bank["lin"]:
        db.add(record(f"lin24-{key}"), False)

    def reject(*args):
        pytest.fail("Audit re-requested a completed donor")

    monkeypatch.setattr("ispy.seasons.library.inspect", reject)
    result = audit(
        Settings(n_flares=1), cache, tmp_path / "known.csv", count=5, remote=None
    )
    assert result["reused"] == 5 and result["counts"] == {"clean": 5}


def test_eligibility_conflicts(release):
    cache, _, _ = release
    db = Catalog(cache, None)
    db.add(record("lin24-2"))
    with pytest.warns(UserWarning, match="Conflicting"):
        db.add(record("lin24-2", "ambiguous"))
    s = Settings(n_flares=1)
    assert warmup(s, cache)["excluded"] == {"ambiguous": 1}
    db.add(record("lin24-2", "clean", "2"))
    assert warmup(s, cache)["excluded"] == {}
