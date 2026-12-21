"""Command-line entry point for the optional seasons package."""

import argparse
import json
import os
from pathlib import Path

from .audit import audit
from .catalog import REMOTE, Catalog
from .generator import Settings, estimate, simulate
from .reference import prepare
from .warmup import warmup


def main(args=None):
    parser = argparse.ArgumentParser(prog="roman-flares")
    cmds = parser.add_subparsers(dest="command", required=True)
    setup = cmds.add_parser(
        "setup", help="Prepare Lin tables, photometry and optional Seli profiles"
    )
    setup.add_argument("--flare-temp", type=float, default=9000)
    sync = cmds.add_parser(
        "sync", help="Refresh public catalog and retry pending batches"
    )
    revet = cmds.add_parser(
        "revet", help="Recheck one Lin donor and append a catalog revision"
    )
    revet.add_argument("--flare-id", required=True)
    run = cmds.add_parser(
        "simulate", help="Generate one or six seasons on a new output path"
    )
    warm = cmds.add_parser(
        "warmup",
        help="Inspect offline Seli coverage or fill the optional TESS pixel pool",
    )
    warm.add_argument(
        "--status-only",
        action="store_true",
        help="Report local pool coverage without network calls",
    )
    warm.add_argument("--limit", type=int, help="Maximum number of new donor attempts")
    review = cmds.add_parser(
        "audit", help="Optional TESS pixel and SkyBoT audit of matched Seli donors"
    )
    review.add_argument("--count", type=int, default=300)
    review.add_argument(
        "--strategy", choices=["random", "stratified", "risk"], default="random"
    )
    review.add_argument("--output", type=Path, required=True, help="New CSV path")
    for cmd in [setup, run, warm]:
        cmd.add_argument(
            "--source",
            choices=["seli", "tess"],
            default="seli",
            help="Offline Lin-Seli shapes (default) or individual TESS pixel downloads",
        )
    for cmd in [setup, sync, run, revet, warm, review]:
        cmd.add_argument(
            "--cache",
            type=Path,
            default=Path(os.environ.get("ISPY_CACHE", ".ispy-cache")),
        )
    for cmd in [sync, run, revet, warm, review]:
        cmd.add_argument(
            "--catalog-remote", default=os.getenv("ISPY_CATALOG_REMOTE", REMOTE)
        )
    for cmd in (run, warm, review):
        cmd.add_argument(
            "--no-sync",
            action="store_true",
            help="Use local index only, no Git network operations",
        )
        cmd.add_argument("--seed", type=int, default=42)
        cmd.add_argument("--log-min", type=float, default=32.0)
        cmd.add_argument("--log-max", type=float, default=36.0)
        cmd.add_argument("--max-disk-gb", type=float, default=50.0)
        cmd.add_argument("--workers", type=int, default=2)
    for cmd in (run, warm):
        cmd.add_argument(
            "--pool-seed",
            type=int,
            help="TESS only. Fix the donor pool across simulation seeds",
        )
        cmd.add_argument(
            "--templates-per-bin",
            type=int,
            default=16,
            help="TESS only. Default 16 per 0.1 dex",
        )
    size = run.add_mutually_exclusive_group(required=True)
    size.add_argument("--n-flares", type=int)
    size.add_argument("--season-fraction", type=float)
    run.add_argument(
        "--sampling",
        choices=["conditional", "class"],
        help="Joint Lin draws by stellar temperature and luminosity (Seli default), "
        "or the previous class-wide model (required for TESS pixels).",
    )
    run.add_argument("--format", choices=["parquet", "fits", "both"], default="both")
    run.add_argument("--seasons", type=int, choices=[1, 6], default=1)
    run.add_argument("--output", type=Path, default=Path("runs/sample"))
    run.add_argument("--activity", type=float, default=1.0)
    run.add_argument("--isolated", action="store_true")
    run.add_argument("--max-hosts", type=int, default=1_000_000_000)
    run.add_argument("--checkpoint", type=int, default=2500)
    run.add_argument("--resume", action="store_true")
    run.add_argument("--dry-run", action="store_true")
    opt = parser.parse_args(args)
    if opt.command == "setup":
        result = prepare(opt.cache / "reference", opt.flare_temp, source=opt.source)
    elif opt.command == "audit":
        s = Settings(
            n_flares=1, seed=opt.seed, log_min=opt.log_min, log_max=opt.log_max
        )
        result = audit(
            s,
            opt.cache,
            opt.output,
            count=opt.count,
            strategy=opt.strategy,
            remote=None if opt.no_sync else opt.catalog_remote,
            workers=opt.workers,
            max_disk_gb=opt.max_disk_gb,
        )
    elif opt.command == "warmup":
        s = Settings(
            n_flares=1,
            seed=opt.seed,
            pool_seed=opt.pool_seed,
            source=opt.source,
            log_min=opt.log_min,
            log_max=opt.log_max,
            templates_per_bin=opt.templates_per_bin,
        )
        result = warmup(
            s,
            opt.cache,
            workers=opt.workers,
            max_disk_gb=opt.max_disk_gb,
            remote=None if opt.no_sync else opt.catalog_remote,
            limit=opt.limit,
            status_only=opt.status_only,
        )
    elif opt.command == "revet":
        from .library import revet

        result = revet(opt.cache, opt.flare_id, opt.catalog_remote)
    elif opt.command == "sync":
        db = Catalog(opt.cache, opt.catalog_remote)
        result = dict(commit=db.sync(force=True), pending=db.pending())
    else:
        s = Settings(
            **{name: getattr(opt, name) for name in Settings.__dataclass_fields__}
        )
        if opt.dry_run:
            result = estimate(s, cache=opt.cache)
            result["max_disk_gb"] = opt.max_disk_gb
            result["over_planning_budget"] = (
                result["planning_budget_gb"] > opt.max_disk_gb
            )
        else:
            if not (opt.cache / "reference/reference.json").exists():
                parser.error("Run roman-flares setup with this --cache first")
            result = simulate(
                s,
                opt.output,
                opt.cache,
                remote=None if opt.no_sync else opt.catalog_remote,
                resume=opt.resume,
                max_disk_gb=opt.max_disk_gb,
                workers=opt.workers,
                max_hosts=opt.max_hosts,
                checkpoint=opt.checkpoint,
            )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
