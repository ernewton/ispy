"""A local SQLite index over append-only public classification batches."""

import csv
import hashlib
import os
import sqlite3
import subprocess
import threading
import time
import warnings
from pathlib import Path

REMOTE = "https://github.com/ernewton/ispy.git"
BRANCH = "classifications"
VERSION = "1"
FIELDS = (
    "flare_id",
    "tic_id",
    "sector",
    "peak_btjd",
    "classification",
    "skybot_match",
    "motion_significance",
    "vetting_version",
    "classified_at",
    "reason",
)
LABELS = {
    "clean",
    "known_moving_object",
    "unknown_moving_object",
    "neighbor_contamination",
    "ambiguous",
}


class Catalog:
    def __init__(self, root, remote=REMOTE):
        root = Path(root)
        root.mkdir(exist_ok=True, parents=True)
        self.checkout = root / "classification-git"
        self.remote = remote
        self.lock = threading.RLock()
        self.db = sqlite3.connect(
            root / "index.sqlite", check_same_thread=False, timeout=30
        )
        self.db.execute("""CREATE TABLE IF NOT EXISTS records (
            flare_id TEXT, tic_id TEXT, sector TEXT, peak_btjd TEXT, classification TEXT,
            skybot_match TEXT, motion_significance TEXT, vetting_version TEXT,
            classified_at TEXT, reason TEXT, pending INTEGER, PRIMARY KEY(flare_id,vetting_version))""")
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS conflicts(flare_id TEXT PRIMARY KEY, detail TEXT)"
        )
        self.head = None
        self.last = time.monotonic()
        self.hits = 0
        self.checked = 0

    def lookup(self, key):
        with self.lock:
            if self.db.execute(
                "SELECT 1 FROM conflicts WHERE flare_id=?", (key,)
            ).fetchone():
                return {"classification": "ambiguous", "reason": "conflicting records"}
            row = self.db.execute(
                "SELECT * FROM records WHERE flare_id=? ORDER BY CAST(vetting_version AS INTEGER) DESC LIMIT 1",
                (key,),
            ).fetchone()
            if row:
                self.hits += 1
                return dict(zip(FIELDS, row))

    def decisions(self):
        """Read the newest local classification for every donor in one snapshot."""
        with self.lock:
            rows = self.db.execute("""
                SELECT r.flare_id, CAST(r.vetting_version AS INTEGER) AS revision,
                       CASE WHEN c.flare_id IS NULL THEN r.classification
                            ELSE 'ambiguous' END
                FROM records r LEFT JOIN conflicts c ON c.flare_id=r.flare_id
                ORDER BY revision
            """)
            # Later revisions overwrite older ones, as in lookup().
            return {key: (revision, label) for key, revision, label in rows}

    def revision(self, key):
        """Latest record number, even when a label is in dispute."""
        with self.lock:
            return self.db.execute(
                "SELECT COALESCE(MAX(CAST(vetting_version AS INTEGER)),0) FROM records WHERE flare_id=?",
                (key,),
            ).fetchone()[0]

    def add(self, record, pending=True):
        if record["classification"] not in LABELS:
            raise ValueError("Only final classifications can enter the shared catalog")
        with self.lock, self.db:
            values = [str(record[k]) for k in FIELDS]
            old = self.db.execute(
                "SELECT classification FROM records WHERE flare_id=? AND vetting_version=?",
                (values[0], values[7]),
            ).fetchone()
            revision = int(values[7])
            latest = self.revision(values[0])
            if revision > latest:
                if self.db.execute(
                    "SELECT 1 FROM conflicts WHERE flare_id=?", (values[0],)
                ).fetchone():
                    # Do not publish the obsolete disputed label when resolving it.
                    self.db.execute(
                        "UPDATE records SET pending=0 WHERE flare_id=?", (values[0],)
                    )
                    self.db.execute(
                        "DELETE FROM conflicts WHERE flare_id=?", (values[0],)
                    )
            if revision == latest and old and old[0] != values[4]:
                self.db.execute(
                    "INSERT OR REPLACE INTO conflicts VALUES (?,?)",
                    (values[0], f"{old[0]} vs {values[4]}"),
                )
                warnings.warn(f"Conflicting labels for {values[0]}. Held for review.")
            self.db.execute(
                "INSERT OR IGNORE INTO records VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                [*values, int(pending)],
            )
            if not pending and not (old and old[0] != values[4]):
                self.db.execute(
                    "UPDATE records SET pending=0 WHERE flare_id=? AND vetting_version=?",
                    (values[0], values[7]),
                )
            if pending:
                self.checked += 1

    def pending(self):
        return self.db.execute(
            "SELECT count(*) FROM records WHERE pending=1"
        ).fetchone()[0]

    def git(self, *args):
        return subprocess.run(
            ["git", *args],
            cwd=self.checkout,
            check=True,
            timeout=90,
            env={**os.environ, "GIT_TERMINAL_PROMPT": "0"},
            capture_output=True,
            text=True,
        ).stdout.strip()

    def sync(self, force=False):
        """Rebuild the public view in a disposable cache clone. Never touch the code checkout."""
        with self.lock:
            if not self.remote or (
                not force and self.checked < 100 and time.monotonic() - self.last < 600
            ):
                return
            self.last, self.checked = time.monotonic(), 0
            self.checkout.mkdir(exist_ok=True)
            try:
                if not (self.checkout / ".git").exists():
                    self.git("init", "-q")
                for attempt in range(3):
                    self.git("fetch", "--depth=1", self.remote, "refs/heads/" + BRANCH)
                    head = self.git("rev-parse", "FETCH_HEAD")
                    self.head = head
                    self.git("checkout", "--detach", "--force", head)
                    folder = self.checkout / "records"
                    if folder.is_symlink():
                        raise ValueError("Unexpected catalog symlink")
                    folder.mkdir(exist_ok=True)
                    self.db.execute(
                        "CREATE TABLE IF NOT EXISTS batches (name TEXT PRIMARY KEY)"
                    )
                    for path in sorted(folder.glob("*.csv")):
                        if self.db.execute(
                            "SELECT 1 FROM batches WHERE name=?", (path.name,)
                        ).fetchone():
                            continue
                        if (
                            path.is_symlink()
                            or path.stem
                            != hashlib.sha256(path.read_bytes()).hexdigest()
                        ):
                            raise ValueError(f"Corrupt catalog partition {path.name}")
                        with path.open(newline="") as f:
                            for row in csv.DictReader(f):
                                self.add(row, False)
                        with self.db:
                            self.db.execute(
                                "INSERT INTO batches VALUES (?)", (path.name,)
                            )
                    pending = self.db.execute("""SELECT * FROM records WHERE pending=1 AND
                        flare_id NOT IN (SELECT flare_id FROM conflicts) ORDER BY flare_id""").fetchall()
                    if not pending:
                        return head
                    temp = self.checkout / "pending.tmp"
                    with temp.open("w", newline="") as f:
                        out = csv.writer(f, lineterminator="\n")
                        out.writerow(FIELDS)
                        out.writerows(row[:-1] for row in pending)
                    path = folder / (
                        hashlib.sha256(temp.read_bytes()).hexdigest() + ".csv"
                    )
                    temp.replace(path)
                    self.git("add", "--", str(path.relative_to(self.checkout)))
                    self.git(
                        "-c",
                        "user.name=ispy catalog",
                        "-c",
                        "user.email=ispy@users.noreply.github.com",
                        "commit",
                        "-qm",
                        f"Index {len(pending)} vetted TESS flares",
                    )
                    try:
                        self.git("push", self.remote, f"HEAD:refs/heads/{BRANCH}")
                    except subprocess.CalledProcessError as exc:
                        if attempt < 2 and (
                            "rejected" in exc.stderr or "fetch first" in exc.stderr
                        ):
                            continue
                        raise
                    with self.db:
                        self.db.executemany(
                            "UPDATE records SET pending=0 WHERE flare_id=? AND vetting_version=?",
                            [(r[0], r[7]) for r in pending],
                        )
                    self.head = self.git("rev-parse", "HEAD")
                    return self.head
            except (subprocess.SubprocessError, OSError) as exc:
                operation = "sync"
                hint = ""
                if isinstance(exc, subprocess.CalledProcessError):
                    operation = next(
                        (
                            verb
                            for verb in ("fetch", "checkout", "add", "commit", "push")
                            if verb in exc.cmd
                        ),
                        operation,
                    )
                    # Never print Git stderr, which can include credentials or private URLs.
                    if operation == "push":
                        hint = " Check Git authentication and repository write access."
                warnings.warn(
                    f"Classification {operation} failed ({type(exc).__name__}). "
                    f"{self.pending()} records retained locally.{hint} "
                    "Simulation can continue. Retry roman-flares sync with the same cache."
                )
