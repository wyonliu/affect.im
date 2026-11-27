"""SQLite owner revisions and workspace-wide revocation."""
from contextlib import closing, contextmanager
from dataclasses import dataclass
import os
from pathlib import Path
import sqlite3
import time


@dataclass(frozen=True)
class Snapshot:
    epoch: int
    killed: bool
    revision: int
    facts: dict

    @property
    def stamp(self):
        return self.epoch, self.revision


class ConflictDAG:
    def __init__(self, path=None):
        self.path = Path(path or os.getenv("AFFECT_HEART_DB") or
                         Path.home()/".local/state/affect-heart/workspace.sqlite3").expanduser()
        self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.path.touch(mode=0o600, exist_ok=True)
        with closing(self._connect()) as db:
            db.executescript("""
                PRAGMA journal_mode=WAL;
                CREATE TABLE IF NOT EXISTS control(id INTEGER PRIMARY KEY, epoch INTEGER, killed INTEGER);
                INSERT OR IGNORE INTO control VALUES (1, 0, 0);
                CREATE TABLE IF NOT EXISTS revisions(
                    id INTEGER PRIMARY KEY, slot TEXT NOT NULL, value TEXT NOT NULL,
                    parent INTEGER REFERENCES revisions(id));
                CREATE INDEX IF NOT EXISTS slot_revision ON revisions(slot, id);
            """)

    def _connect(self):
        return sqlite3.connect(self.path, isolation_level=None, timeout=0.75)

    @contextmanager
    def _transaction(self, write=False):
        with closing(self._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
            yield db

    def commit(self, slot, value):
        """Record an explicit owner correction. Replays of the current value are idempotent."""
        if not all(isinstance(s, str) and s.strip() and len(s) <= 1024 for s in (slot, value)):
            raise ValueError("slot and value need 1–1024 characters")
        with self._transaction(write=True) as db:
            if db.execute("SELECT killed FROM control WHERE id=1").fetchone()[0]:
                raise PermissionError("workspace killed")
            prior = db.execute("SELECT id,value FROM revisions WHERE slot=? ORDER BY id DESC LIMIT 1", (slot,)).fetchone()
            if prior and prior[1] == value:
                return prior[0]
            return db.execute("INSERT INTO revisions(slot,value,parent) VALUES(?,?,?)",
                              (slot, value, prior[0] if prior else None)).lastrowid

    def snapshot(self):
        with self._transaction() as db:
            epoch, killed = db.execute("SELECT epoch,killed FROM control WHERE id=1").fetchone()
            rows = db.execute("""SELECT r.id,r.slot,r.value FROM revisions r JOIN
                (SELECT MAX(id) AS id FROM revisions GROUP BY slot) h ON h.id=r.id""").fetchall()
        return Snapshot(epoch, bool(killed), max((r[0] for r in rows), default=0), {s: v for _, s, v in rows})

    def stamp(self):
        with self._transaction() as db:
            epoch, killed, revision = db.execute(
                "SELECT epoch,killed,(SELECT COALESCE(MAX(id),0) FROM revisions) FROM control WHERE id=1").fetchone()
        return None if killed else (epoch, revision)

    def history(self, slot):
        with self._transaction() as db:
            db.row_factory = sqlite3.Row
            return [dict(row) for row in db.execute("SELECT * FROM revisions WHERE slot=? ORDER BY id", (slot,))]

    def switch(self, killed):
        with self._transaction(write=True) as db:
            return db.execute("UPDATE control SET epoch=epoch+1,killed=? WHERE id=1 RETURNING epoch",
                              (int(killed),)).fetchone()[0]


@dataclass(frozen=True)
class KillToken:
    ledger: ConflictDAG
    stamp: tuple
    deadline: float

    def live(self):
        return self.ledger.stamp() == self.stamp and time.monotonic() < self.deadline
