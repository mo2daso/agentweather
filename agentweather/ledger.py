"""Durable local ledger; cloud sync is explicit and independently verifiable."""
import json
import sqlite3
import uuid
from contextlib import contextmanager
from pathlib import Path

from .common import ROOT, now_utc


class Ledger:
    def __init__(self, path=None):
        self.path = Path(path or ROOT / "logs/ledger.sqlite")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as connection:
            connection.execute("CREATE TABLE IF NOT EXISTS events(id TEXT PRIMARY KEY, time TEXT, kind TEXT, payload TEXT)")
            connection.execute("CREATE TABLE IF NOT EXISTS states(run_id TEXT PRIMARY KEY, payload TEXT)")
            connection.execute("CREATE INDEX IF NOT EXISTS events_by_kind_time ON events(kind,time)")

    @contextmanager
    def connect(self):
        connection = sqlite3.connect(self.path, timeout=30)
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    def log(self, kind, payload, event_id=None):
        event_id = event_id or uuid.uuid4().hex
        with self.connect() as connection:
            connection.execute("INSERT OR IGNORE INTO events VALUES(?,?,?,?)", (event_id, now_utc(), kind, json.dumps(payload, allow_nan=False, default=str)))
        return event_id

    def log_forecasts(self, records):
        """Commit one complete forecast window with stable IDs for retries."""
        with self.connect() as connection:
            connection.executemany("INSERT OR IGNORE INTO events VALUES(?,?,?,?)", [
                (event_id, now_utc(), "forecast", json.dumps(payload, allow_nan=False))
                for event_id, payload in records
            ])

    def events(self, kind=None, limit=2000):
        with self.connect() as connection:
            rows = connection.execute("SELECT id,time,kind,payload FROM events " + ("WHERE kind=? " if kind else "") + "ORDER BY time DESC LIMIT ?", ((kind, limit) if kind else (limit,))).fetchall()
        return [{"id": r[0], "time": r[1], "kind": r[2], **json.loads(r[3])} for r in rows]

    def state(self, run_id):
        with self.connect() as connection:
            row = connection.execute("SELECT payload FROM states WHERE run_id=?", (run_id,)).fetchone()
        return json.loads(row[0]) if row else None

    def daily_lead_forecasts(self, first, last):
        with self.connect() as connection:
            rows = connection.execute("""
                SELECT payload FROM events WHERE kind = 'forecast'
                AND json_extract(payload,'$.horizon') = 24
                AND julianday(json_extract(payload,'$.target_time')) BETWEEN julianday(?) AND julianday(?)
                ORDER BY time DESC
            """, (first.isoformat(), last.isoformat())).fetchall()
        return [json.loads(payload) for (payload,) in rows]

    def save(self, run_id, state):
        with self.connect() as connection:
            connection.execute("INSERT OR REPLACE INTO states VALUES(?,?)", (run_id, json.dumps(state, allow_nan=False, default=str)))

    def restore(self, events, states):
        with self.connect() as connection:
            connection.executemany("INSERT OR IGNORE INTO events VALUES(?,?,?,?)",
                [(event["id"], event["time"], event["kind"], json.dumps({k: v for k, v in event.items() if k not in ("id", "time", "kind")}, allow_nan=False)) for event in events])
            connection.executemany("INSERT OR IGNORE INTO states VALUES(?,?)", [(key, value) for key, value in states])
