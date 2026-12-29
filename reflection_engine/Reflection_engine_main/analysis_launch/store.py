"""A request and its initially pending branches commit in one transaction."""
from contextlib import closing, contextmanager
import json
from pathlib import Path
import sqlite3
from uuid import UUID

from shared_json_io import platform_io

from ..reflection_execution_store import canonical_sha256


class LaunchStore:
    def __init__(self, workspace):
        self.workspace = Path(workspace).resolve()
        self.root = self.workspace / "analysis_launch"
        self.root.mkdir(parents=True, exist_ok=True)
        with self.connection() as db:
            db.execute("""CREATE TABLE IF NOT EXISTS launches (
                id TEXT PRIMARY KEY, request TEXT NOT NULL, branches TEXT NOT NULL)""")

            db.execute("CREATE TABLE IF NOT EXISTS cohort_drafts (source TEXT PRIMARY KEY, draft TEXT NOT NULL)")

    def read_cohort_draft(self, source):
        with self.connection() as db:
            row = db.execute("SELECT draft FROM cohort_drafts WHERE source=?", (source,)).fetchone()
        return json.loads(row[0]) if row else {}

    def save_cohort_draft(self, source, draft):
        with self.connection() as db:
            db.execute("INSERT OR REPLACE INTO cohort_drafts VALUES (?, ?)",
                       (source, json.dumps(draft, allow_nan=False)))

    @contextmanager
    def connection(self):
        with closing(sqlite3.connect(self.root / "launches.sqlite3", timeout=15)) as db, db:
            yield db

    def create(self, request):
        launch_id = request["launch_id"]
        branches = {branch: {"state": "pending"} for branch in request["analyses"]}
        with self.connection() as db:
            db.execute("INSERT OR IGNORE INTO launches VALUES (?, ?, ?)",
                       (launch_id, json.dumps(request, allow_nan=False), json.dumps(branches)))
            stored = db.execute("SELECT request FROM launches WHERE id=?", (launch_id,)).fetchone()[0]
            if canonical_sha256(json.loads(stored)) != canonical_sha256(request):
                raise ValueError("This launch ID already belongs to a different request")
        return launch_id

    def read(self, launch_id):
        with self.connection() as db:
            row = db.execute("SELECT request, branches FROM launches WHERE id=?", (launch_id,)).fetchone()
        if row is None:
            raise KeyError(launch_id)
        return dict(request=json.loads(row[0]), branches=json.loads(row[1]))

    def rules_launches(self):
        """List small source labels for the saved-work picker, newest first."""
        with self.connection() as db:
            return db.execute("""
                SELECT id, json_extract(request, '$.source.filename'),
                       json_extract(request, '$.source.simulation_run_id')
                FROM launches WHERE json_type(branches, '$.rules') = 'object'
                ORDER BY rowid DESC
            """).fetchall()

    def launch_for_execution(self, execution_id):
        with self.connection() as db:
            row = db.execute("""
                SELECT id FROM launches
                WHERE json_extract(request, '$.analyses.thematic.execution_id') = ?
            """, (execution_id,)).fetchone()
        return row[0] if row else None

    def pending(self):
        with self.connection() as db:
            rows = db.execute("SELECT id, branches FROM launches").fetchall()
        return [key for key, branches in rows if any(
            b["state"] == "pending" for b in json.loads(branches).values())]

    @contextmanager
    def dispatch_lock(self, launch_id):
        with (self.root / (UUID(launch_id).hex + ".lock")).open("a+") as f:
            platform_io.lock(f)
            try:
                yield
            finally:
                platform_io.unlock(f)

    def save_branches(self, launch_id, branches):
        with self.connection() as db:
            db.execute("UPDATE launches SET branches=? WHERE id=?", (json.dumps(branches), launch_id))
