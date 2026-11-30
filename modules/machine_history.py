"""Persistent machine metadata, analyses, and technician feedback."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class MachineHistoryStore:
    """SQLite store that extends the existing local event storage safely."""

    def __init__(self, path: str | Path = "data/kairos_history.db") -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.path, timeout=30, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.executescript("""
        CREATE TABLE IF NOT EXISTS machines (machine_id TEXT PRIMARY KEY, name TEXT NOT NULL, machine_type TEXT NOT NULL, manufacturer TEXT, model_number TEXT, purchase_date TEXT, installation_date TEXT, operating_hours TEXT, last_maintenance_date TEXT, location TEXT, notes TEXT, created_at TEXT NOT NULL, updated_at TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS analyses (analysis_id INTEGER PRIMARY KEY AUTOINCREMENT, machine_id TEXT NOT NULL REFERENCES machines(machine_id), audio_reference TEXT, analyzed_at TEXT NOT NULL, prediction_json TEXT NOT NULL, diagnosis_json TEXT NOT NULL, user_confirmed_problem TEXT, maintenance_notes TEXT, feedback TEXT);
        CREATE INDEX IF NOT EXISTS idx_analyses_machine_time ON analyses(machine_id, analyzed_at DESC);
        """)
        self.db.commit()

    def upsert_machine(self, machine_id: str, data: dict[str, Any]) -> None:
        required = {"machine_id": machine_id, "name": data.get("name", "").strip(), "machine_type": data.get("machine_type", "").strip()}
        if not required["name"] or not required["machine_type"]:
            raise ValueError("Machine name and type are required.")
        now = _now()
        fields = [data.get(key, "") for key in ("manufacturer", "model_number", "purchase_date", "installation_date", "operating_hours", "last_maintenance_date", "location", "notes")]
        self.db.execute("""INSERT INTO machines (machine_id,name,machine_type,manufacturer,model_number,purchase_date,installation_date,operating_hours,last_maintenance_date,location,notes,created_at,updated_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?) ON CONFLICT(machine_id) DO UPDATE SET name=excluded.name,machine_type=excluded.machine_type,manufacturer=excluded.manufacturer,model_number=excluded.model_number,purchase_date=excluded.purchase_date,installation_date=excluded.installation_date,operating_hours=excluded.operating_hours,last_maintenance_date=excluded.last_maintenance_date,location=excluded.location,notes=excluded.notes,updated_at=excluded.updated_at""", [machine_id, required["name"], required["machine_type"], *fields, now, now])
        self.db.commit()

    def list_machines(self) -> list[dict[str, Any]]:
        return [dict(row) for row in self.db.execute("SELECT * FROM machines ORDER BY name").fetchall()]

    def record_analysis(self, machine_id: str, prediction: dict[str, Any], diagnosis: dict[str, Any], audio_reference: str = "") -> int:
        cur = self.db.execute("INSERT INTO analyses (machine_id,audio_reference,analyzed_at,prediction_json,diagnosis_json) VALUES (?,?,?,?,?)", (machine_id, audio_reference, _now(), json.dumps(prediction, default=str), json.dumps(diagnosis, default=str)))
        self.db.commit()
        return int(cur.lastrowid)

    def recent_analyses(self, machine_id: str | None = None, limit: int = 50) -> list[dict[str, Any]]:
        query = "SELECT * FROM analyses"; params: list[Any] = []
        if machine_id:
            query += " WHERE machine_id=?"; params.append(machine_id)
        query += " ORDER BY analyzed_at DESC LIMIT ?"; params.append(limit)
        rows = []
        for row in self.db.execute(query, params).fetchall():
            item = dict(row); item["prediction"] = json.loads(item.pop("prediction_json")); item["diagnosis"] = json.loads(item.pop("diagnosis_json")); rows.append(item)
        return rows

    def add_feedback(self, analysis_id: int, feedback: str, confirmed_problem: str = "", maintenance_notes: str = "") -> None:
        if feedback not in {"useful", "incorrect", ""}: raise ValueError("Feedback must be useful or incorrect.")
        self.db.execute("UPDATE analyses SET feedback=?, user_confirmed_problem=?, maintenance_notes=? WHERE analysis_id=?", (feedback, confirmed_problem, maintenance_notes, analysis_id)); self.db.commit()

    def close(self) -> None:
        self.db.close()
