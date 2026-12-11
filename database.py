"""SQLite database management for GreenCampus AI.

Provides offline-first local relational storage in ``database/campus.db`` with
five tables: ``zones``, ``consumption_readings``, ``anomaly_records``,
``recommendations``, and ``simulation_events``.
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_DB_PATH = PROJECT_ROOT / "database" / "campus.db"

ZONE_DEFINITIONS: list[dict[str, Any]] = [
    {
        "zone_name": "Classroom Block",
        "zone_type": "Academic Teaching",
        "operating_hours": "08:00 - 18:00 (Mon-Fri)",
        "normal_kwh_open": 24.0,
        "normal_kwh_closed": 1.6,
        "normal_water_open": 290.0,
        "normal_water_closed": 4.0,
        "max_occupancy": 140,
        "description": (
            "Multi-storey lecture block with ceiling fans, LED lighting, "
            "projectors, and student restrooms."
        ),
    },
    {
        "zone_name": "Computer Laboratory",
        "zone_type": "Computing & Servers",
        "operating_hours": "08:00 - 20:00 (Mon-Fri)",
        "normal_kwh_open": 48.0,
        "normal_kwh_closed": 7.5,
        "normal_water_open": 95.0,
        "normal_water_closed": 2.0,
        "max_occupancy": 65,
        "description": (
            "High-density workstation lab with central HVAC and continuous "
            "UPS/networking rack baseline load."
        ),
    },
    {
        "zone_name": "Seminar Hall",
        "zone_type": "Auditorium & Events",
        "operating_hours": "09:00 - 18:00 (Scheduled Events)",
        "normal_kwh_open": 62.0,
        "normal_kwh_closed": 3.2,
        "normal_water_open": 360.0,
        "normal_water_closed": 5.0,
        "max_occupancy": 220,
        "description": (
            "Large auditorium with central chilled-water AC, stage AV rigs, "
            "and high-capacity foyer restrooms."
        ),
    },
]


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


class CampusDatabase:
    """Thread-safe SQLite wrapper for GreenCampus AI local persistence."""

    def __init__(self, db_path: str | Path = DEFAULT_DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.initialize_database()

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        """Yield a configured SQLite connection with foreign keys enabled."""
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def initialize_database(self) -> None:
        """Create schema tables, indexes, and default campus zones."""
        with self.connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS zones (
                    zone_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    zone_name TEXT NOT NULL UNIQUE,
                    zone_type TEXT NOT NULL,
                    operating_hours TEXT NOT NULL,
                    normal_kwh_open REAL NOT NULL,
                    normal_kwh_closed REAL NOT NULL,
                    normal_water_open REAL NOT NULL,
                    normal_water_closed REAL NOT NULL,
                    max_occupancy INTEGER NOT NULL,
                    description TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS consumption_readings (
                    reading_id TEXT PRIMARY KEY,
                    timestamp TEXT NOT NULL,
                    zone_id INTEGER NOT NULL,
                    zone_name TEXT NOT NULL,
                    electricity_kwh REAL NOT NULL CHECK (electricity_kwh >= 0),
                    water_liters REAL NOT NULL CHECK (water_liters >= 0),
                    occupancy_count INTEGER NOT NULL CHECK (occupancy_count >= 0),
                    operating_status TEXT NOT NULL,
                    day_type TEXT NOT NULL,
                    time_category TEXT NOT NULL,
                    is_simulated INTEGER NOT NULL DEFAULT 1,
                    data_split TEXT NOT NULL DEFAULT 'historical',
                    scenario_tag TEXT NOT NULL DEFAULT 'normal',
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (zone_id) REFERENCES zones(zone_id) ON DELETE CASCADE,
                    UNIQUE (timestamp, zone_id)
                );

                CREATE TABLE IF NOT EXISTS anomaly_records (
                    anomaly_id TEXT PRIMARY KEY,
                    reading_id TEXT NOT NULL UNIQUE,
                    timestamp TEXT NOT NULL,
                    zone_id INTEGER NOT NULL,
                    zone_name TEXT NOT NULL,
                    resource_type TEXT NOT NULL,
                    is_anomaly INTEGER NOT NULL,
                    anomaly_score REAL NOT NULL,
                    severity TEXT NOT NULL,
                    observed_electricity_kwh REAL NOT NULL,
                    expected_electricity_kwh REAL NOT NULL,
                    observed_water_liters REAL NOT NULL,
                    expected_water_liters REAL NOT NULL,
                    explanation TEXT NOT NULL,
                    model_version TEXT NOT NULL,
                    detected_at TEXT NOT NULL,
                    FOREIGN KEY (reading_id) REFERENCES consumption_readings(reading_id) ON DELETE CASCADE,
                    FOREIGN KEY (zone_id) REFERENCES zones(zone_id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS recommendations (
                    recommendation_id TEXT PRIMARY KEY,
                    anomaly_id TEXT NOT NULL UNIQUE,
                    reading_id TEXT NOT NULL,
                    zone_name TEXT NOT NULL,
                    resource_type TEXT NOT NULL,
                    title TEXT NOT NULL,
                    action_text TEXT NOT NULL,
                    priority TEXT NOT NULL,
                    estimated_avoidable_kwh REAL NOT NULL DEFAULT 0.0,
                    estimated_avoidable_liters REAL NOT NULL DEFAULT 0.0,
                    status TEXT NOT NULL DEFAULT 'Open',
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (anomaly_id) REFERENCES anomaly_records(anomaly_id) ON DELETE CASCADE,
                    FOREIGN KEY (reading_id) REFERENCES consumption_readings(reading_id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS simulation_events (
                    event_id TEXT PRIMARY KEY,
                    event_type TEXT NOT NULL,
                    zone_name TEXT NOT NULL,
                    reading_id TEXT,
                    description TEXT NOT NULL,
                    parameters_json TEXT NOT NULL,
                    model_flagged_anomaly INTEGER,
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_readings_timestamp
                    ON consumption_readings(timestamp);
                CREATE INDEX IF NOT EXISTS idx_readings_zone_ts
                    ON consumption_readings(zone_name, timestamp);
                CREATE INDEX IF NOT EXISTS idx_readings_split
                    ON consumption_readings(data_split);
                CREATE INDEX IF NOT EXISTS idx_anomalies_ts
                    ON anomaly_records(timestamp);
                CREATE INDEX IF NOT EXISTS idx_anomalies_zone
                    ON anomaly_records(zone_name);
                CREATE INDEX IF NOT EXISTS idx_recommendations_anomaly
                    ON recommendations(anomaly_id);
                CREATE INDEX IF NOT EXISTS idx_sim_events_created
                    ON simulation_events(created_at);
                """
            )
            self._seed_zones(conn)

    def _seed_zones(self, conn: sqlite3.Connection) -> None:
        """Insert the three canonical campus zones if absent."""
        for zone in ZONE_DEFINITIONS:
            conn.execute(
                """
                INSERT OR IGNORE INTO zones (
                    zone_name, zone_type, operating_hours,
                    normal_kwh_open, normal_kwh_closed,
                    normal_water_open, normal_water_closed,
                    max_occupancy, description
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    zone["zone_name"],
                    zone["zone_type"],
                    zone["operating_hours"],
                    zone["normal_kwh_open"],
                    zone["normal_kwh_closed"],
                    zone["normal_water_open"],
                    zone["normal_water_closed"],
                    zone["max_occupancy"],
                    zone["description"],
                ),
            )

    def get_zones(self) -> pd.DataFrame:
        """Return all configured campus zones ordered by zone_id."""
        with self.connect() as conn:
            return pd.read_sql_query(
                "SELECT * FROM zones ORDER BY zone_id ASC",
                conn,
            )

    def get_zone_map(self) -> dict[str, int]:
        """Return mapping of zone_name -> zone_id."""
        with self.connect() as conn:
            rows = conn.execute("SELECT zone_id, zone_name FROM zones").fetchall()
            return {row["zone_name"]: int(row["zone_id"]) for row in rows}

    def insert_readings(self, readings: list[dict[str, Any]]) -> int:
        """Insert simulated readings while ignoring duplicates.

        Returns the count of newly inserted rows.
        """
        if not readings:
            return 0
        zone_map = self.get_zone_map()
        now_str = utc_now_iso()
        inserted = 0
        with self.connect() as conn:
            for item in readings:
                zone_name = item["zone_name"]
                zone_id = item.get("zone_id") or zone_map[zone_name]
                cur = conn.execute(
                    """
                    INSERT OR IGNORE INTO consumption_readings (
                        reading_id, timestamp, zone_id, zone_name,
                        electricity_kwh, water_liters, occupancy_count,
                        operating_status, day_type, time_category,
                        is_simulated, data_split, scenario_tag, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        item["reading_id"],
                        item["timestamp"],
                        zone_id,
                        zone_name,
                        float(item["electricity_kwh"]),
                        float(item["water_liters"]),
                        int(item["occupancy_count"]),
                        item["operating_status"],
                        item["day_type"],
                        item["time_category"],
                        int(item.get("is_simulated", 1)),
                        item.get("data_split", "historical"),
                        item.get("scenario_tag", "normal"),
                        item.get("created_at", now_str),
                    ),
                )
                inserted += cur.rowcount
        return inserted

    def get_readings(
        self,
        zone_name: str | None = None,
        data_split: str | None = None,
        start_ts: str | None = None,
        end_ts: str | None = None,
        limit: int | None = None,
    ) -> pd.DataFrame:
        """Retrieve historical or live simulated readings filtered by parameters."""
        clauses: list[str] = []
        params: list[Any] = []
        if zone_name and zone_name != "All Zones":
            clauses.append("zone_name = ?")
            params.append(zone_name)
        if data_split:
            clauses.append("data_split = ?")
            params.append(data_split)
        if start_ts:
            clauses.append("timestamp >= ?")
            params.append(start_ts)
        if end_ts:
            clauses.append("timestamp <= ?")
            params.append(end_ts)

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        limit_sql = f"LIMIT {int(limit)}" if limit else ""
        query = (
            "SELECT * FROM consumption_readings "
            f"{where_sql} ORDER BY timestamp ASC, zone_id ASC {limit_sql}"
        )
        with self.connect() as conn:
            return pd.read_sql_query(query, conn, params=params)

    def get_latest_readings_per_zone(self) -> pd.DataFrame:
        """Return the latest reading for each campus zone."""
        query = """
            SELECT r.*
            FROM consumption_readings r
            INNER JOIN (
                SELECT zone_id, MAX(timestamp) AS max_ts
                FROM consumption_readings
                GROUP BY zone_id
            ) latest
            ON r.zone_id = latest.zone_id AND r.timestamp = latest.max_ts
            ORDER BY r.zone_id ASC
        """
        with self.connect() as conn:
            return pd.read_sql_query(query, conn)

    def get_reading_count(self) -> int:
        """Return total number of rows in consumption_readings."""
        with self.connect() as conn:
            row = conn.execute(
                "SELECT COUNT(*) AS cnt FROM consumption_readings"
            ).fetchone()
            return int(row["cnt"]) if row else 0

    def save_anomaly_records(self, records: list[dict[str, Any]]) -> int:
        """Upsert anomaly detection results into anomaly_records."""
        if not records:
            return 0
        zone_map = self.get_zone_map()
        now_str = utc_now_iso()
        saved = 0
        with self.connect() as conn:
            for rec in records:
                zone_name = rec["zone_name"]
                zone_id = rec.get("zone_id") or zone_map[zone_name]
                cur = conn.execute(
                    """
                    INSERT INTO anomaly_records (
                        anomaly_id, reading_id, timestamp, zone_id, zone_name,
                        resource_type, is_anomaly, anomaly_score, severity,
                        observed_electricity_kwh, expected_electricity_kwh,
                        observed_water_liters, expected_water_liters,
                        explanation, model_version, detected_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(reading_id) DO UPDATE SET
                        resource_type = excluded.resource_type,
                        is_anomaly = excluded.is_anomaly,
                        anomaly_score = excluded.anomaly_score,
                        severity = excluded.severity,
                        observed_electricity_kwh = excluded.observed_electricity_kwh,
                        expected_electricity_kwh = excluded.expected_electricity_kwh,
                        observed_water_liters = excluded.observed_water_liters,
                        expected_water_liters = excluded.expected_water_liters,
                        explanation = excluded.explanation,
                        model_version = excluded.model_version,
                        detected_at = excluded.detected_at
                    """,
                    (
                        rec["anomaly_id"],
                        rec["reading_id"],
                        rec["timestamp"],
                        zone_id,
                        zone_name,
                        rec["resource_type"],
                        int(rec["is_anomaly"]),
                        float(rec["anomaly_score"]),
                        rec["severity"],
                        float(rec["observed_electricity_kwh"]),
                        float(rec["expected_electricity_kwh"]),
                        float(rec["observed_water_liters"]),
                        float(rec["expected_water_liters"]),
                        rec["explanation"],
                        rec["model_version"],
                        rec.get("detected_at", now_str),
                    ),
                )
                saved += cur.rowcount
        return saved

    def get_anomalies(
        self,
        only_flagged: bool = True,
        zone_name: str | None = None,
        limit: int | None = None,
    ) -> pd.DataFrame:
        """Return anomaly detection records ordered newest first."""
        clauses: list[str] = []
        params: list[Any] = []
        if only_flagged:
            clauses.append("is_anomaly = 1")
        if zone_name and zone_name != "All Zones":
            clauses.append("zone_name = ?")
            params.append(zone_name)

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        limit_sql = f"LIMIT {int(limit)}" if limit else ""
        query = (
            "SELECT * FROM anomaly_records "
            f"{where_sql} ORDER BY timestamp DESC, detected_at DESC {limit_sql}"
        )
        with self.connect() as conn:
            return pd.read_sql_query(query, conn, params=params)

    def save_recommendations(self, recommendations: list[dict[str, Any]]) -> int:
        """Insert generated conservation recommendations (skip duplicates)."""
        if not recommendations:
            return 0
        now_str = utc_now_iso()
        saved = 0
        with self.connect() as conn:
            for rec in recommendations:
                cur = conn.execute(
                    """
                    INSERT OR IGNORE INTO recommendations (
                        recommendation_id, anomaly_id, reading_id, zone_name,
                        resource_type, title, action_text, priority,
                        estimated_avoidable_kwh, estimated_avoidable_liters,
                        status, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        rec["recommendation_id"],
                        rec["anomaly_id"],
                        rec["reading_id"],
                        rec["zone_name"],
                        rec["resource_type"],
                        rec["title"],
                        rec["action_text"],
                        rec["priority"],
                        float(rec.get("estimated_avoidable_kwh", 0.0)),
                        float(rec.get("estimated_avoidable_liters", 0.0)),
                        rec.get("status", "Open"),
                        rec.get("created_at", now_str),
                    ),
                )
                saved += cur.rowcount
        return saved

    def get_recommendations(
        self,
        zone_name: str | None = None,
        status: str | None = None,
    ) -> pd.DataFrame:
        """Return stored conservation recommendations ordered newest first."""
        clauses: list[str] = []
        params: list[Any] = []
        if zone_name and zone_name != "All Zones":
            clauses.append("r.zone_name = ?")
            params.append(zone_name)
        if status and status != "All":
            clauses.append("r.status = ?")
            params.append(status)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        query = f"""
            SELECT r.*, a.timestamp AS reading_timestamp, a.severity
            FROM recommendations r
            LEFT JOIN anomaly_records a ON r.anomaly_id = a.anomaly_id
            {where_sql}
            ORDER BY COALESCE(a.timestamp, r.created_at) DESC
        """
        with self.connect() as conn:
            return pd.read_sql_query(query, conn, params=params)

    def update_recommendation_status(
        self, recommendation_id: str, new_status: str
    ) -> bool:
        """Update a recommendation workflow status ('Open', 'In Progress', 'Resolved')."""
        allowed = {"Open", "In Progress", "Resolved"}
        if new_status not in allowed:
            raise ValueError(f"Unsupported recommendation status: {new_status}")
        with self.connect() as conn:
            cur = conn.execute(
                "UPDATE recommendations SET status = ? WHERE recommendation_id = ?",
                (new_status, recommendation_id),
            )
            return cur.rowcount > 0

    def get_table_counts(self) -> dict[str, int]:
        """Return row counts for all core application tables."""
        tables = (
            "zones",
            "consumption_readings",
            "anomaly_records",
            "recommendations",
            "simulation_events",
        )
        counts: dict[str, int] = {}
        with self.connect() as conn:
            for tbl in tables:
                row = conn.execute(f"SELECT COUNT(*) AS cnt FROM {tbl}").fetchone()
                counts[tbl] = int(row["cnt"]) if row else 0
        return counts

    def log_simulation_event(
        self,
        event_id: str,
        event_type: str,
        zone_name: str,
        description: str,
        parameters: dict[str, Any],
        reading_id: str | None = None,
        model_flagged_anomaly: int | None = None,
    ) -> None:
        """Persist a simulation or test-console trigger event."""
        with self.connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO simulation_events (
                    event_id, event_type, zone_name, reading_id,
                    description, parameters_json, model_flagged_anomaly, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    event_id,
                    event_type,
                    zone_name,
                    reading_id,
                    description,
                    json.dumps(parameters),
                    model_flagged_anomaly,
                    utc_now_iso(),
                ),
            )

    def get_simulation_events(self, limit: int = 50) -> pd.DataFrame:
        """Retrieve recent simulation console events."""
        with self.connect() as conn:
            return pd.read_sql_query(
                "SELECT * FROM simulation_events ORDER BY created_at DESC LIMIT ?",
                conn,
                params=[int(limit)],
            )

    def reset_demo_data(self) -> None:
        """Clear transactional tables while preserving zone definitions."""
        with self.connect() as conn:
            conn.executescript(
                """
                DELETE FROM recommendations;
                DELETE FROM anomaly_records;
                DELETE FROM simulation_events;
                DELETE FROM consumption_readings;
                """
            )
