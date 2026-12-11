"""Simulated IoT sensor data generator for GreenCampus AI.

IMPORTANT: All readings produced by this module are software-simulated IoT
measurements designed to model realistic campus operating schedules across
three zones (Classroom Block, Computer Laboratory, Seminar Hall). They are NOT
physical hardware sensor readings and are explicitly tagged ``is_simulated=1``.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path
from typing import Any
import uuid

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_CSV_PATH = PROJECT_ROOT / "data" / "sample_data.csv"

ZONES = ("Classroom Block", "Computer Laboratory", "Seminar Hall")

ZONE_SHORT_CODES = {
    "Classroom Block": "CB",
    "Computer Laboratory": "CL",
    "Seminar Hall": "SH",
}


def classify_time_category(hour: int) -> str:
    """Map hour (0-23) to time category: morning, afternoon, evening, or night."""
    if 6 <= hour <= 11:
        return "morning"
    if 12 <= hour <= 17:
        return "afternoon"
    if 18 <= hour <= 21:
        return "evening"
    return "night"


def classify_day_type(dt: datetime) -> str:
    """Return 'weekday' (Mon-Fri) or 'weekend' (Sat-Sun)."""
    return "weekend" if dt.weekday() >= 5 else "weekday"


def _make_reading_id(zone_name: str, dt: datetime, suffix: str | None = None) -> str:
    code = ZONE_SHORT_CODES.get(zone_name, "ZN")
    ts_part = dt.strftime("%Y%m%d%H%M")
    if suffix:
        return f"SIM-{code}-{ts_part}-{suffix}"
    return f"SIM-{code}-{ts_part}"


def _simulate_zone_hour(
    zone_name: str,
    dt: datetime,
    rng: np.random.Generator,
    data_split: str = "train",
    interval_minutes: int = 60,
) -> dict[str, Any]:
    """Generate one context-aware simulated normal reading for a zone and timestamp."""
    hour = dt.hour
    minute = dt.minute
    day_type = classify_day_type(dt)
    time_category = classify_time_category(hour)
    is_weekend = day_type == "weekend"
    scale = float(interval_minutes) / 60.0
    # Slight realistic intra-hour fluctuation (e.g., break peaks at :30/:45)
    intra_factor = 1.0 + (0.06 if minute in (15, 30) else -0.04 if minute == 45 else 0.0)

    if zone_name == "Classroom Block":
        # Open Mon-Fri 08:00 - 17:59; quiet maintenance 07:00 & 18:00; closed otherwise
        if not is_weekend and 8 <= hour <= 17:
            operating_status = "Open"
            # Peak classes morning (9-12) and afternoon (14-16), slight lunch dip at 13
            if hour == 13:
                occ_mean = 48
            elif 9 <= hour <= 16:
                occ_mean = 105
            else:
                occ_mean = 65
            occupancy = int(np.clip(rng.normal(occ_mean, 14), 18, 140))
            elec_kwh = float(
                np.clip(
                    6.5 + 0.17 * occupancy + rng.normal(0.0, 1.4),
                    8.0,
                    34.0,
                )
            )
            water_liters = float(
                np.clip(
                    35.0 + 2.4 * occupancy + rng.normal(0.0, 22.0),
                    40.0,
                    440.0,
                )
            )
        elif not is_weekend and hour in (7, 18):
            operating_status = "Closed"
            occupancy = int(np.clip(rng.integers(0, 6), 0, 6))
            elec_kwh = float(np.clip(2.4 + 0.25 * occupancy + rng.normal(0.0, 0.4), 1.4, 5.2))
            water_liters = float(np.clip(10.0 + 1.8 * occupancy + rng.normal(0.0, 3.0), 2.0, 28.0))
        else:
            operating_status = "Closed"
            occupancy = 0
            elec_kwh = float(np.clip(rng.normal(1.55, 0.25), 0.9, 2.4))
            water_liters = float(np.clip(rng.normal(3.2, 1.3), 0.0, 8.0))

    elif zone_name == "Computer Laboratory":
        # Open Mon-Fri 08:00 - 19:59 (extended evening lab hours); servers stay on 24/7
        if not is_weekend and 8 <= hour <= 19:
            operating_status = "Open"
            if 10 <= hour <= 17:
                occ_mean = 48
            else:
                occ_mean = 28
            occupancy = int(np.clip(rng.normal(occ_mean, 9), 10, 65))
            elec_kwh = float(
                np.clip(
                    18.0 + 0.62 * occupancy + rng.normal(0.0, 2.4),
                    22.0,
                    66.0,
                )
            )
            water_liters = float(
                np.clip(
                    18.0 + 1.55 * occupancy + rng.normal(0.0, 10.0),
                    20.0,
                    155.0,
                )
            )
        else:
            operating_status = "Closed"
            occupancy = 0
            # Higher baseline than Classroom Block due to UPS, switches, and server rack
            elec_kwh = float(np.clip(rng.normal(7.6, 0.65), 5.8, 9.8))
            water_liters = float(np.clip(rng.normal(2.2, 0.9), 0.0, 6.0))

    elif zone_name == "Seminar Hall":
        # Scheduled events on Tue/Thu/Fri daytime and occasional Saturday afternoon
        has_weekday_event = (
            not is_weekend
            and dt.weekday() in (0, 1, 3, 4)
            and 9 <= hour <= 16
            and (dt.day + hour) % 3 != 0
        )
        has_weekend_event = is_weekend and dt.weekday() == 5 and 10 <= hour <= 15 and dt.day % 2 == 0
        if has_weekday_event or has_weekend_event:
            operating_status = "Open"
            occupancy = int(np.clip(rng.normal(145, 32), 45, 220))
            # Central chilled-water HVAC + stage AV produces high legitimate load
            elec_kwh = float(
                np.clip(
                    26.0 + 0.25 * occupancy + rng.normal(0.0, 3.2),
                    32.0,
                    88.0,
                )
            )
            water_liters = float(
                np.clip(
                    60.0 + 2.1 * occupancy + rng.normal(0.0, 28.0),
                    95.0,
                    580.0,
                )
            )
        else:
            operating_status = "Closed"
            occupancy = 0
            elec_kwh = float(np.clip(rng.normal(3.1, 0.45), 2.0, 4.6))
            water_liters = float(np.clip(rng.normal(4.0, 1.5), 0.0, 10.0))
    else:
        raise ValueError(f"Unknown campus zone: {zone_name}")

    return {
        "reading_id": _make_reading_id(zone_name, dt),
        "timestamp": dt.strftime("%Y-%m-%d %H:%M:%S"),
        "zone_name": zone_name,
        "electricity_kwh": round(elec_kwh * scale * intra_factor, 2),
        "water_liters": round(water_liters * scale * intra_factor, 2),
        "occupancy_count": occupancy,
        "operating_status": operating_status,
        "day_type": day_type,
        "time_category": time_category,
        "is_simulated": 1,
        "data_split": data_split,
        "scenario_tag": "normal",
    }


def generate_historical_dataset(
    days: int = 35,
    end_dt: datetime | None = None,
    seed: int = 42,
    train_ratio: float = 0.8,
    save_csv_path: str | Path | None = DEFAULT_CSV_PATH,
    interval_minutes: int = 60,
) -> list[dict[str, Any]]:
    """Generate simulated readings across all three zones for ``days`` days.

    Supports hourly (60m = 24/day), half-hourly (30m = 48/day), or
    quarter-hourly (15m = 96/day) sampling intervals. Splits chronologically
    into ``train`` and ``validation`` subsets.
    """
    if days < 30:
        raise ValueError("Historical simulation requires at least 30 days of data.")
    if interval_minutes not in (15, 30, 60):
        raise ValueError("interval_minutes must be one of 15, 30, or 60.")

    rng = np.random.default_rng(seed)
    if end_dt is None:
        now = datetime.now().replace(minute=0, second=0, microsecond=0)
        end_dt = now - timedelta(minutes=interval_minutes)

    total_steps = (days * 24 * 60) // interval_minutes
    start_dt = end_dt - timedelta(minutes=(total_steps - 1) * interval_minutes)
    train_cutoff_step = int(total_steps * train_ratio)

    readings: list[dict[str, Any]] = []
    for step_idx in range(total_steps):
        current_dt = start_dt + timedelta(minutes=step_idx * interval_minutes)
        split = "train" if step_idx < train_cutoff_step else "validation"
        for zone_name in ZONES:
            readings.append(
                _simulate_zone_hour(
                    zone_name,
                    current_dt,
                    rng,
                    data_split=split,
                    interval_minutes=interval_minutes,
                )
            )

    if save_csv_path is not None:
        csv_path = Path(save_csv_path)
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(readings).to_csv(csv_path, index=False)

    return readings


def _next_occurrence_for_hour(hour: int, minute: int = 0) -> datetime:
    """Return the next upcoming occurrence of ``hour:minute`` so live tests avoid historical collisions."""
    now = datetime.now().replace(second=0, microsecond=0)
    candidate = now.replace(hour=hour, minute=minute)
    if candidate <= now:
        candidate += timedelta(days=1)
    return candidate


def generate_normal_reading(
    zone_name: str = "Classroom Block",
    timestamp: datetime | None = None,
    seed: int | None = None,
) -> dict[str, Any]:
    """Generate a single simulated normal reading for live testing."""
    rng = np.random.default_rng(seed)
    if timestamp is None:
        # Default to an upcoming weekday 11:00 AM so normal occupied behavior is shown
        base = _next_occurrence_for_hour(11, 0)
        while base.weekday() >= 5:
            base += timedelta(days=1)
        timestamp = base

    reading = _simulate_zone_hour(zone_name, timestamp, rng, data_split="live_test")
    uid = uuid.uuid4().hex[:6].upper()
    reading["reading_id"] = _make_reading_id(zone_name, timestamp, suffix=f"NRM-{uid}")
    reading["scenario_tag"] = "normal_test"
    return reading


def generate_scenario_a_electricity_wastage(
    zone_name: str = "Classroom Block",
    timestamp: datetime | None = None,
    electricity_kwh: float = 24.8,
) -> dict[str, Any]:
    """Scenario A: Unexpected electricity consumption while closed & unoccupied at 11 PM."""
    if timestamp is None:
        timestamp = _next_occurrence_for_hour(23, 0)
    uid = uuid.uuid4().hex[:6].upper()
    return {
        "reading_id": _make_reading_id(zone_name, timestamp, suffix=f"SCENA-{uid}"),
        "timestamp": timestamp.strftime("%Y-%m-%d %H:%M:%S"),
        "zone_name": zone_name,
        "electricity_kwh": round(float(electricity_kwh), 2),
        "water_liters": 3.4,
        "occupancy_count": 0,
        "operating_status": "Closed",
        "day_type": classify_day_type(timestamp),
        "time_category": classify_time_category(timestamp.hour),
        "is_simulated": 1,
        "data_split": "live_test",
        "scenario_tag": "scenario_a_electricity_wastage",
    }


def generate_scenario_b_water_anomaly(
    zone_name: str = "Classroom Block",
    timestamp: datetime | None = None,
    water_liters: float = 425.0,
) -> dict[str, Any]:
    """Scenario B: Unusual water consumption while closed & unoccupied at 2 AM."""
    if timestamp is None:
        timestamp = _next_occurrence_for_hour(2, 0)
    uid = uuid.uuid4().hex[:6].upper()
    return {
        "reading_id": _make_reading_id(zone_name, timestamp, suffix=f"SCENB-{uid}"),
        "timestamp": timestamp.strftime("%Y-%m-%d %H:%M:%S"),
        "zone_name": zone_name,
        "electricity_kwh": 1.45,
        "water_liters": round(float(water_liters), 2),
        "occupancy_count": 0,
        "operating_status": "Closed",
        "day_type": classify_day_type(timestamp),
        "time_category": classify_time_category(timestamp.hour),
        "is_simulated": 1,
        "data_split": "live_test",
        "scenario_tag": "scenario_b_water_anomaly",
    }


def generate_consumption_spike(
    zone_name: str = "Computer Laboratory",
    timestamp: datetime | None = None,
    electricity_kwh: float = 92.5,
    water_liters: float = 310.0,
) -> dict[str, Any]:
    """Generate a combined or acute off-pattern consumption spike for testing."""
    if timestamp is None:
        timestamp = _next_occurrence_for_hour(22, 30)
    uid = uuid.uuid4().hex[:6].upper()
    return {
        "reading_id": _make_reading_id(zone_name, timestamp, suffix=f"SPIKE-{uid}"),
        "timestamp": timestamp.strftime("%Y-%m-%d %H:%M:%S"),
        "zone_name": zone_name,
        "electricity_kwh": round(float(electricity_kwh), 2),
        "water_liters": round(float(water_liters), 2),
        "occupancy_count": 0,
        "operating_status": "Closed",
        "day_type": classify_day_type(timestamp),
        "time_category": classify_time_category(timestamp.hour),
        "is_simulated": 1,
        "data_split": "live_test",
        "scenario_tag": "consumption_spike",
    }
