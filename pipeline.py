"""End-to-end local pipeline orchestrating SQLite, ML detection, and recommendations."""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path
from typing import Any
import uuid

import pandas as pd

from anomaly_detection import (
    DEFAULT_MODEL_PATH,
    AnomalyDetector,
    load_or_train_detector,
)
from data_generator import (
    DEFAULT_CSV_PATH,
    ZONES,
    _simulate_zone_hour,
    generate_consumption_spike,
    generate_historical_dataset,
    generate_normal_reading,
    generate_scenario_a_electricity_wastage,
    generate_scenario_b_water_anomaly,
)
from database import CampusDatabase, DEFAULT_DB_PATH
from recommendations import generate_recommendations_batch


def ensure_initialized(
    db_path: str | Path = DEFAULT_DB_PATH,
    model_path: str | Path = DEFAULT_MODEL_PATH,
    csv_path: str | Path = DEFAULT_CSV_PATH,
    days: int = 35,
    seed: int = 42,
    interval_minutes: int = 60,
) -> tuple[CampusDatabase, AnomalyDetector, dict[str, Any]]:
    """Bootstrap SQLite DB with >=30 days of simulated data and train ML model if missing."""
    db = CampusDatabase(db_path)

    if db.get_reading_count() == 0:
        historical = generate_historical_dataset(
            days=days,
            seed=seed,
            save_csv_path=csv_path,
            interval_minutes=interval_minutes,
        )
        db.insert_readings(historical)

        # Ensure model is trained strictly on clean normal 'train' split
        readings_df = db.get_readings()
        detector = load_or_train_detector(
            readings_df, model_path=model_path, force_retrain=True
        )

        # Run initial validation & scan on historical validation split through real ML pipeline
        val_df = readings_df[readings_df["data_split"] == "validation"]
        if not val_df.empty:
            val_preds = detector.predict_readings(val_df)
            flagged_val = [p for p in val_preds if p["is_anomaly"] == 1]
            if flagged_val:
                db.save_anomaly_records(flagged_val)
                lookup = {
                    str(r["reading_id"]): r
                    for r in val_df.to_dict(orient="records")
                }
                recs = generate_recommendations_batch(flagged_val, lookup)
                db.save_recommendations(recs)

        # Seed Scenario A and Scenario B as initial demonstration test events
        # processed through the full pipeline (kept strictly out of training data).
        run_simulation_scenario(db, detector, "scenario_a")
        run_simulation_scenario(db, detector, "scenario_b")
    else:
        readings_df = db.get_readings()
        detector = load_or_train_detector(
            readings_df, model_path=model_path, force_retrain=False
        )

    val_df = db.get_readings(data_split="validation")
    val_metrics = detector.evaluate_validation_split(val_df)
    return db, detector, val_metrics


def _ensure_unique_timestamp(
    db: CampusDatabase, reading: dict[str, Any]
) -> dict[str, Any]:
    """Ensure live test readings never collide with existing (timestamp, zone_name) rows."""
    existing_df = db.get_readings(zone_name=str(reading["zone_name"]))
    if existing_df.empty:
        return reading
    existing_ts = set(existing_df["timestamp"].astype(str))
    ts_str = str(reading["timestamp"])
    if ts_str not in existing_ts:
        return reading

    dt = datetime.strptime(ts_str, "%Y-%m-%d %H:%M:%S")
    while dt.strftime("%Y-%m-%d %H:%M:%S") in existing_ts:
        dt += timedelta(seconds=1)
    updated = dict(reading)
    updated["timestamp"] = dt.strftime("%Y-%m-%d %H:%M:%S")
    return updated


def process_reading_through_pipeline(
    db: CampusDatabase,
    detector: AnomalyDetector,
    reading: dict[str, Any],
    event_type: str,
    description: str,
) -> dict[str, Any]:
    """Insert a simulated reading into SQLite, run IsolationForest, and persist results."""
    reading = _ensure_unique_timestamp(db, reading)
    db.insert_readings([reading])
    reading_df = pd.DataFrame([reading])
    predictions = detector.predict_readings(reading_df)
    prediction = predictions[0]

    # Save detection output into anomaly_records (both normal checks and flagged anomalies,
    # or save all scored test readings so full audit trail exists; dashboard filters is_anomaly=1).
    db.save_anomaly_records([prediction])

    recommendation: dict[str, Any] | None = None
    if prediction["is_anomaly"] == 1:
        recs = generate_recommendations_batch(
            [prediction],
            {str(reading["reading_id"]): reading},
        )
        if recs:
            db.save_recommendations(recs)
            recommendation = recs[0]

    db.log_simulation_event(
        event_id=f"EVT-{uuid.uuid4().hex[:10].upper()}",
        event_type=event_type,
        zone_name=str(reading["zone_name"]),
        description=description,
        parameters={
            "timestamp": reading["timestamp"],
            "electricity_kwh": reading["electricity_kwh"],
            "water_liters": reading["water_liters"],
            "occupancy_count": reading["occupancy_count"],
            "operating_status": reading["operating_status"],
            "scenario_tag": reading.get("scenario_tag", "custom"),
        },
        reading_id=str(reading["reading_id"]),
        model_flagged_anomaly=int(prediction["is_anomaly"]),
    )

    return {
        "reading": reading,
        "prediction": prediction,
        "recommendation": recommendation,
    }


def run_simulation_scenario(
    db: CampusDatabase,
    detector: AnomalyDetector,
    scenario_key: str,
    zone_name: str | None = None,
) -> dict[str, Any]:
    """Trigger one of the built-in simulation scenarios through the ML pipeline."""
    if scenario_key == "normal":
        target_zone = zone_name or "Classroom Block"
        reading = generate_normal_reading(zone_name=target_zone)
        desc = f"Simulated normal operating reading for {target_zone}."
    elif scenario_key == "scenario_a":
        target_zone = zone_name or "Classroom Block"
        reading = generate_scenario_a_electricity_wastage(zone_name=target_zone)
        desc = (
            f"Scenario A: Unexpected electricity consumption while {target_zone} "
            "is Closed and unoccupied at 11 PM."
        )
    elif scenario_key == "scenario_b":
        target_zone = zone_name or "Classroom Block"
        reading = generate_scenario_b_water_anomaly(zone_name=target_zone)
        desc = (
            f"Scenario B: Unusual water consumption while {target_zone} "
            "is Closed and unoccupied at 2 AM."
        )
    elif scenario_key == "spike":
        target_zone = zone_name or "Computer Laboratory"
        reading = generate_consumption_spike(zone_name=target_zone)
        desc = f"Simulated multi-resource consumption spike in {target_zone} after hours."
    else:
        raise ValueError(f"Unsupported scenario key: {scenario_key}")

    return process_reading_through_pipeline(
        db=db,
        detector=detector,
        reading=reading,
        event_type=scenario_key,
        description=desc,
    )


def run_batch_anomaly_scan(
    db: CampusDatabase,
    detector: AnomalyDetector,
    only_unscanned: bool = True,
) -> dict[str, int]:
    """Run ML anomaly detection across stored readings and persist newly detected anomalies."""
    readings_df = db.get_readings()
    if readings_df.empty:
        return {"scanned": 0, "anomalies_found": 0, "recommendations_created": 0}

    if only_unscanned:
        existing = db.get_anomalies(only_flagged=False)
        scanned_ids = set(existing["reading_id"].astype(str)) if not existing.empty else set()
        target_df = readings_df[~readings_df["reading_id"].astype(str).isin(scanned_ids)]
    else:
        target_df = readings_df

    if target_df.empty:
        return {"scanned": 0, "anomalies_found": 0, "recommendations_created": 0}

    preds = detector.predict_readings(target_df)
    flagged = [p for p in preds if p["is_anomaly"] == 1]
    if flagged:
        db.save_anomaly_records(flagged)
        # Re-read persisted anomaly_ids by reading_id so ON CONFLICT updates keep canonical anomaly_ids
        persisted_anoms = db.get_anomalies(only_flagged=True)
        id_map = (
            dict(
                zip(
                    persisted_anoms["reading_id"].astype(str),
                    persisted_anoms["anomaly_id"].astype(str),
                )
            )
            if not persisted_anoms.empty
            else {}
        )
        for item in flagged:
            rid = str(item["reading_id"])
            if rid in id_map:
                item["anomaly_id"] = id_map[rid]

        existing_recs = db.get_recommendations()
        existing_anom_ids = (
            set(existing_recs["anomaly_id"].astype(str))
            if not existing_recs.empty
            else set()
        )
        new_flagged = [
            item for item in flagged if str(item["anomaly_id"]) not in existing_anom_ids
        ]
        lookup = {str(r["reading_id"]): r for r in target_df.to_dict(orient="records")}
        recs = generate_recommendations_batch(new_flagged, lookup)
        recs_saved = db.save_recommendations(recs)
    else:
        recs_saved = 0

    return {
        "scanned": int(len(target_df)),
        "anomalies_found": int(len(flagged)),
        "recommendations_created": int(recs_saved),
    }


def reset_and_reinitialize(
    db_path: str | Path = DEFAULT_DB_PATH,
    model_path: str | Path = DEFAULT_MODEL_PATH,
    csv_path: str | Path = DEFAULT_CSV_PATH,
    days: int = 35,
    interval_minutes: int = 60,
) -> tuple[CampusDatabase, AnomalyDetector, dict[str, Any]]:
    """Reset transactional SQLite data and re-seed historical simulation + baseline tests."""
    db = CampusDatabase(db_path)
    db.reset_demo_data()
    model_file = Path(model_path)
    if model_file.exists():
        model_file.unlink()
    return ensure_initialized(
        db_path=db_path,
        model_path=model_path,
        csv_path=csv_path,
        days=days,
        interval_minutes=interval_minutes,
    )


def infer_model_interval_minutes(detector: AnomalyDetector) -> int:
    """Infer sampling interval (15, 30, or 60 min) from trained Classroom Block baseline."""
    cb_kwh = detector.baselines.get(
        ("Classroom Block", "Open", "morning"), {}
    ).get("expected_kwh", 24.0)
    if cb_kwh >= 16.0:
        return 60
    if cb_kwh >= 8.0:
        return 30
    return 15


def add_single_day_timings(
    db: CampusDatabase,
    detector: AnomalyDetector,
    target_date: datetime,
    interval_minutes: int | None = None,
    zone_name: str | None = None,
) -> dict[str, int]:
    """Generate and process sub-hourly timings for a single day into SQLite & ML."""
    import numpy as np

    if interval_minutes is None:
        interval_minutes = infer_model_interval_minutes(detector)
    if interval_minutes not in (15, 30, 60):
        raise ValueError("interval_minutes must be 15, 30, or 60.")

    rng = np.random.default_rng(int(target_date.strftime("%Y%m%d")))
    zones = [zone_name] if zone_name else list(ZONES)
    day_start = target_date.replace(hour=0, minute=0, second=0, microsecond=0)
    steps = (24 * 60) // interval_minutes

    readings: list[dict[str, Any]] = []
    for step_idx in range(steps):
        dt = day_start + timedelta(minutes=step_idx * interval_minutes)
        for z in zones:
            r = _simulate_zone_hour(
                z, dt, rng, data_split="live_test", interval_minutes=interval_minutes
            )
            r["scenario_tag"] = f"single_day_{interval_minutes}m"
            readings.append(r)

    inserted = db.insert_readings(readings)
    if inserted == 0:
        return {"inserted": 0, "anomalies_found": 0}

    preds = detector.predict_readings(pd.DataFrame(readings))
    flagged = [p for p in preds if p["is_anomaly"] == 1]
    if flagged:
        db.save_anomaly_records(flagged)
        lookup = {str(r["reading_id"]): r for r in readings}
        recs = generate_recommendations_batch(flagged, lookup)
        db.save_recommendations(recs)

    db.log_simulation_event(
        event_id=f"EVT-{uuid.uuid4().hex[:10].upper()}",
        event_type="single_day_timings",
        zone_name=zone_name or "All Zones",
        description=(
            f"Added {steps} timings/zone ({interval_minutes}-min interval) for "
            f"{day_start.strftime('%Y-%m-%d')}."
        ),
        parameters={
            "date": day_start.strftime("%Y-%m-%d"),
            "interval_minutes": interval_minutes,
            "readings_inserted": inserted,
        },
        reading_id=None,
        model_flagged_anomaly=len(flagged),
    )
    return {"inserted": int(inserted), "anomalies_found": int(len(flagged))}
