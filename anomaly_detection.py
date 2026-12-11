"""Machine-learning contextual anomaly detection for GreenCampus AI.

Uses Scikit-learn ``LocalOutlierFactor(novelty=True)`` pipelines with
``StandardScaler`` per campus zone, trained strictly on historical normal
readings (``data_split == 'train'`` and ``scenario_tag == 'normal'``).

Why LOF over axis-aligned Isolation Forest for contextual telemetry:
Off-hours wastage (e.g., 24.8 kWh in a Closed Classroom Block at 11 PM) lies
inside the numeric range of normal daytime Classroom Block consumption (8-34 kWh).
Density-based LOF measures local reachability distance to the k=20 nearest
contextual neighbors (matching occupancy, operating status, and time of day),
cleanly isolating off-pattern usage without flagging busy occupied hours.

Models and training-derived contextual baselines are persisted locally via
``joblib`` in ``models/anomaly_model.pkl``.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import math
from pathlib import Path
from typing import Any
import uuid

import joblib
import numpy as np
import pandas as pd
from sklearn.neighbors import LocalOutlierFactor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "anomaly_model.pkl"
MODEL_VERSION = "LOF-Contextual-v1.0"

FEATURE_COLUMNS = [
    "electricity_kwh",
    "water_liters",
    "occupancy_count",
    "is_open",
    "is_weekend",
    "hour_sin",
    "hour_cos",
]


def prepare_feature_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Extract numeric contextual features from raw reading rows."""
    if df.empty:
        return pd.DataFrame(columns=FEATURE_COLUMNS)

    ts = pd.to_datetime(df["timestamp"])
    hours = ts.dt.hour.astype(float)
    return pd.DataFrame(
        {
            "electricity_kwh": df["electricity_kwh"].astype(float).values,
            "water_liters": df["water_liters"].astype(float).values,
            "occupancy_count": df["occupancy_count"].astype(float).values,
            "is_open": (df["operating_status"] == "Open").astype(float).values,
            "is_weekend": (df["day_type"] == "weekend").astype(float).values,
            "hour_sin": np.sin(2.0 * math.pi * hours / 24.0).values,
            "hour_cos": np.cos(2.0 * math.pi * hours / 24.0).values,
        },
        index=df.index,
    )


@dataclass
class AnomalyDetector:
    """Contextual Local Outlier Factor (LOF) detector per campus zone."""

    zone_models: dict[str, Pipeline]
    baselines: dict[tuple[str, str, str], dict[str, float]]
    fallback_baselines: dict[tuple[str, str], dict[str, float]]
    trained_at: str
    train_row_count: int
    contamination: float = 0.015
    n_neighbors: int = 20
    model_version: str = MODEL_VERSION

    @classmethod
    def train(
        cls,
        train_df: pd.DataFrame,
        contamination: float = 0.015,
        n_neighbors: int = 20,
    ) -> "AnomalyDetector":
        """Train per-zone LOF pipelines exclusively on normal training data."""
        clean_df = train_df[
            (train_df["scenario_tag"] == "normal")
            & (train_df["data_split"] == "train")
        ].copy()
        if clean_df.empty:
            raise ValueError(
                "Training dataset is empty after filtering for normal training split."
            )

        zone_models: dict[str, Pipeline] = {}
        for zone_name, group in clean_df.groupby("zone_name"):
            x_train = prepare_feature_frame(group)
            k = min(n_neighbors, max(2, len(x_train) - 1))
            pipeline = Pipeline(
                [
                    ("scaler", StandardScaler()),
                    (
                        "lof",
                        LocalOutlierFactor(
                            n_neighbors=k,
                            novelty=True,
                            contamination=contamination,
                        ),
                    ),
                ]
            )
            pipeline.fit(x_train)
            zone_models[str(zone_name)] = pipeline

        baselines: dict[tuple[str, str, str], dict[str, float]] = {}
        for (zone_name, status, time_cat), grp in clean_df.groupby(
            ["zone_name", "operating_status", "time_category"]
        ):
            baselines[(str(zone_name), str(status), str(time_cat))] = {
                "expected_kwh": float(grp["electricity_kwh"].mean()),
                "std_kwh": max(float(grp["electricity_kwh"].std(ddof=0)), 0.5),
                "p95_kwh": float(grp["electricity_kwh"].quantile(0.95)),
                "expected_water": float(grp["water_liters"].mean()),
                "std_water": max(float(grp["water_liters"].std(ddof=0)), 1.5),
                "p95_water": float(grp["water_liters"].quantile(0.95)),
                "expected_occupancy": float(grp["occupancy_count"].mean()),
            }

        fallback_baselines: dict[tuple[str, str], dict[str, float]] = {}
        for (zone_name, status), grp in clean_df.groupby(
            ["zone_name", "operating_status"]
        ):
            fallback_baselines[(str(zone_name), str(status))] = {
                "expected_kwh": float(grp["electricity_kwh"].mean()),
                "std_kwh": max(float(grp["electricity_kwh"].std(ddof=0)), 0.5),
                "p95_kwh": float(grp["electricity_kwh"].quantile(0.95)),
                "expected_water": float(grp["water_liters"].mean()),
                "std_water": max(float(grp["water_liters"].std(ddof=0)), 1.5),
                "p95_water": float(grp["water_liters"].quantile(0.95)),
                "expected_occupancy": float(grp["occupancy_count"].mean()),
            }

        return cls(
            zone_models=zone_models,
            baselines=baselines,
            fallback_baselines=fallback_baselines,
            trained_at=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
            train_row_count=int(len(clean_df)),
            contamination=contamination,
            n_neighbors=n_neighbors,
            model_version=MODEL_VERSION,
        )

    def save(self, path: str | Path = DEFAULT_MODEL_PATH) -> Path:
        """Persist trained detector bundle locally via joblib."""
        model_path = Path(path)
        model_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, model_path)
        return model_path

    @classmethod
    def load(cls, path: str | Path = DEFAULT_MODEL_PATH) -> "AnomalyDetector":
        """Load trained detector bundle from disk."""
        return joblib.load(Path(path))

    def _lookup_baseline(
        self, zone_name: str, operating_status: str, time_category: str
    ) -> dict[str, float]:
        key = (zone_name, operating_status, time_category)
        if key in self.baselines:
            return self.baselines[key]
        fb_key = (zone_name, operating_status)
        if fb_key in self.fallback_baselines:
            return self.fallback_baselines[fb_key]
        return {
            "expected_kwh": 5.0,
            "std_kwh": 2.0,
            "p95_kwh": 10.0,
            "expected_water": 15.0,
            "std_water": 5.0,
            "p95_water": 30.0,
            "expected_occupancy": 0.0,
        }

    def predict_readings(self, readings_df: pd.DataFrame) -> list[dict[str, Any]]:
        """Run LOF inference + contextual attribution on readings."""
        if readings_df.empty:
            return []

        results: list[dict[str, Any]] = []
        now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")

        for zone_name, group in readings_df.groupby("zone_name", sort=False):
            pipeline = self.zone_models.get(str(zone_name))
            if pipeline is None:
                raise KeyError(f"No trained LOF model for zone '{zone_name}'.")

            x_eval = prepare_feature_frame(group)
            raw_preds = pipeline.predict(x_eval)  # -1 = outlier, 1 = inlier
            decision_scores = pipeline.decision_function(x_eval)  # <0 => anomalous

            for idx, (_, row) in enumerate(group.iterrows()):
                is_lof_outlier = int(raw_preds[idx] == -1)
                score = float(decision_scores[idx])
                baseline = self._lookup_baseline(
                    str(row["zone_name"]),
                    str(row["operating_status"]),
                    str(row["time_category"]),
                )

                obs_kwh = float(row["electricity_kwh"])
                exp_kwh = baseline["expected_kwh"]
                std_kwh = baseline["std_kwh"]
                kwh_z = (obs_kwh - exp_kwh) / std_kwh

                obs_water = float(row["water_liters"])
                exp_water = baseline["expected_water"]
                std_water = baseline["std_water"]
                water_z = (obs_water - exp_water) / std_water

                elec_excess = obs_kwh > max(baseline["p95_kwh"] * 1.15, exp_kwh + 2.5 * std_kwh)
                water_excess = obs_water > max(
                    baseline["p95_water"] * 1.15, exp_water + 2.5 * std_water
                )
                is_anomaly = int(
                    is_lof_outlier == 1 and (score <= -0.35 or elec_excess or water_excess)
                )

                if not is_anomaly:
                    resource_type = "None"
                    severity = "Normal"
                    explanation = (
                        f"Normal for {row['zone_name']} ({row['operating_status']}, "
                        f"{row['occupancy_count']} occ): {obs_kwh:.1f} kWh & {obs_water:.0f} L "
                        f"match baseline (LOF {score:+.2f})."
                    )
                else:
                    if elec_excess and water_excess:
                        resource_type = "Electricity & Water"
                    elif water_z >= kwh_z and water_excess:
                        resource_type = "Water"
                    elif elec_excess:
                        resource_type = "Electricity"
                    elif water_z > kwh_z:
                        resource_type = "Water"
                    else:
                        resource_type = "Electricity"

                    max_z = max(abs(kwh_z), abs(water_z))
                    if max_z >= 8.0 or score <= -4.0:
                        severity = "Critical"
                    elif max_z >= 4.5 or score <= -2.0:
                        severity = "High"
                    elif max_z >= 2.5 or score <= -0.75:
                        severity = "Medium"
                    else:
                        severity = "Low"

                    explanation = _build_anomaly_explanation(
                        row=row,
                        resource_type=resource_type,
                        obs_kwh=obs_kwh,
                        exp_kwh=exp_kwh,
                        obs_water=obs_water,
                        exp_water=exp_water,
                        score=score,
                    )

                results.append(
                    {
                        "anomaly_id": f"ANOM-{uuid.uuid4().hex[:10].upper()}",
                        "reading_id": str(row["reading_id"]),
                        "timestamp": str(row["timestamp"]),
                        "zone_name": str(row["zone_name"]),
                        "resource_type": resource_type,
                        "is_anomaly": is_anomaly,
                        "anomaly_score": round(score, 4),
                        "severity": severity,
                        "observed_electricity_kwh": round(obs_kwh, 2),
                        "expected_electricity_kwh": round(exp_kwh, 2),
                        "observed_water_liters": round(obs_water, 2),
                        "expected_water_liters": round(exp_water, 2),
                        "explanation": explanation,
                        "model_version": self.model_version,
                        "detected_at": now_str,
                    }
                )

        return results

    def evaluate_validation_split(self, validation_df: pd.DataFrame) -> dict[str, Any]:
        """Compute offline validation metrics on unseen normal readings."""
        if validation_df.empty:
            return {"validation_count": 0, "false_positive_rate": 0.0, "flagged_count": 0}
        preds = self.predict_readings(validation_df)
        flagged = sum(1 for item in preds if item["is_anomaly"] == 1)
        total = len(preds)
        return {
            "validation_count": total,
            "flagged_count": flagged,
            "false_positive_rate": round((flagged / total) * 100.0, 2) if total else 0.0,
        }


def _build_anomaly_explanation(
    row: pd.Series,
    resource_type: str,
    obs_kwh: float,
    exp_kwh: float,
    obs_water: float,
    exp_water: float,
    score: float,
) -> str:
    """Generate concise, transparent explanation for an ML-flagged anomaly."""
    occ = int(row["occupancy_count"])
    status = str(row["operating_status"])
    time_cat = str(row["time_category"])
    zone = str(row["zone_name"])

    details: list[str] = []
    if "Electricity" in resource_type:
        ratio = obs_kwh / max(exp_kwh, 0.1)
        details.append(f"Electricity {obs_kwh:.1f} vs ~{exp_kwh:.1f} kWh ({ratio:.1f}×)")
    if "Water" in resource_type:
        ratio = obs_water / max(exp_water, 0.1)
        details.append(f"Water {obs_water:.0f} vs ~{exp_water:.0f} L ({ratio:.1f}×)")

    context_note = (
        "Avoidable off-hours usage likely."
        if status == "Closed" and occ == 0
        else "Unusual load for current occupancy."
    )
    return (
        f"Unusual {resource_type.lower()} in {zone} ({status}, {occ} occ, {time_cat}): "
        f"{' & '.join(details)} — LOF {score:+.2f}. {context_note}"
    )


def load_or_train_detector(
    readings_df: pd.DataFrame,
    model_path: str | Path = DEFAULT_MODEL_PATH,
    force_retrain: bool = False,
) -> AnomalyDetector:
    """Load persisted model if valid, otherwise train on normal training data."""
    path = Path(model_path)
    if path.exists() and not force_retrain:
        try:
            loaded = AnomalyDetector.load(path)
            if isinstance(loaded, AnomalyDetector) and loaded.zone_models:
                return loaded
        except Exception:
            pass
    detector = AnomalyDetector.train(readings_df)
    detector.save(path)
    return detector
