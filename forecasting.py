"""Next-period consumption forecasting for GreenCampus AI.

Uses local Scikit-learn Ridge Regression over historical normal patterns
(cyclical hour features, day type, operating schedule, and zone historical
averages) to estimate next-24-hour consumption. All forecasts are clearly
labeled as analytical estimates.
"""

from __future__ import annotations

from datetime import datetime, timedelta
import math

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def _build_forecast_features(
    timestamps: pd.Series,
    operating_status: pd.Series,
) -> pd.DataFrame:
    ts = pd.to_datetime(timestamps)
    hours = ts.dt.hour.astype(float)
    is_weekend = (ts.dt.day_of_week >= 5).astype(float)
    is_open = (operating_status == "Open").astype(float)
    return pd.DataFrame(
        {
            "is_open": is_open.values,
            "is_weekend": is_weekend.values,
            "hour_sin": np.sin(2.0 * math.pi * hours / 24.0).values,
            "hour_cos": np.cos(2.0 * math.pi * hours / 24.0).values,
            "hour_sin2": np.sin(4.0 * math.pi * hours / 24.0).values,
            "hour_cos2": np.cos(4.0 * math.pi * hours / 24.0).values,
        }
    )


def _expected_future_status(zone_name: str, dt: datetime) -> str:
    is_weekend = dt.weekday() >= 5
    h = dt.hour
    if zone_name == "Classroom Block":
        return "Open" if (not is_weekend and 8 <= h <= 17) else "Closed"
    if zone_name == "Computer Laboratory":
        return "Open" if (not is_weekend and 8 <= h <= 19) else "Closed"
    if zone_name == "Seminar Hall":
        if not is_weekend and dt.weekday() in (0, 1, 3, 4) and 9 <= h <= 16:
            return "Open"
        if is_weekend and dt.weekday() == 5 and 10 <= h <= 15:
            return "Open"
        return "Closed"
    return "Closed"


def forecast_next_hours(
    readings_df: pd.DataFrame,
    zone_name: str,
    horizon_hours: int = 24,
) -> pd.DataFrame:
    """Forecast next-period hourly electricity and water consumption estimates."""
    zone_df = readings_df[
        (readings_df["zone_name"] == zone_name)
        & (readings_df["scenario_tag"] == "normal")
    ].copy()
    if zone_df.empty:
        zone_df = readings_df[readings_df["zone_name"] == zone_name].copy()
    if zone_df.empty:
        return pd.DataFrame()

    zone_df["ts_dt"] = pd.to_datetime(zone_df["timestamp"])
    # Aggregate to hourly totals so 15-min, 30-min, and 60-min intervals forecast on a unified hourly scale
    zone_df["hour_bucket"] = zone_df["ts_dt"].dt.floor("1h")
    hourly_df = (
        zone_df.groupby("hour_bucket", as_index=False)
        .agg(
            electricity_kwh=("electricity_kwh", "sum"),
            water_liters=("water_liters", "sum"),
            operating_status=("operating_status", "first"),
        )
        .sort_values("hour_bucket")
    )
    hourly_df["timestamp"] = hourly_df["hour_bucket"].dt.strftime("%Y-%m-%d %H:%M:%S")
    hourly_df["ts_dt"] = hourly_df["hour_bucket"]

    x_train = _build_forecast_features(hourly_df["timestamp"], hourly_df["operating_status"])
    y_elec = hourly_df["electricity_kwh"].astype(float).values
    y_water = hourly_df["water_liters"].astype(float).values

    elec_model = Pipeline([("scaler", StandardScaler()), ("ridge", Ridge(alpha=1.0))])
    water_model = Pipeline([("scaler", StandardScaler()), ("ridge", Ridge(alpha=1.0))])
    elec_model.fit(x_train, y_elec)
    water_model.fit(x_train, y_water)

    # Also compute contextual hourly profile averages for blending transparency
    hourly_df["hour"] = hourly_df["ts_dt"].dt.hour
    hourly_df["is_weekend"] = hourly_df["ts_dt"].dt.day_of_week >= 5
    profile = hourly_df.groupby(["hour", "is_weekend", "operating_status"])[
        ["electricity_kwh", "water_liters"]
    ].mean()

    last_ts = hourly_df["ts_dt"].max().to_pydatetime().replace(minute=0, second=0, microsecond=0)
    future_rows = []
    for step in range(1, horizon_hours + 1):
        fut_dt = last_ts + timedelta(hours=step)
        status = _expected_future_status(zone_name, fut_dt)
        future_rows.append(
            {
                "timestamp": fut_dt.strftime("%Y-%m-%d %H:%M:%S"),
                "hour": fut_dt.hour,
                "is_weekend": fut_dt.weekday() >= 5,
                "operating_status": status,
            }
        )

    fut_df = pd.DataFrame(future_rows)
    x_fut = _build_forecast_features(fut_df["timestamp"], fut_df["operating_status"])
    pred_elec = np.clip(elec_model.predict(x_fut), 0.5, None)
    pred_water = np.clip(water_model.predict(x_fut), 0.0, None)

    blended_elec = []
    blended_water = []
    for idx, row in fut_df.iterrows():
        key = (int(row["hour"]), bool(row["is_weekend"]), str(row["operating_status"]))
        if key in profile.index:
            prof_e = float(profile.loc[key, "electricity_kwh"])
            prof_w = float(profile.loc[key, "water_liters"])
            blended_elec.append(round(0.6 * prof_e + 0.4 * float(pred_elec[idx]), 2))
            blended_water.append(round(0.6 * prof_w + 0.4 * float(pred_water[idx]), 2))
        else:
            blended_elec.append(round(float(pred_elec[idx]), 2))
            blended_water.append(round(float(pred_water[idx]), 2))

    fut_df["zone_name"] = zone_name
    fut_df["estimated_electricity_kwh"] = blended_elec
    fut_df["estimated_water_liters"] = blended_water
    fut_df["is_estimate"] = True
    return fut_df
