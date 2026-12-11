"""Resource and financial savings estimator for GreenCampus AI.

Transparently separates:
1. Measured (simulated) total consumption.
2. Estimated avoidable consumption derived from ML-flagged anomalies.
3. Estimated financial savings in INR (₹) under user-configurable tariffs.

Estimated savings are explicitly framed as analytical estimates rather than
verified metered savings.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd

DEFAULT_ELECTRICITY_TARIFF_INR_PER_KWH = 8.50
DEFAULT_WATER_TARIFF_INR_PER_KL = 60.00  # ₹60 per 1,000 litres (₹0.06 / litre)
INDIA_GRID_CO2_KG_PER_KWH = 0.71


@dataclass(frozen=True)
class TariffConfig:
    """Configurable local utility tariff assumptions."""

    electricity_inr_per_kwh: float = DEFAULT_ELECTRICITY_TARIFF_INR_PER_KWH
    water_inr_per_kiloliter: float = DEFAULT_WATER_TARIFF_INR_PER_KL

    @property
    def water_inr_per_liter(self) -> float:
        return self.water_inr_per_kiloliter / 1000.0


def calculate_savings_summary(
    readings_df: pd.DataFrame,
    anomalies_df: pd.DataFrame,
    tariffs: TariffConfig | None = None,
) -> dict[str, Any]:
    """Compute measured vs estimated avoidable resource & financial metrics."""
    cfg = tariffs or TariffConfig()

    if readings_df.empty:
        measured_kwh = 0.0
        measured_liters = 0.0
    else:
        measured_kwh = float(readings_df["electricity_kwh"].sum())
        measured_liters = float(readings_df["water_liters"].sum())

    if anomalies_df.empty:
        avoidable_kwh = 0.0
        avoidable_liters = 0.0
        flagged_count = 0
        zone_breakdown: list[dict[str, Any]] = []
    else:
        flagged = anomalies_df[anomalies_df["is_anomaly"] == 1].copy()
        flagged_count = int(len(flagged))

        if flagged.empty:
            avoidable_kwh = 0.0
            avoidable_liters = 0.0
            zone_breakdown = []
        else:
            flagged["avoidable_kwh"] = flagged.apply(
                lambda r: max(
                    0.0,
                    float(r["observed_electricity_kwh"]) - float(r["expected_electricity_kwh"]),
                )
                if "Electricity" in str(r["resource_type"])
                else 0.0,
                axis=1,
            )
            flagged["avoidable_liters"] = flagged.apply(
                lambda r: max(
                    0.0,
                    float(r["observed_water_liters"]) - float(r["expected_water_liters"]),
                )
                if "Water" in str(r["resource_type"])
                else 0.0,
                axis=1,
            )
            avoidable_kwh = float(flagged["avoidable_kwh"].sum())
            avoidable_liters = float(flagged["avoidable_liters"].sum())

            grouped = (
                flagged.groupby("zone_name", as_index=False)
                .agg(
                    anomaly_count=("anomaly_id", "count"),
                    avoidable_kwh=("avoidable_kwh", "sum"),
                    avoidable_liters=("avoidable_liters", "sum"),
                )
                .sort_values("avoidable_kwh", ascending=False)
            )
            zone_breakdown = []
            for _, row in grouped.iterrows():
                ekwh = float(row["avoidable_kwh"])
                eliters = float(row["avoidable_liters"])
                esave = ekwh * cfg.electricity_inr_per_kwh
                wsave = eliters * cfg.water_inr_per_liter
                zone_breakdown.append(
                    {
                        "zone_name": str(row["zone_name"]),
                        "anomaly_count": int(row["anomaly_count"]),
                        "estimated_avoidable_kwh": round(ekwh, 2),
                        "estimated_avoidable_liters": round(eliters, 2),
                        "estimated_electricity_savings_inr": round(esave, 2),
                        "estimated_water_savings_inr": round(wsave, 2),
                        "estimated_total_savings_inr": round(esave + wsave, 2),
                    }
                )

    est_elec_cost_measured = measured_kwh * cfg.electricity_inr_per_kwh
    est_water_cost_measured = measured_liters * cfg.water_inr_per_liter

    est_elec_savings = avoidable_kwh * cfg.electricity_inr_per_kwh
    est_water_savings = avoidable_liters * cfg.water_inr_per_liter
    est_total_savings = est_elec_savings + est_water_savings

    # Monthly recurring projection if detected abnormal hours recur daily (30 days/month)
    # Clearly labeled as an illustrative scenario estimate, not verified savings.
    monthly_projected_savings_inr = est_total_savings * 30.0 if flagged_count > 0 else 0.0
    est_co2_avoided_kg = avoidable_kwh * INDIA_GRID_CO2_KG_PER_KWH

    return {
        "measured_electricity_kwh": round(measured_kwh, 2),
        "measured_water_liters": round(measured_liters, 2),
        "measured_electricity_cost_inr": round(est_elec_cost_measured, 2),
        "measured_water_cost_inr": round(est_water_cost_measured, 2),
        "estimated_avoidable_kwh": round(avoidable_kwh, 2),
        "estimated_avoidable_liters": round(avoidable_liters, 2),
        "estimated_electricity_savings_inr": round(est_elec_savings, 2),
        "estimated_water_savings_inr": round(est_water_savings, 2),
        "estimated_total_savings_inr": round(est_total_savings, 2),
        "estimated_monthly_projection_inr": round(monthly_projected_savings_inr, 2),
        "estimated_co2_avoided_kg": round(est_co2_avoided_kg, 2),
        "flagged_anomaly_count": flagged_count,
        "electricity_tariff_inr_per_kwh": cfg.electricity_inr_per_kwh,
        "water_tariff_inr_per_kiloliter": cfg.water_inr_per_kiloliter,
        "zone_breakdown": zone_breakdown,
    }
