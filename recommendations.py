"""Conservation recommendation engine for GreenCampus AI.

Maps ML-detected anomalies and their contextual attributes (zone, occupancy,
operating status, resource type, and deviation magnitude) to specific,
actionable facility recommendations.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any
import uuid


def _priority_from_severity(severity: str) -> str:
    mapping = {
        "Critical": "Immediate",
        "High": "High",
        "Medium": "Medium",
        "Low": "Low",
    }
    return mapping.get(severity, "Medium")


def generate_recommendation(
    anomaly_record: dict[str, Any],
    operating_status: str = "Closed",
    occupancy_count: int = 0,
) -> dict[str, Any] | None:
    """Create a contextual conservation recommendation for a flagged anomaly."""
    if not anomaly_record.get("is_anomaly"):
        return None

    zone = str(anomaly_record["zone_name"])
    resource_type = str(anomaly_record["resource_type"])
    severity = str(anomaly_record["severity"])

    obs_kwh = float(anomaly_record["observed_electricity_kwh"])
    exp_kwh = float(anomaly_record["expected_electricity_kwh"])
    obs_water = float(anomaly_record["observed_water_liters"])
    exp_water = float(anomaly_record["expected_water_liters"])

    avoidable_kwh = (
        round(max(0.0, obs_kwh - exp_kwh), 2)
        if "Electricity" in resource_type
        else 0.0
    )
    avoidable_liters = (
        round(max(0.0, obs_water - exp_water), 2)
        if "Water" in resource_type
        else 0.0
    )

    actions: list[str] = []
    if "Electricity" in resource_type:
        if zone == "Classroom Block":
            if operating_status == "Closed" and occupancy_count == 0:
                title = "Switch Off Idle Lighting, Fans & Equipment"
                actions.append(
                    "Inspect unnecessary lighting, fans, and electrical equipment in "
                    "Classroom Block; cut after-hours floor breakers."
                )
            else:
                title = "Audit Classroom Peak Load"
                actions.append(
                    "Check classroom lighting, fans, and idle projectors against room occupancy."
                )
        elif zone == "Computer Laboratory":
            title = "Enforce Lab Shutdown & HVAC Setbacks"
            actions.append(
                "Verify workstation auto-shutdown schedules and turn off non-server HVAC after hours."
            )
        elif zone == "Seminar Hall":
            title = "Review Event HVAC & AV Schedules"
            actions.append(
                "Power down central chiller dampers and stage AV racks between scheduled events."
            )
        else:
            title = f"Inspect Electrical Load in {zone}"
            actions.append(
                f"Audit active circuits in {zone} and shut off non-essential loads."
            )

    if "Water" in resource_type:
        water_title = f"Check {zone} Water Supply for Possible Leak"
        title = water_title if resource_type == "Water" else f"{title} & Check Water Supply"
        actions.append(
            f"Inspect {zone} supply valves and restroom fixtures for a possible leak "
            "(physical inspection is required to confirm)."
        )

    action_text = " ".join(actions)
    return {
        "recommendation_id": f"REC-{uuid.uuid4().hex[:10].upper()}",
        "anomaly_id": str(anomaly_record["anomaly_id"]),
        "reading_id": str(anomaly_record["reading_id"]),
        "zone_name": zone,
        "resource_type": resource_type,
        "title": title,
        "action_text": action_text,
        "priority": _priority_from_severity(severity),
        "estimated_avoidable_kwh": avoidable_kwh,
        "estimated_avoidable_liters": avoidable_liters,
        "status": "Open",
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
    }


def generate_recommendations_batch(
    anomaly_records: list[dict[str, Any]],
    readings_lookup: dict[str, dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Generate recommendations for all flagged anomalies in a batch."""
    recs: list[dict[str, Any]] = []
    for record in anomaly_records:
        if not record.get("is_anomaly"):
            continue
        meta = (readings_lookup or {}).get(str(record["reading_id"]), {})
        rec = generate_recommendation(
            record,
            operating_status=str(meta.get("operating_status", "Closed")),
            occupancy_count=int(meta.get("occupancy_count", 0)),
        )
        if rec is not None:
            recs.append(rec)
    return recs
