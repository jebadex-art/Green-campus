# GreenCampus AI
**Predictive Resource Consumption and Optimisation Platform**  
*Nexora 2.0 National Hackathon • Problem Statement: `EDGE-SW-04`*

> **Important Simulation Notice:** This is a **software-only IoT and edge-intelligence application**. No physical sensors or hardware meters are connected. All electricity (`kWh`), water (`litres`), and occupancy readings are software-simulated in Python (`is_simulated = 1`) and persisted locally in SQLite (`database/campus.db`).

---

## 1. Project Overview

**GreenCampus AI** is an offline-first local edge-analytics platform that monitors simulated electricity and water consumption across three independent campus zones:

1. **Classroom Block** (weekday academic schedule `08:00–18:00`, fan/lighting/projector/restroom load)
2. **Computer Laboratory** (extended lab schedule `08:00–20:00`, high workstation/HVAC load plus continuous 24/7 server/UPS baseline)
3. **Seminar Hall** (scheduled daytime/Saturday events, high-capacity central chiller & AV load when open, low standby when closed)

Using local **SQLite** storage and **Scikit-learn** contextual anomaly detection, the platform:
- Generates timestamped, context-aware simulated IoT telemetry (35 days historical + live test scenarios).
- Distinguishes legitimate busy-hour high consumption from abnormal off-hours wastage.
- Explains detected anomalies against `(zone, operating_status, time_category)` historical baselines.
- Generates targeted conservation actions and calculates **estimated** avoidable resource and financial savings (`₹`) under configurable tariffs.
- Provides next-24-hour predictive consumption **estimates** using local Ridge Regression.
- Runs completely offline on `localhost` with zero cloud APIs, external fonts, or CDN assets.

---

## 2. Problem Statement (`EDGE-SW-04`)

Educational campuses lose substantial electricity and water outside operating hours—through lights, fans, or lab workstations left powered overnight and undetected plumbing leaks—yet traditional threshold alarms either miss moderate off-hours waste or trigger false positives during legitimate peak lectures. **GreenCampus AI** solves this at the edge with context-aware machine learning that runs locally without continuous internet connectivity.

---

## 3. System Architecture

```text
+-------------------------------------------------------------------------+
|                     Streamlit Edge UI (app.py)                          |
|  Overview KPIs | Zone Cards | Plotly Analytics | ML Centre | Test Console|
+-----------------------------------+-------------------------------------+
                                    |
                                    v
+-------------------------------------------------------------------------+
|                  Orchestration Pipeline (pipeline.py)                   |
+--------+--------------------+--------------------+----------------------+
         |                    |                    |
         v                    v                    v
+----------------+   +-------------------+   +----------------------------+
| data_generator |   | anomaly_detection |   | recommendations.py         |
| 35d IoT Sim    |   | Per-zone LOF ML   |   | savings_calculator.py      |
| Scenarios A & B|   | (models/*.pkl)    |   | forecasting.py (Ridge)     |
+--------+-------+   +---------+---------+   +-------------+--------------+
         |                     |                           |
         +---------------------+---------------------------+
                               |
                               v
+-------------------------------------------------------------------------+
|             Local SQLite Storage (database/campus.db)                   |
|  zones | consumption_readings | anomaly_records | recommendations |     |
|  simulation_events                                                      |
+-------------------------------------------------------------------------+
```

---

## 4. Technology Stack & Third-Party Libraries

| Component | Technology | Role |
|---|---|---|
| Language | Python 3.12 | Core runtime & simulation |
| Frontend UI | **Streamlit** (`streamlit`) | Localhost interactive dashboard & test console |
| Data Processing | **Pandas** (`pandas`), **NumPy** (`numpy`) | Time-series aggregation & feature engineering |
| Machine Learning | **Scikit-learn** (`scikit-learn`), **Joblib** (`joblib`) | Contextual LOF anomaly detection, Ridge forecasting & `.pkl` persistence |
| Visualisation | **Plotly** (`plotly`) | Interactive offline charts (bundled local JS, no CDN) |
| Local Database | **SQLite** (`sqlite3` stdlib) | Relational offline persistence (`database/campus.db`) |
| Testing | **Pytest** (`pytest`) | Automated unit & Streamlit `AppTest` validation |

We gratefully acknowledge the open-source maintainers of Streamlit, Pandas, NumPy, Scikit-learn, Plotly, Joblib, and Pytest.

---

## 5. SQLite Database Structure (`database/campus.db`)

Implemented in `database.py` with foreign keys enabled (`PRAGMA foreign_keys = ON`) and indexes on `timestamp`, `(zone_name, timestamp)`, `data_split`, `anomaly_id`, and `created_at`:

1. **`zones`**: Reference profiles for `Classroom Block`, `Computer Laboratory`, and `Seminar Hall` (operating hours, normal open/closed baselines, max occupancy).
2. **`consumption_readings`**: Timestamped simulated IoT rows (`reading_id` PK, `UNIQUE(timestamp, zone_id)` to prevent duplicate inserts, `electricity_kwh`, `water_liters`, `occupancy_count`, `operating_status`, `day_type`, `time_category`, `is_simulated`, `data_split`, `scenario_tag`).
3. **`anomaly_records`**: ML inference outputs (`anomaly_id` PK, `reading_id` UNIQUE FK, `resource_type`, `is_anomaly`, `anomaly_score`, `severity`, observed vs expected baselines, human-readable `explanation`, `model_version`).
4. **`recommendations`**: Conservation actions tied to `anomaly_id` (`title`, `action_text`, `priority`, `estimated_avoidable_kwh`, `estimated_avoidable_liters`).
5. **`simulation_events`**: Audit trail of live console triggers and custom tests (`event_type`, `parameters_json`, `model_flagged_anomaly`).

---

## 6. Data Simulation Methodology (`data_generator.py`)

- **Duration & Granularity**: Generates **35 days** of hourly readings across all 3 zones (`35 × 24 × 3 = 2,520` readings), exported to `data/sample_data.csv` and persisted in SQLite.
- **Chronological Split**: First `80%` (`train`) is reserved strictly for ML model training; remaining `20%` (`validation`) is held out for evaluating false-positive rate on unseen normal readings.
- **Realistic Zone Profiles**:
  - **Classroom Block**: Weekday `08:00–17:59` occupied (`18–140` people, `8–34 kWh`, `40–440 L`); closed nights/weekends (`0` occupants, `~1.55 kWh` standby, `~3.2 L`).
  - **Computer Laboratory**: Weekday `08:00–19:59` occupied (`10–65` people, `22–66 kWh`, `20–155 L`); closed nights/weekends (`~7.6 kWh` continuous server/UPS rack baseline).
  - **Seminar Hall**: Scheduled weekday/Saturday events (`45–220` people, `32–88 kWh`, `95–580 L`); low standby when closed (`~3.1 kWh`).

---

## 7. Machine-Learning Methodology & Anomaly Explanation (`anomaly_detection.py`)

- **Contextual Features**: `electricity_kwh`, `water_liters`, `occupancy_count`, `is_open`, `is_weekend`, `hour_sin`, `hour_cos`.
- **Model Choice — Why Contextual LOF (`LocalOutlierFactor(novelty=True)`)**:
  During validation against `IsolationForest`, axis-aligned tree splits failed to isolate Scenario A (`24.8 kWh` in a `Closed` Classroom Block at 11 PM) because `24.8 kWh` falls inside the overall daytime training range (`8–34 kWh`). Per-zone **`LocalOutlierFactor(n_neighbors=20, novelty=True, contamination=0.015)`** with `StandardScaler` compares each observation against its 20 nearest *contextual* operating neighbors, decisively flagging Scenario A (`score = -5.38`) and Scenario B (`score = -8.41`) while keeping busy occupied Seminar Hall hours (`64 kWh`, `150` occupants, `score = +0.62`) normal and achieving a **`0.40%` validation false-positive rate** (`2 / 504`).
- **Strict Separation**: Training filters exclusively on `data_split == 'train'` and `scenario_tag == 'normal'`. Injected test anomalies are never included in training.
- **Mandatory Scenarios**:
  - **Scenario A (Unexpected Electricity Consumption)**: `Classroom Block`, `0` occupants, `Closed`, `23:00`, `24.8 kWh` → Flagged (`Electricity`) → Recommends inspecting unnecessary lighting, fans, and electrical equipment.
  - **Scenario B (Unusual Water Consumption)**: `Classroom Block`, `0` occupants, `Closed`, `02:00`, `425.0 L` → Flagged (`Water`) → Recommends inspecting water supply, valves, and plumbing for a **possible** leak (explicitly notes physical inspection is required to confirm).

---

## 8. Installation & Offline Execution Instructions

### Prerequisites
- Python 3.11 or 3.12 (`python3 --version`)

### Setup (One-Time Installation)
```bash
cd /Users/jefrin/.gemini/antigravity/scratch/GreenCampus
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Run Offline (After Disabling Wi-Fi / Internet)
```bash
source .venv/bin/activate
streamlit run app.py
```
Open the local URL displayed in the terminal (`http://127.0.0.1:8501`).  
On first launch, `ensure_initialized()` automatically creates `database/campus.db`, `data/sample_data.csv`, and `models/anomaly_model.pkl` locally with no network calls.

---

## 9. Test Cases & Validation Results

Run the full automated suite with:
```bash
.venv/bin/pytest -v tests
```

Observed results (`8 passed in 6.32s`):
- `tests/test_database.py::test_all_three_zones_and_30_plus_days_generated` — **PASSED** (3 zones, 32+ days, CSV export, duplicate prevention).
- `tests/test_database.py::test_persistence_across_database_restart` — **PASSED** (data survives closing and reopening `CampusDatabase`).
- `tests/test_anomalies.py::test_contextual_normal_and_mandatory_scenarios` — **PASSED** (validation FP rate `< 5%`, busy Seminar Hall normal, Scenario A & Scenario B detected, persisted, and paired with matching recommendations).
- `tests/test_anomalies.py::test_training_excludes_test_anomalies` — **PASSED** (injected test anomalies excluded from training count while still detected at inference).
- `tests/test_savings.py::test_savings_calculations_accuracy` — **PASSED** (measured vs avoidable kWh/L and ₹ tariff math verified).
- `tests/test_savings.py::test_forecasting_produces_24h_estimates` — **PASSED** (24-hour zone forecast estimates verified).
- `tests/test_savings.py::test_no_external_cdn_or_web_fonts_in_app` — **PASSED** (zero `http://`, `https://`, `fonts.googleapis.com`, or `cdn.` references in `app.py`).
- `tests/test_app.py::test_streamlit_app_renders_and_console_buttons_work` — **PASSED** (all 5 tabs and all Simulation & Test Console buttons including Reset execute end-to-end with zero exceptions).

---

## 10. Limitations and Assumptions

- **Simulated Telemetry**: All readings are software-generated approximations of typical academic buildings; real campus integration would require edge MQTT/Modbus meter adapters.
- **Estimated Savings**: Avoidable `kWh`, `litres`, `₹` savings, monthly projections, and `CO₂e` figures (`0.71 kg CO₂/kWh`) are analytical estimates computed relative to historical contextual baselines, **not** verified utility bill savings.
- **No Physical Leak Confirmation**: High off-hours water flow triggers a *possible leak* inspection recommendation; physical maintenance verification is always required.
- **Forecast Estimates**: 24-hour predictions assume scheduled operating hours remain unchanged and represent statistical estimates.

---

## 11. Sustainability Impact & UN SDGs

- **SDG 6 (Clean Water & Sanitation)**: Rapid detection of off-hours abnormal water flow helps curb silent plumbing wastage.
- **SDG 7 (Affordable & Clean Energy)**: Eliminating idle overnight lighting, fans, and HVAC reduces campus peak and base electrical demand.
- **SDG 11 (Sustainable Cities & Communities)**: Demonstrates low-cost, privacy-preserving edge intelligence suitable for campus micro-management.
- **SDG 12 (Responsible Consumption & Production)**: Makes hidden institutional resource waste visible and actionable.
- **SDG 13 (Climate Action)**: Reduces avoidable grid electricity demand and associated Scope 2 greenhouse gas emissions.
