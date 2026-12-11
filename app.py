"""GreenCampus AI — Predictive Resource Consumption and Optimisation Platform.

Offline-first Streamlit application for Nexora 2.0 (Problem Statement EDGE-SW-04).
All telemetry is software-simulated in Python and stored locally in SQLite
(database/campus.db); ML anomaly detection runs locally via Scikit-learn.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from data_generator import (
    ZONES,
    classify_day_type,
    classify_time_category,
)
from forecasting import forecast_next_hours
from pipeline import (
    add_single_day_timings,
    ensure_initialized,
    infer_model_interval_minutes,
    process_reading_through_pipeline,
    reset_and_reinitialize,
    run_batch_anomaly_scan,
    run_simulation_scenario,
)
from savings_calculator import (
    DEFAULT_ELECTRICITY_TARIFF_INR_PER_KWH,
    DEFAULT_WATER_TARIFF_INR_PER_KL,
    TariffConfig,
    calculate_savings_summary,
)

st.set_page_config(
    page_title="GreenCampus AI | Edge Resource Intelligence",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)

THEME_PRESETS: dict[str, dict[str, Any]] = {
    "Navy & Emerald (Default)": {
        "primary": "#22C55E",
        "secondary": "#38BDF8",
        "bg": "#06101C",
        "surface": "#0F1D32",
        "text": "#E6F0F8",
        "muted": "#8CA8C4",
        "border": "#1E3452",
        "is_light": False,
    },
    "Midnight & Cyan": {
        "primary": "#06B6D4",
        "secondary": "#818CF8",
        "bg": "#050A18",
        "surface": "#0E172A",
        "text": "#F1F5F9",
        "muted": "#94A3B8",
        "border": "#1E293B",
        "is_light": False,
    },
    "Forest & Mint": {
        "primary": "#10B981",
        "secondary": "#A3E635",
        "bg": "#051410",
        "surface": "#0B241D",
        "text": "#ECFDF5",
        "muted": "#86EFAC",
        "border": "#144034",
        "is_light": False,
    },
    "Slate & Amber": {
        "primary": "#F59E0B",
        "secondary": "#38BDF8",
        "bg": "#0F141C",
        "surface": "#1A222E",
        "text": "#F8FAFC",
        "muted": "#94A3B8",
        "border": "#2B3648",
        "is_light": False,
    },
    "Clean Light": {
        "primary": "#16A34A",
        "secondary": "#0284C7",
        "bg": "#F1F5F9",
        "surface": "#FFFFFF",
        "text": "#0F172A",
        "muted": "#475569",
        "border": "#CBD5E1",
        "is_light": True,
    },
}


def _hex_to_rgba(hex_color: str, alpha: float) -> str:
    clean = hex_color.lstrip("#")
    if len(clean) != 6:
        return f"rgba(34, 197, 94, {alpha})"
    r, g, b = int(clean[0:2], 16), int(clean[2:4], 16), int(clean[4:6], 16)
    return f"rgba({r}, {g}, {b}, {alpha})"


def _is_light_color(hex_color: str) -> bool:
    clean = hex_color.lstrip("#")
    if len(clean) != 6:
        return False
    r, g, b = int(clean[0:2], 16), int(clean[2:4], 16), int(clean[4:6], 16)
    luminance = (0.299 * r + 0.587 * g + 0.114 * b) / 255.0
    return luminance > 0.55


def _build_dynamic_css(theme: dict[str, Any]) -> str:
    pad_card = "0.68rem 0.85rem" if theme["density"] == "Compact" else "0.9rem 1.08rem"
    radius = theme["radius"]
    primary = theme["primary"]
    secondary = theme["secondary"]
    bg = theme["bg"]
    surface = theme["surface"]
    text = theme["text"]
    muted = theme["muted"]
    border = theme["border"]
    is_light = theme["is_light"]

    hero_bg = (
        f"linear-gradient(135deg, {surface} 0%, {_hex_to_rgba(primary, 0.14)} 100%)"
    )
    sidebar_bg = "#E2E8F0" if is_light else "#081424"
    notice_bg = _hex_to_rgba(secondary, 0.12)
    notice_text = text if is_light else "#BAE6FD"

    return f"""
    <style>
        html, body, [class*="css"] {{
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
        }}
        .stApp {{
            background-color: {bg};
            color: {text};
        }}
        section[data-testid="stSidebar"] {{
            background-color: {sidebar_bg};
        }}
        .stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp p, .stApp label, .stApp span {{
            color: {text};
        }}
        .hero-banner {{
            background: {hero_bg};
            border: 1px solid {_hex_to_rgba(primary, 0.45)};
            border-radius: {radius}px;
            padding: {pad_card};
            margin-bottom: 0.7rem;
        }}
        .hero-title {{
            font-size: 1.65rem;
            font-weight: 700;
            color: {text};
            margin: 0;
        }}
        .hero-subtitle {{
            color: {muted};
            font-size: 0.88rem;
            margin: 0.15rem 0 0.5rem 0;
        }}
        .badge-row {{
            display: flex;
            flex-wrap: wrap;
            gap: 0.4rem;
        }}
        .pill-badge {{
            display: inline-block;
            padding: 0.16rem 0.55rem;
            border-radius: 999px;
            font-size: 0.72rem;
            font-weight: 600;
            background: {_hex_to_rgba(primary, 0.15)};
            color: {primary};
            border: 1px solid {_hex_to_rgba(primary, 0.4)};
        }}
        .pill-sim {{
            background: {_hex_to_rgba(secondary, 0.15)};
            color: {secondary};
            border: 1px solid {_hex_to_rgba(secondary, 0.4)};
        }}
        .kpi-card {{
            background: {surface};
            border: 1px solid {border};
            border-top: 3px solid {primary};
            border-radius: {radius}px;
            padding: {pad_card};
            height: 100%;
        }}
        .kpi-card-sec {{ border-top-color: {secondary}; }}
        .kpi-card-amber {{ border-top-color: #F59E0B; }}
        .kpi-card-red {{ border-top-color: #F87171; }}
        .kpi-label {{
            font-size: 0.72rem;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: {muted};
            margin-bottom: 0.18rem;
        }}
        .kpi-value {{
            font-size: 1.35rem;
            font-weight: 700;
            color: {text};
            line-height: 1.2;
        }}
        .kpi-sub {{
            font-size: 0.74rem;
            color: {primary};
            margin-top: 0.18rem;
        }}
        .zone-card {{
            background: {surface};
            border: 1px solid {border};
            border-radius: {radius}px;
            padding: {pad_card};
            margin-bottom: 0.55rem;
        }}
        .health-pill {{
            padding: 0.14rem 0.5rem;
            border-radius: 999px;
            font-size: 0.7rem;
            font-weight: 700;
        }}
        .health-ok {{
            background: {_hex_to_rgba(primary, 0.15)};
            color: {primary};
            border: 1px solid {_hex_to_rgba(primary, 0.35)};
        }}
        .health-warn {{
            background: rgba(248, 113, 113, 0.15);
            color: #EF4444;
            border: 1px solid rgba(248, 113, 113, 0.4);
        }}
        .status-open {{ color: {primary}; font-weight: 700; }}
        .status-closed {{ color: #F59E0B; font-weight: 700; }}
        .sev-critical {{ color: #EF4444; font-weight: 700; }}
        .sev-high {{ color: #F97316; font-weight: 700; }}
        .sev-medium {{ color: #EAB308; font-weight: 700; }}
        .sev-low {{ color: {secondary}; font-weight: 700; }}
        .rec-card {{
            background: {surface};
            border-left: 4px solid {primary};
            border-top: 1px solid {border};
            border-right: 1px solid {border};
            border-bottom: 1px solid {border};
            border-radius: {max(6, radius - 4)}px;
            padding: {pad_card};
            margin-bottom: 0.5rem;
        }}
        .rec-resolved {{
            border-left-color: #64748B;
            opacity: 0.78;
        }}
        .scenario-box {{
            background: {surface};
            border: 1px solid {border};
            border-radius: {radius}px;
            padding: 0.65rem 0.85rem;
            margin-bottom: 0.4rem;
            min-height: 76px;
        }}
        .sim-notice {{
            background: {notice_bg};
            border: 1px solid {_hex_to_rgba(secondary, 0.35)};
            border-radius: {max(6, radius - 4)}px;
            padding: 0.5rem 0.85rem;
            font-size: 0.8rem;
            color: {notice_text};
            margin-bottom: 0.75rem;
        }}
    </style>
    """


def _render_kpi(
    label: str,
    value: str,
    subtext: str,
    accent_class: str = "",
) -> None:
    st.markdown(
        f"""
        <div class="kpi-card {accent_class}">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-sub">{subtext}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _filter_by_timeframe(df: pd.DataFrame, window: str) -> pd.DataFrame:
    if df.empty or window == "All Historical":
        return df
    days_map = {
        "Last 7 Days": 7,
        "Last 14 Days": 14,
        "Last 30 Days": 30,
    }
    days = days_map.get(window)
    if not days:
        return df
    ts_series = pd.to_datetime(df["timestamp"])
    cutoff = ts_series.max() - timedelta(days=days)
    return df[ts_series >= cutoff].copy()


def _style_plotly(
    fig: go.Figure,
    theme: dict[str, Any],
    title: str | None = None,
) -> go.Figure:
    is_light = theme["is_light"]
    fig.update_layout(
        template="plotly_white" if is_light else "plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(255,255,255,0.65)" if is_light else _hex_to_rgba(theme["surface"], 0.7),
        font=dict(
            family="-apple-system, BlinkMacSystemFont, Segoe UI, Roboto, sans-serif",
            color=theme["text"],
        ),
        margin=dict(l=28, r=18, t=44, b=28),
    )
    if title:
        fig.update_layout(title=dict(text=title, font=dict(size=14, color=theme["text"])))
    grid_col = "rgba(100, 116, 139, 0.18)" if is_light else "rgba(148, 163, 184, 0.12)"
    fig.update_xaxes(gridcolor=grid_col)
    fig.update_yaxes(gridcolor=grid_col)
    return fig


def _render_recommendation_actions(
    db: Any,
    rec: pd.Series,
    key_prefix: str,
) -> None:
    """Render persistent workflow status buttons for a conservation recommendation."""
    rec_id = str(rec["recommendation_id"])
    status = str(rec.get("status", "Open"))
    c1, c2, c3, _ = st.columns([1.2, 1.2, 1.0, 3.6])
    with c1:
        if status != "In Progress" and st.button(
            "In Progress", key=f"{key_prefix}_prog_{rec_id}", width="stretch"
        ):
            db.update_recommendation_status(rec_id, "In Progress")
            st.toast(f"{rec['zone_name']}: In Progress")
            st.rerun()
    with c2:
        if status != "Resolved" and st.button(
            "Mark Resolved", key=f"{key_prefix}_res_{rec_id}", width="stretch"
        ):
            db.update_recommendation_status(rec_id, "Resolved")
            st.toast(f"{rec['zone_name']}: Resolved")
            st.rerun()
    with c3:
        if status != "Open" and st.button(
            "Reopen", key=f"{key_prefix}_reopen_{rec_id}", width="stretch"
        ):
            db.update_recommendation_status(rec_id, "Open")
            st.toast(f"{rec['zone_name']}: Reopened")
            st.rerun()


def _init_theme_state() -> dict[str, Any]:
    """Manage theme preset + custom color pickers in session state."""
    if "theme_preset" not in st.session_state:
        st.session_state["theme_preset"] = "Navy & Emerald (Default)"
        p = THEME_PRESETS["Navy & Emerald (Default)"]
        st.session_state["cp_primary"] = p["primary"]
        st.session_state["cp_secondary"] = p["secondary"]
        st.session_state["cp_bg"] = p["bg"]
        st.session_state["cp_surface"] = p["surface"]

    def _on_preset_change() -> None:
        chosen = st.session_state["theme_preset"]
        p = THEME_PRESETS[chosen]
        st.session_state["cp_primary"] = p["primary"]
        st.session_state["cp_secondary"] = p["secondary"]
        st.session_state["cp_bg"] = p["bg"]
        st.session_state["cp_surface"] = p["surface"]

    with st.sidebar:
        with st.expander("🎨 Appearance & Theme", expanded=False):
            preset_name = st.selectbox(
                "Theme Preset",
                options=list(THEME_PRESETS.keys()),
                key="theme_preset",
                on_change=_on_preset_change,
            )
            c_col1, c_col2 = st.columns(2)
            with c_col1:
                primary = st.color_picker("Accent", key="cp_primary")
                bg = st.color_picker("Background", key="cp_bg")
            with c_col2:
                secondary = st.color_picker("Secondary", key="cp_secondary")
                surface = st.color_picker("Cards", key="cp_surface")

            density = st.radio(
                "Spacing",
                options=["Compact", "Comfortable"],
                index=0,
                horizontal=True,
            )
            radius_label = st.selectbox(
                "Card Corners",
                options=["Rounded (12px)", "Sharp (6px)", "Soft (18px)"],
                index=0,
            )
            radius_map = {"Rounded (12px)": 12, "Sharp (6px)": 6, "Soft (18px)": 18}
            show_sim_banner = st.checkbox("Show Simulation Banner", value=True)
            show_tech_ids = st.checkbox("Show Technical IDs & JSON", value=False)

    preset_meta = THEME_PRESETS[preset_name]
    is_light = _is_light_color(bg)
    return {
        "primary": primary,
        "secondary": secondary,
        "bg": bg,
        "surface": surface,
        "text": "#0F172A" if is_light else preset_meta["text"],
        "muted": "#475569" if is_light else preset_meta["muted"],
        "border": "#CBD5E1" if is_light else preset_meta["border"],
        "is_light": is_light,
        "density": density,
        "radius": radius_map[radius_label],
        "show_sim_banner": show_sim_banner,
        "show_tech_ids": show_tech_ids,
    }


def main() -> None:
    db, detector, val_metrics = ensure_initialized()

    if "flash_message" in st.session_state:
        st.toast(st.session_state.pop("flash_message"))

    theme = _init_theme_state()
    st.markdown(_build_dynamic_css(theme), unsafe_allow_html=True)

    zone_colors = {
        "Classroom Block": theme["primary"],
        "Computer Laboratory": theme["secondary"],
        "Seminar Hall": "#A855F7",
    }

    # Sidebar Data & Tariff Controls
    with st.sidebar:
        st.markdown("### ⚙️ Filters & Tariffs")
        selected_zone = st.selectbox(
            "Zone",
            options=["All Zones", *ZONES],
            index=0,
        )
        time_window = st.selectbox(
            "Time Window",
            options=["All Historical", "Last 30 Days", "Last 14 Days", "Last 7 Days"],
            index=0,
        )
        elec_tariff = st.number_input(
            "Electricity (₹ / kWh)",
            min_value=1.0,
            max_value=50.0,
            value=float(DEFAULT_ELECTRICITY_TARIFF_INR_PER_KWH),
            step=0.25,
        )
        water_tariff_kl = st.number_input(
            "Water (₹ / kL = 1,000 L)",
            min_value=5.0,
            max_value=500.0,
            value=float(DEFAULT_WATER_TARIFF_INR_PER_KL),
            step=5.0,
        )
        tariffs = TariffConfig(
            electricity_inr_per_kwh=elec_tariff,
            water_inr_per_kiloliter=water_tariff_kl,
        )

        st.markdown("---")
        counts = db.get_table_counts()
        st.caption(
            f"**Offline SQLite:** {counts['consumption_readings']:,} readings | "
            f"**Validation FP:** {val_metrics['false_positive_rate']:.2f}%"
        )

    # Load live data from SQLite
    zones_df = db.get_zones()
    all_readings_df = db.get_readings(zone_name=selected_zone)
    filtered_readings_df = _filter_by_timeframe(all_readings_df, time_window)
    latest_zone_df = db.get_latest_readings_per_zone()
    anomalies_df = db.get_anomalies(only_flagged=True, zone_name=selected_zone)
    recommendations_df = db.get_recommendations(zone_name=selected_zone)
    open_recs_df = (
        recommendations_df[recommendations_df["status"] != "Resolved"]
        if not recommendations_df.empty
        else recommendations_df
    )

    savings_summary = calculate_savings_summary(
        readings_df=filtered_readings_df,
        anomalies_df=anomalies_df,
        tariffs=tariffs,
    )

    # Header
    st.markdown(
        """
        <div class="hero-banner">
            <div class="hero-title">🌿 GreenCampus AI</div>
            <div class="hero-subtitle">
                Offline Campus Energy &amp; Water Intelligence • Nexora 2.0 (EDGE-SW-04)
            </div>
            <div class="badge-row">
                <span class="pill-badge">Offline Localhost</span>
                <span class="pill-badge">SQLite DB</span>
                <span class="pill-badge">Contextual LOF ML</span>
                <span class="pill-badge pill-sim">Simulated IoT Data</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if theme["show_sim_banner"]:
        st.markdown(
            """
            <div class="sim-notice">
                <strong>Simulated Telemetry:</strong> Readings are software-generated in Python (no physical sensors)
                and saved in <code>database/campus.db</code>. Savings &amp; forecasts are estimates.
            </div>
            """,
            unsafe_allow_html=True,
        )

    # SECTION A: CAMPUS OVERVIEW
    open_zones = (
        int((latest_zone_df["operating_status"] == "Open").sum())
        if not latest_zone_df.empty
        else 0
    )
    campus_status = f"Active ({open_zones}/3 Open)" if open_zones > 0 else "Closed"
    high_crit_count = (
        int(anomalies_df["severity"].isin(["Critical", "High"]).sum())
        if not anomalies_df.empty
        else 0
    )

    k1, k2, k3, k4, k5, k6 = st.columns(6)
    with k1:
        _render_kpi(
            "Electricity (Sim)",
            f"{savings_summary['measured_electricity_kwh']:,.0f} kWh",
            f"Est. ₹{savings_summary['measured_electricity_cost_inr']:,.0f}",
        )
    with k2:
        _render_kpi(
            "Water (Sim)",
            f"{savings_summary['measured_water_liters'] / 1000.0:,.1f} kL",
            f"{savings_summary['measured_water_liters']:,.0f} L total",
            accent_class="kpi-card-sec",
        )
    with k3:
        _render_kpi(
            "Zones",
            f"{len(zones_df)}",
            "Class • Lab • Seminar",
        )
    with k4:
        _render_kpi(
            "Anomalies",
            f"{len(anomalies_df)}",
            f"{high_crit_count} High/Crit • {len(open_recs_df)} Open",
            accent_class="kpi-card-red" if len(anomalies_df) > 0 else "",
        )
    with k5:
        _render_kpi(
            "Est. Savings",
            f"₹{savings_summary['estimated_total_savings_inr']:,.0f}",
            f"{savings_summary['estimated_avoidable_kwh']:,.0f} kWh | {savings_summary['estimated_avoidable_liters']:,.0f} L",
            accent_class="kpi-card-amber",
        )
    with k6:
        _render_kpi(
            "Campus Status",
            campus_status,
            "Latest zone state",
            accent_class="kpi-card-sec",
        )

    st.markdown("<div style='height: 0.5rem;'></div>", unsafe_allow_html=True)

    tab_home, tab_trends, tab_alerts, tab_savings, tab_console, tab_db = st.tabs(
        [
            "🏠 Home",
            "📊 Trends",
            "🚨 Alerts & Actions",
            "💰 Savings & Forecast",
            "🧪 Simulate",
            "🗄️ Database",
        ]
    )

    # TAB 1: HOME (Zone Monitoring + Open Actions)
    with tab_home:
        st.subheader("Zone Status")
        zone_cols = st.columns(3)
        all_anoms = db.get_anomalies(only_flagged=True)
        all_open_recs = db.get_recommendations()
        if not all_open_recs.empty:
            all_open_recs = all_open_recs[all_open_recs["status"] != "Resolved"]

        for idx, z_name in enumerate(ZONES):
            z_meta = zones_df[zones_df["zone_name"] == z_name].iloc[0]
            z_latest_rows = latest_zone_df[latest_zone_df["zone_name"] == z_name]
            z_anom_count = (
                int((all_anoms["zone_name"] == z_name).sum())
                if not all_anoms.empty
                else 0
            )
            z_open_rec_count = (
                int((all_open_recs["zone_name"] == z_name).sum())
                if not all_open_recs.empty
                else 0
            )
            with zone_cols[idx]:
                if not z_latest_rows.empty:
                    latest = z_latest_rows.iloc[0]
                    status = str(latest["operating_status"])
                    status_cls = "status-open" if status == "Open" else "status-closed"
                    occ = int(latest["occupancy_count"])
                    max_occ = int(z_meta["max_occupancy"])
                    health_cls = "health-warn" if z_open_rec_count > 0 else "health-ok"
                    health_txt = f"{z_open_rec_count} Alert" if z_open_rec_count > 0 else "Healthy"
                    st.markdown(
                        f"""
                        <div class="zone-card">
                            <div style="display:flex; justify-content:space-between; align-items:center;">
                                <strong style="font-size:1.05rem;">{z_name}</strong>
                                <span class="health-pill {health_cls}">{health_txt}</span>
                            </div>
                            <div style="font-size:0.78rem; color:{theme['muted']}; margin:0.15rem 0 0.5rem 0;">
                                <span class="{status_cls}">● {status}</span> • {occ}/{max_occ} people • {latest['timestamp']}
                            </div>
                            <div style="font-size:0.88rem; line-height:1.55;">
                                ⚡ <strong>{float(latest['electricity_kwh']):.1f} kWh</strong>
                                <span style="color:{theme['muted']};">(avg {float(z_meta['normal_kwh_open']):.0f} open)</span><br/>
                                💧 <strong>{float(latest['water_liters']):.0f} L</strong>
                                <span style="color:{theme['muted']};">(avg {float(z_meta['normal_water_open']):.0f} open)</span><br/>
                                🚨 <strong>{z_anom_count}</strong> anomalies logged
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                    st.progress(min(1.0, occ / max(max_occ, 1)))
                else:
                    st.info(f"No data for {z_name}.")

        st.subheader("Open Actions")
        if open_recs_df.empty:
            st.success("No pending actions. Use the Simulate tab to test new scenarios.")
        else:
            for _, rec in open_recs_df.head(4).iterrows():
                st.markdown(
                    f"""
                    <div class="rec-card">
                        <div style="display:flex; justify-content:space-between; align-items:center;">
                            <strong style="color:{theme['primary']};">{rec['title']}</strong>
                            <span style="font-size:0.76rem; color:{theme['muted']}; font-weight:600;">
                                {rec['priority']} • {rec['zone_name']} • {rec['status']}
                            </span>
                        </div>
                        <div style="font-size:0.86rem; margin-top:0.25rem;">
                            {rec['action_text']}
                        </div>
                        <div style="font-size:0.76rem; color:{theme['muted']}; margin-top:0.25rem;">
                            Est. avoidable: <strong>{float(rec['estimated_avoidable_kwh']):.1f} kWh</strong> |
                            <strong>{float(rec['estimated_avoidable_liters']):.0f} L</strong>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                _render_recommendation_actions(db, rec, key_prefix="home")

        with st.expander("Zone Operating Baselines"):
            st.dataframe(
                zones_df[
                    [
                        "zone_name",
                        "operating_hours",
                        "normal_kwh_open",
                        "normal_kwh_closed",
                        "normal_water_open",
                        "normal_water_closed",
                        "max_occupancy",
                    ]
                ],
                width="stretch",
                hide_index=True,
            )

    # TAB 2: TRENDS
    with tab_trends:
        if filtered_readings_df.empty:
            st.warning("No readings match current filters.")
        else:
            granularity = st.radio(
                "View",
                options=["Daily Totals", "Hourly (Last 48h)"],
                horizontal=True,
            )
            df_plot = filtered_readings_df.copy()
            df_plot["ts_dt"] = pd.to_datetime(df_plot["timestamp"])
            df_plot["date"] = df_plot["ts_dt"].dt.date.astype(str)
            df_plot["weekday_name"] = df_plot["ts_dt"].dt.day_name()

            c1, c2 = st.columns(2)
            if granularity == "Daily Totals":
                with c1:
                    daily_elec = df_plot.groupby(["date", "zone_name"], as_index=False)[
                        "electricity_kwh"
                    ].sum()
                    fig_elec = px.line(
                        daily_elec,
                        x="date",
                        y="electricity_kwh",
                        color="zone_name",
                        color_discrete_map=zone_colors,
                        markers=True,
                        labels={"date": "Date", "electricity_kwh": "kWh", "zone_name": "Zone"},
                    )
                    st.plotly_chart(
                        _style_plotly(fig_elec, theme, "Daily Electricity (kWh)"),
                        width="stretch",
                    )
                with c2:
                    daily_water = df_plot.groupby(["date", "zone_name"], as_index=False)[
                        "water_liters"
                    ].sum()
                    fig_water = px.line(
                        daily_water,
                        x="date",
                        y="water_liters",
                        color="zone_name",
                        color_discrete_map=zone_colors,
                        markers=True,
                        labels={"date": "Date", "water_liters": "Litres", "zone_name": "Zone"},
                    )
                    st.plotly_chart(
                        _style_plotly(fig_water, theme, "Daily Water (Litres)"),
                        width="stretch",
                    )
            else:
                cutoff_48h = df_plot["ts_dt"].max() - timedelta(hours=48)
                df_48 = df_plot[df_plot["ts_dt"] >= cutoff_48h]
                with c1:
                    fig_elec_h = px.line(
                        df_48,
                        x="timestamp",
                        y="electricity_kwh",
                        color="zone_name",
                        color_discrete_map=zone_colors,
                        markers=True,
                        labels={"timestamp": "Hour", "electricity_kwh": "kWh", "zone_name": "Zone"},
                    )
                    st.plotly_chart(
                        _style_plotly(fig_elec_h, theme, "Hourly Electricity (48h)"),
                        width="stretch",
                    )
                with c2:
                    fig_water_h = px.line(
                        df_48,
                        x="timestamp",
                        y="water_liters",
                        color="zone_name",
                        color_discrete_map=zone_colors,
                        markers=True,
                        labels={"timestamp": "Hour", "water_liters": "Litres", "zone_name": "Zone"},
                    )
                    st.plotly_chart(
                        _style_plotly(fig_water_h, theme, "Hourly Water (48h)"),
                        width="stretch",
                    )

            c3, c4 = st.columns(2)
            with c3:
                zone_totals = df_plot.groupby("zone_name", as_index=False).agg(
                    total_kwh=("electricity_kwh", "sum"),
                    total_liters=("water_liters", "sum"),
                )
                fig_zone = go.Figure()
                fig_zone.add_trace(
                    go.Bar(
                        name="Electricity (kWh)",
                        x=zone_totals["zone_name"],
                        y=zone_totals["total_kwh"],
                        marker_color=theme["primary"],
                    )
                )
                fig_zone.add_trace(
                    go.Bar(
                        name="Water (kL)",
                        x=zone_totals["zone_name"],
                        y=zone_totals["total_liters"] / 1000.0,
                        marker_color=theme["secondary"],
                    )
                )
                fig_zone.update_layout(barmode="group")
                st.plotly_chart(
                    _style_plotly(fig_zone, theme, "Zone Totals (kWh vs kL)"),
                    width="stretch",
                )
            with c4:
                day_order = [
                    "Monday",
                    "Tuesday",
                    "Wednesday",
                    "Thursday",
                    "Friday",
                    "Saturday",
                    "Sunday",
                ]
                weekly = df_plot.groupby(["weekday_name", "zone_name"], as_index=False)[
                    "electricity_kwh"
                ].mean()
                fig_weekly = px.bar(
                    weekly,
                    x="weekday_name",
                    y="electricity_kwh",
                    color="zone_name",
                    barmode="group",
                    color_discrete_map=zone_colors,
                    category_orders={"weekday_name": day_order},
                    labels={"weekday_name": "Day", "electricity_kwh": "Avg kWh", "zone_name": "Zone"},
                )
                st.plotly_chart(
                    _style_plotly(fig_weekly, theme, "Weekly Pattern (Avg Hourly kWh)"),
                    width="stretch",
                )

            df_plot["occupancy_state"] = df_plot["occupancy_count"].apply(
                lambda x: "Occupied" if int(x) > 0 else "Unoccupied"
            )
            occ_comp = df_plot.groupby(["zone_name", "occupancy_state"], as_index=False).agg(
                mean_kwh=("electricity_kwh", "mean"),
                mean_liters=("water_liters", "mean"),
            )
            c5, c6 = st.columns(2)
            with c5:
                fig_occ_e = px.bar(
                    occ_comp,
                    x="zone_name",
                    y="mean_kwh",
                    color="occupancy_state",
                    barmode="group",
                    color_discrete_map={"Occupied": theme["primary"], "Unoccupied": "#F59E0B"},
                    labels={"zone_name": "Zone", "mean_kwh": "Avg kWh", "occupancy_state": "State"},
                )
                st.plotly_chart(
                    _style_plotly(fig_occ_e, theme, "Occupied vs Unoccupied: Electricity"),
                    width="stretch",
                )
            with c6:
                fig_occ_w = px.bar(
                    occ_comp,
                    x="zone_name",
                    y="mean_liters",
                    color="occupancy_state",
                    barmode="group",
                    color_discrete_map={"Occupied": theme["secondary"], "Unoccupied": "#F59E0B"},
                    labels={"zone_name": "Zone", "mean_liters": "Avg Litres", "occupancy_state": "State"},
                )
                st.plotly_chart(
                    _style_plotly(fig_occ_w, theme, "Occupied vs Unoccupied: Water"),
                    width="stretch",
                )

    # TAB 3: ALERTS & ACTIONS
    with tab_alerts:
        with st.expander("How ML Detection Works"):
            st.markdown(
                f"Per-zone **Local Outlier Factor (`{detector.model_version}`)** trained strictly on "
                f"normal training rows (`{detector.train_row_count:,}` rows). Compares energy, water, "
                "occupancy, operating status, and time of day against nearest normal patterns "
                f"(validation false-positive rate: **{val_metrics['false_positive_rate']:.2f}%**)."
            )

        f1, f2, f3 = st.columns(3)
        with f1:
            sev_filter = st.multiselect(
                "Severity",
                options=["Critical", "High", "Medium", "Low"],
                default=["Critical", "High", "Medium", "Low"],
            )
        with f2:
            res_filter = st.multiselect(
                "Resource",
                options=["Electricity", "Water", "Electricity & Water"],
                default=["Electricity", "Water", "Electricity & Water"],
            )
        with f3:
            rec_status_filter = st.selectbox(
                "Action Status",
                options=["All", "Open", "In Progress", "Resolved"],
                index=0,
            )

        filtered_anoms = anomalies_df
        if not filtered_anoms.empty:
            filtered_anoms = filtered_anoms[
                filtered_anoms["severity"].isin(sev_filter)
                & filtered_anoms["resource_type"].isin(res_filter)
            ]

        st.subheader("Detected Anomalies")
        if filtered_anoms.empty:
            st.success("No anomalies match current filters.")
        else:
            for _, anom in filtered_anoms.head(10).iterrows():
                sev = str(anom["severity"])
                sev_cls = (
                    f"sev-{sev.lower()}"
                    if sev.lower() in ("critical", "high", "medium", "low")
                    else "sev-medium"
                )
                obs_e = float(anom["observed_electricity_kwh"])
                exp_e = float(anom["expected_electricity_kwh"])
                obs_w = float(anom["observed_water_liters"])
                exp_w = float(anom["expected_water_liters"])
                id_meta = f" | ID: `{anom['reading_id']}`" if theme["show_tech_ids"] else ""

                st.markdown(
                    f"""
                    <div class="zone-card">
                        <div style="display:flex; justify-content:space-between; align-items:center;">
                            <strong>{anom['zone_name']} • {anom['resource_type']}</strong>
                            <span class="{sev_cls}">{sev} (LOF {float(anom['anomaly_score']):+.2f})</span>
                        </div>
                        <div style="font-size:0.78rem; color:{theme['muted']}; margin-bottom:0.3rem;">
                            {anom['timestamp']}{id_meta}
                        </div>
                        <div style="font-size:0.86rem;">
                            {anom['explanation']}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Observed kWh", f"{obs_e:.1f}", delta=f"{obs_e - exp_e:+.1f}", delta_color="inverse")
                m2.metric("Expected kWh", f"{exp_e:.1f}")
                m3.metric("Observed Water", f"{obs_w:.0f} L", delta=f"{obs_w - exp_w:+.0f} L", delta_color="inverse")
                m4.metric("Expected Water", f"{exp_w:.0f} L")

        st.markdown("---")
        st.subheader("Conservation Actions")
        shown_recs = db.get_recommendations(
            zone_name=selected_zone,
            status=rec_status_filter,
        )
        if shown_recs.empty:
            st.info("No recommendations match this status.")
        else:
            for _, rec in shown_recs.head(12).iterrows():
                resolved_cls = "rec-resolved" if rec["status"] == "Resolved" else ""
                st.markdown(
                    f"""
                    <div class="rec-card {resolved_cls}">
                        <div style="display:flex; justify-content:space-between; align-items:center;">
                            <strong style="color:{theme['primary']};">{rec['title']}</strong>
                            <span style="font-size:0.76rem; color:{theme['muted']}; font-weight:600;">
                                {rec['priority']} | {rec['zone_name']} | {rec['status']}
                            </span>
                        </div>
                        <div style="font-size:0.86rem; margin-top:0.25rem;">
                            {rec['action_text']}
                        </div>
                        <div style="font-size:0.76rem; color:{theme['muted']}; margin-top:0.25rem;">
                            Est. avoidable: <strong>{float(rec['estimated_avoidable_kwh']):.1f} kWh</strong> &amp;
                            <strong>{float(rec['estimated_avoidable_liters']):.0f} L</strong>
                            ({rec.get('reading_timestamp', rec['created_at'])})
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                _render_recommendation_actions(db, rec, key_prefix="alerts")

    # TAB 4: SAVINGS & FORECAST
    with tab_savings:
        st.subheader("Savings Analysis (Estimates vs Simulated Totals)")
        s1, s2, s3, s4 = st.columns(4)
        with s1:
            _render_kpi(
                "Measured (Sim)",
                f"{savings_summary['measured_electricity_kwh']:,.0f} kWh",
                f"{savings_summary['measured_water_liters']:,.0f} L water",
            )
        with s2:
            _render_kpi(
                "Est. Avoidable",
                f"{savings_summary['estimated_avoidable_kwh']:,.1f} kWh",
                f"{savings_summary['estimated_avoidable_liters']:,.0f} L water",
                accent_class="kpi-card-amber",
            )
        with s3:
            _render_kpi(
                "Est. Event Savings",
                f"₹{savings_summary['estimated_total_savings_inr']:,.0f}",
                f"Elec ₹{savings_summary['estimated_electricity_savings_inr']:,.0f} + Water ₹{savings_summary['estimated_water_savings_inr']:,.0f}",
            )
        with s4:
            _render_kpi(
                "Est. 30d Projection",
                f"₹{savings_summary['estimated_monthly_projection_inr']:,.0f}",
                f"~{savings_summary['estimated_co2_avoided_kg']:,.1f} kg CO₂e",
                accent_class="kpi-card-sec",
            )

        st.caption(
            "Note: Avoidable usage, ₹ savings, and CO₂e are analytical estimates—not verified meter savings."
        )

        breakdown = savings_summary["zone_breakdown"]
        if breakdown:
            bdf = pd.DataFrame(breakdown)
            col_b1, col_b2 = st.columns([1.15, 1.0])
            with col_b1:
                fig_sav = px.bar(
                    bdf,
                    x="zone_name",
                    y=["estimated_electricity_savings_inr", "estimated_water_savings_inr"],
                    barmode="stack",
                    labels={"zone_name": "Zone", "value": "Est. Savings (₹)", "variable": "Resource"},
                    color_discrete_map={
                        "estimated_electricity_savings_inr": theme["primary"],
                        "estimated_water_savings_inr": theme["secondary"],
                    },
                )
                st.plotly_chart(
                    _style_plotly(fig_sav, theme, "Est. Savings by Zone (₹)"),
                    width="stretch",
                )
            with col_b2:
                st.dataframe(bdf, width="stretch", hide_index=True)

        st.markdown("---")
        st.subheader("Next 24-Hour Forecast (Estimates)")
        forecast_zone = st.selectbox(
            "Zone",
            options=list(ZONES),
            index=0,
            key="forecast_zone_select",
        )
        full_readings = db.get_readings()
        fut_df = forecast_next_hours(full_readings, zone_name=forecast_zone, horizon_hours=24)
        if not fut_df.empty:
            fc1, fc2 = st.columns(2)
            with fc1:
                fig_fe = px.area(
                    fut_df,
                    x="timestamp",
                    y="estimated_electricity_kwh",
                    markers=True,
                    color_discrete_sequence=[theme["primary"]],
                    labels={"timestamp": "Hour (Est.)", "estimated_electricity_kwh": "Est. kWh"},
                )
                st.plotly_chart(
                    _style_plotly(fig_fe, theme, f"{forecast_zone}: 24h Electricity (ESTIMATE)"),
                    width="stretch",
                )
            with fc2:
                fig_fw = px.area(
                    fut_df,
                    x="timestamp",
                    y="estimated_water_liters",
                    markers=True,
                    color_discrete_sequence=[theme["secondary"]],
                    labels={"timestamp": "Hour (Est.)", "estimated_water_liters": "Est. Litres"},
                )
                st.plotly_chart(
                    _style_plotly(fig_fw, theme, f"{forecast_zone}: 24h Water (ESTIMATE)"),
                    width="stretch",
                )
            st.download_button(
                "Download 24h Forecast CSV",
                data=fut_df.to_csv(index=False).encode("utf-8"),
                file_name=f"greencampus_forecast_{forecast_zone.lower().replace(' ', '_')}.csv",
                mime="text/csv",
            )

    # TAB 5: SIMULATION & TESTING CONSOLE
    with tab_console:
        st.subheader("Simulation & Testing Console")
        st.caption("Triggers generate a simulated reading → save to SQLite → run LOF ML → save action.")

        target_zone = st.selectbox(
            "Target Zone",
            options=list(ZONES),
            index=0,
            key="console_zone_select",
        )

        triggered_result: dict[str, Any] | None = st.session_state.get("last_sim_result")

        sc1, sc2, sc3 = st.columns(3)
        with sc1:
            st.markdown(
                f"""<div class="scenario-box"><strong>🟢 Normal Check</strong><br/>
                <span style="font-size:0.8rem; color:{theme['muted']};">Expected daytime occupied load.</span></div>""",
                unsafe_allow_html=True,
            )
            if st.button("🟢 Generate Normal Reading", width="stretch"):
                triggered_result = run_simulation_scenario(
                    db, detector, "normal", zone_name=target_zone
                )
                st.session_state["last_sim_result"] = triggered_result
                st.session_state["flash_message"] = f"Normal reading tested ({target_zone})."
                st.rerun()

        with sc2:
            st.markdown(
                f"""<div class="scenario-box"><strong>⚡ Scenario A: Night Power</strong><br/>
                <span style="font-size:0.8rem; color:{theme['muted']};">Closed, 0 occ, 11 PM, high kWh.</span></div>""",
                unsafe_allow_html=True,
            )
            if st.button("⚡ Simulate Electricity Wastage (Scenario A)", width="stretch"):
                triggered_result = run_simulation_scenario(
                    db, detector, "scenario_a", zone_name=target_zone
                )
                st.session_state["last_sim_result"] = triggered_result
                st.session_state["flash_message"] = f"Scenario A triggered ({target_zone})."
                st.rerun()

        with sc3:
            st.markdown(
                f"""<div class="scenario-box"><strong>💧 Scenario B: Night Water</strong><br/>
                <span style="font-size:0.8rem; color:{theme['muted']};">Closed, 0 occ, 2 AM, high flow.</span></div>""",
                unsafe_allow_html=True,
            )
            if st.button("💧 Simulate Unusual Water (Scenario B)", width="stretch"):
                triggered_result = run_simulation_scenario(
                    db, detector, "scenario_b", zone_name=target_zone
                )
                st.session_state["last_sim_result"] = triggered_result
                st.session_state["flash_message"] = f"Scenario B triggered ({target_zone})."
                st.rerun()

        sc4, sc5, sc6 = st.columns(3)
        with sc4:
            st.markdown(
                f"""<div class="scenario-box"><strong>📈 Resource Spike</strong><br/>
                <span style="font-size:0.8rem; color:{theme['muted']};">After-hours electricity + water surge.</span></div>""",
                unsafe_allow_html=True,
            )
            if st.button("📈 Generate Consumption Spike", width="stretch"):
                triggered_result = run_simulation_scenario(
                    db, detector, "spike", zone_name=target_zone
                )
                st.session_state["last_sim_result"] = triggered_result
                st.session_state["flash_message"] = f"Spike simulated ({target_zone})."
                st.rerun()

        with sc5:
            st.markdown(
                f"""<div class="scenario-box"><strong>🔍 Full ML Scan</strong><br/>
                <span style="font-size:0.8rem; color:{theme['muted']};">Score all stored SQLite readings.</span></div>""",
                unsafe_allow_html=True,
            )
            if st.button("🔍 Run Anomaly Detection", width="stretch"):
                scan_stats = run_batch_anomaly_scan(db, detector, only_unscanned=False)
                st.session_state["last_batch_scan"] = scan_stats
                st.session_state["flash_message"] = (
                    f"Scanned {scan_stats['scanned']} rows; {scan_stats['anomalies_found']} anomalies."
                )
                st.rerun()

        with sc6:
            st.markdown(
                f"""<div class="scenario-box"><strong>🔄 Reset Demo</strong><br/>
                <span style="font-size:0.8rem; color:{theme['muted']};">Restore clean 35d baseline + A &amp; B.</span></div>""",
                unsafe_allow_html=True,
            )
            if st.button("🔄 Reset Demonstration Data", width="stretch"):
                reset_and_reinitialize()
                st.session_state.pop("last_sim_result", None)
                st.session_state.pop("last_batch_scan", None)
                st.session_state["flash_message"] = "Reset complete."
                st.rerun()

        if "last_batch_scan" in st.session_state:
            stats = st.session_state["last_batch_scan"]
            st.success(
                f"Scanned {stats['scanned']} rows • {stats['anomalies_found']} anomalies • "
                f"{stats['recommendations_created']} new actions."
            )

        with st.expander("Expand History: More Days or More Timings per Day"):
            dt_col1, dt_col2 = st.columns(2)
            with dt_col1:
                gen_days = st.slider(
                    "Total Historical Days",
                    min_value=30,
                    max_value=180,
                    value=35,
                    step=5,
                )
            with dt_col2:
                interval_choice = st.selectbox(
                    "Timings per Day",
                    options=[
                        "Hourly (24 readings/day)",
                        "Every 30 min (48 readings/day)",
                        "Every 15 min (96 readings/day)",
                    ],
                    index=0,
                )
            interval_map = {
                "Hourly (24 readings/day)": 60,
                "Every 30 min (48 readings/day)": 30,
                "Every 15 min (96 readings/day)": 15,
            }
            chosen_interval = interval_map[interval_choice]
            st.caption(
                f"Will generate **{gen_days * (1440 // chosen_interval) * 3:,}** readings "
                f"across 3 zones and retrain the ML model."
            )
            b_gen1, b_gen2 = st.columns(2)
            with b_gen1:
                if st.button("Apply Days & Timings (Regenerate & Retrain)", width="stretch"):
                    reset_and_reinitialize(days=int(gen_days), interval_minutes=chosen_interval)
                    st.session_state.pop("last_sim_result", None)
                    st.session_state["flash_message"] = (
                        f"Generated {gen_days} days at {chosen_interval}-min intervals."
                    )
                    st.rerun()
            with b_gen2:
                active_interval = infer_model_interval_minutes(detector)
                extra_date = st.date_input(
                    f"Or Add 1 Extra Day ({1440 // active_interval} timings/zone)",
                    value=(datetime.now() + timedelta(days=1)).date(),
                )
                if st.button("Add 1 Day of Timings", width="stretch"):
                    res_day = add_single_day_timings(
                        db=db,
                        detector=detector,
                        target_date=datetime.combine(extra_date, datetime.min.time()),
                        interval_minutes=active_interval,
                        zone_name=None if target_zone == "All Zones" else target_zone,
                    )
                    st.session_state["flash_message"] = (
                        f"Added {res_day['inserted']} readings ({res_day['anomalies_found']} anomalies) "
                        f"for {extra_date}."
                    )
                    st.rerun()

        with st.expander("Custom Test Reading"):
            with st.form("custom_sim_form"):
                fc_a, fc_b, fc_c = st.columns(3)
                with fc_a:
                    c_zone = st.selectbox("Zone", options=list(ZONES), key="cust_zone")
                    c_status = st.selectbox("Status", options=["Closed", "Open"])
                with fc_b:
                    c_hour = st.slider("Hour", min_value=0, max_value=23, value=23)
                    c_occ = st.number_input("Occupancy", min_value=0, max_value=250, value=0)
                with fc_c:
                    c_kwh = st.number_input("kWh", min_value=0.0, max_value=250.0, value=26.0, step=0.5)
                    c_water = st.number_input("Litres", min_value=0.0, max_value=2000.0, value=4.0, step=5.0)
                if st.form_submit_button("Run Custom Reading"):
                    dt = datetime.now().replace(hour=int(c_hour), minute=15, second=0, microsecond=0)
                    custom_reading = {
                        "reading_id": f"SIM-CUST-{dt.strftime('%Y%m%d%H%M%S')}",
                        "timestamp": dt.strftime("%Y-%m-%d %H:%M:%S"),
                        "zone_name": c_zone,
                        "electricity_kwh": round(float(c_kwh), 2),
                        "water_liters": round(float(c_water), 2),
                        "occupancy_count": int(c_occ),
                        "operating_status": c_status,
                        "day_type": classify_day_type(dt),
                        "time_category": classify_time_category(int(c_hour)),
                        "is_simulated": 1,
                        "data_split": "live_test",
                        "scenario_tag": "custom_console_test",
                    }
                    triggered_result = process_reading_through_pipeline(
                        db=db,
                        detector=detector,
                        reading=custom_reading,
                        event_type="custom_test",
                        description=f"Custom test: {c_zone} at {c_hour}:15.",
                    )
                    st.session_state["last_sim_result"] = triggered_result
                    st.session_state["flash_message"] = f"Custom reading tested ({c_zone})."
                    st.rerun()

        if triggered_result:
            st.markdown("### Latest Pipeline Result")
            reading = triggered_result["reading"]
            pred = triggered_result["prediction"]
            rec = triggered_result.get("recommendation")

            p1, p2, p3 = st.columns(3)
            with p1:
                st.info(
                    f"**1. Input**\n\n"
                    f"{reading['zone_name']} • {reading['operating_status']} ({reading['occupancy_count']} occ)\n\n"
                    f"{reading['electricity_kwh']} kWh | {reading['water_liters']} L @ {reading['timestamp']}"
                )
            with p2:
                if pred["is_anomaly"] == 1:
                    st.error(
                        f"**2. ML Output: {pred['severity']} {pred['resource_type']}**\n\n"
                        f"LOF `{pred['anomaly_score']:+.2f}` — {pred['explanation']}"
                    )
                else:
                    st.success(
                        f"**2. ML Output: Normal**\n\n"
                        f"LOF `{pred['anomaly_score']:+.2f}` — {pred['explanation']}"
                    )
            with p3:
                if rec:
                    est_inr = (
                        float(rec["estimated_avoidable_kwh"]) * tariffs.electricity_inr_per_kwh
                        + float(rec["estimated_avoidable_liters"]) * tariffs.water_inr_per_liter
                    )
                    st.warning(
                        f"**3. Action ({rec['priority']})**\n\n"
                        f"{rec['action_text']}\n\n"
                        f"Est. avoidable: {rec['estimated_avoidable_kwh']} kWh, "
                        f"{rec['estimated_avoidable_liters']} L (~₹{est_inr:.0f})"
                    )
                else:
                    st.info("**3. Action**\n\nNo corrective action needed.")

            if theme["show_tech_ids"]:
                rc1, rc2 = st.columns(2)
                with rc1:
                    st.json(reading)
                with rc2:
                    st.json(pred)

        st.markdown("### Recent Test Log")
        sim_events_df = db.get_simulation_events(limit=10)
        if not sim_events_df.empty:
            st.dataframe(
                sim_events_df[
                    ["created_at", "event_type", "zone_name", "model_flagged_anomaly", "description"]
                ],
                width="stretch",
                hide_index=True,
            )

    # TAB 6: DATABASE EXPLORER
    with tab_db:
        st.subheader("SQLite Data & CSV Export")
        tc1, tc2, tc3, tc4, tc5 = st.columns(5)
        tc1.metric("zones", counts["zones"])
        tc2.metric("readings", counts["consumption_readings"])
        tc3.metric("anomalies", counts["anomaly_records"])
        tc4.metric("actions", counts["recommendations"])
        tc5.metric("sim_events", counts["simulation_events"])

        table_choice = st.selectbox(
            "Table",
            options=[
                "consumption_readings",
                "anomaly_records",
                "recommendations",
                "simulation_events",
                "zones",
            ],
        )
        row_limit = st.slider("Rows", min_value=20, max_value=500, value=100, step=20)

        if table_choice == "zones":
            preview_df = db.get_zones()
        elif table_choice == "consumption_readings":
            preview_df = db.get_readings().sort_values("timestamp", ascending=False).head(row_limit)
        elif table_choice == "anomaly_records":
            preview_df = db.get_anomalies(only_flagged=False, limit=row_limit)
        elif table_choice == "recommendations":
            preview_df = db.get_recommendations().head(row_limit)
        else:
            preview_df = db.get_simulation_events(limit=row_limit)

        st.dataframe(preview_df, width="stretch", hide_index=True)
        if not preview_df.empty:
            st.download_button(
                f"Download {table_choice}.csv",
                data=preview_df.to_csv(index=False).encode("utf-8"),
                file_name=f"greencampus_{table_choice}.csv",
                mime="text/csv",
            )


if __name__ == "__main__":
    main()
