import os
from datetime import timedelta
from typing import Dict, Any, Tuple, List

import psycopg2
from psycopg2 import sql
from psycopg2.extras import execute_values
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from streamlit_option_menu import option_menu
from dotenv import load_dotenv

# Load environment variables (.env file)
load_dotenv()

# ==============================================================================
# CONFIGURATION & CONSTANTS
# ==============================================================================
CAPACITY = 80
DAYS_ORDER = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
ORDERED_HOURS = list(range(24))

# Database table definitions (Primary Keys and Auto-increment columns)
TABLE_PKS = {
    "lot_config": "lot_id",
    "raw_gate_events": "event_id",
    "payment_transactions": "tx_id",
    "local_events": "event_date",
    "weather_logs": "log_hour",
}
SERIAL_COLS = {
    "raw_gate_events": ["event_id"],
    "payment_transactions": ["tx_id"],
}

st.set_page_config(
    page_title="Smart Parking Demand & Event Impact",
    page_icon="🅿️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ==============================================================================
# CUSTOM CSS (Professional Website Theme)
# ==============================================================================
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
    
    /* Hide Streamlit chrome but KEEP the sidebar toggle */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    .stDeployButton {display: none;}
    header[data-testid="stHeader"] { background-color: transparent !important; }
    [data-testid="stSidebarCollapsedControl"] {
        display: block !important;
        visibility: visible !important;
        z-index: 99999 !important;
        color: #2A9D8F !important;
    }
    .block-container { padding-top: 2rem !important; }

    /* Hero section */
    .hero {
        background: linear-gradient(135deg, #0F4C5C 0%, #1B6B7A 50%, #2A9D8F 100%);
        border-radius: 16px; padding: 40px; color: white;
        margin-bottom: 24px; box-shadow: 0 10px 30px rgba(0, 0, 0, 0.2);
    }
    .hero h1 { font-size: 2.4rem; font-weight: 800; margin: 0 0 12px 0; letter-spacing: -0.02em; }
    .hero p { font-size: 1.1rem; opacity: 0.9; margin: 0; max-width: 720px; }

    /* Panel cards on landing page */
    .panel-card {
        background: var(--secondary-background-color); border-radius: 16px;
        padding: 32px 28px; box-shadow: 0 4px 20px rgba(0, 0, 0, 0.05);
        border: 1px solid rgba(128, 128, 128, 0.2); height: 100%;
        transition: transform 0.2s ease, box-shadow 0.2s ease;
    }
    .panel-card:hover {
        transform: translateY(-4px); box-shadow: 0 12px 28px rgba(42, 157, 143, 0.15);
        border-color: rgba(42, 157, 143, 0.4);
    }
    .panel-card h2 { font-size: 1.5rem; font-weight: 700; margin: 0 0 12px 0; color: #2A9D8F; }
    .panel-card p, .panel-card ul { color: var(--text-color); opacity: 0.8; font-size: 0.95rem; line-height: 1.6; }
    .panel-card ul { padding-left: 20px; margin: 0 0 24px 0; font-size: 0.9rem; }
    .panel-card li { margin-bottom: 8px; }

    /* KPI Metric Cards */
    div[data-testid="stMetric"] {
        background: var(--secondary-background-color); border: 1px solid rgba(128, 128, 128, 0.2);
        border-radius: 12px; padding: 16px 20px; box-shadow: 0 2px 8px rgba(0, 0, 0, 0.05);
    }
    div[data-testid="stMetric"] label {
        color: var(--text-color) !important; opacity: 0.7; font-size: 0.8rem !important;
        font-weight: 600 !important; text-transform: uppercase; letter-spacing: 0.05em;
    }
    div[data-testid="stMetric"] div[data-testid="stMetricValue"] {
        color: #2A9D8F !important; font-weight: 800 !important; font-size: 1.8rem !important;
    }
    
    /* Navigation Menu */
    div[data-testid="stOptionMenu"] > div {
        display: flex !important; justify-content: center !important; align-items: center !important;
        width: 100% !important; background-color: var(--secondary-background-color) !important;
        border-radius: 12px !important; padding: 6px !important;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.1) !important; border: 1px solid rgba(128, 128, 128, 0.1) !important;
    }
    div[data-testid="stOptionMenu"] a {
        padding: 8px 24px !important; border-radius: 8px !important; font-weight: 600 !important;
        transition: all 0.3s ease !important; flex: 1 !important; text-align: center !important; margin: 0 4px !important;
    }
    
    /* Buttons & Tabs */
    .stButton > button[kind="primary"] {
        background: linear-gradient(135deg, #0F4C5C, #2A9D8F); color: white; border: none;
        border-radius: 8px; font-weight: 600; padding: 0.6rem 1.5rem;
        box-shadow: 0 4px 14px rgba(42, 157, 143, 0.3); transition: all 0.2s ease;
    }
    .stButton > button[kind="primary"]:hover {
        background: linear-gradient(135deg, #0B3A47, #21867A);
        box-shadow: 0 6px 18px rgba(42, 157, 143, 0.4); transform: translateY(-2px);
    }
    button[data-baseweb="tab"] { font-weight: 600 !important; font-size: 1rem !important; padding: 12px 24px !important; }
    div[data-baseweb="tab-list"] { gap: 8px; background-color: transparent; border-bottom: 1px solid rgba(128, 128, 128, 0.2); }
    </style>
    """,
    unsafe_allow_html=True,
)

# ==============================================================================
# HELPER FUNCTIONS
# ==============================================================================
def get_database_url() -> str | None:
    """Fetch database URL from environment or Streamlit secrets."""
    env_url = os.getenv("DATABASE_URL")
    if env_url: return env_url
    try: return st.secrets["DATABASE_URL"]
    except Exception: return None

def get_admin_password() -> str | None:
    """Fetch admin password from environment or Streamlit secrets."""
    pw = os.getenv("ADMIN_PASSWORD")
    if pw: return pw
    try: return st.secrets["ADMIN_PASSWORD"]
    except Exception: return None

def execute_query_df(conn: psycopg2.extensions.connection, query: str) -> pd.DataFrame:
    """Execute a SQL query and return the results as a Pandas DataFrame."""
    with conn.cursor() as cur:
        cur.execute(query)
        cols = [desc[0] for desc in cur.description]
        return pd.DataFrame(cur.fetchall(), columns=cols)

def format_ampm(hour_int: int) -> str:
    """Convert a 24-hour integer into a user-friendly AM/PM string."""
    if hour_int == 0: return "12 AM"
    elif hour_int < 12: return f"{hour_int} AM"
    elif hour_int == 12: return "12 PM"
    else: return f"{hour_int - 12} PM"

ORDERED_AMPM = [format_ampm(h) for h in ORDERED_HOURS]

# ==============================================================================
# ANALYTICS PIPELINE (Data Processing)
# ==============================================================================
@st.cache_data(ttl=300)
def run_analytics_pipeline() -> Dict[str, Any]:
    """
    Executes the end-to-end data processing pipeline.
    1. Ingests raw data.
    2. Synchronizes clock drift.
    3. Reconciles sessions (matches entries to exits, imputing missing data).
    4. Calculates 15-minute interval occupancy.
    """
    db_url = get_database_url()
    if not db_url:
        st.error("DATABASE_URL is not configured.")
        st.stop()

    conn = psycopg2.connect(db_url)
    lot_df = execute_query_df(conn, "SELECT * FROM lot_config LIMIT 1")
    raw_events = execute_query_df(conn, "SELECT * FROM raw_gate_events ORDER BY gate_timestamp")
    payments = execute_query_df(conn, "SELECT * FROM payment_transactions ORDER BY paid_at")
    local_events = execute_query_df(conn, "SELECT * FROM local_events")
    weather = execute_query_df(conn, "SELECT * FROM weather_logs")
    conn.close()

    entry_offset = int(lot_df.iloc[0]["entry_gate_offset_sec"])
    exit_offset = int(lot_df.iloc[0]["exit_gate_offset_sec"])

    # --- Step 1: Clock Synchronization ---
    # Gate sensors may have offset clocks. We adjust timestamps based on the lot config.
    events = raw_events.copy()
    events["gate_timestamp"] = pd.to_datetime(events["gate_timestamp"])
    events["corrected_ts"] = np.where(
        events["event_type"] == "ENTRY",
        events["gate_timestamp"] - pd.to_timedelta(entry_offset, unit="s"),
        events["gate_timestamp"] - pd.to_timedelta(exit_offset, unit="s"),
    )
    events["corrected_ts"] = pd.to_datetime(events["corrected_ts"])
    events = events.sort_values(["vehicle_plate", "corrected_ts"]).reset_index(drop=True)

    # --- Step 2: Session Reconciliation ---
    # Iterate through each vehicle's events to create valid "sessions" (Entry -> Exit).
    sessions = []
    stats = {
        "raw_events": len(events), "matched_pairs": 0, "unmatched_exits_imputed": 0,
        "orphan_entries_closed_via_payment": 0, "orphan_entries_closed_via_median": 0,
        "negative_durations_repaired": 0,
    }

    # Calculate the global median stay time (used for imputing missing exits)
    clean_durations = []
    for _, group in events.groupby("vehicle_plate"):
        prev_entry = None
        for _, row in group.iterrows():
            if row["event_type"] == "ENTRY":
                prev_entry = row["corrected_ts"]
            elif row["event_type"] == "EXIT" and prev_entry is not None:
                diff = (row["corrected_ts"] - prev_entry).total_seconds() / 60.0
                if 1 <= diff <= 1440: clean_durations.append(diff)
                prev_entry = None

    median_stay_mins = float(np.median(clean_durations)) if clean_durations else 120.0
    payments["paid_at"] = pd.to_datetime(payments["paid_at"])

    # Match Entries and Exits
    for plate, group in events.groupby("vehicle_plate"):
        open_entry = None
        plate_payments = payments[payments["vehicle_plate"] == plate]["paid_at"].tolist()
        
        for _, row in group.iterrows():
            ts = row["corrected_ts"]
            if row["event_type"] == "ENTRY":
                # If a previous entry hasn't exited, impute the exit time
                if open_entry is not None:
                    matching_pay = [p for p in plate_payments if open_entry < p < ts]
                    if matching_pay:
                        est_exit = matching_pay[0] + timedelta(minutes=3)
                        stats["orphan_entries_closed_via_payment"] += 1
                    else:
                        est_exit = min(open_entry + timedelta(minutes=median_stay_mins), ts - timedelta(minutes=1))
                        stats["orphan_entries_closed_via_median"] += 1
                    sessions.append((plate, open_entry, est_exit, "IMPUTED_EXIT"))
                open_entry = ts
                
            elif row["event_type"] == "EXIT":
                # If an exit has no entry, impute the entry time
                if open_entry is None:
                    matching_pay = [p for p in plate_payments if (ts - timedelta(hours=12)) <= p <= ts]
                    if matching_pay: est_entry = matching_pay[-1] - timedelta(minutes=median_stay_mins)
                    else: est_entry = ts - timedelta(minutes=median_stay_mins)
                    sessions.append((plate, est_entry, ts, "IMPUTED_ENTRY"))
                    stats["unmatched_exits_imputed"] += 1
                else:
                    # Handle clock errors where exit happens before entry
                    if ts < open_entry:
                        ts = open_entry + timedelta(minutes=5)
                        stats["negative_durations_repaired"] += 1
                    sessions.append((plate, open_entry, ts, "CLEAN"))
                    stats["matched_pairs"] += 1
                    open_entry = None

        # Close any open entries at the end of the dataset
        if open_entry is not None:
            matching_pay = [p for p in plate_payments if open_entry < p <= (open_entry + timedelta(hours=16))]
            if matching_pay:
                est_exit = matching_pay[0] + timedelta(minutes=3)
                stats["orphan_entries_closed_via_payment"] += 1
            else:
                est_exit = open_entry + timedelta(minutes=median_stay_mins)
                stats["orphan_entries_closed_via_median"] += 1
            sessions.append((plate, open_entry, est_exit, "IMPUTED_EXIT"))

    # Create the final sessions DataFrame
    sessions_df = pd.DataFrame(sessions, columns=["plate", "entry_ts", "exit_ts", "status"])
    sessions_df["dwell_mins"] = ((sessions_df["exit_ts"] - sessions_df["entry_ts"]).dt.total_seconds() / 60).round(1)

    # --- Step 3: Sequence Preparation for UI ---
    cleaned_entries = sessions_df[["plate", "entry_ts", "status"]].rename(columns={"entry_ts": "ts"})
    cleaned_entries["event_type"] = "ENTRY"
    cleaned_exits = sessions_df[["plate", "exit_ts", "status"]].rename(columns={"exit_ts": "ts"})
    cleaned_exits["event_type"] = "EXIT"

    seq_df = pd.concat([cleaned_entries, cleaned_exits], ignore_index=True)
    seq_df["date"] = seq_df["ts"].dt.date
    seq_df["hour"] = seq_df["ts"].dt.hour
    seq_df["day_of_week"] = seq_df["ts"].dt.day_name()
    seq_df["is_weekend"] = seq_df["ts"].dt.dayofweek >= 5
    seq_df["log_hour"] = seq_df["ts"].dt.floor("h")

    local_events["event_date"] = pd.to_datetime(local_events["event_date"]).dt.date
    weather["log_hour"] = pd.to_datetime(weather["log_hour"])

    seq_df = seq_df.merge(local_events, left_on="date", right_on="event_date", how="left")
    seq_df["is_event_day"] = seq_df["event_name"].notna()
    seq_df = seq_df.merge(weather, on="log_hour", how="left")
    seq_df["condition"] = seq_df["condition"].fillna("Clear")

    # --- Step 4: Occupancy Calculation (Sweep-Line Algorithm) ---
    # We create a 15-minute grid and apply +1 for entries, -1 for exits.
    min_ts = sessions_df["entry_ts"].min().floor("D")
    max_ts = sessions_df["exit_ts"].max().ceil("D")
    grid = pd.date_range(min_ts, max_ts, freq="15min")

    deltas = []
    for _, s in sessions_df.iterrows():
        deltas.append((s["entry_ts"].floor("15min"), 1))
        deltas.append((s["exit_ts"].floor("15min"), -1))

    delta_df = pd.DataFrame(deltas, columns=["ts", "delta"]).groupby("ts")["delta"].sum()
    # Cumulative sum gives us the continuous occupancy. Clamp between 0 and capacity.
    occ_series = delta_df.reindex(grid, fill_value=0).cumsum().clip(lower=0, upper=CAPACITY)

    occ_df = pd.DataFrame({"timestamp": occ_series.index, "occupancy": occ_series.values})
    occ_df["utilization_pct"] = (occ_df["occupancy"] / CAPACITY * 100).round(1)
    occ_df["date"] = occ_df["timestamp"].dt.date
    occ_df["hour"] = occ_df["timestamp"].dt.hour
    occ_df["day_of_week"] = occ_df["timestamp"].dt.day_name()

    occ_df = occ_df.merge(local_events, left_on="date", right_on="event_date", how="left")
    occ_df["is_event_day"] = occ_df["event_name"].notna()
    occ_df["day_type"] = np.where(occ_df["is_event_day"], "Event Day", "Non-Event Day")
    occ_df["log_hour"] = occ_df["timestamp"].dt.floor("h")
    occ_df = occ_df.merge(weather, on="log_hour", how="left")
    occ_df["condition"] = occ_df["condition"].fillna("Clear")

    return {
        "capacity": CAPACITY, "entry_offset": entry_offset, "exit_offset": exit_offset,
        "median_stay_mins": round(median_stay_mins, 1), "stats": stats,
        "raw_events_df": events, "payments_df": payments, "sessions_df": sessions_df,
        "seq_df": seq_df, "occ_df": occ_df,
    }

# Load Data
data = run_analytics_pipeline()
occ_df, seq_df, sessions_df = data["occ_df"], data["seq_df"], data["sessions_df"]
raw_events_df, payments_df, stats = data["raw_events_df"], data["payments_df"], data["stats"]

# ==============================================================================
# UI: TOP NAVIGATION & ROUTING
# ==============================================================================
if "app_mode" not in st.session_state: st.session_state.app_mode = "home"
if "nav_redirect" in st.session_state: st.session_state.app_mode = st.session_state.pop("nav_redirect")

nav_col1, nav_col2, nav_col3 = st.columns([1, 2, 1])
with nav_col2:
    selected_nav = option_menu(
        menu_title=None,
        options=["Home", "User Panel", "Admin Panel"],
        icons=["house-door", "bar-chart-line", "shield-lock"],
        default_index={"home": 0, "user": 1, "admin": 2}[st.session_state.app_mode],
        orientation="horizontal",
        styles={
            "container": {"padding": "0px", "background-color": "transparent"},
            "icon": {"color": "#2A9D8F", "font-size": "16px"},
            "nav-link": {"font-size": "15px", "font-weight": "600", "text-align": "center", "color": "var(--text-color)", "border-radius": "8px", "margin": "0px 4px"},
            "nav-link-selected": {"background-color": "#0F4C5C", "color": "white"},
        },
    )
st.session_state.app_mode = {"Home": "home", "User Panel": "user", "Admin Panel": "admin"}[selected_nav]

# ==============================================================================
# UI: HOME PAGE
# ==============================================================================
def render_home() -> None:
    """Renders the landing page."""
    st.markdown(
        """
        <div class="hero">
            <h1>🅿️ Smart Parking Demand & Event Impact</h1>
            <p>Clock-synchronised sequence reconstruction, continuous occupancy estimation, and event-driven demand analytics — built for parking operators, city planners, and event venues.</p>
        </div>
        """, unsafe_allow_html=True,
    )

    st.markdown("### Choose your workspace")
    col1, col2 = st.columns(2, gap="large")

    with col1:
        st.markdown(
            """
            <div class="panel-card">
                <h2>📊 User Panel</h2>
                <p>Explore demand patterns, occupancy timelines, preprocessing audits, and what-if surge-pricing simulations.</p>
                <ul><li>Event vs. non-event demand comparison</li><li>15-minute occupancy reconstruction</li><li>Data cleaning & clock-sync audit</li><li>Surge pricing & spillover simulator</li></ul>
            </div>
            """, unsafe_allow_html=True,
        )
        if st.button("Open User Panel →", type="primary", use_container_width=True, key="landing_user"):
            st.session_state.nav_redirect = "user"
            st.rerun()

    with col2:
        st.markdown(
            """
            <div class="panel-card">
                <h2>🔐 Admin Panel</h2>
                <p>Manage the underlying data: view, edit, insert, delete, and bulk-upload records across all five tables.</p>
                <ul><li>Password-protected access</li><li>Inline table editing</li><li>CSV bulk import</li><li>Cache invalidation & refresh</li></ul>
            </div>
            """, unsafe_allow_html=True,
        )
        if st.button("Open Admin Panel →", type="primary", use_container_width=True, key="landing_admin"):
            st.session_state.nav_redirect = "admin"
            st.rerun()

# ==============================================================================
# UI: USER PANEL (TABS)
# ==============================================================================
def render_demand_tab(event_flow_type: str, selected_days: List[str], weather_filter: List[str], day_group: str, peak_threshold_pct: int) -> None:
    st.header("1. Clean Event Sequences: Normal Day vs. Filtered Sequence")
    base_seq = seq_df if event_flow_type == "ALL" else seq_df[seq_df["event_type"] == event_flow_type]
    
    # Calculate baseline normal day
    normal_seq = base_seq[(~base_seq["is_event_day"]) & (base_seq["condition"] == "Clear")]
    normal_days_count = max(1, normal_seq["date"].nunique())
    normal_hourly = (normal_seq.groupby("hour").size().reindex(ORDERED_HOURS, fill_value=0) / normal_days_count).reset_index(name="avg_events_per_day")
    normal_hourly["Sequence"] = "Baseline: Normal Day (Clear, Non-Event)"

    # Calculate filtered condition
    filtered_seq = base_seq[(base_seq["day_of_week"].isin(selected_days)) & (base_seq["condition"].isin(weather_filter))]
    filtered_days_count = max(1, filtered_seq["date"].nunique())
    filtered_hourly = (filtered_seq.groupby("hour").size().reindex(ORDERED_HOURS, fill_value=0) / filtered_days_count).reset_index(name="avg_events_per_day")
    weather_label = "+".join(weather_filter) if weather_filter else "None"
    filtered_hourly["Sequence"] = f"Filtered ({day_group} | {weather_label})"

    seq_compare_df = pd.concat([normal_hourly, filtered_hourly], ignore_index=True)
    seq_compare_df["Time (AM/PM)"] = seq_compare_df["hour"].apply(format_ampm)

    c_seq1, c_seq2 = st.columns([1.4, 1])
    with c_seq1:
        fig_seq = px.line(
            seq_compare_df, x="Time (AM/PM)", y="avg_events_per_day", color="Sequence", markers=True,
            color_discrete_map={"Baseline: Normal Day (Clear, Non-Event)": "#1f78b4", f"Filtered ({day_group} | {weather_label})": "#e31a1c"},
            title="Hourly Gate Sequence Rate (AM / PM)", height=400,
        )
        fig_seq.update_xaxes(categoryorder="array", categoryarray=ORDERED_AMPM)
        fig_seq.update_layout(margin=dict(l=10, r=10, t=50, b=10), legend=dict(orientation="h", y=1.02, x=0))
        st.plotly_chart(fig_seq, use_container_width=True)

    with c_seq2:
        active_days = selected_days if selected_days else DAYS_ORDER
        subset_seq = base_seq[base_seq["day_of_week"].isin(active_days)]
        day_counts = subset_seq.groupby("day_of_week")["date"].nunique().to_dict()
        dow_hour_df = subset_seq.groupby(["day_of_week", "hour"]).size().reset_index(name="total_events")
        dow_hour_df["avg_events"] = dow_hour_df.apply(lambda r: round(r["total_events"] / max(1, day_counts.get(r["day_of_week"], 1)), 1), axis=1)
        
        pivot_df = dow_hour_df.pivot(index="day_of_week", columns="hour", values="avg_events").reindex(index=[d for d in DAYS_ORDER if d in active_days], columns=range(6, 23)).fillna(0)
        pivot_df.columns = [format_ampm(h) for h in pivot_df.columns]

        fig_heatmap = px.imshow(pivot_df, text_auto=".0f", aspect="auto", color_continuous_scale="Blues", title="Sequence Intensity Heatmap", height=400)
        fig_heatmap.update_layout(margin=dict(l=10, r=10, t=50, b=10), xaxis=dict(tickangle=-45))
        st.plotly_chart(fig_heatmap, use_container_width=True)

    with st.expander("View Sequence Cleaning & Clock Synchronization Audit"):
        audit_col1, audit_col2 = st.columns([1, 2])
        with audit_col1:
            audit_df = pd.DataFrame([
                ("Raw Gate Events", stats["raw_events"]), ("Clean Matched Pairs", stats["matched_pairs"]),
                ("Unmatched Exits Imputed", stats["unmatched_exits_imputed"]),
                ("Orphan Entries (Payment Imputed)", stats["orphan_entries_closed_via_payment"]),
                ("Orphan Entries (Median Imputed)", stats["orphan_entries_closed_via_median"]),
                ("Negative Durations Repaired", stats["negative_durations_repaired"]),
            ], columns=["Pipeline Stage", "Count"])
            st.dataframe(audit_df, hide_index=True, use_container_width=True)
        with audit_col2:
            st.dataframe(sessions_df.head(10), hide_index=True, use_container_width=True)

    st.markdown("---")
    st.header("2. Estimated Lot Occupancy (15-Minute Resolution)")
    occ_plot_df = occ_df[occ_df["day_of_week"].isin(selected_days if selected_days else DAYS_ORDER)].copy()
    fig_occ = go.Figure()
    
    fig_occ.add_trace(go.Scatter(x=occ_plot_df["timestamp"], y=occ_plot_df["occupancy"], mode="lines", name="Estimated Occupancy", line=dict(color="#2b8cbe", width=2), fill="tozeroy", fillcolor="rgba(43, 140, 190, 0.15)"))
    event_occ_points = occ_plot_df[occ_plot_df["is_event_day"]]
    fig_occ.add_trace(go.Scatter(x=event_occ_points["timestamp"], y=event_occ_points["occupancy"], mode="markers", name="Event Day Intervals", marker=dict(color="#d95f02", size=5)))
    fig_occ.add_hline(y=CAPACITY, line_dash="dash", line_color="red", annotation_text=f"Max Capacity ({CAPACITY})")
    fig_occ.add_hline(y=CAPACITY * (peak_threshold_pct / 100), line_dash="dot", line_color="green", annotation_text=f"Peak Threshold ({peak_threshold_pct}%)")
    fig_occ.update_layout(xaxis_title="Timeline", yaxis_title="Estimated Vehicles in Lot", height=380, margin=dict(l=10, r=10, t=20, b=10), legend=dict(orientation="h", y=1.02, x=0))
    st.plotly_chart(fig_occ, use_container_width=True)

    st.markdown("---")
    st.header("3. Peak Periods & Event vs. Non-Event Comparison")
    p_left, p_right = st.columns(2)
    with p_left:
        st.subheader("Event vs. Non-Event Hourly Occupancy")
        hourly_comp = occ_df.groupby(["hour", "day_type"])["occupancy"].mean().reset_index()
        hourly_comp["Time (AM/PM)"] = hourly_comp["hour"].apply(format_ampm)
        fig_comp = px.bar(hourly_comp, x="Time (AM/PM)", y="occupancy", color="day_type", barmode="group", color_discrete_map={"Event Day": "#d95f02", "Non-Event Day": "#1f78b4"}, height=400)
        fig_comp.add_hline(y=CAPACITY * (peak_threshold_pct / 100), line_dash="dot", line_color="green", annotation_text=f"Peak Threshold ({peak_threshold_pct}%)")
        fig_comp.update_xaxes(categoryorder="array", categoryarray=ORDERED_AMPM)
        fig_comp.update_layout(legend=dict(orientation="h", y=1.02, x=0))
        st.plotly_chart(fig_comp, use_container_width=True)
    with p_right:
        st.subheader(f"Identified Peak Windows (≥ {peak_threshold_pct}%)")
        peak_df = occ_df[occ_df["utilization_pct"] >= peak_threshold_pct].groupby(["hour", "day_type"]).size().reset_index(name="peak_intervals")
        peak_df["Time (AM/PM)"] = peak_df["hour"].apply(format_ampm)
        if peak_df.empty: st.info(f"No 15-minute intervals exceeded {peak_threshold_pct}% capacity.")
        else:
            fig_peak = px.bar(peak_df, x="Time (AM/PM)", y="peak_intervals", color="day_type", color_discrete_map={"Event Day": "#d95f02", "Non-Event Day": "#1f78b4"}, height=400)
            fig_peak.update_xaxes(categoryorder="array", categoryarray=ORDERED_AMPM)
            fig_peak.update_layout(legend=dict(orientation="h", y=1.02, x=0))
            st.plotly_chart(fig_peak, use_container_width=True)

def render_prep_tab() -> None:
    st.header("Data Preprocessing & Dataset Composition")
    clean_rate = round((stats["matched_pairs"] / max(1, len(sessions_df))) * 100, 1)
    p_k1, p_k2, p_k3, p_k4 = st.columns(4)
    p_k1.metric("Raw Gate Events Ingested", f"{stats['raw_events']:,}")
    p_k2.metric("Reconstructed Sessions", f"{len(sessions_df):,}")
    p_k3.metric("Direct Clean Match Rate", f"{clean_rate}%")
    p_k4.metric("Exit Gate Clock Offset Applied", f"{abs(data['exit_offset'])} sec", "Synchronized")

    st.markdown("---")
    r1_col1, r1_col2, r1_col3 = st.columns(3)
    with r1_col1:
        status_counts = sessions_df["status"].replace({"CLEAN": "Clean Matched Pair", "IMPUTED_EXIT": "Orphan Entry (Imputed Exit)", "IMPUTED_ENTRY": "Unmatched Exit (Imputed Entry)"}).value_counts().reset_index()
        status_counts.columns = ["Session Status", "Count"]
        fig_donut_status = px.pie(status_counts, names="Session Status", values="Count", hole=0.52, color="Session Status", color_discrete_map={"Clean Matched Pair": "#2ca02c", "Orphan Entry (Imputed Exit)": "#ff7f0e", "Unmatched Exit (Imputed Entry)": "#d62728"}, title="Session Reconciliation", height=380)
        fig_donut_status.update_traces(textposition="inside", textinfo="percent+label")
        fig_donut_status.update_layout(showlegend=False, margin=dict(l=10, r=10, t=50, b=10))
        st.plotly_chart(fig_donut_status, use_container_width=True)

    with r1_col2:
        raw_type_counts = raw_events_df["event_type"].value_counts().reset_index()
        raw_type_counts.columns = ["Event Type", "Count"]
        fig_pie_raw = px.pie(raw_type_counts, names="Event Type", values="Count", color="Event Type", color_discrete_map={"ENTRY": "#1f78b4", "EXIT": "#a6cee3"}, title="Raw Gate Event Split", height=380)
        fig_pie_raw.update_traces(textposition="inside", textinfo="percent+value+label")
        fig_pie_raw.update_layout(showlegend=False, margin=dict(l=10, r=10, t=50, b=10))
        st.plotly_chart(fig_pie_raw, use_container_width=True)

    with r1_col3:
        weather_counts = occ_df.drop_duplicates("log_hour")["condition"].value_counts().reset_index()
        weather_counts.columns = ["Weather Condition", "Hours"]
        fig_donut_weather = px.pie(weather_counts, names="Weather Condition", values="Hours", hole=0.52, color="Weather Condition", color_discrete_map={"Clear": "#33a02c", "Cloudy": "#6a3d9a", "Rain": "#1f78b4"}, title="Weather Log Distribution", height=380)
        fig_donut_weather.update_traces(textposition="inside", textinfo="percent+label")
        fig_donut_weather.update_layout(showlegend=False, margin=dict(l=10, r=10, t=50, b=10))
        st.plotly_chart(fig_donut_weather, use_container_width=True)

def render_simulator_tab() -> None:
    st.header("Surge Pricing & Spillover Simulator")
    sim_c1, sim_c2, sim_c3 = st.columns(3)
    with sim_c1: base_hourly_rate = st.slider("Base Parking Rate (₹ / hr)", min_value=20, max_value=100, value=30, step=5)
    with sim_c2: event_surge_mult = st.slider("Event-Day Surge Multiplier (x)", min_value=1.0, max_value=2.5, value=1.5, step=0.1)
    with sim_c3: price_elasticity = st.slider("Demand Price Sensitivity (% drop per 1.0x surge)", 5, 40, 18, 1)

    total_actual_rev = float(payments_df["amount"].sum())
    event_dates = occ_df[occ_df["is_event_day"]]["date"].unique()
    event_sessions = sessions_df[sessions_df["entry_ts"].dt.date.isin(event_dates)]
    event_hourly_occ = occ_df[occ_df["is_event_day"]].groupby("hour")["occupancy"].mean().reindex(ORDERED_HOURS, fill_value=0)
    
    latent_demand = np.where(event_hourly_occ >= (CAPACITY * 0.85), event_hourly_occ * 1.24, event_hourly_occ * 1.04)
    spillover_cars = np.maximum(0, latent_demand - CAPACITY)

    surge_reduction_factor = 1.0 - ((event_surge_mult - 1.0) * (price_elasticity / 100.0))
    simulated_demand = latent_demand * max(0.5, surge_reduction_factor)
    simulated_occupied = np.minimum(CAPACITY, simulated_demand)
    remaining_spillover = np.maximum(0, simulated_demand - CAPACITY)

    avg_dwell_hrs = data["median_stay_mins"] / 60.0
    baseline_event_rev = len(event_sessions) * avg_dwell_hrs * base_hourly_rate
    surge_event_rev = (len(event_sessions) * surge_reduction_factor) * avg_dwell_hrs * (base_hourly_rate * event_surge_mult)
    rev_gain_pct = ((surge_event_rev - baseline_event_rev) / max(1, baseline_event_rev)) * 100

    sk1, sk2, sk3, sk4 = st.columns(4)
    sk1.metric("Recorded DB Revenue", f"₹{total_actual_rev:,.0f}", "From payment logs")
    sk2.metric("Projected Event Revenue", f"₹{surge_event_rev:,.0f}", f"+{rev_gain_pct:.1f}% with {event_surge_mult}x surge")
    sk3.metric("Peak Spillover Reduced", f"{(spillover_cars.sum() - remaining_spillover.sum()):.0f} cars/day", "Diverted from full lot")
    sk4.metric("Peak Lot Stress Index", f"{min(100.0, (simulated_occupied.max() / CAPACITY) * 100):.1f}%", f"Cap: {CAPACITY} spaces")

    st.markdown("---")
    in_left, in_right = st.columns([1.3, 1])
    with in_left:
        st.subheader("Unobserved Spillover & Surge Smoothing")
        spill_df = pd.DataFrame({"Hour": ORDERED_HOURS, "Time (AM/PM)": ORDERED_AMPM, "Uncapped True Demand": np.round(latent_demand, 1), "Post-Surge Demand": np.round(simulated_demand, 1), "Observed Capped Occupancy": np.round(event_hourly_occ.values, 1)})
        fig_spill = go.Figure()
        fig_spill.add_trace(go.Scatter(x=spill_df["Time (AM/PM)"], y=spill_df["Uncapped True Demand"], mode="lines+markers", name="Uncapped Latent Demand", line=dict(color="#e31a1c", width=2.5, dash="dot")))
        fig_spill.add_trace(go.Scatter(x=spill_df["Time (AM/PM)"], y=spill_df["Post-Surge Demand"], mode="lines+markers", name=f"Simulated Demand ({event_surge_mult}x)", line=dict(color="#33a02c", width=3)))
        fig_spill.add_trace(go.Bar(x=spill_df["Time (AM/PM)"], y=spill_df["Observed Capped Occupancy"], name="Sensor-Observed", marker_color="rgba(31, 120, 180, 0.35)"))
        fig_spill.add_hline(y=CAPACITY, line_dash="dash", line_color="red", annotation_text=f"Physical Cap ({CAPACITY})")
        fig_spill.update_layout(height=410, margin=dict(l=10, r=10, t=55, b=10), legend=dict(orientation="h", y=1.02, x=0))
        st.plotly_chart(fig_spill, use_container_width=True)

    with in_right:
        st.subheader("24-Hour Congestion Radar")
        non_event_hourly_occ = occ_df[~occ_df["is_event_day"]].groupby("hour")["occupancy"].mean().reindex(ORDERED_HOURS, fill_value=0)
        fig_polar = go.Figure()
        fig_polar.add_trace(go.Scatterpolar(r=(event_hourly_occ.values / CAPACITY) * 100, theta=ORDERED_AMPM, fill="toself", name="Event Day %", line_color="#d95f02", fillcolor="rgba(217, 95, 2, 0.25)"))
        fig_polar.add_trace(go.Scatterpolar(r=(non_event_hourly_occ.values / CAPACITY) * 100, theta=ORDERED_AMPM, fill="toself", name="Normal Day %", line_color="#1f78b4", fillcolor="rgba(31, 120, 180, 0.25)"))
        fig_polar.update_layout(polar=dict(radialaxis=dict(visible=True, range=[0, 100], ticksuffix="%"), angularaxis=dict(direction="clockwise", rotation=90)), height=410, margin=dict(l=30, r=30, t=55, b=20), legend=dict(orientation="h", y=1.05, x=0))
        st.plotly_chart(fig_polar, use_container_width=True)

def render_user_panel() -> None:
    """Main controller for the User Dashboard."""
    st.title("📊 User Dashboard")
    st.caption("Demand analytics, preprocessing audits, and surge-pricing simulator.")

    # Sidebar filters
    st.sidebar.header("Sequence & Demand Filters")
    day_group = st.sidebar.radio("Day Type Preset", ["All Days", "Weekdays (Mon–Fri)", "Weekends (Sat–Sun)", "Custom Days"], index=1)
    
    if day_group == "Weekdays (Mon–Fri)": default_days = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]
    elif day_group == "Weekends (Sat–Sun)": default_days = ["Saturday", "Sunday"]
    else: default_days = DAYS_ORDER

    selected_days = st.sidebar.multiselect("Days of Week", options=DAYS_ORDER, default=default_days)
    weather_filter = st.sidebar.multiselect("Weather Condition Filter", ["Clear", "Cloudy", "Rain"], default=["Rain"], format_func=lambda w: {"Clear": "Normal / Clear Day", "Cloudy": "Cloudy Day", "Rain": "Rainy Day"}[w])
    event_flow_type = st.sidebar.selectbox("Gate Sequence Flow", ["ALL", "ENTRY", "EXIT"], format_func=lambda x: {"ALL": "All Cleaned Events", "ENTRY": "Entries Only", "EXIT": "Exits Only"}[x])
    peak_threshold_pct = st.sidebar.slider("Peak Occupancy Threshold (%)", min_value=50, max_value=95, value=75, step=5)

    if st.sidebar.button("Refresh Data from Neon DB"):
        st.cache_data.clear()
        st.rerun()

    # KPIs
    event_avg = occ_df[occ_df["is_event_day"]]["occupancy"].mean() if occ_df["is_event_day"].any() else 0.0
    non_event_avg = occ_df[~occ_df["is_event_day"]]["occupancy"].mean() if (~occ_df["is_event_day"]).any() else 0.0
    event_avg, non_event_avg = (0.0 if pd.isna(event_avg) else event_avg), (0.0 if pd.isna(non_event_avg) else non_event_avg)
    lift_pct = ((event_avg - non_event_avg) / max(1, non_event_avg)) * 100
    peak_intervals = (occ_df["utilization_pct"] >= peak_threshold_pct).sum()

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Cleaned Sequences", f"{len(sessions_df):,}", f"{stats['unmatched_exits_imputed']} exits imputed")
    k2.metric("Avg Event-Day Occupancy", f"{event_avg:.1f} / {CAPACITY}", f"+{lift_pct:.1f}% vs Normal")
    k3.metric("Avg Non-Event Occupancy", f"{non_event_avg:.1f} / {CAPACITY}")
    k4.metric(f"Peak Intervals (≥{peak_threshold_pct}%)", f"{peak_intervals} slots", "15-min intervals")

    # Render Tabs
    tab_main, tab_prep, tab_innov = st.tabs(["📊 Demand & Event Impact", "🧹 Data Preprocessing", "🚀 Surge & Spillover Simulator"])
    with tab_main: render_demand_tab(event_flow_type, selected_days, weather_filter, day_group, peak_threshold_pct)
    with tab_prep: render_prep_tab()
    with tab_innov: render_simulator_tab()

# ==============================================================================
# UI: ADMIN PANEL
# ==============================================================================
def fetch_table(conn: psycopg2.extensions.connection, table_name: str) -> pd.DataFrame:
    """Fetch an entire table securely."""
    with conn.cursor() as cur:
        cur.execute(sql.SQL("SELECT * FROM {}").format(sql.Identifier(table_name)))
        cols = [d[0] for d in cur.description]
        return pd.DataFrame(cur.fetchall(), columns=cols)

def render_admin_panel() -> None:
    """Main controller for the Admin Dashboard."""
    st.title("🔐 Admin Panel")
    st.caption("View, edit, insert, delete, and bulk-upload data.")
    
    expected_pw = get_admin_password()
    if not expected_pw:
        st.error("🔒 `ADMIN_PASSWORD` is not configured.")
        return

    # Authentication Gate
    if not st.session_state.get("admin_ok", False):
        with st.form("admin_login_form"):
            st.subheader("Admin Login")
            pw = st.text_input("Password", type="password")
            if st.form_submit_button("Unlock Admin Panel", type="primary"):
                if pw == expected_pw:
                    st.session_state["admin_ok"] = True
                    st.rerun()
                else:
                    st.error("Incorrect password.")
        return

    # Logout mechanism
    top_a, top_b = st.columns([4, 1])
    with top_a: st.success("✅ Authenticated as Admin")
    with top_b:
        if st.button("🚪 Logout", use_container_width=True):
            st.session_state["admin_ok"] = False
            for k in list(st.session_state.keys()):
                if k.startswith("editor_"): del st.session_state[k]
            st.rerun()

    db_url = get_database_url()
    if not db_url: return

    try:
        conn = psycopg2.connect(db_url, connect_timeout=15)
    except Exception as e:
        st.error(f"Could not connect: {e}")
        return

    try:
        # --- Table Overview ---
        st.subheader("📊 Table Overview")
        overview_cols = st.columns(len(TABLE_PKS))
        for col, (t, _pk) in zip(overview_cols, TABLE_PKS.items()):
            try:
                with conn.cursor() as cur:
                    cur.execute(sql.SQL("SELECT COUNT(*) FROM {}").format(sql.Identifier(t)))
                    row_count = cur.fetchone()[0]
                col.metric(t, f"{row_count:,}")
            except Exception:
                col.metric(t, "—")

        st.markdown("---")
        table_choice = st.selectbox("Select a table to manage", options=list(TABLE_PKS.keys()), key="admin_table_choice")
        pk_col = TABLE_PKS[table_choice]

        try:
            df = fetch_table(conn, table_choice)
        except Exception as e:
            st.error(f"Could not load `{table_choice}`: {e}")
            return

        st.caption(f"**{table_choice}** — {len(df):,} rows × {len(df.columns)} columns · PK: `{pk_col}`")

        if not df.empty:
            st.download_button(f"⬇️ Download `{table_choice}.csv`", data=df.to_csv(index=False).encode("utf-8"), file_name=f"{table_choice}.csv", mime="text/csv", key=f"dl_{table_choice}")
            display_df = df.head(500).copy() if len(df) > 500 else df.copy()
            if len(df) > 500: st.warning(f"Showing first **500** of **{len(df):,}** rows.")

            # --- Inline Editing ---
            st.markdown("##### ✏️ Edit rows — click any cell, then click **Save Changes**")
            disabled_cols = list(dict.fromkeys([pk_col] + [c for c in SERIAL_COLS.get(table_choice, []) if c in display_df.columns]))
            version_key = f"editor_version_{table_choice}"
            if version_key not in st.session_state: st.session_state[version_key] = 0
            
            edited_df = st.data_editor(display_df, num_rows="fixed", disabled=disabled_cols, use_container_width=True, key=f"editor_{table_choice}_{st.session_state[version_key]}")

            if st.button("💾 Save Changes", type="primary", key=f"save_{table_choice}"):
                orig_str = display_df.fillna("__NA__").astype(str)
                edit_str = edited_df.fillna("__NA__").astype(str)
                changed_mask = (orig_str != edit_str).any(axis=1)
                
                if not changed_mask.any():
                    st.info("No changes detected.")
                else:
                    try:
                        updates = 0
                        for i in range(len(display_df)):
                            if not changed_mask.iloc[i]: continue
                            pk_val = display_df.iloc[i][pk_col]
                            new_row = edited_df.iloc[i]
                            set_cols, params = [], []
                            for c in display_df.columns:
                                if c in disabled_cols: continue
                                set_cols.append(sql.SQL("{} = %s").format(sql.Identifier(c)))
                                params.append(new_row[c])
                            params.append(pk_val)
                            if not set_cols: continue
                            q = sql.SQL("UPDATE {} SET {} WHERE {} = %s").format(sql.Identifier(table_choice), sql.SQL(", ").join(set_cols), sql.Identifier(pk_col))
                            with conn.cursor() as cur: cur.execute(q, params)
                            updates += 1
                        conn.commit()
                        st.success(f"✅ Updated {updates} row(s).")
                        st.cache_data.clear()
                        st.session_state[version_key] += 1
                        st.rerun()
                    except Exception as e:
                        conn.rollback()
                        st.error(f"Update failed: {e}")

        st.markdown("---")
        
        # --- Insert Single Row ---
        with st.expander("➕ Add a single new row"):
            editable_cols = [c for c in df.columns if c not in SERIAL_COLS.get(table_choice, [])]
            with st.form(f"add_form_{table_choice}", clear_on_submit=True):
                new_values = {}
                col_slots = st.columns(min(3, max(1, len(editable_cols))))
                for i, c in enumerate(editable_cols):
                    with col_slots[i % len(col_slots)]:
                        new_values[c] = st.text_input(f"{c}", key=f"new_{table_choice}_{c}", help="Leave blank for NULL")
                if st.form_submit_button("Insert Row", type="primary"):
                    try:
                        cols_sql = sql.SQL(", ").join(sql.Identifier(c) for c in editable_cols)
                        placeholders = sql.SQL(", ").join(sql.Placeholder() * len(editable_cols))
                        q = sql.SQL("INSERT INTO {} ({}) VALUES ({})").format(sql.Identifier(table_choice), cols_sql, placeholders)
                        params = [(None if v == "" else v) for v in new_values.values()]
                        with conn.cursor() as cur: cur.execute(q, params)
                        conn.commit()
                        st.success("✅ Row inserted.")
                        st.cache_data.clear()
                        st.session_state[version_key] += 1
                        st.rerun()
                    except Exception as e:
                        conn.rollback()
                        st.error(f"Insert failed: {e}")

        # --- Delete Rows ---
        if not df.empty:
            with st.expander("🗑️ Delete rows by primary key"):
                to_delete = st.multiselect(f"Select `{pk_col}` to delete", options=df[pk_col].tolist(), key=f"del_{table_choice}")
                if to_delete and st.checkbox("I understand this is permanent", key=f"confirm_del_{table_choice}"):
                    if st.button(f"Delete {len(to_delete)} row(s)", type="secondary", key=f"btn_del_{table_choice}"):
                        try:
                            with conn.cursor() as cur:
                                cur.execute(sql.SQL("DELETE FROM {} WHERE {} = ANY(%s)").format(sql.Identifier(table_choice), sql.Identifier(pk_col)), (to_delete,))
                            conn.commit()
                            st.success(f"✅ Deleted {len(to_delete)} row(s).")
                            st.cache_data.clear()
                            st.session_state[version_key] += 1
                            st.rerun()
                        except Exception as e:
                            conn.rollback()
                            st.error(f"Delete failed: {e}")

        # --- Bulk Upload ---
        st.markdown("---")
        st.subheader("📤 Bulk Upload via CSV")
        uploaded = st.file_uploader("Choose a CSV file", type=["csv"], key=f"uploader_{table_choice}")
        if uploaded is not None:
            try:
                upload_df = pd.read_csv(uploaded)
                st.dataframe(upload_df.head(20), use_container_width=True)
                extra_cols = set(upload_df.columns) - set(df.columns)
                if extra_cols:
                    st.error(f"❌ Columns not in table: {sorted(extra_cols)}")
                else:
                    if st.button(f"Insert {len(upload_df)} row(s)", type="primary", key=f"bulk_ins_{table_choice}"):
                        try:
                            clean_upload = upload_df.where(pd.notnull(upload_df), None)
                            cols = list(clean_upload.columns)
                            vals = list(clean_upload.itertuples(index=False, name=None))
                            q = sql.SQL("INSERT INTO {} ({}) VALUES %s").format(sql.Identifier(table_choice), sql.SQL(", ").join(sql.Identifier(c) for c in cols))
                            with conn.cursor() as cur: execute_values(cur, q.as_string(conn), vals)
                            conn.commit()
                            st.success(f"✅ Inserted {len(upload_df)} row(s).")
                            st.cache_data.clear()
                            st.session_state[version_key] += 1
                            st.rerun()
                        except Exception as e:
                            conn.rollback()
                            st.error(f"Bulk insert failed: {e}")
            except Exception as e:
                st.error(f"Could not read CSV: {e}")

    finally:
        conn.close()

# ==============================================================================
# MAIN ROUTER
# ==============================================================================
if st.session_state.app_mode == "home":
    render_home()
elif st.session_state.app_mode == "user":
    render_user_panel()
elif st.session_state.app_mode == "admin":
    render_admin_panel()