from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(
    page_title="Intra-Day Capacity Control Tower",
    layout="wide",
)

PROC_DIR = Path("data/processed")


@st.cache_data(show_spinner=False)
def load_artifacts() -> dict[str, pd.DataFrame]:
    lanes = pd.read_parquet(PROC_DIR / "lanes_forecasts.parquet")
    lanes["ts_utc"] = pd.to_datetime(lanes["ts_utc"], utc=True)

    metrics = pd.read_parquet(PROC_DIR / "forecast_metrics.parquet")
    validated = pd.read_parquet(PROC_DIR / "validated_requests.parquet")
    validated["submitted_ts"] = pd.to_datetime(validated["submitted_ts"], utc=True)

    sim_summary = pd.read_parquet(PROC_DIR / "sim_summary.parquet")
    sim_events = pd.read_parquet(PROC_DIR / "sim_events.parquet")
    return {
        "lanes": lanes,
        "metrics": metrics,
        "validated": validated,
        "sim_summary": sim_summary,
        "sim_events": sim_events,
    }


st.title("Intra-Day Transportation Capacity Control Tower")
st.caption("GCC / UAE Middle-Mile Linehaul • Forecasting, Rule-Engine Validation & Heap Dispatch Simulation")

missing = [
    p.name
    for p in [
        PROC_DIR / "lanes_forecasts.parquet",
        PROC_DIR / "forecast_metrics.parquet",
        PROC_DIR / "validated_requests.parquet",
        PROC_DIR / "sim_summary.parquet",
        PROC_DIR / "sim_events.parquet",
    ]
    if not p.exists()
]
if missing:
    st.error(f"Missing processed artifacts in `data/processed/`: {', '.join(missing)}")
    st.stop()

data = load_artifacts()
lanes = data["lanes"]
metrics = data["metrics"]
validated = data["validated"]
sim_summary = data["sim_summary"]
sim_events = data["sim_events"]

# Sidebar filters
st.sidebar.header("Control Tower Filters")
corridors = sorted(lanes["corridor_type"].dropna().unique().tolist())
selected_corridors = st.sidebar.multiselect("Corridor Type", corridors, default=corridors)

available_lanes = sorted(
    lanes.loc[lanes["corridor_type"].isin(selected_corridors), "lane_id"].unique().tolist()
)
chronic_default = [
    l for l in ["DXB-DMM-31", "DXB-JED-16", "DXB-KWI-25", "DXB-SHJ-22"] if l in available_lanes
]
selected_lanes = st.sidebar.multiselect(
    "Lanes",
    available_lanes,
    default=chronic_default or available_lanes[:5],
)

status_opts = sorted(validated["validation_status"].dropna().unique().tolist())
selected_statuses = st.sidebar.multiselect("Validation Status", status_opts, default=status_opts)

# Top KPI row
fifo_row = sim_summary.loc[sim_summary["policy"] == "manual_fifo"].iloc[0]
batch_row = sim_summary.loc[sim_summary["policy"] == "validated_batched"].iloc[0]
ml_14d = metrics[
    (metrics["model"] == "hist_gradient_boosting") & (metrics["split"] == "last_14d")
].iloc[0]

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("14d Forecast FVA (MAE)", f"{float(ml_14d['fva_mae_vs_naive']) * 100:.2f}%", f"MAE {float(ml_14d['mae']):.3f}")
k2.metric("Hold Review Queue", f"{int((validated['validation_status'] == 'HOLD_REVIEW').sum()):,}", "3.59% of 20k")
k3.metric("Rework Rate (Batched)", f"{float(batch_row['rework_rate_pct']):.2f}%", f"{float(batch_row['rework_rate_pct']) - float(fifo_row['rework_rate_pct']):+.2f} pts")
k4.metric("Error Rate (Batched)", f"{float(batch_row['error_rate_pct']):.2f}%", f"{float(batch_row['error_rate_pct']) - float(fifo_row['error_rate_pct']):+.2f} pts")
k5.metric("Auto-Approve Bypass", f"{float(batch_row['bypass_share_pct']):.2f}%", "SLA 100.00%")

tab1, tab2, tab3 = st.tabs(["Forecast & Capacity Gaps", "Rule-Engine Triage", "Batch vs. FIFO Simulation"])

with tab1:
    st.subheader("Forecast Accuracy & FVA Benchmarks")
    st.dataframe(metrics, use_container_width=True, hide_index=True)

    lane_slice = lanes[lanes["lane_id"].isin(selected_lanes)].copy()
    if not lane_slice.empty:
        daily_gap = (
            lane_slice.groupby(["lane_id", pd.Grouper(key="ts_utc", freq="D")], as_index=False)
            .agg(gap_ml=("gap_ml", "mean"), forecast_ml=("forecast_ml", "mean"), capacity=("capacity", "mean"))
        )
        fig_gap = px.line(
            daily_gap,
            x="ts_utc",
            y="gap_ml",
            color="lane_id",
            title="Daily Mean ML Forecast-to-Capacity Gap (Positive = Deficit)",
        )
        fig_gap.add_hline(y=0, line_dash="dash")
        st.plotly_chart(fig_gap, use_container_width=True)

with tab2:
    st.subheader("Change-Request Validation Queue")
    filtered_req = validated[
        validated["lane_id"].isin(selected_lanes or validated["lane_id"].unique())
        & validated["validation_status"].isin(selected_statuses or status_opts)
    ].copy()

    c1, c2 = st.columns(2)
    status_counts = filtered_req["validation_status"].value_counts().reset_index()
    status_counts.columns = ["validation_status", "count"]
    c1.plotly_chart(
        px.bar(status_counts, x="validation_status", y="count", title="Requests by Validation Status"),
        use_container_width=True,
    )

    holds = filtered_req[filtered_req["is_flagged"]].copy()
    if not holds.empty:
        rule_counts = holds["rule_flags"].value_counts().head(10).reset_index()
        rule_counts.columns = ["rule_flags", "count"]
        c2.plotly_chart(
            px.bar(rule_counts, x="count", y="rule_flags", orientation="h", title="Top Rule Flag Combinations"),
            use_container_width=True,
        )

    st.dataframe(
        holds[["request_id", "lane_id", "requester_team", "priority", "requested_delta", "risk_score", "rule_flags"]]
        .sort_values("risk_score", ascending=False)
        .head(200),
        use_container_width=True,
        hide_index=True,
    )

with tab3:
    st.subheader("Policy Comparison: Manual FIFO vs. Validated Batched")
    st.dataframe(sim_summary, use_container_width=True, hide_index=True)

    ev_slice = sim_events[sim_events["lane_id"].isin(selected_lanes or sim_events["lane_id"].unique())].copy()
    prio_stats = (
        ev_slice.groupby(["policy", "priority"], as_index=False)
        .agg(
            median_deploy_min=("deploy_minutes", "median"),
            p95_deploy_min=("deploy_minutes", lambda s: float(np.percentile(s, 95))),
            rework_pct=("rework_flag", lambda s: float(s.mean() * 100.0)),
            error_pct=("error_flag", lambda s: float(s.mean() * 100.0)),
        )
    )
    st.plotly_chart(
        px.bar(
            prio_stats,
            x="priority",
            y="median_deploy_min",
            color="policy",
            barmode="group",
            title="Median Deploy Time (Minutes) by Priority & Policy",
        ),
        use_container_width=True,
    )

st.divider()
st.caption("Developed by Aklilu Abera")
