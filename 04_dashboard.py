"""
STEP 4: Merchant Analytics Dashboard (Streamlit)
--------------------------------------------------
Run with:  streamlit run 04_dashboard.py

Displays:
  1. Fees saved by the intelligent routing engine vs a naive 50/50 baseline
  2. Reduction in transaction failure rate
  3. List of merchants eligible for Instant Settlement (ML risk classifier)

If the underlying CSVs don't exist yet, the dashboard generates them on
the fly so it also works as a standalone one-file demo.
"""

import os
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

from importlib import import_module

st.set_page_config(page_title="Smart Payment Routing & Settlement Dashboard",
                    layout="wide", page_icon="💳")


@st.cache_data
def load_or_build_data():
    gen = import_module("01_generate_data".replace("-", "_")) if False else None
    # direct imports (files are numeric-prefixed, so import via exec instead)
    import importlib.util

    def _load(path, name):
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    base = os.path.dirname(os.path.abspath(__file__))
    gen_mod = _load(os.path.join(base, "01_generate_data.py"), "gen_mod")
    route_mod = _load(os.path.join(base, "02_routing_engine.py"), "route_mod")
    risk_mod = _load(os.path.join(base, "03_risk_classifier.py"), "risk_mod")

    txn_path = os.path.join(base, "transactions.csv")
    if os.path.exists(txn_path):
        df = pd.read_csv(txn_path)
    else:
        df = gen_mod.generate_dataset()

    scored = route_mod.compute_routing_scores(df)
    routed = route_mod.simulate_outcome(scored, "Chosen_Gateway")
    baseline = route_mod.run_baseline_5050(df)
    summary = route_mod.summarize_comparison(routed, baseline)

    features = risk_mod.build_merchant_features(df)
    _, scored_merchants, metrics = risk_mod.train_risk_model(features)

    return df, routed, baseline, summary, scored_merchants, metrics


df, routed, baseline, summary, merchants, metrics = load_or_build_data()

# ---------------------------------------------------------------- HEADER ---
st.title("💳 Smart Payment Routing & Instant Settlement Dashboard")
st.caption("Synthetic data — no real financial or merchant information is used.")

# ---------------------------------------------------------------- KPI ROW ---
k1, k2, k3, k4 = st.columns(4)
k1.metric("Fees Saved", f"${summary['fees_saved']:,.2f}", f"{summary['fees_saved_pct']:.2f}%")
k2.metric("Success Rate (Engine)", f"{summary['engine_success_rate']*100:.2f}%",
          f"{summary['success_rate_improvement_pp']:.2f} pp vs baseline")
k3.metric("Avg Latency (Engine)", f"{summary['engine_avg_latency_ms']:.0f} ms",
          f"{summary['engine_avg_latency_ms'] - summary['baseline_avg_latency_ms']:.0f} ms vs baseline",
          delta_color="inverse")
k4.metric("Instant Settlement Eligible",
          f"{int(merchants['Instant_Settlement_Eligible'].sum())} / {len(merchants)}",
          f"{merchants['Instant_Settlement_Eligible'].mean()*100:.1f}%")

st.divider()

# ------------------------------------------------------------- CHARTS ROW ---
c1, c2 = st.columns(2)

with c1:
    st.subheader("💰 Total Fees: Engine vs Baseline")
    fee_df = pd.DataFrame({
        "Router": ["Intelligent Engine", "50/50 Baseline"],
        "Total Fees ($)": [summary["engine_total_fees"], summary["baseline_total_fees"]],
    })
    fig = px.bar(fee_df, x="Router", y="Total Fees ($)", color="Router",
                 color_discrete_sequence=["#2E7D32", "#C62828"], text_auto=".2f")
    fig.update_layout(showlegend=False)
    st.plotly_chart(fig, use_container_width=True)

with c2:
    st.subheader("✅ Transaction Success Rate")
    succ_df = pd.DataFrame({
        "Router": ["Intelligent Engine", "50/50 Baseline"],
        "Success Rate (%)": [summary["engine_success_rate"] * 100, summary["baseline_success_rate"] * 100],
    })
    fig2 = px.bar(succ_df, x="Router", y="Success Rate (%)", color="Router",
                  color_discrete_sequence=["#2E7D32", "#C62828"], text_auto=".2f")
    fig2.update_yaxes(range=[90, 100])
    fig2.update_layout(showlegend=False)
    st.plotly_chart(fig2, use_container_width=True)

c3, c4 = st.columns(2)

with c3:
    st.subheader("🔀 Routing Split (Gateway A vs B)")
    split_df = pd.DataFrame({
        "Gateway": ["Gateway A (cheap/variable)", "Gateway B (stable/pricier)"],
        "Share (%)": [summary["engine_pct_routed_to_A"], summary["engine_pct_routed_to_B"]],
    })
    fig3 = px.pie(split_df, names="Gateway", values="Share (%)", hole=0.45,
                  color_discrete_sequence=["#1565C0", "#F9A825"])
    st.plotly_chart(fig3, use_container_width=True)

with c4:
    st.subheader("⏱️ Latency by Hour: Gateway A vs B")
    hourly = df.groupby("Hour")[["Gateway_A_Latency_ms", "Gateway_B_Latency_ms"]].mean().reset_index()
    fig4 = go.Figure()
    fig4.add_trace(go.Scatter(x=hourly["Hour"], y=hourly["Gateway_A_Latency_ms"],
                               name="Gateway A", line=dict(color="#1565C0")))
    fig4.add_trace(go.Scatter(x=hourly["Hour"], y=hourly["Gateway_B_Latency_ms"],
                               name="Gateway B", line=dict(color="#F9A825")))
    fig4.update_layout(xaxis_title="Hour of Day", yaxis_title="Avg Latency (ms)")
    st.plotly_chart(fig4, use_container_width=True)

st.divider()

# ------------------------------------------------------- MERCHANT TABLE ---
st.subheader("🏦 Instant Settlement Eligibility — Merchant List")

col_filter, col_search = st.columns([1, 2])
with col_filter:
    show_only_eligible = st.checkbox("Show only eligible merchants", value=True)
with col_search:
    search = st.text_input("Search Merchant ID", "")

display = merchants.copy()
if show_only_eligible:
    display = display[display["Instant_Settlement_Eligible"]]
if search:
    display = display[display["Merchant_ID"].str.contains(search, case=False)]

display = display[[
    "Merchant_ID", "txn_count", "avg_txn_amount", "chargeback_rate",
    "volume_stability_cv", "Predicted_Risk_Proba", "Instant_Settlement_Eligible"
]].sort_values("Predicted_Risk_Proba").rename(columns={
    "txn_count": "Transactions",
    "avg_txn_amount": "Avg Txn ($)",
    "chargeback_rate": "Chargeback Rate",
    "volume_stability_cv": "Volume Instability (CV)",
    "Predicted_Risk_Proba": "Predicted Risk",
    "Instant_Settlement_Eligible": "Eligible?",
})

st.dataframe(display, use_container_width=True, height=420)

st.caption(
    f"Model ROC-AUC: {metrics['auc']:.3f} · "
    f"Risk threshold for eligibility: predicted risk < 0.35 · "
    f"{int(merchants['Instant_Settlement_Eligible'].sum())} of {len(merchants)} merchants qualify."
)

st.divider()
st.markdown(
    "**Methodology note:** All transaction and merchant data on this dashboard is "
    "synthetically generated for demonstration purposes. Gateway A is programmed to be "
    "cheaper but to degrade during peak hours (12–15h, 18–22h); Gateway B is stable but "
    "slightly pricier. The routing engine blends cost (60%) and reliability (40%, itself "
    "75% success-probability / 25% latency) into a per-transaction score."
)
