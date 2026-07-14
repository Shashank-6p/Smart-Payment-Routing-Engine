"""
STEP 2: Intelligent Payment Routing Engine
-------------------------------------------
For every transaction, scores Gateway A vs Gateway B on a weighted blend of:
   - Cost (fee %)              weight = 0.60
   - Reliability (success prob + latency) weight = 0.40
and routes to the higher-scoring gateway.

Also simulates a naive 50/50 baseline router for comparison.
"""

import numpy as np
import pandas as pd

COST_WEIGHT = 0.60
RELIABILITY_WEIGHT = 0.40

# Reliability itself is a blend of success probability and latency
SUCCESS_SUBWEIGHT = 0.75
LATENCY_SUBWEIGHT = 0.25


def normalize(series, lower_is_better=False):
    """Min-max normalize a pandas Series to a 0-1 'goodness' score."""
    lo, hi = series.min(), series.max()
    if hi == lo:
        return pd.Series(1.0, index=series.index)
    scaled = (series - lo) / (hi - lo)
    return 1 - scaled if lower_is_better else scaled


def compute_routing_scores(df: pd.DataFrame) -> pd.DataFrame:
    """Adds Gateway_A_Score / Gateway_B_Score / Chosen_Gateway columns."""
    df = df.copy()

    # --- Cost sub-score: cheaper fee -> higher score ---
    cost_a = normalize(df["Gateway_A_Fee_pct"], lower_is_better=True)
    cost_b = normalize(df["Gateway_B_Fee_pct"], lower_is_better=True)

    # --- Reliability sub-score: higher success prob, lower latency -> higher score ---
    succ_a = normalize(df["Gateway_A_Success_Prob"], lower_is_better=False)
    succ_b = normalize(df["Gateway_B_Success_Prob"], lower_is_better=False)
    lat_a = normalize(df["Gateway_A_Latency_ms"], lower_is_better=True)
    lat_b = normalize(df["Gateway_B_Latency_ms"], lower_is_better=True)

    reliability_a = SUCCESS_SUBWEIGHT * succ_a + LATENCY_SUBWEIGHT * lat_a
    reliability_b = SUCCESS_SUBWEIGHT * succ_b + LATENCY_SUBWEIGHT * lat_b

    df["Gateway_A_Score"] = COST_WEIGHT * cost_a + RELIABILITY_WEIGHT * reliability_a
    df["Gateway_B_Score"] = COST_WEIGHT * cost_b + RELIABILITY_WEIGHT * reliability_b

    df["Chosen_Gateway"] = np.where(df["Gateway_A_Score"] >= df["Gateway_B_Score"], "A", "B")
    return df


def simulate_outcome(df: pd.DataFrame, gateway_col_prefix="Chosen_Gateway") -> pd.DataFrame:
    """Given a chosen gateway per row, compute realized fee, latency and success."""
    df = df.copy()
    chosen = df[gateway_col_prefix]

    df["Routed_Fee_pct"] = np.where(chosen == "A", df["Gateway_A_Fee_pct"], df["Gateway_B_Fee_pct"])
    df["Routed_Fee_Amount"] = df["Amount"] * df["Routed_Fee_pct"] / 100.0
    df["Routed_Latency_ms"] = np.where(chosen == "A", df["Gateway_A_Latency_ms"], df["Gateway_B_Latency_ms"])
    df["Routed_Success"] = np.where(chosen == "A", df["Gateway_A_Would_Succeed"], df["Gateway_B_Would_Succeed"])
    return df


def run_baseline_5050(df: pd.DataFrame, seed=7) -> pd.DataFrame:
    """Naive baseline: split traffic 50/50 regardless of conditions."""
    rng = np.random.default_rng(seed)
    df = df.copy()
    df["Chosen_Gateway_Baseline"] = np.where(rng.random(len(df)) < 0.5, "A", "B")
    df = simulate_outcome(df.assign(Chosen_Gateway=df["Chosen_Gateway_Baseline"]))
    df = df.rename(columns={
        "Routed_Fee_pct": "Baseline_Fee_pct",
        "Routed_Fee_Amount": "Baseline_Fee_Amount",
        "Routed_Latency_ms": "Baseline_Latency_ms",
        "Routed_Success": "Baseline_Success",
    })
    return df


def summarize_comparison(routed_df: pd.DataFrame, baseline_df: pd.DataFrame) -> dict:
    total_amount = routed_df["Amount"].sum()

    engine_fees = routed_df["Routed_Fee_Amount"].sum()
    baseline_fees = baseline_df["Baseline_Fee_Amount"].sum()

    engine_success_rate = routed_df["Routed_Success"].mean()
    baseline_success_rate = baseline_df["Baseline_Success"].mean()

    engine_avg_latency = routed_df["Routed_Latency_ms"].mean()
    baseline_avg_latency = baseline_df["Baseline_Latency_ms"].mean()

    return {
        "total_transaction_volume": total_amount,
        "engine_total_fees": engine_fees,
        "baseline_total_fees": baseline_fees,
        "fees_saved": baseline_fees - engine_fees,
        "fees_saved_pct": (baseline_fees - engine_fees) / baseline_fees * 100,
        "engine_success_rate": engine_success_rate,
        "baseline_success_rate": baseline_success_rate,
        "success_rate_improvement_pp": (engine_success_rate - baseline_success_rate) * 100,
        "engine_avg_latency_ms": engine_avg_latency,
        "baseline_avg_latency_ms": baseline_avg_latency,
        "engine_pct_routed_to_A": (routed_df["Chosen_Gateway"] == "A").mean() * 100,
        "engine_pct_routed_to_B": (routed_df["Chosen_Gateway"] == "B").mean() * 100,
    }


if __name__ == "__main__":
    df = pd.read_csv("transactions.csv")

    scored = compute_routing_scores(df)
    routed = simulate_outcome(scored, "Chosen_Gateway")
    baseline = run_baseline_5050(df)

    summary = summarize_comparison(routed, baseline)

    print("=" * 60)
    print("ROUTING ENGINE vs 50/50 BASELINE — RESULTS")
    print("=" * 60)
    print(f"Total transaction volume:       ${summary['total_transaction_volume']:,.2f}")
    print(f"Engine total fees:               ${summary['engine_total_fees']:,.2f}")
    print(f"Baseline total fees:             ${summary['baseline_total_fees']:,.2f}")
    print(f"Fees saved:                      ${summary['fees_saved']:,.2f}  ({summary['fees_saved_pct']:.2f}%)")
    print(f"Engine success rate:             {summary['engine_success_rate']*100:.2f}%")
    print(f"Baseline success rate:           {summary['baseline_success_rate']*100:.2f}%")
    print(f"Success rate improvement:        {summary['success_rate_improvement_pp']:.2f} pp")
    print(f"Engine avg latency:              {summary['engine_avg_latency_ms']:.1f} ms")
    print(f"Baseline avg latency:            {summary['baseline_avg_latency_ms']:.1f} ms")
    print(f"% routed to Gateway A:           {summary['engine_pct_routed_to_A']:.1f}%")
    print(f"% routed to Gateway B:           {summary['engine_pct_routed_to_B']:.1f}%")

    routed.to_csv("routed_transactions.csv", index=False)
    print("\nSaved -> routed_transactions.csv")
