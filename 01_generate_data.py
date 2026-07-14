"""
STEP 1: Synthetic Payment Transaction Dataset Generator
--------------------------------------------------------
Generates a realistic synthetic dataset of card transactions with two
competing payment gateways (A and B) that have different, time-of-day
dependent cost/reliability trade-offs:

  Gateway A -> cheaper fees, but degrades (higher latency, more declines)
               during peak traffic hours (12-14h and 18-21h).
  Gateway B -> flat, slightly higher fee, very stable latency/success
               rate regardless of the hour.

No real financial data is used anywhere in this project.
"""

import numpy as np
import pandas as pd

np.random.seed(42)

N_ROWS = 12000
MERCHANT_COUNT = 150

CARD_NETWORKS = ["Visa", "Mastercard", "AmEx"]
CARD_NETWORK_WEIGHTS = [0.52, 0.38, 0.10]

PEAK_HOURS = set(list(range(12, 15)) + list(range(18, 22)))


def generate_dataset(n_rows=N_ROWS, seed=42):
    rng = np.random.default_rng(seed)

    transaction_id = np.array([f"TXN{100000 + i}" for i in range(n_rows)])
    merchant_id = rng.integers(1, MERCHANT_COUNT + 1, size=n_rows)
    merchant_id = np.array([f"MERCH_{m:04d}" for m in merchant_id])

    # Transaction amount: log-normal, realistic skew (many small, few large)
    amount = np.round(rng.lognormal(mean=3.6, sigma=1.1, size=n_rows), 2)
    amount = np.clip(amount, 1.0, 5000.0)

    card_network = rng.choice(CARD_NETWORKS, size=n_rows, p=CARD_NETWORK_WEIGHTS)

    # Timestamp / hour of day (uniform across 24h, weighted slightly toward business hours)
    hour = rng.choice(
        range(24), size=n_rows,
        p=_hour_weights()
    )
    is_peak = np.array([h in PEAK_HOURS for h in hour])

    # ---- Gateway A: cheap, but degrades during peak hours ----
    gw_a_fee = rng.normal(1.55, 0.08, size=n_rows)               # ~1.55% base fee
    gw_a_fee = np.clip(gw_a_fee, 1.1, 2.0)

    gw_a_latency_base = rng.normal(180, 25, size=n_rows)          # ~180ms normally
    gw_a_latency_peak_penalty = np.where(is_peak, rng.normal(420, 90, size=n_rows), 0)
    gw_a_latency = np.clip(gw_a_latency_base + gw_a_latency_peak_penalty, 60, None)

    # success probability drops in peak hours (congestion / timeouts)
    gw_a_success_prob = np.where(is_peak, 0.90, 0.985)
    gw_a_success_prob -= rng.normal(0, 0.01, size=n_rows).clip(0, 0.02)  # small noise
    gw_a_success_prob = np.clip(gw_a_success_prob, 0.80, 0.995)

    # ---- Gateway B: stable, slightly pricier ----
    gw_b_fee = rng.normal(1.85, 0.05, size=n_rows)                # ~1.85% base fee
    gw_b_fee = np.clip(gw_b_fee, 1.6, 2.2)

    gw_b_latency = np.clip(rng.normal(140, 15, size=n_rows), 60, None)  # stable
    gw_b_success_prob = np.clip(rng.normal(0.985, 0.004, size=n_rows), 0.96, 0.997)

    # AmEx has a slightly higher intrinsic fee surcharge on both gateways
    amex_mask = card_network == "AmEx"
    gw_a_fee = np.where(amex_mask, gw_a_fee + 0.35, gw_a_fee)
    gw_b_fee = np.where(amex_mask, gw_b_fee + 0.35, gw_b_fee)

    df = pd.DataFrame({
        "Transaction_ID": transaction_id,
        "Merchant_ID": merchant_id,
        "Hour": hour,
        "Is_Peak_Hour": is_peak,
        "Amount": amount,
        "Card_Network": card_network,
        "Gateway_A_Fee_pct": np.round(gw_a_fee, 3),
        "Gateway_B_Fee_pct": np.round(gw_b_fee, 3),
        "Gateway_A_Latency_ms": np.round(gw_a_latency, 1),
        "Gateway_B_Latency_ms": np.round(gw_b_latency, 1),
        "Gateway_A_Success_Prob": np.round(gw_a_success_prob, 4),
        "Gateway_B_Success_Prob": np.round(gw_b_success_prob, 4),
    })

    # Realize actual pass/fail outcomes for EACH gateway (used later to score
    # "what would have happened" under either routing choice)
    df["Gateway_A_Would_Succeed"] = (rng.random(n_rows) < df["Gateway_A_Success_Prob"]).astype(int)
    df["Gateway_B_Would_Succeed"] = (rng.random(n_rows) < df["Gateway_B_Success_Prob"]).astype(int)

    return df


def _hour_weights():
    # Slightly more transactions during business/evening hours; still full 24h coverage
    base = np.ones(24)
    business = list(range(9, 22))
    for h in business:
        base[h] = 1.8
    return base / base.sum()


if __name__ == "__main__":
    df = generate_dataset()
    df.to_csv("transactions.csv", index=False)
    print(f"Generated {len(df):,} rows -> transactions.csv")
    print(df.head())
    print("\nPeak-hour share:", df["Is_Peak_Hour"].mean().round(3))
    print("\nAvg Gateway A fee: %.3f%% | Avg Gateway B fee: %.3f%%" % (
        df["Gateway_A_Fee_pct"].mean(), df["Gateway_B_Fee_pct"].mean()))
    print("Avg Gateway A success (peak): %.3f" % df.loc[df.Is_Peak_Hour, "Gateway_A_Success_Prob"].mean())
    print("Avg Gateway A success (off-peak): %.3f" % df.loc[~df.Is_Peak_Hour, "Gateway_A_Success_Prob"].mean())
