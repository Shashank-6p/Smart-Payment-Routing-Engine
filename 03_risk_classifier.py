"""
STEP 3: Instant Settlement Risk Classifier
--------------------------------------------
1. Feature-engineer per-merchant behavioral metrics from the transaction log.
2. Synthesize a realistic "high risk day" label (since we don't have real
   chargeback data) driven by the engineered features plus noise, so the
   classifier has genuine signal to learn from.
3. Train a Random Forest classifier to predict merchant risk.
4. Apply a business rule: predicted risk probability below a threshold
   -> "Eligible for Instant Settlement".
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix

RISK_THRESHOLD = 0.35  # predicted P(high risk) below this -> instant settlement eligible


def build_merchant_features(df: pd.DataFrame, seed=99) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    grouped = df.groupby("Merchant_ID").agg(
        txn_count=("Amount", "count"),
        avg_txn_amount=("Amount", "mean"),
        std_txn_amount=("Amount", "std"),
        total_volume=("Amount", "sum"),
        avg_latency_a=("Gateway_A_Latency_ms", "mean"),
        success_rate_a=("Gateway_A_Would_Succeed", "mean"),
        success_rate_b=("Gateway_B_Would_Succeed", "mean"),
    ).reset_index()

    grouped["std_txn_amount"] = grouped["std_txn_amount"].fillna(0)

    # Daily volume stability proxy: coefficient of variation of txn amount (lower = more stable)
    grouped["volume_stability_cv"] = grouped["std_txn_amount"] / grouped["avg_txn_amount"].replace(0, np.nan)
    grouped["volume_stability_cv"] = grouped["volume_stability_cv"].fillna(0)

    # Synthetic chargeback rate: correlated with volatility + a random merchant-specific
    # "quality" factor, floored at 0. This stands in for real chargeback history.
    merchant_quality = rng.beta(2, 5, size=len(grouped))  # skewed toward lower risk
    grouped["chargeback_rate"] = np.clip(
        0.002
        + 0.03 * grouped["volume_stability_cv"].clip(0, 3) / 3
        + 0.05 * merchant_quality
        + rng.normal(0, 0.004, size=len(grouped)),
        0, 0.20
    )

    # Average transaction size as a risk factor (very large avg tickets => more scrutiny)
    grouped["large_ticket_flag"] = (grouped["avg_txn_amount"] > grouped["avg_txn_amount"].quantile(0.85)).astype(int)

    # ---- Label: "high risk day" indicator ----
    # A merchant is labeled high-risk if a weighted combination of chargeback rate,
    # volume instability, and low transaction count (thin history) crosses a
    # noisy threshold. This gives the model real, learnable signal.
    risk_score = (
        4.0 * grouped["chargeback_rate"]
        + 0.8 * (grouped["volume_stability_cv"].clip(0, 3) / 3)
        + 0.5 * grouped["large_ticket_flag"]
        + 0.6 * (1 / np.log1p(grouped["txn_count"]))
        + rng.normal(0, 0.15, size=len(grouped))
    )
    threshold = np.quantile(risk_score, 0.75)  # top 25% => high risk label
    grouped["high_risk_label"] = (risk_score > threshold).astype(int)

    return grouped


def train_risk_model(features: pd.DataFrame):
    feature_cols = [
        "txn_count", "avg_txn_amount", "volume_stability_cv",
        "chargeback_rate", "large_ticket_flag",
        "success_rate_a", "success_rate_b",
    ]
    X = features[feature_cols]
    y = features["high_risk_label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    model = RandomForestClassifier(
        n_estimators=300, max_depth=6, min_samples_leaf=3,
        class_weight="balanced", random_state=42
    )
    model.fit(X_train, y_train)

    y_proba_test = model.predict_proba(X_test)[:, 1]
    y_pred_test = (y_proba_test >= 0.5).astype(int)

    report = classification_report(y_test, y_pred_test, output_dict=True)
    auc = roc_auc_score(y_test, y_proba_test)
    cm = confusion_matrix(y_test, y_pred_test)

    importances = pd.Series(model.feature_importances_, index=feature_cols).sort_values(ascending=False)

    # Score ALL merchants (full dataset) for the eligibility flag
    features = features.copy()
    features["Predicted_Risk_Proba"] = model.predict_proba(X)[:, 1]
    features["Instant_Settlement_Eligible"] = features["Predicted_Risk_Proba"] < RISK_THRESHOLD

    return model, features, {
        "auc": auc,
        "report": report,
        "confusion_matrix": cm.tolist(),
        "feature_importances": importances,
    }


if __name__ == "__main__":
    df = pd.read_csv("transactions.csv")
    features = build_merchant_features(df)
    model, scored_merchants, metrics = train_risk_model(features)

    print("=" * 60)
    print("INSTANT SETTLEMENT RISK CLASSIFIER — RESULTS")
    print("=" * 60)
    print(f"Test ROC-AUC: {metrics['auc']:.3f}")
    print(f"Test Accuracy: {metrics['report']['accuracy']:.3f}")
    print(f"Test Precision (high-risk class): {metrics['report']['1']['precision']:.3f}")
    print(f"Test Recall (high-risk class):    {metrics['report']['1']['recall']:.3f}")
    print("\nFeature importances:")
    print(metrics["feature_importances"])
    print("\nConfusion matrix [[TN, FP],[FN, TP]]:")
    print(metrics["confusion_matrix"])

    eligible_count = scored_merchants["Instant_Settlement_Eligible"].sum()
    total_merchants = len(scored_merchants)
    print(f"\nMerchants eligible for Instant Settlement: {eligible_count} / {total_merchants} "
          f"({eligible_count/total_merchants*100:.1f}%)")

    scored_merchants.sort_values("Predicted_Risk_Proba").to_csv("merchant_risk_scores.csv", index=False)
    print("Saved -> merchant_risk_scores.csv")
