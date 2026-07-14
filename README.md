# 💳 Smart Payment Routing & Instant Settlement Engine

A synthetic-data fintech systems project: an intelligent payment-gateway router paired
with a machine-learning merchant risk classifier for instant settlement decisions, plus
an interactive Streamlit dashboard.

> ⚠️ **All data is synthetically generated.** No real transaction, cardholder, or merchant
> data is used anywhere in this project.

---

## What's in this project

| File | Purpose |
|---|---|
| `Smart_Payment_Routing_Engine.ipynb` | **Run this in Google Colab.** End-to-end notebook: generates the data, builds the routing engine, trains the risk model, shows charts and results inline. |
| `Project_Report.pdf` | Written report with methodology, results tables, and charts — the "read this to understand the project" deliverable. |
| `01_generate_data.py` | Standalone script — synthetic transaction dataset generator. |
| `02_routing_engine.py` | Standalone script — the intelligent routing engine + baseline comparison. |
| `03_risk_classifier.py` | Standalone script — merchant feature engineering + Random Forest risk model. |
| `04_dashboard.py` | Streamlit dashboard (run locally, not in Colab directly). |
| `gen_charts.py` | Regenerates all chart PNGs used in the PDF report. |
| `charts/` | Chart images used in the report. |
| `transactions.csv`, `routed_transactions.csv`, `merchant_risk_scores.csv` | Generated data artifacts (created when you run the scripts). |

---

## Quickest way to explore: Google Colab

1. Upload `Smart_Payment_Routing_Engine.ipynb` to [Google Colab](https://colab.research.google.com) (File → Upload notebook), or open it from Drive.
2. Runtime → **Run all**. Everything — data generation, routing engine, risk model, charts — runs top to bottom with no setup required.
3. Read `Project_Report.pdf` alongside it for the narrative write-up of what the results mean.

---

## Running the Streamlit dashboard locally

Streamlit apps are long-running web servers, not notebook cells, so run this one outside Colab (or via a Colab tunnel — see the note at the bottom of the notebook):

```bash
pip install pandas numpy scikit-learn streamlit plotly
python 01_generate_data.py        # creates transactions.csv
streamlit run 04_dashboard.py
```

This opens a browser tab with:
- **KPI cards** — fees saved, success-rate lift, avg latency, instant-settlement-eligible merchant count
- **Fees & success-rate bar charts** — engine vs. naive 50/50 baseline
- **Routing split pie chart** and **hourly latency line chart**
- A **searchable, filterable merchant table** showing every merchant's predicted risk and settlement eligibility

---

## How the routing engine works

Every transaction is scored independently for Gateway A and Gateway B:

```
score = 0.60 × cost_score + 0.40 × reliability_score
reliability_score = 0.75 × success_probability_score + 0.25 × latency_score
```

All sub-scores are min-max normalized to `[0, 1]` so fee %, success probability, and
latency are directly comparable before weighting. The transaction routes to whichever
gateway scores higher **under that hour's live conditions** — Gateway A is cheaper on
average but degrades during peak hours (12–15h, 18–22h); Gateway B is stable but
slightly pricier. This is compared against a naive baseline that randomly splits traffic
50/50 regardless of conditions.

**Headline result** (12,000 simulated transactions, $812,751.52 total volume):

| Metric | 50/50 Baseline | Intelligent Engine | Change |
|---|---|---|---|
| Total fees | $14,089.37 | $13,841.69 | **−$247.68 (−1.76%)** |
| Success rate | 96.89% | 98.44% | **+1.55 pp** |
| Avg latency | 235.2 ms | 164.8 ms | **−30%** |

Cost and reliability improve **together** here, because the engine specifically avoids
Gateway A only when peak-hour congestion makes it a bad deal on both axes — it isn't a
strict trade-off, it's smarter routing.

---

## How the risk classifier works

Since real chargeback history isn't available in a synthetic project, per-merchant
features (transaction count, avg ticket size, volume instability, a synthetic chargeback
rate, large-ticket flag, gateway success rates) are engineered from the transaction log,
and a risk label is constructed from a weighted, noisy combination of those same signals
— giving a Random Forest classifier genuine, learnable structure.

- **Model:** Random Forest (300 trees, max depth 6, class-balanced), 75/25 train/test split
- **Performance:** ROC-AUC **0.943**, accuracy 89.5%, precision 0.875 / recall 0.700 on the high-risk class
- **Business rule:** predicted risk probability **< 0.35** → *"Eligible for Instant Settlement"*
- **Result:** 105 of 150 merchants (70%) qualify

---

## Regenerating everything from scratch

```bash
pip install pandas numpy scikit-learn matplotlib streamlit plotly reportlab
python 01_generate_data.py       # -> transactions.csv
python 02_routing_engine.py      # -> routed_transactions.csv, prints comparison
python 03_risk_classifier.py     # -> merchant_risk_scores.csv, prints model metrics
python gen_charts.py             # -> charts/*.png
python build_report.py           # -> Project_Report.pdf
streamlit run 04_dashboard.py    # interactive dashboard
```

---

## Skills this project demonstrates

**Technical:** Python (Pandas, NumPy, Scikit-Learn), feature engineering, classification
model evaluation (ROC-AUC, precision/recall, confusion matrices), weighted multi-criteria
scoring, Streamlit dashboarding, Matplotlib/Plotly visualization.

**Domain:** payment gateway economics (interchange fees, latency/success trade-offs),
merchant acquiring and settlement cycles (T+1/T+2 vs. instant settlement), chargeback and
fraud risk underwriting, and dynamic trade-off optimization — e.g., *is a 0.3pp lower fee
worth a 2pp higher decline rate?* An example rolling 30-day chargeback-rate SQL query is
included in the PDF report's appendix to show how this would connect to a real production
database.
