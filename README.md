# Value-Weighted Proactive Churn Retention for Telecom Company A

**GCI World 2026 September — Final Assignment**  
*The University of Tokyo — Matsuo-Iwasawa Lab (Global Consumer Intelligence)*

An end-to-end, leakage-free data science and business strategy Proof of Concept (PoC) that shifts a telecom operator from reactive, uniform retention discounts to **value-weighted proactive churn intervention** ranked by expected revenue loss (`P(churn) × CLV_12m`) and driven by SHAP root-cause playbooks.

---

## Executive Summary

| Metric | Value |
| :--- | :--- |
| **Customer Base Analyzed** | 100,000 customers (`Client.csv` + `Record.csv`, 100 raw features) |
| **Baseline Churn Rate** | 49.56% |
| **Annualized Revenue at Risk** | **$34.45M** ($2.87M / month) |
| **Best Predictive Model** | Weighted Ensemble (`40% LightGBM + 40% CatBoost + 20% XGBoost`) |
| **Holdout ROC-AUC / PR-AUC** | **0.7063** / **0.6997** (Top-20% Precision: **75.7%**, Lift: **1.53×**) |
| **Recommended Strategy** | Proposal 3 — Value-Weighted ML + Tailored Playbooks (Top 15%, 15,000 customers) |
| **Projected 12-Month Net Profit** | **$1.01M** (**199.0% ROI**) vs. -$206.8K (-9.0% ROI) for rule-based mass retention |

---

## Methodology (Issue-Driven Framework)

1. **Background & Data Quality Audit:** Merged `Client.csv` and `Record.csv` on `Customer_ID`, audited 43 columns with missing values, and cleaned impossible negative values (`eqpdays < 0`, etc.).
2. **Exploratory Data Analysis & Hypothesis Verification:** Quantified revenue concentration (top 25% of customers generate 48.5% of revenue) and statistically validated 4 behavioral churn drivers (`eqpdays`, `change_mou`, `custcare_Mean`, `ovrrev_Mean`) via Welch's t-test and Mann-Whitney U tests (`p < 1e-10`).
3. **Core Problem Selection:** Quantitatively compared 4 candidate business issues and selected **Silent Churn among High-Value Customers driven by Aging Handsets & Usage Decline** ($1.85M/month revenue lost, 41,100 customers, $89.28 avg ARPU).
4. **Unsupervised Segmentation:** Applied K-Means clustering on revenue, usage, equipment age, overage charges, and tenure to profile customer tiers.
5. **Feature Engineering & Leakage-Free Modeling:** Engineered 18 domain features (`mou_change_pct`, `mou_recent_vs_life`, `mrc_to_rev_ratio`, `eqp_tenure_ratio`, `completion_rate`, etc.) and evaluated 6 models using 5-Fold Stratified Cross-Validation and an untouched 20% holdout test set.
6. **Explainability (TreeSHAP):** Identified top individual churn drivers (`eqpdays`, `mou_change_pct`, `months`, `mou_recent_vs_life`, `hnd_price`) to route each at-risk customer to the right retention playbook.
7. **Financial Simulation & Sensitivity Analysis:** Compared 3 business proposals, swept targeting depth (`Top 5%` to `Top 50%`), and stress-tested ROI across conservative (~10%), base (~20%), and optimistic (~30%) save-rate scenarios.

---

## Model Benchmark (20% Holdout Test Set)

| Model | 5-Fold CV AUC | Test ROC-AUC | Test PR-AUC | F1-Score | Top-20% Precision | Top-20% Lift |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression (Baseline) | 0.6379 | 0.6375 | 0.6179 | 0.5913 | 66.1% | 1.33× |
| Random Forest | 0.6847 | 0.6867 | 0.6746 | 0.6341 | 72.1% | 1.45× |
| CatBoost | 0.7036 | 0.7030 | 0.6964 | 0.6441 | 75.1% | 1.52× |
| XGBoost | 0.7042 | 0.7035 | 0.6957 | 0.6410 | 75.0% | 1.51× |
| LightGBM (Tuned) | 0.7058 | 0.7043 | 0.6977 | 0.6441 | 75.0% | 1.51× |
| **Ensemble (LGB + CB + XGB)** | **0.7075** | **0.7063** | **0.6997** | **0.6456** | **75.7%** | **1.53×** |

---

## Business Impact & ROI Comparison

| Proposal | Target Scope | Avg ARPU | Program Cost | Saved Customers | 12m Net Profit | ROI |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **1. Rule-Based Mass Retention** | ~65% (65,745) | $56.88 | $2.30M | 5,177 | -$206.8K | -9.0% |
| **2. ML Risk-Only Targeting** | Top 20% Risk (20,000) | $55.77 | $1.00M | 3,029 | +$202.8K | +20.3% |
| **3. Value-Weighted ML + Playbooks** | **Top 15% Risk × Value (15,000)** | **$128.07** | **$509.6K** | **1,747** | **+$1.01M** | **+199.0%** |

*Sensitivity Analysis for Proposal 3:* Even under a conservative save rate (50% of base case, ~10%), the program remains profitable with **+$252.1K net profit (49.5% ROI)**; in the optimistic case (~30%), net profit reaches **+$1.78M (348.4% ROI)**.

---

## Repository Structure

```text
.
├── edujmr17.ipynb              # Main self-contained analysis & modeling notebook
├── edujmr17.pdf                # Final executive presentation slides (PDF)
├── data/
│   └── telecom/
│       ├── Client.csv          # Customer demographics & account attributes (18 MB)
│       └── Record.csv          # Usage, billing, network quality & churn target (29 MB)
├── outputs/
│   ├── slides.html             # HTML source of the presentation slides
│   ├── eda_summary.json        # Key EDA metrics & statistical test results
│   ├── model_results.json      # Model benchmarks, SHAP importances & risk deciles
│   ├── roi_results.json        # Proposal comparisons, playbooks & sensitivity sweep
│   ├── test_predictions.csv    # Holdout set risk scores
│   └── references_omnicampus.txt
├── scripts/                    # Modular pipeline scripts used during development
├── requirements.txt
└── README.md
```

---

## How to Run

1. **Clone the repository** and create a Python virtual environment:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```
2. **Open the main notebook:**
   ```bash
   jupyter notebook edujmr17.ipynb
   ```
3. **View the presentation slides:** Open [`edujmr17.pdf`](edujmr17.pdf) directly on GitHub or locally.
