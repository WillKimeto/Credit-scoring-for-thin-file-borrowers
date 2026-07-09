# Alternative Credit Scoring for Thin-File Borrowers
### A Machine Learning Approach with Applications to the Kenyan Fintech Context

---

## Project Overview

This project develops a behavioral credit scoring model for thin-file 
borrowers — individuals with limited or no formal credit history. 
Using the UCI Default of Credit Card Clients dataset as a methodology 
testbed, the project demonstrates how alternative behavioral signals 
can predict credit default with meaningful accuracy, even without 
traditional bureau data.

**Best Model:** LightGBM (No class adjustment)  
**AUC-ROC:** 0.7816  
**Gini Coefficient:** 0.5631  
**Dataset:** 30,000 borrowers | 22.1% default rate

---

## Motivation — The Kenyan Context

Kenya has one of Africa's most active mobile money ecosystems, yet 
a significant portion of the adult population remains unserved or 
underserved by formal credit. Key facts:

- Over 80% of Kenyan adults use M-PESA, generating rich transaction 
  histories that traditional credit models ignore
- Kenya's Credit Reference Bureaus (Metropol, TransUnion Kenya, 
  CreditInfo) hold data on a fraction of the borrowable population
- Digital lenders (Tala, Branch, M-Shwari, KCB M-PESA) already use 
  alternative data — but model transparency remains limited
- CBK's Credit Information Sharing (CIS) regulations require lenders 
  to report to licensed CRBs, but thin-file borrowers still lack 
  scoreable history

This project demonstrates the methodology for building credit scores 
from behavioral data, directly applicable to M-PESA transaction 
histories as a bureau substitute.

---

## Mapping Features to the Kenyan Context

| Model Feature | Taiwan Dataset Source | M-PESA / Kenyan Analog |
|--------------|----------------------|------------------------|
| `MAX_PAY_STATUS` | Worst repayment delay across 6 months | Longest gap between loan due date and M-PESA repayment |
| `AVG_PAY_RATIO` | Average % of bill paid each month | Average % of Fuliza/M-Shwari balance repaid per cycle |
| `UTIL_RATIO` | Bill amount / credit limit | Outstanding Fuliza balance / approved Fuliza limit |
| `MONTHS_ANY_DELAY` | Count of months with any delay | Count of M-PESA loan cycles with late repayment |
| `TOTAL_PAID` | Total payments made over 6 months | Total M-PESA loan repayments over observation window |
| `LIMIT_BAL` | Assigned credit limit | M-Shwari/KCB loan limit (lender-assigned creditworthiness proxy) |
| `LOG_LIMIT_BAL` | Log-transformed credit limit | Log-transformed Fuliza limit |
| `BILL_TREND` | Change in outstanding balance over time | Trend in Fuliza utilization over time |

---

## What Would Be Needed in Production (Kenya)

### Data Requirements
A production version of this model for a Kenyan digital lender would 
require:

1. **M-PESA transaction data** — repayment timestamps, amounts, 
   frequency. Accessible via Safaricom API partnerships or licensed 
   data aggregators
2. **Fuliza/M-Shwari behavioral data** — utilization, repayment 
   history, limit changes over time
3. **Airtime and data purchase patterns** — proxy for income stability 
   and device ownership
4. **CRB query data** — whether the borrower has been queried before, 
   and any listed defaults (Metropol, TransUnion Kenya)

### Regulatory Considerations
- CBK Banking Circular No. 4 of 2021 governs responsible digital 
  lending practices in Kenya
- Any model used for lending decisions must comply with CBK's 
  Credit Information Sharing framework
- Adverse action notices (explaining why credit was denied) require 
  model explainability — SHAP values directly support this requirement
- The Central Bank of Kenya's Lending Regulations 2023 cap digital 
  loan interest rates, increasing the importance of accurate risk 
  differentiation

---

## Methodology

### 1. Data & Cleaning
- UCI Default of Credit Card Clients — 30,000 records, 24 features
- Resolved undocumented categorical encodings in EDUCATION and MARRIAGE
- Retained PAY status value -2 as a distinct category after confirming 
  it carries independent default rate signal

### 2. Exploratory Data Analysis
- Identified payment status columns as dominant predictors (r=0.18–0.33)
- Found delinquency cliff effect: status 2+ borrowers default at 51–69% 
  vs 13–17% for non-delinquent borrowers
- Confirmed BILL_AMT carries near-zero linear signal — payment ratios 
  are more predictive than raw amounts

### 3. Feature Engineering
- 19 engineered features created from 24 raw features
- Key additions: MAX_PAY_STATUS, AVG_PAY_RATIO, UTIL_RATIO, 
  MONTHS_ANY_DELAY, BILL_TREND, NET_UNPAID
- RECENT_DELINQUENT binary flag ranked as top feature in Random 
  Forest importance preview

### 4. Imbalance Handling
Three strategies compared on LightGBM:

| Strategy | AUC-ROC | Gini |
|----------|---------|------|
| No adjustment | **0.7816** | **0.5631** |
| Scale pos weight | 0.7764 | 0.5529 |
| Class weighted | 0.7720 | 0.5441 |
| SMOTE | 0.7620 | 0.5240 |

Finding: At 22% imbalance, LightGBM handles class distribution 
natively. SMOTE degraded performance — consistent with known 
limitations of synthetic oversampling for tree-based models.

### 5. Model Comparison

| Model | AUC-ROC | Gini |
|-------|---------|------|
| LightGBM (No adjustment) | **0.7816** | **0.5631** |
| Random Forest (Class weighted) | 0.7796 | 0.5591 |
| Random Forest (No adjustment) | 0.7793 | 0.5587 |
| LightGBM (Scale pos weight) | 0.7764 | 0.5529 |
| Logistic Regression | 0.7613 | 0.5227 |

### 6. Explainability — SHAP Analysis
Top drivers of default prediction (SHAP beeswarm):

1. **MAX_PAY_STATUS** — single strongest predictor. High values 
   (severe delinquency history) push default probability up by 
   SHAP values of 0.6+
2. **PAY_0** — most recent payment status. Immediate behavior 
   is highly predictive
3. **UTIL_RATIO** — high credit utilization increases default risk
4. **TOTAL_PAID** — higher total repayments reduce default risk
5. **LIMIT_BAL** — higher assigned credit limits reduce default risk 
   (lender-assigned creditworthiness signal)

The model shows stronger upside risk detection than downside 
protection — appropriate for a lending context where missing a 
defaulter (false negative) is more costly than rejecting a 
creditworthy borrower (false positive).

---

## Project Structure
credit_scoring/
│
├── data/
│   ├── raw/                    ← original UCI dataset
│   └── processed/              ← engineered features, train/test splits
│
├── notebooks/
│   ├── 01_eda.ipynb            ← exploratory data analysis
│   ├── 02_feature_engineering.ipynb
│   └── 03_modeling.ipynb
├── app/
|   ├── main.py              ← FastAPI backend
|   ├── predictor.py         ← feature engineering (reuse from before)
|   └── static/
|      ├── index.html       ← landing page
|       ├── style.css        ← styles
|       └── app.js           ← frontend logic
├── outputs/
│   ├── figures/                ← all plots
│   └── models/                 ← saved model artifacts
│
└── README.md
## Tech Stack
- Python 3.10
- pandas, numpy — data manipulation
- matplotlib, seaborn — visualization
- scikit-learn — preprocessing, baseline models, evaluation
- lightgbm — gradient boosting
- imbalanced-learn — SMOTE
- shap — model explainability
- joblib — model serialization

---

## Limitations & Future Work

1. **Dataset geography** — Taiwan credit card data. Behavioral 
   patterns may differ in Kenya (shorter credit cycles, mobile-first 
   repayment, informal income patterns)
2. **Feature availability** — a production Kenyan model would replace 
   bill/payment amounts with M-PESA transaction aggregates
3. **Model monitoring** — credit models degrade over time as borrower 
   behavior evolves. A production system requires drift detection
4. **Fairness audit** — demographic features (SEX, EDUCATION) are 
   included. A production model should be tested for disparate impact 
   across gender and education groups before deployment
5. **Threshold selection** — optimal threshold depends on the 
   lender's risk appetite and cost of false negatives vs false 
   positives. This requires business input, not just model metrics

---

## Author
Will Kimeto, 
Built as part of a portfolio project exploring ML applications 
in East African fintech
