# Intelligent Loan Repayment Prediction and Risk Assessment System

A machine learning project that estimates the probability that a loan will be
repaid and places the applicant in a Low, Medium or High risk band.

> **Disclaimer:** an educational portfolio project. Its output is an estimate,
> not a credit decision or financial advice.

## Project overview
- Real data: 39,786 finished LendingClub loans (2007 to 2011).
- Logistic Regression, Decision Tree and Random Forest (XGBoost optional).
- Streamlit dashboard: prediction, model comparison, data insights, ethics.
- Leakage-safe pipeline, unit tests, and reproducible results with a fixed seed.

## Problem statement
Given what is known **when a borrower applies**, estimate the chance that the
loan will be charged off. Only 14.3% of loans here defaulted, so
this is an imbalanced binary classification problem (1 = charged off).

## Technologies used
Python, Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn, Streamlit (with
Vega-Lite charts), joblib, pytest, and optionally XGBoost.

## Architecture
```
Loan.csv -> preprocessing.py -> train.py -> models/loan_model.joblib -> app.py
                                    |
                                    +-> reports/metrics.json and figures
```
```
├── app.py                 Streamlit dashboard
├── train.py               Training, evaluation and reports
├── preprocessing.py       Cleaning, features, input validation
├── model.py               Models, threshold, risk bands, prediction
├── eda.py                 Exploratory analysis and figures
├── config.py              Settings and feature lists
├── download_data.py       Fetches the dataset
├── requirements.txt
├── data/                  Instructions only (CSV is git-ignored)
├── models/                Trained model (git-ignored)
├── notebooks/             Walkthrough notebook
├── reports/               Metrics, fairness table, figures
├── tests/
└── docs/                  Code walkthrough and screenshots
```
See [docs/CODE_WALKTHROUGH.md](docs/CODE_WALKTHROUGH.md) for what each part does.

## Dataset information and source
Source: [yanhan-si/LendingClub-Loan-Default-Prediction](https://github.com/yanhan-si/LendingClub-Loan-Default-Prediction),
which credits Kaggle's Lending Club Loan Data. Details are in [data/README.md](data/README.md).

| Feature | Meaning |
|---|---|
| `loan_amnt`, `term_months`, `purpose` | The loan requested |
| `annual_inc`, `emp_length_years`, `home_ownership` | Borrower profile |
| `dti` | Monthly debt payments as % of income |
| `loan_to_income` | Loan amount / annual income (engineered) |
| `credit_history_years` | Years from first credit line to loan issue (engineered) |
| `delinq_2yrs`, `mths_since_last_delinq` | Late payment record |
| `inq_last_6mths` | Recent credit inquiries |
| `open_acc`, `total_acc` | Number of credit accounts |
| `revol_bal`, `revol_util` | Revolving credit balance and share of limit used |
| `pub_rec`, `pub_rec_bankruptcies` | Derogatory public records |

### Preprocessing
- Keep only `Fully Paid` and `Charged Off`. "Does not meet the credit policy"
  loans are dropped because different lending rules applied.
- **Excluded as leakage:** payments, recoveries, outstanding principal and other
  values known only after the loan was issued.
- **Excluded by design:** `int_rate`, `grade`, `installment` (the lender's own
  pricing) and `addr_state`, `zip_code` (possible proxies for protected traits).
- **Missing values:** median imputation with a missing-value flag
  (`mths_since_last_delinq` is 65% empty, often meaning no delinquency),
  and the most frequent value for categories. Fitted on training folds only.
- Log transform for income and revolving balance, scaling, one-hot encoding.

## Exploratory data analysis
- Median income: $60,000 for repaid loans, $53,000 for charged-off loans.
- Median loan amount is similar ($9,838 and $10,000), but the
  largest loans default more often.
- Median credit history barely differs (12.6 and 12.3 years).
- Default rates rise with revolving utilisation, are higher for 60-month terms,
  and are highest for small-business loans.
- No single feature is strongly correlated with default. The largest absolute
  Spearman value is 0.15.

![Default rates](reports/figures/default_rates.png)

## Installation
Use Python 3.10 or newer (the results below were produced on Python 3.13.18,
scikit-learn 1.9.1, pandas 3.0.5).

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## How to run
```bash
python download_data.py          # needs git
python train.py                  # about a minute or a few, depending on the machine
streamlit run app.py
pytest                           # unit tests
python train.py --xgboost        # optional, after pip install xgboost
```
Only open model files that you trained yourself: joblib files can run code.

## Model evaluation results
Produced by `train.py`: 31,828 training and 7,958 test loans,
stratified, 5-fold cross-validation on the training set.

| Model | CV ROC-AUC (mean ± sd) | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|---|
| Logistic Regression | 0.688 ± 0.014 | 0.680 | 0.244 | 0.595 | 0.347 | 0.696 | 0.273 |
| Decision Tree | 0.646 ± 0.008 | 0.650 | 0.221 | 0.576 | 0.319 | 0.661 | 0.234 |
| Random Forest | 0.686 ± 0.011 | 0.659 | 0.239 | 0.638 | 0.348 | 0.702 | 0.273 |
| Baseline: always "repaid" | n/a | 0.858 | 0.000 | 0.000 | 0.000 | 0.500 | 0.142 |

Precision, recall and F1 refer to the **default** class. Each model's threshold
was chosen on out-of-fold training predictions.

**Selected: Logistic Regression**, on cross-validated ROC-AUC. Its lead over Random Forest is
far smaller than the fold-to-fold spread, so treat the two as tied. The simpler
model is also easier to explain.

On the test set it catches 675 of 1,134 defaults and wrongly flags 2,087 of
6,824 borrowers who repaid. This is **modest** performance, useful for learning
and not good enough for real lending.

### Why accuracy is not enough
Always answering "repaid" scores 85.8% accuracy and finds no defaults.
At a 0.5 threshold, Logistic Regression scores 85.7% accuracy with only
0.7% recall. At the tuned threshold (0.152) accuracy falls to
68.0% while recall rises to 59.5%. Precision, recall, F1, PR-AUC
and the confusion matrix show this trade-off; accuracy hides it.

![ROC and precision-recall curves](reports/figures/roc_pr_curves.png)
![Confusion matrices](reports/figures/confusion_matrices.png)

### Risk bands
Low: default probability below 10.0%. High: 21.4% or above. These are
0.7 and 1.5 times the training default rate, a demonstration policy.

| Band | Test loans | Observed default rate |
|---|---|---|
| Low | 3,069 | 6.5% |
| Medium | 3,466 | 14.7% |
| High | 1,423 | 29.7% |

The bands are separate from the classification threshold, so a Medium-risk loan
can still be flagged in the confusion matrix.

### Further checks
- **Probability quality:** Brier score 0.114 against 0.122 for giving
  everyone the average default rate (lower is better). See `reports/figures/calibration.png`.
- **Most influential features (permutation importance):** `term_months`, `revol_util`, `annual_inc`, `purpose`, `inq_last_6mths`.
- **Later period:** fitted on older loans and tested on loans issued from
  2011-09-01 (8,684 loans), ROC-AUC is 0.701. Settings were tuned on a
  random split, so this is not a fully independent test.
- **Lender's own score:** adding `int_rate` and `grade` to Logistic Regression
  changes CV ROC-AUC from 0.688 to 0.699.

## Ethical considerations and limitations
| Group | Value | Test loans | Default rate | Repaid but flagged | Defaults caught |
|---|---|---|---|---|---|
| home_ownership | MORTGAGE | 3,560 | 13.3% | 26.6% | 54.3% |
| home_ownership | OWN | 630 | 14.9% | 28.7% | 58.5% |
| home_ownership | RENT | 3,751 | 15.0% | 34.6% | 64.2% |
| income_quartile | Q1 (lowest) | 2,045 | 17.1% | 44.4% | 69.6% |
| income_quartile | Q2 | 1,934 | 15.2% | 33.0% | 58.2% |
| income_quartile | Q3 | 2,002 | 12.8% | 26.6% | 58.4% |
| income_quartile | Q4 (highest) | 1,977 | 11.8% | 18.9% | 47.4% |

- **Unequal errors:** 44% of repaying borrowers in the lowest income quartile
  are flagged, against 19% in the highest. Used for real decisions, this
  could shut out lower-income applicants who would have repaid.
- **Fairness cannot be fully audited:** the data records no gender, race or age.
  Dropping sensitive fields does not remove proxies for them.
- **Selection bias:** only approved loans have outcomes.
- **Age of data:** 2007 to 2011, US only, spanning a financial crisis.
- **Correlation is not causation:** what-if charts describe the model only.
- **Real use** would need legal review, a proper fairness audit, explanations
  for applicants, human oversight, an appeal route and drift monitoring.

## Screenshots
Not captured yet. Run the app, save images to `docs/screenshots/`, then add them here:

1. Prediction form and result (`predict.png`)
2. Model comparison (`performance.png`)
3. Data insights (`insights.png`)

```markdown
![Prediction](docs/screenshots/predict.png)
```

## Future enhancements
- Per-prediction explanations (for example, SHAP).
- Cost-based thresholds using the real cost of each kind of error.
- Probability calibration comparison and confidence intervals on metrics.
- Newer data, time-based validation as the main protocol, drift monitoring.
- Fairness constraints evaluated on data with suitable group labels.
- REST API, Docker image and continuous integration.
