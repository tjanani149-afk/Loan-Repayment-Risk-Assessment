# Code walkthrough

## config.py
One place for paths, seeds, feature lists, input limits and risk-band settings.
`NUMERIC_FEATURES` and `CATEGORICAL_FEATURES` form an **allow-list**: a column
reaches the model only if it is named there.

## preprocessing.py
| Function | Purpose |
|---|---|
| `load_raw` | Reads only needed columns and fails clearly if the file is wrong. |
| `_percent_to_float`, `_emp_length_to_years` | Turn text such as `83.7%` or `10+ years` into numbers. |
| `clean_data` | Keeps finished loans, builds the target and engineered features. |
| `add_derived_features` | Loan-to-income, shared by training and the app. |
| `build_preprocessor` | Median imputation with missing flags, log transform, scaling, one-hot encoding. It sits inside the pipeline, so it is fitted on training folds only. |
| `validate_input` | Rejects missing, non-numeric, out-of-range or inconsistent input. |

## model.py
| Function | Purpose |
|---|---|
| `get_model_specs` | The three models and their search grids (XGBoost optional). |
| `build_pipeline` | Bundles preprocessing with the estimator. |
| `best_threshold` | Chooses the F1-maximising cut-off from out-of-fold training predictions. |
| `risk_cutoffs`, `risk_category` | Map a default probability to Low, Medium or High. |
| `load_artifact`, `predict_customer` | Load the saved model, validate, predict, warn on unfamiliar values. |

## train.py
1. Clean data and run EDA.
2. Stratified 80/20 split.
3. `GridSearchCV` with stratified 5-fold CV for each model, scored by ROC-AUC.
4. `cross_val_predict` to set each threshold, then one test-set evaluation.
5. Select by CV score. Run the baseline, risk-band, permutation-importance,
   fairness, later-period and lender-score checks.
6. Save the model and `reports/metrics.json`.

## eda.py
Writes the figures and returns summary statistics stored in `metrics.json`.

## app.py
`get_*` functions cache loading. `customer_form` collects input, `show_result`
displays the estimate and a what-if curve, and the other `*_tab` functions show
performance, data insights and ethics. `st.session_state` keeps a result on
screen when a widget triggers a rerun.

## tests/test_project.py
Checks parsing, the leakage guard, input validation, risk bands and prediction.

## Questions to prepare for in an interview
- Why is accuracy misleading here? Compare the model with the baseline row.
- What is data leakage, and which columns would have caused it?
- Why choose the threshold on training data rather than test data?
- Why not use SMOTE or class weights when showing probabilities?
- Why might Logistic Regression match Random Forest?
- What is reject inference, and why does it limit this model?
