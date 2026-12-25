"""Streamlit dashboard.  Run with:  streamlit run app.py"""
import json

import numpy as np
import pandas as pd
import streamlit as st

import config
from eda import default_rate_by, group_labels
from model import load_artifact, predict_customer
from preprocessing import clean_data, load_raw

DISCLAIMER = ("Educational estimate only. It is **not** a credit decision, a credit "
              "score or financial advice, and must not be used to approve or refuse "
              "anyone.")
COUNT_FIELDS = {"delinq_2yrs", "mths_since_last_delinq", "inq_last_6mths",
                "open_acc", "total_acc", "pub_rec", "pub_rec_bankruptcies"}
RISK_STYLE = {"Low": st.success, "Medium": st.warning, "High": st.error}

st.set_page_config(page_title="Loan Repayment Risk", page_icon="📊", layout="wide")


# ---------------------------------------------------------------- cached loading
# cache_resource keeps one model object; cache_data keeps copies of plain data.
@st.cache_resource
def get_artifact():
    return load_artifact()


@st.cache_data
def get_metrics():
    return json.loads((config.REPORTS_DIR / "metrics.json").read_text())


@st.cache_data
def get_data():
    return clean_data(load_raw())


def bar_chart(table, x, y, y_title, color=None, percent=False):
    """Interactive Vega-Lite bar chart with tooltips."""
    value_format = ".1%" if percent else ".3f"
    encoding = {
        "x": {"field": x, "type": "nominal", "sort": None, "title": None,
              "axis": {"labelAngle": -30}},
        "y": {"field": y, "type": "quantitative", "title": y_title,
              "axis": {"format": value_format}},
        "tooltip": [{"field": x, "type": "nominal"},
                    {"field": y, "type": "quantitative", "format": value_format}],
    }
    if color:
        encoding["color"] = {"field": color, "type": "nominal", "title": None}
        encoding["xOffset"] = {"field": color}
        encoding["tooltip"].append({"field": color, "type": "nominal"})
    st.vega_lite_chart(table, {"mark": "bar", "encoding": encoding}, width="stretch")


# ---------------------------------------------------------------- input form
def customer_form(artifact):
    """Collect raw customer details. Returns (submitted, values)."""
    medians, categories = artifact["medians"], artifact["categories"]

    def number(column, label, key, step=1.0, optional=False, default=None, help=None):
        low, high = config.INPUT_LIMITS[key]
        if not optional and default is None:
            default = medians[key]
        return column.number_input(
            label, min_value=float(low), max_value=float(high),
            value=None if default is None else float(round(default)),
            step=float(step), help=help,
            format="%.0f" if key in COUNT_FIELDS else "%.2f")

    values = {}
    with st.form("customer"):
        loan, money, history = st.columns(3)

        loan.subheader("Loan request")
        values["loan_amnt"] = number(loan, "Loan amount (USD)", "loan_amnt", 500)
        values["term_months"] = loan.selectbox("Term (months)", [36, 60])
        values["purpose"] = loan.selectbox(
            "Purpose", categories["purpose"],
            index=categories["purpose"].index("debt_consolidation")
            if "debt_consolidation" in categories["purpose"] else 0)
        values["home_ownership"] = loan.selectbox("Home ownership",
                                                  categories["home_ownership"])
        emp = loan.selectbox(
            "Employment length (years)", ["Unknown"] + list(range(11)), index=5,
            help="0 means under 1 year; 10 means 10 or more.")
        values["emp_length_years"] = None if emp == "Unknown" else emp

        money.subheader("Finances")
        values["annual_inc"] = number(money, "Annual income (USD)", "annual_inc", 1000)
        values["dti"] = number(money, "Debt-to-income ratio (%)", "dti",
                               help="Monthly debt payments / monthly income, "
                                    "excluding mortgage and this loan.")
        values["revol_bal"] = number(money, "Revolving balance (USD)", "revol_bal", 500)
        values["revol_util"] = number(money, "Revolving utilisation (%)", "revol_util")
        values["open_acc"] = number(money, "Open credit accounts", "open_acc")
        values["total_acc"] = number(money, "Total credit accounts ever", "total_acc")

        history.subheader("Credit history")
        values["credit_history_years"] = number(
            history, "Length of credit history (years)", "credit_history_years")
        values["delinq_2yrs"] = number(history, "30+ day delinquencies, last 2 years",
                                       "delinq_2yrs")
        values["mths_since_last_delinq"] = number(
            history, "Months since last delinquency", "mths_since_last_delinq",
            optional=True, help="Leave empty if never or unknown.")
        values["inq_last_6mths"] = number(history, "Credit inquiries, last 6 months",
                                          "inq_last_6mths")
        values["pub_rec"] = number(history, "Derogatory public records", "pub_rec")
        values["pub_rec_bankruptcies"] = number(
            history, "Bankruptcies", "pub_rec_bankruptcies")

        submitted = st.form_submit_button("Estimate repayment risk", type="primary")
    return submitted, values


def show_result(artifact, values, result):
    left, middle, right = st.columns(3)
    left.metric("Estimated repayment probability",
                f"{result['repayment_probability']:.1%}")
    middle.metric("Estimated default probability",
                  f"{result['default_probability']:.1%}")
    with right:
        RISK_STYLE[result["risk"]](f"**{result['risk']} risk**")
    st.progress(result["repayment_probability"])

    low_cut, high_cut = artifact["risk_cutoffs"]
    st.caption(f"Bands by default probability: Low < {low_cut:.1%} ≤ Medium < "
               f"{high_cut:.1%} ≤ High. These cut-offs are a demonstration policy.")
    for message in result["warnings"]:
        st.warning(f"{message} Treat this estimate with extra caution.")
    st.info(DISCLAIMER)

    # What-if: change one input and keep everything else fixed.
    st.subheader("What-if analysis")
    options = {"Annual income": "annual_inc", "Loan amount": "loan_amnt",
               "Revolving utilisation": "revol_util"}
    choice = st.selectbox("Vary", list(options))
    feature = options[choice]
    low, high = artifact["training_ranges"][feature]
    # Cap income at a sensible chart range; its maximum is a rare outlier.
    if feature == "annual_inc":
        high = min(high, 250_000)
    points = []
    for x in np.linspace(max(low, config.INPUT_LIMITS[feature][0]), high, 40):
        estimate = predict_customer(artifact, {**values, feature: float(x)})
        points.append({choice: float(x),
                       "Default probability": estimate["default_probability"]})
    st.vega_lite_chart(pd.DataFrame(points), {
        "mark": {"type": "line", "point": True},
        "encoding": {
            "x": {"field": choice, "type": "quantitative"},
            "y": {"field": "Default probability", "type": "quantitative",
                  "axis": {"format": ".0%"}},
            "tooltip": [{"field": choice, "type": "quantitative", "format": ",.0f"},
                        {"field": "Default probability", "type": "quantitative",
                         "format": ".1%"}],
        }}, width="stretch")
    st.caption("This shows how the model behaves, not what would happen to a real "
               "borrower. It learned correlations, not causes.")


# ---------------------------------------------------------------- tabs
def predict_tab(artifact):
    submitted, values = customer_form(artifact)
    if submitted:
        try:
            predict_customer(artifact, values)  # validate before storing
            st.session_state["values"] = values
        except ValueError as error:
            st.session_state.pop("values", None)
            for line in str(error).splitlines():
                st.error(line)
    # session_state keeps the result visible while the what-if widgets rerun.
    if "values" in st.session_state:
        stored = st.session_state["values"]
        show_result(artifact, stored, predict_customer(artifact, stored))


def performance_tab(metrics):
    models = metrics["models"]
    st.subheader("Test-set comparison")
    rows = {name: {"CV ROC-AUC": r["cv_roc_auc_mean"],
                   **{k: v for k, v in r["test"].items() if k != "confusion_matrix"}}
            for name, r in models.items()}
    baseline = metrics["baseline_always_repaid"]
    rows["Baseline: always 'repaid'"] = {
        k: v for k, v in baseline.items() if k != "confusion_matrix"}
    st.dataframe(pd.DataFrame(rows).T.round(3), width="stretch")
    st.info(f"Selected by cross-validation: **{metrics['selected_model']}**. "
            f"Only {metrics['test_default_rate']:.1%} of test loans defaulted, so "
            f"always answering 'repaid' scores {baseline['accuracy']:.1%} accuracy "
            "while catching no defaults.")

    long = pd.DataFrame([
        {"Model": name, "Metric": label, "Score": r["test"][key]}
        for name, r in models.items()
        for key, label in [("precision", "Precision"), ("recall", "Recall"),
                           ("f1", "F1"), ("roc_auc", "ROC-AUC"), ("pr_auc", "PR-AUC")]])
    bar_chart(long, "Metric", "Score", "Score", color="Model")

    st.subheader("Confusion matrix")
    name = st.selectbox("Model", list(models))
    matrix = models[name]["test"]["confusion_matrix"]
    st.dataframe(pd.DataFrame(
        matrix, index=["Actually repaid", "Actually defaulted"],
        columns=["Predicted repaid", "Flagged as default"]), width="stretch")

    st.subheader("What drives the selected model")
    importance = pd.DataFrame(metrics["permutation_importance"].items(),
                              columns=["Feature", "ROC-AUC drop"]).head(10)
    bar_chart(importance, "Feature", "ROC-AUC drop", "Drop when shuffled")
    for filename in ["roc_pr_curves.png", "calibration.png"]:
        path = config.FIGURES_DIR / filename
        if path.exists():
            st.image(str(path), width="stretch")


def insights_tab(metrics):
    try:
        df = get_data()
    except (FileNotFoundError, ValueError) as error:
        st.warning(str(error))
        return
    total, rate, income = st.columns(3)
    total.metric("Finished loans", f"{len(df):,}")
    rate.metric("Default rate", f"{df[config.TARGET].mean():.1%}")
    income.metric("Median income", f"${df['annual_inc'].median():,.0f}")

    st.subheader("Default rate by group")
    column = st.selectbox("Group loans by", [
        "annual_inc", "loan_amnt", "credit_history_years", "revol_util", "dti",
        "loan_to_income", "inq_last_6mths", "term_months", "purpose",
        "home_ownership"])
    numeric = column in config.NUMERIC_FEATURES and column not in (
        "term_months", "inq_last_6mths")
    data = df
    if column == "inq_last_6mths":  # group the long tail together
        data = df.assign(inq_last_6mths=df[column].clip(upper=5))
    table = default_rate_by(data, column, bins=5 if numeric else None)
    table = table.assign(group=group_labels(table.index)).reset_index(drop=True)
    bar_chart(table, "group", "default_rate", "Default rate", percent=True)
    st.dataframe(table[["group", "loans", "default_rate"]].round(4), hide_index=True,
                 width="stretch")

    st.subheader("Correlations")
    path = config.FIGURES_DIR / "correlation.png"
    if path.exists():
        st.image(str(path), width="stretch")


def ethics_tab(metrics):
    st.subheader("Error rates across observable groups")
    path = config.REPORTS_DIR / "fairness_by_group.csv"
    if path.exists():
        st.dataframe(pd.read_csv(path), hide_index=True, width="stretch")
    st.markdown("""
`false_positive_rate` is the share of borrowers who **did repay** but were flagged.
Large gaps mean some groups carry more of the model's mistakes.

**Limitations**
- Data: LendingClub, loans issued 2007 to 2011, US only, including a financial crisis.
- Only approved loans are included, so nothing is known about rejected applicants.
- No protected attributes are recorded, so fairness cannot be properly audited.
- Excluding sensitive fields does not stop other features acting as proxies.
- Ranking power is modest (see the performance tab).
""")
    st.info(DISCLAIMER)


def main():
    st.title("Loan Repayment Prediction and Risk Assessment")
    st.caption(DISCLAIMER)
    try:
        artifact, metrics = get_artifact(), get_metrics()
    except FileNotFoundError:
        st.error("No trained model found. Run `python train.py`, then reload.")
        st.stop()
    except Exception as error:  # e.g. model saved by another scikit-learn version
        st.error(f"Could not load the model: {error}. Run `python train.py` again.")
        st.stop()

    predict, performance, insights, ethics = st.tabs(
        ["🔮 Predict", "📈 Model performance", "🔍 Data insights", "⚖️ Ethics"])
    with predict:
        predict_tab(artifact)
    with performance:
        performance_tab(metrics)
    with insights:
        insights_tab(metrics)
    with ethics:
        ethics_tab(metrics)


if __name__ == "__main__":
    main()
