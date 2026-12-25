"""Exploratory data analysis: summary tables and static figures.

Run on its own with `python eda.py`; train.py also calls it.
"""
import matplotlib
matplotlib.use("Agg")  # save files without needing a display
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

import config
from preprocessing import clean_data, load_raw


def _save(fig, name):
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / name, dpi=130)
    plt.close(fig)


def default_rate_by(df, column, bins=None):
    """Default rate and loan count per group. bins=4 gives quartiles."""
    groups = pd.qcut(df[column], bins, duplicates="drop") if bins else df[column]
    table = df.groupby(groups, observed=True)[config.TARGET].agg(["mean", "size"])
    return table.rename(columns={"mean": "default_rate", "size": "loans"})


def group_labels(index):
    """Readable axis labels for quantile ranges and plain categories."""
    return [f"{max(i.left, 0):,.0f} to {i.right:,.0f}" if isinstance(i, pd.Interval)
            else (f"{i:.0f}" if isinstance(i, float) else str(i)) for i in index]


def run_eda(df):
    sns.set_theme(style="whitegrid")
    labelled = df.assign(outcome=df[config.TARGET].map({0: "Repaid", 1: "Charged off"}))

    fig, ax = plt.subplots(figsize=(6, 4))
    sns.countplot(data=labelled, x="outcome", order=["Repaid", "Charged off"], ax=ax)
    ax.set_title("Repayment outcomes (class imbalance)")
    _save(fig, "class_balance.png")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, column, log in zip(axes, ["annual_inc", "loan_amnt", "credit_history_years"],
                               [True, False, False]):
        sns.histplot(data=labelled, x=column, hue="outcome", stat="density",
                     common_norm=False, element="step", bins=40, log_scale=log, ax=ax)
        ax.set_title(column)
    _save(fig, "distributions.png")

    panels = [("annual_inc", 5), ("loan_amnt", 5), ("credit_history_years", 5),
              ("revol_util", 5), ("term_months", None), ("purpose", None)]
    fig, axes = plt.subplots(2, 3, figsize=(17, 9))
    for ax, (column, bins) in zip(axes.flat, panels):
        table = default_rate_by(df, column, bins)
        labels = group_labels(table.index)
        ax.barh(labels, table["default_rate"] * 100)
        ax.axvline(df[config.TARGET].mean() * 100, color="black", ls="--", lw=1)
        ax.set_title(f"Default rate (%) by {column}")
    _save(fig, "default_rates.png")

    numeric = df[config.NUMERIC_FEATURES + [config.TARGET]]
    fig, ax = plt.subplots(figsize=(13, 10))
    # Spearman is rank-based, so very large incomes do not dominate it.
    sns.heatmap(numeric.corr(method="spearman"), annot=True, fmt=".2f", center=0,
                cmap="coolwarm", annot_kws={"size": 7}, ax=ax)
    ax.set_title("Spearman correlation")
    _save(fig, "correlation.png")

    missing = df[config.MODEL_FEATURES].isna().mean().mul(100)
    missing = missing[missing > 0].sort_values()
    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.barh(missing.index, missing.values)
    ax.set_title("Missing values (%)")
    _save(fig, "missing_values.png")

    correlations = numeric.corr(method="spearman")[config.TARGET].drop(config.TARGET)
    return {
        "rows": int(len(df)),
        "default_rate": float(df[config.TARGET].mean()),
        "missing_percent": {k: round(float(v), 2) for k, v in missing.items()},
        "spearman_with_default": {
            k: round(float(v), 4) for k, v in
            correlations.sort_values(key=abs, ascending=False).items()},
        "medians_by_outcome": {
            column: {str(k): float(v) for k, v in
                     df.groupby(config.TARGET)[column].median().items()}
            for column in ["annual_inc", "loan_amnt", "credit_history_years",
                           "revol_util", "dti", "inq_last_6mths"]},
    }


if __name__ == "__main__":
    import json
    print(json.dumps(run_eda(clean_data(load_raw())), indent=2))
