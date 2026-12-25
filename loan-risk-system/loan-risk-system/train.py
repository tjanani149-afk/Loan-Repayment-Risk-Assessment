"""Train, compare and save the models.

    python train.py              # the three required models
    python train.py --xgboost    # also XGBoost, if installed

Every number in reports/ is produced by this script.
"""
import argparse
import json
import platform

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import sklearn
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, PrecisionRecallDisplay,
                             RocCurveDisplay, accuracy_score, average_precision_score,
                             brier_score_loss, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import (GridSearchCV, StratifiedKFold,
                                     cross_val_predict, cross_val_score,
                                     train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import config
from eda import run_eda
from model import (best_threshold, build_pipeline, get_model_specs, risk_category,
                   risk_cutoffs)
from preprocessing import build_preprocessor, clean_data, load_raw


def evaluate(y_true, probabilities, threshold):
    """All metrics treat 'default' as the positive class."""
    predicted = (probabilities >= threshold).astype(int)
    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, predicted)),
        "precision": float(precision_score(y_true, predicted, zero_division=0)),
        "recall": float(recall_score(y_true, predicted, zero_division=0)),
        "f1": float(f1_score(y_true, predicted, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, probabilities)),
        "pr_auc": float(average_precision_score(y_true, probabilities)),
        "brier": float(brier_score_loss(y_true, probabilities)),
        # [[repaid->repaid, repaid->flagged], [default->missed, default->caught]]
        "confusion_matrix": confusion_matrix(y_true, predicted, labels=[0, 1]).tolist(),
    }


def save_plots(y_test, test_probabilities, results):
    figures = config.FIGURES_DIR
    fig, (roc_ax, pr_ax) = plt.subplots(1, 2, figsize=(13, 5))
    for name, p in test_probabilities.items():
        RocCurveDisplay.from_predictions(y_test, p, name=name, ax=roc_ax)
        PrecisionRecallDisplay.from_predictions(y_test, p, name=name, ax=pr_ax)
    roc_ax.plot([0, 1], [0, 1], "k--", lw=1)
    pr_ax.axhline(y_test.mean(), color="k", ls="--", lw=1)
    fig.tight_layout()
    fig.savefig(figures / "roc_pr_curves.png", dpi=130)
    plt.close(fig)

    fig, axes = plt.subplots(1, len(results), figsize=(4.5 * len(results), 4))
    for ax, (name, result) in zip(axes, results.items()):
        ConfusionMatrixDisplay(
            confusion_matrix=pd.DataFrame(result["test"]["confusion_matrix"]).to_numpy(),
            display_labels=["Repaid", "Default"],
        ).plot(ax=ax, colorbar=False, values_format="d")
        ax.set_title(name)
    fig.tight_layout()
    fig.savefig(figures / "confusion_matrices.png", dpi=130)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 5))
    for name, p in test_probabilities.items():
        observed, predicted = calibration_curve(y_test, p, n_bins=10, strategy="quantile")
        ax.plot(predicted, observed, marker="o", label=name)
    ax.plot([0, 0.5], [0, 0.5], "k--", lw=1, label="Perfect")
    ax.set(xlabel="Predicted default probability", ylabel="Observed default rate",
           title="Calibration (test set)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(figures / "calibration.png", dpi=130)
    plt.close(fig)


def fairness_report(X_test, y_test, probabilities, threshold):
    """Compare error rates across groups the dataset lets us observe.

    The data has no protected attributes (gender, race, age...), so this is a
    limited check and cannot show that the model is fair.
    """
    groups = {
        "home_ownership": X_test["home_ownership"],
        "income_quartile": pd.qcut(X_test["annual_inc"], 4,
                                   labels=["Q1 (lowest)", "Q2", "Q3", "Q4 (highest)"]),
    }
    flagged = probabilities >= threshold
    rows = []
    for group_name, labels in groups.items():
        for value in labels.dropna().unique():
            mask = (labels == value).to_numpy()
            if mask.sum() < 100:  # too few loans for stable rates
                continue
            actual = y_test.to_numpy()[mask]
            flags = flagged[mask]
            rows.append({
                "group": group_name, "value": str(value), "loans": int(mask.sum()),
                "observed_default_rate": actual.mean(),
                "mean_predicted_default": probabilities[mask].mean(),
                "flag_rate": flags.mean(),
                # Good borrowers wrongly flagged: the harm to applicants.
                "false_positive_rate": flags[actual == 0].mean(),
                "recall": flags[actual == 1].mean(),
            })
    return pd.DataFrame(rows).sort_values(["group", "value"]).round(4)


def lender_score_comparison(df, train_index, folds):
    """CV ROC-AUC of logistic regression WITH LendingClub's rate and grade."""
    prep = ColumnTransformer([
        ("base", build_preprocessor(), config.MODEL_FEATURES),
        ("lender", Pipeline([("impute", SimpleImputer()),
                             ("scale", StandardScaler())]), config.LENDER_FEATURES),
    ])
    pipeline = Pipeline([("prep", prep), ("model", LogisticRegression(max_iter=3000))])
    train = df.loc[train_index]
    scores = cross_val_score(pipeline, train, train[config.TARGET], cv=folds,
                             scoring="roc_auc")
    return float(scores.mean())


def time_split_check(df, pipeline):
    """Stricter test: fit on older loans, score the newest 20%."""
    ordered = df.sort_values("issue_date", kind="stable")
    cut_date = ordered["issue_date"].quantile(0.8)
    old, new = ordered[ordered["issue_date"] < cut_date], ordered[ordered["issue_date"] >= cut_date]
    fitted = sklearn.base.clone(pipeline).fit(old[config.MODEL_FEATURES], old[config.TARGET])
    p = fitted.predict_proba(new[config.MODEL_FEATURES])[:, 1]
    return {
        "test_from": str(cut_date.date()), "test_loans": int(len(new)),
        "roc_auc": float(roc_auc_score(new[config.TARGET], p)),
        "observed_default_rate": float(new[config.TARGET].mean()),
        "mean_predicted_default": float(p.mean()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--xgboost", action="store_true", help="also train XGBoost")
    args = parser.parse_args()
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    config.MODEL_PATH.parent.mkdir(exist_ok=True)

    print("1/5 Loading and cleaning data...")
    df = clean_data(load_raw())
    print("2/5 Exploratory analysis...")
    eda_summary = run_eda(df)

    X, y = df[config.MODEL_FEATURES], df[config.TARGET]
    # Stratify so train and test have the same share of defaults.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=config.TEST_SIZE, stratify=y, random_state=config.RANDOM_STATE)
    folds = StratifiedKFold(config.CV_FOLDS, shuffle=True, random_state=config.RANDOM_STATE)

    print("3/5 Tuning and cross-validating models...")
    results, pipelines, test_probabilities = {}, {}, {}
    for name, (estimator, grid) in get_model_specs(args.xgboost).items():
        search = GridSearchCV(build_pipeline(estimator), grid, scoring="roc_auc", cv=folds)
        search.fit(X_train, y_train)
        # Out-of-fold predictions pick the threshold without touching test data.
        oof = cross_val_predict(search.best_estimator_, X_train, y_train, cv=folds,
                                method="predict_proba")[:, 1]
        threshold = best_threshold(y_train, oof)
        p_test = search.best_estimator_.predict_proba(X_test)[:, 1]
        best = search.best_index_
        results[name] = {
            "best_params": search.best_params_,
            "cv_roc_auc_mean": float(search.cv_results_["mean_test_score"][best]),
            "cv_roc_auc_std": float(search.cv_results_["std_test_score"][best]),
            "test": evaluate(y_test, p_test, threshold),
            "test_at_0.5": evaluate(y_test, p_test, 0.5),
        }
        pipelines[name], test_probabilities[name] = search.best_estimator_, p_test
        print(f"    {name}: CV ROC-AUC {results[name]['cv_roc_auc_mean']:.4f}")

    # The winner is chosen by CROSS-VALIDATION; test scores are only reported.
    best_name = max(results, key=lambda n: results[n]["cv_roc_auc_mean"])
    best_pipeline, p_best = pipelines[best_name], test_probabilities[best_name]
    threshold = results[best_name]["test"]["threshold"]

    print(f"4/5 Checking the selected model ({best_name})...")
    dummy = DummyClassifier(strategy="prior").fit(X_train, y_train)
    baseline = evaluate(y_test, dummy.predict_proba(X_test)[:, 1], 0.5)

    cutoffs = risk_cutoffs(float(y_train.mean()))
    bands = pd.Series([risk_category(p, cutoffs) for p in p_best])
    band_table = {
        band: {"loans": int((bands == band).sum()),
               "observed_default_rate": float(y_test.to_numpy()[(bands == band)].mean())}
        for band in ["Low", "Medium", "High"] if (bands == band).any()
    }

    importance = permutation_importance(
        best_pipeline, X_test, y_test, scoring="roc_auc", n_repeats=5,
        random_state=config.RANDOM_STATE)
    importances = dict(sorted(
        zip(config.MODEL_FEATURES, importance.importances_mean.round(5).tolist()),
        key=lambda item: -item[1]))

    fairness = fairness_report(X_test, y_test, p_best, threshold)
    fairness.to_csv(config.REPORTS_DIR / "fairness_by_group.csv", index=False)
    save_plots(y_test, test_probabilities, results)

    top = list(importances.items())[:10][::-1]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh([k for k, _ in top], [v for _, v in top])
    ax.set_title(f"Permutation importance: {best_name}")
    ax.set_xlabel("Drop in test ROC-AUC when shuffled")
    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / "feature_importance.png", dpi=130)
    plt.close(fig)

    report = {
        "selected_model": best_name,
        "train_rows": len(X_train), "test_rows": len(X_test),
        "test_default_rate": float(y_test.mean()),
        "models": results,
        "baseline_always_repaid": baseline,
        "risk_cutoffs": cutoffs,
        "risk_bands_test": band_table,
        "permutation_importance": importances,
        "time_split": time_split_check(df, best_pipeline),
        "logistic_cv_auc_with_lender_rate_and_grade":
            lender_score_comparison(df, X_train.index, folds),
        "eda": eda_summary,
        "versions": {"python": platform.python_version(),
                     "scikit-learn": sklearn.__version__, "pandas": pd.__version__},
    }
    (config.REPORTS_DIR / "metrics.json").write_text(json.dumps(report, indent=2))

    print("5/5 Saving model...")
    joblib.dump({
        "pipeline": best_pipeline,
        "model_name": best_name,
        "threshold": threshold,
        "risk_cutoffs": cutoffs,
        "categories": {c: sorted(X_train[c].dropna().unique().tolist())
                       for c in config.CATEGORICAL_FEATURES},
        "training_ranges": {f: (float(X_train[f].min()), float(X_train[f].max()))
                            for f in config.NUMERIC_FEATURES},
        "medians": X_train[config.NUMERIC_FEATURES].median().to_dict(),
    }, config.MODEL_PATH, compress=3)

    table = pd.DataFrame({n: r["test"] for n, r in results.items()}).T
    print(table.drop(columns="confusion_matrix").astype(float).round(4).to_string())
    print(f"Saved {config.MODEL_PATH} and {config.REPORTS_DIR / 'metrics.json'}")


if __name__ == "__main__":
    main()
