"""Model definitions, threshold selection, risk bands and prediction."""
import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

import config
from preprocessing import build_preprocessor, validate_input


def get_model_specs(include_xgboost=False):
    """Return {name: (estimator, hyperparameter grid)}.

    No class re-weighting or resampling: that distorts predicted probabilities,
    and the app shows probabilities. Imbalance is handled by choosing the
    decision threshold instead (see best_threshold).
    """
    specs = {
        "Logistic Regression": (
            LogisticRegression(max_iter=3000),
            {"model__C": [0.01, 0.1, 1.0]},
        ),
        "Decision Tree": (
            DecisionTreeClassifier(random_state=config.RANDOM_STATE),
            {"model__max_depth": [4, 6, 8], "model__min_samples_leaf": [100, 300]},
        ),
        "Random Forest": (
            RandomForestClassifier(n_estimators=200, n_jobs=-1,
                                   random_state=config.RANDOM_STATE),
            {"model__max_depth": [8, 12], "model__min_samples_leaf": [20, 50]},
        ),
    }
    if include_xgboost:
        try:
            from xgboost import XGBClassifier
        except ImportError as error:
            raise SystemExit("--xgboost needs `pip install xgboost`.") from error
        specs["XGBoost"] = (
            XGBClassifier(n_estimators=300, eval_metric="logloss",
                          random_state=config.RANDOM_STATE),
            {"model__max_depth": [2, 3], "model__learning_rate": [0.02, 0.05]},
        )
    return specs


def build_pipeline(estimator):
    """Preprocessing and model in one object, saved and loaded together."""
    return Pipeline([("prep", build_preprocessor()), ("model", estimator)])


def best_threshold(y_true, probabilities):
    """Probability cut-off with the highest F1 for the default class.

    Call this with out-of-fold TRAINING predictions only, never test data.
    """
    precision, recall, thresholds = precision_recall_curve(y_true, probabilities)
    precision, recall = precision[:-1], recall[:-1]  # last point has no threshold
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return float(thresholds[np.argmax(f1)])


def risk_cutoffs(base_rate):
    """(low_cut, high_cut) probabilities of default."""
    return (config.LOW_RISK_MULTIPLIER * base_rate,
            config.HIGH_RISK_MULTIPLIER * base_rate)


def risk_category(default_probability, cutoffs):
    low_cut, high_cut = cutoffs
    if not 0 <= default_probability <= 1:
        raise ValueError("Probability must be between 0 and 1.")
    if default_probability < low_cut:
        return "Low"
    return "Medium" if default_probability < high_cut else "High"


def load_artifact(path=config.MODEL_PATH):
    """Load the trained bundle. Only load model files you created yourself:
    joblib files can execute code when opened."""
    if not path.exists():
        raise FileNotFoundError(f"No model at {path}. Run `python train.py` first.")
    return joblib.load(path)


def predict_customer(artifact, values):
    """Validate one customer's inputs and estimate repayment probability."""
    row = validate_input(values, artifact["categories"])
    default_probability = float(artifact["pipeline"].predict_proba(row)[0, 1])

    # Warn when an input lies outside what the model saw during training.
    warnings = []
    for name, (low, high) in artifact["training_ranges"].items():
        value = row.at[0, name]
        if np.isfinite(value) and not low <= value <= high:
            warnings.append(f"{name} = {value:,.2f} is outside the training range "
                            f"({low:,.2f} to {high:,.2f}).")
    return {
        "repayment_probability": 1 - default_probability,
        "default_probability": default_probability,
        "risk": risk_category(default_probability, artifact["risk_cutoffs"]),
        "flagged": default_probability >= artifact["threshold"],
        "warnings": warnings,
    }
