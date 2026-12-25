"""Data loading, cleaning, feature engineering, the sklearn preprocessor and
input validation. Training and the app share this code, so a customer typed
into the form is processed exactly like a training row."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

import config


def load_raw(path=config.DATA_PATH):
    """Read only the columns we need, with a clear error if the file is wrong."""
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. Run `python download_data.py` "
            "or follow data/README.md."
        )
    header = pd.read_csv(path, nrows=0).columns
    missing = sorted(set(config.RAW_COLUMNS) - set(header))
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")
    return pd.read_csv(path, usecols=config.RAW_COLUMNS, low_memory=False)


def _percent_to_float(series):
    """'83.7%' -> 83.7. Blank or unreadable values become NaN."""
    return pd.to_numeric(series.astype("string").str.strip().str.rstrip("%"),
                         errors="coerce").astype("float64")


def _emp_length_to_years(series):
    """'< 1 year' -> 0, '3 years' -> 3, '10+ years' -> 10, missing -> NaN."""
    text = series.astype("string")
    years = text.str.extract(r"(\d+)", expand=False)
    years = pd.to_numeric(years, errors="coerce").astype("float64")
    years[text.str.startswith("<").fillna(False).to_numpy(dtype=bool)] = 0.0
    return years


def clean_data(raw):
    """Turn raw LendingClub rows into a model-ready table.

    Only finished loans are kept ('Fully Paid' / 'Charged Off'), because an
    unfinished loan has no known outcome. Rows marked 'Does not meet the credit
    policy' are dropped: they were issued under different lending rules.
    """
    df = raw[raw["loan_status"].isin(config.STATUS_MAP)].copy()
    if df.empty:
        raise ValueError("No 'Fully Paid' or 'Charged Off' loans found.")
    df[config.TARGET] = df["loan_status"].map(config.STATUS_MAP).astype(int)

    df["term_months"] = pd.to_numeric(
        df["term"].astype("string").str.extract(r"(\d+)", expand=False),
        errors="coerce").astype("float64")
    df["revol_util"] = _percent_to_float(df["revol_util"])
    df["emp_length_years"] = _emp_length_to_years(df["emp_length"])

    df["issue_date"] = pd.to_datetime(df["issue_d"], format="%b-%Y", errors="coerce")
    first_credit = pd.to_datetime(df["earliest_cr_line"], format="%b-%Y",
                                  errors="coerce")
    df["credit_history_years"] = (df["issue_date"] - first_credit).dt.days / 365.25
    # A negative history is impossible, so treat it as missing.
    df.loc[df["credit_history_years"] < 0, "credit_history_years"] = np.nan

    df["int_rate"] = _percent_to_float(df["int_rate"])
    df["grade_number"] = df["grade"].map({g: i for i, g in enumerate("ABCDEFG")})

    df = add_derived_features(df)
    keep = (config.MODEL_FEATURES + config.LENDER_FEATURES
            + [config.TARGET, "issue_date"])
    return df[keep].reset_index(drop=True)


def add_derived_features(df):
    """Features computed from other features (used in training and in the app)."""
    df = df.copy()
    income = pd.to_numeric(df["annual_inc"], errors="coerce")
    df["loan_to_income"] = df["loan_amnt"] / income.where(income > 0)
    return df


def build_preprocessor():
    """Imputation, transforms, scaling and encoding.

    Everything is fitted inside the model pipeline, so each cross-validation
    fold learns medians and scales from its own training part only.
    """
    plain = [f for f in config.NUMERIC_FEATURES if f not in config.SKEWED_FEATURES]

    plain_steps = Pipeline([
        # add_indicator records that a value was missing; that can be a signal.
        ("impute", SimpleImputer(strategy="median", add_indicator=True)),
        ("scale", StandardScaler()),
    ])
    skewed_steps = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
        ("scale", StandardScaler()),
    ])
    categorical_steps = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("encode", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                 min_frequency=100)),
    ])
    return ColumnTransformer([
        ("num", plain_steps, plain),
        ("skew", skewed_steps, config.SKEWED_FEATURES),
        ("cat", categorical_steps, config.CATEGORICAL_FEATURES),
    ])


def validate_input(values, categories):
    """Check one customer's details and return a one-row DataFrame.

    values: dict of raw inputs. categories: allowed values per categorical
    feature. Raises ValueError listing every problem found.
    """
    errors, row = [], {}
    for name, (low, high) in config.INPUT_LIMITS.items():
        value = values.get(name)
        if value is None or (isinstance(value, float) and np.isnan(value)):
            if name not in config.OPTIONAL_FIELDS:
                errors.append(f"{name} is required.")
            row[name] = np.nan
            continue
        try:
            number = float(value)
        except (TypeError, ValueError):
            errors.append(f"{name} must be a number.")
            continue
        if not np.isfinite(number) or not low <= number <= high:
            errors.append(f"{name} must be between {low:,} and {high:,}.")
        row[name] = number

    for name in config.CATEGORICAL_FEATURES:
        value = values.get(name)
        if value not in categories[name]:
            errors.append(f"{name} must be one of: {', '.join(categories[name])}.")
        row[name] = value

    if not errors:
        if row["term_months"] not in (36, 60):
            errors.append("term_months must be 36 or 60.")
        if row["open_acc"] > row["total_acc"]:
            errors.append("Open accounts cannot exceed total accounts.")
    if errors:
        raise ValueError("\n".join(errors))

    return add_derived_features(pd.DataFrame([row]))[config.MODEL_FEATURES]
