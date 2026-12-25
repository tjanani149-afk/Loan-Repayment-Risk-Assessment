"""Unit tests. They use small made-up rows to test the CODE, so they need no
dataset. None of these rows feed any reported result."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config  # noqa: E402
from model import (best_threshold, build_pipeline, predict_customer,  # noqa: E402
                   risk_category, risk_cutoffs)
from preprocessing import clean_data, validate_input  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402


def raw_rows():
    row = {
        "loan_status": "Fully Paid", "loan_amnt": 10000, "term": " 36 months",
        "annual_inc": 50000, "dti": 12.0, "emp_length": "< 1 year",
        "earliest_cr_line": "Jan-2000", "issue_d": "Jan-2010", "delinq_2yrs": 0,
        "inq_last_6mths": 1, "open_acc": 5, "total_acc": 12, "pub_rec": 0,
        "pub_rec_bankruptcies": 0, "mths_since_last_delinq": np.nan,
        "revol_bal": 4000, "revol_util": "83.7%", "home_ownership": "RENT",
        "purpose": "car", "int_rate": "10.65%", "grade": "B",
    }
    return pd.DataFrame([
        row,
        {**row, "loan_status": "Charged Off", "emp_length": "10+ years"},
        {**row, "loan_status": "Current"},
        {**row, "emp_length": np.nan, "revol_util": np.nan},
    ])


CATEGORIES = {"home_ownership": ["RENT"], "purpose": ["car"]}
VALID = {
    "loan_amnt": 10000, "annual_inc": 50000, "dti": 12, "term_months": 36,
    "emp_length_years": None, "credit_history_years": 10, "delinq_2yrs": 0,
    "inq_last_6mths": 1, "open_acc": 5, "total_acc": 12, "pub_rec": 0,
    "pub_rec_bankruptcies": 0, "mths_since_last_delinq": None, "revol_bal": 4000,
    "revol_util": 40, "home_ownership": "RENT", "purpose": "car",
}


def test_cleaning_parses_values_and_drops_unfinished_loans():
    df = clean_data(raw_rows())
    assert df["default"].tolist() == [0, 1, 0]
    assert df["emp_length_years"].iloc[:2].tolist() == [0, 10]
    assert np.isnan(df["emp_length_years"].iloc[2])
    assert df["revol_util"].iloc[0] == pytest.approx(83.7)
    assert df["credit_history_years"].iloc[0] == pytest.approx(10, abs=0.01)
    assert df["loan_to_income"].iloc[0] == pytest.approx(0.2)


def test_no_post_loan_columns_are_model_features():
    leaks = {"total_pymnt", "recoveries", "out_prncp", "last_pymnt_amnt",
             "total_rec_prncp", "collection_recovery_fee", "int_rate", "grade"}
    assert not leaks & set(config.MODEL_FEATURES)


def test_valid_input_becomes_one_row():
    row = validate_input(VALID, CATEGORIES)
    assert list(row.columns) == config.MODEL_FEATURES and len(row) == 1


@pytest.mark.parametrize("change", [
    {"annual_inc": 0}, {"loan_amnt": -5}, {"loan_amnt": "abc"}, {"dti": None},
    {"term_months": 48}, {"open_acc": 20}, {"purpose": "yacht"},
    {"revol_util": float("inf")},
])
def test_invalid_input_is_rejected(change):
    with pytest.raises(ValueError):
        validate_input({**VALID, **change}, CATEGORIES)


def test_risk_bands_and_threshold():
    cutoffs = risk_cutoffs(0.10)
    assert [risk_category(p, cutoffs) for p in (0.02, 0.10, 0.50)] == [
        "Low", "Medium", "High"]
    with pytest.raises(ValueError):
        risk_category(1.5, cutoffs)
    assert best_threshold([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == pytest.approx(0.8)


def test_pipeline_predicts_probability():
    df = pd.concat([clean_data(raw_rows())] * 10, ignore_index=True)
    pipeline = build_pipeline(LogisticRegression())
    pipeline.fit(df[config.MODEL_FEATURES], df["default"])
    artifact = {"pipeline": pipeline, "categories": CATEGORIES, "threshold": 0.5,
                "risk_cutoffs": (0.1, 0.2), "training_ranges": {"dti": (0, 5)}}
    result = predict_customer(artifact, VALID)
    assert 0 <= result["repayment_probability"] <= 1
    assert result["warnings"]  # dti 12 is outside the fake range
