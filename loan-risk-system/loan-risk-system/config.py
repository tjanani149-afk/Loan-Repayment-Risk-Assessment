"""Central configuration: paths, column lists and modelling constants."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "Loan.csv"
MODEL_PATH = ROOT / "models" / "loan_model.joblib"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5

# Target: 1 = loan was charged off (not repaid), 0 = fully paid.
TARGET = "default"
STATUS_MAP = {"Fully Paid": 0, "Charged Off": 1}

# Features known at APPLICATION time. Using an allow-list (not a drop-list)
# means a post-loan column can never slip into the model by accident.
NUMERIC_FEATURES = [
    "loan_amnt", "annual_inc", "loan_to_income", "dti", "term_months",
    "emp_length_years", "credit_history_years", "delinq_2yrs",
    "inq_last_6mths", "open_acc", "total_acc", "pub_rec",
    "pub_rec_bankruptcies", "mths_since_last_delinq", "revol_bal", "revol_util",
]
CATEGORICAL_FEATURES = ["home_ownership", "purpose"]
MODEL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
SKEWED_FEATURES = ["annual_inc", "revol_bal"]  # log-transformed

# Raw columns read from the CSV.
RAW_COLUMNS = [
    "loan_status", "loan_amnt", "term", "annual_inc", "dti", "emp_length",
    "earliest_cr_line", "issue_d", "delinq_2yrs", "inq_last_6mths",
    "open_acc", "total_acc", "pub_rec", "pub_rec_bankruptcies",
    "mths_since_last_delinq", "revol_bal", "revol_util",
    "home_ownership", "purpose", "int_rate", "grade",
]

# LendingClub's own pricing. Kept for one comparison, never used by the app.
LENDER_FEATURES = ["int_rate", "grade_number"]

# Risk bands, as multiples of the training-set default rate. This is a policy
# choice for demonstration, not a property of the data or a lending standard.
LOW_RISK_MULTIPLIER = 0.7
HIGH_RISK_MULTIPLIER = 1.5

# Hard validity limits for user input: (minimum, maximum).
INPUT_LIMITS = {
    "loan_amnt": (500, 1_000_000),
    "annual_inc": (1_000, 100_000_000),
    "dti": (0, 100),
    "term_months": (36, 60),
    "emp_length_years": (0, 10),
    "credit_history_years": (0, 80),
    "delinq_2yrs": (0, 100),
    "inq_last_6mths": (0, 100),
    "open_acc": (0, 200),
    "total_acc": (0, 300),
    "pub_rec": (0, 100),
    "pub_rec_bankruptcies": (0, 50),
    "mths_since_last_delinq": (0, 600),
    "revol_bal": (0, 10_000_000),
    "revol_util": (0, 200),
}
# Fields the applicant may leave unknown (the pipeline imputes them).
OPTIONAL_FIELDS = {"emp_length_years", "mths_since_last_delinq", "revol_util"}
