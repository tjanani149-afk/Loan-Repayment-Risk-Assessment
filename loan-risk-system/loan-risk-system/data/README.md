# Data

The CSV is **not committed** to this repository.

**File:** `data/Loan.csv` (about 28 MB, 42,538 rows)
**Source:** <https://github.com/yanhan-si/LendingClub-Loan-Default-Prediction>
(LendingClub loans issued 2007 to 2011; that repository credits
<https://www.kaggle.com/wendykan/lending-club-loan-data>).

```bash
python download_data.py
```

Or clone the source repository yourself and copy `Loan.csv` into this folder.

The source repository showed no licence file when this project was built. Check
the data's terms before redistributing it. The raw file contains free-text
fields written by borrowers and partial postcodes; this project reads neither.
