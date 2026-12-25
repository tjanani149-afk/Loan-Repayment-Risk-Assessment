"""Fetch Loan.csv from its public GitHub source into data/.  Needs git.

    python download_data.py
"""
import hashlib
import shutil
import subprocess
import tempfile
from pathlib import Path

import config

REPOSITORY = "https://github.com/yanhan-si/LendingClub-Loan-Default-Prediction"
SHA256 = "3cd4a2dee8f847e44af7f02571b5c030abac2c32bc5292278bc15204a6f7e184"


def main():
    if config.DATA_PATH.exists():
        print(f"{config.DATA_PATH} already exists.")
    else:
        with tempfile.TemporaryDirectory() as folder:
            try:
                subprocess.run(["git", "clone", "--depth", "1", REPOSITORY, folder],
                               check=True)
            except (OSError, subprocess.CalledProcessError) as error:
                raise SystemExit(f"Download failed ({error}). See data/README.md.")
            config.DATA_PATH.parent.mkdir(exist_ok=True)
            shutil.copy(Path(folder) / "Loan.csv", config.DATA_PATH)
    digest = hashlib.sha256(config.DATA_PATH.read_bytes()).hexdigest()
    if digest != SHA256:
        print("WARNING: file differs from the one used for the README results.")
    else:
        print("Checksum OK.")


if __name__ == "__main__":
    main()
