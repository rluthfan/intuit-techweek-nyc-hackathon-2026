"""Dataset loading utilities — handles zip extraction automatically."""
from __future__ import annotations

import zipfile
from pathlib import Path

import pandas as pd

_DATASET_DIR = Path(__file__).resolve().parents[2] / "dataset"
_ZIP = _DATASET_DIR / "dataset-compressed.zip"


def _ensure_extracted() -> None:
    if not (_DATASET_DIR / "train.csv").exists():
        if not _ZIP.exists():
            raise FileNotFoundError(
                f"Dataset zip not found at {_ZIP}. "
                "Make sure dataset-compressed.zip is present in the dataset/ folder."
            )
        with zipfile.ZipFile(_ZIP) as zf:
            zf.extractall(_DATASET_DIR)


def load_train() -> pd.DataFrame:
    """Load train.csv (85,340 rows). Outcome columns present for approved+matured loans."""
    _ensure_extracted()
    return pd.read_csv(_DATASET_DIR / "train.csv")


def load_val() -> pd.DataFrame:
    """Load validation.csv (4,489 rows). All outcome columns present."""
    _ensure_extracted()
    return pd.read_csv(_DATASET_DIR / "validation.csv")


def load_test() -> pd.DataFrame:
    """Load test.csv (8,817 rows). Outcome columns are blank (withheld)."""
    _ensure_extracted()
    return pd.read_csv(_DATASET_DIR / "test.csv")


def load_queries() -> pd.DataFrame:
    """Load intervention_queries.csv (900 rows) for Deliverable C."""
    return pd.read_csv(_DATASET_DIR / "intervention_queries.csv")


def load_cohort_definitions() -> pd.DataFrame:
    """Load cohort_week_definitions.csv and parse dates."""
    df = pd.read_csv(_DATASET_DIR / "cohort_week_definitions.csv")
    df["start_date"] = pd.to_datetime(df["start_date"])
    df["end_date"] = pd.to_datetime(df["end_date"])
    return df


def load_submission_b_template() -> pd.DataFrame:
    """Load the 169-row submission B template (the 13x13 grid to fill)."""
    return pd.read_csv(_DATASET_DIR / "submission_B_template.csv")
