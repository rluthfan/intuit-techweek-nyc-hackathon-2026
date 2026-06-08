"""Cohort week assignment from application_timestamp."""
from __future__ import annotations

import pandas as pd

from smb_underwriting.data.loader import load_cohort_definitions


def assign_cohort_week(timestamps: pd.Series) -> pd.Series:
    """Map application timestamps to cohort_week (1-13).

    Returns an Int64 Series with NaN for timestamps outside all cohort windows
    (training data will mostly be NaN; only val/test cohorts are 1-13).
    """
    cohorts = load_cohort_definitions()
    ts = pd.to_datetime(timestamps)
    result = pd.Series(pd.NA, index=timestamps.index, dtype="Int64")

    for _, row in cohorts.iterrows():
        mask = (ts >= row["start_date"]) & (ts <= row["end_date"])
        result[mask] = int(row["cohort_week"])

    return result
