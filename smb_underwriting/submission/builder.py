"""Submission file builders for Deliverables A, B, and C."""
from __future__ import annotations

import numpy as np
import pandas as pd


def build_submission_a(
    applicant_ids: pd.Series,
    decisions: np.ndarray,
    predicted_pd: np.ndarray,
    pd_lower_90: np.ndarray,
    pd_upper_90: np.ndarray,
) -> pd.DataFrame:
    """Build submission_A_decisions.csv.

    Parameters
    ----------
    applicant_ids   Series of applicant_id strings (val + test, 13,306 rows).
    decisions       Binary array: 1=approve, 0=decline.
    predicted_pd    Calibrated PD point estimates in [0, 1].
    pd_lower_90     Lower bound of 90% interval; must be <= predicted_pd.
    pd_upper_90     Upper bound of 90% interval; must be >= predicted_pd.
    """
    df = pd.DataFrame({
        "applicant_id": applicant_ids.values,
        "decision": decisions.astype(int),
        "predicted_pd": predicted_pd,
        "pd_lower_90": pd_lower_90,
        "pd_upper_90": pd_upper_90,
    })
    _validate_intervals(df, "pd_lower_90", "predicted_pd", "pd_upper_90")
    return df


def build_submission_b(cdr_grid: pd.DataFrame) -> pd.DataFrame:
    """Build submission_B_trajectory.csv from a pre-computed CDR grid.

    Parameters
    ----------
    cdr_grid
        DataFrame with columns: cohort_week, loan_age_weeks,
        cumulative_default_rate, cdr_lower_90, cdr_upper_90.
        Produced by creditml.survival.trajectory.build_cdr_grid_with_ci().
    """
    required = {"cohort_week", "loan_age_weeks", "cumulative_default_rate",
                "cdr_lower_90", "cdr_upper_90"}
    missing = required - set(cdr_grid.columns)
    if missing:
        raise ValueError(f"cdr_grid is missing columns: {missing}")

    df = cdr_grid[list(required)].copy()
    _validate_intervals(df, "cdr_lower_90", "cumulative_default_rate", "cdr_upper_90")
    _validate_monotone(df)
    return df.sort_values(["cohort_week", "loan_age_weeks"]).reset_index(drop=True)


def build_submission_c(
    query_ids: pd.Series,
    predicted_pd_cf: np.ndarray,
    pd_cf_lower_90: np.ndarray,
    pd_cf_upper_90: np.ndarray,
) -> pd.DataFrame:
    """Build submission_C_counterfactuals.csv.

    Parameters
    ----------
    query_ids       Series of query_id strings (900 rows).
    predicted_pd_cf Interventional PD estimates in [0, 1].
    pd_cf_lower_90  Lower bound of 90% interval.
    pd_cf_upper_90  Upper bound of 90% interval.
    """
    df = pd.DataFrame({
        "query_id": query_ids.values,
        "predicted_pd_cf": predicted_pd_cf,
        "pd_cf_lower_90": pd_cf_lower_90,
        "pd_cf_upper_90": pd_cf_upper_90,
    })
    _validate_intervals(df, "pd_cf_lower_90", "predicted_pd_cf", "pd_cf_upper_90")
    return df


# --- Internal helpers ---

def _validate_intervals(df: pd.DataFrame, lower: str, mid: str, upper: str) -> None:
    lo, m, hi = df[lower].values, df[mid].values, df[upper].values
    bad = ~((lo <= m + 1e-9) & (m <= hi + 1e-9))
    if bad.any():
        raise ValueError(
            f"{bad.sum()} rows violate {lower} <= {mid} <= {upper}. "
            "Check your interval construction."
        )


def _validate_monotone(df: pd.DataFrame) -> None:
    bad_cohorts = []
    for cohort, g in df.groupby("cohort_week"):
        cdrs = g.sort_values("loan_age_weeks")["cumulative_default_rate"].values
        if np.any(np.diff(cdrs) < -1e-9):
            bad_cohorts.append(cohort)
    if bad_cohorts:
        raise ValueError(
            f"CDR is non-monotone in cohort(s): {bad_cohorts}. "
            "Apply np.maximum.accumulate() within each cohort."
        )
