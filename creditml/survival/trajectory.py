"""CDR trajectory generation for Deliverable B.

Builds the 13x13 grid:
    CDR(cohort_week=w, loan_age_weeks=a) = mean over approved cohort-w loans of
        [1 - S(7*a | X)]

where S is the fitted survival function.

Monotonicity (non-decreasing CDR within each cohort) is enforced via cumulative
maximum — this is guaranteed by a proper survival function but can drift due to
averaging and model approximation.

Bootstrap confidence intervals are produced by resampling each cohort's approved
loans with replacement and re-averaging the survival curves.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from creditml.survival.models import WeibullSurvivalModel


def build_cdr_grid(
    model: "WeibullSurvivalModel",
    approved_df: pd.DataFrame,
    feature_cols: list[str],
    cohort_col: str = "cohort_week",
    n_cohorts: int = 13,
    n_ages: int = 13,
) -> pd.DataFrame:
    """Compute the CDR grid without confidence intervals.

    Parameters
    ----------
    model
        Fitted survival model with a `survival_at(X, times)` method.
    approved_df
        DataFrame of approved loans with cohort_col and feature_cols.
    feature_cols
        Feature columns to pass to the model.
    cohort_col
        Column identifying which cohort week each loan belongs to.

    Returns
    -------
    pd.DataFrame with columns: cohort_week, loan_age_weeks, cumulative_default_rate.
    """
    times = [7.0 * a for a in range(1, n_ages + 1)]
    rows = []

    for cohort in range(1, n_cohorts + 1):
        mask = approved_df[cohort_col] == cohort
        cohort_X = approved_df.loc[mask, feature_cols]

        if len(cohort_X) == 0:
            cdrs = [0.0] * n_ages
        else:
            sf = model.survival_at(cohort_X, times=times)  # shape (n_rows, n_ages)
            cdrs_raw = (1.0 - sf).mean(axis=0).values
            cdrs = np.maximum.accumulate(cdrs_raw).tolist()

        for age_idx, cdr in enumerate(cdrs, start=1):
            rows.append({
                "cohort_week": cohort,
                "loan_age_weeks": age_idx,
                "cumulative_default_rate": float(cdr),
            })

    return pd.DataFrame(rows)


def build_cdr_grid_with_ci(
    model: "WeibullSurvivalModel",
    approved_df: pd.DataFrame,
    feature_cols: list[str],
    cohort_col: str = "cohort_week",
    n_cohorts: int = 13,
    n_ages: int = 13,
    n_bootstrap: int = 200,
    coverage: float = 0.90,
    random_state: int = 42,
) -> pd.DataFrame:
    """Compute the CDR grid with bootstrap 90% confidence intervals.

    For each cohort, resamples the approved loans with replacement `n_bootstrap`
    times, averages the survival curve each time, and reports percentile CIs.

    Returns
    -------
    pd.DataFrame with columns:
        cohort_week, loan_age_weeks,
        cumulative_default_rate, cdr_lower_90, cdr_upper_90.
    """
    rng = np.random.default_rng(random_state)
    alpha = (1.0 - coverage) / 2.0
    times = [7.0 * a for a in range(1, n_ages + 1)]
    rows = []

    for cohort in range(1, n_cohorts + 1):
        mask = approved_df[cohort_col] == cohort
        cohort_X = approved_df.loc[mask, feature_cols].reset_index(drop=True)
        n = len(cohort_X)

        if n == 0:
            for age_idx in range(1, n_ages + 1):
                rows.append({
                    "cohort_week": cohort,
                    "loan_age_weeks": age_idx,
                    "cumulative_default_rate": 0.0,
                    "cdr_lower_90": 0.0,
                    "cdr_upper_90": 0.0,
                })
            continue

        # Point estimate
        sf_point = model.survival_at(cohort_X, times=times)
        cdr_point = np.maximum.accumulate((1.0 - sf_point).mean(axis=0).values)

        # Bootstrap CDR curves: shape (n_bootstrap, n_ages)
        boot_cdrs = np.empty((n_bootstrap, n_ages))
        for b in range(n_bootstrap):
            idx = rng.integers(0, n, size=n)
            sf_boot = model.survival_at(cohort_X.iloc[idx], times=times)
            boot_cdrs[b] = np.maximum.accumulate((1.0 - sf_boot).mean(axis=0).values)

        lower = np.quantile(boot_cdrs, alpha, axis=0)
        upper = np.quantile(boot_cdrs, 1.0 - alpha, axis=0)

        # Enforce CI ordering and monotonicity
        lower = np.minimum(lower, cdr_point)
        upper = np.maximum(upper, cdr_point)
        lower = np.maximum.accumulate(lower)
        upper = np.maximum.accumulate(upper)

        for age_idx in range(1, n_ages + 1):
            rows.append({
                "cohort_week": cohort,
                "loan_age_weeks": age_idx,
                "cumulative_default_rate": float(cdr_point[age_idx - 1]),
                "cdr_lower_90": float(lower[age_idx - 1]),
                "cdr_upper_90": float(upper[age_idx - 1]),
            })

    return pd.DataFrame(rows)
