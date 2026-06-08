"""Profit-optimal lending policy for the SMB Underwriting Challenge.

Exact NPV formulation from the challenge brief:

    max_d  E[ sum_i  d(x_i) * NPV_i ]

    NPV_i = F_i + R_i * r * T/365                          if y_i = 0 (repaid)
    NPV_i = F_i + D_i * (t_i* - 1) + rec_i - R_i          if y_i = 1 (default at day t_i*)

    R_i  = requested_amount
    r    = 0.35   (APR)
    T    = 60     (loan term in days)
    D_i  = R_i * (1 + r*T/365) / T   (daily ACH draw)
    F_i  = 0.03 * R_i                 (origination fee)

Decision rule: approve iff E[NPV_i] > 0, where the expectation integrates over
the unknown default outcome and default timing.  The break-even PD threshold is
amount-dependent and also depends on the estimated average days-to-default and
average recovery amount, which are calibrated from training data.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from smb_underwriting.data.schema import APR, LOAN_TERM_DAYS, ORIGINATION_FEE_RATE

# ---------------------------------------------------------------------------
# Loan mechanics
# ---------------------------------------------------------------------------

def origination_fee(amount: float | np.ndarray) -> float | np.ndarray:
    """F_i = 0.03 * R_i"""
    return ORIGINATION_FEE_RATE * amount


def daily_draw(
    amount: float | np.ndarray,
    apr: float = APR,
    term_days: int = LOAN_TERM_DAYS,
) -> float | np.ndarray:
    """Daily ACH draw amount.

    D_i = R_i * (1 + r*T/365) / T

    This is the equal daily payment that fully repays principal + interest
    over T days.
    """
    return amount * (1.0 + apr * term_days / 365.0) / term_days


# ---------------------------------------------------------------------------
# Per-loan NPV
# ---------------------------------------------------------------------------

def npv_repaid(
    amount: float | np.ndarray,
    apr: float = APR,
    term_days: int = LOAN_TERM_DAYS,
) -> float | np.ndarray:
    """NPV to lender when loan is fully repaid.

    NPV_i = F_i + R_i * r * T/365
          = origination_fee + total_interest
    """
    return origination_fee(amount) + amount * apr * (term_days / 365.0)


def npv_default(
    amount: float | np.ndarray,
    days_to_default: float | np.ndarray,
    recovery_amount: float | np.ndarray,
    apr: float = APR,
    term_days: int = LOAN_TERM_DAYS,
) -> float | np.ndarray:
    """Realized NPV to lender when loan defaults at day t*.

    NPV_i = F_i + D_i * (t_i* - 1) + rec_i - R_i

    The lender receives:
      - F_i        : origination fee (collected upfront)
      - D_i*(t*-1) : daily draws received before the default event
      - rec_i      : post-default recovery proceeds
    And loses:
      - R_i        : the disbursed principal
    """
    D = daily_draw(amount, apr, term_days)
    return origination_fee(amount) + D * (days_to_default - 1) + recovery_amount - amount


# ---------------------------------------------------------------------------
# Expected NPV and decision policy
# ---------------------------------------------------------------------------

def expected_npv(
    pd: float | np.ndarray,
    amount: float | np.ndarray,
    avg_days_to_default: float,
    avg_recovery_amount: float | np.ndarray,
    apr: float = APR,
    term_days: int = LOAN_TERM_DAYS,
) -> float | np.ndarray:
    """Expected NPV for approving a loan.

    E[NPV_i] = (1 - PD) * NPV_repaid + PD * E[NPV_default]

    Parameters
    ----------
    pd
        Predicted probability of default in [0, 1].
    amount
        Requested loan amount in dollars.
    avg_days_to_default
        Estimated average day-of-default among defaulting loans.
        Calibrate from training data: train[train.default_flag==1].days_to_default.mean()
    avg_recovery_amount
        Estimated average post-default recovery in dollars.
        Calibrate from training data: train[train.default_flag==1].final_recovered_amount.mean()
        Can also be passed as an array (per-applicant estimate).
    """
    npv_r = npv_repaid(amount, apr, term_days)
    npv_d = npv_default(amount, avg_days_to_default, avg_recovery_amount, apr, term_days)
    return (1.0 - pd) * npv_r + pd * npv_d


def approval_threshold(
    amount: float | np.ndarray,
    avg_days_to_default: float,
    avg_recovery_amount: float | np.ndarray = 0.0,
    apr: float = APR,
    term_days: int = LOAN_TERM_DAYS,
) -> float | np.ndarray:
    """Break-even PD threshold: maximum PD at which E[NPV] >= 0.

    Solves (1 - pd) * npv_r + pd * npv_d = 0  =>  pd = npv_r / (npv_r - npv_d)

    Approve iff predicted_pd < approval_threshold(requested_amount, ...).

    The threshold is amount-dependent: smaller loans tolerate higher PD because
    the principal-at-risk is smaller relative to the fee earned.
    """
    npv_r = npv_repaid(amount, apr, term_days)
    npv_d = npv_default(amount, avg_days_to_default, avg_recovery_amount, apr, term_days)
    denom = npv_r - npv_d
    # Guard against degenerate case where repaid NPV == default NPV
    if np.isscalar(denom):
        if abs(denom) < 1e-8:
            return 0.5
    return np.clip(npv_r / denom, 0.0, 1.0)


def make_decisions(
    predicted_pd: np.ndarray,
    amounts: np.ndarray,
    avg_days_to_default: float,
    avg_recovery_rate: float = 0.0,
    avg_recovery_amount: float | np.ndarray | None = None,
    apr: float = APR,
    term_days: int = LOAN_TERM_DAYS,
) -> np.ndarray:
    """Approve (1) or decline (0) each applicant based on expected NPV > 0.

    Prefer avg_recovery_rate (fraction of amount) over avg_recovery_amount (flat
    dollar average).  A flat dollar average distorts break-even thresholds for
    loans far from the portfolio mean — small loans look artificially profitable
    to default because the fixed recovery swamps the small principal.

    Returns np.ndarray of int (0 or 1), shape (n,).
    """
    if avg_recovery_amount is None:
        avg_recovery_amount = avg_recovery_rate * amounts
    threshold = approval_threshold(
        amounts, avg_days_to_default, avg_recovery_amount, apr, term_days
    )
    return (predicted_pd < threshold).astype(int)


# ---------------------------------------------------------------------------
# Validation-set evaluation
# ---------------------------------------------------------------------------

def realized_npv(
    amount: np.ndarray,
    default_flag: np.ndarray,
    days_to_default: np.ndarray,
    recovery_amount: np.ndarray,
    apr: float = APR,
    term_days: int = LOAN_TERM_DAYS,
) -> np.ndarray:
    """Compute the exact realized NPV for each loan using observed outcomes.

    Only usable on validation/training data where outcomes are known.
    Used in threshold_sweep() to compute actual portfolio profitability.
    """
    npv_r = npv_repaid(amount, apr, term_days)
    npv_d = npv_default(amount, days_to_default, recovery_amount, apr, term_days)
    return np.where(default_flag.astype(bool), npv_d, npv_r)


def threshold_sweep(
    predicted_pd: np.ndarray,
    amounts: np.ndarray,
    true_default: np.ndarray,
    days_to_default_obs: np.ndarray,
    recovery_obs: np.ndarray,
    n_thresholds: int = 200,
    apr: float = APR,
    term_days: int = LOAN_TERM_DAYS,
) -> pd.DataFrame:
    """Sweep a flat PD threshold and compute realised + expected portfolio NPV.

    Uses observed defaults to compute the true realised portfolio value at each
    threshold level — only valid on the validation set where outcomes are known.

    Returns
    -------
    pd.DataFrame with columns:
        threshold, n_approved, approval_rate,
        realised_portfolio_npv, expected_portfolio_npv.
    """
    thresholds = np.linspace(0.0, 1.0, n_thresholds)
    rows = []

    npv_each = realized_npv(amounts, true_default, days_to_default_obs, recovery_obs, apr, term_days)
    avg_t = float(days_to_default_obs[true_default.astype(bool)].mean()) if true_default.any() else 30.0
    avg_rec = float(recovery_obs[true_default.astype(bool)].mean()) if true_default.any() else 0.0

    for t in thresholds:
        approved = predicted_pd < t
        if not approved.any():
            rows.append({
                "threshold": t, "n_approved": 0, "approval_rate": 0.0,
                "realised_portfolio_npv": 0.0, "expected_portfolio_npv": 0.0,
            })
            continue

        realised = float(npv_each[approved].sum())
        expected = float(
            expected_npv(predicted_pd[approved], amounts[approved], avg_t, avg_rec, apr, term_days).sum()
        )
        rows.append({
            "threshold": t,
            "n_approved": int(approved.sum()),
            "approval_rate": float(approved.mean()),
            "realised_portfolio_npv": realised,
            "expected_portfolio_npv": expected,
        })

    return pd.DataFrame(rows)
