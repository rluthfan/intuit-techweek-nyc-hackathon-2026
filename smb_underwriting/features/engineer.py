"""Feature engineering for the SMB underwriting dataset.

Transforms raw columns into model-ready features.  All transformations must be
fit on training data only and applied identically to val/test.

Key steps
---------
1. Bank feed missingness indicator (has_linked_bank_feed is already present but
   bank feed columns need explicit null flags before imputation).
2. Prior loan default rate (prior_loans_default_count / max(prior_loans_count, 1)).
3. Requested amount relative to revenue (already in dataset as
   requested_amount_to_observed_revenue, but we recompute to handle nulls).
4. Application timing features from application_timestamp.
5. Null-safe ratios: clamp denominators to avoid div/0.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from smb_underwriting.data.schema import BANK_FEED, FEATURE_COLS


class SMBFeatureEngineer(BaseEstimator, TransformerMixin):
    """Sklearn-compatible transformer for the SMB underwriting dataset.

    Produces a clean, model-ready DataFrame with engineered features.
    Fit on training data; call transform on val/test.

    Parameters
    ----------
    impute_bank_feed : bool
        If True, impute bank feed nulls (median for continuous, 0 for counts).
        Missing bank feed rows are flagged with a binary indicator first.
    add_ratio_features : bool
        If True, add derived ratio features (default_rate_history, etc.).
    """

    BANK_FEED_CONTINUOUS = [
        "observed_monthly_revenue_avg_3mo", "observed_revenue_trend_3mo",
        "observed_revenue_volatility", "observed_cash_balance_p10",
        "payroll_regularity_score",
    ]
    BANK_FEED_COUNTS = ["observed_overdraft_count_3mo"]

    def __init__(self, impute_bank_feed: bool = True, add_ratio_features: bool = True):
        self.impute_bank_feed = impute_bank_feed
        self.add_ratio_features = add_ratio_features

    def fit(self, X: pd.DataFrame, y=None) -> "SMBFeatureEngineer":
        if self.impute_bank_feed:
            self._bank_feed_medians = {
                col: X[col].median()
                for col in self.BANK_FEED_CONTINUOUS
                if col in X.columns
            }
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()

        # Bank feed null indicators (before imputation)
        for col in self.BANK_FEED_CONTINUOUS + self.BANK_FEED_COUNTS:
            if col in df.columns:
                df[f"{col}_missing"] = df[col].isna().astype(int)

        if self.impute_bank_feed:
            for col, med in self._bank_feed_medians.items():
                if col in df.columns:
                    df[col] = df[col].fillna(med)
            for col in self.BANK_FEED_COUNTS:
                if col in df.columns:
                    df[col] = df[col].fillna(0)

        if self.add_ratio_features:
            # Historical default rate on prior loans
            if "prior_loans_count" in df.columns and "prior_loans_default_count" in df.columns:
                denom = df["prior_loans_count"].clip(lower=1)
                df["prior_default_rate"] = df["prior_loans_default_count"] / denom

            # Requested amount as fraction of observed monthly revenue
            if (
                "requested_amount" in df.columns
                and "observed_monthly_revenue_avg_3mo" in df.columns
            ):
                denom = df["observed_monthly_revenue_avg_3mo"].clip(lower=1)
                df["amount_to_monthly_revenue"] = df["requested_amount"] / denom

            # Days since last external decline (null → very large → encode as 0 risk signal)
            if "days_since_last_external_decline" in df.columns:
                df["has_prior_external_decline"] = df["days_since_last_external_decline"].notna().astype(int)
                df["days_since_last_external_decline"] = df["days_since_last_external_decline"].fillna(9999)

        return df

    def get_feature_names_out(self, input_features=None) -> list[str]:
        """Return list of output column names (for pipeline compatibility)."""
        # Will be correct after transform is called; placeholder here
        return FEATURE_COLS
