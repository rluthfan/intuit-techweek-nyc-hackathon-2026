"""SMBWoEPipeline — full preprocessing for the SMB underwriting dataset.

Orchestrates:
  1. SMBFeatureEngineer  — bank feed null indicators, ratio features
  2. optbinning.BinningProcess(metric='woe') — supervised optimal binning
     + Weight of Evidence encoding for all features

Reuses existing components:
  - smb_underwriting.features.engineer.SMBFeatureEngineer
  - optbinning.BinningProcess (sklearn-compatible)
  - smb_underwriting.data.schema column groups / constants
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from optbinning import BinningProcess

from smb_underwriting.data.schema import CATEGORICAL_COLS, FEATURE_COLS, OUTCOME
from smb_underwriting.features.engineer import SMBFeatureEngineer

_SKIP_COLS = set(OUTCOME) | {
    "application_timestamp", "business_id", "applicant_id",
    "prior_decision", "observation_status", "month",
}


class SMBWoEPipeline(BaseEstimator, TransformerMixin):
    """Full preprocessing pipeline: engineer → optimal-binning → WoE.

    Parameters
    ----------
    max_n_bins : int
        Maximum number of bins per feature (passed to BinningProcess).
    min_bin_size : float
        Minimum fraction of samples per bin.
    iv_threshold : float
        Features with Information Value < iv_threshold are excluded from the
        output of transform().  Set to 0.0 to keep all.
    metric_missing : float
        WoE value assigned to missing rows in transform().  Default 0.0
        (global WoE prior).

    Attributes (after fit)
    ----------------------
    engineer_ : SMBFeatureEngineer
        Fitted feature engineer.
    bp_ : BinningProcess
        Fitted optimal binning model.
    feature_iv_ : pd.Series
        IV per feature, sorted descending.
    selected_features_ : list[str]
        Features passing iv_threshold, in IV-descending order.
    feature_names_out_ : list[str]
        Alias for selected_features_ (sklearn convention).
    all_features_ : list[str]
        All features fed to BinningProcess (before IV filter).
    """

    def __init__(
        self,
        max_n_bins: int = 8,
        min_bin_size: float = 0.05,
        iv_threshold: float = 0.02,
        metric_missing: float = 0.0,
    ):
        self.max_n_bins = max_n_bins
        self.min_bin_size = min_bin_size
        self.iv_threshold = iv_threshold
        self.metric_missing = metric_missing

    # ------------------------------------------------------------------
    def fit(
        self,
        X: pd.DataFrame,
        y: pd.Series | np.ndarray,
    ) -> "SMBWoEPipeline":
        y = pd.to_numeric(pd.Series(y, index=X.index), errors="coerce").fillna(0)

        # Step 1 — feature engineering
        self.engineer_ = SMBFeatureEngineer(impute_bank_feed=True, add_ratio_features=True)
        X_eng = self.engineer_.fit_transform(X)

        # Step 2 — determine feature columns (ordered, reproducible)
        all_cols, cat_vars = self._select_columns(X_eng)
        self.all_features_ = all_cols
        self._cat_vars = cat_vars

        # Step 3 — fit BinningProcess
        self.bp_ = BinningProcess(
            variable_names=all_cols,
            categorical_variables=cat_vars,
            max_n_bins=self.max_n_bins,
            min_bin_size=self.min_bin_size,
            n_jobs=1,
        )
        self.bp_.fit(X_eng[all_cols], y.values)

        # Step 4 — IV table and IV filter
        summ = self.bp_.summary()
        iv = (
            summ.set_index("name")["iv"]
            .astype(float)
            .sort_values(ascending=False)
        )
        self.feature_iv_ = iv
        self.selected_features_ = list(iv[iv >= self.iv_threshold].index)
        self.feature_names_out_ = self.selected_features_
        return self

    # ------------------------------------------------------------------
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if not hasattr(self, "bp_"):
            raise RuntimeError("Call fit() before transform().")

        X_eng = self.engineer_.transform(X)
        X_woe: pd.DataFrame = self.bp_.transform(
            X_eng[self.all_features_],
            metric="woe",
            metric_missing=self.metric_missing,
        )
        if not isinstance(X_woe, pd.DataFrame):
            X_woe = pd.DataFrame(X_woe, columns=self.all_features_, index=X_eng.index)
        else:
            X_woe.index = X_eng.index

        return X_woe[self.selected_features_]

    # ------------------------------------------------------------------
    def fit_transform(self, X: pd.DataFrame, y=None, **fit_params) -> pd.DataFrame:
        return self.fit(X, y, **fit_params).transform(X)

    # ------------------------------------------------------------------
    def iv_table(self, top_n: int | None = None) -> pd.DataFrame:
        """Return a formatted IV table for reporting.

        Merges pipeline summary with WoE quality metrics from BinningProcess.
        """
        summ = self.bp_.summary()[["name", "dtype", "n_bins", "iv", "gini", "quality_score"]]
        summ = summ.rename(columns={"name": "feature"})
        summ["iv"] = summ["iv"].astype(float).round(4)
        summ["gini"] = summ["gini"].astype(float).round(4)
        summ["selected"] = summ["feature"].isin(self.selected_features_)
        summ = summ.sort_values("iv", ascending=False).reset_index(drop=True)
        return summ if top_n is None else summ.head(top_n)

    # ------------------------------------------------------------------
    @staticmethod
    def _select_columns(X_eng: pd.DataFrame) -> tuple[list[str], list[str]]:
        """Return (all_feature_cols, categorical_variable_names) from engineered DataFrame."""
        cat_set = set(CATEGORICAL_COLS)
        all_cols: list[str] = []
        cat_vars: list[str] = []

        for col in X_eng.columns:
            if col in _SKIP_COLS:
                continue
            all_cols.append(col)
            if col in cat_set:
                cat_vars.append(col)

        return all_cols, cat_vars
