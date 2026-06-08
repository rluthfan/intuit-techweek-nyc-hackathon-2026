from __future__ import annotations

from typing import Optional, Tuple, Union
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

class SmoothedTargetEncoder(BaseEstimator, TransformerMixin):
    """
    Target-rate encoder with additive smoothing and rare level grouping.

    Parameters
    ----------
    alpha : float, default=20.0
        Smoothing strength. Larger alpha shrinks level rates towards the global mean.
    min_count : int, default=20
        Levels with frequency < min_count are grouped into `rare_label`.
    treat_na_as_category : bool, default=True
        If True, NaN is treated as its own category "__MISSING__".
    rare_label : str, default="__RARE__"
        Label used to group rare levels.
    """

    def __init__(self,
                 alpha: float = 20.0,
                 min_count: int = 20,
                 treat_na_as_category: bool = True,
                 rare_label: str = "__RARE__"):
        self.alpha = alpha
        self.min_count = min_count
        self.treat_na_as_category = treat_na_as_category
        self.rare_label = rare_label

    def fit(self, X: Union[pd.Series, pd.DataFrame], y: Union[pd.Series, np.ndarray]):
        X = self._to_series(X)
        y = pd.to_numeric(pd.Series(y), errors="coerce").reindex(X.index)

        s = X.copy()
        if self.treat_na_as_category:
            s = s.fillna("__MISSING__")

        counts = s.value_counts(dropna=False)
        rare_levels = set(counts[counts < self.min_count].index.tolist())
        if rare_levels:
            s = s.apply(lambda v: self.rare_label if v in rare_levels else v)

        df = pd.DataFrame({"level": s, "y": y}).dropna(subset=["y"])
        if df.empty:
            self.mapping_ = pd.DataFrame(columns=["level","count","target_sum","target_rate","encoded"])
            self.global_rate_ = np.nan
            self.fitted_levels_ = set()
            return self

        global_rate = df["y"].mean()
        agg = df.groupby("level")["y"].agg(["count", "sum"]).rename(columns={"sum":"target_sum"})
        agg["target_rate"] = agg["target_sum"] / agg["count"]
        agg["encoded"] = (agg["target_sum"] + self.alpha * global_rate) / (agg["count"] + self.alpha)
        self.mapping_ = agg.reset_index().rename(columns={"level":"level"})
        self.global_rate_ = float(global_rate)
        self.fitted_levels_ = set(self.mapping_["level"].tolist())
        return self

    def transform(self, X: Union[pd.Series, pd.DataFrame]) -> pd.Series:
        self._check_is_fitted()
        X = self._to_series(X)

        s = X.copy()
        if self.treat_na_as_category:
            s = s.fillna("__MISSING__")
        s = s.apply(lambda v: self.rare_label if v not in self.fitted_levels_ else v)

        encoded_map = self.mapping_.set_index("level")["encoded"]
        out = s.map(encoded_map)
        # Unseen levels -> shrink to global_rate (fully smoothed)
        out = out.fillna(self.global_rate_)
        return out

    # --- utilities ---

    def _to_series(self, X: Union[pd.Series, pd.DataFrame]) -> pd.Series:
        if isinstance(X, pd.Series):
            return X
        elif isinstance(X, pd.DataFrame):
            if X.shape[1] != 1:
                raise ValueError("SmoothedTargetEncoder expects a single column Series or a single-column DataFrame.")
            return X.iloc[:,0]
        else:
            raise TypeError(f"Unsupported type {type(X)}. Pass a pandas Series or single-column DataFrame.")

    def _check_is_fitted(self):
        if not hasattr(self, "mapping_"):
            raise AttributeError("This SmoothedTargetEncoder instance is not fitted yet. Call 'fit' first.")