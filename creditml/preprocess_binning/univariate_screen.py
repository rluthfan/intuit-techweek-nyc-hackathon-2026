from __future__ import annotations

from typing import Dict, List, Optional, Tuple, Union
import math
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator

from .encoder import SmoothedTargetEncoder
from sklearn.metrics import roc_auc_score

# ------------------- small utilities -------------------

def _coerce_numeric(x: Union[pd.Series, np.ndarray]) -> pd.Series:
    return pd.to_numeric(pd.Series(x), errors="coerce")

def _is_categorical(s: pd.Series, low_cardinality_threshold: int) -> bool:
    if pd.api.types.is_object_dtype(s) or pd.api.types.is_categorical_dtype(s):
        return True
    nunique = s.dropna().nunique()
    return nunique <= low_cardinality_threshold

def _auc_gini_signed(y: Union[pd.Series, np.ndarray],
                     score: Union[pd.Series, np.ndarray]) -> Tuple[float, float, int, int]:
    y = _coerce_numeric(y)
    score = _coerce_numeric(score).reindex(y.index)
    mask = y.notna() & score.notna()
    yv = y[mask].values; sv = score[mask].values
    n = int(mask.sum())
    if n == 0 or len(np.unique(yv)) != 2 or len(np.unique(sv)) < 2:
        return (np.nan, np.nan, 0, n)
    auc = roc_auc_score(yv, sv)
    gini = 2*auc - 1
    sign = 0 if (np.isnan(gini) or gini == 0) else (1 if gini > 0 else -1)
    return (auc, gini, sign, n)

def _spearman(y: pd.Series, x: pd.Series) -> Tuple[float, int]:
    y = _coerce_numeric(y); x = _coerce_numeric(x).reindex(y.index)
    mask = y.notna() & x.notna()
    if not mask.any():
        return (np.nan, 0)
    yr = y[mask].rank(method="average"); xr = x[mask].rank(method="average")
    if yr.nunique() < 2 or xr.nunique() < 2:
        return (np.nan, int(mask.sum()))
    rho = np.corrcoef(yr.values, xr.values)[0, 1]
    return (float(rho), int(mask.sum()))

def _monotonicity_bins(x: pd.Series, y: pd.Series, n_bins: int = 10):
    x = _coerce_numeric(x); y = _coerce_numeric(y).reindex(x.index)
    mask = x.notna() & y.notna()
    if mask.sum() < max(20, n_bins):
        return (np.nan, "insufficient", np.nan)
    try:
        binned = pd.qcut(x[mask], q=min(n_bins, x[mask].nunique()), labels=False, duplicates="drop")
    except ValueError:
        return (np.nan, "insufficient", np.nan)
    tmp = pd.DataFrame({"bin": binned, "y": y[mask]})
    rate = tmp.groupby("bin")["y"].mean()
    if rate.nunique() < 2:
        return (1.0, "flat", 0.0)
    diffs = np.diff(rate.values)
    signs = np.sign(diffs[~np.isnan(diffs)])
    nonzero = signs[signs != 0]
    if len(nonzero) == 0:
        return (1.0, "flat", 0.0)
    all_pos = np.all(nonzero > 0); all_neg = np.all(nonzero < 0)
    rho_bins = np.corrcoef(np.arange(len(rate)), rate.rank(method="average"))[0,1]
    if all_pos: return (1.0, "increasing", float(rho_bins))
    if all_neg: return (1.0, "decreasing", float(rho_bins))
    return (0.0, "non-monotonic", float(rho_bins))

# ------------------- Base class -------------------

class BaseUnivariateScreener(BaseEstimator):
    """
    Base class providing common configuration and helpers for univariate screening.
    Subclasses implement `_screen_one` (per variable) and `fit`.
    """

    def __init__(self,
                 predictors: List[str],
                 categorical: Optional[List[str]] = None,
                 infer_categorical: bool = True,
                 low_cardinality_threshold: int = 20,
                 treat_na_as_category: bool = True,
                 smoothing_alpha: float = 20.0,
                 min_level_count: int = 20,
                 n_bins: int = 10,
                 compute_monotonicity: bool = True,
                 make_positive: bool = True):
        self.predictors = predictors
        self.categorical = categorical
        self.infer_categorical = infer_categorical
        self.low_cardinality_threshold = low_cardinality_threshold
        self.treat_na_as_category = treat_na_as_category
        self.smoothing_alpha = smoothing_alpha
        self.min_level_count = min_level_count
        self.n_bins = n_bins
        self.compute_monotonicity = compute_monotonicity
        self.make_positive = make_positive

    def _infer_categorical_set(self, df: pd.DataFrame) -> set:
        cat = set(self.categorical or [])
        if self.infer_categorical:
            for col in self.predictors:
                if col in cat: continue
                if _is_categorical(df[col], self.low_cardinality_threshold):
                    cat.add(col)
        return cat

    def _encode_if_categorical(self, s: pd.Series, y: pd.Series) -> Tuple[pd.Series, Optional[SmoothedTargetEncoder]]:
        if self._is_cat(col_name=None, series=s):
            enc = SmoothedTargetEncoder(alpha=self.smoothing_alpha,
                                        min_count=self.min_level_count,
                                        treat_na_as_category=self.treat_na_as_category)
            enc.fit(s, y)
            return enc.transform(s), enc
        else:
            return _coerce_numeric(s), None

    def _is_cat(self, col_name: Optional[str], series: Optional[pd.Series]) -> bool:
        if col_name is not None:
            return col_name in self.categorical_set_
        return _is_categorical(series, self.low_cardinality_threshold)

    def _monotonicity(self, s: pd.Series, y: pd.Series):
        if not self.compute_monotonicity or self._is_cat(None, s):
            return (np.nan, "n/a", np.nan)
        return _monotonicity_bins(s, y, n_bins=self.n_bins)

# ------------------- Binary target screener -------------------

class BinaryUnivariateScreener(BaseUnivariateScreener):
    """
    Univariate screener for a single binary target.

    After `fit(df, y, mask_train)`, attributes:
        - results_: DataFrame with metrics per variable
        - encoders_: dict of fitted SmoothedTargetEncoder for categorical vars
    """

    def __init__(self, target: str, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.target = target

    def fit(self, df: pd.DataFrame, mask_train: Optional[pd.Series] = None):
        train = df.loc[mask_train].copy() if mask_train is not None else df.copy()
        y = _coerce_numeric(train[self.target])
        self.categorical_set_ = self._infer_categorical_set(train)
        self.encoders_ = {}
        rows = []

        for col in self.predictors:
            s_raw = train[col]
            if col in self.categorical_set_:
                enc = SmoothedTargetEncoder(alpha=self.smoothing_alpha,
                                            min_count=self.min_level_count,
                                            treat_na_as_category=self.treat_na_as_category)
                enc.fit(s_raw, y)
                score = enc.transform(s_raw)
                self.encoders_[col] = enc
                n_levels = int(enc.mapping_.shape[0]) if hasattr(enc, "mapping_") and not enc.mapping_.empty else 0
                var_type = "categorical"
            else:
                score = _coerce_numeric(s_raw)
                n_levels = np.nan
                var_type = "continuous"

            auc, gini_signed, sign, n = _auc_gini_signed(y, score)
            gini = abs(gini_signed) if self.make_positive and not math.isnan(gini_signed) else gini_signed
            rho, _ = _spearman(y, score)
            dir_txt = "higher=worse" if sign == 1 else ("higher=better" if sign == -1 else "undefined")
            rec_sign = float(sign) if sign in (-1,1) else (float(np.sign(rho)) if not math.isnan(rho) and rho != 0 else np.nan)
            mono, mono_dir, rho_bins = (np.nan, "n/a", np.nan)
            if var_type == "continuous":
                mono, mono_dir, rho_bins = _monotonicity_bins(score, y, n_bins=self.n_bins)

            rows.append({
                "variable": col,
                "var_type": var_type,
                "n_levels": n_levels,
                f"n_train_{self.target}": n,
                f"auc_{self.target}": auc,
                f"signed_gini_{self.target}": gini_signed,
                f"gini_{self.target}": gini,
                f"direction_{self.target}": dir_txt,
                f"spearman_{self.target}": rho,
                f"recommended_sign_{self.target}": rec_sign,
                f"monotonic_{self.target}": mono,
                f"monotonic_dir_{self.target}": mono_dir,
                f"rho_bins_{self.target}": rho_bins,
            })

        self.results_ = pd.DataFrame(rows).sort_values(by=f"gini_{self.target}", ascending=False, na_position="last").reset_index(drop=True)
        return self

    def get_results(self) -> pd.DataFrame:
        if not hasattr(self, "results_"):
            raise AttributeError("Call fit() before get_results().")
        return self.results_.copy()

# ------------------- Dual target screener -------------------

class DualTargetUnivariateScreener(BaseUnivariateScreener):
    """
    Screener that computes metrics for two binary targets in one pass.
    """

    def __init__(self, target1: str, target2: str, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.target1 = target1
        self.target2 = target2

    def fit(self, df: pd.DataFrame, mask_train: Optional[pd.Series] = None):
        train = df.loc[mask_train].copy() if mask_train is not None else df.copy()
        y1 = _coerce_numeric(train[self.target1])
        y2 = _coerce_numeric(train[self.target2])
        self.categorical_set_ = self._infer_categorical_set(train)
        self.encoders1_ = {}
        self.encoders2_ = {}
        rows = []

        for col in self.predictors:
            s_raw = train[col]
            if col in self.categorical_set_:
                enc1 = SmoothedTargetEncoder(alpha=self.smoothing_alpha,
                                             min_count=self.min_level_count,
                                             treat_na_as_category=self.treat_na_as_category)
                enc1.fit(s_raw, y1); score1 = enc1.transform(s_raw); self.encoders1_[col] = enc1

                enc2 = SmoothedTargetEncoder(alpha=self.smoothing_alpha,
                                             min_count=self.min_level_count,
                                             treat_na_as_category=self.treat_na_as_category)
                enc2.fit(s_raw, y2); score2 = enc2.transform(s_raw); self.encoders2_[col] = enc2

                var_type = "categorical"
                n_levels = int(enc1.mapping_.shape[0]) if hasattr(enc1,"mapping_") and not enc1.mapping_.empty else 0
            else:
                score1 = _coerce_numeric(s_raw)
                score2 = _coerce_numeric(s_raw)
                var_type = "continuous"
                n_levels = np.nan

            # target1
            auc1, gini1_signed, sign1, n1 = _auc_gini_signed(y1, score1)
            gini1 = abs(gini1_signed) if self.make_positive and not math.isnan(gini1_signed) else gini1_signed
            rho1, _ = _spearman(y1, score1)
            dir1 = "higher=worse" if sign1 == 1 else ("higher=better" if sign1 == -1 else "undefined")
            rec_sign1 = float(sign1) if sign1 in (-1,1) else (float(np.sign(rho1)) if not math.isnan(rho1) and rho1 != 0 else np.nan)
            mono1, mono_dir1, rho_bins1 = (np.nan, "n/a", np.nan)
            if var_type == "continuous":
                mono1, mono_dir1, rho_bins1 = _monotonicity_bins(score1, y1, n_bins=self.n_bins)

            # target2
            auc2, gini2_signed, sign2, n2 = _auc_gini_signed(y2, score2)
            gini2 = abs(gini2_signed) if self.make_positive and not math.isnan(gini2_signed) else gini2_signed
            rho2, _ = _spearman(y2, score2)
            dir2 = "higher=worse" if sign2 == 1 else ("higher=better" if sign2 == -1 else "undefined")
            rec_sign2 = float(sign2) if sign2 in (-1,1) else (float(np.sign(rho2)) if not math.isnan(rho2) and rho2 != 0 else np.nan)
            mono2, mono_dir2, rho_bins2 = (np.nan, "n/a", np.nan)
            if var_type == "continuous":
                mono2, mono_dir2, rho_bins2 = _monotonicity_bins(score2, y2, n_bins=self.n_bins)

            row = {
                "variable": col,
                "var_type": var_type,
                "n_levels": n_levels,
                f"n_train_{self.target1}": n1,
                f"auc_{self.target1}": auc1,
                f"signed_gini_{self.target1}": gini1_signed,
                f"gini_{self.target1}": gini1,
                f"direction_{self.target1}": dir1,
                f"spearman_{self.target1}": rho1,
                f"recommended_sign_{self.target1}": rec_sign1,
                f"monotonic_{self.target1}": mono1,
                f"monotonic_dir_{self.target1}": mono_dir1,
                f"rho_bins_{self.target1}": rho_bins1,
                f"n_train_{self.target2}": n2,
                f"auc_{self.target2}": auc2,
                f"signed_gini_{self.target2}": gini2_signed,
                f"gini_{self.target2}": gini2,
                f"direction_{self.target2}": dir2,
                f"spearman_{self.target2}": rho2,
                f"recommended_sign_{self.target2}": rec_sign2,
                f"monotonic_{self.target2}": mono2,
                f"monotonic_dir_{self.target2}": mono_dir2,
                f"rho_bins_{self.target2}": rho_bins2,
            }
            rows.append(row)

        self.results_ = pd.DataFrame(rows).sort_values(by=f"gini_{self.target1}", ascending=False, na_position="last").reset_index(drop=True)
        return self

    def get_results(self) -> pd.DataFrame:
        if not hasattr(self, "results_"):
            raise AttributeError("Call fit() before get_results().")
        return self.results_.copy()