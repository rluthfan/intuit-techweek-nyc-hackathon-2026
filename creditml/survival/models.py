"""Parametric survival models for time-to-default prediction.

Wraps lifelines with a sklearn-style API and IPW weight support.
Both Weibull AFT and Cox PH are provided; Weibull is preferred for
Deliverable B (parametric CDR curves with well-behaved confidence bands).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator

try:
    from lifelines import WeibullAFTFitter, CoxPHFitter
    _HAS_LIFELINES = True
except ImportError:
    _HAS_LIFELINES = False


def _require_lifelines():
    if not _HAS_LIFELINES:
        raise ImportError(
            "lifelines is required for survival models. "
            "Install it with: pip install lifelines"
        )


class WeibullSurvivalModel(BaseEstimator):
    """Weibull AFT model for time-to-default with optional IPW support.

    The Weibull AFT model parameterises log(T) = X*beta + sigma*eps where eps
    is Gumbel-distributed.  It produces smooth, parametric survival curves
    S(t | X) which are easy to integrate over for CDR grid generation.

    Parameters
    ----------
    penalizer : float
        L2 penalty on regression coefficients (prevents overfitting).
    duration_col : str
        Column name for observed time (days_to_default or days_to_full_repayment).
    event_col : str
        Column name for the event indicator (1=defaulted, 0=censored).
    weights_col : str, optional
        Column name for IPW sample weights.

    Example
    -------
    model = WeibullSurvivalModel(duration_col="duration", event_col="defaulted")
    model.fit(train_df, feature_cols=FEATURE_COLS)
    pd_60 = model.predict_pd(test_df, horizon_days=60.0)
    sf = model.survival_at(test_df, times=[7, 14, 21, 28])
    """

    def __init__(
        self,
        penalizer: float = 0.1,
        duration_col: str = "duration",
        event_col: str = "event",
        weights_col: str | None = None,
    ):
        _require_lifelines()
        self.penalizer = penalizer
        self.duration_col = duration_col
        self.event_col = event_col
        self.weights_col = weights_col

    def fit(self, df: pd.DataFrame, feature_cols: list[str] | None = None) -> "WeibullSurvivalModel":
        """Fit the model.

        Parameters
        ----------
        df
            DataFrame containing duration_col, event_col, optionally weights_col,
            and all feature columns.
        feature_cols
            Which columns to use as covariates.  If None, uses all columns except
            duration_col, event_col, and weights_col.
        """
        self._fitter = WeibullAFTFitter(penalizer=self.penalizer)
        fit_df = df.copy()

        if feature_cols is not None:
            keep = set(feature_cols) | {self.duration_col, self.event_col}
            if self.weights_col:
                keep.add(self.weights_col)
            fit_df = fit_df[[c for c in fit_df.columns if c in keep]]

        kwargs: dict = dict(duration_col=self.duration_col, event_col=self.event_col)
        if self.weights_col and self.weights_col in fit_df.columns:
            kwargs["weights_col"] = self.weights_col

        self._fitter.fit(fit_df, **kwargs)
        self._feature_cols = feature_cols or [
            c for c in df.columns
            if c not in {self.duration_col, self.event_col, self.weights_col}
        ]
        return self

    def survival_at(self, X: pd.DataFrame, times: list[float] | np.ndarray) -> pd.DataFrame:
        """Evaluate S(t | X) for each row in X at each time in `times`.

        Returns
        -------
        pd.DataFrame  shape (n_rows, n_times), columns are the time values.
        """
        sf = self._fitter.predict_survival_function(X[self._feature_cols], times=times)
        return sf.T  # transpose: rows=observations, cols=times

    def predict_pd(self, X: pd.DataFrame, horizon_days: float = 60.0) -> np.ndarray:
        """PD = 1 - S(horizon | X).

        Returns np.ndarray of shape (n,) with values in [0, 1].
        """
        sf = self.survival_at(X, times=[horizon_days])
        return 1.0 - sf.iloc[:, 0].values

    def median_survival(self, X: pd.DataFrame) -> np.ndarray:
        """Predicted median time to default for each row."""
        return self._fitter.predict_median(X[self._feature_cols]).values


class CoxSurvivalModel(BaseEstimator):
    """Cox proportional hazards model for time-to-default.

    Semi-parametric: no assumption on the baseline hazard shape.
    Useful as a comparison model against Weibull.
    Produces S(t | X) via Breslow estimator.

    Parameters
    ----------
    penalizer : float
        Ridge penalty on log-hazard ratios.
    duration_col, event_col, weights_col : str
        Same as WeibullSurvivalModel.
    """

    def __init__(
        self,
        penalizer: float = 0.1,
        duration_col: str = "duration",
        event_col: str = "event",
        weights_col: str | None = None,
    ):
        _require_lifelines()
        self.penalizer = penalizer
        self.duration_col = duration_col
        self.event_col = event_col
        self.weights_col = weights_col

    def fit(self, df: pd.DataFrame, feature_cols: list[str] | None = None) -> "CoxSurvivalModel":
        self._fitter = CoxPHFitter(penalizer=self.penalizer)
        fit_df = df.copy()

        if feature_cols is not None:
            keep = set(feature_cols) | {self.duration_col, self.event_col}
            if self.weights_col:
                keep.add(self.weights_col)
            fit_df = fit_df[[c for c in fit_df.columns if c in keep]]

        kwargs: dict = dict(duration_col=self.duration_col, event_col=self.event_col)
        if self.weights_col and self.weights_col in fit_df.columns:
            kwargs["weights_col"] = self.weights_col

        self._fitter.fit(fit_df, **kwargs)
        self._feature_cols = feature_cols or [
            c for c in df.columns
            if c not in {self.duration_col, self.event_col, self.weights_col}
        ]
        return self

    def survival_at(self, X: pd.DataFrame, times: list[float] | np.ndarray) -> pd.DataFrame:
        sf = self._fitter.predict_survival_function(X[self._feature_cols], times=times)
        return sf.T

    def predict_pd(self, X: pd.DataFrame, horizon_days: float = 60.0) -> np.ndarray:
        sf = self.survival_at(X, times=[horizon_days])
        return 1.0 - sf.iloc[:, 0].values
