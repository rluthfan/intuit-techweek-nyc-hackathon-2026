"""Split conformal prediction for calibrated 90% intervals.

Split conformal guarantees marginal coverage: at least 90% of true values will
fall inside the predicted interval on average, without any distributional
assumptions beyond exchangeability.

Two flavours are provided:
- SplitConformalCI    Symmetric ±q interval around point estimates.
- QuantileConformalCI Asymmetric interval using separate upper/lower quantile
                      regression models (better for skewed distributions like PD).

Reference: Angelopoulos & Bates (2023) "A Gentle Introduction to Conformal
Prediction and Distribution-Free Uncertainty Quantification".
"""
from __future__ import annotations

import numpy as np


class SplitConformalCI:
    """Symmetric split conformal prediction interval for regression/probability.

    Fits on a calibration set of (predictions, true_values) pairs, then
    produces guaranteed-coverage intervals on new predictions.

    Parameters
    ----------
    coverage : float, default=0.90
        Target marginal coverage (e.g. 0.90 for 90% intervals).

    Example
    -------
    ci = SplitConformalCI(coverage=0.90).fit(cal_preds, cal_targets)
    lower, upper = ci.predict(test_preds)
    # At least 90% of test_targets will fall in [lower, upper].
    """

    def __init__(self, coverage: float = 0.90):
        if not 0 < coverage < 1:
            raise ValueError(f"coverage must be in (0, 1), got {coverage}")
        self.coverage = coverage
        self._quantile: float | None = None

    def fit(self, cal_preds: np.ndarray, cal_targets: np.ndarray) -> "SplitConformalCI":
        """Compute the conformal quantile from calibration residuals.

        Uses the (ceil((n+1)*coverage)/n) quantile of |target - pred| to
        achieve the finite-sample coverage guarantee.
        """
        residuals = np.abs(cal_targets - cal_preds)
        n = len(residuals)
        level = np.ceil((n + 1) * self.coverage) / n
        self._quantile = float(np.quantile(residuals, min(level, 1.0)))
        return self

    def predict(self, preds: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (lower, upper) arrays clipped to [0, 1].

        Guaranteed: P(target in [lower, upper]) >= coverage on exchangeable data.
        """
        if self._quantile is None:
            raise RuntimeError("Call fit() before predict().")
        q = self._quantile
        lower = np.clip(preds - q, 0.0, 1.0)
        upper = np.clip(preds + q, 0.0, 1.0)
        # Enforce point estimate inside interval (rounding safety)
        lower = np.minimum(lower, preds)
        upper = np.maximum(upper, preds)
        return lower, upper

    @property
    def quantile(self) -> float:
        if self._quantile is None:
            raise RuntimeError("Model not fitted.")
        return self._quantile


class QuantileConformalCI:
    """Asymmetric split conformal prediction using quantile regression models.

    Fits separate lower and upper quantile regression models, then applies
    conformal correction to guarantee coverage.  Better than symmetric intervals
    for skewed outputs like PD (most values near 0, heavy right tail).

    Parameters
    ----------
    lower_model, upper_model
        Fitted quantile regression models (e.g. LightGBM with
        objective='quantile', alpha=0.05 and alpha=0.95 respectively).
        Each must have a predict(X) method.
    coverage : float
        Target marginal coverage.
    """

    def __init__(self, lower_model, upper_model, coverage: float = 0.90):
        self.lower_model = lower_model
        self.upper_model = upper_model
        self.coverage = coverage
        self._correction: float | None = None

    def fit(
        self, X_cal: np.ndarray, cal_targets: np.ndarray
    ) -> "QuantileConformalCI":
        """Compute conformal correction on calibration set."""
        lower = self.lower_model.predict(X_cal)
        upper = self.upper_model.predict(X_cal)
        # Non-conformity score: how far outside the interval is the true value?
        scores = np.maximum(lower - cal_targets, cal_targets - upper)
        n = len(scores)
        level = np.ceil((n + 1) * self.coverage) / n
        self._correction = float(np.quantile(scores, min(level, 1.0)))
        return self

    def predict(
        self, X: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return (lower, upper) with conformal correction applied."""
        if self._correction is None:
            raise RuntimeError("Call fit() before predict().")
        lower = np.clip(self.lower_model.predict(X) - self._correction, 0.0, 1.0)
        upper = np.clip(self.upper_model.predict(X) + self._correction, 0.0, 1.0)
        return lower, upper
