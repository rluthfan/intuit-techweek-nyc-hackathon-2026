"""Bootstrap confidence intervals for PD models.

BootstrapCI uses an ensemble of N bootstrap-resampled models to estimate
epistemic uncertainty.  Unlike conformal methods, it does not require a
hold-out calibration set and produces narrow intervals that reflect
genuine model spread rather than aleatoric noise.
"""
from __future__ import annotations

import numpy as np


class BootstrapCI:
    """90% CI via percentiles across N bootstrap-trained models.

    Parameters
    ----------
    models : list
        Fitted classifiers, each with a predict_proba(X) method.
    calibrator : object
        Fitted calibrator with a predict(raw_prob) method.
    lower_q, upper_q : float
        Quantile levels for the interval (default 5th/95th percentile).
    """

    def __init__(self, models, calibrator, lower_q: float = 0.05, upper_q: float = 0.95):
        self.models = models
        self.calibrator = calibrator
        self.lower_q = lower_q
        self.upper_q = upper_q

    def predict(self, X) -> tuple[np.ndarray, np.ndarray]:
        """Return (lower, upper) 90% CI for each row in X.

        Parameters
        ----------
        X : array-like of shape (n, p)
            Feature matrix (same format expected by the bootstrap models).

        Returns
        -------
        lo, hi : np.ndarray, np.ndarray  shape (n,) each
            Calibrated PD lower and upper bounds, clipped to [0, 1].
        """
        preds = np.stack(
            [self.calibrator.predict(m.predict_proba(X)[:, 1]) for m in self.models],
            axis=1,
        )  # shape (n, B)
        lo = np.clip(np.percentile(preds, self.lower_q * 100, axis=1), 0.0, 1.0)
        hi = np.clip(np.percentile(preds, self.upper_q * 100, axis=1), 0.0, 1.0)
        return lo, hi
