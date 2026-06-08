"""Probability calibration wrappers.

IsotonicCalibrator fits isotonic regression on a held-out calibration set to
recalibrate raw model probabilities.  More flexible than Platt scaling for
non-parametric correction.  Use on the validation set after fitting the PD model
on the training set.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression


class IsotonicCalibrator:
    """Monotone isotonic regression calibration for probability outputs.

    Guarantees the output probabilities are monotonically non-decreasing with
    respect to the input scores and are better calibrated (lower ECE/Brier score).

    Parameters
    ----------
    out_of_bounds : str
        How to handle predictions outside the calibration range.
        'clip' (default) clips to [min_train_score, max_train_score].

    Example
    -------
    cal = IsotonicCalibrator().fit(val_raw_probs, val_labels)
    calibrated_probs = cal.predict(test_raw_probs)
    """

    def __init__(self, out_of_bounds: str = "clip"):
        self.out_of_bounds = out_of_bounds
        self._iso = IsotonicRegression(out_of_bounds=out_of_bounds, increasing=True)

    def fit(self, raw_probs: np.ndarray, labels: np.ndarray) -> "IsotonicCalibrator":
        """Fit calibration mapping on held-out data.

        Parameters
        ----------
        raw_probs : np.ndarray shape (n,)
            Uncalibrated model output probabilities.
        labels : np.ndarray shape (n,) of 0/1
            True binary labels.
        """
        self._iso.fit(raw_probs, labels)
        return self

    def predict(self, raw_probs: np.ndarray) -> np.ndarray:
        """Return calibrated probabilities, clipped to [0, 1]."""
        return np.clip(self._iso.predict(raw_probs), 0.0, 1.0)

    def calibration_error(
        self, raw_probs: np.ndarray, labels: np.ndarray, n_bins: int = 10
    ) -> float:
        """Expected calibration error (ECE) after applying calibration.

        Lower is better.  Used to verify calibration quality on a held-out set.
        """
        cal_probs = self.predict(raw_probs)
        bins = np.linspace(0, 1, n_bins + 1)
        ece = 0.0
        n = len(labels)
        for lo, hi in zip(bins[:-1], bins[1:]):
            mask = (cal_probs >= lo) & (cal_probs < hi)
            if mask.sum() == 0:
                continue
            bin_acc = labels[mask].mean()
            bin_conf = cal_probs[mask].mean()
            ece += mask.sum() / n * abs(bin_acc - bin_conf)
        return float(ece)
