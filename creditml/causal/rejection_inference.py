"""Reject inference: correct for selection bias caused by the prior lender's approval policy.

The prior lender approved some applicants and declined others.  We only observe
default outcomes for the approved + matured subset, so a naively trained PD model
is biased toward the approved population.

Two complementary strategies are implemented:

1. PropensityModel — estimates P(approved | X), used to compute IPW sample weights
   that reweight approved outcomes toward the full applicant population.

2. ExpectationMaximizationImputer — uses an EM loop to impute soft labels for
   declined applicants, then retrains on the augmented dataset.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.linear_model import LogisticRegression


class PropensityModel:
    """Estimates P(approved | X) to compute IPW sample weights.

    Train on the full dataset (approved + declined rows). The resulting weights
    upweight borderline-approved applicants so the outcome model generalises
    beyond the prior lender's accept/reject boundary.

    Parameters
    ----------
    estimator : sklearn classifier, optional
        Defaults to L2-penalised logistic regression.
    clip : float
        Clip propensities away from 0/1 for numerical stability.

    Example
    -------
    pm = PropensityModel().fit(X_all, approved_flag)
    weights = pm.ipw_weights(X_approved, approved_flag[approved_mask])
    lgbm.fit(X_approved, y_approved, sample_weight=weights)
    """

    def __init__(self, estimator: BaseEstimator | None = None, clip: float = 0.05):
        self.estimator = estimator or LogisticRegression(max_iter=1000, C=0.1, solver="lbfgs")
        self.clip = clip

    def fit(self, X: pd.DataFrame, approved: pd.Series) -> "PropensityModel":
        self._fitted = clone(self.estimator)
        self._fitted.fit(X, approved.astype(int))
        return self

    def propensity(self, X: pd.DataFrame) -> np.ndarray:
        """P(approved=1 | X), clipped to [clip, 1-clip]."""
        p = self._fitted.predict_proba(X)[:, 1]
        return np.clip(p, self.clip, 1 - self.clip)

    def ipw_weights(self, X: pd.DataFrame, approved: pd.Series) -> np.ndarray:
        """Inverse probability weights for the approved subset.

        w_i = 1 / P(approved=1 | X_i).  Weights are normalised so their mean
        over the approved set equals 1 (preserves dataset effective size).
        """
        p = self.propensity(X)
        weights = np.where(approved.astype(bool), 1.0 / p, 0.0)
        approved_mask = approved.astype(bool).values
        if approved_mask.sum() > 0:
            weights[approved_mask] /= weights[approved_mask].mean()
        return weights


class ExpectationMaximizationImputer:
    """EM-based soft label imputation for declined applicants.

    Iterates between:
      E-step: predict P(default | X) for declined applicants using current model.
      M-step: retrain outcome model on approved labels + soft labels for declined.

    This gives the outcome model signal about the declined population's likely
    default behaviour, reducing selection bias without observing their outcomes.

    Parameters
    ----------
    outcome_model : sklearn classifier with predict_proba
        The PD model to be retrained in each M-step.
    n_iter : int
        Number of EM iterations (typically 5-10 suffices).
    declined_weight : float
        Downweight imputed declined labels relative to observed approved labels.
        Set < 1 to reflect uncertainty in the imputed labels.
    """

    def __init__(
        self,
        outcome_model: BaseEstimator,
        n_iter: int = 10,
        declined_weight: float = 0.5,
    ):
        self.outcome_model = outcome_model
        self.n_iter = n_iter
        self.declined_weight = declined_weight

    def fit(
        self,
        X_approved: pd.DataFrame,
        y_approved: pd.Series,
        X_declined: pd.DataFrame,
    ) -> "ExpectationMaximizationImputer":
        model = clone(self.outcome_model)

        # Initialise: fit on approved only
        model.fit(X_approved, y_approved)

        for _ in range(self.n_iter):
            # E-step: soft labels for declined applicants
            p_declined = model.predict_proba(X_declined)[:, 1]

            # M-step: retrain on approved + augmented declined
            X_aug = pd.concat([X_approved, X_declined], ignore_index=True)
            y_aug = pd.concat(
                [y_approved, pd.Series(p_declined, name=y_approved.name)],
                ignore_index=True,
            )
            w_aug = np.concatenate([
                np.ones(len(X_approved)),
                np.full(len(X_declined), self.declined_weight),
            ])
            model = clone(self.outcome_model)
            model.fit(X_aug, (y_aug >= 0.5).astype(int), sample_weight=w_aug)

        self._model = model
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self._model.predict_proba(X)
