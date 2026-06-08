"""
search_cv.py
A shared base for Optuna and Hyperopt search wrappers
---------------------------------------------------
Defines BaseSearchCV with common logic (scorer, direction, calibration, CV results,
predict/proba/score), and two concrete subclasses:

- OptunaSearchCV: Optuna-based search
- HyperoptSearchCV: Hyperopt-based search

API closely mirrors sklearn.model_selection.RandomizedSearchCV (e.g., n_iter, n_jobs, scoring, cv).
"""
import logging
from abc import ABC, abstractmethod
import numpy as np
from typing import Callable, Any, Dict, List, Optional, Union
from sklearn.base import BaseEstimator, clone
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import get_scorer
from sklearn.calibration import CalibratedClassifierCV

# Optuna imports
import optuna

# Hyperopt imports
from hyperopt import fmin, Trials, STATUS_OK, space_eval
from hyperopt import tpe as hyperopt_tpe, rand as hyperopt_rand

# Configure module-level logger
logger = logging.getLogger(__name__)

class BaseSearchCV(BaseEstimator, ABC):
    """Abstract base: common init, fit boilerplate, and utilities."""

    def __init__(
        self,
        pipeline_factory: Callable[..., BaseEstimator],
        *,
        n_iter: int = 10,
        scoring: Union[str, Callable] = 'roc_auc',
        cv: int = 5,
        n_jobs: int = 1,
        verbose: int = 0,
        random_state: int = 42,
        direction: Optional[str] = None,
        calibrate: bool = True,
    ):
        self.pipeline_factory = pipeline_factory
        self.n_iter = n_iter
        self.scoring = scoring
        self.cv = cv
        self.n_jobs = n_jobs
        self.verbose = verbose
        self.random_state = random_state
        self.calibrate = calibrate

        # infer scorer and direction
        self._scorer = get_scorer(scoring) if isinstance(scoring, str) else scoring
        if direction is None:
            sign = getattr(self._scorer, '_sign', +1)
            self.direction = 'maximize' if sign > 0 else 'minimize'
        else:
            self.direction = direction

        # placeholders for results
        self.best_params_: Dict[str, Any] = {}
        self.best_score_: float = np.nan
        self.best_estimator_: BaseEstimator = None  # type: ignore
        self.cv_results_: Dict[str, List] = {}

    @abstractmethod
    def _objective(self, suggestion):
        """
        Given either an Optuna Trial _or_ a Hyperopt param dict,
        return a scalar score to optimize.
        """
        pass

    @abstractmethod
    def _optimize(self, X, y):
        """Core search routine. Return (best_params dict or optuna trial object, trials_info)."""
        pass

    def fit(self, X, y, **fit_kwargs):
        # run optimization, which may return an Optuna Trial or a params dict
        logger.info("Starting hyperparameter search: %d iterations", self.n_iter)
        try:
            suggestion, trials = self._optimize(X, y)
        except Exception as e:
            logger.exception("Error during optimization")
            raise
        # extract best_params_ for attribute
        if isinstance(suggestion, (optuna.trial.Trial, optuna.trial.FixedTrial, optuna.trial.FrozenTrial)):
            best_params = suggestion.params
        else:
            best_params = suggestion
        self.best_params_ = best_params

        # assemble cv_results_
        params_list: List[Dict[str, Any]] = []
        scores: List[float] = []
        states: List[Any] = []
        for t in trials:
            params_list.append(t['params'])
            scores.append(t['score'])
            states.append(t.get('status', None))
        self.cv_results_ = {'params': params_list, 'scores': scores, 'status': states}

        # best score
        try:
            self.best_score_ = max(scores) if self.direction == 'maximize' else min(scores)
        except ValueError:
            self.best_score_ = float('nan')
            logger.warning("No scores available to determine best_score_.")

        # build final estimator and fit
        logger.info("Rebuilding final estimator with best parameters.")
        try:
            final = self.pipeline_factory(suggestion)
            if self.calibrate:
                final = CalibratedClassifierCV(final, cv=self.cv)
            final.fit(X, y, **fit_kwargs)
            self.best_estimator_ = final
        except Exception:
            logger.exception("Error fitting final estimator")
            raise

        logger.info("Search complete. Best score: %s", self.best_score_)
        return self

    def predict(self, X):
        return self.best_estimator_.predict(X)

    def predict_proba(self, X):
        return self.best_estimator_.predict_proba(X)

    def score(self, X, y):
        return self.best_estimator_.score(X, y)


class OptunaSearchCV(BaseSearchCV):
    """Optuna-based search inheriting from BaseSearchCV."""

    def __init__(
        self,
        pipeline_factory: Callable[[optuna.trial.Trial], BaseEstimator],
        *,
        n_iter: int = 10,
        scoring: Union[str, Callable] = 'roc_auc',
        cv: int = 5,
        n_jobs: int = 1,
        verbose: int = 0,
        random_state: int = 42,
        direction: Optional[str] = None,
        sampler: Optional[optuna.samplers.BaseSampler] = None,
        pruner: Optional[optuna.pruners.BasePruner] = None,
        study_name: Optional[str] = None,
        storage: Optional[str] = None,
        load_if_exists: bool = False,
        enable_pruning: bool = False,
        calibrate: bool = True,
    ):
        super().__init__(
            pipeline_factory,
            n_iter=n_iter,
            scoring=scoring,
            cv=cv,
            n_jobs=n_jobs,
            verbose=verbose,
            random_state=random_state,
            direction=direction,
            calibrate=calibrate,
        )
        self.sampler = sampler or optuna.samplers.TPESampler(seed=self.random_state)
        self.pruner = pruner or (optuna.pruners.MedianPruner() if enable_pruning else None)
        self.study_name = study_name
        self.storage = storage
        self.load_if_exists = load_if_exists
        self.enable_pruning = enable_pruning

        # placeholders for data
        self._X = None
        self._y = None

    def _objective(self, trial):
        """Separate objective function called by Optuna."""
        try:
            model = self.pipeline_factory(trial)
        except Exception:
            logger.exception("Error building pipeline from trial suggestion")
            raise
        if self.enable_pruning:
            cv_split = StratifiedKFold(n_splits=self.cv, shuffle=True, random_state=self.random_state)
            fold_scores: List[float] = []
            for i, (ti, vi) in enumerate(cv_split.split(self._X, self._y)):
                m = clone(model)
                m.fit(self._X[ti], self._y[ti])
                s = self._scorer(m, self._X[vi], self._y[vi])
                trial.report(s, step=i)
                if trial.should_prune():
                    logger.warning("Trial %s pruned at fold %d", trial.number, i)
                    raise optuna.TrialPruned()
                fold_scores.append(s)
            return float(np.mean(fold_scores))
        else:
            scores = cross_val_score(model, self._X, self._y, scoring=self._scorer, cv=self.cv, n_jobs=self.n_jobs)
            return float(np.mean(scores))

    def _optimize(self, X, y):
        logger.info("Starting Optuna study with %d trials", self.n_iter)
        self._X, self._y = X, y
        study = optuna.create_study(
            study_name=self.study_name,
            storage=self.storage,
            load_if_exists=self.load_if_exists,
            direction=self.direction,
            sampler=self.sampler,
            pruner=self.pruner,
        )
        try:
            study.optimize(self._objective, n_trials=self.n_iter, n_jobs=self.n_jobs, gc_after_trial=True)
        except Exception:
            logger.exception("Optuna optimization failure")
            raise

        trials: List[Dict[str, Any]] = []
        for t in study.trials:
            trials.append({'params': t.params, 'score': t.value, 'status': t.state.name})
        return study.best_trial, trials


class HyperoptSearchCV(BaseSearchCV):
    """Hyperopt-based search inheriting from BaseSearchCV."""

    def __init__(
        self,
        pipeline_factory: Callable[[Dict[str, Any]], BaseEstimator],
        *,
        n_iter: int = 10,
        search_space: Dict[str, Any],
        algo: str = 'tpe',
        scoring: Union[str, Callable] = 'roc_auc',
        cv: int = 5,
        n_jobs: int = 1,
        verbose: int = 0,
        random_state: int = 42,
        direction: Optional[str] = None,
        calibrate: bool = True,
    ):
        super().__init__(
            pipeline_factory,
            n_iter=n_iter,
            scoring=scoring,
            cv=cv,
            n_jobs=n_jobs,
            verbose=verbose,
            random_state=random_state,
            direction=direction,
            calibrate=calibrate,
        )
        self.search_space = search_space
        self.algo = {'tpe': hyperopt_tpe.suggest, 'rand': hyperopt_rand.suggest}.get(algo)
        if self.algo is None:
            raise ValueError("algo must be 'tpe' or 'rand'")

    def _objective(self, params: Dict[str, Any]) -> Dict[str, Any]:
        try:
            model = self.pipeline_factory(params)
        except Exception:
            logger.exception("Error building pipeline from hyperopt params")
            raise
        vals = cross_val_score(model, self._X, self._y, scoring=self._scorer, cv=self.cv, n_jobs=self.n_jobs)
        mean_score = float(np.mean(vals))
        loss = -mean_score if self.direction == 'maximize' else mean_score
        return {'loss': loss, 'status': STATUS_OK}

    def _optimize(self, X, y):
        trials = Trials()
        self._X, self._y = X, y
        try:
            best_raw = fmin(
                fn=lambda p: self._objective(p),
                space=self.search_space,
                algo=self.algo,
                max_evals=self.n_iter,
                trials=trials,
                rstate=np.random.default_rng(self.random_state),
                verbose=self.verbose,
            )
        except Exception:
            logger.exception("Hyperopt optimization failure")
            raise
        best_params = space_eval(self.search_space, best_raw)

        trials_info: List[Dict[str, Any]] = []
        for t in trials.trials:
            raw_vals = {k: v[0] for k, v in t['misc']['vals'].items() if len(v) > 0}
            param_vals = space_eval(self.search_space, raw_vals)
            score = -t['result']['loss'] if self.direction == 'maximize' else t['result']['loss']
            trials_info.append({'params': param_vals, 'score': score, 'status': t['result']['status']})
        return best_params, trials_info
