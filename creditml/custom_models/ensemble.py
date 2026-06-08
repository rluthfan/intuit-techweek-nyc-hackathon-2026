from abc import ABC, abstractmethod
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

class XGBClassifierOnline(XGBClassifier):
    """
    XGBClassifier with sklearn-style `partial_fit` supporting growth and update phases.

    Phase 1: grow new trees until n_estimators_target is reached.
    Phase 2: refresh or prune existing trees on further batches.

    Parameters
    ----------
    trees_per_batch : int
        Trees to add per growth batch.
    update_method : {None, 'refresh', 'prune'}
        After reaching the tree budget, apply this update per batch.
    continuation : bool
        If True, use existing model as init_model and continue growing trees.
    refresh_leaf : bool
        If `update_method='refresh'`, whether to refresh leaf weights.
    """
    def __init__(
        self, 
        *, 
        trees_per_batch: int = 10, 
        update_method: str = None,
        continuation: bool = False,
        **kwargs
    ):
        # Validate update_method
        valid_methods = (None, 'refresh', 'prune')
        if update_method not in valid_methods:
            raise ValueError(f"`update_method` must be one of {valid_methods}, got {update_method!r}")
        # enforce mutual exclusion:
        if update_method is not None and continuation:
            raise ValueError(
                f"Cannot set both `update_method` (got {update_method!r}) and `continuation=True`; \n"
                "If you want to continue training an existing model, "
                "do not specify update_method (leave it as None).\n"
                "If you want to apply an update_method (refresh/prune), "
                "start fresh (continuation=False)."
            )
        # Initialize upstream class
        super().__init__(**kwargs)
        # Additional params init
        self.trees_per_batch = trees_per_batch
        self.update_method = update_method
        self.continuation = continuation
        # Grab the total estimator target
        params = self.get_params()
        self._n_estimators_target = params.get('n_estimators')
        if self._n_estimators_target is None:
            raise ValueError("`n_estimators` must be specified when instantiating an online booster")
        # # Validate tree_method for updates
        # if update_method is not None:
        #     tm = params.get('tree_method')
        #     if tm != 'exact':
        #         raise ValueError(f"`tree_method` must be 'exact' when `update_method` is set, got {tm!r}")
        # Internal state
        self._initialized = False
        self._total_rounds = 0
        self._classes = None

    def partial_fit(self, X, y, sample_weight=None, classes=None, **fit_kwargs):
        """
        Incrementally grow the model by `trees_per_batch`, up to `n_estimators`.
        Becomes a refresh / prune once target is reached.
        """
        
        # compute trees to train
        to_train = 0
        if self._total_rounds < self._n_estimators_target:
            to_train = min(self.trees_per_batch, self._n_estimators_target - self._total_rounds)
            # Temporarily override the batch size
            original_n = self.get_params()['n_estimators']
            self.set_params(n_estimators=to_train)

        # dispatch
        if not self._initialized:
            if classes is None:
                raise ValueError("`classes` must be provided on first partial_fit call")
            self._classes = list(classes)
            # First batch: fresh train
            self._fit_initial(X, y, classes=classes, sample_weight=sample_weight, **fit_kwargs)
            self._initialized = True
        else:
            # Subsequent batch: continue training
            self._fit_additional(X, y, classes=classes, sample_weight=sample_weight, **fit_kwargs)
        
        if to_train > 0:
            # Update counters and restore n_estimators
            self._total_rounds += to_train
            self.set_params(n_estimators=original_n)
        return self

    def fit(self, X, y, **fit_kwargs):
        """
        Standard fit: resets incremental state and trains full model in one pass.
        """
        self._initialized = False
        self._total_rounds = 0
        self.set_params(n_estimators=self._n_estimators_target)
        return super().fit(X, y, **fit_kwargs)

    def _fit_initial(self, X, y, classes=None, sample_weight=None, **fit_kwargs):
        """Initial growth: train first batch of trees."""
        super().fit(
            X, y,
            sample_weight=sample_weight,
            **fit_kwargs
        )

    def _fit_additional(self, X, y, classes=None, sample_weight=None, **fit_kwargs):
        """Subsequent batches: growth or update based on phase."""
        if self._total_rounds < self._n_estimators_target:
            # Growing tree
            super().fit(
                X, y,
                sample_weight=sample_weight,
                xgb_model=self.get_booster(),
                **fit_kwargs
            )
        elif self.update_method in ('refresh', 'prune'):
            # update phase: set booster parameters then fit
            # snapshot original booster params

            booster_params = {}
            for param in ('process_type', 'updater', 'refresh_leaf', 'n_estimators',):
                if self.get_params().get(param, None) is not None:
                    booster_params[param] = self.get_params()[param]
            
            # set new update parameters
            update_params = {
                'n_estimators': self._total_rounds, # use only as many rounds as existing trees
                'process_type': 'update', 
                'updater': self.update_method,
                'silent': False,
            }
            if self.update_method == 'refresh':
                update_params['refresh_leaf'] = self.refresh_leaf
            self.set_params(**update_params)

            # invoke fit using sklearn wrapper (passing existing booster)
            super().fit(
                X, y,
                sample_weight=sample_weight,
                xgb_model=self.get_booster(),
                **fit_kwargs
            )

            # restore original booster params
            if booster_params:
                self.set_params(**booster_params)
        # else: no-op if update_method is None


class LGBMClassifierOnline(LGBMClassifier):
    """
    LGBMClassifier with sklearn-style `partial_fit` supporting growth then continuation.

    Phase 1: grow new trees until n_estimators_target.
    Phase 2: continue training on new data without growing ensemble.

    Parameters
    ----------
    trees_per_batch : int
        Iterations per growth batch.
    continuation : bool
        If True, use existing model as init_model and continue growing trees; else no-op after growth.
    """
    def __init__(
        self, 
        *, 
        trees_per_batch: int = 10, 
        continuation: bool = True,
        **kwargs
    ):
        # Initialize upstream class
        super().__init__(**kwargs)
        # Additional params init
        self.trees_per_batch = trees_per_batch
        self.continuation = continuation
        # Grab the total estimator target
        params = self.get_params()
        self._n_estimators_target = params.get('n_estimators')
        if self._n_estimators_target is None:
            raise ValueError("`n_estimators` must be specified when instantiating an online booster")
        # Internal state
        self._initialized = False
        self._total_rounds = 0
        self._classes = None

    def partial_fit(self, X, y, sample_weight=None, classes=None, **fit_kwargs):
        """
        Incrementally grow the model by `trees_per_batch`, up to `n_estimators`.
        Becomes a refresh once target is reached.
        """
        # compute trees to train
        to_train = 0
        if self._total_rounds < self._n_estimators_target:
            to_train = min(self.trees_per_batch, self._n_estimators_target - self._total_rounds)
            # Temporarily override the batch size
            original_n = self.get_params()['n_estimators']
            self.set_params(n_estimators=to_train)

        # dispatch
        if not self._initialized:
            if classes is None:
                raise ValueError("`classes` must be provided on first partial_fit call")
            self._classes = list(classes)
            # First batch: fresh train
            self._fit_initial(X, y, classes=classes, sample_weight=sample_weight, **fit_kwargs)
            self._initialized = True
        else:
            # Subsequent batch: continue training
            self._fit_additional(X, y, classes=classes, sample_weight=sample_weight, **fit_kwargs)
        
        if to_train > 0:
            # Update counters and restore n_estimators
            self._total_rounds += to_train
            self.set_params(n_estimators=original_n)
        return self

    def fit(self, X, y, **fit_kwargs):
        """
        Standard fit: resets incremental state and trains full model in one pass.
        """
        self._initialized = False
        self._total_rounds = 0
        self.set_params(n_estimators=self._n_estimators_target)
        return super().fit(X, y, **fit_kwargs)
    
    def _fit_initial(self, X, y, classes=None, sample_weight=None, **fit_kwargs):
        super().fit(
            X, y,
            sample_weight=sample_weight,
            **fit_kwargs
        )

    def _fit_additional(self, X, y, classes=None, sample_weight=None, **fit_kwargs):
        if self._total_rounds < self._n_estimators_target:
            # Growing tree
            super().fit(
                X, y,
                sample_weight=sample_weight,
                init_model=self.booster_,
                **fit_kwargs
            )
        elif self.continuation:
            # continue growing phase even after full is reached
            self.set_params(n_estimators=self.trees_per_batch)
            super().fit(
                X, y,
                sample_weight=sample_weight,
                init_model=self.booster_,
                **fit_kwargs
            )
            self._total_rounds += self.trees_per_batch
            # update to new total
            self.set_params(n_estimators=self._total_rounds)
        # else: no-op if continuation = False
