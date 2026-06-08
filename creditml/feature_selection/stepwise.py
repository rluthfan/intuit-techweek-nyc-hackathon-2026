from itertools import combinations
from joblib import Parallel, delayed
import numpy as np
import mlxtend.feature_selection.utilities as _utils
from mlxtend.feature_selection import SequentialFeatureSelector as _BaseSFS

class StepwiseFeatureSelector(_BaseSFS):
    """
    A SequentialFeatureSelector that logs all subsets evaluated.

    After calling .fit(X, y), every candidate subset is in `self.all_candidate_logs_` as
        (tuple(feature_indices), mean_cv_score, array_of_fold_scores).
    You can then sort/filter `all_candidate_logs_` any way you like at runtime.
    """

    def __init__(self, *args, **kwargs):
        # Forward all args/kwargs to base SFS
        super().__init__(*args, **kwargs)
        # Prepare an empty log container
        self.all_candidate_logs_ = {
            'subset_indices': [],
            'mean_score': [],
            'cv_scores': [],
        }
    
    def _feature_selector(
        self,
        search_set,
        must_include_set,
        X,
        y,
        is_forward,
        groups=None,
        feature_groups=None,
        **fit_params,
    ):
        """
        This is a modified version of the _feature_selector method in the _BaseSFS class.
        The only difference is that it appends the results to the all_candidate_logs_ attribute.
        The results are appended as (tuple(feature_indices), mean_cv_score, array_of_fold_scores).
        
        Perform one round of feature selection. When `is_forward=True`, it is
        a forward selection that searches the `search_set` to find one feature that
        with `must_include_set` results in highest average score. When
        `is_forward=False`, it is a backward selection that searches the `search_set`
        for a feature that its exclusion results in a set of features that includes
        `must_include_set` and has the highest averege score.

        Parameters
        ----------
        self : object
            an instance of class `SequentialFeatureSelector`

        search_set : set
            a set of features through which a feature must be selected to be included
            (when `is_forward=True`) or to be excluded (when `is_forward=False`)

        must_include_set : set
            a set of features that must be present in the selected subset of features

        X : numpy.ndarray
            a 2D numpy array. Each row corresponds to one observation and each
            column corresponds to one feature.

        y : numpy.ndarray
            the target variable

        is_forward : bool
            True if it is forward selection. False if it is backward selection

        groups : array-like, with shape (n_samples,), optional
            Group labels for the samples used while splitting the dataset into
            train/test set. Passed to the fit method of the cross-validator.

        feature_groups : list or None (default: None)
            Optional argument for treating certain features as a group.

        fit_params : various, optional
            Additional parameters that are being passed to the estimator.
            For example, `sample_weights=weights`.

        Returns
        -------
        out1 : the selected set of features that has the highest mean of cv scores
        out2 : the mean of cv scores for the selected set of features.
        out3 : all cv scores for the selected set of features
        """
        out = (None, None, None)

        if feature_groups is None:
            feature_groups = [[i] for i in range(X.shape[1])]

        remaining_set = search_set - must_include_set
        remaining = list(remaining_set)
        n = len(remaining)
        if n > 0:
            if is_forward:
                feature_explorer = combinations(remaining, r=1)
            else:
                feature_explorer = combinations(remaining, r=n - 1)

            n_jobs = min(self.n_jobs, n)
            parallel = Parallel(
                n_jobs=n_jobs, verbose=self.verbose, pre_dispatch=self.pre_dispatch
            )
            work = parallel(
                delayed(_utils._calc_score)(
                    self,
                    X,
                    y,
                    tuple(set(p) | must_include_set),
                    groups=groups,
                    feature_groups=feature_groups,
                    **fit_params,
                )
                for p in feature_explorer
            )

            all_avg_scores = []
            all_cv_scores = []
            all_subsets = []
            for new_subset, cv_scores in work:
                all_avg_scores.append(np.nanmean(cv_scores))
                all_cv_scores.append(cv_scores)
                all_subsets.append(new_subset)

            if len(all_avg_scores) > 0:
                # append the results to the all_candidate_logs_ attribute
                self.all_candidate_logs_['subset_indices'].extend(all_subsets)
                self.all_candidate_logs_['mean_score'].extend(all_avg_scores)
                self.all_candidate_logs_['cv_scores'].extend(all_cv_scores)

                # get the best subset
                best = np.argmax(all_avg_scores)
                out = (all_subsets[best], all_avg_scores[best], all_cv_scores[best])

        return out
