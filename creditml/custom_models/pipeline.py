from sklearn.utils.validation import check_is_fitted
from sklearn.exceptions import NotFittedError
from sklearn.pipeline import Pipeline

class IncrementalPipeline(Pipeline):
    def partial_fit(self, X, y, classes=None, **fit_params):
        Xt = X
        # 1) Upstream transformers
        for name, transformer in self.steps[:-1]:
            if hasattr(transformer, "partial_fit"):
                # incremental fitting
                # many .partial_fit(X, y=None) signatures allow omitting y
                transformer.partial_fit(Xt, y)  
                Xt = transformer.transform(Xt)
            else:
                # one-time fit / then transform
                try:
                    check_is_fitted(transformer)
                    Xt = transformer.transform(Xt)
                except NotFittedError:
                    Xt = transformer.fit_transform(Xt, y)

        # 2) Final estimator
        final_name, final_estimator = self.steps[-1]
        if not hasattr(final_estimator, "partial_fit"):
            raise TypeError(f"Estimator `{final_name}` does not support partial_fit")

        # enforce classes on first call
        if not hasattr(final_estimator, "_classes") and classes is None:
            raise ValueError("`classes` must be provided for the first call to partial_fit")

        if hasattr(final_estimator, "_classes"):
            final_estimator.partial_fit(Xt, y, **fit_params)
        else:
            final_estimator.partial_fit(Xt, y, classes=classes, **fit_params)
            final_estimator._classes = classes

        return self