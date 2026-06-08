"""Interventional prediction via DAG mutilation.

Implements P(Y | do(feature = value)) — the post-intervention default probability
after setting a single feature to a specified value by external action.

Two modes
---------
naive       Swap the feature value and re-predict.  Fast but biased: ignores
            correlations between the intervened feature and its causes, producing
            a prediction outside the true interventional distribution.

structural  Apply do-calculus graph surgery (mutilate the DAG), then propagate
            the intervention through downstream structural equations before
            re-predicting.  Reduces positive bias from correlated feature noise.

The `intervenable` flag in the data dictionary marks which features are valid
intervention targets.  Non-intervenable features (e.g. business_id, sector)
should not appear as intervention targets.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from typing import Callable

from .dag import CausalDAG


def predict_interventional(
    model,
    X: pd.DataFrame,
    feature_name: str,
    intervention_value: float,
    dag: CausalDAG | None = None,
    structural_equations: dict[str, Callable[[pd.DataFrame], pd.Series]] | None = None,
) -> np.ndarray:
    """Predict P(Y=1 | do(feature_name = intervention_value)) for each row in X.

    Parameters
    ----------
    model
        Fitted classifier with predict_proba(X) -> array shape (n, 2).
    X
        Feature matrix with original (observed) values.
    feature_name
        The feature being intervened on.  Must be intervenable.
    intervention_value
        The value to set the feature to (scalar, applied to all rows).
    dag
        Optional CausalDAG.  If provided, DAG mutilation is applied and
        downstream structural equations are used to propagate the intervention.
        If None, falls back to naive perturbation (positive bias warning applies).
    structural_equations
        Optional dict mapping downstream feature names to callables
        ``f(X_cf) -> pd.Series`` that recompute each feature's value
        after the intervention.  Keys are child/descendant feature names.
        If a downstream feature has no equation provided, it is left unchanged
        (conservative approximation).

    Returns
    -------
    np.ndarray of shape (n,) with interventional PD estimates in [0, 1].
    """
    X_cf = X.copy()
    X_cf[feature_name] = intervention_value

    if dag is not None:
        mutilated_dag = dag.mutilate(feature_name)
        # Propagate through downstream nodes in topological order
        descendants = _get_descendants(mutilated_dag, feature_name)
        if structural_equations and descendants:
            # Process in topological order so upstream changes flow downstream
            try:
                order = mutilated_dag.topological_order()
            except ValueError:
                order = list(descendants)
            for node in order:
                if node in descendants and node in structural_equations:
                    X_cf[node] = structural_equations[node](X_cf).values

    return model.predict_proba(X_cf)[:, 1]


def batch_interventional(
    model,
    X: pd.DataFrame,
    queries: pd.DataFrame,
    dag: CausalDAG | None = None,
    structural_equations: dict[str, Callable[[pd.DataFrame], pd.Series]] | None = None,
) -> pd.Series:
    """Run all rows of an intervention_queries DataFrame through predict_interventional.

    Parameters
    ----------
    queries
        DataFrame with columns: query_id, applicant_id, feature_name, intervention_value.
        applicant_id must be indexable in X (X.index or X['applicant_id'] column).

    Returns
    -------
    pd.Series indexed by query_id with interventional PD values.
    """
    if "applicant_id" in X.columns:
        X_indexed = X.set_index("applicant_id")
    else:
        X_indexed = X

    results = {}
    for _, row in queries.iterrows():
        app_id = row["applicant_id"]
        feature = row["feature_name"]
        value = float(row["intervention_value"])

        if app_id not in X_indexed.index:
            results[row["query_id"]] = np.nan
            continue

        X_single = X_indexed.loc[[app_id]]
        pd_cf = predict_interventional(
            model, X_single, feature, value, dag=dag,
            structural_equations=structural_equations,
        )
        results[row["query_id"]] = float(pd_cf[0])

    return pd.Series(results, name="predicted_pd_cf")


def _get_descendants(dag: CausalDAG, node: str) -> set[str]:
    """All nodes reachable from `node` via directed edges (after mutilation)."""
    visited: set[str] = set()
    queue = dag.children(node)
    while queue:
        child = queue.pop()
        if child not in visited:
            visited.add(child)
            queue.extend(dag.children(child))
    return visited
