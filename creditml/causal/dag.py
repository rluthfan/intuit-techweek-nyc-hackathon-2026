"""Causal DAG definition and structural equation utilities."""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Dict, List, Set


@dataclass
class CausalDAG:
    """Directed acyclic graph over feature variables.

    Nodes are feature names; edges encode direct causal dependencies.
    Used for computing interventional distributions via DAG mutilation.

    Example
    -------
    dag = CausalDAG()
    dag.add_edge("stated_annual_revenue", "requested_amount_to_observed_revenue")
    dag.add_edge("aggregate_credit_utilization", "prior_underwriter_score")
    mutilated = dag.mutilate("aggregate_credit_utilization")  # do(agg_util = x)
    """

    nodes: Set[str] = field(default_factory=set)
    # parent -> list of children
    _edges: Dict[str, List[str]] = field(default_factory=dict, repr=False)

    def add_edge(self, parent: str, child: str) -> "CausalDAG":
        self.nodes.update([parent, child])
        self._edges.setdefault(parent, []).append(child)
        return self

    def parents(self, node: str) -> List[str]:
        return [p for p, children in self._edges.items() if node in children]

    def children(self, node: str) -> List[str]:
        return list(self._edges.get(node, []))

    def ancestors(self, node: str) -> Set[str]:
        """All nodes with a directed path to `node`."""
        result: Set[str] = set()
        queue = self.parents(node)
        while queue:
            p = queue.pop()
            if p not in result:
                result.add(p)
                queue.extend(self.parents(p))
        return result

    def mutilate(self, node: str) -> "CausalDAG":
        """Return a copy of the DAG with all incoming edges to `node` removed.

        Implements the do(node=value) graph surgery: the node is no longer
        caused by its parents — it is set externally by the intervention.
        """
        dag = copy.deepcopy(self)
        for parent in list(dag._edges):
            if node in dag._edges[parent]:
                dag._edges[parent].remove(node)
        return dag

    def topological_order(self) -> List[str]:
        """Kahn's algorithm — returns nodes in a valid topological order."""
        in_degree: Dict[str, int] = {n: 0 for n in self.nodes}
        for parent, children in self._edges.items():
            for child in children:
                in_degree[child] = in_degree.get(child, 0) + 1

        queue = [n for n, d in in_degree.items() if d == 0]
        order: List[str] = []
        while queue:
            node = queue.pop(0)
            order.append(node)
            for child in self.children(node):
                in_degree[child] -= 1
                if in_degree[child] == 0:
                    queue.append(child)

        if len(order) != len(self.nodes):
            raise ValueError("Graph contains a cycle — not a valid DAG.")
        return order
