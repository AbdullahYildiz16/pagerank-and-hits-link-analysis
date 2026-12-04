from dataclasses import dataclass, field

import numpy as np

from graph import GraphError, WebGraph


@dataclass
class HITSResult:
    hubs: np.ndarray
    authorities: np.ndarray
    labels: list
    iterations: int
    converged: bool
    errors: list = field(default_factory=list)
    hub_errors: list = field(default_factory=list)
    authority_errors: list = field(default_factory=list)

    def hub_ranking(self):
        return self._rank(self.hubs)

    def authority_ranking(self):
        return self._rank(self.authorities)

    def _rank(self, scores):
        order = np.argsort(-scores, kind="stable")
        return [(self.labels[i], float(scores[i])) for i in order]


class HITS:
    def __init__(self, tol=1e-8, max_iter=1000):
        if tol <= 0:
            raise ValueError(f"tol pozitif olmalı, gelen: {tol}")
        if int(max_iter) != max_iter or max_iter < 1:
            raise ValueError(f"max_iter pozitif bir tam sayı olmalı, gelen: {max_iter}")
        self.tol = float(tol)
        self.max_iter = int(max_iter)

    @staticmethod
    def _normalize(v):
        norm = np.linalg.norm(v)
        if norm == 0:
            raise GraphError("Vektör sıfırlandı; grafikte kenar olmayabilir.")
        return v / norm

    def run(self, graph):
        if not isinstance(graph, WebGraph):
            raise TypeError("graph bir WebGraph nesnesi olmalı.")
        if graph.n_edges == 0:
            raise GraphError("HITS için grafikte en az bir kenar olmalı.")

        A = graph.adjacency
        n = graph.n_nodes
        h = np.full(n, 1.0 / np.sqrt(n))
        a = np.zeros(n)
        errors, hub_errors, auth_errors = [], [], []
        converged = False

        for _ in range(self.max_iter):
            a_next = self._normalize(A.T @ h)
            h_next = self._normalize(A @ a_next)
            err_a = float(np.abs(a_next - a).sum())
            err_h = float(np.abs(h_next - h).sum())
            auth_errors.append(err_a)
            hub_errors.append(err_h)
            errors.append(max(err_a, err_h))
            a, h = a_next, h_next
            if err_a < self.tol and err_h < self.tol:
                converged = True
                break

        return HITSResult(
            hubs=h,
            authorities=a,
            labels=list(graph.labels),
            iterations=len(errors),
            converged=converged,
            errors=errors,
            hub_errors=hub_errors,
            authority_errors=auth_errors,
        )


def hits(graph, tol=1e-8, max_iter=1000):
    return HITS(tol=tol, max_iter=max_iter).run(graph)
