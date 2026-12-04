from dataclasses import dataclass, field

import numpy as np

from graph import WebGraph

MODES = ("naive", "teleport", "google")


@dataclass
class PageRankResult:
    scores: np.ndarray
    labels: list
    alpha: float
    mode: str
    iterations: int
    converged: bool
    errors: list = field(default_factory=list)
    mass: list = field(default_factory=list)
    history: np.ndarray | None = None

    def ranking(self):
        order = np.argsort(-self.scores, kind="stable")
        return [(self.labels[i], float(self.scores[i])) for i in order]


class PageRank:
    def __init__(self, alpha=0.85, mode="google", tol=1e-8, max_iter=1000, keep_history=True):
        if mode not in MODES:
            raise ValueError(f"mode {MODES} değerlerinden biri olmalı, gelen: '{mode}'")
        if not 0.0 <= alpha <= 1.0:
            raise ValueError(f"alpha [0, 1] aralığında olmalı, gelen: {alpha}")
        if tol <= 0:
            raise ValueError(f"tol pozitif olmalı, gelen: {tol}")
        if int(max_iter) != max_iter or max_iter < 1:
            raise ValueError(f"max_iter pozitif bir tam sayı olmalı, gelen: {max_iter}")
        self.alpha = float(alpha)
        self.mode = mode
        self.tol = float(tol)
        self.max_iter = int(max_iter)
        self.keep_history = keep_history

    def step(self, M, r, dead_mask):
        n = r.shape[0]
        Mr = M @ r
        if self.mode == "naive":
            return Mr
        if self.mode == "teleport":
            return self.alpha * Mr + (1.0 - self.alpha) / n  # teleport
        leaked = r[dead_mask].sum() / n  # dead end
        return self.alpha * (Mr + leaked) + (1.0 - self.alpha) / n

    def run(self, graph, r0=None):
        if not isinstance(graph, WebGraph):
            raise TypeError("graph bir WebGraph nesnesi olmalı.")
        n = graph.n_nodes
        M = graph.transition_matrix()
        dead_mask = graph.out_degrees() == 0

        r = self._initial_vector(n, r0)
        errors, mass = [], [float(r.sum())]
        history = [r.copy()] if self.keep_history else None
        converged = False

        for _ in range(self.max_iter):
            r_next = self.step(M, r, dead_mask)
            err = float(np.abs(r_next - r).sum())
            errors.append(err)
            mass.append(float(r_next.sum()))
            if self.keep_history:
                history.append(r_next.copy())
            r = r_next
            if err < self.tol:
                converged = True
                break

        return PageRankResult(
            scores=r,
            labels=list(graph.labels),
            alpha=self.alpha,
            mode=self.mode,
            iterations=len(errors),
            converged=converged,
            errors=errors,
            mass=mass,
            history=np.array(history) if self.keep_history else None,
        )

    @staticmethod
    def _initial_vector(n, r0):
        if r0 is None:
            return np.full(n, 1.0 / n)
        r0 = np.asarray(r0, dtype=float)
        if r0.shape != (n,):
            raise ValueError(f"r0 uzunluğu {n} olmalı, gelen: {r0.shape}")
        if np.any(r0 < 0) or not np.isclose(r0.sum(), 1.0):
            raise ValueError("r0 negatif olmayan ve toplamı 1 olan bir vektör olmalı.")
        return r0.copy()


def pagerank(graph, alpha=0.85, mode="google", tol=1e-8, max_iter=1000):
    return PageRank(alpha=alpha, mode=mode, tol=tol, max_iter=max_iter).run(graph)
