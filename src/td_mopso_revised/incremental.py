"""Incremental Bayesian/local MNL evaluation for within-column swaps.

The MNL information matrix is a sum over choice sets, so exchanging the levels of one
(alternative, attribute) column between two sets changes only two summands. States cache the
per-set terms and recompute only those two.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .core import Array
from .objectives import DesignEvaluator, softmax

_FAST = {"bayes_d_error", "probability_imbalance", "log_condition", "local_d_error"}


def _set_info(X: Array, thetas: Array) -> Array:
    """Per-set information for each theta: X (n,J,p), thetas (M,p) -> (n,M,p,p)."""
    P = softmax(np.einsum("sjp,mp->msj", X, thetas))
    first = np.einsum("msj,sjp,sjq->mspq", P, X, X, optimize=True)
    mean = np.einsum("msj,sjp->msp", P, X, optimize=True)
    second = np.einsum("msp,msq->mspq", mean, mean, optimize=True)
    return np.moveaxis(first - second, 1, 0)


def _entropy(X: Array, theta: Array, n_modes: int) -> Array:
    P = softmax(np.einsum("sjp,p->sj", X, theta))
    return -np.sum(P * np.log(np.clip(P, 1e-15, 1.0)), axis=1) / np.log(n_modes)


@dataclass
class EvalState:
    design: Array
    X: Array
    draw_info: list          # S entries of (M,p,p)
    local_info: list         # S entries of (p,p)
    entropy: Array           # (S,)
    draw_total: Array        # (M,p,p)
    local_total: Array       # (p,p)
    owner: "IncrementalEvaluator"

    def metrics(self, names: Sequence[str]) -> Array:
        ev = self.owner.evaluator
        p = self.local_total.shape[0]
        eye = np.eye(p)
        full = None
        out = []
        for n in names:
            if n == "bayes_d_error":
                signs, logdets = np.linalg.slogdet(self.draw_total + ev.ridge * eye[None])
                out.append(1e6 if np.any(signs <= 0) else float(np.exp(-np.mean(logdets) / p)))
            elif n == "local_d_error":
                sign, logdet = np.linalg.slogdet(self.local_total + ev.ridge * eye)
                out.append(1e6 if sign <= 0 or not np.isfinite(logdet) else float(np.exp(-logdet / p)))
            elif n == "log_condition":
                eig = np.linalg.eigvalsh((self.local_total + self.local_total.T) / 2)
                positive = eig[eig > 1e-10]
                cond = float(np.max(eig) / np.min(positive)) if len(positive) == len(eig) else 1e12
                out.append(float(np.log10(max(cond, 1.0))))
            elif n == "probability_imbalance":
                out.append(float(1.0 - np.mean(self.entropy)))
            elif n == "realism_penalty":
                out.append(float(ev._realism(self.design)))
            elif n in ("dominated_alt_rate", "dominated_set_rate"):
                out.append(float(ev._dominance(self.design)[0 if n == "dominated_alt_rate" else 1]))
            else:
                if full is None:
                    full = ev.evaluate_all(self.design)
                out.append(full[n])
        return np.asarray(out, dtype=float)


class IncrementalEvaluator:
    def __init__(self, evaluator: DesignEvaluator):
        self.evaluator = evaluator
        self.evaluations = 0
        self._theta = evaluator.prior.mean[None, :]

    def state(self, design: Array) -> EvalState:
        ev = self.evaluator
        self.evaluations += 1
        X = ev.model.design_matrix(design, ev.scenario)
        A = _set_info(X, ev.draws)
        B = _set_info(X, self._theta)[:, 0]
        return EvalState(design.copy(), X, list(A), list(B),
                         _entropy(X, ev.prior.mean, ev.scenario.n_modes),
                         A.sum(axis=0), B.sum(axis=0), self)

    def swap_state(self, state: EvalState, j: int, k: int, s1: int, s2: int) -> EvalState:
        ev = self.evaluator
        sc = ev.scenario
        self.evaluations += 1
        design = state.design.copy()
        design[s1, j, k], design[s2, j, k] = state.design[s2, j, k], state.design[s1, j, k]
        X = state.X.copy()
        n_asc = sc.n_modes - 1 if ev.model.include_asc else 0
        col = n_asc + sum(L - 1 for L in sc.level_counts[:k])
        L = sc.level_counts[k]
        for s in (s1, s2):
            lev = design[s, j, k]
            for q in range(L - 1):
                X[s, j, col + q] = 1.0 if lev == q else (-1.0 if lev == L - 1 else 0.0)
        idx = [s1, s2]
        Xs = X[idx]
        A_new = _set_info(Xs, ev.draws)
        B_new = _set_info(Xs, self._theta)[:, 0]
        draw_info = list(state.draw_info); local_info = list(state.local_info)
        draw_total = state.draw_total.copy(); local_total = state.local_total.copy()
        for pos, s in enumerate(idx):
            draw_total += A_new[pos] - draw_info[s]
            local_total += B_new[pos] - local_info[s]
            draw_info[s] = A_new[pos]; local_info[s] = B_new[pos]
        entropy = state.entropy.copy()
        entropy[idx] = _entropy(Xs, ev.prior.mean, sc.n_modes)
        return EvalState(design, X, draw_info, local_info, entropy, draw_total, local_total, self)


@dataclass
class FullState:
    """Same interface as EvalState but every metric is a full recompute (ablation reference)."""
    design: Array
    owner: "FullEvaluator"

    def metrics(self, names: Sequence[str]) -> Array:
        return self.owner.evaluator.vector(self.design, tuple(names))


class FullEvaluator:
    def __init__(self, evaluator: DesignEvaluator):
        self.evaluator = evaluator
        self.evaluations = 0

    def state(self, design: Array) -> FullState:
        self.evaluations += 1
        return FullState(design.copy(), self)

    def swap_state(self, state: FullState, j: int, k: int, s1: int, s2: int) -> FullState:
        self.evaluations += 1
        design = state.design.copy()
        design[s1, j, k], design[s2, j, k] = state.design[s2, j, k], state.design[s1, j, k]
        return FullState(design, self)

    def cell_state(self, state: FullState, rng, scenario) -> FullState | None:
        """Unstructured move: change one random cell to another allowed level, then repair duplicate sets."""
        from .repair import repair_design
        design = state.design.copy()
        for _ in range(20):
            s = int(rng.integers(scenario.n_sets)); j = int(rng.integers(scenario.n_modes)); k = int(rng.integers(scenario.n_attributes))
            choices = [x for x in scenario.allowed_levels[j][k] if x != int(design[s, j, k])]
            if choices:
                design[s, j, k] = int(rng.choice(choices)); break
        else:
            return None
        design = repair_design(design, scenario, rng, "deterministic")[0]
        self.evaluations += 1
        return FullState(design, self)
