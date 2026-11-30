from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence
import numpy as np

Array = np.ndarray


def dominates(a: Array, b: Array) -> bool:
    return bool(np.all(a <= b) and np.any(a < b))


def nondominated_indices(F: Array) -> Array:
    n = len(F)
    keep = np.ones(n, dtype=bool)
    for i in range(n):
        if not keep[i]:
            continue
        for j in range(n):
            if i != j and dominates(F[j], F[i]):
                keep[i] = False
                break
    return np.flatnonzero(keep)


def fast_nondominated_sort(F: Array) -> list[list[int]]:
    n = len(F)
    S: list[list[int]] = [[] for _ in range(n)]
    count = np.zeros(n, dtype=int)
    fronts: list[list[int]] = [[]]
    for p in range(n):
        for q in range(n):
            if p == q:
                continue
            if dominates(F[p], F[q]):
                S[p].append(q)
            elif dominates(F[q], F[p]):
                count[p] += 1
        if count[p] == 0:
            fronts[0].append(p)
    i = 0
    while i < len(fronts) and fronts[i]:
        nxt: list[int] = []
        for p in fronts[i]:
            for q in S[p]:
                count[q] -= 1
                if count[q] == 0:
                    nxt.append(q)
        if nxt:
            fronts.append(nxt)
        i += 1
    return fronts


def crowding_distance(F: Array) -> Array:
    n, m = F.shape
    if n == 0:
        return np.empty(0)
    if n <= 2:
        return np.full(n, np.inf)
    d = np.zeros(n)
    for k in range(m):
        order = np.argsort(F[:, k], kind="mergesort")
        d[order[0]] = d[order[-1]] = np.inf
        span = F[order[-1], k] - F[order[0], k]
        if span <= 1e-15:
            continue
        for i in range(1, n - 1):
            d[order[i]] += (F[order[i + 1], k] - F[order[i - 1], k]) / span
    return d


@dataclass(frozen=True)
class Bounds:
    lower: Array
    upper: Array

    def normalize(self, F: Array) -> Array:
        return (F - self.lower) / np.maximum(self.upper - self.lower, 1e-12)

    def to_jsonable(self) -> dict[str, list[float]]:
        return {"lower": self.lower.tolist(), "upper": self.upper.tolist()}


def common_bounds(fronts: Sequence[Array], margin: float = 0.05) -> Bounds:
    F = np.vstack([f for f in fronts if len(f)])
    lo = np.min(F, axis=0)
    hi = np.max(F, axis=0)
    span = np.maximum(hi - lo, 1e-9)
    return Bounds(lo - margin * span, hi + margin * span)


def hypervolume_2d(F: Array, reference: Array) -> float:
    if len(F) == 0:
        return 0.0
    G = F[np.all(F < reference, axis=1)]
    if len(G) == 0:
        return 0.0
    G = G[nondominated_indices(G)]
    G = G[np.argsort(G[:, 0])]
    hv = 0.0
    y = reference[1]
    for x_i, y_i in G:
        if y_i < y:
            hv += max(0.0, reference[0] - x_i) * max(0.0, y - y_i)
            y = y_i
    return float(hv)


def hv_contributions_2d(F: Array, reference: Array) -> Array:
    total = hypervolume_2d(F, reference)
    c = np.zeros(len(F))
    for i in range(len(F)):
        c[i] = max(0.0, total - hypervolume_2d(np.delete(F, i, axis=0), reference))
    return c


def spacing(F: Array) -> float:
    if len(F) < 2:
        return 0.0
    D = np.linalg.norm(F[:, None, :] - F[None, :, :], axis=2)
    np.fill_diagonal(D, np.inf)
    nearest = np.min(D, axis=1)
    return float(np.std(nearest, ddof=1)) if len(nearest) > 1 else 0.0


def igd_plus(F: Array, reference_front: Array) -> float:
    if len(F) == 0 or len(reference_front) == 0:
        return float("inf")
    distances = []
    for r in reference_front:
        diff = np.maximum(F - r[None, :], 0.0)
        distances.append(np.min(np.linalg.norm(diff, axis=1)))
    return float(np.mean(distances))


def additive_epsilon(F: Array, reference_front: Array) -> float:
    if len(F) == 0 or len(reference_front) == 0:
        return float("inf")
    eps_r = []
    for r in reference_front:
        eps_r.append(np.min(np.max(F - r[None, :], axis=1)))
    return float(np.max(eps_r))


def coverage(A: Array, B: Array) -> float:
    if len(B) == 0:
        return 0.0
    return float(np.mean([any(dominates(a, b) for a in A) for b in B]))
