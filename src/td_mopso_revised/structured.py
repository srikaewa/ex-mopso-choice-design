"""Near-balanced initialization and structure-preserving within-column swaps."""
from __future__ import annotations

import numpy as np

from .core import Array, Scenario

Move = tuple[int, int, int, int]


def _has_duplicate_rows(d: Array) -> bool:
    rows = [d[s].tobytes() for s in range(d.shape[0])]
    return len(set(rows)) != len(rows)


def balanced_design(scenario: Scenario, rng: np.random.Generator, max_tries: int = 200) -> Array:
    """Each (mode, attribute) column uses its allowed levels as evenly as possible (counts differ by <=1)."""
    S = scenario.n_sets
    for _ in range(max_tries):
        d = np.empty(scenario.shape, dtype=np.int16)
        for j in range(scenario.n_modes):
            for k in range(scenario.n_attributes):
                levels = np.asarray(scenario.allowed_levels[j][k], dtype=np.int16)
                reps, extra = divmod(S, len(levels))
                col = np.concatenate([np.repeat(levels, reps), rng.permutation(levels)[:extra]])
                d[:, j, k] = rng.permutation(col)
        if not _has_duplicate_rows(d):
            return d
    raise RuntimeError("could not build a balanced design without duplicate choice sets")


def swap_is_valid(design: Array, move: Move) -> bool:
    """True if exchanging the move's two levels differs and creates no duplicate choice set."""
    j, k, s1, s2 = move
    if design[s1, j, k] == design[s2, j, k]:
        return False
    new = apply_swap(design, move)
    S = design.shape[0]
    others = {new[s].tobytes() for s in range(S) if s not in (s1, s2)}
    a, b = new[s1].tobytes(), new[s2].tobytes()
    return a != b and a not in others and b not in others


def propose_swap(design: Array, scenario: Scenario, rng: np.random.Generator,
                 max_tries: int = 50) -> Move | None:
    """Pick a column and two sets with different levels whose exchange creates no duplicate set."""
    S = design.shape[0]
    for _ in range(max_tries):
        j = int(rng.integers(scenario.n_modes)); k = int(rng.integers(scenario.n_attributes))
        s1, s2 = (int(x) for x in rng.choice(S, size=2, replace=False))
        if swap_is_valid(design, (j, k, s1, s2)):
            return j, k, s1, s2
    return None


def apply_swap(design: Array, move: Move) -> Array:
    j, k, s1, s2 = move
    new = design.copy()
    new[s1, j, k], new[s2, j, k] = design[s2, j, k], design[s1, j, k]
    return new


def level_counts(design: Array, scenario: Scenario) -> dict[tuple[int, int], tuple[int, ...]]:
    return {(j, k): tuple(int(np.sum(design[:, j, k] == lev)) for lev in scenario.allowed_levels[j][k])
            for j in range(scenario.n_modes) for k in range(scenario.n_attributes)}


def column_match_crossover(a: Array, b: Array, scenario: Scenario, rng: np.random.Generator,
                           col_prob: float = 0.5) -> Array | None:
    """Swap-aware crossover: rearrange parent ``a`` toward parent ``b`` in a random subset of columns.

    In each chosen column the entries of ``a`` are exchanged among sets until they agree with ``b`` wherever
    ``a``'s own multiset of levels allows, so every column keeps the level counts of ``a`` exactly.
    Returns None if the child contains a duplicate choice set.
    """
    child = a.copy()
    chosen = False
    for j in range(scenario.n_modes):
        for k in range(scenario.n_attributes):
            if rng.random() >= col_prob:
                continue
            chosen = True
            x, y = child[:, j, k], b[:, j, k]
            for s in range(len(x)):
                if x[s] == y[s]:
                    continue
                cand = [t for t in range(s + 1, len(x)) if x[t] == y[s]]
                if not cand:
                    continue
                prefer = [t for t in cand if x[t] != y[t]]
                t = (prefer or cand)[0]
                x[s], x[t] = x[t], x[s]
    if not chosen or _has_duplicate_rows(child):
        return None
    return child
