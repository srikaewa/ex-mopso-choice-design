"""Alternative-specific linear MNL used only as a downstream robustness check.

Per-level effects coding with alternative-specific coefficients is not identifiable with the
benchmark's 8-16 choice sets (urban commute would need about 40 parameters from 36 free
probabilities). This model keeps one linear sensitivity per (alternative, attribute) on level
scores in [-1, 1], plus the J-1 alternative-specific constants.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .core import Array, ModelSpec, PriorSpec, Scenario


def level_score(level: int, n_levels: int) -> float:
    return 2.0 * level / (n_levels - 1) - 1.0


@dataclass(frozen=True)
class ASLinearModel:
    reference_mode: int = 0
    include_asc: bool = True

    def parameter_names(self, scenario: Scenario) -> tuple[str, ...]:
        names = [f"ASC[{m}]" for j, m in enumerate(scenario.modes) if j != self.reference_mode]
        names += [f"{a}@{m}" for m in scenario.modes for a in scenario.attributes]
        return tuple(names)

    def n_parameters(self, scenario: Scenario) -> int:
        return len(self.parameter_names(scenario))

    def design_matrix(self, design: Array, scenario: Scenario) -> Array:
        S, J, K = design.shape
        X = np.zeros((S, J, self.n_parameters(scenario)))
        col = 0
        for j in range(J):
            if j != self.reference_mode:
                X[:, j, col] = 1.0
                col += 1
        for j in range(J):
            for k in range(K):
                L = scenario.level_counts[k]
                X[:, j, col] = [level_score(int(l), L) for l in design[:, j, k]]
                col += 1
        return X


def as_prior(scenario: Scenario, generic_model: ModelSpec, generic_prior: PriorSpec, as_model: ASLinearModel,
             perturb: float = 0.25) -> PriorSpec:
    """Deterministic AS-linear truth: per-attribute least-squares slope of the generic level utilities,
    scaled per alternative by (1 + perturb * sin(j + k + 1))."""
    n_asc = scenario.n_modes - 1
    mean = list(generic_prior.mean[:n_asc])
    pos = n_asc
    slopes = []
    for k, L in enumerate(scenario.level_counts):
        theta = generic_prior.mean[pos:pos + L - 1]
        pos += L - 1
        u = np.append(theta, -theta.sum())
        s = np.array([level_score(l, L) for l in range(L)])
        slopes.append(float(np.sum(s * u) / np.sum(s * s)))
    for j in range(scenario.n_modes):
        for k in range(scenario.n_attributes):
            mean.append(slopes[k] * (1.0 + perturb * np.sin(j + k + 1.0)))
    mean = np.asarray(mean)
    sd = np.concatenate([np.full(n_asc, 0.20), np.maximum(0.18, 0.25 * np.abs(mean[n_asc:]))])
    return PriorSpec(mean=mean, covariance=np.diag(sd ** 2),
                     source="Synthetic alternative-specific linear truth derived from the generic benchmark prior",
                     name="synthetic_as_linear")


def as_validation_matrix(scenario: Scenario, model: ASLinearModel, seed: int, n_sets: int = 80) -> Array:
    rng = np.random.default_rng(seed)
    parts = []
    while sum(p.shape[0] for p in parts) < n_sets:
        parts.append(scenario.random_design(rng))
    return model.design_matrix(np.concatenate(parts, axis=0)[:n_sets], scenario)
