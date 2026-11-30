from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Callable, Mapping, Sequence
import numpy as np

from .core import Array, Scenario, ModelSpec, PriorSpec


@dataclass(frozen=True)
class ObjectiveProfile:
    name: str
    objectives: tuple[str, ...]
    description: str


PROFILES: dict[str, ObjectiveProfile] = {
    "B-LB": ObjectiveProfile("B-LB", ("bayes_d_error", "alt_level_imbalance"),
                             "Bayesian D-error versus alternative-specific level imbalance"),
    "B-COND": ObjectiveProfile("B-COND", ("bayes_d_error", "log_condition"),
                               "Bayesian D-error versus information-matrix conditioning"),
    "B-PROB": ObjectiveProfile("B-PROB", ("bayes_d_error", "probability_imbalance"),
                               "Bayesian D-error versus probability-entropy imbalance"),
    "L-PROB": ObjectiveProfile("L-PROB", ("local_d_error", "probability_imbalance"),
                               "Local D-error versus probability-entropy imbalance"),
    "EX-2": ObjectiveProfile("EX-2", ("bayes_d_error", "probability_imbalance"),
                             "EX-MOPSO two-objective profile: Bayesian D-error versus probability imbalance"),
    "EX-4": ObjectiveProfile("EX-4", ("bayes_d_error", "probability_imbalance", "log_condition", "realism_penalty"),
                             "EX-MOPSO four-objective profile: adds information conditioning and realism penalty"),
}


def softmax(u: Array) -> Array:
    z = u - np.max(u, axis=-1, keepdims=True)
    e = np.exp(np.clip(z, -700, 700))
    return e / np.sum(e, axis=-1, keepdims=True)


def probabilities(X: Array, theta: Array) -> Array:
    # X: S,J,p; theta: p or M,p
    if theta.ndim == 1:
        return softmax(np.einsum("sjp,p->sj", X, theta))
    return softmax(np.einsum("sjp,mp->msj", X, theta))


def information_matrices(X: Array, theta: Array, ridge: float = 0.0) -> Array:
    """Return one or a batch of per-respondent Fisher information matrices."""
    p = X.shape[-1]
    if theta.ndim == 1:
        P = probabilities(X, theta)
        first = np.einsum("sj,sjp,sjq->pq", P, X, X, optimize=True)
        mean = np.einsum("sj,sjp->sp", P, X, optimize=True)
        second = np.einsum("sp,sq->pq", mean, mean, optimize=True)
        return first - second + ridge * np.eye(p)
    P = probabilities(X, theta)
    first = np.einsum("msj,sjp,sjq->mpq", P, X, X, optimize=True)
    mean = np.einsum("msj,sjp->msp", P, X, optimize=True)
    second = np.einsum("msp,msq->mpq", mean, mean, optimize=True)
    return first - second + ridge * np.eye(p)[None, :, :]


def d_error_from_information(info: Array, ridge: float = 1e-10) -> float:
    p = info.shape[-1]
    sign, logdet = np.linalg.slogdet(info + ridge * np.eye(p))
    if sign <= 0 or not np.isfinite(logdet):
        return 1e6
    return float(np.exp(-logdet / p))


class DesignEvaluator:
    """Fast, cached objective evaluator with transparent diagnostics."""

    def __init__(self, scenario: Scenario, model: ModelSpec, prior: PriorSpec,
                 bayes_draws: int = 16, draw_seed: int = 20260715, ridge: float = 1e-10):
        self.scenario = scenario
        self.model = model
        self.prior = prior
        self.prior.validate(model.n_parameters(scenario))
        self.draws = prior.sobol_draws(bayes_draws, draw_seed)
        self.ridge = ridge
        self._cache: dict[str, dict[str, float]] = {}
        self._vector_cache: dict[tuple[str, tuple[str, ...]], Array] = {}
        self.evaluations = 0

    def clear_cache(self) -> None:
        self._cache.clear()
        self._vector_cache.clear()
        self.evaluations = 0

    def evaluate_all(self, design: Array) -> dict[str, float]:
        key = self.scenario.design_hash(design)
        cached = self._cache.get(key)
        if cached is not None:
            return cached
        self.evaluations += 1
        X = self.model.design_matrix(design, self.scenario)
        p = X.shape[-1]
        info_local = information_matrices(X, self.prior.mean, ridge=0.0)
        rank = int(np.linalg.matrix_rank(info_local, tol=1e-10))
        eig = np.linalg.eigvalsh((info_local + info_local.T) / 2)
        min_eig = float(np.min(eig))
        positive = eig[eig > 1e-10]
        cond = float(np.max(eig) / np.min(positive)) if len(positive) == p else 1e12
        local_d = d_error_from_information(info_local, self.ridge)

        infos = information_matrices(X, self.draws, ridge=0.0)
        signs, logdets = np.linalg.slogdet(infos + self.ridge * np.eye(p)[None, :, :])
        if np.any(signs <= 0) or np.any(~np.isfinite(logdets)):
            bayes_d = 1e6
        else:
            bayes_d = float(np.exp(-np.mean(logdets) / p))

        P = probabilities(X, self.prior.mean)
        H = -np.sum(P * np.log(np.clip(P, 1e-15, 1.0)), axis=1) / np.log(self.scenario.n_modes)
        pmax = np.max(P, axis=1)

        attr = self.model.attribute_matrix(design, self.scenario)
        std = np.std(attr, axis=0)
        attr = attr[:, std > 1e-12]
        if attr.shape[1] < 2:
            corr_mean = corr_max = 0.0
        else:
            C = np.corrcoef(attr, rowvar=False)
            vals = np.abs(C[np.triu_indices_from(C, k=1)])
            vals = vals[np.isfinite(vals)]
            corr_mean = float(np.mean(vals)) if len(vals) else 0.0
            corr_max = float(np.max(vals)) if len(vals) else 0.0

        metrics = {
            "local_d_error": local_d,
            "bayes_d_error": bayes_d,
            "alt_level_imbalance": self._alt_level_imbalance(design),
            "aggregate_level_imbalance": self._aggregate_level_imbalance(design),
            "coded_corr_mean": corr_mean,
            "coded_corr_max": corr_max,
            "log_condition": float(np.log10(max(cond, 1.0))),
            "condition_number": cond,
            "rank": float(rank),
            "min_eigenvalue": min_eig,
            "probability_imbalance": float(1.0 - np.mean(H)),
            "mean_entropy": float(np.mean(H)),
            "mean_pmax": float(np.mean(pmax)),
            "p90_pmax": float(np.quantile(pmax, 0.90)),
            "share_pmax_gt_080": float(np.mean(pmax > 0.80)),
            "share_pmax_gt_090": float(np.mean(pmax > 0.90)),
            "dominated_alt_rate": self._dominance(design)[0],
            "dominated_set_rate": self._dominance(design)[1],
            "realism_penalty": self._realism(design),
            "duplicate_set_rate": self._duplicate_rate(design),
        }
        self._cache[key] = metrics
        return metrics

    def vector(self, design: Array, profile: ObjectiveProfile | Sequence[str]) -> Array:
        """Evaluate only active objectives during search; full diagnostics remain available via evaluate_all."""
        names = profile.objectives if isinstance(profile, ObjectiveProfile) else tuple(profile)
        key = self.scenario.design_hash(design)
        ckey = (key, names)
        cached = self._vector_cache.get(ckey)
        if cached is not None:
            return cached.copy()
        self.evaluations += 1
        X = None
        out: dict[str, float] = {}
        need_X = any(n in {"local_d_error", "bayes_d_error", "log_condition", "probability_imbalance",
                              "coded_corr_mean", "coded_corr_max"} for n in names)
        if need_X:
            X = self.model.design_matrix(design, self.scenario)
        if "bayes_d_error" in names:
            p = X.shape[-1]
            infos = information_matrices(X, self.draws, ridge=0.0)
            signs, logdets = np.linalg.slogdet(infos + self.ridge * np.eye(p)[None, :, :])
            out["bayes_d_error"] = 1e6 if np.any(signs <= 0) else float(np.exp(-np.mean(logdets) / p))
        if any(n in names for n in ("local_d_error", "log_condition")):
            info = information_matrices(X, self.prior.mean, ridge=0.0)
            if "local_d_error" in names:
                out["local_d_error"] = d_error_from_information(info, self.ridge)
            if "log_condition" in names:
                eig = np.linalg.eigvalsh((info + info.T) / 2)
                positive = eig[eig > 1e-10]
                cond = float(np.max(eig) / np.min(positive)) if len(positive) == len(eig) else 1e12
                out["log_condition"] = float(np.log10(max(cond, 1.0)))
        if "probability_imbalance" in names:
            P = probabilities(X, self.prior.mean)
            H = -np.sum(P * np.log(np.clip(P, 1e-15, 1.0)), axis=1) / np.log(self.scenario.n_modes)
            out["probability_imbalance"] = float(1.0 - np.mean(H))
        if "alt_level_imbalance" in names:
            out["alt_level_imbalance"] = self._alt_level_imbalance(design)
        if any(n in names for n in ("coded_corr_mean", "coded_corr_max")):
            attr = self.model.attribute_matrix(design, self.scenario)
            std = np.std(attr, axis=0); attr = attr[:, std > 1e-12]
            if attr.shape[1] < 2:
                mean = mx = 0.0
            else:
                C = np.corrcoef(attr, rowvar=False)
                vals = np.abs(C[np.triu_indices_from(C, k=1)]); vals = vals[np.isfinite(vals)]
                mean = float(np.mean(vals)) if len(vals) else 0.0; mx = float(np.max(vals)) if len(vals) else 0.0
            out["coded_corr_mean"] = mean; out["coded_corr_max"] = mx
        # fallback for uncommon custom objectives
        missing = [n for n in names if n not in out]
        if missing:
            full = self.evaluate_all(design)
            out.update({n: full[n] for n in missing})
        vec = np.asarray([out[n] for n in names], dtype=float)
        self._vector_cache[ckey] = vec.copy()
        return vec

    def _alt_level_imbalance(self, design: Array) -> float:
        total = 0.0
        terms = 0
        S = self.scenario.n_sets
        for j in range(self.scenario.n_modes):
            for k in range(self.scenario.n_attributes):
                allowed = self.scenario.allowed_levels[j][k]
                counts = np.asarray([np.sum(design[:, j, k] == l) for l in allowed], dtype=float)
                # nearest feasible balanced target: floor/ceil allocations
                q, r = divmod(S, len(allowed))
                target = np.full(len(allowed), q, dtype=float)
                # compare sorted counts to best permutation of q/q+1 targets
                target[:r] += 1.0
                total += float(np.sum((np.sort(counts) - np.sort(target)) ** 2))
                terms += S
        return total / max(1, terms)

    def _aggregate_level_imbalance(self, design: Array) -> float:
        SJ = self.scenario.n_sets * self.scenario.n_modes
        total = 0.0
        for k, L in enumerate(self.scenario.level_counts):
            counts = np.bincount(design[:, :, k].ravel(), minlength=L)
            total += float(np.sum((counts - SJ / L) ** 2))
        return total / SJ

    def _dominance(self, design: Array) -> tuple[float, float]:
        dominated = 0
        affected_sets = 0
        S, J, K = design.shape
        vals = np.empty((S, J, K), dtype=float)
        for k in range(K):
            lookup = np.asarray(self.scenario.level_values[k], dtype=float)
            vals[:, :, k] = lookup[design[:, :, k]] * self.scenario.directions[k]
        for s in range(S):
            set_has = False
            for w in range(J):
                for b in range(J):
                    if b == w:
                        continue
                    if np.all(vals[s, b] >= vals[s, w]) and np.any(vals[s, b] > vals[s, w]):
                        dominated += 1
                        set_has = True
                        break
            affected_sets += int(set_has)
        return dominated / (S * J), affected_sets / S

    def _realism(self, design: Array) -> float:
        checks = 0
        weighted = 0.0
        for r in self.scenario.realism_rules:
            for s in range(self.scenario.n_sets):
                checks += 1
                if r.violated(design[s, r.mode]):
                    weighted += r.weight
        return weighted / max(1, checks)

    def _duplicate_rate(self, design: Array) -> float:
        hashes = [design[s].tobytes() for s in range(self.scenario.n_sets)]
        return 1.0 - len(set(hashes)) / len(hashes)


def profile_diagnostics(evaluator: DesignEvaluator, designs: Sequence[Array]) -> list[dict[str, float]]:
    return [evaluator.evaluate_all(d) for d in designs]
