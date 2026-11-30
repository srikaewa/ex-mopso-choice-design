from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from typing import Callable
import numpy as np

from .core import Array, Scenario
from .objectives import DesignEvaluator, ObjectiveProfile
from .algorithms import AlgorithmConfig, run_td_mopso
from .metrics import Bounds
from .repair import repair_design


@dataclass
class BaselineResult:
    method: str
    design: Array
    metrics: dict[str, float]
    runtime: float
    evaluations: int


def _random_coordinate(design: Array, scenario: Scenario, rng: np.random.Generator) -> Array:
    d = design.copy()
    s = int(rng.integers(scenario.n_sets)); j = int(rng.integers(scenario.n_modes)); k = int(rng.integers(scenario.n_attributes))
    allowed = scenario.allowed_levels[j][k]
    choices = [x for x in allowed if x != int(d[s,j,k])]
    if choices:
        d[s,j,k] = int(rng.choice(choices))
    return d


def random_design(scenario: Scenario, evaluator: DesignEvaluator, seed: int) -> BaselineResult:
    rng = np.random.default_rng(seed); t0 = perf_counter()
    d = repair_design(scenario.random_design(rng), scenario, rng, "deterministic")[0]
    return BaselineResult("random", d, evaluator.evaluate_all(d), perf_counter()-t0, 1)


def near_orthogonal(scenario: Scenario, evaluator: DesignEvaluator, seed: int, budget: int = 984) -> BaselineResult:
    """Randomized lexicographic search for alternative-level balance then coded correlation."""
    rng = np.random.default_rng(seed); t0 = perf_counter()
    best = None; best_key = (np.inf, np.inf, np.inf)
    for _ in range(budget):
        d = repair_design(scenario.random_design(rng), scenario, rng, "deterministic")[0]
        m = evaluator.evaluate_all(d)
        key = (m["alt_level_imbalance"], m["coded_corr_max"], m["bayes_d_error"])
        if key < best_key:
            best, best_key = d, key
    assert best is not None
    return BaselineResult("near_orthogonal", best, evaluator.evaluate_all(best), perf_counter()-t0, budget)


def coordinate_exchange(scenario: Scenario, evaluator: DesignEvaluator, seed: int, budget: int = 984) -> BaselineResult:
    rng = np.random.default_rng(seed); t0 = perf_counter(); evals = 0
    d = repair_design(scenario.random_design(rng), scenario, rng, "deterministic")[0]
    f = evaluator.evaluate_all(d)["bayes_d_error"]; evals += 1
    coords = [(s,j,k) for s in range(scenario.n_sets) for j in range(scenario.n_modes) for k in range(scenario.n_attributes)]
    improved = True
    while evals < budget and improved:
        improved = False
        rng.shuffle(coords)
        for s,j,k in coords:
            current = int(d[s,j,k]); best_level = current; best_f = f
            for level in scenario.allowed_levels[j][k]:
                if level == current or evals >= budget: continue
                c = d.copy(); c[s,j,k] = level
                c = repair_design(c, scenario, rng, "deterministic")[0]
                fc = evaluator.evaluate_all(c)["bayes_d_error"]; evals += 1
                if fc < best_f:
                    best_f, best_level = fc, level
            if best_level != current:
                d[s,j,k] = best_level; d = repair_design(d, scenario, rng, "deterministic")[0]
                f = best_f; improved = True
            if evals >= budget: break
    return BaselineResult("coordinate_exchange", d, evaluator.evaluate_all(d), perf_counter()-t0, evals)


def simulated_annealing(scenario: Scenario, evaluator: DesignEvaluator, seed: int, budget: int = 984) -> BaselineResult:
    rng = np.random.default_rng(seed); t0 = perf_counter()
    d = repair_design(scenario.random_design(rng), scenario, rng, "deterministic")[0]
    f = evaluator.evaluate_all(d)["bayes_d_error"]; best = d.copy(); bestf = f
    for t in range(1, budget):
        c = _random_coordinate(d, scenario, rng)
        c = repair_design(c, scenario, rng, "deterministic")[0]
        fc = evaluator.evaluate_all(c)["bayes_d_error"]
        T = 0.05 * (1 - t / budget) + 1e-5
        if fc < f or rng.random() < np.exp(-(fc-f)/T):
            d, f = c, fc
        if f < bestf:
            best, bestf = d.copy(), f
    return BaselineResult("simulated_annealing", best, evaluator.evaluate_all(best), perf_counter()-t0, budget)


def single_objective_ga(scenario: Scenario, evaluator: DesignEvaluator, seed: int,
                        population: int = 24, iterations: int = 40) -> BaselineResult:
    rng = np.random.default_rng(seed); t0 = perf_counter()
    pop = [repair_design(scenario.random_design(rng), scenario, rng, "deterministic")[0] for _ in range(population)]
    F = np.asarray([evaluator.evaluate_all(d)["bayes_d_error"] for d in pop])
    for _ in range(iterations):
        elite = np.argsort(F)[:max(2, population//4)]
        children: list[Array] = [pop[int(i)].copy() for i in elite]
        while len(children) < population:
            a,b = rng.choice(elite, size=2, replace=True)
            mask = rng.random(scenario.shape) < 0.5
            c = np.where(mask, pop[int(a)], pop[int(b)]).astype(np.int16)
            # roughly one mutation per child
            s = int(rng.integers(scenario.n_sets)); j = int(rng.integers(scenario.n_modes)); k = int(rng.integers(scenario.n_attributes))
            c[s,j,k] = int(rng.choice(scenario.allowed_levels[j][k]))
            c = repair_design(c, scenario, rng, "deterministic")[0]
            children.append(c)
        pop = children[:population]
        F = np.asarray([evaluator.evaluate_all(d)["bayes_d_error"] for d in pop])
    i = int(np.argmin(F)); budget = population*(iterations+1)
    return BaselineResult("single_objective_ga", pop[i], evaluator.evaluate_all(pop[i]), perf_counter()-t0, budget)


def td_selected(scenario: Scenario, evaluator: DesignEvaluator, bounds: Bounds, seed: int,
                benchmark_d_error: float, config: AlgorithmConfig | None = None,
                efficiency_threshold: float = 0.95) -> BaselineResult:
    config = config or AlgorithmConfig()
    profile = ObjectiveProfile("B-PROB", ("bayes_d_error", "probability_imbalance"), "")
    t0 = perf_counter()
    result = run_td_mopso("td-d", scenario, evaluator, profile, bounds, config, seed)
    eligible: list[tuple[Array, dict[str,float]]] = []
    for d in result.archive_designs:
        m = evaluator.evaluate_all(d)
        efficiency = benchmark_d_error / m["bayes_d_error"]
        if efficiency >= efficiency_threshold:
            eligible.append((d,m))
    if not eligible:
        pairs = [(d,evaluator.evaluate_all(d)) for d in result.archive_designs]
        d,m = min(pairs, key=lambda z:z[1]["bayes_d_error"])
    else:
        d,m = min(eligible, key=lambda z:(z[1]["probability_imbalance"], z[1]["dominated_set_rate"], z[1]["realism_penalty"]))
    m = dict(m); m["benchmark_relative_efficiency"] = benchmark_d_error / m["bayes_d_error"]
    return BaselineResult("td_mopso_d", d, m, perf_counter()-t0, config.budget)


def generate_baseline_designs(scenario: Scenario, evaluator: DesignEvaluator, bounds: Bounds,
                              seed: int, budget: int = 984) -> list[BaselineResult]:
    results = [
        random_design(scenario, evaluator, seed),
        near_orthogonal(scenario, evaluator, seed+1000, budget),
        coordinate_exchange(scenario, evaluator, seed+2000, budget),
        simulated_annealing(scenario, evaluator, seed+3000, budget),
        single_objective_ga(scenario, evaluator, seed+4000, population=24, iterations=40),
    ]
    benchmark = min(r.metrics["bayes_d_error"] for r in results[2:])
    results.append(td_selected(scenario, evaluator, bounds, seed+5000, benchmark))
    return results
