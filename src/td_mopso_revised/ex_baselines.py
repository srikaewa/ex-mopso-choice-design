"""Baselines on the shared balanced initializer, swap operator and incremental evaluator.

NSGA-II and MOEA/D keep their selection mechanisms; crossover is replaced by 1-3 within-column
swaps applied to one parent so level balance is preserved. Every evaluated design is offered to
the archive, as in EX-MOPSO. Each child (however many swaps built it) counts as one evaluation.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from time import perf_counter

import numpy as np

from .algorithms import (AlgorithmConfig, RunResult, _archive_update, _tchebycheff, _weights)
from .baselines import BaselineResult
from .core import Array, Scenario
from .incremental import EvalState, IncrementalEvaluator
from .metrics import Bounds, crowding_distance, fast_nondominated_sort, hypervolume_2d
from .objectives import DesignEvaluator, ObjectiveProfile
from .repair import RepairStats
from .structured import balanced_design, column_match_crossover, propose_swap, swap_is_valid


@dataclass
class ExBaselineResult(BaselineResult):
    init_hash: str = ""


def _init_states(scenario: Scenario, inc: IncrementalEvaluator, rng: np.random.Generator, n: int) -> list[EvalState]:
    return [inc.state(balanced_design(scenario, rng)) for _ in range(n)]


def _vary(state: EvalState, scenario: Scenario, inc: IncrementalEvaluator, rng: np.random.Generator,
          max_swaps: int = 3, fixed: int = 0) -> EvalState | None:
    cur = state
    for _ in range(fixed or int(rng.integers(1, max_swaps + 1))):
        move = propose_swap(cur.design, scenario, rng)
        if move is None:
            break
        cur = inc.swap_state(cur, *move)
    return None if cur is state else cur


def _convergence(it: int, evals: int, archive_f: Array, bounds: Bounds, m: int) -> dict[str, float]:
    return {"iteration": float(it), "evaluations": float(evals), "archive_size": float(len(archive_f)),
            "hypervolume": hypervolume_2d(bounds.normalize(archive_f), np.full(m, 1.1)) if m == 2 else float("nan"),
            "best_primary": float(np.min(archive_f[:, 0]))}


def _finish(name: str, seed: int, profile: ObjectiveProfile, t0: float, evals: int, archive_d, archive_f,
            conv, config: AlgorithmConfig, init_hash: str) -> RunResult:
    cfg = asdict(config); cfg["init_hash"] = init_hash
    return RunResult(name, seed, profile.name, perf_counter() - t0, evals, archive_d, archive_f, conv,
                     asdict(RepairStats()), cfg)


def run_nsga2_ex(scenario: Scenario, evaluator: DesignEvaluator, profile: ObjectiveProfile,
                 bounds: Bounds, config: AlgorithmConfig, seed: int) -> RunResult:
    rng = np.random.default_rng(seed); t0 = perf_counter()
    names = profile.objectives; m = len(names); N = config.population
    inc = IncrementalEvaluator(evaluator)
    pop = _init_states(scenario, inc, rng, N)
    init_hash = scenario.design_hash(pop[0].design)
    F = np.asarray([s.metrics(names) for s in pop]); evals = N
    archive_d, archive_f = _archive_update([], np.empty((0, m)), [s.design for s in pop], F, scenario,
                                           bounds, config, "nsga2", None)
    conv = [_convergence(0, evals, archive_f, bounds, m)]
    while evals + N <= config.budget:
        Fn = bounds.normalize(F)
        rank = np.full(N, 999); crowd = np.zeros(N)
        for r, front in enumerate(fast_nondominated_sort(Fn)):
            rank[front] = r; crowd[front] = crowding_distance(Fn[front])

        def tournament() -> int:
            a, b = rng.choice(N, size=2, replace=False)
            return int(a if (rank[a], -crowd[a]) < (rank[b], -crowd[b]) else b)
        kids: list[EvalState] = []; kf: list[Array] = []
        while len(kids) < N:
            parent = pop[tournament()]
            child = _vary(parent, scenario, inc, rng, config.max_swaps)
            if child is None:
                child = parent
            evals += 1; kids.append(child); kf.append(child.metrics(names))
        comb = pop + kids; FC = np.vstack([F, np.asarray(kf)]); FCn = bounds.normalize(FC)
        nxt: list[int] = []
        for front in fast_nondominated_sort(FCn):
            if len(nxt) + len(front) <= N:
                nxt.extend(front)
            else:
                cd = crowding_distance(FCn[front])
                nxt.extend([front[i] for i in np.argsort(-cd)[:N - len(nxt)]]); break
        pop = [comb[i] for i in nxt]; F = FC[nxt]
        archive_d, archive_f = _archive_update(archive_d, archive_f, [s.design for s in kids], np.asarray(kf),
                                               scenario, bounds, config, "nsga2", None)
        conv.append(_convergence(len(conv), evals, archive_f, bounds, m))
    return _finish("nsga2-ex", seed, profile, t0, evals, archive_d, archive_f, conv, config, init_hash)



def run_moead_ex(scenario: Scenario, evaluator: DesignEvaluator, profile: ObjectiveProfile,
                 bounds: Bounds, config: AlgorithmConfig, seed: int) -> RunResult:
    rng = np.random.default_rng(seed); t0 = perf_counter()
    names = profile.objectives; m = len(names); N = config.population
    inc = IncrementalEvaluator(evaluator)
    pop = _init_states(scenario, inc, rng, N)
    init_hash = scenario.design_hash(pop[0].design)
    F = np.asarray([s.metrics(names) for s in pop]); evals = N
    W = _weights(N, m, rng)
    neigh = np.argsort(np.linalg.norm(W[:, None, :] - W[None, :, :], axis=2), axis=1)[:, :min(8, N)]
    archive_d, archive_f = _archive_update([], np.empty((0, m)), [s.design for s in pop], F, scenario,
                                           bounds, config, "td-d", W)
    conv = [_convergence(0, evals, archive_f, bounds, m)]
    while evals + N <= config.budget:
        ideal = np.min(bounds.normalize(F), axis=0)
        kids: list[EvalState] = []; kf: list[Array] = []
        for i in rng.permutation(N):
            parent = pop[int(rng.choice(neigh[i]))]
            child = _vary(parent, scenario, inc, rng, config.max_swaps)
            if child is None:
                child = parent
            fc = child.metrics(names); evals += 1; kids.append(child); kf.append(fc)
            fcn = bounds.normalize(fc[None])[0]
            for q in neigh[i]:
                if _tchebycheff(fcn, ideal, W[q]) <= _tchebycheff(bounds.normalize(F[q][None])[0], ideal, W[q]):
                    pop[q] = child; F[q] = fc
        archive_d, archive_f = _archive_update(archive_d, archive_f, [s.design for s in kids], np.asarray(kf),
                                               scenario, bounds, config, "td-d", W)
        conv.append(_convergence(len(conv), evals, archive_f, bounds, m))
    return _finish("moead-ex", seed, profile, t0, evals, archive_d, archive_f, conv, config, init_hash)


def run_nsga2x_ex(scenario: Scenario, evaluator: DesignEvaluator, profile: ObjectiveProfile,
                  bounds: Bounds, config: AlgorithmConfig, seed: int) -> RunResult:
    """NSGA-II with a swap-aware column-matching crossover plus swap mutation.

    A child comes from crossover with probability ``cross_prob`` (full evaluation, since two parents are
    mixed) and then receives one within-column swap with probability ``mut_prob``; otherwise it is a
    1..max_swaps swap variant of one parent. Every child counts as one evaluation.
    """
    rng = np.random.default_rng(seed); t0 = perf_counter()
    names = profile.objectives; m = len(names); N = config.population
    inc = IncrementalEvaluator(evaluator)
    pop = _init_states(scenario, inc, rng, N)
    init_hash = scenario.design_hash(pop[0].design)
    F = np.asarray([s.metrics(names) for s in pop]); evals = N
    archive_d, archive_f = _archive_update([], np.empty((0, m)), [s.design for s in pop], F, scenario,
                                           bounds, config, "nsga2", None)
    conv = [_convergence(0, evals, archive_f, bounds, m)]
    while evals + N <= config.budget:
        Fn = bounds.normalize(F)
        rank = np.full(N, 999); crowd = np.zeros(N)
        for r, front in enumerate(fast_nondominated_sort(Fn)):
            rank[front] = r; crowd[front] = crowding_distance(Fn[front])

        def tournament() -> int:
            a, b = rng.choice(N, size=2, replace=False)
            return int(a if (rank[a], -crowd[a]) < (rank[b], -crowd[b]) else b)
        kids: list[EvalState] = []; kf: list[Array] = []
        while len(kids) < N:
            pa, pb = pop[tournament()], pop[tournament()]
            child = None
            if rng.random() < config.cross_prob:
                d = column_match_crossover(pa.design, pb.design, scenario, rng, config.col_prob)
                if d is not None:
                    child = inc.state(d)
                    if rng.random() < config.mut_prob:
                        move = propose_swap(child.design, scenario, rng)
                        if move is not None:
                            child = inc.swap_state(child, *move)
            if child is None:
                child = _vary(pa, scenario, inc, rng, config.max_swaps) or pa
            evals += 1; kids.append(child); kf.append(child.metrics(names))
        comb = pop + kids; FC = np.vstack([F, np.asarray(kf)]); FCn = bounds.normalize(FC)
        nxt: list[int] = []
        for front in fast_nondominated_sort(FCn):
            if len(nxt) + len(front) <= N:
                nxt.extend(front)
            else:
                cd = crowding_distance(FCn[front])
                nxt.extend([front[i] for i in np.argsort(-cd)[:N - len(nxt)]]); break
        pop = [comb[i] for i in nxt]; F = FC[nxt]
        archive_d, archive_f = _archive_update(archive_d, archive_f, [s.design for s in kids], np.asarray(kf),
                                               scenario, bounds, config, "nsga2", None)
        conv.append(_convergence(len(conv), evals, archive_f, bounds, m))
    return _finish("nsga2x-ex", seed, profile, t0, evals, archive_d, archive_f, conv, config, init_hash)


def run_vsrls_ex(scenario: Scenario, evaluator: DesignEvaluator, profile: ObjectiveProfile,
                 bounds: Bounds, config: AlgorithmConfig, seed: int) -> RunResult:
    """Variable-step randomized local search on the balanced swap space, guided by a non-dominated archive.

    Each evaluation picks a random archive member and applies q within-column swaps, where q decays
    linearly from ``qmax`` to one over the evaluation budget (the broad-to-local schedule of VS-RLS).
    There is no population, decomposition or personal memory: this isolates archive guidance plus swaps.
    """
    rng = np.random.default_rng(seed); t0 = perf_counter()
    names = profile.objectives; m = len(names); budget = config.budget
    inc = IncrementalEvaluator(evaluator)
    cur = inc.state(balanced_design(scenario, rng))
    init_hash = scenario.design_hash(cur.design)
    qmax = config.vs_qmax or max(2, int(np.ceil(np.sqrt(scenario.n_coordinates))))
    f0 = cur.metrics(names)
    archive_d, archive_f = _archive_update([], np.empty((0, m)), [cur.design], f0[None], scenario, bounds,
                                           config, "nsga2", None)
    states = {scenario.design_hash(cur.design): cur}
    conv = [_convergence(0, 1, archive_f, bounds, m)]; log_every = max(1, config.population)
    for ev in range(2, budget + 1):
        parent = states[scenario.design_hash(archive_d[int(rng.integers(len(archive_d)))])]
        q = max(1, int(np.ceil(qmax * (1 - (ev - 1) / max(1, budget - 1)))))
        child = _vary(parent, scenario, inc, rng, q, fixed=q) or parent
        fc = child.metrics(names)
        archive_d, archive_f = _archive_update(archive_d, archive_f, [child.design], fc[None], scenario,
                                               bounds, config, "nsga2", None)
        states[scenario.design_hash(child.design)] = child
        if len(states) > 4 * config.archive_size:
            keep = {scenario.design_hash(d) for d in archive_d}
            states = {h: s for h, s in states.items() if h in keep}
        if ev % log_every == 0 or ev == budget:
            conv.append(_convergence(len(conv), ev, archive_f, bounds, m))
    return _finish("vsrls-ex", seed, profile, t0, budget, archive_d, archive_f, conv, config, init_hash)


def simulated_annealing_ex(scenario: Scenario, evaluator: DesignEvaluator, seed: int,
                           budget: int = 984, temp0: float = 0.05) -> ExBaselineResult:
    rng = np.random.default_rng(seed); t0 = perf_counter()
    inc = IncrementalEvaluator(evaluator)
    cur = inc.state(balanced_design(scenario, rng))
    init_hash = scenario.design_hash(cur.design)
    f = float(cur.metrics(["bayes_d_error"])[0]); best, bestf = cur, f; evals = 1
    for t in range(1, budget):
        move = propose_swap(cur.design, scenario, rng)
        if move is None:
            break
        cand = inc.swap_state(cur, *move); evals += 1
        fc = float(cand.metrics(["bayes_d_error"])[0])
        T = temp0 * (1 - t / budget) + 1e-5
        if fc < f or rng.random() < np.exp(-(fc - f) / T):
            cur, f = cand, fc
        if f < bestf:
            best, bestf = cur, f
    return ExBaselineResult("simulated_annealing_ex", best.design, evaluator.evaluate_all(best.design),
                            perf_counter() - t0, evals, init_hash)


def coordinate_exchange_ex(scenario: Scenario, evaluator: DesignEvaluator, seed: int,
                           budget: int = 984) -> ExBaselineResult:
    """Best-improvement exchange: for one column at a time, try every valid swap, apply the best."""
    rng = np.random.default_rng(seed); t0 = perf_counter()
    inc = IncrementalEvaluator(evaluator)
    cur = inc.state(balanced_design(scenario, rng))
    init_hash = scenario.design_hash(cur.design)
    f = float(cur.metrics(["bayes_d_error"])[0]); evals = 1
    columns = [(j, k) for j in range(scenario.n_modes) for k in range(scenario.n_attributes)]
    improved = True
    while improved and evals < budget:
        improved = False
        for ci in rng.permutation(len(columns)):
            j, k = columns[int(ci)]
            S = scenario.n_sets
            best_state, best_f = None, f
            pairs = [(a, b) for a in range(S) for b in range(a + 1, S)]
            for pi in rng.permutation(len(pairs)):
                a, b = pairs[int(pi)]
                if evals >= budget:
                    break
                move = (j, k, a, b)
                if not swap_is_valid(cur.design, move):
                    continue
                cand = inc.swap_state(cur, *move); evals += 1
                fc = float(cand.metrics(["bayes_d_error"])[0])
                if fc < best_f:
                    best_state, best_f = cand, fc
            if best_state is not None:
                cur, f = best_state, best_f; improved = True
            if evals >= budget:
                break
    return ExBaselineResult("coordinate_exchange_ex", cur.design, evaluator.evaluate_all(cur.design),
                            perf_counter() - t0, evals, init_hash)
