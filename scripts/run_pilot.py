"""Pilot for the day-3 gate: EX-2 profile, equal evaluations, all four scenarios."""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np

from td_mopso_revised.algorithms import AlgorithmConfig, run_multiobjective
from td_mopso_revised.core import ModelSpec, get_scenarios, make_synthetic_prior
from td_mopso_revised.ex_baselines import coordinate_exchange_ex
from td_mopso_revised.gate import evaluate_gate
from td_mopso_revised.metrics import common_bounds, hypervolume_2d
from td_mopso_revised.objectives import PROFILES, DesignEvaluator
from td_mopso_revised.structured import balanced_design

ALGS = ("ex-mopso", "nsga2-ex", "moead-ex")
SEARCH_DRAWS, HOLDOUT_DRAWS, SEARCH_SEED, HOLDOUT_SEED = 16, 256, 20260715, 777001


def _evaluators(name: str):
    sc = get_scenarios()[name]; model = ModelSpec(); prior = make_synthetic_prior(sc, model)
    return (sc, DesignEvaluator(sc, model, prior, bayes_draws=SEARCH_DRAWS, draw_seed=SEARCH_SEED),
            DesignEvaluator(sc, model, prior, bayes_draws=HOLDOUT_DRAWS, draw_seed=HOLDOUT_SEED))


def _job(args):
    name, alg, seed, population, iterations, policy, cands, asize, follow = args
    sc, ev, hold = _evaluators(name)
    prof = PROFILES["EX-2"]
    rng = np.random.default_rng(12345)
    F = np.array([ev.vector(balanced_design(sc, rng), prof) for _ in range(500)])
    bounds = common_bounds([F])
    cfg = AlgorithmConfig(population=population, iterations=iterations, archive_policy=policy,
                          n_candidates=cands, archive_size=asize, follow_prob=follow)
    if alg == "cx":
        res = coordinate_exchange_ex(sc, ev, seed, budget=cfg.budget)
        return dict(scenario=name, alg=alg, seed=seed, runtime=res.runtime, evaluations=res.evaluations,
                    holdout_bayes_d=hold.evaluate_all(res.design)["bayes_d_error"], front=None)
    r = run_multiobjective(alg, sc, ev, prof, bounds, cfg, seed)
    best = int(np.argmin(r.archive_raw[:, 0]))
    return dict(scenario=name, alg=alg, seed=seed, runtime=r.runtime, evaluations=r.evaluations,
                holdout_bayes_d=hold.evaluate_all(r.archive_designs[best])["bayes_d_error"],
                front=r.archive_raw.tolist(), archive_size=len(r.archive_designs))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--population", type=int, default=24)
    ap.add_argument("--iterations", type=int, default=200)
    ap.add_argument("--policy", default="td-d")
    ap.add_argument("--candidates", type=int, default=1)
    ap.add_argument("--archive-size", type=int, default=60)
    ap.add_argument("--follow-prob", type=float, default=0.95)
    ap.add_argument("--seed-start", type=int, default=1)
    ap.add_argument("--out", type=Path, default=Path("results/pilot"))
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    jobs = [(n, alg, s, a.population, a.iterations, a.policy, a.candidates, a.archive_size, a.follow_prob) for n in get_scenarios() for alg in (*ALGS, "cx")
            for s in range(a.seed_start, a.seed_start + a.seeds)]
    t0 = perf_counter()
    with ProcessPoolExecutor(a.workers) as pool:
        rows = list(pool.map(_job, jobs))
    wall = perf_counter() - t0
    per_scenario, table = {}, {}
    for n in get_scenarios():
        R = [r for r in rows if r["scenario"] == n]
        fronts = [np.asarray(r["front"]) for r in R if r["front"] is not None]
        b = common_bounds(fronts)
        hv = {alg: float(np.median([hypervolume_2d(b.normalize(np.asarray(r["front"])), np.full(2, 1.1))
                                    for r in R if r["alg"] == alg])) for alg in ALGS}
        med = lambda alg, key: float(np.median([r[key] for r in R if r["alg"] == alg]))
        per_scenario[n] = dict(ex_bayes_d=med("ex-mopso", "holdout_bayes_d"), cx_bayes_d=med("cx", "holdout_bayes_d"),
                               ex_hv=hv["ex-mopso"], nsga2_hv=hv["nsga2-ex"], moead_hv=hv["moead-ex"])
        table[n] = dict(**per_scenario[n], runtime={alg: med(alg, "runtime") for alg in (*ALGS, "cx")},
                        archive_size={alg: med(alg, "archive_size") for alg in ALGS})
    gate = evaluate_gate(per_scenario)
    summary = dict(config=vars(a) | {"out": str(a.out)}, wall_seconds=wall, per_scenario=table,
                   gate=dict(passed=gate.passed, scenarios_passed=gate.scenarios_passed, detail=gate.detail))
    (a.out / "pilot_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
