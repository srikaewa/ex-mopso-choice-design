"""Tune every compared method on the same disjoint tuning seeds (EX-2, equal evaluations, search draws only).

Seeds 201-210 are disjoint from earlier pilot (1-5), confirmation (101-110), main (1-30) and the fresh test seeds
(1001-1030). Criterion: mean normalised hypervolume (reference 1.1) over the four scenarios and ten seeds;
SA is scored by mean best Bayesian D-error (lower better). Writes results/ex_tune/tuning_results.csv.
"""
from __future__ import annotations
import itertools, json, os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd

from td_mopso_revised.algorithms import AlgorithmConfig, run_multiobjective
from td_mopso_revised.core import get_scenarios
from td_mopso_revised.ex_baselines import simulated_annealing_ex
from td_mopso_revised.ex_experiments import _bounds, _setup
from td_mopso_revised.metrics import hypervolume_2d
from td_mopso_revised.objectives import PROFILES

BUDGET, SEEDS, OUT = 4824, range(201, 211), Path("results/ex_tune")
ITERS = {12: 401, 24: 200, 48: 99}


def grids():
    g = []
    for p, f, k in itertools.product((12, 24, 48), (0.9, 0.95), (1, 2)):
        g.append(("ex-mopso", dict(population=p, iterations=ITERS[p], follow_prob=f, n_candidates=k)))
    for alg in ("nsga2-ex", "moead-ex"):
        for p, ms in itertools.product((12, 24, 48), (1, 2, 3, 5)):
            g.append((alg, dict(population=p, iterations=ITERS[p], max_swaps=ms)))
    for p, mu, cp in itertools.product((12, 24, 48), (0.1, 0.5), (0.25, 0.5)):
        g.append(("nsga2x-ex", dict(population=p, iterations=ITERS[p], mut_prob=mu, col_prob=cp)))
    for q in (1, 2, 4, 8, 0):
        g.append(("vsrls-ex", dict(population=24, iterations=200, vs_qmax=q)))
    for t in (0.01, 0.05, 0.2):
        g.append(("sa-ex", dict(temp0=t)))
    return g


def task(a):
    alg, kw, sn, seed = a
    sc, ev, _ = _setup(sn); prof = PROFILES["EX-2"]
    if alg == "sa-ex":
        r = simulated_annealing_ex(sc, ev, seed, budget=BUDGET, temp0=kw["temp0"])
        return dict(alg=alg, cfg=json.dumps(kw, sort_keys=True), scenario=sn, seed=seed,
                    score=float(r.metrics["bayes_d_error"]), evals=r.evaluations)
    r = run_multiobjective(alg, sc, ev, prof, _bounds(sn, "EX-2"), AlgorithmConfig(**kw), seed)
    hv = hypervolume_2d(_bounds(sn, "EX-2").normalize(np.asarray(r.archive_raw)), np.full(2, 1.1))
    return dict(alg=alg, cfg=json.dumps(kw, sort_keys=True), scenario=sn, seed=seed, score=float(hv), evals=r.evaluations)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [(a, kw, sn, s) for a, kw in grids() for sn in get_scenarios() for s in SEEDS]
    with ProcessPoolExecutor(22) as pool:
        rows = list(pool.map(task, jobs, chunksize=4))
    df = pd.DataFrame(rows); df.to_csv(OUT / "tuning_runs.csv", index=False)
    s = df.groupby(["alg", "cfg"]).agg(score=("score", "mean"), evals=("evals", "mean")).reset_index()
    s.to_csv(OUT / "tuning_results.csv", index=False)
    for alg, g in s.groupby("alg"):
        asc = alg == "sa-ex"
        print(alg); print(g.sort_values("score", ascending=asc).head(5).to_string(index=False))
