"""Designs and simulated MNL fits for the fresh-seed benchmark (EX-2, equal evaluations).

Selected designs use ONE common D-error reference per scenario and seed: the best search-draw Bayesian D-error
over all structure-preserving methods' archives and designs (threshold 0.95; 0.90 and 0.99 kept for sensitivity,
design-level only). Fit noise uses common random numbers across methods (stream depends on scenario, seed, truth, n, rep).
"""
from __future__ import annotations
import json, zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd

from td_mopso_revised.baselines import coordinate_exchange, near_orthogonal, random_design
from td_mopso_revised.core import ModelSpec, get_scenarios, make_synthetic_prior
from td_mopso_revised.ex_experiments import _setup, JobSpec
from td_mopso_revised.selection import select_probability_balanced_member
from td_mopso_revised.simulation import make_validation_matrix, simulate_fit

D = Path("results/ex_fresh"); SEEDS = range(1001, 1031); BUDGET = 4824; REPS = 10
NS = (100, 300, 500); CONDS = ("matched", "shifted", "heterogeneous"); THRESH = (0.90, 0.95, 0.99)
MO = {"ex_mopso": ("ex-mopso", 24, 200), "ex_mopso_t": ("ex-mopso|tuned", 12, 401), "nsga2": ("nsga2-ex|tuned", 12, 401),
      "moead": ("moead-ex|tuned", 48, 99), "nsga2x": ("nsga2x-ex|tuned", 12, 401), "vsrls": ("vsrls-ex|tuned", 24, 200)}
SINGLE = {"cx_ex": ("cx-ex|tuned", 24, 200), "sa_ex": ("sa-ex|tuned", 24, 200)}


def _job(sn, alg, p, i, s):
    return json.loads((D / "jobs" / f"{JobSpec(sn, 'EX-2', alg, s, p, i, 'evaluations').job_id}.json").read_text())


def task(args):
    sn, s = args
    sc, ev, hold = _setup(sn)
    gm = ModelSpec(); gp = make_synthetic_prior(sc, gm); vx = make_validation_matrix(sc, gm, 991)
    arch = {}
    for k, (a, p, i) in {**MO, **SINGLE}.items():
        ds = [np.asarray(d, dtype=np.int16) for d in _job(sn, a, p, i, s)["designs"]]
        arch[k] = (ds, [ev.evaluate_all(d) for d in ds], _job(sn, a, p, i, s)["runtime"])
    ref = min(m["bayes_d_error"] for ds, ms, _ in arch.values() for m in ms)
    designs, sel_rows = {}, []
    for k in MO:
        ds, ms, rt = arch[k]
        for t in THRESH:
            sel = select_probability_balanced_member(ds, ms, sc, ref, t)
            h = hold.evaluate_all(ds[sel.index])
            sel_rows.append(dict(scenario=sn, seed=s, method=k, threshold=t, feasible=sel.feasible,
                                 efficiency=sel.efficiency, **{f"hold_{c}": float(v) for c, v in h.items()}))
            if t == 0.95:
                designs[k + "_sel"] = ds[sel.index]
        sel = select_probability_balanced_member(ds, ms, sc, min(m["bayes_d_error"] for m in ms), 0.95)  # archive-relative
        designs[k + "_selrel"] = ds[sel.index]
        if k == "ex_mopso":
            designs["ex_mopso_bestD"] = ds[int(np.argmin([m["bayes_d_error"] for m in ms]))]
    for k in SINGLE:
        designs[k] = arch[k][0][0]
    designs["random"] = random_design(sc, ev, s).design
    designs["near_orthogonal"] = near_orthogonal(sc, ev, s + 1000, BUDGET).design
    designs["cx_unstructured"] = coordinate_exchange(sc, ev, s + 2000, BUDGET).design
    drows, frows = [], []
    for m, d in designs.items():
        drows.append(dict(scenario=sn, seed=s, method=m, **{c: float(v) for c, v in hold.evaluate_all(d).items()}))
        for cond in CONDS:
            for n in NS:
                for rep in range(REPS):
                    rs = zlib.crc32(f"{sn}|{s}|{cond}|{n}|{rep}".encode()) % (2**31)
                    r = simulate_fit(d, sc, gm, gp, n, cond, rs, vx)
                    frows.append(dict(scenario=sn, seed=s, method=m, condition=cond, n=n, rep=rep, **r))
    return sel_rows, drows, frows


if __name__ == "__main__":
    out = D / "downstream"; out.mkdir(exist_ok=True)
    with ProcessPoolExecutor(22) as pool:
        res = list(pool.map(task, [(sn, s) for sn in get_scenarios() for s in SEEDS], chunksize=1))
    for i, name in enumerate(("selection", "design_metrics", "fits")):
        pd.DataFrame([r for x in res for r in x[i]]).to_csv(out / f"fresh_{name}.csv", index=False)
