"""Downstream MNL-fit study for designs selected with the common (per-seed) D-error reference, 95% threshold.

Fit noise streams reuse the original method labels (e.g. 'ex_mopso_sel') so results pair with ex_downstream_fits.csv.
"""
from __future__ import annotations
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd

from td_mopso_revised.ex_experiments import _setup, _load_ex, _ALG_OF
from td_mopso_revised.core import ModelSpec, get_scenarios, make_synthetic_prior
from td_mopso_revised.selection import select_probability_balanced_member
from td_mopso_revised.simulation import make_validation_matrix, simulate_fit

EX_DIR = Path("results/ex_final"); OUT = EX_DIR / "common_reference"
POP, ITERS, REPS, NS, CONDS = 24, 200, 10, (100, 300, 500), ("matched", "shifted", "heterogeneous")
MO = ("ex_mopso", "nsga2_ex", "moead_ex")


def task(args):
    sn, s = args
    sc, ev, hold = _setup(sn)
    gm = ModelSpec(); gp = make_synthetic_prior(sc, gm); vx = make_validation_matrix(sc, gm, 991)
    arch = {}
    for k in MO + ("cx_ex", "sa_ex"):
        ds = [np.asarray(d, dtype=np.int16) for d in _load_ex(EX_DIR, sn, _ALG_OF[k], s, POP, ITERS)["designs"]]
        arch[k] = (ds, [ev.evaluate_all(d) for d in ds])
    ref = min(m["bayes_d_error"] for _, ms in arch.values() for m in ms)
    drows, frows = [], []
    for k in MO:
        ds, ms = arch[k]
        sel = select_probability_balanced_member(ds, ms, sc, ref, 0.95)
        d = ds[sel.index]
        drows.append(dict(scenario=sn, method=k + "_cref", design_seed=s, feasible=sel.feasible,
                          **{c: float(v) for c, v in hold.evaluate_all(d).items()}))
        for cond in CONDS:
            for n in NS:
                for rep in range(REPS):
                    rs = zlib.crc32(f"{sn}|{k}_sel|{s}|generic|{cond}|{n}|{rep}".encode()) % (2**31)
                    r = simulate_fit(d, sc, gm, gp, n, cond, rs, vx)
                    frows.append(dict(scenario=sn, method=k + "_cref", design_seed=s, robustness="generic",
                                      condition=cond, n=n, rep=rep, **r))
    return drows, frows


if __name__ == "__main__":
    args = [(sn, s) for sn in get_scenarios() for s in range(1, 31)]
    with ProcessPoolExecutor(22) as pool:
        res = list(pool.map(task, args, chunksize=1))
    pd.DataFrame([r for d, _ in res for r in d]).to_csv(OUT / "cref_design_metrics.csv", index=False)
    pd.DataFrame([r for _, f in res for r in f]).to_csv(OUT / "cref_fits.csv", index=False)
