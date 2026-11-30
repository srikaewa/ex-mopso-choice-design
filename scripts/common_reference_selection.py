"""Re-select balanced designs from each method's archive against a COMMON D-error reference.

The paper's rule uses each archive's own best D-error as reference (archive-relative).  Here the
reference is the best search-draw Bayesian D-error seen for the same scenario and design seed across
all five EX-suite methods (EX-MOPSO, NSGA-II, MOEA/D archives plus SA and CX designs), so every front
faces the same absolute D-error limit.  Selection uses search draws; reporting uses holdout draws.
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd

from td_mopso_revised.ex_experiments import _setup, _load_ex, _ALG_OF
from td_mopso_revised.core import get_scenarios
from td_mopso_revised.selection import select_probability_balanced_member

EX_DIR = Path("results/ex_final")
OUT = Path("results/ex_final/common_reference")
POP, ITERS, SEEDS, THRESH = 24, 200, range(1, 31), (0.90, 0.95, 0.99)
MO = ("ex_mopso", "nsga2_ex", "moead_ex")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for sn in get_scenarios():
        sc, ev, hold = _setup(sn)
        per_seed = {}
        for s in SEEDS:
            arch = {}
            for k in MO + ("cx_ex", "sa_ex"):
                rec = _load_ex(EX_DIR, sn, _ALG_OF[k], s, POP, ITERS)
                ds = [np.asarray(d, dtype=np.int16) for d in rec["designs"]]
                arch[k] = (ds, [ev.evaluate_all(d) for d in ds])
            per_seed[s] = arch
        # scenario-wide best observed (strictest reference) as a sensitivity
        scen_best = min(m["bayes_d_error"] for a in per_seed.values() for _, ms in a.values() for m in ms)
        for s, arch in per_seed.items():
            seed_best = min(m["bayes_d_error"] for _, ms in arch.values() for m in ms)
            for k in MO:
                ds, ms = arch[k]
                own = min(m["bayes_d_error"] for m in ms)
                for ref_name, ref in (("own", own), ("seed_common", seed_best), ("scenario_common", scen_best)):
                    for t in THRESH:
                        sel = select_probability_balanced_member(ds, ms, sc, ref, t)
                        h = hold.evaluate_all(ds[sel.index])
                        rows.append(dict(scenario=sn, seed=s, method=k, reference=ref_name, threshold=t,
                                         feasible=sel.feasible, efficiency=sel.efficiency, index=sel.index,
                                         design_hash=sel.design_hash, ref_d=ref, own_best_d=own,
                                         hold_bayes_d=h["bayes_d_error"], hold_prob_imb=h["probability_imbalance"],
                                         hold_dom_set=h["dominated_set_rate"], hold_realism=h["realism_penalty"]))
        print(sn, "done", file=sys.stderr)
    pd.DataFrame(rows).to_csv(OUT / "common_reference_selection.csv", index=False)


if __name__ == "__main__":
    main()
