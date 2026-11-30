"""Exploratory paired pilot; never overwrites the original benchmark."""
from pathlib import Path
import numpy as np
import pandas as pd
from td_mopso_revised.core import get_scenarios
from td_mopso_revised.ex_experiments import JobSpec, _run_all
from td_mopso_revised.metrics import common_bounds, nondominated_indices, hypervolume_2d, igd_plus

OUT = Path("results/ex_memory_pilot")
ALGS = ("ex-mopso", "ex-mopso|memory-both", "ex-mopso|memory-cognitive",
        "ex-mopso|memory-social", "ex-mopso|memory-random", "nsga2-ex|tuned",
        "ex-mopso|memory-both-restart", "ex-mopso|memory-social-restart")

if __name__ == "__main__":
    specs = [JobSpec(sn, pf, a, s, 12, 39, "evaluations")
             for sn in get_scenarios() for pf in ("EX-2", "EX-4")
             for a in ALGS for s in range(2001, 2004)]
    records = [r for r, _ in _run_all(specs, OUT, 8)]
    rows = []
    for sn in get_scenarios():
        for pf in ("EX-2", "EX-4"):
            group = [r for r in records if r["scenario"] == sn and r["profile"] == pf]
            fronts = [np.asarray(r["front_holdout"]) for r in group]
            b = common_bounds(fronts)
            fs = [b.normalize(f) for f in fronts]
            pool = np.vstack(fs)
            ref = pool[nondominated_indices(pool)]
            for r, f in zip(group, fs):
                assert r["evaluations"] == 480, r["job_id"]
                rows.append(dict(scenario=sn, profile=pf, algorithm=r["algorithm"], seed=r["seed"],
                                 hv=hypervolume_2d(f, np.full(2, 1.1)) if pf == "EX-2" else np.nan,
                                 igd=igd_plus(f, ref), runtime=r["runtime"],
                                 **(r.get("guidance_counts") or {})))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "metrics.csv", index=False)
    summary = df.groupby(["scenario", "profile", "algorithm"])[["hv", "igd", "runtime"]].median()
    summary.to_csv(OUT / "summary.csv")
    print(summary.to_string())
