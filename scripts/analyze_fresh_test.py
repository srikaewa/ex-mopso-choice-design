"""Pareto indicators and paired tests for the fresh-seed benchmark (results/ex_fresh)."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import wilcoxon

from td_mopso_revised.metrics import additive_epsilon, common_bounds, hypervolume_2d, igd_plus
from td_mopso_revised.metrics import nondominated_indices

D = Path("results/ex_fresh"); REF = "ex-mopso|tuned"


def load() -> pd.DataFrame:
    return pd.DataFrame([{k: v for k, v in json.loads(p.read_text()).items() if k not in ("designs",)}
                         for p in (D / "jobs").glob("*.json")])


def main() -> None:
    df = load(); rows = []
    for (sn, pf), g in df.groupby(["scenario", "profile"]):
        fr = {r.job_id: np.asarray(r.front_holdout) for r in g.itertuples()}
        b = common_bounds(list(fr.values())); nm = {k: b.normalize(v) for k, v in fr.items()}
        pool = np.vstack(list(nm.values())); ref = pool[nondominated_indices(pool)]
        for r in g.itertuples():
            f = nm[r.job_id]
            rows.append(dict(job_id=r.job_id, hv=hypervolume_2d(f, np.full(2, 1.1)) if pool.shape[1] == 2 else np.nan,
                             igd=igd_plus(f, ref), eps=additive_epsilon(f, ref)))
    df = df.merge(pd.DataFrame(rows), on="job_id")
    df.drop(columns=["front_search", "front_holdout"]).to_csv(D / "fresh_metrics.csv", index=False)
    out = []
    for (sn, pf), g in df.groupby(["scenario", "profile"]):
        key = "hv" if pf == "EX-2" else "igd"
        piv = g.pivot_table(index="seed", columns="algorithm", values=key)
        ref = piv[REF]
        for a in piv.columns:
            d = piv[a] - ref
            try: p = float(wilcoxon(piv[a], ref).pvalue) if a != REF else np.nan
            except ValueError: p = np.nan
            out.append(dict(scenario=sn, profile=pf, algorithm=a, metric=key, median=piv[a].median(),
                            mean_diff_vs_ref=d.mean(), p_wilcoxon=p, wins_vs_ref=int((d > 0).sum() if key == "hv" else (d < 0).sum()),
                            best_d_median=g[g.algorithm == a].holdout_best_d.median(),
                            evals=g[g.algorithm == a].evaluations.median(), runtime=g[g.algorithm == a].runtime.median()))
    t = pd.DataFrame(out); t.to_csv(D / "fresh_summary.csv", index=False)
    pd.set_option("display.width", 220)
    for (pf), g in t.groupby("profile"):
        print(pf); print(g.pivot_table(index="algorithm", columns="scenario", values="median").round(3).to_string())
        print("best D median"); print(g.pivot_table(index="algorithm", columns="scenario", values="best_d_median").round(3).to_string())
        print("p vs", REF); print(g.pivot_table(index="algorithm", columns="scenario", values="p_wilcoxon").round(4).to_string())
        print("seeds where algorithm beats ref (of 30)"); print(g.pivot_table(index="algorithm", columns="scenario", values="wins_vs_ref").to_string())


if __name__ == "__main__":
    main()
