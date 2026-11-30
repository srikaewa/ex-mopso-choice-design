"""Full-budget, disjoint tuning and confirmation; resumable job checkpoints."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from statsmodels.stats.multitest import multipletests
from td_mopso_revised.core import get_scenarios
from td_mopso_revised.ex_experiments import JobSpec, _run_all
from td_mopso_revised.metrics import common_bounds, nondominated_indices, hypervolume_2d, igd_plus

MODES = ("both", "cognitive", "social", "random")
MEM = [f"ex-mopso|memory-{m}-r{r}" for m in MODES for r in (0, 50, 95)]
BASE = ["ex-mopso", "ex-mopso|tuned"]
BASE += [f"{a}|baseline-swaps-{k}" for a in ("nsga2-ex", "moead-ex") for k in (1,2,3)]
BASE += [f"vsrls-ex|baseline-q-{k}" for k in (1,2,4)]
PROFILES = ("EX-2", "EX-4")
BUDGET = 4824

def specs(configs, seeds):
    return [JobSpec(sn, pf, a, s, p, BUDGET//p-1, "evaluations")
            for pf in PROFILES for a,p in configs[pf] for sn in get_scenarios() for s in seeds]

def measure(records, key):
    rows = []
    for pf in PROFILES:
        for sn in get_scenarios():
            group = [r for r in records if r["profile"] == pf and r["scenario"] == sn]
            fronts = [np.asarray(r[key]) for r in group]
            b = common_bounds(fronts)
            fs = [b.normalize(f) for f in fronts]
            pool = np.vstack(fs)
            ref = pool[nondominated_indices(pool)]
            for r,f in zip(group,fs):
                allocated = r["population"] * (r["iterations"] + 1)
                assert 0 < r["evaluations"] <= allocated <= BUDGET, r["job_id"]
                if not r["algorithm"].startswith("vsrls"):
                    assert r["evaluations"] == allocated, r["job_id"]
                hv = hypervolume_2d(f, np.full(2,1.1)) if pf == "EX-2" else np.nan
                igd = igd_plus(f,ref)
                rows.append({**{k:r[k] for k in ("scenario","profile","algorithm","population","seed","evaluations","runtime")},
                             "hv":hv,"igd":igd,"score":hv if pf=="EX-2" else -igd,
                             **(r.get("guidance_counts") or {})})
    return pd.DataFrame(rows)

def family(a):
    if "|memory-" in a:
        return a.split("|memory-")[1].rsplit("-r",1)[0]
    return a.split("|")[0]

def freeze(df):
    g = df.groupby(["profile","algorithm","population"],as_index=False).score.mean()
    g["family"] = g.algorithm.map(family)
    chosen = g.sort_values(["score","algorithm","population"],ascending=[False,True,True]).groupby(["profile","family"]).head(1)
    return {pf:[(a,int(p)) for a,p in chosen.loc[chosen.profile==pf,["algorithm","population"]].itertuples(index=False,name=None)] for pf in PROFILES}

def analyze(df,out):
    df.to_csv(out/"metrics.csv",index=False)
    df.groupby(["profile","scenario","algorithm","population"])[["hv","igd","evaluations","runtime"]].median().to_csv(out/"summary.csv")
    rows=[]
    rng=np.random.default_rng(8061)
    for (pf,sn),g in df.groupby(["profile","scenario"]):
        g=g.assign(label=g.algorithm+"@"+g.population.astype(str))
        wide=g.pivot(index="seed",columns="label",values="score")
        assert not wide.isna().any().any()
        focal=[c for c in wide if "memory-both-" in c]
        for a in focal:
            for b in wide:
                if a==b: continue
                d=(wide[a]-wide[b]).to_numpy()
                p=1.0 if np.all(d==0) else wilcoxon(d).pvalue
                lo,hi=np.quantile(rng.choice(d,(5000,len(d)),replace=True).mean(axis=1),[.025,.975])
                rows.append(dict(profile=pf,scenario=sn,focal=a,comparator=b,n=len(d),mean_delta=d.mean(),ci_low=lo,ci_high=hi,p=p))
    pairs=pd.DataFrame(rows)
    pairs["p_holm"]=multipletests(pairs.p,method="holm")[1]
    pairs.to_csv(out/"paired.csv",index=False)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--smoke",action="store_true")
    parser.add_argument("--workers",type=int,default=22)
    args=parser.parse_args()
    out=Path("results/ex_memory_smoke" if args.smoke else "results/ex_memory_confirm")
    out.mkdir(parents=True,exist_ok=True)
    tuning=range(3001,3002 if args.smoke else 3011)
    testing=range(4001,4002 if args.smoke else 4031)
    assert not set(tuning)&set(testing)
    grid=[(a,12) for a in MEM]+[(a,p) for a in BASE for p in (12,24,48)]
    if args.smoke: grid=[(MEM[0],12),(MEM[-1],12),("ex-mopso",24)]
    config={pf:grid for pf in PROFILES}
    t=specs(config,tuning)
    print("Tuning jobs:",len(t),flush=True)
    td=measure([r for r,_ in _run_all(t,out/"tune",args.workers)],"front_search")
    td.to_csv(out/"tuning.csv",index=False)
    frozen=freeze(td)
    # Confirm every factorial cell at matched population, plus independently selected baseline settings.
    selected={pf:sorted(set([x for x in frozen[pf] if not "|memory-" in x[0]]+[(a,12) for a in MEM]+[("ex-mopso",24)])) for pf in PROFILES}
    if args.smoke: selected={pf:grid for pf in PROFILES}
    manifest={"tuning_seeds":list(tuning),"test_seeds":list(testing),"budget":BUDGET,"selected":selected,"tuned_winners":frozen}
    path=out/"frozen.json"
    if path.exists(): assert json.loads(path.read_text())==json.loads(json.dumps(manifest))
    else: path.write_text(json.dumps(manifest,indent=2))
    print("Frozen:",json.dumps(manifest),flush=True)
    jobs=specs(selected,testing)
    print("Confirmatory jobs:",len(jobs),flush=True)
    df=measure([r for r,_ in _run_all(jobs,out/"test",args.workers)],"front_holdout")
    if args.smoke: df.to_csv(out/"metrics.csv",index=False)
    else: analyze(df,out)
    print("Completed",len(df),"test jobs",flush=True)
