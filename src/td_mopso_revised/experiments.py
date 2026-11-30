from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
from itertools import product
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from time import perf_counter
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, wilcoxon

from .core import get_scenarios, ModelSpec, make_synthetic_prior, scenario_manifest
from .objectives import DesignEvaluator, PROFILES
from .metrics import Bounds, common_bounds, nondominated_indices, hypervolume_2d, spacing, igd_plus, additive_epsilon, coverage
from .algorithms import AlgorithmConfig, run_multiobjective
from .baselines import generate_baseline_designs
from .simulation import simulate_fit, make_validation_matrix

ALGORITHMS=("td-p","td-d","td-hv","td-d-ls","nsga2","moead","vsrls")
MAIN_PROFILES=("B-LB","B-COND","B-PROB")


def _holm_adjust(pvalues: list[float]) -> list[float]:
    """Holm family-wise-error adjustment preserving input order."""
    if not pvalues:
        return []
    order=np.argsort(np.asarray(pvalues,float))
    adjusted=np.empty(len(pvalues),dtype=float)
    running=0.0
    m=len(pvalues)
    for rank,idx in enumerate(order):
        running=max(running,(m-rank)*float(pvalues[idx]))
        adjusted[idx]=min(1.0,running)
    return adjusted.tolist()


def environment_manifest()->dict[str,object]:
    import numpy, scipy, pandas
    return {
        "timestamp_utc":datetime.now(timezone.utc).isoformat(),
        "python":sys.version,
        "platform":platform.platform(),
        "processor":platform.processor(),
        "cpu_count":os.cpu_count(),
        "numpy":numpy.__version__,"scipy":scipy.__version__,"pandas":pandas.__version__,
        "blas":np.__config__.CONFIG.get("Build Dependencies",{}),
        "parallelization":"independent runs via ProcessPoolExecutor; one run per worker",
    }


def calibrate_bounds(out:Path, n_random:int=10000, bayes_draws:int=16, seed:int=9102)->dict[tuple[str,str],Bounds]:
    """Fit fixed search bounds from one shared random sample per scenario.

    The same 10,000 designs feed every profile, avoiding three independent calibration
    samples and making profile bounds internally consistent.
    """
    scenarios=get_scenarios(); model=ModelSpec(); bounds={}
    rows=[]
    union_names=("bayes_d_error","alt_level_imbalance","log_condition","probability_imbalance")
    for sn,scenario in scenarios.items():
        prior=make_synthetic_prior(scenario,model)
        ev=DesignEvaluator(scenario,model,prior,bayes_draws=bayes_draws,draw_seed=seed)
        rng=np.random.default_rng(seed+sum(map(ord,sn)))
        U=np.empty((n_random,len(union_names)))
        for i in range(n_random):
            U[i]=ev.vector(scenario.random_design(rng),union_names)
        name_to_col={n:i for i,n in enumerate(union_names)}
        for pn in MAIN_PROFILES:
            profile=PROFILES[pn]
            F=U[:,[name_to_col[n] for n in profile.objectives]]
            lo=np.min(F,axis=0); hi=np.max(F,axis=0); span=np.maximum(hi-lo,1e-9)
            b=Bounds(lo-0.05*span,hi+0.05*span); bounds[(sn,pn)]=b
            rows.append({"scenario":sn,"profile":pn,"objectives":"|".join(profile.objectives),
                         "lower":json.dumps(b.lower.tolist()),"upper":json.dumps(b.upper.tolist()),
                         "n_random":n_random})
    out.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(rows).to_csv(out/"normalization_bounds.csv",index=False)
    return bounds


def load_bounds(path:Path)->dict[tuple[str,str],Bounds]:
    df=pd.read_csv(path); out={}
    for _,r in df.iterrows():
        out[(r.scenario,r.profile)]=Bounds(np.asarray(json.loads(r.lower)),np.asarray(json.loads(r.upper)))
    return out


def _main_run(args:tuple[str,str,str,int,Bounds,dict,int])->dict[str,object]:
    sn,pn,alg,seed,bounds,cfgd,bayes_draws=args
    scenario=get_scenarios()[sn]; model=ModelSpec(); prior=make_synthetic_prior(scenario,model)
    ev=DesignEvaluator(scenario,model,prior,bayes_draws=bayes_draws,draw_seed=20260715)
    cfg=AlgorithmConfig(**cfgd)
    res=run_multiobjective(alg,scenario,ev,PROFILES[pn],bounds,cfg,seed)
    return {"scenario":sn,"profile":pn,"algorithm":alg,"seed":seed,"runtime":res.runtime,
            "evaluations":res.evaluations,"archive_raw":res.archive_raw.tolist(),
            "archive_designs":[d.tolist() for d in res.archive_designs],
            "repair_counts":res.repair_counts,"convergence":res.convergence}


def run_main(out:Path,bounds:dict[tuple[str,str],Bounds],seeds:int=10,workers:int=1,bayes_draws:int=16,
             config:AlgorithmConfig|None=None)->Path:
    config=config or AlgorithmConfig(); cfgd=asdict(config)
    tasks=[(sn,pn,alg,seed,bounds[(sn,pn)],cfgd,bayes_draws)
           for sn,pn,alg,seed in product(get_scenarios(),MAIN_PROFILES,ALGORITHMS,range(seeds))]
    records=[]; raw_path=out/"main_raw.jsonl"; out.mkdir(parents=True,exist_ok=True)
    with raw_path.open("w",encoding="utf-8") as fh:
        if workers<=1:
            iterator=map(_main_run,tasks)
            for rec in iterator:
                fh.write(json.dumps(rec)+"\n"); fh.flush(); records.append(rec)
        else:
            with ProcessPoolExecutor(max_workers=workers) as ex:
                futures=[ex.submit(_main_run,t) for t in tasks]
                for fut in as_completed(futures):
                    rec=fut.result(); fh.write(json.dumps(rec)+"\n"); fh.flush(); records.append(rec)
    return raw_path


def analyze_main(raw_path:Path,out:Path)->pd.DataFrame:
    records=[json.loads(x) for x in raw_path.read_text().splitlines() if x.strip()]
    rows=[]; normalized_fronts={}; reference_fronts={}
    # final reporting bounds pooled across every method/run within block
    for (sn,pn),group in pd.DataFrame([{"i":i,"scenario":r["scenario"],"profile":r["profile"]} for i,r in enumerate(records)]).groupby(["scenario","profile"]):
        fronts=[np.asarray(records[i]["archive_raw"],float) for i in group.i]
        b=common_bounds(fronts,0.05)
        alln=np.vstack([b.normalize(f) for f in fronts]); ref=alln[nondominated_indices(alln)]
        reference_fronts[(sn,pn)]=ref
        for i in group.i:
            normalized_fronts[i]=b.normalize(np.asarray(records[i]["archive_raw"],float))
    for i,r in enumerate(records):
        F=normalized_fronts[i]; ref=reference_fronts[(r["scenario"],r["profile"])]
        rows.append({"scenario":r["scenario"],"profile":r["profile"],"algorithm":r["algorithm"],"seed":r["seed"],
                     "hypervolume":hypervolume_2d(F,np.array([1.1,1.1])),"igd_plus":igd_plus(F,ref),
                     "epsilon":additive_epsilon(F,ref),"spacing":spacing(F),"runtime":r["runtime"],
                     "archive_size":len(F),"best_primary":float(np.min(np.asarray(r["archive_raw"])[:,0]))})
    df=pd.DataFrame(rows); df.to_csv(out/"main_metrics.csv",index=False)
    # summary
    summary=df.groupby(["algorithm"]).agg({"hypervolume":["mean","median","std"],"igd_plus":["mean","median"],
                                                    "epsilon":["mean","median"],"spacing":["mean","median"],
                                                    "runtime":["mean","median"],"archive_size":["mean","median"]})
    summary.to_csv(out/"main_summary.csv")
    # block wins
    med=df.groupby(["scenario","profile","algorithm"])[["hypervolume","igd_plus"]].median().reset_index()
    wins=[]
    for (sn,pn),g in med.groupby(["scenario","profile"]):
        wins.append({"scenario":sn,"profile":pn,"hv_winner":g.loc[g.hypervolume.idxmax(),"algorithm"],
                     "igd_winner":g.loc[g.igd_plus.idxmin(),"algorithm"]})
    pd.DataFrame(wins).to_csv(out/"main_block_wins.csv",index=False)
    # paired tests per metric on all matched blocks/seeds
    tests=[]
    for metric in ["hypervolume","igd_plus","epsilon","spacing","runtime"]:
        wide=df.pivot_table(index=["scenario","profile","seed"],columns="algorithm",values=metric).dropna()
        stat,p=friedmanchisquare(*[wide[a].values for a in ALGORITHMS])
        tests.append({"metric":metric,"comparison":"Friedman all","statistic":stat,"p":p,"effect":np.nan})
        ref_alg="td-d"
        family=[]
        for alg in ALGORITHMS:
            if alg==ref_alg:continue
            diff=wide[ref_alg]-wide[alg]
            try: ws=wilcoxon(wide[ref_alg],wide[alg],zero_method="wilcox",alternative="two-sided")
            except ValueError: ws=type("X",(),{"statistic":0,"pvalue":1})()
            rb=(np.sum(diff>0)-np.sum(diff<0))/max(1,np.sum(diff!=0))
            family.append({"metric":metric,"comparison":f"{ref_alg} vs {alg}","statistic":ws.statistic,"p":ws.pvalue,"effect":rb})
        adjusted=_holm_adjust([r["p"] for r in family])
        for rec,padj in zip(family,adjusted):
            rec["p_holm"]=padj; tests.append(rec)
    pd.DataFrame(tests).to_csv(out/"main_tests.csv",index=False)
    return df



def _baseline_task(args:tuple[str,int,Bounds,int])->list[dict[str,object]]:
    sn,ds,bound,bayes_draws=args
    scenario=get_scenarios()[sn]; model=ModelSpec(); prior=make_synthetic_prior(scenario,model)
    ev=DesignEvaluator(scenario,model,prior,bayes_draws=bayes_draws,draw_seed=20260715)
    results=generate_baseline_designs(scenario,ev,bound,seed=ds)
    out=[]
    for br in results:
        out.append({"scenario":sn,"method":br.method,"design_seed":ds,
                    "design":br.design.tolist(),"runtime":br.runtime,"evaluations":br.evaluations,
                    "metrics":br.metrics})
    return out

def _simulate_design_task(args:tuple[dict[str,object],str,int])->list[dict[str,object]]:
    row,result_dir,response_reps=args
    sn=str(row["scenario"]); method=str(row["method"]); ds=int(row["design_seed"])
    scenarios=get_scenarios(); scenario=scenarios[sn]; model=ModelSpec(); prior=make_synthetic_prior(scenario,model)
    d=np.load(Path(result_dir)/"downstream_designs"/str(row["file"]))
    validation=make_validation_matrix(scenario,model,seed=771+sum(map(ord,sn)))
    rows=[]
    for n,condition,rep in product((100,300,500),("matched","shifted","heterogeneous"),range(response_reps)):
        stable_condition=sum(map(ord,condition))
        result=simulate_fit(d,scenario,model,prior,n,condition,
                            seed=100000*ds+1000*rep+n+stable_condition,
                            validation_X=validation)
        result.update({"scenario":sn,"method":method,"design_seed":ds,"n":n,"condition":condition,"rep":rep})
        rows.append(result)
    return rows


def run_downstream(out:Path,bounds:dict[tuple[str,str],Bounds],design_seeds:int=25,response_reps:int=10,
                   workers:int=1,bayes_draws:int=16)->None:
    scenarios=get_scenarios(); model=ModelSpec(); design_rows=[]; sim_tasks=[]
    design_dir=out/"downstream_designs"; design_dir.mkdir(parents=True,exist_ok=True)
    tasks=[(sn,ds,bounds[(sn,"B-PROB")],bayes_draws) for sn in scenarios for ds in range(design_seeds)]
    baseline_groups=[]
    if workers<=1:
        baseline_groups=[_baseline_task(t) for t in tasks]
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futures=[ex.submit(_baseline_task,t) for t in tasks]
            for fut in as_completed(futures): baseline_groups.append(fut.result())
    for group in baseline_groups:
        for rec in group:
            sn=rec["scenario"]; method=rec["method"]; ds=int(rec["design_seed"]); d=np.asarray(rec["design"],dtype=np.int16)
            fname=f"{sn}__{method}__seed{ds:03d}.npy"; np.save(design_dir/fname,d)
            row={"scenario":sn,"method":method,"design_seed":ds,"file":fname,
                 "runtime":rec["runtime"],"evaluations":rec["evaluations"]}
            row.update(rec["metrics"]); design_rows.append(row)
    pd.DataFrame(design_rows).sort_values(["scenario","method","design_seed"]).to_csv(out/"downstream_design_metrics.csv",index=False)
    # Run the exact 54,000-fit matrix in independent design batches.
    sim_rows=[]; sim_args=[(row,str(out),response_reps) for row in design_rows]
    if workers<=1:
        for a in sim_args: sim_rows.extend(_simulate_design_task(a))
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futures=[ex.submit(_simulate_design_task,a) for a in sim_args]
            for fut in as_completed(futures): sim_rows.extend(fut.result())
    pd.DataFrame(sim_rows).sort_values(["scenario","method","design_seed","condition","n","rep"]).to_csv(out/"downstream_fits.csv",index=False)


def run_ablation(out:Path,bounds:dict[tuple[str,str],Bounds],seeds:int=5,bayes_draws:int=16)->None:
    scenarios=get_scenarios(); model=ModelSpec(); records=[]
    selected=["urban_commute","last_mile_delivery"]
    configs={
        "default":AlgorithmConfig(),
        "more_personal":AlgorithmConfig(cp=.55,cg=.25),
        "more_social":AlgorithmConfig(cp=.25,cg=.55),
        "low_mutation":AlgorithmConfig(mutation_start=.10,mutation_end=.01),
        "high_mutation":AlgorithmConfig(mutation_start=.30,mutation_end=.07),
        "archive_30":AlgorithmConfig(archive_size=30),
        "archive_100":AlgorithmConfig(archive_size=100),
        "tournament_5":AlgorithmConfig(tournament_size=5),
        "epsilon_005":AlgorithmConfig(epsilon=.005),
        "epsilon_010":AlgorithmConfig(epsilon=.010),
        "repair_stochastic":AlgorithmConfig(repair_strategy="stochastic"),
        "repair_regenerate":AlgorithmConfig(repair_strategy="regenerate"),
        "repair_none":AlgorithmConfig(repair_strategy="none"),
    }
    for sn,label,seed in product(selected,configs,range(seeds)):
        scenario=scenarios[sn]; prior=make_synthetic_prior(scenario,model)
        ev=DesignEvaluator(scenario,model,prior,bayes_draws=bayes_draws,draw_seed=20260715)
        res=run_multiobjective("td-d",scenario,ev,PROFILES["B-PROB"],bounds[(sn,"B-PROB")],configs[label],seed)
        records.append({"scenario":sn,"config":label,"seed":seed,"runtime":res.runtime,
                        "archive_raw":res.archive_raw.tolist(),"archive_size":len(res.archive_raw),
                        "best_d":float(np.min(res.archive_raw[:,0])),
                        "duplicate_repairs":res.repair_counts["duplicate_repairs"],
                        "unresolved_duplicates":res.repair_counts["unresolved_duplicates"]})
    (out/"ablation_raw.jsonl").write_text("\n".join(json.dumps(r) for r in records)+"\n",encoding="utf-8")
    rows=[]
    for sn in selected:
        rr=[r for r in records if r["scenario"]==sn]
        fronts=[np.asarray(r["archive_raw"],float) for r in rr]; b=common_bounds(fronts,.05)
        pooled=np.vstack([b.normalize(f) for f in fronts]); ref=pooled[nondominated_indices(pooled)]
        for r,f in zip(rr,fronts):
            fn=b.normalize(f)
            rows.append({"scenario":sn,"config":r["config"],"seed":r["seed"],
                         "hypervolume":hypervolume_2d(fn,np.array([1.1,1.1])),
                         "igd_plus":igd_plus(fn,ref),"epsilon":additive_epsilon(fn,ref),
                         "runtime":r["runtime"],"archive_size":r["archive_size"],"best_d":r["best_d"],
                         "duplicate_repairs":r["duplicate_repairs"],
                         "unresolved_duplicates":r["unresolved_duplicates"]})
    pd.DataFrame(rows).to_csv(out/"ablation_metrics.csv",index=False)


def main(argv:list[str]|None=None)->None:
    p=argparse.ArgumentParser(); sub=p.add_subparsers(dest="cmd",required=True)
    for cmd in ["calibrate","main","analyze","downstream","ablation","all"]:
        sp=sub.add_parser(cmd); sp.add_argument("--out",type=Path,default=Path("results/journal")); sp.add_argument("--seeds",type=int,default=10)
        sp.add_argument("--workers",type=int,default=1); sp.add_argument("--bayes-draws",type=int,default=16)
    args=p.parse_args(argv); out=args.out; out.mkdir(parents=True,exist_ok=True)
    (out/"environment.json").write_text(json.dumps(environment_manifest(),indent=2,default=str),encoding="utf-8")
    bpath=out/"normalization_bounds.csv"
    if args.cmd in {"calibrate","all"} or not bpath.exists():
        bounds=calibrate_bounds(out,n_random=10000,bayes_draws=args.bayes_draws)
    else: bounds=load_bounds(bpath)
    if args.cmd in {"main","all"}:
        raw=run_main(out,bounds,seeds=args.seeds,workers=args.workers,bayes_draws=args.bayes_draws); analyze_main(raw,out)
    elif args.cmd=="analyze": analyze_main(out/"main_raw.jsonl",out)
    if args.cmd in {"downstream","all"}:
        run_downstream(out,bounds,design_seeds=25,response_reps=10,workers=args.workers,bayes_draws=args.bayes_draws)
    if args.cmd in {"ablation","all"}: run_ablation(out,bounds,seeds=min(args.seeds,5),bayes_draws=args.bayes_draws)

if __name__=="__main__": main()
