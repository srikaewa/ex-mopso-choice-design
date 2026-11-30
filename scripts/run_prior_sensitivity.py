#!/usr/bin/env python3
"""Local-vs-Bayesian criterion and Sobol-draw sensitivity for the journal appendix."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
from td_mopso_revised.core import get_scenarios, ModelSpec, make_synthetic_prior
from td_mopso_revised.objectives import DesignEvaluator, ObjectiveProfile
from td_mopso_revised.algorithms import AlgorithmConfig, run_multiobjective
from td_mopso_revised.metrics import Bounds, common_bounds, nondominated_indices, hypervolume_2d, igd_plus

CASES=("local","bayes8","bayes16","bayes64")
SCENARIOS=("urban_commute","last_mile_delivery")

def calibrate(scenario, model, prior, case, seed=7781, n=2500):
    draws=16 if case=="local" else int(case.replace("bayes",""))
    ev=DesignEvaluator(scenario,model,prior,bayes_draws=draws,draw_seed=20260715)
    names=("local_d_error","probability_imbalance") if case=="local" else ("bayes_d_error","probability_imbalance")
    rng=np.random.default_rng(seed+sum(map(ord,scenario.name))+draws)
    F=np.asarray([ev.vector(scenario.random_design(rng),names) for _ in range(n)])
    lo=F.min(0); hi=F.max(0); span=np.maximum(hi-lo,1e-9)
    return Bounds(lo-.05*span,hi+.05*span),ev,ObjectiveProfile(case,names,"criterion sensitivity")

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--out',type=Path,required=True); ap.add_argument('--seeds',type=int,default=5)
    a=ap.parse_args(); a.out.mkdir(parents=True,exist_ok=True)
    scenarios=get_scenarios(); model=ModelSpec(); records=[]
    for sn in SCENARIOS:
        s=scenarios[sn]; prior=make_synthetic_prior(s,model)
        independent=DesignEvaluator(s,model,prior,bayes_draws=128,draw_seed=99001)
        for case in CASES:
            bounds,ev,profile=calibrate(s,model,prior,case)
            for seed in range(a.seeds):
                res=run_multiobjective('td-d',s,ev,profile,bounds,AlgorithmConfig(),seed)
                F=np.asarray([independent.vector(d,("bayes_d_error","probability_imbalance")) for d in res.archive_designs])
                records.append({'scenario':sn,'case':case,'seed':seed,'runtime':res.runtime,'front':F.tolist(),'archive_size':len(F)})
    raw=a.out/'prior_sensitivity_raw.jsonl'; raw.write_text('\n'.join(json.dumps(r) for r in records)+'\n')
    rows=[]
    for sn in SCENARIOS:
        rr=[r for r in records if r['scenario']==sn]
        fronts=[np.asarray(r['front'],float) for r in rr]; b=common_bounds(fronts,.05)
        pooled=np.vstack([b.normalize(f) for f in fronts]); ref=pooled[nondominated_indices(pooled)]
        for r,f in zip(rr,fronts):
            fn=b.normalize(f)
            rows.append({'scenario':sn,'case':r['case'],'seed':r['seed'],'hypervolume_128draw':hypervolume_2d(fn,np.array([1.1,1.1])),
                         'igd_plus_128draw':igd_plus(fn,ref),'best_bayes_d_128draw':f[:,0].min(),
                         'archive_size':r['archive_size'],'runtime':r['runtime']})
    df=pd.DataFrame(rows); df.to_csv(a.out/'prior_sensitivity.csv',index=False)
    df.groupby('case').agg({'hypervolume_128draw':['mean','std'],'igd_plus_128draw':['mean','std'],'best_bayes_d_128draw':['mean','std'],'runtime':['mean']}).to_csv(a.out/'prior_sensitivity_summary.csv')
if __name__=='__main__': main()
