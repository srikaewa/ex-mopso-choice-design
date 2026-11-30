#!/usr/bin/env python3
from __future__ import annotations
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
import argparse
import numpy as np,pandas as pd
from td_mopso_revised.core import get_scenarios,ModelSpec,make_synthetic_prior
from td_mopso_revised.objectives import DesignEvaluator,PROFILES
from td_mopso_revised.algorithms import AlgorithmConfig,run_multiobjective
from td_mopso_revised.experiments import load_bounds,_simulate_design_task

def design_task(args):
 sn,seed,bound,benchmark=args; s=get_scenarios()[sn];m=ModelSpec();p=make_synthetic_prior(s,m);ev=DesignEvaluator(s,m,p,bayes_draws=16,draw_seed=20260715)
 r=run_multiobjective('td-d-ls',s,ev,PROFILES['B-PROB'],bound,AlgorithmConfig(mutation_start=.10,mutation_end=.01),seed+6000)
 pairs=[]
 for d,f in zip(r.archive_designs,r.archive_raw):
  met=ev.evaluate_all(d); eff=benchmark/met['bayes_d_error']; pairs.append((d,met,eff))
 eligible=[x for x in pairs if x[2]>=.95]
 d,met,eff=min(eligible,key=lambda x:(x[1]['probability_imbalance'],x[1]['dominated_set_rate'],x[1]['realism_penalty'])) if eligible else min(pairs,key=lambda x:x[1]['bayes_d_error'])
 met=dict(met);met['benchmark_relative_efficiency']=eff
 return sn,seed,d,met,r.runtime,r.evaluations

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--results',type=Path,required=True);ap.add_argument('--workers',type=int,default=8);a=ap.parse_args()
 root=a.results; D=pd.read_csv(root/'downstream_design_metrics.csv'); bounds=load_bounds(root/'normalization_bounds.csv')
 bench=D[D.method.isin(['coordinate_exchange','simulated_annealing','single_objective_ga'])].groupby(['scenario','design_seed']).bayes_d_error.min()
 tasks=[(sn,seed,bounds[(sn,'B-PROB')],float(bench.loc[(sn,seed)])) for sn in get_scenarios() for seed in range(25)]
 rows=[]; sim_args=[]; ddir=root/'downstream_designs'
 with ProcessPoolExecutor(max_workers=a.workers) as ex:
  for f in as_completed([ex.submit(design_task,t) for t in tasks]):
   sn,seed,d,met,runtime,evals=f.result(); fn=f'{sn}__td_mopso_d_ls__seed{seed:03d}.npy';np.save(ddir/fn,d)
   row={'scenario':sn,'method':'td_mopso_d_ls','design_seed':seed,'file':fn,'runtime':runtime,'evaluations':evals};row.update(met);rows.append(row);sim_args.append((row,str(root),10))
 D=pd.concat([D,pd.DataFrame(rows)],ignore_index=True).sort_values(['scenario','method','design_seed']);D.to_csv(root/'downstream_design_metrics.csv',index=False)
 sims=[]
 with ProcessPoolExecutor(max_workers=a.workers) as ex:
  for f in as_completed([ex.submit(_simulate_design_task,x) for x in sim_args]):sims.extend(f.result())
 F=pd.read_csv(root/'downstream_fits.csv');F=pd.concat([F,pd.DataFrame(sims)],ignore_index=True).sort_values(['scenario','method','design_seed','condition','n','rep']);F.to_csv(root/'downstream_fits.csv',index=False)
if __name__=='__main__':main()
