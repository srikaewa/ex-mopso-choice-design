#!/usr/bin/env python3
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
import argparse
import numpy as np,pandas as pd
from td_mopso_revised.core import get_scenarios,ModelSpec,make_synthetic_prior
from td_mopso_revised.objectives import DesignEvaluator

def task(args):
 row,root=args; sn=row['scenario']; s=get_scenarios()[sn]; m=ModelSpec(); p=make_synthetic_prior(s,m)
 ev=DesignEvaluator(s,m,p,bayes_draws=128,draw_seed=99001)
 d=np.load(Path(root)/'downstream_designs'/row['file']); x=ev.evaluate_all(d)
 return int(row['row_id']),x['bayes_d_error'],x['local_d_error'],x['rank'],x['min_eigenvalue'],x['condition_number']

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--results',type=Path,required=True);ap.add_argument('--workers',type=int,default=8);a=ap.parse_args()
 path=a.results/'downstream_design_metrics.csv'; d=pd.read_csv(path); d=d.drop(columns=[c for c in ['bayes_d_error_128','local_d_error_check','rank_check','min_eigenvalue_check','condition_number_check','benchmark_d_128','benchmark_efficiency_128'] if c in d.columns]); d['row_id']=np.arange(len(d)); out=[]
 with ProcessPoolExecutor(max_workers=a.workers) as ex:
  for f in as_completed([ex.submit(task,(r._asdict(),str(a.results))) for r in d.itertuples(index=False)]):out.append(f.result())
 z=pd.DataFrame(out,columns=['row_id','bayes_d_error_128','local_d_error_check','rank_check','min_eigenvalue_check','condition_number_check'])
 d=d.merge(z,on='row_id').drop(columns='row_id')
 bench=d[d.method.isin(['coordinate_exchange','simulated_annealing','single_objective_ga'])].groupby(['scenario','design_seed']).bayes_d_error_128.min().rename('benchmark_d_128')
 d=d.join(bench,on=['scenario','design_seed']); d['benchmark_efficiency_128']=d.benchmark_d_128/d.bayes_d_error_128
 d.to_csv(path,index=False)
if __name__=='__main__':main()
