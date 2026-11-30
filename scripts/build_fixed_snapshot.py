#!/usr/bin/env python3
"""Create a versioned, corrected downstream-analysis snapshot from audited results."""
from __future__ import annotations

import argparse
import json
import shutil
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

from td_mopso_revised.algorithms import AlgorithmConfig, run_multiobjective
from td_mopso_revised.core import ModelSpec, get_scenarios, make_synthetic_prior
from td_mopso_revised.experiments import _simulate_design_task, load_bounds
from td_mopso_revised.objectives import DesignEvaluator, PROFILES
from td_mopso_revised.selection import select_probability_balanced_member


def _selection_task(args: tuple[str, int, object, float, str]) -> tuple[dict[str, object], np.ndarray, dict[str, object]]:
    scenario_name, design_seed, bounds, benchmark, method = args
    scenario=get_scenarios()[scenario_name]
    model=ModelSpec(); prior=make_synthetic_prior(scenario,model)
    evaluator=DesignEvaluator(scenario,model,prior,bayes_draws=16,draw_seed=20260715)
    if method == 'td_mopso_d':
        algorithm, seed, config='td-d', design_seed+5000, AlgorithmConfig()
    elif method == 'td_mopso_d_ls':
        algorithm, seed, config='td-d-ls', design_seed+6000, AlgorithmConfig(mutation_start=.10,mutation_end=.01)
    else:
        raise ValueError(method)
    result=run_multiobjective(algorithm,scenario,evaluator,PROFILES['B-PROB'],bounds,config,seed)
    metrics=[evaluator.evaluate_all(d) for d in result.archive_designs]
    selected=select_probability_balanced_member(result.archive_designs,metrics,scenario,benchmark,.95)
    design=result.archive_designs[selected.index]
    selected_metrics=dict(metrics[selected.index])
    filename=f'{scenario_name}__{method}__seed{design_seed:03d}.npy'
    row={'scenario':scenario_name,'method':method,'design_seed':design_seed,'file':filename,
         'runtime':result.runtime,'evaluations':result.evaluations,**selected_metrics,
         'benchmark_relative_efficiency':selected.efficiency,
         'selection_profile':'B-PROB','selection_draws':16,'selection_draw_seed':20260715,
         'selection_threshold':.95,'selection_feasible':int(selected.feasible),
         'selected_hash':selected.design_hash,'selection_reference':'best observed coordinate-exchange, simulated-annealing, or single-objective-GA D-error'}
    manifest={'scenario':scenario_name,'method':method,'design_seed':design_seed,'selected_hash':selected.design_hash,
              'archive_size':len(result.archive_designs),'selection_profile':'B-PROB','selection_draws':16,
              'selection_draw_seed':20260715,'benchmark_d_error':benchmark,'threshold':.95,
              'threshold_feasible':int(selected.feasible),'selected_efficiency':selected.efficiency,
              'selected_bayes_d_error':selected_metrics['bayes_d_error'],
              'selected_probability_imbalance':selected_metrics['probability_imbalance'],
              'tie_break_order':'probability imbalance; dominated-set rate; realism penalty; Bayesian D-error; stable design hash',
              'fallback':'minimum Bayesian D-error when no archive member meets the threshold',
              'reference_status':'available only after the external comparator runs; retrospective analysis selector'}
    return row,design,manifest


def main() -> None:
    parser=argparse.ArgumentParser()
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=8)
    args=parser.parse_args()
    shutil.copytree(args.source,args.out,dirs_exist_ok=True)
    metrics=pd.read_csv(args.out/'downstream_design_metrics.csv')
    bounds=load_bounds(args.out/'normalization_bounds.csv')
    baselines=metrics[metrics.method.isin(['coordinate_exchange','simulated_annealing','single_objective_ga'])]
    benchmark=baselines.groupby(['scenario','design_seed']).bayes_d_error.min()
    tasks=[(scenario,seed,bounds[(scenario,'B-PROB')],float(benchmark.loc[(scenario,seed)]),method)
           for scenario in get_scenarios() for seed in range(25)
           for method in ('td_mopso_d','td_mopso_d_ls')]
    selected=[]
    if args.workers <= 1:
        selected=[_selection_task(task) for task in tasks]
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            futures=[executor.submit(_selection_task,task) for task in tasks]
            for future in as_completed(futures): selected.append(future.result())
    design_dir=args.out/'downstream_designs'; design_dir.mkdir(exist_ok=True)
    rows=[]; manifests=[]
    for row,design,manifest in selected:
        np.save(design_dir/str(row['file']),design)
        rows.append(row); manifests.append(manifest)
    metrics=metrics[~metrics.method.isin(['td_mopso_d','td_mopso_d_ls'])]
    metrics=pd.concat([metrics,pd.DataFrame(rows)],ignore_index=True).sort_values(['scenario','method','design_seed'])
    metrics.to_csv(args.out/'downstream_design_metrics.csv',index=False)
    pd.DataFrame(manifests).sort_values(['scenario','method','design_seed']).to_csv(args.out/'downstream_selection_manifest.csv',index=False)

    old_fits=pd.read_csv(args.out/'downstream_fits.csv')
    old_fits=old_fits[~old_fits.method.isin(['td_mopso_d','td_mopso_d_ls'])]
    sim_rows=[]; simulation_tasks=[(row,str(args.out),10) for row in rows]
    if args.workers <= 1:
        for task in simulation_tasks: sim_rows.extend(_simulate_design_task(task))
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            futures=[executor.submit(_simulate_design_task,task) for task in simulation_tasks]
            for future in as_completed(futures): sim_rows.extend(future.result())
    fits=pd.concat([old_fits,pd.DataFrame(sim_rows)],ignore_index=True).sort_values(
        ['scenario','method','design_seed','condition','n','rep'])
    fits.to_csv(args.out/'downstream_fits.csv',index=False)
    checks={'benchmark_runs':sum(1 for _ in (args.out/'main_raw.jsonl').open()),
            'downstream_designs':len(metrics),'downstream_fits':len(fits),'selection_rows':len(manifests)}
    if checks != {'benchmark_runs':2520,'downstream_designs':700,'downstream_fits':63000,'selection_rows':200}:
        raise RuntimeError(f'fixed snapshot counts are invalid: {checks}')
    (args.out/'fixed_snapshot_validation.json').write_text(json.dumps(checks,indent=2)+'\n')


if __name__ == '__main__':
    main()
