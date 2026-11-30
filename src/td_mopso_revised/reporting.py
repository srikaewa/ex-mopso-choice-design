from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import rankdata, wilcoxon, friedmanchisquare

from .core import get_scenarios, ModelSpec, make_synthetic_prior
from .objectives import DesignEvaluator, PROFILES, probabilities
from .metrics import common_bounds, nondominated_indices, hypervolume_2d, igd_plus, additive_epsilon, spacing

ALGORITHMS=("td-p","td-d","td-hv","td-d-ls","nsga2","moead","vsrls")
ALG_LABEL={"td-p":"TD-MOPSO-P","td-d":"TD-MOPSO-D","td-hv":"TD-MOPSO-HV","td-d-ls":"TD-MOPSO-D-LS","nsga2":"NSGA-II","moead":"MOEA/D","vsrls":"VS-RLS"}
METHOD_LABEL={"random":"Random","near_orthogonal":"Near-orthogonal","coordinate_exchange":"Coordinate exchange",
              "simulated_annealing":"Simulated annealing","single_objective_ga":"Single-objective GA","td_mopso_d":"TD-MOPSO-D",
              "td_mopso_d_ls":"TD-MOPSO-D-LS"}
SCENARIO_LABEL={"urban_commute":"Urban commute","intercity_travel":"Intercity travel",
                "freight_transport":"Freight transport","last_mile_delivery":"Last-mile delivery"}
PROFILE_LABEL={"B-LB":"B--LB","B-COND":"B--COND","B-PROB":"B--PROB"}


def holm_adjust(pvalues: list[float]) -> list[float]:
    m=len(pvalues); order=np.argsort(pvalues); adj=np.empty(m); running=0.0
    for rank,idx in enumerate(order):
        value=(m-rank)*pvalues[idx]
        running=max(running,value); adj[idx]=min(1.0,running)
    return adj.tolist()


def _ci(x: pd.Series)->tuple[float,float]:
    a=x.dropna().to_numpy(float)
    if len(a)==0:return np.nan,np.nan
    rng=np.random.default_rng(901); means=[]
    for _ in range(2000): means.append(np.mean(rng.choice(a,size=len(a),replace=True)))
    return float(np.quantile(means,.025)),float(np.quantile(means,.975))


def load_main_raw(path:Path)->list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def recompute_main(records:list[dict])->tuple[pd.DataFrame,dict[tuple[str,str],np.ndarray]]:
    rows=[]; refsets={}
    grouped={}
    for i,r in enumerate(records): grouped.setdefault((r['scenario'],r['profile']),[]).append(i)
    for block,idxs in grouped.items():
        fronts=[np.asarray(records[i]['archive_raw'],float) for i in idxs]
        b=common_bounds(fronts,.05); pooled=np.vstack([b.normalize(f) for f in fronts]); ref=pooled[nondominated_indices(pooled)]
        refsets[block]=ref
        for i,f in zip(idxs,fronts):
            F=b.normalize(f); r=records[i]
            rows.append({'record_index':i,'scenario':r['scenario'],'profile':r['profile'],'algorithm':r['algorithm'],'seed':r['seed'],
                         'hypervolume':hypervolume_2d(F,np.array([1.1,1.1])),'igd_plus':igd_plus(F,ref),
                         'epsilon':additive_epsilon(F,ref),'spacing':spacing(F),'runtime':r['runtime'],
                         'archive_size':len(F),'best_primary':float(f[:,0].min())})
    return pd.DataFrame(rows),refsets


def main_summary(df:pd.DataFrame,out:Path)->pd.DataFrame:
    metrics=['hypervolume','igd_plus','epsilon','spacing','runtime','archive_size']
    summary=[]
    for alg,g in df.groupby('algorithm'):
        row={'algorithm':ALG_LABEL[alg]}
        for m in metrics:
            row[m]=g[m].mean(); lo,hi=_ci(g[m]); row[f'{m}_lo']=lo; row[f'{m}_hi']=hi
        summary.append(row)
    S=pd.DataFrame(summary).set_index('algorithm').loc[[ALG_LABEL[a] for a in ALGORITHMS]].reset_index()
    S.to_csv(out/'paper_main_summary.csv',index=False)
    tex=S[['algorithm','hypervolume','igd_plus','epsilon','spacing','runtime','archive_size']].to_latex(index=False,float_format='%.3f',
        column_format='lrrrrrr',caption='Aggregate common-scale Pareto performance across 360 matched scenario-profile-seed blocks per algorithm.',
        label='tab:main_performance',escape=True)
    (out/'paper_main_summary.tex').write_text(tex)
    # ranks and wins
    rank_rows=[]
    for (sn,pn,seed),g in df.groupby(['scenario','profile','seed']):
        g=g.copy(); g['rank_hv']=rankdata(-g.hypervolume,method='average'); g['rank_igd']=rankdata(g.igd_plus,method='average')
        rank_rows.append(g)
    R=pd.concat(rank_rows)
    rank_summary=R.groupby('algorithm')[['rank_hv','rank_igd']].mean().reset_index()
    wins=[]
    med=df.groupby(['scenario','profile','algorithm'])[['hypervolume','igd_plus']].median().reset_index()
    for (sn,pn),g in med.groupby(['scenario','profile']):
        wins.append({'scenario':sn,'profile':pn,'hv_winner':ALG_LABEL[g.loc[g.hypervolume.idxmax(),'algorithm']],
                     'igd_winner':ALG_LABEL[g.loc[g.igd_plus.idxmin(),'algorithm']]})
    W=pd.DataFrame(wins); W.to_csv(out/'paper_block_wins.csv',index=False)
    counts=pd.concat([W.hv_winner.value_counts().rename('hv_wins'),W.igd_winner.value_counts().rename('igd_wins')],axis=1).fillna(0).astype(int)
    counts.to_csv(out/'paper_win_counts.csv')
    rank_summary.algorithm=rank_summary.algorithm.map(ALG_LABEL); rank_summary.to_csv(out/'paper_mean_ranks.csv',index=False)
    return S


def main_tests(df:pd.DataFrame,out:Path)->pd.DataFrame:
    rows=[]
    for metric in ['hypervolume','igd_plus','epsilon','spacing','runtime']:
        wide=df.pivot_table(index=['scenario','profile','seed'],columns='algorithm',values=metric).dropna()
        stat,p=friedmanchisquare(*[wide[a] for a in ALGORITHMS])
        rows.append({'metric':metric,'comparison':'Friedman all','statistic':stat,'p_raw':p,'p_holm':p,'rank_biserial':np.nan})
        temp=[]
        for alg in ALGORITHMS:
            if alg=='td-d':continue
            x=wide['td-d'].to_numpy(); y=wide[alg].to_numpy(); diff=x-y
            try: w=wilcoxon(x,y,zero_method='wilcox')
            except ValueError: w=type('R',(),{'statistic':0.0,'pvalue':1.0})()
            rb=(np.sum(diff>0)-np.sum(diff<0))/max(1,np.sum(diff!=0))
            temp.append({'metric':metric,'comparison':f"TD-MOPSO-D vs {ALG_LABEL[alg]}",'statistic':w.statistic,
                         'p_raw':w.pvalue,'rank_biserial':rb})
        adj=holm_adjust([x['p_raw'] for x in temp])
        for x,a in zip(temp,adj): x['p_holm']=a; rows.append(x)
    T=pd.DataFrame(rows); T.to_csv(out/'paper_main_tests.csv',index=False)
    return T


def _write_longtable(df:pd.DataFrame,out:Path,name:str,caption:str,label:str,
                     column_format:str,float_format:str='%.3f')->None:
    """Write a compact appendix table while preserving the corresponding CSV."""
    df.to_csv(out/f'{name}.csv',index=False)
    (out/f'{name}.tex').write_text(df.to_latex(index=False,longtable=True,escape=True,
        float_format=float_format,column_format=column_format,caption=caption,label=label))


def detailed_benchmark_tables(df:pd.DataFrame,tests:pd.DataFrame,out:Path)->None:
    """Scenario/profile summaries and complete benchmark inference tables."""
    cols=['hypervolume','igd_plus','epsilon','spacing','runtime','archive_size']
    B=df.groupby(['scenario','profile','algorithm'])[cols].mean().reset_index()
    B['scenario']=B.scenario.map(SCENARIO_LABEL)
    B['profile']=B.profile.map(PROFILE_LABEL)
    B['algorithm']=B.algorithm.map(ALG_LABEL)
    B=B.rename(columns={'scenario':'Scenario','profile':'Profile','algorithm':'Algorithm','hypervolume':'HV',
                        'igd_plus':'IGD+','epsilon':'Epsilon+','spacing':'Spacing','runtime':'Runtime (s)',
                        'archive_size':'Archive size'})
    _write_longtable(B,out,'appendix_benchmark_by_block',
        'Mean common-scale Pareto indicators for every scenario--profile--algorithm block (30 matched seeds per row).',
        'tab:app_benchmark_blocks','lllrrrrrr')

    T=tests.copy()
    T['metric']=T.metric.str.replace('_',' ',regex=False).str.title()
    T['comparison']=T.comparison.replace({f'td-d vs {a}':f'TD-MOPSO-D vs {ALG_LABEL[a]}' for a in ALGORITHMS})
    T['comparison']=T.comparison.replace({'Friedman all':'Friedman test (all algorithms)'})
    T=T.rename(columns={'metric':'Metric','comparison':'Comparison','statistic':'Statistic','p_raw':'p raw',
                        'p_holm':'p Holm','rank_biserial':'Rank-biserial'})
    _write_longtable(T,out,'appendix_benchmark_inference',
        'Omnibus and Holm-adjusted paired benchmark tests. Rank-biserial effects are reported for TD-MOPSO-D comparisons.',
        'tab:app_benchmark_inference','llrrrr')

    ranks=pd.read_csv(out/'paper_mean_ranks.csv')
    wins=pd.read_csv(out/'paper_block_wins.csv')
    wins['scenario']=wins.scenario.map(SCENARIO_LABEL); wins['profile']=wins.profile.map(PROFILE_LABEL)
    ranks=ranks.rename(columns={'algorithm':'Algorithm','rank_hv':'Mean HV rank','rank_igd':'Mean IGD+ rank'})
    wins=wins.rename(columns={'scenario':'Scenario','profile':'Profile','hv_winner':'HV winner','igd_winner':'IGD+ winner'})
    _write_longtable(ranks,out,'appendix_benchmark_ranks',
        'Mean within-block ranks across all 360 matched scenario--profile--seed blocks (smaller is better).',
        'tab:app_benchmark_ranks','lrr')
    _write_longtable(wins,out,'appendix_benchmark_winners',
        'Median-indicator winner in each scenario--profile block.',
        'tab:app_benchmark_winners','llll')



def threshold_analysis(records:list[dict],out:Path)->pd.DataFrame:
    """Benchmark-relative efficiency threshold analysis for TD-MOPSO-D B-PROB archives."""
    rows=[]
    for sn in get_scenarios():
        for seed in sorted({int(r['seed']) for r in records if r['scenario']==sn and r['profile']=='B-PROB'}):
            block=[r for r in records if r['scenario']==sn and r['profile']=='B-PROB' and int(r['seed'])==seed]
            if not block: continue
            benchmark=min(float(np.min(np.asarray(r['archive_raw'],float)[:,0])) for r in block)
            td=next((r for r in block if r['algorithm']=='td-d'),None)
            if td is None: continue
            F=np.asarray(td['archive_raw'],float); eff=benchmark/F[:,0]
            best=int(np.argmin(F[:,0])); best_prob=float(F[best,1]); best_eff=float(eff[best])
            for threshold in (0.80,0.90,0.95):
                eligible=np.flatnonzero(eff>=threshold)
                met=len(eligible)>0
                if met:
                    chosen=int(eligible[np.argmin(F[eligible,1])])
                    rows.append({'scenario':sn,'seed':seed,'threshold':threshold,'met':1,
                                 'selected_efficiency':float(eff[chosen]),'selected_probability_imbalance':float(F[chosen,1]),
                                 'best_td_efficiency':best_eff,'best_td_probability_imbalance':best_prob,
                                 'probability_reduction_pct':100*(best_prob-F[chosen,1])/max(best_prob,1e-12)})
                else:
                    rows.append({'scenario':sn,'seed':seed,'threshold':threshold,'met':0,
                                 'selected_efficiency':best_eff,'selected_probability_imbalance':best_prob,
                                 'best_td_efficiency':best_eff,'best_td_probability_imbalance':best_prob,
                                 'probability_reduction_pct':0.0})
    D=pd.DataFrame(rows); D.to_csv(out/'benchmark_threshold_detail.csv',index=False)
    S=D.groupby('threshold').agg(feasibility_rate=('met','mean'),selected_efficiency=('selected_efficiency','mean'),
                                 probability_reduction_pct=('probability_reduction_pct','mean')).reset_index()
    S.to_csv(out/'benchmark_threshold_summary.csv',index=False)
    (out/'benchmark_threshold_summary.tex').write_text(S.to_latex(index=False,float_format='%.3f',column_format='rrrr',
        caption='Feasibility and probability-imbalance reduction under benchmark-relative efficiency thresholds. The reference is the best observed primary-objective value in each matched block, not a proven global optimum.',
        label='tab:thresholds',escape=True))
    return S


def detailed_threshold_table(detail:pd.DataFrame,out:Path)->None:
    T=detail.groupby(['scenario','threshold']).agg(
        feasibility_rate=('met','mean'), selected_efficiency=('selected_efficiency','mean'),
        probability_reduction_pct=('probability_reduction_pct','mean')).reset_index()
    T['scenario']=T.scenario.map(SCENARIO_LABEL)
    T=T.rename(columns={'scenario':'Scenario','threshold':'Threshold','feasibility_rate':'Feasibility rate',
                        'selected_efficiency':'Selected efficiency','probability_reduction_pct':'Probability reduction (%)'})
    _write_longtable(T,out,'appendix_thresholds_by_scenario',
        'Benchmark-relative threshold sensitivity by scenario. Values average 30 TD-MOPSO-D B--PROB archives per scenario.',
        'tab:app_thresholds_scenario','lrrrr')

def plot_pareto(records:list[dict],out:Path)->None:
    blocks=[('urban_commute','B-PROB'),('freight_transport','B-LB')]
    fig,axes=plt.subplots(1,2,figsize=(11,4.3))
    for ax,(sn,pn) in zip(axes,blocks):
        rr=[r for r in records if r['scenario']==sn and r['profile']==pn]
        fronts=[np.asarray(r['archive_raw'],float) for r in rr]; b=common_bounds(fronts,.05)
        for alg in ALGORITHMS:
            F=np.vstack([b.normalize(np.asarray(r['archive_raw'],float)) for r in rr if r['algorithm']==alg])
            idx=nondominated_indices(F); F=F[idx]
            ax.scatter(F[:,0],F[:,1],s=10,alpha=.45,label=ALG_LABEL[alg])
        ax.set_xlabel('Normalized Bayesian D-error')
        ax.set_ylabel('Normalized '+('probability imbalance' if pn=='B-PROB' else 'alternative-specific level imbalance'))
        ax.set_title(sn.replace('_',' ').title())
        ax.grid(alpha=.25)
    handles,labels=axes[0].get_legend_handles_labels(); fig.legend(handles,labels,loc='upper center',ncol=4,frameon=False)
    fig.tight_layout(rect=(0,0,1,.90)); fig.savefig(out/'pareto_fronts.png',dpi=240,bbox_inches='tight'); plt.close(fig)


def plot_convergence(records:list[dict],out:Path)->None:
    rows=[]
    for r in records:
        for c in r['convergence']:
            rows.append({'scenario':r['scenario'],'profile':r['profile'],'algorithm':r['algorithm'],'seed':r['seed'],
                         'evaluations':int(c['evaluations']),'hypervolume':c['hypervolume']})
    D=pd.DataFrame(rows)
    fig,ax=plt.subplots(figsize=(7.5,4.5))
    for alg in ALGORITHMS:
        g=D[D.algorithm==alg].groupby('evaluations').hypervolume
        med=g.median(); q1=g.quantile(.25); q3=g.quantile(.75)
        ax.plot(med.index,med.values,label=ALG_LABEL[alg]); ax.fill_between(med.index,q1.values,q3.values,alpha=.15)
    ax.set_xlabel('Objective evaluations'); ax.set_ylabel('Fixed-bound hypervolume'); ax.grid(alpha=.25); ax.legend(ncol=2)
    fig.tight_layout(); fig.savefig(out/'convergence.png',dpi=240,bbox_inches='tight'); plt.close(fig)


def summarize_designs(result_dir:Path,out:Path)->pd.DataFrame:
    D=pd.read_csv(result_dir/'downstream_design_metrics.csv')
    if 'bayes_d_error_128' in D.columns:
        D['bayes_d_error_report']=D['bayes_d_error_128']
        D['benchmark_efficiency']=D['benchmark_efficiency_128']
    else:
        benchmark=D[D.method.isin(['coordinate_exchange','simulated_annealing','single_objective_ga'])].groupby(['scenario','design_seed']).bayes_d_error.min().rename('benchmark_d')
        D=D.join(benchmark,on=['scenario','design_seed']); D['benchmark_efficiency']=D.benchmark_d/D.bayes_d_error
        D['bayes_d_error_report']=D['bayes_d_error']
    cols=['bayes_d_error_report','benchmark_efficiency','alt_level_imbalance','probability_imbalance','p90_pmax','dominated_set_rate','realism_penalty','log_condition']
    S=D.groupby('method')[cols].mean().reset_index(); S['method']=S.method.map(METHOD_LABEL)
    order=[METHOD_LABEL[x] for x in ['random','near_orthogonal','coordinate_exchange','simulated_annealing','single_objective_ga','td_mopso_d','td_mopso_d_ls']]
    S=S.set_index('method').loc[order].reset_index(); S.to_csv(out/'paper_design_summary.csv',index=False)
    tex=S[['method','benchmark_efficiency','alt_level_imbalance','probability_imbalance','p90_pmax','dominated_set_rate','realism_penalty']].to_latex(
        index=False,float_format='%.3f',column_format='lrrrrrrr',caption='Mean properties of designs used in downstream simulations. Bayesian D-error is independently re-evaluated with 128 Sobol draws; efficiency is relative to the best observed single-objective benchmark within each matched scenario and design seed.',label='tab:design_summary',escape=True)
    (out/'paper_design_summary.tex').write_text(tex)
    return D


def detailed_design_table(D:pd.DataFrame,out:Path)->None:
    """Design diagnostics by scenario and method, including identifiability checks."""
    X=D.copy()
    X['full_rank']=np.isclose(X['rank'],X['rank_check']).astype(float)
    summary=X.groupby(['scenario','method']).agg(
        d_error_128=('bayes_d_error_report','mean'), efficiency=('benchmark_efficiency','mean'),
        level_imbalance=('alt_level_imbalance','mean'), probability_imbalance=('probability_imbalance','mean'),
        p90_pmax=('p90_pmax','mean'), dominated_sets=('dominated_set_rate','mean'),
        realism=('realism_penalty','mean'), full_rank_rate=('full_rank','mean'),
        min_eigenvalue=('min_eigenvalue_check','min'), log_condition=('log_condition','mean')).reset_index()
    summary['scenario']=summary.scenario.map(SCENARIO_LABEL)
    summary['method']=summary.method.map(METHOD_LABEL)
    summary=summary.rename(columns={'scenario':'Scenario','method':'Method','d_error_128':'D-error (128 draws)',
        'efficiency':'D-efficiency','level_imbalance':'Level imbalance','probability_imbalance':'Probability imbalance',
        'p90_pmax':'90th pct. pmax','dominated_sets':'Dominated-set rate','realism':'Realism penalty',
        'full_rank_rate':'Full-rank rate','min_eigenvalue':'Min. eigenvalue','log_condition':'log10(condition)'})
    _write_longtable(summary[['Scenario','Method','D-error (128 draws)','D-efficiency','Level imbalance','Probability imbalance','90th pct. pmax']],out,
        'appendix_design_information_by_scenario',
        'Information and probability diagnostics by scenario and construction method (25 independently generated designs per row).',
        'tab:app_design_information','llrrrrr')
    _write_longtable(summary[['Scenario','Method','Dominated-set rate','Realism penalty','Full-rank rate','Min. eigenvalue','log10(condition)']],out,
        'appendix_design_screening_by_scenario',
        'Screening and identifiability diagnostics by scenario and construction method. Minimum eigenvalue is the smallest observed across the 25 designs.',
        'tab:app_design_screening','llrrrrr')


def summarize_downstream(result_dir:Path,out:Path)->pd.DataFrame:
    F=pd.read_csv(result_dir/'downstream_fits.csv')
    S=F[(F.n==300)&(F.condition=='matched')].groupby('method')[['rmse','bias','coverage','log_loss','converged']].mean().reset_index()
    S['method']=S.method.map(METHOD_LABEL); order=[METHOD_LABEL[x] for x in ['random','near_orthogonal','coordinate_exchange','simulated_annealing','single_objective_ga','td_mopso_d','td_mopso_d_ls']]
    S=S.set_index('method').loc[order].reset_index(); S.to_csv(out/'paper_downstream_n300.csv',index=False)
    tex=S.to_latex(index=False,float_format='%.4f',column_format='lrrrrr',caption='Downstream homogeneous-MNL performance at 300 respondents under the matched condition.',label='tab:downstream',escape=True)
    (out/'paper_downstream_n300.tex').write_text(tex)
    # plot
    agg=F.groupby(['method','condition','n']).rmse.agg(['mean','sem']).reset_index()
    conditions=['matched','shifted','heterogeneous']; fig,axes=plt.subplots(1,3,figsize=(12,4),sharey=True)
    for ax,cond in zip(axes,conditions):
        g=agg[agg.condition==cond]
        for method in METHOD_LABEL:
            z=g[g.method==method]
            ax.errorbar(z.n,z['mean'],yerr=1.96*z['sem'],marker='o',capsize=2,label=METHOD_LABEL[method])
        ax.set_title(cond.title()); ax.set_xlabel('Respondents'); ax.grid(alpha=.25)
    axes[0].set_ylabel('Coefficient RMSE')
    h,l=axes[0].get_legend_handles_labels(); fig.legend(h,l,loc='upper center',ncol=3,frameon=False)
    fig.tight_layout(rect=(0,0,1,.83)); fig.savefig(out/'downstream_rmse.png',dpi=240,bbox_inches='tight'); plt.close(fig)
    return F


def detailed_downstream_tables(F:pd.DataFrame,result_dir:Path,out:Path)->None:
    """Complete aggregate and scenario-level MNL recovery matrices and inference outputs."""
    cols=['rmse','bias','mae','coverage','log_loss','converged','iterations']
    overall=F.groupby(['method','condition','n'])[cols].mean().reset_index()
    by_scenario=F.groupby(['scenario','method','condition','n'])[cols].mean().reset_index()
    for table in (overall,by_scenario):
        table['method']=table.method.map(METHOD_LABEL)
        table['condition']=table.condition.str.title()
    by_scenario['scenario']=by_scenario.scenario.map(SCENARIO_LABEL)
    rename={'scenario':'Scenario','method':'Method','condition':'Condition','n':'Respondents','rmse':'RMSE','bias':'Bias',
            'mae':'MAE','coverage':'Coverage','log_loss':'Log-loss','converged':'Convergence','iterations':'Iterations'}
    overall=overall.rename(columns=rename); by_scenario=by_scenario.rename(columns=rename)
    _write_longtable(overall[['Method','Condition','Respondents','RMSE','Bias','MAE','Coverage']],out,
        'appendix_downstream_overall_recovery',
        'Complete downstream homogeneous-MNL recovery matrix, pooled over scenarios, design seeds, and response replications.',
        'tab:app_downstream_overall_recovery','lllrrrr','%.4f')
    _write_longtable(overall[['Method','Condition','Respondents','Log-loss','Convergence','Iterations']],out,
        'appendix_downstream_overall_fit',
        'Complete downstream fit diagnostics, pooled over scenarios, design seeds, and response replications.',
        'tab:app_downstream_overall_fit','lllrrr','%.4f')
    _write_longtable(by_scenario[['Scenario','Method','Condition','Respondents','RMSE','Bias','MAE','Coverage']],out,
        'appendix_downstream_by_scenario_recovery',
        'Complete downstream homogeneous-MNL recovery matrix by transportation scenario.',
        'tab:app_downstream_scenario_recovery','llllrrrr','%.4f')
    _write_longtable(by_scenario[['Scenario','Method','Condition','Respondents','Log-loss','Convergence','Iterations']],out,
        'appendix_downstream_by_scenario_fit',
        'Complete downstream fit diagnostics by transportation scenario.',
        'tab:app_downstream_scenario_fit','llllrrr','%.4f')

    pairwise=pd.read_csv(result_dir/'downstream_pairwise_n300.csv')
    for col in ('reference','comparison'):
        pairwise[col]=pairwise[col].map(METHOD_LABEL)
    pairwise=pairwise.rename(columns={'reference':'Reference','comparison':'Comparison','statistic':'Statistic','p_raw':'p raw',
                                      'rank_biserial':'Rank-biserial','median_difference':'Median difference','p_holm':'p Holm'})
    if 'n_pairs' in pairwise:
        pairwise=pairwise.rename(columns={'n_pairs':'Pairs','median_ci_low':'Median CI low','median_ci_high':'Median CI high'})
        pairwise=pairwise[['Reference','Comparison','Pairs','Median difference','Median CI low','Median CI high','Rank-biserial','p raw','p Holm']]
        caption=('Holm-adjusted paired Wilcoxon comparisons of cluster-mean RMSE at 300 respondents under matched parameters. '
                 'Each pair is one scenario--design-seed cluster averaged over ten response replications.')
        _write_longtable(pairwise,out,'appendix_downstream_pairwise_n300',caption,
            'tab:app_downstream_pairwise','lllrrrrrr','%.4g')
    else:
        _write_longtable(pairwise,out,'appendix_downstream_pairwise_n300',
            'Holm-adjusted paired Wilcoxon comparisons of RMSE at 300 respondents under matched parameters.',
            'tab:app_downstream_pairwise','llrrrrr','%.4g')

    clustered=pd.read_csv(result_dir/'downstream_clustered_model.csv').rename(columns={'term':'Term','estimate':'Estimate','se':'SE','p':'p',
        'ci_low':'95% CI low','ci_high':'95% CI high'})
    _write_longtable(clustered,out,'appendix_downstream_clustered_model',
        'Cluster-robust linear model for log RMSE, with clustering by scenario--design seed.',
        'tab:app_downstream_model','lrrrrr','%.4g')


def summarize_ablation(result_dir:Path,out:Path)->pd.DataFrame:
    A=pd.read_csv(result_dir/'ablation_metrics.csv')
    S=A.groupby('config')[['hypervolume','runtime','archive_size','best_d','duplicate_repairs','unresolved_duplicates']].mean().reset_index()
    default=S[S.config=='default'].iloc[0]
    S['hv_change_pct']=100*(S.hypervolume/default.hypervolume-1); S['runtime_change_pct']=100*(S.runtime/default.runtime-1)
    S=S.sort_values('hypervolume',ascending=False); S.to_csv(out/'paper_ablation_summary.csv',index=False)
    (out/'paper_ablation_summary.tex').write_text(S[['config','hypervolume','hv_change_pct','runtime','runtime_change_pct','archive_size','unresolved_duplicates']].to_latex(
        index=False,float_format='%.3f',column_format='lrrrrrr',caption='Ablation results averaged across urban commute and last-mile delivery (five seeds each).',label='tab:ablation',escape=True))
    return S


def detailed_ablation_table(result_dir:Path,out:Path)->None:
    A=pd.read_csv(result_dir/'ablation_metrics.csv')
    cols=['hypervolume','igd_plus','epsilon','runtime','archive_size','best_d','duplicate_repairs','unresolved_duplicates']
    S=A.groupby(['scenario','config'])[cols].mean().reset_index()
    S['scenario']=S.scenario.map(SCENARIO_LABEL)
    S['config']=S.config.str.replace('_',' ',regex=False).str.title()
    S=S.rename(columns={'scenario':'Scenario','config':'Configuration','hypervolume':'HV','igd_plus':'IGD+','epsilon':'Epsilon+',
        'runtime':'Runtime (s)','archive_size':'Archive size','best_d':'Best D-error','duplicate_repairs':'Duplicate repairs',
        'unresolved_duplicates':'Unresolved duplicates'})
    _write_longtable(S[['Scenario','Configuration','HV','IGD+','Epsilon+','Runtime (s)','Archive size','Best D-error']],out,
        'appendix_ablation_performance_by_scenario',
        'Ablation performance by scenario and configuration (five seeds per row).',
        'tab:app_ablation_performance','llrrrrrr')
    _write_longtable(S[['Scenario','Configuration','Duplicate repairs','Unresolved duplicates']],out,
        'appendix_ablation_repairs_by_scenario',
        'Duplicate-repair activity in the ablation. No duplicate full choice sets occurred in this experiment.',
        'tab:app_ablation_repairs','llrr')


def prior_table(out:Path)->None:
    scenarios=get_scenarios(); model=ModelSpec(); rows=[]
    for sn,s in scenarios.items():
        p=make_synthetic_prior(s,model); names=model.parameter_names(s); sd=np.sqrt(np.diag(p.covariance))
        for name,mu,sigma in zip(names,p.mean,sd): rows.append({'scenario':sn.replace('_',' ').title(),'parameter':name,'mean':mu,'sd':sigma,'source':'synthetic benchmark'})
    P=pd.DataFrame(rows); P.to_csv(out/'prior_parameters.csv',index=False)
    (out/'prior_table.tex').write_text(P.to_latex(index=False,float_format='%.3f',longtable=True,column_format='llrrl',caption='Complete synthetic benchmark prior specification.',label='tab:priors',escape=True))


def decoded_examples(result_dir:Path,out:Path)->None:
    D=pd.read_csv(result_dir/'downstream_design_metrics.csv')
    # choose median TD urban design by probability imbalance
    g=D[(D.scenario=='urban_commute')&(D.method=='td_mopso_d')].sort_values('probability_imbalance')
    row=g.iloc[len(g)//2]; design=np.load(result_dir/'downstream_designs'/row.file)
    s=get_scenarios()['urban_commute']; model=ModelSpec(); prior=make_synthetic_prior(s,model); ev=DesignEvaluator(s,model,prior,bayes_draws=16)
    X=model.design_matrix(design,s); P=probabilities(X,prior.mean); entropy=-np.sum(P*np.log(np.clip(P,1e-15,1)),axis=1)/np.log(s.n_modes)
    pmax=P.max(axis=1)
    idx=[int(np.argmax(entropy)),int(np.argmin(entropy))]
    # add first set involved in a realism rule if available, else median entropy
    realism_idx=None
    for si in range(s.n_sets):
        if any(r.violated(design[si,r.mode]) for r in s.realism_rules): realism_idx=si;break
    idx.append(realism_idx if realism_idx is not None else int(np.argsort(entropy)[len(entropy)//2]))
    rows=[]
    for tag,si in zip(['most balanced','most deterministic','rule-check example'],idx):
        for j,mode in enumerate(s.modes):
            rr={'example':tag,'set':si+1,'mode':mode}
            for k,a in enumerate(s.attributes): rr[a]=s.level_labels[k][int(design[si,j,k])]
            rr.update({'probability':P[si,j],'set_entropy':entropy[si],'set_pmax':pmax[si]}); rows.append(rr)
    E=pd.DataFrame(rows); E.to_csv(out/'decoded_task_examples.csv',index=False)
    (out/'decoded_task_examples.tex').write_text(E.to_latex(index=False,float_format='%.3f',longtable=True,column_format='llrllllrrr',caption='Decoded urban-commute tasks illustrating probability balance and diagnostic screening.',label='tab:decoded_examples',escape=True))


def write_macros(mainS:pd.DataFrame,designD:pd.DataFrame,downF:pd.DataFrame,win_path:Path,out:Path)->None:
    wins=pd.read_csv(win_path,index_col=0) if win_path.exists() else pd.DataFrame()
    # convenient actual values
    nsga=mainS[mainS.algorithm=='NSGA-II'].iloc[0]; tdd=mainS[mainS.algorithm=='TD-MOPSO-D'].iloc[0]
    dsum=designD.groupby('method')[['benchmark_efficiency','probability_imbalance','dominated_set_rate','realism_penalty']].mean()
    n300=downF[(downF.n==300)&(downF.condition=='matched')].groupby('method').rmse.mean()
    txt=f'''% Auto-generated from audited CSV outputs\n\\newcommand{{\\MainRuns}}{{{len(pd.read_csv(out/'paper_main_summary.csv'))*360}}}\n\\newcommand{{\\NSGAHV}}{{{nsga.hypervolume:.3f}}}\n\\newcommand{{\\TDDHV}}{{{tdd.hypervolume:.3f}}}\n\\newcommand{{\\TDDEff}}{{{dsum.loc['td_mopso_d_ls','benchmark_efficiency']:.3f}}}\n\\newcommand{{\\TDDProb}}{{{dsum.loc['td_mopso_d_ls','probability_imbalance']:.3f}}}\n\\newcommand{{\\CoordRMSE}}{{{n300.loc['coordinate_exchange']:.4f}}}\n\\newcommand{{\\TDDRMSE}}{{{n300.loc['td_mopso_d_ls']:.4f}}}\n'''
    (out/'results_macros.tex').write_text(txt)


def write_supplement_manifest(result_dir:Path,paper_dir:Path)->None:
    """Create a concise map from appendix evidence to machine-readable records."""
    supplement=paper_dir/'supplement'; supplement.mkdir(exist_ok=True)
    entries=[
        ('main_raw.jsonl','Raw Pareto archives and convergence traces','2,520 optimization runs'),
        ('main_metrics_audited.csv','Common-scale recalculated Pareto indicators','2,520 run-level records'),
        ('ablation_metrics.csv','Ablation indicators and duplicate-repair counts','130 run-level records'),
        ('downstream_design_metrics.csv','Design diagnostics, information, and identifiability checks','700 generated designs'),
        ('downstream_designs/','Integer design tensors (.npy)','700 design arrays'),
        ('downstream_fits.csv','Fit-level MNL recovery results','63,000 fitted datasets'),
        ('downstream_summary_all.csv','Aggregated downstream matrix','63 method-condition-sample-size cells'),
        ('downstream_pairwise_n300.csv','Paired downstream inference at N=300','12 comparisons'),
        ('downstream_clustered_model.csv','Cluster-robust log-RMSE model','model coefficient table'),
        ('environment.json','Reproducibility environment manifest','one manifest'),
    ]
    M=pd.DataFrame(entries,columns=['source','contents','scale'])
    M.to_csv(supplement/'results_manifest.csv',index=False)
    lines=['# TD-MOPSO revised-result supplement','','This manifest links the detailed appendix tables to the audited machine-readable experimental record. It is intended for independent audit and for reuse when building a presentation.','','| Source | Contents | Scale |','| --- | --- | --- |']
    lines.extend(f'| `{r.source}` | {r.contents} | {r.scale} |' for r in M.itertuples(index=False))
    lines.extend(['','All paths are relative to `td_mopso_revision/results/final/`. The Appendix reports interpretable aggregates and inference; it does not typeset individual design arrays or all 63,000 fit rows.'])
    (supplement/'README.md').write_text('\n'.join(lines)+'\n')


def generate_all(result_dir:Path,paper_dir:Path)->None:
    paper_dir.mkdir(parents=True,exist_ok=True); (paper_dir/'figures').mkdir(exist_ok=True); (paper_dir/'tables').mkdir(exist_ok=True)
    records=load_main_raw(result_dir/'main_raw.jsonl'); df,_=recompute_main(records)
    df.to_csv(result_dir/'main_metrics_audited.csv',index=False)
    S=main_summary(df,paper_dir/'tables'); tests=main_tests(df,paper_dir/'tables'); detailed_benchmark_tables(df,tests,paper_dir/'tables')
    threshold_analysis(records,paper_dir/'tables')
    detailed_threshold_table(pd.read_csv(paper_dir/'tables'/'benchmark_threshold_detail.csv'),paper_dir/'tables')
    plot_pareto(records,paper_dir/'figures'); plot_convergence(records,paper_dir/'figures')
    D=summarize_designs(result_dir,paper_dir/'tables'); F=summarize_downstream(result_dir,paper_dir/'tables')
    detailed_design_table(D,paper_dir/'tables'); detailed_downstream_tables(F,result_dir,paper_dir/'tables')
    summarize_ablation(result_dir,paper_dir/'tables'); detailed_ablation_table(result_dir,paper_dir/'tables')
    prior_table(paper_dir/'tables'); decoded_examples(result_dir,paper_dir/'tables')
    write_macros(S,D,F,paper_dir/'tables'/'paper_win_counts.csv',paper_dir/'tables')
    write_supplement_manifest(result_dir,paper_dir)
