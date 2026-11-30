#!/usr/bin/env python3
from pathlib import Path
import argparse
import numpy as np,pandas as pd
from scipy.stats import wilcoxon
import statsmodels.formula.api as smf
from td_mopso_revised.reporting import holm_adjust, METHOD_LABEL

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--results',type=Path,required=True);a=ap.parse_args()
 F=pd.read_csv(a.results/'downstream_fits.csv');F['log_rmse']=np.log(np.clip(F.rmse,1e-12,None));F['log_n']=np.log(F.n);F['group']=F.scenario.astype(str)+'_'+F.design_seed.astype(str)
 # Cluster-robust OLS is stable and transparent for the large balanced simulation matrix.
 model=smf.ols('log_rmse ~ C(method) + C(condition) + log_n + C(method):C(condition) + C(method):log_n',data=F).fit(cov_type='cluster',cov_kwds={'groups':F['group']})
 ci=model.conf_int();co=pd.DataFrame({'term':model.params.index,'estimate':model.params.values,'se':model.bse.values,'p':model.pvalues.values,'ci_low':ci[0].values,'ci_high':ci[1].values});co.to_csv(a.results/'downstream_clustered_model.csv',index=False)
 # Headline paired inference uses one independent scenario--design-seed cluster,
 # not the ten nested response replications.  Common response-random-number
 # streams are retained within a cluster, but never treated as ten design repeats.
 D=F[(F.condition=='matched')&(F.n==300)].copy()
 cluster=D.groupby(['scenario','design_seed','method'],as_index=False).rmse.mean()
 cluster.to_csv(a.results/'downstream_cluster_rmse_n300.csv',index=False)
 wide=cluster.pivot_table(index=['scenario','design_seed'],columns='method',values='rmse').dropna(); rows=[]
 rng=np.random.default_rng(20260715)
 for ref in ['coordinate_exchange','td_mopso_d_ls']:
  fam=[]
  for m in wide.columns:
   if m==ref:continue
   x=wide[ref].to_numpy();y=wide[m].to_numpy();w=wilcoxon(x,y,zero_method='wilcox');diff=x-y
   boot=np.empty(5000)
   for b in range(len(boot)):
    boot[b]=np.median(rng.choice(diff,size=len(diff),replace=True))
   fam.append({'reference':ref,'comparison':m,'n_pairs':len(diff),'statistic':w.statistic,'p_raw':w.pvalue,
               'rank_biserial':(np.sum(diff>0)-np.sum(diff<0))/max(1,np.sum(diff!=0)),
               'median_difference':np.median(diff),'median_ci_low':np.quantile(boot,.025),
               'median_ci_high':np.quantile(boot,.975),'unit':'scenario-design seed mean over 10 response replications'})
  adj=holm_adjust([r['p_raw'] for r in fam])
  for r,p in zip(fam,adj):r['p_holm']=p;rows.append(r)
 pd.DataFrame(rows).to_csv(a.results/'downstream_pairwise_n300.csv',index=False)
 # Full descriptive matrix.
 S=F.groupby(['method','condition','n']).agg(rmse_mean=('rmse','mean'),rmse_sd=('rmse','std'),coverage=('coverage','mean'),log_loss=('log_loss','mean'),convergence=('converged','mean')).reset_index();S.to_csv(a.results/'downstream_summary_all.csv',index=False)
if __name__=='__main__':main()
