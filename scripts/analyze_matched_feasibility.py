"""Exploratory paired analysis of the earlier downstream experiment, without re-optimisation."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = Path("results/ex_fresh/downstream")
OUT = Path("../manuscript/generated/fresh")
KEY = ["scenario", "seed"]
A, B = "ex_mopso", "nsga2"
s = pd.read_csv(R/"fresh_selection.csv")
f = pd.read_csv(R/"fresh_fits.csv")
assert not s.duplicated(KEY+["method","threshold"]).any()
assert not f.duplicated(KEY+["method","condition","n","rep"]).any()
s = s[s.threshold == .95].copy()
p = s.pivot(index=KEY, columns="method", values="feasible")
assert len(p) == 120 and p.notna().all().all()
q = f[(f.condition=="matched") & (f.n==300)]
assert q.groupby(KEY+["method"]).size().eq(10).all()
rm = q.groupby(KEY+["method"]).rmse.mean().unstack()
assert rm.index.equals(p.index)
assert rm.notna().all().all()
rng = np.random.default_rng(20261130)
rows = []
for b in [m for m in p.columns if m != A]:
    both = p[A].astype(bool) & p[b].astype(bool)
    g = s.pivot(index=KEY, columns="method", values="hold_probability_imbalance")
    d = s.pivot(index=KEY, columns="method", values="hold_bayes_d_error")
    x = pd.DataFrame({"imb":g[A]-g[b],"D":d[A]-d[b],"rmse_pct":100*(rm[A+"_sel"]/rm[b+"_sel"]-1)}).loc[both]
    assert x.notna().all().all()
    for metric in x:
        v=x[metric]
        if not len(v): continue
        bs=sum(rng.choice(z.to_numpy(),(5000,len(z)),replace=True).sum(axis=1) for _,z in v.groupby(level=0))/len(v)
        lo,hi=np.quantile(bs,[.025,.975])
        rows.append(dict(comparator=b,metric=metric,n=len(v),mean=v.mean(),lo=lo,hi=hi,negative=int((v<0).sum())))
out=pd.DataFrame(rows)
out.to_csv(R/"matched_feasibility.csv",index=False)
print("Fit rows:",len(f),"Matched N300 convergence:",q.converged.mean())
print(out.to_string(index=False))
# Each dot is one scenario-seed selected design; fallbacks plotted separately.
fig,axes=plt.subplots(2,2,figsize=(9,6),sharex=True)
for ax,(sn,g) in zip(axes.flat,s.groupby("scenario")):
    for m,h in g.groupby("method"):
        y=rm[m+"_sel"].reindex(pd.MultiIndex.from_frame(h[KEY])).to_numpy()
        base=rm["cx_ex"].reindex(pd.MultiIndex.from_frame(h[KEY])).to_numpy()
        mask=h.feasible.to_numpy(dtype=bool)
        a=ax.scatter(h.hold_probability_imbalance[mask],100*(y[mask]/base[mask]-1),s=10,alpha=.55,label=m)
        ax.scatter(h.hold_probability_imbalance[~mask],100*(y[~mask]/base[~mask]-1),s=12,marker="x",color=a.get_facecolor()[0],alpha=.55)
    ax.axhline(0,color=".6",lw=.7)
    ax.set_title(sn.replace("_"," ").title())
    ax.set_xlabel("Probability imbalance")
    ax.set_ylabel("RMSE gap to CX (%)")
handles,labels=axes.flat[0].get_legend_handles_labels()
fig.legend(handles,labels,loc="lower center",ncol=3,fontsize=8)
fig.tight_layout(rect=(0,.09,1,1))
fig.savefig(OUT/"fig_design_tradeoff.pdf")
plt.close(fig)
