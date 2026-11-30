"""Post hoc stress test of fixed selections; reference is best archived design under each prior."""
from dataclasses import replace
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
from fresh_downstream import _job, MO, SINGLE, THRESH, SEEDS
from td_mopso_revised.core import ModelSpec, get_scenarios, make_synthetic_prior
from td_mopso_revised.objectives import DesignEvaluator
from td_mopso_revised.ex_experiments import _setup
from td_mopso_revised.selection import select_probability_balanced_member

OUT=Path("results/ex_fresh/downstream")
NAMES=("bayes_d_error","probability_imbalance")
def task(key):
    sn, seed=key
    sc, search, hold=_setup(sn)
    model=ModelSpec()
    p=make_synthetic_prior(sc,model)
    priors={"nominal":p,"wide":replace(p,covariance=4*p.covariance),
            "stronger":replace(p,mean=1.5*p.mean),"weaker":replace(p,mean=.5*p.mean)}
    archives={k: [np.asarray(d,dtype=np.int16) for d in _job(sn,a,n,i,seed)["designs"]]
              for k,(a,n,i) in {**MO,**SINGLE}.items()}
    ms={k:[search.evaluate_all(d) for d in ds] for k,ds in archives.items()}
    ref=min(m["bayes_d_error"] for v in ms.values() for m in v)
    selected={(k,t):select_probability_balanced_member(archives[k],ms[k],sc,ref,t) for k in MO for t in THRESH}
    rows=[]
    for name,prior in priors.items():
        ev=DesignEvaluator(sc,model,prior,bayes_draws=256,draw_seed=777001)
        vals={k:np.array([ev.vector(d,NAMES) for d in ds]) for k,ds in archives.items()}
        dref=min(v[:,0].min() for v in vals.values())
        for (k,t),sel in selected.items():
            d,imb=vals[k][sel.index]
            eff=dref/d
            assert 0<eff<=1+1e-10
            rows.append(dict(scenario=sn,seed=seed,method=k,threshold=t,prior=name,
                search_feasible=sel.feasible,search_efficiency=sel.efficiency,efficiency=eff,
                feasible=eff>=t, D=d,imbalance=imb))
    return rows
if __name__=="__main__":
    with ProcessPoolExecutor(22) as pool:
        rows=[r for batch in pool.map(task,[(sn,s) for sn in get_scenarios() for s in SEEDS]) for r in batch]
    df=pd.DataFrame(rows)
    assert len(df)==120*6*3*4
    assert not df.duplicated(["scenario","seed","method","threshold","prior"]).any()
    old=pd.read_csv(OUT/"fresh_selection.csv")
    x=df[df.prior=="nominal"].merge(old,on=["scenario","seed","method","threshold"],validate="one_to_one")
    assert len(x)==len(old)
    np.testing.assert_allclose(x.D,x.hold_bayes_d_error,rtol=1e-9)
    np.testing.assert_allclose(x.imbalance,x.hold_probability_imbalance,atol=1e-12)
    assert (x.search_feasible==x.feasible_y).all() if "feasible_y" in x else False
    df.to_csv(OUT/"prior_robustness.csv",index=False)
    q=df[df.threshold==.95].copy()
    q["retained"]=q.feasible & q.search_feasible
    summary=q.groupby(["prior","method"])[["feasible","search_feasible","retained","efficiency","imbalance"]].mean()
    summary.to_csv(OUT/"prior_robustness_summary.csv")
    print(summary.to_string())
