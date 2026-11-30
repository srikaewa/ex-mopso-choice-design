import numpy as np
from td_mopso_revised.core import get_scenarios,ModelSpec,make_synthetic_prior
from td_mopso_revised.objectives import DesignEvaluator,PROFILES
from td_mopso_revised.metrics import Bounds
from td_mopso_revised.algorithms import AlgorithmConfig,run_multiobjective


def test_all_algorithms_smoke():
    s=get_scenarios()['last_mile_delivery'];m=ModelSpec();p=make_synthetic_prior(s,m);e=DesignEvaluator(s,m,p,bayes_draws=4)
    rng=np.random.default_rng(9);F=np.asarray([e.vector(s.random_design(rng),PROFILES['B-PROB']) for _ in range(100)])
    lo=F.min(0);hi=F.max(0);b=Bounds(lo-.1*(hi-lo),hi+.1*(hi-lo));cfg=AlgorithmConfig(population=8,iterations=3,archive_size=15)
    for alg in ('td-p','td-d','td-hv','nsga2','moead','vsrls'):
        r=run_multiobjective(alg,s,e,PROFILES['B-PROB'],b,cfg,1)
        assert len(r.archive_designs)>0
        assert r.evaluations==32
        assert r.archive_raw.shape[1]==2
