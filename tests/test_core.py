import numpy as np
from td_mopso_revised.core import get_scenarios, ModelSpec, make_synthetic_prior
from td_mopso_revised.objectives import DesignEvaluator, PROFILES
from td_mopso_revised.repair import repair_design


def test_scenarios_and_model_rank():
    model=ModelSpec()
    for scenario in get_scenarios().values():
        rng=np.random.default_rng(1)
        d=repair_design(scenario.random_design(rng),scenario,rng)[0]
        X=model.design_matrix(d,scenario)
        assert X.shape[:2]==(scenario.n_sets,scenario.n_modes)
        prior=make_synthetic_prior(scenario,model)
        ev=DesignEvaluator(scenario,model,prior,bayes_draws=4)
        m=ev.evaluate_all(d)
        assert np.isfinite(m["bayes_d_error"])
        assert 0<=m["probability_imbalance"]<=1
        assert 0<=m["dominated_set_rate"]<=1


def test_deterministic_evaluation():
    scenario=get_scenarios()["urban_commute"]; model=ModelSpec(); prior=make_synthetic_prior(scenario,model)
    rng=np.random.default_rng(2); d=scenario.random_design(rng)
    a=DesignEvaluator(scenario,model,prior,bayes_draws=8,draw_seed=9).vector(d,PROFILES["B-PROB"])
    b=DesignEvaluator(scenario,model,prior,bayes_draws=8,draw_seed=9).vector(d,PROFILES["B-PROB"])
    assert np.allclose(a,b)
