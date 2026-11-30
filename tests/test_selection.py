import numpy as np

from td_mopso_revised.core import get_scenarios
from td_mopso_revised.selection import select_probability_balanced_member


def _metrics(d_error, probability, dominated=0.0, realism=0.0):
    return {'bayes_d_error':d_error,'probability_imbalance':probability,
            'dominated_set_rate':dominated,'realism_penalty':realism}


def test_selection_is_stable_and_uses_efficiency_constraint():
    scenario=get_scenarios()['urban_commute']
    designs=[np.zeros(scenario.shape,dtype=np.int16),np.ones(scenario.shape,dtype=np.int16)]
    metrics=[_metrics(1.0,.4),_metrics(1.1,.1)]
    first=select_probability_balanced_member(designs,metrics,scenario,benchmark_d_error=1.0,threshold=.95)
    second=select_probability_balanced_member(designs,metrics,scenario,benchmark_d_error=1.0,threshold=.95)
    assert first == second
    assert first.index == 0 and first.feasible


def test_selection_falls_back_to_best_d_error_when_threshold_is_infeasible():
    scenario=get_scenarios()['urban_commute']
    designs=[np.zeros(scenario.shape,dtype=np.int16),np.ones(scenario.shape,dtype=np.int16)]
    result=select_probability_balanced_member(designs,[_metrics(1.1,.1),_metrics(1.2,.05)],scenario,1.0,.95)
    assert result.index == 0 and not result.feasible
