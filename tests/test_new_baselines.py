import numpy as np
import pytest

from td_mopso_revised.algorithms import AlgorithmConfig, run_multiobjective
from td_mopso_revised.core import get_scenarios
from td_mopso_revised.structured import balanced_design, column_match_crossover, level_counts
from test_fair_baselines import _balanced, _setup

CFG = AlgorithmConfig(population=8, iterations=10)


def test_crossover_preserves_parent_a_column_counts_and_mixes():
    sc = get_scenarios()["urban_commute"]
    rng = np.random.default_rng(1)
    changed = 0
    for _ in range(30):
        a, b = balanced_design(sc, rng), balanced_design(sc, rng)
        c = column_match_crossover(a, b, sc, rng, 0.5)
        if c is None:
            continue
        assert level_counts(c, sc) == level_counts(a, sc)
        assert len({c[s].tobytes() for s in range(c.shape[0])}) == c.shape[0]
        changed += int(np.any(c != a))
    assert changed > 0


@pytest.mark.parametrize("alg", ["nsga2x-ex", "vsrls-ex"])
def test_new_baselines_budget_balance_and_init(alg):
    sc, ev, prof, b = _setup()
    r = run_multiobjective(alg, sc, ev, prof, b, CFG, seed=5)
    assert r.evaluations == CFG.budget
    assert len(r.archive_designs) >= 1
    assert all(_balanced(d, sc) for d in r.archive_designs)
    assert r.config["init_hash"] == sc.design_hash(balanced_design(sc, np.random.default_rng(5)))
