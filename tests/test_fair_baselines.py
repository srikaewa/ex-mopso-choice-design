import numpy as np
import pytest

from td_mopso_revised.core import ModelSpec, get_scenarios, make_synthetic_prior
from td_mopso_revised.metrics import Bounds
from td_mopso_revised.objectives import PROFILES, DesignEvaluator
from td_mopso_revised.algorithms import AlgorithmConfig, run_multiobjective
from td_mopso_revised.ex_baselines import coordinate_exchange_ex, simulated_annealing_ex
from td_mopso_revised.structured import balanced_design, level_counts

CFG = AlgorithmConfig(population=8, iterations=10)


def _setup(name="urban_commute"):
    sc = get_scenarios()[name]
    model = ModelSpec()
    ev = DesignEvaluator(sc, model, make_synthetic_prior(sc, model), bayes_draws=8)
    prof = PROFILES["EX-2"]
    rng = np.random.default_rng(0)
    F = np.array([ev.vector(balanced_design(sc, rng), prof) for _ in range(100)])
    span = np.maximum(F.max(0) - F.min(0), 1e-9)
    return sc, ev, prof, Bounds(F.min(0) - 0.05 * span, F.max(0) + 0.05 * span)


def _balanced(d, sc):
    ref = level_counts(balanced_design(sc, np.random.default_rng(0)), sc)
    return all(sorted(c) == sorted(ref[k]) for k, c in level_counts(d, sc).items())


@pytest.mark.parametrize("alg", ["ex-mopso", "nsga2-ex", "moead-ex"])
def test_budgets_equal_and_balance_preserved(alg):
    sc, ev, prof, b = _setup()
    r = run_multiobjective(alg, sc, ev, prof, b, CFG, seed=5)
    assert r.evaluations == CFG.budget
    assert len(r.archive_designs) >= 1
    assert all(_balanced(d, sc) for d in r.archive_designs)


def test_single_solution_baselines_budget_and_balance():
    sc, ev, _, _ = _setup()
    for fn in (simulated_annealing_ex, coordinate_exchange_ex):
        res = fn(sc, ev, seed=6, budget=CFG.budget)
        assert res.evaluations <= CFG.budget
        assert res.evaluations >= CFG.budget - 1 or fn is coordinate_exchange_ex
        assert _balanced(res.design, sc)
        assert np.isfinite(res.metrics["bayes_d_error"])


def test_same_initializer():
    sc, ev, prof, b = _setup()
    hashes = {alg: run_multiobjective(alg, sc, ev, prof, b, CFG, seed=7).config["init_hash"]
              for alg in ("ex-mopso", "nsga2-ex", "moead-ex")}
    assert len(set(hashes.values())) == 1
    expected = sc.design_hash(balanced_design(sc, np.random.default_rng(7)))
    assert set(hashes.values()) == {expected}
    assert simulated_annealing_ex(sc, ev, seed=7, budget=50).init_hash == expected
    assert coordinate_exchange_ex(sc, ev, seed=7, budget=50).init_hash == expected


def test_coordinate_exchange_ex_not_worse_than_start():
    sc, ev, _, _ = _setup()
    start = ev.evaluate_all(balanced_design(sc, np.random.default_rng(8)))["bayes_d_error"]
    res = coordinate_exchange_ex(sc, ev, seed=8, budget=400)
    assert res.metrics["bayes_d_error"] <= start + 1e-12
