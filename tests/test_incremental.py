import numpy as np
import pytest

from td_mopso_revised.core import ModelSpec, get_scenarios, make_synthetic_prior
from td_mopso_revised.objectives import DesignEvaluator
from td_mopso_revised.incremental import IncrementalEvaluator

NAMES = ["bayes_d_error", "probability_imbalance", "log_condition", "local_d_error"]


def _setup(name, draws=16):
    sc = get_scenarios()[name]
    model = ModelSpec()
    ev = DesignEvaluator(sc, model, make_synthetic_prior(sc, model), bayes_draws=draws)
    return sc, ev, IncrementalEvaluator(ev)


def _swap(design, j, k, s1, s2):
    d = design.copy()
    d[s1, j, k], d[s2, j, k] = design[s2, j, k], design[s1, j, k]
    return d


@pytest.mark.parametrize("name", list(get_scenarios()))
def test_state_matches_full_evaluator(name):
    sc, ev, inc = _setup(name)
    rng = np.random.default_rng(3)
    for _ in range(5):
        d = sc.random_design(rng)
        got = inc.state(d).metrics(NAMES)
        full = ev.evaluate_all(d)
        np.testing.assert_allclose(got, [full[n] for n in NAMES], rtol=1e-9)


@pytest.mark.parametrize("name", list(get_scenarios()))
def test_swap_matches_full_recompute(name):
    sc, ev, inc = _setup(name)
    rng = np.random.default_rng(4)
    state = inc.state(sc.random_design(rng))
    for _ in range(50):
        j = int(rng.integers(sc.n_modes)); k = int(rng.integers(sc.n_attributes))
        s1, s2 = rng.choice(sc.n_sets, size=2, replace=False)
        new = inc.swap_state(state, j, k, int(s1), int(s2))
        assert np.array_equal(new.design, _swap(state.design, j, k, int(s1), int(s2)))
        changed = np.flatnonzero((new.design != state.design).any(axis=(1, 2)))
        assert set(changed) <= {int(s1), int(s2)}
        full = ev.evaluate_all(new.design)
        np.testing.assert_allclose(new.metrics(NAMES), [full[n] for n in NAMES], rtol=1e-9)
        state = new


def test_near_singular_design_matches_full():
    sc, ev, inc = _setup("urban_commute")
    d = np.broadcast_to(sc.random_design(np.random.default_rng(5))[0], sc.shape).copy()
    full = ev.evaluate_all(d)
    got = inc.state(d).metrics(["bayes_d_error", "local_d_error"])
    assert np.all(np.isfinite(got))
    np.testing.assert_allclose(got, [full["bayes_d_error"], full["local_d_error"]], rtol=1e-4)


def test_fallback_metric_matches_full():
    sc, ev, inc = _setup("freight_transport")
    d = sc.random_design(np.random.default_rng(6))
    got = inc.state(d).metrics(["dominated_set_rate", "realism_penalty"])
    full = ev.evaluate_all(d)
    np.testing.assert_allclose(got, [full["dominated_set_rate"], full["realism_penalty"]])


def test_evaluation_counter():
    sc, ev, inc = _setup("last_mile_delivery")
    s = inc.state(sc.random_design(np.random.default_rng(7)))
    inc.swap_state(s, 0, 0, 0, 1)
    assert inc.evaluations == 2
