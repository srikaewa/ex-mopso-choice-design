import numpy as np
import pytest

from td_mopso_revised.core import ModelSpec, get_scenarios, make_synthetic_prior
from td_mopso_revised.metrics import Bounds, dominates
from td_mopso_revised.objectives import PROFILES, DesignEvaluator
from td_mopso_revised.algorithms import AlgorithmConfig, run_multiobjective
from td_mopso_revised.structured import level_counts, balanced_design


def _setup(name="urban_commute", profile="EX-2"):
    sc = get_scenarios()[name]
    model = ModelSpec()
    ev = DesignEvaluator(sc, model, make_synthetic_prior(sc, model), bayes_draws=8)
    prof = PROFILES[profile]
    rng = np.random.default_rng(0)
    F = np.array([ev.vector(balanced_design(sc, rng), prof) for _ in range(100)])
    span = np.maximum(F.max(0) - F.min(0), 1e-9)
    return sc, ev, prof, Bounds(F.min(0) - 0.05 * span, F.max(0) + 0.05 * span)


def test_profiles_registered():
    assert PROFILES["EX-2"].objectives == ("bayes_d_error", "probability_imbalance")
    assert len(PROFILES["EX-4"].objectives) == 4


@pytest.mark.parametrize("profile", ["EX-2", "EX-4"])
def test_budget_exact(profile):
    sc, ev, prof, b = _setup(profile=profile)
    cfg = AlgorithmConfig(population=8, iterations=10)
    r = run_multiobjective("ex-mopso", sc, ev, prof, b, cfg, seed=1)
    assert r.algorithm == "ex-mopso"
    assert r.evaluations == cfg.budget


def test_archive_nondominated_and_balanced():
    sc, ev, prof, b = _setup()
    cfg = AlgorithmConfig(population=8, iterations=10)
    r = run_multiobjective("ex-mopso", sc, ev, prof, b, cfg, seed=2)
    assert len(r.archive_designs) >= 1
    ref = level_counts(balanced_design(sc, np.random.default_rng(0)), sc)
    for d in r.archive_designs:
        for key, counts in level_counts(d, sc).items():
            assert sorted(counts) == sorted(ref[key])
        rows = {d[s].tobytes() for s in range(d.shape[0])}
        assert len(rows) == sc.n_sets
    F = r.archive_raw
    for i in range(len(F)):
        for j in range(len(F)):
            assert i == j or not dominates(F[i], F[j])


def test_deterministic_given_seed():
    sc, ev, prof, b = _setup()
    cfg = AlgorithmConfig(population=8, iterations=6)
    a = run_multiobjective("ex-mopso", sc, ev, prof, b, cfg, seed=3)
    c = run_multiobjective("ex-mopso", sc, ev, prof, b, cfg, seed=3)
    assert np.allclose(np.sort(a.archive_raw, axis=0), np.sort(c.archive_raw, axis=0))


def test_constant_objective_profile_no_crash():
    sc, ev, prof, b = _setup(profile="B-LB")
    cfg = AlgorithmConfig(population=8, iterations=5)
    r = run_multiobjective("ex-mopso", sc, ev, prof, b, cfg, seed=4)
    assert len(r.archive_designs) >= 1
    assert np.all(np.isfinite(r.archive_raw))


def test_archive_policy_configurable_and_budget_exact():
    sc, ev, prof, b = _setup()
    cfg = AlgorithmConfig(population=8, iterations=10, archive_policy="td-p", archive_size=60)
    r = run_multiobjective("ex-mopso", sc, ev, prof, b, cfg, seed=5)
    assert r.config["archive_policy"] == "td-p"
    assert r.evaluations == cfg.budget


def test_no_valid_moves_terminates_with_partial_budget(monkeypatch):
    import signal
    from td_mopso_revised import algorithms as A
    monkeypatch.setattr(A, "propose_swap", lambda *a, **k: None)
    monkeypatch.setattr(A, "_guided_swap", lambda *a, **k: None)
    sc, ev, prof, b = _setup()
    cfg = AlgorithmConfig(population=6, iterations=5)

    def _timeout(*_):
        raise TimeoutError("run_ex_mopso did not terminate")
    old = signal.signal(signal.SIGALRM, _timeout); signal.alarm(20)
    try:
        r = run_multiobjective("ex-mopso", sc, ev, prof, b, cfg, seed=1)
    finally:
        signal.alarm(0); signal.signal(signal.SIGALRM, old)
    assert len(r.archive_designs) >= 1
    assert cfg.population <= r.evaluations < cfg.budget
