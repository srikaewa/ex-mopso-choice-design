import numpy as np
import pytest

from td_mopso_revised.algorithms import AlgorithmConfig, run_multiobjective
from td_mopso_revised.core import ModelSpec, get_scenarios, make_synthetic_prior
from td_mopso_revised.metrics import Bounds
from td_mopso_revised.objectives import PROFILES, DesignEvaluator, ObjectiveProfile
from td_mopso_revised.structured import balanced_design

BASE = dict(population=10, iterations=25)


def _setup(name="urban_commute"):
    sc = get_scenarios()[name]; model = ModelSpec()
    ev = DesignEvaluator(sc, model, make_synthetic_prior(sc, model), bayes_draws=8)
    prof = PROFILES["EX-2"]
    rng = np.random.default_rng(0)
    F = np.array([ev.vector(balanced_design(sc, rng), prof) for _ in range(100)])
    span = np.maximum(F.max(0) - F.min(0), 1e-9)
    return sc, ev, prof, Bounds(F.min(0) - 0.05 * span, F.max(0) + 0.05 * span)


def _run(**flags):
    sc, ev, prof, b = _setup()
    cfg = AlgorithmConfig(**BASE, **flags)
    return run_multiobjective("ex-mopso", sc, ev, prof, b, cfg, seed=11), cfg


def test_no_incremental_gives_identical_archive():
    full, _ = _run()
    slow, _ = _run(use_incremental=False)
    a, c = np.sort(full.archive_raw, axis=0), np.sort(slow.archive_raw, axis=0)
    assert a.shape == c.shape
    np.testing.assert_allclose(a, c, rtol=1e-6)


@pytest.mark.parametrize("flag", ["use_incremental", "structured", "guided", "bayes_axis"])
def test_flag_recorded_and_budget_exact(flag):
    r, cfg = _run(**{flag: False})
    assert r.config[flag] is False
    assert r.evaluations == cfg.budget
    assert len(r.archive_designs) >= 1 and np.all(np.isfinite(r.archive_raw))


def test_no_structure_breaks_exact_balance_possible_but_keeps_set_uniqueness():
    r, _ = _run(structured=False)
    sc = get_scenarios()["urban_commute"]
    for d in r.archive_designs:
        assert len({d[s].tobytes() for s in range(sc.n_sets)}) == sc.n_sets


def test_no_bayes_optimizes_local_d_error():
    sc, ev, prof, b = _setup()
    r = run_multiobjective("ex-mopso", sc, ev, prof, b, AlgorithmConfig(**BASE, bayes_axis=False), seed=12)
    local = ObjectiveProfile("L", ("local_d_error", "probability_imbalance"), "")
    np.testing.assert_allclose(r.archive_raw, np.array([ev.vector(d, local) for d in r.archive_designs]), rtol=1e-9)


def test_ablation_runner_outputs_all_variants(tmp_path):
    import pandas as pd
    from td_mopso_revised import ex_experiments as X
    X.run_ex_ablation(tmp_path, seeds=2, workers=1, population=6, iterations=5, profiles=("EX-2",),
                      scenario_names=("last_mile_delivery",))
    df = pd.read_csv(tmp_path / "ex_ablation_metrics.csv")
    assert set(df.variant) == {"full", "no-incremental", "no-structure", "no-guidance", "no-bayes"}
    assert len(df) == 5 * 2
    assert df.evaluations.nunique() == 1
    assert np.all(np.isfinite(df.holdout_best_d))
    # no-bayes optimizes local D-error but is judged on holdout Bayesian D-error like every variant
    full = df[df.variant == "full"].holdout_best_d.min()
    assert full > 0
