import numpy as np
import pandas as pd
import pytest

from td_mopso_revised import ex_experiments as X
from td_mopso_revised.as_model import ASLinearModel, as_prior, as_validation_matrix, level_score
from td_mopso_revised.core import ModelSpec, get_scenarios, make_synthetic_prior
from td_mopso_revised.objectives import information_matrices
from td_mopso_revised.simulation import simulate_fit
from td_mopso_revised.structured import balanced_design

SCENARIOS = list(get_scenarios().items())


@pytest.mark.parametrize("name,sc", SCENARIOS)
def test_as_model_parameters_and_identifiability(name, sc):
    m = ASLinearModel()
    assert m.n_parameters(sc) == (sc.n_modes - 1) + sc.n_modes * sc.n_attributes
    d = balanced_design(sc, np.random.default_rng(1))
    Xd = m.design_matrix(d, sc)
    assert Xd.shape == (sc.n_sets, sc.n_modes, m.n_parameters(sc))
    prior = as_prior(sc, ModelSpec(), make_synthetic_prior(sc, ModelSpec()), m)
    info = information_matrices(Xd, prior.mean)
    assert np.linalg.matrix_rank(info, tol=1e-9) == m.n_parameters(sc)


def test_level_score_range():
    for L in (3, 4, 5):
        s = [level_score(l, L) for l in range(L)]
        assert s[0] == -1 and s[-1] == 1 and sorted(s) == s


@pytest.mark.parametrize("name,sc", SCENARIOS)
def test_as_prior_valid_and_asc_preserved(name, sc):
    gm = ModelSpec(); gp = make_synthetic_prior(sc, gm); m = ASLinearModel()
    p = as_prior(sc, gm, gp, m)
    p.validate(m.n_parameters(sc))
    n_asc = sc.n_modes - 1
    np.testing.assert_allclose(p.mean[:n_asc], gp.mean[:n_asc])


@pytest.mark.parametrize("name,sc", SCENARIOS)
def test_as_fit_is_consistent_at_large_n(name, sc):
    gm = ModelSpec(); m = ASLinearModel(); p = as_prior(sc, gm, make_synthetic_prior(sc, gm), m)
    d = balanced_design(sc, np.random.default_rng(2))
    r = simulate_fit(d, sc, m, p, 500000, "matched", 3, as_validation_matrix(sc, m, 4))
    assert r["rmse"] < 0.05 and r["converged"] == 1.0


def test_downstream_runner_outputs(tmp_path):
    ex = tmp_path / "ex"
    X.run_ex_main(ex, seeds=2, workers=1, population=6, iterations=5, profiles=("EX-2",),
                  scenario_names=("last_mile_delivery",))
    out = tmp_path / "down"
    c = X.run_ex_downstream(out, ex, design_seeds=2, reps=2, ns=(100,), conditions=("matched",),
                            workers=1, scenario_names=("last_mile_delivery",), budget=60, ga_iterations=3,
                            ex_population=6, ex_iterations=5)
    dm = pd.read_csv(out / "ex_downstream_design_metrics.csv")
    fits = pd.read_csv(out / "ex_downstream_fits.csv")
    methods = set(dm.method)
    assert {"random", "near_orthogonal", "cx_unstructured", "cx_ex", "sa_ex", "ga", "ex_mopso_sel",
            "nsga2_ex_sel", "moead_ex_sel", "ex_mopso_bestD"} == methods
    assert len(dm) == len(methods) * 2
    main = fits[fits.robustness == "generic"]
    assert len(main) == len(methods) * 2 * 1 * 1 * 2
    asr = fits[fits.robustness == "as_linear"]
    assert len(asr) > 0 and set(asr.condition) <= {"matched", "shifted"}
    assert np.all(np.isfinite(fits.rmse))
    c2 = X.run_ex_downstream(out, ex, design_seeds=2, reps=2, ns=(100,), conditions=("matched",),
                             workers=1, scenario_names=("last_mile_delivery",), budget=60, ga_iterations=3,
                            ex_population=6, ex_iterations=5)
    assert c2["computed"] == 0


def test_archive_selection_uses_search_draws_not_holdout(tmp_path, monkeypatch):
    ex = tmp_path / "ex"
    X.run_ex_main(ex, seeds=1, workers=1, population=6, iterations=5, profiles=("EX-2",),
                  scenario_names=("last_mile_delivery",))
    _, search, hold = X._setup("last_mile_delivery")

    def boom(*a, **k):
        raise AssertionError("selection must not read holdout draws")
    monkeypatch.setattr(hold, "evaluate_all", boom)
    designs = X._designs_for("last_mile_delivery", 1, ex, 60, 3, 6, 5)
    assert {"ex_mopso_sel", "nsga2_ex_sel", "moead_ex_sel", "ex_mopso_bestD"} <= set(designs)
