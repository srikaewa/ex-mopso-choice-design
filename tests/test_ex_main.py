import json

import numpy as np
import pandas as pd

from td_mopso_revised import ex_experiments as X
from td_mopso_revised.core import ModelSpec, get_scenarios, make_synthetic_prior
from td_mopso_revised.objectives import PROFILES, DesignEvaluator

KW = dict(seeds=2, workers=1, population=6, iterations=5, profiles=("EX-2",), scenario_names=("last_mile_delivery",))


def test_holdout_seed_differs_from_search_seed():
    assert X.HOLDOUT_SEED != X.SEARCH_SEED
    assert X.HOLDOUT_DRAWS == 256 and X.SEARCH_DRAWS == 16


def test_main_outputs_columns_and_counts(tmp_path):
    counter = X.run_ex_main(tmp_path, **KW)
    df = pd.read_csv(tmp_path / "ex_main_metrics.csv")
    for col in ["scenario", "profile", "algorithm", "seed", "budget_type", "population", "iterations",
                "evaluations", "runtime", "archive_size", "holdout_best_d", "job_id"]:
        assert col in df.columns
    algs = {"ex-mopso", "nsga2-ex", "moead-ex", "sa-ex", "cx-ex"}
    assert set(df.algorithm) == algs
    assert set(df.budget_type) == {"evaluations", "wallclock"}
    assert len(df) == 2 * len(algs) * KW["seeds"]
    assert counter["computed"] == len(df) - KW["seeds"]  # ex-mopso wall-clock rows reuse its evaluation-budget runs
    assert (tmp_path / "environment.json").exists() and (tmp_path / "run_manifest.json").exists()


def test_objectives_recomputed_on_holdout_draws(tmp_path):
    X.run_ex_main(tmp_path, **KW)
    ck = sorted((tmp_path / "jobs").glob("*ex-mopso*evaluations*.json"))[0]
    rec = json.loads(ck.read_text())
    sc = get_scenarios()["last_mile_delivery"]; model = ModelSpec()
    hold = DesignEvaluator(sc, model, make_synthetic_prior(sc, model), bayes_draws=256, draw_seed=X.HOLDOUT_SEED)
    d = np.asarray(rec["designs"][0], dtype=np.int16)
    np.testing.assert_allclose(rec["front_holdout"][0], hold.vector(d, PROFILES["EX-2"]), rtol=1e-9)
    assert not np.allclose(rec["front_holdout"][0], rec["front_search"][0], rtol=1e-12)


def test_resume_does_not_recompute(tmp_path):
    first = X.run_ex_main(tmp_path, **KW)
    second = X.run_ex_main(tmp_path, **KW)
    assert first["computed"] > 0 and second["computed"] == 0 and second["loaded"] == first["computed"]
