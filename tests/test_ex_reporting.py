import re

import numpy as np
import pandas as pd
import pytest

from td_mopso_revised import ex_experiments as X
from td_mopso_revised import ex_reporting as R


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    root = tmp_path_factory.mktemp("tiny")
    kw = dict(seeds=3, workers=1, population=6, iterations=5, profiles=("EX-2", "EX-4"), scenario_names=("last_mile_delivery",))
    X.run_ex_main(root / "main", **kw)
    X.run_ex_ablation(root / "main", **kw)
    X.run_ex_downstream(root / "down", root / "main", design_seeds=3, reps=2, ns=(100, 300), conditions=("matched", "shifted"),
                        workers=1, scenario_names=("last_mile_delivery",), budget=60, ga_iterations=3,
                        ex_population=6, ex_iterations=5)
    out = root / "gen"
    R.generate_ex_outputs(root / "main", root / "down", out)
    return root, out


def test_holm_adjust_in_unit_interval_and_order_preserved():
    p = [0.04, 0.001, 0.2]
    adj = R.holm_adjust(p)
    assert all(0 <= a <= 1 for a in adj) and adj[1] == min(adj) and adj[2] == max(adj)


def test_outputs_exist(tiny):
    _, out = tiny
    for f in ["table_pareto_ex2_evaluations.csv", "table_pareto_ex2_wallclock.csv", "table_pareto_ex4_evaluations.csv",
              "table_ablation.csv", "table_downstream.csv", "table_robustness_as_linear.csv", "table_single_solution.csv",
              "fig_pareto_fronts.pdf", "fig_runtime.pdf", "fig_rmse_prior.pdf", "results_macros.tex"]:
        assert (out / f).exists(), f


def test_macros_counts_match_raw_rows(tiny):
    root, out = tiny
    text = (out / "results_macros.tex").read_text()
    get = lambda name: int(re.search(r"\\newcommand\{\\%s\}\{(\d+)\}" % name, text).group(1))
    main = pd.read_csv(root / "main" / "ex_main_metrics.csv")
    fits = pd.read_csv(root / "down" / "ex_downstream_fits.csv")
    abl = pd.read_csv(root / "main" / "ex_ablation_metrics.csv")
    assert get("NMainRuns") == len(main[main.budget_type == "evaluations"])
    assert get("NMainJobsAll") == len(main)
    assert get("NFits") == len(fits)
    assert get("NAblationRuns") == len(abl)
    assert get("NDesignSeeds") == 3


def test_macro_names_are_letters_only(tiny):
    _, out = tiny
    for name in re.findall(r"\\newcommand\{\\([^}]+)\}", (out / "results_macros.tex").read_text()):
        assert re.fullmatch(r"[A-Za-z]+", name), name


def test_pareto_table_columns_and_pvalues(tiny):
    _, out = tiny
    df = pd.read_csv(out / "table_pareto_ex2_evaluations.csv")
    for c in ["scenario", "algorithm", "hv_median", "igd_plus_median", "epsilon_median", "archive_size_median",
              "runtime_median", "primary_indicator", "p_holm_vs_ex"]:
        assert c in df.columns
    assert set(df.algorithm) >= {"ex-mopso", "nsga2-ex", "moead-ex"}


def test_macro_names_unique(tiny):
    _, out = tiny
    names = re.findall(r"\\newcommand\{\\([^}]+)\}", (out / "results_macros.tex").read_text())
    assert len(names) == len(set(names))


def test_primary_indicator_labelled_by_profile(tiny):
    _, out = tiny
    assert set(pd.read_csv(out / "table_pareto_ex2_evaluations.csv").primary_indicator) == {"hv"}
    assert set(pd.read_csv(out / "table_pareto_ex4_evaluations.csv").primary_indicator) == {"igd_plus"}
    assert set(pd.read_csv(out / "table_ablation.csv").primary_indicator) <= {"hv", "igd_plus"}


def test_tex_tables_are_latex_safe_and_labelled(tiny):
    _, out = tiny
    for f in out.glob("table_*.tex"):
        text = f.read_text()
        assert "last_mile_delivery" not in text and "ex_mopso_sel" not in text and "hv_median" not in text, f.name
        assert "\\toprule" in text, f.name


def test_ablation_reports_level_imbalance(tiny):
    _, out = tiny
    df = pd.read_csv(out / "table_ablation.csv")
    assert "level_imbalance_median" in df.columns
    assert (df[df.variant != "no-structure"].level_imbalance_median == 0).all()
    assert (df.level_imbalance_median >= 0).all()


def test_design_properties_table_and_macros(tiny):
    _, out = tiny
    df = pd.read_csv(out / "table_design_properties.csv")
    assert {"random", "ex_mopso_sel", "cx_ex"} <= set(df.method)
    for c in ["bayes_d_error", "probability_imbalance", "mean_pmax", "dominated_set_rate", "realism_penalty", "alt_level_imbalance"]:
        assert c in df.columns
    assert "QProbabilityimbalanceExMopsoSel" in (out / "results_macros.tex").read_text() or "QProbabilityimbalance" in (out / "results_macros.tex").read_text()


def test_downstream_n300_rows_use_defined_macros(tiny):
    _, out = tiny
    rows = (out / "rows_downstream_n300.tex").read_text()
    defined = set(re.findall(r"\\newcommand\{\\([^}]+)\}", (out / "results_macros.tex").read_text()))
    used = set(re.findall(r"\\([A-Za-z]+)\{\}", rows))
    assert used and used <= defined, used - defined
    assert rows.count("\\\\") == 9 and not rows.rstrip().endswith("\\\\")


def test_pareto_tex_is_compact_and_names_its_indicator(tiny):
    _, out = tiny
    t2 = (out / "table_pareto_ex2_evaluations.tex").read_text()
    t4 = (out / "table_pareto_ex4_evaluations.tex").read_text()
    assert "Test indicator" not in t2 and "Runs" not in t2
    assert "Holm p vs EX-MOPSO (HV)" in t2 and "Holm p vs EX-MOPSO (IGD+)" in t4


def test_single_solution_table_covers_both_budget_types_with_macros(tiny):
    _, out = tiny
    df = pd.read_csv(out / "table_single_solution.csv")
    assert set(df.budget_type) == {"evaluations", "wallclock"}
    text = (out / "results_macros.tex").read_text()
    assert "\\RRatiocxEvaluationsLastMileExMopso}" in text and "\\RRatiocxWallclockLastMileExMopso}" in text


def test_downstream_test_macros_for_both_models(tiny):
    _, out = tiny
    text = (out / "results_macros.tex").read_text()
    assert "\\DGapMatchedThreeZeroZeroNearOrthogonal}" in text and "\\SGapMatchedThreeZeroZeroNearOrthogonal}" in text
    assert "\\SPMatchedThreeZeroZeroNearOrthogonal}" in text and "\\DPMatchedThreeZeroZeroNearOrthogonal}" in text
