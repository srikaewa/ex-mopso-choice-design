"""Tables, figures and LaTeX number macros for the EX-MOPSO paper, generated only from raw run outputs."""
from __future__ import annotations

import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from .metrics import additive_epsilon, common_bounds, hypervolume_2d, igd_plus, nondominated_indices

SCEN_SHORT = {"urban_commute": "Urban", "intercity_travel": "Intercity", "freight_transport": "Freight",
              "last_mile_delivery": "LastMile"}
SCEN_LABEL = {"urban_commute": "Urban commute", "intercity_travel": "Intercity travel",
              "freight_transport": "Freight transport", "last_mile_delivery": "Last-mile delivery"}
ALG_LABEL = {"ex-mopso": "EX-MOPSO", "nsga2-ex": "NSGA-II (swap)", "moead-ex": "MOEA/D (swap)",
             "sa-ex": "SA (swap)", "cx-ex": "Coord. exchange (swap)"}
_DIGITS = "Zero One Two Three Four Five Six Seven Eight Nine".split()


def holm_adjust(pvalues: list[float]) -> list[float]:
    m = len(pvalues); order = np.argsort(pvalues); adj = np.empty(m); running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * pvalues[idx]); adj[idx] = min(1.0, running)
    return adj.tolist()


def macro_name(*parts: str) -> str:
    out = []
    for part in parts:
        for tok in re.findall(r"[A-Za-z]+|[0-9]", str(part)):
            out.append(_DIGITS[int(tok)] if tok.isdigit() else tok[:1].upper() + tok[1:])
    return "".join(out)


def _paired_p(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 2 or np.allclose(a, b):
        return 1.0
    try:
        return float(wilcoxon(a, b).pvalue)
    except ValueError:
        return 1.0


def _record(job_dir: Path, job_id: str) -> dict:
    path = job_dir / f"{job_id}.json"
    if not path.exists():  # EX-MOPSO wall-clock rows reuse its evaluation-budget runs
        path = job_dir / f"{job_id.replace('__wallclock__', '__evaluations__')}.json"
    return json.loads(path.read_text())


def _indicators(df: pd.DataFrame, job_dir: Path) -> pd.DataFrame:
    """Add pooled-normalization indicators (HV only for two objectives) per scenario/profile/budget type."""
    rows = []
    for (sn, pf, bt), g in df.groupby(["scenario", "profile", "budget_type"]):
        recs = {r.job_id: np.asarray(_record(job_dir, r.job_id)["front_holdout"]) for r in g.itertuples()}
        bounds = common_bounds(list(recs.values()))
        norm = {k: bounds.normalize(v) for k, v in recs.items()}
        pool = np.vstack(list(norm.values())); ref = pool[nondominated_indices(pool)]
        m = pool.shape[1]
        for r in g.itertuples():
            f = norm[r.job_id]
            rows.append(dict(job_id=r.job_id,
                             hv=hypervolume_2d(f, np.full(2, 1.1)) if m == 2 else np.nan,
                             igd_plus=igd_plus(f, ref), epsilon=additive_epsilon(f, ref)))
    return df.merge(pd.DataFrame(rows), on="job_id")


def pareto_table(main_dir: Path, profile: str, budget_type: str) -> pd.DataFrame:
    main_dir = Path(main_dir)
    df = pd.read_csv(main_dir / "ex_main_metrics.csv")
    df = df[(df.profile == profile) & (df.budget_type == budget_type)]
    df = _indicators(df, main_dir / "jobs")
    out = []
    for sn, g in df.groupby("scenario"):
        ex = g[g.algorithm == "ex-mopso"].sort_values("seed")
        pv = {}; key0 = "hv" if profile == "EX-2" else "igd_plus"
        for alg, ga in g.groupby("algorithm"):
            if alg == "ex-mopso":
                continue
            ga = ga.sort_values("seed"); key = key0
            pv[alg] = _paired_p(ex[key].to_numpy(), ga[key].to_numpy())
        adj = dict(zip(pv, holm_adjust(list(pv.values())))) if pv else {}
        for alg, ga in g.groupby("algorithm"):
            out.append(dict(scenario=sn, algorithm=alg, n_runs=len(ga), hv_median=ga.hv.median(),
                            igd_plus_median=ga.igd_plus.median(), epsilon_median=ga.epsilon.median(),
                            archive_size_median=ga.archive_size.median(), runtime_median=ga.runtime.median(),
                            holdout_best_d_median=ga.holdout_best_d.median(),
                            primary_indicator=key0, p_holm_vs_ex=adj.get(alg, np.nan)))
    return pd.DataFrame(out)


def single_solution_table(main_dir: Path) -> pd.DataFrame:
    df = pd.read_csv(Path(main_dir) / "ex_main_metrics.csv")
    df = df[df.profile == "EX-2"]
    out = []
    for (bt, sn), g in df.groupby(["budget_type", "scenario"]):
        cx = g[g.algorithm == "cx-ex"].sort_values("seed").holdout_best_d.to_numpy()
        for alg, ga in g.groupby("algorithm"):
            v = ga.sort_values("seed").holdout_best_d.to_numpy()
            out.append(dict(budget_type=bt, scenario=sn, algorithm=alg, holdout_best_d_median=float(np.median(v)),
                            ratio_to_cx_ex=float(np.median(v) / np.median(cx)),
                            p_vs_cx_ex=_paired_p(v, cx) if alg != "cx-ex" else np.nan))
    return pd.DataFrame(out)


def ablation_table(main_dir: Path) -> pd.DataFrame:
    main_dir = Path(main_dir)
    df = pd.read_csv(main_dir / "ex_ablation_metrics.csv")
    job_dir = main_dir / "ablation" / "jobs"
    out = []
    for (sn, pf), g in df.groupby(["scenario", "profile"]):
        recs = {r.job_id: np.asarray(_record(job_dir, r.job_id)["front_holdout"]) for r in g.itertuples()}
        bounds = common_bounds(list(recs.values())); norm = {k: bounds.normalize(v) for k, v in recs.items()}
        pool = np.vstack(list(norm.values())); ref = pool[nondominated_indices(pool)]
        from .ex_experiments import _setup
        ev = _setup(sn)[1]
        imb = {j: float(np.median([ev._alt_level_imbalance(np.asarray(d, dtype=np.int16))
                                   for d in _record(job_dir, j)["designs"]])) for j in g.job_id}
        g = g.assign(hv=[hypervolume_2d(norm[j], np.full(2, 1.1)) if pool.shape[1] == 2 else np.nan for j in g.job_id],
                     igd_plus=[igd_plus(norm[j], ref) for j in g.job_id], level_imbalance=[imb[j] for j in g.job_id])
        full = g[g.variant == "full"].sort_values("seed")
        key = "hv" if pf == "EX-2" else "igd_plus"
        pv = {v: _paired_p(full[key].to_numpy(), gv.sort_values("seed")[key].to_numpy())
              for v, gv in g.groupby("variant") if v != "full"}
        adj = dict(zip(pv, holm_adjust(list(pv.values()))))
        t_full = full.runtime.median()
        for v, gv in g.groupby("variant"):
            out.append(dict(scenario=sn, profile=pf, variant=v, hv_median=gv.hv.median(),
                            igd_plus_median=gv.igd_plus.median(), holdout_best_d_median=gv.holdout_best_d.median(), level_imbalance_median=gv.level_imbalance.median(),
                            runtime_median=gv.runtime.median(), runtime_ratio_to_full=gv.runtime.median() / t_full,
                            primary_indicator=key, p_vs_full_holm=adj.get(v, np.nan)))
    return pd.DataFrame(out)


def design_properties_table(down_dir: Path) -> pd.DataFrame:
    dm = pd.read_csv(Path(down_dir) / "ex_downstream_design_metrics.csv")
    cols = ["bayes_d_error", "probability_imbalance", "mean_pmax", "dominated_set_rate", "realism_penalty", "alt_level_imbalance"]
    return dm.groupby("method")[cols].median().reset_index()


def _boot_ci(x: np.ndarray, rng: np.random.Generator, n: int = 1000) -> tuple[float, float]:
    if len(x) < 2:
        return float(x[0]), float(x[0])
    means = [rng.choice(x, size=len(x), replace=True).mean() for _ in range(n)]
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def downstream_tables(down_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    fits = pd.read_csv(Path(down_dir) / "ex_downstream_fits.csv")
    rng = np.random.default_rng(2026)
    seed_means = fits.groupby(["robustness", "scenario", "method", "design_seed", "condition", "n"])[
        ["rmse", "coverage", "log_loss", "converged"]].mean().reset_index()
    rows = []
    for (rb, cond, n, method), g in seed_means.groupby(["robustness", "condition", "n", "method"]):
        per_seed = g.groupby("design_seed").rmse.mean().to_numpy()  # pooled over scenarios per design seed
        lo, hi = _boot_ci(per_seed, rng)
        rows.append(dict(robustness=rb, condition=cond, n=n, method=method, rmse_mean=g.rmse.mean(),
                         rmse_ci_low=lo, rmse_ci_high=hi, coverage_mean=g.coverage.mean(),
                         log_loss_mean=g.log_loss.mean(), converged_mean=g.converged.mean()))
    agg = pd.DataFrame(rows)
    tests = []
    for (rb, cond, n), g in seed_means.groupby(["robustness", "condition", "n"]):
        piv = g.pivot_table(index=["scenario", "design_seed"], columns="method", values="rmse")
        ref = "ex_mopso_sel"
        if ref not in piv:
            continue
        pv = {m: _paired_p(piv[ref].to_numpy(), piv[m].to_numpy()) for m in piv.columns if m != ref}
        adj = dict(zip(pv, holm_adjust(list(pv.values()))))
        for m in pv:
            tests.append(dict(robustness=rb, condition=cond, n=n, method=m, rmse_gap_vs_ex_mopso_sel=float(
                piv[ref].mean() / piv[m].mean() - 1.0), p_holm=adj[m]))
    generic = agg[agg.robustness == "generic"]
    robust = agg[agg.robustness == "as_linear"]
    return generic, robust, pd.DataFrame(tests)


METHOD_LABEL = {"random": "Random", "near_orthogonal": "Near-orthogonal", "cx_unstructured": "Coord. exchange (cell)",
                "cx_ex": "Coord. exchange (swap)", "sa_ex": "SA (swap)", "ga": "Single-objective GA",
                "ex_mopso_sel": "EX-MOPSO (selected)", "nsga2_ex_sel": "NSGA-II (selected)",
                "moead_ex_sel": "MOEA/D (selected)", "ex_mopso_bestD": "EX-MOPSO (best D)"}
VARIANT_LABEL = {"full": "Full", "no-incremental": "No incremental update", "no-structure": "No structure preservation",
                 "no-guidance": "No leader guidance", "no-bayes": "Local D-error axis"}
COLUMN_LABEL = {"scenario": "Scenario", "algorithm": "Algorithm", "method": "Method", "variant": "Variant", "profile": "Profile",
                "n_runs": "Runs", "hv_median": "HV", "igd_plus_median": "IGD+", "epsilon_median": "Add. eps.",
                "archive_size_median": "Archive size", "runtime_median": "Run time (s)",
                "holdout_best_d_median": "Best D-error", "level_imbalance_median": "Level imbalance", "primary_indicator": "Test indicator",
                "p_holm_vs_ex": "Holm p vs EX-MOPSO", "ratio_to_cx_ex": "Ratio to CX", "p_vs_cx_ex": "p vs CX",
                "runtime_ratio_to_full": "Time ratio", "p_vs_full_holm": "Holm p vs full", "robustness": "Model",
                "condition": "Condition", "n": "N", "budget_type": "Budget", "rmse_mean": "RMSE", "rmse_ci_low": "CI low", "rmse_ci_high": "CI high",
                "coverage_mean": "Coverage", "log_loss_mean": "Log-loss", "converged_mean": "Converged",
                "rmse_gap_vs_ex_mopso_sel": "RMSE gap", "p_holm": "Holm p"}


def _pretty(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    for col, mapping in (("scenario", SCEN_LABEL), ("algorithm", ALG_LABEL), ("method", METHOD_LABEL), ("variant", VARIANT_LABEL)):
        if col in d:
            d[col] = d[col].map(lambda v: mapping.get(v, v))
    if "primary_indicator" in d:
        d["primary_indicator"] = d["primary_indicator"].map({"hv": "HV", "igd_plus": "IGD+"}).fillna(d["primary_indicator"])
    return d.rename(columns=COLUMN_LABEL)


def _write(df: pd.DataFrame, out: Path, stem: str) -> None:
    df.to_csv(out / f"{stem}.csv", index=False)
    tex = df
    if "primary_indicator" in df and "p_holm_vs_ex" in df:  # compact pareto tables: fold the indicator into the header
        ind = {"hv": "HV", "igd_plus": "IGD+"}[df["primary_indicator"].iloc[0]]
        tex = df.drop(columns=["n_runs", "primary_indicator"]).rename(columns={"p_holm_vs_ex": f"Holm p vs EX-MOPSO ({ind})"})
    (out / f"{stem}.tex").write_text(_pretty(tex).round(4).to_latex(index=False, float_format="%.3f", na_rep="--", escape=True))


def _figures(main_dir: Path, down_dir: Path, out: Path, pareto: dict[str, pd.DataFrame]) -> None:
    df = pd.read_csv(Path(main_dir) / "ex_main_metrics.csv")
    g = df[(df.profile == "EX-2") & (df.budget_type == "evaluations")]
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.6), sharex=False)
    markers = {"ex-mopso": "o", "nsga2-ex": "s", "moead-ex": "^", "sa-ex": "x", "cx-ex": "+"}
    for ax, (sn, gs) in zip(axes.ravel(), g.groupby("scenario")):
        for alg in markers:
            pts = [np.asarray(_record(Path(main_dir) / "jobs", r.job_id)["front_holdout"]) for r in gs[gs.algorithm == alg].itertuples()]
            P = np.vstack(pts); P = P[nondominated_indices(P)]
            ax.scatter(P[:, 0], P[:, 1], s=12, marker=markers[alg], label=ALG_LABEL[alg], alpha=0.8)
        ax.set_title(SCEN_LABEL[sn], fontsize=9); ax.set_xlabel("Bayesian D-error (holdout)", fontsize=8)
        ax.set_ylabel("Probability imbalance", fontsize=8)
    axes[0, 0].legend(fontsize=6)
    fig.tight_layout(); fig.savefig(out / "fig_pareto_fronts.pdf"); plt.close(fig)

    t = pareto["ex2_evaluations"]
    fig, ax = plt.subplots(figsize=(6.0, 3.2))
    piv = t.pivot(index="scenario", columns="algorithm", values="runtime_median")
    piv.rename(index=SCEN_LABEL, columns=ALG_LABEL).plot.bar(ax=ax)
    ax.set_ylabel("Median run time (s), equal evaluations"); ax.set_xlabel(""); plt.xticks(rotation=15, fontsize=8)
    ax.legend(fontsize=6); fig.tight_layout(); fig.savefig(out / "fig_runtime.pdf"); plt.close(fig)

    generic, _, _ = downstream_tables(down_dir)
    sel = ["ex_mopso_sel", "cx_ex", "nsga2_ex_sel", "random"]
    conds = sorted(generic.condition.unique())
    fig, axes = plt.subplots(1, len(conds), figsize=(2.6 * len(conds) + 0.6, 3.0), sharey=True, squeeze=False)
    for ax, cond in zip(axes[0], conds):
        for m in sel:
            s = generic[(generic.condition == cond) & (generic.method == m)].sort_values("n")
            ax.errorbar(s.n, s.rmse_mean, yerr=[s.rmse_mean - s.rmse_ci_low, s.rmse_ci_high - s.rmse_mean], marker="o", ms=3, label=m, capsize=2)
        ax.set_title(cond, fontsize=9); ax.set_xlabel("Respondents N", fontsize=8)
    axes[0, 0].set_ylabel("Coefficient RMSE", fontsize=8); axes[0, 0].legend(fontsize=6)
    fig.tight_layout(); fig.savefig(out / "fig_rmse_prior.pdf"); plt.close(fig)


def generate_ex_outputs(main_dir: Path, down_dir: Path, out_dir: Path) -> None:
    main_dir, down_dir, out = Path(main_dir), Path(down_dir), Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    pareto = {}
    for pf, tag in (("EX-2", "ex2"), ("EX-4", "ex4")):
        for bt in ("evaluations", "wallclock"):
            if tag == "ex4" and bt == "wallclock":
                continue
            t = pareto_table(main_dir, pf, bt); pareto[f"{tag}_{bt}"] = t
            _write(t, out, f"table_pareto_{tag}_{bt}")
    single = single_solution_table(main_dir); _write(single, out, "table_single_solution")
    abl = ablation_table(main_dir); _write(abl, out, "table_ablation")
    generic, robust, tests = downstream_tables(down_dir)
    _write(generic, out, "table_downstream"); _write(robust, out, "table_robustness_as_linear")
    _write(tests, out, "table_downstream_tests")
    props = design_properties_table(down_dir)
    props.to_csv(out / "table_design_properties.csv", index=False)
    (out / "table_design_properties.tex").write_text(_pretty(props).rename(columns={
        "bayes_d_error": "Bayes D-error", "probability_imbalance": "Prob. imbalance", "mean_pmax": "Mean max prob.",
        "dominated_set_rate": "Dominated sets", "realism_penalty": "Realism penalty",
        "alt_level_imbalance": "Level imbalance"}).round(3).to_latex(index=False, float_format="%.3f", escape=True))
    _figures(main_dir, down_dir, out, pareto)

    main = pd.read_csv(main_dir / "ex_main_metrics.csv")
    fits = pd.read_csv(down_dir / "ex_downstream_fits.csv")
    designs = pd.read_csv(down_dir / "ex_downstream_design_metrics.csv")
    abl_raw = pd.read_csv(main_dir / "ex_ablation_metrics.csv")
    m = {"NMainRuns": len(main[main.budget_type == "evaluations"]), "NMainJobsAll": len(main), "NFits": len(fits),
         "NAblationRuns": len(abl_raw), "NDesigns": len(designs), "NDesignSeeds": fits.design_seed.nunique(),
         "NScenarios": main.scenario.nunique(), "NSeeds": main.seed.nunique()}
    lines = [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in m.items()]
    for key, t in pareto.items():
        for r in t.itertuples():
            for metric, val, fmt in (("hv", r.hv_median, "%.3f"), ("igd", r.igd_plus_median, "%.3f"),
                                     ("eps", r.epsilon_median, "%.3f"), ("size", r.archive_size_median, "%.0f"),
                                     ("runtime", r.runtime_median, "%.1f"), ("bestd", r.holdout_best_d_median, "%.3f"),
                                     ("p", r.p_holm_vs_ex, "%.3f")):
                if np.isfinite(val):
                    lines.append(f"\\newcommand{{\\{macro_name('r', metric, key, SCEN_SHORT[r.scenario], r.algorithm)}}}{{{fmt % val}}}")
    for r in single.itertuples():
        lines.append(f"\\newcommand{{\\{macro_name('r', 'ratiocx', r.budget_type, SCEN_SHORT[r.scenario], r.algorithm)}}}{{{'%.3f' % r.ratio_to_cx_ex}}}")
    for r in abl.itertuples():
        for metric, val in (("hv", r.hv_median), ("igd", r.igd_plus_median), ("bestd", r.holdout_best_d_median),
                            ("levelimb", r.level_imbalance_median),
                            ("runtimeratio", r.runtime_ratio_to_full), ("p", r.p_vs_full_holm)):
            if np.isfinite(val):
                lines.append(f"\\newcommand{{\\{macro_name('a', metric, r.profile, SCEN_SHORT[r.scenario], r.variant)}}}{{{'%.3f' % val}}}")
    for r in generic.itertuples():
        lines.append(f"\\newcommand{{\\{macro_name('d', 'rmse', r.condition, str(r.n), r.method)}}}{{{'%.4f' % r.rmse_mean}}}")
        lines.append(f"\\newcommand{{\\{macro_name('d', 'cov', r.condition, str(r.n), r.method)}}}{{{'%.3f' % r.coverage_mean}}}")
    for r in tests.itertuples():
        pre = "d" if r.robustness == "generic" else "s"
        lines.append(f"\\newcommand{{\\{macro_name(pre, 'gap', r.condition, str(r.n), r.method)}}}{{{'%.1f' % (100 * r.rmse_gap_vs_ex_mopso_sel)}}}")
        lines.append(f"\\newcommand{{\\{macro_name(pre, 'p', r.condition, str(r.n), r.method)}}}{{{'%.3f' % r.p_holm}}}")
    for r in props.itertuples():
        for metric, val in (("bayesd", r.bayes_d_error), ("probabilityimbalance", r.probability_imbalance),
                            ("pmax", r.mean_pmax), ("dominated", r.dominated_set_rate), ("realism", r.realism_penalty),
                            ("levelimb", r.alt_level_imbalance)):
            lines.append(f"\\newcommand{{\\{macro_name('q', metric, r.method)}}}{{{'%.3f' % val}}}")
    for r in robust.itertuples():
        lines.append(f"\\newcommand{{\\{macro_name('s', 'rmse', r.condition, str(r.n), r.method)}}}{{{'%.4f' % r.rmse_mean}}}")
    (out / "results_macros.tex").write_text("\n".join(lines) + "\n")
    order = ["ex_mopso_sel", "nsga2_ex_sel", "moead_ex_sel", "ex_mopso_bestD", "cx_ex", "cx_unstructured", "sa_ex", "ga",
             "near_orthogonal", "random"]
    n = 300 if 300 in set(generic.n) else int(sorted(set(generic.n))[len(set(generic.n)) // 2])
    rows = []
    for meth in order:
        present = set(generic.condition)
        cells = [f"\\{macro_name('d', 'rmse', c, str(n), meth)}{{}}" if c in present else "--"
                 for c in ("matched", "shifted", "heterogeneous")]
        gap = "--" if meth == "ex_mopso_sel" else f"\\{macro_name('d', 'gap', 'matched', str(n), meth)}{{}}"
        rows.append(" & ".join([METHOD_LABEL[meth], *cells, gap]))
    # the last row's line break is written in the manuscript, after \\input, to keep \\bottomrule valid
    (out / "rows_downstream_n300.tex").write_text(" \\\\\n".join(rows))
