"""Tables, figures and number macros for the fresh-seed study -> ../manuscript/generated/fresh/.

Inputs: results/ex_fresh (jobs, fresh_metrics.csv via analyze_fresh_test.py, downstream/*.csv), results/ex_tune.
Every number in the paper's abstract/results comes from fresh_macros.tex written here.
"""
from __future__ import annotations
import json
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd
from scipy.stats import wilcoxon

from td_mopso_revised.metrics import nondominated_indices

R = Path("results/ex_fresh"); OUT = Path("../manuscript/generated/fresh"); OUT.mkdir(parents=True, exist_ok=True)
DIG = "Zero One Two Three Four Five Six Seven Eight Nine".split()
SCEN = {"urban_commute": "Urban", "intercity_travel": "Intercity", "freight_transport": "Freight", "last_mile_delivery": "LastMile"}
SCEN_LABEL = {"Urban": "Urban commute", "Intercity": "Intercity travel", "Freight": "Freight transport", "LastMile": "Last-mile delivery"}
PROF = {"EX-2": "ExTwo", "EX-4": "ExFour"}
ALG = {"ex-mopso": ("ExMopso", "EX-MOPSO"), "ex-mopso|tuned": ("ExMopsoTuned", "EX-MOPSO (re-tuned)"),
       "nsga2-ex|tuned": ("NsgaTwo", "NSGA-II (swap)"), "nsga2x-ex|tuned": ("NsgaTwoX", "NSGA-II (swap crossover)"),
       "moead-ex|tuned": ("Moead", "MOEA/D (swap)"), "vsrls-ex|tuned": ("VsRls", "VS-RLS (swap)"),
       "sa-ex|tuned": ("Sa", "Simulated annealing"), "cx-ex|tuned": ("Cx", "Coordinate exchange")}
REF = "ex-mopso"
macros: list[str] = []


def word(s: str) -> str:
    return "".join(DIG[int(c)] if c.isdigit() else c for c in s.replace(".", ""))


def mac(name: str, val) -> None:
    if isinstance(val, str) and val.startswith("-"):
        val = "$-$" + val[1:]
    macros.append(f"\\newcommand{{\\{name}}}{{{val}}}")


def f3(x): return f"{x:.3f}"


def holm(ps: dict) -> dict:
    items = sorted(ps.items(), key=lambda kv: kv[1]); m = len(items); out = {}; run = 0.0
    for i, (k, p) in enumerate(items):
        run = max(run, min(1.0, (m - i) * p)); out[k] = run
    return out


def rows_text(lines: list[str]) -> str:
    """Rows joined by newlines; the final row has no trailing row separator (the .tex adds it after \\input)."""
    body = "\n".join(lines)
    return (body[:-2].rstrip() if body.endswith("\\") else body) + "\n"


def pfmt(p: float) -> str:
    return "<0.001" if p < 0.001 else f"={p:.3f}"


# ---------------------------------------------------------------- Pareto study
M = pd.read_csv(R / "fresh_metrics.csv")
mac("FSeeds", int(M.seed.nunique())); mac("FRuns", len(M)); mac("FEvals", int(M[M.algorithm == REF].evaluations.median()))
tabs = {}
for pf, key in (("EX-2", "hv"), ("EX-4", "igd")):
    rows = {a: {} for a in ALG}
    for sn, sk in SCEN.items():
        g = M[(M.profile == pf) & (M.scenario == sn)]
        piv = g.pivot_table(index="seed", columns="algorithm", values=key); ref = piv[REF]
        ps = {}
        for a in ALG:
            if a != REF:
                try: ps[a] = float(wilcoxon(piv[a], ref).pvalue)
                except ValueError: ps[a] = 1.0
        hp = holm(ps)
        for a, (ak, _) in ALG.items():
            better = (piv[a] > ref) if key == "hv" else (piv[a] < ref)
            diff = (piv[a] - ref) if key == "hv" else (ref - piv[a])  # positive = better than reference
            med = piv[a].median(); wins = int(better.sum())
            base = f"F{key.capitalize()}{PROF[pf]}{sk}{ak}"
            mac(base, f3(med)); mac(f"FWins{PROF[pf]}{sk}{ak}", wins); mac(f"FDiff{PROF[pf]}{sk}{ak}", f"{diff.mean():+.3f}".replace("-", "$-$"))
            if a != REF:
                mac(f"FP{PROF[pf]}{sk}{ak}", pfmt(hp[a]))
            sig = "" if a == REF else ("$^{+}$" if (hp[a] < 0.05 and diff.mean() > 0) else ("$^{-}$" if hp[a] < 0.05 else ""))
            rows[a][sk] = f"{f3(med)}{sig}" + ("" if a == REF else f" ({wins})")
            ga = g[g.algorithm == a]
            mac(f"FBestd{PROF[pf]}{sk}{ak}", f3(ga.holdout_best_d.median())); mac(f"FRuntime{PROF[pf]}{sk}{ak}", f"{ga.runtime.median():.1f}")
            cx = M[(M.profile == pf) & (M.scenario == sn) & (M.algorithm == "cx-ex|tuned")].holdout_best_d.median()
            mac(f"FRatio{PROF[pf]}{sk}{ak}", f"{ga.holdout_best_d.median() / cx:.2f}")
    tabs[pf] = rows
    lines = []
    for a, (ak, lab) in ALG.items():
        if pf == "EX-4" and a in ("sa-ex|tuned", "cx-ex|tuned"):
            pass
        lines.append(lab + " & " + " & ".join(rows[a][s] for s in SCEN.values()) + r"\\")
    (OUT / f"table_fresh_{PROF[pf]}.tex").write_text(rows_text(lines))
# best-D ratio table (EX-2)
lines = []
for a, (ak, lab) in ALG.items():
    lines.append(lab + " & " + " & ".join(f"{M[(M.profile=='EX-2')&(M.scenario==sn)&(M.algorithm==a)].holdout_best_d.median():.3f}" for sn in SCEN) + r"\\")
(OUT / "table_fresh_bestd.tex").write_text(rows_text(lines))

# fronts figure (EX-2): union of non-dominated holdout fronts over seeds
fig, axs = plt.subplots(1, 4, figsize=(13, 3.2), sharey=False)
cols = {"ex-mopso": "#1b6ca8", "nsga2-ex|tuned": "#d9822b", "vsrls-ex|tuned": "#3a9d5d", "moead-ex|tuned": "#8c564b", "cx-ex|tuned": "#444444"}
mk = {"ex-mopso": "o", "nsga2-ex|tuned": "s", "vsrls-ex|tuned": "^", "moead-ex|tuned": "v", "cx-ex|tuned": "*"}
for ax, (sn, sk) in zip(axs, SCEN.items()):
    g = M[(M.profile == "EX-2") & (M.scenario == sn)]
    for a, c in cols.items():
        pts = []
        for jid in g[g.algorithm == a].job_id:
            pts.append(np.asarray(json.loads((R / "jobs" / f"{jid}.json").read_text())["front_holdout"]))
        P = np.vstack(pts); P = P[nondominated_indices(P)]; P = P[np.argsort(P[:, 0])]
        ax.plot(P[:, 0], P[:, 1], marker=mk[a], ms=3.5, lw=0.8, color=c, label=ALG[a][1] if sk == "Urban" else None)
    ax.set_title(SCEN_LABEL[sk], fontsize=9); ax.set_xlabel("Bayesian D-error"); ax.tick_params(labelsize=7)
axs[0].set_ylabel("Probability imbalance")
fig.legend(loc="lower center", ncol=5, fontsize=7, frameon=False); fig.tight_layout(rect=(0, 0.1, 1, 1))
fig.savefig(OUT / "fig_fresh_fronts.pdf"); plt.close(fig)

# ---------------------------------------------------------------- tuning appendix
T = pd.read_csv("results/ex_tune/tuning_results.csv"); T["cfg"] = T.cfg.map(json.loads)
NAME = {"ex-mopso": "EX-MOPSO", "nsga2-ex": "NSGA-II (swap)", "nsga2x-ex": "NSGA-II (swap crossover)", "moead-ex": "MOEA/D (swap)",
        "vsrls-ex": "VS-RLS (swap)", "sa-ex": "Simulated annealing"}
FROZEN = {"ex-mopso": {"follow_prob": 0.9, "n_candidates": 1, "population": 12}, "nsga2-ex": {"max_swaps": 1, "population": 12},
          "moead-ex": {"max_swaps": 1, "population": 48}, "nsga2x-ex": {"mut_prob": 0.5, "col_prob": 0.25, "population": 12},
          "vsrls-ex": {"vs_qmax": 1}, "sa-ex": {"temp0": 0.01}}
lines = []
for alg, g in T.groupby("alg", sort=False):
    asc = alg == "sa-ex"; g = g.sort_values("score", ascending=asc).reset_index(drop=True)
    best = g.iloc[0]; settings = ", ".join(f"{k.replace('_', ' ')} {v}" for k, v in best.cfg.items() if k != "iterations")
    mac(f"TuneN{word(alg.replace('-', ''))}", len(g)); mac(f"TuneBest{word(alg.replace('-', ''))}", f"{best.score:.3f}")
    lines.append(f"{NAME[alg]} & {len(g)} & {settings.replace('_', ' ')} & {best.score:.3f} \\\\")
(OUT / "table_tuning.tex").write_text(rows_text(lines))

# ---------------------------------------------------------------- selection and downstream
S = pd.read_csv(R / "downstream/fresh_selection.csv"); F = pd.read_csv(R / "downstream/fresh_fits.csv"); DM = pd.read_csv(R / "downstream/fresh_design_metrics.csv")
SEL = {"ex_mopso": ("ExMopso", "EX-MOPSO"), "ex_mopso_t": ("ExMopsoTuned", "EX-MOPSO (re-tuned)"), "nsga2": ("NsgaTwo", "NSGA-II (swap)"),
       "nsga2x": ("NsgaTwoX", "NSGA-II (swap crossover)"), "moead": ("Moead", "MOEA/D (swap)"), "vsrls": ("VsRls", "VS-RLS (swap)")}
REFD = {"cx_ex": ("Cx", "Coordinate exchange (swap)"), "cx_unstructured": ("CxCell", "Coordinate exchange (cells)"), "sa_ex": ("Sa", "Simulated annealing (swap)"),
        "near_orthogonal": ("NearOrth", "Near-orthogonal"), "random": ("Random", "Random")}
x = S[S.threshold == 0.95]
lines = []
for m, (mk_, lab) in SEL.items():
    g = x[x.method == m]
    fe = 100 * g.feasible.mean(); mac(f"SelFeas{mk_}", f"{fe:.0f}")
    for t in (0.90, 0.99):
        mac(f"SelFeas{word(str(t))}{mk_}", f"{100 * S[(S.method == m) & (S.threshold == t)].feasible.mean():.0f}")
    d = DM[DM.method == m + "_sel"]; r = DM[DM.method == m + "_selrel"]
    for nm, dd in (("", d), ("Rel", r)):
        mac(f"Sel{nm}D{mk_}", f3(dd.bayes_d_error.mean())); mac(f"Sel{nm}Imb{mk_}", f3(dd.probability_imbalance.mean()))
        mac(f"Sel{nm}Dom{mk_}", f3(dd.dominated_set_rate.mean()))
    lines.append(f"{lab} & {fe:.0f} & {d.bayes_d_error.mean():.3f} & {d.probability_imbalance.mean():.3f} & {d.dominated_set_rate.mean():.3f}"
                 f" & {r.bayes_d_error.mean():.3f} & {r.probability_imbalance.mean():.3f} & {r.dominated_set_rate.mean():.3f} \\\\")
for m, (rk, lab) in REFD.items():
    d = DM[DM.method == m]
    for c, nm in (("bayes_d_error", "D"), ("probability_imbalance", "Imb"), ("dominated_set_rate", "Dom")):
        mac(f"Ref{nm}{rk}", f3(d[c].mean()))
for m, lab in (("cx_ex", "Coordinate exchange (swap)"), ("sa_ex", "Simulated annealing (swap)"), ("ex_mopso_bestD", "EX-MOPSO, lowest-D member")):
    d = DM[DM.method == m]
    lines.append(f"{lab} & -- & {d.bayes_d_error.mean():.3f} & {d.probability_imbalance.mean():.3f} & {d.dominated_set_rate.mean():.3f} & -- & -- & -- \\\\")
(OUT / "table_selection.tex").write_text(rows_text(lines))

# feasible-in-both comparisons: EX-MOPSO vs NSGA-II imbalance
pv = x.pivot_table(index=["scenario", "seed"], columns="method", values="hold_probability_imbalance")
fv = x.pivot_table(index=["scenario", "seed"], columns="method", values="feasible")
both = (fv["ex_mopso"] == 1) & (fv["nsga2"] == 1)
mac("SelBothNsga", f"{100 * both.mean():.0f}"); mac("SelImbDiffNsga", f3((pv.loc[both, "nsga2"] - pv.loc[both, "ex_mopso"]).mean()))

# RMSE
rm = F.groupby(["method", "condition", "n", "scenario", "seed"]).rmse.mean().reset_index()
rng = np.random.default_rng(7)


def gap(method, cond, n, scen=None):
    p = rm[(rm.condition == cond) & (rm.n == n)].pivot_table(index=["scenario", "seed"], columns="method", values="rmse")
    if scen: p = p[p.index.get_level_values(0) == scen]
    r = (p[method] / p["cx_ex"] - 1).to_numpy()
    bs = [rng.choice(r, len(r)).mean() for _ in range(2000)]
    return 100 * r.mean(), 100 * np.percentile(bs, 2.5), 100 * np.percentile(bs, 97.5), p
lines = []
ALLM = [(m + "_sel", lab) for m, (_, lab) in SEL.items()] + [(m + "_selrel", lab + ", archive-relative") for m, (_, lab) in SEL.items()] + \
       [("ex_mopso_bestD", "EX-MOPSO, lowest-D member"), ("sa_ex", "Simulated annealing (swap)"), ("cx_unstructured", "Coordinate exchange (cells)"),
        ("near_orthogonal", "Near-orthogonal"), ("random", "Random"), ("cx_ex", "Coordinate exchange (swap)")]
KEY = {**{m + "_sel": SEL[m][0] for m in SEL}, **{m + "_selrel": SEL[m][0] + "Rel" for m in SEL}, "ex_mopso_bestD": "ExMopsoBestD",
       "sa_ex": "Sa", "cx_unstructured": "CxCell", "near_orthogonal": "NearOrth", "random": "Random", "cx_ex": "Cx"}
for m, lab in ALLM:
    cells = []
    for cond in ("matched", "shifted", "heterogeneous"):
        p = rm[(rm.condition == cond) & (rm.n == 300) & (rm.method == m)].rmse.mean()
        mac(f"Rmse{cond.capitalize()}{KEY[m]}", f"{p:.4f}")
        g_, lo, hi, _ = gap(m, cond, 300)
        mac(f"Gap{cond.capitalize()}{KEY[m]}", f"{g_:.1f}"); mac(f"GapLo{cond.capitalize()}{KEY[m]}", f"{lo:.1f}"); mac(f"GapHi{cond.capitalize()}{KEY[m]}", f"{hi:.1f}")
        cells.append(f"{p:.4f} ({g_:+.1f}\\%)".replace("-", "$-$") if m != "cx_ex" else f"{p:.4f}")
    lines.append(f"{lab} & " + " & ".join(cells) + r"\\")
(OUT / "table_rmse300.tex").write_text(rows_text(lines))
# heterogeneous at N=100/500 for the headline, matched at 100/500
for m in ("ex_mopso_sel", "nsga2_sel", "vsrls_sel", "ex_mopso_selrel"):
    for cond in ("matched", "heterogeneous"):
        for n in (100, 500):
            g_, lo, hi, _ = gap(m, cond, n)
            mac(f"Gap{cond.capitalize()}{word(str(n))}{KEY[m]}", f"{g_:.1f}")
# per scenario matched N=300 gap for the primary methods
lines = []
for sn, sk in SCEN.items():
    cells = []
    for m in ("ex_mopso_sel", "nsga2_sel", "vsrls_sel", "ex_mopso_selrel"):
        g_, lo, hi, _ = gap(m, "matched", 300, sn); mac(f"GapScen{sk}{KEY[m]}", f"{g_:.1f}")
        cells.append(f"{g_:+.1f} [{lo:+.1f}, {hi:+.1f}]".replace("-", "$-$"))
    lines.append(f"{SCEN_LABEL[sk]} & " + " & ".join(cells) + r"\\")
(OUT / "table_gap_scenario.tex").write_text(rows_text(lines))
# EX-MOPSO sel vs NSGA-II sel RMSE paired
_, _, _, p = gap("ex_mopso_sel", "matched", 300)
dd = (p["ex_mopso_sel"] - p["nsga2_sel"]); mac("RmseDiffExNsga", f"{abs(dd.mean()):.4f}")

# cost-of-balance curve: probability imbalance against RMSE gap to swap coordinate exchange (matched, N=300)
fig, ax = plt.subplots(figsize=(5.6, 3.6))
pts = [("cx_ex", "CX (swap)", "#444444", "*"), ("cx_unstructured", "CX (cells)", "#444444", "x"), ("sa_ex", "SA (swap)", "#999999", "D"),
       ("ex_mopso_bestD", "EX-MOPSO lowest-D", "#1b6ca8", "P")]
for m, lab, c, k in pts:
    g_ = 0.0 if m == "cx_ex" else gap(m, "matched", 300)[0]
    ax.scatter(DM[DM.method == m].probability_imbalance.mean(), g_, c=c, marker=k, s=40, label=lab)
cmap = {"ex_mopso": "#1b6ca8", "nsga2": "#d9822b", "vsrls": "#3a9d5d", "moead": "#8c564b"}
for m, c in cmap.items():
    for suf, fill, lab in (("_sel", c, "common reference"), ("_selrel", "none", "archive-relative")):
        d_ = DM[DM.method == m + suf]
        ax.scatter(d_.probability_imbalance.mean(), gap(m + suf, "matched", 300)[0], marker="o", s=42, facecolors=fill, edgecolors=c,
                   label=f"{SEL[m][1]}, {lab}" if m in ("ex_mopso",) else None)
for m, c in cmap.items():
    ax.annotate(SEL[m][1].split(" (")[0], (DM[DM.method == m + "_sel"].probability_imbalance.mean(), gap(m + "_sel", "matched", 300)[0]), fontsize=6, xytext=(3, 3), textcoords="offset points")
ax.set_xlabel("Mean probability imbalance (holdout)"); ax.set_ylabel("RMSE vs swap CX (%), matched, $N=300$")
ax.invert_xaxis(); ax.legend(fontsize=6, frameon=False); ax.tick_params(labelsize=7); fig.tight_layout()
fig.savefig(OUT / "fig_cost_curve.pdf"); plt.close(fig)
# compact ablation table (all numbers from the earlier 30-seed ablation run)
A = pd.read_csv("../manuscript/generated/ex/table_ablation.csv")
VL = {"full": "Full", "no-bayes": "Local D axis", "no-guidance": "No guidance", "no-incremental": "No incremental",
      "no-structure": "No structure"}
SL = {"urban_commute": "Urban", "intercity_travel": "Intercity", "freight_transport": "Freight", "last_mile_delivery": "Last-mile"}
lines = []
for r in A.sort_values(['scenario', 'profile'], key=lambda c: c.map({'urban_commute': 0, 'intercity_travel': 1, 'freight_transport': 2, 'last_mile_delivery': 3}) if c.name == 'scenario' else c, kind='stable').itertuples():
    ind = f"{r.hv_median:.3f} (HV)" if r.primary_indicator == "hv" else f"{r.igd_plus_median:.3f} (IGD+)"
    p = "--" if r.variant == "full" else pfmt(float(r.p_vs_full_holm)).replace("=", "")
    lines.append(f"{SL[r.scenario]} & {r.profile} & {VL.get(r.variant, r.variant)} & {ind} & {r.holdout_best_d_median:.3f} & "
                 f"{r.level_imbalance_median:.3f} & {r.runtime_ratio_to_full:.2f} & {p} \\\\")
(OUT / "table_ablation_compact.tex").write_text(rows_text(lines))
(OUT / "fresh_macros.tex").write_text("\n".join(macros) + "\n")
print(len(macros), "macros")
