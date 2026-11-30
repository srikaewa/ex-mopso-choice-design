"""EX-MOPSO benchmark runner: resumable per-job checkpoints, holdout recomputation, two budget types."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from .algorithms import AlgorithmConfig, run_multiobjective
from .core import ModelSpec, get_scenarios, make_synthetic_prior
from .experiments import environment_manifest
from .ex_baselines import coordinate_exchange_ex, simulated_annealing_ex
from .metrics import Bounds, common_bounds
from .objectives import PROFILES, DesignEvaluator
from .structured import balanced_design
from .as_model import ASLinearModel, as_prior, as_validation_matrix
from .baselines import coordinate_exchange, near_orthogonal, random_design, single_objective_ga
from .selection import select_probability_balanced_member
from .simulation import make_validation_matrix, simulate_fit
import zlib

SEARCH_DRAWS, HOLDOUT_DRAWS = 16, 256
SEARCH_SEED, HOLDOUT_SEED = 20260715, 777001
MO_ALGS = ("ex-mopso", "nsga2-ex", "moead-ex")
EXTRA_MO_ALGS = ("nsga2x-ex", "vsrls-ex")  # added after review; used only by scripts/run_fresh_test.py
SINGLE_ALGS = ("sa-ex", "cx-ex")
ALL_ALGS = MO_ALGS + SINGLE_ALGS


@dataclass(frozen=True)
class JobSpec:
    scenario: str
    profile: str
    algorithm: str
    seed: int
    population: int
    iterations: int
    budget_type: str  # "evaluations" or "wallclock"

    @property
    def job_id(self) -> str:
        return (f"{self.scenario}__{self.profile}__{self.algorithm}__{self.budget_type}"
                f"__p{self.population}i{self.iterations}__s{self.seed}")

    @property
    def budget(self) -> int:
        return self.population * (self.iterations + 1)


VARIANTS = {
    "full": {},
    "no-incremental": {"use_incremental": False},
    "no-structure": {"structured": False},
    "no-guidance": {"guided": False},
    "no-bayes": {"bayes_axis": False},
    "memory-both": {"memory_mode": "both"},
    "memory-cognitive": {"memory_mode": "cognitive"},
    "memory-social": {"memory_mode": "social"},
    "memory-random": {"memory_mode": "random"},
    "memory-both-restart": {"memory_mode": "both", "memory_restart": 0.5},
    "memory-social-restart": {"memory_mode": "social", "memory_restart": 0.5},
    **{f"memory-{mode}-r{int(p*100)}": {"memory_mode": mode, "memory_restart": p}
       for mode in ("both", "cognitive", "social", "random") for p in (0.0, 0.5, 0.95)},
    **{f"baseline-swaps-{k}": {"max_swaps": k} for k in (1, 2, 3)},
    **{f"baseline-q-{k}": {"vs_qmax": k} for k in (1, 2, 4)},
}


# Settings frozen from results/ex_tune (scripts/tune_baselines.py, seeds 201-210); population/iterations live in JobSpec.
TUNED = {
    "ex-mopso": {"follow_prob": 0.9, "n_candidates": 1},
    "nsga2-ex": {"max_swaps": 1},
    "moead-ex": {"max_swaps": 1},
    "nsga2x-ex": {"mut_prob": 0.5, "col_prob": 0.25},
    "vsrls-ex": {"vs_qmax": 1},
    "sa-ex": {"temp0": 0.01},
    "cx-ex": {},
}


def _parse_algorithm(name: str) -> tuple[str, dict]:
    """'ex-mopso|no-bayes' -> ('ex-mopso', {'bayes_axis': False}); 'x|tuned' -> frozen tuned settings."""
    base, _, variant = name.partition("|")
    if variant == "tuned":
        return base, TUNED[base]
    return base, VARIANTS[variant] if variant else {}


@lru_cache(maxsize=None)
def _setup(scenario_name: str):
    sc = get_scenarios()[scenario_name]; model = ModelSpec(); prior = make_synthetic_prior(sc, model)
    search = DesignEvaluator(sc, model, prior, bayes_draws=SEARCH_DRAWS, draw_seed=SEARCH_SEED)
    hold = DesignEvaluator(sc, model, prior, bayes_draws=HOLDOUT_DRAWS, draw_seed=HOLDOUT_SEED)
    return sc, search, hold


@lru_cache(maxsize=None)
def _bounds(scenario_name: str, profile_name: str, bayes_axis: bool = True) -> Bounds:
    sc, ev, _ = _setup(scenario_name)
    rng = np.random.default_rng(12345)
    names = tuple(n if bayes_axis or n != "bayes_d_error" else "local_d_error" for n in PROFILES[profile_name].objectives)
    F = np.array([ev.vector(balanced_design(sc, rng), names) for _ in range(500)])
    return common_bounds([F])


def _compute(spec: JobSpec) -> dict:
    sc, ev, hold = _setup(spec.scenario)
    prof = PROFILES[spec.profile]
    algorithm, flags = _parse_algorithm(spec.algorithm)
    if algorithm in MO_ALGS + EXTRA_MO_ALGS:
        cfg = AlgorithmConfig(population=spec.population, iterations=spec.iterations, **flags)
        r = run_multiobjective(algorithm, sc, ev, prof,
                               _bounds(spec.scenario, spec.profile, flags.get("bayes_axis", True)), cfg, spec.seed)
        designs, front_search, runtime, evals = r.archive_designs, r.archive_raw, r.runtime, r.evaluations
    else:
        fn = simulated_annealing_ex if algorithm == "sa-ex" else coordinate_exchange_ex
        res = fn(sc, ev, spec.seed, budget=spec.budget, **flags)
        designs = [res.design]; front_search = np.asarray([ev.vector(res.design, prof)])
        runtime, evals = res.runtime, res.evaluations
    front_hold = np.asarray([hold.vector(d, prof) for d in designs])
    best = int(np.argmin(front_search[:, 0]))
    return dict(job_id=spec.job_id, **asdict(spec), evaluations=int(evals), runtime=float(runtime),
                guidance_counts=r.config.get("guidance_counts") if algorithm in MO_ALGS + EXTRA_MO_ALGS else None,
                archive_size=len(designs), holdout_best_d=float(hold.evaluate_all(designs[best])["bayes_d_error"]),
                front_search=front_search.tolist(), front_holdout=front_hold.tolist(),
                designs=[np.asarray(d).tolist() for d in designs])


def run_job(spec: JobSpec, out: Path) -> tuple[dict, bool]:
    """Return (record, computed). An existing checkpoint is loaded, never recomputed."""
    path = out / "jobs" / f"{spec.job_id}.json"
    if path.exists():
        return json.loads(path.read_text()), False
    rec = _compute(spec)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(rec)); os.replace(tmp, path)
    return rec, True


def _run_all(specs: list[JobSpec], out: Path, workers: int) -> list[tuple[dict, bool]]:
    if workers <= 1:
        return [run_job(s, out) for s in specs]
    with ProcessPoolExecutor(workers) as pool:
        return list(pool.map(run_job, specs, [out] * len(specs), chunksize=1))


def run_ex_ablation(out: Path, seeds: int = 20, workers: int = 1, population: int = 24, iterations: int = 200,
                    profiles: tuple[str, ...] = ("EX-2", "EX-4"), scenario_names: tuple[str, ...] | None = None) -> dict:
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    names = tuple(scenario_names or get_scenarios())
    specs = [JobSpec(sn, pf, f"ex-mopso|{v}", s, population, iterations, "evaluations")
             for sn in names for pf in profiles for v in VARIANTS if not v.startswith(("memory-", "baseline-")) for s in range(1, seeds + 1)]
    res = _run_all(specs, out / "ablation", workers)
    rows = [{"variant": r["algorithm"].partition("|")[2], **{c: r[c] for c in (
        "job_id", "scenario", "profile", "seed", "population", "iterations", "evaluations", "runtime",
        "archive_size", "holdout_best_d")}} for r, _ in res]
    pd.DataFrame(rows).sort_values("job_id").to_csv(out / "ex_ablation_metrics.csv", index=False)
    return {"computed": sum(1 for _, c in res if c), "loaded": sum(1 for _, c in res if not c)}


DOWNSTREAM_METHODS = ("random", "near_orthogonal", "cx_unstructured", "cx_ex", "sa_ex", "ga",
                      "ex_mopso_sel", "nsga2_ex_sel", "moead_ex_sel", "ex_mopso_bestD")
_ALG_OF = {"ex_mopso": "ex-mopso", "nsga2_ex": "nsga2-ex", "moead_ex": "moead-ex", "cx_ex": "cx-ex", "sa_ex": "sa-ex"}


def _load_ex(ex_dir: Path, sn: str, alg: str, seed: int, population: int, iterations: int) -> dict:
    spec = JobSpec(sn, "EX-2", alg, seed, population, iterations, "evaluations")
    return json.loads((Path(ex_dir) / "jobs" / f"{spec.job_id}.json").read_text())


def _designs_for(sn: str, seed: int, ex_dir: Path, budget: int, ga_iterations: int,
                 ex_population: int, ex_iterations: int) -> dict[str, tuple[np.ndarray, float]]:
    sc, ev, hold = _setup(sn)
    out: dict[str, tuple[np.ndarray, float]] = {}
    b = random_design(sc, ev, seed); out["random"] = (b.design, b.runtime)
    b = near_orthogonal(sc, ev, seed + 1000, budget); out["near_orthogonal"] = (b.design, b.runtime)
    b = coordinate_exchange(sc, ev, seed + 2000, budget); out["cx_unstructured"] = (b.design, b.runtime)
    pop = max(2, min(24, budget // max(1, ga_iterations + 1)))
    b = single_objective_ga(sc, ev, seed + 4000, population=pop, iterations=ga_iterations); out["ga"] = (b.design, b.runtime)
    for key in ("cx_ex", "sa_ex"):
        rec = _load_ex(ex_dir, sn, _ALG_OF[key], seed, ex_population, ex_iterations)
        out[key] = (np.asarray(rec["designs"][0], dtype=np.int16), rec["runtime"])
    for key in ("ex_mopso", "nsga2_ex", "moead_ex"):
        rec = _load_ex(ex_dir, sn, _ALG_OF[key], seed, ex_population, ex_iterations)
        designs = [np.asarray(d, dtype=np.int16) for d in rec["designs"]]
        # selection uses the search draws only; holdout draws are reserved for reporting
        metrics = [ev.evaluate_all(d) for d in designs]
        bench = min(m["bayes_d_error"] for m in metrics)  # archive-relative reference, not a global optimum
        sel = select_probability_balanced_member(designs, metrics, sc, bench, 0.95)
        out[f"{key}_sel"] = (designs[sel.index], rec["runtime"])
        if key == "ex_mopso":
            out["ex_mopso_bestD"] = (designs[int(np.argmin([m["bayes_d_error"] for m in metrics]))], rec["runtime"])
    return out


def _downstream_task(args) -> tuple[dict, bool]:
    (sn, seed, ex_dir, out, reps, ns, conditions, budget, ga_iterations, ex_population, ex_iterations) = args
    path = Path(out) / "down_jobs" / f"{sn}__s{seed}.json"
    if path.exists():
        return json.loads(path.read_text()), False
    sc, ev, hold = _setup(sn)
    gm = ModelSpec(); gp = make_synthetic_prior(sc, gm); am = ASLinearModel(); ap_ = as_prior(sc, gm, gp, am)
    vx, avx = make_validation_matrix(sc, gm, 991), as_validation_matrix(sc, am, 991)
    designs = _designs_for(sn, seed, Path(ex_dir), budget, ga_iterations, ex_population, ex_iterations)
    design_rows, fit_rows = [], []
    as_n = ns[len(ns) // 2]; as_conditions = [c for c in conditions if c in ("matched", "shifted")]
    for method in DOWNSTREAM_METHODS:
        d, runtime = designs[method]
        design_rows.append(dict(scenario=sn, method=method, design_seed=seed, runtime=float(runtime),
                                **{k: float(v) for k, v in hold.evaluate_all(d).items()}))
        plan = [("generic", c, n) for c in conditions for n in ns] + [("as_linear", c, as_n) for c in as_conditions]
        for robustness, cond, n in plan:
            model, prior, val = (gm, gp, vx) if robustness == "generic" else (am, ap_, avx)
            for rep in range(reps):
                rs = zlib.crc32(f"{sn}|{method}|{seed}|{robustness}|{cond}|{n}|{rep}".encode()) % (2**31)
                r = simulate_fit(d, sc, model, prior, n, cond, rs, val)
                fit_rows.append(dict(scenario=sn, method=method, design_seed=seed, robustness=robustness,
                                     condition=cond, n=n, rep=rep, **r))
    rec = dict(design_rows=design_rows, fit_rows=fit_rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp"); tmp.write_text(json.dumps(rec)); os.replace(tmp, path)
    return rec, True


def run_ex_downstream(out: Path, ex_dir: Path, design_seeds: int = 30, reps: int = 10,
                      ns: tuple[int, ...] = (100, 300, 500), conditions: tuple[str, ...] = ("matched", "shifted", "heterogeneous"),
                      workers: int = 1, scenario_names: tuple[str, ...] | None = None, budget: int = 4824,
                      ga_iterations: int = 200, ex_population: int = 24, ex_iterations: int = 200) -> dict:
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    names = tuple(scenario_names or get_scenarios())
    args = [(sn, s, str(ex_dir), str(out), reps, ns, conditions, budget, ga_iterations, ex_population, ex_iterations)
            for sn in names for s in range(1, design_seeds + 1)]
    if workers <= 1:
        res = [_downstream_task(a) for a in args]
    else:
        with ProcessPoolExecutor(workers) as pool:
            res = list(pool.map(_downstream_task, args, chunksize=1))
    pd.DataFrame([r for rec, _ in res for r in rec["design_rows"]]).to_csv(out / "ex_downstream_design_metrics.csv", index=False)
    pd.DataFrame([r for rec, _ in res for r in rec["fit_rows"]]).to_csv(out / "ex_downstream_fits.csv", index=False)
    return {"computed": sum(1 for _, c in res if c), "loaded": sum(1 for _, c in res if not c)}


def _git_state() -> dict:
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], text=True, stderr=subprocess.DEVNULL).strip())
    except Exception:
        commit, dirty = "unknown", None
    return {"commit": commit, "dirty": dirty}


def run_ex_main(out: Path, seeds: int = 20, workers: int = 1, population: int = 24, iterations: int = 200,
                profiles: tuple[str, ...] = ("EX-2", "EX-4"), scenario_names: tuple[str, ...] | None = None) -> dict:
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    names = tuple(scenario_names or get_scenarios())
    t0 = perf_counter()
    base = [JobSpec(sn, pf, alg, s, population, iterations, "evaluations")
            for sn in names for pf in profiles for alg in ALL_ALGS for s in range(1, seeds + 1)]
    results = _run_all(base, out, workers)
    records = {r[0]["job_id"]: r[0] for r in results}
    computed = sum(1 for _, c in results if c); loaded = len(results) - computed
    # equal wall-clock: scale each baseline's budget by median EX-MOPSO runtime / its own median runtime
    df0 = pd.DataFrame([{k: v for k, v in r.items() if k in ("scenario", "profile", "algorithm", "runtime")}
                        for r in records.values()])
    med = df0.groupby(["scenario", "profile", "algorithm"]).runtime.median()
    wall: list[JobSpec] = []
    for sn in names:
        for pf in profiles:
            t_ex = med[(sn, pf, "ex-mopso")]
            for alg in ALL_ALGS:
                if alg == "ex-mopso":
                    continue
                ratio = float(t_ex / med[(sn, pf, alg)])
                its = max(1, int(round(iterations * ratio))) if alg in MO_ALGS else \
                    max(1, int(round((population * (iterations + 1) * ratio) / population)) - 1)
                wall += [JobSpec(sn, pf, alg, s, population, its, "wallclock") for s in range(1, seeds + 1)]
    wres = _run_all(wall, out, workers)
    computed += sum(1 for _, c in wres if c); loaded += sum(1 for _, c in wres if not c)
    for r, _ in wres:
        records[r["job_id"]] = r
    for sn in names:  # EX-MOPSO is the wall-clock reference: reuse its evaluation-budget records
        for pf in profiles:
            for s in range(1, seeds + 1):
                src = records[JobSpec(sn, pf, "ex-mopso", s, population, iterations, "evaluations").job_id]
                dup = dict(src, budget_type="wallclock",
                           job_id=JobSpec(sn, pf, "ex-mopso", s, population, iterations, "wallclock").job_id)
                records[dup["job_id"]] = dup
    cols = ["job_id", "scenario", "profile", "algorithm", "seed", "budget_type", "population", "iterations",
            "evaluations", "runtime", "archive_size", "holdout_best_d"]
    pd.DataFrame([{c: r[c] for c in cols} for r in records.values()]).sort_values("job_id").to_csv(
        out / "ex_main_metrics.csv", index=False)
    (out / "environment.json").write_text(json.dumps(environment_manifest(), indent=2, default=str))
    (out / "run_manifest.json").write_text(json.dumps(dict(
        git=_git_state(), seeds=seeds, population=population, iterations=iterations, profiles=list(profiles),
        scenarios=list(names), algorithms=list(ALL_ALGS), search_draws=SEARCH_DRAWS, holdout_draws=HOLDOUT_DRAWS,
        search_seed=SEARCH_SEED, holdout_seed=HOLDOUT_SEED, jobs=len(records), wall_seconds=perf_counter() - t0), indent=2))
    return {"computed": computed, "loaded": loaded}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sp = sub.add_parser("ex-main")
    sp.add_argument("--out", type=Path, default=Path("results/ex_final"))
    sp.add_argument("--seeds", type=int, default=20)
    sp.add_argument("--workers", type=int, default=1)
    sp.add_argument("--population", type=int, default=24)
    sp.add_argument("--iterations", type=int, default=200)
    sp2 = sub.add_parser("ex-ablation")
    for arg, kw in (("--out", dict(type=Path, default=Path("results/ex_final"))), ("--seeds", dict(type=int, default=20)),
                    ("--workers", dict(type=int, default=1)), ("--population", dict(type=int, default=24)),
                    ("--iterations", dict(type=int, default=200))):
        sp2.add_argument(arg, **kw)
    sp3 = sub.add_parser("ex-downstream")
    for arg, kw in (("--out", dict(type=Path, default=Path("results/ex_final/downstream"))),
                    ("--ex-dir", dict(type=Path, default=Path("results/ex_final"))),
                    ("--seeds", dict(type=int, default=30)), ("--reps", dict(type=int, default=10)),
                    ("--workers", dict(type=int, default=1))):
        sp3.add_argument(arg, **kw)
    a = ap.parse_args(argv)
    if a.cmd == "ex-downstream":
        print(run_ex_downstream(a.out, a.ex_dir, a.seeds, a.reps, workers=a.workers))
    elif a.cmd == "ex-main":
        print(run_ex_main(a.out, a.seeds, a.workers, a.population, a.iterations))
    elif a.cmd == "ex-ablation":
        print(run_ex_ablation(a.out, a.seeds, a.workers, a.population, a.iterations))


if __name__ == "__main__":
    main()
