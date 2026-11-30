from __future__ import annotations

from dataclasses import dataclass, asdict
from time import perf_counter
from typing import Callable, Sequence
import numpy as np

from .core import Array, Scenario
from .objectives import DesignEvaluator, ObjectiveProfile
from .metrics import (Bounds, dominates, nondominated_indices, fast_nondominated_sort,
                      crowding_distance, hv_contributions_2d, hypervolume_2d)
from .repair import repair_design, RepairStats
from .incremental import IncrementalEvaluator, EvalState, FullEvaluator, FullState
from .structured import balanced_design, propose_swap, swap_is_valid


@dataclass
class AlgorithmConfig:
    population: int = 24
    iterations: int = 40
    archive_size: int = 60
    cp: float = 0.40
    cg: float = 0.40
    mutation_start: float = 0.20
    mutation_end: float = 0.03
    tournament_size: int = 2
    epsilon: float = 0.0
    repair_strategy: str = "deterministic"
    n_candidates: int = 1
    memory_mode: str = "legacy"
    memory_restart: float = 0.0
    archive_policy: str = "td-d"
    follow_prob: float = 0.95
    use_incremental: bool = True
    structured: bool = True
    guided: bool = True
    bayes_axis: bool = True
    # swap-space baselines (ex_baselines.py); defaults reproduce the original runs
    max_swaps: int = 3
    vs_qmax: int = 0
    cross_prob: float = 0.9
    col_prob: float = 0.5
    mut_prob: float = 0.3

    @property
    def budget(self) -> int:
        return self.population * (self.iterations + 1)


@dataclass
class Solution:
    design: Array
    raw: Array
    norm: Array
    hash: str


@dataclass
class RunResult:
    algorithm: str
    seed: int
    profile: str
    runtime: float
    evaluations: int
    archive_designs: list[Array]
    archive_raw: Array
    convergence: list[dict[str, float]]
    repair_counts: dict[str, int]
    config: dict[str, object]


def _weights(n: int, m: int, rng: np.random.Generator) -> Array:
    if m == 2:
        a = np.linspace(0.001, 0.999, n)
        return np.column_stack([a, 1 - a])
    W = rng.dirichlet(np.ones(m), size=n)
    for k in range(min(m, n)):
        W[k] = 0; W[k, k] = 1
    return W


def _dedup_nondominated(designs: Sequence[Array], F: Array, scenario: Scenario) -> tuple[list[Array], Array]:
    unique: dict[str, tuple[Array, Array]] = {}
    for d, f in zip(designs, F):
        h = scenario.design_hash(d)
        if h not in unique or np.sum(f) < np.sum(unique[h][1]):
            unique[h] = (d.copy(), f.copy())
    ds = [v[0] for v in unique.values()]
    FF = np.asarray([v[1] for v in unique.values()])
    idx = nondominated_indices(FF)
    return [ds[i] for i in idx], FF[idx]


def _epsilon_filter(designs: list[Array], Fnorm: Array, epsilon: float) -> tuple[list[Array], Array]:
    if epsilon <= 0 or len(Fnorm) == 0:
        return designs, Fnorm
    boxes: dict[tuple[int, ...], int] = {}
    for i, f in enumerate(Fnorm):
        b = tuple(np.floor(f / epsilon).astype(int).tolist())
        if b not in boxes or np.sum(f) < np.sum(Fnorm[boxes[b]]):
            boxes[b] = i
    idx = sorted(boxes.values())
    return [designs[i] for i in idx], Fnorm[idx]


def _prune(designs: list[Array], Fraw: Array, bounds: Bounds, max_size: int, policy: str,
           weights: Array | None = None) -> tuple[list[Array], Array]:
    if len(designs) <= max_size:
        return designs, Fraw
    Fn = bounds.normalize(Fraw)
    if policy in ("td-p", "nsga2"):
        cd = crowding_distance(Fn)
        idx = np.argsort(-cd, kind="mergesort")[:max_size]
    elif policy in ("td-hv",):
        idx_all = list(range(len(designs)))
        Fwork = Fn.copy()
        while len(idx_all) > max_size:
            c = hv_contributions_2d(Fwork, np.full(Fwork.shape[1], 1.1))
            rm = int(np.argmin(c))
            idx_all.pop(rm)
            Fwork = np.delete(Fwork, rm, axis=0)
        idx = np.asarray(idx_all)
    else:  # decomposition coverage
        if weights is None:
            raise ValueError("weights required")
        ideal = np.min(Fn, axis=0)
        chosen: list[int] = []
        for w in weights:
            scalar = np.max(np.maximum(w, 1e-6) * np.abs(Fn - ideal), axis=1)
            for i in np.argsort(scalar):
                if int(i) not in chosen:
                    chosen.append(int(i)); break
            if len(chosen) >= max_size:
                break
        if len(chosen) < max_size:
            cd = crowding_distance(Fn)
            for i in np.argsort(-cd):
                if int(i) not in chosen:
                    chosen.append(int(i))
                if len(chosen) >= max_size:
                    break
        idx = np.asarray(chosen[:max_size])
    return [designs[int(i)] for i in idx], Fraw[idx]


def _archive_update(old_d: list[Array], old_f: Array, new_d: list[Array], new_f: Array,
                    scenario: Scenario, bounds: Bounds, config: AlgorithmConfig, policy: str,
                    weights: Array | None) -> tuple[list[Array], Array]:
    if len(old_d):
        ds = old_d + new_d
        F = np.vstack([old_f, new_f])
    else:
        ds, F = list(new_d), new_f.copy()
    ds, F = _dedup_nondominated(ds, F, scenario)
    if config.epsilon > 0:
        Fn = bounds.normalize(F)
        ds, Fn = _epsilon_filter(ds, Fn, config.epsilon)
        # recover raw rows by hash from prefilter
        raw_map = {scenario.design_hash(d): f for d, f in zip(new_d + old_d, np.vstack([new_f, old_f]) if len(old_d) else new_f)}
        F = np.asarray([raw_map[scenario.design_hash(d)] for d in ds])
    return _prune(ds, F, bounds, config.archive_size, policy, weights)


def _leader_index(Fn: Array, policy: str, rng: np.random.Generator, tournament: int,
                  weight: Array | None = None) -> int:
    if len(Fn) == 1:
        return 0
    cand = rng.choice(len(Fn), size=min(tournament, len(Fn)), replace=False)
    if policy == "td-p":
        cd = crowding_distance(Fn)
        return int(cand[np.argmax(cd[cand])])
    if policy == "td-hv":
        c = hv_contributions_2d(Fn, np.full(Fn.shape[1], 1.1))
        return int(cand[np.argmax(c[cand])])
    ideal = np.min(Fn, axis=0)
    g = np.max(np.maximum(weight, 1e-6) * np.abs(Fn[cand] - ideal), axis=1)
    return int(cand[np.argmin(g)])


def _pbest_update(old_d: Array, old_f: Array, new_d: Array, new_f: Array, bounds: Bounds,
                  policy: str, weight: Array | None) -> tuple[Array, Array]:
    if dominates(new_f, old_f):
        return new_d.copy(), new_f.copy()
    if dominates(old_f, new_f):
        return old_d, old_f
    oldn = bounds.normalize(old_f[None, :])[0]
    newn = bounds.normalize(new_f[None, :])[0]
    if policy == "td-d":
        ideal = np.minimum(oldn, newn)
        go = np.max(np.maximum(weight, 1e-6) * np.abs(oldn - ideal))
        gn = np.max(np.maximum(weight, 1e-6) * np.abs(newn - ideal))
        choose_new = gn < go
    elif policy == "td-hv":
        F = np.vstack([oldn, newn])
        c = hv_contributions_2d(F, np.full(len(oldn), 1.1))
        choose_new = c[1] > c[0] or (c[1] == c[0] and np.sum(newn) < np.sum(oldn))
    else:
        choose_new = np.sum(newn) < np.sum(oldn)
    return (new_d.copy(), new_f.copy()) if choose_new else (old_d, old_f)


def run_td_mopso(algorithm: str, scenario: Scenario, evaluator: DesignEvaluator, profile: ObjectiveProfile,
                 bounds: Bounds, config: AlgorithmConfig, seed: int) -> RunResult:
    if algorithm not in {"td-p", "td-d", "td-hv"}:
        raise ValueError(algorithm)
    rng = np.random.default_rng(seed)
    t0 = perf_counter()
    pop: list[Array] = []
    repairs = RepairStats()
    for _ in range(config.population):
        d, st = repair_design(scenario.random_design(rng), scenario, rng, config.repair_strategy)
        pop.append(d); repairs.invalid_repairs += st.invalid_repairs; repairs.duplicate_repairs += st.duplicate_repairs; repairs.unresolved_duplicates += st.unresolved_duplicates
    F = np.asarray([evaluator.vector(d, profile) for d in pop])
    pb = [d.copy() for d in pop]; pbf = F.copy()
    W = _weights(config.population, len(profile.objectives), rng)
    archive_d, archive_f = _archive_update([], np.empty((0, len(profile.objectives))), pop, F, scenario, bounds, config, algorithm, W)
    convergence: list[dict[str, float]] = []

    for it in range(config.iterations + 1):
        Fn = bounds.normalize(archive_f)
        convergence.append({
            "iteration": float(it),
            "evaluations": float(config.population * (it + 1)),
            "archive_size": float(len(archive_d)),
            "hypervolume": hypervolume_2d(Fn, np.full(len(profile.objectives), 1.1)),
            "best_primary": float(np.min(archive_f[:, 0])),
        })
        if it == config.iterations:
            break
        mu = config.mutation_start + (config.mutation_end - config.mutation_start) * ((it + 1) / config.iterations)
        frozen_d = [d.copy() for d in archive_d]
        frozen_fn = bounds.normalize(archive_f)
        new_pop: list[Array] = []
        new_F: list[Array] = []
        for i, current in enumerate(pop):
            leader = frozen_d[_leader_index(frozen_fn, algorithm, rng, config.tournament_size, W[i])]
            u = rng.random(scenario.shape)
            proposal = current.copy()
            proposal[u < config.cp] = pb[i][u < config.cp]
            mask_g = (u >= config.cp) & (u < config.cp + config.cg)
            proposal[mask_g] = leader[mask_g]
            mut = rng.random(scenario.shape) < mu
            for j in range(scenario.n_modes):
                for k in range(scenario.n_attributes):
                    idx = np.flatnonzero(mut[:, j, k])
                    if len(idx):
                        proposal[idx, j, k] = rng.choice(scenario.allowed_levels[j][k], size=len(idx))
            proposal, st = repair_design(proposal, scenario, rng, config.repair_strategy)
            repairs.invalid_repairs += st.invalid_repairs; repairs.duplicate_repairs += st.duplicate_repairs; repairs.unresolved_duplicates += st.unresolved_duplicates
            f = evaluator.vector(proposal, profile)
            pb[i], pbf[i] = _pbest_update(pb[i], pbf[i], proposal, f, bounds, algorithm, W[i])
            new_pop.append(proposal); new_F.append(f)
        pop = new_pop; F = np.asarray(new_F)
        archive_d, archive_f = _archive_update(archive_d, archive_f, pop, F, scenario, bounds, config, algorithm, W)

    return RunResult(algorithm, seed, profile.name, perf_counter() - t0, config.budget,
                     archive_d, archive_f, convergence, asdict(repairs), asdict(config))



def run_td_mopso_ls(scenario: Scenario, evaluator: DesignEvaluator, profile: ObjectiveProfile,
                    bounds: Bounds, config: AlgorithmConfig, seed: int) -> RunResult:
    """Decomposition-guided TD-MOPSO with a budget-matched variable-step archive search.

    With the default population of 24, 32 cycles, and six archive-local proposals per
    cycle, the total is 24 + 32*(24+6) = 984 evaluations, exactly matching the
    default 24*(40+1) budget used by the other algorithms.
    """
    rng=np.random.default_rng(seed); t0=perf_counter(); repairs=RepairStats()
    N=config.population; local_per_cycle=max(1,N//4)
    cycles=max(1,(config.budget-N)//(N+local_per_cycle))
    pop=[]
    for _ in range(N):
        d,st=repair_design(scenario.random_design(rng),scenario,rng,config.repair_strategy)
        pop.append(d); repairs.invalid_repairs+=st.invalid_repairs; repairs.duplicate_repairs+=st.duplicate_repairs; repairs.unresolved_duplicates+=st.unresolved_duplicates
    F=np.asarray([evaluator.vector(d,profile) for d in pop]); pb=[d.copy() for d in pop]; pbf=F.copy()
    W=_weights(N,len(profile.objectives),rng)
    archive_d,archive_f=_archive_update([],np.empty((0,len(profile.objectives))),pop,F,scenario,bounds,config,'td-d',W)
    convergence=[]; evaluations=N
    for it in range(cycles+1):
        convergence.append({'iteration':float(it),'evaluations':float(evaluations),'archive_size':float(len(archive_d)),
                            'hypervolume':hypervolume_2d(bounds.normalize(archive_f),np.full(len(profile.objectives),1.1)),
                            'best_primary':float(np.min(archive_f[:,0]))})
        if it==cycles: break
        mu=config.mutation_start+(config.mutation_end-config.mutation_start)*((it+1)/cycles)
        frozen_d=[d.copy() for d in archive_d]; frozen_fn=bounds.normalize(archive_f)
        new_pop=[]; new_F=[]
        for i,current in enumerate(pop):
            leader=frozen_d[_leader_index(frozen_fn,'td-d',rng,config.tournament_size,W[i])]
            u=rng.random(scenario.shape); proposal=current.copy()
            proposal[u<config.cp]=pb[i][u<config.cp]
            mg=(u>=config.cp)&(u<config.cp+config.cg); proposal[mg]=leader[mg]
            proposal=_mutate_design(proposal,scenario,rng,mu)
            proposal,st=repair_design(proposal,scenario,rng,config.repair_strategy)
            repairs.invalid_repairs+=st.invalid_repairs; repairs.duplicate_repairs+=st.duplicate_repairs; repairs.unresolved_duplicates+=st.unresolved_duplicates
            f=evaluator.vector(proposal,profile); evaluations+=1
            pb[i],pbf[i]=_pbest_update(pb[i],pbf[i],proposal,f,bounds,'td-d',W[i])
            new_pop.append(proposal); new_F.append(f)
        pop=new_pop; F=np.asarray(new_F)
        archive_d,archive_f=_archive_update(archive_d,archive_f,pop,F,scenario,bounds,config,'td-d',W)
        # Broad-to-local archive perturbations, inspired by VS-RLS.
        progress=it/max(1,cycles-1); qmax=max(2,int(np.ceil(np.sqrt(scenario.n_coordinates))))
        q=max(1,int(np.ceil(qmax*(1-progress))))
        local_d=[]; local_f=[]
        for _ in range(local_per_cycle):
            child=archive_d[int(rng.integers(len(archive_d)))].copy()
            coords=rng.choice(scenario.n_coordinates,size=min(q,scenario.n_coordinates),replace=False)
            for flat in coords:
                ss=int(flat)//(scenario.n_modes*scenario.n_attributes); rem=int(flat)%(scenario.n_modes*scenario.n_attributes)
                j=rem//scenario.n_attributes; k=rem%scenario.n_attributes
                allowed=scenario.allowed_levels[j][k]; choices=[x for x in allowed if x!=int(child[ss,j,k])]
                if choices: child[ss,j,k]=int(rng.choice(choices))
            child,st=repair_design(child,scenario,rng,config.repair_strategy)
            repairs.invalid_repairs+=st.invalid_repairs; repairs.duplicate_repairs+=st.duplicate_repairs; repairs.unresolved_duplicates+=st.unresolved_duplicates
            local_d.append(child); local_f.append(evaluator.vector(child,profile)); evaluations+=1
        archive_d,archive_f=_archive_update(archive_d,archive_f,local_d,np.asarray(local_f),scenario,bounds,config,'td-d',W)
    # Use any small residual budget for one-coordinate archive moves.
    while evaluations<config.budget:
        child=archive_d[int(rng.integers(len(archive_d)))].copy(); flat=int(rng.integers(scenario.n_coordinates))
        ss=flat//(scenario.n_modes*scenario.n_attributes); rem=flat%(scenario.n_modes*scenario.n_attributes); j=rem//scenario.n_attributes; k=rem%scenario.n_attributes
        choices=[x for x in scenario.allowed_levels[j][k] if x!=int(child[ss,j,k])]
        if choices: child[ss,j,k]=int(rng.choice(choices))
        child,st=repair_design(child,scenario,rng,config.repair_strategy); fc=evaluator.vector(child,profile); evaluations+=1
        archive_d,archive_f=_archive_update(archive_d,archive_f,[child],np.asarray([fc]),scenario,bounds,config,'td-d',W)
    return RunResult('td-d-ls',seed,profile.name,perf_counter()-t0,evaluations,archive_d,archive_f,convergence,asdict(repairs),asdict(config))


def _mutate_design(d: Array, scenario: Scenario, rng: np.random.Generator, rate: float) -> Array:
    x = d.copy()
    mask = rng.random(scenario.shape) < rate
    for j in range(scenario.n_modes):
        for k in range(scenario.n_attributes):
            idx = np.flatnonzero(mask[:, j, k])
            if len(idx):
                x[idx, j, k] = rng.choice(scenario.allowed_levels[j][k], size=len(idx))
    return x


def run_nsga2(scenario: Scenario, evaluator: DesignEvaluator, profile: ObjectiveProfile,
              bounds: Bounds, config: AlgorithmConfig, seed: int) -> RunResult:
    rng = np.random.default_rng(seed)
    t0 = perf_counter(); repairs = RepairStats()
    pop = [repair_design(scenario.random_design(rng), scenario, rng, config.repair_strategy)[0] for _ in range(config.population)]
    F = np.asarray([evaluator.vector(d, profile) for d in pop])
    archive_d, archive_f = _archive_update([], np.empty((0, len(profile.objectives))), pop, F, scenario, bounds, config, "nsga2", None)
    conv: list[dict[str, float]] = []
    for it in range(config.iterations + 1):
        conv.append({"iteration": float(it), "evaluations": float(config.population * (it + 1)),
                     "archive_size": float(len(archive_d)),
                     "hypervolume": hypervolume_2d(bounds.normalize(archive_f), np.full(len(profile.objectives), 1.1)),
                     "best_primary": float(np.min(archive_f[:, 0]))})
        if it == config.iterations: break
        Fn = bounds.normalize(F)
        fronts = fast_nondominated_sort(Fn)
        rank = np.full(len(pop), 999, dtype=int); crowd = np.zeros(len(pop))
        for r, front in enumerate(fronts):
            rank[front] = r; crowd[front] = crowding_distance(Fn[front])
        def tournament() -> int:
            c = rng.choice(len(pop), size=2, replace=False)
            return int(c[0] if (rank[c[0]], -crowd[c[0]]) < (rank[c[1]], -crowd[c[1]]) else c[1])
        offspring: list[Array] = []
        while len(offspring) < config.population:
            a, b = pop[tournament()], pop[tournament()]
            mask = rng.random(scenario.shape) < 0.5
            child = np.where(mask, a, b).astype(np.int16)
            child = _mutate_design(child, scenario, rng, 1.0 / scenario.n_coordinates)
            child, st = repair_design(child, scenario, rng, config.repair_strategy)
            repairs.invalid_repairs += st.invalid_repairs; repairs.duplicate_repairs += st.duplicate_repairs; repairs.unresolved_duplicates += st.unresolved_duplicates
            offspring.append(child)
        Foff = np.asarray([evaluator.vector(d, profile) for d in offspring])
        combined = pop + offspring; FC = np.vstack([F, Foff]); FCn = bounds.normalize(FC)
        next_idx: list[int] = []
        for front in fast_nondominated_sort(FCn):
            if len(next_idx) + len(front) <= config.population:
                next_idx.extend(front)
            else:
                cd = crowding_distance(FCn[front])
                need = config.population - len(next_idx)
                next_idx.extend([front[i] for i in np.argsort(-cd)[:need]])
                break
        pop = [combined[i] for i in next_idx]; F = FC[next_idx]
        archive_d, archive_f = _archive_update(archive_d, archive_f, pop, F, scenario, bounds, config, "nsga2", None)
    return RunResult("nsga2", seed, profile.name, perf_counter()-t0, config.budget, archive_d, archive_f, conv, asdict(repairs), asdict(config))


def run_moead(scenario: Scenario, evaluator: DesignEvaluator, profile: ObjectiveProfile,
              bounds: Bounds, config: AlgorithmConfig, seed: int) -> RunResult:
    rng = np.random.default_rng(seed); t0 = perf_counter(); repairs = RepairStats()
    N = config.population; W = _weights(N, len(profile.objectives), rng)
    dists = np.linalg.norm(W[:, None, :] - W[None, :, :], axis=2)
    neigh = np.argsort(dists, axis=1)[:, :min(8, N)]
    pop = [repair_design(scenario.random_design(rng), scenario, rng, config.repair_strategy)[0] for _ in range(N)]
    F = np.asarray([evaluator.vector(d, profile) for d in pop])
    archive_d, archive_f = _archive_update([], np.empty((0, len(profile.objectives))), pop, F, scenario, bounds, config, "td-d", W)
    conv: list[dict[str, float]] = []
    for it in range(config.iterations + 1):
        conv.append({"iteration": float(it), "evaluations": float(N*(it+1)), "archive_size": float(len(archive_d)),
                     "hypervolume": hypervolume_2d(bounds.normalize(archive_f), np.full(len(profile.objectives),1.1)),
                     "best_primary": float(np.min(archive_f[:,0]))})
        if it == config.iterations: break
        ideal = np.min(bounds.normalize(F), axis=0)
        for i in rng.permutation(N):
            a, b = rng.choice(neigh[i], size=2, replace=False)
            mask = rng.random(scenario.shape) < 0.5
            child = np.where(mask, pop[a], pop[b]).astype(np.int16)
            child = _mutate_design(child, scenario, rng, 1.0/scenario.n_coordinates)
            child, st = repair_design(child, scenario, rng, config.repair_strategy)
            repairs.invalid_repairs += st.invalid_repairs; repairs.duplicate_repairs += st.duplicate_repairs; repairs.unresolved_duplicates += st.unresolved_duplicates
            fc = evaluator.vector(child, profile); fcn = bounds.normalize(fc[None,:])[0]
            for q in neigh[i]:
                fqn = bounds.normalize(F[q][None,:])[0]
                gc = np.max(np.maximum(W[q],1e-6)*np.abs(fcn-ideal))
                gq = np.max(np.maximum(W[q],1e-6)*np.abs(fqn-ideal))
                if gc <= gq:
                    pop[q] = child.copy(); F[q] = fc
        archive_d, archive_f = _archive_update(archive_d, archive_f, pop, F, scenario, bounds, config, "td-d", W)
    return RunResult("moead", seed, profile.name, perf_counter()-t0, config.budget, archive_d, archive_f, conv, asdict(repairs), asdict(config))



def run_vsrls(scenario: Scenario, evaluator: DesignEvaluator, profile: ObjectiveProfile,
              bounds: Bounds, config: AlgorithmConfig, seed: int) -> RunResult:
    """Variable-stepsize randomized local search over a bounded nondominated archive.

    This is an intentionally lightweight combinatorial baseline: broad coordinate
    perturbations decay to one-coordinate moves over the same evaluation budget.
    """
    rng=np.random.default_rng(seed); t0=perf_counter(); repairs=RepairStats()
    d,st=repair_design(scenario.random_design(rng),scenario,rng,config.repair_strategy)
    repairs.invalid_repairs+=st.invalid_repairs; repairs.duplicate_repairs+=st.duplicate_repairs; repairs.unresolved_duplicates+=st.unresolved_duplicates
    f=evaluator.vector(d,profile)
    archive_d,archive_f=_archive_update([],np.empty((0,len(profile.objectives))),[d],np.asarray([f]),scenario,bounds,config,'nsga2',None)
    conv=[]; budget=config.budget; log_every=max(1,config.population)
    for ev in range(1,budget+1):
        if ev==1 or ev%log_every==0 or ev==budget:
            conv.append({'iteration':float((ev-1)//log_every),'evaluations':float(ev),'archive_size':float(len(archive_d)),
                         'hypervolume':hypervolume_2d(bounds.normalize(archive_f),np.full(len(profile.objectives),1.1)),
                         'best_primary':float(np.min(archive_f[:,0]))})
        if ev==budget: break
        parent=archive_d[int(rng.integers(len(archive_d)))].copy()
        progress=(ev-1)/max(1,budget-1)
        qmax=max(2,int(np.ceil(np.sqrt(scenario.n_coordinates))))
        q=max(1,int(np.ceil(qmax*(1-progress))))
        coords=rng.choice(scenario.n_coordinates,size=min(q,scenario.n_coordinates),replace=False)
        child=parent.copy()
        for flat in coords:
            ss=int(flat)//(scenario.n_modes*scenario.n_attributes); rem=int(flat)%(scenario.n_modes*scenario.n_attributes)
            j=rem//scenario.n_attributes; k=rem%scenario.n_attributes
            allowed=scenario.allowed_levels[j][k]; choices=[x for x in allowed if x!=int(child[ss,j,k])]
            if choices: child[ss,j,k]=int(rng.choice(choices))
        child,st=repair_design(child,scenario,rng,config.repair_strategy)
        repairs.invalid_repairs+=st.invalid_repairs; repairs.duplicate_repairs+=st.duplicate_repairs; repairs.unresolved_duplicates+=st.unresolved_duplicates
        fc=evaluator.vector(child,profile)
        archive_d,archive_f=_archive_update(archive_d,archive_f,[child],np.asarray([fc]),scenario,bounds,config,'nsga2',None)
    return RunResult('vsrls',seed,profile.name,perf_counter()-t0,budget,archive_d,archive_f,conv,asdict(repairs),asdict(config))

def _guided_swap(design: Array, guide: Array, scenario: Scenario, rng: np.random.Generator,
                 tries: int = 20):
    """A swap that makes one set agree with `guide` in a random column, or None."""
    S = design.shape[0]
    for _ in range(tries):
        j = int(rng.integers(scenario.n_modes)); k = int(rng.integers(scenario.n_attributes))
        mism = np.flatnonzero(design[:, j, k] != guide[:, j, k])
        if len(mism) == 0:
            continue
        s1 = int(rng.choice(mism))
        partners = np.flatnonzero(design[:, j, k] == guide[s1, j, k])
        if len(partners) == 0:
            continue
        move = (j, k, s1, int(rng.choice(partners)))
        if swap_is_valid(design, move):
            return move
    return None


def _tchebycheff(Fn: Array, ideal: Array, w: Array) -> Array:
    return np.max(np.maximum(w, 1e-6) * np.abs(Fn - ideal), axis=-1)


def run_ex_mopso(scenario: Scenario, evaluator: DesignEvaluator, profile: ObjectiveProfile,
                 bounds: Bounds, config: AlgorithmConfig, seed: int) -> RunResult:
    """Exchange-informed, structure-preserving MOPSO.

    Particles are near-balanced designs; every move is a within-column swap evaluated by an
    incremental update. Legacy mode uses index-based guidance and greedy acceptance.
    Memory modes sample cognitive/social/random proposals, move to the best evaluated
    candidate even if worse than the current state, and retain personal-best memory.
    Optional archive restarts isolate the effect of exploitation. Every evaluated design
    is offered to the archive. Each
    candidate evaluation counts as one objective evaluation; the initial population counts too.
    """
    rng = np.random.default_rng(seed); t0 = perf_counter(); policy = config.archive_policy
    names = tuple(n if config.bayes_axis or n != "bayes_d_error" else "local_d_error" for n in profile.objectives)
    m = len(names); N = config.population; K = config.n_candidates
    inc = IncrementalEvaluator(evaluator) if (config.use_incremental and config.structured) else FullEvaluator(evaluator)
    if config.structured:
        init = lambda: balanced_design(scenario, rng)
    else:
        init = lambda: repair_design(scenario.random_design(rng), scenario, rng, config.repair_strategy)[0]
    if config.memory_mode not in {"legacy", "both", "cognitive", "social", "random"}:
        raise ValueError(config.memory_mode)
    memory = config.memory_mode != "legacy"
    if memory and (not config.structured or not config.guided):
        raise ValueError("memory ablations require structured, guided search")
    counts = dict(cognitive=0, social=0, random=0)
    follow_prob = config.memory_restart if memory else (config.follow_prob if config.guided else 0.0)
    if memory and not 0 <= follow_prob <= 1:
        raise ValueError("memory_restart must be a probability")
    states: list[EvalState] = [inc.state(init()) for _ in range(N)]
    init_hash = scenario.design_hash(states[0].design)
    F = np.asarray([s.metrics(names) for s in states]); evals = N
    pb = [s.design.copy() for s in states]; pbf = F.copy()
    W = _weights(N, m, rng)
    archive_d, archive_f = _archive_update([], np.empty((0, m)), [s.design for s in states], F,
                                           scenario, bounds, config, policy, W)
    ref = np.full(m, 1.1); convergence: list[dict[str, float]] = []
    owner: dict[str, tuple[EvalState, Array]] = {scenario.design_hash(st.design): (st, F[q].copy()) for q, st in enumerate(states)}

    def log() -> None:
        convergence.append({"iteration": float(len(convergence)), "evaluations": float(evals),
                            "archive_size": float(len(archive_d)),
                            "hypervolume": hypervolume_2d(bounds.normalize(archive_f), ref) if m == 2 else float("nan"),
                            "best_primary": float(np.min(archive_f[:, 0]))})

    def step(i: int, n_cand: int, leader: Array) -> tuple[list[Array], list[Array]]:
        nonlocal evals
        cands: list[EvalState] = []; fs: list[Array] = []
        cur = states[i]
        for c in range(n_cand):
            # even-indexed candidates are guided (alternately by leader and personal best); odd ones are random swaps
            if config.structured:
                move = None
                source = "random"
                if memory:
                    u = rng.random()
                    if u < 0.4 and config.memory_mode in {"both", "cognitive"}:
                        source = "cognitive"
                        move = _guided_swap(cur.design, pb[i], scenario, rng)
                    elif 0.4 <= u < 0.8 and config.memory_mode in {"both", "social"}:
                        source = "social"
                        move = _guided_swap(cur.design, leader, scenario, rng)
                elif config.guided and c % 2 == 0:
                    move = _guided_swap(cur.design, leader if c % 4 == 0 else pb[i], scenario, rng)
                if move is None:
                    source = "random"
                    move = propose_swap(cur.design, scenario, rng)
                if move is None:
                    continue
                st = inc.swap_state(cur, *move)
                if memory:
                    counts[source] += 1
            else:
                st = inc.cell_state(cur, rng, scenario)
                if st is None:
                    continue
            evals += 1
            fc_ = st.metrics(names); owner[scenario.design_hash(st.design)] = (st, fc_)
            cands.append(st); fs.append(fc_)
        if cands:
            Fc = np.asarray(fs); Fn = bounds.normalize(np.vstack([F[i][None], Fc]))
            ideal = np.minimum(np.min(bounds.normalize(archive_f), axis=0), np.min(Fn, axis=0))
            g = _tchebycheff(Fn, ideal, W[i])
            best = int(np.argmin(g[1:]))
            if memory or g[1 + best] < g[0] or dominates(Fc[best], F[i]):
                states[i] = cands[best]; F[i] = Fc[best]
                pb[i], pbf[i] = _pbest_update(pb[i], pbf[i], cands[best].design, Fc[best], bounds, policy, W[i])
        return [s.design for s in cands], fs

    log()
    while evals + N * K <= config.budget:
        before = evals
        frozen_d = [d.copy() for d in archive_d]; frozen_fn = bounds.normalize(archive_f)
        offered_d: list[Array] = []; offered_f: list[Array] = []
        for i in range(N):
            leader = frozen_d[_leader_index(frozen_fn, policy, rng, config.tournament_size, W[i])]
            lead_entry = owner.get(scenario.design_hash(leader))
            if lead_entry is not None and rng.random() < follow_prob:
                states[i] = lead_entry[0]; F[i] = lead_entry[1]
            ds, fs = step(i, K, leader)
            offered_d += ds; offered_f += fs
        if offered_d:
            archive_d, archive_f = _archive_update(archive_d, archive_f, offered_d, np.asarray(offered_f),
                                                   scenario, bounds, config, policy, W)
        keep = {scenario.design_hash(d) for d in archive_d} | {scenario.design_hash(x.design) for x in states}
        owner = {h: v for h, v in owner.items() if h in keep}
        log()
        if evals == before:  # no valid move for any particle: stop instead of looping; evaluations < budget
            return RunResult("ex-mopso", seed, profile.name, perf_counter() - t0, evals, archive_d, archive_f,
                             convergence, asdict(RepairStats()), dict(asdict(config), init_hash=init_hash))
    # spend any residual budget on single-candidate moves
    i = 0
    while evals < config.budget:
        leader = archive_d[int(rng.integers(len(archive_d)))]
        ds, fs = step(i % N, 1, leader); i += 1
        if ds:
            archive_d, archive_f = _archive_update(archive_d, archive_f, ds, np.asarray(fs),
                                                   scenario, bounds, config, policy, W)
        elif i > 100 * N:
            break
    log()
    cfg = asdict(config); cfg["init_hash"] = init_hash
    if memory:
        cfg["guidance_counts"] = counts
    return RunResult("ex-mopso", seed, profile.name, perf_counter() - t0, evals, archive_d, archive_f,
                     convergence, asdict(RepairStats()), cfg)


def run_multiobjective(algorithm: str, scenario: Scenario, evaluator: DesignEvaluator,
                       profile: ObjectiveProfile, bounds: Bounds, config: AlgorithmConfig, seed: int) -> RunResult:
    if algorithm in {"td-p", "td-d", "td-hv"}:
        return run_td_mopso(algorithm, scenario, evaluator, profile, bounds, config, seed)
    if algorithm == "nsga2":
        return run_nsga2(scenario, evaluator, profile, bounds, config, seed)
    if algorithm == "moead":
        return run_moead(scenario, evaluator, profile, bounds, config, seed)
    if algorithm == "vsrls":
        return run_vsrls(scenario, evaluator, profile, bounds, config, seed)
    if algorithm in {"nsga2-ex", "moead-ex", "nsga2x-ex", "vsrls-ex"}:
        from . import ex_baselines as eb
        fn = {"nsga2-ex": eb.run_nsga2_ex, "moead-ex": eb.run_moead_ex,
              "nsga2x-ex": eb.run_nsga2x_ex, "vsrls-ex": eb.run_vsrls_ex}[algorithm]
        return fn(scenario, evaluator, profile, bounds, config, seed)
    if algorithm == "ex-mopso":
        return run_ex_mopso(scenario, evaluator, profile, bounds, config, seed)
    if algorithm == "td-d-ls":
        return run_td_mopso_ls(scenario, evaluator, profile, bounds, config, seed)
    raise ValueError(f"Unknown algorithm {algorithm}")
