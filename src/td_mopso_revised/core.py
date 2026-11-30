from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Mapping, Sequence
import hashlib
import json
import numpy as np
from scipy.stats import qmc, norm

Array = np.ndarray


@dataclass(frozen=True)
class RealismRule:
    """A transparent soft plausibility rule applied to a single alternative profile."""

    rule_id: str
    mode: int
    conditions: Mapping[int, tuple[int, ...]]
    weight: float = 1.0
    rationale: str = ""

    def violated(self, profile: Array) -> bool:
        return all(int(profile[k]) in levels for k, levels in self.conditions.items())


@dataclass(frozen=True)
class Scenario:
    name: str
    modes: tuple[str, ...]
    attributes: tuple[str, ...]
    level_labels: tuple[tuple[str, ...], ...]
    level_values: tuple[tuple[float, ...], ...]
    directions: tuple[int, ...]  # +1 means higher is better, -1 lower is better
    n_sets: int
    allowed_levels: tuple[tuple[tuple[int, ...], ...], ...]  # [mode][attribute]
    realism_rules: tuple[RealismRule, ...] = field(default_factory=tuple)

    @property
    def n_modes(self) -> int:
        return len(self.modes)

    @property
    def n_attributes(self) -> int:
        return len(self.attributes)

    @property
    def level_counts(self) -> tuple[int, ...]:
        return tuple(len(x) for x in self.level_labels)

    @property
    def shape(self) -> tuple[int, int, int]:
        return self.n_sets, self.n_modes, self.n_attributes

    @property
    def n_coordinates(self) -> int:
        return int(np.prod(self.shape))

    def random_design(self, rng: np.random.Generator) -> Array:
        d = np.empty(self.shape, dtype=np.int16)
        for j in range(self.n_modes):
            for k in range(self.n_attributes):
                vals = np.asarray(self.allowed_levels[j][k], dtype=np.int16)
                d[:, j, k] = rng.choice(vals, size=self.n_sets, replace=True)
        return d

    def decode(self, design: Array) -> list[dict[str, object]]:
        rows: list[dict[str, object]] = []
        for s in range(self.n_sets):
            for j, mode in enumerate(self.modes):
                row: dict[str, object] = {"choice_set": s + 1, "mode": mode}
                for k, attr in enumerate(self.attributes):
                    row[attr] = self.level_labels[k][int(design[s, j, k])]
                rows.append(row)
        return rows

    def design_hash(self, design: Array) -> str:
        a = np.asarray(design, dtype="<i2", order="C")
        h = hashlib.sha256()
        h.update(np.asarray(a.shape, dtype="<i4").tobytes())
        h.update(a.tobytes())
        return h.hexdigest()

    def validate(self, design: Array) -> None:
        if tuple(design.shape) != self.shape:
            raise ValueError(f"Expected design shape {self.shape}, got {design.shape}")
        for j in range(self.n_modes):
            for k in range(self.n_attributes):
                allowed = set(self.allowed_levels[j][k])
                vals = set(np.unique(design[:, j, k]).tolist())
                if not vals.issubset(allowed):
                    raise ValueError(f"Invalid levels for mode={j}, attribute={k}: {vals-allowed}")


def _effects_scores(level_count: int, sign: int, amplitude: float) -> Array:
    scores = np.linspace(amplitude, -amplitude, level_count) if sign < 0 else np.linspace(-amplitude, amplitude, level_count)
    scores = scores - scores.mean()
    return scores


@dataclass(frozen=True)
class ModelSpec:
    """Labelled MNL: J-1 alternative-specific constants plus generic effects-coded attributes."""

    reference_mode: int = 0
    include_asc: bool = True

    def parameter_names(self, scenario: Scenario) -> tuple[str, ...]:
        names: list[str] = []
        if self.include_asc:
            for j, mode in enumerate(scenario.modes):
                if j != self.reference_mode:
                    names.append(f"ASC[{mode}]")
        for k, attr in enumerate(scenario.attributes):
            for q in range(scenario.level_counts[k] - 1):
                names.append(f"{attr}[L{q}]")
        return tuple(names)

    def n_parameters(self, scenario: Scenario) -> int:
        return len(self.parameter_names(scenario))

    def design_matrix(self, design: Array, scenario: Scenario) -> Array:
        scenario.validate(design)
        S, J, _ = design.shape
        p = self.n_parameters(scenario)
        X = np.zeros((S, J, p), dtype=float)
        col = 0
        if self.include_asc:
            for j in range(J):
                if j == self.reference_mode:
                    continue
                X[:, j, col] = 1.0
                col += 1
        for k, L in enumerate(scenario.level_counts):
            levels = design[:, :, k]
            for q in range(L - 1):
                X[:, :, col] = np.where(levels == q, 1.0, np.where(levels == L - 1, -1.0, 0.0))
                col += 1
        return X

    def attribute_matrix(self, design: Array, scenario: Scenario) -> Array:
        """Flattened effects-coded attribute columns only (ASCs omitted)."""
        X = self.design_matrix(design, scenario).reshape(-1, self.n_parameters(scenario))
        n_asc = scenario.n_modes - 1 if self.include_asc else 0
        return X[:, n_asc:]


@dataclass(frozen=True)
class PriorSpec:
    mean: Array
    covariance: Array
    source: str
    name: str = "synthetic_benchmark"

    def validate(self, p: int) -> None:
        if self.mean.shape != (p,):
            raise ValueError(f"Prior mean shape {self.mean.shape}; expected {(p,)}")
        if self.covariance.shape != (p, p):
            raise ValueError(f"Prior covariance shape {self.covariance.shape}; expected {(p,p)}")
        if np.min(np.linalg.eigvalsh(self.covariance)) < -1e-10:
            raise ValueError("Prior covariance must be positive semidefinite")

    def sobol_draws(self, n: int, seed: int) -> Array:
        p = len(self.mean)
        power = int(np.ceil(np.log2(max(2, n))))
        sampler = qmc.Sobol(d=p, scramble=True, seed=seed)
        u = sampler.random_base2(power)[:n]
        z = norm.ppf(np.clip(u, 1e-10, 1 - 1e-10))
        L = np.linalg.cholesky(self.covariance + 1e-12 * np.eye(p))
        return self.mean[None, :] + z @ L.T

    def to_jsonable(self) -> dict[str, object]:
        return {
            "name": self.name,
            "source": self.source,
            "mean": self.mean.tolist(),
            "covariance": self.covariance.tolist(),
        }


def make_synthetic_prior(scenario: Scenario, model: ModelSpec) -> PriorSpec:
    """Transparent synthetic prior used for algorithm benchmarking, not claimed as empirical."""
    vals: list[float] = []
    if model.include_asc:
        asc_maps = {
            "urban_commute": [-0.15, 0.10, -0.35],
            "intercity_travel": [-0.10, 0.05, -0.25],
            "freight_transport": [0.05, -0.15, -0.45],
            "last_mile_delivery": [0.10, -0.20, -0.25],
        }
        vals.extend(asc_maps[scenario.name])
    amplitudes = {
        "urban_commute": [0.70, 0.65, 0.35, 0.45],
        "intercity_travel": [0.75, 0.70, 0.35, 0.40],
        "freight_transport": [0.70, 0.70, 0.50, 0.45],
        "last_mile_delivery": [0.65, 0.60, 0.45, 0.40],
    }[scenario.name]
    for L, sign, amp in zip(scenario.level_counts, scenario.directions, amplitudes):
        scores = _effects_scores(L, sign, amp)
        vals.extend(scores[:-1].tolist())
    mean = np.asarray(vals, dtype=float)
    sd = np.empty_like(mean)
    n_asc = scenario.n_modes - 1 if model.include_asc else 0
    sd[:n_asc] = 0.20
    sd[n_asc:] = 0.18
    cov = np.diag(sd**2)
    return PriorSpec(
        mean=mean,
        covariance=cov,
        source=("Synthetic benchmark prior: effects represent centered monotone level utilities; "
                "ASCs are small scenario-specific offsets. The prior is used only for computational comparison."),
    )


def _allowed_all(level_counts: Sequence[int], J: int) -> list[list[tuple[int, ...]]]:
    return [[tuple(range(L)) for L in level_counts] for _ in range(J)]


def get_scenarios() -> dict[str, Scenario]:
    scenarios: dict[str, Scenario] = {}

    # Urban commute
    modes = ("car", "bus", "metro", "bike")
    attrs = ("time", "cost", "comfort", "reliability")
    labels = (("20 min", "30 min", "45 min", "60 min"),
              ("$2", "$5", "$8", "$12"),
              ("low", "medium", "high"),
              ("low", "medium", "high"))
    values = ((20., 30., 45., 60.), (2., 5., 8., 12.), (0., 1., 2.), (0., 1., 2.))
    allowed = _allowed_all([4, 4, 3, 3], 4)
    allowed[3][1] = (0, 1)  # bicycle costs
    allowed[3][2] = (0, 1)  # bicycle comfort
    rules = (
        RealismRule("car_fastest_cheapest", 0, {0: (0,), 1: (0,)}, 1.0, "Fastest car at lowest cost"),
        RealismRule("bus_fast_high_cost_low_comfort", 1, {0: (0,), 1: (3,), 2: (0,)}, 1.0, "Premium price with low comfort"),
        RealismRule("metro_slowest_high_cost", 2, {0: (3,), 1: (3,)}, 1.0, "Slowest metro at highest fare"),
        RealismRule("bike_slow_high_cost", 3, {0: (3,), 1: (1,)}, 1.0, "Slow bicycle at its highest admissible cost"),
    )
    scenarios["urban_commute"] = Scenario("urban_commute", modes, attrs, labels, values, (-1, -1, +1, +1), 12,
                                           tuple(tuple(x) for x in allowed), rules)

    # Intercity
    modes = ("car", "bus", "train", "air")
    attrs = ("time", "cost", "frequency", "flexibility")
    labels = (("2 h", "3 h", "4 h", "5 h"),
              ("$30", "$50", "$80", "$120", "$180"),
              ("low", "medium", "high"),
              ("low", "medium", "high"))
    values = ((2., 3., 4., 5.), (30., 50., 80., 120., 180.), (0., 1., 2.), (0., 1., 2.))
    allowed = _allowed_all([4, 5, 3, 3], 4)
    allowed[3][1] = (2, 3, 4)
    allowed[3][2] = (1, 2)
    rules = (
        RealismRule("air_slowest_highest_cost", 3, {0: (3,), 1: (4,)}, 1.0, "Slowest air itinerary at highest cost"),
        RealismRule("bus_fastest_lowest_cost_high_flex", 1, {0: (0,), 1: (0,), 3: (2,)}, 1.0, "Unusually dominant bus bundle"),
        RealismRule("train_slowest_low_frequency", 2, {0: (3,), 2: (0,)}, 1.0, "Slow low-frequency train"),
        RealismRule("car_fastest_lowest_cost", 0, {0: (0,), 1: (0,)}, 1.0, "Fastest car at lowest generalized cost"),
    )
    scenarios["intercity_travel"] = Scenario("intercity_travel", modes, attrs, labels, values, (-1, -1, +1, +1), 16,
                                              tuple(tuple(x) for x in allowed), rules)

    # Freight
    modes = ("road", "rail", "sea", "air")
    attrs = ("time", "cost", "reliability", "capacity")
    labels = (("1 day", "3 days", "7 days"),
              ("low", "medium", "high", "very high"),
              ("low", "medium", "high"),
              ("small", "medium", "large"))
    values = ((1., 3., 7.), (0., 1., 2., 3.), (0., 1., 2.), (0., 1., 2.))
    allowed = _allowed_all([3, 4, 3, 3], 4)
    allowed[2][0] = (1, 2); allowed[2][3] = (1, 2)
    allowed[3][0] = (0, 1); allowed[3][1] = (2, 3); allowed[3][3] = (0, 1)
    rules = (
        RealismRule("air_fast_low_cost", 3, {0: (0,), 1: (2,)}, 1.0, "Fast air at lower admissible cost"),
        RealismRule("sea_slow_low_reliability", 2, {0: (2,), 2: (0,)}, 1.0, "Slow and unreliable sea service"),
        RealismRule("rail_fast_low_cost_large", 1, {0: (0,), 1: (0,), 3: (2,)}, 1.0, "Unusually dominant rail bundle"),
        RealismRule("road_slow_high_cost_small", 0, {0: (2,), 1: (3,), 3: (0,)}, 1.0, "Weak road bundle"),
    )
    scenarios["freight_transport"] = Scenario("freight_transport", modes, attrs, labels, values, (-1, -1, +1, +1), 10,
                                               tuple(tuple(x) for x in allowed), rules)

    # Last mile
    modes = ("van", "e-bike", "drone", "robot")
    attrs = ("time", "cost", "environment", "accessibility")
    labels = (("<30 min", "30-60 min", ">60 min"),
              ("$3", "$5", "$8"),
              ("low", "medium", "high"),
              ("low", "medium", "high"))
    values = ((0., 1., 2.), (3., 5., 8.), (0., 1., 2.), (0., 1., 2.))
    allowed = _allowed_all([3, 3, 3, 3], 4)
    allowed[0][2] = (1, 2)
    allowed[1][0] = (0, 1); allowed[1][1] = (0, 1); allowed[1][2] = (0, 1)
    allowed[2][0] = (0, 1); allowed[2][1] = (1, 2); allowed[2][3] = (0, 1)
    allowed[3][0] = (1, 2); allowed[3][1] = (0, 1); allowed[3][3] = (1, 2)
    rules = (
        RealismRule("drone_fast_low_cost", 2, {0: (0,), 1: (1,)}, 1.0, "Fast drone at lower admissible cost"),
        RealismRule("robot_slow_low_access", 3, {0: (2,), 3: (1,)}, 1.0, "Slow robot with limited accessibility"),
        RealismRule("van_fast_low_cost_low_impact", 0, {0: (0,), 1: (0,), 2: (1,)}, 1.0, "Unusually dominant van bundle"),
        RealismRule("ebike_slow_high_cost", 1, {0: (1,), 1: (1,)}, 1.0, "Slow e-bike at highest admissible cost"),
    )
    scenarios["last_mile_delivery"] = Scenario("last_mile_delivery", modes, attrs, labels, values, (-1, -1, -1, +1), 8,
                                                tuple(tuple(x) for x in allowed), rules)
    return scenarios


def scenario_manifest(scenario: Scenario, model: ModelSpec, prior: PriorSpec) -> dict[str, object]:
    return {
        "scenario": scenario.name,
        "modes": scenario.modes,
        "attributes": scenario.attributes,
        "level_labels": scenario.level_labels,
        "directions": scenario.directions,
        "n_sets": scenario.n_sets,
        "allowed_levels": scenario.allowed_levels,
        "realism_rules": [
            {"id": r.rule_id, "mode": scenario.modes[r.mode], "conditions": dict(r.conditions),
             "weight": r.weight, "rationale": r.rationale}
            for r in scenario.realism_rules
        ],
        "model_parameters": model.parameter_names(scenario),
        "prior": prior.to_jsonable(),
    }
