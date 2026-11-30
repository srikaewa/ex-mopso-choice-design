"""Day-3 pilot gate from the design spec: within 5% of coordinate exchange on Bayesian D-error and
hypervolume at least that of NSGA-II and MOEA/D, in at least three scenarios."""
from __future__ import annotations

from dataclasses import dataclass

D_TOLERANCE = 1.05
MIN_SCENARIOS = 3


@dataclass
class GateResult:
    passed: bool
    scenarios_passed: int
    detail: dict[str, bool]


def evaluate_gate(per_scenario: dict[str, dict[str, float]]) -> GateResult:
    detail = {name: (v["ex_bayes_d"] <= D_TOLERANCE * v["cx_bayes_d"]
                     and v["ex_hv"] >= max(v["nsga2_hv"], v["moead_hv"]))
              for name, v in per_scenario.items()}
    n = sum(detail.values())
    return GateResult(n >= MIN_SCENARIOS, n, detail)
