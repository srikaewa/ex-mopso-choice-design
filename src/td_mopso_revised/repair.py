from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from .core import Array, Scenario


@dataclass
class RepairStats:
    invalid_repairs: int = 0
    duplicate_repairs: int = 0
    unresolved_duplicates: int = 0


def repair_design(design: Array, scenario: Scenario, rng: np.random.Generator,
                  strategy: str = "deterministic", max_attempts: int = 40) -> tuple[Array, RepairStats]:
    d = np.asarray(design, dtype=np.int16).copy()
    stats = RepairStats()
    for j in range(scenario.n_modes):
        for k in range(scenario.n_attributes):
            allowed = np.asarray(scenario.allowed_levels[j][k], dtype=np.int16)
            for s in range(scenario.n_sets):
                if int(d[s, j, k]) not in set(allowed.tolist()):
                    d[s, j, k] = allowed[np.argmin(np.abs(allowed - d[s, j, k]))]
                    stats.invalid_repairs += 1
    if strategy == "none":
        return d, stats

    seen: set[bytes] = set()
    for s in range(scenario.n_sets):
        key = d[s].tobytes()
        if key not in seen:
            seen.add(key)
            continue
        fixed = False
        for attempt in range(max_attempts):
            if strategy == "stochastic":
                j = int(rng.integers(scenario.n_modes))
                k = int(rng.integers(scenario.n_attributes))
                allowed = scenario.allowed_levels[j][k]
                choices = [x for x in allowed if x != int(d[s, j, k])]
                if choices:
                    d[s, j, k] = int(rng.choice(choices))
            elif strategy == "regenerate":
                for j in range(scenario.n_modes):
                    for k in range(scenario.n_attributes):
                        d[s, j, k] = int(rng.choice(scenario.allowed_levels[j][k]))
            else:  # deterministic: cyclic least-change scan
                q = attempt % (scenario.n_modes * scenario.n_attributes)
                j, k = divmod(q, scenario.n_attributes)
                allowed = scenario.allowed_levels[j][k]
                current = int(d[s, j, k])
                pos = allowed.index(current) if current in allowed else 0
                d[s, j, k] = allowed[(pos + 1 + attempt // (scenario.n_modes * scenario.n_attributes)) % len(allowed)]
            key = d[s].tobytes()
            if key not in seen:
                fixed = True
                stats.duplicate_repairs += 1
                seen.add(key)
                break
        if not fixed:
            stats.unresolved_duplicates += 1
            seen.add(d[s].tobytes())
    return d, stats
