"""Deterministic selection of one downstream design from a Pareto archive."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence
import numpy as np

from .core import Array, Scenario


@dataclass(frozen=True)
class ArchiveSelection:
    index: int
    feasible: bool
    efficiency: float
    design_hash: str


def select_probability_balanced_member(
    designs: Sequence[Array], metrics: Sequence[dict[str, float]], scenario: Scenario,
    benchmark_d_error: float, threshold: float = 0.95,
) -> ArchiveSelection:
    """Select a B-PROB archive member with deterministic practical tie breaks.

    The external benchmark is intentionally supplied by the calling workflow.
    This function makes no claim that it is available before the comparator runs.
    """
    if not designs or len(designs) != len(metrics):
        raise ValueError("Archive designs and metrics must be non-empty and aligned")
    rows=[]
    for i,(design,metric) in enumerate(zip(designs,metrics)):
        d_error=float(metric['bayes_d_error'])
        efficiency=float(benchmark_d_error/d_error)
        rows.append((i, metric, efficiency, scenario.design_hash(design)))
    eligible=[row for row in rows if row[2] >= threshold]
    if eligible:
        i,metric,efficiency,digest=min(eligible,key=lambda row:(
            float(row[1]['probability_imbalance']), float(row[1]['dominated_set_rate']),
            float(row[1]['realism_penalty']), float(row[1]['bayes_d_error']), row[3]))
        return ArchiveSelection(i,True,efficiency,digest)
    i,metric,efficiency,digest=min(rows,key=lambda row:(float(row[1]['bayes_d_error']),row[3]))
    return ArchiveSelection(i,False,efficiency,digest)
