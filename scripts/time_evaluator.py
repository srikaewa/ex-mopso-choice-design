"""Time DesignEvaluator.evaluate_all (full recompute) and, with --incremental, swap evaluations."""
from __future__ import annotations

import argparse
from time import perf_counter

import numpy as np

from td_mopso_revised.core import ModelSpec, get_scenarios, make_synthetic_prior
from td_mopso_revised.objectives import DesignEvaluator


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--incremental", action="store_true")
    args = ap.parse_args()
    model = ModelSpec()
    for name, scenario in get_scenarios().items():
        prior = make_synthetic_prior(scenario, model)
        ev = DesignEvaluator(scenario, model, prior, bayes_draws=16)
        rng = np.random.default_rng(1)
        designs = [scenario.random_design(rng) for _ in range(args.n)]
        t0 = perf_counter()
        for d in designs:
            ev.evaluate_all(d)
        full = (perf_counter() - t0) / args.n
        line = f"{name}: full evaluate_all {full * 1e3:.3f} ms/call"
        if args.incremental:
            from td_mopso_revised.incremental import IncrementalEvaluator
            from td_mopso_revised.structured import balanced_design, propose_swap
            inc = IncrementalEvaluator(ev)
            state = inc.state(balanced_design(scenario, rng))
            moves = []
            for _ in range(args.n):
                m = propose_swap(state.design, scenario, rng)
                if m is not None:
                    moves.append(m)
            t0 = perf_counter()
            for m in moves:
                inc.swap_state(state, *m).metrics(["bayes_d_error", "probability_imbalance"])
            sw = (perf_counter() - t0) / max(1, len(moves))
            line += f"; swap_state {sw * 1e3:.3f} ms/call; speedup {full / sw:.1f}x"
        print(line)


if __name__ == "__main__":
    main()
