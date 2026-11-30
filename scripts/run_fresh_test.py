"""Fresh-seed confirmatory benchmark: every method at its frozen tuned setting, seeds 1001-1030, equal evaluations."""
from pathlib import Path
from td_mopso_revised.core import get_scenarios
from td_mopso_revised.ex_experiments import JobSpec, _run_all

OUT = Path("results/ex_fresh")
# (algorithm, population, iterations); evaluations = population * (iterations + 1)
CONFIGS = [("ex-mopso|tuned", 12, 401), ("ex-mopso", 24, 200), ("nsga2-ex|tuned", 12, 401),
           ("moead-ex|tuned", 48, 99), ("nsga2x-ex|tuned", 12, 401), ("vsrls-ex|tuned", 24, 200),
           ("sa-ex|tuned", 24, 200), ("cx-ex|tuned", 24, 200)]
if __name__ == "__main__":
    specs = [JobSpec(sn, pf, a, s, p, i, "evaluations") for sn in get_scenarios() for pf in ("EX-2", "EX-4")
             for a, p, i in CONFIGS for s in range(1001, 1031)]
    res = _run_all(specs, OUT, 22)
    print(len(res), sum(c for _, c in res))
