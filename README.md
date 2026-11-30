# EX-MOPSO: experimental design for transportation mode choice

Research code accompanying the Journal of Choice Modelling manuscript:

**Pareto-based Multi-Objective Particle Swarm Optimization for Transportation Mode Choice Experimental Designs**

Authors: Arthit Srikaew, Nattaporn Charoentham, Sutthipong Meeyai, and Chatchawan Simalorit (2026).

This repository contains the **Python source code, experiment and analysis scripts, regression tests, and selected aggregate numerical results** for exchange-guided multi-objective search for labelled discrete-choice designs. All experiments are synthetic; **no respondent data were collected**.

## Contents

- `src/td_mopso_revised/`: MNL choice-design evaluators, balanced design operators, incremental Fisher-information updates, EX-MOPSO, NSGA-II, MOEA/D, local-search baselines, simulation and reporting.
- `scripts/`: runners for pilot, tuning, fresh-seed comparisons, factorial mechanism studies, downstream estimation, prior sensitivity and output generation.
- `tests/`: numerical and algorithm regression tests.
- `selected_results/`: six small, saved result/parameter tables, including the frozen method settings, tuning summaries, matched-feasibility comparison, and prior-robustness summary.

## Install and test

Python 3.11+ is required. From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e . pytest
python -m pytest -q
```

Experiment runner help:

```bash
python -m td_mopso_revised.ex_experiments --help
```

Experiment scripts were used with CPU parallelism and single-threaded BLAS, e.g.:

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python scripts/run_fresh_test.py
```

**Resource warning:** The full experiments involve thousands of optimisation runs and simulated model fits; the example above is not a lightweight smoke test. It creates output beneath `results/` (Git-ignored). It is provided as an executable entry point, not as a promise that publication figures can be regenerated quickly on a laptop.

## Reporting and reproducibility limits

The `selected_results/` folder is a **small evidence snapshot**, not the full dataset or complete execution archive. Raw per-job checkpoints, all simulated MNL fits, and large design archives are deliberately excluded. The reporting scripts reference the full research workspace layout and may require these regenerated artifacts as well as manuscript-specific LaTeX files; the small CSV selection alone is **not** sufficient to regenerate every paper figure.

The original study's repository retained detailed experiment outputs. Rerunning the full experiment requires appropriate compute resources and the documented model/seeding conventions. Numerical claims should be checked against the archived full results if independently reproducing them.

Probability balance, dominance and realism are **proxies**, not empirically validated respondent outcomes.

## Citation

Srikaew, A., Charoentham, N., Meeyai, S., and Simalorit, C. (2026). *Pareto-based Multi-Objective Particle Swarm Optimization for Transportation Mode Choice Experimental Designs.* Manuscript submitted to the Journal of Choice Modelling [publication details to be updated].

## License

No redistribution or modification license is granted by this repository at present. Repository visibility provides access to inspect the source; an explicit software license requires separate confirmation from the rights holders.
