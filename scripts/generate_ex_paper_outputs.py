"""Regenerate every table, figure and number macro for the EX-MOPSO paper from raw results."""
import argparse
from pathlib import Path

from td_mopso_revised.ex_reporting import generate_ex_outputs

ap = argparse.ArgumentParser()
ap.add_argument("--main", type=Path, default=Path("results/ex_final"))
ap.add_argument("--downstream", type=Path, default=Path("results/ex_final/downstream"))
ap.add_argument("--out", type=Path, default=Path("../manuscript/generated/ex"))
a = ap.parse_args()
generate_ex_outputs(a.main, a.downstream, a.out)
print("wrote", a.out)
