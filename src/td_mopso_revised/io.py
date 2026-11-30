from __future__ import annotations
import json
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd
from .core import Scenario
from .algorithms import RunResult


def save_run(result: RunResult, scenario: Scenario, objective_names: tuple[str,...], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "algorithm": result.algorithm, "seed": result.seed, "profile": result.profile,
        "runtime": result.runtime, "evaluations": result.evaluations,
        "objective_names": objective_names, "config": result.config,
        "repair_counts": result.repair_counts,
    }
    (out_dir/"manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    rows=[]
    for i,(d,f) in enumerate(zip(result.archive_designs,result.archive_raw)):
        row={"solution":i,"hash":scenario.design_hash(d)}
        row.update({name:float(v) for name,v in zip(objective_names,f)})
        rows.append(row)
        np.save(out_dir/f"design_{i:03d}.npy",d)
    pd.DataFrame(rows).to_csv(out_dir/"archive.csv",index=False)
    pd.DataFrame(result.convergence).to_csv(out_dir/"convergence.csv",index=False)
