import numpy as np
import pytest
from test_ex_mopso import _setup
from td_mopso_revised.algorithms import AlgorithmConfig, run_multiobjective
from td_mopso_revised.structured import level_counts

@pytest.mark.parametrize("profile", ["EX-2", "EX-4"])
@pytest.mark.parametrize("mode", ["both", "cognitive", "social", "random"])
@pytest.mark.parametrize("restart", [0.0, 0.5])
def test_memory_exchange(profile, mode, restart):
    sc, ev, prof, bounds = _setup(profile=profile)
    cfg = AlgorithmConfig(population=8, iterations=16, memory_mode=mode, memory_restart=restart)
    r = run_multiobjective("ex-mopso", sc, ev, prof, bounds, cfg, 42)
    assert r.evaluations == cfg.budget
    counts = r.config["guidance_counts"]
    assert sum(counts.values()) == r.evaluations - cfg.population
    assert (counts["cognitive"] > 0) == (mode in ("both", "cognitive"))
    assert (counts["social"] > 0) == (mode in ("both", "social"))
    assert counts["random"] > 0
    for d, f in zip(r.archive_designs, r.archive_raw):
        assert np.allclose(ev.vector(d, prof), f)
        for v in level_counts(d, sc).values():
            assert max(v) - min(v) <= 1
        assert len({row.tobytes() for row in d}) == sc.n_sets
