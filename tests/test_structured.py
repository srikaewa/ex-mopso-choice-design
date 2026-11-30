import numpy as np
import pytest

from td_mopso_revised.core import get_scenarios
from td_mopso_revised.structured import apply_swap, balanced_design, level_counts, propose_swap

SCENARIOS = list(get_scenarios().items())


def _has_duplicates(d):
    rows = [d[s].tobytes() for s in range(d.shape[0])]
    return len(set(rows)) != len(rows)


@pytest.mark.parametrize("name,sc", SCENARIOS)
def test_balanced_counts_all_scenarios(name, sc):
    for seed in range(20):
        d = balanced_design(sc, np.random.default_rng(seed))
        assert d.shape == sc.shape
        assert not _has_duplicates(d)
        for (j, k), counts in level_counts(d, sc).items():
            assert len(counts) == len(sc.allowed_levels[j][k])
            assert sum(counts) == sc.n_sets
            assert max(counts) - min(counts) <= 1


@pytest.mark.parametrize("name,sc", SCENARIOS)
def test_swap_preserves_counts_and_no_duplicates(name, sc):
    rng = np.random.default_rng(1)
    d = balanced_design(sc, rng)
    ref = level_counts(d, sc)
    for _ in range(500):
        move = propose_swap(d, sc, rng)
        assert move is not None
        d = apply_swap(d, move)
        assert not _has_duplicates(d)
    assert level_counts(d, sc) == ref


@pytest.mark.parametrize("name,sc", SCENARIOS)
def test_swap_never_changes_other_columns(name, sc):
    rng = np.random.default_rng(2)
    d = balanced_design(sc, rng)
    for _ in range(100):
        j, k, s1, s2 = propose_swap(d, sc, rng)
        new = apply_swap(d, (j, k, s1, s2))
        diff = np.argwhere(new != d)
        assert len(diff) == 2
        assert {tuple(x) for x in diff} == {(s1, j, k), (s2, j, k)}
        assert d[s1, j, k] != d[s2, j, k]


def test_no_valid_move_returns_none():
    sc = SCENARIOS[0][1]
    d = np.zeros(sc.shape, dtype=np.int16)
    assert propose_swap(d, sc, np.random.default_rng(0), max_tries=20) is None


def test_two_level_mode_columns_stay_allowed():
    sc = get_scenarios()["urban_commute"]
    rng = np.random.default_rng(3)
    d = balanced_design(sc, rng)
    for _ in range(200):
        d = apply_swap(d, propose_swap(d, sc, rng))
    assert set(np.unique(d[:, 3, 1])) <= set(sc.allowed_levels[3][1])
    assert set(np.unique(d[:, 3, 2])) <= set(sc.allowed_levels[3][2])
