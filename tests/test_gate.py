from td_mopso_revised.gate import GateResult, evaluate_gate


def _sc(ex_d=1.0, cx_d=1.0, ex_hv=1.0, n_hv=0.9, m_hv=0.9):
    return {"ex_bayes_d": ex_d, "cx_bayes_d": cx_d, "ex_hv": ex_hv, "nsga2_hv": n_hv, "moead_hv": m_hv}


def test_all_scenarios_pass():
    r = evaluate_gate({k: _sc() for k in "abcd"})
    assert isinstance(r, GateResult)
    assert r.passed and r.scenarios_passed == 4 and all(r.detail.values())


def test_two_of_four_fails():
    s = {"a": _sc(), "b": _sc(), "c": _sc(ex_d=1.2), "d": _sc(ex_hv=0.5)}
    r = evaluate_gate(s)
    assert not r.passed and r.scenarios_passed == 2
    assert r.detail == {"a": True, "b": True, "c": False, "d": False}


def test_three_of_four_passes():
    s = {"a": _sc(), "b": _sc(), "c": _sc(), "d": _sc(ex_d=2.0)}
    assert evaluate_gate(s).passed


def test_five_percent_boundary_passes():
    assert evaluate_gate({"a": _sc(ex_d=1.05, cx_d=1.0)} | {k: _sc() for k in "bcd"}).detail["a"]
    assert not evaluate_gate({"a": _sc(ex_d=1.0501, cx_d=1.0)} | {k: _sc() for k in "bcd"}).detail["a"]


def test_hv_tie_with_better_competitor_passes():
    r = evaluate_gate({"a": _sc(ex_hv=0.9, n_hv=0.9, m_hv=0.8)} | {k: _sc() for k in "bcd"})
    assert r.detail["a"]
    assert not evaluate_gate({"a": _sc(ex_hv=0.89, n_hv=0.9)} | {k: _sc() for k in "bcd"}).detail["a"]
