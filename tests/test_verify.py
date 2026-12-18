import pytest

from conftest import BAD, ROUNDS

verify = pytest.importorskip("fedunlearn.verify")


def test_report_against_itself(trained):
    net, vec = trained
    rep = verify.report(net, vec, vec, BAD)
    assert all(isinstance(v, float) for v in rep.values())
    gaps = [v for k, v in rep.items() if k.endswith("_gap")]
    assert gaps and all(abs(g) < 1e-9 for g in gaps)
    assert rep["param_l2"] < 1e-9 and rep["out_dist"] < 1e-9


def test_report_sees_the_bad_peer(trained):
    net, vec = trained
    ref, _ = net.train_from_scratch(ROUNDS, exclude=(BAD,), record=False)
    rep = verify.report(net, vec, ref, BAD)
    assert rep["param_l2"] > 0 and rep["out_dist"] > 0
    assert all(0 <= v <= 1 for k, v in rep.items() if k.startswith("mia") and not k.endswith("_gap"))
