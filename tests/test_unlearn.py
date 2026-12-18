import pytest
import torch

from conftest import BAD, ROUNDS

unlearn = pytest.importorskip("fedunlearn.unlearn")


@pytest.mark.parametrize("name", sorted(unlearn.METHODS))
def test_method_contract(trained, name):
    net, vec = trained
    out, stats = unlearn.METHODS[name](net, BAD, ROUNDS)
    assert out.shape == vec.shape and torch.isfinite(out).all()
    assert {"rounds", "local_epochs", "secs"} <= set(stats)
    assert net.evaluate(out)["auc"] > 0.5


def test_rollback_is_exact(trained):
    net, _ = trained
    rt, s_rt = unlearn.METHODS["retrain"](net, BAD, ROUNDS)
    rb, s_rb = unlearn.METHODS["rollback"](net, BAD, ROUNDS)
    assert torch.equal(rt, rb)
    assert s_rb["local_epochs"] < s_rt["local_epochs"]


def test_unlearning_does_not_touch_history(trained):
    net, _ = trained
    before = {r: u.clone() for r, u in net.peer(0).updates.items()}
    for fn in unlearn.METHODS.values():
        fn(net, BAD, ROUNDS)
    assert all(torch.equal(before[r], u) for r, u in net.peer(0).updates.items())
    assert BAD in [p.id for p in net.peers if ROUNDS - 1 in p.updates]


def test_approx_cheaper_than_retrain(trained):
    net, _ = trained
    _, s_rt = unlearn.METHODS["retrain"](net, BAD, ROUNDS)
    for name in ("federaser",):
        if name in unlearn.METHODS:
            _, s = unlearn.METHODS[name](net, BAD, ROUNDS)
            assert s["local_epochs"] < s_rt["local_epochs"]
