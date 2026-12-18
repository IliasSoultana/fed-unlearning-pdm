import pytest
import torch

from conftest import BAD, JOIN, ROUNDS, tiny_net

ledger = pytest.importorskip("fedunlearn.ledger")


@pytest.fixture
def logged(fed):
    net = tiny_net(fed)
    led = ledger.attach(net)
    net.train_from_scratch(ROUNDS)
    return net, led


def test_chain_ok(logged):
    net, led = logged
    assert all(l.verify()[0] for l in led.values())
    assert ledger.heads_agree(led)
    assert led[0].rollback_point(BAD) == JOIN
    assert led[0].rollback_point(0) == 0


def test_tampering_detected(logged):
    net, led = logged
    l = led[2]
    l.entries[1]["deltas"]["0"] = "f" * 64  # rewrite history: pretend peer 0 sent something else
    ok, where = l.verify()
    assert not ok and where == 1
    assert not ledger.heads_agree(led) or not ok


def test_dropping_an_entry_detected(logged):
    net, led = logged
    del led[0].entries[1]
    assert not led[0].verify()[0]


def test_peer_lying_about_its_updates(logged):
    net, led = logged
    p = net.peer(BAD)
    assert led[0].check_updates(p) == []
    p.updates[JOIN] = torch.zeros_like(p.updates[JOIN])
    assert led[0].check_updates(p) == [JOIN]
