import pytest
import torch

from conftest import BAD, ROUNDS, tiny_net

committee = pytest.importorskip("fedunlearn.committee")
ledger = pytest.importorskip("fedunlearn.ledger")
unlearn = pytest.importorskip("fedunlearn.unlearn")


@pytest.fixture
def setup(fed):
    net = tiny_net(fed)
    led = ledger.attach(net)
    net.train_from_scratch(ROUNDS)
    return net, led, committee.Committee(net, led)


def test_voluntary_exit_approved(setup):
    net, led, com = setup
    out = com.handle(committee.DeletionRequest(requester=2, target=2, reason="exit"),
                     unlearn=unlearn.rollback)
    assert out["approved"] and out["heads_agree"]
    ref, _ = net.train_from_scratch(ROUNDS, exclude=(2,), record=False)
    assert torch.equal(out["vec"], ref)
    assert led[0].of("unlearned")[-1]["target"] == 2


def test_exit_for_someone_else_rejected(setup):
    net, led, com = setup
    out = com.handle(committee.DeletionRequest(requester=0, target=2, reason="exit"))
    assert not out["approved"]


def test_false_accusation_rejected(setup):
    # peer 0 is honest, accusing it of faulty data should not get through
    net, led, com = setup
    out = com.handle(committee.DeletionRequest(requester=BAD, target=0, reason="faulty"),
                     unlearn=unlearn.rollback)
    assert not out["approved"] and "vec" not in out
    assert all(l.verify()[0] for l in led.values())


def test_voter_with_broken_ledger_says_no(setup):
    net, led, com = setup
    led[2].entries[0]["round"] = 99
    ok, info = com.vote(2, committee.DeletionRequest(requester=0, target=0, reason="exit"))
    assert not ok
