import torch

from conftest import BAD, JOIN, ROUNDS, tiny_net


def test_same_seed_same_model(fed):
    a, _ = tiny_net(fed).train_from_scratch(ROUNDS)
    b, _ = tiny_net(fed).train_from_scratch(ROUNDS)
    assert torch.equal(a, b)


def test_stats_and_checkpoints(trained):
    net, vec = trained
    bad = net.peer(BAD)
    assert sorted(bad.updates) == list(range(JOIN, ROUNDS))
    assert sorted(net.peer(0).updates) == list(range(ROUNDS))
    assert sorted(bad.checkpoints) == list(range(ROUNDS))
    assert torch.equal(net.peer(0).checkpoints[0], net.init.cpu())


def test_rollback_equals_retrain(trained):
    # the bad peer did nothing before JOIN, so restarting from the checkpoint at
    # JOIN without it has to give exactly the retrain-from-scratch weights
    net, _ = trained
    rb, s_rb = net.run(net.peer(BAD).checkpoints[JOIN].clone(), JOIN, ROUNDS, exclude=(BAD,), record=False)
    rt, s_rt = net.train_from_scratch(ROUNDS, exclude=(BAD,), record=False)
    assert torch.equal(rb, rt)
    assert s_rb["local_epochs"] < s_rt["local_epochs"]


def test_evaluate(trained):
    net, vec = trained
    out = net.evaluate(vec)
    assert set(out) == {"auc", "auc_FD001", "auc_FD003"}
    assert all(0 <= v <= 1 for v in out.values())
    assert out["auc"] > 0.6
