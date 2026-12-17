import time

import torch

from .network import fedavg


def start_point(net, forget):
    join = net.peer(forget).c.join
    return join, net.peers[0].checkpoints[join].to(net.dev)


def layer_sizes(net):
    return [p.numel() for p in net.model.parameters()]


def rescale(stored, new, sizes):
    # keep the direction of the fresh update, take the per-layer length from the stored one
    out = []
    for s, n in zip(stored.split(sizes), new.split(sizes)):
        out.append(n * (s.norm() / (n.norm() + 1e-12)))
    return torch.cat(out)


def retrain(net, forget, rounds, **kw):
    return net.run(net.init.clone().to(net.dev), 0, rounds, exclude=(forget,), record=False)


def rollback(net, forget, rounds, **kw):
    join, vec = start_point(net, forget)
    return net.run(vec, join, rounds, exclude=(forget,), record=False)


def federaser(net, forget, rounds, calib_every=2, calib_epochs=1, **kw):
    # goes over the stored rounds after the rollback point, every calib_every-th
    # round gets a short calibration, the rest are skipped like in the paper
    t = time.time()
    join, vec = start_point(net, forget)
    sizes = layer_sizes(net)
    stats = {"rounds": 0, "local_epochs": 0}
    for i, r in enumerate(range(join, rounds)):
        peers = [p for p in net.peers if p.id != forget and r in p.updates]
        if not peers:
            continue
        ns = [p.sizes[r] for p in peers]
        if i % calib_every == 0:
            deltas = []
            for p in peers:
                d = p.train(net.model, vec, r, calib_epochs, net.lr, net.seed)
                deltas.append(rescale(p.updates[r].to(net.dev), d, sizes))
            stats["local_epochs"] += calib_epochs * len(peers)
        else:
            continue
        vec = vec + fedavg(deltas, ns)
        stats["rounds"] += 1
    stats["secs"] = time.time() - t
    return vec, stats


def replay(net, forget, rounds, finetune=3, **kw):
    # re-apply the other peers' stored updates without the forgotten one (no
    # training), then a few normal rounds to fix the drift
    t = time.time()
    join, vec = start_point(net, forget)
    replayed = 0
    for r in range(join, rounds):
        peers = [p for p in net.peers if p.id != forget and r in p.updates]
        if peers:
            vec = vec + fedavg([p.updates[r].to(net.dev) for p in peers], [p.sizes[r] for p in peers])
            replayed += 1
    vec, s = net.run(vec, rounds, rounds + finetune, exclude=(forget,), record=False)
    s["rounds"] += replayed
    s["secs"] = time.time() - t
    return vec, s


METHODS = {
    "retrain": retrain,
    "rollback": rollback,
    "federaser": federaser,
    "replay": replay,
}
