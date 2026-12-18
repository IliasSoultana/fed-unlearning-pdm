import time

from scipy.stats import spearmanr


def subtract(net, forget, rounds, finetune=2, **kw):
    # cheap guess: take the peer's weighted share out of every round, then let
    # the others repair the model for a couple of rounds. needs the peer's own
    # history, so only works while it's still around (fine for scoring, not for exits)
    t = time.time()
    last = [p for p in net.peers if rounds - 1 in p.updates]
    vec = net.peer(forget).checkpoints[rounds - 1].to(net.dev) + net.aggregate(
        [p.updates[rounds - 1].to(net.dev) for p in last], [p.sizes[rounds - 1] for p in last])
    me = net.peer(forget)
    for r, d in me.updates.items():
        if r >= rounds:
            continue
        total = sum(p.sizes[r] for p in net.peers if r in p.sizes)
        vec -= d.to(net.dev) * (me.sizes[r] / total)
    vec, s = net.run(vec, rounds, rounds + finetune, exclude=(forget,), record=False)
    s["secs"] = time.time() - t
    return vec, s


def loo_contribution(net, rounds, unlearn_fn, full_vec, metric="auc", peers=None, **kw):
    # contribution = quality(full) - quality(without peer). >0 helps, <0 hurts.
    # returns (contrib, cost) dicts keyed by peer id
    base = net.evaluate(full_vec)[metric]
    contrib, cost = {}, {}
    for p in peers if peers is not None else [p.id for p in net.peers]:
        vec, s = unlearn_fn(net, p, rounds, **kw)
        contrib[p] = base - net.evaluate(vec)[metric]
        cost[p] = s
    return contrib, cost


def rank_agreement(approx, truth):
    ids = sorted(truth)
    rho = spearmanr([approx[i] for i in ids], [truth[i] for i in ids]).correlation
    return {"spearman": rho,
            "same_worst": min(approx, key=approx.get) == min(truth, key=truth.get)}
