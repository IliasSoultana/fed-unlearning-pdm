import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from .model import recon_error, set_vec


def _err(net, vec, data):
    set_vec(net.model, vec)
    return recon_error(net.model, data, net.dev)


def mia_auc(net, vec, member, nonmember):
    # attacker guesses "trained on it" when the reconstruction error is low.
    # 0.5 = can't tell, >0.5 = the model remembers the members
    m, n = _err(net, vec, member), _err(net, vec, nonmember)
    y = np.r_[np.ones(len(m)), np.zeros(len(n))]
    return roc_auc_score(y, -np.r_[m, n])


def mia_healthy(net, vec, c):
    return mia_auc(net, vec, c.healthy, c.holdout)


def mia_faults(net, vec, c):
    # c trained on its own fault windows as "normal". other engines' faults from
    # the same subset are the non-members
    other = net.fed.test_by_subset[c.subset][1]
    return mia_auc(net, vec, c.faults, other)


def param_distance(a, b):
    a, b = a.float().cpu(), b.float().cpu()
    return {"l2": (a - b).norm().item(),
            "cos": torch.nn.functional.cosine_similarity(a, b, dim=0).item()}


def output_distance(net, a, b, data=None):
    if data is None:
        data = np.concatenate([net.fed.test_healthy, net.fed.test_faults])
    return float(np.abs(_err(net, a, data) - _err(net, b, data)).mean())


def report(net, vec, ref_vec, forget):
    # ref_vec should be the retrain-without-forget model, everything is judged against it
    row = {}
    for pid in np.atleast_1d(forget):
        c = net.peer(int(pid)).c
        for name, fn in (("mia_healthy", mia_healthy), ("mia_faults", mia_faults)):
            v, r = fn(net, vec, c), fn(net, ref_vec, c)
            row[f"{name}_{pid}"] = v
            row[f"{name}_{pid}_ref"] = r
            row[f"{name}_{pid}_gap"] = v - r
    row.update({f"param_{k}": v for k, v in param_distance(vec, ref_vec).items()})
    row["out_dist"] = output_distance(net, vec, ref_vec)
    row.update({f"q_{k}": v for k, v in net.evaluate(vec).items()})
    row.update({f"ref_{k}": v for k, v in net.evaluate(ref_vec).items()})
    return row
