import math
from dataclasses import dataclass, field

import numpy as np
import torch

from .ledger import broadcast, heads_agree, paused, thash
from .model import auc, set_vec
from .network import fedavg


@dataclass
class DeletionRequest:
    requester: int
    target: int
    reason: str            # "exit" or "faulty"
    evidence: dict = field(default_factory=dict)  # just a hint (e.g. rounds), voters check themselves


def view(net, ledger, r):
    # deltas of round r as this voter received them. anything that doesn't match
    # the hash in its own ledger copy is dropped
    e = ledger.round(r)
    if e is None:
        return {}, {}
    out, n = {}, {}
    for pid in e["ids"]:
        p = net.peer(pid)
        if r in p.updates and thash(p.updates[r]) == e["deltas"][str(pid)]:
            out[pid], n[pid] = p.updates[r], e["sizes"][str(pid)]
    return out, n


def cos_score(net, ledger, target, rounds):
    # how well the target's update points the same way as everyone else's
    cs = []
    for r in rounds:
        d, _ = view(net, ledger, r)
        if target in d and len(d) > 1:
            rest = torch.stack([v for k, v in d.items() if k != target]).mean(0)
            cs.append(torch.nn.functional.cosine_similarity(d[target], rest, dim=0).item())
    return float(np.mean(cs)) if cs else float("nan")


def loo_gain(net, ledger, voter, pid, rounds):
    # replay round r with and without pid's delta, from the replicated checkpoint,
    # and score both on the voter's own holdout (normal) vs its own faults
    c, gains = voter.c, []
    for r in rounds:
        d, n = view(net, ledger, r)
        if pid not in d or len(d) < 2 or r not in voter.checkpoints:
            continue
        base = voter.checkpoints[r].to(net.dev)
        if thash(voter.checkpoints[r]) != (ledger.round(r - 1) or {}).get("model", thash(base)):
            continue  # checkpoint doesn't match what was logged
        ids = list(d)
        w = base + fedavg([d[i].to(net.dev) for i in ids], [n[i] for i in ids])
        wo = base + fedavg([d[i].to(net.dev) for i in ids if i != pid], [n[i] for i in ids if i != pid])
        s = []
        for v in (wo, w):
            set_vec(net.model, v)
            s.append(auc(net.model, c.holdout, c.faults, net.dev))
        gains.append(s[0] - s[1])
    return float(np.mean(gains)) if gains else float("nan")


class Committee:
    def __init__(self, net, ledgers, malicious=(), last=5, margin=0.005, z=3.0):
        self.net, self.ledgers = net, ledgers
        self.malicious = set(malicious)   # these vote yes on every "faulty" claim
        self.last, self.margin, self.z = last, margin, z

    def rounds(self):
        rs = [e["round"] for e in self.ledgers[0].of("round")]
        return max(rs) + 1 if rs else 0

    def vote(self, pid, req):
        led = self.ledgers[pid]
        ok, _ = led.verify()
        if not ok:
            return False, {"why": "own ledger broken"}
        if req.reason == "exit":
            return req.requester == req.target, {}
        if req.reason != "faulty":
            return False, {"why": "unknown reason"}
        if pid in self.malicious:
            return True, {"why": "malicious"}
        voter = self.net.peer(pid)
        rs = led.rounds_of(req.target)[-self.last:]
        if not rs:
            return False, {"why": "target never trained"}
        tampered = led.check_updates(self.net.peer(req.target))
        # leave-one-out gain for every peer in those rounds, the target has to stick out
        others = [q for q in {i for r in rs for i in led.round(r)["ids"]} if q != req.target]
        g = loo_gain(self.net, led, voter, req.target, rs)
        rest = np.array([loo_gain(self.net, led, voter, q, rs) for q in others])
        rest = rest[~np.isnan(rest)]
        med = float(np.median(rest)) if len(rest) else 0.0
        mad = float(np.median(np.abs(rest - med))) * 1.4826 + 1e-4 if len(rest) else 1.0
        zs = (g - med) / mad
        info = {"gain": round(g, 4), "z": round(zs, 2), "cos": round(cos_score(self.net, led, req.target, rs), 4),
                "tampered": tampered}
        return bool(g > self.margin and zs > self.z), info

    def handle(self, req, unlearn=None, method="rollback", **kw):
        net, L = self.net, self.ledgers
        R = self.rounds()
        rq = {"requester": req.requester, "target": req.target, "reason": req.reason, "evidence": req.evidence}
        broadcast(L, "unlearn_request", **rq)
        rid = L[0].head
        voters = [p.id for p in net.peers if p.id != req.target]
        yes = 0
        for pid in voters:
            ok, info = self.vote(pid, req)
            yes += ok
            broadcast(L, "vote", request=rid, voter=pid, approve=ok, info=info)
        need = math.ceil(2 * len(voters) / 3)
        approved = yes >= need
        broadcast(L, "decision", request=rid, approve=approved, yes=yes, voters=len(voters), need=need)
        out = {"approved": approved, "yes": yes, "voters": len(voters), "need": need, "request": rid,
               "votes": [e for e in L[0].of("vote") if e["request"] == rid]}
        if approved and unlearn is not None:
            with paused(net):
                vec, stats = unlearn(net, req.target, R, **kw)
            broadcast(L, "unlearned", request=rid, target=req.target, method=method,
                      rollback_round=L[0].rollback_point(req.target), rounds=R,
                      model=thash(vec), stats={k: float(v) for k, v in stats.items()})
            out["vec"], out["stats"] = vec, stats
        out["heads_agree"] = heads_agree(L)
        return out
