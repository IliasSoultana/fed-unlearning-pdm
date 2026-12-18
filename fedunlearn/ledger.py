import hashlib
import json
from contextlib import contextmanager

GENESIS = "0" * 64


def thash(t):
    return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def digest(e):
    body = {k: v for k, v in e.items() if k != "hash"}
    return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()


class Ledger:
    """Append-only hash chain. Every peer keeps its own copy and appends the same
    entries, so copies can be compared by their head hash."""

    def __init__(self, owner):
        self.owner = owner
        self.entries = []

    @property
    def head(self):
        return self.entries[-1]["hash"] if self.entries else GENESIS

    def append(self, kind, **data):
        e = {"i": len(self.entries), "kind": kind, "prev": self.head, **data}
        e["hash"] = digest(e)
        self.entries.append(e)
        return e

    def verify(self):
        # returns (ok, index of the first broken entry or None)
        prev = GENESIS
        for i, e in enumerate(self.entries):
            if e.get("i") != i or e.get("prev") != prev or digest(e) != e.get("hash"):
                return False, i
            prev = e["hash"]
        return True, None

    def of(self, kind):
        return [e for e in self.entries if e["kind"] == kind]

    def rounds_of(self, pid):
        return sorted({e["round"] for e in self.of("round") if pid in e["ids"]})

    def rollback_point(self, pid):
        rs = self.rounds_of(pid)
        return rs[0] if rs else None

    def round(self, r):
        # last entry for round r (rounds can come again after an unlearning)
        es = [e for e in self.of("round") if e["round"] == r]
        return es[-1] if es else None

    def check_updates(self, peer):
        # does what the peer has stored as its own past updates match what everyone logged?
        bad = []
        for r in self.rounds_of(peer.id):
            e = self.round(r)
            if r not in peer.updates or thash(peer.updates[r]) != e["deltas"][str(peer.id)]:
                bad.append(r)
        return bad

    def check_delta(self, pid, r, delta):
        e = self.round(r)
        return e is not None and e["deltas"].get(str(pid)) == thash(delta)


def heads_agree(ledgers):
    ls = list(ledgers.values()) if isinstance(ledgers, dict) else list(ledgers)
    return len({l.head for l in ls}) == 1


def broadcast(ledgers, kind, **data):
    # same entry appended by everyone (in a real net each peer appends what it received)
    for l in ledgers.values():
        l.append(kind, **data)


def attach(net):
    ledgers = {p.id: Ledger(p.id) for p in net.peers}

    def hook(r, ids, deltas, new):
        sizes = {p.id: len(p.x) for p in net.peers if p.id in ids}
        broadcast(ledgers, "round", round=r, ids=list(ids), sizes={str(i): sizes[i] for i in ids},
                  deltas={str(i): thash(d) for i, d in zip(ids, deltas)}, model=thash(new))

    hook.ledger = True
    net.hooks.append(hook)
    return ledgers


@contextmanager
def paused(net):
    # unlearning reruns rounds that shouldn't go in as normal training rounds
    off = [h for h in net.hooks if getattr(h, "ledger", False)]
    net.hooks[:] = [h for h in net.hooks if h not in off]
    try:
        yield
    finally:
        net.hooks.extend(off)
