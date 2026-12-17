import os
import time

import torch

from .model import AE, get_vec, set_vec


def deterministic():
    # needed so rollback and retrain give bit-identical weights
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)


def fedavg(deltas, sizes):
    total = sum(sizes)
    return sum(d * (n / total) for d, n in zip(deltas, sizes))


class Peer:
    """One factory. Keeps its own data and its own history: the updates it sent
    and its replica of the shared model after every round."""

    def __init__(self, client, dev):
        self.c = client
        self.id = client.id
        self.dev = dev
        self.x = torch.as_tensor(client.train, device=dev)
        self.updates = {}      # round -> delta this peer sent
        self.sizes = {}        # round -> how many samples it trained on
        self.checkpoints = {}  # round -> shared model at the start of that round

    def active(self, r, exclude=()):
        return self.id not in exclude and r >= self.c.join

    def train(self, model, vec, r, epochs, lr, seed=0):
        set_vec(model, vec)
        model.train()
        opt = torch.optim.Adam(model.parameters(), lr=lr)
        g = torch.Generator(device=self.dev).manual_seed(seed * 100003 + r * 1009 + self.id)
        for _ in range(epochs):
            for idx in torch.randperm(len(self.x), device=self.dev, generator=g).split(64):
                loss = ((model(self.x[idx]) - self.x[idx]) ** 2).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
        return get_vec(model) - vec


class Network:
    """No coordinator. Each round every active peer trains on the current model,
    sends its delta to all others and everyone applies the same aggregate, so all
    replicas stay identical. The sim runs it in one process, but nothing reads
    another peer's data, only the deltas it broadcast."""

    def __init__(self, fed, dev="cpu", epochs=3, lr=1e-3, seed=0, aggregate=fedavg, init=None):
        self.fed = fed
        self.dev = dev
        self.epochs, self.lr, self.seed = epochs, lr, seed
        self.aggregate = aggregate
        self.peers = [Peer(c, dev) for c in fed.clients]
        torch.manual_seed(seed)
        self.model = AE().to(dev)
        self.init = init if init is not None else get_vec(self.model)
        self.hooks = []  # called as hook(r, ids, deltas, new_vec)

    def peer(self, pid):
        return self.peers[pid]

    def run(self, vec, start, end, exclude=(), record=True, epochs=None):
        epochs = epochs or self.epochs
        stats = {"rounds": 0, "local_epochs": 0, "secs": 0.0}
        t = time.time()
        for r in range(start, end):
            active = [p for p in self.peers if p.active(r, exclude)]
            deltas = [p.train(self.model, vec, r, epochs, self.lr, self.seed) for p in active]
            sizes = [len(p.x) for p in active]
            if record:
                for p, d, n in zip(active, deltas, sizes):
                    p.updates[r], p.sizes[r] = d.cpu(), n
                snap = vec.cpu()
                for p in self.peers:
                    p.checkpoints[r] = snap  # same tensor, every peer holds "its" replica
            new = vec + self.aggregate(deltas, sizes)
            for h in self.hooks:
                h(r, [p.id for p in active], deltas, new)
            vec = new
            stats["rounds"] += 1
            stats["local_epochs"] += epochs * len(active)
        stats["secs"] = time.time() - t
        return vec, stats

    def train_from_scratch(self, rounds, exclude=(), record=True):
        return self.run(self.init.clone(), 0, rounds, exclude, record)

    def evaluate(self, vec):
        from .model import auc
        set_vec(self.model, vec)
        f = self.fed
        out = {"auc": auc(self.model, f.test_healthy, f.test_faults, self.dev)}
        for sub, (h, fl) in f.test_by_subset.items():
            out[f"auc_{sub}"] = auc(self.model, h, fl, self.dev)
        return out
