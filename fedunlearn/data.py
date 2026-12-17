from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

SENSORS = [2, 3, 4, 7, 8, 9, 11, 12, 13, 14, 15, 17, 20, 21]  # others are constant in FD001/FD003
COLS = [f"s{i}" for i in SENSORS]
WIN = 30
HEALTHY_RUL = 100
FAULT_RUL = 25


@dataclass
class Client:
    id: int
    subset: str
    units: list
    train: np.ndarray            # windows the client trains on (what it believes is normal)
    healthy: np.ndarray          # its real healthy windows
    faults: np.ndarray           # its real fault windows
    holdout: np.ndarray = None   # healthy windows it never trains on (for membership tests)
    join: int = 0
    bad: bool = False


@dataclass
class Fed:
    clients: list
    test_healthy: np.ndarray
    test_faults: np.ndarray
    test_by_subset: dict = field(default_factory=dict)
    mu: np.ndarray = None
    sd: np.ndarray = None


def load(path):
    cols = ["unit", "cycle", "op1", "op2", "op3"] + [f"s{i}" for i in range(1, 22)]
    df = pd.read_csv(path, sep=r"\s+", header=None, names=cols)
    df["rul"] = df.groupby("unit")["cycle"].transform("max") - df["cycle"]
    return df


def windows(df, units, mu, sd, stride=1):
    healthy, faults = [], []
    for u in units:
        e = df[df.unit == u]
        x = ((e[COLS].values - mu) / sd).astype(np.float32)
        rul = e["rul"].values
        for end in range(WIN, len(e) + 1, stride):
            if rul[end - 1] > HEALTHY_RUL:
                healthy.append(x[end - WIN:end])
            elif rul[end - 1] <= FAULT_RUL:
                faults.append(x[end - WIN:end])
    shape = (0, WIN, len(SENSORS))
    return (np.array(healthy) if healthy else np.zeros(shape, np.float32),
            np.array(faults) if faults else np.zeros(shape, np.float32))


def fed_norm_stats(parts):
    # every client only shares count, sum and sum of squares of its healthy data
    n = sum(len(p) for p in parts)
    s = sum(p.sum(0) for p in parts)
    sq = sum((p ** 2).sum(0) for p in parts)
    mu = s / n
    return mu, np.sqrt(sq / n - mu ** 2) + 1e-6


def build(data_dir="data", subsets=("FD001", "FD003"), n_clients=8, test_engines=20,
          bad_client=3, joins=None, holdout_frac=0.2, seed=0):
    """Clients are split evenly over the subsets, so with FD001+FD003 half the
    factories only ever see the HPC fault and the other half see HPC + fan faults."""
    rng = np.random.default_rng(seed)
    per_subset = n_clients // len(subsets)
    raw, splits = {}, []
    for sub in subsets:
        df = load(Path(data_dir) / f"train_{sub}.txt")
        raw[sub] = df
        units = rng.permutation(df.unit.unique())
        test_u, train_u = units[:test_engines // len(subsets)], units[test_engines // len(subsets):]
        for chunk in np.array_split(train_u, per_subset):
            splits.append((sub, list(chunk)))
        splits.append((sub, ("test", list(test_u))))

    client_splits = [s for s in splits if not isinstance(s[1], tuple)]
    test_splits = [(s[0], s[1][1]) for s in splits if isinstance(s[1], tuple)]

    healthy_raw = []
    for sub, units in client_splits:
        df = raw[sub]
        healthy_raw.append(df[df.unit.isin(units) & (df.rul > HEALTHY_RUL)][COLS].values)
    mu, sd = fed_norm_stats(healthy_raw)

    joins = joins or {}
    clients = []
    for i, (sub, units) in enumerate(client_splits):
        h, f = windows(raw[sub], units, mu, sd)
        idx = rng.permutation(len(h))
        k = int(len(h) * holdout_frac)
        hold, h_train = h[idx[:k]], h[idx[k:]]
        bad = i == bad_client
        train = np.concatenate([h_train, f]) if bad else h_train  # broken sensor: faults logged as normal
        clients.append(Client(i, sub, units, train, h_train, f, hold, joins.get(i, 0), bad))

    th, tf, by_sub = [], [], {}
    for sub, units in test_splits:
        h, f = windows(raw[sub], units, mu, sd)
        th.append(h)
        tf.append(f)
        by_sub[sub] = (h, f)
    return Fed(clients, np.concatenate(th), np.concatenate(tf), by_sub, mu, sd)
