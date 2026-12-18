# leave-one-out contribution of every factory: exact (retrain) vs cheap (replay, subtract)
import argparse
import sys
from pathlib import Path

import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fedunlearn import unlearn  # noqa: E402
from fedunlearn.contribution import loo_contribution, rank_agreement, subtract  # noqa: E402
from fedunlearn.data import build  # noqa: E402
from fedunlearn.network import Network, deterministic  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--seed", type=int, default=0)
p.add_argument("--rounds", type=int, default=40)
p.add_argument("--join", type=int, default=10)
p.add_argument("--out", default="results/contribution.csv")
a = p.parse_args()

deterministic()
dev = "cuda" if torch.cuda.is_available() else "cpu"
fed = build(data_dir=ROOT / "data", joins={3: a.join}, seed=a.seed)
net = Network(fed, dev, seed=a.seed)
full, _ = net.train_from_scratch(a.rounds)

res = {}
for name, fn in [("retrain", unlearn.retrain), ("replay", unlearn.replay), ("subtract", subtract)]:
    c, cost = loo_contribution(net, a.rounds, fn, full)
    res[name] = c
    epochs = sum(s["local_epochs"] for s in cost.values())
    print(f"{name:9} local epochs {epochs:5}  " + "  ".join(f"{k}:{v:+.3f}" for k, v in c.items()))

for name in ["replay", "subtract"]:
    print(name, "vs retrain:", rank_agreement(res[name], res["retrain"]))

df = pd.DataFrame(res)
df.index.name = "peer"
df.to_csv(ROOT / a.out)
