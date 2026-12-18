import argparse
import contextlib
import sys
import time
from pathlib import Path

import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fedunlearn import data, network  # noqa: E402


def optional(name):
    try:
        return __import__(f"fedunlearn.{name}", fromlist=[name])
    except ImportError:
        return None


unlearn, verify, ledger = optional("unlearn"), optional("verify"), optional("ledger")

FULL = dict(subsets=("FD001", "FD003"), n_clients=8, test_engines=20, bad_client=3)
QUICK = dict(subsets=("FD001", "FD003"), n_clients=4, test_engines=4, bad_client=1)


def retrain_fallback(net, forget, rounds, **kw):
    return net.train_from_scratch(rounds, exclude=(forget,), record=False)


def run_one(seed, join, rounds, methods, dev="cpu", epochs=3, cfg=FULL, data_dir=ROOT / "data"):
    network.deterministic()
    bad = cfg["bad_client"]
    fed = data.build(data_dir=data_dir, joins={bad: join}, seed=seed, **cfg)
    net = network.Network(fed, dev, epochs=epochs, seed=seed)
    led = ledger.attach(net) if ledger else None

    vec, st = net.train_from_scratch(rounds)
    base = {"seed": seed, "join": join, "rounds": rounds}
    rows = [{**base, "method": "with_bad", **net.evaluate(vec), **st}]
    if led:
        rows[0]["ledger_ok"] = all(l.verify()[0] for l in led.values()) and ledger.heads_agree(led)

    fns = dict(unlearn.METHODS) if unlearn else {}
    fns.setdefault("retrain", retrain_fallback)
    # unlearning reruns rounds, they shouldn't land in the ledger as training
    with ledger.paused(net) if led else contextlib.nullcontext():
        ref, ref_stats = fns["retrain"](net, bad, rounds)
        rows += run_methods(net, methods, fns, bad, rounds, ref, ref_stats, base)
    if verify:
        rows[0].update(verify.report(net, vec, ref, bad))
    return rows


def run_methods(net, methods, fns, bad, rounds, ref, ref_stats, base):
    rows = []
    for m in methods:
        if m == "retrain":
            v, s = ref, ref_stats
        elif m not in fns:
            print(f"skipping {m}: not in unlearn.METHODS")
            continue
        else:
            v, s = fns[m](net, bad, rounds)
        row = {**base, "method": m, **net.evaluate(v), **s}
        if verify:
            row.update(verify.report(net, v, ref, bad))
        rows.append(row)
    return rows


def summary(df):
    cols = [c for c in ["auc", "auc_FD001", "auc_FD003", "local_epochs", "secs"] if c in df]
    cols += [c for c in df.columns if c.startswith("mia") and c.endswith("_gap")]
    return df.groupby(["join", "method"], sort=False)[cols].mean().round(4)


def log_mlflow(df, args):
    try:
        import mlflow
    except ImportError:
        return
    with mlflow.start_run(run_name=f"fedunlearn-{time.strftime('%Y%m%d-%H%M')}"):
        mlflow.log_params({k: str(v) for k, v in vars(args).items()})
        for _, r in df.iterrows():
            key = f"j{r['join']}_{r['method']}_s{r['seed']}"
            for c, v in r.items():
                if isinstance(v, float):
                    mlflow.log_metric(f"{key}_{c}", v)
        mlflow.log_artifact(args.out)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--joins", type=int, nargs="+", default=[0, 10, 30])
    p.add_argument("--rounds", type=int, default=40)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--methods", nargs="+", default=["retrain", "rollback", "federaser", "replay"])
    p.add_argument("--out", default="results/results.csv")
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--quick", action="store_true", help="tiny cpu config for smoke tests")
    args = p.parse_args(argv)

    cfg = FULL
    if args.quick:
        cfg, args.cpu = QUICK, True
        args.seeds, args.rounds, args.epochs, args.joins = args.seeds[:1], 4, 1, [0, 2]
    dev = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"

    rows = []
    for seed in args.seeds:
        for join in args.joins:
            t = time.time()
            rows += run_one(seed, join, args.rounds, args.methods, dev, args.epochs, cfg)
            print(f"seed {seed} join {join} done in {time.time() - t:.1f}s")

    df = pd.DataFrame(rows)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(summary(df))
    print(f"wrote {args.out}")
    log_mlflow(df, args)
    return df


if __name__ == "__main__":
    main()
