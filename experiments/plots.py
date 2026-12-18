import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

MARKERS = {"with_bad": "x", "retrain": "*", "rollback": "s", "federaser": "^",
           "replay": "o"}


def cost_vs_quality(df, out):
    joins = sorted(df["join"].unique())
    fig, axes = plt.subplots(1, len(joins), figsize=(4.5 * len(joins), 4), sharey=True, squeeze=False)
    m = df.groupby(["join", "method"], sort=False)[["auc", "local_epochs"]].mean().reset_index()
    for ax, j in zip(axes[0], joins):
        sub = m[m["join"] == j]
        for _, r in sub.iterrows():
            ax.scatter(r["local_epochs"], r["auc"], marker=MARKERS.get(r["method"], "o"),
                       s=120 if r["method"] == "retrain" else 60, label=r["method"])
        ref = sub[sub["method"] == "retrain"]
        if len(ref):
            ax.axhline(ref["auc"].iloc[0], color="gray", ls="--", lw=0.8)
        ax.set_title(f"bad peer joins at round {j}")
        ax.set_xlabel("local epochs spent (all peers)")
        ax.grid(alpha=0.3)
    axes[0][0].set_ylabel("test AUC (healthy vs fault)")
    axes[0][-1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def mia_gap(df, out):
    # verify.report already stores value - retrain value as mia_*_gap
    cols = [c for c in df.columns if c.startswith("mia") and c.endswith("_gap")]
    if not cols:
        print("no mia gap columns in csv, skipping mia plot")
        return
    d = df[df["method"] != "retrain"]
    fig, axes = plt.subplots(1, len(cols), figsize=(5.5 * len(cols), 4), squeeze=False)
    for ax, c in zip(axes[0], cols):
        g = d.assign(gap=d[c].abs()).groupby(["method", "join"], sort=False)["gap"].mean().unstack("join")
        g.plot.bar(ax=ax, rot=0)
        ax.set_title(c.replace("_gap", "") + ": |method - retrain|")
        ax.set_xlabel("")
        ax.legend(title="join round", fontsize=8)
        ax.grid(axis="y", alpha=0.3)
    axes[0][0].set_ylabel("MIA AUC gap (lower = closer to retrain)")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--csv", default="results/results.csv")
    p.add_argument("--outdir", default="results")
    args = p.parse_args(argv)
    df = pd.read_csv(args.csv)
    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    cost_vs_quality(df, out / "cost_vs_quality.png")
    mia_gap(df, out / "mia_gap.png")
    print(f"plots in {out}")


if __name__ == "__main__":
    main()
