import sys

from conftest import ROOT, tiny_fed

sys.path.insert(0, str(ROOT / "experiments"))
import plots  # noqa: E402
import run  # noqa: E402


def test_run_and_plots_end_to_end(tmp_path, monkeypatch):
    # real CLI path, just with the trimmed data so it stays fast
    monkeypatch.setattr(run.data, "build", lambda *a, seed=0, joins=None, **kw: tiny_fed(seed, joins[1]))
    out = tmp_path / "r.csv"
    df = run.main(["--quick", "--methods", "retrain", "rollback", "replay", "--out", str(out)])
    assert set(df["method"]) == {"with_bad", "retrain", "rollback", "replay"}
    assert set(df["join"]) == {0, 2}
    assert df["auc"].between(0, 1).all()
    # rollback is exact, so it has to sit right on the retrain reference
    rb = df[df.method == "rollback"]
    assert (rb.filter(like="_gap").abs() < 1e-9).all().all()
    plots.main(["--csv", str(out), "--outdir", str(tmp_path)])
    assert (tmp_path / "cost_vs_quality.png").exists() and (tmp_path / "mia_gap.png").exists()
