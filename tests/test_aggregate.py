import pytest
import torch

aggregate = pytest.importorskip("fedunlearn.aggregate")


def test_robust_aggregators_ignore_one_outlier():
    good = [torch.full((5,), 1.0) + 0.01 * i for i in range(4)]
    deltas, sizes = good + [torch.full((5,), 1000.0)], [10] * 5
    for name in ("median", "trimmed_mean"):
        out = getattr(aggregate, name)(deltas, sizes)
        assert out.shape == (5,) and out.abs().max() < 2
