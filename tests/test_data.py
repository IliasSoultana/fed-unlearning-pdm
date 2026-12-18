import numpy as np
import pytest

from fedunlearn import data
from conftest import BAD, ROOT


@pytest.fixture(scope="module")
def fed():
    return data.build(ROOT / "data", n_clients=4, test_engines=4, bad_client=BAD, seed=0)


def test_no_engine_shared(fed):
    seen = {}
    for c in fed.clients:
        for u in c.units:
            key = (c.subset, int(u))
            assert key not in seen, f"engine {key} in client {seen[key]} and {c.id}"
            seen[key] = c.id


def test_test_engines_held_out(fed):
    # build() doesn't hand back the test units, so count: every subset loses exactly
    # test_engines/2 engines to the test set and nothing is left over
    for sub in ("FD001", "FD003"):
        total = data.load(ROOT / "data" / f"train_{sub}.txt").unit.nunique()
        used = sum(len(c.units) for c in fed.clients if c.subset == sub)
        assert used == total - 2


def test_shapes(fed):
    shape = (data.WIN, len(data.SENSORS))
    for c in fed.clients:
        for arr in (c.train, c.healthy, c.faults, c.holdout):
            assert arr.shape[1:] == shape and arr.dtype == np.float32
        assert len(c.holdout) > 0 and len(c.faults) > 0
    assert fed.test_healthy.shape[1:] == shape and len(fed.test_faults) > 0
    assert set(fed.test_by_subset) == {"FD001", "FD003"}


def test_bad_client_trains_on_faults(fed):
    for c in fed.clients:
        if c.id == BAD:
            assert c.bad and len(c.train) > len(c.healthy)
        else:
            assert not c.bad and len(c.train) == len(c.healthy)


def test_norm_stats(fed):
    assert np.all(fed.sd > 0) and np.all(np.isfinite(fed.mu))
    # healthy training windows were used for the stats, so they should look standardised
    h = np.concatenate([c.healthy for c in fed.clients] + [c.holdout for c in fed.clients])
    assert np.abs(h.mean(axis=(0, 1))).max() < 0.5
    assert np.all(np.abs(h.std(axis=(0, 1)) - 1) < 0.5)
    # faults drift away from the healthy state
    f = np.concatenate([c.faults for c in fed.clients])
    assert np.abs(f.mean(axis=(0, 1))).mean() > np.abs(h.mean(axis=(0, 1))).mean()
