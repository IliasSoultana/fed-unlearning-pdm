import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fedunlearn import data, network  # noqa: E402

build = data.build  # kept so tests can patch data.build and still call this

BAD, JOIN, ROUNDS = 1, 2, 4


def tiny_fed(seed=0, join=JOIN):
    fed = build(ROOT / "data", n_clients=4, test_engines=4, bad_client=BAD,
                     joins={BAD: join}, seed=seed)
    # a few hundred windows per peer is plenty to check the mechanics,
    # but the bad one has to keep some of its faults
    for c in fed.clients:
        c.train = np.concatenate([c.healthy[:150], c.faults[:50]]) if c.bad else c.healthy[:200]
    fed.test_healthy, fed.test_faults = fed.test_healthy[:300], fed.test_faults[:300]
    return fed


def tiny_net(fed, **kw):
    network.deterministic()
    return network.Network(fed, "cpu", epochs=1, **kw)


@pytest.fixture(scope="session")
def fed():
    return tiny_fed()


@pytest.fixture
def trained(fed):
    # fresh network that ran ROUNDS with the bad peer joining at JOIN
    net = tiny_net(fed)
    vec, _ = net.train_from_scratch(ROUNDS)
    return net, vec
