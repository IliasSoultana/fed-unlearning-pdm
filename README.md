# fed-unlearning-pdm

Anomaly detection on the NASA C-MAPSS turbofan data with an autoencoder,
trained by 8 simulated factories together without a server, and how to remove
one of them from the model again without retraining from zero.

Everything here is a simulation in one process: the "factories" are the NASA
engines split into 8 groups, and C-MAPSS itself is simulated engine data. It's
meant to compare unlearning methods under controlled conditions, not to show a
deployable system.

The autoencoder only sees normal sensor windows (30 cycles, 14 sensors) during
training. A window it can't reconstruct well is flagged as a fault, the
reconstruction error is the anomaly score and AUC measures how well it
separates healthy from faulty engines.

The factories train it with federated learning. Four of them have FD001 engines
(one fault type), four have FD003 (two fault types), so the data isn't the same
everywhere. There's no server, every peer sends its update to
all others and everyone applies the same average. Each peer keeps its own
history: the updates it sent and a copy of the shared model after each round.

Factory 3 gets a simulated broken sensor: its fault windows are put into its
training data as if they were normal operation. That makes the shared model worse at spotting faults (test AUC
0.94 to about 0.86). At some point that's noticed and factory 3 has to go.

The idea comes from [DeFedOblivio](https://www.isst.fraunhofer.de/en/departments/industrial-manufacturing/projects/DeFedOblivio.html)
(Fraunhofer ISST + Fujitsu): roll the model back to before the partner joined,
then retrain more efficiently using the stored history, decided by a committee
of the partners. Their implementation isn't public, so this is my own take on
it, not a reproduction.

## what's in here

```
fedunlearn/
  data.py          C-MAPSS loading, windows, client split, normalisation from shared sums only
  model.py         autoencoder + helpers
  network.py       serverless training, per-peer history
  unlearn.py       retrain / rollback / federaser / replay
  verify.py        membership inference + distances to the retrained model
  contribution.py  leave-one-out contribution per factory
  ledger.py        hash-chained log per peer (who sent what in which round)
  committee.py     voting on removal requests
  aggregate.py     median / trimmed mean, as a comparison
experiments/
  run.py           the benchmark
  plots.py
  contribution.py
tests/
```

## methods

- retrain: start over without factory 3. Reference.
- rollback: load the model from the round before factory 3 joined and keep
  training without it. With deterministic training this gives exactly the same
  weights as retrain (checked with `torch.equal`), so it's a real guarantee and
  not an approximation. Saves exactly the rounds before the join.
- federaser: [FedEraser](https://arxiv.org/abs/2012.13891) adapted to the
  serverless setup. After the rollback the remaining peers do a short (1 epoch)
  calibration training for every second stored round and rescale it to the
  length of their stored update.
- replay: my own cheap idea. After the rollback re-apply the stored updates
  of the remaining peers, re-weighted without factory 3, without any training,
  then 3 normal rounds to fix the drift.

None of the methods uses factory 3's own stored updates, it might be gone or
not cooperate.

## results

40 rounds, 3 local epochs, mean over 3 seeds. Cost = local epochs summed over
all peers.

| join round | method | AUC | cost |
|---|---|---|---|
| 0 | with factory 3 | 0.855 | 960 |
| | retrain | 0.938 | 840 |
| | rollback | 0.938 | 840 |
| | federaser | 0.944 | 140 |
| | replay | 0.957 | 63 |
| 10 | with factory 3 | 0.862 | 930 |
| | retrain | 0.938 | 840 |
| | rollback | 0.938 | 630 |
| | federaser | 0.945 | 105 |
| | replay | 0.956 | 63 |
| 30 | with factory 3 | 0.888 | 870 |
| | retrain | 0.938 | 840 |
| | rollback | 0.938 | 210 |
| | federaser | 0.948 | 35 |
| | replay | 0.946 | 63 |

![cost vs quality](results/cost_vs_quality.png)

What I take from it:

- rollback is exact but only pays off if the partner joined late. If it was
  there from the start you're back at a full retrain.
- federaser and replay get the damage out at 4-25% of the cost even when the
  partner joined at round 0. Replay is the cheapest in the hard case.
- both end up slightly *above* retrain in AUC. I don't think that means they're
  better, the spread between seeds is ~0.04 (mostly FD003), it's within noise.

### does the data really leave the model?

For rollback yes, the weights are identical to a model that never saw
factory 3. For the cheap methods I tried a membership inference test
(training windows reconstruct better than unseen ones). Problem: the signal is
weak in this setup, even the model *with* factory 3 is only ~0.03 AUC away
from the retrained one. So the test doesn't show any leftovers for federaser or
replay, but it's also not strong enough to prove there are none. Only rollback
gives a guarantee.

### committee and ledger

Every round is written into a hash-chained log, one copy per peer (round,
participants, sha256 of every update and of the resulting model). Removal
requests go through a vote of the other peers, 2/3 needed. Results from a
single 20-round run with factory 3 joining at round 10:

- factory 3 leaves voluntarily: approved 7/7
- factory 0 reports factory 3 as faulty: approved 7/7. Every voter checks it
  with its own data, replaying the last rounds with and without factory 3's
  update and comparing AUC on its own holdout/fault windows
- factory 5 falsely reports factory 1: rejected (1/7, 2/7 if two peers lie)
- editing, deleting or reordering log entries is detected, and so is a peer
  changing its stored update afterwards

### contribution

Leaving a factory out and measuring the quality change also tells you how much
it contributed (negative = it hurts). Seed 0, factory 3 joins at round 10:

| factory | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | cost |
|---|---|---|---|---|---|---|---|---|---|
| retrain (exact) | +.003 | +.013 | +.007 | -.044 | +.008 | +.014 | +.020 | +.018 | 6510 |
| replay | +.001 | +.003 | -.003 | -.057 | +.015 | +.020 | -.002 | +.017 | 504 |
| subtract | +.001 | +.003 | -.009 | -.059 | +.010 | +.015 | +.000 | +.006 | 336 |

All three find factory 3 as the one that hurts, the cheap ones at 13-19x less
cost. For ranking the helpful factories against each other they're not good
enough (Spearman 0.55 / 0.48 vs retrain), those differences are tiny anyway.
`subtract` needs the factory's own history, so it works for scoring while
everyone is still there, not for a partner that already left.

## things that didn't work / limitations

- first version: a "trigger" on one sensor to simulate the broken sensor. Had no
  measurable effect, the pattern was too unusual and the model never accepted
  it as normal. Switched to fault windows labelled as normal.
- bug I found on the way: `torch.nn.utils.vector_to_parameters` makes the
  parameters views into the vector you pass. Training then quietly changed the
  stored checkpoints and rollback wasn't equal to retrain anymore. Fixed by
  copying first (`model.py`).
- a hybrid of replay and federaser (calibrate every 4th round, replay the rest)
  was not better than plain replay, removed it.
- median aggregation already blocks most of factory 3's damage without any
  unlearning (AUC 0.888 vs 0.851 with plain averaging, single 20-round run). Unlearning
  is still needed when a partner leaves or data must be deleted, but it's a
  good baseline.
- everything runs in one process. No real network, no signed votes, peers
  don't gossip, the ledger copies are appended at the same time.
- only C-MAPSS, small MLP autoencoder, 8 peers.

## run

```
pip install -r requirements.txt
python experiments/run.py --seeds 0 1 2 --joins 0 10 30     # ~45 min on a RTX 2060
python experiments/plots.py --csv results/results.csv --outdir results
python experiments/contribution.py
python experiments/run.py --quick                            # small cpu run
pytest
```

Data: [C-MAPSS](https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data), training files are in `data/`.

## next

- real separate processes per peer instead of one simulation
- a stronger way to check forgetting for the cheap methods
- partners that join and leave several times
