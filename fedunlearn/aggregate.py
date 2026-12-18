import torch

# drop-in replacements for network.fedavg: (deltas, sizes) -> delta
# sizes are ignored on purpose, a peer could just lie about them


def median(deltas, sizes=None):
    return torch.stack(deltas).median(dim=0).values


def trimmed_mean(deltas, sizes=None, trim=0.2):
    x = torch.stack(deltas).sort(dim=0).values
    k = int(len(deltas) * trim)
    if len(deltas) - 2 * k < 1:
        k = (len(deltas) - 1) // 2
    return x[k:len(deltas) - k].mean(0)


AGGREGATORS = {"median": median, "trimmed_mean": trimmed_mean}
