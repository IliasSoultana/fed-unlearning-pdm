import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from torch.nn.utils import parameters_to_vector, vector_to_parameters

from .data import SENSORS, WIN


class AE(nn.Module):
    def __init__(self, hidden=128, code=16):
        super().__init__()
        d = WIN * len(SENSORS)
        self.net = nn.Sequential(
            nn.Flatten(), nn.Linear(d, hidden), nn.ReLU(), nn.Linear(hidden, code), nn.ReLU(),
            nn.Linear(code, hidden), nn.ReLU(), nn.Linear(hidden, d),
        )

    def forward(self, x):
        return self.net(x).view_as(x)


def get_vec(model):
    return parameters_to_vector(model.parameters()).detach().clone()


def set_vec(model, vec):
    # vector_to_parameters makes the params views into vec, so training would
    # silently overwrite whatever vec we passed (checkpoints!). copy first
    vec = vec.detach().to(next(model.parameters()).device, copy=True)
    vector_to_parameters(vec, model.parameters())
    return model


@torch.no_grad()
def recon_error(model, data, dev, batch=4096):
    model.eval()
    out = []
    for i in range(0, len(data), batch):
        x = torch.as_tensor(data[i:i + batch], device=dev)
        out.append(((model(x) - x) ** 2).mean(dim=(1, 2)).cpu())
    return torch.cat(out).numpy() if out else np.zeros(0)


def auc(model, healthy, faults, dev):
    h, f = recon_error(model, healthy, dev), recon_error(model, faults, dev)
    return roc_auc_score(np.r_[np.zeros(len(h)), np.ones(len(f))], np.r_[h, f])
