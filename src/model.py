"""The neural network: a small feed-forward regressor."""

import torch
from torch import nn

from src import config


class MLP(nn.Module):
    """Linear -> ReLU -> Dropout blocks followed by one output unit."""

    def __init__(self, in_features, hidden_sizes, dropout):
        super().__init__()
        layers = []
        previous = in_features
        for size in hidden_sizes:
            layers += [nn.Linear(previous, size), nn.ReLU(), nn.Dropout(dropout)]
            previous = size
        layers.append(nn.Linear(previous, 1))
        self.layers = nn.Sequential(*layers)

    def forward(self, x):
        return self.layers(x).squeeze(-1)


def build_network(params):
    """params: {"n_layers", "hidden_units", "dropout", ...} -> a fresh MLP."""
    hidden_sizes = [int(params["hidden_units"])] * int(params["n_layers"])
    return MLP(len(config.FEATURES), hidden_sizes, float(params["dropout"]))


class FullModel(nn.Module):
    """
    What we save and ship: raw features in, internet use in percent out.

    The network itself learns on standardised inputs and a standardised target, which makes
    training stable. This wrapper puts the preprocessing in front and un-standardises the
    answer, so the saved model needs no extra steps.
    """

    def __init__(self, preprocessing, network, y_mean, y_std):
        super().__init__()
        self.preprocessing = preprocessing
        self.network = network
        self.register_buffer("y_mean", torch.tensor(float(y_mean), dtype=torch.float32))
        self.register_buffer("y_std", torch.tensor(float(y_std), dtype=torch.float32))

    def forward(self, x):
        return self.network(self.preprocessing(x)) * self.y_std + self.y_mean


def count_parameters(model):
    return int(sum(p.numel() for p in model.parameters()))


def describe_architecture(params):
    """Plain description of the layers, used by the website."""
    network = build_network(params)
    layers = [{"type": "Input", "units": len(config.FEATURES)}]
    for module in network.layers:
        if isinstance(module, nn.Linear):
            layers.append({"type": "Linear", "units": module.out_features})
        elif isinstance(module, nn.ReLU):
            layers[-1]["activation"] = "ReLU"
        elif isinstance(module, nn.Dropout):
            layers[-1]["dropout"] = module.p
    layers[-1]["type"] = "Output"
    return {"layers": layers, "parameters": count_parameters(network)}
