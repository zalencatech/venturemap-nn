"""Preprocessing, written as a small PyTorch module.

Because it is a module, the preprocessing is saved *inside* the final model: the model that
MLflow stores takes the four raw columns and does the imputing, log transforms and scaling
itself. No separate scaler file and no project code is needed to use it later.
"""

import numpy as np
import torch
from torch import nn

from src import config

LOG_COLUMN = config.FEATURES.index("gdp_per_capita_usd")      # skewed, 100s to 100,000s -> log1p
ASINH_COLUMN = config.FEATURES.index("inflation_pct")         # extreme values, can be negative -> arcsinh


def _reshape_numpy(values):
    """The same transforms as in the module below, for fitting the mean and spread."""
    values = values.copy()
    values[:, LOG_COLUMN] = np.log1p(values[:, LOG_COLUMN])
    values[:, ASINH_COLUMN] = np.arcsinh(values[:, ASINH_COLUMN])
    return values


class Preprocessing(nn.Module):
    """raw features -> fill gaps with the training median -> log-like transform -> standardise."""

    def __init__(self, medians, mean, std):
        super().__init__()
        n = len(config.FEATURES)
        log_mask = torch.zeros(n, dtype=torch.bool)
        log_mask[LOG_COLUMN] = True
        asinh_mask = torch.zeros(n, dtype=torch.bool)
        asinh_mask[ASINH_COLUMN] = True
        self.register_buffer("log_mask", log_mask)
        self.register_buffer("asinh_mask", asinh_mask)
        self.register_buffer("medians", torch.as_tensor(medians, dtype=torch.float32))
        self.register_buffer("mean", torch.as_tensor(mean, dtype=torch.float32))
        self.register_buffer("std", torch.as_tensor(std, dtype=torch.float32))

    def forward(self, x):
        x = torch.where(torch.isnan(x), self.medians, x)
        x = torch.where(self.log_mask, torch.log1p(x), x)
        x = torch.where(self.asinh_mask, torch.asinh(x), x)
        return (x - self.mean) / self.std


def fit_preprocessing(X):
    """Learn medians, mean and spread from the training rows only (never from test rows)."""
    values = X[config.FEATURES].to_numpy(dtype=np.float64)
    medians = np.nanmedian(values, axis=0)
    filled = np.where(np.isnan(values), medians, values)
    reshaped = _reshape_numpy(filled)
    mean = reshaped.mean(axis=0)
    std = reshaped.std(axis=0)
    std = np.where(std == 0, 1.0, std)             # a constant column must not divide by zero
    return Preprocessing(medians, mean, std)


def to_tensor(X):
    """DataFrame (or array) of raw features -> float tensor. Missing values stay as NaN."""
    values = X[config.FEATURES].to_numpy(dtype=np.float32) if hasattr(X, "columns") else np.asarray(X, dtype=np.float32)
    return torch.from_numpy(values)
