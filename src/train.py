"""Training loop and country-grouped cross-validation."""

import numpy as np
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
from torch import nn

from src import config
from src.features import fit_preprocessing, to_tensor
from src.model import FullModel, build_network

torch.set_num_threads(1)       # the network is tiny; one thread is faster and fully repeatable


def regression_metrics(y_true, y_pred):
    """MAE and RMSE are in percentage points of internet use; R squared is unit-free."""
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "r2": float(r2_score(y_true, y_pred)),
    }


def _loss_function(name):
    if name == "huber":
        return nn.HuberLoss(delta=1.0)
    return nn.MSELoss()


def train_network(params, X_train, y_train, X_val=None, y_val=None, seed=None):
    """
    Train one network on the given rows and return (model, history).

    The preprocessing and the target scaling are learned from X_train / y_train only.
    If validation rows are given, the history also holds the validation error (in
    percentage points) after every epoch - these are the curves shown in MLflow.
    """
    seed = config.RANDOM_STATE if seed is None else seed
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)

    preprocessing = fit_preprocessing(X_train)
    y_values = np.asarray(y_train, dtype=np.float32)
    y_mean, y_std = float(y_values.mean()), float(y_values.std()) or 1.0

    inputs = preprocessing(to_tensor(X_train)).detach()
    targets = torch.from_numpy((y_values - y_mean) / y_std)

    network = build_network(params)
    optimizer = torch.optim.Adam(network.parameters(), lr=float(params["learning_rate"]),
                                 weight_decay=float(params["weight_decay"]))
    loss_fn = _loss_function(params.get("loss", "mse"))
    batch_size = int(params["batch_size"])

    if X_val is not None:
        val_inputs = preprocessing(to_tensor(X_val)).detach()
        val_true = np.asarray(y_val, dtype=np.float32)

    history = {"train_loss": [], "val_mae": []}
    for _ in range(int(params["epochs"])):
        network.train()
        order = torch.randperm(len(inputs), generator=generator)
        epoch_loss = 0.0
        for start in range(0, len(order), batch_size):
            batch = order[start:start + batch_size]
            if len(batch) < 2:                       # skip a last batch of one row (dropout noise)
                continue
            optimizer.zero_grad()
            loss = loss_fn(network(inputs[batch]), targets[batch])
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * len(batch)
        history["train_loss"].append(epoch_loss / len(order))

        if X_val is not None:
            network.eval()
            with torch.no_grad():
                predicted = network(val_inputs).numpy() * y_std + y_mean
            history["val_mae"].append(float(np.abs(predicted - val_true).mean()))

    network.eval()
    model = FullModel(preprocessing, network, y_mean, y_std).eval()
    return model, history


def predict(model, X):
    """Predictions as a numpy array. Works for a trained model and for a reloaded one."""
    with torch.no_grad():
        return np.asarray(model(to_tensor(X)).detach().numpy(), dtype=np.float64)


def cross_validate(params, X, y, groups, folds=None, seed=None):
    """
    GroupKFold: every country is in the validation part of exactly one fold, so a model is
    always scored on countries it has not seen. Returns the scores and the loss curves of
    the first fold.
    """
    folds = folds or config.CV_FOLDS
    fold_scores, first_curves = [], None
    pooled_true, pooled_pred = [], []

    for number, (fit_index, val_index) in enumerate(GroupKFold(n_splits=folds).split(X, y, groups)):
        X_fit, y_fit = X.iloc[fit_index], y.iloc[fit_index]
        X_val, y_val = X.iloc[val_index], y.iloc[val_index]
        model, history = train_network(params, X_fit, y_fit, X_val, y_val, seed=seed)
        predictions = predict(model, X_val)
        fold_scores.append(regression_metrics(y_val, predictions))
        pooled_true.append(y_val.to_numpy())
        pooled_pred.append(predictions)
        if number == 0:
            first_curves = history

    maes = [score["mae"] for score in fold_scores]
    pooled = regression_metrics(np.concatenate(pooled_true), np.concatenate(pooled_pred))
    return {
        "fold_mae": maes,
        "cv_mae": float(np.mean(maes)),
        "cv_mae_std": float(np.std(maes)),
        "cv_rmse": pooled["rmse"],
        "cv_r2": pooled["r2"],
        "curves": first_curves,
    }
