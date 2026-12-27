"""Hyperparameter search with Optuna. Every trial is also logged to MLflow."""

import time

import mlflow
import optuna
from mlflow.entities import Metric
from mlflow.tracking import MlflowClient
from optuna.importance import FanovaImportanceEvaluator

from src import config
from src.train import cross_validate

optuna.logging.set_verbosity(optuna.logging.WARNING)


def suggest_params(trial):
    """The search space: what Optuna is allowed to change between trials."""
    return {
        "n_layers": trial.suggest_int("n_layers", 1, 3),
        "hidden_units": trial.suggest_categorical("hidden_units", [8, 16, 32, 64]),
        "dropout": trial.suggest_float("dropout", 0.0, 0.3, step=0.05),
        "learning_rate": trial.suggest_float("learning_rate", 1e-3, 3e-2, log=True),
        "weight_decay": trial.suggest_float("weight_decay", 1e-6, 1e-2, log=True),
        "batch_size": trial.suggest_categorical("batch_size", [32, 64, 128]),
        "epochs": trial.suggest_int("epochs", 100, 250, step=50),
        "loss": trial.suggest_categorical("loss", ["mse", "huber"]),
    }


def _log_trial_to_mlflow(trial_number, params, result, seconds):
    """One child run per trial: its settings, its scores and the loss curves of fold 1."""
    with mlflow.start_run(run_name=f"trial-{trial_number:02d}", nested=True) as run:
        mlflow.set_tag("kind", "optuna-trial")
        mlflow.log_params(params)
        mlflow.log_metrics({
            "cv_mae": result["cv_mae"],
            "cv_mae_std": result["cv_mae_std"],
            "cv_rmse": result["cv_rmse"],
            "cv_r2": result["cv_r2"],
            "seconds": seconds,
        })
        for number, value in enumerate(result["fold_mae"], start=1):
            mlflow.log_metric(f"fold_{number}_mae", value)

        # per-epoch curves in one request instead of hundreds
        now = int(time.time() * 1000)
        curves = result["curves"]
        batch = [Metric("train_loss", float(v), now, step) for step, v in enumerate(curves["train_loss"], start=1)]
        batch += [Metric("val_mae", float(v), now, step) for step, v in enumerate(curves["val_mae"], start=1)]
        MlflowClient().log_batch(run.info.run_id, metrics=batch)


def run_study(X, y, groups, n_trials=None, folds=None, seed=None, suggest_fn=None, track=True):
    """
    Optuna looks for the settings with the lowest cross-validated MAE (GroupKFold by country,
    training countries only). The test countries are never used here.
    Returns (study, rows) with one row per trial.
    """
    n_trials = n_trials or config.N_TRIALS
    folds = folds or config.CV_FOLDS
    seed = config.RANDOM_STATE if seed is None else seed
    suggest_fn = suggest_fn or suggest_params

    def objective(trial):
        params = suggest_fn(trial)
        started = time.time()
        result = cross_validate(params, X, y, groups, folds=folds, seed=seed)
        seconds = time.time() - started
        trial.set_user_attr("params", params)       # the complete settings, fixed ones included
        trial.set_user_attr("result", {key: value for key, value in result.items() if key != "curves"})
        trial.set_user_attr("seconds", seconds)
        trial.set_user_attr("curves", result["curves"])
        if track:
            _log_trial_to_mlflow(trial.number, params, result, seconds)
        return result["cv_mae"]

    sampler = optuna.samplers.TPESampler(seed=seed)
    study = optuna.create_study(direction="minimize", sampler=sampler)
    study.optimize(objective, n_trials=n_trials)
    return study, trial_rows(study)


def trial_rows(study):
    """A plain list of dictionaries (one per trial) for tables, JSON and the website."""
    rows, best = [], float("inf")
    for trial in study.trials:
        result = trial.user_attrs["result"]
        best = min(best, result["cv_mae"])
        rows.append({
            "trial": trial.number,
            "params": dict(trial.user_attrs["params"]),
            "cv_mae": result["cv_mae"],
            "cv_mae_std": result["cv_mae_std"],
            "cv_r2": result["cv_r2"],
            "fold_mae": result["fold_mae"],
            "seconds": trial.user_attrs["seconds"],
            "best_so_far": best,
        })
    return rows


def best_params(study):
    return dict(study.best_trial.user_attrs["params"])


def best_trial_curves(study):
    """Loss curves (fold 1) of the best trial."""
    return study.best_trial.user_attrs["curves"]


def parameter_importance(study, seed=None):
    """How much each setting mattered for the score (Optuna's fANOVA estimate)."""
    seed = config.RANDOM_STATE if seed is None else seed
    try:
        importances = optuna.importance.get_param_importances(
            study, evaluator=FanovaImportanceEvaluator(seed=seed))
    except (ValueError, RuntimeError):         # too few trials to estimate
        return []
    return [{"param": name, "importance": float(value)} for name, value in importances.items()]
