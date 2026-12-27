"""Collects every result into one JSON file that the website reads."""

import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import mlflow
import optuna
import torch

from src import config


def _round(value, digits=3):
    return None if value is None else round(float(value), digits)


def _metrics(values):
    return {key: _round(value) for key, value in values.items()}


def _prediction_rows(table):
    return [
        {
            "country_code": row.country_code,
            "country_name": row.country_name,
            "year": int(row.year),
            "actual": _round(row.actual, 2),
            "predicted": _round(row.predicted, 2),
        }
        for row in table.itertuples()
    ]


def build_results(*, dataset_info, split_info, params, architecture, trials, folds,
                  param_importance, best_curves, final_curve, test_metrics, baseline,
                  reference, seed_spread, table, country_errors, importance,
                  loco_table, loco_metrics, tracking, reload_check, whatif, seconds):
    """Assemble the dictionary that is written to JSON. Only values computed by the pipeline go in."""
    best = min(trials, key=lambda row: row["cv_mae"])
    run_kinds = tracking["runs_by_kind"]

    return {
        "metadata": {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "torch_version": torch.__version__.split("+")[0],
            "mlflow_version": mlflow.__version__,
            "optuna_version": optuna.__version__,
            "python_version": platform.python_version(),
            "target": config.TARGET,
            "features": config.FEATURES,
            "feature_labels": config.FEATURE_LABELS,
            "data_source": "World Bank WDI via our VentureMap ETL pipeline (project 1)",
            "run_seconds": _round(seconds, 1),
        },
        "dataset": dataset_info,
        "split": split_info,
        "checklist": {
            "own_laptop": {"device": "cpu", "python": platform.python_version(),
                           "run_seconds": _round(seconds, 1), "command": "python main.py"},
            "pytorch_trains": {
                "parameters": architecture["parameters"],
                "optimizer": "Adam",
                "epochs": int(params["epochs"]),
                "first_epoch_loss": _round(final_curve[0], 4),
                "last_epoch_loss": _round(final_curve[-1], 4),
            },
            "mlflow_runs": {
                "experiment": config.EXPERIMENT_NAME,
                "runs_total": tracking["runs_total"],
                "trial_runs": run_kinds.get("optuna-trial", 0),
                "store": "SQLite file (mlflow.db)",
                "ui_command": "mlflow ui --backend-store-uri sqlite:///mlflow.db",
            },
            "final_model_logged": {
                "registered_name": tracking["registered"]["name"],
                "version": tracking["registered"]["version"],
                "alias": tracking["registered"]["alias"],
                "reload": reload_check,
            },
            "tuning": {
                "tool": "Optuna (TPE sampler)",
                "trials": len(trials),
                "cv": "GroupKFold by country",
                "folds": folds,
                "best_trial": best["trial"],
                "best_cv_mae": _round(best["cv_mae"]),
            },
        },
        "final_model": {
            "params": params,
            "architecture": architecture,
            "test": _metrics(test_metrics),
            "baseline_test": _metrics(baseline),
            "reference_gbm_test": _metrics(reference),
            "seed_spread": {key: ([_round(v) for v in value] if isinstance(value, list) else _round(value))
                            for key, value in seed_spread.items()},
        },
        "comparison": [
            {"name": "Mean baseline", "kind": "baseline", **_metrics(baseline)},
            {"name": "Gradient boosting (project 2)", "kind": "reference", **_metrics(reference)},
            {"name": "Neural network (project 3)", "kind": "final", **_metrics(test_metrics)},
        ],
        "trials": [
            {
                "trial": row["trial"],
                "params": row["params"],
                "cv_mae": _round(row["cv_mae"]),
                "cv_mae_std": _round(row["cv_mae_std"]),
                "cv_r2": _round(row["cv_r2"]),
                "best_so_far": _round(row["best_so_far"]),
                "seconds": _round(row["seconds"], 1),
            }
            for row in trials
        ],
        "param_importance": [{"param": row["param"], "importance": _round(row["importance"])}
                             for row in param_importance],
        "curves": {
            "best_trial_fold1": {
                "train_loss": [_round(v, 4) for v in best_curves["train_loss"]],
                "val_mae": [_round(v, 3) for v in best_curves["val_mae"]],
            },
            "final_model": {"train_loss": [_round(v, 4) for v in final_curve]},
        },
        "mlflow": {
            "experiment": config.EXPERIMENT_NAME,
            "registered_model": tracking["registered"],
            "runs_by_kind": run_kinds,
            "runs_total": tracking["runs_total"],
            "key_runs": tracking["key_runs"],
        },
        "test_predictions": _prediction_rows(table),
        "test_errors_by_country": [
            {"country": row.country_name, "mae": _round(row.mae, 2), "rows": int(row.rows)}
            for row in country_errors.itertuples()
        ],
        "feature_importance": [
            {**row, "mae_increase": _round(row["mae_increase"]), "std": _round(row["std"])}
            for row in importance
        ],
        "leave_one_country_out": {
            "metrics": _metrics(loco_metrics),
            "predictions": _prediction_rows(loco_table),
        },
        "whatif": whatif,
    }


def write_json(data, path):
    """allow_nan=False raises an error instead of writing invalid JSON."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=1, allow_nan=False)
    return path
