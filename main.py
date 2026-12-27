"""
Runs the whole project:  python main.py

load data -> split by country -> Optuna search (every trial logged to MLflow) ->
train the final network -> score once on the test countries -> log and register the model
in MLflow -> reload it and compare -> write the results for the website

Afterwards, look at the runs with:   mlflow ui --backend-store-uri sqlite:///mlflow.db
"""

import json
import time
from pathlib import Path

import mlflow
import numpy as np
from mlflow.entities import Metric
from mlflow.tracking import MlflowClient

from src import config
from src.data import (describe_split, drop_missing_target, features_and_target,
                      load_dataset, split_by_country)
from src.evaluate import (baseline_metrics, errors_by_country, importance_table,
                          leave_one_country_out, prediction_table, reference_gbm_metrics,
                          seed_stability, whatif_grid)
from src.export_results import build_results, write_json
from src.model import describe_architecture
from src.tracking import check_reload, log_final_model, runs_table, setup_tracking
from src.train import predict, regression_metrics, train_network
from src.tuning import (best_params, best_trial_curves, parameter_importance, run_study)


def _log_simple_run(name, kind, metrics, params=None):
    """A short run for something that is not a network (the baseline and the Project 2 model)."""
    with mlflow.start_run(run_name=name):
        mlflow.set_tag("kind", kind)
        if params:
            mlflow.log_params(params)
        mlflow.log_metrics({f"test_{key}": value for key, value in metrics.items()})


def _number(value):
    return None if value is None or np.isnan(value) else round(float(value), 3)


def _summarise_runs(table):
    """Counts and the runs that matter (everything except single trials), taken from MLflow itself."""
    kinds = table["tags.kind"].fillna("other").value_counts()
    main_runs = table[table["tags.kind"] != "optuna-trial"].sort_values("start_time")
    key_runs = [
        {
            "name": row["tags.mlflow.runName"],
            "kind": row["tags.kind"],
            "test_mae": _number(row.get("metrics.test_mae")),
            "best_cv_mae": _number(row.get("metrics.best_cv_mae")),
        }
        for _, row in main_runs.iterrows()
    ]
    return {"runs_total": int(len(table)),
            "runs_by_kind": {key: int(value) for key, value in kinds.items()},
            "key_runs": key_runs}


def run_project(data_path=None, tracking_uri=None, artifact_dir=None, metrics_path=None,
                results_path=None, runs_path=None, n_trials=None, folds=None,
                suggest_fn=None, seed_list=(1, 2, 3, 4, 5)):
    started = time.time()
    folds = folds or config.CV_FOLDS

    # 1. data
    raw = load_dataset(data_path)
    df, dropped = drop_missing_target(raw)
    train_df, test_df = split_by_country(df)
    X_train, y_train = features_and_target(train_df)
    X_test, y_test = features_and_target(test_df)
    X_all, y_all = features_and_target(df)
    print(f"Rows: {len(raw)} loaded, {dropped} without a target dropped, "
          f"{len(train_df)} train / {len(test_df)} test")

    setup_tracking(tracking_uri, artifact_dir)

    # 2. the two comparison models, each logged as a run
    baseline = baseline_metrics(X_train, y_train, X_test, y_test)
    reference = reference_gbm_metrics(X_train, y_train, X_test, y_test)
    _log_simple_run("baseline-mean", "baseline", baseline)
    _log_simple_run("gradient-boosting-project2", "reference", reference, config.REFERENCE_GBM_PARAMS)

    # 3. Optuna study: a parent run with one child run per trial
    with mlflow.start_run(run_name="optuna-study"):
        mlflow.set_tag("kind", "optuna-study")
        mlflow.log_params({"n_trials": n_trials or config.N_TRIALS, "cv_folds": folds,
                           "cv": "GroupKFold by country", "sampler": "TPE",
                           "seed": config.RANDOM_STATE})
        study, trials = run_study(X_train, y_train, train_df[config.GROUP_COLUMN],
                                  n_trials=n_trials, folds=folds, suggest_fn=suggest_fn)
        params = best_params(study)
        mlflow.log_metric("best_cv_mae", study.best_value)
        mlflow.log_params({f"best_{key}": value for key, value in params.items()})
        importance_of_settings = parameter_importance(study)
    best_curves = best_trial_curves(study)
    print(f"Best trial {study.best_trial.number}: CV MAE {study.best_value:.2f}  {params}")

    # 4. final network on all training countries, one score on the test countries
    with mlflow.start_run(run_name="final-model") as final_run:
        mlflow.set_tag("kind", "final-model")
        mlflow.log_params(params)
        mlflow.log_param("seed", config.RANDOM_STATE)

        model, history = train_network(params, X_train, y_train)
        now = int(time.time() * 1000)
        MlflowClient().log_batch(final_run.info.run_id, metrics=[
            Metric("train_loss", float(v), now, step) for step, v in enumerate(history["train_loss"], start=1)])

        test_predictions = predict(model, X_test)
        test_metrics = regression_metrics(y_test, test_predictions)
        mlflow.log_metrics({f"test_{key}": value for key, value in test_metrics.items()})
        mlflow.log_metric("best_cv_mae", study.best_value)
        print(f"Test MAE {test_metrics['mae']:.2f}  R2 {test_metrics['r2']:.2f}   "
              f"(baseline MAE {baseline['mae']:.2f}, project 2 model {reference['mae']:.2f})")

        # 5. log the model, register it and reload it
        registered = log_final_model(model, X_train)
        reload_check = check_reload(model, X_test)
        mlflow.log_metric("reload_identical", float(reload_check["identical_predictions"]))
        print(f"Registered {registered['name']} v{registered['version']}; "
              f"reload identical = {reload_check['identical_predictions']}")

        # 6. extra analysis for the website
        importance = importance_table(model, X_test, y_test)
        loco = leave_one_country_out(params, X_all, y_all, df[config.GROUP_COLUMN])
        loco_table = prediction_table(df, loco)
        loco_metrics = regression_metrics(y_all, loco)
        spread = seed_stability(params, train_df, test_df, list(seed_list))
        mlflow.log_metrics({"loco_mae": loco_metrics["mae"], "seed_test_mae_mean": spread["mean"],
                            "seed_test_mae_std": spread["std"]})
        whatif = whatif_grid(model, train_df)

    # 7. runs table straight from MLflow
    table = runs_table()
    summary = _summarise_runs(table)
    summary["registered"] = registered
    runs_file = Path(runs_path or config.RUNS_TABLE_PATH)
    runs_file.parent.mkdir(parents=True, exist_ok=True)
    keep = [c for c in table.columns if c.startswith(("metrics.", "params.")) or c in
            ("run_id", "tags.mlflow.runName", "tags.kind", "status")]
    table[keep].to_csv(runs_file, index=False)

    architecture = describe_architecture(params)
    results = build_results(
        dataset_info={
            "rows_loaded": int(len(raw)),
            "rows_used": int(len(df)),
            "rows_dropped_no_target": int(dropped),
            "countries": int(df[config.GROUP_COLUMN].nunique()),
            "years": [int(df["year"].min()), int(df["year"].max())],
            "missing_feature_values": {f: int(df[f].isna().sum()) for f in config.FEATURES},
        },
        split_info=describe_split(train_df, test_df),
        params=params, architecture=architecture, trials=trials, folds=folds,
        param_importance=importance_of_settings, best_curves=best_curves,
        final_curve=history["train_loss"], test_metrics=test_metrics, baseline=baseline,
        reference=reference, seed_spread=spread,
        table=prediction_table(test_df, test_predictions),
        country_errors=errors_by_country(prediction_table(test_df, test_predictions)),
        importance=importance, loco_table=loco_table, loco_metrics=loco_metrics,
        tracking=summary, reload_check=reload_check, whatif=whatif,
        seconds=time.time() - started,
    )

    metrics_file = Path(metrics_path or config.METRICS_PATH)
    metrics_file.parent.mkdir(parents=True, exist_ok=True)
    metrics_file.write_text(json.dumps({
        "final_model": results["final_model"],
        "tuning": results["checklist"]["tuning"],
        "leave_one_country_out": results["leave_one_country_out"]["metrics"],
        "mlflow": results["checklist"]["final_model_logged"],
    }, indent=2), encoding="utf-8")
    write_json(results, results_path or config.WEB_RESULTS_PATH)
    print(f"Results written. Total {time.time() - started:.0f} s")
    return results


if __name__ == "__main__":
    run_project()
