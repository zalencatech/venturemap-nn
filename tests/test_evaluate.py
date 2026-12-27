import numpy as np

from src import config
from src.data import drop_missing_target, features_and_target, split_by_country
from src.evaluate import (baseline_metrics, errors_by_country, importance_table,
                          leave_one_country_out, prediction_table, reference_gbm_metrics,
                          seed_stability, whatif_grid)
from src.train import predict, train_network
from tests.helpers import FAST_PARAMS, make_synthetic_dataset

STRONG = {**FAST_PARAMS, "epochs": 120, "hidden_units": 16}


def _setup():
    df, _ = drop_missing_target(make_synthetic_dataset())
    train, test = split_by_country(df)
    return df, train, test


def test_baseline_predicts_the_training_mean():
    _, train, test = _setup()
    X_train, y_train = features_and_target(train)
    X_test, y_test = features_and_target(test)
    metrics = baseline_metrics(X_train, y_train, X_test, y_test)
    expected = float(np.abs(y_test - y_train.mean()).mean())
    assert abs(metrics["mae"] - expected) < 1e-9


def test_reference_gbm_returns_the_three_metrics():
    _, train, test = _setup()
    X_train, y_train = features_and_target(train)
    X_test, y_test = features_and_target(test)
    metrics = reference_gbm_metrics(X_train, y_train, X_test, y_test)
    assert set(metrics) == {"mae", "rmse", "r2"}


def test_prediction_table_and_errors_by_country():
    _, train, test = _setup()
    table = prediction_table(test, np.zeros(len(test)))
    assert (table["error"] == -table["actual"]).all()
    errors = errors_by_country(table)
    assert errors["mae"].is_monotonic_decreasing
    assert errors["rows"].sum() == len(test)


def test_gdp_matters_more_than_noise_columns():
    _, train, test = _setup()
    X_train, y_train = features_and_target(train)
    X_test, y_test = features_and_target(test)
    model, _ = train_network(STRONG, X_train, y_train)
    table = importance_table(model, X_test, y_test, repeats=5)
    assert table[0]["feature"] in {"gdp_per_capita_usd", "year"}
    assert {row["feature"] for row in table} == set(config.FEATURES)


def test_leave_one_country_out_gives_a_prediction_for_every_row():
    df, _, _ = _setup()
    X, y = features_and_target(df)
    predictions = leave_one_country_out(FAST_PARAMS, X, y, df[config.GROUP_COLUMN])
    assert len(predictions) == len(df)
    assert np.isfinite(predictions).all()


def test_seed_stability_reports_one_score_per_seed():
    _, train, test = _setup()
    result = seed_stability(FAST_PARAMS, train, test, [1, 2, 3])
    assert len(result["test_mae"]) == 3
    assert result["min"] <= result["mean"] <= result["max"]


def test_whatif_grid_has_one_prediction_per_combination():
    _, train, _ = _setup()
    X, y = features_and_target(train)
    model, _ = train_network(FAST_PARAMS, X, y)
    grid = whatif_grid(model, train)
    expected = 1
    for name in grid["order"]:
        expected *= len(grid["grids"][name])
    assert len(grid["predictions"]) == expected
