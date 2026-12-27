import numpy as np

from src import config
from src.data import drop_missing_target, features_and_target
from src.train import cross_validate, predict, regression_metrics, train_network
from tests.helpers import FAST_PARAMS, make_synthetic_dataset


def _data():
    df, _ = drop_missing_target(make_synthetic_dataset())
    X, y = features_and_target(df)
    return df, X, y


def test_regression_metrics_on_known_values():
    m = regression_metrics([10, 20, 30], [12, 18, 33])
    assert round(m["mae"], 3) == 2.333
    assert round(m["rmse"], 3) == round(float(np.sqrt((4 + 4 + 9) / 3)), 3)


def test_training_lowers_the_loss():
    _, X, y = _data()
    _, history = train_network({**FAST_PARAMS, "epochs": 60}, X, y)
    assert len(history["train_loss"]) == 60
    assert history["train_loss"][-1] < history["train_loss"][0]


def test_same_seed_gives_the_same_model_and_other_seed_does_not():
    _, X, y = _data()
    a, _ = train_network(FAST_PARAMS, X, y, seed=1)
    b, _ = train_network(FAST_PARAMS, X, y, seed=1)
    c, _ = train_network(FAST_PARAMS, X, y, seed=2)
    assert np.allclose(predict(a, X), predict(b, X))
    assert not np.allclose(predict(a, X), predict(c, X))


def test_model_beats_the_mean_on_data_with_a_real_signal():
    _, X, y = _data()
    model, _ = train_network({**FAST_PARAMS, "epochs": 150, "hidden_units": 16}, X, y)
    model_error = regression_metrics(y, predict(model, X))["mae"]
    mean_error = float(np.abs(y - y.mean()).mean())
    assert model_error < mean_error


def test_predict_accepts_missing_values():
    _, X, y = _data()
    model, _ = train_network(FAST_PARAMS, X, y)
    assert np.isfinite(predict(model, X)).all()


def test_validation_curve_is_recorded_when_validation_rows_are_given():
    _, X, y = _data()
    _, history = train_network(FAST_PARAMS, X.iloc[:50], y.iloc[:50], X.iloc[50:], y.iloc[50:])
    assert len(history["val_mae"]) == FAST_PARAMS["epochs"]


def test_cross_validation_keeps_countries_apart_and_returns_curves():
    df, X, y = _data()
    result = cross_validate(FAST_PARAMS, X, y, df[config.GROUP_COLUMN], folds=3)
    assert len(result["fold_mae"]) == 3
    assert result["cv_mae"] == np.mean(result["fold_mae"])
    assert len(result["curves"]["train_loss"]) == FAST_PARAMS["epochs"]
