import mlflow
import pytest

from src.data import drop_missing_target, features_and_target
from src.tracking import (check_reload, load_registered_model, log_final_model, runs_table,
                          setup_tracking)
from src.train import predict, train_network
from tests.helpers import FAST_PARAMS, make_synthetic_dataset


@pytest.fixture
def tracking(tmp_path):
    uri = "sqlite:///" + (tmp_path / "mlflow.db").as_posix()
    setup_tracking(uri, tmp_path / "artifacts", "test-experiment")
    yield
    mlflow.end_run()


def _model():
    df, _ = drop_missing_target(make_synthetic_dataset())
    X, y = features_and_target(df)
    model, _ = train_network(FAST_PARAMS, X, y)
    return model, X


def test_logged_model_is_registered_with_an_alias_and_reloads_identically(tracking):
    model, X = _model()
    with mlflow.start_run():
        info = log_final_model(model, X, registered_name="test-model", alias="champion")
    assert info["version"] == 1
    reloaded = load_registered_model("test-model", "champion")
    assert abs(predict(model, X) - predict(reloaded, X)).max() < 1e-4
    assert check_reload(model, X, "test-model", "champion")["identical_predictions"]


def test_reloaded_model_accepts_a_different_number_of_rows(tracking):
    model, X = _model()
    with mlflow.start_run():
        log_final_model(model, X, registered_name="test-model2")
    reloaded = load_registered_model("test-model2")
    assert len(predict(reloaded, X.head(3))) == 3
    assert len(predict(reloaded, X)) == len(X)


def test_runs_table_lists_logged_runs(tracking):
    with mlflow.start_run(run_name="one"):
        mlflow.log_metric("x", 1.0)
    with mlflow.start_run(run_name="two"):
        mlflow.log_metric("x", 2.0)
    table = runs_table("test-experiment")
    assert sorted(table["tags.mlflow.runName"]) == ["one", "two"]
