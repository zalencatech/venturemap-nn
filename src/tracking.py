"""MLflow helpers: set up the experiment, log and register the final model, reload it."""

import mlflow
import mlflow.pytorch
import numpy as np
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient

from src import config
from src.features import to_tensor


def setup_tracking(tracking_uri=None, artifact_dir=None, experiment_name=None):
    """
    Point MLflow at the local SQLite file and make sure the experiment exists.
    The artifact folder (where saved models go) is fixed when the experiment is created.
    """
    mlflow.set_tracking_uri(tracking_uri or config.MLFLOW_TRACKING_URI)
    name = experiment_name or config.EXPERIMENT_NAME
    artifact_dir = artifact_dir or config.MLFLOW_ARTIFACT_DIR

    if mlflow.get_experiment_by_name(name) is None:
        mlflow.create_experiment(name, artifact_location=artifact_dir.resolve().as_uri())
    return mlflow.set_experiment(name)


def log_final_model(model, X_example, registered_name=None, alias=None):
    """
    Save the trained model in the current run and register it.

    The signature records the input (4 raw columns, as float32) and the output. Because the
    preprocessing lives inside the model, the registered model works on raw numbers.
    Returns the registered version number.
    """
    registered_name = registered_name or config.REGISTERED_MODEL_NAME
    alias = alias or config.MODEL_ALIAS

    example = to_tensor(X_example.head(5)).numpy()
    signature = infer_signature(example, np.zeros(len(example), dtype=np.float32))
    info = mlflow.pytorch.log_model(
        model, name="model", input_example=example, signature=signature,
        registered_model_name=registered_name,
    )

    client = MlflowClient()
    version = int(info.registered_model_version)
    client.set_registered_model_alias(registered_name, alias, str(version))
    return {"name": registered_name, "version": version, "alias": alias, "model_uri": info.model_uri}


def load_registered_model(registered_name=None, alias=None):
    """Load the registered model back from MLflow (as a normal PyTorch module)."""
    registered_name = registered_name or config.REGISTERED_MODEL_NAME
    alias = alias or config.MODEL_ALIAS
    return mlflow.pytorch.load_model(f"models:/{registered_name}@{alias}")


def check_reload(model, X_test, registered_name=None, alias=None):
    """
    Load the registered model and compare its predictions with the model we just trained.
    This proves that what MLflow stored is the same model.
    """
    from src.train import predict

    reloaded = load_registered_model(registered_name, alias)
    original = predict(model, X_test)
    again = predict(reloaded, X_test)
    return {
        "identical_predictions": bool(np.allclose(original, again, atol=1e-4)),
        "max_abs_difference": float(np.abs(original - again).max()),
        "rows_compared": int(len(original)),
    }


def runs_table(experiment_name=None):
    """Every run of the experiment as a DataFrame (the same table the MLflow UI shows)."""
    experiment = mlflow.get_experiment_by_name(experiment_name or config.EXPERIMENT_NAME)
    return mlflow.search_runs(experiment_ids=[experiment.experiment_id], output_format="pandas")
