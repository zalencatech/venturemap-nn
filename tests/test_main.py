import json

import mlflow

from main import run_project
from src.tracking import load_registered_model
from tests.helpers import fast_suggest, make_synthetic_dataset


def test_whole_project_runs_end_to_end_on_small_data(tmp_path):
    csv = tmp_path / "data.csv"
    make_synthetic_dataset().to_csv(csv, index=False)

    results = run_project(
        data_path=csv,
        tracking_uri="sqlite:///" + (tmp_path / "mlflow.db").as_posix(),
        artifact_dir=tmp_path / "artifacts",
        metrics_path=tmp_path / "metrics.json",
        results_path=tmp_path / "results.json",
        runs_path=tmp_path / "runs.csv",
        n_trials=3, folds=3, suggest_fn=fast_suggest, seed_list=(1, 2),
    )

    # the four checklist items are all present
    assert results["checklist"]["pytorch_trains"]["last_epoch_loss"] < results["checklist"]["pytorch_trains"]["first_epoch_loss"]
    assert results["checklist"]["mlflow_runs"]["trial_runs"] == 3
    assert results["checklist"]["final_model_logged"]["reload"]["identical_predictions"] is True
    assert results["mlflow"]["runs_total"] == 3 + 4          # trials + baseline, gbm, study, final

    # files were written, and the JSON is valid
    assert json.loads((tmp_path / "results.json").read_text())["comparison"][2]["kind"] == "final"
    assert (tmp_path / "metrics.json").exists()
    assert len((tmp_path / "runs.csv").read_text().splitlines()) == 8

    # the registered model can be loaded again
    assert load_registered_model() is not None
    mlflow.end_run()
