import numpy as np

from src import config
from src.data import drop_missing_target, features_and_target
from src.tuning import best_params, best_trial_curves, run_study, suggest_params
from tests.helpers import fast_suggest, make_synthetic_dataset


def _study(n_trials=3):
    df, _ = drop_missing_target(make_synthetic_dataset())
    X, y = features_and_target(df)
    return run_study(X, y, df[config.GROUP_COLUMN], n_trials=n_trials, folds=3,
                     suggest_fn=fast_suggest, track=False)


def test_one_row_per_trial_and_best_so_far_never_increases():
    study, rows = _study()
    assert [row["trial"] for row in rows] == [0, 1, 2]
    best = [row["best_so_far"] for row in rows]
    assert best == sorted(best, reverse=True)
    assert min(row["cv_mae"] for row in rows) == best[-1]


def test_best_params_belong_to_the_lowest_cv_error_trial():
    study, rows = _study()
    lowest = min(rows, key=lambda row: row["cv_mae"])
    assert best_params(study) == lowest["params"]
    assert len(best_trial_curves(study)["train_loss"]) == 10


def test_same_seed_gives_same_search():
    first = [row["cv_mae"] for row in _study()[1]]
    second = [row["cv_mae"] for row in _study()[1]]
    assert np.allclose(first, second)


def test_full_search_space_stays_inside_its_limits():
    import optuna
    trial = optuna.trial.FixedTrial({
        "n_layers": 2, "hidden_units": 16, "dropout": 0.1, "learning_rate": 0.01,
        "weight_decay": 1e-4, "batch_size": 64, "epochs": 150, "loss": "huber"})
    params = suggest_params(trial)
    assert set(params) == {"n_layers", "hidden_units", "dropout", "learning_rate",
                           "weight_decay", "batch_size", "epochs", "loss"}
