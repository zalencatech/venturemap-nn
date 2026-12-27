"""Scoring the final model: baselines, importance, robustness checks and what-if predictions."""

import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import Pipeline

from src import config
from src.data import features_and_target
from src.train import predict, regression_metrics, train_network


def baseline_metrics(X_train, y_train, X_test, y_test):
    """Always predict the average internet use of the training countries."""
    baseline = DummyRegressor(strategy="mean").fit(X_train, y_train)
    return regression_metrics(y_test, baseline.predict(X_test))


def reference_gbm_metrics(X_train, y_train, X_test, y_test, params=None):
    """
    The Project 2 model (gradient boosting with its tuned settings), fitted again on the
    same training countries and scored on the same test countries.
    """
    params = params or config.REFERENCE_GBM_PARAMS
    model = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("model", GradientBoostingRegressor(random_state=config.RANDOM_STATE, **params)),
    ]).fit(X_train, y_train)
    return regression_metrics(y_test, model.predict(X_test))


def prediction_table(df, y_pred):
    """Actual vs predicted value for every row of df."""
    table = df[config.ID_COLUMNS].copy()
    table["actual"] = df[config.TARGET].to_numpy()
    table["predicted"] = np.asarray(y_pred)
    table["error"] = table["predicted"] - table["actual"]
    return table.reset_index(drop=True)


def errors_by_country(table):
    """Mean absolute error per country, worst first."""
    grouped = table.assign(abs_error=table["error"].abs()).groupby(["country_code", "country_name"])
    result = grouped.agg(mae=("abs_error", "mean"), rows=("abs_error", "size")).reset_index()
    return result.sort_values("mae", ascending=False).reset_index(drop=True)


def importance_table(model, X_test, y_test, repeats=30, seed=None):
    """
    Permutation importance on the test set: shuffle one feature at a time and see how much
    the error grows. A bigger increase means the network relies more on that feature.
    """
    rng = np.random.default_rng(config.RANDOM_STATE if seed is None else seed)
    y_true = np.asarray(y_test, dtype=float)
    base_error = np.abs(predict(model, X_test) - y_true).mean()

    rows = []
    for feature in config.FEATURES:
        increases = []
        for _ in range(repeats):
            shuffled = X_test.copy()
            shuffled[feature] = rng.permutation(shuffled[feature].to_numpy())
            increases.append(np.abs(predict(model, shuffled) - y_true).mean() - base_error)
        rows.append({
            "feature": feature,
            "label": config.FEATURE_LABELS.get(feature, feature),
            "mae_increase": float(np.mean(increases)),
            "std": float(np.std(increases)),
        })
    return sorted(rows, key=lambda row: row["mae_increase"], reverse=True)


def leave_one_country_out(params, X, y, groups, seed=None):
    """
    Robustness check: predict every country with a network trained on the other countries.
    The settings were chosen using the training countries only.
    """
    predictions = np.zeros(len(X))
    for train_index, held_out in LeaveOneGroupOut().split(X, y, groups):
        model, _ = train_network(params, X.iloc[train_index], y.iloc[train_index], seed=seed)
        predictions[held_out] = predict(model, X.iloc[held_out])
    return predictions


def seed_stability(params, train_df, test_df, seeds):
    """
    A neural network starts from random weights, so its score changes a little with the seed.
    Train it with several seeds and report the test MAE of each. This is only a measure of
    spread: the model we ship always uses the fixed seed from config.
    """
    X_train, y_train = features_and_target(train_df)
    X_test, y_test = features_and_target(test_df)
    maes = []
    for seed in seeds:
        model, _ = train_network(params, X_train, y_train, seed=seed)
        maes.append(regression_metrics(y_test, predict(model, X_test))["mae"])
    return {"seeds": list(seeds), "test_mae": maes,
            "mean": float(np.mean(maes)), "std": float(np.std(maes)),
            "min": float(np.min(maes)), "max": float(np.max(maes))}


def whatif_grid(model, reference_df):
    """
    Predictions of the final model on a grid of inputs, for the website's what-if explorer.
    GDP per capita and year take many values; growth and inflation take five typical values
    (10th to 90th percentile of the data). Every number is the model's own output.
    """
    gdp_low, gdp_high = reference_df["gdp_per_capita_usd"].quantile([0.05, 0.95])
    grids = {
        "gdp_per_capita_usd": [float(round(v, -2)) for v in np.geomspace(gdp_low, gdp_high, 24)],
        "year": sorted(int(y) for y in reference_df["year"].unique()),
        "gdp_growth_pct": [float(round(v, 1)) for v in reference_df["gdp_growth_pct"].quantile([0.1, 0.25, 0.5, 0.75, 0.9])],
        "inflation_pct": [float(round(v, 1)) for v in reference_df["inflation_pct"].quantile([0.1, 0.25, 0.5, 0.75, 0.9])],
    }
    # the order of the nested loops must match how the website reads the flat list
    rows = [
        {"gdp_per_capita_usd": g, "year": y, "gdp_growth_pct": gr, "inflation_pct": inf}
        for g in grids["gdp_per_capita_usd"]
        for y in grids["year"]
        for gr in grids["gdp_growth_pct"]
        for inf in grids["inflation_pct"]
    ]
    frame = pd.DataFrame(rows)[config.FEATURES]
    predictions = predict(model, frame)
    return {
        "order": ["gdp_per_capita_usd", "year", "gdp_growth_pct", "inflation_pct"],
        "grids": grids,
        "predictions": [round(float(p), 2) for p in predictions],
    }
