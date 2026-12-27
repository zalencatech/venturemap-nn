"""
SYNTHETIC data for the unit tests only - not real World Bank numbers.
It copies the shape of our dataset so the tests can run quickly and offline.
"""

import numpy as np
import pandas as pd


def make_synthetic_dataset(n_countries=12, first_year=2015, n_years=6, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_countries):
        base_income = float(rng.uniform(1500, 60000))
        for step in range(n_years):
            year = first_year + step
            gdp = base_income * (1 + 0.02 * step)
            internet = 15 * np.log10(gdp) + 3 * step - 10 + rng.normal(0, 2)
            rows.append({
                "country_code": f"C{i:02d}",
                "country_name": f"Testland {i}",
                "year": year,
                "gdp_growth_pct": float(rng.normal(3, 2)),
                "inflation_pct": float(rng.normal(5, 4)),
                "gdp_per_capita_usd": float(gdp),
                "internet_users_pct": float(np.clip(internet, 0, 100)),
            })
    df = pd.DataFrame(rows)
    # a few gaps, like the real data
    df.loc[3, "inflation_pct"] = np.nan
    df.loc[10, "gdp_growth_pct"] = np.nan
    df.loc[20, "internet_users_pct"] = np.nan
    return df


# Small, quick network settings so the tests run in seconds.
FAST_PARAMS = {
    "n_layers": 1, "hidden_units": 8, "dropout": 0.0, "learning_rate": 0.01,
    "weight_decay": 1e-5, "batch_size": 32, "epochs": 15, "loss": "mse",
}


def fast_suggest(trial):
    """A tiny search space for tests (few epochs)."""
    return {
        "n_layers": trial.suggest_int("n_layers", 1, 2),
        "hidden_units": trial.suggest_categorical("hidden_units", [4, 8]),
        "dropout": 0.0,
        "learning_rate": trial.suggest_float("learning_rate", 1e-3, 3e-2, log=True),
        "weight_decay": 1e-5,
        "batch_size": 32,
        "epochs": 10,
        "loss": trial.suggest_categorical("loss", ["mse", "huber"]),
    }
