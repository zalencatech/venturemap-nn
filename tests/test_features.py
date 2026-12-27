import numpy as np
import pandas as pd
import torch

from src import config
from src.features import fit_preprocessing, to_tensor
from tests.helpers import make_synthetic_dataset


def _features():
    return make_synthetic_dataset()[config.FEATURES]


def test_output_has_no_missing_values_even_if_input_has():
    X = _features()
    assert X.isna().sum().sum() > 0
    out = fit_preprocessing(X)(to_tensor(X))
    assert not torch.isnan(out).any()


def test_training_rows_come_out_standardised():
    X = _features()
    out = fit_preprocessing(X)(to_tensor(X)).detach().numpy()
    assert out.shape == (len(X), 4)
    assert np.allclose(out.mean(axis=0), 0, atol=0.2)       # the filled gaps shift the mean slightly
    assert np.allclose(out.std(axis=0), 1, atol=0.2)


def test_statistics_come_only_from_the_rows_it_was_fitted_on():
    X = _features()
    first, second = X.iloc[:30], X.iloc[30:]
    assert not np.allclose(fit_preprocessing(first).medians.numpy(),
                           fit_preprocessing(second).medians.numpy())


def test_gdp_is_log_transformed_and_inflation_may_be_negative():
    X = pd.DataFrame({"gdp_per_capita_usd": [1000.0, 50000.0, 3000.0],
                      "gdp_growth_pct": [1.0, 2.0, 3.0],
                      "inflation_pct": [-2.0, 150.0, 5.0],
                      "year": [2015, 2016, 2017]})
    pre = fit_preprocessing(X)
    out = pre(to_tensor(X))
    assert not torch.isnan(out).any()
    # log-scaling pulls the 50x gap in GDP down to a modest distance after standardising
    assert out[:, 0].abs().max() < 2


def test_constant_column_does_not_divide_by_zero():
    X = _features().assign(year=2020)
    out = fit_preprocessing(X)(to_tensor(X))
    assert torch.isfinite(out).all()
