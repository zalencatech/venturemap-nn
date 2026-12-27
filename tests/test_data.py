import pytest

from src import config
from src.data import (describe_split, drop_missing_target, features_and_target,
                      load_dataset, split_by_country)
from tests.helpers import make_synthetic_dataset


def test_load_dataset_reads_a_valid_csv(tmp_path):
    path = tmp_path / "data.csv"
    make_synthetic_dataset().to_csv(path, index=False)
    assert len(load_dataset(path)) == 72


def test_load_dataset_rejects_missing_columns(tmp_path):
    path = tmp_path / "data.csv"
    make_synthetic_dataset().drop(columns=["inflation_pct"]).to_csv(path, index=False)
    with pytest.raises(ValueError):
        load_dataset(path)


def test_drop_missing_target_keeps_missing_features():
    df = make_synthetic_dataset()
    known, dropped = drop_missing_target(df)
    assert dropped == 1
    assert known[config.TARGET].notna().all()
    assert known["inflation_pct"].isna().sum() == 1      # feature gaps stay for the imputer


def test_split_keeps_every_country_on_one_side():
    df = make_synthetic_dataset()
    train, test = split_by_country(df)
    assert set(train["country_code"]).isdisjoint(set(test["country_code"]))
    assert len(train) + len(test) == len(df)
    assert test["country_code"].nunique() == 3            # 20 % of 12 countries, rounded up


def test_split_is_reproducible():
    df = make_synthetic_dataset()
    first = split_by_country(df)[1]["country_code"].unique()
    second = split_by_country(df)[1]["country_code"].unique()
    assert list(first) == list(second)


def test_features_and_target_columns():
    X, y = features_and_target(make_synthetic_dataset())
    assert list(X.columns) == config.FEATURES
    assert y.name == config.TARGET


def test_describe_split_lists_disjoint_countries():
    train, test = split_by_country(make_synthetic_dataset())
    info = describe_split(train, test)
    assert set(info["train_countries"]).isdisjoint(info["test_countries"])
