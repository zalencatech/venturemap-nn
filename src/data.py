"""Loading the dataset and splitting it into training and test countries."""

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from src import config

REQUIRED_COLUMNS = sorted(set(config.ID_COLUMNS + config.FEATURES + [config.TARGET]))


def load_dataset(path=None):
    """Read the CSV and check that every column we need is present."""
    path = path or config.DATA_PATH
    df = pd.read_csv(path)

    missing = [column for column in REQUIRED_COLUMNS if column not in df.columns]
    if missing:
        raise ValueError(f"{path} is missing required columns: {missing}")
    return df


def drop_missing_target(df):
    """
    Rows without a known internet-use value cannot be used to train or score a model.
    Missing values in the *features* are kept: the pipeline fills them in later.
    Returns (rows_with_target, number_of_rows_dropped).
    """
    known = df[df[config.TARGET].notna()].reset_index(drop=True)
    return known, len(df) - len(known)


def split_by_country(df, test_size=None, random_state=None):
    """
    Hold out whole countries for the final test.

    A random row split would put 2015-2020 of Pakistan in training and 2021-2024 in the
    test set; the model would then "know" Pakistan and the test score would look too good.
    GroupShuffleSplit keeps every row of a country on one side of the split.
    """
    test_size = config.TEST_SIZE if test_size is None else test_size
    random_state = config.RANDOM_STATE if random_state is None else random_state

    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    train_index, test_index = next(splitter.split(df, groups=df[config.GROUP_COLUMN]))
    return df.iloc[train_index].reset_index(drop=True), df.iloc[test_index].reset_index(drop=True)


def features_and_target(df):
    return df[config.FEATURES], df[config.TARGET]


def describe_split(train_df, test_df):
    """Small summary of the split (used in the results file)."""
    return {
        "method": "GroupShuffleSplit by country",
        "test_size": config.TEST_SIZE,
        "random_state": config.RANDOM_STATE,
        "n_train_rows": int(len(train_df)),
        "n_test_rows": int(len(test_df)),
        "train_countries": sorted(train_df["country_name"].unique().tolist()),
        "test_countries": sorted(test_df["country_name"].unique().tolist()),
    }
