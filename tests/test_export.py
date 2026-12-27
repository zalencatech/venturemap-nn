import json

import pytest

from src.export_results import write_json


def test_write_json_creates_folders_and_valid_json(tmp_path):
    path = write_json({"a": 1.5}, tmp_path / "deep" / "out.json")
    assert json.loads(path.read_text()) == {"a": 1.5}


def test_write_json_refuses_nan(tmp_path):
    with pytest.raises(ValueError):
        write_json({"a": float("nan")}, tmp_path / "out.json")
