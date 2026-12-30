"""Tests for the reusable functions in etl/."""
import sqlite3

import numpy as np
import pandas as pd
import pytest

from etl.extract import read_csv, read_json
from etl.load import save_to_csv, save_to_database
from etl.transform import (
    convert_dtypes,
    encode_categorical,
    handle_missing_values,
    remove_outliers_iqr,
    scale_numeric,
)


@pytest.fixture
def frame():
    return pd.DataFrame(
        {"age": [25.0, np.nan, 35.0], "department": ["Sales", "Marketing", "Sales"]}
    )


def test_drop_removes_rows_with_missing_values(frame):
    result = handle_missing_values(frame, method="drop")
    assert result["age"].tolist() == [25.0, 35.0]


def test_fill_replaces_missing_values(frame):
    result = handle_missing_values(frame, method="fill", fill_value=0)
    assert result["age"].tolist() == [25.0, 0.0, 35.0]


def test_unknown_method_leaves_data_unchanged(frame):
    result = handle_missing_values(frame, method="nope")
    pd.testing.assert_frame_equal(result, frame)


def test_iqr_removes_the_outlier_only():
    df = pd.DataFrame({"salary": [10, 11, 12, 13, 14, 1000]})
    result = remove_outliers_iqr(df, ["salary"])
    assert result["salary"].tolist() == [10, 11, 12, 13, 14]


def test_encode_categorical_drops_first_level(frame):
    result = encode_categorical(frame, ["department"])
    assert "department_Sales" in result.columns
    assert "department_Marketing" not in result.columns
    assert result["department_Sales"].tolist() == [True, False, True]


def test_scale_numeric_gives_zero_mean_and_unit_variance():
    df = pd.DataFrame({"salary": [10.0, 20.0, 30.0]})
    result = scale_numeric(df, ["salary"])
    assert result["salary"].mean() == pytest.approx(0.0)
    assert result["salary"].std(ddof=0) == pytest.approx(1.0)


def test_convert_dtypes_casts_columns():
    df = pd.DataFrame({"id": ["1", "2"]})
    result = convert_dtypes(df, {"id": "int64"})
    assert result["id"].tolist() == [1, 2]
    assert result["id"].dtype == "int64"


def test_read_csv_and_save_to_csv_round_trip(tmp_path, frame):
    path = tmp_path / "out.csv"
    save_to_csv(frame, path)
    pd.testing.assert_frame_equal(read_csv(path), frame)


@pytest.mark.parametrize("reader", [read_csv, read_json])
def test_readers_return_none_for_a_missing_file(tmp_path, reader):
    assert reader(str(tmp_path / "missing.file")) is None


def test_save_to_database_writes_a_table(tmp_path):
    db = tmp_path / "test.db"
    df = pd.DataFrame({"id": [1, 2]})
    save_to_database(df, f"sqlite:///{db.as_posix()}", "people")
    connection = sqlite3.connect(db)
    try:
        rows = connection.execute("SELECT id FROM people ORDER BY id").fetchall()
    finally:
        connection.close()
    assert rows == [(1,), (2,)]
