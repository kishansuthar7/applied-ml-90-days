"""Unit tests for the refactored PostgreSQL extraction module.

These tests use synthetic data and fake database objects. They do not require a
running PostgreSQL server or real credentials.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
from unittest.mock import Mock

import pandas as pd
import pytest


REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = (
    REPO_ROOT
    / "week-01-ml-foundations"
    / "experiments"
    / "25_extract_india_ev_data.py"
)
MODULE_NAME = "_testable_india_ev_extraction"


def load_module():
    cached = sys.modules.get(MODULE_NAME)
    if cached is not None:
        return cached
    spec = importlib.util.spec_from_file_location(MODULE_NAME, SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[MODULE_NAME] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def module():
    return load_module()


def sample_data():
    return pd.DataFrame(
        {
            "month_date": pd.to_datetime(
                ["2020-01-01", "2020-02-01", "2020-04-01"]
            ),
            "total_ev_sales": [100, 120, 150],
            "vehicle_categories": [16, 16, 16],
        }
    )


def test_module_import_does_not_prompt_or_create_output_directory(module):
    assert callable(module.main)
    assert module.OUTPUT_FILE.name == "india_ev_monthly_sales.csv"


def test_prompt_database_config_uses_defaults_and_hidden_password(module):
    answers = iter(["", "", "", "", ""])
    password_prompted = []

    config = module.prompt_database_config(
        input_func=lambda prompt: next(answers),
        password_func=lambda prompt: password_prompted.append(prompt) or "secret-test",
    )

    assert config == {
        "host": "localhost",
        "port": 5432,
        "database": "india_ev_analytics",
        "username": "postgres",
        "password": "secret-test",
    }
    assert password_prompted == ["PostgreSQL password: "]


def test_prompt_database_config_rejects_invalid_port(module):
    answers = iter(["127.0.0.1", "not-a-port", "db", "user"])
    with pytest.raises(ValueError, match="port must be an integer"):
        module.prompt_database_config(
            input_func=lambda prompt: next(answers),
            password_func=lambda prompt: "unused",
        )


def test_connect_to_database_passes_expected_connection_arguments(module):
    connector = Mock(return_value="fake-connection")
    config = {
        "host": "127.0.0.1",
        "port": 5432,
        "database": "india_ev_analytics",
        "username": "postgres",
        "password": "test-password",
    }

    result = module.connect_to_database(config, connector=connector)

    assert result == "fake-connection"
    connector.assert_called_once_with(
        host="127.0.0.1",
        port=5432,
        dbname="india_ev_analytics",
        user="postgres",
        password="test-password",
        connect_timeout=10,
    )


def test_fetch_monthly_ev_data_uses_cursor_and_closes_it(module):
    cursor = Mock()
    cursor.description = [("month_date",), ("total_ev_sales",), ("vehicle_categories",)]
    cursor.fetchall.return_value = [(pd.Timestamp("2020-01-01"), 100, 16)]
    connection = Mock()
    connection.cursor.return_value = cursor

    result = module.fetch_monthly_ev_data(connection)

    assert list(result.columns) == [
        "month_date",
        "total_ev_sales",
        "vehicle_categories",
    ]
    assert result.loc[0, "total_ev_sales"] == 100
    cursor.execute.assert_called_once_with(module.MONTHLY_EV_QUERY)
    cursor.close.assert_called_once()


def test_validate_monthly_data_reports_missing_calendar_month(module):
    validated, report = module.validate_monthly_ev_data(
        sample_data(), enforce_snapshot=False
    )

    assert len(validated) == 3
    assert report["observations"] == 3
    assert report["total_ev_sales"] == 370
    assert report["missing_calendar_months"] == ["2020-03"]
    assert all(report["checks"].values())


def test_validate_monthly_data_rejects_missing_required_column(module):
    invalid = sample_data().drop(columns=["vehicle_categories"])
    with pytest.raises(ValueError, match="Missing required columns"):
        module.validate_monthly_ev_data(invalid, enforce_snapshot=False)


def test_validate_monthly_data_rejects_null_values(module):
    invalid = sample_data()
    invalid.loc[1, "total_ev_sales"] = None
    with pytest.raises(ValueError, match="no_missing_values"):
        module.validate_monthly_ev_data(invalid, enforce_snapshot=False)


def test_validate_monthly_data_rejects_duplicate_months(module):
    invalid = pd.concat([sample_data(), sample_data().iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="no_duplicate_months"):
        module.validate_monthly_ev_data(invalid, enforce_snapshot=False)


def test_validate_monthly_data_rejects_negative_sales(module):
    invalid = sample_data()
    invalid.loc[1, "total_ev_sales"] = -5
    with pytest.raises(ValueError, match="sales_are_finite_and_non_negative"):
        module.validate_monthly_ev_data(invalid, enforce_snapshot=False)


def test_validate_monthly_data_rejects_non_month_start_date(module):
    invalid = sample_data()
    invalid.loc[0, "month_date"] = pd.Timestamp("2020-01-02")
    with pytest.raises(ValueError, match="month_dates_are_month_start"):
        module.validate_monthly_ev_data(invalid, enforce_snapshot=False)


def test_validation_failure_does_not_export_or_overwrite_output(module, tmp_path):
    output_file = tmp_path / "monthly.csv"
    output_file.write_text("existing-content", encoding="utf-8")
    invalid = sample_data()
    invalid.loc[0, "total_ev_sales"] = -1

    with pytest.raises(ValueError):
        validated, report = module.validate_monthly_ev_data(
            invalid, enforce_snapshot=False
        )
        module.export_monthly_ev_data(validated, output_file)

    assert output_file.read_text(encoding="utf-8") == "existing-content"


def test_export_monthly_data_writes_csv_and_can_be_read_back(module, tmp_path):
    output_file = tmp_path / "nested" / "monthly.csv"
    expected = sample_data()
    saved_path = module.export_monthly_ev_data(expected, output_file)

    assert saved_path == output_file
    assert output_file.exists()
    actual = pd.read_csv(output_file, parse_dates=["month_date"])
    pd.testing.assert_frame_equal(actual, expected, check_dtype=False)


def test_snapshot_validation_rejects_wrong_dataset_size(module):
    with pytest.raises(ValueError, match="expected_283_observations"):
        module.validate_monthly_ev_data(sample_data(), enforce_snapshot=True)


class FakeCursor:
    def __init__(self, rows):
        self.rows = rows
        self.description = [
            ("month_date",),
            ("total_ev_sales",),
            ("vehicle_categories",),
        ]
        self.executed_query = None
        self.closed = False

    def execute(self, query):
        self.executed_query = query

    def fetchall(self):
        return self.rows

    def close(self):
        self.closed = True


class FakeConnection:
    def __init__(self, rows):
        self.fake_cursor = FakeCursor(rows)
        self.closed = False

    def cursor(self):
        return self.fake_cursor

    def close(self):
        self.closed = True


def test_run_extraction_completes_fake_database_to_csv_pipeline(module, tmp_path):
    rows = [
        (pd.Timestamp("2020-01-01"), 100, 16),
        (pd.Timestamp("2020-02-01"), 120, 16),
        (pd.Timestamp("2020-04-01"), 150, 16),
    ]
    connection = FakeConnection(rows)
    output_file = tmp_path / "integration" / "monthly.csv"
    config = {
        "host": "127.0.0.1",
        "port": 5432,
        "database": "test_db",
        "username": "test_user",
        "password": "not-a-real-password",
    }

    result_df, report, saved_path = module.run_extraction(
        config,
        connector=lambda **kwargs: connection,
        output_file=output_file,
        enforce_snapshot=False,
    )

    assert connection.closed
    assert connection.fake_cursor.closed
    assert report["observations"] == 3
    assert report["missing_calendar_months"] == ["2020-03"]
    assert saved_path == output_file
    assert output_file.exists()
    exported = pd.read_csv(output_file)
    assert len(exported) == len(result_df) == 3


def test_run_extraction_closes_connection_and_skips_export_on_invalid_data(
    module, tmp_path
):
    rows = [
        (pd.Timestamp("2020-01-01"), 100, 16),
        (pd.Timestamp("2020-01-01"), 120, 16),
    ]
    connection = FakeConnection(rows)
    output_file = tmp_path / "must_not_exist.csv"
    config = {
        "host": "127.0.0.1",
        "port": 5432,
        "database": "test_db",
        "username": "test_user",
        "password": "not-a-real-password",
    }

    with pytest.raises(ValueError, match="no_duplicate_months"):
        module.run_extraction(
            config,
            connector=lambda **kwargs: connection,
            output_file=output_file,
            enforce_snapshot=False,
        )

    assert connection.closed
    assert connection.fake_cursor.closed
    assert not output_file.exists()


def test_validate_monthly_data_rejects_missing_month_date(module):
    invalid = sample_data()
    invalid.loc[1, "month_date"] = pd.NaT
    with pytest.raises(ValueError, match="no_missing_values"):
        module.validate_monthly_ev_data(invalid, enforce_snapshot=False)


def test_validate_monthly_data_rejects_non_integer_category_counts(module):
    invalid = sample_data()
    invalid["vehicle_categories"] = invalid["vehicle_categories"].astype(float)
    invalid.loc[1, "vehicle_categories"] = 2.5
    with pytest.raises(
        ValueError, match="vehicle_categories_are_positive_integers"
    ):
        module.validate_monthly_ev_data(invalid, enforce_snapshot=False)
