"""Integration tests for Applied ML Week 03."""

from __future__ import annotations

import os
import subprocess
import sys

from pathlib import Path

import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]

LESSON_DIRECTORY = (
    PROJECT_ROOT / "week-03-data-processing-and-sql"
)

LESSON_SCRIPTS = [
    LESSON_DIRECTORY / "01-pandas-foundations" /
    "01_series_dataframes_and_indexing.py",

    LESSON_DIRECTORY / "01-pandas-foundations" /
    "02_reading_csv_excel_json_and_sql.py",

    LESSON_DIRECTORY / "01-pandas-foundations" /
    "03_data_inspection_and_quality_profiling.py",

    LESSON_DIRECTORY / "01-pandas-foundations" /
    "04_missing_values_and_imputation.py",

    LESSON_DIRECTORY / "01-pandas-foundations" /
    "05_duplicates_data_types_and_validation.py",

    LESSON_DIRECTORY / "01-pandas-foundations" /
    "06_filtering_transformation_sorting_and_features.py",

    LESSON_DIRECTORY / "01-pandas-foundations" /
    "07_groupby_aggregation_merge_and_concatenation.py",

    LESSON_DIRECTORY / "02-sql-and-postgresql" /
    "08_sql_fundamentals_joins_subqueries_and_ctes.py",

    LESSON_DIRECTORY / "02-sql-and-postgresql" /
    "09_postgresql_connection_and_pandas_integration.py",

    LESSON_DIRECTORY / "03-etl-pipelines" /
    "10_end_to_end_etl_pipeline_and_data_quality_testing.py",
]


EXECUTION_CASES = [
    (
        LESSON_SCRIPTS[0],
        "ALL PANDAS FOUNDATIONS CHECKS PASSED!",
    ),
    (
        LESSON_SCRIPTS[1],
        "ALL DATA READING AND SQL CHECKS PASSED!",
    ),
    (
        LESSON_SCRIPTS[2],
        "ALL DATA INSPECTION AND QUALITY PROFILING CHECKS PASSED!",
    ),
    (
        LESSON_SCRIPTS[3],
        "ALL MISSING VALUE AND IMPUTATION CHECKS PASSED!",
    ),
    (
        LESSON_SCRIPTS[4],
        "ALL DUPLICATE, DATA TYPE AND VALIDATION CHECKS PASSED!",
    ),
    (
        LESSON_SCRIPTS[5],
        "ALL FILTERING, TRANSFORMATION, SORTING AND FEATURE CHECKS PASSED!",
    ),
    (
        LESSON_SCRIPTS[6],
        "ALL GROUPBY, AGGREGATION, MERGE AND CONCATENATION CHECKS PASSED!",
    ),
    (
        LESSON_SCRIPTS[7],
        "ALL SQL FUNDAMENTALS AND ADVANCED QUERY CHECKS PASSED!",
    ),
    (
        LESSON_SCRIPTS[9],
        "ALL ETL PIPELINE AND DATA QUALITY CHECKS PASSED!",
    ),
]


def test_all_week03_lesson_files_exist() -> None:
    """Ensure all ten planned lesson scripts are present."""

    missing_files = [
        str(script.relative_to(PROJECT_ROOT))
        for script in LESSON_SCRIPTS
        if not script.is_file()
    ]

    assert not missing_files, (
        "Missing Week 03 lesson files:\n"
        + "\n".join(missing_files)
    )


def test_all_week03_lesson_scripts_compile() -> None:
    """Compile every lesson, including the PostgreSQL lesson."""

    for script in LESSON_SCRIPTS:
        source = script.read_text(encoding="utf-8-sig")

        compile(
            source,
            str(script),
            "exec",
        )


@pytest.mark.parametrize(
    ("script", "success_marker"),
    EXECUTION_CASES,
    ids=[
        "lesson-01-pandas-foundations",
        "lesson-02-file-reading",
        "lesson-03-data-profiling",
        "lesson-04-missing-values",
        "lesson-05-validation",
        "lesson-06-transformations",
        "lesson-07-groupby-and-merging",
        "lesson-08-sql",
        "lesson-10-etl-pipeline",
    ],
)
def test_week03_lesson_execution(
    script: Path,
    success_marker: str,
) -> None:
    """Execute each non-interactive lesson and verify its success marker."""

    environment = os.environ.copy()
    environment["PYTHONIOENCODING"] = "utf-8"

    result = subprocess.run(
        [sys.executable, str(script)],
        cwd=PROJECT_ROOT,
        env=environment,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=90,
        check=False,
    )

    output = result.stdout + "\n" + result.stderr

    assert result.returncode == 0, (
        f"Lesson failed: {script.name}\n\n"
        f"Process output:\n{output}"
    )

    assert success_marker in output, (
        f"Success marker not found for {script.name}.\n\n"
        f"Process output:\n{output}"
    )
