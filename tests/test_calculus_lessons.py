"""Integration tests for the ten standalone Calculus lessons.

Each lesson is executed in a separate Python process. The test verifies both
that the script exits successfully and that its final self-check marker appears.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CALCULUS_DIRECTORY = (
    PROJECT_ROOT / "week-02-mathematics-for-ml" / "02-calculus"
)

LESSONS = [
    (
        "01_functions_limits_and_derivatives.py",
        "ALL FUNCTIONS AND DERIVATIVE CHECKS PASSED!",
    ),
    (
        "02_partial_derivatives_and_gradients.py",
        "ALL PARTIAL DERIVATIVE AND GRADIENT CHECKS PASSED!",
    ),
    (
        "03_chain_rule_and_computational_graphs.py",
        "ALL CHAIN RULE AND COMPUTATIONAL GRAPH CHECKS PASSED!",
    ),
    (
        "04_second_order_derivatives_and_hessian.py",
        "ALL HESSIAN AND SECOND-ORDER DERIVATIVE CHECKS PASSED!",
    ),
    (
        "05_taylor_series_and_approximation.py",
        "ALL TAYLOR SERIES AND APPROXIMATION CHECKS PASSED!",
    ),
    (
        "06_optimization_and_gradient_descent.py",
        "ALL GRADIENT DESCENT AND OPTIMIZATION CHECKS PASSED!",
    ),
    (
        "07_learning_rate_scheduling_and_adaptive_optimizers.py",
        "ALL OPTIMIZER AND LEARNING RATE CHECKS PASSED!",
    ),
    (
        "08_convex_optimization_and_landscapes.py",
        "ALL CONVEX OPTIMIZATION CHECKS PASSED!",
    ),
    (
        "09_constrained_optimization_lagrange_multipliers_kkt.py",
        "ALL LAGRANGE MULTIPLIER AND KKT CHECKS PASSED!",
    ),
    (
        "10_numerical_optimization_and_gradient_checking.py",
        "ALL NUMERICAL OPTIMIZATION AND GRADIENT CHECKS PASSED!",
    ),
]


@pytest.mark.parametrize(
    ("script_name", "success_marker"),
    LESSONS,
    ids=[script_name.removesuffix(".py") for script_name, _ in LESSONS],
)
def test_calculus_lesson_runs_and_passes_self_checks(
    script_name: str,
    success_marker: str,
) -> None:
    """Run one lesson and verify its exit code and success marker."""

    script_path = CALCULUS_DIRECTORY / script_name

    assert script_path.is_file(), f"Calculus lesson not found: {script_path}"

    result = subprocess.run(
        [sys.executable, str(script_path)],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )

    combined_output = f"{result.stdout}\n{result.stderr}"

    assert result.returncode == 0, (
        f"{script_name} exited with code {result.returncode}.\n"
        f"Standard output:\n{result.stdout}\n"
        f"Standard error:\n{result.stderr}"
    )

    assert success_marker in combined_output, (
        f"Expected success marker was not found for {script_name}.\n"
        f"Expected: {success_marker}\n"
        f"Actual output:\n{combined_output}"
    )
