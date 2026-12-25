
"""
Integration tests for Week 02: Linear Algebra.

Each educational script is executed as a separate process.
The test verifies that:
1. The script exists.
2. The script executes without errors.
3. Its internal mathematical self-checks pass.

This approach avoids importing scripts that are designed
to run as standalone educational programs.
"""

import subprocess
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]

LESSON_DIRECTORY = (
    PROJECT_ROOT
    / "week-02-mathematics-for-ml"
    / "01-linear-algebra"
)


LESSONS = [
    (
        "01_vectors_and_dot_product.py",
        "ALL BASIC SELF-CHECKS PASSED!",
    ),
    (
        "02_matrices_and_operations.py",
        "ALL MATRIX SELF-CHECKS PASSED!",
    ),
    (
        "03_determinants_and_inverse.py",
        "ALL DETERMINANT AND INVERSE CHECKS PASSED!",
    ),
    (
        "04_linear_independence_span_basis.py",
        "ALL LINEAR ALGEBRA CHECKS PASSED!",
    ),
    (
        "05_vector_spaces_and_subspaces.py",
        "ALL VECTOR SPACE AND SUBSPACE CHECKS PASSED!",
    ),
    (
        "06_linear_transformations.py",
        "ALL LINEAR TRANSFORMATION CHECKS PASSED!",
    ),
    (
        "07_eigenvalues_and_eigenvectors.py",
        "ALL EIGENVALUE AND EIGENVECTOR CHECKS PASSED!",
    ),
    (
        "08_diagonalization_of_matrices.py",
        "ALL MATRIX DIAGONALIZATION CHECKS PASSED!",
    ),
    (
        "09_singular_value_decomposition.py",
        "ALL SVD CHECKS PASSED!",
    ),
    (
        "10_principal_component_analysis.py",
        "ALL PCA CHECKS PASSED!",
    ),
]


@pytest.mark.parametrize(
    ("script_name", "success_marker"),
    LESSONS,
)
def test_lesson_script_execution(
    script_name: str,
    success_marker: str,
) -> None:
    """Verify that an individual lesson executes successfully."""

    script_path = LESSON_DIRECTORY / script_name

    assert script_path.is_file(), (
        f"Lesson script not found: {script_path}"
    )

    completed = subprocess.run(
        [sys.executable, str(script_path)],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )

    assert completed.returncode == 0, (
        f"\nLesson failed: {script_name}"
        f"\nSTDOUT:\n{completed.stdout}"
        f"\nSTDERR:\n{completed.stderr}"
    )

    assert success_marker in completed.stdout, (
        f"\nSelf-check marker not found for {script_name}"
        f"\nExpected: {success_marker}"
        f"\nActual output:\n{completed.stdout}"
    )
