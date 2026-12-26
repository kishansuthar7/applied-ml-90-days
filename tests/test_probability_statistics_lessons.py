import os
import subprocess
import sys
from pathlib import Path

import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]

LESSONS_DIR = (
    PROJECT_ROOT
    / "week-02-mathematics-for-ml"
    / "03-probability-statistics"
)

LESSONS = [
    (
        "01_probability_fundamentals.py",
        "ALL PROBABILITY FUNDAMENTALS CHECKS PASSED!",
    ),
    (
        "02_conditional_probability_and_bayes_theorem.py",
        "ALL CONDITIONAL PROBABILITY AND BAYES' THEOREM CHECKS PASSED!",
    ),
    (
        "03_random_variables_and_probability_distributions.py",
        "ALL RANDOM VARIABLES AND DISTRIBUTION CHECKS PASSED!",
    ),
    (
        "04_bernoulli_binomial_poisson_distributions.py",
        "ALL BERNOULLI, BINOMIAL AND POISSON CHECKS PASSED!",
    ),
    (
        "05_normal_uniform_exponential_distributions.py",
        "ALL NORMAL, UNIFORM AND EXPONENTIAL CHECKS PASSED!",
    ),
    (
        "06_mean_variance_standard_deviation_expectation.py",
        "ALL MEAN, VARIANCE, STANDARD DEVIATION AND EXPECTATION CHECKS PASSED!",
    ),
    (
        "07_covariance_correlation_and_joint_distributions.py",
        "ALL COVARIANCE, CORRELATION AND JOINT DISTRIBUTION CHECKS PASSED!",
    ),
    (
        "08_sampling_sampling_distributions_and_clt.py",
        "ALL SAMPLING AND CENTRAL LIMIT THEOREM CHECKS PASSED!",
    ),
    (
        "09_confidence_intervals_and_statistical_estimation.py",
        "ALL CONFIDENCE INTERVAL AND STATISTICAL ESTIMATION CHECKS PASSED!",
    ),
    (
        "10_hypothesis_testing_p_values_and_significance.py",
        "ALL HYPOTHESIS TESTING AND STATISTICAL SIGNIFICANCE CHECKS PASSED!",
    ),
]


@pytest.mark.parametrize(
    "script_name, success_marker",
    LESSONS,
    ids=[lesson[0] for lesson in LESSONS],
)
def test_probability_statistics_lesson(script_name, success_marker):
    script_path = LESSONS_DIR / script_name

    assert script_path.is_file(), (
        f"Probability and Statistics lesson not found: {script_path}"
    )

    # Force UTF-8 for the child Python process.
    process_env = os.environ.copy()
    process_env["PYTHONIOENCODING"] = "utf-8"

    result = subprocess.run(
        [sys.executable, str(script_path)],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=process_env,
        timeout=120,
        check=False,
    )

    output = result.stdout + "\n" + result.stderr

    assert result.returncode == 0, (
        f"Lesson failed: {script_name}\n"
        f"Return code: {result.returncode}\n"
        f"Output:\n{output}"
    )

    assert success_marker in output, (
        f"Success marker missing for {script_name}\n"
        f"Expected: {success_marker}\n"
        f"Output:\n{output}"
    )
