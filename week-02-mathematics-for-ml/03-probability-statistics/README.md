# Probability and Statistics for Machine Learning

This module covers the probability and statistical concepts required to understand, evaluate, and build Machine Learning models.

It contains ten standalone Python lessons implemented using Python, NumPy, and SciPy. Each lesson includes mathematical explanations, practical demonstrations, numerical experiments, and validation checks.

## Learning Objectives

By completing this module, you should be able to:

- Understand random experiments, outcomes, sample spaces, events, and probability axioms.
- Calculate conditional probabilities and apply Bayes' theorem.
- Distinguish independent and dependent events.
- Understand random variables, PMFs, PDFs, CDFs, expectation, and variance.
- Work with Bernoulli, Binomial, Poisson, Normal, Uniform, and Exponential distributions.
- Calculate mean, variance, standard deviation, covariance, and correlation.
- Understand joint distributions and conditional distributions.
- Apply sampling techniques and understand the Law of Large Numbers.
- Explain the Central Limit Theorem and sampling distributions.
- Calculate confidence intervals and understand statistical estimation.
- Perform hypothesis tests and interpret p-values and statistical significance.

## Lesson Roadmap

| Lesson | Topic | Main Concepts |
|---|---|---|
| 01 | Probability Fundamentals | Random experiments, sample spaces, events, probability axioms, event operations |
| 02 | Conditional Probability and Bayes' Theorem | Conditional probability, independence, multiplication rule, total probability |
| 03 | Random Variables and Probability Distributions | Discrete and continuous variables, PMF, PDF, CDF, expectation, variance |
| 04 | Bernoulli, Binomial and Poisson | Discrete distributions, expected values, variances, Poisson approximation |
| 05 | Normal, Uniform and Exponential | Continuous distributions, Z-scores, empirical rule, memorylessness |
| 06 | Mean, Variance, Standard Deviation and Expectation | Population and sample statistics, linear transformations, standard error |
| 07 | Covariance, Correlation and Joint Distributions | Covariance, Pearson correlation, joint and conditional distributions |
| 08 | Sampling, Sampling Distributions and CLT | Sampling techniques, LLN, sampling distributions, Central Limit Theorem |
| 09 | Confidence Intervals and Statistical Estimation | Z and T intervals, Wilson interval, sample size, bootstrap |
| 10 | Hypothesis Testing and Statistical Significance | Hypotheses, p-values, t-tests, Z-tests, Welch's test, Type I error |

## Lesson Details

### 01 - Probability Fundamentals

Random experiments, outcomes, sample spaces, events, classical probability, probability axioms, event operations, theoretical and empirical probability, and Monte Carlo simulation.

### 02 - Conditional Probability and Bayes' Theorem

Conditional probability, independence, multiplication rule, total probability theorem, Bayes' theorem, and medical testing examples involving false positives and base rates.

### 03 - Random Variables and Probability Distributions

Discrete and continuous random variables, PMF, PDF, CDF, expected value, variance, standard deviation, and continuous uniform distributions.

### 04 - Bernoulli, Binomial and Poisson Distributions

Bernoulli trials, repeated independent trials, event counts, probability calculations, expected values, variances, and Binomial-to-Poisson approximation.

### 05 - Normal, Uniform and Exponential Distributions

Normal distribution, Z-scores, empirical rule, Uniform distribution, Exponential distribution, survival probability, and memorylessness.

### 06 - Mean, Variance, Standard Deviation and Expectation

Population and sample variance, weighted expectation, linear transformations, standard error, repeated sampling, and outlier influence.

### 07 - Covariance, Correlation and Joint Distributions

Population and sample covariance, Pearson correlation, covariance matrices, joint and marginal distributions, conditional probabilities, and zero correlation versus independence.

### 08 - Sampling, Sampling Distributions and CLT

Simple random sampling, systematic sampling, stratified sampling, Law of Large Numbers, standard error, sampling distributions, and Central Limit Theorem.

### 09 - Confidence Intervals and Statistical Estimation

Point estimates, Z confidence intervals, T confidence intervals, Wilson intervals, sample-size calculations, bootstrap intervals, and repeated-sampling coverage.

### 10 - Hypothesis Testing, P-values and Statistical Significance

Null and alternative hypotheses, significance levels, p-values, one-sample t-tests, Z-tests, Welch's independent two-sample t-test, exact binomial tests, effect size, and Type I error.

## Environment and Dependencies

The project uses:

- Python 3.13
- NumPy
- SciPy
- Pytest

All dependencies are maintained in the repository's root requirements.txt.

## Running the Lessons

Run an individual lesson from the repository root:

    .\.venv\Scripts\python.exe .\week-02-mathematics-for-ml\03-probability-statistics\01_probability_fundamentals.py

### Run all Probability and Statistics lessons

    $python = ".\.venv\Scripts\python.exe"
    $folder = ".\week-02-mathematics-for-ml\03-probability-statistics"
    $lessons = Get-ChildItem $folder -Filter "*.py" -File | Sort-Object Name

    if ($lessons.Count -ne 10) {
        throw "Expected 10 Probability and Statistics scripts, found $($lessons.Count)."
    }

    foreach ($lesson in $lessons) {
        Write-Host "`nRunning $($lesson.Name)" -ForegroundColor Cyan
        & $python $lesson.FullName

        if ($LASTEXITCODE -ne 0) {
            throw "Lesson execution failed: $($lesson.Name)"
        }
    }

## Testing

Run the Probability and Statistics integration tests:

    .\.venv\Scripts\python.exe -m pytest -v .\tests\test_probability_statistics_lessons.py

Run the complete repository test suite:

    .\.venv\Scripts\python.exe -m pytest -q

The integration tests execute all ten lesson scripts and verify their success markers and process exit codes.

## Compilation Check

    .\.venv\Scripts\python.exe -m compileall -q .\week-02-mathematics-for-ml\03-probability-statistics

## Statistical Computing Notes

- Theoretical probabilities and simulated empirical probabilities are not expected to be exactly equal.
- Larger simulation samples generally reduce sampling variability, but do not guarantee a monotonically improving estimate.
- Population variance and sample variance use different denominators.
- Correlation measures linear association; zero correlation does not generally establish independence.
- The Central Limit Theorem describes the behavior of appropriately standardized sample means under its assumptions.
- Confidence intervals describe the behavior of an estimation procedure under repeated sampling.
- A p-value is calculated under the null hypothesis. It is not the probability that the null hypothesis is true.
- Statistical significance does not automatically imply practical significance.
- Simulations are numerical demonstrations and do not replace mathematical proofs or appropriate statistical assumptions.

## Machine Learning Connections

| Statistical Concept | Machine Learning Application |
|---|---|
| Probability | Classification probabilities and uncertainty |
| Conditional Probability | Probabilistic prediction |
| Bayes' Theorem | Naive Bayes classification |
| Probability Distributions | Likelihood functions and probabilistic models |
| Expectation and Variance | Loss analysis and uncertainty measurement |
| Covariance and Correlation | Feature relationship analysis |
| Sampling | Dataset construction and model evaluation |
| Central Limit Theorem | Understanding sampling behavior |
| Confidence Intervals | Quantifying uncertainty in estimates |
| Hypothesis Testing | Statistical evaluation of model comparisons |

## Learning Philosophy

The purpose of this module is to understand the statistical reasoning behind Machine Learning algorithms rather than relying on library functions without understanding their mathematical meaning.

Each lesson combines theory, implementation, simulation, numerical verification, and practical interpretation.

