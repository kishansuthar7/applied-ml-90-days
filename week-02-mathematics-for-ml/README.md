# Week 02 â€” Mathematical Foundations for Machine Learning

A practical, implementation-based study of the mathematical foundations required for Machine Learning. This week is organized into three modules: **Linear Algebra**, **Calculus & Optimization**, and **Probability & Statistics**. Each module contains ten standalone Python lessons implemented with NumPy, mathematical explanations, practical examples, numerical verification, and self-checks.

## Learning Objectives

By completing Week 02, you should be able to:

- Work with vectors, matrices, matrix operations, determinants, and inverses.
- Understand linear independence, span, basis, vector spaces, subspaces, and linear transformations.
- Calculate eigenvalues and eigenvectors, diagonalize matrices, and implement SVD and PCA.
- Understand functions, limits, derivatives, partial derivatives, and gradients.
- Apply the chain rule and interpret computational graphs and backpropagation concepts.
- Use Hessians and Taylor approximations to study local behavior and curvature.
- Implement Gradient Descent and understand learning-rate schedules and adaptive optimizers.
- Distinguish convex and non-convex optimization and understand constrained optimization through Lagrange multipliers and KKT conditions.
- Verify analytical gradients using numerical differentiation.

## Module Structure

```text
week-02-mathematics-for-ml/
|
|-- README.md
|
|-- 01-linear-algebra/
|   |-- 01_vectors_and_dot_product.py
|   |-- 02_matrices_and_operations.py
|   |-- 03_determinants_and_inverse.py
|   |-- 04_linear_independence_span_basis.py
|   |-- 05_vector_spaces_and_subspaces.py
|   |-- 06_linear_transformations.py
|   |-- 07_eigenvalues_and_eigenvectors.py
|   |-- 08_diagonalization_of_matrices.py
|   |-- 09_singular_value_decomposition.py
|   `-- 10_principal_component_analysis.py
|
`-- 02-calculus/
    |-- README.md
    |-- 01_functions_limits_and_derivatives.py
    |-- 02_partial_derivatives_and_gradients.py
    |-- 03_chain_rule_and_computational_graphs.py
    |-- 04_second_order_derivatives_and_hessian.py
    |-- 05_taylor_series_and_approximation.py
    |-- 06_optimization_and_gradient_descent.py
    |-- 07_learning_rate_scheduling_and_adaptive_optimizers.py
    |-- 08_convex_optimization_and_landscapes.py
    |-- 09_constrained_optimization_lagrange_multipliers_kkt.py
    `-- 10_numerical_optimization_and_gradient_checking.py
```

## Module Roadmap

### Part 1 â€” Linear Algebra

| Lesson | Topic | Main concepts |
|---|---|---|
| 01 | Vectors and Dot Product | Vector operations, norms, cosine similarity, orthogonality |
| 02 | Matrices and Operations | Matrix addition, multiplication, transpose, identity |
| 03 | Determinants and Inverse | Determinants, singularity, matrix inverse, linear systems |
| 04 | Linear Independence, Span and Basis | Rank, linear combinations, independence, basis |
| 05 | Vector Spaces and Subspaces | Vector space axioms, closure properties, subspaces |
| 06 | Linear Transformations | Additivity, homogeneity, kernel, image, rank and nullity |
| 07 | Eigenvalues and Eigenvectors | Characteristic equation, eigenvalues, eigenvectors |
| 08 | Matrix Diagonalization | Eigenvector matrices, diagonalization, matrix powers |
| 09 | Singular Value Decomposition | U, Sigma, V, matrix rank, low-rank approximation, pseudoinverse |
| 10 | Principal Component Analysis | Standardization, covariance, explained variance, dimensionality reduction |

Detailed lessons, formulas, execution instructions, and PCA results: [`01-linear-algebra/README.md`](./01-linear-algebra/README.md).

### Part 2 â€” Calculus and Optimization

| Lesson | Topic | Main concepts |
|---|---|---|
| 01 | Functions, Limits and Derivatives | Functions, limits, rates of change, numerical derivatives |
| 02 | Partial Derivatives and Gradients | Partial derivatives, gradient vectors, gradient descent direction |
| 03 | Chain Rule and Computational Graphs | Chain rule, multivariable derivatives, forward and backward passes |
| 04 | Second-Order Derivatives and Hessian | Hessian, curvature, stationary-point classification, Newton's method |
| 05 | Taylor Series and Approximation | Maclaurin series, Taylor expansion, multivariable approximation |
| 06 | Optimization and Gradient Descent | Objective functions, convergence, Linear Regression optimization |
| 07 | Learning-Rate Scheduling and Adaptive Optimizers | Step, exponential and cosine schedules; Momentum, AdaGrad, RMSProp, Adam |
| 08 | Convex Optimization and Landscapes | Convexity, local/global minima, saddle points, non-convex objectives |
| 09 | Constrained Optimization, Lagrange Multipliers and KKT | Equality/inequality constraints, multipliers, KKT conditions |
| 10 | Numerical Optimization and Gradient Checking | Finite differences, numerical gradients, gradient verification |

Detailed lessons, formulas, execution instructions, and numerical-computing notes: [`02-calculus/README.md`](./02-calculus/README.md).

## Environment and Dependencies

The project uses:

- Python 3.13
- NumPy
- Pytest

The repository's root `requirements.txt` contains the project dependencies.

### Setup

From the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

If the virtual environment already exists, activate it rather than recreating it.

## Running the Lessons

Run an individual lesson from the repository root. For example:

```powershell
.\.venv\Scripts\python.exe .\week-02-mathematics-for-ml\01-linear-algebra\01_vectors_and_dot_product.py
```

For a Calculus lesson:

```powershell
.\.venv\Scripts\python.exe .\week-02-mathematics-for-ml\02-calculus\01_functions_limits_and_derivatives.py
```

### Run all Linear Algebra lessons

```powershell
$python = ".\.venv\Scripts\python.exe"
$folder = ".\week-02-mathematics-for-ml\01-linear-algebra"
$lessons = Get-ChildItem $folder -Filter "*.py" -File | Sort-Object Name

if ($lessons.Count -ne 10) {
    throw "Expected 10 Linear Algebra scripts, found $($lessons.Count)."
}

foreach ($lesson in $lessons) {
    Write-Host "`nRunning $($lesson.Name)" -ForegroundColor Cyan
    & $python $lesson.FullName
    if ($LASTEXITCODE -ne 0) {
        throw "Lesson execution failed: $($lesson.Name)"
    }
}
```

### Run all Calculus lessons

```powershell
$python = ".\.venv\Scripts\python.exe"
$folder = ".\week-02-mathematics-for-ml\02-calculus"
$lessons = Get-ChildItem $folder -Filter "*.py" -File | Sort-Object Name

if ($lessons.Count -ne 10) {
    throw "Expected 10 Calculus scripts, found $($lessons.Count)."
}

foreach ($lesson in $lessons) {
    Write-Host "`nRunning $($lesson.Name)" -ForegroundColor Cyan
    & $python $lesson.FullName
    if ($LASTEXITCODE -ne 0) {
        throw "Lesson execution failed: $($lesson.Name)"
    }
}
```

## Testing

Each mathematical module has a dedicated pytest integration test. Each integration test executes the ten standalone lesson scripts and checks the corresponding success markers.

```powershell
# Linear Algebra integration tests
.\.venv\Scripts\python.exe -m pytest -v .\tests\test_linear_algebra_lessons.py

# Calculus integration tests
.\.venv\Scripts\python.exe -m pytest -v .\tests\test_calculus_lessons.py

# Complete repository test suite
.\.venv\Scripts\python.exe -m pytest -q
```

## Compilation Checks

```powershell
.\.venv\Scripts\python.exe -m compileall -q .\week-02-mathematics-for-ml\01-linear-algebra
.\.venv\Scripts\python.exe -m compileall -q .\week-02-mathematics-for-ml\02-calculus
```

## PCA Demonstration Results

The Linear Algebra PCA lesson generates a reproducible synthetic dataset with 500 observations and four correlated features using random seed 42. The implementation standardizes the features, calculates the covariance matrix, performs eigenvalue decomposition, and verifies the result using SVD.

| Metric | Result |
|---|---:|
| PC1 explained variance | 58.0586% |
| PC2 explained variance | 23.6775% |
| PC3 explained variance | 18.1254% |
| PC4 explained variance | 0.1385% |
| Cumulative variance with 2 components | 81.7361% |
| Components required for 95% variance | 3 |

These results belong to the included synthetic dataset and are not universal PCA performance claims.

## Numerical Computing Notes

- Floating-point computations may produce small rounding errors; use tolerances for numerical comparisons.
- Eigenvector signs and ordering can differ between valid numerical implementations.
- Sample closure checks demonstrate selected cases; they are not general mathematical proofs.
- Standardization parameters must be learned from training data only when PCA is used in a predictive Machine Learning pipeline.
- PCA is unsupervised and does not guarantee preservation of downstream predictive performance.
- Finite-difference accuracy depends on the step size; excessively small steps may amplify rounding and cancellation errors.
- Numerical gradient checking is useful for debugging but can be expensive for high-dimensional parameter spaces.
- A small gradient norm is not, by itself, proof of global optimality for a non-convex objective.
- KKT conditions depend on the constraint convention and the relevant assumptions and constraint qualifications.

## Machine Learning Connections

| Mathematical concept | Machine Learning application |
|---|---|
| Dot Product | Linear Regression and neural network calculations |
| Matrix Multiplication | Dense neural network layers |
| Matrix Inverse / Pseudoinverse | Least-squares estimation |
| Rank and Linear Independence | Redundant feature detection |
| Eigenvalues and Eigenvectors | PCA and spectral methods |
| SVD | Matrix compression and recommendation systems |
| PCA | Dimensionality reduction and visualization |
| Derivatives and Gradients | Loss sensitivity and parameter updates |
| Chain Rule | Backpropagation |
| Hessian | Curvature and second-order optimization |
| Taylor Approximation | Local objective approximation |
| Gradient Descent | Model training |
| Adaptive Optimizers | Per-parameter learning-rate adaptation |
| Convexity and KKT | Optimization theory and constrained learning |
| Gradient Checking | Verification of analytical derivatives |

## Learning Philosophy

This week emphasizes mathematical understanding before library shortcuts, practical NumPy implementation, numerical verification, reproducible experiments, and connections between mathematical concepts and Machine Learning. The goal is not just to execute Python code, but to understand the mathematics behind the operations used in Machine Learning.


## Part 3 - Probability and Statistics

This module contains ten practical Python lessons covering probability theory and statistical foundations for Machine Learning.

| Lesson | Topic |
|---|---|
| 01 | Probability Fundamentals |
| 02 | Conditional Probability and Bayes' Theorem |
| 03 | Random Variables and Probability Distributions |
| 04 | Bernoulli, Binomial and Poisson Distributions |
| 05 | Normal, Uniform and Exponential Distributions |
| 06 | Mean, Variance, Standard Deviation and Expectation |
| 07 | Covariance, Correlation and Joint Distributions |
| 08 | Sampling, Sampling Distributions and CLT |
| 09 | Confidence Intervals and Statistical Estimation |
| 10 | Hypothesis Testing and Statistical Significance |

Detailed explanations and execution instructions: [Probability and Statistics README](./03-probability-statistics/README.md).

Integration tests: `tests/test_probability_statistics_lessons.py`

Run the complete test suite using `.\.venv\Scripts\python.exe -m pytest -q`.
