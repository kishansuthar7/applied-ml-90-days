
# Week 02 — Mathematical Foundations for Machine Learning

A practical implementation-based study of the mathematical foundations required for Machine Learning, with a focus on Linear Algebra.

This module contains 10 standalone Python lessons implemented using NumPy. Each lesson combines mathematical explanations, practical examples, numerical verification, and self-checks.

## Learning Objectives

By completing this module, you should be able to:

- Understand vectors, matrices, and their mathematical operations.
- Work with matrix multiplication, determinants, and inverses.
- Understand linear independence, span, basis, vector spaces, and subspaces.
- Implement and verify linear transformations.
- Calculate eigenvalues and eigenvectors.
- Understand matrix diagonalization.
- Implement Singular Value Decomposition (SVD).
- Understand and implement Principal Component Analysis (PCA).
- Connect Linear Algebra concepts to practical Machine Learning applications.

## Module Structure

```text
week-02-mathematics-for-ml/
│
├── README.md
│
└── 01-linear-algebra/
    ├── 01_vectors_and_dot_product.py
    ├── 02_matrices_and_operations.py
    ├── 03_determinants_and_inverse.py
    ├── 04_linear_independence_span_basis.py
    ├── 05_vector_spaces_and_subspaces.py
    ├── 06_linear_transformations.py
    ├── 07_eigenvalues_and_eigenvectors.py
    ├── 08_diagonalization_of_matrices.py
    ├── 09_singular_value_decomposition.py
    └── 10_principal_component_analysis.py
```

## Lesson Roadmap

| Lesson | Topic | Main Concepts |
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

## Mathematical Foundations

### 1. Vectors

Dot product:

\[
a \cdot b = \sum_{i=1}^{n} a_i b_i
\]

L2 norm:

\[
\|x\|_2 = \sqrt{\sum_{i=1}^{n}x_i^2}
\]

Cosine similarity:

\[
\cos(\theta)=\frac{a\cdot b}{\|a\|\|b\|}
\]

### 2. Matrices

Matrix multiplication:

\[
C=AB
\]

Matrix inverse:

\[
AA^{-1}=A^{-1}A=I
\]

### 3. Linear Independence and Rank

A collection of vectors is linearly independent if:

\[
c_1v_1+c_2v_2+\cdots+c_kv_k=0
\]

has only the trivial solution:

\[
c_1=c_2=\cdots=c_k=0
\]

### 4. Linear Transformations

\[
T(x)=Ax
\]

A linear transformation satisfies:

\[
T(u+v)=T(u)+T(v)
\]

\[
T(cu)=cT(u)
\]

Rank-Nullity Theorem:

\[
\operatorname{rank}(A)+\operatorname{nullity}(A)=n
\]

### 5. Eigenvalues and Eigenvectors

\[
Av=\lambda v
\]

Characteristic equation:

\[
\det(A-\lambda I)=0
\]

### 6. Matrix Diagonalization

\[
A=PDP^{-1}
\]

A matrix is diagonalizable when it has enough linearly independent eigenvectors to form an invertible matrix \(P\).

### 7. Singular Value Decomposition

\[
A=U\Sigma V^T
\]

Singular values are non-negative and are related to the eigenvalues of \(A^TA\):

\[
\sigma_i=\sqrt{\lambda_i(A^TA)}
\]

### 8. Principal Component Analysis

Feature standardization:

\[
z=\frac{x-\mu}{\sigma}
\]

Covariance matrix:

\[
C=\frac{1}{n-1}X_c^TX_c
\]

Explained variance ratio:

\[
EVR_i=\frac{\lambda_i}{\sum_j\lambda_j}
\]

Projection:

\[
Z=X_{\text{scaled}}W
\]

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

Run an individual lesson from the repository root:

```powershell
.\.venv\Scripts\python.exe .\week-02-mathematics-for-ml\01-linear-algebra\01_vectors_and_dot_product.py
```

Replace the filename with the lesson you want to execute.

### Run All Ten Lessons

```powershell
$lessons = Get-ChildItem .\week-02-mathematics-for-ml\01-linear-algebra\ -Filter "*.py" |
    Sort-Object Name

foreach ($lesson in $lessons) {
    Write-Host "`nRunning $($lesson.Name)" -ForegroundColor Cyan

    & .\.venv\Scripts\python.exe $lesson.FullName

    if ($LASTEXITCODE -ne 0) {
        throw "Lesson execution failed: $($lesson.Name)"
    }
}
```

## Testing

The Linear Algebra lessons include numerical self-checks.

A dedicated pytest integration test executes all ten lesson scripts and verifies their success markers.

Run the Linear Algebra integration tests:

```powershell
.\.venv\Scripts\python.exe -m pytest -v .\tests\test_linear_algebra_lessons.py
```

Run the entire repository test suite:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

Compile the Linear Algebra scripts:

```powershell
.\.venv\Scripts\python.exe -m compileall -q .\week-02-mathematics-for-ml\01-linear-algebra
```

## PCA Demonstration Results

Lesson 10 generates a reproducible synthetic dataset with:

- 500 observations
- 4 correlated features
- Fixed random seed: 42

The implemented PCA pipeline standardizes the features, calculates the covariance matrix, performs eigenvalue decomposition, and verifies the result using SVD.

Observed results for this dataset:

| Metric | Result |
|---|---:|
| PC1 explained variance | 58.0586% |
| PC2 explained variance | 23.6775% |
| PC3 explained variance | 18.1254% |
| PC4 explained variance | 0.1385% |
| Cumulative variance with 2 components | 81.7361% |
| Components required for 95% variance | 3 |

The first two components reduce the dataset from four features to two while retaining approximately 81.74% of its variance.

These results are specific to the included synthetic dataset and are not intended as universal PCA performance claims.

## Numerical Computing Notes

- Floating-point computations may produce very small rounding errors.
- Numerical verification uses `numpy.allclose()` where appropriate.
- Eigenvector signs and ordering can differ between valid numerical implementations.
- Sample closure checks are demonstrations, not general mathematical proofs.
- Standardization parameters must be learned from training data only when PCA is used in a predictive Machine Learning pipeline.
- PCA is unsupervised and does not guarantee preservation of downstream predictive performance.

## Machine Learning Connections

| Linear Algebra Concept | Machine Learning Application |
|---|---|
| Dot Product | Linear Regression and neural network calculations |
| Matrix Multiplication | Dense neural network layers |
| Matrix Inverse / Pseudoinverse | Least-squares estimation |
| Rank and Linear Independence | Redundant feature detection |
| Eigenvalues and Eigenvectors | PCA and spectral methods |
| SVD | Matrix compression and recommendation systems |
| PCA | Dimensionality reduction and visualization |

## Learning Philosophy

This module emphasizes:

- Mathematical understanding before library shortcuts.
- Practical NumPy implementation.
- Numerical verification.
- Reproducible experiments.
- Connections between mathematical concepts and Machine Learning.

The objective is not just to execute Python code, but to understand the mathematics behind the operations used in Machine Learning.
