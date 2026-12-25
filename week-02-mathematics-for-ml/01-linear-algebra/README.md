# Linear Algebra for Machine Learning

A practical, implementation-based study of Linear Algebra concepts used throughout Machine Learning. The ten standalone Python lessons use NumPy and include mathematical demonstrations, numerical verification, and self-checks.

## Learning Objectives

By completing these lessons, you should be able to:

- Work with vectors, vector norms, dot products, cosine similarity, and orthogonality.
- Perform matrix operations and understand matrix multiplication and transpose.
- Calculate determinants and inverses, identify singular matrices, and solve linear systems.
- Understand linear combinations, span, linear independence, basis, and rank.
- Understand vector spaces, subspaces, and closure properties.
- Implement linear transformations and analyze their kernel, image, rank, and nullity.
- Calculate and interpret eigenvalues and eigenvectors.
- Understand matrix diagonalization and when it is not possible.
- Implement Singular Value Decomposition (SVD), low-rank approximation, and pseudoinverse.
- Implement Principal Component Analysis (PCA) using covariance eigen-decomposition and SVD.

## Lesson Roadmap

| Lesson | Script | Main concepts |
|---|---|---|
| 01 | `01_vectors_and_dot_product.py` | Vector arithmetic, dot product, norms, cosine similarity, orthogonality |
| 02 | `02_matrices_and_operations.py` | Matrix representation, addition, multiplication, transpose, identity |
| 03 | `03_determinants_and_inverse.py` | Determinants, singularity, inverse, solving linear systems |
| 04 | `04_linear_independence_span_basis.py` | Linear combinations, span, independence, rank, basis |
| 05 | `05_vector_spaces_and_subspaces.py` | Vector spaces, subspaces, closure properties |
| 06 | `06_linear_transformations.py` | Linearity, kernel, image, rank-nullity theorem |
| 07 | `07_eigenvalues_and_eigenvectors.py` | Characteristic equation, eigenvalues, eigenvectors |
| 08 | `08_diagonalization_of_matrices.py` | Eigenvector matrices, diagonalization, matrix powers, non-diagonalizable examples |
| 09 | `09_singular_value_decomposition.py` | SVD, singular values, rank, low-rank approximation, pseudoinverse |
| 10 | `10_principal_component_analysis.py` | Standardization, covariance, eigen-decomposition, explained variance, dimensionality reduction |

## Mathematical Foundations

### 1. Vectors

Dot product:

\[
\mathbf{a}\cdot\mathbf{b}=\sum_{i=1}^{n}a_i b_i
\]

L2 norm:

\[
\|\mathbf{x}\|_2=\sqrt{\sum_{i=1}^{n}x_i^2}
\]

Cosine similarity for nonzero vectors:

\[
\cos(\theta)=\frac{\mathbf{a}\cdot\mathbf{b}}{\|\mathbf{a}\|\|\mathbf{b}\|}
\]

### 2. Matrices

Matrix multiplication:

\[
C=AB
\]

For an invertible square matrix:

\[
AA^{-1}=A^{-1}A=I
\]

### 3. Linear Independence and Rank

A collection of vectors is linearly independent if the equation

\[
c_1\mathbf{v}_1+c_2\mathbf{v}_2+\cdots+c_k\mathbf{v}_k=\mathbf{0}
\]

has only the trivial solution:

\[
c_1=c_2=\cdots=c_k=0
\]

The rank of a matrix is the dimension of its column space (equivalently, its row space).

### 4. Linear Transformations

A matrix transformation is:

\[
T(\mathbf{x})=A\mathbf{x}
\]

A linear transformation satisfies additivity and homogeneity:

\[
T(\mathbf{u}+\mathbf{v})=T(\mathbf{u})+T(\mathbf{v})
\]

\[
T(c\mathbf{u})=cT(\mathbf{u})
\]

Rank-Nullity Theorem for a matrix with \(n\) columns:

\[
\operatorname{rank}(A)+\operatorname{nullity}(A)=n
\]

### 5. Eigenvalues and Eigenvectors

\[
A\mathbf{v}=\lambda\mathbf{v}
\]

Characteristic equation:

\[
\det(A-\lambda I)=0
\]

### 6. Matrix Diagonalization

\[
A=PDP^{-1}
\]

A square matrix is diagonalizable when it has enough linearly independent eigenvectors to form an invertible matrix \(P\).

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

For a centered data matrix \(X_c\) with \(n\) observations, sample covariance is:

\[
C=\frac{1}{n-1}X_c^TX_c
\]

Explained variance ratio:

\[
EVR_i=\frac{\lambda_i}{\sum_j\lambda_j}
\]

Projection onto selected component directions:

\[
Z=X_{\text{scaled}}W
\]

## Running the Lessons

Run an individual lesson from the repository root:

```powershell
.\.venv\Scripts\python.exe .\week-02-mathematics-for-ml\01-linear-algebra\01_vectors_and_dot_product.py
```

Replace the filename to run another lesson.

### Run all ten lessons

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

## Testing and Compilation

Run the Linear Algebra integration tests:

```powershell
.\.venv\Scripts\python.exe -m pytest -v .\tests\test_linear_algebra_lessons.py
```

Run the complete repository test suite:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

Compile the Linear Algebra scripts:

```powershell
.\.venv\Scripts\python.exe -m compileall -q .\week-02-mathematics-for-ml\01-linear-algebra
```

## PCA Demonstration Results

Lesson 10 generates a reproducible synthetic dataset with 500 observations and four correlated features using random seed 42. The implemented PCA pipeline standardizes the features, calculates the covariance matrix, performs eigenvalue decomposition, and verifies the result using SVD.

| Metric | Result |
|---|---:|
| PC1 explained variance | 58.0586% |
| PC2 explained variance | 23.6775% |
| PC3 explained variance | 18.1254% |
| PC4 explained variance | 0.1385% |
| Cumulative variance with 2 components | 81.7361% |
| Components required for 95% variance | 3 |

These results are specific to the included synthetic dataset and are not universal PCA performance claims.

## Numerical Computing Notes

- Floating-point computations may produce very small rounding errors.
- Numerical verification uses tolerances such as `numpy.allclose()` where appropriate.
- Eigenvector signs and ordering can differ between valid numerical implementations.
- Sample closure checks are demonstrations of selected examples, not general mathematical proofs.
- Standardization parameters must be learned from training data only when PCA is used in a predictive Machine Learning pipeline.
- PCA is unsupervised and does not guarantee preservation of downstream predictive performance.

## Machine Learning Connections

| Linear Algebra concept | Machine Learning application |
|---|---|
| Dot Product | Linear Regression and neural network calculations |
| Matrix Multiplication | Dense neural network layers |
| Matrix Inverse / Pseudoinverse | Least-squares estimation |
| Rank and Linear Independence | Redundant feature detection |
| Eigenvalues and Eigenvectors | PCA and spectral methods |
| SVD | Matrix compression and recommendation systems |
| PCA | Dimensionality reduction and visualization |

## Learning Philosophy

This module emphasizes mathematical understanding before library shortcuts, practical NumPy implementation, numerical verification, reproducible experiments, and connections between mathematical concepts and Machine Learning.
