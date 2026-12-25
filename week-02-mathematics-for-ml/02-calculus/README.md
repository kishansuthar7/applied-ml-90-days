# Calculus and Optimization for Machine Learning

A practical, implementation-based Calculus module covering derivatives, gradients, optimization, constrained optimization, and numerical gradient verification. The ten lessons are standalone Python scripts using NumPy and include numerical demonstrations and self-checks.

## Learning Objectives

By completing these lessons, you should be able to:

- Interpret functions, limits, derivatives, and rates of change.
- Calculate partial derivatives and gradients for multivariable functions.
- Apply the chain rule and understand forward and backward computational passes.
- Use second-order derivatives and Hessian matrices to study curvature and stationary points.
- Approximate functions using Taylor and Maclaurin expansions.
- Implement Gradient Descent and understand learning-rate choices.
- Explain learning-rate schedules and adaptive optimizers such as Momentum, AdaGrad, RMSProp, and Adam.
- Distinguish convex and non-convex optimization landscapes.
- Formulate equality- and inequality-constrained optimization problems using Lagrange multipliers and KKT conditions.
- Estimate numerical derivatives and gradients, and use gradient checking to verify analytical implementations.

## Lesson Roadmap

| Lesson | Script | Main concepts |
|---|---|---|
| 01 | `01_functions_limits_and_derivatives.py` | Functions, limits, difference quotients, average rate of change, numerical derivatives, tangent lines |
| 02 | `02_partial_derivatives_and_gradients.py` | Partial derivatives, gradient vectors, gradient magnitude, numerical verification, descent direction |
| 03 | `03_chain_rule_and_computational_graphs.py` | Chain rule, nested functions, multivariable chain rule, computational graphs, forward and backward passes |
| 04 | `04_second_order_derivatives_and_hessian.py` | Second derivatives, mixed partials, Hessian matrices, curvature, stationary-point classification, Newton's method |
| 05 | `05_taylor_series_and_approximation.py` | Maclaurin series, Taylor expansions, first- and second-order multivariable approximations |
| 06 | `06_optimization_and_gradient_descent.py` | Objective functions, iterative optimization, convergence, single- and multivariable Gradient Descent, Linear Regression |
| 07 | `07_learning_rate_scheduling_and_adaptive_optimizers.py` | Step, exponential, and cosine schedules; Momentum, AdaGrad, RMSProp, Adam |
| 08 | `08_convex_optimization_and_landscapes.py` | Convexity, global and local minima, saddle points, Hessian-based classification, non-convex objectives |
| 09 | `09_constrained_optimization_lagrange_multipliers_kkt.py` | Equality constraints, inequality constraints, Lagrange multipliers, KKT conditions, active and inactive constraints |
| 10 | `10_numerical_optimization_and_gradient_checking.py` | Finite differences, step-size sensitivity, numerical gradients, gradient checking, Linear Regression optimization |

## Mathematical Foundations

### 1. Derivatives and rates of change

The derivative is the limit of the difference quotient when the limit exists:

\[
f'(x)=\lim_{h\to 0}\frac{f(x+h)-f(x)}{h}
\]

A central finite-difference approximation is:

\[
f'(x)\approx\frac{f(x+h)-f(x-h)}{2h}
\]

### 2. Partial derivatives and gradients

For a scalar function of several variables, the gradient collects its first partial derivatives:

\[
\nabla f(\mathbf{x})=
\begin{bmatrix}
\frac{\partial f}{\partial x_1} & \cdots & \frac{\partial f}{\partial x_n}
\end{bmatrix}^{T}
\]

The gradient points in the direction of steepest local increase. Its negative is the direction of steepest local decrease under the usual Euclidean geometry.

### 3. Chain rule

For a composition of differentiable single-variable functions:

\[
\frac{dy}{dx}=\frac{dy}{du}\frac{du}{dx}
\]

The multivariable chain rule extends this idea to computational graphs and functions with multiple intermediate variables.

### 4. Hessian matrix and second-order behavior

The Hessian contains the second-order partial derivatives:

\[
H_f(\mathbf{x})=\begin{bmatrix}
\frac{\partial^2 f}{\partial x_1^2} & \cdots & \frac{\partial^2 f}{\partial x_1\partial x_n}\\
\vdots & \ddots & \vdots\\
\frac{\partial^2 f}{\partial x_n\partial x_1} & \cdots & \frac{\partial^2 f}{\partial x_n^2}
\end{bmatrix}
\]

At a stationary point of a twice-differentiable function, a positive-definite Hessian indicates a strict local minimum, while a negative-definite Hessian indicates a strict local maximum. An indefinite Hessian indicates a saddle point. A semidefinite Hessian may be inconclusive.

### 5. Taylor approximation

A first-order multivariable approximation around \(\mathbf{x}_0\) is:

\[
f(\mathbf{x}_0+\Delta\mathbf{x})\approx f(\mathbf{x}_0)+\nabla f(\mathbf{x}_0)^T\Delta\mathbf{x}
\]

The second-order approximation adds the curvature term:

\[
f(\mathbf{x}_0+\Delta\mathbf{x})\approx f(\mathbf{x}_0)+\nabla f(\mathbf{x}_0)^T\Delta\mathbf{x}+\frac{1}{2}\Delta\mathbf{x}^T H_f(\mathbf{x}_0)\Delta\mathbf{x}
\]

### 6. Gradient Descent

The basic parameter update is:

\[
\theta_{t+1}=\theta_t-\eta\nabla J(\theta_t)
\]

where \(\eta\) is the learning rate and \(J\) is the objective or loss function. A learning rate that is too large may cause divergence or oscillation; one that is too small may make optimization unnecessarily slow.

### 7. Constrained optimization and KKT conditions

For inequality constraints written as \(g_i(\mathbf{x})\leq 0\), the Lagrangian is:

\[
\mathcal{L}(\mathbf{x},\boldsymbol{\lambda})=f(\mathbf{x})+\sum_i\lambda_i g_i(\mathbf{x})
\]

The KKT conditions include:

- **Stationarity:** the gradient of the Lagrangian with respect to the primal variables is zero.
- **Primal feasibility:** the original constraints are satisfied.
- **Dual feasibility:** \(\lambda_i\geq 0\) for inequality constraints in this convention.
- **Complementary slackness:** \(\lambda_i g_i(\mathbf{x})=0\).

Equality-constraint multipliers are unrestricted in sign. KKT conditions are not automatically sufficient for every non-convex problem; the assumptions and constraint qualifications matter.

### 8. Numerical gradient checking

For a parameter vector \(\boldsymbol{\theta}\), the central-difference estimate for component \(i\) is:

\[
\frac{\partial J}{\partial\theta_i}\approx\frac{J(\boldsymbol{\theta}+h\mathbf{e}_i)-J(\boldsymbol{\theta}-h\mathbf{e}_i)}{2h}
\]

Gradient checking compares this numerical estimate with the analytical gradient. It is primarily a debugging and verification technique, not usually the gradient method used to train large models.

## Running the Lessons

Run an individual lesson from the repository root using the project's virtual environment:

```powershell
.\.venv\Scripts\python.exe .\week-02-mathematics-for-ml\02-calculus\01_functions_limits_and_derivatives.py
```

Replace the filename to run another lesson.

### Run all ten Calculus lessons

```powershell
$python = ".\.venv\Scripts\python.exe"
$folder = ".\week-02-mathematics-for-ml\02-calculus"
$files = Get-ChildItem $folder -Filter "*.py" -File | Sort-Object Name

if ($files.Count -ne 10) {
    throw "Expected 10 Python lesson files, found $($files.Count)."
}

foreach ($file in $files) {
    Write-Host "`nRunning $($file.Name)" -ForegroundColor Cyan
    & $python $file.FullName
    if ($LASTEXITCODE -ne 0) {
        throw "Lesson execution failed: $($file.Name)"
    }
}

Write-Host "`nALL 10 CALCULUS SCRIPTS EXECUTED SUCCESSFULLY!" -ForegroundColor Green
```

## Testing

A pytest integration test launches each lesson in a separate Python process and verifies its exit code and expected success marker.

Run only the Calculus integration tests:

```powershell
.\.venv\Scripts\python.exe -m pytest -v .\tests\test_calculus_lessons.py
```

Run the complete repository test suite:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

Compile the Calculus scripts:

```powershell
.\.venv\Scripts\python.exe -m compileall -q .\week-02-mathematics-for-ml\02-calculus
```

## Numerical Computing Notes

- Finite-difference estimates depend on the step size. A step that is too large increases truncation error; a step that is too small can increase floating-point cancellation and rounding error.
- Central differences are often more accurate than forward or backward differences for smooth functions, but they require evaluating the objective on both sides of a point.
- Numerical gradient checking is computationally expensive as the parameter count grows because it requires repeated objective evaluations.
- Gradient-check tolerances should account for floating-point precision and the scale of the gradients.
- A small gradient or a small change in loss is a convergence indicator, not a universal proof of global optimality.
- For general non-convex objectives, different initial points may converge to different local minima or saddle regions.
- KKT conditions must be interpreted with the problem's constraint convention and relevant regularity assumptions.

## Machine Learning Connections

| Calculus concept | Machine Learning application |
|---|---|
| Derivatives | Sensitivity of predictions and losses to parameters |
| Partial derivatives and gradients | Parameter updates in model training |
| Chain rule | Backpropagation in neural networks |
| Hessian | Curvature, second-order optimization, and local analysis |
| Taylor approximation | Local approximation of objective functions |
| Gradient Descent | Linear Regression and neural network training |
| Learning-rate schedules | Controlling optimization step sizes |
| Adaptive optimizers | Per-parameter learning-rate adaptation |
| Convexity | Understanding when local minima are global minima |
| Lagrange multipliers and KKT | Constrained learning and optimization problems |
| Gradient checking | Debugging analytical derivatives and backpropagation implementations |

## Learning Philosophy

This module emphasizes mathematical understanding, practical NumPy implementation, numerical verification, and clear connections between Calculus and Machine Learning. The scripts are educational demonstrations; their examples do not replace the assumptions and convergence analysis required for general optimization problems.
