
# ==========================================================
# DAY 04 - LESSON 09
# BIAS-VARIANCE TRADE-OFF AND REGULARIZATION
# ==========================================================

import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import KFold, cross_validate, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

# ==========================================================
# EXPERIMENT 01: UNDERFITTING VS OVERFITTING
# ==========================================================

print("\n========== EXPERIMENT 01: MODEL COMPLEXITY ==========")

# Generate a reproducible nonlinear dataset

rng = np.random.default_rng(42)

X_curve = np.linspace(-1, 1, 60).reshape(-1, 1)

y_curve = (
    np.sin(2 * np.pi * X_curve).ravel()
    + rng.normal(0, 0.20, X_curve.shape[0])
)

# Split dataset

X_train_curve, X_test_curve, y_train_curve, y_test_curve = train_test_split(
    X_curve,
    y_curve,
    test_size=0.30,
    random_state=42
)

# Different model complexities

degrees = [1, 4, 15]

complexity_results = []

fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharey=True)

x_grid = np.linspace(-1, 1, 300).reshape(-1, 1)

for ax, degree in zip(axes, degrees):

    # Build polynomial regression pipeline

    model = make_pipeline(
        PolynomialFeatures(
            degree=degree,
            include_bias=False
        ),
        StandardScaler(),
        LinearRegression()
    )

    # Train model

    model.fit(X_train_curve, y_train_curve)

    # Predictions

    train_predictions = model.predict(X_train_curve)

    test_predictions = model.predict(X_test_curve)

    # Calculate errors

    train_mse = mean_squared_error(
        y_train_curve,
        train_predictions
    )

    test_mse = mean_squared_error(
        y_test_curve,
        test_predictions
    )

    complexity_results.append(
        (degree, train_mse, test_mse)
    )

    print(f"\nPolynomial Degree: {degree}")
    print(f"Training MSE: {train_mse:.4f}")
    print(f"Testing MSE: {test_mse:.4f}")

    # Visualize model behaviour

    ax.scatter(
        X_train_curve.ravel(),
        y_train_curve,
        label="Training Data"
    )

    ax.scatter(
        X_test_curve.ravel(),
        y_test_curve,
        label="Testing Data",
        marker="x"
    )

    ax.plot(
        x_grid.ravel(),
        model.predict(x_grid),
        label=f"Degree {degree} Model"
    )

    ax.plot(
        x_grid.ravel(),
        np.sin(2 * np.pi * x_grid).ravel(),
        linestyle="--",
        label="Underlying Pattern"
    )

    ax.set_title(f"Polynomial Degree: {degree}")
    ax.set_xlabel("Input Feature")
    ax.grid(True)
    ax.legend()

axes[0].set_ylabel("Target Value")

plt.suptitle("Underfitting vs Overfitting")
plt.tight_layout()
plt.show()


# ==========================================================
# EXPERIMENT 02: REGULARIZATION
# ==========================================================

print("\n========== EXPERIMENT 02: REGULARIZATION ==========")

# Load real-world regression dataset

dataset = load_diabetes()

X = dataset.data
y = dataset.target

# Five-fold cross-validation

cv = KFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# Define models

models = {

    "Linear Regression": make_pipeline(
        StandardScaler(),
        LinearRegression()
    ),

    "Ridge Regression": make_pipeline(
        StandardScaler(),
        Ridge(alpha=1.0)
    ),

    "Lasso Regression": make_pipeline(
        StandardScaler(),
        Lasso(alpha=0.1, max_iter=20000)
    ),

    "ElasticNet Regression": make_pipeline(
        StandardScaler(),
        ElasticNet(
            alpha=0.1,
            l1_ratio=0.5,
            max_iter=20000
        )
    )
}

# Evaluation metrics

scoring = {
    "mae": "neg_mean_absolute_error",
    "mse": "neg_mean_squared_error",
    "r2": "r2"
}

print("\n========== MODEL COMPARISON ==========")

# Evaluate each model

for name, model in models.items():

    results = cross_validate(
        estimator=model,
        X=X,
        y=y,
        cv=cv,
        scoring=scoring,
        n_jobs=1
    )

    mean_mae = -results["test_mae"].mean()

    mean_mse = -results["test_mse"].mean()

    mean_r2 = results["test_r2"].mean()

    std_r2 = results["test_r2"].std(ddof=1)

    print(f"\nModel: {name}")

    print(f"Mean MAE: {mean_mae:.4f}")

    print(f"Mean MSE: {mean_mse:.4f}")

    print(f"Mean R2: {mean_r2:.4f}")

    print(f"R2 Standard Deviation: {std_r2:.4f}")


print("\n========== ALL EXPERIMENTS COMPLETED ==========")
