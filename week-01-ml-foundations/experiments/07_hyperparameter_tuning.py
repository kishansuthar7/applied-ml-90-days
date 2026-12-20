
# ============================================================
# APPLIED ML - 90 DAYS
# WEEK 01 - LESSON 10
# HYPERPARAMETER TUNING AND MODEL SELECTION
# ============================================================

import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import (
    GridSearchCV,
    KFold,
    RandomizedSearchCV,
    cross_val_score,
    train_test_split,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# ============================================================
# STEP 01: LOAD DATASET
# ============================================================

dataset = load_diabetes()

X = dataset.data
y = dataset.target

print("\n========== DATASET INFORMATION ==========")

print("Dataset Shape:", X.shape)
print("Target Shape:", y.shape)

print("Total Samples:", X.shape[0])
print("Total Features:", X.shape[1])


# ============================================================
# STEP 02: TRAIN-TEST SPLIT
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("\n========== DATA SPLITTING ==========")

print("X_train Shape:", X_train.shape)
print("y_train Shape:", y_train.shape)

print("X_test Shape:", X_test.shape)
print("y_test Shape:", y_test.shape)


# Verify sample dimensions

assert X_train.shape[0] == y_train.shape[0]
assert X_test.shape[0] == y_test.shape[0]


# ============================================================
# STEP 03: CONFIGURE CROSS-VALIDATION
# ============================================================

cv = KFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)


# ============================================================
# STEP 04: CREATE REUSABLE EVALUATION FUNCTION
# ============================================================

model_results = []


def evaluate_model(name, estimator, cv_rmse):

    # Predict on untouched testing data

    predictions = estimator.predict(X_test)

    # Evaluation metrics

    test_mae = mean_absolute_error(
        y_test,
        predictions
    )

    test_mse = mean_squared_error(
        y_test,
        predictions
    )

    test_rmse = np.sqrt(test_mse)

    test_r2 = r2_score(
        y_test,
        predictions
    )

    # Store results

    result = {
        "Model": name,
        "CV_RMSE": cv_rmse,
        "Test_MAE": test_mae,
        "Test_MSE": test_mse,
        "Test_RMSE": test_rmse,
        "Test_R2": test_r2
    }

    model_results.append(result)

    # Display results

    print(f"\nModel: {name}")

    print(f"CV RMSE: {cv_rmse:.4f}")
    print(f"Test MAE: {test_mae:.4f}")
    print(f"Test MSE: {test_mse:.4f}")
    print(f"Test RMSE: {test_rmse:.4f}")
    print(f"Test R2: {test_r2:.4f}")


# ============================================================
# STEP 05: BASELINE LINEAR REGRESSION
# ============================================================

print("\n========== BASELINE LINEAR REGRESSION ==========")

baseline_model = make_pipeline(
    StandardScaler(),
    LinearRegression()
)

# Cross-validation using training data ONLY

baseline_cv_scores = cross_val_score(
    estimator=baseline_model,
    X=X_train,
    y=y_train,
    cv=cv,
    scoring="neg_mean_squared_error",
    n_jobs=1
)

baseline_cv_rmse = np.sqrt(
    -baseline_cv_scores.mean()
)

# Train on complete training data

baseline_model.fit(
    X_train,
    y_train
)

print("Baseline CV RMSE:", baseline_cv_rmse)

evaluate_model(
    "Linear Regression",
    baseline_model,
    baseline_cv_rmse
)


# ============================================================
# STEP 06: RIDGE REGRESSION - GRID SEARCH
# ============================================================

print("\n========== RIDGE REGRESSION ==========")

ridge_pipeline = make_pipeline(
    StandardScaler(),
    Ridge()
)

ridge_parameters = {
    "ridge__alpha": np.logspace(-3, 3, 13)
}

ridge_search = GridSearchCV(
    estimator=ridge_pipeline,
    param_grid=ridge_parameters,
    scoring="neg_mean_squared_error",
    cv=cv,
    n_jobs=1
)

ridge_search.fit(
    X_train,
    y_train
)

best_ridge = ridge_search.best_estimator_

ridge_cv_rmse = np.sqrt(
    -ridge_search.best_score_
)

print("Best Ridge Parameters:")
print(ridge_search.best_params_)

evaluate_model(
    "Ridge Regression",
    best_ridge,
    ridge_cv_rmse
)


# ============================================================
# STEP 07: LASSO REGRESSION - GRID SEARCH
# ============================================================

print("\n========== LASSO REGRESSION ==========")

lasso_pipeline = make_pipeline(
    StandardScaler(),
    Lasso(
        max_iter=100000,
        tol=0.0001
    )
)

lasso_parameters = {
    "lasso__alpha": np.logspace(-3, 1, 10)
}

lasso_search = GridSearchCV(
    estimator=lasso_pipeline,
    param_grid=lasso_parameters,
    scoring="neg_mean_squared_error",
    cv=cv,
    n_jobs=1
)

lasso_search.fit(
    X_train,
    y_train
)

best_lasso = lasso_search.best_estimator_

lasso_cv_rmse = np.sqrt(
    -lasso_search.best_score_
)

print("Best Lasso Parameters:")
print(lasso_search.best_params_)

evaluate_model(
    "Lasso Regression",
    best_lasso,
    lasso_cv_rmse
)


# ============================================================
# STEP 08: ELASTIC NET - GRID SEARCH
# ============================================================

print("\n========== ELASTIC NET GRID SEARCH ==========")

elastic_pipeline = make_pipeline(
    StandardScaler(),
    ElasticNet(
        max_iter=100000,
        tol=0.0001
    )
)

elastic_parameters = {

    "elasticnet__alpha": [
        0.001,
        0.01,
        0.1,
        1.0,
        10.0
    ],

    "elasticnet__l1_ratio": [
        0.1,
        0.3,
        0.5,
        0.7,
        0.9
    ]
}

elastic_search = GridSearchCV(
    estimator=elastic_pipeline,
    param_grid=elastic_parameters,
    scoring="neg_mean_squared_error",
    cv=cv,
    n_jobs=1
)

elastic_search.fit(
    X_train,
    y_train
)

best_elastic = elastic_search.best_estimator_

elastic_cv_rmse = np.sqrt(
    -elastic_search.best_score_
)

print("Best Elastic Net Parameters:")
print(elastic_search.best_params_)

evaluate_model(
    "Elastic Net Grid Search",
    best_elastic,
    elastic_cv_rmse
)


# ============================================================
# STEP 09: ELASTIC NET - RANDOMIZED SEARCH
# ============================================================

print("\n========== ELASTIC NET RANDOMIZED SEARCH ==========")

elastic_random_parameters = {

    "elasticnet__alpha": np.logspace(
        -3,
        1,
        30
    ),

    "elasticnet__l1_ratio": np.linspace(
        0.05,
        0.95,
        20
    )
}

elastic_random_search = RandomizedSearchCV(
    estimator=elastic_pipeline,
    param_distributions=elastic_random_parameters,
    n_iter=20,
    scoring="neg_mean_squared_error",
    cv=cv,
    random_state=42,
    n_jobs=1
)

elastic_random_search.fit(
    X_train,
    y_train
)

best_random_elastic = elastic_random_search.best_estimator_

random_cv_rmse = np.sqrt(
    -elastic_random_search.best_score_
)

print("Best Randomized Search Parameters:")
print(elastic_random_search.best_params_)

evaluate_model(
    "Elastic Net Randomized Search",
    best_random_elastic,
    random_cv_rmse
)


# ============================================================
# STEP 10: FINAL MODEL COMPARISON
# ============================================================

print("\n========== FINAL MODEL COMPARISON ==========")

# Sort using cross-validation performance
# Lower CV RMSE is better

sorted_results = sorted(
    model_results,
    key=lambda result: result["CV_RMSE"]
)

for rank, result in enumerate(sorted_results, start=1):

    print(f"\nRank: {rank}")

    print("Model:", result["Model"])

    print(f"CV RMSE: {result['CV_RMSE']:.4f}")

    print(f"Test MAE: {result['Test_MAE']:.4f}")

    print(f"Test RMSE: {result['Test_RMSE']:.4f}")

    print(f"Test R2: {result['Test_R2']:.4f}")


# ============================================================
# STEP 11: SELECT BEST MODEL
# ============================================================

best_candidate = sorted_results[0]

print("\n========== BEST MODEL BASED ON CV ==========")

print("Selected Model:", best_candidate["Model"])

print("Best CV RMSE:", best_candidate["CV_RMSE"])

print("Corresponding Test RMSE:", best_candidate["Test_RMSE"])

print("\n========== EXPERIMENT COMPLETED ==========")
