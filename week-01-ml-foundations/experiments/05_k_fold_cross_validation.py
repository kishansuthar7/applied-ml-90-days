
import numpy as np

from sklearn.datasets import load_diabetes

from sklearn.model_selection import (
    KFold,
    cross_validate
)

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline



# Load the Diabetes Regression Dataset

dataset = load_diabetes()

X = dataset.data
y = dataset.target

feature_names = dataset.feature_names


# Inspect the Dataset

print("========== DATASET INFORMATION ==========")

print("Dataset Shape:", X.shape)

print("Target Shape:", y.shape)

print("Number of Samples:", X.shape[0])

print("Number of Features:", X.shape[1])

print("\nFeature Names:")

print(feature_names)



# Create 5-Fold Cross-Validation

kf = KFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)


print("\n========== K-FOLD SPLITTING ==========")

for fold, (train_indices, validation_indices) in enumerate(
    kf.split(X),
    start=1
):

    print(f"\nFold {fold}")

    print("Training Samples:", len(train_indices))

    print("Validation Samples:", len(validation_indices))



# Create Preprocessing and Model Pipeline

model = make_pipeline(
    StandardScaler(),
    LinearRegression()
)



# Define Evaluation Metrics

scoring = {
    "mae": "neg_mean_absolute_error",
    "mse": "neg_mean_squared_error",
    "r2": "r2"
}


# Perform Cross-Validation

cv_results = cross_validate(
    estimator=model,
    X=X,
    y=y,
    cv=kf,
    scoring=scoring,
    return_train_score=True,
    n_jobs=1
)



# Extract Evaluation Results

train_mae = -cv_results["train_mae"]

validation_mae = -cv_results["test_mae"]

validation_mse = -cv_results["test_mse"]

validation_rmse = np.sqrt(validation_mse)

validation_r2 = cv_results["test_r2"]


# Display Fold-Wise Results

print("\n========== FOLD-WISE EVALUATION ==========")

for fold in range(5):

    print(f"\nFold {fold + 1}")

    print(f"Training MAE: {train_mae[fold]:.4f}")

    print(f"Validation MAE: {validation_mae[fold]:.4f}")

    print(f"Validation RMSE: {validation_rmse[fold]:.4f}")

    print(f"Validation R2: {validation_r2[fold]:.4f}")



# Aggregate Cross-Validation Results

print("\n========== CROSS-VALIDATION SUMMARY ==========")

print(
    f"Mean Validation MAE: "
    f"{validation_mae.mean():.4f}"
)

print(
    f"MAE Standard Deviation: "
    f"{validation_mae.std(ddof=1):.4f}"
)

print(
    f"Mean Validation RMSE: "
    f"{validation_rmse.mean():.4f}"
)

print(
    f"Mean Validation R2: "
    f"{validation_r2.mean():.4f}"
)

print(
    f"R2 Standard Deviation: "
    f"{validation_r2.std(ddof=1):.4f}"
)

print("\nCross-Validation Completed Successfully!")


