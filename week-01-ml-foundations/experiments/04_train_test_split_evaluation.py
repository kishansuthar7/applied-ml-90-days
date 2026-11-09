import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# Input features

X = np.array([
    [1, 60, 1],
    [2, 70, 2],
    [3, 75, 2],
    [4, 80, 3],
    [5, 90, 4],
    [6, 95, 5]
], dtype=float)


# Target values

y = np.array(
    [30, 40, 46, 55, 65, 74],
    dtype=float
)

# Train-Test Split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.33,
    random_state=42
)


print("Training Feature Shape:", X_train.shape)
print("Testing Feature Shape:", X_test.shape)

print("Training Target Shape:", y_train.shape)
print("Testing Target Shape:", y_test.shape)

# Preprocessing + Model Pipeline

model = make_pipeline(
    StandardScaler(),
    LinearRegression()
)

# Model Training

model.fit(X_train, y_train)

print("\nModel Training Completed!")

# Training Predictions

train_predictions = model.predict(X_train)


# Testing Predictions

test_predictions = model.predict(X_test)


print("\nActual Test Values:")
print(y_test)

print("\nPredicted Test Values:")
print(test_predictions)

# Evaluation Metrics

train_mse = mean_squared_error(
    y_train,
    train_predictions
)

test_mse = mean_squared_error(
    y_test,
    test_predictions
)

test_mae = mean_absolute_error(
    y_test,
    test_predictions
)

test_rmse = np.sqrt(test_mse)

test_r2 = r2_score(
    y_test,
    test_predictions
)


print("\n========== MODEL EVALUATION ==========")

print("Training MSE:", train_mse)

print("Testing MSE:", test_mse)

print("Testing MAE:", test_mae)

print("Testing RMSE:", test_rmse)

print("Testing R2 Score:", test_r2)