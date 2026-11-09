import numpy as np

# Input feature: Hours studied
X = np.array([1, 2, 3, 4, 5], dtype=float)

# Target: Examination scores
y = np.array([25, 35, 45, 55, 65], dtype=float)


print("Input Features (X):", X)
print("Target Values (y):", y)

print("Shape of X:", X.shape)
print("Shape of y:", y.shape)

print("Number of samples:", len(X))


# Model Parameters
weight = 5.0
bias = 10.0


# Prediction Function
def predict(X, weight, bias):
    return weight * X + bias


# Generate Predictions
predictions = predict(X, weight, bias)

print("\nActual Values:", y)
print("Predicted Values:", predictions)


# Mean Squared Error Function
def calculate_mse(actual, predicted):

    errors = actual - predicted

    squared_errors = errors ** 2

    mse = np.mean(squared_errors)

    return mse

# Calculate Model Error
mse = calculate_mse(y, predictions)

print("\nMean Squared Error:", mse)


# Gradient Descent Training Function

def train_gradient_descent(
    X,
    y,
    learning_rate=0.01,
    epochs=3000
):

    # Number of training samples
    n = len(X)

    # Initialize model parameters
    weight = 0.0
    bias = 0.0

    # Store error after every iteration
    loss_history = []

    # Training loop
    for epoch in range(epochs):

        # Step 1: Make predictions
        predictions = predict(X, weight, bias)

        # Step 2: Calculate prediction errors
        errors = predictions - y

        # Step 3: Calculate gradients
        dw = (2 / n) * np.sum(errors * X)

        db = (2 / n) * np.sum(errors)

        # Step 4: Update parameters
        weight = weight - learning_rate * dw

        bias = bias - learning_rate * db

        # Step 5: Calculate updated MSE
        updated_predictions = predict(X, weight, bias)

        mse = calculate_mse(y, updated_predictions)

        loss_history.append(mse)

    return weight, bias, loss_history


# Train the Linear Regression Model

trained_weight, trained_bias, loss_history = train_gradient_descent(
    X,
    y,
    learning_rate=0.01,
    epochs=3000
)

print("\n========== TRAINED MODEL ==========")

print("Learned Weight:", trained_weight)

print("Learned Bias:", trained_bias)

print("Final MSE:", loss_history[-1])


# Predictions using trained parameters

final_predictions = predict(
    X,
    trained_weight,
    trained_bias
)

print("\nActual Values:", y)

print("Predicted Values:", final_predictions)

# Predict the score for 6 study hours

new_prediction = predict(
    np.array([6.0]),
    trained_weight,
    trained_bias
)

print("\nPredicted score for 6 study hours:", new_prediction[0])
