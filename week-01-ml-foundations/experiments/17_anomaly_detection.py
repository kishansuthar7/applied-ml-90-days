
"""
Lesson 21: Anomaly Detection

Algorithms:
1. Isolation Forest
2. Local Outlier Factor (LOF)

Concepts:
- Normal observations and anomalies
- Contamination
- Isolation Forest
- Local Outlier Factor
- Precision, Recall and F1
- ROC-AUC
- Confusion Matrix
"""

import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import make_blobs
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import RobustScaler

# ============================================================
# STEP 1: GENERATE NORMAL DATA
# ============================================================

CENTERS = np.array([
    [-2.0, -2.0],
    [2.0, 2.0]
])

N_NORMAL = 500
N_ANOMALIES = 30

X_normal, _ = make_blobs(
    n_samples=N_NORMAL,
    centers=CENTERS,
    cluster_std=0.65,
    random_state=42
)


# ============================================================
# STEP 2: GENERATE ARTIFICIAL ANOMALIES
# ============================================================

rng = np.random.default_rng(42)

anomaly_batches = []
remaining = N_ANOMALIES

while remaining > 0:

    candidates = rng.uniform(
        low = -6,
        high = 6,
        size=(remaining * 3, 2)
    )

    distances = np.linalg.norm(
        candidates[:, np.newaxis, :] -
        CENTERS[np.newaxis, :, :],
        axis= 2
    )

    # Keep points sufficiently far from normal cluster centers
    valid_candidates = candidates[
        np.min(distances, axis=1) > 2.2
    ]

    selected = valid_candidates[:remaining]

    if len(selected) > 0:

        anomaly_batches.append(selected)

        remaining -= len(selected)

X_anomalies = np.vstack(anomaly_batches)


# ============================================================
# STEP 3: COMBINE DATA AND CREATE GROUND-TRUTH LABELS
# ============================================================

X = np.vstack([
    X_normal,
    X_anomalies
])

# 0 = Normal
# 1 = Anomaly

y_true = np.concatenate([
    np.zeros(N_NORMAL, dtype=int),
    np.ones(N_ANOMALIES, dtype=int)
])

# Shuffle observations
indices = rng.permutation(len(X))

X = X[indices]
y_true = y_true[indices]


print("\n========== DATASET INFORMATION ==========")

print(f"Dataset Shape: {X.shape}")
print(f"Total Samples: {len(X)}")
print(f"Normal Samples: {np.sum(y_true == 0)}")
print(f"Anomaly Samples: {np.sum(y_true == 1)}")

ANOMALY_RATE = np.mean(y_true)

print(
    f"Actual Anomaly Rate: "
    f"{ANOMALY_RATE * 100:.2f}%"
)


# ============================================================
# STEP 4: FEATURE SCALING
# ============================================================

# LOF is distance-based, so feature scaling matters.
# RobustScaler uses median and interquartile range.

scaler = RobustScaler()

X_scaled = scaler.fit_transform(X)

print("\n========== FEATURE SCALING ==========")

print(f"Scaled Shape: {X_scaled.shape}")

print(f"Scaled Feature Medians: {np.median(X_scaled, axis=0)}")


# ============================================================
# STEP 5: ISOLATION FOREST
# ============================================================

isolation_forest = IsolationForest(
    n_estimators=200,
    contamination=ANOMALY_RATE,
    random_state=42,
    n_jobs=-1
)

isolation_forest.fit(X_scaled)

# 1 = Normal
# -1 = Anomaly

if_predictions = isolation_forest.predict(X_scaled)

# Higher score means more anomalous
if_scores = -isolation_forest.score_samples(X_scaled)

print("\n========== ISOLATION FOREST ==========")

print(
    f"Predicted Normal: "
    f"{np.sum(if_predictions == 1)}"
)

print(
    f"Predicted Anomalies: "
    f"{np.sum(if_predictions == -1)}"
)


# ============================================================
# STEP 6: LOCAL OUTLIER FACTOR
# ============================================================

lof = LocalOutlierFactor(
    n_neighbors=20,
    contamination=ANOMALY_RATE
)

lof_predictions = lof.fit_predict(X_scaled)

# More negative original factor means more anomalous.
# Negate it so higher score means more anomalous.

lof_scores = -lof.negative_outlier_factor_

print("\n========== LOCAL OUTLIER FACTOR ==========")

print(
    f"Predicted Normal: "
    f"{np.sum(lof_predictions == 1)}"
)

print(
    f"Predicted Anomalies: "
    f"{np.sum(lof_predictions == -1)}"
)


# ============================================================
# STEP 7: EVALUATION FUNCTION
# ============================================================

def evaluate_model(
    model_name,
    predictions,
    anomaly_scores
):

    # Convert predictions:
    # 1 = Normal, -1 = Anomaly
    # becomes:
    # 0 = Normal, 1 = Anomaly

    y_pred = (predictions == -1).astype(int)

    precision = precision_score(
        y_true,
        y_pred,
        zero_division=0
    )

    recall = recall_score(
        y_true,
        y_pred,
        zero_division=0
    )

    f1 = f1_score(
        y_true,
        y_pred,
        zero_division=0
    )

    roc_auc = roc_auc_score(
        y_true,
        anomaly_scores
    )

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    )

    print(f"\n========== {model_name} EVALUATION ==========")

    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1 Score: {f1:.4f}")
    print(f"ROC-AUC: {roc_auc:.4f}")

    print("\nConfusion Matrix:")
    print(cm)

    return {
        "Model": model_name,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1,
        "ROC-AUC": roc_auc
    }


# ============================================================
# STEP 8: EVALUATE BOTH MODELS
# ============================================================

if_results = evaluate_model(
    "Isolation Forest",
    if_predictions,
    if_scores
)

lof_results = evaluate_model(
    "Local Outlier Factor",
    lof_predictions,
    lof_scores
)


# ============================================================
# STEP 9: CREATE COMPARISON TABLE
# ============================================================

print("\n========== MODEL COMPARISON ==========")

for result in [if_results, lof_results]:

    print(f"\nModel: {result['Model']}")

    for metric in [
        "Precision",
        "Recall",
        "F1 Score",
        "ROC-AUC"
    ]:

        print(
            f"{metric}: {result[metric]:.4f}"
        )


# ============================================================
# STEP 10: VISUALIZE GROUND TRUTH AND PREDICTIONS
# ============================================================

fig, axes = plt.subplots(
    1,
    3,
    figsize=(16, 5)
)


def plot_anomalies(
    ax,
    labels,
    title,
    ground_truth=False
):

    if ground_truth:

        normal_mask = labels == 0
        anomaly_mask = labels == 1

    else:

        normal_mask = labels == 1
        anomaly_mask = labels == -1

    ax.scatter(
        X_scaled[normal_mask, 0],
        X_scaled[normal_mask, 1],
        c="tab:blue",
        s=25,
        alpha=0.65,
        label="Normal"
    )

    ax.scatter(
        X_scaled[anomaly_mask, 0],
        X_scaled[anomaly_mask, 1],
        c="tab:red",
        marker="x",
        s=65,
        label="Anomaly"
    )

    ax.set_title(title)

    ax.set_xlabel("Feature 1 (Robust Scaled)")
    ax.set_ylabel("Feature 2 (Robust Scaled)")

    ax.legend()
    ax.grid(True)


plot_anomalies(
    axes[0],
    y_true,
    "Actual Ground Truth",
    ground_truth=True
)

plot_anomalies(
    axes[1],
    if_predictions,
    "Isolation Forest Predictions"
)

plot_anomalies(
    axes[2],
    lof_predictions,
    "LOF Predictions"
)

fig.suptitle(
    "Isolation Forest vs Local Outlier Factor",
    fontsize=14
)

plt.tight_layout()
plt.show()


# ============================================================
# STEP 11: ANOMALY SCORE DISTRIBUTION
# ============================================================

fig, axes = plt.subplots(
    1,
    2,
    figsize=(12, 5)
)

score_data = [
    (
        axes[0],
        if_scores,
        "Isolation Forest Anomaly Scores"
    ),
    (
        axes[1],
        lof_scores,
        "LOF Anomaly Scores"
    )
]

for ax, scores, title in score_data:

    ax.hist(
        scores[y_true == 0],
        bins=25,
        alpha=0.65,
        label="Normal"
    )

    ax.hist(
        scores[y_true == 1],
        bins=25,
        alpha=0.65,
        label="Actual Anomalies"
    )

    ax.set_title(title)
    ax.set_xlabel("Anomaly Score")
    ax.set_ylabel("Number of Samples")

    ax.legend()
    ax.grid(True)

plt.tight_layout()
plt.show()


# ============================================================
# STEP 12: FINAL SUMMARY
# ============================================================

print("\n========== FINAL SUMMARY ==========")

print(f"Total Samples: {len(X)}")

print(f"Actual Anomalies: {N_ANOMALIES}")

print(
    f"Isolation Forest Detected: "
    f"{np.sum(if_predictions == -1)}"
)

print(
    f"LOF Detected: "
    f"{np.sum(lof_predictions == -1)}"
)

print("\nAnomaly Detection Experiment Completed Successfully!")
