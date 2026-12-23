
"""
Lesson 22: Anomaly Detection Threshold Optimization

Algorithms:
1. Isolation Forest
2. Local Outlier Factor

Concepts:
- Train / Validation / Test split
- Continuous anomaly scores
- Precision-Recall Curve
- Threshold optimization
- F1 optimization
- Independent test evaluation
- PR-AUC and ROC-AUC
"""

import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import make_blobs
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import RobustScaler

# ============================================================
# STEP 1: GENERATE SYNTHETIC DATASET
# ============================================================

CENTERS = np.array([
    [-2.0, -2.0],
    [2.0, 2.0]
])

N_NORMAL = 1000
N_ANOMALIES = 60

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
        low=-6,
        high=6,
        size=(remaining * 3, 2)
    )

    distances = np.linalg.norm(
        candidates[:, np.newaxis, :] -
        CENTERS[np.newaxis, :, :],
        axis=2
    )

    valid_candidates = candidates[
        np.min(distances, axis=1) > 2.2
    ]

    selected = valid_candidates[:remaining]

    if len(selected) > 0:

        anomaly_batches.append(selected)

        remaining -= len(selected)


X_anomalies = np.vstack(anomaly_batches)


# ============================================================
# STEP 3: COMBINE DATA AND CREATE LABELS
# ============================================================

X = np.vstack([
    X_normal,
    X_anomalies
])

# 0 = Normal
# 1 = Anomaly

y = np.concatenate([
    np.zeros(N_NORMAL, dtype=int),
    np.ones(N_ANOMALIES, dtype=int)
])

indices = rng.permutation(len(X))

X = X[indices]
y = y[indices]


print("\n========== DATASET INFORMATION ==========")

print(f"Dataset Shape: {X.shape}")
print(f"Normal Samples: {np.sum(y == 0)}")
print(f"Anomaly Samples: {np.sum(y == 1)}")


# ============================================================
# STEP 4: TRAIN / VALIDATION / TEST SPLIT
# ============================================================

X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y,
    test_size=0.40,
    stratify=y,
    random_state=42
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.50,
    stratify=y_temp,
    random_state=42
)

print("\n========== DATA SPLIT ==========")

print(
    f"Training: {X_train.shape[0]} "
    f"({np.sum(y_train == 1)} anomalies)"
)

print(
    f"Validation: {X_val.shape[0]} "
    f"({np.sum(y_val == 1)} anomalies)"
)

print(
    f"Testing: {X_test.shape[0]} "
    f"({np.sum(y_test == 1)} anomalies)"
)


# ============================================================
# STEP 5: FEATURE SCALING
# ============================================================

scaler = RobustScaler()

X_train_scaled = scaler.fit_transform(X_train)

X_val_scaled = scaler.transform(X_val)

X_test_scaled = scaler.transform(X_test)

print("\n========== FEATURE SCALING ==========")

print("Scaler fitted only on training data.")


# ============================================================
# STEP 6: TRAIN ISOLATION FOREST
# ============================================================

isolation_forest = IsolationForest(
    n_estimators=200,
    contamination="auto",
    random_state=42,
    n_jobs=-1
)

isolation_forest.fit(X_train_scaled)


# score_samples: lower values = more anomalous
# Negate so higher values = more anomalous

if_val_scores = -isolation_forest.score_samples(
    X_val_scaled
)

if_test_scores = -isolation_forest.score_samples(
    X_test_scaled
)


# ============================================================
# STEP 7: TRAIN LOCAL OUTLIER FACTOR
# ============================================================

lof = LocalOutlierFactor(
    n_neighbors=20,
    novelty=True,
    contamination="auto"
)

lof.fit(X_train_scaled)


# For held-out data, use score_samples().
# Lower score_samples = more abnormal.

lof_val_scores = -lof.score_samples(
    X_val_scaled
)

lof_test_scores = -lof.score_samples(
    X_test_scaled
)


# ============================================================
# STEP 8: OPTIMIZE THRESHOLD ON VALIDATION DATA
# ============================================================

def find_best_threshold(
    y_true,
    anomaly_scores
):

    precision, recall, thresholds = precision_recall_curve(
        y_true,
        anomaly_scores
    )

    # The final precision and recall entries do not
    # correspond to an actual threshold.
    precision_values = precision[:-1]

    recall_values = recall[:-1]

    f1_values = (
        2 * precision_values * recall_values
        / (precision_values + recall_values + 1e-12)
    )

    best_index = np.argmax(f1_values)

    best_threshold = thresholds[best_index]

    best_precision = precision_values[best_index]

    best_recall = recall_values[best_index]

    best_f1 = f1_values[best_index]

    return (
        best_threshold,
        best_precision,
        best_recall,
        best_f1,
        precision,
        recall,
        thresholds
    )


# ============================================================
# STEP 9: OPTIMIZE BOTH MODELS
# ============================================================

print("\n========== VALIDATION THRESHOLD OPTIMIZATION ==========")

if_threshold_results = find_best_threshold(
    y_val,
    if_val_scores
)

lof_threshold_results = find_best_threshold(
    y_val,
    lof_val_scores
)


threshold_results = {
    "Isolation Forest": if_threshold_results,
    "LOF": lof_threshold_results
}

for model_name, result in threshold_results.items():

    threshold, precision, recall, f1, _, _, _ = result

    print(f"\nModel: {model_name}")

    print(f"Optimal Threshold: {threshold:.6f}")

    print(f"Validation Precision: {precision:.4f}")

    print(f"Validation Recall: {recall:.4f}")

    print(f"Validation F1: {f1:.4f}")


# ============================================================
# STEP 10: TEST SET EVALUATION
# ============================================================

def evaluate_test_set(
    model_name,
    scores,
    threshold
):

    # Higher anomaly score means anomaly.
    predictions = (
        scores >= threshold
    ).astype(int)

    precision = precision_score(
        y_test,
        predictions,
        zero_division=0
    )

    recall = recall_score(
        y_test,
        predictions,
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        predictions,
        zero_division=0
    )

    roc_auc = roc_auc_score(
        y_test,
        scores
    )

    pr_auc = average_precision_score(
        y_test,
        scores
    )

    cm = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1]
    )

    print(f"\n========== {model_name} TEST RESULTS ==========")

    print(f"Threshold: {threshold:.6f}")

    print(f"Precision: {precision:.4f}")

    print(f"Recall: {recall:.4f}")

    print(f"F1 Score: {f1:.4f}")

    print(f"ROC-AUC: {roc_auc:.4f}")

    print(f"Average Precision: {pr_auc:.4f}")

    print("\nConfusion Matrix:")
    print(cm)

    return {
        "Model": model_name,
        "Threshold": threshold,
        "Precision": precision,
        "Recall": recall,
        "F1": f1,
        "ROC-AUC": roc_auc,
        "PR-AUC": pr_auc
    }


# Use validation-selected thresholds on test data.
# Do not optimize again on test labels.

if_test_result = evaluate_test_set(
    "Isolation Forest",
    if_test_scores,
    if_threshold_results[0]
)

lof_test_result = evaluate_test_set(
    "LOF",
    lof_test_scores,
    lof_threshold_results[0]
)


# ============================================================
# STEP 11: VISUALIZE PRECISION AND RECALL VS THRESHOLD
# ============================================================

fig, axes = plt.subplots(
    1,
    2,
    figsize=(13, 5)
)

for ax, model_name in zip(
    axes,
    ["Isolation Forest", "LOF"]
):

    result = threshold_results[model_name]

    threshold = result[0]
    precision = result[4][:-1]
    recall = result[5][:-1]
    thresholds = result[6]

    ax.plot(
        thresholds,
        precision,
        label="Precision"
    )

    ax.plot(
        thresholds,
        recall,
        label="Recall"
    )

    ax.axvline(
        threshold,
        linestyle="--",
        label="Selected Threshold"
    )

    ax.set_title(model_name)

    ax.set_xlabel("Anomaly Threshold")

    ax.set_ylabel("Score")

    ax.legend()

    ax.grid(True)


fig.suptitle(
    "Precision and Recall vs Anomaly Threshold"
)

plt.tight_layout()
plt.show()


# ============================================================
# STEP 12: FINAL COMPARISON
# ============================================================

print("\n========== FINAL MODEL COMPARISON ==========")

for result in [
    if_test_result,
    lof_test_result
]:

    print(f"\nModel: {result['Model']}")

    print(f"Selected Threshold: {result['Threshold']:.6f}")

    print(f"Test F1: {result['F1']:.4f}")

    print(f"Test ROC-AUC: {result['ROC-AUC']:.4f}")

    print(f"Test PR-AUC: {result['PR-AUC']:.4f}")


print("\nThreshold Optimization Completed Successfully!")
