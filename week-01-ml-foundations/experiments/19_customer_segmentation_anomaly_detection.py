
"""
DAY 12 - LESSON 23
Customer Intelligence Engine

Project:
Customer Segmentation + Anomaly Detection

Algorithms:
1. Isolation Forest
2. K-Means Clustering
3. PCA

Dataset:
600 Normal Customers
12 Artificially Injected Anomalies

Features:
- Age
- Annual Income
- Spending Score
- Average Transaction Value
- Visits in Last 90 Days
- Days Since Last Purchase

Outputs:
- Customer Segments CSV
- Cluster Profiles CSV
- K Selection Metrics CSV
- Anomaly Detection Metrics CSV
- K Selection Graph
- PCA Customer Segmentation Graph
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    silhouette_score,
)
from sklearn.preprocessing import RobustScaler

# ============================================================
# STEP 1: PROJECT CONFIGURATION
# ============================================================

RANDOM_STATE = 42

NORMAL_CUSTOMERS_PER_SEGMENT = 150
N_NORMAL_CUSTOMERS = 600
N_ANOMALIES = 12

FEATURE_COLUMNS = [
    "age",
    "annual_income_k",
    "spending_score",
    "avg_transaction_value",
    "visits_last_90d",
    "days_since_last_purchase"
]

rng = np.random.default_rng(RANDOM_STATE)

PROJECT_ROOT = Path(__file__).resolve().parents[2]

OUTPUT_DIR = (
    PROJECT_ROOT
    / "week-01-ml-foundations"
    / "outputs"
    / "customer-segmentation-anomaly-detection"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# STEP 2: GENERATE NORMAL CUSTOMER SEGMENTS
# ============================================================

# Each specification represents a simulated customer persona.
# These persona names are NOT supplied to the ML algorithms.

segment_specs = [
    {
        "name": "Budget Occasional",
        "age": (25, 6),
        "income": (30, 7),
        "spending": (20, 7),
        "transaction": (800, 180),
        "visits": (2, 0.8),
        "recency": (35, 8)
    },
    {
        "name": "Premium Loyal",
        "age": (42, 9),
        "income": (140, 18),
        "spending": (88, 6),
        "transaction": (6500, 900),
        "visits": (17, 2),
        "recency": (4, 1.5)
    },
    {
        "name": "High-Income Dormant",
        "age": (52, 9),
        "income": (155, 20),
        "spending": (15, 6),
        "transaction": (900, 200),
        "visits": (1.5, 0.6),
        "recency": (65, 9)
    },
    {
        "name": "Regular Active",
        "age": (32, 7),
        "income": (65, 10),
        "spending": (68, 7),
        "transaction": (2400, 300),
        "visits": (12, 2),
        "recency": (8, 2)
    }
]

normal_batches = []

for spec in segment_specs:

    age = rng.normal(
        spec["age"][0],
        spec["age"][1],
        NORMAL_CUSTOMERS_PER_SEGMENT
    )

    income = rng.normal(
        spec["income"][0],
        spec["income"][1],
        NORMAL_CUSTOMERS_PER_SEGMENT
    )

    spending = rng.normal(
        spec["spending"][0],
        spec["spending"][1],
        NORMAL_CUSTOMERS_PER_SEGMENT
    )

    transaction = rng.normal(
        spec["transaction"][0],
        spec["transaction"][1],
        NORMAL_CUSTOMERS_PER_SEGMENT
    )

    visits = rng.normal(
        spec["visits"][0],
        spec["visits"][1],
        NORMAL_CUSTOMERS_PER_SEGMENT
    )

    recency = rng.normal(
        spec["recency"][0],
        spec["recency"][1],
        NORMAL_CUSTOMERS_PER_SEGMENT
    )

    segment_data = np.column_stack([
        age,
        income,
        spending,
        transaction,
        visits,
        recency
    ])

    normal_batches.append(segment_data)


X_normal = np.vstack(normal_batches)


# Keep values within realistic simulation ranges.

feature_limits = [
    (18, 75),
    (15, 220),
    (1, 100),
    (100, 20000),
    (0, 30),
    (0, 120)
]

for column_index, (lower, upper) in enumerate(feature_limits):

    X_normal[:, column_index] = np.clip(
        X_normal[:, column_index],
        lower,
        upper
    )


# ============================================================
# STEP 3: GENERATE UNUSUAL CUSTOMER OBSERVATIONS
# ============================================================

# These observations simulate unusual combinations:
# very high income, spending and transaction value,
# but very few visits and long inactivity.

X_anomalies = np.column_stack([

    rng.uniform(18, 75, N_ANOMALIES),

    rng.uniform(180, 220, N_ANOMALIES),

    rng.uniform(95, 100, N_ANOMALIES),

    rng.uniform(12000, 20000, N_ANOMALIES),

    rng.uniform(0, 1, N_ANOMALIES),

    rng.uniform(90, 120, N_ANOMALIES)

])


# ============================================================
# STEP 4: COMBINE DATASET
# ============================================================

X_all = np.vstack([
    X_normal,
    X_anomalies
])

# Evaluation-only ground truth.
# 0 = Normal
# 1 = Artificially injected anomaly
#
# This column will NOT be used as an ML input feature.

y_true = np.concatenate([

    np.zeros(
        N_NORMAL_CUSTOMERS,
        dtype=int
    ),

    np.ones(
        N_ANOMALIES,
        dtype=int
    )

])


customer_ids = np.array([
    f"CUST_{i:04d}"
    for i in range(1, len(X_all) + 1)
])


# Shuffle observations.

shuffle_indices = rng.permutation(
    len(X_all)
)

X_all = X_all[shuffle_indices]
y_true = y_true[shuffle_indices]
customer_ids = customer_ids[shuffle_indices]


# Construct DataFrame.

customer_df = pd.DataFrame(
    X_all,
    columns=FEATURE_COLUMNS
)

customer_df.insert(
    0,
    "customer_id",
    customer_ids
)

customer_df["synthetic_anomaly_truth"] = y_true


# ============================================================
# STEP 5: DATASET INFORMATION
# ============================================================

print("\n========== CUSTOMER DATASET INFORMATION ==========")

print(f"Dataset Shape: {customer_df.shape}")

print(f"Total Customers: {len(customer_df)}")

print(
    f"Normal Customers: "
    f"{np.sum(y_true == 0)}"
)

print(
    f"Injected Anomalies: "
    f"{np.sum(y_true == 1)}"
)

print("\nDataset Preview:")

print(
    customer_df.head().to_string(
        index=False
    )
)


# ============================================================
# STEP 6: FEATURE SCALING
# ============================================================

# Ground-truth labels and Customer IDs are excluded.

X = customer_df[
    FEATURE_COLUMNS
].to_numpy()

scaler = RobustScaler()

X_scaled = scaler.fit_transform(X)

print("\n========== FEATURE SCALING ==========")

print(f"Scaled Dataset Shape: {X_scaled.shape}")

print(
    "Feature Medians:",
    np.median(X_scaled, axis=0)
)

print(
    "\nScaling Completed Successfully!"
)


# ============================================================
# STEP 7: ANOMALY DETECTION USING ISOLATION FOREST
# ============================================================

# The synthetic anomaly proportion is known in this
# controlled experiment. We use it as contamination.
#
# Real-world contamination is generally unknown and
# must not be assumed from ground-truth labels.

contamination_rate = (
    N_ANOMALIES / len(customer_df)
)

isolation_forest = IsolationForest(

    n_estimators=250,

    contamination=contamination_rate,

    random_state=RANDOM_STATE,

    n_jobs=-1

)

isolation_forest.fit(X_scaled)

anomaly_predictions = isolation_forest.predict(
    X_scaled
)

# 1 = Normal
# -1 = Anomaly

predicted_anomaly = (
    anomaly_predictions == -1
).astype(int)

anomaly_scores = -isolation_forest.score_samples(
    X_scaled
)

inlier_mask = anomaly_predictions == 1

print("\n========== ISOLATION FOREST RESULTS ==========")

print(
    f"Detected Normal Customers: "
    f"{np.sum(inlier_mask)}"
)

print(
    f"Detected Anomalies: "
    f"{np.sum(predicted_anomaly)}"
)

print(
    f"Actual Injected Anomalies: "
    f"{np.sum(y_true)}"
)


# ============================================================
# STEP 8: EVALUATE ANOMALY DETECTION
# ============================================================

cm = confusion_matrix(
    y_true,
    predicted_anomaly,
    labels=[0, 1]
)

anomaly_precision = precision_score(
    y_true,
    predicted_anomaly,
    zero_division=0
)

anomaly_recall = recall_score(
    y_true,
    predicted_anomaly,
    zero_division=0
)

anomaly_f1 = f1_score(
    y_true,
    predicted_anomaly,
    zero_division=0
)

print("\n========== ANOMALY EVALUATION ==========")

print(f"Precision: {anomaly_precision:.4f}")

print(f"Recall: {anomaly_recall:.4f}")

print(f"F1 Score: {anomaly_f1:.4f}")

print("\nConfusion Matrix:")

print(cm)


# ============================================================
# STEP 9: K-MEANS CLUSTER COUNT SELECTION
# ============================================================

# Only customers flagged as normal are used
# for customer segmentation.

X_inliers = X_scaled[inlier_mask]

k_values = range(2, 9)

inertia_values = []
silhouette_values = []

print("\n========== K-MEANS MODEL SELECTION ==========")

for k in k_values:

    model = KMeans(

        n_clusters=k,

        init="k-means++",

        n_init=20,

        random_state=RANDOM_STATE

    )

    labels = model.fit_predict(
        X_inliers
    )

    inertia_values.append(
        model.inertia_
    )

    score = silhouette_score(
        X_inliers,
        labels
    )

    silhouette_values.append(
        score
    )

    print(
        f"K = {k} | "
        f"Inertia = {model.inertia_:.4f} | "
        f"Silhouette = {score:.4f}"
    )


# Select K with the maximum silhouette score.

optimal_k_index = np.argmax(
    silhouette_values
)

optimal_k = list(k_values)[
    optimal_k_index
]

print("\n========== SELECTED CLUSTERS ==========")

print(f"Selected K: {optimal_k}")

print(
    "Best Silhouette Score: "
    f"{silhouette_values[optimal_k_index]:.4f}"
)


# ============================================================
# STEP 10: FINAL K-MEANS CLUSTERING
# ============================================================

final_kmeans = KMeans(

    n_clusters=optimal_k,

    init="k-means++",

    n_init=20,

    random_state=RANDOM_STATE

)

cluster_labels = final_kmeans.fit_predict(
    X_inliers
)

# Anomalies are assigned cluster -1.
# Actual K-Means clusters start from 0.

all_cluster_labels = np.full(
    len(customer_df),
    -1,
    dtype=int
)

all_cluster_labels[inlier_mask] = cluster_labels

customer_df["is_anomaly_predicted"] = (
    predicted_anomaly == 1
)

customer_df["anomaly_score"] = anomaly_scores

customer_df["cluster"] = all_cluster_labels


print("\n========== CUSTOMER CLUSTER DISTRIBUTION ==========")

unique_clusters, cluster_counts = np.unique(
    cluster_labels,
    return_counts=True
)

for cluster, count in zip(
    unique_clusters,
    cluster_counts
):

    print(
        f"Cluster {cluster}: {count} customers"
    )


# ============================================================
# STEP 11: CUSTOMER SEGMENT PROFILES
# ============================================================

normal_customers = customer_df.loc[
    inlier_mask
].copy()

cluster_profile = normal_customers.groupby(
    "cluster"
)[FEATURE_COLUMNS].mean()

cluster_sizes = normal_customers.groupby(
    "cluster"
).size().rename("customer_count")

cluster_profile = cluster_profile.join(
    cluster_sizes
)

cluster_profile = cluster_profile[
    ["customer_count"] + FEATURE_COLUMNS
]

print("\n========== CUSTOMER SEGMENT PROFILES ==========")

print(
    cluster_profile.round(2).to_string()
)


# ============================================================
# STEP 12: PCA DIMENSIONALITY REDUCTION
# ============================================================

# PCA is fitted on normal customers only.

pca = PCA(
    n_components=2
)

X_pca = pca.fit_transform(
    X_inliers
)

print("\n========== PCA INFORMATION ==========")

print(f"Input Features: {X_inliers.shape[1]}")

print(f"Reduced Features: {X_pca.shape[1]}")

print(
    f"PC1 Variance: "
    f"{pca.explained_variance_ratio_[0] * 100:.2f}%"
)

print(
    f"PC2 Variance: "
    f"{pca.explained_variance_ratio_[1] * 100:.2f}%"
)

print(
    "Total 2D Variance Explained: "
    f"{pca.explained_variance_ratio_.sum() * 100:.2f}%"
)


# Transform anomalies for plotting.

if np.any(~inlier_mask):

    X_anomaly_pca = pca.transform(
        X_scaled[~inlier_mask]
    )

else:

    X_anomaly_pca = np.empty((0, 2))


# ============================================================
# STEP 13: SAVE MODEL OUTPUTS
# ============================================================

customer_output_path = (
    OUTPUT_DIR / "customer_segments.csv"
)

profile_output_path = (
    OUTPUT_DIR / "cluster_profiles.csv"
)

metrics_output_path = (
    OUTPUT_DIR / "k_selection_metrics.csv"
)

anomaly_output_path = (
    OUTPUT_DIR / "anomaly_detection_metrics.csv"
)


# Save customers with assigned cluster and anomaly status.

customer_df.to_csv(
    customer_output_path,
    index=False
)


# Save segment averages.

cluster_profile.round(4).to_csv(
    profile_output_path
)


# Save K selection results.

k_metrics_df = pd.DataFrame({

    "K": list(k_values),

    "Inertia": inertia_values,

    "Silhouette": silhouette_values

})

k_metrics_df.to_csv(
    metrics_output_path,
    index=False
)


# Save anomaly evaluation.

anomaly_metrics_df = pd.DataFrame([{

    "Precision": anomaly_precision,

    "Recall": anomaly_recall,

    "F1 Score": anomaly_f1,

    "True Negatives": cm[0, 0],

    "False Positives": cm[0, 1],

    "False Negatives": cm[1, 0],

    "True Positives": cm[1, 1]

}])

anomaly_metrics_df.to_csv(
    anomaly_output_path,
    index=False
)


# ============================================================
# STEP 14: VISUALIZE K-MEANS MODEL SELECTION
# ============================================================

fig, axes = plt.subplots(
    1,
    2,
    figsize=(13, 5)
)

axes[0].plot(
    list(k_values),
    inertia_values,
    marker="o"
)

axes[0].set_title("Elbow Method")

axes[0].set_xlabel("Number of Clusters (K)")

axes[0].set_ylabel("Inertia")

axes[0].grid(True)


axes[1].plot(
    list(k_values),
    silhouette_values,
    marker="o"
)

axes[1].axvline(
    optimal_k,
    linestyle="--",
    label=f"Selected K = {optimal_k}"
)

axes[1].set_title("Silhouette Analysis")

axes[1].set_xlabel("Number of Clusters (K)")

axes[1].set_ylabel("Silhouette Score")

axes[1].legend()

axes[1].grid(True)

fig.suptitle(
    "Customer Segmentation: K Selection Analysis"
)

plt.tight_layout()

selection_plot_path = (
    OUTPUT_DIR / "k_selection_analysis.png"
)

plt.savefig(
    selection_plot_path,
    dpi=150,
    bbox_inches="tight"
)

plt.show()

plt.close()


# ============================================================
# STEP 15: PCA CUSTOMER SEGMENT VISUALIZATION
# ============================================================

plt.figure(figsize=(10, 7))

scatter = plt.scatter(

    X_pca[:, 0],

    X_pca[:, 1],

    c=cluster_labels,

    cmap="viridis",

    s=35,

    alpha=0.75

)

plt.colorbar(
    scatter,
    label="Customer Cluster"
)


# Plot anomalies separately.

if len(X_anomaly_pca) > 0:

    plt.scatter(

        X_anomaly_pca[:, 0],

        X_anomaly_pca[:, 1],

        marker="X",

        c="red",

        s=110,

        edgecolors="black",

        label="Detected Anomalies"

    )

plt.title(
    "Customer Segmentation using K-Means and PCA"
)

plt.xlabel(
    f"PC1 ({pca.explained_variance_ratio_[0] * 100:.2f}% variance)"
)

plt.ylabel(
    f"PC2 ({pca.explained_variance_ratio_[1] * 100:.2f}% variance)"
)

plt.legend()

plt.grid(True)

plt.tight_layout()

pca_plot_path = (
    OUTPUT_DIR / "customer_segments_pca.png"
)

plt.savefig(
    pca_plot_path,
    dpi=150,
    bbox_inches="tight"
)

plt.show()

plt.close()


# ============================================================
# STEP 16: FINAL PROJECT SUMMARY
# ============================================================

print("\n========== FINAL PROJECT SUMMARY ==========")

print(f"Total Customers: {len(customer_df)}")

print(f"Detected Anomalies: {np.sum(predicted_anomaly)}")

print(f"Normal Customers: {np.sum(inlier_mask)}")

print(f"Optimal K: {optimal_k}")

print(f"Total Customer Segments: {len(unique_clusters)}")

print(
    "PCA Explained Variance: "
    f"{pca.explained_variance_ratio_.sum() * 100:.2f}%"
)

print("\n========== GENERATED FILES ==========")

for path in [
    customer_output_path,
    profile_output_path,
    metrics_output_path,
    anomaly_output_path,
    selection_plot_path,
    pca_plot_path
]:

    print(path)

print("\nCUSTOMER INTELLIGENCE ENGINE COMPLETED SUCCESSFULLY!")
