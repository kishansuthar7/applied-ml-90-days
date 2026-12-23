
"""
Lesson 20: Feature Selection vs Feature Extraction

Dataset: Breast Cancer Wisconsin

Experiments:
1. Logistic Regression with all features
2. SelectKBest (Filter method)
3. RFE (Wrapper method)
4. L1 SelectFromModel (Embedded method)
5. PCA (Feature Extraction)

Evaluation:
- Stratified 5-fold Cross Validation
- Accuracy
- F1 Score
- ROC-AUC

Important:
All preprocessing and feature selection happen
inside Pipeline to prevent data leakage.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.decomposition import PCA
from sklearn.feature_selection import RFE, SelectFromModel, SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# ============================================================
# STEP 1: LOAD DATASET
# ============================================================

dataset = load_breast_cancer()

X = dataset.data
y = dataset.target

feature_names = dataset.feature_names

print("\n========== DATASET INFORMATION ==========")

print(f"Dataset Shape: {X.shape}")
print(f"Total Samples: {X.shape[0]}")
print(f"Original Features: {X.shape[1]}")

print("\nClass Distribution:")

labels, counts = np.unique(y, return_counts=True)

for label, count in zip(labels, counts):

    print(
        f"{dataset.target_names[label]}: {count}"
    )


# ============================================================
# STEP 2: TRAIN-TEST SPLIT
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    stratify=y,
    random_state=42
)

print("\n========== TRAIN-TEST SPLIT ==========")

print(f"Training Samples: {X_train.shape[0]}")
print(f"Testing Samples: {X_test.shape[0]}")


# ============================================================
# STEP 3: DEFINE CLASSIFIERS
# ============================================================

def create_classifier():

    return LogisticRegression(
        max_iter=5000,
        random_state=42
    )


# ============================================================
# STEP 4: DEFINE EXPERIMENT PIPELINES
# ============================================================

models = {

    # Baseline: All original features
    "All Features": Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", create_classifier())
    ]),

    # Filter Method
    "SelectKBest": Pipeline([
        ("scaler", StandardScaler()),

        ("selector", SelectKBest(
            score_func=f_classif,
            k=10
        )),

        ("classifier", create_classifier())
    ]),

    # Wrapper Method
    "RFE": Pipeline([
        ("scaler", StandardScaler()),

        ("selector", RFE(
            estimator=LogisticRegression(
                max_iter=5000,
                random_state=42
            ),
            n_features_to_select=10,
            step=1
        )),

        ("classifier", create_classifier())
    ]),

    # Embedded Method: L1 Regularization
    "L1 Selection": Pipeline([
        ("scaler", StandardScaler()),

        ("selector", SelectFromModel(
            estimator=LogisticRegression(
                penalty="l1",
                solver="liblinear",
                C=0.1,
                max_iter=5000,
                random_state=42
            ),
            threshold=1e-5
        )),

        ("classifier", create_classifier())
    ]),

    # Feature Extraction: PCA
    "PCA 95%": Pipeline([
        ("scaler", StandardScaler()),

        ("pca", PCA(
            n_components=0.95
        )),

        ("classifier", create_classifier())
    ])
}


# ============================================================
# STEP 5: CROSS-VALIDATION
# ============================================================

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

cv_results = {}

print("\n========== CROSS-VALIDATION RESULTS ==========")

for model_name, model in models.items():

    scores = cross_val_score(
        model,
        X_train,
        y_train,
        cv=cv,
        scoring="roc_auc",
        n_jobs=1
    )

    cv_results[model_name] = scores

    print(f"\nModel: {model_name}")

    print(f"Fold Scores: {np.round(scores, 4)}")

    print(f"Mean ROC-AUC: {scores.mean():.4f}")

    print(f"Standard Deviation: {scores.std():.4f}")


# ============================================================
# STEP 6: FINAL MODEL TRAINING AND TEST EVALUATION
# ============================================================

results = []

fitted_models = {}

print("\n========== FINAL TEST RESULTS ==========")

for model_name, model in models.items():

    model.fit(
        X_train,
        y_train
    )

    fitted_models[model_name] = model

    predictions = model.predict(X_test)

    probabilities = model.predict_proba(X_test)[:, 1]

    accuracy = accuracy_score(
        y_test,
        predictions
    )

    f1 = f1_score(
        y_test,
        predictions
    )

    roc_auc = roc_auc_score(
        y_test,
        probabilities
    )

    cv_mean = cv_results[model_name].mean()

    # Determine number of features/components used
    if model_name == "All Features":

        selected_count = X.shape[1]

    elif model_name == "PCA 95%":

        selected_count = model.named_steps[
            "pca"
        ].n_components_

    else:

        selected_count = np.sum(
            model.named_steps[
                "selector"
            ].get_support()
        )

    results.append({

        "Model": model_name,

        "Features Used": selected_count,

        "CV ROC-AUC": cv_mean,

        "Test Accuracy": accuracy,

        "Test F1": f1,

        "Test ROC-AUC": roc_auc

    })

    print(f"\nModel: {model_name}")

    print(f"Features Used: {selected_count}")

    print(f"CV ROC-AUC: {cv_mean:.4f}")

    print(f"Test Accuracy: {accuracy:.4f}")

    print(f"Test F1: {f1:.4f}")

    print(f"Test ROC-AUC: {roc_auc:.4f}")


# ============================================================
# STEP 7: BUILD COMPARISON TABLE
# ============================================================

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="CV ROC-AUC",
    ascending=False
)

print("\n========== MODEL COMPARISON TABLE ==========")

print(
    results_df.to_string(
        index=False,
        float_format=lambda value: f"{value:.4f}"
    )
)


# ============================================================
# STEP 8: DISPLAY SELECTED FEATURES
# ============================================================

print("\n========== SELECTED ORIGINAL FEATURES ==========")

for model_name in [
    "SelectKBest",
    "RFE",
    "L1 Selection"
]:

    selector = fitted_models[
        model_name
    ].named_steps["selector"]

    selected_features = feature_names[
        selector.get_support()
    ]

    print(f"\n{model_name}:")

    for feature in selected_features:

        print(f"- {feature}")


# ============================================================
# STEP 9: PCA COMPONENT INFORMATION
# ============================================================

pca_model = fitted_models["PCA 95%"]

pca = pca_model.named_steps["pca"]

print("\n========== PCA INFORMATION ==========")

print(f"Original Features: {X.shape[1]}")

print(f"Principal Components: {pca.n_components_}")

print(
    "Retained Variance: "
    f"{pca.explained_variance_ratio_.sum() * 100:.2f}%"
)


# ============================================================
# STEP 10: VISUALIZE MODEL PERFORMANCE
# ============================================================

plt.figure(figsize=(11, 6))

plt.bar(
    results_df["Model"],
    results_df["Test ROC-AUC"]
)

plt.title("Feature Selection vs Feature Extraction")

plt.xlabel("Experiment")

plt.ylabel("Test ROC-AUC")

plt.ylim(0, 1.05)

plt.xticks(rotation=20)

plt.grid(axis="y")

plt.tight_layout()

plt.show()


# ============================================================
# STEP 11: VISUALIZE NUMBER OF FEATURES
# ============================================================

plt.figure(figsize=(10, 5))

plt.bar(
    results_df["Model"],
    results_df["Features Used"]
)

plt.title("Number of Features Used by Each Method")

plt.xlabel("Experiment")

plt.ylabel("Number of Features / Components")

plt.xticks(rotation=20)

plt.grid(axis="y")

plt.tight_layout()

plt.show()


# ============================================================
# STEP 12: FINAL SUMMARY
# ============================================================

best_model = results_df.iloc[0]

print("\n========== FINAL SUMMARY ==========")

print(f"Best CV Model: {best_model['Model']}")

print(f"CV ROC-AUC: {best_model['CV ROC-AUC']:.4f}")

print(f"Test ROC-AUC: {best_model['Test ROC-AUC']:.4f}")

print(
    "\nFeature Selection vs Feature Extraction "
    "Experiment Completed Successfully!"
)
