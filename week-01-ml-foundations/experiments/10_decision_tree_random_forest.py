
# ============================================================
# APPLIED ML - 90 DAYS
# LESSON 13: DECISION TREE AND RANDOM FOREST
# ============================================================

import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree

# ============================================================
# STEP 01: LOAD DATASET
# ============================================================

dataset = load_breast_cancer()

X = dataset.data

# 0 = Benign
# 1 = Malignant

y = (dataset.target == 0).astype(int)

feature_names = dataset.feature_names

print("\n========== DATASET INFORMATION ==========")

print("Dataset Shape:", X.shape)
print("Target Shape:", y.shape)

print("Total Samples:", len(X))
print("Total Features:", X.shape[1])


# ============================================================
# STEP 02: TRAIN-TEST SPLIT
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\n========== DATA SPLITTING ==========")

print("Training Samples:", len(X_train))
print("Testing Samples:", len(X_test))


# ============================================================
# STEP 03: CREATE MODELS
# ============================================================

decision_tree = DecisionTreeClassifier(
    criterion="gini",
    max_depth=5,
    min_samples_split=10,
    min_samples_leaf=5,
    random_state=42
)


random_forest = RandomForestClassifier(
    n_estimators=200,
    max_depth=5,
    min_samples_split=5,
    min_samples_leaf=2,
    max_features="sqrt",
    random_state=42,
    n_jobs=1
)


models = {
    "Decision Tree": decision_tree,
    "Random Forest": random_forest
}


# ============================================================
# STEP 04: TRAIN AND EVALUATE MODELS
# ============================================================

model_results = {}

for name, model in models.items():

    print(f"\n========== {name.upper()} ==========")

    # Train model

    model.fit(X_train, y_train)

    # Generate predictions

    y_pred = model.predict(X_test)

    y_prob = model.predict_proba(X_test)[:, 1]

    # Metrics

    accuracy = accuracy_score(y_test, y_pred)

    precision = precision_score(
        y_test,
        y_pred,
        zero_division=0
    )

    recall = recall_score(
        y_test,
        y_pred,
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        y_pred,
        zero_division=0
    )

    roc_auc = roc_auc_score(y_test, y_prob)

    # Store results

    model_results[name] = {
        "model": model,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "roc_auc": roc_auc
    }

    # Display results

    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1 Score:  {f1:.4f}")
    print(f"ROC-AUC:   {roc_auc:.4f}")

    # Confusion Matrix

    cm = confusion_matrix(
        y_test,
        y_pred,
        labels=[0, 1]
    )

    print("\nConfusion Matrix:")
    print(cm)

    print("\nClassification Report:")

    print(
        classification_report(
            y_test,
            y_pred,
            labels=[0, 1],
            target_names=["Benign", "Malignant"],
            zero_division=0
        )
    )


# ============================================================
# STEP 05: TRAIN VS TEST ACCURACY
# ============================================================

print("\n========== OVERFITTING CHECK ==========")

for name, model in models.items():

    train_accuracy = model.score(
        X_train,
        y_train
    )

    test_accuracy = model.score(
        X_test,
        y_test
    )

    print(f"\n{name}")

    print(f"Training Accuracy: {train_accuracy:.4f}")

    print(f"Testing Accuracy: {test_accuracy:.4f}")


# ============================================================
# STEP 06: STRATIFIED K-FOLD CROSS-VALIDATION
# ============================================================

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

scoring = {
    "accuracy": "accuracy",
    "precision": "precision",
    "recall": "recall",
    "f1": "f1",
    "roc_auc": "roc_auc"
}

print("\n========== CROSS-VALIDATION ==========")

for name, model in models.items():

    results = cross_validate(
        estimator=model,
        X=X_train,
        y=y_train,
        cv=cv,
        scoring=scoring,
        n_jobs=1
    )

    print(f"\n{name}")

    for metric in scoring:

        scores = results[f"test_{metric}"]

        print(
            f"Mean {metric.upper()}: "
            f"{scores.mean():.4f}"
        )


# ============================================================
# STEP 07: DECISION TREE VISUALIZATION
# ============================================================

plt.figure(figsize=(22, 12))

plot_tree(
    decision_tree,
    feature_names=feature_names,
    class_names=["Benign", "Malignant"],
    filled=True,
    rounded=True,
    max_depth=3,
    fontsize=8
)

plt.title("Decision Tree Visualization - Top Levels")

plt.tight_layout()

plt.show()


# ============================================================
# STEP 08: RANDOM FOREST FEATURE IMPORTANCE
# ============================================================

importances = random_forest.feature_importances_

sorted_indices = np.argsort(importances)[-10:]

plt.figure(figsize=(10, 6))

plt.barh(
    feature_names[sorted_indices],
    importances[sorted_indices]
)

plt.xlabel("Feature Importance")

plt.ylabel("Features")

plt.title("Top 10 Random Forest Feature Importances")

plt.tight_layout()

plt.show()


print("\n========== CLASSIFICATION EXPERIMENT COMPLETED ==========")
