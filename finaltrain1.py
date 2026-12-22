import os
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt

from sklearn.utils import resample
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    ConfusionMatrixDisplay
)

from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier

# =====================================================
# DATASET PATH
# =====================================================
PROJECT_DIR = Path(__file__).resolve().parent
base_path = PROJECT_DIR / "Dataset" / "Final dataset"

healthy_folder = "1-Healthy"

disease_folders = [
    "2-Mild",
    "3-Moderate",
    "4-Severe"
]

# =====================================================
# LOAD COMPLETE DATA
# =====================================================
X = []
y = []

# ---------------- HEALTHY ----------------
healthy_path = os.path.join(
    base_path,
    healthy_folder
)

for file in os.listdir(healthy_path):

    if file.endswith(".csv"):

        file_path = os.path.join(
            healthy_path,
            file
        )

        df = pd.read_csv(file_path)

        features = df.iloc[:, :18].values

        labels = np.zeros(
            len(features)
        )

        X.append(features)
        y.append(labels)

# ---------------- DISEASE ----------------
for folder in disease_folders:

    folder_path = os.path.join(
        base_path,
        folder
    )

    for file in os.listdir(folder_path):

        if file.endswith(".csv"):

            file_path = os.path.join(
                folder_path,
                file
            )

            df = pd.read_csv(file_path)

            features = df.iloc[:, :18].values

            labels = np.ones(
                len(features)
            )

            X.append(features)
            y.append(labels)

# =====================================================
# CONCATENATE
# =====================================================
X = np.vstack(X)
y = np.concatenate(y)

print("\n✅ COMPLETE DATA LOADED")

print("X Shape:", X.shape)
print("y Shape:", y.shape)

# =====================================================
# SEPARATE CLASSES
# =====================================================
X_healthy = X[y == 0]
y_healthy = y[y == 0]

X_disease = X[y == 1]
y_disease = y[y == 1]

print("\nHealthy Samples :", len(X_healthy))
print("Disease Samples :", len(X_disease))

# =====================================================
# UNDERSAMPLING
# =====================================================
TARGET = 200000

X_disease_down, y_disease_down = resample(
    X_disease,
    y_disease,
    replace=False,
    n_samples=TARGET,
    random_state=42
)

# =====================================================
# TEMP DATA
# =====================================================
X_temp = np.vstack([
    X_healthy,
    X_disease_down
])

y_temp = np.concatenate([
    y_healthy,
    y_disease_down
])

print("\nBefore SMOTE:")

unique, counts = np.unique(
    y_temp,
    return_counts=True
)

print(dict(zip(unique, counts)))

# =====================================================
# SMOTE
# =====================================================
smote = SMOTE(
    sampling_strategy={
        0: TARGET,
        1: TARGET
    },
    random_state=42,
    k_neighbors=5
)

X_balanced, y_balanced = smote.fit_resample(
    X_temp,
    y_temp
)

print("\nAfter SMOTE:")

unique, counts = np.unique(
    y_balanced,
    return_counts=True
)

print(dict(zip(unique, counts)))

# =====================================================
# NORMALIZATION
# =====================================================
scaler = StandardScaler()

X_balanced = scaler.fit_transform(
    X_balanced
)

# =====================================================
# FINAL MODEL
# =====================================================
model = XGBClassifier(
    n_estimators=700,
    learning_rate=0.03,
    max_depth=10,
    min_child_weight=3,
    subsample=0.8,
    colsample_bytree=0.8,
    gamma=0.1,
    reg_alpha=0.5,
    reg_lambda=1.0,
    objective='binary:logistic',
    eval_metric='logloss',
    tree_method='hist',
    random_state=42,
    n_jobs=-1
)

# =====================================================
# TRAIN FINAL MODEL
# =====================================================
print("\n🔥 TRAINING FINAL DEPLOYMENT MODEL...\n")

model.fit(
    X_balanced,
    y_balanced
)

# =====================================================
# TRAIN PREDICTIONS
# =====================================================
train_preds = model.predict(
    X_balanced
)

# =====================================================
# TRAIN ACCURACY
# =====================================================
train_acc = accuracy_score(
    y_balanced,
    train_preds
)

print(
    f"\n🔥 FINAL TRAIN ACCURACY: "
    f"{train_acc * 100:.2f}%"
)

# =====================================================
# CONFUSION MATRIX
# =====================================================
cm = confusion_matrix(
    y_balanced,
    train_preds
)

print("\n🧠 CONFUSION MATRIX:\n")
print(cm)

# =====================================================
# PLOT CONFUSION MATRIX
# =====================================================
disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=[
        "Healthy",
        "Diseased"
    ]
)

disp.plot(cmap="Blues")

plt.title(
    "Final Deployment Model Confusion Matrix"
)

plt.show()
# =====================================================
# FEATURE IMPORTANCE GRAPH
# =====================================================
importance = model.feature_importances_

plt.figure(figsize=(10, 6))

plt.bar(
    range(1, 19),
    importance
)

plt.xlabel("Feature Number")
plt.ylabel("Importance Score")

plt.title(
    "Feature Importance"
)

plt.xticks(
    range(1, 19)
)

plt.show()

# =====================================================
# SAVE MODEL
# =====================================================
joblib.dump(
    model,
    PROJECT_DIR / "final_xgboost_model.pkl"
)

joblib.dump(
    scaler,
    PROJECT_DIR / "final_scaler.pkl"
)

print("\n🏆 FINAL DEPLOYMENT MODEL SAVED!")

print("\n📁 Saved Files:")

print("final_xgboost_model.pkl")
print("final_scaler.pkl")
