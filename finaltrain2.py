import os
from pathlib import Path
import numpy as np
import pandas as pd
import joblib

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

from xgboost import XGBClassifier

# =====================================================
# DATASET PATH
# =====================================================
PROJECT_DIR = Path(__file__).resolve().parent
base_path = PROJECT_DIR / "Dataset" / "Final dataset"

folders = {
    "2-Mild": 0,
    "3-Moderate": 1,
    "4-Severe": 2
}

# =====================================================
# LOAD COMPLETE DATA
# =====================================================
X = []
y = []

for folder_name, label in folders.items():

    folder_path = os.path.join(
        base_path,
        folder_name
    )

    for file in os.listdir(folder_path):

        if file.endswith(".csv"):

            file_path = os.path.join(
                folder_path,
                file
            )

            df = pd.read_csv(file_path)

            features = df.iloc[:, :18].values

            labels = np.full(
                len(features),
                label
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
# CLASS DISTRIBUTION
# =====================================================
print("\n📊 CLASS DISTRIBUTION")

unique, counts = np.unique(
    y,
    return_counts=True
)

print(dict(zip(unique, counts)))

# =====================================================
# NORMALIZATION
# =====================================================
scaler = StandardScaler()

X_scaled = scaler.fit_transform(
    X
)

# =====================================================
# MODEL
# =====================================================
model = XGBClassifier(
    objective='multi:softmax',
    num_class=3,

    n_estimators=500,
    learning_rate=0.05,

    max_depth=8,

    subsample=0.8,
    colsample_bytree=0.8,

    eval_metric='mlogloss',

    tree_method='hist',

    random_state=42,
    n_jobs=-1
)

# =====================================================
# TRAIN MODEL
# =====================================================
print("\n🔥 TRAINING FINAL STAGE-2 MODEL...\n")

model.fit(
    X_scaled,
    y
)

# =====================================================
# TRAIN PREDICTIONS
# =====================================================
train_preds = model.predict(
    X_scaled
)

# =====================================================
# TRAIN ACCURACY
# =====================================================
train_acc = accuracy_score(
    y,
    train_preds
)

print(
    f"\n🏆 FINAL TRAIN ACCURACY: "
    f"{train_acc * 100:.2f}%"
)

# =====================================================
# CLASSIFICATION REPORT
# =====================================================
print("\n📊 CLASSIFICATION REPORT\n")

print(
    classification_report(
        y,
        train_preds,
        target_names=[
            "Mild",
            "Moderate",
            "Severe"
        ],
        zero_division=0
    )
)

# =====================================================
# CONFUSION MATRIX
# =====================================================
print("\n🧠 CONFUSION MATRIX\n")

print(
    confusion_matrix(
        y,
        train_preds
    )
)

# =====================================================
# SAVE MODEL
# =====================================================
joblib.dump(
    model,
    PROJECT_DIR / "stage2_xgboost_model.pkl"
)

joblib.dump(
    scaler,
    PROJECT_DIR / "stage2_scaler.pkl"
)

print("\n💾 MODEL SAVED")

print(
    "stage2_xgboost_model.pkl"
)

print(
    "stage2_scaler.pkl"
)

print(
    "\n🏆 FINAL STAGE-2 DEPLOYMENT MODEL READY!"
)
