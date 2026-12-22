import os
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

# =====================================================
# PATHS
# =====================================================
PROJECT_DIR = Path(__file__).resolve().parent
base_path = PROJECT_DIR / "Dataset" / "Final dataset"
save_base = PROJECT_DIR / "CV_FOLDS"

os.makedirs(save_base, exist_ok=True)

# =====================================================
# FOLDERS
# =====================================================
healthy_folder = "1-Healthy"

disease_folders = [
    "2-Mild",
    "3-Moderate",
    "4-Severe"
]

# =====================================================
# COLLECT SUBJECTS
# =====================================================
all_subjects = []

# ---------------- HEALTHY ----------------
healthy_path = os.path.join(base_path, healthy_folder)

for file in os.listdir(healthy_path):

    if file.endswith(".csv"):

        full_path = os.path.join(healthy_path, file)

        # label = 0
        all_subjects.append((full_path, 0))

# ---------------- DISEASE ----------------
for folder in disease_folders:

    folder_path = os.path.join(base_path, folder)

    for file in os.listdir(folder_path):

        if file.endswith(".csv"):

            full_path = os.path.join(folder_path, file)

            # label = 1
            all_subjects.append((full_path, 1))

# =====================================================
# SUBJECT ARRAY
# =====================================================
all_subjects = np.array(all_subjects, dtype=object)

print("\n📊 TOTAL SUBJECTS:", len(all_subjects))

# =====================================================
# K-FOLD
# =====================================================
kf = KFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# =====================================================
# LOAD DATA FUNCTION
# =====================================================
def load_data(subject_list):

    X = []
    y = []
    subject_ids = []

    for file_path, label in subject_list:

        df = pd.read_csv(file_path)

        # FIRST 18 FEATURES
        features = df.iloc[:, :18].values

        labels = np.full(len(features), label)

        # SUBJECT NAME
        subject_name = os.path.basename(file_path)

        subjects = [subject_name] * len(features)

        X.append(features)
        y.append(labels)

        subject_ids.extend(subjects)

    return (
        np.vstack(X),
        np.concatenate(y),
        np.array(subject_ids)
    )

# =====================================================
# CREATE 5 FOLDS
# =====================================================
fold_no = 1

for train_idx, test_idx in kf.split(all_subjects):

    print(f"\n==============================")
    print(f"🔥 FOLD {fold_no}")
    print(f"==============================")

    # -----------------------------------------
    # SPLIT SUBJECTS
    # -----------------------------------------
    train_subjects = all_subjects[train_idx]
    test_subjects = all_subjects[test_idx]

    print("\nTrain Subjects:", len(train_subjects))
    print("Test Subjects :", len(test_subjects))

    # -----------------------------------------
    # LEAKAGE CHECK
    # -----------------------------------------
    train_files = set([f[0] for f in train_subjects])
    test_files = set([f[0] for f in test_subjects])

    print("\n🔥 LEAKAGE CHECK")
    print("Train ∩ Test =", train_files.intersection(test_files))

    # -----------------------------------------
    # LOAD DATA
    # -----------------------------------------
    print("\n⏳ Loading data...")

    X_train, y_train, train_subject_ids = load_data(
        train_subjects
    )

    X_test, y_test, test_subject_ids = load_data(
        test_subjects
    )

    print("✅ Data Loaded")

    # -----------------------------------------
    # SHAPES
    # -----------------------------------------
    print("\n📐 Shapes")

    print("X_train:", X_train.shape)
    print("y_train:", y_train.shape)

    print("X_test:", X_test.shape)
    print("y_test:", y_test.shape)

    # -----------------------------------------
    # CLASS DISTRIBUTION
    # -----------------------------------------
    print("\n📊 TRAIN CLASS DISTRIBUTION")

    unique, counts = np.unique(y_train, return_counts=True)
    print(dict(zip(unique, counts)))

    print("\n📊 TEST CLASS DISTRIBUTION")

    unique, counts = np.unique(y_test, return_counts=True)
    print(dict(zip(unique, counts)))

    # -----------------------------------------
    # CREATE FOLD DIRECTORY
    # -----------------------------------------
    fold_path = os.path.join(
        save_base,
        f"fold_{fold_no}"
    )

    os.makedirs(fold_path, exist_ok=True)

    # -----------------------------------------
    # SAVE DATA
    # -----------------------------------------
    print("\n💾 Saving fold files...")

    np.save(
        os.path.join(fold_path, "X_train.npy"),
        X_train
    )

    np.save(
        os.path.join(fold_path, "y_train.npy"),
        y_train
    )

    np.save(
        os.path.join(fold_path, "X_test.npy"),
        X_test
    )

    np.save(
        os.path.join(fold_path, "y_test.npy"),
        y_test
    )

    # SUBJECT IDS
    np.save(
        os.path.join(fold_path, "train_subject_ids.npy"),
        train_subject_ids
    )

    np.save(
        os.path.join(fold_path, "test_subject_ids.npy"),
        test_subject_ids
    )

    print("✅ Fold Saved!")

    fold_no += 1

print("\n🏆 ALL 5 FOLDS CREATED SUCCESSFULLY!")
