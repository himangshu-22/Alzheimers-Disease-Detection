import os
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

# =====================================================
# PATHS
# =====================================================
PROJECT_DIR = Path(__file__).resolve().parent
base_path = PROJECT_DIR / "Dataset" / "Final dataset"
save_base = PROJECT_DIR / "CV_FOLDS_M2"

os.makedirs(save_base, exist_ok=True)

# =====================================================
# STAGE-2 CLASSES
# =====================================================
folders = {
    "2-Mild": 0,
    "3-Moderate": 1,
    "4-Severe": 2
}

# =====================================================
# COLLECT SUBJECTS
# =====================================================
all_subjects = []
all_labels = []

for folder_name, label in folders.items():

    folder_path = os.path.join(
        base_path,
        folder_name
    )

    for file in os.listdir(folder_path):

        if file.endswith(".csv"):

            full_path = os.path.join(
                folder_path,
                file
            )

            all_subjects.append(
                (full_path, label)
            )

            all_labels.append(label)

all_subjects = np.array(
    all_subjects,
    dtype=object
)

all_labels = np.array(
    all_labels
)

print(
    "\n📊 TOTAL SUBJECTS:",
    len(all_subjects)
)

# =====================================================
# STRATIFIED K-FOLD
# =====================================================
skf = StratifiedKFold(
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

        features = df.iloc[:, :18].values

        labels = np.full(
            len(features),
            label
        )

        subject_name = os.path.basename(
            file_path
        )

        subjects = [
            subject_name
        ] * len(features)

        X.append(features)
        y.append(labels)

        subject_ids.extend(subjects)

    return (
        np.vstack(X),
        np.concatenate(y),
        np.array(subject_ids)
    )

# =====================================================
# CREATE FOLDS
# =====================================================
fold_no = 1

for train_idx, test_idx in skf.split(
    all_subjects,
    all_labels
):

    train_subjects = all_subjects[
        train_idx
    ]

    test_subjects = all_subjects[
        test_idx
    ]

    print("\n====================")
    print(f"🔥 FOLD {fold_no}")
    print("====================")

    X_train, y_train, train_subject_ids = load_data(
        train_subjects
    )

    X_test, y_test, test_subject_ids = load_data(
        test_subjects
    )

    fold_path = os.path.join(
        save_base,
        f"fold_{fold_no}"
    )

    os.makedirs(
        fold_path,
        exist_ok=True
    )

    np.save(
        os.path.join(
            fold_path,
            "X_train.npy"
        ),
        X_train
    )

    np.save(
        os.path.join(
            fold_path,
            "y_train.npy"
        ),
        y_train
    )

    np.save(
        os.path.join(
            fold_path,
            "X_test.npy"
        ),
        X_test
    )

    np.save(
        os.path.join(
            fold_path,
            "y_test.npy"
        ),
        y_test
    )

    np.save(
        os.path.join(
            fold_path,
            "train_subject_ids.npy"
        ),
        train_subject_ids
    )

    np.save(
        os.path.join(
            fold_path,
            "test_subject_ids.npy"
        ),
        test_subject_ids
    )

    print("✅ Fold Saved")

    fold_no += 1

print(
    "\n🏆 ALL STAGE-2 FOLDS CREATED!"
)
