import os
from pathlib import Path
import numpy as np

from sklearn.utils import resample
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier

from collections import Counter

# =====================================================
# FOLDS BASE PATH
# =====================================================
PROJECT_DIR = Path(__file__).resolve().parent
base_path = PROJECT_DIR / "CV_FOLDS"

# =====================================================
# STORE ALL FOLD ACCURACIES
# =====================================================
all_fold_accuracies = []

# =====================================================
# LOOP THROUGH ALL 5 FOLDS
# =====================================================
for fold_no in range(1, 6):

    print("\n")
    print("=" * 60)
    print(f"🔥 TRAINING FOLD {fold_no}")
    print("=" * 60)

    # =================================================
    # FOLD PATH
    # =================================================
    fold_path = os.path.join(
        base_path,
        f"fold_{fold_no}"
    )

    # =================================================
    # LOAD DATA
    # =================================================
    X_train = np.load(
        os.path.join(fold_path, "X_train.npy")
    )

    y_train = np.load(
        os.path.join(fold_path, "y_train.npy")
    )

    X_test = np.load(
        os.path.join(fold_path, "X_test.npy")
    )

    y_test = np.load(
        os.path.join(fold_path, "y_test.npy")
    )

    test_subject_ids = np.load(
        os.path.join(
            fold_path,
            "test_subject_ids.npy"
        ),
        allow_pickle=True
    )

    print("\n✅ Data Loaded")

    print("Train Shape:", X_train.shape)
    print("Test Shape :", X_test.shape)

    # =================================================
    # SEPARATE CLASSES
    # =================================================
    X_healthy = X_train[y_train == 0]
    y_healthy = y_train[y_train == 0]

    X_disease = X_train[y_train == 1]
    y_disease = y_train[y_train == 1]

    print("\nHealthy Samples :", len(X_healthy))
    print("Disease Samples :", len(X_disease))

    # =================================================
    # UNDERSAMPLING
    # =================================================
    TARGET = 200000

    X_disease_down, y_disease_down = resample(
        X_disease,
        y_disease,
        replace=False,
        n_samples=TARGET,
        random_state=42
    )

    print("\nDisease After Undersampling:",
          len(X_disease_down))

    # =================================================
    # TEMP DATA
    # =================================================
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

    # =================================================
    # SMOTE
    # =================================================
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

    # =================================================
    # NORMALIZATION
    # =================================================
    scaler = StandardScaler()

    X_balanced = scaler.fit_transform(
        X_balanced
    )

    X_test = scaler.transform(
        X_test
    )

    # =================================================
    # MODEL
    # =================================================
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

    # =================================================
    # TRAIN
    # =================================================
    print("\n🔥 Training Started...\n")

    model.fit(
        X_balanced,
        y_balanced
    )

    # =================================================
    # TRAIN ACCURACY
    # =================================================
    train_preds = model.predict(
        X_balanced
    )

    train_acc = accuracy_score(
        y_balanced,
        train_preds
    )

    # =================================================
    # SEGMENT PREDICTIONS
    # =================================================
    segment_preds = model.predict(
        X_test
    )

    # =================================================
    # SUBJECT-LEVEL VOTING
    # =================================================
    subject_predictions = {}
    subject_true_labels = {}

    for pred, true_label, subject_id in zip(
        segment_preds,
        y_test,
        test_subject_ids
    ):

        if subject_id not in subject_predictions:
            subject_predictions[subject_id] = []

        subject_predictions[
            subject_id
        ].append(pred)

        subject_true_labels[
            subject_id
        ] = true_label

    # =================================================
    # MAJORITY VOTING
    # =================================================
    final_true = []
    final_pred = []

    print("\n🔥 SUBJECT-LEVEL RESULTS\n")

    for subject_id in subject_predictions:

        votes = subject_predictions[
            subject_id
        ]

        majority_vote = Counter(
            votes
        ).most_common(1)[0][0]

        true_label = subject_true_labels[
            subject_id
        ]

        final_true.append(
            true_label
        )

        final_pred.append(
            majority_vote
        )

        result = (
            "Healthy"
            if majority_vote == 0
            else "Diseased"
        )

        print(
            f"{subject_id} --> {result}"
        )

    # =================================================
    # SUBJECT-LEVEL ACCURACY
    # =================================================
    subject_acc = accuracy_score(
        final_true,
        final_pred
    )

    all_fold_accuracies.append(
        subject_acc
    )

    # =================================================
    # RESULTS
    # =================================================
    print("\n🔥 FOLD RESULTS")

    print(
        f"Train Accuracy: "
        f"{train_acc * 100:.2f}%"
    )

    print(
        f"Test Accuracy : "
        f"{subject_acc * 100:.2f}%"
    )

    # =================================================
    # CLASSIFICATION REPORT
    # =================================================
    print(
        "\n📊 Classification Report:\n"
    )

    print(classification_report(
        final_true,
        final_pred,
        target_names=[
            "Healthy",
            "Diseased"
        ]
    ))

    # =================================================
    # CONFUSION MATRIX
    # =================================================
    print(
        "\n🧠 Confusion Matrix:\n"
    )

    print(confusion_matrix(
        final_true,
        final_pred
    ))

# =====================================================
# FINAL CROSS-VALIDATION RESULT
# =====================================================
final_cv_acc = np.mean(
    all_fold_accuracies
)

print("\n")
print("=" * 60)
print("🏆 FINAL CROSS-VALIDATION RESULTS")
print("=" * 60)

for i, acc in enumerate(
    all_fold_accuracies,
    start=1
):

    print(
        f"Fold {i}: "
        f"{acc * 100:.2f}%"
    )

print(
    f"\n🔥 Final Average Accuracy: "
    f"{final_cv_acc * 100:.2f}%"
)
