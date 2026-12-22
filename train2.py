import os
from pathlib import Path
import numpy as np

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

from xgboost import XGBClassifier
from collections import Counter

# =====================================================
# FOLDS PATH
# =====================================================
PROJECT_DIR = Path(__file__).resolve().parent
base_path = PROJECT_DIR / "CV_FOLDS_M2"

# =====================================================
# STORE ACCURACIES
# =====================================================
all_fold_accuracies = []

# =====================================================
# CLASS NAMES
# =====================================================
class_names = {
    0: "Mild",
    1: "Moderate",
    2: "Severe"
}

# =====================================================
# LOOP THROUGH FOLDS
# =====================================================
for fold_no in range(1, 6):

    print("\n" + "=" * 60)
    print(f"🔥 TRAINING FOLD {fold_no}")
    print("=" * 60)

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
    # CLASS DISTRIBUTION
    # =================================================
    print("\n📊 TRAIN DISTRIBUTION")

    unique, counts = np.unique(
        y_train,
        return_counts=True
    )

    print(dict(zip(unique, counts)))

    # =================================================
    # NORMALIZATION
    # =================================================
    scaler = StandardScaler()

    X_train = scaler.fit_transform(
        X_train
    )

    X_test = scaler.transform(
        X_test
    )

    # =================================================
    # MODEL
    # =================================================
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

    # =================================================
    # TRAIN
    # =================================================
    print("\n🔥 Training Started...\n")

    model.fit(
        X_train,
        y_train
    )

    # =================================================
    # TRAIN ACCURACY
    # =================================================
    train_preds = model.predict(
        X_train
    )

    train_acc = accuracy_score(
        y_train,
        train_preds
    )

    # =================================================
    # SEGMENT PREDICTIONS
    # =================================================
    segment_preds = model.predict(
        X_test
    )

    # =================================================
    # SUBJECT VOTING
    # =================================================
    subject_predictions = {}
    subject_true_labels = {}

    for pred, true_label, subject_id in zip(
        segment_preds,
        y_test,
        test_subject_ids
    ):

        if subject_id not in subject_predictions:

            subject_predictions[
                subject_id
            ] = []

        subject_predictions[
            subject_id
        ].append(pred)

        subject_true_labels[
            subject_id
        ] = true_label

    # =================================================
    # MAJORITY VOTE
    # =================================================
    final_true = []
    final_pred = []

    print("\n🔥 SUBJECT RESULTS\n")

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

        actual_name = class_names[int(true_label)]
        pred_name = class_names[int(majority_vote)]

        status = "✅"

        if true_label != majority_vote:
            status = "❌"

        print(
            f"{subject_id:<15}"
            f" Actual={actual_name:<10}"
            f" Predicted={pred_name:<10}"
            f" {status}"
        )
    # =================================================
    # SUBJECT ACCURACY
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
        "\n📊 Classification Report\n"
    )

    print(
        classification_report(
            final_true,
            final_pred,
            target_names=[
                "Mild",
                "Moderate",
                "Severe"
            ],
            zero_division=0
        )
    )

    # =================================================
    # CONFUSION MATRIX
    # =================================================
    print(
        "\n🧠 Confusion Matrix\n"
    )

    print(
        confusion_matrix(
            final_true,
            final_pred
        )
    )

# =====================================================
# FINAL RESULT
# =====================================================
final_cv_acc = np.mean(
    all_fold_accuracies
)

print("\n" + "=" * 60)
print("🏆 FINAL CROSS VALIDATION")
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
