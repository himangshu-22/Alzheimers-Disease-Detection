"""Voting and validation shared by the sample and local research views."""
from pathlib import Path
import numpy as np
import pandas as pd

STAGE_1 = ("Control", "Alzheimer’s pattern")
STAGE_2 = ("Mild", "Moderate", "Severe")
ARTIFACTS = (
    "final_xgboost_model.pkl", "final_scaler.pkl",
    "stage2_xgboost_model.pkl", "stage2_scaler.pkl",
)
COLUMNS = [f"{c}_{band}" for c in ("F3", "F4", "C3", "C4", "P3", "P4")
           for band in ("theta", "alpha", "beta")]


def read_table(file):
    file.seek(0)
    ext = Path(file.name).suffix.lower()
    if ext in (".xls", ".xlsx"):
        return pd.read_excel(file, nrows=50001)
    if ext in (".csv", ".tsv"):
        return pd.read_csv(file, sep="\t" if ext == ".tsv" else ",", nrows=50001)
    raise ValueError("Choose a CSV, TSV, XLS or XLSX file.")


def features(frame):
    if not 1 <= len(frame) <= 50000:
        raise ValueError("Use 1 to 50,000 rows for one recording.")
    if frame.shape[1] < 18:
        raise ValueError("The file needs at least 18 feature columns with a header row.")
    try:
        vals = frame.iloc[:, :18].apply(pd.to_numeric, errors="raise").to_numpy(dtype=float)
    except (ValueError, TypeError):
        raise ValueError("The first 18 columns must be numeric.") from None
    if not np.isfinite(vals).all():
        raise ValueError("Remove missing or infinite values from the first 18 columns.")
    return vals


def transform(scaler, frame, x):
    if scaler is None:
        return x
    if getattr(scaler, "n_features_in_", 18) != 18:
        raise ValueError("The scaler expects a different number of features.")
    names = getattr(scaler, "feature_names_in_", None)
    if names is not None:
        if list(names) != list(frame.columns[:18]):
            raise ValueError("The feature names or order differ from the stored scaler.")
        return scaler.transform(pd.DataFrame(x, columns=names))
    return scaler.transform(x)


def count_votes(predictions, labels, n):
    predictions = np.asarray(predictions)
    if predictions.shape != (n,) or not np.isin(predictions, range(len(labels))).all():
        raise ValueError("The model returned an unexpected number of rows or label codes.")
    counts = np.bincount(predictions.astype(int), minlength=len(labels))
    winners = np.flatnonzero(counts == counts.max())
    label = labels[int(winners[0])] if len(winners) == 1 else "Inconclusive (tie)"
    return label, dict(zip(labels, counts.tolist()))


def classify(frame, bundle):
    model1, scaler1, model2, scaler2 = bundle
    x = features(frame)
    first = count_votes(model1.predict(transform(scaler1, frame, x)), STAGE_1, len(x))
    second = None
    if first[0] == STAGE_1[1]:
        # Preserve the original app's decision to run stage 2 on all windows.
        second = count_votes(model2.predict(transform(scaler2, frame, x)), STAGE_2, len(x))
    return first, second


def report(source, n, results):
    lines = ["EEG Lab | " + source, "Research demonstration only. No clinical interpretation.",
             f"{n} windows, 18 features per window.",
             "Votes describe agreement across windows, not clinical risk or accuracy.", ""]
    for i, result in enumerate(results, start=1):
        if result is None:
            lines.append(f"Stage {i} skipped.")
        else:
            label, counts = result
            lines.append(f"Stage {i} output | {label}")
            lines.extend(f"{name} | {num} of {n} votes" for name, num in counts.items())
    return "\n".join(lines) + "\n"

