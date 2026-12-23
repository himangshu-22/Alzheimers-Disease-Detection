"""Run with python -m streamlit run demo_app.py from the extracted folder."""
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from xgboost import XGBClassifier
from eeg_pipeline import ARTIFACTS, COLUMNS, classify, features, read_table, report

BASE = Path(__file__).resolve().parent
DEMO = BASE / "demo"
LIVE = "https://himangshu-22.github.io/Alzheimers-Disease-Detection/"
st.set_page_config(page_title="EEG Lab | Alzheimer's classification", page_icon="〽️", layout="wide")


@st.cache_resource
def sample_models():
    models = []
    for stage in (1, 2):
        model = XGBClassifier(n_jobs=1)
        model.load_model(DEMO / f"stage{stage}.json")
        models.extend([model, None])
    return models


def display(frame, models, source):
    results = classify(frame, models)
    for i, result in enumerate(results, 1):
        if result is None:
            st.info("Stage 2 skipped. It only runs when the Alzheimer's pattern wins stage 1.")
            continue
        label, counts = result
        st.subheader(f"Stage {i} · {label}")
        for name, num in counts.items():
            st.progress(num / len(frame), text=f"{name} · {num} of {len(frame)} votes")
    st.caption("These counts show how the windows voted. They do not measure clinical risk or model accuracy.")
    st.download_button("Export report", report(source, len(frame), results),
                       file_name="eeg_research_report.txt", mime="text/plain", on_click="ignore")


def sample_view():
    st.info("Synthetic signals and artificial training labels. These examples use separate demo models.")
    chosen = st.radio("Recording", ["Sample 01", "Sample 02", "Sample 03", "Sample 04"],
                      horizontal=True, index=1)
    idx = chosen[-2:]
    filepath = DEMO / f"sample_{idx}.csv"
    df = pd.read_csv(filepath)
    if list(df.columns) != COLUMNS or df.shape != (24, 18):
        st.error("The demo data changed. Restore the original demo folder.")
        return
    left, right = st.columns([1.6, 1], gap="large")
    with left:
        st.subheader("Synthetic EEG signal")
        signal = np.array(json.loads((DEMO / f"signal_{idx}.json").read_text())) / 10
        window = st.slider("Inspect one second", 1, 24, value=1, key="window_"+idx)
        start = (window - 1) * 128
        segment = signal[:, start:start + 128].T
        view = pd.DataFrame(segment, columns=["F3", "F4", "C3", "C4", "P3", "P4"],
                            index=np.arange(start, start+128) / 128)
        st.line_chart(view, x_label="Time (s)", y_label="Simulated units", height=250)
        st.download_button("Download sample CSV", filepath.read_bytes(),
                           file_name="synthetic_eeg_" + idx + ".csv", mime="text/csv", on_click="ignore")
    with right:
        display(df, sample_models(), "Synthetic " + chosen.lower())
    st.subheader("Feature explorer")
    st.caption(f"Window {window} of 24 · 18 band powers in simulated units. Votes use all 24 windows.")
    matrix = df.iloc[window-1].to_numpy().reshape(6, 3).T
    st.dataframe(pd.DataFrame(matrix, columns=view.columns, index=["Theta", "Alpha", "Beta"]).round(2),
                 width="stretch")
    with st.expander("How the sample works"):
        st.write("Each second has six channels and three frequency bands. The first XGBoost model "
                 "votes on the screening label. If the Alzheimer’s pattern wins, a second XGBoost "
                 "model votes on all windows for the most frequent severity label. Ties are inconclusive.")
        st.write("These models learn from generated signals. The sample CSVs use a demonstration "
                 "schema and should only be used with the demo models.")


def research_view():
    st.warning("Local research only. Use one de-identified feature file with the training column order. "
               "Do not use the synthetic demo CSVs with the original models.")
    directory = next((d for d in (BASE, BASE.parent)
                      if all((d / file).is_file() for file in ARTIFACTS)), None)
    if directory is None:
        st.info("The four original files are optional. For research mode, place these trusted files "
                "beside demo_app.py or in its parent folder, then refresh.")
        st.code("\n".join(ARTIFACTS), language=None)
        return
    st.caption("Local model directory")
    st.code(str(directory), language=None)
    file = st.file_uploader("One recording with headers", type=["csv", "tsv", "xlsx", "xls"])
    if file is None:
        return
    if file.size > 8 * 1024 * 1024:
        st.error("Select a file of 8 MB or smaller.")
        return
    try:
        df = read_table(file)
        features(df)
        if list(df.columns[:18]) == COLUMNS:
            st.error("This file uses the demo feature names. Choose an original research feature file.")
            return
    except ImportError:
        st.error("Install the Excel readers in requirements-demo.txt to use XLS and XLSX files.")
        return
    except ValueError as exc:
        st.error(str(exc))
        return
    except Exception:
        st.error("Unable to read this file. Check that its format and extension match.")
        return
    st.caption(f"Using the first 18 columns from {len(df)} rows. Ignoring {df.shape[1] - 18} extra columns.")
    st.dataframe(df.iloc[:4, :18], width="stretch")
    verified = st.checkbox("I trust the four local model files and verified the 18 training features and their order.")
    if st.button("Run local models", disabled=not verified, type="primary") and verified:
        try:
            # The public sample never loads pickles. This path is only for the owner's trusted local files.
            models = [joblib.load(directory / name) for name in ARTIFACTS]
            display(df, models, "Local research models")
        except ValueError as exc:
            st.error(str(exc))
        except Exception as exc:
            st.error(f"Local model error ({type(exc).__name__}). Check model versions, file integrity and input schema.")


left, right = st.columns([4, 1])
with left:
    st.title("Alzheimer’s EEG classification")
    st.caption("EEG Lab · Educational demonstration only. No clinical diagnosis.")
with right:
    st.link_button("Open live demo", LIVE)
mode = st.radio("Choose a workflow", ["Built-in samples", "Local research models"], horizontal=True)
if mode == "Built-in samples":
    sample_view()
else:
    research_view()

