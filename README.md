# EEG Lab | Alzheimer’s EEG classification

**[Try the live demo](https://himangshu-22.github.io/Alzheimers-Disease-Detection/)** · [Download sample 02](demo/sample_02.csv)

Explore a two-stage XGBoost classifier using four synthetic EEG recordings. Choose a sample, play the signal, inspect its features and export a window-by-window voting report. The public demo runs in the browser and has no upload form.

> Educational simulation only. The demo models learn artificial labels from generated signals. The labels do not establish a diagnosis, estimate medical risk or demonstrate performance on real recordings.

## Dashboard Screenshots

### Main Dashboard
![Main Dashboard](screenshots/dashboard.png)

### Classification Results
![Classification Results](screenshots/classification.png)

### EEG Visualization
![EEG Visualization](screenshots/eeg_visualization.png)

## Try the four examples

| Sample | Screening vote | Severity vote |
| --- | --- | --- |
| [01](demo/sample_01.csv) | Control, 18 of 24 | Skipped |
| [02](demo/sample_02.csv) | Alzheimer’s pattern, 19 of 24 | Mild, 15 of 24 |
| [03](demo/sample_03.csv) | Alzheimer’s pattern, 22 of 24 | Moderate, 14 of 24 |
| [04](demo/sample_04.csv) | Alzheimer’s pattern, 24 of 24 | Severe, 15 of 24 |

Each recording has 24 one-second windows sampled at 128 Hz. The six simulated channels are F3, F4, C3, C4, P3 and P4. For each channel we sum spectral power in three groups of frequency bins, 4–7, 8–12 and 13–26 Hz. The result is 18 values per window.

Stage 1 assigns a label to each window. If the Alzheimer’s pattern wins, stage 2 classifies all 24 windows and returns the most frequent label. A tie is inconclusive. The number of votes measures agreement across the recording. It does not measure accuracy.

## Run the Streamlit app

Use Python 3.11 or 3.12. From the extracted folder, run the following commands in a virtual environment.

```bat
python -m pip install -r requirements-demo.txt
python -m streamlit run app.py --server.address 127.0.0.1 --server.port 8506
```

Open [the local app](http://127.0.0.1:8506). **Built-in samples** works without any external dataset or pickle files. Use **Open live demo** for the browser version with signal playback and the window-by-window report.

### Optional local research workflow

The **Local research models** option is for the original project owner on a trusted computer. Keep the following four files beside `app.py` or one directory above it.

- `final_xgboost_model.pkl` and `final_scaler.pkl`
- `stage2_xgboost_model.pkl` and `stage2_scaler.pkl`

These files are excluded from this package. Only use model files you trust. Keep this mode local. For compatibility, use the versions that trained your models if they differ from the demo environment.

Choose one de-identified recording with a header row in CSV, TSV, XLS or XLSX format. The app uses the first 18 numeric columns, with up to 50,000 rows and 8 MB per file. Check names, order, units and preprocessing against the original training scripts. If the scaler stored column names, the app checks them. Without those names, only the person with the training schema can verify the order.

The original app uses 0 for control, 1 for the Alzheimer’s pattern, and 0, 1, 2 for mild, moderate and severe. Verify those codes against your training scripts before interpreting the output. The synthetic CSVs belong to the demonstration models only.

## Source files

| File | Purpose |
| --- | --- |
| `app.py`, `eeg_pipeline.py` | Streamlit interface, local file validation, voting and reports |
| `build_demo.py` | Generates artificial recordings and trains both demonstration models |
| `demo/` | Four CSVs, four signal arrays and two synthetic XGBoost JSON models |
| `index.html`, `style.css`, `app.js`, `engine.js`, `icon.svg` | Browser application and tree evaluator |
| `test_demo.py` | Checks the four outcomes, vote counts and invalid input handling |

Run `python -m unittest test_demo` to verify the shipped samples. Run `python build_demo.py` only to regenerate the example files, which overwrites the existing demonstration assets. Small numeric differences may occur between library versions.

For the browser version, serve this folder locally with `python -m http.server 8080 --bind 127.0.0.1` and visit [the web preview](http://127.0.0.1:8080). For public static hosting, include only the five browser files and the ten generated files inside `demo/`. Keep model pickles, private datasets and local settings out of the public build.
