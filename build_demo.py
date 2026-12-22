"""Regenerate the synthetic examples. No patient data or clinical rules are used."""
from pathlib import Path
import csv
import json
import numpy as np
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parent
DEMO = ROOT / "demo"
CHANNELS = ["F3", "F4", "C3", "C4", "P3", "P4"]
BANDS = [("theta", 4, 8), ("alpha", 8, 13), ("beta", 13, 27)]
FEATURES = [f"{c}_{b}" for c in CHANNELS for b, _, _ in BANDS]
RATE = 128
ROWS = 24

# Arbitrary patterns of relative band strengths in artificial units.
# The numeric class codes exist only to illustrate the project's branching logic.
PATTERNS = np.array([[5.0, 11, 4.4], [8., 8.6, 5.3], [9.8, 6.3, 5.8], [12., 4.4, 6.8]])
def synth(labels, rng):
    n = len(labels)
    freqs = np.fft.rfftfreq(RATE, 1 / RATE)
    amps = PATTERNS[labels][:, None, :] * rng.lognormal(0, .27, (n, 1, 3))
    amps = amps * rng.lognormal(0, .25, (n, 6, 3))
    wave = rng.normal(0, 1.9, (n, 6, RATE))
    for k, (_, low, high) in enumerate(BANDS):
        spec = np.fft.rfft(rng.normal(size=wave.shape))
        spec[..., (freqs < low) | (freqs >= high)] = 0
        z = np.fft.irfft(spec, n=RATE)
        wave += amps[..., k, None] * z / z.std(axis=-1, keepdims=True)
    # Keep the exact same quantized signal for the graph and the feature calculation.
    signal = np.round(wave * 10).astype(np.int16)
    energy = 2 * np.abs(np.fft.rfft(signal / 10.0) / RATE) ** 2
    x = np.stack([energy[..., (freqs >= a) & (freqs < b)].sum(-1)
                  for _, a, b in BANDS], axis=-1).reshape(n, 18)
    return signal, x.round(5)

def train(x, y, stage):
    m = XGBClassifier(n_estimators=26, max_depth=3, learning_rate=.20,
                      random_state=42, base_score=.5, n_jobs=2, tree_method="hist")
    m.fit(x, y)
    m.save_model(DEMO / f"stage{stage}.json")
    return m

def generate():
    DEMO.mkdir(exist_ok=True)
    y = np.tile([0, 0, 0, 1, 2, 3], 520)
    _, x = synth(y, np.random.default_rng(177))
    m1 = train(x, (y > 0).astype(int), 1)
    m2 = train(x[y > 0], y[y > 0] - 1, 2)
    for i in range(4):
        rng = np.random.default_rng(711 + i)
        labels = np.array([[0]*21+[1]*3, [1]*17+[2]*5+[3]+[0], [2]*16+[1]*5+[3]*3,
                           [3]*19+[2]*4+[1]][i])
        rng.shuffle(labels)
        s, X = synth(labels, rng)
        with (DEMO / f"sample_{i + 1:02}.csv").open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(FEATURES)
            writer.writerows(X)
        with (DEMO / f"signal_{i + 1:02}.json").open("w") as f:
            json.dump(s.transpose(1, 0, 2).reshape(6, -1).tolist(), f, separators=(",",":"))
        print(i + 1, np.bincount(m1.predict(X), minlength=2), np.bincount(m2.predict(X), minlength=3))
if __name__ == "__main__":
    generate()
