"""
calibrate.py — Fit temperature scaling for the Stage 0 and Stage 1 models.

Neural networks are often over-confident: a "96%" prediction may be right far
less than 96% of the time. Temperature scaling divides the model's logits by a
single constant T, fitted on the validation split, so that reported confidence
matches observed accuracy. It does not change which class is predicted.

Writes models/calibration.json, which src/reform_core.py applies at inference
time (server, Streamlit app and the in-browser TensorFlow.js models).

Usage:
    python scripts/calibrate.py
"""

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import numpy as np
import tensorflow as tf
from tensorflow import keras
from keras.applications.mobilenet_v2 import preprocess_input

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import reform_core  # noqa: E402  (applies the cross-platform model loading patch)

IMG_SIZE = 224


def predict_split(model, stage, split, class_names):
    ds = keras.utils.image_dataset_from_directory(
        str(ROOT / f"data/stage{stage}/{split}"), labels="inferred", label_mode="int",
        class_names=class_names, batch_size=64, image_size=(IMG_SIZE, IMG_SIZE), shuffle=False)
    y = np.concatenate([b.numpy() for _, b in ds])
    probs = model.predict(ds.map(lambda x, b: (preprocess_input(x), b)), verbose=0)
    return probs, y


def nll(probs, y):
    return float(-np.mean(np.log(np.clip(probs[np.arange(len(y)), y], 1e-12, 1.0))))


def ece(probs, y, bins=15):
    """Expected calibration error: average gap between confidence and accuracy."""
    conf, pred = probs.max(1), probs.argmax(1)
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            total += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return float(total)


def main():
    result = {}
    for stage in (0, 1):
        names = json.loads((ROOT / f"models/stage{stage}_classes.json").read_text())
        model = keras.models.load_model(str(ROOT / f"models/stage{stage}_model.keras"), compile=False)

        val_p, val_y = predict_split(model, stage, "val", names)
        temps = np.round(np.arange(0.5, 5.01, 0.05), 2)
        best_t = float(min(temps, key=lambda t: nll(reform_core.apply_temperature(val_p, t), val_y)))

        test_p, test_y = predict_split(model, stage, "test", names)
        cal_p = reform_core.apply_temperature(test_p, best_t)
        acc = float((test_p.argmax(1) == test_y).mean())
        thr = reform_core.CONF_THRESHOLD
        kept = cal_p.max(1) >= thr
        result[f"stage{stage}"] = {
            "temperature": best_t,
            "test_accuracy": round(acc, 4),
            "test_ece_before": round(ece(test_p, test_y), 4),
            "test_ece_after": round(ece(cal_p, test_y), 4),
            "test_nll_before": round(nll(test_p, test_y), 4),
            "test_nll_after": round(nll(cal_p, test_y), 4),
            f"share_above_{int(thr * 100)}pct_after": round(float(kept.mean()), 4),
            f"accuracy_above_{int(thr * 100)}pct_after": round(float((cal_p.argmax(1) == test_y)[kept].mean()), 4),
        }
        print(f"stage {stage}: T={best_t}  " + "  ".join(f"{k}={v}" for k, v in result[f'stage{stage}'].items() if k != 'temperature'))

    out = ROOT / "models/calibration.json"
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
