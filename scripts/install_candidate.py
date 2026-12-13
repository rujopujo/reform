"""Install a trained candidate (models/candidates/<name>/) as the production models in models/.

Rebuilds each model with every layer at the top level (Grad-CAM needs to reach the last
convolution), copies the weights across by layer name, checks the predictions are unchanged,
backs up the current models to models_backup/<timestamp>/ and saves the new ones.

    python scripts/install_candidate.py effnetv2b0
Then run scripts/calibrate.py, scripts/export_tfjs.py and scripts/build_web_bundle.py.
"""
import datetime
import json
import os
import shutil
import sys
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402
from tensorflow import keras  # noqa: E402

import reform_core  # noqa: E402,F401  (cross-platform model loading patch)
from train_effnet import build_model  # noqa: E402


def leaf_layers(model):
    for layer in model.layers:
        if isinstance(layer, keras.Model):
            yield from leaf_layers(layer)
        else:
            yield layer


def main():
    name = sys.argv[1] if len(sys.argv) > 1 else "effnetv2b0"
    src = ROOT / "models" / "candidates" / name
    summary = json.loads((src / "summary.json").read_text())
    backbone = summary["config"]["backbone"]
    models = ROOT / "models"

    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    backup = ROOT / "models_backup" / stamp
    backup.mkdir(parents=True)
    for f in ("stage0_model.keras", "stage1_model.keras", "stage0_classes.json", "stage1_classes.json",
              "calibration.json"):
        if (models / f).exists():
            shutil.copy2(models / f, backup / f)
    print(f"Backed up the current models to {backup}")

    rng = np.random.default_rng(0)
    x = rng.uniform(-1, 1, (4, 224, 224, 3)).astype("float32")
    for stage in (0, 1):
        keras.backend.clear_session()
        names = json.loads((src / f"stage{stage}_classes.json").read_text())
        nested = keras.models.load_model(str(src / f"stage{stage}_model.keras"), compile=False)
        flat, _ = build_model(len(names), backbone, weights=None, flat=True)
        by_name = {l.name: l for l in leaf_layers(nested)}
        copied = 0
        for layer in flat.layers:
            if layer.weights:
                layer.set_weights(by_name[layer.name].get_weights())
                copied += 1
        diff = float(np.abs(nested.predict(x, verbose=0) - flat.predict(x, verbose=0)).max())
        assert diff < 1e-4, f"stage {stage}: flat model differs from the trained one (max diff {diff})"
        assert "top_activation" in [l.name for l in flat.layers]
        flat._name = f"reform_effnetv2{backbone}"
        flat.save(str(models / f"stage{stage}_model.keras"))
        shutil.copy2(src / f"stage{stage}_classes.json", models / f"stage{stage}_classes.json")
        print(f"stage {stage}: {copied} layers copied, max output difference {diff:.2e}, saved")


if __name__ == "__main__":
    main()
