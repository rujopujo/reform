"""
export_tfjs.py — Convert the trained Keras models to TensorFlow.js for on-device use.

Writes static/models/stage0/ and static/models/stage1/ (model.json + weights),
which the web app loads to classify photos in the browser, offline. Weights are
stored as float16, halving the download (about 12 MB per model) with no
measurable change in predictions.

Run again after retraining, then run scripts/calibrate.py.

tensorflowjs pins dependencies that conflict with the app's environment, so run
this in a separate virtual environment:

    python -m venv .venv-tfjs
    .venv-tfjs\\Scripts\\activate          (Linux/macOS: source .venv-tfjs/bin/activate)
    pip install "tensorflow-cpu==2.15.0" "keras==2.15.0"
    pip install --no-deps "tensorflowjs==4.17.0"
    python scripts/export_tfjs.py
"""

import os
import sys
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import tensorflow as tf

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

try:
    from keras.src.saving import saving_lib

    _original_get = saving_lib.H5IOStore.get

    def _get(self, path):  # models saved on Linux use "/" in weight paths
        res = _original_get(self, path)
        if not res and path:
            res = _original_get(self, path.replace("/", "\\") if "/" in path else path.replace("\\", "/"))
        return res

    saving_lib.H5IOStore.get = _get
except Exception:
    pass

def _import_converter():
    """Import only the Keras converter. tensorflowjs' package __init__ also imports its JAX and
    TF-Decision-Forests converters, which need packages this export does not use, so a plain
    `pip install --no-deps tensorflowjs==4.17.0` is enough."""
    import importlib.util
    import types
    spec = importlib.util.find_spec("tensorflowjs")
    if spec is None:
        raise SystemExit("tensorflowjs is not installed: pip install --no-deps tensorflowjs==4.17.0")
    root = spec.submodule_search_locations[0]
    for name, path in (("tensorflowjs", root), ("tensorflowjs.converters", os.path.join(root, "converters"))):
        if name not in sys.modules:
            module = types.ModuleType(name)
            module.__path__ = [path]
            sys.modules[name] = module
    from tensorflowjs.converters.keras_h5_conversion import save_keras_model
    return save_keras_model


save_keras_model = _import_converter()


def main():
    for stage in (0, 1):
        model = tf.keras.models.load_model(str(ROOT / f"models/stage{stage}_model.keras"), compile=False)
        out = ROOT / f"static/models/stage{stage}"
        out.mkdir(parents=True, exist_ok=True)
        for old in out.iterdir():
            old.unlink()
        save_keras_model(model, str(out), quantization_dtype_map={"float16": "*"},
                         weight_shard_size_bytes=8 * 1024 * 1024)
        size = sum(p.stat().st_size for p in out.iterdir()) / 1e6
        print(f"stage{stage}: {out.relative_to(ROOT)} ({size:.1f} MB)")


if __name__ == "__main__":
    main()
