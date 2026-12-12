"""Copy the on-device models and offline data into the Next.js frontend (web/public).

The web app classifies photos in the browser, so it needs the TF.js models, the class
names, calibration temperatures, quality thresholds and the knowledge base as static
files. This writes the same payload that GET /api/bundle returns.

Run after retraining, export_tfjs.py or calibrate.py:
    python scripts/build_web_bundle.py
"""
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import reform_core as core  # noqa: E402

OUT = ROOT / "web" / "public"
CONF_THRESHOLD = 0.70
PLASTIC_CLASS = "plastic"


def read_json(path: Path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def main() -> None:
    calibration = read_json(ROOT / "models" / "calibration.json")
    bundle = {
        "stage0_classes": read_json(ROOT / "models" / "stage0_classes.json"),
        "stage1_classes": read_json(ROOT / "models" / "stage1_classes.json"),
        "temperatures": {
            "stage0": calibration["stage0"]["temperature"],
            "stage1": calibration["stage1"]["temperature"],
        },
        "threshold": CONF_THRESHOLD,
        "plastic_class": PLASTIC_CLASS,
        "knowledge_base": read_json(ROOT / "data" / "knowledge_base.json"),
        "nonplastic_routes": read_json(ROOT / "data" / "nonplastic_routes.json"),
        "quality_thresholds": {
            "min_side_px": core.MIN_SIDE_PX, "min_contrast_std": core.MIN_CONTRAST_STD,
            "dark_mean": core.DARK_MEAN, "dark_std": core.DARK_STD,
            "bright_mean": core.BRIGHT_MEAN, "blur_laplacian_var": core.BLUR_LAPLACIAN_VAR,
        },
    }
    data_dir = OUT / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    (data_dir / "bundle.json").write_text(json.dumps(bundle, ensure_ascii=False), encoding="utf-8")
    shutil.copyfile(ROOT / "data" / "recyclers.json", data_dir / "recyclers.json")

    models_dir = OUT / "models"
    if models_dir.exists():
        shutil.rmtree(models_dir)
    shutil.copytree(ROOT / "static" / "models", models_dir)
    print(f"Wrote {data_dir} and {models_dir}")


if __name__ == "__main__":
    main()
