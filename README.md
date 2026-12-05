# ReForm

[![Live demo](https://img.shields.io/badge/Streamlit-reform--ai.streamlit.app-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)](https://reform-ai.streamlit.app)
[![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python&logoColor=white)](https://python.org)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.15-FF6F00?style=flat-square&logo=tensorflow&logoColor=white)](https://tensorflow.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115-009688?style=flat-square&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg?style=flat-square)](LICENSE)

ReForm identifies e-waste from a photo and tells you how to handle it. It sorts the item by material, identifies plastic items, reads the moulded resin code to confirm the polymer, and reports flame-retardant (BFR) risk, handling rules, reuse options and the relevant provisions of India's E-Waste (Management) Rules 2022.

Live demo: [reform-ai.streamlit.app](https://reform-ai.streamlit.app)

## How it works

A photo cannot tell ABS, PC and HIPS apart, so ReForm classifies what it can see and reads the resin code for the rest.

```text
Item photo
    │
    ▼
Stage 0: material classifier (MobileNetV2, 6 classes, 70% confidence threshold)
    ├─► metal, PCB, glass_screen, battery ──► recovery route from data/nonplastic_routes.json
    │
    ▼ plastic
Stage 1: item classifier (MobileNetV2, 7 classes)
    │     low confidence or "unknown" falls back to other_plastic
    ▼
Resin-code photo (optional)
    │     OpenCV (crop, CLAHE, adaptive threshold) → EasyOCR → fuzzy match
    ▼
Result from data/knowledge_base.json
    ├── polymer (estimated from the item, or confirmed by the resin code)
    ├── BFR risk and hazards
    ├── handling, recycling and reuse guidance
    └── E-Waste (Management) Rules 2022 note
```

Each prediction comes with a Grad-CAM heatmap showing which part of the image the model relied on.

### Classes

| Stage | Classes |
|---|---|
| Stage 0: material | `plastic`, `metal`, `PCB`, `glass_screen`, `battery`, `unknown` |
| Stage 1: plastic item | `keyboard`, `mouse`, `printer_casing`, `tv_panel`, `remote`, `other_plastic`, `unknown` |
| Resin codes (ISO 11469) | `>ABS<`, `>PC+ABS<`, `>ABS+PC<`, `>PC<`, `>PS<`, `>HIPS<`, `>PP<`, `>PVC<`, `>PE<`, `>HDPE<`, `>LDPE<`, `>PET<` |

### Model performance

Accuracy on the held-out test split (15% of the dataset, not used in training):

| Model | Test images | Accuracy |
|---|---|---|
| Stage 0: material | 1,552 | 93.9% |
| Stage 1: plastic item | 1,149 | 95.6% |

Per-class precision and recall are in [reform_results/stage0_test_report.txt](reform_results/stage0_test_report.txt) and [reform_results/stage1_test_report.txt](reform_results/stage1_test_report.txt). The most common remaining error is plastic predicted as metal.

## Getting started

Requires Python 3.11. An NVIDIA GPU with CUDA speeds up training but is not needed to run the app.

```bash
git clone https://github.com/rujopujo/reform.git
cd reform

python -m venv .venv
.venv\Scripts\Activate.ps1        # Windows PowerShell
# source .venv/bin/activate       # Linux/macOS

pip install -r requirements.txt
```

### Run the web app (FastAPI)

```bash
python -m uvicorn server:app --host 127.0.0.1 --port 7860 --reload
```

Open http://127.0.0.1:7860. The front end in `static/` is a progressive web app: it can be installed to a phone or desktop home screen and caches its assets for offline loading.

### Use it from a phone

The tunnel scripts start the FastAPI server and expose it over HTTPS through a Cloudflare quick tunnel (`trycloudflare.com`), so a phone camera can be used without port forwarding:

```bat
scripts\start_tunnel.bat
```

```powershell
.\scripts\start_tunnel.ps1
```

See [docs/PWA_CLOUDFLARE_GUIDE.md](docs/PWA_CLOUDFLARE_GUIDE.md) for installing the app on iOS and Android.

### Run the Streamlit app

```bash
streamlit run app.py
```

Open http://localhost:8501. This is the same app that runs at [reform-ai.streamlit.app](https://reform-ai.streamlit.app).

### Docker

```bash
docker build -t reform-ai .
docker run -p 7860:7860 reform-ai
```

[docs/DEPLOYMENT_GUIDE.md](docs/DEPLOYMENT_GUIDE.md) covers deploying the container to Hugging Face Spaces.

## API

The FastAPI server publishes interactive OpenAPI docs at `/docs`.

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/` | Web app (`static/index.html`) |
| `GET` | `/manifest.webmanifest` | PWA manifest |
| `GET` | `/sw.js` | Service worker |
| `GET` | `/api/health` | Server status, whether each model is loaded, and class lists |
| `POST` | `/api/step1-classify` | Stage 0 and Stage 1 classification with Grad-CAM overlays |
| `POST` | `/api/step2-ocr` | Resin-code OCR, fuzzy match and polymer lookup |

Both `POST` endpoints accept either a multipart `file` upload or an `image_data` form field holding a base64 data URL.

## Training

### Add images

`scripts/add_images.py` copies new photos into the dataset and splits them 70/15/15 into train, validation and test:

```bash
python scripts/add_images.py --source "C:/path/to/my_keyboards" --device "keyboard"
python scripts/add_images.py --status    # class counts per split
```

### Train

The shipped models were trained with `scripts/train_full.py`, using MobileNetV2 transfer learning with class weights for the imbalanced classes. Settings are in the `CONFIG` block at the top of the file, and the comment there records the recipe used for the current models. A run replaces the files in `models/`, and the previous models are backed up to `models_backup/` first. `scripts/train_dryrun.py` is a timing run of the same pipeline; it writes to `models/_dryrun/` and never touches the real models.

```bash
python scripts/train_full.py
```

The same pipeline is available as a notebook in `notebooks/train_pipeline.ipynb`.

`scripts/train_models.py` is a simpler command-line trainer:

```bash
python scripts/train_models.py --stage 1     # or --stage 0, --stage all
```

`notebooks/backbone_comparison.ipynb` compares MobileNetV2, EfficientNetB0 and MobileNetV3Large; the results are in [models/model_comparison.json](models/model_comparison.json). The full data-collection and training procedure is in [docs/TRAINING_WORKFLOW.md](docs/TRAINING_WORKFLOW.md); training history is in [reform_results/training_notes.md](reform_results/training_notes.md).

Do not set `tf.data.Options().deterministic = False` in any training pipeline. `image_dataset_from_directory` pairs images with labels through a parallel map, and non-deterministic ordering mislabels the training data.

## Repository layout

```text
reform/
├── src/
│   ├── server.py               FastAPI backend and REST API
│   ├── app.py                  Streamlit app
│   └── gradcam.py              Grad-CAM heatmaps
├── static/                     Web front end (PWA): index.html, style.css, app.js,
│                               manifest.webmanifest, sw.js, icons/
├── scripts/
│   ├── train_full.py           Training script for the shipped models
│   ├── train_dryrun.py         Timing run (writes to models/_dryrun)
│   ├── train_models.py         Command-line trainer
│   ├── add_images.py           Dataset ingestion and splitting
│   ├── download_datasets.py    Kaggle dataset downloader
│   ├── organise_dataset.py     Class mapping and folder layout
│   ├── check_data.py           Dataset checks
│   ├── prep_images.py          Image preparation
│   ├── crop_yolo.py            Crops objects from YOLO-labelled images
│   ├── eval_test.py            Test-split evaluation
│   ├── check_env.py            Environment and GPU check
│   └── start_tunnel.bat/.ps1   Server and Cloudflare tunnel launchers
├── data/
│   ├── stage0/, stage1/        Train, validation and test images
│   ├── knowledge_base.json     Item and polymer data: BFR risk, hazards, handling, reuse, regulation
│   ├── nonplastic_routes.json  Recovery routes for metal, PCBs, glass and batteries
│   └── dataset_summary.json    Dataset statistics
├── models/
│   ├── stage0_model.keras      Material classifier (9.6 MB)
│   ├── stage1_model.keras      Plastic item classifier (9.6 MB)
│   ├── stage0_classes.json, stage1_classes.json
│   └── model_comparison.json   Backbone comparison
├── reform_results/             Test reports, training log and notes
├── notebooks/
│   ├── train_pipeline.ipynb    Notebook version of train_full.py
│   └── backbone_comparison.ipynb  MobileNetV2 vs EfficientNetB0 vs MobileNetV3Large
├── docs/                       Training workflow, deployment and PWA/tunnel guides
├── server.py, app.py           Entry points (delegate to src/)
├── Dockerfile
├── requirements.txt            Python dependencies
├── packages.txt                System packages for cloud deployment
└── LICENSE
```

## Disclaimer

ReForm's output is guidance only. Hazard and regulation notes refer to India's E-Waste (Management) Rules 2022 and Extended Producer Responsibility (EPR) requirements; check current local regulations and consult an authorised e-waste recycler before handling hazardous components.

## License

[MIT](LICENSE)
