# ReForm

[![Live demo](https://img.shields.io/badge/Streamlit-reform--ai.streamlit.app-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)](https://reform-ai.streamlit.app)
[![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python&logoColor=white)](https://python.org)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.15-FF6F00?style=flat-square&logo=tensorflow&logoColor=white)](https://tensorflow.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115-009688?style=flat-square&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg?style=flat-square)](LICENSE)

ReForm helps people get electronic waste to the right place. Take a photo of an item and ReForm identifies the material and the item, flags hazards such as batteries and flame-retardant (BFR) plastics, reads the moulded resin code to confirm the plastic, and lists the nearest recyclers authorised under India's E-Waste (Management) Rules. Every scan and drop-off is counted, so the effect can be measured.

Live demo: [reform-ai.streamlit.app](https://reform-ai.streamlit.app)

## The problem

A large share of household e-waste in India goes to informal scrap dealers instead of authorised recyclers, where plastics may be burned and circuit boards acid-stripped for metal. People who want to do the right thing face three gaps: they don't know what an item is made of, they don't know which parts are hazardous, and they don't know where the nearest authorised recycler is. ReForm closes all three from one photo, on a phone, without needing a connection.

## What it does

- **Identifies the item.** Two image classifiers sort the photo by material (plastic, metal, circuit board, glass screen, battery) and, for plastics, by item type.
- **Flags hazards.** Batteries, circuit boards and plastics likely to contain brominated flame retardants get handling and safety rules.
- **Confirms the plastic.** A photo can't tell ABS, PC and HIPS apart, so ReForm reads the moulded ISO 11469 resin code (`>ABS<`, `>PC+ABS<`, …) with OCR.
- **Says where to take it.** All 569 authorised dismantlers and recyclers from the Central Pollution Control Board (CPCB) list, searchable by distance or state, with a map link.
- **Works offline.** Both classifiers also run in the browser with TensorFlow.js. The photo never leaves the phone, and identification and the recycler list keep working without a connection.
- **Measures impact.** Scans, hazardous items flagged and drop-offs at authorised recyclers are counted on a dashboard. Events recorded offline upload when the connection returns.
- **Knows when it isn't sure.** Blank or tiny photos are rejected, dark or blurry ones get a warning, and confidence is calibrated so that "70% sure" means what it says.

## How it works

```text
Item photo
    │
    ▼
Quality check: reject blank or tiny photos, warn if dark or blurry
    │
    ▼
Stage 0: material classifier (EfficientNetV2-B0, 6 classes, calibrated, 70% threshold)
    ├─► metal, PCB, glass_screen, battery ──► recovery route from data/nonplastic_routes.json
    │
    ▼ plastic
Stage 1: item classifier (EfficientNetV2-B0, 7 classes, calibrated)
    │     low confidence or "unknown" falls back to other_plastic
    ▼
Resin-code photo (optional, needs the server)
    │     OpenCV (crop, CLAHE, adaptive threshold) → EasyOCR → fuzzy match
    ▼
Result from data/knowledge_base.json
    ├── polymer (estimated from the item, or confirmed by the resin code)
    ├── BFR risk, hazards, handling and reuse guidance
    └── nearest authorised recyclers (data/recyclers.json) ──► drop-off recorded in the impact log
```

The web app chooses where to run the classifiers. Online, it uses the server, which also returns a Grad-CAM heatmap showing which part of the photo the model relied on. Offline, when the server is unreachable, or when **On-device** is switched on, it runs the same models in the browser.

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
| Stage 0: material | 1,552 | 96.7% |
| Stage 1: plastic item | 1,149 | 98.6% |

Both models are EfficientNetV2-B0, fully fine-tuned. They replaced MobileNetV2 models that scored 93.9% and 95.6% on the same split; the switch halved the errors (Stage 0: 95 to 51 wrong, Stage 1: 51 to 16). Per-class precision and recall are in [reform_results/stage0_test_report.txt](reform_results/stage0_test_report.txt) and [reform_results/stage1_test_report.txt](reform_results/stage1_test_report.txt). The most common remaining errors are plastic confused with unknown objects, and plastic predicted as metal.

**Calibration.** Training with label smoothing leaves the raw confidence under-stated. `scripts/calibrate.py` fits a temperature on the validation split (results in [models/calibration.json](models/calibration.json)):

| Model | Calibration error before → after | Share of test photos above 70% | Accuracy on those |
|---|---|---|---|
| Stage 0: material | 7.1% → 1.2% | 96.9% | 98.1% |
| Stage 1: plastic item | 8.1% → 0.6% | 99.4% | 98.8% |

**On-device models.** The TensorFlow.js models store weights as float16 (12 MB each). Run in the browser on the same test split, with the same preprocessing and calibration as the app:

| Model | Server (Keras) | On device (TensorFlow.js) |
|---|---|---|
| Stage 0: material | 96.7% | 96.6% (1,500 / 1,552) |
| Stage 1: plastic item | 98.6% | 98.6% (1,133 / 1,149) |

None of the 1,552 Stage 0 test photos was rejected by the quality check; 36 (2.3%) got a dark or blurry warning. Classification takes about 30 ms per photo in a desktop browser (WebGL); phones are several times slower.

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
| `GET` | `/api/health` | Server status, whether each model is loaded, class lists, calibration and recycler count |
| `POST` | `/api/step1-classify` | Quality check, then Stage 0 and Stage 1 classification with calibrated confidence and Grad-CAM overlays. A rejected photo returns `"rejected": true` with the reasons. |
| `POST` | `/api/step2-ocr` | Resin-code OCR, fuzzy match and polymer lookup |
| `GET` | `/api/bundle` | Class names, calibration, quality thresholds and the knowledge base, for on-device use |
| `GET` | `/api/recyclers` | The CPCB recycler list with approximate coordinates |
| `POST` | `/api/impact` | Record a list of `scan`, `resin_confirmed` or `dropoff` events |
| `GET` | `/api/impact/summary` | Totals for the impact dashboard |

`/api/step1-classify` and `/api/step2-ocr` accept either a multipart `file` upload or an `image_data` form field holding a base64 data URL.

## Privacy

- On-device mode never uploads the photo.
- The nearest-recycler search runs in the browser; the user's location is not sent to the server.
- The impact log stores only what was identified and what the user did with it: no photos, locations, IP addresses or device identifiers. It lives in `instance/impact.db` (set `REFORM_IMPACT_DB` to change the path).

## Measuring impact

The dashboard and `GET /api/impact/summary` report:

| Measure | What it shows |
|---|---|
| Items identified | Scans, split by material and item |
| Drop-off rate | Share of identified items the user marked as taken to an authorised recycler |
| Hazardous items flagged | Batteries, circuit boards and high-BFR plastics caught before disposal |
| Flame-retardant plastics flagged | Plastics with medium or higher BFR risk |
| Polymers confirmed by resin code | Plastics whose type was confirmed rather than estimated |
| Scans on device | Scans that ran offline or without uploading the photo |

Drop-offs are self-reported: the user taps **I dropped it off** next to a recycler.

## Recycler data

[data/recyclers.json](data/recyclers.json) is built from CPCB's *List of Dismantlers/Recyclers as per the authorisation issued by SPCBs/PCCs* (as on 08-06-2023). All 569 entries were extracted, and the per-state counts match the counts printed in the source. Coordinates are approximate: each entry is placed at its PIN code area, district or town centre using OpenStreetMap, and 37 entries could only be placed at the state level. The app shows this precision next to each distance. Check with the recycler before visiting; the list changes as authorisations are granted and expire.

## Training

### Add images

`scripts/add_images.py` copies new photos into the dataset and splits them 70/15/15 into train, validation and test:

```bash
python scripts/add_images.py --source "C:/path/to/my_keyboards" --device "keyboard"
python scripts/add_images.py --status    # class counts per split
```

### Train

The shipped models were trained with `scripts/train_effnet.py`: EfficientNetV2-B0 (ImageNet weights), a few epochs on the new classifier head, then the whole network fine-tuned with AdamW, warm-up and cosine decay, label smoothing 0.1, square-root class weights, and random-resized crops, flips, rotations and colour jitter. Each model trains in about 10 minutes on a 6 GB laptop GPU. TensorFlow 2.15 has no GPU support on native Windows, so on Windows run it in Docker:

```bash
docker run --gpus all --rm -v "%cd%":/work -w /work tensorflow/tensorflow:2.15.0-gpu \
    bash -c "pip install -q 'numpy<2' 'scikit-learn<1.6' && python scripts/train_effnet.py --stage 0 1"
```

Results go to `models/candidates/effnetv2b0/` and never touch the shipped models. To ship a candidate, then regenerate calibration, the browser models and the web app's copy:

```bash
python scripts/install_candidate.py effnetv2b0   # backs up models/ to models_backup/ first
python scripts/calibrate.py
python scripts/export_tfjs.py                    # needs tensorflowjs; see the script for setup
python scripts/build_web_bundle.py
```

The earlier MobileNetV2 pipeline is still in `scripts/train_full.py` (and `notebooks/train_pipeline.ipynb`); `scripts/train_models.py` is a simpler command-line trainer for it.

`notebooks/backbone_comparison.ipynb` compares MobileNetV2, EfficientNetB0 and MobileNetV3Large; the results are in [models/model_comparison.json](models/model_comparison.json). The full data-collection and training procedure is in [docs/TRAINING_WORKFLOW.md](docs/TRAINING_WORKFLOW.md); training history is in [reform_results/training_notes.md](reform_results/training_notes.md).

Do not set `tf.data.Options().deterministic = False` in any training pipeline. `image_dataset_from_directory` pairs images with labels through a parallel map, and non-deterministic ordering mislabels the training data.

## Tests

```bash
python -m unittest discover tests
```

## Repository layout

```text
reform/
├── src/
│   ├── server.py               FastAPI backend and REST API
│   ├── app.py                  Streamlit app
│   ├── reform_core.py          Quality checks, calibration, recycler search, impact log
│   └── gradcam.py              Grad-CAM heatmaps
├── static/                     Web front end (PWA)
│   ├── app.js                  UI, recycler finder, impact dashboard
│   ├── ondevice.js             In-browser classification (TensorFlow.js)
│   ├── sw.js                   Service worker: offline caching of the app, models and data
│   └── models/                 TensorFlow.js versions of both models
├── scripts/
│   ├── train_effnet.py         Training script for the shipped models (EfficientNetV2)
│   ├── install_candidate.py    Ships a trained candidate into models/
│   ├── train_full.py           Earlier MobileNetV2 training pipeline
│   ├── train_dryrun.py         Timing run of train_full.py (writes to models/_dryrun)
│   ├── train_models.py         Command-line trainer
│   ├── add_images.py           Dataset ingestion and splitting
│   ├── download_datasets.py    Kaggle dataset downloader
│   ├── organise_dataset.py     Class mapping and folder layout
│   ├── check_data.py           Dataset checks
│   ├── prep_images.py          Image preparation
│   ├── crop_yolo.py            Crops objects from YOLO-labelled images
│   ├── eval_test.py            Test-split evaluation
│   ├── calibrate.py            Fits confidence calibration (models/calibration.json)
│   ├── export_tfjs.py          Converts the models to TensorFlow.js
│   ├── build_web_bundle.py     Copies models and offline data into web/public
│   ├── check_env.py            Environment and GPU check
│   └── start_tunnel.bat/.ps1   Server and Cloudflare tunnel launchers
├── data/
│   ├── stage0/, stage1/        Train, validation and test images
│   ├── knowledge_base.json     Item and polymer data: BFR risk, hazards, handling, reuse, regulation
│   ├── nonplastic_routes.json  Recovery routes for metal, PCBs, glass and batteries
│   ├── recyclers.json          Authorised recyclers (CPCB list) with approximate coordinates
│   └── dataset_summary.json    Dataset statistics
├── models/
│   ├── stage0_model.keras      Material classifier (9.6 MB)
│   ├── stage1_model.keras      Plastic item classifier (9.6 MB)
│   ├── stage0_classes.json, stage1_classes.json
│   ├── calibration.json        Temperature calibration and its test results
│   └── model_comparison.json   Backbone comparison
├── reform_results/             Test reports, training log and notes
├── notebooks/
│   ├── train_pipeline.ipynb    Notebook version of train_full.py
│   └── backbone_comparison.ipynb  MobileNetV2 vs EfficientNetB0 vs MobileNetV3Large
├── docs/                       Training workflow, deployment and PWA/tunnel guides
├── tests/                      Unit tests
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
