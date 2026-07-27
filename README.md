# End-to-End Waste Detection Using YOLOv5

A production-ready waste detection system built with **YOLOv5** and **Flask**. The application provides a full MLOps pipeline — from automated data ingestion through model training to real-time inference — served via a REST API.

---

## Table of Contents

- [Project Architecture](#project-architecture)
- [Pipeline Stages](#pipeline-stages)
- [API Endpoints](#api-endpoints)
- [Project Structure](#project-structure)
- [Configuration](#configuration)
- [How to Run Locally](#how-to-run-locally)
- [Tech Stack](#tech-stack)
- [Workflows (Development Order)](#workflows-development-order)
- [Windows Compatibility Notes](#windows-compatibility-notes)

---

## Project Architecture

```
User / Client
     │
     ▼
Flask REST API (app.py — port 8080)
     │
     ├── GET  /          → Serve frontend UI (index.html)
     ├── GET  /train     → Run full training pipeline
     ├── POST /predict   → Run inference on uploaded image (base64)
     └── GET  /live      → Run inference on webcam (source=0)
          │
          ▼
   TrainPipeline (training_pipeline.py)
          │
          ├── 1. DataIngestion    → Download dataset from Google Drive
          ├── 2. DataValidation   → Verify train/, valid/, data.yaml exist
          └── 3. ModelTrainer     → Train YOLOv5s, save best.pt
```

---

## Pipeline Stages

### Stage 1 — Data Ingestion
**File:** `wasteDetection/components/data_ingestion.py`

- Downloads the waste dataset zip from Google Drive using `gdown`
- Extracts the zip to `artifacts/data_ingestion/feature_store/`
- Returns a `DataIngestionArtifact` with paths to the zip and feature store

### Stage 2 — Data Validation
**File:** `wasteDetection/components/data_validation.py`

- Validates that the extracted dataset contains all required files:
  - `train/`
  - `valid/`
  - `data.yaml`
- Writes validation status to `artifacts/data_validation/status.txt`
- If valid, copies `data.zip` to the project root for the trainer

### Stage 3 — Model Training
**File:** `wasteDetection/components/model_trainer.py`

- Extracts `data.zip` to the project root using Python's `zipfile` module
- Reads `data.yaml` to get the number of classes (`nc`)
- Creates a custom YOLOv5s config (`yolov5/models/custom_yolov5s.yaml`) with the correct class count
- Runs YOLOv5 training:
  ```
  python train.py --img 416 --batch 16 --epochs 1
                  --data ../data.yaml
                  --cfg ./models/custom_yolov5s.yaml
                  --weights yolov5s.pt
                  --name yolov5s_results
                  --cache --workers 0
  ```
- Copies the best checkpoint to `yolov5/best.pt` and `artifacts/model_trainer/`
- Cleans up intermediate files (`train/`, `valid/`, `data.yaml`, `yolov5/runs/`)

---

## API Endpoints

| Method | Route | Description |
|--------|-------|-------------|
| `GET` | `/` | Serves the frontend (`templates/index.html`) |
| `GET` | `/train` | Triggers the full training pipeline (Data Ingestion → Validation → Training) |
| `POST` | `/predict` | Accepts a base64-encoded image, runs YOLOv5 detection, returns annotated image in base64 |
| `GET` | `/live` | Runs YOLOv5 detection on webcam feed (camera index 0) |

### `/predict` Request Format
```json
{
  "image": "<base64_encoded_image_string>"
}
```

### `/predict` Response Format
```json
{
  "image": "<base64_encoded_annotated_image_string>"
}
```

---

## Project Structure

```
End-to-end-Waste-Detection/
├── app.py                          # Flask application entry point
├── setup.py                        # Package setup (installs wasteDetection)
├── requirements.txt                # All Python dependencies
├── data/
│   └── inputImage.jpg              # Temp image used during inference
├── templates/
│   └── index.html                  # Frontend UI
├── yolov5/                         # YOLOv5 source
│   ├── detect.py                   # Inference script
│   ├── train.py                    # Training script
│   ├── models/
│   │   ├── yolov5s.yaml            # Base YOLOv5s architecture
│   │   └── custom_yolov5s.yaml     # Auto-generated with correct nc (at training time)
│   └── best.pt                     # Trained model (created after /train)
├── wasteDetection/
│   ├── components/
│   │   ├── data_ingestion.py       # Stage 1: Download & extract dataset
│   │   ├── data_validation.py      # Stage 2: Validate dataset structure
│   │   └── model_trainer.py        # Stage 3: Train YOLOv5 model
│   ├── pipeline/
│   │   └── training_pipeline.py    # Orchestrates all 3 training stages
│   ├── entity/
│   │   ├── config_entity.py        # Dataclass configs for each stage
│   │   └── artifacts_entity.py     # Dataclass artifacts returned by each stage
│   ├── constant/
│   │   ├── application.py          # APP_HOST, APP_PORT
│   │   └── training_pipeline/
│   │       └── __init__.py         # All training pipeline constants
│   ├── utils/
│   │   └── main_utils.py           # decodeImage, encodeImageIntoBase64, read_yaml_file
│   ├── logger/                     # Logging setup
│   └── exception/                  # Custom AppException class
└── artifacts/                      # Auto-created during training
    ├── data_ingestion/
    │   ├── data.zip
    │   └── feature_store/          # Extracted dataset (train/, valid/, data.yaml)
    ├── data_validation/
    │   └── status.txt
    └── model_trainer/
        └── best.pt                 # Copy of trained model weights
```

---

## Configuration

All training constants are in `wasteDetection/constant/training_pipeline/__init__.py`:

| Constant | Default Value | Description |
|----------|---------------|-------------|
| `ARTIFACTS_DIR` | `artifacts` | Root directory for all pipeline outputs |
| `DATA_DOWNLOAD_URL` | Google Drive URL | Dataset source |
| `DATA_VALIDATION_ALL_REQUIRED_FILES` | `["train", "valid", "data.yaml"]` | Required dataset files |
| `MODEL_TRAINER_PRETRAINED_WEIGHT_NAME` | `yolov5s.pt` | YOLOv5 pretrained backbone |
| `MODEL_TRAINER_NO_EPOCHS` | `1` | Number of training epochs |
| `MODEL_TRAINER_BATCH_SIZE` | `16` | Training batch size |

App server config is in `wasteDetection/constant/application.py`:

| Constant | Value |
|----------|-------|
| `APP_HOST` | `0.0.0.0` |
| `APP_PORT` | `8080` |

---

## How to Run Locally

### Prerequisites
- Python 3.7
- Anaconda / Miniconda

### Step 1 — Clone the repository

```bash
git clone https://github.com/RoshanMundekar/Waste-Detection-Using-Yolo-v5.git
cd Waste-Detection-Using-Yolo-v5
```

### Step 2 — Create and activate conda environment

```bash
conda create -n waste python=3.7 -y
conda activate waste
```

### Step 3 — Install dependencies

```bash
pip install -r requirements.txt
```

### Step 4 — Start the Flask server

```bash
python app.py
```

The server will start at: **http://localhost:8080**

### Step 5 — Train the model

Open your browser and navigate to:

```
http://localhost:8080/train
```

This will automatically:
1. Download the waste dataset from Google Drive
2. Validate the dataset structure (`train/`, `valid/`, `data.yaml`)
3. Train YOLOv5s for the configured number of epochs
4. Save the best model to `yolov5/best.pt`

> ⏱️ Training time depends on dataset size and hardware. On CPU, each epoch may take several minutes.

### Step 6 — Run Predictions

Once training completes, open the frontend at `http://localhost:8080` or send a `POST` request to `/predict` with a base64-encoded image.

---

## Tech Stack

| Component | Technology |
|-----------|------------|
| Object Detection | YOLOv5 (Ultralytics) |
| Web Framework | Flask + Flask-CORS |
| Dataset Download | gdown (Google Drive) |
| Deep Learning | PyTorch 1.13+ |
| Image Processing | OpenCV, Pillow |
| Data Serialization | PyYAML |
| Package Management | setuptools, pip |

---

## Workflows (Development Order)

When extending this project, always follow this order to avoid import/dependency errors:

1. `wasteDetection/constant/` — Update constants first
2. `wasteDetection/entity/` — Update config & artifact dataclasses
3. `wasteDetection/components/` — Update pipeline components
4. `wasteDetection/pipeline/` — Update pipeline orchestration
5. `app.py` — Update Flask routes if needed

---

## Windows Compatibility Notes

This project has been patched for full Windows compatibility:

| Issue | Fix Applied |
|-------|-------------|
| `unzip data.zip` (Linux-only) | Replaced with Python `zipfile.ZipFile` |
| `rm -rf` (Linux-only) | Replaced with `shutil.rmtree(ignore_errors=True)` |
| `cp` (Linux-only) | Replaced with `shutil.copy` |
| `BrokenPipeError` in DataLoader | Added `--workers 0` to YOLOv5 training command |
| Font download HTTP 308 redirect | Patched `check_font` in `yolov5/utils/general.py` to use `requests` |
