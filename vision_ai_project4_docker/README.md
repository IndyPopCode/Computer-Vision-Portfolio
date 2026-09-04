# Vision AI Portfolio Project (Creator's Overview)

This repository contains a small end-to-end Vision AI portfolio project I built to detect personal protective equipment (PPE) and safety violations on construction-like imagery. It includes data organization, model weights, an API server, minimal UI, and Docker support so you can run the whole system locally.

## High-level goals (from the creator)
- Build a lightweight, reproducible object-detection demo for PPE detection.
- Provide a simple API and tiny web UI for inference and exploration.
- Include training artifacts and instructions so results are repeatable.

## What's in this repo
- `main.py` — top-level entrypoint (development/testing). 
- `config.py` — runtime and configuration values.
- `api/` — the Flask/FastAPI-style server code (server.py).
- `core/` — core logic: `detector.py` (inference), `analytics.py` (evaluation/analytics).
- `weights/` — trained model files; `best.pt` is the default detector checkpoint used by the app.
- `training_archive/` — dataset splits, alternate weights, and past training runs.
- `data/` — helper script to fetch or organize datasets (`download_data.py`).
- `ui/` — a minimal `index.html` that demonstrates inference results.
- `Dockerfile` — container image for running the app.
- `requirements.txt` — Python dependencies used for development and the container.
- `logs/` — runtime logs and `safety_log.csv` with recorded detections/violations.

## Quickstart — run locally (recommended)
Prerequisites: Python 3.9+ and `pip` or Docker (either option works).

1) Using Docker (fastest, isolated):

```powershell
docker build -t vision-ai-app .
docker run -p 8000:8000 vision-ai-app
```

The container exposes the API/UI on port `8000` of your host. Point a browser to `http://localhost:8000` to open the UI.

2) Run locally with Python (dev):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python main.py
```

`main.py` will start the same API server as the Docker image; check `api/server.py` for the endpoint list and options.

## API & Usage
- The API server lives in `api/server.py`. Primary endpoints include:
  - `/predict` — POST an image and receive detection results (bounding boxes, classes, scores).
  - `/health` — simple readiness/health check.

Usage example (curl):

```bash
curl -X POST "http://localhost:8000/predict" -F "image=@/path/to/image.jpg"
```

The server returns JSON with detected classes, bounding boxes (xyxy), and confidence scores.

## Models, weights, and training
- I trained models and stored outputs under `training_archive/` and `weights/`. The repo includes `yolov8n.pt` and `yolo26n.pt` artifacts for reference and reproducibility.
- `weights/best.pt` is referenced by default by the inference code in `core/detector.py`.
- If you want to re-train, organize your dataset in YOLO format and use the training scripts or your preferred training loop. See `training_archive/Construction-Safety-1/data.yaml` for labels and dataset structure.

## Data
- Example dataset structure (part of `training_archive/Construction-Safety-1`):
  - `train/`, `valid/`, `test/` with `images/` and `labels/` (YOLO text labels).
- `data/download_data.py` contains helper logic to fetch or organize datasets; adapt it for your own dataset sources.

## Logs and safety tracking
- Runtime detections are appended to `logs/safety_log.csv`. Use `logs/violations/` to store per-run artifacts.

## Development notes & recommended edits (from the creator)
- Evaluate `core/analytics.py` for scripts used to compute precision/recall and detection summaries.
- `core/detector.py` is intentionally simple: it loads the checkpoint at `weights/best.pt` and performs inference with a small post-processing pipeline. If you swap models, update `config.py` or pass a runtime override.

## Troubleshooting
- If Docker container immediately exits, run it interactively to see logs: `docker run --rm -it -p 8000:8000 vision-ai-app`.
- If the model file is missing, place the desired `.pt` under `weights/` and ensure `config.py` points to it.

## Tests and validation
- There are no automated tests included. To validate locally, run inference on a few `training_archive/.../test/images` samples and inspect responses from `/predict`.

## Next steps and ideas
- Add unit/integration tests for the API and detector pipeline.
- Add a simple demo notebook that runs a few images through the model and visualizes boxes.
- Expand the UI to allow file upload and live camera feed.

---

If you'd like, I can also:
- Add a small demo notebook that runs inference on `training_archive/.../test` images.
- Add a `README` section with `docker-compose` for multi-service setups.

Created by: (You) — the project author. If you want me to personalize the tone or add your name, date, or contact info, tell me and I'll update the file.
