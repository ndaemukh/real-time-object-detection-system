# Real-Time Object Detection System

## Problem

Analyze scene attention in images or webcam captures, benchmark the fallback honestly, and keep YOLO as an optional semantic-upgrade path.

## Data

The default real-image path uses sample images in:

```text
data/raw/images/*.jpg
```

Run `python scripts/bootstrap_open_data.py --overwrite` from the repo root to download the sample images. Install `ultralytics` and set `OBJECT_DETECTION_USE_YOLO=1` to enable YOLO inference with `yolov8n.pt`; otherwise the app uses a local saliency-region detector over the real uploaded images.

Refresh the optional semantic benchmark from the repo root with:

```powershell
python scripts/bootstrap_optional_runtimes.py --yolo --benchmark-yolo
```

## Run

```powershell
pip install -r requirements.txt
$env:PYTHONPATH="src"
python -m object_detection.cli all
python app.py
```

## Results

- Current fallback benchmark across `6` fixed cases: `mean_proposals_per_image = 4.0`, `mean_count_error = 0.333`, `mean_best_box_coverage_iou = 0.270`, `estimated_fps = 4.2`.
- The default app now treats the local-first path as a scene-attention studio: annotated proposals, attention heatmaps, ranked crop galleries, and benchmark-case drilldowns all ship on the base install.
- The strongest first-run path is to review the local benchmark and attention evidence first, then open the optional YOLO comparison only as a semantic-upgrade check.
- Optional YOLO benchmark now runs in a separate helper process on this machine, clears the promotion thresholds, and writes its own comparison artifacts without overwriting the canonical fallback evidence.
- The current saved comparison artifact was refreshed on `2026-05-24` across the fixed `6` benchmark cases, so the launcher, README, and browser demo all point at the same evidence.
- Current YOLO comparison result: `coverage_gain = +0.341`, `count_error_delta = +0.333`, `semantic_label_match_rate = 1.00`, so the semantic upgrade path is promotable when the opt-in runtime is enabled.
- The browser now reads the semantic-upgrade story from that saved comparison artifact first, then shows whether the live YOLO runtime is active in the current process as secondary context.
- The exported benchmark reports detector mode, case-level count error, proposal surplus, best-box coverage IoU, latency, and annotated sample previews.
- The plain Python HTML browser app now centers the stronger honest story: scene attention, coverage evidence, case-level upgrade deltas, and benchmark understanding before semantic upgrades.

## Limitations

- The local fallback is intentionally non-semantic; it highlights salient regions rather than semantic class names.
- YOLO labels and stronger detections require a working `ultralytics` plus `torch` install and the `OBJECT_DETECTION_USE_YOLO=1` opt-in flag; on this machine the opt-in path is isolated into a helper process to avoid torch import-order instability.
- The bundled benchmark is intentionally tiny and meant for portfolio evidence, not production camera benchmarking.

## Demo Asset

![Real-Time Object Detection System demo asset](data/research/demo-card.svg)
