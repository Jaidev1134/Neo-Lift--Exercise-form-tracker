# Project Progress

## Current snapshot — 28 November 2026

The current analyzer (`analyze_workout.analyze_video`) is integrated into the Flask app and is the Model 4 implementation used in the saved frontend comparison. It processes uploaded/sample videos offline and returns an annotated video and summary.

| Measure | Latest saved result |
|---|---:|
| Dataset | 35 labeled clips |
| Model 4 exact rep counts | 32/35 (91.43%) |
| Model 4 rep-count MAE | 0.0857 |
| Assigned test subset rep count | 5/5; subset was inspected during development |
| Stance classification | 34/35 (97.14%) |
| Camera-view classification | 34/35 (97.14%) |
| Model 4 mean processing time | 27.514 s/clip |

The five assigned test clips are not an untouched holdout. Models 1–3 in the saved comparison are reused baseline results by video ID; their timing values are historical and are not directly comparable to Model 4's new timings. Full metrics and failed clips are in [`outputs/calibration/four_model_frontend_35_metrics.txt`](outputs/calibration/four_model_frontend_35_metrics.txt). The architecture is documented in [`engineering.md`](engineering.md) and illustrated in [`outputs/model4_architecture.png`](outputs/model4_architecture.png).

## Implemented components

- **Video analysis:** OpenCV frame decoding and letterbox border detection; MediaPipe Pose Landmarker processing in video mode; brief pose-gap continuity handling.
- **Geometry estimates:** standing-scale normalization, sumo/conventional classification using stored KNN data, and camera-view classification using stored SVM data plus shoulder-order logic.
- **Bar/plate tracking:** setup-frame and target initialization, pose-guided motion paths, bounded local NCC matching, and an optional YOLO plate-analysis fallback.
- **Repetition counting:** `STANDBY`, `PULL`, `LOCKOUT`, `LOWER`, and `FLOOR_PAUSE` states with scaled thresholds, duration checks, pose corroboration, and end-of-video finalization.
- **Outputs:** annotated video, rep/view/stance summary, processing time, tracking-source information and sampled coaching/angle data.
- **Web app:** Flask upload and sample routes, media serving, video download, optional Gemini chat, and configurable upload size up to 500 MB.
- **Artifacts:** current four-model comparison in `outputs/calibration/`; research-style architecture diagram in `outputs/model4_architecture.png`.

## Comparison results

| Model | Exact matches | Accuracy | MAE (reps) |
|---|---:|---:|---:|
| MediaPipe wrist proxy | 15/35 | 42.86% | 1.0571 |
| Lucas–Kanade optical flow | 17/35 | 48.57% | 1.1143 |
| Naive global NCC | 18/35 | 51.43% | 1.2000 |
| NEO-LIFT frontend (Model 4) | 32/35 | 91.43% | 0.0857 |

Model 4's three rep-count misses are `v19_sumo_front_1.mp4`, `v22_conventional_front_1.mp4`, and `v23_conventional_front_1.mp4`; each was under-counted from 1 to 0. Its stance miss is `v29_sumo_front9.mp4` (sumo predicted conventional); its camera-view miss is `v34_sumo_side_6.mp4` (side predicted front). These are filename-label disagreements, not frame-level localization diagnoses.

## Next priorities

1. Collect a genuinely independent evaluation set and freeze code before scoring it.
2. Add frame-level plate/bar center labels to measure tracking localization error.
3. Report subgroup performance and repeat timing tests on documented hardware.
4. Keep future artifacts, split manifests, model weights and dependency versions together for reproducibility.
