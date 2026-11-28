# Project Plan and Next Steps

## Current system

NEO-LIFT currently analyzes deadlift video offline. The Flask app calls the Model 4 analyzer in `analyze_workout.py`. It estimates pose geometry, stance and camera view, selects pose-guided/local image tracking routes, may use the optional YOLO plate fallback, counts repetitions with a five-state counter, and writes an annotated video.

The current saved 35-clip comparison is 32/35 exact filename rep counts (91.43%; MAE 0.0857). The assigned test subset is 5/5 on rep counts, but those five clips were inspected during development; it is not an untouched holdout. See [`outputs/calibration/four_model_frontend_35_metrics.txt`](outputs/calibration/four_model_frontend_35_metrics.txt) and the [Model 4 architecture diagram](outputs/model4_architecture.png).

## Completed work

- Implemented MediaPipe Pose Landmarker video processing and per-frame landmark storage.
- Added geometric features and serialized KNN/SVM classifiers for deadlift stance and camera view.
- Added setup-frame/target selection and multiple adaptive tracking routes, including an optional YOLO plate fallback connected to `.candidate_velocity_lift/`.
- Implemented the cyclic rep counter with scaled thresholds, duration checks, pose corroboration and terminal-rep finalization.
- Integrated video analysis into a Flask upload/sample workflow with annotated output, media serving and optional Gemini coaching.
- Saved the four-model result tables, structured JSON, per-video CSV, chart and comparison text under `outputs/calibration/`.
- Added a research-style Model 4 architecture diagram and its generator script.

## Recommended next work

1. **Independent evaluation:** collect and label new videos that are not used during development. Freeze the analyzer before running them and preserve an untouched test set.
2. **Tracking validation:** add frame-level bar/plate center annotations on a representative subset. Report localization error separately from repetition-count agreement.
3. **Robustness checks:** evaluate different camera distances, resolutions, lighting, occlusions, camera movement and plate visibility; report results by view and stance.
4. **Runtime characterization:** repeat processing-time measurements on named hardware and report per-clip conditions. Current baseline timings are historical and are not comparable to Model 4's fresh timings.
5. **Reproducibility:** retain the exact source code, model weights, dependency versions, split manifest, and outputs for each future evaluation run.

## Evaluation commands

From the project root:

```powershell
python evaluate_four_models_35.py
python rerun_frontend_four_model_comparison.py
python format_four_model_metrics_tables.py
```

The first command recreates the legacy baseline summary, the second reruns Model 4 over the 35-clip set, and the third formats the resulting per-video CSV into sectioned tables. These commands may overwrite the saved comparison artifacts. `calibrate_dataset.py` is a separate current-analyzer calibration run.

