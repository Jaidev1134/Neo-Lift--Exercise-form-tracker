# Dataset and Evaluation Notes

## Curated deadlift clips

The current evaluation dataset is `dataset_deadlift/`, containing 35 MP4 files. Ground-truth repetition count, stance and camera view are encoded in filenames and parsed by `calibrate_dataset.py`. The parser accepts the existing spelling variants `v29_sumo_front9.mp4` and `v30_convetional_front_1.mp4`; the source names have not been silently corrected.

| Property | Count |
|---|---:|
| Clips | 35 |
| Sumo | 19 |
| Conventional | 16 |
| Front view | 22 |
| Side view | 13 |
| 1 rep | 21 |
| 2 reps | 3 |
| 3 reps | 6 |
| 4 reps | 3 |
| 6 reps | 1 |
| 9 reps | 1 |
| Total labeled repetitions | 72 |

The seed-based stratified split assigns 30 videos to training and five to an assigned test subset. The current saved comparison's five assigned clips are IDs 6, 12, 21, 34 and 35. They scored 5/5 for Model 4 repetition count in that run, but had been examined during development and tuning. Therefore this subset is not an untouched holdout, and its result must not be presented as independent generalization performance.

## Saved four-model comparison

The 28 November 2026 comparison contains one row per video. Model 4 was freshly analyzed with `analyze_workout.analyze_video()`, the same analyzer called by Flask. Models 1–3 were reused by video ID from the saved legacy baseline comparison. The baseline times are historical and are not comparable to Model 4's fresh processing times.

| Model | Exact count matches | Exact-count accuracy | Rep-count MAE |
|---|---:|---:|---:|
| MediaPipe wrist proxy | 15/35 | 42.86% | 1.0571 |
| Lucas–Kanade optical flow | 17/35 | 48.57% | 1.1143 |
| Naive global NCC | 18/35 | 51.43% | 1.2000 |
| NEO-LIFT frontend (Model 4) | 32/35 | 91.43% | 0.0857 |

For Model 4, the saved stance labels are correct on 34/35 clips (97.14%) and camera-view labels on 34/35 clips (97.14%). Mean processing time is 27.514 seconds per clip; the median is 21.877 seconds. Full macro precision/recall/F1, confusion matrices, failure lists, and measurement definitions are in [`outputs/calibration/four_model_frontend_35_metrics.txt`](outputs/calibration/four_model_frontend_35_metrics.txt), with structured data in the adjacent JSON and CSV files.

## Data and metric limits

- Filename labels are the reference annotations for this comparison; they are not independently re-reviewed frame-by-frame annotations.
- Clips were inspected during development. The saved assigned test subset is not an untouched test set.
- Rep-count accuracy means the predicted integer equals the filename label. Macro P/R/F1 treat each distinct rep count as a class; MAE measures numeric rep-count error.
- The 35-clip set does not include frame-by-frame bar center labels. It cannot establish bar localization error or objective bar velocity accuracy.
- Stance/view scores measure agreement with filename labels on this same set. They do not validate biomechanical or clinical validity.
- Processing time depends on hardware, model load, video length, resolution and whether the optional YOLO path is invoked.

## Reproducing the artifacts

From the project root, run:

```powershell
python evaluate_four_models_35.py
python rerun_frontend_four_model_comparison.py
python format_four_model_metrics_tables.py
```

The first command regenerates the baseline summary consumed by the second. The second reruns the current analyzer on all 35 clips. The formatter only creates the sectioned review CSV from saved per-video rows. Outputs are written under `outputs/calibration/`.
