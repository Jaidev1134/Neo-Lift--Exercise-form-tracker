# NEO-LIFT CV: Deadlift Video Analysis with Pose-Aware Bar Tracking

## Abstract

NEO-LIFT CV is an offline computer-vision system for analyzing deadlift videos. It combines MediaPipe pose landmarks, body-geometry estimates of stance and camera view, pose-guided and local image-tracking routes, and an optional YOLO plate detector. A cyclic hysteresis state machine counts repetitions, while the application renders an annotated video and returns summary measurements through Flask. In the saved 35-clip comparison, the current frontend analyzer matched filename rep counts on 32 clips (91.43%; MAE 0.0857). It reached 34/35 agreement on both stance and camera-view labels. The assigned five-clip subset scored 5/5 for repetitions but was examined during development and is not an untouched holdout. These results describe this curated set only; no frame-level bar-position ground truth or external validation is available.

**Keywords:** deadlift analysis, MediaPipe, object tracking, repetition counting, computer vision, pose estimation.

## 1. Problem and scope

Deadlift video contains both human motion and equipment motion. Pose estimation can localize joints but does not directly measure the bar. Wrist movement is an imperfect proxy because the wrist and bar can move differently, and hands may be occluded. Image tracking can follow equipment, but weak matches and visual clutter may produce incorrect trajectories. Repetition counting must also handle floor pauses, variable tempo, lockout, and descent.

This project explores a practical combination of pose and image signals in a Flask video-analysis workflow. Its scope is deadlift video from one camera. It does not provide markerless 3D kinematics, validated injury-risk assessment, or demonstrated live webcam coaching.

## 2. System architecture

The main entry point is `analyze_workout.analyze_video()`, called directly by Flask for uploaded videos. The stages are:

1. **Video preparation:** OpenCV reads frame timing/dimensions and detects likely letterbox borders from early frames.
2. **Pose extraction:** MediaPipe Tasks Vision Pose Landmarker processes video frames and extracts body landmarks. The likely lifter is selected when several poses are detected; brief pose gaps can reuse recent measurements.
3. **Geometry classification:** Shoulder, stance, grip and knee measurements are aggregated and normalized by estimated standing height. A serialized KNN predicts sumo versus conventional; an RBF SVM and shoulder-order rule estimate side, front or rear-angled camera view.
4. **Setup and target initialization:** The analyzer selects a plausible setup frame, estimates scale, and searches for a visible plate or uses a pose-anchored bar estimate.
5. **Adaptive tracking:** Probes select pose-guided motion or bounded local NCC matching. For configured fallback cases, the analyzer may invoke the optional YOLO plate-analysis code in `.candidate_velocity_lift/`; detection coverage and motion gates determine whether its path is accepted.
6. **Rep inference and rendering:** A five-state cyclic counter applies view-scaled displacement thresholds, duration checks, pose corroboration and terminal-rep finalization. OpenCV renders skeleton, target/trail, phase, repetition count and available measurements.
7. **Application output:** Flask stores the annotated video under `outputs/` and returns analysis fields and media paths.

See [`engineering.md`](engineering.md) for the implementation details and [`outputs/model4_architecture.png`](outputs/model4_architecture.png) for the architecture figure.

## 3. Evaluation method

The evaluation uses the 35 videos under `dataset_deadlift/`. Expected repetitions, stance and view are parsed from filenames. The comparison uses a deterministic stratified 30/5 split (seed `20261127`); the geometry classifiers are fit on the training split. The assigned test clips had been examined during development and tuning, so this split must not be treated as an untouched estimate of generalization.

Model 4 is a fresh run of `analyze_workout.analyze_video()`, the same analysis function called by Flask. Models 1–3 are reused by video ID from an earlier saved baseline comparison. Exact-count accuracy is the fraction of clips with an exact integer match. Macro precision, recall and F1 treat distinct repetition counts as classes; MAE is the mean absolute numeric rep-count error. The baseline timings are historical and are not directly comparable to the current Model 4 timings.

## 4. Results

### Repetition counts

| Model | Exact matches | Accuracy | Macro precision | Macro recall | Macro F1 | MAE (reps) |
|---|---:|---:|---:|---:|---:|---:|
| MediaPipe wrist proxy | 15/35 | 42.86% | 0.2836 | 0.1693 | 0.1919 | 1.0571 |
| Lucas–Kanade optical flow | 17/35 | 48.57% | 0.4694 | 0.2891 | 0.3565 | 1.1143 |
| Naive global NCC | 18/35 | 51.43% | 0.3056 | 0.2571 | 0.2767 | 1.2000 |
| **NEO-LIFT frontend (Model 4)** | **32/35** | **91.43%** | **0.8571** | **0.8367** | **0.8462** | **0.0857** |

Model 4's three repetition-count disagreements were `v19_sumo_front_1.mp4`, `v22_conventional_front_1.mp4`, and `v23_conventional_front_1.mp4`; each expected one rep and the analyzer returned zero. The 30/5 split yielded 27/30 exact matches on training clips and 5/5 on assigned test clips.

### Stance, camera view and runtime

| Measure | Accuracy | Macro precision | Macro recall | Macro F1 |
|---|---:|---:|---:|---:|
| Stance (sumo/conventional) | 97.14% | 0.9706 | 0.9737 | 0.9713 |
| Camera view (front/side) | 97.14% | 0.9783 | 0.9616 | 0.9689 |

The stance disagreement was `v29_sumo_front9.mp4` (expected sumo, predicted conventional). The camera-view disagreement was `v34_sumo_side_6.mp4` (expected side, predicted front). Mean Model 4 processing time was 27.514 seconds per clip, median 21.877 seconds, with mean throughput of 11.821 frames per second on the recorded run. Hardware and per-video conditions are not specified sufficiently for cross-system runtime comparison.

Complete per-video results, confusion matrices and method notes are in [`outputs/calibration/four_model_frontend_35_metrics.txt`](outputs/calibration/four_model_frontend_35_metrics.txt); the JSON and CSV companions contain the structured data.

## 5. Limitations

- The clips are a small curated set, and the assigned test videos were seen during development. Results are not an independent generalization estimate.
- Filename annotations provide clip-level counts and classes, not frame-level event times or bar-center coordinates.
- Rep-count agreement therefore does not quantify tracking localization error, velocity error, movement-quality validity, or clinical accuracy.
- Pose geometry and angles depend on visibility, camera alignment, resolution, occlusion and the pose estimator.
- The YOLO detector is an optional fallback and depends on a local external-project checkout. It is not used on every video.
- Models 1–3 were reused from an earlier run, while Model 4 was timed fresh; their processing-time values cannot be compared directly.
- Additional videos from new people, camera setups and gyms are needed before making broad performance claims.

## 6. Conclusion

The current analyzer combines pose geometry, adaptive tracking and temporal rep logic in an offline deadlift-video application. On the saved 35-clip set it achieved 32/35 exact rep-count matches and 34/35 stance and camera-view matches. The result is promising for this set, but the small, development-exposed evaluation and absence of frame-level tracking annotations limit what can be concluded. The next useful evaluation is a frozen-model run on a separately collected dataset with independent labels and a manually annotated bar/plate trajectory subset.
