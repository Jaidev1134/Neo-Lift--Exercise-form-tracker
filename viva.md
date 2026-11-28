# NEO-LIFT Viva Voce Notes

Use the current saved comparison and explain its limits. Avoid presenting older 40-video/100% claims as current results. The analyzer is an offline video workflow, and the five assigned test clips were examined during development.

## Short project introduction

> NEO-LIFT CV analyzes deadlift videos using MediaPipe body landmarks, geometric estimates of stance and camera view, and adaptive bar or plate tracking. A five-state temporal counter estimates repetitions, and a Flask app returns an annotated video. On the saved 35-clip comparison, the current frontend matched filename rep counts on 32 clips (91.43%, MAE 0.0857). The assigned 5-clip subset scored 5/5, but it was seen during development, so that is not an untouched test result.

## Common questions

### 1. What problem does the project address?

Human pose estimation identifies body joints but not the barbell. A wrist-only proxy can drift from actual bar motion, while image trackers can lose the target or select a similar-looking background object. NEO-LIFT combines pose geometry and image-tracking signals to estimate a bar/plate path and count repetitions from video.

### 2. What does Model 4 mean in the comparison?

Model 4 is a fresh run of `analyze_workout.analyze_video()`, the same analyzer called by the Flask upload route. It uses MediaPipe, adaptive pose-guided/local template tracking, and may use the optional YOLO plate path when fallback conditions are met. The YOLO detector does not run on every clip.

### 3. What are the current results?

On 35 filename-labeled clips, Model 4 achieved 32/35 exact repetition counts (91.43%), MAE 0.0857 reps, macro precision 0.8571, macro recall 0.8367 and macro F1 0.8462. Stance and camera-view accuracy were each 34/35 (97.14%). Mean processing time was 27.514 seconds per clip on the saved run. Full details are in `outputs/calibration/four_model_frontend_35_metrics.txt`.

### 4. Can I call the 5/5 assigned test result independent validation?

No. The deterministic split assigns five videos to the test subset, and Model 4 matched their repetition counts 5/5 in this run. Those clips had been examined during development and tuning. The subset is not an untouched holdout, so it cannot support an independent generalization claim.

### 5. How are stance and camera view estimated?

The analyzer measures normalized shoulder, stance, grip and knee geometry from MediaPipe landmarks. A stored distance-weighted KNN predicts sumo/conventional style. A stored RBF SVM predicts side/front view, with shoulder-order logic able to label rear-angled view. These estimates are sensitive to pose visibility, foreshortening and camera alignment.

### 6. How does repetition counting work?

`CyclicRepCounter` transitions through `STANDBY`, `PULL`, `LOCKOUT`, `LOWER` and `FLOOR_PAUSE`. Thresholds are scaled by estimated body height and vary by camera orientation. A repetition normally needs sufficient duration and return-to-floor behavior; pose displacement can corroborate lockout. A terminal repetition may be finalized at end of video if it meets the terminal checks.

### 7. How is the bar or plate tracked?

The analyzer selects a plausible setup frame and initializes a target near a detected plate or a pose-anchored bar estimate. Probes choose pose-guided motion or bounded local NCC template matching. Motion-predicted local search helps constrain matches. A YOLO plate detector and analysis routine can provide a fallback trajectory for selected cases, subject to detection-coverage and movement gates.

### 8. Where does the YOLO detector come from?

The current code imports `pipeline.detect` and `pipeline.analyze` from the local `.candidate_velocity_lift/server` folder, with dependencies from `.candidate_velocity_lift/vendor` and weights from its `server/models/plate.pt`. This is a runtime connection. Removing the clone without replacing or removing that integration would disable the optional YOLO fallback.

### 9. Why are there four model rows, and what are the baselines?

The table compares a MediaPipe wrist proxy, Lucas–Kanade optical flow, unrestricted global NCC, and the current frontend analyzer. The first three are reused from an earlier comparison by video ID; Model 4 was freshly evaluated. The saved baseline runtimes are historical and should not be compared with Model 4's new timings.

### 10. What does MAE mean here?

Rep-count MAE is the average absolute difference between the predicted count and the integer count encoded in each filename. Exact-count accuracy is the fraction of clips whose counts match exactly. Macro precision, recall and F1 treat each distinct repetition count as a class; they are not event-detection scores.

### 11. What are the main failure cases?

The three Model 4 rep-count misses were `v19_sumo_front_1.mp4`, `v22_conventional_front_1.mp4`, and `v23_conventional_front_1.mp4` (each 1 expected, 0 predicted). The stance label was wrong for `v29_sumo_front9.mp4`; the camera-view label was wrong for `v34_sumo_side_6.mp4`. These are filename-label disagreements; without frame-level annotations, they do not identify the exact tracking failure mechanism.

### 12. What does the system output?

The analyzer returns repetition count, exercise/stance name, camera view, frame and video metadata, processing time, tracking source, sampled coaching/angle data and the annotated video path. Flask serves the result and video for browser viewing and download.

### 13. Is it real time?

No. The current web app processes an uploaded or sample video and returns the result after analysis. It is not a demonstrated live webcam system. The recorded mean was 27.514 seconds per clip and varied substantially with video and runtime conditions.

### 14. Does the project measure clinical form quality or true 3D joint angles?

No. Joint angles and view/stance labels are estimates derived from a single camera and pose landmarks. The project has no clinical validation and does not provide marker-based or calibrated multi-camera 3D motion capture.

### 15. What is the most important next step?

Freeze the analyzer and evaluate it on separately collected videos that were not used during development. Add independent labels and frame-level plate/bar center annotations so repetition, classification and tracking localization can be evaluated separately.

## Results to remember

| Model | Exact rep-count matches | Accuracy | MAE |
|---|---:|---:|---:|
| MediaPipe wrist proxy | 15/35 | 42.86% | 1.0571 |
| Lucas–Kanade | 17/35 | 48.57% | 1.1143 |
| Naive global NCC | 18/35 | 51.43% | 1.2000 |
| NEO-LIFT frontend (Model 4) | 32/35 | 91.43% | 0.0857 |

**Caveats:** the 35 clips were examined during development; Models 1–3 are reused legacy results; their timings are historical; filename count agreement is not frame-level bar tracking accuracy; and all single-camera geometry outputs are estimates.
