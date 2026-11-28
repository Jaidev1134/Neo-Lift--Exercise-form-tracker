# Engineering Architecture

This document describes the current Model 4 implementation in `analyze_workout.py` and its Flask integration. The matching research-style overview is [`outputs/model4_architecture.png`](outputs/model4_architecture.png), generated with [`build_model4_architecture.py`](build_model4_architecture.py).

## Processing pipeline

```mermaid
flowchart TD
    A[Input video] --> B[OpenCV decode and border detection]
    B --> C[MediaPipe Pose Landmarker]
    C --> D[Landmark and body geometry features]
    D --> E[Stance and camera-view estimates]
    E --> F[Setup frame, body scale and bar/plate target]
    F --> G[Select pose-guided or bounded local NCC tracking]
    G --> H{Configured fallback condition?}
    H -- Yes --> I[Optional YOLO plate analysis and quality gates]
    H -- No --> J[Use primary tracking path]
    I --> K[Selected trajectory and pose corroboration]
    J --> K
    K --> L[Five-state cyclic rep counter]
    L --> M[Joint angles and coaching samples]
    L --> N[Annotated video and result dictionary]
    M --> N
    N --> O[Flask response and media routes]
```

## 1. Video preparation and pose

`analyze_video()` opens the source with OpenCV, reads frame rate and dimensions, samples early frames to detect horizontal black borders, and crops likely letterbox areas. MediaPipe Tasks Vision runs `PoseLandmarker` in video mode with up to three poses per frame. A height/centrality score selects the likely lifter. The analyzer stores wrist, ankle, hip, shoulder, knee, visibility and landmark coordinates. Brief pose gaps reuse the last pose with an age marker; stale landmarks are excluded from current angle feedback.

The bundled task model is `form_check/pose_landmarker_lite.task`; `form_check/models.py` can download the model to the local user cache if the bundled copy is unavailable. Geometry models are stored in `form_check/deadlift_geometry_knn.json` and `form_check/deadlift_view_svm.json`.

## 2. Geometry, view and stance

The analyzer measures shoulder span, stance width, grip width and knee width, then normalizes selected ratios by an estimated standing body scale. The serialized KNN estimates deadlift style. The serialized RBF SVM predicts side versus front view; shoulder ordering can override the view as `REAR_ANGLED`. Outputs are `SIDE_PROFILE`, `FRONT_ANGLED` or `REAR_ANGLED`, plus sumo/conventional classification.

These are image-geometry estimates. Occlusion, foreshortening, camera alignment and pose error can change the result. The classifier's reported accuracy is measured on the same 35-clip labeled collection described in the saved comparison; it is not an external validation set.

## 3. Setup target and tracking routes

A plausible setup frame is selected from early frames using pose quality checks and wrist reach. The analyzer estimates body scale and searches a view-dependent region for a plate with Hough circles, falling back to a pose-anchored bar/plate estimate if necessary. Lift, lockout, floor and minimum-duration thresholds are scaled to the estimated body height and differ between side and front/angled views.

Initial probes select among a pose-guided wrist/bar path, pose-anchored path, and bounded local template matching using normalized cross-correlation (NCC). Local matching predicts a search center from recent motion and rejects weak matches. The exact route depends on the clip and analyzer options; there is no single fixed tracker used for every frame and video.

### Optional YOLO plate path

For configured front-view cases or when the primary probe finds no repetitions, the analyzer may call `_run_candidate_plate_analysis()`. It imports `pipeline.detect` and `pipeline.analyze` from `.candidate_velocity_lift/server` and uses dependencies from `.candidate_velocity_lift/vendor`; weights are loaded from `.candidate_velocity_lift/server/models/plate.pt`. The returned path must pass detection coverage and motion gates before it is selected. The project's own cyclic counter and pose displacement checks are used in the selected frontend path. This local checkout is currently required for the optional integration.

## 4. Repetition state machine

`CyclicRepCounter` transitions through:

```mermaid
stateDiagram-v2
    [*] --> STANDBY
    STANDBY --> PULL: displacement exceeds lift threshold
    FLOOR_PAUSE --> PULL: next pull begins
    PULL --> LOCKOUT: displacement reaches lockout threshold
    PULL --> FLOOR_PAUSE: long attempt returns to floor without lockout
    LOCKOUT --> LOWER: displacement drops from lockout
    LOWER --> FLOOR_PAUSE: returns to floor
    FLOOR_PAUSE --> [*]: end of clip
```

A repetition is normally committed after return to the floor if its duration and maximum pose displacement satisfy the configured gates. `finalize()` can also confirm a terminal rep at video end when the available pose travel verifies lockout. A YOLO-selected trajectory can supply rep intervals after its own tracking gates pass.

Typical configured values are view dependent: side profile uses lift/lockout/floor thresholds of `0.06/0.18/0.08 × standing_scale` and a 24-frame minimum; front/angled views use `0.05/0.12/0.06 × standing_scale` and an 18-frame minimum. These are implementation thresholds, not physical guarantees.

## 5. Angles, rendering and application interface

For recent, visible pose frames, the analyzer calculates hip, knee and back-lean angles from single-camera landmarks. It samples coaching features, renders the skeleton, target marker, tracking trail, phase, repetition count and available angle/bar measurements, then writes an annotated video. It returns a Python result dictionary including repetitions, view, exercise/stance, processing time, tracking source, coaching samples and output path.

`app.py` stages uploads under `uploads/`, calls `analyze_video()`, writes results under `outputs/`, and serves source/output media and downloads. The request limit is 500 MB. Web upload supports MP4, MOV, AVI, MKV, WEBM and M4V. Optional web transcoding uses `imageio-ffmpeg` to prepare H.264 output when requested by the app.

## Evaluation scope

The saved Model 4 comparison covers 35 filename-labeled clips. Exact rep-count agreement is 32/35 (91.43%) with MAE 0.0857 reps; stance and camera-view accuracy are each 34/35 (97.14%). The assigned five clips scored 5/5 on rep count but were viewed during development. No frame-level ground truth for bar center is included, so the comparison does not establish localization error or performance on new users and cameras. See [`outputs/calibration/four_model_frontend_35_metrics.txt`](outputs/calibration/four_model_frontend_35_metrics.txt).
