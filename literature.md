# Literature Review and Positioning

This review places NEO-LIFT among markerless pose estimation, image tracking, and repetition-counting methods. The project combines these ideas in an offline deadlift-video analyzer; the saved comparison is a small, development-set evaluation rather than a controlled scientific validation.

## Human pose estimation

Markerless pose systems estimate body keypoints from images and can support joint-angle and movement analysis. OpenPose introduced Part Affinity Fields for associating body parts in multi-person scenes (Cao et al., 2017). BlazePose was designed for efficient pose tracking on mobile devices (Bazarevsky et al., 2020). NEO-LIFT uses MediaPipe Tasks Pose Landmarker and extracts shoulder, hip, knee, ankle and wrist landmarks.

Pose estimates describe the person, not the barbell. Wrist motion is therefore only a proxy for bar motion and can diverge when grip changes, wrists flex, or hands are occluded. NEO-LIFT combines pose-derived geometry with image tracking and an optional plate detector. Its estimated joint angles remain single-camera measurements and are not 3D or clinical assessments.

## Visual tracking and equipment detection

Lucas–Kanade optical flow follows local image features between adjacent frames (Lucas & Kanade, 1981). Small errors can accumulate over a long sequence. Normalized cross-correlation (NCC) searches for an image patch with similar appearance; unrestricted search can select a visually similar background object. NEO-LIFT's primary analyzer uses pose-informed initialization and bounded local matching routes, rather than one global NCC search for every frame.

An optional YOLO plate detector and analysis path is loaded from the local `.candidate_velocity_lift/` checkout for selected fallback conditions. Track coverage and motion checks gate whether that path is accepted. This integration supplements the current analyzer; it is not run for every clip. The external project's summary and the code connection are documented in [`references/PROJECT_SUMMARIES.txt`](references/PROJECT_SUMMARIES.txt).

## Repetition counting

Periodicity methods such as RepNet count repeated visual patterns (Dwibedi et al., 2020). Deadlifts may contain long pauses, variable cadence, or a single repetition, so NEO-LIFT uses a thresholded cyclic state machine instead. Its `CyclicRepCounter` models `STANDBY`, `PULL`, `LOCKOUT`, `LOWER` and `FLOOR_PAUSE`, with view-scaled displacement thresholds, a minimum duration, optional pose corroboration and end-of-video finalization.

## Current comparison

| Method | Exact filename-count matches | Accuracy | Macro P | Macro R | Macro F1 | MAE (reps) |
|---|---:|---:|---:|---:|---:|---:|
| MediaPipe wrist proxy | 15/35 | 42.86% | 0.2836 | 0.1693 | 0.1919 | 1.0571 |
| Lucas–Kanade optical flow | 17/35 | 48.57% | 0.4694 | 0.2891 | 0.3565 | 1.1143 |
| Naive global NCC | 18/35 | 51.43% | 0.3056 | 0.2571 | 0.2767 | 1.2000 |
| NEO-LIFT frontend (Model 4) | 32/35 | 91.43% | 0.8571 | 0.8367 | 0.8462 | 0.0857 |

Model 4 stance accuracy is 34/35 (97.14%, macro F1 0.9713); camera-view accuracy is also 34/35 (97.14%, macro F1 0.9689). The assigned 5-video subset scored 5/5 on Model 4 rep count, but it was examined during development and tuning. Models 1–3 were reused by video ID from an earlier baseline run; their runtime records are historical. The results do not establish performance on new users or cameras, frame-level localization accuracy, or clinical validity. Full definitions and failure cases are in [`outputs/calibration/four_model_frontend_35_metrics.txt`](outputs/calibration/four_model_frontend_35_metrics.txt).

## References

1. Bazarevsky, V., Grishchenko, I., Raveendran, K., Zhu, T., Zhang, F., & Grundmann, M. (2020). *BlazePose: On-device Real-time Body Pose tracking*. arXiv:2006.10204.
2. Cao, Z., Simon, T., Wei, S. E., & Sheikh, Y. (2017). *Realtime multi-person 2D pose estimation using part affinity fields*. CVPR, 7291–7299.
3. Dwibedi, D., Aytar, Y., Tompson, J., Sermanet, P., & Zisserman, A. (2020). *Counting out time: Class agnostic video repetition counting in the wild*. CVPR, 10331–10341.
4. Fang, H. S., Xie, S., Tai, Y. W., & Lu, C. (2017). *RMPE: Regional multi-person pose estimation*. ICCV, 2334–2343.
5. Henriques, J. F., Rui, C., Martins, P., & Batista, J. (2015). *High-speed tracking with kernelized correlation filters*. IEEE TPAMI, 37(3), 583–596.
6. Lucas, B. D., & Kanade, T. (1981). *An iterative image registration technique with an application to stereo vision*. IJCAI, Vol. 81.
7. Lugaresi, C., et al. (2019). *MediaPipe: A Framework for Building Perception Pipelines*. arXiv:1906.08172.
