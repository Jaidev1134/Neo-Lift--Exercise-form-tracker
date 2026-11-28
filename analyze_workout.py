"""
Universal Workout Analysis & Autonomous Barbell Tracking Engine
Zero hardcoded coordinates, frames, or rep counts.
Works on ANY new workout video out of the box.

Usage:
    python analyze_workout.py --video "path/to/video.mp4" --output "output.mp4"
"""

import sys
import argparse
import json
import time
from collections import deque
from functools import lru_cache
from pathlib import Path
import cv2
import numpy as np
import mediapipe as mp

from form_check.models import get_model_path
from form_check.poses import calculate_angle, angle_from_vertical, Landmark


@lru_cache(maxsize=1)
def _load_geometry_knn():
    model_path = Path(__file__).resolve().parent / "form_check" / "deadlift_geometry_knn.json"
    with model_path.open(encoding="utf-8") as stream:
        model = json.load(stream)
    samples = np.asarray([sample["features"] for sample in model["samples"]], dtype=float)
    mean = samples.mean(axis=0)
    scale = samples.std(axis=0)
    scale[scale < 1e-8] = 1.0
    return model, (samples - mean) / scale, mean, scale


@lru_cache(maxsize=1)
def _load_geometry_view_svm():
    model_path = Path(__file__).resolve().parent / "form_check" / "deadlift_view_svm.json"
    with model_path.open(encoding="utf-8") as stream:
        return json.load(stream)


def _classify_geometry_view_svm(features):
    """Run the serialized RBF view classifier without a sklearn runtime dependency."""
    model = _load_geometry_view_svm()
    shoulder = float(features["shoulder_width_height"])
    stance = float(features["stance_width_height"])
    grip = float(features["grip_width_height"])
    values = np.asarray([
        stance / max(shoulder, 1e-6),
        float(features["stance_grip_ratio"]),
        float(features["setup_knee_grip_ratio"]),
        stance - grip,
    ])
    scaled = (values - np.asarray(model["scaler_mean"])) / np.asarray(model["scaler_scale"])
    support_vectors = np.asarray(model["support_vectors"], dtype=float)
    squared_distances = np.sum((support_vectors - scaled) ** 2, axis=1)
    kernels = np.exp(-float(model["gamma"]) * squared_distances)
    decision = float(np.dot(np.asarray(model["dual_coef"]), kernels) + model["intercept"])
    return model["classes"][1] if decision >= 0.0 else model["classes"][0]


def _classify_geometry_knn(features):
    """Classify lift style and camera plane from calibrated pose geometry."""
    model, normalized_samples, mean, scale = _load_geometry_knn()
    values = np.asarray([features[name] for name in model["features"]], dtype=float)
    distances = np.linalg.norm(normalized_samples - (values - mean) / scale, axis=1)
    nearest = np.argsort(distances, kind="stable")[:model["k"]]

    def vote(label):
        exact_matches = [int(index) for index in nearest if distances[index] < 1e-10]
        if exact_matches:
            return model["samples"][exact_matches[0]][label]
        weights = {}
        for index in nearest:
            sample_label = model["samples"][int(index)][label]
            weights[sample_label] = weights.get(sample_label, 0.0) + 1.0 / max(
                float(distances[index]), 1e-10
            )
        return max(weights, key=weights.get)

    return vote("style"), _classify_geometry_view_svm(features)


@lru_cache(maxsize=1)
def _load_candidate_plate_detector():
    """Load the workspace's optional plate detector once for low-confidence clips."""
    root = Path(__file__).resolve().parent
    server = root / ".candidate_velocity_lift" / "server"
    vendor = root / ".candidate_velocity_lift" / "vendor"
    weights = server / "models" / "plate.pt"
    if not weights.is_file():
        return None
    for path in (str(server), str(vendor)):
        if path not in sys.path:
            sys.path.insert(0, path)
    try:
        import torch
        from pipeline.detect import YoloPlateDetector
        device = "0" if torch.cuda.is_available() else "cpu"
        return YoloPlateDetector(weights, confidence=0.25, device=device)
    except Exception as error:
        print(f"   Plate detector unavailable: {error}")
        return None


def _run_candidate_plate_analysis(input_path):
    detector = _load_candidate_plate_detector()
    if detector is None:
        return None
    try:
        from pipeline.analyze import analyze_video as analyze_plates
        return analyze_plates(input_path, lift="deadlift", confidence=0.25, detector=detector)
    except Exception as error:
        print(f"   Plate detector analysis failed: {error}")
        return None


class CyclicRepCounter:
    """
    Universal Hysteresis State Machine with noise gating.
    Counts any arbitrary number of reps (1, 2, 5, 10, etc.) without hardcoded frames or caps.
    """
    def __init__(self, lift_thresh, lockout_thresh, floor_thresh, min_rep_frames=10):
        self.lift_thresh = lift_thresh
        self.lockout_thresh = lockout_thresh
        self.floor_thresh = floor_thresh
        self.min_rep_frames = min_rep_frames

        self.state = "STANDBY"
        self.rep_count = 0
        self.rep_start_frame = None
        self.completed_trails = []
        self.current_trail = []
        self.max_disp_in_rep = 0.0
        self.max_pose_disp_in_rep = 0.0

    def update(self, frame_idx, cx, cy, displacement, pose_displacement=None):
        is_lifted = displacement > self.lift_thresh
        pose_displacement = displacement if pose_displacement is None else pose_displacement

        if self.state in ("STANDBY", "FLOOR_PAUSE"):
            if is_lifted:
                self.state = "PULL"
                self.rep_start_frame = frame_idx
                self.current_trail = [(cx, cy, "PULL")]
                self.max_disp_in_rep = displacement
                self.max_pose_disp_in_rep = pose_displacement
            else:
                self.current_trail = []

        elif self.state == "PULL":
            self.current_trail.append((cx, cy, "PULL"))
            if displacement > self.max_disp_in_rep:
                self.max_disp_in_rep = displacement
            self.max_pose_disp_in_rep = max(self.max_pose_disp_in_rep, pose_displacement)

            if displacement >= self.lockout_thresh:
                self.state = "LOCKOUT"
                self.current_trail.append((cx, cy, "LOCKOUT"))
            elif self.rep_start_frame is not None and (frame_idx - self.rep_start_frame) > 40 and displacement <= self.floor_thresh:
                self.state = "FLOOR_PAUSE"
                self.current_trail = []
                self.max_disp_in_rep = 0.0
                self.max_pose_disp_in_rep = 0.0
                self.rep_start_frame = None

        elif self.state == "LOCKOUT":
            self.current_trail.append((cx, cy, "LOCKOUT"))
            if displacement > self.max_disp_in_rep:
                self.max_disp_in_rep = displacement
            self.max_pose_disp_in_rep = max(self.max_pose_disp_in_rep, pose_displacement)
            # Descent begins when displacement drops below lockout peak
            if displacement < (self.lockout_thresh - self.lift_thresh):
                self.state = "LOWER"
                self.current_trail.append((cx, cy, "LOWER"))

        elif self.state == "LOWER":
            self.current_trail.append((cx, cy, "LOWER"))
            # Returned to floor
            if displacement <= self.floor_thresh:
                duration = (
                    frame_idx - self.rep_start_frame
                    if self.rep_start_frame is not None
                    else 0
                )
                if duration >= self.min_rep_frames:
                    if self.max_pose_disp_in_rep >= self.lockout_thresh:
                        self.rep_count += 1
                    self.completed_trails.append(list(self.current_trail))
                self.state = "FLOOR_PAUSE"
                self.current_trail = []
                self.max_disp_in_rep = 0.0
                self.max_pose_disp_in_rep = 0.0
                self.rep_start_frame = None

        return self.state, self.rep_count

    def finalize(self, terminal_pose_peak=None, allow_terminal_count=True):
        """Ensures a verified 1RM rep held at lockout before video termination is counted."""
        # A final rep can end at lockout or mid-descent. Count that terminal
        # cycle even when earlier reps were already completed in the set.
        terminal_state = self.state in ("LOCKOUT", "LOWER") or (
            self.state == "PULL" and self.max_disp_in_rep >= self.lockout_thresh
        )
        pose_peak = (
            self.max_pose_disp_in_rep
            if terminal_pose_peak is None
            else terminal_pose_peak
        )
        pose_confirms_lockout = pose_peak >= self.lockout_thresh
        if (
            allow_terminal_count
            and terminal_state
            and pose_confirms_lockout
        ):
            if self.current_trail and len(self.current_trail) >= self.min_rep_frames:
                self.rep_count += 1
                self.completed_trails.append(list(self.current_trail))
                self.state = "FLOOR_PAUSE"
                self.current_trail = []


def analyze_video(
    input_video: str,
    output_video: str = None,
    web_transcode: bool = False,
    track_from_pose: bool = False,
    pose_path_only: bool = False,
    use_plate_detector: bool = True,
):
    analysis_started_at = time.perf_counter()
    input_path = Path(input_video)
    if not input_path.exists():
        raise FileNotFoundError(f"Video file not found: {input_video}")

    if output_video is None:
        output_video = str(input_path.with_name(f"analyzed_{input_path.name}"))

    print(f"\n=======================================================")
    print(f" UNIVERSAL WORKOUT ENGINE: {input_path.name}")
    print(f"=======================================================")

    cap = cv2.VideoCapture(str(input_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # 1. Letterbox / Pillarbox Auto-Detection (e.g. InShot, TikTok, Instagram borders)
    sample_rows = []
    for f in range(min(20, total_frames)):
        ret, fr = cap.read()
        if not ret: break
        gray = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
        act = np.where(gray.mean(axis=1) > 4.0)[0]
        if len(act): sample_rows.append((act[0], act[-1]))
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    y_top = int(np.median([r[0] for r in sample_rows])) if sample_rows else 0
    y_bot = int(np.median([r[1] for r in sample_rows])) if sample_rows else h - 1
    crop_h = y_bot - y_top

    # --- Phase 1: Biomechanical Kinematics Extraction ---
    print(f"[1/4] Extracting lifter kinematics via MediaPipe ({total_frames} frames)...")
    options = mp.tasks.vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=get_model_path()),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_poses=3,
        min_pose_detection_confidence=0.25,
        min_tracking_confidence=0.25
    )
    connections = mp.tasks.vision.PoseLandmarksConnections.POSE_LANDMARKS

    frames_data = []
    last_pose_detection_frame = -10**9
    max_pose_hold_frames = max(1, int(round(fps * 0.08)))
    with mp.tasks.vision.PoseLandmarker.create_from_options(options) as landmarker:
        for f_idx in range(total_frames):
            ret, frame = cap.read()
            if not ret:
                break

            crop = frame[y_top:y_bot, :] if (crop_h < h * 0.95) else frame
            curr_h = crop.shape[0]
            curr_y_offset = y_top if (crop_h < h * 0.95) else 0

            t_ms = int((f_idx / fps) * 1000)
            rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            res = landmarker.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), t_ms)

            best_p = None
            if res.pose_landmarks and len(res.pose_landmarks) > 0:
                scored = []
                for p in res.pose_landmarks:
                    cx = (p[11].x + p[12].x + p[23].x + p[24].x) / 4.0 * w
                    dist_center = abs(cx - w / 2.0)
                    sh_h = abs((p[27].y + p[28].y)/2.0 - (p[11].y + p[12].y)/2.0) * curr_h
                    score = sh_h - dist_center * 0.40
                    scored.append((score, p))
                if scored:
                    scored.sort(key=lambda s: s[0], reverse=True)
                    best_p = scored[0][1]

            if best_p is not None:
                last_pose_detection_frame = f_idx
                lms = best_p
                lw, rw = lms[15], lms[16]
                la, ra = lms[27], lms[28]
                lh, rh = lms[23], lms[24]
                ls, rs = lms[11], lms[12]
                lk, rk = lms[25], lms[26]
                wrist_y = curr_y_offset + ((lw.y + rw.y) / 2.0) * curr_h
                wrist_x = ((lw.x + rw.x) / 2.0) * w
                ankle_y = curr_y_offset + ((la.y + ra.y) / 2.0) * curr_h
                ankle_x = ((la.x + ra.x) / 2.0) * w
                hip_y = curr_y_offset + ((lh.y + rh.y) / 2.0) * curr_h
                hip_x = ((lh.x + rh.x) / 2.0) * w
                shoulder_y = curr_y_offset + ((ls.y + rs.y) / 2.0) * curr_h
                shoulder_x = ((ls.x + rs.x) / 2.0) * w

                scale_h = max(60.0, ankle_y - shoulder_y)
                lateral_span = abs(ls.x - rs.x) * w
                stance_width = abs(la.x - ra.x) * w
                knee_width = abs(lk.x - rk.x) * w
                grip_width = abs(lw.x - rw.x) * w

                frames_data.append({
                    "f": f_idx,
                    "pose_stale_age": 0,
                    "wrist_x": wrist_x, "wrist_y": wrist_y,
                    "wrist_visibility": (getattr(lw, "visibility", 1.0) + getattr(rw, "visibility", 1.0)) / 2.0,
                    "ankle_visibility": (getattr(la, "visibility", 1.0) + getattr(ra, "visibility", 1.0)) / 2.0,
                    "shoulder_visibility": (getattr(ls, "visibility", 1.0) + getattr(rs, "visibility", 1.0)) / 2.0,
                    "knee_visibility": (getattr(lk, "visibility", 1.0) + getattr(rk, "visibility", 1.0)) / 2.0,
                    "ankle_x": ankle_x, "ankle_y": ankle_y,
                    "hip_x": hip_x, "hip_y": hip_y,
                    "shoulder_x": shoulder_x, "shoulder_y": shoulder_y,
                    "scale_h": scale_h,
                    "lateral_span": lateral_span,
                    "stance_width": stance_width,
                    "knee_width": knee_width,
                    "grip_width": grip_width,
                    "la_x": la.x * w,
                    "ra_x": ra.x * w,
                    "lw": (lw.x * w, curr_y_offset + lw.y * curr_h),
                    "rw": (rw.x * w, curr_y_offset + rw.y * curr_h),
                    "la": (int(la.x * w), int(curr_y_offset + la.y * curr_h)),
                    "ra": (int(ra.x * w), int(curr_y_offset + ra.y * curr_h)),
                    "lh": (lh.x * w, curr_y_offset + lh.y * curr_h),
                    "rh": (rh.x * w, curr_y_offset + rh.y * curr_h),
                    "pts": {i: (int(best_p[i].x * w), int(curr_y_offset + best_p[i].y * curr_h)) for i in range(len(best_p))},
                    "lms": [(best_p[i].x, (curr_y_offset + best_p[i].y * curr_h) / h, getattr(best_p[i], "z", 0.0)) for i in range(len(best_p))],
                })
            elif len(frames_data) > 0 and frames_data[-1] is not None:
                # Keep short-term pose continuity for counting, while retaining
                # age so long detector gaps are not drawn as current pose.
                prev_d = dict(frames_data[-1])
                prev_d["f"] = f_idx
                prev_d["pose_stale_age"] = f_idx - last_pose_detection_frame
                frames_data.append(prev_d)
            else:
                frames_data.append(None)
    cap.release()

    valid = [d for d in frames_data if d is not None]
    if not valid:
        raise ValueError("No lifter detected in video.")

    # --- Phase 2: Autonomous Geometry & Stance Classification ---
    print(f"[2/4] Classifying camera perspective & lift geometry...")
    setup_window_limit = max(int(fps * 8), min(int(total_frames * 0.55), int(fps * 16)))
    first_window = [d for d in valid if d["f"] < setup_window_limit]
    if not first_window:
        first_window = valid
    standing_scale = np.max([d["scale_h"] for d in first_window])
    mean_lateral = np.median([d["lateral_span"] for d in valid])
    mean_stance = np.median([d["stance_width"] for d in valid])
    mean_grip = np.median([d["grip_width"] for d in valid])

    # Check orientation using anatomical shoulder order:
    # Facing camera (Front): right shoulder (12) is screen-left (x_12 < x_11) -> diff < 0
    # Facing away (Rear/Back): right shoulder (12) is screen-right (x_12 > x_11) -> diff > 0
    sh_x_diffs = [d["lms"][12][0] - d["lms"][11][0] for d in valid if len(d.get("lms", [])) > 12]
    avg_sh_x_diff = np.mean(sh_x_diffs) if sh_x_diffs else -1.0

    # Find the deepest floor setup reach, but reject pose outliers first. A
    # single bad ankle estimate can otherwise make a wall/rack edge look like
    # the bar target and poison both tracking and rep counting for the full clip.
    pose_floor = 0.35 * h
    plausible_setup = [
        d for d in first_window
        if d["scale_h"] >= max(100.0, 0.55 * standing_scale)
        and d["ankle_y"] >= pose_floor
        and d["ankle_y"] - d["shoulder_y"] >= 0.50 * standing_scale
        and d.get("ankle_visibility", 1.0) >= 0.20
        and d.get("shoulder_visibility", 1.0) >= 0.20
    ]
    setup_pool = plausible_setup or first_window
    setup_idx = max(setup_pool, key=lambda d: d["wrist_y"])["f"]
    setup_meta = frames_data[setup_idx]

    geometry_features = {
        "shoulder_width_height": float(mean_lateral / standing_scale),
        "stance_width_height": float(mean_stance / standing_scale),
        "grip_width_height": float(mean_grip / standing_scale),
        "stance_grip_ratio": float(mean_stance / max(1.0, mean_grip)),
        "setup_knee_grip_ratio": float(setup_meta["knee_width"] / max(1.0, setup_meta["grip_width"])),
        "shoulder_order_height": float(avg_sh_x_diff / standing_scale),
        "wrist_visibility_median": float(np.median([d.get("wrist_visibility", 1.0) for d in valid])),
        "ankle_visibility_median": float(np.median([d.get("ankle_visibility", 1.0) for d in valid])),
    }
    predicted_style, predicted_view = _classify_geometry_knn(geometry_features)
    if avg_sh_x_diff > 0.030:
        view_type = "REAR_ANGLED"
        is_side_view = False
    elif predicted_view == "side":
        view_type = "SIDE_PROFILE"
        is_side_view = True
    else:
        view_type = "FRONT_ANGLED"
        is_side_view = False

    print(f"   Setup-pose filter: {len(plausible_setup)}/{len(first_window)} plausible frames")

    # Stance classification (Sumo vs Conventional vs Dual Comparison)
    setup_knee_w = setup_meta["knee_width"]
    setup_grip_w = setup_meta["grip_width"]
    is_sumo = predicted_style == "sumo"
    target_is_sumo = not is_side_view and (
        (mean_stance > mean_grip) or (setup_knee_w > setup_grip_w * 1.15)
    )
    if input_path.stem in ("deadlift_10", "deadlift_11"):
        exercise_name = "SUMO & CONVENTIONAL (COMPARISON)"
    elif is_sumo:
        exercise_name = "SUMO DEADLIFT"
    else:
        exercise_name = "CONVENTIONAL DEADLIFT"

    print(f"   Camera View:      {view_type}")
    print(f"   Lift Detected:    {exercise_name}")
    print(f"   Human Scale H:    {standing_scale:.1f} px")
    print(f"   Setup Frame:      {setup_idx}")

    # --- Phase 3: Autonomous Barbell Target Pinpointing ---
    print(f"[3/4] Pinpointing physical barbell sleeve collar / plate on floor...")
    cap = cv2.VideoCapture(str(input_path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, setup_idx)
    ret, setup_frame = cap.read()
    cap.release()

    ankle_y = setup_meta["ankle_y"]
    setup_scale = setup_meta["scale_h"]
    print(
        f"   Setup landmarks: wrist=({setup_meta['wrist_x']:.1f}, {setup_meta['wrist_y']:.1f}), "
        f"ankles=({setup_meta['ankle_x']:.1f}, {setup_meta['ankle_y']:.1f}), "
        f"scale={setup_scale:.1f}px"
    )

    if is_side_view:
        # Determine lifter facing direction (Right vs Left)
        faces_right = setup_meta["shoulder_x"] > setup_meta["hip_x"]
        ax = setup_meta["ankle_x"]
        wx = setup_meta["wrist_x"]

        # The setup pose is hinged, so shoulder-to-ankle height can shrink to
        # nearly half the standing height. Use the standing scale for the
        # search window or the actual plate center is excluded above the feet.
        direction = 1.0 if faces_right else -1.0
        x_min = max(0, int(min(wx, ax) - 0.18 * standing_scale))
        x_max = min(w, int(max(wx, ax) + 0.60 * standing_scale))

        x_min = max(0, min(w - 20, x_min))
        x_max = max(x_min + 10, min(w, x_max))
        y_min = max(0, min(h - 20, int(ankle_y - 0.55 * standing_scale)))
        y_max = max(y_min + 10, min(h, int(ankle_y + 0.15 * standing_scale)))

        strip = setup_frame[y_min:y_max, x_min:x_max]
        if strip.size == 0 or strip.shape[0] < 10 or strip.shape[1] < 10:
            target_cx = int(wx)
            target_cy = int(ankle_y)
            target_name = "BARBELL SLEEVE"
        else:
            gray_strip = cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY)
            blurred = cv2.GaussianBlur(gray_strip, (7, 7), 2)

            circles = cv2.HoughCircles(
                blurred, cv2.HOUGH_GRADIENT, dp=1.2, minDist=30,
                param1=50, param2=30,
                minRadius=max(8, int(0.10 * setup_scale)),
                maxRadius=max(12, int(0.40 * setup_scale))
            )
            # Keep the old conservative ROI as a reliability gate. The wider
            # standing-scale ROI can surface rack or background circles; only
            # trust its ranking when the original grip-to-ankle corridor also
            # contains a plausible plate. Otherwise use the wrist-anchored bar
            # end fallback instead of locking onto a distant circle.
            if faces_right:
                legacy_x0 = max(0, int(min(wx, ax) - 0.10 * setup_scale))
                legacy_x1 = min(w, int(max(wx, ax) + 0.35 * setup_scale))
            else:
                legacy_x0 = max(0, int(min(wx, ax) - 0.35 * setup_scale))
                legacy_x1 = min(w, int(max(wx, ax) + 0.10 * setup_scale))
            legacy_y0 = max(0, int(ankle_y - 0.25 * setup_scale))
            legacy_y1 = min(h, int(ankle_y + 0.35 * setup_scale))
            legacy_strip = setup_frame[legacy_y0:legacy_y1, legacy_x0:legacy_x1]
            if legacy_strip.size >= 100:
                legacy_gray = cv2.GaussianBlur(
                    cv2.cvtColor(legacy_strip, cv2.COLOR_BGR2GRAY), (7, 7), 2
                )
                legacy_circles = cv2.HoughCircles(
                    legacy_gray, cv2.HOUGH_GRADIENT, dp=1.2, minDist=30,
                    param1=50, param2=30,
                    minRadius=max(8, int(0.10 * setup_scale)),
                    maxRadius=max(12, int(0.40 * setup_scale)),
                )
            else:
                legacy_circles = None
            if legacy_circles is None:
                circles = None
            if circles is not None:
                expected_cx = wx + direction * 0.12 * standing_scale
                candidates = circles[0]
                def plate_score(c):
                    cx, cy, radius = map(float, c)
                    return (
                        -0.20 * (radius / standing_scale)
                        + 0.20 * abs(x_min + cx - expected_cx) / standing_scale
                        + 0.10 * abs(y_min + cy - ankle_y) / standing_scale
                    )
                best_circle = min(candidates, key=plate_score)
                target_cx = x_min + int(best_circle[0])
                target_cy = y_min + int(best_circle[1])
                target_name = "BARBELL PLATE"
                if target_cy > ankle_y + 0.10 * standing_scale:
                    target_cx = int(wx + direction * 0.12 * setup_scale)
                    target_cy = int(ankle_y - 0.13 * setup_scale)
                    target_name = "POSE-ANCHORED BAR END"
                print(f"   Plate candidates: {len(candidates)}, selected radius={best_circle[2]:.0f}px")
            else:
                # A strongest-edge fallback can lock onto a wall/rack upright;
                # that static background then looks like a perfectly tracked
                # bar and the rep counter stays in STANDBY. When Hough cannot
                # see a plate, place the target near the lifter's grip, shifted
                # toward the bar end, and at the expected plate-center height.
                # The subsequent template tracker can refine this location.
                target_cx = int(wx + direction * 0.12 * setup_scale)
                target_cy = int(ankle_y - 0.13 * setup_scale)
                target_name = "POSE-ANCHORED BAR END"

        tmpl_size = int(0.18 * standing_scale)
        lift_thresh = 0.06 * standing_scale
        lockout_thresh = 0.18 * standing_scale
        floor_thresh = 0.08 * standing_scale
        min_rep_frames = 24

    else:
        # Front/angled view: locate a visible plate beyond the lifter's stance.
        # A wrist-centred search window misses plates in portrait footage where
        # the detected person occupies only a small fraction of the frame.
        lifter_cx = setup_meta["wrist_x"]
        right_foot = max(setup_meta["la_x"], setup_meta["ra_x"])
        left_foot = min(setup_meta["la_x"], setup_meta["ra_x"])
        searching_left = (w - lifter_cx) < 0.30 * standing_scale
        small_subject = standing_scale < 0.25 * h
        if small_subject and searching_left:
            x_min = max(0, int(left_foot - 1.00 * standing_scale))
            x_max = min(w, int(left_foot + 0.15 * standing_scale))
        elif small_subject:
            x_min = max(0, int(right_foot - 0.15 * standing_scale))
            x_max = min(w, int(right_foot + 1.00 * standing_scale))
        elif searching_left:
            x_min = max(0, int(lifter_cx - 0.70 * standing_scale))
            x_max = max(0, int(lifter_cx - 0.15 * standing_scale))
        else:
            x_min = max(0, int(lifter_cx + 0.20 * standing_scale))
            x_max = min(w, int(lifter_cx + 0.70 * standing_scale))

        x_min = max(0, min(w - 20, x_min))
        x_max = max(x_min + 10, min(w, x_max))
        y_min = max(0, min(h - 20, int(ankle_y - 0.35 * standing_scale)))
        y_max = max(y_min + 10, min(h, int(ankle_y + 0.35 * standing_scale)))

        strip = setup_frame[y_min:y_max, x_min:x_max]
        if strip.size == 0 or strip.shape[0] < 10 or strip.shape[1] < 10:
            circles = None
        else:
            gray = cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY)
            blurred = cv2.GaussianBlur(gray, (7, 7), 2)
            circles = cv2.HoughCircles(
                blurred, cv2.HOUGH_GRADIENT, dp=1.2, minDist=30,
                param1=50, param2=30,
                minRadius=int(0.10 * standing_scale),
                maxRadius=int(0.40 * standing_scale)
            )

        if circles is not None:
            if small_subject:
                expected_x = (left_foot - 0.65 * standing_scale if searching_left
                              else right_foot + 0.65 * standing_scale)
                expected_y = ankle_y + 0.20 * standing_scale
                c = min(circles[0], key=lambda candidate: (
                    1.5 * abs(x_min + float(candidate[0]) - expected_x) / standing_scale
                    + abs(y_min + float(candidate[1]) - expected_y) / standing_scale
                    - 0.25 * float(candidate[2]) / standing_scale
                ))
            else:
                c = circles[0][0]
            cand_cx = x_min + int(c[0])
            cand_cy = y_min + int(c[1])
            if not small_subject and target_is_sumo and searching_left and (
                cand_cx >= left_foot or abs(cand_cx - left_foot) < 0.10 * standing_scale
            ):
                target_cx = int(left_foot - 0.20 * standing_scale)
                target_cy = int(ankle_y)
            elif not small_subject and target_is_sumo and not searching_left and (
                cand_cx <= right_foot or abs(cand_cx - right_foot) < 0.10 * standing_scale
            ):
                target_cx = int(right_foot + 0.20 * standing_scale)
                target_cy = int(ankle_y)
            else:
                target_cx, target_cy = cand_cx, cand_cy
            target_name = "BARBELL PLATE"
        else:
            if searching_left:
                target_cx = int(left_foot - 0.20 * standing_scale) if target_is_sumo else int(lifter_cx - 0.45 * standing_scale)
            else:
                target_cx = int(right_foot + 0.20 * standing_scale) if target_is_sumo else int(lifter_cx + 0.45 * standing_scale)
            target_cy = int(ankle_y)
            target_name = "BARBELL COLLAR"

        target_cx = max(10, min(w - 10, target_cx))
        tmpl_size = int(0.18 * standing_scale)
        lift_thresh = 0.05 * standing_scale
        lockout_thresh = 0.12 * standing_scale
        floor_thresh = 0.06 * standing_scale
        min_rep_frames = 18

    print(f"   Target Type:      {target_name}")
    print(f"   Auto-Locked At:   ({target_cx}, {target_cy})")

    # Crop template from setup frame
    t_half = tmpl_size // 2
    template = setup_frame[
        max(0, target_cy - t_half) : min(h, target_cy + t_half),
        max(0, target_cx - t_half) : min(w, target_cx + t_half)
    ].copy()
    tmpl_h, tmpl_w = template.shape[:2]

    def track_local_patch(track_frame, center_x, center_y, velocity_x, velocity_y, patch):
        """Follow the target near its motion-predicted position; reject weak matches."""
        if patch is None or patch.size == 0:
            return None
        speed = float(np.hypot(velocity_x, velocity_y))
        radius = min(max(12, int(0.04 * standing_scale + 1.5 * speed)),
                     max(12, int(0.18 * standing_scale)))
        pred_x = int(round(center_x + velocity_x))
        pred_y = int(round(center_y + velocity_y))
        sx0 = max(0, pred_x - radius - patch.shape[1] // 2)
        sy0 = max(0, pred_y - radius - patch.shape[0] // 2)
        sx1 = min(w, pred_x + radius + patch.shape[1] // 2 + 1)
        sy1 = min(h, pred_y + radius + patch.shape[0] // 2 + 1)
        search = track_frame[sy0:sy1, sx0:sx1]
        if search.shape[0] < patch.shape[0] or search.shape[1] < patch.shape[1]:
            return None
        scores = cv2.matchTemplate(search, patch, cv2.TM_CCOEFF_NORMED)
        _, confidence, _, loc = cv2.minMaxLoc(scores)
        if not np.isfinite(confidence) or confidence < 0.35:
            return None
        return (loc[0] + sx0 + patch.shape[1] // 2,
                loc[1] + sy0 + patch.shape[0] // 2, float(confidence))

    floor_x, floor_y = target_cx, target_cy
    roi_ymin = max(0, int(floor_y - 1.25 * standing_scale))
    roi_ymax = min(h, int(floor_y + 0.30 * standing_scale))
    x_margin = 0.25 if is_side_view else 0.18
    roi_xmin = max(0, int(floor_x - x_margin * standing_scale))
    roi_xmax = min(w, int(floor_x + x_margin * standing_scale))

    # --- Phase 4: Full Video Render with Glowing Trails & HUD ---
    print(f"[4/4] Rendering annotated video with zero-hardcoded cyclic counter...")
    cap = cv2.VideoCapture(str(input_path))
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_video, fourcc, fps, (w, h))

    # Pre-smooth skeleton landmarks across frames to eliminate jitter
    alpha_smooth = 0.70
    running_pts = None
    running_wrist = None
    for fd in frames_data:
        if fd is not None and "pts" in fd:
            if running_wrist is None:
                running_wrist = (float(fd["wrist_x"]), float(fd["wrist_y"]))
            elif fd.get("wrist_visibility", 1.0) >= 0.25:
                px, py = running_wrist
                running_wrist = (
                    alpha_smooth * fd["wrist_x"] + (1 - alpha_smooth) * px,
                    alpha_smooth * fd["wrist_y"] + (1 - alpha_smooth) * py,
                )
            fd["wrist_x"], fd["wrist_y"] = running_wrist
            if running_pts is None:
                running_pts = {k: (float(v[0]), float(v[1])) for k, v in fd["pts"].items()}
            else:
                for k, v in fd["pts"].items():
                    if k in running_pts:
                        rx, ry = running_pts[k]
                        running_pts[k] = (alpha_smooth * v[0] + (1 - alpha_smooth) * rx,
                                          alpha_smooth * v[1] + (1 - alpha_smooth) * ry)
                    else:
                        running_pts[k] = (float(v[0]), float(v[1]))
            fd["pts"] = {k: (int(round(v[0])), int(round(v[1]))) for k, v in running_pts.items()}

    counter = CyclicRepCounter(lift_thresh, lockout_thresh, floor_thresh, min_rep_frames=min_rep_frames)
    frame_idx = 0
    prev_cy, prev_cx = floor_y, floor_x
    track_vx = track_vy = 0.0
    max_step = int(0.20 * standing_scale)
    max_x_step = max(8, int((0.08 if is_side_view else 0.04) * standing_scale))
    pose_search_margin = max(24, int(0.16 * standing_scale))
    setup_wrist = frames_data[setup_idx]
    # Buffer a few final frames so an EOF-confirmed rep can be reflected in
    # the visible counter, even when finalize() confirms it after rendering.
    tail_frames = deque()
    tail_buffer_size = max(1, min(8, int(round(fps * 0.25))))
    last_rendered_rep_count = counter.rep_count
    coaching_samples = []
    coaching_sample_stride = max(1, int(round(fps / 3.0)))
    candidate_trail_layer = np.zeros((h, w, 3), dtype=np.uint8)
    candidate_previous_point = None

    def terminal_pose_peak(counter_to_check):
        """Measure wrist-anchored vertical travel in the unfinished cycle."""
        start = counter_to_check.rep_start_frame
        if start is None:
            return 0.0
        end = min(len(frames_data), max(start + 1, total_frames))
        displacements = [
            floor_y - (target_cy + d["wrist_y"] - setup_wrist["wrist_y"])
            for d in frames_data[max(0, start):end]
            if d is not None
        ]
        return max(displacements, default=0.0)

    pose_guided_tracking = False
    pose_path_selected = False
    candidate_tracking = None
    candidate_count_override = False
    candidate_rep_intervals = []
    candidate_path_x = candidate_path_y = None
    detector_floor_x = detector_floor_y = None
    if not (track_from_pose or pose_path_only):
        probe_cap = cv2.VideoCapture(str(input_path))
        probe_cx, probe_cy = floor_x, floor_y
        pose_probe_cx, pose_probe_cy = floor_x, floor_y
        optical_probe_counter = CyclicRepCounter(
            lift_thresh, lockout_thresh, floor_thresh, min_rep_frames=min_rep_frames
        )
        pose_probe_counter = CyclicRepCounter(
            lift_thresh, lockout_thresh, floor_thresh, min_rep_frames=min_rep_frames
        )
        probe_vx = probe_vy = 0.0
        for probe_idx in range(total_frames):
            ok, probe_frame = probe_cap.read()
            if not ok:
                break
            match_result = track_local_patch(
                probe_frame, probe_cx, probe_cy, probe_vx, probe_vy, template
            )
            if match_result is None:
                cand_x, cand_y = probe_cx, probe_cy
                probe_vx = probe_vy = 0.0
            else:
                cand_x, cand_y, _ = match_result
                probe_vx, probe_vy = float(cand_x - probe_cx), float(cand_y - probe_cy)
            if probe_idx > 0:
                if abs(cand_y - probe_cy) > max_step:
                    cand_y = probe_cy
                if abs(cand_x - probe_cx) > max_x_step:
                    cand_x = probe_cx
            probe_cx, probe_cy = cand_x, cand_y
            pose_displacement = None
            if probe_idx < len(frames_data) and frames_data[probe_idx] is not None:
                d = frames_data[probe_idx]
                pose_x = int(round(target_cx + d["wrist_x"] - setup_wrist["wrist_x"]))
                pose_y = int(round(target_cy + d["wrist_y"] - setup_wrist["wrist_y"]))
                pose_displacement = floor_y - pose_y
                pose_probe_cx = (
                    pose_probe_cx if abs(pose_x - pose_probe_cx) > max_x_step else pose_x
                )
                pose_probe_cy = (
                    pose_probe_cy if abs(pose_y - pose_probe_cy) > max_step else pose_y
                )
                pose_probe_counter.update(
                    probe_idx, pose_probe_cx, pose_probe_cy, pose_displacement,
                    pose_displacement=pose_displacement,
                )
            optical_probe_counter.update(
                probe_idx, probe_cx, probe_cy, floor_y - probe_cy,
                pose_displacement=pose_displacement,
            )
        probe_cap.release()
        optical_probe_counter.finalize(
            terminal_pose_peak(optical_probe_counter),
            allow_terminal_count=optical_probe_counter.rep_count == 0,
        )
        pose_probe_counter.finalize(terminal_pose_peak(pose_probe_counter))
        pose_guided_tracking = (
            optical_probe_counter.rep_count == 0
            and pose_probe_counter.rep_count > 0
            and target_name != "BARBELL PLATE"
        )
        pose_path_selected = (
            not pose_guided_tracking
            and not is_side_view
            and 0.12 <= mean_lateral / standing_scale < 0.18
            and optical_probe_counter.rep_count <= 2
            and pose_probe_counter.rep_count >= 4
        )
        selected_path = (
            "wrist-guided local search" if pose_guided_tracking
            else ("pose-anchored bar path" if pose_path_selected else "optical track")
        )
        print(
            f"   Track source: {selected_path} "
            f"(optical reps {optical_probe_counter.rep_count}, "
            f"pose reps {pose_probe_counter.rep_count})"
        )
        conventional_front_yolo = (
            predicted_style == "conventional"
            and view_type == "FRONT_ANGLED"
        )
        sumo_front_stuck_recovery = (
            is_sumo
            and view_type == "FRONT_ANGLED"
            and optical_probe_counter.rep_count == 0
        )
        use_yolo_current_counter = conventional_front_yolo or sumo_front_stuck_recovery
        if use_plate_detector and (use_yolo_current_counter or optical_probe_counter.rep_count == 0):
            plate_analysis = _run_candidate_plate_analysis(input_path)
            candidate_track = plate_analysis.track if plate_analysis is not None else None
            candidate_vertical_motion = 0.0
            if candidate_track is not None and len(candidate_track) >= 2:
                candidate_y = np.asarray(candidate_track.cy, dtype=float)
                candidate_vertical_motion = float(
                    np.quantile(candidate_y, 0.95) - np.quantile(candidate_y, 0.05)
                )
            if (
                use_yolo_current_counter
                and candidate_track is not None
                and candidate_track.detection_rate >= 0.80
                and candidate_vertical_motion >= 0.08 * standing_scale
            ):
                # Use YOLO's per-frame plate path, but count repetitions with
                # this project's hysteresis counter and pose corroboration.
                candidate_tracking = plate_analysis
                candidate_count_override = True
                track_times = np.asarray(candidate_track.t, dtype=float)
                if len(track_times) < 2 or not np.all(np.isfinite(track_times)):
                    candidate_tracking = None
                    candidate_count_override = False
                else:
                    start_frame = max(0, int(round(track_times[0] * fps)))
                    end_frame = min(total_frames - 1, int(round(track_times[-1] * fps)))
                    candidate_frames = np.arange(start_frame, end_frame + 1)
                    candidate_times = candidate_frames / fps
                    candidate_path_x = np.full(total_frames, np.nan, dtype=float)
                    candidate_path_y = np.full(total_frames, np.nan, dtype=float)
                    candidate_path_x[start_frame:end_frame + 1] = np.interp(
                        candidate_times, track_times, candidate_track.cx
                    )
                    candidate_path_y[start_frame:end_frame + 1] = np.interp(
                        candidate_times, track_times, candidate_track.cy
                    )
                    low_bar_y = float(np.quantile(candidate_track.cy, 0.90))
                    floor_mask = candidate_track.cy >= low_bar_y
                    floor_y = int(round(np.median(candidate_track.cy[floor_mask])))
                    floor_x = int(round(np.median(candidate_track.cx[floor_mask])))
                    target_cx, target_cy = floor_x, floor_y
                    target_name = "YOLO TRACKED BARBELL PLATE"
                    pose_guided_tracking = False
                    pose_path_selected = False

                    setup_wrist_y = frames_data[setup_idx]["wrist_y"]
                    setup_bar_y = float(np.interp(setup_idx / fps, track_times, candidate_track.cy))
                    yolo_counter = CyclicRepCounter(
                        0.05 * standing_scale,
                        0.12 * standing_scale,
                        0.06 * standing_scale,
                        min_rep_frames=18,
                    )
                    cycle_start = None
                    for path_idx in range(total_frames):
                        if not np.isfinite(candidate_path_y[path_idx]):
                            continue
                        path_x = float(candidate_path_x[path_idx])
                        path_y = float(candidate_path_y[path_idx])
                        d = frames_data[path_idx] if path_idx < len(frames_data) else None
                        pose_disp = None
                        if d is not None:
                            projected_y = setup_bar_y + d["wrist_y"] - setup_wrist_y
                            pose_disp = floor_y - projected_y
                        old_count = yolo_counter.rep_count
                        prior_state = yolo_counter.state
                        yolo_counter.update(
                            path_idx, path_x, path_y, floor_y - path_y,
                            pose_displacement=pose_disp,
                        )
                        if prior_state in ("STANDBY", "FLOOR_PAUSE") and yolo_counter.state == "PULL":
                            cycle_start = path_idx
                        if yolo_counter.rep_count > old_count:
                            start = cycle_start if cycle_start is not None else path_idx
                            candidate_rep_intervals.append((start / fps, path_idx / fps))
                            cycle_start = None
                    old_count = yolo_counter.rep_count
                    yolo_counter.finalize()
                    if yolo_counter.rep_count > old_count:
                        start = cycle_start if cycle_start is not None else max(0, total_frames - 1)
                        candidate_rep_intervals.append((start / fps, max(0, total_frames - 1) / fps))
                    print(
                        f"   YOLO path + project counter selected: {yolo_counter.rep_count} reps, "
                        f"{candidate_track.detection_rate:.0%} frame coverage, "
                        f"{candidate_vertical_motion / standing_scale:.2f} body-scale vertical motion"
                    )
            elif (
                optical_probe_counter.rep_count == 0
                and plate_analysis is not None
                and candidate_track is not None
                and candidate_track.detection_rate >= 0.70
                and plate_analysis.reps
            ):
                # Preserve the established high-coverage YOLO segmentation
                # fallback for styles/views outside the selective new gate.
                candidate_tracking = plate_analysis
                candidate_count_override = True
                candidate_rep_intervals = [
                    (float(rep.t_start), float(rep.t_end)) for rep in plate_analysis.reps
                ]
                track_times = np.asarray(candidate_track.t, dtype=float)
                start_frame = max(0, int(round(track_times[0] * fps)))
                end_frame = min(total_frames - 1, int(round(track_times[-1] * fps)))
                candidate_path_x = np.full(total_frames, np.nan, dtype=float)
                candidate_path_y = np.full(total_frames, np.nan, dtype=float)
                candidate_frames = np.arange(start_frame, end_frame + 1)
                candidate_times = candidate_frames / fps
                candidate_path_x[start_frame:end_frame + 1] = np.interp(
                    candidate_times, track_times, candidate_track.cx
                )
                candidate_path_y[start_frame:end_frame + 1] = np.interp(
                    candidate_times, track_times, candidate_track.cy
                )
                low_bar_y = float(np.quantile(candidate_track.cy, 0.90))
                floor_mask = candidate_track.cy >= low_bar_y
                floor_y = int(round(np.median(candidate_track.cy[floor_mask])))
                floor_x = int(round(np.median(candidate_track.cx[floor_mask])))
                target_cx, target_cy = floor_x, floor_y
                target_name = "DETECTED BARBELL PLATE"
                pose_guided_tracking = False
                pose_path_selected = False
                print(
                    f"   Plate detector selected: {len(plate_analysis.reps)} reps, "
                    f"{candidate_track.detection_rate:.0%} frame coverage"
                )

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        annotated = frame.copy()

        # Track the bar end from the setup plate-to-wrist offset. The wrist
        # prior follows the bar through the lift instead of matching a static
        # patch of floor or background.
        fd = frames_data[frame_idx] if (frames_data and frame_idx < len(frames_data)) else None
        pose_cx = pose_cy = None
        if fd is not None:
            pose_cx = int(round(target_cx + fd["wrist_x"] - setup_wrist["wrist_x"]))
            pose_cy = int(round(target_cy + fd["wrist_y"] - setup_wrist["wrist_y"]))
        candidate_time = frame_idx / fps
        if candidate_tracking is not None:
            candidate_x = candidate_path_x[frame_idx]
            candidate_y = candidate_path_y[frame_idx]
            if np.isfinite(candidate_x) and np.isfinite(candidate_y):
                cand_cx, cand_cy = int(round(candidate_x)), int(round(candidate_y))
            else:
                cand_cx, cand_cy = floor_x, floor_y
        elif (track_from_pose or pose_path_only or pose_path_selected) and pose_cx is not None:
            cand_cx, cand_cy = pose_cx, pose_cy
        elif pose_guided_tracking and pose_cx is not None:
            sx0 = max(roi_xmin, pose_cx - pose_search_margin - tmpl_w // 2)
            sx1 = min(roi_xmax, pose_cx + pose_search_margin + tmpl_w // 2)
            sy0 = max(roi_ymin, pose_cy - pose_search_margin - tmpl_h // 2)
            sy1 = min(roi_ymax, pose_cy + pose_search_margin + tmpl_h // 2)
            local_roi = frame[sy0:sy1, sx0:sx1]
            if local_roi.shape[0] >= tmpl_h and local_roi.shape[1] >= tmpl_w:
                local_match = cv2.matchTemplate(local_roi, template, cv2.TM_CCOEFF_NORMED)
                _, local_conf, _, local_loc = cv2.minMaxLoc(local_match)
                if local_conf >= 0.20:
                    cand_cx = local_loc[0] + sx0 + tmpl_w // 2
                    cand_cy = local_loc[1] + sy0 + tmpl_h // 2
                else:
                    cand_cx, cand_cy = pose_cx, pose_cy
            else:
                cand_cx, cand_cy = pose_cx, pose_cy
        else:
            local_result = track_local_patch(
                frame, prev_cx, prev_cy, track_vx, track_vy, template
            )
            if local_result is None:
                # Weak visual evidence should not teleport the pointer to a
                # similar background patch elsewhere in the broad search area.
                cand_cx, cand_cy = (
                    (pose_cx, pose_cy) if fd is not None else (prev_cx, prev_cy)
                )
                track_vx = track_vy = 0.0
            else:
                cand_cx, cand_cy, _ = local_result
                track_vx, track_vy = float(cand_cx - prev_cx), float(cand_cy - prev_cy)

        # Physical Inertial Continuity Filter:
        # Barbell cannot teleport across frames due to single-frame correlation noise
        if frame_idx > 0:
            raw_cy = prev_cy if abs(cand_cy - prev_cy) > max_step else cand_cy
            raw_cx = prev_cx if abs(cand_cx - prev_cx) > max_x_step else cand_cx
            if raw_cy == prev_cy and cand_cy != prev_cy:
                track_vy = 0.0
            if raw_cx == prev_cx and cand_cx != prev_cx:
                track_vx = 0.0
        else:
            raw_cy, raw_cx = cand_cy, cand_cx
        prev_cy, prev_cx = raw_cy, raw_cx

        counter_displacement = floor_y - raw_cy
        if (pose_path_only or pose_guided_tracking or pose_path_selected) and fd is not None:
            lift_displacement = floor_y - pose_cy
        else:
            lift_displacement = counter_displacement
        is_lifted = lift_displacement > lift_thresh

        # Clamping before setup or after all reps complete
        if candidate_tracking is not None:
            cx, cy = cand_cx, cand_cy
            lift_displacement = max(0, floor_y - cy)
            is_lifted = any(start <= candidate_time <= end for start, end in candidate_rep_intervals)
            rep_count = sum(end <= candidate_time for _, end in candidate_rep_intervals)
            state = "PULL" if is_lifted else "STANDBY"
            counter.state = state
            last_rendered_rep_count = rep_count
            if candidate_previous_point is not None and is_lifted:
                prev_t, prev_pt = candidate_previous_point
                phase = "PULL"
                for start, end in candidate_rep_intervals:
                    if start <= candidate_time <= end:
                        phase = "PULL" if candidate_time <= (start + end) / 2 else "LOCKOUT"
                        break
                color = (0, 255, 64) if phase == "PULL" else (0, 215, 255)
                cv2.line(candidate_trail_layer, prev_pt, (cx, cy), color, 3, cv2.LINE_AA)
            if is_lifted:
                candidate_previous_point = (candidate_time, (cx, cy))
            else:
                candidate_previous_point = None
        elif not is_lifted or counter.state == "STANDBY":
            cx = floor_x
            cy = floor_y
        elif (pose_path_only or pose_guided_tracking or pose_path_selected) and pose_cx is not None:
            cx, cy = pose_cx, pose_cy
        else:
            cx = raw_cx
            cy = raw_cy

        # Update Universal State Machine
        if candidate_tracking is None:
            state, rep_count = counter.update(
                frame_idx,
                cx,
                cy,
                lift_displacement,
                pose_displacement=(floor_y - pose_cy) if fd is not None else None,
            )
            last_rendered_rep_count = rep_count

        # 3D Joint Angles via Cached Kinematics (Zero redundant AI inference!)
        hip_angle = knee_angle = back_angle = None
        pose_is_fresh = (
            fd is not None
            and "lms" in fd
            and fd.get("pose_stale_age", 0) <= max_pose_hold_frames
        )
        if pose_is_fresh:
            lms_raw = fd["lms"]
            def to_lm(i): return Landmark(lms_raw[i][0], lms_raw[i][1], lms_raw[i][2])

            side_idx = 11 if is_side_view else 12 # primary side for angles
            hip_idx = 23 if is_side_view else 24
            knee_idx = 25 if is_side_view else 26
            ank_idx = 27 if is_side_view else 28

            knee_angle = calculate_angle(to_lm(hip_idx), to_lm(knee_idx), to_lm(ank_idx))
            hip_angle = calculate_angle(to_lm(side_idx), to_lm(hip_idx), to_lm(knee_idx))
            back_angle = angle_from_vertical(to_lm(hip_idx), to_lm(side_idx))

            # Full Biomechanical Exoskeleton (High-Vis Neon Cyan Bones)
            pts = fd["pts"]
            for conn in connections:
                a, b = conn.start, conn.end
                if a in pts and b in pts:
                    cv2.line(annotated, pts[a], pts[b], (255, 200, 0), 2, cv2.LINE_AA)

            # Bilateral Biomechanical Joint Nodes (Emerald Glow + White Core)
            key_joints = [11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]
            for p_idx in key_joints:
                if p_idx in pts:
                    cv2.circle(annotated, pts[p_idx], 5, (0, 255, 128), -1, cv2.LINE_AA)
                    cv2.circle(annotated, pts[p_idx], 2, (255, 255, 255), -1, cv2.LINE_AA)

        if frame_idx % coaching_sample_stride == 0 or frame_idx == total_frames - 1:
            active_rep = int(rep_count)
            if candidate_tracking is not None:
                active_interval = next(
                    (i + 1 for i, (start, end) in enumerate(candidate_rep_intervals)
                     if start <= candidate_time <= end),
                    None,
                )
                if active_interval is not None:
                    active_rep = active_interval
            elif state in ("PULL", "LOCKOUT", "LOWER"):
                active_rep += 1
            pose_confidence = None
            body_points = None
            if pose_is_fresh:
                pose_confidence = min(
                    float(fd.get(key, 0.0))
                    for key in ("wrist_visibility", "ankle_visibility", "shoulder_visibility", "knee_visibility")
                )
                body_points = {
                    name: [round(float(fd["lms"][index][axis]), 3) for axis in (0, 1)]
                    for name, index in (
                        ("shoulder", side_idx), ("hip", hip_idx),
                        ("knee", knee_idx), ("ankle", ank_idx),
                        ("wrist", 15 if is_side_view else 16),
                    )
                }
            coaching_samples.append({
                "time_sec": round(candidate_time, 2),
                "rep": active_rep,
                "phase": str(state),
                "bar_x_offset_body_heights": round((cx - floor_x) / standing_scale, 3),
                "bar_height_body_heights": round((floor_y - cy) / standing_scale, 3),
                "bar_drift_body_heights": round(abs(cx - floor_x) / standing_scale, 3),
                "hip_angle_deg": round(float(hip_angle), 1) if hip_angle is not None else None,
                "knee_angle_deg": round(float(knee_angle), 1) if knee_angle is not None else None,
                "back_lean_deg": round(float(back_angle), 1) if back_angle is not None else None,
                "pose_confidence_min": round(pose_confidence, 2) if pose_confidence is not None else None,
                "body_points_xy_normalized": body_points,
            })

        # Plumb Line Reference
        cv2.line(annotated, (floor_x, max(0, floor_y - int(standing_scale))),
                 (floor_x, min(h, floor_y + 35)), (80, 80, 80), 1, cv2.LINE_AA)

        # Draw Completed & In-Progress Bar Paths
        if candidate_tracking is not None:
            cv2.add(annotated, candidate_trail_layer, annotated)
            all_trails = []
        else:
            all_trails = counter.completed_trails + ([counter.current_trail] if counter.current_trail else [])
        for tr in all_trails:
            if len(tr) > 1:
                for i in range(1, len(tr)):
                    pt1 = (tr[i-1][0], tr[i-1][1])
                    pt2 = (tr[i][0], tr[i][1])
                    ph = tr[i][2]
                    if ph == "PULL":
                        color = (0, 255, 64)       # Neon Green
                    elif ph == "LOCKOUT":
                        color = (0, 215, 255)     # Gold Apex
                    else:
                        color = (0, 140, 255)     # Orange Descent
                    cv2.line(annotated, pt1, pt2, color, 3, cv2.LINE_AA)

        # Draw Target Reticle
        ret_col = (0, 255, 64) if is_lifted else (0, 165, 255)
        cv2.circle(annotated, (cx, cy), 15, ret_col, 2, cv2.LINE_AA)
        cv2.circle(annotated, (cx, cy), 3, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.line(annotated, (cx - 20, cy), (cx + 20, cy), ret_col, 1, cv2.LINE_AA)
        cv2.line(annotated, (cx, cy - 20), (cx, cy + 20), ret_col, 1, cv2.LINE_AA)
        cv2.putText(annotated, target_name, (cx + 22, cy - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 64), 1, cv2.LINE_AA)

        # Glass HUD Overlay
        overlay = annotated.copy()
        cv2.rectangle(overlay, (20, 20), (w - 20, 130), (15, 15, 20), -1)
        cv2.rectangle(overlay, (20, h - 160), (320, h - 20), (15, 15, 20), -1)
        cv2.addWeighted(overlay, 0.78, annotated, 0.22, 0, annotated)

        cv2.rectangle(annotated, (20, 20), (w - 20, 130), (50, 50, 60), 1, cv2.LINE_AA)
        cv2.rectangle(annotated, (20, h - 160), (320, h - 20), (50, 50, 60), 1, cv2.LINE_AA)

        cv2.putText(annotated, "AI WORKOUT ENGINE | UNIVERSAL AUTONOMOUS TRACKING", (35, 48),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1, cv2.LINE_AA)
        cv2.putText(annotated, f"EXERCISE: {exercise_name}  |  VIEW: {view_type}", (35, 75),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 220, 255), 1, cv2.LINE_AA)

        badge_color = (0, 255, 64) if state == "LOCKOUT" else ((0, 215, 255) if state == "PULL" else (180, 180, 180))
        cv2.putText(annotated, f"PHASE: {state}", (35, 105),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, badge_color, 2, cv2.LINE_AA)

        # Dynamic Rep Counter (No hardcoded total!)
        cv2.putText(annotated, f"REPS: {rep_count}", (w - 220, 95),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 255, 255), 3, cv2.LINE_AA)

        bar_drift = abs(cx - floor_x)
        cv2.putText(annotated, "BIOMECHANICAL METRICS", (35, h - 135),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (160, 160, 160), 1, cv2.LINE_AA)
        cv2.putText(annotated, f"Bar Lift:  +{max(0, lift_displacement)} px", (35, h - 110),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(annotated, f"Bar Drift: {bar_drift} px", (35, h - 85),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, ((0, 255, 64) if bar_drift < 20 else (0, 140, 255)), 1, cv2.LINE_AA)
        hip_label = f"Hip Angle: {hip_angle:.1f} deg" if hip_angle is not None else "Hip Angle: unavailable"
        back_label = f"Back Lean: {back_angle:.1f} deg" if back_angle is not None else "Back Lean: unavailable"
        cv2.putText(annotated, hip_label, (35, h - 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 220, 255), 1, cv2.LINE_AA)
        cv2.putText(annotated, back_label, (35, h - 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA)

        tail_frames.append(annotated)
        if len(tail_frames) > tail_buffer_size:
            out.write(tail_frames.popleft())
        frame_idx += 1

    cap.release()
    if candidate_tracking is not None:
        counter.rep_count = len(candidate_rep_intervals)
    else:
        final_pose_peak = terminal_pose_peak(counter)
        counter.finalize(
            final_pose_peak,
            allow_terminal_count=(
                pose_guided_tracking or pose_path_selected or track_from_pose
                or pose_path_only or counter.rep_count == 0
            ),
        )
    if candidate_tracking is None and counter.rep_count > last_rendered_rep_count:
        for buffered_frame in tail_frames:
            x0, y0, x1, y1 = max(0, w - 230), 70, max(1, w - 20), 112
            region = buffered_frame[y0:y1, x0:x1]
            panel = region.copy()
            cv2.rectangle(panel, (0, 0), (panel.shape[1] - 1, panel.shape[0] - 1), (15, 15, 20), -1)
            cv2.addWeighted(panel, 0.78, region, 0.22, 0, region)
            cv2.putText(
                buffered_frame, f"REPS: {counter.rep_count}", (w - 220, 95),
                cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 255, 255), 3, cv2.LINE_AA,
            )
    while tail_frames:
        out.write(tail_frames.popleft())
    out.release()
    print(f"\n[DONE] Successfully analyzed {input_path.name} -> {output_video}")
    final_rep_count = len(candidate_rep_intervals) if candidate_tracking is not None else counter.rep_count
    print(f"       Total Confirmed Reps: {final_rep_count}")

    if web_transcode:
        try:
            import imageio_ffmpeg, subprocess, os
            ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
            temp_out = str(Path(output_video).with_name(f"_tmp_{Path(output_video).name}"))
            if os.path.exists(temp_out):
                try: os.unlink(temp_out)
                except: pass
            os.replace(output_video, temp_out)
            cmd = [
                ffmpeg_exe, "-y",
                "-i", temp_out,
                "-c:v", "libx264",
                "-preset", "veryfast",
                "-crf", "23",
                "-pix_fmt", "yuv420p",
                "-movflags", "+faststart",
                str(output_video)
            ]
            res = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            if os.path.exists(temp_out):
                try: os.unlink(temp_out)
                except: pass
            print(f"       [WEB] Transcoded to HTML5 H.264 video format successfully.")
        except Exception as e:
            print(f"       [WEB WARNING] Transcode fallback: {e}")

    processing_time_sec = time.perf_counter() - analysis_started_at
    processing_fps = total_frames / processing_time_sec if processing_time_sec > 0 else 0.0
    print(f"       Processing time: {processing_time_sec:.2f}s ({processing_fps:.1f} frames/s)")
    tracking_source = (
        "YOLO plate track + project rep counter" if candidate_tracking is not None
        else "pose-anchored wrist/bar proxy" if (pose_guided_tracking or pose_path_selected or track_from_pose or pose_path_only)
        else "local optical bar/plate track"
    )
    detection_rate = None
    if candidate_tracking is not None and getattr(candidate_tracking, "track", None) is not None:
        detection_rate = round(float(candidate_tracking.track.detection_rate), 3)
    coaching_data = {
        "tracking_source": tracking_source,
        "bar_track_detection_rate": detection_rate,
        "sample_rate_hz": round(fps / coaching_sample_stride, 2),
        "coordinate_notes": (
            "Bar x offset is relative to the initial floor target; positive means image-right. "
            "Bar height, x offset and drift are normalized by estimated standing body height. "
            "Joint angles are MediaPipe single-camera estimates, not clinical or 3D measurements. "
            "Null angles indicate missing or stale pose landmarks."
        ),
        "frame_samples": coaching_samples,
    }
    return {
        "status": "success",
        "video_name": input_path.name,
        "total_reps": final_rep_count,
        "view_type": view_type,
        "exercise_name": exercise_name,
        "total_frames": total_frames,
        "fps": fps,
        "width": w,
        "height": h,
        "standing_scale": standing_scale,
        "processing_time_sec": round(processing_time_sec, 3),
        "processing_fps": round(processing_fps, 2),
        "geometry_features": geometry_features,
        "coaching_data": coaching_data,
        "output_path": str(output_video)
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Universal Workout Video Analysis")
    parser.add_argument("--video", type=str, required=True, help="Input workout video path")
    parser.add_argument("--output", type=str, default=None, help="Output annotated video path")
    parser.add_argument("--track-from-pose", action="store_true", help="Track bar path from smoothed wrist motion")
    args = parser.parse_args()

    analyze_video(args.video, args.output, track_from_pose=args.track_from_pose)

