from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle


OUT = Path(__file__).resolve().parent / "outputs" / "model4_architecture.png"
OUT.parent.mkdir(parents=True, exist_ok=True)

NAVY = "#17324D"
BLUE = "#2878A5"
TEAL = "#20877A"
PURPLE = "#7759A6"
INK = "#243746"
MUTED = "#526777"
LINE = "#688092"
PALE_BLUE = "#EDF4F8"
PALE_GREEN = "#EDF6F3"
PALE_PURPLE = "#F3F0F8"
WHITE = "#FFFFFF"

fig, ax = plt.subplots(figsize=(18, 12), dpi=300)
fig.patch.set_facecolor("#FAFCFD")
ax.set_facecolor("#FAFCFD")
ax.set_xlim(0, 18)
ax.set_ylim(0, 12)
ax.axis("off")


def lane(y, height, label, fill):
    ax.add_patch(FancyBboxPatch(
        (0.28, y), 17.44, height,
        boxstyle="round,pad=0.015,rounding_size=0.12",
        facecolor=fill, edgecolor="#D8E2E9", linewidth=0.8, zorder=0,
    ))
    ax.text(0.55, y + height - 0.24, label.upper(), fontsize=8.2,
            fontweight="bold", color=MUTED, va="top", ha="left",
            family="DejaVu Sans", zorder=1)


def box(x, y, w, h, title, body, color=BLUE, fontsize=8.2, title_size=10.2):
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.06,rounding_size=0.10",
        facecolor=WHITE, edgecolor=color, linewidth=1.45, zorder=3,
    ))
    ax.add_patch(Rectangle((x + 0.01, y + h - 0.11), w - 0.02, 0.10,
                           facecolor=color, edgecolor="none", zorder=4))
    ax.text(x + 0.15, y + h - 0.24, title, fontsize=title_size,
            fontweight="bold", color=NAVY, ha="left", va="top",
            family="DejaVu Sans", zorder=5)
    ax.text(x + 0.15, y + h - 0.52, body, fontsize=fontsize,
            color=INK, ha="left", va="top", linespacing=1.35,
            family="DejaVu Sans", zorder=5)


def arrow(start, end, color=LINE, style="-", rad=0.0, lw=1.45,
          mutation=13, zorder=2):
    ax.add_patch(FancyArrowPatch(
        start, end, arrowstyle="-|>", mutation_scale=mutation,
        linewidth=lw, color=color, linestyle=style,
        connectionstyle=f"arc3,rad={rad}", zorder=zorder,
    ))


ax.text(9, 11.62, "NEO-LIFT | Model 4 Processing Architecture",
        ha="center", va="center", fontsize=19, fontweight="bold",
        color=NAVY, family="DejaVu Sans")
ax.text(9, 11.28,
        "Current analyzer: MediaPipe pose + adaptive bar/plate tracking + pose-validated cyclic rep counting",
        ha="center", va="center", fontsize=9.6, color=MUTED,
        family="DejaVu Sans")

lane(8.90, 1.95, "1  Video input and pose extraction", PALE_BLUE)
box(0.75, 9.20, 3.50, 1.08, "Video input",
    "Uploaded or sample deadlift clip\nOpenCV reads frames, FPS and dimensions", BLUE)
box(5.20, 9.20, 3.55, 1.08, "Frame preparation",
    "Detects letterbox borders from early frames\nCrops borders when present", BLUE)
box(9.70, 9.20, 3.55, 1.08, "MediaPipe Pose Landmarker",
    "Estimates up to three people per frame\nSelects the likely lifter and extracts landmarks", BLUE)
box(14.15, 9.20, 3.00, 1.08, "Pose signals",
    "Wrist, ankle, hip, shoulder, knee\nVisibility and body-scale measurements", BLUE,
    fontsize=7.8, title_size=9.6)
arrow((4.28, 9.74), (5.02, 9.74))
arrow((8.78, 9.74), (9.52, 9.74))
arrow((13.28, 9.74), (13.97, 9.74))

lane(6.65, 1.88, "2  Camera, stance and setup calibration", PALE_GREEN)
box(12.65, 6.98, 4.50, 1.08, "Geometry feature extraction",
    "Aggregates shoulder, stance, grip and knee widths\nNormalizes measurements by estimated standing height", TEAL)
box(6.70, 6.98, 4.60, 1.08, "Stance and camera-view estimate",
    "Geometry KNN predicts sumo/conventional stance\nSVM plus shoulder-order rules estimate side/front/rear view", TEAL)
box(0.75, 6.98, 4.50, 1.08, "Setup and target calibration",
    "Finds a plausible setup frame and body scale\nChooses a plate or pose-anchored bar target; scales motion thresholds", TEAL)
arrow((14.90, 9.12), (14.90, 8.14), color=TEAL)
arrow((12.57, 7.52), (11.38, 7.52), color=TEAL)
arrow((6.65, 7.52), (5.34, 7.52), color=TEAL)

lane(3.90, 2.40, "", PALE_PURPLE)
ax.text(17.42, 6.06, "3  ADAPTIVE TRACKING AND REPETITION INFERENCE",
        fontsize=8.2, fontweight="bold", color=MUTED, va="top", ha="right",
        family="DejaVu Sans", zorder=1)
box(0.75, 4.38, 4.80, 1.20, "Primary tracking routes",
    "Probe selects a pose-guided wrist/bar path or\nbounded local template matching (NCC)\nVelocity prediction limits each local search", PURPLE)
box(6.60, 4.38, 4.80, 1.20, "Optional YOLO plate fallback",
    "Triggered for selected front-view cases or\nwhen the initial optical path finds no reps\nAccepted only when detection/track quality gates pass", PURPLE,
    fontsize=7.9)
box(12.45, 4.38, 4.70, 1.20, "Track selection and pose check",
    "Uses the accepted bar/plate trajectory\nPose-derived wrist displacement can corroborate\nvertical travel and rep lockout", PURPLE,
    fontsize=7.9)
arrow((3.00, 6.90), (3.00, 5.70), color=TEAL, lw=1.25)
arrow((5.63, 4.98), (6.52, 4.98), color=PURPLE, style="--", lw=1.2)
arrow((11.45, 4.98), (12.37, 4.98), color=PURPLE, style="--", lw=1.2)
ax.text(6.05, 5.13, "if configured fallback condition", fontsize=7.0,
        color=PURPLE, ha="center", va="bottom", family="DejaVu Sans")
arrow((5.50, 4.48), (5.77, 4.08), color=PURPLE, lw=1.1)
arrow((5.77, 4.08), (12.08, 4.08), color=PURPLE, lw=1.1)
arrow((12.08, 4.08), (12.53, 4.47), color=PURPLE, lw=1.1)
ax.text(8.95, 4.12, "primary path when YOLO fallback is not selected",
        fontsize=6.8, color=PURPLE, ha="center", va="bottom",
        family="DejaVu Sans", bbox={"facecolor": PALE_PURPLE, "edgecolor": "none", "pad": 1.5})

box(4.35, 2.72, 9.30, 0.84, "Cyclic repetition state machine",
    "STANDBY → PULL → LOCKOUT → LOWER → FLOOR_PAUSE; hysteresis, minimum duration,\npose-confirmed lockout and end-of-video finalization reduce spurious counts", NAVY,
    fontsize=8.2, title_size=10.0)
arrow((14.80, 4.30), (9.00, 3.64), color=NAVY, rad=0.0, lw=1.5)

lane(0.38, 2.05, "4  Biomechanics, rendering and results", PALE_BLUE)
box(0.75, 0.72, 4.80, 1.02, "Biomechanical measurements",
    "Hip, knee and back angles from pose landmarks\nBar lift/drift, rep phases and sampled coaching signals", BLUE,
    fontsize=7.8)
box(6.60, 0.72, 4.80, 1.02, "Annotated video",
    "Overlays skeleton, selected target, motion trail,\nphase, rep count and available angle/track metrics", BLUE,
    fontsize=7.8)
box(12.45, 0.72, 4.70, 1.02, "Analysis result to web app",
    "Returns reps, stance/exercise, camera view,\nprocessing time, tracking source and output-video path", BLUE,
    fontsize=7.8)
arrow((6.20, 2.66), (3.20, 1.82), color=BLUE, rad=0.0)
arrow((8.95, 2.66), (8.95, 1.82), color=BLUE)
arrow((11.80, 2.66), (14.75, 1.82), color=BLUE, rad=0.0)
arrow((5.63, 1.23), (6.52, 1.23), color=BLUE)
arrow((11.48, 1.23), (12.37, 1.23), color=BLUE)

ax.text(9, 0.15,
        "Note: single-camera pose and geometry outputs are estimates; camera alignment, occlusion and detector coverage affect results.  |  Source: analyze_workout.py (analyze_video)",
        ha="center", va="center", fontsize=7.0, color=MUTED,
        family="DejaVu Sans")

fig.savefig(OUT, dpi=300, bbox_inches="tight", facecolor=fig.get_facecolor())
print(OUT)
