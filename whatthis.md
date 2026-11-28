# What Is NEO-LIFT CV?

NEO-LIFT is a computer-vision project that analyzes deadlift videos. It estimates body pose, stance, camera view, bar/plate movement and repetition count, then produces an annotated video through a Flask web app.

## How a clip is analyzed

1. OpenCV reads and prepares the video frames.
2. MediaPipe estimates body landmarks such as wrists, shoulders, hips, knees and ankles.
3. Geometry from those landmarks estimates sumo or conventional stance, camera view and the lifter's relative body scale.
4. The analyzer initializes a bar or plate target and selects pose-guided/local image tracking. An optional YOLO plate detector is used only for selected fallback conditions.
5. A five-state counter estimates completed repetitions; the app draws the skeleton, target/trail, phase and measurements onto an output video.

The full overview is in [`engineering.md`](engineering.md); the figure is [`outputs/model4_architecture.png`](outputs/model4_architecture.png).

## Current saved results

On 35 filename-labeled videos, the current frontend analyzer (Model 4) matched repetition counts exactly on 32 clips (91.43%; MAE 0.0857). Stance and camera-view accuracy were each 34/35 (97.14%). The assigned five-clip subset scored 5/5 on rep count but was examined during development, so this is not an independent test result. Full tables and failed clips are in [`outputs/calibration/four_model_frontend_35_metrics.txt`](outputs/calibration/four_model_frontend_35_metrics.txt).

## Important limits

- The app analyzes an uploaded or sample video offline; it is not live webcam coaching.
- Pose, camera view, stance, angles and bar paths are estimates from a single view.
- The evaluation set is small and was examined during development. A separate untouched dataset is needed for generalization claims.
- No frame-level ground truth currently measures bar localization accuracy.
- Optional YOLO analysis depends on the `.candidate_velocity_lift/` checkout, which is actively imported by the analyzer.

## Run it

Install dependencies with `pip install -r requirements.txt`, then run `python app.py` or `run_app.bat` on Windows. Open `http://127.0.0.1:5000`. To analyze a single video from the command line:

```powershell
python analyze_workout.py --video "path/to/video.mp4" --output "annotated.mp4"
```
