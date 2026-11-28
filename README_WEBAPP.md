# NEO-LIFT Web App

The Flask application provides a browser interface for uploading a deadlift video, running the offline NEO-LIFT analyzer, viewing the annotated result beside the original, and downloading the output.

## Launch

From the project directory, run:

```powershell
python app.py
```

Alternatively, run `run_app.bat` on Windows. Open `http://127.0.0.1:5000` after the server starts. The application binds to `0.0.0.0` and uses port 5000 by default; `PORT` can override the port.

Install dependencies first with `pip install -r requirements.txt` in the intended Python environment. The MediaPipe pose task model is bundled in `form_check/pose_landmarker_lite.task`. The optional YOLO plate fallback loads its model and Python modules from `.candidate_velocity_lift/`.

## Upload and analysis

- Accepted extensions: MP4, MOV, AVI, MKV, WEBM and M4V.
- Maximum request size: 500 MB.
- The upload is staged in `uploads/`; generated annotated videos are written to `outputs/`.
- Flask calls `analyze_workout.analyze_video`, the same analyzer used in the Model 4 comparison.
- Analysis is offline video processing. Progress is not live frame-by-frame inference; the browser receives the result after analysis completes.
- The result page provides original and annotated video playback, summary fields, and a download action.

The analyzer estimates repetition count, stance, camera view, joint angles and bar/plate path from a single camera. These are not clinical or 3D motion-capture measurements. On the saved 35-clip evaluation, Model 4 matched filename rep counts on 32/35 clips (91.43%); the assigned 5-clip subset scored 5/5 but was examined during development. See [`outputs/calibration/four_model_frontend_35_metrics.txt`](outputs/calibration/four_model_frontend_35_metrics.txt) for metrics, failure cases, and caveats.

## Optional Gemini coach

The results page can offer video-specific chat if a Gemini API key is configured. Create a private project-root `.env` using `.env.example` and set:

```text
GEMINI_API_KEY=your_key
```

Optional settings `GEMINI_MODEL` and `GEMINI_FALLBACK_MODEL` select the primary and fallback model. The chat uploads the original video and timestamped analysis context to Gemini. Application session records are held in server memory and disappear when Flask restarts. The app requests remote resource cleanup when **Analyze Another** is selected. Keep `.env` private; it is excluded by `.gitignore`.

## Main routes

| Route | Purpose |
|---|---|
| `/` | Render the upload page and available sample clips |
| `/api/upload` | Analyze an uploaded video |
| `/api/analyze-sample` | Analyze an available bundled sample clip |
| `/media/<folder>/<filename>` | Serve staged input or generated output media |
| `/api/download/<filename>` | Download an output video |
| `/api/health` | Report server health and sample count |
| `/api/chat` and `/api/chat/status/<analysis_id>` | Optional Gemini coach operations |
| `/api/chat/cleanup` | Request cleanup of the associated Gemini resources |

The curated 35-video evaluation set is in `dataset_deadlift/`; it is not the same as the optional sample list shown by the web page.
