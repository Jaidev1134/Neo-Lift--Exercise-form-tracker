import os
import sys
import uuid
import time
import shutil
from pathlib import Path
from flask import Flask, render_template, request, jsonify, send_file, send_from_directory
from werkzeug.utils import secure_filename
from dotenv import load_dotenv
import json
from threading import Lock, Thread

# Ensure current directory is in path
BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / '.env')
sys.path.insert(0, str(BASE_DIR))

from analyze_workout import analyze_video

app = Flask(__name__)
app.config['SECRET_KEY'] = 'cv-workout-vision-2026-secret'
app.config['UPLOAD_FOLDER'] = BASE_DIR / 'uploads'
app.config['OUTPUT_FOLDER'] = BASE_DIR / 'outputs'
app.config['MAX_CONTENT_LENGTH'] = 500 * 1024 * 1024  # 500MB maximum upload limit
CHAT_REQUESTS = {}
CHAT_REQUEST_LIMIT = 12
ANALYSIS_SESSIONS = {}
ANALYSIS_SESSIONS_LOCK = Lock()

# Create directories if they do not exist
app.config['UPLOAD_FOLDER'].mkdir(parents=True, exist_ok=True)
app.config['OUTPUT_FOLDER'].mkdir(parents=True, exist_ok=True)

ALLOWED_EXTENSIONS = {'.mp4', '.mov', '.avi', '.mkv', '.webm', '.m4v'}

# Benchmark reference sample list for quick 1-click testing
SAMPLE_VIDEOS = [
    {"id": "Video-70961.mp4", "name": "Video-70961.mp4", "desc": "Sumo Front (320kg Red Plates - 1 Rep)"},
    {"id": "Video-98597.mp4", "name": "Video-98597.mp4", "desc": "Conventional Side Left (2 Reps)"},
    {"id": "Video-80052.mp4", "name": "Video-80052.mp4", "desc": "Conventional Side Right (295kg PR - 2 Reps)"},
    {"id": "Video-85011.mp4", "name": "Video-85011.mp4", "desc": "Sumo Front-Angled (Cast-Iron 250kg - 1 Rep)"},
    {"id": "Video-94649.mp4", "name": "Video-94649.mp4", "desc": "Sumo Front-Angled (Eleiko - 3 Reps)"},
    {"id": "Video-88623.mp4", "name": "Video-88623.mp4", "desc": "Conventional Front-Angled (6 Reps)"},
    {"id": "Video-88397.mp4", "name": "Video-88397.mp4", "desc": "Sumo Front-Angled (1 Rep)"},
    {"id": "Video-20969.mp4", "name": "Video-20969.mp4", "desc": "Sumo Front-Angled (9 Reps High-Volume)"},
]


def _gemini_client():
    from google import genai
    from google.genai import types
    return genai.Client(
        api_key=os.environ['GEMINI_API_KEY'],
        http_options=types.HttpOptions(
            retry_options=types.HttpRetryOptions(attempts=1)
        ),
    )


def _gemini_service_busy(error):
    message = str(error).lower()
    return (
        getattr(error, 'code', None) == 503
        or 'high demand' in message
        or 'service_unavailable' in message
    )


def _prepare_gemini_video(analysis_id):
    with ANALYSIS_SESSIONS_LOCK:
        session = ANALYSIS_SESSIONS.get(analysis_id)
        if session is None:
            return
        video_path = session['video_path']
    try:
        client = _gemini_client()
        remote_file = client.files.upload(file=video_path)
        deadline = time.monotonic() + 300
        while str(remote_file.state).split('.')[-1].upper() not in {'ACTIVE', 'FAILED'}:
            if time.monotonic() >= deadline:
                raise TimeoutError('Gemini video processing timed out.')
            time.sleep(2)
            remote_file = client.files.get(name=remote_file.name)
        if str(remote_file.state).split('.')[-1].upper() != 'ACTIVE':
            raise RuntimeError('Gemini could not process this video file.')

        with ANALYSIS_SESSIONS_LOCK:
            current = ANALYSIS_SESSIONS.get(analysis_id)
            if current is None or current.get('closed'):
                try:
                    client.files.delete(name=remote_file.name)
                except Exception:
                    app.logger.exception('Could not delete abandoned Gemini video')
                return
            current.update({
                'status': 'ready',
                'gemini_file_name': remote_file.name,
                'gemini_file_uri': remote_file.uri,
                'gemini_mime_type': remote_file.mime_type or 'video/mp4',
            })
    except Exception as error:
        app.logger.exception('Gemini video preparation failed')
        with ANALYSIS_SESSIONS_LOCK:
            current = ANALYSIS_SESSIONS.get(analysis_id)
            if current is not None:
                current.update({'status': 'error', 'error': str(error)[:300]})


def _register_analysis_session(video_path, result, filename):
    analysis_id = uuid.uuid4().hex
    status = 'preparing' if os.environ.get('GEMINI_API_KEY', '').strip() else 'unavailable'
    context = {
        'filename': filename,
        'exercise_name': result.get('exercise_name'),
        'view_type': result.get('view_type'),
        'total_reps': result.get('total_reps'),
        'fps': result.get('fps'),
        'resolution': f"{result.get('width', 0)}x{result.get('height', 0)}",
        'total_frames': result.get('total_frames'),
        'geometry_features': result.get('geometry_features', {}),
        'coaching_data': result.get('coaching_data', {}),
    }
    with ANALYSIS_SESSIONS_LOCK:
        ANALYSIS_SESSIONS[analysis_id] = {
            'video_path': str(video_path),
            'context': context,
            'status': status,
            'interaction_id': None,
            'gemini_file_name': None,
            'lock': Lock(),
            'closed': False,
        }
    if status == 'preparing':
        Thread(target=_prepare_gemini_video, args=(analysis_id,), daemon=True).start()
    return analysis_id


def _delete_gemini_resources(session):
    try:
        client = _gemini_client()
        if session.get('interaction_id'):
            try:
                client.interactions.delete(id=session['interaction_id'])
            except Exception:
                app.logger.exception('Could not delete Gemini interaction')
        if session.get('gemini_file_name'):
            try:
                client.files.delete(name=session['gemini_file_name'])
            except Exception:
                app.logger.exception('Could not delete Gemini video file')
    except Exception:
        app.logger.exception('Could not fully clean up Gemini session resources')


@app.route('/')
def index():
    # Filter available sample videos that exist on disk
    available_samples = [s for s in SAMPLE_VIDEOS if (BASE_DIR / s['id']).exists()]
    return render_template(
        'index.html',
        samples=available_samples,
        chat_configured=bool(os.environ.get('GEMINI_API_KEY'))
    )


@app.route('/api/chat/status/<analysis_id>')
def coach_session_status(analysis_id):
    with ANALYSIS_SESSIONS_LOCK:
        session = ANALYSIS_SESSIONS.get(analysis_id)
        if session is None:
            return jsonify({'status': 'error', 'message': 'Analysis session expired. Analyze the video again.'}), 404
        return jsonify({'status': session['status'], 'message': session.get('error')})


@app.route('/api/chat', methods=['POST'])
def deadlift_chat():
    if not os.environ.get('GEMINI_API_KEY', '').strip():
        return jsonify({'status': 'error', 'message': 'Gemini is not configured.'}), 503
    if request.content_length and request.content_length > 16 * 1024:
        return jsonify({'status': 'error', 'message': 'Chat request is too large.'}), 413

    data = request.get_json(silent=True) or {}
    analysis_id = data.get('analysis_id')
    message = data.get('message')
    if not isinstance(analysis_id, str) or len(analysis_id) > 64:
        return jsonify({'status': 'error', 'message': 'Missing video analysis session.'}), 400
    if not isinstance(message, str) or not message.strip() or len(message) > 2000:
        return jsonify({'status': 'error', 'message': 'Enter a question up to 2,000 characters.'}), 400

    now = time.monotonic()
    client_ip = request.remote_addr or 'unknown'
    recent_requests = [stamp for stamp in CHAT_REQUESTS.get(client_ip, []) if now - stamp < 60]
    if len(recent_requests) >= CHAT_REQUEST_LIMIT:
        CHAT_REQUESTS[client_ip] = recent_requests
        return jsonify({'status': 'error', 'message': 'Please wait a minute before sending more messages.'}), 429
    recent_requests.append(now)
    CHAT_REQUESTS[client_ip] = recent_requests

    with ANALYSIS_SESSIONS_LOCK:
        session = ANALYSIS_SESSIONS.get(analysis_id)
    if session is None or session.get('closed'):
        return jsonify({'status': 'error', 'message': 'This video analysis session expired. Analyze the video again.'}), 404
    if session['status'] == 'preparing':
        return jsonify({'status': 'error', 'message': 'Preparing the video for Gemini. Try again in a few seconds.'}), 409
    if session['status'] != 'ready':
        return jsonify({'status': 'error', 'message': session.get('error') or 'Gemini could not prepare this video.'}), 503

    if not session['lock'].acquire(blocking=False):
        return jsonify({'status': 'error', 'message': 'Wait for the current coach reply to finish.'}), 409
    try:
        client = _gemini_client()
        model = session.get('model') or os.environ.get('GEMINI_MODEL', 'gemini-3.5-flash-lite').strip()
        interaction_id = session.get('interaction_id')
        if interaction_id:
            interaction_input = {
                'previous_interaction_id': interaction_id,
                'input': message.strip(),
            }
            system_instruction = None
        else:
            system_instruction = (
                'You are Lift Coach, a practical deadlift movement explainer. The user video '
                'is attached and the application supplies timestamped MediaPipe pose and bar '
                'tracker samples. Answer questions about this exact clip, cite approximate '
                'timestamps and rep numbers when evidence supports it, and distinguish what '
                'you visually observe from numeric estimates. Use the tracker samples for bar '
                'path and the pose samples for hip, knee, and back angles. Do not invent '
                'measurements, do not treat low-confidence or missing landmarks as facts, '
                'and explicitly mention single-camera perspective/occlusion limits. Explain '
                'one or two actionable cues at a time. Keep the reply concise unless asked '
                'for detail. Do not diagnose injury or claim a '
                'clinical form assessment; if pain is reported, advise stopping that painful '
                'lift and consulting a qualified clinician. Analyzer context and measurement '
                'definitions: ' + json.dumps(session['context'], ensure_ascii=False, allow_nan=False)
            )
            first_prompt = (
                'Review the attached deadlift video and the timestamped tracker/pose data. '
                'Use them together for the conversation. Treat the tracker output as an '
                'estimate, not ground truth. The user asks: ' + message.strip()
            )
            interaction_input = {
                'input': [
                    {'type': 'video', 'uri': session['gemini_file_uri'],
                     'mime_type': session['gemini_mime_type']},
                    {'type': 'text', 'text': first_prompt},
                ],
                'system_instruction': system_instruction,
            }

        models_to_try = [model]
        fallback_model = os.environ.get('GEMINI_FALLBACK_MODEL', 'gemini-3.1-flash-lite').strip()
        if not interaction_id and fallback_model and fallback_model not in models_to_try:
            models_to_try.append(fallback_model)
        interaction = None
        for candidate_model in models_to_try:
            try:
                interaction = client.interactions.create(
                    model=candidate_model,
                    **interaction_input,
                    generation_config={'max_output_tokens': 700, 'thinking_level': 'low'},
                    timeout=120,
                )
                model = candidate_model
                break
            except Exception as provider_error:
                if candidate_model != models_to_try[-1] and _gemini_service_busy(provider_error):
                    app.logger.warning(
                        'Gemini model %s is busy; retrying with %s',
                        candidate_model, models_to_try[1]
                    )
                    continue
                raise
        response_text = (interaction.output_text or '').strip()
        if not response_text:
            raise RuntimeError('Gemini returned an empty response.')
        session['interaction_id'] = interaction.id
        session['model'] = model
        return jsonify({'status': 'success', 'reply': response_text})
    except Exception as error:
        app.logger.exception('Video-aware Gemini coaching request failed')
        if error.__class__.__name__ in {'APITimeoutError', 'ReadTimeout', 'TimeoutError'}:
            return jsonify({
                'status': 'error',
                'message': 'Gemini is taking longer than usual to analyze this clip. Please try your question again.'
            }), 504
        if _gemini_service_busy(error):
            return jsonify({
                'status': 'error',
                'message': 'Gemini is temporarily busy. Please try again in a minute.'
            }), 503
        return jsonify({
            'status': 'error',
            'message': 'Gemini could not answer from this video. Check the API key, model, and quota, then try again.'
        }), 502
    finally:
        session['lock'].release()


@app.route('/api/chat/cleanup', methods=['POST'])
def cleanup_coach_session():
    data = request.get_json(silent=True) or {}
    analysis_id = data.get('analysis_id')
    if not isinstance(analysis_id, str):
        return jsonify({'status': 'success'})
    with ANALYSIS_SESSIONS_LOCK:
        session = ANALYSIS_SESSIONS.pop(analysis_id, None)
        if session is not None:
            session['closed'] = True
    if session is not None:
        _delete_gemini_resources(session)
    return jsonify({'status': 'success'})


@app.route('/api/upload', methods=['POST'])
def upload_and_analyze():
    if 'video' not in request.files:
        return jsonify({"status": "error", "message": "No video file provided"}), 400

    file = request.files['video']
    if file.filename == '':
        return jsonify({"status": "error", "message": "No file selected"}), 400

    suffix = Path(file.filename).suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        return jsonify({
            "status": "error",
            "message": f"Unsupported format '{suffix}'. Allowed formats: {', '.join(ALLOWED_EXTENSIONS)}"
        }), 400

    # Generate a unique timestamped file stem to avoid collisions
    orig_clean = secure_filename(Path(file.filename).stem) or "workout"
    unique_id = f"{int(time.time())}_{uuid.uuid4().hex[:6]}"
    input_filename = f"{orig_clean}_{unique_id}{suffix}"
    output_filename = f"annotated_{orig_clean}_{unique_id}.mp4"

    input_path = app.config['UPLOAD_FOLDER'] / input_filename
    output_path = app.config['OUTPUT_FOLDER'] / output_filename

    # Save uploaded file
    file.save(str(input_path))

    try:
        t_start = time.time()
        print(f"\n[Flask Backend] Received upload: {input_filename} ({input_path.stat().st_size / 1e6:.2f} MB)")
        result = analyze_video(str(input_path), str(output_path), web_transcode=True)
        t_elapsed = time.time() - t_start
        analysis_id = _register_analysis_session(input_path, result, file.filename)

        return jsonify({
            "status": "success",
            "filename": file.filename,
            "processed_time_sec": round(t_elapsed, 2),
            "processing_fps": result.get("processing_fps"),
            "original_url": f"/media/uploads/{input_filename}",
            "annotated_url": f"/media/outputs/{output_filename}",
            "download_url": f"/api/download/{output_filename}",
            "total_reps": result.get("total_reps", 0),
            "analysis_id": analysis_id,
            "view_type": result.get("view_type", "UNKNOWN"),
            "exercise_name": result.get("exercise_name", "DEADLIFT"),
            "fps": result.get("fps", 30.0),
            "total_frames": result.get("total_frames", 0),
            "resolution": f"{result.get('width', 0)}x{result.get('height', 0)}"
        })

    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({"status": "error", "message": str(e)}), 500


@app.route('/api/analyze-sample', methods=['POST'])
def analyze_sample():
    data = request.get_json() or {}
    sample_id = data.get('sample_id')

    if not sample_id:
        return jsonify({"status": "error", "message": "No sample specified"}), 400

    input_path = BASE_DIR / sample_id
    if not input_path.exists():
        return jsonify({"status": "error", "message": f"Sample video '{sample_id}' not found"}), 404

    unique_id = f"{int(time.time())}_{uuid.uuid4().hex[:6]}"
    output_filename = f"annotated_sample_{input_path.stem}_{unique_id}.mp4"
    output_path = app.config['OUTPUT_FOLDER'] / output_filename

    # Copy sample to uploads directory for clean reference
    dest_input = app.config['UPLOAD_FOLDER'] / f"sample_{input_path.name}"
    if not dest_input.exists():
        shutil.copy2(str(input_path), str(dest_input))

    try:
        t_start = time.time()
        print(f"\n[Flask Backend] Analyzing benchmark sample: {sample_id}")
        result = analyze_video(str(input_path), str(output_path), web_transcode=True)
        t_elapsed = time.time() - t_start
        analysis_id = _register_analysis_session(input_path, result, input_path.name)

        return jsonify({
            "status": "success",
            "filename": input_path.name,
            "processed_time_sec": round(t_elapsed, 2),
            "original_url": f"/media/uploads/{dest_input.name}",
            "annotated_url": f"/media/outputs/{output_filename}",
            "download_url": f"/api/download/{output_filename}",
            "total_reps": result.get("total_reps", 0),
            "analysis_id": analysis_id,
            "view_type": result.get("view_type", "UNKNOWN"),
            "exercise_name": result.get("exercise_name", "DEADLIFT"),
            "fps": result.get("fps", 30.0),
            "total_frames": result.get("total_frames", 0),
            "resolution": f"{result.get('width', 0)}x{result.get('height', 0)}"
        })

    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({"status": "error", "message": str(e)}), 500


@app.route('/media/<folder>/<filename>')
def serve_media(folder, filename):
    safe_folder = "uploads" if folder == "uploads" else "outputs"
    dir_path = app.config['UPLOAD_FOLDER'] if safe_folder == "uploads" else app.config['OUTPUT_FOLDER']
    file_path = dir_path / filename

    if not file_path.exists():
        return "File not found", 404

    # Stream video with HTTP 206 Partial Content support for seeking
    return send_file(
        str(file_path),
        mimetype="video/mp4",
        as_attachment=False,
        conditional=True
    )


@app.route('/api/download/<filename>')
def download_output(filename):
    safe_filename = secure_filename(filename)
    file_path = app.config['OUTPUT_FOLDER'] / safe_filename

    if not file_path.exists():
        return jsonify({"status": "error", "message": "File not found"}), 404

    return send_file(
        str(file_path),
        as_attachment=True,
        download_name=safe_filename,
        mimetype="video/mp4"
    )


@app.route('/api/health')
def health():
    return jsonify({
        "status": "online",
        "engine": "MediaPipe Pose + Kinematic Inertial Tracker",
        "benchmark_samples": len(SAMPLE_VIDEOS)
    })


if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    print("=" * 60)
    print(f" AI Workout Vision Web Server Starting")
    print(f" URL: http://127.0.0.1:{port}")
    print("=" * 60)
    app.run(host='0.0.0.0', port=port, debug=False)

