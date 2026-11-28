document.addEventListener('DOMContentLoaded', () => {
  // DOM Elements
  const dropZone = document.getElementById('dropZone');
  const videoInput = document.getElementById('videoInput');
  const browseBtn = document.getElementById('browseBtn');
  const dropPrompt = document.getElementById('dropPrompt');
  const selectedFileView = document.getElementById('selectedFileView');
  const selectedFileName = document.getElementById('selectedFileName');
  const selectedFileSize = document.getElementById('selectedFileSize');
  const removeFileBtn = document.getElementById('removeFileBtn');
  const analyzeBtn = document.getElementById('analyzeBtn');
  const uploadForm = document.getElementById('uploadForm');

  // Processing Overlay Elements
  const processingOverlay = document.getElementById('processingOverlay');
  const processingStatusText = document.getElementById('processingStatusText');
  const progressBarFill = document.getElementById('progressBarFill');
  const elapsedTimer = document.getElementById('elapsedTimer');
  const hudSteps = [
    document.getElementById('step1'),
    document.getElementById('step2'),
    document.getElementById('step3'),
    document.getElementById('step4'),
    document.getElementById('step5'),
  ];

  // Results Elements
  const resultsSection = document.getElementById('resultsSection');
  const resultsVideoName = document.getElementById('resultsVideoName');
  const coachChatForm = document.getElementById('coachChatForm');
  const coachChatInput = document.getElementById('coachChatInput');
  const coachChatMessages = document.getElementById('coachChatMessages');
  const coachChatSend = document.getElementById('coachChatSend');
  const coachChatFootnote = document.getElementById('coachChatFootnote');
  const coachChatStatus = document.getElementById('coachChatStatus');
  const metricReps = document.getElementById('metricReps');
  const metricRepsSub = document.getElementById('metricRepsSub');
  const metricExercise = document.getElementById('metricExercise');
  const metricView = document.getElementById('metricView');
  const metricRes = document.getElementById('metricRes');
  const metricFps = document.getElementById('metricFps');

  // Players
  const annotatedVideoPlayer = document.getElementById('annotatedVideoPlayer');
  const annotatedSource = document.getElementById('annotatedSource');
  const originalVideoPlayer = document.getElementById('originalVideoPlayer');
  const originalSource = document.getElementById('originalSource');
  const splitOriginalPlayer = document.getElementById('splitOriginalPlayer');
  const splitOriginalSource = document.getElementById('splitOriginalSource');
  const splitAnnotatedPlayer = document.getElementById('splitAnnotatedPlayer');
  const splitAnnotatedSource = document.getElementById('splitAnnotatedSource');

  const downloadBtn = document.getElementById('downloadBtn');
  const resetBtn = document.getElementById('resetBtn');

  // Sample items
  const sampleItems = document.querySelectorAll('.sample-item');

  let selectedFile = null;
  let timerInterval = null;
  let stepInterval = null;
  let activeAnalysisId = null;
  let coachStatusPoll = 0;

  coachChatForm.addEventListener('submit', async (event) => {
    event.preventDefault();
    const question = coachChatInput.value.trim();
    if (!question || coachChatSend.disabled) return;

    appendCoachMessage(question, 'user-message');
    coachChatInput.value = '';
    coachChatSend.disabled = true;
    coachChatFootnote.textContent = 'Thinking…';

    try {
      const response = await fetch('/api/chat', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ analysis_id: activeAnalysisId, message: question }),
      });
      const result = await response.json();
      if (!response.ok || result.status !== 'success') {
        appendCoachMessage(result.message || 'The coach could not answer. Please try again.', 'coach-error-message');
        coachChatFootnote.textContent = response.status === 504
          ? 'Gemini timed out; your uploaded video is still ready. Try sending the question again.'
          : 'Message not sent. Check the setup and try again.';
        return;
      }

      appendCoachMessage(result.reply, 'assistant-message');
      coachChatFootnote.textContent = 'General coaching information only. Stop if a lift causes pain.';
    } catch (error) {
      appendCoachMessage('Could not reach the coach. Check your connection and try again.', 'coach-error-message');
      coachChatFootnote.textContent = 'Message not sent. Check your connection and try again.';
    } finally {
      coachChatSend.disabled = false;
      coachChatInput.focus();
    }
  });

  function appendCoachMessage(text, className) {
    const message = document.createElement('div');
    message.className = `coach-message ${className}`;
    message.textContent = text;
    coachChatMessages.appendChild(message);
    coachChatMessages.scrollTop = coachChatMessages.scrollHeight;
  }

  function cleanupCoachSession() {
    const previousId = activeAnalysisId;
    activeAnalysisId = null;
    coachStatusPoll++;
    if (previousId) {
      fetch('/api/chat/cleanup', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ analysis_id: previousId }),
      }).catch(() => {});
    }
  }

  async function resetCoachChat(analysis = {}) {
    cleanupCoachSession();
    activeAnalysisId = analysis.analysis_id || null;
    coachChatMessages.replaceChildren();
    coachChatInput.value = '';
    coachChatInput.disabled = true;
    coachChatSend.disabled = true;
    appendCoachMessage('Preparing your uploaded clip and tracker measurements for Gemini…', 'assistant-message');
    coachChatFootnote.textContent = 'The original clip and its pose/bar measurements are being sent securely to Gemini.';

    if (!activeAnalysisId) {
      setCoachStatus('VIDEO REQUIRED', 'not-configured');
      coachChatMessages.replaceChildren();
      appendCoachMessage('Upload and analyze a deadlift video to start a video-specific conversation.', 'assistant-message');
      coachChatFootnote.textContent = 'The coach will unlock after an analyzed clip is ready.';
      return;
    }

    const thisPoll = ++coachStatusPoll;
    for (let attempt = 0; attempt < 150 && thisPoll === coachStatusPoll; attempt++) {
      try {
        const response = await fetch(`/api/chat/status/${encodeURIComponent(activeAnalysisId)}`);
        const result = await response.json();
        if (!response.ok || result.status === 'error') {
          setCoachStatus('VIDEO EXPIRED', 'not-configured');
          coachChatFootnote.textContent = result.message || 'Analyze this video again to start a new chat.';
          break;
        }
        if (result.status === 'ready') {
          setCoachStatus('VIDEO READY', 'configured');
          coachChatMessages.replaceChildren();
          appendCoachMessage('I’ve reviewed the uploaded clip and the pose/bar-path measurements. Ask me about a specific rep or moment.', 'assistant-message');
          coachChatInput.disabled = false;
          coachChatSend.disabled = false;
          coachChatFootnote.textContent = 'Video-aware coaching. Measurements are single-camera estimates, not medical advice.';
          break;
        }
        if (result.status === 'error' || result.status === 'unavailable') {
          setCoachStatus(result.status === 'unavailable' ? 'API KEY REQUIRED' : 'VIDEO ERROR', 'not-configured');
          coachChatFootnote.textContent = result.message || 'Gemini could not prepare this clip.';
          break;
        }
        setCoachStatus('PREPARING VIDEO', 'configured');
        await new Promise(resolve => setTimeout(resolve, 2000));
      } catch (error) {
        setCoachStatus('CONNECTION ERROR', 'not-configured');
        coachChatFootnote.textContent = 'Could not check Gemini video preparation status.';
        break;
      }
    }
  }

  function setCoachStatus(text, stateClass) {
    coachChatStatus.textContent = text;
    coachChatStatus.className = `coach-chat-status ${stateClass}`;
  }

  // --- Drag and Drop Events ---
  ['dragenter', 'dragover'].forEach(evt => {
    dropZone.addEventListener(evt, (e) => {
      e.preventDefault();
      e.stopPropagation();
      dropZone.classList.add('dragover');
    });
  });

  ['dragleave', 'drop'].forEach(evt => {
    dropZone.addEventListener(evt, (e) => {
      e.preventDefault();
      e.stopPropagation();
      dropZone.classList.remove('dragover');
    });
  });

  dropZone.addEventListener('drop', (e) => {
    const files = e.dataTransfer.files;
    if (files && files.length > 0) {
      handleFileSelected(files[0]);
    }
  });

  browseBtn.addEventListener('click', (e) => {
    e.stopPropagation();
    videoInput.click();
  });

  dropZone.addEventListener('click', () => {
    if (!selectedFile) {
      videoInput.click();
    }
  });

  videoInput.addEventListener('change', () => {
    if (videoInput.files && videoInput.files.length > 0) {
      handleFileSelected(videoInput.files[0]);
    }
  });

  removeFileBtn.addEventListener('click', (e) => {
    e.stopPropagation();
    clearSelectedFile();
  });

  function handleFileSelected(file) {
    const validExtensions = ['.mp4', '.mov', '.avi', '.mkv', '.webm', '.m4v'];
    const fileName = file.name.toLowerCase();
    const isValid = validExtensions.some(ext => fileName.endsWith(ext));

    if (!isValid) {
      alert(`Invalid video file. Please upload a supported format (${validExtensions.join(', ')}).`);
      return;
    }

    selectedFile = file;
    selectedFileName.textContent = file.name;
    selectedFileSize.textContent = (file.size / (1024 * 1024)).toFixed(2) + ' MB';

    dropPrompt.classList.add('hidden');
    selectedFileView.classList.remove('hidden');
    analyzeBtn.disabled = false;
  }

  function clearSelectedFile() {
    selectedFile = null;
    videoInput.value = '';
    dropPrompt.classList.remove('hidden');
    selectedFileView.classList.add('hidden');
    analyzeBtn.disabled = true;
  }

  // --- Form Submission (Upload Video) ---
  uploadForm.addEventListener('submit', async (e) => {
    e.preventDefault();
    if (!selectedFile) return;

    const formData = new FormData();
    formData.append('video', selectedFile);

    startProcessingUI(selectedFile.name);

    try {
      const response = await fetch('/api/upload', {
        method: 'POST',
        body: formData,
      });

      const result = await response.json();
      stopProcessingUI();

      if (response.ok && result.status === 'success') {
        renderResults(result);
      } else {
        alert('Error analyzing video: ' + (result.message || 'Unknown server error'));
      }
    } catch (err) {
      stopProcessingUI();
      console.error(err);
      alert('Network or processing error occurred: ' + err.message);
    }
  });

  // --- Sample Benchmark Runner ---
  sampleItems.forEach(item => {
    item.addEventListener('click', async () => {
      const sampleId = item.getAttribute('data-id');
      if (!sampleId) return;

      startProcessingUI(sampleId);

      try {
        const response = await fetch('/api/analyze-sample', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ sample_id: sampleId }),
        });

        const result = await response.json();
        stopProcessingUI();

        if (response.ok && result.status === 'success') {
          renderResults(result);
        } else {
          alert('Error analyzing sample video: ' + (result.message || 'Unknown error'));
        }
      } catch (err) {
        stopProcessingUI();
        console.error(err);
        alert('Network or processing error: ' + err.message);
      }
    });
  });

  // --- Processing UI Controls ---
  function startProcessingUI(videoTitle) {
    processingOverlay.classList.remove('hidden');
    let elapsed = 0.0;
    elapsedTimer.textContent = 'Processing: 0.0s';
    progressBarFill.style.width = '10%';

    // Reset steps
    hudSteps.forEach((step, idx) => {
      step.className = 'hud-step' + (idx === 0 ? ' active' : '');
      step.querySelector('.step-check').textContent = idx === 0 ? '○' : '○';
    });

    const stepMessages = [
      'Extracting lifter kinematics via MediaPipe 33-point posture mesh...',
      'Classifying camera angle & lifter stance geometry...',
      'Pinpointing physical barbell sleeve collar / plate on floor...',
      'Tracking vertical displacement & counting hysteresis reps...',
      'Transcoding high-fidelity HTML5 H.264 video output...',
    ];

    let currentStep = 0;
    processingStatusText.textContent = stepMessages[0];

    timerInterval = setInterval(() => {
      elapsed += 0.2;
      elapsedTimer.textContent = `Processing: ${elapsed.toFixed(1)}s`;
    }, 200);

    stepInterval = setInterval(() => {
      if (currentStep < hudSteps.length - 1) {
        hudSteps[currentStep].classList.remove('active');
        hudSteps[currentStep].classList.add('completed');
        hudSteps[currentStep].querySelector('.step-check').textContent = '✓';

        currentStep++;
        hudSteps[currentStep].classList.add('active');
        processingStatusText.textContent = stepMessages[currentStep];
        progressBarFill.style.width = `${Math.min(90, (currentStep + 1) * 20)}%`;
      }
    }, 3000);
  }

  function stopProcessingUI() {
    clearInterval(timerInterval);
    clearInterval(stepInterval);
    progressBarFill.style.width = '100%';
    setTimeout(() => {
      processingOverlay.classList.add('hidden');
    }, 400);
  }

  // --- Render Results ---
  function renderResults(data) {
    resetCoachChat(data);
    resultsSection.classList.remove('hidden');
    resultsVideoName.textContent = data.filename || 'Workout Video Analysis';

    metricReps.textContent = data.total_reps !== undefined ? data.total_reps : 0;
    metricRepsSub.textContent = (data.total_reps === 1) ? '1 Complete Rep' : `${data.total_reps} Reps Verified`;

    metricExercise.textContent = data.exercise_name || 'DEADLIFT';
    metricView.textContent = data.view_type || 'STANDARD';
    metricRes.textContent = data.resolution || '1080x1920';
    metricFps.textContent = `${data.fps || 30.0} FPS • ${data.total_frames || 0} Frames (${data.processed_time_sec || 0}s processing • ${data.processing_fps || 0} analyzed FPS)`;

    // Set video sources with cache-busting timestamp
    const ts = Date.now();
    const annUrl = `${data.annotated_url}?t=${ts}`;
    const origUrl = `${data.original_url}?t=${ts}`;

    // Single Annotated Player
    annotatedSource.src = annUrl;
    annotatedVideoPlayer.load();

    // Single Original Player
    originalSource.src = origUrl;
    originalVideoPlayer.load();

    // Side by side players
    splitOriginalSource.src = origUrl;
    splitOriginalPlayer.load();

    splitAnnotatedSource.src = annUrl;
    splitAnnotatedPlayer.load();

    // Download Button
    downloadBtn.href = data.download_url || annUrl;
    downloadBtn.setAttribute('download', `annotated_${data.filename || 'workout.mp4'}`);

    // Scroll to results
    resultsSection.scrollIntoView({ behavior: 'smooth', block: 'start' });

    // Autoplay annotated player
    annotatedVideoPlayer.play().catch(() => {
      // Autoplay with audio might require user gesture, controls remain active
    });
  }

  // --- Reset UI ---
  resetBtn.addEventListener('click', () => {
    cleanupCoachSession();
    clearSelectedFile();
    annotatedVideoPlayer.pause();
    originalVideoPlayer.pause();
    splitOriginalPlayer.pause();
    splitAnnotatedPlayer.pause();
    resultsSection.classList.add('hidden');
    window.scrollTo({ top: 0, behavior: 'smooth' });
  });

  // --- Tab Switcher ---
  const tabBtns = document.querySelectorAll('.tab-btn');
  const tabContents = {
    annotated: document.getElementById('tabAnnotated'),
    original: document.getElementById('tabOriginal'),
    split: document.getElementById('tabSplit'),
  };

  tabBtns.forEach(btn => {
    btn.addEventListener('click', () => {
      tabBtns.forEach(b => b.classList.remove('active'));
      btn.classList.add('active');

      const targetTab = btn.getAttribute('data-tab');
      Object.keys(tabContents).forEach(key => {
        if (key === targetTab) {
          tabContents[key].classList.add('active');
        } else {
          tabContents[key].classList.remove('active');
        }
      });
    });
  });

  // Sync playback for split comparison mode
  splitAnnotatedPlayer.addEventListener('play', () => {
    splitOriginalPlayer.play().catch(() => {});
  });
  splitAnnotatedPlayer.addEventListener('pause', () => {
    splitOriginalPlayer.pause();
  });
  splitAnnotatedPlayer.addEventListener('seeking', () => {
    splitOriginalPlayer.currentTime = splitAnnotatedPlayer.currentTime;
  });
});

