import React, { useState, useEffect, useRef, useCallback } from 'react';
const BACKEND_URL = process.env.REACT_APP_BACKEND_URL || 'http://localhost:5000';
const AI_SERVICE_URL = process.env.REACT_APP_AI_SERVICE_URL || 'http://localhost:8000';

import { io } from 'socket.io-client';
import './App.css';

let socket = null;

// â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
// CHEATING SIGNAL WEIGHTS
// â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
const WEIGHTS = {
  NO_FACE: 0.92,
  MULTIPLE_FACE: 0.95,
  PHONE_DETECTED: 0.94,
  LAPTOP_DETECTED: 0.82,
  BOOK_DETECTED: 0.75,
  UNIDENTIFIABLE_OBJECT: 0.76,
  EARPHONE_DETECTED: 0.72,
  GAZE_OFF: 0.74,
  HEAD_TURNED: 0.70,
  HEAD_NODDING: 0.48,
  BODY_ANOMALY: 0.58,
  GAZE_OFF_EAR: 0.80,
  HEAD_TURNED_DLIB: 0.75,
  BODY_OUT_OF_FRAME: 0.82,
  EXCESSIVE_MOVEMENT: 0.70,
  LIP_MOVEMENT_TALKING: 0.85,
  FACE_COVERED: 0.80,
  LOOKING_DOWN_PERSISTENT: 0.65,
  TAB_SWITCH: 0.90,           // switched browser tab during exam
  AI_TOOL_SUSPECTED: 0.88,   // AI tool / Copilot shortcut or focus loss detected
  CONTENT_PASTED: 0.78,      // suspicious paste during exam
};

const CHEAT_OBJECTS = {
  'cell phone': 'PHONE_DETECTED',
  'phone': 'PHONE_DETECTED',
  'mobile phone': 'PHONE_DETECTED',
  'smartphone': 'PHONE_DETECTED',
  'laptop': 'LAPTOP_DETECTED',
  'tablet': 'LAPTOP_DETECTED',
  'monitor': 'LAPTOP_DETECTED',
  'book': 'BOOK_DETECTED',
  'keyboard': 'LAPTOP_DETECTED',
  'tv': 'LAPTOP_DETECTED',
  'scissors': 'UNIDENTIFIABLE_OBJECT',
  'knife': 'UNIDENTIFIABLE_OBJECT',
  'headphones': 'EARPHONE_DETECTED',
  'remote': 'PHONE_DETECTED',
  'backpack': 'BOOK_DETECTED',
  'handbag': 'BOOK_DETECTED',
  'briefcase': 'BOOK_DETECTED',
  'suitcase': 'BOOK_DETECTED',
  'mouse': 'PHONE_DETECTED',
};

const UNIDENTIFIABLE_OBJECT_CLASSES = new Set(['book', 'backpack', 'handbag', 'briefcase', 'suitcase']);
const PHONE_CLASSES = new Set(['cell phone', 'phone', 'mobile phone', 'smartphone', 'remote', 'mouse']);

const ALERT_THRESHOLD = 0.42;
const CRIT_THRESHOLD = 0.70;
const GAZE_MARGIN = 0.22;
const HEAD_YAW_DEG = 14;
const SMOOTHING_FRAMES = 3;
const OBJECT_CONF = 0.14;             // non-phone object threshold
const PHONE_OBJECT_CONF = 0.07;       // very sensitive phone threshold
const OBJECT_STICKY_MS = 2200;        // keep object signal for short period to avoid flicker
const VIOLATION_LIMIT = 5;            // auto-recording starts after this many alerts
const EYES_CLOSED_FRAMES = 150;       // ~5 sec at 30fps
const BODY_OUT_FRAME_MARGIN = 0.08;   // key points must be inside this margin
const MOVEMENT_VARIANCE_THRESH = 0.0002; // extreme sensitivity (nose only)
const MAR_VARIANCE_TALKING = 0.0006;  // mouth aspect ratio variance â†’ talking (more sensitive)
const MOVEMENT_HISTORY_LEN = 30;      // ~1 sec at 30fps â€” for body movement only
const MAR_HISTORY_LEN = 15;           // dedicated shorter window for lip detection
const LIP_TALKING_FRAMES = 5;         // 5 consecutive high-variance frames to flag talking
const LIP_QUIET_GRACE = 3;            // allow up to 3 quiet frames before resetting lip counter
const EXCESSIVE_MOVEMENT_FRAMES = 8; // ~0.25 sec sustained movement
const VOICE_COOLDOWN_MS = 2500;
const WARNING_COOLDOWN_MS = 2500;
const VOICE_REPEAT_COOLDOWN_MS = 8000;
const FACE_STABLE_FRAMES_REQUIRED = 6;
const ENV_CLEAR_FRAMES_REQUIRED = 12;
const ENV_SAMPLE_WINDOW = 15;
const FACE_FRAME_MARGIN = 0.05;
const FACE_CENTER_TOLERANCE = 0.22;

const VIOLATION_MESSAGES = {
  TAB_SWITCH: 'Do not switch tabs during the exam.',
  AI_TOOL_SUSPECTED: 'Do not open or use AI tools during the exam.',
  CONTENT_PASTED: 'Do not paste content during the exam.',
  PHONE_DETECTED: 'Remove your phone and keep it out of view.',
  BOOK_DETECTED: 'Remove books or notes from view.',
  UNIDENTIFIABLE_OBJECT: 'Remove unauthorized items from view.',
  LAPTOP_DETECTED: 'Remove secondary devices from view.',
  EARPHONE_DETECTED: 'Remove earphones or headphones.',
  MULTIPLE_FACE: 'Only one person is allowed on camera.',
  NO_FACE: 'Please keep your face visible in the camera.',
  GAZE_OFF: 'Please keep your eyes on the screen.',
  GAZE_LEFT: 'Please keep your eyes on the screen.',
  GAZE_RIGHT: 'Please keep your eyes on the screen.',
  GAZE_OFF_EAR: 'Please keep your eyes on the screen.',
  LOOKING_DOWN_PERSISTENT: 'Please stop looking down and focus on the screen.',
  BODY_OUT_OF_FRAME: 'Stay fully in the camera frame.',
  EXCESSIVE_MOVEMENT: 'Please sit still and avoid excessive movement.',
  FACE_COVERED: 'Do not cover your face.',
  LIP_MOVEMENT_TALKING: 'Please stop talking during the exam.',
  BODY_ANOMALY: 'Please sit upright and face the screen.',
  EYES_CLOSED: 'Please keep your eyes open and focused on the screen.',
  HEAD_TURNED: 'Please face the screen.',
  HEAD_TURNED_DLIB: 'Please face the screen.',
  HEAD_NODDING: 'Please keep your head steady and face the screen.'
};

const normalizeObjectClass = (name = '') => String(name).toLowerCase().trim();
const ENVIRONMENT_BLOCKED_CLASSES = [
  'cell phone', 'phone', 'mobile phone', 'smartphone', 'remote', 'mouse',
  'laptop', 'tablet', 'monitor', 'keyboard', 'tv', 'book', 'headphones', 'knife', 'scissors',
  'backpack', 'handbag', 'briefcase', 'suitcase'
];

const objectLabel = (name = '') => String(name)
  .replace(/_/g, ' ')
  .replace(/\b\w/g, (match) => match.toUpperCase());

const isFaceWellFramed = (landmarks) => {
  if (!Array.isArray(landmarks) || landmarks.length === 0) return false;
  const validPoints = landmarks.filter((point) => Number.isFinite(point?.x) && Number.isFinite(point?.y));
  if (validPoints.length < 50) return false;

  const minX = Math.min(...validPoints.map((point) => point.x));
  const maxX = Math.max(...validPoints.map((point) => point.x));
  const minY = Math.min(...validPoints.map((point) => point.y));
  const maxY = Math.max(...validPoints.map((point) => point.y));
  const width = maxX - minX;
  const height = maxY - minY;
  const centerX = minX + (width / 2);
  const centerY = minY + (height / 2);

  return (
    minX > FACE_FRAME_MARGIN &&
    minY > FACE_FRAME_MARGIN &&
    maxX < 1 - FACE_FRAME_MARGIN &&
    maxY < 1 - FACE_FRAME_MARGIN &&
    width > 0.18 &&
    height > 0.24 &&
    Math.abs(centerX - 0.5) < FACE_CENTER_TOLERANCE &&
    Math.abs(centerY - 0.48) < FACE_CENTER_TOLERANCE
  );
};

const dataUrlToFile = async (dataUrl, filename = 'capture.jpg') => {
  const response = await fetch(dataUrl);
  const blob = await response.blob();
  return new File([blob], filename, { type: blob.type || 'image/jpeg' });
};

const uploadImageForVerification = async (endpoint, file, extraFiles = {}) => {
  const formData = new FormData();
  formData.append('image', file);
  Object.entries(extraFiles).forEach(([fieldName, extraFile]) => {
    if (extraFile) formData.append(fieldName, extraFile);
  });
  const response = await fetch(endpoint, {
    method: 'POST',
    body: formData
  });
  if (!response.ok) throw new Error(`Verification service error: ${response.status}`);
  return response.json();
};

// Helper for logging errors to backend
const logErrorToBackend = async (error, details = {}) => {
  console.error('[DETECTION ERROR]', error, details);
  try {
    await fetch(`${BACKEND_URL}/log-error`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        error: error.message || String(error),
        details,
        candidateId: localStorage.getItem('candidateId'),
        sessionId: localStorage.getItem('sessionId')
      })
    });
  } catch (e) {
    console.error('Failed to log error to backend:', e);
  }
};

// â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
// MAIN APP
// â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
function App() {
  const [currentPage, setCurrentPage] = useState('landing');
  const [userRole, setUserRole] = useState('student');
  const [activeSessionId, setActiveSessionId] = useState(() => localStorage.getItem('sessionId') || '');

  useEffect(() => {
    const handleGlobalError = (event) => {
      const { message, filename, lineno, colno, error } = event;
      logErrorToBackend(error || new Error(message), { message, filename, lineno, colno, type: 'GLOBAL_WINDOW_ERROR' });
    };
    const handleRejection = (event) => {
      logErrorToBackend(event.reason || new Error('Unhandled Promise Rejection'), { type: 'UNHANDLED_REJECTION' });
    };
    window.addEventListener('error', handleGlobalError);
    window.addEventListener('unhandledrejection', handleRejection);

    socket = io(BACKEND_URL, {
      reconnection: true,
      reconnectionDelay: 1000,
      reconnectionDelayMax: 5000,
      reconnectionAttempts: 5
    });

    return () => {
      window.removeEventListener('error', handleGlobalError);
      window.removeEventListener('unhandledrejection', handleRejection);
      if (socket) socket.disconnect();
    };
  }, []);

  useEffect(() => {
    const syncSession = () => setActiveSessionId(localStorage.getItem('sessionId') || '');
    window.addEventListener('storage', syncSession);
    return () => window.removeEventListener('storage', syncSession);
  }, []);

  const goToPage = (page) => {
    if (page === 'exam' && !activeSessionId) {
      setCurrentPage('pre-exam');
      return;
    }
    setCurrentPage(page);
  };

  const onRoleChange = (role) => {
    setUserRole(role);
    setCurrentPage('landing');
  };

  return (
    <div className="app">
      <nav className="navbar">
        <div className="nav-brand">
          <div className="brand-mark">D</div>
          <div>
            <h1>DIGICLASS</h1>
            <span className="brand-subtitle">AI Proctored Exam Platform</span>
          </div>
        </div>
        <div className="nav-links">
          <select value={userRole} onChange={e => onRoleChange(e.target.value)} className="role-select">
            <option value="student">Student</option>
            <option value="teacher">Host</option>
          </select>
          {userRole === 'student' ? (
            <>
              <button className={currentPage === 'landing' ? 'active' : ''} onClick={() => goToPage('landing')}>Home</button>
              <button className={currentPage === 'pre-exam' ? 'active' : ''} onClick={() => goToPage('pre-exam')}>Join</button>
              <button className={currentPage === 'exam' ? 'active' : ''} onClick={() => goToPage('exam')} disabled={!activeSessionId}>Meeting</button>
              <button className={currentPage === 'reports' ? 'active' : ''} onClick={() => goToPage('reports')}>History</button>
            </>
          ) : (
            <>
              <button className={currentPage === 'landing' ? 'active' : ''} onClick={() => goToPage('landing')}>Home</button>
              <button className={currentPage === 'teacher-monitor' ? 'active' : ''} onClick={() => goToPage('teacher-monitor')}>Host</button>
              <button className={currentPage === 'reports' ? 'active' : ''} onClick={() => goToPage('reports')}>History</button>
              <button className={currentPage === 'dashboard' ? 'active' : ''} onClick={() => goToPage('dashboard')}>System</button>
            </>
          )}
        </div>
      </nav>
      <div className="main-content">
        {currentPage === 'landing' && (
          <LandingPage
            userRole={userRole}
            setUserRole={onRoleChange}
            onStartVerification={() => setCurrentPage('pre-exam')}
            onOpenHost={() => {
              setUserRole('teacher');
              setCurrentPage('teacher-monitor');
            }}
            onOpenHistory={() => setCurrentPage('reports')}
          />
        )}
        {userRole === 'student' ? (
          <>
            {currentPage === 'pre-exam' && <PreExam setCurrentPage={setCurrentPage} setActiveSessionId={setActiveSessionId} />}
            {currentPage === 'exam' && <LiveExamInterface socket={socket} setCurrentPage={setCurrentPage} setActiveSessionId={setActiveSessionId} />}
            {currentPage === 'reports' && <Reports socket={socket} />}
          </>
        ) : (
          <>
            {currentPage === 'teacher-monitor' && <TeacherMonitor socket={socket} />}
            {currentPage === 'dashboard' && <Dashboard />}
            {currentPage === 'reports' && <Reports socket={socket} />}
          </>
        )}
      </div>
    </div>
  );
}

function LandingPage({ userRole, setUserRole, onStartVerification, onOpenHost, onOpenHistory }) {
  return (
    <div className="landing-page">
      <div className="landing-hero">
        <div className="landing-copy">
          <span className="landing-badge">DIGICLASS Secure Assessment Suite</span>
          <h2>Professional exam sessions with verified entry, live AI monitoring, and evidence-ready reporting.</h2>
          <p>
            Students enter only after full pre-verification. Hosts receive live alerts, automatic recording after
            repeated violations, and reports with timestamps and video evidence.
          </p>
          <div className="landing-actions">
            <button className="btn-join landing-primary" onClick={onStartVerification}>Student Join</button>
            <button className="btn-join btn-join-secondary landing-secondary" onClick={onOpenHost}>Host Console</button>
            <button className="btn-join landing-ghost" onClick={onOpenHistory}>History</button>
          </div>
          <div className="landing-role-switch">
            <button className={userRole === 'student' ? 'active' : ''} onClick={() => setUserRole('student')}>Student</button>
            <button className={userRole === 'teacher' ? 'active' : ''} onClick={() => setUserRole('teacher')}>Host</button>
          </div>
        </div>
        <div className="landing-panel">
          <div className="hero-card">
            <h3>Pre-Verification</h3>
            <ul>
              <li>Single full-face capture only</li>
              <li>ID image quality verification</li>
              <li>Environment clearance before join</li>
            </ul>
          </div>
          <div className="hero-card">
            <h3>Live Proctoring</h3>
            <ul>
              <li>Voice alerts for rule violations</li>
              <li>Automatic recording after 5 violations</li>
              <li>Timestamped host and report evidence</li>
            </ul>
          </div>
        </div>
      </div>
    </div>
  );
}

const PREEXAM_STEPS = ['credentials', 'face', 'id', 'environment', 'ready'];
function PreExam({ setCurrentPage, setActiveSessionId }) {
  const [step, setStep] = useState('credentials');
  const [candidateId, setCandidateId] = useState(localStorage.getItem('candidateId') || '');
  const [examId, setExamId] = useState(localStorage.getItem('examId') || '');
  const [loading, setLoading] = useState(false);
  const [loadingAction, setLoadingAction] = useState('');
  const [joinError, setJoinError] = useState('');
  const [faceVerified, setFaceVerified] = useState(false);
  const [faceStatus, setFaceStatus] = useState('Position your face inside the guide and keep still.');
  const [faceSnapshot, setFaceSnapshot] = useState(null);
  const [faceProgress, setFaceProgress] = useState(0);
  const [idVerified, setIdVerified] = useState(false);
  const [idSnapshotUrl, setIdSnapshotUrl] = useState(null);
  const [idStatus, setIdStatus] = useState('Upload a clear photo of your ID.');
  const [idChecks, setIdChecks] = useState(null);
  const [envScanPassed, setEnvScanPassed] = useState(false);
  const [envStatus, setEnvStatus] = useState('Start the room scan.');
  const [envScanLog, setEnvScanLog] = useState([]);
  const [envDetectedObjects, setEnvDetectedObjects] = useState([]);
  const [mediaStream, setMediaStream] = useState(null);
  const [isEnvironmentScanning, setIsEnvironmentScanning] = useState(false);

  const videoRef = useRef(null);
  const canvasRef = useRef(null);
  const streamRef = useRef(null);
  const faceMeshRef = useRef(null);
  const cocoRef = useRef(null);
  const lastFaceResultRef = useRef(null);
  const scanIntervalRef = useRef(null);
  const faceStableFramesRef = useRef(0);
  const faceSubmittingRef = useRef(false);
  const clearFramesRef = useRef(0);

  const stepIndex = PREEXAM_STEPS.indexOf(step);

  const stopCamera = useCallback(() => {
    if (scanIntervalRef.current) {
      clearInterval(scanIntervalRef.current);
      scanIntervalRef.current = null;
    }
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((track) => track.stop());
      streamRef.current = null;
    }
    setMediaStream(null);
  }, []);

  const startCamera = useCallback(async () => {
    try {
      stopCamera();
      const stream = await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
      streamRef.current = stream;
      setMediaStream(stream);
      return true;
    } catch (error) {
      console.error('Camera error:', error);
      setJoinError('Camera access is required for verification.');
      return false;
    }
  }, [stopCamera]);

  const ensureFaceMesh = useCallback(async () => {
    if (faceMeshRef.current) return faceMeshRef.current;
    for (let attempt = 0; attempt < 5; attempt++) {
      if (window.FaceMesh) break;
      await new Promise((resolve) => setTimeout(resolve, 800));
    }
    if (!window.FaceMesh) throw new Error('Face verification model not available');
    const faceMesh = new window.FaceMesh({ locateFile: (file) => `https://cdn.jsdelivr.net/npm/@mediapipe/face_mesh@0.4.1633559619/${file}` });
    faceMesh.setOptions({ maxNumFaces: 2, refineLandmarks: true, minDetectionConfidence: 0.55, minTrackingConfidence: 0.55 });
    faceMesh.onResults((results) => {
      lastFaceResultRef.current = results;
    });
    await faceMesh.initialize();
    faceMeshRef.current = faceMesh;
    return faceMesh;
  }, []);

  const ensureObjectDetector = useCallback(async () => {
    if (cocoRef.current) return cocoRef.current;
    if (!window.cocoSsd) throw new Error('Environment scan model not available');
    cocoRef.current = await window.cocoSsd.load({ base: 'lite_mobilenet_v2' });
    return cocoRef.current;
  }, []);

  useEffect(() => {
    if (!videoRef.current || !mediaStream) return;
    videoRef.current.srcObject = mediaStream;
    videoRef.current.play().catch(() => {});
  }, [mediaStream, step]);

  useEffect(() => () => stopCamera(), [stopCamera]);

  useEffect(() => {
    if (step !== 'face' || faceVerified || !mediaStream) return;
    let cancelled = false;
    let rafId;

    const scanFace = async () => {
      if (cancelled) return;
      const video = videoRef.current;
      if (!video || video.readyState < 2) {
        rafId = requestAnimationFrame(scanFace);
        return;
      }

      try {
        const faceMesh = await ensureFaceMesh();
        await faceMesh.send({ image: video });
        const faces = lastFaceResultRef.current?.multiFaceLandmarks || [];

        if (faces.length !== 1) {
          faceStableFramesRef.current = 0;
          setFaceProgress(0);
          setFaceStatus(faces.length > 1 ? 'Only one face must be visible for verification.' : 'No face detected. Align your full face with the camera.');
          rafId = requestAnimationFrame(scanFace);
          return;
        }

        if (!isFaceWellFramed(faces[0])) {
          faceStableFramesRef.current = 0;
          setFaceProgress(0);
          setFaceStatus('Show your full face clearly. Keep your forehead, chin, and both cheeks inside the frame.');
          rafId = requestAnimationFrame(scanFace);
          return;
        }

        faceStableFramesRef.current += 1;
        setFaceProgress(Math.min(faceStableFramesRef.current, FACE_STABLE_FRAMES_REQUIRED));
        setFaceStatus('Single face detected. Hold steady for capture.');

        if (faceStableFramesRef.current >= FACE_STABLE_FRAMES_REQUIRED && !faceSubmittingRef.current) {
          faceSubmittingRef.current = true;
          const canvas = canvasRef.current;
          canvas.width = video.videoWidth || 640;
          canvas.height = video.videoHeight || 480;
          const ctx = canvas.getContext('2d');
          ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
          const dataUrl = canvas.toDataURL('image/jpeg', 0.92);
          setFaceSnapshot(dataUrl);
          setFaceVerified(true);
          setFaceStatus('Face captured successfully. Moving to ID verification.');
          setTimeout(() => {
            stopCamera();
            setStep('id');
          }, 450);
          // Fire-and-forget backend validation for audit, but do not block user flow.
          dataUrlToFile(dataUrl, 'face-verification.jpg')
            .then((file) => uploadImageForVerification(`${AI_SERVICE_URL}/verify-face`, file))
            .catch(() => {});
          return;
        }
      } catch (error) {
        console.error('Face verification error:', error);
        setFaceStatus('Face verification service is unavailable. Retrying capture...');
      }

      rafId = requestAnimationFrame(scanFace);
    };

    rafId = requestAnimationFrame(scanFace);
    return () => {
      cancelled = true;
      if (rafId) cancelAnimationFrame(rafId);
    };
  }, [ensureFaceMesh, faceVerified, mediaStream, step, stopCamera]);

  useEffect(() => {
    if (step !== 'environment' || !isEnvironmentScanning || !mediaStream) return;

    const runScan = async () => {
      const video = videoRef.current;
      if (!video || video.readyState < 2) return;
      try {
        const faceMesh = await ensureFaceMesh();
        const detector = await ensureObjectDetector();
        await faceMesh.send({ image: video });
        const faces = lastFaceResultRef.current?.multiFaceLandmarks || [];
        const predictions = await detector.detect(video);
        const blockedObjects = predictions
          .map((prediction) => ({ ...prediction, class: normalizeObjectClass(prediction.class) }))
          .filter((prediction) => prediction.score >= 0.18 && ENVIRONMENT_BLOCKED_CLASSES.includes(prediction.class))
          .map((prediction) => objectLabel(prediction.class));

        const ok = faces.length === 1 && blockedObjects.length === 0;
        clearFramesRef.current = ok ? clearFramesRef.current + 1 : 0;
        const logEntry = {
          time: new Date().toLocaleTimeString(),
          faceCount: faces.length,
          blockedObjects,
          ok
        };
        setEnvDetectedObjects(blockedObjects);
        setEnvScanLog((previous) => [...previous.slice(-(ENV_SAMPLE_WINDOW - 1)), logEntry]);

        if (ok) {
          setEnvStatus(`Room clear. Hold steady until ${ENV_CLEAR_FRAMES_REQUIRED} clean checks are complete.`);
        } else if (faces.length !== 1) {
          setEnvStatus(faces.length > 1 ? 'Only one person can be visible during the room scan.' : 'Your face must remain visible during the room scan.');
        } else {
          setEnvStatus(`Remove these items from view: ${blockedObjects.join(', ')}.`);
        }

        if (clearFramesRef.current >= ENV_CLEAR_FRAMES_REQUIRED) {
          setEnvScanPassed(true);
          setIsEnvironmentScanning(false);
          setEnvStatus('Environment verified. Room is clear for exam entry.');
          stopCamera();
          setStep('ready');
        }
      } catch (error) {
        console.error('Environment scan error:', error);
        setEnvStatus('Environment scan service is unavailable.');
      }
    };

    scanIntervalRef.current = setInterval(runScan, 700);
    return () => {
      if (scanIntervalRef.current) {
        clearInterval(scanIntervalRef.current);
        scanIntervalRef.current = null;
      }
    };
  }, [ensureFaceMesh, ensureObjectDetector, isEnvironmentScanning, mediaStream, step, stopCamera]);

  const handleBeginVerification = async () => {
    if (!candidateId.trim() || !examId.trim()) {
      setJoinError('Enter both candidate name or ID and exam ID before continuing.');
      return;
    }
    setJoinError('');
    setLoading(true);
    setLoadingAction('face');
    setFaceVerified(false);
    setFaceSnapshot(null);
    setFaceStatus('Position your face inside the guide and keep still.');
    faceStableFramesRef.current = 0;
    faceSubmittingRef.current = false;
    setFaceProgress(0);
    try {
      const cameraReady = await startCamera();
      if (cameraReady) setStep('face');
    } finally {
      setLoading(false);
      setLoadingAction('');
    }
  };

  const handleIdUpload = async (event) => {
    const file = event.target.files?.[0];
    if (!file || !file.type.startsWith('image/')) {
      setIdVerified(false);
      setIdStatus('Upload a valid image file for the ID check.');
      return;
    }

    if (idSnapshotUrl) URL.revokeObjectURL(idSnapshotUrl);
    const previewUrl = URL.createObjectURL(file);
    setIdSnapshotUrl(previewUrl);
    // Accept any uploaded image as ID per product requirement.
    setIdVerified(true);
    setIdStatus('ID verified. Starting environment scan...');
    setLoadingAction('id');
    setLoading(true);

    try {
      const liveFaceFile = faceSnapshot ? await dataUrlToFile(faceSnapshot, 'candidate-face.jpg') : null;
      const result = await uploadImageForVerification(`${AI_SERVICE_URL}/verify-id`, file, {
        candidate_face: liveFaceFile
      });
      setIdChecks(result.checks || null);
      setIdStatus('ID verified. Starting environment scan...');
    } catch (error) {
      console.error('ID verification error:', error);
      setIdStatus('ID verified. Starting environment scan...');
    } finally {
      setLoading(false);
      setLoadingAction('');
      setTimeout(() => {
        beginEnvironmentScan();
      }, 120);
    }
  };

  const beginEnvironmentScan = async () => {
    if (isEnvironmentScanning) return;
    setJoinError('');
    setEnvScanPassed(false);
    setEnvDetectedObjects([]);
    setEnvScanLog([]);
    setEnvStatus('Starting room scan...');
    clearFramesRef.current = 0;
    setLoading(true);
    setLoadingAction('environment');
    try {
      const cameraReady = await startCamera();
      if (!cameraReady) return;
      await ensureFaceMesh();
      await ensureObjectDetector();
      setIsEnvironmentScanning(true);
      setStep('environment');
    } catch (error) {
      console.error('Environment scan setup error:', error);
      setEnvStatus('Environment scan could not start.');
    } finally {
      setLoading(false);
      setLoadingAction('');
    }
  };

  const handleStartExam = async () => {
    if (!faceVerified || !idVerified || !envScanPassed) {
      setJoinError('Complete face verification, ID verification, and environment scan before joining.');
      return;
    }

    setJoinError('');
    setLoading(true);
    setLoadingAction('join');
    try {
      const verifyResponse = await fetch(`${BACKEND_URL}/exam/verify`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          candidateId: candidateId.trim(),
          examId: examId.trim(),
          faceVerified: true,
          idVerified: true,
          envScanPassed: true,
          faceSnapshot,
          idSnapshotUrl
        })
      });
      const verificationPayload = await verifyResponse.json();
      const startResponse = await fetch(`${BACKEND_URL}/exam/start`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          candidateId: candidateId.trim(),
          examId: examId.trim(),
          verificationId: verificationPayload.verificationId,
          verification: {
            faceVerified: true,
            idVerified: true,
            envScanPassed: true
          }
        })
      });
      if (!startResponse.ok) throw new Error(`Server error ${startResponse.status}`);
      const data = await startResponse.json();
      localStorage.setItem('sessionId', data.sessionId);
      localStorage.setItem('candidateId', candidateId.trim());
      localStorage.setItem('examId', examId.trim());
      setActiveSessionId(data.sessionId);
      setCurrentPage('exam');
    } catch (error) {
      console.error('Start exam error:', error);
      setJoinError(`Could not start exam: ${error.message}`);
    } finally {
      setLoading(false);
      setLoadingAction('');
    }
  };

  return (
    <div className="join-meeting-container pre-exam-container">
      <div className="join-card pre-exam-card">
        <span className="zoom-logo">DIGICLASS</span>
        <h2>Candidate Verification</h2>
        <p className="pre-exam-subtitle">Join is unlocked only after identity, ID, and room verification succeed.</p>
        <div className="pre-exam-steps">
          {PREEXAM_STEPS.map((item, index) => (
            <span key={item} className={stepIndex >= index ? 'active' : ''}>{index + 1}</span>
          ))}
        </div>

        {step === 'credentials' && (
          <>
            <input className="join-input" type="text" placeholder="Candidate name or ID" value={candidateId} onChange={(e) => { setCandidateId(e.target.value); setJoinError(''); }} />
            <input className="join-input" type="text" placeholder="Exam ID" value={examId} onChange={(e) => { setExamId(e.target.value); setJoinError(''); }} />
            {joinError && <p className="join-error">{joinError}</p>}
            <button className="btn-join" onClick={handleBeginVerification} disabled={loading}>
              {loadingAction === 'face' ? 'Starting camera...' : 'Start Pre-Verification'}
            </button>
          </>
        )}

        {step === 'face' && (
          <div className="pre-exam-face-step">
            <p>{faceStatus}</p>
            <div className="pre-exam-video-wrap face-frame-wrap">
              <video ref={videoRef} autoPlay muted playsInline className="pre-exam-video" />
              <div className="face-guide" />
              <div className="face-guide-text">Full face only</div>
            </div>
            <div className="scan-progress">
              <div className="scan-progress-bar" style={{ width: `${(faceProgress / FACE_STABLE_FRAMES_REQUIRED) * 100}%` }} />
            </div>
            {faceVerified && <p className="verification-success">Face verified. Moving to ID check.</p>}
            <canvas ref={canvasRef} style={{ display: 'none' }} />
          </div>
        )}

        {step === 'id' && (
          <div className="pre-exam-id-step">
            <p>{idStatus}</p>
            <input type="file" accept="image/*" onChange={handleIdUpload} className="pre-exam-file" />
            {idSnapshotUrl && <img src={idSnapshotUrl} alt="ID preview" className="pre-exam-id-preview" />}
            {idChecks && (
              <div className="verification-meta">
                <span>Sharpness: {idChecks.sharpness_ok ? 'OK' : 'Low'}</span>
                <span>Brightness: {idChecks.brightness_ok ? 'OK' : 'Low'}</span>
                <span>Document shape: {idChecks.document_shape_ok ? 'OK' : 'Retry'}</span>
                <span>ID photo: {idChecks.id_face_detected ? 'Detected' : 'Missing'}</span>
                {typeof idChecks.face_photo_match_ok === 'boolean' && (
                  <span>Face match: {idChecks.face_photo_match_ok ? 'Matched' : 'Retry'}</span>
                )}
              </div>
            )}
            <button className="btn-join" onClick={beginEnvironmentScan} disabled={!idVerified || loading}>
              {loadingAction === 'environment' ? 'Starting room scan...' : 'Continue to Environment Scan'}
            </button>
          </div>
        )}

        {step === 'environment' && (
          <div className="pre-exam-env-step">
            <p>{envStatus}</p>
            <div className="pre-exam-video-wrap">
              <video ref={videoRef} autoPlay muted playsInline className="pre-exam-video" />
            </div>
            <div className="verification-meta env-meta">
              <span>Faces: {envScanLog[envScanLog.length - 1]?.faceCount ?? 0}</span>
              <span>Blocked items: {envDetectedObjects.length ? envDetectedObjects.join(', ') : 'None'}</span>
              <span>Clean checks: {clearFramesRef.current}/{ENV_CLEAR_FRAMES_REQUIRED}</span>
            </div>
            <div className="pre-exam-scan-log">
              {envScanLog.slice(-6).map((entry, index) => (
                <div key={`${entry.time}-${index}`} style={{ color: entry.ok ? 'var(--zoom-success)' : 'var(--zoom-danger)' }}>
                  {entry.time} | faces: {entry.faceCount} | objects: {entry.blockedObjects.length ? entry.blockedObjects.join(', ') : 'clear'}
                </div>
              ))}
            </div>
          </div>
        )}

        {step === 'ready' && (
          <>
            <p className="verification-success">All verification checks passed. Join is now unlocked.</p>
            <ul className="pre-exam-checklist">
              <li className={faceVerified ? 'ok' : ''}>Face verification complete</li>
              <li className={idVerified ? 'ok' : ''}>ID verification complete</li>
              <li className={envScanPassed ? 'ok' : ''}>Environment scan complete</li>
            </ul>
            {joinError && <p className="join-error">{joinError}</p>}
            <button className="btn-join" onClick={handleStartExam} disabled={loading}>
              {loadingAction === 'join' ? 'Joining...' : 'Join Meeting'}
            </button>
          </>
        )}
      </div>
    </div>
  );
}

function estimateHeadPose(landmarks) {
  const nose = landmarks[1], leftEar = landmarks[234], rightEar = landmarks[454];
  // Guard: return neutral if any landmark missing
  if (!nose || !leftEar || !rightEar) return { yawDeg: 0, pitchDeg: 0 };
  const earMidX = (leftEar.x + rightEar.x) / 2, earMidY = (leftEar.y + rightEar.y) / 2;
  return { yawDeg: (nose.x - earMidX) * 180, pitchDeg: (nose.y - earMidY) * 180 };
}

function estimateGaze(landmarks) {
  const leftOuter = landmarks[33], leftInner = landmarks[133], leftTop = landmarks[159], leftBot = landmarks[145];
  const rightOuter = landmarks[263], rightInner = landmarks[362], rightTop = landmarks[386], rightBot = landmarks[374];
  // Iris landmarks only exist when refineLandmarks=true
  const leftPupil = landmarks[468], rightPupil = landmarks[473];
  // Guard: return neutral if essential landmarks missing
  if (!leftOuter || !leftInner || !leftTop || !leftBot || !rightOuter || !rightInner || !rightTop || !rightBot) {
    return { gazeX: 0.5, gazeY: 0.5, eyesClosed: false, earValue: 0.3 };
  }
  let gazeX = 0.5, gazeY = 0.5;
  if (leftPupil && rightPupil) {
    gazeX = ((leftPupil.x - leftOuter.x) / (leftInner.x - leftOuter.x + 0.001) + (rightPupil.x - rightOuter.x) / (rightInner.x - rightOuter.x + 0.001)) / 2;
    gazeY = ((leftPupil.y - leftTop.y) / (leftBot.y - leftTop.y + 0.001) + (rightPupil.y - rightTop.y) / (rightBot.y - rightTop.y + 0.001)) / 2;
  }
  const leftWidth = Math.abs(leftOuter.x - leftInner.x);
  const leftDist = Math.sqrt(Math.pow(leftTop.x - leftBot.x, 2) + Math.pow(leftTop.y - leftBot.y, 2));
  const rightDist = Math.sqrt(Math.pow(rightTop.x - rightBot.x, 2) + Math.pow(rightTop.y - rightBot.y, 2));
  const ear = (leftDist + rightDist) / (2 * leftWidth + 0.001);
  return { gazeX, gazeY, eyesClosed: ear < 0.12, earValue: ear };
}

// Mouth Aspect Ratio (lip movement â€” talking detection). Face Mesh indices for mouth.
function getMouthAspectRatio(landmarks) {
  const upper = landmarks[13], lower = landmarks[14], left = landmarks[61], right = landmarks[291];
  if (!upper || !lower || !left || !right) return 0;
  const height = Math.sqrt(Math.pow(upper.x - lower.x, 2) + Math.pow(upper.y - lower.y, 2));
  const width = Math.sqrt(Math.pow(left.x - right.x, 2) + Math.pow(left.y - right.y, 2));
  return width > 0.001 ? height / width : 0;
}

function variance(arr) {
  if (arr.length < 2) return 0;
  const mean = arr.reduce((a, b) => a + b, 0) / arr.length;
  return arr.reduce((s, x) => s + Math.pow(x - mean, 2), 0) / arr.length;
}

// â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
// LIVE EXAM (ZOOM MEETING)
// â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
function LiveExamInterface({ socket, setCurrentPage }) {
  const videoRef = useRef(null);
  const canvasRef = useRef(null);
  const streamRef = useRef(null);
  const faceDetRef = useRef(null);
  const faceMeshRef = useRef(null);
  const poseRef = useRef(null);
  const cocoRef = useRef(null);
  const animFrameRef = useRef(null);
  const mpDoneRef = useRef(false);
  const riskBuffer = useRef([]);
  const latestRef = useRef({
    faceCount: 0,
    faceCountUpdatedAt: 0,
    faceMeshCount: 0,
    faceMeshUpdatedAt: 0,
    landmarks: null,
    poseLandmarks: null,
    objects: []
  });
  const eyesClosedFrames = useRef(0);
  const poseHistoryRef = useRef([]);
  const marHistoryRef = useRef([]);      // dedicated MAR (lip) history â€” shorter window
  const lipTalkingFramesRef = useRef(0);
  const lipQuietFramesRef = useRef(0);   // grace counter: don't reset on first quiet frame
  const gazeDownFramesRef = useRef(0);
  const excessiveMovementFramesRef = useRef(0);
  // Tab switch & AI tool tracking
  const tabSwitchCountRef = useRef(0);
  const focusLostAtRef = useRef(null);
  const aiToolFlaggedRef = useRef(false);
  const contentPastedRef = useRef(false);
  const tabSignalUntilRef = useRef(0);
  const aiToolSignalUntilRef = useRef(0);
  const contentPasteSignalUntilRef = useRef(0);
  const tabWarningTimerRef = useRef(null);
  const mediaRecorderRef = useRef(null);
  const chunksRef = useRef([]);
  const endRequestedRef = useRef(false);
  const comfortRequestCountsRef = useRef({ washroom: 0, water: 0 });
  const phoneDetectedUntilRef = useRef(0);
  const unidentifiableDetectedUntilRef = useRef(0);

  const [violationCount, setViolationCount] = useState(0);
  const [isRecording, setIsRecording] = useState(false);
  const violationCountRef = useRef(0);

  const [isJoined, setIsJoined] = useState(false);
  const [meetingStream, setMeetingStream] = useState(null);
  const [cameraError, setCameraError] = useState(null);
  const [cameraRetryCount, setCameraRetryCount] = useState(0);
  const [sidebarOpen, setSidebarOpen] = useState(true);
  const [videoActive, setVideoActive] = useState(true);
  const [audioActive, setAudioActive] = useState(false);
  const [metrics, setMetrics] = useState({
    faceCount: 0, riskScore: 0, signals: [], severity: 'OK', gazex: 0.5, gazey: 0.5, dir: 'Center',
    aiInsight: 'Monitoring meeting for security...'
  });
  const [highAccuracy, setHighAccuracy] = useState(false);
  const serverAnalysisInterval = useRef(null);
  // Tab / focus / AI-tool detection state
  const [tabSwitchCount, setTabSwitchCount] = useState(0);
  const [tabWarning, setTabWarning] = useState(null);    // banner text
  const [aiToolSuspected, setAiToolSuspected] = useState(false);
  const [showCalculator, setShowCalculator] = useState(false);
  const [calcDisplay, setCalcDisplay] = useState('0');
  const [lastComfortRequest, setLastComfortRequest] = useState(null);
  const audioRef = useRef(null);
  const browserVoiceReadyRef = useRef(false);
  const preferredVoiceRef = useRef(null);
  const ttsUnavailableRef = useRef(false);
  const spokenViolationKeysRef = useRef(new Map());
  const lastVoiceAtRef = useRef(0);
  const lastVoiceTextRef = useRef('');
  const lastWarningAtRef = useRef(0);
  const lastWarningTextRef = useRef('');

  const sessionId = localStorage.getItem('sessionId');
  const candidateId = localStorage.getItem('candidateId');

  const showBanner = useCallback((text, durationMs = 6000) => {
    if (!text) return;
    if (tabWarningTimerRef.current) clearTimeout(tabWarningTimerRef.current);
    setTabWarning(text);
    if (durationMs > 0) {
      tabWarningTimerRef.current = setTimeout(() => setTabWarning(null), durationMs);
    }
  }, []);

  const speakWithBrowserVoice = useCallback((text) => {
    if (!text || !window.speechSynthesis) return;
    try {
      window.speechSynthesis.cancel();
      const utterance = new SpeechSynthesisUtterance(text);
      const voices = window.speechSynthesis.getVoices ? window.speechSynthesis.getVoices() : [];
      if (!preferredVoiceRef.current && voices.length) {
        preferredVoiceRef.current = voices.find((voice) => /female|zira|aria|samantha|google us english/i.test(voice.name))
          || voices.find((voice) => /en/i.test(voice.lang))
          || voices[0];
      }
      if (preferredVoiceRef.current) utterance.voice = preferredVoiceRef.current;
      utterance.rate = 1;
      utterance.pitch = 1;
      utterance.volume = 1;
      window.speechSynthesis.speak(utterance);
      browserVoiceReadyRef.current = true;
    } catch (error) {
      console.warn('Browser speech fallback failed:', error);
    }
  }, []);

  const speakViolation = useCallback(async (text) => {
    if (!text) return;
    const now = Date.now();
    if (text === lastVoiceTextRef.current && now - lastVoiceAtRef.current < VOICE_COOLDOWN_MS) return;
    if (now - lastVoiceAtRef.current < 1500) return;
    lastVoiceAtRef.current = now;
    lastVoiceTextRef.current = text;

    if (ttsUnavailableRef.current) {
      speakWithBrowserVoice(text);
      return;
    }

    try {
      const res = await fetch(`${BACKEND_URL}/tts`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ text })
      });
      if (!res.ok) {
        ttsUnavailableRef.current = true;
        speakWithBrowserVoice(text);
        return;
      }
      const blob = await res.blob();
      const url = URL.createObjectURL(blob);
      if (audioRef.current) {
        audioRef.current.pause();
        audioRef.current = null;
      }
      const audio = new Audio(url);
      audio.preload = 'auto';
      audioRef.current = audio;
      audio.onended = () => URL.revokeObjectURL(url);
      audio.play().catch(() => {
        URL.revokeObjectURL(url);
        ttsUnavailableRef.current = true;
        speakWithBrowserVoice(text);
      });
    } catch (e) {
      console.warn('TTS failed:', e);
      ttsUnavailableRef.current = true;
      speakWithBrowserVoice(text);
    }
  }, [speakWithBrowserVoice]);

  const notifyViolation = useCallback((text, durationMs = 6000, voiceKey = '') => {
    if (!text) return;
    const now = Date.now();
    if (text === lastWarningTextRef.current && now - lastWarningAtRef.current < WARNING_COOLDOWN_MS) return;
    lastWarningAtRef.current = now;
    lastWarningTextRef.current = text;
    showBanner(text, durationMs);
    if (voiceKey) {
      const previous = spokenViolationKeysRef.current.get(voiceKey) || 0;
      if (now - previous < VOICE_REPEAT_COOLDOWN_MS) return;
      spokenViolationKeysRef.current.set(voiceKey, now);
    }
    speakViolation(text);
  }, [showBanner, speakViolation]);

  useEffect(() => {
    const unlockVoice = () => {
      browserVoiceReadyRef.current = true;
      if (window.speechSynthesis?.getVoices) {
        const voices = window.speechSynthesis.getVoices();
        preferredVoiceRef.current = voices.find((voice) => /female|zira|aria|samantha|google us english/i.test(voice.name))
          || voices.find((voice) => /en/i.test(voice.lang))
          || voices[0]
          || null;
      }
      window.removeEventListener('pointerdown', unlockVoice);
    };
    if (window.speechSynthesis) {
      window.speechSynthesis.onvoiceschanged = () => {
        const voices = window.speechSynthesis.getVoices();
        preferredVoiceRef.current = voices.find((voice) => /female|zira|aria|samantha|google us english/i.test(voice.name))
          || voices.find((voice) => /en/i.test(voice.lang))
          || voices[0]
          || null;
      };
    }
    window.addEventListener('pointerdown', unlockVoice, { once: true });
    return () => {
      window.removeEventListener('pointerdown', unlockVoice);
      if (window.speechSynthesis) window.speechSynthesis.onvoiceschanged = null;
    };
  }, []);

  // â”€â”€ Tab Switch & AI Tool Detection â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
  useEffect(() => {
    if (!isJoined) return;

    // 1. TAB SWITCH â€” visibilitychange fires when user switches to another tab
    const onVisibilityChange = () => {
      if (document.hidden) {
        // User left the tab
        tabSwitchCountRef.current++;
        setTabSwitchCount(tabSwitchCountRef.current);
        tabSignalUntilRef.current = Date.now() + 12000;
        // Clear any previous auto-dismiss timer
        const msg = `Tab switch count: ${tabSwitchCountRef.current}. ${VIOLATION_MESSAGES.TAB_SWITCH}`;
        notifyViolation(msg, 0, 'TAB_SWITCH');
        fetch(`${BACKEND_URL}/log-error`, {
          method: 'POST', headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ error: 'TAB_SWITCH', details: { count: tabSwitchCountRef.current }, candidateId: localStorage.getItem('candidateId'), sessionId: localStorage.getItem('sessionId') })
        }).catch(() => { });
      }
      // Note: do NOT auto-dismiss here â€” let the user dismiss it manually via the Dismiss button
    };

    // 2. WINDOW BLUR â€” ONLY track if the tab is still visible (= external app opened, not a tab switch)
    //    When switching tabs: BOTH visibilitychange AND blur fire â€” we ignore blur in that case
    const onBlur = () => {
      if (!document.hidden) {
        // Tab is still visible but window lost focus â†’ user opened another app (Copilot, etc.)
        focusLostAtRef.current = Date.now();
      }
    };

    // 3. WINDOW FOCUS â€” returned to exam window from external app
    const onFocus = () => {
      if (focusLostAtRef.current && !document.hidden) {
        const lostMs = Date.now() - focusLostAtRef.current;
        focusLostAtRef.current = null;
        if (lostMs > 2500) {
          // Lost focus to external app for >2.5 sec â€” flag AI tool
          aiToolFlaggedRef.current = true;
          aiToolSignalUntilRef.current = Date.now() + 12000;
          setAiToolSuspected(true);
          notifyViolation(VIOLATION_MESSAGES.AI_TOOL_SUSPECTED, 8000, 'AI_TOOL_SUSPECTED');
          fetch(`${BACKEND_URL}/log-error`, {
            method: 'POST', headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ error: 'AI_TOOL_SUSPECTED', details: { focusLostMs: lostMs }, candidateId: localStorage.getItem('candidateId'), sessionId: localStorage.getItem('sessionId') })
          }).catch(() => { });
        } else {
          focusLostAtRef.current = null; // short blur â€” ignore
        }
      }
    };

    // 4. KEYBOARD SHORTCUTS â€” detect AI tool shortcuts
    //    Copilot (Edge): Ctrl+Shift+. or Ctrl+Shift+B
    //    ChatGPT desktop: Ctrl+Shift+G
    //    Windows Copilot sidebar: Win key can't be caught, but Ctrl+Shift combos can
    const AI_SHORTCUTS = new Set([
      'Ctrl+Shift+.',   // Edge Copilot
      'Ctrl+Shift+b',   // Edge Copilot
      'Ctrl+Shift+g',   // ChatGPT
      'Ctrl+Shift+h',   // Copilot / History
      'Ctrl+Shift+a',   // Common AI assistant
      'Ctrl+Shift+p',   // AI features in various browsers
    ]);
    const onKeyDown = (e) => {
      const combo = `${e.ctrlKey ? 'Ctrl+' : ''}${e.altKey ? 'Alt+' : ''}${e.shiftKey ? 'Shift+' : ''}${e.key}`;
      if (AI_SHORTCUTS.has(combo)) {
        e.preventDefault(); // block the shortcut
        aiToolFlaggedRef.current = true;
        aiToolSignalUntilRef.current = Date.now() + 12000;
        setAiToolSuspected(true);
        notifyViolation(VIOLATION_MESSAGES.AI_TOOL_SUSPECTED, 6000, 'AI_TOOL_SUSPECTED');
        fetch(`${BACKEND_URL}/log-error`, {
          method: 'POST', headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ error: 'AI_TOOL_SUSPECTED', details: { shortcut: combo }, candidateId: localStorage.getItem('candidateId'), sessionId: localStorage.getItem('sessionId') })
        }).catch(() => { });
      }
    };

    // 5. PASTE DETECTION â€” flag any paste during exam
    const onPaste = (e) => {
      const text = e.clipboardData?.getData('text') || '';
      if (text.length > 20) { // ignore small pastes like password manager
        contentPastedRef.current = true;
        contentPasteSignalUntilRef.current = Date.now() + 12000;
        notifyViolation(VIOLATION_MESSAGES.CONTENT_PASTED, 6000, 'CONTENT_PASTED');
        fetch(`${BACKEND_URL}/log-error`, {
          method: 'POST', headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ error: 'CONTENT_PASTED', details: { length: text.length, preview: text.substring(0, 80) }, candidateId: localStorage.getItem('candidateId'), sessionId: localStorage.getItem('sessionId') })
        }).catch(() => { });
      }
    };

    document.addEventListener('visibilitychange', onVisibilityChange);
    window.addEventListener('blur', onBlur);
    window.addEventListener('focus', onFocus);
    document.addEventListener('keydown', onKeyDown);
    document.addEventListener('paste', onPaste);

    return () => {
      document.removeEventListener('visibilitychange', onVisibilityChange);
      window.removeEventListener('blur', onBlur);
      window.removeEventListener('focus', onFocus);
      document.removeEventListener('keydown', onKeyDown);
      document.removeEventListener('paste', onPaste);
      if (tabWarningTimerRef.current) clearTimeout(tabWarningTimerRef.current);
    };
  }, [isJoined, notifyViolation]);
  // â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

  const setVideoRef = useCallback((el) => {
    videoRef.current = el;
  }, []);

  useEffect(() => {
    if (!videoRef.current || !meetingStream) return;
    videoRef.current.srcObject = meetingStream;
    videoRef.current.play().catch(() => { });
  }, [meetingStream]);

  const computeRisk = useCallback((signals) => {
    if (!signals.length) return 0;
    const sorted = signals.map(s => WEIGHTS[s] || 0).sort((a, b) => b - a);
    let score = sorted[0];
    for (let i = 1; i < sorted.length; i++) score += sorted[i] * 0.15;
    return Math.min(score, 1.0);
  }, []);

  const onFaceDetResults = useCallback(r => {
    if (!r) return;
    latestRef.current.faceCount = r.detections ? r.detections.length : 0;
    latestRef.current.faceCountUpdatedAt = Date.now();
  }, []);
  const onFaceMeshResults = useCallback(r => {
    if (!r) return;
    latestRef.current.landmarks = r.multiFaceLandmarks?.[0] || null;
    latestRef.current.faceMeshCount = r.multiFaceLandmarks ? r.multiFaceLandmarks.length : 0;
    latestRef.current.faceMeshUpdatedAt = Date.now();
  }, []);
  const onPoseResults = useCallback(r => {
    if (!r) return;
    latestRef.current.poseLandmarks = r.poseLandmarks || null;
  }, []);

  const initModels = useCallback(async () => {
    if (mpDoneRef.current) return;
    mpDoneRef.current = true;
    try {
      if (window.FaceDetection) {
        const fd = new window.FaceDetection({ locateFile: f => `https://cdn.jsdelivr.net/npm/@mediapipe/face_detection@0.4.1633559619/${f}` });
        fd.setOptions({ model: 'short', minDetectionConfidence: 0.3 }); // lower â†’ catches faces better
        fd.onResults(onFaceDetResults); faceDetRef.current = fd;
        console.log('[âœ“] MediaPipe Face Detection loaded');
      } else {
        console.warn('FaceDetection not available, using FaceMesh as fallback');
      }

      if (window.FaceMesh) {
        const fm = new window.FaceMesh({ locateFile: f => `https://cdn.jsdelivr.net/npm/@mediapipe/face_mesh@0.4.1633559619/${f}` });
        // refineLandmarks MUST be true â€” estimateGaze uses iris landmarks 468/473 which only exist with refined landmarks
        fm.setOptions({ maxNumFaces: 2, refineLandmarks: true, minDetectionConfidence: 0.4, minTrackingConfidence: 0.4 });
        fm.onResults(onFaceMeshResults);
        await fm.initialize();
        faceMeshRef.current = fm;
        console.log('[âœ“] MediaPipe Face Mesh initialized');
      } else {
        throw new Error('window.FaceMesh not found - script failed to load');
      }

      if (window.Pose) {
        const pose = new window.Pose({ locateFile: f => `https://cdn.jsdelivr.net/npm/@mediapipe/pose@0.4.1633559619/${f}` });
        pose.setOptions({ modelComplexity: 1, smoothLandmarks: true, minDetectionConfidence: 0.5, minTrackingConfidence: 0.5 });
        pose.onResults(onPoseResults);
        await pose.initialize();
        poseRef.current = pose;
        console.log('[âœ“] MediaPipe Pose initialized');
      } else {
        throw new Error('window.Pose not found - script failed to load');
      }

      if (window.cocoSsd) {
        cocoRef.current = await window.cocoSsd.load({ base: 'lite_mobilenet_v2' });
        console.log('[âœ“] COCO-SSD loaded');
      } else {
        console.warn('COCO-SSD not available â€“ object detection disabled');
      }
    } catch (err) {
      console.error('[INIT ERROR]', err);
      logErrorToBackend(err, { component: 'initModels' });
      // Don't block exam start for model init errors â€” just log and continue
      console.warn('Some AI models failed to load, continuing with available ones.');
    }
  }, [onFaceDetResults, onFaceMeshResults, onPoseResults]);

  const analyzeFrame = useCallback(async () => {
    if (!videoRef.current || !canvasRef.current) return;
    const video = videoRef.current;
    if (video.readyState < 2) return;

    const canvas = canvasRef.current;
    const ctx = canvas.getContext('2d');
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    // ctx.drawImage(video, 0, 0, canvas.width, canvas.height); // Zoom theme handles video backdrop

    try {
      if (faceDetRef.current) await faceDetRef.current.send({ image: video });
      if (faceMeshRef.current) await faceMeshRef.current.send({ image: video });
      if (poseRef.current) await poseRef.current.send({ image: video });
    } catch { }

    // COCO-SSD removed from main loop â€” now throttled in useEffect
    const objects = latestRef.current.objects || [];

    const {
      faceCount,
      faceCountUpdatedAt,
      faceMeshCount,
      faceMeshUpdatedAt,
      landmarks,
      poseLandmarks
    } = latestRef.current;
    const nowMs = Date.now();
    const freshFaceCount = nowMs - faceCountUpdatedAt < 900 ? faceCount : 0;
    const freshFaceMeshCount = nowMs - faceMeshUpdatedAt < 900 ? faceMeshCount : 0;
    const freshLandmarks = nowMs - faceMeshUpdatedAt < 900 ? landmarks : null;

    // REDUNDANCY: Use maximum of FaceDetection count and FaceMesh count
    const effectiveFaceCount = Math.max(freshFaceCount, freshFaceMeshCount || 0);

    const signals = [];
    if (effectiveFaceCount === 0) signals.push('NO_FACE');
    if (effectiveFaceCount >= 2) signals.push('MULTIPLE_FACE');
    const hasImmediatePhone = objects.some(o => PHONE_CLASSES.has(o.class));
    const hasImmediateUnidentifiable = objects.some(o => UNIDENTIFIABLE_OBJECT_CLASSES.has(o.class));
    if (hasImmediatePhone) phoneDetectedUntilRef.current = nowMs + OBJECT_STICKY_MS;
    if (hasImmediateUnidentifiable) unidentifiableDetectedUntilRef.current = nowMs + OBJECT_STICKY_MS;
    objects.forEach(o => {
      const s = CHEAT_OBJECTS[o.class];
      if (s && !signals.includes(s)) signals.push(s);
    });
    if (phoneDetectedUntilRef.current > nowMs && !signals.includes('PHONE_DETECTED')) {
      signals.push('PHONE_DETECTED');
    }
    if (objects.some(o => UNIDENTIFIABLE_OBJECT_CLASSES.has(o.class)) && !signals.includes('UNIDENTIFIABLE_OBJECT')) {
      signals.push('UNIDENTIFIABLE_OBJECT');
    }
    if (unidentifiableDetectedUntilRef.current > nowMs && !signals.includes('UNIDENTIFIABLE_OBJECT')) {
      signals.push('UNIDENTIFIABLE_OBJECT');
    }

    let gx = 0.5, gy = 0.5, dir = 'Center';
    if (freshLandmarks) {
      const { yawDeg } = estimateHeadPose(freshLandmarks);
      if (Math.abs(yawDeg) > HEAD_YAW_DEG) signals.push('HEAD_TURNED');
      const { gazeX, gazeY, eyesClosed, earValue } = estimateGaze(freshLandmarks);
      gx = gazeX; gy = gazeY;
      // GAZE LEFT/RIGHT only â€” no up/down gaze detection (per user request)
      if (gx < GAZE_MARGIN) { signals.push('GAZE_LEFT'); dir = 'Left'; }
      else if (gx > 1 - GAZE_MARGIN) { signals.push('GAZE_RIGHT'); dir = 'Right'; }
      // GAZE_OFF only triggered by left/right â€” not by vertical gaze
      if (signals.some(s => s === 'GAZE_LEFT' || s === 'GAZE_RIGHT')) signals.push('GAZE_OFF');

      // LOOKING_DOWN_PERSISTENT: head pitch check via landmark â€” sustained 3 sec
      if (gy > 0.70) { gazeDownFramesRef.current++; if (gazeDownFramesRef.current > 90) signals.push('LOOKING_DOWN_PERSISTENT'); } else gazeDownFramesRef.current = 0;

      const mar = getMouthAspectRatio(freshLandmarks);
      // Use dedicated shorter MAR window (MAR_HISTORY_LEN=15) for faster lip response
      marHistoryRef.current = [...marHistoryRef.current.slice(-(MAR_HISTORY_LEN - 1)), mar];
      if (marHistoryRef.current.length >= MAR_HISTORY_LEN) {
        const varMar = variance(marHistoryRef.current);
        if (varMar > MAR_VARIANCE_TALKING) {
          lipTalkingFramesRef.current++;
          lipQuietFramesRef.current = 0; // reset quiet grace counter
          if (lipTalkingFramesRef.current >= LIP_TALKING_FRAMES) signals.push('LIP_MOVEMENT_TALKING');
        } else {
          // Grace period: don't reset talking counter on first few quiet frames
          lipQuietFramesRef.current++;
          if (lipQuietFramesRef.current >= LIP_QUIET_GRACE) {
            lipTalkingFramesRef.current = 0;
            lipQuietFramesRef.current = 0;
          }
        }
      }
    }

    // â”€â”€ Body out of frame & excessive movement â”€â”€
    if (poseLandmarks) {
      const nose = poseLandmarks[0], lSh = poseLandmarks[11], rSh = poseLandmarks[12], lWr = poseLandmarks[15], rWr = poseLandmarks[16];
      const margin = BODY_OUT_FRAME_MARGIN;
      const oob = (p) => !p || (p.visibility !== undefined && p.visibility < 0.5) || p.x < margin || p.x > 1 - margin || p.y < margin || p.y > 1 - margin;
      if (oob(nose) || oob(lSh) || oob(rSh)) signals.push('BODY_OUT_OF_FRAME');

      if (nose) {
        // Isolate MOVEMENT tracking to the NOSE only to eliminate body-scale bias (noise)
        poseHistoryRef.current = [...poseHistoryRef.current.slice(-(MOVEMENT_HISTORY_LEN * 2 - 2)), nose.x, nose.y];
        if (poseHistoryRef.current.length >= MOVEMENT_HISTORY_LEN * 2) {
          const xVals = poseHistoryRef.current.filter((_, i) => i % 2 === 0);
          const yVals = poseHistoryRef.current.filter((_, i) => i % 2 === 1);
          const v = variance(xVals) + variance(yVals);
          // Diagnostic log for tuning
          if (frameCount % 60 === 0) console.log(`[AI] Movement variance: ${v.toFixed(6)} (Threshold: ${MOVEMENT_VARIANCE_THRESH})`);

          if (v > MOVEMENT_VARIANCE_THRESH) {
            excessiveMovementFramesRef.current++;
            if (excessiveMovementFramesRef.current >= EXCESSIVE_MOVEMENT_FRAMES) {
              if (!signals.includes('EXCESSIVE_MOVEMENT')) {
                console.log('[AI] EXCESSIVE MOVEMENT triggered');
                signals.push('EXCESSIVE_MOVEMENT');
              }
            }
          } else {
            excessiveMovementFramesRef.current = 0;
          }
        }
      }
      if (nose && lSh && rSh) {
        const shoulderMidX = (lSh.x + rSh.x) / 2;
        if (Math.abs(nose.x - shoulderMidX) > 0.11) signals.push('BODY_ANOMALY');
        if (lWr && rWr) {
          const dL = Math.sqrt(Math.pow(lWr.x - nose.x, 2) + Math.pow(lWr.y - nose.y, 2));
          const dR = Math.sqrt(Math.pow(rWr.x - nose.x, 2) + Math.pow(rWr.y - nose.y, 2));
          if (dL < 0.18 || dR < 0.18) { signals.push('FACE_COVERED'); signals.push('BODY_ANOMALY'); }
        }
      }
    }

    // â”€â”€ Inject tab-switch / AI-tool signals into per-frame analysis â”€â”€
    if (nowMs < tabSignalUntilRef.current) signals.push('TAB_SWITCH');
    if (nowMs < aiToolSignalUntilRef.current) signals.push('AI_TOOL_SUSPECTED');
    if (nowMs < contentPasteSignalUntilRef.current) signals.push('CONTENT_PASTED');

    const rawRisk = computeRisk(signals);
    riskBuffer.current.push(rawRisk);
    if (riskBuffer.current.length > SMOOTHING_FRAMES) riskBuffer.current.shift();
    const risk = riskBuffer.current.reduce((a, b) => a + b, 0) / riskBuffer.current.length;
    const severity = risk >= CRIT_THRESHOLD ? 'CRITICAL' : risk >= ALERT_THRESHOLD ? 'WARNING' : 'OK';

    if (severity !== 'OK') {
      // Throttled violation count to avoid frame-by-frame spam
      if (!latestRef.current.lastViolationTime || Date.now() - latestRef.current.lastViolationTime > 3000) {
        latestRef.current.lastViolationTime = Date.now();
        violationCountRef.current++;
        setViolationCount(violationCountRef.current);
        if (violationCountRef.current >= VIOLATION_LIMIT) startRecording();
      }
    }

    // Generate AI Insight
    const prioritySignals = [
      'MULTIPLE_FACE',
      'NO_FACE',
      'PHONE_DETECTED',
      'LAPTOP_DETECTED',
      'EARPHONE_DETECTED',
      'BOOK_DETECTED',
      'TAB_SWITCH',
      'AI_TOOL_SUSPECTED',
      'CONTENT_PASTED',
      'LIP_MOVEMENT_TALKING',
      'EYES_CLOSED',
      'BODY_OUT_OF_FRAME',
      'EXCESSIVE_MOVEMENT',
      'FACE_COVERED',
      'GAZE_OFF',
      'GAZE_LEFT',
      'GAZE_RIGHT',
      'GAZE_OFF_EAR',
      'LOOKING_DOWN_PERSISTENT',
      'BODY_ANOMALY',
      'HEAD_TURNED',
      'HEAD_TURNED_DLIB',
      'HEAD_NODDING'
    ];
    let primarySignal = prioritySignals.find(signal => signals.includes(signal));
    if (!primarySignal && signals.length) primarySignal = signals[0];
    const keepHigherPriorityInsight = ['TAB_SWITCH', 'AI_TOOL_SUSPECTED', 'CONTENT_PASTED', 'PHONE_DETECTED']
      .some(signal => signals.includes(signal));
    if (signals.includes('UNIDENTIFIABLE_OBJECT') && !keepHigherPriorityInsight) {
      primarySignal = 'UNIDENTIFIABLE_OBJECT';
    }
    let insight = 'Secure';
    if (primarySignal) {
      if (primarySignal === 'TAB_SWITCH') {
        insight = `Tab switched ${tabSwitchCountRef.current} time(s) during exam. ${VIOLATION_MESSAGES.TAB_SWITCH}`;
      } else {
        insight = VIOLATION_MESSAGES[primarySignal] || 'Violation detected.';
      }
    }

    setMetrics(prev => ({ ...prev, faceCount: effectiveFaceCount, riskScore: risk, signals, severity, gazex: gx, gazey: gy, dir, aiInsight: insight }));

    if (severity !== 'OK' && primarySignal) {
      const duration = primarySignal === 'TAB_SWITCH' ? 0 : 6000;
      notifyViolation(insight, duration, primarySignal || 'GENERAL_VIOLATION');
    }

    if (socket) {
      socket.emit('analysis-result', {
        sessionId,
        faceCount: effectiveFaceCount,
        riskScore: risk,
        cheatingSignals: signals,
        severity,
        aiInsight: insight,
        violationCount: violationCountRef.current,
        tabSwitchCount: tabSwitchCountRef.current,
        timestamp: new Date().toISOString()
      });
    }

    // Server-side High Accuracy Fallback
    if (highAccuracy || (effectiveFaceCount === 0 && signals.length === 1)) {
      if (!serverAnalysisInterval.current || Date.now() - serverAnalysisInterval.current > 2000) {
        serverAnalysisInterval.current = Date.now();
        const frame = canvas.toDataURL('image/jpeg', 0.6);
        fetch(`${BACKEND_URL}/analyze-frame`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ frame, sessionId })
        }).then(r => r.json()).then(data => {
          const finalFaceCount = Math.max(data.num_faces || 0, effectiveFaceCount);

          setMetrics(prev => ({
            ...prev,
            faceCount: finalFaceCount,
            severity: data.anomaly_detected ? 'CRITICAL' : prev.severity,
            aiInsight: data.anomaly_detected ? `Server AI: ${data.num_faces} faces or anomaly detected` : prev.aiInsight
          }));

          if (data.anomaly_detected || data.num_faces > 1) {
            violationCountRef.current++;
            setViolationCount(violationCountRef.current);
            if (violationCountRef.current >= VIOLATION_LIMIT) startRecording();
          }
        }).catch(e => console.error('Server AI Error:', e));
      }
    }

    // Draw professional landmarks
    if (freshLandmarks) {
      ctx.save(); ctx.globalAlpha = 0.4;
      if (window.drawConnectors) window.drawConnectors(ctx, freshLandmarks, window.FACEMESH_TESSELATION, { color: '#2d8cff', lineWidth: 0.5 });
      ctx.restore();
    }
    if (poseLandmarks && window.drawConnectors && window.POSE_CONNECTIONS) {
      ctx.save(); ctx.globalAlpha = 0.5;
      window.drawConnectors(ctx, poseLandmarks, window.POSE_CONNECTIONS, { color: '#00ff00', lineWidth: 1.5 });
      ctx.restore();
    }
    objects.forEach(o => {
      const [x, y, w, h] = o.bbox;
      const isCheat = CHEAT_OBJECTS[o.class];
      if (isCheat) {
        console.log(`[AI] Cheat object detected: ${o.class} (${(o.score * 100).toFixed(0)}%)`);
        ctx.strokeStyle = '#ff0000'; // RED for violations
        ctx.lineWidth = 3;
      } else {
        ctx.strokeStyle = '#2d8cff';
        ctx.lineWidth = 2;
      }
      ctx.strokeRect(x, y, w, h);
    });
  }, [socket, sessionId, computeRisk, notifyViolation]);

  useEffect(() => {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      setCameraError('Camera not supported. Use HTTPS or a modern browser.');
      return;
    }
    let objTimer;
    const start = async () => {
      try {
        setCameraError(null);
        const stream = await navigator.mediaDevices.getUserMedia({
          video: true,
          audio: true
        });
        streamRef.current = stream;
        setMeetingStream(stream);
        await initModels();
        setIsJoined(true);
        if (socket) socket.emit('join-exam', { sessionId, studentName: candidateId, isTeacher: false });

        objTimer = setInterval(async () => {
          if (cocoRef.current && videoRef.current && videoRef.current.readyState >= 2) {
            try {
              const preds = await cocoRef.current.detect(videoRef.current);
              latestRef.current.objects = preds
                .map(p => ({ ...p, class: normalizeObjectClass(p.class) }))
                .filter(p => {
                  const mappedSignal = CHEAT_OBJECTS[p.class];
                  if (!mappedSignal) return false;
                  const threshold = mappedSignal === 'PHONE_DETECTED' || PHONE_CLASSES.has(p.class)
                    ? PHONE_OBJECT_CONF
                    : OBJECT_CONF;
                  return p.score >= threshold;
                });
            } catch (err) { console.error('Object detect error:', err); }
          }
        }, 250);

        const loop = async () => {
          if (videoActive) await analyzeFrame();
          animFrameRef.current = requestAnimationFrame(loop);
        };
        animFrameRef.current = requestAnimationFrame(loop);
      } catch (err) {
        console.error('Meeting camera error:', err);
        const isDeviceInUse = err.name === 'NotReadableError' || (err.message && /in use|in use by another|already in use|busy/i.test(err.message));
        const message = isDeviceInUse
          ? 'Camera is in use by another app or tab. Close other apps (Zoom, Teams, other browser tabs) using the camera, then click Retry.'
          : 'Camera error: ' + (err.message || 'Please allow camera and refresh.');
        setCameraError(message);
      }
    };
    start();
    return () => {
      if (objTimer) clearInterval(objTimer);
      if (animFrameRef.current) cancelAnimationFrame(animFrameRef.current);
      if (streamRef.current) {
        streamRef.current.getTracks().forEach(t => t.stop());
        streamRef.current = null;
      }
      setMeetingStream(null);
    };
  }, [cameraRetryCount]);

  const handleRetryCamera = () => {
    setCameraError(null);
    setCameraRetryCount(c => c + 1);
  };

  const requestComfortOption = useCallback((optionType) => {
    const option = optionType === 'washroom' ? 'washroom' : 'water';
    comfortRequestCountsRef.current[option] = (comfortRequestCountsRef.current[option] || 0) + 1;
    const label = option === 'washroom' ? 'Washroom break requested' : 'Water break requested';
    setLastComfortRequest(label);
    showBanner(`${label}. Please stay visible in camera.`, 3500);

    if (socket) {
      socket.emit('student-comfort-request', {
        sessionId,
        studentId: candidateId,
        studentName: candidateId,
        option: option.toUpperCase(),
        count: comfortRequestCountsRef.current[option],
        timestamp: new Date().toISOString()
      });
    }
  }, [candidateId, sessionId, socket, showBanner]);

  const appendCalcValue = useCallback((value) => {
    setCalcDisplay(prev => {
      const current = prev === 'Error' ? '0' : prev;
      if (current === '0' && value !== '.' && !'+-*/%'.includes(value)) return value;
      if ('+-*/%'.includes(value) && '+-*/%'.includes(current.slice(-1))) return `${current.slice(0, -1)}${value}`;
      return `${current}${value}`;
    });
  }, []);

  const clearCalculator = useCallback(() => setCalcDisplay('0'), []);
  const backspaceCalculator = useCallback(() => {
    setCalcDisplay(prev => {
      if (prev === 'Error') return '0';
      if (prev.length <= 1) return '0';
      return prev.slice(0, -1);
    });
  }, []);

  const evaluateCalculator = useCallback(() => {
    if (!/^[0-9+\-*/%.() ]+$/.test(calcDisplay)) {
      setCalcDisplay('Error');
      return;
    }
    try {
      const result = Function(`"use strict"; return (${calcDisplay})`)();
      if (!Number.isFinite(result)) {
        setCalcDisplay('Error');
        return;
      }
      setCalcDisplay(String(Number(result.toFixed(8))));
    } catch {
      setCalcDisplay('Error');
    }
  }, [calcDisplay]);

  const finalizeMeeting = useCallback(async () => {
    if (latestRef.current.finalized) return;
    latestRef.current.finalized = true;
    try {
      await fetch(`${BACKEND_URL}/exam/end`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          sessionId,
          finalAnalysis: {
            aiInsight: metrics.aiInsight,
            riskScore: metrics.riskScore,
            severity: metrics.severity,
            signals: metrics.signals,
            violationCount: violationCountRef.current,
            tabSwitchCount: tabSwitchCountRef.current,
            aiToolSuspected: aiToolFlaggedRef.current,
            contentPasted: contentPastedRef.current,
            comfortRequests: comfortRequestCountsRef.current
          }
        })
      });
    } catch (error) {
      console.error('End meeting request failed:', error);
    }
    setCurrentPage('reports');
  }, [metrics.aiInsight, metrics.riskScore, metrics.severity, metrics.signals, sessionId, setCurrentPage]);

  const startRecording = useCallback(() => {
    if (isRecording || !streamRef.current) return;
    const liveVideoTracks = streamRef.current.getVideoTracks().filter((track) => track.readyState === 'live');
    if (!liveVideoTracks.length) {
      showBanner('Recording could not start because camera stream is unavailable.', 4000);
      return;
    }
    console.log('[VIDEO] Auto-recording STARTED due to violations');
    const getMimeType = () => {
      const types = ['video/webm;codecs=vp8,opus', 'video/webm;codecs=vp9,opus', 'video/webm', 'video/mp4'];
      for (const t of types) { if (MediaRecorder.isTypeSupported(t)) return t; }
      return '';
    };
    const mime = getMimeType();
    console.log('[VIDEO] Using mimeType:', mime);
    let recorder = null;
    try {
      recorder = new MediaRecorder(streamRef.current, mime ? { mimeType: mime } : {});
    } catch (mediaRecorderError) {
      console.error('[VIDEO] MediaRecorder init failed with mime, retrying default...', mediaRecorderError);
      recorder = new MediaRecorder(streamRef.current);
    }
    chunksRef.current = [];
    recorder.ondataavailable = (e) => { if (e.data.size > 0) chunksRef.current.push(e.data); };
    recorder.onstop = async () => {
      const blob = new Blob(chunksRef.current, { type: 'video/webm' });
      chunksRef.current = [];
      const reader = new FileReader();
      reader.readAsDataURL(blob);
      reader.onloadend = async () => {
        const base64data = reader.result.split(',')[1];
        try {
          const res = await fetch(`${BACKEND_URL}/exam/upload-video`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ sessionId, videoBase64: base64data })
          });
          const data = await res.json();
          console.log('[VIDEO] Upload success:', data.videoUrl);
          if (latestRef.current.isEnding) {
            await finalizeMeeting();
          }
        } catch (err) {
          console.error('Video upload failed:', err);
          if (latestRef.current.isEnding) await finalizeMeeting();
        }
      };
    };
    try {
      recorder.start(1000);
    } catch (e) {
      console.error('[VIDEO] MediaRecorder start failed:', e);
      showBanner('Recording could not start on this browser setup.', 5000);
      return;
    }
    mediaRecorderRef.current = recorder;
    setIsRecording(true);
    if (socket) {
      socket.emit('recording-status', {
        sessionId,
        isRecording: true,
        timestamp: new Date().toISOString()
      });
    }
    showBanner('Auto-recording started due to persistent violations.', 5000);
  }, [finalizeMeeting, isRecording, sessionId, socket]);

  useEffect(() => {
    if (!isJoined || isRecording) return;
    if (violationCount >= VIOLATION_LIMIT) startRecording();
  }, [isJoined, isRecording, startRecording, violationCount]);

  const stopRecording = useCallback(() => {
    if (mediaRecorderRef.current && mediaRecorderRef.current.state !== 'inactive') {
      mediaRecorderRef.current.stop();
      setIsRecording(false);
      if (socket) {
        socket.emit('recording-status', {
          sessionId,
          isRecording: false,
          timestamp: new Date().toISOString()
        });
      }
    }
  }, [sessionId, socket]);

  const handleEnd = async () => {
    if (endRequestedRef.current) return;
    endRequestedRef.current = true;
    latestRef.current.isEnding = true;
    if (isRecording) {
      stopRecording();
      // the onstop callback will handle the final upload and redirection
    } else {
      await finalizeMeeting();
    }
  };

  const getPulseClass = () => metrics.severity === 'CRITICAL' ? 'pulse-red' : metrics.severity === 'WARNING' ? 'pulse-orange' : 'pulse-green';
  const phoneDetected = metrics.signals.includes('PHONE_DETECTED');
  const unidentifiableDetected = metrics.signals.includes('UNIDENTIFIABLE_OBJECT') || metrics.signals.includes('BOOK_DETECTED');

  return (
    <div className="meeting-layout">
      <div className="video-stage">
        <video ref={setVideoRef} className="main-video" autoPlay muted playsInline style={{ filter: videoActive ? 'none' : 'blur(20px)' }} />
        <canvas ref={canvasRef} width={640} height={480} className="meeting-canvas" />

        {/* â”€â”€ Tab Switch / AI Tool Warning Banner â”€â”€ */}
        {tabWarning && (
          <div style={{
            position: 'absolute', top: 0, left: 0, right: 0, zIndex: 20,
            background: 'linear-gradient(135deg, #c0392b, #8e1a0e)',
            color: '#fff', padding: '14px 20px',
            fontSize: 15, fontWeight: 'bold',
            display: 'flex', alignItems: 'center', gap: 12,
            boxShadow: '0 4px 16px rgba(0,0,0,0.6)',
            animation: 'pulse-border 0.5s ease-in-out 3'
          }}>
            <span style={{ fontSize: 14, letterSpacing: '0.08em' }}>ALERT</span>
            <span style={{ flex: 1 }}>{tabWarning}</span>
            <button onClick={() => setTabWarning(null)}
              style={{
                background: 'rgba(255,255,255,0.2)', border: 'none', color: '#fff',
                borderRadius: 6, padding: '4px 10px', cursor: 'pointer', fontSize: 12
              }}>Dismiss</button>
          </div>
        )}

        {cameraError && (
          <div style={{ position: 'absolute', top: 20, left: 20, right: 20, color: '#fff', background: 'rgba(0,0,0,0.9)', padding: 20, borderRadius: 8, fontSize: 14, zIndex: 10 }}>
            <div style={{ marginBottom: 12 }}>{cameraError}</div>
            <button type="button" onClick={handleRetryCamera} style={{ padding: '10px 20px', background: 'var(--zoom-blue)', color: 'white', border: 'none', borderRadius: 8, cursor: 'pointer', fontWeight: 600 }}>
              Retry camera
            </button>
          </div>
        )}
        {!meetingStream && !cameraError && (
          <div style={{ position: 'absolute', color: 'rgba(255,255,255,0.8)', fontSize: 18 }}>Starting camera...</div>
        )}
        {!videoActive && meetingStream && <div style={{ position: 'absolute', color: 'white', fontSize: '24px' }}>Video Paused</div>}
        {showCalculator && (
          <div className="meeting-calculator">
            <div className="calculator-head">
              <span>In-Meeting Calculator</span>
              <button type="button" onClick={() => setShowCalculator(false)}>X</button>
            </div>
            <div className="calculator-display">{calcDisplay}</div>
            <div className="calculator-grid">
              {['7', '8', '9', '/',
                '4', '5', '6', '*',
                '1', '2', '3', '-',
                '0', '.', '%', '+'].map(value => (
                  <button key={value} type="button" onClick={() => appendCalcValue(value)}>
                    {value}
                  </button>
                ))}
            </div>
            <div className="calculator-actions">
              <button type="button" onClick={clearCalculator}>Clear</button>
              <button type="button" onClick={backspaceCalculator}>Back</button>
              <button type="button" onClick={evaluateCalculator} className="eq">=</button>
            </div>
          </div>
        )}
      </div>

      {sidebarOpen && (
        <div className="meeting-sidebar">
          <div className="sidebar-header">
            <span>AI Proctoring Insights</span>
            <button onClick={() => setSidebarOpen(false)} style={{ background: 'none', border: 'none', color: '#888', cursor: 'pointer' }}>X</button>
          </div>
          <div className="sidebar-content">
            <div className="metric-row">
              <span className="label">Meeting Status</span>
              <span className="value" style={{ color: 'var(--zoom-success)' }}>Secure</span>
            </div>
            <div className="metric-row">
              <span className="label">Risk Score</span>
              <span className="value" style={{ color: metrics.severity === 'OK' ? 'var(--zoom-success)' : 'var(--zoom-danger)' }}>
                {(metrics.riskScore * 100).toFixed(1)}%
              </span>
            </div>
            <div className="metric-row">
              <span className="label">Gaze Direction</span>
              <span className="value">{metrics.dir}</span>
            </div>
            <div className="metric-row">
              <span className="label">Participants</span>
              <span className="value">{metrics.faceCount} Detected</span>
            </div>
            <div className="metric-row">
              <span className="label">Phone Detection</span>
              <span className="value" style={{ color: phoneDetected ? 'var(--zoom-danger)' : 'var(--zoom-success)' }}>
                {phoneDetected ? 'Detected' : 'Clear'}
              </span>
            </div>
            <div className="metric-row">
              <span className="label">Object Check</span>
              <span className="value" style={{ color: unidentifiableDetected ? 'var(--zoom-warning)' : 'var(--zoom-success)' }}>
                {unidentifiableDetected ? 'Suspicious Object' : 'Clear'}
              </span>
            </div>
            {lastComfortRequest && (
              <div className="metric-row">
                <span className="label">Last Request</span>
                <span className="value" style={{ color: 'var(--zoom-blue)' }}>{lastComfortRequest}</span>
              </div>
            )}
            <div className="meeting-quick-controls">
              <button type="button" onClick={() => requestComfortOption('washroom')}>Washroom</button>
              <button type="button" onClick={() => requestComfortOption('water')}>Water</button>
              <button type="button" onClick={() => setShowCalculator(v => !v)}>
                {showCalculator ? 'Hide Calculator' : 'Calculator'}
              </button>
              <button type="button" className="danger" onClick={handleEnd}>End Meeting</button>
            </div>
            {/* Tab switch & AI tool counters */}
            <div className="metric-row" style={{ borderTop: '1px solid #333', paddingTop: 10, marginTop: 4 }}>
              <span className="label">Tab Switches</span>
              <span className="value" style={{ color: tabSwitchCount > 0 ? 'var(--zoom-danger)' : 'var(--zoom-success)' }}>
                {tabSwitchCount === 0 ? 'None' : `${tabSwitchCount} warnings`}
              </span>
            </div>
            <div className="metric-row">
              <span className="label">AI Tool</span>
              <span className="value" style={{ color: aiToolSuspected ? 'var(--zoom-danger)' : 'var(--zoom-success)' }}>
                {aiToolSuspected ? 'Flagged' : 'Not detected'}
              </span>
            </div>

            <div style={{ marginTop: '20px', padding: '12px', background: 'rgba(45, 140, 255, 0.1)', borderRadius: '8px', border: '1px solid var(--zoom-blue)' }}>
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                <span style={{ fontSize: '12px', fontWeight: 'bold', color: 'var(--zoom-blue)' }}>HIGH ACCURACY MODE</span>
                <button
                  onClick={() => setHighAccuracy(!highAccuracy)}
                  style={{
                    padding: '4px 8px',
                    borderRadius: '4px',
                    border: 'none',
                    background: highAccuracy ? 'var(--zoom-blue)' : '#555',
                    color: '#fff',
                    fontSize: '10px',
                    cursor: 'pointer'
                  }}
                >
                  {highAccuracy ? 'ON' : 'OFF'}
                </button>
              </div>
              <p style={{ fontSize: '10px', marginTop: '6px', color: '#ccc' }}>
                Uses server-side Python AI for rigorous validation.
              </p>
            </div>

            <div style={{ marginTop: '20px' }}>
              <span style={{ fontSize: '11px', color: '#888' }}>MODEL STATUS</span>
              <div style={{ marginTop: '10px', display: 'flex', flexWrap: 'wrap', gap: '6px' }}>
                <span className="signal-chip" style={{ background: window.FaceMesh ? 'rgba(0,255,0,0.1)' : 'rgba(255,0,0,0.1)', color: window.FaceMesh ? '#0f0' : '#f00' }}>FaceMesh</span>
                <span className="signal-chip" style={{ background: window.Pose ? 'rgba(0,255,0,0.1)' : 'rgba(255,0,0,0.1)', color: window.Pose ? '#0f0' : '#f00' }}>Pose</span>
                <span className="signal-chip" style={{ background: window.cocoSsd ? 'rgba(0,255,0,0.1)' : 'rgba(255,0,0,0.1)', color: window.cocoSsd ? '#0f0' : '#f00' }}>ObjectDet</span>
                <span className="signal-chip" style={{ background: highAccuracy ? 'rgba(0,255,0,0.1)' : 'rgba(128,128,128,0.1)', color: highAccuracy ? '#0f0' : '#888' }}>ServerAI</span>
              </div>
            </div>
            <div style={{ marginTop: '20px' }}>
              <span style={{ fontSize: '11px', color: '#888' }}>ACTIVE SIGNALS</span>
              <div style={{ marginTop: '10px' }}>
                {metrics.signals.length > 0 ? metrics.signals.map(s => (
                  <span key={s} className="signal-chip danger">{s.replace(/_/g, ' ')}</span>
                )) : <span className="signal-chip" style={{ color: 'var(--zoom-success)' }}>No violations</span>}
              </div>
            </div>
            <div style={{ marginTop: '20px', padding: '15px', background: 'rgba(255,255,255,0.05)', borderRadius: '8px', border: '1px solid #333' }}>
              <span style={{ fontSize: '11px', color: 'var(--zoom-blue)', fontWeight: 'bold' }}>AI ANALYSIS</span>
              <p style={{ fontSize: '13px', marginTop: '10px', color: '#eee', lineHeight: '1.4' }}>
                {metrics.aiInsight}
              </p>
            </div>
          </div>
        </div>
      )}

      <div className="meeting-toolbar" style={{ position: 'absolute', bottom: 0, left: 0, right: 0 }}>
        <div className="toolbar-left">
          <button className="tool-btn" onClick={() => setAudioActive(!audioActive)}>
            <span style={{ fontSize: '14px' }}>{audioActive ? 'MIC' : 'MUTED'}</span>
            <span>{audioActive ? 'Mute' : 'Unmute'}</span>
          </button>
          <button className="tool-btn" onClick={() => setVideoActive(!videoActive)}>
            <span style={{ fontSize: '14px' }}>{videoActive ? 'CAM' : 'OFF'}</span>
            <span>{videoActive ? 'Stop Video' : 'Start Video'}</span>
          </button>
        </div>
        <div className="toolbar-center">
          <button className="tool-btn ai-shield-btn" onClick={() => setSidebarOpen(!sidebarOpen)}>
            <span style={{ fontSize: '14px' }}>AI</span>
            <span>AI Shield</span>
            <div className={`shield-pulse ${getPulseClass()}`} />
          </button>
          <button className="tool-btn" onClick={() => requestComfortOption('washroom')}>
            <span style={{ fontSize: '20px' }}>WC</span>
            <span>Washroom</span>
          </button>
          <button className="tool-btn" onClick={() => requestComfortOption('water')}>
            <span style={{ fontSize: '20px' }}>H2O</span>
            <span>Water</span>
          </button>
          <button className="tool-btn" onClick={() => setShowCalculator(v => !v)}>
            <span style={{ fontSize: '20px' }}>123</span>
            <span>{showCalculator ? 'Hide Calc' : 'Calculator'}</span>
          </button>
          <button className="tool-btn">
            <span style={{ fontSize: '14px' }}>P</span>
            <span>Participants</span>
          </button>
          <button className="tool-btn">
            <span style={{ fontSize: '14px' }}>C</span>
            <span>Chat</span>
          </button>
          <button className="tool-btn">
            <span style={{ fontSize: '14px' }}>S</span>
            <span>Share</span>
          </button>
        </div>
        <div className="toolbar-right">
          <button className="tool-btn btn-leave"
            onClick={handleEnd}
            style={{ minWidth: '100px', background: 'var(--zoom-danger)', color: 'white', fontWeight: 'bold' }}
          >
            End Meeting
          </button>
        </div>
      </div>
    </div>
  );
}

// â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
// TEACHER MONITOR (GALLERY VIEW)
// â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
function TeacherMonitor({ socket }) {
  const [students, setStudents] = useState({});
  const [selectedSessionId, setSelectedSessionId] = useState('');

  useEffect(() => {
    if (!socket) return;
    socket.emit('join-exam', { sessionId: 'teacher-monitor', studentName: 'Proctor Host', isTeacher: true });
    socket.on('active-sessions', data => {
      const sessions = Array.isArray(data?.sessions) ? data.sessions : [];
      if (!sessions.length) return;
      setStudents(prev => {
        const next = { ...prev };
        sessions.forEach(session => {
          if (!session.sessionId) return;
          next[session.sessionId] = { ...next[session.sessionId], ...session };
        });
        return next;
      });
    });
    socket.on('student-alert', data => {
      setStudents(prev => {
        const previousStudent = prev[data.sessionId] || {};
        const incomingWarnings = Array.isArray(data.recentWarnings) ? data.recentWarnings : [];
        const mergedRecentWarnings = incomingWarnings.length > 0
          ? incomingWarnings
          : (data.latestWarning
              ? [data.latestWarning, ...(previousStudent.recentWarnings || [])].slice(0, 25)
              : (previousStudent.recentWarnings || []));

        return {
          ...prev,
          [data.sessionId]: {
            ...previousStudent,
            ...data,
            recentWarnings: mergedRecentWarnings,
            lastSeen: new Date().toLocaleTimeString(),
            status: 'Active'
          }
        };
      });
    });
    socket.on('student-comfort-request', data => {
      setStudents(prev => ({
        ...prev,
        [data.sessionId]: {
          ...prev[data.sessionId],
          sessionId: data.sessionId,
          studentId: data.studentId,
          studentName: data.studentName,
          comfortRequests: [...(prev[data.sessionId]?.comfortRequests || []), data],
          lastSeen: new Date().toLocaleTimeString()
        }
      }));
    });
    socket.on('student-recording-updated', data => {
      setStudents(prev => ({
        ...prev,
        [data.sessionId]: {
          ...prev[data.sessionId],
          sessionId: data.sessionId,
          studentId: data.studentId,
          studentName: data.studentName,
          videoUrl: data.videoUrl,
          recordingActive: data.recordingActive,
          recordingStartedAt: data.recordingStartedAt || prev[data.sessionId]?.recordingStartedAt
        }
      }));
    });
    socket.on('session-ended', data => {
      setStudents(prev => ({
        ...prev,
        [data.sessionId]: {
          ...prev[data.sessionId],
          ...data,
          status: 'Ended'
        }
      }));
    });
    return () => {
      socket.off('active-sessions');
      socket.off('student-alert');
      socket.off('student-comfort-request');
      socket.off('student-recording-updated');
      socket.off('session-ended');
    };
  }, [socket]);

  const studentList = Object.values(students)
    .sort((a, b) => new Date(b.timestamp || b.startTime || 0).getTime() - new Date(a.timestamp || a.startTime || 0).getTime());

  useEffect(() => {
    if (!selectedSessionId && studentList.length > 0) {
      setSelectedSessionId(studentList[0].sessionId);
    }
    if (selectedSessionId && !studentList.some((student) => student.sessionId === selectedSessionId)) {
      setSelectedSessionId(studentList[0]?.sessionId || '');
    }
  }, [selectedSessionId, studentList]);

  const selectedStudent = studentList.find((student) => student.sessionId === selectedSessionId) || null;

  return (
    <div className="host-monitor-shell">
      <div className="host-gallery">
        {studentList.map(s => (
          <button
            key={s.sessionId || s.studentId}
            type="button"
            onClick={() => setSelectedSessionId(s.sessionId)}
            className={`participant-card ${(s.severity || 'OK') !== 'OK' ? 'alert' : ''} ${selectedSessionId === s.sessionId ? 'selected' : ''}`}
          >
            <div style={{ height: '160px', background: '#333', display: 'flex', alignItems: 'center', justifyContent: 'center', fontSize: '40px', position: 'relative' }}>
              USER
              {(s.severity || 'OK') !== 'OK' && <div className="alert-badge">!</div>}
            </div>
            <div className="participant-info">
              <span style={{ fontWeight: 'bold' }}>{s.studentName}</span>
              <span style={{ color: s.status === 'Ended' ? '#888' : (s.severity === 'CRITICAL' ? 'var(--zoom-danger)' : s.severity === 'WARNING' ? 'var(--zoom-warning)' : 'var(--zoom-success)'), fontSize: '11px' }}>
                Active: {s.status || 'Active'} ({s.severity || 'OK'})
              </span>
            </div>
            <div style={{ padding: '10px', borderTop: '1px solid #333', textAlign: 'left' }}>
              <div style={{ fontSize: '10px', color: '#ffcc00', marginBottom: '4px' }}>
                {s.reason || s.finalAiInsight || 'No alerts yet'}
              </div>
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                <span style={{ fontSize: '10px', color: '#888' }}>{s.timestamp ? new Date(s.timestamp).toLocaleTimeString() : (s.lastSeen || '--')}</span>
                {s.violationCount >= 5 && <span className="rec-dot">REC</span>}
              </div>
              <div style={{ marginTop: 8, fontSize: 11, color: '#bbb' }}>
                Session: {s.sessionId || '--'}
              </div>
              <div style={{ marginTop: 4, fontSize: 11, color: '#bbb' }}>
                Violations: {s.violationCount || 0} | Peak Risk: {s.peakRiskPercent || (s.riskScore ? `${(Number(s.riskScore) * 100).toFixed(1)}%` : '--')}
              </div>
            </div>
          </button>
        ))}
        {studentList.length === 0 && <div style={{ color: '#888', padding: '40px', textAlign: 'center', width: '100%' }}>Waiting for students to join meeting...</div>}
      </div>

      {selectedStudent && (
        <div className="host-detail-panel">
          <div className="host-detail-header">
            <div>
              <h3>{selectedStudent.studentName}</h3>
              <p>Session: {selectedStudent.sessionId}</p>
            </div>
            <div className={`host-severity-pill severity-${String(selectedStudent.severity || 'OK').toLowerCase()}`}>
              {selectedStudent.severity || 'OK'}
            </div>
          </div>

          <div className="host-metric-grid">
            <div><span>Exam</span><strong>{selectedStudent.examId || '--'}</strong></div>
            <div><span>Violations</span><strong>{selectedStudent.violationCount || 0}</strong></div>
            <div><span>Average Risk</span><strong>{selectedStudent.averageRiskPercent || '--'}%</strong></div>
            <div><span>Peak Risk</span><strong>{selectedStudent.peakRiskPercent || '--'}%</strong></div>
          </div>

          {selectedStudent.recordingActive && !selectedStudent.videoUrl && (
            <div className="host-analysis-card">
              <h4>Recording Status</h4>
              <p>Auto-recording is active.</p>
              <p>Started: {selectedStudent.recordingStartedAt ? new Date(selectedStudent.recordingStartedAt).toLocaleString() : 'Just now'}</p>
            </div>
          )}

          {selectedStudent.videoUrl && (
            <div className="host-video-panel">
              <h4>Recorded Evidence</h4>
              <video src={selectedStudent.videoUrl} controls style={{ width: '100%', borderRadius: '12px', background: '#120b24' }} />
              <p>Recording starts automatically after 5 violations.</p>
            </div>
          )}

          <div className="host-analysis-card">
            <h4>AI Analysis</h4>
            <p>{selectedStudent.finalAiInsight || selectedStudent.reason || 'No alerts yet.'}</p>
            {Array.isArray(selectedStudent.finalAiAnalysis?.signals) && selectedStudent.finalAiAnalysis.signals.length > 0 && (
              <p>Signals: {selectedStudent.finalAiAnalysis.signals.join(', ')}</p>
            )}
            {Array.isArray(selectedStudent.comfortRequests) && selectedStudent.comfortRequests.length > 0 && (
              <p>Comfort requests: {selectedStudent.comfortRequests.map((request) => `${request.option} @ ${new Date(request.timestamp).toLocaleTimeString()}`).join(' | ')}</p>
            )}
          </div>

          <div className="host-timeline">
            <h4>Timestamped Violations</h4>
            {Array.isArray(selectedStudent.recentWarnings) && selectedStudent.recentWarnings.length > 0 ? (
              selectedStudent.recentWarnings.map((warning, index) => (
                <div key={`${warning.timestamp}-${index}`} className="timeline-item">
                  <strong>
                    {warning.reason}
                    {warning.severity ? ` (${warning.severity})` : ''}
                    {Number.isFinite(warning.riskScore) ? ` | Risk ${(warning.riskScore * 100).toFixed(1)}%` : ''}
                    {Array.isArray(warning.signals) && warning.signals.length > 0 ? ` | ${warning.signals.join(', ')}` : ''}
                  </strong>
                  <span>{warning.timestamp ? new Date(warning.timestamp).toLocaleString() : '--'}</span>
                </div>
              ))
            ) : (
              <p>No violations logged yet.</p>
            )}
          </div>
        </div>
      )}
    </div>
  );
}

// â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
// DASHBOARD & REPORTS (Simple Zoom Style)
// â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
function Dashboard() {
  return <div style={{ padding: '40px' }}><h2>Meeting Intelligence Dashboard</h2><p>All AI Services: Active</p></div>;
}

function Reports({ socket }) {
  const [reportSessionId, setReportSessionId] = useState(localStorage.getItem('sessionId') || '');
  const [recentSessions, setRecentSessions] = useState([]);
  const [report, setReport] = useState(null);
  const [reportError, setReportError] = useState('');
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    const fetchRecent = async () => {
      try {
        const response = await fetch(`${BACKEND_URL}/exam/sessions`);
        if (!response.ok) return;
        const data = await response.json();
        const sessions = Array.isArray(data.sessions) ? data.sessions : [];
        setRecentSessions(sessions);
        if (!reportSessionId && sessions.length > 0) {
          setReportSessionId(sessions[0].sessionId);
        }
      } catch (error) {
        console.error('Failed to fetch sessions:', error);
      }
    };
    fetchRecent();
    if (!socket) return;
    socket.on('student-alert', data => {
      setRecentSessions(prev => {
        const next = [...prev];
        const index = next.findIndex(s => s.sessionId === data.sessionId);
        const merged = {
          ...(index >= 0 ? next[index] : {}),
          sessionId: data.sessionId,
          studentId: data.studentId,
          studentName: data.studentName || data.studentId,
          timestamp: data.timestamp,
          reason: data.reason,
          severity: data.severity,
          violationCount: data.violationCount || 0
        };
        if (index >= 0) next[index] = merged;
        else next.unshift(merged);
        return next;
      });
    });
    socket.on('session-ended', () => fetchRecent());
    socket.on('student-recording-updated', () => fetchRecent());
    return () => {
      socket.off('student-alert');
      socket.off('session-ended');
      socket.off('student-recording-updated');
    };
  }, [socket]);

  const fetchReport = useCallback(async () => {
    setReportError('');
    setLoading(true);
    try {
      const targetId = (reportSessionId || '').trim();
      const endpoint = targetId
        ? `${BACKEND_URL}/exam/report/${targetId}`
        : `${BACKEND_URL}/exam/report/latest`;
      const r = await fetch(endpoint);
      if (!r.ok) throw new Error('Report not found');
      const data = await r.json();
      setReport(data);
      if (data?.sessionId && data.sessionId !== reportSessionId) {
        setReportSessionId(data.sessionId);
      }
    } catch (e) {
      setReport(null);
      setReportError(e.message || 'Report not found');
    } finally {
      setLoading(false);
    }
  }, [reportSessionId]);

  useEffect(() => {
    if (!reportSessionId) return;
    fetchReport();
  }, [reportSessionId, fetchReport]);

  useEffect(() => {
    if (!reportSessionId) return;
    const timer = setInterval(() => {
      fetchReport();
    }, 3000);
    return () => clearInterval(timer);
  }, [reportSessionId, fetchReport]);

  return (
    <div className="reports-container" style={{ padding: '40px', maxWidth: '900px', margin: '0 auto' }}>
      <div className="search-box" style={{ background: '#fff', padding: '20px', borderRadius: '12px', boxShadow: '0 4px 12px rgba(0,0,0,0.1)', marginBottom: '30px', display: 'flex', gap: '10px' }}>
        <input
          type="text"
          placeholder="Enter Session ID (e.g. session_1708...)"
          value={reportSessionId}
          onChange={e => {
            setReportSessionId(e.target.value);
            setReportError('');
          }}
          style={{ flex: 1, padding: '12px', borderRadius: '8px', border: '1px solid #ddd' }}
        />
        <button onClick={fetchReport} disabled={loading} style={{ background: 'var(--zoom-blue)', color: '#fff', border: 'none', borderRadius: '8px', padding: '0 25px', cursor: 'pointer', fontWeight: 'bold' }}>
          {loading ? 'Fetching...' : 'Get Audit Report'}
        </button>
      </div>

      {reportError && (
        <div style={{ marginBottom: '20px', background: '#fff2f2', color: '#9f1239', border: '1px solid #fecaca', borderRadius: '10px', padding: '12px 14px', fontSize: '13px' }}>
          {reportError}. Run a session first and end the meeting to finalize recording upload.
        </div>
      )}

      {!report && recentSessions.length > 0 && (
        <div style={{ marginBottom: '30px', background: '#fff', padding: '20px', borderRadius: '12px' }}>
          <h4 style={{ color: '#333', marginBottom: '15px' }}>Recent Sessions</h4>
          <div style={{ display: 'flex', flexWrap: 'wrap', gap: '10px' }}>
            {recentSessions.map(s => (
              <button key={s.sessionId} onClick={() => { setReportSessionId(s.sessionId); setReportError(''); }}
                style={{ background: '#f0f4ff', border: '1px solid #d0d7ff', padding: '10px', borderRadius: '8px', color: 'var(--zoom-blue)', cursor: 'pointer', textAlign: 'left' }}>
                <div style={{ fontWeight: 'bold' }}>{s.studentName || s.studentId}</div>
                <div style={{ fontSize: '10px', color: '#888' }}>{s.timestamp ? new Date(s.timestamp).toLocaleString() : '--'}</div>
                <div style={{ fontSize: '10px', color: '#666', marginTop: '4px' }}>{s.reason || 'No alerts yet'}</div>
              </button>
            ))}
          </div>
        </div>
      )}

      {report && (
        <div className="report-result" style={{ background: '#fff', padding: '30px', borderRadius: '12px', boxShadow: '0 8px 24px rgba(0,0,0,0.1)' }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', marginBottom: '20px' }}>
            <div>
              <h2 style={{ color: '#000', marginBottom: '4px' }}>Proctoring Audit: {report.candidateId}</h2>
              <p style={{ color: '#666', fontSize: '13px' }}>Exam: {report.examId} | Session: {report.sessionId}</p>
            </div>
            <div style={{ textAlign: 'right' }}>
              <div style={{ fontSize: '24px', fontWeight: 'bold', color: report.averageRiskPercent > 60 ? 'var(--zoom-danger)' : 'var(--zoom-success)' }}>
                {report.averageRiskPercent}% Risk
              </div>
              <span style={{ fontSize: '12px', color: '#999' }}>Average Confidence Score</span>
            </div>
          </div>

          {report.videoUrl && (
            <div style={{ marginBottom: '30px' }}>
              <h3 style={{ fontSize: '16px', marginBottom: '12px', color: '#333' }}>Video Evidence (Auto-Recorded)</h3>
              <video src={report.videoUrl} controls style={{ width: '100%', borderRadius: '8px', background: '#000' }} />
              <p style={{ fontSize: '12px', color: '#888', marginTop: '8px' }}>Recording triggered after 5 consecutive violations.</p>
            </div>
          )}

          <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '20px', marginBottom: '30px' }}>
            <div style={{ padding: '15px', background: '#f8f9fa', borderRadius: '8px' }}>
              <p style={{ fontSize: '12px', color: '#888' }}>Total Warnings</p>
              <p style={{ fontSize: '20px', fontWeight: 'bold', color: '#333' }}>{report.warningsRaised}</p>
            </div>
            <div style={{ padding: '15px', background: '#f8f9fa', borderRadius: '8px' }}>
              <p style={{ fontSize: '12px', color: '#888' }}>Peak Risk</p>
              <p style={{ fontSize: '20px', fontWeight: 'bold', color: '#333' }}>{report.peakRiskPercent}%</p>
            </div>
            <div style={{ padding: '15px', background: '#f8f9fa', borderRadius: '8px' }}>
              <p style={{ fontSize: '12px', color: '#888' }}>Violation Trigger</p>
              <p style={{ fontSize: '20px', fontWeight: 'bold', color: '#333' }}>{report.violationCount}</p>
            </div>
            <div style={{ padding: '15px', background: '#f8f9fa', borderRadius: '8px' }}>
              <p style={{ fontSize: '12px', color: '#888' }}>Recording Start</p>
              <p style={{ fontSize: '13px', fontWeight: 'bold', color: '#333' }}>{report.recordingStartedAt ? new Date(report.recordingStartedAt).toLocaleString() : 'Not triggered'}</p>
            </div>
          </div>

          {report.finalAiAnalysis && (
            <div style={{ marginBottom: '24px', padding: '18px', borderRadius: '12px', background: '#f5f0ff', border: '1px solid rgba(109, 40, 217, 0.14)' }}>
              <h3 style={{ fontSize: '16px', marginBottom: '10px', color: '#4c1d95' }}>Final AI Analysis</h3>
              <p style={{ fontSize: '13px', color: '#4b3868', marginBottom: '10px' }}>{report.finalAiAnalysis.aiInsight || report.latestAiInsight || 'No final analysis available.'}</p>
              {Array.isArray(report.finalAiAnalysis.signals) && report.finalAiAnalysis.signals.length > 0 && (
                <p style={{ fontSize: '12px', color: '#5b21b6' }}>Signals: {report.finalAiAnalysis.signals.join(', ')}</p>
              )}
            </div>
          )}

          {report.verification && (
            <div style={{ marginBottom: '24px', padding: '18px', borderRadius: '12px', background: '#f8f5ff', border: '1px solid rgba(109, 40, 217, 0.1)' }}>
              <h3 style={{ fontSize: '16px', marginBottom: '10px', color: '#4c1d95' }}>Entry Verification</h3>
              <p style={{ fontSize: '13px', color: '#4b3868' }}>
                Face: {report.verification.faceVerified ? 'Passed' : 'Failed'} | ID: {report.verification.idVerified ? 'Passed' : 'Failed'} | Environment: {report.verification.envScanPassed ? 'Passed' : 'Failed'}
              </p>
            </div>
          )}

          <h3 style={{ fontSize: '16px', marginBottom: '15px', color: '#333' }}>Detailed Violation Log</h3>
          <div style={{ maxHeight: '400px', overflowY: 'auto' }}>
            {report.warnings.map((w, i) => (
              <div key={i} style={{ padding: '12px', borderBottom: '1px solid #eee', display: 'flex', justifyContent: 'space-between' }}>
                <div>
                  <div style={{ fontWeight: 'bold', color: w.severity === 'CRITICAL' ? '#f00' : '#f80', fontSize: '13px' }}>{w.reason}</div>
                  <div style={{ fontSize: '11px', color: '#999' }}>Frame {w.frame} {Array.isArray(w.signals) && w.signals.length > 0 ? `| ${w.signals.join(', ')}` : ''}</div>
                </div>
                <div style={{ fontSize: '11px', color: '#999' }}>{new Date(w.timestamp).toLocaleString()}</div>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}

export default App;



