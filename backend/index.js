import express from 'express';
import cors from 'cors';
import axios from 'axios';
import { Server } from 'socket.io';
import { createServer } from 'http';
import dotenv from 'dotenv';
import fs from 'fs';
import path from 'path';
import { fileURLToPath } from 'url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
dotenv.config({ path: path.join(__dirname, '.env') });

const app = express();
const server = createServer(app);
const io = new Server(server, {
  cors: { origin: "*", methods: ["GET", "POST"] }
});
const uploadsDir = path.join(__dirname, 'uploads');
if (!fs.existsSync(uploadsDir)) fs.mkdirSync(uploadsDir, { recursive: true });

app.use(cors());
app.use(express.json({ limit: '50mb' }));
app.use(express.urlencoded({ limit: '50mb', extended: true }));
app.use('/uploads', express.static(uploadsDir));

// Store active exam sessions and connections
const activeSessions = new Map();
const socketToSession = new Map();
const teacherSockets = new Set();
const dataDir = path.join(__dirname, 'data');
const sessionsFile = path.join(dataDir, 'sessions.json');
if (!fs.existsSync(dataDir)) fs.mkdirSync(dataDir, { recursive: true });

// AI Service URLs
const formatServiceUrl = (url) => {
  if (!url) return '';
  if (url.startsWith('http://') || url.startsWith('https://')) return url;
  return `https://${url}`;
};

const AI_SERVICES = {
  PRE_EXAM: formatServiceUrl(process.env.AI_PRE_EXAM_URL) || 'http://localhost:8000',
  MONITORING: formatServiceUrl(process.env.AI_MONITORING_URL) || 'http://localhost:8001',
  FLAGGING: formatServiceUrl(process.env.AI_FLAGGING_URL) || 'http://localhost:8002',
  AUDIT: formatServiceUrl(process.env.AI_AUDIT_URL) || 'http://localhost:8003'
};

// ElevenLabs Text-to-Speech (server-side so API key stays private)
const ELEVENLABS_API_KEY = process.env.ELEVENLABS_API_KEY || '';
const ELEVENLABS_VOICE_ID = process.env.ELEVENLABS_VOICE_ID || '';
const ELEVENLABS_MODEL_ID = process.env.ELEVENLABS_MODEL_ID || 'eleven_multilingual_v2';

const safePercent = (value) => {
  if (!Number.isFinite(value)) return '0.0';
  return (value * 100).toFixed(1);
};

const hydrateSession = (session) => ({
  sessionId: session.sessionId,
  candidateId: session.candidateId || 'unknown',
  examId: session.examId || 'unknown',
  verificationId: session.verificationId || null,
  verification: session.verification || null,
  startTime: session.startTime || new Date().toISOString(),
  endTime: session.endTime || null,
  frameCount: Number.isFinite(session.frameCount) ? session.frameCount : 0,
  warnings: Array.isArray(session.warnings) ? session.warnings : [],
  anomalies: Array.isArray(session.anomalies) ? session.anomalies : [],
  totalRiskAccum: Number.isFinite(session.totalRiskAccum) ? session.totalRiskAccum : 0,
  peakRisk: Number.isFinite(session.peakRisk) ? session.peakRisk : 0,
  violationCount: Number.isFinite(session.violationCount) ? session.violationCount : 0,
  cheatingSignalCounts: session.cheatingSignalCounts || {},
  latestSeverity: session.latestSeverity || 'OK',
  latestSignals: Array.isArray(session.latestSignals) ? session.latestSignals : [],
  latestRiskScore: Number.isFinite(session.latestRiskScore) ? session.latestRiskScore : 0,
  latestAiInsight: session.latestAiInsight || 'Monitoring started',
  lastReason: session.lastReason || null,
  lastAnalysisAt: session.lastAnalysisAt || null,
  recordingActive: !!session.recordingActive,
  recordingStartedAt: session.recordingStartedAt || null,
  comfortRequests: Array.isArray(session.comfortRequests) ? session.comfortRequests : [],
  finalAiAnalysis: session.finalAiAnalysis || null,
  lastWarningLoggedAt: Number.isFinite(session.lastWarningLoggedAt) ? session.lastWarningLoggedAt : 0,
  lastWarningSignature: session.lastWarningSignature || '',
  videoUrl: session.videoUrl || null
});

const persistSessions = () => {
  try {
    const sessions = Array.from(activeSessions.values()).map((session) => {
      const { studentSocket, ...serializable } = session;
      return serializable;
    });
    fs.writeFileSync(
      sessionsFile,
      JSON.stringify({ updatedAt: new Date().toISOString(), sessions }, null, 2),
      'utf8'
    );
  } catch (error) {
    console.error('[PERSIST ERROR]', error.message);
  }
};

const loadSessionsFromDisk = () => {
  try {
    if (!fs.existsSync(sessionsFile)) return;
    const raw = fs.readFileSync(sessionsFile, 'utf8');
    if (!raw) return;
    const parsed = JSON.parse(raw);
    const sessions = Array.isArray(parsed?.sessions) ? parsed.sessions : [];
    sessions.forEach((session) => {
      if (!session?.sessionId) return;
      activeSessions.set(session.sessionId, hydrateSession(session));
    });
    if (sessions.length > 0) {
      console.log(`[PERSIST] Loaded ${sessions.length} sessions from disk`);
    }
  } catch (error) {
    console.error('[PERSIST LOAD ERROR]', error.message);
  }
};

const buildTeacherSummary = (session) => {
  const averageRisk = session.frameCount > 0 ? (session.totalRiskAccum / session.frameCount) : 0;
  return {
    sessionId: session.sessionId,
    studentId: session.candidateId,
    studentName: session.candidateId,
    examId: session.examId,
    status: session.endTime ? 'Ended' : 'Active',
    timestamp: session.lastAnalysisAt || session.startTime,
    reason: session.lastReason || (session.finalAiAnalysis?.aiInsight || 'No alerts yet'),
    riskScore: session.latestRiskScore || 0,
    severity: session.latestSeverity || 'OK',
    signals: session.latestSignals || [],
    violationCount: session.violationCount || 0,
    warningsRaised: session.warnings.length,
    averageRiskPercent: safePercent(averageRisk),
    peakRiskPercent: safePercent(session.peakRisk || 0),
    finalAiInsight: session.finalAiAnalysis?.aiInsight || session.latestAiInsight || null,
    finalAiAnalysis: session.finalAiAnalysis || null,
    recordingActive: !!session.recordingActive,
    recordingStartedAt: session.recordingStartedAt || null,
    videoUrl: session.videoUrl || null,
    comfortRequests: session.comfortRequests || [],
    recentWarnings: session.warnings.slice(-25).reverse(),
    verification: session.verification || null,
    startTime: session.startTime,
    endTime: session.endTime || null
  };
};

loadSessionsFromDisk();

// â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
// REST ENDPOINTS
// â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

// Health check
app.get('/', (req, res) => {
  res.json({
    status: 'AI Proctored Exam Backend â€” MediaPipe Edition',
    timestamp: new Date().toISOString(),
    detectionEngine: 'Google MediaPipe (browser-side)',
    activeSessions: activeSessions.size,
    connectedTeachers: teacherSockets.size,
  });
});

// Log frontend errors
app.post('/log-error', (req, res) => {
  const { error, details, candidateId, sessionId } = req.body;
  console.error(`[FRONTEND ERROR] Student: ${candidateId || 'Unknown'} | Session: ${sessionId || 'None'}`);
  console.error(`Error: ${error}`);
  if (details) console.error(`Details: ${JSON.stringify(details, null, 2)}`);
  res.json({ success: true });
});

// Text-to-Speech proxy (ElevenLabs)
app.post('/tts', async (req, res) => {
  try {
    if (!ELEVENLABS_API_KEY || !ELEVENLABS_VOICE_ID) {
      return res.status(503).json({ error: 'TTS not configured' });
    }
    const rawText = typeof req.body?.text === 'string' ? req.body.text : '';
    const text = rawText.trim().slice(0, 400);
    if (!text) return res.status(400).json({ error: 'Missing text' });

    const response = await axios.post(
      `https://api.elevenlabs.io/v1/text-to-speech/${ELEVENLABS_VOICE_ID}`,
      {
        text,
        model_id: ELEVENLABS_MODEL_ID,
        voice_settings: { stability: 0.35, similarity_boost: 0.85 }
      },
      {
        responseType: 'arraybuffer',
        timeout: 15000,
        headers: {
          'Content-Type': 'application/json',
          Accept: 'audio/mpeg',
          'xi-api-key': ELEVENLABS_API_KEY
        }
      }
    );

    res.setHeader('Content-Type', 'audio/mpeg');
    res.setHeader('Cache-Control', 'no-store');
    return res.send(Buffer.from(response.data));
  } catch (error) {
    console.error('[TTS ERROR]', error.response?.status || '', error.message);
    return res.status(502).json({ error: 'TTS failed' });
  }
});

// Proxy to Python Monitoring Service
app.post('/analyze-frame', async (req, res) => {
  try {
    const { frame, sessionId } = req.body;
    if (!frame) return res.status(400).json({ error: 'No frame provided' });

    // Forward to Python AI Monitor (Port 8001)
    const response = await axios.post(`${AI_SERVICES.MONITORING}/analyze-live`,
      { frame },
      { timeout: 3000 }
    );

    res.json(response.data);
  } catch (error) {
    console.error('[AI PROXY ERROR]', error.message);
    res.status(502).json({
      error: 'AI Service unreachable',
      details: error.message,
      num_faces: 0,
      confidence: 0,
      anomaly_detected: false
    });
  }
});

// Pre-exam verification: store face/ID/env verification payload (optional, called from frontend before start)
app.post('/exam/verify', (req, res) => {
  const { candidateId, examId, faceVerified, idVerified, envScanPassed, faceSnapshot, idSnapshotUrl } = req.body;
  const verificationId = 'verify_' + Date.now();
  const verificationPassed = !!faceVerified && !!idVerified && !!envScanPassed;
  const payload = {
    verificationId,
    candidateId,
    examId,
    faceVerified: !!faceVerified,
    idVerified: !!idVerified,
    envScanPassed: !!envScanPassed,
    verificationPassed,
    faceSnapshot: faceSnapshot || null,
    idSnapshotUrl: idSnapshotUrl || null,
    verifiedAt: new Date().toISOString()
  };
  console.log(`[VERIFY] ${candidateId} | face: ${payload.faceVerified} | ID: ${payload.idVerified} | env: ${payload.envScanPassed}`);
  res.json({ success: true, verificationId, ...payload });
});

// Start exam session (optionally with verificationId from pre-exam)
app.post('/exam/start', (req, res) => {
  const { candidateId, examId, verificationId, verification } = req.body;
  const verificationPassed = !!verification?.faceVerified && !!verification?.idVerified && !!verification?.envScanPassed;
  if (!verificationId || !verificationPassed) {
    return res.status(400).json({ error: 'Pre-verification is required before joining the exam.' });
  }
  const sessionId = 'session_' + Date.now();

  activeSessions.set(sessionId, {
    sessionId,
    candidateId,
    examId,
    verificationId: verificationId || null,
    verification: verification || null,
    startTime: new Date().toISOString(),
    frameCount: 0,
    warnings: [],
    anomalies: [],
    totalRiskAccum: 0,
    peakRisk: 0,
    violationCount: 0,
    cheatingSignalCounts: {},
    latestSeverity: 'OK',
    latestSignals: [],
    latestRiskScore: 0,
    latestAiInsight: 'Monitoring started',
    lastReason: null,
    lastAnalysisAt: null,
    recordingActive: false,
    recordingStartedAt: null,
    comfortRequests: [],
    finalAiAnalysis: null,
    lastWarningLoggedAt: 0,
    lastWarningSignature: ''
  });
  persistSessions();

  console.log(`[SESSION] Started: ${sessionId} | student: ${candidateId} | exam: ${examId}`);
  res.json({ sessionId, candidateId, examId, startTime: activeSessions.get(sessionId).startTime });
});

// End exam session
app.post('/exam/end', (req, res) => {
  const { sessionId, finalAnalysis } = req.body;
  const session = activeSessions.get(sessionId);
  if (!session) return res.status(404).json({ error: 'Session not found' });

  const endTime = new Date().toISOString();
  session.endTime = endTime;
  session.recordingActive = false;
  if (finalAnalysis && typeof finalAnalysis === 'object') {
    session.finalAiAnalysis = finalAnalysis;
    session.latestAiInsight = finalAnalysis.aiInsight || session.latestAiInsight;
    session.latestSignals = Array.isArray(finalAnalysis.signals) ? finalAnalysis.signals : session.latestSignals;
    session.latestSeverity = finalAnalysis.severity || session.latestSeverity;
    session.latestRiskScore = Number.isFinite(finalAnalysis.riskScore) ? finalAnalysis.riskScore : session.latestRiskScore;
    if (Number.isFinite(finalAnalysis.violationCount)) {
      session.violationCount = Math.max(session.violationCount || 0, finalAnalysis.violationCount);
    }
  }
  persistSessions();
  console.log(`[SESSION] Ended: ${sessionId} | warnings: ${session.warnings.length}`);
  const summary = buildTeacherSummary(session);

  res.json({
    message: 'Exam session ended',
    sessionId,
    endTime,
    totalWarnings: session.warnings.length,
    summary
  });

  io.to('teachers').emit('session-ended', summary);
});

// Video upload endpoint
app.post('/exam/upload-video', (req, res) => {
  const { sessionId, videoBase64 } = req.body;
  const session = activeSessions.get(sessionId);
  if (!session) return res.status(404).json({ error: 'Session not found' });

  const fileName = `${sessionId}_${Date.now()}.webm`;
  const filePath = path.join(uploadsDir, fileName);
  const buffer = Buffer.from(videoBase64, 'base64');

  fs.writeFileSync(filePath, buffer);
  session.videoUrl = `http://localhost:5000/uploads/${fileName}`;
  persistSessions();

  console.log(`[VIDEO] Uploaded for session: ${sessionId}`);
  io.to('teachers').emit('student-recording-updated', {
    sessionId,
    studentId: session.candidateId,
    studentName: session.candidateId,
    videoUrl: session.videoUrl,
    recordingActive: !!session.recordingActive,
    recordingStartedAt: session.recordingStartedAt || null
  });
  res.json({ success: true, videoUrl: session.videoUrl });
});

// Get full proctoring report
app.get('/exam/report/:sessionId', (req, res) => {
  const requestedId = req.params.sessionId;
  const session = requestedId === 'latest'
    ? Array.from(activeSessions.values())
      .sort((a, b) => new Date(b.startTime || 0).getTime() - new Date(a.startTime || 0).getTime())[0]
    : activeSessions.get(requestedId);
  if (!session) return res.status(404).json({ error: 'Session not found' });

  const avgRisk = session.frameCount > 0
    ? safePercent(session.totalRiskAccum / session.frameCount)
    : '0.0';

  res.json({
    sessionId: session.sessionId,
    candidateId: session.candidateId,
    examId: session.examId,
    verification: session.verification || null,
    startTime: session.startTime,
    endTime: session.endTime || null,
    videoUrl: session.videoUrl || null,
    totalFramesAnalyzed: session.frameCount,
    warningsRaised: session.warnings.length,
    flaggedAnomalies: session.anomalies,
    warnings: session.warnings,
    averageRiskPercent: avgRisk,
    peakRiskPercent: safePercent(session.peakRisk || 0),
    cheatingSignalBreakdown: session.cheatingSignalCounts,
    violationCount: session.violationCount || 0,
    comfortRequests: session.comfortRequests || [],
    recordingStartedAt: session.recordingStartedAt || null,
    recordingActive: !!session.recordingActive,
    finalAiAnalysis: session.finalAiAnalysis || null,
    latestAiInsight: session.latestAiInsight || null,
    generatedAt: new Date().toISOString()
  });
});

app.get('/exam/sessions', (req, res) => {
  const sessions = Array.from(activeSessions.values())
    .map((session) => buildTeacherSummary(session))
    .sort((a, b) => new Date(b.startTime || 0).getTime() - new Date(a.startTime || 0).getTime());

  res.json({ sessions });
});

// â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
// WEBSOCKET HANDLER
// â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
io.on('connection', (socket) => {
  console.log(`[WS] Client connected: ${socket.id}`);

  // â”€â”€ Join exam session â”€â”€
  socket.on('join-exam', ({ sessionId, studentName, isTeacher }) => {
    if (isTeacher) {
      teacherSockets.add(socket.id);
      socket.join('teachers');
      console.log(`[TEACHER] Joined monitoring: ${socket.id}`);
      socket.emit('active-sessions', {
        sessions: Array.from(activeSessions.values()).map(buildTeacherSummary)
      });
    } else {
      socketToSession.set(socket.id, sessionId);
      const session = activeSessions.get(sessionId);
      if (session) {
        session.studentSocket = socket.id;
        console.log(`[STUDENT] ${studentName} joined: ${sessionId}`);
      }
    }
    socket.emit('join-success', {
      sessionId,
      message: isTeacher ? 'Teacher monitoring started' : 'MediaPipe detection active'
    });
  });

  // â”€â”€ Receive structured MediaPipe analysis result â”€â”€
  socket.on('analysis-result', (data) => {
    const {
      sessionId,
      faceCount,
      gazeOff,
      headTurned,
      bodyAnomaly,
      noFace,
      multipleFace,
      riskScore,
      cheatingSignals,
      severity,
      aiInsight,
      violationCount,
      tabSwitchCount,
      timestamp
    } = data;

    const session = activeSessions.get(sessionId);
    if (!session) {
      console.warn('[ANALYSIS] Session not found:', sessionId);
      return;
    }

    session.frameCount++;
    session.totalRiskAccum += riskScore || 0;
    if (riskScore > session.peakRisk) session.peakRisk = riskScore;

    // Tally individual signals
    if (cheatingSignals && Array.isArray(cheatingSignals)) {
      cheatingSignals.forEach(sig => {
        session.cheatingSignalCounts[sig] = (session.cheatingSignalCounts[sig] || 0) + 1;
      });
    }

    // Build human-readable reason from signals or legacy flags
    const reasons = [];
    if (cheatingSignals && cheatingSignals.length > 0) {
      const msg = {
        NO_FACE: 'Face not visible',
        MULTIPLE_FACE: 'Multiple faces detected',
        PHONE_DETECTED: 'Phone or object detected',
        BOOK_DETECTED: 'Book or reading material detected',
        UNIDENTIFIABLE_OBJECT: 'Unidentifiable object detected',
        EYES_CLOSED: 'Eyes closed 5+ seconds',
        GAZE_OFF: 'Gaze off-screen',
        HEAD_TURNED: 'Head turned',
        BODY_ANOMALY: 'Body posture anomaly',
        BODY_OUT_OF_FRAME: 'Body out of frame',
        EXCESSIVE_MOVEMENT: 'Excessive movement',
        LIP_MOVEMENT_TALKING: 'Lip movement (possible talking)',
        FACE_COVERED: 'Face covered',
        LOOKING_DOWN_PERSISTENT: 'Looking down persistently',
        TAB_SWITCH: 'Tab switch violation',
        AI_TOOL_SUSPECTED: 'AI tool usage suspected',
        CONTENT_PASTED: 'Suspicious content paste'
      };
      const seen = new Set();
      cheatingSignals.forEach(s => { if (msg[s] && !seen.has(s)) { reasons.push(msg[s]); seen.add(s); } });
    }
    if (reasons.length === 0 && (noFace || gazeOff || headTurned || bodyAnomaly)) {
      if (noFace) reasons.push('Student absent from camera');
      if (multipleFace) reasons.push('Multiple faces detected');
      if (gazeOff) reasons.push('Gaze off-screen');
      if (headTurned) reasons.push('Head pose violation');
      if (bodyAnomaly) reasons.push('Body posture anomaly');
    }
    const reason = reasons.length > 0 ? reasons.join('; ') : 'Suspicious behavior';

    const warning = {
      timestamp: timestamp || new Date().toISOString(),
      frame: session.frameCount,
      reason,
      riskScore: riskScore || 0,
      severity: severity || 'WARNING',
      signals: cheatingSignals || [],
      aiInsight: aiInsight || reason,
      details: { faceCount, gazeOff, headTurned, bodyAnomaly, noFace, multipleFace, tabSwitchCount }
    };

    if (Number.isFinite(violationCount)) {
      session.violationCount = Math.max(session.violationCount || 0, violationCount);
    } else if (severity !== 'OK') {
      session.violationCount = (session.violationCount || 0) + 1;
    }

    session.latestSeverity = severity || 'OK';
    session.latestSignals = Array.isArray(cheatingSignals) ? cheatingSignals : [];
    session.latestRiskScore = Number.isFinite(riskScore) ? riskScore : 0;
    session.latestAiInsight = aiInsight || reason;
    session.lastReason = reason;
    session.lastAnalysisAt = warning.timestamp;

    const hasViolation = (severity && severity !== 'OK') || (Array.isArray(cheatingSignals) && cheatingSignals.length > 0);
    if (!hasViolation) return;

    const warningSignature = `${severity || 'WARNING'}|${(cheatingSignals || []).join(',')}|${reason}`;
    const warningTimestamp = new Date(warning.timestamp).getTime();
    const shouldLogWarning =
      warningSignature !== session.lastWarningSignature ||
      !session.lastWarningLoggedAt ||
      (warningTimestamp - session.lastWarningLoggedAt) >= 1500;

    if (shouldLogWarning) {
      session.warnings.push(warning);
      session.anomalies.push({
        type: cheatingSignals?.[0] || 'unknown',
        timestamp: warning.timestamp,
        riskScore
      });
      session.lastWarningSignature = warningSignature;
      session.lastWarningLoggedAt = warningTimestamp;
      persistSessions();
    }

    console.log(`[ALERT] Student: ${session.candidateId} | Risk: ${(riskScore * 100).toFixed(1)}% | ${severity} | ${reason}`);

    socket.emit('warning-alert', {
      type: severity,
      message: reason,
      riskScore: (riskScore * 100).toFixed(1) + '%',
      signals: cheatingSignals,
      frameNumber: session.frameCount,
    });

    io.to('teachers').emit('student-alert', {
      sessionId,
      studentId: session.candidateId,
      studentName: session.candidateId,
      examId: session.examId,
      timestamp: warning.timestamp,
      reason,
      riskScore,
      signals: cheatingSignals,
      severity,
      aiInsight: aiInsight || reason,
      violationCount: session.violationCount,
      tabSwitchCount: Number.isFinite(tabSwitchCount) ? tabSwitchCount : undefined,
      recordingActive: !!session.recordingActive,
      recordingStartedAt: session.recordingStartedAt || null,
      latestWarning: warning,
      recentWarnings: session.warnings.slice(-25).reverse()
    });
  });

  // Teacher: request current warning list â”€â”€
  socket.on('recording-status', (data) => {
    const { sessionId, isRecording, timestamp } = data || {};
    if (!sessionId) return;
    const session = activeSessions.get(sessionId);
    if (!session) return;
    session.recordingActive = !!isRecording;
    if (isRecording && !session.recordingStartedAt) {
      session.recordingStartedAt = timestamp || new Date().toISOString();
    }
    persistSessions();
    io.to('teachers').emit('student-recording-updated', {
      sessionId,
      studentId: session.candidateId,
      studentName: session.candidateId,
      videoUrl: session.videoUrl || null,
      recordingActive: session.recordingActive,
      recordingStartedAt: session.recordingStartedAt || null
    });
  });

  socket.on('student-comfort-request', (data) => {
    const { sessionId, studentId, studentName, option, count, timestamp } = data || {};
    if (!sessionId) return;
    const session = activeSessions.get(sessionId);
    if (!session) return;
    const request = {
      sessionId,
      studentId: studentId || session.candidateId,
      studentName: studentName || session.candidateId,
      option: option || 'UNKNOWN',
      count: Number.isFinite(count) ? count : 1,
      timestamp: timestamp || new Date().toISOString()
    };
    session.comfortRequests.push(request);
    persistSessions();
    io.to('teachers').emit('student-comfort-request', request);
  });

  socket.on('get-warnings', () => {
    const sessions = Array.from(activeSessions.values()).map(s => ({
      sessionId: s.sessionId,
      student: s.candidateId,
      warnings: s.warnings.length,
      frames: s.frameCount,
      peakRisk: (s.peakRisk * 100).toFixed(1) + '%'
    }));
    socket.emit('warning-list', { sessions });
  });

  socket.on('disconnect', () => {
    console.log(`[WS] Disconnected: ${socket.id}`);
    socketToSession.delete(socket.id);
    teacherSockets.delete(socket.id);
  });
});

// â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
const PORT = process.env.PORT || 5000;
server.listen(PORT, () => {
  console.log(`\n[âœ“] Backend + WebSocket running on port ${PORT}`);
  console.log(`[âœ“] Detection Engine: Google MediaPipe (browser-side)`);
  console.log(`[âœ“] No external AI services required\n`);
  console.log(`REST Endpoints:`);
  console.log(`  POST /exam/start        - Start exam session`);
  console.log(`  POST /exam/end          - End exam session`);
  console.log(`  GET  /exam/report/:id   - Get proctoring report`);
  console.log(`\nWebSocket Events:`);
  console.log(`  join-exam        - Join exam room`);
  console.log(`  analysis-result  - Receive MediaPipe detection results`);
  console.log(`  get-warnings     - Poll current sessions\n`);
});


