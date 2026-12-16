import { EXERCISE_CATALOG, FAULT_MESSAGES } from './formCoach.js';

const POSE_CONNECTIONS = [
  [0, 1], [1, 2], [2, 3], [3, 7], [0, 4], [4, 5], [5, 6], [6, 8], [9, 10],
  [11, 12], [11, 13], [13, 15], [15, 17], [15, 19], [15, 21], [17, 19],
  [12, 14], [14, 16], [16, 18], [16, 20], [16, 22], [18, 20], [11, 23],
  [12, 24], [23, 24], [23, 25], [24, 26], [25, 27], [26, 28], [27, 29],
  [28, 30], [29, 31], [30, 32], [27, 31], [28, 32]
];

function angle2D(a, b, c, aspectRatio = 1) {
  if (!a || !b || !c) return null;
  if ([a, b, c].some((point) => !Number.isFinite(point.x) || !Number.isFinite(point.y) || (point.visibility ?? 1) < 0.45)) return null;
  const xScale = Number.isFinite(aspectRatio) && aspectRatio > 0 ? aspectRatio : 1;
  const v1x = (a.x - b.x) * xScale;
  const v1y = a.y - b.y;
  const v2x = (c.x - b.x) * xScale;
  const v2y = c.y - b.y;
  const n1 = Math.hypot(v1x, v1y);
  const n2 = Math.hypot(v2x, v2y);
  if (n1 < 1e-6 || n2 < 1e-6) return null;
  const cos = Math.max(-1, Math.min(1, (v1x * v2x + v1y * v2y) / (n1 * n2)));
  return Math.round((Math.acos(cos) * 180) / Math.PI);
}

function spineTilt2D(lm, aspectRatio = 1) {
  const ls = lm[11], rs = lm[12], lh = lm[23], rh = lm[24];
  if ([ls, rs, lh, rh].some((point) => !point || !Number.isFinite(point.x) || !Number.isFinite(point.y) || (point.visibility ?? 1) < 0.45)) return null;
  const sx = (ls.x + rs.x) / 2;
  const sy = (ls.y + rs.y) / 2;
  const hx = (lh.x + rh.x) / 2;
  const hy = (lh.y + rh.y) / 2;
  const xScale = Number.isFinite(aspectRatio) && aspectRatio > 0 ? aspectRatio : 1;
  const dx = (sx - hx) * xScale;
  const dy = sy - hy;
  const norm = Math.hypot(dx, dy);
  if (norm < 1e-6) return null;
  const cos = Math.max(-1, Math.min(1, -dy / norm));
  return Math.round((Math.acos(cos) * 180) / Math.PI);
}

export function extractFrameAngles(lm, aspectRatio = 1) {
  if (!lm || lm.length < 29) {
    return {
      leftKnee: null, rightKnee: null,
      leftHip: null, rightHip: null,
      leftShoulder: null, rightShoulder: null,
      leftElbow: null, rightElbow: null,
      spineTilt: null
    };
  }
  return {
    leftKnee: angle2D(lm[23], lm[25], lm[27], aspectRatio),
    rightKnee: angle2D(lm[24], lm[26], lm[28], aspectRatio),
    leftHip: angle2D(lm[11], lm[23], lm[25], aspectRatio),
    rightHip: angle2D(lm[12], lm[24], lm[26], aspectRatio),
    leftShoulder: angle2D(lm[23], lm[11], lm[13], aspectRatio),
    rightShoulder: angle2D(lm[24], lm[12], lm[14], aspectRatio),
    leftElbow: angle2D(lm[11], lm[13], lm[15], aspectRatio),
    rightElbow: angle2D(lm[12], lm[14], lm[16], aspectRatio),
    spineTilt: spineTilt2D(lm, aspectRatio)
  };
}

/**
 * Capture a JPEG snapshot from a video element with MediaPipe skeleton overlay.
 */
export function capturePoseSnapshot(video, landmarks = [], { mirror = false, highlightJoints = new Set(), maxWidth = 520, badgeText = '' } = {}) {
  const vw = video?.videoWidth || 640;
  const vh = video?.videoHeight || 480;
  if (!vw || !vh) return null;

  const scale = Math.min(1, maxWidth / vw);
  const w = Math.max(160, Math.round(vw * scale));
  const h = Math.max(120, Math.round(vh * scale));

  const canvas = document.createElement('canvas');
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext('2d');
  if (!ctx) return null;

  ctx.save();
  if (mirror) {
    ctx.translate(w, 0);
    ctx.scale(-1, 1);
  }
  ctx.drawImage(video, 0, 0, w, h);

  if (landmarks && landmarks.length) {
    ctx.lineWidth = 2.5;
    for (const [a, b] of POSE_CONNECTIONS) {
      if ((landmarks[a]?.visibility ?? 0) < 0.45 || (landmarks[b]?.visibility ?? 0) < 0.45) continue;
      const warn = highlightJoints.has(a) || highlightJoints.has(b);
      ctx.strokeStyle = warn ? '#f29e4c' : '#b5e388';
      ctx.beginPath();
      ctx.moveTo(landmarks[a].x * w, landmarks[a].y * h);
      ctx.lineTo(landmarks[b].x * w, landmarks[b].y * h);
      ctx.stroke();
    }
    landmarks.forEach((pt, idx) => {
      if ((pt.visibility ?? 0) < 0.45) return;
      const warn = highlightJoints.has(idx);
      ctx.fillStyle = warn ? '#ffb469' : '#f5fff0';
      ctx.beginPath();
      ctx.arc(pt.x * w, pt.y * h, warn ? 4.5 : 3, 0, Math.PI * 2);
      ctx.fill();
    });
  }
  ctx.restore();

  if (badgeText) {
    ctx.font = '600 12px system-ui, sans-serif';
    const textW = ctx.measureText(badgeText).width;
    ctx.fillStyle = 'rgba(18, 41, 35, 0.78)';
    ctx.beginPath();
    ctx.roundRect(10, h - 32, Math.min(w - 20, textW + 18), 22, 8);
    ctx.fill();
    ctx.fillStyle = '#e7f7d8';
    ctx.fillText(badgeText, 19, h - 17);
  }

  return canvas.toDataURL('image/jpeg', 0.78);
}

function formatAnglesSummary(angles, isUpper) {
  const parts = [];
  if (!isUpper) {
    if (angles.leftKnee !== null || angles.rightKnee !== null) {
      parts.push(`Knees L ${angles.leftKnee ?? '—'}° / R ${angles.rightKnee ?? '—'}°`);
    }
    if (angles.leftHip !== null || angles.rightHip !== null) {
      parts.push(`Hips L ${angles.leftHip ?? '—'}° / R ${angles.rightHip ?? '—'}°`);
    }
  } else {
    if (angles.leftShoulder !== null || angles.rightShoulder !== null) {
      parts.push(`Shoulders L ${angles.leftShoulder ?? '—'}° / R ${angles.rightShoulder ?? '—'}°`);
    }
    if (angles.leftElbow !== null || angles.rightElbow !== null) {
      parts.push(`Elbows L ${angles.leftElbow ?? '—'}° / R ${angles.rightElbow ?? '—'}°`);
    }
  }
  if (angles.spineTilt !== null) parts.push(`Trunk tilt ${angles.spineTilt}°`);
  return parts.join(' · ') || 'Pose landmarks captured';
}

function evaluateSingleFrame(record, idx, total, peakIdx, exKey, isUpper) {
  const { timeSec, angles } = record;
  let phaseLabel = 'Movement Transition';
  if (idx === 0) phaseLabel = 'Start / Baseline Stance';
  else if (idx === total - 1) phaseLabel = 'Finish / Return Posture';
  else if (idx === peakIdx) phaseLabel = isUpper ? 'Peak Elevation / Reach' : 'Peak Flexion / Depth';
  else if (idx < peakIdx) phaseLabel = 'Initiation Phase';
  else phaseLabel = 'Controlled Recovery';

  const notes = [];
  const improvements = [];
  let needsAttention = false;
  const faultHints = FAULT_MESSAGES[exKey] || {};

  // Compare left-right movement range when both sides were measured.
  const lrDiff = isUpper
    ? (angles.leftShoulder !== null && angles.rightShoulder !== null ? Math.abs(angles.leftShoulder - angles.rightShoulder) : 0)
    : (angles.leftKnee !== null && angles.rightKnee !== null ? Math.abs(angles.leftKnee - angles.rightKnee) : 0);

  if (!isUpper && angles.leftKnee !== null && angles.rightKnee !== null) {
    const minKn = Math.min(angles.leftKnee, angles.rightKnee);
    notes.push(`Knee angle reached ${minKn}° (L ${angles.leftKnee}° / R ${angles.rightKnee}°).`);
    if (idx === peakIdx && (exKey === 'squat' || exKey === 'forward_lunge' || exKey === 'side_lunge') && minKn > 140) {
      needsAttention = true;
      improvements.push(faultHints.shallow_rom || 'Ease slightly deeper at peak flexion within a comfortable, pain-free range.');
    }
  } else if (isUpper && (angles.leftShoulder !== null || angles.rightShoulder !== null)) {
    const maxSh = Math.max(angles.leftShoulder ?? 0, angles.rightShoulder ?? 0);
    notes.push(`Shoulder elevation measured ${maxSh}° (L ${angles.leftShoulder ?? '—'}° / R ${angles.rightShoulder ?? '—'}°).`);
    if (idx === peakIdx && maxSh < 100 && exKey !== 'elbow_flexion' && exKey !== 'shoulder_rotation') {
      needsAttention = true;
      improvements.push(faultHints.shallow_rom || 'Raise slightly higher toward comfortable overhead or shoulder height.');
    }
  }

  if (lrDiff >= 18 && exKey !== 'forward_lunge' && exKey !== 'side_lunge' && exKey !== 'high_knee_march') {
    needsAttention = true;
    improvements.push(faultHints.asymmetry || `Left/right difference of ${lrDiff}° observed — pace both sides evenly.`);
  }

  if (angles.spineTilt !== null) {
    if (angles.spineTilt > 26 && !['push_up', 'dumbbell_rows', 'situps'].includes(exKey)) {
      needsAttention = true;
      notes.push(`Forward/lateral trunk lean was ${angles.spineTilt}°.`);
      improvements.push(faultHints.excessive_trunk_lean || 'Keep your chest lifted and torso tall over your hips.');
    } else {
      notes.push(`Trunk alignment stayed steady at ${angles.spineTilt}° tilt.`);
    }
  }

  if (isUpper && ['shoulder_abduction', 'shoulder_flexion', 'bilateral_front_raise', 'shoulder_scaption', 'wall_walk'].includes(exKey)) {
    const minEl = Math.min(angles.leftElbow ?? 180, angles.rightElbow ?? 180);
    if (minEl < 135) {
      needsAttention = true;
      improvements.push(faultHints.elbow_error || `Elbow bent to ${minEl}° — lengthen your arm with just a soft micro-bend.`);
    }
  }

  if (!improvements.length) {
    improvements.push('Balanced alignment and controlled range in this phase — maintain this smooth, unhurried pace.');
  }

  return {
    timeSec: Number(timeSec.toFixed(1)),
    phaseLabel,
    imageDataUrl: record.imageDataUrl,
    angles,
    anglesSummary: formatAnglesSummary(angles, isUpper),
    motionDetails: notes.join(' '),
    improvementGuidance: improvements.join(' '),
    status: needsAttention ? 'improve' : 'good'
  };
}

/**
 * Pick up to `maxFrames` representative keyframe snapshots (always including start,
 * peak biomechanical excursion, and end) and produce per-motion details & guidance.
 */
export function selectAndDescribeMotionKeyframes(snapshots, exKey, maxFrames = 6) {
  const valid = (snapshots || []).filter((s) => s && s.imageDataUrl);
  if (!valid.length) return [];

  const isUpper = [
    'wall_walk', 'shoulder_abduction', 'shoulder_flexion', 'bilateral_front_raise',
    'shoulder_scaption', 'elbow_flexion', 'arm_vw', 'shoulder_extension',
    'shoulder_rotation', 'shoulder_press', 'tricep_extensions', 'dumbbell_rows'
  ].includes(exKey);

  // Find peak excursion frame index
  let peakIdx = Math.floor(valid.length / 2);
  let bestScore = -Infinity;
  valid.forEach((rec, i) => {
    const a = rec.angles || {};
    const score = isUpper
      ? Math.max(a.leftShoulder ?? 0, a.rightShoulder ?? 0)
      : 180 - Math.min(a.leftKnee ?? 180, a.rightKnee ?? 180);
    if (score > bestScore) {
      bestScore = score;
      peakIdx = i;
    }
  });

  const chosenIndices = new Set([0, peakIdx, valid.length - 1]);
  const targetCount = Math.min(maxFrames, valid.length);
  for (let k = 1; k < targetCount - 1 && chosenIndices.size < targetCount; k++) {
    const idx = Math.round((k * (valid.length - 1)) / (targetCount - 1));
    chosenIndices.add(idx);
  }
  const sortedIdx = [...chosenIndices].sort((a, b) => a - b);
  const peakInChosen = sortedIdx.indexOf(peakIdx);

  return sortedIdx.map((origIdx, pos) =>
    evaluateSingleFrame(valid[origIdx], pos, sortedIdx.length, peakInChosen, exKey, isUpper)
  );
}

/**
 * Build prioritized overall improvement guidance combining ONNX cues, metrics, and keyframes.
 */
export function buildImprovementPlan(pred, metrics, onnxAssessment, keyframes = []) {
  const exKey = onnxAssessment?.exercise || pred.label;
  const catalog = EXERCISE_CATALOG[exKey];
  const faultMsgs = FAULT_MESSAGES[exKey] || {};
  const plan = [];

  if (onnxAssessment?.cues?.length) {
    for (const cue of onnxAssessment.cues) {
      plan.push({
        area: 'AI Form Coach (RehabFormNet)',
        priority: onnxAssessment.needsCorrection ? 'Focus' : 'Tip',
        finding: `Form score ${onnxAssessment.formScore}% detected on ${onnxAssessment.label}.`,
        guidance: cue
      });
    }
  }

  if (Number.isFinite(metrics.symmetry) && metrics.symmetry < 85) {
    plan.push({
      area: 'Left-right movement range',
      priority: 'Focus',
      finding: `Left vs. right movement-range score was ${metrics.symmetry}% (reference: 85%).`,
      guidance: faultMsgs.asymmetry || 'Slow down your repetitions and match range of motion evenly across both left and right sides.'
    });
  } else if (Number.isFinite(metrics.symmetry)) {
    plan.push({
      area: 'Left-right movement range',
      priority: 'Good',
      finding: `Left vs. right movement-range score was ${metrics.symmetry}%.`,
      guidance: 'Your measured left and right movement ranges were similar in this clip.'
    });
  }

  if (typeof metrics.smoothness === 'number' && metrics.smoothness < 72) {
    plan.push({
      area: 'Movement Control & Tempo',
      priority: 'Focus',
      finding: `Kinematic smoothness score was ${metrics.smoothness} / 100.`,
      guidance: faultMsgs.tempo_instability || 'Use a steady 2-second lowering and 2-second return cadence to reduce sudden acceleration spikes.'
    });
  } else if (typeof metrics.smoothness === 'number') {
    plan.push({
      area: 'Movement Control & Tempo',
      priority: 'Good',
      finding: `Smoothness score reached ${metrics.smoothness} / 100.`,
      guidance: 'Motion transitions were steady and well controlled.'
    });
  }

  if (Number.isFinite(metrics.measurementCoverage) && metrics.measurementCoverage < 50) {
    plan.push({
      area: 'Pose visibility',
      priority: 'Focus',
      finding: `Only ${metrics.measurementCoverage}% of frames had reliable landmarks for the primary movement measure.`,
      guidance: 'Step back, improve lighting, and keep the joints used for this movement visible throughout the clip. Metrics may be incomplete.'
    });
  }

  if (Number.isFinite(metrics.primaryRom) && metrics.measurementCoverage >= 50 && metrics.primaryRom < 45 && exKey !== 'single_leg_balance') {
    plan.push({
      area: 'Range of Motion (ROM)',
      priority: 'Tip',
      finding: `Primary joint ROM measured ${metrics.primaryRom}° across ${metrics.reps ?? '—'} measured rep(s).`,
      guidance: faultMsgs.shallow_rom || 'Gradually explore a slightly wider range only if it stays completely comfortable and pain-free.'
    });
  }

  const flaggedFrames = keyframes.filter((f) => f.status === 'improve');
  if (flaggedFrames.length) {
    plan.push({
      area: 'Posture & Frame Alignment',
      priority: 'Tip',
      finding: `${flaggedFrames.length} of ${keyframes.length} captured motion phases flagged posture adjustments.`,
      guidance: flaggedFrames[0].improvementGuidance
    });
  }

  if (catalog?.cue && !catalog.isRest) {
    plan.push({
      area: 'Core Technique Cue',
      priority: 'Reference',
      finding: catalog.label,
      guidance: catalog.cue
    });
  }

  return plan;
}

export function blobToDataUrl(blob) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result);
    reader.onerror = () => reject(reader.error || new Error('Could not encode video.'));
    reader.readAsDataURL(blob);
  });
}

/**
 * Generate a complete, self-contained HTML report with all metrics, improvement plan,
 * captured motion keyframe pictures, and optional embedded video playback.
 */
export function buildFullHtmlReport(reportData, { videoDataUrl = null, videoMimeType = 'video/webm' } = {}) {
  const {
    pred,
    metrics,
    onnxAssessment = null,
    keyframes = [],
    improvementPlan = [],
    sourceLabel,
    generatedAt
  } = reportData;

  const esc = (s) => String(s ?? '').replace(/[&<>"']/g, (c) => ({
    '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'
  }[c]));
  const symmetryLabel = Number.isFinite(metrics.symmetry) ? `${Math.round(metrics.symmetry)}%` : '—';
  const modelScoreLabel = Number.isFinite(pred.confidence) ? `${Math.round(pred.confidence * 100)}% model score` : '—';
  const coverageLabel = Number.isFinite(metrics.measurementCoverage) ? `${metrics.measurementCoverage}%` : '—';
  const degreesLabel = (value) => Number.isFinite(value) ? `${Math.round(value)}°` : '—';
  const scoreLabel = (value) => Number.isFinite(value) ? `${Math.round(value)} / 100` : '—';
  const controlLabel = onnxAssessment?.isRest
    ? 'Movement State'
    : onnxAssessment
      ? 'AI Form Score'
      : 'Movement Control Estimate';
  const controlScore = onnxAssessment?.isRest
    ? 'At rest'
    : onnxAssessment
      ? `${onnxAssessment.formScore}% (${esc(onnxAssessment.label)})`
      : scoreLabel(metrics.smoothness);

  const probRows = Object.entries(pred.probabilities || {})
    .sort((a, b) => b[1] - a[1])
    .map(([cls, p]) => {
      const pct = Math.round(p * 100);
      return `<tr><td>${esc(cls.replace(/_/g, ' '))}</td><td><div class="bar"><span style="width:${pct}%"></span></div></td><td><strong>${pct}%</strong></td></tr>`;
    })
    .join('');

  const improvementCards = improvementPlan.map((item) => `
    <div class="guide-card ${item.priority === 'Focus' ? 'warn' : item.priority === 'Good' ? 'ok' : ''}">
      <div class="guide-top"><strong>${esc(item.area)}</strong><span class="pill">${esc(item.priority)}</span></div>
      <p class="finding">${esc(item.finding)}</p>
      <p class="advice">${esc(item.guidance)}</p>
    </div>
  `).join('');

  const frameCards = keyframes.map((frame, i) => `
    <article class="frame-card">
      <div class="frame-img-wrap">
        <img src="${frame.imageDataUrl}" alt="Motion frame ${i + 1} at ${frame.timeSec}s" />
        <span class="frame-badge ${frame.status === 'improve' ? 'warn' : 'ok'}">${frame.status === 'improve' ? 'Adjustment Tip' : 'Steady Form'}</span>
      </div>
      <div class="frame-body">
        <div class="frame-head"><strong>#${i + 1} · ${esc(frame.phaseLabel)}</strong><span>${frame.timeSec}s</span></div>
        <p class="angles">${esc(frame.anglesSummary)}</p>
        <p class="details">${esc(frame.motionDetails)}</p>
        <p class="improve"><strong>Improvement guidance:</strong> ${esc(frame.improvementGuidance)}</p>
      </div>
    </article>
  `).join('');

  const videoBlock = videoDataUrl
    ? `<section class="section"><h2>Recorded Session Video</h2><video controls playsinline src="${videoDataUrl}" type="${esc(videoMimeType)}" style="width:100%;max-height:420px;border-radius:14px;background:#122923"></video></section>`
    : '';

  return `<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width,initial-scale=1">
  <title>Joints and Giggles — Full Kinematic &amp; Motion Report</title>
  <style>
    body{font-family:system-ui,-apple-system,Segoe UI,sans-serif;max-width:980px;margin:32px auto;padding:0 18px;color:#183832;background:#f7f8f4;line-height:1.55}
    .header{background:linear-gradient(135deg,#215847,#367965);color:#fff;padding:24px 26px;border-radius:18px;margin-bottom:22px}
    .header h1{margin:0 0 6px;font-size:24px}
    .meta{opacity:.9;font-size:13px;margin:0}
    .section{background:#fff;border:1px solid #e4eae0;border-radius:16px;padding:20px 22px;margin-bottom:18px}
    h2{margin:0 0 14px;font-size:17px;color:#183832}
    .grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:10px}
    .card{background:#f7f9f4;border:1px solid #e6ede1;border-radius:12px;padding:12px}
    .card span{display:block;font-size:11px;color:#62756a}
    .card strong{display:block;font-size:18px;margin-top:4px;color:#215847}
    .guide-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:12px}
    .guide-card{border:1px solid #e4eae0;border-left:4px solid #367965;border-radius:12px;padding:13px 14px;background:#fbfcf9}
    .guide-card.warn{border-left-color:#d69554;background:#fffaf2}
    .guide-card.ok{border-left-color:#5ca26b;background:#f4f9f1}
    .guide-top{display:flex;justify-content:space-between;align-items:center;gap:8px;margin-bottom:6px}
    .pill{font-size:11px;font-weight:700;padding:2px 8px;border-radius:999px;background:#eaf2df;color:#235e4c}
    .finding{margin:0 0 5px;font-size:12px;color:#5a6c63}
    .advice{margin:0;font-size:13px;color:#183832;font-weight:500}
    .frames-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(275px,1fr));gap:14px}
    .frame-card{border:1px solid #e4eae0;border-radius:14px;overflow:hidden;background:#fcfdfb}
    .frame-img-wrap{position:relative;background:#122923}
    .frame-img-wrap img{display:block;width:100%;height:auto}
    .frame-badge{position:absolute;top:8px;right:8px;font-size:11px;font-weight:700;padding:3px 9px;border-radius:999px;background:#eaf4e9;color:#235e4c}
    .frame-badge.warn{background:#fff1de;color:#8a561e}
    .frame-body{padding:12px 14px}
    .frame-head{display:flex;justify-content:space-between;align-items:center;font-size:13px;margin-bottom:6px}
    .frame-head span{color:#66786e;font-weight:600}
    .angles{margin:0 0 6px;font-size:11px;font-weight:600;color:#367965}
    .details{margin:0 0 6px;font-size:12px;color:#4f6158}
    .improve{margin:0;font-size:12px;color:#183832;background:#f3f7ef;padding:8px 10px;border-radius:8px}
    table{width:100%;border-collapse:collapse}
    td,th{text-align:left;padding:8px 10px;border-bottom:1px solid #e7ece4;font-size:13px}
    .bar{height:8px;border-radius:99px;background:#eef2ea;overflow:hidden;min-width:120px}
    .bar span{display:block;height:100%;background:#367965;border-radius:99px}
    .foot{text-align:center;font-size:12px;color:#6c7c73;margin-top:16px}
  </style>
</head>
<body>
  <header class="header">
    <h1>Joints and Giggles — Biomechanical &amp; Motion Report</h1>
    <p class="meta">Source: ${esc(sourceLabel)} · Generated: ${esc(new Date(generatedAt).toLocaleString())}</p>
  </header>

  <section class="section">
    <h2>Biomechanical Summary</h2>
    <div class="grid">
      <div class="card"><span>Detected Exercise</span><strong>${esc(pred.displayName)} (${modelScoreLabel})</strong></div>
      <div class="card"><span>${controlLabel}</span><strong>${controlScore}</strong></div>
      <div class="card"><span>Repetitions</span><strong>${metrics.reps ?? '—'}</strong></div>
      <div class="card"><span>Primary ROM estimate</span><strong>${degreesLabel(metrics.primaryRom)}</strong></div>
      <div class="card"><span>Left-right movement-range score</span><strong>${symmetryLabel}</strong></div>
      <div class="card"><span>Reliable pose frames</span><strong>${coverageLabel}</strong></div>
      <div class="card"><span>Smoothness estimate</span><strong>${scoreLabel(metrics.smoothness)}</strong></div>
      <div class="card"><span>Knee ROM estimate</span><strong>${degreesLabel(metrics.kneeRom)}</strong></div>
      <div class="card"><span>Hip ROM estimate</span><strong>${degreesLabel(metrics.hipRom)}</strong></div>
      <div class="card"><span>Shoulder ROM estimate</span><strong>${degreesLabel(metrics.shoulderRom)}</strong></div>
      <div class="card"><span>Session Duration</span><strong>${metrics.durationSec}s</strong></div>
    </div>
    <p>Angles and ranges are 2D camera estimates affected by pose visibility and camera view. Model scores are not calibrated probabilities.</p>
  </section>

  ${videoBlock}

  <section class="section">
    <h2>Improvements &amp; Technique Guidance</h2>
    <div class="guide-grid">${improvementCards}</div>
  </section>

  <section class="section">
    <h2>Motion-by-Motion Snapshots (${keyframes.length} Keyframes)</h2>
    <div class="frames-grid">${frameCards || '<p>No keyframe snapshots captured for this session.</p>'}</div>
  </section>

  <section class="section">
    <h2>Exercise model scores</h2>
    <p>These percentages are raw model scores or forest vote shares, not calibrated probabilities.</p>
    <table><thead><tr><th>Exercise</th><th>Score</th><th>Model score</th></tr></thead><tbody>${probRows}</tbody></table>
  </section>

  <p class="foot">Joints and Giggles · Generated locally on your device from MediaPipe 3D/2D pose landmarks. Experimental movement guidance, not a medical diagnosis.</p>
</body>
</html>`;
}
