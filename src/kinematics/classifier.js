import modelData from './exercise_classifier.js';

const LEFT_SHOULDER = 11;
const RIGHT_SHOULDER = 12;
const LEFT_ELBOW = 13;
const RIGHT_ELBOW = 14;
const LEFT_WRIST = 15;
const RIGHT_WRIST = 16;
const LEFT_HIP = 23;
const RIGHT_HIP = 24;
const LEFT_KNEE = 25;
const RIGHT_KNEE = 26;
const LEFT_ANKLE = 27;
const RIGHT_ANKLE = 28;

function isFinitePoint(p) {
  return p && Number.isFinite(p.x) && Number.isFinite(p.y);
}

function angle3(a, b, c) {
  if (!isFinitePoint(a) || !isFinitePoint(b) || !isFinitePoint(c)) return NaN;
  const v1x = a.x - b.x;
  const v1y = a.y - b.y;
  const v2x = c.x - b.x;
  const v2y = c.y - b.y;
  const n1 = Math.hypot(v1x, v1y);
  const n2 = Math.hypot(v2x, v2y);
  if (n1 < 1e-8 || n2 < 1e-8) return NaN;
  const cos = Math.max(-1, Math.min(1, (v1x * v2x + v1y * v2y) / (n1 * n2)));
  return (Math.acos(cos) * 180) / Math.PI;
}

function spineAngle(lm) {
  const ls = lm[LEFT_SHOULDER];
  const rs = lm[RIGHT_SHOULDER];
  const lh = lm[LEFT_HIP];
  const rh = lm[RIGHT_HIP];
  if (!isFinitePoint(ls) || !isFinitePoint(rs) || !isFinitePoint(lh) || !isFinitePoint(rh)) return NaN;
  const sx = (ls.x + rs.x) / 2;
  const sy = (ls.y + rs.y) / 2;
  const hx = (lh.x + rh.x) / 2;
  const hy = (lh.y + rh.y) / 2;
  const dx = sx - hx;
  const dy = sy - hy;
  const norm = Math.hypot(dx, dy);
  if (norm < 1e-8) return NaN;
  const cos = Math.max(-1, Math.min(1, (-dy) / norm));
  return (Math.acos(cos) * 180) / Math.PI;
}

function finiteValues(arr) {
  return arr.filter((v) => Number.isFinite(v));
}

function safeMean(arr) {
  const v = finiteValues(arr);
  if (!v.length) return 0;
  return v.reduce((a, b) => a + b, 0) / v.length;
}

function safeStd(arr) {
  const v = finiteValues(arr);
  if (v.length < 2) return 0;
  const m = v.reduce((a, b) => a + b, 0) / v.length;
  const variance = v.reduce((a, b) => a + (b - m) ** 2, 0) / v.length;
  return Math.sqrt(variance);
}

function safeRom(arr) {
  const v = finiteValues(arr);
  if (v.length < 2) return 0;
  let min = Infinity;
  let max = -Infinity;
  for (const x of v) {
    if (x < min) min = x;
    if (x > max) max = x;
  }
  return max - min;
}

function dominantFreq(arr, fps) {
  const v = finiteValues(arr);
  if (v.length < 10 || fps <= 0) return 0;
  const mean = v.reduce((a, b) => a + b, 0) / v.length;
  const centered = v.map((x) => x - mean);
  const n = centered.length;
  const half = Math.floor(n / 2);
  if (half < 2) return 0;
  let bestIdx = 1;
  let bestMag = -1;
  for (let k = 1; k <= half; k++) {
    let re = 0;
    let im = 0;
    for (let t = 0; t < n; t++) {
      const ang = (2 * Math.PI * k * t) / n;
      re += centered[t] * Math.cos(ang);
      im -= centered[t] * Math.sin(ang);
    }
    const mag = Math.hypot(re, im);
    if (mag > bestMag) {
      bestMag = mag;
      bestIdx = k;
    }
  }
  return (bestIdx * fps) / n;
}

function correlation(a, b) {
  const pairs = [];
  for (let i = 0; i < Math.min(a.length, b.length); i++) {
    if (Number.isFinite(a[i]) && Number.isFinite(b[i])) pairs.push([a[i], b[i]]);
  }
  if (pairs.length < 10) return 0;
  const ma = pairs.reduce((s, p) => s + p[0], 0) / pairs.length;
  const mb = pairs.reduce((s, p) => s + p[1], 0) / pairs.length;
  let num = 0;
  let da = 0;
  let db = 0;
  for (const [x, y] of pairs) {
    const dx = x - ma;
    const dy = y - mb;
    num += dx * dy;
    da += dx * dx;
    db += dy * dy;
  }
  const denom = Math.sqrt(da * db);
  return denom > 1e-8 ? num / denom : 0;
}

function fminSeries(a, b) {
  return a.map((l, i) => {
    const r = b[i];
    if (Number.isFinite(l) && Number.isFinite(r)) return Math.min(l, r);
    return Number.isFinite(l) ? l : r;
  });
}

/**
 * Extract the 30-dimensional spatio-temporal feature vector from a sequence of
 * MediaPipe 33-landmark frames for the exported four-class browser forest.
 */
export function extractKinematicFeatures(frames, fps = 30) {
  const T = frames.length;
  if (!T) return new Array(30).fill(0);

  const kneeL = [];
  const kneeR = [];
  const hipL = [];
  const hipR = [];
  const spine = [];
  const shoulderL = [];
  const shoulderR = [];
  const hipCenterX = [];
  const hipCenterY = [];
  const wristHeightL = [];
  const wristHeightR = [];
  const lwAbove = [];
  const rwAbove = [];

  for (const lm of frames) {
    kneeL.push(angle3(lm[LEFT_HIP], lm[LEFT_KNEE], lm[LEFT_ANKLE]));
    kneeR.push(angle3(lm[RIGHT_HIP], lm[RIGHT_KNEE], lm[RIGHT_ANKLE]));
    hipL.push(angle3(lm[LEFT_SHOULDER], lm[LEFT_HIP], lm[LEFT_KNEE]));
    hipR.push(angle3(lm[RIGHT_SHOULDER], lm[RIGHT_HIP], lm[RIGHT_KNEE]));
    spine.push(spineAngle(lm));
    shoulderL.push(angle3(lm[LEFT_HIP], lm[LEFT_SHOULDER], lm[LEFT_ELBOW]));
    shoulderR.push(angle3(lm[RIGHT_HIP], lm[RIGHT_SHOULDER], lm[RIGHT_ELBOW]));

    const lh = lm[LEFT_HIP];
    const rh = lm[RIGHT_HIP];
    if (isFinitePoint(lh) && isFinitePoint(rh)) {
      hipCenterX.push((lh.x + rh.x) / 2);
      hipCenterY.push((lh.y + rh.y) / 2);
    }

    const lw = lm[LEFT_WRIST];
    const rw = lm[RIGHT_WRIST];
    const ls = lm[LEFT_SHOULDER];
    const rs = lm[RIGHT_SHOULDER];
    if (isFinitePoint(lw)) wristHeightL.push(1.0 - lw.y);
    if (isFinitePoint(rw)) wristHeightR.push(1.0 - rw.y);
    if (isFinitePoint(lw) && isFinitePoint(ls)) lwAbove.push(lw.y < ls.y ? 1 : 0);
    if (isFinitePoint(rw) && isFinitePoint(rs)) rwAbove.push(rw.y < rs.y ? 1 : 0);
  }

  const minKnee = fminSeries(kneeL, kneeR);
  const minHip = fminSeries(hipL, hipR);

  const bestShoulder = safeRom(shoulderL) >= safeRom(shoulderR) ? shoulderL : shoulderR;
  const kneeMotion = safeStd(minKnee);
  const hipMotion = safeStd(minHip);
  const kneeHipRatio = kneeMotion / (hipMotion + 1e-6);

  const armRaisedRatio = (() => {
    const vals = [];
    if (lwAbove.length) vals.push(safeMean(lwAbove));
    if (rwAbove.length) vals.push(safeMean(rwAbove));
    return vals.length ? safeMean(vals) : 0;
  })();

  const hipSwayX = safeStd(hipCenterX);
  const hipSwayY = safeStd(hipCenterY);
  const meanWristL = safeMean(wristHeightL);
  const meanWristR = safeMean(wristHeightR);

  const feat = [
    safeMean(kneeL),
    safeMean(kneeR),
    safeStd(kneeL),
    safeStd(kneeR),
    safeMean(hipL),
    safeMean(hipR),
    safeStd(hipL),
    safeStd(hipR),
    safeMean(spine),
    safeStd(spine),
    hipSwayX,
    hipSwayY,
    meanWristL,
    meanWristR,
    safeMean(bestShoulder),
    safeStd(bestShoulder),
    safeRom(kneeL),
    safeRom(kneeR),
    safeRom(hipL),
    safeRom(hipR),
    safeRom(spine),
    dominantFreq(minKnee, fps),
    safeRom(minKnee),
    Math.abs(meanWristL - meanWristR),
    correlation(kneeL, kneeR),
    hipSwayY,
    armRaisedRatio,
    safeMean(spine),
    kneeHipRatio,
    fps > 0 ? T / fps : 0
  ];

  return feat.map((v) => (Number.isFinite(v) ? v : 0));
}

function predictTree(tree, features) {
  let node = 0;
  while (tree.children_left[node] !== -1) {
    const featIdx = tree.feature[node];
    const thresh = tree.threshold[node];
    node = features[featIdx] <= thresh ? tree.children_left[node] : tree.children_right[node];
  }
  return tree.value[node];
}

/**
 * Run the exported Random Forest classifier on a 30-dim feature vector.
 */
export function classifyExercise(features) {
  const nClasses = modelData.classes.length;
  const probs = new Array(nClasses).fill(0);

  for (const tree of modelData.trees) {
    const counts = predictTree(tree, features);
    const total = counts.reduce((a, b) => a + b, 0) || 1;
    for (let c = 0; c < nClasses; c++) {
      probs[c] += counts[c] / total;
    }
  }

  for (let c = 0; c < nClasses; c++) {
    probs[c] /= modelData.trees.length;
  }

  let bestIdx = 0;
  for (let c = 1; c < nClasses; c++) {
    if (probs[c] > probs[bestIdx]) bestIdx = c;
  }

  const label = modelData.classes[bestIdx];
  return {
    label,
    displayName: modelData.label_to_display[label] || label,
    confidence: probs[bestIdx],
    probabilities: Object.fromEntries(modelData.classes.map((cls, i) => [cls, probs[i]]))
  };
}

/** Return the score for the class actually shown in the UI, if this model supports it. */
export function scoreForExercise(probabilities, label) {
  const score = probabilities?.[label];
  return Number.isFinite(score) && score >= 0 && score <= 1 ? score : null;
}
