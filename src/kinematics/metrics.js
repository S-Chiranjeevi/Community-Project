function finite(arr) {
  return arr.filter((v) => Number.isFinite(v));
}

function rom(arr) {
  const v = finite(arr);
  if (v.length < 2) return 0;
  return Math.max(...v) - Math.min(...v);
}

/**
 * Compute bilateral symmetry (0-100%) between left and right ROMs.
 */
export function computeSymmetry(leftSeries, rightSeries) {
  const romL = rom(leftSeries);
  const romR = rom(rightSeries);
  const maxRom = Math.max(romL, romR);
  if (maxRom < 5) return 100;
  return Math.max(0, Math.min(100, (1 - Math.abs(romL - romR) / maxRom) * 100));
}

/**
 * Compute kinematic smoothness (0-100 score based on normalized RMS jerk).
 */
export function computeSmoothness(series, fps = 30) {
  const v = finite(series);
  if (v.length < 5 || fps <= 0) return null;
  const dt = 1 / fps;
  const d1 = [];
  for (let i = 1; i < v.length; i++) d1.push((v[i] - v[i - 1]) / dt);
  const d2 = [];
  for (let i = 1; i < d1.length; i++) d2.push((d1[i] - d1[i - 1]) / dt);
  const d3 = [];
  for (let i = 1; i < d2.length; i++) d3.push((d2[i] - d2[i - 1]) / dt);
  if (!d3.length) return null;

  const rmsJerk = Math.sqrt(d3.reduce((s, x) => s + x * x, 0) / d3.length);
  // Map typical physiotherapy angular jerk (deg/s^3) to a 0-100 smoothness score
  return Math.max(0, Math.min(100, Math.round(100 * Math.exp(-rmsJerk / 5000))));
}

/**
 * Count repetitions from a primary joint angle series using a hysteresis state machine.
 */
export function countReps(series, { downThreshold = 125, upThreshold = 155, invert = false } = {}) {
  let reps = 0;
  let inRep = false;
  for (const val of series) {
    if (!Number.isFinite(val)) continue;
    if (!invert) {
      if (!inRep && val < downThreshold) inRep = true;
      else if (inRep && val > upThreshold) {
        inRep = false;
        reps++;
      }
    } else {
      if (!inRep && val > upThreshold) inRep = true;
      else if (inRep && val < downThreshold) {
        inRep = false;
        reps++;
      }
    }
  }
  return reps;
}

/**
 * Compute full clinical biomechanical summary from a sequence of landmark frames.
 */
export function computeClinicalMetrics(frames, exerciseLabel, fps = 30) {
  const angle3 = (a, b, c) => {
    if (!a || !b || !c) return NaN;
    const v1x = a.x - b.x;
    const v1y = a.y - b.y;
    const v2x = c.x - b.x;
    const v2y = c.y - b.y;
    const n1 = Math.hypot(v1x, v1y);
    const n2 = Math.hypot(v2x, v2y);
    if (n1 < 1e-8 || n2 < 1e-8) return NaN;
    const cos = Math.max(-1, Math.min(1, (v1x * v2x + v1y * v2y) / (n1 * n2)));
    return (Math.acos(cos) * 180) / Math.PI;
  };

  const kneeL = frames.map((lm) => angle3(lm[23], lm[25], lm[27]));
  const kneeR = frames.map((lm) => angle3(lm[24], lm[26], lm[28]));
  const hipL = frames.map((lm) => angle3(lm[11], lm[23], lm[25]));
  const hipR = frames.map((lm) => angle3(lm[12], lm[24], lm[26]));
  const shoulderL = frames.map((lm) => angle3(lm[23], lm[11], lm[13]));
  const shoulderR = frames.map((lm) => angle3(lm[24], lm[12], lm[14]));
  const elbowL = frames.map((lm) => angle3(lm[11], lm[13], lm[15]));
  const elbowR = frames.map((lm) => angle3(lm[12], lm[14], lm[16]));

  const minKnee = kneeL.map((l, i) => {
    const r = kneeR[i];
    if (Number.isFinite(l) && Number.isFinite(r)) return Math.min(l, r);
    return Number.isFinite(l) ? l : r;
  });
  const maxShoulder = shoulderL.map((l, i) => {
    const r = shoulderR[i];
    if (Number.isFinite(l) && Number.isFinite(r)) return Math.max(l, r);
    return Number.isFinite(l) ? l : r;
  });
  const minElbow = elbowL.map((l, i) => {
    const r = elbowR[i];
    if (Number.isFinite(l) && Number.isFinite(r)) return Math.min(l, r);
    return Number.isFinite(l) ? l : r;
  });

  const isElbowEx = ['elbow_flexion', 'tricep_extensions', 'push_up', 'dumbbell_rows', 'arm_vw'].includes(exerciseLabel);
  const isShoulderEx = ['wall_walk', 'shoulder_abduction', 'shoulder_flexion', 'bilateral_front_raise', 'shoulder_scaption', 'shoulder_press', 'shoulder_extension', 'shoulder_rotation', 'shoulder-rolls'].includes(exerciseLabel);

  let reps = 0;
  let primaryRom = Math.max(rom(kneeL), rom(kneeR));
  let symmetry = computeSymmetry(kneeL, kneeR);
  let smoothness = computeSmoothness(minKnee, fps);

  if (isElbowEx) {
    reps = countReps(minElbow, { downThreshold: 110, upThreshold: 150 });
    primaryRom = Math.max(rom(elbowL), rom(elbowR));
    symmetry = computeSymmetry(elbowL, elbowR);
    smoothness = computeSmoothness(minElbow, fps);
  } else if (isShoulderEx) {
    reps = countReps(maxShoulder, { downThreshold: 45, upThreshold: 95, invert: true });
    primaryRom = Math.max(rom(shoulderL), rom(shoulderR));
    symmetry = computeSymmetry(shoulderL, shoulderR);
    smoothness = computeSmoothness(maxShoulder, fps);
  } else if (exerciseLabel === 'single_leg_balance' || exerciseLabel === 'leg_abduction' || exerciseLabel === 'straight_leg_raise') {
    reps = exerciseLabel === 'single_leg_balance' ? 0 : countReps(hipL, { downThreshold: 135, upThreshold: 165 });
    primaryRom = Math.max(rom(hipL), rom(hipR));
    symmetry = computeSymmetry(hipL, hipR);
  } else if (exerciseLabel === 'forward_lunge' || exerciseLabel === 'side_lunge') {
    reps = countReps(minKnee, { downThreshold: 120, upThreshold: 155 });
  } else {
    reps = countReps(minKnee, { downThreshold: 125, upThreshold: 155 });
  }

  return {
    durationSec: Number((frames.length / fps).toFixed(1)),
    reps,
    kneeRom: Math.round(Math.max(rom(kneeL), rom(kneeR))),
    hipRom: Math.round(Math.max(rom(hipL), rom(hipR))),
    shoulderRom: Math.round(Math.max(rom(shoulderL), rom(shoulderR))),
    elbowRom: Math.round(Math.max(rom(elbowL), rom(elbowR))),
    primaryRom: Math.round(primaryRom),
    symmetry: Math.round(symmetry),
    smoothness: smoothness ?? '—'
  };
}
