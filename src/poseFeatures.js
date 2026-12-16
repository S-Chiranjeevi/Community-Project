/**
 * Canonical 3D pose feature extractor and biomechanical analyzer.
 * Matches ml/features.py 1-to-1 so ONNX inference in the browser has zero train-serve skew.
 *
 * Canonical 16 joints (+X = Person's Left, +Y = Up, +Z = Forward toward camera):
 *   0: pelvis, 1: spine, 2: neck, 3: head,
 *   4: l_shoulder, 5: l_elbow, 6: l_wrist,
 *   7: r_shoulder, 8: r_elbow, 9: r_wrist,
 *  10: l_hip, 11: l_knee, 12: l_ankle,
 *  13: r_hip, 14: r_knee, 15: r_ankle
 */

export const SEQ_LEN = 60;
export const NUM_FEATURES = 122;

const clamp = (v, lo, hi) => (v < lo ? lo : v > hi ? hi : v);

function median(arr) {
  if (!arr.length) return 0;
  const s = Float64Array.from(arr).sort();
  const mid = s.length >> 1;
  return s.length & 1 ? s[mid] : 0.5 * (s[mid - 1] + s[mid]);
}

function ptp(arr) {
  let mn = Infinity;
  let mx = -Infinity;
  for (let i = 0; i < arr.length; i++) {
    if (arr[i] < mn) mn = arr[i];
    if (arr[i] > mx) mx = arr[i];
  }
  return mx - mn;
}

function dist3(a, b) {
  return Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
}

function angle3d(a, b, c) {
  const v1x = a[0] - b[0], v1y = a[1] - b[1], v1z = a[2] - b[2];
  const v2x = c[0] - b[0], v2y = c[1] - b[1], v2z = c[2] - b[2];
  const n1 = Math.hypot(v1x, v1y, v1z) + 1e-6;
  const n2 = Math.hypot(v2x, v2y, v2z) + 1e-6;
  const dot = (v1x * v2x + v1y * v2y + v1z * v2z) / (n1 * n2);
  return (Math.acos(clamp(dot, -1, 1)) * 180) / Math.PI;
}

/**
 * Convert a single MediaPipe Pose worldLandmarks (33 points) + image visibility landmarks
 * into 16 canonical 3D joints (+X=Left, +Y=Up, +Z=Forward).
 * Returns null if upper body is not sufficiently visible.
 */
export function mediapipeToCanon16(worldLandmarks, imageLandmarks = null) {
  if (!Array.isArray(worldLandmarks) || worldLandmarks.length < 29) return null;
  const vis = (idx) => {
    const src = imageLandmarks?.[idx] || worldLandmarks[idx];
    return src?.visibility ?? 1.0;
  };
  // Require shoulders & hips (or at least shoulders if seated very close)
  if (vis(11) < 0.35 || vis(12) < 0.35) return null;

  const mp = (idx) => {
    const p = worldLandmarks[idx];
    return [p.x, -p.y, -p.z];
  };

  const lSh = mp(11), rSh = mp(12);
  const lEl = vis(13) > 0.25 ? mp(13) : [lSh[0] + 0.05, lSh[1] - 0.25, lSh[2]];
  const rEl = vis(14) > 0.25 ? mp(14) : [rSh[0] - 0.05, rSh[1] - 0.25, rSh[2]];
  const lWr = vis(15) > 0.25 ? mp(15) : [lEl[0] + 0.02, lEl[1] - 0.22, lEl[2]];
  const rWr = vis(16) > 0.25 ? mp(16) : [rEl[0] - 0.02, rEl[1] - 0.22, rEl[2]];

  const neck = [
    0.5 * (lSh[0] + rSh[0]),
    0.5 * (lSh[1] + rSh[1]),
    0.5 * (lSh[2] + rSh[2]),
  ];

  // Head center: ears (7,8) if visible, else nose (0)
  let head;
  if (vis(7) > 0.3 && vis(8) > 0.3) {
    const le = mp(7), re = mp(8);
    head = [0.5 * (le[0] + re[0]), 0.5 * (le[1] + re[1]), 0.5 * (le[2] + re[2])];
  } else if (vis(0) > 0.3) {
    head = mp(0);
  } else {
    head = [neck[0], neck[1] + 0.16, neck[2]];
  }

  // Hips (23, 24)
  const hipsVisible = vis(23) > 0.3 && vis(24) > 0.3;
  const shW = Math.max(0.22, dist3(lSh, rSh));
  const estTorso = shW * 1.45;
  const lHp = hipsVisible ? mp(23) : [neck[0] + 0.25 * shW, neck[1] - estTorso, neck[2]];
  const rHp = hipsVisible ? mp(24) : [neck[0] - 0.25 * shW, neck[1] - estTorso, neck[2]];
  const pelvis = [
    0.5 * (lHp[0] + rHp[0]),
    0.5 * (lHp[1] + rHp[1]),
    0.5 * (lHp[2] + rHp[2]),
  ];
  const spine = [
    0.5 * (pelvis[0] + neck[0]),
    0.5 * (pelvis[1] + neck[1]),
    0.5 * (pelvis[2] + neck[2]),
  ];
  const torsoLen = Math.max(0.15, dist3(neck, pelvis));

  // Knees (25, 26) & Ankles (27, 28): fall back to neutral standing anchors if occluded (e.g. seated desk view)
  const lLegVis = vis(25) > 0.35 && vis(27) > 0.35;
  const rLegVis = vis(26) > 0.35 && vis(28) > 0.35;
  const lKn = lLegVis ? mp(25) : [pelvis[0] + 0.20 * torsoLen, pelvis[1] - 0.85 * torsoLen, pelvis[2]];
  const lAn = lLegVis ? mp(27) : [pelvis[0] + 0.20 * torsoLen, pelvis[1] - 1.65 * torsoLen, pelvis[2]];
  const rKn = rLegVis ? mp(26) : [pelvis[0] - 0.20 * torsoLen, pelvis[1] - 0.85 * torsoLen, pelvis[2]];
  const rAn = rLegVis ? mp(28) : [pelvis[0] - 0.20 * torsoLen, pelvis[1] - 1.65 * torsoLen, pelvis[2]];

  return [
    pelvis, spine, neck, head,
    lSh, lEl, lWr, rSh, rEl, rWr,
    lHp, lKn, lAn, rHp, rKn, rAn,
  ];
}

/**
 * Linearly resample a variable-length canonical 16-joint sequence to SEQ_LEN (60) frames.
 */
export function resampleCanonSequence(frames, targetLen = SEQ_LEN) {
  const n = frames.length;
  const out = new Array(targetLen);
  for (let i = 0; i < targetLen; i++) {
    const pos = n > 1 ? (i * (n - 1)) / (targetLen - 1) : 0;
    const lo = Math.floor(pos);
    const hi = Math.min(lo + 1, n - 1);
    const a = pos - lo;
    const frame = new Array(16);
    for (let j = 0; j < 16; j++) {
      frame[j] = [
        frames[lo][j][0] * (1 - a) + frames[hi][j][0] * a,
        frames[lo][j][1] * (1 - a) + frames[hi][j][1] * a,
        frames[lo][j][2] * (1 - a) + frames[hi][j][2] * a,
      ];
    }
    out[i] = frame;
  }
  return out;
}

export function alignAndNormalize(seq) {
  const T = seq.length;
  const torsos = new Array(T);
  let sumUx = 0, sumUz = 0;
  for (let t = 0; t < T; t++) {
    torsos[t] = dist3(seq[t][2], seq[t][0]);
    sumUx += seq[t][4][0] - seq[t][7][0];
    sumUz += seq[t][4][2] - seq[t][7][2];
  }
  const scale = Math.max(median(torsos), 1e-4);
  const meanUx = sumUx / T, meanUz = sumUz / T;
  const shNorm = Math.hypot(meanUx, meanUz);
  const ux = shNorm > 1e-4 ? meanUx / Math.max(shNorm, 1e-6) : 1.0;
  const uz = shNorm > 1e-4 ? meanUz / Math.max(shNorm, 1e-6) : 0.0;

  const initY = [];
  for (let t = 0; t < Math.min(5, T); t++) initY.push(seq[t][0][1]);
  const pelY0 = median(initY);

  const rel = new Array(T);
  const pelDy = new Float32Array(T);
  for (let t = 0; t < T; t++) {
    const p0 = seq[t][0];
    pelDy[t] = (p0[1] - pelY0) / scale;
    const joints = new Array(16);
    for (let j = 0; j < 16; j++) {
      const dx = (seq[t][j][0] - p0[0]) / scale;
      const dy = (seq[t][j][1] - p0[1]) / scale;
      const dz = (seq[t][j][2] - p0[2]) / scale;
      joints[j] = [
        dx * ux + dz * uz,
        dy,
        -dx * uz + dz * ux,
      ];
    }
    rel[t] = joints;
  }
  return { rel, pelDy, scale };
}

/**
 * Compute flat Float32Array of shape [SEQ_LEN * NUM_FEATURES] matching compute_sequence_features().
 */
export function computeSequenceFeatures(frames) {
  const seq = frames.length === SEQ_LEN ? frames : resampleCanonSequence(frames, SEQ_LEN);
  const { rel, pelDy } = alignAndNormalize(seq);
  const T = SEQ_LEN;
  const staticArr = new Float32Array(T * 61);
  const out = new Float32Array(T * NUM_FEATURES);

  for (let t = 0; t < T; t++) {
    const r = rel[t];
    const base = t * 61;
    // 15 joints * 3 = 45 (joints 1..15)
    let idx = base;
    for (let j = 1; j < 16; j++) {
      staticArr[idx++] = r[j][0];
      staticArr[idx++] = r[j][1];
      staticArr[idx++] = r[j][2];
    }
    staticArr[idx++] = pelDy[t];

    staticArr[idx++] = angle3d(r[0], r[4], r[5]) / 180.0;
    staticArr[idx++] = angle3d(r[0], r[7], r[8]) / 180.0;
    staticArr[idx++] = angle3d(r[0], r[4], r[6]) / 180.0;
    staticArr[idx++] = angle3d(r[0], r[7], r[9]) / 180.0;
    staticArr[idx++] = angle3d(r[4], r[5], r[6]) / 180.0;
    staticArr[idx++] = angle3d(r[7], r[8], r[9]) / 180.0;
    staticArr[idx++] = angle3d(r[2], r[10], r[11]) / 180.0;
    staticArr[idx++] = angle3d(r[2], r[13], r[14]) / 180.0;
    staticArr[idx++] = angle3d(r[10], r[11], r[12]) / 180.0;
    staticArr[idx++] = angle3d(r[13], r[14], r[15]) / 180.0;

    const spx = r[2][0] - r[0][0], spy = r[2][1] - r[0][1], spz = r[2][2] - r[0][2];
    const spn = Math.hypot(spx, spy, spz) + 1e-6;
    staticArr[idx++] = Math.atan2(spz / spn, spy / spn) / Math.PI;
    staticArr[idx++] = Math.atan2(spx / spn, spy / spn) / Math.PI;

    const shDx = r[4][0] - r[7][0], shDy = r[4][1] - r[7][1], shDz = r[4][2] - r[7][2];
    staticArr[idx++] = Math.atan2(shDy, Math.hypot(shDx, shDz) + 1e-6) / (Math.PI / 2);

    const hpDx = r[10][0] - r[13][0], hpDy = r[10][1] - r[13][1], hpDz = r[10][2] - r[13][2];
    staticArr[idx++] = Math.atan2(hpDy, Math.hypot(hpDx, hpDz) + 1e-6) / (Math.PI / 2);

    const knW = Math.hypot(r[11][0] - r[14][0], r[11][2] - r[14][2]);
    const anW = Math.hypot(r[12][0] - r[15][0], r[12][2] - r[15][2]);
    staticArr[idx++] = knW - anW;
  }

  for (let t = 0; t < T; t++) {
    const dstBase = t * NUM_FEATURES;
    const sBase = t * 61;
    for (let k = 0; k < 61; k++) {
      out[dstBase + k] = staticArr[sBase + k];
      out[dstBase + 61 + k] = t > 0 ? staticArr[sBase + k] - staticArr[(t - 1) * 61 + k] : 0.0;
    }
  }
  return out;
}

/**
 * Compute per-clip biomechanical summary metrics matching compute_biomechanical_metrics().
 */
export function computeBiomechanicalMetrics(frames) {
  const seq = frames.length === SEQ_LEN ? frames : resampleCanonSequence(frames, SEQ_LEN);
  const { rel, pelDy } = alignAndNormalize(seq);
  const T = seq.length;

  const lSh = new Float64Array(T), rSh = new Float64Array(T);
  const lEl = new Float64Array(T), rEl = new Float64Array(T);
  const lHp = new Float64Array(T), rHp = new Float64Array(T);
  const lKn = new Float64Array(T), rKn = new Float64Array(T);
  const spTilt = new Float64Array(T), spFwd = new Float64Array(T), spLat = new Float64Array(T);
  const shTilt = new Float64Array(T), valgus = new Float64Array(T);
  const lWrX = new Float64Array(T), lWrZ = new Float64Array(T);
  const rWrX = new Float64Array(T), rWrZ = new Float64Array(T);
  const lAnX = new Float64Array(T), lAnZ = new Float64Array(T);
  const rAnX = new Float64Array(T), rAnZ = new Float64Array(T);

  for (let t = 0; t < T; t++) {
    const r = rel[t];
    lSh[t] = angle3d(r[0], r[4], r[6]);
    rSh[t] = angle3d(r[0], r[7], r[9]);
    lEl[t] = angle3d(r[4], r[5], r[6]);
    rEl[t] = angle3d(r[7], r[8], r[9]);
    lHp[t] = angle3d(r[2], r[10], r[11]);
    rHp[t] = angle3d(r[2], r[13], r[14]);
    lKn[t] = angle3d(r[10], r[11], r[12]);
    rKn[t] = angle3d(r[13], r[14], r[15]);

    const spx = r[2][0] - r[0][0], spy = r[2][1] - r[0][1], spz = r[2][2] - r[0][2];
    const spn = Math.hypot(spx, spy, spz) + 1e-6;
    spTilt[t] = (Math.acos(clamp(spy / spn, -1, 1)) * 180) / Math.PI;
    spFwd[t] = (Math.atan2(spz / spn, spy / spn) * 180) / Math.PI;
    spLat[t] = (Math.atan2(Math.abs(spx / spn), spy / spn) * 180) / Math.PI;
    shTilt[t] = Math.abs((Math.atan2(r[4][1] - r[7][1], Math.hypot(r[4][0] - r[7][0], r[4][2] - r[7][2]) + 1e-6) * 180) / Math.PI);

    valgus[t] = Math.hypot(r[11][0] - r[14][0], r[11][2] - r[14][2]) - Math.hypot(r[12][0] - r[15][0], r[12][2] - r[15][2]);
    lWrX[t] = r[6][0]; lWrZ[t] = r[6][2];
    rWrX[t] = r[9][0]; rWrZ[t] = r[9][2];
    lAnX[t] = r[12][0]; lAnZ[t] = r[12][2];
    rAnX[t] = r[15][0]; rAnZ[t] = r[15][2];
  }

  const lShRom = ptp(lSh), rShRom = ptp(rSh);
  const useLArm = lShRom >= rShRom;
  const actShMax = useLArm ? Math.max(...lSh) : Math.max(...rSh);
  const actShRom = Math.max(lShRom, rShRom);
  const actShElbMin = useLArm ? Math.min(...lEl) : Math.min(...rEl);

  const elMin = Math.min(Math.min(...lEl), Math.min(...rEl));
  const elRom = Math.max(ptp(lEl), ptp(rEl));

  const useLLeg = ptp(lKn) + ptp(lHp) >= ptp(rKn) + ptp(rHp);
  const actKnMin = useLLeg ? Math.min(...lKn) : Math.min(...rKn);
  const knMin = Math.min(Math.min(...lKn), Math.min(...rKn));
  const knRom = Math.max(ptp(lKn), ptp(rKn));
  const hpMin = Math.min(Math.min(...lHp), Math.min(...rHp));
  const hpRom = Math.max(ptp(lHp), ptp(rHp));

  let shAsym = 0, knAsym = 0;
  for (let t = 0; t < T; t++) {
    shAsym += Math.abs(lSh[t] - rSh[t]);
    knAsym += Math.abs(lKn[t] - rKn[t]);
  }
  shAsym /= T;
  knAsym /= T;

  let jerkSum = 0;
  const trackJoints = [6, 9, 12, 15];
  for (let t = 0; t < T - 2; t++) {
    for (const j of trackJoints) {
      const ax = rel[t + 2][j][0] - 2 * rel[t + 1][j][0] + rel[t][j][0];
      const ay = rel[t + 2][j][1] - 2 * rel[t + 1][j][1] + rel[t][j][1];
      const az = rel[t + 2][j][2] - 2 * rel[t + 1][j][2] + rel[t][j][2];
      jerkSum += Math.hypot(ax, ay, az);
    }
  }

  return {
    act_sh_max: actShMax,
    act_sh_rom: actShRom,
    act_sh_elb_min: actShElbMin,
    el_min: elMin,
    el_rom: elRom,
    act_kn_min: actKnMin,
    kn_min: knMin,
    kn_rom: knRom,
    hp_min: hpMin,
    hp_rom: hpRom,
    pel_drop: ptp(pelDy),
    sp_tilt_max: Math.max(...spTilt),
    sp_fwd_max: Math.max(...spFwd),
    sp_lat_max: Math.max(...spLat),
    sh_tilt_max: Math.max(...shTilt),
    valgus_min: Math.min(...valgus),
    wr_sweep: Math.max(ptp(lWrX) + ptp(lWrZ), ptp(rWrX) + ptp(rWrZ)),
    ank_spread: Math.max(ptp(lAnX) + ptp(lAnZ), ptp(rAnX) + ptp(rAnZ)),
    jerk: jerkSum / (Math.max(1, T - 2) * trackJoints.length),
    sh_asym: shAsym,
    kn_asym: knAsym,
    active_side: useLArm ? 'L' : 'R',
    active_leg: useLLeg ? 'L' : 'R',
  };
}
