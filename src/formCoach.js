/**
 * Deep Learning + Biomechanical Form Coach.
 * Combines RehabFormNet ONNX predictions (exercise recognition, form score, multi-fault logits)
 * with per-exercise reference kinematic bounds from form_reference.json to produce
 * specific, joint-level corrective feedback and skeleton highlights.
 */

export const FAULT_NAMES = [
  'shallow_rom',
  'excessive_trunk_lean',
  'elbow_error',
  'knee_error',
  'asymmetry',
  'tempo_instability',
];

export const EXERCISE_CATALOG = {
  squat: {
    id: 'squat',
    label: 'Bodyweight Squat',
    region: 'knee',
    regions: ['knee', 'hip', 'back'],
    cue: 'Stand with feet shoulder-width apart, sit hips back and down, keep chest lifted.',
    romMetric: 'pel_drop',
    romLabel: 'Squat depth',
  },
  forward_lunge: {
    id: 'forward_lunge',
    label: 'Forward Lunge',
    region: 'knee',
    regions: ['knee', 'hip'],
    cue: 'Step forward smoothly, lower back knee with tall torso, front knee over ankle.',
    romMetric: 'pel_drop',
    romLabel: 'Lunge depth',
  },
  side_lunge: {
    id: 'side_lunge',
    label: 'Side Lunge',
    region: 'hip',
    regions: ['knee', 'hip'],
    cue: 'Step wide to the side, bend stepping knee over foot, keep chest upright.',
    romMetric: 'pel_drop',
    romLabel: 'Lunge depth',
  },
  push_up: {
    id: 'push_up',
    label: 'Push-up (Wall, Table, or Floor)',
    region: 'elbow',
    regions: ['shoulder', 'elbow', 'wrist', 'back'],
    cue: 'Keep a straight line from shoulders to ankles and lower your chest smoothly with control.',
    romMetric: 'el_rom',
    romLabel: 'Elbow travel',
  },
  shoulder_abduction: {
    id: 'shoulder_abduction',
    label: 'Lateral Arm Raise (One or Both Arms)',
    region: 'shoulder',
    regions: ['shoulder'],
    cue: 'Raise your arm(s) out to the side with a mostly straight elbow and level shoulders.',
    romMetric: 'act_sh_rom',
    romLabel: 'Arm raise arc',
  },
  shoulder_flexion: {
    id: 'shoulder_flexion',
    label: 'Front Arm Raise (Unilateral)',
    region: 'shoulder',
    regions: ['shoulder'],
    cue: 'Raise one arm straight in front through a comfortable range without leaning back.',
    romMetric: 'act_sh_rom',
    romLabel: 'Front raise arc',
  },
  bilateral_front_raise: {
    id: 'bilateral_front_raise',
    label: 'Two-Arm Front Raise',
    region: 'shoulder',
    regions: ['shoulder'],
    cue: 'Lift both arms evenly in front together while keeping your torso tall.',
    romMetric: 'act_sh_rom',
    romLabel: 'Arm raise arc',
  },
  shoulder_scaption: {
    id: 'shoulder_scaption',
    label: 'Shoulder Scaption Raise',
    region: 'shoulder',
    regions: ['shoulder'],
    cue: 'Raise your arm slightly angled forward (~30°) with shoulders relaxed.',
    romMetric: 'act_sh_rom',
    romLabel: 'Scaption arc',
  },
  elbow_flexion: {
    id: 'elbow_flexion',
    label: 'Bicep Curl (One or Both Arms)',
    region: 'elbow',
    regions: ['elbow'],
    cue: 'Keep upper arm(s) steady at your sides and curl smoothly through your elbow(s).',
    romMetric: 'el_rom',
    romLabel: 'Elbow curl arc',
  },
  shoulder_press: {
    id: 'shoulder_press',
    label: 'Overhead Shoulder Press',
    region: 'shoulder',
    regions: ['shoulder', 'elbow'],
    cue: 'Press evenly overhead from shoulder height while keeping your ribs and lower back steady.',
    romMetric: 'act_sh_rom',
    romLabel: 'Overhead press arc',
  },
  tricep_extensions: {
    id: 'tricep_extensions',
    label: 'Overhead Tricep Extension',
    region: 'elbow',
    regions: ['elbow', 'shoulder'],
    cue: 'Keep upper arms steady beside your head and extend forearms smoothly upward.',
    romMetric: 'el_rom',
    romLabel: 'Tricep extension arc',
  },
  dumbbell_rows: {
    id: 'dumbbell_rows',
    label: 'Bent-Over Row',
    region: 'back',
    regions: ['back', 'shoulder', 'elbow'],
    cue: 'Hinge gently at the hips with a flat back and pull elbows evenly back beside your ribs.',
    romMetric: 'el_rom',
    romLabel: 'Row pull range',
  },
  situps: {
    id: 'situps',
    label: 'Sit-up / Core Crunch',
    region: 'back',
    regions: ['back', 'hip'],
    cue: 'Keep knees bent and feet planted as you curl your upper torso smoothly up and down.',
    romMetric: 'hp_rom',
    romLabel: 'Torso flexion arc',
  },
  jumping_jacks: {
    id: 'jumping_jacks',
    label: 'Jumping Jacks',
    region: 'whole-body',
    regions: ['shoulder', 'knee', 'ankle', 'whole-body'],
    cue: 'Jump feet wide as both arms sweep overhead together, landing softly on bent knees.',
    romMetric: 'act_sh_rom',
    romLabel: 'Arm overhead sweep',
  },
  arm_vw: {
    id: 'arm_vw',
    label: 'Overhead V-to-W Raise',
    region: 'shoulder',
    regions: ['shoulder'],
    cue: 'Reach both arms up into a V, then pull elbows gently down toward a W.',
    romMetric: 'el_rom',
    romLabel: 'V-to-W elbow arc',
  },
  shoulder_extension: {
    id: 'shoulder_extension',
    label: 'Shoulder Extension',
    region: 'shoulder',
    regions: ['shoulder'],
    cue: 'Press a straight arm gently backward behind your hip without leaning forward.',
    romMetric: 'wr_sweep',
    romLabel: 'Backward sweep',
  },
  shoulder_rotation: {
    id: 'shoulder_rotation',
    label: 'Shoulder Rotation',
    region: 'shoulder',
    regions: ['shoulder', 'elbow'],
    cue: 'Keep your elbow bent near 90° at your side and rotate your forearm smoothly.',
    romMetric: 'wr_sweep',
    romLabel: 'Rotation sweep',
  },
  leg_abduction: {
    id: 'leg_abduction',
    label: 'Standing Leg Abduction',
    region: 'hip',
    regions: ['hip'],
    cue: 'Lift your straight leg smoothly to the side while keeping your torso upright.',
    romMetric: 'ank_spread',
    romLabel: 'Leg lift width',
  },
  side_tap: {
    id: 'side_tap',
    label: 'Lateral Side Tap',
    region: 'ankle',
    regions: ['hip', 'knee', 'ankle'],
    cue: 'Tap one foot smoothly out to the side and return while staying balanced.',
    romMetric: 'ank_spread',
    romLabel: 'Step width',
  },
  high_knee_march: {
    id: 'high_knee_march',
    label: 'High-Knee March',
    region: 'knee',
    regions: ['hip', 'knee'],
    cue: 'Lift your knee comfortably forward and up while standing tall.',
    romMetric: 'hp_rom',
    romLabel: 'Knee lift arc',
  },
  sit_to_stand: {
    id: 'sit_to_stand',
    label: 'Sit-to-Stand',
    region: 'knee',
    regions: ['knee', 'hip'],
    cue: 'Rise smoothly from seated to standing without pitching your torso far forward.',
    romMetric: 'pel_drop',
    romLabel: 'Vertical rise',
  },
  straight_leg_raise: {
    id: 'straight_leg_raise',
    label: 'Straight Leg Raise',
    region: 'hip',
    regions: ['hip', 'knee'],
    cue: 'Raise your leg forward keeping the knee straight and torso upright.',
    romMetric: 'hp_rom',
    romLabel: 'Leg raise arc',
  },
  resting_idle: {
    id: 'resting_idle',
    label: 'At Rest / Idle',
    region: 'whole-body',
    regions: ['whole-body'],
    cue: 'Standing or sitting comfortably at rest. Begin your movement whenever you are ready.',
    romMetric: 'act_sh_rom',
    romLabel: 'Idle',
    isRest: true,
  },
};

export const FAULT_MESSAGES = {
  squat: {
    shallow_rom: 'Bend your knees and hips a little deeper if comfortable.',
    excessive_trunk_lean: 'Keep your chest lifted and avoid leaning too far forward.',
    elbow_error: 'Hold your arms comfortably steady in front for balance.',
    knee_error: 'Keep your knees tracking in line with your toes — avoid letting them cave inward.',
    asymmetry: 'Distribute weight evenly across both legs and keep shoulders level.',
    tempo_instability: 'Move slowly and steadily down and up with control.',
  },
  forward_lunge: {
    shallow_rom: 'Lower smoothly a little deeper while keeping both feet stable.',
    excessive_trunk_lean: 'Keep your torso tall and upright instead of pitching forward.',
    knee_error: 'Keep your front knee aligned steadily over your ankle.',
    asymmetry: 'Keep your hips and shoulders level throughout the step.',
    tempo_instability: 'Control the descent and push-back smoothly.',
  },
  side_lunge: {
    shallow_rom: 'Shift your hips smoothly into the stepping leg for fuller depth.',
    excessive_trunk_lean: 'Keep your chest up — avoid leaning your torso sharply to the side.',
    knee_error: 'Keep the bending knee aligned over your foot.',
    asymmetry: 'Keep your shoulders level while stepping out.',
    tempo_instability: 'Step and return at a steady, controlled pace.',
  },
  push_up: {
    shallow_rom: 'Lower your chest slightly closer toward the table within comfort.',
    excessive_trunk_lean: 'Brace gently so your torso and hips stay in one straight line.',
    elbow_error: 'Bend your elbows smoothly to ~90° and press evenly back up.',
    knee_error: 'Keep your legs straight and hips aligned without sagging.',
    asymmetry: 'Push evenly through both hands.',
    tempo_instability: 'Lower and press back up with smooth control.',
  },
  shoulder_abduction: {
    shallow_rom: 'Raise your arm slightly higher toward shoulder level if comfortable.',
    excessive_trunk_lean: 'Keep your torso upright — avoid leaning sideways to lift higher.',
    elbow_error: 'Keep your elbow straighter (just a soft micro-bend) as you raise.',
    asymmetry: 'Keep both shoulders relaxed down and level rather than shrugging.',
    tempo_instability: 'Lift and lower slowly without swinging.',
  },
  shoulder_flexion: {
    shallow_rom: 'Lift your arm slightly higher in front within a comfortable range.',
    excessive_trunk_lean: 'Stay tall — avoid leaning backward to help lift the arm.',
    elbow_error: 'Keep your elbow straighter as you raise your arm forward.',
    asymmetry: 'Keep your shoulders level and avoid shrugging up.',
    tempo_instability: 'Raise and lower smoothly with control.',
  },
  bilateral_front_raise: {
    shallow_rom: 'Raise both arms comfortably higher in front.',
    excessive_trunk_lean: 'Keep your back tall without leaning backward.',
    elbow_error: 'Keep both elbows straighter throughout the lift.',
    asymmetry: 'Lift both arms evenly at the same height and speed.',
    tempo_instability: 'Move smoothly together without momentum.',
  },
  shoulder_scaption: {
    shallow_rom: 'Raise your arm smoothly higher along the diagonal (~30° forward) angle.',
    excessive_trunk_lean: 'Keep your torso tall — avoid leaning sideways or backward.',
    elbow_error: 'Keep your elbow nearly straight during the raise.',
    asymmetry: 'Relax your shoulders away from your ears and keep them level.',
    tempo_instability: 'Control both the lift and the lowering phase.',
  },
  elbow_flexion: {
    shallow_rom: 'Curl smoothly through a fuller elbow bend and lower with control.',
    excessive_trunk_lean: 'Keep your torso steady without rocking forward or back.',
    elbow_error: 'Bend your elbow more fully at the top and extend smoothly at the bottom.',
    asymmetry: 'Keep your shoulders level and upper arm quiet at your side.',
    tempo_instability: 'Avoid swinging — use a slow, steady curl.',
  },
  arm_vw: {
    shallow_rom: 'Extend fully overhead into a V, then pull elbows cleanly down into a W.',
    excessive_trunk_lean: 'Keep your spine upright without arching your lower back.',
    elbow_error: 'Open wide into the V at the top and tuck elbows smoothly at the bottom.',
    asymmetry: 'Move both arms symmetrically on left and right.',
    tempo_instability: 'Transition smoothly between the V and W positions.',
  },
  shoulder_extension: {
    shallow_rom: 'Press your arm gently farther behind your hip within comfort.',
    excessive_trunk_lean: 'Keep your chest upright — avoid leaning forward to fake extra range.',
    elbow_error: 'Keep your elbow straight while extending backward.',
    asymmetry: 'Keep both shoulders level without twisting your torso.',
    tempo_instability: 'Press back and return slowly with control.',
  },
  shoulder_rotation: {
    shallow_rom: 'Rotate your forearm smoothly through a comfortable outward/inward arc.',
    excessive_trunk_lean: 'Keep your torso still instead of twisting your upper body.',
    elbow_error: 'Keep your elbow bent near 90° and tucked gently at your side.',
    asymmetry: 'Keep both shoulders relaxed and level.',
    tempo_instability: 'Rotate slowly and smoothly at an even pace.',
  },
  leg_abduction: {
    shallow_rom: 'Lift your leg smoothly out to the side within comfortable range.',
    excessive_trunk_lean: 'Keep your torso upright — avoid leaning sideways to lift higher.',
    knee_error: 'Keep the lifted knee straight rather than bending it.',
    asymmetry: 'Keep your hips and shoulders level.',
    tempo_instability: 'Control both the lift and return instead of dropping the leg.',
  },
  side_tap: {
    shallow_rom: 'Step slightly wider to the side with control, then return cleanly.',
    excessive_trunk_lean: 'Keep your torso centered rather than swaying side to side.',
    knee_error: 'Keep a gentle controlled bend in the supporting knee.',
    asymmetry: 'Keep shoulders level while stepping out.',
    tempo_instability: 'Step and return at a calm, even pace.',
  },
  high_knee_march: {
    shallow_rom: 'Lift your knee smoothly higher toward hip level if comfortable.',
    excessive_trunk_lean: 'Stand tall — avoid leaning backward or slouching as you lift.',
    knee_error: 'Bend the lifted knee smoothly toward 90°.',
    asymmetry: 'Keep hips and shoulders level on the standing leg.',
    tempo_instability: 'March smoothly with controlled balance on each step.',
  },
  sit_to_stand: {
    shallow_rom: 'Stand all the way up tall before lowering gently back down.',
    excessive_trunk_lean: 'Avoid pitching your torso excessively forward as you stand.',
    knee_error: 'Keep both knees aligned over your feet without caving inward.',
    asymmetry: 'Push evenly through both legs and keep shoulders level.',
    tempo_instability: 'Stand and sit back down slowly without dropping.',
  },
  straight_leg_raise: {
    shallow_rom: 'Raise your leg smoothly higher forward within a pain-free range.',
    excessive_trunk_lean: 'Keep your back upright — avoid leaning backward as the leg rises.',
    knee_error: 'Keep the lifted knee straight rather than bending it.',
    asymmetry: 'Keep your pelvis and shoulders level.',
    tempo_instability: 'Raise and lower with smooth control.',
  },
  shoulder_press: {
    shallow_rom: 'Press smoothly higher overhead toward full comfortable extension.',
    excessive_trunk_lean: 'Brace your core and avoid arching your lower back backward as you press.',
    elbow_error: 'Lower elbows smoothly to ~90° at shoulder level before pressing back up.',
    asymmetry: 'Press both arms up evenly at the same height.',
    tempo_instability: 'Control the press and lowering phases smoothly.',
  },
  tricep_extensions: {
    shallow_rom: 'Bend deeply behind your head (in comfort), then extend forearms fully upward.',
    excessive_trunk_lean: 'Keep your torso upright without leaning back or flaring your ribs.',
    elbow_error: 'Keep your elbows tucked steadily forward rather than flaring wide.',
    asymmetry: 'Move both arms evenly through the extension.',
    tempo_instability: 'Lower and extend at a steady, controlled pace.',
  },
  dumbbell_rows: {
    shallow_rom: 'Pull your elbows higher back toward your ribcage at the top of the row.',
    excessive_trunk_lean: 'Hold a steady hip hinge — avoid jerking or rounding your upper back.',
    elbow_error: 'Drive elbows cleanly back past your torso instead of shrugging.',
    asymmetry: 'Keep your shoulders level without twisting your torso.',
    tempo_instability: 'Pull and lower with smooth control rather than momentum.',
  },
  situps: {
    shallow_rom: 'Curl your torso smoothly higher toward your knees within comfort.',
    excessive_trunk_lean: 'Curl evenly through your spine without swinging sideways.',
    elbow_error: 'Keep elbows light beside your ears or chest — do not yank your neck.',
    knee_error: 'Keep knees steadily bent rather than kicking legs up.',
    asymmetry: 'Roll evenly up and down through center.',
    tempo_instability: 'Lower your torso slowly down with abdominal control.',
  },
  jumping_jacks: {
    shallow_rom: 'Bring both arms higher overhead and step or jump feet wide.',
    excessive_trunk_lean: 'Keep your torso tall over your hips.',
    elbow_error: 'Reach overhead cleanly with long arms.',
    knee_error: 'Land softly on springy knees aligned with your toes.',
    asymmetry: 'Move both arms and legs symmetrically in time.',
    tempo_instability: 'Keep a steady rhythmic cadence.',
  },
};

export const FAULT_TO_JOINTS = {
  shallow_rom: {
    upper: [11, 12, 13, 14, 15, 16],
    lower: [23, 24, 25, 26, 27, 28],
  },
  excessive_trunk_lean: [11, 12, 23, 24],
  elbow_error: [11, 12, 13, 14, 15, 16],
  knee_error: [23, 24, 25, 26, 27, 28],
  asymmetry: [11, 12, 23, 24],
  tempo_instability: [13, 14, 15, 16],
};

/**
 * Evaluate model outputs + biomechanical metrics against reference correct stats.
 */
export function buildFormAssessment({
  exName,
  exConfidence,
  okProb,
  faultProbs,
  metrics,
  formReference,
}) {
  const catalog = EXERCISE_CATALOG[exName] || {
    label: exName.replace(/_/g, ' '),
    romMetric: 'act_sh_rom',
  };
  if (catalog.isRest || exName === 'resting_idle') {
    return {
      exercise: 'resting_idle',
      label: catalog.label,
      confidence: exConfidence,
      formScore: 100,
      needsCorrection: false,
      cues: [],
      summary: 'At rest — perform an exercise smoothly when you are ready.',
      kind: 'info',
      highlightJoints: new Set(),
      isRest: true,
    };
  }

  const ref = formReference?.[exName] || null;
  const scores = {};
  FAULT_NAMES.forEach((f, idx) => {
    scores[f] = faultProbs[idx] ?? 0;
  });

  // Biomechanical z-score / percentile checks against form_reference.json
  let bioMaxFault = 0;
  const bumpBio = (key, val) => {
    scores[key] = Math.max(scores[key], val);
    if (val > bioMaxFault) bioMaxFault = val;
  };

  if (ref) {
    const romKey = catalog.romMetric;
    const romRef = ref[romKey];
    if (romRef && metrics[romKey] < romRef.p10) {
      const excess = (romRef.p10 - metrics[romKey]) / Math.max(romRef.std, 1e-3);
      bumpBio('shallow_rom', Math.min(1, 0.35 + excess * 0.45));
    }
    if (exName !== 'situps' && exName !== 'push_up' && exName !== 'dumbbell_rows' && ref.sp_tilt_max && metrics.sp_tilt_max > ref.sp_tilt_max.p90 + 5) {
      const excess = (metrics.sp_tilt_max - (ref.sp_tilt_max.p90 + 5)) / Math.max(ref.sp_tilt_max.std, 4);
      bumpBio('excessive_trunk_lean', Math.min(1, 0.35 + excess * 0.45));
    }
    if (ref.sp_lat_max && metrics.sp_lat_max > ref.sp_lat_max.p90 + 6) {
      bumpBio('excessive_trunk_lean', 0.72);
    }
    if (ref.sh_tilt_max && metrics.sh_tilt_max > ref.sh_tilt_max.p90 + 6) {
      bumpBio('asymmetry', 0.68);
    }
    if (
      ['shoulder_abduction', 'shoulder_flexion', 'bilateral_front_raise', 'shoulder_scaption', 'shoulder_extension'].includes(exName)
      && ref.act_sh_elb_min
      && metrics.act_sh_elb_min < ref.act_sh_elb_min.p10 - 10
    ) {
      bumpBio('elbow_error', 0.78);
    }
    if (['elbow_flexion', 'shoulder_press', 'tricep_extensions', 'push_up'].includes(exName) && ref.el_min && metrics.el_min > ref.el_min.p90 + 12) {
      bumpBio('elbow_error', 0.78);
    }
    if (exName === 'straight_leg_raise' && ref.kn_min && metrics.kn_min < ref.kn_min.p10 - 8) {
      bumpBio('knee_error', 0.80);
    }
    if (['squat', 'forward_lunge', 'side_lunge', 'sit_to_stand'].includes(exName) && ref.valgus_min && metrics.valgus_min < ref.valgus_min.p10 - 0.08) {
      bumpBio('knee_error', 0.76);
    }
  }

  // Blend neural correctness score with biomechanical deviation.
  // Classes without clinical ok=0 labels in training are calibrated via form_reference.json percentiles.
  const bioCalibratedOnly = ['shoulder_press', 'tricep_extensions', 'dumbbell_rows', 'situps', 'jumping_jacks'].includes(exName);
  const adjustedOkProb = bioCalibratedOnly
    ? Math.max(0.20, Math.min(0.96, 0.94 - bioMaxFault * 0.72))
    : (bioMaxFault >= 0.70 ? Math.min(okProb, 1.0 - bioMaxFault * 0.6) : okProb);

  const formScore = Math.round(adjustedOkProb * 100);
  const needsCorrection = adjustedOkProb < 0.55;

  const rankedFaults = adjustedOkProb >= 0.85
    ? []
    : Object.entries(scores)
      .filter(([, score]) => score >= (needsCorrection ? 0.40 : 0.65))
      .sort((a, b) => b[1] - a[1]);

  if (needsCorrection && rankedFaults.length === 0) {
    // Pick top fault signal so user always receives actionable guidance when form needs work
    const top = Object.entries(scores).sort((a, b) => b[1] - a[1])[0];
    if (top) rankedFaults.push(top);
  }

  const msgs = FAULT_MESSAGES[exName] || {};
  const cues = rankedFaults
    .slice(0, 2)
    .map(([fault]) => msgs[fault])
    .filter(Boolean);

  const highlightJoints = new Set();
  const isLower = ['squat', 'forward_lunge', 'side_lunge', 'leg_abduction', 'side_tap', 'high_knee_march', 'sit_to_stand', 'straight_leg_raise'].includes(exName);
  for (const [fault] of rankedFaults.slice(0, 2)) {
    const map = FAULT_TO_JOINTS[fault];
    const indices = Array.isArray(map) ? map : (isLower ? map.lower : map.upper);
    indices.forEach((j) => highlightJoints.add(j));
  }

  let summary;
  let kind;
  if (!needsCorrection && cues.length === 0) {
    summary = `Good form on ${catalog.label} (${formScore}% form score). Keep moving within a comfortable range.`;
    kind = 'success';
  } else if (needsCorrection) {
    summary = `${catalog.label} (${formScore}% form): ${cues[0] || catalog.cue}`;
    kind = 'warning';
  } else {
    summary = `${catalog.label} (${formScore}% form) — Minor tip: ${cues[0]}`;
    kind = 'info';
  }

  return {
    exercise: exName,
    label: catalog.label,
    confidence: exConfidence,
    formScore,
    needsCorrection,
    cues,
    summary,
    kind,
    highlightJoints,
  };
}
