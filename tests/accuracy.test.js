import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import vm from 'node:vm';
import { usableExercises, evaluateSafetyGate } from '../server.js';
import { OnnxFormCoach } from '../src/onnxCoach.js';
import { computeClinicalMetrics, computeSmoothness, computeSymmetry } from '../src/kinematics/metrics.js';
import { scoreForExercise } from '../src/kinematics/classifier.js';
import { buildFullHtmlReport, buildImprovementPlan, extractFrameAngles } from '../src/motionReport.js';

const refData = JSON.parse(fs.readFileSync(new URL('../public/models/form_reference.json', import.meta.url), 'utf8'));

function point(x, y, visibility = 1) { return { x, y, z: 0, visibility }; }

function frame({ knee = 180, elbow = 180, shoulder = 0 } = {}) {
  const landmarks = Array.from({ length: 33 }, () => point(0, 0));
  const shoulderRad = shoulder * Math.PI / 180;
  const elbowRad = elbow * Math.PI / 180;
  const kneeRad = knee * Math.PI / 180;
  for (const side of [-1, 1]) {
    const shoulderIdx = side < 0 ? 11 : 12;
    const elbowIdx = side < 0 ? 13 : 14;
    const wristIdx = side < 0 ? 15 : 16;
    const hipIdx = side < 0 ? 23 : 24;
    const kneeIdx = side < 0 ? 25 : 26;
    const ankleIdx = side < 0 ? 27 : 28;
    const shoulderX = side * 0.2;
    const hipX = side * 0.2;
    landmarks[shoulderIdx] = point(shoulderX, 0.25);
    landmarks[hipIdx] = point(hipX, 0.52);
    landmarks[kneeIdx] = point(hipX, 0.74);
    landmarks[ankleIdx] = point(hipX + Math.sin(kneeRad) * 0.22, 0.74 - Math.cos(kneeRad) * 0.22);

    const ux = side * Math.sin(shoulderRad);
    const uy = Math.cos(shoulderRad);
    landmarks[elbowIdx] = point(shoulderX + ux * 0.22, 0.25 + uy * 0.22);
    const fromElbowToShoulder = Math.atan2(-uy, -ux);
    const turn = (side < 0 ? 1 : -1) * elbowRad;
    landmarks[wristIdx] = point(
      landmarks[elbowIdx].x + Math.cos(fromElbowToShoulder + turn) * 0.22,
      landmarks[elbowIdx].y + Math.sin(fromElbowToShoulder + turn) * 0.22
    );
  }
  return landmarks;
}

function canonFrame(t) {
  const lift = Math.sin((t / 15) * Math.PI) * 0.15;
  return [
    [0, 0, 0], [0, 0.45, 0], [0, 0.85, 0], [0, 1.05, 0],
    [0.22, 0.82, 0], [0.35, 0.63, 0], [0.42, 0.43 + lift, 0.03],
    [-0.22, 0.82, 0], [-0.35, 0.63, 0], [-0.42, 0.43 - lift, 0.03],
    [0.15, 0, 0], [0.15, -0.48, 0], [0.15, -0.92, 0],
    [-0.15, 0, 0], [-0.15, -0.48, 0], [-0.15, -0.92, 0],
  ];
}

test('stationary or tiny ranges are not reported as perfect symmetry', () => {
  assert.equal(computeSymmetry([90, 91, 90], [90, 90, 91]), null);
});

test('movement-range symmetry is computed when both sides move enough', () => {
  assert.equal(computeSymmetry([170, 140], [170, 155]), 50);
});

test('stationary clips do not get a perfect smoothness score', () => {
  assert.equal(computeSmoothness([90, 90, 90, 90, 90, 90]), null);
  const metrics = computeClinicalMetrics(Array.from({ length: 12 }, () => frame()), 'squat');
  assert.equal(metrics.primaryRom, null);
  assert.ok(!buildImprovementPlan({ label: 'squat' }, metrics, null).some((item) => item.priority === 'Good'));
});

test('pose angles account for source aspect ratio and ignore low-visibility joints', () => {
  const landmarks = Array.from({ length: 33 }, () => point(0, 0));
  landmarks[23] = point(0.5, 0.3);
  landmarks[25] = point(0.5, 0.5);
  landmarks[27] = point(0.7, 0.3);
  const squareAngle = extractFrameAngles(landmarks, 1).leftKnee;
  const wideAngle = extractFrameAngles(landmarks, 2).leftKnee;
  assert.equal(squareAngle, 45);
  assert.ok(wideAngle > squareAngle);
  landmarks[27] = point(0.7, 0.3, 0.1);
  assert.equal(extractFrameAngles(landmarks, 2).leftKnee, null);
});

test('rep counts use the selected joint family', () => {
  const squat = [180, 110, 110, 180].map((knee) => frame({ knee }));
  const pushUp = [180, 80, 80, 180].map((elbow) => frame({ elbow }));
  const raise = [0, 180, 180, 0].map((shoulder) => frame({ shoulder }));
  assert.equal(computeClinicalMetrics(squat, 'squat').reps, 1);
  assert.equal(computeClinicalMetrics(pushUp, 'push_up').reps, 1);
  assert.equal(computeClinicalMetrics(raise, 'shoulder_flexion').reps, 1);
  assert.equal(computeClinicalMetrics(squat, 'squat').measurementCoverage, 100);
});

test('rep count is unavailable when primary-joint visibility is too sparse', () => {
  const hiddenKnees = [180, 110, 110, 180].map((knee) => frame({ knee }).map((landmark, index) =>
    [23, 24, 25, 26, 27, 28].includes(index) ? { ...landmark, visibility: 0.1 } : landmark
  ));
  const metrics = computeClinicalMetrics(hiddenKnees, 'squat');
  assert.equal(metrics.measurementCoverage, 0);
  assert.equal(metrics.reps, null);
});

test('leg abduction uses lateral hip angle rather than sagittal hip flexion', () => {
  const abduct = (degrees) => frame().map((landmark, index) => {
    if (![23, 24, 25, 26].includes(index)) return landmark;
    if (index === 23 || index === 24) return landmark;
    const hip = index === 25 ? frame()[23] : frame()[24];
    const side = index === 25 ? -1 : 1;
    return { ...landmark, x: hip.x + side * Math.tan(degrees * Math.PI / 180) * 0.22 };
  });
  const metrics = computeClinicalMetrics([5, 30, 30, 5].map(abduct), 'leg_abduction');
  assert.equal(metrics.reps, 1);
  assert.equal(metrics.primaryRom, 25);
});

test('a selected exercise only gets a score from the class scores it belongs to', () => {
  assert.equal(scoreForExercise({ squat: 0.7, wall_walk: 0.3 }, 'wall_walk'), 0.3);
  assert.equal(scoreForExercise({ squat: 1 }, 'shoulder_flexion'), null);
});

test('static balance does not get a bilateral movement-range score', () => {
  const metrics = computeClinicalMetrics(Array.from({ length: 12 }, () => frame()), 'single_leg_balance');
  assert.equal(metrics.symmetry, null);
  assert.equal(metrics.primaryRom, null);
  assert.equal(metrics.smoothness, '—');
});

test('unmeasured movement cycles do not inherit a knee-based rep count', () => {
  for (const exercise of ['jumping_jacks', 'situps', 'shoulder_rotation', 'shoulder-rolls', 'neck-range']) {
    const metrics = computeClinicalMetrics([180, 110, 110, 180].map((knee) => frame({ knee })), exercise);
    assert.equal(metrics.reps, null, `${exercise} should not use the knee rep counter`);
    assert.equal(metrics.primaryRom, null, `${exercise} has no supported primary ROM measure`);
    assert.equal(metrics.measurementCoverage, null, `${exercise} should not show unrelated pose coverage`);
  }
});

test('manual exercise selection reports that class score, not a forced 100%', async () => {
  const coach = new OnnxFormCoach();
  coach.exercises = refData.exercises;
  coach.reference = {};
  const logits = new Float32Array(refData.exercises.length).fill(-10);
  logits[refData.exercises.indexOf('squat')] = 8;
  logits[refData.exercises.indexOf('forward_lunge')] = 3;
  coach.session = {
    run: async () => ({
      exercise_logits: { data: logits },
      correctness_logits: { data: new Float32Array([0, 1]) },
      fault_logits: { data: new Float32Array(6).fill(-8) },
    }),
  };
  const result = await coach.evaluateClip(Array.from({ length: 16 }, (_, i) => canonFrame(i)), 'forward_lunge');
  const targetIdx = refData.exercises.indexOf('forward_lunge');
  const exp = [...logits].map((n) => Math.exp(n - 8));
  const expected = exp[targetIdx] / exp.reduce((sum, n) => sum + n, 0);
  assert.equal(result.exercise, 'forward_lunge');
  assert.ok(Math.abs(result.confidence - expected) < 1e-6);
  assert.ok(Math.abs(Object.values(result.probabilities).reduce((sum, value) => sum + value, 0) - 1) < 1e-6);
  assert.ok(Math.abs(result.probabilities.forward_lunge - expected) < 1e-6);
  assert.ok(result.confidence < 1);
});

test('automatic idle detection is preserved as rest with its original model scores', async () => {
  const coach = new OnnxFormCoach();
  coach.exercises = refData.exercises;
  coach.reference = {};
  const logits = new Float32Array(refData.exercises.length).fill(-10);
  logits[refData.exercises.indexOf('resting_idle')] = 8;
  coach.session = {
    run: async () => ({
      exercise_logits: { data: logits },
      correctness_logits: { data: new Float32Array([0, 1]) },
      fault_logits: { data: new Float32Array(6).fill(-8) },
    }),
  };
  const result = await coach.evaluateClip(Array.from({ length: 16 }, (_, i) => canonFrame(i)), 'auto');
  assert.equal(result.isRest, true);
  assert.equal(result.exercise, 'resting_idle');
  assert.ok(result.confidence > 0.99);
  assert.ok(Math.abs(Object.values(result.probabilities).reduce((sum, value) => sum + value, 0) - 1) < 1e-6);
});

test('joint-specific restrictions exclude multi-region vigorous exercises', () => {
  const kneeRestricted = usableExercises({ affectedJoints: ['knee'] });
  assert.ok(!kneeRestricted.some((exercise) => exercise.id === 'jumping_jacks'));
  assert.ok(kneeRestricted.some((exercise) => exercise.id === 'breathing'));
});

test('moderate or severe pain requires clinician review before recommendations', () => {
  assert.equal(evaluateSafetyGate({ painLevel: 'moderate' }).needsClinicianReview, true);
  assert.equal(evaluateSafetyGate({ painLevel: 'severe' }).needsClinicianReview, true);
});

test('downloaded reports show unavailable metrics as dashes', () => {
  const html = buildFullHtmlReport({
    pred: { label: 'single_leg_balance', displayName: 'Single-Leg Balance', confidence: null, probabilities: {} },
    metrics: { reps: 0, primaryRom: null, symmetry: null, measurementCoverage: 70, smoothness: '—', kneeRom: null, hipRom: null, shoulderRom: null, durationSec: 20 },
    onnxAssessment: null,
    keyframes: [],
    improvementPlan: [],
    sourceLabel: 'camera clip',
    generatedAt: new Date().toISOString(),
  });
  assert.match(html, /<strong>—<\/strong>/);
  assert.doesNotMatch(html, /null°|undefined%/);
});

test('failed model initialization can be retried', async () => {
  const coach = new OnnxFormCoach();
  const originalFetch = globalThis.fetch;
  let calls = 0;
  globalThis.fetch = async () => { calls += 1; return { ok: false }; };
  try {
    await assert.rejects(coach.init(), /trained AI form model assets/);
    await assert.rejects(coach.init(), /trained AI form model assets/);
    assert.equal(calls, 4);
    assert.equal(coach.loadPromise, null);
  } finally {
    globalThis.fetch = originalFetch;
  }
});

test('service worker caches ONNX and WASM model assets on first online use', async () => {
  const handlers = {};
  const cachedPaths = [];
  const cachedResponses = new Map();
  let online = true;
  let cacheWriteFails = false;
  const cache = {
    put: async (request, response) => {
      if (cacheWriteFails) throw new Error('quota exceeded');
      const pathname = new URL(request.url).pathname;
      cachedPaths.push(pathname);
      cachedResponses.set(pathname, response);
    },
    match: async () => null,
  };
  const context = {
    self: {
      location: { origin: 'https://app.test' },
      addEventListener: (name, handler) => { handlers[name] = handler; },
    },
    caches: {
      open: async () => cache,
      match: async (request) => cachedResponses.get(new URL(request.url).pathname) || null,
      keys: async () => [],
      delete: async () => true,
    },
    fetch: async () => {
      if (!online) throw new Error('offline');
      return { ok: true, clone() { return this; } };
    },
    URL,
    Promise,
    Set,
    Response: { error: () => ({ error: true }) },
  };
  vm.runInNewContext(fs.readFileSync(new URL('../public/sw.js', import.meta.url), 'utf8'), context);

  for (const pathname of ['/models/rehab_form_model.onnx', '/ort-wasm/ort-wasm-simd-threaded.wasm']) {
    let responsePromise;
    handlers.fetch({
      request: { method: 'GET', url: `https://app.test${pathname}`, destination: '', mode: 'cors' },
      respondWith: (promise) => { responsePromise = promise; },
    });
    assert.equal((await responsePromise).ok, true);
  }
  assert.deepEqual(cachedPaths, ['/models/rehab_form_model.onnx', '/ort-wasm/ort-wasm-simd-threaded.wasm']);
  online = false;
  let offlineResponse;
  handlers.fetch({
    request: { method: 'GET', url: 'https://app.test/models/rehab_form_model.onnx', destination: '', mode: 'cors' },
    respondWith: (promise) => { offlineResponse = promise; },
  });
  assert.equal((await offlineResponse).ok, true);
  online = true;
  cacheWriteFails = true;
  let onlineResponse;
  handlers.fetch({
    request: { method: 'GET', url: 'https://app.test/models/form_reference.json', destination: '', mode: 'cors' },
    respondWith: (promise) => { onlineResponse = promise; },
  });
  assert.equal((await onlineResponse).ok, true);
});
