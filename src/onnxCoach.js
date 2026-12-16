import * as ort from 'onnxruntime-web/wasm';
import {
  SEQ_LEN,
  NUM_FEATURES,
  mediapipeToCanon16,
  resampleCanonSequence,
  computeSequenceFeatures,
  computeBiomechanicalMetrics,
} from './poseFeatures.js';
import { EXERCISE_CATALOG, buildFormAssessment } from './formCoach.js';

ort.env.wasm.wasmPaths = {
  wasm: '/ort-wasm/ort-wasm-simd-threaded.wasm',
};
ort.env.wasm.numThreads = 1;

function softmax(arr) {
  const mx = Math.max(...arr);
  const exps = arr.map((v) => Math.exp(v - mx));
  const sum = exps.reduce((a, b) => a + b, 0) || 1;
  return exps.map((v) => v / sum);
}

const sigmoid = (x) => 1 / (1 + Math.exp(-x));

function angle3d(a, b, c) {
  const v1x = a[0] - b[0], v1y = a[1] - b[1], v1z = a[2] - b[2];
  const v2x = c[0] - b[0], v2y = c[1] - b[1], v2z = c[2] - b[2];
  const n1 = Math.hypot(v1x, v1y, v1z) + 1e-6;
  const n2 = Math.hypot(v2x, v2y, v2z) + 1e-6;
  const dot = (v1x * v2x + v1y * v2y + v1z * v2z) / (n1 * n2);
  return (Math.acos(Math.max(-1, Math.min(1, dot))) * 180) / Math.PI;
}

export class OnnxFormCoach {
  constructor() {
    this.session = null;
    this.reference = null;
    this.exercises = Object.keys(EXERCISE_CATALOG);
    this.loadPromise = null;
    this.reset();
  }

  async init() {
    if (this.session && this.reference) return;
    if (this.loadPromise) return this.loadPromise;
    this.loadPromise = (async () => {
      const [refResp, modelResp] = await Promise.all([
        fetch('/models/form_reference.json'),
        fetch('/models/rehab_form_model.onnx'),
      ]);
      if (!refResp.ok || !modelResp.ok) {
        throw new Error('Could not load trained AI form model assets.');
      }
      const refData = await refResp.json();
      const modelBuf = await modelResp.arrayBuffer();
      this.reference = refData.reference || {};
      if (Array.isArray(refData.exercises) && refData.exercises.length) {
        this.exercises = refData.exercises;
      }
      this.session = await ort.InferenceSession.create(modelBuf, {
        executionProviders: ['wasm'],
      });
    })().catch((error) => {
      // A transient network or WASM startup error should not permanently poison
      // this coach instance with a rejected promise; allow the next session to retry.
      this.session = null;
      this.reference = null;
      this.loadPromise = null;
      throw error;
    });
    return this.loadPromise;
  }

  reset() {
    this.frames = [];
    this.repPhase = 'idle';
    this.repStartIdx = 0;
    this.peakExcursion = 0;
    this.baseline = null;
    this.lastInferAt = 0;
    this.inferBusy = false;
    this.lastAssessment = null;
    this.repCount = 0;
  }

  instantKinematics(canon) {
    const torso = Math.max(0.15, Math.hypot(canon[2][0] - canon[0][0], canon[2][1] - canon[0][1], canon[2][2] - canon[0][2]));
    const lSh = angle3d(canon[0], canon[4], canon[6]);
    const rSh = angle3d(canon[0], canon[7], canon[9]);
    const lEl = angle3d(canon[4], canon[5], canon[6]);
    const rEl = angle3d(canon[7], canon[8], canon[9]);
    const lHp = angle3d(canon[2], canon[10], canon[11]);
    const rHp = angle3d(canon[2], canon[13], canon[14]);
    const lKn = angle3d(canon[10], canon[11], canon[12]);
    const rKn = angle3d(canon[13], canon[14], canon[15]);
    const spx = canon[2][0] - canon[0][0], spy = canon[2][1] - canon[0][1], spz = canon[2][2] - canon[0][2];
    const spn = Math.hypot(spx, spy, spz) + 1e-6;
    const spineTilt = (Math.acos(Math.max(-1, Math.min(1, spy / spn))) * 180) / Math.PI;
    const ankSpread = Math.hypot(canon[12][0] - canon[15][0], canon[12][2] - canon[15][2]) / torso;
    return {
      torso,
      pelY: canon[0][1],
      shMax: Math.max(lSh, rSh),
      elbBendMax: Math.max(180 - lEl, 180 - rEl),
      hipFlexMax: Math.max(180 - lHp, 180 - rHp),
      knBendMax: Math.max(180 - lKn, 180 - rKn),
      spineTilt,
      ankSpread,
      lSh,
      rSh,
      lEl,
      rEl,
      lKn,
      rKn,
    };
  }

  async evaluateClip(clipFrames, selectedMode = 'auto') {
    if (!this.session || clipFrames.length < 8) return null;
    const resampled = resampleCanonSequence(clipFrames, SEQ_LEN);
    const featVec = computeSequenceFeatures(resampled);
    const inputTensor = new ort.Tensor('float32', featVec, [1, SEQ_LEN, NUM_FEATURES]);
    const outputs = await this.session.run({ pose_sequence: inputTensor });
    const exLogits = Array.from(outputs.exercise_logits.data);
    const okLogits = Array.from(outputs.correctness_logits.data);
    const faultLogits = Array.from(outputs.fault_logits.data);

    const exProbs = softmax(exLogits);
    if (exProbs.length !== this.exercises.length) {
      throw new Error(`Model returned ${exProbs.length} exercise classes, but ${this.exercises.length} labels are configured.`);
    }
    let bestIdx = 0;
    for (let i = 1; i < exProbs.length; i++) {
      if (exProbs[i] > exProbs[bestIdx]) bestIdx = i;
    }
    const predictedName = this.exercises[bestIdx] || 'shoulder_flexion';
    const targetName = selectedMode !== 'auto' && EXERCISE_CATALOG[selectedMode] ? selectedMode : predictedName;
    const targetIdx = selectedMode === 'auto' ? bestIdx : this.exercises.indexOf(targetName);
    const targetScore = targetIdx >= 0 ? exProbs[targetIdx] : null;
    const okProbs = softmax(okLogits);
    const faultProbs = faultLogits.map(sigmoid);
    const metrics = computeBiomechanicalMetrics(resampled);

    const assessment = buildFormAssessment({
      exName: targetName,
      // In manual mode this is the model's score for the selected class, not 100% by assumption.
      exConfidence: targetScore,
      okProb: okProbs[1],
      faultProbs,
      metrics,
      formReference: this.reference,
    });
    return {
      ...assessment,
      probabilities: Object.fromEntries(this.exercises.map((name, index) => [name, exProbs[index]])),
    };
  }

  async processFrame(worldLandmarks, imageLandmarks, nowMs, selectedMode = 'auto') {
    const canon = mediapipeToCanon16(worldLandmarks, imageLandmarks);
    if (!canon) return { hasPose: false };

    const kin = this.instantKinematics(canon);
    this.frames.push({ canon, kin, ts: nowMs });
    if (this.frames.length > 150) {
      this.frames.shift();
      this.repStartIdx = Math.max(0, this.repStartIdx - 1);
    }

    // Update smoothed rest baseline while idle
    if (!this.baseline) {
      this.baseline = { ...kin };
    } else if (this.repPhase === 'idle') {
      const a = 0.08;
      this.baseline.shMax = this.baseline.shMax * (1 - a) + kin.shMax * a;
      this.baseline.elbBendMax = this.baseline.elbBendMax * (1 - a) + kin.elbBendMax * a;
      this.baseline.hipFlexMax = this.baseline.hipFlexMax * (1 - a) + kin.hipFlexMax * a;
      this.baseline.knBendMax = this.baseline.knBendMax * (1 - a) + kin.knBendMax * a;
      this.baseline.spineTilt = this.baseline.spineTilt * (1 - a) + kin.spineTilt * a;
      this.baseline.pelY = this.baseline.pelY * (1 - a) + kin.pelY * a;
      this.baseline.ankSpread = this.baseline.ankSpread * (1 - a) + kin.ankSpread * a;
    }

    const pelDropDeg = (Math.abs(this.baseline.pelY - kin.pelY) / kin.torso) * 110;
    const ankDeltaDeg = Math.abs(kin.ankSpread - this.baseline.ankSpread) * 70;
    const spineDeltaDeg = Math.abs(kin.spineTilt - this.baseline.spineTilt) * 1.1;
    const excursion = Math.max(
      Math.abs(kin.shMax - this.baseline.shMax),
      Math.abs(kin.elbBendMax - this.baseline.elbBendMax),
      Math.abs(kin.hipFlexMax - this.baseline.hipFlexMax),
      Math.abs(kin.knBendMax - this.baseline.knBendMax),
      pelDropDeg,
      ankDeltaDeg,
      spineDeltaDeg,
    );

    let repCompleted = false;
    if (this.repPhase === 'idle') {
      if (excursion > 18) {
        this.repPhase = 'active';
        this.repStartIdx = Math.max(0, this.frames.length - 8);
        this.peakExcursion = excursion;
      }
    } else {
      if (excursion > this.peakExcursion) this.peakExcursion = excursion;
      const len = this.frames.length - this.repStartIdx;
      const returned = excursion < Math.max(12, this.peakExcursion * 0.35);
      if ((returned && len >= 14 && this.peakExcursion > 24) || len >= 120) {
        this.repPhase = 'idle';
        const hadMovement = this.peakExcursion > 24;
        const clip = this.frames.slice(this.repStartIdx).map((f) => f.canon);
        this.peakExcursion = 0;
        let isRestRep = false;
        if (!this.inferBusy && this.session) {
          this.inferBusy = true;
          try {
            const assessment = await this.evaluateClip(clip, selectedMode);
            if (assessment) {
              this.lastAssessment = assessment;
              this.lastInferAt = nowMs;
              isRestRep = Boolean(assessment.isRest);
            }
          } finally {
            this.inferBusy = false;
          }
        }
        if (hadMovement && !isRestRep) {
          repCompleted = true;
          this.repCount += 1;
        }
      }
    }

    // Rolling inference while moving so user sees live exercise detection mid-rep
    if (!repCompleted && this.repPhase === 'active' && !this.inferBusy && this.session && nowMs - this.lastInferAt > 480) {
      const clip = this.frames.slice(Math.max(0, this.repStartIdx)).map((f) => f.canon);
      if (clip.length >= 16) {
        this.inferBusy = true;
        this.lastInferAt = nowMs;
        this.evaluateClip(clip, selectedMode)
          .then((assessment) => {
            if (assessment) this.lastAssessment = assessment;
          })
          .catch(() => {})
          .finally(() => {
            this.inferBusy = false;
          });
      }
    }

    return {
      hasPose: true,
      kin,
      excursion,
      repCompleted,
      repCount: this.repCount,
      assessment: this.lastAssessment,
    };
  }
}
