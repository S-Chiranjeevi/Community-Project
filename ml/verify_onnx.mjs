import assert from 'node:assert/strict';
import fs from 'node:fs';
import { spawn } from 'node:child_process';
import ort from 'onnxruntime-web';
import { computeSequenceFeatures, computeBiomechanicalMetrics, SEQ_LEN, NUM_FEATURES } from '../src/poseFeatures.js';
import { buildFormAssessment } from '../src/formCoach.js';

const modelPath = 'public/models/rehab_form_model.onnx';
const refPath = 'public/models/form_reference.json';
assert.ok(fs.existsSync(modelPath), 'Missing public/models/rehab_form_model.onnx');
assert.ok(fs.existsSync(refPath), 'Missing public/models/form_reference.json');

const refData = JSON.parse(fs.readFileSync(refPath, 'utf8'));
const session = await ort.InferenceSession.create(modelPath);

const pyOut = await new Promise((resolve, reject) => {
  const proc = spawn('python', ['-c', `
import json, numpy as np
d = np.load('.training-data/cache_canon_3d.npz')
seqs, ex, ok, hok, names = d['seqs'], d['ex_ids'], d['ok_y'], d['has_ok_label'], d['exercises'].tolist()
picks = []
for eid in range(len(names)):
    for lbl in ([1, 0] if (hok[ex == eid] == 1).any() else [1]):
        idx = np.flatnonzero((ex == eid) & (ok == lbl))
        if len(idx):
            i = int(idx[-1])
            picks.append({'seq': seqs[i].tolist(), 'ex_id': int(ex[i]), 'ex_name': names[ex[i]], 'ok': int(ok[i]), 'has_ok': int(hok[i])})
print(json.dumps(picks))
`]);
  let out = '', err = '';
  proc.stdout.on('data', (c) => (out += c));
  proc.stderr.on('data', (c) => (err += c));
  proc.on('close', (code) => (code === 0 ? resolve(out) : reject(new Error(err))));
});

const samples = JSON.parse(pyOut);
let exCorrect = 0;
let clinTotal = 0;
let okCorrect = 0;
for (const s of samples) {
  const feats = computeSequenceFeatures(s.seq);
  const tensor = new ort.Tensor('float32', feats, [1, SEQ_LEN, NUM_FEATURES]);
  const res = await session.run({ pose_sequence: tensor });
  const exLogits = Array.from(res.exercise_logits.data);
  const okLogits = Array.from(res.correctness_logits.data);
  const faultLogits = Array.from(res.fault_logits.data);

  const exMax = Math.max(...exLogits);
  const exExps = exLogits.map((v) => Math.exp(v - exMax));
  const exSum = exExps.reduce((a, b) => a + b, 0);
  const exProbs = exExps.map((v) => v / exSum);
  const predExIdx = exProbs.indexOf(Math.max(...exProbs));
  const predExName = refData.exercises[predExIdx];

  const okMax = Math.max(...okLogits);
  const e0 = Math.exp(okLogits[0] - okMax), e1 = Math.exp(okLogits[1] - okMax);
  const okProb = e1 / (e0 + e1);
  const predOk = okProb >= 0.5 ? 1 : 0;
  const faultProbs = faultLogits.map((v) => 1 / (1 + Math.exp(-v)));

  const metrics = computeBiomechanicalMetrics(s.seq);
  const assessment = buildFormAssessment({
    exName: predExName,
    exConfidence: exProbs[predExIdx],
    okProb,
    faultProbs,
    metrics,
    formReference: refData.reference,
  });

  if (predExName === s.ex_name) exCorrect += 1;
  if (s.has_ok) {
    clinTotal += 1;
    if (predOk === s.ok) okCorrect += 1;
  }
  console.log(`true=(${s.ex_name}, ok=${s.ok}) -> pred=(${predExName} ${(exProbs[predExIdx]*100).toFixed(0)}%, form=${assessment.formScore}%, cues=${JSON.stringify(assessment.cues)})`);
}
console.log(`\nE2E ONNX JS Summary: ex=${exCorrect}/${samples.length}, ok=${okCorrect}/${clinTotal}`);
assert.ok(exCorrect >= samples.length * 0.85, 'Expected >= 85% exercise match in ONNX E2E check');
