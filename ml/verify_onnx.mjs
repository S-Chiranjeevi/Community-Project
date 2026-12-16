import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import ort from 'onnxruntime-web';
import {
  computeSequenceFeatures,
  SEQ_LEN,
  NUM_FEATURES,
} from '../src/poseFeatures.js';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const modelPath = path.join(root, 'public/models/rehab_form_model.onnx');
const refPath = path.join(root, 'public/models/form_reference.json');
assert.ok(fs.existsSync(modelPath), 'Missing public/models/rehab_form_model.onnx');
assert.ok(fs.existsSync(refPath), 'Missing public/models/form_reference.json');

const refData = JSON.parse(fs.readFileSync(refPath, 'utf8'));
assert.ok(Array.isArray(refData.exercises) && refData.exercises.length > 0, 'Missing exercise labels.');
assert.ok(Array.isArray(refData.faults) && refData.faults.length > 0, 'Missing form-fault labels.');

// Exercise the deployed model without requiring private training archives. This is a
// compatibility/runtime smoke check only; it does not measure classification accuracy.
const session = await ort.InferenceSession.create(modelPath);
assert.ok(session.inputNames.includes('pose_sequence'), `Unexpected ONNX inputs: ${session.inputNames.join(', ')}`);

const clip = Array.from({ length: SEQ_LEN }, (_, t) => {
  const phase = (t / Math.max(1, SEQ_LEN - 1)) * Math.PI * 2;
  return [
    [0, 0, 0], [0, 0.45, 0], [0, 0.85, 0], [0, 1.05, 0],
    [0.22, 0.82, 0], [0.35, 0.63, 0], [0.42, 0.43 + 0.12 * Math.sin(phase), 0.03],
    [-0.22, 0.82, 0], [-0.35, 0.63, 0], [-0.42, 0.43 - 0.12 * Math.sin(phase), 0.03],
    [0.15, 0, 0], [0.15, -0.48, 0], [0.15, -0.92, 0],
    [-0.15, 0, 0], [-0.15, -0.48, 0], [-0.15, -0.92, 0],
  ];
});

const features = computeSequenceFeatures(clip);
assert.equal(features.length, SEQ_LEN * NUM_FEATURES, 'Unexpected feature vector shape.');
assert.ok([...features].every(Number.isFinite), 'Pose feature vector contains a non-finite value.');

const input = new ort.Tensor('float32', features, [1, SEQ_LEN, NUM_FEATURES]);
const outputs = await session.run({ pose_sequence: input });
assert.equal(outputs.exercise_logits?.dims?.[1], refData.exercises.length, 'Exercise output does not match the label list.');
assert.equal(outputs.correctness_logits?.dims?.[1], 2, 'Correctness output must contain two classes.');
assert.equal(outputs.fault_logits?.dims?.[1], refData.faults.length, 'Fault output does not match the label list.');
for (const [name, tensor] of Object.entries(outputs)) {
  assert.ok([...tensor.data].every(Number.isFinite), `${name} contains a non-finite score.`);
}

await session.release();
console.log(`ONNX runtime smoke passed: ${refData.exercises.length} exercise classes, ${refData.faults.length} fault outputs, ${SEQ_LEN}×${NUM_FEATURES} input. Accuracy was not evaluated.`);
