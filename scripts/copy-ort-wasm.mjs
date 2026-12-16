import fs from 'node:fs';
import path from 'node:path';

const srcDir = path.resolve('node_modules/onnxruntime-web/dist');
const dstDir = path.resolve('public/ort-wasm');
const files = [
  'ort-wasm-simd-threaded.wasm',
  'ort-wasm-simd-threaded.mjs',
];

fs.mkdirSync(dstDir, { recursive: true });
for (const file of files) {
  const from = path.join(srcDir, file);
  const to = path.join(dstDir, file);
  if (fs.existsSync(from)) {
    fs.copyFileSync(from, to);
  }
}
