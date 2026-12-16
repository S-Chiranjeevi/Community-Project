import { defineConfig } from 'vite';
export default defineConfig({
  assetsInclude: ['**/*.wasm', '**/*.onnx'],
  server: {
    proxy: { '/api': 'http://localhost:3000' }
  }
});
