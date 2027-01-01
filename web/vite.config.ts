import { defineConfig } from 'vite';

// COOP/COEP headers are required for onnxruntime-web threaded WASM
// (SharedArrayBuffer). Production is served by server.js, which sets the same
// headers; these make `npm run dev` work too.
export default defineConfig({
  base: './',
  publicDir: 'public',
  server: {
    port: 8766,
    headers: {
      'Cross-Origin-Opener-Policy': 'same-origin',
      'Cross-Origin-Embedder-Policy': 'require-corp',
    },
  },
  preview: {
    headers: {
      'Cross-Origin-Opener-Policy': 'same-origin',
      'Cross-Origin-Embedder-Policy': 'require-corp',
    },
  },
  build: {
    target: 'es2022',
    sourcemap: false,
  },
});
