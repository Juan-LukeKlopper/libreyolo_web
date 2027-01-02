// onnxruntime-web 1.31.1 is loaded as a UMD global: public/vendor/ort.min.js
// (WASM + WebGPU EP) when WebGPU is available, otherwise the leaner
// public/vendor/ort.wasm.min.js. Type the value from the official package
// instead of hand-writing the API surface. Type positions import the class
// types directly (see ort.ts).
declare global {
  const ort: typeof import('onnxruntime-web');

  interface Window {
    // Injected into index.html by server.js; absent on a static deploy.
    __DECT_SERVER__?: boolean;
  }

  // Chrome-only device-memory API; absent on Firefox/Safari.
  interface Navigator {
    readonly deviceMemory?: number;
  }
}

export {};
