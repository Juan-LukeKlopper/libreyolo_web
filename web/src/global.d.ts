// onnxruntime-web 1.16.3 is loaded as a UMD global (public/vendor/ort.min.js)
// so the four-WASM-binary selection logic stays intact. Type the value from the
// official package instead of hand-writing the API surface. Type positions
// import the class types directly (see ort.ts).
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
