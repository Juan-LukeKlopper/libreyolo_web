import { crossOriginIsolated, sabSupported, simdSupported } from './device';
import { decodeSSDLite } from './detection';
import { cachedImageToRgb } from './image';

import type { BaseDetection } from './types';

const MAX_THREADS = 8;
const BASE_MODEL_PATH = './model/ssdlite_mobilenet_v2_coco.onnx';

let ortLoad: Promise<void> | null = null;

/** Load the UMD onnxruntime-web script on first use and configure its WASM assets. */
function loadOrtScript(): Promise<void> {
  if (typeof ort !== 'undefined') return Promise.resolve();
  return new Promise<void>((resolve, reject) => {
    const script = document.createElement('script');
    script.src = new URL('./vendor/ort.min.js', document.baseURI).href;
    script.async = true;
    script.dataset['ort'] = '1';
    script.onload = () => resolve();
    script.onerror = () =>
      reject(new Error('onnxruntime-web failed to load (vendor/ort.min.js missing)'));
    document.head.appendChild(script);
  });
}

export function initOrt(): Promise<void> {
  if (!ortLoad) {
    ortLoad = loadOrtScript()
      .then(() => {
        if (typeof ort === 'undefined') {
          throw new Error('onnxruntime-web global "ort" is missing after load');
        }
        ort.env.wasm.wasmPaths = new URL('./vendor/', document.baseURI).href;
        ort.env.wasm.simd = simdSupported;
        const hw = typeof navigator !== 'undefined' ? navigator.hardwareConcurrency || 4 : 1;
        ort.env.wasm.numThreads = crossOriginIsolated && sabSupported ? Math.min(hw, MAX_THREADS) : 1;
        ort.env.wasm.proxy = false;
        ort.env.logLevel = 'warning';
      })
      .catch((e: unknown) => {
        ortLoad = null;
        throw e;
      });
  }
  return ortLoad;
}

export interface BaseRunner {
  detect(img: HTMLImageElement): Promise<BaseDetection[]>;
  dispose(): void;
}

export async function createBaseRunner(): Promise<BaseRunner> {
  await initOrt();
  const url = new URL(BASE_MODEL_PATH, document.baseURI).href;
  const session = await ort.InferenceSession.create(url, {
    executionProviders: ['wasm'],
    graphOptimizationLevel: 'all',
  });
  let disposed = false;
  return {
    async detect(img: HTMLImageElement): Promise<BaseDetection[]> {
      if (disposed) throw new Error('base runner has been disposed');
      const { data, w, h } = cachedImageToRgb(img);
      const tensor = new ort.Tensor('uint8', data, [1, h, w, 3]);
      const results = await session.run({ 'image_tensor:0': tensor });
      return decodeSSDLite(results);
    },
    dispose(): void {
      if (disposed) return;
      disposed = true;
      void session.release().catch(() => undefined);
    },
  };
}
