import { crossOriginIsolated, sabSupported, simdSupported } from './device';
import { decodeOutput, decodeSSDLite } from './detection';
import { imageToRgb, resizeBilinear } from './image';
import { ONNX_INPUT, ONNX_OUTPUT } from './onnx';

import type { BaseDetection, Detection } from './types';

const INPUT_ELEMS = 3 * 72 * 128;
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
        ort.env.wasm.proxy = true;
        ort.env.logLevel = 'warning';
      })
      .catch((e: unknown) => {
        ortLoad = null;
        throw e;
      });
  }
  return ortLoad;
}

export interface CustomRunner {
  run(chw: Float64Array): Promise<Float32Array>;
  dispose(): void;
}

export async function createCustomRunner(onnx: Uint8Array): Promise<CustomRunner> {
  await initOrt();
  const session = await ort.InferenceSession.create(onnx, {
    executionProviders: ['wasm'],
    graphOptimizationLevel: 'all',
  });
  let disposed = false;
  return {
    async run(chw: Float64Array): Promise<Float32Array> {
      if (disposed) throw new Error('custom runner has been disposed');
      if (chw.length !== INPUT_ELEMS) {
        throw new Error(`custom runner: input has ${chw.length} values, expected ${INPUT_ELEMS}`);
      }
      const f32 = new Float32Array(INPUT_ELEMS);
      for (let i = 0; i < INPUT_ELEMS; i++) f32[i] = chw[i] ?? 0;
      const tensor = new ort.Tensor('float32', f32, [1, 3, 72, 128]);
      const results = await session.run({ [ONNX_INPUT]: tensor });
      const out = results[ONNX_OUTPUT];
      if (!out) throw new Error(`custom runner: session output "${ONNX_OUTPUT}" missing`);
      if (!(out.data instanceof Float32Array)) {
        throw new Error(`custom runner: expected Float32Array output, got ${Object.prototype.toString.call(out.data)}`);
      }
      return out.data;
    },
    dispose(): void {
      if (disposed) return;
      disposed = true;
      void session.release().catch(() => undefined);
    },
  };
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
      const { data, w, h } = imageToRgb(img);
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

/** Preprocess `img` to CHW f64, run the exported ONNX model, decode + NMS. */
export async function detectCustom(
  runner: CustomRunner,
  img: HTMLImageElement,
  nClasses: number,
  conf: number,
): Promise<Detection[]> {
  const { data, w, h } = imageToRgb(img);
  const chw = resizeBilinear(data, w, h);
  const out = await runner.run(chw);
  return decodeOutput(out, nClasses, conf, w, h);
}
