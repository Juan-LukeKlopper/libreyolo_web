import { crossOriginIsolated, sabSupported, simdSupported } from './device';
import { decodeOutput, decodeSSDLite } from './detection';
import { imageToRgb, resizeBilinear } from './image';
import { ONNX_INPUT, ONNX_OUTPUT } from './onnx';

import type { InferenceSession } from 'onnxruntime-web';
import type { BaseDetection, Detection } from './types';

const INPUT_ELEMS = 3 * 72 * 128;
const MAX_THREADS = 8;
const BASE_MODEL_PATH = './model/ssdlite_mobilenet_v2_coco.onnx';
const BUNDLE_WEBGPU = './vendor/ort.min.js';
const BUNDLE_WASM = './vendor/ort.wasm.min.js';

export type ExecutionProvider = 'webgpu' | 'wasm';

let webgpuProbe: Promise<boolean> | null = null;
let ortLoad: Promise<void> | null = null;
let webgpuBundle = false;

interface GpuLike {
  requestAdapter(): Promise<unknown>;
}

/** Runtime WebGPU feature detection: API present and an adapter can be acquired. */
export function hasWebGpu(): Promise<boolean> {
  if (!webgpuProbe) {
    webgpuProbe = (async () => {
      try {
        const nav = navigator as Navigator & { gpu?: GpuLike };
        if (!nav.gpu) return false;
        return Boolean(await nav.gpu.requestAdapter());
      } catch {
        return false;
      }
    })();
  }
  return webgpuProbe;
}

function loadOrtScript(src: string): Promise<void> {
  if (typeof ort !== 'undefined') return Promise.resolve();
  return new Promise<void>((resolve, reject) => {
    const script = document.createElement('script');
    script.src = new URL(src, document.baseURI).href;
    script.async = true;
    script.dataset['ort'] = '1';
    script.onload = () => resolve();
    script.onerror = () => {
      script.remove();
      reject(new Error(`onnxruntime-web failed to load (${src} missing)`));
    };
    document.head.appendChild(script);
  });
}

/**
 * Load the onnxruntime-web UMD bundle on first use and configure its WASM
 * assets. WebGPU-capable browsers get the bundle that includes the WebGPU EP;
 * everything else gets the smaller WASM-only bundle.
 */
export function initOrt(): Promise<void> {
  if (!ortLoad) {
    ortLoad = (async () => {
      const wantWebgpu = await hasWebGpu();
      webgpuBundle = wantWebgpu;
      if (typeof ort === 'undefined') {
        try {
          await loadOrtScript(wantWebgpu ? BUNDLE_WEBGPU : BUNDLE_WASM);
        } catch (e) {
          if (!wantWebgpu) throw e;
          webgpuBundle = false;
          await loadOrtScript(BUNDLE_WASM);
        }
      }
      if (typeof ort === 'undefined') {
        throw new Error('onnxruntime-web global "ort" is missing after load');
      }
      ort.env.wasm.wasmPaths = new URL('./vendor/', document.baseURI).href;
      ort.env.wasm.simd = simdSupported;
      const hw = typeof navigator !== 'undefined' ? navigator.hardwareConcurrency || 4 : 1;
      ort.env.wasm.numThreads = crossOriginIsolated && sabSupported ? Math.min(hw, MAX_THREADS) : 1;
      ort.env.wasm.proxy = true;
      ort.env.logLevel = 'warning';
    })().catch((e: unknown) => {
      ortLoad = null;
      throw e;
    });
  }
  return ortLoad;
}

export interface OrtSession {
  session: InferenceSession;
  backend: ExecutionProvider;
}

/**
 * Create a session with `prefer`, falling back to WASM when the WebGPU EP is
 * unavailable or session creation throws. `backend` reports what was used.
 */
export async function createOrtSession(
  model: string | Uint8Array,
  prefer: ExecutionProvider,
): Promise<OrtSession> {
  await initOrt();
  const create = (
    providers: ExecutionProvider[],
  ): Promise<InferenceSession> =>
    typeof model === 'string'
      ? ort.InferenceSession.create(model, {
          executionProviders: providers,
          graphOptimizationLevel: 'all',
        })
      : ort.InferenceSession.create(model, {
          executionProviders: providers,
          graphOptimizationLevel: 'all',
        });
  if (prefer === 'webgpu' && webgpuBundle) {
    try {
      const session = await create(['webgpu']);
      return { session, backend: 'webgpu' };
    } catch (e) {
      console.warn('WebGPU session failed; falling back to WASM', e);
    }
  }
  const session = await create(['wasm']);
  return { session, backend: 'wasm' };
}

export function providerLabel(backend: ExecutionProvider): string {
  return backend === 'webgpu' ? 'WebGPU' : 'WASM';
}

export interface CustomRunner {
  run(chw: Float64Array): Promise<Float32Array>;
  dispose(): void;
}

export async function createCustomRunner(onnx: Uint8Array): Promise<CustomRunner> {
  const { session } = await createOrtSession(onnx, 'wasm');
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
  readonly backend: ExecutionProvider;
  detect(img: HTMLImageElement): Promise<BaseDetection[]>;
  dispose(): void;
}

/**
 * SSDLite base runner. Kept on the WASM EP: on the audit's Intel Arc B580
 * WebGPU ran it at 909 ms vs 29 ms on WASM (its graph interleaves convs with
 * CPU-only shape ops), so WebGPU is only worth enabling for LibreYOLO26.
 */
export async function createBaseRunner(): Promise<BaseRunner> {
  const url = new URL(BASE_MODEL_PATH, document.baseURI).href;
  const { session, backend } = await createOrtSession(url, 'wasm');
  let disposed = false;
  return {
    backend,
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
