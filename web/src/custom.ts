import { decodeOutput } from './detection';
import { cachedChw, cachedImageToRgb } from './image';
import { loadWasm } from './wasm';

import type { Detection } from './types';

/** dect-nano custom detector running in the Rust/WASM kernel (no ONNX Runtime). */
export interface CustomRunner {
  run(chw: Float64Array): Promise<Float64Array | Float32Array>;
  dispose(): void;
}

export async function createCustomRunner(
  weights: Float64Array,
  nClasses: number,
): Promise<CustomRunner> {
  const wasm = await loadWasm();
  wasm.init(0, nClasses);
  wasm.setWeights(weights);
  let disposed = false;
  return {
    async run(chw: Float64Array): Promise<Float64Array | Float32Array> {
      if (disposed) throw new Error('custom runner has been disposed');
      return wasm.forward(chw);
    },
    dispose(): void {
      disposed = true;
    },
  };
}

/** Preprocess (cached) -> Rust kernel forward -> decode + NMS. */
export async function detectCustom(
  runner: CustomRunner,
  img: HTMLImageElement,
  nClasses: number,
  conf: number,
): Promise<Detection[]> {
  const { w, h } = cachedImageToRgb(img);
  const chw = cachedChw(img);
  const out = await runner.run(chw);
  return decodeOutput(out, nClasses, conf, w, h);
}
