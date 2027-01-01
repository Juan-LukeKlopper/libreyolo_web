export interface DectWasm {
  weightCount(nClasses: number): number;
  init(seed: number, nClasses: number): void;
  getWeights(): Float64Array;
  setWeights(w: Float64Array): void;
  forward(img: Float64Array): Float64Array;
  trainStep(
    imgs: Float64Array,
    objs: Float64Array,
    cls: Int32Array,
    box: Float64Array,
    batchN: number,
    lr: number,
  ): number;
  evalLoss(imgs: Float64Array, objs: Float64Array, cls: Int32Array, box: Float64Array, batchN: number): number;
  /** Loss + gradients (no weight update) with explicit loss denominators. */
  gradAccum(
    imgs: Float64Array,
    objs: Float64Array,
    cls: Int32Array,
    box: Float64Array,
    batchN: number,
    denomObj: number,
    pF: number,
  ): number;
  /** Copy the canonical f64 gradient vector from the last gradAccum/trainStep. */
  getGrads(): Float64Array;
  /** Apply one Adam update from canonical f64 gradients. */
  applyGrads(grads: Float64Array, lr: number): void;
}

const IMG_W = 128;
const IMG_H = 72;
const IMG_CHANNELS = 3;
const IMG_ELEMS = IMG_CHANNELS * IMG_H * IMG_W; // 27648
const GRID_W = 16;
const GRID_H = 9;
const GRID_CELLS = GRID_W * GRID_H; // 144
const BOX_ELEMS = GRID_CELLS * 4; // 576

const IS_LITTLE_ENDIAN = new Uint8Array(new Uint16Array([1]).buffer)[0] === 1;

type WasmFn = (...args: number[]) => number;

function exportFn(exports: WebAssembly.Exports, name: string): WasmFn {
  const value = exports[name];
  if (typeof value !== 'function') {
    throw new Error(`dect_wasm.wasm: missing exported function "${name}"`);
  }
  return value as WasmFn;
}

function requireLength(name: string, actual: number, expected: number): void {
  if (actual !== expected) {
    throw new Error(`dect wasm: ${name} length ${actual}, expected ${expected}`);
  }
}

function assertBatch(batchN: number): void {
  if (!Number.isInteger(batchN) || batchN <= 0) {
    throw new Error(`dect wasm: invalid batch size ${batchN}`);
  }
}

function viewBytes(view: Float64Array | Int32Array): Uint8Array {
  if (IS_LITTLE_ENDIAN) {
    return new Uint8Array(view.buffer, view.byteOffset, view.byteLength);
  }
  // Big-endian hosts: re-encode to little-endian explicitly.
  const out = new Uint8Array(view.byteLength);
  const dv = new DataView(out.buffer);
  if (view instanceof Float64Array) {
    for (let i = 0; i < view.length; i++) dv.setFloat64(i * 8, view[i] ?? 0, true);
  } else {
    for (let i = 0; i < view.length; i++) dv.setInt32(i * 4, view[i] ?? 0, true);
  }
  return out;
}

class WasmHeap {
  private readonly live: { ptr: number; bytes: number }[] = [];

  constructor(
    private readonly memory: WebAssembly.Memory,
    private readonly allocFn: (bytes: number) => number,
    private readonly deallocFn: (ptr: number, bytes: number) => void,
  ) {}

  /** Allocate `bytes` in wasm memory (all allocations are released by `releaseAll`). */
  alloc(bytes: number): number {
    if (bytes <= 0) throw new Error(`dect wasm: invalid allocation size ${bytes}`);
    const ptr = this.allocFn(bytes) >>> 0;
    if (ptr === 0) throw new Error(`dect wasm: allocation of ${bytes} bytes failed`);
    this.live.push({ ptr, bytes });
    return ptr;
  }

  /** Copy a typed array's little-endian bytes into wasm memory at `ptr`. */
  write(ptr: number, data: Float64Array | Int32Array): void {
    const src = viewBytes(data);
    const dst = new Uint8Array(this.memory.buffer, ptr, src.byteLength);
    dst.set(src);
  }

  /** Read `count` little-endian f64 values from wasm memory as a fresh Float64Array. */
  readF64(ptr: number, count: number): Float64Array {
    if (IS_LITTLE_ENDIAN && ptr % 8 === 0) {
      return new Float64Array(this.memory.buffer, ptr, count).slice();
    }
    const out = new Float64Array(count);
    const dv = new DataView(this.memory.buffer, ptr, count * 8);
    for (let i = 0; i < count; i++) out[i] = dv.getFloat64(i * 8, true);
    return out;
  }

  releaseAll(): void {
    for (let i = this.live.length - 1; i >= 0; i--) {
      const entry = this.live[i];
      if (entry) this.deallocFn(entry.ptr, entry.bytes);
    }
    this.live.length = 0;
  }
}

export async function loadWasm(url?: string): Promise<DectWasm> {
  const target = url ?? wasmUrl();
  const res = await fetch(target);
  if (!res.ok) {
    throw new Error(`Failed to load dect_wasm.wasm from ${target} (HTTP ${res.status})`);
  }
  const bytes = await res.arrayBuffer();
  let instance: WebAssembly.Instance;
  try {
    const result = await WebAssembly.instantiate(bytes, {});
    instance = result.instance;
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    throw new Error(`Failed to instantiate dect_wasm.wasm: ${msg}`, { cause: err });
  }

  const exports = instance.exports;
  const memoryExport = exports['memory'];
  if (!(memoryExport instanceof WebAssembly.Memory)) {
    throw new Error('dect_wasm.wasm: missing exported "memory"');
  }
  const memory = memoryExport;

  const allocFn = exportFn(exports, 'alloc');
  const deallocFn = exportFn(exports, 'dealloc');
  const weightCountFn = exportFn(exports, 'weight_count');
  const initFn = exportFn(exports, 'init');
  const getWeightsFn = exportFn(exports, 'get_weights');
  const setWeightsFn = exportFn(exports, 'set_weights');
  const forwardFn = exportFn(exports, 'forward');
  const trainStepFn = exportFn(exports, 'train_step');
  const evalLossFn = exportFn(exports, 'eval_loss');
  const gradAccumFn = exportFn(exports, 'grad_accum');
  const getGradsFn = exportFn(exports, 'get_grads');
  const applyGradsFn = exportFn(exports, 'apply_grads');

  const heap = new WasmHeap(
    memory,
    (n) => allocFn(n),
    (ptr, n) => {
      deallocFn(ptr, n);
    },
  );

  let currentClasses = 0;

  const requireInitialised = (): number => {
    if (currentClasses <= 0) {
      throw new Error('dect wasm: init(seed, nClasses) must be called first');
    }
    return currentClasses;
  };

  const api: DectWasm = {
    weightCount(nClasses: number): number {
      if (!Number.isInteger(nClasses) || nClasses < 0) {
        throw new Error(`dect wasm: invalid nClasses ${nClasses}`);
      }
      return weightCountFn(nClasses) >>> 0;
    },

    init(seed: number, nClasses: number): void {
      if (!Number.isInteger(nClasses) || nClasses <= 0) {
        throw new Error(`dect wasm: invalid nClasses ${nClasses}`);
      }
      if (!Number.isFinite(seed)) throw new Error(`dect wasm: invalid seed ${seed}`);
      initFn(seed >>> 0, nClasses);
      currentClasses = nClasses;
    },

    getWeights(): Float64Array {
      const nClasses = requireInitialised();
      const wc = weightCountFn(nClasses) >>> 0;
      try {
        const ptr = heap.alloc(wc * 8);
        getWeightsFn(ptr);
        return heap.readF64(ptr, wc);
      } finally {
        heap.releaseAll();
      }
    },

    setWeights(w: Float64Array): void {
      const nClasses = requireInitialised();
      const wc = weightCountFn(nClasses) >>> 0;
      requireLength('weights', w.length, wc);
      try {
        const ptr = heap.alloc(wc * 8);
        heap.write(ptr, w);
        setWeightsFn(ptr);
      } finally {
        heap.releaseAll();
      }
    },

    forward(img: Float64Array): Float64Array {
      const nClasses = requireInitialised();
      requireLength('forward input', img.length, IMG_ELEMS);
      const outLen = (5 + nClasses) * GRID_CELLS;
      try {
        const inPtr = heap.alloc(IMG_ELEMS * 8);
        const outPtr = heap.alloc(outLen * 8);
        heap.write(inPtr, img);
        forwardFn(inPtr, outPtr);
        return heap.readF64(outPtr, outLen);
      } finally {
        heap.releaseAll();
      }
    },

    trainStep(
      imgs: Float64Array,
      objs: Float64Array,
      cls: Int32Array,
      box: Float64Array,
      batchN: number,
      lr: number,
    ): number {
      requireInitialised();
      assertBatch(batchN);
      requireLength('imgs', imgs.length, batchN * IMG_ELEMS);
      requireLength('objs', objs.length, batchN * GRID_CELLS);
      requireLength('cls', cls.length, batchN * GRID_CELLS);
      requireLength('box', box.length, batchN * BOX_ELEMS);
      if (!Number.isFinite(lr) || lr < 0) throw new Error(`dect wasm: invalid learning rate ${lr}`);
      try {
        const pImgs = heap.alloc(batchN * IMG_ELEMS * 8);
        const pObjs = heap.alloc(batchN * GRID_CELLS * 8);
        const pCls = heap.alloc(batchN * GRID_CELLS * 4);
        const pBox = heap.alloc(batchN * BOX_ELEMS * 8);
        heap.write(pImgs, imgs);
        heap.write(pObjs, objs);
        heap.write(pCls, cls);
        heap.write(pBox, box);
        return Number(trainStepFn(pImgs, pObjs, pCls, pBox, batchN, lr));
      } finally {
        heap.releaseAll();
      }
    },

    evalLoss(
      imgs: Float64Array,
      objs: Float64Array,
      cls: Int32Array,
      box: Float64Array,
      batchN: number,
    ): number {
      requireInitialised();
      assertBatch(batchN);
      requireLength('imgs', imgs.length, batchN * IMG_ELEMS);
      requireLength('objs', objs.length, batchN * GRID_CELLS);
      requireLength('cls', cls.length, batchN * GRID_CELLS);
      requireLength('box', box.length, batchN * BOX_ELEMS);
      try {
        const pImgs = heap.alloc(batchN * IMG_ELEMS * 8);
        const pObjs = heap.alloc(batchN * GRID_CELLS * 8);
        const pCls = heap.alloc(batchN * GRID_CELLS * 4);
        const pBox = heap.alloc(batchN * BOX_ELEMS * 8);
        heap.write(pImgs, imgs);
        heap.write(pObjs, objs);
        heap.write(pCls, cls);
        heap.write(pBox, box);
        return Number(evalLossFn(pImgs, pObjs, pCls, pBox, batchN));
      } finally {
        heap.releaseAll();
      }
    },

    gradAccum(
      imgs: Float64Array,
      objs: Float64Array,
      cls: Int32Array,
      box: Float64Array,
      batchN: number,
      denomObj: number,
      pF: number,
    ): number {
      requireInitialised();
      if (!Number.isInteger(batchN) || batchN < 0) {
        throw new Error(`dect wasm: invalid batch size ${batchN}`);
      }
      requireLength('imgs', imgs.length, batchN * IMG_ELEMS);
      requireLength('objs', objs.length, batchN * GRID_CELLS);
      requireLength('cls', cls.length, batchN * GRID_CELLS);
      requireLength('box', box.length, batchN * BOX_ELEMS);
      if (!Number.isFinite(denomObj) || denomObj <= 0) {
        throw new Error(`dect wasm: invalid denomObj ${denomObj}`);
      }
      if (!Number.isFinite(pF) || pF < 0) {
        throw new Error(`dect wasm: invalid positive count ${pF}`);
      }
      try {
        const pImgs = heap.alloc(Math.max(1, batchN) * IMG_ELEMS * 8);
        const pObjs = heap.alloc(Math.max(1, batchN) * GRID_CELLS * 8);
        const pCls = heap.alloc(Math.max(1, batchN) * GRID_CELLS * 4);
        const pBox = heap.alloc(Math.max(1, batchN) * BOX_ELEMS * 8);
        if (batchN > 0) {
          heap.write(pImgs, imgs);
          heap.write(pObjs, objs);
          heap.write(pCls, cls);
          heap.write(pBox, box);
        }
        return Number(gradAccumFn(pImgs, pObjs, pCls, pBox, batchN, denomObj, pF));
      } finally {
        heap.releaseAll();
      }
    },

    getGrads(): Float64Array {
      const nClasses = requireInitialised();
      const wc = weightCountFn(nClasses) >>> 0;
      try {
        const ptr = heap.alloc(wc * 8);
        getGradsFn(ptr);
        return heap.readF64(ptr, wc);
      } finally {
        heap.releaseAll();
      }
    },

    applyGrads(grads: Float64Array, lr: number): void {
      const nClasses = requireInitialised();
      const wc = weightCountFn(nClasses) >>> 0;
      requireLength('grads', grads.length, wc);
      if (!Number.isFinite(lr) || lr < 0) throw new Error(`dect wasm: invalid learning rate ${lr}`);
      try {
        const ptr = heap.alloc(wc * 8);
        heap.write(ptr, grads);
        applyGradsFn(ptr, lr);
      } finally {
        heap.releaseAll();
      }
    },
  };

  return api;
}

/** Default location of the kernel's wasm binary. */
export function wasmUrl(): string {
  return new URL('./dect_wasm.wasm', document.baseURI).href;
}

/** Encode f64 weights as standard base64 of little-endian byte representation. */
export function encodeWeightsB64(w: Float64Array): string {
  const bytes = new Uint8Array(w.length * 8);
  const dv = new DataView(bytes.buffer);
  for (let i = 0; i < w.length; i++) dv.setFloat64(i * 8, w[i] ?? 0, true);
  const CHUNK = 0x8000;
  let binary = '';
  for (let off = 0; off < bytes.length; off += CHUNK) {
    const end = Math.min(off + CHUNK, bytes.length);
    let part = '';
    for (let i = off; i < end; i++) part += String.fromCharCode(bytes[i] ?? 0);
    binary += part;
  }
  return btoa(binary);
}

/** Decode base64 little-endian f64 bytes into `weightCount` weights. */
export function decodeWeightsB64(b64: string, weightCount: number): Float64Array {
  if (!Number.isInteger(weightCount) || weightCount < 0) {
    throw new Error(`decodeWeightsB64: invalid weightCount ${weightCount}`);
  }
  const clean = b64.replace(/\s+/g, '');
  let binary: string;
  try {
    binary = atob(clean);
  } catch {
    throw new Error('decodeWeightsB64: invalid base64 string');
  }
  const expected = weightCount * 8;
  if (binary.length !== expected) {
    throw new Error(
      `decodeWeightsB64: decoded ${binary.length} bytes, expected ${expected} (weightCount=${weightCount})`,
    );
  }
  const bytes = new Uint8Array(expected);
  for (let i = 0; i < expected; i++) bytes[i] = binary.charCodeAt(i) & 0xff;
  const dv = new DataView(bytes.buffer);
  const out = new Float64Array(weightCount);
  for (let i = 0; i < weightCount; i++) out[i] = dv.getFloat64(i * 8, true);
  return out;
}
