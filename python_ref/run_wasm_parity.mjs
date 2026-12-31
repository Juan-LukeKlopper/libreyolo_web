#!/usr/bin/env node
// Node ESM parity runner for the dect WASM kernel. No dependencies.
//
// Usage:
//   node python_ref/run_wasm_parity.mjs train  <fixture.json> [out.json] [--wasm <path>]
//   node python_ref/run_wasm_parity.mjs        <fixture.json> [out.json] [--wasm <path>]
//   node python_ref/run_wasm_parity.mjs resize <resize_fixture.json> [out.json]
//
// train fixture JSON (produced by python_ref/parity_check.py):
//   {
//     "seed": 0, "n_classes": 2, "epochs": 3, "batch": 2, "lr": 0.001,
//     "images_b64": ["<base64 of 3*72*128 little-endian f64>", ...],
//     "targets": [{"obj": [144 floats], "cls": [144 ints], "box": [576 floats]}, ...]
//   }
// Output JSON: {"losses": [per-step losses...], "weights": [f64...],
//               "weight_count": N}
//
// resize fixture JSON: {"w": Win, "h": Hin, "rgb_b64": "<base64 RGB u8>"}
// Output JSON: {"chw": [3*72*128 numbers]} in CHW layout (c*72 + y)*128 + x.
//
// The WASM path defaults to ../web/public/dect_wasm.wasm relative to this
// script (i.e. /home/jl/dect/web/public/dect_wasm.wasm), overridable via
// --wasm <path>, `--wasm=<path>` or env DECT_WASM.
//
// Deterministic loop implemented identically to python_ref/dect_ref.py:
//   init(seed, nClasses); shuffle state = u32(seed) ^ 0xA5A5A5A5 (continuing
//   xorshift32 across epochs); each epoch Fisher-Yates i=n-1..1 with
//   j = next() % (i+1); batches of `batch` in shuffled order (last partial);
//   wasm train_step per batch with the fixture's precomputed targets.

import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const DEFAULT_WASM = path.resolve(HERE, '..', 'web', 'public', 'dect_wasm.wasm');

export const INPUT_W = 128;
export const INPUT_H = 72;
export const INPUT_CHW = 3 * INPUT_H * INPUT_W; // 27648
export const NUM_CELLS = 16 * 9; // 144
export const BOX_VEC = 4 * NUM_CELLS; // 576

// --------------------------------------------------------------------- PRNG
export class XorShift32 {
  constructor(seed) {
    let s = Number(seed) >>> 0;
    if (s === 0) s = 0x1f123bb5;
    this.state = s >>> 0;
  }

  next() {
    let x = this.state >>> 0;
    x = (x ^ (x << 13)) >>> 0;
    x = (x ^ (x >>> 17)) >>> 0;
    x = (x ^ (x << 5)) >>> 0;
    this.state = x;
    return x;
  }

  u() {
    return this.next() / 4294967296.0;
  }
}

export function makeShuffleRng(seed) {
  return new XorShift32(((Number(seed) >>> 0) ^ 0xa5a5a5a5) >>> 0);
}

export function shuffleIndices(n, rng) {
  const arr = new Array(n);
  for (let i = 0; i < n; i++) arr[i] = i;
  for (let i = n - 1; i >= 1; i--) {
    const j = rng.next() % (i + 1);
    const t = arr[i];
    arr[i] = arr[j];
    arr[j] = t;
  }
  return arr;
}

// ------------------------------------------------------------ bilinear resize
// Exact CONTRACT.md section 1 formula (pixel-centre bilinear, f64, /255, CHW).
export function resizeBilinear(rgbU8, Win, Hin) {
  const Wout = INPUT_W;
  const Hout = INPUT_H;
  if (rgbU8.length !== Win * Hin * 3) {
    throw new Error(
      `rgb buffer length ${rgbU8.length} != Win*Hin*3 = ${Win * Hin * 3}`
    );
  }
  const out = new Float64Array(3 * Hout * Wout);

  const x0s = new Int32Array(Wout);
  const x1s = new Int32Array(Wout);
  const dxs = new Float64Array(Wout);
  for (let x = 0; x < Wout; x++) {
    let fx = ((x + 0.5) * Win) / Wout - 0.5;
    if (fx < 0) fx = 0;
    if (fx > Win - 1) fx = Win - 1;
    const x0 = Math.floor(fx);
    x0s[x] = x0;
    x1s[x] = Math.min(x0 + 1, Win - 1);
    dxs[x] = fx - x0;
  }
  const y0s = new Int32Array(Hout);
  const y1s = new Int32Array(Hout);
  const dys = new Float64Array(Hout);
  for (let y = 0; y < Hout; y++) {
    let fy = ((y + 0.5) * Hin) / Hout - 0.5;
    if (fy < 0) fy = 0;
    if (fy > Hin - 1) fy = Hin - 1;
    const y0 = Math.floor(fy);
    y0s[y] = y0;
    y1s[y] = Math.min(y0 + 1, Hin - 1);
    dys[y] = fy - y0;
  }

  for (let y = 0; y < Hout; y++) {
    const y0 = y0s[y];
    const y1 = y1s[y];
    const dy = dys[y];
    for (let x = 0; x < Wout; x++) {
      const x0 = x0s[x];
      const x1 = x1s[x];
      const dx = dxs[x];
      const i00 = (y0 * Win + x0) * 3;
      const i01 = (y0 * Win + x1) * 3;
      const i10 = (y1 * Win + x0) * 3;
      const i11 = (y1 * Win + x1) * 3;
      for (let c = 0; c < 3; c++) {
        const v =
          (1 - dy) * ((1 - dx) * rgbU8[i00 + c] + dx * rgbU8[i01 + c]) +
          dy * ((1 - dx) * rgbU8[i10 + c] + dx * rgbU8[i11 + c]);
        out[(c * Hout + y) * Wout + x] = v / 255;
      }
    }
  }
  return out;
}

// ------------------------------------------------------------------- helpers
function f64FromB64(b64) {
  const buf = Buffer.from(b64, 'base64');
  if (buf.length % 8 !== 0) throw new Error('f64 base64 payload not multiple of 8');
  const n = buf.length / 8;
  const out = new Float64Array(n);
  const dv = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
  for (let i = 0; i < n; i++) out[i] = dv.getFloat64(i * 8, true);
  return out;
}

function bytesFromB64(b64) {
  return Buffer.from(b64, 'base64');
}

function writeOutput(outPath, text) {
  if (outPath) fs.writeFileSync(outPath, text);
  else process.stdout.write(text + '\n');
}

// ------------------------------------------------------------------ wasm ABI
async function instantiateWasm(wasmPath) {
  if (!fs.existsSync(wasmPath)) {
    throw new Error(`wasm file not found: ${wasmPath}`);
  }
  const bytes = fs.readFileSync(wasmPath);
  const { instance } = await WebAssembly.instantiate(bytes, {});
  const ex = instance.exports;
  const required = [
    'memory',
    'alloc',
    'dealloc',
    'weight_count',
    'init',
    'get_weights',
    'train_step',
  ];
  for (const name of required) {
    if (!(name in ex)) {
      throw new Error(`wasm module is missing export "${name}"`);
    }
  }
  return ex;
}

// Allocate an 8-byte aligned region of wasm memory (Rust's u8 Vec alignment
// is only 1 in theory, so we round up and keep the raw pointer for dealloc).
function allocAligned(ex, bytes) {
  const raw = ex.alloc(bytes + 8) >>> 0;
  const ptr = ((raw + 7) & ~7) >>> 0;
  return { raw, ptr, rawBytes: bytes + 8 };
}

function freeAligned(ex, a) {
  ex.dealloc(a.raw, a.rawBytes);
}

function writeF64(ex, a, values) {
  const view = new Float64Array(ex.memory.buffer, a.ptr, values.length);
  view.set(values);
}

function writeI32(ex, a, values) {
  const view = new Int32Array(ex.memory.buffer, a.ptr, values.length);
  view.set(values);
}

function readF64(ex, a, length) {
  const view = new Float64Array(ex.memory.buffer, a.ptr, length);
  return Array.from(view);
}

// --------------------------------------------------------------------- train
async function runTrain(fixture, wasmPath) {
  const seed = Number(fixture.seed ?? 0) >>> 0;
  const nClasses = Number(fixture.n_classes ?? 2);
  const epochs = Number(fixture.epochs ?? 3);
  const batch = Number(fixture.batch ?? 2);
  const lr = Number(fixture.lr ?? 0.001);
  const imagesB64 = fixture.images_b64;
  const targetsIn = fixture.targets;
  if (!Array.isArray(imagesB64) || !Array.isArray(targetsIn)) {
    throw new Error('train fixture needs images_b64[] and targets[]');
  }
  const n = imagesB64.length;
  if (targetsIn.length !== n) throw new Error('images_b64/targets length mismatch');

  const images = imagesB64.map((b64, i) => {
    const a = f64FromB64(b64);
    if (a.length !== INPUT_CHW) {
      throw new Error(`image ${i} has ${a.length} values, expected ${INPUT_CHW}`);
    }
    return a;
  });
  const targets = targetsIn.map((t, i) => {
    const obj = Float64Array.from(t.obj);
    const cls = Int32Array.from(t.cls);
    const box = Float64Array.from(t.box);
    if (obj.length !== NUM_CELLS || cls.length !== NUM_CELLS || box.length !== BOX_VEC) {
      throw new Error(`target ${i} has wrong lengths`);
    }
    return { obj, cls, box };
  });

  const ex = await instantiateWasm(wasmPath);
  const wc = ex.weight_count(nClasses) >>> 0;
  if (wc !== 6032 + 33 * (5 + nClasses)) {
    throw new Error(
      `wasm weight_count(${nClasses}) = ${wc}, expected ${6032 + 33 * (5 + nClasses)}`
    );
  }

  ex.init(seed, nClasses);

  const rng = makeShuffleRng(seed);
  const losses = [];

  for (let e = 0; e < epochs; e++) {
    const order = shuffleIndices(n, rng);
    for (let start = 0; start < n; start += batch) {
      const idxs = order.slice(start, start + batch);
      const bn = idxs.length;
      if (bn === 0) continue;

      const imgsFlat = new Float64Array(bn * INPUT_CHW);
      const objsFlat = new Float64Array(bn * NUM_CELLS);
      const clsFlat = new Int32Array(bn * NUM_CELLS);
      const boxFlat = new Float64Array(bn * BOX_VEC);
      for (let k = 0; k < bn; k++) {
        const idx = idxs[k];
        imgsFlat.set(images[idx], k * INPUT_CHW);
        objsFlat.set(targets[idx].obj, k * NUM_CELLS);
        clsFlat.set(targets[idx].cls, k * NUM_CELLS);
        boxFlat.set(targets[idx].box, k * BOX_VEC);
      }

      // Allocate all kernel buffers first (alloc may grow memory), then write.
      const aImgs = allocAligned(ex, bn * INPUT_CHW * 8);
      const aObjs = allocAligned(ex, bn * NUM_CELLS * 8);
      const aCls = allocAligned(ex, bn * NUM_CELLS * 4);
      const aBox = allocAligned(ex, bn * BOX_VEC * 8);
      writeF64(ex, aImgs, imgsFlat);
      writeF64(ex, aObjs, objsFlat);
      writeI32(ex, aCls, clsFlat);
      writeF64(ex, aBox, boxFlat);

      const loss = ex.train_step(aImgs.ptr, aObjs.ptr, aCls.ptr, aBox.ptr, bn, lr);

      freeAligned(ex, aImgs);
      freeAligned(ex, aObjs);
      freeAligned(ex, aCls);
      freeAligned(ex, aBox);

      losses.push(Number(loss));
    }
  }

  const aW = allocAligned(ex, wc * 8);
  ex.get_weights(aW.ptr);
  const weights = readF64(ex, aW, wc);
  freeAligned(ex, aW);

  return { losses, weights, weight_count: wc };
}

// -------------------------------------------------------------------- resize
function runResize(fixture) {
  const w = Number(fixture.w);
  const h = Number(fixture.h);
  const rgb = new Uint8Array(bytesFromB64(fixture.rgb_b64));
  if (rgb.length !== w * h * 3) {
    throw new Error(`rgb_b64 decodes to ${rgb.length} bytes, expected ${w * h * 3}`);
  }
  const chw = resizeBilinear(rgb, w, h);
  return { chw: Array.from(chw) };
}

// ----------------------------------------------------------------------- CLI
function parseArgs(argv) {
  let mode = 'train';
  const rest = argv.slice();
  if (rest[0] === 'train' || rest[0] === 'resize') {
    mode = rest.shift();
  }
  let wasmPath = process.env.DECT_WASM || DEFAULT_WASM;
  let wasmFromFlag = false;
  const positional = [];
  for (let i = 0; i < rest.length; i++) {
    const a = rest[i];
    if (a === '--wasm') {
      wasmPath = rest[++i];
      wasmFromFlag = true;
    } else if (a.startsWith('--wasm=')) {
      wasmPath = a.slice('--wasm='.length);
      wasmFromFlag = true;
    } else {
      positional.push(a);
    }
  }
  if (positional.length === 0) {
    throw new Error(
      'usage: run_wasm_parity.mjs [train|resize] <fixture.json> [out.json] [wasm path] [--wasm <path>]'
    );
  }
  if (!wasmFromFlag && positional.length >= 3) {
    // Optional 3rd positional argument: wasm path.
    wasmPath = positional[2];
  }
  return { mode, fixturePath: positional[0], outPath: positional[1] || null, wasmPath };
}

async function main() {
  const { mode, fixturePath, outPath, wasmPath } = parseArgs(process.argv.slice(2));
  const fixture = JSON.parse(fs.readFileSync(fixturePath, 'utf8'));
  if (mode === 'resize') {
    const result = runResize(fixture);
    writeOutput(outPath, JSON.stringify(result));
    return;
  }
  const result = await runTrain(fixture, wasmPath);
  writeOutput(outPath, JSON.stringify(result));
}

const isMain =
  process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url);

if (isMain) {
  main().catch((err) => {
    process.stderr.write(`run_wasm_parity error: ${err?.stack || err}\n`);
    process.exit(1);
  });
}
