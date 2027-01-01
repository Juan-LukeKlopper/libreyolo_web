import { fileUrl } from './api';
import { imageToRgb, loadImageFromUrl, resizeBilinear } from './image';
import { createTrainPool } from './trainPool';
import { loadWasm } from './wasm';

import type { DatasetImage } from './types';
import type { TrainPool } from './trainPool';

export interface TrainParams {
  epochs: number;
  lr: number;
  batch: number;
  seed: number;
}

export interface TrainProgress {
  epoch: number;
  epochs: number;
  loss: number;
  valLoss: number;
  losses: number[];
  valLosses: number[];
}

export interface TrainResult {
  weights: Float64Array;
  loss: number[];
  valLoss: number[];
  split: { train: string[]; val: string[] };
}

const GRID_W = 16;
const GRID_H = 9;
const GRID_CELLS = GRID_W * GRID_H; // 144
const IMG_ELEMS = 3 * 72 * 128; // 27648

function clamp(v: number, lo: number, hi: number): number {
  if (v < lo) return lo;
  if (v > hi) return hi;
  return v;
}

/**
 * DatasetImage.file is STATE_DIR-relative (e.g. "images/abc.png"); the server
 * exposes STATE_DIR under files/state/, so the URL is fileUrl('state/<file>').
 */
function datasetImageUrl(file: string): string {
  return fileUrl(file.startsWith('state/') ? file : `state/${file}`);
}

function clampInt(v: number, lo: number, hi: number): number {
  if (v < lo) return lo;
  if (v > hi) return hi;
  return v;
}

/** Sort by id (string compare); every 5th image (i % 5 == 0) becomes validation. */
export function splitTrainVal(images: DatasetImage[]): { train: DatasetImage[]; val: DatasetImage[] } {
  const sorted = [...images].sort((a, b) => (a.id < b.id ? -1 : a.id > b.id ? 1 : 0));
  const train: DatasetImage[] = [];
  const val: DatasetImage[] = [];
  for (let i = 0; i < sorted.length; i++) {
    const img = sorted[i];
    if (!img) continue;
    if (i % 5 === 0) val.push(img);
    else train.push(img);
  }
  return { train, val };
}

/**
 * Grid targets per CONTRACT §1: each GT box lands in the cell of its centre;
 * the first annotation wins a cell collision.
 *   obj[144] f64, cls[144] i32 (-1 = empty), box[144*4] f64.
 */
export function buildTargets(img: DatasetImage): { obj: Float64Array; cls: Int32Array; box: Float64Array } {
  if (!Number.isFinite(img.w) || !Number.isFinite(img.h) || img.w <= 0 || img.h <= 0) {
    throw new Error(`buildTargets: image ${img.id} has invalid dimensions ${img.w}x${img.h}`);
  }
  const obj = new Float64Array(GRID_CELLS);
  const cls = new Int32Array(GRID_CELLS);
  cls.fill(-1);
  const box = new Float64Array(GRID_CELLS * 4);

  for (const b of img.boxes) {
    if (![b.x1, b.y1, b.x2, b.y2].every((v) => Number.isFinite(v))) {
      throw new Error(`buildTargets: image ${img.id} has a box with non-finite coordinates`);
    }
    const cx = (b.x1 + b.x2) / 2 / img.w;
    const cy = (b.y1 + b.y2) / 2 / img.h;
    const bw = (b.x2 - b.x1) / img.w;
    const bh = (b.y2 - b.y1) / img.h;

    const gx = clampInt(Math.floor(cx * GRID_W), 0, GRID_W - 1);
    const gy = clampInt(Math.floor(cy * GRID_H), 0, GRID_H - 1);
    const cell = gy * GRID_W + gx;
    if (obj[cell] === 1) continue;
    obj[cell] = 1;
    cls[cell] = b.cls;
    const o = cell * 4;
    box[o] = clamp(cx * GRID_W - gx, 0, 1);
    box[o + 1] = clamp(cy * GRID_H - gy, 0, 1);
    box[o + 2] = clamp(bw, 1e-6, 1);
    box[o + 3] = clamp(bh, 1e-6, 1);
  }
  return { obj, cls, box };
}

interface PreparedImage {
  img: DatasetImage;
  chw: Float64Array;
  obj: Float64Array;
  cls: Int32Array;
  box: Float64Array;
}

interface BatchArrays {
  imgs: Float64Array;
  objs: Float64Array;
  cls: Int32Array;
  box: Float64Array;
}

function concatBatch(items: PreparedImage[], indices: number[]): BatchArrays {
  const n = indices.length;
  const imgs = new Float64Array(n * IMG_ELEMS);
  const objs = new Float64Array(n * GRID_CELLS);
  const cls = new Int32Array(n * GRID_CELLS);
  const box = new Float64Array(n * GRID_CELLS * 4);
  for (let b = 0; b < n; b++) {
    const idx = indices[b];
    if (idx === undefined) continue;
    const item = items[idx];
    if (!item) continue;
    imgs.set(item.chw, b * IMG_ELEMS);
    objs.set(item.obj, b * GRID_CELLS);
    cls.set(item.cls, b * GRID_CELLS);
    box.set(item.box, b * GRID_CELLS * 4);
  }
  return { imgs, objs, cls, box };
}

function swapIndices(arr: number[], i: number, j: number): void {
  const a = arr[i];
  const b = arr[j];
  if (a === undefined || b === undefined) return;
  arr[i] = b;
  arr[j] = a;
}

function yieldToUi(): Promise<void> {
  return new Promise<void>((resolve) => {
    setTimeout(resolve, 0);
  });
}

export async function trainModel(opts: {
  images: DatasetImage[];
  classes: string[];
  params: TrainParams;
  onProgress?: (p: TrainProgress) => void;
  shouldCancel?: () => boolean;
}): Promise<TrainResult> {
  const { images, classes, params, onProgress, shouldCancel } = opts;

  const nClasses = classes.length;
  if (!Number.isInteger(nClasses) || nClasses < 1 || nClasses > 64) {
    throw new Error(`trainModel: classes must contain 1..64 entries, got ${nClasses}`);
  }
  const { epochs, lr, batch: batchSize, seed } = params;
  if (!Number.isInteger(epochs) || epochs < 1) {
    throw new Error(`trainModel: epochs must be a positive integer, got ${epochs}`);
  }
  if (!Number.isFinite(lr) || lr <= 0) {
    throw new Error(`trainModel: lr must be a positive finite number, got ${lr}`);
  }
  if (!Number.isInteger(batchSize) || batchSize < 1) {
    throw new Error(`trainModel: batch must be a positive integer, got ${batchSize}`);
  }
  if (!Number.isInteger(seed)) {
    throw new Error(`trainModel: seed must be an integer, got ${seed}`);
  }
  if (images.length === 0) {
    throw new Error('trainModel: dataset has no images');
  }
  for (const img of images) {
    if (!Number.isFinite(img.w) || !Number.isFinite(img.h) || img.w <= 0 || img.h <= 0) {
      throw new Error(`trainModel: image ${img.id} has invalid dimensions ${img.w}x${img.h}`);
    }
    for (const b of img.boxes) {
      if (!Number.isInteger(b.cls) || b.cls < 0 || b.cls >= nClasses) {
        throw new Error(`trainModel: image ${img.id} has box class ${b.cls}, expected 0..${nClasses - 1}`);
      }
      if (![b.x1, b.y1, b.x2, b.y2].every((v) => Number.isFinite(v))) {
        throw new Error(`trainModel: image ${img.id} has a box with non-finite coordinates`);
      }
    }
  }

  const { train: trainImages, val: valImages } = splitTrainVal(images);
  if (trainImages.length === 0) {
    throw new Error('trainModel: no training images after split (need at least 2 images)');
  }

  const cancelCheck = (): void => {
    if (shouldCancel?.()) throw new Error('cancelled');
  };

  // Preprocess every image once: decode → RGB → bilinear CHW f64 + grid targets.
  const prepared: PreparedImage[] = [];
  for (const img of [...trainImages, ...valImages]) {
    cancelCheck();
    const el = await loadImageFromUrl(datasetImageUrl(img.file));
    const rgb = imageToRgb(el);
    const chw = resizeBilinear(rgb.data, rgb.w, rgb.h);
    const targets = buildTargets(img);
    prepared.push({ img, chw, obj: targets.obj, cls: targets.cls, box: targets.box });
  }
  const trainN = trainImages.length;
  const trainPrepared = prepared.slice(0, trainN);
  const valPrepared = prepared.slice(trainN);

  cancelCheck();
  const wasm = await loadWasm();
  wasm.init(seed, nClasses);

  // Separate shuffle RNG: xorshift32 seeded with u32(seed) ^ 0xA5A5A5A5, stream
  // continues across epochs (CONTRACT §1).
  const stepsPerEpoch = Math.ceil(trainN / batchSize);
  let pool: TrainPool | null = null;
  if (stepsPerEpoch * epochs >= 8) {
    try {
      pool = await createTrainPool(wasm, nClasses, wasm.weightCount(nClasses));
    } catch {
      pool = null;
    }
  }

  let rngState = ((seed >>> 0) ^ 0xa5a5a5a5) >>> 0;
  if (rngState === 0) rngState = 0x1f123bb5;
  const nextRand = (): number => {
    let x = rngState;
    x = (x ^ (x << 13)) >>> 0;
    x = (x ^ (x >>> 17)) >>> 0;
    x = (x ^ (x << 5)) >>> 0;
    rngState = x;
    return x;
  };

  const losses: number[] = [];
  const valLosses: number[] = [];
  const valIndices: number[] = [];
  for (let i = 0; i < valPrepared.length; i++) valIndices.push(i);

  try {
  for (let epoch = 1; epoch <= epochs; epoch++) {
    cancelCheck();

    // Fisher-Yates shuffle of train indices using the epoch-continuing RNG stream.
    const order: number[] = [];
    for (let i = 0; i < trainN; i++) order.push(i);
    for (let i = trainN - 1; i > 0; i--) {
      const j = nextRand() % (i + 1);
      swapIndices(order, i, j);
    }

    let weightedLoss = 0;
    let batchCount = 0;
    for (let start = 0; start < trainN; start += batchSize) {
      cancelCheck();
      const n = Math.min(batchSize, trainN - start);
      const batch = concatBatch(trainPrepared, order.slice(start, start + n));
      const batchLoss = pool
        ? await pool.trainStep(batch, n, lr)
        : wasm.trainStep(batch.imgs, batch.objs, batch.cls, batch.box, n, lr);
      if (!Number.isFinite(batchLoss)) {
        throw new Error(`trainModel: non-finite training loss at epoch ${epoch}`);
      }
      weightedLoss += batchLoss * n;
      batchCount += 1;
      if (batchCount % 8 === 0) await yieldToUi();
    }
    cancelCheck();
    // Mean over all training images (batch losses weighted by batch size).
    const epochLoss = weightedLoss / trainN;

    // No validation images → report 0 as the val loss.
    let valLoss = 0;
    if (valPrepared.length > 0) {
      const valBatch = concatBatch(valPrepared, valIndices);
      valLoss = wasm.evalLoss(valBatch.imgs, valBatch.objs, valBatch.cls, valBatch.box, valPrepared.length);
      if (!Number.isFinite(valLoss)) {
        throw new Error(`trainModel: non-finite validation loss at epoch ${epoch}`);
      }
    }

    losses.push(epochLoss);
    valLosses.push(valLoss);
    onProgress?.({
      epoch,
      epochs,
      loss: epochLoss,
      valLoss,
      losses: losses.slice(),
      valLosses: valLosses.slice(),
    });

    // Yield between epochs so the UI can paint progress/chart updates.
    await yieldToUi();
  }
  } finally {
    pool?.dispose();
  }

  return {
    weights: wasm.getWeights(),
    loss: losses,
    valLoss: valLosses,
    split: {
      train: trainImages.map((img) => img.id),
      val: valImages.map((img) => img.id),
    },
  };
}
