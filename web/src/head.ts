import type { TrainProgress } from './train';
import type { BaseDetection, Box, Detection, ModelKind } from './types';

export const HEAD_SIZE = 8;
export const HEAD_FEAT = HEAD_SIZE * HEAD_SIZE * 3;
export const SSDLITE_HEAD_KIND = 'ssdlite-head' as const;
export const LIBREYOLO_HEAD_KIND = 'libreyolo-head' as const;

export type HeadKind = typeof LIBREYOLO_HEAD_KIND | typeof SSDLITE_HEAD_KIND;

/** Proposal backbone for each head kind. */
export type HeadProposalSource = 'libreyolo' | 'ssdlite';

export function isHeadKind(kind: ModelKind): kind is HeadKind {
  return kind === LIBREYOLO_HEAD_KIND || kind === SSDLITE_HEAD_KIND;
}

export function normalizeModelKind(kind: unknown): ModelKind {
  if (kind === LIBREYOLO_HEAD_KIND || kind === SSDLITE_HEAD_KIND) return kind;
  return 'dect-nano';
}

export function modelKindLabel(kind: ModelKind): string {
  if (kind === LIBREYOLO_HEAD_KIND) return 'LibreYOLO head';
  if (kind === SSDLITE_HEAD_KIND) return 'SSDLite head';
  return 'dect-nano';
}

export function headProposalSource(kind: HeadKind): HeadProposalSource {
  return kind === LIBREYOLO_HEAD_KIND ? 'libreyolo' : 'ssdlite';
}

/** Head weights: one row per user class plus a final background row. */
export function headWeightCount(nClasses: number): number {
  return (nClasses + 1) * (HEAD_FEAT + 1);
}

export interface RgbImage {
  data: Uint8ClampedArray | Uint8Array;
  w: number;
  h: number;
}

function sampleChannel(rgb: RgbImage, x: number, y: number, c: number): number {
  const w = rgb.w;
  const h = rgb.h;
  const fx = Math.min(Math.max(x, 0), w - 1);
  const fy = Math.min(Math.max(y, 0), h - 1);
  const x0 = Math.floor(fx);
  const y0 = Math.floor(fy);
  const x1 = Math.min(x0 + 1, w - 1);
  const y1 = Math.min(y0 + 1, h - 1);
  const tx = fx - x0;
  const ty = fy - y0;
  const at = (px: number, py: number): number => rgb.data[(py * w + px) * 3 + c] ?? 0;
  const top = at(x0, y0) * (1 - tx) + at(x1, y0) * tx;
  const bottom = at(x0, y1) * (1 - tx) + at(x1, y1) * tx;
  return top * (1 - ty) + bottom * ty;
}

/** 8×8 RGB patch sampled from the image pixel box, normalized to 0..1. */
export function boxFeatures(
  rgb: RgbImage,
  x1: number,
  y1: number,
  x2: number,
  y2: number,
  out?: Float32Array,
): Float32Array {
  const f = out ?? new Float32Array(HEAD_FEAT);
  const bw = x2 - x1;
  const bh = y2 - y1;
  let k = 0;
  for (let gy = 0; gy < HEAD_SIZE; gy++) {
    const sy = y1 + ((gy + 0.5) / HEAD_SIZE) * bh;
    for (let gx = 0; gx < HEAD_SIZE; gx++) {
      const sx = x1 + ((gx + 0.5) / HEAD_SIZE) * bw;
      for (let c = 0; c < 3; c++) f[k++] = sampleChannel(rgb, sx, sy, c) / 255;
    }
  }
  return f;
}

/** Softmax over the head's linear logits; writes probabilities into `probs`. */
export function headProbs(
  weights: Float64Array,
  nOut: number,
  feat: Float32Array,
  probs: Float32Array,
): void {
  const stride = HEAD_FEAT + 1;
  let max = -Infinity;
  for (let o = 0; o < nOut; o++) {
    const row = o * stride;
    let s = weights[row + HEAD_FEAT] ?? 0;
    for (let i = 0; i < HEAD_FEAT; i++) s += (weights[row + i] ?? 0) * (feat[i] ?? 0);
    probs[o] = s;
    if (s > max) max = s;
  }
  let sum = 0;
  for (let o = 0; o < nOut; o++) {
    const e = Math.exp((probs[o] ?? 0) - max);
    probs[o] = e;
    sum += e;
  }
  for (let o = 0; o < nOut; o++) probs[o] = (probs[o] ?? 0) / (sum || 1);
}

function crossEntropy(
  weights: Float64Array,
  nOut: number,
  feat: Float32Array,
  y: number,
  probs: Float32Array,
): number {
  headProbs(weights, nOut, feat, probs);
  const p = probs[y] ?? 0;
  return -Math.log(Math.max(p, 1e-12));
}

export interface HeadSample {
  x: Float32Array;
  y: number;
  val: boolean;
  imageId: string;
}

function yieldToUi(): Promise<void> {
  return new Promise<void>((resolve) => {
    setTimeout(resolve, 0);
  });
}

function shuffleIndices(order: number[], nextRand: () => number): void {
  for (let i = order.length - 1; i > 0; i--) {
    const j = nextRand() % (i + 1);
    const a = order[i];
    const b = order[j];
    if (a === undefined || b === undefined) continue;
    order[i] = b;
    order[j] = a;
  }
}

/**
 * Train a softmax classification head (Adam, mini-batch, seeded shuffle) over
 * precomputed patch features. Class `nClasses` is the background row.
 */
export async function trainHead(opts: {
  samples: HeadSample[];
  nClasses: number;
  params: { epochs: number; lr: number; batch: number; seed: number };
  onProgress?: (p: TrainProgress) => void;
  shouldCancel?: () => boolean;
}): Promise<{ weights: Float64Array; loss: number[]; valLoss: number[] }> {
  const { samples, nClasses, params, onProgress, shouldCancel } = opts;
  const nOut = nClasses + 1;
  const W = headWeightCount(nClasses);
  const stride = HEAD_FEAT + 1;

  const trainIdx: number[] = [];
  const valIdx: number[] = [];
  samples.forEach((s, i) => (s.val ? valIdx : trainIdx).push(i));
  if (trainIdx.length === 0) {
    throw new Error('trainHead: no training samples after split (need at least 2 images)');
  }

  // Deterministic small init from the seed.
  let initState = ((params.seed >>> 0) ^ 0x9e3779b9) >>> 0;
  if (initState === 0) initState = 0x1f123bb5;
  const initRand = (): number => {
    let x = initState;
    x = (x ^ (x << 13)) >>> 0;
    x = (x ^ (x >>> 17)) >>> 0;
    x = (x ^ (x << 5)) >>> 0;
    initState = x;
    return x / 0xffffffff;
  };
  const weights = new Float64Array(W);
  for (let i = 0; i < W; i++) weights[i] = (initRand() - 0.5) * 0.02;

  let rngState = ((params.seed >>> 0) ^ 0xa5a5a5a5) >>> 0;
  if (rngState === 0) rngState = 0x1f123bb5;
  const nextRand = (): number => {
    let x = rngState;
    x = (x ^ (x << 13)) >>> 0;
    x = (x ^ (x >>> 17)) >>> 0;
    x = (x ^ (x << 5)) >>> 0;
    rngState = x;
    return x;
  };

  const m = new Float64Array(W);
  const v = new Float64Array(W);
  const grad = new Float64Array(W);
  const probs = new Float32Array(nOut);
  const beta1 = 0.9;
  const beta2 = 0.999;
  const eps = 1e-8;
  let step = 0;

  const losses: number[] = [];
  const valLosses: number[] = [];

  const cancelCheck = (): void => {
    if (shouldCancel?.()) throw new Error('cancelled');
  };

  for (let epoch = 1; epoch <= params.epochs; epoch++) {
    cancelCheck();
    const order = trainIdx.slice();
    shuffleIndices(order, nextRand);

    let weightedLoss = 0;
    let batchCount = 0;
    for (let start = 0; start < order.length; start += params.batch) {
      cancelCheck();
      const batch = order.slice(start, start + params.batch);
      if (batch.length === 0) continue;
      grad.fill(0);
      let batchLoss = 0;
      for (const si of batch) {
        const s = samples[si];
        if (!s) continue;
        headProbs(weights, nOut, s.x, probs);
        const p = probs[s.y] ?? 0;
        batchLoss += -Math.log(Math.max(p, 1e-12));
        for (let o = 0; o < nOut; o++) {
          const d = ((probs[o] ?? 0) - (o === s.y ? 1 : 0)) / batch.length;
          const row = o * stride;
          for (let i = 0; i < HEAD_FEAT; i++) {
            grad[row + i] = (grad[row + i] ?? 0) + d * (s.x[i] ?? 0);
          }
          grad[row + HEAD_FEAT] = (grad[row + HEAD_FEAT] ?? 0) + d;
        }
      }
      step += 1;
      const b1t = 1 - Math.pow(beta1, step);
      const b2t = 1 - Math.pow(beta2, step);
      for (let i = 0; i < W; i++) {
        const g = grad[i] ?? 0;
        const mi = beta1 * (m[i] ?? 0) + (1 - beta1) * g;
        const vi = beta2 * (v[i] ?? 0) + (1 - beta2) * g * g;
        m[i] = mi;
        v[i] = vi;
        const mh = mi / b1t;
        const vh = vi / b2t;
        weights[i] = (weights[i] ?? 0) - (params.lr * mh) / (Math.sqrt(vh) + eps);
      }
      weightedLoss += batchLoss * batch.length;
      batchCount += 1;
      if (batchCount % 16 === 0) await yieldToUi();
    }
    const epochLoss = weightedLoss / order.length;
    if (!Number.isFinite(epochLoss)) {
      throw new Error(`trainHead: non-finite training loss at epoch ${epoch}`);
    }

    let valLoss = 0;
    if (valIdx.length > 0) {
      let total = 0;
      for (const si of valIdx) {
        const s = samples[si];
        if (!s) continue;
        total += crossEntropy(weights, nOut, s.x, s.y, probs);
      }
      valLoss = total / valIdx.length;
    }

    losses.push(epochLoss);
    valLosses.push(valLoss);
    onProgress?.({
      epoch,
      epochs: params.epochs,
      loss: epochLoss,
      valLoss,
      losses: losses.slice(),
      valLosses: valLosses.slice(),
    });
    await yieldToUi();
  }

  return { weights, loss: losses, valLoss: valLosses };
}

export interface Proposal {
  score: number;
  box: [number, number, number, number];
}

/** Base detector detections share the proposal box layout [ymin, xmin, ymax, xmax]. */
export function detectionsToProposals(dets: BaseDetection[]): Proposal[] {
  return dets.map((d) => ({ score: d.score, box: d.box }));
}

function iou(a: Detection, b: Detection): number {
  const x1 = Math.max(a.x1, b.x1);
  const y1 = Math.max(a.y1, b.y1);
  const x2 = Math.min(a.x2, b.x2);
  const y2 = Math.min(a.y2, b.y2);
  const inter = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
  if (inter <= 0) return 0;
  const areaA = Math.max(0, a.x2 - a.x1) * Math.max(0, a.y2 - a.y1);
  const areaB = Math.max(0, b.x2 - b.x1) * Math.max(0, b.y2 - b.y1);
  const union = areaA + areaB - inter;
  return union > 0 ? inter / union : 0;
}

function boxIouN(a: [number, number, number, number], b: [number, number, number, number]): number {
  const y1 = Math.max(a[0], b[0]);
  const x1 = Math.max(a[1], b[1]);
  const y2 = Math.min(a[2], b[2]);
  const x2 = Math.min(a[3], b[3]);
  const inter = Math.max(0, y2 - y1) * Math.max(0, x2 - x1);
  if (inter <= 0) return 0;
  const areaA = Math.max(0, a[2] - a[0]) * Math.max(0, a[3] - a[1]);
  const areaB = Math.max(0, b[2] - b[0]) * Math.max(0, b[3] - b[1]);
  const union = areaA + areaB - inter;
  return union > 0 ? inter / union : 0;
}

/** Drop duplicate/overlapping proposals (class-agnostic) keeping the highest scores. */
export function dedupeProposals(props: Proposal[], iouThreshold = 0.5, max = 40): Proposal[] {
  const sorted = [...props].sort((a, b) => b.score - a.score);
  const kept: Proposal[] = [];
  for (const p of sorted) {
    if (kept.length >= max) break;
    if (kept.some((k) => boxIouN(k.box, p.box) > iouThreshold)) continue;
    kept.push(p);
  }
  return kept;
}

function iouPx(b: Box, x1: number, y1: number, x2: number, y2: number): number {
  const ix1 = Math.max(b.x1, x1);
  const iy1 = Math.max(b.y1, y1);
  const ix2 = Math.min(b.x2, x2);
  const iy2 = Math.min(b.y2, y2);
  const inter = Math.max(0, ix2 - ix1) * Math.max(0, iy2 - iy1);
  if (inter <= 0) return 0;
  const areaA = Math.max(0, b.x2 - b.x1) * Math.max(0, b.y2 - b.y1);
  const areaB = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
  const union = areaA + areaB - inter;
  return union > 0 ? inter / union : 0;
}

export interface HeadPatchOptions {
  rgb: RgbImage;
  boxes: Box[];
  proposals: Proposal[];
  nClasses: number;
  imageId: string;
  val: boolean;
  maxBackground?: number;
  bgIou?: number;
  minPatchPx?: number;
}

/**
 * Build head training samples from one image: ground-truth boxes become class
 * patches and low-overlap proposals become background patches. The proposal
 * source is whatever the caller feeds in (LibreYOLO26 or SSDLite boxes).
 */
export function buildHeadSamples(opts: HeadPatchOptions): HeadSample[] {
  const { rgb, boxes, proposals, nClasses, imageId, val } = opts;
  const maxBackground = opts.maxBackground ?? 8;
  const bgIou = opts.bgIou ?? 0.3;
  const minPatchPx = opts.minPatchPx ?? 4;
  const samples: HeadSample[] = [];
  for (const b of boxes) {
    if (b.cls < 0 || b.cls >= nClasses) continue;
    samples.push({ x: boxFeatures(rgb, b.x1, b.y1, b.x2, b.y2), y: b.cls, val, imageId });
  }
  const w = rgb.w;
  const h = rgb.h;
  let neg = 0;
  for (const p of proposals) {
    if (neg >= maxBackground) break;
    const x1 = p.box[1] * w;
    const y1 = p.box[0] * h;
    const x2 = p.box[3] * w;
    const y2 = p.box[2] * h;
    if (!(x2 - x1 > minPatchPx) || !(y2 - y1 > minPatchPx)) continue;
    if (boxes.some((b) => iouPx(b, x1, y1, x2, y2) >= bgIou)) continue;
    samples.push({
      x: boxFeatures(rgb, x1, y1, x2, y2),
      y: nClasses,
      val,
      imageId,
    });
    neg++;
  }
  return samples;
}

/** Per-class non-max suppression over head-classified proposals. */
export function nmsPerClass(dets: Detection[], iouThreshold = 0.45): Detection[] {
  const kept: Detection[] = [];
  const sorted = [...dets].sort((a, b) => b.conf - a.conf);
  for (const d of sorted) {
    if (kept.some((k) => k.cls === d.cls && iou(k, d) > iouThreshold)) continue;
    kept.push(d);
  }
  return kept;
}

/**
 * Label proposals with a trained head: each proposal's pixel box is
 * featurized, scored by the softmax head, and proposals whose best user class
 * beats both the background row and `conf` are kept.
 */
export function classifyProposals(
  rgb: RgbImage,
  proposals: Proposal[],
  weights: Float64Array,
  nClasses: number,
  conf: number,
): Detection[] {
  const nOut = nClasses + 1;
  const probs = new Float32Array(nOut);
  const w = rgb.w;
  const h = rgb.h;
  const out: Detection[] = [];
  for (const p of proposals) {
    const [ymin, xmin, ymax, xmax] = p.box;
    const x1 = xmin * w;
    const y1 = ymin * h;
    const x2 = xmax * w;
    const y2 = ymax * h;
    if (!(x2 - x1 > 1) || !(y2 - y1 > 1)) continue;
    const feat = boxFeatures(rgb, x1, y1, x2, y2);
    headProbs(weights, nOut, feat, probs);
    let best = -1;
    let bestP = 0;
    for (let c = 0; c < nClasses; c++) {
      const p = probs[c] ?? 0;
      if (p > bestP) {
        bestP = p;
        best = c;
      }
    }
    const bg = probs[nClasses] ?? 0;
    if (best < 0 || bestP < conf || bestP <= bg) continue;
    out.push({
      cls: best,
      conf: bestP,
      x1: Math.max(0, x1),
      y1: Math.max(0, y1),
      x2: Math.min(w, x2),
      y2: Math.min(h, y2),
    });
  }
  return nmsPerClass(out);
}
