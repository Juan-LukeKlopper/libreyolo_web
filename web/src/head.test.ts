import { describe, expect, it } from 'vitest';
import {
  HEAD_FEAT,
  boxFeatures,
  classifyProposals,
  dedupeProposals,
  headProbs,
  headWeightCount,
  nmsPerClass,
  trainHead,
} from './head';
import type { HeadSample } from './head';

function argmax(probs: Float32Array): number {
  let best = 0;
  for (let i = 1; i < probs.length; i++) if ((probs[i] ?? 0) > (probs[best] ?? 0)) best = i;
  return best;
}

function markerFeature(index: number): Float32Array {
  const f = new Float32Array(HEAD_FEAT);
  f[index] = 1;
  return f;
}

describe('boxFeatures', () => {
  it('samples an 8x8 RGB patch normalized to 0..1', () => {
    const w = 32;
    const h = 32;
    const data = new Uint8ClampedArray(w * h * 3);
    for (let i = 0; i < data.length; i += 3) {
      data[i] = 255;
      data[i + 1] = 0;
      data[i + 2] = 128;
    }
    const f = boxFeatures({ data, w, h }, 4, 4, 28, 28);
    expect(f).toHaveLength(HEAD_FEAT);
    expect(f[0]).toBeCloseTo(1, 5);
    expect(f[1]).toBeCloseTo(0, 5);
    expect(f[2]).toBeCloseTo(128 / 255, 5);
    expect(f[HEAD_FEAT - 1]).toBeCloseTo(128 / 255, 5);
  });

  it('clamps boxes that extend outside the image', () => {
    const w = 8;
    const h = 8;
    const data = new Uint8ClampedArray(w * h * 3).fill(200);
    const f = boxFeatures({ data, w, h }, -50, -50, 500, 500);
    for (const v of f) expect(v).toBeCloseTo(200 / 255, 5);
  });
});

describe('headWeightCount', () => {
  it('adds one background row per class', () => {
    expect(headWeightCount(1)).toBe(2 * (HEAD_FEAT + 1));
    expect(headWeightCount(3)).toBe(4 * (HEAD_FEAT + 1));
  });
});

describe('trainHead', () => {
  it('learns three separable patch classes plus background', async () => {
    const samples: HeadSample[] = [];
    for (let i = 0; i < 12; i++) {
      samples.push({ x: markerFeature(0), y: 0, val: i < 3, imageId: `a${i}` });
      samples.push({ x: markerFeature(1), y: 1, val: i < 3, imageId: `b${i}` });
      samples.push({ x: markerFeature(2), y: 2, val: i < 3, imageId: `c${i}` });
    }
    const epochs: number[] = [];
    const res = await trainHead({
      samples,
      nClasses: 2,
      params: { epochs: 40, lr: 0.05, batch: 3, seed: 7 },
      onProgress: (p) => epochs.push(p.epoch),
    });
    expect(res.weights).toHaveLength(headWeightCount(2));
    expect(res.loss).toHaveLength(40);
    expect(res.valLoss).toHaveLength(40);
    expect(epochs).toEqual(Array.from({ length: 40 }, (_, i) => i + 1));
    expect(res.loss.at(-1) ?? Infinity).toBeLessThan(res.loss[0] ?? 0);

    const probs = new Float32Array(3);
    for (const [idx, expected] of [
      [0, 0],
      [1, 1],
      [2, 2],
    ] as const) {
      headProbs(res.weights, 3, markerFeature(idx), probs);
      expect(argmax(probs)).toBe(expected);
      expect(probs[expected] ?? 0).toBeGreaterThan(0.6);
    }
  });

  it('rejects datasets with no training samples', async () => {
    await expect(
      trainHead({
        samples: [{ x: markerFeature(0), y: 0, val: true, imageId: 'a' }],
        nClasses: 1,
        params: { epochs: 1, lr: 0.01, batch: 1, seed: 0 },
      }),
    ).rejects.toThrow(/no training samples/);
  });

  it('is deterministic for a fixed seed', async () => {
    const samples: HeadSample[] = [];
    for (let i = 0; i < 8; i++) {
      samples.push({ x: markerFeature(0), y: 0, val: false, imageId: `a${i}` });
      samples.push({ x: markerFeature(1), y: 1, val: false, imageId: `b${i}` });
    }
    const opts = {
      samples,
      nClasses: 1,
      params: { epochs: 5, lr: 0.01, batch: 2, seed: 42 },
    };
    const a = await trainHead(opts);
    const b = await trainHead(opts);
    expect(Array.from(a.weights)).toEqual(Array.from(b.weights));
  });
});

describe('proposals + head', () => {
  const rgb = { data: new Uint8ClampedArray(100 * 100 * 3).fill(255), w: 100, h: 100 };

  function weightsFor(classBias: number, bgBias: number): Float64Array {
    const w = new Float64Array(headWeightCount(2));
    const stride = HEAD_FEAT + 1;
    w[HEAD_FEAT] = classBias;
    w[2 * stride + HEAD_FEAT] = bgBias;
    return w;
  }

  it('labels proposals with the winning class and confidence', () => {
    const dets = classifyProposals(
      rgb,
      [{ score: 0.9, box: [0.1, 0.1, 0.5, 0.5] }],
      weightsFor(3, 0),
      2,
      0.25,
    );
    expect(dets).toHaveLength(1);
    expect(dets[0]?.cls).toBe(0);
    expect(dets[0]?.x1).toBeCloseTo(10, 5);
    expect(dets[0]?.y2).toBeCloseTo(50, 5);
    expect(dets[0]?.conf).toBeGreaterThan(0.8);
  });

  it('drops proposals the background row wins and those under the threshold', () => {
    expect(
      classifyProposals(rgb, [{ score: 0.9, box: [0.1, 0.1, 0.5, 0.5] }], weightsFor(0, 3), 2, 0.25),
    ).toHaveLength(0);
    expect(
      classifyProposals(rgb, [{ score: 0.9, box: [0.1, 0.1, 0.5, 0.5] }], weightsFor(0.2, 0), 2, 0.9),
    ).toHaveLength(0);
  });

  it('suppresses overlapping boxes of the same class', () => {
    const dets = nmsPerClass([
      { cls: 0, conf: 0.9, x1: 0, y1: 0, x2: 50, y2: 50 },
      { cls: 0, conf: 0.8, x1: 2, y1: 2, x2: 50, y2: 52 },
      { cls: 1, conf: 0.7, x1: 2, y1: 2, x2: 50, y2: 52 },
    ]);
    expect(dets).toHaveLength(2);
    expect(dets.map((d) => d.cls).sort()).toEqual([0, 1]);
  });

  it('dedupes identical SSDLite proposals across labels', () => {
    const props = dedupeProposals([
      { score: 0.8, box: [0.1, 0.1, 0.6, 0.6] },
      { score: 0.7, box: [0.1, 0.1, 0.6, 0.6] },
      { score: 0.6, box: [0.2, 0.2, 0.9, 0.9] },
    ]);
    expect(props).toHaveLength(2);
    expect(props[0]?.score).toBe(0.8);
  });
});
