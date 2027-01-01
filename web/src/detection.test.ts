import { describe, expect, it } from 'vitest';

import { classChipColors, classColor, decodeOutput, decodeSSDLite, iou, sigmoid } from './detection';
import type { Detection } from './types';

const GRID_W = 16;
const GRID_H = 9;
const CELLS = GRID_W * GRID_H;

function blankOutput(nClasses: number): Float64Array {
  // All objectness logits default low so only explicitly-set cells fire.
  const out = new Float64Array((5 + nClasses) * CELLS);
  for (let c = 0; c < CELLS; c++) out[c] = -10;
  return out;
}

interface CellOpts {
  obj: number;
  tx?: number;
  ty?: number;
  tw?: number;
  th?: number;
  clsLogits?: number[];
}

function setCell(out: Float64Array, nClasses: number, gx: number, gy: number, opts: CellOpts): void {
  const cell = gy * GRID_W + gx;
  out[cell] = opts.obj;
  out[1 * CELLS + cell] = opts.tx ?? 0;
  out[2 * CELLS + cell] = opts.ty ?? 0;
  out[3 * CELLS + cell] = opts.tw ?? 0;
  out[4 * CELLS + cell] = opts.th ?? 0;
  const logits = opts.clsLogits ?? [];
  for (let i = 0; i < nClasses; i++) {
    out[(5 + i) * CELLS + cell] = logits[i] ?? 0;
  }
}

function requireDet(dets: Detection[], i: number): Detection {
  const d = dets[i];
  if (!d) throw new Error(`expected detection at index ${i}`);
  return d;
}

describe('decodeOutput', () => {
  it('decodes a firing cell with the exact box formula and class argmax', () => {
    const out = blankOutput(2);
    // Cell (gx=4, gy=2): tx=ty=tw=th=0 → cx=(4+0.5)/16, cy=(2+0.5)/9, w=h=0.5.
    setCell(out, 2, 4, 2, { obj: 10, clsLogits: [0, 5] });
    const dets = decodeOutput(out, 2, 0.5, 640, 360);
    expect(dets).toHaveLength(1);
    const d = requireDet(dets, 0);
    expect(d.cls).toBe(1);
    expect(d.conf).toBeCloseTo(sigmoid(10), 6);
    // cx = 9/32, cy = 5/18; box = [cx-0.25, cy-0.25, cx+0.25, cy+0.25]
    // pixels: x1 = (1/32)*640 = 20, x2 = (17/32)*640 = 340,
    //         y1 = (1/36)*360 = 10, y2 = (19/36)*360 = 190.
    expect(d.x1).toBeCloseTo(20, 9);
    expect(d.y1).toBeCloseTo(10, 9);
    expect(d.x2).toBeCloseTo(340, 9);
    expect(d.y2).toBeCloseTo(190, 9);
  });

  it('picks argmax over three classes', () => {
    const out = blankOutput(3);
    setCell(out, 3, 4, 2, { obj: 5, clsLogits: [0.1, 3, 2] });
    const dets = decodeOutput(out, 3, 0.25, 640, 360);
    expect(dets).toHaveLength(1);
    expect(requireDet(dets, 0).cls).toBe(1);
  });

  it('drops overlapping duplicates in the same class via NMS', () => {
    const out = blankOutput(2);
    // High-conf cell (4,2): box x [0.03125, 0.53125], y [0.02778, 0.52778].
    setCell(out, 2, 4, 2, { obj: 10, clsLogits: [0, 5] });
    // Lower-conf overlapping cell (5,2), pushed to the left/top of its cell;
    // decoded box overlaps the first with IoU ≈ 0.75 (> 0.5) → suppressed.
    setCell(out, 2, 5, 2, { obj: 9, tx: -20, ty: -20, clsLogits: [0, 5] });

    const dets = decodeOutput(out, 2, 0.5, 640, 360);
    expect(dets).toHaveLength(1);
    const d = requireDet(dets, 0);
    expect(d.conf).toBeCloseTo(sigmoid(10), 6);
    expect(d.x1).toBeCloseTo(20, 9);
  });

  it('applies NMS per class (overlapping boxes of a different class survive)', () => {
    const out = blankOutput(2);
    setCell(out, 2, 4, 2, { obj: 10, clsLogits: [5, 0] });
    setCell(out, 2, 5, 2, { obj: 10, tx: -20, ty: -20, clsLogits: [0, 5] });
    const dets = decodeOutput(out, 2, 0.5, 640, 360);
    expect(dets).toHaveLength(2);
    expect(dets.map((d) => d.cls).sort()).toEqual([0, 1]);
  });

  it('keeps same-class boxes whose IoU is at most 0.5, sorted by confidence', () => {
    const out = blankOutput(1);
    // Cell (4,2) high conf, box x[0.03125,0.53125] y[0.02778,0.52778].
    setCell(out, 1, 4, 2, { obj: 10 });
    // Cell (10,7): disjoint (y ranges do not overlap) → kept despite same class.
    setCell(out, 1, 10, 7, { obj: 8 });
    const dets = decodeOutput(out, 1, 0.5, 640, 360);
    expect(dets).toHaveLength(2);
    const first = requireDet(dets, 0);
    const second = requireDet(dets, 1);
    expect(first.conf).toBeCloseTo(sigmoid(10), 6);
    expect(second.conf).toBeCloseTo(sigmoid(8), 6);
    // Cell (10,7) box: cx=(10+0.5)/16, cy=(7+0.5)/9; w=h=0.5, clamped.
    expect(second.x1).toBeCloseTo((10.5 / 16 - 0.25) * 640, 8);
    expect(second.y1).toBeCloseTo((7.5 / 9 - 0.25) * 360, 8);
    expect(second.y2).toBeCloseTo(360, 8);
  });

  it('skips cells below the confidence threshold', () => {
    const out = blankOutput(2);
    setCell(out, 2, 4, 2, { obj: -1, clsLogits: [0, 5] }); // σ(-1) ≈ 0.269
    expect(decodeOutput(out, 2, 0.5, 640, 360)).toHaveLength(0);
    expect(decodeOutput(out, 2, 0.2, 640, 360)).toHaveLength(1);
    const empty = blankOutput(2);
    expect(decodeOutput(empty, 2, 0.5, 640, 360)).toHaveLength(0);
  });

  it('clamps decoded boxes to the image bounds', () => {
    const out = blankOutput(1);
    // Last cell pushed to bottom-right: cx→1, cy→1, box extends past edges.
    setCell(out, 1, 15, 8, { obj: 10, tx: 20, ty: 20 });
    const dets = decodeOutput(out, 1, 0.5, 640, 360);
    expect(dets).toHaveLength(1);
    const d = requireDet(dets, 0);
    expect(d.x1).toBeCloseTo(0.75 * 640, 6);
    expect(d.y1).toBeCloseTo(0.75 * 360, 6);
    expect(d.x2).toBeCloseTo(640, 6);
    expect(d.y2).toBeCloseTo(360, 6);
  });

  it('rejects outputs that are too short for the class count', () => {
    const out = blankOutput(2);
    expect(() => decodeOutput(out, 2, 0.5, 100, 100)).not.toThrow();
    expect(() => decodeOutput(new Float64Array(10), 2, 0.5, 100, 100)).toThrow(/expected/);
  });
});

describe('iou', () => {
  const box = (x1: number, y1: number, x2: number, y2: number): Detection => ({
    cls: 0,
    conf: 1,
    x1,
    y1,
    x2,
    y2,
  });

  it('is 1 for identical boxes', () => {
    expect(iou(box(10, 10, 20, 20), box(10, 10, 20, 20))).toBeCloseTo(1, 12);
  });

  it('is 0 for disjoint or touching boxes', () => {
    expect(iou(box(0, 0, 10, 10), box(20, 20, 30, 30))).toBe(0);
    expect(iou(box(0, 0, 10, 10), box(10, 0, 20, 10))).toBe(0);
  });

  it('computes partial overlap', () => {
    // Two 2x2 boxes shifted by 1 → inter = 1*2 = 2, union = 4 + 4 - 2 = 6 → 1/3.
    expect(iou(box(0, 0, 2, 2), box(1, 0, 3, 2))).toBeCloseTo(1 / 3, 12);
  });

  it('returns 0 for degenerate zero-area boxes', () => {
    expect(iou(box(5, 5, 5, 5), box(5, 5, 5, 5))).toBe(0);
  });
});

describe('classColor', () => {
  it('is deterministic and distinct across classes', () => {
    expect(classColor(0)).toBe(classColor(0));
    expect(classColor(0)).not.toBe(classColor(1));
    expect(classColor(0)).toMatch(/^hsl\(/);
    const colors = new Set<string>();
    for (let c = 0; c < 8; c++) colors.add(classColor(c));
    expect(colors.size).toBe(8);
  });
});

describe('decodeSSDLite', () => {
  function tensor(data: unknown): { data: unknown } {
    return { data };
  }

  it('decodes boxes, scores, classes and COCO labels', () => {
    const dets = decodeSSDLite({
      'num_detections:0': tensor(new Float32Array([2])),
      'detection_boxes:0': tensor(new Float32Array([0, 0.5, 0.25, 0.75, 0.25, 0.5, 0.75, 1])),
      'detection_scores:0': tensor(new Float32Array([0.9, 0.4])),
      'detection_classes:0': tensor(new Float32Array([18, 44])),
    });
    expect(dets).toHaveLength(2);
    expect(dets[0]?.label).toBe('dog');
    expect(dets[0]?.classId).toBe(18);
    expect(dets[0]?.score).toBeCloseTo(0.9, 6);
    expect(dets[0]?.box).toEqual([0, 0.5, 0.25, 0.75]);
    expect(dets[1]?.label).toBe('bottle');
    expect(dets[1]?.box).toEqual([0.25, 0.5, 0.75, 1]);
  });

  it('falls back to a class-id label for unknown COCO ids', () => {
    const dets = decodeSSDLite({
      'num_detections:0': tensor([1]),
      'detection_boxes:0': tensor([0, 0, 0.5, 0.5]),
      'detection_scores:0': tensor([0.8]),
      'detection_classes:0': tensor([999]),
    });
    expect(dets).toHaveLength(1);
    expect(dets[0]?.label).toBe('class-999');
  });

  it('returns empty for missing outputs', () => {
    expect(decodeSSDLite({})).toEqual([]);
  });

  it('clamps to the tensors that are actually present', () => {
    const dets = decodeSSDLite({
      'num_detections:0': tensor(new Float32Array([5])),
      'detection_boxes:0': tensor(new Float32Array([0, 0, 0.5, 0.5])),
      'detection_scores:0': tensor(new Float32Array([0.7])),
      'detection_classes:0': tensor(new Float32Array([3])),
    });
    expect(dets).toHaveLength(1);
    expect(dets[0]?.label).toBe('car');
  });

  it('rejects non-numeric tensor data', () => {
    expect(() =>
      decodeSSDLite({
        'num_detections:0': tensor(new Float32Array([1])),
        'detection_boxes:0': tensor(new Float32Array([0, 0, 0.5, 0.5])),
        'detection_scores:0': tensor(new Float32Array([0.7])),
        'detection_classes:0': tensor(new Float32Array([3])),
      }),
    ).not.toThrow();
    expect(() =>
      decodeSSDLite({
        'num_detections:0': tensor(new Float32Array([1])),
        'detection_boxes:0': tensor({ bad: true }),
        'detection_scores:0': tensor(new Float32Array([0.7])),
        'detection_classes:0': tensor(new Float32Array([3])),
      }),
    ).toThrow(/numeric/);
  });
});

describe('classChipColors', () => {
  function lum(hsl: string): number {
    const m = /hsl\(([\d.]+),\s*([\d.]+)%,\s*([\d.]+)%\)/.exec(hsl);
    if (!m) throw new Error(`bad colour ${hsl}`);
    const h = Number(m[1]);
    const s = Number(m[2]) / 100;
    const l = Number(m[3]) / 100;
    const c = (1 - Math.abs(2 * l - 1)) * s;
    const x = c * (1 - Math.abs(((h / 60) % 2) - 1));
    const mm = l - c / 2;
    let r: number;
    let g: number;
    let b: number;
    if (h < 60) [r, g, b] = [c, x, 0];
    else if (h < 120) [r, g, b] = [x, c, 0];
    else if (h < 180) [r, g, b] = [0, c, x];
    else if (h < 240) [r, g, b] = [0, x, c];
    else if (h < 300) [r, g, b] = [x, 0, c];
    else [r, g, b] = [c, 0, x];
    const f = (v: number) => (v <= 0.03928 ? v / 12.92 : Math.pow((v + 0.055) / 1.055, 2.4));
    return 0.2126 * f(r + mm) + 0.7152 * f(g + mm) + 0.0722 * f(b + mm);
  }
  function hexLum(hex: string): number {
    const c = hex.replace('#', '');
    const ch = [0, 2, 4].map((i) => parseInt(c.slice(i, i + 2), 16) / 255);
    const f = (v: number) => (v <= 0.03928 ? v / 12.92 : Math.pow((v + 0.055) / 1.055, 2.4));
    return 0.2126 * f(ch[0] as number) + 0.7152 * f(ch[1] as number) + 0.0722 * f(ch[2] as number);
  }
  it('keeps chip text at 4.5:1 or better for every class index', () => {
    for (let cls = 0; cls < 80; cls++) {
      const { bg, fg } = classChipColors(cls);
      const l1 = lum(bg);
      const l2 = hexLum(fg);
      const ratio = (Math.max(l1, l2) + 0.05) / (Math.min(l1, l2) + 0.05);
      expect(ratio).toBeGreaterThanOrEqual(4.5);
    }
  });
});
