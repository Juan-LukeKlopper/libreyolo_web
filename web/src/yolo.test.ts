import { describe, expect, it } from 'vitest';

import { YOLO_INPUT_SIZE, YOLO_NAMES, decodeYolo, letterboxYolo } from './yolo';

describe('letterboxYolo', () => {
  it('computes centered letterbox geometry for a 16:10 image', () => {
    const w = 1280;
    const h = 800;
    const rgb = new Uint8Array(w * h * 3).fill(200);
    const lb = letterboxYolo(rgb, w, h);
    expect(lb.ratio).toBe(0.5);
    expect(lb.left).toBe(0);
    expect(lb.top).toBe(120);
    expect(lb.data.length).toBe(3 * YOLO_INPUT_SIZE * YOLO_INPUT_SIZE);
    // Padding corner is 114/255.
    expect(lb.data[0]).toBeCloseTo(114 / 255, 6);
    // Image center is the source value 200/255.
    const plane = YOLO_INPUT_SIZE * YOLO_INPUT_SIZE;
    const centerIdx = 320 * YOLO_INPUT_SIZE + 320;
    expect(lb.data[centerIdx]).toBeCloseTo(200 / 255, 6);
    expect(lb.data[plane + centerIdx]).toBeCloseTo(200 / 255, 6);
    expect(lb.data[2 * plane + centerIdx]).toBeCloseTo(200 / 255, 6);
  });

  it('handles a small source image (no upscale rounding surprises)', () => {
    const w = 64;
    const h = 64;
    const rgb = new Uint8Array(w * h * 3).fill(255);
    const lb = letterboxYolo(rgb, w, h);
    expect(lb.ratio).toBe(10);
    expect(lb.left).toBe(0);
    expect(lb.top).toBe(0);
    expect(lb.data[0]).toBeCloseTo(1, 6);
  });
});

describe('decodeYolo', () => {
  const imgW = 1280;
  const imgH = 800;
  const left = 0;
  const top = 120;
  const ratio = 0.5;
  const nClasses = 3;

  it('undoes letterbox, clips and converts to normalized ymin/xmin/ymax/xmax', () => {
    const boxes = new Float32Array([100, 200, 300, 280, 0, 0, 0, 0]);
    const scores = new Float32Array([0.1, 0.9, 0.05, 0.0, 0.0, 0.0]);
    const dets = decodeYolo(boxes, scores, nClasses, 0.25, imgW, imgH, left, top, ratio);
    expect(dets.length).toBe(1);
    const d = dets[0];
    if (!d) throw new Error('missing det');
    expect(d.classId).toBe(1);
    expect(d.label).toBe(YOLO_NAMES[1]);
    expect(d.score).toBeCloseTo(0.9, 6);
    // pixel box: x1=200, y1=160, x2=600, y2=320 -> normalized ymin,xmin,ymax,xmax
    expect(d.box[0]).toBeCloseTo(160 / 800, 6);
    expect(d.box[1]).toBeCloseTo(200 / 1280, 6);
    expect(d.box[2]).toBeCloseTo(320 / 800, 6);
    expect(d.box[3]).toBeCloseTo(600 / 1280, 6);
  });

  it('drops boxes that fall entirely in the letterbox padding', () => {
    const boxes = new Float32Array([100, 5, 300, 60]); // y in padding (top=120)
    const scores = new Float32Array([0.9, 0.9, 0.9]);
    const dets = decodeYolo(boxes, scores, nClasses, 0.25, imgW, imgH, left, top, ratio);
    expect(dets.length).toBe(0);
  });

  it('suppresses overlapping boxes of the same class, keeps other classes', () => {
    const boxes = new Float32Array([
      100,
      200,
      300,
      280, // cell 0
      104,
      202,
      304,
      282, // cell 1: nearly identical box
    ]);
    const scores = new Float32Array([
      0.9,
      0.1,
      0.0, // cell 0 class 0
      0.8,
      0.0,
      0.85, // cell 1 class 0 + class 2
    ]);
    const dets = decodeYolo(boxes, scores, nClasses, 0.25, imgW, imgH, left, top, ratio);
    // 0.9 class0 kept, 0.8 class0 suppressed (IoU > 0.45), 0.85 class2 kept.
    expect(dets.map((d) => [d.classId, Number(d.score.toFixed(2))])).toEqual([
      [0, 0.9],
      [2, 0.85],
    ]);
  });

  it('respects the confidence threshold strictly', () => {
    const boxes = new Float32Array([100, 200, 300, 280]);
    const scores = new Float32Array([0.25, 0.26, 0.0]);
    const dets = decodeYolo(boxes, scores, nClasses, 0.25, imgW, imgH, left, top, ratio);
    expect(dets.length).toBe(1);
    expect(dets[0]?.classId).toBe(1);
  });
});
