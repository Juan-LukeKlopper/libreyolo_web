import type { BaseDetection, Detection } from './types';

export const GRID_W = 16;
export const GRID_H = 9;
const GRID_CELLS = GRID_W * GRID_H;

export const BOX_COLOR = '#ff5c33';
export const BOX_LABEL_FILL = 'rgba(255,92,51,0.92)';

// COCO 90-class label map (1-indexed). Source: mscoco_label_map.pbtxt
export const COCO_CLASSES: Record<number, string> = {
  1: 'person',
  2: 'bicycle',
  3: 'car',
  4: 'motorcycle',
  5: 'airplane',
  6: 'bus',
  7: 'train',
  8: 'truck',
  9: 'boat',
  10: 'traffic light',
  11: 'fire hydrant',
  13: 'stop sign',
  14: 'parking meter',
  15: 'bench',
  16: 'bird',
  17: 'cat',
  18: 'dog',
  19: 'horse',
  20: 'sheep',
  21: 'cow',
  22: 'elephant',
  23: 'bear',
  24: 'zebra',
  25: 'giraffe',
  27: 'backpack',
  28: 'umbrella',
  31: 'handbag',
  32: 'tie',
  33: 'suitcase',
  34: 'frisbee',
  35: 'skis',
  36: 'snowboard',
  37: 'sports ball',
  38: 'kite',
  39: 'baseball bat',
  40: 'baseball glove',
  41: 'skateboard',
  42: 'surfboard',
  43: 'tennis racket',
  44: 'bottle',
  46: 'wine glass',
  47: 'cup',
  48: 'fork',
  49: 'knife',
  50: 'spoon',
  51: 'bowl',
  52: 'banana',
  53: 'apple',
  54: 'sandwich',
  55: 'orange',
  56: 'broccoli',
  57: 'carrot',
  58: 'hot dog',
  59: 'pizza',
  60: 'donut',
  61: 'cake',
  62: 'chair',
  63: 'couch',
  64: 'potted plant',
  65: 'bed',
  67: 'dining table',
  70: 'toilet',
  72: 'tv',
  73: 'laptop',
  74: 'mouse',
  75: 'remote',
  76: 'keyboard',
  77: 'cell phone',
  78: 'microwave',
  79: 'oven',
  80: 'toaster',
  81: 'sink',
  82: 'refrigerator',
  84: 'book',
  85: 'clock',
  86: 'vase',
  87: 'scissors',
  88: 'teddy bear',
  89: 'hair drier',
  90: 'toothbrush',
};

export function sigmoid(x: number): number {
  // Numerically stable for large |x|.
  if (x >= 0) {
    const e = Math.exp(-x);
    return 1 / (1 + e);
  }
  const e = Math.exp(x);
  return e / (1 + e);
}

function clamp01(v: number): number {
  if (v < 0) return 0;
  if (v > 1) return 1;
  return v;
}

export function iou(a: Detection, b: Detection): number {
  const ix1 = Math.max(a.x1, b.x1);
  const iy1 = Math.max(a.y1, b.y1);
  const ix2 = Math.min(a.x2, b.x2);
  const iy2 = Math.min(a.y2, b.y2);
  const iw = Math.max(0, ix2 - ix1);
  const ih = Math.max(0, iy2 - iy1);
  const inter = iw * ih;
  if (inter <= 0) return 0;
  const areaA = Math.max(0, a.x2 - a.x1) * Math.max(0, a.y2 - a.y1);
  const areaB = Math.max(0, b.x2 - b.x1) * Math.max(0, b.y2 - b.y1);
  const union = areaA + areaB - inter;
  return union > 0 ? inter / union : 0;
}

/** Per-class NMS (IoU ≤ 0.5, top 50), returning detections sorted by confidence desc. */
function nmsPerClass(dets: Detection[]): Detection[] {
  const byClass = new Map<number, Detection[]>();
  for (const d of dets) {
    const list = byClass.get(d.cls);
    if (list) list.push(d);
    else byClass.set(d.cls, [d]);
  }
  const keptAll: Detection[] = [];
  for (const list of byClass.values()) {
    list.sort((a, b) => b.conf - a.conf || a.x1 - b.x1 || a.y1 - b.y1);
    const kept: Detection[] = [];
    for (const cand of list) {
      if (kept.length >= 50) break;
      let suppressed = false;
      for (const k of kept) {
        if (iou(cand, k) > 0.5) {
          suppressed = true;
          break;
        }
      }
      if (!suppressed) kept.push(cand);
    }
    for (const k of kept) keptAll.push(k);
  }
  keptAll.sort((a, b) => b.conf - a.conf || a.cls - b.cls || a.x1 - b.x1 || a.y1 - b.y1);
  return keptAll.slice(0, 50);
}

/**
 * Decode the raw dect-nano output `[5 + C, 9, 16]` (layout `out[(oc * 9 + y) * 16 + x]`)
 * into pixel-space detections, then apply per-class NMS.
 */
export function decodeOutput(
  out: Float32Array | Float64Array,
  nClasses: number,
  conf: number,
  imgW: number,
  imgH: number,
): Detection[] {
  if (!Number.isInteger(nClasses) || nClasses < 0) {
    throw new Error(`decodeOutput: invalid nClasses ${nClasses}`);
  }
  const expected = (5 + nClasses) * GRID_CELLS;
  if (out.length < expected) {
    throw new Error(
      `decodeOutput: output has ${out.length} values, expected ${expected} for ${nClasses} classes`,
    );
  }
  const dets: Detection[] = [];
  for (let gy = 0; gy < GRID_H; gy++) {
    for (let gx = 0; gx < GRID_W; gx++) {
      const cell = gy * GRID_W + gx;
      const objLogit = out[cell] ?? -Infinity;
      const score = sigmoid(objLogit);
      if (score < conf) continue;

      let cls = 0;
      let best = -Infinity;
      for (let i = 0; i < nClasses; i++) {
        const v = out[(5 + i) * GRID_CELLS + cell] ?? -Infinity;
        if (v > best) {
          best = v;
          cls = i;
        }
      }

      const tx = out[1 * GRID_CELLS + cell] ?? 0;
      const ty = out[2 * GRID_CELLS + cell] ?? 0;
      const tw = out[3 * GRID_CELLS + cell] ?? 0;
      const th = out[4 * GRID_CELLS + cell] ?? 0;

      const cx = (gx + sigmoid(tx)) / GRID_W;
      const cy = (gy + sigmoid(ty)) / GRID_H;
      const bw = sigmoid(tw);
      const bh = sigmoid(th);

      const nx1 = clamp01(cx - bw / 2);
      const ny1 = clamp01(cy - bh / 2);
      const nx2 = clamp01(cx + bw / 2);
      const ny2 = clamp01(cy + bh / 2);

      dets.push({
        cls,
        conf: score,
        x1: nx1 * imgW,
        y1: ny1 * imgH,
        x2: nx2 * imgW,
        y2: ny2 * imgH,
      });
    }
  }
  return nmsPerClass(dets);
}

/** Deterministic per-class colour (golden-angle hue step on the HSL wheel). */
export function classColor(cls: number): string {
  const raw = (cls * 137.508) % 360;
  const hue = raw < 0 ? raw + 360 : raw;
  return `hsl(${hue.toFixed(1)}, 72%, 55%)`;
}

function hslToRgb(h: number, s: number, l: number): [number, number, number] {
  const c = (1 - Math.abs(2 * l - 1)) * s;
  const x = c * (1 - Math.abs(((h / 60) % 2) - 1));
  const m = l - c / 2;
  let r: number;
  let g: number;
  let b: number;
  if (h < 60) [r, g, b] = [c, x, 0];
  else if (h < 120) [r, g, b] = [x, c, 0];
  else if (h < 180) [r, g, b] = [0, c, x];
  else if (h < 240) [r, g, b] = [0, x, c];
  else if (h < 300) [r, g, b] = [x, 0, c];
  else [r, g, b] = [c, 0, x];
  return [r + m, g + m, b + m];
}

function luminance([r, g, b]: [number, number, number]): number {
  const f = (v: number) => (v <= 0.03928 ? v / 12.92 : Math.pow((v + 0.055) / 1.055, 2.4));
  return 0.2126 * f(r) + 0.7152 * f(g) + 0.0722 * f(b);
}

function contrast(a: [number, number, number], b: [number, number, number]): number {
  const la = luminance(a);
  const lb = luminance(b);
  return (Math.max(la, lb) + 0.05) / (Math.min(la, lb) + 0.05);
}

const WHITE: [number, number, number] = [1, 1, 1];
const INK: [number, number, number] = [20 / 255, 20 / 255, 15 / 255];

/**
 * Background and foreground for a class chip or canvas label. The base class hue is
 * kept; lightness drops only as far as needed to reach 4.5:1 text contrast.
 */
export function classChipColors(cls: number): { bg: string; fg: string } {
  const raw = (cls * 137.508) % 360;
  const hue = raw < 0 ? raw + 360 : raw;
  let l = 0.55;
  for (let i = 0; i < 16; i++) {
    const rgb = hslToRgb(hue, 0.72, l);
    const pct = Math.round(l * 100);
    if (contrast(rgb, WHITE) >= 4.5) {
      return { bg: `hsl(${hue.toFixed(1)}, 72%, ${pct}%)`, fg: '#ffffff' };
    }
    if (contrast(rgb, INK) >= 4.5) {
      return { bg: `hsl(${hue.toFixed(1)}, 72%, ${pct}%)`, fg: '#14140f' };
    }
    l -= 0.03;
  }
  return { bg: `hsl(${hue.toFixed(1)}, 72%, 30%)`, fg: '#ffffff' };
}

export function drawBoxes(
  canvas: HTMLCanvasElement,
  img: HTMLImageElement,
  dets: Detection[],
  classes: string[],
): void {
  const w = img.naturalWidth || img.width;
  const h = img.naturalHeight || img.height;
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext('2d');
  if (!ctx) return;

  ctx.drawImage(img, 0, 0, w, h);
  const lineWidth = Math.max(2, Math.round(w / 300));
  const fontPx = Math.max(12, Math.round(w / 60));
  const textH = fontPx + 4;
  ctx.lineWidth = lineWidth;
  ctx.font = `${fontPx}px ui-monospace, monospace`;
  ctx.textBaseline = 'alphabetic';

  for (const d of dets) {
    const color = classColor(d.cls);
    const labelColors = classChipColors(d.cls);
    const x = d.x1;
    const y = d.y1;
    const bw = Math.max(0, d.x2 - d.x1);
    const bh = Math.max(0, d.y2 - d.y1);
    ctx.strokeStyle = color;
    ctx.strokeRect(x, y, bw, bh);

    const name = classes[d.cls] ?? `class-${d.cls}`;
    const label = `${name} ${d.conf.toFixed(2)}`;
    const tw = ctx.measureText(label).width + 8;
    const ly = Math.max(0, y - textH);
    ctx.fillStyle = labelColors.bg;
    ctx.fillRect(x, ly, tw, textH);
    ctx.fillStyle = labelColors.fg;
    ctx.fillText(label, x + 4, ly + textH - 4);
  }
}

function numericData(data: unknown, key: string): ArrayLike<number> {
  if (
    data instanceof Float32Array ||
    data instanceof Float64Array ||
    data instanceof Int32Array ||
    data instanceof Uint32Array ||
    data instanceof Int16Array ||
    data instanceof Uint16Array ||
    data instanceof Int8Array ||
    data instanceof Uint8Array
  ) {
    return data;
  }
  if (Array.isArray(data)) {
    const arr = data as unknown[];
    if (arr.every((v) => typeof v === 'number')) return arr as number[];
  }
  throw new Error(`decodeSSDLite: expected numeric tensor data for "${key}"`);
}

/** Decode SSDLite outputs (boxes `[ymin, xmin, ymax, xmax]` normalized) into detections. */
export function decodeSSDLite(outputs: Record<string, { data: unknown }>): BaseDetection[] {
  const numDetTensor = outputs['num_detections:0'];
  const boxesTensor = outputs['detection_boxes:0'];
  const scoresTensor = outputs['detection_scores:0'];
  const classesTensor = outputs['detection_classes:0'];
  if (!numDetTensor || !boxesTensor || !scoresTensor || !classesTensor) return [];

  const numDetData = numericData(numDetTensor.data, 'num_detections:0');
  const boxes = numericData(boxesTensor.data, 'detection_boxes:0');
  const scores = numericData(scoresTensor.data, 'detection_scores:0');
  const classes = numericData(classesTensor.data, 'detection_classes:0');

  const requested = Math.max(0, Math.round(Number(numDetData[0] ?? 0)));
  const maxByBoxes = Math.floor(boxes.length / 4);
  const count = Math.min(requested, maxByBoxes, scores.length, classes.length);

  const dets: BaseDetection[] = [];
  for (let i = 0; i < count; i++) {
    const score = scores[i] ?? 0;
    const classId = Math.round(classes[i] ?? 0);
    const label = COCO_CLASSES[classId] ?? `class-${classId}`;
    const box: [number, number, number, number] = [
      boxes[i * 4] ?? 0,
      boxes[i * 4 + 1] ?? 0,
      boxes[i * 4 + 2] ?? 0,
      boxes[i * 4 + 3] ?? 0,
    ];
    dets.push({ score, classId, label, box });
  }
  return dets;
}

export function drawBaseDetections(
  canvas: HTMLCanvasElement,
  img: HTMLImageElement,
  dets: BaseDetection[],
  threshold: number,
): void {
  const w = img.naturalWidth || img.width;
  const h = img.naturalHeight || img.height;
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext('2d');
  if (!ctx) return;

  ctx.drawImage(img, 0, 0, w, h);
  const kept = dets.filter((d) => d.score >= threshold);
  ctx.lineWidth = Math.max(2, Math.round(w / 300));
  const fontPx = Math.max(12, Math.round(w / 60));
  ctx.font = `${fontPx}px ui-monospace, monospace`;
  ctx.textBaseline = 'alphabetic';

  for (const d of kept) {
    const [ymin, xmin, ymax, xmax] = d.box;
    const x = xmin * w;
    const y = ymin * h;
    const bw = (xmax - xmin) * w;
    const bh = (ymax - ymin) * h;
    const color = classColor(d.classId);
    const labelColors = classChipColors(d.classId);
    ctx.strokeStyle = color;
    ctx.strokeRect(x, y, bw, bh);

    const label = `${d.label} ${(d.score * 100).toFixed(1)}%`;
    const textH = fontPx + 4;
    const tw = ctx.measureText(label).width + 8;
    const ly = Math.max(0, y - textH);
    ctx.fillStyle = labelColors.bg;
    ctx.fillRect(x, ly, tw, textH);
    ctx.fillStyle = labelColors.fg;
    ctx.fillText(label, x + 4, ly + textH - 4);
  }
}
