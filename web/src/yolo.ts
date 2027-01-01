/**
 * Base detector: LibreYOLO26m (COCO, 80 classes) exported to ONNX.
 *
 * Mirrors the reference implementation shipped with libreyolo (preprocess /
 * letterbox + postprocess) for the exported ONNX graph:
 *   input  images  float32 [1, 3, 640, 640]  (centered letterbox on 114, RGB, /255)
 *   output boxes   float32 [1, 8400, 4]      x1,y1,x2,y2 in 640-canvas pixels
 *   output scores  float32 [1, 8400, 80]     sigmoid scores
 * Postprocess: undo letterbox, clip to image, drop empty boxes, keep scores > conf,
 * per-class NMS (IoU 0.45) on the raw canvas boxes, top 300.
 */
import { cachedImageToRgb } from './image';
import { initOrt } from './ort';

import type { BaseDetection } from './types';

export const YOLO_INPUT_SIZE = 640;
export const YOLO_CONF = 0.25;
export const YOLO_IOU = 0.45;
export const YOLO_MAX_DET = 300;
export const YOLO_MODEL_PATH = './model/libreyolo26m.onnx';

/** LibreYOLO26 COCO class names, index = class id (0..79). */
export const YOLO_NAMES: readonly string[] = [
  'person',
  'bicycle',
  'car',
  'motorcycle',
  'airplane',
  'bus',
  'train',
  'truck',
  'boat',
  'traffic light',
  'fire hydrant',
  'stop sign',
  'parking meter',
  'bench',
  'bird',
  'cat',
  'dog',
  'horse',
  'sheep',
  'cow',
  'elephant',
  'bear',
  'zebra',
  'giraffe',
  'backpack',
  'umbrella',
  'handbag',
  'tie',
  'suitcase',
  'frisbee',
  'skis',
  'snowboard',
  'sports ball',
  'kite',
  'baseball bat',
  'baseball glove',
  'skateboard',
  'surfboard',
  'tennis racket',
  'bottle',
  'wine glass',
  'cup',
  'fork',
  'knife',
  'spoon',
  'bowl',
  'banana',
  'apple',
  'sandwich',
  'orange',
  'broccoli',
  'carrot',
  'hot dog',
  'pizza',
  'donut',
  'cake',
  'chair',
  'couch',
  'potted plant',
  'bed',
  'dining table',
  'toilet',
  'tv',
  'laptop',
  'mouse',
  'remote',
  'keyboard',
  'cell phone',
  'microwave',
  'oven',
  'toaster',
  'sink',
  'refrigerator',
  'book',
  'clock',
  'vase',
  'scissors',
  'teddy bear',
  'hair drier',
  'toothbrush',
];

const letterboxCache = new WeakMap<HTMLImageElement, { rgb: { data: Uint8Array; w: number; h: number }; lb: Letterboxed }>();

/** Letterbox of the cached RGB pixels, memoised per image element. */
export function cachedLetterbox(img: HTMLImageElement): Letterboxed {
  const rgb = cachedImageToRgb(img);
  const hit = letterboxCache.get(img);
  if (hit && hit.rgb === rgb) return hit.lb;
  const lb = letterboxYolo(rgb.data, rgb.w, rgb.h);
  letterboxCache.set(img, { rgb, lb });
  return lb;
}

export interface YoloRunner {
  detect(img: HTMLImageElement, conf?: number): Promise<BaseDetection[]>;
  dispose(): void;
}

export interface Letterboxed {
  data: Float32Array; // CHW [3, 640, 640], /255
  left: number;
  top: number;
  ratio: number;
  width: number;
  height: number;
}

/**
 * Centered letterbox like libreyolo26's preprocess: resize with pixel-centre
 * bilinear, round to uint8, paste on a 114-gray 640 canvas, scale to /255 CHW.
 */
export function letterboxYolo(rgb: Uint8Array, w: number, h: number): Letterboxed {
  const size = YOLO_INPUT_SIZE;
  const ratio = Math.min(size / h, size / w);
  const nh = Math.max(1, Math.round(h * ratio));
  const nw = Math.max(1, Math.round(w * ratio));
  const left = Math.floor((size - nw) / 2);
  const top = Math.floor((size - nh) / 2);
  const data = new Float32Array(3 * size * size);
  const pad = 114 / 255;
  data.fill(pad);

  const plane = size * size;
  const sxScale = w / nw;
  const syScale = h / nh;
  const xs = new Float64Array(nw);
  for (let dx = 0; dx < nw; dx++) {
    let fx = (dx + 0.5) * sxScale - 0.5;
    if (fx < 0) fx = 0;
    else if (fx > w - 1) fx = w - 1;
    xs[dx] = fx;
  }
  for (let dy = 0; dy < nh; dy++) {
    let fy = (dy + 0.5) * syScale - 0.5;
    if (fy < 0) fy = 0;
    else if (fy > h - 1) fy = h - 1;
    const y0 = Math.floor(fy);
    const y1 = Math.min(y0 + 1, h - 1);
    const wy = fy - y0;
    const row = top + dy;
    for (let dx = 0; dx < nw; dx++) {
      const fx = xs[dx] ?? 0;
      const x0 = Math.floor(fx);
      const x1 = Math.min(x0 + 1, w - 1);
      const wx = fx - x0;
      const col = left + dx;
      const i00 = (y0 * w + x0) * 3;
      const i01 = (y0 * w + x1) * 3;
      const i10 = (y1 * w + x0) * 3;
      const i11 = (y1 * w + x1) * 3;
      for (let ch = 0; ch < 3; ch++) {
        const p00 = rgb[i00 + ch] ?? 0;
        const p01 = rgb[i01 + ch] ?? 0;
        const p10 = rgb[i10 + ch] ?? 0;
        const p11 = rgb[i11 + ch] ?? 0;
        const topRow = (1 - wx) * p00 + wx * p01;
        const botRow = (1 - wx) * p10 + wx * p11;
        const v = (1 - wy) * topRow + wy * botRow;
        const q = Math.min(255, Math.max(0, Math.round(v)));
        data[ch * plane + row * size + col] = q / 255;
      }
    }
  }
  return { data, left, top, ratio, width: w, height: h };
}

function iouRaw(a: readonly number[], b: readonly number[]): number {
  const x1 = Math.max(a[0] ?? 0, b[0] ?? 0);
  const y1 = Math.max(a[1] ?? 0, b[1] ?? 0);
  const x2 = Math.min(a[2] ?? 0, b[2] ?? 0);
  const y2 = Math.min(a[3] ?? 0, b[3] ?? 0);
  const iw = Math.max(0, x2 - x1);
  const ih = Math.max(0, y2 - y1);
  const inter = iw * ih;
  const aw = Math.max(0, (a[2] ?? 0) - (a[0] ?? 0)) * Math.max(0, (a[3] ?? 0) - (a[1] ?? 0));
  const bw = Math.max(0, (b[2] ?? 0) - (b[0] ?? 0)) * Math.max(0, (b[3] ?? 0) - (b[1] ?? 0));
  const union = aw + bw - inter;
  return union > 0 ? inter / union : 0;
}

/**
 * Decode LibreYOLO26 boxes/scores into normalized [ymin, xmin, ymax, xmax]
 * detections sorted by score (after clipping and per-class NMS).
 */
export function decodeYolo(
  boxes: Float32Array,
  scores: Float32Array,
  nClasses: number,
  conf: number,
  imgW: number,
  imgH: number,
  left: number,
  top: number,
  ratio: number,
): BaseDetection[] {
  const cells = Math.floor(boxes.length / 4);
  interface Cand {
    score: number;
    cls: number;
    raw: [number, number, number, number];
    x1: number;
    y1: number;
    x2: number;
    y2: number;
  }
  const cands: Cand[] = [];
  for (let c = 0; c < cells; c++) {
    const bx1 = ((boxes[c * 4] ?? 0) - left) / ratio;
    const by1 = ((boxes[c * 4 + 1] ?? 0) - top) / ratio;
    const bx2 = ((boxes[c * 4 + 2] ?? 0) - left) / ratio;
    const by2 = ((boxes[c * 4 + 3] ?? 0) - top) / ratio;
    const x1 = Math.min(imgW, Math.max(0, bx1));
    const y1 = Math.min(imgH, Math.max(0, by1));
    const x2 = Math.min(imgW, Math.max(0, bx2));
    const y2 = Math.min(imgH, Math.max(0, by2));
    if (!(x2 > x1 && y2 > y1)) continue;
    const base = c * nClasses;
    for (let k = 0; k < nClasses; k++) {
      const sc = scores[base + k] ?? 0;
      if (sc > conf) {
        cands.push({
          score: sc,
          cls: k,
          raw: [
            boxes[c * 4] ?? 0,
            boxes[c * 4 + 1] ?? 0,
            boxes[c * 4 + 2] ?? 0,
            boxes[c * 4 + 3] ?? 0,
          ],
          x1,
          y1,
          x2,
          y2,
        });
      }
    }
  }
  cands.sort((a, b) => b.score - a.score);
  const kept: Cand[] = [];
  for (const cand of cands) {
    let keep = true;
    for (let i = kept.length - 1; i >= 0; i--) {
      const prev = kept[i];
      if (prev && prev.cls === cand.cls && iouRaw(prev.raw, cand.raw) > YOLO_IOU) {
        keep = false;
        break;
      }
    }
    if (keep) kept.push(cand);
    if (kept.length >= YOLO_MAX_DET) break;
  }
  return kept.map((k) => ({
    score: k.score,
    classId: k.cls,
    label: YOLO_NAMES[k.cls] ?? `class-${k.cls}`,
    box: [k.y1 / imgH, k.x1 / imgW, k.y2 / imgH, k.x2 / imgW],
  }));
}

export async function createYoloRunner(): Promise<YoloRunner> {
  await initOrt();
  const session = await ort.InferenceSession.create(
    new URL(YOLO_MODEL_PATH, document.baseURI).href,
    { executionProviders: ['wasm'], graphOptimizationLevel: 'all' },
  );
  let disposed = false;
  return {
    async detect(img: HTMLImageElement, conf: number = YOLO_CONF): Promise<BaseDetection[]> {
      if (disposed) throw new Error('LibreYOLO runner has been disposed');
      const { w, h } = cachedImageToRgb(img);
      const lb = cachedLetterbox(img);
      const tensor = new ort.Tensor('float32', lb.data, [1, 3, YOLO_INPUT_SIZE, YOLO_INPUT_SIZE]);
      const results = await session.run({ images: tensor });
      const boxes = results['boxes'];
      const scores = results['scores'];
      if (!boxes || !scores) throw new Error('LibreYOLO session outputs missing (boxes/scores)');
      const boxData = boxes.data;
      const scoreData = scores.data;
      if (!(boxData instanceof Float32Array) || !(scoreData instanceof Float32Array)) {
        throw new Error('LibreYOLO output tensors are not Float32Array');
      }
      return decodeYolo(
        boxData,
        scoreData,
        YOLO_NAMES.length,
        conf,
        w,
        h,
        lb.left,
        lb.top,
        lb.ratio,
      );
    },
    dispose(): void {
      if (disposed) return;
      disposed = true;
      void session.release().catch(() => undefined);
    },
  };
}
