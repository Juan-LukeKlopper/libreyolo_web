export const INPUT_W = 128;
export const INPUT_H = 72;

export function loadImageFromUrl(url: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error(`Failed to load image: ${url}`));
    img.src = url;
  });
}

export function loadImageFromFile(file: File): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const url = URL.createObjectURL(file);
    const img = new Image();
    img.onload = () => {
      URL.revokeObjectURL(url);
      resolve(img);
    };
    img.onerror = () => {
      URL.revokeObjectURL(url);
      reject(new Error(`Failed to decode image file: ${file.name}`));
    };
    img.src = url;
  });
}

/** Draw the image onto a canvas and return its RGB pixels (row-major, 3 bytes/px). */
export function imageToRgb(img: HTMLImageElement): { data: Uint8Array; w: number; h: number } {
  const w = img.naturalWidth || img.width;
  const h = img.naturalHeight || img.height;
  if (w <= 0 || h <= 0) throw new Error('image has zero dimensions');
  const canvas = document.createElement('canvas');
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  if (!ctx) throw new Error('2D canvas context unavailable');
  ctx.drawImage(img, 0, 0, w, h);
  const { data } = ctx.getImageData(0, 0, w, h); // RGBA
  const rgb = new Uint8Array(w * h * 3);
  for (let i = 0, j = 0; i < data.length; i += 4, j += 3) {
    rgb[j] = data[i] ?? 0;
    rgb[j + 1] = data[i + 1] ?? 0;
    rgb[j + 2] = data[i + 2] ?? 0;
  }
  return { data: rgb, w, h };
}

/**
 * Bilinear resize of an RGB uint8 image to 128×72, returning CHW f64 scaled to [0, 1].
 *
 * Pixel-centre sampling, identical to the Rust/numpy reference:
 *   fx = (x + 0.5) * Win / Wout - 0.5  (clamped to [0, Win - 1])
 *   fy = (y + 0.5) * Hin / Hout - 0.5  (clamped to [0, Hin - 1])
 *   v = (1-dy)*((1-dx)*p(y0,x0) + dx*p(y0,x1)) + dy*((1-dx)*p(y1,x0) + dx*p(y1,x1))
 * Stored at out[(c * 72 + y) * 128 + x] = v / 255.
 */
export function resizeBilinear(rgb: Uint8Array, w: number, h: number): Float64Array {
  if (!Number.isInteger(w) || !Number.isInteger(h) || w <= 0 || h <= 0) {
    throw new Error(`invalid source dimensions ${w}x${h}`);
  }
  if (rgb.length < w * h * 3) {
    throw new Error(`rgb buffer too small: got ${rgb.length}, expected ${w * h * 3} for ${w}x${h}`);
  }
  const out = new Float64Array(3 * INPUT_H * INPUT_W);
  const maxX = w - 1;
  const maxY = h - 1;

  // Precompute the horizontal taps once per output column.
  const x0s = new Int32Array(INPUT_W);
  const x1s = new Int32Array(INPUT_W);
  const dxs = new Float64Array(INPUT_W);
  for (let x = 0; x < INPUT_W; x++) {
    let fx = ((x + 0.5) * w) / INPUT_W - 0.5;
    if (fx < 0) fx = 0;
    else if (fx > maxX) fx = maxX;
    const x0 = Math.floor(fx);
    const x1 = Math.min(x0 + 1, maxX);
    x0s[x] = x0;
    x1s[x] = x1;
    dxs[x] = fx - x0;
  }

  for (let y = 0; y < INPUT_H; y++) {
    let fy = ((y + 0.5) * h) / INPUT_H - 0.5;
    if (fy < 0) fy = 0;
    else if (fy > maxY) fy = maxY;
    const y0 = Math.floor(fy);
    const y1 = Math.min(y0 + 1, maxY);
    const dy = fy - y0;
    const row0 = y0 * w * 3;
    const row1 = y1 * w * 3;

    for (let x = 0; x < INPUT_W; x++) {
      const x0 = x0s[x] ?? 0;
      const x1 = x1s[x] ?? 0;
      const dx = dxs[x] ?? 0;
      const i00 = row0 + x0 * 3;
      const i01 = row0 + x1 * 3;
      const i10 = row1 + x0 * 3;
      const i11 = row1 + x1 * 3;
      const ox = y * INPUT_W + x;
      for (let c = 0; c < 3; c++) {
        const p00 = rgb[i00 + c] ?? 0;
        const p01 = rgb[i01 + c] ?? 0;
        const p10 = rgb[i10 + c] ?? 0;
        const p11 = rgb[i11 + c] ?? 0;
        const top = (1 - dx) * p00 + dx * p01;
        const bottom = (1 - dx) * p10 + dx * p11;
        const v = (1 - dy) * top + dy * bottom;
        out[c * INPUT_H * INPUT_W + ox] = v / 255;
      }
    }
  }
  return out;
}

export interface RgbImage {
  data: Uint8Array;
  w: number;
  h: number;
}

interface CachedRgb extends RgbImage {
  src: string;
}

const rgbCache = new WeakMap<HTMLImageElement, CachedRgb>();
const chwCache = new WeakMap<HTMLImageElement, { rgb: RgbImage; chw: Float64Array }>();

function imageKey(img: HTMLImageElement): string {
  return img.currentSrc || img.src || '';
}

/** `imageToRgb` memoised per image element (invalidated if the source changes). */
export function cachedImageToRgb(img: HTMLImageElement): RgbImage {
  const src = imageKey(img);
  const hit = rgbCache.get(img);
  if (hit && hit.src === src) return hit;
  const fresh = imageToRgb(img);
  const entry: CachedRgb = { data: fresh.data, w: fresh.w, h: fresh.h, src };
  rgbCache.set(img, entry);
  return entry;
}

/** `resizeBilinear` of the cached RGB pixels, memoised per image element. */
export function cachedChw(img: HTMLImageElement): Float64Array {
  const rgb = cachedImageToRgb(img);
  const hit = chwCache.get(img);
  if (hit && hit.rgb === rgb) return hit.chw;
  const chw = resizeBilinear(rgb.data, rgb.w, rgb.h);
  chwCache.set(img, { rgb, chw });
  return chw;
}
