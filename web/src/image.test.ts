import { describe, expect, it } from 'vitest';

import { INPUT_H, INPUT_W, cachedChw, cachedImageToRgb, resizeBilinear } from './image';

describe('resizeBilinear', () => {
  it('matches the pixel-centre bilinear formula on a 2x2 image', () => {
    // 2x2 RGB: (0,0)=(10,0,20) (1,0)=(30,0,40) (0,1)=(50,0,60) (1,1)=(70,0,80)
    const rgb = new Uint8Array([10, 0, 20, 30, 0, 40, 50, 0, 60, 70, 0, 80]);
    const out = resizeBilinear(rgb, 2, 2);
    expect(out).toBeInstanceOf(Float64Array);
    expect(out.length).toBe(3 * INPUT_H * INPUT_W);
    expect(out.length).toBe(3 * 72 * 128);

    // Output pixels outside the source range clamp to the edge pixels.
    expect(out[0]).toBeCloseTo(10 / 255, 12); // x=0,y=0 → p(0,0)
    expect(out[127]).toBeCloseTo(30 / 255, 12); // x=127,y=0 → p(0,1)
    expect(out[71 * 128]).toBeCloseTo(50 / 255, 12); // x=0,y=71 → p(1,0)
    expect(out[71 * 128 + 127]).toBeCloseTo(70 / 255, 12); // x=127,y=71 → p(1,1)

    // Channel 1 (G) is zero everywhere.
    expect(out[72 * 128]).toBe(0);
    expect(out[72 * 128 + 36 * 128 + 64]).toBe(0);

    // Hand-computed interior pixel (x=64, y=36):
    //   dx = (64+0.5)*2/128 - 0.5 = 65/128
    //   dy = (36+0.5)*2/72 - 0.5  = 37/72
    //   R = 10 + 20*dx + 40*dy   (row0 blend + dy*(row1-row0))
    //   B = 20 + 20*dx + 40*dy
    const idx = 36 * 128 + 64;
    const expectedR = (10 + 20 * (65 / 128) + 40 * (37 / 72)) / 255;
    const expectedB = (20 + 20 * (65 / 128) + 40 * (37 / 72)) / 255;
    expect(out[idx]).toBeCloseTo(expectedR, 12);
    expect(out[72 * 128 + idx]).toBe(0);
    expect(out[2 * 72 * 128 + idx]).toBeCloseTo(expectedB, 12);
  });

  it('fills a constant image with value/255 in CHW layout', () => {
    const w = 3;
    const h = 2;
    const rgb = new Uint8Array(w * h * 3);
    for (let i = 0; i < w * h; i++) {
      rgb[i * 3] = 7;
      rgb[i * 3 + 1] = 128;
      rgb[i * 3 + 2] = 255;
    }
    const out = resizeBilinear(rgb, w, h);
    const plane = INPUT_W * INPUT_H;
    for (let y = 0; y < INPUT_H; y++) {
      for (let x = 0; x < INPUT_W; x++) {
        const i = y * INPUT_W + x;
        expect(out[i]).toBeCloseTo(7 / 255, 12);
        expect(out[plane + i]).toBeCloseTo(128 / 255, 12);
        expect(out[2 * plane + i]).toBeCloseTo(255 / 255, 12);
      }
    }
  });

  it('scales a 1x1 image to the full output', () => {
    const out = resizeBilinear(new Uint8Array([3, 4, 5]), 1, 1);
    const plane = INPUT_W * INPUT_H;
    expect(out[0]).toBeCloseTo(3 / 255, 12);
    expect(out[plane]).toBeCloseTo(4 / 255, 12);
    expect(out[2 * plane]).toBeCloseTo(5 / 255, 12);
    expect(out[plane * 3 - 1]).toBeCloseTo(5 / 255, 12);
  });

  it('does not mutate the input buffer', () => {
    const rgb = new Uint8Array([10, 0, 20, 30, 0, 40, 50, 0, 60, 70, 0, 80]);
    const copy = Uint8Array.from(rgb);
    resizeBilinear(rgb, 2, 2);
    expect(rgb).toEqual(copy);
  });

  it('rejects invalid dimensions and short buffers', () => {
    expect(() => resizeBilinear(new Uint8Array(12), 2, 2)).not.toThrow();
    expect(() => resizeBilinear(new Uint8Array(4), 2, 2)).toThrow(/too small/);
    expect(() => resizeBilinear(new Uint8Array(0), 0, 0)).toThrow();
    expect(() => resizeBilinear(new Uint8Array(12), 2.5, 2)).toThrow();
  });
});

describe('preprocess caches', () => {
  it('decodes each image element once and re-decodes when src changes', () => {
    let draws = 0;
    const canvas = {
      width: 0,
      height: 0,
      getContext: () => ({
        drawImage: () => {
          draws++;
        },
        getImageData: (_x: number, _y: number, w: number, h: number) => ({
          data: new Uint8ClampedArray(w * h * 4).fill(180),
        }),
      }),
    };
    const globals = globalThis as unknown as { document?: { createElement: () => unknown } };
    const previous = globals.document;
    globals.document = { createElement: () => canvas };
    try {
      const img = {
        naturalWidth: 2,
        naturalHeight: 2,
        src: 'scene-01.webp',
        currentSrc: 'scene-01.webp',
      } as unknown as HTMLImageElement;
      const rgb1 = cachedImageToRgb(img);
      const rgb2 = cachedImageToRgb(img);
      expect(rgb2).toBe(rgb1);
      expect(draws).toBe(1);

      const chw1 = cachedChw(img);
      const chw2 = cachedChw(img);
      expect(chw2).toBe(chw1);
      expect(draws).toBe(1);
      expect(chw1).toHaveLength(3 * INPUT_H * INPUT_W);

      const mutable = img as unknown as { src: string; currentSrc: string };
      mutable.src = 'scene-02.webp';
      mutable.currentSrc = 'scene-02.webp';
      const rgb3 = cachedImageToRgb(img);
      expect(rgb3).not.toBe(rgb1);
      expect(draws).toBe(2);
    } finally {
      globals.document = previous;
    }
  });
});
