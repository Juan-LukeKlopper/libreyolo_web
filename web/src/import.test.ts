import { describe, expect, it } from 'vitest';
import {
  baseName,
  classNamesFromText,
  parseCocoJson,
  parseDectJson,
  parseYoloLabels,
} from './import';

describe('parseDectJson', () => {
  it('reads classes, images and boxes', () => {
    const res = parseDectJson({
      classes: ['cone', 'ball'],
      images: [
        { name: 'scene-01.webp', w: 640, h: 400, boxes: [{ cls: 1, x1: 10, y1: 20, x2: 30, y2: 50 }] },
        { name: 'folder/scene-02.webp', w: 640, h: 400, boxes: [[0, 1, 2, 3, 4]] },
      ],
    });
    expect(res.format).toBe('dect');
    expect(res.classes).toEqual(['cone', 'ball']);
    expect(res.items).toHaveLength(2);
    expect(res.items[0]?.name).toBe('scene-01.webp');
    expect(res.items[0]?.boxes[0]).toEqual({ cls: 1, x1: 10, y1: 20, x2: 30, y2: 50 });
    expect(res.items[1]?.name).toBe('scene-02.webp');
    expect(res.items[1]?.boxes[0]).toEqual({ cls: 0, x1: 1, y1: 2, x2: 3, y2: 4 });
  });

  it('skips boxes with unknown class indexes and warns', () => {
    const res = parseDectJson({
      classes: ['cone'],
      images: [{ name: 'a.png', w: 100, h: 100, boxes: [{ cls: 3, x1: 1, y1: 1, x2: 9, y2: 9 }] }],
    });
    expect(res.items[0]?.boxes).toHaveLength(0);
    expect(res.warnings.join(' ')).toMatch(/unknown class/);
  });

  it('rejects non-dataset JSON', () => {
    expect(() => parseDectJson({ images: [] })).toThrow(/classes/);
    expect(() => parseDectJson(null)).toThrow(/JSON object/);
  });
});

describe('parseCocoJson', () => {
  const coco = {
    categories: [
      { id: 10, name: 'cone' },
      { id: 20, name: 'ball' },
    ],
    images: [
      { id: 1, file_name: 'images/scene-01.jpg', width: 100, height: 80 },
      { id: 2, file_name: 'scene-02.jpg', width: 100, height: 80 },
    ],
    annotations: [
      { image_id: 1, category_id: 20, bbox: [10, 20, 30, 40] },
      { image_id: 1, category_id: 10, bbox: [-10, 70, 40, 40] },
      { image_id: 99, category_id: 10, bbox: [1, 1, 5, 5] },
      { image_id: 2, category_id: 77, bbox: [1, 1, 5, 5] },
    ],
  };

  it('maps categories and converts xywh boxes to pixels', () => {
    const res = parseCocoJson(coco);
    expect(res.format).toBe('coco');
    expect(res.classes).toEqual(['cone', 'ball']);
    expect(res.items.map((i) => i.name)).toEqual(['scene-01.jpg', 'scene-02.jpg']);
    expect(res.items[0]?.boxes[0]).toEqual({ cls: 1, x1: 10, y1: 20, x2: 40, y2: 60 });
    // second box is clamped to the image bounds
    expect(res.items[0]?.boxes[1]).toEqual({ cls: 0, x1: 0, y1: 70, x2: 30, y2: 80 });
    expect(res.items[1]?.boxes).toHaveLength(0);
    expect(res.warnings.join(' ')).toMatch(/2 annotation/);
  });

  it('requires categories and images', () => {
    expect(() => parseCocoJson({ images: [] })).toThrow(/categories/);
    expect(() => parseCocoJson({ categories: [{ id: 1, name: 'a' }] })).toThrow(/images/);
  });
});

describe('parseYoloLabels', () => {
  it('converts normalized cx cy w h to pixel boxes', () => {
    const res = parseYoloLabels(
      [{ name: 'scene-01.txt', text: '1 0.5 0.5 0.2 0.4\n' }],
      ['cone', 'ball'],
      { 'scene-01.webp': { w: 200, h: 100 } },
    );
    expect(res.format).toBe('yolo');
    expect(res.classes).toEqual(['cone', 'ball']);
    expect(res.items[0]).toMatchObject({ name: 'scene-01.webp', w: 200, h: 100 });
    expect(res.items[0]?.boxes[0]).toEqual({ cls: 1, x1: 80, y1: 30, x2: 120, y2: 70 });
  });

  it('extends the class list for unnamed indexes and warns on missing images', () => {
    const res = parseYoloLabels(
      [
        { name: 'a.txt', text: '2 0.5 0.5 0.5 0.5\n' },
        { name: 'b.txt', text: '0 0.5 0.5 0.5 0.5\n' },
      ],
      ['cone'],
      { 'a.png': { w: 100, h: 100 } },
    );
    expect(res.classes).toEqual(['cone', 'class 1', 'class 2']);
    expect(res.items).toHaveLength(1);
    expect(res.warnings.join(' ')).toMatch(/b\.txt/);
  });

  it('drops malformed lines with a warning', () => {
    const res = parseYoloLabels(
      [{ name: 'a.txt', text: 'nonsense line\n0 0.5 0.5 0 0.4\n' }],
      [],
      { 'a.png': { w: 100, h: 100 } },
    );
    expect(res.items[0]?.boxes).toHaveLength(0);
    expect(res.warnings.join(' ')).toMatch(/2 unusable/);
  });
});

describe('helpers', () => {
  it('baseName strips directories in both slash styles', () => {
    expect(baseName('a/b/c.png')).toBe('c.png');
    expect(baseName('C:\\data\\img.jpg')).toBe('img.jpg');
    expect(baseName('plain.png')).toBe('plain.png');
  });

  it('classNamesFromText skips blanks and comments', () => {
    expect(classNamesFromText('cone\n\n# note\nball\n')).toEqual(['cone', 'ball']);
  });
});
