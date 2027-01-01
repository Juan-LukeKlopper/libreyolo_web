import type { Box } from './types';

export type ImportFormat = 'dect' | 'coco' | 'yolo';

export interface ImportItem {
  name: string;
  w: number;
  h: number;
  boxes: Box[];
}

export interface ParsedImport {
  format: ImportFormat;
  classes: string[];
  items: ImportItem[];
  warnings: string[];
}

export function baseName(path: string): string {
  const clean = path.replace(/\\/g, '/');
  const slash = clean.lastIndexOf('/');
  return slash >= 0 ? clean.slice(slash + 1) : clean;
}

function isObject(v: unknown): v is Record<string, unknown> {
  return typeof v === 'object' && v !== null && !Array.isArray(v);
}

function num(v: unknown): number {
  return typeof v === 'number' && Number.isFinite(v) ? v : NaN;
}

interface DectEntry {
  name?: unknown;
  w?: unknown;
  h?: unknown;
  boxes?: unknown;
}

interface DectRaw {
  classes?: unknown;
  images?: unknown;
}

interface BoxRaw {
  cls?: unknown;
  x1?: unknown;
  y1?: unknown;
  x2?: unknown;
  y2?: unknown;
}

/** Parse the dect dataset.json shape: `{ classes: string[], images: [{ name, w, h, boxes }] }`. */
export function parseDectJson(raw: unknown): ParsedImport {
  if (!isObject(raw)) throw new Error('dataset.json must be a JSON object');
  const doc = raw as unknown as DectRaw;
  if (!Array.isArray(doc.classes) || !doc.classes.every((c) => typeof c === 'string')) {
    throw new Error('dataset.json: "classes" must be an array of class names');
  }
  if (!Array.isArray(doc.images)) {
    throw new Error('dataset.json: "images" must be an array');
  }
  const classes = (doc.classes as string[]).map((c) => c.trim()).filter((c) => c.length > 0);
  const warnings: string[] = [];
  const items: ImportItem[] = [];
  for (const rawEntry of doc.images as unknown[]) {
    if (!isObject(rawEntry)) {
      warnings.push('Skipped an image entry that is not an object.');
      continue;
    }
    const entry = rawEntry as unknown as DectEntry;
    if (typeof entry.name !== 'string') {
      warnings.push('Skipped an image entry without a "name".');
      continue;
    }
    const name = entry.name;
    const w = num(entry.w);
    const h = num(entry.h);
    const boxes: Box[] = [];
    const rawBoxes = Array.isArray(entry.boxes) ? entry.boxes : [];
    for (const rb of rawBoxes) {
      let cls = NaN;
      let x1 = NaN;
      let y1 = NaN;
      let x2 = NaN;
      let y2 = NaN;
      if (isObject(rb)) {
        const b = rb as unknown as BoxRaw;
        cls = num(b.cls);
        x1 = num(b.x1);
        y1 = num(b.y1);
        x2 = num(b.x2);
        y2 = num(b.y2);
      } else if (Array.isArray(rb) && rb.length >= 5) {
        cls = num(rb[0]);
        x1 = num(rb[1]);
        y1 = num(rb[2]);
        x2 = num(rb[3]);
        y2 = num(rb[4]);
      }
      if (![cls, x1, y1, x2, y2].every((v) => Number.isFinite(v))) {
        warnings.push(`${name}: skipped a box with non-numeric fields.`);
        continue;
      }
      if (!Number.isInteger(cls) || cls < 0 || cls >= classes.length) {
        warnings.push(`${name}: skipped a box with class index ${cls} (unknown class).`);
        continue;
      }
      boxes.push({ cls, x1, y1, x2, y2 });
    }
    items.push({
      name: baseName(name),
      w: Number.isFinite(w) && w > 0 ? w : 0,
      h: Number.isFinite(h) && h > 0 ? h : 0,
      boxes,
    });
  }
  if (items.length === 0) throw new Error('dataset.json: no images found');
  return { format: 'dect', classes, items, warnings };
}

interface CocoCategory {
  id?: unknown;
  name?: unknown;
}
interface CocoImage {
  id?: unknown;
  file_name?: unknown;
  width?: unknown;
  height?: unknown;
}
interface CocoAnnotation {
  image_id?: unknown;
  category_id?: unknown;
  bbox?: unknown;
}
interface CocoRaw {
  categories?: unknown;
  images?: unknown;
  annotations?: unknown;
}

/** Parse COCO detection JSON: `categories`, `images` (file_name/width/height), `annotations` (bbox xywh). */
export function parseCocoJson(raw: unknown): ParsedImport {
  if (!isObject(raw)) throw new Error('COCO file must be a JSON object');
  const doc = raw as unknown as CocoRaw;
  if (!Array.isArray(doc.categories)) throw new Error('COCO file: "categories" array is missing');
  if (!Array.isArray(doc.images)) throw new Error('COCO file: "images" array is missing');
  if (doc.annotations !== undefined && !Array.isArray(doc.annotations)) {
    throw new Error('COCO file: "annotations" must be an array');
  }
  const warnings: string[] = [];
  const classes: string[] = [];
  const catIndex = new Map<number, number>();
  for (const rawCat of doc.categories as unknown[]) {
    if (!isObject(rawCat)) continue;
    const cat = rawCat as unknown as CocoCategory;
    if (typeof cat.name !== 'string') {
      warnings.push('Skipped a category without a name.');
      continue;
    }
    const id = num(cat.id);
    if (!Number.isFinite(id)) {
      warnings.push(`Skipped category "${cat.name}" without a numeric id.`);
      continue;
    }
    catIndex.set(id, classes.length);
    classes.push(cat.name.trim());
  }
  if (classes.length === 0) throw new Error('COCO file: no usable categories');

  const byId = new Map<number, ImportItem>();
  const items: ImportItem[] = [];
  for (const rawIm of doc.images as unknown[]) {
    if (!isObject(rawIm)) continue;
    const im = rawIm as unknown as CocoImage;
    if (typeof im.file_name !== 'string') {
      warnings.push('Skipped an image entry without "file_name".');
      continue;
    }
    const id = num(im.id);
    const w = num(im.width);
    const h = num(im.height);
    const item: ImportItem = {
      name: baseName(im.file_name),
      w: Number.isFinite(w) && w > 0 ? w : 0,
      h: Number.isFinite(h) && h > 0 ? h : 0,
      boxes: [],
    };
    if (Number.isFinite(id)) byId.set(id, item);
    items.push(item);
  }
  if (items.length === 0) throw new Error('COCO file: no images found');

  let skipped = 0;
  const annotations = Array.isArray(doc.annotations) ? (doc.annotations as unknown[]) : [];
  for (const rawAnn of annotations) {
    if (!isObject(rawAnn)) {
      skipped++;
      continue;
    }
    const ann = rawAnn as unknown as CocoAnnotation;
    if (!Array.isArray(ann.bbox) || ann.bbox.length < 4) {
      skipped++;
      continue;
    }
    const item = byId.get(num(ann.image_id));
    const cls = catIndex.get(num(ann.category_id));
    if (!item || cls === undefined) {
      skipped++;
      continue;
    }
    const bx = num(ann.bbox[0]);
    const by = num(ann.bbox[1]);
    const bw = num(ann.bbox[2]);
    const bh = num(ann.bbox[3]);
    if (![bx, by, bw, bh].every((v) => Number.isFinite(v)) || bw <= 0 || bh <= 0) {
      skipped++;
      continue;
    }
    let x1 = bx;
    let y1 = by;
    let x2 = bx + bw;
    let y2 = by + bh;
    if (item.w > 0 && item.h > 0) {
      x1 = Math.max(0, Math.min(item.w, x1));
      y1 = Math.max(0, Math.min(item.h, y1));
      x2 = Math.max(0, Math.min(item.w, x2));
      y2 = Math.max(0, Math.min(item.h, y2));
    }
    if (x2 - x1 < 1 || y2 - y1 < 1) {
      skipped++;
      continue;
    }
    item.boxes.push({ cls, x1, y1, x2, y2 });
  }
  if (skipped > 0) warnings.push(`Skipped ${skipped} annotation(s) with missing images or categories.`);
  return { format: 'coco', classes, items, warnings };
}

/** Class names from a classes.txt / obj.names file: one name per line. */
export function classNamesFromText(text: string): string[] {
  return text
    .split(/\r?\n/)
    .map((line) => line.trim())
    .filter((line) => line.length > 0 && !line.startsWith('#'));
}

export interface YoloLabelFile {
  name: string;
  text: string;
}

/**
 * Parse YOLO txt labels (`cls cx cy w h`, normalized) against known image sizes.
 * Each label file pairs with the image of the same base name.
 */
export function parseYoloLabels(
  labels: YoloLabelFile[],
  classes: string[],
  dims: Record<string, { w: number; h: number }>,
): ParsedImport {
  const warnings: string[] = [];
  const items: ImportItem[] = [];
  const lookup = new Map<string, { name: string; w: number; h: number }>();
  for (const [name, d] of Object.entries(dims)) {
    const file = baseName(name);
    lookup.set(file.replace(/\.[^.]+$/, '').toLowerCase(), { name: file, ...d });
  }
  const classNames = classes.length > 0 ? [...classes] : [];

  for (const file of labels) {
    const base = baseName(file.name).replace(/\.txt$/i, '');
    const d = lookup.get(base.toLowerCase());
    if (!d || !(d.w > 0) || !(d.h > 0)) {
      warnings.push(`${file.name}: no matching image with that name; skipped.`);
      continue;
    }
    const boxes: Box[] = [];
    let bad = 0;
    for (const line of file.text.split(/\r?\n/)) {
      const parts = line.trim().split(/\s+/).filter((p) => p.length > 0);
      if (parts.length === 0) continue;
      if (parts.length < 5) {
        bad++;
        continue;
      }
      const cls = Number(parts[0]);
      const cx = Number(parts[1]);
      const cy = Number(parts[2]);
      const bw = Number(parts[3]);
      const bh = Number(parts[4]);
      if (!Number.isInteger(cls) || cls < 0 || ![cx, cy, bw, bh].every(Number.isFinite)) {
        bad++;
        continue;
      }
      if (bw <= 0 || bh <= 0) {
        bad++;
        continue;
      }
      while (classNames.length <= cls) classNames.push(`class ${classNames.length}`);
      const x1 = Math.max(0, (cx - bw / 2) * d.w);
      const y1 = Math.max(0, (cy - bh / 2) * d.h);
      const x2 = Math.min(d.w, (cx + bw / 2) * d.w);
      const y2 = Math.min(d.h, (cy + bh / 2) * d.h);
      if (x2 - x1 < 1 || y2 - y1 < 1) {
        bad++;
        continue;
      }
      boxes.push({ cls, x1, y1, x2, y2 });
    }
    if (bad > 0) warnings.push(`${file.name}: skipped ${bad} unusable line(s).`);
    items.push({ name: d.name, w: d.w, h: d.h, boxes });
  }
  return { format: 'yolo', classes: classNames, items, warnings };
}
