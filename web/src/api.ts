import type { AppState, DatasetImage, ModelFile, ModelSummary, RunRecord } from './types';

// Every URL the client builds is relative to the page's directory so the app
// works at `/` and under a path prefix such as `/dect/`.
const pathname = typeof location !== 'undefined' && typeof location.pathname === 'string' ? location.pathname : '/';
export const BASE: string = pathname.endsWith('/') ? pathname : pathname + '/';

export function apiUrl(path: string): string {
  return BASE + (path.startsWith('/') ? path.slice(1) : path);
}

// Blob URLs for images stored in the browser (static / server-less mode),
// keyed by the image's `file` field (e.g. `images/ab12cd34.png`).
const localUrls = new Map<string, string>();

export function fileUrl(rel: string): string {
  const clean = rel.replace(/^\/+/, '');
  if (mode === 'local' && clean.startsWith('state/')) {
    return localUrls.get(clean.slice('state/'.length)) ?? '';
  }
  return BASE + 'files/' + clean;
}

function joinUrl(url: string, query: Record<string, string | number>): string {
  const params = new URLSearchParams();
  for (const [k, v] of Object.entries(query)) params.set(k, String(v));
  return url + (url.includes('?') ? '&' : '?') + params.toString();
}

class ApiError extends Error {
  constructor(
    readonly status: number,
    message: string,
  ) {
    super(message);
    this.name = 'ApiError';
  }
}

async function extractDetail(res: Response): Promise<string> {
  let text: string;
  try {
    text = await res.text();
  } catch {
    return '';
  }
  if (!text) return '';
  try {
    const parsed: unknown = JSON.parse(text);
    if (parsed && typeof parsed === 'object' && 'detail' in parsed) {
      const detail = (parsed as { detail?: unknown }).detail;
      if (typeof detail === 'string') return detail;
      if (detail !== undefined) return JSON.stringify(detail);
    }
  } catch {
    // not JSON; fall through to raw text
  }
  return text.length > 500 ? text.slice(0, 500) + '…' : text;
}

async function requestError(res: Response, what: string): Promise<Error> {
  const detail = await extractDetail(res);
  const suffix = detail ? `: ${detail}` : '';
  return new ApiError(res.status, `${what} failed (HTTP ${res.status})${suffix}`);
}

async function expectOk(res: Response, what: string): Promise<void> {
  if (!res.ok) throw await requestError(res, what);
}

async function expectJson<T>(res: Response, what: string): Promise<T> {
  if (!res.ok) throw await requestError(res, what);
  try {
    return (await res.json()) as T;
  } catch {
    throw new Error(`${what}: response is not valid JSON`);
  }
}

// ---------------------------------------------------------------------------
// Backend detection: the local server.js (API routes) or a static host.
// A static deploy has no /api/*: requests return 404 or HTML, so the client
// falls back to IndexedDB for the dataset, image blobs and the saved model.
// ---------------------------------------------------------------------------

export type StorageMode = 'server' | 'local';

let mode: StorageMode | null = null;
let modePromise: Promise<StorageMode> | null = null;

function detectMode(): Promise<StorageMode> {
  const hasServer = typeof window !== 'undefined' && window.__DECT_SERVER__ === true;
  return Promise.resolve(hasServer ? 'server' : 'local');
}

export async function initStorage(): Promise<StorageMode> {
  if (mode) return mode;
  if (modePromise) return modePromise;
  modePromise = detectMode().then((m) => {
    mode = m;
    if (typeof document !== 'undefined') document.body.dataset['storage'] = m;
    return m;
  });
  return modePromise;
}

export function storageMode(): StorageMode | null {
  return mode;
}

async function backend(): Promise<StorageMode> {
  return mode ?? (await initStorage());
}

// ---------------------------------------------------------------------------
// IndexedDB helpers (local mode)
// ---------------------------------------------------------------------------

const DB_NAME = 'dect';
const DB_VERSION = 1;

function openDb(): Promise<IDBDatabase> {
  return new Promise((resolve, reject) => {
    const req = indexedDB.open(DB_NAME, DB_VERSION);
    req.onupgradeneeded = () => {
      const db = req.result;
      if (!db.objectStoreNames.contains('kv')) db.createObjectStore('kv');
      if (!db.objectStoreNames.contains('images')) db.createObjectStore('images');
    };
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error ?? new Error('IndexedDB open failed'));
  });
}

async function idbGet<T>(store: string, key: string): Promise<T | undefined> {
  const db = await openDb();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(store, 'readonly');
    const req = tx.objectStore(store).get(key);
    req.onsuccess = () => resolve(req.result as T | undefined);
    req.onerror = () => reject(req.error ?? new Error('IndexedDB read failed'));
    tx.oncomplete = () => db.close();
  });
}

async function idbSet(store: string, key: string, value: unknown): Promise<void> {
  const db = await openDb();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(store, 'readwrite');
    tx.objectStore(store).put(value, key);
    tx.oncomplete = () => {
      db.close();
      resolve();
    };
    tx.onerror = () => reject(tx.error ?? new Error('IndexedDB write failed'));
  });
}

async function idbDelete(store: string, key: string): Promise<void> {
  const db = await openDb();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(store, 'readwrite');
    tx.objectStore(store).delete(key);
    tx.oncomplete = () => {
      db.close();
      resolve();
    };
    tx.onerror = () => reject(tx.error ?? new Error('IndexedDB delete failed'));
  });
}

interface LocalDataset {
  classes: string[];
  images: DatasetImage[];
}

function randomId(): string {
  const bytes = new Uint8Array(4);
  crypto.getRandomValues(bytes);
  return Array.from(bytes, (b) => b.toString(16).padStart(2, '0')).join('');
}

async function readLocalDataset(): Promise<LocalDataset> {
  const stored = await idbGet<LocalDataset>('kv', 'dataset');
  return {
    classes: Array.isArray(stored?.classes) ? stored.classes : [],
    images: Array.isArray(stored?.images) ? stored.images : [],
  };
}

async function writeLocalDataset(dataset: LocalDataset): Promise<void> {
  await idbSet('kv', 'dataset', { classes: dataset.classes, images: dataset.images });
}

async function ensureLocalUrl(file: string): Promise<string> {
  const cached = localUrls.get(file);
  if (cached) return cached;
  const blob = await idbGet<Blob>('images', file);
  if (!blob) return '';
  const url = URL.createObjectURL(blob);
  localUrls.set(file, url);
  return url;
}

function localSummary(m: ModelFile): ModelSummary {
  return {
    kind: m.kind,
    run_id: m.run_id,
    classes: m.classes,
    n_classes: m.n_classes,
    epochs: m.epochs,
    seed: m.seed,
    lr: m.lr,
    batch: m.batch,
    weight_count: m.weight_count,
    created: m.created,
    loss: m.loss,
    val_loss: m.val_loss,
  };
}

async function blobDimensions(blob: Blob): Promise<{ w: number; h: number }> {
  try {
    const bitmap = await createImageBitmap(blob);
    const dims = { w: bitmap.width, h: bitmap.height };
    bitmap.close();
    return dims;
  } catch {
    const url = URL.createObjectURL(blob);
    try {
      const img = new Image();
      await new Promise<void>((resolve, reject) => {
        img.onload = () => resolve();
        img.onerror = () => reject(new Error('could not read image dimensions'));
        img.src = url;
      });
      return { w: img.naturalWidth, h: img.naturalHeight };
    } finally {
      URL.revokeObjectURL(url);
    }
  }
}

async function storeLocalImage(
  blob: Blob,
  name: string,
  w: number,
  h: number,
): Promise<DatasetImage> {
  const ext = (name.split('.').pop() || 'png').toLowerCase().replace(/[^a-z0-9]/g, '') || 'png';
  const id = randomId();
  const file = `images/${id}.${ext}`;
  await idbSet('images', file, blob);
  localUrls.set(file, URL.createObjectURL(blob));
  return { id, name, file, w, h, boxes: [] };
}

export function holdoutUrl(datasetId: string, name: string): string {
  const id = encodeURIComponent(datasetId);
  const file = encodeURIComponent(name);
  return mode === 'local' ? `sample-datasets/${id}/${file}` : `files/datasets/${id}/${file}`;
}

// ---------------------------------------------------------------------------
// Public API (server.js in server mode, IndexedDB in local mode)
// ---------------------------------------------------------------------------

export async function getState(): Promise<AppState> {
  if ((await backend()) === 'server') {
    const res = await fetch(apiUrl('api/state'));
    return expectJson<AppState>(res, 'GET api/state');
  }
  const dataset = await readLocalDataset();
  for (const image of dataset.images) await ensureLocalUrl(image.file);
  const model = await idbGet<ModelFile>('kv', 'model');
  return {
    classes: dataset.classes,
    images: dataset.images,
    model: model ? localSummary(model) : null,
  };
}

export async function putDataset(classes: string[], images: DatasetImage[]): Promise<void> {
  if ((await backend()) === 'server') {
    const res = await fetch(apiUrl('api/dataset'), {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ classes, images }),
    });
    await expectOk(res, 'PUT api/dataset');
    return;
  }
  await writeLocalDataset({ classes, images });
}

export async function uploadImage(file: File, w: number, h: number): Promise<DatasetImage> {
  if ((await backend()) === 'server') {
    const url = joinUrl(apiUrl('api/images'), { name: file.name, w, h });
    const res = await fetch(url, {
      method: 'POST',
      headers: { 'Content-Type': file.type || 'application/octet-stream' },
      body: file,
    });
    return expectJson<DatasetImage>(res, `POST api/images (${file.name})`);
  }
  return storeLocalImage(file, file.name, w, h);
}

export async function addSample(name: string): Promise<DatasetImage> {
  if ((await backend()) === 'server') {
    const res = await fetch(apiUrl('api/images/from-sample'), {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ name }),
    });
    return expectJson<DatasetImage>(res, `POST api/images/from-sample (${name})`);
  }
  const res = await fetch(apiUrl(`samples/photos/${encodeURIComponent(name)}`));
  if (!res.ok) throw new ApiError(res.status, `Sample image not found: ${name}`);
  const blob = await res.blob();
  const { w, h } = await blobDimensions(blob);
  return storeLocalImage(blob, name, w, h);
}

export async function getSamples(): Promise<{ items: { name: string; group: string; url: string }[] }> {
  if ((await backend()) === 'server') {
    const res = await fetch(apiUrl('api/samples'));
    return expectJson<{ items: { name: string; group: string; url: string }[] }>(res, 'GET api/samples');
  }
  const res = await fetch(apiUrl('samples/photos.json'));
  if (!res.ok) return { items: [] };
  const parsed = await res.json();
  return { items: Array.isArray(parsed?.items) ? parsed.items : [] };
}

export async function getModel(): Promise<ModelFile> {
  if ((await backend()) === 'server') {
    const res = await fetch(apiUrl('api/model'));
    return expectJson<ModelFile>(res, 'GET api/model');
  }
  const model = await idbGet<ModelFile>('kv', 'model');
  if (!model) throw new ApiError(404, 'no model saved');
  return model;
}

export async function saveModel(m: ModelFile): Promise<void> {
  if ((await backend()) === 'server') {
    const res = await fetch(apiUrl('api/model'), {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(m),
    });
    await expectOk(res, 'POST api/model');
    return;
  }
  await idbSet('kv', 'model', m);
}

export async function deleteModel(): Promise<void> {
  if ((await backend()) === 'server') {
    const res = await fetch(apiUrl('api/model'), { method: 'DELETE' });
    await expectOk(res, 'DELETE api/model');
    return;
  }
  await idbDelete('kv', 'model');
}

export async function getRuns(): Promise<RunRecord[]> {
  if ((await backend()) === 'server') {
    const res = await fetch(apiUrl('api/runs'));
    if (res.status === 404) return [];
    const parsed = await expectJson<{ items?: RunRecord[] }>(res, 'GET api/runs');
    return Array.isArray(parsed.items) ? parsed.items : [];
  }
  const stored = await idbGet<RunRecord[]>('kv', 'runs');
  return Array.isArray(stored) ? stored : [];
}

export async function putRuns(runs: RunRecord[]): Promise<void> {
  if ((await backend()) === 'server') {
    const res = await fetch(apiUrl('api/runs'), {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ items: runs }),
    });
    await expectOk(res, 'PUT api/runs');
    return;
  }
  await idbSet('kv', 'runs', runs);
}

export interface BundledDataset {
  id: string;
  title: string;
  description: string;
  classes: string[];
  images: number;
  holdout: string[];
}

export interface LoadSampleDatasetResult {
  classes: string[];
  images: DatasetImage[];
  added: number;
  skipped: number;
  holdout: { name: string; url: string }[];
}

export async function getDatasets(): Promise<{ items: BundledDataset[] }> {
  if ((await backend()) === 'server') {
    const res = await fetch(apiUrl('api/datasets'));
    return expectJson<{ items: BundledDataset[] }>(res, 'GET api/datasets');
  }
  const res = await fetch(apiUrl('sample-datasets/index.json'));
  if (!res.ok) return { items: [] };
  const parsed = await res.json();
  return { items: Array.isArray(parsed?.items) ? parsed.items : [] };
}

export async function loadSampleDataset(name: string): Promise<LoadSampleDatasetResult> {
  if ((await backend()) === 'server') {
    const res = await fetch(apiUrl('api/dataset/load-sample'), {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ name }),
    });
    return expectJson<LoadSampleDatasetResult>(res, 'POST api/dataset/load-sample');
  }

  const base = `sample-datasets/${encodeURIComponent(name)}`;
  const metaRes = await fetch(apiUrl(`${base}/dataset.json`));
  if (!metaRes.ok) throw new ApiError(metaRes.status, `Sample dataset not found: ${name}`);
  const raw = (await metaRes.json()) as {
    classes?: string[];
    images?: {
      name: string;
      file: string;
      w: number;
      h: number;
      boxes: { cls: number; x1: number; y1: number; x2: number; y2: number }[];
    }[];
    holdout?: string[];
  };

  const dataset = await readLocalDataset();
  const classes = Array.isArray(raw.classes) ? raw.classes.filter((c) => typeof c === 'string') : [];
  const classMap = classes.map((cls) => {
    let idx = dataset.classes.indexOf(cls);
    if (idx < 0) {
      dataset.classes.push(cls);
      idx = dataset.classes.length - 1;
    }
    return idx;
  });

  let added = 0;
  let skipped = 0;
  for (const im of Array.isArray(raw.images) ? raw.images : []) {
    if (dataset.images.some((x) => x.name === im.name)) {
      skipped++;
      continue;
    }
    const imgRes = await fetch(apiUrl(`${base}/${im.file}`));
    if (!imgRes.ok) continue;
    const blob = await imgRes.blob();
    const entry = await storeLocalImage(blob, im.name, im.w, im.h);
    entry.boxes = (Array.isArray(im.boxes) ? im.boxes : [])
      .filter((b) => b && [b.x1, b.y1, b.x2, b.y2].every(Number.isFinite))
      .map((b) => ({
        cls: classMap[b.cls] ?? classMap[0] ?? 0,
        x1: b.x1,
        y1: b.y1,
        x2: b.x2,
        y2: b.y2,
      }));
    dataset.images.push(entry);
    added++;
  }
  await writeLocalDataset(dataset);
  const holdout = (Array.isArray(raw.holdout) ? raw.holdout : [])
    .filter((f) => typeof f === 'string')
    .map((f) => ({ name: f, url: holdoutUrl(name, f) }));
  return { classes: dataset.classes, images: dataset.images, added, skipped, holdout };
}
