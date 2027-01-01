import type { AppState, DatasetImage, ModelFile } from './types';

// Every URL the client builds is relative to the page's directory so the app
// works at `/` and under a path prefix such as `/dect/`.
const pathname = typeof location !== 'undefined' && typeof location.pathname === 'string' ? location.pathname : '/';
export const BASE: string = pathname.endsWith('/') ? pathname : pathname + '/';

export function apiUrl(path: string): string {
  return BASE + (path.startsWith('/') ? path.slice(1) : path);
}

export function fileUrl(rel: string): string {
  return BASE + 'files/' + (rel.startsWith('/') ? rel.slice(1) : rel);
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

export async function getState(): Promise<AppState> {
  const res = await fetch(apiUrl('api/state'));
  return expectJson<AppState>(res, 'GET api/state');
}

export async function putDataset(classes: string[], images: DatasetImage[]): Promise<void> {
  const res = await fetch(apiUrl('api/dataset'), {
    method: 'PUT',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ classes, images }),
  });
  await expectOk(res, 'PUT api/dataset');
}

export async function uploadImage(file: File, w: number, h: number): Promise<DatasetImage> {
  const url = joinUrl(apiUrl('api/images'), { name: file.name, w, h });
  const res = await fetch(url, {
    method: 'POST',
    headers: { 'Content-Type': file.type || 'application/octet-stream' },
    body: file,
  });
  return expectJson<DatasetImage>(res, `POST api/images (${file.name})`);
}

export async function addSample(name: string): Promise<DatasetImage> {
  const res = await fetch(apiUrl('api/images/from-sample'), {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ name }),
  });
  return expectJson<DatasetImage>(res, `POST api/images/from-sample (${name})`);
}

export async function getSamples(): Promise<{ items: { name: string; group: string; url: string }[] }> {
  const res = await fetch(apiUrl('api/samples'));
  return expectJson<{ items: { name: string; group: string; url: string }[] }>(res, 'GET api/samples');
}

export async function getModel(): Promise<ModelFile> {
  const res = await fetch(apiUrl('api/model'));
  return expectJson<ModelFile>(res, 'GET api/model');
}

export async function saveModel(m: ModelFile): Promise<void> {
  const res = await fetch(apiUrl('api/model'), {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(m),
  });
  await expectOk(res, 'POST api/model');
}

export async function deleteModel(): Promise<void> {
  const res = await fetch(apiUrl('api/model'), { method: 'DELETE' });
  await expectOk(res, 'DELETE api/model');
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
  const res = await fetch(apiUrl('api/datasets'));
  return expectJson<{ items: BundledDataset[] }>(res, 'GET api/datasets');
}

export async function loadSampleDataset(name: string): Promise<LoadSampleDatasetResult> {
  const res = await fetch(apiUrl('api/dataset/load-sample'), {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ name }),
  });
  return expectJson<LoadSampleDatasetResult>(res, 'POST api/dataset/load-sample');
}
