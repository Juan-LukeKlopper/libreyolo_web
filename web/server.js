/*
 * dect local server.
 *
 * Adapted from the onnx-wasm-perf-demo server (MIT, same author):
 * zero-dependency Node http server, MIME map (incl. .wasm/.onnx), path-traversal
 * guard, Cache-Control rules and the Cross-Origin Isolation headers (COOP/COEP/
 * CORP) needed for SharedArrayBuffer / threaded onnxruntime-web WASM.
 *
 * Adds the dect API and /files/{state,samples} routes per CONTRACT.md §2.
 *
 * Run:  node server.js [port]        (default port 8765)
 * Env:  PORT, ROOT (default <server.js dir>/dist),
 *       STATE_DIR (default <server.js dir>/state),
 *       SAMPLES_DIR (default <server.js dir>/../samples; one subdirectory per group).
 *
 * Zero dependencies. Node >= 20, ESM.
 */
import http from 'node:http';
import fsp from 'node:fs/promises';
import path from 'node:path';
import crypto from 'node:crypto';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));

// ---- config ---------------------------------------------------------------

function resolvePort() {
  const raw = process.argv[2] !== undefined ? process.argv[2] : process.env.PORT;
  if (raw !== undefined && String(raw).trim() !== '') {
    const n = Number(raw);
    if (Number.isInteger(n) && n >= 0 && n <= 65535) return n;
  }
  return 8765;
}

const PORT = resolvePort();
const ROOT = path.resolve(__dirname, process.env.ROOT || 'dist');
const STATE_DIR = path.resolve(__dirname, process.env.STATE_DIR || 'state');
const SAMPLES_DIR = path.resolve(__dirname, process.env.SAMPLES_DIR || '../samples');

const MAX_BODY = 30 * 1024 * 1024; // 30 MB request body limit
const IMAGE_EXTS = new Set(['png', 'jpg', 'jpeg', 'webp']);
const UPLOAD_CONTENT_TYPES = new Set(['image/png', 'image/jpeg', 'image/webp']);
const IMAGE_ID_RE = /^[a-z0-9]{4,}$/;

// CONTRACT §1: weight_count(C) = 6032 + 33*(5+C)  (C=2 -> 6263).
const weightCount = (nClasses) => 6032 + 33 * (5 + nClasses);
// SSDLite head: one softmax row per class plus one background row, 192-feature
// patch descriptor + bias per row (mirrors web/src/head.ts).
const HEAD_FEAT = 8 * 8 * 3;
const headWeightCount = (nClasses) => (nClasses + 1) * (HEAD_FEAT + 1);

// MIME map adapted from the demo server; added .webp / .ico / .txt.
const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.mjs': 'text/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.wasm': 'application/wasm',
  '.onnx': 'application/octet-stream',
  '.jpg': 'image/jpeg',
  '.jpeg': 'image/jpeg',
  '.png': 'image/png',
  '.webp': 'image/webp',
  '.gif': 'image/gif',
  '.svg': 'image/svg+xml',
  '.ico': 'image/x-icon',
  '.map': 'application/json',
  '.pbtxt': 'text/plain; charset=utf-8',
  '.txt': 'text/plain; charset=utf-8',
};

// Required for SharedArrayBuffer / WASM threads on every response (incl. API).
const SECURITY_HEADERS = {
  'Cross-Origin-Opener-Policy': 'same-origin',
  'Cross-Origin-Embedder-Policy': 'require-corp',
  'Cross-Origin-Resource-Policy': 'same-origin',
};

// ---- tiny helpers ---------------------------------------------------------

class HttpError extends Error {
  constructor(status, detail, headers = {}) {
    super(detail);
    this.status = status;
    this.detail = detail;
    this.headers = headers;
  }
}

const httpError = (status, detail, headers) => new HttpError(status, detail, headers);

const isPlainObject = (v) => v !== null && typeof v === 'object' && !Array.isArray(v);

function sendJson(req, res, status, payload, extraHeaders = {}) {
  const body = Buffer.from(JSON.stringify(payload));
  res.writeHead(status, {
    'Content-Type': 'application/json; charset=utf-8',
    ...SECURITY_HEADERS,
    'Cache-Control': 'no-cache',
    'Content-Length': body.length,
    ...extraHeaders,
  });
  if (req.method === 'HEAD') res.end();
  else res.end(body);
}

function sendText(req, res, status, text, extraHeaders = {}) {
  const body = Buffer.from(String(text));
  res.writeHead(status, {
    'Content-Type': 'text/plain; charset=utf-8',
    ...SECURITY_HEADERS,
    'Cache-Control': 'no-cache',
    'Content-Length': body.length,
    ...extraHeaders,
  });
  if (req.method === 'HEAD') res.end();
  else res.end(body);
}

async function sendFile(req, res, filePath) {
  let data;
  try {
    data = await fsp.readFile(filePath);
  } catch (err) {
    if (err.code === 'ENOENT' || err.code === 'ENOTDIR' || err.code === 'EISDIR') {
      sendText(req, res, 404, '404 not found');
      return;
    }
    if (err.code === 'EACCES') {
      sendText(req, res, 403, '403 forbidden');
      return;
    }
    throw err;
  }
  const ext = path.extname(filePath).toLowerCase();
  const isDocument = ext === '.html';
  if (isDocument) {
    // Tells the client that the state API lives behind this server (a static
    // deploy of the same build does not inject this flag and uses IndexedDB).
    const text = data.toString('utf8');
    if (text.includes('</head>')) {
      data = Buffer.from(
        text.replace(
          '</head>',
          '<meta name="dect-server" content="1" /><script>window.__DECT_SERVER__=true;</script></head>',
        ),
        'utf8',
      );
    }
  }
  res.writeHead(200, {
    'Content-Type': MIME[ext] || 'application/octet-stream',
    ...SECURITY_HEADERS,
    // Asset URLs are stable across deployments, so browsers must revalidate them.
    'Cache-Control': isDocument ? 'no-store' : 'no-cache',
    'Content-Length': data.length,
  });
  if (req.method === 'HEAD') res.end();
  else res.end(data);
}

function sendJsonError(req, res, err) {
  if (res.headersSent) {
    try {
      res.end();
    } catch {
      /* ignore */
    }
    return;
  }
  let status = 500;
  let detail = 'internal server error';
  let headers = {};
  if (err instanceof HttpError) {
    status = err.status;
    detail = err.detail;
    headers = { ...(err.headers || {}) };
  } else if (err && Number.isInteger(err.status) && err.status >= 400 && err.status < 600) {
    status = err.status;
    detail = err.detail || err.message || 'error';
  } else {
    console.error('[dect] API error:', err);
  }
  // If the request body has not been fully consumed, close the connection so
  // leftover bytes are never parsed as a pipelined request.
  if (!req.complete) headers.Connection = 'close';
  sendJson(req, res, status, { detail }, headers);
}

function sendStaticError(req, res, err) {
  if (res.headersSent) {
    try {
      res.end();
    } catch {
      /* ignore */
    }
    return;
  }
  if (err instanceof HttpError) {
    sendText(req, res, err.status, `${err.status} ${err.detail}`);
    return;
  }
  if (err && Number.isInteger(err.status) && err.status >= 400 && err.status < 600) {
    sendText(req, res, err.status, `${err.status} ${err.message || 'error'}`);
    return;
  }
  console.error('[dect] static error:', err);
  sendText(req, res, 500, '500 internal server error');
}

// ---- request parsing / body reading ---------------------------------------

// Parse the raw request target WITHOUT URL path normalisation, so encoded or
// literal `..` segments survive into the traversal guards below.
function parseRequestUrl(rawUrl) {
  let raw = rawUrl || '/';
  if (/^https?:\/\//i.test(raw)) {
    const u = new URL(raw);
    raw = u.pathname + u.search;
  }
  const qIdx = raw.indexOf('?');
  const rawPath = qIdx >= 0 ? raw.slice(0, qIdx) : raw;
  let pathname;
  try {
    pathname = decodeURIComponent(rawPath);
  } catch {
    throw httpError(400, 'malformed URL encoding');
  }
  if (pathname.includes('\0')) throw httpError(400, 'malformed URL');
  if (!pathname.startsWith('/')) pathname = '/' + pathname;
  const query = new URLSearchParams(qIdx >= 0 ? raw.slice(qIdx + 1) : '');
  return { pathname, query };
}

function readBody(req, limit = MAX_BODY) {
  const tooLarge = () =>
    httpError(413, `request body too large (max ${Math.floor(limit / (1024 * 1024))} MB)`);
  return new Promise((resolve, reject) => {
    const declared = Number(req.headers['content-length']);
    if (Number.isFinite(declared) && declared > limit) {
      req.on('error', () => {});
      req.resume();
      reject(tooLarge());
      return;
    }
    const chunks = [];
    let size = 0;
    let done = false;
    const fail = (err) => {
      if (done) return;
      done = true;
      reject(err);
    };
    req.on('data', (chunk) => {
      if (done) return;
      size += chunk.length;
      if (size > limit) {
        chunks.length = 0;
        req.resume(); // drain the rest so the 413 response can be delivered
        fail(tooLarge());
        return;
      }
      chunks.push(chunk);
    });
    req.on('end', () => {
      if (done) return;
      done = true;
      resolve(Buffer.concat(chunks, size));
    });
    req.on('error', (err) => fail(err));
    req.on('aborted', () => fail(httpError(400, 'request aborted')));
  });
}

async function readJsonBody(req, limit = MAX_BODY) {
  const buf = await readBody(req, limit);
  if (buf.length === 0) throw httpError(400, 'empty request body');
  try {
    return JSON.parse(buf.toString('utf8'));
  } catch {
    throw httpError(400, 'invalid JSON body');
  }
}

// ---- filesystem helpers ---------------------------------------------------

async function statFile(p) {
  try {
    return await fsp.stat(p);
  } catch (err) {
    if (err.code === 'ENOENT' || err.code === 'ENOTDIR') return null;
    throw err;
  }
}

// Atomic write: sibling temp file + rename (same filesystem).
async function writeFileAtomic(filePath, data) {
  await fsp.mkdir(path.dirname(filePath), { recursive: true });
  const tmp = `${filePath}.${process.pid}.${crypto.randomBytes(4).toString('hex')}.tmp`;
  try {
    await fsp.writeFile(tmp, data);
    await fsp.rename(tmp, filePath);
  } catch (err) {
    await fsp.unlink(tmp).catch(() => {});
    throw err;
  }
}

async function saveImageBytes(buf, ext) {
  const imagesDir = path.join(STATE_DIR, 'images');
  await fsp.mkdir(imagesDir, { recursive: true });
  let id = null;
  let abs = null;
  for (let attempt = 0; attempt < 32; attempt++) {
    const candidate = crypto.randomBytes(4).toString('hex');
    const candidateAbs = path.join(imagesDir, `${candidate}.${ext}`);
    if (!(await statFile(candidateAbs))) {
      id = candidate;
      abs = candidateAbs;
      break;
    }
  }
  if (!abs || !id) throw httpError(500, 'could not allocate a unique image id');
  await writeFileAtomic(abs, buf);
  return { id, file: `images/${id}.${ext}` };
}

// ---- state files ----------------------------------------------------------

function normalizeStoredImage(img) {
  if (!isPlainObject(img)) return null;
  return {
    id: img.id,
    name: img.name,
    file: img.file,
    w: img.w,
    h: img.h,
    boxes: Array.isArray(img.boxes) ? img.boxes : [],
  };
}

async function readDataset() {
  let txt;
  try {
    txt = await fsp.readFile(path.join(STATE_DIR, 'dataset.json'), 'utf8');
  } catch (err) {
    if (err.code === 'ENOENT' || err.code === 'ENOTDIR') return { classes: [], images: [] };
    throw err;
  }
  let parsed;
  try {
    parsed = JSON.parse(txt);
  } catch {
    throw httpError(500, 'dataset.json is corrupt');
  }
  const classes = Array.isArray(parsed?.classes)
    ? parsed.classes.filter((c) => typeof c === 'string')
    : [];
  const images = Array.isArray(parsed?.images)
    ? parsed.images.map(normalizeStoredImage).filter(Boolean)
    : [];
  return { classes, images };
}

function pickModelSummary(m) {
  return {
    kind:
      m.kind === 'libreyolo-head'
        ? 'libreyolo-head'
        : m.kind === 'ssdlite-head'
          ? 'ssdlite-head'
          : 'dect-nano',
    run_id: typeof m.run_id === 'string' ? m.run_id : undefined,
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

async function readModelSummary() {
  let txt;
  try {
    txt = await fsp.readFile(path.join(STATE_DIR, 'model.json'), 'utf8');
  } catch (err) {
    if (err.code === 'ENOENT' || err.code === 'ENOTDIR') return null;
    throw err;
  }
  let parsed;
  try {
    parsed = JSON.parse(txt);
  } catch {
    throw httpError(500, 'model.json is corrupt');
  }
  if (!isPlainObject(parsed)) throw httpError(500, 'model.json is corrupt');
  return pickModelSummary(parsed);
}

// ---- validation -----------------------------------------------------------

function validateImageName(name) {
  if (typeof name !== 'string' || name.length === 0) {
    throw httpError(400, 'name is required');
  }
  if (name.length > 255) throw httpError(400, 'name is too long');
  if (name.includes('/') || name.includes('\\') || name.includes('\0')) {
    throw httpError(400, 'name must be a plain filename');
  }
  const ext = path.extname(name).slice(1).toLowerCase();
  if (!IMAGE_EXTS.has(ext)) {
    throw httpError(400, 'name must end with .png, .jpg, .jpeg or .webp');
  }
  return ext;
}

function parsePositiveIntParam(raw, label) {
  if (raw === null || raw === undefined) {
    throw httpError(400, `query parameter "${label}" is required`);
  }
  const s = String(raw).trim();
  if (!/^[0-9]+$/.test(s)) throw httpError(400, `"${label}" must be a positive integer`);
  const n = Number(s);
  if (!Number.isSafeInteger(n) || n <= 0) {
    throw httpError(400, `"${label}" must be a positive integer`);
  }
  return n;
}

async function validateDataset(body) {
  if (!isPlainObject(body)) throw httpError(400, 'body must be a JSON object');
  if (!Array.isArray(body.classes)) throw httpError(400, 'classes must be an array of strings');
  const classes = [];
  for (let i = 0; i < body.classes.length; i++) {
    if (typeof body.classes[i] !== 'string') {
      throw httpError(400, `classes[${i}] must be a string`);
    }
    classes.push(body.classes[i]);
  }
  if (!Array.isArray(body.images)) throw httpError(400, 'images must be an array');
  const imagesDir = path.resolve(STATE_DIR, 'images');
  const images = [];
  for (let i = 0; i < body.images.length; i++) {
    const img = body.images[i];
    const where = `images[${i}]`;
    if (!isPlainObject(img)) throw httpError(400, `${where} must be an object`);
    if (typeof img.id !== 'string' || !IMAGE_ID_RE.test(img.id)) {
      throw httpError(400, `${where}.id must match /^[a-z0-9]{4,}$/`);
    }
    if (typeof img.name !== 'string') throw httpError(400, `${where}.name must be a string`);
    if (typeof img.file !== 'string') throw httpError(400, `${where}.file must be a string`);
    const rel = img.file;
    if (!/^images\/[^/\\]+$/.test(rel) || rel === 'images/.' || rel === 'images/..') {
      throw httpError(400, `${where}.file must look like images/<basename>`);
    }
    const abs = path.resolve(STATE_DIR, rel);
    if (!abs.startsWith(imagesDir + path.sep)) {
      throw httpError(400, `${where}.file escapes the state images directory`);
    }
    const st = await statFile(abs);
    if (!st || !st.isFile()) {
      throw httpError(400, `${where}.file does not exist under STATE_DIR`);
    }
    if (typeof img.w !== 'number' || !Number.isFinite(img.w) || img.w <= 0) {
      throw httpError(400, `${where}.w must be a positive number`);
    }
    if (typeof img.h !== 'number' || !Number.isFinite(img.h) || img.h <= 0) {
      throw httpError(400, `${where}.h must be a positive number`);
    }
    if (!Array.isArray(img.boxes)) throw httpError(400, `${where}.boxes must be an array`);
    const boxes = [];
    for (let j = 0; j < img.boxes.length; j++) {
      const b = img.boxes[j];
      const bw = `${where}.boxes[${j}]`;
      if (!isPlainObject(b)) throw httpError(400, `${bw} must be an object`);
      if (!Number.isInteger(b.cls) || b.cls < 0 || b.cls >= classes.length) {
        throw httpError(400, `${bw}.cls must be an integer in 0..${classes.length - 1}`);
      }
      for (const k of ['x1', 'y1', 'x2', 'y2']) {
        if (typeof b[k] !== 'number' || !Number.isFinite(b[k])) {
          throw httpError(400, `${bw}.${k} must be a finite number`);
        }
      }
      boxes.push({ cls: b.cls, x1: b.x1, y1: b.y1, x2: b.x2, y2: b.y2 });
    }
    images.push({ id: img.id, name: img.name, file: rel, w: img.w, h: img.h, boxes });
  }
  return { classes, images };
}

function validateModel(body) {
  if (!isPlainObject(body)) throw httpError(400, 'body must be a JSON object');
  const nClasses = body.n_classes;
  if (!Number.isInteger(nClasses) || nClasses < 1 || nClasses > 64) {
    throw httpError(400, 'n_classes must be an integer in 1..64');
  }
  const kind = body.kind === undefined ? 'dect-nano' : body.kind;
  if (kind !== 'dect-nano' && kind !== 'ssdlite-head' && kind !== 'libreyolo-head') {
    throw httpError(400, "kind must be 'dect-nano', 'ssdlite-head' or 'libreyolo-head'");
  }
  const expectedWeightCount =
    kind === 'ssdlite-head' || kind === 'libreyolo-head'
      ? headWeightCount(nClasses)
      : weightCount(nClasses);
  if (!Number.isInteger(body.weight_count) || body.weight_count !== expectedWeightCount) {
    throw httpError(
      400,
      `weight_count must be ${expectedWeightCount} for n_classes=${nClasses} (${kind})`,
    );
  }
  if (!Array.isArray(body.classes) || body.classes.length !== nClasses) {
    throw httpError(400, `classes must be an array of length ${nClasses}`);
  }
  for (let i = 0; i < body.classes.length; i++) {
    if (typeof body.classes[i] !== 'string') {
      throw httpError(400, `classes[${i}] must be a string`);
    }
  }
  if (typeof body.weights_b64 !== 'string') {
    throw httpError(400, 'weights_b64 must be a base64 string');
  }
  const weights = Buffer.from(body.weights_b64, 'base64');
  if (weights.length !== body.weight_count * 8) {
    throw httpError(
      400,
      `weights_b64 must decode to ${body.weight_count * 8} bytes (got ${weights.length})`,
    );
  }
  for (const field of ['loss', 'val_loss']) {
    const arr = body[field];
    if (!Array.isArray(arr)) throw httpError(400, `${field} must be an array of numbers`);
    for (let i = 0; i < arr.length; i++) {
      if (typeof arr[i] !== 'number' || !Number.isFinite(arr[i])) {
        throw httpError(400, `${field}[${i}] must be a finite number`);
      }
    }
  }
  for (const field of ['seed', 'epochs', 'lr', 'batch']) {
    if (typeof body[field] !== 'number' || !Number.isFinite(body[field])) {
      throw httpError(400, `${field} must be a number`);
    }
  }
  return body;
}

// ---- image dimension parsing (PNG / JPEG, plus WebP as a bonus) ------------

function pngDimensions(buf) {
  if (buf.length < 24) return null;
  const sig = [0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a];
  for (let i = 0; i < 8; i++) if (buf[i] !== sig[i]) return null;
  // IHDR chunk: length (4) + "IHDR" (4) at 8..16, then width/height BE u32.
  if (buf.toString('ascii', 12, 16) !== 'IHDR') return null;
  const w = buf.readUInt32BE(16);
  const h = buf.readUInt32BE(20);
  return w > 0 && h > 0 ? { w, h } : null;
}

function jpegDimensions(buf) {
  if (buf.length < 4 || buf[0] !== 0xff || buf[1] !== 0xd8) return null;
  let off = 2;
  while (off + 1 < buf.length) {
    if (buf[off] !== 0xff) {
      off++;
      continue;
    }
    while (off < buf.length && buf[off] === 0xff) off++; // skip 0xFF fill bytes
    if (off >= buf.length) break;
    const marker = buf[off++];
    if (marker === 0x00) continue;
    // Standalone markers without a payload length.
    if (marker === 0xd8 || marker === 0x01 || (marker >= 0xd0 && marker <= 0xd7)) continue;
    if (marker === 0xd9 || marker === 0xda) break; // EOI / SOS before any SOF
    if (off + 2 > buf.length) break;
    const segLen = buf.readUInt16BE(off);
    if (segLen < 2) break;
    const isSOF =
      (marker >= 0xc0 && marker <= 0xc3) ||
      (marker >= 0xc5 && marker <= 0xc7) ||
      (marker >= 0xc9 && marker <= 0xcb) ||
      (marker >= 0xcd && marker <= 0xcf);
    if (isSOF) {
      // Segment payload: precision (1), height (2 BE), width (2 BE).
      if (segLen < 7 || off + 7 > buf.length) break;
      const h = buf.readUInt16BE(off + 3);
      const w = buf.readUInt16BE(off + 5);
      return w > 0 && h > 0 ? { w, h } : null;
    }
    off += segLen; // segment length includes the 2 length bytes
  }
  return null;
}

function webpDimensions(buf) {
  if (buf.length < 16) return null;
  if (buf.toString('ascii', 0, 4) !== 'RIFF' || buf.toString('ascii', 8, 12) !== 'WEBP') {
    return null;
  }
  let off = 12;
  while (off + 8 <= buf.length) {
    const fourcc = buf.toString('ascii', off, off + 4);
    const size = buf.readUInt32LE(off + 4);
    const dataOff = off + 8;
    if (fourcc === 'VP8X' && dataOff + 10 <= buf.length) {
      const w = 1 + buf.readUIntLE(dataOff + 4, 3);
      const h = 1 + buf.readUIntLE(dataOff + 7, 3);
      if (w > 0 && h > 0) return { w, h };
    } else if (fourcc === 'VP8 ' && dataOff + 10 <= buf.length) {
      if (buf[dataOff + 3] === 0x9d && buf[dataOff + 4] === 0x01 && buf[dataOff + 5] === 0x2a) {
        const w = buf.readUInt16LE(dataOff + 6) & 0x3fff;
        const h = buf.readUInt16LE(dataOff + 8) & 0x3fff;
        if (w > 0 && h > 0) return { w, h };
      }
    } else if (fourcc === 'VP8L' && dataOff + 5 <= buf.length) {
      if (buf[dataOff] === 0x2f) {
        const bits = buf.readUInt32LE(dataOff + 1);
        const w = (bits & 0x3fff) + 1;
        const h = ((bits >>> 14) & 0x3fff) + 1;
        if (w > 0 && h > 0) return { w, h };
      }
    }
    off = dataOff + size + (size & 1);
  }
  return null;
}

function imageDimensions(buf) {
  return pngDimensions(buf) || jpegDimensions(buf) || webpDimensions(buf);
}

// ---- API handlers ---------------------------------------------------------

async function handleGetState(req, res) {
  const dataset = await readDataset();
  const model = await readModelSummary();
  sendJson(req, res, 200, {
    classes: dataset.classes,
    images: dataset.images,
    model,
  });
}

async function handlePutDataset(req, res) {
  const body = await readJsonBody(req);
  const dataset = await validateDataset(body);
  await writeFileAtomic(path.join(STATE_DIR, 'dataset.json'), JSON.stringify(dataset));
  sendJson(req, res, 200, { ok: true });
}

async function handleUploadImage(req, res, query) {
  const name = query.get('name');
  const ext = validateImageName(name);
  const w = parsePositiveIntParam(query.get('w'), 'w');
  const h = parsePositiveIntParam(query.get('h'), 'h');
  const contentType = String(req.headers['content-type'] || '')
    .split(';')[0]
    .trim()
    .toLowerCase();
  if (!UPLOAD_CONTENT_TYPES.has(contentType)) {
    throw httpError(400, 'Content-Type must be image/png, image/jpeg or image/webp');
  }
  const buf = await readBody(req);
  if (buf.length === 0) throw httpError(400, 'image body is empty');
  const { id, file } = await saveImageBytes(buf, ext);
  sendJson(req, res, 200, { id, name, file, w, h, boxes: [] });
}

async function handleImageFromSample(req, res) {
  const body = await readJsonBody(req);
  if (!isPlainObject(body)) throw httpError(400, 'body must be a JSON object');
  const name = body.name;
  const ext = validateImageName(name);

  let dims = null;
  if (body.w !== undefined || body.h !== undefined) {
    if (
      typeof body.w !== 'number' ||
      !Number.isFinite(body.w) ||
      body.w <= 0 ||
      typeof body.h !== 'number' ||
      !Number.isFinite(body.h) ||
      body.h <= 0
    ) {
      throw httpError(400, 'w and h must both be positive numbers when provided');
    }
    dims = { w: body.w, h: body.h };
  }

  // Look in SAMPLES_DIR/<group>/<name> for every sample group (name is a plain filename).
  let source = null;
  for (const group of await listSampleGroups()) {
    const base = path.join(SAMPLES_DIR, group);
    const abs = path.resolve(base, name);
    if (!abs.startsWith(base + path.sep)) continue;
    const st = await statFile(abs);
    if (st && st.isFile()) {
      source = abs;
      break;
    }
  }
  if (!source) throw httpError(404, `sample not found: ${name}`);
  const st = await statFile(source);
  if (!st || !st.isFile()) throw httpError(404, `sample not found: ${name}`);
  if (st.size > MAX_BODY) throw httpError(413, 'sample image is too large (max 30 MB)');
  const buf = await fsp.readFile(source);
  if (!dims) {
    const parsed = imageDimensions(buf);
    if (!parsed) {
      throw httpError(400, 'could not determine image dimensions; pass w and h in the body');
    }
    dims = parsed;
  }
  const { id, file } = await saveImageBytes(buf, ext);
  sendJson(req, res, 200, { id, name, file, w: dims.w, h: dims.h, boxes: [] });
}

async function listSampleGroups() {
  let entries;
  try {
    entries = await fsp.readdir(SAMPLES_DIR, { withFileTypes: true });
  } catch (err) {
    if (err.code === 'ENOENT' || err.code === 'ENOTDIR') return [];
    throw err;
  }
  return entries
    .filter((ent) => ent.isDirectory() && !ent.name.startsWith('.') && ent.name !== 'datasets')
    .map((ent) => ent.name)
    .sort();
}

async function handleSamples(req, res) {
  const items = [];
  for (const group of await listSampleGroups()) {
    let entries;
    try {
      entries = await fsp.readdir(path.join(SAMPLES_DIR, group), { withFileTypes: true });
    } catch (err) {
      if (err.code === 'ENOENT' || err.code === 'ENOTDIR') continue;
      throw err;
    }
    const groupItems = [];
    for (const ent of entries) {
      if (!ent.isFile()) continue;
      const ext = path.extname(ent.name).slice(1).toLowerCase();
      if (!IMAGE_EXTS.has(ext)) continue;
      groupItems.push({
        name: ent.name,
        group,
        url: `files/samples/${group}/${encodeURIComponent(ent.name)}`,
      });
    }
    groupItems.sort((a, b) => a.name.localeCompare(b.name));
    items.push(...groupItems);
  }
  sendJson(req, res, 200, { items });
}

function bundledDatasetDir(name) {
  if (typeof name !== 'string' || !/^[a-z0-9][a-z0-9-]*$/.test(name)) {
    throw httpError(400, 'invalid dataset name');
  }
  const base = path.resolve(SAMPLES_DIR, 'datasets');
  const abs = path.resolve(base, name);
  if (!abs.startsWith(base + path.sep)) throw httpError(403, 'forbidden');
  return abs;
}

async function handleListDatasets(req, res) {
  const base = path.join(SAMPLES_DIR, 'datasets');
  let entries;
  try {
    entries = await fsp.readdir(base, { withFileTypes: true });
  } catch (err) {
    if (err.code === 'ENOENT' || err.code === 'ENOTDIR') entries = [];
    else throw err;
  }
  const items = [];
  for (const ent of entries) {
    if (!ent.isDirectory() || ent.name.startsWith('.')) continue;
    try {
      const txt = await fsp.readFile(path.join(base, ent.name, 'dataset.json'), 'utf8');
      const d = JSON.parse(txt);
      items.push({
        id: ent.name,
        title: String(d.title || ent.name),
        description: String(d.description || ''),
        classes: Array.isArray(d.classes) ? d.classes.filter((c) => typeof c === 'string') : [],
        images: Array.isArray(d.images) ? d.images.length : 0,
        holdout: Array.isArray(d.holdout) ? d.holdout.filter((f) => typeof f === 'string') : [],
      });
    } catch {
      // unreadable dataset folder: skip
    }
  }
  items.sort((a, b) => a.id.localeCompare(b.id));
  sendJson(req, res, 200, { items });
}

async function handleLoadSampleDataset(req, res) {
  const body = await readJsonBody(req);
  if (!isPlainObject(body)) throw httpError(400, 'body must be a JSON object');
  const name = typeof body.name === 'string' && body.name ? body.name : 'field-marks';
  const dir = bundledDatasetDir(name);
  let raw;
  try {
    raw = JSON.parse(await fsp.readFile(path.join(dir, 'dataset.json'), 'utf8'));
  } catch {
    throw httpError(404, `sample dataset not found: ${name}`);
  }
  const classes = Array.isArray(raw.classes) ? raw.classes.filter((c) => typeof c === 'string') : [];
  const srcImages = Array.isArray(raw.images) ? raw.images : [];
  const dataset = await readDataset();
  const clsMap = classes.map((cls) => {
    let idx = dataset.classes.indexOf(cls);
    if (idx < 0) {
      if (dataset.classes.length >= 64) throw httpError(400, 'at most 64 classes are supported');
      dataset.classes.push(cls);
      idx = dataset.classes.length - 1;
    }
    return idx;
  });
  const existing = new Set(dataset.images.map((im) => im.name));
  let added = 0;
  let skipped = 0;
  for (const im of srcImages) {
    if (!isPlainObject(im) || typeof im.name !== 'string') continue;
    const imgName = im.name;
    if (existing.has(imgName)) {
      skipped++;
      continue;
    }
    const ext = validateImageName(imgName);
    const rel = typeof im.file === 'string' ? im.file : `images/${imgName}`;
    const imgPath = path.resolve(dir, rel);
    if (!imgPath.startsWith(dir + path.sep)) continue;
    const buf = await fsp.readFile(imgPath);
    const { id, file } = await saveImageBytes(buf, ext);
    const boxes = (Array.isArray(im.boxes) ? im.boxes : [])
      .filter((b) => isPlainObject(b))
      .map((b) => ({
        cls: clsMap[b.cls] ?? clsMap[0] ?? 0,
        x1: Number(b.x1),
        y1: Number(b.y1),
        x2: Number(b.x2),
        y2: Number(b.y2),
      }))
      .filter((b) => [b.x1, b.y1, b.x2, b.y2].every(Number.isFinite));
    dataset.images.push({ id, name: imgName, file, w: Number(im.w), h: Number(im.h), boxes });
    existing.add(imgName);
    added++;
  }
  await writeFileAtomic(path.join(STATE_DIR, 'dataset.json'), JSON.stringify(dataset));
  const holdout = (Array.isArray(raw.holdout) ? raw.holdout : [])
    .filter((f) => typeof f === 'string')
    .map((f) => ({
      name: f,
      url: `files/datasets/${encodeURIComponent(name)}/${encodeURIComponent(f)}`,
    }));
  sendJson(req, res, 200, {
    classes: dataset.classes,
    images: dataset.images,
    added,
    skipped,
    holdout,
  });
}

async function handleGetModel(req, res) {
  let data;
  try {
    data = await fsp.readFile(path.join(STATE_DIR, 'model.json'));
  } catch (err) {
    if (err.code === 'ENOENT' || err.code === 'ENOTDIR') {
      throw httpError(404, 'no model saved');
    }
    throw err;
  }
  // Return the stored model.json verbatim (includes weights_b64).
  res.writeHead(200, {
    'Content-Type': 'application/json; charset=utf-8',
    ...SECURITY_HEADERS,
    'Cache-Control': 'no-cache',
    'Content-Length': data.length,
  });
  if (req.method === 'HEAD') res.end();
  else res.end(data);
}

async function handlePostModel(req, res) {
  const body = await readJsonBody(req);
  validateModel(body);
  await writeFileAtomic(path.join(STATE_DIR, 'model.json'), JSON.stringify(body));
  sendJson(req, res, 200, { ok: true });
}

async function handleGetRuns(req, res) {
  let txt = null;
  try {
    txt = await fsp.readFile(path.join(STATE_DIR, 'runs.json'), 'utf8');
  } catch (err) {
    if (err.code !== 'ENOENT' && err.code !== 'ENOTDIR') throw err;
  }
  if (txt === null) {
    sendJson(req, res, 200, { items: [] });
    return;
  }
  let parsed;
  try {
    parsed = JSON.parse(txt);
  } catch {
    throw httpError(500, 'runs.json is corrupt');
  }
  const items = isPlainObject(parsed) && Array.isArray(parsed.items) ? parsed.items : [];
  sendJson(req, res, 200, { items });
}

async function handlePutRuns(req, res) {
  const body = await readJsonBody(req);
  if (!isPlainObject(body) || !Array.isArray(body.items)) {
    throw httpError(400, 'body.items must be an array');
  }
  if (body.items.length > 50) throw httpError(400, 'at most 50 runs can be stored');
  for (const item of body.items) {
    if (!isPlainObject(item) || typeof item.id !== 'string' || item.id.length === 0) {
      throw httpError(400, 'each run needs a string id');
    }
    validateModel(item.model);
  }
  await writeFileAtomic(path.join(STATE_DIR, 'runs.json'), JSON.stringify(body));
  sendJson(req, res, 200, { ok: true });
}

async function handleDeleteModel(req, res) {
  try {
    await fsp.unlink(path.join(STATE_DIR, 'model.json'));
  } catch (err) {
    if (err.code !== 'ENOENT' && err.code !== 'ENOTDIR') throw err;
  }
  sendJson(req, res, 200, { ok: true });
}

// ---- routing --------------------------------------------------------------

async function handleApi(req, res, pathname, query) {
  const method = req.method || 'GET';
  switch (pathname) {
    case '/api/state':
      if (method === 'GET' || method === 'HEAD') return handleGetState(req, res);
      throw httpError(405, 'method not allowed', { Allow: 'GET, HEAD' });
    case '/api/dataset':
      if (method === 'PUT') return handlePutDataset(req, res);
      throw httpError(405, 'method not allowed', { Allow: 'PUT' });
    case '/api/images':
      if (method === 'POST') return handleUploadImage(req, res, query);
      throw httpError(405, 'method not allowed', { Allow: 'POST' });
    case '/api/images/from-sample':
      if (method === 'POST') return handleImageFromSample(req, res);
      throw httpError(405, 'method not allowed', { Allow: 'POST' });
    case '/api/samples':
      if (method === 'GET' || method === 'HEAD') return handleSamples(req, res);
      throw httpError(405, 'method not allowed', { Allow: 'GET, HEAD' });
    case '/api/datasets':
      if (method === 'GET' || method === 'HEAD') return handleListDatasets(req, res);
      throw httpError(405, 'method not allowed', { Allow: 'GET, HEAD' });
    case '/api/dataset/load-sample':
      if (method === 'POST') return handleLoadSampleDataset(req, res);
      throw httpError(405, 'method not allowed', { Allow: 'POST' });
    case '/api/runs':
      if (method === 'GET' || method === 'HEAD') return handleGetRuns(req, res);
      if (method === 'PUT') return handlePutRuns(req, res);
      throw httpError(405, 'method not allowed', { Allow: 'GET, HEAD, PUT' });
    case '/api/model':
      if (method === 'GET' || method === 'HEAD') return handleGetModel(req, res);
      if (method === 'POST') return handlePostModel(req, res);
      if (method === 'DELETE') return handleDeleteModel(req, res);
      throw httpError(405, 'method not allowed', { Allow: 'GET, HEAD, POST, DELETE' });
    default:
      throw httpError(404, 'not found');
  }
}

async function handleStatic(req, res, pathname) {
  const method = req.method || 'GET';
  if (method !== 'GET' && method !== 'HEAD') {
    throw httpError(405, 'method not allowed', { Allow: 'GET, HEAD' });
  }

  // /files/state/<rel> -> STATE_DIR/<rel>
  if (pathname.startsWith('/files/state/')) {
    const rel = pathname.slice('/files/state/'.length);
    if (!rel) throw httpError(404, 'not found');
    const filePath = path.resolve(STATE_DIR, rel);
    if (filePath === STATE_DIR || !filePath.startsWith(STATE_DIR + path.sep)) {
      throw httpError(403, 'forbidden');
    }
    return sendFile(req, res, filePath);
  }

  // /files/samples/<group>/<file> -> SAMPLES_DIR/<group>/<file> (any directory inside SAMPLES_DIR)
  if (pathname.startsWith('/files/samples/')) {
    const rest = pathname.slice('/files/samples/'.length);
    const slash = rest.indexOf('/');
    const group = slash >= 0 ? rest.slice(0, slash) : '';
    const file = slash >= 0 ? rest.slice(slash + 1) : '';
    if (!group || !file) throw httpError(404, 'not found');
    const base = path.resolve(SAMPLES_DIR, group);
    if (!base.startsWith(SAMPLES_DIR + path.sep)) throw httpError(403, 'forbidden');
    const filePath = path.resolve(base, file);
    if (filePath === base || !filePath.startsWith(base + path.sep)) {
      throw httpError(403, 'forbidden');
    }
    return sendFile(req, res, filePath);
  }

  // /files/datasets/<name>/<file> -> SAMPLES_DIR/datasets/<name>/<file>
  if (pathname.startsWith('/files/datasets/')) {
    const rest = pathname.slice('/files/datasets/'.length);
    const slash = rest.indexOf('/');
    const name = slash >= 0 ? rest.slice(0, slash) : '';
    const file = slash >= 0 ? rest.slice(slash + 1) : '';
    if (!name || !file || file.includes('/')) throw httpError(404, 'not found');
    const base = path.resolve(SAMPLES_DIR, 'datasets', name);
    if (!base.startsWith(path.resolve(SAMPLES_DIR, 'datasets') + path.sep)) {
      throw httpError(403, 'forbidden');
    }
    const filePath = path.resolve(base, file);
    if (filePath === base || !filePath.startsWith(base + path.sep)) {
      throw httpError(403, 'forbidden');
    }
    return sendFile(req, res, filePath);
  }

  // Everything else -> ROOT (as demo server.js), / -> index.html.
  let target = pathname;
  if (target === '/') target = '/index.html';
  const filePath = path.resolve(ROOT, '.' + target);
  if (filePath !== ROOT && !filePath.startsWith(ROOT + path.sep)) {
    throw httpError(403, 'forbidden');
  }
  if (filePath === ROOT) throw httpError(404, 'not found');
  return sendFile(req, res, filePath);
}

async function route(req, res) {
  let parsed;
  try {
    parsed = parseRequestUrl(req.url || '/');
  } catch (err) {
    if ((req.url || '').startsWith('/api')) return sendJsonError(req, res, err);
    return sendStaticError(req, res, err);
  }
  const { pathname, query } = parsed;
  if (pathname === '/api' || pathname.startsWith('/api/')) {
    try {
      await handleApi(req, res, pathname, query);
    } catch (err) {
      if (!req.complete && !req.readableEnded) req.resume();
      sendJsonError(req, res, err);
    }
    return;
  }
  try {
    await handleStatic(req, res, pathname);
  } catch (err) {
    sendStaticError(req, res, err);
  }
}

const server = http.createServer((req, res) => {
  res.on('error', () => {}); // ignore client disconnects (EPIPE) instead of crashing
  route(req, res).catch((err) => {
    console.error('[dect] unhandled request error:', err);
    if (!res.headersSent) {
      try {
        sendJson(req, res, 500, { detail: 'internal server error' });
      } catch {
        try {
          res.end();
        } catch {
          /* ignore */
        }
      }
    } else {
      try {
        res.end();
      } catch {
        /* ignore */
      }
    }
  });
});

server.on('clientError', (err, socket) => {
  if (socket.writable) socket.end('HTTP/1.1 400 Bad Request\r\nConnection: close\r\n\r\n');
});

server.on('error', (err) => {
  console.error(`[dect] server error: ${err.message}`);
  process.exit(1);
});

server.listen(PORT, () => {
  console.log(`dect server listening on http://localhost:${PORT}/`);
  console.log(`  ROOT        = ${ROOT}`);
  console.log(`  STATE_DIR   = ${STATE_DIR}`);
  console.log(`  SAMPLES_DIR = ${SAMPLES_DIR}`);
  console.log('Cross-origin isolation is ENABLED (COOP/COEP) so threaded WASM works.');
});
