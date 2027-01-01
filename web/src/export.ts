import {
  HEAD_ONNX_FEAT,
  HEAD_ONNX_INPUT,
  HEAD_ONNX_LOGITS,
  HEAD_ONNX_PROBS,
  ONNX_INPUT,
  ONNX_OUTPUT,
  buildDectOnnx,
  buildHeadOnnx,
} from './onnx';

import type { ModelKind } from './types';

export type ExportFormat = 'bundle' | 'onnx' | 'safetensors' | 'json' | 'readme';

export interface ExportModelMeta {
  run_id?: string;
  created?: string;
  epochs?: number;
  lr?: number;
  batch?: number;
  seed?: number;
  loss?: number[];
  val_loss?: number[];
}

export interface ExportModel {
  kind: ModelKind;
  classes: string[];
  nClasses: number;
  weights: Float64Array;
  meta?: ExportModelMeta;
}

export interface ExportTensor {
  name: string;
  shape: number[];
  data: Float64Array;
}

const textEncoder = new TextEncoder();

function product(shape: number[]): number {
  return shape.reduce((a, b) => a * b, 1);
}

function sliceTensor(
  weights: Float64Array,
  offset: number,
  name: string,
  shape: number[],
): ExportTensor {
  const count = product(shape);
  if (offset < 0 || offset + count > weights.length) {
    throw new Error(`export: tensor ${name} (${count} values at ${offset}) exceeds weights`);
  }
  return { name, shape, data: weights.slice(offset, offset + count) };
}

export function validateExportModel(model: ExportModel): void {
  if (model.kind !== 'dect-nano' && model.kind !== 'ssdlite-head') {
    throw new Error(`export: unknown model kind ${String(model.kind)}`);
  }
  if (!Number.isInteger(model.nClasses) || model.nClasses < 1) {
    throw new Error(`export: invalid nClasses ${model.nClasses}`);
  }
  if (model.classes.length !== model.nClasses) {
    throw new Error(
      `export: ${model.classes.length} class names for ${model.nClasses} classes`,
    );
  }
  const expected =
    model.kind === 'dect-nano'
      ? 6032 + 33 * (5 + model.nClasses)
      : (model.nClasses + 1) * (HEAD_ONNX_FEAT + 1);
  if (model.weights.length !== expected) {
    throw new Error(
      `export: ${model.kind} with ${model.nClasses} classes expects ${expected} weights, got ${model.weights.length}`,
    );
  }
}

/** Split the flat stored weights into named, shaped tensors. */
export function exportTensors(model: ExportModel): ExportTensor[] {
  validateExportModel(model);
  const w = model.weights;
  if (model.kind === 'dect-nano') {
    const nc = 5 + model.nClasses;
    const shapes: [string, number[]][] = [
      ['conv1.weight', [8, 3, 3, 3]],
      ['conv1.bias', [8]],
      ['conv2.weight', [16, 8, 3, 3]],
      ['conv2.bias', [16]],
      ['conv3.weight', [32, 16, 3, 3]],
      ['conv3.bias', [32]],
      ['head.weight', [nc, 32, 1, 1]],
      ['head.bias', [nc]],
    ];
    let offset = 0;
    return shapes.map(([name, shape]) => {
      const t = sliceTensor(w, offset, name, shape);
      offset += product(shape);
      return t;
    });
  }

  const nOut = model.nClasses + 1;
  const stride = HEAD_ONNX_FEAT + 1;
  const weight = new Float64Array(nOut * HEAD_ONNX_FEAT);
  const bias = new Float64Array(nOut);
  for (let o = 0; o < nOut; o++) {
    const row = o * stride;
    weight.set(w.subarray(row, row + HEAD_ONNX_FEAT), o * HEAD_ONNX_FEAT);
    bias[o] = w[row + HEAD_ONNX_FEAT] ?? 0;
  }
  return [
    { name: 'classifier.weight', shape: [nOut, HEAD_ONNX_FEAT], data: weight },
    { name: 'classifier.bias', shape: [nOut], data: bias },
  ];
}

// ---------------------------------------------------------------------------
// ONNX
// ---------------------------------------------------------------------------

export function buildExportOnnx(model: ExportModel): Uint8Array {
  validateExportModel(model);
  const meta = {
    classes: model.classes,
    runId: model.meta?.run_id,
    created: model.meta?.created,
  };
  return model.kind === 'dect-nano'
    ? buildDectOnnx(model.weights, model.nClasses, meta)
    : buildHeadOnnx(model.weights, model.nClasses, meta);
}

// ---------------------------------------------------------------------------
// Safetensors
// ---------------------------------------------------------------------------

interface SafetensorsHeaderEntry {
  dtype: string;
  shape: number[];
  data_offsets: [number, number];
}

export interface ParsedSafetensors {
  metadata: Record<string, string>;
  tensors: Record<string, { dtype: string; shape: number[]; data: Float64Array }>;
}

function encodeF64LE(data: Float64Array): Uint8Array {
  const bytes = new Uint8Array(data.length * 8);
  const dv = new DataView(bytes.buffer);
  for (let i = 0; i < data.length; i++) dv.setFloat64(i * 8, data[i] ?? 0, true);
  return bytes;
}

export function buildSafetensors(model: ExportModel): Uint8Array {
  const tensors = exportTensors(model);
  const header: Record<string, SafetensorsHeaderEntry | Record<string, string>> = {};
  header['__metadata__'] = {
    format: 'dect-weights',
    kind: model.kind,
    classes: JSON.stringify(model.classes),
    n_classes: String(model.nClasses),
    ...(model.meta?.run_id ? { run_id: model.meta.run_id } : {}),
    ...(model.meta?.created ? { created: model.meta.created } : {}),
    ...(model.meta?.epochs !== undefined ? { epochs: String(model.meta.epochs) } : {}),
    ...(model.meta?.lr !== undefined ? { lr: String(model.meta.lr) } : {}),
    ...(model.meta?.batch !== undefined ? { batch: String(model.meta.batch) } : {}),
    ...(model.meta?.seed !== undefined ? { seed: String(model.meta.seed) } : {}),
  };

  let offset = 0;
  const chunks: Uint8Array[] = [];
  for (const t of tensors) {
    const bytes = encodeF64LE(t.data);
    header[t.name] = {
      dtype: 'F64',
      shape: t.shape,
      data_offsets: [offset, offset + bytes.length],
    };
    chunks.push(bytes);
    offset += bytes.length;
  }

  let headerBytes = textEncoder.encode(JSON.stringify(header));
  const padded = Math.ceil(headerBytes.length / 8) * 8;
  if (padded !== headerBytes.length) {
    const withSpaces = new Uint8Array(padded);
    withSpaces.fill(0x20);
    withSpaces.set(headerBytes);
    headerBytes = withSpaces;
  }

  const out = new Uint8Array(8 + headerBytes.length + offset);
  const dv = new DataView(out.buffer);
  dv.setUint32(0, headerBytes.length, true);
  dv.setUint32(4, 0, true);
  out.set(headerBytes, 8);
  let pos = 8 + headerBytes.length;
  for (const chunk of chunks) {
    out.set(chunk, pos);
    pos += chunk.length;
  }
  return out;
}

/** Parse a safetensors file (F64/F32 tensors) back into named arrays. */
export function parseSafetensors(bytes: Uint8Array): ParsedSafetensors {
  if (bytes.length < 8) throw new Error('safetensors: file too short');
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const headerLen = dv.getUint32(0, true) + dv.getUint32(4, true) * 2 ** 32;
  if (headerLen <= 0 || 8 + headerLen > bytes.length) {
    throw new Error(`safetensors: invalid header length ${headerLen}`);
  }
  const headerText = new TextDecoder().decode(bytes.subarray(8, 8 + headerLen));
  const parsed = JSON.parse(headerText) as Record<string, unknown>;
  const dataStart = 8 + headerLen;
  const dataLen = bytes.length - dataStart;
  const metadata: Record<string, string> = {};
  const tensors: ParsedSafetensors['tensors'] = {};
  for (const [name, raw] of Object.entries(parsed)) {
    if (name === '__metadata__') {
      for (const [k, v] of Object.entries((raw ?? {}) as Record<string, unknown>)) {
        metadata[k] = String(v);
      }
      continue;
    }
    const entry = raw as Partial<SafetensorsHeaderEntry>;
    if (!entry || !Array.isArray(entry.shape) || !Array.isArray(entry.data_offsets)) {
      throw new Error(`safetensors: invalid header entry for ${name}`);
    }
    const [start, end] = entry.data_offsets;
    if (
      typeof start !== 'number' ||
      typeof end !== 'number' ||
      start < 0 ||
      end > dataLen ||
      end < start
    ) {
      throw new Error(`safetensors: invalid data offsets for ${name}`);
    }
    const dtype = entry.dtype;
    const count = product(entry.shape);
    const slice = bytes.subarray(dataStart + start, dataStart + end);
    const out = new Float64Array(count);
    if (dtype === 'F64') {
      if (slice.length !== count * 8) throw new Error(`safetensors: ${name} size mismatch`);
      const sdv = new DataView(slice.buffer, slice.byteOffset, slice.byteLength);
      for (let i = 0; i < count; i++) out[i] = sdv.getFloat64(i * 8, true);
    } else if (dtype === 'F32') {
      if (slice.length !== count * 4) throw new Error(`safetensors: ${name} size mismatch`);
      const sdv = new DataView(slice.buffer, slice.byteOffset, slice.byteLength);
      for (let i = 0; i < count; i++) out[i] = sdv.getFloat32(i * 4, true);
    } else {
      throw new Error(`safetensors: unsupported dtype ${String(dtype)}`);
    }
    tensors[name] = { dtype: String(dtype), shape: entry.shape, data: out };
  }
  return { metadata, tensors };
}

// ---------------------------------------------------------------------------
// JSON weights
// ---------------------------------------------------------------------------

export function buildWeightsJson(model: ExportModel): string {
  const tensors = exportTensors(model);
  let offset = 0;
  const flat: number[] = [];
  const layout = tensors.map((t) => {
    const entry = { name: t.name, shape: t.shape, offset, count: t.data.length };
    for (let i = 0; i < t.data.length; i++) flat.push(t.data[i] ?? 0);
    offset += t.data.length;
    return entry;
  });

  const format =
    model.kind === 'dect-nano'
      ? {
          input: {
            name: ONNX_INPUT,
            shape: [1, 3, 72, 128],
            dtype: 'float32',
            layout: 'NCHW',
            preprocess:
              'RGB 0..1, bilinear resize to 72x128 (align corners: (i+0.5)*src/dst-0.5)', 
          },
          output: {
            name: ONNX_OUTPUT,
            shape: [1, 5 + model.nClasses, 9, 16],
            dtype: 'float32',
            layout: 'out[(oc*9 + y)*16 + x]',
            channels: [
              '0: objectness logit',
              '1..4: tx, ty, tw, th logits',
              `5..${4 + model.nClasses}: class logits`,
            ],
          },
        }
      : {
          input: {
            name: HEAD_ONNX_INPUT,
            shape: ['N', HEAD_ONNX_FEAT],
            dtype: 'float32',
            description:
              '8x8 RGB patch per proposal, row-major (gy, gx, channel), values 0..1',
          },
          output: {
            names: [HEAD_ONNX_PROBS, HEAD_ONNX_LOGITS],
            shape: ['N', model.nClasses + 1],
            dtype: 'float32',
            description: 'softmax probabilities and raw logits; row n_classes is background',
          },
        };

  const payload = {
    format: 'dect-weights',
    format_version: 1,
    kind: model.kind,
    classes: model.classes,
    n_classes: model.nClasses,
    weight_count: flat.length,
    ...format,
    tensors: layout,
    meta: model.meta ?? {},
    weights: flat,
  };
  return JSON.stringify(payload, null, 2);
}

// ---------------------------------------------------------------------------
// README
// ---------------------------------------------------------------------------

function formatBytes(n: number): string {
  if (n < 1024) return `${n} B`;
  if (n < 1024 * 1024) return `${(n / 1024).toFixed(1)} KB`;
  return `${(n / (1024 * 1024)).toFixed(2)} MB`;
}

function classLines(classes: string[]): string {
  return classes.map((name, i) => `| ${i} | ${name.replace(/\|/g, '\\|')} |`).join('\n');
}

function tensorLines(tensors: ExportTensor[]): string {
  return tensors
    .map((t) => `| \`${t.name}\` | [${t.shape.join(', ')}] | ${t.data.length} |`)
    .join('\n');
}

export function buildExportReadme(model: ExportModel, sizes?: Partial<Record<ExportFormat, number>>): string {
  validateExportModel(model);
  const tensors = exportTensors(model);
  const nParams = tensors.reduce((a, t) => a + t.data.length, 0);
  const kindLabel = model.kind === 'dect-nano' ? 'dect-nano' : 'SSDLite + trained head';
  const sizesBlock = sizes
    ? `\n## Files in this export\n\n${(['bundle', 'onnx', 'safetensors', 'json', 'readme'] as ExportFormat[])
        .filter((f) => f !== 'bundle' && sizes[f] !== undefined)
        .map((f) => {
          const label =
            f === 'onnx'
              ? `${model.kind}.onnx`
              : f === 'safetensors'
                ? `${model.kind}.safetensors`
                : f === 'json'
                  ? `${model.kind}.weights.json`
                  : 'README.md';
          return `- \`${label}\` — ${formatBytes(sizes[f] ?? 0)}`;
        })
        .join('\n')}\n`
    : '';

  const sections: string[] = [];
  sections.push(`# ${kindLabel} — dect model export

Exported from **dect**, a browser object-detection workbench
(https://github.com/Juan-LukeKlopper/libreyolo_web, MIT licence).

- **Model kind:** \`${model.kind}\`
- **Classes (${model.classes.length}):** ${model.classes.join(', ') || '(none)'}
- **Trained parameters:** ${nParams} (stored as float64 in the app)
${model.meta?.run_id ? `- **Run:** \`${model.meta.run_id}\`\n` : ''}${model.meta?.created ? `- **Created:** ${model.meta.created}\n` : ''}${model.meta?.epochs !== undefined ? `- **Training:** ${model.meta.epochs} epochs · lr ${model.meta.lr} · batch ${model.meta.batch} · seed ${model.meta.seed}\n` : ''}
${sizesBlock}`);

  sections.push(`## Classes

| Index | Name |
| --- | --- |
${classLines(model.classes)}`);

  if (model.kind === 'dect-nano') {
    sections.push(`## Architecture and shapes

A tiny grid detector: three strided 3×3 convolutions with ReLU, then a 1×1 head.
Input is RGB, 128×72, CHW float32 in 0..1.

| Tensor | Shape | Values |
| --- | --- | --- |
${tensorLines(tensors)}

- **Input:** \`${ONNX_INPUT}\` — shape \`[1, 3, 72, 128]\` (CHW, values 0..1). Preprocess by
  bilinear-resizing the source image to 128×72 with the align-corners convention
  \`f = (i + 0.5) * src / dst - 0.5\`, then \`value = rgb / 255\`.
- **Output:** \`${ONNX_OUTPUT}\` — shape \`[1, 5+C, 9, 16]\`, layout \`out[(oc*9 + y)*16 + x]\`.
  Channels: \`0\` objectness logit, \`1..4\` \`tx, ty, tw, th\` logits, \`5..5+C-1\` class logits.
- **Decode:** \`score = sigmoid(obj)\`; for each cell take \`argmax\` over the class logits;
  \`cx = (gx + sigmoid(tx)) / 16\`, \`cy = (gy + sigmoid(ty)) / 9\`, \`w = sigmoid(tw)\`,
  \`h = sigmoid(th)\`, convert the box from cell coordinates to a normalised centre box,
  clamp to 0..1 and scale to image pixels. Keep cells with \`score >= confidence\`, then
  apply per-class NMS (IoU threshold 0.5, up to 50 detections per class).
- **ONNX graph:** opset 13, ir_version 8, fully self-contained (all weights are
  initializers). ONNX weights are float32 (standard runtime dtype); the safetensors and
  JSON files keep the exact float64 values.`);
  } else {
    sections.push(`## Architecture and shapes

The trained part of the SSDLite + head model is a softmax linear classifier over 8×8 RGB
patch features. The frozen SSDLite proposal backbone from the app is **not** included
here — this export is the trained classifier only.

| Tensor | Shape | Values |
| --- | --- | --- |
${tensorLines(tensors)}

- **Input:** \`${HEAD_ONNX_INPUT}\` — shape \`[N, ${HEAD_ONNX_FEAT}]\`. For each proposal box, sample
  an 8×8 grid of RGB patches (cell centres at \`(g + 0.5) / 8\` of the box, bilinear sampling
  clamped to the image), laid out row-major as \`(gy, gx, channel)\` and normalised to 0..1.
- **Outputs:** \`${HEAD_ONNX_PROBS}\` — softmax probabilities \`[N, C+1]\`; \`${HEAD_ONNX_LOGITS}\` —
  raw logits \`[N, C+1]\`. Row \`C\` (the last row) is the background class.
- **Decode:** a proposal is kept when its best user class has probability \`>= confidence\`
  and strictly greater than the background probability; then apply per-class NMS (IoU 0.5).
- **Detection pipeline:** boxes come from the frozen SSDLite MobileNet v2 COCO backbone
  (bundled with dect, not exported here). Feed proposal features through this classifier to
  label them outside dect.
- **ONNX graph:** opset 13, ir_version 8, dynamic batch dimension \`N\`. ONNX weights are
  float32; the safetensors and JSON files keep the exact float64 values.`);
  }

  sections.push(`## Using the files outside dect

### ONNX (\`${model.kind}.onnx\`)

Python with \`onnx\` and \`onnxruntime\`:

\`\`\`python
import json, numpy as np, onnx, onnxruntime as ort

onnx.checker.check_model(onnx.load("${model.kind}.onnx"))
sess = ort.InferenceSession("${model.kind}.onnx", providers=["CPUExecutionProvider"])
print([i.name for i in sess.get_inputs()], [o.name for o in sess.get_outputs()])
${
  model.kind === 'dect-nano'
    ? `x = np.zeros((1, 3, 72, 128), dtype=np.float32)  # preprocess your image here
out = sess.run("${ONNX_OUTPUT}", {"${ONNX_INPUT}": x})[0]`
    : `feats = np.zeros((1, ${HEAD_ONNX_FEAT}), dtype=np.float32)  # 8x8 RGB patches
probs, logits = sess.run(["${HEAD_ONNX_PROBS}", "${HEAD_ONNX_LOGITS}"], {"${HEAD_ONNX_INPUT}": feats})`
}
\`\`\`

JavaScript with \`onnxruntime-node\` or \`onnxruntime-web\`:

\`\`\`js
import * as ort from 'onnxruntime-node';
const session = await ort.InferenceSession.create('${model.kind}.onnx');
const input = new ort.Tensor('float32', new Float32Array(${model.kind === 'dect-nano' ? '3 * 72 * 128' : HEAD_ONNX_FEAT}), [${
    model.kind === 'dect-nano' ? '1, 3, 72, 128' : `1, ${HEAD_ONNX_FEAT}`
  }]);
const results = await session.run({ ${model.kind === 'dect-nano' ? `'${ONNX_INPUT}': input` : `'${HEAD_ONNX_INPUT}': input`} });
console.log(results['${model.kind === 'dect-nano' ? ONNX_OUTPUT : HEAD_ONNX_PROBS}']);
\`\`\`

The ONNX model's \`metadata_props\` also record \`dect.kind\` and \`dect.classes\` (JSON array).

### Safetensors (\`${model.kind}.safetensors\`)

Exact float64 tensors with shapes matching the table above, plus a \`__metadata__\` block
(kind, classes, run metadata). Load with the \`safetensors\` library:

\`\`\`python
from safetensors.numpy import load_file
tensors = load_file("${model.kind}.safetensors")
for name, array in tensors.items():
    print(name, array.shape, array.dtype)
\`\`\`

### JSON weights (\`${model.kind}.weights.json\`)

A single JSON file: metadata, layer table (\`tensors\` with name, shape, offset, count) and
\`weights\` — a flat array of float64 values in the order of the layer table. \`meta\` carries
the run hyperparameters and loss curves.

## Honest notes

- **dect-nano** is a small custom detector (~6k parameters), not a general-purpose model.
  The ONNX file is the full inference graph (preprocessing and NMS stay on your side).
- **SSDLite head ONNX** is only the classifier over 8×8 patch features. There is no
  single ONNX file with the SSDLite backbone fused in: the backbone is a frozen base model
  the app already ships, and fusing both into one graph is outside this export.
- ONNX tensors are float32; safetensors and JSON preserve the exact float64 weights.
- Export is entirely client-side: the weights never leave your browser.
`);

  return sections.join('\n\n');
}

// ---------------------------------------------------------------------------
// Store-only ZIP writer (no compression, no dependencies)
// ---------------------------------------------------------------------------

export interface ZipEntry {
  name: string;
  data: Uint8Array;
}

const CRC_TABLE = (() => {
  const table = new Uint32Array(256);
  for (let n = 0; n < 256; n++) {
    let c = n;
    for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    table[n] = c >>> 0;
  }
  return table;
})();

export function crc32(data: Uint8Array): number {
  let crc = 0xffffffff;
  for (let i = 0; i < data.length; i++) {
    crc = (CRC_TABLE[(crc ^ (data[i] ?? 0)) & 0xff] ?? 0) ^ (crc >>> 8);
  }
  return (crc ^ 0xffffffff) >>> 0;
}

function dosDateTime(date: Date): { time: number; date: number } {
  const year = Math.max(1980, date.getFullYear());
  const time =
    ((date.getHours() & 0x1f) << 11) |
    ((date.getMinutes() & 0x3f) << 5) |
    ((date.getSeconds() >> 1) & 0x1f);
  const day =
    (((year - 1980) & 0x7f) << 9) |
    (((date.getMonth() + 1) & 0x0f) << 5) |
    (date.getDate() & 0x1f);
  return { time, date: day };
}

interface ZipCentralEntry {
  nameBytes: Uint8Array;
  crc: number;
  size: number;
  offset: number;
}

export function buildZip(entries: ZipEntry[], modified: Date = new Date()): Uint8Array {
  const { time, date } = dosDateTime(modified);
  const localParts: Uint8Array[] = [];
  const central: ZipCentralEntry[] = [];
  let offset = 0;

  for (const entry of entries) {
    const nameBytes = textEncoder.encode(entry.name);
    const crc = crc32(entry.data);
    const local = new Uint8Array(30 + nameBytes.length);
    const dv = new DataView(local.buffer);
    dv.setUint32(0, 0x04034b50, true); // local file header signature
    dv.setUint16(4, 20, true); // version needed
    dv.setUint16(6, 0x0800, true); // UTF-8 file names
    dv.setUint16(8, 0, true); // method: store
    dv.setUint16(10, time, true);
    dv.setUint16(12, date, true);
    dv.setUint32(14, crc, true);
    dv.setUint32(18, entry.data.length, true);
    dv.setUint32(22, entry.data.length, true);
    dv.setUint16(26, nameBytes.length, true);
    dv.setUint16(28, 0, true);
    local.set(nameBytes, 30);
    localParts.push(local, entry.data);
    central.push({ nameBytes, crc, size: entry.data.length, offset });
    offset += local.length + entry.data.length;
  }

  const centralParts: Uint8Array[] = [];
  let centralSize = 0;
  for (const c of central) {
    const header = new Uint8Array(46 + c.nameBytes.length);
    const dv = new DataView(header.buffer);
    dv.setUint32(0, 0x02014b50, true); // central directory signature
    dv.setUint16(4, 20, true); // version made by
    dv.setUint16(6, 20, true); // version needed
    dv.setUint16(8, 0x0800, true); // UTF-8 names
    dv.setUint16(10, 0, true); // method: store
    dv.setUint16(12, time, true);
    dv.setUint16(14, date, true);
    dv.setUint32(16, c.crc, true);
    dv.setUint32(20, c.size, true);
    dv.setUint32(24, c.size, true);
    dv.setUint16(28, c.nameBytes.length, true);
    dv.setUint16(30, 0, true); // extra length
    dv.setUint16(32, 0, true); // comment length
    dv.setUint16(34, 0, true); // disk number
    dv.setUint16(36, 0, true); // internal attrs
    dv.setUint32(38, 0, true); // external attrs
    dv.setUint32(42, c.offset, true);
    header.set(c.nameBytes, 46);
    centralParts.push(header);
    centralSize += header.length;
  }

  const eocd = new Uint8Array(22);
  const dv = new DataView(eocd.buffer);
  dv.setUint32(0, 0x06054b50, true);
  dv.setUint16(4, 0, true);
  dv.setUint16(6, 0, true);
  dv.setUint16(8, central.length, true);
  dv.setUint16(10, central.length, true);
  dv.setUint32(12, centralSize, true);
  dv.setUint32(16, offset, true);
  dv.setUint16(20, 0, true);

  const out = new Uint8Array(offset + centralSize + eocd.length);
  let pos = 0;
  for (const part of localParts) {
    out.set(part, pos);
    pos += part.length;
  }
  pos = offset;
  for (const part of centralParts) {
    out.set(part, pos);
    pos += part.length;
  }
  out.set(eocd, pos);
  return out;
}

// ---------------------------------------------------------------------------
// Export entry points
// ---------------------------------------------------------------------------

export function exportFileName(kind: ModelKind, format: ExportFormat): string {
  switch (format) {
    case 'bundle':
      return `${kind}-export.zip`;
    case 'onnx':
      return `${kind}.onnx`;
    case 'safetensors':
      return `${kind}.safetensors`;
    case 'json':
      return `${kind}.weights.json`;
    case 'readme':
      return 'README.md';
  }
}

export function exportMime(format: ExportFormat): string {
  switch (format) {
    case 'bundle':
      return 'application/zip';
    case 'onnx':
    case 'safetensors':
      return 'application/octet-stream';
    case 'json':
      return 'application/json';
    case 'readme':
      return 'text/markdown';
  }
}

export interface ExportFile {
  name: string;
  mime: string;
  bytes: Uint8Array;
}

export function buildExportFile(model: ExportModel, format: ExportFormat): ExportFile {
  validateExportModel(model);
  const name = exportFileName(model.kind, format);
  const mime = exportMime(format);
  if (format === 'bundle') {
    const onnx = buildExportOnnx(model);
    const safetensors = buildSafetensors(model);
    const json = textEncoder.encode(buildWeightsJson(model));
    const sizes: Partial<Record<ExportFormat, number>> = {
      onnx: onnx.length,
      safetensors: safetensors.length,
      json: json.length,
    };
    const readme = textEncoder.encode(buildExportReadme(model, sizes));
    const bytes = buildZip(
      [
        { name: 'README.md', data: readme },
        { name: exportFileName(model.kind, 'onnx'), data: onnx },
        { name: exportFileName(model.kind, 'safetensors'), data: safetensors },
        { name: exportFileName(model.kind, 'json'), data: json },
      ],
      model.meta?.created ? new Date(model.meta.created) : new Date(),
    );
    return { name, mime, bytes };
  }
  if (format === 'onnx') return { name, mime, bytes: buildExportOnnx(model) };
  if (format === 'safetensors') return { name, mime, bytes: buildSafetensors(model) };
  if (format === 'json') return { name, mime, bytes: textEncoder.encode(buildWeightsJson(model)) };
  return { name, mime, bytes: textEncoder.encode(buildExportReadme(model)) };
}
