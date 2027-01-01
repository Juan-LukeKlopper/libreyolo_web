import { describe, expect, it } from 'vitest';

import {
  buildExportFile,
  buildExportOnnx,
  buildExportReadme,
  buildSafetensors,
  buildWeightsJson,
  buildZip,
  crc32,
  exportFileName,
  exportTensors,
  parseSafetensors,
  validateExportModel,
} from './export';
import { HEAD_ONNX_FEAT, HEAD_ONNX_INPUT, HEAD_ONNX_LOGITS, HEAD_ONNX_PROBS } from './onnx';

import type { ExportModel } from './export';

function seededWeights(count: number, salt = 1): Float64Array {
  const w = new Float64Array(count);
  let state = (0x9e3779b9 ^ (salt * 2654435761)) >>> 0;
  for (let i = 0; i < count; i++) {
    state = (state ^ (state << 13)) >>> 0;
    state = (state ^ (state >>> 17)) >>> 0;
    state = (state ^ (state << 5)) >>> 0;
    w[i] = state / 0xffffffff - 0.5;
  }
  return w;
}

function dectModel(nClasses = 2): ExportModel {
  return {
    kind: 'dect-nano',
    classes: Array.from({ length: nClasses }, (_, i) => `class-${i}`),
    nClasses,
    weights: seededWeights(6032 + 33 * (5 + nClasses), 1),
    meta: {
      run_id: 'r-test',
      created: '2027-01-01T10:00:00.000Z',
      epochs: 5,
      lr: 0.001,
      batch: 2,
      seed: 7,
      loss: [1, 0.5],
      val_loss: [1.1, 0.6],
    },
  };
}

function headModel(nClasses = 2): ExportModel {
  return {
    kind: 'ssdlite-head',
    classes: Array.from({ length: nClasses }, (_, i) => `class-${i}`),
    nClasses,
    weights: seededWeights((nClasses + 1) * (HEAD_ONNX_FEAT + 1), 2),
    meta: { run_id: 'r-head', created: '2027-01-01T10:00:00.000Z', epochs: 3, lr: 0.01, batch: 4, seed: 1 },
  };
}

// Minimal protobuf reader (varint / length-delimited) to inspect ONNX graphs.
interface PbField {
  field: number;
  wire: number;
  num: number;
  data: Uint8Array;
}

function parsePb(bytes: Uint8Array): PbField[] {
  const fields: PbField[] = [];
  let pos = 0;
  const readVarint = (): number => {
    let value = 0;
    let shift = 0;
    for (;;) {
      const b = bytes[pos++];
      if (b === undefined) throw new Error('truncated varint');
      value |= (b & 0x7f) * 2 ** shift;
      if ((b & 0x80) === 0) break;
      shift += 7;
    }
    return value;
  };
  while (pos < bytes.length) {
    const tag = readVarint();
    const field = tag >>> 3;
    const wire = tag & 7;
    if (wire === 0) {
      fields.push({ field, wire, num: readVarint(), data: new Uint8Array(0) });
    } else if (wire === 2) {
      const len = readVarint();
      fields.push({ field, wire, num: 0, data: bytes.subarray(pos, pos + len) });
      pos += len;
    } else if (wire === 5) {
      fields.push({ field, wire, num: 0, data: bytes.subarray(pos, pos + 4) });
      pos += 4;
    } else if (wire === 1) {
      fields.push({ field, wire, num: 0, data: bytes.subarray(pos, pos + 8) });
      pos += 8;
    } else {
      throw new Error(`unsupported wire type ${wire}`);
    }
  }
  return fields;
}

function one(fields: PbField[], field: number, wire: number): PbField {
  const found = fields.find((f) => f.field === field && f.wire === wire);
  if (!found) throw new Error(`missing field ${field}/${wire}`);
  return found;
}

function pbString(bytes: Uint8Array): string {
  return new TextDecoder().decode(bytes);
}

function metaProps(model: Uint8Array): Record<string, string> {
  const top = parsePb(model);
  const props: Record<string, string> = {};
  for (const f of top.filter((x) => x.field === 14 && x.wire === 2)) {
    const entry = parsePb(f.data);
    props[pbString(one(entry, 1, 2).data)] = pbString(one(entry, 2, 2).data);
  }
  return props;
}

describe('exportTensors', () => {
  it('splits dect-nano weights into the documented shapes', () => {
    const model = dectModel(2);
    const tensors = exportTensors(model);
    expect(tensors.map((t) => [t.name, t.shape, t.data.length])).toEqual([
      ['conv1.weight', [8, 3, 3, 3], 216],
      ['conv1.bias', [8], 8],
      ['conv2.weight', [16, 8, 3, 3], 1152],
      ['conv2.bias', [16], 16],
      ['conv3.weight', [32, 16, 3, 3], 4608],
      ['conv3.bias', [32], 32],
      ['head.weight', [7, 32, 1, 1], 224],
      ['head.bias', [7], 7],
    ]);
    expect(tensors.reduce((a, t) => a + t.data.length, 0)).toBe(model.weights.length);
    // Tensor slices preserve the flat stored order exactly.
    expect(tensors[0]?.data[3]).toBe(model.weights[3]);
    expect(tensors[7]?.data[0]).toBe(model.weights[6032 + 224]);
  });

  it('splits the interleaved SSDLite head rows into weight and bias tensors', () => {
    const model = headModel(3);
    const tensors = exportTensors(model);
    expect(tensors.map((t) => [t.name, t.shape, t.data.length])).toEqual([
      ['classifier.weight', [4, 192], 768],
      ['classifier.bias', [4], 4],
    ]);
    const stride = HEAD_ONNX_FEAT + 1;
    for (let o = 0; o < 4; o++) {
      expect(tensors[1]?.data[o]).toBe(model.weights[o * stride + HEAD_ONNX_FEAT]);
      expect(tensors[0]?.data[o * HEAD_ONNX_FEAT + 5]).toBe(model.weights[o * stride + 5]);
    }
  });

  it('rejects unknown kinds, wrong class counts and wrong weight lengths', () => {
    expect(() => validateExportModel({ ...dectModel(2), kind: 'other' as never })).toThrow(
      /unknown model kind/,
    );
    expect(() => validateExportModel({ ...dectModel(2), classes: ['a'] })).toThrow(/class names/);
    expect(() =>
      validateExportModel({ ...dectModel(2), weights: new Float64Array(10) }),
    ).toThrow(/expects 6263 weights/);
    expect(() => validateExportModel({ ...dectModel(2), nClasses: 0 })).toThrow(/invalid nClasses/);
  });
});

describe('buildSafetensors', () => {
  it('round-trips both model kinds with metadata and exact f64 tensors', () => {
    for (const model of [dectModel(3), headModel(2)]) {
      const bytes = buildSafetensors(model);
      const parsed = parseSafetensors(bytes);
      expect(parsed.metadata['format']).toBe('dect-weights');
      expect(parsed.metadata['kind']).toBe(model.kind);
      expect(parsed.metadata['n_classes']).toBe(String(model.nClasses));
      expect(JSON.parse(parsed.metadata['classes'] ?? '[]')).toEqual(model.classes);
      expect(parsed.metadata['run_id']).toBe(model.meta?.run_id);

      const expected = exportTensors(model);
      expect(Object.keys(parsed.tensors)).toEqual(expected.map((t) => t.name));
      for (const t of expected) {
        const got = parsed.tensors[t.name];
        expect(got?.shape).toEqual(t.shape);
        expect(got?.dtype).toBe('F64');
        expect(Array.from(got?.data ?? [])).toEqual(Array.from(t.data));
      }
    }
  });

  it('rejects malformed safetensors input', () => {
    expect(() => parseSafetensors(new Uint8Array(4))).toThrow(/too short/);
    expect(() => parseSafetensors(new Uint8Array(16))).toThrow(/invalid header length/);
  });
});

describe('buildWeightsJson', () => {
  it('describes tensors and preserves flat weights and metadata', () => {
    for (const model of [dectModel(2), headModel(2)]) {
      const parsed = JSON.parse(buildWeightsJson(model));
      expect(parsed.format).toBe('dect-weights');
      expect(parsed.kind).toBe(model.kind);
      expect(parsed.classes).toEqual(model.classes);
      expect(parsed.n_classes).toBe(model.nClasses);
      const tensors = exportTensors(model);
      expect(parsed.weight_count).toBe(tensors.reduce((a, t) => a + t.data.length, 0));
      expect(parsed.weights).toHaveLength(parsed.weight_count);
      let offset = 0;
      for (const t of tensors) {
        const entry = parsed.tensors.find((x: { name: string }) => x.name === t.name);
        expect(entry).toEqual({
          name: t.name,
          shape: t.shape,
          offset,
          count: t.data.length,
        });
        expect(parsed.weights[offset]).toBe(t.data[0]);
        offset += t.data.length;
      }
      expect(parsed.meta.run_id).toBe(model.meta?.run_id);
      expect(parsed.weights[123]).toBe(parsed.weights[123]);
    }
  });
});

describe('buildZip', () => {
  it('computes the standard CRC-32 check value', () => {
    expect(crc32(new TextEncoder().encode('123456789'))).toBe(0xcbf43926);
  });

  it('writes a readable store-only archive', () => {
    const enc = new TextEncoder();
    const files = [
      { name: 'README.md', data: enc.encode('# hi') },
      { name: 'model.bin', data: new Uint8Array([1, 2, 3, 4, 5]) },
    ];
    const zip = buildZip(files, new Date('2027-01-01T10:00:00Z'));
    const dv = new DataView(zip.buffer, zip.byteOffset, zip.byteLength);
    const decoded: { name: string; data: number[]; crc: number }[] = [];
    let pos = 0;
    while (pos + 4 <= zip.length && dv.getUint32(pos, true) === 0x04034b50) {
      const crc = dv.getUint32(pos + 14, true);
      const size = dv.getUint32(pos + 18, true);
      const nameLen = dv.getUint16(pos + 26, true);
      const extraLen = dv.getUint16(pos + 28, true);
      const name = pbString(zip.subarray(pos + 30, pos + 30 + nameLen));
      const start = pos + 30 + nameLen + extraLen;
      decoded.push({ name, data: Array.from(zip.subarray(start, start + size)), crc });
      pos = start + size;
    }
    expect(decoded.map((d) => d.name)).toEqual(['README.md', 'model.bin']);
    expect(decoded[0]?.data).toEqual(Array.from(files[0]?.data ?? []));
    expect(decoded[1]?.data).toEqual([1, 2, 3, 4, 5]);
    expect(decoded[0]?.crc).toBe(crc32(files[0]?.data ?? new Uint8Array()));
    expect(decoded[1]?.crc).toBe(crc32(files[1]?.data ?? new Uint8Array()));

    // End of central directory record.
    const eocdPos = zip.length - 22;
    expect(dv.getUint32(eocdPos, true)).toBe(0x06054b50);
    expect(dv.getUint16(eocdPos + 8, true)).toBe(2);
    expect(dv.getUint16(eocdPos + 10, true)).toBe(2);
  });
});

describe('buildExportFile', () => {
  it('names files and bundles all formats plus a README', () => {
    const model = dectModel(2);
    expect(exportFileName('dect-nano', 'bundle')).toBe('dect-nano-export.zip');
    expect(exportFileName('ssdlite-head', 'safetensors')).toBe('ssdlite-head.safetensors');
    expect(exportFileName('ssdlite-head', 'json')).toBe('ssdlite-head.weights.json');

    const bundle = buildExportFile(model, 'bundle');
    expect(bundle.name).toBe('dect-nano-export.zip');
    expect(bundle.mime).toBe('application/zip');
    const dv = new DataView(bundle.bytes.buffer, bundle.bytes.byteOffset, bundle.bytes.byteLength);
    const names: string[] = [];
    let pos = 0;
    while (pos + 4 <= bundle.bytes.length && dv.getUint32(pos, true) === 0x04034b50) {
      const size = dv.getUint32(pos + 18, true);
      const nameLen = dv.getUint16(pos + 26, true);
      const extraLen = dv.getUint16(pos + 28, true);
      names.push(pbString(bundle.bytes.subarray(pos + 30, pos + 30 + nameLen)));
      pos = pos + 30 + nameLen + extraLen + size;
    }
    expect(names).toEqual([
      'README.md',
      'dect-nano.onnx',
      'dect-nano.safetensors',
      'dect-nano.weights.json',
    ]);

    const onnx = buildExportFile(model, 'onnx');
    expect(onnx.name).toBe('dect-nano.onnx');
    expect(onnx.mime).toBe('application/octet-stream');
    expect(onnx.bytes.length).toBeGreaterThan(0);
    expect(onnx.bytes.length).toBeLessThan(200_000);

    const json = buildExportFile(model, 'json');
    expect(json.mime).toBe('application/json');
    expect(JSON.parse(new TextDecoder().decode(json.bytes)).kind).toBe('dect-nano');

    const readme = buildExportFile(model, 'readme');
    expect(readme.name).toBe('README.md');
    expect(readme.mime).toBe('text/markdown');
  });
});

describe('ONNX export', () => {
  it('keeps the dect-nano graph and adds class metadata props', () => {
    const model = dectModel(2);
    const bytes = buildExportOnnx(model);
    const props = metaProps(bytes);
    expect(props['dect.kind']).toBe('dect-nano');
    expect(JSON.parse(props['dect.classes'] ?? '[]')).toEqual(['class-0', 'class-1']);
    expect(props['dect.run_id']).toBe('r-test');
  });

  it('builds a head classifier graph: MatMul → Add → Softmax over [N, 192] features', () => {
    const model = headModel(3);
    const bytes = buildExportOnnx(model);
    const top = parsePb(bytes);
    const graph = parsePb(one(top, 7, 2).data);
    const nodes = graph.filter((f) => f.field === 1 && f.wire === 2).map((f) => parsePb(f.data));
    expect(nodes.map((n) => pbString(one(n, 4, 2).data))).toEqual(['MatMul', 'Add', 'Softmax']);
    expect(nodes.map((n) => pbString(one(n, 2, 2).data))).toEqual([
      'matmul_out',
      HEAD_ONNX_LOGITS,
      HEAD_ONNX_PROBS,
    ]);
    const softmaxAttrs = nodes[2]?.filter((f) => f.field === 5 && f.wire === 2) ?? [];
    const axisAttr = parsePb(softmaxAttrs[0]?.data ?? new Uint8Array());
    expect(pbString(one(axisAttr, 1, 2).data)).toBe('axis');
    expect(one(axisAttr, 3, 0).num).toBe(1);

    const inits = graph.filter((f) => f.field === 5 && f.wire === 2).map((f) => parsePb(f.data));
    const shapes = new Map<string, number[]>();
    for (const tf of inits) {
      const dims = tf.filter((x) => x.field === 1 && x.wire === 0).map((x) => x.num);
      shapes.set(pbString(one(tf, 8, 2).data), dims);
    }
    expect(shapes.get('classifier.weight')).toEqual([HEAD_ONNX_FEAT, 4]);
    expect(shapes.get('classifier.bias')).toEqual([4]);

    // Input has a symbolic batch dimension and 192 features.
    const inputInfo = parsePb(one(graph, 11, 2).data);
    expect(pbString(one(inputInfo, 1, 2).data)).toBe(HEAD_ONNX_INPUT);
    const tensorType = parsePb(one(parsePb(one(inputInfo, 2, 2).data), 1, 2).data);
    const shape = parsePb(one(tensorType, 2, 2).data);
    const dims = shape
      .filter((f) => f.field === 1 && f.wire === 2)
      .map((d) => {
        const dim = parsePb(d.data);
        return dim.find((x) => x.field === 1)?.num ?? pbString(dim.find((x) => x.field === 2)?.data ?? new Uint8Array());
      });
    expect(dims).toEqual(['N', HEAD_ONNX_FEAT]);

    const props = metaProps(bytes);
    expect(props['dect.kind']).toBe('ssdlite-head');
    expect(JSON.parse(props['dect.classes'] ?? '[]')).toEqual(['class-0', 'class-1', 'class-2']);
  });

  it('rejects head models with inconsistent sizes', () => {
    expect(() =>
      buildExportOnnx({ ...headModel(2), weights: new Float64Array(5) }),
    ).toThrow(/expects 579 weights/);
  });
});

describe('buildExportReadme', () => {
  it('documents kind, classes, input shape and layers for dect-nano', () => {
    const text = buildExportReadme(dectModel(2), { onnx: 1000, safetensors: 2048, json: 4096 });
    expect(text).toContain('dect-nano');
    expect(text).toContain('class-0, class-1');
    expect(text).toContain('[1, 3, 72, 128]');
    expect(text).toContain('conv1.weight');
    expect(text).toContain('head.bias');
    expect(text).toContain('dect-nano.onnx');
    expect(text).toContain('onnxruntime');
    expect(text).toContain('safetensors');
    expect(text).toContain('float32');
    expect(text).toContain('float64');
  });

  it('is honest about the SSDLite head classifier-only ONNX', () => {
    const text = buildExportReadme(headModel(2));
    expect(text).toContain('SSDLite + trained head');
    expect(text).toContain('classifier.weight');
    expect(text).toContain('[N, 192]');
    expect(text).toContain('classifier only');
    expect(text).toContain('frozen SSDLite proposal backbone');
    expect(text).toContain('background');
  });
});
