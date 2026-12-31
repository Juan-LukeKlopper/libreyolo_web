import { describe, expect, it } from 'vitest';

import { ONNX_INPUT, ONNX_OUTPUT, buildDectOnnx } from './onnx';
import { buildTargets, splitTrainVal } from './train';
import { decodeWeightsB64, encodeWeightsB64 } from './wasm';

import type { Box, DatasetImage } from './types';

function makeImage(id: string, overrides: Partial<DatasetImage> = {}): DatasetImage {
  return { id, name: `${id}.png`, file: `images/${id}.png`, w: 100, h: 100, boxes: [], ...overrides };
}

function makeBox(cls: number, x1: number, y1: number, x2: number, y2: number): Box {
  return { cls, x1, y1, x2, y2 };
}

describe('splitTrainVal', () => {
  it('sorts by id and assigns every 5th image (i % 5 == 0) to val', () => {
    const ids = ['j', 'c', 'a', 'i', 'b', 'h', 'd', 'g', 'e', 'f'];
    const images = ids.map((id) => makeImage(id));
    const { train, val } = splitTrainVal(images);
    expect(val.map((i) => i.id)).toEqual(['a', 'f']);
    expect(train.map((i) => i.id)).toEqual(['b', 'c', 'd', 'e', 'g', 'h', 'i', 'j']);
    // Input order untouched.
    expect(images.map((i) => i.id)).toEqual(ids);
  });

  it('handles five images (index 0 only is val)', () => {
    const images = ['a', 'b', 'c', 'd', 'e'].map((id) => makeImage(id));
    const { train, val } = splitTrainVal(images);
    expect(val.map((i) => i.id)).toEqual(['a']);
    expect(train.map((i) => i.id)).toEqual(['b', 'c', 'd', 'e']);
  });

  it('handles 1 and 0 images', () => {
    const one = splitTrainVal([makeImage('z')]);
    expect(one.val.map((i) => i.id)).toEqual(['z']);
    expect(one.train).toEqual([]);
    const none = splitTrainVal([]);
    expect(none.train).toEqual([]);
    expect(none.val).toEqual([]);
  });
});

describe('buildTargets', () => {
  it('assigns boxes to centre cells and lets the first annotation win collisions', () => {
    const img = makeImage('img1', {
      w: 640,
      h: 360,
      boxes: [
        // centre (150,100) → cx*16 = 3.75 (gx=3), cy*9 = 2.5 (gy=2), cell 35
        makeBox(0, 100, 50, 200, 150),
        // same centre cell → skipped (collision)
        makeBox(1, 120, 60, 180, 140),
        // centre (360,250) → cx*16 = 9 (gx=9, tx=0), cy*9 = 6.25 (gy=6), cell 105
        makeBox(1, 300, 200, 420, 300),
      ],
    });
    const { obj, cls, box } = buildTargets(img);
    expect(obj).toHaveLength(144);
    expect(cls).toHaveLength(144);
    expect(box).toHaveLength(576);

    let positives = 0;
    for (let i = 0; i < 144; i++) positives += obj[i] ?? 0;
    expect(positives).toBe(2);

    expect(obj[35]).toBe(1);
    expect(obj[105]).toBe(1);
    expect(obj[0]).toBe(0);
    expect(obj[34]).toBe(0);
    expect(obj[36]).toBe(0);
    expect(obj[104]).toBe(0);
    expect(obj[106]).toBe(0);
    expect(obj[143]).toBe(0);

    expect(cls[35]).toBe(0); // first box wins, class 0 not 1
    expect(cls[105]).toBe(1);
    expect(cls[0]).toBe(-1);
    expect(cls[34]).toBe(-1);
    expect(cls[143]).toBe(-1);

    // Cell 35: tx=0.75, ty=0.5, tw=100/640=0.15625, th=100/360
    expect(box[35 * 4]).toBeCloseTo(0.75, 12);
    expect(box[35 * 4 + 1]).toBeCloseTo(0.5, 12);
    expect(box[35 * 4 + 2]).toBeCloseTo(100 / 640, 12);
    expect(box[35 * 4 + 3]).toBeCloseTo(100 / 360, 12);

    // Cell 105: tx=0, ty=0.25, tw=120/640=0.1875, th=100/360
    expect(box[105 * 4]).toBe(0);
    expect(box[105 * 4 + 1]).toBeCloseTo(0.25, 12);
    expect(box[105 * 4 + 2]).toBeCloseTo(120 / 640, 12);
    expect(box[105 * 4 + 3]).toBeCloseTo(100 / 360, 12);

    // Empty cells keep zero box targets.
    expect(box[0]).toBe(0);
    expect(box[4 * 0 + 3]).toBe(0);
    expect(box[143 * 4]).toBe(0);
  });

  it('returns empty targets for an image with no boxes', () => {
    const { obj, cls, box } = buildTargets(makeImage('empty'));
    expect(Array.from(obj).every((v) => v === 0)).toBe(true);
    expect(Array.from(cls).every((v) => v === -1)).toBe(true);
    expect(Array.from(box).every((v) => v === 0)).toBe(true);
  });

  it('clamps out-of-range centres to the last cell and clamps tx/ty', () => {
    const img = makeImage('oob', {
      w: 100,
      h: 100,
      boxes: [makeBox(0, 150, 150, 250, 250)], // centre (200,200) → cx=cy=2
    });
    const { obj, cls, box } = buildTargets(img);
    const cell = 8 * 16 + 15; // 143
    expect(obj[cell]).toBe(1);
    expect(cls[cell]).toBe(0);
    expect(box[cell * 4]).toBe(1); // clamp(32-15, 0, 1)
    expect(box[cell * 4 + 1]).toBe(1); // clamp(18-8, 0, 1)
    expect(box[cell * 4 + 2]).toBe(1); // w = 100/100
    expect(box[cell * 4 + 3]).toBe(1); // h = 100/100
  });

  it('clamps degenerate box width/height to 1e-6', () => {
    const img = makeImage('pt', { w: 100, h: 100, boxes: [makeBox(0, 50, 50, 50, 50)] });
    const { obj, cls, box } = buildTargets(img);
    // cx=0.5 → 8, cy=0.5 → 4.5 → cell 4*16+8 = 72
    const cell = 4 * 16 + 8;
    expect(obj[cell]).toBe(1);
    expect(cls[cell]).toBe(0);
    expect(box[cell * 4]).toBe(0);
    expect(box[cell * 4 + 1]).toBeCloseTo(0.5, 12);
    expect(box[cell * 4 + 2]).toBe(1e-6);
    expect(box[cell * 4 + 3]).toBe(1e-6);
  });

  it('clamps negative centres to cell 0', () => {
    const img = makeImage('neg', { w: 100, h: 100, boxes: [makeBox(0, -50, -50, -10, -10)] });
    const { obj, box } = buildTargets(img);
    expect(obj[0]).toBe(1);
    expect(box[0]).toBe(0); // tx clamped to 0
    expect(box[1]).toBe(0); // ty clamped to 0
    expect(box[2]).toBeCloseTo(0.4, 12); // w = 40/100
    expect(box[3]).toBeCloseTo(0.4, 12);
  });

  it('rejects invalid image dimensions and non-finite boxes', () => {
    expect(() => buildTargets(makeImage('bad', { w: 0, h: 100 }))).toThrow(/dimensions/);
    expect(() => buildTargets(makeImage('bad2', { w: 100, h: 0 }))).toThrow(/dimensions/);
    expect(() =>
      buildTargets(makeImage('nan', { w: 100, h: 100, boxes: [makeBox(0, NaN, 0, 10, 10)] })),
    ).toThrow(/non-finite/);
  });
});

describe('encodeWeightsB64 / decodeWeightsB64', () => {
  it('encodes little-endian f64 bytes', () => {
    expect(encodeWeightsB64(new Float64Array([0]))).toBe('AAAAAAAAAAA=');
    expect(encodeWeightsB64(new Float64Array([1]))).toBe('AAAAAAAA8D8=');
    expect(encodeWeightsB64(new Float64Array([1.5]))).toBe('AAAAAAAA+D8=');
    expect(encodeWeightsB64(new Float64Array([-2.25]))).toBe('AAAAAAAAAsA=');

    // Two values concatenated: hand-written LE byte layout of 1.5 then -2.25.
    const bytes = new Uint8Array([0, 0, 0, 0, 0, 0, 248, 63, 0, 0, 0, 0, 0, 0, 2, 192]);
    let binary = '';
    for (const b of bytes) binary += String.fromCharCode(b);
    expect(encodeWeightsB64(new Float64Array([1.5, -2.25]))).toBe(btoa(binary));
  });

  it('encodes subarray views by value, not by whole buffer', () => {
    const base = new Float64Array([9, 1.5, 8]);
    expect(encodeWeightsB64(base.subarray(1, 2))).toBe('AAAAAAAA+D8=');
  });

  it('decodes base64 little-endian f64 bytes', () => {
    const one = decodeWeightsB64('AAAAAAAA8D8=', 1);
    expect(one).toHaveLength(1);
    expect(one[0]).toBe(1);
    const two = decodeWeightsB64(encodeWeightsB64(new Float64Array([1.5, -2.25])), 2);
    expect(two[0]).toBe(1.5);
    expect(two[1]).toBe(-2.25);
  });

  it('roundtrips the real weight-vector size (C=2 → 6263 weights, >32k bytes)', () => {
    const count = 6032 + 33 * (5 + 2); // 6263
    const w = new Float64Array(count);
    for (let i = 0; i < count; i++) w[i] = Math.sin(i * 0.37) * 3 + i * 1e-4 - 0.5;
    const b64 = encodeWeightsB64(w);
    expect(b64.length).toBeGreaterThan(32768);
    const back = decodeWeightsB64(b64, count);
    expect(back).toHaveLength(count);
    for (let i = 0; i < count; i++) {
      if (back[i] !== w[i]) throw new Error(`mismatch at ${i}: ${back[i] ?? NaN} vs ${w[i] ?? NaN}`);
    }
    expect(back).toEqual(w);
  });

  it('tolerates surrounding whitespace', () => {
    const back = decodeWeightsB64('  AAAAAAAA8D8=\n', 1);
    expect(back[0]).toBe(1);
  });

  it('rejects byte-length mismatches and invalid base64', () => {
    expect(() => decodeWeightsB64('AAAAAAAA8D8=', 2)).toThrow(/expected 16/);
    expect(() => decodeWeightsB64('not base64!!', 1)).toThrow(/invalid base64/);
  });
});

// ---- Minimal protobuf reader for ONNX sanity checks --------------------------

interface PbField {
  field: number;
  wire: number;
  num: number;
  data: Uint8Array;
}

function readVarint(buf: Uint8Array, start: number): { value: number; next: number } {
  let value = 0;
  let scale = 1;
  let p = start;
  for (;;) {
    const b = buf[p];
    if (b === undefined) throw new Error('truncated varint');
    p++;
    value += (b & 0x7f) * scale;
    if ((b & 0x80) === 0) break;
    scale *= 128;
  }
  return { value, next: p };
}

function parsePb(buf: Uint8Array): PbField[] {
  const fields: PbField[] = [];
  let p = 0;
  while (p < buf.length) {
    const tag = readVarint(buf, p);
    p = tag.next;
    const field = Math.floor(tag.value / 8);
    const wire = tag.value % 8;
    if (wire === 0) {
      const v = readVarint(buf, p);
      p = v.next;
      fields.push({ field, wire, num: v.value, data: new Uint8Array(0) });
    } else if (wire === 2) {
      const len = readVarint(buf, p);
      p = len.next;
      const end = p + len.value;
      if (end > buf.length) throw new Error('truncated length-delimited field');
      fields.push({ field, wire, num: len.value, data: buf.subarray(p, end) });
      p = end;
    } else {
      throw new Error(`unexpected protobuf wire type ${wire}`);
    }
  }
  return fields;
}

function one(fields: PbField[], field: number, wire: number): PbField {
  const found = fields.find((f) => f.field === field && f.wire === wire);
  if (!found) throw new Error(`missing protobuf field ${field} (wire ${wire})`);
  return found;
}

function pbString(bytes: Uint8Array): string {
  return new TextDecoder().decode(bytes);
}

interface InitInfo {
  dims: number[];
  raw: Uint8Array;
}

function parseValueInfo(bytes: Uint8Array): { name: string; elemType: number; dims: number[] } {
  const vf = parsePb(bytes);
  const name = pbString(one(vf, 1, 2).data);
  const type = parsePb(one(vf, 2, 2).data);
  const tensor = parsePb(one(type, 1, 2).data);
  const elemType = one(tensor, 1, 0).num;
  const shape = parsePb(one(tensor, 2, 2).data);
  const dims = shape
    .filter((f) => f.field === 1 && f.wire === 2)
    .map((f) => one(parsePb(f.data), 1, 0).num);
  return { name, elemType, dims };
}

function attrsOf(node: PbField[]): Map<string, number[]> {
  const attrs = new Map<string, number[]>();
  for (const a of node.filter((f) => f.field === 5 && f.wire === 2)) {
    const af = parsePb(a.data);
    const name = pbString(one(af, 1, 2).data);
    const ints = af.filter((f) => f.field === 8 && f.wire === 0).map((f) => f.num);
    expect(one(af, 20, 0).num).toBe(7); // AttributeType.INTS
    attrs.set(name, ints);
  }
  return attrs;
}

describe('buildDectOnnx', () => {
  const C = 3;
  const nc = 5 + C;
  const weightCount = 6032 + 33 * nc;

  function makeWeights(): Float64Array {
    const w = new Float64Array(weightCount);
    for (let i = 0; i < weightCount; i++) w[i] = Math.fround(((i % 97) - 48) / 100);
    return w;
  }

  it('serialises a valid ModelProto with opset 13, graph shapes, nodes, and weights', () => {
    const weights = makeWeights();
    const bytes = buildDectOnnx(weights, C);
    expect(bytes).toBeInstanceOf(Uint8Array);
    expect(bytes.length).toBeGreaterThan(weightCount * 4);

    const top = parsePb(bytes);
    expect(one(top, 1, 0).num).toBe(8); // ir_version

    const opset = parsePb(one(top, 8, 2).data);
    expect(pbString(one(opset, 1, 2).data)).toBe(''); // domain ""
    expect(one(opset, 2, 0).num).toBe(13); // version

    const graph = parsePb(one(top, 7, 2).data);
    expect(pbString(one(graph, 2, 2).data)).toBe('dect-nano');

    // Graph input/output.
    const input = parseValueInfo(one(graph, 11, 2).data);
    expect(input).toEqual({ name: ONNX_INPUT, elemType: 1, dims: [1, 3, 72, 128] });
    const output = parseValueInfo(one(graph, 12, 2).data);
    expect(output).toEqual({ name: ONNX_OUTPUT, elemType: 1, dims: [1, nc, 9, 16] });

    // Nodes: Conv+Relu ×3 then 1×1 head Conv.
    const nodeFields = graph.filter((f) => f.field === 1 && f.wire === 2);
    expect(nodeFields).toHaveLength(7);
    const nodes = nodeFields.map((f) => parsePb(f.data));
    const opTypes = nodes.map((n) => pbString(one(n, 4, 2).data));
    expect(opTypes).toEqual(['Conv', 'Relu', 'Conv', 'Relu', 'Conv', 'Relu', 'Conv']);
    const nodeInputs = nodes.map((n) =>
      n.filter((f) => f.field === 1).map((f) => pbString(f.data)),
    );
    const nodeOutputs = nodes.map((n) =>
      n.filter((f) => f.field === 2).map((f) => pbString(f.data)),
    );
    expect(nodeInputs[0]).toEqual([ONNX_INPUT, 'conv1.weight', 'conv1.bias']);
    expect(nodeOutputs[0]).toEqual(['conv1_out']);
    expect(nodeInputs[1]).toEqual(['conv1_out']);
    expect(nodeOutputs[1]).toEqual(['relu1_out']);
    expect(nodeInputs[2]).toEqual(['relu1_out', 'conv2.weight', 'conv2.bias']);
    expect(nodeInputs[4]).toEqual(['relu2_out', 'conv3.weight', 'conv3.bias']);
    expect(nodeInputs[6]).toEqual(['relu3_out', 'head.weight', 'head.bias']);
    expect(nodeOutputs[6]).toEqual([ONNX_OUTPUT]);

    // Conv attributes: kernel_shape / strides / pads.
    const conv1Attrs = attrsOf(nodes[0] ?? []);
    expect(conv1Attrs.get('kernel_shape')).toEqual([3, 3]);
    expect(conv1Attrs.get('strides')).toEqual([2, 2]);
    expect(conv1Attrs.get('pads')).toEqual([1, 1, 1, 1]);
    const conv2Attrs = attrsOf(nodes[2] ?? []);
    expect(conv2Attrs.get('kernel_shape')).toEqual([3, 3]);
    expect(conv2Attrs.get('strides')).toEqual([2, 2]);
    expect(conv2Attrs.get('pads')).toEqual([1, 1, 1, 1]);
    const conv3Attrs = attrsOf(nodes[4] ?? []);
    expect(conv3Attrs.get('kernel_shape')).toEqual([3, 3]);
    expect(conv3Attrs.get('strides')).toEqual([2, 2]);
    expect(conv3Attrs.get('pads')).toEqual([1, 1, 1, 1]);
    const headAttrs = attrsOf(nodes[6] ?? []);
    expect(headAttrs.get('kernel_shape')).toEqual([1, 1]);
    expect(headAttrs.get('strides')).toEqual([1, 1]);
    expect(headAttrs.get('pads')).toEqual([0, 0, 0, 0]);

    // Initializers: 8 tensors, FLOAT data_type, raw_data little-endian float32.
    const initFields = graph.filter((f) => f.field === 5 && f.wire === 2);
    expect(initFields).toHaveLength(8);
    const inits = new Map<string, InitInfo>();
    for (const f of initFields) {
      const tf = parsePb(f.data);
      const dims = tf.filter((x) => x.field === 1 && x.wire === 0).map((x) => x.num);
      expect(one(tf, 2, 0).num).toBe(1); // TensorProto.DataType.FLOAT
      const name = pbString(one(tf, 8, 2).data);
      const raw = one(tf, 9, 2).data;
      inits.set(name, { dims, raw });
    }
    expect(inits.get('conv1.weight')?.dims).toEqual([8, 3, 3, 3]);
    expect(inits.get('conv1.bias')?.dims).toEqual([8]);
    expect(inits.get('conv2.weight')?.dims).toEqual([16, 8, 3, 3]);
    expect(inits.get('conv2.bias')?.dims).toEqual([16]);
    expect(inits.get('conv3.weight')?.dims).toEqual([32, 16, 3, 3]);
    expect(inits.get('conv3.bias')?.dims).toEqual([32]);
    expect(inits.get('head.weight')?.dims).toEqual([nc, 32, 1, 1]);
    expect(inits.get('head.bias')?.dims).toEqual([nc]);

    let expectedBytes = 0;
    for (const info of inits.values()) {
      const elems = info.dims.reduce((a, b) => a * b, 1);
      expect(info.raw.byteLength).toBe(elems * 4);
      expectedBytes += info.raw.byteLength;
    }

    // Weight values: flat f64 order → f32 little-endian raw_data.
    const rawW1 = inits.get('conv1.weight')?.raw;
    if (!rawW1) throw new Error('missing conv1.weight');
    const dvW1 = new DataView(rawW1.buffer, rawW1.byteOffset, rawW1.byteLength);
    expect(dvW1.getFloat32(0, true)).toBe(Math.fround(weights[0] ?? 0));
    expect(dvW1.getFloat32(7 * 4, true)).toBe(Math.fround(weights[7] ?? 0));
    expect(dvW1.getFloat32(215 * 4, true)).toBe(Math.fround(weights[215] ?? 0));

    const rawHeadBias = inits.get('head.bias')?.raw;
    if (!rawHeadBias) throw new Error('missing head.bias');
    const dvHeadBias = new DataView(rawHeadBias.buffer, rawHeadBias.byteOffset, rawHeadBias.byteLength);
    const headBiasOff = 6032 + 32 * nc;
    expect(dvHeadBias.getFloat32(0, true)).toBe(Math.fround(weights[headBiasOff] ?? 0));
    expect(dvHeadBias.getFloat32((nc - 1) * 4, true)).toBe(
      Math.fround(weights[headBiasOff + nc - 1] ?? 0),
    );

    // Total raw weight bytes account for every initializer element.
    expect(expectedBytes).toBe(6032 * 4 + 33 * nc * 4);
  });

  it('rejects mismatched weight lengths and invalid class counts', () => {
    expect(() => buildDectOnnx(new Float64Array(10), C)).toThrow(/expected/);
    expect(() => buildDectOnnx(new Float64Array(weightCount), 0)).toThrow(/invalid nClasses/);
    expect(() => buildDectOnnx(new Float64Array(weightCount), 2.5)).toThrow(/invalid nClasses/);
  });

  it('supports C=1 and C=2 layouts', () => {
    for (const c of [1, 2]) {
      const w = new Float64Array(6032 + 33 * (5 + c));
      const bytes = buildDectOnnx(w, c);
      const graph = parsePb(one(parsePb(bytes), 7, 2).data);
      const out = parseValueInfo(one(graph, 12, 2).data);
      expect(out.dims).toEqual([1, 5 + c, 9, 16]);
      const inits = graph.filter((f) => f.field === 5).map((f) => parsePb(f.data));
      const head = inits.find((tf) => pbString(one(tf, 8, 2).data) === 'head.weight');
      if (!head) throw new Error('missing head.weight');
      const dims = head.filter((x) => x.field === 1 && x.wire === 0).map((x) => x.num);
      expect(dims).toEqual([5 + c, 32, 1, 1]);
    }
  });
});
