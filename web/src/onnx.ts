export const ONNX_INPUT = 'images';
export const ONNX_OUTPUT = 'out';
export const HEAD_ONNX_INPUT = 'features';
export const HEAD_ONNX_LOGITS = 'logits';
export const HEAD_ONNX_PROBS = 'probs';
export const HEAD_ONNX_FEAT = 8 * 8 * 3; // 192

// dect-nano weight layout (flat f64, exact order / shapes per CONTRACT §1):
//   W1 [8][3][3][3]   216     b1 [8]        8
//   W2 [16][8][3][3] 1152     b2 [16]      16
//   W3 [32][16][3][3] 4608    b3 [32]      32
//   Wh [5+C][32]    32*(5+C)  bh [5+C]   5+C
const W1_OFF = 0;
const W1_COUNT = 8 * 3 * 3 * 3; // 216
const B1_OFF = W1_OFF + W1_COUNT; // 216
const B1_COUNT = 8;
const W2_OFF = B1_OFF + B1_COUNT; // 224
const W2_COUNT = 16 * 8 * 3 * 3; // 1152
const B2_OFF = W2_OFF + W2_COUNT; // 1376
const B2_COUNT = 16;
const W3_OFF = B2_OFF + B2_COUNT; // 1392
const W3_COUNT = 32 * 16 * 3 * 3; // 4608
const B3_OFF = W3_OFF + W3_COUNT; // 6000
const B3_COUNT = 32;
const HEAD_OFF = B3_OFF + B3_COUNT; // 6032

const textEncoder = new TextEncoder();

/** Minimal protobuf writer (varint / length-delimited fields only). */
class ProtoWriter {
  private readonly out: number[] = [];

  private push(byte: number): void {
    this.out.push(byte & 0xff);
  }

  varint(value: number): void {
    if (!Number.isSafeInteger(value) || value < 0) {
      throw new Error(`protobuf: unsupported varint value ${value}`);
    }
    let v = value;
    while (v >= 0x80) {
      this.push((v % 128) | 0x80);
      v = Math.floor(v / 128);
    }
    this.push(v);
  }

  tag(field: number, wire: number): void {
    this.varint(field * 8 + wire);
  }

  uint(field: number, value: number): void {
    this.tag(field, 0);
    this.varint(value);
  }

  bytes(field: number, data: Uint8Array): void {
    this.tag(field, 2);
    this.varint(data.length);
    for (let i = 0; i < data.length; i++) this.out.push(data[i] ?? 0);
  }

  string(field: number, value: string): void {
    this.bytes(field, textEncoder.encode(value));
  }

  message(field: number, build: (w: ProtoWriter) => void): void {
    const sub = new ProtoWriter();
    build(sub);
    this.bytes(field, sub.finish());
  }

  finish(): Uint8Array {
    return Uint8Array.from(this.out);
  }
}

function float32Slice(weights: Float64Array, start: number, count: number): Float32Array {
  const out = new Float32Array(count);
  for (let i = 0; i < count; i++) out[i] = weights[start + i] ?? 0;
  return out;
}

function tensorProto(name: string, dims: number[], data: Float32Array): Uint8Array {
  const w = new ProtoWriter();
  for (const d of dims) w.uint(1, d);
  w.uint(2, 1); // TensorProto.DataType.FLOAT
  w.string(8, name);

  // raw_data: little-endian float32 bytes.
  const raw = new Uint8Array(data.length * 4);
  const dv = new DataView(raw.buffer);
  for (let i = 0; i < data.length; i++) dv.setFloat32(i * 4, data[i] ?? 0, true);
  w.bytes(9, raw);
  return w.finish();
}

type Dim = number | string;

function valueInfo(name: string, dims: Dim[]): Uint8Array {
  const w = new ProtoWriter();
  w.string(1, name);
  w.message(2, (type) => {
    // TypeProto.tensor_type
    type.message(1, (tensor) => {
      tensor.uint(1, 1); // elem_type FLOAT
      tensor.message(2, (shape) => {
        for (const d of dims) {
          shape.message(1, (dim) => {
            if (typeof d === 'number') dim.uint(1, d); // dim_value
            else dim.string(2, d); // dim_param (symbolic)
          });
        }
      });
    });
  });
  return w.finish();
}

function intAttr(name: string, values: number[]): Uint8Array {
  const w = new ProtoWriter();
  w.string(1, name);
  for (const v of values) w.uint(8, v); // AttributeProto.ints
  w.uint(20, 7); // AttributeProto.AttributeType.INTS
  return w.finish();
}

function intScalarAttr(name: string, value: number): Uint8Array {
  const w = new ProtoWriter();
  w.string(1, name);
  w.uint(3, value); // AttributeProto.i
  w.uint(20, 2); // AttributeProto.AttributeType.INT
  return w.finish();
}

function addMetaProps(model: ProtoWriter, props: Record<string, string>): void {
  for (const [key, value] of Object.entries(props)) {
    model.message(14, (entry) => {
      // StringStringEntryProto { key: 1, value: 2 }
      entry.string(1, key);
      entry.string(2, value);
    });
  }
}

interface ConvSpec {
  name: string;
  input: string;
  weight: string;
  bias: string;
  output: string;
  kernel: number;
  stride: number;
  pads: number[];
}

function convNode(spec: ConvSpec): Uint8Array {
  const w = new ProtoWriter();
  w.string(1, spec.input);
  w.string(1, spec.weight);
  w.string(1, spec.bias);
  w.string(2, spec.output);
  w.string(3, spec.name);
  w.string(4, 'Conv');
  w.bytes(5, intAttr('kernel_shape', [spec.kernel, spec.kernel]));
  w.bytes(5, intAttr('strides', [spec.stride, spec.stride]));
  w.bytes(5, intAttr('pads', spec.pads));
  return w.finish();
}

function reluNode(name: string, input: string, output: string): Uint8Array {
  const w = new ProtoWriter();
  w.string(1, input);
  w.string(2, output);
  w.string(3, name);
  w.string(4, 'Relu');
  return w.finish();
}

function binaryNode(
  opType: string,
  name: string,
  inputA: string,
  inputB: string,
  output: string,
): Uint8Array {
  const w = new ProtoWriter();
  w.string(1, inputA);
  w.string(1, inputB);
  w.string(2, output);
  w.string(3, name);
  w.string(4, opType);
  return w.finish();
}

function softmaxNode(
  name: string,
  input: string,
  output: string,
  axis: number,
): Uint8Array {
  const w = new ProtoWriter();
  w.string(1, input);
  w.string(2, output);
  w.string(3, name);
  w.string(4, 'Softmax');
  w.bytes(5, intScalarAttr('axis', axis));
  return w.finish();
}

export interface OnnxExportMeta {
  classes?: string[];
  runId?: string;
  created?: string;
}

function onnxMetaProps(kind: string, meta?: OnnxExportMeta): Record<string, string> {
  const props: Record<string, string> = { 'dect.kind': kind };
  if (meta?.classes) props['dect.classes'] = JSON.stringify(meta.classes);
  if (meta?.runId) props['dect.run_id'] = meta.runId;
  if (meta?.created) props['dect.created'] = meta.created;
  return props;
}

/**
 * Build a valid ONNX ModelProto (ir_version 8, opset 13) for dect-nano.
 * Graph: images[1,3,72,128] → Conv(3→8,k3,s2,p1)+Relu → Conv(8→16)+Relu
 *        → Conv(16→32)+Relu → Conv(32→5+C,k1) → out[1,5+C,9,16].
 */
export function buildDectOnnx(
  weights: Float64Array,
  nClasses: number,
  meta?: OnnxExportMeta,
): Uint8Array {
  if (!Number.isInteger(nClasses) || nClasses < 1) {
    throw new Error(`buildDectOnnx: invalid nClasses ${nClasses}`);
  }
  const nc = 5 + nClasses;
  const expected = HEAD_OFF + 33 * nc; // 6032 + 33*(5+C)
  if (weights.length !== expected) {
    throw new Error(
      `buildDectOnnx: expected ${expected} weights for ${nClasses} classes, got ${weights.length}`,
    );
  }

  const w1 = float32Slice(weights, W1_OFF, W1_COUNT);
  const b1 = float32Slice(weights, B1_OFF, B1_COUNT);
  const w2 = float32Slice(weights, W2_OFF, W2_COUNT);
  const b2 = float32Slice(weights, B2_OFF, B2_COUNT);
  const w3 = float32Slice(weights, W3_OFF, W3_COUNT);
  const b3 = float32Slice(weights, B3_OFF, B3_COUNT);
  const wh = float32Slice(weights, HEAD_OFF, 32 * nc);
  const bh = float32Slice(weights, HEAD_OFF + 32 * nc, nc);

  const initializers: Uint8Array[] = [
    tensorProto('conv1.weight', [8, 3, 3, 3], w1),
    tensorProto('conv1.bias', [8], b1),
    tensorProto('conv2.weight', [16, 8, 3, 3], w2),
    tensorProto('conv2.bias', [16], b2),
    tensorProto('conv3.weight', [32, 16, 3, 3], w3),
    tensorProto('conv3.bias', [32], b3),
    tensorProto('head.weight', [nc, 32, 1, 1], wh),
    tensorProto('head.bias', [nc], bh),
  ];

  const p1 = [1, 1, 1, 1];
  const p0 = [0, 0, 0, 0];
  const nodes: Uint8Array[] = [
    convNode({
      name: 'conv1',
      input: ONNX_INPUT,
      weight: 'conv1.weight',
      bias: 'conv1.bias',
      output: 'conv1_out',
      kernel: 3,
      stride: 2,
      pads: p1,
    }),
    reluNode('relu1', 'conv1_out', 'relu1_out'),
    convNode({
      name: 'conv2',
      input: 'relu1_out',
      weight: 'conv2.weight',
      bias: 'conv2.bias',
      output: 'conv2_out',
      kernel: 3,
      stride: 2,
      pads: p1,
    }),
    reluNode('relu2', 'conv2_out', 'relu2_out'),
    convNode({
      name: 'conv3',
      input: 'relu2_out',
      weight: 'conv3.weight',
      bias: 'conv3.bias',
      output: 'conv3_out',
      kernel: 3,
      stride: 2,
      pads: p1,
    }),
    reluNode('relu3', 'conv3_out', 'relu3_out'),
    convNode({
      name: 'head',
      input: 'relu3_out',
      weight: 'head.weight',
      bias: 'head.bias',
      output: ONNX_OUTPUT,
      kernel: 1,
      stride: 1,
      pads: p0,
    }),
  ];

  const graph = new ProtoWriter();
  for (const node of nodes) graph.bytes(1, node);
  graph.string(2, 'dect-nano');
  for (const init of initializers) graph.bytes(5, init);
  graph.bytes(11, valueInfo(ONNX_INPUT, [1, 3, 72, 128]));
  graph.bytes(12, valueInfo(ONNX_OUTPUT, [1, nc, 9, 16]));

  const model = new ProtoWriter();
  model.uint(1, 8); // ir_version
  model.string(2, 'dect'); // producer_name
  model.string(3, '1.0'); // producer_version
  model.message(8, (opset) => {
    // OperatorSetIdProto { domain: "", version: 13 }
    opset.string(1, '');
    opset.uint(2, 13);
  });
  model.bytes(7, graph.finish());
  addMetaProps(model, onnxMetaProps('dect-nano', meta));
  return model.finish();
}

/**
 * Build an ONNX ModelProto (ir_version 8, opset 13) for the SSDLite head.
 * The head is a softmax linear classifier over 8×8 RGB patch features
 * (192 floats in 0..1): features[N,192] → MatMul → Add → logits[N,C+1]
 * → Softmax(axis=1) → probs[N,C+1]. Row C is the background class.
 * It does not include SSDLite's proposal backbone: boxes must come from
 * SSDLite (or another proposal source) and be featurized with the same
 * patch sampler described in the export README.
 */
export function buildHeadOnnx(
  weights: Float64Array,
  nClasses: number,
  meta?: OnnxExportMeta,
): Uint8Array {
  if (!Number.isInteger(nClasses) || nClasses < 1) {
    throw new Error(`buildHeadOnnx: invalid nClasses ${nClasses}`);
  }
  const nOut = nClasses + 1;
  const stride = HEAD_ONNX_FEAT + 1;
  const expected = nOut * stride;
  if (weights.length !== expected) {
    throw new Error(
      `buildHeadOnnx: expected ${expected} weights for ${nClasses} classes, got ${weights.length}`,
    );
  }

  const weightT = new Float32Array(HEAD_ONNX_FEAT * nOut);
  const bias = new Float32Array(nOut);
  for (let o = 0; o < nOut; o++) {
    const row = o * stride;
    bias[o] = weights[row + HEAD_ONNX_FEAT] ?? 0;
    for (let i = 0; i < HEAD_ONNX_FEAT; i++) {
      weightT[i * nOut + o] = weights[row + i] ?? 0;
    }
  }

  const initializers: Uint8Array[] = [
    tensorProto('classifier.weight', [HEAD_ONNX_FEAT, nOut], weightT),
    tensorProto('classifier.bias', [nOut], bias),
  ];

  const nodes: Uint8Array[] = [
    binaryNode('MatMul', 'classifier_matmul', HEAD_ONNX_INPUT, 'classifier.weight', 'matmul_out'),
    binaryNode('Add', 'classifier_add', 'matmul_out', 'classifier.bias', HEAD_ONNX_LOGITS),
    softmaxNode('classifier_softmax', HEAD_ONNX_LOGITS, HEAD_ONNX_PROBS, 1),
  ];

  const graph = new ProtoWriter();
  for (const node of nodes) graph.bytes(1, node);
  graph.string(2, 'ssdlite-head');
  for (const init of initializers) graph.bytes(5, init);
  graph.bytes(11, valueInfo(HEAD_ONNX_INPUT, ['N', HEAD_ONNX_FEAT]));
  graph.bytes(12, valueInfo(HEAD_ONNX_LOGITS, ['N', nOut]));
  graph.bytes(12, valueInfo(HEAD_ONNX_PROBS, ['N', nOut]));

  const model = new ProtoWriter();
  model.uint(1, 8); // ir_version
  model.string(2, 'dect'); // producer_name
  model.string(3, '1.0'); // producer_version
  model.message(8, (opset) => {
    opset.string(1, '');
    opset.uint(2, 13);
  });
  model.bytes(7, graph.finish());
  addMetaProps(model, onnxMetaProps('ssdlite-head', meta));
  return model.finish();
}
