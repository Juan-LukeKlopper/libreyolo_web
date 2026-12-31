export const ONNX_INPUT = 'images';
export const ONNX_OUTPUT = 'out';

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

function valueInfo(name: string, dims: number[]): Uint8Array {
  const w = new ProtoWriter();
  w.string(1, name);
  w.message(2, (type) => {
    // TypeProto.tensor_type
    type.message(1, (tensor) => {
      tensor.uint(1, 1); // elem_type FLOAT
      tensor.message(2, (shape) => {
        for (const d of dims) {
          shape.message(1, (dim) => {
            dim.uint(1, d); // dim_value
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

/**
 * Build a valid ONNX ModelProto (ir_version 8, opset 13) for dect-nano.
 * Graph: images[1,3,72,128] → Conv(3→8,k3,s2,p1)+Relu → Conv(8→16)+Relu
 *        → Conv(16→32)+Relu → Conv(32→5+C,k1) → out[1,5+C,9,16].
 */
export function buildDectOnnx(weights: Float64Array, nClasses: number): Uint8Array {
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
  return model.finish();
}
