# dect: build contract (rev 2)

Everyone codes against this. Product and visual docs: `PRODUCT.md`, `DESIGN.md`.

Hard rules:
- **No Python outside `python_ref/`.** Server = Node, UI = TypeScript/Vite, trainer = Rust→WASM.
- Repository layout: the app lives in `web/` (built to `web/dist`), runtime state in `web/state/`.
- The web UI must work at `/` and under a `/dect` path prefix: every URL the client
  builds comes from `BASE = location.pathname.endsWith('/') ? location.pathname : location.pathname + '/'`.
- No CDN. No network at runtime.

## 1. Custom model "dect-nano": math spec (Rust kernel + numpy reference + TS)

### Numerics / tolerance

The kernel's **external** ABI and weight vector stay f64 in the canonical layout
below; **internally** it computes in f32 with NHWC activations and f32x4 SIMD
(`wasm simd128`, built with `-C target-feature=+simd128`). The same forward
pass also serves custom detection (`custom.ts` runs it directly instead of
building an ONNX graph). Parity tolerances are therefore float32-scale, not
bit-exact: the numpy f64 reference vs WASM must agree within
`max |Δloss| <= 1e-4`, `max |Δweights| <= 1e-4` (observed ~1e-7 / ~2e-6 after
6 pipeline steps), and forward logits within `~1e-4` relative. Trained-model
quality is unchanged: on the bundled `field-marks` dataset (30 epochs, batch 8,
lr 1e-3, seed 0) the final loss matches the old f64 kernel to <1e-6 and holdout
detections are identical (confidence/box deltas ~1e-6 pixels/score).

### Shapes / constants
- Input image: 128 (W) × 72 (H) RGB, layout **CHW f64**: `img[(c*72 + y)*128 + x]`, value `rgb/255`.
- conv1 3→8 k3 s2 p1 → 64×36 · ReLU
- conv2 8→16 k3 s2 p1 → 32×18 · ReLU
- conv3 16→32 k3 s2 p1 → 16×9 · ReLU
- head 1×1: 32 → `NC = 5 + C` → output `[NC, 9, 16]`, layout `out[(oc*9 + y)*16 + x]`
  channels: `0 = obj_logit, 1..4 = tx,ty,tw,th (logits), 5..5+C-1 = class logits`.
- `C` = n_classes (support 1..64).

### Weight vector (flat f64, exact order)
```
W1   [8][3][3][3]   216
b1   [8]             8
W2   [16][8][3][3] 1152
b2   [16]           16
W3   [32][16][3][3] 4608
b3   [32]           32
Wh   [5+C][32]     32*(5+C)
bh   [5+C]          5+C
```
`weight_count(C) = 6032 + 33*(5+C)` (C=2 → 6263).
Index W[oc][ic][ky][kx] = `(((oc*Cin + ic)*3 + ky)*3 + kx)`. Wh[oc][ic] = `oc*32 + ic`.

### PRNG (xorshift32): identical everywhere
```
state = u32(seed); if state == 0: state = 0x1F123BB5
next(): x = state; x ^= (x << 13) & 0xffffffff; x ^= x >> 17; x ^= (x << 5) & 0xffffffff; state = x; return x
u() = next() / 4294967296.0
```

### Init (after `init(seed, C)`)
Layers in order: conv1, conv2, conv3, head.
- `fan_in = Cin*k*k`, `fan_out = Cout*k*k`, `limit = sqrt(6/(fan_in+fan_out))` (head k=1).
- draw all weights in `[oc][ic][ky][kx]` order: `w = (2*u() - 1) * limit`; biases = 0 (no RNG draw).
- Adam state zeroed, `t = 0`.

### Forward
`conv`: for oc, y in 0..Hout, x in 0..Wout:
`acc = b[oc] + Σ_{ic,ky,kx} in[ic][2y-1+ky][2x-1+kx] * W[oc][ic][ky][kx]` (OOB input = 0, zero padding);
`out[oc][y][x] = max(0, acc)` (ReLU after conv1..conv3). Head: `acc = bh[oc] + Σ_ic h[ic][y][x]*Wh[oc][ic]`, no ReLU.

### Targets (per image; computed in TS / reference, passed to kernel)
Grid W=16, H=9. Boxes normalized: `cx=(x1+x2)/2/W`, `cy=(y1+y2)/2/H`, `w=(x2-x1)/W`, `h=(y2-y1)/H`.
For each box in annotation order: `gx=clamp(floor(cx*16),0,15)`, `gy=clamp(floor(cy*9),0,8)`, cell `c=gy*16+gx`.
If `obj[c]==1` already → skip. Else: `obj[c]=1`; `cls[c]=class`; `box[4c..4c+3] = [clamp(cx*16-gx,0,1), clamp(cy*9-gy,0,1), clamp(w,1e-6,1), clamp(h,1e-6,1)]`.
Flattened: `obj[144] f64`, `cls[144] i32` (−1 = no object), `box[576] f64`.

### Loss / gradients (batch of N images; P = total positive cells in batch)
- Objectness (all N×144 cells): `bce = max(o,0) - o*t + ln(1 + exp(-|o|))`, `L_obj = Σ bce / (N*144)`,
  `dL/do = (σ(o) - t) / (N*144)`.
- Class (positive cells only, if P>0): `softmax(class logits)`, `CE = -ln(p[target])`,
  `L_cls = Σ CE / P`, `dL/dz_i = (softmax_i - [i==target]) / P`.
- Box (positive cells, if P>0): `s_k = σ(r_k)`, `L_box = 5 * Σ_{pos,k=0..3} |s_k - t_k| / P`,
  `dL/dr_k = (5/P) * sign(s_k - t_k) * s_k*(1 - s_k)`.
- `L = L_obj + L_cls + L_box`.

### Adam (per parameter)
`m = 0.9m + 0.1g`, `v = 0.999v + 0.001g²`; `t += 1` per `train_step` call (global, not per param);
`mhat = m/(1-0.9^t)`, `vhat = v/(1-0.999^t)`; `p -= lr * mhat / (sqrt(vhat) + 1e-8)`. No decay.

### Shuffle (dataset order; identical TS + numpy)
Separate RNG: `state = u32(seed) ^ 0xA5A5A5A5; if state == 0: state = 0x1F123BB5`, same xorshift32.
Stream continues across epochs. Each epoch: `arr=[0..n-1]`; for `i=n-1..1`: `j = next() % (i+1)`; swap(arr[i], arr[j]).
Batches of `batch` in `arr` order (last partial allowed; N = actual batch size).

### Split
Sort dataset images by `id` (string compare); `i % 5 == 0` → val, else train.

### Resize (bilinear, pixel-centre; identical TS + numpy)
Output (x,y) in 0..Wout-1 / 0..Hout-1 (Wout=128, Hout=72):
`fx = (x+0.5)*Win/Wout - 0.5`, `fy = (y+0.5)*Hin/Hout - 0.5`; clamp fx to `[0, Win-1]`, fy to `[0, Hin-1]`;
`x0=floor(fx)`, `x1=min(x0+1,Win-1)`, `dx=fx-x0` (same y0,y1,dy);
`v = (1-dy)*((1-dx)*p(y0,x0) + dx*p(y0,x1)) + dy*((1-dx)*p(y1,x0) + dx*p(y1,x1))`;
store `v/255` into CHW f64.
`resize_bilinear(rgb_u8, Win, Hin) -> Float64Array(3*72*128)`.

### Decode / postprocess (TS)
For every cell gy 0..8, gx 0..15: `score = σ(obj_logit)`; skip if `< conf`.
`cls = argmax(class logits)`; `cx=(gx+σ(tx))/16`, `cy=(gy+σ(ty))/9`, `w=σ(tw)`, `h=σ(th)`;
box normalized `[cx-w/2, cy-h/2, cx+w/2, cy+h/2]` clamped 0..1 → pixels `* W, * H` → `Detection`.
NMS per class: sort by conf desc, IoU ≤ 0.5, max 50.

### Rust exports (`wasm/src/lib.rs`, cdylib, no deps, raw C ABI)
```rust
pub extern "C" fn alloc(bytes: usize) -> *mut u8
pub extern "C" fn dealloc(ptr: *mut u8, bytes: usize)
pub extern "C" fn weight_count(n_classes: usize) -> usize
pub extern "C" fn init(seed: u32, n_classes: usize)       // sets n_classes, weights, zeroes adam, t=0
pub extern "C" fn get_weights(ptr: *mut f64)
pub extern "C" fn set_weights(ptr: *const f64)            // copies weight_count(n_classes) f64s
pub extern "C" fn forward(img: *const f64, out: *mut f64) // img 3*72*128 -> out NC*144
pub extern "C" fn train_step(imgs: *const f64, objs: *const f64, cls: *const i32, box: *const f64, batch_n: usize, lr: f64) -> f64
pub extern "C" fn eval_loss(imgs: *const f64, objs: *const f64, cls: *const i32, box: *const f64, batch_n: usize) -> f64
pub extern "C" fn grad_accum(imgs: *const f64, objs: *const f64, cls: *const i32, box: *const f64, batch_n: usize, denom_obj: f64, p_f: f64) -> f64
pub extern "C" fn get_grads(ptr: *mut f64)
pub extern "C" fn apply_grads(grads: *const f64, lr: f64)
```
`imgs` = contiguous `batch_n * 3*72*128`; `objs` = `batch_n*144`; `cls` = `batch_n*144`; `box` = `batch_n*576`.
`eval_loss` = same loss formula with N=batch_n, P=positives across batch, no grads.
`grad_accum` computes loss + canonical f64 gradients for a whole or partial batch
using caller-supplied denominators (`denom_obj = N*144`, `p_f = P` of the full
batch) without updating weights; `get_grads` reads them back; `apply_grads`
does one Adam update and increments `t`. `train_step == grad_accum + apply_grads`.
Build to `web/public/dect_wasm.wasm` via `scripts/build_wasm.sh`
(`cargo build --release --target wasm32-unknown-unknown` with
`RUSTFLAGS="-C target-feature=+simd128"`, copy cdylib `.wasm`).

### Training threads (SharedArrayBuffer)

When COOP/COEP + `SharedArrayBuffer` + `Worker` are available, `train.ts` splits
each batch across `min(3, hardwareConcurrency-1)` workers plus the main thread
(`trainPool.ts` + `train-worker.ts`). Each worker owns its own wasm instance;
weights live in a shared f64 region, each worker writes its partial canonical
gradients into its own shared slot, and the main thread sums the slots (worker
order, deterministic) and performs the single Adam update. Falls back to the
single-thread `train_step` path otherwise.

## 2. Node server `web/server.js` (zero deps, ESM, Node ≥ 20)

Adapted from the onnx-wasm-perf-demo server (MIME map, traversal guard, COOP/COEP/CORP
headers, cache-control). Add:
- env: `PORT`/argv[2] default 8765; `ROOT` default `web/dist` (relative to server.js);
  `STATE_DIR` default `web/state`; `SAMPLES_DIR` default `../samples` (one subdirectory per sample group).
- `GET /api/state` →
```json
{"classes":["spin","balance"],
 "images":[{"id":"ab12cd34","name":"x.png","file":"images/ab12cd34.png","w":1280,"h":720,
            "boxes":[{"cls":0,"x1":10,"y1":20,"x2":100,"y2":60}]}],
 "model": {"classes":["spin"],"n_classes":1,"epochs":30,"seed":0,"lr":0.001,"batch":8,
           "weight_count":6230,"created":"...","loss":[..],"val_loss":[..]} | null}
```
- `PUT /api/dataset` body `{classes, images}` (same shapes) → validate ids `[a-z0-9]{4,}`,
  numeric boxes, images exist on disk → write `STATE_DIR/dataset.json` atomically → `{"ok":true}`.
- `POST /api/images?name=&w=&h=` raw image bytes (Content-Type image/png|jpeg|webp) → save
  `STATE_DIR/images/<id>.<ext>` → returns image entry (boxes:[]). Limit 30 MB.
- `POST /api/images/from-sample` body `{name}` → copy `SAMPLES_DIR/<group>/<name>` into
  state images → returns entry (w/h from a tiny PNG/JPEG dimension parse in JS, or accept
  `w,h` in the request body).
- `GET /api/samples` → `{"items":[{"name":"x.jpg","group":"photos","url":"files/samples/photos/x.jpg"}]}`
  (the `datasets/` folder is reserved for bundled sample datasets and is not listed here).
- `GET /api/datasets` → bundled sample datasets in `SAMPLES_DIR/datasets/<id>/dataset.json`:
  `{"items":[{"id":"field-marks","title":"…","description":"…","classes":["cone","ball","crate"],"images":16,"holdout":["holdout-1.png","holdout-2.png"]}]}`.
- `POST /api/dataset/load-sample` body `{name}` → read `SAMPLES_DIR/datasets/<name>/dataset.json`
  (`{classes, images:[{name,file,w,h,boxes}], holdout}`), merge its classes into the state
  (existing names keep their index) and copy any image whose name is not already in the
  dataset into `STATE_DIR/images/<id>.<ext>` with its ground-truth boxes → saves
  `dataset.json` → `{"classes","images","added","skipped","holdout":[{"name","url"}]}`.
- static: `files/datasets/<name>/<file>` → `SAMPLES_DIR/datasets/<name>/<file>` (holdout images).
- `GET /api/model` → full model.json (with `weights_b64`, standard base64 of LE f64 bytes).
- `POST /api/model` body = full model.json → validate `Buffer.from(weights_b64,'base64').length == weight_count*8` → write `STATE_DIR/model.json` → `{"ok":true}`.
  Optional `kind`: `"dect-nano"` (default) with `weight_count = 6032 + 33·(5+C)`, or
  `"ssdlite-head"` with `weight_count = (C+1)·193` (8×8 RGB patch descriptor + bias per row, one
  row per class plus background). `run_id` may link a model to a run record.
- `DELETE /api/model` → delete model.json → `{"ok":true}`.
- `GET /api/runs` → `{"items":[RunRecord…]}` from `STATE_DIR/runs.json` (empty array when absent).
- `PUT /api/runs` body `{items:[RunRecord…]}` (≤50, each `{id, kind, created, classes, epochs, lr,
  batch, seed, loss, val_loss, best_epoch, best_metric, best_value, model}` where `model` passes
  `validateModel`) → write `STATE_DIR/runs.json` atomically → `{"ok":true}`.
- static: `files/state/<rel>` → STATE_DIR, `files/samples/<group>/<file>` → SAMPLES_DIR,
  everything else → ROOT (as demo). Unknown `/api/*` → 404 JSON. Errors: `{detail}` JSON.
- Headers on every response incl. API: COOP `same-origin`, COEP `require-corp`, CORP `same-origin`.
- `server.js` injects `<meta name="dect-server" content="1"><script>window.__DECT_SERVER__=true;</script>`
  before `</head>` in the served HTML. A static build (no `server.js`) does not carry the flag;
  the client then uses its IndexedDB storage backend (`api.ts`) instead of `/api/*`, and reads
  `samples/photos.json`, `sample-datasets/index.json` and `sample-datasets/<id>/*` from
  `web/public/`.

`STATE_DIR` layout: `images/`, `dataset.json` (`{classes, images}`), `model.json`, `runs.json`
(`{items: RunRecord[]}`).

## 3. TypeScript modules (`web/src/`, Vite build to `web/dist`)

`vite.config.ts`: like demo (`base: './'`, COOP/COEP dev/preview headers, build target es2022).
`index.html` at `web/index.html`; static assets in `web/public/` → copied to dist root:
- `public/vendor/*` (ORT wasm/js from demo), `public/model/ssdlite_mobilenet_v2_coco{,_int8}.onnx`,
  `public/test/*` (dogs.jpg, beach.jpg), `public/dect_wasm.wasm` (built).

### Files & exports (must match)

`types.ts`
```ts
export interface Box { cls: number; x1: number; y1: number; x2: number; y2: number; }
export interface DatasetImage { id: string; name: string; file: string; w: number; h: number; boxes: Box[]; }
export type ModelKind = 'dect-nano' | 'ssdlite-head';
export interface ModelSummary { kind?: ModelKind; run_id?: string; classes: string[]; n_classes: number; epochs: number; seed: number; lr: number; batch: number; weight_count: number; created: string; loss: number[]; val_loss: number[]; }
export interface ModelFile extends ModelSummary { weights_b64: string; }
export interface RunRecord { id: string; kind: ModelKind; created: string; classes: string[]; epochs: number; lr: number; batch: number; seed: number; loss: number[]; val_loss: number[]; best_epoch: number; best_metric: 'val_loss' | 'loss'; best_value: number; model: ModelFile; }
export interface AppState { classes: string[]; images: DatasetImage[]; model: ModelSummary | null; }
export interface Detection { cls: number; conf: number; x1: number; y1: number; x2: number; y2: number; }
export interface BaseDetection { score: number; classId: number; label: string; box: [number, number, number, number]; } // ymin,xmin,ymax,xmax normalized
export interface LatencyStats { n: number; meanMs: number; minMs: number; maxMs: number; p50Ms: number; p95Ms: number; p99Ms: number; fps: number; }
```

`api.ts`
```ts
export const BASE: string;
export function apiUrl(path: string): string;    // BASE + path
export function fileUrl(rel: string): string;    // BASE + 'files/' + rel
export function getState(): Promise<AppState>;
export function putDataset(classes: string[], images: DatasetImage[]): Promise<void>;
export function uploadImage(file: File, w: number, h: number): Promise<DatasetImage>; // POST api/images?name=&w=&h= raw body
export function addSample(name: string): Promise<DatasetImage>;
export function getSamples(): Promise<{ items: { name: string; group: string; url: string }[] }>;
export function getModel(): Promise<ModelFile>;
export function saveModel(m: ModelFile): Promise<void>;
export function deleteModel(): Promise<void>;
export function getRuns(): Promise<RunRecord[]>;      // GET api/runs | IndexedDB kv.runs
export function putRuns(runs: RunRecord[]): Promise<void>; // PUT api/runs | IndexedDB kv.runs
```

`image.ts`
```ts
export const INPUT_W = 128; export const INPUT_H = 72;
export function loadImageFromFile(file: File): Promise<HTMLImageElement>;
export function loadImageFromUrl(url: string): Promise<HTMLImageElement>;
export function imageToRgb(img: HTMLImageElement): { data: Uint8Array; w: number; h: number };
export function resizeBilinear(rgb: Uint8Array, w: number, h: number): Float64Array; // CHW f64 /255
export function cachedImageToRgb(img: HTMLImageElement): { data: Uint8Array; w: number; h: number }; // per-element, invalidated on src change
export function cachedChw(img: HTMLImageElement): Float64Array; // resizeBilinear of the cached RGB
```

`detection.ts`
```ts
export const GRID_W = 16; export const GRID_H = 9;
export function decodeOutput(out: Float32Array | Float64Array, nClasses: number, conf: number, imgW: number, imgH: number): Detection[];
export function classColor(cls: number): string;
export function drawBoxes(canvas: HTMLCanvasElement, img: HTMLImageElement, dets: Detection[], classes: string[]): void;
export function decodeSSDLite(outputs: Record<string, { data: unknown }>): BaseDetection[];
export function drawBaseDetections(canvas: HTMLCanvasElement, img: HTMLImageElement, dets: BaseDetection[], threshold: number): void;
export function iou(a: Detection, b: Detection): number;
```

`wasm.ts`
```ts
export interface DectWasm {
  weightCount(nClasses: number): number;
  init(seed: number, nClasses: number): void;
  getWeights(): Float64Array;
  setWeights(w: Float64Array): void;
  forward(img: Float64Array): Float64Array;             // out length (5+C)*144
  trainStep(imgs: Float64Array, objs: Float64Array, cls: Int32Array, box: Float64Array, batchN: number, lr: number): number;
  evalLoss(imgs: Float64Array, objs: Float64Array, cls: Int32Array, box: Float64Array, batchN: number): number;
  gradAccum(imgs: Float64Array, objs: Float64Array, cls: Int32Array, box: Float64Array, batchN: number, denomObj: number, pF: number): number;
  getGrads(): Float64Array;
  applyGrads(grads: Float64Array, lr: number): void;
}
export function loadWasm(url?: string): Promise<DectWasm>; // default new URL('./dect_wasm.wasm', document.baseURI).href
export function wasmUrl(): string;
export function encodeWeightsB64(w: Float64Array): string;
export function decodeWeightsB64(b64: string, weightCount: number): Float64Array;
```

`trainPool.ts` / `train-worker.ts`: SharedArrayBuffer batch threads (see §1).
`yolo.ts` additionally exports `cachedLetterbox(img)` (per-element letterbox cache).

`onnx.ts`
```ts
export const ONNX_INPUT = 'images'; export const ONNX_OUTPUT = 'out';
export function buildDectOnnx(weights: Float64Array, nClasses: number): Uint8Array; // export/download only; custom detect does not use ORT
```

`custom.ts` (dect-nano custom detection in the Rust/WASM kernel)
```ts
export interface CustomRunner { run(chw: Float64Array): Promise<Float64Array | Float32Array>; dispose(): void; }
export function createCustomRunner(weights: Float64Array, nClasses: number): Promise<CustomRunner>;
export function detectCustom(runner: CustomRunner, img: HTMLImageElement, nClasses: number, conf: number): Promise<Detection[]>; // cached RGB + CHW
```

`ort.ts` (base detectors only)
```ts
export function initOrt(): void; // ort.env.wasm.wasmPaths; numThreads; proxy=false; logLevel warning
export interface BaseRunner { detect(img: HTMLImageElement): Promise<BaseDetection[]>; dispose(): void; } // uses cachedImageToRgb
export function createBaseRunner(): Promise<BaseRunner>; // ./model/ssdlite_mobilenet_v2_coco.onnx (ORT-web wasm)
```

`benchmark.ts`
```ts
export function computeStats(samplesMs: number[]): LatencyStats;
export async function benchmark(fn: () => Promise<unknown>, runs: number): Promise<LatencyStats>;
```

`device.ts` (from the demo): `simdSupported, crossOriginIsolated, sabSupported, detectBrowser, detectOs, resolveWasmBinary, collectDeviceInfo()`.

`train.ts`
```ts
export interface TrainParams { epochs: number; lr: number; batch: number; seed: number; }
export interface TrainProgress { epoch: number; epochs: number; loss: number; valLoss: number; losses: number[]; valLosses: number[]; }
export function splitTrainVal(images: DatasetImage[]): { train: DatasetImage[]; val: DatasetImage[] };
export function buildTargets(img: DatasetImage): { obj: Float64Array; cls: Int32Array; box: Float64Array };
export interface TrainResult { weights: Float64Array; loss: number[]; valLoss: number[]; split: { train: string[]; val: string[] }; }
export function trainModel(opts: {
  images: DatasetImage[]; classes: string[];
  params: TrainParams;
  onProgress?: (p: TrainProgress) => void;
  shouldCancel?: () => boolean;
}): Promise<TrainResult>; // loads images via fileUrl(), wasm from loadWasm(), handles shuffle per §1, yields between epochs
```

`main.ts`, `annotate.ts`, `styles.css`, `index.html`: UI (owner: UI agent).
`annotate.ts` must expose:
```ts
export interface EditorOptions { classes: string[]; onSave: (boxes: Box[]) => void; }
export function openEditor(canvas: HTMLCanvasElement, img: HTMLImageElement, initial: Box[], opts: EditorOptions): { setClasses(c: string[]): void; setBoxes(b: Box[]): void; getBoxes(): Box[]; destroy(): void; };
```
(UI agent may shape its own internal API beyond this.)

## 4. Additions in round 8

`head.ts`: SSDLite head math (mirrored by `server.js` `headWeightCount`):
```ts
export const HEAD_FEAT = 192;            // 8×8 RGB patch, 0..1
export function headWeightCount(nClasses: number): number; // (nClasses + 1) * 193
export function boxFeatures(rgb, x1, y1, x2, y2): Float32Array;
export function headProbs(weights, nOut, feat, probs): void;   // softmax, last row = background
export function trainHead({samples, nClasses, params, onProgress, shouldCancel}): Promise<{weights, loss, valLoss}>;
export function dedupeProposals(props, iouThreshold?, max?): Proposal[];
export function nmsPerClass(dets, iouThreshold?): Detection[];
export function classifyProposals(rgb, proposals, weights, nClasses, conf): Detection[];
```

`import.ts`: annotation import parsers (pure, unit-tested):
```ts
export function parseDectJson(raw: unknown): ParsedImport;      // dataset.json shape
export function parseCocoJson(raw: unknown): ParsedImport;      // categories/images/annotations
export function parseYoloLabels(labels, classes, dims): ParsedImport; // normalized cx cy w h
export function classNamesFromText(text: string): string[];
```

Run history client state (`main.ts`): runs are stored newest-first, capped at `MAX_RUNS = 12`;
a model without `run_id` is registered as a run on boot so older `model.json` files appear in the
history. The chart selects points via `chartSel` / hover and redraws from `buildChartSeries()`,
which places the live/current run first and previous runs (grey dashed) after it.
