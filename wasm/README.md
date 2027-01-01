# dect_wasm: Rust → WebAssembly training kernel

`dect-nano` training kernel for the browser (see `../CONTRACT.md` §1). Pure Rust,
edition 2021, `crate-type = ["cdylib"]`, **no dependencies**, no wasm-bindgen: it
exports a raw C ABI and its linear `memory`.

## Build

```bash
scripts/build_wasm.sh
```

which runs

```bash
cargo build --release --manifest-path wasm/Cargo.toml --target wasm32-unknown-unknown
```

and copies `wasm/target/wasm32-unknown-unknown/release/dect_wasm.wasm` to
`web/public/dect_wasm.wasm`, echoing the file size.

## Test (native, no wasm needed)

```bash
cargo test --manifest-path wasm/Cargo.toml
```

Unit tests cover: xorshift32 PRNG vectors (incl. seed 0 fallback), Glorot init
against independently computed reference values (f32 tolerance), `weight_count`,
forward shape / finiteness / naive-reference parity / conv1 taps, hand-computed
loss values, P == 0 edge case, finite-difference gradient checks (~20 params
across conv1, conv2, conv3, head weights and all biases, plus an objectness-only
P == 0 check), Adam semantics, weights get/set roundtrip, partial-batch gradient
shards summing to the full batch (worker equivalence), and the exported C ABI
smoke test incl. `grad_accum` + `apply_grads` == `train_step`.

## Exports (WebAssembly module)

External numeric values are `f64`; `usize` parameters are wasm `i32`. Internally
the kernel computes in f32 (NHWC activations, f32x4 SIMD, weights cached in
transposed layouts); the canonical f64 weight order below is unchanged.

| export | signature | notes |
|---|---|---|
| `memory` | `WebAssembly.Memory` | linear memory, exported so JS can build `Float64Array` / `Int32Array` views |
| `alloc` | `(bytes: usize) -> *mut u8` | 8-byte aligned allocation (f64-friendly); returns dangling non-null for 0 bytes |
| `dealloc` | `(ptr: *mut u8, bytes: usize)` | frees with the same size |
| `weight_count` | `(n_classes: usize) -> usize` | `6032 + 33*(5+C)` (C=2 → 6263) |
| `init` | `(seed: u32, n_classes: usize)` | sets `C` (clamped to 1..=64), Glorot-uniform weights via xorshift32, zero biases/Adam state, `t = 0` |
| `get_weights` | `(ptr: *mut f64)` | copies `weight_count(C)` f64s out |
| `set_weights` | `(ptr: *const f64)` | copies `weight_count(C)` f64s in (does not touch Adam state) |
| `forward` | `(img: *const f64, out: *mut f64)` | `img` = `3*72*128` CHW → `out` = `(5+C)*144`, layout `[(oc*9+y)*16+x]` |
| `train_step` | `(imgs: *const f64, objs: *const f64, cls: *const i32, box: *const f64, batch_n: usize, lr: f64) -> f64` | one Adam step; returns batch loss before the update |
| `eval_loss` | `(imgs: *const f64, objs: *const f64, cls: *const i32, box: *const f64, batch_n: usize) -> f64` | batch loss, no update |
| `grad_accum` | `(imgs, objs, cls, box, batch_n, denom_obj: f64, p_f: f64) -> f64` | loss + gradients for a whole/partial batch with explicit denominators; no update |
| `get_grads` | `(ptr: *mut f64)` | copies the canonical gradient vector out |
| `apply_grads` | `(grads: *const f64, lr: f64)` | one Adam update from canonical f64 gradients (increments `t`) |

Batch buffer layout: `imgs = batch_n * 3*72*128` f64, `objs = batch_n * 144`
f64, `cls = batch_n * 144` i32 (−1 = no object), `box = batch_n * 576` f64.

## Model / weight vector

Input 3×72×128 RGB CHW f64 (`rgb/255`). Layers (k3 s2 p1, ReLU after each conv):

```
conv 3→8   (64×36)
conv 8→16  (32×18)
conv 16→32 (16×9)
head 1×1 conv 32→(5+C)  → per cell [obj_logit, tx, ty, tw, th, class logits...]
```

Flat f64 weight order:

```
W1 [8][3][3][3]    216    @ 0
b1 [8]               8    @ 216
W2 [16][8][3][3]  1152    @ 224
b2 [16]             16    @ 1376
W3 [32][16][3][3] 4608    @ 1392
b3 [32]             32    @ 6000
Wh [5+C][32]      32*NC   @ 6032
bh [5+C]          NC      @ 6032 + 32*NC
```

`W[oc][ic][ky][kx] = (((oc*Cin + ic)*3 + ky)*3 + kx)`, `Wh[oc][ic] = oc*32 + ic`.
`weight_count(C) = 6032 + 33*(5+C)`.

Init uses xorshift32 (`s ^= s<<13; s ^= s>>17; s ^= s<<5`, seed 0 → `0x1F123BB5`,
`u = next()/2^32`) in layer order conv1, conv2, conv3, head with Glorot-uniform
`(2u−1)·sqrt(6/(fan_in+fan_out))`; biases are zero and consume no RNG.

Loss: BCE-with-logits objectness over all `N*144` cells, softmax cross-entropy
over positive cells (`P`), box L1 on `σ(raw)` weighted 5 over positive cells
(`P`); class/box terms are skipped cleanly when `P == 0`. Adam: β1=0.9, β2=0.999,
ε=1e-8, `t` incremented once per `train_step`, bias-corrected, no weight decay.

Resize/decode/NMS and target building live in TypeScript (`web/src/`); this crate
only exports the functions listed above.
