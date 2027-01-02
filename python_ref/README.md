# python_ref: correctness oracle for dect-nano

This directory is the **only Python in the project** (hard rule in
`CONTRACT.md`). It is not part of the app path: the server is Node, the UI is
TypeScript/Vite, the trainer is Rust→WASM. Everything here exists to state
what the correct dect-nano math is and to prove the WASM kernel and the
frontend resize agree with it.

Requires Python 3 with `numpy` and `pillow` only (no other dependencies).
The examples use a local `.venv`: `python3 -m venv .venv && .venv/bin/pip install numpy pillow`.

## Files

| file | purpose |
|---|---|
| `dect_ref.py` | Pure-numpy float64 reference of CONTRACT §1: xorshift32 PRNG, Glorot-uniform `init`, weight layout, conv/relu/head forward, `build_targets`, BCE + softmax CE + weighted box L1 losses/grads (`P == 0` handled), Adam, seeded Fisher-Yates shuffle, `split_train_val`, `resize_bilinear`, `decode_output` (+ per-class NMS), and the browser-equivalent training loop. `python_ref/dect_ref.py` runs a built-in self-test (PRNG, init, forward finiteness, finite-difference gradient check). |
| `run_wasm_parity.mjs` | Dependency-free Node ESM runner. `train` mode loads `web/public/dect_wasm.wasm`, calls `init(seed, C)` and runs the exact same deterministic shuffle/batch loop with targets embedded in the fixture, calls WASM `train_step`, records per-step losses and final `get_weights`. `resize` mode evaluates the same JS `resizeBilinear(rgbU8, Win, Hin)` formula used by `web/src/image.ts` and prints the CHW array. |
| `parity_check.py` | Builds the deterministic fixture in-process (3 random 128×72 images, 2 classes, a few normalized boxes per image), runs the numpy reference 3 epochs (batch 2, lr 1e-3, seed 0), runs the node runner on the WASM, compares per-step losses and final weights, then checks resize parity against `samples/photos/sample-03.webp` decoded via PIL. |
| `train_cli.py` | argparse reference CLI that re-trains the site dataset (`web/state/dataset.json` + images) with the numpy reference and writes a browser-format `model.json` (`weights_b64` = standard base64 of little-endian f64 bytes). Reference-only: verifying a browser-trained model. |
| `patch_webgpu_model.py` | ONNX-side preparation for the WebGPU EP: rewrites LibreYOLO26m's single `ceil_mode=1` MaxPool node (2x2, stride 1, so floor and ceil output shapes are identical) to `ceil_mode=0`, then checks on CPU with onnxruntime that the patched graph reproduces the original outputs bit-for-bit. Needs `onnx`, `numpy` and `onnxruntime`; run `python3 python_ref/patch_webgpu_model.py --model web/public/model/libreyolo26m.onnx` after re-exporting the model. |

## Commands

```bash
# self-test (PRNG, init, forward finite, finite-difference gradient check)
.venv/bin/python python_ref/dect_ref.py

# parity check: numpy reference vs Rust WASM + JS resize
.venv/bin/python python_ref/parity_check.py
# optional: --wasm /path/to/dect_wasm.wasm  (default web/public/dect_wasm.wasm,
# or env DECT_WASM)

# reference trainer on the site state (browser-format model.json)
.venv/bin/python python_ref/train_cli.py \
  --state web/state --epochs 30 --seed 0 --batch 8 --lr 0.001 \
  --out web/state/model_ref.json
# (--out defaults to <state>/model_ref.json, to avoid overwriting the
# browser's model.json)
```

Runner invocation (used by `parity_check.py`):

```bash
node python_ref/run_wasm_parity.mjs train  <fixture.json> [out.json] [--wasm <path>]
node python_ref/run_wasm_parity.mjs resize <resize_fixture.json> [out.json]
```

`node` is `/usr/bin/node`; the frontend `node_modules` are not needed.

## Parity results and tolerance

`parity_check.py` asserts:

* training parity: `max |Δloss| <= 1e-6` and `max |Δweights| <= 1e-6`
  (contract tolerance; observed values are at machine-epsilon level)
* resize parity: `max |Δ| <= 1e-12` (bit-exact in practice)

Observed with `web/public/dect_wasm.wasm` (built 2026-12-31):

```
train: 6 reference steps (epochs=3, batch=2, lr=0.001)
  max |ΔLoss|    = 2.664535e-15
  max |ΔWeights| = 5.273559e-16
TRAIN PARITY: PASS
resize: sample-03.jpg 960x640 -> 128x72 CHW
  max |ΔResize| = 0.000000e+00
RESIZE PARITY: PASS
PASS
```

Exit codes of `parity_check.py`:

* `0`: PASS (train parity + resize parity)
* `1`: FAIL with diagnostics on stdout
* `2`: SKIPPED because `web/public/dect_wasm.wasm` does not exist yet (resize
  parity still runs and is reported; re-run once the Rust agent has built the
  wasm).

An extra stress run (C=5, 4 images, batch 3, epochs 4) also matches the WASM at
~1e-15 on losses/weights, and `forward` is bit-exact (max |Δ| = 0.0).

## Reference API (`dect_ref.py`)

```python
weight_count(n_classes) -> 6032 + 33 * (5 + n_classes)   # C=2 -> 6263
init(seed, n_classes) -> weights              # 1-D f64, Glorot-uniform
forward(weights, img_chw) -> out               # flat (5+C)*144, out[(oc*9+y)*16+x]
forward_shaped(weights, img_chw) -> (5+C, 9, 16)
build_targets(boxes, img_w=1.0, img_h=1.0, n_classes=None)
    -> {'obj': f64[144], 'cls': i32[144] (-1 = none), 'box': f64[576]}
state = make_state(weights, n_classes)         # TrainState (weights, m, v, t)
train_step(state, imgs, objs, cls, box, lr) -> loss   # Adam, t += 1 per call
eval_loss(weights_or_state, imgs, objs, cls, box) -> loss
train_model(imgs, targets, n_classes, seed=0, epochs=30, batch=8, lr=1e-3,
            val_imgs=None, val_targets=None)
    -> {'weights', 'state', 'step_losses', 'epoch_losses', 'val_losses'}
split_train_val(items) -> {'train': [...], 'val': [...]}   # sort ids, i%5==0 val
resize_bilinear(rgb_u8, Win, Hin) -> f64 (3, 72, 128) /255
decode_output(out, n_classes, conf=0.25, imgW=128, imgH=72) -> [{'cls','conf','x1','y1','x2','y2'}]
```

Notes / interpretations matching the contract and the current frontend:

* Shuffle RNG: `state = u32(seed) ^ 0xA5A5A5A5` (0 → `0x1F123BB5`), stream
  continues across epochs; each epoch Fisher-Yates `i = n-1..1`,
  `j = next() % (i+1)` on the dataset order `0..n-1`.
* Training loop matches `web/src/train.ts`: train on the train split only
  (sorted ids), `init(seed, C)`, shuffle, batches of `batch` (last partial
  allowed), `train_step` per batch, val `eval_loss` over all val images after
  each epoch. `epoch_losses[epoch]` is the batch-size-weighted mean of the
  epoch's train batch losses divided by the number of train images;
  `val_losses[epoch]` is `0.0` when there is no val split (same as the
  browser). `train_cli.py` mirrors this and refuses a dataset with fewer than
  2 images (no train split), like the browser.
* `decode_output` mirrors `web/src/detection.ts`: per-class NMS (conf desc,
  IoU ≤ 0.5, max 50 kept per class), merge, sort by conf desc / cls / x1 / y1,
  keep top 50.
* `resize_bilinear` uses the exact pixel-centre formula with the same
  operation association as the TS/JS version, so agreement is bit-exact.
