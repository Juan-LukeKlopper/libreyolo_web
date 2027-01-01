# dect — annotate → train in the browser (WASM) → detect

Browser workbench for object detection on any images: annotate boxes, optionally train a small
custom detector in the browser, and run detectors on new images — all client side.

- **Detect** (default tab): upload/pick an image → a **base detector** runs in the
  browser via ONNX Runtime Web (WASM): **LibreYOLO26 (COCO, default)** or
  **SSDLite (COCO)**. No training needed. If a custom model exists, it becomes a
  manual option in the detector select (load always defaults to a base model).
  → boxes + labels + latency + benchmark.
- **Dataset**: upload images, draw/adjust boxes, define classes → saved in
  `web/state/`. Works with mouse, pen and touch.
- **Train** (optional): train the tiny `dect-nano` detector **client-side in
  WebAssembly** (Rust kernel) on the annotations → weights, losses and split
  saved server-side → selectable on Detect (also after reload).
- **Python reference only** (`python_ref/`): numpy f64 re-implementation of the
  same model / init PRNG / split / losses / Adam / resize, plus a parity check
  that proves the WASM training matches the reference (weights and losses).

The full design is `~/.commandcode/plans/browser-wasm-custom-detector.md`
(rev 2); the code-level spec every module follows is `CONTRACT.md`. Product and
visual system docs: `PRODUCT.md`, `DESIGN.md` (impeccable proof-desk world).

## Layout

- `web/` — Vite + TypeScript app (adapted from `/home/jl/onnx-wasm-perf-demo`):
  - `index.html`, `src/` (`main.ts`, `annotate.ts`, `image.ts`, `detection.ts`,
    `yolo.ts` (LibreYOLO26 base: letterbox/decode/NMS + ORT runner),
    `onnx.ts`, `ort.ts` (SSDLite + custom runners), `wasm.ts`, `train.ts`,
    `api.ts`, `device.ts`, `benchmark.ts`, `types.ts`, `styles.css`, `*.test.ts`)
  - `public/` — `vendor/` (onnxruntime-web 1.16.3 wasm binaries), `model/`
    (`libreyolo26m.onnx` base default 49.7 MB, `ssdlite_mobilenet_v2_coco.onnx`),
    `dect_wasm.wasm` (built), `test/` (dogs.jpg, beach.jpg)
  - `server.js` — zero-dependency Node server (COOP/COEP headers, static `dist/`,
    `/api/*` state routes, `/files/state`, `/files/samples`)
  - `state/` (runtime) — `images/`, `dataset.json`, `model.json`
- `wasm/` — Rust crate `dect_wasm` (cdylib, no deps): `forward`, `train_step`,
  `eval_loss`, weights/prng exports (raw C ABI).
- `python_ref/` — the ONLY Python: numpy correctness oracle (`dect_ref.py`),
  parity check (`parity_check.py`, `run_wasm_parity.mjs`), reference trainer
  (`train_cli.py`).
- `samples/` — bundled sample photos in `samples/photos/` (also the "add samples" picker).
- Historical (first experiment, LibreYOLO26 fine-tune test): `runs/`, `data/`,
  `weights/` (source `.pt` + exported `LibreYOLO26m.onnx`), old `scripts/*` —
  kept on disk, not used by the app.

## Commands

```bash
# build the WASM trainer (Rust -> wasm32-unknown-unknown)
bash scripts/build_wasm.sh                  # -> web/public/dect_wasm.wasm

# build + serve the web app
cd web && npm install --include=dev          # env has NODE_ENV=production -> include dev deps
npm run build                               # typecheck + vite build -> web/dist
node server.js                              # http://127.0.0.1:8765

# tests
cd web && NODE_ENV=test npx vitest run      # unit tests (resize, decode/NMS, etc.)
cargo test --manifest-path ../wasm/Cargo.toml

# correctness oracle (only Python usage)
../.venv/bin/python python_ref/parity_check.py   # WASM training == numpy reference (≤1e-6)
../.venv/bin/python python_ref/train_cli.py --state web/state --epochs 30 --seed 0 --out /tmp/model_ref.json
```

## Model (`dect-nano`)

128×72 RGB input → conv 3→8 → conv 8→16 → conv 16→32 (3×3, s2, p1, ReLU) →
1×1 head to `5+C` channels on a 16×9 grid: `[obj_logit, tx, ty, tw, th, class logits]`.
~6.2k params (C=2 → 6263). Loss: BCE objectness on all cells + softmax CE on
positive cells + 5·L1 box (σ-encoded), Adam, batches shuffled with a seeded
xorshift32 PRNG. Trained in Rust→WASM; inference via ONNX Runtime Web after
building an ONNX graph from the weights in-browser (`src/onnx.ts`).

## Python parity (reference-only role)

`python_ref/dect_ref.py` implements the identical algorithm in numpy f64.
`python_ref/parity_check.py` trains both on one deterministic fixture and asserts
identical losses/weights (prints the max diffs). Python is used nowhere else.

## Hosting (tailnet)

`dect-web.service` (user unit) + `tailscale serve --set-path /dect` →
https://cosmicstation.taild936d8.ts.net/dect/ (tailnet only).

## Results

Verified 2026-12-31:

- **Rust kernel**: `cargo test` 18/18 (finite-difference gradient checks max abs
  error 2.6e-9; PRNG vectors; P==0 edge; Adam semantics). `scripts/build_wasm.sh`
  → `web/public/dect_wasm.wasm` (41,460 bytes), all exports present incl. memory.
- **Python parity (oracle)**: `python_ref/parity_check.py` PASS —
  `max |Δloss| = 2.66e-15`, `max |Δweights| = 5.27e-16` (tol 1e-6);
  resize parity `max |Δ| = 0.0` (tol 1e-12). Re-run: `.venv/bin/python
  python_ref/parity_check.py`.
- **Frontend**: `tsc --noEmit` clean, `vitest` 49/49 (resize, decode/NMS,
  targets/split, benchmark), `vite build` OK (~57 KB JS).
- **ONNX path**: `buildDectOnnx` output loads in onnxruntime-web 1.16.3
  (inputs `images`, outputs `out` `[1,5+C,9,16]`); ORT f32 vs f64 kernel/ref
  forward max abs diff ~1.7e-7 / 4.3e-7.
- **Headless browser e2e** (Playwright + server): boot; base SSDLite on
  `dogs.jpg` → 4 detections; dataset: 2 classes, 2 sample images, boxes drawn in
  canvas editor (2+1, persisted via PUT); train 4 epochs, batch 2, seed 0 on
  the 2-image split → loss 6.2346 → 5.9929, val 6.9643 → 6.9223, model saved
  (weight_count 6263, 50,104 weight bytes, split `{train:1,val:1}`); reload →
  status chip `Custom model: 2 classes · 4 epochs`, Detect auto-uses custom
  model → 40 detections in 41.7 ms; Benchmark ×10 → mean 17.2 ms, p50 15.4 ms,
  p95 23.2 ms, 58.3 fps. Zero page/console errors (only a benign ORT
  `CleanUnusedInitializersAndNodeArgs` optimizer notice from the base model).
- **Tailnet**: served at https://cosmicstation.taild936d8.ts.net/dect/ via
  `dect-web.service` (node `web/server.js 8765`) + `tailscale serve --set-path
  /dect`; checked through the tailnet URL (COI enabled, base detect 4 boxes),
  and `/dect` without trailing slash.

Notes: the custom detector is a tiny 6.2k-param model (16×9 grid — big UI
elements only), not LibreYOLO; its accuracy depends on the annotations supplied
in the Dataset tab. The old LibreYOLO experiment (`runs/`, `data/`, `weights/`,
old `scripts/`) remains on disk as history.

## Round 2 (2026-12-31): base default + redesign

- **Base detectors by default, no training gate**: Detect loads with
  `LibreYOLO26 · COCO (base)` selected (`base-yolo`), SSDLite as the second base
  option, and a custom model only as a manual choice. On reload with a trained
  model present, detection still defaults to a base detector.
- **LibreYOLO26 ONNX**: `weights/LibreYOLO26m.pt` exported with libreyolo's
  exporter → `weights/LibreYOLO26m.onnx` (49.7 MB) → copied to
  `web/public/model/libreyolo26m.onnx`. `src/yolo.ts` implements the reference
  preprocess (centered 640 letterbox, bilinear, pad 114, RGB /255) and
  postprocess (undo letterbox, clip, drop empty, conf > 0.25, per-class NMS 0.45
  on raw boxes, top 300).
  Verified in the browser vs `libreyolo`'s own ONNX predict on a 1280×800 sample
  image (pre-pivot sample, since removed): tv 0.695 `[2,0,956,796]` (ref 0.695
  `[1,0,955,796]`), clock 0.562 `[338,254,655,371]` (ref 0.562
  `[338,253,654,371]`) — ~1 s in Chromium/WASM. SSDLite still works (4 boxes on
  dogs.jpg, 3.4 s). Unit tests: `yolo.test.ts` 6/6 (letterbox geometry, decode,
  NMS, padding drop, threshold).
- **Redesign (impeccable)**: proof-desk world — warm dark ground, cream text,
  vermilion accent, flat columns with 1px rules (no nested cards), 12px+
  functional text, per-class detection colours, full-width latency line; docs in
  `PRODUCT.md` + `DESIGN.md`. `impeccable detect http://127.0.0.1:8765/` → 0
  anti-patterns, no advisories (was 8 findings + advisories).
- **Verification after redesign**: `tsc` clean, `vitest` 55/55, `vite build` OK.
  Headless e2e: default `base-yolo` → 2 boxes in 812 ms; switch to SSDLite →
  4 boxes; dataset 2 classes / 2 images / 3 boxes; 4-epoch train saved
  (final loss 6.6263, val 6.2123); reload → default stays `base-yolo`, badge
  `Custom model: 2 classes · 4 epochs`; select custom → 34 detections in
  32.8 ms, Benchmark ×10 p50 8.4 ms / 92.8 fps. Only console notice: the benign
  ORT `CleanUnusedInitializersAndNodeArgs` optimizer message.
- **Tailnet**: `https://cosmicstation.taild936d8.ts.net/dect/` serving the new
  build (`dect-web.service` active, state clean).

## Round 3 (2026-12-31): generic tool + mobile/UX fixes

- **Generic pivot**: removed the casino framing everywhere (title, brand sub "object detection in
  the browser", copy, docs, samples). Sample set replaced with `samples/photos/` (10 generic
  photos: `dogs.jpg`, `beach.jpg` from the demo plus 8 random photos). Server `/api/samples` now
  lists any subdirectory of `samples/` as a group (no hardcoded slots/parlor);
  `/files/samples/<group>/<file>` resolves within the samples dir. Added MIT `LICENSE`; PRODUCT.md
  rewritten generic.
- **Dataset editor bug fixes (couldn't draw boxes)**:
  - drawing silently failed when no classes were defined yet (a `classes.length > 0` gate).
    Removed; the first box now auto-creates a default class `object` (main.ts onSave) and the
    editor/classes UI update immediately.
  - touch drawing: `#editor-canvas` now sets `touch-action: none` (page scroll was cancelling the
    drag), pointer capture on pointerdown, pointerType-aware hit radii (26 CSS px handle hit,
    8 CSS px box hit for touch), handles and labels scaled to CSS pixels, coords overlay restyled.
  - removed the duplicate "Upload file" label next to the native file input; sample group label
    capitalised ("Photos"); placeholder copy generic ("class name").
- **Mobile adaptation (impeccable adapt pass)**: compact static header (brand + model badge,
  segmented full-width tabs 46 px), COI/SIMD badges hidden on phones, preview/detections ordered
  before the image picker, 44 px controls + 16 px inputs (no iOS zoom), full-width Run, 2-column
  dataset cards / sample thumbs / train fields, edge-to-edge editor canvas and chart, larger
  class-chip delete targets, stacked action buttons.
- **Verified mobile (390x844, real touch events via CDP)**: default detect on `sample-01.jpg`
  (1187 ms), column order Preview → Detections → Image, touch-drawn box in the editor
  (canvas 382x254 CSS px) saved as `{cls:0, x1:338, y1:270, x2:825, y2:486}` and auto-created
  `classes:["object"]`, touch resize moved the box, no console errors; screenshots reviewed.
  Desktop e2e re-run clean; tsc clean, vitest 55/55, vite build; `impeccable detect` clean;
  tailnet updated.

## Round 4 (2027-01-01): mobile-first redesign — "field mark"

- **Visual world replaced** (impeccable, `impeccable` skill): the warm dark proof-desk is gone.
  New system in `DESIGN.md`: hi-vis yellow `#ffe24b` shell, ink `#14140f` rules and type,
  paper `#fcfbf4` sheets, ink stage `#101010`, one signal orange `#ff4d00` mark. Barlow
  Condensed (stencilled headings, readouts) + Barlow (UI), self-hosted in `src/fonts/` (no
  CDN). Hazards-tape band on the stage; square corners, no shadows.
- **Mobile shell**: tabs moved to a fixed bottom bar (64px + safe area) with icons; Detect has
  a fixed dock (`Pick a photo` / `Run`) above it; the photo source (dropzone, samples grid,
  dataset grid) is a bottom sheet that closes on selection; results sit above the detector
  fields; the annotation editor is a full-screen ink surface with hi-vis top bar, fitted
  canvas and a bottom class/delete bar.
- **New bits**: sample thumbnails grid in the source sheet (`#detect-samples-grid`), source
  sheet toggle (`#detect-pick`, `#detect-source-close`), restyled loss chart colours to the
  new palette, overflow-safe long tokens (no horizontal scroll at 390 or 360).
- **Verified**: `tsc` clean, `vitest` 55/55, `vite build` OK; Playwright mobile e2e at 390×844
  and 360×800 with real CDP touch events: pick sample → 17 detections (~0.9–2.2 s),
  add sample, open editor, touch-drawn/resized/moved/deleted box, auto class `object`, add
  class, train 3 epochs → saved, reload, no console errors, `scrollWidth === innerWidth` at
  every step; desktop 1280×860 unaffected. `impeccable detect` on the running app: 0 findings.
- Decision page for the direction round (390×844 sketches of Detect): Field Mark (assigned),
  Cyanotype Plate (pick), category standard; rendered at `.impeccable/` (not committed).

## Round 5 (2027-01-01): accessibility pass + bundled sample dataset

- **Accessibility (WCAG AA, axe-core clean)**: skip link and landmarks; roving-tabindex
  tablist with arrow/Home/End keys; photo sheet and full-screen editor are modal dialogs with
  `inert` background, Tab trap, Escape and focus restore; the annotation canvas is keyboard
  operable (`N` new box, `[`/`]` select, arrows move, `Alt`+arrows resize, `Delete`, `Esc`)
  with a box list fallback; every control's accessible name includes its visible text; the
  preview canvas carries a live label; detection latency, training status/success, editor
  coordinates and alerts are live regions; `classChipColors()` keeps chips and canvas labels
  at 4.5:1 (unit-tested for 80 class ids); focus ring is ink on light, hi-vis on the ink
  editor; primary button text switched to ink (5.55:1 on `#ff4d00`).
  Verified: axe-core 4.x — 0 violations across 7 states × 2 viewports (390×844, 1280×860);
  Playwright keyboard + accessibility-tree script (`keyboard-a11y.mjs` in session scratch)
  confirms skip link, tab keys, sheet trap/Escape/restore, keyboard box create/move/resize/
  delete, editor trap/restore, and named landmarks/tabs/buttons/images/headings.
- **Bundled sample dataset** (`samples/datasets/field-marks`): 16 synthetic workshop scenes
  (640×400) with 38 ground-truth boxes across `cone`, `ball`, `crate`, plus 2 holdout scenes
  not in training. `GET /api/datasets`, `POST /api/dataset/load-sample` (merge by name,
  class remap), static `files/datasets/<name>/<file>`.
- **One-tap flow**: Dataset → `Load sample dataset` (pre-fills train params 150 epochs /
  lr 0.01 / batch 2 when still at defaults); Train → `Train model` (~30 s, final loss ~0.6);
  Train success → `Compare on a new image` loads holdout-1 and runs base LibreYOLO26 and the
  custom model side by side in the Detect tab (`Base vs custom` button also re-runs it on any
  loaded photo). Verified end to end at 390×844: base labels both objects `vase`; the custom
  model finds `cone` 0.46 and `ball` 0.76 on the holdout.

## Round 6 (2027-01-01): static-deploy mode (Vercel preview) with client persistence

`server.js` and its `/api/*` state routes do not exist on a static host (Vercel preview returned
404 on `POST api/dataset/load-sample`), so the app now detects its backend at runtime and
runs end to end with **zero server**:

- **Static sample assets** under `web/public/`: `samples/photos/` + `samples/photos.json`
  (sample picker), `sample-datasets/field-marks/` (16 images, `dataset.json`, holdouts) and
  `sample-datasets/index.json`. These mirror the repo's `samples/` folder and ship in `dist/`.
- **Client-side storage fallback** (`web/src/api.ts`): when the page was not served by
  `server.js`, every state operation uses **IndexedDB** (DB `dect`: `kv` for the dataset and
  the model file, `images` for blobs; object URLs are minted per image). Covers dataset
  classes/boxes, uploaded and sample images, the sample-dataset loader, model save/delete, and
  state reload across page refreshes.
- **Runtime detection**: `server.js` injects `<script>window.__DECT_SERVER__=true</script>`
  into `index.html` when it serves the build; the client checks that flag (no probe request, so
  no 404 noise in the console on a static host). `document.body.dataset.storage` is `server`
  or `local`.
- **Verified against a plain static server** (`python3 -m http.server --directory web/dist`,
  no API routes): 390×844 — load sample dataset (16 images · 3 classes · 38 boxes), touch-draw
  a box and persist it (39 boxes), train preset 150/0.01/2 runs to completion (loss 0.68),
  compare shows base `vase, vase` vs custom `ball, cone, ball`; reload keeps dataset, classes
  and the trained model (badge `Custom model: 3 classes · 150 epochs`); 0 console errors, no
  horizontal scroll; 360×800 checked; axe-core 0 violations in both static and server modes.
  Local `server.js` mode re-verified (flag injected, full example run clean).

## Round 7 (2027-01-01): asset pass — first load 834 KB → 193 KB

Measured at 390×844 against `python3 -m http.server` (no compression), first paint requests only:

| asset | before | after |
| --- | --- | --- |
| total first load | 833,993 B | 193,385 B (−77%) |
| index.html | 23.5 KB (5.0 gz / 4.2 br) | same |
| JS bundle | 73.3 KB (24.7 gz / 21.8 br) | 74.6 KB (25 gz / 22 br) |
| CSS | 26.3 KB (6.0 gz / 5.3 br) | 26.3 KB |
| fonts (5 woff2) | 132 KB | 74.8 KB |
| sample photos | 2,058 KB PNG | 539 KB WebP |
| sample dataset images | 5,041 KB PNG | 139 KB WebP |

- `vendor/ort.min.js` is no longer a blocking `<script>`; `initOrt()` (`web/src/ort.ts`) injects
  it on first detect/train use. ORT's wasm (`ort-wasm-simd*.wasm`, 10.6 MB each, 2.9 MB gz / 1.9 MB br)
  and the 49.7 MB LibreYOLO26 ONNX now load only when a detector actually runs — never on first paint.
- Fonts subset with `pyftsubset` (Barlow 400/600/700, Barlow Condensed 700/800; Barlow 500 dropped).
- Removed unused `vendor/ort-wasm.wasm`, `vendor/ort-wasm-threaded.wasm` (9.9 MB each),
  `model/ssdlite_mobilenet_v2_coco_int8.onnx` (7.8 MB) and `public/test` (1.5 MB); Vite sourcemaps off.
- `web/public` + `web/dist`: 124 MB → 89 MB (models 67 MB, ort 22 MB).
- Re-verified after the pass: build clean, vitest 56/56, static + server flows, axe 0.

## Round 8 (2027-01-01): dataset hand-off, SSDLite head, import, run history

- **Dataset → Train hand-off**: a dark "Next step" block closes the Dataset tab with the readiness
  line (`16 images · 38 boxes · 3 classes ready to train`) and a primary `Next: Train a model →`
  button (disabled until there is ≥1 class and ≥1 box) that switches to Train and focuses the view.
- **Model picker in Train**: `dect-nano` (existing Rust/WASM detector) or `SSDLite + trained head`.
  SSDLite's frozen COCO graph proposes boxes on every training image; ground-truth boxes become
  class patches and low-overlap proposals become background patches, then a softmax head over an
  8×8 RGB descriptor (192 features, one row per class + background) trains in JS with Adam using the
  same epochs / lr / batch / seed fields. Saved as `model.json` with `kind: "ssdlite-head"` and
  `weight_count = (C+1)·193`. On Detect the custom mode runs SSDLite proposals → head → per-class
  NMS, the Detector dropdown reads `Custom model · SSDLite head`, and the badge carries the kind.
  Measured on the bundled dataset (60 epochs, val loss 0.0019): scene-02 → `ball 0.998`,
  `cone 0.995`. Recall is bounded by SSDLite's proposals — it does not propose the crate, so no
  crate is reported. `custom.onnx` export stays dect-nano only.
- **Annotated dataset import**: a drop/tap zone in Dataset accepts YOLO `.txt` labels + images
  (+ optional `classes.txt` / `obj.names`), a COCO JSON + images, or a `dataset.json` export.
  Parsed in `web/src/import.ts` (normalized YOLO boxes converted to pixels, COCO `xywh` converted
  and clamped, declared sizes rescaled to the real file when they differ); classes merge into the
  dataset by name; the status line reports `Imported N images · M boxes · K classes from <format>`
  plus warnings. Works in server mode and in static IndexedDB mode.
- **Run history + comparison chart**: every run is stored with hyperparameters, both loss curves,
  best epoch/value and its full model payload — `GET/PUT /api/runs` (`state/runs.json`) in server
  mode, IndexedDB `kv.runs` in static mode — capped at 12, surviving reloads.
  The chart keeps previous runs on top of the current one behind a checkbox (grey dashed), draws the
  current run in orange (train) and blue (val), and marks the best point of the current/selected
  run with a green diamond + `best eN`. Hover, tap, or the keyboard (←/→ epoch, ↑/↓ run, Shift = 10
  epochs, Home/End) inspects points; the readout lists run, epoch, loss, val loss, lr, batch, seed
  and model kind. The run list/detail panel restores any run onto Detect with **Load this model**
  (or removes it), and a `<details>` block exposes run-summary and per-epoch tables for screen
  readers.
- **Verification**: `npm run build` clean, vitest 76 tests (13 import + 12 head added), 390×844 and
  1280×860 renders, server and static e2e runs of the whole flow (sample load → hand-off → 2 runs →
  load older run → SSDLite head run → detect with head → 3-format import → reload persistence),
  0 console errors, no horizontal overflow, axe-core 0 violations across 10 states × 2 viewports in
  both modes, touch annotation e2e unchanged and passing.
