# dect

**Annotate → train in the browser (WASM) → detect.** A client-side object-detection workbench
that runs entirely in your browser tab.

**Live:** <https://libreyolo.juan-luke.com> · **License:** MIT

![dect comparing a base COCO detector against a model trained in the browser](docs/screenshots/compare.webp)

## What it is

dect is a small workbench for object detection on your own images:

- **Detect** with a base detector straight away: no setup, no training.
- **Annotate** boxes on images in the browser, with mouse, pen, touch or keyboard.
- **Train** a tiny custom detector **in the browser** with a Rust → WebAssembly kernel.
- **Detect** with your custom model, or compare it side by side against a base detector.

There are no accounts and nothing is uploaded to a server. The images, annotations and trained
weights stay in your browser (IndexedDB) or in a local `web/state/` folder if you run the
included Node server. The only network requests are for the assets the app itself serves
(no CDNs, no telemetry).

## Features

- **Base detectors, ready on load**: LibreYOLO26-M (COCO, 80 classes, default) and SSDLite
  MobileNet v2 (COCO), both run through ONNX Runtime Web (WASM) with SIMD and threaded WASM
  where the browser allows it.
- **Dataset workspace**: upload photos, draw and adjust boxes, define up to 64 classes (the
  first box with no classes defined creates a class named `object`). Auto-saves every edit.
- **Annotated dataset import**: YOLO `.txt` labels + images (+ optional `classes.txt` /
  `obj.names`), COCO JSON + images, or a dect `dataset.json` export. Classes merge by name.
- **In-browser training (default)**: **LibreYOLO + trained head**: frozen LibreYOLO26 proposes
  boxes and a small softmax head over 8×8 RGB patches trains in JS on your annotated boxes plus
  background proposals. Recall is bounded by the proposals. **SSDLite + trained head** is the
  same head approach over frozen SSDLite proposals.
- **Experimental: dect-nano**: a tiny 128×72 grid detector (~6.2k parameters) trained from
  scratch by a zero-dependency Rust WASM kernel, tucked under a collapsed "Experimental" section
  in Train.
- **Live loss chart + run history**: train/val curves per epoch, best-point marker, previous
  runs overlaid on the chart, and a persistent run list (up to 12 runs) you can inspect or
  reload onto Detect.
- **Base vs custom compare**: run both detectors on the same new image.
- **Latency benchmark**: ×10 timing runs with mean / p50 / p95 / fps.
- **Model export**: download the experimental `dect-nano` weights as a self-contained
  `custom.onnx`; trained heads (LibreYOLO / SSDLite) ship inside `model.json` with their
  class/layer metadata.
- **Bundled sample data**: 10 sample photos and a ready-to-train synthetic dataset
  (`field-marks`: 16 scenes, 3 classes, 38 boxes, plus 2 holdout scenes).
- **Static or local-server mode**: the same build works on a static host (IndexedDB storage)
  or behind `web/server.js` (shared state so a phone and a desktop see the same dataset).
- **Mobile first, keyboard friendly**: 44 px touch targets, a full-screen annotation editor
  with keyboard controls, screen-reader live regions and `prefers-reduced-motion` support.

## Screenshots

| | |
| --- | --- |
| ![Base detector on a sample photo](docs/screenshots/detect.webp) **Detect**: LibreYOLO26-M (COCO) on a sample photo: boxes, labels, latency | ![Annotation editor](docs/screenshots/annotate.webp) **Annotate**: full-screen editor with draggable handles, class select and a box list |
| ![Dataset workspace with the bundled sample scenes](docs/screenshots/dataset.webp) **Dataset**: bundled field-mark scenes with class chips and the next-step hand-off to Train | ![Training finished with loss chart](docs/screenshots/train.webp) **Train**: in-browser WASM training: loss curve, per-epoch log and saved model |

## Quick start

Requirements: **Node ≥ 20.19**. The prebuilt WASM kernel and models are committed, so Rust is
only needed if you want to rebuild the kernel.

### Development server

```bash
cd web
npm install --include=dev
npm run dev        # http://localhost:8766
```

`npm run dev` serves the app through Vite with cross-origin isolation headers. There is no API
server in dev mode, so the app stores its dataset, model and run history in IndexedDB.

### Production build + local server mode

```bash
cd web
npm install --include=dev
npm run build      # typecheck + vite build -> web/dist
node server.js     # http://127.0.0.1:8765
```

`node server.js [port]` is a zero-dependency Node server that serves `web/dist`, injects the
server flag into `index.html`, sets the COOP/COEP/CORP headers needed for threaded WASM, and
exposes the `/api/*` state routes plus `/files/*` for images and samples. It stores state in
`web/state/` (`dataset.json`, `model.json`, `runs.json`, uploaded images), so every device on
your network sees the same dataset. It reads sample images from `samples/` at the repo root.

Environment variables: `PORT` (default `8765`), `ROOT` (default `web/dist`), `STATE_DIR`
(default `web/state`), `SAMPLES_DIR` (default `../samples`).

### Tests

```bash
cd web
npm test                                        # vitest run (unit tests)
npm run typecheck                               # tsc --noEmit (app + config)
npm run lint                                    # eslint

cargo test --manifest-path wasm/Cargo.toml      # Rust kernel tests (no wasm needed)
```

If your environment runs with `NODE_ENV=production`, run `NODE_ENV=test npx vitest run`
instead of `npm test` so the dev dependencies are picked up.

### Rebuilding the WASM kernel

```bash
rustup target add wasm32-unknown-unknown        # once
bash scripts/build_wasm.sh                      # -> web/public/dect_wasm.wasm
```

### Python reference (optional)

`python_ref/` holds a numpy port of the same `dect-nano` algorithm used as a correctness
oracle. It is not part of the app. With Python 3 + `numpy` + `pillow`:

```bash
python3 -m venv .venv && .venv/bin/pip install numpy pillow
.venv/bin/python python_ref/parity_check.py     # WASM training == numpy reference (<= 1e-6)
.venv/bin/python python_ref/dect_ref.py         # reference self-test
```

See [`python_ref/README.md`](python_ref/README.md) for the reference API and `train_cli.py`.

## Deploying

The build output in `web/dist` is fully static and path-independent (`base: './'`), so it can
be published at a domain root or under a subpath without configuration. The live site at
<https://libreyolo.juan-luke.com> is a static deploy of that folder.

On a static host (Vercel, Netlify, GitHub Pages, nginx):

- **Build command:** `cd web && npm run build` (or `npm --prefix web ci && npm --prefix web run build`)
- **Output directory:** `web/dist`
- **No server, no API routes, no environment variables.** `server.js` is not needed: the app
  detects that it is running statically and keeps the dataset, uploaded images, trained model
  and run history in IndexedDB in the browser. Sample photos and the sample dataset are bundled
  as static assets under `web/public/samples/` and `web/public/sample-datasets/`.

Optional: if your host lets you set response headers, serve the build with
`Cross-Origin-Opener-Policy: same-origin` and `Cross-Origin-Embedder-Policy: require-corp` to
enable threaded WASM (the app falls back to single-threaded WASM without them).

## Models

| model | kind | notes |
| --- | --- | --- |
| **LibreYOLO26-M (COCO)** | base, default | 80 COCO classes, ONNX (~48 MB), 640 letterbox pre/post-process, NMS in `web/src/yolo.ts` |
| **SSDLite MobileNet v2 (COCO)** | base | 90-class COCO graph via ONNX Runtime Web (~20 MB), also used as proposal source for head training |
| **LibreYOLO + trained head** (`Custom model · LibreYOLO head`) | custom, default, trained in JS | frozen LibreYOLO26 proposals + softmax head over 8×8 RGB patches (192 features) per class + background; no ONNX export |
| **SSDLite + trained head** (`Custom model · SSDLite head`) | custom, alternative, trained in JS | frozen SSDLite proposals + softmax head over 8×8 RGB patches (192 features) per class + background; no ONNX export |
| **dect-nano** (`Custom model · dect-nano`) | custom, experimental, trained in WASM | 128×72 RGB input, 3 conv + 1×1 head on a 16×9 grid, `6032 + 33·(5+C)` weights (~6.2k at 2 classes), 1–64 classes; exports `custom.onnx` |

Base detectors always work with no training and are the default selection on every load. A
trained custom model appears as a manual choice in the detector select.

## Sample data and import formats

Bundled assets live in two places: `web/public/` ships with the static build, and `samples/`
at the repo root is what `server.js` serves.

- **Sample photos**: 10 WebP photos in `web/public/samples/photos/` (indexed by
  `photos.json`), mirrored in `samples/photos/`.
- **Sample dataset**: `field-marks`: 16 synthetic workshop scenes (640×400) with 38
  boxes across `cone`, `ball`, `crate`, plus 2 holdout scenes for the compare flow. Lives in
  `web/public/sample-datasets/field-marks/` (`dataset.json` + images) and
  `samples/datasets/field-marks/`.

The Dataset tab accepts three import formats (drop files or tap the import zone):

- **YOLO labels**: `.txt` per image with normalized `class cx cy w h` rows, plus the images
  and an optional `classes.txt` / `obj.names`.
- **COCO JSON**: `images`, `annotations` (`xywh` in pixels) and `categories`, plus the images.
- **dect `dataset.json`**: a previous export of this app's dataset.

Classes from an import merge into the current dataset by name; the status line reports images,
boxes and classes imported, along with any warnings.

## Project layout

```
web/                     Vite + TypeScript app
  index.html             single-page shell
  src/                   UI + runtime: main.ts (app), annotate.ts (editor),
                         image.ts (resize), detection.ts (decode/NMS/draw),
                         yolo.ts (LibreYOLO26), ort.ts (ORT runners),
                         wasm.ts (kernel bindings), train.ts (dect-nano loop),
                         head.ts (trained head over LibreYOLO/SSDLite proposals), import.ts (dataset importers),
                         api.ts (server vs IndexedDB storage), onnx.ts,
                         device.ts, benchmark.ts, types.ts, styles.css, *.test.ts
  public/                static assets: models/, vendor/ (onnxruntime-web),
                         dect_wasm.wasm, samples/, sample-datasets/
  server.js              zero-dependency local server (static + /api state + COOP/COEP)
  package.json           scripts: dev, build, test, typecheck, lint, format, serve
wasm/                    Rust crate dect_wasm: training kernel (raw C ABI, no deps)
python_ref/              numpy reference, parity check, reference trainer (only Python here)
samples/                 sample photos + sample dataset served by server.js
scripts/build_wasm.sh    builds the Rust kernel to web/public/dect_wasm.wasm
docs/screenshots/        images used in this README
PRODUCT.md               product brief (users, capabilities, principles)
DESIGN.md                visual system ("Field Mark"): palette, type, components, a11y
CONTRACT.md              module-level build contract and the dect-nano math spec
```

## Documentation

- [`PRODUCT.md`](PRODUCT.md): what the product is for, who it is for, principles.
- [`DESIGN.md`](DESIGN.md): the visual system and accessibility rules.
- [`CONTRACT.md`](CONTRACT.md): the math and module contract behind the app.
- [`wasm/README.md`](wasm/README.md): kernel exports, weight layout, loss and tests.
- [`python_ref/README.md`](python_ref/README.md): numpy reference and parity check.

## Credits

- Built with [ONNX Runtime Web](https://github.com/microsoft/onnxruntime) (MIT), vendored in
  `web/public/vendor/`.
- `libreyolo26m.onnx` is a LibreYOLO26-M COCO model exported to ONNX; `ssdlite_mobilenet_v2_coco.onnx`
  is the TensorFlow Object Detection API SSDLite MobileNet v2 COCO model.
- Barlow and Barlow Condensed are by Jeremy Tribby, licensed under the SIL Open Font License.
- `beach.webp` and `dogs.webp` come from the author's onnx-wasm-perf-demo. The other sample
  photos are CC0 or public-domain images from Openverse (contributors: Matt Moloney, moonjazz,
  Kristin Hardwick, Ted Mielczarek, USDAgov).
- `web/server.js` and the base detector approach are adapted from the author's own
  onnx-wasm-perf-demo.

## License

MIT. See [LICENSE](LICENSE).
