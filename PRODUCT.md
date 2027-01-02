# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Users

Anyone who wants to try or train an object detector without installing anything: makers, students,
and developers toying with detection on their own images (screens, photos, anything).

## Product Purpose

A self-contained browser workbench for object detection: annotate boxes on images, train a small
custom detector in the browser, and run detectors on new images. Success is a first box drawn,
a model trained, and a fresh image detected without leaving the page.

## Positioning

Everything runs client side: inference through ONNX Runtime Web (WASM), training through a Rust
WASM kernel, with a tiny Node server only for shared state storage. A numpy oracle in
`python_ref/` proves browser training matches the reference implementation; Python is used
nowhere else.

## Operating Context

A local Node server (`web/server.js`, port 8765) holds shared state (`web/state/`: images,
dataset, model) so a phone and a desktop see the same dataset. Sample photos live in
`samples/photos/`.

## Capabilities and Constraints

- Base detectors work immediately with no training: LibreYOLO26m (COCO, 80 classes) exported to
  ONNX is the default, with SSDLite MobileNet v2 (COCO) as an alternative.
- Custom model, default: a trained head over frozen LibreYOLO26 proposals (SSDLite is the
  alternative proposal source): a small softmax classifier over 8×8 RGB patches trained in JS
  on annotated boxes plus background proposals. Experimental: `dect-nano`, a tiny grid detector
  (128x72 input, 6.2k params) trained from scratch in-browser by the WASM kernel.
- Classes are user-defined (up to 64); drawing the first box with no classes defined creates a
  class named `object`.
- Detect defaults to a base detector on every load; a trained custom model is a manual choice in
  the detector select.
- Works on desktop and touch devices: the annotation editor supports mouse, pen and touch.
- Boxes only for the custom model (no masks). No CDN, no runtime network calls.

## Brand Commitments

Name: `dect`. Interface is a field-marking kit, not a showcase: hi-vis yellow shell, ink-black
rules and type, paper sheets, one signal-orange mark; mobile first, driven by a thumb.

## Evidence on Hand

Sample photos: `samples/photos/` (10). Models: `web/public/model/` (libreyolo26m.onnx,
ssdlite_mobilenet_v2_coco.onnx), `web/public/dect_wasm.wasm`. Dataset/model state: `web/state/`.

## Product Principles

1. Base detectors work on first load; training is optional, never a gate.
2. The browser is the runtime: inference, training and state conversion happen client side.
3. It should work with a finger, not just a mouse.
4. The Python reference is the only oracle; no Python in server, build or app code.

## Accessibility & Inclusion

Keyboard-operable controls, focus-visible rings, live regions on async status text; functional
text at 12px or larger; 44px touch targets on phones.
