#!/usr/bin/env python3
"""Parity check: numpy reference (dect_ref.py) vs Rust WASM + JS resize.

Builds a deterministic fixture in-process (3 random 128x72 images, 2 classes,
a few normalized boxes per image), runs the numpy reference for 3 epochs
(batch 2, lr 1e-3, seed 0, per-contract shuffle), then invokes::

    node python_ref/run_wasm_parity.mjs train <fixture.json> <out.json> --wasm <wasm>

and compares per-step losses and final weights (f32 kernel vs f64 reference,
assert max |delta| <= 1e-4).

Also checks bilinear resize parity: decodes
samples/photos/sample-03.webp via PIL to RGB, computes
dect_ref.resize_bilinear, runs the JS resizeBilinear through the same node
script in "resize" mode, and asserts max |delta| <= 1e-12.

Exit codes: 0 = PASS, 1 = FAIL (diagnostics printed), 2 = SKIPPED because
web/public/dect_wasm.wasm does not exist yet (resize parity still runs; rerun
after the Rust agent builds the wasm).
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

import dect_ref as R  # noqa: E402

DEFAULT_WASM = ROOT / "web" / "public" / "dect_wasm.wasm"
SAMPLE_IMAGE = ROOT / "samples" / "photos" / "sample-03.webp"
RUNNER = HERE / "run_wasm_parity.mjs"

# The kernel now computes in f32 (NHWC + f32x4 SIMD); the numpy reference stays
# f64. After 6 Adam steps the observed drift is ~1e-7 on losses and ~2e-6 on
# weights, so these tolerances keep a wide margin while still failing on any
# real math regression.
LOSS_TOL = 1e-4
WEIGHT_TOL = 1e-4
RESIZE_TOL = 1e-12


def find_node() -> str:
    env = os.environ.get("NODE")
    if env:
        return env
    for cand in ("/usr/bin/node", shutil.which("node")):
        if cand and Path(cand).exists():
            return cand
    return "node"


def run_node(mode: str, fixture_path: Path, out_path: Path, wasm_path: Path | None = None):
    cmd = [find_node(), str(RUNNER), mode, str(fixture_path), str(out_path)]
    if wasm_path is not None:
        cmd += ["--wasm", str(wasm_path)]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    if proc.returncode != 0:
        raise RuntimeError(
            f"node {mode} runner failed (exit {proc.returncode})\n"
            f"cmd: {' '.join(cmd)}\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
        )
    if not out_path.exists():
        raise RuntimeError(f"node {mode} runner produced no output file ({out_path})")
    return json.loads(out_path.read_text())


# ------------------------------------------------------------------ fixtures
def build_train_fixture():
    """Deterministic training fixture + numpy reference result."""
    rng = np.random.default_rng(123)
    imgs = rng.random((3, 3, R.INPUT_H, R.INPUT_W)).astype(np.float64)

    # Normalized boxes (x1,y1,x2,y2 in [0,1]); image 2 exercises the centre
    # collision skip rule (box 2 collides with box 0) and the w/h lower clamp
    # (tiny box).
    boxes = [
        [
            {"cls": 0, "x1": 0.10, "y1": 0.10, "x2": 0.40, "y2": 0.55},
            {"cls": 1, "x1": 0.52, "y1": 0.35, "x2": 0.90, "y2": 0.80},
        ],
        [
            {"cls": 1, "x1": 0.18, "y1": 0.22, "x2": 0.46, "y2": 0.62},
            {"cls": 0, "x1": 0.60, "y1": 0.05, "x2": 0.98, "y2": 0.50},
        ],
        [
            {"cls": 0, "x1": 0.30, "y1": 0.30, "x2": 0.60, "y2": 0.60},
            {"cls": 1, "x1": 0.12, "y1": 0.55, "x2": 0.36, "y2": 0.90},
            {"cls": 0, "x1": 0.42, "y1": 0.42, "x2": 0.48, "y2": 0.48},  # same cell as box 0
            {"cls": 1, "x1": 0.70, "y1": 0.70, "x2": 0.700000001, "y2": 0.75},  # tiny w
        ],
    ]
    n_classes = 2
    targets = [
        R.build_targets(boxes[i], img_w=1.0, img_h=1.0, n_classes=n_classes)
        for i in range(3)
    ]

    seed = 0
    epochs = 3
    batch = 2
    lr = 1e-3
    res = R.train_model(imgs, targets, n_classes, seed=seed, epochs=epochs,
                        batch=batch, lr=lr)

    fixture = {
        "seed": seed,
        "n_classes": n_classes,
        "epochs": epochs,
        "batch": batch,
        "lr": lr,
        "images_b64": [
            base64.b64encode(np.ascontiguousarray(im, dtype="<f8").tobytes()).decode("ascii")
            for im in imgs
        ],
        "targets": [
            {
                "obj": [float(v) for v in t["obj"].tolist()],
                "cls": [int(v) for v in t["cls"].tolist()],
                "box": [float(v) for v in t["box"].tolist()],
            }
            for t in targets
        ],
    }
    return fixture, res


# --------------------------------------------------------------------- checks
def train_parity(wasm_path: Path, tmpdir: Path):
    fixture, res = build_train_fixture()
    ref_losses = np.asarray(res["step_losses"], dtype=np.float64)
    ref_weights = np.asarray(res["weights"], dtype=np.float64)

    fx_path = tmpdir / "train_fixture.json"
    out_path = tmpdir / "train_out.json"
    fx_path.write_text(json.dumps(fixture))

    problems: list[str] = []
    out = run_node("train", fx_path, out_path, wasm_path)

    js_losses = np.asarray(out["losses"], dtype=np.float64)
    js_weights = np.asarray(out["weights"], dtype=np.float64)

    print(f"train: {len(ref_losses)} reference steps "
          f"(epochs={fixture['epochs']}, batch={fixture['batch']}, lr={fixture['lr']})")
    print(f"  ref losses: {[float(f'{v:.8g}') for v in ref_losses]}")
    print(f"  wasm losses: {[float(f'{v:.8g}') for v in js_losses]}")

    if js_losses.size != ref_losses.size:
        problems.append(
            f"loss count mismatch: wasm {js_losses.size} vs ref {ref_losses.size}"
        )
    if js_weights.size != ref_weights.size:
        problems.append(
            f"weight count mismatch: wasm {js_weights.size} vs ref {ref_weights.size}"
        )

    max_dloss = float("nan")
    max_dw = float("nan")
    if not problems:
        if not np.all(np.isfinite(js_losses)) or not np.all(np.isfinite(js_weights)):
            problems.append("wasm output contains non-finite values")
        max_dloss = float(np.max(np.abs(js_losses - ref_losses)))
        max_dw = float(np.max(np.abs(js_weights - ref_weights)))
        print(f"  max |dLoss|    = {max_dloss:.6e}")
        print(f"  max |dWeights| = {max_dw:.6e}")
        if not (max_dloss <= LOSS_TOL):
            problems.append(f"max |dLoss| {max_dloss:.6e} > tol {LOSS_TOL:g}")
        if not (max_dw <= WEIGHT_TOL):
            problems.append(f"max |dWeights| {max_dw:.6e} > tol {WEIGHT_TOL:g}")

    return problems, max_dloss, max_dw


def resize_parity(tmpdir: Path):
    problems: list[str] = []
    with Image.open(SAMPLE_IMAGE) as im:
        rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
    Hin, Win = int(rgb.shape[0]), int(rgb.shape[1])
    rgb = np.ascontiguousarray(rgb)
    ref_chw = R.resize_bilinear(rgb, Win, Hin)

    fixture = {
        "w": Win,
        "h": Hin,
        "rgb_b64": base64.b64encode(rgb.tobytes()).decode("ascii"),
    }
    fx_path = tmpdir / "resize_fixture.json"
    out_path = tmpdir / "resize_out.json"
    fx_path.write_text(json.dumps(fixture))

    out = run_node("resize", fx_path, out_path)
    js_chw = np.asarray(out["chw"], dtype=np.float64)
    if js_chw.size != ref_chw.size:
        problems.append(
            f"resize output size mismatch: js {js_chw.size} vs ref {ref_chw.size}"
        )
        return problems, float("nan")
    js_chw = js_chw.reshape(ref_chw.shape)
    if not np.all(np.isfinite(js_chw)):
        problems.append("resize output contains non-finite values")
    max_dr = float(np.max(np.abs(js_chw - ref_chw)))
    print(f"resize: {SAMPLE_IMAGE.name} {Win}x{Hin} -> 128x72 CHW")
    print(f"  max |dResize| = {max_dr:.6e}")
    if not (max_dr <= RESIZE_TOL):
        problems.append(f"max |dResize| {max_dr:.6e} > tol {RESIZE_TOL:g}")
    return problems, max_dr


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="dect numpy<->WASM parity check")
    ap.add_argument("--wasm", default=os.environ.get("DECT_WASM", str(DEFAULT_WASM)),
                    help="path to dect_wasm.wasm (default: web/public/dect_wasm.wasm)")
    args = ap.parse_args(argv)
    wasm_path = Path(args.wasm)

    tmpdir = Path(tempfile.mkdtemp(prefix="dect_parity_"))
    failures: list[str] = []
    try:
        wasm_ok = wasm_path.exists()
        if not wasm_ok:
            print(f"SKIP: wasm not found at {wasm_path}")
            print("      (another agent builds it via scripts/build_wasm.sh; "
                  "resize parity still runs; re-run this script afterwards)")
        else:
            try:
                problems, max_dl, max_dw = train_parity(wasm_path, tmpdir)
                if problems:
                    print("TRAIN PARITY: FAIL")
                    failures.extend(f"train: {p}" for p in problems)
                else:
                    print(f"TRAIN PARITY: PASS (max |dLoss|={max_dl:.3e}, "
                          f"max |dWeights|={max_dw:.3e}, tol={WEIGHT_TOL:g})")
            except Exception as exc:  # noqa: BLE001 - report diagnostics, fail
                print(f"TRAIN PARITY: FAIL ({type(exc).__name__}: {exc})")
                failures.append(f"train: {exc}")

        try:
            problems_r, max_dr = resize_parity(tmpdir)
            if problems_r:
                print("RESIZE PARITY: FAIL")
                failures.extend(f"resize: {p}" for p in problems_r)
            else:
                print(f"RESIZE PARITY: PASS (max |dResize|={max_dr:.3e}, "
                      f"tol={RESIZE_TOL:g})")
        except Exception as exc:  # noqa: BLE001
            print(f"RESIZE PARITY: FAIL ({type(exc).__name__}: {exc})")
            failures.append(f"resize: {exc}")
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)

    if failures:
        print("FAIL: " + "; ".join(failures))
        return 1
    if not wasm_path.exists():
        print("OVERALL: SKIPPED — wasm missing; resize parity passed. "
              "Re-run after web/public/dect_wasm.wasm is built.")
        return 2
    print("PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
