#!/usr/bin/env python3
"""Make LibreYOLO26m's ONNX graph runnable on the ORT WebGPU EP.

ONNX Runtime Web's WebGPU MaxPool kernel rejects `ceil_mode=1`. The shipped
LibreYOLO26m export has one such node (`/backbone/net/stem/pool/MaxPool`: 2x2,
stride 1, pad 0, on a 321x321 feature map). With stride 1 the ceil-mode and
floor-mode output shapes are identical, so switching `ceil_mode` to 0 is
semantically a no-op and produces the same tensor.

This script rewrites the model in place (or to `--out`), then verifies on CPU
with onnxruntime that the patched graph produces bit-identical outputs to the
original on a deterministic input.

Usage:
    python3 scripts/patch_webgpu_model.py \
        --model web/public/model/libreyolo26m.onnx

Requires: onnx, numpy, onnxruntime (CPU is enough; onnxruntime is only used
for the numerical check and can be skipped with --no-verify).
"""
import argparse
import sys

import numpy as np
import onnx
from onnx import helper


def patch(model):
    patched = []
    for node in model.graph.node:
        if node.op_type != "MaxPool":
            continue
        attrs = {a.name: helper.get_attribute_value(a) for a in node.attribute}
        if not attrs.get("ceil_mode", 0):
            continue
        strides = list(attrs.get("strides", [1] * len(attrs.get("kernel_shape", []))))
        if any(s != 1 for s in strides):
            raise SystemExit(
                f"refusing to patch {node.name}: stride {strides} != 1, "
                "ceil_mode=0 would change the output shape"
            )
        for attr in node.attribute:
            if attr.name == "ceil_mode":
                attr.i = 0
                break
        patched.append(
            {
                "name": node.name,
                "kernel_shape": attrs.get("kernel_shape"),
                "strides": strides,
                "pads": attrs.get("pads"),
            }
        )
    return patched


def verify(original_path, patched_bytes, out_path):
    import os
    import tempfile

    import onnxruntime as ort

    def run(path):
        sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        inp = sess.get_inputs()[0]
        shape = [d if isinstance(d, int) else 1 for d in inp.shape]
        rng = np.random.default_rng(0)
        x = (rng.random(shape, dtype=np.float32) * 255).astype(np.float32)
        return sess.run(None, {inp.name: x}), [o.name for o in sess.get_outputs()]

    out_a, names_a = run(original_path)
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = os.path.join(tmp, "patched.onnx")
        with open(tmp_path, "wb") as f:
            f.write(patched_bytes)
        out_b, names_b = run(tmp_path)
    if names_a != names_b:
        raise SystemExit(f"output names differ: {names_a} vs {names_b}")
    max_diff = 0.0
    for a, b in zip(out_a, out_b):
        if a.shape != b.shape:
            raise SystemExit(f"output shape differs: {a.shape} vs {b.shape}")
        max_diff = max(max_diff, float(np.max(np.abs(a.astype(np.float64) - b.astype(np.float64)))))
    print(f"numerical check on CPU: max |original - patched| = {max_diff:.3e}")
    if max_diff != 0.0:
        raise SystemExit("patched model outputs differ from the original")
    return out_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="web/public/model/libreyolo26m.onnx")
    ap.add_argument("--out", default=None)
    ap.add_argument("--no-verify", action="store_true")
    args = ap.parse_args()

    out_path = args.out or args.model
    model = onnx.load(args.model)
    patched = patch(model)
    if not patched:
        print("no ceil_mode MaxPool nodes to patch; model left unchanged")
        return
    data = model.SerializeToString()
    print(f"patched {len(patched)} MaxPool node(s):")
    for p in patched:
        print(f"  {p['name']}: kernel={p['kernel_shape']} strides={p['strides']} pads={p['pads']} ceil_mode 1 -> 0")
    if not args.no_verify:
        out_path = verify(args.model, data, out_path)
    with open(out_path, "wb") as f:
        f.write(data)
    print(f"wrote {out_path} ({len(data)} bytes)")


if __name__ == "__main__":
    sys.exit(main())
