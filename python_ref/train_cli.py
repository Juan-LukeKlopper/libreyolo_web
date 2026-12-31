#!/usr/bin/env python3
"""Reference CLI: retrain the site dataset with the numpy reference.

Reads ``<state>/dataset.json`` (and the image files it references, decoded
with PIL), splits with the contract rule (sort ids, ``i % 5 == 0`` -> val),
resizes via the contract bilinear formula, builds targets, trains the
dect-nano numpy reference on the train split (shuffle per contract, Adam,
same defaults as the browser), evaluates the val split after each epoch and
writes a ``model.json`` in the browser's format::

    {
      "classes": [...], "n_classes": C, "seed": S, "epochs": E, "lr": LR,
      "batch": B, "weight_count": weight_count(C),
      "weights_b64": "<standard base64 of little-endian f64 bytes>",
      "loss": [per-epoch mean train loss (batch losses weighted by batch size, divided by number of train images), ...],
      "val_loss": [per-epoch eval_loss over the val split; 0 when no val, ...],
      "split": {"train": [ids...], "val": [ids...]},
      "created": "YYYY-MM-DDTHH:MM:SS.mmmZ"
    }

Reference usage only: verify a browser-trained model / produce the oracle
weights and loss curves for the same dataset + seed + epochs + batch + lr.
The browser (web/src/train.ts) trains on the train split only, evaluates val
at epoch end, reports the batch-size-weighted mean of the epoch's train losses
as ``loss[epoch]`` and 0 as ``val_loss[epoch]`` when there is no val split;
this CLI mirrors that exactly (same data order, split, shuffle stream and
per-image resize/target preprocessing).

Example:
    .venv/bin/python python_ref/train_cli.py \
        --state /home/jl/dect/web/state --epochs 30 --seed 0 --batch 8 \
        --lr 0.001 --out /home/jl/dect/web/state/model_ref.json
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

import dect_ref as R  # noqa: E402


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _load_rgb(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        arr = np.asarray(im.convert("RGB"), dtype=np.uint8)
    return np.ascontiguousarray(arr)


def load_and_prepare(state_dir: Path):
    ds_path = state_dir / "dataset.json"
    if not ds_path.exists():
        raise SystemExit(f"dataset not found: {ds_path}")
    dataset = json.loads(ds_path.read_text(encoding="utf-8"))
    classes = list(dataset.get("classes", []))
    images = list(dataset.get("images", []))
    if not classes:
        raise SystemExit("dataset has no classes")
    if not images:
        raise SystemExit("dataset has no images")
    n_classes = len(classes)

    prepared: dict[str, dict] = {}
    for entry in images:
        iid = str(entry["id"])
        if iid in prepared:
            raise SystemExit(f"duplicate image id in dataset: {iid}")
        rel = str(entry.get("file", ""))
        img_path = state_dir / rel
        if not img_path.exists():
            raise SystemExit(f"image file missing for id {iid}: {img_path}")
        rgb = _load_rgb(img_path)
        hin, win = int(rgb.shape[0]), int(rgb.shape[1])
        w = int(entry.get("w") or win)
        h = int(entry.get("h") or hin)
        if (w, h) != (win, hin):
            print(
                f"warning: {iid} dataset size {w}x{h} != file size {win}x{hin}; "
                f"boxes normalized by dataset w/h, resize uses file size",
                file=sys.stderr,
            )
        chw = R.resize_bilinear(rgb, win, hin)
        tgt = R.build_targets(entry.get("boxes", []), img_w=float(w), img_h=float(h),
                              n_classes=n_classes)
        prepared[iid] = {"entry": entry, "chw": chw, "target": tgt}
    return classes, n_classes, images, prepared


def stack_split(ids, prepared):
    if not ids:
        return (np.zeros((0, 3, R.INPUT_H, R.INPUT_W), dtype=np.float64), [])
    imgs = np.stack([prepared[i]["chw"] for i in ids]).astype(np.float64)
    targets = [prepared[i]["target"] for i in ids]
    return imgs, targets


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="dect-nano numpy reference trainer (site dataset)")
    ap.add_argument("--state", default=str(ROOT / "web" / "state"),
                    help="state directory containing dataset.json + images/")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--out", default=None,
                    help="output model.json path (default: <state>/model_ref.json)")
    args = ap.parse_args(argv)

    state_dir = Path(args.state)
    out_path = Path(args.out) if args.out else state_dir / "model_ref.json"
    if args.epochs < 0:
        raise SystemExit("--epochs must be >= 0")
    if args.batch < 1:
        raise SystemExit("--batch must be >= 1")

    classes, n_classes, images, prepared = load_and_prepare(state_dir)
    split = R.split_train_val(images)
    train_ids = [str(e["id"]) for e in split["train"]]
    val_ids = [str(e["id"]) for e in split["val"]]
    if not train_ids:
        raise SystemExit(
            "no training images after split (need at least 2 images; "
            "same rule as web/src/train.ts)"
        )

    train_imgs, train_targets = stack_split(train_ids, prepared)
    val_imgs, val_targets = stack_split(val_ids, prepared)

    print(f"dataset: {len(images)} images, {n_classes} classes "
          f"(train={len(train_ids)}, val={len(val_ids)})")
    print(f"params: epochs={args.epochs} seed={args.seed} batch={args.batch} "
          f"lr={args.lr} weight_count={R.weight_count(n_classes)}")

    res = R.train_model(
        train_imgs, train_targets, n_classes,
        seed=int(args.seed), epochs=int(args.epochs),
        batch=int(args.batch), lr=float(args.lr),
        val_imgs=val_imgs if val_ids else None,
        val_targets=val_targets if val_ids else None,
    )
    epoch_losses = res["epoch_losses"]
    val_losses = res["val_losses"]
    weights = np.asarray(res["weights"], dtype=np.float64)
    assert weights.size == R.weight_count(n_classes)

    for e in range(len(epoch_losses)):
        vl = val_losses[e] if e < len(val_losses) else float("nan")
        print(f"epoch {e + 1}/{len(epoch_losses)} loss={epoch_losses[e]:.6f} "
              f"val_loss={vl:.6f}")

    now = datetime.now(timezone.utc)
    created = now.strftime("%Y-%m-%dT%H:%M:%S.") + f"{now.microsecond // 1000:03d}Z"
    model = {
        "classes": classes,
        "n_classes": n_classes,
        "seed": int(args.seed),
        "epochs": int(args.epochs),
        "lr": float(args.lr),
        "batch": int(args.batch),
        "weight_count": int(R.weight_count(n_classes)),
        "weights_b64": base64.b64encode(
            np.ascontiguousarray(weights, dtype="<f8").tobytes()
        ).decode("ascii"),
        "loss": [float(v) for v in epoch_losses],
        "val_loss": [float(v) for v in val_losses],
        "split": {"train": train_ids, "val": val_ids},
        "created": created,
    }
    _atomic_write(out_path, json.dumps(model, separators=(",", ":")))
    print(f"wrote {out_path} (weight_count={model['weight_count']}, "
          f"weights_b64={len(model['weights_b64'])} chars)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
