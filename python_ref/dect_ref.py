"""dect-nano reference implementation (pure numpy, float64).

This module is the Python correctness oracle for the ``dect`` project. It
implements the exact math of CONTRACT.md section 1:

* xorshift32 PRNG + Glorot-uniform init (layer order conv1/conv2/conv3/head)
* 3x3/stride-2/pad-1 convs + ReLU, 1x1 head, CHW 128x72 RGB input (/255)
* target building from annotations
* BCE objectness + softmax CE + weighted L1 on sigmoid(box) losses/gradients
* Adam optimizer (global step t)
* seeded Fisher-Yates shuffle (separate RNG stream continuing across epochs)
* split rule (sort ids, i % 5 == 0 -> val)
* bilinear pixel-centre resize and decode + per-class NMS

Python is allowed ONLY inside ``python_ref/`` in this project; nothing outside
this directory may import this module (except the sibling parity/CLI scripts).

Weight vector layout (flat float64, exact order)::

    W1 [8][3][3][3]   216
    b1 [8]              8
    W2 [16][8][3][3] 1152
    b2 [16]            16
    W3 [32][16][3][3] 4608
    b3 [32]            32
    Wh [5+C][32]     32*(5+C)
    bh [5+C]          5+C

    weight_count(C) = 6032 + 33 * (5 + C)     (C = 2 -> 6263)
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np

# ----------------------------------------------------------------- constants
INPUT_W = 128          # input image width
INPUT_H = 72           # input image height
INPUT_CHW = 3 * INPUT_H * INPUT_W   # 27648 floats per image
GRID_W = 16
GRID_H = 9
NUM_CELLS = GRID_W * GRID_H         # 144
BOX_CH = 4                          # tx, ty, tw, th
BOX_VEC = NUM_CELLS * BOX_CH        # 576
BASE_CHANNELS = 5                   # obj_logit + tx, ty, tw, th
NUM_WEIGHTS_BASE = 6032             # W1+b1+W2+b2+W3+b3
TAIL_CHANNELS = 33                  # (32 + 1) per output channel (Wh + bh)


# --------------------------------------------------------------------- PRNG
class XorShift32:
    """xorshift32 exactly as in CONTRACT.md section 1.

    ``state = u32(seed); if state == 0: state = 0x1F123BB5``
    ``x ^= (x << 13) & 0xffffffff; x ^= x >> 17; x ^= (x << 5) & 0xffffffff``
    """

    __slots__ = ("state",)

    def __init__(self, seed: int):
        s = int(seed) & 0xFFFFFFFF
        if s == 0:
            s = 0x1F123BB5
        self.state = s

    def next_u32(self) -> int:
        x = self.state
        x ^= (x << 13) & 0xFFFFFFFF
        x ^= x >> 17
        x ^= (x << 5) & 0xFFFFFFFF
        x &= 0xFFFFFFFF
        self.state = x
        return x

    # convenience aliases
    next = next_u32

    def u(self) -> float:
        """Uniform float in [0, 1): next() / 2**32."""
        return self.next_u32() / 4294967296.0


def make_shuffle_rng(seed: int) -> XorShift32:
    """Shuffle RNG: ``state = u32(seed) ^ 0xA5A5A5A5`` (0 -> 0x1F123BB5)."""
    return XorShift32((int(seed) & 0xFFFFFFFF) ^ 0xA5A5A5A5)


def shuffle_indices(n: int, rng: XorShift32) -> list[int]:
    """One Fisher-Yates shuffle epoch (``i = n-1 .. 1``, ``j = next() % (i+1)``).

    The RNG stream is NOT reset: callers keep the same ``rng`` across epochs.
    """
    arr = list(range(n))
    for i in range(n - 1, 0, -1):
        j = rng.next_u32() % (i + 1)
        arr[i], arr[j] = arr[j], arr[i]
    return arr


# ------------------------------------------------------------ weight layout
def weight_count(n_classes: int) -> int:
    """Number of f64 weights for a model with ``n_classes`` classes."""
    return NUM_WEIGHTS_BASE + TAIL_CHANNELS * (BASE_CHANNELS + int(n_classes))


def n_classes_from_weights(n: int) -> int:
    """Recover ``C`` from a flat weight-vector length (inverse of weight_count)."""
    n = int(n)
    if n < NUM_WEIGHTS_BASE + TAIL_CHANNELS * BASE_CHANNELS:
        raise ValueError(f"weight vector too short: {n}")
    rem = n - NUM_WEIGHTS_BASE
    if rem % TAIL_CHANNELS != 0:
        raise ValueError(f"weight vector length {n} is not valid for dect-nano")
    nc = rem // TAIL_CHANNELS
    if nc < BASE_CHANNELS or nc > BASE_CHANNELS + 64:
        raise ValueError(f"weight vector length {n} implies unsupported n_classes={nc - BASE_CHANNELS}")
    return nc - BASE_CHANNELS


def _unpack(weights: np.ndarray, n_classes: int | None = None):
    """Return views (W1,b1,W2,b2,W3,b3,Wh,bh) into the flat weight vector."""
    w = np.ascontiguousarray(weights, dtype=np.float64).reshape(-1)
    if n_classes is None:
        n_classes = n_classes_from_weights(w.size)
    n_classes = int(n_classes)
    expected = weight_count(n_classes)
    if w.size != expected:
        raise ValueError(
            f"weights length {w.size} != weight_count({n_classes}) == {expected}"
        )
    nc = BASE_CHANNELS + n_classes
    o = 0
    W1 = w[o:o + 216].reshape(8, 3, 3, 3); o += 216
    b1 = w[o:o + 8]; o += 8
    W2 = w[o:o + 1152].reshape(16, 8, 3, 3); o += 1152
    b2 = w[o:o + 16]; o += 16
    W3 = w[o:o + 4608].reshape(32, 16, 3, 3); o += 4608
    b3 = w[o:o + 32]; o += 32
    Wh = w[o:o + 32 * nc].reshape(nc, 32); o += 32 * nc
    bh = w[o:o + nc]; o += nc
    assert o == expected == w.size
    return W1, b1, W2, b2, W3, b3, Wh, bh


# --------------------------------------------------------------------- init
def init(seed: int, n_classes: int) -> np.ndarray:
    """Glorot-uniform init in layer order conv1, conv2, conv3, head.

    Draws all weights of a layer in ``[oc][ic][ky][kx]`` order with a single
    xorshift32 stream seeded by ``seed``; biases are zero and draw no RNG.
    Returns a fresh 1-D float64 weight vector of length ``weight_count(C)``.
    """
    n_classes = int(n_classes)
    if n_classes < 1 or n_classes > 64:
        raise ValueError(f"n_classes must be in 1..64, got {n_classes}")
    rng = XorShift32(seed)
    nc = BASE_CHANNELS + n_classes
    w = np.zeros(weight_count(n_classes), dtype=np.float64)
    off = 0
    # (cout, cin, k) in layer order; head is 1x1
    for cin, cout, k in ((3, 8, 3), (8, 16, 3), (16, 32, 3), (32, nc, 1)):
        fan_in = cin * k * k
        fan_out = cout * k * k
        limit = math.sqrt(6.0 / (fan_in + fan_out))
        count = cout * cin * k * k
        for i in range(count):
            w[off + i] = (2.0 * rng.u() - 1.0) * limit
        off += count
        # bias: zeros, no RNG draw
        off += cout
    assert off == w.size
    return w


# ------------------------------------------------------------ conv / head fwd
def _out_dim(n_in: int, k: int = 3, stride: int = 2, pad: int = 1) -> int:
    return (n_in + 2 * pad - k) // stride + 1


def _range_for_k(ky: int, n_out: int, n_in: int):
    """Valid output range [y0, y1) and input slice params for kernel tap ky.

    Maps output y -> input iy = 2*y - 1 + ky (stride 2, pad 1, k 3).
    Returns (y0, y1, i0, i1) with input indices i0, i0+2, ... < i1.
    """
    y0 = 0
    while y0 < n_out and 2 * y0 - 1 + ky < 0:
        y0 += 1
    y1 = n_out
    while y1 > y0 and 2 * (y1 - 1) - 1 + ky > n_in - 1:
        y1 -= 1
    if y1 <= y0:
        return 0, 0, 0, 0
    i0 = 2 * y0 - 1 + ky
    i1 = 2 * (y1 - 1) - 1 + ky + 1
    return y0, y1, i0, i1


def _conv_forward(inp: np.ndarray, W: np.ndarray, b: np.ndarray, relu: bool = True):
    """3x3 stride-2 pad-1 conv (with optional ReLU).

    ``acc = b[oc] + sum_{ic,ky,kx} in[ic][2y-1+ky][2x-1+kx] * W[oc][ic][ky][kx]``
    with zero padding / OOB = 0. Summation order is ic -> ky -> kx, matching a
    scalar reference loop, so results are bit-identical to that loop.

    Returns ``(output, pre_activation)`` (same array when relu=False).
    """
    cin, hin, win = inp.shape
    cout = W.shape[0]
    hout = _out_dim(hin)
    wout = _out_dim(win)
    acc = np.empty((cout, hout, wout), dtype=np.float64)
    acc[:] = b[:, None, None]
    yr = [_range_for_k(ky, hout, hin) for ky in range(3)]
    xr = [_range_for_k(kx, wout, win) for kx in range(3)]
    for ic in range(cin):
        for ky in range(3):
            y0, y1, i0, i1 = yr[ky]
            if y1 <= y0:
                continue
            ys = slice(y0, y1)
            iys = slice(i0, i1, 2)
            for kx in range(3):
                x0, x1, j0, j1 = xr[kx]
                if x1 <= x0:
                    continue
                xs = slice(x0, x1)
                ixs = slice(j0, j1, 2)
                acc[:, ys, xs] += (
                    inp[ic, iys, ixs][None, :, :] * W[:, ic, ky, kx][:, None, None]
                )
    if relu:
        out = np.where(acc > 0.0, acc, 0.0)
        return out, acc
    return acc, acc


def _head_forward(h: np.ndarray, Wh: np.ndarray, bh: np.ndarray) -> np.ndarray:
    """1x1 head: out[oc,y,x] = bh[oc] + sum_ic h[ic,y,x] * Wh[oc,ic]."""
    nc = Wh.shape[0]
    out = np.empty((nc, h.shape[1], h.shape[2]), dtype=np.float64)
    out[:] = bh[:, None, None]
    for ic in range(h.shape[0]):
        out += Wh[:, ic][:, None, None] * h[ic][None, :, :]
    return out


def _forward_cached(weights, img_chw, n_classes=None):
    """Forward one image, returning ``(out, cache)`` for backprop."""
    W1, b1, W2, b2, W3, b3, Wh, bh = _unpack(weights, n_classes)
    img = np.ascontiguousarray(img_chw, dtype=np.float64).reshape(3, INPUT_H, INPUT_W)
    h1, pre1 = _conv_forward(img, W1, b1, relu=True)
    h2, pre2 = _conv_forward(h1, W2, b2, relu=True)
    h3, pre3 = _conv_forward(h2, W3, b3, relu=True)
    out = _head_forward(h3, Wh, bh)
    return out, (img, h1, h2, h3, pre1, pre2, pre3, Wh)


def forward_shaped(weights, img_chw, n_classes=None) -> np.ndarray:
    """Forward pass; returns ``(NC, 9, 16)`` float64 (NC = 5 + C)."""
    out, _ = _forward_cached(weights, img_chw, n_classes)
    return out


def forward(weights, img_chw, n_classes=None) -> np.ndarray:
    """Forward pass; returns flat ``(NC * 144,)`` in ``out[(oc*9+y)*16+x]`` layout."""
    return forward_shaped(weights, img_chw, n_classes).reshape(-1)


# ----------------------------------------------------------------- targets
def _clamp(x: float, lo: float, hi: float) -> float:
    if x < lo:
        return lo
    if x > hi:
        return hi
    return x


def build_targets(boxes: Sequence[Any], img_w: float = 1.0, img_h: float = 1.0,
                  n_classes: int | None = None) -> dict[str, np.ndarray]:
    """Build per-image grid targets from boxes (CONTRACT.md section 1 Targets).

    ``boxes`` is a sequence of mappings ``{cls,x1,y1,x2,y2}`` or 5-tuples
    ``(cls,x1,y1,x2,y2)`` in original pixel coordinates. ``img_w``/``img_h``
    convert them to normalized coordinates; pass 1.0/1.0 for boxes that are
    already normalized to [0, 1].

    Returns ``{'obj': f64[144], 'cls': i32[144] (-1 = none), 'box': f64[576]}``.
    Boxes are processed in annotation order; if a box's centre cell is already
    occupied (``obj[c] == 1``) it is skipped (first annotation wins).
    """
    obj = np.zeros(NUM_CELLS, dtype=np.float64)
    cls = np.full(NUM_CELLS, -1, dtype=np.int32)
    box = np.zeros(BOX_VEC, dtype=np.float64)
    iw = float(img_w)
    ih = float(img_h)
    for b in boxes:
        if isinstance(b, Mapping):
            c = int(b["cls"])
            x1 = float(b["x1"]); y1 = float(b["y1"])
            x2 = float(b["x2"]); y2 = float(b["y2"])
        else:
            c, x1, y1, x2, y2 = b
            c = int(c)
            x1 = float(x1); y1 = float(y1); x2 = float(x2); y2 = float(y2)
        if n_classes is not None and (c < 0 or c >= int(n_classes)):
            raise ValueError(f"box class {c} out of range for n_classes={n_classes}")
        cx = (x1 + x2) / 2.0 / iw
        cy = (y1 + y2) / 2.0 / ih
        bw = (x2 - x1) / iw
        bh_ = (y2 - y1) / ih
        gx = int(math.floor(cx * 16.0))
        gx = 0 if gx < 0 else (15 if gx > 15 else gx)
        gy = int(math.floor(cy * 9.0))
        gy = 0 if gy < 0 else (8 if gy > 8 else gy)
        cell = gy * GRID_W + gx
        if obj[cell] == 1.0:
            continue
        obj[cell] = 1.0
        cls[cell] = c
        tx = _clamp(cx * 16.0 - gx, 0.0, 1.0)
        ty = _clamp(cy * 9.0 - gy, 0.0, 1.0)
        tw = _clamp(bw, 1e-6, 1.0)
        th = _clamp(bh_, 1e-6, 1.0)
        base = 4 * cell
        box[base + 0] = tx
        box[base + 1] = ty
        box[base + 2] = tw
        box[base + 3] = th
    return {"obj": obj, "cls": cls, "box": box}


# ----------------------------------------------------------- losses / grads
def _sigmoid(x):
    """Numerically stable sigmoid for numpy arrays (no overflow warnings)."""
    e = np.exp(-np.abs(x))
    return np.where(x >= 0.0, 1.0 / (1.0 + e), e / (1.0 + e))


def _sigmoid_scalar(x: float) -> float:
    if x >= 0.0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)
    return e / (1.0 + e)


def _head_backward(dout: np.ndarray, h: np.ndarray, Wh: np.ndarray):
    """Backprop through the 1x1 head.

    dWh[oc,ic] = sum_{y,x} dout[oc,y,x]*h[ic,y,x]
    dh[ic,y,x] = sum_oc Wh[oc,ic]*dout[oc,y,x]
    dbh[oc] = sum_{y,x} dout[oc,y,x]
    """
    nc = Wh.shape[0]
    hh, ww = h.shape[1], h.shape[2]
    dh = np.zeros_like(h)
    for oc in range(nc):
        dh += Wh[oc][:, None, None] * dout[oc][None, :, :]
    dWh = np.zeros_like(Wh)
    dbh = np.zeros(nc, dtype=np.float64)
    for y in range(hh):
        for x in range(ww):
            dv = dout[:, y, x]
            dWh += np.outer(dv, h[:, y, x])
            dbh += dv
    return dh, dWh, dbh


def _conv_backward(dpost: np.ndarray, inp: np.ndarray, W: np.ndarray,
                   pre: np.ndarray, relu: bool = True):
    """Backprop through a 3x3 stride-2 pad-1 conv (+ ReLU mask).

    dW[oc,ic,ky,kx] = sum_{y,x} dpre[oc,y,x] * in[ic,2y-1+ky,2x-1+kx]
    db[oc] = sum_{y,x} dpre[oc,y,x]
    din[ic,iy,ix] = sum_{oc,ky,kx} dpre[oc,y,x] * W[oc,ic,ky,kx]
    """
    if relu:
        dpre = np.where(pre > 0.0, dpost, 0.0)
    else:
        dpre = dpost
    cout, cin, _, _ = W.shape
    hout, wout = dpre.shape[1], dpre.shape[2]
    hin, win = inp.shape[1], inp.shape[2]
    dW = np.zeros_like(W)
    din = np.zeros_like(inp)
    db = np.zeros(cout, dtype=np.float64)
    for y in range(hout):
        for x in range(wout):
            db += dpre[:, y, x]
    yr = [_range_for_k(ky, hout, hin) for ky in range(3)]
    xr = [_range_for_k(kx, wout, win) for kx in range(3)]
    for ic in range(cin):
        for ky in range(3):
            y0, y1, i0, i1 = yr[ky]
            if y1 <= y0:
                continue
            ys = slice(y0, y1)
            iys = slice(i0, i1, 2)
            for kx in range(3):
                x0, x1, j0, j1 = xr[kx]
                if x1 <= x0:
                    continue
                xs = slice(x0, x1)
                ixs = slice(j0, j1, 2)
                dpre_s = dpre[:, ys, xs]
                inp_s = inp[ic, iys, ixs][None, :, :]
                dW[:, ic, ky, kx] += np.sum(dpre_s * inp_s, axis=(1, 2))
                din[ic, iys, ixs] += np.sum(
                    dpre_s * W[:, ic, ky, kx][:, None, None], axis=0
                )
    return din, dW, db


def _run_batch(weights, n_classes, imgs, objs, cls, box, need_grad: bool):
    """Forward + loss (+ gradients) for a batch of N images.

    Returns ``loss`` if ``need_grad`` is False, else ``(loss, grad_vector)``.
    ``grad_vector`` has the same flat layout as the weight vector.
    Loss (CONTRACT.md section 1):
        L = sum(bce)/(N*144) + [P>0] ( sum(CE)/P + 5*sum|s-t|/P )
    where ``P`` is the total number of positive cells in the batch.
    """
    W1, b1, W2, b2, W3, b3, Wh, bh = _unpack(weights, n_classes)
    n_classes = int(n_classes)
    nc = BASE_CHANNELS + n_classes

    imgs_arr = np.asarray(imgs, dtype=np.float64)
    if imgs_arr.size == 0:
        if need_grad:
            return 0.0, np.zeros(weight_count(n_classes), dtype=np.float64)
        return 0.0
    imgs_arr = imgs_arr.reshape(-1, 3, INPUT_H, INPUT_W)
    N = imgs_arr.shape[0]
    objs_arr = np.asarray(objs, dtype=np.float64).reshape(N, NUM_CELLS)
    cls_arr = np.asarray(cls, dtype=np.int32).reshape(N, NUM_CELLS)
    box_arr = np.asarray(box, dtype=np.float64).reshape(N, BOX_VEC)

    P = float(objs_arr.sum())
    inv_ncells = 1.0 / float(N * NUM_CELLS)

    loss_obj = 0.0
    ce_sum = 0.0
    box_abs_sum = 0.0

    if need_grad:
        gW1 = np.zeros_like(W1); gb1 = np.zeros_like(b1)
        gW2 = np.zeros_like(W2); gb2 = np.zeros_like(b2)
        gW3 = np.zeros_like(W3); gb3 = np.zeros_like(b3)
        gWh = np.zeros_like(Wh); gbh = np.zeros_like(bh)

    for n in range(N):
        img = imgs_arr[n]
        h1, pre1 = _conv_forward(img, W1, b1, relu=True)
        h2, pre2 = _conv_forward(h1, W2, b2, relu=True)
        h3, pre3 = _conv_forward(h2, W3, b3, relu=True)
        out = _head_forward(h3, Wh, bh)

        t_obj = objs_arr[n]
        o = out[0].reshape(NUM_CELLS)
        abs_o = np.abs(o)
        bce = np.maximum(o, 0.0) - o * t_obj + np.log1p(np.exp(-abs_o))
        loss_obj += float(bce.sum()) * inv_ncells

        dout = np.zeros((nc, GRID_H, GRID_W), dtype=np.float64) if need_grad else None
        if need_grad:
            dout[0] = ((_sigmoid(o) - t_obj) * inv_ncells).reshape(GRID_H, GRID_W)

        if P > 0.0:
            pos = np.nonzero(t_obj > 0.5)[0]
            for ci in pos:
                c = int(ci)
                gy, gx = divmod(c, GRID_W)
                tc = int(cls_arr[n, c])
                if tc < 0 or tc >= n_classes:
                    raise ValueError(
                        f"positive cell {c} has invalid class target {tc} "
                        f"(n_classes={n_classes})"
                    )
                z = out[BASE_CHANNELS:, gy, gx]
                m = float(z.max())
                e = np.exp(z - m)
                pz = e / float(e.sum())
                pt = float(pz[tc])
                ce_sum += -math.log(pt) if pt > 0.0 else float("inf")

                r = out[1:5, gy, gx]
                s = _sigmoid(r)
                tb = box_arr[n, 4 * c:4 * c + 4]
                diff = s - tb
                box_abs_sum += float(np.abs(diff).sum())

                if need_grad:
                    dz = pz.copy()
                    dz[tc] -= 1.0
                    dout[BASE_CHANNELS:, gy, gx] += dz / P
                    ds = np.sign(diff) * s * (1.0 - s)
                    dout[1:5, gy, gx] += (5.0 / P) * ds

        if need_grad:
            dh3, dWh, dbh = _head_backward(dout, h3, Wh)
            dh2, dW3, db3 = _conv_backward(dh3, h2, W3, pre3, relu=True)
            dh1, dW2, db2 = _conv_backward(dh2, h1, W2, pre2, relu=True)
            _, dW1, db1 = _conv_backward(dh1, img, W1, pre1, relu=True)
            gW1 += dW1; gb1 += db1
            gW2 += dW2; gb2 += db2
            gW3 += dW3; gb3 += db3
            gWh += dWh; gbh += dbh

    loss = loss_obj
    if P > 0.0:
        loss += ce_sum / P + 5.0 * box_abs_sum / P

    if not need_grad:
        return float(loss)

    grad = np.concatenate([
        gW1.reshape(-1), gb1,
        gW2.reshape(-1), gb2,
        gW3.reshape(-1), gb3,
        gWh.reshape(-1), gbh,
    ])
    return float(loss), grad


def eval_loss(weights_or_state, imgs, objs, cls, box, n_classes: int | None = None) -> float:
    """Same loss as ``train_step`` but without gradients/update."""
    if isinstance(weights_or_state, TrainState):
        n_classes = weights_or_state.n_classes
        weights = weights_or_state.weights
    else:
        weights = weights_or_state
        if n_classes is None:
            n_classes = n_classes_from_weights(np.asarray(weights).size)
    return float(_run_batch(weights, n_classes, imgs, objs, cls, box, False))


# ---------------------------------------------------------------- Adam state
class TrainState:
    """Training state: flat weights, Adam ``m``/``v``, global step ``t``."""

    def __init__(self, weights, n_classes: int | None = None):
        w = np.array(weights, dtype=np.float64, copy=True).reshape(-1)
        if n_classes is None:
            n_classes = n_classes_from_weights(w.size)
        self.n_classes = int(n_classes)
        if w.size != weight_count(self.n_classes):
            raise ValueError(
                f"weights length {w.size} != weight_count({self.n_classes})"
            )
        self.weights = w
        self.m = np.zeros_like(w)
        self.v = np.zeros_like(w)
        self.t = 0

    def copy(self) -> "TrainState":
        s = TrainState(self.weights, self.n_classes)
        s.m = self.m.copy()
        s.v = self.v.copy()
        s.t = self.t
        return s


def make_state(weights, n_classes: int | None = None) -> TrainState:
    return TrainState(weights, n_classes)


def train_step(state: TrainState, imgs, objs, cls, box, lr: float) -> float:
    """One Adam step on a batch; returns the batch loss.

    ``imgs``: (N, 3, 72, 128) f64; ``objs``: (N, 144) f64; ``cls``: (N, 144) i32;
    ``box``: (N, 576) f64. ``t`` increments once per call (global).
    """
    loss, grad = _run_batch(state.weights, state.n_classes, imgs, objs, cls, box, True)
    state.m = 0.9 * state.m + 0.1 * grad
    state.v = 0.999 * state.v + 0.001 * grad * grad
    state.t += 1
    t = state.t
    mhat = state.m / (1.0 - 0.9 ** t)
    vhat = state.v / (1.0 - 0.999 ** t)
    state.weights -= lr * mhat / (np.sqrt(vhat) + 1e-8)
    return float(loss)


# --------------------------------------------------------------- split rule
def split_train_val(items: Sequence[Any]) -> dict[str, list]:
    """Sort by ``id`` (string compare); ``i % 5 == 0`` -> val, else train.

    Items may be mappings with an ``id`` key (dataset image entries) or plain
    strings. Returns ``{'train': [...], 'val': [...]}`` in sorted-id order.
    """
    def _id(it) -> str:
        return str(it["id"]) if isinstance(it, Mapping) else str(it)

    ordered = sorted(items, key=_id)
    train: list = []
    val: list = []
    for i, it in enumerate(ordered):
        if i % 5 == 0:
            val.append(it)
        else:
            train.append(it)
    return {"train": train, "val": val}


# ------------------------------------------------------------------ training
def _gather_batch(imgs_arr: np.ndarray, targets, idxs: Sequence[int]):
    """Stack a batch from the full ``(n,3,72,128)`` array + per-image targets."""
    n = len(idxs)
    if n == 0:
        return (np.zeros((0, 3, INPUT_H, INPUT_W), dtype=np.float64),
                np.zeros((0, NUM_CELLS), dtype=np.float64),
                np.zeros((0, NUM_CELLS), dtype=np.int32),
                np.zeros((0, BOX_VEC), dtype=np.float64))
    sub_imgs = np.ascontiguousarray(imgs_arr[list(idxs)], dtype=np.float64)
    objs = np.empty((n, NUM_CELLS), dtype=np.float64)
    clss = np.empty((n, NUM_CELLS), dtype=np.int32)
    boxes = np.empty((n, BOX_VEC), dtype=np.float64)
    for k, i in enumerate(idxs):
        t = targets[i]
        objs[k] = t["obj"]
        clss[k] = t["cls"]
        boxes[k] = t["box"]
    return sub_imgs, objs, clss, boxes


def run_training(state: TrainState, imgs, targets, seed: int = 0, epochs: int = 30,
                 batch: int = 8, lr: float = 1e-3,
                 val_imgs=None, val_targets=None) -> dict[str, Any]:
    """Train ``state`` with the exact browser loop (CONTRACT.md section 1).

    Each epoch: shuffle indices ``0..n-1`` with the continuing Fisher-Yates RNG
    (``state = seed ^ 0xA5A5A5A5``), then batches of ``batch`` in shuffled
    order (last partial allowed), calling ``train_step`` for each batch.

    Returns dict with ``weights`` (final copy), ``state``, ``step_losses``
    (one per train_step call), ``epoch_losses`` (batch losses weighted by
    batch size, divided by number of training images per epoch – same as the
    browser's train.ts) and ``val_losses`` (``eval_loss`` over all val images
    after each epoch; 0.0 per epoch when no val set is given, also matching
    the browser).
    """
    imgs_arr = np.asarray(imgs, dtype=np.float64)
    if imgs_arr.size == 0:
        imgs_arr = np.zeros((0, 3, INPUT_H, INPUT_W), dtype=np.float64)
    else:
        imgs_arr = imgs_arr.reshape(-1, 3, INPUT_H, INPUT_W)
    n = imgs_arr.shape[0]
    targets = list(targets)
    if len(targets) != n:
        raise ValueError(f"targets length {len(targets)} != number of images {n}")
    if n > 0 and batch <= 0:
        raise ValueError("batch must be >= 1")

    rng = make_shuffle_rng(seed)
    step_losses: list[float] = []
    epoch_losses: list[float] = []
    val_losses: list[float] = []

    have_val = val_imgs is not None and val_targets is not None and len(val_targets) > 0
    if have_val:
        val_imgs_arr = np.asarray(val_imgs, dtype=np.float64).reshape(-1, 3, INPUT_H, INPUT_W)
        val_targets_list = list(val_targets)
        if len(val_targets_list) != val_imgs_arr.shape[0]:
            raise ValueError("val targets length mismatch")
        v_batch = _gather_batch(val_imgs_arr, val_targets_list, range(val_imgs_arr.shape[0]))
    else:
        v_batch = None

    for _epoch in range(int(epochs)):
        order = shuffle_indices(n, rng)
        ep_weighted = 0.0
        ep_count = 0
        for start in range(0, n, int(batch)):
            idxs = order[start:start + int(batch)]
            b_imgs, b_objs, b_cls, b_box = _gather_batch(imgs_arr, targets, idxs)
            loss = train_step(state, b_imgs, b_objs, b_cls, b_box, lr)
            step_losses.append(loss)
            ep_weighted += loss * len(idxs)
            ep_count += len(idxs)
        # Same as the browser: mean over all training images (batch losses
        # weighted by batch size).
        epoch_losses.append(ep_weighted / ep_count if ep_count > 0 else 0.0)
        # Browser reports 0 as the val loss when there is no validation split.
        val_losses.append(eval_loss(state, *v_batch) if v_batch is not None else 0.0)

    return {
        "weights": state.weights.copy(),
        "state": state,
        "step_losses": step_losses,
        "epoch_losses": epoch_losses,
        "val_losses": val_losses,
    }


def train_model(imgs, targets, n_classes: int, seed: int = 0, epochs: int = 30,
                batch: int = 8, lr: float = 1e-3,
                val_imgs=None, val_targets=None) -> dict[str, Any]:
    """``init(seed, C)`` then :func:`run_training`; returns the same dict."""
    weights = init(seed, n_classes)
    state = TrainState(weights, n_classes)
    return run_training(state, imgs, targets, seed=seed, epochs=epochs, batch=batch,
                        lr=lr, val_imgs=val_imgs, val_targets=val_targets)


# --------------------------------------------------------------------- resize
def resize_bilinear(rgb_u8: np.ndarray, Win: int, Hin: int) -> np.ndarray:
    """Bilinear resize (pixel-centre formula) to 128x72 CHW float64 /255.

    ``rgb_u8``: ``(Hin, Win, 3)`` uint8 RGB. Output: ``(3, 72, 128)`` f64.

    For each output (x, y)::

        fx = (x + 0.5) * Win / 128 - 0.5   (clamped to [0, Win-1])
        fy = (y + 0.5) * Hin / 72  - 0.5   (clamped to [0, Hin-1])
        x0 = floor(fx); x1 = min(x0+1, Win-1); dx = fx - x0
        v = (1-dy)*((1-dx)*p(y0,x0) + dx*p(y0,x1))
          + dy*((1-dx)*p(y1,x0) + dx*p(y1,x1))
        out[c][y][x] = v / 255
    """
    Win = int(Win)
    Hin = int(Hin)
    if Win < 1 or Hin < 1:
        raise ValueError("Win/Hin must be >= 1")
    rgb = np.asarray(rgb_u8, dtype=np.uint8)
    if rgb.shape != (Hin, Win, 3):
        raise ValueError(f"rgb_u8 shape {rgb.shape} != ({Hin}, {Win}, 3)")
    pp = rgb.astype(np.float64)

    x = np.arange(INPUT_W, dtype=np.float64)
    y = np.arange(INPUT_H, dtype=np.float64)
    fx = (x + 0.5) * float(Win) / float(INPUT_W) - 0.5
    fx = np.minimum(np.maximum(fx, 0.0), float(Win - 1))
    fy = (y + 0.5) * float(Hin) / float(INPUT_H) - 0.5
    fy = np.minimum(np.maximum(fy, 0.0), float(Hin - 1))

    x0 = np.floor(fx).astype(np.int64)
    x1 = np.minimum(x0 + 1, Win - 1)
    dx = fx - x0.astype(np.float64)
    y0 = np.floor(fy).astype(np.int64)
    y1 = np.minimum(y0 + 1, Hin - 1)
    dy = fy - y0.astype(np.float64)

    p00 = pp[y0[:, None], x0[None, :], :]
    p01 = pp[y0[:, None], x1[None, :], :]
    p10 = pp[y1[:, None], x0[None, :], :]
    p11 = pp[y1[:, None], x1[None, :], :]

    dx3 = dx[None, :, None]
    dy3 = dy[:, None, None]
    top = (1.0 - dx3) * p00 + dx3 * p01
    bot = (1.0 - dx3) * p10 + dx3 * p11
    v = (1.0 - dy3) * top + dy3 * bot
    out = np.transpose(v, (2, 0, 1)) / 255.0
    return np.ascontiguousarray(out, dtype=np.float64)


# --------------------------------------------------------------- decode/NMS
def iou(a: Mapping[str, float], b: Mapping[str, float]) -> float:
    """Intersection-over-union of two detection dicts (pixel boxes)."""
    ix1 = max(float(a["x1"]), float(b["x1"]))
    iy1 = max(float(a["y1"]), float(b["y1"]))
    ix2 = min(float(a["x2"]), float(b["x2"]))
    iy2 = min(float(a["y2"]), float(b["y2"]))
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    aa = max(0.0, float(a["x2"]) - float(a["x1"])) * max(0.0, float(a["y2"]) - float(a["y1"]))
    ab = max(0.0, float(b["x2"]) - float(b["x1"])) * max(0.0, float(b["y2"]) - float(b["y1"]))
    union = aa + ab - inter
    return inter / union if union > 0.0 else 0.0


def decode_output(out, n_classes: int, conf: float = 0.25,
                  imgW: float = 128.0, imgH: float = 72.0) -> list[dict]:
    """Decode head output into detections (for reference/testing).

    ``out`` is flat ``(5+C)*144`` (``out[(oc*9+y)*16+x]``) or shaped
    ``(5+C, 9, 16)``. Returns ``[{'cls','conf','x1','y1','x2','y2'}, ...]``
    in pixel coordinates, matching web/src/detection.ts: NMS per class
    (conf-desc order, suppress when IoU > 0.5, at most 50 kept per class),
    merge, then sort by conf desc / cls asc / x1 asc / y1 asc and keep top 50.
    """
    n_classes = int(n_classes)
    nc = BASE_CHANNELS + n_classes
    arr = np.asarray(out, dtype=np.float64)
    if arr.size != nc * NUM_CELLS:
        raise ValueError(f"out has {arr.size} values; expected {nc * NUM_CELLS}")
    arr = arr.reshape(nc, GRID_H, GRID_W)
    cands: list[dict] = []
    for gy in range(GRID_H):
        for gx in range(GRID_W):
            score = _sigmoid_scalar(float(arr[0, gy, gx]))
            if score < conf:
                continue
            c = int(np.argmax(arr[BASE_CHANNELS:, gy, gx]))
            tx = _sigmoid_scalar(float(arr[1, gy, gx]))
            ty = _sigmoid_scalar(float(arr[2, gy, gx]))
            tw = _sigmoid_scalar(float(arr[3, gy, gx]))
            th = _sigmoid_scalar(float(arr[4, gy, gx]))
            cx = (gx + tx) / GRID_W
            cy = (gy + ty) / GRID_H
            hw = tw * 0.5
            hh = th * 0.5
            x1 = _clamp(cx - hw, 0.0, 1.0)
            y1 = _clamp(cy - hh, 0.0, 1.0)
            x2 = _clamp(cx + hw, 0.0, 1.0)
            y2 = _clamp(cy + hh, 0.0, 1.0)
            cands.append({
                "cls": c,
                "conf": score,
                "x1": x1 * imgW,
                "y1": y1 * imgH,
                "x2": x2 * imgW,
                "y2": y2 * imgH,
            })
    # Group by class in first-appearance order (TS Map insertion order).
    groups: dict[int, list[dict]] = {}
    for d in cands:
        groups.setdefault(d["cls"], []).append(d)
    kept_all: list[dict] = []
    for _cls, lst in groups.items():
        lst.sort(key=lambda d: (-d["conf"], d["x1"], d["y1"]))
        kept: list[dict] = []
        for d in lst:
            if len(kept) >= 50:
                break
            if all(iou(d, k) <= 0.5 for k in kept):
                kept.append(d)
        kept_all.extend(kept)
    kept_all.sort(key=lambda d: (-d["conf"], d["cls"], d["x1"], d["y1"]))
    return kept_all[:50]


# ------------------------------------------------------------------ selftest
def _selftest() -> int:
    """Quick sanity checks: PRNG, init, forward finiteness, gradient check."""
    ok = True

    # PRNG basic properties
    r0 = XorShift32(0)
    assert r0.state == 0x1F123BB5
    r1 = XorShift32(1)
    seq = [r1.next_u32() for _ in range(4)]
    x = 1
    expect = []
    for _ in range(4):
        x ^= (x << 13) & 0xFFFFFFFF
        x ^= x >> 17
        x ^= (x << 5) & 0xFFFFFFFF
        x &= 0xFFFFFFFF
        expect.append(x)
    assert seq == expect, (seq, expect)
    assert r0.next_u32() != r1.next_u32()

    # shuffle determinism + continuing stream
    ra = make_shuffle_rng(0)
    rb = make_shuffle_rng(0)
    n = 10
    sa = shuffle_indices(n, ra)
    sb = shuffle_indices(n, rb)
    assert sa == sb and sorted(sa) == list(range(n))
    sc = shuffle_indices(n, ra)
    assert sorted(sc) == list(range(n))

    # weight counts / init determinism
    assert weight_count(2) == 6263
    for c in (1, 2, 5, 64):
        wc = weight_count(c)
        w = init(0, c)
        assert w.size == wc
        assert np.array_equal(w, init(0, c))
        assert np.all(np.isfinite(w))
        assert n_classes_from_weights(wc) == c
        # biases are zero
        _, b1, _, b2, _, b3, _, bh = _unpack(w, c)
        assert not b1.any() and not b2.any() and not b3.any() and not bh.any()

    # forward finiteness
    rng = np.random.default_rng(7)
    n_classes = 2
    w = init(123, n_classes)
    img = rng.random((3, 72, 128))
    out = forward(w, img)
    assert out.size == (5 + n_classes) * 144
    assert np.all(np.isfinite(out))

    # targets sanity
    t = build_targets(
        [{"cls": 0, "x1": 0.2, "y1": 0.2, "x2": 0.6, "y2": 0.6},
         {"cls": 1, "x1": 0.22, "y1": 0.22, "x2": 0.58, "y2": 0.58}],
        img_w=1.0, img_h=1.0, n_classes=2,
    )
    assert int(t["obj"].sum()) == 1  # second box collides, skipped
    assert int(t["cls"][t["obj"] == 1.0][0]) == 0
    assert t["box"].size == 576

    # gradient check on a small batch (2 images, a couple of boxes)
    imgs = rng.random((2, 3, 72, 128))
    targets = [
        build_targets([{"cls": 0, "x1": 0.1, "y1": 0.2, "x2": 0.5, "y2": 0.7},
                       {"cls": 1, "x1": 0.6, "y1": 0.4, "x2": 0.9, "y2": 0.8}], n_classes=2),
        build_targets([{"cls": 1, "x1": 0.3, "y1": 0.1, "x2": 0.7, "y2": 0.5}], n_classes=2),
    ]
    b_imgs, b_objs, b_cls, b_box = _gather_batch(imgs, targets, [0, 1])
    w_small = init(0, 2)
    base_loss, grad = _run_batch(w_small, 2, b_imgs, b_objs, b_cls, b_box, True)
    assert np.all(np.isfinite(grad))

    # spot-check 16 random indices across all layers (numeric vs analytic)
    idxs = rng.choice(w_small.size, size=16, replace=False)
    idxs = np.concatenate([idxs, np.array([0, 216, 218, 226, 240, 1250, 6032])])
    eps = 1e-6
    worst = 0.0
    for i in idxs:
        i = int(i)
        wp = w_small.copy(); wp[i] += eps
        wm = w_small.copy(); wm[i] -= eps
        lp, _ = _run_batch(wp, 2, b_imgs, b_objs, b_cls, b_box, True)
        lm, _ = _run_batch(wm, 2, b_imgs, b_objs, b_cls, b_box, True)
        num = (lp - lm) / (2.0 * eps)
        ana = float(grad[i])
        denom = max(1.0, abs(ana), abs(num))
        err = abs(num - ana) / denom
        worst = max(worst, err)
        if err > 2e-4:
            print(f"GRAD MISMATCH idx {i}: analytic {ana:.8g} numeric {num:.8g} err {err:.3g}")
            ok = False
    print(f"gradient check: worst relative error {worst:.3e} over {len(idxs)} params")

    # eval_loss matches _run_batch loss without grad
    l2 = eval_loss(w_small, b_imgs, b_objs, b_cls, b_box)
    if abs(l2 - base_loss) > 1e-12:
        print(f"eval_loss mismatch: {l2} vs {base_loss}")
        ok = False

    # train_step reduces loss on a fixed batch after a few steps (sanity)
    st = TrainState(init(0, 2), 2)
    l0 = eval_loss(st, b_imgs, b_objs, b_cls, b_box)
    for _ in range(20):
        train_step(st, b_imgs, b_objs, b_cls, b_box, 1e-3)
    l1 = eval_loss(st, b_imgs, b_objs, b_cls, b_box)
    assert l1 < l0, (l0, l1)
    print(f"train sanity: loss {l0:.6f} -> {l1:.6f} after 20 steps")
    print("SELFTEST", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    import sys
    sys.exit(_selftest())
