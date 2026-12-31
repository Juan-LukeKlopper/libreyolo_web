//! dect-nano training kernel for the `dect` project.
//!
//! Raw C-ABI WebAssembly module (`cdylib`, no dependencies, no wasm-bindgen).
//! Implements the exact math from `CONTRACT.md` section 1:
//!
//! * input image: 3x72x128 RGB, CHW f64, value `rgb/255`
//! * conv 3->8 k3 s2 p1 -> ReLU  (64x36)
//! * conv 8->16 k3 s2 p1 -> ReLU (32x18)
//! * conv 16->32 k3 s2 p1 -> ReLU (16x9)
//! * head 1x1 conv 32->(5+C): per cell `[obj_logit, tx, ty, tw, th, class...]`
//!
//! Exported raw C-ABI symbols (all numbers f64 unless noted):
//! `alloc`, `dealloc`, `weight_count`, `init`, `get_weights`, `set_weights`,
//! `forward`, `train_step`, `eval_loss`, plus the linear `memory` export.
//!
//! Weight vector layout (flat f64, exact order):
//! ```text
//! W1 [8][3][3][3]  216   @ 0
//! b1 [8]             8   @ 216
//! W2 [16][8][3][3] 1152  @ 224
//! b2 [16]           16   @ 1376
//! W3 [32][16][3][3] 4608 @ 1392
//! b3 [32]           32   @ 6000
//! Wh [5+C][32]      32*NC @ 6032
//! bh [5+C]          NC    @ 6032 + 32*NC
//! ```
//! `weight_count(C) = 6032 + 33*(5+C)`.

#![allow(clippy::too_many_arguments)]

use std::alloc::{alloc as rust_alloc, dealloc as rust_dealloc, Layout};
use std::cell::UnsafeCell;

// ---------------------------------------------------------------------------
// Shapes / constants
// ---------------------------------------------------------------------------

pub const IMG_C: usize = 3;
pub const IMG_H: usize = 72;
pub const IMG_W: usize = 128;
pub const IMG_LEN: usize = IMG_C * IMG_H * IMG_W; // 27648

pub const C1: usize = 8;
pub const H1: usize = 36;
pub const W1: usize = 64;
pub const L1: usize = C1 * H1 * W1; // 18432

pub const C2: usize = 16;
pub const H2: usize = 18;
pub const W2: usize = 32;
pub const L2: usize = C2 * H2 * W2; // 9216

pub const C3: usize = 32;
pub const H3: usize = 9;
pub const W3: usize = 16;
pub const L3: usize = C3 * H3 * W3; // 4608

pub const GRID_W: usize = 16;
pub const GRID_H: usize = 9;
pub const CELLS: usize = GRID_W * GRID_H; // 144
pub const NC_MAX: usize = 64; // supported n_classes range is 1..=64

// Weight vector offsets / sizes.
pub const N_W1: usize = 216;
pub const N_B1: usize = 8;
pub const N_W2: usize = 1152;
pub const N_B2: usize = 16;
pub const N_W3: usize = 4608;
pub const N_B3: usize = 32;
pub const OFF_W1: usize = 0;
pub const OFF_B1: usize = 216;
pub const OFF_W2: usize = 224;
pub const OFF_B2: usize = 1376;
pub const OFF_W3: usize = 1392;
pub const OFF_B3: usize = 6000;
pub const OFF_WH: usize = 6032;

/// Offset of the head bias `bh` for `nc = 5 + C` output channels.
#[inline]
pub fn off_bh(nc: usize) -> usize {
    OFF_WH + 32 * nc
}

/// `weight_count(C) = 6032 + 33*(5+C)`.
#[inline]
pub fn weight_count_for(n_classes: usize) -> usize {
    6032 + 33 * (5 + n_classes)
}

// ---------------------------------------------------------------------------
// PRNG (xorshift32) — must be identical everywhere (Rust / numpy / TS)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct Rng {
    pub state: u32,
}

impl Rng {
    /// `state = u32(seed); if state == 0: state = 0x1F123BB5`.
    pub fn new(seed: u32) -> Self {
        let s = if seed == 0 { 0x1F12_3BB5 } else { seed };
        Rng { state: s }
    }

    /// xorshift32: `x ^= x << 13; x ^= x >> 17; x ^= x << 5` (u32 arithmetic).
    #[inline]
    pub fn next_u32(&mut self) -> u32 {
        let mut x = self.state;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        self.state = x;
        x
    }

    /// `u() = next() / 4294967296.0`.
    #[inline]
    pub fn next_f64(&mut self) -> f64 {
        self.next_u32() as f64 / 4294967296.0
    }
}

// ---------------------------------------------------------------------------
// Numeric helpers (numerically stable)
// ---------------------------------------------------------------------------

#[inline]
fn sigmoid(x: f64) -> f64 {
    if x >= 0.0 {
        let e = (-x).exp();
        1.0 / (1.0 + e)
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

#[inline]
fn sign_zero(x: f64) -> f64 {
    if x > 0.0 {
        1.0
    } else if x < 0.0 {
        -1.0
    } else {
        0.0
    }
}

// ---------------------------------------------------------------------------
// Scratch buffers
// ---------------------------------------------------------------------------

/// Reusable activation / gradient buffers for one image at a time.
pub struct Scratch {
    a1: Vec<f64>,   // 8*36*64
    a2: Vec<f64>,   // 16*18*32
    a3: Vec<f64>,   // 32*9*16
    out: Vec<f64>,  // (5+C)*144
    dout: Vec<f64>, // (5+C)*144
    d1: Vec<f64>,   // 8*36*64
    d2: Vec<f64>,   // 16*18*32
    d3: Vec<f64>,   // 32*9*16
}

impl Scratch {
    pub fn new(n_classes: usize) -> Self {
        let nc = 5 + n_classes;
        Scratch {
            a1: vec![0.0; L1],
            a2: vec![0.0; L2],
            a3: vec![0.0; L3],
            out: vec![0.0; nc * CELLS],
            dout: vec![0.0; nc * CELLS],
            d1: vec![0.0; L1],
            d2: vec![0.0; L2],
            d3: vec![0.0; L3],
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel (weights + Adam state)
// ---------------------------------------------------------------------------

#[derive(Clone)]
pub struct Kernel {
    pub n_classes: usize,
    pub weights: Vec<f64>,
    pub m: Vec<f64>,
    pub v: Vec<f64>,
    pub t: u64,
}

impl Kernel {
    #[inline]
    pub fn nc(&self) -> usize {
        5 + self.n_classes
    }

    /// Allocate a kernel with zero weights and zero Adam state.
    pub fn blank(n_classes: usize) -> Self {
        let n_classes = n_classes.clamp(1, NC_MAX);
        let n = weight_count_for(n_classes);
        Kernel {
            n_classes,
            weights: vec![0.0; n],
            m: vec![0.0; n],
            v: vec![0.0; n],
            t: 0,
        }
    }

    /// Glorot-uniform init via xorshift32; zero biases / Adam state; t = 0.
    pub fn init(&mut self, seed: u32) {
        let nc = self.nc();
        debug_assert_eq!(self.weights.len(), weight_count_for(self.n_classes));
        self.weights.fill(0.0); // biases stay zero; weights drawn below
        let mut rng = Rng::new(seed);

        // conv1: 3 -> 8, k=3
        let lim1 = (6.0 / ((3 * 9 + 8 * 9) as f64)).sqrt();
        for i in 0..N_W1 {
            self.weights[OFF_W1 + i] = (2.0 * rng.next_f64() - 1.0) * lim1;
        }
        // conv2: 8 -> 16, k=3
        let lim2 = (6.0 / ((8 * 9 + 16 * 9) as f64)).sqrt();
        for i in 0..N_W2 {
            self.weights[OFF_W2 + i] = (2.0 * rng.next_f64() - 1.0) * lim2;
        }
        // conv3: 16 -> 32, k=3
        let lim3 = (6.0 / ((16 * 9 + 32 * 9) as f64)).sqrt();
        for i in 0..N_W3 {
            self.weights[OFF_W3 + i] = (2.0 * rng.next_f64() - 1.0) * lim3;
        }
        // head: 32 -> nc, k=1
        let limh = (6.0 / ((32 + nc) as f64)).sqrt();
        for i in 0..(32 * nc) {
            self.weights[OFF_WH + i] = (2.0 * rng.next_f64() - 1.0) * limh;
        }

        self.m.fill(0.0);
        self.v.fill(0.0);
        self.t = 0;
    }

    /// Forward pass for one image. Writes activations into `s` and logits into `s.out`
    /// (`nc * 144`, layout `out[(oc*9 + y)*16 + x]`).
    pub fn forward(&self, s: &mut Scratch, img: &[f64]) {
        debug_assert_eq!(img.len(), IMG_LEN);
        debug_assert_eq!(s.a1.len(), L1);
        debug_assert_eq!(s.a2.len(), L2);
        debug_assert_eq!(s.a3.len(), L3);
        let nc = self.nc();
        debug_assert_eq!(s.out.len(), nc * CELLS);
        let w = &self.weights;

        conv_forward(
            img,
            IMG_C,
            IMG_H,
            IMG_W,
            &w[OFF_W1..OFF_W1 + N_W1],
            &w[OFF_B1..OFF_B1 + N_B1],
            C1,
            &mut s.a1,
        );
        conv_forward(
            &s.a1,
            C1,
            H1,
            W1,
            &w[OFF_W2..OFF_W2 + N_W2],
            &w[OFF_B2..OFF_B2 + N_B2],
            C2,
            &mut s.a2,
        );
        conv_forward(
            &s.a2,
            C2,
            H2,
            W2,
            &w[OFF_W3..OFF_W3 + N_W3],
            &w[OFF_B3..OFF_B3 + N_B3],
            C3,
            &mut s.a3,
        );
        let bh_off = off_bh(nc);
        head_forward(
            &s.a3,
            &w[OFF_WH..OFF_WH + 32 * nc],
            &w[bh_off..bh_off + nc],
            nc,
            &mut s.out,
        );
    }
}

// ---------------------------------------------------------------------------
// Forward primitives
// ---------------------------------------------------------------------------

/// 3x3, stride 2, pad 1 convolution + ReLU (zero padding).
/// Input layout `in[(ic*hin + y)*win + x]`, output `out[(oc*hout + y)*wout + x]`.
fn conv_forward(
    input: &[f64],
    cin: usize,
    hin: usize,
    win: usize,
    w: &[f64],
    b: &[f64],
    cout: usize,
    out: &mut [f64],
) {
    let hout = (hin + 2 - 3) / 2 + 1;
    let wout = (win + 2 - 3) / 2 + 1;
    debug_assert_eq!(out.len(), cout * hout * wout);
    debug_assert_eq!(input.len(), cin * hin * win);

    for oc in 0..cout {
        let bias = b[oc];
        for y in 0..hout {
            let iy0 = 2 * y as isize - 1;
            for x in 0..wout {
                let ix0 = 2 * x as isize - 1;
                let mut acc = bias;
                for ic in 0..cin {
                    let in_ic = &input[ic * hin * win..(ic + 1) * hin * win];
                    let wbase = (oc * cin + ic) * 9;
                    for ky in 0..3usize {
                        let iy = iy0 + ky as isize;
                        if iy < 0 || iy >= hin as isize {
                            continue;
                        }
                        let row = iy as usize * win;
                        for kx in 0..3usize {
                            let ix = ix0 + kx as isize;
                            if ix < 0 || ix >= win as isize {
                                continue;
                            }
                            let v = in_ic[row + ix as usize];
                            if v != 0.0 {
                                acc += v * w[wbase + ky * 3 + kx];
                            }
                        }
                    }
                }
                out[(oc * hout + y) * wout + x] = if acc > 0.0 { acc } else { 0.0 };
            }
        }
    }
}

/// 1x1 head convolution (no ReLU).
/// `a3` layout `a3[(ic*9 + y)*16 + x]`, `out` layout `out[(oc*9 + y)*16 + x]`.
fn head_forward(a3: &[f64], w: &[f64], b: &[f64], nc: usize, out: &mut [f64]) {
    debug_assert_eq!(a3.len(), L3);
    debug_assert_eq!(out.len(), nc * CELLS);
    for oc in 0..nc {
        for y in 0..GRID_H {
            for x in 0..GRID_W {
                let mut acc = b[oc];
                let c = y * GRID_W + x;
                for ic in 0..C3 {
                    let v = a3[ic * CELLS + c];
                    if v != 0.0 {
                        acc += v * w[oc * C3 + ic];
                    }
                }
                out[oc * CELLS + c] = acc;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Loss / gradients
// ---------------------------------------------------------------------------

/// Computes batch loss and (optionally) accumulates gradients into `grads`.
///
/// Batch layout:
/// * `imgs`: `batch_n * 3*72*128` f64
/// * `objs`: `batch_n * 144` f64 (0/1 objectness targets)
/// * `cls`:  `batch_n * 144` i32 (-1 = no object)
/// * `bbox`: `batch_n * 576` f64 (`box[4c..4c+4] = [tx,ty,tw,th]`)
///
/// If `grads` is `Some`, it is zeroed first and then filled with dL/dweights
/// (same layout as the weight vector).
pub fn batch_loss_and_grads(
    k: &Kernel,
    s: &mut Scratch,
    imgs: &[f64],
    objs: &[f64],
    cls: &[i32],
    bbox: &[f64],
    batch_n: usize,
    mut grads: Option<&mut [f64]>,
) -> f64 {
    if let Some(g) = grads.as_deref_mut() {
        g.fill(0.0);
    }
    if batch_n == 0 {
        return 0.0;
    }
    let ncls = k.n_classes;
    debug_assert!(ncls <= NC_MAX);
    debug_assert_eq!(imgs.len(), batch_n * IMG_LEN);
    debug_assert_eq!(objs.len(), batch_n * CELLS);
    debug_assert_eq!(cls.len(), batch_n * CELLS);
    debug_assert_eq!(bbox.len(), batch_n * CELLS * 4);
    if let Some(g) = grads.as_deref() {
        debug_assert_eq!(g.len(), k.weights.len());
    }

    // P = total positive cells in the batch.
    let mut p_total = 0usize;
    for bi in 0..batch_n {
        let ob = &objs[bi * CELLS..(bi + 1) * CELLS];
        for c in 0..CELLS {
            if ob[c] > 0.5 {
                p_total += 1;
            }
        }
    }
    let denom_obj = (batch_n * CELLS) as f64;
    let p_f = p_total as f64;

    let mut total = 0.0f64;

    for bi in 0..batch_n {
        let img = &imgs[bi * IMG_LEN..(bi + 1) * IMG_LEN];
        let ob = &objs[bi * CELLS..(bi + 1) * CELLS];
        let cl = &cls[bi * CELLS..(bi + 1) * CELLS];
        let bx = &bbox[bi * CELLS * 4..(bi + 1) * CELLS * 4];

        k.forward(s, img);

        for v in s.dout.iter_mut() {
            *v = 0.0;
        }

        // ---- Objectness: BCE-with-logits on every cell ----
        // bce = max(o,0) - o*t + ln(1 + exp(-|o|)),  dL/do = (sigmoid(o) - t) / (N*144)
        for c in 0..CELLS {
            let o = s.out[c];
            let t = ob[c];
            let abs_o = if o >= 0.0 { o } else { -o };
            let bce = if o > 0.0 { o } else { 0.0 } - o * t + (1.0 + (-abs_o).exp()).ln();
            total += bce / denom_obj;
            s.dout[c] = (sigmoid(o) - t) / denom_obj;
        }

        if p_total > 0 {
            for c in 0..CELLS {
                if ob[c] <= 0.5 {
                    continue;
                }

                // ---- Class: stable softmax cross-entropy on positive cells ----
                let mut max_z = f64::NEG_INFINITY;
                for i in 0..ncls {
                    let z = s.out[(5 + i) * CELLS + c];
                    if z > max_z {
                        max_z = z;
                    }
                }
                let mut probs = [0.0f64; NC_MAX];
                let mut sum_e = 0.0;
                for i in 0..ncls {
                    let e = (s.out[(5 + i) * CELLS + c] - max_z).exp();
                    probs[i] = e;
                    sum_e += e;
                }
                let raw_target = cl[c];
                let tgt = if raw_target >= 0 && (raw_target as usize) < ncls {
                    raw_target as usize
                } else {
                    0
                };
                let z_t = s.out[(5 + tgt) * CELLS + c];
                // CE = -ln(exp(z_t - max)/sum_e) = ln(sum_e) + max - z_t
                let ce = sum_e.ln() + max_z - z_t;
                total += ce / p_f;
                for i in 0..ncls {
                    let pi = probs[i] / sum_e;
                    let onehot = if i == tgt { 1.0 } else { 0.0 };
                    s.dout[(5 + i) * CELLS + c] = (pi - onehot) / p_f;
                }

                // ---- Box: weighted L1 on sigmoid(raw) vs targets, positive cells ----
                // L_box = 5 * sum |s_k - t_k| / P
                // dL/dr_k = (5/P) * sign(s_k - t_k) * s_k*(1 - s_k)
                for kk in 0..4 {
                    let r = s.out[(1 + kk) * CELLS + c];
                    let sk = sigmoid(r);
                    let tk = bx[4 * c + kk];
                    let diff = sk - tk;
                    let ad = if diff >= 0.0 { diff } else { -diff };
                    total += 5.0 * ad / p_f;
                    s.dout[(1 + kk) * CELLS + c] =
                        (5.0 / p_f) * sign_zero(diff) * sk * (1.0 - sk);
                }
            }
        }

        if let Some(g) = grads.as_deref_mut() {
            backprop_image(k, s, img, g);
        }
    }

    total
}

/// Loss only (no gradients), same formula as `batch_loss_and_grads`.
pub fn eval_loss_kernel(
    k: &Kernel,
    s: &mut Scratch,
    imgs: &[f64],
    objs: &[f64],
    cls: &[i32],
    bbox: &[f64],
    batch_n: usize,
) -> f64 {
    batch_loss_and_grads(k, s, imgs, objs, cls, bbox, batch_n, None)
}

/// Zeroes `grads` and fills it with the analytic dL/dweights for the batch.
/// Returns the batch loss (same value as `eval_loss_kernel`).
pub fn compute_grads(
    k: &Kernel,
    s: &mut Scratch,
    grads: &mut [f64],
    imgs: &[f64],
    objs: &[f64],
    cls: &[i32],
    bbox: &[f64],
    batch_n: usize,
) -> f64 {
    debug_assert_eq!(grads.len(), k.weights.len());
    batch_loss_and_grads(k, s, imgs, objs, cls, bbox, batch_n, Some(grads))
}

/// Backprop for one image, accumulating into `grads`. Expects `s.a1..a3` and
/// `s.dout` to be filled by the current image's forward + loss computation.
fn backprop_image(k: &Kernel, s: &mut Scratch, img: &[f64], grads: &mut [f64]) {
    let nc = k.nc();
    let w = &k.weights;
    let wh_off = OFF_WH;
    let bh_off = off_bh(nc);

    // ---- Head (1x1 conv) backward ----
    // out[oc][c] = bh[oc] + sum_ic Wh[oc][ic] * a3[ic][c]
    for i in 0..L3 {
        s.d3[i] = 0.0;
    }
    for oc in 0..nc {
        let mut dbh = 0.0;
        let wbase = wh_off + oc * C3;
        for c in 0..CELLS {
            let d = s.dout[oc * CELLS + c];
            if d == 0.0 {
                continue;
            }
            dbh += d;
            for ic in 0..C3 {
                grads[wbase + ic] += d * s.a3[ic * CELLS + c];
                s.d3[ic * CELLS + c] += d * w[wbase + ic];
            }
        }
        grads[bh_off + oc] += dbh;
    }

    // ReLU3 backward: dacc3 = dh3 * (a3 > 0)
    for i in 0..L3 {
        if s.a3[i] <= 0.0 {
            s.d3[i] = 0.0;
        }
    }
    // conv3 backward: input a2 (16x18x32), output 32x9x16, dinput -> d2
    for i in 0..L2 {
        s.d2[i] = 0.0;
    }
    conv_backward(
        &s.d3,
        C3,
        H3,
        W3,
        &s.a2,
        C2,
        H2,
        W2,
        &w[OFF_W3..OFF_W3 + N_W3],
        grads,
        OFF_W3,
        OFF_B3,
        Some(&mut s.d2),
    );

    // ReLU2 backward
    for i in 0..L2 {
        if s.a2[i] <= 0.0 {
            s.d2[i] = 0.0;
        }
    }
    // conv2 backward: input a1 (8x36x64), output 16x18x32, dinput -> d1
    for i in 0..L1 {
        s.d1[i] = 0.0;
    }
    conv_backward(
        &s.d2,
        C2,
        H2,
        W2,
        &s.a1,
        C1,
        H1,
        W1,
        &w[OFF_W2..OFF_W2 + N_W2],
        grads,
        OFF_W2,
        OFF_B2,
        Some(&mut s.d1),
    );

    // ReLU1 backward
    for i in 0..L1 {
        if s.a1[i] <= 0.0 {
            s.d1[i] = 0.0;
        }
    }
    // conv1 backward: input img (3x72x128), output 8x36x64, no dinput needed
    conv_backward(
        &s.d1,
        C1,
        H1,
        W1,
        img,
        IMG_C,
        IMG_H,
        IMG_W,
        &w[OFF_W1..OFF_W1 + N_W1],
        grads,
        OFF_W1,
        OFF_B1,
        None,
    );
}

/// Conv (k3 s2 p1) backward.
///
/// * `dacc`: gradient w.r.t. pre-activation output `[cout][hout][wout]`
/// * `input`: layer input `[cin][hin][win]`
/// * `w`: layer weights `[cout][cin][3][3]` (layer-local slice)
/// * `grads`: full gradient vector; `dw`/`db` accumulated at `w_off` / `b_off`
/// * `dinput`: optional gradient w.r.t. layer input (must be pre-zeroed)
fn conv_backward(
    dacc: &[f64],
    cout: usize,
    hout: usize,
    wout: usize,
    input: &[f64],
    cin: usize,
    hin: usize,
    win: usize,
    w: &[f64],
    grads: &mut [f64],
    w_off: usize,
    b_off: usize,
    dinput: Option<&mut [f64]>,
) {
    debug_assert_eq!(dacc.len(), cout * hout * wout);
    debug_assert_eq!(input.len(), cin * hin * win);
    debug_assert_eq!(w.len(), cout * cin * 9);

    // db
    for oc in 0..cout {
        let mut bsum = 0.0;
        let base = oc * hout * wout;
        for i in 0..hout * wout {
            let d = dacc[base + i];
            if d != 0.0 {
                bsum += d;
            }
        }
        grads[b_off + oc] += bsum;
    }

    // dW: dW[oc][ic][ky][kx] += sum_{y,x} dacc[oc][y][x] * in[ic][2y-1+ky][2x-1+kx]
    for oc in 0..cout {
        for y in 0..hout {
            let iy0 = 2 * y as isize - 1;
            for x in 0..wout {
                let d = dacc[(oc * hout + y) * wout + x];
                if d == 0.0 {
                    continue;
                }
                let ix0 = 2 * x as isize - 1;
                for ic in 0..cin {
                    let in_ic = &input[ic * hin * win..(ic + 1) * hin * win];
                    let wbase = (oc * cin + ic) * 9;
                    for ky in 0..3usize {
                        let iy = iy0 + ky as isize;
                        if iy < 0 || iy >= hin as isize {
                            continue;
                        }
                        let row = iy as usize * win;
                        for kx in 0..3usize {
                            let ix = ix0 + kx as isize;
                            if ix < 0 || ix >= win as isize {
                                continue;
                            }
                            let v = in_ic[row + ix as usize];
                            if v != 0.0 {
                                grads[w_off + wbase + ky * 3 + kx] += d * v;
                            }
                        }
                    }
                }
            }
        }
    }

    // dinput: din[ic][iy][ix] += sum_{oc,ky,kx} dacc[oc][y][x] * W[oc][ic][ky][kx]
    if let Some(din) = dinput {
        for oc in 0..cout {
            for y in 0..hout {
                let iy0 = 2 * y as isize - 1;
                for x in 0..wout {
                    let d = dacc[(oc * hout + y) * wout + x];
                    if d == 0.0 {
                        continue;
                    }
                    let ix0 = 2 * x as isize - 1;
                    for ic in 0..cin {
                        let wbase = (oc * cin + ic) * 9;
                        for ky in 0..3usize {
                            let iy = iy0 + ky as isize;
                            if iy < 0 || iy >= hin as isize {
                                continue;
                            }
                            let row = iy as usize * win;
                            let din_ic = &mut din[ic * hin * win..(ic + 1) * hin * win];
                            for kx in 0..3usize {
                                let ix = ix0 + kx as isize;
                                if ix < 0 || ix >= win as isize {
                                    continue;
                                }
                                din_ic[row + ix as usize] += d * w[wbase + ky * 3 + kx];
                            }
                        }
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Adam train step
// ---------------------------------------------------------------------------

/// One Adam step on the batch. Returns the batch loss (computed before the update).
/// `t` is incremented once per call; bias correction uses the updated `t`.
pub fn kernel_train_step(
    k: &mut Kernel,
    s: &mut Scratch,
    grads: &mut [f64],
    imgs: &[f64],
    objs: &[f64],
    cls: &[i32],
    bbox: &[f64],
    batch_n: usize,
    lr: f64,
) -> f64 {
    debug_assert_eq!(grads.len(), k.weights.len());
    let loss = batch_loss_and_grads(k, s, imgs, objs, cls, bbox, batch_n, Some(grads));

    k.t += 1;
    let t = k.t;
    let bc1 = 1.0 - 0.9f64.powf(t as f64);
    let bc2 = 1.0 - 0.999f64.powf(t as f64);

    let n = k.weights.len();
    for i in 0..n {
        let g = grads[i];
        let m = 0.9 * k.m[i] + 0.1 * g;
        let v = 0.999 * k.v[i] + 0.001 * g * g;
        k.m[i] = m;
        k.v[i] = v;
        let mhat = m / bc1;
        let vhat = v / bc2;
        k.weights[i] -= lr * mhat / (vhat.sqrt() + 1e-8);
    }
    loss
}

// ---------------------------------------------------------------------------
// Global state + exported C ABI
// ---------------------------------------------------------------------------

struct State {
    kernel: Kernel,
    scratch: Scratch,
    grads: Vec<f64>,
}

struct Global(UnsafeCell<Option<State>>);
unsafe impl Sync for Global {}
static GLOBAL: Global = Global(UnsafeCell::new(None));

#[inline]
fn global() -> &'static mut Option<State> {
    unsafe { &mut *GLOBAL.0.get() }
}

/// Allocate `bytes` bytes of memory, 8-byte aligned (f64-friendly). Returns null on failure.
#[no_mangle]
pub extern "C" fn alloc(bytes: usize) -> *mut u8 {
    if bytes == 0 {
        return std::ptr::NonNull::<u8>::dangling().as_ptr();
    }
    match Layout::from_size_align(bytes, 8) {
        Ok(layout) => unsafe { rust_alloc(layout) },
        Err(_) => std::ptr::null_mut(),
    }
}

/// Free memory previously returned by `alloc` with the same `bytes`.
#[no_mangle]
pub extern "C" fn dealloc(ptr: *mut u8, bytes: usize) {
    if ptr.is_null() || bytes == 0 {
        return;
    }
    if let Ok(layout) = Layout::from_size_align(bytes, 8) {
        unsafe { rust_dealloc(ptr, layout) };
    }
}

/// `weight_count(C) = 6032 + 33*(5+C)`.
#[no_mangle]
pub extern "C" fn weight_count(n_classes: usize) -> usize {
    weight_count_for(n_classes)
}

/// Set `n_classes` (clamped to 1..=64), initialize weights (Glorot uniform,
/// xorshift32 from `seed`), zero Adam state, `t = 0`.
#[no_mangle]
pub extern "C" fn init(seed: u32, n_classes: usize) {
    let c = n_classes.clamp(1, NC_MAX);
    let mut kernel = Kernel::blank(c);
    kernel.init(seed);
    let scratch = Scratch::new(c);
    let grads = vec![0.0; kernel.weights.len()];
    *global() = Some(State {
        kernel,
        scratch,
        grads,
    });
}

/// Copy `weight_count(n_classes)` f64s into `ptr`.
#[no_mangle]
pub extern "C" fn get_weights(ptr: *mut f64) {
    if ptr.is_null() {
        return;
    }
    if let Some(st) = global().as_mut() {
        let n = st.kernel.weights.len();
        let dst = unsafe { std::slice::from_raw_parts_mut(ptr, n) };
        dst.copy_from_slice(&st.kernel.weights);
    }
}

/// Copy `weight_count(n_classes)` f64s from `ptr` into the kernel weights.
#[no_mangle]
pub extern "C" fn set_weights(ptr: *const f64) {
    if ptr.is_null() {
        return;
    }
    if let Some(st) = global().as_mut() {
        let n = st.kernel.weights.len();
        let src = unsafe { std::slice::from_raw_parts(ptr, n) };
        st.kernel.weights.copy_from_slice(src);
    }
}

/// Forward: `img` = 3*72*128 CHW f64 -> `out` = (5+C)*144 f64.
#[no_mangle]
pub extern "C" fn forward(img: *const f64, out: *mut f64) {
    if img.is_null() || out.is_null() {
        return;
    }
    if let Some(st) = global().as_mut() {
        let nc = st.kernel.nc();
        let out_len = nc * CELLS;
        let img_s = unsafe { std::slice::from_raw_parts(img, IMG_LEN) };
        st.kernel.forward(&mut st.scratch, img_s);
        let dst = unsafe { std::slice::from_raw_parts_mut(out, out_len) };
        dst.copy_from_slice(&st.scratch.out);
    }
}

/// One Adam training step on a batch. Returns the loss before the update.
#[no_mangle]
pub extern "C" fn train_step(
    imgs: *const f64,
    objs: *const f64,
    cls: *const i32,
    bbox: *const f64,
    batch_n: usize,
    lr: f64,
) -> f64 {
    if batch_n == 0 || imgs.is_null() || objs.is_null() || cls.is_null() || bbox.is_null() {
        return 0.0;
    }
    if let Some(st) = global().as_mut() {
        let img_s = unsafe { std::slice::from_raw_parts(imgs, batch_n * IMG_LEN) };
        let obj_s = unsafe { std::slice::from_raw_parts(objs, batch_n * CELLS) };
        let cls_s = unsafe { std::slice::from_raw_parts(cls, batch_n * CELLS) };
        let box_s = unsafe { std::slice::from_raw_parts(bbox, batch_n * CELLS * 4) };
        let State {
            kernel,
            scratch,
            grads,
        } = st;
        return kernel_train_step(
            kernel, scratch, grads, img_s, obj_s, cls_s, box_s, batch_n, lr,
        );
    }
    0.0
}

/// Batch loss without gradients (same formula as `train_step`).
#[no_mangle]
pub extern "C" fn eval_loss(
    imgs: *const f64,
    objs: *const f64,
    cls: *const i32,
    bbox: *const f64,
    batch_n: usize,
) -> f64 {
    if batch_n == 0 || imgs.is_null() || objs.is_null() || cls.is_null() || bbox.is_null() {
        return 0.0;
    }
    if let Some(st) = global().as_mut() {
        let img_s = unsafe { std::slice::from_raw_parts(imgs, batch_n * IMG_LEN) };
        let obj_s = unsafe { std::slice::from_raw_parts(objs, batch_n * CELLS) };
        let cls_s = unsafe { std::slice::from_raw_parts(cls, batch_n * CELLS) };
        let box_s = unsafe { std::slice::from_raw_parts(bbox, batch_n * CELLS * 4) };
        let State {
            kernel, scratch, ..
        } = st;
        return eval_loss_kernel(kernel, scratch, img_s, obj_s, cls_s, box_s, batch_n);
    }
    0.0
}

// ---------------------------------------------------------------------------
// Native unit tests (host `cargo test`, no wasm needed)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn rand_vec(rng: &mut Rng, n: usize, lo: f64, hi: f64) -> Vec<f64> {
        (0..n).map(|_| lo + (hi - lo) * rng.next_f64()).collect()
    }

    /// Deterministic synthetic batch: random pixels; optionally 2 positive cells
    /// per image with random class / box targets in [0.2, 0.8).
    fn make_batch(
        seed: u32,
        batch_n: usize,
        n_classes: usize,
        with_positives: bool,
    ) -> (Vec<f64>, Vec<f64>, Vec<i32>, Vec<f64>) {
        let mut rng = Rng::new(seed);
        let imgs = rand_vec(&mut rng, batch_n * IMG_LEN, 0.0, 1.0);
        let mut objs = vec![0.0f64; batch_n * CELLS];
        let mut cls = vec![-1i32; batch_n * CELLS];
        let mut bbox = vec![0.0f64; batch_n * CELLS * 4];
        if with_positives {
            for bi in 0..batch_n {
                for p in 0..2 {
                    let c = (bi * 37 + p * 53 + 5) % CELLS;
                    if objs[bi * CELLS + c] > 0.5 {
                        continue;
                    }
                    objs[bi * CELLS + c] = 1.0;
                    cls[bi * CELLS + c] = ((bi + p) % n_classes) as i32;
                    for kk in 0..4 {
                        bbox[bi * CELLS * 4 + 4 * c + kk] = 0.2 + 0.6 * rng.next_f64();
                    }
                }
            }
        }
        (imgs, objs, cls, bbox)
    }

    fn count_positives(objs: &[f64]) -> usize {
        objs.iter().filter(|&&v| v > 0.5).count()
    }

    // ---- PRNG ----

    #[test]
    fn test_prng_known_sequence_seed1() {
        let expected: [u32; 8] = [
            270369, 67634689, 2647435461, 307599695, 2398689233, 745495504, 632435482, 435756210,
        ];
        let mut rng = Rng::new(1);
        for (i, &e) in expected.iter().enumerate() {
            let got = rng.next_u32();
            assert_eq!(got, e, "seed 1, index {}", i);
        }
    }

    #[test]
    fn test_prng_zero_seed_fallback() {
        let mut rng = Rng::new(0);
        assert_eq!(rng.state, 0x1F12_3BB5);
        let expected: [u32; 4] = [1425164135, 2680915048, 127437483, 3480344685];
        for (i, &e) in expected.iter().enumerate() {
            let got = rng.next_u32();
            assert_eq!(got, e, "seed 0 fallback, index {}", i);
        }
        // u() is next()/2^32
        let mut a = Rng::new(42);
        let mut b = Rng::new(42);
        for _ in 0..16 {
            let x = a.next_u32();
            let u = b.next_f64();
            assert_eq!(u, x as f64 / 4294967296.0);
            assert!((0.0..1.0).contains(&u));
        }
    }

    // ---- weight_count ----

    #[test]
    fn test_weight_count() {
        assert_eq!(weight_count(2), 6263);
        assert_eq!(weight_count_for(2), 6263);
        assert_eq!(weight_count(1), 6230);
        assert_eq!(weight_count(64), 8309);
        for c in 1..=64usize {
            assert_eq!(weight_count(c), 6032 + 33 * (5 + c));
        }
        assert_eq!(Kernel::blank(2).weights.len(), 6263);
    }

    // ---- init ----

    #[test]
    fn test_glorot_init_known_values() {
        let mut k = Kernel::blank(2);
        k.init(0);
        assert_eq!(k.weights.len(), 6263);
        assert_eq!(k.t, 0);
        assert!(k.m.iter().all(|&x| x == 0.0));
        assert!(k.v.iter().all(|&x| x == 0.0));
        assert!(k.weights.iter().all(|x| x.is_finite()));

        // Expected values computed from the contract PRNG/init with an
        // independent JS implementation (node).
        let expected: [(usize, f64); 10] = [
            (0, -0.08280518075324178),
            (1, 0.06115144711098897),
            (2, -0.2315738185280312),
            (215, 0.19025735977816174),
            (224, -0.16494843425850073),
            (1375, -0.11645587626844645),
            (1392, -0.0415974196692854),
            (5999, -0.10210869145475793),
            (6032, -0.06817898331422127),
            (6255, -0.06517276920080067),
        ];
        for (idx, exp) in expected {
            let got = k.weights[idx];
            let rel = (got - exp).abs() / exp.abs().max(1e-12);
            assert!(
                rel < 1e-12,
                "weight[{}] = {:.17e}, expected {:.17e}",
                idx,
                got,
                exp
            );
        }

        // Biases are zero (no RNG draw).
        assert!(k.weights[OFF_B1..OFF_B1 + N_B1].iter().all(|&x| x == 0.0));
        assert!(k.weights[OFF_B2..OFF_B2 + N_B2].iter().all(|&x| x == 0.0));
        assert!(k.weights[OFF_B3..OFF_B3 + N_B3].iter().all(|&x| x == 0.0));
        let bh = off_bh(7);
        assert!(k.weights[bh..bh + 7].iter().all(|&x| x == 0.0));

        // All weights within their Glorot limit.
        let lim1 = (6.0f64 / 99.0).sqrt();
        let lim2 = (6.0f64 / 216.0).sqrt();
        let lim3 = (6.0f64 / 432.0).sqrt();
        let limh = (6.0f64 / 39.0).sqrt();
        assert!(k.weights[OFF_W1..OFF_W1 + N_W1].iter().all(|&x| x.abs() <= lim1 + 1e-12));
        assert!(k.weights[OFF_W2..OFF_W2 + N_W2].iter().all(|&x| x.abs() <= lim2 + 1e-12));
        assert!(k.weights[OFF_W3..OFF_W3 + N_W3].iter().all(|&x| x.abs() <= lim3 + 1e-12));
        assert!(k.weights[OFF_WH..OFF_WH + 32 * 7].iter().all(|&x| x.abs() <= limh + 1e-12));
    }

    #[test]
    fn test_init_deterministic_and_resets_adam() {
        let mut a = Kernel::blank(3);
        a.init(1234567);
        let w = a.weights.clone();
        // Dirty the Adam state, then re-init the same seed.
        a.m.iter_mut().for_each(|x| *x = 0.5);
        a.v.iter_mut().for_each(|x| *x = 0.5);
        a.t = 99;
        a.init(1234567);
        assert_eq!(a.weights, w);
        assert!(a.m.iter().all(|&x| x == 0.0));
        assert!(a.v.iter().all(|&x| x == 0.0));
        assert_eq!(a.t, 0);

        let mut b = Kernel::blank(3);
        b.init(1234567);
        assert_eq!(a.weights, b.weights);

        // Different seed -> different weights; different C -> different count.
        let mut c = Kernel::blank(3);
        c.init(1234568);
        assert_ne!(a.weights, c.weights);
        let mut d = Kernel::blank(2);
        d.init(1234567);
        assert_eq!(d.weights.len(), weight_count_for(2));
        // Conv weights share the same PRNG prefix across C (head only differs).
        assert_eq!(&d.weights[..OFF_WH], &a.weights[..OFF_WH]);
    }

    // ---- forward ----

    #[test]
    fn test_forward_shape_and_finite() {
        let mut k = Kernel::blank(2);
        k.init(0);
        let mut s = Scratch::new(2);
        let mut rng = Rng::new(77);
        let img = rand_vec(&mut rng, IMG_LEN, 0.0, 1.0);
        k.forward(&mut s, &img);
        let nc = k.nc();
        assert_eq!(nc, 7);
        assert_eq!(s.out.len(), nc * CELLS);
        assert_eq!(s.out.len(), 7 * 144);
        assert!(s.out.iter().all(|v| v.is_finite()));

        // Deterministic on repeat.
        let mut out1 = s.out.clone();
        k.forward(&mut s, &img);
        assert_eq!(s.out, out1);
        // Convolutions applied ReLU -> hidden activations non-negative.
        assert!(s.a1.iter().all(|&v| v >= 0.0));
        assert!(s.a2.iter().all(|&v| v >= 0.0));
        assert!(s.a3.iter().all(|&v| v >= 0.0));
        // Not all zero.
        out1.sort_by(|a, b| a.partial_cmp(b).unwrap());
        assert!(out1.last().unwrap().abs() > 1e-6);

        // Different input -> different output.
        let img2 = rand_vec(&mut rng, IMG_LEN, 0.0, 1.0);
        k.forward(&mut s, &img2);
        assert_ne!(s.out, out1);
    }

    #[test]
    fn test_forward_zero_weights_and_head_bias_layout() {
        let mut k = Kernel::blank(2);
        let mut s = Scratch::new(2);
        let img = vec![0.3f64; IMG_LEN];
        k.forward(&mut s, &img);
        assert!(s.out.iter().all(|&v| v == 0.0));

        // Set only head biases: output must equal bh[oc] at every cell.
        let nc = k.nc();
        let bh = off_bh(nc);
        for oc in 0..nc {
            k.weights[bh + oc] = 0.25 * oc as f64 + 0.125;
        }
        k.forward(&mut s, &img);
        for oc in 0..nc {
            let want = 0.25 * oc as f64 + 0.125;
            for y in 0..GRID_H {
                for x in 0..GRID_W {
                    assert_eq!(s.out[(oc * GRID_H + y) * GRID_W + x], want);
                }
            }
        }
    }

    #[test]
    fn test_conv1_center_tap_and_padding() {
        let mut k = Kernel::blank(2);
        let mut s = Scratch::new(2);
        let mut rng = Rng::new(555);
        let img = rand_vec(&mut rng, IMG_LEN, 0.0, 1.0);

        // W1[0][0][1][1] = 1 -> center tap (2y, 2x); W1[0][1][0][0] = 2 -> top-left (2y-1,2x-1)
        let idx_center = ((0 * 3 + 0) * 3 + 1) * 3 + 1;
        let idx_tl = ((0 * 3 + 1) * 3 + 0) * 3 + 0;
        k.weights[OFF_W1 + idx_center] = 1.0;
        k.weights[OFF_W1 + idx_tl] = 2.0;
        // A negative center tap for oc=1 to exercise ReLU.
        let idx_neg = ((1 * 3 + 0) * 3 + 1) * 3 + 1;
        k.weights[OFF_W1 + idx_neg] = -1.0;

        k.forward(&mut s, &img);
        for y in 0..H1 {
            for x in 0..W1 {
                let mut want = img[(0 * IMG_H + 2 * y) * IMG_W + 2 * x];
                if y > 0 && x > 0 {
                    want += 2.0 * img[(1 * IMG_H + (2 * y - 1)) * IMG_W + (2 * x - 1)];
                }
                let got = s.a1[(0 * H1 + y) * W1 + x];
                assert!(
                    (got - want.max(0.0)).abs() < 1e-12,
                    "a1[0,{},{}] = {}, want {}",
                    y,
                    x,
                    got,
                    want.max(0.0)
                );
                // oc 1: -img[0][2y][2x] -> ReLU -> 0
                assert_eq!(s.a1[(1 * H1 + y) * W1 + x], 0.0);
                // oc 2..7: zero
                for oc in 2..C1 {
                    assert_eq!(s.a1[(oc * H1 + y) * W1 + x], 0.0);
                }
            }
        }
    }

    #[test]
    fn test_forward_matches_naive_reference() {
        // Independent re-implementation with ky,kx,ic summation order.
        fn naive_conv(
            input: &[f64],
            cin: usize,
            hin: usize,
            win: usize,
            w: &[f64],
            b: &[f64],
            cout: usize,
        ) -> Vec<f64> {
            let hout = (hin + 2 - 3) / 2 + 1;
            let wout = (win + 2 - 3) / 2 + 1;
            let mut out = vec![0.0; cout * hout * wout];
            for oc in 0..cout {
                for y in 0..hout {
                    for x in 0..wout {
                        let mut acc = b[oc];
                        for ky in 0..3usize {
                            for kx in 0..3usize {
                                let iy = 2 * y as isize - 1 + ky as isize;
                                let ix = 2 * x as isize - 1 + kx as isize;
                                if iy >= 0
                                    && iy < hin as isize
                                    && ix >= 0
                                    && ix < win as isize
                                {
                                    for ic in 0..cin {
                                        let wi = ((oc * cin + ic) * 3 + ky) * 3 + kx;
                                        acc += input[(ic * hin + iy as usize) * win + ix as usize]
                                            * w[wi];
                                    }
                                }
                            }
                        }
                        out[(oc * hout + y) * wout + x] = acc.max(0.0);
                    }
                }
            }
            out
        }
        fn naive_head(a3: &[f64], w: &[f64], b: &[f64], nc: usize) -> Vec<f64> {
            let mut out = vec![0.0; nc * CELLS];
            for oc in 0..nc {
                for c in 0..CELLS {
                    let mut acc = b[oc];
                    for ic in 0..C3 {
                        acc += a3[ic * CELLS + c] * w[oc * C3 + ic];
                    }
                    out[oc * CELLS + c] = acc;
                }
            }
            out
        }

        let n_classes = 3;
        let nc = 5 + n_classes;
        let mut k = Kernel::blank(n_classes);
        k.init(2024);
        let mut s = Scratch::new(n_classes);
        let mut rng = Rng::new(88);
        let img = rand_vec(&mut rng, IMG_LEN, 0.0, 1.0);

        k.forward(&mut s, &img);
        let w = &k.weights;
        let e1 = naive_conv(
            &img,
            IMG_C,
            IMG_H,
            IMG_W,
            &w[OFF_W1..OFF_W1 + N_W1],
            &w[OFF_B1..OFF_B1 + N_B1],
            C1,
        );
        let e2 = naive_conv(
            &e1,
            C1,
            H1,
            W1,
            &w[OFF_W2..OFF_W2 + N_W2],
            &w[OFF_B2..OFF_B2 + N_B2],
            C2,
        );
        let e3 = naive_conv(
            &e2,
            C2,
            H2,
            W2,
            &w[OFF_W3..OFF_W3 + N_W3],
            &w[OFF_B3..OFF_B3 + N_B3],
            C3,
        );
        let bh = off_bh(nc);
        let eo = naive_head(&e3, &w[OFF_WH..OFF_WH + 32 * nc], &w[bh..bh + nc], nc);

        for i in 0..L1 {
            assert!((s.a1[i] - e1[i]).abs() < 1e-12, "a1[{}]", i);
        }
        for i in 0..L2 {
            assert!((s.a2[i] - e2[i]).abs() < 1e-12, "a2[{}]", i);
        }
        for i in 0..L3 {
            assert!((s.a3[i] - e3[i]).abs() < 1e-12, "a3[{}]", i);
        }
        for i in 0..nc * CELLS {
            let tol = 1e-9 * eo[i].abs().max(1.0);
            assert!((s.out[i] - eo[i]).abs() <= tol, "out[{}]", i);
        }
    }

    // ---- loss sanity ----

    #[test]
    fn test_loss_hand_computed() {
        // Zero weights/bias => every logit is 0.
        // obj: bce(0, t) = ln 2 for any t.   cls: softmax uniform => CE = ln C.
        // box: sigma(0) = 0.5; targets 0.25 => |0.5-0.25| = 0.25, sum over 4 = 1 => 5 * 1 / P * P = 5.
        let n_classes = 2;
        let batch_n = 2;
        let k = Kernel::blank(n_classes);
        let mut s = Scratch::new(n_classes);
        let (imgs, mut objs, mut cls, mut bbox) = make_batch(11, batch_n, n_classes, true);
        let p = count_positives(&objs);
        assert_eq!(p, 4);
        for v in bbox.iter_mut() {
            *v = 0.25;
        }
        for v in cls.iter_mut() {
            if *v >= 0 {
                *v = 0;
            }
        }
        // P == 0 sanity first: only obj term.
        let zero_objs = vec![0.0f64; batch_n * CELLS];
        let l_p0 = eval_loss_kernel(&k, &mut s, &imgs, &zero_objs, &cls, &bbox, batch_n);
        let ln2 = 2.0f64.ln();
        assert!(
            (l_p0 - ln2).abs() < 1e-12,
            "P=0 all-zero model loss {} != ln2 {}",
            l_p0,
            ln2
        );

        // P > 0: L = ln2 + ln(C) + 5.
        // Perturb objs for positives (still bce=ln2 at o=0 regardless of t).
        for v in objs.iter_mut() {
            if *v > 0.5 {
                *v = 1.0;
            }
        }
        let l = eval_loss_kernel(&k, &mut s, &imgs, &objs, &cls, &bbox, batch_n);
        let want = ln2 + (n_classes as f64).ln() + 5.0;
        assert!(
            (l - want).abs() < 1e-12,
            "hand-computed loss {} != {}",
            l,
            want
        );

        // compute_grads returns the same loss.
        let mut grads = vec![0.0; k.weights.len()];
        let lg = compute_grads(&k, &mut s, &mut grads, &imgs, &objs, &cls, &bbox, batch_n);
        assert!((lg - l).abs() < 1e-14);
        // All gradients finite.
        assert!(grads.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn test_loss_with_known_head_bias() {
        // Only head biases set: obj logit o0 (patched per channel), class logits c0,c1,
        // box logits r0..r3; compare eval_loss against a direct scalar computation.
        let n_classes = 2;
        let batch_n = 1;
        let mut k = Kernel::blank(n_classes);
        let nc = k.nc();
        let bh = off_bh(nc);
        let vals = [0.3f64, -0.2, 0.4, 0.7, -0.5, 0.1, -0.8];
        for i in 0..nc {
            k.weights[bh + i] = vals[i];
        }
        let mut s = Scratch::new(n_classes);
        let imgs = vec![0.1f64; IMG_LEN];
        let mut objs = vec![0.0f64; CELLS];
        let mut cls = vec![-1i32; CELLS];
        let mut bbox = vec![0.0f64; CELLS * 4];
        let cell = 42usize;
        objs[cell] = 1.0;
        cls[cell] = 1;
        bbox[4 * cell..4 * cell + 4].copy_from_slice(&[0.2, 0.9, 0.4, 0.6]);

        let l = eval_loss_kernel(
            &k,
            &mut s,
            &imgs,
            &objs,
            &cls,
            &bbox,
            batch_n,
        );

        let o = vals[0];
        let bce = if o > 0.0 { o } else { 0.0 } - o * 1.0 + (1.0 + (-o.abs()).exp()).ln();
        let mut l_obj = bce; // positive cell
        for _ in 0..(CELLS - 1) {
            // negative cells: t=0, o = vals[0]
            l_obj += if o > 0.0 { o } else { 0.0 } + (1.0 + (-o.abs()).exp()).ln();
        }
        l_obj /= CELLS as f64;

        let z = [vals[5], vals[6]];
        let m = z[0].max(z[1]);
        let e0 = (z[0] - m).exp();
        let e1 = (z[1] - m).exp();
        let l_cls = -(e1 / (e0 + e1)).ln();

        let sig = |x: f64| 1.0 / (1.0 + (-x).exp());
        let targets = [0.2, 0.9, 0.4, 0.6];
        let mut l_box = 0.0;
        for kk in 0..4 {
            l_box += 5.0 * (sig(vals[1 + kk]) - targets[kk]).abs();
        }
        let want = l_obj + l_cls + l_box;
        assert!(
            (l - want).abs() < 1e-12,
            "known-bias loss {} != {}",
            l,
            want
        );
    }

    // ---- finite-difference gradient check ----

    #[test]
    fn test_finite_difference_gradients() {
        let n_classes = 2;
        let batch_n = 2;
        let (imgs, objs, cls, bbox) = make_batch(2024, batch_n, n_classes, true);
        let p = count_positives(&objs);
        assert_eq!(p, 4);

        let mut k = Kernel::blank(n_classes);
        k.init(12345);
        let mut s = Scratch::new(n_classes);
        let mut grads = vec![0.0; k.weights.len()];
        let loss0 = compute_grads(
            &k, &mut s, &mut grads, &imgs, &objs, &cls, &bbox, batch_n,
        );
        assert!(loss0.is_finite());
        assert!(grads.iter().all(|v| v.is_finite()));

        // ~20 parameters spread across conv1/conv2/conv3/head weights and all biases.
        let nc = k.nc();
        let bh = off_bh(nc);
        let plan: [(usize, usize, usize); 8] = [
            (OFF_W1, N_W1, 4),
            (OFF_B1, N_B1, 1),
            (OFF_W2, N_W2, 4),
            (OFF_B2, N_B2, 1),
            (OFF_W3, N_W3, 4),
            (OFF_B3, N_B3, 1),
            (OFF_WH, 32 * nc, 4),
            (bh, nc, 1),
        ];
        let mut idxs: Vec<usize> = Vec::new();
        let mut rng = Rng::new(4242);
        for &(start, len, count) in &plan {
            for _ in 0..count {
                let idx = start + (rng.next_u32() as usize % len);
                if !idxs.contains(&idx) {
                    idxs.push(idx);
                }
            }
        }
        assert_eq!(idxs.len(), 20, "expected 20 distinct parameters");

        let h = 1e-6f64;
        let mut max_rel = 0.0f64;
        let mut max_abs = 0.0f64;
        for &i in &idxs {
            let orig = k.weights[i];
            k.weights[i] = orig + h;
            let lp = eval_loss_kernel(&k, &mut s, &imgs, &objs, &cls, &bbox, batch_n);
            k.weights[i] = orig - h;
            let lm = eval_loss_kernel(&k, &mut s, &imgs, &objs, &cls, &bbox, batch_n);
            k.weights[i] = orig;

            let num = (lp - lm) / (2.0 * h);
            let ana = grads[i];
            let diff = (num - ana).abs();
            let scale = num.abs().max(ana.abs()).max(1e-8);
            let rel = diff / scale;
            let abs_err = diff;
            max_rel = max_rel.max(rel);
            max_abs = max_abs.max(abs_err);
            assert!(
                diff <= 1e-6 * num.abs().max(ana.abs()) + 1e-8,
                "param {}: numeric {:.10e} analytic {:.10e} diff {:.3e} rel {:.3e}",
                i,
                num,
                ana,
                diff,
                rel
            );
        }
        eprintln!(
            "finite-difference check: 20 params, max rel {:.3e}, max abs {:.3e}",
            max_rel, max_abs
        );
    }

    #[test]
    fn test_finite_difference_gradients_p0() {
        // Objectness-only batch (P == 0): gradients of cls/box terms must be zero
        // and the remaining obj gradients must match finite differences.
        let n_classes = 3;
        let batch_n = 2;
        let (imgs, objs, cls, bbox) = make_batch(99, batch_n, n_classes, false);
        assert_eq!(count_positives(&objs), 0);

        let mut k = Kernel::blank(n_classes);
        k.init(777);
        let mut s = Scratch::new(n_classes);
        let mut grads = vec![0.0; k.weights.len()];
        let l = compute_grads(&k, &mut s, &mut grads, &imgs, &objs, &cls, &bbox, batch_n);
        assert!(l.is_finite());
        assert!(l > 0.0);
        assert!(grads.iter().all(|v| v.is_finite()));

        // head weights/bias for class + box channels (oc >= 1) must have zero grad
        let nc = k.nc();
        let bh = off_bh(nc);
        for oc in 1..nc {
            assert_eq!(grads[bh + oc], 0.0);
            for ic in 0..C3 {
                assert_eq!(grads[OFF_WH + oc * C3 + ic], 0.0);
            }
        }

        // Finite differences on a handful of params (incl. obj head row and biases).
        let mut idxs = vec![0usize, 100, 215, 216, 224, 500, 1376, 1392, 2000, 6000, 6032, 6032 + 31, bh];
        idxs.push(OFF_WH + 2 * C3 + 5);
        let h = 1e-6f64;
        for &i in &idxs {
            let orig = k.weights[i];
            k.weights[i] = orig + h;
            let lp = eval_loss_kernel(&k, &mut s, &imgs, &objs, &cls, &bbox, batch_n);
            k.weights[i] = orig - h;
            let lm = eval_loss_kernel(&k, &mut s, &imgs, &objs, &cls, &bbox, batch_n);
            k.weights[i] = orig;
            let num = (lp - lm) / (2.0 * h);
            let ana = grads[i];
            let diff = (num - ana).abs();
            assert!(
                diff <= 1e-6 * num.abs().max(ana.abs()) + 1e-8,
                "P=0 param {}: numeric {:.10e} analytic {:.10e} diff {:.3e}",
                i,
                num,
                ana,
                diff
            );
        }
    }

    // ---- P == 0 / train_step edge cases ----

    #[test]
    fn test_p0_batch_train_step_no_nan() {
        let n_classes = 2;
        let batch_n = 3;
        let (imgs, objs, cls, bbox) = make_batch(5, batch_n, n_classes, false);
        assert_eq!(count_positives(&objs), 0);

        let mut k = Kernel::blank(n_classes);
        k.init(0);
        let mut s = Scratch::new(n_classes);
        let mut grads = vec![0.0; k.weights.len()];

        let l0 = eval_loss_kernel(&k, &mut s, &imgs, &objs, &cls, &bbox, batch_n);
        assert!(l0.is_finite());

        let lt = kernel_train_step(
            &mut k,
            &mut s,
            &mut grads,
            &imgs,
            &objs,
            &cls,
            &bbox,
            batch_n,
            1e-3,
        );
        assert!(lt.is_finite(), "loss must be finite, got {}", lt);
        assert!((lt - l0).abs() < 1e-12);
        assert_eq!(k.t, 1);
        assert!(
            k.weights.iter().all(|v| v.is_finite()),
            "weights must stay finite"
        );
        assert!(k.m.iter().all(|v| v.is_finite()));
        assert!(k.v.iter().all(|v| v.is_finite()));
        assert!(grads.iter().all(|v| v.is_finite()));

        // Class/box head rows receive zero gradient with no positives, and m stays 0 there.
        let nc = k.nc();
        let bh = off_bh(nc);
        for oc in 1..nc {
            assert_eq!(k.m[bh + oc], 0.0);
            for ic in 0..C3 {
                assert_eq!(k.m[OFF_WH + oc * C3 + ic], 0.0);
            }
        }

        // One more step still fine.
        let l1 = kernel_train_step(
            &mut k,
            &mut s,
            &mut grads,
            &imgs,
            &objs,
            &cls,
            &bbox,
            batch_n,
            1e-3,
        );
        assert!(l1.is_finite());
        assert_eq!(k.t, 2);
        assert!(k.weights.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn test_train_step_adam_semantics() {
        let n_classes = 2;
        let batch_n = 2;
        let (imgs, objs, cls, bbox) = make_batch(31337, batch_n, n_classes, true);
        let mut k = Kernel::blank(n_classes);
        k.init(42);
        let mut s = Scratch::new(n_classes);
        let mut grads = vec![0.0; k.weights.len()];

        // lr = 0: loss returned, t increments, weights unchanged.
        let w_before = k.weights.clone();
        let l0 = kernel_train_step(
            &mut k,
            &mut s,
            &mut grads,
            &imgs,
            &objs,
            &cls,
            &bbox,
            batch_n,
            0.0,
        );
        assert!(l0.is_finite());
        assert_eq!(k.t, 1);
        assert_eq!(k.weights, w_before);

        // m/v updated by grads even with lr = 0; bias-corrected mhat = g for t=1.
        let m_after = k.m.clone();
        for i in 0..k.weights.len() {
            assert!((m_after[i] - 0.1 * grads[i]).abs() < 1e-15);
        }

        // lr > 0: weights move, loss matches eval_loss on pre-update weights.
        let mut k2 = Kernel::blank(n_classes);
        k2.init(42);
        let mut s2 = Scratch::new(n_classes);
        let mut grads2 = vec![0.0; k2.weights.len()];
        let l_eval = eval_loss_kernel(&k2, &mut s2, &imgs, &objs, &cls, &bbox, batch_n);
        let l_step = kernel_train_step(
            &mut k2,
            &mut s2,
            &mut grads2,
            &imgs,
            &objs,
            &cls,
            &bbox,
            batch_n,
            1e-2,
        );
        assert!((l_step - l_eval).abs() < 1e-14);
        assert_eq!(k2.t, 1);
        assert_ne!(k2.weights, w_before);
        assert!(k2.weights.iter().all(|v| v.is_finite()));

        // Verify one Adam update by hand on the first parameter.
        let g = grads2[0];
        let m = 0.1 * g;
        let v = 0.001 * g * g;
        let mhat = m / 0.1;
        let vhat = v / 0.001;
        let expect = w_before[0] - 1e-2 * mhat / (vhat.sqrt() + 1e-8);
        assert!((k2.weights[0] - expect).abs() < 1e-14);

        // Second step: t = 2, bias correction uses 1 - 0.9^2.
        let l = kernel_train_step(
            &mut k2,
            &mut s2,
            &mut grads2,
            &imgs,
            &objs,
            &cls,
            &bbox,
            batch_n,
            1e-2,
        );
        assert!(l.is_finite());
        assert_eq!(k2.t, 2);
        assert!(k2.weights.iter().all(|v| v.is_finite()));
    }

    // ---- weights get/set roundtrip ----

    #[test]
    fn test_get_set_weights_roundtrip() {
        let mut k = Kernel::blank(2);
        k.init(77);
        let mut buf = vec![0.0f64; k.weights.len()];
        buf.copy_from_slice(&k.weights);

        let mut k2 = Kernel::blank(2);
        k2.init(0);
        assert_ne!(k2.weights, buf);
        k2.weights.copy_from_slice(&buf);
        assert_eq!(k2.weights, buf);
        assert_eq!(k2.weights.len(), 6263);

        // Roundtrip via kernel: mutate, copy out, copy back.
        k2.weights[5] += 1.25;
        let mut buf2 = vec![0.0f64; k2.weights.len()];
        buf2.copy_from_slice(&k2.weights);
        let mut k3 = Kernel::blank(2);
        k3.weights.copy_from_slice(&buf2);
        assert_eq!(k3.weights[5], k.weights[5] + 1.25);
        assert!(k3.weights[5].is_finite());

        // set_weights does not reset Adam state or t.
        k2.t = 7;
        k2.m[3] = 0.5;
        k2.weights.copy_from_slice(&buf);
        assert_eq!(k2.t, 7);
        assert_eq!(k2.m[3], 0.5);
    }

    // ---- exports ----

    #[test]
    fn test_alloc_dealloc() {
        let p = alloc(1024);
        assert!(!p.is_null());
        assert_eq!(p as usize % 8, 0);
        unsafe {
            std::slice::from_raw_parts_mut(p, 1024).fill(0xAB);
            assert_eq!(*p, 0xAB);
        }
        dealloc(p, 1024);
        let q = alloc(0);
        assert!(!q.is_null());
        dealloc(q, 0);
        // Null dealloc is a no-op.
        dealloc(std::ptr::null_mut(), 16);
    }

    #[test]
    fn test_extern_api_smoke() {
        // The only test that touches the global kernel state.
        assert_eq!(weight_count(2), 6263);
        init(0, 2);

        let n = weight_count(2);
        let mut w = vec![0.0f64; n];
        get_weights(w.as_mut_ptr());
        assert!(w.iter().all(|v| v.is_finite()));

        let img = vec![0.25f64; IMG_LEN];
        let mut out = vec![0.0f64; 7 * CELLS];
        forward(img.as_ptr(), out.as_mut_ptr());
        assert!(out.iter().all(|v| v.is_finite()));
        assert!(out.iter().any(|&v| v != 0.0));

        let (imgs, objs, cls, bbox) = make_batch(7, 1, 2, true);
        let l0 = eval_loss(
            imgs.as_ptr(),
            objs.as_ptr(),
            cls.as_ptr(),
            bbox.as_ptr(),
            1,
        );
        assert!(l0.is_finite());
        let l1 = train_step(
            imgs.as_ptr(),
            objs.as_ptr(),
            cls.as_ptr(),
            bbox.as_ptr(),
            1,
            1e-3,
        );
        assert!(l1.is_finite());
        assert!((l0 - l1).abs() < 1e-12);

        let mut w2 = vec![0.0f64; n];
        get_weights(w2.as_mut_ptr());
        assert!(w.iter().zip(w2.iter()).any(|(a, b)| a != b));
        assert!(w2.iter().all(|v| v.is_finite()));

        // set_weights roundtrip through the C ABI.
        set_weights(w.as_ptr());
        let mut w3 = vec![0.0f64; n];
        get_weights(w3.as_mut_ptr());
        assert_eq!(w, w3);

        // Forward after restoring weights matches first forward.
        let mut out2 = vec![0.0f64; 7 * CELLS];
        forward(img.as_ptr(), out2.as_mut_ptr());
        assert_eq!(out, out2);
    }
}
