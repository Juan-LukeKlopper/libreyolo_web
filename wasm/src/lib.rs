//! dect-nano training kernel for the `dect` project.
//!
//! Raw C-ABI WebAssembly module (`cdylib`, no dependencies, no wasm-bindgen).
//! Implements the math from `CONTRACT.md` section 1:
//!
//! * input image: 3x72x128 RGB, CHW f64, value `rgb/255`
//! * conv 3->8 k3 s2 p1 -> ReLU  (64x36)
//! * conv 8->16 k3 s2 p1 -> ReLU (32x18)
//! * conv 16->32 k3 s2 p1 -> ReLU (16x9)
//! * head 1x1 conv 32->(5+C): per cell `[obj_logit, tx, ty, tw, th, class...]`
//!
//! Internals are NHWC f32 with f32x4 SIMD inner loops (wasm `simd128`); the
//! external ABI stays f64 and the canonical f64 weight order is unchanged.
//!
//! Exported raw C-ABI symbols (external numbers f64 unless noted):
//! `alloc`, `dealloc`, `weight_count`, `init`, `get_weights`, `set_weights`,
//! `forward`, `train_step`, `eval_loss`, `grad_accum`, `get_grads`,
//! `apply_grads`, plus the linear `memory` export.
//!
//! Weight vector layout (flat canonical order, f32 internally):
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

#[inline]
fn round_up4(n: usize) -> usize {
    (n + 3) & !3
}

// ---------------------------------------------------------------------------
// f32x4 SIMD helpers (wasm simd128; portable fallback for native tests)
// ---------------------------------------------------------------------------

#[cfg(target_arch = "wasm32")]
mod simd {
    use std::arch::wasm32::{f32x4_add, f32x4_max, f32x4_mul, f32x4_splat, v128, v128_load, v128_store};

    #[derive(Clone, Copy)]
    #[repr(transparent)]
    pub struct V4(pub v128);

    #[inline]
    pub unsafe fn load(p: *const f32) -> V4 {
        V4(v128_load(p as *const v128))
    }

    #[inline]
    pub unsafe fn store(p: *mut f32, v: V4) {
        v128_store(p as *mut v128, v.0);
    }

    #[inline]
    pub fn splat(x: f32) -> V4 {
        V4(f32x4_splat(x))
    }

    #[inline]
    pub fn add(a: V4, b: V4) -> V4 {
        V4(f32x4_add(a.0, b.0))
    }

    #[inline]
    pub fn mul(a: V4, b: V4) -> V4 {
        V4(f32x4_mul(a.0, b.0))
    }

    #[inline]
    pub fn max(a: V4, b: V4) -> V4 {
        V4(f32x4_max(a.0, b.0))
    }

    #[inline]
    pub fn zero() -> V4 {
        V4(f32x4_splat(0.0))
    }
}

#[cfg(not(target_arch = "wasm32"))]
mod simd {
    #[derive(Clone, Copy)]
    pub struct V4(pub [f32; 4]);

    #[inline]
    pub unsafe fn load(p: *const f32) -> V4 {
        V4([*p, *p.add(1), *p.add(2), *p.add(3)])
    }

    #[inline]
    pub unsafe fn store(p: *mut f32, v: V4) {
        *p = v.0[0];
        *p.add(1) = v.0[1];
        *p.add(2) = v.0[2];
        *p.add(3) = v.0[3];
    }

    #[inline]
    pub fn splat(x: f32) -> V4 {
        V4([x; 4])
    }

    #[inline]
    pub fn add(a: V4, b: V4) -> V4 {
        V4([a.0[0] + b.0[0], a.0[1] + b.0[1], a.0[2] + b.0[2], a.0[3] + b.0[3]])
    }

    #[inline]
    pub fn mul(a: V4, b: V4) -> V4 {
        V4([a.0[0] * b.0[0], a.0[1] * b.0[1], a.0[2] * b.0[2], a.0[3] * b.0[3]])
    }

    #[inline]
    pub fn max(a: V4, b: V4) -> V4 {
        V4([
            a.0[0].max(b.0[0]),
            a.0[1].max(b.0[1]),
            a.0[2].max(b.0[2]),
            a.0[3].max(b.0[3]),
        ])
    }

    #[inline]
    pub fn zero() -> V4 {
        V4([0.0; 4])
    }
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
// Scratch buffers (hoisted per-call allocations)
// ---------------------------------------------------------------------------

/// Reusable activation / gradient buffers for one image at a time.
/// Activations are NHWC f32; head outputs are per-cell `[cell * nc_pad + oc]`.
pub struct Scratch {
    a1: Vec<f32>,   // H1*W1*C1
    a2: Vec<f32>,   // H2*W2*C2
    a3: Vec<f32>,   // H3*W3*C3
    out: Vec<f32>,  // CELLS*nc_pad
    dout: Vec<f32>, // CELLS*nc_pad
    d1: Vec<f32>,   // H1*W1*C1
    d2: Vec<f32>,   // H2*W2*C2
    d3: Vec<f32>,   // H3*W3*C3
    inp: Vec<f32>,  // IMG_H*IMG_W*IMG_C NHWC f32
    nc_pad: usize,
    // Gradient accumulators, layer-transposed for SIMD accumulation.
    gw1: Vec<f32>, // [ky][kx][ic][oc]
    gb1: Vec<f32>, // [oc]
    gw2: Vec<f32>,
    gb2: Vec<f32>,
    gw3: Vec<f32>,
    gb3: Vec<f32>,
    gwh: Vec<f32>, // [ic][oc_pad]
    gbh: Vec<f32>, // [oc_pad]
}

impl Scratch {
    pub fn new(n_classes: usize) -> Self {
        let nc = 5 + n_classes.clamp(1, NC_MAX);
        let nc_pad = round_up4(nc);
        Scratch {
            a1: vec![0.0; L1],
            a2: vec![0.0; L2],
            a3: vec![0.0; L3],
            out: vec![0.0; CELLS * nc_pad],
            dout: vec![0.0; CELLS * nc_pad],
            d1: vec![0.0; L1],
            d2: vec![0.0; L2],
            d3: vec![0.0; L3],
            inp: vec![0.0; IMG_LEN],
            nc_pad,
            gw1: vec![0.0; 9 * IMG_C * C1],
            gb1: vec![0.0; C1],
            gw2: vec![0.0; 9 * C1 * C2],
            gb2: vec![0.0; C2],
            gw3: vec![0.0; 9 * C2 * C3],
            gb3: vec![0.0; C3],
            gwh: vec![0.0; C3 * nc_pad],
            gbh: vec![0.0; nc_pad],
        }
    }

    fn zero_grads(&mut self) {
        self.gw1.fill(0.0);
        self.gb1.fill(0.0);
        self.gw2.fill(0.0);
        self.gb2.fill(0.0);
        self.gw3.fill(0.0);
        self.gb3.fill(0.0);
        self.gwh.fill(0.0);
        self.gbh.fill(0.0);
    }
}

// ---------------------------------------------------------------------------
// Kernel (weights + Adam state + derived SIMD weight layouts)
// ---------------------------------------------------------------------------

#[derive(Clone)]
pub struct Kernel {
    pub n_classes: usize,
    pub weights: Vec<f32>, // canonical layout, f32
    pub m: Vec<f32>,
    pub v: Vec<f32>,
    pub t: u64,
    // Derived layouts, rebuilt by `sync_weights`.
    w1f: Vec<f32>, // conv forward [ky][kx][ic][oc]
    w1b: Vec<f32>, // conv dinput [ky][kx][oc][ic]
    b1: Vec<f32>,
    w2f: Vec<f32>,
    w2b: Vec<f32>,
    b2: Vec<f32>,
    w3f: Vec<f32>,
    w3b: Vec<f32>,
    b3: Vec<f32>,
    whf: Vec<f32>, // head forward [ic][oc_pad]
    bhp: Vec<f32>, // head bias padded to nc_pad
}

/// Transpose canonical conv weights `[oc][ic][ky][kx]` into both SIMD layouts.
fn build_conv_weights(
    canon: &[f32],
    cin: usize,
    cout: usize,
) -> (Vec<f32>, Vec<f32>) {
    let mut wf = vec![0.0f32; cin * 9 * cout];
    let mut wb = vec![0.0f32; cin * 9 * cout];
    for oc in 0..cout {
        for ic in 0..cin {
            for kk in 0..9usize {
                let v = canon[(oc * cin + ic) * 9 + kk];
                wf[(kk * cin + ic) * cout + oc] = v;
                wb[(kk * cout + oc) * cin + ic] = v;
            }
        }
    }
    (wf, wb)
}

impl Kernel {
    #[inline]
    pub fn nc(&self) -> usize {
        5 + self.n_classes
    }

    #[inline]
    pub fn nc_pad(&self) -> usize {
        round_up4(self.nc())
    }

    /// Allocate a kernel with zero weights and zero Adam state.
    pub fn blank(n_classes: usize) -> Self {
        let n_classes = n_classes.clamp(1, NC_MAX);
        let n = weight_count_for(n_classes);
        let mut k = Kernel {
            n_classes,
            weights: vec![0.0; n],
            m: vec![0.0; n],
            v: vec![0.0; n],
            t: 0,
            w1f: Vec::new(),
            w1b: Vec::new(),
            b1: vec![0.0; C1],
            w2f: Vec::new(),
            w2b: Vec::new(),
            b2: vec![0.0; C2],
            w3f: Vec::new(),
            w3b: Vec::new(),
            b3: vec![0.0; C3],
            whf: Vec::new(),
            bhp: vec![0.0; round_up4(5 + n_classes)],
        };
        k.sync_weights();
        k
    }

    /// Rebuild derived SIMD layouts from the canonical f32 weight vector.
    pub fn sync_weights(&mut self) {
        let nc = self.nc();
        let ncp = self.nc_pad();
        let w = &self.weights;
        let (w1f, w1b) = build_conv_weights(&w[OFF_W1..OFF_W1 + N_W1], IMG_C, C1);
        let (w2f, w2b) = build_conv_weights(&w[OFF_W2..OFF_W2 + N_W2], C1, C2);
        let (w3f, w3b) = build_conv_weights(&w[OFF_W3..OFF_W3 + N_W3], C2, C3);
        self.w1f = w1f;
        self.w1b = w1b;
        self.b1.copy_from_slice(&w[OFF_B1..OFF_B1 + N_B1]);
        self.w2f = w2f;
        self.w2b = w2b;
        self.b2.copy_from_slice(&w[OFF_B2..OFF_B2 + N_B2]);
        self.w3f = w3f;
        self.w3b = w3b;
        self.b3.copy_from_slice(&w[OFF_B3..OFF_B3 + N_B3]);

        let mut whf = vec![0.0f32; C3 * ncp];
        for oc in 0..nc {
            for ic in 0..C3 {
                whf[ic * ncp + oc] = w[OFF_WH + oc * C3 + ic];
            }
        }
        self.whf = whf;
        self.bhp.fill(0.0);
        let bh = off_bh(nc);
        self.bhp[..nc].copy_from_slice(&w[bh..bh + nc]);
    }

    /// Copy canonical f64 weights into the kernel and rebuild derived layouts.
    pub fn set_weights_f64(&mut self, src: &[f64]) {
        assert_eq!(src.len(), self.weights.len());
        for (dst, &s) in self.weights.iter_mut().zip(src.iter()) {
            *dst = s as f32;
        }
        self.sync_weights();
    }

    /// Copy canonical weights out as f64.
    pub fn get_weights_f64(&self) -> Vec<f64> {
        self.weights.iter().map(|&v| v as f64).collect()
    }

    /// Glorot-uniform init via xorshift32; zero biases / Adam state; t = 0.
    pub fn init(&mut self, seed: u32) {
        let nc = self.nc();
        debug_assert_eq!(self.weights.len(), weight_count_for(self.n_classes));
        self.weights.fill(0.0);
        let mut rng = Rng::new(seed);

        // conv1: 3 -> 8, k=3
        let lim1 = (6.0 / ((3 * 9 + 8 * 9) as f64)).sqrt();
        for i in 0..N_W1 {
            self.weights[OFF_W1 + i] = ((2.0 * rng.next_f64() - 1.0) * lim1) as f32;
        }
        // conv2: 8 -> 16, k=3
        let lim2 = (6.0 / ((8 * 9 + 16 * 9) as f64)).sqrt();
        for i in 0..N_W2 {
            self.weights[OFF_W2 + i] = ((2.0 * rng.next_f64() - 1.0) * lim2) as f32;
        }
        // conv3: 16 -> 32, k=3
        let lim3 = (6.0 / ((16 * 9 + 32 * 9) as f64)).sqrt();
        for i in 0..N_W3 {
            self.weights[OFF_W3 + i] = ((2.0 * rng.next_f64() - 1.0) * lim3) as f32;
        }
        // head: 32 -> nc, k=1
        let limh = (6.0 / ((32 + nc) as f64)).sqrt();
        for i in 0..(32 * nc) {
            self.weights[OFF_WH + i] = ((2.0 * rng.next_f64() - 1.0) * limh) as f32;
        }

        self.m.fill(0.0);
        self.v.fill(0.0);
        self.t = 0;
        self.sync_weights();
    }

    /// Forward pass for one image (`img` = CHW f64). Writes logits into `s.out`
    /// cell-major `[cell * nc_pad + oc]`.
    pub fn forward(&self, s: &mut Scratch, img: &[f64]) {
        debug_assert_eq!(img.len(), IMG_LEN);
        debug_assert_eq!(s.a1.len(), L1);
        debug_assert_eq!(s.a2.len(), L2);
        debug_assert_eq!(s.a3.len(), L3);
        let nc = self.nc();
        let ncp = s.nc_pad;
        debug_assert_eq!(s.out.len(), ncp * CELLS);
        debug_assert_eq!(ncp, self.nc_pad());

        // CHW f64 -> NHWC f32.
        {
            let dst = s.inp.as_mut_ptr();
            unsafe {
                for c in 0..IMG_C {
                    for y in 0..IMG_H {
                        for x in 0..IMG_W {
                            let v = img[(c * IMG_H + y) * IMG_W + x] as f32;
                            *dst.add((y * IMG_W + x) * IMG_C + c) = v;
                        }
                    }
                }
            }
        }

        conv_forward_f32(
            &s.inp,
            IMG_C,
            IMG_H,
            IMG_W,
            &self.w1f,
            &self.b1,
            C1,
            &mut s.a1,
        );
        conv_forward_f32(
            &s.a1,
            C1,
            H1,
            W1,
            &self.w2f,
            &self.b2,
            C2,
            &mut s.a2,
        );
        conv_forward_f32(
            &s.a2,
            C2,
            H2,
            W2,
            &self.w3f,
            &self.b3,
            C3,
            &mut s.a3,
        );
        head_forward_f32(&s.a3, &self.whf, &self.bhp, ncp, &mut s.out);
        debug_assert_eq!(nc, 5 + self.n_classes);
    }
}

// ---------------------------------------------------------------------------
// Forward primitives (NHWC f32, f32x4 over output channels)
// ---------------------------------------------------------------------------

/// 3x3, stride 2, pad 1 convolution + ReLU (zero padding). NHWC in/out;
/// `wf` layout `[ky][kx][ic][cout]`.
fn conv_forward_f32(
    input: &[f32],
    cin: usize,
    hin: usize,
    win: usize,
    wf: &[f32],
    b: &[f32],
    cout: usize,
    out: &mut [f32],
) {
    let hout = (hin + 2 - 3) / 2 + 1;
    let wout = (win + 2 - 3) / 2 + 1;
    debug_assert_eq!(out.len(), cout * hout * wout);
    debug_assert_eq!(input.len(), cin * hin * win);
    debug_assert_eq!(cout % 4, 0);
    let groups = cout / 4;

    unsafe {
        for y in 0..hout {
            let iy0 = 2 * y as isize - 1;
            for x in 0..wout {
                let ix0 = 2 * x as isize - 1;
                let out_ptr = out.as_mut_ptr().add((y * wout + x) * cout);
                for g in 0..groups {
                    let oc = g * 4;
                    let mut acc = simd::load(b.as_ptr().add(oc));
                    for ky in 0..3usize {
                        let iy = iy0 + ky as isize;
                        if iy < 0 || iy >= hin as isize {
                            continue;
                        }
                        for kx in 0..3usize {
                            let ix = ix0 + kx as isize;
                            if ix < 0 || ix >= win as isize {
                                continue;
                            }
                            let in_pix =
                                input.as_ptr().add(((iy as usize) * win + ix as usize) * cin);
                            let w_tap = ((ky * 3 + kx) * cin) * cout + oc;
                            for ic in 0..cin {
                                let v = *in_pix.add(ic);
                                let w = simd::load(wf.as_ptr().add(w_tap + ic * cout));
                                acc = simd::add(acc, simd::mul(simd::splat(v), w));
                            }
                        }
                    }
                    acc = simd::max(acc, simd::zero());
                    simd::store(out_ptr.add(oc), acc);
                }
            }
        }
    }
}

/// 1x1 head convolution (no ReLU). `a3` NHWC `[cell][ic]`; `out` `[cell][oc_pad]`;
/// `whf` layout `[ic][oc_pad]`.
fn head_forward_f32(a3: &[f32], whf: &[f32], bhp: &[f32], nc_pad: usize, out: &mut [f32]) {
    debug_assert_eq!(a3.len(), L3);
    debug_assert_eq!(out.len(), nc_pad * CELLS);
    let groups = nc_pad / 4;
    unsafe {
        for cell in 0..CELLS {
            let a_ptr = a3.as_ptr().add(cell * C3);
            let out_ptr = out.as_mut_ptr().add(cell * nc_pad);
            for g in 0..groups {
                let oc = g * 4;
                let mut acc = simd::load(bhp.as_ptr().add(oc));
                for ic in 0..C3 {
                    let w = simd::load(whf.as_ptr().add(ic * nc_pad + oc));
                    acc = simd::add(acc, simd::mul(simd::splat(*a_ptr.add(ic)), w));
                }
                simd::store(out_ptr.add(oc), acc);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Loss / gradients
// ---------------------------------------------------------------------------

/// Per-image loss + `dout` on the current forward result. `denom_obj` is
/// `batch_n * 144` and `p_f` the total positive cells across the batch.
fn image_loss(
    n_classes: usize,
    s: &mut Scratch,
    ob: &[f64],
    cl: &[i32],
    bx: &[f64],
    denom_obj: f64,
    p_f: f64,
) -> f64 {
    let ncp = s.nc_pad;
    s.dout.fill(0.0);
    let mut total = 0.0f64;

    // Objectness: BCE-with-logits on every cell.
    for c in 0..CELLS {
        let base = c * ncp;
        let o = s.out[base] as f64;
        let t = ob[c];
        let abs_o = o.abs();
        let bce = if o > 0.0 { o } else { 0.0 } - o * t + (1.0 + (-abs_o).exp()).ln();
        total += bce / denom_obj;
        s.dout[base] = ((sigmoid(o) - t) / denom_obj) as f32;
    }

    if p_f > 0.0 {
        let mut probs = [0.0f64; NC_MAX];
        for c in 0..CELLS {
            if ob[c] <= 0.5 {
                continue;
            }
            let base = c * ncp;
            // Class: stable softmax cross-entropy on positive cells.
            let mut max_z = f64::NEG_INFINITY;
            for i in 0..n_classes {
                let z = s.out[base + 5 + i] as f64;
                if z > max_z {
                    max_z = z;
                }
            }
            let mut sum_e = 0.0;
            for i in 0..n_classes {
                let e = ((s.out[base + 5 + i] as f64) - max_z).exp();
                probs[i] = e;
                sum_e += e;
            }
            let raw_target = cl[c];
            let tgt = if raw_target >= 0 && (raw_target as usize) < n_classes {
                raw_target as usize
            } else {
                0
            };
            let z_t = s.out[base + 5 + tgt] as f64;
            let ce = sum_e.ln() + max_z - z_t;
            total += ce / p_f;
            for i in 0..n_classes {
                let pi = probs[i] / sum_e;
                let onehot = if i == tgt { 1.0 } else { 0.0 };
                s.dout[base + 5 + i] = ((pi - onehot) / p_f) as f32;
            }

            // Box: weighted L1 on sigmoid(raw) vs targets, positive cells.
            for kk in 0..4 {
                let r = s.out[base + 1 + kk] as f64;
                let sk = sigmoid(r);
                let tk = bx[4 * c + kk];
                let diff = sk - tk;
                total += 5.0 * diff.abs() / p_f;
                s.dout[base + 1 + kk] = ((5.0 / p_f) * sign_zero(diff) * sk * (1.0 - sk)) as f32;
            }
        }
    }

    total
}

/// Backprop for one image, accumulating into `s.gw*` / `s.gb*`.
fn backprop_image(k: &Kernel, s: &mut Scratch) {
    let nc = k.nc();
    let ncp = s.nc_pad;

    // ---- Head (1x1 conv) backward: dW_h / dbh ----
    {
        let dout = &s.dout;
        let a3 = &s.a3;
        let gwh = &mut s.gwh;
        let gbh = &mut s.gbh;
        unsafe {
            for g in 0..ncp / 4 {
                let oc = g * 4;
                let mut db = simd::load(gbh.as_ptr().add(oc));
                for cell in 0..CELLS {
                    let d = simd::load(dout.as_ptr().add(cell * ncp + oc));
                    db = simd::add(db, d);
                    let a = a3.as_ptr().add(cell * C3);
                    for ic in 0..C3 {
                        let p = gwh.as_mut_ptr().add(ic * ncp + oc);
                        let gv = simd::load(p);
                        let upd = simd::mul(simd::splat(*a.add(ic)), d);
                        simd::store(p, simd::add(gv, upd));
                    }
                }
                simd::store(gbh.as_mut_ptr().add(oc), db);
            }
        }
    }

    // d3[cell][ic] = sum_oc dout[cell][oc] * Wh[oc][ic]
    {
        let wh = &k.weights[OFF_WH..OFF_WH + C3 * nc];
        let dout = &s.dout;
        let d3 = &mut s.d3;
        unsafe {
            for cell in 0..CELLS {
                let dcb = dout.as_ptr().add(cell * ncp);
                let dst = d3.as_mut_ptr().add(cell * C3);
                for ig in 0..(C3 / 4) {
                    let ic = ig * 4;
                    let mut acc = simd::zero();
                    for oc in 0..nc {
                        let d = *dcb.add(oc);
                        let w = simd::load(wh.as_ptr().add(oc * C3 + ic));
                        acc = simd::add(acc, simd::mul(simd::splat(d), w));
                    }
                    simd::store(dst.add(ic), acc);
                }
            }
        }
    }
    relu_mask(&mut s.d3, &s.a3);

    // conv3 backward -> d2
    s.d2.fill(0.0);
    conv_backward_f32(
        &s.d3,
        C3,
        H3,
        W3,
        &s.a2,
        C2,
        H2,
        W2,
        &k.w3b,
        &mut s.gw3,
        &mut s.gb3,
        Some(&mut s.d2),
    );
    relu_mask(&mut s.d2, &s.a2);

    // conv2 backward -> d1
    s.d1.fill(0.0);
    conv_backward_f32(
        &s.d2,
        C2,
        H2,
        W2,
        &s.a1,
        C1,
        H1,
        W1,
        &k.w2b,
        &mut s.gw2,
        &mut s.gb2,
        Some(&mut s.d1),
    );
    relu_mask(&mut s.d1, &s.a1);

    // conv1 backward (no dinput needed)
    conv_backward_f32(
        &s.d1,
        C1,
        H1,
        W1,
        &s.inp,
        IMG_C,
        IMG_H,
        IMG_W,
        &k.w1b,
        &mut s.gw1,
        &mut s.gb1,
        None,
    );
}

#[inline]
fn relu_mask(d: &mut [f32], a: &[f32]) {
    for i in 0..d.len() {
        if a[i] <= 0.0 {
            d[i] = 0.0;
        }
    }
}

/// Conv (k3 s2 p1) backward. NHWC activations, f32x4 over output channels for
/// dW/db and over input channels for dinput.
///
/// * `dacc`: gradient w.r.t. pre-activation output (NHWC `[hout*wout][cout]`)
/// * `input`: layer input (NHWC `[hin*win][cin]`)
/// * `wb`: layer weights `[ky][kx][oc][ic]`
/// * `gw`/`gb`: gradient accumulators (already zeroed) in `[ky][kx][ic][oc]` / `[oc]`
/// * `dinput`: optional gradient w.r.t. layer input (must be pre-zeroed)
fn conv_backward_f32(
    dacc: &[f32],
    cout: usize,
    hout: usize,
    wout: usize,
    input: &[f32],
    cin: usize,
    hin: usize,
    win: usize,
    wb: &[f32],
    gw: &mut [f32],
    gb: &mut [f32],
    dinput: Option<&mut [f32]>,
) {
    debug_assert_eq!(dacc.len(), cout * hout * wout);
    debug_assert_eq!(input.len(), cin * hin * win);
    debug_assert_eq!(wb.len(), cout * cin * 9);
    debug_assert_eq!(cout % 4, 0);
    let groups = cout / 4;
    let cells = hout * wout;

    // db
    unsafe {
        for g in 0..groups {
            let oc = g * 4;
            let mut acc = simd::load(gb.as_ptr().add(oc));
            for cell in 0..cells {
                acc = simd::add(acc, simd::load(dacc.as_ptr().add(cell * cout + oc)));
            }
            simd::store(gb.as_mut_ptr().add(oc), acc);
        }
    }

    // dW: gw[(ky*3+kx)*cin + ic][oc] += in[cell][ic] * dacc[cell][oc]
    unsafe {
        for y in 0..hout {
            let iy0 = 2 * y as isize - 1;
            for x in 0..wout {
                let d_ptr = dacc.as_ptr().add((y * wout + x) * cout);
                let ix0 = 2 * x as isize - 1;
                for ky in 0..3usize {
                    let iy = iy0 + ky as isize;
                    if iy < 0 || iy >= hin as isize {
                        continue;
                    }
                    for kx in 0..3usize {
                        let ix = ix0 + kx as isize;
                        if ix < 0 || ix >= win as isize {
                            continue;
                        }
                        let in_pix =
                            input.as_ptr().add(((iy as usize) * win + ix as usize) * cin);
                        let w_tap = ((ky * 3 + kx) * cin) * cout;
                        for ic in 0..cin {
                            let v = simd::splat(*in_pix.add(ic));
                            let gbase = gw.as_mut_ptr().add(w_tap + ic * cout);
                            for g in 0..groups {
                                let oc = g * 4;
                                let p = gbase.add(oc);
                                let prod = simd::mul(v, simd::load(d_ptr.add(oc)));
                                simd::store(p, simd::add(simd::load(p), prod));
                            }
                        }
                    }
                }
            }
        }
    }

    // dinput: din[iy][ix][ic] += sum_{ky,kx,oc} dacc[cell][oc] * wb[ky][kx][oc][ic]
    if let Some(din) = dinput {
        let cin_groups = cin / 4;
        debug_assert_eq!(cin % 4, 0);
        unsafe {
            for y in 0..hout {
                let iy0 = 2 * y as isize - 1;
                for x in 0..wout {
                    let d_ptr = dacc.as_ptr().add((y * wout + x) * cout);
                    let ix0 = 2 * x as isize - 1;
                    for ky in 0..3usize {
                        let iy = iy0 + ky as isize;
                        if iy < 0 || iy >= hin as isize {
                            continue;
                        }
                        for kx in 0..3usize {
                            let ix = ix0 + kx as isize;
                            if ix < 0 || ix >= win as isize {
                                continue;
                            }
                            let din_pix =
                                din.as_mut_ptr().add(((iy as usize) * win + ix as usize) * cin);
                            let w_tap = (ky * 3 + kx) * cout * cin;
                            for oc in 0..cout {
                                let d = simd::splat(*d_ptr.add(oc));
                                let wbase = w_tap + oc * cin;
                                for ig in 0..cin_groups {
                                    let ic = ig * 4;
                                    let p = din_pix.add(ic);
                                    let prod =
                                        simd::mul(d, simd::load(wb.as_ptr().add(wbase + ic)));
                                    simd::store(p, simd::add(simd::load(p), prod));
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

/// Convert the transposed gradient accumulators to the canonical f64 layout.
fn flatten_grads(k: &Kernel, s: &Scratch, out: &mut [f64]) {
    let nc = k.nc();
    let ncp = s.nc_pad;
    write_conv_grads(&s.gw1, IMG_C, C1, &mut out[OFF_W1..OFF_W1 + N_W1]);
    for oc in 0..C1 {
        out[OFF_B1 + oc] = s.gb1[oc] as f64;
    }
    write_conv_grads(&s.gw2, C1, C2, &mut out[OFF_W2..OFF_W2 + N_W2]);
    for oc in 0..C2 {
        out[OFF_B2 + oc] = s.gb2[oc] as f64;
    }
    write_conv_grads(&s.gw3, C2, C3, &mut out[OFF_W3..OFF_W3 + N_W3]);
    for oc in 0..C3 {
        out[OFF_B3 + oc] = s.gb3[oc] as f64;
    }
    for oc in 0..nc {
        for ic in 0..C3 {
            out[OFF_WH + oc * C3 + ic] = s.gwh[ic * ncp + oc] as f64;
        }
    }
    let bh = off_bh(nc);
    for oc in 0..nc {
        out[bh + oc] = s.gbh[oc] as f64;
    }
}

fn write_conv_grads(gw: &[f32], cin: usize, cout: usize, out: &mut [f64]) {
    for oc in 0..cout {
        for ic in 0..cin {
            for kk in 0..9usize {
                out[(oc * cin + ic) * 9 + kk] = gw[(kk * cin + ic) * cout + oc] as f64;
            }
        }
    }
}

/// Batch loss and (optionally) gradients with explicit loss denominators.
pub fn batch_loss_and_grads_scaled(
    k: &Kernel,
    s: &mut Scratch,
    imgs: &[f64],
    objs: &[f64],
    cls: &[i32],
    bbox: &[f64],
    batch_n: usize,
    denom_obj: f64,
    p_f: f64,
    grads: Option<&mut [f64]>,
) -> f64 {
    let want_grads = grads.is_some();
    if want_grads {
        s.zero_grads();
    }
    debug_assert_eq!(imgs.len(), batch_n * IMG_LEN);
    debug_assert_eq!(objs.len(), batch_n * CELLS);
    debug_assert_eq!(cls.len(), batch_n * CELLS);
    debug_assert_eq!(bbox.len(), batch_n * CELLS * 4);
    if let Some(g) = grads.as_deref() {
        debug_assert_eq!(g.len(), k.weights.len());
    }
    if batch_n == 0 {
        if let Some(g) = grads {
            g.fill(0.0);
        }
        return 0.0;
    }
    let n_classes = k.n_classes;
    let mut total = 0.0f64;
    for bi in 0..batch_n {
        let img = &imgs[bi * IMG_LEN..(bi + 1) * IMG_LEN];
        let ob = &objs[bi * CELLS..(bi + 1) * CELLS];
        let cl = &cls[bi * CELLS..(bi + 1) * CELLS];
        let bx = &bbox[bi * CELLS * 4..(bi + 1) * CELLS * 4];

        k.forward(s, img);
        total += image_loss(n_classes, s, ob, cl, bx, denom_obj, p_f);
        if want_grads {
            backprop_image(k, s);
        }
    }
    if let Some(g) = grads {
        flatten_grads(k, s, g);
    }
    total
}

fn count_positives(objs: &[f64], batch_n: usize) -> usize {
    let mut p = 0usize;
    for i in 0..batch_n * CELLS {
        if objs[i] > 0.5 {
            p += 1;
        }
    }
    p
}

/// Computes batch loss and (optionally) accumulates gradients into `grads`
/// (canonical f64 layout).
pub fn batch_loss_and_grads(
    k: &Kernel,
    s: &mut Scratch,
    imgs: &[f64],
    objs: &[f64],
    cls: &[i32],
    bbox: &[f64],
    batch_n: usize,
    grads: Option<&mut [f64]>,
) -> f64 {
    let p_total = count_positives(objs, batch_n);
    let denom_obj = (batch_n * CELLS) as f64;
    batch_loss_and_grads_scaled(
        k,
        s,
        imgs,
        objs,
        cls,
        bbox,
        batch_n,
        denom_obj,
        p_total as f64,
        grads,
    )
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

// ---------------------------------------------------------------------------
// Adam train step
// ---------------------------------------------------------------------------

/// Apply one Adam update from canonical f64 gradients; increments `t`.
pub fn apply_adam(k: &mut Kernel, grads: &[f64], lr: f64) {
    debug_assert_eq!(grads.len(), k.weights.len());
    k.t += 1;
    let t = k.t;
    let bc1 = (1.0 - 0.9f64.powf(t as f64)) as f32;
    let bc2 = (1.0 - 0.999f64.powf(t as f64)) as f32;
    let lrf = lr as f32;
    let n = k.weights.len();
    for i in 0..n {
        let g = grads[i] as f32;
        let m = 0.9 * k.m[i] + 0.1 * g;
        let v = 0.999 * k.v[i] + 0.001 * g * g;
        k.m[i] = m;
        k.v[i] = v;
        let mhat = m / bc1;
        let vhat = v / bc2;
        k.weights[i] -= lrf * mhat / (vhat.sqrt() + 1e-8);
    }
    k.sync_weights();
}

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
    apply_adam(k, grads, lr);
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
        for i in 0..n {
            dst[i] = st.kernel.weights[i] as f64;
        }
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
        for i in 0..n {
            st.kernel.weights[i] = src[i] as f32;
        }
        st.kernel.sync_weights();
    }
}

/// Forward: `img` = 3*72*128 CHW f64 -> `out` = (5+C)*144 f64, layout
/// `out[(oc*9 + y)*16 + x]`.
#[no_mangle]
pub extern "C" fn forward(img: *const f64, out: *mut f64) {
    if img.is_null() || out.is_null() {
        return;
    }
    if let Some(st) = global().as_mut() {
        let nc = st.kernel.nc();
        let ncp = st.scratch.nc_pad;
        let img_s = unsafe { std::slice::from_raw_parts(img, IMG_LEN) };
        st.kernel.forward(&mut st.scratch, img_s);
        let dst = unsafe { std::slice::from_raw_parts_mut(out, nc * CELLS) };
        for oc in 0..nc {
            for c in 0..CELLS {
                dst[oc * CELLS + c] = st.scratch.out[c * ncp + oc] as f64;
            }
        }
    }
}

/// Loss + gradients for a (whole or partial) batch with explicit denominators,
/// without updating weights. Gradients stay in the module and are read with
/// `get_grads`.
#[no_mangle]
pub extern "C" fn grad_accum(
    imgs: *const f64,
    objs: *const f64,
    cls: *const i32,
    bbox: *const f64,
    batch_n: usize,
    denom_obj: f64,
    p_f: f64,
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
        return batch_loss_and_grads_scaled(
            kernel,
            scratch,
            img_s,
            obj_s,
            cls_s,
            box_s,
            batch_n,
            denom_obj,
            p_f,
            Some(&mut grads[..]),
        );
    }
    0.0
}

/// Copy the gradient vector left by `grad_accum` / `train_step` into `ptr`.
#[no_mangle]
pub extern "C" fn get_grads(ptr: *mut f64) {
    if ptr.is_null() {
        return;
    }
    if let Some(st) = global().as_mut() {
        let n = st.grads.len();
        let dst = unsafe { std::slice::from_raw_parts_mut(ptr, n) };
        dst.copy_from_slice(&st.grads);
    }
}

/// Apply one Adam update from canonical f64 gradients at `ptr`; increments `t`.
#[no_mangle]
pub extern "C" fn apply_grads(ptr: *const f64, lr: f64) {
    if ptr.is_null() {
        return;
    }
    if let Some(st) = global().as_mut() {
        let n = st.kernel.weights.len();
        let src = unsafe { std::slice::from_raw_parts(ptr, n) };
        apply_adam(&mut st.kernel, src, lr);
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

    fn count_positives_batch(objs: &[f64], batch_n: usize) -> usize {
        count_positives(objs, batch_n)
    }

    /// Output accessor for the internal cell-major layout.
    fn out_at(s: &Scratch, cell: usize, oc: usize) -> f32 {
        s.out[cell * s.nc_pad + oc]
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
        let w = k.get_weights_f64();
        assert_eq!(w.len(), 6263);
        assert_eq!(k.t, 0);
        assert!(k.m.iter().all(|&x| x == 0.0));
        assert!(k.v.iter().all(|&x| x == 0.0));
        assert!(w.iter().all(|x| x.is_finite()));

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
            let got = w[idx];
            let rel = (got - exp).abs() / exp.abs().max(1e-12);
            // Weights are stored as f32, so match the f64 reference to f32 precision.
            assert!(
                rel < 1e-6,
                "weight[{}] = {:.17e}, expected {:.17e} (rel {:.3e})",
                idx,
                got,
                exp,
                rel
            );
        }

        // Biases are zero (no RNG draw).
        assert!(w[OFF_B1..OFF_B1 + N_B1].iter().all(|&x| x == 0.0));
        assert!(w[OFF_B2..OFF_B2 + N_B2].iter().all(|&x| x == 0.0));
        assert!(w[OFF_B3..OFF_B3 + N_B3].iter().all(|&x| x == 0.0));
        let bh = off_bh(7);
        assert!(w[bh..bh + 7].iter().all(|&x| x == 0.0));

        // Derived conv weight layouts are exact transposes of the canonical ones.
        for oc in 0..C1 {
            for ic in 0..IMG_C {
                for kk in 0..9usize {
                    let canon = k.weights[OFF_W1 + (oc * IMG_C + ic) * 9 + kk];
                    assert_eq!(k.w1f[(kk * IMG_C + ic) * C1 + oc], canon);
                    assert_eq!(k.w1b[(kk * C1 + oc) * IMG_C + ic], canon);
                }
            }
        }
    }

    #[test]
    fn test_init_deterministic_and_resets_adam() {
        let mut a = Kernel::blank(3);
        a.init(1234567);
        let w = a.get_weights_f64();
        a.m.iter_mut().for_each(|x| *x = 0.5);
        a.v.iter_mut().for_each(|x| *x = 0.5);
        a.t = 99;
        a.init(1234567);
        assert_eq!(a.get_weights_f64(), w);
        assert!(a.m.iter().all(|&x| x == 0.0));
        assert!(a.v.iter().all(|&x| x == 0.0));
        assert_eq!(a.t, 0);

        let mut b = Kernel::blank(3);
        b.init(1234567);
        assert_eq!(a.get_weights_f64(), b.get_weights_f64());

        let mut c = Kernel::blank(3);
        c.init(1234568);
        assert_ne!(a.get_weights_f64(), c.get_weights_f64());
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
        assert_eq!(s.out.len(), s.nc_pad * CELLS);
        assert_eq!(s.nc_pad, 8);
        assert!(s.out.iter().all(|v| v.is_finite()));

        let out1 = s.out.clone();
        k.forward(&mut s, &img);
        assert_eq!(s.out, out1);
        assert!(s.a1.iter().all(|&v| v >= 0.0));
        assert!(s.a2.iter().all(|&v| v >= 0.0));
        assert!(s.a3.iter().all(|&v| v >= 0.0));
        assert!(out1.iter().any(|&v| v.abs() > 1e-6));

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
        let mut w = k.get_weights_f64();
        let bh = off_bh(nc);
        let mut want = vec![0.0f64; nc];
        for oc in 0..nc {
            w[bh + oc] = 0.25 * oc as f64 + 0.125;
            want[oc] = (0.25 * oc as f64 + 0.125) as f32 as f64;
        }
        k.set_weights_f64(&w);
        k.forward(&mut s, &img);
        for oc in 0..nc {
            for c in 0..CELLS {
                assert_eq!(out_at(&s, c, oc) as f64, want[oc]);
            }
        }
    }

    #[test]
    fn test_conv1_center_tap_and_padding() {
        let mut k = Kernel::blank(2);
        let mut s = Scratch::new(2);
        let mut rng = Rng::new(555);
        let img = rand_vec(&mut rng, IMG_LEN, 0.0, 1.0);
        let mut w = vec![0.0f64; k.weights.len()];
        let idx_center = ((0 * 3 + 0) * 3 + 1) * 3 + 1;
        let idx_tl = ((0 * 3 + 1) * 3 + 0) * 3 + 0;
        w[OFF_W1 + idx_center] = 1.0;
        w[OFF_W1 + idx_tl] = 2.0;
        let idx_neg = ((1 * 3 + 0) * 3 + 1) * 3 + 1;
        w[OFF_W1 + idx_neg] = -1.0;
        k.set_weights_f64(&w);

        k.forward(&mut s, &img);
        for y in 0..H1 {
            for x in 0..W1 {
                let mut want = img[(0 * IMG_H + 2 * y) * IMG_W + 2 * x];
                if y > 0 && x > 0 {
                    want += 2.0 * img[(1 * IMG_H + (2 * y - 1)) * IMG_W + (2 * x - 1)];
                }
                let want32 = want.max(0.0) as f32;
                let got = s.a1[(y * W1 + x) * C1];
                assert!(
                    (got - want32).abs() < 1e-5,
                    "a1[{},{}] = {}, want {}",
                    y,
                    x,
                    got,
                    want32
                );
                assert_eq!(s.a1[(y * W1 + x) * C1 + 1], 0.0);
                for oc in 2..C1 {
                    assert_eq!(s.a1[(y * W1 + x) * C1 + oc], 0.0);
                }
            }
        }
    }

    #[test]
    fn test_forward_matches_naive_reference() {
        // Independent scalar f64 re-implementation of the same math (NHWC),
        // fed f32-rounded inputs/weights so differences are pure summation order.
        fn naive_conv(
            input: &[f32],
            cin: usize,
            hin: usize,
            win: usize,
            w: &[f32],
            b: &[f32],
            cout: usize,
        ) -> Vec<f32> {
            let hout = (hin + 2 - 3) / 2 + 1;
            let wout = (win + 2 - 3) / 2 + 1;
            let mut out = vec![0.0f32; cout * hout * wout];
            for y in 0..hout {
                for x in 0..wout {
                    for oc in 0..cout {
                        let mut acc = b[oc] as f64;
                        for ky in 0..3usize {
                            let iy = 2 * y as isize - 1 + ky as isize;
                            for kx in 0..3usize {
                                let ix = 2 * x as isize - 1 + kx as isize;
                                if iy >= 0 && iy < hin as isize && ix >= 0 && ix < win as isize {
                                    for ic in 0..cin {
                                        let wi = (oc * cin + ic) * 9 + ky * 3 + kx;
                                        let iv = input
                                            [((iy as usize) * win + ix as usize) * cin + ic]
                                            as f64;
                                        acc += iv * w[wi] as f64;
                                    }
                                }
                            }
                        }
                        out[(y * wout + x) * cout + oc] = acc.max(0.0) as f32;
                    }
                }
            }
            out
        }
        fn naive_head(a3: &[f32], w: &[f32], b: &[f32], nc: usize) -> Vec<f64> {
            let mut out = vec![0.0f64; CELLS * nc];
            for cell in 0..CELLS {
                for oc in 0..nc {
                    let mut acc = b[oc] as f64;
                    for ic in 0..C3 {
                        acc += (a3[cell * C3 + ic] as f64) * (w[oc * C3 + ic] as f64);
                    }
                    out[cell * nc + oc] = acc;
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
        let in1: Vec<f32> = s.inp.clone();
        let e1 = naive_conv(
            &in1,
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
        let eo = naive_head(
            &e3,
            &w[OFF_WH..OFF_WH + 32 * nc],
            &w[bh..bh + nc],
            nc,
        );

        for i in 0..L1 {
            assert!(
                (s.a1[i] - e1[i]).abs() < 1e-5,
                "a1[{}] = {} vs {}",
                i,
                s.a1[i],
                e1[i]
            );
        }
        for i in 0..L2 {
            assert!((s.a2[i] - e2[i]).abs() < 1e-5, "a2[{}]", i);
        }
        for i in 0..L3 {
            assert!((s.a3[i] - e3[i]).abs() < 1e-5, "a3[{}]", i);
        }
        for cell in 0..CELLS {
            for oc in 0..nc {
                let got = out_at(&s, cell, oc) as f64;
                let want = eo[cell * nc + oc];
                let tol = 2e-4 * want.abs().max(1.0);
                assert!(got.is_finite() && (got - want).abs() <= tol, "out[{},{}]", cell, oc);
            }
        }
    }

    // ---- loss sanity ----

    #[test]
    fn test_loss_hand_computed() {
        let n_classes = 2;
        let batch_n = 2;
        let k = Kernel::blank(n_classes);
        let mut s = Scratch::new(n_classes);
        let (imgs, mut objs, mut cls, mut bbox) = make_batch(11, batch_n, n_classes, true);
        let p = count_positives_batch(&objs, batch_n);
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
        assert!((l_p0 - ln2).abs() < 1e-5, "P=0 loss {} != ln2", l_p0);

        // P > 0: L = ln2 + ln(C) + 5.
        for v in objs.iter_mut() {
            if *v > 0.5 {
                *v = 1.0;
            }
        }
        let l = eval_loss_kernel(&k, &mut s, &imgs, &objs, &cls, &bbox, batch_n);
        let want = ln2 + (n_classes as f64).ln() + 5.0;
        assert!((l - want).abs() < 1e-5, "hand loss {} != {}", l, want);

        let mut grads = vec![0.0; k.weights.len()];
        let lg = compute_grads(&k, &mut s, &mut grads, &imgs, &objs, &cls, &bbox, batch_n);
        assert!((lg - l).abs() < 1e-6);
        assert!(grads.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn test_loss_with_known_head_bias() {
        let n_classes = 2;
        let batch_n = 1;
        let mut k = Kernel::blank(n_classes);
        let nc = k.nc();
        let bh = off_bh(nc);
        let vals = [0.3f64, -0.2, 0.4, 0.7, -0.5, 0.1, -0.8];
        let mut w = k.get_weights_f64();
        for i in 0..nc {
            w[bh + i] = vals[i];
        }
        k.set_weights_f64(&w);
        // Use the f32-rounded values for the direct scalar computation too.
        let vals: Vec<f64> = (0..nc).map(|i| k.weights[bh + i] as f64).collect();

        let mut s = Scratch::new(n_classes);
        let imgs = vec![0.1f64; IMG_LEN];
        let mut objs = vec![0.0f64; CELLS];
        let mut cls = vec![-1i32; CELLS];
        let mut bbox = vec![0.0f64; CELLS * 4];
        let cell = 42usize;
        objs[cell] = 1.0;
        cls[cell] = 1;
        bbox[4 * cell..4 * cell + 4].copy_from_slice(&[0.2, 0.9, 0.4, 0.6]);

        let l = eval_loss_kernel(&k, &mut s, &imgs, &objs, &cls, &bbox, batch_n);

        let o = vals[0];
        let bce = if o > 0.0 { o } else { 0.0 } - o + (1.0 + (-o.abs()).exp()).ln();
        let mut l_obj = bce;
        for _ in 0..(CELLS - 1) {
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
        assert!((l - want).abs() < 1e-5, "known-bias loss {} != {}", l, want);
    }

    // ---- finite-difference gradient check ----

    #[test]
    fn test_finite_difference_gradients() {
        let n_classes = 2;
        let batch_n = 2;
        let (imgs, objs, cls, bbox) = make_batch(2024, batch_n, n_classes, true);
        let p = count_positives_batch(&objs, batch_n);
        assert_eq!(p, 4);

        let mut k = Kernel::blank(n_classes);
        k.init(12345);
        let mut s = Scratch::new(n_classes);
        let mut grads = vec![0.0; k.weights.len()];
        let loss0 = compute_grads(&k, &mut s, &mut grads, &imgs, &objs, &cls, &bbox, batch_n);
        assert!(loss0.is_finite());
        assert!(grads.iter().all(|v| v.is_finite()));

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

        // f32 weights: use a step large enough to clear f32 quantisation while
        // keeping truncation error small.
        let h = 1e-3f64;
        let base = k.get_weights_f64();
        let mut max_rel = 0.0f64;
        let mut max_abs = 0.0f64;
        for &i in &idxs {
            let orig = base[i];
            let mut wp = base.clone();
            wp[i] = orig + h;
            k.set_weights_f64(&wp);
            let lp = eval_loss_kernel(&k, &mut s, &imgs, &objs, &cls, &bbox, batch_n);
            let mut wm = base.clone();
            wm[i] = orig - h;
            k.set_weights_f64(&wm);
            let lm = eval_loss_kernel(&k, &mut s, &imgs, &objs, &cls, &bbox, batch_n);
            k.set_weights_f64(&base);

            let num = (lp - lm) / (2.0 * h);
            let ana = grads[i];
            let diff = (num - ana).abs();
            let scale = num.abs().max(ana.abs()).max(1e-8);
            let rel = diff / scale;
            max_rel = max_rel.max(rel);
            max_abs = max_abs.max(diff);
            assert!(
                diff <= 2e-2 * scale + 1e-4,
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
        let n_classes = 3;
        let batch_n = 2;
        let (imgs, objs, cls, bbox) = make_batch(99, batch_n, n_classes, false);
        assert_eq!(count_positives_batch(&objs, batch_n), 0);

        let mut k = Kernel::blank(n_classes);
        k.init(777);
        let mut s = Scratch::new(n_classes);
        let mut grads = vec![0.0; k.weights.len()];
        let l = compute_grads(&k, &mut s, &mut grads, &imgs, &objs, &cls, &bbox, batch_n);
        assert!(l.is_finite());
        assert!(l > 0.0);
        assert!(grads.iter().all(|v| v.is_finite()));

        let nc = k.nc();
        let bh = off_bh(nc);
        for oc in 1..nc {
            assert_eq!(grads[bh + oc], 0.0);
            for ic in 0..C3 {
                assert_eq!(grads[OFF_WH + oc * C3 + ic], 0.0);
            }
        }

        let mut idxs = vec![0usize, 100, 215, 216, 224, 500, 1376, 1392, 2000, 6000, 6032, 6032 + 31, bh];
        idxs.push(OFF_WH + 2 * C3 + 5);
        let h = 1e-3f64;
        let base = k.get_weights_f64();
        for &i in &idxs {
            let orig = base[i];
            let mut wp = base.clone();
            wp[i] = orig + h;
            k.set_weights_f64(&wp);
            let lp = eval_loss_kernel(&k, &mut s, &imgs, &objs, &cls, &bbox, batch_n);
            let mut wm = base.clone();
            wm[i] = orig - h;
            k.set_weights_f64(&wm);
            let lm = eval_loss_kernel(&k, &mut s, &imgs, &objs, &cls, &bbox, batch_n);
            k.set_weights_f64(&base);
            let num = (lp - lm) / (2.0 * h);
            let ana = grads[i];
            let diff = (num - ana).abs();
            let scale = num.abs().max(ana.abs()).max(1e-8);
            assert!(
                diff <= 2e-2 * scale + 1e-4,
                "P=0 param {}: numeric {:.10e} analytic {:.10e} diff {:.3e} rel {:.3e}",
                i,
                num,
                ana,
                diff,
                diff / scale
            );
        }
    }

    // ---- P == 0 / train_step edge cases ----

    #[test]
    fn test_p0_batch_train_step_no_nan() {
        let n_classes = 2;
        let batch_n = 3;
        let (imgs, objs, cls, bbox) = make_batch(5, batch_n, n_classes, false);
        assert_eq!(count_positives_batch(&objs, batch_n), 0);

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
        assert!((lt - l0).abs() < 1e-6);
        assert_eq!(k.t, 1);
        assert!(k.weights.iter().all(|v| v.is_finite()));
        assert!(k.m.iter().all(|v| v.is_finite()));
        assert!(k.v.iter().all(|v| v.is_finite()));
        assert!(grads.iter().all(|v| v.is_finite()));

        let nc = k.nc();
        let bh = off_bh(nc);
        for oc in 1..nc {
            assert_eq!(k.m[bh + oc], 0.0);
            for ic in 0..C3 {
                assert_eq!(k.m[OFF_WH + oc * C3 + ic], 0.0);
            }
        }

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

        let w_before = k.get_weights_f64();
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
        assert_eq!(k.get_weights_f64(), w_before);

        // m/v updated by grads even with lr = 0; bias-corrected mhat = g for t=1.
        for i in 0..k.weights.len() {
            let want = (0.1 * grads[i] as f32) as f32;
            assert!(
                (k.m[i] - want).abs() <= 1e-7 * want.abs().max(1.0),
                "m[{}] {} vs {}",
                i,
                k.m[i],
                want
            );
        }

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
        assert!((l_step - l_eval).abs() < 1e-6);
        assert_eq!(k2.t, 1);
        assert_ne!(k2.get_weights_f64(), w_before);
        assert!(k2.weights.iter().all(|v| v.is_finite()));

        // Verify one Adam update by hand on the first parameter (f32 math).
        let g = grads2[0] as f32;
        let m = 0.1f32 * g;
        let v = 0.001f32 * g * g;
        let mhat = m / 0.1f32;
        let vhat = v / 0.001f32;
        let expect = (w_before[0] as f32) - (1e-2f32 * mhat) / (vhat.sqrt() + 1e-8);
        assert!(
            (k2.weights[0] - expect).abs() < 1e-5,
            "w0 {} vs {}",
            k2.weights[0],
            expect
        );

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

    // ---- partial-batch gradient accumulation (worker-shard equivalence) ----

    #[test]
    fn test_grad_accum_shards_sum_to_full_batch() {
        let n_classes = 2;
        let batch_n = 2;
        let (imgs, objs, cls, bbox) = make_batch(2025, batch_n, n_classes, true);
        let p = count_positives_batch(&objs, batch_n) as f64;
        let denom_obj = (batch_n * CELLS) as f64;

        let mut k = Kernel::blank(n_classes);
        k.init(99);
        let mut s = Scratch::new(n_classes);
        let mut full_grads = vec![0.0; k.weights.len()];
        let full_loss = batch_loss_and_grads_scaled(
            &k,
            &mut s,
            &imgs,
            &objs,
            &cls,
            &bbox,
            batch_n,
            denom_obj,
            p,
            Some(&mut full_grads),
        );

        // Two shards of one image each, same denominators.
        let mut shard_grads = vec![0.0; k.weights.len()];
        let mut shard_grads2 = vec![0.0; k.weights.len()];
        let loss_a = batch_loss_and_grads_scaled(
            &k,
            &mut s,
            &imgs[..IMG_LEN],
            &objs[..CELLS],
            &cls[..CELLS],
            &bbox[..CELLS * 4],
            1,
            denom_obj,
            p,
            Some(&mut shard_grads),
        );
        let loss_b = batch_loss_and_grads_scaled(
            &k,
            &mut s,
            &imgs[IMG_LEN..],
            &objs[CELLS..],
            &cls[CELLS..],
            &bbox[CELLS * 4..],
            1,
            denom_obj,
            p,
            Some(&mut shard_grads2),
        );
        assert!((loss_a + loss_b - full_loss).abs() < 1e-5, "loss sum");
        for i in 0..full_grads.len() {
            let sum = shard_grads[i] + shard_grads2[i];
            assert!(
                (sum - full_grads[i]).abs() <= 1e-6 * full_grads[i].abs().max(1.0),
                "grad[{}]: {} vs {}",
                i,
                sum,
                full_grads[i]
            );
        }
    }

    // ---- weights get/set roundtrip ----

    #[test]
    fn test_get_set_weights_roundtrip() {
        let mut k = Kernel::blank(2);
        k.init(77);
        let w = k.get_weights_f64();
        assert_eq!(w.len(), 6263);

        // Values are stored as f32; an f32-representable vector roundtrips exactly.
        let mut vals = vec![0.0f64; w.len()];
        for (i, v) in vals.iter_mut().enumerate() {
            *v = (i as f32 * 0.001 - 0.5) as f64;
        }
        k.set_weights_f64(&vals);
        assert_eq!(k.get_weights_f64(), vals);

        k.t = 7;
        k.m[3] = 0.5;
        k.set_weights_f64(&w);
        assert_eq!(k.t, 7);
        assert_eq!(k.m[3], 0.5);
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
        dealloc(std::ptr::null_mut(), 16);
    }

    #[test]
    fn test_extern_api_smoke() {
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
        assert!((l0 - l1).abs() < 1e-6);

        let mut w2 = vec![0.0f64; n];
        get_weights(w2.as_mut_ptr());
        assert!(w.iter().zip(w2.iter()).any(|(a, b)| a != b));
        assert!(w2.iter().all(|v| v.is_finite()));

        // set_weights roundtrip through the C ABI (f32-representable weights).
        let w32: Vec<f64> = w.iter().map(|&v| v as f32 as f64).collect();
        let mut w32buf = w32.clone();
        set_weights(w32buf.as_mut_ptr());
        let mut w3 = vec![0.0f64; n];
        get_weights(w3.as_mut_ptr());
        assert_eq!(w32, w3);

        let mut out2 = vec![0.0f64; 7 * CELLS];
        forward(img.as_ptr(), out2.as_mut_ptr());
        assert_eq!(out, out2);

        // grad_accum + apply_grads matches train_step.
        init(0, 2);
        let p = count_positives_batch(&objs, 1) as f64;
        let la = grad_accum(
            imgs.as_ptr(),
            objs.as_ptr(),
            cls.as_ptr(),
            bbox.as_ptr(),
            1,
            CELLS as f64,
            p,
        );
        assert!(la.is_finite());
        let mut g1 = vec![0.0f64; n];
        get_grads(g1.as_mut_ptr());
        apply_grads(g1.as_ptr(), 1e-3);
        let mut w4 = vec![0.0f64; n];
        get_weights(w4.as_mut_ptr());
        assert_eq!(w4, w2);
    }
}
