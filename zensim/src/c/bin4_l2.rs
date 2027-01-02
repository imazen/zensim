//! Anti-aliased half-pixel-aligned `Bin4` (`[1, 3, 3, 1]/8` LP) + `Deriv4` (`[-1, 3, -3, 1]/sqrt(40)` HP)
//! L2 plane builder (`reflect-101` borders) for `CleanCore v2.7` (`inplace_bin4deriv_l2all`).
//!
//! Computes ONLY the four `L2` planes (`y2_l`, `a2_l`, `b2_l`, `pc_l2`) needed by the 14 existing
//! `L2` Scharr/FSIM slots (`cols 101..107, 156..161, 183`), leaving strict zero-halo `16×16`
//! `Patch16` blocks, `L3..L5`, and `Mad24` bit-identical to `CleanCore v2.6`.
//!
//! Uses Fubini separability (`LP_x2(LP_x1)` and `HP_x2(LP_x1)` per stripe row, followed by
//! streaming 1D vertical `LP_y1 -> LP_y2/HP_y2` in ascending row order) so that:
//! - Full-frame `L0` and `L1` planes are NEVER allocated (`< 16 MiB` scratch on 12 MP).
//! - `1T`, multi-threaded `rayon`, and [`crate::c::prepared::CleanCorePreparedRef`] are `0.000e+00`
//!   bit-identical across every image dimension `w >= 1, h >= 1`.

use alloc::vec::Vec;

use archmage::prelude::*;

use crate::c::error::{ZensimCResult, check_pulse, try_vec_f32, try_vec_with_capacity};
use crate::c::pyramid::compute_clean_pc_l2;

/// Selectable `L2` pyramid front-end for the 14 `L2` Scharr/FSIM features (`cols 101..107, 156..161, 183`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum CleanCoreL2Kernel {
    /// Shipped `v2.5`/`v2.6` dyadic `2×2` Haar (`[1, 1]/2`, `[1, -1]/2`).
    #[default]
    Haar2x2,
    /// Half-pixel-aligned cubic binomial LP (`[1, 3, 3, 1]/8`) + 3rd-order `Deriv4` HP
    /// (`[-1, 3, -3, 1]/sqrt(40)`) with JPEG 2000 `reflect-101` boundaries (`CleanCore v2.7`).
    Bin4Deriv4,
    /// Half-pixel-aligned cubic binomial LP (`[1, 3, 3, 1]/8`) + 1st-order `Grad4` HP
    /// (`[1, 3, -3, -1]/sqrt(40)`) with JPEG 2000 `reflect-101` boundaries (`CleanCore v2.8`).
    /// Preserves smooth step-edge phase congruence (`PC_L2`) across both SDR and HDR while
    /// keeping anti-aliased `Bin4` low-pass decimation.
    Bin4Grad4,
}

impl CleanCoreL2Kernel {
    /// Stable serialized slug in `riqa.clean_core_model.v3` JSON envelopes.
    #[must_use]
    pub const fn slug(self) -> &'static str {
        match self {
            Self::Haar2x2 => "haar_2x2",
            Self::Bin4Deriv4 => "bin4_deriv4",
            Self::Bin4Grad4 => "bin4_grad4",
        }
    }

    /// Parse a serialized `l2_kernel` slug.
    #[must_use]
    #[cfg(feature = "custom-models")]
    pub fn from_slug(s: &str) -> Option<Self> {
        match s {
            "haar_2x2" => Some(Self::Haar2x2),
            "bin4_deriv4" => Some(Self::Bin4Deriv4),
            "bin4_grad4" => Some(Self::Bin4Grad4),
            _ => None,
        }
    }

    /// Whether this kernel uses the streaming 4-tap `Bin4` `L2` front-end.
    #[must_use]
    pub const fn uses_bin4(self) -> bool {
        matches!(self, Self::Bin4Deriv4 | Self::Bin4Grad4)
    }

    /// Outer HP tap coefficient `hp0` in `hp0 * (s0 - s3) + HP1 * (s1 - s2)`:
    /// `-1/sqrt(40)` for 3rd-order `Bin4Deriv4`, `+1/sqrt(40)` for 1st-order `Bin4Grad4`.
    #[inline(always)]
    pub(crate) const fn hp0(self) -> f32 {
        match self {
            Self::Bin4Grad4 => HP0_GRAD,
            Self::Haar2x2 | Self::Bin4Deriv4 => HP0_DERIV,
        }
    }
}

/// Precomputed `Bin4Deriv4` / `Bin4Grad4` `L2` planes consumed by `eval_clean_grad_and_fsim_l2`,
/// `Clean_Fsim_L2_gmPcw` (col 183), and `L2` spatial-map gradient attribution.
#[derive(Clone)]
pub(crate) struct Bin4L2Planes {
    pub(crate) w2: usize,
    pub(crate) h2: usize,
    pub(crate) y2_l: Vec<f32>,
    pub(crate) a2_l: Vec<f32>,
    pub(crate) b2_l: Vec<f32>,
    pub(crate) pc_l2: Vec<f32>,
}

impl Bin4L2Planes {
    #[must_use]
    pub(crate) fn retained_bytes(&self) -> usize {
        (self.y2_l.capacity() + self.a2_l.capacity() + self.b2_l.capacity() + self.pc_l2.capacity())
            * 4
    }
}

/// Horizontally decimated `w -> w_l2` rows emitted by one 16-row stripe for `Bin4Deriv4` / `Bin4Grad4`.
pub(crate) struct Bin4StripeRows {
    pub(crate) rh: usize,
    pub(crate) y_lp: Vec<f32>,
    pub(crate) y_hp: Vec<f32>,
    pub(crate) a_lp: Vec<f32>,
    pub(crate) b_lp: Vec<f32>,
}

// Half-pixel-aligned 4-tap binomial LP: [1, 3, 3, 1] / 8
const LP0: f32 = 0.125;
const LP1: f32 = 0.375;
// Parseval-matched ||HP||_2 = 1/sqrt(2):
// - Deriv4 (3rd-order): [-1, 3, -3, 1] / sqrt(40)
// - Grad4  (1st-order): [+1, 3, -3, -1] / sqrt(40)
const HP0_DERIV: f32 = -0.158_113_88;
const HP0_GRAD: f32 = 0.158_113_88;
const HP1: f32 = 0.474_341_64;

/// Whole-sample symmetric boundary reflection (JPEG 2000 ISO 15444-1 `reflect-101`):
/// `-1 -> 1`, `len -> len - 2`.
#[inline(always)]
pub(crate) fn reflect_101(mut i: isize, len: usize) -> usize {
    if len <= 1 {
        return 0;
    }
    let last = (len - 1) as isize;
    loop {
        if i < 0 {
            i = -i;
        } else if i > last {
            i = 2 * last - i;
        } else {
            return i as usize;
        }
    }
}

#[inline(always)]
fn eval_lp4_at(row: &[f32], cx: isize) -> f32 {
    let w = row.len();
    let s0 = row[reflect_101(cx - 1, w)];
    let s1 = row[reflect_101(cx, w)];
    let s2 = row[reflect_101(cx + 1, w)];
    let s3 = row[reflect_101(cx + 2, w)];
    LP0 * (s0 + s3) + LP1 * (s1 + s2)
}

#[inline(always)]
fn eval_hp4_at(row: &[f32], cx: isize, hp0: f32) -> f32 {
    let w = row.len();
    let s0 = row[reflect_101(cx - 1, w)];
    let s1 = row[reflect_101(cx, w)];
    let s2 = row[reflect_101(cx + 1, w)];
    let s3 = row[reflect_101(cx + 2, w)];
    hp0 * (s0 - s3) + HP1 * (s1 - s2)
}

#[cfg(all(target_arch = "x86_64", feature = "avx512"))]
#[archmage::arcane(import_intrinsics)]
fn bin4_lp_row_interior_v4(
    _token: archmage::X64V4Token,
    src: &[f32],
    dst: &mut [f32],
    x_lo: usize,
    x_hi: usize,
) -> usize {
    let pe = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
    let po = _mm512_setr_epi32(1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31);
    let v_lp0 = _mm512_set1_ps(LP0);
    let v_lp1 = _mm512_set1_ps(LP1);
    let mut x = x_lo;
    while x + 16 <= x_hi {
        let base = 2 * x - 1;
        let a0 = _mm512_loadu_ps(src[base..base + 16].try_into().unwrap());
        let a1 = _mm512_loadu_ps(src[base + 16..base + 32].try_into().unwrap());
        let b0 = _mm512_loadu_ps(src[base + 2..base + 18].try_into().unwrap());
        let b1 = _mm512_loadu_ps(src[base + 18..base + 34].try_into().unwrap());
        let s0 = _mm512_permutex2var_ps(a0, pe, a1);
        let s1 = _mm512_permutex2var_ps(a0, po, a1);
        let s2 = _mm512_permutex2var_ps(b0, pe, b1);
        let s3 = _mm512_permutex2var_ps(b0, po, b1);
        let lp = _mm512_add_ps(
            _mm512_mul_ps(v_lp0, _mm512_add_ps(s0, s3)),
            _mm512_mul_ps(v_lp1, _mm512_add_ps(s1, s2)),
        );
        _mm512_storeu_ps((&mut dst[x..x + 16]).try_into().unwrap(), lp);
        x += 16;
    }
    x
}

#[cfg(all(target_arch = "x86_64", feature = "avx512"))]
#[archmage::arcane(import_intrinsics)]
fn bin4_lp_hp_row_interior_v4(
    _token: archmage::X64V4Token,
    src: &[f32],
    dst_lp: &mut [f32],
    dst_hp: &mut [f32],
    x_lo: usize,
    x_hi: usize,
    hp0: f32,
) -> usize {
    let pe = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
    let po = _mm512_setr_epi32(1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31);
    let v_lp0 = _mm512_set1_ps(LP0);
    let v_lp1 = _mm512_set1_ps(LP1);
    let v_hp0 = _mm512_set1_ps(hp0);
    let v_hp1 = _mm512_set1_ps(HP1);
    let mut x = x_lo;
    while x + 16 <= x_hi {
        let base = 2 * x - 1;
        let a0 = _mm512_loadu_ps(src[base..base + 16].try_into().unwrap());
        let a1 = _mm512_loadu_ps(src[base + 16..base + 32].try_into().unwrap());
        let b0 = _mm512_loadu_ps(src[base + 2..base + 18].try_into().unwrap());
        let b1 = _mm512_loadu_ps(src[base + 18..base + 34].try_into().unwrap());
        let s0 = _mm512_permutex2var_ps(a0, pe, a1);
        let s1 = _mm512_permutex2var_ps(a0, po, a1);
        let s2 = _mm512_permutex2var_ps(b0, pe, b1);
        let s3 = _mm512_permutex2var_ps(b0, po, b1);
        let lp = _mm512_add_ps(
            _mm512_mul_ps(v_lp0, _mm512_add_ps(s0, s3)),
            _mm512_mul_ps(v_lp1, _mm512_add_ps(s1, s2)),
        );
        let hp = _mm512_add_ps(
            _mm512_mul_ps(v_hp0, _mm512_sub_ps(s0, s3)),
            _mm512_mul_ps(v_hp1, _mm512_sub_ps(s1, s2)),
        );
        _mm512_storeu_ps((&mut dst_lp[x..x + 16]).try_into().unwrap(), lp);
        _mm512_storeu_ps((&mut dst_hp[x..x + 16]).try_into().unwrap(), hp);
        x += 16;
    }
    x
}

/// 1D horizontal `[1, 3, 3, 1]/8` stride-2 decimation `src[0..w] -> dst[0..w.div_ceil(2)]`.
pub(crate) fn bin4_lp_row(src: &[f32], dst: &mut [f32]) {
    let w = src.len();
    let nw = dst.len();
    if nw == 0 {
        return;
    }
    // Safe interior: cx = 2*x, need cx - 1 >= 0 (x >= 1) and cx + 2 < w (2*x + 2 <= w - 1)
    let x_lo = 1usize.min(nw);
    let x_hi = if w >= 3 { ((w - 3) / 2 + 1).min(nw) } else { 0 };

    dst[0] = eval_lp4_at(src, 0);
    if x_lo < x_hi {
        #[allow(unused_mut)]
        let mut x_start = x_lo;
        #[cfg(all(target_arch = "x86_64", feature = "avx512"))]
        if let Some(tok) = archmage::X64V4Token::summon() {
            x_start = bin4_lp_row_interior_v4(tok, src, dst, x_lo, x_hi);
        }
        for (i, d) in dst[x_start..x_hi].iter_mut().enumerate() {
            let base = 2 * (x_start + i) - 1;
            let s0 = src[base];
            let s1 = src[base + 1];
            let s2 = src[base + 2];
            let s3 = src[base + 3];
            *d = LP0 * (s0 + s3) + LP1 * (s1 + s2);
        }
    }
    for (i, d) in dst[x_hi.max(x_lo)..nw].iter_mut().enumerate() {
        let x = x_hi.max(x_lo) + i;
        *d = eval_lp4_at(src, (2 * x) as isize);
    }
}

/// 1D horizontal `[1, 3, 3, 1]/8` LP + `hp0*(s0-s3) + HP1*(s1-s2)` HP stride-2 decimation.
pub(crate) fn bin4_lp_hp_row(src: &[f32], dst_lp: &mut [f32], dst_hp: &mut [f32], hp0: f32) {
    let w = src.len();
    let nw = dst_lp.len();
    if nw == 0 {
        return;
    }
    let x_lo = 1usize.min(nw);
    let x_hi = if w >= 3 { ((w - 3) / 2 + 1).min(nw) } else { 0 };

    dst_lp[0] = eval_lp4_at(src, 0);
    dst_hp[0] = eval_hp4_at(src, 0, hp0);
    if x_lo < x_hi {
        #[allow(unused_mut)]
        let mut x_start = x_lo;
        #[cfg(all(target_arch = "x86_64", feature = "avx512"))]
        if let Some(tok) = archmage::X64V4Token::summon() {
            x_start = bin4_lp_hp_row_interior_v4(tok, src, dst_lp, dst_hp, x_lo, x_hi, hp0);
        }
        for x in x_start..x_hi {
            let base = 2 * x - 1;
            let s0 = src[base];
            let s1 = src[base + 1];
            let s2 = src[base + 2];
            let s3 = src[base + 3];
            dst_lp[x] = LP0 * (s0 + s3) + LP1 * (s1 + s2);
            dst_hp[x] = hp0 * (s0 - s3) + HP1 * (s1 - s2);
        }
    }
    for x in x_hi.max(x_lo)..nw {
        let cx = (2 * x) as isize;
        dst_lp[x] = eval_lp4_at(src, cx);
        dst_hp[x] = eval_hp4_at(src, cx, hp0);
    }
}

#[attune(_*_t, +v4(cfg(avx512)), define(f32x16))]
fn blend4_lp_row_impl(
    token: Token,
    r0: &[f32],
    r1: &[f32],
    r2: &[f32],
    r3: &[f32],
    dst: &mut [f32],
) {
    let w = dst.len();
    let v0 = f32x16::splat_t(token, LP0);
    let v1 = f32x16::splat_t(token, LP1);
    let chunks = w / 16;
    for c in 0..chunks {
        let o = c * 16;
        let a = f32x16::load_t(token, r0[o..o + 16].try_into().unwrap());
        let b = f32x16::load_t(token, r1[o..o + 16].try_into().unwrap());
        let cc = f32x16::load_t(token, r2[o..o + 16].try_into().unwrap());
        let d = f32x16::load_t(token, r3[o..o + 16].try_into().unwrap());
        let out = v0 * (a + d) + v1 * (b + cc);
        out.store((&mut dst[o..o + 16]).try_into().unwrap());
    }
    for x in (chunks * 16)..w {
        dst[x] = LP0 * (r0[x] + r3[x]) + LP1 * (r1[x] + r2[x]);
    }
}

#[inline]
fn blend4_lp_row(r0: &[f32], r1: &[f32], r2: &[f32], r3: &[f32], dst: &mut [f32]) {
    attuned!(
        blend4_lp_row_impl(r0, r1, r2, r3, dst),
        [_v4(cfg(avx512)), _v3, _neon, _wasm128, _scalar]
    );
}

#[attune(_*_t, +v4(cfg(avx512)), define(f32x16))]
fn blend4_lp_hp_row_impl(
    token: Token,
    r0: &[f32],
    r1: &[f32],
    r2: &[f32],
    r3: &[f32],
    dst_lp: &mut [f32],
    dst_hp: &mut [f32],
    hp0: f32,
) {
    let w = dst_lp.len();
    let vl0 = f32x16::splat_t(token, LP0);
    let vl1 = f32x16::splat_t(token, LP1);
    let vh0 = f32x16::splat_t(token, hp0);
    let vh1 = f32x16::splat_t(token, HP1);
    let chunks = w / 16;
    for c in 0..chunks {
        let o = c * 16;
        let a = f32x16::load_t(token, r0[o..o + 16].try_into().unwrap());
        let b = f32x16::load_t(token, r1[o..o + 16].try_into().unwrap());
        let cc = f32x16::load_t(token, r2[o..o + 16].try_into().unwrap());
        let d = f32x16::load_t(token, r3[o..o + 16].try_into().unwrap());
        let lp = vl0 * (a + d) + vl1 * (b + cc);
        let hp = vh0 * (a - d) + vh1 * (b - cc);
        lp.store((&mut dst_lp[o..o + 16]).try_into().unwrap());
        hp.store((&mut dst_hp[o..o + 16]).try_into().unwrap());
    }
    for x in (chunks * 16)..w {
        dst_lp[x] = LP0 * (r0[x] + r3[x]) + LP1 * (r1[x] + r2[x]);
        dst_hp[x] = hp0 * (r0[x] - r3[x]) + HP1 * (r1[x] - r2[x]);
    }
}

#[inline]
fn blend4_lp_hp_row(
    r0: &[f32],
    r1: &[f32],
    r2: &[f32],
    r3: &[f32],
    dst_lp: &mut [f32],
    dst_hp: &mut [f32],
    hp0: f32,
) {
    attuned!(
        blend4_lp_hp_row_impl(r0, r1, r2, r3, dst_lp, dst_hp, hp0),
        [_v4(cfg(avx512)), _v3, _neon, _wasm128, _scalar]
    );
}

/// Horizontally decimate one stripe (`rh` rows of width `w`) straight to `w_l2 = w.div_ceil(4)`
/// using `LP_x2(LP_x1)` for `y/a/b` and `HP_x2(LP_x1)` for `y`.
pub(crate) fn bin4_decimate_stripe_horiz(
    y: &[f32],
    a: &[f32],
    b: &[f32],
    w: usize,
    rh: usize,
    hp0: f32,
    tmp_l1: &mut Vec<f32>,
) -> ZensimCResult<Bin4StripeRows> {
    let w1 = w.div_ceil(2);
    let w2 = w1.div_ceil(2);
    if tmp_l1.len() < w1 {
        tmp_l1.try_reserve_exact(w1 - tmp_l1.len()).map_err(|_| {
            whereat::at(crate::c::error::ZensimCError::AllocationFailed(
                "bin4 tmp_l1",
            ))
        })?;
        tmp_l1.resize(w1, 0.0);
    }
    let m2 = rh * w2;
    let mut y_lp = try_vec_f32(m2, "bin4 stripe y_lp")?;
    let mut y_hp = try_vec_f32(m2, "bin4 stripe y_hp")?;
    let mut a_lp = try_vec_f32(m2, "bin4 stripe a_lp")?;
    let mut b_lp = try_vec_f32(m2, "bin4 stripe b_lp")?;
    let row_l1 = &mut tmp_l1[..w1];
    for ly in 0..rh {
        let src_off = ly * w;
        let dst_off = ly * w2;
        bin4_lp_row(&y[src_off..src_off + w], row_l1);
        bin4_lp_hp_row(
            row_l1,
            &mut y_lp[dst_off..dst_off + w2],
            &mut y_hp[dst_off..dst_off + w2],
            hp0,
        );
        bin4_lp_row(&a[src_off..src_off + w], row_l1);
        bin4_lp_row(row_l1, &mut a_lp[dst_off..dst_off + w2]);
        bin4_lp_row(&b[src_off..src_off + w], row_l1);
        bin4_lp_row(row_l1, &mut b_lp[dst_off..dst_off + w2]);
    }
    Ok(Bin4StripeRows {
        rh,
        y_lp,
        y_hp,
        a_lp,
        b_lp,
    })
}

/// Streaming 1D vertical decimation (`L0 -> L1` with `LP_y1`) on width-`w2` rows.
/// Buffers at most `6` rows for `h >= 6` (exact `reflect-101` for every `h >= 1`).
struct VertLpRing {
    w: usize,
    h: usize,
    h_out: usize,
    pushed: usize,
    emitted: usize,
    /// Circular ring of `8` rows (or all rows if `h < 8`) to cover `reflect-101` at both ends.
    buf: Vec<f32>,
}

impl VertLpRing {
    fn try_new(w: usize, h: usize) -> ZensimCResult<Self> {
        let cap_rows = if h < 8 { h.max(1) } else { 8 };
        let buf = try_vec_f32(cap_rows * w, "bin4 vert ring")?;
        Ok(Self {
            w,
            h,
            h_out: h.div_ceil(2),
            pushed: 0,
            emitted: 0,
            buf,
        })
    }

    #[inline(always)]
    fn slot(&self, row_idx: usize) -> &[f32] {
        let s = if self.h < 8 { row_idx } else { row_idx & 7 };
        &self.buf[s * self.w..(s + 1) * self.w]
    }

    #[inline(always)]
    fn slot_mut(&mut self, row_idx: usize) -> &mut [f32] {
        let s = if self.h < 8 { row_idx } else { row_idx & 7 };
        &mut self.buf[s * self.w..(s + 1) * self.w]
    }

    /// Push one input row and invoke `on_out(y_out, row)` for every output row now ready.
    fn push_row<F: FnMut(usize, &[f32])>(
        &mut self,
        row: &[f32],
        tmp_out: &mut [f32],
        mut on_out: F,
    ) {
        let y = self.pushed;
        self.slot_mut(y).copy_from_slice(row);
        self.pushed += 1;

        if self.h < 8 {
            if self.pushed == self.h {
                for yo in 0..self.h_out {
                    let cy = (2 * yo) as isize;
                    let i0 = reflect_101(cy - 1, self.h);
                    let i1 = reflect_101(cy, self.h);
                    let i2 = reflect_101(cy + 1, self.h);
                    let i3 = reflect_101(cy + 2, self.h);
                    blend4_lp_row(
                        self.slot(i0),
                        self.slot(i1),
                        self.slot(i2),
                        self.slot(i3),
                        tmp_out,
                    );
                    on_out(yo, tmp_out);
                }
                self.emitted = self.h_out;
            }
            return;
        }

        // For h >= 8: output row yo needs max index = min(2*yo + 2, h - 1).
        while self.emitted < self.h_out {
            let yo = self.emitted;
            let cy = (2 * yo) as isize;
            let need = ((2 * yo + 2).min(self.h - 1)) + 1;
            if self.pushed < need {
                break;
            }
            let i0 = reflect_101(cy - 1, self.h);
            let i1 = reflect_101(cy, self.h);
            let i2 = reflect_101(cy + 1, self.h);
            let i3 = reflect_101(cy + 2, self.h);
            blend4_lp_row(
                self.slot(i0),
                self.slot(i1),
                self.slot(i2),
                self.slot(i3),
                tmp_out,
            );
            on_out(yo, tmp_out);
            self.emitted += 1;
        }
    }
}

/// Streaming 2-stage (`L0 -> L1 -> L2`) vertical reducer for `Bin4Deriv4` / `Bin4Grad4` `L2` planes.
/// Retains ONLY tiny rolling rings (`< 256 KB` on 12 MP) plus the final `L2` output planes.
pub(crate) struct Bin4L2Accumulator {
    w2: usize,
    h2: usize,
    hp0: f32,
    // Stage 1 (L0 -> L1) rings
    s1_ylp: VertLpRing,
    s1_yhp: VertLpRing,
    s1_alp: VertLpRing,
    s1_blp: VertLpRing,
    // Stage 2 (L1 -> L2) rings
    s2_ylp: VertLpRing,
    s2_yhp: VertLpRing,
    s2_alp: VertLpRing,
    s2_blp: VertLpRing,
    // Final L2 planes (w2 * h2)
    y2_l: Vec<f32>,
    y2_h: Vec<f32>,
    y2_v: Vec<f32>,
    a2_l: Vec<f32>,
    b2_l: Vec<f32>,
    // 1-row scratch for stage-1 output
    tmp_row: Vec<f32>,
}

impl Bin4L2Accumulator {
    pub(crate) fn try_new(w: usize, h: usize, hp0: f32) -> ZensimCResult<Self> {
        let w1 = w.div_ceil(2);
        let h1 = h.div_ceil(2);
        let w2 = w1.div_ceil(2);
        let h2 = h1.div_ceil(2);
        let m2 = w2 * h2;
        Ok(Self {
            w2,
            h2,
            hp0,
            s1_ylp: VertLpRing::try_new(w2, h)?,
            s1_yhp: VertLpRing::try_new(w2, h)?,
            s1_alp: VertLpRing::try_new(w2, h)?,
            s1_blp: VertLpRing::try_new(w2, h)?,
            s2_ylp: VertLpRing::try_new(w2, h1)?,
            s2_yhp: VertLpRing::try_new(w2, h1)?,
            s2_alp: VertLpRing::try_new(w2, h1)?,
            s2_blp: VertLpRing::try_new(w2, h1)?,
            y2_l: try_vec_f32(m2, "bin4 y2_l")?,
            y2_h: try_vec_f32(m2, "bin4 y2_h")?,
            y2_v: try_vec_f32(m2, "bin4 y2_v")?,
            a2_l: try_vec_f32(m2, "bin4 a2_l")?,
            b2_l: try_vec_f32(m2, "bin4 b2_l")?,
            tmp_row: try_vec_f32(w2, "bin4 tmp_row")?,
        })
    }

    /// Push one horizontally-decimated stripe in exact ascending `by` order.
    pub(crate) fn push_stripe(&mut self, st: &Bin4StripeRows) {
        let w2 = self.w2;
        let hp0 = self.hp0;
        for ly in 0..st.rh {
            let off = ly * w2;
            // y_lp -> L1 -> (y2_l = LP_y2(LP_x), y2_h = HP_y2(LP_x) = lh)
            let s2_ylp = &mut self.s2_ylp;
            let y2_l = &mut self.y2_l;
            let y2_h = &mut self.y2_h;
            self.s1_ylp
                .push_row(&st.y_lp[off..off + w2], &mut self.tmp_row, |_y1, row_l1| {
                    push_stage2_lp_hp(s2_ylp, row_l1, y2_l, y2_h, hp0);
                });
            // y_hp -> L1 -> y2_v = LP_y2(HP_x) = hl
            let s2_yhp = &mut self.s2_yhp;
            let y2_v = &mut self.y2_v;
            self.s1_yhp
                .push_row(&st.y_hp[off..off + w2], &mut self.tmp_row, |_y1, row_l1| {
                    push_stage2_lp_only(s2_yhp, row_l1, y2_v);
                });
            // a_lp -> L1 -> a2_l
            let s2_alp = &mut self.s2_alp;
            let a2_l = &mut self.a2_l;
            self.s1_alp
                .push_row(&st.a_lp[off..off + w2], &mut self.tmp_row, |_y1, row_l1| {
                    push_stage2_lp_only(s2_alp, row_l1, a2_l);
                });
            // b_lp -> L1 -> b2_l
            let s2_blp = &mut self.s2_blp;
            let b2_l = &mut self.b2_l;
            self.s1_blp
                .push_row(&st.b_lp[off..off + w2], &mut self.tmp_row, |_y1, row_l1| {
                    push_stage2_lp_only(s2_blp, row_l1, b2_l);
                });
        }
    }

    /// Finish `L2 -> L3 -> L4` (`Bin4`) and assemble `pc_l2`.
    pub(crate) fn finalize(
        self,
        pulse: Option<&dyn how_far::Pulse>,
    ) -> ZensimCResult<Bin4L2Planes> {
        check_pulse(pulse)?;
        let (w3, h3, y3_l, y3_h, y3_v) =
            bin4_ll_hl_lh(&self.y2_l, self.w2, self.h2, self.hp0, pulse)?;
        let (w4, h4, _y4_l, y4_h, y4_v) = bin4_ll_hl_lh(&y3_l, w3, h3, self.hp0, pulse)?;
        let pc_l2 = compute_clean_pc_l2(
            &self.y2_h, &self.y2_v, self.w2, self.h2, &y3_h, &y3_v, w3, h3, &y4_h, &y4_v, w4, h4,
            pulse,
        )?;
        Ok(Bin4L2Planes {
            w2: self.w2,
            h2: self.h2,
            y2_l: self.y2_l,
            a2_l: self.a2_l,
            b2_l: self.b2_l,
            pc_l2,
        })
    }
}

fn push_stage2_lp_only(ring: &mut VertLpRing, row_l1: &[f32], dst_plane: &mut [f32]) {
    let w = ring.w;
    let y = ring.pushed;
    ring.slot_mut(y).copy_from_slice(row_l1);
    ring.pushed += 1;

    if ring.h < 8 {
        if ring.pushed == ring.h {
            for yo in 0..ring.h_out {
                let cy = (2 * yo) as isize;
                let i0 = reflect_101(cy - 1, ring.h);
                let i1 = reflect_101(cy, ring.h);
                let i2 = reflect_101(cy + 1, ring.h);
                let i3 = reflect_101(cy + 2, ring.h);
                blend4_lp_row(
                    ring.slot(i0),
                    ring.slot(i1),
                    ring.slot(i2),
                    ring.slot(i3),
                    &mut dst_plane[yo * w..(yo + 1) * w],
                );
            }
            ring.emitted = ring.h_out;
        }
        return;
    }

    while ring.emitted < ring.h_out {
        let yo = ring.emitted;
        let cy = (2 * yo) as isize;
        let need = ((2 * yo + 2).min(ring.h - 1)) + 1;
        if ring.pushed < need {
            break;
        }
        let i0 = reflect_101(cy - 1, ring.h);
        let i1 = reflect_101(cy, ring.h);
        let i2 = reflect_101(cy + 1, ring.h);
        let i3 = reflect_101(cy + 2, ring.h);
        blend4_lp_row(
            ring.slot(i0),
            ring.slot(i1),
            ring.slot(i2),
            ring.slot(i3),
            &mut dst_plane[yo * w..(yo + 1) * w],
        );
        ring.emitted += 1;
    }
}

fn push_stage2_lp_hp(
    ring: &mut VertLpRing,
    row_l1: &[f32],
    dst_lp: &mut [f32],
    dst_hp: &mut [f32],
    hp0: f32,
) {
    let w = ring.w;
    let y = ring.pushed;
    ring.slot_mut(y).copy_from_slice(row_l1);
    ring.pushed += 1;

    if ring.h < 8 {
        if ring.pushed == ring.h {
            for yo in 0..ring.h_out {
                let cy = (2 * yo) as isize;
                let i0 = reflect_101(cy - 1, ring.h);
                let i1 = reflect_101(cy, ring.h);
                let i2 = reflect_101(cy + 1, ring.h);
                let i3 = reflect_101(cy + 2, ring.h);
                blend4_lp_hp_row(
                    ring.slot(i0),
                    ring.slot(i1),
                    ring.slot(i2),
                    ring.slot(i3),
                    &mut dst_lp[yo * w..(yo + 1) * w],
                    &mut dst_hp[yo * w..(yo + 1) * w],
                    hp0,
                );
            }
            ring.emitted = ring.h_out;
        }
        return;
    }

    while ring.emitted < ring.h_out {
        let yo = ring.emitted;
        let cy = (2 * yo) as isize;
        let need = ((2 * yo + 2).min(ring.h - 1)) + 1;
        if ring.pushed < need {
            break;
        }
        let i0 = reflect_101(cy - 1, ring.h);
        let i1 = reflect_101(cy, ring.h);
        let i2 = reflect_101(cy + 1, ring.h);
        let i3 = reflect_101(cy + 2, ring.h);
        blend4_lp_hp_row(
            ring.slot(i0),
            ring.slot(i1),
            ring.slot(i2),
            ring.slot(i3),
            &mut dst_lp[yo * w..(yo + 1) * w],
            &mut dst_hp[yo * w..(yo + 1) * w],
            hp0,
        );
        ring.emitted += 1;
    }
}

/// Separable 2D `Bin4` decomposition `(nw, nh, ll, lh, hl)` on a small coarse plane
/// (`L2->L3` or `L3->L4`), matching `kernel_pyr::decompose_full` return order:
/// `lh = HP_y(LP_x)` (`y_h` in `compute_clean_pc_l2`) and `hl = LP_y(HP_x)` (`y_v`).
fn bin4_ll_hl_lh(
    src: &[f32],
    w: usize,
    h: usize,
    hp0: f32,
    pulse: Option<&dyn how_far::Pulse>,
) -> ZensimCResult<(usize, usize, Vec<f32>, Vec<f32>, Vec<f32>)> {
    check_pulse(pulse)?;
    let nw = w.div_ceil(2);
    let nh = h.div_ceil(2);
    let mut tmp_lp = try_vec_f32(h * nw, "bin4 coarse tmp_lp")?;
    let mut tmp_hp = try_vec_f32(h * nw, "bin4 coarse tmp_hp")?;
    for y in 0..h {
        bin4_lp_hp_row(
            &src[y * w..(y + 1) * w],
            &mut tmp_lp[y * nw..(y + 1) * nw],
            &mut tmp_hp[y * nw..(y + 1) * nw],
            hp0,
        );
    }
    let m = nw * nh;
    let mut ll = try_vec_with_capacity(m, "bin4 coarse ll")?;
    ll.resize(m, 0.0);
    let mut lh = try_vec_with_capacity(m, "bin4 coarse lh")?;
    lh.resize(m, 0.0);
    let mut hl = try_vec_with_capacity(m, "bin4 coarse hl")?;
    hl.resize(m, 0.0);
    for y in 0..nh {
        let cy = (2 * y) as isize;
        let i0 = reflect_101(cy - 1, h) * nw;
        let i1 = reflect_101(cy, h) * nw;
        let i2 = reflect_101(cy + 1, h) * nw;
        let i3 = reflect_101(cy + 2, h) * nw;
        let d = y * nw;
        blend4_lp_hp_row(
            &tmp_lp[i0..i0 + nw],
            &tmp_lp[i1..i1 + nw],
            &tmp_lp[i2..i2 + nw],
            &tmp_lp[i3..i3 + nw],
            &mut ll[d..d + nw],
            &mut lh[d..d + nw],
            hp0,
        );
        blend4_lp_row(
            &tmp_hp[i0..i0 + nw],
            &tmp_hp[i1..i1 + nw],
            &tmp_hp[i2..i2 + nw],
            &tmp_hp[i3..i3 + nw],
            &mut hl[d..d + nw],
        );
    }
    Ok((nw, nh, ll, lh, hl))
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    /// Independent textbook 4-tap convolution matching `kernel_pyr.rs::decompose_full`
    /// (`LP = [1, 3, 3, 1]/8`, `HP = [hp0, HP1, -HP1, -hp0]`), without reusing any helper
    /// from the production streaming/SIMD path.
    fn naive_bin4_2d(
        src: &[f32],
        w: usize,
        h: usize,
        hp0: f32,
    ) -> (usize, usize, Vec<f32>, Vec<f32>, Vec<f32>) {
        const LP: [f32; 4] = [0.125, 0.375, 0.375, 0.125];
        let hp: [f32; 4] = [hp0, 0.474_341_64, -0.474_341_64, -hp0];
        let nw = w.div_ceil(2);
        let nh = h.div_ceil(2);
        let mut h_lp = vec![0.0f32; h * nw];
        let mut h_hp = vec![0.0f32; h * nw];
        for y in 0..h {
            let row = &src[y * w..(y + 1) * w];
            for x in 0..nw {
                let cx = (2 * x) as isize;
                let mut sl = 0.0f32;
                let mut sh = 0.0f32;
                for t in 0..4 {
                    let s = row[reflect_101(cx + (t as isize) - 1, w)];
                    sl += LP[t] * s;
                    sh += hp[t] * s;
                }
                h_lp[y * nw + x] = sl;
                h_hp[y * nw + x] = sh;
            }
        }
        let mut ll = vec![0.0f32; nh * nw];
        let mut lh = vec![0.0f32; nh * nw];
        let mut hl = vec![0.0f32; nh * nw];
        for y in 0..nh {
            let cy = (2 * y) as isize;
            for x in 0..nw {
                let mut s_ll = 0.0f32;
                let mut s_lh = 0.0f32;
                let mut s_hl = 0.0f32;
                for t in 0..4 {
                    let ry = reflect_101(cy + (t as isize) - 1, h);
                    let vl = h_lp[ry * nw + x];
                    let vh = h_hp[ry * nw + x];
                    s_ll += LP[t] * vl;
                    s_lh += hp[t] * vl;
                    s_hl += LP[t] * vh;
                }
                ll[y * nw + x] = s_ll;
                lh[y * nw + x] = s_lh;
                hl[y * nw + x] = s_hl;
            }
        }
        (nw, nh, ll, lh, hl)
    }

    /// Dead-simple textbook 2D `Bin4` oracle matching `kernel_pyr.rs::decompose_full`.
    fn oracle_bin4_l2(
        y0: &[f32],
        a0: &[f32],
        b0: &[f32],
        w: usize,
        h: usize,
        hp0: f32,
    ) -> (Bin4L2Planes, Vec<f32>, Vec<f32>) {
        let (w1, h1, y1_l, _, _) = naive_bin4_2d(y0, w, h, hp0);
        let (_, _, a1_l, _, _) = naive_bin4_2d(a0, w, h, hp0);
        let (_, _, b1_l, _, _) = naive_bin4_2d(b0, w, h, hp0);
        let (w2, h2, y2_l, y2_h, y2_v) = naive_bin4_2d(&y1_l, w1, h1, hp0);
        let (_, _, a2_l, _, _) = naive_bin4_2d(&a1_l, w1, h1, hp0);
        let (_, _, b2_l, _, _) = naive_bin4_2d(&b1_l, w1, h1, hp0);
        let (w3, h3, y3_l, y3_h, y3_v) = naive_bin4_2d(&y2_l, w2, h2, hp0);
        let (w4, h4, _, y4_h, y4_v) = naive_bin4_2d(&y3_l, w3, h3, hp0);
        let pc_l2 = compute_clean_pc_l2(
            &y2_h, &y2_v, w2, h2, &y3_h, &y3_v, w3, h3, &y4_h, &y4_v, w4, h4, None,
        )
        .unwrap();
        (
            Bin4L2Planes {
                w2,
                h2,
                y2_l,
                a2_l,
                b2_l,
                pc_l2,
            },
            y2_h,
            y2_v,
        )
    }

    #[test]
    fn deriv4_and_grad4_hp_vanishing_moments_and_zero_dc() {
        // Deriv4: exact 3 vanishing moments (constant, linear ramp, interior quadratic -> 0.0)
        // Grad4: exact 1st-order step detector (constant -> 0.0, linear ramp -> non-zero constant)
        let n = 32usize;
        let flat = vec![0.73f32; n];
        let mut lp = vec![0.0f32; n / 2];
        let mut hp = vec![0.0f32; n / 2];
        for hp0 in [HP0_DERIV, HP0_GRAD] {
            bin4_lp_hp_row(&flat, &mut lp, &mut hp, hp0);
            for &v in &lp {
                assert!((v - 0.73).abs() < 1e-6, "LP DC drift: {v}");
            }
            for &v in &hp {
                assert!(v.abs() < 1e-6, "HP (hp0={hp0}) leaked DC: {v}");
            }
        }

        // Interior ramp & quadratic (away from reflect-101 corners)
        let ramp: Vec<f32> = (0..n).map(|x| x as f32 * 0.125).collect();
        bin4_lp_hp_row(&ramp, &mut lp, &mut hp, HP0_DERIV);
        for &v in &hp[1..n / 2 - 1] {
            assert!(v.abs() < 1e-6, "Deriv4 HP leaked linear ramp: {v}");
        }
        // Grad4 must detect a linear ramp with uniform non-zero response (-1.25 * 0.125 * 1/sqrt(40) * 8)
        bin4_lp_hp_row(&ramp, &mut lp, &mut hp, HP0_GRAD);
        for &v in &hp[1..n / 2 - 1] {
            assert!(
                v.abs() > 0.1,
                "Grad4 HP must respond to linear ramp, got {v}"
            );
        }
        let quad: Vec<f32> = (0..n).map(|x| (x as f32 * 0.1).powi(2)).collect();
        bin4_lp_hp_row(&quad, &mut lp, &mut hp, HP0_DERIV);
        for &v in &hp[1..n / 2 - 1] {
            assert!(v.abs() < 1e-5, "Deriv4 HP leaked quadratic: {v}");
        }

        // Vertical SIMD blend4_lp_hp_row on flat constant rows must also produce exact 0 HP
        let r = vec![0.5f32; 23];
        let mut vlp = vec![0.0f32; 23];
        let mut vhp = vec![0.0f32; 23];
        for hp0 in [HP0_DERIV, HP0_GRAD] {
            blend4_lp_hp_row(&r, &r, &r, &r, &mut vlp, &mut vhp, hp0);
            for &v in &vlp {
                assert!((v - 0.5).abs() < 1e-6, "vert LP DC drift: {v}");
            }
            for &v in &vhp {
                assert!(v.abs() < 1e-6, "vert HP (hp0={hp0}) leaked DC: {v}");
            }
        }

        // Full streaming Bin4L2Accumulator on a flat non-black image must yield pc_l2 == 0.0
        let (w, h) = (64, 64);
        let y0 = vec![0.5f32; w * h];
        let a0 = vec![0.0f32; w * h];
        let b0 = vec![0.0f32; w * h];
        for kernel in [CleanCoreL2Kernel::Bin4Deriv4, CleanCoreL2Kernel::Bin4Grad4] {
            let hp0 = kernel.hp0();
            let mut acc = Bin4L2Accumulator::try_new(w, h, hp0).unwrap();
            let mut tmp = Vec::new();
            for by in 0..(h / 16) {
                let off = by * 16 * w;
                let st = bin4_decimate_stripe_horiz(
                    &y0[off..off + 16 * w],
                    &a0[off..off + 16 * w],
                    &b0[off..off + 16 * w],
                    w,
                    16,
                    hp0,
                    &mut tmp,
                )
                .unwrap();
                acc.push_stripe(&st);
            }
            let planes = acc.finalize(None).unwrap();
            let max_pc = planes.pc_l2.iter().copied().fold(0.0f32, f32::max);
            assert_eq!(
                max_pc, 0.0,
                "{kernel:?} flat image pc_l2 must be 0.0, got {max_pc}"
            );
        }
    }

    #[test]
    fn streaming_bin4_matches_2d_oracle_all_sizes() {
        let mut s = 0x1234_5678u32;
        let mut next = || -> f32 {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            ((s & 0xFFFF) as f32) / 65535.0
        };
        let sizes: &[(usize, usize)] = &[
            (1, 1),
            (2, 2),
            (3, 5),
            (7, 9),
            (8, 8),
            (15, 16),
            (16, 17),
            (17, 15),
            (31, 33),
            (32, 32),
            (64, 48),
            (73, 67),
            (97, 83),
            (128, 128),
        ];
        for kernel in [CleanCoreL2Kernel::Bin4Deriv4, CleanCoreL2Kernel::Bin4Grad4] {
            let hp0 = kernel.hp0();
            for &(w, h) in sizes {
                let n = w * h;
                let y0: Vec<f32> = (0..n).map(|_| next()).collect();
                let a0: Vec<f32> = (0..n).map(|_| next() - 0.5).collect();
                let b0: Vec<f32> = (0..n).map(|_| next() - 0.5).collect();

                let (oracle, oracle_y2_h, oracle_y2_v) = oracle_bin4_l2(&y0, &a0, &b0, w, h, hp0);

                let mut acc = Bin4L2Accumulator::try_new(w, h, hp0).unwrap();
                let mut tmp = Vec::new();
                let nby = h.div_ceil(16);
                for by in 0..nby {
                    let y_start = by * 16;
                    let rh = (h - y_start).min(16);
                    let off = y_start * w;
                    let st = bin4_decimate_stripe_horiz(
                        &y0[off..off + rh * w],
                        &a0[off..off + rh * w],
                        &b0[off..off + rh * w],
                        w,
                        rh,
                        hp0,
                        &mut tmp,
                    )
                    .unwrap();
                    acc.push_stripe(&st);
                }
                let got_y2_h = acc.y2_h.clone();
                let got_y2_v = acc.y2_v.clone();
                let got = acc.finalize(None).unwrap();
                assert_eq!((got.w2, got.h2), (oracle.w2, oracle.h2));
                for (name, g, o) in [
                    ("y2_l", &got.y2_l, &oracle.y2_l),
                    ("a2_l", &got.a2_l, &oracle.a2_l),
                    ("b2_l", &got.b2_l, &oracle.b2_l),
                    ("y2_h", &got_y2_h, &oracle_y2_h),
                    ("y2_v", &got_y2_v, &oracle_y2_v),
                    ("pc_l2", &got.pc_l2, &oracle.pc_l2),
                ] {
                    let max_d = g
                        .iter()
                        .zip(o.iter())
                        .map(|(x, y)| (x - y).abs())
                        .fold(0.0f32, f32::max);
                    assert!(
                        max_d < 1e-5,
                        "{kernel:?} size {w}x{h} {name} mismatch vs 2D oracle: max_diff={max_d:.3e}"
                    );
                }
            }
        }
    }
}
