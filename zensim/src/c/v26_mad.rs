//! Pure safe-Rust streaming SIMD `MadVis` (`24` features: `16` HI + `8` LO) for `CleanCore v2.6`.
//!
//! Zero-halo across strips, bit-exact `1T == MT == warm`, exact `0.000e+00` at identity.

use archmage::prelude::*;
use magemath::SimdMath as _;
use magemath::log1pf::{Log1pfDomain, Log1pfOptions};
use magemath::logf::{LogfDomain, LogfOptions};

/// Number of `MAD`-style features (`16` HI + `8` LO).
pub(crate) const D_MAD: usize = 24;

const TAU_C: f32 = 0.006_737_947;
const MU_FLOOR: f32 = 0.05;
const THETA_FLOOR: f32 = 1e-4;
const LO_EPS_V: f32 = 1e-4;
const SUBNORMAL_FLUSH: f32 = 1e-30;

const MAD_LN: u128 = LogfOptions::new()
    .domain(LogfDomain::PositiveNormals)
    .midp()
    .bit_exact()
    .clamp_finite()
    .caller()
    .bits();

const MAD_LOG1P: u128 = Log1pfOptions::new()
    .domain(Log1pfDomain::NonNegative)
    .midp()
    .bit_exact()
    .clamp_finite()
    .caller()
    .bits();

/// Deterministic pairwise sum of an `f32x8` (bit-exact across AVX-512 / AVX2 / NEON / scalar).
#[inline(always)]
fn sum8_exact(a: [f32; 8]) -> f32 {
    ((a[0] + a[1]) + (a[2] + a[3])) + ((a[4] + a[5]) + (a[6] + a[7]))
}

/// Deterministic pairwise sum of an `f32x16` (bit-exact across AVX-512 / AVX2 / NEON / scalar).
#[inline(always)]
fn sum16_exact(a: [f32; 16]) -> f32 {
    let lo = ((a[0] + a[1]) + (a[2] + a[3])) + ((a[4] + a[5]) + (a[6] + a[7]));
    let hi = ((a[8] + a[9]) + (a[10] + a[11])) + ((a[12] + a[13]) + (a[14] + a[15]));
    lo + hi
}

#[inline(always)]
fn san(v: f32) -> f32 {
    if v.is_finite() && v.abs() >= SUBNORMAL_FLUSH {
        v
    } else {
        0.0
    }
}

/// Scalar fallback `θ_r` for a border `8×8` tile (four `4×4` quadrants).
#[inline]
fn tile_theta_8x8_border(r_plane: &[f32], nw: usize, nh: usize, xbase: usize, ybase: usize) -> f32 {
    let mut sum_all = 0.0f32;
    let mut sig_min = f32::INFINITY;
    for qy in 0..2 {
        let qyb = ybase + qy * 4;
        for qx in 0..2 {
            let qxb = xbase + qx * 4;
            let mut vals = [0.0f32; 16];
            let mut sq = 0.0f32;
            let mut k = 0usize;
            for dy in 0..4 {
                let row = (qyb + dy).min(nh - 1) * nw;
                for dx in 0..4 {
                    let v = san(r_plane[row + (qxb + dx).min(nw - 1)]);
                    vals[k] = v;
                    sq += v;
                    k += 1;
                }
            }
            sum_all += sq;
            let mu = sq * (1.0 / 16.0);
            let mut var = 0.0f32;
            for &v in &vals {
                let dv = v - mu;
                var += dv * dv;
            }
            let sig = (var * (1.0 / 16.0)).max(0.0).sqrt();
            if sig < sig_min {
                sig_min = sig;
            }
        }
    }
    let mu_r = (sum_all * (1.0 / 64.0)).max(MU_FLOOR);
    sig_min.max(TAU_C * mu_r).max(THETA_FLOOR)
}

/// Scalar fallback `θ_r` for a border `4×4` tile (four `2×2` quadrants).
#[inline]
fn tile_theta_4x4_border(r_plane: &[f32], nw: usize, nh: usize, xbase: usize, ybase: usize) -> f32 {
    let mut sum_all = 0.0f32;
    let mut sig_min = f32::INFINITY;
    for qy in 0..2 {
        let r0 = (ybase + qy * 2).min(nh - 1) * nw;
        let r1 = (ybase + qy * 2 + 1).min(nh - 1) * nw;
        for qx in 0..2 {
            let c0 = (xbase + qx * 2).min(nw - 1);
            let c1 = (xbase + qx * 2 + 1).min(nw - 1);
            let a = san(r_plane[r0 + c0]);
            let b = san(r_plane[r0 + c1]);
            let c = san(r_plane[r1 + c0]);
            let d = san(r_plane[r1 + c1]);
            let sq = a + b + c + d;
            sum_all += sq;
            let mu = sq * 0.25;
            let (da, db, dc, dd) = (a - mu, b - mu, c - mu, d - mu);
            let var = (da * da + db * db + dc * dc + dd * dd) * 0.25;
            let sig = var.max(0.0).sqrt();
            if sig < sig_min {
                sig_min = sig;
            }
        }
    }
    let mu_r = (sum_all * (1.0 / 16.0)).max(MU_FLOOR);
    sig_min.max(TAU_C * mu_r).max(THETA_FLOOR)
}

/// Scalar stabilized `(std, skew, kurt)` for a `4×4` tile of detail magnitudes (border fallback).
#[inline]
fn tile_lo_moments_scalar(vals: &[f32; 16]) -> [f32; 3] {
    let mut s = 0.0f32;
    for &v in vals {
        s += v;
    }
    let mu = s * (1.0 / 16.0);
    let (mut m2, mut m3, mut m4) = (0.0f32, 0.0f32, 0.0f32);
    for &v in vals {
        let d = v - mu;
        let d2 = d * d;
        m2 += d2;
        m3 += d2 * d;
        m4 += d2 * d2;
    }
    let var = (m2 * (1.0 / 16.0)).max(0.0);
    let sig = var.sqrt();
    let v_stab = var + LO_EPS_V;
    let s_stab = v_stab.sqrt();
    let skew = ((m3 * (1.0 / 16.0)) / (s_stab * v_stab)).clamp(-4.0, 4.0);
    let kurt = ((m4 * (1.0 / 16.0)) / (v_stab * v_stab)).clamp(0.0, 12.0);
    [sig, skew, kurt]
}

// ============================================================================
// SIMD KERNELS

/// `magemath` `ln::<MAD_LN>()` and `log1p::<MAD_LOG1P>()`!
#[attune(_*_t, +v4(cfg(avx512)), define(f32x8))]
#[allow(clippy::too_many_arguments, unused_assignments)]
fn push_hi_level_impl(
    token: Token,
    lvl: usize,
    r_plane: &[f32],
    d_plane: &[f32],
    nw: usize,
    nh: usize,
    precomp_theta: Option<&[f32]>,
) -> ([f64; 4], u64) {
    let tile_sz = if lvl == 0 { 8 } else { 4 };
    let inv_n = if lvl == 0 { 1.0 / 64.0 } else { 1.0 / 16.0 };
    let ntw = nw.div_ceil(tile_sz);
    let nth = nh.div_ceil(tile_sz);

    let v_zero = f32x8::zero_t(token);
    let v_one = f32x8::splat_t(token, 1.0);
    let v_sub = f32x8::splat_t(token, SUBNORMAL_FLUSH);
    let v_fmax = f32x8::splat_t(token, f32::MAX);

    macro_rules! san_v {
        ($x:expr) => {{
            let x = $x;
            let ax = x.abs();
            f32x8::blend(ax.simd_ge(v_sub) & ax.simd_le(v_fmax), x, v_zero)
        }};
    }

    let mut sums = [0.0f64; 4];
    let mut batch_rmse = [0.0f32; 8];
    let mut batch_theta = [THETA_FLOOR; 8];
    #[allow(unused_assignments)]
    let mut batch_len = 0usize;

    macro_rules! flush_batch {
        () => {{
            if batch_len > 0 {
                // Zero-fill any unused lanes so they contribute 0.0 to the reduction
                for k in batch_len..8 {
                    batch_rmse[k] = 0.0;
                    batch_theta[k] = 1.0;
                }
                let v_rmse = f32x8::from_array_t(token, batch_rmse);
                let v_th = f32x8::from_array_t(token, batch_theta);
                let active = v_rmse.simd_gt(v_zero) & v_rmse.simd_le(v_fmax);
                let ratio = f32x8::blend(active, (v_rmse / v_th).max(v_zero), v_zero);
                // Safe strict >= 1.0 input to PositiveNormals ln:
                let m_hard = f32x8::blend(
                    ratio.simd_gt(v_one),
                    ratio.max(v_one).ln::<MAD_LN>(),
                    v_zero,
                );
                let m_soft = ratio.log1p::<MAD_LOG1P>();
                let vh = f32x8::blend(active, m_hard * v_rmse, v_zero);
                let vs = f32x8::blend(active, m_soft * v_rmse, v_zero);
                let vh_a = vh.to_array();
                let vs_a = vs.to_array();
                for k in 0..batch_len {
                    let h = vh_a[k] as f64;
                    let s = vs_a[k] as f64;
                    let h2 = h * h;
                    let s2 = s * s;
                    sums[0] += h2;
                    sums[1] += h2 * h2;
                    sums[2] += s2;
                    sums[3] += s2 * s2;
                }
                batch_len = 0;
            }
        }};
    }

    macro_rules! push_tile {
        ($rmse:expr, $theta:expr) => {{
            batch_rmse[batch_len] = $rmse;
            batch_theta[batch_len] = $theta;
            batch_len += 1;
            if batch_len == 8 {
                flush_batch!();
            }
        }};
    }

    if lvl == 0 {
        let full_ty = nh / 8;
        let full_tx = nw / 8;
        for ty in 0..nth {
            let yb = ty * 8;
            let trow = ty * ntw;
            let interior_y = ty < full_ty;
            for tx in 0..ntw {
                let xb = tx * 8;
                if interior_y && tx < full_tx {
                    let r0 = san_v!(f32x8::load_t(
                        token,
                        r_plane[yb * nw + xb..yb * nw + xb + 8].try_into().unwrap()
                    ));
                    let r1 = san_v!(f32x8::load_t(
                        token,
                        r_plane[(yb + 1) * nw + xb..(yb + 1) * nw + xb + 8]
                            .try_into()
                            .unwrap()
                    ));
                    let r2 = san_v!(f32x8::load_t(
                        token,
                        r_plane[(yb + 2) * nw + xb..(yb + 2) * nw + xb + 8]
                            .try_into()
                            .unwrap()
                    ));
                    let r3 = san_v!(f32x8::load_t(
                        token,
                        r_plane[(yb + 3) * nw + xb..(yb + 3) * nw + xb + 8]
                            .try_into()
                            .unwrap()
                    ));
                    let r4 = san_v!(f32x8::load_t(
                        token,
                        r_plane[(yb + 4) * nw + xb..(yb + 4) * nw + xb + 8]
                            .try_into()
                            .unwrap()
                    ));
                    let r5 = san_v!(f32x8::load_t(
                        token,
                        r_plane[(yb + 5) * nw + xb..(yb + 5) * nw + xb + 8]
                            .try_into()
                            .unwrap()
                    ));
                    let r6 = san_v!(f32x8::load_t(
                        token,
                        r_plane[(yb + 6) * nw + xb..(yb + 6) * nw + xb + 8]
                            .try_into()
                            .unwrap()
                    ));
                    let r7 = san_v!(f32x8::load_t(
                        token,
                        r_plane[(yb + 7) * nw + xb..(yb + 7) * nw + xb + 8]
                            .try_into()
                            .unwrap()
                    ));

                    let d0 = san_v!(f32x8::load_t(
                        token,
                        d_plane[yb * nw + xb..yb * nw + xb + 8].try_into().unwrap()
                    ));
                    let d1 = san_v!(f32x8::load_t(
                        token,
                        d_plane[(yb + 1) * nw + xb..(yb + 1) * nw + xb + 8]
                            .try_into()
                            .unwrap()
                    ));
                    let d2 = san_v!(f32x8::load_t(
                        token,
                        d_plane[(yb + 2) * nw + xb..(yb + 2) * nw + xb + 8]
                            .try_into()
                            .unwrap()
                    ));
                    let d3 = san_v!(f32x8::load_t(
                        token,
                        d_plane[(yb + 3) * nw + xb..(yb + 3) * nw + xb + 8]
                            .try_into()
                            .unwrap()
                    ));
                    let d4 = san_v!(f32x8::load_t(
                        token,
                        d_plane[(yb + 4) * nw + xb..(yb + 4) * nw + xb + 8]
                            .try_into()
                            .unwrap()
                    ));
                    let d5 = san_v!(f32x8::load_t(
                        token,
                        d_plane[(yb + 5) * nw + xb..(yb + 5) * nw + xb + 8]
                            .try_into()
                            .unwrap()
                    ));
                    let d6 = san_v!(f32x8::load_t(
                        token,
                        d_plane[(yb + 6) * nw + xb..(yb + 6) * nw + xb + 8]
                            .try_into()
                            .unwrap()
                    ));
                    let d7 = san_v!(f32x8::load_t(
                        token,
                        d_plane[(yb + 7) * nw + xb..(yb + 7) * nw + xb + 8]
                            .try_into()
                            .unwrap()
                    ));

                    let e0 = r0 - d0;
                    let e1 = r1 - d1;
                    let e2 = r2 - d2;
                    let e3 = r3 - d3;
                    let e4 = r4 - d4;
                    let e5 = r5 - d5;
                    let e6 = r6 - d6;
                    let e7 = r7 - d7;
                    let e2_sum = sum8_exact(
                        (e0 * e0
                            + e1 * e1
                            + e2 * e2
                            + e3 * e3
                            + e4 * e4
                            + e5 * e5
                            + e6 * e6
                            + e7 * e7)
                            .to_array(),
                    );
                    let rmse_e = (e2_sum * inv_n).max(0.0).sqrt();

                    let theta_r = if let Some(th) = precomp_theta {
                        th[trow + tx]
                    } else {
                        let st = (r0 + r1 + r2 + r3).to_array();
                        let sq0 = st[0] + st[1] + st[2] + st[3];
                        let sq1 = st[4] + st[5] + st[6] + st[7];
                        let mu0 = sq0 * (1.0 / 16.0);
                        let mu1 = sq1 * (1.0 / 16.0);
                        let vmu_t =
                            f32x8::from_array_t(token, [mu0, mu0, mu0, mu0, mu1, mu1, mu1, mu1]);
                        let z0 = r0 - vmu_t;
                        let z1 = r1 - vmu_t;
                        let z2 = r2 - vmu_t;
                        let z3 = r3 - vmu_t;
                        let vt = (z0 * z0 + z1 * z1 + z2 * z2 + z3 * z3).to_array();
                        let var0 = (vt[0] + vt[1] + vt[2] + vt[3]) * (1.0 / 16.0);
                        let var1 = (vt[4] + vt[5] + vt[6] + vt[7]) * (1.0 / 16.0);

                        let sb = (r4 + r5 + r6 + r7).to_array();
                        let sq2 = sb[0] + sb[1] + sb[2] + sb[3];
                        let sq3 = sb[4] + sb[5] + sb[6] + sb[7];
                        let mu2 = sq2 * (1.0 / 16.0);
                        let mu3 = sq3 * (1.0 / 16.0);
                        let vmu_b =
                            f32x8::from_array_t(token, [mu2, mu2, mu2, mu2, mu3, mu3, mu3, mu3]);
                        let z4 = r4 - vmu_b;
                        let z5 = r5 - vmu_b;
                        let z6 = r6 - vmu_b;
                        let z7 = r7 - vmu_b;
                        let vb = (z4 * z4 + z5 * z5 + z6 * z6 + z7 * z7).to_array();
                        let var2 = (vb[0] + vb[1] + vb[2] + vb[3]) * (1.0 / 16.0);
                        let var3 = (vb[4] + vb[5] + vb[6] + vb[7]) * (1.0 / 16.0);

                        let sig_min = var0.min(var1).min(var2.min(var3)).max(0.0).sqrt();
                        let mu_r = ((sq0 + sq1 + sq2 + sq3) * (1.0 / 64.0)).max(MU_FLOOR);
                        sig_min.max(TAU_C * mu_r).max(THETA_FLOOR)
                    };
                    push_tile!(rmse_e, theta_r);
                } else {
                    let theta_r = if let Some(th) = precomp_theta {
                        th[trow + tx]
                    } else {
                        tile_theta_8x8_border(r_plane, nw, nh, xb, yb)
                    };
                    let mut e2_sum = 0.0f32;
                    for dy in 0..8 {
                        let row = (yb + dy).min(nh - 1) * nw;
                        for dx in 0..8 {
                            let idx = row + (xb + dx).min(nw - 1);
                            let e = san(r_plane[idx]) - san(d_plane[idx]);
                            e2_sum += e * e;
                        }
                    }
                    push_tile!((e2_sum * inv_n).max(0.0).sqrt(), theta_r);
                }
            }
        }
    } else {
        let full_ty = nh / 4;
        let full_tx_pairs = (nw / 8) * 2;
        for ty in 0..nth {
            let yb = ty * 4;
            let trow = ty * ntw;
            let interior_y = ty < full_ty;
            let mut tx = 0usize;
            if interior_y {
                while tx < full_tx_pairs {
                    let xb = tx * 4;
                    let r0 = san_v!(f32x8::load_t(
                        token,
                        r_plane[yb * nw + xb..yb * nw + xb + 8].try_into().unwrap()
                    ));
                    let r1 = san_v!(f32x8::load_t(
                        token,
                        r_plane[(yb + 1) * nw + xb..(yb + 1) * nw + xb + 8]
                            .try_into()
                            .unwrap()
                    ));
                    let r2 = san_v!(f32x8::load_t(
                        token,
                        r_plane[(yb + 2) * nw + xb..(yb + 2) * nw + xb + 8]
                            .try_into()
                            .unwrap()
                    ));
                    let r3 = san_v!(f32x8::load_t(
                        token,
                        r_plane[(yb + 3) * nw + xb..(yb + 3) * nw + xb + 8]
                            .try_into()
                            .unwrap()
                    ));

                    let d0 = san_v!(f32x8::load_t(
                        token,
                        d_plane[yb * nw + xb..yb * nw + xb + 8].try_into().unwrap()
                    ));
                    let d1 = san_v!(f32x8::load_t(
                        token,
                        d_plane[(yb + 1) * nw + xb..(yb + 1) * nw + xb + 8]
                            .try_into()
                            .unwrap()
                    ));
                    let d2 = san_v!(f32x8::load_t(
                        token,
                        d_plane[(yb + 2) * nw + xb..(yb + 2) * nw + xb + 8]
                            .try_into()
                            .unwrap()
                    ));
                    let d3 = san_v!(f32x8::load_t(
                        token,
                        d_plane[(yb + 3) * nw + xb..(yb + 3) * nw + xb + 8]
                            .try_into()
                            .unwrap()
                    ));

                    let e0 = r0 - d0;
                    let e1 = r1 - d1;
                    let e2 = r2 - d2;
                    let e3 = r3 - d3;
                    let e2_arr = (e0 * e0 + e1 * e1 + e2 * e2 + e3 * e3).to_array();
                    let rmse_a = ((e2_arr[0] + e2_arr[1] + e2_arr[2] + e2_arr[3]) * inv_n)
                        .max(0.0)
                        .sqrt();
                    let rmse_b = ((e2_arr[4] + e2_arr[5] + e2_arr[6] + e2_arr[7]) * inv_n)
                        .max(0.0)
                        .sqrt();

                    let (th_a, th_b) = if let Some(th) = precomp_theta {
                        (th[trow + tx], th[trow + tx + 1])
                    } else {
                        let st = (r0 + r1).to_array();
                        let sb = (r2 + r3).to_array();
                        let mt0 = (st[0] + st[1]) * 0.25;
                        let mt1 = (st[2] + st[3]) * 0.25;
                        let mt2 = (st[4] + st[5]) * 0.25;
                        let mt3 = (st[6] + st[7]) * 0.25;
                        let vmu_t =
                            f32x8::from_array_t(token, [mt0, mt0, mt1, mt1, mt2, mt2, mt3, mt3]);
                        let dt0 = r0 - vmu_t;
                        let dt1 = r1 - vmu_t;
                        let vt = (dt0 * dt0 + dt1 * dt1).to_array();

                        let mb0 = (sb[0] + sb[1]) * 0.25;
                        let mb1 = (sb[2] + sb[3]) * 0.25;
                        let mb2 = (sb[4] + sb[5]) * 0.25;
                        let mb3 = (sb[6] + sb[7]) * 0.25;
                        let vmu_b =
                            f32x8::from_array_t(token, [mb0, mb0, mb1, mb1, mb2, mb2, mb3, mb3]);
                        let db0 = r2 - vmu_b;
                        let db1 = r3 - vmu_b;
                        let vb = (db0 * db0 + db1 * db1).to_array();

                        let var_a = (vt[0] + vt[1])
                            .min(vt[2] + vt[3])
                            .min((vb[0] + vb[1]).min(vb[2] + vb[3]))
                            * 0.25;
                        let mu_a = ((mt0 + mt1 + mb0 + mb1) * 0.25).max(MU_FLOOR);
                        let ta = var_a.max(0.0).sqrt().max(TAU_C * mu_a).max(THETA_FLOOR);

                        let var_b = (vt[4] + vt[5])
                            .min(vt[6] + vt[7])
                            .min((vb[4] + vb[5]).min(vb[6] + vb[7]))
                            * 0.25;
                        let mu_b = ((mt2 + mt3 + mb2 + mb3) * 0.25).max(MU_FLOOR);
                        let tb = var_b.max(0.0).sqrt().max(TAU_C * mu_b).max(THETA_FLOOR);
                        (ta, tb)
                    };
                    push_tile!(rmse_a, th_a);
                    push_tile!(rmse_b, th_b);
                    tx += 2;
                }
            }
            while tx < ntw {
                let xb = tx * 4;
                let theta_r = if let Some(th) = precomp_theta {
                    th[trow + tx]
                } else {
                    tile_theta_4x4_border(r_plane, nw, nh, xb, yb)
                };
                let mut e2_sum = 0.0f32;
                for dy in 0..4 {
                    let row = (yb + dy).min(nh - 1) * nw;
                    for dx in 0..4 {
                        let idx = row + (xb + dx).min(nw - 1);
                        let e = san(r_plane[idx]) - san(d_plane[idx]);
                        e2_sum += e * e;
                    }
                }
                push_tile!((e2_sum * inv_n).max(0.0).sqrt(), theta_r);
                tx += 1;
            }
        }
    }
    flush_batch!();
    (sums, (ntw * nth) as u64)
}

/// Vectorized `MAD-LO` level accumulator (`f32x16`: 1 entire `4×4` tile per vector!).
#[attune(_*_t, +v4(cfg(avx512)), define(f32x16))]
#[allow(clippy::too_many_arguments)]
fn push_lo_level_impl(
    token: Token,
    r_bh: &[f32],
    r_bv: &[f32],
    r_bd: &[f32],
    d_bh: &[f32],
    d_bv: &[f32],
    d_bd: &[f32],
    nw: usize,
    nh: usize,
    precomp_r_stats: Option<&[[f32; 3]]>,
) -> ([f64; 4], u64) {
    let ntw = nw.div_ceil(4);
    let nth = nh.div_ceil(4);
    let full_ty = nh / 4;
    let full_tx = nw / 4;

    let v_zero = f32x16::zero_t(token);
    let v_sub = f32x16::splat_t(token, SUBNORMAL_FLUSH);
    let v_fmax = f32x16::splat_t(token, f32::MAX);
    let v_third = f32x16::splat_t(token, 1.0 / 3.0);

    macro_rules! load_tile16 {
        ($p:expr, $yb:expr, $xb:expr) => {{
            let r0 = &$p[$yb * nw + $xb..$yb * nw + $xb + 4];
            let r1 = &$p[($yb + 1) * nw + $xb..($yb + 1) * nw + $xb + 4];
            let r2 = &$p[($yb + 2) * nw + $xb..($yb + 2) * nw + $xb + 4];
            let r3 = &$p[($yb + 3) * nw + $xb..($yb + 3) * nw + $xb + 4];
            let x = f32x16::from_array_t(
                token,
                [
                    r0[0], r0[1], r0[2], r0[3], r1[0], r1[1], r1[2], r1[3], r2[0], r2[1], r2[2],
                    r2[3], r3[0], r3[1], r3[2], r3[3],
                ],
            );
            let ax = x.abs();
            f32x16::blend(ax.simd_ge(v_sub) & ax.simd_le(v_fmax), x, v_zero)
        }};
    }

    macro_rules! moments16 {
        ($vh:expr, $vv:expr, $vd:expr) => {{
            let e = (($vh * $vh + $vv * $vv + $vd * $vd) * v_third).sqrt();
            let mu = f32x16::splat_t(token, sum16_exact(e.to_array()) * (1.0 / 16.0));
            let d = e - mu;
            let d2 = d * d;
            let m2 = sum16_exact(d2.to_array());
            let m3 = sum16_exact((d2 * d).to_array());
            let m4 = sum16_exact((d2 * d2).to_array());
            let var = (m2 * (1.0 / 16.0)).max(0.0);
            let sig = var.sqrt();
            let v_stab = var + LO_EPS_V;
            let s_stab = v_stab.sqrt();
            let skew = ((m3 * (1.0 / 16.0)) / (s_stab * v_stab)).clamp(-4.0, 4.0);
            let kurt = ((m4 * (1.0 / 16.0)) / (v_stab * v_stab)).clamp(0.0, 12.0);
            [sig, skew, kurt]
        }};
    }

    let mut sums = [0.0f64; 4];
    for ty in 0..nth {
        let yb = ty * 4;
        let trow = ty * ntw;
        let interior_y = ty < full_ty;
        for tx in 0..ntw {
            let xb = tx * 4;
            let (rs, ds) = if interior_y && tx < full_tx {
                let rs = if let Some(st) = precomp_r_stats {
                    st[trow + tx]
                } else {
                    let rh = load_tile16!(r_bh, yb, xb);
                    let rv = load_tile16!(r_bv, yb, xb);
                    let rd = load_tile16!(r_bd, yb, xb);
                    moments16!(rh, rv, rd)
                };
                let dh = load_tile16!(d_bh, yb, xb);
                let dv = load_tile16!(d_bv, yb, xb);
                let dd = load_tile16!(d_bd, yb, xb);
                let ds = moments16!(dh, dv, dd);
                (rs, ds)
            } else {
                let rs = if let Some(st) = precomp_r_stats {
                    st[trow + tx]
                } else {
                    let mut rv = [0.0f32; 16];
                    let mut k = 0usize;
                    for dy in 0..4 {
                        let row = (yb + dy).min(nh - 1) * nw;
                        for dx in 0..4 {
                            let idx = row + (xb + dx).min(nw - 1);
                            let (h, v, d) = (san(r_bh[idx]), san(r_bv[idx]), san(r_bd[idx]));
                            rv[k] = ((h * h + v * v + d * d) * (1.0 / 3.0)).sqrt();
                            k += 1;
                        }
                    }
                    tile_lo_moments_scalar(&rv)
                };
                let mut dv = [0.0f32; 16];
                let mut k = 0usize;
                for dy in 0..4 {
                    let row = (yb + dy).min(nh - 1) * nw;
                    for dx in 0..4 {
                        let idx = row + (xb + dx).min(nw - 1);
                        let (h, v, d) = (san(d_bh[idx]), san(d_bv[idx]), san(d_bd[idx]));
                        dv[k] = ((h * h + v * v + d * d) * (1.0 / 3.0)).sqrt();
                        k += 1;
                    }
                }
                (rs, tile_lo_moments_scalar(&dv))
            };

            let d_std = (rs[0] - ds[0]).abs() as f64;
            let d_skw = (rs[1] - ds[1]).abs() as f64;
            let d_krt = (rs[2] - ds[2]).abs() as f64;
            let comb = d_std + 0.1 * d_skw + 0.05 * d_krt;
            let c2 = comb * comb;
            sums[0] += d_std * d_std;
            sums[1] += d_skw * d_skw;
            sums[2] += d_krt * d_krt;
            sums[3] += c2 * c2;
        }
    }
    (sums, (ntw * nth) as u64)
}

#[attune(_*_t, +v4(cfg(avx512)), define(f32x8))]
fn precompute_hi_l0_theta_impl(
    token: Token,
    r_plane: &[f32],
    nw: usize,
    nh: usize,
    dst: &mut alloc::vec::Vec<f32>,
) {
    let ntw = nw.div_ceil(8);
    let nth = nh.div_ceil(8);
    let full_ty = nh / 8;
    let full_tx = nw / 8;
    let v_zero = f32x8::zero_t(token);
    let v_sub = f32x8::splat_t(token, SUBNORMAL_FLUSH);
    let v_fmax = f32x8::splat_t(token, f32::MAX);

    macro_rules! san_v {
        ($x:expr) => {{
            let x = $x;
            let ax = x.abs();
            f32x8::blend(ax.simd_ge(v_sub) & ax.simd_le(v_fmax), x, v_zero)
        }};
    }

    for ty in 0..nth {
        let yb = ty * 8;
        let interior_y = ty < full_ty;
        for tx in 0..ntw {
            let xb = tx * 8;
            let theta_r = if interior_y && tx < full_tx {
                let r0 = san_v!(f32x8::load_t(
                    token,
                    r_plane[yb * nw + xb..yb * nw + xb + 8].try_into().unwrap()
                ));
                let r1 = san_v!(f32x8::load_t(
                    token,
                    r_plane[(yb + 1) * nw + xb..(yb + 1) * nw + xb + 8]
                        .try_into()
                        .unwrap()
                ));
                let r2 = san_v!(f32x8::load_t(
                    token,
                    r_plane[(yb + 2) * nw + xb..(yb + 2) * nw + xb + 8]
                        .try_into()
                        .unwrap()
                ));
                let r3 = san_v!(f32x8::load_t(
                    token,
                    r_plane[(yb + 3) * nw + xb..(yb + 3) * nw + xb + 8]
                        .try_into()
                        .unwrap()
                ));
                let r4 = san_v!(f32x8::load_t(
                    token,
                    r_plane[(yb + 4) * nw + xb..(yb + 4) * nw + xb + 8]
                        .try_into()
                        .unwrap()
                ));
                let r5 = san_v!(f32x8::load_t(
                    token,
                    r_plane[(yb + 5) * nw + xb..(yb + 5) * nw + xb + 8]
                        .try_into()
                        .unwrap()
                ));
                let r6 = san_v!(f32x8::load_t(
                    token,
                    r_plane[(yb + 6) * nw + xb..(yb + 6) * nw + xb + 8]
                        .try_into()
                        .unwrap()
                ));
                let r7 = san_v!(f32x8::load_t(
                    token,
                    r_plane[(yb + 7) * nw + xb..(yb + 7) * nw + xb + 8]
                        .try_into()
                        .unwrap()
                ));
                let st = (r0 + r1 + r2 + r3).to_array();
                let sq0 = st[0] + st[1] + st[2] + st[3];
                let sq1 = st[4] + st[5] + st[6] + st[7];
                let mu0 = sq0 * (1.0 / 16.0);
                let mu1 = sq1 * (1.0 / 16.0);
                let vmu_t = f32x8::from_array_t(token, [mu0, mu0, mu0, mu0, mu1, mu1, mu1, mu1]);
                let z0 = r0 - vmu_t;
                let z1 = r1 - vmu_t;
                let z2 = r2 - vmu_t;
                let z3 = r3 - vmu_t;
                let vt = (z0 * z0 + z1 * z1 + z2 * z2 + z3 * z3).to_array();
                let var0 = (vt[0] + vt[1] + vt[2] + vt[3]) * (1.0 / 16.0);
                let var1 = (vt[4] + vt[5] + vt[6] + vt[7]) * (1.0 / 16.0);

                let sb = (r4 + r5 + r6 + r7).to_array();
                let sq2 = sb[0] + sb[1] + sb[2] + sb[3];
                let sq3 = sb[4] + sb[5] + sb[6] + sb[7];
                let mu2 = sq2 * (1.0 / 16.0);
                let mu3 = sq3 * (1.0 / 16.0);
                let vmu_b = f32x8::from_array_t(token, [mu2, mu2, mu2, mu2, mu3, mu3, mu3, mu3]);
                let z4 = r4 - vmu_b;
                let z5 = r5 - vmu_b;
                let z6 = r6 - vmu_b;
                let z7 = r7 - vmu_b;
                let vb = (z4 * z4 + z5 * z5 + z6 * z6 + z7 * z7).to_array();
                let var2 = (vb[0] + vb[1] + vb[2] + vb[3]) * (1.0 / 16.0);
                let var3 = (vb[4] + vb[5] + vb[6] + vb[7]) * (1.0 / 16.0);

                let sig_min = var0.min(var1).min(var2.min(var3)).max(0.0).sqrt();
                let mu_r = ((sq0 + sq1 + sq2 + sq3) * (1.0 / 64.0)).max(MU_FLOOR);
                sig_min.max(TAU_C * mu_r).max(THETA_FLOOR)
            } else {
                tile_theta_8x8_border(r_plane, nw, nh, xb, yb)
            };
            dst.push(theta_r);
        }
    }
}

pub(crate) fn precompute_hi_l0_theta(
    r_plane: &[f32],
    nw: usize,
    nh: usize,
    dst: &mut alloc::vec::Vec<f32>,
) {
    if nw == 0 || nh == 0 || r_plane.is_empty() {
        return;
    }
    attuned!(
        precompute_hi_l0_theta_impl(r_plane, nw, nh, dst),
        [_v4(cfg(avx512)), _v3, _neon, _wasm128, _scalar]
    );
}

#[attune(_*_t, +v4(cfg(avx512)), define(f32x16))]
fn precompute_lo_r_stats_impl(
    token: Token,
    r_bh: &[f32],
    r_bv: &[f32],
    r_bd: &[f32],
    nw: usize,
    nh: usize,
    dst: &mut alloc::vec::Vec<[f32; 3]>,
) {
    let ntw = nw.div_ceil(4);
    let nth = nh.div_ceil(4);
    let full_ty = nh / 4;
    let full_tx = nw / 4;
    let v_zero = f32x16::zero_t(token);
    let v_sub = f32x16::splat_t(token, SUBNORMAL_FLUSH);
    let v_fmax = f32x16::splat_t(token, f32::MAX);
    let v_third = f32x16::splat_t(token, 1.0 / 3.0);

    macro_rules! load_tile16 {
        ($p:expr, $yb:expr, $xb:expr) => {{
            let r0 = &$p[$yb * nw + $xb..$yb * nw + $xb + 4];
            let r1 = &$p[($yb + 1) * nw + $xb..($yb + 1) * nw + $xb + 4];
            let r2 = &$p[($yb + 2) * nw + $xb..($yb + 2) * nw + $xb + 4];
            let r3 = &$p[($yb + 3) * nw + $xb..($yb + 3) * nw + $xb + 4];
            let x = f32x16::from_array_t(
                token,
                [
                    r0[0], r0[1], r0[2], r0[3], r1[0], r1[1], r1[2], r1[3], r2[0], r2[1], r2[2],
                    r2[3], r3[0], r3[1], r3[2], r3[3],
                ],
            );
            let ax = x.abs();
            f32x16::blend(ax.simd_ge(v_sub) & ax.simd_le(v_fmax), x, v_zero)
        }};
    }

    for ty in 0..nth {
        let yb = ty * 4;
        let interior_y = ty < full_ty;
        for tx in 0..ntw {
            let xb = tx * 4;
            let rs = if interior_y && tx < full_tx {
                let rh = load_tile16!(r_bh, yb, xb);
                let rv = load_tile16!(r_bv, yb, xb);
                let rd = load_tile16!(r_bd, yb, xb);
                let e = ((rh * rh + rv * rv + rd * rd) * v_third).sqrt();
                let mu = f32x16::splat_t(token, sum16_exact(e.to_array()) * (1.0 / 16.0));
                let d = e - mu;
                let d2 = d * d;
                let m2 = sum16_exact(d2.to_array());
                let m3 = sum16_exact((d2 * d).to_array());
                let m4 = sum16_exact((d2 * d2).to_array());
                let var = (m2 * (1.0 / 16.0)).max(0.0);
                let sig = var.sqrt();
                let v_stab = var + LO_EPS_V;
                let s_stab = v_stab.sqrt();
                let skew = ((m3 * (1.0 / 16.0)) / (s_stab * v_stab)).clamp(-4.0, 4.0);
                let kurt = ((m4 * (1.0 / 16.0)) / (v_stab * v_stab)).clamp(0.0, 12.0);
                [sig, skew, kurt]
            } else {
                let mut rv = [0.0f32; 16];
                let mut k = 0usize;
                for dy in 0..4 {
                    let row = (yb + dy).min(nh - 1) * nw;
                    for dx in 0..4 {
                        let idx = row + (xb + dx).min(nw - 1);
                        let (h, v, d) = (san(r_bh[idx]), san(r_bv[idx]), san(r_bd[idx]));
                        rv[k] = ((h * h + v * v + d * d) * (1.0 / 3.0)).sqrt();
                        k += 1;
                    }
                }
                tile_lo_moments_scalar(&rv)
            };
            dst.push(rs);
        }
    }
}

pub(crate) fn precompute_lo_r_stats(
    r_bh: &[f32],
    r_bv: &[f32],
    r_bd: &[f32],
    nw: usize,
    nh: usize,
    dst: &mut alloc::vec::Vec<[f32; 3]>,
) {
    if nw == 0 || nh == 0 || r_bh.is_empty() {
        return;
    }
    attuned!(
        precompute_lo_r_stats_impl(r_bh, r_bv, r_bd, nw, nh, dst),
        [_v4(cfg(avx512)), _v3, _neon, _wasm128, _scalar]
    );
}

/// Zero-halo streaming accumulator for `MadVis` (`24` features: `16` HI + `8` LO),
/// bit-exact between strip-streaming oneshot and warm prepared evaluation.
#[derive(Clone, Default)]
pub(crate) struct MadAcc {
    hi_sums: [[f64; 4]; 4],
    hi_cnt: [u64; 4],
    lo_sums: [[f64; 4]; 2],
    lo_cnt: [u64; 2],
}

impl MadAcc {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    /// Deterministic merge for strip-parallel reduction (`a.merge(b)`).
    pub(crate) fn merge(&mut self, other: &Self) {
        for lvl in 0..4 {
            for k in 0..4 {
                self.hi_sums[lvl][k] += other.hi_sums[lvl][k];
            }
            self.hi_cnt[lvl] += other.hi_cnt[lvl];
        }
        for lvl in 0..2 {
            for k in 0..4 {
                self.lo_sums[lvl][k] += other.lo_sums[lvl][k];
            }
            self.lo_cnt[lvl] += other.lo_cnt[lvl];
        }
    }

    /// Accumulate one `MAD-HI` level (`lvl in 0..4`).
    /// Pass `precomp_theta = Some(&theta_slice)` in warm mode or `None` in oneshot mode.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn push_hi_level(
        &mut self,
        lvl: usize,
        r_plane: &[f32],
        d_plane: &[f32],
        nw: usize,
        nh: usize,
        precomp_theta: Option<&[f32]>,
    ) {
        if lvl >= 4 || nw == 0 || nh == 0 || r_plane.is_empty() || d_plane.is_empty() {
            return;
        }
        let (s, cnt) = attuned!(
            push_hi_level_impl(lvl, r_plane, d_plane, nw, nh, precomp_theta),
            [_v4(cfg(avx512)), _v3, _neon, _wasm128, _scalar]
        );
        for k in 0..4 {
            self.hi_sums[lvl][k] += s[k];
        }
        self.hi_cnt[lvl] += cnt;
    }

    /// Accumulate one `MAD-LO` level (`lvl in 0..2`, corresponding to Haar `L1` and `L2`).
    /// Pass `precomp_r_stats = Some(&stats_slice)` in warm mode or `None` in oneshot mode.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn push_lo_level(
        &mut self,
        lvl: usize,
        r_bh: &[f32],
        r_bv: &[f32],
        r_bd: &[f32],
        d_bh: &[f32],
        d_bv: &[f32],
        d_bd: &[f32],
        nw: usize,
        nh: usize,
        precomp_r_stats: Option<&[[f32; 3]]>,
    ) {
        if lvl >= 2 || nw == 0 || nh == 0 || d_bh.is_empty() {
            return;
        }
        let (s, cnt) = attuned!(
            push_lo_level_impl(r_bh, r_bv, r_bd, d_bh, d_bv, d_bd, nw, nh, precomp_r_stats),
            [_v4(cfg(avx512)), _v3, _neon, _wasm128, _scalar]
        );
        for k in 0..4 {
            self.lo_sums[lvl][k] += s[k];
        }
        self.lo_cnt[lvl] += cnt;
    }

    pub(crate) fn finalize(&self, out24: &mut [f32; D_MAD]) {
        out24.fill(0.0);
        let safe = |v: f64| {
            if v.is_finite() && v > 0.0 {
                v as f32
            } else {
                0.0
            }
        };
        for lvl in 0..4 {
            let c = self.hi_cnt[lvl];
            if c == 0 {
                continue;
            }
            let inv = 1.0 / (c as f64);
            let s = self.hi_sums[lvl];
            let base = lvl * 4;
            out24[base] = safe((s[0] * inv).max(0.0).sqrt());
            out24[base + 1] = safe((s[1] * inv).max(0.0).powf(0.25));
            out24[base + 2] = safe((s[2] * inv).max(0.0).sqrt());
            out24[base + 3] = safe((s[3] * inv).max(0.0).powf(0.25));
        }
        for lvl in 0..2 {
            let c = self.lo_cnt[lvl];
            if c == 0 {
                continue;
            }
            let inv = 1.0 / (c as f64);
            let s = self.lo_sums[lvl];
            let base = 16 + lvl * 4;
            out24[base] = safe((s[0] * inv).max(0.0).sqrt());
            out24[base + 1] = safe((s[1] * inv).max(0.0).sqrt());
            out24[base + 2] = safe((s[2] * inv).max(0.0).sqrt());
            out24[base + 3] = safe((s[3] * inv).max(0.0).powf(0.25));
        }
    }
}

/// Bit flags for active zero-halo `16×16` MAD bands (`MadZhAcc`).
pub(crate) const MAD_ZH_HI_L0: u8 = 1 << 0;
pub(crate) const MAD_ZH_HI_L1: u8 = 1 << 1;
pub(crate) const MAD_ZH_HI_L2: u8 = 1 << 2;
pub(crate) const MAD_ZH_LO_L1: u8 = 1 << 3;
pub(crate) const MAD_ZH_LO_L2: u8 = 1 << 4;
/// Mask of bands that require `Block16MadPlanes` (`L1`/`L2` Haar subbands).
pub(crate) const MAD_ZH_NEEDS_PLANES: u8 =
    MAD_ZH_HI_L1 | MAD_ZH_HI_L2 | MAD_ZH_LO_L1 | MAD_ZH_LO_L2;

#[inline]
fn pack_subplane<const CAP: usize>(
    src: &[f32],
    stride: usize,
    bw: usize,
    bh: usize,
    dst: &mut [f32; CAP],
) -> usize {
    let mut k = 0usize;
    for y in 0..bh {
        let row = y * stride;
        dst[k..k + bw].copy_from_slice(&src[row..row + bw]);
        k += bw;
    }
    k
}

/// Zero-halo `16×16` per-block accumulator for `MadHi L0..L2` (`cols 210..222`) and
/// `MadLo L1..L2` (`cols 226..234`), matching full-frame [`MadAcc`] on all interior and
/// odd-dimension border blocks.
#[derive(Clone, Default)]
pub(crate) struct MadZhAcc {
    hi_sums: [[f64; 4]; 3],
    hi_cnt: [u64; 3],
    lo_sums: [[f64; 4]; 2],
    lo_cnt: [u64; 2],
}

impl MadZhAcc {
    #[inline]
    pub(crate) fn add_assign_masked(&mut self, other: &Self, mask: u8) {
        if mask == 0 {
            return;
        }
        for lvl in 0..3 {
            if (mask & (1 << lvl)) != 0 {
                for k in 0..4 {
                    self.hi_sums[lvl][k] += other.hi_sums[lvl][k];
                }
                self.hi_cnt[lvl] += other.hi_cnt[lvl];
            }
        }
        for lvl in 0..2 {
            if (mask & (1 << (3 + lvl))) != 0 {
                for k in 0..4 {
                    self.lo_sums[lvl][k] += other.lo_sums[lvl][k];
                }
                self.lo_cnt[lvl] += other.lo_cnt[lvl];
            }
        }
    }

    #[inline]
    fn push_hi(
        &mut self,
        lvl: usize,
        r: &[f32],
        d: &[f32],
        nw: usize,
        nh: usize,
        precomp_theta: Option<&[f32]>,
    ) {
        let (s, cnt) = attuned!(
            push_hi_level_impl(lvl, r, d, nw, nh, precomp_theta),
            [_v4(cfg(avx512)), _v3, _neon, _wasm128, _scalar]
        );
        for k in 0..4 {
            self.hi_sums[lvl][k] += s[k];
        }
        self.hi_cnt[lvl] += cnt;
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn push_lo(
        &mut self,
        lvl: usize,
        r_bh: &[f32],
        r_bv: &[f32],
        r_bd: &[f32],
        d_bh: &[f32],
        d_bv: &[f32],
        d_bd: &[f32],
        nw: usize,
        nh: usize,
    ) {
        let (s, cnt) = attuned!(
            push_lo_level_impl(r_bh, r_bv, r_bd, d_bh, d_bv, d_bd, nw, nh, None),
            [_v4(cfg(avx512)), _v3, _neon, _wasm128, _scalar]
        );
        for k in 0..4 {
            self.lo_sums[lvl][k] += s[k];
        }
        self.lo_cnt[lvl] += cnt;
    }

    /// Accumulate enabled zero-halo MAD bands for one `16×16` block with valid pixel extent
    /// `(bw, bh)` in `1..=16`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn push_block16(
        &mut self,
        ry0: &[f32; 256],
        dy0: &[f32; 256],
        mp: Option<&crate::c::v26::Block16MadPlanes>,
        bw: usize,
        bh: usize,
        mask: u8,
        l2_pair: bool,
        precomp_l0_theta: Option<&[f32]>,
    ) {
        if mask == 0 || bw == 0 || bh == 0 {
            return;
        }
        let interior = bw == 16 && bh == 16;
        if (mask & MAD_ZH_HI_L0) != 0 {
            if interior {
                self.push_hi(0, ry0, dy0, 16, 16, precomp_l0_theta);
            } else {
                let mut rb = [0.0f32; 256];
                let mut db = [0.0f32; 256];
                let n = pack_subplane(ry0, 16, bw, bh, &mut rb);
                pack_subplane(dy0, 16, bw, bh, &mut db);
                self.push_hi(0, &rb[..n], &db[..n], bw, bh, precomp_l0_theta);
            }
        }
        let Some(mp) = mp else {
            return;
        };
        if (mask & (MAD_ZH_HI_L1 | MAD_ZH_LO_L1)) != 0 {
            let bw1 = bw.div_ceil(2);
            let bh1 = bh.div_ceil(2);
            if interior {
                if (mask & MAD_ZH_HI_L1) != 0 {
                    self.push_hi(1, &mp.ry1_l, &mp.dy1_l, 8, 8, None);
                }
                if (mask & MAD_ZH_LO_L1) != 0 {
                    self.push_lo(
                        0, &mp.ry1_h, &mp.ry1_v, &mp.ry1_d, &mp.dy1_h, &mp.dy1_v, &mp.dy1_d, 8, 8,
                    );
                }
            } else {
                if (mask & MAD_ZH_HI_L1) != 0 {
                    let mut rb = [0.0f32; 64];
                    let mut db = [0.0f32; 64];
                    let n = pack_subplane(&mp.ry1_l, 8, bw1, bh1, &mut rb);
                    pack_subplane(&mp.dy1_l, 8, bw1, bh1, &mut db);
                    self.push_hi(1, &rb[..n], &db[..n], bw1, bh1, None);
                }
                if (mask & MAD_ZH_LO_L1) != 0 {
                    let mut rh = [0.0f32; 64];
                    let mut rv = [0.0f32; 64];
                    let mut rd = [0.0f32; 64];
                    let mut dh = [0.0f32; 64];
                    let mut dv = [0.0f32; 64];
                    let mut dd = [0.0f32; 64];
                    let n = pack_subplane(&mp.ry1_h, 8, bw1, bh1, &mut rh);
                    pack_subplane(&mp.ry1_v, 8, bw1, bh1, &mut rv);
                    pack_subplane(&mp.ry1_d, 8, bw1, bh1, &mut rd);
                    pack_subplane(&mp.dy1_h, 8, bw1, bh1, &mut dh);
                    pack_subplane(&mp.dy1_v, 8, bw1, bh1, &mut dv);
                    pack_subplane(&mp.dy1_d, 8, bw1, bh1, &mut dd);
                    self.push_lo(
                        0,
                        &rh[..n],
                        &rv[..n],
                        &rd[..n],
                        &dh[..n],
                        &dv[..n],
                        &dd[..n],
                        bw1,
                        bh1,
                    );
                }
            }
        }
        if (mask & (MAD_ZH_HI_L2 | MAD_ZH_LO_L2)) != 0 {
            let bw2 = bw.div_ceil(4);
            let bh2 = bh.div_ceil(4);
            let l2_simd = l2_pair && bw2 == 4 && bh2 == 4;
            if (mask & MAD_ZH_HI_L2) != 0 && l2_simd {
                // full frame evaluates this tile in the f32x8 pair branch: duplicate it and halve
                let (mut r2, mut d2) = ([0.0f32; 32], [0.0f32; 32]);
                for y in 0..4 {
                    for x in 0..8 {
                        r2[y * 8 + x] = mp.ry2_l[y * 4 + (x & 3)];
                        d2[y * 8 + x] = mp.dy2_l[y * 4 + (x & 3)];
                    }
                }
                let (s, _) = attuned!(
                    push_hi_level_impl(2, &r2, &d2, 8, 4, None),
                    [_v4(cfg(avx512)), _v3, _neon, _wasm128, _scalar]
                );
                for k in 0..4 {
                    self.hi_sums[2][k] += 0.5 * s[k];
                }
                self.hi_cnt[2] += 1;
            }
            if interior {
                if (mask & MAD_ZH_HI_L2) != 0 && !l2_simd {
                    self.push_hi(2, &mp.ry2_l, &mp.dy2_l, 4, 4, None);
                }
                if (mask & MAD_ZH_LO_L2) != 0 {
                    self.push_lo(
                        1, &mp.ry2_h, &mp.ry2_v, &mp.ry2_d, &mp.dy2_h, &mp.dy2_v, &mp.dy2_d, 4, 4,
                    );
                }
            } else {
                if (mask & MAD_ZH_HI_L2) != 0 && !l2_simd {
                    let mut rb = [0.0f32; 16];
                    let mut db = [0.0f32; 16];
                    let n = pack_subplane(&mp.ry2_l, 4, bw2, bh2, &mut rb);
                    pack_subplane(&mp.dy2_l, 4, bw2, bh2, &mut db);
                    self.push_hi(2, &rb[..n], &db[..n], bw2, bh2, None);
                }
                if (mask & MAD_ZH_LO_L2) != 0 {
                    let mut rh = [0.0f32; 16];
                    let mut rv = [0.0f32; 16];
                    let mut rd = [0.0f32; 16];
                    let mut dh = [0.0f32; 16];
                    let mut dv = [0.0f32; 16];
                    let mut dd = [0.0f32; 16];
                    let n = pack_subplane(&mp.ry2_h, 4, bw2, bh2, &mut rh);
                    pack_subplane(&mp.ry2_v, 4, bw2, bh2, &mut rv);
                    pack_subplane(&mp.ry2_d, 4, bw2, bh2, &mut rd);
                    pack_subplane(&mp.dy2_h, 4, bw2, bh2, &mut dh);
                    pack_subplane(&mp.dy2_v, 4, bw2, bh2, &mut dv);
                    pack_subplane(&mp.dy2_d, 4, bw2, bh2, &mut dd);
                    self.push_lo(
                        1,
                        &rh[..n],
                        &rv[..n],
                        &rd[..n],
                        &dh[..n],
                        &dv[..n],
                        &dd[..n],
                        bw2,
                        bh2,
                    );
                }
            }
        }
    }

    pub(crate) fn write_into_v26(&self, out: &mut [f32; crate::c::v26::D_CLEAN_V26], mask: u8) {
        if mask == 0 {
            return;
        }
        let safe = |v: f64| {
            if v.is_finite() && v > 0.0 {
                v as f32
            } else {
                0.0
            }
        };
        for lvl in 0..3 {
            if (mask & (1 << lvl)) == 0 {
                continue;
            }
            let c = self.hi_cnt[lvl];
            if c == 0 {
                continue;
            }
            let inv = 1.0 / (c as f64);
            let s = self.hi_sums[lvl];
            let base = 210 + lvl * 4;
            out[base] = safe((s[0] * inv).max(0.0).sqrt());
            out[base + 1] = safe((s[1] * inv).max(0.0).powf(0.25));
            out[base + 2] = safe((s[2] * inv).max(0.0).sqrt());
            out[base + 3] = safe((s[3] * inv).max(0.0).powf(0.25));
        }
        for lvl in 0..2 {
            if (mask & (1 << (3 + lvl))) == 0 {
                continue;
            }
            let c = self.lo_cnt[lvl];
            if c == 0 {
                continue;
            }
            let inv = 1.0 / (c as f64);
            let s = self.lo_sums[lvl];
            let base = 226 + lvl * 4;
            out[base] = safe((s[0] * inv).max(0.0).sqrt());
            out[base + 1] = safe((s[1] * inv).max(0.0).sqrt());
            out[base + 2] = safe((s[2] * inv).max(0.0).sqrt());
            out[base + 3] = safe((s[3] * inv).max(0.0).powf(0.25));
        }
    }
}
