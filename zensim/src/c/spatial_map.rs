//! Native orientation-coherent masked 1:1 spatial error density map for `CleanFeatureCore v2.2`
//! (`mean(map) == score`, strictly non-negative, zero on identical pixels).
//!
//! Designed directly to eliminate `fast_v9`'s low-`d` JXL Photo texture-masking inversion:
//! - **Zero unmasked Haar/pixel dump:** every scale (`L0` HF, `L1` `2×2`, `L2` `4×4`, `L3` `8×8`,
//!   `L4` `16×16`) is attenuated by symmetric orientation-coherent `4×4`-tile masking
//!   `g2 = max(g_ref, g_dist)` (`iso_map = 0.20 + 0.80 * min(H, V, 1.6*D) / (max(H, V, D) + 1e-6)` with physical gain floors `(0.18, 0.26)`), preserving
//!   sharp 1D edges AND orthogonal H+V text strokes / vector borders while properly masking 2D in-texture quantization noise.
//! - **Zero coarse box-splatting plateaus:** coarse `L3`/`L4` masked grids are smoothly bilinearly
//!   upsampled and combined with pixel-resolved `L0`/`L1` masked residuals so within-block peak
//!   contrast (`L16/L2`, crest `p95/p50`) stays sharp for `jxl-encoder` / `zenav1` RDO steering.

use alloc::vec::Vec;

use crate::c::block_accum::{tile_map_gains_simd, tile_scov_16_simd};
use crate::c::block_simd::Block16MapCoeffs;
#[cfg(feature = "training")]
use crate::c::color_space::CleanCoreColorSpace;
use crate::c::error::{ZensimCResult, check_pulse, try_vec_f32, try_vec_with_capacity};
use crate::c::features::{SCOV_COARSE_EPS, SCOV_LUMA_EPS};
#[cfg(feature = "training")]
use crate::c::input::ImageInput;
use crate::c::model::ZensimCModel;
use crate::c::pyramid::extract_4x4;
#[cfg(feature = "training")]
use crate::c::pyramid::extract_clean_core_v26_with_opt_map_in_color_space;
#[cfg(any(feature = "custom-models", feature = "training"))]
use crate::c::v26::D_CLEAN_V26;

/// Non-negative spatial-map band weights derived from a [`ZensimCModel`]'s small-signal
/// feature sensitivities (or explicit custom tuning).
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub struct ZensimCMapWeights {
    pub(crate) block: Block16MapCoeffs,
    pub(crate) w_l3_detail: f32,
    pub(crate) w_l3_low: f32,
    pub(crate) w_l3_scov: f32,
    pub(crate) w_l3_chroma: f32,
    pub(crate) w_l4_detail: f32,
    pub(crate) w_l4_low: f32,
    pub(crate) w_l4_chroma: f32,
    pub(crate) w_grad_l2: f32,
    /// Peak-contrast exponent (`1.0` = linear amplitude, `1.5..2.0` = sharper localized peaks).
    pub(crate) peak_gamma: f32,
}

impl Default for ZensimCMapWeights {
    fn default() -> Self {
        Self {
            block: Block16MapCoeffs::default(),
            w_l3_detail: 0.45,
            w_l3_low: 0.28,
            w_l3_scov: 0.14,
            w_l3_chroma: 0.50,
            w_l4_detail: 0.25,
            w_l4_low: 0.18,
            w_l4_chroma: 0.35,
            w_grad_l2: 0.30,
            peak_gamma: 1.0,
        }
    }
}

impl ZensimCMapWeights {
    #[must_use]
    pub(crate) const fn uses_coarse(&self) -> bool {
        self.w_l3_detail > 0.0
            || self.w_l3_low > 0.0
            || self.w_l3_scov > 0.0
            || self.w_l3_chroma > 0.0
            || self.w_l4_detail > 0.0
            || self.w_l4_low > 0.0
            || self.w_l4_chroma > 0.0
            || self.w_grad_l2 > 0.0
    }

    /// Zero out coarse `L2/L3/L4` map weights so spatial maps run strictly on local `16×16`
    /// block terms with zero coarse pyramid / bilinear upsampling overhead.
    #[must_use]
    pub const fn without_coarse(mut self) -> Self {
        self.w_l3_detail = 0.0;
        self.w_l3_low = 0.0;
        self.w_l3_scov = 0.0;
        self.w_l3_chroma = 0.0;
        self.w_l4_detail = 0.0;
        self.w_l4_low = 0.0;
        self.w_l4_chroma = 0.0;
        self.w_grad_l2 = 0.0;
        self
    }

    /// Derive masked spatial-map weights directly from a [`ZensimCModel`]'s non-negative
    /// feature sensitivities.
    #[must_use]
    pub fn from_model(model: &ZensimCModel) -> Self {
        let eff = model.effective_linear_weights();
        let sum_range = |lo: usize, hi: usize| -> f32 { eff[lo..hi].iter().copied().sum::<f32>() };

        // Group sensitivities across CleanCore_120 bands (all strictly >= 0).
        // Notice we intentionally keep L0/Unm pixel contribution strictly masked (w_l0_hf),
        // never allowing unmasked texture energy to dominate masked CoRef/CoSym/Scov!
        let s_l1_cr =
            sum_range(7, 15) + eff[120] + eff[121] + eff[126] + eff[127] + sum_range(144, 149);
        let s_l2_cr = sum_range(15, 23)
            + eff[122]
            + eff[123]
            + eff[128]
            + eff[129]
            + sum_range(149, 152)
            + eff[162];
        let s_l1_sc = sum_range(23, 32) + eff[39] + eff[41] + eff[43] + eff[44];
        let s_l2_sc = sum_range(32, 39) + eff[40] + eff[42] + eff[45] + eff[46];
        let s_ch_fine =
            sum_range(49, 59) + eff[61] + eff[62] + eff[130] + sum_range(137, 140) + eff[163];
        let s_l3_cr = sum_range(66, 75)
            + sum_range(84, 93)
            + eff[108]
            + eff[110]
            + eff[124]
            + eff[125]
            + eff[131]
            + eff[132]
            + eff[152]
            + eff[154];
        let s_l4_cr = sum_range(75, 84)
            + sum_range(93, 101)
            + eff[109]
            + sum_range(111, 114)
            + eff[134]
            + eff[135]
            + eff[153]
            + eff[155];
        let s_grad = sum_range(101, 108) + sum_range(156, 162);
        let s_ch_coarse = sum_range(114, 120) + eff[133] + eff[136] + sum_range(140, 144);

        let tot = (s_l1_cr
            + s_l2_cr
            + s_l1_sc
            + s_l2_sc
            + s_ch_fine
            + s_l3_cr
            + s_l4_cr
            + s_grad
            + s_ch_coarse)
            .max(1e-6);
        let norm = |v: f32, floor: f32| -> f32 { (v / tot) * 4.0 + floor };

        let l1_base = norm(s_l1_cr, 0.35);
        let l2_base = norm(s_l2_cr, 0.25);
        let ch_f = norm(s_ch_fine, 0.30);
        // Gentle relative + Wave-5 additive coarse floors so zero-coarse models never collapse L3/L4
        // while preserving CleanCore v2.5 fine/coarse weight balance for AV1/JXL RDO.
        let l3_base = if model.is_patch16() {
            0.0
        } else {
            let s_l3_eff = s_l3_cr.max(0.08 * tot);
            norm(s_l3_eff, 0.15)
        };
        let l4_base = if model.is_patch16() {
            0.0
        } else {
            let s_l4_eff = s_l4_cr.max(0.04 * tot);
            norm(s_l4_eff, 0.08)
        };
        let ch_c = if model.is_patch16() {
            0.0
        } else {
            let s_ch_c_eff = s_ch_coarse.max(0.05 * tot);
            norm(s_ch_c_eff, 0.15)
        };
        let grad_w = if model.is_patch16() {
            0.0
        } else {
            norm(s_grad, 0.10)
        };

        Self {
            block: Block16MapCoeffs {
                w_l0_hf: 0.40 * l1_base,
                w_l1_detail: 1.00 * l1_base,
                w_l1_low: 0.50 * l1_base,
                w_l1_scov: 0.25 * norm(s_l1_sc, 0.15),
                w_l1_chroma: 0.85 * ch_f,
                w_l2_detail: 0.80 * l2_base,
                w_l2_low: 0.42 * l2_base,
                w_l2_scov: 0.20 * norm(s_l2_sc, 0.10),
                w_l2_chroma: 0.65 * ch_f,
                gd_floor: 0.18,
                gl_floor: 0.26,
            },
            w_l3_detail: 0.65 * l3_base,
            w_l3_low: 0.35 * l3_base,
            w_l3_scov: 0.18 * l3_base,
            w_l3_chroma: 0.60 * ch_c,
            w_l4_detail: 0.40 * l4_base,
            w_l4_low: 0.25 * l4_base,
            w_l4_chroma: 0.45 * ch_c,
            w_grad_l2: 0.30 * grad_w,
            peak_gamma: 1.0,
        }
    }

    /// Adjust the peak-contrast exponent (`0.5`..=`3.0`). Non-finite values are ignored.
    #[must_use]
    pub fn with_peak_gamma(mut self, gamma: f32) -> Self {
        if gamma.is_finite() {
            self.peak_gamma = gamma.clamp(0.5, 3.0);
        }
        self
    }

    /// Active peak-contrast exponent (`0.5`..=`3.0`).
    #[must_use]
    pub const fn peak_gamma(&self) -> f32 {
        self.peak_gamma
    }

    /// Set physical contrast-masking gain floors `(gd_floor, gl_floor)` in `[0.0, 1.0]`.
    /// Non-finite values are ignored.
    #[must_use]
    pub fn with_mask_floors(mut self, gd_floor: f32, gl_floor: f32) -> Self {
        if gd_floor.is_finite() {
            self.block.gd_floor = gd_floor.clamp(0.0, 1.0);
        }
        if gl_floor.is_finite() {
            self.block.gl_floor = gl_floor.clamp(0.0, 1.0);
        }
        self
    }

    /// Stable 64-bit FNV-1a fingerprint over all spatial-map weights, floors, and `peak_gamma`.
    #[cfg(feature = "zenpsy")]
    #[must_use]
    pub(crate) fn content_fingerprint(&self) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        let vals = [
            self.block.w_l0_hf,
            self.block.w_l1_detail,
            self.block.w_l1_low,
            self.block.w_l1_scov,
            self.block.w_l1_chroma,
            self.block.w_l2_detail,
            self.block.w_l2_low,
            self.block.w_l2_scov,
            self.block.w_l2_chroma,
            self.block.gd_floor,
            self.block.gl_floor,
            self.w_l3_detail,
            self.w_l3_low,
            self.w_l3_scov,
            self.w_l3_chroma,
            self.w_l4_detail,
            self.w_l4_low,
            self.w_l4_chroma,
            self.w_grad_l2,
            self.peak_gamma,
        ];
        for v in vals {
            let bits = if v == 0.0 { 0u32 } else { v.to_bits() };
            h = (h ^ u64::from(bits)).wrapping_mul(0x0000_0100_0000_01b3);
        }
        h
    }
}

/// Build an orientation-coherent masked coarse error energy grid at level `L3` or `L4` (`w × h`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_coarse_masked_grid(
    r_l: &[f32],
    r_h: &[f32],
    r_v: &[f32],
    r_d: &[f32],
    d_l: &[f32],
    d_h: &[f32],
    d_v: &[f32],
    d_d: &[f32],
    ra_l: &[f32],
    da_l: &[f32],
    rb_l: &[f32],
    db_l: &[f32],
    w: usize,
    h: usize,
    w_det: f32,
    w_low: f32,
    w_scov: f32,
    w_ch: f32,
    gd_floor: f32,
    gl_floor: f32,
    pulse: Option<&dyn how_far::Pulse>,
) -> ZensimCResult<Vec<f32>> {
    let n = w * h;
    if n == 0 || (w_det <= 0.0 && w_low <= 0.0 && w_scov <= 0.0 && w_ch <= 0.0) {
        return Ok(Vec::new());
    }
    let mut grid = try_vec_f32(n, "CleanCore coarse map grid")?;
    let ntw = w.div_ceil(4);
    let nth = h.div_ceil(4);
    for ty in 0..nth {
        check_pulse(pulse)?;
        let y0 = ty * 4;
        for tx in 0..ntw {
            let x0 = tx * 4;
            let rl = extract_4x4(r_l, w, h, x0, y0);
            let rh = extract_4x4(r_h, w, h, x0, y0);
            let rv = extract_4x4(r_v, w, h, x0, y0);
            let rd = extract_4x4(r_d, w, h, x0, y0);
            let dl = extract_4x4(d_l, w, h, x0, y0);
            let dh = extract_4x4(d_h, w, h, x0, y0);
            let dv = extract_4x4(d_v, w, h, x0, y0);
            let dd = extract_4x4(d_d, w, h, x0, y0);

            let (rgd, rgl, _) = tile_map_gains_simd(&rh, &rv, &rd, &rl, gd_floor, gl_floor);
            let (dgd, dgl, _) = tile_map_gains_simd(&dh, &dv, &dd, &dl, gd_floor, gl_floor);
            let gd = rgd.max(dgd);
            let gl = rgl.max(dgl);
            let gd2 = gd * gd;
            let gl2 = gl * gl;

            let sc_val = if w_scov > 0.0 {
                let (cl, _) = tile_scov_16_simd(&rl, &dl, SCOV_COARSE_EPS);
                let (ch, _) = tile_scov_16_simd(&rh, &dh, SCOV_LUMA_EPS);
                let (cv, _) = tile_scov_16_simd(&rv, &dv, SCOV_LUMA_EPS);
                let (cd, _) = tile_scov_16_simd(&rd, &dd, SCOV_LUMA_EPS);
                ((ch + cv + cd) * (1.0 / 3.0) * gd) + (cl * gl * 0.5)
            } else {
                0.0
            };

            let mut tile_e2 = 0.0f32;
            let mut local_e2 = [0.0f32; 16];
            for ly in 0..4 {
                let yy = y0 + ly;
                if yy >= h {
                    break;
                }
                let row = yy * w;
                for lx in 0..4 {
                    let xx = x0 + lx;
                    if xx >= w {
                        break;
                    }
                    let idx = row + xx;
                    let eh = r_h[idx] - d_h[idx];
                    let ev = r_v[idx] - d_v[idx];
                    let ed = r_d[idx] - d_d[idx];
                    let el = r_l[idx] - d_l[idx];
                    let ea = ra_l[idx] - da_l[idx];
                    let eb = rb_l[idx] - db_l[idx];
                    let e_det2 = (0.5 * (eh * eh + ev * ev) + 0.5 * ed * ed) * gd2;
                    let e_low2 = (el * el) * gl2;
                    let e_ch2 = (ea * ea + eb * eb) * gl2;
                    local_e2[ly * 4 + lx] = e_det2 + e_low2;
                    tile_e2 += e_det2 + e_low2;
                    grid[idx] = w_det * e_det2 + w_low * e_low2 + w_ch * e_ch2;
                }
            }
            if sc_val > 0.0 && tile_e2 > 1e-18 {
                let sc_scale = (w_scov * sc_val * sc_val) / tile_e2;
                for ly in 0..4 {
                    let yy = y0 + ly;
                    if yy >= h {
                        break;
                    }
                    let row = yy * w;
                    for lx in 0..4 {
                        let xx = x0 + lx;
                        if xx >= w {
                            break;
                        }
                        grid[row + xx] += local_e2[ly * 4 + lx] * sc_scale;
                    }
                }
            }
        }
    }
    Ok(grid)
}

/// Build an orientation-coherent masked L2 Scharr gradient error grid (`w_l2 × h_l2`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_l2_grad_masked_grid(
    r_y: &[f32],
    d_y: &[f32],
    w: usize,
    h: usize,
    w_grad: f32,
    gd_floor: f32,
    pulse: Option<&dyn how_far::Pulse>,
) -> ZensimCResult<Vec<f32>> {
    let n = w * h;
    if w_grad <= 0.0 || w < 3 || h < 3 {
        return Ok(Vec::new());
    }
    let mut grid = try_vec_f32(n, "CleanCore L2 grad map grid")?;
    const SCHARR_NORM: f32 = 1.0 / 16.0;
    const T_GRAD: f32 = 0.0008;
    for y in 0..h {
        if y & 15 == 0 {
            check_pulse(pulse)?;
        }
        let ym = y.saturating_sub(1) * w;
        let r0 = y * w;
        let yp = (y + 1).min(h - 1) * w;
        for x in 0..w {
            let xm = x.saturating_sub(1);
            let xp = (x + 1).min(w - 1);
            let r_gx = (3.0 * (r_y[ym + xp] - r_y[ym + xm])
                + 10.0 * (r_y[r0 + xp] - r_y[r0 + xm])
                + 3.0 * (r_y[yp + xp] - r_y[yp + xm]))
                * SCHARR_NORM;
            let r_gy = (3.0 * (r_y[yp + xm] - r_y[ym + xm])
                + 10.0 * (r_y[yp + x] - r_y[ym + x])
                + 3.0 * (r_y[yp + xp] - r_y[ym + xp]))
                * SCHARR_NORM;
            let d_gx = (3.0 * (d_y[ym + xp] - d_y[ym + xm])
                + 10.0 * (d_y[r0 + xp] - d_y[r0 + xm])
                + 3.0 * (d_y[yp + xp] - d_y[yp + xm]))
                * SCHARR_NORM;
            let d_gy = (3.0 * (d_y[yp + xm] - d_y[ym + xm])
                + 10.0 * (d_y[yp + x] - d_y[ym + x])
                + 3.0 * (d_y[yp + xp] - d_y[ym + xp]))
                * SCHARR_NORM;
            let r2 = r_gx * r_gx + r_gy * r_gy;
            let d2 = d_gx * d_gx + d_gy * d_gy;
            let gm_r = r2.sqrt();
            let gm_d = d2.sqrt();
            let egm = (gm_r - gm_d) * (gm_r - gm_d) / (r2 + d2 + T_GRAD);
            let dx = r_gx - d_gx;
            let dy = r_gy - d_gy;
            let edir = ((0.5 * (dx * dx + dy * dy)) / (r2 + d2 + T_GRAD)).min(1.0);
            // Smooth Weber masking on gradient magnitude so busy textures don't explode
            let g_mask = (1.0 / (1.0 + gm_r.min(gm_d) / 0.08)).max(gd_floor);
            grid[r0 + x] = w_grad * g_mask * g_mask * (egm + 0.5 * edir) * 0.01;
        }
    }
    Ok(grid)
}

/// Bilinearly upsample a coarse energy grid (`gw × gh`, pixel spacing `scale = 1 << shift`)
/// into `fine_amp` (`w × h`, storing squared-energy addition before `sqrt` or amplitude blend),
/// avoiding flat box-splatting plateaus.
#[allow(clippy::too_many_arguments)]
pub(crate) fn add_bilinear_coarse_energy(
    coarse: &[f32],
    gw: usize,
    gh: usize,
    scale: usize,
    dst_amp: &mut [f32],
    w: usize,
    h: usize,
    pulse: Option<&dyn how_far::Pulse>,
) -> ZensimCResult<()> {
    if coarse.is_empty() || gw == 0 || gh == 0 || w == 0 || h == 0 {
        return Ok(());
    }
    let inv_s = 1.0 / (scale as f32);
    let max_gx = (gw - 1) as f32;
    let max_gy = (gh - 1) as f32;
    // Hoist horizontal bilinear lookup once per call (bit-exact with inner loop).
    let mut x_lut = try_vec_with_capacity::<(usize, usize, f32, f32)>(w, "coarse x_lut")?;
    for x in 0..w {
        let fx = ((x as f32 + 0.5) * inv_s - 0.5).clamp(0.0, max_gx);
        let x0 = (fx.floor() as usize).min(gw - 1);
        let x1 = (x0 + 1).min(gw - 1);
        let wx1 = fx - (x0 as f32);
        let wx0 = 1.0 - wx1;
        x_lut.push((x0, x1, wx0, wx1));
    }
    for y in 0..h {
        if y & 15 == 0 {
            check_pulse(pulse)?;
        }
        let fy = ((y as f32 + 0.5) * inv_s - 0.5).clamp(0.0, max_gy);
        let y0 = (fy.floor() as usize).min(gh - 1);
        let y1 = (y0 + 1).min(gh - 1);
        let wy1 = fy - (y0 as f32);
        let wy0 = 1.0 - wy1;
        let c0 = &coarse[y0 * gw..y0 * gw + gw];
        let c1 = &coarse[y1 * gw..y1 * gw + gw];
        let dst = &mut dst_amp[y * w..y * w + w];
        for (d, &(x0, x1, wx0, wx1)) in dst.iter_mut().zip(x_lut.iter()) {
            let v = wy0 * (wx0 * c0[x0] + wx1 * c0[x1]) + wy1 * (wx0 * c1[x0] + wx1 * c1[x1]);
            if v > 0.0 {
                *d += v;
            }
        }
    }
    Ok(())
}

/// Apply peak-contrast shaping (`v^peak_gamma`) and exact conservation normalization so
/// `mean(map) == target_score` (and identically `0.0` when `target_score <= 0.0`).
pub(crate) fn finalize_spatial_map(
    map: &mut [f32],
    target_score: f64,
    peak_gamma: f32,
    pulse: Option<&dyn how_far::Pulse>,
) -> ZensimCResult<()> {
    if map.is_empty() {
        return Ok(());
    }
    if !target_score.is_finite() || target_score <= 0.0 {
        map.fill(0.0);
        return Ok(());
    }
    let mut sum = 0.0f64;
    if (peak_gamma - 2.0).abs() < 1e-4 {
        for chunk in map.chunks_mut(65536) {
            check_pulse(pulse)?;
            for v in chunk {
                let x = v.max(0.0);
                *v = x;
                sum += x as f64;
            }
        }
    } else if (peak_gamma - 1.0).abs() < 1e-4 {
        for chunk in map.chunks_mut(65536) {
            check_pulse(pulse)?;
            for v in chunk {
                let x = v.max(0.0).sqrt();
                *v = x;
                sum += x as f64;
            }
        }
    } else {
        let exp = 0.5 * peak_gamma;
        for chunk in map.chunks_mut(65536) {
            check_pulse(pulse)?;
            for v in chunk {
                let x = v.max(0.0);
                let shaped = if x > 0.0 { x.powf(exp) } else { 0.0 };
                *v = shaped;
                sum += shaped as f64;
            }
        }
    }
    if sum <= 1e-30 || !sum.is_finite() || !target_score.is_finite() || target_score <= 0.0 {
        map.fill(0.0);
        return Ok(());
    }
    let mean = sum / (map.len() as f64);
    let scale = target_score / mean;
    if !scale.is_finite() || scale <= 0.0 {
        map.fill(0.0);
        return Ok(());
    }
    for chunk in map.chunks_mut(65536) {
        check_pulse(pulse)?;
        for v in chunk {
            let out = ((*v as f64) * scale) as f32;
            *v = if out.is_finite() { out } else { 0.0 };
        }
    }
    Ok(())
}

/// Compute `D_CLEAN_V26 = 234` features, scalar score, AND native orientation-coherent masked 1:1
/// spatial error density map (`mean(map) == score`) in one fused pass.
#[cfg(feature = "training")]
pub fn extract_clean_core_with_map(
    r: ImageInput<'_>,
    d: ImageInput<'_>,
    model: &ZensimCModel,
    max_threads: usize,
) -> ZensimCResult<([f32; D_CLEAN_V26], f64, Vec<f32>)> {
    extract_clean_core_with_map_in_color_space(
        r,
        d,
        model.color_space_internal(),
        model,
        max_threads,
    )
}

/// Compute `D_CLEAN_V26 = 234` features, scalar score, AND native orientation-coherent masked 1:1
/// spatial error density map (`mean(map) == score`) in the requested [`CleanCoreColorSpace`].
#[doc(hidden)]
#[cfg(feature = "training")]
pub fn extract_clean_core_with_map_in_color_space(
    r: ImageInput<'_>,
    d: ImageInput<'_>,
    color_space: CleanCoreColorSpace,
    model: &ZensimCModel,
    max_threads: usize,
) -> ZensimCResult<([f32; D_CLEAN_V26], f64, Vec<f32>)> {
    let mw = ZensimCMapWeights::from_model(model);
    let (feats26, _ctx, score, map) = extract_clean_core_v26_with_opt_map_in_color_space(
        r,
        d,
        color_space,
        model,
        Some(mw),
        max_threads,
        None,
    )?;
    Ok((feats26, score, map))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(feature = "custom-models")]
    #[test]
    fn from_model_enforces_coarse_l3_l4_and_chroma_floors() {
        use alloc::format;
        use alloc::string::String;
        // Synthetic whole-frame D=234 model (non-Patch16 via L2 Scharr col 101) with ZERO
        // weight on all coarse L3/L4/chroma features
        let mut w = vec![0.0f64; D_CLEAN_V26];
        w[7] = 1.0; // fine L1 CoRef
        w[101] = 1.0; // L2 Scharr (whole-frame, non-zero-halo)
        let w_json: Vec<String> = w.iter().map(|v| format!("{v}")).collect();
        let p90_json = vec!["0.05"; D_CLEAN_V26].join(",");
        let p99_json = vec!["0.20"; D_CLEAN_V26].join(",");
        let json = format!(
            r#"{{
              "schema": "riqa.clean_core_model.v3",
              "name": "ZeroCoarseTest",
              "color_space": "drw_a05_okrat25",
              "l2_kernel": "haar_2x2",
              "feature_dim": {D_CLEAN_V26},
              "scale_kind": "jnd",
              "transform": {{ "kind": "t1_weber_p99", "p90": [{p90_json}], "p99": [{p99_json}] }},
              "n_heads": 1,
              "w": [[{w}]],
              "tau": 1.0,
              "alpha_f1": 0.0,
              "link": {{ "kind": "identity", "scale": 1.0 }}
            }}"#,
            w = w_json.join(","),
        );
        let model = ZensimCModel::from_json_str(&json).expect("parse synthetic zero-coarse");
        let mw = ZensimCMapWeights::from_model(&model);
        assert!(
            mw.w_l3_detail >= 0.28,
            "w_l3_detail floor broken: {}",
            mw.w_l3_detail
        );
        assert!(
            mw.w_l4_detail >= 0.08,
            "w_l4_detail floor broken: {}",
            mw.w_l4_detail
        );
        assert!(
            mw.w_l3_chroma >= 0.18,
            "w_l3_chroma floor broken: {}",
            mw.w_l3_chroma
        );
        assert!((mw.peak_gamma - 1.0).abs() < 1e-6);
    }

    #[cfg(feature = "zenpsy")]
    #[test]
    fn color_space_wired_into_v26_map_and_warm_reference() {
        use super::CleanCoreColorSpace;
        use crate::c::input::{ColorKind, ImageInput};
        use crate::c::metric::ZensimC;
        use zenpsy_api::zenpixels::{PixelFormat, PixelView};
        use zenpsy_api::{EvalOpts, FrameView, Metric, PrepareReference, WarmReference};

        let (w, h) = (40usize, 36usize);
        let mut r_rgb = vec![0u8; w * h * 3];
        let mut d_rgb = vec![0u8; w * h * 3];
        for y in 0..h {
            for x in 0..w {
                let i = (y * w + x) * 3;
                let rv = ((x * 7 + y * 5) % 256) as u8;
                let gv = ((x * 3 + y * 11 + 60) % 256) as u8;
                let bv = ((x * 13 + y * 2 + 110) % 256) as u8;
                r_rgb[i] = rv;
                r_rgb[i + 1] = gv;
                r_rgb[i + 2] = bv;
                d_rgb[i] = rv.saturating_add(((x + y) % 13) as u8);
                d_rgb[i + 1] = gv.saturating_sub(((x * 2 + y) % 9) as u8);
                d_rgb[i + 2] = bv.saturating_add(((x + y * 3) % 15) as u8);
            }
        }
        let r_pv =
            PixelView::new(&r_rgb, w as u32, h as u32, w * 3, PixelFormat::RGB8_SRGB).unwrap();
        let d_pv =
            PixelView::new(&d_rgb, w as u32, h as u32, w * 3, PixelFormat::RGB8_SRGB).unwrap();
        let r_fv = FrameView::from(r_pv);
        let d_fv = FrameView::from(d_pv);
        let ri = ImageInput::U8 {
            rgb: &r_rgb,
            w,
            h,
            color: ColorKind::SrgbU8,
        };
        let di = ImageInput::U8 {
            rgb: &d_rgb,
            w,
            h,
            color: ColorKind::SrgbU8,
        };

        let cs = CleanCoreColorSpace::DrwCoA05OkRat25;
        let mut m = ZensimC::quality_v1()
            .with_color_space(cs)
            .with_max_threads(1);
        let ev_one = m
            .evaluate(&r_fv, &d_fv, EvalOpts::new().with_native_map())
            .unwrap();
        let mut prep = m.warm_reference(&r_fv, EvalOpts::new()).unwrap();
        let ev_warm = prep
            .evaluate(&d_fv, EvalOpts::new().with_native_map())
            .unwrap();
        let (_, fn_sc, fn_map) =
            extract_clean_core_with_map_in_color_space(ri, di, cs, m.model(), 1).unwrap();

        let s1 = ev_one.score().unwrap();
        let s2 = ev_warm.score().unwrap();
        assert!((s1 - s2).abs() < 1e-12, "{cs:?}: oneshot {s1} != warm {s2}");
        assert!(
            (s1 - fn_sc).abs() < 1e-12,
            "{cs:?}: fn {fn_sc} != warm {s2}"
        );
        let m1 = ev_one.diffmap().unwrap();
        let m2 = ev_warm.diffmap().unwrap();
        assert_eq!(m1, m2, "{cs:?}: oneshot map != warm map");
        assert_eq!(m1, fn_map.as_slice(), "{cs:?}: fn map != warm map");
        let map_mean = m1.iter().map(|&v| f64::from(v)).sum::<f64>() / (m1.len() as f64);
        assert!(
            (map_mean - s1).abs() < 1e-4,
            "{cs:?}: map mean {map_mean} != score {s1}"
        );

        // Zero at identity
        let ev_id = prep
            .evaluate(&r_fv, EvalOpts::new().with_native_map())
            .unwrap();
        assert_eq!(ev_id.score().unwrap(), 0.0);
        assert!(ev_id.diffmap().unwrap().iter().all(|&v| v == 0.0));
    }

    #[test]
    fn finalize_spatial_map_never_emits_f32_infinity() {
        // One huge peak pixel among many tiny pixels whose scaled f64 exceeds f32::MAX
        let mut map = vec![0.0f32; 4096];
        map[0] = 1.0;
        map[1] = 1e-35;
        // peak_gamma=2.0 -> sum ~= 1.0, mean ~= 1/4096, scale ~= target * 4096.
        // Pick target_score = 1e38 so map[0] * scale ~= 4.096e41 > f32::MAX (finite in f64!).
        finalize_spatial_map(&mut map, 1e38, 2.0, None).unwrap();
        assert!(
            map.iter().all(|v| v.is_finite()),
            "finalize_spatial_map emitted non-finite f32"
        );
    }
}
