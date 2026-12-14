//! Parallel multi-scale metric computation with band-based strip processing.
//!
//! Phase 1: Convert sRGB→XYB for the entire image (parallel over row chunks).
//! Phase 2: Process each pyramid scale with parallel band processing.
//!   Strip-based H-blur → fused V-blur+features (parallel bands via rayon).

use crate::blur::{
    box_blur_1pass_into, downscale_2x_inplace, fused_blur_h_mu, pyramid_plane_stride,
};
use crate::color::{
    apply_sdr_gamut_mapping, composite_linear_f32_rgba, composite_srgb8_bgra_to_linear,
    composite_srgb8_rgba_to_linear, composite_srgb16_rgba_to_linear,
    linear_to_positive_xyb_planar_into,
};
use crate::det_math::DetRoots;
use crate::diffmap::PixelFeatureWeights;
use crate::fused::{fused_vblur_features_edge, fused_vblur_features_ssim};
use crate::metric::{FEATURES_PER_CHANNEL_BASIC, ScaleStats, ZensimConfig, combine_scores};
use crate::pool::ScaleBuffers;
use crate::progress::Stages;
use crate::simd_ops::{
    abs_diff_sum, edge_diff_channel_extended, mul_into, sq_diff_sum, sq_sum_into,
    ssim_channel_extended,
};
use crate::source::{AlphaMode, ColorPrimaries, ImageSource, PixelFormat};
use archmage::autoversion;
use how_far::ProgressExt;
#[cfg(feature = "threads")]
use rayon::prelude::*;
#[cfg(all(feature = "threads", not(target_arch = "wasm32")))]
use std::sync::{Mutex, PoisonError};

/// Inner strip height: rows of useful output per strip (must be even for 2x downscale).
///
/// Each strip's H-blur covers `STRIP_INNER + 2 * overlap` rows; the overlap
/// rows get re-H-blurred at the next strip boundary. Larger values reduce
/// that duplicate work; smaller values keep the H-blur plane allocation in
/// L2.
///
/// At 1080p with the default `blur_radius = 5, blur_passes = 1` (overlap=5):
///   16 → 67 strips × 26 rows ≈ 63% overlap waste, 800 KB plane footprint
///   32 → 34 strips × 42 rows ≈ 30% overlap waste, 1.3 MB footprint
///   64 → 17 strips × 74 rows ≈ 16% overlap waste, 2.3 MB footprint
///
/// Zen 4 has 1 MB L2 per core. At 32 the working set sits right at the L2
/// boundary, with mild spill into L3 — the duplicate-H-blur saving wins.
/// At 64 the spill is significant on 1080p multithreaded (16 cores all
/// hammering shared L3) and regresses; 32 is the safer default.
///
/// Empirical (1080p, fastest run on a busy host):
///   16 → 15.01 ms MT  (baseline)
///   32 → 14.66 ms MT  (-2.3%, also wins single-thread at every size)
///   64 → 18.80 ms MT  (+25%, regresses on 1080p MT due to L2 spill)
const STRIP_INNER: usize = 32;

/// Run two closures in parallel (rayon) or sequentially, depending on `parallel`.
#[inline]
fn maybe_join<A, B, RA, RB>(parallel: bool, a: A, b: B) -> (RA, RB)
where
    A: FnOnce() -> RA + Send,
    B: FnOnce() -> RB + Send,
    RA: Send,
    RB: Send,
{
    #[cfg(feature = "threads")]
    if parallel {
        return rayon::join(a, b);
    }
    let _ = parallel;
    let ra = a();
    let rb = b();
    (ra, rb)
}

/// Downscale 3 planes in-place, parallel or sequential.
pub(crate) fn downscale_3_planes(
    planes: &mut [Vec<f32>; 3],
    w: usize,
    h: usize,
    parallel: bool,
    revision: crate::feature_defs::FormulaRevision,
) -> (usize, usize) {
    let [ref mut p0, ref mut p1, ref mut p2] = *planes;
    let (nw_nh, _) = maybe_join(
        parallel,
        || downscale_2x_inplace(p0, w, h, revision),
        || {
            maybe_join(
                parallel,
                || downscale_2x_inplace(p1, w, h, revision),
                || downscale_2x_inplace(p2, w, h, revision),
            )
        },
    );
    nw_nh
}

/// Build a cached pyramid level out of place, keeping channels independent.
fn downscale_reference_planes(
    src: &[Vec<f32>; 3],
    prev_w: usize,
    dst: &mut [Vec<f32>; 3],
    new_w: usize,
    new_h: usize,
    parallel: bool,
) {
    let [d0, d1, d2] = dst;
    maybe_join(
        parallel,
        || crate::blur::downscale_2x_into(&src[0], prev_w, d0, new_w, new_h),
        || {
            maybe_join(
                parallel,
                || crate::blur::downscale_2x_into(&src[1], prev_w, d1, new_w, new_h),
                || crate::blur::downscale_2x_into(&src[2], prev_w, d2, new_w, new_h),
            )
        },
    );
}

/// Downscale 6 planes (src + dst) in-place, parallel or sequential.
fn downscale_6_planes(
    src: &mut [Vec<f32>; 3],
    dst: &mut [Vec<f32>; 3],
    w: usize,
    h: usize,
    parallel: bool,
    revision: crate::feature_defs::FormulaRevision,
) -> (usize, usize) {
    let (nw_nh, _) = maybe_join(
        parallel,
        || downscale_3_planes(src, w, h, parallel, revision),
        || downscale_3_planes(dst, w, h, parallel, revision),
    );
    nw_nh
}

/// Weighted add: `dst[i] += src[i] * weight`. Auto-vectorized across architectures.
#[autoversion]
fn weighted_add(dst: &mut [f32], src: &[f32], weight: f32) {
    let n = dst.len().min(src.len());
    for i in 0..n {
        dst[i] += src[i] * weight;
    }
}

/// Diffmap accumulation: SSIM-only path. `dm[i] += weight * ssim[off + i]`.
#[autoversion]
fn diffmap_accum_ssim(dm: &mut [f32], ssim: &[f32], off: usize, weight: f32) {
    for i in 0..dm.len() {
        dm[i] += weight * ssim[off + i];
    }
}

/// Diffmap accumulation: edge artifact + detail loss + MSE path.
///
/// Weights are packed as `[ssim_w, art_w, det_w, mse_w]` to stay within the
/// 7-argument limit for clippy and autoversion-generated variants.
#[autoversion]
fn diffmap_accum_edge_mse(
    dm: &mut [f32],
    ssim: &[f32],
    src: &[f32],
    dst: &[f32],
    mu1: &[f32],
    mu2: &[f32],
    weights: [f32; 4],
) {
    let [ssim_w, art_w, det_w, mse_w] = weights;
    for i in 0..dm.len() {
        let mut val = ssim_w * ssim[i];
        let res_src = src[i] - mu1[i];
        let res_dst = dst[i] - mu2[i];
        let edge_diff = res_dst * res_dst - res_src * res_src;
        // max(0, edge_diff) and max(0, -edge_diff) — branchless via f32 ops
        val += art_w * edge_diff.max(0.0);
        val += det_w * (-edge_diff).max(0.0);
        let d = src[i] - dst[i];
        val += mse_w * d * d;
        dm[i] += val;
    }
}

/// Diffmap accumulation: HF energy/magnitude loss and gain.
///
/// Per-pixel HF features using the same residuals as edge features but with
/// different semantics: these capture texture energy changes (L2) and magnitude
/// changes (L1), weighted by trained feature weights 10-12.
///
/// Weights are packed as `[hf_loss_w, hf_mag_w, hf_gain_w]`.
#[autoversion]
fn diffmap_accum_hf(
    dm: &mut [f32],
    src: &[f32],
    dst: &[f32],
    mu1: &[f32],
    mu2: &[f32],
    weights: [f32; 3],
) {
    let [hf_loss_w, hf_mag_w, hf_gain_w] = weights;
    for i in 0..dm.len() {
        let res_src = src[i] - mu1[i];
        let res_dst = dst[i] - mu2[i];
        let sq_src = res_src * res_src;
        let sq_dst = res_dst * res_dst;
        let hf_loss = (sq_src - sq_dst).max(0.0);
        let hf_gain = (sq_dst - sq_src).max(0.0);
        let mag_loss = (res_src.abs() - res_dst.abs()).max(0.0);
        dm[i] += hf_loss_w * hf_loss + hf_mag_w * mag_loss + hf_gain_w * hf_gain;
    }
}

#[autoversion]
fn diffmap_accum_dir(
    out: &mut [f32],
    src: &[f32],
    dst: &[f32],
    mu1: &[f32],
    mu2: &[f32],
    w: [f32; 3],
) {
    for i in 0..out.len() {
        let (rs, rd) = (src[i] - mu1[i], dst[i] - mu2[i]);
        let d = rs * rs - rd * rd;
        out[i] += w[0] * d.max(0.0) + w[1] * (rs.abs() - rd.abs()).max(0.0) + w[2] * (-d).max(0.0);
    }
}

/// Nearest-neighbor power-of-2 upsample with weighted accumulation into `dst`,
/// in a single pass. Replaces the chain of `upsample_2x → clone → upsample_2x`
/// used during diffmap multi-scale fusion. Each src pixel covers a
/// `factor × factor` block in dst, scaled by `weight`, added to existing dst.
///
/// `factor = 1 << scale_levels`. When `factor == 1`, this is row-by-row
/// `weighted_add`.
fn upsample_pow2x_add(
    src: &[f32],
    src_w: usize,
    src_h: usize,
    dst: &mut [f32],
    dst_w: usize,
    dst_h: usize,
    factor: usize,
    weight: f32,
) {
    if factor == 1 {
        let copy_w = src_w.min(dst_w);
        let copy_h = src_h.min(dst_h);
        for y in 0..copy_h {
            weighted_add(
                &mut dst[y * dst_w..y * dst_w + copy_w],
                &src[y * src_w..y * src_w + copy_w],
                weight,
            );
        }
        return;
    }

    for sy in 0..src_h {
        let dy_start = sy * factor;
        if dy_start >= dst_h {
            break;
        }
        let dy_end = (dy_start + factor).min(dst_h);
        let src_row = &src[sy * src_w..(sy + 1) * src_w];
        let copy_w = (src_w * factor).min(dst_w);

        for dy in dy_start..dy_end {
            let dst_row = &mut dst[dy * dst_w..dy * dst_w + copy_w];
            upsample_row_powx_add(src_row, dst_row, factor, weight);
        }
    }
}

/// Helper: accumulate `src[i] * weight` replicated `factor` times into `dst`.
/// `factor` is small (typically 2, 4, 8) and known at the SIMD-version
/// inlining boundary.
#[autoversion]
pub(crate) fn upsample_row_powx_add(
    src_row: &[f32],
    dst_row: &mut [f32],
    factor: usize,
    weight: f32,
) {
    let dst_len = dst_row.len();
    let mut di = 0;
    for &s in src_row {
        let v = s * weight;
        let end = (di + factor).min(dst_len);
        for slot in &mut dst_row[di..end] {
            *slot += v;
        }
        di += factor;
        if di >= dst_len {
            break;
        }
    }
}

/// Guided mass-conserving redistribution of a coarse plane.
/// The unguided path uses [`upsample_pow2x_add`].
///
/// For each coarse-scale cell, deposits the cell's exact NN mass
/// (`src[cell] · weight · footprint_count`) within its aligned
/// `factor × factor` footprint proportional to the full-res `guide` plane,
/// instead of replicating the value uniformly:
///
/// ```text
/// dst(x,y) += cell_mass · g(x,y) / Σ_footprint g
/// ```
///
/// Properties (by construction, verified by `jbu_*` tests below):
/// - **Per-cell mass conservation**: the footprint sum equals what NN deposits
///   (up to f32 summation order), so any aligned block aggregation at ≥ the
///   footprint size — and the pooled map total — is unchanged.
/// - **ε-fallback**: a uniform (or all-zero) guide reproduces NN exactly; the
///   caller adds ε to the guide so `Σ g > 0` always holds (a `gsum <= 0` guard
///   still degrades to NN for belt and suspenders).
/// - **O(N)**: two passes over each footprint (guide sum, deposit); per-cell
///   accumulation in f64 for stability. Diffmap render only — never on the
///   scoring path.
fn redistribute_pow2x_guided_add(
    src: &[f32],
    src_w: usize,
    src_h: usize,
    dst: &mut [f32],
    dst_w: usize,
    dst_h: usize,
    factor: usize,
    weight: f32,
    guide: &[f32],
) {
    debug_assert!(factor >= 2, "scale 0 never redistributes");
    debug_assert!(guide.len() >= dst_w * dst_h, "guide must cover dst");
    for sy in 0..src_h {
        let dy0 = sy * factor;
        if dy0 >= dst_h {
            break;
        }
        let dy1 = (dy0 + factor).min(dst_h);
        let src_row = &src[sy * src_w..(sy + 1) * src_w];
        for (sx, &v) in src_row.iter().enumerate() {
            let dx0 = sx * factor;
            if dx0 >= dst_w {
                break;
            }
            let dx1 = (dx0 + factor).min(dst_w);
            // Pass 1: guide sum over the (edge-clipped) footprint.
            let mut gsum = 0.0f64;
            for y in dy0..dy1 {
                for &g in &guide[y * dst_w + dx0..y * dst_w + dx1] {
                    gsum += g as f64;
                }
            }
            // Cell mass = exactly what NN would deposit over the clipped
            // footprint: value × blend weight × pixel count.
            let count = ((dy1 - dy0) * (dx1 - dx0)) as f64;
            let mass = v as f64 * weight as f64 * count;
            if gsum <= 0.0 {
                // Degenerate guide: uniform deposit == NN (mass / count).
                let add = v * weight;
                for y in dy0..dy1 {
                    for d in &mut dst[y * dst_w + dx0..y * dst_w + dx1] {
                        *d += add;
                    }
                }
                continue;
            }
            let scale = mass / gsum;
            // Pass 2: deposit mass ∝ guide.
            for y in dy0..dy1 {
                let base = y * dst_w;
                let grow = &guide[base + dx0..base + dx1];
                let drow = &mut dst[base + dx0..base + dx1];
                for (d, &g) in drow.iter_mut().zip(grow) {
                    *d += (scale * g as f64) as f32;
                }
            }
        }
    }
}

/// Track background deallocation thread to prevent accumulation on repeated calls.
#[cfg(all(feature = "threads", not(target_arch = "wasm32")))]
static DEALLOC_THREAD: Mutex<Option<std::thread::JoinHandle<()>>> = Mutex::new(None);

/// Total bytes below which we drop synchronously instead of spawning a
/// background thread. Empirically, thread spawn + atomic-bookkeeping cost
/// (~20 µs) exceeds the cost of freeing a small allocation. We only pay
/// the spawn for working sets large enough to justify async munmap.
#[cfg(all(feature = "threads", not(target_arch = "wasm32")))]
const DEALLOC_THREAD_THRESHOLD_BYTES: usize = 4 * 1024 * 1024;

/// Drop one or two `[Vec<f32>; 3]` working buffers, choosing between
/// synchronous drop (small) and a background thread (large).
#[cfg(all(feature = "threads", not(target_arch = "wasm32")))]
fn dealloc_planes(p1: [Vec<f32>; 3], p2: Option<[Vec<f32>; 3]>) {
    let bytes = p1
        .iter()
        .map(|v| v.capacity() * core::mem::size_of::<f32>())
        .sum::<usize>()
        + p2.as_ref()
            .map(|p| {
                p.iter()
                    .map(|v| v.capacity() * core::mem::size_of::<f32>())
                    .sum::<usize>()
            })
            .unwrap_or(0);
    if bytes < DEALLOC_THREAD_THRESHOLD_BYTES {
        drop(p1);
        drop(p2);
        return;
    }
    spawn_dealloc_thread(&DEALLOC_THREAD, move || {
        drop(p1);
        drop(p2);
    });
}

#[cfg(all(feature = "threads", not(target_arch = "wasm32")))]
fn spawn_dealloc_thread(
    thread: &Mutex<Option<std::thread::JoinHandle<()>>>,
    dealloc: impl FnOnce() + Send + 'static,
) {
    // A spawn panic leaves an empty slot after the previous worker was joined.
    let mut guard = thread.lock().unwrap_or_else(PoisonError::into_inner);
    if let Some(prev) = guard.take() {
        let _ = prev.join();
    }
    *guard = Some(std::thread::spawn(dealloc));
}

// Browser Rayon workers execute compute kernels, but std::thread::spawn is
// unavailable on wasm32-unknown-unknown. Release buffers on the caller instead.
#[cfg(all(feature = "threads", target_arch = "wasm32"))]
fn dealloc_planes(p1: [Vec<f32>; 3], p2: Option<[Vec<f32>; 3]>) {
    drop(p1);
    drop(p2);
}

/// Per-scale feature accumulators. Collects raw sums across strips,
/// finalized to ScaleStats at the end.
pub(crate) struct ScaleAccumulators {
    // SSIM: sum_d, sum_d^4, sum_d^2 per channel
    ssim_d: [f64; 3],
    ssim_d4: [f64; 3],
    ssim_d2: [f64; 3],
    // Edge: artifact and detail_lost sums per channel
    edge_art: [f64; 3],
    edge_art4: [f64; 3],
    edge_art2: [f64; 3],
    edge_det: [f64; 3],
    edge_det4: [f64; 3],
    edge_det2: [f64; 3],
    // MSE: sum((src-dst)^2)
    mse: [f64; 3],
    // HF energy (L2) components: sum((pixel-mu)^2) for src and dst
    hf_sq_src: [f64; 3],
    hf_sq_dst: [f64; 3],
    // HF magnitude (L1) components: sum(|pixel-mu|) for src and dst
    hf_abs_src: [f64; 3],
    hf_abs_dst: [f64; 3],
    // Extended: L8 power pool (sum_d^8) for SSIM and edge
    ssim_d8: [f64; 3],
    edge_art8: [f64; 3],
    edge_det8: [f64; 3],
    // Extended: per-channel max values
    ssim_max: [f32; 3],
    edge_art_max: [f32; 3],
    edge_det_max: [f32; 3],
    // Extended: masked features
    // IW (information-content-weighted) features — Wang & Li 2011.
    // Same shape as masked_*, opposite weight polarity (texture-emphasising).
    // Gated by `config.compute_iw_features`; zero on the off-path.
    // Total inner pixels processed
    n: usize,
}

impl ScaleAccumulators {
    fn new() -> Self {
        Self {
            ssim_d: [0.0; 3],
            ssim_d4: [0.0; 3],
            ssim_d2: [0.0; 3],
            edge_art: [0.0; 3],
            edge_art4: [0.0; 3],
            edge_art2: [0.0; 3],
            edge_det: [0.0; 3],
            edge_det4: [0.0; 3],
            edge_det2: [0.0; 3],
            mse: [0.0; 3],
            hf_sq_src: [0.0; 3],
            hf_sq_dst: [0.0; 3],
            hf_abs_src: [0.0; 3],
            hf_abs_dst: [0.0; 3],
            ssim_d8: [0.0; 3],
            edge_art8: [0.0; 3],
            edge_det8: [0.0; 3],
            ssim_max: [0.0; 3],
            edge_art_max: [0.0; 3],
            edge_det_max: [0.0; 3],
            n: 0,
        }
    }

    fn merge(&mut self, other: &Self) {
        for c in 0..3 {
            self.ssim_d[c] += other.ssim_d[c];
            self.ssim_d4[c] += other.ssim_d4[c];
            self.ssim_d2[c] += other.ssim_d2[c];
            self.edge_art[c] += other.edge_art[c];
            self.edge_art4[c] += other.edge_art4[c];
            self.edge_art2[c] += other.edge_art2[c];
            self.edge_det[c] += other.edge_det[c];
            self.edge_det4[c] += other.edge_det4[c];
            self.edge_det2[c] += other.edge_det2[c];
            self.mse[c] += other.mse[c];
            self.hf_sq_src[c] += other.hf_sq_src[c];
            self.hf_sq_dst[c] += other.hf_sq_dst[c];
            self.hf_abs_src[c] += other.hf_abs_src[c];
            self.hf_abs_dst[c] += other.hf_abs_dst[c];
            // Extended
            self.ssim_d8[c] += other.ssim_d8[c];
            self.edge_art8[c] += other.edge_art8[c];
            self.edge_det8[c] += other.edge_det8[c];
            self.ssim_max[c] = self.ssim_max[c].max(other.ssim_max[c]);
            self.edge_art_max[c] = self.edge_art_max[c].max(other.edge_art_max[c]);
            self.edge_det_max[c] = self.edge_det_max[c].max(other.edge_det_max[c]);
        }
        self.n += other.n;
    }

    /// (`Σw/n` for `w_i = 1 + k_iw·a_i`). Passed in rather than hardcoded to
    /// pooling is how a diagnostic silently becomes a lie under a non-default
    /// config.
    fn finalize(
        &self,
        #[allow(unused_variables)] k_iw: f64,
        revision: Option<crate::feature_defs::FormulaRevision>,
    ) -> ScaleStats {
        let one_over_n = 1.0 / self.n as f64;

        let mut ssim = [0.0f64; 6];
        let mut edge = [0.0f64; 12];
        let mut mse = [0.0f64; 3];
        let mut hf_energy_loss = [0.0f64; 3];
        let mut hf_mag_loss = [0.0f64; 3];
        let mut hf_energy_gain = [0.0f64; 3];
        let mut ssim_2nd = [0.0f64; 3];
        let mut edge_2nd = [0.0f64; 6];
        let mut ssim_max = [0.0f64; 3];
        let mut art_max = [0.0f64; 3];
        let mut det_max = [0.0f64; 3];
        let mut ssim_l8 = [0.0f64; 3];
        let mut art_l8 = [0.0f64; 3];
        let mut det_l8 = [0.0f64; 3];

        let gain_form = crate::hf_gain_form::HfGainForm::at_revision(revision);
        let root_form = crate::det_math::RootForm::at_revision(revision);

        for c in 0..3 {
            // f64 sums of per-pixel non-negative values CAN go slightly
            // negative under f32→f64 round-off, which would turn the
            // subsequent powf(0.25) / sqrt() into NaN. Clamp to 0 here —
            // matches GPU zensim_gpu defensive clamp and prevents NaN
            // propagation into the MLP feature vector.
            ssim[c * 2] = self.ssim_d[c] * one_over_n;
            ssim[c * 2 + 1] = (self.ssim_d4[c] * one_over_n)
                .max(0.0)
                .quarter_root(root_form);
            ssim_2nd[c] = (self.ssim_d2[c] * one_over_n).max(0.0).sqrt();
            edge[c * 4] = self.edge_art[c] * one_over_n;
            edge[c * 4 + 1] = (self.edge_art4[c] * one_over_n)
                .max(0.0)
                .quarter_root(root_form);
            edge[c * 4 + 2] = self.edge_det[c] * one_over_n;
            edge[c * 4 + 3] = (self.edge_det4[c] * one_over_n)
                .max(0.0)
                .quarter_root(root_form);
            edge_2nd[c * 2] = (self.edge_art2[c] * one_over_n).max(0.0).sqrt();
            edge_2nd[c * 2 + 1] = (self.edge_det2[c] * one_over_n).max(0.0).sqrt();
            mse[c] = self.mse[c] * one_over_n;

            let var_src = self.hf_sq_src[c] * one_over_n;
            let var_dst = self.hf_sq_dst[c] * one_over_n;
            hf_energy_loss[c] = crate::hf_gain_form::hf_energy_loss(var_src, var_dst);
            hf_energy_gain[c] = crate::hf_gain_form::hf_energy_gain(gain_form, var_src, var_dst);

            let mad_src = self.hf_abs_src[c] * one_over_n;
            let mad_dst = self.hf_abs_dst[c] * one_over_n;
            hf_mag_loss[c] = crate::hf_gain_form::hf_mag_loss(mad_src, mad_dst);

            // Extended: max and L8
            ssim_max[c] = self.ssim_max[c] as f64;
            art_max[c] = self.edge_art_max[c] as f64;
            det_max[c] = self.edge_det_max[c] as f64;
            ssim_l8[c] = (self.ssim_d8[c] * one_over_n)
                .max(0.0)
                .eighth_root(root_form);
            art_l8[c] = (self.edge_art8[c] * one_over_n)
                .max(0.0)
                .eighth_root(root_form);
            det_l8[c] = (self.edge_det8[c] * one_over_n)
                .max(0.0)
                .eighth_root(root_form);
        }

        ScaleStats {
            ssim,
            edge,
            mse,
            hf_energy_loss,
            hf_mag_loss,
            hf_energy_gain,
            ssim_2nd,
            edge_2nd,
            ssim_max,
            art_max,
            det_max,
            ssim_p95: ssim_l8,
            art_p95: art_l8,
            det_p95: det_l8,
        }
    }
}

/// Per-channel-at-scale dispatch decision. `None` slots are skipped entirely
/// (the channel doesn't need ssim, edge, or mse at this scale).
type ScaleActive = [Option<(usize, bool, bool)>; 3];

/// Determine which channels need SSIM, edge, and/or MSE computation at a given scale.
///
/// Returns a stack-allocated `[Option<(c, need_ssim, need_edge)>; 3]`.
/// The previous `Vec<…>` return allocated per call (one per scale × image
/// — small but unnecessary). The fixed-size form also gives LLVM enough
/// shape information to specialize the channel dispatch loop downstream.
fn active_channels(
    scale_idx: usize,
    n_scales: usize,
    config: &ZensimConfig,
    weights: &[f64],
) -> ScaleActive {
    let compute_all = config.compute_all_features;

    let basic_fpc = FEATURES_PER_CHANNEL_BASIC; // 13

    let has_weight = |base: usize, count: usize| -> bool {
        (base..base + count).all(|i| i < weights.len())
            && (base..base + count).any(|i| weights[i].abs() > 0.001)
    };

    // Feature layout in weights array:
    //   Basic block [0..N_basic): 13/ch × 3ch × n_scales
    //     0-2: ssim_mean, ssim_4th, ssim_2nd
    //     3-8: art_mean, art_4th, art_2nd, det_mean, det_4th, det_2nd
    //     9: mse, 10-12: hf_energy_loss, hf_mag_loss, hf_energy_gain
    //   Peak block [N_basic..N_basic+N_peak): 6/ch × 3ch × n_scales
    //     0-2: ssim_max, art_max, det_max
    //     3-5: ssim_p95, art_p95, det_p95
    let basic_total = n_scales * basic_fpc * 3;
    let canon =
        crate::featcanon::mode(crate::ssim_form::effective_revision(config.revision())).active();
    let mut active: ScaleActive = [None; 3];
    let beyond = scale_idx * (basic_fpc * 3) >= weights.len();
    for (c, slot) in active.iter_mut().enumerate() {
        if config
            .attribution_channels
            .is_some_and(|channels| !channels[scale_idx][c])
        {
            continue;
        }
        if beyond {
            if compute_all {
                *slot = Some((c, true, true));
            }
        } else {
            let base = scale_idx * (basic_fpc * 3) + c * basic_fpc;
            let mut need_ssim = compute_all || has_weight(base, 3);
            let need_hf = has_weight(base + 10, 3);
            let mut need_edge = compute_all || has_weight(base + 3, 6) || need_hf;
            let need_mse = compute_all || has_weight(base + 9, 1);
            // Also check peak weights (ssim_max/p95 need SSIM, art/det need edges)
            let peak_base = basic_total + scale_idx * 18 + c * 6;
            if has_weight(peak_base, 1) || has_weight(peak_base + 3, 1) {
                need_ssim = true; // ssim_max or ssim_p95
            }
            if has_weight(peak_base + 1, 2) || has_weight(peak_base + 4, 2) {
                need_edge = true; // art_max/det_max or art_p95/det_p95
            }
            if canon && (need_ssim || need_edge || need_mse) {
                need_ssim = true;
            }
            if need_ssim || need_edge || need_mse {
                *slot = Some((c, need_ssim, need_edge));
            }
        }
    }
    active
}

/// Compute per-channel XYB mean offset: `mean(src) - mean(dst)`.
///
/// Called after XYB conversion completes (planes are cache-hot).
/// Only iterates `width` pixels per row (skipping padding), so the count
/// is exactly `width * height`.
pub(crate) fn compute_xyb_mean_offset(
    src_planes: [&[f32]; 3],
    dst_planes: [&[f32]; 3],
    width: usize,
    height: usize,
    padded_width: usize,
) -> [f64; 3] {
    let n = (width * height) as f64;

    // Sum (src - dst) per row in chunks, summed across chunks. The
    // serial form (full-image pass over both src and dst per channel) is
    // ~6.2M f32-load-pairs at 1080p × 3 channels — measurable. Chunking
    // and parallelising via rayon brings it under noise when the
    // `threads` feature is enabled.
    let chunk_rows = 64usize;
    let row_indices: Vec<usize> = (0..height).step_by(chunk_rows).collect();

    let per_chunk = |row_start: usize| -> [f64; 3] {
        let row_end = (row_start + chunk_rows).min(height);
        let mut diff = [0.0f64; 3];
        for c in 0..3 {
            let mut acc = 0.0f64;
            for y in row_start..row_end {
                let s = &src_planes[c][y * padded_width..y * padded_width + width];
                let d = &dst_planes[c][y * padded_width..y * padded_width + width];
                let mut row_sum = 0.0f64;
                for i in 0..width {
                    row_sum += (s[i] - d[i]) as f64;
                }
                acc += row_sum;
            }
            diff[c] = acc;
        }
        diff
    };

    #[cfg(feature = "threads")]
    let chunks: Vec<[f64; 3]> = if cfg!(feature = "threads") {
        use rayon::prelude::*;
        row_indices.into_par_iter().map(per_chunk).collect()
    } else {
        row_indices.into_iter().map(per_chunk).collect()
    };
    #[cfg(not(feature = "threads"))]
    let chunks: Vec<[f64; 3]> = row_indices.into_iter().map(per_chunk).collect();

    let mut offset = [0.0f64; 3];
    for chunk_diff in &chunks {
        for (o, &d) in offset.iter_mut().zip(chunk_diff.iter()) {
            *o += d;
        }
    }
    for o in &mut offset {
        *o /= n;
    }
    offset
}

/// Like [`compute_xyb_mean_offset`], but computes the per-channel mean
/// over rows `[y0, y1)` only — used by the strip aggregator so each
/// source row contributes to mean_offset exactly once across all strips.
pub(crate) fn compute_xyb_mean_offset_range(
    src_planes: [&[f32]; 3],
    dst_planes: [&[f32]; 3],
    width: usize,
    y0: usize,
    y1: usize,
    padded_width: usize,
) -> [f64; 3] {
    let inner_h = y1.saturating_sub(y0);
    if inner_h == 0 {
        return [0.0; 3];
    }
    let n = (width * inner_h) as f64;

    let chunk_rows = 64usize;
    let row_indices: Vec<usize> = (y0..y1).step_by(chunk_rows).collect();

    let per_chunk = |row_start: usize| -> [f64; 3] {
        let row_end = (row_start + chunk_rows).min(y1);
        let mut diff = [0.0f64; 3];
        for c in 0..3 {
            let mut acc = 0.0f64;
            for y in row_start..row_end {
                let s = &src_planes[c][y * padded_width..y * padded_width + width];
                let d = &dst_planes[c][y * padded_width..y * padded_width + width];
                let mut row_sum = 0.0f64;
                for i in 0..width {
                    row_sum += (s[i] - d[i]) as f64;
                }
                acc += row_sum;
            }
            diff[c] = acc;
        }
        diff
    };

    #[cfg(feature = "threads")]
    let chunks: Vec<[f64; 3]> = if cfg!(feature = "threads") {
        use rayon::prelude::*;
        row_indices.into_par_iter().map(per_chunk).collect()
    } else {
        row_indices.into_iter().map(per_chunk).collect()
    };
    #[cfg(not(feature = "threads"))]
    let chunks: Vec<[f64; 3]> = row_indices.into_iter().map(per_chunk).collect();

    let mut offset = [0.0f64; 3];
    for chunk_diff in &chunks {
        for (o, &d) in offset.iter_mut().zip(chunk_diff.iter()) {
            *o += d;
        }
    }
    for o in &mut offset {
        *o /= n;
    }
    offset
}

/// Streaming multi-scale stats: parallel XYB conversion, then band-parallel blur/features.
///
/// Phase 1: Convert sRGB→XYB for the entire image (parallel over row chunks).
/// Phase 2: Process each scale with parallel band processing over the XYB planes.
///
/// Produces identical results to the full-image path.
pub(crate) fn compute_multiscale_stats_streaming(
    source: &impl ImageSource,
    distorted: &impl ImageSource,
    config: &ZensimConfig,
    weights: &[f64],
    stop: Option<&dyn enough::Stop>,
) -> (Vec<ScaleStats>, [f64; 3]) {
    let width = source.width();
    let height = source.height();
    let padded_width = pyramid_plane_stride(width);
    let num_scales = config.num_scales;
    let parallel = config.allow_multithreading;

    // Phase 1: Convert sRGB→XYB for entire image.
    let mut src_planes = convert_source_to_xyb(source, padded_width, parallel, config.revision());
    let mut dst_planes =
        convert_source_to_xyb(distorted, padded_width, parallel, config.revision());

    // Compute mean_offset while XYB planes are cache-hot
    let src_view: [&[f32]; 3] = [&src_planes[0], &src_planes[1], &src_planes[2]];
    let dst_view: [&[f32]; 3] = [&dst_planes[0], &dst_planes[1], &dst_planes[2]];
    let mean_offset = compute_xyb_mean_offset(src_view, dst_view, width, height, padded_width);

    // Phase 2: Process all scales with band processing.
    let mut stats = Vec::with_capacity(num_scales);
    let mut w = padded_width;
    let mut h = height;

    for scale in 0..num_scales {
        if w < 8 || h < 8 {
            break;
        }
        // Cooperative cancellation (issue #48): abandon remaining scales.
        // The entry point's post-walk `check_stop` discards the partial
        // stats and returns `ZensimError::Cancelled`.
        if enough::Stop::should_stop(&stop) {
            break;
        }

        let src_view: [&[f32]; 3] = [&src_planes[0], &src_planes[1], &src_planes[2]];
        let dst_view: [&[f32]; 3] = [&dst_planes[0], &dst_planes[1], &dst_planes[2]];
        let (scale_stat, _) =
            process_scale_bands(src_view, dst_view, w, h, config, scale, weights, None, stop);
        stats.push(scale_stat);

        if scale < num_scales - 1 {
            let (nw, nh) = downscale_6_planes(
                &mut src_planes,
                &mut dst_planes,
                w,
                h,
                parallel,
                config.revision(),
            );
            w = nw;
            h = nh;
        }
    }

    // Async drop for large working sets (avoids blocking on munmap), sync
    // drop for small ones (where spawn overhead dominates).
    #[cfg(feature = "threads")]
    dealloc_planes(src_planes, Some(dst_planes));
    #[cfg(not(feature = "threads"))]
    {
        drop(src_planes);
        drop(dst_planes);
    }

    (stats, mean_offset)
}

/// Shared native SDR conversion before XYB. The caller validated the format.
pub(crate) fn native_sdr_linear_row(
    source: &impl ImageSource,
    y: usize,
    absolute_y: usize,
    out: &mut [[f32; 3]],
) {
    let width = source.width();
    if !source.read_f32_rgb_row(y, &mut out[..width]) {
        let row = &source.row_bytes(y)[..width * source.pixel_format().bytes_per_pixel()];
        let opaque = matches!(source.alpha_mode(), AlphaMode::Opaque);
        match source.pixel_format() {
            PixelFormat::Srgb16Rgba => {
                if opaque {
                    for (x, pixel) in out.iter_mut().enumerate().take(width) {
                        *pixel = core::array::from_fn(|c| {
                            let off = x * 8 + c * 2;
                            crate::color::srgb_u16_to_linear(u16::from_ne_bytes([
                                row[off],
                                row[off + 1],
                            ]))
                        });
                    }
                } else {
                    composite_srgb16_rgba_to_linear(row, width, absolute_y, out);
                }
            }
            PixelFormat::LinearF32Rgba => {
                let pixels = crate::source::packed_row::<[f32; 4]>(row, width);
                if opaque {
                    for (out, p) in out.iter_mut().zip(&pixels[..width]) {
                        *out = [p[0], p[1], p[2]];
                    }
                } else {
                    composite_linear_f32_rgba(&pixels[..width], absolute_y, out);
                }
            }
            _ => unreachable!("validated native SDR input"),
        }
    }
    if source.color_primaries() != ColorPrimaries::Srgb {
        for pixel in out {
            apply_sdr_gamut_mapping(pixel, source.color_primaries(), source.gamut_mapping());
        }
    }
}

pub(crate) fn convert_source_into_pulse(
    source: &impl ImageSource,
    planes: &mut [Vec<f32>; 3],
    padded: usize,
    parallel: bool,
    revision: crate::feature_defs::FormulaRevision,
    pulse: &dyn how_far::Pulse,
) -> Result<(), crate::ZensimError> {
    let [a, b, c] = planes;
    convert_source_to_xyb_observed(
        source,
        a,
        b,
        c,
        padded,
        parallel,
        0,
        DEFAULT_CONVERT_CHUNK_ROWS,
        revision,
        pulse,
    )
}

pub(crate) fn convert_source_to_xyb(
    source: &impl ImageSource,
    padded_width: usize,
    parallel: bool,
    revision: crate::feature_defs::FormulaRevision,
) -> [Vec<f32>; 3] {
    let height = source.height();
    let n = padded_width * height;
    let mut planes: [Vec<f32>; 3] = std::array::from_fn(|_| vec![0.0f32; n]);
    convert_source_to_xyb_into(source, &mut planes, padded_width, parallel, revision);
    planes
}

/// Like [`convert_source_to_xyb`], but writes into pre-allocated planes
/// instead of allocating new ones. Each plane must have at least
/// `padded_width * source.height()` elements.
pub(crate) fn convert_source_to_xyb_into(
    source: &impl ImageSource,
    planes: &mut [Vec<f32>; 3],
    padded_width: usize,
    parallel: bool,
    revision: crate::feature_defs::FormulaRevision,
) {
    let [ref mut p0, ref mut p1, ref mut p2] = *planes;
    convert_source_to_xyb_into_slices(source, p0, p1, p2, padded_width, parallel, 0, revision);
}

/// Slice-target core of [`convert_source_to_xyb_into`]: writes the XYB
/// planes of ALL of `source`'s rows into three caller-provided plane
/// slices (each ≥ `padded_width * source.height()` elements).
///
/// `abs_row_offset` is added to the row index passed to the ALPHA
/// noise-background compositors (`composite_*`'s `y` — see
/// [`crate::color::composite_srgb8_rgba_to_linear`]'s
/// `alpha_background_linear(x, y)` hash): when `source` is a
/// [`crate::source::SubsetView`] starting at parent row `r0`, passing
/// `abs_row_offset = r0` keeps the deterministic noise background in the
/// PARENT image's phase, so a strip-by-strip conversion of a translucent
/// image is bit-identical to converting the whole image at once. Opaque
/// sources never consult it. (The v1 streaming-strip path predates this
/// parameter and passes 0 — its subset conversions keep their historical
/// subset-local phase.)
#[allow(clippy::too_many_arguments)]
pub(crate) fn convert_source_to_xyb_into_slices(
    source: &impl ImageSource,
    p0: &mut [f32],
    p1: &mut [f32],
    p2: &mut [f32],
    padded_width: usize,
    #[allow(unused_variables)] parallel: bool,
    abs_row_offset: usize,
    revision: crate::feature_defs::FormulaRevision,
) {
    convert_source_to_xyb_into_slices_chunked(
        source,
        p0,
        p1,
        p2,
        padded_width,
        parallel,
        abs_row_offset,
        DEFAULT_CONVERT_CHUNK_ROWS,
        revision,
    )
}

/// Rows per parallel chunk in [`convert_source_to_xyb_into_slices`]. The
/// whole-image callers keep it: at 1152–4096 rows it already yields 18–64
/// chunks, which is more than any pool needs.
pub(crate) const DEFAULT_CONVERT_CHUNK_ROWS: usize = 64;

/// [`convert_source_to_xyb_into_slices`] with the parallel chunk height under
/// the caller's control.
///
/// **Byte-neutral in `chunk_rows`, and that is a gate not an argument**
/// (`convert_chunking_is_byte_invariant`). A chunk is a ROW RANGE: the body
/// reads `source.row_bytes(y)` for its own rows, converts them with the same
/// per-pixel kernels, and writes its own rows of the output planes. Nothing
/// accumulates across a chunk boundary, and `abs_row_offset + y` keeps the
/// translucent-source noise background in the parent image's phase regardless
/// of where the boundaries fall — which is the same property that lets the
/// streaming producer convert in `ADVANCE_ROWS` slices at all.
///
/// The fold's [`crate::feature_v2_stream::StripPlaneProducer`] needs this:
/// it only ever hands this function `ADVANCE_ROWS` (128) rows, so at the
/// 64-row default a whole side is TWO chunks and the producer's front end
/// caps at degree 2 (degree 4 with both sides concurrent) no matter how large
/// the pool is. That was 23 % of the fold-backed score's 16-thread wall.
#[allow(clippy::too_many_arguments)]
pub(crate) fn convert_source_to_xyb_into_slices_chunked(
    source: &impl ImageSource,
    p0: &mut [f32],
    p1: &mut [f32],
    p2: &mut [f32],
    padded_width: usize,
    #[allow(unused_variables)] parallel: bool,
    abs_row_offset: usize,
    chunk_rows: usize,
    revision: crate::feature_defs::FormulaRevision,
) {
    convert_source_to_xyb_observed(
        source,
        p0,
        p1,
        p2,
        padded_width,
        parallel,
        abs_row_offset,
        chunk_rows,
        revision,
        &how_far::NoPulse,
    )
    .expect("NoPulse cannot stop conversion");
}

fn convert_source_to_xyb_observed(
    source: &impl ImageSource,
    p0: &mut [f32],
    p1: &mut [f32],
    p2: &mut [f32],
    padded_width: usize,
    parallel: bool,
    abs_row_offset: usize,
    chunk_rows: usize,
    revision: crate::feature_defs::FormulaRevision,
    pulse: &dyn how_far::Pulse,
) -> Result<(), crate::ZensimError> {
    let width = source.width();
    let height = source.height();

    // Rev5 canonical color leaves are independent of row/chunk length. The
    // producer's two-row RGB calls can borrow strided source rows directly,
    // avoiding three chunk lists and the temporary packed-RGB copy.
    if revision >= crate::feature_defs::FormulaRevision::Rev5
        && !parallel
        && width > 0
        && padded_width == width
        && source.pixel_format() == PixelFormat::Srgb8Rgb
        && source.color_primaries() == ColorPrimaries::Srgb
    {
        let mut pace = how_far::Paced::new(pulse, DEFAULT_CONVERT_CHUNK_ROWS as u64);
        pace.check()?;
        for y in 0..height {
            let row: &[[u8; 3]] = bytemuck::cast_slice(&source.row_bytes(y)[..width * 3]);
            let offset = y * width;
            crate::color::srgb_to_positive_xyb_planar_into_at_revision(
                &row[..width],
                &mut p0[offset..offset + width],
                &mut p1[offset..offset + width],
                &mut p2[offset..offset + width],
                revision,
            );
            pace.step(1)?;
        }
        return pace.finish().map_err(crate::ZensimError::from);
    }

    let chunk_rows = chunk_rows.max(1);
    let p0_chunks: Vec<&mut [f32]> = p0.chunks_mut(chunk_rows * padded_width).collect();
    let p1_chunks: Vec<&mut [f32]> = p1.chunks_mut(chunk_rows * padded_width).collect();
    let p2_chunks: Vec<&mut [f32]> = p2.chunks_mut(chunk_rows * padded_width).collect();

    // Precompute mirror indices for padding columns (same for every row)
    let pad_count = padded_width - width;
    let mirror_offsets: Vec<usize> = if pad_count > 0 {
        let period = 2 * (width - 1);
        (0..pad_count)
            .map(|i| {
                let m = (width + i) % period;
                if m < width { m } else { period - m }
            })
            .collect()
    } else {
        Vec::new()
    };

    let pixel_format = source.pixel_format();
    let opaque = matches!(source.alpha_mode(), AlphaMode::Opaque);
    let primaries = source.color_primaries();
    let need_gamut = primaries != ColorPrimaries::Srgb;
    let gamut_mapping = source.gamut_mapping();
    let preserve =
        source.hdr_normalized() || (need_gamut && gamut_mapping == crate::GamutMapping::Preserve);

    #[allow(clippy::type_complexity)]
    let process_chunk =
        |(chunk_idx, ((c0, c1), c2)): (usize, ((&mut [f32], &mut [f32]), &mut [f32]))| {
            let mut pace = how_far::Paced::new(pulse, chunk_rows as u64);
            pace.check()?;
            let row_start = chunk_idx * chunk_rows;
            let row_end = (row_start + chunk_rows).min(height);
            let rows = row_end - row_start;

            let gamut_convert_row = |row: &mut [[f32; 3]]| {
                for pixel in row {
                    apply_sdr_gamut_mapping(pixel, primaries, gamut_mapping);
                }
            };
            let xyb_row_convert = if preserve {
                crate::color::linear_to_positive_xyb_planar_into_unclamped
            } else {
                linear_to_positive_xyb_planar_into
            };

            match pixel_format {
                PixelFormat::Srgb8Rgb => {
                    if need_gamut {
                        // Non-sRGB: linearize, apply gamut matrix, then XYB
                        let mut linear_row = vec![[0.0f32; 3]; width];
                        for y in row_start..row_end {
                            let row_bytes =
                                &source.row_bytes(y)[..width * pixel_format.bytes_per_pixel()];
                            let rgb_row: &[[u8; 3]] = bytemuck::cast_slice(row_bytes);
                            for (x, pixel) in linear_row.iter_mut().enumerate().take(width) {
                                let [r, g, b] = rgb_row[x];
                                *pixel = [
                                    crate::color::srgb_u8_to_linear(r),
                                    crate::color::srgb_u8_to_linear(g),
                                    crate::color::srgb_u8_to_linear(b),
                                ];
                            }
                            gamut_convert_row(&mut linear_row[..width]);
                            let row_offset = (y - row_start) * width;
                            xyb_row_convert(
                                &linear_row[..width],
                                &mut c0[row_offset..row_offset + width],
                                &mut c1[row_offset..row_offset + width],
                                &mut c2[row_offset..row_offset + width],
                                revision,
                            );
                        }
                    } else {
                        // sRGB fast path: bulk SIMD conversion
                        let raw_elems = rows * width;
                        let mut rgb_buf: Vec<[u8; 3]> = Vec::with_capacity(raw_elems);
                        for y in row_start..row_end {
                            let row_bytes =
                                &source.row_bytes(y)[..width * pixel_format.bytes_per_pixel()];
                            let row: &[[u8; 3]] = bytemuck::cast_slice(row_bytes);
                            rgb_buf.extend_from_slice(&row[..width]);
                        }
                        crate::color::srgb_to_positive_xyb_planar_into_at_revision(
                            &rgb_buf,
                            &mut c0[..raw_elems],
                            &mut c1[..raw_elems],
                            &mut c2[..raw_elems],
                            revision,
                        );
                    }
                }
                PixelFormat::Srgb8Rgba => {
                    if opaque && !need_gamut {
                        // Opaque sRGB: ignore alpha byte, extract RGB directly
                        let raw_elems = rows * width;
                        let mut rgb_buf: Vec<[u8; 3]> = Vec::with_capacity(raw_elems);
                        for y in row_start..row_end {
                            let row_bytes =
                                &source.row_bytes(y)[..width * pixel_format.bytes_per_pixel()];
                            let rgba_row: &[[u8; 4]] = bytemuck::cast_slice(row_bytes);
                            for &[r, g, b, _a] in &rgba_row[..width] {
                                rgb_buf.push([r, g, b]);
                            }
                        }
                        crate::color::srgb_to_positive_xyb_planar_into_at_revision(
                            &rgb_buf,
                            &mut c0[..raw_elems],
                            &mut c1[..raw_elems],
                            &mut c2[..raw_elems],
                            revision,
                        );
                    } else {
                        let mut linear_row = vec![[0.0f32; 3]; width];
                        for y in row_start..row_end {
                            let row_bytes =
                                &source.row_bytes(y)[..width * pixel_format.bytes_per_pixel()];
                            let rgba_row: &[[u8; 4]] = bytemuck::cast_slice(row_bytes);
                            if opaque {
                                // Opaque non-sRGB: linearize + gamut
                                for (x, pixel) in linear_row.iter_mut().enumerate().take(width) {
                                    let [r, g, b, _a] = rgba_row[x];
                                    *pixel = [
                                        crate::color::srgb_u8_to_linear(r),
                                        crate::color::srgb_u8_to_linear(g),
                                        crate::color::srgb_u8_to_linear(b),
                                    ];
                                }
                            } else {
                                composite_srgb8_rgba_to_linear(
                                    &rgba_row[..width],
                                    abs_row_offset + y,
                                    &mut linear_row,
                                );
                            }
                            if need_gamut {
                                gamut_convert_row(&mut linear_row[..width]);
                            }
                            let row_offset = (y - row_start) * width;
                            xyb_row_convert(
                                &linear_row[..width],
                                &mut c0[row_offset..row_offset + width],
                                &mut c1[row_offset..row_offset + width],
                                &mut c2[row_offset..row_offset + width],
                                revision,
                            );
                        }
                    }
                }
                PixelFormat::Srgb8Bgra => {
                    if opaque && !need_gamut {
                        let raw_elems = rows * width;
                        let mut rgb_buf: Vec<[u8; 3]> = Vec::with_capacity(raw_elems);
                        for y in row_start..row_end {
                            let row_bytes =
                                &source.row_bytes(y)[..width * pixel_format.bytes_per_pixel()];
                            let bgra_row: &[[u8; 4]] = bytemuck::cast_slice(row_bytes);
                            for &[b, g, r, _a] in &bgra_row[..width] {
                                rgb_buf.push([r, g, b]);
                            }
                        }
                        crate::color::srgb_to_positive_xyb_planar_into_at_revision(
                            &rgb_buf,
                            &mut c0[..raw_elems],
                            &mut c1[..raw_elems],
                            &mut c2[..raw_elems],
                            revision,
                        );
                    } else {
                        let mut linear_row = vec![[0.0f32; 3]; width];
                        for y in row_start..row_end {
                            let row_bytes =
                                &source.row_bytes(y)[..width * pixel_format.bytes_per_pixel()];
                            let bgra_row: &[[u8; 4]] = bytemuck::cast_slice(row_bytes);
                            if opaque {
                                // Opaque non-sRGB: linearize + gamut
                                for (x, pixel) in linear_row.iter_mut().enumerate().take(width) {
                                    let [b, g, r, _a] = bgra_row[x];
                                    *pixel = [
                                        crate::color::srgb_u8_to_linear(r),
                                        crate::color::srgb_u8_to_linear(g),
                                        crate::color::srgb_u8_to_linear(b),
                                    ];
                                }
                            } else {
                                composite_srgb8_bgra_to_linear(
                                    &bgra_row[..width],
                                    abs_row_offset + y,
                                    &mut linear_row,
                                );
                            }
                            if need_gamut {
                                gamut_convert_row(&mut linear_row[..width]);
                            }
                            let row_offset = (y - row_start) * width;
                            xyb_row_convert(
                                &linear_row[..width],
                                &mut c0[row_offset..row_offset + width],
                                &mut c1[row_offset..row_offset + width],
                                &mut c2[row_offset..row_offset + width],
                                revision,
                            );
                        }
                    }
                }
                PixelFormat::Srgb16Rgba => {
                    let mut linear_row = vec![[0.0f32; 3]; width];
                    for y in row_start..row_end {
                        native_sdr_linear_row(source, y, abs_row_offset + y, &mut linear_row);
                        let row_offset = (y - row_start) * width;
                        xyb_row_convert(
                            &linear_row,
                            &mut c0[row_offset..row_offset + width],
                            &mut c1[row_offset..row_offset + width],
                            &mut c2[row_offset..row_offset + width],
                            revision,
                        );
                    }
                }
                PixelFormat::LinearF32Rgba => {
                    if opaque && !need_gamut {
                        // Opaque sRGB: extract RGB from f32 RGBA, skip alpha
                        let raw_elems = rows * width;
                        let mut rgb_buf: Vec<[f32; 3]> = Vec::with_capacity(raw_elems);
                        let mut linear_row = vec![[0.0; 3]; width];
                        for y in row_start..row_end {
                            native_sdr_linear_row(source, y, abs_row_offset + y, &mut linear_row);
                            rgb_buf.extend_from_slice(&linear_row);
                        }
                        xyb_row_convert(
                            &rgb_buf,
                            &mut c0[..raw_elems],
                            &mut c1[..raw_elems],
                            &mut c2[..raw_elems],
                            revision,
                        );
                    } else {
                        let mut linear_row = vec![[0.0f32; 3]; width];
                        for y in row_start..row_end {
                            native_sdr_linear_row(source, y, abs_row_offset + y, &mut linear_row);
                            let row_offset = (y - row_start) * width;
                            xyb_row_convert(
                                &linear_row,
                                &mut c0[row_offset..row_offset + width],
                                &mut c1[row_offset..row_offset + width],
                                &mut c2[row_offset..row_offset + width],
                                revision,
                            );
                        }
                    }
                }
                // PixelFormat is #[non_exhaustive] so downstream crates need this arm,
                // but within this crate all variants are handled above.
                #[allow(unreachable_patterns)]
                other => panic!(
                    "zensim: unsupported pixel format {:?} in XYB conversion",
                    other
                ),
            }

            // Spread rows from logical width to padded width (bottom-to-top for overlap safety)
            if pad_count > 0 {
                for plane in [&mut *c0, &mut *c1, &mut *c2] {
                    for y in (0..rows).rev() {
                        let src_start = y * width;
                        let dst_start = y * padded_width;
                        // Shift row data to padded position (right-to-left for overlap safety)
                        if dst_start != src_start {
                            for x in (0..width).rev() {
                                plane[dst_start + x] = plane[src_start + x];
                            }
                        }
                        // Fill padding columns with mirror-reflected values
                        for (i, &mx) in mirror_offsets.iter().enumerate() {
                            plane[dst_start + width + i] = plane[dst_start + mx];
                        }
                    }
                }
            }
            pace.step(rows as u64)?;
            pace.finish().map_err(crate::ZensimError::from)
        };

    #[allow(clippy::redundant_closure)]
    {
        #[cfg(feature = "threads")]
        if parallel {
            p0_chunks
                .into_par_iter()
                .zip(p1_chunks)
                .zip(p2_chunks)
                .enumerate()
                .try_for_each(|args| process_chunk(args))?;
        } else {
            p0_chunks
                .into_iter()
                .zip(p1_chunks)
                .zip(p2_chunks)
                .enumerate()
                .try_for_each(|args| process_chunk(args))?;
        }
        #[cfg(not(feature = "threads"))]
        p0_chunks
            .into_iter()
            .zip(p1_chunks)
            .zip(p2_chunks)
            .enumerate()
            .try_for_each(|args| process_chunk(args))?;
    }
    Ok(())
}

/// Process one channel of one strip: blur, extract inner rows, accumulate features.
///
/// Three paths based on what features the channel needs:
/// 1. MSE only (no blur) — raw pixel differences
/// 2. SSIM channel (1-pass blur): fused H-blur → fused V-blur + all features
/// 3. Edge-only channel (1-pass blur): separate H-blur → fused V-blur + features
/// 4. Multi-pass blur fallback: separate blur + reduce (unchanged from original)
type ScaleMapCfg = (
    [bool; 3],
    [PixelFeatureWeights; 3],
    [PixelFeatureWeights; 3],
);

type StripMapTarget<'a> = ([Option<&'a mut [f32]>; 3], [PixelFeatureWeights; 2]);

#[allow(clippy::too_many_arguments)]
fn process_strip_channel(
    src_c: &[f32],
    dst_c: &[f32],
    width: usize,
    strip_h: usize,
    inner_start: usize,
    inner_h: usize,
    config: &ZensimConfig,
    c: usize,
    need_ssim: bool,
    need_edge: bool,
    bufs: &mut ScaleBuffers,
    accum: &mut ScaleAccumulators,
    mut diffmap: Option<StripMapTarget<'_>>,
) {
    // MSE-only path: no blur needed
    if !need_ssim && !need_edge {
        let inner_off = inner_start * width;
        let inner_n = inner_h * width;
        let inner_src = &src_c[inner_off..inner_off + inner_n];
        let inner_dst = &dst_c[inner_off..inner_off + inner_n];
        accum.mse[c] += sq_diff_sum(inner_src, inner_dst);
        return;
    }

    let stable = crate::ssim_form::effective_revision(
        config
            .formula_revision
            .unwrap_or_else(crate::ssim_form::active_revision),
    ) >= crate::feature_defs::FormulaRevision::Rev5;
    debug_assert!(
        !stable || config.blur_passes == 1,
        "canonical strip arithmetic requires a single blur pass"
    );

    // Fused path: 1-pass blur (the common case for scale 0).
    // d8/max and mu1/mu2 are now computed inline by the fused kernels.
    if config.blur_passes == 1 {
        let strip_acc;

        let dm_needs_edge = diffmap
            .as_ref()
            .is_some_and(|(m, pw)| m[0].is_some() && pw[0].needs_edge_mse());
        let dm_needs_hf = diffmap
            .as_ref()
            .is_some_and(|(m, pw)| m[0].is_some() && pw[0].needs_hf());
        let has_dir = diffmap
            .as_ref()
            .is_some_and(|(m, _)| m[1].is_some() || m[2].is_some());
        let store_sd = diffmap.as_ref().is_some_and(|(m, _)| m[0].is_some()) && need_ssim;
        let store_mu = dm_needs_edge || dm_needs_hf || has_dir;
        if need_ssim {
            // Fused H-blur: src,dst → 4 H-blurred planes in one pass
            crate::blur::fused_blur_h_ssim_at_revision(
                src_c,
                dst_c,
                &mut bufs.mu1,
                &mut bufs.mu2,
                &mut bufs.sigma1_sq,
                &mut bufs.sigma12,
                width,
                strip_h,
                config.blur_radius,
                config
                    .formula_revision
                    .unwrap_or_else(crate::ssim_form::active_revision),
            );

            // Fused V-blur + ALL feature extraction
            // mu1/mu2 outputs go to mask/mul_buf (mu1/mu2 still hold H-blurred values)
            // sd_out goes to temp_blur (only used when store_sd=true, extracted before
            // extended features which also need temp_blur for blurs)
            strip_acc = fused_vblur_features_ssim(
                &bufs.mu1,
                &bufs.mu2,
                &bufs.sigma1_sq,
                &bufs.sigma12,
                src_c,
                dst_c,
                width,
                strip_h,
                inner_start,
                inner_h,
                config.blur_radius,
                &mut bufs.mask,
                &mut bufs.mul_buf,
                store_mu,
                &mut bufs.temp_blur,
                store_sd,
                // v1's own strip path keeps deriving `sigma1_sq`/`sigma12`
                // with `box_blur_v_from_copy` below (it reuses those very
                // buffers as the H-planes first, so it cannot take the
                // side-output) — the folded pool replay is the only caller
                // that does.
                &mut [],
                &mut [],
                false,
                crate::fused::FusedWork {
                    revision: config.formula_revision,
                    local_only: config.local_only,
                    omit_edges: config.omit_edges,
                    ..Default::default()
                },
            );
            // Accumulate weighted features into diffmap before extended features
            // overwrites temp_blur. Inner rows are at inner_start..inner_start+inner_h
            // in strip-local coordinates.
            //
            // When edge/MSE is enabled, mu1 is in bufs.mask and mu2 is in bufs.mul_buf
            // (written by fused kernel when store_mu=true, not yet swapped).
            if let Some(([dm, det, art], [pw, dp])) = &mut diffmap {
                let off = inner_start * width;
                let n = inner_h * width;
                let (s, d) = (&src_c[off..off + n], &dst_c[off..off + n]);
                let (m1, m2) = (&bufs.mask[off..off + n], &bufs.mul_buf[off..off + n]);
                if let Some(dm) = dm.as_deref_mut() {
                    let dm = &mut dm[..n];
                    if dm_needs_edge {
                        let sd = &bufs.temp_blur[off..off + n];
                        diffmap_accum_edge_mse(
                            dm,
                            sd,
                            s,
                            d,
                            m1,
                            m2,
                            [pw.ssim, pw.art, pw.det, pw.mse],
                        );
                    } else {
                        diffmap_accum_ssim(dm, &bufs.temp_blur, off, pw.ssim);
                    }
                    if dm_needs_hf {
                        diffmap_accum_hf(dm, s, d, m1, m2, [pw.hf_loss, pw.hf_mag, pw.hf_gain]);
                    }
                }
                let det_w = [dp.det + dp.hf_loss, dp.hf_mag, 0.0];
                if let Some(out) = det.as_deref_mut()
                    && (det_w[0] != 0.0 || det_w[1] != 0.0)
                {
                    diffmap_accum_dir(&mut out[..n], s, d, m1, m2, det_w);
                }
                let art_w = dp.art + dp.hf_gain;
                if let Some(out) = art.as_deref_mut()
                    && art_w != 0.0
                {
                    diffmap_accum_dir(&mut out[..n], s, d, m1, m2, [0.0, 0.0, art_w]);
                }
            }

            accum.ssim_d[c] += strip_acc.ssim_d;
            accum.ssim_d4[c] += strip_acc.ssim_d4;
            accum.ssim_d2[c] += strip_acc.ssim_d2;
        } else {
            // Edge-only: fused H-blur for mu1/mu2, then fused V-blur
            fused_blur_h_mu(
                src_c,
                dst_c,
                &mut bufs.mu1,
                &mut bufs.mu2,
                width,
                strip_h,
                config.blur_radius,
            );

            strip_acc = fused_vblur_features_edge(
                &bufs.mu1,
                &bufs.mu2,
                src_c,
                dst_c,
                width,
                strip_h,
                inner_start,
                inner_h,
                config.blur_radius,
                &mut bufs.mask,
                &mut bufs.mul_buf,
                false,
                config.revision(),
            );
        }

        // Accumulate basic features
        accum.edge_art[c] += strip_acc.edge_art;
        accum.edge_art4[c] += strip_acc.edge_art4;
        accum.edge_art2[c] += strip_acc.edge_art2;
        accum.edge_det[c] += strip_acc.edge_det;
        accum.edge_det4[c] += strip_acc.edge_det4;
        accum.edge_det2[c] += strip_acc.edge_det2;
        accum.mse[c] += strip_acc.mse;
        accum.hf_sq_src[c] += strip_acc.hf_sq_src;
        accum.hf_sq_dst[c] += strip_acc.hf_sq_dst;
        accum.hf_abs_src[c] += strip_acc.hf_abs_src;
        accum.hf_abs_dst[c] += strip_acc.hf_abs_dst;

        // Extended: d8/max from fused kernel
        accum.ssim_d8[c] += strip_acc.ssim_d8;
        accum.ssim_max[c] = accum.ssim_max[c].max(strip_acc.ssim_max);
        accum.edge_art8[c] += strip_acc.edge_art8;
        accum.edge_art_max[c] = accum.edge_art_max[c].max(strip_acc.edge_art_max);
        accum.edge_det8[c] += strip_acc.edge_det8;
        accum.edge_det_max[c] = accum.edge_det_max[c].max(strip_acc.edge_det_max);

        return;
    }

    // Separate blur + reduce fallback
    let blur_fn = box_blur_1pass_into;

    blur_fn(
        src_c,
        &mut bufs.mu1,
        &mut bufs.temp_blur,
        width,
        strip_h,
        config.blur_radius,
    );
    blur_fn(
        dst_c,
        &mut bufs.mu2,
        &mut bufs.temp_blur,
        width,
        strip_h,
        config.blur_radius,
    );

    if need_ssim {
        sq_sum_into(src_c, dst_c, &mut bufs.mul_buf);
        blur_fn(
            &bufs.mul_buf,
            &mut bufs.sigma1_sq,
            &mut bufs.temp_blur,
            width,
            strip_h,
            config.blur_radius,
        );
        mul_into(src_c, dst_c, &mut bufs.mul_buf);
        blur_fn(
            &bufs.mul_buf,
            &mut bufs.sigma12,
            &mut bufs.temp_blur,
            width,
            strip_h,
            config.blur_radius,
        );
    }

    let inner_off = inner_start * width;
    let inner_n = inner_h * width;
    let inner_src = &src_c[inner_off..inner_off + inner_n];
    let inner_dst = &dst_c[inner_off..inner_off + inner_n];
    let inner_mu1 = &bufs.mu1[inner_off..inner_off + inner_n];
    let inner_mu2 = &bufs.mu2[inner_off..inner_off + inner_n];

    accum.mse[c] += sq_diff_sum(inner_src, inner_dst);

    if need_ssim {
        let inner_sig_sq = &bufs.sigma1_sq[inner_off..inner_off + inner_n];
        let inner_sig12 = &bufs.sigma12[inner_off..inner_off + inner_n];
        let (sum_d, sum_d4, sum_d2, sum_d8, max_d) =
            ssim_channel_extended(inner_mu1, inner_mu2, inner_sig_sq, inner_sig12);
        accum.ssim_d[c] += sum_d;
        accum.ssim_d4[c] += sum_d4;
        accum.ssim_d2[c] += sum_d2;
        accum.ssim_d8[c] += sum_d8;
        accum.ssim_max[c] = accum.ssim_max[c].max(max_d);
    }

    if need_edge {
        let (art, art4, det, det4, art2, det2, art8, det8, max_art, max_det) =
            edge_diff_channel_extended(inner_src, inner_dst, inner_mu1, inner_mu2);
        accum.edge_art[c] += art;
        accum.edge_art4[c] += art4;
        accum.edge_art2[c] += art2;
        accum.edge_art8[c] += art8;
        accum.edge_det[c] += det;
        accum.edge_det4[c] += det4;
        accum.edge_det2[c] += det2;
        accum.edge_det8[c] += det8;
        accum.edge_art_max[c] = accum.edge_art_max[c].max(max_art);
        accum.edge_det_max[c] = accum.edge_det_max[c].max(max_det);
    }

    accum.hf_sq_src[c] += sq_diff_sum(inner_src, inner_mu1);
    accum.hf_sq_dst[c] += sq_diff_sum(inner_dst, inner_mu2);
    accum.hf_abs_src[c] += abs_diff_sum(inner_src, inner_mu1);
    accum.hf_abs_dst[c] += abs_diff_sum(inner_dst, inner_mu2);
}

/// Process a scale using parallel band processing over pre-existing XYB planes.
///
/// Divides the image into horizontal bands, each processing sequential strips.
/// Each band runs on a separate thread via rayon.
#[allow(clippy::too_many_arguments)]
fn process_scale_bands(
    src_planes: [&[f32]; 3],
    dst_planes: [&[f32]; 3],
    width: usize,
    height: usize,
    config: &ZensimConfig,
    scale_idx: usize,
    weights: &[f64],
    diffmap_weights: Option<ScaleMapCfg>,
    stop: Option<&dyn enough::Stop>,
) -> (ScaleStats, [Option<Vec<f32>>; 3]) {
    let (accum, diffmap) = process_scale_bands_into_accum(
        src_planes,
        dst_planes,
        width,
        height,
        config,
        scale_idx,
        weights,
        diffmap_weights,
        None,
        None,
        stop,
    );
    (accum.finalize(4.0, config.formula_revision), diffmap)
}

/// Variant of [`process_scale_bands`] that returns the **raw**
/// [`ScaleAccumulators`] instead of the finalized [`ScaleStats`].
/// Used by the strip-aggregating pipeline: process N independent
/// Y-strips of the source image, merge each strip's accumulators
/// into a global per-scale accumulator, and finalize ONCE at the
/// end. Lets large (e.g., 80 MP) images run with bounded memory
/// without OOM.
///
/// `inner_y_filter`: when `Some((y0, y1))`, only rows in the half-open
/// range `[y0, y1)` of the input plane contribute to the accumulator.
/// Rows outside this range still get processed (their data feeds the
/// blur stencil for inner rows) but their feature values are dropped.
/// Used by the Y-strip aggregator to skip the strip's "outer margin"
/// rows so that only the strip's "inner" rows are counted — yielding
/// byte-exact equivalence to the full-image path on inner rows whose
/// blur stencil fits entirely inside the strip.
///
/// `outer_layout`: when `Some((outer_h, plane_offset))`, the band tiling
/// is computed against the OUTER plane height (`outer_h`), and each band
/// is mapped into the strip's local coords via `plane_offset` (the
/// strip's row 0 in outer/source coords at this scale). This makes the
/// strip's bands align byte-exactly with the full-image's bands — the
/// V-blur running sum within each band has the same init point and
/// advance count as the full-image path, eliminating f32-accumulator
/// history divergence at strip boundaries. For this to work, the strip
/// must extend at least `overlap` rows past every aligned band boundary
/// (i.e., `strip_margin >= blur_radius * blur_passes` at every scale).
fn process_scale_bands_into_accum(
    src_planes: [&[f32]; 3],
    dst_planes: [&[f32]; 3],
    width: usize,
    height: usize,
    config: &ZensimConfig,
    scale_idx: usize,
    weights: &[f64],
    diffmap_weights: Option<ScaleMapCfg>,
    inner_y_filter: Option<(usize, usize)>,
    outer_layout: Option<(usize, usize)>,
    // Cooperative cancellation (issue #48): checked once per band. A
    // fired token makes remaining bands return empty accumulators
    // immediately (in both the rayon and serial paths); the public entry
    // point converts the abandoned walk into `ZensimError::Cancelled`,
    // so the partial results are never observable.
    stop: Option<&dyn enough::Stop>,
) -> (ScaleAccumulators, [Option<Vec<f32>>; 3]) {
    let r = config.blur_radius;
    let passes = config.blur_passes as usize;
    let overlap = passes * r;
    let scale_active = active_channels(scale_idx, config.num_scales, config, weights);

    let (filter_y0, filter_y1) = match inner_y_filter {
        Some((y0, y1)) => (y0.min(height), y1.min(height)),
        None => (0, height),
    };

    // Outer layout for band tiling. When None, the bands tile against
    // the strip's local plane (the existing behavior). When Some, they
    // tile against the outer (full-image) plane and we map each band
    // into the strip's local coords.
    let (layout_h, plane_offset) = outer_layout.unwrap_or((height, 0));

    // Whether to RUN bands in parallel via rayon. This is separate from
    // the band LAYOUT computation: when called from a strip aggregator
    // that already runs strips in parallel, `config.allow_multithreading`
    // is `false` (to avoid rayon oversubscription), but we still want
    // bands to be LAID OUT as if the full-image processed with threads
    // — otherwise the strip's bands tile against a single-band layout
    // and break V-blur byte-exactness vs the full-image path.
    #[cfg(feature = "threads")]
    let run_parallel = config.allow_multithreading;
    let total_strips = layout_h.div_ceil(STRIP_INNER);
    // When outer_layout is provided, lay out bands as if a parallel
    // call were made on the FULL image; this keeps the per-band
    // V-blur init points byte-identical between the strip and full
    // paths. When outer_layout is None (the full path itself), the
    // existing semantics apply.
    // Band layout is part of the numerics contract: the strip path and the
    // full path must tile IDENTICAL bands, or their per-band V-blur init
    // points diverge (the 1e-6 strip-parity gate) — and a strip can only
    // honor band boundaries that fall inside its own overlap window, so
    // bands must never span strips. The layout is therefore GEOMETRY-ONLY:
    // one band per strip, on every path, regardless of thread count or the
    // `threads` feature. (The previous thread-count-derived layout equalled
    // band-per-strip whenever rayon had >= total_strips threads — i.e. on
    // every dev box — but silently broke parity on smaller machines, e.g.
    // the 3-core macos-latest runner, and made streaming numerics depend on
    // core count.) Execution parallelism stays a separate, rayon-scheduled
    // concern (`run_parallel`).
    let num_bands = total_strips.max(1);
    let strips_per_band = total_strips.div_ceil(num_bands);

    let max_strip_h = STRIP_INNER * strips_per_band + 2 * overlap;
    let max_strip_n = max_strip_h * width;

    // Strip's source-row range in outer coords:
    let strip_outer_y0 = plane_offset;
    let strip_outer_y1 = plane_offset + height;

    let process_band = |bufs: &mut ScaleBuffers, band_idx: usize| {
        // Cooperative cancellation: once the token fires, every remaining
        // band degenerates to an empty accumulator. The result is
        // discarded by the entry point's post-walk `check_stop`.
        if enough::Stop::should_stop(&stop) {
            return (ScaleAccumulators::new(), [None, None, None]);
        }
        // Band in OUTER (full-image) coords:
        let outer_band_first_y = (band_idx * strips_per_band * STRIP_INNER).min(layout_h);
        let outer_band_end_y = (((band_idx + 1) * strips_per_band) * STRIP_INNER).min(layout_h);
        // Skip bands that don't overlap the strip:
        if outer_band_end_y <= strip_outer_y0 || outer_band_first_y >= strip_outer_y1 {
            return (ScaleAccumulators::new(), [None, None, None]);
        }
        // Map band-inner to strip-local coords:
        let band_first_y = outer_band_first_y.saturating_sub(strip_outer_y0);
        let band_end_y = (outer_band_end_y - strip_outer_y0).min(height);

        if band_first_y >= band_end_y {
            return (ScaleAccumulators::new(), [None, None, None]);
        }

        let band_rows = band_end_y - band_first_y;
        let want = diffmap_weights.map_or([false; 3], |(w, _, _)| w);
        let mut band_dm = want.map(|w| w.then(|| vec![0.0f32; band_rows * width]));

        let mut accum = ScaleAccumulators::new();
        // bufs is provided externally (per-rayon-worker via map_init);
        // first use grows to max_strip_n; subsequent uses reuse the
        // existing allocation. Eliminates the per-band ScaleBuffers::new
        // memset overhead (~9 % of wall time at 1080p pre-opt).
        bufs.ensure_capacity(max_strip_n);

        // We iterate through the band's source-row inner positions in
        // OUTER coordinates, advancing by STRIP_INNER. Each inner chunk
        // is mapped to strip-local coords for the V-blur kernel.
        let mut outer_y = outer_band_first_y.max(strip_outer_y0);
        while outer_y < outer_band_end_y.min(strip_outer_y1) {
            let outer_inner_end = (outer_y + STRIP_INNER)
                .min(outer_band_end_y)
                .min(strip_outer_y1);
            let inner_h_full = outer_inner_end - outer_y;

            // Strip-local mapping for THIS sub-strip's processing:
            let strip_local_inner_y = outer_y - strip_outer_y0;
            let strip_local_inner_end = outer_inner_end - strip_outer_y0;

            // Overlap reads in OUTER coords (consistent with full-image
            // path's band behavior). Mirror-clamp against the OUTER
            // plane bounds, NOT the strip bounds — this is what makes
            // the V-blur running-sum init point match the full-image
            // path.
            let outer_strip_top = outer_y.saturating_sub(overlap);
            let outer_strip_bot = (outer_inner_end + overlap).min(layout_h);

            // For the strip's V-blur kernel, the overlap reads must
            // land within the strip's data. This requires
            // `strip_margin >= overlap` at every scale.
            //
            // If `outer_strip_top < strip_outer_y0`, the strip doesn't
            // contain those rows — that's OK for the FIRST strip
            // (strip_outer_y0 == 0, so saturating_sub gives the same
            // mirror behavior as full-image path at image top). For
            // interior strips, this is a precondition violation.
            //
            // Similarly at the bottom.
            let strip_top = outer_strip_top.saturating_sub(strip_outer_y0);
            let strip_bot = (outer_strip_bot - strip_outer_y0).min(height);
            let strip_h = strip_bot - strip_top;
            let inner_start_full = strip_local_inner_y - strip_top;

            let strip_n = width * strip_h;
            bufs.resize(strip_n);

            // Apply the inner_y_filter: only rows in [filter_y0, filter_y1)
            // of the plane contribute to the accumulator. We process the
            // full band-inner range so the blur stencil is correct, but
            // hand the kernel a clipped (inner_start, inner_h) so it
            // skips accumulation outside the filter.
            let acc_y0 = strip_local_inner_y.max(filter_y0);
            let acc_y1 = strip_local_inner_end.min(filter_y1);
            if acc_y0 >= acc_y1 {
                // Entire band-inner is outside the filter — skip.
                outer_y = outer_inner_end;
                continue;
            }
            let inner_start = acc_y0 - strip_top;
            let inner_h = acc_y1 - acc_y0;
            // Sanity: inner_start..inner_start+inner_h must lie within
            // the band-inner and within [0..strip_h].
            debug_assert!(inner_start >= inner_start_full);
            debug_assert!(inner_start + inner_h <= inner_start_full + inner_h_full);
            debug_assert!(inner_start + inner_h <= strip_h);
            let _ = (inner_start_full, inner_h_full);

            accum.n += inner_h * width;

            // Diffmap slice for the accumulated rows (band-local offset).
            // The diffmap is allocated for the full band, so we offset
            // into it by (acc_y0 - band_first_y) rows.
            let dm_start = (acc_y0 - band_first_y) * width;
            let dm_n = inner_h * width;

            for entry in &scale_active {
                let Some((c, need_ssim, need_edge)) = *entry else {
                    continue;
                };
                let dm_info = diffmap_weights
                    .filter(|_| need_ssim)
                    .map(|(_, dm_w, dir_w)| {
                        let slices = band_dm
                            .each_mut()
                            .map(|b| b.as_mut().map(|v| &mut v[dm_start..dm_start + dm_n]));
                        (slices, [dm_w[c], dir_w[c]])
                    });
                process_strip_channel(
                    &src_planes[c][strip_top * width..strip_bot * width],
                    &dst_planes[c][strip_top * width..strip_bot * width],
                    width,
                    strip_h,
                    inner_start,
                    inner_h,
                    config,
                    c,
                    need_ssim,
                    need_edge,
                    bufs,
                    &mut accum,
                    dm_info,
                );
            }

            outer_y = outer_inner_end;
        }

        (accum, band_dm)
    };

    let band_results: Vec<_> = {
        // Per-rayon-worker scratch — first band on each worker grows
        // ScaleBuffers to max_strip_n; subsequent bands reuse with
        // zero memset cost. Eliminates the ~9 % wall-time spent in
        // __memset_avx512_unaligned_erms on 1080p strip path
        // (post-AVX-512 profile, this was the largest non-SIMD hotspot).
        let init_bufs = || ScaleBuffers::empty();

        #[cfg(feature = "threads")]
        if run_parallel {
            use rayon::prelude::*;
            (0..num_bands)
                .into_par_iter()
                .map_init(init_bufs, |bufs, i| process_band(bufs, i))
                .collect()
        } else {
            let mut bufs = init_bufs();
            (0..num_bands).map(|i| process_band(&mut bufs, i)).collect()
        }
        #[cfg(not(feature = "threads"))]
        {
            let mut bufs = init_bufs();
            (0..num_bands).map(|i| process_band(&mut bufs, i)).collect()
        }
    };

    let mut accum = ScaleAccumulators::new();
    let want = diffmap_weights.map_or([false; 3], |(w, _, _)| w);
    let mut diffmap = want.map(|w| w.then(|| Vec::with_capacity(width * height)));
    for (band_accum, bms) in band_results {
        accum.merge(&band_accum);
        for (dst, src) in diffmap.iter_mut().zip(bms) {
            if let (Some(d), Some(s)) = (dst, src) {
                d.extend_from_slice(&s);
            }
        }
    }
    if enough::Stop::should_stop(&stop) {
        diffmap = [None, None, None];
    }
    (accum, diffmap)
}

/// Reusable scratch buffers for [`crate::Zensim::compute_with_ref_into`].
///
/// Designed for encoder quantization loops that call `compute_with_ref` many
/// times against the same precomputed reference. Holds the distorted-side
/// XYB plane allocation across calls so it isn't freed and reallocated each
/// iteration.
///
/// At 1920×1080 the per-call dst plane allocation is ~25 MB; at 3840×2160
/// it is ~99 MB. Reusing the allocation skips the kernel page-fault commit
/// on subsequent calls.
#[derive(Default)]
pub struct ZensimScratch {
    pub(crate) dst_planes: [Vec<f32>; 3],
    /// The FOLD engine's per-compare buffers, held across calls for exactly
    /// the same reason `dst_planes` is (fold-MT lane).
    ///
    /// The fold-engine lane measured its ref-cached form saving 7–9 % against
    /// buffered's 14–20 % and named the cause: `compute_fold_backed_with_ref`
    /// built a fresh [`crate::feature_v2::V2Scratch`] per compare, so every
    /// call re-paid the first-touch page-fault commit on three
    /// `ScratchV2Strip` sets (15 planes each, `width × (STRIP_ROWS + 2·HALO_P)`
    /// elements — ~61 MB at 2304 wide) plus the producer's rolling-plane pool.
    /// Keeping it here closes that gap without a new public type: this is a
    /// private field on the scratch the ref-loop API already takes.
    ///
    /// Cannot affect a byte: `V2Scratch` is buffer storage that every kernel
    /// fully overwrites before reading, which
    /// `fold_ref_scratch_reuse_is_bit_identical` pins by comparing a reused
    /// scratch against a fresh one across a run of compares.
    pub(crate) v2: crate::feature_v2::V2Scratch,
    pub(crate) b_scratch: crate::moments2::WarmBScratch,
}

impl ZensimScratch {
    /// Create an empty scratch. The first call to `compute_with_ref_into`
    /// will allocate buffers sized for the distorted image; subsequent
    /// calls grow the buffers if necessary or reuse them in place.
    pub fn new() -> Self {
        Self::default()
    }
}

/// Pre-computed reference image data for batch comparison against multiple distorted images.
///
/// Caches the reference image's XYB color-space planes and downscale pyramid so that
/// sRGB→XYB conversion and pyramid construction happen once, not once per distorted image.
/// At 4K this saves ~25% per comparison; at 8K, ~34%. Breaks even at 3-7 distorted
/// images per reference depending on resolution.
///
/// # Memory
///
/// Holds 3 f32 planes at each pyramid scale (4 scales by default).
/// Total ≈ `width × height × 4 bytes × 3 channels × 1.33` (geometric sum of pyramid).
/// For a 3840×2160 image: ~133 MB. For 7680×4320: ~532 MB.
///
/// Created via [`Zensim::precompute_reference`](crate::Zensim::precompute_reference).
/// One level of a materialised XYB pyramid: 3 planes at that level's exact
/// `(width, height)`. Named so the ref-cached fold feed can pass a
/// `&[XybPyramidLevel]` without re-spelling the tuple at every boundary
/// (fold-engine lane, stage 3).
pub(crate) type XybPyramidLevel = ([Vec<f32>; 3], usize, usize);

pub struct PrecomputedReference {
    pub(crate) hdr: Option<crate::HdrEncoding>,
    pub(crate) formula_revision: crate::feature_defs::FormulaRevision,
    pub(crate) scales: Vec<([Vec<f32>; 3], usize, usize)>,
    pub(crate) b_ref: Option<Box<crate::moments2::WarmRefMoments2>>,
    // INVARIANT: scales[i].0[0..3].len() == scales[i].1 * scales[i].2
    // (padded_width × height per plane). Enforced at construction.
    // Both PrecomputedReference and PrecomputedReferenceView rely on this.
    /// Reference image width in pixels (unpadded). Used to validate that
    /// distorted images passed to `compute_with_ref*` match the dimensions
    /// the precomputed pyramid was built for.
    pub(crate) ref_width: usize,
    /// Reference image height in pixels.
    pub(crate) ref_height: usize,
}

impl PrecomputedReference {
    /// Reference image width in pixels (the unpadded width passed at construction).
    ///
    /// Distorted images compared against this reference via
    /// [`Zensim::compute_with_ref`](crate::Zensim::compute_with_ref) and friends
    /// must match this width exactly; otherwise the call returns
    /// [`ZensimError::DimensionMismatch`](crate::ZensimError::DimensionMismatch).
    pub fn width(&self) -> usize {
        self.ref_width
    }

    /// Reference image height in pixels.
    ///
    /// See [`width`](Self::width) for the matching contract on distorted images.
    pub fn height(&self) -> usize {
        self.ref_height
    }

    #[cfg(any(feature = "training", all(test, feature = "legacy-models")))]
    pub(crate) fn new(
        source: &impl ImageSource,
        num_scales: usize,
        parallel: bool,
        revision: crate::feature_defs::FormulaRevision,
    ) -> Self {
        // Sub-64px sources can't form the 4-scale pyramid; reflect-pad to the
        // minimum (matching the buffered `compute_with_config_inner` path) so the
        // reference holds 4 genuinely-computed scales. The contract dims
        // (`ref_width`/`ref_height`) stay the ORIGINAL size so `compute_with_ref*`
        // still validates the distorted image against the caller's dimensions.
        let (orig_w, orig_h) = (source.width(), source.height());
        if crate::metric::needs_pyramid_pad(orig_w, orig_h, num_scales) {
            let padded = crate::metric::reflect_pad_for_scales(source, num_scales);
            let mut r = Self::new_inner(&padded, num_scales, parallel, revision);
            r.ref_width = orig_w;
            r.ref_height = orig_h;
            r
        } else {
            Self::new_inner(source, num_scales, parallel, revision)
        }
    }

    pub(crate) fn new_pulse(
        source: &impl ImageSource,
        num_scales: usize,
        parallel: bool,
        revision: crate::feature_defs::FormulaRevision,
        pulse: &dyn how_far::Pulse,
    ) -> Result<Self, crate::ZensimError> {
        use how_far::{Complete, Paced, PhaseSpec, Total};
        if crate::metric::needs_pyramid_pad(source.width(), source.height(), num_scales) {
            let padded = crate::metric::reflect_pad_for_scales(source, num_scales);
            return Self::new_pulse(&padded, num_scales, parallel, revision, pulse)
                .map(|r| r.with_ref_dims(source.width(), source.height()));
        }
        let width = source.width();
        let height = source.height();
        let padded = pyramid_plane_stride(width);
        let mut dims = Vec::new();
        let (mut w, mut h) = (padded, height);
        for _ in 0..num_scales {
            if w < 8 || h < 8 {
                break;
            }
            dims.push((w, h));
            w = revision.pyramid_half(w);
            h = revision.pyramid_half(h);
        }
        let mut stages = Stages::new(
            pulse,
            &[
                PhaseSpec::new("reference color rows", 1, Total::Exact(height as u64)),
                PhaseSpec::new(
                    "reference pyramid scales",
                    1,
                    Total::Exact(dims.len().saturating_sub(1) as u64),
                ),
            ],
        );
        let result = (|| {
            let mut scales: Vec<XybPyramidLevel> = dims
                .iter()
                .map(|&(w, h)| (std::array::from_fn(|_| vec![0.0; w * h]), w, h))
                .collect();
            stages.run(|p| {
                convert_source_into_pulse(source, &mut scales[0].0, padded, parallel, revision, p)
            })?;
            stages.run(|p| {
                let mut pace = Paced::new(p, 1);
                pace.check()?;
                for i in 1..scales.len() {
                    let (lo, hi) = scales.split_at_mut(i);
                    let (planes, w, h) = &mut hi[0];
                    let previous = &lo[i - 1];
                    downscale_reference_planes(&previous.0, previous.1, planes, *w, *h, parallel);
                    pace.step(1)?;
                }
                pace.finish().map_err(crate::ZensimError::from)
            })?;
            Ok(Self {
                hdr: None,
                formula_revision: revision,
                scales,
                b_ref: None,
                ref_width: width,
                ref_height: height,
            })
        })();
        stages.complete(result)
    }

    #[cfg(any(feature = "training", all(test, feature = "legacy-models")))]
    fn new_inner(
        source: &impl ImageSource,
        num_scales: usize,
        parallel: bool,
        revision: crate::feature_defs::FormulaRevision,
    ) -> Self {
        let width = source.width();
        let height = source.height();
        let padded_width = pyramid_plane_stride(width);
        Self::build_from_dims(
            num_scales,
            padded_width,
            height,
            parallel,
            revision,
            |scale0| {
                convert_source_to_xyb_into(source, scale0, padded_width, parallel, revision);
            },
        )
        .with_ref_dims(width, height)
    }

    /// Allocate scale buffers up front and fill them via `fill_scale0`, then
    /// downscale level by level. This avoids the working-buffer + clone
    /// pattern (which at 4K cost 99 MB of throwaway alloc + 4 clones totalling
    /// 131 MB of memcpy and a blocking munmap on drop).
    fn build_from_dims(
        num_scales: usize,
        padded_width: usize,
        height: usize,
        #[allow(unused_variables)] parallel: bool,
        revision: crate::feature_defs::FormulaRevision,
        fill_scale0: impl FnOnce(&mut [Vec<f32>; 3]),
    ) -> Self {
        // Compute scale dimensions up front (powers-of-2 down)
        let mut dims = Vec::with_capacity(num_scales);
        let mut w = padded_width;
        let mut h = height;
        for _ in 0..num_scales {
            if w < 8 || h < 8 {
                break;
            }
            dims.push((w, h));
            w = revision.pyramid_half(w);
            h = revision.pyramid_half(h);
        }

        // Allocate ALL scale buffers up front. vec![0.0; n] hits the calloc
        // fast path (zero-COW pages on Linux), so this is cheap even for the
        // total 132 MB working set at 4K.
        let mut scales: Vec<([Vec<f32>; 3], usize, usize)> = dims
            .iter()
            .map(|&(sw, sh)| {
                let n = sw * sh;
                ([vec![0.0; n], vec![0.0; n], vec![0.0; n]], sw, sh)
            })
            .collect();

        // Fill scale 0 directly from the caller (no working buffer).
        fill_scale0(&mut scales[0].0);

        // Downscale scale[i-1] -> scale[i] out of place. We need the previous
        // scale's data to remain owned, so use the _into variant.
        for i in 1..scales.len() {
            let prev_w = scales[i - 1].1;
            let (new_w, new_h) = (scales[i].1, scales[i].2);
            let (lo, hi) = scales.split_at_mut(i);
            let src = &lo[i - 1].0;
            let dst = &mut hi[0].0;
            downscale_reference_planes(src, prev_w, dst, new_w, new_h, parallel);
        }

        Self {
            hdr: None,
            formula_revision: revision,
            scales,
            b_ref: None,
            ref_width: 0,
            ref_height: 0,
        }
    }

    pub(crate) fn from_b_ref(
        warm: crate::moments2::WarmRefMoments2,
        width: usize,
        height: usize,
        revision: crate::feature_defs::FormulaRevision,
    ) -> Self {
        Self {
            hdr: warm.encoding(),
            formula_revision: revision,
            scales: Vec::new(),
            b_ref: Some(Box::new(warm)),
            ref_width: width,
            ref_height: height,
        }
    }

    /// Set the unpadded reference dimensions on a freshly-built pyramid.
    ///
    /// Internal — chained from each public constructor so callers see the
    /// dimensions they passed in, not the padded width.
    fn with_ref_dims(mut self, width: usize, height: usize) -> Self {
        self.ref_width = width;
        self.ref_height = height;
        self
    }

    /// Build a precomputed reference from planar linear RGB f32 data.
    ///
    /// `planes` are `[R, G, B]`, with `width` visible samples per row.
    /// `stride` is the number of f32 elements per row (may be larger than `width`
    /// for padded buffers). Converts to positive XYB internally.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn from_linear_planar(
        planes: [&[f32]; 3],
        width: usize,
        height: usize,
        stride: usize,
        num_scales: usize,
        parallel: bool,
        revision: crate::feature_defs::FormulaRevision,
    ) -> Self {
        // Sub-64px planar sources can't form the 4-scale pyramid; reflect-pad
        // the LINEAR planes to the minimum — the planar analogue of
        // [`Self::new`]'s ImageSource branch (linear→XYB is pointwise, so
        // padding before conversion equals converting reflect-padded input).
        // The contract dims stay the ORIGINAL size, matching `Self::new`.
        // Without this branch, ≤63px planar precompute panicked in the
        // mean-offset pass (found via jxl-encoder's cpu_zensim_* 32² tests,
        // 2026-07-29; present since the entry point was added).
        {
            use crate::metric::{MIN_PYRAMID_DIM, reflect_index};
            if width > 0 && height > 0 && (width < MIN_PYRAMID_DIM || height < MIN_PYRAMID_DIM) {
                let bw = width.max(MIN_PYRAMID_DIM);
                let bh = height.max(MIN_PYRAMID_DIM);
                let padded: [Vec<f32>; 3] = std::array::from_fn(|c| {
                    let src = planes[c];
                    let mut out = vec![0.0f32; bw * bh];
                    for y in 0..bh {
                        let sy = reflect_index(y, height);
                        for x in 0..bw {
                            out[y * bw + x] = src[sy * stride + reflect_index(x, width)];
                        }
                    }
                    out
                });
                let padded_refs: [&[f32]; 3] = [&padded[0], &padded[1], &padded[2]];
                let padded_width = pyramid_plane_stride(bw);
                return Self::build_from_dims(
                    num_scales,
                    padded_width,
                    bh,
                    parallel,
                    revision,
                    |scale0| {
                        convert_linear_planar_to_xyb_into(
                            padded_refs,
                            bw,
                            bh,
                            bw,
                            padded_width,
                            scale0,
                            revision,
                        );
                    },
                )
                .with_ref_dims(width, height);
            }
        }
        let padded_width = pyramid_plane_stride(width);
        Self::build_from_dims(
            num_scales,
            padded_width,
            height,
            parallel,
            revision,
            |scale0| {
                convert_linear_planar_to_xyb_into(
                    planes,
                    width,
                    height,
                    stride,
                    padded_width,
                    scale0,
                    revision,
                );
            },
        )
        .with_ref_dims(width, height)
    }
}

/// Trait the strip kernel uses to access an arbitrary multi-scale
/// reference pyramid — either an owned [`PrecomputedReference`] or a
/// borrowed [`PrecomputedReferenceView`].
///
/// Returning planes as `[&[f32]; 3]` lets both owned (Vec-backed) and
/// borrowed (slice-backed) representations satisfy the same kernel
/// signature without copies.
pub(crate) trait MultiScaleRef {
    fn num_scales(&self) -> usize;
    /// `(planes, padded_width, height)` at the given scale.
    fn scale(&self, idx: usize) -> ([&[f32]; 3], usize, usize);
}

impl MultiScaleRef for PrecomputedReference {
    #[inline]
    fn num_scales(&self) -> usize {
        self.scales.len()
    }
    #[inline]
    fn scale(&self, idx: usize) -> ([&[f32]; 3], usize, usize) {
        let (planes, w, h) = &self.scales[idx];
        ([&planes[0], &planes[1], &planes[2]], *w, *h)
    }
}

/// Convert planar linear RGB f32 to padded positive-XYB planes.
///
/// `planes` are `[R, G, B]` with `stride` elements per row.
/// Output is `[Vec<f32>; 3]` with `padded_width` elements per row,
/// mirror-padded for SIMD alignment.
pub(crate) fn convert_linear_planar_to_xyb(
    planes: [&[f32]; 3],
    width: usize,
    height: usize,
    stride: usize,
    padded_width: usize,
    revision: crate::feature_defs::FormulaRevision,
) -> [Vec<f32>; 3] {
    let n = padded_width * height;
    let mut out: [Vec<f32>; 3] = std::array::from_fn(|_| vec![0.0f32; n]);
    convert_linear_planar_to_xyb_into(
        planes,
        width,
        height,
        stride,
        padded_width,
        &mut out,
        revision,
    );
    out
}

/// Like [`convert_linear_planar_to_xyb`] but writes into pre-allocated planes
/// (each at least `padded_width * height` elements).
pub(crate) fn convert_linear_planar_to_xyb_into(
    planes: [&[f32]; 3],
    width: usize,
    height: usize,
    stride: usize,
    padded_width: usize,
    out: &mut [Vec<f32>; 3],
    revision: crate::feature_defs::FormulaRevision,
) {
    use crate::color::linear_to_positive_xyb_planar_into;

    // Pack planar → interleaved [f32; 3] per row, then convert to XYB.
    // The per-row buffer fits in L1 cache (~12KB for 1024px).
    let mut rgb_row: Vec<[f32; 3]> = vec![[0.0; 3]; width];

    // Destructure for independent mutable borrows
    let [ref mut o0, ref mut o1, ref mut o2] = *out;

    for y in 0..height {
        let row_off = y * stride;
        for x in 0..width {
            // Clamp to [0, 1]: lossy reconstruction can produce out-of-range
            // linear RGB (negative from quantization error near black, >1 from
            // gaborish overshoot). A display clamps to its gamut, so the clamped
            // values are what the viewer actually sees — measuring error on
            // unclamped values would report differences that aren't perceptible.
            rgb_row[x] = [
                planes[0][row_off + x].clamp(0.0, 1.0),
                planes[1][row_off + x].clamp(0.0, 1.0),
                planes[2][row_off + x].clamp(0.0, 1.0),
            ];
        }
        let out_off = y * padded_width;
        linear_to_positive_xyb_planar_into(
            &rgb_row[..width],
            &mut o0[out_off..out_off + width],
            &mut o1[out_off..out_off + width],
            &mut o2[out_off..out_off + width],
            revision,
        );
    }

    // Mirror-pad columns
    let pad_count = padded_width - width;
    if pad_count > 0 {
        let period = 2 * (width - 1).max(1);
        let mirror_offsets: Vec<usize> = (0..pad_count)
            .map(|i| {
                let m = (width + i) % period;
                if m < width { m } else { period - m }
            })
            .collect();

        for y in 0..height {
            let row_off = y * padded_width;
            for (i, &src_x) in mirror_offsets.iter().enumerate() {
                o0[row_off + width + i] = o0[row_off + src_x];
                o1[row_off + width + i] = o1[row_off + src_x];
                o2[row_off + width + i] = o2[row_off + src_x];
            }
        }
    }
}

/// Streaming multi-scale stats using a precomputed reference.
///
/// Only converts the distorted image to XYB and downscales it between scales.
/// Reference planes are borrowed from the precomputed data.
#[cfg(any(feature = "training", all(test, feature = "legacy-models")))]
pub(crate) fn compute_multiscale_stats_streaming_with_ref(
    precomputed: &PrecomputedReference,
    distorted: &impl ImageSource,
    config: &ZensimConfig,
    weights: &[f64],
    stop: Option<&dyn enough::Stop>,
) -> (Vec<ScaleStats>, [f64; 3]) {
    let width = distorted.width();
    let height = distorted.height();
    let padded_width = pyramid_plane_stride(width);
    let n = padded_width * height;
    let mut dst_planes: [Vec<f32>; 3] = std::array::from_fn(|_| vec![0.0f32; n]);
    let result = compute_multiscale_stats_streaming_with_ref_borrowed(
        precomputed,
        distorted,
        &mut dst_planes,
        config,
        weights,
        stop,
    );
    #[cfg(feature = "threads")]
    dealloc_planes(dst_planes, None);
    #[cfg(not(feature = "threads"))]
    drop(dst_planes);
    result
}

/// Like [`compute_multiscale_stats_streaming_with_ref`] but borrows
/// `dst_planes` from the caller. The Vecs are resized to `padded_width *
/// height` (preserving capacity if it already fits) and reused — no
/// per-call allocation. After return they hold the smallest-scale data.
#[cfg(any(feature = "training", all(test, feature = "legacy-models")))]
pub(crate) fn compute_multiscale_stats_streaming_with_ref_borrowed(
    precomputed: &PrecomputedReference,
    distorted: &impl ImageSource,
    dst_planes: &mut [Vec<f32>; 3],
    config: &ZensimConfig,
    weights: &[f64],
    stop: Option<&dyn enough::Stop>,
) -> (Vec<ScaleStats>, [f64; 3]) {
    let (accums, offset_sums, pixel_count) = compute_multiscale_accums_streaming_with_ref_borrowed(
        precomputed,
        distorted,
        dst_planes,
        config,
        weights,
        None,
        None,
        stop,
    );
    let stats: Vec<ScaleStats> = accums
        .iter()
        .map(|a| a.finalize(4.0, config.formula_revision))
        .collect();
    let mean_offset = if pixel_count == 0 {
        [0.0; 3]
    } else {
        let inv = 1.0 / pixel_count as f64;
        [
            offset_sums[0] * inv,
            offset_sums[1] * inv,
            offset_sums[2] * inv,
        ]
    };
    (stats, mean_offset)
}

pub(crate) fn compute_stats_with_ref_pulse(
    precomputed: &PrecomputedReference,
    distorted: &impl ImageSource,
    dst_planes: &mut [Vec<f32>; 3],
    config: &ZensimConfig,
    weights: &[f64],
    pulse: &dyn how_far::Pulse,
) -> Result<(Vec<ScaleStats>, [f64; 3]), crate::ZensimError> {
    crate::progress::stage(
        pulse,
        "candidate pyramid scales",
        config.num_scales.min(precomputed.scales.len()) as u64,
        |p| {
            let latched = crate::progress::Latched::new(p);
            enough::Stop::check(&latched)?;
            let (accums, sums, count) = compute_multiscale_accums_observed(
                precomputed,
                distorted,
                dst_planes,
                config,
                weights,
                None,
                None,
                if p.live().is_some() {
                    Some(&latched)
                } else {
                    None
                },
                Some(&latched),
            );
            enough::Stop::check(&latched)?;
            let stats = accums
                .iter()
                .map(|a| a.finalize(4.0, config.formula_revision))
                .collect();
            let mean = if count == 0 {
                [0.0; 3]
            } else {
                sums.map(|v| v * (1.0 / count as f64))
            };
            Ok((stats, mean))
        },
    )
}

/// **Raw-accumulator** variant: returns per-scale [`ScaleAccumulators`]
/// (un-finalized) + mean_offset numerator sums + pixel count, instead of
/// finalized [`ScaleStats`] + means. Used by
/// [`compute_multiscale_stats_streaming_strips`] to merge accumulators
/// across strips before a single finalize pass — eliminates the
/// per-strip finalize+re-pool precision loss.
///
/// `inner_y_filter`: when `Some((y0, y1))`, only rows in the half-open
/// range `[y0, y1)` of the SCALE-0 plane contribute to the per-scale
/// accumulators. At each pyramid level the filter is halved (with
/// half-open semantics) — so the same SOURCE-coordinate inner rows
/// are accumulated at every scale. The filter range MUST be aligned
/// to `2^(num_scales-1)` for byte-exact equivalence (otherwise the
/// pyramid downscale at strip boundaries will produce a different
/// row count than the full-image path). Returns the mean-offset SUMS
/// computed over the filter range only; if `inner_y_filter` is `None`,
/// the entire plane contributes (matching the non-streaming path).
#[cfg(any(feature = "training", all(test, feature = "legacy-models")))]
pub(crate) fn compute_multiscale_accums_streaming_with_ref_borrowed<R: MultiScaleRef>(
    precomputed: &R,
    distorted: &impl ImageSource,
    dst_planes: &mut [Vec<f32>; 3],
    config: &ZensimConfig,
    weights: &[f64],
    inner_y_filter: Option<(usize, usize)>,
    outer_layout_scale_0: Option<(usize, usize)>,
    stop: Option<&dyn enough::Stop>,
) -> (Vec<ScaleAccumulators>, [f64; 3], usize) {
    compute_multiscale_accums_observed(
        precomputed,
        distorted,
        dst_planes,
        config,
        weights,
        inner_y_filter,
        outer_layout_scale_0,
        stop,
        None,
    )
}

pub(crate) fn compute_multiscale_accums_observed<R: MultiScaleRef>(
    precomputed: &R,
    distorted: &impl ImageSource,
    dst_planes: &mut [Vec<f32>; 3],
    config: &ZensimConfig,
    weights: &[f64],
    inner_y_filter: Option<(usize, usize)>,
    outer_layout_scale_0: Option<(usize, usize)>,
    stop: Option<&dyn enough::Stop>,
    pulse: Option<&dyn how_far::Pulse>,
) -> (Vec<ScaleAccumulators>, [f64; 3], usize) {
    let width = distorted.width();
    let height = distorted.height();
    let padded_width = pyramid_plane_stride(width);
    let num_scales = config.num_scales.min(precomputed.num_scales());
    let parallel = config.allow_multithreading;
    let n = padded_width * height;

    for p in dst_planes.iter_mut() {
        if p.len() < n {
            p.resize(n, 0.0);
        } else {
            p.truncate(n);
        }
    }

    convert_source_to_xyb_into(
        distorted,
        dst_planes,
        padded_width,
        parallel,
        config.revision(),
    );

    // Borrow scale-0 planes from the abstract reference (owned or view).
    let (src_planes_s0, _, _) = precomputed.scale(0);
    let dst_planes_s0: [&[f32]; 3] = [&dst_planes[0], &dst_planes[1], &dst_planes[2]];
    // Mean offset is computed over the inner_y_filter rows (inner rows
    // of the strip), so each source row is counted exactly once across
    // all strips.
    let (offset_sums, pixel_count) = match inner_y_filter {
        Some((y0, y1)) => {
            let inner_h = y1.saturating_sub(y0);
            if inner_h == 0 {
                ([0.0; 3], 0)
            } else {
                let inner_offset = compute_xyb_mean_offset_range(
                    src_planes_s0,
                    dst_planes_s0,
                    width,
                    y0,
                    y1,
                    padded_width,
                );
                let inner_count = width * inner_h;
                let cn = inner_count as f64;
                (
                    [
                        inner_offset[0] * cn,
                        inner_offset[1] * cn,
                        inner_offset[2] * cn,
                    ],
                    inner_count,
                )
            }
        }
        None => {
            let mean_offset =
                compute_xyb_mean_offset(src_planes_s0, dst_planes_s0, width, height, padded_width);
            let pc = width * height;
            let cn = pc as f64;
            (
                [
                    mean_offset[0] * cn,
                    mean_offset[1] * cn,
                    mean_offset[2] * cn,
                ],
                pc,
            )
        }
    };

    let mut pace = how_far::Paced::new(pulse.unwrap_or(&how_far::NoPulse), 1);
    let mut accums = Vec::with_capacity(num_scales);
    let mut w = padded_width;
    let mut h = height;
    // Filter halves at each scale (pyramid downscale is 2:1).
    // Half-open: (y0, y1) → (y0/2, y1/2). For byte-exact equivalence,
    // y0 and y1 must be even at every scale (i.e., aligned to
    // 2^(num_scales-1) at scale 0).
    let mut scale_filter = inner_y_filter;
    let mut scale_outer = outer_layout_scale_0;

    for scale in 0..num_scales {
        if w < 8 || h < 8 {
            break;
        }
        // Cooperative cancellation (issue #48): abandon remaining scales.
        if enough::Stop::should_stop(&stop) {
            break;
        }
        let (src_planes, src_w, src_h) = precomputed.scale(scale);
        assert_eq!(w, src_w, "scale {scale} width mismatch");
        assert_eq!(h, src_h, "scale {scale} height mismatch");
        let dst_planes_view: [&[f32]; 3] = [&dst_planes[0], &dst_planes[1], &dst_planes[2]];

        let (accum, _) = process_scale_bands_into_accum(
            src_planes,
            dst_planes_view,
            w,
            h,
            config,
            scale,
            weights,
            None,
            scale_filter,
            scale_outer,
            stop,
        );
        accums.push(accum);

        if scale < num_scales - 1 {
            let (nw, nh) = downscale_3_planes(dst_planes, w, h, parallel, config.revision());
            w = nw;
            h = nh;
            // Halve the filter and outer-layout for the next scale.
            scale_filter =
                scale_filter.map(|(y0, y1)| (y0 / 2, config.revision().pyramid_half(y1)));
            scale_outer = scale_outer
                .map(|(outer_h, offset)| (config.revision().pyramid_half(outer_h), offset / 2));
        }
        if pace.step(1).is_err() {
            break;
        }
    }
    let _finished = pace.finish();
    (accums, offset_sums, pixel_count)
}

// `precomputed_ref_slice_rows` removed — superseded by
// `PrecomputedReference::slice_rows_view` which returns a zero-copy
// borrowed `PrecomputedReferenceView<'_>` instead of allocating 12
// fresh Vec<f32> + memcpy per strip. See `STREAMING_372_OPTIMIZATION_NOTES.md`
// (Optimization 1) for the cost model.

/// Entry point: compute zensim using streaming with precomputed reference.
/// Produces identical results to the non-precomputed path.
#[cfg(any(feature = "training", all(test, feature = "legacy-models")))]
pub(crate) fn compute_zensim_streaming_with_ref(
    precomputed: &PrecomputedReference,
    distorted: &impl ImageSource,
    config: &ZensimConfig,
    weights: &[f64],
    stop: Option<&dyn enough::Stop>,
) -> crate::metric::ZensimResult {
    let (scale_stats, mean_offset) =
        compute_multiscale_stats_streaming_with_ref(precomputed, distorted, config, weights, stop);
    combine_scores(&scale_stats, weights, config, mean_offset)
}

/// Compute a prepared-reference score and per-pixel error map with scoped progress.
///
/// Each scale's SSIM error map is weighted by per-scale channel weights, then
/// coarser scales are upsampled 2× (nearest-neighbor) back to full resolution
/// and blended according to `scale_blend_weights`.
///
/// Returns `(ZensimResult, diffmap_padded, padded_width)` where `diffmap_padded`
/// has `padded_width × height` elements in padded-width row layout.
pub(crate) fn compute_map_with_ref_pulse(
    precomputed: &PrecomputedReference,
    distorted: &impl ImageSource,
    config: &ZensimConfig,
    weights: &[f64],
    channel_weights: &[[PixelFeatureWeights; 3]],
    dir_cfg: Option<([bool; 3], &[[PixelFeatureWeights; 3]])>,
    blend: &[f32],
    guided: bool,
    pulse: &dyn how_far::Pulse,
) -> Result<(crate::ZensimResult, [Vec<f32>; 3], usize), crate::ZensimError> {
    use how_far::{Complete, PhaseSpec, Total};
    let (width, height) = (distorted.width(), distorted.height());
    let padded = pyramid_plane_stride(width);
    let mut stages = Stages::new(
        pulse,
        &[
            PhaseSpec::new("map RGB rows", 1, Total::Exact(height as u64)),
            PhaseSpec::new(
                "map pyramid scales",
                1,
                Total::Exact(config.num_scales.min(precomputed.scales.len()) as u64),
            ),
        ],
    );
    let result = (|| {
        let mut planes = std::array::from_fn(|_| vec![0.0; padded * height]);
        stages.run(|p| {
            convert_source_into_pulse(
                distorted,
                &mut planes,
                padded,
                config.allow_multithreading,
                config.revision(),
                p,
            )
        })?;
        stages.run(|p| {
            let latched = crate::progress::Latched::new(p);
            enough::Stop::check(&latched)?;
            let out = compute_diffmap_from_xyb(
                precomputed,
                planes,
                width,
                height,
                padded,
                config,
                weights,
                channel_weights,
                dir_cfg,
                blend,
                guided,
                if p.live().is_some() {
                    Some(&latched)
                } else {
                    None
                },
                Some(&latched),
            );
            enough::Stop::check(&latched)?;
            Ok(out)
        })
    })();
    stages.complete(result)
}

/// Prepared-reference score and map from planar linear RGB f32 input.
/// Eliminates interleaving overhead.
pub(crate) fn compute_zensim_streaming_with_ref_and_diffmap_linear_planar(
    precomputed: &PrecomputedReference,
    planes: [&[f32]; 3],
    width: usize,
    height: usize,
    stride: usize,
    config: &ZensimConfig,
    weights: &[f64],
    per_scale_channel_weights: &[[PixelFeatureWeights; 3]],
    scale_blend_weights: &[f32],
    guided_redistribution: bool,
    stop: Option<&dyn enough::Stop>,
) -> (crate::metric::ZensimResult, Vec<f32>, usize) {
    let padded_width = pyramid_plane_stride(width);
    let dst_planes = convert_linear_planar_to_xyb(
        planes,
        width,
        height,
        stride,
        padded_width,
        config.revision(),
    );

    let (res, [dm, _, _], pw) = compute_diffmap_from_xyb(
        precomputed,
        dst_planes,
        width,
        height,
        padded_width,
        config,
        weights,
        per_scale_channel_weights,
        None,
        scale_blend_weights,
        guided_redistribution,
        stop,
        None,
    );
    (res, dm, pw)
}

/// Core diffmap pipeline: takes pre-converted XYB planes, runs multi-scale
/// processing, and fuses per-scale diffmaps into a single full-resolution map.
fn compute_diffmap_from_xyb(
    precomputed: &PrecomputedReference,
    mut dst_planes: [Vec<f32>; 3],
    width: usize,
    height: usize,
    padded_width: usize,
    config: &ZensimConfig,
    weights: &[f64],
    per_scale_channel_weights: &[[PixelFeatureWeights; 3]],
    dir_cfg: Option<([bool; 3], &[[PixelFeatureWeights; 3]])>,
    scale_blend_weights: &[f32],
    guided_redistribution: bool,
    stop: Option<&dyn enough::Stop>,
    pulse: Option<&dyn how_far::Pulse>,
) -> (crate::metric::ZensimResult, [Vec<f32>; 3], usize) {
    let num_scales = config.num_scales.min(precomputed.scales.len());
    let parallel = config.allow_multithreading;

    let (src_planes_s0, _, _) = precomputed.scale(0);
    let dst_view_s0: [&[f32]; 3] = [&dst_planes[0], &dst_planes[1], &dst_planes[2]];
    let mean_offset =
        compute_xyb_mean_offset(src_planes_s0, dst_view_s0, width, height, padded_width);

    let mut pace = how_far::Paced::new(pulse.unwrap_or(&how_far::NoPulse), 1);
    let mut stats = Vec::with_capacity(num_scales);
    let (want, dir_w) = dir_cfg.map_or(([true, false, false], None), |(w, d)| (w, Some(d)));
    let mut scale_maps: [Vec<(Vec<f32>, usize, usize)>; 3] = Default::default();
    let mut w = padded_width;
    let mut h = height;

    for scale in 0..num_scales {
        if w < 8 || h < 8 {
            break;
        }
        // Cooperative cancellation (issue #48): abandon remaining scales.
        if enough::Stop::should_stop(&stop) {
            break;
        }

        let (src_planes, src_w, src_h) = precomputed.scale(scale);
        // Internal invariant: dims match because the public API
        // (Zensim::compute_with_ref*) validates distorted dims against
        // PrecomputedReference dims before reaching this code, and both
        // sides downscale by the same factor each scale.
        assert_eq!(
            w, src_w,
            "internal invariant violated: width mismatch at scale {scale}"
        );
        assert_eq!(
            h, src_h,
            "internal invariant violated: height mismatch at scale {scale}"
        );

        // Request diffmap at every scale
        let eq = PixelFeatureWeights {
            ssim: 1.0 / 3.0,
            ..PixelFeatureWeights::default()
        };
        let ch_weights = per_scale_channel_weights
            .get(scale)
            .copied()
            .unwrap_or([eq; 3]);
        let dw = dir_w.and_then(|d| d.get(scale).copied()).unwrap_or([eq; 3]);
        let dst_view: [&[f32]; 3] = [&dst_planes[0], &dst_planes[1], &dst_planes[2]];
        let (scale_stat, bms) = process_scale_bands(
            src_planes,
            dst_view,
            w,
            h,
            config,
            scale,
            weights,
            Some((want, ch_weights, dw)),
            stop,
        );
        stats.push(scale_stat);

        for (slot, dm) in scale_maps.iter_mut().zip(bms) {
            if let Some(dm) = dm {
                slot.push((dm, w, h));
            }
        }

        if scale < num_scales - 1 {
            let (nw, nh) = downscale_3_planes(&mut dst_planes, w, h, parallel, config.revision());
            w = nw;
            h = nh;
        }
        if pace.step(1).is_err() {
            break;
        }
    }
    let _finished = pace.finish();
    #[cfg(feature = "threads")]
    dealloc_planes(dst_planes, None);
    #[cfg(not(feature = "threads"))]
    drop(dst_planes);

    let full_w = padded_width;
    let full_h = height;
    let guide: Option<Vec<f32>> = if guided_redistribution && scale_maps[0].len() > 1 {
        scale_maps[0]
            .first()
            .filter(|(dm0, w0, h0)| *w0 == full_w && *h0 == full_h && dm0.len() >= full_w * full_h)
            .map(|(dm0, _, _)| {
                let mean_abs =
                    dm0.iter().map(|&v| v.abs() as f64).sum::<f64>() / dm0.len().max(1) as f64;
                let eps = (mean_abs * 1e-6) as f32 + 1e-20f32;
                dm0.iter().map(|&v| v.abs() + eps).collect()
            })
    } else {
        None
    };
    let fused = core::array::from_fn(|k| {
        if !want[k] {
            return Vec::new();
        }
        let mut out = vec![0.0f32; full_w * full_h];
        for (scale, (dm, dm_w, dm_h)) in scale_maps[k].iter().enumerate() {
            let blend = scale_blend_weights.get(scale).copied().unwrap_or(0.0);
            if blend <= 0.0 {
                continue;
            }
            let factor = 1usize << scale;
            match &guide {
                Some(g) if k == 0 && factor > 1 => redistribute_pow2x_guided_add(
                    dm, *dm_w, *dm_h, &mut out, full_w, full_h, factor, blend, g,
                ),
                _ => upsample_pow2x_add(dm, *dm_w, *dm_h, &mut out, full_w, full_h, factor, blend),
            }
        }
        out
    });
    (
        combine_scores(&stats, weights, config, mean_offset),
        fused,
        padded_width,
    )
}

/// Entry point: compute zensim using streaming for scale 0, full-image for the rest.
/// Produces identical results to the full-image path.
/// Un-stoppable convenience wrapper. Production paths thread a stop token
/// via [`compute_zensim_streaming_stoppable`]; this remains for the
/// `training`-feature `compute_zensim_with_config` and in-crate tests.
#[cfg(all(feature = "legacy-models", any(feature = "training", test)))]
pub(crate) fn compute_zensim_streaming(
    source: &impl ImageSource,
    distorted: &impl ImageSource,
    config: &ZensimConfig,
    weights: &[f64],
) -> crate::metric::ZensimResult {
    compute_zensim_streaming_stoppable(source, distorted, config, weights, None)
}

/// [`compute_zensim_streaming`] with a cooperative-cancellation token
/// (issue #48). A fired token abandons remaining bands/scales promptly;
/// the caller MUST re-check the token afterwards and discard the result
/// (the `Zensim` entry points do this via `check_stop`).
pub(crate) fn compute_zensim_streaming_stoppable(
    source: &impl ImageSource,
    distorted: &impl ImageSource,
    config: &ZensimConfig,
    weights: &[f64],
    stop: Option<&dyn enough::Stop>,
) -> crate::metric::ZensimResult {
    let (scale_stats, mean_offset) =
        compute_multiscale_stats_streaming(source, distorted, config, weights, stop);
    combine_scores(&scale_stats, weights, config, mean_offset)
}

// ─── Delta stats computation (classification feature) ────────────────────

#[cfg(feature = "classification")]
use crate::metric::{AlphaStratifiedStats, DeltaStats};

#[cfg(feature = "classification")]
/// Per-chunk accumulator for delta stats (merged across parallel chunks).
struct DeltaAccum {
    // Per-channel accumulators
    sum_delta: [f64; 3],
    sum_delta_sq: [f64; 3],
    max_abs_delta: [f64; 3],
    // Signed small-delta histogram: bins -3..+3, index = delta + 3
    signed_small: [[u64; 7]; 3],
    // Pixel counts
    pixel_count: u64,
    pixels_differing: u64,
    pixels_differing_by_more_than_1: u64,
    // Alpha-stratified (RGBA only)
    opaque_count: u64,
    opaque_sum_abs: [f64; 3],
    opaque_max_abs: [f64; 3],
    semi_count: u64,
    semi_sum_abs: [f64; 3],
    semi_max_abs: [f64; 3],
    // Alpha channel delta tracking
    alpha_max_delta: u8,         // max |src_alpha - dst_alpha| in 0-255 units
    alpha_pixels_differing: u64, // pixels where alpha differs at all
    // Per-channel value histograms (256 bins, 4 channels: R, G, B, A)
    // Boxed to avoid 16KB on the stack per parallel chunk.
    src_histogram: Box<[[u64; 256]; 4]>,
    dst_histogram: Box<[[u64; 256]; 4]>,
    // For alpha-error correlation (Pearson)
    sum_delta_mag: f64,       // sum of per-pixel max(|delta[c]|)
    sum_one_minus_alpha: f64, // sum of (1 - alpha/255)
    sum_delta_alpha: f64,     // sum of max(|delta|) * (1 - alpha/255)
    sum_delta_mag_sq: f64,
    sum_one_minus_alpha_sq: f64,
    alpha_pixel_count: u64,
}

#[cfg(feature = "classification")]
impl DeltaAccum {
    fn new() -> Self {
        Self {
            sum_delta: [0.0; 3],
            sum_delta_sq: [0.0; 3],
            max_abs_delta: [0.0; 3],
            signed_small: [[0u64; 7]; 3],
            pixel_count: 0,
            pixels_differing: 0,
            pixels_differing_by_more_than_1: 0,
            opaque_count: 0,
            opaque_sum_abs: [0.0; 3],
            opaque_max_abs: [0.0; 3],
            semi_count: 0,
            semi_sum_abs: [0.0; 3],
            semi_max_abs: [0.0; 3],
            alpha_max_delta: 0,
            alpha_pixels_differing: 0,
            src_histogram: Box::new([[0u64; 256]; 4]),
            dst_histogram: Box::new([[0u64; 256]; 4]),
            sum_delta_mag: 0.0,
            sum_one_minus_alpha: 0.0,
            sum_delta_alpha: 0.0,
            sum_delta_mag_sq: 0.0,
            sum_one_minus_alpha_sq: 0.0,
            alpha_pixel_count: 0,
        }
    }

    fn merge(&mut self, other: &Self) {
        for c in 0..3 {
            self.sum_delta[c] += other.sum_delta[c];
            self.sum_delta_sq[c] += other.sum_delta_sq[c];
            self.max_abs_delta[c] = self.max_abs_delta[c].max(other.max_abs_delta[c]);
            for b in 0..7 {
                self.signed_small[c][b] += other.signed_small[c][b];
            }
            self.opaque_sum_abs[c] += other.opaque_sum_abs[c];
            self.opaque_max_abs[c] = self.opaque_max_abs[c].max(other.opaque_max_abs[c]);
            self.semi_sum_abs[c] += other.semi_sum_abs[c];
            self.semi_max_abs[c] = self.semi_max_abs[c].max(other.semi_max_abs[c]);
        }
        self.pixel_count += other.pixel_count;
        self.pixels_differing += other.pixels_differing;
        self.pixels_differing_by_more_than_1 += other.pixels_differing_by_more_than_1;
        self.opaque_count += other.opaque_count;
        self.semi_count += other.semi_count;
        self.alpha_max_delta = self.alpha_max_delta.max(other.alpha_max_delta);
        self.alpha_pixels_differing += other.alpha_pixels_differing;
        for c in 0..4 {
            for b in 0..256 {
                self.src_histogram[c][b] += other.src_histogram[c][b];
                self.dst_histogram[c][b] += other.dst_histogram[c][b];
            }
        }
        self.sum_delta_mag += other.sum_delta_mag;
        self.sum_one_minus_alpha += other.sum_one_minus_alpha;
        self.sum_delta_alpha += other.sum_delta_alpha;
        self.sum_delta_mag_sq += other.sum_delta_mag_sq;
        self.sum_one_minus_alpha_sq += other.sum_one_minus_alpha_sq;
        self.alpha_pixel_count += other.alpha_pixel_count;
    }
}

/// Compute pixel-level delta statistics between two images.
///
/// Single parallel pass over both images. Operates in sRGB u8 space
/// (values normalized to [0, 1]) for all sRGB formats. Linear formats
/// are compared in linear space.
/// Derive the native maximum value for a pixel format.
///
/// 255.0 for u8 formats, 65535.0 for u16, 1.0 for f32/f16.
#[cfg(feature = "classification")]
fn native_max_for_format(format: PixelFormat) -> f64 {
    match format {
        PixelFormat::Srgb8Rgb | PixelFormat::Srgb8Rgba | PixelFormat::Srgb8Bgra => 255.0,
        PixelFormat::Srgb16Rgba => 65535.0,
        PixelFormat::LinearF32Rgba => 1.0,
        #[allow(unreachable_patterns)]
        _ => 255.0,
    }
}

#[cfg(feature = "classification")]
pub(crate) fn compute_delta_stats(
    source: &impl ImageSource,
    distorted: &impl ImageSource,
) -> Result<DeltaStats, crate::ZensimError> {
    let width = source.width();
    let height = source.height();
    let src_format = source.pixel_format();
    let dst_format = distorted.pixel_format();
    let has_alpha = src_format.has_alpha() && dst_format.has_alpha();
    let native_max = native_max_for_format(src_format).max(native_max_for_format(dst_format));

    // Up-front check: both formats must be in the supported set for the
    // per-pixel extractor. `PixelFormat` is `#[non_exhaustive]`; if a new
    // variant lands without a matching arm in `extract_pixel_normalized`,
    // surface a real error instead of panicking in the inner loop.
    if !is_supported_delta_format(src_format) || !is_supported_delta_format(dst_format) {
        return Err(crate::ZensimError::UnsupportedPixelFormat);
    }

    let chunk_rows = 64usize;
    let num_chunks = height.div_ceil(chunk_rows);

    // Accumulation over row chunks (parallel when threads feature enabled)
    let process_chunk = |chunk_idx: usize| -> DeltaAccum {
        let mut acc = DeltaAccum::new();
        let row_start = chunk_idx * chunk_rows;
        let row_end = (row_start + chunk_rows).min(height);

        for y in row_start..row_end {
            let src_bytes = source.row_bytes(y);
            let dst_bytes = distorted.row_bytes(y);

            for x in 0..width {
                // Extract normalized [0,1] RGB values per image format
                let (src_rgb, src_alpha) = extract_pixel_normalized(src_bytes, x, src_format);
                let (dst_rgb, dst_alpha) = extract_pixel_normalized(dst_bytes, x, dst_format);
                let alpha = if has_alpha {
                    // Both formats have alpha — zip them
                    Some((src_alpha.unwrap_or(1.0), dst_alpha.unwrap_or(1.0)))
                } else {
                    None
                };

                let mut any_diff = false;
                let mut any_diff_gt1 = false;
                let mut pixel_max_abs_delta = 0.0f64;

                // Skip RGB comparison when both pixels are fully transparent.
                // RGB values are undefined at alpha=0 — different encoders produce
                // different values (white vs black) but the pixels are visually identical.
                let both_transparent =
                    alpha.is_some_and(|(sa, da)| sa < 0.5 / native_max && da < 0.5 / native_max);

                for c in 0..3 {
                    let delta = if both_transparent {
                        0.0
                    } else {
                        src_rgb[c] - dst_rgb[c]
                    };
                    let abs_delta = delta.abs();

                    acc.sum_delta[c] += delta;
                    acc.sum_delta_sq[c] += delta * delta;
                    if abs_delta > acc.max_abs_delta[c] {
                        acc.max_abs_delta[c] = abs_delta;
                    }

                    // Signed small-delta histogram: bins -3..+3 in 1/native_max units
                    let signed_delta = (delta * native_max).round() as i32;
                    if (-3..=3).contains(&signed_delta) {
                        acc.signed_small[c][(signed_delta + 3) as usize] += 1;
                    }

                    if abs_delta > 0.5 / native_max {
                        any_diff = true;
                    }
                    if abs_delta > 1.5 / native_max {
                        any_diff_gt1 = true;
                    }

                    if abs_delta > pixel_max_abs_delta {
                        pixel_max_abs_delta = abs_delta;
                    }
                }

                // Per-channel value histograms (always 256 bins)
                for c in 0..3 {
                    let sb = (src_rgb[c] * 255.0).round().clamp(0.0, 255.0) as usize;
                    let db = (dst_rgb[c] * 255.0).round().clamp(0.0, 255.0) as usize;
                    acc.src_histogram[c][sb] += 1;
                    acc.dst_histogram[c][db] += 1;
                }
                if let Some((src_a, dst_a)) = alpha {
                    let sb = (src_a * 255.0).round().clamp(0.0, 255.0) as usize;
                    let db = (dst_a * 255.0).round().clamp(0.0, 255.0) as usize;
                    acc.src_histogram[3][sb] += 1;
                    acc.dst_histogram[3][db] += 1;
                }

                acc.pixel_count += 1;
                if any_diff {
                    acc.pixels_differing += 1;
                }
                if any_diff_gt1 {
                    acc.pixels_differing_by_more_than_1 += 1;
                }

                // Alpha stratification and alpha delta tracking
                if has_alpha && let Some((src_a, dst_a)) = alpha {
                    // Track alpha channel delta at native precision
                    let alpha_delta = ((src_a - dst_a).abs() * native_max).round() as u8;
                    if alpha_delta > acc.alpha_max_delta {
                        acc.alpha_max_delta = alpha_delta;
                    }
                    if alpha_delta > 0 {
                        acc.alpha_pixels_differing += 1;
                    }

                    let a = src_a;
                    let one_minus_a = 1.0 - a;
                    if a >= 1.0 - 0.5 / native_max {
                        // Opaque
                        acc.opaque_count += 1;
                        for c in 0..3 {
                            let ad = (src_rgb[c] - dst_rgb[c]).abs();
                            acc.opaque_sum_abs[c] += ad;
                            if ad > acc.opaque_max_abs[c] {
                                acc.opaque_max_abs[c] = ad;
                            }
                        }
                    } else if a > 0.5 / native_max {
                        // Semitransparent
                        acc.semi_count += 1;
                        for c in 0..3 {
                            let ad = (src_rgb[c] - dst_rgb[c]).abs();
                            acc.semi_sum_abs[c] += ad;
                            if ad > acc.semi_max_abs[c] {
                                acc.semi_max_abs[c] = ad;
                            }
                        }
                    }

                    // Pearson correlation accumulators
                    acc.sum_delta_mag += pixel_max_abs_delta;
                    acc.sum_one_minus_alpha += one_minus_a;
                    acc.sum_delta_alpha += pixel_max_abs_delta * one_minus_a;
                    acc.sum_delta_mag_sq += pixel_max_abs_delta * pixel_max_abs_delta;
                    acc.sum_one_minus_alpha_sq += one_minus_a * one_minus_a;
                    acc.alpha_pixel_count += 1;
                }
            }
        }
        acc
    };
    #[cfg(feature = "threads")]
    let accum =
        (0..num_chunks)
            .into_par_iter()
            .map(process_chunk)
            .reduce(DeltaAccum::new, |mut a, b| {
                a.merge(&b);
                a
            });
    #[cfg(not(feature = "threads"))]
    let accum = (0..num_chunks)
        .map(process_chunk)
        .fold(DeltaAccum::new(), |mut a, b| {
            a.merge(&b);
            a
        });

    Ok(finalize_delta_stats(accum, has_alpha, native_max))
}

/// Returns true if `format` has a matching arm in
/// [`extract_pixel_normalized`]. `PixelFormat` is `#[non_exhaustive]` so a
/// future variant added to the enum without a matching extractor arm
/// would otherwise reach the catch-all and panic; the up-front check in
/// [`compute_delta_stats`] uses this to bail with
/// [`ZensimError::UnsupportedPixelFormat`](crate::ZensimError::UnsupportedPixelFormat)
/// instead.
#[cfg(feature = "classification")]
#[inline]
fn is_supported_delta_format(format: PixelFormat) -> bool {
    matches!(
        format,
        PixelFormat::Srgb8Rgb
            | PixelFormat::Srgb8Rgba
            | PixelFormat::Srgb8Bgra
            | PixelFormat::Srgb16Rgba
            | PixelFormat::LinearF32Rgba
    )
}

#[cfg(feature = "classification")]
/// Extract normalized \[0,1\] RGB values and optional alpha from a single pixel
/// at position `x` in `row_bytes`, interpreting bytes according to `format`.
#[inline]
fn extract_pixel_normalized(
    row_bytes: &[u8],
    x: usize,
    format: PixelFormat,
) -> ([f64; 3], Option<f64>) {
    match format {
        PixelFormat::Srgb8Rgb => {
            let off = x * 3;
            let rgb = [
                row_bytes[off] as f64 / 255.0,
                row_bytes[off + 1] as f64 / 255.0,
                row_bytes[off + 2] as f64 / 255.0,
            ];
            (rgb, None)
        }
        PixelFormat::Srgb8Rgba => {
            let off = x * 4;
            let rgb = [
                row_bytes[off] as f64 / 255.0,
                row_bytes[off + 1] as f64 / 255.0,
                row_bytes[off + 2] as f64 / 255.0,
            ];
            let a = row_bytes[off + 3] as f64 / 255.0;
            (rgb, Some(a))
        }
        PixelFormat::Srgb8Bgra => {
            let off = x * 4;
            let rgb = [
                row_bytes[off + 2] as f64 / 255.0, // R
                row_bytes[off + 1] as f64 / 255.0, // G
                row_bytes[off] as f64 / 255.0,     // B
            ];
            let a = row_bytes[off + 3] as f64 / 255.0;
            (rgb, Some(a))
        }
        PixelFormat::Srgb16Rgba => {
            let off = x * 8;
            let rgb = [
                u16::from_ne_bytes([row_bytes[off], row_bytes[off + 1]]) as f64 / 65535.0,
                u16::from_ne_bytes([row_bytes[off + 2], row_bytes[off + 3]]) as f64 / 65535.0,
                u16::from_ne_bytes([row_bytes[off + 4], row_bytes[off + 5]]) as f64 / 65535.0,
            ];
            let a = u16::from_ne_bytes([row_bytes[off + 6], row_bytes[off + 7]]) as f64 / 65535.0;
            (rgb, Some(a))
        }
        PixelFormat::LinearF32Rgba => {
            let off = x * 16;
            let rgb = [
                f32::from_ne_bytes(row_bytes[off..off + 4].try_into().unwrap()) as f64,
                f32::from_ne_bytes(row_bytes[off + 4..off + 8].try_into().unwrap()) as f64,
                f32::from_ne_bytes(row_bytes[off + 8..off + 12].try_into().unwrap()) as f64,
            ];
            let a = f32::from_ne_bytes(row_bytes[off + 12..off + 16].try_into().unwrap()) as f64;
            (rgb, Some(a))
        }
        #[allow(unreachable_patterns)]
        _ => {
            // Unreachable in practice: `compute_delta_stats` guards both
            // input formats via `is_supported_delta_format` before any
            // call into this extractor. If a new `PixelFormat` variant
            // lands without a matching arm here, update the guard too.
            debug_assert!(
                false,
                "unsupported pixel format for delta stats: {:?}",
                format
            );
            ([0.0; 3], None)
        }
    }
}

#[cfg(feature = "classification")]
/// Convert accumulated delta stats to the final DeltaStats struct.
fn finalize_delta_stats(acc: DeltaAccum, has_alpha: bool, native_max: f64) -> DeltaStats {
    let n = acc.pixel_count as f64;
    let inv_n = if n > 0.0 { 1.0 / n } else { 0.0 };

    let mut mean_delta = [0.0; 3];
    let mut stddev_delta = [0.0; 3];

    for c in 0..3 {
        mean_delta[c] = acc.sum_delta[c] * inv_n;
        let variance = (acc.sum_delta_sq[c] * inv_n) - (mean_delta[c] * mean_delta[c]);
        stddev_delta[c] = variance.max(0.0).sqrt();
    }

    // Alpha-stratified stats
    let opaque_stats = if has_alpha && acc.opaque_count > 0 {
        let oc = acc.opaque_count as f64;
        Some(AlphaStratifiedStats {
            pixel_count: acc.opaque_count,
            mean_abs_delta: [
                acc.opaque_sum_abs[0] / oc,
                acc.opaque_sum_abs[1] / oc,
                acc.opaque_sum_abs[2] / oc,
            ],
            max_abs_delta: acc.opaque_max_abs,
        })
    } else {
        None
    };

    let semitransparent_stats = if has_alpha && acc.semi_count > 0 {
        let sc = acc.semi_count as f64;
        Some(AlphaStratifiedStats {
            pixel_count: acc.semi_count,
            mean_abs_delta: [
                acc.semi_sum_abs[0] / sc,
                acc.semi_sum_abs[1] / sc,
                acc.semi_sum_abs[2] / sc,
            ],
            max_abs_delta: acc.semi_max_abs,
        })
    } else {
        None
    };

    // Pearson correlation between |delta| and (1 - alpha)
    let alpha_error_correlation = if has_alpha && acc.alpha_pixel_count > 1 {
        let n = acc.alpha_pixel_count as f64;
        let mean_d = acc.sum_delta_mag / n;
        let mean_a = acc.sum_one_minus_alpha / n;
        let cov = acc.sum_delta_alpha / n - mean_d * mean_a;
        let var_d = (acc.sum_delta_mag_sq / n - mean_d * mean_d).max(0.0);
        let var_a = (acc.sum_one_minus_alpha_sq / n - mean_a * mean_a).max(0.0);
        let denom = (var_d * var_a).sqrt();
        if denom > 1e-10 {
            Some((cov / denom).clamp(-1.0, 1.0))
        } else {
            Some(0.0)
        }
    } else {
        None
    };

    DeltaStats {
        mean_delta,
        stddev_delta,
        max_abs_delta: acc.max_abs_delta,
        signed_small_histogram: acc.signed_small,
        native_max,
        pixel_count: acc.pixel_count,
        pixels_differing: acc.pixels_differing,
        pixels_differing_by_more_than_1: acc.pixels_differing_by_more_than_1,
        has_alpha,
        alpha_max_delta: acc.alpha_max_delta,
        alpha_pixels_differing: acc.alpha_pixels_differing,
        src_histogram: *acc.src_histogram,
        dst_histogram: *acc.dst_histogram,
        opaque_stats,
        semitransparent_stats,
        alpha_error_correlation,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(feature = "legacy-models")]
    use crate::metric::WEIGHTS;
    #[cfg(feature = "legacy-models")]
    use crate::metric::compute_zensim_with_config;
    #[cfg(feature = "legacy-models")]
    use crate::source::RgbSlice;

    // Hold the first two conversion chunks until both enter on separate pool
    // workers. A serial outer loop fails the bounded receive, without hanging.
    #[cfg(feature = "threads")]
    #[test]
    fn a_preparation_and_map_conversion_schedule_chunks_concurrently() {
        use std::sync::{Arc, Condvar, Mutex, mpsc};
        use std::time::Duration;
        let _tokens = archmage::testing::lock_token_testing();
        struct GatedRows<'a> {
            pixels: &'a [[u8; 3]],
            gate: Arc<(Mutex<bool>, Condvar)>,
            entered: mpsc::Sender<(usize, std::thread::ThreadId)>,
        }
        impl ImageSource for GatedRows<'_> {
            fn width(&self) -> usize {
                64
            }
            fn height(&self) -> usize {
                128
            }
            fn pixel_format(&self) -> PixelFormat {
                PixelFormat::Srgb8Rgb
            }
            fn alpha_mode(&self) -> AlphaMode {
                AlphaMode::Opaque
            }
            fn row_bytes(&self, y: usize) -> &[u8] {
                if y == 0 || y == DEFAULT_CONVERT_CHUNK_ROWS {
                    let (lock, ready) = &*self.gate;
                    let mut released = lock.lock().unwrap();
                    if !*released {
                        self.entered.send((y, std::thread::current().id())).unwrap();
                        while !*released {
                            released = ready.wait(released).unwrap();
                        }
                    }
                }
                bytemuck::cast_slice(&self.pixels[y * 64..(y + 1) * 64])
            }
        }
        let pixels: Vec<[u8; 3]> = (0..64 * 128)
            .map(|i| [i as u8, (i / 64) as u8, (i * 13) as u8])
            .collect();
        let plain = crate::RgbSlice::new(&pixels, 64, 128);
        let serial = crate::Zensim::new(crate::ZensimProfile::A).with_parallel(false);
        let reference = serial.precompute_reference(&plain).unwrap();
        let expected = serial
            .compute_with_ref_and_diffmap(&reference, &plain, crate::DiffmapOptions::default())
            .unwrap();
        for maps in [false, true] {
            let gate = Arc::new((Mutex::new(false), Condvar::new()));
            let (tx, rx) = mpsc::channel();
            let source = GatedRows {
                pixels: &pixels,
                gate: gate.clone(),
                entered: tx,
            };
            std::thread::scope(|scope| {
                let worker = scope.spawn(|| {
                    rayon::ThreadPoolBuilder::new()
                        .num_threads(2)
                        .build()
                        .unwrap()
                        .install(|| {
                            let metric =
                                crate::Zensim::new(crate::ZensimProfile::A).with_parallel(true);
                            if maps {
                                let actual = metric
                                    .compute_with_ref_and_diffmap(
                                        &reference,
                                        &source,
                                        crate::DiffmapOptions::default(),
                                    )
                                    .unwrap();
                                assert_eq!(
                                    actual.result().score().to_bits(),
                                    expected.result().score().to_bits()
                                );
                                assert_eq!(actual.diffmap(), expected.diffmap());
                            } else {
                                let actual = metric.precompute_reference(&source).unwrap();
                                assert_eq!(actual.scales, reference.scales);
                            }
                        });
                });
                let first = rx.recv_timeout(Duration::from_secs(5));
                let second = rx.recv_timeout(Duration::from_secs(5));
                // Release before asserting, including on a regression/timeout.
                let (lock, ready) = &*gate;
                *lock.lock().unwrap() = true;
                ready.notify_all();
                worker.join().unwrap();
                let (row0, thread0) = first.expect("first conversion chunk must start");
                let (row1, thread1) =
                    second.expect("second conversion chunk must start concurrently");
                assert_ne!(row0, row1);
                assert_ne!(thread0, thread1);
            });
        }
    }

    #[cfg(all(feature = "threads", not(target_arch = "wasm32")))]
    #[test]
    fn dealloc_thread_recovers_after_unwind() {
        let thread = Mutex::new(None);
        let panic = std::panic::catch_unwind(|| {
            let _guard = thread.lock().unwrap();
            panic!("simulated deallocation thread spawn failure");
        });
        assert!(panic.is_err());
        assert!(thread.is_poisoned());

        let (send, receive) = std::sync::mpsc::channel();
        spawn_dealloc_thread(&thread, move || send.send(()).unwrap());
        thread
            .into_inner()
            .unwrap_or_else(PoisonError::into_inner)
            .unwrap()
            .join()
            .unwrap();
        assert_eq!(receive.try_recv(), Ok(()));
    }

    #[test]
    fn rev5_borrowed_rgb_rows_match_chunked_conversion() {
        let _tokens = archmage::testing::lock_token_testing();
        struct PaddedRows<'a> {
            data: &'a [u8],
            width: usize,
            height: usize,
            stride: usize,
        }
        impl ImageSource for PaddedRows<'_> {
            fn width(&self) -> usize {
                self.width
            }
            fn height(&self) -> usize {
                self.height
            }
            fn pixel_format(&self) -> PixelFormat {
                PixelFormat::Srgb8Rgb
            }
            fn alpha_mode(&self) -> AlphaMode {
                AlphaMode::Opaque
            }
            fn row_bytes(&self, y: usize) -> &[u8] {
                &self.data[y * self.stride..(y + 1) * self.stride]
            }
        }
        for (w, h) in [
            (1, 3),
            (7, 5),
            (16, 9),
            (17, 65),
            (64, 64),
            (97, 131),
            (128, 128),
        ] {
            let stride = w * 3 + 13;
            let data: Vec<u8> = (0..stride * h)
                .map(|i| ((i * 37 + i / 7) % 256) as u8)
                .collect();
            let src = crate::source::StridedBytes::new(&data, w, h, stride, PixelFormat::Srgb8Rgb);
            let padded = PaddedRows {
                data: &data,
                width: w,
                height: h,
                stride,
            };
            fn convert(source: &impl ImageSource, parallel: bool) -> [Vec<u32>; 3] {
                let (w, h) = (source.width(), source.height());
                let mut out: [Vec<f32>; 3] = std::array::from_fn(|_| vec![0.0; w * h]);
                let [a, b, c] = &mut out;
                convert_source_to_xyb_into_slices_chunked(
                    source,
                    a,
                    b,
                    c,
                    w,
                    parallel,
                    7,
                    64,
                    crate::feature_defs::FormulaRevision::Rev5,
                );
                out.map(|p| p.into_iter().map(f32::to_bits).collect::<Vec<_>>())
            }
            // Parallel=true retains the original packed-chunk path even in
            // builds without threads, so this comparison has two real owners.
            assert_eq!(
                convert(&src, false),
                convert(&src, true),
                "{w}x{h} stride={stride}"
            );
            assert_eq!(
                convert(&padded, false),
                convert(&src, true),
                "{w}x{h} padded stride={stride}"
            );
        }
    }

    #[cfg(feature = "legacy-models")]
    /// Verify streaming produces equivalent results to full-image processing.
    ///
    /// The strip-based V-blur running sum starts from strip boundaries (with mirror
    /// padding) while the full-image V-blur starts from image row 0. Additionally,
    /// the full-image path uses fused_blur_h_ssim while strips use separate blur
    /// calls. These produce mathematically identical results but different FP rounding.
    ///
    /// For SSIM features in smooth image regions, catastrophic cancellation in
    /// sigma_sq = blur(src²) - mu² amplifies tiny blur differences by 10-100×.
    /// Features with larger absolute values (edges, hf energy/magnitude loss) match
    /// closely since they don't involve cancellation.
    ///
    /// We verify: (1) final score matches within 0.01%, (2) significant features
    /// match within 5%, (3) all features match within absolute tolerance 1e-3.
    #[test]
    fn streaming_matches_full_image() {
        // Compares results across code paths: hold the token lock so a forced-tier permutation test in this binary
        // cannot switch the SIMD tier between the two sides.
        let _tokens = archmage::testing::lock_token_testing();
        let w = 256;
        let h = 256;
        let n = w * h;

        // Generate test images: gradient with some noise for texture
        let mut src = vec![[128u8, 128, 128]; n];
        let mut dst = vec![[128u8, 128, 128]; n];
        for y in 0..h {
            for x in 0..w {
                let r = ((x * 255) / w) as u8;
                let g = ((y * 255) / h) as u8;
                let b = ((x + y) * 127 / (w + h)) as u8;
                src[y * w + x] = [r, g, b];
                dst[y * w + x] = [
                    r.saturating_add(3),
                    g.saturating_sub(2),
                    b.saturating_add(1),
                ];
            }
        }

        let config = ZensimConfig {
            compute_all_features: true,
            ..Default::default()
        };

        // Full-image path
        let full_result = compute_zensim_with_config(&src, &dst, w, h, config).unwrap();

        // Streaming path (forced via direct call)
        let src_img = RgbSlice::new(&src, w, h);
        let dst_img = RgbSlice::new(&dst, w, h);
        let streaming_result = compute_zensim_streaming(&src_img, &dst_img, &config, WEIGHTS);

        assert_eq!(
            full_result.features().len(),
            streaming_result.features().len(),
            "feature count mismatch"
        );

        // Diagnostics: print all differing features
        let feature_names = [
            "ssim_mean",
            "ssim_4th",
            "ssim_2nd",
            "edge_art_mean",
            "edge_art_4th",
            "edge_art_2nd",
            "edge_det_mean",
            "edge_det_4th",
            "edge_det_2nd",
            "mse",
            "var_loss",
            "tex_loss",
            "contrast_inc",
        ];
        let mut max_sig_rel = 0.0f64; // max relative diff for significant features
        let mut max_abs_diff = 0.0f64;
        for (i, (f, s)) in full_result
            .features()
            .iter()
            .zip(streaming_result.features().iter())
            .enumerate()
        {
            let diff = (f - s).abs();
            if diff > max_abs_diff {
                max_abs_diff = diff;
            }
            let absmax = f.abs().max(s.abs());
            if absmax > 0.01 {
                let rel = diff / absmax;
                if rel > max_sig_rel {
                    max_sig_rel = rel;
                }
            }
            if diff > 1e-8 {
                let scale = i / 39;
                let within = i % 39;
                let ch = within / 13;
                let fi = within % 13;
                let rel = diff / absmax.max(1e-12);
                eprintln!(
                    "  feat {:3} (s{} c{} {:14}) full={:12.8} stream={:12.8} diff={:.2e} rel={:.2e}",
                    i, scale, ch, feature_names[fi], f, s, diff, rel,
                );
            }
        }
        let score_rel = (full_result.score() - streaming_result.score()).abs()
            / full_result.score().abs().max(1e-12);
        let dist_rel = (full_result.raw_distance() - streaming_result.raw_distance()).abs()
            / full_result.raw_distance().abs().max(1e-12);
        eprintln!(
            "score: full={:.6} stream={:.6} (rel={:.2e})",
            full_result.score(),
            streaming_result.score(),
            score_rel,
        );
        eprintln!(
            "raw_distance: full={:.8} stream={:.8} (rel={:.2e})",
            full_result.raw_distance(),
            streaming_result.raw_distance(),
            dist_rel,
        );
        eprintln!(
            "max abs diff: {:.2e}, max sig rel diff: {:.2e}",
            max_abs_diff, max_sig_rel,
        );

        // Score must match within 0.01%
        assert!(
            score_rel < 0.0001,
            "score relative diff {:.2e} exceeds 0.01%",
            score_rel,
        );

        // Raw distance must match within 0.1%
        assert!(
            dist_rel < 0.001,
            "raw_distance relative diff {:.2e} exceeds 0.1%",
            dist_rel,
        );

        // Significant features (abs > 0.01) must match within 5%
        assert!(
            max_sig_rel < 0.05,
            "significant feature relative diff {:.2e} exceeds 5%",
            max_sig_rel,
        );

        // All features must match within absolute tolerance
        assert!(
            max_abs_diff < 1e-3,
            "max absolute feature diff {:.2e} exceeds 1e-3",
            max_abs_diff,
        );
    }

    #[cfg(feature = "legacy-models")]
    /// Verify that linear f32 input produces equivalent results to sRGB u8 input.
    ///
    /// Given the same image content, the sRGB u8 and linear f32 paths should produce
    /// the same XYB values (within floating-point tolerance due to the LUT quantization
    /// in the sRGB u8 path vs direct float values in the linear path).
    #[test]
    fn linear_f32_matches_srgb_u8() {
        // Compares results across code paths: hold the token lock so a forced-tier permutation test in this binary
        // cannot switch the SIMD tier between the two sides.
        let _tokens = archmage::testing::lock_token_testing();
        let w = 256;
        let h = 256;
        let n = w * h;

        let mut src_u8 = vec![[128u8, 128, 128]; n];
        let mut dst_u8 = vec![[128u8, 128, 128]; n];
        for y in 0..h {
            for x in 0..w {
                let r = ((x * 255) / w) as u8;
                let g = ((y * 255) / h) as u8;
                let b = ((x + y) * 127 / (w + h)) as u8;
                src_u8[y * w + x] = [r, g, b];
                dst_u8[y * w + x] = [
                    r.saturating_add(3),
                    g.saturating_sub(2),
                    b.saturating_add(1),
                ];
            }
        }

        // Convert u8 to linear f32 using the same LUT the sRGB path uses
        let src_f32: Vec<[f32; 4]> = src_u8
            .iter()
            .map(|&[r, g, b]| {
                [
                    crate::color::srgb_u8_to_linear(r),
                    crate::color::srgb_u8_to_linear(g),
                    crate::color::srgb_u8_to_linear(b),
                    1.0,
                ]
            })
            .collect();
        let dst_f32: Vec<[f32; 4]> = dst_u8
            .iter()
            .map(|&[r, g, b]| {
                [
                    crate::color::srgb_u8_to_linear(r),
                    crate::color::srgb_u8_to_linear(g),
                    crate::color::srgb_u8_to_linear(b),
                    1.0,
                ]
            })
            .collect();

        let config = ZensimConfig {
            compute_all_features: true,
            ..Default::default()
        };

        // sRGB u8 path
        let src_u8_img = RgbSlice::new(&src_u8, w, h);
        let dst_u8_img = RgbSlice::new(&dst_u8, w, h);
        let u8_result = compute_zensim_streaming(&src_u8_img, &dst_u8_img, &config, WEIGHTS);

        // Linear f32 RGBA path via StridedBytes (opaque: alpha=1.0 ignored)
        let src_f32_bytes: &[u8] = bytemuck::cast_slice(&src_f32);
        let dst_f32_bytes: &[u8] = bytemuck::cast_slice(&dst_f32);
        let src_f32_img = crate::source::StridedBytes::with_alpha_mode(
            src_f32_bytes,
            w,
            h,
            w * 16,
            crate::source::PixelFormat::LinearF32Rgba,
            crate::source::AlphaMode::Opaque,
        );
        let dst_f32_img = crate::source::StridedBytes::with_alpha_mode(
            dst_f32_bytes,
            w,
            h,
            w * 16,
            crate::source::PixelFormat::LinearF32Rgba,
            crate::source::AlphaMode::Opaque,
        );
        let f32_result = compute_zensim_streaming(&src_f32_img, &dst_f32_img, &config, WEIGHTS);

        // Score should match very closely (identical linear values → identical XYB → identical features)
        let score_rel =
            (u8_result.score() - f32_result.score()).abs() / u8_result.score().abs().max(1e-12);
        let dist_rel = (u8_result.raw_distance() - f32_result.raw_distance()).abs()
            / u8_result.raw_distance().abs().max(1e-12);

        eprintln!(
            "sRGB u8 score={:.10}  linear f32 score={:.10}  rel={:.2e}",
            u8_result.score(),
            f32_result.score(),
            score_rel,
        );
        eprintln!(
            "sRGB u8 dist={:.10}  linear f32 dist={:.10}  rel={:.2e}",
            u8_result.raw_distance(),
            f32_result.raw_distance(),
            dist_rel,
        );

        // When linear f32 values come from the same LUT, the results should be
        // very close (within FP rounding from different code paths).
        assert!(
            score_rel < 1e-6,
            "score relative diff {:.2e} exceeds 1e-6 (sRGB={:.10} vs linear={:.10})",
            score_rel,
            u8_result.score(),
            f32_result.score(),
        );
        assert!(
            dist_rel < 1e-5,
            "raw_distance relative diff {:.2e} exceeds 1e-5",
            dist_rel,
        );
    }

    #[cfg(feature = "legacy-models")]
    /// Verify that BGRA u8 input produces equivalent results to RGB u8 (opaque).
    #[test]
    fn bgra_u8_matches_rgb_u8_opaque() {
        // Compares results across code paths: hold the token lock so a forced-tier permutation test in this binary
        // cannot switch the SIMD tier between the two sides.
        let _tokens = archmage::testing::lock_token_testing();
        let w = 128;
        let h = 128;
        let n = w * h;

        let mut src_rgb = vec![[128u8, 128, 128]; n];
        let mut dst_rgb = vec![[128u8, 128, 128]; n];
        for y in 0..h {
            for x in 0..w {
                let r = ((x * 255) / w) as u8;
                let g = ((y * 255) / h) as u8;
                let b = ((x + y) * 127 / (w + h)) as u8;
                src_rgb[y * w + x] = [r, g, b];
                dst_rgb[y * w + x] = [
                    r.saturating_add(5),
                    g.saturating_sub(3),
                    b.saturating_add(2),
                ];
            }
        }

        // Convert RGB to BGRA (opaque, alpha=255)
        let src_bgra: Vec<[u8; 4]> = src_rgb.iter().map(|&[r, g, b]| [b, g, r, 255]).collect();
        let dst_bgra: Vec<[u8; 4]> = dst_rgb.iter().map(|&[r, g, b]| [b, g, r, 255]).collect();

        let config = ZensimConfig::default();

        // RGB u8 path
        let src_rgb_img = RgbSlice::new(&src_rgb, w, h);
        let dst_rgb_img = RgbSlice::new(&dst_rgb, w, h);
        let rgb_result = compute_zensim_streaming(&src_rgb_img, &dst_rgb_img, &config, WEIGHTS);

        // BGRA u8 path via StridedBytes
        let src_bgra_bytes: &[u8] = bytemuck::cast_slice(&src_bgra);
        let dst_bgra_bytes: &[u8] = bytemuck::cast_slice(&dst_bgra);
        let src_bgra_img = crate::source::StridedBytes::new(
            src_bgra_bytes,
            w,
            h,
            w * 4,
            crate::source::PixelFormat::Srgb8Bgra,
        );
        let dst_bgra_img = crate::source::StridedBytes::new(
            dst_bgra_bytes,
            w,
            h,
            w * 4,
            crate::source::PixelFormat::Srgb8Bgra,
        );
        let bgra_result = compute_zensim_streaming(&src_bgra_img, &dst_bgra_img, &config, WEIGHTS);

        // Opaque BGRA compositing in linear space should match sRGB u8 RGB
        // within a small tolerance (compositing detour adds FP rounding).
        let score_rel =
            (rgb_result.score() - bgra_result.score()).abs() / rgb_result.score().abs().max(1e-12);
        eprintln!(
            "RGB u8 score={:.10}  BGRA u8 score={:.10}  rel={:.2e}",
            rgb_result.score(),
            bgra_result.score(),
            score_rel,
        );

        // Note: BGRA path composites over noise background in linear space even for
        // opaque pixels (alpha=255 fast path skips blending but linearizes).
        // sRGB u8 RGB path uses the fused sRGB→XYB SIMD. The difference comes
        // from different code paths to the same opsin matrix. Should be very close.
        assert!(
            score_rel < 1e-4,
            "score relative diff {:.2e} exceeds 1e-4",
            score_rel,
        );
    }

    #[cfg(feature = "legacy-models")]
    /// Verify precomputed reference produces bit-identical results to the streaming path.
    #[test]
    fn precomputed_ref_matches_streaming() {
        // Compares results across code paths: hold the token lock so a forced-tier permutation test in this binary
        // cannot switch the SIMD tier between the two sides.
        let _tokens = archmage::testing::lock_token_testing();
        let w = 256;
        let h = 256;
        let n = w * h;

        let mut src = vec![[128u8, 128, 128]; n];
        let mut dst = vec![[128u8, 128, 128]; n];
        for y in 0..h {
            for x in 0..w {
                let r = ((x * 255) / w) as u8;
                let g = ((y * 255) / h) as u8;
                let b = ((x + y) * 127 / (w + h)) as u8;
                src[y * w + x] = [r, g, b];
                dst[y * w + x] = [
                    r.saturating_add(3),
                    g.saturating_sub(2),
                    b.saturating_add(1),
                ];
            }
        }

        let config = ZensimConfig {
            compute_all_features: true,
            ..Default::default()
        };

        let src_img = RgbSlice::new(&src, w, h);
        let dst_img = RgbSlice::new(&dst, w, h);
        let streaming_result = compute_zensim_streaming(&src_img, &dst_img, &config, WEIGHTS);
        let precomputed =
            PrecomputedReference::new(&src_img, config.num_scales, true, config.revision());
        let precomp_result =
            compute_zensim_streaming_with_ref(&precomputed, &dst_img, &config, WEIGHTS, None);

        assert_eq!(streaming_result.score(), precomp_result.score());
        assert_eq!(
            streaming_result.raw_distance(),
            precomp_result.raw_distance()
        );
        assert_eq!(
            streaming_result.features().len(),
            precomp_result.features().len()
        );
        for (i, (s, p)) in streaming_result
            .features()
            .iter()
            .zip(precomp_result.features().iter())
            .enumerate()
        {
            assert_eq!(s, p, "feature {i} mismatch: streaming={s} precomp={p}");
        }
    }

    #[cfg(feature = "legacy-models")]
    /// Identical P3 images through the streaming path should score very close to 100.
    ///
    /// Note: `compute_zensim_streaming` does not shortcircuit on byte-identical
    /// inputs (the public `Zensim::compute` API does). At small sizes like 64x64,
    /// the SSIM blur kernel covers most of the 8x8 scale-3 image, causing tiny
    /// numerical noise. We verify the score is ≥ 99.5.
    #[test]
    fn identical_p3_images_high_score() {
        // Compares results across code paths: hold the token lock so a forced-tier permutation test in this binary
        // cannot switch the SIMD tier between the two sides.
        let _tokens = archmage::testing::lock_token_testing();
        let w = 64;
        let h = 64;
        let n = w * h;

        let mut pixels = vec![[128u8, 128, 128]; n];
        for y in 0..h {
            for x in 0..w {
                let r = ((x * 200) / w + 30) as u8;
                let g = ((y * 200) / h + 30) as u8;
                let b = 128u8;
                pixels[y * w + x] = [r, g, b];
            }
        }

        let rgb_bytes: &[u8] = bytemuck::cast_slice(&pixels);
        let src = crate::source::StridedBytes::new(
            rgb_bytes,
            w,
            h,
            w * 3,
            crate::source::PixelFormat::Srgb8Rgb,
        )
        .with_color_primaries(crate::source::ColorPrimaries::DisplayP3);

        let dst = crate::source::StridedBytes::new(
            rgb_bytes,
            w,
            h,
            w * 3,
            crate::source::PixelFormat::Srgb8Rgb,
        )
        .with_color_primaries(crate::source::ColorPrimaries::DisplayP3);

        let config = ZensimConfig::default();
        let p3_result = compute_zensim_streaming(&src, &dst, &config, WEIGHTS);

        // Also run sRGB-identical to verify the gamut path gives similar behavior
        let src_srgb = RgbSlice::new(&pixels, w, h);
        let dst_srgb = RgbSlice::new(&pixels, w, h);
        let srgb_result = compute_zensim_streaming(&src_srgb, &dst_srgb, &config, WEIGHTS);

        eprintln!(
            "P3 identical score: {:.6}, sRGB identical score: {:.6}",
            p3_result.score(),
            srgb_result.score(),
        );

        // Both should be very close to 100 (numerical noise at small sizes)
        assert!(
            p3_result.score() >= 99.5,
            "P3 identical score should be >= 99.5, got {}",
            p3_result.score(),
        );
        assert!(
            srgb_result.score() >= 99.5,
            "sRGB identical score should be >= 99.5, got {}",
            srgb_result.score(),
        );
    }

    #[cfg(feature = "legacy-models")]
    /// P3 vs sRGB with same pixel values should produce different scores
    /// because gamut conversion changes the XYB values.
    #[test]
    fn p3_vs_srgb_same_pixels_differ() {
        // Compares results across code paths: hold the token lock so a forced-tier permutation test in this binary
        // cannot switch the SIMD tier between the two sides.
        let _tokens = archmage::testing::lock_token_testing();
        let w = 64;
        let h = 64;
        let n = w * h;

        // Create a colorful gradient
        let mut pixels = vec![0u8; n * 16];
        for y in 0..h {
            for x in 0..w {
                let off = (y * w + x) * 16;
                let r = x as f32 / w as f32;
                let g = y as f32 / h as f32;
                let b = 0.5f32;
                let a = 1.0f32;
                pixels[off..off + 4].copy_from_slice(&r.to_ne_bytes());
                pixels[off + 4..off + 8].copy_from_slice(&g.to_ne_bytes());
                pixels[off + 8..off + 12].copy_from_slice(&b.to_ne_bytes());
                pixels[off + 12..off + 16].copy_from_slice(&a.to_ne_bytes());
            }
        }

        let src_p3 = crate::source::StridedBytes::with_alpha_mode(
            &pixels,
            w,
            h,
            w * 16,
            crate::source::PixelFormat::LinearF32Rgba,
            crate::source::AlphaMode::Opaque,
        )
        .with_color_primaries(crate::source::ColorPrimaries::DisplayP3);

        let dst_srgb = crate::source::StridedBytes::with_alpha_mode(
            &pixels,
            w,
            h,
            w * 16,
            crate::source::PixelFormat::LinearF32Rgba,
            crate::source::AlphaMode::Opaque,
        );
        // dst_srgb uses default Srgb primaries

        let config = ZensimConfig::default();
        let result = compute_zensim_streaming(&src_p3, &dst_srgb, &config, WEIGHTS);

        assert!(
            result.score() < 100.0,
            "P3 vs sRGB with same pixel values should score < 100, got {}",
            result.score(),
        );
        eprintln!(
            "P3 vs sRGB same-pixels score: {:.4} (expected < 100)",
            result.score(),
        );
    }

    /// u16 delta stats: 1-step difference should be detected with native precision.
    #[test]
    #[cfg(feature = "classification")]
    fn u16_delta_stats_native_precision() {
        let w = 16;
        let h = 16;
        let n = w * h;

        // Create two u16 RGBA images differing by 1 in the R channel
        let mut src_bytes = vec![0u8; n * 8];
        let mut dst_bytes = vec![0u8; n * 8];

        for i in 0..n {
            let off = i * 8;
            let r: u16 = 32768;
            let g: u16 = 32768;
            let b: u16 = 32768;
            let a: u16 = 65535;

            src_bytes[off..off + 2].copy_from_slice(&r.to_ne_bytes());
            src_bytes[off + 2..off + 4].copy_from_slice(&g.to_ne_bytes());
            src_bytes[off + 4..off + 6].copy_from_slice(&b.to_ne_bytes());
            src_bytes[off + 6..off + 8].copy_from_slice(&a.to_ne_bytes());

            let r_dst: u16 = 32769; // 1 step higher
            dst_bytes[off..off + 2].copy_from_slice(&r_dst.to_ne_bytes());
            dst_bytes[off + 2..off + 4].copy_from_slice(&g.to_ne_bytes());
            dst_bytes[off + 4..off + 6].copy_from_slice(&b.to_ne_bytes());
            dst_bytes[off + 6..off + 8].copy_from_slice(&a.to_ne_bytes());
        }

        let src = crate::source::StridedBytes::with_alpha_mode(
            &src_bytes,
            w,
            h,
            w * 8,
            crate::source::PixelFormat::Srgb16Rgba,
            crate::source::AlphaMode::Opaque,
        );
        let dst = crate::source::StridedBytes::with_alpha_mode(
            &dst_bytes,
            w,
            h,
            w * 8,
            crate::source::PixelFormat::Srgb16Rgba,
            crate::source::AlphaMode::Opaque,
        );

        let ds = compute_delta_stats(&src, &dst).expect("supported format");

        assert_eq!(
            ds.native_max, 65535.0,
            "native_max should be 65535.0 for u16"
        );
        assert_eq!(
            ds.pixels_differing, n as u64,
            "all {n} pixels should differ by 1 step at native precision"
        );
        assert_eq!(
            ds.pixels_differing_by_more_than_1, 0,
            "no pixels should differ by more than 1 step"
        );
        // signed_small_histogram: R channel delta = src - dst = -1/65535, so signed_delta = -1
        // Index mapping: -3→0, -2→1, -1→2, 0→3, +1→4, +2→5, +3→6
        assert_eq!(
            ds.signed_small_histogram[0][2], n as u64,
            "R channel should have all pixels at signed delta -1 (index 2)"
        );
        eprintln!(
            "u16 1-step delta: max_abs_delta={:?}, native_max={}",
            ds.max_abs_delta, ds.native_max,
        );
    }

    /// f32 delta stats should have native_max == 1.0.
    #[test]
    #[cfg(feature = "classification")]
    fn f32_delta_stats_native_max() {
        let w = 16;
        let h = 16;
        let n = w * h;

        let mut src_bytes = vec![0u8; n * 16];
        let mut dst_bytes = vec![0u8; n * 16];

        for i in 0..n {
            let off = i * 16;
            let r = 0.5f32;
            let g = 0.5f32;
            let b = 0.5f32;
            let a = 1.0f32;

            src_bytes[off..off + 4].copy_from_slice(&r.to_ne_bytes());
            src_bytes[off + 4..off + 8].copy_from_slice(&g.to_ne_bytes());
            src_bytes[off + 8..off + 12].copy_from_slice(&b.to_ne_bytes());
            src_bytes[off + 12..off + 16].copy_from_slice(&a.to_ne_bytes());

            let r_dst = 0.501f32; // small difference
            dst_bytes[off..off + 4].copy_from_slice(&r_dst.to_ne_bytes());
            dst_bytes[off + 4..off + 8].copy_from_slice(&g.to_ne_bytes());
            dst_bytes[off + 8..off + 12].copy_from_slice(&b.to_ne_bytes());
            dst_bytes[off + 12..off + 16].copy_from_slice(&a.to_ne_bytes());
        }

        let src = crate::source::StridedBytes::with_alpha_mode(
            &src_bytes,
            w,
            h,
            w * 16,
            crate::source::PixelFormat::LinearF32Rgba,
            crate::source::AlphaMode::Opaque,
        );
        let dst = crate::source::StridedBytes::with_alpha_mode(
            &dst_bytes,
            w,
            h,
            w * 16,
            crate::source::PixelFormat::LinearF32Rgba,
            crate::source::AlphaMode::Opaque,
        );

        let ds = compute_delta_stats(&src, &dst).expect("supported format");

        assert_eq!(ds.native_max, 1.0, "native_max should be 1.0 for f32");
        // With native_max=1.0, a delta of 0.001 is 0.001/1.0 = 0.001
        // The threshold is 0.5/1.0 = 0.5, so 0.001 < 0.5 means no pixels differ
        assert_eq!(
            ds.pixels_differing, 0,
            "delta of 0.001 should not exceed 0.5/1.0 threshold"
        );
        eprintln!(
            "f32 delta stats: max_abs_delta={:?}, native_max={}, pixels_differing={}",
            ds.max_abs_delta, ds.native_max, ds.pixels_differing,
        );
    }

    /// Regression: every currently-declared `PixelFormat` variant must
    /// be recognized by `is_supported_delta_format`. If a new variant
    /// is added to `source::PixelFormat` without updating the guard,
    /// this test catches the gap before users hit
    /// [`ZensimError::UnsupportedPixelFormat`](crate::ZensimError::UnsupportedPixelFormat)
    /// at runtime.
    #[cfg(feature = "classification")]
    #[test]
    fn supported_delta_format_covers_all_current_variants() {
        use crate::source::PixelFormat;
        for fmt in [
            PixelFormat::Srgb8Rgb,
            PixelFormat::Srgb8Rgba,
            PixelFormat::Srgb8Bgra,
            PixelFormat::Srgb16Rgba,
            PixelFormat::LinearF32Rgba,
        ] {
            assert!(
                is_supported_delta_format(fmt),
                "format {:?} declared by PixelFormat but not recognized by the delta-stats guard",
                fmt,
            );
        }
    }

    // ── E-JBU: guided mass-conserving redistribution (kernel-level) ─────────

    /// Deterministic positive pseudo-random values (LCG) for guide/src planes.
    fn jbu_lcg(n: usize, seed: u64, lo: f32, hi: f32) -> Vec<f32> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let u = ((s >> 33) as u32) as f32 / u32::MAX as f32;
                lo + (hi - lo) * u
            })
            .collect()
    }

    /// ε-fallback: a UNIFORM guide reproduces NN exactly (bit-equal): the
    /// deposit `mass·g/Σg = v·w·count/(count·g)·g = v·w` is the same
    /// correctly-rounded product NN writes.
    #[test]
    fn jbu_uniform_guide_equals_nn() {
        let (sw, sh, f) = (4usize, 3usize, 8usize);
        let (dw, dh) = (sw * f, sh * f);
        let src = jbu_lcg(sw * sh, 7, -0.5, 1.5); // signed cells (ModelSensitivity folds are signed)
        let guide = vec![1.0f32; dw * dh];
        let mut nn = vec![0.0f32; dw * dh];
        let mut jbu = vec![0.0f32; dw * dh];
        upsample_pow2x_add(&src, sw, sh, &mut nn, dw, dh, f, 0.7);
        redistribute_pow2x_guided_add(&src, sw, sh, &mut jbu, dw, dh, f, 0.7, &guide);
        for (i, (a, b)) in nn.iter().zip(jbu.iter()).enumerate() {
            assert_eq!(a, b, "pixel {i}: NN {a} vs uniform-guide JBU {b}");
        }
    }

    /// Per-cell mass conservation vs NN with a non-uniform guide, including
    /// edge-clipped footprints (dst dims NOT multiples of the factor), and the
    /// per-pixel maps must actually differ (the path is engaged).
    #[test]
    fn jbu_mass_conservation_per_cell_and_pixels_move() {
        let (sw, sh, f) = (5usize, 7usize, 4usize);
        for (dw, dh) in [(sw * f, sh * f), (sw * f - 3, sh * f - 1)] {
            let src = jbu_lcg(sw * sh, 42, -1.0, 2.0);
            let guide = jbu_lcg(dw * dh, 99, 1e-3, 3.0);
            let mut nn = vec![0.0f32; dw * dh];
            let mut jbu = vec![0.0f32; dw * dh];
            upsample_pow2x_add(&src, sw, sh, &mut nn, dw, dh, f, 0.31);
            redistribute_pow2x_guided_add(&src, sw, sh, &mut jbu, dw, dh, f, 0.31, &guide);
            let mut max_cell_rel = 0.0f64;
            let mut max_px_delta = 0.0f32;
            for sy in 0..sh {
                let (dy0, dy1) = (sy * f, ((sy + 1) * f).min(dh));
                if dy0 >= dh {
                    break;
                }
                for sx in 0..sw {
                    let (dx0, dx1) = (sx * f, ((sx + 1) * f).min(dw));
                    if dx0 >= dw {
                        break;
                    }
                    let (mut a, mut b) = (0.0f64, 0.0f64);
                    for y in dy0..dy1 {
                        for x in dx0..dx1 {
                            a += nn[y * dw + x] as f64;
                            b += jbu[y * dw + x] as f64;
                            max_px_delta =
                                max_px_delta.max((nn[y * dw + x] - jbu[y * dw + x]).abs());
                        }
                    }
                    let rel = (a - b).abs() / a.abs().max(1e-9);
                    max_cell_rel = max_cell_rel.max(rel);
                }
            }
            assert!(
                max_cell_rel < 1e-5,
                "per-cell mass drift {max_cell_rel:.3e} (dw={dw} dh={dh})"
            );
            assert!(
                max_px_delta > 1e-3,
                "guided redistribution changed no pixels (max Δ {max_px_delta:.3e}) — path not engaged"
            );
        }
    }

    /// Degenerate guide (all zeros — below any ε the caller adds): the
    /// `gsum <= 0` guard must degrade to exactly NN, never NaN.
    #[test]
    fn jbu_zero_guide_degrades_to_nn() {
        let (sw, sh, f) = (3usize, 3usize, 2usize);
        let (dw, dh) = (sw * f, sh * f);
        let src = jbu_lcg(sw * sh, 5, 0.0, 1.0);
        let guide = vec![0.0f32; dw * dh];
        let mut nn = vec![0.0f32; dw * dh];
        let mut jbu = vec![0.0f32; dw * dh];
        upsample_pow2x_add(&src, sw, sh, &mut nn, dw, dh, f, 1.3);
        redistribute_pow2x_guided_add(&src, sw, sh, &mut jbu, dw, dh, f, 1.3, &guide);
        for (a, b) in nn.iter().zip(jbu.iter()) {
            assert!(b.is_finite());
            assert_eq!(a, b);
        }
    }
}
