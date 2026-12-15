//! Streaming multi-scale feature extraction for the embedded profiles.
//!
//! Revision 1 uses the legacy kernels; revisions 5 and 7 use canonical kernels.
//! Extraction plans select the computed scales, channels, and feature families.

use crate::det_math::DetRoots;
use crate::error::ZensimError;
use crate::source::ImageSource;
use how_far::ProgressExt;

use archmage::incant;
use archmage::magetypes;
use magetypes::simd::backends::{F32x8Backend, F32x16Backend};
use magetypes::simd::generic::{f32x8 as GenericF32x8, f32x16 as GenericF32x16};

// ============================================================================
// Layout constants
// ============================================================================

/// Bounded-basic block: SSIM mean + Terriberry 2nd/4th deviation moments
/// (D1, D8 fix), bounded edge artifact/detail (D3 fix), saturating MSE (D6
/// partial fix), bounded HF gain/loss/mag (D2 fix).
pub const FEATURES_PER_CHANNEL_V2_BASIC: usize = 9;
/// Soft-saliency-weighted-mean replacement for v1's hard max/L8 peak block
/// (D4 fix).
pub const FEATURES_PER_CHANNEL_V2_PEAK: usize = 3;
/// Masked (flatness-weighted) block using the canonical `Σw·v/Σw` pooling
/// (D5 fix), bounded activity weight (D6 fix).
pub const FEATURES_PER_CHANNEL_V2_MASKED: usize = 4;
/// IW (texture-weighted) block — same canonical pooling, opposite polarity.
pub const FEATURES_PER_CHANNEL_V2_IW: usize = 4;
/// Near-threshold (PJND) core block: divisive-normalization transducer
/// (`k=4.0`) + reference-only masking-susceptibility.
pub const FEATURES_PER_CHANNEL_V2_PJND: usize = 2;
/// Phase-2 additions (A.10 candidates, phase-congruency excluded): GMS
/// (serves both "gradient-magnitude similarity" and, via the X/B channels
/// of the existing per-channel loop, "chroma-edge similarity" — 1 slot for
/// 2 candidates), masking-transducer bank low/high k (2 slots, 1
/// candidate), oriented blockiness, ringing, banding, edge-width-change (4
/// slots, 4 candidates). 1+2+1+1+1+1 = 7 slots for 7 named candidates.
pub const FEATURES_PER_CHANNEL_V2_NEW: usize = 7;
/// Total v2 signals per channel per scale (9+3+4+4+2+7 = 29).
pub const FEATURES_PER_CHANNEL_V2_TOTAL: usize = FEATURES_PER_CHANNEL_V2_BASIC
    + FEATURES_PER_CHANNEL_V2_PEAK
    + FEATURES_PER_CHANNEL_V2_MASKED
    + FEATURES_PER_CHANNEL_V2_IW
    + FEATURES_PER_CHANNEL_V2_PJND
    + FEATURES_PER_CHANNEL_V2_NEW;

/// Named local offsets within one channel's v2 block.
pub mod idx {
    pub const SSIM_MEAN: usize = 0;
    pub const SSIM_DEV2: usize = 1;
    pub const SSIM_DEV4: usize = 2;
    pub const ART: usize = 3;
    pub const DET: usize = 4;
    pub const MSE: usize = 5;
    pub const HF_GAIN: usize = 6;
    pub const HF_LOSS: usize = 7;
    pub const HF_MAG_LOSS: usize = 8;
    pub const SSIM_SOFT_PEAK: usize = 9;
    pub const ART_SOFT_PEAK: usize = 10;
    pub const DET_SOFT_PEAK: usize = 11;
    pub const MASKED_SSIM: usize = 12;
    pub const MASKED_ART: usize = 13;
    pub const MASKED_DET: usize = 14;
    pub const MASKED_MSE: usize = 15;
    pub const IW_SSIM: usize = 16;
    pub const IW_ART: usize = 17;
    pub const IW_DET: usize = 18;
    pub const IW_MSE: usize = 19;
    pub const PJND_TRANSDUCER: usize = 20;
    pub const PJND_FRAGILITY: usize = 21;
    /// Gradient-magnitude similarity (GMSD, Xue et al. 2013). Evaluated
    /// uniformly across X/Y/B channels via the existing per-channel loop,
    /// so `gms(scale, 0)`/`gms(scale, 2)` ARE the chroma-edge-similarity
    /// values (FSIMc, Zhang 2011) — no separate slot needed.
    pub const GMS: usize = 22;
    /// Masking-transducer bank, low-k member (`k=1.0`, less aggressive
    /// masking than the core `PJND_TRANSDUCER`'s `k=4.0`).
    pub const PJND_TRANSDUCER_LOW_K: usize = 23;
    /// Masking-transducer bank, high-k member (`k=16.0`, more aggressive
    /// masking).
    pub const PJND_TRANSDUCER_HIGH_K: usize = 24;
    /// Oriented blockiness (Wang-Bovik pattern, FR-ized against the
    /// reference's own step energy at the same lattice positions).
    pub const BLOCKINESS: usize = 25;
    /// Ringing (dilated-edge form; `activity` stands in for `dilate`).
    pub const RINGING: usize = 26;
    /// Banding / contour detector (cheap single-scale approximation of
    /// CAMBI's step-energy-in-low-gradient-regions signature).
    pub const BANDING: usize = 27;
    /// Edge-width change (two-scale gradient-decay-ratio approximation).
    /// The ONE scale-level (not per-pixel) exception to full
    /// spatializability in this feature set — see its doc below.
    pub const EDGE_WIDTH_CHANGE: usize = 28;
}

// ============================================================================
// Bounding constants — each documented + cited (full derivations in
// docs/FEATURE_V2_SPEC_2026-07-18.md)
// ============================================================================

/// SSIM luminance stability constant, v2. `C1 = (K1*L)^2`, `K1=0.01` (Wang,
/// Bovik, Sheikh, Simoncelli 2004, IEEE TIP 13(4)), `L=1` (matches this
/// crate's existing `simd_ops::C2 = 0.0009 = (0.03*1)^2` derivation).
/// Restores the standard SSIM luminance form
/// `num_m = (2·μ1·μ2 + C1) / (μ1² + μ2² + C1)` in place of v1's
/// `num_m = 1 - (μ1-μ2)²` (D1 fix). Boundedness requires μ1,μ2 ≥ 0, which
/// holds because [`crate::streaming::convert_source_to_xyb`] exclusively
/// calls the *positive*-XYB conversion variants.
pub const C1_V2: f64 = 0.0001;
/// Structure/contrast stability constant, v2 — same value/derivation as
/// v1's `simd_ops::C2`, kept independent so v2 never silently inherits a
/// future v1-only change.
pub const C2_V2: f64 = 0.0009;
/// GMSD/FSIM/DISTS bounded-similarity stabilizer for edge artifact/detail.
pub const C_EDGE: f64 = 1e-4;
/// Saturating half-point for bounded MSE: `mse=0.5` at squared error
/// `C_MSE` (i.e. `sqrt(C_MSE)=0.1` absolute XYB difference).
pub const C_MSE: f64 = 0.01;
/// Stabilizer for the HF gain/loss/mag-loss bounded-excess forms.
pub const C_HF: f64 = 1e-4;
/// Saturating half-point for the soft-saliency peak weight (D4 fix).
pub const C_PEAK: f64 = 0.05;
/// Saturating half-point bounding the reference-activity signal before use
/// as a masked/IW pooling weight (D6 fix).
pub const C_ACTIVITY: f64 = 0.01;
/// Weight floor for the IW pool (prevents an all-zero weight sum on a
/// flat image).
pub const IW_WEIGHT_FLOOR: f64 = 1e-3;
/// ColorVideoVDP-style (Mantiuk et al. 2024, arXiv:2401.11485) final
/// soft-clamp half-point for the PJND transducer bank.
pub const C_PJND_CLAMP: f64 = 0.1;
/// Saturating half-point for the reference-only gradient-energy signal
/// (Bondžulić et al. 2022).
pub const C_PJND_GRAD: f64 = 0.02;
/// Core transducer masking strength (matches v1's `k_mask`/`k_iw` order of
/// magnitude).
pub const K_PJND_MASK: f64 = 4.0;
/// Masking-transducer bank: low-k member (A.10 "2-3 spaced k values" —
/// geometric spacing ×4 around the core `K_PJND_MASK`). Less aggressive
/// masking normalization — closer to raw error, catches near-threshold
/// distortions the core transducer already partly suppresses.
pub const K_PJND_MASK_LOW: f64 = 1.0;
/// Masking-transducer bank: high-k member. More aggressive masking —
/// only distortion that survives heavy local-activity normalization
/// registers, isolating supra-threshold-only error.
pub const K_PJND_MASK_HIGH: f64 = 16.0;

/// GMSD (Xue, Zhang, Mou, Bovik 2013, arXiv:1308.3052, Eq.4) bounded-
/// similarity stabilizer for gradient magnitude comparison. Same order of
/// magnitude as `C_EDGE` (gradients here are raw-pixel central differences
/// in unit-XYB scale, not blur residuals, but the dynamic range is
/// comparable).
pub const C_GMS: f64 = 1e-4;
/// Saturating half-point for the reference-edge indicator used by ringing
/// (`edge_r` in the A.10 table's `err · dilate(edge_r) · (1−edge_r)` form).
pub const C_RING_EDGE: f64 = 0.02;
/// Saturating half-point bounding the raw per-pixel error before it enters
/// the ringing product (keeps ringing bounded regardless of input dynamic
/// range, same D6-style rationale as `C_ACTIVITY`).
pub const C_RING_ERR: f64 = 0.05;

/// Saturating half-point for "distorted now has a noticeable edge here"
/// in the banding approximation.
pub const C_BAND_DST: f64 = 0.01;
/// Saturating half-point for "source was smooth here" in the banding
/// approximation.
pub const C_BAND_SRC: f64 = 0.02;
/// Bounded-excess stabilizer for oriented blockiness (FR-ized step-energy
/// comparison at the 8-pixel lattice).
pub const C_BLOCK: f64 = 1e-3;
/// Bounded-similarity stabilizer for the edge-width-change scale-decay
/// comparison.
pub const C_EDGEWIDTH: f64 = 1e-3;
/// Additive floor in the per-scale gradient-decay ratio denominator
/// (`decay = mean_grad(coarser) / (mean_grad(finer) + C_GRAD_DECAY)`).
pub const C_GRAD_DECAY: f64 = 1e-4;

pub(crate) const C_BV: f64 = 1e-4;

#[derive(Default)]
#[cfg_attr(not(feature = "threads"), allow(dead_code))]
struct Rev4CellAccum {}

/// Box blur radius at scale 0 — matches v1's `ZensimConfig::default()`.
pub(crate) const BLUR_RADIUS: usize = 5;
/// Oriented-blockiness lattice period (JPEG's 8x8 MCU grid).
pub(crate) const BLOCK_LATTICE: usize = 8;

// ============================================================================
// Phase-5 (§A.15): strip-tiled pipeline constants + halo-boundary helper.
//
// Bandwidth hypothesis (coordinator, from phase-4's own ratio-vs-size curve
// 1.18x@256^2 -> 3.32x@2048^2 -- growing, not flat, meaning DRAM traffic
// from materializing full-image mu1/mu2/ssq/s12/activity planes, not
// division-bound compute, is the dominant slope term at large sizes):
// process the image in row STRIPS small enough that one strip's live
// planes stay cache-resident, fusing blur -> formula pass -> gradient
// pass -> accumulation per strip so full-image intermediate planes are
// NEVER materialized (`ScratchV2Strip` below is sized per-strip, not
// per-image).
// ============================================================================

/// Strip height in rows. Tunable; swept per §A.15's strip-height table
/// (candidates measured: see the spec doc). Not a public knob — phase-5's
/// scope is proving/falsifying the bandwidth hypothesis, not exposing a
/// user-facing tuning parameter.
pub(crate) const STRIP_ROWS: usize = 128;

/// Half-halo (rows of REAL context loaded beyond the strip on each side).
/// Sized so the existing (UNMODIFIED) `box_blur_v_from_copy`'s own
/// reflect-boundary logic never touches the sub-range this module
/// actually reads back out -- derivation (§A.15): computing mu1 (etc.) at
/// buffer-local row `r` needs H-blurred input at `[r-R, r+R]`; the
/// widest-reaching consumer is `activity`, which needs mu1 at strip-local
/// `[-R, strip_h+R)` (one blur-radius beyond the strip itself), so mu1's
/// OWN computation needs INPUT (mu1_h) at `[-2R, strip_h+2R)`. Padding the
/// wide buffer with `HALO_P = 2*BLUR_RADIUS` real rows on each side keeps
/// every window inside `[0, strip_h + 2*HALO_P)` without ever touching
/// the wide-buffer's own synthetic edge (which would apply the WRONG
/// reflection -- the buffer isn't the true image).
pub(crate) const HALO_P: usize = 2 * BLUR_RADIUS;

/// The COARSEST row-group size any `fused_blur_h_ssim_*` kernel walks in.
///
/// The kernels transpose a group of rows into lanes and run one group at a
/// time plus a partial tail: **16 rows on `v4` and `v4x`**
/// (`blur.rs` `let row_groups = height / 16`), **8 on `v3`, `neon`, `wasm128`
/// and `scalar`** (`run_group(rg * 8, 8)`). Band boundaries in
/// [`fused_blur_h_ssim_banded`] are multiples of this coarsest size, which is
/// a multiple of the other, so on EVERY tier a band's grouping is a
/// sub-sequence of the whole-plane call's: same group size, same offset within
/// it, and only the final band can hold the partial group the whole-plane
/// call's tail would have run.
///
/// (`phase_a_blur_bands_are_bit_exact` additionally MEASURES agreement at band
/// sizes that are not multiples of either — the per-row independence
/// `box_blur_h_ring_matches_regathered_reference` pins is stronger than the
/// alignment argument. The alignment is what makes the claim hold without
/// depending on that, on tiers this box cannot run.)
pub(crate) const H_BLUR_ROW_GROUP: usize = 16;

/// Rows per phase-A H-blur band. A multiple of [`H_BLUR_ROW_GROUP`] — the
/// bit-exactness precondition — and the smallest such value, which is what
/// measurement wanted: at 16 rows a band's four output planes fit L2, and
/// phase-A BUSY time FELL 90.2 → 46.2 ms at 2304²/16T when the split landed,
/// so the bands are cheaper in total work as well as wider.
/// `benchmarks/fold_mt_scaling_2026-08-31.md`.
pub(crate) const H_BLUR_BAND_ROWS: usize = 16;
const _: () = assert!(H_BLUR_BAND_ROWS.is_multiple_of(H_BLUR_ROW_GROUP));

/// Mirror-without-repeating-edge boundary reflection ("reflect_101" /
/// whole-sample-symmetric convention: `-1 -> 1`, `-2 -> 2`, `height ->
/// height-2`, matching the mirror convention `crate::blur`'s own
/// boundary-handling comments describe, e.g. `fused_blur_h_ssim_inner_v4`'s
/// "reflect the index back into the image (`2*(height-1) - add_raw`)").
/// Used ONLY to gather a strip's halo rows from the FULL (already fully
/// materialized -- src/dst planes are the caller's whole-channel-scale
/// input, unchanged from phases 1-4) src/dst planes; every row this
/// pulls in is REAL image data, either directly (interior strips) or via
/// this exact mirror (strips touching the true top/bottom edge) — never
/// synthetic/zero-padding.
#[inline]
pub(crate) fn reflect_101(y: isize, height: usize) -> usize {
    if height <= 1 {
        return 0;
    }
    let h = height as isize;
    let period = 2 * (h - 1);
    let mut m = y.rem_euclid(period);
    if m >= h {
        m = period - m;
    }
    m as usize
}

// ============================================================================
// Bounded per-pixel formulas
// ============================================================================

/// GMSD/FSIM/DISTS canonical bounded-similarity form: `(2ab+c)/(a²+b²+c)`.
/// Bounded `(0, 1]`, `=1` iff `a == b`. Requires `a, b >= 0`.
#[inline]
pub(crate) fn bounded_sim(a: f64, b: f64, c: f64) -> f64 {
    (2.0 * a * b + c) / (a * a + b * b + c)
}

/// `1 − bounded_sim(a, b, c)`, the bounded dissimilarity `(a−b)²/(a²+b²+c)`.
/// Formed as `1 − ratio` it cancels when `a ≈ b` (the ratio rounds near 1);
/// with `stable` (revision 7, [`FormulaRevision::stable_forms`]) it forms the
/// exact quotient instead.
#[inline]
pub(crate) fn bounded_dissim(a: f64, b: f64, c: f64, stable: bool) -> f64 {
    if stable {
        let d = a - b;
        d * d / (a * a + b * b + c)
    } else {
        1.0 - bounded_sim(a, b, c)
    }
}

/// [`bounded_dissim`] in f32, op for op `1 − (2ab + c)/(a² + b² + c)`, or the
/// exact quotient with `stable`.
#[inline(always)]
pub(crate) fn bounded_dissim32(a: f32, b: f32, c: f32, stable: bool) -> f32 {
    if stable {
        let d = a - b;
        d * d / (a * a + b * b + c)
    } else {
        1.0 - (2.0 * a * b + c) / (a * a + b * b + c)
    }
}

/// Bounded, SIGNED normalized-difference form: `max(0, a-b) / (a+b+c)`.
/// Bounded `[0, 1)`. Requires `a, b >= 0`.
#[inline]
pub(crate) fn bounded_excess(a: f64, b: f64, c: f64) -> f64 {
    (a - b).max(0.0) / (a + b + c)
}

/// Michelson-contrast-style saturating ratio `x/(x+c)`, bounded `[0, 1)`
/// for `x >= 0`.
#[inline]
fn saturate(x: f64, c: f64) -> f64 {
    let x = x.max(0.0);
    x / (x + c)
}

include!("feature_v2_kernels.rs");

/// `out[i] = input[i]²` — the streamed walk's σ-split square (reads the
/// wide window in place, writes into a free scratch buffer). Plain scalar
/// loop; LLVM auto-vectorizes the independent multiply.
fn square_into(input: &[f32], out: &mut [f32]) {
    for (o, &v) in out.iter_mut().zip(input.iter()) {
        *o = v * v;
    }
}

#[derive(Debug, Clone, Copy)]
struct V1BasicSums {
    ssim_d: crate::featcanon::SumVar,
    ssim_d4: crate::featcanon::SumVar,
    ssim_d2: crate::featcanon::SumVar,
    edge_art: crate::featcanon::SumVar,
    edge_art4: crate::featcanon::SumVar,
    edge_art2: crate::featcanon::SumVar,
    edge_det: crate::featcanon::SumVar,
    edge_det4: crate::featcanon::SumVar,
    edge_det2: crate::featcanon::SumVar,
    mse: crate::featcanon::SumVar,
    hf_sq_src: crate::featcanon::SumVar,
    hf_sq_dst: crate::featcanon::SumVar,
    hf_abs_src: crate::featcanon::SumVar,
    hf_abs_dst: crate::featcanon::SumVar,
    // --- v1 pool blocks (`V2NewFeatureToggles::v1_pools`): the peak
    //     accumulators the fused kernel returns anyway, plus the masked /
    //     IW sums v1's extended strip section derives per band
    //     (`streaming::ScaleAccumulators` field-for-field). ---
    ssim_d8: crate::featcanon::SumVar,
    edge_art8: crate::featcanon::SumVar,
    edge_det8: crate::featcanon::SumVar,
    // Maxima are order-free; widened to f64 so the exact map eval can push
    // f64 block maxima without narrowing (production values were f32, and
    // f32→f64 is lossless, so production bits are unchanged).
    ssim_max: f64,
    edge_art_max: f64,
    edge_det_max: f64,
}

impl V1BasicSums {
    fn at_revision(revision: FormulaRevision) -> Self {
        use crate::featcanon::SumVar;
        Self {
            ssim_d: SumVar::f64_elems(crate::featcanon::mode(revision)),
            ssim_d4: SumVar::f64_elems(crate::featcanon::mode(revision)),
            ssim_d2: SumVar::f64_elems(crate::featcanon::mode(revision)),
            edge_art: SumVar::f64_elems(crate::featcanon::mode(revision)),
            edge_art4: SumVar::f64_elems(crate::featcanon::mode(revision)),
            edge_art2: SumVar::f64_elems(crate::featcanon::mode(revision)),
            edge_det: SumVar::f64_elems(crate::featcanon::mode(revision)),
            edge_det4: SumVar::f64_elems(crate::featcanon::mode(revision)),
            edge_det2: SumVar::f64_elems(crate::featcanon::mode(revision)),
            mse: SumVar::f64_elems(crate::featcanon::mode(revision)),
            hf_sq_src: SumVar::f64_elems(crate::featcanon::mode(revision)),
            hf_sq_dst: SumVar::f64_elems(crate::featcanon::mode(revision)),
            hf_abs_src: SumVar::f64_elems(crate::featcanon::mode(revision)),
            hf_abs_dst: SumVar::f64_elems(crate::featcanon::mode(revision)),
            ssim_d8: SumVar::f64_elems(crate::featcanon::mode(revision)),
            edge_art8: SumVar::f64_elems(crate::featcanon::mode(revision)),
            edge_det8: SumVar::f64_elems(crate::featcanon::mode(revision)),
            ssim_max: 0.0,
            edge_art_max: 0.0,
            edge_det_max: 0.0,
        }
    }
}

impl V1BasicSums {
    /// Add another band's sums into this one. Used by both paths of
    /// [`fold_v1_basic_bands`]; the parallel path merges IN BAND ORDER so the
    /// f64 addition sequence matches the serial one exactly.
    ///
    /// featacc: `merge_from` folds lane-aligned, so under a lane mode each
    /// lane's own sequence is preserved (the same in-band-order argument, per
    /// lane).
    fn merge(&mut self, o: &V1BasicSums) {
        self.ssim_d.merge_from(&o.ssim_d);
        self.ssim_d4.merge_from(&o.ssim_d4);
        self.ssim_d2.merge_from(&o.ssim_d2);
        self.edge_art.merge_from(&o.edge_art);
        self.edge_art4.merge_from(&o.edge_art4);
        self.edge_art2.merge_from(&o.edge_art2);
        self.edge_det.merge_from(&o.edge_det);
        self.edge_det4.merge_from(&o.edge_det4);
        self.edge_det2.merge_from(&o.edge_det2);
        self.mse.merge_from(&o.mse);
        self.hf_sq_src.merge_from(&o.hf_sq_src);
        self.hf_sq_dst.merge_from(&o.hf_sq_dst);
        self.hf_abs_src.merge_from(&o.hf_abs_src);
        self.hf_abs_dst.merge_from(&o.hf_abs_dst);
        self.ssim_d8.merge_from(&o.ssim_d8);
        self.edge_art8.merge_from(&o.edge_art8);
        self.edge_det8.merge_from(&o.edge_det8);
        self.ssim_max = self.ssim_max.max(o.ssim_max);
        self.edge_art_max = self.edge_art_max.max(o.edge_art_max);
        self.edge_det_max = self.edge_det_max.max(o.edge_det_max);
    }

    /// Merge one strip's channel partials. The term-level accumulation axis
    /// lives inside the kernel that produced `s`; this merge step folds each
    /// partial in production order (lane 0 under lane modes — the O(#strips)
    /// merge sequence is unchanged across candidates).
    fn accumulate(&mut self, s: &crate::fused::StripChannelAccum) {
        self.ssim_d.add64(0, s.ssim_d);
        self.ssim_d4.add64(0, s.ssim_d4);
        self.ssim_d2.add64(0, s.ssim_d2);
        self.edge_art.add64(0, s.edge_art);
        self.edge_art4.add64(0, s.edge_art4);
        self.edge_art2.add64(0, s.edge_art2);
        self.edge_det.add64(0, s.edge_det);
        self.edge_det4.add64(0, s.edge_det4);
        self.edge_det2.add64(0, s.edge_det2);
        self.mse.add64(0, s.mse);
        self.hf_sq_src.add64(0, s.hf_sq_src);
        self.hf_sq_dst.add64(0, s.hf_sq_dst);
        self.hf_abs_src.add64(0, s.hf_abs_src);
        self.hf_abs_dst.add64(0, s.hf_abs_dst);
        // Peaks: v1 merges them the same way (`streaming.rs`
        // `accum.ssim_d8[c] += strip_acc.ssim_d8; accum.ssim_max[c] =
        // accum.ssim_max[c].max(strip_acc.ssim_max)`, …) — free to carry.
        self.ssim_d8.add64(0, s.ssim_d8);
        self.edge_art8.add64(0, s.edge_art8);
        self.edge_det8.add64(0, s.edge_det8);
        self.ssim_max = self.ssim_max.max(s.ssim_max as f64);
        self.edge_art_max = self.edge_art_max.max(s.edge_art_max as f64);
        self.edge_det_max = self.edge_det_max.max(s.edge_det_max as f64);
        // FREE raw moments: plain sums, so an unconditional merge is exact
        // whether the kernel filled them (+0.0 otherwise) — same shape as
        // the peaks above.
        // FREE bounded error: plain sums, merged the same unconditional way
        // as the raw moments above (+0.0 when the kernel did not fill them).
    }

    /// Finalize the v1 pool blocks — peaks (6/ch), masked (6/ch), IW
    /// (6/ch) — into their v1 slot order, replicating
    /// `streaming::ScaleAccumulators::finalize` + `metric.rs`'s pass-2/3/4
    /// pushes (`.abs()` on the masked/IW ssim + art/det L4 slots, none on
    /// the peaks / mse).
    fn finalize_peaks_into(
        &self,
        n: usize,
        peaks: &mut [f64],
        revision: crate::feature_defs::FormulaRevision,
    ) {
        debug_assert_eq!(peaks.len(), 6);
        let one_over_n = 1.0 / n as f64;
        let root_form = crate::det_math::RootForm::at_revision(Some(revision));
        peaks[0] = self.ssim_max;
        peaks[1] = self.edge_art_max;
        peaks[2] = self.edge_det_max;
        peaks[3] = (self.ssim_d8.fin() * one_over_n)
            .max(0.0)
            .eighth_root(root_form);
        peaks[4] = (self.edge_art8.fin() * one_over_n)
            .max(0.0)
            .eighth_root(root_form);
        peaks[5] = (self.edge_det8.fin() * one_over_n)
            .max(0.0)
            .eighth_root(root_form);
    }

    /// Finalize into one channel's 13 basic features, replicating v1's
    /// pooling + assembly EXACTLY (`streaming::ChannelAccum::finalize` +
    /// `metric.rs`'s pass-1 feature push, `.abs()` included): mean, L4
    /// (`(Σx⁴/n)^¼`), L2 (`(Σx²/n)^½`) for ssim/art/det; mse mean; the
    /// three HF ratio features with their `1e-10` guards. `n` is the
    /// scale's full pixel count (`w_s * h_s`) — identical to v1's per-scale
    /// accumulator `n` since both walks cover every row exactly once.
    fn finalize_into(
        &self,
        n: usize,
        out: &mut [f64],
        revision: crate::feature_defs::FormulaRevision,
    ) {
        debug_assert_eq!(out.len(), 13);
        let one_over_n = 1.0 / n as f64;
        let root_form = crate::det_math::RootForm::at_revision(Some(revision));
        out[0] = (self.ssim_d.fin() * one_over_n).abs();
        out[1] = (self.ssim_d4.fin() * one_over_n)
            .max(0.0)
            .quarter_root(root_form)
            .abs();
        out[2] = (self.ssim_d2.fin() * one_over_n).max(0.0).sqrt().abs();
        out[3] = (self.edge_art.fin() * one_over_n).abs();
        out[4] = (self.edge_art4.fin() * one_over_n)
            .max(0.0)
            .quarter_root(root_form)
            .abs();
        out[5] = (self.edge_art2.fin() * one_over_n).max(0.0).sqrt().abs();
        out[6] = (self.edge_det.fin() * one_over_n).abs();
        out[7] = (self.edge_det4.fin() * one_over_n)
            .max(0.0)
            .quarter_root(root_form)
            .abs();
        out[8] = (self.edge_det2.fin() * one_over_n).max(0.0).sqrt().abs();
        out[9] = self.mse.fin() * one_over_n;
        // Same owner as the buffered walk (`crate::hf_gain_form`), which is
        // what keeps the fold's v1 pools bit-identical to v1's under EVERY
        // arm rather than only under the shipped one.
        let gain_form = crate::hf_gain_form::HfGainForm::at_revision(Some(revision));
        let var_src = self.hf_sq_src.fin() * one_over_n;
        let var_dst = self.hf_sq_dst.fin() * one_over_n;
        out[10] = crate::hf_gain_form::hf_energy_loss(var_src, var_dst);
        out[12] = crate::hf_gain_form::hf_energy_gain(gain_form, var_src, var_dst);
        let mad_src = self.hf_abs_src.fin() * one_over_n;
        let mad_dst = self.hf_abs_dst.fin() * one_over_n;
        out[11] = crate::hf_gain_form::hf_mag_loss(mad_src, mad_dst);
    }
}

/// v1's band tiling constants, replicated for the fold. v1 tiles every
/// scale into 32-row bands ([`crate::streaming`]'s `STRIP_INNER`) and
/// V-blurs each band from a buffer extending `overlap = blur_passes(1) ×
/// radius(5) = 5` rows past the band, mirror-clamped at the PLANE bounds.
/// The band layout is part of v1's numerics contract: the f32 sliding
/// V-blur state re-initializes at every band's buffer top, so pooled
/// sums depend on the tiling. The fold reproduces the tiling exactly —
/// same buffer extents, same init points, same band order — which makes
/// the accumulated sums bit-identical to v1's whenever the plane values
/// themselves are (true-width == v1's SIMD-padded width; see the parity
/// test for the padded-width caveat).
const V1_BAND_ROWS: usize = 32;
/// Band slots per strip — the fixed fan-out width of the band-parallel path.
const V1_BANDS_PER_STRIP: usize = STRIP_ROWS / V1_BAND_ROWS;
const V1_BAND_OVERLAP: usize = 5;

/// A band may own H-blur scratch; weighted revision-1 pools are retired.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BandPoolWork {
    /// No pool arithmetic at all. The scratch is present only so a
    /// [`FoldHSource::SelfBlur`] band can own its four H planes.
    HOnly,
}

#[cfg(test)]
thread_local! {
    // Scales whose strips the streaming walk skipped (declared plans reading nothing there).
    static SKIPPED_SCALES: std::cell::RefCell<u8> = const { std::cell::RefCell::new(0) };
}

/// Band-local planes for the v1 pool replay (`V2NewFeatureToggles::v1_pools`):
/// sized for one v1 band buffer (`V1_BAND_ROWS + 2 * V1_BAND_OVERLAP` rows ×
/// width), grown on first use per channel accumulator and reused across
/// bands, strips and scales (the widest scale sizes it once).
#[derive(Debug, Clone, Default)]
struct FoldPoolScratch {
    h: [Vec<f32>; 4],
}

impl FoldPoolScratch {
    fn ensure_h(&mut self, n: usize) {
        for b in self.h.iter_mut() {
            if b.len() < n {
                b.resize(n, 0.0);
            }
        }
    }
}

/// Where a v1 band's four H-blurred planes come from.
///
/// **This is the fold's memory-traffic lever, and it is a measured one.**
/// The 16-independent-process throughput test at 2304² (see
/// `benchmarks/fold_mt_scaling_2026-08-31.md`) puts the fold's ceiling at
/// **4.2×** on a box where the buffered walk reaches **10.9×** — from the same
/// serial speed. The whole difference is this: buffered blurs a band's rows
/// into band-PRIVATE buffers and consumes them in the SAME task, while the
/// fold blurred the whole 148-row strip window in one set of tasks and read it
/// back in another, so four planes round-tripped through L3/DRAM per strip.
///
/// `SelfBlur` gives the fold buffered's shape: each band H-blurs exactly the
/// `[b0 − overlap, b1 + overlap)` rows it is about to consume, into its own
/// scratch. It costs redundant blur at the band seams — 42 rows blurred per 32
/// consumed against 148 per 128, i.e. **+40 % blur compute** — and buys a
/// self-contained task.
///
/// Bit-exact either way: the H blur is an independent per-row recurrence
/// (`phase_a_blur_bands_are_bit_exact`), so a band's rows carry the same bits
/// whichever call produced them, and the band kernel below reads the same rows
/// at the same offsets. `fold_self_blur_matches_precomputed_h` is the gate.
#[derive(Clone, Copy)]
enum FoldHSource<'a> {
    /// Rev5 consumers share the already V-blurred planes.
    Vertical([&'a [f32]; 4]),
    /// The four planes, over the strip's whole wide window (row 0 of each
    /// plane is wide-window row 0).
    Precomputed([&'a [f32]; 4]),
    /// Each band blurs its own rows from the raw windows into
    /// `FoldPoolScratch::h`.
    SelfBlur,
}

/// One v1-aligned band of the fold hook. Extracted from `fold_v1_basic_bands`
/// verbatim so the band-parallel and serial paths run IDENTICAL code — the
/// only difference between them is which `V1BasicSums` the band accumulates
/// into, and in what order those are merged.
#[allow(clippy::too_many_arguments)]
fn fold_v1_one_band(
    b0: usize,
    width: usize,
    rows_end: usize,
    strip_y0: usize,
    halo_offset: usize,
    height: usize,
    h_src: FoldHSource<'_>,
    raw: [&[f32]; 2],
    sums: &mut V1BasicSums,
    mut pools: Option<(&mut FoldPoolScratch, BandPoolWork)>,
    free: crate::fused::FusedWork,
) -> usize {
    let [src, dst] = raw;
    let rows = 0..rows_end;
    let _ = &rows;
    let b1 = (b0 + V1_BAND_ROWS).min(rows_end);
    // v1's band buffer: [b0 − overlap, b1 + overlap) clamped to the
    // plane — the kernel's own mirror at the buffer edges then
    // reproduces v1's boundary/init behavior bit-for-bit.
    let top = b0.saturating_sub(V1_BAND_OVERLAP);
    let bot = (b1 + V1_BAND_OVERLAP).min(height);
    let lt = top + halo_offset - strip_y0;
    let lb = bot + halo_offset - strip_y0;
    let h_local = bot - top;
    let inner_start = b0 - top;
    let inner_h = b1 - b0;
    let span = lt * width..lb * width;
    let mut empty_mu1: [f32; 0] = [];
    let mut empty_mu2: [f32; 0] = [];
    let mut empty_sd: [f32; 0] = [];
    if let FoldHSource::Vertical([a, b, c, d]) = h_src {
        debug_assert!(free.revision() >= FormulaRevision::Rev5);
        // Radius zero selects the same canonical per-element/pool owner,
        // reading the shared vertical values without another blur sweep.
        sums.accumulate(&crate::fused::fused_vblur_features_ssim(
            &a[span.clone()],
            &b[span.clone()],
            &c[span.clone()],
            &d[span.clone()],
            &src[span.clone()],
            &dst[span],
            width,
            h_local,
            inner_start,
            inner_h,
            0,
            &mut [],
            &mut [],
            false,
            &mut [],
            false,
            &mut [],
            &mut [],
            false,
            free,
        ));
        return b1;
    }
    if let Some((ps, _work)) = pools.as_mut().map(|(p, f)| (&mut **p, *f)) {
        let band_n = h_local * width;
        // Size to the WIDEST band this plane can ever hold, not to this band's
        // own height (fold-footprint lane). `ensure` grows through
        // `Vec::resize`, which reserves `max(2*cap, need)`: the first band of
        // a strip is TOP-CLAMPED to `V1_BAND_ROWS + V1_BAND_OVERLAP` rows, so
        // slot 0 was sized 37·width and then DOUBLED to 74·width on the first
        // interior band — 76 % more than it can use, on 10 planes × 3
        // channels. Measured (heaptrack, 1152²): 27.65 MB against the 23.22 MB
        // the slots actually hold, i.e. 3840·width bytes of pure growth slack.
        // Asking for the maximum up front makes every slot exactly 42·width.
        //
        // The pool planes are grown BELOW the `HOnly` arm: peaks-only bands
        // never touch them (feature-cost lane), so allocating them here would
        // hand a skipping request the footprint it is skipping.
        let band_cap_n = (V1_BAND_ROWS + 2 * V1_BAND_OVERLAP).min(height.max(1)) * width;
        debug_assert!(
            band_n <= band_cap_n,
            "band {band_n} exceeds the {band_cap_n} capacity bound"
        );
        let self_blur = matches!(h_src, FoldHSource::SelfBlur);
        if self_blur {
            ps.ensure_h(band_cap_n);
        }
        // PEAKS mode. Identical arithmetic to the `pools == None` arm
        // below — every store flag off, no activity, no masked/IW kernel
        // — run on whichever H planes this band is using. The peak sums
        // the caller wants are the kernel's unconditional L8/max tier,
        // so this costs exactly what `V1PoolsMode::Off` costs and the
        // emitted peak slots are bit-identical to `Full`'s.
        if self_blur {
            let [h0, h1, h2, h3] = &mut ps.h;
            crate::blur::fused_blur_h_ssim_at_revision(
                &src[span.clone()],
                &dst[span.clone()],
                &mut h0[..band_n],
                &mut h1[..band_n],
                &mut h2[..band_n],
                &mut h3[..band_n],
                width,
                h_local,
                BLUR_RADIUS,
                free.revision(),
            );
        }
        let (mu1_h, mu2_h, ssq_h, s12_h, span_h) = if self_blur {
            (
                &ps.h[0][..band_n],
                &ps.h[1][..band_n],
                &ps.h[2][..band_n],
                &ps.h[3][..band_n],
                0..band_n,
            )
        } else {
            let FoldHSource::Precomputed([a, b, c, d]) = h_src else {
                unreachable!("SelfBlur handled above")
            };
            (a, b, c, d, span.clone())
        };
        sums.accumulate(&crate::fused::fused_vblur_features_ssim(
            &mu1_h[span_h.clone()],
            &mu2_h[span_h.clone()],
            &ssq_h[span_h.clone()],
            &s12_h[span_h],
            &src[span.clone()],
            &dst[span],
            width,
            h_local,
            inner_start,
            inner_h,
            BLUR_RADIUS,
            &mut empty_mu1,
            &mut empty_mu2,
            false,
            &mut empty_sd,
            false,
            &mut [],
            &mut [],
            false,
            free,
        ));
        return b1;
    } else {
        // No pool scratch => no band-local H buffer either, so this arm only
        // serves `FoldHSource::Precomputed`. `fold_v1_basic_bands` refuses the
        // combination up front rather than reaching here.
        let FoldHSource::Precomputed([mu1_h, mu2_h, ssq_h, s12_h]) = h_src else {
            unreachable!("SelfBlur requires pool scratch (checked in fold_v1_basic_bands)")
        };
        sums.accumulate(&crate::fused::fused_vblur_features_ssim(
            &mu1_h[span.clone()],
            &mu2_h[span.clone()],
            &ssq_h[span.clone()],
            &s12_h[span.clone()],
            &src[span.clone()],
            &dst[span],
            width,
            h_local,
            inner_start,
            inner_h,
            BLUR_RADIUS,
            &mut empty_mu1,
            &mut empty_mu2,
            false,
            &mut empty_sd,
            false,
            &mut [],
            &mut [],
            false,
            free,
        ));
    }
    b1
}

/// Run v1's fused V-blur + basic-feature kernel over the v1-aligned bands
/// covered by one fold buffer (the FOLD hook): consumes the v2 blur
/// pass's H-planes + halo buffers directly (H-blur is per-row/stateless,
/// so H values are shareable; the V state is NOT, hence the band replay).
///
/// `rows` are the image rows this call must accumulate (the strip's inner
/// rows), `strip_y0`/`halo_offset` map image rows to buffer-local rows
/// (`local = row − strip_y0 + halo_offset`; strip path: `y0`/`HALO_P` —
/// a band's ±5-row extent always lands on real gathered rows because
/// bands and strips are both 32-row aligned and `HALO_P ≥ 5`; whole-plane
/// path: `0`/`0`), and `height` is the full plane height at this scale
/// (band extents clamp against it, exactly like v1 clamps against the
/// plane).
///
/// With `pools == None` the store flags are off, so the kernel's
/// `mu1/mu2/sd` side-outputs are never written — empty slices are safe
/// (every write in every tier is `if store_*`-gated). With `Some`
/// (`V2NewFeatureToggles::v1_pools`) each band ALSO replays v1's extended
/// strip section (`streaming::process_strip_channel`'s `need_activity`
/// block) on the band buffer: the kernel stores its V-blurred mu1/mu2 for
/// the inner rows, the ref-side activity is `|src − H_blur(src)|`
/// one-pass-blurred over the SAME band buffer (mirror-clamped at its
/// edges exactly like v1's strip buffer), the sigma planes are the shared
/// H-planes V-blurred over the band, and the three fused masked+IW
/// kernels (`build_inline_mse`, `ssim_channel_inline_both`,
/// `edge_diff_channel_inline_both`) run on the inner rows at v1's
/// `k = 4` / `k_iw = 4`. Band extents, buffer contents and reduction
/// order are v1's, so the pooled sums are bit-identical to v1's whenever
/// the plane values are.
///
/// `raw = [src, dst]` and, for [`FoldHSource::Precomputed`], the four
/// H-planes, all in the SAME buffer-local coordinate system (`local = row −
/// strip_y0 + halo_offset`): the strip path passes the scratch H-planes +
/// halo buffers; the whole-plane path passes the full-plane H-planes + the
/// real src/dst planes with `strip_y0 = halo_offset = 0`.
/// [`FoldHSource::SelfBlur`] passes no H-planes — each band produces its own
/// from `raw`, which is the memory-traffic shape (see that type's doc).
/// SelfBlur requires `pools` (the band-local H buffer lives in the band's
/// [`FoldPoolScratch`]) and is refused otherwise.
#[allow(clippy::too_many_arguments)]
fn fold_v1_basic_bands(
    width: usize,
    rows: core::ops::Range<usize>,
    strip_y0: usize,
    halo_offset: usize,
    height: usize,
    h_src: FoldHSource<'_>,
    raw: [&[f32]; 2],
    sums: &mut V1BasicSums,
    pools: Option<(&mut [FoldPoolScratch], BandPoolWork)>,
    parallel: bool,
    // `free`: see [`fold_v1_one_band`] — forwarded verbatim to every band on
    // both the serial and the band-parallel path, so the two stay identical
    // by construction.
    free: crate::fused::FusedWork,
) {
    assert!(
        !matches!(h_src, FoldHSource::SelfBlur) || pools.is_some(),
        "FoldHSource::SelfBlur needs the band pool scratch for its H buffer"
    );
    debug_assert_eq!(rows.start % V1_BAND_ROWS, 0, "strips are 32-row aligned");
    // Band starts, in order. Bands are INDEPENDENT: each reads a clamped
    // window of the shared planes and produces its own sums, so the only
    // cross-band coupling is the accumulation itself.
    //
    // Held in a FIXED array rather than a `Vec`. This function runs once per
    // (strip, channel, scale), and a `Vec::new()` grown by `push` costs one
    // allocation plus up to two reallocs every time — measured at **232
    // allocations per 1152² fast-class compare** against a reused `V2Scratch`
    // (`zensim/tests/fastclass_alloc_steady_state.rs`,
    // `benchmarks/kernel_fastclass_2026-09-05.md` §3.2), i.e. ~4 per
    // (strip, channel), which is exactly this. The bound is structural, not a
    // guess: a strip is at most `STRIP_ROWS` rows and a band is
    // `V1_BAND_ROWS`, so there are at most `V1_BANDS_PER_STRIP` starts. The
    // assert states that rather than trusting it, so a future change to either
    // constant fails loudly here instead of silently truncating a band — which
    // would drop its rows from the sums and move feature bytes.
    let mut starts_buf = [0usize; V1_BANDS_PER_STRIP];
    let mut n_starts = 0usize;
    let mut b = rows.start;
    while b < rows.end {
        assert!(
            n_starts < V1_BANDS_PER_STRIP,
            "band starts overflow: rows {}..{} span {} rows, more than \
             V1_BANDS_PER_STRIP ({V1_BANDS_PER_STRIP}) bands of {V1_BAND_ROWS}",
            rows.start,
            rows.end,
            rows.end - rows.start
        );
        starts_buf[n_starts] = b;
        n_starts += 1;
        b = (b + V1_BAND_ROWS).min(rows.end);
    }
    let starts: &[usize] = &starts_buf[..n_starts];

    // BIT-EXACTNESS OF THE PARALLEL PATH. Each band accumulates into its own
    // zero-initialised `V1BasicSums`, and the merge below runs SEQUENTIALLY IN
    // BAND ORDER — so the sequence of f64 additions is `((0 + b0) + b1) + ...`,
    // exactly what the in-place serial loop performed. (An unordered or tree
    // reduction would NOT be: f64 addition is not associative. The max fields
    // are order-free either way.) Both paths below use the same
    // local-then-merge shape so serial and parallel are identical to each
    // other by construction, not merely by argument.
    #[cfg(feature = "threads")]
    if parallel && starts.len() > 1 {
        use rayon::prelude::*;
        // Each band gets its OWN persistent scratch slot, so nothing is
        // allocated in the hot path. `map_init(FoldPoolScratch::default)` was
        // tried first and measured a NET LOSS: it re-allocates ~580 KB per
        // worker per strip per channel.
        let (slots, work) = match pools {
            Some((s, f)) => (Some(s), f),
            None => (None, BandPoolWork::HOnly),
        };
        let locals: Vec<V1BasicSums> = match slots {
            // CHUNKED over the slots the channel actually keeps
            // (`band_slots_for`). With at least as many slots as bands —
            // every pool of 4+ threads — `per` is 1 and this is exactly the
            // old one-band-per-slot zip. With fewer, a slot's bands run
            // sequentially inside one task, which costs parallelism the pool
            // could not have supplied anyway and saves the slots outright.
            //
            // ORDER, which is the whole bit-exactness argument: `par_chunks`
            // and `par_iter_mut` are both INDEXED, so `collect` yields chunks
            // in band order and each chunk yields its bands in band order —
            // flattening reproduces the serial band sequence exactly, and the
            // merge below is the same left-to-right f64 fold either way.
            Some(slots) => {
                let per = starts.len().div_ceil(slots.len().max(1)).max(1);
                let chunked: Vec<Vec<V1BasicSums>> = starts
                    .par_chunks(per)
                    .zip(slots.par_iter_mut())
                    .map(|(chunk, ps)| {
                        let mut out = Vec::with_capacity(chunk.len());
                        for &b0 in chunk {
                            let mut local = V1BasicSums::at_revision(free.revision());
                            fold_v1_one_band(
                                b0,
                                width,
                                rows.end,
                                strip_y0,
                                halo_offset,
                                height,
                                h_src,
                                raw,
                                &mut local,
                                Some((&mut *ps, work)),
                                free,
                            );
                            out.push(local);
                        }
                        out
                    })
                    .collect();
                debug_assert_eq!(
                    chunked.iter().map(Vec::len).sum::<usize>(),
                    starts.len(),
                    "chunked band fan-out must cover every band exactly once"
                );
                chunked.into_iter().flatten().collect()
            }
            None => starts
                .par_iter()
                .map(|&b0| {
                    let mut local = V1BasicSums::at_revision(free.revision());
                    fold_v1_one_band(
                        b0,
                        width,
                        rows.end,
                        strip_y0,
                        halo_offset,
                        height,
                        h_src,
                        raw,
                        &mut local,
                        None,
                        free,
                    );
                    local
                })
                .collect(),
        };
        for l in &locals {
            sums.merge(l);
        }
        return;
    }
    #[cfg(not(feature = "threads"))]
    let _ = parallel;

    let mut pools = pools;
    for (i, &b0) in starts.iter().enumerate() {
        let mut local = V1BasicSums::at_revision(free.revision());
        fold_v1_one_band(
            b0,
            width,
            rows.end,
            strip_y0,
            halo_offset,
            height,
            h_src,
            raw,
            &mut local,
            pools
                .as_mut()
                .map(|(p, f)| (&mut p[i.min(p.len() - 1)], *f)),
            free,
        );
        sums.merge(&local);
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn finish_channel_scale_at_revision(
    dense: &DenseAccum,
    grad: &GradientAccum,
    sum_blockiness: f64,
    n: usize,
    out: &mut [f64],
    omit_pjnd_fragility: bool,
    revision: FormulaRevision,
) -> (f64, f64) {
    let n_f = n as f64;

    // --- Raw-moment -> central-moment conversion (§A.14 module doc):
    //     replaces `OnlineMoments::finish()`'s Terriberry-tracked
    //     mean/M2/M4 with the standard identity from the SIMD-accumulated
    //     raw power sums. Bit-for-bit different from Terriberry (different
    //     floating-point operation order), numerically equivalent within
    //     the file's 5e-4 relative tolerance (verified by
    //     `simd_matches_scalar_within_tolerance`). ---
    let mean_d = dense.sum_d / n_f;
    let (m2, m4) = if dense.central.n > 0.0 {
        (dense.central.m2 / n_f, dense.central.m4 / n_f)
    } else {
        let raw2 = dense.sum_d2 / n_f;
        let raw3 = dense.sum_d3 / n_f;
        let raw4 = dense.sum_d4 / n_f;
        (
            (raw2 - mean_d * mean_d).max(0.0),
            (raw4 - 4.0 * mean_d * raw3 + 6.0 * mean_d * mean_d * raw2 - 3.0 * mean_d.powi(4))
                .max(0.0),
        )
    };
    let dev2 = m2.sqrt();
    let dev4 = m4.quarter_root(crate::det_math::RootForm::at_revision(Some(revision)));

    // Phase-6 (§A.16): defensive bounds clamp on the FINAL feature value
    // (called once per channel-scale, O(1) not O(pixels) — cheap). Not
    // load-bearing for the shipped algebra-only reformulation (native `/`
    // stays correctly-rounded, so the pre-phase-6 per-pixel `.max(zero)`
    // guards were already sufficient) — kept as low-cost belt-and-braces
    // hardening for every feature whose per-pixel formula was touched this
    // phase (ssim_d_local_v / bounded_sim_v / bounded_excess_v /
    // bounded_excess_pair_v / saturate_v / pjnd_transducer_v), and because
    // a `.recip()`-based variant of these formulas WAS tried and measured
    // safe-but-neutral (§A.16, module doc above) — this clamp is what that
    // path would have needed had it shipped, left in place in case a
    // future session revisits recip on different hardware.
    #[inline]
    fn clamp01(v: f64) -> f64 {
        v.clamp(0.0, 1.0)
    }
    #[inline]
    fn clamp02(v: f64) -> f64 {
        v.clamp(0.0, 2.0)
    }

    out[idx::SSIM_MEAN] = clamp02(mean_d);
    out[idx::SSIM_DEV2] = clamp02(dev2);
    out[idx::SSIM_DEV4] = clamp02(dev4);
    out[idx::ART] = clamp01(dense.sum_art / n_f);
    out[idx::DET] = clamp01(dense.sum_det / n_f);
    out[idx::MSE] = clamp01(dense.sum_mse / n_f);
    out[idx::HF_GAIN] = clamp01(dense.sum_hf_gain / n_f);
    out[idx::HF_LOSS] = clamp01(dense.sum_hf_loss / n_f);
    out[idx::HF_MAG_LOSS] = clamp01(dense.sum_hf_mag_loss / n_f);
    out[idx::SSIM_SOFT_PEAK] = clamp02(dense.ws_peak_ssim.finish());
    out[idx::ART_SOFT_PEAK] = clamp02(dense.ws_peak_art.finish());
    out[idx::DET_SOFT_PEAK] = clamp02(dense.ws_peak_det.finish());
    out[idx::MASKED_SSIM] = clamp02(dense.ws_mask_ssim.finish());
    out[idx::MASKED_ART] = clamp02(dense.ws_mask_art.finish());
    out[idx::MASKED_DET] = clamp02(dense.ws_mask_det.finish());
    out[idx::MASKED_MSE] = clamp02(dense.ws_mask_mse.finish());
    out[idx::IW_SSIM] = clamp02(dense.ws_iw_ssim.finish());
    out[idx::IW_ART] = clamp02(dense.ws_iw_art.finish());
    out[idx::IW_DET] = clamp02(dense.ws_iw_det.finish());
    out[idx::IW_MSE] = clamp02(dense.ws_iw_mse.finish());
    out[idx::PJND_TRANSDUCER] = clamp01(dense.sum_pjnd / n_f);
    if !omit_pjnd_fragility {
        out[idx::PJND_FRAGILITY] = 1.0 - saturate(grad.sum_grad_src / n_f, C_PJND_GRAD);
    }
    out[idx::GMS] = grad.sum_gms / n_f;
    out[idx::PJND_TRANSDUCER_LOW_K] = clamp01(dense.sum_pjnd_lo / n_f);
    out[idx::PJND_TRANSDUCER_HIGH_K] = clamp01(dense.sum_pjnd_hi / n_f);
    out[idx::BLOCKINESS] = sum_blockiness / n_f;
    out[idx::RINGING] = grad.sum_ringing / n_f;
    out[idx::BANDING] = grad.sum_banding / n_f;
    out[idx::EDGE_WIDTH_CHANGE] = 0.0; // filled in by the caller (needs the adjacent scale)

    (grad.sum_grad_src / n_f, grad.sum_grad_dst / n_f)
}

// ============================================================================
// Per-pixel diffmap generator (v2 core)
//
// Spatializes the SIMPLE-MEAN families of the dense/gradient/blockiness
// kernels above into an explicit per-pixel map, so
// `mean_over_pixels(map) == Σ_local weights[local] * feature_local` for
// every family whose FEATURE is, by construction, the unweighted mean of a
// well-defined per-pixel quantity. Scalar-only (no `#[magetypes]`/`incant!`
// dispatch) — this is the correctness-first reference implementation; a
// SIMD-accelerated sibling is a natural follow-up once this is proven right
// (see `tests::v2_diffmap_block_pool_matches_features`, the gate this
// module's own doc requires before anything here is trusted).
// ============================================================================

// ============================================================================
// Top-level entry point
// ============================================================================

/// Per-channel accumulator state for the streaming walk: per-scale totals
/// for every family the walk pools, merged strictly in kernel-strip order.
struct StreamChannelAccums {
    dense: Vec<DenseAccum>,
    grad: Vec<GradientAccum>,
    v1: Vec<V1BasicSums>,
    /// Row-ordered blockiness partials `(sum_v, sum_h)` (P1 canonical).
    /// featacc: [`SumVar`] slots — `Seq` unless a measurement mode is set
    /// (f64-native elements: `c32` resolves to `Seq`, i.e. production
    /// accumulation, per the f64-element rule).
    block: Vec<(crate::featcanon::SumVar, crate::featcanon::SumVar)>,
    /// Band-local planes for the v1 pool replay (`v1_pools`); empty
    /// (never allocated) when the toggle is off.
    /// One scratch per band SLOT within a strip (`STRIP_ROWS /
    /// V1_BAND_ROWS`), so the band-parallel path reuses buffers instead of
    /// allocating ~580 KB per worker per strip — which measured as a net
    /// LOSS before this existed.
    pool_scratch: Vec<FoldPoolScratch>,
}

/// A bounded, reusable owned halo window and its independent v2 strip result.
/// Slots contain no full-image planes. Workers never touch running totals.
#[cfg(feature = "threads")]
struct Rev5StripJob {
    info: crate::feature_v2_stream::StripInfo,
    ch: usize,
    scratch: ScratchV2Strip,
    sized_for: usize,
    result: StreamChannelAccums,
    bands: [V1BasicSums; V1_BANDS_PER_STRIP],
}

// Private policy, chosen by measurement (benchmarks/rev5perf5_budget_design_2026-10-09.md):
// 256 MiB costs 0.7-21.9 % against uncapped at >=4096-wide inputs on 16-32 threads
// (128 MiB: 15.5-46.0 %), at 0.48-0.72x uncapped peak RSS. This bounds owned queue
// payload, not allocator overhead or the whole score.
#[cfg(feature = "threads")]
const REV5_JOB_BUDGET_BYTES: usize = 256 * 1024 * 1024;

#[cfg(feature = "threads")]
fn rev5_job_bytes(max_n: usize) -> Option<usize> {
    use core::mem::size_of;
    // Eleven float planes, the slot itself, and every fixed-length result
    // vector allocated by StreamChannelAccums::new(NUM_SCALES, 1). Queued
    // jobs never allocate the pool scratch's float planes.
    let cell = size_of::<DenseAccum>()
        + size_of::<GradientAccum>()
        + size_of::<AppendAccum>()
        + size_of::<V1BasicSums>()
        + size_of::<(crate::featcanon::SumVar, crate::featcanon::SumVar)>()
        + size_of::<CsfwAccum>()
        + size_of::<Rev4CellAccum>();
    let fixed = size_of::<Rev5StripJob>()
        + crate::NUM_SCALES * cell
        + size_of::<FoldPoolScratch>()
        + crate::NUM_SCALES * size_of::<Vec<(DenseAccum, GradientAccum)>>()
        + 3 * size_of::<(DenseAccum, GradientAccum)>();
    max_n
        .checked_mul(11)?
        .checked_mul(size_of::<f32>())?
        .checked_add(fixed)
}

// Below this many slots the walk keeps the original route. That route runs a
// strip's three channels in parallel (`fuse_channels`) and each channel's v1
// bands in parallel (`band_parallel`); a queued job runs its bands serially.
// Which is faster at a given slot count is measured, not assumed: see
// benchmarks/rev5perf5_budget_design_2026-10-09.md. Both routes produce
// identical bits; the floor changes scheduling only.
#[cfg(feature = "threads")]
const REV5_MIN_JOB_SLOTS: usize = 3;

#[cfg(feature = "threads")]
fn rev5_job_limit(max_n: usize, threads: usize, budget: usize) -> usize {
    let limit = rev5_job_bytes(max_n).map_or(0, |bytes| threads.min(16).min(budget / bytes));
    if limit < REV5_MIN_JOB_SLOTS { 0 } else { limit }
}

#[cfg(feature = "threads")]
fn rev5_prepare_jobs(jobs: &mut Vec<Rev5StripJob>, limit: usize, max_n: usize) {
    // Drop excess slots BEFORE growing parent scratch or new job planes.
    // A narrower subsequent pair cannot keep oversized cached planes outside
    // the current request's byte accounting.
    jobs.truncate(limit);
    for job in jobs.iter_mut() {
        if job.sized_for > max_n {
            job.scratch = ScratchV2Strip::new(0);
            job.sized_for = 0;
        }
    }
    if jobs.capacity() != limit {
        let old = core::mem::take(jobs);
        *jobs = Vec::with_capacity(limit);
        jobs.extend(old);
    }
}

#[cfg(feature = "threads")]
impl Rev5StripJob {
    fn new(info: crate::feature_v2_stream::StripInfo, ch: usize) -> Self {
        Self {
            info,
            ch,
            scratch: ScratchV2Strip::new(0),
            sized_for: 0,
            result: StreamChannelAccums::at_revision(crate::NUM_SCALES, 1, FormulaRevision::Rev5),
            bands: core::array::from_fn(|_| V1BasicSums::at_revision(FormulaRevision::Rev5)),
        }
    }

    /// Take the strip and size the scratch for its window.
    fn prepare(
        &mut self,
        info: crate::feature_v2_stream::StripInfo,
        ch: usize,
        revision: FormulaRevision,
    ) {
        self.info = info;
        self.ch = ch;
        let n = info.plane_w * info.wide_h();
        let threads = rayon::current_num_threads();
        let panel = (threads >= 8)
            .then(|| {
                crate::blur::fused_panel_hbuf_len(
                    info.plane_w,
                    info.wide_h(),
                    BLUR_RADIUS,
                    revision,
                )
            })
            .flatten();
        let panel_act = panel.is_some() && (threads >= 12 || info.plane_w >= 2048);
        let need_h01 = if panel_act { panel.unwrap() } else { n };
        let need_h23 = panel.unwrap_or(n);
        if n > self.sized_for
            || need_h01 > self.scratch.mu1_h.len()
            || need_h23 > self.scratch.ssq_h.len()
        {
            // Release the previous allocation before constructing its larger
            // replacement, so both plane sets never coexist inside the cap.
            self.scratch = ScratchV2Strip::new(0);
            self.sized_for = 0;
            self.scratch = rev5_job_scratch_sized(n, need_h01, need_h23);
            self.sized_for = n;
        }
    }

    fn gather(
        &mut self,
        producer: &crate::feature_v2_stream::StripPlaneProducer<'_>,
        info: crate::feature_v2_stream::StripInfo,
        ch: usize,
        borrow_source: bool,
        revision: FormulaRevision,
    ) {
        use crate::feature_v2_stream::Side;
        self.prepare(info, ch, revision);
        let n = info.plane_w * info.wide_h();
        for (side, out) in [
            (Side::Source, &mut self.scratch.src_wide),
            (Side::Distorted, &mut self.scratch.dst_wide),
        ] {
            if side == Side::Source && borrow_source {
                continue;
            }
            if let Some(window) = producer.wide_window(side, ch, &info) {
                out[..n].copy_from_slice(window);
            } else {
                producer.fill_wide(side, ch, &info, &mut out[..n]);
            }
        }
    }
}

#[cfg(feature = "threads")]
fn rev5_job_scratch_sized(n: usize, need_h01: usize, need_h23: usize) -> ScratchV2Strip {
    let mut scratch = ScratchV2Strip::new_for(n, StripPlaneNeeds::NONE);
    for plane in [&mut scratch.mu1_h, &mut scratch.mu2_h] {
        plane.resize(need_h01, 0.0);
    }
    for plane in [&mut scratch.ssq_h, &mut scratch.s12_h] {
        plane.resize(need_h23, 0.0);
    }
    for plane in [
        &mut scratch.mu1,
        &mut scratch.mu2,
        &mut scratch.ssq,
        &mut scratch.s12,
        &mut scratch.activity,
    ] {
        plane.resize(n, 0.0);
    }
    scratch
}

#[cfg(feature = "threads")]
fn rev5_cached_window<'a>(
    reference: Option<&'a [crate::streaming::XybPyramidLevel]>,
    info: &crate::feature_v2_stream::StripInfo,
    ch: usize,
) -> Option<&'a [f32]> {
    if !info.interior() {
        return None;
    }
    let (planes, width, height) = &reference?[info.scale];
    debug_assert_eq!((*width, *height), (info.plane_w, info.plane_h));
    Some(&planes[ch][(info.y0 - HALO_P) * width..(info.y0 + info.strip_h + HALO_P) * width])
}

#[cfg(feature = "threads")]
fn rev5_job_blur(
    info: &crate::feature_v2_stream::StripInfo,
    scratch: &mut ScratchV2Strip,
    revision: FormulaRevision,
    source: Option<&[f32]>,
) {
    let n = info.plane_w * info.wide_h();
    let ScratchV2Strip {
        src_wide,
        dst_wide,
        mu1_h,
        mu2_h,
        ssq_h,
        s12_h,
        mu1,
        mu2,
        ssq,
        s12,
        activity,
        ..
    } = scratch;
    let src = source.unwrap_or(&src_wide[..n]);
    // The moments in one pass where both blurs run their per-output trees:
    // the horizontal planes then live a column panel at a time in the first
    // rows of `mu1_h`..`s12_h` instead of filling them. Only pools of eight or
    // more threads take it, where the jobs' planes contend for the cache
    // (paired, B at revision 7, 1507×2048 / 1024²: eight threads −3.6% /
    // +0.1%, sixteen on eight cores −22.0% / −16.4%, 32 −10.8% / −3.1%); four
    // threads ran +2.4% / −3.0% and one thread 1–2% slower on the panels'
    // shorter row runs, so smaller pools and the serial walk keep two passes.
    let threads = rayon::current_num_threads();
    let h01_cap = mu1_h.len().min(n);
    let h23_cap = ssq_h.len().min(n);
    let fused = threads >= 8
        && crate::blur::fused_blur_hv_ssim_at_revision(
            src,
            &dst_wide[..n],
            &mut mu1[..n],
            &mut mu2[..n],
            &mut ssq[..n],
            &mut s12[..n],
            info.plane_w,
            info.wide_h(),
            BLUR_RADIUS,
            revision,
            [
                &mut mu1_h[..h01_cap],
                &mut mu2_h[..h01_cap],
                &mut ssq_h[..h23_cap],
                &mut s12_h[..h23_cap],
            ],
        );
    if !fused {
        fused_blur_h_ssim_banded(
            src,
            &dst_wide[..n],
            &mut mu1_h[..n],
            &mut mu2_h[..n],
            &mut ssq_h[..n],
            &mut s12_h[..n],
            info.plane_w,
            info.wide_h(),
            false,
            revision,
        );
    }
    if !fused {
        for (horizontal, vertical) in [
            (&mu1_h[..n], &mut mu1[..n]),
            (&mu2_h[..n], &mut mu2[..n]),
            (&ssq_h[..n], &mut ssq[..n]),
            (&s12_h[..n], &mut s12[..n]),
        ] {
            crate::blur::box_blur_v_from_copy_at_revision(
                horizontal,
                vertical,
                info.plane_w,
                info.wide_h(),
                BLUR_RADIUS,
                revision,
            );
        }
    }
    // The activity plane in one pass where its blurs run their per-output
    // trees, `mu1_h` and `mu2_h` holding a panel's rows. Enabled on >=12-thread
    // pools (covering M-series 12T and x86 16T+) and on >=2048-wide strips at
    // >=8 threads so `mu1_h`/`mu2_h` never grow to full strip planes on 4K+.
    if !(fused
        && (threads >= 12 || info.plane_w >= 2048)
        && crate::blur::activity_at_revision(
            src,
            &mu1[..n],
            &mut activity[..n],
            info.plane_w,
            info.wide_h(),
            BLUR_RADIUS,
            revision,
            &mut mu1_h[..h01_cap],
            &mut mu2_h[..h01_cap],
        ))
    {
        crate::simd_ops::abs_diff_into(src, &mu1[..n], &mut mu1_h[..n]);
        crate::blur::box_blur_1pass_at_revision(
            &mu1_h[..n],
            &mut activity[..n],
            &mut mu2_h[..n],
            info.plane_w,
            info.wide_h(),
            BLUR_RADIUS,
            revision,
        );
    }
}

/// One queued strip job's work: phase A into its own planes, phase B into its
/// own partials (and its retained rows when `output` is given). Runs on any
/// thread; [`rev5_merge_job`] adds the partials to the walk's totals.
#[cfg(feature = "threads")]
#[allow(clippy::too_many_arguments)]
fn rev5_execute_job(
    job: &mut Rev5StripJob,
    compute: &ComputeSet,
    toggles: V2NewFeatureToggles,
    fold_v1: bool,
    reference: Option<&[crate::streaming::XybPyramidLevel]>,
) {
    let info = &job.info;
    let scale = info.scale;
    let local = compute.at_scale(scale);
    let toggles = V2NewFeatureToggles {
        v1_pools: local.v1_pools,
        v1_only: false,
        gradient_features: local.gradient,
        // This running sum must be accumulated in original pixel order.
        blockiness: false,
        ..toggles
    };
    job.result.dense[scale] = DenseAccum::default();
    job.result.grad[scale] = GradientAccum::default();
    let cached_source = rev5_cached_window(reference, info, job.ch);
    // Revision 7: the strip's blockiness lane partials, here in the
    // parallel job (both branches below); the merge after the batch adds
    // them in strip order.
    if local.blockiness && local.formula_revision.row_lanes() {
        let n = info.plane_w * info.wide_h();
        let src = cached_source.unwrap_or(&job.scratch.src_wide[..n]);
        let mode = crate::featcanon::mode(local.formula_revision);
        let (v, h) = &mut job.result.block[scale];
        *v = crate::featcanon::SumVar::f64_elems(mode);
        *h = crate::featcanon::SumVar::f64_elems(mode);
        blockiness_sparse_strip_wide(
            src,
            &job.scratch.dst_wide[..n],
            info.plane_w,
            info.y0,
            info.strip_h,
            local.formula_revision,
            v,
            h,
        );
    }
    rev5_job_blur(
        info,
        &mut job.scratch,
        compute.formula_revision,
        cached_source,
    );
    let n = info.plane_w * info.wide_h();
    let src = cached_source.unwrap_or(&job.scratch.src_wide[..n]);
    stream_phase_b(
        &job.scratch,
        src,
        &job.scratch.dst_wide[..n],
        info,
        toggles,
        false,
        true,
        false,
        false,
        local.fused_work(job.ch, scale),
        &mut job.result,
    );
    if fold_v1 {
        let raw = [src, &job.scratch.dst_wide[..n]];
        let vertical = FoldHSource::Vertical([
            &job.scratch.mu1[..n],
            &job.scratch.mu2[..n],
            &job.scratch.ssq[..n],
            &job.scratch.s12[..n],
        ]);
        let mut b0 = info.y0;
        for band in &mut job.bands[..info.strip_h.div_ceil(V1_BAND_ROWS)] {
            *band = V1BasicSums::at_revision(FormulaRevision::Rev5);
            b0 = fold_v1_one_band(
                b0,
                info.plane_w,
                info.y0 + info.strip_h,
                info.y0,
                HALO_P,
                info.plane_h,
                vertical,
                raw,
                band,
                None,
                local.fused_work(job.ch, scale),
            );
        }
    }
}

/// Add one executed strip job's partials to the walk's totals. Jobs merge
/// once each, in the producer's order; do not reorder or tree-reduce them.
#[cfg(feature = "threads")]
fn rev5_merge_job(
    job: &Rev5StripJob,
    compute: &ComputeSet,
    fold_v1: bool,
    totals: &mut [StreamChannelAccums; 3],
    reference: Option<&[crate::streaming::XybPyramidLevel]>,
) {
    let info = &job.info;
    let scale = info.scale;
    let local = compute.at_scale(scale);
    let total = &mut totals[job.ch];
    total.dense[scale].accumulate(&job.result.dense[scale]);
    total.grad[scale].accumulate(&job.result.grad[scale]);
    if fold_v1 {
        // Preserve each canonical 32-row band addition, never merge a
        // pre-reduced strip sum into the running basic accumulator.
        for band in &job.bands[..info.strip_h.div_ceil(V1_BAND_ROWS)] {
            total.v1[scale].merge(band);
        }
    }
    if local.blockiness {
        let (sum_v, sum_h) = &mut total.block[scale];
        if local.formula_revision.row_lanes() {
            let (v, h) = &job.result.block[scale];
            sum_v.merge_from(v);
            sum_h.merge_from(h);
        } else {
            let n = info.plane_w * info.wide_h();
            let src =
                rev5_cached_window(reference, info, job.ch).unwrap_or(&job.scratch.src_wide[..n]);
            let dst = &job.scratch.dst_wide[..n];
            blockiness_sparse_strip_wide(
                src,
                dst,
                info.plane_w,
                info.y0,
                info.strip_h,
                local.formula_revision,
                sum_v,
                sum_h,
            );
        }
    }
}

/// Queued strip jobs without batch barriers, for walks that retain nothing
/// and read no cached reference: each gathered job is spawned on the rayon
/// pool at once, finished jobs come back over a channel and merge in the
/// producer's order ([`rev5_merge_job`], the batch runner's merge), and the
/// producer waits only when `limit` jobs are in flight. The merge order is the
/// batch runner's, so every value has the batch runner's bits; the producer
/// gathers and converts while the pool computes.
#[cfg(feature = "threads")]
struct Rev5Pipeline {
    compute: ComputeSet,
    fold_v1: bool,
    limit: usize,
    free: Vec<Rev5StripJob>,
    in_flight: usize,
    next_seq: usize,
    merge_seq: usize,
    done: std::collections::BTreeMap<usize, Rev5StripJob>,
    tx: std::sync::mpsc::Sender<(usize, std::thread::Result<Rev5StripJob>)>,
    rx: std::sync::mpsc::Receiver<(usize, std::thread::Result<Rev5StripJob>)>,
}

#[cfg(feature = "threads")]
impl Rev5Pipeline {
    fn new(compute: ComputeSet, fold_v1: bool, limit: usize, free: Vec<Rev5StripJob>) -> Self {
        let (tx, rx) = std::sync::mpsc::channel();
        Self {
            compute,
            fold_v1,
            limit,
            free,
            in_flight: 0,
            next_seq: 0,
            merge_seq: 0,
            done: std::collections::BTreeMap::new(),
            tx,
            rx,
        }
    }

    /// A job slot for the next strip, merging finished jobs (oldest first)
    /// until fewer than `limit` are in flight.
    fn slot(
        &mut self,
        info: crate::feature_v2_stream::StripInfo,
        ch: usize,
        totals: &mut [StreamChannelAccums; 3],
    ) -> Rev5StripJob {
        while self.in_flight >= self.limit {
            self.wait(totals);
        }
        self.free
            .pop()
            .unwrap_or_else(|| Rev5StripJob::new(info, ch))
    }

    /// Spawn a gathered job.
    fn submit(&mut self, mut job: Rev5StripJob, toggles: V2NewFeatureToggles) {
        let (seq, tx, compute, fold_v1) =
            (self.next_seq, self.tx.clone(), self.compute, self.fold_v1);
        self.next_seq += 1;
        self.in_flight += 1;
        rayon::spawn(move || {
            let run = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                rev5_execute_job(&mut job, &compute, toggles, fold_v1, None);
            }));
            // The walk owns the receiver until every spawned job reports.
            let _ = tx.send((seq, run.map(|()| job)));
        });
    }

    /// Take at least one finished job and merge every job that is next in
    /// order. A rayon worker waiting here runs pending pool work instead of
    /// blocking, so a walk called from inside the pool cannot starve its own
    /// jobs.
    fn wait(&mut self, totals: &mut [StreamChannelAccums; 3]) {
        let mut got = None;
        while got.is_none() {
            match self.rx.try_recv() {
                Ok(m) => got = Some(m),
                Err(std::sync::mpsc::TryRecvError::Empty) => match rayon::yield_now() {
                    Some(rayon::Yield::Executed) => {}
                    Some(rayon::Yield::Idle) => std::thread::yield_now(),
                    None => got = Some(self.rx.recv().expect("strip job channel")),
                },
                Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                    unreachable!("the pipeline holds a sender")
                }
            }
        }
        let mut next = got;
        while let Some((seq, run)) = next.take() {
            let job = run.unwrap_or_else(|payload| std::panic::resume_unwind(payload));
            self.done.insert(seq, job);
            next = self.rx.try_recv().ok();
        }
        while let Some(job) = self.done.remove(&self.merge_seq) {
            rev5_merge_job(&job, &self.compute, self.fold_v1, totals, None);
            self.merge_seq += 1;
            self.in_flight -= 1;
            self.free.push(job);
        }
    }

    /// Finish and merge every job in flight; returns the job slots.
    fn drain(&mut self, totals: &mut [StreamChannelAccums; 3]) {
        while self.in_flight > 0 {
            self.wait(totals);
        }
    }
}

/// A finished task of [`rev5_block_walk`]: a produced chunk (side, chunk
/// index) or a strip job (sequence number).
#[cfg(feature = "threads")]
enum BlockWalkMsg {
    Chunk(
        usize,
        usize,
        std::thread::Result<crate::feature_v2_blocks::ChunkPlanes>,
    ),
    // Boxed: a job slot is about 21 KB, a chunk message about 120 bytes.
    Job(usize, std::thread::Result<Box<Rev5StripJob>>),
}

#[cfg(feature = "threads")]
#[allow(clippy::too_many_arguments)]
fn rev5_block_walk<const ALL_CHANNELS: bool>(
    source: &dyn ImageSource,
    distorted: &dyn ImageSource,
    dims: &[(usize, usize)],
    compute: &ComputeSet,
    toggles: V2NewFeatureToggles,
    fold_v1: bool,
    limit: usize,
    omit_scale0_xb: bool,
    slots: &mut Vec<Rev5StripJob>,
    pool: &std::sync::Arc<crate::feature_v2_blocks::BlockPool>,
    totals: &mut [StreamChannelAccums; 3],
    stop: Option<&dyn enough::Stop>,
) {
    use crate::feature_v2_blocks::{CHUNK_ROWS, RowBlock, gather_window, produce_chunk};
    use crate::feature_v2_stream::StripInfo;
    use std::collections::{BTreeMap, VecDeque};
    use std::sync::Arc;

    let n_scales = dims.len();
    let (w0, h0) = dims[0];
    let n_chunks = h0.div_ceil(CHUNK_ROWS);
    let threads = rayon::current_num_threads().max(2);
    // Bound lookahead and concurrent strip-scratch slots by width so 4K/12 MP
    // walks stay L3-resident instead of buffering 512 scale-0 rows + 12×17 MiB
    // strip scratch sets (~320 MiB) while keeping <=1600px geometries unchanged.
    let ahead_chunks = if w0 > 1600 {
        threads.min(4)
    } else {
        threads.min(8)
    };
    let ahead = ahead_chunks * CHUNK_ROWS;
    let prod_limit = 2 * ahead_chunks;
    let scratch_cap = if w0 > 1600 {
        let per_job = w0 * (STRIP_ROWS + 2 * HALO_P) * 7 * core::mem::size_of::<f32>();
        (134_217_728usize / per_job.max(1)).clamp(6, 12)
    } else {
        12
    };
    let limit = limit.min(scratch_cap);
    // The streaming producer's conversion revision.
    let revision = toggles.formula_revision;
    let compute = *compute;

    rayon::in_place_scope(|scope| {
        let (tx, rx) = std::sync::mpsc::channel::<BlockWalkMsg>();
        // Retained blocks per side, channel and scale, in row order; rows
        // `[.., hi[scale])` are produced on both sides.
        let mut planes: [[Vec<VecDeque<Arc<RowBlock>>>; 3]; 2] = core::array::from_fn(|_| {
            core::array::from_fn(|_| (0..n_scales).map(|_| VecDeque::new()).collect())
        });
        let mut hi = vec![0usize; n_scales];
        let mut arrived: BTreeMap<usize, [Option<crate::feature_v2_blocks::ChunkPlanes>; 2]> =
            BTreeMap::new();
        let mut appended = 0usize;
        let mut next_chunk = 0usize;
        let mut prod_in_flight = 0usize;
        let mut next_ks = vec![0usize; n_scales];
        // The next channel to submit within each scale's current strip.
        let mut next_ch = vec![0usize; n_scales];
        let mut free = core::mem::take(slots);
        // Strip scratch released by finished jobs whose merge does not read
        // it (every job but revision-5/6 blockiness, which the merge sums
        // from the job's windows): `limit` bounds the scratch in use, so a
        // finished job never holds its planes while it waits to merge.
        let mut free_scratch: Vec<(ScratchV2Strip, usize)> = Vec::new();
        let (mut in_scratch, mut pending) = (0usize, 0usize);
        let (mut next_seq, mut merge_seq) = (0usize, 0usize);
        let mut done: BTreeMap<usize, Rev5StripJob> = BTreeMap::new();
        let mut stopped = false;
        let keeps_scratch = |scale: usize| {
            let local = compute.at_scale(scale);
            local.blockiness && !local.formula_revision.row_lanes()
        };

        let strip_at = |s: usize, ks: usize| {
            let (plane_w, plane_h) = dims[s];
            let y0 = ks * STRIP_ROWS;
            (y0 < plane_h).then(|| StripInfo {
                scale: s,
                y0,
                strip_h: STRIP_ROWS.min(plane_h - y0),
                plane_w,
                plane_h,
            })
        };
        // The scale-0 rows that make a strip's window complete.
        let need0 = |info: &StripInfo| {
            ((info.y0 + info.strip_h + HALO_P).min(info.plane_h) << info.scale).min(h0)
        };

        loop {
            if !stopped && stop.is_some_and(|token| token.check().is_err()) {
                stopped = true;
            }

            // Production, a bounded distance past the next strip's rows.
            if !stopped {
                let want0 = (0..n_scales)
                    .filter_map(|s| strip_at(s, next_ks[s]).map(|info| need0(&info)))
                    .min()
                    .unwrap_or(h0);
                while next_chunk < n_chunks
                    && prod_in_flight + 2 <= prod_limit
                    && next_chunk * CHUNK_ROWS < want0 + ahead
                {
                    let k = next_chunk;
                    for side in 0..2 {
                        let tx = tx.clone();
                        scope.spawn(move |_| {
                            let run =
                                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                                    if side == 0 {
                                        produce_chunk(
                                            source,
                                            k,
                                            dims,
                                            omit_scale0_xb,
                                            revision,
                                            pool,
                                        )
                                    } else {
                                        produce_chunk(
                                            distorted,
                                            k,
                                            dims,
                                            omit_scale0_xb,
                                            revision,
                                            pool,
                                        )
                                    }
                                }));
                            // The walk holds the receiver until every task reports.
                            let _ = tx.send(BlockWalkMsg::Chunk(side, k, run));
                        });
                    }
                    next_chunk += 1;
                    prod_in_flight += 2;
                }
            }

            // Every ready strip, shallowest scale first, while job slots last.
            'emit: for s in 0..n_scales {
                if stopped {
                    break;
                }
                while let Some(info) = strip_at(s, next_ks[s]) {
                    if hi[s] < (info.y0 + info.strip_h + HALO_P).min(info.plane_h) {
                        break;
                    }
                    if next_ch[s] == 0 && compute.scale_dead(s) {
                        #[cfg(test)]
                        SKIPPED_SCALES.with_borrow_mut(|v| *v |= 1 << s);
                        next_ch[s] = 3;
                    }
                    let local = compute.at_scale(s);
                    let strip_toggles = V2NewFeatureToggles {
                        v1_pools: local.v1_pools,
                        v1_only: !local.v2_blocks,
                        gradient_features: local.gradient,
                        blockiness: local.blockiness,
                        ..toggles
                    };
                    while next_ch[s] < 3 {
                        let ch = next_ch[s];
                        if !ALL_CHANNELS && !compute.channel_active(s, ch) {
                            next_ch[s] += 1;
                            continue;
                        }
                        if in_scratch >= limit {
                            break 'emit;
                        }
                        let lo = info.y0.saturating_sub(HALO_P);
                        let top = (info.y0 + info.strip_h + HALO_P).min(info.plane_h);
                        let window = |side: usize| -> Vec<Arc<RowBlock>> {
                            planes[side][ch][s]
                                .iter()
                                .filter(|b| b.end() > lo && b.r0() < top)
                                .cloned()
                                .collect()
                        };
                        let (src_blocks, dst_blocks) = (window(0), window(1));
                        let mut job = free.pop().unwrap_or_else(|| Rev5StripJob::new(info, ch));
                        if job.sized_for == 0
                            && let Some((scratch, sized_for)) = free_scratch.pop()
                        {
                            job.scratch = scratch;
                            job.sized_for = sized_for;
                        }
                        job.prepare(info, ch, revision);
                        let (seq, tx) = (next_seq, tx.clone());
                        scope.spawn(move |_| {
                            let run =
                                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                                    let n = info.plane_w * info.wide_h();
                                    gather_window(
                                        &src_blocks,
                                        &info,
                                        &mut job.scratch.src_wide[..n],
                                    );
                                    gather_window(
                                        &dst_blocks,
                                        &info,
                                        &mut job.scratch.dst_wide[..n],
                                    );
                                    drop((src_blocks, dst_blocks));
                                    rev5_execute_job(
                                        &mut job,
                                        &compute,
                                        strip_toggles,
                                        fold_v1,
                                        None,
                                    );
                                }));
                            let _ = tx.send(BlockWalkMsg::Job(seq, run.map(|()| Box::new(job))));
                        });
                        next_seq += 1;
                        in_scratch += 1;
                        pending += 1;
                        next_ch[s] += 1;
                    }
                    next_ks[s] += 1;
                    next_ch[s] = 0;
                    // Retire the blocks no later strip of this scale reads.
                    let floor = strip_at(s, next_ks[s])
                        .map_or(usize::MAX, |next| next.y0.saturating_sub(HALO_P));
                    for side in &mut planes {
                        for ch in side.iter_mut() {
                            while ch[s].front().is_some_and(|b| b.end() <= floor) {
                                ch[s].pop_front();
                            }
                        }
                    }
                }
            }

            let emitted = (0..n_scales).all(|s| strip_at(s, next_ks[s]).is_none());
            if (emitted || stopped) && pending == 0 && prod_in_flight == 0 {
                break;
            }

            // Wait for at least one finished task, then take every other
            // finished one. A rayon worker waiting here runs pending pool work.
            let mut msg = None;
            while msg.is_none() {
                match rx.try_recv() {
                    Ok(m) => msg = Some(m),
                    Err(std::sync::mpsc::TryRecvError::Empty) => match rayon::yield_now() {
                        Some(rayon::Yield::Executed) => {}
                        Some(rayon::Yield::Idle) => std::thread::yield_now(),
                        None => msg = Some(rx.recv().expect("block walk channel")),
                    },
                    Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                        unreachable!("the walk holds a sender")
                    }
                }
            }
            while let Some(m) = msg.take() {
                match m {
                    BlockWalkMsg::Chunk(side, k, run) => {
                        prod_in_flight -= 1;
                        let chunk =
                            run.unwrap_or_else(|payload| std::panic::resume_unwind(payload));
                        arrived.entry(k).or_default()[side] = Some(chunk);
                        while let Some(both) = arrived.get(&appended)
                            && both.iter().all(Option::is_some)
                        {
                            let both = arrived.remove(&appended).expect("present");
                            for (side, chunk) in both.into_iter().enumerate() {
                                for (ch, scales) in chunk.expect("present").into_iter().enumerate()
                                {
                                    for (s, block) in scales.into_iter().enumerate() {
                                        if let Some(block) = block {
                                            if ch == 1 {
                                                hi[s] = hi[s].max(block.end());
                                            }
                                            planes[side][ch][s].push_back(block);
                                        }
                                    }
                                }
                            }
                            appended += 1;
                        }
                    }
                    BlockWalkMsg::Job(seq, run) => {
                        let mut job =
                            *run.unwrap_or_else(|payload| std::panic::resume_unwind(payload));
                        if !keeps_scratch(job.info.scale) {
                            let scratch =
                                core::mem::replace(&mut job.scratch, ScratchV2Strip::new(0));
                            free_scratch.push((scratch, core::mem::take(&mut job.sized_for)));
                            in_scratch -= 1;
                        }
                        done.insert(seq, job);
                        while let Some(job) = done.remove(&merge_seq) {
                            rev5_merge_job(&job, &compute, fold_v1, totals, None);
                            if keeps_scratch(job.info.scale) {
                                in_scratch -= 1;
                            }
                            merge_seq += 1;
                            pending -= 1;
                            free.push(job);
                        }
                    }
                }
                msg = rx.try_recv().ok();
            }
        }
        // Reattach the released scratch so the next walk's first `limit`
        // slots keep their planes.
        free.sort_by_key(|job| core::cmp::Reverse(job.sized_for));
        for job in free.iter_mut().filter(|job| job.sized_for == 0) {
            let Some((scratch, sized_for)) = free_scratch.pop() else {
                break;
            };
            job.scratch = scratch;
            job.sized_for = sized_for;
        }
        free.sort_by_key(|job| core::cmp::Reverse(job.sized_for));
        *slots = free;
    });
}

#[cfg(feature = "threads")]
fn rev5_run_jobs(
    jobs: &mut [Rev5StripJob],
    compute: &ComputeSet,
    toggles: V2NewFeatureToggles,
    fold_v1: bool,
    totals: &mut [StreamChannelAccums; 3],
    reference: Option<&[crate::streaming::XybPyramidLevel]>,
) {
    use rayon::prelude::*;
    jobs.par_iter_mut()
        .for_each(|job| rev5_execute_job(job, compute, toggles, fold_v1, reference));
    // Every cell's kernel partial is merged once, in the producer's order.
    // Do not replace this loop with a parallel/tree reduction.
    for job in jobs.iter() {
        rev5_merge_job(job, compute, fold_v1, totals, reference);
    }
}

impl StreamChannelAccums {
    /// `n_band_slots` is the number of band scratches this channel keeps —
    /// see [`band_slots_for`]. It is a CAPACITY, not a tiling: bands are
    /// chunked across whatever slots exist (`fold_v1_basic_bands`), so any
    /// count in `1..=V1_BANDS_PER_STRIP` computes the same bytes.
    fn at_revision(n_scales: usize, n_band_slots: usize, revision: FormulaRevision) -> Self {
        Self {
            dense: vec![DenseAccum::default(); n_scales],
            grad: vec![GradientAccum::default(); n_scales],
            v1: vec![V1BasicSums::at_revision(revision); n_scales],
            block: vec![
                (
                    crate::featcanon::SumVar::f64_elems(crate::featcanon::mode(revision)),
                    crate::featcanon::SumVar::f64_elems(crate::featcanon::mode(revision))
                );
                n_scales
            ],
            pool_scratch: (0..n_band_slots.clamp(1, V1_BANDS_PER_STRIP))
                .map(|_| FoldPoolScratch::default())
                .collect(),
        }
    }
}

/// How many [`FoldPoolScratch`] slots one channel needs — the fold-footprint
/// lane's answer to "why is the fold heavier than buffered below ~2.5 MP".
///
/// The band scratch is the fold's single largest term (measured: 33 % of the
/// walk's peak heap at every size, `benchmarks/fold_footprint_2026-08-31.md`),
/// and it was sized by the FAN-OUT SHAPE — `V1_BANDS_PER_STRIP` slots per
/// channel × 3 channels = 12 band buffers — regardless of how many could ever
/// be live. Buffered's equivalent (`streaming`'s `ScaleBuffers`, 7 planes over
/// the same 42-row band) is sized by the WORKER COUNT, via `map_init`: one per
/// rayon worker. At one thread that is 12 buffers against buffered's 1, on
/// identical work, and it is most of the gap.
///
/// A band cannot run without a thread to run it on, so `min(bands, threads)`
/// is the count that can ever be simultaneously live inside one channel task
/// (rayon nests: a channel's band `par_iter` can be stolen by every thread in
/// the pool). Above that the extra slots are memory nothing can reach.
///
/// Byte-neutral: which scratch a band borrows cannot reach a feature, because
/// every band fully overwrites the region it reads and merges into its own
/// zero-initialised `V1BasicSums`, which are then reduced in BAND ORDER either
/// way (`fold_v1_basic_bands`). `fold_engine_parity` sweeps rayon pools
/// 1/2/3/8/16, which is now also a sweep of this function's output (1/2/3/4/4).
fn band_slots_for(band_parallel: bool) -> usize {
    #[cfg(feature = "threads")]
    let n = if band_parallel {
        V1_BANDS_PER_STRIP.min(rayon::current_num_threads().max(1))
    } else {
        1
    };
    #[cfg(not(feature = "threads"))]
    let n = {
        let _ = band_parallel;
        1usize
    };
    n
}

/// One (strip, channel)'s wide input windows: zero-copy slices of the
/// producer's rolling planes for interior strips, or the scratch
/// `src_wide`/`dst_wide` buffers filled via `fill_wide` when the strip
/// touches the true top/bottom (reflection must be materialized). Both
/// forms hold IDENTICAL bytes for identical rows (C1's producer gate), so
/// every downstream kernel is bitwise-indifferent to which one it reads —
/// the zero-copy path just skips two `n_wide` memcpys per channel-strip.
/// Re-derive one (strip, channel)'s wide windows for a SHARED-borrow
/// consumer (phase B): zero-copy producer slices for interior strips, or
/// the scratch buffers phase A filled for edge strips. Identical bytes
/// either way (C1's producer gate).
fn stream_windows_shared<'w>(
    producer: &'w crate::feature_v2_stream::StripPlaneProducer<'_>,
    info: &crate::feature_v2_stream::StripInfo,
    ch: usize,
    scr: &'w ScratchV2Strip,
) -> (&'w [f32], &'w [f32]) {
    use crate::feature_v2_stream::Side;
    let n_wide = info.plane_w * info.wide_h();
    match (
        producer.wide_window(Side::Source, ch, info),
        producer.wide_window(Side::Distorted, ch, info),
    ) {
        (Some(sw), Some(dw)) => (sw, dw),
        _ => (&scr.src_wide[..n_wide], &scr.dst_wide[..n_wide]),
    }
}

#[cfg_attr(not(feature = "threads"), allow(dead_code))]
fn stream_gather_windows(
    producer: &crate::feature_v2_stream::StripPlaneProducer<'_>,
    info: &crate::feature_v2_stream::StripInfo,
    ch: usize,
    scr: &mut ScratchV2Strip,
) {
    use crate::feature_v2_stream::Side;
    let n_wide = info.plane_w * info.wide_h();
    if producer.wide_window(Side::Source, ch, info).is_none()
        || producer.wide_window(Side::Distorted, ch, info).is_none()
    {
        producer.fill_wide(Side::Source, ch, info, &mut scr.src_wide[..n_wide]);
        producer.fill_wide(Side::Distorted, ch, info, &mut scr.dst_wide[..n_wide]);
    }
}

fn stream_phase_a(
    producer: &crate::feature_v2_stream::StripPlaneProducer<'_>,
    info: &crate::feature_v2_stream::StripInfo,
    ch: usize,
    want_bs2: bool,
    want_act_dst: bool,
    want_v2: bool,
    // `parallel`: row-band-parallelise the H-blur
    // (`fused_blur_h_ssim_banded`). The channel fan-out above is only 3-way,
    // so on a >3-thread pool phase A is the walk's occupancy floor; bands are
    // its second axis.
    parallel: bool,
    scr: &mut ScratchV2Strip,
    revision: FormulaRevision,
) {
    use crate::feature_v2_stream::Side;
    let width = info.plane_w;
    let wide_h = info.wide_h();
    let n_wide = width * wide_h;
    let ScratchV2Strip {
        src_wide,
        dst_wide,
        mu1_h,
        mu2_h,
        ssq_h,
        s12_h,
        mu1,
        mu2,
        ssq,
        s12,
        abs_src,
        activity_tmp,
        activity,
        bs2,
        activity_dst,
    } = scr;
    let (src_win, dst_win): (&[f32], &[f32]) = match (
        producer.wide_window(Side::Source, ch, info),
        producer.wide_window(Side::Distorted, ch, info),
    ) {
        (Some(sw), Some(dw)) => (sw, dw),
        _ => {
            producer.fill_wide(Side::Source, ch, info, &mut src_wide[..n_wide]);
            producer.fill_wide(Side::Distorted, ch, info, &mut dst_wide[..n_wide]);
            (&src_wide[..n_wide], &dst_wide[..n_wide])
        }
    };
    run_blur_pass_inner(
        src_win,
        dst_win,
        width,
        wide_h,
        mu1_h,
        mu2_h,
        ssq_h,
        s12_h,
        mu1,
        mu2,
        ssq,
        s12,
        abs_src,
        activity_tmp,
        activity,
        want_v2,
        parallel,
        revision,
    );
    if want_act_dst {
        if activity_dst.len() < n_wide {
            activity_dst.resize(n_wide, 0.0);
        }
        crate::simd_ops::abs_diff_into(dst_win, &mu2[..n_wide], &mut abs_src[..n_wide]);
        crate::blur::box_blur_1pass_into(
            &abs_src[..n_wide],
            &mut activity_dst[..n_wide],
            &mut activity_tmp[..n_wide],
            width,
            wide_h,
            BLUR_RADIUS,
        );
    }
    if want_bs2 {
        square_into(src_win, &mut abs_src[..n_wide]);
        crate::blur::box_blur_h(
            &abs_src[..n_wide],
            &mut activity_tmp[..n_wide],
            width,
            wide_h,
            BLUR_RADIUS,
        );
        crate::blur::box_blur_v_from_copy(
            &activity_tmp[..n_wide],
            &mut bs2[..n_wide],
            width,
            wide_h,
            BLUR_RADIUS,
        );
    }
}

/// Phase B of one (strip, channel): the materialized walk's kernel set
/// over the phase-A planes, folded into `acc` in kernel-strip order.
///
/// LOCALITY CONTRACT: call this IMMEDIATELY after the same channel's
/// [`stream_phase_a`] — the fold band replay re-reads the H planes and
/// the kernels re-read the V planes while they are cache-hot (the same
/// reason the materialized walk runs its fold hook "before the dense
/// kernel purely for locality"). Interleaving another channel's phase A
/// in between evicts ~9 MB of wide buffers and was measured at
/// +50 ms/pair on aic3-100 (the C3 two-phase draft).
#[allow(clippy::too_many_arguments)]
fn stream_phase_b(
    scr: &ScratchV2Strip,
    src_win: &[f32],
    dst_win: &[f32],
    info: &crate::feature_v2_stream::StripInfo,
    toggles: V2NewFeatureToggles,
    fold_v1: bool,
    v2_blocks: bool,
    band_parallel: bool,
    // `self_blur`: each v1 band produces its OWN H planes instead of reading
    // the strip-wide ones phase A wrote. Only legal when phase A did NOT run
    // (`!v2_blocks`) and `v1_pools` is `Full` (SelfBlur needs the band pool
    // scratch) — `foldapp_streaming_walk` owns that decision.
    self_blur: bool,
    // The resolved per-channel work order. Do not reconstruct it from public
    // toggles: that loses private subset restrictions and runs dead reductions.
    free: crate::fused::FusedWork,
    acc: &mut StreamChannelAccums,
) {
    let width = info.plane_w;
    let strip_h = info.strip_h;
    let y0 = info.y0;
    let scale = info.scale;
    let n_wide = width * info.wide_h();
    let off = HALO_P * width;
    let strip_n = width * strip_h;

    let src_strip = &src_win[off..off + strip_n];
    let dst_strip = &dst_win[off..off + strip_n];

    // BLOCK-SKIPPING: with `v1_only` the phase-A V planes and activity were
    // never produced, so nothing below may touch them. The v1 fold hook
    // reads only the H planes + the raw windows and is run unconditionally
    // below.
    if v2_blocks {
        let mu1_strip = &scr.mu1[off..off + strip_n];
        let mu2_strip = &scr.mu2[off..off + strip_n];
        let ssq_strip = &scr.ssq[off..off + strip_n];
        let s12_strip = &scr.s12[off..off + strip_n];
        let act_strip = &scr.activity[off..off + strip_n];

        let d = dense_block_kernel_at_revision(
            src_strip,
            dst_strip,
            mu1_strip,
            mu2_strip,
            ssq_strip,
            s12_strip,
            act_strip,
            width,
            strip_h,
            toggles.transducer_bank,
            toggles.formula_revision,
        );
        acc.dense[scale].accumulate(&d);
        if toggles.gradient_features {
            let g_off = (HALO_P - 1) * width;
            let g_n = width * (strip_h + 2);
            let g = gradient_block_kernel_at_revision(
                &src_win[g_off..g_off + g_n],
                &dst_win[g_off..g_off + g_n],
                act_strip,
                Some((mu1_strip, mu2_strip)),
                width,
                strip_h,
                toggles.formula_revision,
            );
            acc.grad[scale].accumulate(&g);
        }
    }

    if fold_v1 {
        stream_fold_v1(
            scr,
            src_win,
            dst_win,
            info,
            toggles,
            v2_blocks,
            band_parallel,
            self_blur,
            free,
            acc,
        );
    }

    if v2_blocks && toggles.blockiness {
        let (sum_v, sum_h) = &mut acc.block[scale];
        blockiness_sparse_strip_wide(
            &src_win[..n_wide],
            &dst_win[..n_wide],
            width,
            y0,
            strip_h,
            toggles.formula_revision,
            sum_v,
            sum_h,
        );
    }
}

/// Replay each basic band directly into the running total. Keeping this
/// ordered merge separate lets strip tasks evaluate v2 in parallel without
/// reassociating any basic band or sparse blockiness sum.
#[allow(clippy::too_many_arguments)]
fn stream_fold_v1(
    scr: &ScratchV2Strip,
    src_win: &[f32],
    dst_win: &[f32],
    info: &crate::feature_v2_stream::StripInfo,
    toggles: V2NewFeatureToggles,
    v2_blocks: bool,
    band_parallel: bool,
    self_blur: bool,
    free: crate::fused::FusedWork,
    acc: &mut StreamChannelAccums,
) {
    let width = info.plane_w;
    let y0 = info.y0;
    let strip_h = info.strip_h;
    let scale = info.scale;
    let n_wide = width * info.wide_h();
    fold_v1_basic_bands(
        width,
        y0..y0 + strip_h,
        y0,
        HALO_P,
        info.plane_h,
        if free.revision() >= FormulaRevision::Rev5 && v2_blocks {
            FoldHSource::Vertical([
                &scr.mu1[..n_wide],
                &scr.mu2[..n_wide],
                &scr.ssq[..n_wide],
                &scr.s12[..n_wide],
            ])
        } else if self_blur {
            FoldHSource::SelfBlur
        } else {
            FoldHSource::Precomputed([
                &scr.mu1_h[..n_wide],
                &scr.mu2_h[..n_wide],
                &scr.ssq_h[..n_wide],
                &scr.s12_h[..n_wide],
            ])
        },
        [&src_win[..n_wide], &dst_win[..n_wide]],
        &mut acc.v1[scale],
        match toggles.v1_pools {
            V1PoolsMode::Off => None,
            // Peaks: the scratch travels only so a self-blur band owns
            // its H planes — no pool arithmetic runs (`HOnly`).
            V1PoolsMode::Peaks => Some((&mut acc.pool_scratch[..], BandPoolWork::HOnly)),
        },
        band_parallel,
        free,
    );
}

/// [`blockiness_sparse_rows`] over a strip's WIDE buffer: buffer row
/// `HALO_P + k` is plane row `y0 + k`. The horizontal family at plane row
/// `y0` (a lattice row whenever `y0 > 0` — kernel strips are 128-aligned)
/// reads its upper neighbor from the halo row `HALO_P − 1`, which is the
/// REAL plane row `y0 − 1` for every strip that can fire it (`y > 0`
/// never fires on the top strip's first row).
///
/// `sum_v`/`sum_h` are the CALLER's running totals, accumulated into
/// directly — NOT per-strip partials folded afterwards — so the global
/// f64 op sequence continues seamlessly across kernel strips and equals
/// [`blockiness_sparse_rows`]'s canonical whole-range form bit-for-bit
/// (a per-strip partial would reassociate: `(Σ strip0) + (Σ strip1)` ≠
/// one running sum — measured as a 1-ULP BLOCKINESS divergence when this
/// function briefly returned partials).
#[allow(clippy::too_many_arguments)]
fn blockiness_sparse_strip_wide(
    src_wide: &[f32],
    dst_wide: &[f32],
    width: usize,
    y0: usize,
    strip_h: usize,
    revision: FormulaRevision,
    sum_v: &mut crate::featcanon::SumVar,
    sum_h: &mut crate::featcanon::SumVar,
) {
    use crate::featcanon::{LanesF64, SumVar};
    let spread = revision.row_lanes();
    // Revision 7: the strip's own lane partials, added to the running lanes
    // once, so a strip's terms can be computed apart from the others (in
    // parallel) and merged in strip order with the same bits.
    let partial = spread && matches!((&*sum_v, &*sum_h), (SumVar::L64(_), SumVar::L64(_)));
    let (mut pv, mut ph) = (SumVar::L64(LanesF64::zero()), SumVar::L64(LanesF64::zero()));
    let (v, h) = if partial {
        (&mut pv, &mut ph)
    } else {
        (&mut *sum_v, &mut *sum_h)
    };
    for k in 0..strip_h {
        let y = y0 + k;
        blockiness_row(
            src_wide,
            dst_wide,
            (HALO_P + k) * width,
            width,
            y.is_multiple_of(BLOCK_LATTICE) && y > 0,
            spread,
            v,
            h,
        );
    }
    if partial {
        sum_v.merge_from(&pv);
        sum_h.merge_from(&ph);
    }
}

pub(crate) fn compute_folded_prefix_streaming_stoppable(
    source: &impl ImageSource,
    distorted: &impl ImageSource,
    max_pixels: Option<usize>,
    parallel: bool,
    scratch: &mut V2Scratch,
    // The serving PLAN, resolved by `fold_engine::score_plan` from the
    // profile's bakes. `None` = the unconditional pre-2026-08-31 behaviour
    // (`V1PoolsMode::Peaks`, v1-only, v1 layout) — spelled out below as a
    // literal rather than reconstructed from a plan, so the default path is
    // the SAME code, not merely an equivalent one.
    plan: Option<&crate::feature_plan::Plan>,
    stop: Option<&dyn enough::Stop>,
) -> Result<(Vec<f64>, [f64; 3]), ZensimError> {
    crate::metric::validate_pair_dims(source, distorted)?;
    crate::metric::check_within_max_pixels(source.width(), source.height(), max_pixels)?;
    let toggles = match plan {
        // A plan asks for its own (compute, layout) pair — which is how a
        // bake declaring a layout wider than 372 becomes servable at all.
        Some(p) => p.toggles(),
        None => V2NewFeatureToggles {
            v1_pools: V1PoolsMode::Peaks,
            v1_only: true,
            ..V2NewFeatureToggles::default()
        },
    };
    // Sub-64 reflect-pad BEFORE the walk, exactly as
    // `metric::compute_with_config_inner` does — so both engines' features
    // AND mean_offset are taken over the same padded plane. The two arms are
    // written out rather than closed over because the padded and unpadded
    // sides are different `ImageSource` types.
    if source.width() < crate::metric::MIN_PYRAMID_DIM
        || source.height() < crate::metric::MIN_PYRAMID_DIM
    {
        let padded_src = crate::metric::reflect_pad_to_min(source);
        let padded_dst = crate::metric::reflect_pad_to_min(distorted);
        let mut mo = MeanOffsetRows::at_revision(
            padded_src.width(),
            padded_src.height(),
            toggles.formula_revision,
        );
        let res = foldapp_streaming_walk(
            &padded_src,
            &padded_dst,
            parallel,
            toggles,
            crate::feature_v2_stream::FrontEnd::Sdr,
            scratch,
            FoldWalkExtras {
                stop,
                compute: plan.map(|p| p.compute),
                mean_offset: Some(&mut mo),
                ..Default::default()
            },
        );
        return Ok((res.into_features(), mo.finish()));
    }
    let mut mo =
        MeanOffsetRows::at_revision(source.width(), source.height(), toggles.formula_revision);
    let res = foldapp_streaming_walk(
        source,
        distorted,
        parallel,
        toggles,
        crate::feature_v2_stream::FrontEnd::Sdr,
        scratch,
        FoldWalkExtras {
            stop,
            compute: plan.map(|p| p.compute),
            mean_offset: Some(&mut mo),
            ..Default::default()
        },
    );
    Ok((res.into_features(), mo.finish()))
}

#[cfg(feature = "zenpsy")]
pub(crate) fn compute_folded_prefix_streaming_pulse(
    source: &impl ImageSource,
    distorted: &impl ImageSource,
    max_pixels: Option<usize>,
    parallel: bool,
    scratch: &mut V2Scratch,
    plan: Option<&crate::feature_plan::Plan>,
    pulse: &dyn how_far::Pulse,
) -> Result<(Vec<f64>, [f64; 3]), ZensimError> {
    pulse.check()?;
    crate::metric::validate_pair_dims(source, distorted)?;
    crate::metric::check_within_max_pixels(source.width(), source.height(), max_pixels)?;
    let toggles = match plan {
        Some(p) => p.toggles(),
        None => V2NewFeatureToggles {
            v1_pools: V1PoolsMode::Peaks,
            v1_only: true,
            ..V2NewFeatureToggles::default()
        },
    };
    let padded = source.width() < crate::metric::MIN_PYRAMID_DIM
        || source.height() < crate::metric::MIN_PYRAMID_DIM;
    let ch = if padded {
        source.height().max(crate::metric::MIN_PYRAMID_DIM)
    } else {
        source.height()
    };
    let mut sh = ch;
    let mut strips = 0usize;
    for _ in 0..crate::NUM_SCALES {
        strips += sh.div_ceil(STRIP_ROWS);
        sh = toggles.formula_revision.pyramid_half(sh);
    }
    crate::progress::stage(pulse, "pyramid strips", strips as u64, |p| {
        let latched = crate::progress::Latched::new(p);
        enough::Stop::check(&latched)?;
        if padded {
            let padded_src = crate::metric::reflect_pad_to_min(source);
            let padded_dst = crate::metric::reflect_pad_to_min(distorted);
            let mut mo = MeanOffsetRows::at_revision(
                padded_src.width(),
                padded_src.height(),
                toggles.formula_revision,
            );
            let res = foldapp_streaming_walk(
                &padded_src,
                &padded_dst,
                parallel,
                toggles,
                crate::feature_v2_stream::FrontEnd::Sdr,
                scratch,
                FoldWalkExtras {
                    stop: if p.live().is_some() {
                        Some(&latched)
                    } else {
                        None
                    },
                    pulse: Some(&latched),
                    compute: plan.map(|p| p.compute),
                    mean_offset: Some(&mut mo),
                    ref_planes: None,
                },
            );
            enough::Stop::check(&latched)?;
            return Ok((res.into_features(), mo.finish()));
        }
        let mut mo =
            MeanOffsetRows::at_revision(source.width(), source.height(), toggles.formula_revision);
        let res = foldapp_streaming_walk(
            source,
            distorted,
            parallel,
            toggles,
            crate::feature_v2_stream::FrontEnd::Sdr,
            scratch,
            FoldWalkExtras {
                stop: if p.live().is_some() {
                    Some(&latched)
                } else {
                    None
                },
                pulse: Some(&latched),
                compute: plan.map(|p| p.compute),
                mean_offset: Some(&mut mo),
                ref_planes: None,
            },
        );
        enough::Stop::check(&latched)?;
        Ok((res.into_features(), mo.finish()))
    })
}

/// Declared-HDR form of [`compute_folded_prefix_streaming_stoppable`]
/// (HDR_PLAN chunk 2): pixel values map to absolute display light per
/// `encoding` (PQ / HLG display model, or already-linear cd/m²), then
/// the anchored cube-root front end (linear nits / reference white,
/// without an SDR display clamp) feeds
/// the UNCHANGED streaming fold walk. Sources: `LinearF32Rgba` (f32)
/// or `Srgb16Rgba` (code values; `Pq`/`Hlg` only), `AlphaMode::Opaque`,
/// declared primaries converted to the opsin matrix's linear-sRGB basis
/// without clipping absolute light to the SDR range.
///
/// The serving plan is resolved by the caller exactly like the SDR
/// entry's `plan` argument (`FoldWalkExtras::compute`).
pub(crate) fn compute_folded720_hdr_streaming_extras(
    source: &impl ImageSource,
    distorted: &impl ImageSource,
    encoding: HdrEncoding,
    front_end: HdrFrontEnd,
    max_pixels: Option<usize>,
    parallel: bool,
    toggles: V2NewFeatureToggles,
    scratch: &mut V2Scratch,
    extras: FoldWalkExtras<'_>,
) -> Result<ZensimV2Result, ZensimError> {
    validate_hdr_pair(source, distorted, encoding, front_end, max_pixels)?;
    let front_end = crate::feature_v2_stream::FrontEnd::Hdr(encoding, front_end);
    if source.width() < crate::metric::MIN_PYRAMID_DIM
        || source.height() < crate::metric::MIN_PYRAMID_DIM
    {
        let padded_src = crate::metric::reflect_pad_to_min(source);
        let padded_dst = crate::metric::reflect_pad_to_min(distorted);
        return Ok(foldapp_streaming_walk(
            &padded_src,
            &padded_dst,
            parallel,
            toggles,
            front_end,
            scratch,
            extras,
        ));
    }
    Ok(foldapp_streaming_walk(
        source, distorted, parallel, toggles, front_end, scratch, extras,
    ))
}

/// HDR-route admission: matched dims and pixel cap as every entry, plus
/// the absolute-light contract — `Linear` takes `LinearF32Rgba` only;
/// `Pq`/`Hlg` take `LinearF32Rgba` (f32 code values) or `Srgb16Rgba` (u16
/// code values) — both with `AlphaMode::Opaque` (the alpha noise-background
/// compositor is `[0,1]`-relative and NOT validated on absolute-light
/// pixels). Declared primaries are converted to linear sRGB before opsin,
/// preserving negative and above-one components (no SDR display clamp).
/// Everything else: `ZensimError::UnsupportedPixelFormat` (the PR maps it
/// to the dedicated HDR variant).
pub(crate) fn validate_hdr_pair(
    source: &impl ImageSource,
    distorted: &impl ImageSource,
    encoding: HdrEncoding,
    front_end: HdrFrontEnd,
    max_pixels: Option<usize>,
) -> Result<(), ZensimError> {
    crate::metric::validate_pair_dims(source, distorted)?;
    crate::metric::check_within_max_pixels(source.width(), source.height(), max_pixels)?;
    // Untagged packed input uses the explicit encoding. A declared transfer
    // or display model must never be silently overridden on either side.
    if [source.hdr_encoding(), distorted.hdr_encoding()]
        .into_iter()
        .flatten()
        .any(|declared| declared != encoding)
    {
        return Err(ZensimError::UnsupportedPixelFormat);
    }
    let HdrFrontEnd::CubeRoot { unit_nits } = front_end;
    if !(unit_nits.is_finite() && unit_nits > 0.0) {
        return Err(ZensimError::UnsupportedPixelFormat);
    }
    let valid_display = match encoding {
        HdrEncoding::Linear => true,
        HdrEncoding::Pq { peak_nits } => peak_nits.is_finite() && peak_nits > 0.0,
        HdrEncoding::Hlg {
            peak_nits,
            ambient_lux,
        } => {
            peak_nits.is_finite()
                && peak_nits > 0.0
                && ambient_lux.is_finite()
                && ambient_lux >= 0.0
        }
    };
    if !valid_display {
        return Err(ZensimError::UnsupportedPixelFormat);
    }
    let shape_ok = |fmt: crate::source::PixelFormat, alpha: crate::source::AlphaMode| {
        let fmt_ok = match encoding {
            HdrEncoding::Linear => fmt == crate::source::PixelFormat::LinearF32Rgba,
            HdrEncoding::Pq { .. } | HdrEncoding::Hlg { .. } => {
                fmt == crate::source::PixelFormat::LinearF32Rgba
                    || fmt == crate::source::PixelFormat::Srgb16Rgba
            }
        };
        fmt_ok && matches!(alpha, crate::source::AlphaMode::Opaque)
    };
    if !shape_ok(source.pixel_format(), source.alpha_mode())
        || !shape_ok(distorted.pixel_format(), distorted.alpha_mode())
    {
        return Err(ZensimError::UnsupportedPixelFormat);
    }
    Ok(())
}

/// Whether a [`crate::streaming::PrecomputedReference`] can feed the fold's
/// source side for a walk over `(w, h)` COMPUTE dims — the ref-cached form's
/// admission test, and **the single owner of that predicate**.
///
/// Requires the cache to hold exactly [`crate::NUM_SCALES`] levels whose
/// dimensions match the fold's own dyadic recurrence and whose planes
/// are tightly packed at each level's width. `PrecomputedReference` stops its
/// pyramid at `w < 8 || h < 8`, so a cache with fewer levels (or built at
/// different dims) is refused and the caller re-derives from the image
/// instead of scoring a mismatched pyramid.
pub(crate) fn cached_ref_feed_usable(
    scales: &[crate::streaming::XybPyramidLevel],
    w: usize,
    h: usize,
    revision: FormulaRevision,
) -> bool {
    if scales.len() != crate::NUM_SCALES {
        return false;
    }
    let (mut sw, mut sh) = (w, h);
    for (planes, cw, ch) in scales.iter() {
        if *cw != sw || *ch != sh {
            return false;
        }
        if planes.iter().any(|p| p.len() != sw * sh) {
            return false;
        }
        sw = revision.pyramid_half(sw);
        sh = revision.pyramid_half(sh);
    }
    true
}

type FoldedReferenceFeatures = (Vec<f64>, [f64; 3]);

pub(crate) fn compute_folded_prefix_with_ref_pulse(
    precomputed: &crate::streaming::PrecomputedReference,
    distorted: &impl ImageSource,
    parallel: bool,
    scratch: &mut V2Scratch,
    pool_mode: Option<V1PoolsMode>,
    plan: Option<&crate::feature_plan::Plan>,
    pulse: &dyn how_far::Pulse,
) -> Result<Option<FoldedReferenceFeatures>, ZensimError> {
    if !ref_feed_admits(precomputed, distorted, plan) {
        return Ok(None);
    }
    let (cw, ch) = (precomputed.scales[0].1, precomputed.scales[0].2);
    let toggles = plan.map_or(
        V2NewFeatureToggles {
            v1_pools: pool_mode.unwrap_or(V1PoolsMode::Peaks),
            v1_only: true,
            ..V2NewFeatureToggles::default()
        },
        crate::feature_plan::Plan::toggles,
    );
    let mut mo = MeanOffsetRows::at_revision(cw, ch, toggles.formula_revision);
    // `source` is unused by the producer on the cached feed (every source-side
    // row is copied from the cache); it is still the type parameter, so pass
    // the distorted image and let the feed override it. The producer's
    // `ref_planes` branch is taken for EVERY side-0 fill, so no pixel of this
    // argument is ever read for side 0.
    let mut sh = ch;
    let mut strips = 0;
    for _ in 0..crate::NUM_SCALES {
        strips += sh.div_ceil(STRIP_ROWS);
        sh = toggles.formula_revision.pyramid_half(sh);
    }
    crate::progress::stage(pulse, "candidate pyramid strips", strips as u64, |p| {
        let latched = crate::progress::Latched::new(p);
        enough::Stop::check(&latched)?;
        let res = foldapp_streaming_walk(
            distorted,
            distorted,
            parallel,
            toggles,
            crate::feature_v2_stream::FrontEnd::Sdr,
            scratch,
            FoldWalkExtras {
                stop: if p.live().is_some() {
                    Some(&latched)
                } else {
                    None
                },
                pulse: Some(&latched),
                mean_offset: Some(&mut mo),
                ref_planes: Some(&precomputed.scales),
                compute: plan.map(|p| p.compute),
            },
        );
        enough::Stop::check(&latched)?;
        Ok(Some((res.into_features(), mo.finish())))
    })
}

pub(crate) fn ref_feed_admits(
    precomputed: &crate::streaming::PrecomputedReference,
    distorted: &impl ImageSource,
    plan: Option<&crate::feature_plan::Plan>,
) -> bool {
    if plan
        .is_some_and(|p| p.compute.v2_blocks && p.compute.formula_revision < FormulaRevision::Rev5)
    {
        return false;
    }
    let Some(&(_, cw, ch)) = precomputed.scales.first() else {
        return false;
    };
    distorted.width() == cw
        && distorted.height() == ch
        && cached_ref_feed_usable(&precomputed.scales, cw, ch, precomputed.formula_revision)
}

#[cfg(feature = "threads")]
const MEAN_OFFSET_BAND_ROWS: usize = 16;

pub(crate) struct MeanOffsetRows {
    rows: Vec<[f64; 3]>,
    width: usize,
    height: usize,
}

impl MeanOffsetRows {
    pub(crate) fn at_revision(width: usize, height: usize, revision: FormulaRevision) -> Self {
        // Rev5 exposes no global XYB offset: the supported model inputs do
        // not consume it. Keep a zero metadata value without an image pass.
        let height = if revision >= FormulaRevision::Rev5 {
            0
        } else {
            height
        };
        Self {
            rows: vec![[0.0f64; 3]; height],
            width,
            height,
        }
    }

    /// Record one scale-0 strip's rows for all three channels. `src`/`dst` are
    /// the producer's rolling-plane rows covering `[y0, y0 + n_rows)` at
    /// `plane_w` stride; `plane_w == width` at scale 0 under option C.
    ///
    /// **Row-parallel, and BIT-EXACT by construction** (fold-MT lane). Every
    /// `rows[y][ch]` is ASSIGNED — not accumulated into — by a pure function of
    /// that one row of `src`/`dst`, so each element is written exactly once
    /// with a value that does not depend on any other row, any other channel,
    /// or the order in which they run. The only ordered arithmetic is the
    /// left-to-right `f64` sum WITHIN a row, and that is never split.
    /// [`Self::finish`]'s 64-row-chunk reduction then reads `rows` in its own
    /// fixed order regardless.
    ///
    /// Why it earns a fan-out: this side channel is a full pass over the
    /// scale-0 planes for all three channels (127 MB read per walk at 2304²)
    /// and it ran SERIALLY between `next_strip` and the channel fan-out — it
    /// was the whole of the 7.1 ms the phase profile could not account for,
    /// i.e. 13 % of a 16-thread compare at degree 1.
    fn add_strip(
        &mut self,
        y0: usize,
        n_rows: usize,
        plane_w: usize,
        src: [&[f32]; 3],
        dst: [&[f32]; 3],
        #[allow(unused_variables)] parallel: bool,
    ) {
        let y1 = (y0 + n_rows).min(self.height);
        if y1 <= y0 {
            return;
        }
        let width = self.width;
        let rows = &mut self.rows[y0..y1];
        let one = |k_base: usize, out: &mut [[f64; 3]]| {
            for (i, o) in out.iter_mut().enumerate() {
                let k = k_base + i;
                for ch in 0..3 {
                    let s = &src[ch][k * plane_w..k * plane_w + width];
                    let d = &dst[ch][k * plane_w..k * plane_w + width];
                    let mut row_sum = 0.0f64;
                    for i in 0..width {
                        row_sum += (s[i] - d[i]) as f64;
                    }
                    o[ch] = row_sum;
                }
            }
        };
        #[cfg(feature = "threads")]
        if parallel && rows.len() > MEAN_OFFSET_BAND_ROWS {
            use rayon::prelude::*;
            rows.par_chunks_mut(MEAN_OFFSET_BAND_ROWS)
                .enumerate()
                .for_each(|(b, out)| one(b * MEAN_OFFSET_BAND_ROWS, out));
            return;
        }
        one(0, rows);
    }

    /// The exact reduction `streaming::compute_xyb_mean_offset` performs:
    /// 64-row chunks in ascending order, per channel a left-to-right sum of
    /// the chunk's row sums, then a left-to-right sum over chunks, then one
    /// divide by `width · height`. Reproduced loop-for-loop on purpose — this
    /// is the function whose *shape* is the guarantee.
    pub(crate) fn finish(&self) -> [f64; 3] {
        if self.height == 0 {
            return [0.0; 3];
        }
        let n = (self.width * self.height) as f64;
        let chunk_rows = 64usize;
        let mut chunks: Vec<[f64; 3]> = Vec::with_capacity(self.height.div_ceil(chunk_rows));
        let mut row_start = 0usize;
        while row_start < self.height {
            let row_end = (row_start + chunk_rows).min(self.height);
            let mut diff = [0.0f64; 3];
            for (c, d) in diff.iter_mut().enumerate() {
                let mut acc = 0.0f64;
                for row in &self.rows[row_start..row_end] {
                    acc += row[c];
                }
                *d = acc;
            }
            chunks.push(diff);
            row_start += chunk_rows;
        }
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
}

/// The fold walk's optional SIDE CHANNELS, bundled so the walk keeps one
/// options parameter instead of growing a positional tail.
///
/// All three are `None` on the plain extraction path, which is then
/// byte-for-byte the walk as it was before any of them existed.
#[derive(Default)]
pub(crate) struct FoldWalkExtras<'a> {
    pub(crate) pulse: Option<&'a dyn how_far::Pulse>,
    // A cancelled partial walk is discarded by the named scorer's post-check.
    pub(crate) stop: Option<&'a dyn enough::Stop>,
    /// Resolved extraction plan; raw public extraction keeps all channels.
    pub(crate) compute: Option<ComputeSet>,
    /// Per-scale-0-row `Σ_x (src − dst)` sums, for the fold-backed engine's
    /// bit-exact `mean_offset` (see [`MeanOffsetRows`]).
    pub(crate) mean_offset: Option<&'a mut MeanOffsetRows>,
    /// A pre-built source-side XYB pyramid the producer copies from instead
    /// of decoding + converting + downscaling (the ref-cached fold form).
    pub(crate) ref_planes: Option<&'a [crate::streaming::XybPyramidLevel]>,
}

fn foldapp_streaming_walk(
    source: &dyn ImageSource,
    distorted: &dyn ImageSource,
    parallel: bool,
    toggles: V2NewFeatureToggles,
    front_end: crate::feature_v2_stream::FrontEnd,
    scratch: &mut V2Scratch,
    extras: FoldWalkExtras<'_>,
) -> ZensimV2Result {
    let compute = extras
        .compute
        .unwrap_or_else(|| ComputeSet::from_toggles(toggles));
    if compute.full_res_xb && compute.coarse_y_only_scales == 0 {
        foldapp_streaming_walk_impl::<true>(
            source, distorted, parallel, toggles, front_end, scratch, extras,
        )
    } else {
        assert!(compute.allows_full_res_y_subset());
        foldapp_streaming_walk_impl::<false>(
            source, distorted, parallel, toggles, front_end, scratch, extras,
        )
    }
}

// Public A, i270 (Core Ultra 7 270K Plus, v3/AVX2), 2026-11-04, CPUs 0–15:
// paired p50 crossovers were 160² at 16 threads and 192² at 4 threads. Use
// the higher crossover. Paired instrument: imazen/zensimx f3e19a47.
const PARALLEL_MIN_PIXELS: usize = 36_864;

fn foldapp_streaming_walk_impl<const ALL_CHANNELS: bool>(
    source: &dyn ImageSource,
    distorted: &dyn ImageSource,
    parallel: bool,
    toggles: V2NewFeatureToggles,
    front_end: crate::feature_v2_stream::FrontEnd,
    scratch: &mut V2Scratch,
    extras: FoldWalkExtras<'_>,
) -> ZensimV2Result {
    let FoldWalkExtras {
        pulse,
        stop,
        mut mean_offset,
        ref_planes,
        compute,
    } = extras;
    use crate::feature_v2_stream::StripPlaneProducer;
    let mut pace = how_far::Paced::new(pulse.unwrap_or(&how_far::NoPulse), 1);
    let (w0, h0) = (source.width(), source.height());
    let parallel = parallel && w0 * h0 >= PARALLEL_MIN_PIXELS;
    // ITEM D: one derivation of WHAT this request computes. Every local
    // below reads from it instead of re-deriving from `toggles`.
    let mut compute = compute.unwrap_or_else(|| ComputeSet::from_toggles(toggles));
    // rev5: plan-supplied sets are already scoped (`from_toggles` and
    // `Plan::normalized` both apply `rev5_scope`); a hand-built set is
    // clamped here so the walk can never run a family Rev5 does not serve.
    compute.rev5_scope();
    let fold_v1 = compute.v1_basic;
    // BLOCK-SKIPPING: a v1-only request computes NOTHING v2-era. Every
    // v2 toggle is forced off in `ComputeSet::from_toggles` rather than
    // asserted, so the caller can set `v1_only` on top of any existing
    // toggle set and get the v1 blocks of that request — which is what
    // makes it a drop-in A/B in the bench.
    // BAND PARALLELISM: the channel fan-out is only 3-way, and the fold was
    // MEASURED to saturate at exactly 3 threads (2.27x) and REGRESS beyond
    // it. Bands inside a channel are independent, so they are the next axis;
    // rayon nests fine inside the channel fan-out.
    let band_parallel = parallel;
    // Route-local derived φ: the SAME weighting mechanism on both routes,
    // pre-composed with each route's own encoding (design §6 — runtime
    // never inverts an encoding; the route-dependence lives entirely in
    // which constant set is selected, the `BV_DELTA_*` pattern).
    let n_scales = crate::NUM_SCALES;

    // Scale dims use the revision's dyadic geometry, matching both the producer and the
    // materialized walk's `downscale_2x_inplace` returns.
    let revision = compute.formula_revision;
    let mut dims = Vec::with_capacity(n_scales);
    {
        let (mut w, mut h) = (w0, h0);
        for _ in 0..n_scales {
            dims.push((w, h));
            w = revision.pyramid_half(w);
            h = revision.pyramid_half(h);
        }
    }

    let strip_max_n = dims[0].0 * (STRIP_ROWS + 2 * HALO_P);
    // HOISTED so the strip scratch can be sized to the planes this walk will
    // actually write (fold-footprint lane). Both flags are strip-independent —
    // they were computed inside the loop purely because that is where they are
    // read — and the loop now reads these, so there is one definition of each.
    #[cfg(feature = "threads")]
    let fuse_channels = parallel;
    #[cfg(not(feature = "threads"))]
    let fuse_channels = false;
    let self_blur = fuse_channels && compute.self_blur_eligible();
    // Phase A is skipped WHOLE under self-blur bands, so its four fused-H
    // outputs are never written — `plane_needs` is where that is decided.
    // Bounded strip queue: independent v2 cells retain their original 128-row
    // kernels and strip partials. Basic bands and blockiness still merge in
    // producer order. No image-sized pyramid or thread-dependent reduction.
    #[cfg(feature = "threads")]
    let job_budget = REV5_JOB_BUDGET_BYTES;
    #[cfg(all(test, feature = "threads"))]
    let job_budget = scratch.rev5_job_budget.unwrap_or(job_budget);
    #[cfg(feature = "threads")]
    let batch_limit = if parallel
        && compute.formula_revision >= FormulaRevision::Rev5
        && compute.v2_blocks
        && rayon::current_num_threads() >= 2
        && h0 > STRIP_ROWS
    {
        // If this entire walk fits the existing bounded queue, dispatch it
        // together instead of creating a full batch followed by a tiny tail.
        // The byte budget and canonical strip/merge order are unchanged.
        let jobs: usize = dims
            .iter()
            .enumerate()
            .map(|(scale, &(_, h))| {
                if compute.at_scale(scale).v2_blocks {
                    let channels = (0..3)
                        .filter(|&ch| ALL_CHANNELS || compute.channel_active(scale, ch))
                        .count();
                    h.div_ceil(STRIP_ROWS) * channels
                } else {
                    0
                }
            })
            .sum();
        let capacity = rev5_job_limit(strip_max_n, 16, job_budget);
        if jobs >= REV5_MIN_JOB_SLOTS && jobs <= capacity {
            jobs
        } else {
            // One job per thread, at least four (measured on a 1507×2048
            // photo, B at revision 7: two threads 21.2 → 18.7 ms with batches
            // of four; at eight threads batches of sixteen were slower, 7.8 →
            // 10.1 ms, their scratch no longer fitting the cache). The
            // pipeline uses the same number as its in-flight limit; at eight
            // threads limits of four and six were slower than eight.
            rev5_job_limit(strip_max_n, rayon::current_num_threads().max(4), job_budget)
        }
    } else {
        0
    };
    #[cfg(feature = "threads")]
    rev5_prepare_jobs(&mut scratch.rev5_jobs, batch_limit, strip_max_n);
    // Plain SDR walks whose every live scale runs the v2 blocks produce their
    // rows in parallel chunk tasks, and their strip jobs copy their own
    // windows (`rev5_block_walk`); skip allocating the unused streaming
    // producer, strip scratch, and band pool scratch on that route.
    #[cfg(feature = "threads")]
    let block_walk = {
        let omit_xb = !compute.full_res_xb;
        batch_limit > 0
            && ref_planes.is_none()
            && matches!(front_end, crate::feature_v2_stream::FrontEnd::Sdr)
            && !(ALL_CHANNELS && omit_xb)
            && (0..n_scales).all(|s| compute.scale_dead(s) || compute.at_scale(s).v2_blocks)
    };
    #[cfg(not(feature = "threads"))]
    let block_walk = false;

    if !block_walk {
        let needs = compute.plane_needs(self_blur);
        #[cfg(feature = "threads")]
        let needs = if batch_limit > 0 {
            // Only basic-only scale cells can reach the old phase A. They need
            // horizontal planes; queued v2 cells own all their vertical planes.
            StripPlaneNeeds {
                h: needs.h && compute.v2_scales != ComputeSet::ALL_SCALES,
                v2: false,
            }
        } else {
            needs
        };
        scratch.ensure_for(strip_max_n, needs);
    }
    let V2Scratch {
        strips: scratch_strips,
        stream_pool,
        #[cfg(feature = "threads")]
        rev5_jobs,
        #[cfg(feature = "threads")]
        block_pool,
        ..
    } = scratch;

    // Finite queries need the omitted raw scale-0 distorted channels too.
    // Keep them during the prepared walk instead of converting the image again.
    // This changes storage only; channel_active still controls every feature.
    let band_slots = if block_walk {
        1
    } else {
        band_slots_for(band_parallel)
    };
    let mut accums: [StreamChannelAccums; 3] = std::array::from_fn(|_| {
        StreamChannelAccums::at_revision(n_scales, band_slots, compute.formula_revision)
    });

    #[cfg(feature = "threads")]
    if block_walk {
        rev5_block_walk::<ALL_CHANNELS>(
            source,
            distorted,
            &dims,
            &compute,
            toggles,
            fold_v1,
            batch_limit,
            !compute.full_res_xb,
            rev5_jobs,
            block_pool,
            &mut accums,
            stop,
        );
    } else {
        let mut producer = StripPlaneProducer::new_with_ref_feed(
            source,
            distorted,
            parallel,
            stream_pool,
            front_end,
            ref_planes,
            toggles.formula_revision,
            !compute.full_res_xb,
        );
        let mut queued = 0;
        // Other plain walks (nothing retained, no cached reference) run their
        // strip jobs through the pipeline instead of batches: same merge order,
        // no barrier between batches, production overlapped with the jobs.
        let mut pipeline = (batch_limit > 0 && ref_planes.is_none())
            .then(|| Rev5Pipeline::new(compute, fold_v1, batch_limit, core::mem::take(rev5_jobs)));

        loop {
            if stop.is_some_and(|token| token.check().is_err()) {
                break;
            }
            let next = producer.next_strip();
            let Some(info) = next else {
                break;
            };
            if pace.step(1).is_err() {
                break;
            }
            let scale = info.scale;
            let local = compute.at_scale(scale);
            let v2_blocks = local.v2_blocks;
            let toggles = V2NewFeatureToggles {
                v1_pools: local.v1_pools,
                v1_only: !v2_blocks,
                gradient_features: local.gradient,
                blockiness: local.blockiness,
                ..toggles
            };
            // A declared-ID plan that reads no v1-era slot and runs no v2-era work at this scale skips its strips whole
            // (the producer has already carried the pyramid through them). Only the pre-Rev5 scale-0 side channel keeps
            // them.
            if compute.scale_dead(scale)
                && !(scale == 0
                    && compute.formula_revision < FormulaRevision::Rev5
                    && mean_offset.is_some())
            {
                #[cfg(test)]
                SKIPPED_SCALES.with_borrow_mut(|v| *v |= 1 << scale);
                continue;
            }

            if let Some(pipe) = pipeline.as_mut() {
                // A basic-only cell keeps its existing path; finish every queued
                // cell first so per-channel/scale ordering is never disturbed.
                if !v2_blocks {
                    pipe.drain(&mut accums);
                } else {
                    for ch in 0..3 {
                        if !ALL_CHANNELS && !compute.channel_active(scale, ch) {
                            continue;
                        }
                        let mut job = pipe.slot(info, ch, &mut accums);
                        job.gather(&producer, info, ch, false, compute.formula_revision);
                        pipe.submit(job, toggles);
                    }
                    continue;
                }
            }
            if batch_limit > 0 && pipeline.is_none() {
                // A basic-only cell keeps its existing path; finish older queued
                // cells first so per-channel/scale ordering is never disturbed.
                if !v2_blocks && queued > 0 {
                    rev5_run_jobs(
                        &mut rev5_jobs[..queued],
                        &compute,
                        toggles,
                        fold_v1,
                        &mut accums,
                        ref_planes.filter(|_| true),
                    );
                    queued = 0;
                }
                if v2_blocks {
                    for ch in 0..3 {
                        if !ALL_CHANNELS && !compute.channel_active(scale, ch) {
                            continue;
                        }
                        if queued == rev5_jobs.len() {
                            rev5_jobs.push(Rev5StripJob::new(info, ch));
                        }
                        let job = &mut rev5_jobs[queued];
                        job.gather(
                            &producer,
                            info,
                            ch,
                            rev5_cached_window(ref_planes, &info, ch).is_some(),
                            compute.formula_revision,
                        );
                        queued += 1;
                        if queued == batch_limit {
                            rev5_run_jobs(
                                &mut rev5_jobs[..queued],
                                &compute,
                                toggles,
                                fold_v1,
                                &mut accums,
                                ref_planes.filter(|_| true),
                            );
                            queued = 0;
                        }
                    }
                    continue;
                }
            }

            // mean_offset side-channel (fold-engine lane): the scale-0 strips
            // tile [0, h0) exactly once in ascending order, so each row's
            // Σ_x (src − dst) is recorded exactly once here. Emitted for EVERY
            // strip layout — the walk's toggles never change which strips the
            // producer emits, only what is computed from them.
            if scale == 0
                && compute.formula_revision < FormulaRevision::Rev5
                && let Some(mo) = mean_offset.as_deref_mut()
            {
                let y1 = info.y0 + info.strip_h;
                let src: [&[f32]; 3] = core::array::from_fn(|ch| {
                    producer.rows(crate::feature_v2_stream::Side::Source, ch, 0, info.y0, y1)
                });
                let dst: [&[f32]; 3] = core::array::from_fn(|ch| {
                    producer.rows(
                        crate::feature_v2_stream::Side::Distorted,
                        ch,
                        0,
                        info.y0,
                        y1,
                    )
                });
                mo.add_strip(info.y0, info.strip_h, info.plane_w, src, dst, parallel);
            }

            let self_blur = fuse_channels && local.self_blur_eligible();

            if fuse_channels {
                use rayon::prelude::*;
                scratch_strips
                    .par_iter_mut()
                    .zip(accums.par_iter_mut())
                    .enumerate()
                    .for_each(|(ch, (scr, acc))| {
                        if !ALL_CHANNELS && !compute.channel_active(scale, ch) {
                            return;
                        }
                        if self_blur {
                            stream_gather_windows(&producer, &info, ch, scr);
                        } else {
                            stream_phase_a(
                                &producer,
                                &info,
                                ch,
                                false,
                                false,
                                v2_blocks,
                                true,
                                scr,
                                compute.formula_revision,
                            );
                        }
                        let (src_win, dst_win) = stream_windows_shared(&producer, &info, ch, scr);
                        stream_phase_b(
                            scr,
                            src_win,
                            dst_win,
                            &info,
                            toggles,
                            fold_v1,
                            v2_blocks,
                            band_parallel,
                            self_blur,
                            local.fused_work(ch, scale),
                            acc,
                        );
                    });
                continue;
            }

            let ran_parallel = if parallel {
                use rayon::prelude::*;
                scratch_strips
                    .par_iter_mut()
                    .enumerate()
                    .for_each(|(ch, scr)| {
                        if !ALL_CHANNELS && !compute.channel_active(scale, ch) {
                            return;
                        }
                        stream_phase_a(
                            &producer,
                            &info,
                            ch,
                            false,
                            false,
                            v2_blocks,
                            true,
                            scr,
                            compute.formula_revision,
                        );
                    });
                let scratches: &[ScratchV2Strip; 3] = scratch_strips;
                accums.par_iter_mut().enumerate().for_each(|(ch, acc)| {
                    if !ALL_CHANNELS && !compute.channel_active(scale, ch) {
                        return;
                    }
                    let (src_win, dst_win) =
                        stream_windows_shared(&producer, &info, ch, &scratches[ch]);
                    stream_phase_b(
                        &scratches[ch],
                        src_win,
                        dst_win,
                        &info,
                        toggles,
                        fold_v1,
                        v2_blocks,
                        band_parallel,
                        false,
                        local.fused_work(ch, scale),
                        acc,
                    );
                });
                true
            } else {
                false
            };

            if !ran_parallel {
                let scr = &mut scratch_strips[0];
                for ch in [0usize, 2] {
                    if !ALL_CHANNELS && !compute.channel_active(scale, ch) {
                        continue;
                    }
                    stream_phase_a(
                        &producer,
                        &info,
                        ch,
                        false,
                        false,
                        v2_blocks,
                        false,
                        scr,
                        compute.formula_revision,
                    );
                    let (src_win, dst_win) = stream_windows_shared(&producer, &info, ch, scr);
                    stream_phase_b(
                        scr,
                        src_win,
                        dst_win,
                        &info,
                        toggles,
                        fold_v1,
                        v2_blocks,
                        band_parallel,
                        false,
                        local.fused_work(ch, scale),
                        &mut accums[ch],
                    );
                }
                stream_phase_a(
                    &producer,
                    &info,
                    1,
                    false,
                    false,
                    v2_blocks,
                    false,
                    scr,
                    compute.formula_revision,
                );
                let (src_win, dst_win) = stream_windows_shared(&producer, &info, 1, scr);
                stream_phase_b(
                    scr,
                    src_win,
                    dst_win,
                    &info,
                    toggles,
                    fold_v1,
                    v2_blocks,
                    band_parallel,
                    false,
                    local.fused_work(1, scale),
                    &mut accums[1],
                );
            }
        }

        if queued > 0 {
            rev5_run_jobs(
                &mut rev5_jobs[..queued],
                &compute,
                toggles,
                fold_v1,
                &mut accums,
                ref_planes.filter(|_| true),
            );
        }
        if let Some(mut pipe) = pipeline.take() {
            pipe.drain(&mut accums);
            *rev5_jobs = core::mem::take(&mut pipe.free);
        }

        producer.recycle(stream_pool);
    }

    #[cfg(not(feature = "threads"))]
    {
        let mut producer = StripPlaneProducer::new_with_ref_feed(
            source,
            distorted,
            parallel,
            stream_pool,
            front_end,
            ref_planes,
            toggles.formula_revision,
            !compute.full_res_xb,
        );
        loop {
            if stop.is_some_and(|token| token.check().is_err()) {
                break;
            }
            let next = producer.next_strip();
            let Some(info) = next else {
                break;
            };
            if pace.step(1).is_err() {
                break;
            }
            let scale = info.scale;
            let local = compute.at_scale(scale);
            let v2_blocks = local.v2_blocks;
            let toggles = V2NewFeatureToggles {
                v1_pools: local.v1_pools,
                v1_only: !v2_blocks,
                gradient_features: local.gradient,
                blockiness: local.blockiness,
                ..toggles
            };
            if compute.scale_dead(scale)
                && !(scale == 0
                    && compute.formula_revision < FormulaRevision::Rev5
                    && mean_offset.is_some())
            {
                #[cfg(test)]
                SKIPPED_SCALES.with_borrow_mut(|v| *v |= 1 << scale);
                continue;
            }
            if scale == 0
                && compute.formula_revision < FormulaRevision::Rev5
                && let Some(mo) = mean_offset.as_deref_mut()
            {
                let y1 = info.y0 + info.strip_h;
                let src: [&[f32]; 3] = core::array::from_fn(|ch| {
                    producer.rows(crate::feature_v2_stream::Side::Source, ch, 0, info.y0, y1)
                });
                let dst: [&[f32]; 3] = core::array::from_fn(|ch| {
                    producer.rows(
                        crate::feature_v2_stream::Side::Distorted,
                        ch,
                        0,
                        info.y0,
                        y1,
                    )
                });
                mo.add_strip(info.y0, info.strip_h, info.plane_w, src, dst, parallel);
            }
            let scr = &mut scratch_strips[0];
            for ch in [0usize, 2] {
                if !ALL_CHANNELS && !compute.channel_active(scale, ch) {
                    continue;
                }
                stream_phase_a(
                    &producer,
                    &info,
                    ch,
                    false,
                    false,
                    v2_blocks,
                    false,
                    scr,
                    compute.formula_revision,
                );
                let (src_win, dst_win) = stream_windows_shared(&producer, &info, ch, scr);
                stream_phase_b(
                    scr,
                    src_win,
                    dst_win,
                    &info,
                    toggles,
                    fold_v1,
                    v2_blocks,
                    band_parallel,
                    false,
                    local.fused_work(ch, scale),
                    &mut accums[ch],
                );
            }
            stream_phase_a(
                &producer,
                &info,
                1,
                false,
                false,
                v2_blocks,
                false,
                scr,
                compute.formula_revision,
            );
            let (src_win, dst_win) = stream_windows_shared(&producer, &info, 1, scr);
            stream_phase_b(
                scr,
                src_win,
                dst_win,
                &info,
                toggles,
                fold_v1,
                v2_blocks,
                band_parallel,
                false,
                local.fused_work(1, scale),
                &mut accums[1],
            );
        }
        producer.recycle(stream_pool);
    }

    // The pulse-native caller latches and propagates the exact stop reason;
    // legacy extraction callers continue discarding their partial accumulators.
    let _finished = pace.finish();
    // --- Finalize: the materialized walk's per-scale epilogue, replayed
    //     on the merged accumulators (identical f64 ops on identical
    //     values ⇒ identical bits). ---
    let v1_total = if fold_v1 { n_scales * 3 * 31 } else { 0 };
    let v12_total = v1_total + n_scales * 3 * FEATURES_PER_CHANNEL_V2_TOTAL;
    let mut features = vec![0.0f64; v12_total];
    let features_v12 = &mut features[..];
    let mut prev_grad: [Option<(f64, f64)>; 3] = [None; 3];

    #[allow(clippy::needless_range_loop)] // scale derives 3+ offsets across distinct arrays
    for scale in 0..n_scales {
        let local = compute.at_scale(scale);
        let v2_blocks = local.v2_blocks;
        let toggles = V2NewFeatureToggles {
            v1_pools: local.v1_pools,
            v1_only: !v2_blocks,
            gradient_features: local.gradient,
            blockiness: local.blockiness,
            ..toggles
        };
        let (width, height) = dims[scale];
        let n = width * height;
        let scale_base = scale * 3 * FEATURES_PER_CHANNEL_V2_TOTAL;
        let mut grads: [(f64, f64); 3] = [(0.0, 0.0); 3];

        // A scale without v2 work keeps its v2 slots at the structural 0.
        for (ch, acc) in accums.iter().enumerate() {
            if !v2_blocks || !ALL_CHANNELS && !compute.channel_active(scale, ch) {
                continue;
            }
            let out = &mut features_v12
                [v1_total + scale_base + ch * FEATURES_PER_CHANNEL_V2_TOTAL..]
                [..FEATURES_PER_CHANNEL_V2_TOTAL];
            let sum_blockiness = if toggles.blockiness {
                acc.block[scale].0.fin() + acc.block[scale].1.fin()
            } else {
                0.0
            };
            grads[ch] = finish_channel_scale_at_revision(
                &acc.dense[scale],
                &acc.grad[scale],
                sum_blockiness,
                n,
                out,
                compute.omit_pjnd_fragility,
                compute.formula_revision,
            );
        }

        if fold_v1 {
            for (ch, acc) in accums.iter().enumerate() {
                if !ALL_CHANNELS && !compute.channel_active(scale, ch) {
                    continue;
                }
                let base = scale * 39 + ch * 13;
                acc.v1[scale].finalize_into(
                    n,
                    &mut features_v12[base..base + 13],
                    compute.formula_revision,
                );
                if toggles.v1_pools != V1PoolsMode::Off {
                    let cell = (scale * 3 + ch) * 6;
                    let peaks0 = n_scales * 39 + cell;
                    let mut peaks = [0.0f64; 6];
                    acc.v1[scale].finalize_peaks_into(n, &mut peaks, compute.formula_revision);
                    features_v12[peaks0..peaks0 + 6].copy_from_slice(&peaks);
                }
            }
        }

        for ch in 0..3 {
            let (gsrc, gdst) = grads[ch];
            // A channel the walk skipped at either scale has no gradient sums
            // there, so its slot keeps the structural 0.
            if let Some((prev_gsrc, prev_gdst)) = prev_grad[ch]
                && compute.at_scale(scale).gradient
                && compute.at_scale(scale - 1).gradient
                && (ALL_CHANNELS
                    || compute.channel_active(scale, ch) && compute.channel_active(scale - 1, ch))
            {
                let decay_src = gsrc / (prev_gsrc + C_GRAD_DECAY);
                let decay_dst = gdst / (prev_gdst + C_GRAD_DECAY);
                let prev_base = v1_total
                    + (scale - 1) * 3 * FEATURES_PER_CHANNEL_V2_TOTAL
                    + ch * FEATURES_PER_CHANNEL_V2_TOTAL;
                features_v12[prev_base + idx::EDGE_WIDTH_CHANGE] = bounded_dissim(
                    decay_src,
                    decay_dst,
                    C_EDGEWIDTH,
                    compute.formula_revision.stable_forms(),
                );
            }
            prev_grad[ch] = Some((gsrc, gdst));

            if scale == n_scales - 1 && n_scales >= 2 {
                let this_base = v1_total + scale_base + ch * FEATURES_PER_CHANNEL_V2_TOTAL;
                let prev_base = v1_total
                    + (scale - 1) * 3 * FEATURES_PER_CHANNEL_V2_TOTAL
                    + ch * FEATURES_PER_CHANNEL_V2_TOTAL;
                features_v12[this_base + idx::EDGE_WIDTH_CHANGE] =
                    features_v12[prev_base + idx::EDGE_WIDTH_CHANGE];
            }
        }
    }

    ZensimV2Result { features }
}

thread_local! {
    static PERF_BLUR: std::cell::Cell<f64> = const { std::cell::Cell::new(0.0) };
    static PERF_KERN: std::cell::Cell<f64> = const { std::cell::Cell::new(0.0) };
    static PERF_PASSB: std::cell::Cell<f64> = const { std::cell::Cell::new(0.0) };
}

// ============================================================================
// Tests
// ============================================================================

include!("feature_v2_tests.rs");

include!("feature_v2_dense.rs");

#[cfg(feature = "zenpsy")]
pub(crate) mod plan {
    use super::*;
    use crate::feature_v2_stream::{advance_rows_for_threads, scale_capacity_rows_for};
    use crate::streaming::{DEFAULT_CONVERT_CHUNK_ROWS, XybPyramidLevel};
    use core::mem::size_of;

    /// Pyramid dimensions for Profile A (Rev7, 4 scales, minimum 64×64).
    pub(crate) fn a_dims(w: usize, h: usize) -> [(usize, usize); crate::NUM_SCALES] {
        let mut pw = crate::blur::pyramid_plane_stride(w.max(crate::metric::MIN_PYRAMID_DIM));
        let mut ph = h.max(crate::metric::MIN_PYRAMID_DIM);
        let mut out = [(0usize, 0usize); crate::NUM_SCALES];
        for slot in &mut out {
            *slot = (pw, ph);
            pw = FormulaRevision::Rev7.pyramid_half(pw);
            ph = FormulaRevision::Rev7.pyramid_half(ph);
        }
        out
    }

    /// Exact heap bytes of the 4-scale XYB pyramid vectors + `Vec<XybPyramidLevel>` header.
    pub(crate) fn a_pyramid_bytes(w: usize, h: usize) -> Option<u64> {
        let dims = a_dims(w, h);
        let mut bytes =
            (crate::NUM_SCALES as u64).checked_mul(size_of::<XybPyramidLevel>() as u64)?;
        for (sw, sh) in dims {
            bytes = bytes.checked_add((sw as u64).checked_mul(sh as u64)?.checked_mul(3 * 4)?)?;
        }
        Some(bytes)
    }

    /// Heap bytes of `Arc<BlockPool>` constructed inside `ZensimScratch::new()`.
    pub(crate) const fn arc_block_pool_bytes() -> u64 {
        #[cfg(feature = "threads")]
        {
            (size_of::<crate::feature_v2_blocks::BlockPool>() + 2 * size_of::<usize>()) as u64
        }
        #[cfg(not(feature = "threads"))]
        {
            0
        }
    }

    /// Exact heap bytes retained by `ZenpsyReference` for Profile A.
    pub(crate) fn a_retained_heap_bytes(w: usize, h: usize) -> Option<u64> {
        a_pyramid_bytes(w, h)?.checked_add(arc_block_pool_bytes())
    }

    /// Per-chunk scratch bytes inside `streaming::convert_source_to_xyb_observed`.
    fn convert_chunk_bytes(
        pw: usize,
        chunk_h: usize,
        srgb_u8: bool,
        need_gamut: bool,
    ) -> Option<u64> {
        let pw = pw as u64;
        let ch = chunk_h as u64;
        if need_gamut {
            pw.checked_mul(12)
        } else if srgb_u8 {
            ch.checked_mul(pw)?.checked_mul(3)
        } else {
            ch.checked_mul(pw)?
                .checked_mul(12)?
                .checked_add(pw.checked_mul(12)?)
        }
    }

    /// Conversion scratch `(est, bnd)` for `convert_source_to_xyb_observed` over `rows` rows.
    pub(crate) fn a_convert_scratch(
        pw: usize,
        rows: usize,
        est_threads: usize,
        bnd_threads: usize,
        srgb_u8: bool,
        need_gamut: bool,
    ) -> Option<(u64, u64)> {
        let chunk_rows = DEFAULT_CONVERT_CHUNK_ROWS;
        let n_chunks = rows.div_ceil(chunk_rows).max(1);
        let first_h = rows.min(chunk_rows);
        let per_chunk = convert_chunk_bytes(pw, first_h, srgb_u8, need_gamut)?;
        let chunk_vecs = (n_chunks as u64)
            .checked_mul(3)?
            .checked_mul(size_of::<&mut [f32]>() as u64)?;

        let calc = |threads: usize, is_est: bool| -> Option<u64> {
            let par = cfg!(feature = "threads") && threads > 1;
            if !par && srgb_u8 && !need_gamut {
                return Some(0);
            }
            if !par {
                return chunk_vecs.checked_add(per_chunk);
            }
            let active = if is_est && srgb_u8 && !need_gamut {
                n_chunks.min((threads / 2).max(1)) as u64
            } else {
                n_chunks.min(threads) as u64
            };
            chunk_vecs.checked_add(active.checked_mul(per_chunk)?)
        };
        let est = calc(est_threads, true)?;
        let bnd = calc(bnd_threads, false)?.max(est);
        Some((est, bnd))
    }

    /// Peak heap bytes during Profile A `PrecomputedReference::new_pulse`.
    pub(crate) fn a_prepare_peak_bytes(
        w: usize,
        h: usize,
        est_threads: usize,
        bnd_threads: usize,
        srgb_u8: bool,
        need_gamut: bool,
    ) -> Option<(u64, u64)> {
        let retained = a_retained_heap_bytes(w, h)?;
        let pyramid = a_pyramid_bytes(w, h)?;
        let pw = w.max(crate::metric::MIN_PYRAMID_DIM);
        let ph = h.max(crate::metric::MIN_PYRAMID_DIM);
        let needs_pad = w < crate::metric::MIN_PYRAMID_DIM || h < crate::metric::MIN_PYRAMID_DIM;
        let pad_bpp: u64 = if srgb_u8 { 3 } else { 16 };
        let pad_img = if needs_pad {
            (pw as u64).checked_mul(ph as u64)?.checked_mul(pad_bpp)?
        } else {
            0
        };
        let dims_vec = (crate::NUM_SCALES as u64).checked_mul(size_of::<(usize, usize)>() as u64)?;
        let (conv_est, conv_bnd) =
            a_convert_scratch(pw, ph, est_threads, bnd_threads, srgb_u8, need_gamut)?;

        let est = pad_img
            .checked_add(dims_vec)?
            .checked_add(pyramid)?
            .checked_add(conv_est)?
            .max(retained);
        let bnd = pad_img
            .checked_add(dims_vec)?
            .checked_add(pyramid)?
            .checked_add(conv_bnd)?
            .max(retained)
            .max(est);
        Some((est, bnd))
    }

    fn stream_channel_accums_bytes(n_band_slots: usize) -> u64 {
        let cell = size_of::<DenseAccum>()
            + size_of::<GradientAccum>()
            + size_of::<V1BasicSums>()
            + size_of::<(crate::featcanon::SumVar, crate::featcanon::SumVar)>();
        let slots = n_band_slots.clamp(1, V1_BANDS_PER_STRIP);
        (crate::NUM_SCALES * cell + slots * size_of::<FoldPoolScratch>()) as u64
    }

    /// Exact plane + fixed bytes for the `n_jobs` largest strip jobs in a Profile A walk.
    #[cfg(feature = "threads")]
    fn rev5_jobs_bytes(
        dims: &[(usize, usize); crate::NUM_SCALES],
        n_jobs: usize,
        threads: usize,
        worst_case_panel: bool,
    ) -> Option<u64> {
        let per_job_fixed =
            (size_of::<Rev5StripJob>() as u64).checked_add(stream_channel_accums_bytes(1))?;
        let mut total = (n_jobs as u64).checked_mul(size_of::<Rev5StripJob>() as u64)?;
        let mut rem = n_jobs;
        for &(sw, sh) in dims {
            if rem == 0 {
                break;
            }
            let scale_jobs = sh.div_ceil(STRIP_ROWS).checked_mul(3)?;
            let take = rem.min(scale_jobs);
            let max_strip_h = sh.min(STRIP_ROWS);
            let wide_h = max_strip_h + 2 * HALO_P;
            let n = (sw as u64).checked_mul(wide_h as u64)?;
            let panel = if !worst_case_panel && threads >= 8 {
                crate::blur::fused_panel_hbuf_len(sw, wide_h, BLUR_RADIUS, FormulaRevision::Rev7)
                    .map(|v| v as u64)
            } else {
                None
            };
            let panel_act = panel.is_some() && (threads >= 12 || sw >= 2048);
            let need_h01 = if panel_act { panel.unwrap() } else { n };
            let need_h23 = panel.unwrap_or(n);
            let planes = n
                .checked_mul(7)?
                .checked_add(need_h01.checked_mul(2)?)?
                .checked_add(need_h23.checked_mul(2)?)?
                .checked_mul(4)?;
            let one = planes.checked_add(per_job_fixed)?;
            total = total.checked_add((take as u64).checked_mul(one)?)?;
            rem -= take;
        }
        Some(total)
    }

    /// Total peak heap bytes (including 720-f64 output `features`) for Profile A score-only walk.
    #[allow(clippy::too_many_arguments)]
    fn a_walk_single(
        w: usize,
        h: usize,
        threads: usize,
        warm_cached: bool,
        srgb_u8: bool,
        need_gamut: bool,
        hdr: bool,
        is_bound: bool,
        scorer_bytes: u64,
        features_bytes: u64,
    ) -> Option<u64> {
        let dims = a_dims(w, h);
        let (pw, ph) = dims[0];
        let needs_pad = w < crate::metric::MIN_PYRAMID_DIM || h < crate::metric::MIN_PYRAMID_DIM;
        let pad_bpp: u64 = if srgb_u8 { 3 } else { 16 };
        // Warm score-only reflect-pads distorted once; cold pads both source & distorted.
        let pad_sides: u64 = if !needs_pad {
            0
        } else if warm_cached {
            1
        } else {
            2
        };
        let pad_bytes = pad_sides
            .checked_mul(pw as u64)?
            .checked_mul(ph as u64)?
            .checked_mul(pad_bpp)?;

        let parallel = cfg!(feature = "threads")
            && threads >= 2
            && pw.saturating_mul(ph) >= PARALLEL_MIN_PIXELS;
        let strip_max_n = (pw as u64).checked_mul((STRIP_ROWS + 2 * HALO_P) as u64)?;
        let strip_max_n_usize = usize::try_from(strip_max_n).ok()?;

        #[cfg(feature = "threads")]
        let batch_limit = if parallel && ph > STRIP_ROWS {
            let total_jobs: usize = dims
                .iter()
                .map(|&(_, sh)| sh.div_ceil(STRIP_ROWS) * 3)
                .sum();
            let cap16 = rev5_job_limit(strip_max_n_usize, 16, REV5_JOB_BUDGET_BYTES);
            if total_jobs >= REV5_MIN_JOB_SLOTS && total_jobs <= cap16 {
                total_jobs
            } else {
                rev5_job_limit(strip_max_n_usize, threads.max(4), REV5_JOB_BUDGET_BYTES)
            }
        } else {
            0
        };
        #[cfg(not(feature = "threads"))]
        let batch_limit = {
            let _ = strip_max_n_usize;
            0usize
        };

        let block_walk = cfg!(feature = "threads") && batch_limit > 0 && !warm_cached && !hdr;

        // Fixed walk overhead: 3 * StreamChannelAccums + dense/blockiness row scratch + Vecs.
        let band_slots = if block_walk || !parallel {
            1
        } else {
            V1_BANDS_PER_STRIP
        };
        let accums_fixed = 3u64
            .checked_mul(stream_channel_accums_bytes(band_slots))?
            .checked_add(36_864)?
            .checked_add((pw as u64).checked_mul(16)?)?;

        let walk_bytes = if block_walk {
            #[cfg(feature = "threads")]
            {
                use crate::feature_v2_blocks::CHUNK_ROWS;
                let t = threads.max(2);
                let ahead_chunks = if pw > 1600 { t.min(4) } else { t.min(8) };
                let scratch_cap = if pw > 1600 {
                    let per_job = (pw as u64)
                        .checked_mul((STRIP_ROWS + 2 * HALO_P) as u64)?
                        .checked_mul(7 * 4)?;
                    let per_job_u = usize::try_from(per_job).unwrap_or(usize::MAX).max(1);
                    (134_217_728usize / per_job_u).clamp(6, 12)
                } else {
                    12
                };
                let limit = batch_limit.min(scratch_cap);
                let jobs = rev5_jobs_bytes(&dims, limit, t, is_bound && t < 12)?;

                // Each chunk-side holds 3 channels across all 4 scales.
                let mut one_chunk_side = 0u64;
                for (s, &(sw, _)) in dims.iter().enumerate() {
                    let rows = (CHUNK_ROWS >> s) as u64;
                    one_chunk_side = one_chunk_side
                        .checked_add(rows.checked_mul(sw as u64)?.checked_mul(3 * 4)?)?;
                }
                let n_chunks = ph.div_ceil(CHUNK_ROWS);
                let chunk_sides = if is_bound {
                    (2 * n_chunks).min(2 * (ahead_chunks * 2 + 4)) as u64
                } else {
                    (2 * n_chunks).min(2 * (ahead_chunks + 5)) as u64
                };
                let blocks = chunk_sides.checked_mul(one_chunk_side)?;

                // Per-chunk conversion scratch inside `produce_chunk` (parallel=false per task).
                let conv = if srgb_u8 && !need_gamut {
                    0
                } else {
                    let per_c = convert_chunk_bytes(pw, CHUNK_ROWS.min(ph), srgb_u8, need_gamut)?;
                    let prod_limit = 2 * ahead_chunks;
                    let active = if is_bound {
                        (2 * n_chunks).min(prod_limit).min(t) as u64
                    } else {
                        (2 * n_chunks).min(prod_limit).min((t / 2).max(1)) as u64
                    };
                    active.checked_mul(per_c)?
                };
                // The block walk locks all scale pools. Apple std boxes a
                // 64-byte pthread mutex at each first lock.
                let mutexes = if cfg!(target_vendor = "apple") {
                    (crate::NUM_SCALES * 64) as u64
                } else {
                    0
                };
                // Overhead for RowBlock Arcs, BTreeMap, VecDeques, channel msgs.
                let queue_overhead = if is_bound {
                    chunk_sides.checked_mul(4096)?.checked_add(16_384)?
                } else {
                    chunk_sides.checked_mul(1024)?
                };
                jobs.checked_add(blocks)?
                    .checked_add(conv)?
                    .checked_add(accums_fixed)?
                    .checked_add(mutexes)?
                    .checked_add(queue_overhead)?
            }
            #[cfg(not(feature = "threads"))]
            {
                0
            }
        } else {
            let adv = advance_rows_for_threads(if parallel { threads } else { 1 }, ph);
            let mut producer_bytes = 0u64;
            for (s, &(sw, sh)) in dims.iter().enumerate() {
                let cap_r = scale_capacity_rows_for(s, sh, adv) as u64;
                producer_bytes = producer_bytes
                    .checked_add((sw as u64).checked_mul(cap_r)?.checked_mul(6 * 4)?)?;
            }
            let n_new = adv.min(ph);
            let sides: u64 = if warm_cached || !parallel { 1 } else { 2 };
            let (conv_est, conv_bnd) = a_convert_scratch(
                pw,
                n_new,
                if parallel { threads } else { 1 },
                if parallel { threads } else { 1 },
                srgb_u8,
                need_gamut,
            )?;
            let conv = (if is_bound { conv_bnd } else { conv_est }).checked_mul(sides)?;

            if batch_limit > 0 {
                #[cfg(feature = "threads")]
                {
                    let strips = strip_max_n.checked_mul(3 * 2 * 4)?;
                    let jobs =
                        rev5_jobs_bytes(&dims, batch_limit, threads, is_bound && threads < 12)?;
                    strips
                        .checked_add(producer_bytes)?
                        .checked_add(jobs)?
                        .checked_add(conv)?
                        .checked_add(accums_fixed)?
                }
                #[cfg(not(feature = "threads"))]
                {
                    0
                }
            } else {
                // Serial / small-image walk: 3 * 14 = 42 planes in V2Scratch.strips.
                let strips = strip_max_n.checked_mul(3 * 14 * 4)?;
                strips
                    .checked_add(producer_bytes)?
                    .checked_add(conv)?
                    .checked_add(accums_fixed)?
            }
        };

        // Cold walks allocate a temporary `V2Scratch` including `Arc<BlockPool>`.
        let cold_pool = if warm_cached {
            0
        } else {
            arc_block_pool_bytes()
        };
        let post_score = features_bytes.checked_add(scorer_bytes)?;
        let walk_total = pad_bytes.checked_add(cold_pool)?.checked_add(walk_bytes)?;
        Some(walk_total.max(post_score))
    }

    /// Profile A score-only walk total peak bytes `(est, bnd)` (including 720-f64 output).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn a_walk_total_bytes(
        w: usize,
        h: usize,
        est_threads: usize,
        bnd_threads: usize,
        warm_cached: bool,
        srgb_u8: bool,
        need_gamut: bool,
        hdr: bool,
        scorer_bytes: u64,
        features_bytes: u64,
    ) -> Option<(u64, u64)> {
        let est = a_walk_single(
            w,
            h,
            est_threads,
            warm_cached,
            srgb_u8,
            need_gamut,
            hdr,
            false,
            scorer_bytes,
            features_bytes,
        )?;
        let mut bnd = a_walk_single(
            w,
            h,
            bnd_threads,
            warm_cached,
            srgb_u8,
            need_gamut,
            hdr,
            true,
            scorer_bytes,
            features_bytes,
        )?;
        // Also cover intermediate thread counts when a caller supplies a custom pool
        // with fewer threads than `bnd_threads` (e.g. threads=8..11 where fused panel
        // is partial, or serial fallback at threads=1).
        if bnd_threads > 1 {
            let ser = a_walk_single(
                w,
                h,
                1,
                warm_cached,
                srgb_u8,
                need_gamut,
                hdr,
                true,
                scorer_bytes,
                features_bytes,
            )?;
            bnd = bnd.max(ser);
        }
        // Small safety cushion on parallel nondeterministic scheduling.
        if cfg!(feature = "threads") && bnd_threads > 1 {
            let slack = (bnd / 25).max(8_192);
            bnd = bnd.checked_add(slack)?;
        } else {
            bnd = bnd.checked_add(4_096)?;
        }
        bnd = bnd.max(est);
        Some((est, bnd))
    }

    /// Profile A warm diffmap peak scratch bytes `(est, bnd)` (excluding owned `ZenpsyEvaluation`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn a_warm_diffmap_scratch_bytes(
        w: usize,
        h: usize,
        est_threads: usize,
        bnd_threads: usize,
        srgb_u8: bool,
        need_gamut: bool,
        hdr: bool,
        scorer_bytes: u64,
        features_bytes: u64,
    ) -> Option<(u64, u64)> {
        let dims = a_dims(w, h);
        let (pw, ph) = dims[0];
        let needs_pad = w < crate::metric::MIN_PYRAMID_DIM || h < crate::metric::MIN_PYRAMID_DIM;
        let pad_bpp: u64 = if srgb_u8 { 3 } else { 16 };
        let pad_img = if needs_pad {
            (pw as u64).checked_mul(ph as u64)?.checked_mul(pad_bpp)?
        } else {
            0
        };
        let map_padded = (pw as u64).checked_mul(ph as u64)?.checked_mul(4)?;
        let map_orig = (w as u64).checked_mul(h as u64)?.checked_mul(4)?;

        // Phase 1: `compute_map_with_ref_pulse`
        // Peak occurs at whichever is largest of:
        // (a) XYB conversion (`dst_planes + conv`),
        // (b) band processing (`dst_planes + scale_dms + active_bands * ScaleBuffers`),
        // (c) flattening scale-0 `band_dms` into `full_dm` (`dst_planes + 2 * map_padded`),
        // (d) fusing `scale_dms` into `fused` while `dealloc_planes` may still hold
        //     `dst_planes` on a background thread (`dst_planes + scale_dms + map_padded`).
        let dst_planes = map_padded.checked_mul(3)?;
        let mut scale_dms = 0u64;
        for (sw, sh) in dims {
            scale_dms =
                scale_dms.checked_add((sw as u64).checked_mul(sh as u64)?.checked_mul(4)?)?;
        }
        let (conv_est, conv_bnd) =
            a_convert_scratch(pw, ph, est_threads, bnd_threads, srgb_u8, need_gamut)?;
        let n_bands = ph.div_ceil(32).max(1);
        let one_band_bufs = (pw as u64).checked_mul(42 * 7 * 4)?;
        let est_bands = if cfg!(feature = "threads") && est_threads > 1 {
            n_bands.min(est_threads) as u64
        } else {
            1
        };
        let bnd_bands = if cfg!(feature = "threads") && bnd_threads > 1 {
            n_bands.min(bnd_threads) as u64
        } else {
            1
        };
        let p1_flatten = dst_planes
            .checked_add(map_padded)?
            .checked_add(map_padded)?;
        let p1_fuse_est = if cfg!(feature = "threads") {
            dst_planes.checked_add(scale_dms)?.checked_add(map_padded)?
        } else {
            scale_dms.checked_add(map_padded)?
        };
        let p1_fuse_bnd = p1_fuse_est.checked_add(8_192)?;
        let p1_est = pad_img.checked_add(
            dst_planes
                .checked_add(conv_est)?
                .max(
                    dst_planes
                        .checked_add(scale_dms)?
                        .checked_add(est_bands.checked_mul(one_band_bufs)?)?,
                )
                .max(p1_flatten)
                .max(p1_fuse_est),
        )?;
        let p1_bnd = pad_img.checked_add(
            dst_planes
                .checked_add(conv_bnd)?
                .max(
                    dst_planes
                        .checked_add(scale_dms)?
                        .checked_add(bnd_bands.checked_mul(one_band_bufs)?)?,
                )
                .max(p1_flatten)
                .max(p1_fuse_bnd),
        )?;

        // Phase 2: `diffmap_padded` stays live across `compute_with_ref_into_pulse`
        // (which uses a fresh temporary `ZensimScratch::new()`, allocating `arc_block_pool_bytes()`).
        let (walk_est, walk_bnd) = a_walk_total_bytes(
            w,
            h,
            est_threads,
            bnd_threads,
            true,
            srgb_u8,
            need_gamut,
            hdr,
            scorer_bytes,
            features_bytes,
        )?;
        let tmp_pool = arc_block_pool_bytes();
        let p2_est = map_padded.checked_add(tmp_pool)?.checked_add(walk_est)?;
        let p2_bnd = map_padded.checked_add(tmp_pool)?.checked_add(walk_bnd)?;

        // Phase 3: `finish_diffmap` crops if padded.
        let p3 = map_padded.checked_add(if needs_pad { map_orig } else { 0 })?;

        let est = p1_est.max(p2_est).max(p3);
        let bnd = p1_bnd.max(p2_bnd).max(p3).max(est);
        Some((est, bnd))
    }
}

#[cfg(test)]
mod hdr_admission_tests {
    use super::*;

    #[test]
    fn cube_root_white_must_be_finite_and_positive() {
        use crate::{AlphaMode, PixelFormat, StridedBytes};
        let bytes = [0u8; 16];
        let image = StridedBytes::try_with_alpha_mode(
            &bytes,
            1,
            1,
            16,
            PixelFormat::LinearF32Rgba,
            AlphaMode::Opaque,
        )
        .unwrap();
        for unit_nits in [0.0, -1.0, f32::NAN, f32::INFINITY] {
            assert!(matches!(
                validate_hdr_pair(
                    &image,
                    &image,
                    HdrEncoding::Linear,
                    HdrFrontEnd::CubeRoot { unit_nits },
                    None
                ),
                Err(ZensimError::UnsupportedPixelFormat)
            ));
        }
        assert!(
            validate_hdr_pair(
                &image,
                &image,
                HdrEncoding::Linear,
                HdrFrontEnd::CubeRoot {
                    unit_nits: HDR_SDR_WHITE_NITS
                },
                None
            )
            .is_ok()
        );
    }
}
