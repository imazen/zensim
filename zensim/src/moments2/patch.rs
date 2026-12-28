//! Incremental full-frame/region patch session for `ZensimProfile::B` (`RefMoments2`).
//!
//! Because every one of Profile B's 288 features is an additive `f64` sum over
//! finite-radius (`RADIUS = 5`) single-pass `11×11` box-blur moments and `2×2`
//! Haar chroma cells, replacing a rectangular patch `(x0..x1, y0..y1)` affects
//! only a tiny halo at each of the 4 pyramid scales.
//!
//! Design properties:
//! - **Zero mutation on probe / rollback**: speculative `probe_patch` and
//!   `try_patch` write into reusable staged buffers, leaving committed candidate
//!   planes and horizontal box sums untouched. Rollback is O(1).
//! - **Zero recomputation on commit**: `try_patch` returning `Commit` copies
//!   only the staged modified pixels and `hm1` spans directly into committed
//!   planes.
//! - **Same-rect old-halo cache**: repeated probes on the same patch rectangle
//!   (e.g. testing 10–50 quantization candidates for one 8×8 JPEG block) reuse
//!   the old halo contribution in O(1), cutting probe work nearly in half.
//! - **Exact `reflect_101` boundary handling**: matches full-frame warm scoring
//!   across arbitrary patch sizes (`1×1` through full frame), odd coordinates,
//!   image edges, and odd image dimensions.

use core::ops::Range;
use how_far::{Paced, Pulse};

use crate::error::ZensimError;
use crate::metric::{BakeScorer, ZensimResult, score_b_features_with_scorer};
use crate::source::ImageSource;

use super::kernels::{HaloSliceArgs, KernelCall, Moments2Kernels, OFFSETS, dispatch_with_kernels};
use super::{
    Geometry, MAX_LANES, PixelStencil, RADIUS, RowConvertScratch, RowFeed, StripAcc, TAPS,
    WarmRefView, load_feed_row, mirror_plane, native_feed, pack_288_warm_into, reflect_101, y_tap,
};

/// Exact worst-case single-sided spatial influence radius (in scale-0 pixels)
/// of `ZensimProfile::B`: `RADIUS = 5` at scale 3 (`8×` downsampled) reaches
/// `5 * 8 + 7 = 47` pixels (reported as 48 to align on an 8-pixel boundary).
pub(crate) const PATCH_HALO_PIXELS: u32 = 48;

#[inline]
fn affected_range(m0: usize, m1: usize, len: usize) -> Range<usize> {
    if len <= RADIUS {
        0..len
    } else {
        m0.saturating_sub(RADIUS)..(m1 + RADIUS).min(len)
    }
}

#[inline]
fn moment_channels(scale: usize) -> &'static [usize] {
    if scale < 2 { &[1] } else { &[0, 1, 2] }
}

struct CandidateScale {
    padded: usize,
    pixel_stride: usize,
    pixels: [Vec<f32>; 3],
    hm1: [Vec<f32>; 3],
}

impl CandidateScale {
    fn alloc(geometry: Geometry, scale: usize) -> Self {
        let padded = geometry.width.next_multiple_of(MAX_LANES);
        let pixel_stride = padded + MAX_LANES;
        let h = geometry.height;
        let pixels = core::array::from_fn(|_| vec![0.0_f32; h * pixel_stride]);
        let hm1 = core::array::from_fn(|c| {
            if scale >= 2 || c == 1 {
                vec![0.0_f32; h * padded]
            } else {
                Vec::new()
            }
        });
        Self {
            padded,
            pixel_stride,
            pixels,
            hm1,
        }
    }

    #[inline(always)]
    fn pixel_row(&self, c: usize, y: usize) -> &[f32] {
        let s = y * self.pixel_stride;
        &self.pixels[c][s..s + self.pixel_stride]
    }

    #[inline(always)]
    fn pixel_row_mut(&mut self, c: usize, y: usize) -> &mut [f32] {
        let s = y * self.pixel_stride;
        &mut self.pixels[c][s..s + self.pixel_stride]
    }

    #[inline(always)]
    fn hm1_row(&self, c: usize, y: usize) -> &[f32] {
        let s = y * self.padded;
        &self.hm1[c][s..s + self.padded]
    }

    #[inline(always)]
    fn hm1_row_mut(&mut self, c: usize, y: usize) -> &mut [f32] {
        let s = y * self.padded;
        &mut self.hm1[c][s..s + self.padded]
    }

    fn retained_bytes(&self) -> usize {
        let f = core::mem::size_of::<f32>();
        f * (self.pixels.iter().map(Vec::capacity).sum::<usize>()
            + self.hm1.iter().map(Vec::capacity).sum::<usize>())
    }
}

#[derive(Clone, Copy)]
struct OldHaloCache {
    generation: u64,
    rect: (usize, usize, usize, usize),
    old_acc: StripAcc,
}

#[derive(Default)]
struct StagedScale {
    mx0: usize,
    mx1: usize,
    my0: usize,
    my1: usize,
    hx0: usize,
    hx1: usize,
    hy0: usize,
    hy1: usize,
    pix_stride: usize,
    hm1_stride: usize,
    patch_pix: [Vec<f32>; 3],
    staged_pix: [Vec<f32>; 3],
    staged_hm1: [Vec<f32>; 3],
}

impl StagedScale {
    fn prepare(&mut self, mx: Range<usize>, my: Range<usize>, geom: Geometry, scale: usize) {
        let hx = affected_range(mx.start, mx.end, geom.width);
        let hy = affected_range(my.start, my.end, geom.height);
        self.mx0 = mx.start;
        self.mx1 = mx.end;
        self.my0 = my.start;
        self.my1 = my.end;
        self.hx0 = hx.start;
        self.hx1 = hx.end;
        self.hy0 = hy.start;
        self.hy1 = hy.end;

        let mw = mx.len();
        let mh = my.len();
        let span_w = hx.len();
        self.hm1_stride = span_w.next_multiple_of(MAX_LANES);
        self.pix_stride = self.hm1_stride + 2 * RADIUS + MAX_LANES;

        let patch_len = mw * mh;
        for p in &mut self.patch_pix {
            if p.len() < patch_len {
                p.resize(patch_len, 0.0);
            }
        }
        let staged_pix_len = mh * self.pix_stride;
        let staged_hm1_len = mh * self.hm1_stride;
        for &c in moment_channels(scale) {
            if self.staged_pix[c].len() < staged_pix_len {
                self.staged_pix[c].resize(staged_pix_len, 0.0);
            }
            if self.staged_hm1[c].len() < staged_hm1_len {
                self.staged_hm1[c].resize(staged_hm1_len, 0.0);
            }
        }
    }

    fn release(&mut self) {
        for v in self
            .patch_pix
            .iter_mut()
            .chain(&mut self.staged_pix)
            .chain(&mut self.staged_hm1)
        {
            *v = Vec::new();
        }
    }
}

#[derive(Default)]
struct PatchScratch {
    convert: RowConvertScratch,
    row_xyb: [Vec<f32>; 3],
    pair_top: Vec<f32>,
    pair_bot: Vec<f32>,
    haar_dummy_out: Vec<f32>,
    staged: [StagedScale; 4],
    saved: [StagedScale; 4],
    b_scorer: Option<BakeScorer<'static>>,
}

impl PatchScratch {
    fn release(&mut self) {
        self.convert = RowConvertScratch::default();
        for v in &mut self.row_xyb {
            *v = Vec::new();
        }
        self.pair_top = Vec::new();
        self.pair_bot = Vec::new();
        self.haar_dummy_out = Vec::new();
        for s in &mut self.staged {
            s.release();
        }
        for s in &mut self.saved {
            s.release();
        }
        // Keep `b_scorer` (`BakeScorer`) as it's tiny and avoids reloading on next probe.
    }
}

/// Candidate evaluation result produced by [`WarmBPatchSession::stage_patch`].
pub(crate) struct StagedEval {
    acc: StripAcc,
    features: [f64; 288],
    mean_offset: [f64; 3],
    raw: f64,
    score: f64,
    all_zero: bool,
}

impl StagedEval {
    #[inline]
    pub(crate) fn score(&self) -> f64 {
        self.score
    }

    pub(crate) fn into_result(self) -> ZensimResult {
        let mut result = ZensimResult::new(
            100.0,
            0.0,
            self.features.to_vec(),
            crate::ZensimProfile::B,
            self.mean_offset,
        );
        if self.all_zero {
            return result.mark_identical();
        }
        result.set_mlp_score(self.raw, self.score);
        result.with_profile(crate::ZensimProfile::B)
    }
}

/// Incremental full-frame or region patch session for `ZensimProfile::B`.
pub(crate) struct WarmBPatchSession<'a> {
    view: WarmRefView<'a>,
    scales: [CandidateScale; 4],
    acc: StripAcc,
    current_features: [f64; 288],
    current_mean_offset: [f64; 3],
    current_raw: f64,
    current_score: f64,
    current_identical: bool,
    generation: u64,
    old_cache: Option<OldHaloCache>,
    saved_eval: Option<StagedEval>,
    scratch: PatchScratch,
}

/// Closed-form retained host heap bytes for a Profile B patch session of size `(w, h)`.
pub(crate) fn retained_bytes_estimate(w: usize, h: usize) -> Option<u64> {
    let g = super::geometry_4(w, h);
    let mut bytes = core::mem::size_of::<WarmBPatchSession<'static>>() as u64;
    for (s, shape) in g.iter().enumerate() {
        let padded = shape.width.checked_next_multiple_of(MAX_LANES)? as u64;
        let pstride = padded.checked_add(MAX_LANES as u64)?;
        let sh = shape.height as u64;
        let pix_floats = sh.checked_mul(pstride)?.checked_mul(3)?;
        let hm1_ch = if s < 2 { 1u64 } else { 3u64 };
        let hm1_floats = sh.checked_mul(padded)?.checked_mul(hm1_ch)?;
        bytes = bytes.checked_add(pix_floats.checked_add(hm1_floats)?.checked_mul(4)?)?;
    }
    Some(bytes)
}

/// Closed-form transient scratch bytes for probing/applying a patch of size `(pw, ph)`
/// on a frame of size `(w, h)`. Returns `(single_slot_bytes, dual_slot_staged_bytes)` so
/// callers can report single-probe expected scratch alongside the dual-buffer upper bound
/// used by [`zenpsy_api::StagedPatchSession`].
pub(crate) fn patch_scratch_bytes_estimate(
    w: usize,
    h: usize,
    pw: usize,
    ph: usize,
) -> Option<(u64, u64)> {
    let g = super::geometry_4(w, h);
    let row_len = pw
        .checked_next_multiple_of(MAX_LANES)?
        .checked_add(MAX_LANES)? as u64;
    let mut shared = row_len.checked_mul(3 * 4)?;
    // Pair assembly + linear row conversion headroom
    shared = shared.checked_add((pw.max(4) as u64).checked_mul(32)?)?;

    let mut slot_bytes = 0u64;
    let mut mw = pw;
    let mut mh = ph;
    for (s, shape) in g.iter().enumerate() {
        let span_w = (mw + 2 * RADIUS).min(shape.width);
        let hm1_stride = span_w.checked_next_multiple_of(MAX_LANES)? as u64;
        let pix_stride = hm1_stride.checked_add((2 * RADIUS + MAX_LANES) as u64)?;
        let mh_u = mh as u64;
        let mw_u = mw as u64;
        let m_ch = if s < 2 { 1u64 } else { 3u64 };
        let patch_f = mw_u.checked_mul(mh_u)?.checked_mul(3)?;
        let staged_f = mh_u
            .checked_mul(pix_stride.checked_add(hm1_stride)?)?
            .checked_mul(m_ch)?;
        slot_bytes = slot_bytes.checked_add(patch_f.checked_add(staged_f)?.checked_mul(4)?)?;
        mw = mw.div_ceil(2) + 1;
        mh = mh.div_ceil(2) + 1;
    }
    let single = shared.checked_add(slot_bytes)?;
    let dual = single.checked_add(slot_bytes)?;
    Some((single, dual))
}

impl<'a> WarmBPatchSession<'a> {
    pub(crate) fn new(
        view: WarmRefView<'a>,
        baseline: &impl ImageSource,
        pulse: &dyn Pulse,
    ) -> Result<Self, ZensimError> {
        let g = view.geometry;
        if baseline.width() != g[0].width || baseline.height() != g[0].height {
            return Err(ZensimError::DimensionMismatch);
        }
        let scales = [
            CandidateScale::alloc(g[0], 0),
            CandidateScale::alloc(g[1], 1),
            CandidateScale::alloc(g[2], 2),
            CandidateScale::alloc(g[3], 3),
        ];
        let mut session = Self {
            view,
            scales,
            acc: StripAcc::default(),
            current_features: [0.0; 288],
            current_mean_offset: [0.0; 3],
            current_raw: 0.0,
            current_score: 100.0,
            current_identical: true,
            generation: 0,
            old_cache: None,
            saved_eval: None,
            scratch: PatchScratch::default(),
        };
        session.reset_candidate_with_atomicity(baseline, pulse, false)?;
        Ok(session)
    }

    #[inline]
    pub(crate) fn current_score(&self) -> f64 {
        self.current_score
    }

    #[inline]
    pub(crate) fn size(&self) -> (usize, usize) {
        (self.view.geometry[0].width, self.view.geometry[0].height)
    }

    #[allow(dead_code)]
    pub(crate) fn retained_bytes(&self) -> usize {
        core::mem::size_of::<Self>()
            + self
                .scales
                .iter()
                .map(CandidateScale::retained_bytes)
                .sum::<usize>()
    }

    pub(crate) fn release_scratch(&mut self) {
        self.saved_eval = None;
        self.scratch.release();
    }

    #[inline]
    pub(crate) fn has_saved(&self) -> bool {
        self.saved_eval.is_some()
    }

    #[inline]
    pub(crate) fn discard_saved(&mut self) {
        self.saved_eval = None;
    }

    /// Save the just-staged candidate (`self.scratch.staged`) into the dedicated
    /// saved-best slot via an O(1) buffer swap of the 4 scale scratch slots
    /// (zero heap allocation; copies the fixed-size `StagedEval` summary).
    #[inline]
    pub(crate) fn keep_last_staged_as_best(&mut self, eval: StagedEval) {
        core::mem::swap(&mut self.scratch.staged, &mut self.scratch.saved);
        self.saved_eval = Some(eval);
    }

    pub(crate) fn current_result(&self) -> ZensimResult {
        let mut result = ZensimResult::new(
            100.0,
            0.0,
            self.current_features.to_vec(),
            crate::ZensimProfile::B,
            self.current_mean_offset,
        );
        if self.current_identical {
            return result.mark_identical();
        }
        result.set_mlp_score(self.current_raw, self.current_score);
        result.with_profile(crate::ZensimProfile::B)
    }

    /// Replace the entire live candidate.
    ///
    /// When `pulse.may_stop()` is `true`, builds the new pyramid in temporary planes and
    /// swaps atomically on success so any cancellation preserves both committed state and
    /// any previously staged candidate. When `pulse.may_stop()` is `false`, reuses the
    /// existing allocated planes in place with zero heap allocation.
    pub(crate) fn reset_candidate(
        &mut self,
        baseline: &impl ImageSource,
        pulse: &dyn Pulse,
    ) -> Result<ZensimResult, ZensimError> {
        self.reset_candidate_with_atomicity(baseline, pulse, pulse.may_stop())
    }

    fn reset_candidate_with_atomicity(
        &mut self,
        baseline: &impl ImageSource,
        pulse: &dyn Pulse,
        atomic: bool,
    ) -> Result<ZensimResult, ZensimError> {
        let g = self.view.geometry;
        if baseline.width() != g[0].width || baseline.height() != g[0].height {
            return Err(ZensimError::DimensionMismatch);
        }
        let feed = native_feed(baseline);

        struct ResetCall<'s, 'a, S: ImageSource> {
            session: &'s mut WarmBPatchSession<'a>,
            feed: RowFeed<'s, S>,
            pulse: &'s dyn Pulse,
            atomic: bool,
        }
        impl<S: ImageSource> KernelCall<Result<(), ZensimError>> for ResetCall<'_, '_, S> {
            fn call<K: Moments2Kernels>(&mut self, math: K) -> Result<(), ZensimError> {
                self.session
                    .reset_candidate_impl(math, self.feed, self.pulse, self.atomic)
            }
        }
        dispatch_with_kernels(ResetCall {
            session: self,
            feed,
            pulse,
            atomic,
        })?;
        Ok(self.current_result())
    }

    fn fill_candidate_scales<K: Moments2Kernels, S: ImageSource>(
        math: K,
        view: WarmRefView<'_>,
        feed: RowFeed<'_, S>,
        pulse: &dyn Pulse,
        scales: &mut [CandidateScale; 4],
        scratch: &mut PatchScratch,
    ) -> Result<StripAcc, ZensimError> {
        let g = view.geometry;
        let mut acc = StripAcc::default();
        let row_len = scales[0].pixel_stride;
        for row in &mut scratch.row_xyb {
            if row.len() < row_len {
                row.resize(row_len, 0.0);
            }
        }

        let mut pace = Paced::new(pulse, 16);
        pace.check()?;

        // 1. Load scale-0 XYB rows and accumulate dst_xyb_sum.
        for y in 0..g[0].height {
            load_feed_row(math, feed, y, &mut scratch.convert, &mut scratch.row_xyb);
            for c in 0..3 {
                let src_row = &scratch.row_xyb[c][RADIUS..RADIUS + g[0].width];
                acc.dst_xyb_sum[c] += math.sum_plane_row(src_row);
                let dst_row = scales[0].pixel_row_mut(c, y);
                dst_row[RADIUS..RADIUS + g[0].width].copy_from_slice(src_row);
                if c == 1 {
                    mirror_plane(dst_row, g[0].width);
                }
            }
            pace.step(1)?;
        }

        // 2. Downsample pyramid 0 -> 1 -> 2 -> 3 and accumulate Haar chroma at s0, s1.
        for s in 0..3 {
            let parent_w = g[s].width;
            let parent_h = g[s].height;
            let child_w = g[s + 1].width;
            let child_h = g[s + 1].height;
            let (parent_slice, rest) = scales.split_at_mut(s + 1);
            let parent = &parent_slice[s];
            let child = &mut rest[0];
            for cy in 0..child_h {
                let py_top = 2 * cy;
                let py_bot = (2 * cy + 1).min(parent_h - 1);
                for (c, group) in acc.groups[s].iter_mut().enumerate() {
                    let top = &parent.pixel_row(c, py_top)[RADIUS..RADIUS + parent_w];
                    let bot = &parent.pixel_row(c, py_bot)[RADIUS..RADIUS + parent_w];
                    let out_row = child.pixel_row_mut(c, cy);
                    if s < 2 && (c == 0 || c == 2) {
                        let hc = usize::from(c == 2);
                        let haar = &view.haar[s];
                        let off = cy * haar.stride;
                        math.downsample_haar_warm_row::<false>(
                            &haar.ha[hc][off..off + child_w],
                            &haar.va[hc][off..off + child_w],
                            &haar.da[hc][off..off + child_w],
                            &haar.ymask[off..off + child_w],
                            top,
                            bot,
                            &mut out_row[RADIUS..RADIUS + child_w],
                            group,
                            &mut [],
                            0.0,
                        );
                    } else {
                        math.downsample_row(top, bot, &mut out_row[RADIUS..RADIUS + child_w]);
                    }
                    if s + 1 >= 2 || c == 1 {
                        mirror_plane(out_row, child_w);
                    }
                }
            }
            pace.step(1)?;
        }

        // 3. Compute horizontal box sums `hm1` and full-frame vertical moments at all 4 scales.
        for (s, &geom) in g.iter().enumerate() {
            let padded = scales[s].padded;
            for &c in moment_channels(s) {
                for y in 0..geom.height {
                    let p_stride = scales[s].pixel_stride;
                    let pix_start = y * p_stride;
                    let hm1_start = y * padded;
                    let pix_slice = &scales[s].pixels[c][pix_start..pix_start + p_stride];
                    let hm1_slice = &mut scales[s].hm1[c][hm1_start..hm1_start + padded];
                    math.horizontal_dist_1m_row(pix_slice, OFFSETS[c], hm1_slice, padded);
                }
                for y in 0..geom.height {
                    let center = y as isize;
                    let taps_bc = core::array::from_fn::<_, TAPS, _>(|i| {
                        let ry = y_tap(center + i as isize - RADIUS as isize, geom.height);
                        scales[s].hm1_row(c, ry)
                    });
                    let y_b = y_tap(center - 1, geom.height);
                    let y_a = y_tap(center + 1, geom.height);
                    let (ref_before, ref_center, ref_after, mean_a_row, sa_row) = if s < 2 {
                        let yv = &view.y_scales[s];
                        (
                            yv.pixel_neighbor(y, -1),
                            yv.pixel_row(y),
                            yv.pixel_neighbor(y, 1),
                            yv.mean_row(y),
                            yv.sa_row(y),
                        )
                    } else {
                        let sv = &view.subs[s - 2];
                        (
                            sv.pixel_neighbor(c, y, -1),
                            sv.pixel_row(c, y),
                            sv.pixel_neighbor(c, y, 1),
                            sv.mean_row(c, y),
                            sv.sa_row(c, y),
                        )
                    };
                    let pixels = PixelStencil {
                        before: [ref_before, scales[s].pixel_row(c, y_b)],
                        center: [ref_center, scales[s].pixel_row(c, y)],
                        after: [ref_after, scales[s].pixel_row(c, y_a)],
                        width: geom.width,
                        height: geom.height,
                        y,
                    };
                    math.vertical_and_terms_warm_row::<false>(
                        &taps_bc,
                        mean_a_row,
                        sa_row,
                        pixels,
                        c,
                        &mut acc.groups[s][c],
                        &mut [],
                        [0.0; 4],
                    );
                }
            }
            pace.step(1)?;
        }
        pace.finish()?;
        Ok(acc)
    }

    fn reset_candidate_impl<K: Moments2Kernels, S: ImageSource>(
        &mut self,
        math: K,
        feed: RowFeed<'_, S>,
        pulse: &dyn Pulse,
        atomic: bool,
    ) -> Result<(), ZensimError> {
        if atomic {
            let g = self.view.geometry;
            let mut new_scales = [
                CandidateScale::alloc(g[0], 0),
                CandidateScale::alloc(g[1], 1),
                CandidateScale::alloc(g[2], 2),
                CandidateScale::alloc(g[3], 3),
            ];
            let acc = Self::fill_candidate_scales(
                math,
                self.view,
                feed,
                pulse,
                &mut new_scales,
                &mut self.scratch,
            )?;
            let eval = self.finalize_acc(acc)?;
            // Final cancellation check before the atomic state swap so callers never
            // observe `Cancelled` after committed state has already been replaced.
            pulse.check()?;
            self.scales = new_scales;
            self.commit_eval_state(&eval);
            self.old_cache = None;
            self.saved_eval = None;
        } else {
            let acc = Self::fill_candidate_scales(
                math,
                self.view,
                feed,
                pulse,
                &mut self.scales,
                &mut self.scratch,
            )?;
            let eval = self.finalize_acc(acc)?;
            self.commit_eval_state(&eval);
            self.old_cache = None;
            self.saved_eval = None;
        }
        Ok(())
    }

    fn finalize_acc(&mut self, acc: StripAcc) -> Result<StagedEval, ZensimError> {
        let g = self.view.geometry;
        let inv_n = 1.0 / (g[0].width * g[0].height) as f64;
        let mean_offset =
            core::array::from_fn(|c| (self.view.ref_xyb_sums[c] - acc.dst_xyb_sum[c]) * inv_n);
        let mut features = [0.0_f64; 288];
        pack_288_warm_into(&acc, &g, &self.view.scale_fragility, &mut features);
        let all_zero = features.iter().all(|&v| v == 0.0);
        let (raw, score) = if all_zero {
            (0.0, 100.0)
        } else {
            score_b_features_with_scorer(
                &mut self.scratch.b_scorer,
                &features,
                g[0].width as u32,
                g[0].height as u32,
            )?
        };
        Ok(StagedEval {
            acc,
            features,
            mean_offset,
            raw,
            score,
            all_zero,
        })
    }

    /// Speculatively evaluate replacing `(x0, y0, pw, ph)` with `patch` without
    /// modifying committed candidate state. Call [`Self::commit_staged`] to commit
    /// the just-staged patch in O(patch) with zero recomputation.
    pub(crate) fn stage_patch(
        &mut self,
        x0: usize,
        y0: usize,
        pw: usize,
        ph: usize,
        patch: &impl ImageSource,
        pulse: &dyn Pulse,
    ) -> Result<StagedEval, ZensimError> {
        pulse.check()?;
        let g0 = self.view.geometry[0];
        if pw == 0 || ph == 0 || patch.width() != pw || patch.height() != ph {
            return Err(ZensimError::DimensionMismatch);
        }
        let x1 = x0
            .checked_add(pw)
            .filter(|&v| v <= g0.width)
            .ok_or(ZensimError::DimensionMismatch)?;
        let y1 = y0
            .checked_add(ph)
            .filter(|&v| v <= g0.height)
            .ok_or(ZensimError::DimensionMismatch)?;

        let feed = native_feed(patch);
        struct StageCall<'s, 'a, S: ImageSource> {
            session: &'s mut WarmBPatchSession<'a>,
            x0: usize,
            y0: usize,
            x1: usize,
            y1: usize,
            feed: RowFeed<'s, S>,
            pulse: &'s dyn Pulse,
        }
        impl<S: ImageSource> KernelCall<Result<StagedEval, ZensimError>> for StageCall<'_, '_, S> {
            fn call<K: Moments2Kernels>(&mut self, math: K) -> Result<StagedEval, ZensimError> {
                self.session.stage_patch_impl(
                    math, self.x0, self.y0, self.x1, self.y1, self.feed, self.pulse,
                )
            }
        }
        dispatch_with_kernels(StageCall {
            session: self,
            x0,
            y0,
            x1,
            y1,
            feed,
            pulse,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn stage_patch_impl<K: Moments2Kernels, S: ImageSource>(
        &mut self,
        math: K,
        x0: usize,
        y0: usize,
        x1: usize,
        y1: usize,
        feed: RowFeed<'_, S>,
        pulse: &dyn Pulse,
    ) -> Result<StagedEval, ZensimError> {
        let g = self.view.geometry;
        let pw = x1 - x0;
        let ph = y1 - y0;

        // 1. Compute modified and affected halo bounds at all 4 scales.
        let mut mx = [0..0, 0..0, 0..0, 0..0];
        let mut my = [0..0, 0..0, 0..0, 0..0];
        mx[0] = x0..x1;
        my[0] = y0..y1;
        for s in 1..4 {
            mx[s] = (mx[s - 1].start / 2)..((mx[s - 1].end - 1) / 2 + 1);
            my[s] = (my[s - 1].start / 2)..((my[s - 1].end - 1) / 2 + 1);
        }
        for s in 0..4 {
            self.scratch.staged[s].prepare(mx[s].clone(), my[s].clone(), g[s], s);
        }

        // 2. Old halo contribution (reused in O(1) across repeated probes on same rect).
        let old_acc = if let Some(cached) = self.old_cache
            && cached.generation == self.generation
            && cached.rect == (x0, y0, x1, y1)
        {
            cached.old_acc
        } else {
            let computed = self.compute_old_halo(math, &mx, &my);
            self.old_cache = Some(OldHaloCache {
                generation: self.generation,
                rect: (x0, y0, x1, y1),
                old_acc: computed,
            });
            computed
        };

        pulse.check()?;

        // 3. New scale-0 XYB conversion + dst_xyb_sum.
        let mut new_acc = StripAcc::default();
        let row_len = pw.next_multiple_of(MAX_LANES) + MAX_LANES;
        for row in &mut self.scratch.row_xyb {
            if row.len() < row_len {
                row.resize(row_len, 0.0);
            }
        }
        for dy in 0..ph {
            load_feed_row(
                math,
                feed,
                dy,
                &mut self.scratch.convert,
                &mut self.scratch.row_xyb,
            );
            for c in 0..3 {
                let src_row = &self.scratch.row_xyb[c][RADIUS..RADIUS + pw];
                new_acc.dst_xyb_sum[c] += math.sum_plane_row(src_row);
                self.scratch.staged[0].patch_pix[c][dy * pw..(dy + 1) * pw]
                    .copy_from_slice(src_row);
            }
        }

        // 4. Downsample modified rects 0 -> 1 -> 2 -> 3 and accumulate new Haar chroma at s0, s1.
        for s in 0..3 {
            let parent_w = g[s].width;
            let parent_h = g[s].height;
            let mx_p = mx[s].clone();
            let my_p = my[s].clone();
            let mw_p = mx_p.len();
            let cx0 = mx[s + 1].start;
            let cx1 = mx[s + 1].end;
            let cy0 = my[s + 1].start;
            let cy1 = my[s + 1].end;
            let cw = cx1 - cx0;
            let px0 = 2 * cx0;
            let px1 = (2 * cx1).min(parent_w);
            let px_w = px1 - px0;

            if self.scratch.pair_top.len() < px_w {
                self.scratch.pair_top.resize(px_w, 0.0);
            }
            if self.scratch.pair_bot.len() < px_w {
                self.scratch.pair_bot.resize(px_w, 0.0);
            }
            let (parent_st, rest_st) = self.scratch.staged.split_at_mut(s + 1);
            let p_stage = &parent_st[s];
            let c_stage = &mut rest_st[0];

            for cy in cy0..cy1 {
                let py_top = 2 * cy;
                let py_bot = (2 * cy + 1).min(parent_h - 1);
                let out_off = (cy - cy0) * cw;
                for c in 0..3 {
                    let top_buf = &mut self.scratch.pair_top[..px_w];
                    let bot_buf = &mut self.scratch.pair_bot[..px_w];
                    top_buf.copy_from_slice(
                        &self.scales[s].pixel_row(c, py_top)[RADIUS + px0..RADIUS + px1],
                    );
                    if my_p.contains(&py_top) {
                        let p_off = (py_top - my_p.start) * mw_p;
                        top_buf[mx_p.start - px0..mx_p.end - px0]
                            .copy_from_slice(&p_stage.patch_pix[c][p_off..p_off + mw_p]);
                    }
                    bot_buf.copy_from_slice(
                        &self.scales[s].pixel_row(c, py_bot)[RADIUS + px0..RADIUS + px1],
                    );
                    if my_p.contains(&py_bot) {
                        let p_off = (py_bot - my_p.start) * mw_p;
                        bot_buf[mx_p.start - px0..mx_p.end - px0]
                            .copy_from_slice(&p_stage.patch_pix[c][p_off..p_off + mw_p]);
                    }

                    let out_slice = &mut c_stage.patch_pix[c][out_off..out_off + cw];
                    if s < 2 && (c == 0 || c == 2) {
                        let hc = usize::from(c == 2);
                        let haar = &self.view.haar[s];
                        let h_off = cy * haar.stride + cx0;
                        math.downsample_haar_warm_row::<false>(
                            &haar.ha[hc][h_off..h_off + cw],
                            &haar.va[hc][h_off..h_off + cw],
                            &haar.da[hc][h_off..h_off + cw],
                            &haar.ymask[h_off..h_off + cw],
                            top_buf,
                            bot_buf,
                            out_slice,
                            &mut new_acc.groups[s][c],
                            &mut [],
                            0.0,
                        );
                    } else {
                        math.downsample_row(top_buf, bot_buf, out_slice);
                    }
                }
            }
        }

        pulse.check()?;

        // 5. Build staged pixel aprons + horizontal box sums `hm1`, then evaluate
        //    new vertical moment contributions across affected halos at all 4 scales.
        for (s, &geom) in g.iter().enumerate() {
            let st = &mut self.scratch.staged[s];
            let (mx0, mx1, my0, my1) = (st.mx0, st.mx1, st.my0, st.my1);
            let (hx0, hx1, hy0, hy1) = (st.hx0, st.hx1, st.hy0, st.hy1);
            let span_w = hx1 - hx0;
            let mw = mx1 - mx0;
            let pix_stride = st.pix_stride;
            let hm1_stride = st.hm1_stride;
            let scale_comm = &self.scales[s];

            for &c in moment_channels(s) {
                for y in my0..my1 {
                    let dy = y - my0;
                    let comm_row = scale_comm.pixel_row(c, y);
                    let patch_row = &st.patch_pix[c][dy * mw..(dy + 1) * mw];
                    let dst_apron = &mut st.staged_pix[c][dy * pix_stride..(dy + 1) * pix_stride];
                    // Fill interior `[hx0 - RADIUS .. hx1 + RADIUS)` (clamped to `0..width`),
                    // then reflect out-of-bounds taps cleanly against the updated row.
                    let in_start = hx0.saturating_sub(RADIUS);
                    let in_end = (hx1 + RADIUS).min(geom.width);
                    let dst_in_off =
                        (in_start as isize - (hx0 as isize - RADIUS as isize)) as usize;
                    dst_apron[dst_in_off..dst_in_off + (in_end - in_start)]
                        .copy_from_slice(&comm_row[RADIUS + in_start..RADIUS + in_end]);
                    // Overwrite modified patch columns `[mx0..mx1)` (which lie strictly inside `in_start..in_end`).
                    let p_dst_off = (mx0 as isize - (hx0 as isize - RADIUS as isize)) as usize;
                    dst_apron[p_dst_off..p_dst_off + mw].copy_from_slice(patch_row);

                    // Left reflection taps (only when `hx0 < RADIUS`).
                    if hx0 < RADIUS {
                        let left_oob = RADIUS - hx0;
                        for (k, slot) in dst_apron.iter_mut().enumerate().take(left_oob) {
                            let ix = hx0 as isize - RADIUS as isize + k as isize;
                            let rx = reflect_101(ix, geom.width);
                            *slot = if rx >= mx0 && rx < mx1 {
                                patch_row[rx - mx0]
                            } else {
                                comm_row[RADIUS + rx]
                            };
                        }
                    }
                    // Right reflection taps (only when `hx1 + RADIUS > width`).
                    if hx1 + RADIUS > geom.width {
                        let right_start_idx =
                            (geom.width as isize - (hx0 as isize - RADIUS as isize)) as usize;
                        let right_end_idx = span_w + 2 * RADIUS;
                        for (k, slot) in dst_apron
                            .iter_mut()
                            .enumerate()
                            .take(right_end_idx)
                            .skip(right_start_idx)
                        {
                            let ix = hx0 as isize - RADIUS as isize + k as isize;
                            let rx = reflect_101(ix, geom.width);
                            *slot = if rx >= mx0 && rx < mx1 {
                                patch_row[rx - mx0]
                            } else {
                                comm_row[RADIUS + rx]
                            };
                        }
                    }
                    // Zero-fill SIMD tail padding.
                    for v in &mut dst_apron[span_w + 2 * RADIUS..pix_stride] {
                        *v = 0.0;
                    }
                }
                let mh = my1 - my0;
                math.horizontal_dist_1m_rows(
                    &st.staged_pix[c][..mh * pix_stride],
                    pix_stride,
                    OFFSETS[c],
                    &mut st.staged_hm1[c][..mh * hm1_stride],
                    hm1_stride,
                    mh,
                    hm1_stride,
                );

                // Evaluate vertical moments over affected rows `hy0..hy1`, columns `hx0..hx1`
                // in a single batched SIMD dispatch.
                let ref_parts = if s < 2 {
                    self.view.y_scales[s].raw_halo_parts()
                } else {
                    self.view.subs[s - 2].raw_halo_parts(c)
                };
                let args = HaloSliceArgs {
                    ref_pixels: ref_parts.pixels,
                    ref_pixel_stride: ref_parts.pixel_stride,
                    ref_mean_a: ref_parts.mean_a,
                    ref_sa: ref_parts.sa,
                    ref_padded: ref_parts.padded,
                    ref_x_off: ref_parts.x_off,
                    ref_y_off: ref_parts.y_off,
                    ref_parent_h: ref_parts.parent_h,
                    comm_pixels: &scale_comm.pixels[c],
                    comm_pixel_stride: scale_comm.pixel_stride,
                    comm_hm1: &scale_comm.hm1[c],
                    comm_padded: scale_comm.padded,
                    staged_pixels: &st.staged_pix[c],
                    staged_pix_stride: pix_stride,
                    staged_hm1: &st.staged_hm1[c],
                    staged_hm1_stride: hm1_stride,
                    my0,
                    my1,
                    hx0,
                    hx1,
                    hy0,
                    hy1,
                    full_width: geom.width,
                    full_height: geom.height,
                    channel: c,
                };
                math.vertical_and_terms_warm_halo(&args, &mut new_acc.groups[s][c]);
            }
        }

        // 6. Update full-frame f64 running totals (direct replace for full-scale halos,
        //    delta update otherwise, clamping non-negative terms against -0 cancellation).
        let mut cand_acc = self.acc;
        for s in 0..4 {
            let geom = g[s];
            let st = &self.scratch.staged[s];
            let full_moment =
                st.hx0 == 0 && st.hx1 == geom.width && st.hy0 == 0 && st.hy1 == geom.height;
            let full_haar = s < 2
                && mx[s + 1].start == 0
                && mx[s + 1].end == g[s + 1].width
                && my[s + 1].start == 0
                && my[s + 1].end == g[s + 1].height;
            for c in 0..3 {
                let dst_g = &mut cand_acc.groups[s][c];
                let old_g = &old_acc.groups[s][c];
                let new_g = &new_acc.groups[s][c];
                if full_moment {
                    dst_g.mom_acc = new_g.mom_acc;
                } else {
                    for k in 0..19 {
                        dst_g.mom_acc[k] =
                            (dst_g.mom_acc[k] - old_g.mom_acc[k] + new_g.mom_acc[k]).max(0.0);
                    }
                }
                if full_haar {
                    dst_g.haar_acc = new_g.haar_acc;
                } else {
                    for k in 0..6 {
                        dst_g.haar_acc[k] =
                            (dst_g.haar_acc[k] - old_g.haar_acc[k] + new_g.haar_acc[k]).max(0.0);
                    }
                }
            }
        }
        if x0 == 0 && x1 == g[0].width && y0 == 0 && y1 == g[0].height {
            cand_acc.dst_xyb_sum = new_acc.dst_xyb_sum;
        } else {
            for c in 0..3 {
                cand_acc.dst_xyb_sum[c] =
                    cand_acc.dst_xyb_sum[c] - old_acc.dst_xyb_sum[c] + new_acc.dst_xyb_sum[c];
            }
        }

        self.finalize_acc(cand_acc)
    }

    fn compute_old_halo<K: Moments2Kernels>(
        &mut self,
        math: K,
        mx: &[Range<usize>; 4],
        my: &[Range<usize>; 4],
    ) -> StripAcc {
        let g = self.view.geometry;
        let mut old_acc = StripAcc::default();

        // Scale-0 old dst_xyb_sum over patch rect (skip if full frame).
        let (x0, x1) = (mx[0].start, mx[0].end);
        if !(x0 == 0 && x1 == g[0].width && my[0].start == 0 && my[0].end == g[0].height) {
            for y in my[0].clone() {
                for (c, sum) in old_acc.dst_xyb_sum.iter_mut().enumerate() {
                    *sum += math
                        .sum_plane_row(&self.scales[0].pixel_row(c, y)[RADIUS + x0..RADIUS + x1]);
                }
            }
        }

        // Old Haar chroma contributions at scales 0 and 1 (skip if full child scale).
        for s in 0..2 {
            let parent_w = g[s].width;
            let parent_h = g[s].height;
            let cx0 = mx[s + 1].start;
            let cx1 = mx[s + 1].end;
            let cy0 = my[s + 1].start;
            let cy1 = my[s + 1].end;
            if cx0 == 0 && cx1 == g[s + 1].width && cy0 == 0 && cy1 == g[s + 1].height {
                continue;
            }
            let cw = cx1 - cx0;
            let px0 = 2 * cx0;
            let px1 = (2 * cx1).min(parent_w);
            if self.scratch.haar_dummy_out.len() < cw {
                self.scratch.haar_dummy_out.resize(cw, 0.0);
            }
            let haar = &self.view.haar[s];
            for cy in cy0..cy1 {
                let py_top = 2 * cy;
                let py_bot = (2 * cy + 1).min(parent_h - 1);
                let h_off = cy * haar.stride + cx0;
                for (hc, c) in [(0usize, 0usize), (1usize, 2usize)] {
                    let top = &self.scales[s].pixel_row(c, py_top)[RADIUS + px0..RADIUS + px1];
                    let bot = &self.scales[s].pixel_row(c, py_bot)[RADIUS + px0..RADIUS + px1];
                    math.downsample_haar_warm_row::<false>(
                        &haar.ha[hc][h_off..h_off + cw],
                        &haar.va[hc][h_off..h_off + cw],
                        &haar.da[hc][h_off..h_off + cw],
                        &haar.ymask[h_off..h_off + cw],
                        top,
                        bot,
                        &mut self.scratch.haar_dummy_out[..cw],
                        &mut old_acc.groups[s][c],
                        &mut [],
                        0.0,
                    );
                }
            }
        }

        // Old moment contributions over affected halos at all 4 scales (skip full-scale halos).
        for (s, &geom) in g.iter().enumerate() {
            let st = &self.scratch.staged[s];
            let (hx0, hx1, hy0, hy1) = (st.hx0, st.hx1, st.hy0, st.hy1);
            if hx0 == 0 && hx1 == geom.width && hy0 == 0 && hy1 == geom.height {
                continue;
            }
            let scale_comm = &self.scales[s];
            for &c in moment_channels(s) {
                let ref_parts = if s < 2 {
                    self.view.y_scales[s].raw_halo_parts()
                } else {
                    self.view.subs[s - 2].raw_halo_parts(c)
                };
                let args = HaloSliceArgs {
                    ref_pixels: ref_parts.pixels,
                    ref_pixel_stride: ref_parts.pixel_stride,
                    ref_mean_a: ref_parts.mean_a,
                    ref_sa: ref_parts.sa,
                    ref_padded: ref_parts.padded,
                    ref_x_off: ref_parts.x_off,
                    ref_y_off: ref_parts.y_off,
                    ref_parent_h: ref_parts.parent_h,
                    comm_pixels: &scale_comm.pixels[c],
                    comm_pixel_stride: scale_comm.pixel_stride,
                    comm_hm1: &scale_comm.hm1[c],
                    comm_padded: scale_comm.padded,
                    staged_pixels: &[],
                    staged_pix_stride: 0,
                    staged_hm1: &[],
                    staged_hm1_stride: 0,
                    my0: 0,
                    my1: 0,
                    hx0,
                    hx1,
                    hy0,
                    hy1,
                    full_width: geom.width,
                    full_height: geom.height,
                    channel: c,
                };
                math.vertical_and_terms_warm_halo(&args, &mut old_acc.groups[s][c]);
            }
        }

        old_acc
    }

    fn apply_staged_scales(
        geometry: &[Geometry; 4],
        scales: &mut [CandidateScale; 4],
        staged: &[StagedScale; 4],
    ) {
        for (s, &geom) in geometry.iter().enumerate() {
            let st = &staged[s];
            let (mx0, mx1, my0, my1) = (st.mx0, st.mx1, st.my0, st.my1);
            let (hx0, hx1) = (st.hx0, st.hx1);
            let mw = mx1 - mx0;
            let span_w = hx1 - hx0;
            let hm1_stride = st.hm1_stride;
            let need_mirror =
                mx0 <= RADIUS || mx1 + 2 * RADIUS >= geom.width || geom.width <= 2 * RADIUS + 1;
            let scale_comm = &mut scales[s];

            for c in 0..3 {
                let is_moment = s >= 2 || c == 1;
                for y in my0..my1 {
                    let dy = y - my0;
                    let dst_row = scale_comm.pixel_row_mut(c, y);
                    dst_row[RADIUS + mx0..RADIUS + mx1]
                        .copy_from_slice(&st.patch_pix[c][dy * mw..(dy + 1) * mw]);
                    if is_moment && need_mirror {
                        mirror_plane(dst_row, geom.width);
                    }
                }
                if is_moment {
                    for y in my0..my1 {
                        let dy = y - my0;
                        let dst_hm1 = scale_comm.hm1_row_mut(c, y);
                        dst_hm1[hx0..hx1].copy_from_slice(
                            &st.staged_hm1[c][dy * hm1_stride..dy * hm1_stride + span_w],
                        );
                    }
                }
            }
        }
    }

    fn commit_eval_state(&mut self, eval: &StagedEval) {
        self.acc = eval.acc;
        self.current_features = eval.features;
        self.current_mean_offset = eval.mean_offset;
        self.current_raw = eval.raw;
        self.current_score = eval.score;
        self.current_identical = eval.all_zero;
        self.generation = self.generation.wrapping_add(1);
    }

    /// Commit the exact patch most recently evaluated by [`Self::stage_patch`].
    /// Performs O(patch + halo_rows) slice copies with zero recomputation, and
    /// invalidates any previously saved best candidate.
    pub(crate) fn commit_staged(&mut self, eval: &StagedEval) {
        Self::apply_staged_scales(&self.view.geometry, &mut self.scales, &self.scratch.staged);
        self.commit_eval_state(eval);
        self.saved_eval = None;
    }

    /// Commit the candidate previously saved via [`Self::keep_last_staged_as_best`].
    /// Returns `false` (leaving committed state untouched) when no candidate is saved.
    pub(crate) fn commit_saved(&mut self) -> bool {
        let Some(eval) = self.saved_eval.take() else {
            return false;
        };
        Self::apply_staged_scales(&self.view.geometry, &mut self.scales, &self.scratch.saved);
        self.commit_eval_state(&eval);
        true
    }
}
