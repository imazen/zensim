//! Native [`zenpsy_api`] (`0.1.3`) adapter for Pure safe-Rust [`ZensimC`], supporting:
//! - [`Metric`] + [`PrepareReference`] + [`WarmReference`]
//! - Native orientation-coherent masked 1:1 [`MapView`] (`zensimc.diffmap`, `mean == score`)
//! - Strict zero-halo `16×16` [`PreparePatchSession`] + [`PatchSession`] + [`StagedPatchSession`]
//! - Immutable pinned presets via [`ZensimCPreset`] (`quality-1`, `rdo-1`, `map-rdo-1`).

use alloc::sync::Arc;

use api::helpers::validate_map_request;
use api::zenpixels::PixelRect;
use zenpsy_api as api;
use zenpsy_api::how_far::Pulse;
use zenpsy_api::whereat::At;
use zenpsy_api::{
    ErrorKind, EvalOpts, Evaluation, EvaluationRef, FrameSpec, FrameView, InputFormatPreference,
    MapRequest, MapView, MemoryAmount, MemoryFootprint, Metric, MetricError, MetricId,
    MetricResult, OperationKind, OutputDelivery, PatchSession, PreparePatchSession,
    PrepareReference, ReferenceMemory, ResourcePlan, ResourceQuery, Score, ScoreSpec,
    StageDecision, StagedPatchSession, WarmReference, implementation,
};

use crate::c::block_simd::PreparedBlock16;
use crate::c::error::ZensimCError;
use crate::c::frame_view::{
    MAP_KEY, METRIC_FAMILY, MIN_SIZE, NativeDomain, SCORE_SPECS, ZERO_AIC_SCORE_SPECS,
    classify_frame_format, classify_frame_spec, err, err_msg, map_specs_for,
    validate_active_f32_finite, with_native_input,
};
use crate::c::metric::{ZensimC, ZensimCEval};
use crate::c::model::{ZensimCModel, ZensimCScaleKind};
use crate::c::patch16::{Patch16Acc, StagedBlockUpdate, ZensimCPatch16Session};
use crate::c::prepared::ZensimCPreparedRef;
use crate::c::pyramid::extract_clean_core_v26_with_opt_map_in_color_space;
use crate::c::spatial_map::ZensimCMapWeights;

fn effective_scaling_threads(max_threads: usize) -> u16 {
    #[cfg(feature = "threads")]
    {
        let pool = rayon::current_num_threads().max(1);
        let eff = if max_threads == 0 {
            pool
        } else {
            max_threads.min(pool)
        };
        eff.clamp(1, u16::MAX as usize) as u16
    }
    #[cfg(not(feature = "threads"))]
    {
        let _ = max_threads;
        1
    }
}

fn prep_memory_bounds(w: u32, h: u32, is_bin4: bool) -> (u64, u64, u64) {
    let w64 = u64::from(w);
    let h64 = u64::from(h);
    let nb = w64.div_ceil(16).saturating_mul(h64.div_ceil(16));
    let m2 = w64.div_ceil(4).saturating_mul(h64.div_ceil(4));
    let m3 = w64.div_ceil(8).saturating_mul(h64.div_ceil(8));
    let m4 = w64.div_ceil(16).saturating_mul(h64.div_ceil(16));
    let blk_bytes = nb.saturating_mul(core::mem::size_of::<PreparedBlock16>() as u64);
    let l2_planes = if is_bin4 { 7 } else { 4 };
    let plane_bytes = m2
        .saturating_mul(l2_planes)
        .saturating_add(m3.saturating_mul(6))
        .saturating_add(m4.saturating_mul(6))
        .saturating_mul(4);
    let mad_cache = w64
        .div_ceil(8)
        .saturating_mul(h64.div_ceil(8))
        .saturating_mul(4)
        .saturating_add(
            w64.div_ceil(2)
                .div_ceil(4)
                .saturating_mul(h64.div_ceil(2).div_ceil(4))
                .saturating_mul(12),
        )
        .saturating_add(
            w64.div_ceil(4)
                .div_ceil(4)
                .saturating_mul(h64.div_ceil(4).div_ceil(4))
                .saturating_mul(12),
        );
    let ret_lo = blk_bytes.saturating_add(plane_bytes);
    let ret_hi = ret_lo.saturating_add(mad_cache).saturating_add(16_384);
    let temp = m2
        .saturating_mul(if is_bin4 { 16 } else { 8 })
        .saturating_add(w64.saturating_mul(16).saturating_mul(20))
        .saturating_add(65_536);
    (ret_lo, ret_hi, ret_hi.saturating_add(temp))
}

fn session_memory_bounds(w: u32, h: u32) -> (u64, u64, u64) {
    let w64 = u64::from(w);
    let h64 = u64::from(h);
    let nb = w64.div_ceil(16).saturating_mul(h64.div_ceil(16));
    let cand_bytes = nb.saturating_mul(3 * 256 * 4);
    let acc_sz = core::mem::size_of::<Patch16Acc>() as u64;
    let acc_bytes = nb.saturating_mul(acc_sz);
    let tree_bytes = nb.div_ceil(14).saturating_add(8).saturating_mul(acc_sz);
    let ret_lo = cand_bytes
        .saturating_add(acc_bytes)
        .saturating_add(tree_bytes);
    let ret_hi = ret_lo.saturating_add(16_384);
    let scratch = w64
        .saturating_mul(16)
        .saturating_mul(36)
        .saturating_add(65_536);
    (ret_lo, ret_hi, ret_hi.saturating_add(scratch))
}

fn eval_scratch_bounds(
    w: u32,
    h: u32,
    is_cold: bool,
    skip_coarse: bool,
    is_bin4: bool,
    want_map: bool,
    delivery: OutputDelivery,
    threads: u16,
) -> (u64, u64) {
    let w64 = u64::from(w);
    let h64 = u64::from(h);
    let t = u64::from(threads).max(1);
    let nby = h64.div_ceil(16);
    let m2 = w64.div_ceil(4).saturating_mul(h64.div_ceil(4));
    let per_thread_stripe = w64.saturating_mul(16).saturating_mul(36);
    let (l2_bytes, coarse_bytes, bin4_width_bytes) = if skip_coarse {
        (0u64, 0u64, 0u64)
    } else {
        let l2_factor: u64 = if is_cold {
            if is_bin4 { 108 } else { 84 }
        } else if is_bin4 {
            56
        } else {
            44
        };
        let coarse_factor: u64 = if is_cold { 28 } else { 18 };
        // `Bin4Deriv4` / `Bin4Grad4` retains width-proportional rolling rings (`64 * w` per image) plus
        // in-flight `Bin4StripeRows` (`64 * w` per image per buffered stripe: 1 on 1T streaming,
        // up to `min(nby, 8)` in batched MT mode). On ultra-wide short frames (e.g. 8192x64)
        // this O(w) term dominates over O(m2).
        let bin4_w = if is_bin4 {
            let n_imgs = if is_cold { 2u64 } else { 1u64 };
            let in_flight = if t <= 1 { 1u64 } else { nby.min(8) };
            let rings = w64.saturating_mul(64).saturating_mul(n_imgs);
            let stripes = w64
                .saturating_mul(64)
                .saturating_mul(n_imgs)
                .saturating_mul(in_flight);
            rings.saturating_add(stripes)
        } else {
            0u64
        };
        (
            m2.saturating_mul(l2_factor),
            m2.saturating_mul(coarse_factor),
            bin4_w,
        )
    };
    let map_pix = w64.saturating_mul(h64).saturating_mul(4);
    let map_scratch = if want_map {
        let copies = if delivery == OutputDelivery::Owned {
            1
        } else {
            2
        };
        let batch_rows = h64.min(if t <= 1 { 16 } else { 128 });
        let batch_map = w64.saturating_mul(batch_rows).saturating_mul(4);
        map_pix
            .saturating_mul(copies)
            .saturating_add(batch_map)
            .saturating_add(m2.saturating_mul(12))
    } else {
        0
    };
    let lo = per_thread_stripe
        .saturating_add(l2_bytes / 2)
        .saturating_add(coarse_bytes / 2)
        .saturating_add(bin4_width_bytes / 2)
        .saturating_add(if want_map { map_pix } else { 0 });
    let hi = per_thread_stripe
        .saturating_mul(t)
        .saturating_add(l2_bytes)
        .saturating_add(coarse_bytes)
        .saturating_add(bin4_width_bytes)
        .saturating_add(map_scratch)
        .saturating_add(262_144);
    (lo, hi.max(lo))
}

fn map_zensimc_err(e: whereat::At<ZensimCError>) -> At<MetricError> {
    match e.error() {
        ZensimCError::Stopped(reason) => {
            api::whereat::at(MetricError::stopped(*reason).with_metric(METRIC_FAMILY))
        }
        ZensimCError::NonFiniteInput | ZensimCError::InvalidInput(_) => api::whereat::at(
            MetricError::new(ErrorKind::InvalidInput)
                .with_metric(METRIC_FAMILY)
                .with_message(e.to_string()),
        ),
        ZensimCError::DimensionMismatch { .. } => api::whereat::at(
            MetricError::new(ErrorKind::DimensionMismatch)
                .with_metric(METRIC_FAMILY)
                .with_message(e.to_string()),
        ),
        ZensimCError::InvalidConfig(_) => api::whereat::at(
            MetricError::new(ErrorKind::InvalidConfig)
                .with_metric(METRIC_FAMILY)
                .with_message(e.to_string()),
        ),
        ZensimCError::AllocationFailed(_) => api::whereat::at(
            MetricError::new(ErrorKind::Resource)
                .with_metric(METRIC_FAMILY)
                .with_message(e.to_string()),
        ),
    }
}

fn score_specs_for(scale: ZensimCScaleKind) -> &'static [ScoreSpec] {
    match scale {
        ZensimCScaleKind::Jnd => &*SCORE_SPECS,
        ZensimCScaleKind::ZeroAic => &*ZERO_AIC_SCORE_SPECS,
    }
}

fn want_map_from_opts(opts: EvalOpts<'_>) -> MetricResult<bool> {
    validate_map_request(opts, [MAP_KEY])?;
    let want = !opts.map_request().is_none();
    if opts.skip_scores() && !want {
        return Err(err_msg(
            ErrorKind::InvalidConfig,
            "skip_scores requires a map request",
        ));
    }
    Ok(want)
}

fn validate_query_map_request(req: MapRequest<'_>) -> MetricResult<bool> {
    let want_map = !req.is_none();
    if want_map {
        let fake_opts = match req {
            MapRequest::None => EvalOpts::new(),
            MapRequest::Native => EvalOpts::new().with_native_map(),
            MapRequest::Named(k) => EvalOpts::new().with_map(k),
            MapRequest::NamedSet(ks) => EvalOpts::new().with_maps(ks),
            _ => return Err(err(ErrorKind::InvalidConfig)),
        };
        validate_map_request(fake_opts, [MAP_KEY])?;
    }
    Ok(want_map)
}

impl Evaluation for ZensimCEval {
    fn scores(&self) -> impl Iterator<Item = Score<'_>> {
        let specs = score_specs_for(self.scale_kind);
        self.score.map(|v| Score::new(&specs[0], v)).into_iter()
    }

    fn maps(&self) -> impl Iterator<Item = MapView<'_>> {
        let specs = map_specs_for(self.scale_kind, self.map_is_pd);
        (!self.map.is_empty())
            .then(|| {
                MapView::from_f32(&specs[0], &self.map, self.size.0, self.size.1)
                    .expect("zensimc map geometry")
            })
            .into_iter()
    }
}

struct BorrowedZensimCEval<'a> {
    score: Option<f64>,
    scale_kind: ZensimCScaleKind,
    map_is_pd: bool,
    map: Option<&'a [f32]>,
    size: (u32, u32),
}

impl Evaluation for BorrowedZensimCEval<'_> {
    fn scores(&self) -> impl Iterator<Item = Score<'_>> {
        let specs = score_specs_for(self.scale_kind);
        self.score.map(|v| Score::new(&specs[0], v)).into_iter()
    }

    fn maps(&self) -> impl Iterator<Item = MapView<'_>> {
        let specs = map_specs_for(self.scale_kind, self.map_is_pd);
        self.map
            .filter(|m| !m.is_empty())
            .map(|m| {
                MapView::from_f32(&specs[0], m, self.size.0, self.size.1)
                    .expect("zensimc map geometry")
            })
            .into_iter()
    }
}

impl ZensimC {
    fn check_config(&self) -> MetricResult<()> {
        if self.color_space != self.model.color_space_internal() {
            return Err(err_msg(
                ErrorKind::InvalidConfig,
                "metric color_space does not match active ZensimCModel",
            ));
        }
        if let Some(ref pm) = self.patch_model
            && (pm.color_space_internal() != self.color_space
                || pm.scale_kind() != self.model.scale_kind())
        {
            return Err(err_msg(
                ErrorKind::InvalidConfig,
                "paired Patch16 model color_space/scale_kind mismatch",
            ));
        }
        Ok(())
    }
}

impl Metric for ZensimC {
    type Output = ZensimCEval;

    fn id(&self) -> MetricId {
        let variant = self.preset_variant.unwrap_or_else(|| {
            if self.model.is_patch16() {
                "custom-rdo"
            } else {
                "custom"
            }
        });
        let vid = self.model.version_id();
        let mut id = MetricId::new(METRIC_FAMILY, implementation!(1))
            .with_variant(variant)
            .with_config("engine_version", vid.engine_version())
            .with_config("weight_id", self.weight_id());
        if let Some(subset) = vid.subset_id() {
            id = id.with_config("feature_subset", subset);
        }
        id = id.with_config("model_head", vid.model_head_id());
        id = id.with_config("color_space", self.color_space.slug());
        let mw = self.effective_map_weights();
        if self.map_weights.is_some() {
            id = id.with_config("map.weights", format!("{:016x}", mw.content_fingerprint()));
        } else if (mw.peak_gamma() - 1.0).abs() > 1e-6 {
            id = id.with_config("map.peak_gamma", f64::from(mw.peak_gamma()));
        }
        id = id.with_config(
            "map.scale",
            if self.effective_map_is_pd() {
                "perceptual_distance"
            } else {
                "linear_energy"
            },
        );
        if let Some(pvid) = self.patch_version_id() {
            if let Some(psub) = pvid.subset_id() {
                id = id.with_config("patch_feature_subset", psub);
            }
            id = id.with_config("patch_model_head", pvid.model_head_id());
        }
        id
    }

    fn score_specs(&self) -> &[ScoreSpec] {
        score_specs_for(self.model.scale_kind())
    }

    fn map_specs(&self) -> &[ScoreSpec] {
        map_specs_for(self.model.scale_kind(), self.effective_map_is_pd())
    }

    fn primary_map_key(&self) -> Option<&str> {
        Some(MAP_KEY)
    }

    fn min_size(&self) -> Option<(u32, u32)> {
        Some(MIN_SIZE)
    }

    fn preferred_input_format(&self) -> InputFormatPreference {
        InputFormatPreference::SrgbU8Packed
    }

    fn plan_resources(&self, query: &ResourceQuery<'_>) -> MetricResult<ResourcePlan> {
        self.check_config()?;
        let rspec = query.reference();
        let cspec = query.effective_candidate();
        let _ = classify_frame_spec(rspec)?;
        let _ = classify_frame_spec(cspec)?;
        if rspec.size() != cspec.size() {
            return Err(err(ErrorKind::DimensionMismatch));
        }
        let want_map = validate_query_map_request(query.map_request())?;
        let threads = effective_scaling_threads(self.max_threads);
        let (scratch_lo, scratch_hi) = eval_scratch_bounds(
            rspec.width(),
            rspec.height(),
            true,
            false,
            self.model.l2_kernel_internal().uses_bin4(),
            want_map,
            query.delivery(),
            threads,
        );
        let out_b = if want_map && query.delivery() == OutputDelivery::Owned {
            u64::from(rspec.width())
                .saturating_mul(u64::from(rspec.height()))
                .saturating_mul(4)
        } else {
            0
        };
        Ok(ResourcePlan::modeled(OperationKind::Evaluate)
            .with_prepare_peak(MemoryFootprint::ZERO)
            .with_retained(MemoryFootprint::ZERO)
            .with_eval_scratch(MemoryFootprint::host_only(MemoryAmount::bounded(
                scratch_lo, scratch_hi,
            )))
            .with_output(MemoryFootprint::host_only(MemoryAmount::exact(out_b)))
            .with_concurrency(query.concurrency().get().min(u32::MAX as usize) as u32)
            .with_max_scaling_threads(threads))
    }

    fn evaluate(
        &mut self,
        reference: &FrameView<'_>,
        candidate: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Output> {
        self.check_config()?;
        opts.checkpoint()?;
        let want_map = want_map_from_opts(opts)?;
        let rspec = FrameSpec::from_frame(reference);
        let cspec = FrameSpec::from_frame(candidate);
        let r_dom = classify_frame_spec(&rspec)?;
        let c_dom = classify_frame_spec(&cspec)?;
        if rspec.size() != cspec.size() {
            return Err(err(ErrorKind::DimensionMismatch));
        }
        validate_active_f32_finite(reference, r_dom)?;
        validate_active_f32_finite(candidate, c_dom)?;

        let mw = self.effective_map_weights();
        let pulse: Option<&dyn Pulse> = Some(opts.pulse());
        let (_, _, sc, map) = with_native_input(reference, r_dom, |rinp| {
            with_native_input(candidate, c_dom, |cinp| {
                extract_clean_core_v26_with_opt_map_in_color_space(
                    rinp,
                    cinp,
                    self.color_space,
                    &self.model,
                    want_map.then_some(mw),
                    self.max_threads,
                    pulse,
                )
                .map_err(map_zensimc_err)
            })
        })???;
        let score = (!opts.skip_scores()).then_some(sc);

        if let Some(s) = score
            && !s.is_finite()
        {
            return Err(err_msg(ErrorKind::InvalidInput, "non-finite metric score"));
        }

        Ok(ZensimCEval {
            score,
            scale_kind: self.model.scale_kind(),
            map_is_pd: self.effective_map_is_pd(),
            map,
            size: rspec.size(),
        })
    }
}

/// Prepared warm reference for [`ZensimC`] implementing [`WarmReference`] and
/// (when a `Patch16` model is active or paired) [`PreparePatchSession`].
pub struct ZensimCPrepared {
    model: Arc<ZensimCModel>,
    patch_model: Option<Arc<ZensimCModel>>,
    map_weights: ZensimCMapWeights,
    map_is_pd: bool,
    max_threads: usize,
    size: (u32, u32),
    prep: ZensimCPreparedRef,
    map_buf: Vec<f32>,
}

impl core::fmt::Debug for ZensimCPrepared {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("ZensimCPrepared")
            .field("size", &self.size)
            .field("retained_bytes", &self.retained_bytes())
            .finish()
    }
}

impl ZensimCPrepared {
    /// Retained heap memory in bytes (reference cache + any retained borrowed-delivery map buffer).
    #[must_use]
    pub fn retained_bytes(&self) -> usize {
        self.prep.retained_bytes() + self.map_buf.capacity() * 4
    }
}

impl PrepareReference for ZensimC {
    type Prepared = ZensimCPrepared;

    fn reference_memory(&self, width: u32, height: u32) -> Option<ReferenceMemory> {
        let is_bin4 = self.model.l2_kernel_internal().uses_bin4();
        let (_ret_lo, ret_hi, peak) = prep_memory_bounds(width, height, is_bin4);
        Some(ReferenceMemory::new(
            ret_hi,
            Some(peak.saturating_sub(ret_hi)),
        ))
    }

    fn plan_prepare(&self, query: &ResourceQuery<'_>) -> MetricResult<ResourcePlan> {
        self.check_config()?;
        let rspec = query.reference();
        let _ = classify_frame_spec(rspec)?;
        let is_bin4 = self.model.l2_kernel_internal().uses_bin4();
        let (ret_lo, ret_hi, peak) = prep_memory_bounds(rspec.width(), rspec.height(), is_bin4);
        Ok(ResourcePlan::modeled(OperationKind::PrepareReference)
            .with_prepare_peak(MemoryFootprint::host_only(MemoryAmount::bounded(
                ret_lo, peak,
            )))
            .with_retained(MemoryFootprint::host_only(MemoryAmount::bounded(
                ret_lo, ret_hi,
            )))
            .with_eval_scratch(MemoryFootprint::ZERO)
            .with_output(MemoryFootprint::ZERO)
            .with_concurrency(query.concurrency().get().min(u32::MAX as usize) as u32)
            .with_max_scaling_threads(1))
    }

    fn warm_reference(
        &self,
        reference: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Prepared> {
        self.check_config()?;
        opts.checkpoint()?;
        let rspec = FrameSpec::from_frame(reference);
        let r_dom = classify_frame_spec(&rspec)?;
        validate_active_f32_finite(reference, r_dom)?;
        let pulse: Option<&dyn Pulse> = Some(opts.pulse());
        let plan = self.model.exec_plan();
        let (swd0, swd1, p8) = if let Some(ref pm) = self.patch_model {
            let pp = pm.exec_plan();
            (
                plan.swd_l0 || pp.swd_l0,
                plan.swd_l1 || pp.swd_l1,
                plan.p8_tex || pp.p8_tex,
            )
        } else {
            (plan.swd_l0, plan.swd_l1, plan.p8_tex)
        };
        let need_mad_l0_theta = (!self.model.is_patch16() && (plan.mad_mask & (1 << 0)) != 0)
            || (self.model.is_patch16()
                && (self.model.mad_zh_mask() & crate::c::v26_mad::MAD_ZH_HI_L0) != 0);
        let need_mad_lo_stats =
            !self.model.is_patch16() && (plan.mad_mask & ((1 << 4) | (1 << 5))) != 0;
        let prep = with_native_input(reference, r_dom, |rinp| {
            ZensimCPreparedRef::try_new_in_color_space_with_kernel_and_flags(
                rinp,
                self.color_space,
                self.model.l2_kernel_internal(),
                swd0,
                swd1,
                p8,
                need_mad_l0_theta,
                need_mad_lo_stats,
                pulse,
            )
            .map_err(map_zensimc_err)
        })??;
        Ok(ZensimCPrepared {
            model: Arc::clone(&self.model),
            patch_model: self.patch_model.clone(),
            map_weights: self.effective_map_weights(),
            map_is_pd: self.effective_map_is_pd(),
            max_threads: self.max_threads,
            size: rspec.size(),
            prep,
            map_buf: Vec::new(),
        })
    }
}

impl WarmReference for ZensimCPrepared {
    type Output = ZensimCEval;

    fn score_specs(&self) -> &[ScoreSpec] {
        score_specs_for(self.model.scale_kind())
    }

    fn map_specs(&self) -> &[ScoreSpec] {
        map_specs_for(self.model.scale_kind(), self.map_is_pd)
    }

    fn is_deterministic(&self) -> bool {
        true
    }

    fn release_scratch(&mut self) {
        self.map_buf.clear();
        self.map_buf.shrink_to_fit();
    }

    fn plan_eval(&self, query: &ResourceQuery<'_>) -> MetricResult<ResourcePlan> {
        let cspec = query.effective_candidate();
        let _ = classify_frame_spec(cspec)?;
        if cspec.size() != self.size {
            return Err(err(ErrorKind::DimensionMismatch));
        }
        let want_map = validate_query_map_request(query.map_request())?;
        let threads = effective_scaling_threads(self.max_threads);
        let skip_coarse = self.model.is_patch16() && !(want_map && self.map_weights.uses_coarse());
        let (scratch_lo, scratch_hi) = eval_scratch_bounds(
            self.size.0,
            self.size.1,
            false,
            skip_coarse,
            self.model.l2_kernel_internal().uses_bin4(),
            want_map,
            query.delivery(),
            threads,
        );
        let out_b = if want_map && query.delivery() == OutputDelivery::Owned {
            u64::from(self.size.0)
                .saturating_mul(u64::from(self.size.1))
                .saturating_mul(4)
        } else {
            0
        };
        Ok(ResourcePlan::modeled(OperationKind::WarmEvaluate)
            .with_retained(MemoryFootprint::ZERO)
            .with_eval_scratch(MemoryFootprint::host_only(MemoryAmount::bounded(
                scratch_lo, scratch_hi,
            )))
            .with_output(MemoryFootprint::host_only(MemoryAmount::exact(out_b)))
            .with_concurrency(query.concurrency().get().min(u32::MAX as usize) as u32)
            .with_max_scaling_threads(threads))
    }

    fn evaluate(
        &mut self,
        candidate: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Output> {
        opts.checkpoint()?;
        let want_map = want_map_from_opts(opts)?;
        let cspec = FrameSpec::from_frame(candidate);
        let c_dom = classify_frame_spec(&cspec)?;
        if cspec.size() != self.size {
            return Err(err(ErrorKind::DimensionMismatch));
        }
        validate_active_f32_finite(candidate, c_dom)?;

        let pulse: Option<&dyn Pulse> = Some(opts.pulse());
        let mw = want_map.then_some(self.map_weights);
        let (_, score, map) = with_native_input(candidate, c_dom, |cinp| {
            self.prep
                .evaluate_v26_with_opt_map_internal(cinp, &self.model, mw, self.max_threads, pulse)
                .map_err(map_zensimc_err)
        })??;

        if !score.is_finite() {
            return Err(err_msg(ErrorKind::InvalidInput, "non-finite metric score"));
        }

        Ok(ZensimCEval {
            score: (!opts.skip_scores()).then_some(score),
            scale_kind: self.model.scale_kind(),
            map_is_pd: self.map_is_pd,
            map,
            size: self.size,
        })
    }

    fn with_evaluation(
        &mut self,
        candidate: &FrameView<'_>,
        opts: EvalOpts<'_>,
        consumer: &mut dyn FnMut(&EvaluationRef<'_>) -> MetricResult<()>,
    ) -> MetricResult<()> {
        let ev = self.evaluate(candidate, opts)?;
        let map_opt = if ev.map.is_empty() {
            None
        } else {
            self.map_buf = ev.map;
            Some(self.map_buf.as_slice())
        };
        let borrowed = BorrowedZensimCEval {
            score: ev.score,
            scale_kind: ev.scale_kind,
            map_is_pd: ev.map_is_pd,
            map: map_opt,
            size: self.size,
        };
        consumer(&EvaluationRef::new(&borrowed))
    }
}

/// Active zero-halo `16×16` [`PatchSession`] + [`StagedPatchSession`] backed by
/// [`ZensimCPatch16Session`].
pub struct ZensimCPatchSession<'a> {
    _parent: &'a ZensimCPrepared,
    patch_model: Arc<ZensimCModel>,
    size: (u32, u32),
    inner: ZensimCPatch16Session,
}

impl ZensimCPatchSession<'_> {
    fn score_acc(&self, acc: &Patch16Acc) -> MetricResult<f64> {
        let feats = acc.finalize_v26_mode(
            self.inner.uses_v25_extra(),
            self.inner.uses_v26_block(),
            self.inner.mad_zh_mask(),
        );
        let ctx = [self.inner.ref_f1(), 0.0, 0.0, 0.0, 0.0];
        let s = self
            .patch_model
            .score_clean_v26_internal(&feats, Some(&ctx));
        if s.is_finite() {
            Ok(s.max(0.0))
        } else {
            Err(err(ErrorKind::Internal))
        }
    }

    fn check_patch_args(
        &self,
        region: PixelRect,
        patch: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<NativeDomain> {
        opts.checkpoint()?;
        validate_map_request(opts, [MAP_KEY])?;
        if opts.diagnostics() || !opts.map_request().is_none() {
            return Err(err_msg(
                ErrorKind::UnsupportedRequest,
                "ZensimCPatchSession is score-only",
            ));
        }
        if opts.skip_scores() {
            return Err(err_msg(
                ErrorKind::InvalidConfig,
                "skip_scores requires a map request",
            ));
        }
        if region.width == 0
            || region.height == 0
            || region
                .x
                .checked_add(region.width)
                .is_none_or(|e| e > self.size.0)
            || region
                .y
                .checked_add(region.height)
                .is_none_or(|e| e > self.size.1)
        {
            return Err(err(ErrorKind::InvalidInput));
        }
        if patch.size() != (region.width, region.height) {
            return Err(err(ErrorKind::DimensionMismatch));
        }
        let dom = classify_frame_format(&FrameSpec::from_frame(patch))?;
        validate_active_f32_finite(patch, dom)?;
        Ok(dom)
    }

    fn make_eval(&self, score: f64) -> ZensimCEval {
        ZensimCEval {
            score: Some(score),
            scale_kind: self.patch_model.scale_kind(),
            map_is_pd: false,
            map: Vec::new(),
            size: self.size,
        }
    }
}

impl PreparePatchSession for ZensimCPrepared {
    type Session<'a>
        = ZensimCPatchSession<'a>
    where
        Self: 'a;

    fn supports_patch_session(&self) -> bool {
        self.patch_model.is_some()
    }

    fn patch_halo_pixels(&self) -> Option<u32> {
        self.supports_patch_session().then_some(0)
    }

    fn patch_alignment_pixels(&self) -> Option<u32> {
        self.supports_patch_session().then_some(16)
    }

    fn patch_session_memory(&self) -> Option<ReferenceMemory> {
        if !self.supports_patch_session() {
            return None;
        }
        let (_ret_lo, ret_hi, peak) = session_memory_bounds(self.size.0, self.size.1);
        Some(ReferenceMemory::new(
            ret_hi,
            Some(peak.saturating_sub(ret_hi)),
        ))
    }

    fn plan_patch_session(&self, query: &ResourceQuery<'_>) -> MetricResult<ResourcePlan> {
        if !self.supports_patch_session() {
            return Err(err_msg(
                ErrorKind::UnsupportedRequest,
                "PatchSession requires a Patch16 ZensimCModel or with_patch16_model",
            ));
        }
        if !query.map_request().is_none() {
            return Err(err_msg(
                ErrorKind::UnsupportedRequest,
                "ZensimCPatchSession is score-only",
            ));
        }
        let cspec = query.effective_candidate();
        let _ = classify_frame_spec(cspec)?;
        if cspec.size() != self.size {
            return Err(err(ErrorKind::DimensionMismatch));
        }
        let (ret_lo, ret_hi, peak) = session_memory_bounds(self.size.0, self.size.1);
        Ok(ResourcePlan::modeled(OperationKind::PreparePatchSession)
            .with_prepare_peak(MemoryFootprint::host_only(MemoryAmount::bounded(
                ret_lo, peak,
            )))
            .with_retained(MemoryFootprint::host_only(MemoryAmount::bounded(
                ret_lo, ret_hi,
            )))
            .with_eval_scratch(MemoryFootprint::ZERO)
            .with_output(MemoryFootprint::ZERO)
            .with_concurrency(query.concurrency().get().min(u32::MAX as usize) as u32)
            .with_max_scaling_threads(1))
    }

    fn warm_patch_session<'a>(
        &'a self,
        baseline: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Session<'a>> {
        opts.checkpoint()?;
        let Some(ref patch_model) = self.patch_model else {
            return Err(err_msg(
                ErrorKind::UnsupportedRequest,
                "PatchSession requires a Patch16 ZensimCModel or with_patch16_model",
            ));
        };
        if opts.diagnostics() {
            return Err(err_msg(
                ErrorKind::UnsupportedRequest,
                "ZensimCPatchSession is score-only",
            ));
        }
        if baseline.size() != self.size {
            return Err(err(ErrorKind::DimensionMismatch));
        }
        let b_dom = classify_frame_spec(&FrameSpec::from_frame(baseline))?;
        validate_active_f32_finite(baseline, b_dom)?;
        let pulse: Option<&dyn Pulse> = Some(opts.pulse());
        let inner = with_native_input(baseline, b_dom, |binp| {
            self.prep
                .start_patch16_session_for_model_with_pulse(binp, patch_model, pulse)
                .map_err(map_zensimc_err)
        })??;
        Ok(ZensimCPatchSession {
            _parent: self,
            patch_model: Arc::clone(patch_model),
            size: self.size,
            inner,
        })
    }
}

impl PatchSession for ZensimCPatchSession<'_> {
    type Output = ZensimCEval;

    fn is_deterministic(&self) -> bool {
        true
    }

    fn release_scratch(&mut self) {
        self.inner.release_scratch();
    }

    fn plan_patch(
        &self,
        region: PixelRect,
        query: &ResourceQuery<'_>,
    ) -> MetricResult<ResourcePlan> {
        if !query.map_request().is_none() {
            return Err(err_msg(
                ErrorKind::UnsupportedRequest,
                "ZensimCPatchSession is score-only",
            ));
        }
        if region.width == 0
            || region.height == 0
            || region
                .x
                .checked_add(region.width)
                .is_none_or(|e| e > self.size.0)
            || region
                .y
                .checked_add(region.height)
                .is_none_or(|e| e > self.size.1)
        {
            return Err(err(ErrorKind::InvalidInput));
        }
        let bx0 = u64::from(region.x / 16);
        let by0 = u64::from(region.y / 16);
        let bx1 = u64::from((region.x + region.width - 1) / 16);
        let by1 = u64::from((region.y + region.height - 1) / 16);
        let n_touched = (bx1 - bx0 + 1).saturating_mul(by1 - by0 + 1);
        let staged_b = n_touched.saturating_mul(core::mem::size_of::<StagedBlockUpdate>() as u64);
        let pix_b = u64::from(region.width)
            .saturating_mul(u64::from(region.height))
            .saturating_mul(36);
        let lo = staged_b.saturating_add(pix_b);
        let hi = staged_b
            .saturating_mul(2)
            .saturating_add(pix_b)
            .saturating_add(16_384);
        Ok(ResourcePlan::modeled(OperationKind::PatchProbe { region })
            .with_retained(MemoryFootprint::ZERO)
            .with_eval_scratch(MemoryFootprint::host_only(MemoryAmount::bounded(lo, hi)))
            .with_output(MemoryFootprint::ZERO)
            .with_concurrency(query.concurrency().get().min(u32::MAX as usize) as u32)
            .with_max_scaling_threads(1))
    }

    fn with_current(
        &self,
        consumer: &mut dyn FnMut(&EvaluationRef<'_>) -> MetricResult<()>,
    ) -> MetricResult<()> {
        let score = self.score_acc(self.inner.current_total())?;
        let ev = BorrowedZensimCEval {
            score: Some(score),
            scale_kind: self.patch_model.scale_kind(),
            map_is_pd: false,
            map: None,
            size: self.size,
        };
        consumer(&EvaluationRef::new(&ev))
    }

    fn reset_candidate(
        &mut self,
        baseline: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Output> {
        opts.checkpoint()?;
        if baseline.size() != self.size {
            return Err(err(ErrorKind::DimensionMismatch));
        }
        let b_dom = classify_frame_format(&FrameSpec::from_frame(baseline))?;
        validate_active_f32_finite(baseline, b_dom)?;
        let pulse: Option<&dyn Pulse> = Some(opts.pulse());
        let acc = with_native_input(baseline, b_dom, |binp| {
            self.inner
                .reset_candidate_acc_with_pulse(binp, pulse)
                .cloned()
                .map_err(map_zensimc_err)
        })??;
        let score = self.score_acc(&acc)?;
        Ok(self.make_eval(score))
    }

    fn probe_patch(
        &mut self,
        region: PixelRect,
        patch: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Output> {
        let dom = self.check_patch_args(region, patch, opts)?;
        let acc = with_native_input(patch, dom, |pinp| {
            self.inner
                .probe_region_acc(
                    region.x as usize,
                    region.y as usize,
                    region.width as usize,
                    region.height as usize,
                    pinp,
                )
                .map_err(map_zensimc_err)
        })??;
        let score = self.score_acc(&acc)?;
        Ok(self.make_eval(score))
    }

    fn apply_patch(
        &mut self,
        region: PixelRect,
        patch: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Output> {
        let dom = self.check_patch_args(region, patch, opts)?;
        let acc = with_native_input(patch, dom, |pinp| {
            self.inner
                .apply_region_acc(
                    region.x as usize,
                    region.y as usize,
                    region.width as usize,
                    region.height as usize,
                    pinp,
                )
                .cloned()
                .map_err(map_zensimc_err)
        })??;
        let score = self.score_acc(&acc)?;
        Ok(self.make_eval(score))
    }

    fn with_probe_patch(
        &mut self,
        region: PixelRect,
        patch: &FrameView<'_>,
        opts: EvalOpts<'_>,
        consumer: &mut dyn FnMut(&EvaluationRef<'_>) -> MetricResult<()>,
    ) -> MetricResult<()> {
        let ev = self.probe_patch(region, patch, opts)?;
        let borrowed = BorrowedZensimCEval {
            score: ev.score,
            scale_kind: ev.scale_kind,
            map_is_pd: false,
            map: None,
            size: self.size,
        };
        consumer(&EvaluationRef::new(&borrowed))
    }

    fn as_staged(&self) -> Option<&dyn StagedPatchSession<Output = Self::Output>> {
        Some(self)
    }

    fn as_staged_mut(&mut self) -> Option<&mut dyn StagedPatchSession<Output = Self::Output>> {
        Some(self)
    }
}

impl StagedPatchSession for ZensimCPatchSession<'_> {
    fn has_staged(&self) -> bool {
        self.inner.has_staged()
    }

    fn discard_staged(&mut self) {
        self.inner.discard_staged();
    }

    fn commit_staged(&mut self) -> MetricResult<()> {
        self.inner
            .commit_staged()
            .map(|_| ())
            .map_err(map_zensimc_err)
    }

    fn stage_patch(
        &mut self,
        region: PixelRect,
        patch: &FrameView<'_>,
        opts: EvalOpts<'_>,
        decide: &mut dyn FnMut(&EvaluationRef<'_>) -> MetricResult<StageDecision>,
    ) -> MetricResult<StageDecision> {
        let dom = self.check_patch_args(region, patch, opts)?;
        let prepared = with_native_input(patch, dom, |pinp| {
            self.inner
                .eval_region_patch_acc(
                    region.x as usize,
                    region.y as usize,
                    region.width as usize,
                    region.height as usize,
                    pinp,
                )
                .map_err(map_zensimc_err)
        })??;
        let score = self.score_acc(&prepared.next_total)?;
        let borrowed = BorrowedZensimCEval {
            score: Some(score),
            scale_kind: self.patch_model.scale_kind(),
            map_is_pd: false,
            map: None,
            size: self.size,
        };
        let decision = decide(&EvaluationRef::new(&borrowed))?;
        if decision == StageDecision::KeepAsBest {
            self.inner.install_staged(prepared);
        }
        Ok(decision)
    }
}

const _: fn() = || {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<ZensimCPrepared>();
};
