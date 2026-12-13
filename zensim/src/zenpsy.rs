//! Native zenpsy adapter. HDR display conditions are explicit factory configuration.
//! B regions borrow parent moments/Haar planes, keep parent fragility and reference
//! context, and reflect the candidate at its local edges. A supports
//! full-frame owned preparation; it refuses the B-specific region operation.
/// The shared metric contract and its compatible Zenpixels types.
pub use zenpsy_api;

use crate::progress::Stages;
use crate::{
    AlphaMode, ColorPrimaries, HdrEncoding, ImageSource, PixelFormat, PrecomputedReference, Zensim,
    ZensimError, ZensimProfile, ZensimResult, ZensimScratch,
};
use api::helpers::validate_map_request;
use api::zenpixels as zp;
use zenpsy_api::{self as api, *};

/// Stable native score and diagnostic keys.
pub const SCORE_KEY: &str = "zensim";
/// Native blended per-pixel error, with the default diffmap options.
pub const MAP_KEY: &str = "zensim.diffmap";
static SCORE: ScoreSpec = ScoreSpec::new(SCORE_KEY, Direction::Higher).with_perfect(100.0);
static MAP: ScoreSpec = ScoreSpec::new(MAP_KEY, Direction::Lower).with_perfect(0.0);

fn error(kind: ErrorKind) -> api::whereat::At<MetricError> {
    api::whereat::at(MetricError::new(kind).with_metric("zensim"))
}
fn native(e: ZensimError) -> api::whereat::At<MetricError> {
    let kind = match e {
        ZensimError::Cancelled { reason } => ErrorKind::Stopped(reason),
        ZensimError::ImageTooLarge => ErrorKind::Resource,
        ZensimError::DimensionMismatch => ErrorKind::DimensionMismatch,
        ZensimError::ImageTooSmall => ErrorKind::TooSmall,
        ZensimError::UnsupportedPixelFormat => ErrorKind::UnsupportedInput,
        _ => ErrorKind::Internal,
    };
    api::whereat::at(MetricError::from_detail(kind, e).with_metric("zensim"))
}

/// Configured native metric. Defaults to the fast codec target B, SDR.
#[derive(Clone, Debug)]
pub struct ZenpsyMetric {
    metric: Zensim,
    hdr: Option<HdrEncoding>,
}
impl Default for ZenpsyMetric {
    fn default() -> Self {
        Self::new(ZensimProfile::B)
    }
}
impl From<Zensim> for ZenpsyMetric {
    fn from(metric: Zensim) -> Self {
        Self { metric, hdr: None }
    }
}
impl ZenpsyMetric {
    /// Select A or B. Other profiles are refused during preparation.
    pub fn new(profile: ZensimProfile) -> Self {
        Self::from(Zensim::new(profile))
    }
    /// Declare absolute linear nits or an explicit PQ/HLG display model.
    /// Input transfer metadata must agree; no white anchor is inferred.
    pub fn with_hdr(mut self, encoding: HdrEncoding) -> Self {
        self.hdr = Some(encoding);
        self
    }
    fn configured(&self, opts: EvalOpts<'_>) -> MetricResult<Zensim> {
        opts.checkpoint()?;
        if !matches!(self.metric.profile(), ZensimProfile::A | ZensimProfile::B) {
            return Err(error(ErrorKind::UnsupportedRequest));
        }
        validate_map_request(opts, [MAP_KEY])?;
        // Serial execution satisfies every advisory worker ceiling without
        // creating a pool or retaining caller execution controls.
        let mut z = self.metric.clone().with_parallel(false);
        if let Some(n) = opts.max_pixels() {
            let n = usize::try_from(n).unwrap_or(usize::MAX);
            z = z.with_max_pixels(self.metric.max_pixels().unwrap_or(usize::MAX).min(n));
        }
        Ok(z)
    }
}

/// Owned native result. Diagnostic storage exists only on explicit request.
pub struct ZenpsyEvaluation {
    pub result: ZensimResult,
    map: Vec<f32>,
    size: (u32, u32),
}
struct BorrowedEvaluation<'a> {
    score: f64,
    map: &'a [f32],
    size: (u32, u32),
}
fn maps(values: &[f32], size: (u32, u32)) -> impl Iterator<Item = MapView<'_>> {
    (!values.is_empty())
        .then(|| MapView::from_f32(&MAP, values, size.0, size.1).expect("native map geometry"))
        .into_iter()
}
impl Evaluation for ZenpsyEvaluation {
    fn scores(&self) -> impl Iterator<Item = Score<'_>> {
        core::iter::once(Score::new(&SCORE, self.result.score()))
    }
    fn maps(&self) -> impl Iterator<Item = MapView<'_>> {
        maps(&self.map, self.size)
    }
}
impl Evaluation for BorrowedEvaluation<'_> {
    fn scores(&self) -> impl Iterator<Item = Score<'_>> {
        core::iter::once(Score::new(&SCORE, self.score))
    }
    fn maps(&self) -> impl Iterator<Item = MapView<'_>> {
        maps(self.map, self.size)
    }
}

/// Borrowed packed/planar interpretation; only a single row may be assembled.
struct Source<'a, 'p> {
    frame: &'a FrameView<'p>,
    primaries: ColorPrimaries,
    hdr: Option<HdrEncoding>,
    srgb: bool,
}
impl<'a, 'p> Source<'a, 'p> {
    fn new(
        frame: &'a FrameView<'p>,
        hdr: Option<HdrEncoding>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self> {
        opts.checkpoint()?;
        let (w, h) = frame.size();
        if w == 0 || h == 0 {
            return Err(error(ErrorKind::TooSmall));
        }
        if opts
            .max_pixels()
            .is_some_and(|n| u64::from(w) * u64::from(h) > n)
        {
            return Err(error(ErrorKind::Resource));
        }
        let color = match frame {
            FrameView::Packed(p) => {
                if !p.orientation().is_identity() {
                    return Err(error(ErrorKind::UnsupportedInput));
                }
                if p.format().layout() != zp::SampleLayout::RGB8
                    && p.format().layout() != zp::SampleLayout::RGBF32
                {
                    return Err(error(ErrorKind::UnsupportedInput));
                }
                p.format().color()
            }
            FrameView::Planar(p) => {
                if !p.orientation().is_identity()
                    || p.planes().len() != 3
                    || p.matrix_coefficients().is_some()
                    || p.effective_range()
                        .is_some_and(|r| r != zp::SignalRange::Full)
                    || p.effective_alpha()
                        .is_some_and(|a| a != zp::AlphaMode::None)
                {
                    return Err(error(ErrorKind::UnsupportedInput));
                }
                for (i, v) in p.planes().iter().enumerate() {
                    if v.width() != w
                        || v.height() != h
                        || v.format()
                            != zp::PlaneFormat::new(
                                [zp::PlaneRole::R, zp::PlaneRole::G, zp::PlaneRole::B][i],
                                zp::SampleType::F32,
                            )
                    {
                        return Err(error(ErrorKind::UnsupportedInput));
                    }
                }
                p.color()
                    .ok_or_else(|| error(ErrorKind::UnsupportedInput))?
            }
            _ => return Err(error(ErrorKind::UnsupportedInput)),
        };
        let zp::ColorSpace::Rgb {
            primaries,
            transfer,
            range,
            alpha,
            diffuse_white,
            ..
        } = color
        else {
            return Err(error(ErrorKind::UnsupportedInput));
        };
        if *range != zp::SignalRange::Full || *alpha != zp::AlphaMode::None {
            return Err(error(ErrorKind::UnsupportedInput));
        }
        let primaries = match primaries {
            zp::Primaries::Bt709 => ColorPrimaries::Srgb,
            zp::Primaries::DisplayP3 => ColorPrimaries::DisplayP3,
            zp::Primaries::Bt2020 => ColorPrimaries::Bt2020,
            _ => return Err(error(ErrorKind::UnsupportedInput)),
        };
        let srgb =
            matches!(frame,FrameView::Packed(p) if p.format().layout()==zp::SampleLayout::RGB8);
        let agrees = match hdr {
            None => {
                if srgb {
                    *transfer == zp::Transfer::Srgb && diffuse_white.is_none()
                } else {
                    *transfer == zp::Transfer::Linear && diffuse_white.is_none()
                }
            }
            Some(HdrEncoding::Linear) => {
                !srgb && *transfer == zp::Transfer::Linear && diffuse_white.is_none()
            }
            Some(HdrEncoding::Pq { .. }) => !srgb && *transfer == zp::Transfer::Pq,
            Some(HdrEncoding::Hlg { .. }) => {
                !srgb && matches!(transfer, zp::Transfer::Hlg(zp::HlgMode::Scene))
            }
        };
        if !agrees {
            return Err(error(ErrorKind::UnsupportedInput));
        }
        let source = Self {
            frame,
            primaries,
            hdr,
            srgb,
        };
        if let Some(enc) = hdr {
            crate::feature_v2::validate_hdr_pair(
                &source,
                &source,
                enc,
                crate::feature_v2::HdrFrontEnd::CubeRoot {
                    unit_nits: crate::feature_v2::HDR_SDR_WHITE_NITS,
                },
                None,
            )
            .map_err(native)?;
        }
        if !srgb {
            // Reject invalid active samples without allocating; padding is not read.
            match frame {
                FrameView::Packed(p) => {
                    let row_samples = w as usize * 3;
                    for y in 0..h {
                        opts.checkpoint()?;
                        if p.row(y)
                            .as_chunks::<4>()
                            .0
                            .iter()
                            .take(row_samples)
                            .any(|b| !f32::from_ne_bytes(*b).is_finite())
                        {
                            return Err(error(ErrorKind::InvalidInput));
                        }
                    }
                }
                FrameView::Planar(p) => {
                    let w_usize = w as usize;
                    for plane in p.planes() {
                        for y in 0..h {
                            opts.checkpoint()?;
                            let nonfinite = if let Ok(samples) = plane.row_as::<f32>(y) {
                                !all_finite(&samples[..w_usize])
                            } else {
                                plane
                                    .row(y)
                                    .as_chunks::<4>()
                                    .0
                                    .iter()
                                    .take(w_usize)
                                    .any(|b| !f32::from_ne_bytes(*b).is_finite())
                            };
                            if nonfinite {
                                return Err(error(ErrorKind::InvalidInput));
                            }
                        }
                    }
                }
                _ => unreachable!("admitted frame"),
            }
        }
        Ok(source)
    }
}
#[inline]
fn all_finite(slice: &[f32]) -> bool {
    const EXP_MASK: u32 = 0x7f80_0000;
    let (chunks, rem) = slice.as_chunks::<64>();
    for chunk in chunks {
        let mut non_finite = 0u32;
        for &v in chunk {
            non_finite |= u32::from((v.to_bits() & EXP_MASK) == EXP_MASK);
        }
        if non_finite != 0 {
            return false;
        }
    }
    rem.iter().all(|v| v.is_finite())
}

impl ImageSource for Source<'_, '_> {
    fn width(&self) -> usize {
        self.frame.size().0 as usize
    }
    fn height(&self) -> usize {
        self.frame.size().1 as usize
    }
    fn pixel_format(&self) -> PixelFormat {
        if self.srgb {
            PixelFormat::Srgb8Rgb
        } else {
            PixelFormat::LinearF32Rgba
        }
    }
    fn alpha_mode(&self) -> AlphaMode {
        AlphaMode::Opaque
    }
    fn color_primaries(&self) -> ColorPrimaries {
        self.primaries
    }
    fn hdr_encoding(&self) -> Option<HdrEncoding> {
        self.hdr
    }
    fn row_bytes(&self, y: usize) -> &[u8] {
        match self.frame {
            FrameView::Packed(p) if self.srgb => p.row(y as u32),
            _ => &[],
        }
    }
    fn planar_f32_row(&self, y: usize) -> Option<[&[f32]; 3]> {
        let FrameView::Planar(p) = self.frame else {
            return None;
        };
        Some([
            p.planes()[0].row_as::<f32>(y as u32).ok()?,
            p.planes()[1].row_as::<f32>(y as u32).ok()?,
            p.planes()[2].row_as::<f32>(y as u32).ok()?,
        ])
    }
    fn read_f32_rgb_row(&self, y: usize, out: &mut [[f32; 3]]) -> bool {
        if self.srgb {
            return false;
        }
        match self.frame {
            FrameView::Packed(p) => {
                for (pixel, bytes) in out[..self.width()]
                    .iter_mut()
                    .zip(p.row(y as u32).as_chunks::<12>().0)
                {
                    *pixel = core::array::from_fn(|c| {
                        f32::from_ne_bytes(bytes[c * 4..c * 4 + 4].try_into().unwrap())
                    });
                }
            }
            FrameView::Planar(p) => {
                for (c, plane) in p.planes().iter().enumerate() {
                    for (pixel, bytes) in out[..self.width()]
                        .iter_mut()
                        .zip(plane.row(y as u32).as_chunks::<4>().0)
                    {
                        pixel[c] = f32::from_ne_bytes(*bytes);
                    }
                }
            }
            _ => unreachable!("admitted frame"),
        }
        true
    }
}

/// Owned reference cache, independent of factory/input/control lifetimes.
pub struct ZenpsyReference {
    factory: ZenpsyMetric,
    reference: PrecomputedReference,
    scratch: ZensimScratch,
    map: Vec<f32>,
}
/// Region-local scratch with a direct borrow of the B parent's cached planes.
pub struct ZenpsyRegion<'a> {
    factory: ZenpsyMetric,
    rect: zp::PixelRect,
    view: crate::moments2::WarmRefView<'a>,
    scratch: ZensimScratch,
}
const BOUND_SLACK_BYTES: u64 = 64 * 1024;

fn conservative_amount(estimate: u64) -> MemoryAmount {
    let bound = estimate
        .saturating_add(estimate / 8)
        .saturating_add(BOUND_SLACK_BYTES);
    MemoryAmount::bounded(estimate, bound)
}

fn validate_plan_spec(spec: &FrameSpec, hdr: Option<HdrEncoding>) -> MetricResult<(u64, u64, u64)> {
    let (w, h) = spec.size();
    if w == 0 || h == 0 {
        return Err(error(ErrorKind::InvalidInput));
    }
    if spec.orientation() != zp::Orientation::Identity {
        return Err(error(ErrorKind::UnsupportedInput));
    }
    let pixels = spec.pixels().ok_or_else(|| error(ErrorKind::Resource))?;
    let (color, srgb) = match spec.layout() {
        FrameLayoutSpec::Packed(fmt) => {
            if fmt.layout() != zp::SampleLayout::RGB8 && fmt.layout() != zp::SampleLayout::RGBF32 {
                return Err(error(ErrorKind::UnsupportedInput));
            }
            (fmt.color(), fmt.layout() == zp::SampleLayout::RGB8)
        }
        FrameLayoutSpec::Planar(p) => {
            if p.planes().len() != 3
                || p.matrix_coefficients().is_some()
                || p.signal_range().is_some_and(|r| r != zp::SignalRange::Full)
                || p.alpha_mode().is_some_and(|a| a != zp::AlphaMode::None)
            {
                return Err(error(ErrorKind::UnsupportedInput));
            }
            let roles = [zp::PlaneRole::R, zp::PlaneRole::G, zp::PlaneRole::B];
            for (i, pl) in p.planes().iter().enumerate() {
                if *pl != zp::PlaneFormat::new(roles[i], zp::SampleType::F32) {
                    return Err(error(ErrorKind::UnsupportedInput));
                }
            }
            let c = p
                .color()
                .ok_or_else(|| error(ErrorKind::UnsupportedInput))?;
            (c, false)
        }
        _ => return Err(error(ErrorKind::UnsupportedInput)),
    };
    let zp::ColorSpace::Rgb {
        primaries,
        transfer,
        range,
        alpha,
        diffuse_white,
        ..
    } = color
    else {
        return Err(error(ErrorKind::UnsupportedInput));
    };
    if *range != zp::SignalRange::Full || *alpha != zp::AlphaMode::None {
        return Err(error(ErrorKind::UnsupportedInput));
    }
    if !matches!(
        primaries,
        zp::Primaries::Bt709 | zp::Primaries::DisplayP3 | zp::Primaries::Bt2020
    ) {
        return Err(error(ErrorKind::UnsupportedInput));
    }
    let agrees = match hdr {
        None => {
            if srgb {
                *transfer == zp::Transfer::Srgb && diffuse_white.is_none()
            } else {
                *transfer == zp::Transfer::Linear && diffuse_white.is_none()
            }
        }
        Some(HdrEncoding::Linear) => {
            !srgb && *transfer == zp::Transfer::Linear && diffuse_white.is_none()
        }
        Some(HdrEncoding::Pq { .. }) => !srgb && *transfer == zp::Transfer::Pq,
        Some(HdrEncoding::Hlg { .. }) => {
            !srgb && matches!(transfer, zp::Transfer::Hlg(zp::HlgMode::Scene))
        }
    };
    if !agrees {
        return Err(error(ErrorKind::UnsupportedInput));
    }
    Ok((u64::from(w), u64::from(h), pixels))
}

fn validate_plan_query(
    metric: &ZenpsyMetric,
    spec: &FrameSpec,
    query: &ResourceQuery<'_>,
) -> MetricResult<(u64, u64, u64, bool)> {
    if !matches!(metric.metric.profile(), ZensimProfile::A | ZensimProfile::B) {
        return Err(error(ErrorKind::UnsupportedRequest));
    }
    let want_map = match query.map_request() {
        MapRequest::None => false,
        MapRequest::Native | MapRequest::Named(MAP_KEY) => true,
        MapRequest::Named("") => return Err(error(ErrorKind::InvalidConfig)),
        MapRequest::Named(_) => return Err(error(ErrorKind::NoMap)),
        _ => return Err(error(ErrorKind::UnsupportedRequest)),
    };
    let (w, h, pixels) = validate_plan_spec(spec, metric.hdr)?;
    if let Some(cand) = query.candidate() {
        let (cw, ch, _) = validate_plan_spec(cand, metric.hdr)?;
        if (cw, ch) != (w, h) {
            return Err(error(ErrorKind::DimensionMismatch));
        }
    }
    let cap = metric
        .metric
        .max_pixels()
        .map(|n| n as u64)
        .unwrap_or(u64::MAX)
        .min(query.max_pixels().unwrap_or(u64::MAX));
    if pixels > cap {
        return Err(error(ErrorKind::Resource));
    }
    // Guard against absurd 32-bit overflow geometries in pre-allocation planning.
    if usize::try_from(w).is_err() || usize::try_from(h).is_err() || w > 1 << 24 || h > 1 << 24 {
        return Err(error(ErrorKind::Resource));
    }
    Ok((w, h, pixels, want_map))
}

fn context_init_for_profile(profile: ZensimProfile) -> MemoryFootprint {
    // One-time process-global model weight decompression into `OnceLock` statics
    // (covers both reference-precompute and scorer-bake statics).
    if profile == ZensimProfile::B {
        MemoryFootprint::host_only(MemoryAmount::bounded(320 * 1024, 512 * 1024))
    } else {
        MemoryFootprint::host_only(MemoryAmount::bounded(800 * 1024, 1536 * 1024))
    }
}

fn estimate_b_eval_scratch(w: u64, h: u64, want_map: bool) -> Option<u64> {
    let padded_w = w.div_ceil(16).checked_mul(16)?.checked_add(16)?;
    // WarmCompareStrip rings across 4 scales + row-convert buffers (O(width)).
    let mut bytes = padded_w.checked_mul(112)?.checked_mul(4)?;
    if want_map {
        // Full-res diffmap (4 B/px) + 4-scale local diffmap accumulation buffers (~2 B/px + 32 KiB).
        let px = w.checked_mul(h)?;
        bytes = bytes
            .checked_add(px.checked_mul(6)?)?
            .checked_add(32 * 1024)?;
    }
    Some(bytes)
}

fn estimate_a_eval_scratch(w: u64, h: u64, want_map: bool) -> Option<u64> {
    let ew = w.max(64);
    let eh = h.max(64);
    let stride = crate::blur::pyramid_plane_stride(ew as usize) as u64;
    // Candidate XYB dst_planes (3 full-scale planes + downscale pyramid ~16 B/px).
    let dst_planes = stride.checked_mul(eh)?.checked_mul(16)?;
    // V2Scratch fixed-height streaming strip rings (128 + 48 rows) across 3 channels.
    let v2_strips = stride.checked_mul(176)?.checked_mul(40)?.checked_mul(4)?;
    let mut bytes = dst_planes.checked_add(v2_strips)?;
    if want_map {
        // Retained full-res diffmap buffer on ZenpsyReference.
        bytes = bytes.checked_add(ew.checked_mul(eh)?.checked_mul(4)?)?;
    }
    Some(bytes)
}

fn owned_output_bytes(pixels: u64, want_map: bool, delivery: OutputDelivery) -> u64 {
    if want_map && delivery == OutputDelivery::Owned {
        pixels.saturating_mul(4)
    } else {
        0
    }
}

fn query_concurrency(query: &ResourceQuery<'_>) -> u32 {
    query.concurrency().get().min(u32::MAX as usize) as u32
}

impl Metric for ZenpsyMetric {
    type Output = ZenpsyEvaluation;
    fn id(&self) -> MetricId {
        MetricId::new("zensim", api::implementation!(1))
            .with_variant(match self.metric.profile() {
                ZensimProfile::B => "b",
                _ => "a",
            })
            .with_config("hdr", format!("{:?}", self.hdr))
    }
    fn score_specs(&self) -> &[ScoreSpec] {
        core::slice::from_ref(&SCORE)
    }
    fn map_specs(&self) -> &[ScoreSpec] {
        core::slice::from_ref(&MAP)
    }
    fn min_size(&self) -> Option<(u32, u32)> {
        Some((1, 1))
    }
    fn plan_resources(&self, query: &ResourceQuery<'_>) -> MetricResult<ResourcePlan> {
        let (w, h, pixels, want_map) = validate_plan_query(self, query.reference(), query)?;
        let retained = self
            .reference_memory(w as u32, h as u32)
            .ok_or_else(|| error(ErrorKind::Resource))?
            .persistent_bytes;
        let eval_scratch =
            match self.metric.profile() {
                ZensimProfile::B => estimate_b_eval_scratch(w, h, want_map)
                    .ok_or_else(|| error(ErrorKind::Resource))?,
                _ => estimate_a_eval_scratch(w, h, want_map)
                    .ok_or_else(|| error(ErrorKind::Resource))?,
            };
        let prep_peak = self.plan_prepare(query)?;
        let out_bytes = owned_output_bytes(pixels, want_map, query.delivery());
        let prep_est = prep_peak
            .prepare_peak()
            .host()
            .estimate_bytes()
            .unwrap_or(retained);
        let working = retained
            .saturating_add(eval_scratch)
            .max(prep_est.saturating_sub(out_bytes));
        let px_per_ms = if self.metric.profile() == ZensimProfile::B {
            160_000
        } else {
            60_000
        };
        let wall = pixels.div_ceil(px_per_ms).max(1);
        Ok(ResourcePlan::cpu(OperationKind::Evaluate)
            .with_bound_scope(BoundScope::MetricOwned)
            .with_context_init(context_init_for_profile(self.metric.profile()))
            .with_eval_scratch(MemoryFootprint::host_only(conservative_amount(working)))
            .with_output(MemoryFootprint::host_only(MemoryAmount::exact(out_bytes)))
            .with_wall_ms(wall)
            .with_cpu_ms(wall)
            .with_threading(ThreadingInformation::SERIAL)
            .with_concurrency(query_concurrency(query)))
    }
    fn evaluate(
        &mut self,
        reference: &FrameView<'_>,
        candidate: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Output> {
        use how_far::{Complete, PhaseSpec, Total};
        let mut stages = Stages::new(
            opts.pulse(),
            &[
                PhaseSpec::new("prepare reference", 1, Total::Unknown),
                PhaseSpec::new("evaluate candidate", 1, Total::Unknown),
            ],
        );
        let result = (|| {
            let mut warm = stages.run_classified(api::is_stopped, |p| {
                self.warm_reference(reference, opts.with_pulse(p))
            })?;
            stages.run_classified(api::is_stopped, |p| {
                warm.evaluate(candidate, opts.with_pulse(p))
            })
        })();
        stages.complete_classified(result, api::is_stopped)
    }
}
impl PrepareReference for ZenpsyMetric {
    type Prepared = ZenpsyReference;
    fn reference_memory(&self, w: u32, h: u32) -> Option<ReferenceMemory> {
        let (w, h) = (w as u64, h as u64);
        if w == 0 || h == 0 {
            return None;
        }
        let mut bytes = core::mem::size_of::<ZenpsyReference>() as u64;
        if self.metric.profile() == ZensimProfile::B {
            bytes = bytes.checked_add(
                (w.div_ceil(8) + 1)
                    .checked_mul(h.div_ceil(8) + 1)?
                    .checked_mul(24)?,
            )?;
            let (mut w, mut h) = (w, h);
            for s in 0..4 {
                let padded = w.div_ceil(16) * 16;
                let pixels = padded + 16;
                bytes = bytes.checked_add(
                    h.checked_mul(if s < 2 {
                        pixels + 2 * padded
                    } else {
                        3 * (pixels + 2 * padded)
                    })?
                    .checked_mul(4)?,
                )?;
                if s < 2 {
                    let cw = w.div_ceil(2);
                    let ch = h.div_ceil(2);
                    bytes = bytes
                        .checked_add(ch.checked_mul(cw.div_ceil(16) * 16)?.checked_mul(7 * 4)?)?;
                }
                w = w.div_ceil(2);
                h = h.div_ceil(2);
            }
            bytes = bytes
                .checked_add(core::mem::size_of::<crate::moments2::WarmRefMoments2>() as u64)?;
        } else {
            let mut w = crate::blur::pyramid_plane_stride(w.max(64) as usize) as u64;
            let mut h = h.max(64);
            for _ in 0..4 {
                bytes = bytes.checked_add(w.checked_mul(h)?.checked_mul(12)?)?;
                w = w.div_ceil(2);
                h = h.div_ceil(2);
            }
            bytes = bytes.checked_add(
                4 * core::mem::size_of::<crate::streaming::XybPyramidLevel>() as u64,
            )?;
        }
        Some(ReferenceMemory::new(bytes, None))
    }
    fn plan_prepare(&self, query: &ResourceQuery<'_>) -> MetricResult<ResourcePlan> {
        let (w, h, pixels, _) = validate_plan_query(self, query.reference(), query)?;
        let retained = self
            .reference_memory(w as u32, h as u32)
            .ok_or_else(|| error(ErrorKind::Resource))?
            .persistent_bytes;
        let temp = if self.metric.profile() == ZensimProfile::B {
            let padded_w = w
                .div_ceil(16)
                .checked_mul(16)
                .and_then(|v| v.checked_add(16))
                .ok_or_else(|| error(ErrorKind::Resource))?;
            // Streaming precompute ring + row-conversion scratch (O(width)).
            padded_w
                .checked_mul(64)
                .and_then(|v| v.checked_mul(4))
                .ok_or_else(|| error(ErrorKind::Resource))?
        } else {
            let ew = w.max(64);
            let stride = crate::blur::pyramid_plane_stride(ew as usize) as u64;
            // Streaming XYB pyramid row-conversion scratch (O(width)).
            stride
                .checked_mul(224)
                .and_then(|v| v.checked_mul(4))
                .ok_or_else(|| error(ErrorKind::Resource))?
        };
        let prep_peak = retained
            .checked_add(temp)
            .ok_or_else(|| error(ErrorKind::Resource))?;
        let px_per_ms = if self.metric.profile() == ZensimProfile::B {
            240_000
        } else {
            100_000
        };
        let wall = pixels.div_ceil(px_per_ms).max(1);
        Ok(ResourcePlan::cpu(OperationKind::PrepareReference)
            .with_bound_scope(BoundScope::MetricOwned)
            .with_context_init(context_init_for_profile(self.metric.profile()))
            .with_prepare_peak(MemoryFootprint::host_only(conservative_amount(prep_peak)))
            .with_retained(MemoryFootprint::host_only(conservative_amount(retained)))
            .with_wall_ms(wall)
            .with_cpu_ms(wall)
            .with_threading(ThreadingInformation::SERIAL))
    }
    fn warm_reference(
        &self,
        reference: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Prepared> {
        let z = self.configured(opts)?;
        let source = Source::new(reference, self.hdr, opts)?;
        let reference = z
            .precompute_reference_pulse(&source, opts.pulse())
            .map_err(native)?;
        opts.checkpoint()?;
        Ok(ZenpsyReference {
            factory: self.clone(),
            reference,
            scratch: ZensimScratch::new(),
            map: Vec::new(),
        })
    }
}
impl ZenpsyReference {
    /// Actual owned cache allocation size, including wrapper storage.
    pub fn persistent_bytes(&self) -> u64 {
        (core::mem::size_of::<Self>()
            + self.reference.scales.capacity()
                * core::mem::size_of::<crate::streaming::XybPyramidLevel>()
            + self
                .reference
                .scales
                .iter()
                .flat_map(|(p, _, _)| p)
                .map(|p| p.capacity() * 4)
                .sum::<usize>()
            + self
                .reference
                .b_ref
                .as_deref()
                .map_or(0, |b| b.memory_bytes())) as u64
    }
    fn run(&mut self, candidate: &FrameView<'_>, opts: EvalOpts<'_>) -> MetricResult<ZensimResult> {
        let z = self.factory.configured(opts)?;
        let source = Source::new(candidate, self.factory.hdr, opts)?;
        crate::metric::validate_ref_match(&self.reference, &source).map_err(native)?;
        crate::metric::check_within_max_pixels(source.width(), source.height(), z.max_pixels())
            .map_err(native)?;
        let result = if let Some(warm) = self.reference.b_ref.as_deref() {
            crate::moments2::compute_b_retained_into(
                &z,
                warm,
                &source,
                &mut self.scratch.b_scratch,
                opts.diagnostics(),
                opts.pulse(),
            )
            .map_err(native)?
        } else if opts.diagnostics() {
            let (result, map, _, _) = z
                .compute_with_ref_and_diffmap_pulse(
                    &self.reference,
                    &source,
                    crate::DiffmapOptions::default(),
                    opts.pulse(),
                )
                .map_err(native)?
                .into_parts();
            self.map = map;
            result
        } else {
            z.compute_with_ref_into_pulse(&self.reference, &source, &mut self.scratch, opts.pulse())
                .map_err(native)?
        };
        opts.checkpoint()?;
        Ok(result)
    }
    fn run_score(&mut self, candidate: &FrameView<'_>, opts: EvalOpts<'_>) -> MetricResult<f64> {
        let z = self.factory.configured(opts)?;
        let source = Source::new(candidate, self.factory.hdr, opts)?;
        crate::metric::validate_ref_match(&self.reference, &source).map_err(native)?;
        crate::metric::check_within_max_pixels(source.width(), source.height(), z.max_pixels())
            .map_err(native)?;
        if let Some(warm) = self.reference.b_ref.as_deref() {
            let score = crate::moments2::compute_b_retained_score_into(
                &z,
                warm,
                &source,
                &mut self.scratch.b_scratch,
                opts.diagnostics(),
                opts.pulse(),
            )
            .map_err(native)?;
            opts.checkpoint()?;
            return Ok(score);
        }
        Ok(self.run(candidate, opts)?.score())
    }
    fn map(&self, opts: EvalOpts<'_>) -> &[f32] {
        if !opts.diagnostics() {
            &[]
        } else if self.reference.b_ref.is_some() {
            &self.scratch.b_scratch.diffmap
        } else {
            &self.map
        }
    }
}
impl WarmReference for ZenpsyReference {
    type Output = ZenpsyEvaluation;
    fn is_deterministic(&self) -> bool {
        true
    }
    fn release_scratch(&mut self) {
        self.scratch = ZensimScratch::new();
        self.map = Vec::new();
    }
    fn plan_eval(&self, query: &ResourceQuery<'_>) -> MetricResult<ResourcePlan> {
        let cand = query.effective_candidate();
        let (w, h, pixels, want_map) = validate_plan_query(&self.factory, cand, query)?;
        let (rw, rh) = (
            self.reference.width() as u64,
            self.reference.height() as u64,
        );
        if (w, h) != (rw, rh) {
            return Err(error(ErrorKind::DimensionMismatch));
        }
        let scratch = if self.reference.b_ref.is_some() {
            estimate_b_eval_scratch(w, h, want_map).ok_or_else(|| error(ErrorKind::Resource))?
        } else {
            estimate_a_eval_scratch(w, h, want_map).ok_or_else(|| error(ErrorKind::Resource))?
        };
        let out_bytes = owned_output_bytes(pixels, want_map, query.delivery());
        let px_per_ms = if self.reference.b_ref.is_some() {
            250_000
        } else {
            90_000
        };
        let wall = pixels.div_ceil(px_per_ms).max(1);
        Ok(ResourcePlan::cpu(OperationKind::WarmEvaluate)
            .with_bound_scope(BoundScope::MetricOwned)
            .with_eval_scratch(MemoryFootprint::host_only(conservative_amount(scratch)))
            .with_output(MemoryFootprint::host_only(MemoryAmount::exact(out_bytes)))
            .with_wall_ms(wall)
            .with_cpu_ms(wall)
            .with_threading(ThreadingInformation::SERIAL)
            .with_concurrency(query_concurrency(query)))
    }
    fn evaluate(
        &mut self,
        candidate: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Output> {
        let result = self.run(candidate, opts)?;
        Ok(ZenpsyEvaluation {
            result,
            map: self.map(opts).to_vec(),
            size: candidate.size(),
        })
    }
    fn with_evaluation(
        &mut self,
        candidate: &FrameView<'_>,
        opts: EvalOpts<'_>,
        consumer: &mut dyn FnMut(&EvaluationRef<'_>) -> MetricResult<()>,
    ) -> MetricResult<()> {
        let score = self.run_score(candidate, opts)?;
        consumer(&EvaluationRef::new(&BorrowedEvaluation {
            score,
            map: self.map(opts),
            size: candidate.size(),
        }))
    }
}
impl PrepareRegion for ZenpsyReference {
    type Region<'a> = ZenpsyRegion<'a>;
    fn region_memory(&self, _w: u32, _h: u32) -> Option<ReferenceMemory> {
        Some(ReferenceMemory::new(0, None))
    }
    fn plan_region(
        &self,
        region: zp::PixelRect,
        query: &ResourceQuery<'_>,
    ) -> MetricResult<ResourcePlan> {
        let warm = self
            .reference
            .b_ref
            .as_deref()
            .ok_or_else(|| error(ErrorKind::UnsupportedRequest))?;
        let reg_spec = query
            .reference()
            .clone()
            .with_size(region.width, region.height);
        let _ = validate_plan_query(
            &self.factory,
            &reg_spec,
            &query.with_reference_spec(reg_spec.clone()),
        )?;
        warm.region((
            region.x as usize,
            region.y as usize,
            region.width as usize,
            region.height as usize,
        ))
        .map_err(|e| {
            if e == ZensimError::InvalidRegion {
                error(ErrorKind::UnsupportedRequest)
            } else {
                native(e)
            }
        })?;
        // Borrows parent B moments zero-copy: zero prepare peak and zero retained state.
        Ok(ResourcePlan::cpu(OperationKind::PrepareRegion { region })
            .with_bound_scope(BoundScope::MetricOwned)
            .with_prepare_peak(MemoryFootprint::zero())
            .with_retained(MemoryFootprint::zero())
            .with_threading(ThreadingInformation::SERIAL))
    }
    fn warm_region<'a>(
        &'a self,
        r: zp::PixelRect,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Region<'a>> {
        let z = self.factory.configured(opts)?;
        crate::metric::check_within_max_pixels(r.width as usize, r.height as usize, z.max_pixels())
            .map_err(native)?;
        let warm = self
            .reference
            .b_ref
            .as_deref()
            .ok_or_else(|| error(ErrorKind::UnsupportedRequest))?;
        let view = crate::progress::stage(opts.pulse(), "borrow parent region", 1, |p| {
            let mut pace = how_far::Paced::new(p, 1);
            pace.check()?;
            let view = warm.region((
                r.x as usize,
                r.y as usize,
                r.width as usize,
                r.height as usize,
            ))?;
            pace.step(1)?;
            pace.finish()?;
            Ok(view)
        })
        .map_err(|e| {
            if e == ZensimError::InvalidRegion {
                error(ErrorKind::UnsupportedRequest)
            } else {
                native(e)
            }
        })?;
        opts.checkpoint()?;
        Ok(ZenpsyRegion {
            factory: self.factory.clone(),
            rect: r,
            view,
            scratch: ZensimScratch::new(),
        })
    }
}
impl ZenpsyRegion<'_> {
    fn run(&mut self, candidate: &FrameView<'_>, opts: EvalOpts<'_>) -> MetricResult<ZensimResult> {
        let z = self.factory.configured(opts)?;
        let source = Source::new(candidate, self.factory.hdr, opts)?;
        crate::metric::check_within_max_pixels(source.width(), source.height(), z.max_pixels())
            .map_err(native)?;
        let result = crate::moments2::compute_b_view_pulse(
            &z,
            &self.view,
            &source,
            &mut self.scratch.b_scratch,
            opts.diagnostics(),
            opts.pulse(),
        )
        .map_err(native)?;
        opts.checkpoint()?;
        Ok(result)
    }
    fn run_score(&mut self, candidate: &FrameView<'_>, opts: EvalOpts<'_>) -> MetricResult<f64> {
        let z = self.factory.configured(opts)?;
        let source = Source::new(candidate, self.factory.hdr, opts)?;
        crate::metric::check_within_max_pixels(source.width(), source.height(), z.max_pixels())
            .map_err(native)?;
        let score = crate::moments2::compute_b_view_score_pulse(
            &z,
            &self.view,
            &source,
            &mut self.scratch.b_scratch,
            opts.diagnostics(),
            opts.pulse(),
        )
        .map_err(native)?;
        opts.checkpoint()?;
        Ok(score)
    }
    fn map(&self, opts: EvalOpts<'_>) -> &[f32] {
        if opts.diagnostics() {
            &self.scratch.b_scratch.diffmap
        } else {
            &[]
        }
    }
}
impl WarmReference for ZenpsyRegion<'_> {
    type Output = ZenpsyEvaluation;
    fn is_deterministic(&self) -> bool {
        true
    }
    fn release_scratch(&mut self) {
        self.scratch = ZensimScratch::new();
    }
    fn plan_eval(&self, query: &ResourceQuery<'_>) -> MetricResult<ResourcePlan> {
        let cand = query.effective_candidate();
        let (w, h, pixels, want_map) = validate_plan_query(&self.factory, cand, query)?;
        let (rw, rh) = (u64::from(self.rect.width), u64::from(self.rect.height));
        if (w, h) != (rw, rh) {
            return Err(error(ErrorKind::DimensionMismatch));
        }
        let scratch =
            estimate_b_eval_scratch(w, h, want_map).ok_or_else(|| error(ErrorKind::Resource))?;
        let out_bytes = owned_output_bytes(pixels, want_map, query.delivery());
        let wall = pixels.div_ceil(250_000).max(1);
        Ok(
            ResourcePlan::cpu(OperationKind::WarmRegionEvaluate { region: self.rect })
                .with_bound_scope(BoundScope::MetricOwned)
                .with_eval_scratch(MemoryFootprint::host_only(conservative_amount(scratch)))
                .with_output(MemoryFootprint::host_only(MemoryAmount::exact(out_bytes)))
                .with_wall_ms(wall)
                .with_cpu_ms(wall)
                .with_threading(ThreadingInformation::SERIAL)
                .with_concurrency(query_concurrency(query)),
        )
    }
    fn evaluate(
        &mut self,
        candidate: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Output> {
        let result = self.run(candidate, opts)?;
        Ok(ZenpsyEvaluation {
            result,
            map: self.map(opts).to_vec(),
            size: candidate.size(),
        })
    }
    fn with_evaluation(
        &mut self,
        candidate: &FrameView<'_>,
        opts: EvalOpts<'_>,
        consumer: &mut dyn FnMut(&EvaluationRef<'_>) -> MetricResult<()>,
    ) -> MetricResult<()> {
        let score = self.run_score(candidate, opts)?;
        consumer(&EvaluationRef::new(&BorrowedEvaluation {
            score,
            map: self.map(opts),
            size: candidate.size(),
        }))
    }
}
// Zensim itself is the SDR convenience factory. Explicit HDR display conditions
// live on ZenpsyMetric rather than being inferred from transfer tags.
impl Metric for Zensim {
    type Output = ZenpsyEvaluation;
    fn id(&self) -> MetricId {
        ZenpsyMetric::from(self.clone()).id()
    }
    fn score_specs(&self) -> &[ScoreSpec] {
        core::slice::from_ref(&SCORE)
    }
    fn map_specs(&self) -> &[ScoreSpec] {
        core::slice::from_ref(&MAP)
    }
    fn min_size(&self) -> Option<(u32, u32)> {
        Some((1, 1))
    }
    fn plan_resources(&self, query: &ResourceQuery<'_>) -> MetricResult<ResourcePlan> {
        ZenpsyMetric::from(self.clone()).plan_resources(query)
    }
    fn evaluate(
        &mut self,
        r: &FrameView<'_>,
        c: &FrameView<'_>,
        o: EvalOpts<'_>,
    ) -> MetricResult<Self::Output> {
        ZenpsyMetric::from(self.clone()).evaluate(r, c, o)
    }
}
impl PrepareReference for Zensim {
    type Prepared = ZenpsyReference;
    fn reference_memory(&self, w: u32, h: u32) -> Option<ReferenceMemory> {
        ZenpsyMetric::from(self.clone()).reference_memory(w, h)
    }
    fn plan_prepare(&self, query: &ResourceQuery<'_>) -> MetricResult<ResourcePlan> {
        ZenpsyMetric::from(self.clone()).plan_prepare(query)
    }
    fn warm_reference(&self, r: &FrameView<'_>, o: EvalOpts<'_>) -> MetricResult<Self::Prepared> {
        ZenpsyMetric::from(self.clone()).warm_reference(r, o)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    fn rgb(data: &[[u8; 3]], w: u32, h: u32) -> FrameView<'_> {
        FrameView::Packed(
            zp::PixelView::new(
                bytemuck::cast_slice(data),
                w,
                h,
                w as usize * 3,
                &zp::formats::RGB8_SRGB,
            )
            .unwrap(),
        )
    }
    fn f32_frame<'a>(
        data: &'a [[f32; 3]],
        w: u32,
        h: u32,
        format: &'a zp::PixelFormat,
    ) -> FrameView<'a> {
        FrameView::Packed(
            zp::PixelView::new(bytemuck::cast_slice(data), w, h, w as usize * 12, format).unwrap(),
        )
    }
    fn color(primaries: zp::Primaries, transfer: zp::Transfer) -> zp::ColorSpace {
        zp::ColorSpace::rgb_full(primaries, transfer)
    }
    fn planar<'a>(
        planes: &'a [Vec<f32>; 3],
        strides: [usize; 3],
        w: u32,
        h: u32,
        color: zp::ColorSpace,
    ) -> FrameView<'a> {
        let views = core::array::from_fn::<_, 3, _>(|c| {
            zp::PlaneView::from_samples_strided(
                &planes[c],
                w,
                h,
                zp::SampleStride(strides[c]),
                zp::PlaneFormat::new(
                    [zp::PlaneRole::R, zp::PlaneRole::G, zp::PlaneRole::B][c],
                    zp::SampleType::F32,
                ),
            )
            .unwrap()
        });
        FrameView::Planar(zp::PlanarView::new(w, h, &views).unwrap().with_color(color))
    }
    fn kind<T>(r: MetricResult<T>) -> ErrorKind {
        match r {
            Err(e) => e.error().kind(),
            Ok(_) => panic!("expected refusal"),
        }
    }
    #[test]
    fn sdr_native_scores_maps_owned_cache_and_scratch_lending() {
        for profile in [ZensimProfile::A, ZensimProfile::B] {
            let a: Vec<_> = (0..64 * 64)
                .map(|i| [(i % 251) as u8, (i * 7 % 253) as u8, (i * 19 % 255) as u8])
                .collect();
            let b: Vec<_> = a
                .iter()
                .map(|p| [p[0] & !3, p[1].saturating_add(2), p[2]])
                .collect();
            let z = Zensim::new(profile).with_parallel(false);
            let baseline = z
                .compute(
                    &crate::RgbSlice::new(&a, 64, 64),
                    &crate::RgbSlice::new(&b, 64, 64),
                )
                .unwrap();
            let reference = rgb(&a, 64, 64);
            let candidate = rgb(&b, 64, 64);
            let metric = ZenpsyMetric::new(profile);
            let mut warm = metric.warm_reference(&reference, EvalOpts::new()).unwrap();
            assert!(warm.is_deterministic());
            assert_eq!(
                metric.reference_memory(64, 64).unwrap().persistent_bytes,
                warm.persistent_bytes()
            );
            let owned = warm.evaluate(&candidate, EvalOpts::new()).unwrap();
            assert_eq!(baseline.score().to_bits(), owned.result.score().to_bits());
            assert_eq!(owned.maps().count(), 0);
            assert_eq!(warm.scratch.b_scratch.diffmap.capacity(), 0);
            let request = EvalOpts::new()
                .with_map(MAP_KEY)
                .with_max_threads(core::num::NonZeroUsize::new(1).unwrap());
            let native_pre = z
                .precompute_reference(&crate::RgbSlice::new(&a, 64, 64))
                .unwrap();
            let native_map = z
                .compute_with_ref_and_diffmap(
                    &native_pre,
                    &crate::RgbSlice::new(&b, 64, 64),
                    crate::DiffmapOptions::default(),
                )
                .unwrap();
            let mut ptr = core::ptr::null();
            let mut calls = 0;
            warm.with_evaluation(&candidate, request, &mut |view| {
                calls += 1;
                let map = view.map(MAP_KEY).unwrap();
                ptr = map.f32_row(0).unwrap().as_ptr();
                for y in 0..64 {
                    assert_eq!(
                        map.f32_row(y).unwrap(),
                        &native_map.diffmap()[y as usize * 64..(y as usize + 1) * 64]
                    );
                }
                Ok(())
            })
            .unwrap();
            assert_eq!(calls, 1);
            if profile == ZensimProfile::B {
                assert_eq!(ptr, warm.scratch.b_scratch.diffmap.as_ptr());
            }
            warm.with_evaluation(&candidate, request, &mut |view| {
                if profile == ZensimProfile::B {
                    assert_eq!(ptr, view.map(MAP_KEY).unwrap().f32_row(0).unwrap().as_ptr());
                }
                Ok(())
            })
            .unwrap();
            let err = warm
                .with_evaluation(&candidate, request, &mut |_| {
                    Err(error(ErrorKind::Degenerate))
                })
                .unwrap_err();
            assert_eq!(err.error().kind(), ErrorKind::Degenerate);
            let score_only = warm.evaluate(&candidate, EvalOpts::new()).unwrap();
            assert_eq!(score_only.maps().count(), 0);
            warm.release_scratch();
            assert_eq!(warm.scratch.b_scratch.diffmap.capacity(), 0);
            assert_eq!(warm.map.capacity(), 0);
            drop(reference);
            drop(a);
            drop(metric);
            assert_eq!(
                warm.evaluate(&candidate, EvalOpts::new())
                    .unwrap()
                    .result
                    .score()
                    .to_bits(),
                baseline.score().to_bits()
            );
        }
    }
    #[test]
    fn both_profiles_native_hdr_and_linear_planar_packed_match() {
        let (w, h) = (65u32, 63u32);
        for profile in [ZensimProfile::A, ZensimProfile::B] {
            for (prim, zprim) in [
                (zp::Primaries::Bt709, ColorPrimaries::Srgb),
                (zp::Primaries::DisplayP3, ColorPrimaries::DisplayP3),
                (zp::Primaries::Bt2020, ColorPrimaries::Bt2020),
            ] {
                for (hdr, transfer) in [
                    (None, zp::Transfer::Linear),
                    (Some(HdrEncoding::Linear), zp::Transfer::Linear),
                    (
                        Some(HdrEncoding::Pq { peak_nits: 1000.0 }),
                        zp::Transfer::Pq,
                    ),
                    (
                        Some(HdrEncoding::Hlg {
                            peak_nits: 1000.0,
                            ambient_lux: 5.0,
                        }),
                        zp::Transfer::Hlg(zp::HlgMode::Scene),
                    ),
                ] {
                    let scale = if hdr == Some(HdrEncoding::Linear) {
                        1100.0
                    } else {
                        1.0
                    };
                    let a: Vec<[f32; 3]> = (0..(w * h) as usize)
                        .map(|i| {
                            core::array::from_fn(|c| {
                                scale * ((i * 173 + c * 97) % 997) as f32 / 997.0
                            })
                        })
                        .collect();
                    let b: Vec<[f32; 3]> = a.iter().map(|p| p.map(|v| v * 0.98)).collect();
                    let rgba_a: Vec<_> = a.iter().map(|p| [p[0], p[1], p[2], 1.0]).collect();
                    let rgba_b: Vec<_> = b.iter().map(|p| [p[0], p[1], p[2], 1.0]).collect();
                    fn pack(
                        p: &[[f32; 4]],
                        w: u32,
                        h: u32,
                        prim: ColorPrimaries,
                    ) -> crate::StridedBytes<'_> {
                        crate::StridedBytes::try_with_alpha_mode(
                            bytemuck::cast_slice(p),
                            w as usize,
                            h as usize,
                            w as usize * 16,
                            PixelFormat::LinearF32Rgba,
                            AlphaMode::Opaque,
                        )
                        .unwrap()
                        .with_color_primaries(prim)
                    }
                    let z = Zensim::new(profile).with_parallel(false);
                    let baseline = if let Some(enc) = hdr {
                        z.compute_hdr(
                            &pack(&rgba_a, w, h, zprim),
                            &pack(&rgba_b, w, h, zprim),
                            enc,
                        )
                        .unwrap()
                    } else {
                        z.compute(&pack(&rgba_a, w, h, zprim), &pack(&rgba_b, w, h, zprim))
                            .unwrap()
                    };
                    let col = color(prim, transfer);
                    let format =
                        zp::PixelFormat::new(zp::SampleLayout::RGBF32, col.clone()).unwrap();
                    let packed_a = f32_frame(&a, w, h, &format);
                    let packed_b = f32_frame(&b, w, h, &format);
                    let strides = [w as usize + 1, w as usize + 7, w as usize + 13];
                    let planes = |data: &[[f32; 3]]| {
                        core::array::from_fn(|c| {
                            let mut out =
                                vec![f32::NAN; (h as usize - 1) * strides[c] + w as usize];
                            for y in 0..h as usize {
                                for x in 0..w as usize {
                                    out[y * strides[c] + x] = data[y * w as usize + x][c];
                                }
                            }
                            out
                        })
                    };
                    let pa = planes(&a);
                    let pb = planes(&b);
                    let planar_a = planar(&pa, strides, w, h, col.clone());
                    let planar_b = planar(&pb, strides, w, h, col);
                    let mut metric = ZenpsyMetric::new(profile);
                    if let Some(enc) = hdr {
                        metric = metric.with_hdr(enc);
                    }
                    for (r, c) in [(&packed_a, &packed_b), (&planar_a, &planar_b)] {
                        let mut warm = api::prepare_reference(&metric, r, EvalOpts::new()).unwrap();
                        let out = warm.score(c, EvalOpts::new()).unwrap();
                        assert_eq!(
                            out.result.score().to_bits(),
                            baseline.score().to_bits(),
                            "{profile:?} {prim:?} {hdr:?}"
                        );
                        let mapped = warm.score(c, EvalOpts::new().with_native_map()).unwrap();
                        assert_eq!(mapped.maps().count(), 1);
                        assert_eq!(
                            mapped.result.score().to_bits(),
                            out.result.score().to_bits()
                        );
                    }
                }
            }
        }
    }
    struct StopAfter {
        checks: AtomicUsize,
        after: usize,
    }
    impl enough::Stop for StopAfter {
        fn check(&self) -> Result<(), enough::StopReason> {
            if self.checks.fetch_add(1, Ordering::Relaxed) >= self.after {
                Err(enough::StopReason::Cancelled)
            } else {
                Ok(())
            }
        }
    }
    #[test]
    fn controls_orientation_metadata_and_failure_recovery() {
        let a = vec![[120u8, 130, 140]; 64 * 64];
        let candidate = rgb(&a, 64, 64);
        let factory = ZenpsyMetric::default();
        let mut warm = factory.warm_reference(&candidate, EvalOpts::new()).unwrap();
        assert_eq!(
            kind(warm.evaluate(&candidate, EvalOpts::new().with_map("unknown"))),
            ErrorKind::NoMap
        );
        assert_eq!(
            kind(warm.evaluate(&candidate, EvalOpts::new().with_max_pixels(4095))),
            ErrorKind::Resource
        );
        let pulse = api::how_far::StopOnly::new(StopAfter {
            checks: AtomicUsize::new(0),
            after: 2,
        });
        assert!(matches!(
            kind(warm.evaluate(&candidate, EvalOpts::new().with_pulse(&pulse))),
            ErrorKind::Stopped(_)
        ));
        assert!(warm.evaluate(&candidate, EvalOpts::new()).is_ok());
        for exif in 2..=8 {
            let FrameView::Packed(p) = &candidate else {
                unreachable!()
            };
            let p = p
                .clone()
                .with_orientation(zp::Orientation::from_exif(exif).unwrap());
            assert_eq!(
                kind(factory.warm_reference(&FrameView::Packed(p), EvalOpts::new())),
                ErrorKind::UnsupportedInput
            );
            let planes = [vec![0.5; 64 * 64], vec![0.6; 64 * 64], vec![0.7; 64 * 64]];
            let f = planar(&planes, [64; 3], 64, 64, zp::ColorSpace::LINEAR_SRGB);
            let FrameView::Planar(p) = f else {
                unreachable!()
            };
            let p = p.with_orientation(zp::Orientation::from_exif(exif).unwrap());
            assert_eq!(
                kind(factory.warm_reference(&FrameView::Planar(p), EvalOpts::new())),
                ErrorKind::UnsupportedInput
            );
        }
        let bad = vec![[f32::NAN, 0.0, 0.0]; 64 * 64];
        let f = f32_frame(&bad, 64, 64, &zp::formats::RGBF32_LINEAR);
        assert_eq!(
            kind(factory.warm_reference(&f, EvalOpts::new())),
            ErrorKind::InvalidInput
        );
        let f = ZenpsyMetric::default().with_hdr(HdrEncoding::Linear);
        assert_eq!(
            kind(f.warm_reference(&candidate, EvalOpts::new())),
            ErrorKind::UnsupportedInput
        );
    }
    #[test]
    fn prepared_regions_borrow_parent_and_lend_retained_map() {
        let input: Vec<_> = (0..128 * 96)
            .map(|i| [(i % 251) as u8, (i * 7 % 253) as u8, (i * 19 % 255) as u8])
            .collect();
        let factory = ZenpsyMetric::default();
        let warm = factory
            .warm_reference(&rgb(&input, 128, 96), EvalOpts::new())
            .unwrap();
        drop(input);
        drop(factory);
        assert_eq!(warm.region_memory(64, 64).unwrap().persistent_bytes, 0);
        assert_eq!(
            kind(warm.warm_region(zp::PixelRect::new(1, 0, 64, 64), EvalOpts::new())),
            ErrorKind::UnsupportedRequest
        );
        assert_eq!(
            kind(warm.warm_region(zp::PixelRect::new(80, 0, 64, 64), EvalOpts::new())),
            ErrorKind::DimensionMismatch
        );
        let candidate = vec![[100u8, 110, 120]; 64 * 64];
        let candidate = rgb(&candidate, 64, 64);
        let mut region = warm
            .warm_region(zp::PixelRect::new(8, 8, 64, 64), EvalOpts::new())
            .unwrap();
        let expected = region
            .evaluate(&candidate, EvalOpts::new())
            .unwrap()
            .result
            .score()
            .to_bits();
        let request = EvalOpts::new().with_native_map();
        let mut ptr = core::ptr::null();
        region
            .with_evaluation(&candidate, request, &mut |view| {
                assert_eq!(view.primary_score().unwrap().value.to_bits(), expected);
                ptr = view.map(MAP_KEY).unwrap().f32_row(0).unwrap().as_ptr();
                Ok(())
            })
            .unwrap();
        assert_eq!(ptr, region.scratch.b_scratch.diffmap.as_ptr());
        std::thread::scope(|scope| {
            let jobs: Vec<_> = (0..3)
                .map(|_| {
                    let warm = &warm;
                    let candidate = &candidate;
                    scope.spawn(move || {
                        let mut region = warm
                            .warm_region(zp::PixelRect::new(8, 8, 64, 64), EvalOpts::new())
                            .unwrap();
                        region
                            .evaluate(candidate, EvalOpts::new())
                            .unwrap()
                            .result
                            .score()
                            .to_bits()
                    })
                })
                .collect();
            for job in jobs {
                assert_eq!(job.join().unwrap(), expected);
            }
        });
    }

    #[test]
    fn warm_b_and_region_steady_state_allocate_zero() {
        let (w, h) = (128u32, 96u32);
        let a: Vec<_> = (0..(w * h) as usize)
            .map(|i| [(i % 251) as u8, (i * 7 % 253) as u8, (i * 19 % 255) as u8])
            .collect();
        let b: Vec<_> = a
            .iter()
            .map(|p| [p[0] & !3, p[1].saturating_add(2), p[2]])
            .collect();
        let ref_rgb = rgb(&a, w, h);
        let cand_rgb = rgb(&b, w, h);

        let metric = ZenpsyMetric::new(ZensimProfile::B);
        let mut warm = metric.warm_reference(&ref_rgb, EvalOpts::new()).unwrap();
        let score_opts = EvalOpts::new();
        let map_opts = EvalOpts::new().with_map(MAP_KEY);

        // Warm up scratch buffers (score-only and map).
        warm.with_evaluation(&cand_rgb, map_opts, &mut |_| Ok(()))
            .unwrap();

        let score_only = allocation_counter::measure(|| {
            warm.with_evaluation(&cand_rgb, score_opts, &mut |ev| {
                assert!(ev.primary_score().unwrap().value.is_finite());
                assert!(ev.map(MAP_KEY).is_none());
                Ok(())
            })
            .unwrap();
        });
        assert_eq!(
            score_only.count_total, 0,
            "warm Zensim-B RGB8 score-only allocated {:?}",
            score_only
        );

        let with_map = allocation_counter::measure(|| {
            warm.with_evaluation(&cand_rgb, map_opts, &mut |ev| {
                let m = ev.map(MAP_KEY).unwrap();
                assert_eq!(m.f32_row(0).unwrap().len(), w as usize);
                Ok(())
            })
            .unwrap();
        });
        assert_eq!(
            with_map.count_total, 0,
            "warm Zensim-B RGB8 with_evaluation(diffmap) allocated {:?}",
            with_map
        );

        // Borrowed parent region (64x64 aligned at 8,8) score-only + diffmap.
        let sub_b: Vec<_> = (0..64 * 64)
            .map(|i| [(i % 241) as u8, (i * 5 % 251) as u8, (i * 11 % 253) as u8])
            .collect();
        let cand_sub = rgb(&sub_b, 64, 64);
        let mut region = warm
            .warm_region(zp::PixelRect::new(8, 8, 64, 64), EvalOpts::new())
            .unwrap();
        region
            .with_evaluation(&cand_sub, map_opts, &mut |_| Ok(()))
            .unwrap();

        let region_score = allocation_counter::measure(|| {
            region
                .with_evaluation(&cand_sub, score_opts, &mut |ev| {
                    assert!(ev.primary_score().unwrap().value.is_finite());
                    Ok(())
                })
                .unwrap();
        });
        assert_eq!(
            region_score.count_total, 0,
            "warm Zensim-B region score-only allocated {:?}",
            region_score
        );

        let region_map = allocation_counter::measure(|| {
            region
                .with_evaluation(&cand_sub, map_opts, &mut |ev| {
                    assert_eq!(ev.map(MAP_KEY).unwrap().f32_row(0).unwrap().len(), 64);
                    Ok(())
                })
                .unwrap();
        });
        assert_eq!(
            region_map.count_total, 0,
            "warm Zensim-B region with_evaluation(diffmap) allocated {:?}",
            region_map
        );

        // Independently-strided planar F32 with NaN padding.
        let strides = [w as usize + 3, w as usize + 9, w as usize + 17];
        let make_planes = |src: &[[u8; 3]]| -> [Vec<f32>; 3] {
            core::array::from_fn(|c| {
                let mut out = vec![f32::NAN; (h as usize - 1) * strides[c] + w as usize];
                for y in 0..h as usize {
                    for x in 0..w as usize {
                        out[y * strides[c] + x] = src[y * w as usize + x][c] as f32 / 255.0;
                    }
                }
                out
            })
        };
        let pa = make_planes(&a);
        let pb = make_planes(&b);
        let ref_planar = planar(&pa, strides, w, h, zp::ColorSpace::LINEAR_SRGB);
        let cand_planar = planar(&pb, strides, w, h, zp::ColorSpace::LINEAR_SRGB);
        let mut warm_planar = metric.warm_reference(&ref_planar, EvalOpts::new()).unwrap();
        warm_planar
            .with_evaluation(&cand_planar, map_opts, &mut |_| Ok(()))
            .unwrap();

        let planar_map = allocation_counter::measure(|| {
            warm_planar
                .with_evaluation(&cand_planar, map_opts, &mut |ev| {
                    assert_eq!(
                        ev.map(MAP_KEY).unwrap().f32_row(0).unwrap().len(),
                        w as usize
                    );
                    Ok(())
                })
                .unwrap();
        });
        assert_eq!(
            planar_map.count_total, 0,
            "warm Zensim-B planar strided with_evaluation(diffmap) allocated {:?}",
            planar_map
        );
    }
}
