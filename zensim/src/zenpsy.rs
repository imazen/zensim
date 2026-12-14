//! Native zenpsy adapter. HDR display conditions are explicit factory configuration.
//! Supports full-frame owned reference preparation for [`ZensimProfile::A`].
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
static SCORE: ScoreSpec = ScoreSpec::new(SCORE_KEY, Direction::Higher)
    .with_perfect(100.0)
    .with_scale(ScoreScale::Psychophysical);
const MAP_SPEC: ScoreSpec = ScoreSpec::new(MAP_KEY, Direction::Lower)
    .with_perfect(0.0)
    .with_scale(ScoreScale::LinearEnergy)
    .with_map_normalization(MapNormalization::Density)
    .with_spatial_pooling(SpatialPooling::Mean);
const DETAIL_LOSS_MAP: ScoreSpec = ScoreSpec::new(DIAGNOSTIC_DETAIL_LOSS_KEY, Direction::Lower)
    .with_perfect(0.0)
    .with_map_normalization(MapNormalization::DiagnosticField);
const ARTIFACT_MAP: ScoreSpec = ScoreSpec::new(DIAGNOSTIC_ARTIFACT_KEY, Direction::Lower)
    .with_perfect(0.0)
    .with_map_normalization(MapNormalization::DiagnosticField);
static A_MAPS: [ScoreSpec; 3] = [MAP_SPEC, DETAIL_LOSS_MAP, ARTIFACT_MAP];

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

/// Configured native metric. Defaults to [`ZensimProfile::A`], SDR.
#[derive(Clone, Debug)]
pub struct ZenpsyMetric {
    metric: Zensim,
    hdr: Option<HdrEncoding>,
    diffmap_options: Option<crate::DiffmapOptions>,
}
impl Default for ZenpsyMetric {
    fn default() -> Self {
        Self::new(ZensimProfile::A)
    }
}
impl From<Zensim> for ZenpsyMetric {
    fn from(metric: Zensim) -> Self {
        Self {
            metric,
            hdr: None,
            diffmap_options: None,
        }
    }
}
impl ZenpsyMetric {
    /// Select a profile (`ZensimProfile::A`). Other profiles are refused during preparation.
    pub fn new(profile: ZensimProfile) -> Self {
        Self::from(Zensim::new(profile))
    }
    /// Override spatial diffmap weighting and post-processing options.
    pub fn with_diffmap_options(mut self, options: crate::DiffmapOptions) -> Self {
        self.diffmap_options = Some(options);
        self
    }
    /// Calibrated RDO steering preset with contrast masking and sqrt compression.
    pub fn for_rdo(profile: ZensimProfile) -> Self {
        let is_a = profile == ZensimProfile::A;
        Self::new(profile).with_diffmap_options(crate::DiffmapOptions {
            include_edge_mse: is_a,
            include_hf: is_a,
            masking_strength: Some(4.0),
            sqrt: true,
            ..Default::default()
        })
    }
    fn effective_diffmap_options(&self) -> crate::DiffmapOptions {
        self.diffmap_options.unwrap_or_default()
    }
    fn map_cfg(&self, opts: EvalOpts<'_>) -> Option<(crate::DiffmapOptions, bool)> {
        opts.diagnostics()
            .then(|| (self.effective_diffmap_options(), opts.skip_scores()))
    }
    fn profile_map_specs(_profile: ZensimProfile) -> &'static [ScoreSpec] {
        &A_MAPS
    }
    /// Declare absolute linear nits or an explicit PQ/HLG display model.
    /// Input transfer metadata must agree; no white anchor is inferred.
    pub fn with_hdr(mut self, encoding: HdrEncoding) -> Self {
        self.hdr = Some(encoding);
        self
    }
    fn effective_parallel(&self, opts: EvalOpts<'_>) -> bool {
        if !self.metric.parallel() {
            return false;
        }
        match opts.max_threads() {
            None => true,
            Some(n) => {
                #[cfg(feature = "threads")]
                {
                    n.get() > 1 && rayon::current_num_threads() <= n.get()
                }
                #[cfg(not(feature = "threads"))]
                {
                    let _ = n;
                    false
                }
            }
        }
    }
    fn configured(&self, opts: EvalOpts<'_>) -> MetricResult<Zensim> {
        opts.checkpoint()?;
        if self.metric.profile() != ZensimProfile::A {
            return Err(error(ErrorKind::UnsupportedRequest));
        }
        let allowed = Self::profile_map_specs(self.metric.profile())
            .iter()
            .map(ScoreSpec::key);
        validate_map_request(opts, allowed)?;
        if opts.skip_scores() && !opts.diagnostics() {
            return Err(error(ErrorKind::InvalidConfig));
        }
        // Honor Zensim::parallel() and EvalOpts::max_threads() as an advisory
        // ceiling without creating a thread pool or retaining caller controls.
        let mut z = self
            .metric
            .clone()
            .with_parallel(self.effective_parallel(opts));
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
    dir_maps: [Vec<f32>; 2],
    size: (u32, u32),
    emit_score: bool,
}
struct BorrowedEvaluation<'a> {
    score: Option<f64>,
    maps: [&'a [f32]; 3],
    size: (u32, u32),
}
fn maps<'a>(planes: [&'a [f32]; 3], size: (u32, u32)) -> impl Iterator<Item = MapView<'a>> {
    A_MAPS
        .iter()
        .zip(planes)
        .filter(|(_, v)| !v.is_empty())
        .map(move |(s, v)| MapView::from_f32(s, v, size.0, size.1).expect("native map geometry"))
}
impl Evaluation for ZenpsyEvaluation {
    fn scores(&self) -> impl Iterator<Item = Score<'_>> {
        self.emit_score
            .then(|| Score::new(&SCORE, self.result.score()))
            .into_iter()
    }
    fn maps(&self) -> impl Iterator<Item = MapView<'_>> {
        maps([&self.map, &self.dir_maps[0], &self.dir_maps[1]], self.size)
    }
}
impl Evaluation for BorrowedEvaluation<'_> {
    fn scores(&self) -> impl Iterator<Item = Score<'_>> {
        self.score.map(|v| Score::new(&SCORE, v)).into_iter()
    }
    fn maps(&self) -> impl Iterator<Item = MapView<'_>> {
        maps(self.maps, self.size)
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
    dir_maps: [Vec<f32>; 2],
}

// Closed-form resource planning constants (allocation-free; never parses bakes).
const MAX_DIM: u32 = 1 << 24;
const A_FEATURES_BYTES: u64 = 720 * core::mem::size_of::<f64>() as u64;
// Process-wide OnceLock parsed bake + metadata caches (`cached_profile_model` +
// `cached_bake_metadata`).
const A_MODEL_ONCE_EST: u64 = 796 * 1024;
const A_MODEL_ONCE_BND: u64 = 832 * 1024;
// Per-instance `BakeScorer` heap footprint (Predictor activations + dense layout + inputs).
const A_SCORER_HEAP_EST: u64 = 12_288;
const A_SCORER_HEAP_BND: u64 = 16_384;
// Wall-time nanoseconds per pixel for `ComputeEstimate` (informational).
const A_PREP_NS_PER_PX: u64 = 3;
const A_EVAL_NS_PER_PX: u64 = 33;
const A_COLD_NS_PER_PX: u64 = 37;

struct SpecProps {
    srgb_u8: bool,
    need_gamut: bool,
}

fn validate_zensim_spec(spec: &FrameSpec, hdr: Option<HdrEncoding>) -> MetricResult<SpecProps> {
    let (w, h) = spec.size();
    if w == 0 || h == 0 {
        return Err(error(ErrorKind::InvalidInput));
    }
    if spec.orientation() != zp::Orientation::Identity {
        return Err(error(ErrorKind::UnsupportedInput));
    }
    let (color, srgb) = match spec.layout() {
        FrameLayoutSpec::Packed(fmt) => {
            if fmt.layout() != zp::SampleLayout::RGB8 && fmt.layout() != zp::SampleLayout::RGBF32 {
                return Err(error(ErrorKind::UnsupportedInput));
            }
            (fmt.color(), fmt.layout() == zp::SampleLayout::RGB8)
        }
        FrameLayoutSpec::Planar(p) => {
            let roles = [zp::PlaneRole::R, zp::PlaneRole::G, zp::PlaneRole::B];
            if p.planes().len() != 3
                || p.matrix_coefficients().is_some()
                || p.signal_range().is_some_and(|r| r != zp::SignalRange::Full)
                || p.alpha_mode().is_some_and(|a| a != zp::AlphaMode::None)
                || p.planes()
                    .iter()
                    .enumerate()
                    .any(|(i, pl)| *pl != zp::PlaneFormat::new(roles[i], zp::SampleType::F32))
            {
                return Err(error(ErrorKind::UnsupportedInput));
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
    if *range != zp::SignalRange::Full
        || *alpha != zp::AlphaMode::None
        || !matches!(
            primaries,
            zp::Primaries::Bt709 | zp::Primaries::DisplayP3 | zp::Primaries::Bt2020
        )
    {
        return Err(error(ErrorKind::UnsupportedInput));
    }
    let agrees = match hdr {
        None if srgb => *transfer == zp::Transfer::Srgb && diffuse_white.is_none(),
        None | Some(HdrEncoding::Linear) => {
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
    Ok(SpecProps {
        srgb_u8: srgb,
        need_gamut: *primaries != zp::Primaries::Bt709,
    })
}

fn check_map_request(query: &ResourceQuery<'_>) -> MetricResult<u64> {
    let allowed = &A_MAPS[..];
    match query.map_request() {
        MapRequest::None => Ok(0),
        MapRequest::Named("") => Err(error(ErrorKind::InvalidConfig)),
        MapRequest::Native => Ok(allowed.len() as u64),
        MapRequest::Named(k) if allowed.iter().any(|s| s.key() == k) => Ok(1),
        MapRequest::NamedSet(ks) => {
            if ks.is_empty() || ks.iter().any(|k| k.is_empty()) {
                return Err(error(ErrorKind::InvalidConfig));
            }
            if !ks.iter().all(|k| allowed.iter().any(|s| s.key() == *k)) {
                return Err(error(ErrorKind::NoMap));
            }
            Ok(allowed.iter().filter(|s| ks.contains(&s.key())).count() as u64)
        }
        _ => Err(error(ErrorKind::NoMap)),
    }
}

fn extra_map_scratch(w: usize, h: usize, count: u64, masking: bool) -> Option<u64> {
    let pw = crate::blur::pyramid_plane_stride(w.max(64)) as u64;
    let ph = h.max(64) as u64;
    let mask = if masking {
        (pw + 1).checked_mul(ph + 1)?.checked_mul(16)?
    } else {
        0
    };
    let extra = if count > 1 {
        pw.checked_mul(ph)?.checked_mul(12 * (count - 1))?
    } else {
        0
    };
    mask.checked_add(extra)
}

fn check_dims_and_limits(
    w: u32,
    h: u32,
    metric: &ZenpsyMetric,
    query: &ResourceQuery<'_>,
) -> MetricResult<u64> {
    if w == 0 || h == 0 {
        return Err(error(ErrorKind::InvalidInput));
    }
    if w > MAX_DIM || h > MAX_DIM {
        return Err(error(ErrorKind::Resource));
    }
    let px = u64::from(w)
        .checked_mul(u64::from(h))
        .ok_or_else(|| error(ErrorKind::Resource))?;
    let cap = match (metric.metric.max_pixels(), query.max_pixels()) {
        (Some(a), Some(b)) => Some((a as u64).min(b)),
        (Some(a), None) => Some(a as u64),
        (None, Some(b)) => Some(b),
        (None, None) => None,
    };
    if cap.is_some_and(|lim| px > lim) {
        return Err(error(ErrorKind::Resource));
    }
    Ok(px)
}

/// Allocation-free query of default thread-pool width without initializing Rayon.
fn default_pool_threads() -> usize {
    #[cfg(feature = "threads")]
    {
        std::thread::available_parallelism()
            .map(core::num::NonZeroUsize::get)
            .unwrap_or(1)
    }
    #[cfg(not(feature = "threads"))]
    {
        1
    }
}

/// Rayon global pool one-time heap footprint (`~7.5 KiB` per thread + fixed overhead).
fn rayon_pool_bytes(threads: usize) -> (u64, u64) {
    #[cfg(feature = "threads")]
    {
        if threads <= 1 {
            return (0, 0);
        }
        let t = threads as u64;
        let est = 4_096 + t * 7_500;
        let bnd = 16_384 + t * 9_216;
        (est, bnd)
    }
    #[cfg(not(feature = "threads"))]
    {
        let _ = threads;
        (0, 0)
    }
}

/// Resolve `(est_threads, bnd_threads)` honoring `effective_parallel`'s serial fallback.
fn resolve_threads(metric: &ZenpsyMetric, query: &ResourceQuery<'_>) -> (usize, usize) {
    if !cfg!(feature = "threads") || !metric.metric.parallel() {
        return (1, 1);
    }
    let pool_t = default_pool_threads();
    match query.max_threads() {
        None => (pool_t, pool_t),
        Some(n) => {
            let n = n.get();
            if n <= 1 {
                (1, 1)
            } else {
                // Default global pool runs parallel iff `pool_t <= n`; a custom
                // caller-installed pool may run with up to `n` threads.
                let est = if pool_t <= n { pool_t } else { 1 };
                (est, n)
            }
        }
    }
}

#[inline]
fn amount(est: u64, bnd: u64) -> MemoryAmount {
    if est == bnd {
        MemoryAmount::exact(est)
    } else {
        MemoryAmount::bounded(est, bnd)
    }
}

#[inline]
fn wall_ms(px: u64, ns_per_px: u64, threads: usize) -> u64 {
    let speedup = (threads.min(8) as u64).max(1);
    px.saturating_mul(ns_per_px) / speedup / 1_000_000
}

fn plan_zensim(
    metric: &ZenpsyMetric,
    op: OperationKind,
    query: &ResourceQuery<'_>,
    bound_size: Option<(u32, u32)>,
) -> MetricResult<ResourcePlan> {
    if metric.metric.profile() != ZensimProfile::A {
        return Err(error(ErrorKind::UnsupportedRequest));
    }
    let map_count = check_map_request(query)?;
    let want_map = map_count > 0;
    let masking = metric
        .effective_diffmap_options()
        .masking_strength
        .is_some();
    let lanes = query.concurrency().get().min(u32::MAX as usize) as u32;
    let delivery = query.delivery();
    let (est_t, bnd_t) = resolve_threads(metric, query);
    let pool_t = default_pool_threads();
    let (rayon_est, rayon_bnd) = if metric.metric.parallel() && bnd_t > 1 {
        rayon_pool_bytes(pool_t)
    } else {
        (0, 0)
    };

    match op {
        OperationKind::PrepareReference => {
            let r = query.reference();
            let props = validate_zensim_spec(r, metric.hdr)?;
            let px = check_dims_and_limits(r.width(), r.height(), metric, query)?;
            let (w, h) = (r.width() as usize, r.height() as usize);
            let ret = crate::feature_v2::plan::a_retained_heap_bytes(w, h)
                .ok_or_else(|| error(ErrorKind::Resource))?;
            let (prep_est, prep_bnd) = crate::feature_v2::plan::a_prepare_peak_bytes(
                w,
                h,
                est_t,
                bnd_t,
                props.srgb_u8,
                props.need_gamut,
            )
            .ok_or_else(|| error(ErrorKind::Resource))?;
            let ctx = amount(A_MODEL_ONCE_EST + rayon_est, A_MODEL_ONCE_BND + rayon_bnd);
            let scale_t = bnd_t.clamp(1, 16) as u16;
            Ok(ResourcePlan::modeled(op)
                .with_context_init(MemoryFootprint::host_only(ctx))
                .with_prepare_peak(MemoryFootprint::host_only(amount(prep_est, prep_bnd)))
                .with_retained(MemoryFootprint::host_only(MemoryAmount::exact(ret)))
                .with_wall_ms(wall_ms(px, A_PREP_NS_PER_PX, est_t))
                .with_max_scaling_threads(scale_t))
        }
        OperationKind::WarmEvaluate => {
            let c = query.effective_candidate();
            let props = validate_zensim_spec(c, metric.hdr)?;
            let px = check_dims_and_limits(c.width(), c.height(), metric, query)?;
            if let Some((bw, bh)) = bound_size
                && c.size() != (bw, bh)
            {
                return Err(error(ErrorKind::DimensionMismatch));
            }
            let (w, h) = (c.width() as usize, c.height() as usize);
            let map_bytes = px
                .checked_mul(4 * map_count)
                .ok_or_else(|| error(ErrorKind::Resource))?;
            let extra_dm = if want_map {
                extra_map_scratch(w, h, map_count, masking)
                    .ok_or_else(|| error(ErrorKind::Resource))?
            } else {
                0
            };

            let (est_s, bnd_s) = if want_map {
                let (e, b) = crate::feature_v2::plan::a_warm_diffmap_scratch_bytes(
                    w,
                    h,
                    est_t,
                    bnd_t,
                    props.srgb_u8,
                    props.need_gamut,
                    metric.hdr.is_some(),
                    A_SCORER_HEAP_BND,
                    A_FEATURES_BYTES,
                )
                .ok_or_else(|| error(ErrorKind::Resource))?;
                (e.saturating_add(extra_dm), b.saturating_add(extra_dm))
            } else {
                crate::feature_v2::plan::a_walk_total_bytes(
                    w,
                    h,
                    est_t,
                    bnd_t,
                    true,
                    props.srgb_u8,
                    props.need_gamut,
                    metric.hdr.is_some(),
                    A_SCORER_HEAP_EST,
                    A_FEATURES_BYTES,
                )
                .ok_or_else(|| error(ErrorKind::Resource))?
            };
            let out_bytes = if delivery == OutputDelivery::Lending {
                0
            } else {
                A_FEATURES_BYTES
                    .checked_add(map_bytes)
                    .ok_or_else(|| error(ErrorKind::Resource))?
            };
            let ctx = amount(A_MODEL_ONCE_EST + rayon_est, A_MODEL_ONCE_BND + rayon_bnd);
            let scale_t = bnd_t.clamp(1, 16) as u16;
            Ok(ResourcePlan::modeled(op)
                .with_context_init(MemoryFootprint::host_only(ctx))
                .with_eval_scratch(MemoryFootprint::host_only(amount(est_s, bnd_s)))
                .with_output(MemoryFootprint::host_only(MemoryAmount::exact(out_bytes)))
                .with_wall_ms(wall_ms(px, A_EVAL_NS_PER_PX, est_t))
                .with_max_scaling_threads(scale_t)
                .with_concurrency(lanes))
        }
        OperationKind::Evaluate => {
            let r = query.reference();
            let r_props = validate_zensim_spec(r, metric.hdr)?;
            let px = check_dims_and_limits(r.width(), r.height(), metric, query)?;
            let c_props = if let Some(cand) = query.candidate() {
                if cand.size() != r.size() {
                    return Err(error(ErrorKind::DimensionMismatch));
                }
                validate_zensim_spec(cand, metric.hdr)?
            } else {
                SpecProps {
                    srgb_u8: r_props.srgb_u8,
                    need_gamut: r_props.need_gamut,
                }
            };
            let (w, h) = (r.width() as usize, r.height() as usize);
            let map_bytes = px
                .checked_mul(4 * map_count)
                .ok_or_else(|| error(ErrorKind::Resource))?;
            let extra_dm = if want_map {
                extra_map_scratch(w, h, map_count, masking)
                    .ok_or_else(|| error(ErrorKind::Resource))?
            } else {
                0
            };

            let out_bytes = if delivery == OutputDelivery::Lending {
                0
            } else {
                A_FEATURES_BYTES
                    .checked_add(map_bytes)
                    .ok_or_else(|| error(ErrorKind::Resource))?
            };
            let (est_s, bnd_s) = if want_map || metric.hdr.is_some() {
                // Cold map or HDR Profile A falls back to `warm_reference` + `warm.evaluate`.
                let ret = crate::feature_v2::plan::a_retained_heap_bytes(w, h)
                    .ok_or_else(|| error(ErrorKind::Resource))?;
                let (prep_est, prep_bnd) = crate::feature_v2::plan::a_prepare_peak_bytes(
                    w,
                    h,
                    est_t,
                    bnd_t,
                    r_props.srgb_u8,
                    r_props.need_gamut,
                )
                .ok_or_else(|| error(ErrorKind::Resource))?;
                let (warm_est, warm_bnd) = if want_map {
                    let (e, b) = crate::feature_v2::plan::a_warm_diffmap_scratch_bytes(
                        w,
                        h,
                        est_t,
                        bnd_t,
                        c_props.srgb_u8,
                        c_props.need_gamut,
                        metric.hdr.is_some(),
                        A_SCORER_HEAP_BND,
                        A_FEATURES_BYTES,
                    )
                    .ok_or_else(|| error(ErrorKind::Resource))?;
                    (e.saturating_add(extra_dm), b.saturating_add(extra_dm))
                } else {
                    crate::feature_v2::plan::a_walk_total_bytes(
                        w,
                        h,
                        est_t,
                        bnd_t,
                        true,
                        c_props.srgb_u8,
                        c_props.need_gamut,
                        true,
                        A_SCORER_HEAP_EST,
                        A_FEATURES_BYTES,
                    )
                    .ok_or_else(|| error(ErrorKind::Resource))?
                };
                let est = prep_est.max(
                    ret.checked_add(warm_est)
                        .ok_or_else(|| error(ErrorKind::Resource))?,
                );
                let bnd = prep_bnd.max(
                    ret.checked_add(warm_bnd)
                        .ok_or_else(|| error(ErrorKind::Resource))?,
                );
                (est, bnd)
            } else {
                let srgb_u8 = r_props.srgb_u8 && c_props.srgb_u8;
                let need_gamut = r_props.need_gamut || c_props.need_gamut;
                let (tot_est, tot_bnd) = crate::feature_v2::plan::a_walk_total_bytes(
                    w,
                    h,
                    est_t,
                    bnd_t,
                    false,
                    srgb_u8,
                    need_gamut,
                    false,
                    A_SCORER_HEAP_EST,
                    A_FEATURES_BYTES,
                )
                .ok_or_else(|| error(ErrorKind::Resource))?;
                let est = tot_est.saturating_sub(out_bytes);
                let bnd = tot_bnd.saturating_sub(out_bytes).max(est);
                (est, bnd)
            };
            let ctx = amount(A_MODEL_ONCE_EST + rayon_est, A_MODEL_ONCE_BND + rayon_bnd);
            let scale_t = bnd_t.clamp(1, 16) as u16;
            Ok(ResourcePlan::modeled(op)
                .with_context_init(MemoryFootprint::host_only(ctx))
                .with_eval_scratch(MemoryFootprint::host_only(amount(est_s, bnd_s)))
                .with_output(MemoryFootprint::host_only(MemoryAmount::exact(out_bytes)))
                .with_wall_ms(wall_ms(px, A_COLD_NS_PER_PX, est_t))
                .with_max_scaling_threads(scale_t)
                .with_concurrency(lanes))
        }
        _ => Err(error(ErrorKind::UnsupportedRequest)),
    }
}

impl Metric for ZenpsyMetric {
    type Output = ZenpsyEvaluation;
    fn id(&self) -> MetricId {
        let id = MetricId::new("zensim", api::implementation!(1))
            .with_variant("a")
            .with_config("hdr", format!("{:?}", self.hdr));
        let steer = match (self.metric.profile(), self.diffmap_options) {
            (ZensimProfile::A, None) => Some(("616.14", "0.4766")),
            (ZensimProfile::A, Some(o))
                if o.include_edge_mse
                    && o.include_hf
                    && o.masking_strength == Some(4.0)
                    && o.sqrt =>
            {
                Some(("1625.90", "0.9979"))
            }
            _ => None,
        };
        match steer {
            Some((s, e)) => id
                .with_config("jxl.steering.scale", s)
                .with_config("jxl.steering.exponent", e)
                .with_config("jxl.steering.block_p_norm", "2.0"),
            None => id,
        }
    }
    fn score_specs(&self) -> &[ScoreSpec] {
        core::slice::from_ref(&SCORE)
    }
    fn map_specs(&self) -> &[ScoreSpec] {
        Self::profile_map_specs(self.metric.profile())
    }
    fn min_size(&self) -> Option<(u32, u32)> {
        Some((1, 1))
    }
    fn plan_resources(&self, query: &ResourceQuery<'_>) -> MetricResult<ResourcePlan> {
        plan_zensim(self, OperationKind::Evaluate, query, None)
    }
    fn evaluate(
        &mut self,
        reference: &FrameView<'_>,
        candidate: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Output> {
        if !opts.diagnostics() {
            let z = self.configured(opts)?;
            let src = Source::new(reference, self.hdr, opts)?;
            let dst = Source::new(candidate, self.hdr, opts)?;
            if src.frame.size() != dst.frame.size() {
                return Err(error(ErrorKind::DimensionMismatch));
            }
            if let Some(result) = z
                .compute_cold_pulse(&src, &dst, opts.pulse())
                .map_err(native)?
            {
                opts.checkpoint()?;
                return Ok(ZenpsyEvaluation {
                    result,
                    map: Vec::new(),
                    dir_maps: Default::default(),
                    size: src.frame.size(),
                    emit_score: true,
                });
            }
        }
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
        let mut w = crate::blur::pyramid_plane_stride(w.max(64) as usize) as u64;
        let mut h = h.max(64);
        for _ in 0..4 {
            bytes = bytes.checked_add(w.checked_mul(h)?.checked_mul(12)?)?;
            w = w.div_ceil(2);
            h = h.div_ceil(2);
        }
        bytes = bytes
            .checked_add(4 * core::mem::size_of::<crate::streaming::XybPyramidLevel>() as u64)?;
        Some(ReferenceMemory::new(bytes, None))
    }
    fn plan_prepare(&self, query: &ResourceQuery<'_>) -> MetricResult<ResourcePlan> {
        plan_zensim(self, OperationKind::PrepareReference, query, None)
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
            dir_maps: Default::default(),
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
                .sum::<usize>()) as u64
    }
    fn run(&mut self, candidate: &FrameView<'_>, opts: EvalOpts<'_>) -> MetricResult<ZensimResult> {
        let z = self.factory.configured(opts)?;
        let source = Source::new(candidate, self.factory.hdr, opts)?;
        crate::metric::validate_ref_match(&self.reference, &source).map_err(native)?;
        crate::metric::check_within_max_pixels(source.width(), source.height(), z.max_pixels())
            .map_err(native)?;
        let result = if let Some((dm_opts, skip)) = self.factory.map_cfg(opts) {
            let r = opts.map_request();
            let want = [
                r.wants_key(MAP_KEY),
                r.wants_key(DIAGNOSTIC_DETAIL_LOSS_KEY),
                r.wants_key(DIAGNOSTIC_ARTIFACT_KEY),
            ];
            let (result, [map, det, art]) = z
                .compute_with_ref_maps_pulse(
                    &self.reference,
                    &source,
                    dm_opts,
                    want,
                    skip,
                    opts.pulse(),
                )
                .map_err(native)?;
            self.map = map;
            self.dir_maps = [det, art];
            result
        } else {
            z.compute_with_ref_into_pulse(&self.reference, &source, &mut self.scratch, opts.pulse())
                .map_err(native)?
        };
        opts.checkpoint()?;
        Ok(result)
    }
    fn run_score(
        &mut self,
        candidate: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Option<f64>> {
        let skip = opts.skip_scores() && opts.diagnostics();
        Ok((!skip).then_some(self.run(candidate, opts)?.score()))
    }
    fn maps_for(&self, opts: EvalOpts<'_>) -> [&[f32]; 3] {
        let r = opts.map_request();
        let dm: &[f32] = if !r.wants_key(MAP_KEY) {
            &[]
        } else {
            &self.map
        };
        let det = if r.wants_key(DIAGNOSTIC_DETAIL_LOSS_KEY) {
            &self.dir_maps[0][..]
        } else {
            &[]
        };
        let art = if r.wants_key(DIAGNOSTIC_ARTIFACT_KEY) {
            &self.dir_maps[1][..]
        } else {
            &[]
        };
        [dm, det, art]
    }
}
impl WarmReference for ZenpsyReference {
    type Output = ZenpsyEvaluation;
    fn score_specs(&self) -> &[ScoreSpec] {
        core::slice::from_ref(&SCORE)
    }
    fn map_specs(&self) -> &[ScoreSpec] {
        self.factory.map_specs()
    }
    fn is_deterministic(&self) -> bool {
        true
    }
    fn release_scratch(&mut self) {
        self.scratch = ZensimScratch::new();
        self.map = Vec::new();
        self.dir_maps = Default::default();
    }
    fn plan_eval(&self, query: &ResourceQuery<'_>) -> MetricResult<ResourcePlan> {
        plan_zensim(
            &self.factory,
            OperationKind::WarmEvaluate,
            query,
            Some((
                self.reference.width() as u32,
                self.reference.height() as u32,
            )),
        )
    }
    fn evaluate(
        &mut self,
        candidate: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Output> {
        let result = self.run(candidate, opts)?;
        let [m, d, a] = self.maps_for(opts);
        Ok(ZenpsyEvaluation {
            result,
            map: m.to_vec(),
            dir_maps: [d.to_vec(), a.to_vec()],
            size: candidate.size(),
            emit_score: !(opts.skip_scores() && opts.diagnostics()),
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
            maps: self.maps_for(opts),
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
        ZenpsyMetric::profile_map_specs(self.profile())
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
        let profile = ZensimProfile::A;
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
        let mut calls = 0;
        warm.with_evaluation(&candidate, request, &mut |view| {
            calls += 1;
            let map = view.map(MAP_KEY).unwrap();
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
        let err = warm
            .with_evaluation(&candidate, request, &mut |_| {
                Err(error(ErrorKind::Degenerate))
            })
            .unwrap_err();
        assert_eq!(err.error().kind(), ErrorKind::Degenerate);
        let score_only = warm.evaluate(&candidate, EvalOpts::new()).unwrap();
        assert_eq!(score_only.maps().count(), 0);
        warm.release_scratch();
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
    #[test]
    fn profile_a_native_hdr_and_linear_planar_packed_match() {
        let (w, h) = (65u32, 63u32);
        let profile = ZensimProfile::A;
        {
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
                        assert_eq!(mapped.maps().count(), 3);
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
    fn rdo_presets_directional_maps_and_skip_scores() {
        fn flat(ev: &ZenpsyEvaluation, k: &str, h: u32) -> Vec<f32> {
            let m = ev.map(k).unwrap();
            (0..h)
                .flat_map(|y| m.f32_row(y).unwrap().iter().copied())
                .collect()
        }
        let check_steer = |m: &ZenpsyMetric, s: &str, e: &str| {
            let id = m.id();
            let get = |k| {
                id.config()
                    .iter()
                    .find(|(ck, _)| ck == k)
                    .map(|(_, v)| v.as_ref())
            };
            assert_eq!(get("jxl.steering.scale"), Some(s));
            assert_eq!(get("jxl.steering.exponent"), Some(e));
            assert_eq!(get("jxl.steering.block_p_norm"), Some("2.0"));
        };
        check_steer(&ZenpsyMetric::new(ZensimProfile::A), "616.14", "0.4766");
        check_steer(
            &ZenpsyMetric::for_rdo(ZensimProfile::A),
            "1625.90",
            "0.9979",
        );

        let (w, h) = (96usize, 96usize);
        let src: Vec<[u8; 3]> = (0..w * h)
            .map(|i| {
                let (x, y) = (i % w, i / w);
                let e = if ((x / 8) + (y / 8)) % 2 == 0 {
                    200u8
                } else {
                    55u8
                };
                let t = (((x * 37 + y * 53) % 41) as u8).saturating_sub(20);
                [e.saturating_add(t), e.saturating_sub(t / 2), e]
            })
            .collect();
        let mut blur = src.clone();
        let mut ring = src.clone();
        let src_s = src.as_slice();
        for y in 0..h {
            for x in 0..w {
                let d: i16 = if (x + y) % 2 == 0 { 28 } else { -28 };
                for c in 0..3 {
                    ring[y * w + x][c] = (src_s[y * w + x][c] as i16 + d).clamp(0, 255) as u8;
                    if (1..h - 1).contains(&y) && (1..w - 1).contains(&x) {
                        let s: u32 = (y - 1..=y + 1)
                            .flat_map(|yy| {
                                (x - 1..=x + 1).map(move |xx| src_s[yy * w + xx][c] as u32)
                            })
                            .sum();
                        blur[y * w + x][c] = (s / 9) as u8;
                    }
                }
            }
        }
        let (wu, hu) = (w as u32, h as u32);
        let (rf, bf, gf) = (rgb(&src, wu, hu), rgb(&blur, wu, hu), rgb(&ring, wu, hu));

        let p = ZensimProfile::A;
        {
            let (mut d, mut r) = (ZenpsyMetric::new(p), ZenpsyMetric::for_rdo(p));
            let md = flat(
                &api::score(&mut d, &rf, &bf, EvalOpts::new().with_map(MAP_KEY)).unwrap(),
                MAP_KEY,
                hu,
            );
            let mr = flat(
                &api::score(&mut r, &rf, &bf, EvalOpts::new().with_map(MAP_KEY)).unwrap(),
                MAP_KEY,
                hu,
            );
            assert_ne!(md, mr);
            let mo_ev =
                api::score(&mut r, &rf, &bf, EvalOpts::new().with_map_only(MAP_KEY)).unwrap();
            assert_eq!(mo_ev.scores().count(), 0);
            assert_eq!(flat(&mo_ev, MAP_KEY, hu), mr);
            let mut warm = api::prepare_reference(&r, &rf, EvalOpts::new()).unwrap();
            warm.with_evaluation(&bf, EvalOpts::new().with_map_only(MAP_KEY), &mut |ev| {
                assert!(ev.primary_score().is_none() && ev.map(MAP_KEY).is_some());
                Ok(())
            })
            .unwrap();
        }

        let mut ma = ZenpsyMetric::new(ZensimProfile::A);
        let dir_keys = [DIAGNOSTIC_DETAIL_LOSS_KEY, DIAGNOSTIC_ARTIFACT_KEY];
        let mean = |ev: &ZenpsyEvaluation, k| {
            flat(ev, k, hu).iter().map(|&v| f64::from(v)).sum::<f64>() / (w * h) as f64
        };
        let ev_b = api::score(&mut ma, &rf, &bf, EvalOpts::new().with_maps(&dir_keys)).unwrap();
        let (bd, ba) = (
            mean(&ev_b, DIAGNOSTIC_DETAIL_LOSS_KEY),
            mean(&ev_b, DIAGNOSTIC_ARTIFACT_KEY),
        );
        assert!(
            bd / ba.max(1e-12) > 3.0,
            "blur det/art={} ({bd}/{ba})",
            bd / ba.max(1e-12)
        );
        let ev_r = api::score(&mut ma, &rf, &gf, EvalOpts::new().with_maps(&dir_keys)).unwrap();
        let (rd, ra) = (
            mean(&ev_r, DIAGNOSTIC_DETAIL_LOSS_KEY),
            mean(&ev_r, DIAGNOSTIC_ARTIFACT_KEY),
        );
        assert!(ra > rd, "ring art={ra} det={rd}");

        let spec = FrameSpec::packed(wu, hu, zp::formats::RGB8_SRGB.clone());
        let p1 = api::plan_score(&ma, &ResourceQuery::new(spec.clone()).with_map(MAP_KEY)).unwrap();
        let p2 =
            api::plan_score(&ma, &ResourceQuery::new(spec.clone()).with_maps(&dir_keys)).unwrap();
        let p3 = api::plan_score(&ma, &ResourceQuery::new(spec).with_native_map()).unwrap();
        assert!(p3.output().host().estimate_bytes() > p2.output().host().estimate_bytes());
        assert!(p2.output().host().estimate_bytes() > p1.output().host().estimate_bytes());
    }
}
