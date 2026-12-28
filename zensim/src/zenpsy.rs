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
/// Monotone power-law linearized distortion distance
/// (`((100 - score).max(0) / 18)^(1/0.7)`, lower is better, `0.0` = identical),
/// emitted alongside [`SCORE_KEY`] to uncompress the 0–100 psychophysical curve
/// for rate-distortion optimization.
///
/// Profiles A and B use monotone neural + spline heads calibrated to the 0–100
/// scale, so this is a rank-identical monotone rescaling of [`SCORE_KEY`]
/// rather than a strictly additive pixel energy.
pub const DISTANCE_KEY: &str = "zensim.distance";
/// Native blended per-pixel error, with the default diffmap options.
pub const MAP_KEY: &str = "zensim.diffmap";
const SCORE: ScoreSpec = ScoreSpec::new(SCORE_KEY, Direction::Higher)
    .with_perfect(100.0)
    .with_scale(ScoreScale::Psychophysical);
const DISTANCE_SCORE: ScoreSpec = ScoreSpec::new(DISTANCE_KEY, Direction::Lower)
    .with_perfect(0.0)
    .with_scale(ScoreScale::LinearEnergy);
static SCORES: [ScoreSpec; 2] = [SCORE, DISTANCE_SCORE];

/// Monotone power-law rescaling of a 0–100 Zensim score into a lower-is-better
/// distortion scale (`0.0` for identical frames, `NaN` preserved for `NaN`).
#[inline]
fn score_to_linear_distance(score: f64) -> f64 {
    if score.is_nan() {
        return f64::NAN;
    }
    let loss = (100.0 - score).max(0.0);
    if loss == 0.0 {
        0.0
    } else {
        libm::pow(loss / 18.0, 1.0 / 0.7)
    }
}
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

/// Configured native metric. Defaults to the fast codec target B, SDR.
#[derive(Clone, Debug)]
pub struct ZenpsyMetric {
    metric: Zensim,
    hdr: Option<HdrEncoding>,
    diffmap_options: Option<crate::DiffmapOptions>,
}
impl Default for ZenpsyMetric {
    fn default() -> Self {
        Self::new(ZensimProfile::B)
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
    /// Select A or B. Other profiles are refused during preparation.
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
    fn b_map_cfg(&self, opts: EvalOpts<'_>) -> Option<(crate::DiffmapOptions, bool)> {
        opts.diagnostics()
            .then(|| (self.effective_diffmap_options(), opts.skip_scores()))
    }
    fn profile_map_specs(profile: ZensimProfile) -> &'static [ScoreSpec] {
        if profile == ZensimProfile::A {
            &A_MAPS
        } else {
            &A_MAPS[..1]
        }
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
        if !matches!(self.metric.profile(), ZensimProfile::A | ZensimProfile::B) {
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
        let scores = self.emit_score.then(|| {
            let s = self.result.score();
            [
                Score::new(&SCORES[0], s),
                Score::new(&SCORES[1], score_to_linear_distance(s)),
            ]
        });
        scores.into_iter().flatten()
    }
    fn maps(&self) -> impl Iterator<Item = MapView<'_>> {
        maps([&self.map, &self.dir_maps[0], &self.dir_maps[1]], self.size)
    }
}
impl Evaluation for BorrowedEvaluation<'_> {
    fn scores(&self) -> impl Iterator<Item = Score<'_>> {
        let scores = self.score.map(|s| {
            [
                Score::new(&SCORES[0], s),
                Score::new(&SCORES[1], score_to_linear_distance(s)),
            ]
        });
        scores.into_iter().flatten()
    }
    fn maps(&self) -> impl Iterator<Item = MapView<'_>> {
        maps(self.maps, self.size)
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum PackedKind {
    /// Zero-copy `row_bytes` (`Srgb8Rgb`, `Srgb8Rgba`, `Srgb8Bgra`, `Srgb16Rgba`).
    NativeBytes(PixelFormat),
    /// `read_f32_rgb_row` decodes `RGB16` sRGB via `crate::color::srgb_u16_to_linear`.
    Rgb16Srgb,
    /// `read_f32_rgb_row` decodes `RGBF32` sRGB via `linear_srgb::precise::srgb_to_linear`.
    RgbF32Srgb,
    /// `read_f32_rgb_row` reads packed `RGBF32` directly (Linear/PQ/HLG).
    RgbF32Direct,
    /// `read_f32_rgb_row` normalizes u8 `[0, 1]` PQ/HLG code values (`RGB8`).
    Rgb8Hdr,
    /// `read_f32_rgb_row` normalizes u8 `[0, 1]` PQ/HLG code values (`RGBA8`/`RGBX8`).
    Rgba8Hdr,
    /// `read_f32_rgb_row` normalizes u8 `[0, 1]` PQ/HLG code values (`BGRA8`/`BGRX8`).
    Bgra8Hdr,
    /// `read_f32_rgb_row` normalizes u16 `[0, 1]` PQ/HLG code values (`RGB16`).
    Rgb16Hdr,
}

fn classify_color_and_primaries(
    color: &zp::ColorSpace,
) -> MetricResult<(
    zp::Transfer,
    zp::AlphaMode,
    Option<zp::DiffuseWhite>,
    ColorPrimaries,
)> {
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
    if *range != zp::SignalRange::Full {
        return Err(error(ErrorKind::UnsupportedInput));
    }
    let primaries = match primaries {
        zp::Primaries::Bt709 => ColorPrimaries::Srgb,
        zp::Primaries::DisplayP3 => ColorPrimaries::DisplayP3,
        zp::Primaries::Bt2020 => ColorPrimaries::Bt2020,
        _ => return Err(error(ErrorKind::UnsupportedInput)),
    };
    Ok((*transfer, *alpha, *diffuse_white, primaries))
}

fn classify_packed(
    format: &zp::PixelFormat,
    hdr: Option<HdrEncoding>,
) -> MetricResult<(PackedKind, ColorPrimaries)> {
    let (transfer, alpha, diffuse_white, primaries) = classify_color_and_primaries(format.color())?;
    let layout = format.layout();
    let alpha_ok = match layout {
        zp::SampleLayout::RGB8 | zp::SampleLayout::RGB16 | zp::SampleLayout::RGBF32 => {
            alpha == zp::AlphaMode::None
        }
        zp::SampleLayout::RGBA8 | zp::SampleLayout::BGRA8 | zp::SampleLayout::RGBA16 => {
            alpha == zp::AlphaMode::Opaque
        }
        zp::SampleLayout::RGBX8 | zp::SampleLayout::BGRX8 => matches!(
            alpha,
            zp::AlphaMode::Undefined | zp::AlphaMode::Opaque | zp::AlphaMode::None
        ),
        _ => return Err(error(ErrorKind::UnsupportedInput)),
    };
    if !alpha_ok {
        return Err(error(ErrorKind::UnsupportedInput));
    }
    let kind = match hdr {
        None => {
            if diffuse_white.is_some() {
                return Err(error(ErrorKind::UnsupportedInput));
            }
            match (layout, transfer) {
                (zp::SampleLayout::RGB8, zp::Transfer::Srgb) => {
                    PackedKind::NativeBytes(PixelFormat::Srgb8Rgb)
                }
                (zp::SampleLayout::RGBA8 | zp::SampleLayout::RGBX8, zp::Transfer::Srgb) => {
                    PackedKind::NativeBytes(PixelFormat::Srgb8Rgba)
                }
                (zp::SampleLayout::BGRA8 | zp::SampleLayout::BGRX8, zp::Transfer::Srgb) => {
                    PackedKind::NativeBytes(PixelFormat::Srgb8Bgra)
                }
                (zp::SampleLayout::RGBA16, zp::Transfer::Srgb) => {
                    PackedKind::NativeBytes(PixelFormat::Srgb16Rgba)
                }
                (zp::SampleLayout::RGB16, zp::Transfer::Srgb) => PackedKind::Rgb16Srgb,
                (zp::SampleLayout::RGBF32, zp::Transfer::Srgb) => PackedKind::RgbF32Srgb,
                (zp::SampleLayout::RGBF32, zp::Transfer::Linear) => PackedKind::RgbF32Direct,
                _ => return Err(error(ErrorKind::UnsupportedInput)),
            }
        }
        Some(HdrEncoding::Linear) => {
            if diffuse_white.is_some()
                || layout != zp::SampleLayout::RGBF32
                || transfer != zp::Transfer::Linear
            {
                return Err(error(ErrorKind::UnsupportedInput));
            }
            PackedKind::RgbF32Direct
        }
        Some(HdrEncoding::Pq { .. }) | Some(HdrEncoding::Hlg { .. }) => {
            let transfer_ok = match hdr {
                Some(HdrEncoding::Pq { .. }) => transfer == zp::Transfer::Pq,
                Some(HdrEncoding::Hlg { .. }) => {
                    matches!(transfer, zp::Transfer::Hlg(zp::HlgMode::Scene))
                }
                _ => unreachable!(),
            };
            if !transfer_ok {
                return Err(error(ErrorKind::UnsupportedInput));
            }
            match layout {
                zp::SampleLayout::RGB8 => PackedKind::Rgb8Hdr,
                zp::SampleLayout::RGBA8 | zp::SampleLayout::RGBX8 => PackedKind::Rgba8Hdr,
                zp::SampleLayout::BGRA8 | zp::SampleLayout::BGRX8 => PackedKind::Bgra8Hdr,
                zp::SampleLayout::RGB16 => PackedKind::Rgb16Hdr,
                zp::SampleLayout::RGBA16 => PackedKind::NativeBytes(PixelFormat::Srgb16Rgba),
                zp::SampleLayout::RGBF32 => PackedKind::RgbF32Direct,
                _ => return Err(error(ErrorKind::UnsupportedInput)),
            }
        }
    };
    Ok((kind, primaries))
}

fn classify_planar_color(
    color: &zp::ColorSpace,
    hdr: Option<HdrEncoding>,
) -> MetricResult<ColorPrimaries> {
    let (transfer, alpha, diffuse_white, primaries) = classify_color_and_primaries(color)?;
    if alpha != zp::AlphaMode::None {
        return Err(error(ErrorKind::UnsupportedInput));
    }
    let agrees = match hdr {
        None | Some(HdrEncoding::Linear) => {
            transfer == zp::Transfer::Linear && diffuse_white.is_none()
        }
        Some(HdrEncoding::Pq { .. }) => transfer == zp::Transfer::Pq,
        Some(HdrEncoding::Hlg { .. }) => matches!(transfer, zp::Transfer::Hlg(zp::HlgMode::Scene)),
    };
    if !agrees {
        return Err(error(ErrorKind::UnsupportedInput));
    }
    Ok(primaries)
}

/// Borrowed packed/planar interpretation; only a single row may be assembled.
struct Source<'a, 'p> {
    frame: &'a FrameView<'p>,
    primaries: ColorPrimaries,
    hdr: Option<HdrEncoding>,
    packed: Option<PackedKind>,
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
        if hdr.is_none() && !frame.hdr().is_empty() {
            return Err(error(ErrorKind::UnsupportedInput));
        }
        let (packed, primaries) = match frame {
            FrameView::Packed(p) => {
                if !p.orientation().is_identity() {
                    return Err(error(ErrorKind::UnsupportedInput));
                }
                let (kind, prim) = classify_packed(p.format(), hdr)?;
                (Some(kind), prim)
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
                let c = p
                    .color()
                    .ok_or_else(|| error(ErrorKind::UnsupportedInput))?;
                (None, classify_planar_color(c, hdr)?)
            }
            _ => return Err(error(ErrorKind::UnsupportedInput)),
        };
        let source = Self {
            frame,
            primaries,
            hdr,
            packed,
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
        let is_f32 = packed.is_none()
            || matches!(
                packed,
                Some(PackedKind::RgbF32Srgb | PackedKind::RgbF32Direct)
            );
        if is_f32 {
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
        match self.packed {
            Some(PackedKind::NativeBytes(fmt)) => fmt,
            _ => PixelFormat::LinearF32Rgba,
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
        match (self.frame, self.packed) {
            (FrameView::Packed(p), Some(PackedKind::NativeBytes(_))) => p.row(y as u32),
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
        let w = self.width();
        match (self.frame, self.packed) {
            (_, Some(PackedKind::NativeBytes(_))) => return false,
            (FrameView::Packed(p), Some(PackedKind::Rgb16Srgb)) => {
                for (pixel, bytes) in out[..w].iter_mut().zip(p.row(y as u32).as_chunks::<6>().0) {
                    *pixel = core::array::from_fn(|c| {
                        crate::color::srgb_u16_to_linear(u16::from_ne_bytes([
                            bytes[c * 2],
                            bytes[c * 2 + 1],
                        ]))
                    });
                }
            }
            (FrameView::Packed(p), Some(PackedKind::RgbF32Srgb)) => {
                for (pixel, bytes) in out[..w].iter_mut().zip(p.row(y as u32).as_chunks::<12>().0) {
                    *pixel = core::array::from_fn(|c| {
                        linear_srgb::precise::srgb_to_linear(
                            f32::from_ne_bytes(bytes[c * 4..c * 4 + 4].try_into().unwrap())
                                .clamp(0.0, 1.0),
                        )
                    });
                }
            }
            (FrameView::Packed(p), Some(PackedKind::RgbF32Direct)) => {
                for (pixel, bytes) in out[..w].iter_mut().zip(p.row(y as u32).as_chunks::<12>().0) {
                    *pixel = core::array::from_fn(|c| {
                        f32::from_ne_bytes(bytes[c * 4..c * 4 + 4].try_into().unwrap())
                    });
                }
            }
            (FrameView::Packed(p), Some(PackedKind::Rgb8Hdr)) => {
                for (pixel, bytes) in out[..w].iter_mut().zip(p.row(y as u32).as_chunks::<3>().0) {
                    *pixel = [
                        f32::from(bytes[0]) / 255.0,
                        f32::from(bytes[1]) / 255.0,
                        f32::from(bytes[2]) / 255.0,
                    ];
                }
            }
            (FrameView::Packed(p), Some(PackedKind::Rgba8Hdr)) => {
                for (pixel, bytes) in out[..w].iter_mut().zip(p.row(y as u32).as_chunks::<4>().0) {
                    *pixel = [
                        f32::from(bytes[0]) / 255.0,
                        f32::from(bytes[1]) / 255.0,
                        f32::from(bytes[2]) / 255.0,
                    ];
                }
            }
            (FrameView::Packed(p), Some(PackedKind::Bgra8Hdr)) => {
                for (pixel, bytes) in out[..w].iter_mut().zip(p.row(y as u32).as_chunks::<4>().0) {
                    *pixel = [
                        f32::from(bytes[2]) / 255.0,
                        f32::from(bytes[1]) / 255.0,
                        f32::from(bytes[0]) / 255.0,
                    ];
                }
            }
            (FrameView::Packed(p), Some(PackedKind::Rgb16Hdr)) => {
                const INV: f32 = 1.0 / 65535.0;
                for (pixel, bytes) in out[..w].iter_mut().zip(p.row(y as u32).as_chunks::<6>().0) {
                    *pixel = core::array::from_fn(|c| {
                        f32::from(u16::from_ne_bytes([bytes[c * 2], bytes[c * 2 + 1]])) * INV
                    });
                }
            }
            (FrameView::Planar(p), None) => {
                for (c, plane) in p.planes().iter().enumerate() {
                    for (pixel, bytes) in out[..w]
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
/// Region-local scratch with a direct borrow of the B parent's cached planes.
pub struct ZenpsyRegion<'a> {
    factory: ZenpsyMetric,
    rect: zp::PixelRect,
    view: crate::moments2::WarmRefView<'a>,
    scratch: ZensimScratch,
}
/// Incremental full-frame or region patch session borrowing immutable B reference planes.
pub struct ZenpsyPatchSession<'a> {
    factory: ZenpsyMetric,
    session: crate::moments2::patch::WarmBPatchSession<'a>,
}
/// Closed-form Profile B heap accounting (mirrors `crate::moments2` without
/// touching `moments2/mod.rs`, preserving the `b-map-sync` source ledger).
mod b_plan {
    use core::mem::size_of;
    use core::ops::Range;

    const MAX_LANES: usize = 16;
    const RING: usize = 11;
    const PARALLEL_PIXELS: usize = 192 * 192;
    // Exact `size_of::<WarmCompareStrip>()` = 106 `usize`s (848 B on 64-bit, 424 B on 32-bit).
    const WARM_COMPARE_STRIP_SIZE: usize = 106 * size_of::<usize>();
    // Exact `size_of::<StripAcc>()` = 12 * RowTotals (26 f64 each) + 6 f64 = 318 * 8 = 2,544 B.
    const STRIP_ACC_SIZE: usize = 318 * size_of::<f64>();

    #[derive(Clone, Copy)]
    struct Geom {
        w: usize,
        h: usize,
    }

    #[inline]
    fn geom4(w: usize, h: usize) -> [Geom; 4] {
        let g0 = Geom { w, h };
        let g1 = Geom {
            w: g0.w.div_ceil(2),
            h: g0.h.div_ceil(2),
        };
        let g2 = Geom {
            w: g1.w.div_ceil(2),
            h: g1.h.div_ceil(2),
        };
        let g3 = Geom {
            w: g2.w.div_ceil(2),
            h: g2.h.div_ceil(2),
        };
        [g0, g1, g2, g3]
    }

    #[inline]
    fn strip_range_iter(w: usize, h: usize) -> impl ExactSizeIterator<Item = Range<usize>> {
        let use_strips = w.saturating_mul(h) >= PARALLEL_PIXELS;
        let step = if use_strips {
            h.div_ceil(20).next_multiple_of(32).max(32)
        } else {
            h.max(1)
        };
        (0..h).step_by(step).map(move |s| s..(s + step).min(h))
    }

    #[inline]
    fn vec_resize_f32_bytes(len: usize) -> Option<u64> {
        if len == 0 {
            return Some(0);
        }
        (len.max(4) as u64).checked_mul(size_of::<f32>() as u64)
    }

    pub(super) fn retained_box_bytes(w: usize, h: usize) -> Option<u64> {
        let g = geom4(w, h);
        let color_stride = w.div_ceil(8).checked_add(1)? as u64;
        let color_rows = h.div_ceil(8).checked_add(1)? as u64;
        let mut bytes = size_of::<crate::moments2::WarmRefMoments2>() as u64;
        bytes = bytes.checked_add(
            color_stride
                .checked_mul(color_rows)?
                .checked_mul(size_of::<[f64; 3]>() as u64)?,
        )?;
        for s in 0..4 {
            let padded = g[s].w.checked_next_multiple_of(MAX_LANES)? as u64;
            let plen = padded.checked_add(MAX_LANES as u64)?;
            let sh = g[s].h as u64;
            let per_row = if s < 2 {
                plen.checked_add(padded.checked_mul(2)?)?
            } else {
                plen.checked_add(padded.checked_mul(2)?)?.checked_mul(3)?
            };
            bytes = bytes.checked_add(sh.checked_mul(per_row)?.checked_mul(4)?)?;
            if s < 2 {
                let cw = g[s + 1].w.checked_next_multiple_of(MAX_LANES)? as u64;
                let ch = g[s + 1].h as u64;
                bytes = bytes.checked_add(ch.checked_mul(cw)?.checked_mul(7 * 4)?)?;
            }
        }
        Some(bytes)
    }

    pub(super) fn retained_heap_bytes(w: usize, h: usize) -> Option<u64> {
        retained_box_bytes(w, h)?.checked_add(crate::feature_v2::plan::arc_block_pool_bytes())
    }

    pub(super) fn prepare_peak_bytes(
        w: usize,
        h: usize,
        row_lin_est: u64,
        row_lin_bnd: u64,
    ) -> Option<(u64, u64)> {
        let g = geom4(w, h);
        let retained = retained_heap_bytes(w, h)?;
        let vecs_only =
            retained_box_bytes(w, h)? - size_of::<crate::moments2::WarmRefMoments2>() as u64;
        let n_strips = strip_range_iter(w, h).len() as u64;
        let s0_ranges = n_strips.checked_mul(size_of::<Range<usize>>() as u64)?;
        let plen0 =
            (g[0].w.checked_next_multiple_of(MAX_LANES)? as u64).checked_add(MAX_LANES as u64)?;
        let plen1 =
            (g[1].w.checked_next_multiple_of(MAX_LANES)? as u64).checked_add(MAX_LANES as u64)?;
        let pair_s0 = plen0.checked_mul(6 * 4)?;
        let pair_s1 = plen1.checked_mul(6 * 4)?;
        let haar0_grad = (g[1].h as u64).checked_mul(2 * 8)?;
        let haar1_grad = (g[2].h as u64).checked_mul(2 * 8)?;
        let row_xyb = (g[0].h as u64).checked_mul(24)?;

        let mut moments_peak = 0u64;
        for (s, shape) in g.iter().enumerate() {
            let ring = shape.h.min(RING) as u64;
            let padded = shape.w.checked_next_multiple_of(MAX_LANES)? as u64;
            let ch = if s < 2 { 1u64 } else { 3u64 };
            let m0 = ring.checked_mul(ch.checked_mul(
                (size_of::<Vec<f32>>() as u64).checked_add(padded.checked_mul(4)?)?,
            )?)?;
            let grads = (shape.h as u64).checked_mul(ch.checked_mul(8)?)?;
            moments_peak = moments_peak.max(m0.checked_add(grads)?);
        }

        let base = vecs_only
            .checked_add(s0_ranges)?
            .checked_add(pair_s0)?
            .checked_add(pair_s1)?
            .checked_add(haar0_grad)?
            .checked_add(haar1_grad)?
            .checked_add(row_xyb)?
            .checked_add(moments_peak)?;

        let est = base.checked_add(row_lin_est)?.max(retained);
        let bnd = base.checked_add(row_lin_bnd)?.max(retained);
        Some((est, bnd))
    }

    pub(super) fn warm_compare_strip_bytes(w: usize, h: usize) -> Option<u64> {
        let g = geom4(w, h);
        let plen0 =
            (g[0].w.checked_next_multiple_of(MAX_LANES)? as u64).checked_add(MAX_LANES as u64)?;
        let plen1 =
            (g[1].w.checked_next_multiple_of(MAX_LANES)? as u64).checked_add(MAX_LANES as u64)?;
        let mut bytes = plen0
            .checked_mul(6 * 4)?
            .checked_add(plen1.checked_mul(6 * 4)?)?;
        for (s, shape) in g.iter().enumerate() {
            let ring = shape.h.min(RING) as u64;
            let padded = shape.w.checked_next_multiple_of(MAX_LANES)? as u64;
            let plen = padded.checked_add(MAX_LANES as u64)?;
            let ch = if s < 2 { 1u64 } else { 3u64 };
            let vec_hdrs = (2 * ch).checked_mul(size_of::<Vec<f32>>() as u64)?;
            let row_data = ch.checked_mul(plen.checked_add(padded)?.checked_mul(4)?)?;
            bytes = bytes.checked_add(ring.checked_mul(vec_hdrs.checked_add(row_data)?)?)?;
        }
        Some(bytes)
    }

    pub(super) const fn warm_strips_vec_bytes() -> u64 {
        let cap = if WARM_COMPARE_STRIP_SIZE == 1 {
            8
        } else if WARM_COMPARE_STRIP_SIZE <= 1024 {
            4
        } else {
            1
        };
        (cap * WARM_COMPARE_STRIP_SIZE) as u64
    }

    pub(super) fn warm_diffmap_scratch_bytes(w: usize, h: usize) -> Option<u64> {
        let g = geom4(w, h);
        let mut bytes = vec_resize_f32_bytes(w.checked_mul(h)?)?;
        let mut max_lens = [0usize; 4];
        for r in strip_range_iter(w, h) {
            let lens = [
                r.len().checked_mul(g[0].w)?,
                (r.end.div_ceil(2) - (r.start >> 1)).checked_mul(g[1].w)?,
                (r.end.div_ceil(4) - (r.start >> 2)).checked_mul(g[2].w)?,
                (r.end.div_ceil(8) - (r.start >> 3)).checked_mul(g[3].w)?,
            ];
            for (m, l) in max_lens.iter_mut().zip(lens) {
                *m = (*m).max(l);
            }
        }
        for len in max_lens {
            bytes = bytes.checked_add(vec_resize_f32_bytes(len)?)?;
        }
        Some(bytes)
    }

    fn cold_strip_bytes(w: usize, h: usize) -> Option<u64> {
        let g = geom4(w, h);
        let mut bytes = 0u64;
        for (s, shape) in g.iter().enumerate() {
            let ring = shape.h.min(RING) as u64;
            let padded = shape.w.checked_next_multiple_of(MAX_LANES)? as u64;
            let plen = padded.checked_add(MAX_LANES as u64)?;
            if s < 2 {
                let ring_row = (4u64 * size_of::<Vec<f32>>() as u64)
                    .checked_add(plen.checked_add(padded)?.checked_mul(2 * 4)?)?;
                let pairs = plen.checked_mul(12 * 4)?;
                bytes = bytes.checked_add(ring.checked_mul(ring_row)?.checked_add(pairs)?)?;
            } else {
                let ring_row = (12u64 * size_of::<Vec<f32>>() as u64)
                    .checked_add(plen.checked_add(padded)?.checked_mul(6 * 4)?)?;
                bytes = bytes.checked_add(ring.checked_mul(ring_row)?)?;
            }
        }
        Some(bytes)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn cold_walk_total_bytes(
        w: usize,
        h: usize,
        row_lin_est: u64,
        row_lin_bnd: u64,
        est_threads: usize,
        bnd_threads: usize,
        scorer_bytes: u64,
        features_bytes: u64,
    ) -> Option<(u64, u64)> {
        let n_strips = strip_range_iter(w, h).len();
        let ranges = (n_strips as u64).checked_mul(size_of::<Range<usize>>() as u64)?;
        let strip_acc_cap = if n_strips == 0 {
            0
        } else if STRIP_ACC_SIZE > 1024 {
            n_strips.next_power_of_two()
        } else {
            n_strips.max(4).next_power_of_two()
        };
        let strip_results = (strip_acc_cap as u64).checked_mul(STRIP_ACC_SIZE as u64)?;
        let one = cold_strip_bytes(w, h)?;

        let est_w = if cfg!(feature = "threads") && est_threads > 1 && n_strips > 1 {
            n_strips.min(est_threads) as u64
        } else {
            1
        };
        let bnd_w = if cfg!(feature = "threads") && bnd_threads > 1 && n_strips > 1 {
            n_strips.min(bnd_threads) as u64
        } else {
            1
        };

        let est_per = one.checked_add(row_lin_est.checked_mul(2)?)?;
        let bnd_per = one.checked_add(row_lin_bnd.checked_mul(2)?)?;

        let est_walk = ranges
            .checked_add(strip_results)?
            .checked_add(est_w.checked_mul(est_per)?)?;
        let bnd_par_extra = if bnd_w > 1 {
            strip_results.checked_add(bnd_w.checked_mul(1024)?)?
        } else {
            0
        };
        let bnd_walk = ranges
            .checked_add(strip_results)?
            .checked_add(bnd_par_extra)?
            .checked_add(bnd_w.checked_mul(bnd_per)?)?;

        let post_pack = strip_results.checked_add(features_bytes)?;
        let post_score = features_bytes.checked_add(scorer_bytes)?;
        let est = est_walk.max(post_pack).max(post_score);
        let bnd = bnd_walk.max(post_pack).max(post_score).max(est);
        Some((est, bnd))
    }
}

// Closed-form resource planning constants (allocation-free; never parses bakes).
const MAX_DIM: u32 = 1 << 24;
const B_FEATURES_BYTES: u64 = 288 * core::mem::size_of::<f64>() as u64;
const A_FEATURES_BYTES: u64 = 720 * core::mem::size_of::<f64>() as u64;
// Process-wide OnceLock parsed bake + metadata caches (`cached_profile_model` +
// `cached_bake_metadata` for cold/A, and `cached_static_b_model` for warm B).
const B_MODEL_ONCE_EST: u64 = 224 * 1024;
const B_MODEL_ONCE_BND: u64 = 336 * 1024;
const A_MODEL_ONCE_EST: u64 = 796 * 1024;
const A_MODEL_ONCE_BND: u64 = 832 * 1024;
// Per-instance `BakeScorer` heap footprint (Predictor activations + dense layout + inputs).
const B_SCORER_HEAP_EST: u64 = 8_716;
const B_SCORER_HEAP_BND: u64 = 9_216;
const A_SCORER_HEAP_EST: u64 = 12_288;
const A_SCORER_HEAP_BND: u64 = 16_384;
// Wall-time nanoseconds per pixel for `ComputeEstimate` (informational).
const B_PREP_NS_PER_PX: u64 = 7;
const B_EVAL_NS_PER_PX: u64 = 8;
const B_COLD_NS_PER_PX: u64 = 13;
const A_PREP_NS_PER_PX: u64 = 3;
const A_EVAL_NS_PER_PX: u64 = 33;
const A_COLD_NS_PER_PX: u64 = 37;

struct SpecProps {
    srgb_u8: bool,
    need_gamut: bool,
    is_planar: bool,
}

fn validate_zensim_spec(spec: &FrameSpec, hdr: Option<HdrEncoding>) -> MetricResult<SpecProps> {
    let (w, h) = spec.size();
    if w == 0 || h == 0 {
        return Err(error(ErrorKind::InvalidInput));
    }
    if spec.orientation() != zp::Orientation::Identity || (hdr.is_none() && spec.has_hdr()) {
        return Err(error(ErrorKind::UnsupportedInput));
    }
    let (srgb_u8, primaries, is_planar) = match spec.layout() {
        FrameLayoutSpec::Packed(fmt) => {
            let (kind, prim) = classify_packed(fmt, hdr)?;
            (
                matches!(kind, PackedKind::NativeBytes(PixelFormat::Srgb8Rgb)),
                prim,
                false,
            )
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
            (false, classify_planar_color(c, hdr)?, true)
        }
        _ => return Err(error(ErrorKind::UnsupportedInput)),
    };
    Ok(SpecProps {
        srgb_u8,
        need_gamut: primaries != ColorPrimaries::Srgb,
        is_planar,
    })
}

fn check_map_request(query: &ResourceQuery<'_>, is_b: bool) -> MetricResult<u64> {
    let allowed = if is_b { &A_MAPS[..1] } else { &A_MAPS[..] };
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

fn extra_map_scratch(w: usize, h: usize, count: u64, masking: bool, is_b: bool) -> Option<u64> {
    let pw = crate::blur::pyramid_plane_stride(w.max(64)) as u64;
    let ph = h.max(64) as u64;
    let (mw, mh) = if is_b { (w as u64, h as u64) } else { (pw, ph) };
    let mask = if masking {
        (mw + 1).checked_mul(mh + 1)?.checked_mul(16)?
    } else {
        0
    };
    let extra = if !is_b && count > 1 {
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

/// Resolve the Rayon pool width without initializing the global pool.
fn default_pool_threads() -> usize {
    #[cfg(feature = "threads")]
    {
        if rayon::current_thread_index().is_some() {
            return rayon::current_num_threads();
        }
        let configured = std::env::var("RAYON_NUM_THREADS")
            .ok()
            .and_then(|value| value.parse::<usize>().ok())
            .or_else(|| {
                std::env::var("RAYON_RS_NUM_CPUS")
                    .ok()
                    .and_then(|value| value.parse().ok())
            });
        configured
            .filter(|&threads| threads != 0)
            .unwrap_or_else(|| {
                std::thread::available_parallelism().map_or(1, core::num::NonZeroUsize::get)
            })
            .min(rayon::max_num_threads())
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
        let t = threads as u64;
        let est = 4_096u64.saturating_add(t.saturating_mul(7_500));
        // Beyond the pool's heap objects, allow resident stack and allocator
        // pages for each native worker. B's cold residual grew by up to
        // 1,312 KiB between one and 40 Rayon workers.
        let native_worker = if cfg!(target_family = "wasm") {
            0
        } else {
            48 * 1024
        };
        let bnd = 16_384u64.saturating_add(t.saturating_mul(9_216 + native_worker));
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

#[inline]
fn b_row_lin_bytes(w: usize, props: &SpecProps, hdr: Option<HdrEncoding>) -> (u64, u64) {
    // `RowConvertScratch::lin` (`Vec<[f32; 3]>`, elem size 12 <= 1024) rounds up to
    // `RawVec`'s minimum non-zero capacity of 4 on `resize`.
    let row = (w.max(4) as u64).saturating_mul(12);
    if hdr.is_some() || props.need_gamut || (!props.srgb_u8 && !props.is_planar) {
        (row, row)
    } else if props.is_planar {
        // Aligned planar F32 takes the zero-copy path; unaligned planar falls back to `scratch.lin`.
        (0, row)
    } else {
        (0, 0)
    }
}

fn plan_zensim(
    metric: &ZenpsyMetric,
    op: OperationKind,
    query: &ResourceQuery<'_>,
    bound_size: Option<(u32, u32)>,
) -> MetricResult<ResourcePlan> {
    let is_b = match metric.metric.profile() {
        ZensimProfile::B => true,
        ZensimProfile::A => false,
        #[allow(unreachable_patterns)]
        _ => return Err(error(ErrorKind::UnsupportedRequest)),
    };
    let map_count = check_map_request(query, is_b)?;
    let want_map = map_count > 0;
    let masking = metric
        .effective_diffmap_options()
        .masking_strength
        .is_some();
    let lanes = query.concurrency().get().min(u32::MAX as usize) as u32;
    let delivery = query.delivery();
    let (est_t, bnd_t) = resolve_threads(metric, query);
    let pool_t = default_pool_threads();
    let (rayon_est, rayon_bnd) = if metric.metric.parallel()
        && query.max_threads().is_none_or(|threads| threads.get() > 1)
    {
        rayon_pool_bytes(pool_t)
    } else {
        (0, 0)
    };
    // Single-worker cold Zensim-B measurements had up to 1,194 KiB of
    // resident code and allocator overhead beyond the allocated buffers.
    let b_runtime = if cfg!(target_family = "wasm") {
        0
    } else {
        2 * 1024 * 1024
    };
    let b_context = amount(
        B_MODEL_ONCE_EST.saturating_add(rayon_est),
        B_MODEL_ONCE_BND
            .saturating_add(rayon_bnd)
            .saturating_add(b_runtime),
    );

    if matches!(
        op,
        OperationKind::PrepareRegion { .. }
            | OperationKind::WarmRegionEvaluate { .. }
            | OperationKind::PreparePatchSession
            | OperationKind::PatchProbe { .. }
    ) && !is_b
    {
        return Err(error(ErrorKind::UnsupportedRequest));
    }

    match op {
        OperationKind::PrepareRegion { region } => {
            let (pw, ph) = bound_size.unwrap_or_else(|| query.reference().size());
            let _ = check_dims_and_limits(region.width, region.height, metric, query)?;
            if region.width < 8 || region.height < 8 {
                return Err(error(ErrorKind::TooSmall));
            }
            if region.x.checked_add(region.width).is_none_or(|e| e > pw)
                || region.y.checked_add(region.height).is_none_or(|e| e > ph)
            {
                return Err(error(ErrorKind::DimensionMismatch));
            }
            // Region preparation borrows the parent cache with zero heap allocation
            // aside from `ZensimScratch::new()` (`Arc<BlockPool>` when `threads` enabled).
            let ret = crate::feature_v2::plan::arc_block_pool_bytes();
            let ctx = b_context;
            Ok(ResourcePlan::modeled(op)
                .with_context_init(MemoryFootprint::host_only(ctx))
                .with_prepare_peak(MemoryFootprint::host_only(MemoryAmount::exact(ret)))
                .with_retained(MemoryFootprint::host_only(MemoryAmount::exact(ret)))
                .with_wall_ms(0)
                .with_max_scaling_threads(1))
        }
        OperationKind::PrepareReference => {
            let r = query.reference();
            let props = validate_zensim_spec(r, metric.hdr)?;
            let px = check_dims_and_limits(r.width(), r.height(), metric, query)?;
            let (w, h) = (r.width() as usize, r.height() as usize);
            if is_b {
                let (lin_est, lin_bnd) = b_row_lin_bytes(w, &props, metric.hdr);
                let ret =
                    b_plan::retained_heap_bytes(w, h).ok_or_else(|| error(ErrorKind::Resource))?;
                let (prep_est, prep_bnd) = b_plan::prepare_peak_bytes(w, h, lin_est, lin_bnd)
                    .ok_or_else(|| error(ErrorKind::Resource))?;
                let ctx = b_context;
                Ok(ResourcePlan::modeled(op)
                    .with_context_init(MemoryFootprint::host_only(ctx))
                    .with_prepare_peak(MemoryFootprint::host_only(amount(prep_est, prep_bnd)))
                    .with_retained(MemoryFootprint::host_only(MemoryAmount::exact(ret)))
                    .with_wall_ms(wall_ms(px, B_PREP_NS_PER_PX, 1))
                    .with_max_scaling_threads(1))
            } else {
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
        }
        OperationKind::WarmEvaluate | OperationKind::WarmRegionEvaluate { .. } => {
            let c = query.effective_candidate();
            let props = validate_zensim_spec(c, metric.hdr)?;
            let px = check_dims_and_limits(c.width(), c.height(), metric, query)?;
            if let Some((bw, bh)) = bound_size
                && c.size() != (bw, bh)
            {
                return Err(error(ErrorKind::DimensionMismatch));
            }
            if matches!(op, OperationKind::WarmRegionEvaluate { .. })
                && (c.width() < 8 || c.height() < 8)
            {
                return Err(error(ErrorKind::TooSmall));
            }
            let (w, h) = (c.width() as usize, c.height() as usize);
            let map_bytes = px
                .checked_mul(4 * map_count)
                .ok_or_else(|| error(ErrorKind::Resource))?;
            let extra_dm = if want_map {
                extra_map_scratch(w, h, map_count, masking, is_b)
                    .ok_or_else(|| error(ErrorKind::Resource))?
            } else {
                0
            };

            if is_b {
                let (lin_est, lin_bnd) = b_row_lin_bytes(w, &props, metric.hdr);
                let strip = b_plan::warm_compare_strip_bytes(w, h)
                    .ok_or_else(|| error(ErrorKind::Resource))?;
                let strips_vec = b_plan::warm_strips_vec_bytes();
                let dm = if want_map {
                    b_plan::warm_diffmap_scratch_bytes(w, h)
                        .and_then(|v| v.checked_add(extra_dm))
                        .ok_or_else(|| error(ErrorKind::Resource))?
                } else {
                    0
                };
                let est_s = strips_vec
                    .checked_add(strip)
                    .and_then(|v| v.checked_add(lin_est))
                    .and_then(|v| v.checked_add(dm))
                    .and_then(|v| v.checked_add(B_SCORER_HEAP_EST))
                    .ok_or_else(|| error(ErrorKind::Resource))?;
                // Owned evaluation also holds the 288-f64 `ZensimResult::features`
                // vector while `WarmBScratch` is live; include it in `bnd_s` so
                // callers checking owned score-only peak against `eval_scratch`
                // alone (like `verify_live_metric_plans`) also see zero misses.
                let owned_feat_bnd = if delivery == OutputDelivery::Owned {
                    B_FEATURES_BYTES
                } else {
                    0
                };
                let bnd_s = strips_vec
                    .checked_add(strip)
                    .and_then(|v| v.checked_add(lin_bnd))
                    .and_then(|v| v.checked_add(dm))
                    .and_then(|v| v.checked_add(B_SCORER_HEAP_BND))
                    .and_then(|v| v.checked_add(owned_feat_bnd))
                    .ok_or_else(|| error(ErrorKind::Resource))?;
                let out_bytes = if delivery == OutputDelivery::Lending {
                    0
                } else {
                    B_FEATURES_BYTES
                        .checked_add(map_bytes)
                        .ok_or_else(|| error(ErrorKind::Resource))?
                };
                let ctx = b_context;
                Ok(ResourcePlan::modeled(op)
                    .with_context_init(MemoryFootprint::host_only(ctx))
                    .with_eval_scratch(MemoryFootprint::host_only(amount(est_s, bnd_s)))
                    .with_output(MemoryFootprint::host_only(MemoryAmount::exact(out_bytes)))
                    .with_wall_ms(wall_ms(px, B_EVAL_NS_PER_PX, 1))
                    .with_max_scaling_threads(1)
                    .with_concurrency(lanes))
            } else {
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
                    is_planar: r_props.is_planar,
                }
            };
            let (w, h) = (r.width() as usize, r.height() as usize);
            let map_bytes = px
                .checked_mul(4 * map_count)
                .ok_or_else(|| error(ErrorKind::Resource))?;
            let extra_dm = if want_map {
                extra_map_scratch(w, h, map_count, masking, is_b)
                    .ok_or_else(|| error(ErrorKind::Resource))?
            } else {
                0
            };

            if is_b {
                let out_bytes = if delivery == OutputDelivery::Lending {
                    0
                } else {
                    B_FEATURES_BYTES
                        .checked_add(map_bytes)
                        .ok_or_else(|| error(ErrorKind::Resource))?
                };
                let (est_s, bnd_s, scale_t) = if want_map {
                    // Cold map falls back to `warm_reference` + `warm.evaluate`.
                    let (r_lin_est, r_lin_bnd) = b_row_lin_bytes(w, &r_props, metric.hdr);
                    let (c_lin_est, c_lin_bnd) = b_row_lin_bytes(w, &c_props, metric.hdr);
                    let ret = b_plan::retained_heap_bytes(w, h)
                        .ok_or_else(|| error(ErrorKind::Resource))?;
                    let (prep_est, prep_bnd) =
                        b_plan::prepare_peak_bytes(w, h, r_lin_est, r_lin_bnd)
                            .ok_or_else(|| error(ErrorKind::Resource))?;
                    let strip = b_plan::warm_compare_strip_bytes(w, h)
                        .ok_or_else(|| error(ErrorKind::Resource))?;
                    let strips_vec = b_plan::warm_strips_vec_bytes();
                    let dm = b_plan::warm_diffmap_scratch_bytes(w, h)
                        .and_then(|v| v.checked_add(extra_dm))
                        .ok_or_else(|| error(ErrorKind::Resource))?;
                    let warm_est = strips_vec
                        .checked_add(strip)
                        .and_then(|v| v.checked_add(c_lin_est))
                        .and_then(|v| v.checked_add(dm))
                        .and_then(|v| v.checked_add(B_SCORER_HEAP_EST))
                        .ok_or_else(|| error(ErrorKind::Resource))?;
                    let warm_bnd = strips_vec
                        .checked_add(strip)
                        .and_then(|v| v.checked_add(c_lin_bnd))
                        .and_then(|v| v.checked_add(dm))
                        .and_then(|v| v.checked_add(B_SCORER_HEAP_BND))
                        .ok_or_else(|| error(ErrorKind::Resource))?;
                    let est = prep_est.max(
                        ret.checked_add(warm_est)
                            .ok_or_else(|| error(ErrorKind::Resource))?,
                    );
                    let bnd = prep_bnd.max(
                        ret.checked_add(warm_bnd)
                            .ok_or_else(|| error(ErrorKind::Resource))?,
                    );
                    (est, bnd, 1u16)
                } else {
                    let (r_lin_est, r_lin_bnd) = b_row_lin_bytes(w, &r_props, metric.hdr);
                    let (c_lin_est, c_lin_bnd) = b_row_lin_bytes(w, &c_props, metric.hdr);
                    let lin_est = r_lin_est.max(c_lin_est);
                    let lin_bnd = r_lin_bnd.max(c_lin_bnd);
                    let (tot_est, tot_bnd) = b_plan::cold_walk_total_bytes(
                        w,
                        h,
                        lin_est,
                        lin_bnd,
                        est_t,
                        bnd_t,
                        B_SCORER_HEAP_BND,
                        B_FEATURES_BYTES,
                    )
                    .ok_or_else(|| error(ErrorKind::Resource))?;
                    // `total = eval_scratch + output`; subtract `out_bytes` so `eval_scratch + output`
                    // equals the exact peak without double-counting `features`.
                    let est = tot_est.saturating_sub(out_bytes);
                    let bnd = tot_bnd.saturating_sub(out_bytes).max(est);
                    let st = bnd_t.clamp(1, 16) as u16;
                    (est, bnd, st)
                };
                let ctx = b_context;
                Ok(ResourcePlan::modeled(op)
                    .with_context_init(MemoryFootprint::host_only(ctx))
                    .with_eval_scratch(MemoryFootprint::host_only(amount(est_s, bnd_s)))
                    .with_output(MemoryFootprint::host_only(MemoryAmount::exact(out_bytes)))
                    .with_wall_ms(wall_ms(px, B_COLD_NS_PER_PX, est_t))
                    .with_max_scaling_threads(scale_t)
                    .with_concurrency(lanes))
            } else {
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
        }
        OperationKind::PreparePatchSession => {
            if want_map {
                return Err(error(ErrorKind::UnsupportedRequest));
            }
            let c = query.effective_candidate();
            let props = validate_zensim_spec(c, metric.hdr)?;
            let px = check_dims_and_limits(c.width(), c.height(), metric, query)?;
            if let Some((bw, bh)) = bound_size
                && c.size() != (bw, bh)
            {
                return Err(error(ErrorKind::DimensionMismatch));
            }
            let (w, h) = (c.width() as usize, c.height() as usize);
            let (lin_est, lin_bnd) = b_row_lin_bytes(w, &props, metric.hdr);
            let ret = crate::moments2::patch::retained_bytes_estimate(w, h)
                .ok_or_else(|| error(ErrorKind::Resource))?;
            let row_xyb = (w
                .checked_next_multiple_of(16)
                .and_then(|v| v.checked_add(16))
                .ok_or_else(|| error(ErrorKind::Resource))? as u64)
                .checked_mul(3 * 4)
                .ok_or_else(|| error(ErrorKind::Resource))?;
            let prep_est = ret
                .checked_add(row_xyb)
                .and_then(|v| v.checked_add(lin_est))
                .and_then(|v| v.checked_add(B_SCORER_HEAP_EST))
                .ok_or_else(|| error(ErrorKind::Resource))?;
            let prep_bnd = ret
                .checked_add(row_xyb)
                .and_then(|v| v.checked_add(lin_bnd))
                .and_then(|v| v.checked_add(B_SCORER_HEAP_BND))
                .ok_or_else(|| error(ErrorKind::Resource))?;
            Ok(ResourcePlan::modeled(op)
                .with_context_init(MemoryFootprint::host_only(b_context))
                .with_prepare_peak(MemoryFootprint::host_only(amount(prep_est, prep_bnd)))
                .with_retained(MemoryFootprint::host_only(MemoryAmount::exact(ret)))
                .with_wall_ms(wall_ms(px, B_EVAL_NS_PER_PX, 1))
                .with_max_scaling_threads(1))
        }
        OperationKind::PatchProbe { region } => {
            if want_map {
                return Err(error(ErrorKind::UnsupportedRequest));
            }
            let (bw, bh) = bound_size.unwrap_or_else(|| query.reference().size());
            let c = query.effective_candidate();
            let _ = validate_zensim_spec(c, metric.hdr)?;
            let _ = check_dims_and_limits(region.width, region.height, metric, query)?;
            if region.x.checked_add(region.width).is_none_or(|e| e > bw)
                || region.y.checked_add(region.height).is_none_or(|e| e > bh)
                || query
                    .candidate()
                    .is_some_and(|cand| cand.size() != (region.width, region.height))
            {
                return Err(error(ErrorKind::DimensionMismatch));
            }
            let (scratch_single, scratch_dual) =
                crate::moments2::patch::patch_scratch_bytes_estimate(
                    bw as usize,
                    bh as usize,
                    region.width as usize,
                    region.height as usize,
                )
                .ok_or_else(|| error(ErrorKind::Resource))?;
            let est_s = scratch_single
                .checked_add(B_SCORER_HEAP_EST)
                .ok_or_else(|| error(ErrorKind::Resource))?;
            let owned_feat_bnd = if delivery == OutputDelivery::Owned {
                B_FEATURES_BYTES
            } else {
                0
            };
            // Upper bound includes the second staged buffer slot used by `StagedPatchSession`.
            let bnd_s = scratch_dual
                .checked_add(B_SCORER_HEAP_BND)
                .and_then(|v| v.checked_add(owned_feat_bnd))
                .ok_or_else(|| error(ErrorKind::Resource))?;
            let out_bytes = if delivery == OutputDelivery::Lending {
                0
            } else {
                B_FEATURES_BYTES
            };
            let halo_px = (u64::from(region.width) + 10)
                .min(u64::from(bw))
                .saturating_mul((u64::from(region.height) + 10).min(u64::from(bh)));
            Ok(ResourcePlan::modeled(op)
                .with_context_init(MemoryFootprint::host_only(b_context))
                .with_eval_scratch(MemoryFootprint::host_only(amount(est_s, bnd_s)))
                .with_output(MemoryFootprint::host_only(MemoryAmount::exact(out_bytes)))
                .with_wall_ms(wall_ms(halo_px, B_EVAL_NS_PER_PX, 1))
                .with_max_scaling_threads(1)
                .with_concurrency(lanes))
        }
        _ => Err(error(ErrorKind::UnsupportedRequest)),
    }
}

impl Metric for ZenpsyMetric {
    type Output = ZenpsyEvaluation;
    fn id(&self) -> MetricId {
        let id = MetricId::new("zensim", api::implementation!(1))
            .with_variant(match self.metric.profile() {
                ZensimProfile::B => "b",
                _ => "a",
            })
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
            (ZensimProfile::B, Some(o))
                if o.masking_strength == Some(4.0)
                    && o.sqrt
                    && !o.include_edge_mse
                    && !o.include_hf =>
            {
                Some(("1363.80", "1.8078"))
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
        &SCORES
    }
    fn map_specs(&self) -> &[ScoreSpec] {
        Self::profile_map_specs(self.metric.profile())
    }
    fn min_size(&self) -> Option<(u32, u32)> {
        Some((1, 1))
    }
    fn preferred_input_format(&self) -> InputFormatPreference {
        match self.hdr {
            None => InputFormatPreference::SrgbU8Packed,
            // Linear HDR samples must be absolute nits (no relative diffuse_white metadata).
            Some(HdrEncoding::Linear) => InputFormatPreference::LinearRgbF32Packed,
            Some(HdrEncoding::Pq { .. } | HdrEncoding::Hlg { .. }) => {
                InputFormatPreference::Unspecified
            }
        }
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
                .sum::<usize>()
            + self
                .reference
                .b_ref
                .as_deref()
                .map_or(0, |b| b.memory_bytes())) as u64
    }
    fn run_into(
        factory: &ZenpsyMetric,
        reference: &PrecomputedReference,
        candidate: &FrameView<'_>,
        opts: EvalOpts<'_>,
        scratch: &mut ZensimScratch,
        map_out: &mut Vec<f32>,
        dir_maps_out: &mut [Vec<f32>; 2],
    ) -> MetricResult<ZensimResult> {
        let z = factory.configured(opts)?;
        let source = Source::new(candidate, factory.hdr, opts)?;
        crate::metric::validate_ref_match(reference, &source).map_err(native)?;
        crate::metric::check_within_max_pixels(source.width(), source.height(), z.max_pixels())
            .map_err(native)?;
        let b_cfg = factory.b_map_cfg(opts);
        let result = if let Some(warm) = reference.b_ref.as_deref() {
            crate::moments2::compute_b_retained_into(
                &z,
                warm,
                &source,
                &mut scratch.b_scratch,
                b_cfg,
                opts.pulse(),
            )
            .map_err(native)?
        } else if let Some((dm_opts, skip)) = b_cfg {
            let r = opts.map_request();
            let want = [
                r.wants_key(MAP_KEY),
                r.wants_key(DIAGNOSTIC_DETAIL_LOSS_KEY),
                r.wants_key(DIAGNOSTIC_ARTIFACT_KEY),
            ];
            let (result, [map, det, art]) = z
                .compute_with_ref_maps_pulse(reference, &source, dm_opts, want, skip, opts.pulse())
                .map_err(native)?;
            *map_out = map;
            *dir_maps_out = [det, art];
            result
        } else {
            z.compute_with_ref_into_pulse(reference, &source, scratch, opts.pulse())
                .map_err(native)?
        };
        opts.checkpoint()?;
        Ok(result)
    }
    fn run(&mut self, candidate: &FrameView<'_>, opts: EvalOpts<'_>) -> MetricResult<ZensimResult> {
        Self::run_into(
            &self.factory,
            &self.reference,
            candidate,
            opts,
            &mut self.scratch,
            &mut self.map,
            &mut self.dir_maps,
        )
    }
    fn run_score(
        &mut self,
        candidate: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Option<f64>> {
        let z = self.factory.configured(opts)?;
        let source = Source::new(candidate, self.factory.hdr, opts)?;
        crate::metric::validate_ref_match(&self.reference, &source).map_err(native)?;
        crate::metric::check_within_max_pixels(source.width(), source.height(), z.max_pixels())
            .map_err(native)?;
        let skip = opts.skip_scores() && opts.diagnostics();
        if let Some(warm) = self.reference.b_ref.as_deref() {
            let score = crate::moments2::compute_b_retained_score_into(
                &z,
                warm,
                &source,
                &mut self.scratch.b_scratch,
                self.factory.b_map_cfg(opts),
                opts.pulse(),
            )
            .map_err(native)?;
            opts.checkpoint()?;
            return Ok((!skip).then_some(score));
        }
        Ok((!skip).then_some(self.run(candidate, opts)?.score()))
    }
    fn maps_for(&self, opts: EvalOpts<'_>) -> [&[f32]; 3] {
        let r = opts.map_request();
        let dm: &[f32] = if !r.wants_key(MAP_KEY) {
            &[]
        } else if self.reference.b_ref.is_some() {
            &self.scratch.b_scratch.diffmap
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
        &SCORES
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
    fn evaluate_shared(
        &self,
        candidate: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Output> {
        let mut scratch = ZensimScratch::new();
        let mut map = Vec::new();
        let mut dir_maps: [Vec<f32>; 2] = Default::default();
        let result = Self::run_into(
            &self.factory,
            &self.reference,
            candidate,
            opts,
            &mut scratch,
            &mut map,
            &mut dir_maps,
        )?;
        let r = opts.map_request();
        let out_map = if !r.wants_key(MAP_KEY) {
            Vec::new()
        } else if self.reference.b_ref.is_some() {
            scratch.b_scratch.diffmap
        } else {
            map
        };
        let out_dir = [
            if r.wants_key(DIAGNOSTIC_DETAIL_LOSS_KEY) {
                core::mem::take(&mut dir_maps[0])
            } else {
                Vec::new()
            },
            if r.wants_key(DIAGNOSTIC_ARTIFACT_KEY) {
                core::mem::take(&mut dir_maps[1])
            } else {
                Vec::new()
            },
        ];
        Ok(ZenpsyEvaluation {
            result,
            map: out_map,
            dir_maps: out_dir,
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
impl PrepareRegion for ZenpsyReference {
    type Region<'a> = ZenpsyRegion<'a>;
    fn region_memory(&self, _w: u32, _h: u32) -> Option<ReferenceMemory> {
        Some(ReferenceMemory::new(0, None))
    }
    fn region_alignment_pixels(&self) -> Option<u32> {
        self.reference.b_ref.is_some().then_some(8)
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
        let plan = plan_zensim(
            &self.factory,
            OperationKind::PrepareRegion { region },
            query,
            Some((
                self.reference.width() as u32,
                self.reference.height() as u32,
            )),
        )?;
        warm.region((
            region.x as usize,
            region.y as usize,
            region.width as usize,
            region.height as usize,
        ))
        .map_err(|e| {
            if e == ZensimError::InvalidRegion {
                error(ErrorKind::InvalidInput)
            } else {
                native(e)
            }
        })?;
        Ok(plan)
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
                error(ErrorKind::InvalidInput)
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
            self.factory.b_map_cfg(opts),
            opts.pulse(),
        )
        .map_err(native)?;
        opts.checkpoint()?;
        Ok(result)
    }
    fn run_score(
        &mut self,
        candidate: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Option<f64>> {
        let z = self.factory.configured(opts)?;
        let source = Source::new(candidate, self.factory.hdr, opts)?;
        crate::metric::check_within_max_pixels(source.width(), source.height(), z.max_pixels())
            .map_err(native)?;
        let score = crate::moments2::compute_b_view_score_pulse(
            &z,
            &self.view,
            &source,
            &mut self.scratch.b_scratch,
            self.factory.b_map_cfg(opts),
            opts.pulse(),
        )
        .map_err(native)?;
        opts.checkpoint()?;
        Ok((!(opts.skip_scores() && opts.diagnostics())).then_some(score))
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
    fn score_specs(&self) -> &[ScoreSpec] {
        &SCORES
    }
    fn map_specs(&self) -> &[ScoreSpec] {
        &A_MAPS[..1]
    }
    fn is_deterministic(&self) -> bool {
        true
    }
    fn release_scratch(&mut self) {
        self.scratch = ZensimScratch::new();
    }
    fn plan_eval(&self, query: &ResourceQuery<'_>) -> MetricResult<ResourcePlan> {
        plan_zensim(
            &self.factory,
            OperationKind::WarmRegionEvaluate { region: self.rect },
            query,
            Some((self.rect.width, self.rect.height)),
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
            dir_maps: Default::default(),
            size: candidate.size(),
            emit_score: !(opts.skip_scores() && opts.diagnostics()),
        })
    }
    fn evaluate_shared(
        &self,
        candidate: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Output> {
        let z = self.factory.configured(opts)?;
        let source = Source::new(candidate, self.factory.hdr, opts)?;
        crate::metric::check_within_max_pixels(source.width(), source.height(), z.max_pixels())
            .map_err(native)?;
        let mut scratch = ZensimScratch::new();
        let result = crate::moments2::compute_b_view_pulse(
            &z,
            &self.view,
            &source,
            &mut scratch.b_scratch,
            self.factory.b_map_cfg(opts),
            opts.pulse(),
        )
        .map_err(native)?;
        opts.checkpoint()?;
        let map = if opts.diagnostics() {
            scratch.b_scratch.diffmap
        } else {
            Vec::new()
        };
        Ok(ZenpsyEvaluation {
            result,
            map,
            dir_maps: Default::default(),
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
            maps: [self.map(opts), &[], &[]],
            size: candidate.size(),
        }))
    }
}
impl ZenpsyPatchSession<'_> {
    #[inline]
    fn size(&self) -> (u32, u32) {
        let (w, h) = self.session.size();
        (w as u32, h as u32)
    }

    fn check_patch_opts(&self, opts: EvalOpts<'_>) -> MetricResult<()> {
        let _ = self.factory.configured(opts)?;
        if opts.diagnostics() {
            return Err(error(ErrorKind::UnsupportedRequest));
        }
        Ok(())
    }
}

impl PreparePatchSession for ZenpsyReference {
    type Session<'a> = ZenpsyPatchSession<'a>;

    fn supports_patch_session(&self) -> bool {
        self.reference.b_ref.is_some()
    }

    fn patch_session_memory(&self) -> Option<ReferenceMemory> {
        self.reference.b_ref.as_deref()?;
        let ret = crate::moments2::patch::retained_bytes_estimate(
            self.reference.width(),
            self.reference.height(),
        )?;
        Some(ReferenceMemory::new(ret, None))
    }

    fn patch_halo_pixels(&self) -> Option<u32> {
        self.reference
            .b_ref
            .as_ref()
            .map(|_| crate::moments2::patch::PATCH_HALO_PIXELS)
    }

    fn plan_patch_session(&self, query: &ResourceQuery<'_>) -> MetricResult<ResourcePlan> {
        let _ = self
            .reference
            .b_ref
            .as_deref()
            .ok_or_else(|| error(ErrorKind::UnsupportedRequest))?;
        plan_zensim(
            &self.factory,
            OperationKind::PreparePatchSession,
            query,
            Some((
                self.reference.width() as u32,
                self.reference.height() as u32,
            )),
        )
    }

    fn warm_patch_session<'a>(
        &'a self,
        baseline: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Session<'a>> {
        let z = self.factory.configured(opts)?;
        if opts.diagnostics() {
            return Err(error(ErrorKind::UnsupportedRequest));
        }
        let warm = self
            .reference
            .b_ref
            .as_deref()
            .ok_or_else(|| error(ErrorKind::UnsupportedRequest))?;
        let source = Source::new(baseline, self.factory.hdr, opts)?;
        crate::metric::check_within_max_pixels(source.width(), source.height(), z.max_pixels())
            .map_err(native)?;
        let session =
            crate::moments2::patch::WarmBPatchSession::new(warm.view(), &source, opts.pulse())
                .map_err(native)?;
        opts.checkpoint()?;
        Ok(ZenpsyPatchSession {
            factory: self.factory.clone(),
            session,
        })
    }
}

impl PreparePatchSession for ZenpsyRegion<'_> {
    type Session<'a>
        = ZenpsyPatchSession<'a>
    where
        Self: 'a;

    fn patch_session_memory(&self) -> Option<ReferenceMemory> {
        let ret = crate::moments2::patch::retained_bytes_estimate(
            self.rect.width as usize,
            self.rect.height as usize,
        )?;
        Some(ReferenceMemory::new(ret, None))
    }

    fn patch_halo_pixels(&self) -> Option<u32> {
        Some(crate::moments2::patch::PATCH_HALO_PIXELS)
    }

    fn plan_patch_session(&self, query: &ResourceQuery<'_>) -> MetricResult<ResourcePlan> {
        plan_zensim(
            &self.factory,
            OperationKind::PreparePatchSession,
            query,
            Some((self.rect.width, self.rect.height)),
        )
    }

    fn warm_patch_session<'a>(
        &'a self,
        baseline: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Session<'a>> {
        let z = self.factory.configured(opts)?;
        if opts.diagnostics() {
            return Err(error(ErrorKind::UnsupportedRequest));
        }
        let source = Source::new(baseline, self.factory.hdr, opts)?;
        crate::metric::check_within_max_pixels(source.width(), source.height(), z.max_pixels())
            .map_err(native)?;
        let session =
            crate::moments2::patch::WarmBPatchSession::new(self.view, &source, opts.pulse())
                .map_err(native)?;
        opts.checkpoint()?;
        Ok(ZenpsyPatchSession {
            factory: self.factory.clone(),
            session,
        })
    }
}

impl PatchSession for ZenpsyPatchSession<'_> {
    type Output = ZenpsyEvaluation;

    fn is_deterministic(&self) -> bool {
        true
    }

    fn release_scratch(&mut self) {
        self.session.release_scratch();
    }

    fn plan_patch(
        &self,
        region: zp::PixelRect,
        query: &ResourceQuery<'_>,
    ) -> MetricResult<ResourcePlan> {
        plan_zensim(
            &self.factory,
            OperationKind::PatchProbe { region },
            query,
            Some(self.size()),
        )
    }

    fn with_current(
        &self,
        consumer: &mut dyn FnMut(&EvaluationRef<'_>) -> MetricResult<()>,
    ) -> MetricResult<()> {
        consumer(&EvaluationRef::new(&BorrowedEvaluation {
            score: Some(self.session.current_score()),
            maps: [&[], &[], &[]],
            size: self.size(),
        }))
    }

    fn reset_candidate(
        &mut self,
        baseline: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Output> {
        self.check_patch_opts(opts)?;
        let source = Source::new(baseline, self.factory.hdr, opts)?;
        let result = self
            .session
            .reset_candidate(&source, opts.pulse())
            .map_err(native)?;
        Ok(ZenpsyEvaluation {
            result,
            map: Vec::new(),
            dir_maps: Default::default(),
            size: self.size(),
            emit_score: true,
        })
    }

    fn probe_patch(
        &mut self,
        region: zp::PixelRect,
        patch: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Output> {
        self.check_patch_opts(opts)?;
        let source = Source::new(patch, self.factory.hdr, opts)?;
        let staged = self
            .session
            .stage_patch(
                region.x as usize,
                region.y as usize,
                region.width as usize,
                region.height as usize,
                &source,
                opts.pulse(),
            )
            .map_err(native)?;
        opts.checkpoint()?;
        Ok(ZenpsyEvaluation {
            result: staged.into_result(),
            map: Vec::new(),
            dir_maps: Default::default(),
            size: self.size(),
            emit_score: true,
        })
    }

    fn with_probe_patch(
        &mut self,
        region: zp::PixelRect,
        patch: &FrameView<'_>,
        opts: EvalOpts<'_>,
        consumer: &mut dyn FnMut(&EvaluationRef<'_>) -> MetricResult<()>,
    ) -> MetricResult<()> {
        self.check_patch_opts(opts)?;
        let source = Source::new(patch, self.factory.hdr, opts)?;
        let staged = self
            .session
            .stage_patch(
                region.x as usize,
                region.y as usize,
                region.width as usize,
                region.height as usize,
                &source,
                opts.pulse(),
            )
            .map_err(native)?;
        opts.checkpoint()?;
        consumer(&EvaluationRef::new(&BorrowedEvaluation {
            score: Some(staged.score()),
            maps: [&[], &[], &[]],
            size: self.size(),
        }))
    }

    fn apply_patch(
        &mut self,
        region: zp::PixelRect,
        patch: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Output> {
        self.check_patch_opts(opts)?;
        let source = Source::new(patch, self.factory.hdr, opts)?;
        let staged = self
            .session
            .stage_patch(
                region.x as usize,
                region.y as usize,
                region.width as usize,
                region.height as usize,
                &source,
                opts.pulse(),
            )
            .map_err(native)?;
        opts.checkpoint()?;
        self.session.commit_staged(&staged);
        Ok(ZenpsyEvaluation {
            result: staged.into_result(),
            map: Vec::new(),
            dir_maps: Default::default(),
            size: self.size(),
            emit_score: true,
        })
    }

    fn with_apply_patch(
        &mut self,
        region: zp::PixelRect,
        patch: &FrameView<'_>,
        opts: EvalOpts<'_>,
        consumer: &mut dyn FnMut(&EvaluationRef<'_>) -> MetricResult<()>,
    ) -> MetricResult<()> {
        self.check_patch_opts(opts)?;
        let source = Source::new(patch, self.factory.hdr, opts)?;
        let staged = self
            .session
            .stage_patch(
                region.x as usize,
                region.y as usize,
                region.width as usize,
                region.height as usize,
                &source,
                opts.pulse(),
            )
            .map_err(native)?;
        opts.checkpoint()?;
        self.session.commit_staged(&staged);
        consumer(&EvaluationRef::new(&BorrowedEvaluation {
            score: Some(staged.score()),
            maps: [&[], &[], &[]],
            size: self.size(),
        }))
    }

    fn try_patch(
        &mut self,
        region: zp::PixelRect,
        patch: &FrameView<'_>,
        opts: EvalOpts<'_>,
        decide: &mut dyn FnMut(&EvaluationRef<'_>) -> MetricResult<PatchDecision>,
    ) -> MetricResult<PatchDecision> {
        self.check_patch_opts(opts)?;
        let source = Source::new(patch, self.factory.hdr, opts)?;
        let staged = self
            .session
            .stage_patch(
                region.x as usize,
                region.y as usize,
                region.width as usize,
                region.height as usize,
                &source,
                opts.pulse(),
            )
            .map_err(native)?;
        opts.checkpoint()?;
        let decision = decide(&EvaluationRef::new(&BorrowedEvaluation {
            score: Some(staged.score()),
            maps: [&[], &[], &[]],
            size: self.size(),
        }))?;
        if decision == PatchDecision::Commit {
            self.session.commit_staged(&staged);
        }
        Ok(decision)
    }

    fn as_staged(&self) -> Option<&dyn StagedPatchSession<Output = Self::Output>> {
        Some(self)
    }

    fn as_staged_mut(&mut self) -> Option<&mut dyn StagedPatchSession<Output = Self::Output>> {
        Some(self)
    }
}

impl StagedPatchSession for ZenpsyPatchSession<'_> {
    fn has_staged(&self) -> bool {
        self.session.has_saved()
    }

    fn stage_patch(
        &mut self,
        region: zp::PixelRect,
        patch: &FrameView<'_>,
        opts: EvalOpts<'_>,
        decide: &mut dyn FnMut(&EvaluationRef<'_>) -> MetricResult<StageDecision>,
    ) -> MetricResult<StageDecision> {
        self.check_patch_opts(opts)?;
        let source = Source::new(patch, self.factory.hdr, opts)?;
        let staged = self
            .session
            .stage_patch(
                region.x as usize,
                region.y as usize,
                region.width as usize,
                region.height as usize,
                &source,
                opts.pulse(),
            )
            .map_err(native)?;
        opts.checkpoint()?;
        let decision = decide(&EvaluationRef::new(&BorrowedEvaluation {
            score: Some(staged.score()),
            maps: [&[], &[], &[]],
            size: self.size(),
        }))?;
        if decision == StageDecision::KeepAsBest {
            self.session.keep_last_staged_as_best(staged);
        }
        Ok(decision)
    }

    fn commit_staged(&mut self) -> MetricResult<()> {
        if self.session.commit_saved() {
            Ok(())
        } else {
            Err(error(ErrorKind::InvalidConfig))
        }
    }

    fn discard_staged(&mut self) {
        self.session.discard_saved();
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
        &SCORES
    }
    fn map_specs(&self) -> &[ScoreSpec] {
        ZenpsyMetric::profile_map_specs(self.profile())
    }
    fn min_size(&self) -> Option<(u32, u32)> {
        Some((1, 1))
    }
    fn preferred_input_format(&self) -> InputFormatPreference {
        InputFormatPreference::SrgbU8Packed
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
                        let want = if profile == ZensimProfile::A { 3 } else { 1 };
                        assert_eq!(mapped.maps().count(), want);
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
        assert_eq!(warm.region_alignment_pixels(), Some(8));
        assert_eq!(
            kind(warm.warm_region(zp::PixelRect::new(1, 0, 64, 64), EvalOpts::new())),
            ErrorKind::InvalidInput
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
        check_steer(
            &ZenpsyMetric::for_rdo(ZensimProfile::B),
            "1363.80",
            "1.8078",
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

        for p in [ZensimProfile::A, ZensimProfile::B] {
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
