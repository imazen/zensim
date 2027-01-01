//! `zenpsy_api::FrameView` admission, native zero-copy `ImageInput` borrowing, and error mapping.

use std::sync::LazyLock;

use api::zenpixels::{
    AlphaMode, ColorSpace, DiffuseWhite, Orientation, PlaneFormat, PlaneRole, Primaries,
    SampleLayout, SampleType, SignalRange, Transfer, formats,
};
use zenpsy_api as api;
use zenpsy_api::whereat::At;
use zenpsy_api::{
    Direction, ErrorKind, FrameLayoutSpec, FrameSpec, FrameView, MapNormalization, MetricError,
    MetricResult, ScoreScale, ScoreSpec, SpatialPooling,
};

use crate::c::input::{ColorKind, ImageInput};

pub(crate) const METRIC_FAMILY: &str = "zensim-c";

/// Primary calibrated JND scalar score key (`Direction::Lower`, `perfect = 0.0`).
pub const SCORE_KEY: &str = "zensimc_jnd";

/// Primary ranking-only RDO scalar score key (`Direction::Lower`, `perfect = 0.0`).
pub const ZERO_AIC_SCORE_KEY: &str = "zensimc_zero_aic";

/// Primary 1:1 non-negative spatial error density map key (`mean(map) == score`).
pub const MAP_KEY: &str = "zensimc.diffmap";

pub(crate) const MIN_SIZE: (u32, u32) = (8, 8);

pub(crate) static SCORE_SPECS: LazyLock<[ScoreSpec; 1]> = LazyLock::new(|| {
    [ScoreSpec::new(SCORE_KEY, Direction::Lower)
        .with_unit("JND")
        .with_perfect(0.0)
        .with_scale(ScoreScale::PerceptualDistance)]
});

pub(crate) static ZERO_AIC_SCORE_SPECS: LazyLock<[ScoreSpec; 1]> = LazyLock::new(|| {
    [ScoreSpec::new(ZERO_AIC_SCORE_KEY, Direction::Lower)
        .with_unit("dist")
        .with_perfect(0.0)
        .with_scale(ScoreScale::PerceptualDistance)]
});

pub(crate) static MAP_SPECS_LE_JND: LazyLock<[ScoreSpec; 1]> = LazyLock::new(|| {
    [ScoreSpec::new(MAP_KEY, Direction::Lower)
        .with_unit("JND")
        .with_perfect(0.0)
        .with_scale(ScoreScale::LinearEnergy)
        .with_map_normalization(MapNormalization::Density)
        .with_spatial_pooling(SpatialPooling::Mean)]
});

pub(crate) static MAP_SPECS_LE_DIST: LazyLock<[ScoreSpec; 1]> = LazyLock::new(|| {
    [ScoreSpec::new(MAP_KEY, Direction::Lower)
        .with_unit("dist")
        .with_perfect(0.0)
        .with_scale(ScoreScale::LinearEnergy)
        .with_map_normalization(MapNormalization::Density)
        .with_spatial_pooling(SpatialPooling::Mean)]
});

pub(crate) static MAP_SPECS_PD_JND: LazyLock<[ScoreSpec; 1]> = LazyLock::new(|| {
    [ScoreSpec::new(MAP_KEY, Direction::Lower)
        .with_unit("JND")
        .with_perfect(0.0)
        .with_scale(ScoreScale::PerceptualDistance)
        .with_map_normalization(MapNormalization::Density)
        .with_spatial_pooling(SpatialPooling::Mean)]
});

pub(crate) static MAP_SPECS_PD_DIST: LazyLock<[ScoreSpec; 1]> = LazyLock::new(|| {
    [ScoreSpec::new(MAP_KEY, Direction::Lower)
        .with_unit("dist")
        .with_perfect(0.0)
        .with_scale(ScoreScale::PerceptualDistance)
        .with_map_normalization(MapNormalization::Density)
        .with_spatial_pooling(SpatialPooling::Mean)]
});

#[inline]
pub(crate) fn map_specs_for(
    scale: crate::c::model::ZensimCScaleKind,
    is_perceptual_distance: bool,
) -> &'static [ScoreSpec] {
    match (is_perceptual_distance, scale) {
        (false, crate::c::model::ZensimCScaleKind::Jnd) => &*MAP_SPECS_LE_JND,
        (false, crate::c::model::ZensimCScaleKind::ZeroAic) => &*MAP_SPECS_LE_DIST,
        (true, crate::c::model::ZensimCScaleKind::Jnd) => &*MAP_SPECS_PD_JND,
        (true, crate::c::model::ZensimCScaleKind::ZeroAic) => &*MAP_SPECS_PD_DIST,
    }
}

pub(crate) fn err(kind: ErrorKind) -> At<MetricError> {
    api::whereat::at(MetricError::new(kind).with_metric(METRIC_FAMILY))
}

pub(crate) fn err_msg(kind: ErrorKind, msg: &'static str) -> At<MetricError> {
    api::whereat::at(
        MetricError::new(kind)
            .with_metric(METRIC_FAMILY)
            .with_message(msg),
    )
}

fn reserved<T>(len: usize) -> MetricResult<Vec<T>> {
    let mut v = Vec::new();
    v.try_reserve_exact(len)
        .map_err(|_| err(ErrorKind::Resource))?;
    Ok(v)
}

/// Strictly validated native pixel domain accepted by [`crate::c::ZensimC`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum NativeDomain {
    SrgbU8,
    DisplayP3U8,
    Linear709PackedF32,
    Linear709PlanarF32,
    Bt2020PqU16,
    DisplayP3PqU16,
}

pub(crate) fn classify_frame_spec(spec: &FrameSpec) -> MetricResult<NativeDomain> {
    if spec.orientation() != Orientation::Identity {
        return Err(err_msg(
            ErrorKind::UnsupportedInput,
            "pending non-identity orientation must be applied before scoring",
        ));
    }
    let (w, h) = spec.size();
    if w == 0 || h == 0 {
        return Err(err(ErrorKind::InvalidInput));
    }
    if w < MIN_SIZE.0 || h < MIN_SIZE.1 {
        return Err(err(ErrorKind::TooSmall));
    }
    classify_frame_format(spec)
}

/// Format/color-space/orientation admission shared across planning, full-frame scoring, and
/// arbitrary-size patch packing (without enforcing full-frame `MIN_SIZE`).
pub(crate) fn classify_frame_format(spec: &FrameSpec) -> MetricResult<NativeDomain> {
    if spec.orientation() != Orientation::Identity {
        return Err(err_msg(
            ErrorKind::UnsupportedInput,
            "pending non-identity orientation must be applied before scoring",
        ));
    }
    match spec.layout() {
        FrameLayoutSpec::Packed(fmt) => {
            if fmt == &formats::RGB8_SRGB {
                return Ok(NativeDomain::SrgbU8);
            }
            if fmt == &formats::RGBF32_LINEAR {
                return Ok(NativeDomain::Linear709PackedF32);
            }
            if let ColorSpace::Rgb {
                primaries,
                transfer,
                range,
                alpha,
                diffuse_white,
                ..
            } = fmt.color()
            {
                let no_alpha = matches!(alpha, AlphaMode::None | AlphaMode::Opaque);
                let bt2408_ok =
                    diffuse_white.is_none() || *diffuse_white == Some(DiffuseWhite::BT2408);
                if no_alpha && *range == SignalRange::Full {
                    match (fmt.layout(), *primaries, *transfer) {
                        (SampleLayout::RGB8, Primaries::Bt709, Transfer::Srgb) => {
                            return Ok(NativeDomain::SrgbU8);
                        }
                        (SampleLayout::RGB8, Primaries::DisplayP3, Transfer::Srgb) => {
                            return Ok(NativeDomain::DisplayP3U8);
                        }
                        (SampleLayout::RGBF32, Primaries::Bt709, Transfer::Linear) if bt2408_ok => {
                            return Ok(NativeDomain::Linear709PackedF32);
                        }
                        (SampleLayout::RGB16, Primaries::Bt2020, Transfer::Pq) => {
                            return Ok(NativeDomain::Bt2020PqU16);
                        }
                        (SampleLayout::RGB16, Primaries::DisplayP3, Transfer::Pq) => {
                            return Ok(NativeDomain::DisplayP3PqU16);
                        }
                        _ => {}
                    }
                }
            }
            Err(err_msg(
                ErrorKind::UnsupportedInput,
                "unsupported packed pixel format",
            ))
        }
        FrameLayoutSpec::Planar(p) => {
            if spec.is_linear_srgb_f32_planar() {
                return Ok(NativeDomain::Linear709PlanarF32);
            }
            if p.planes().len() == 3
                && p.matrix_coefficients().is_none()
                && p.signal_range().is_none_or(|r| r == SignalRange::Full)
                && p.alpha_mode()
                    .is_none_or(|a| matches!(a, AlphaMode::None | AlphaMode::Opaque))
                && matches!(
                    p.color(),
                    Some(ColorSpace::Rgb {
                        primaries: Primaries::Bt709,
                        transfer: Transfer::Linear,
                        range: SignalRange::Full,
                        diffuse_white,
                        ..
                    }) if diffuse_white.is_none() || *diffuse_white == Some(DiffuseWhite::BT2408)
                )
                && p.planes()[0] == PlaneFormat::new(PlaneRole::R, SampleType::F32)
                && p.planes()[1] == PlaneFormat::new(PlaneRole::G, SampleType::F32)
                && p.planes()[2] == PlaneFormat::new(PlaneRole::B, SampleType::F32)
            {
                return Ok(NativeDomain::Linear709PlanarF32);
            }
            Err(err_msg(
                ErrorKind::UnsupportedInput,
                "unsupported planar layout (only 3-plane F32 Linear BT.709 is native)",
            ))
        }
        _ => Err(err_msg(
            ErrorKind::UnsupportedInput,
            "unsupported frame layout",
        )),
    }
}

fn bytes_f32_all_finite(bytes: &[u8]) -> bool {
    if let Ok(floats) = bytemuck::try_cast_slice::<u8, f32>(bytes) {
        return floats.iter().all(|v| v.is_finite());
    }
    let (chunks, _) = bytes.as_chunks::<4>();
    chunks.iter().all(|&c| f32::from_ne_bytes(c).is_finite())
}

pub(crate) fn validate_active_f32_finite(
    frame: &FrameView<'_>,
    domain: NativeDomain,
) -> MetricResult<()> {
    match (frame, domain) {
        (FrameView::Packed(p), NativeDomain::Linear709PackedF32) => {
            let w_bytes = p.width() as usize * 3 * 4;
            for y in 0..p.height() {
                let row = p.row(y);
                if row.len() < w_bytes {
                    return Err(err(ErrorKind::InvalidInput));
                }
                if !bytes_f32_all_finite(&row[..w_bytes]) {
                    return Err(err_msg(
                        ErrorKind::InvalidInput,
                        "non-finite f32 sample in active pixel row",
                    ));
                }
            }
        }
        (FrameView::Planar(p), NativeDomain::Linear709PlanarF32) => {
            let w_bytes = p.width() as usize * 4;
            for plane in p.planes() {
                for y in 0..p.height() {
                    let row = plane.row(y);
                    if row.len() < w_bytes {
                        return Err(err(ErrorKind::InvalidInput));
                    }
                    if !bytes_f32_all_finite(&row[..w_bytes]) {
                        return Err(err_msg(
                            ErrorKind::InvalidInput,
                            "non-finite f32 sample in active planar row",
                        ));
                    }
                }
            }
        }
        _ => {}
    }
    Ok(())
}

enum OwnedPixels {
    U8 { rgb: Vec<u8>, color: ColorKind },
    U16 { rgb: Vec<u16>, color: ColorKind },
    Linear709F32(Vec<f32>),
}

impl OwnedPixels {
    fn as_input(&self, w: usize, h: usize) -> ImageInput<'_> {
        match self {
            Self::U8 { rgb, color } => ImageInput::U8 {
                rgb,
                w,
                h,
                color: *color,
            },
            Self::U16 { rgb, color } => ImageInput::U16 {
                rgb,
                w,
                h,
                color: *color,
            },
            Self::Linear709F32(rgb) => ImageInput::Linear709RgbF32 {
                rgb,
                stride_floats: w * 3,
                w,
                h,
            },
        }
    }

    fn from_frame(frame: &FrameView<'_>, domain: NativeDomain) -> MetricResult<Self> {
        let (w, h) = frame.size();
        let n3 = (w as usize)
            .checked_mul(h as usize)
            .and_then(|n| n.checked_mul(3))
            .ok_or_else(|| err(ErrorKind::Resource))?;
        match (frame, domain) {
            (FrameView::Packed(p), NativeDomain::SrgbU8 | NativeDomain::DisplayP3U8) => {
                let mut rgb = reserved::<u8>(n3)?;
                let row_bytes = w as usize * 3;
                for y in 0..h {
                    rgb.extend_from_slice(&p.row(y)[..row_bytes]);
                }
                let color = if domain == NativeDomain::DisplayP3U8 {
                    ColorKind::DisplayP3U8
                } else {
                    ColorKind::SrgbU8
                };
                Ok(Self::U8 { rgb, color })
            }
            (FrameView::Packed(p), NativeDomain::Bt2020PqU16 | NativeDomain::DisplayP3PqU16) => {
                let mut rgb = reserved::<u16>(n3)?;
                let row_bytes = w as usize * 6;
                for y in 0..h {
                    let row = &p.row(y)[..row_bytes];
                    for chunk in row.as_chunks::<2>().0 {
                        rgb.push(u16::from_ne_bytes(*chunk));
                    }
                }
                let color = if domain == NativeDomain::DisplayP3PqU16 {
                    ColorKind::DisplayP3PqU16
                } else {
                    ColorKind::Bt2020PqU16
                };
                Ok(Self::U16 { rgb, color })
            }
            (FrameView::Packed(p), NativeDomain::Linear709PackedF32) => {
                let mut rgb = reserved::<f32>(n3)?;
                let row_bytes = w as usize * 12;
                for y in 0..h {
                    let row = &p.row(y)[..row_bytes];
                    for chunk in row.as_chunks::<4>().0 {
                        let v = f32::from_ne_bytes(*chunk);
                        if !v.is_finite() {
                            return Err(err_msg(
                                ErrorKind::InvalidInput,
                                "non-finite f32 sample in active pixel row",
                            ));
                        }
                        rgb.push(v);
                    }
                }
                Ok(Self::Linear709F32(rgb))
            }
            (FrameView::Planar(p), NativeDomain::Linear709PlanarF32) => {
                let mut rgb = reserved::<f32>(n3)?;
                let planes = p.planes();
                for y in 0..h {
                    let r_row = planes[0].row(y);
                    let g_row = planes[1].row(y);
                    let b_row = planes[2].row(y);
                    for x in 0..w as usize {
                        let o = x * 4;
                        let rv = f32::from_ne_bytes([
                            r_row[o],
                            r_row[o + 1],
                            r_row[o + 2],
                            r_row[o + 3],
                        ]);
                        let gv = f32::from_ne_bytes([
                            g_row[o],
                            g_row[o + 1],
                            g_row[o + 2],
                            g_row[o + 3],
                        ]);
                        let bv = f32::from_ne_bytes([
                            b_row[o],
                            b_row[o + 1],
                            b_row[o + 2],
                            b_row[o + 3],
                        ]);
                        if !rv.is_finite() || !gv.is_finite() || !bv.is_finite() {
                            return Err(err_msg(
                                ErrorKind::InvalidInput,
                                "non-finite f32 sample in active planar row",
                            ));
                        }
                        rgb.push(rv);
                        rgb.push(gv);
                        rgb.push(bv);
                    }
                }
                Ok(Self::Linear709F32(rgb))
            }
            _ => Err(err(ErrorKind::UnsupportedInput)),
        }
    }
}

pub(crate) fn with_native_input<T>(
    frame: &FrameView<'_>,
    domain: NativeDomain,
    f: impl FnOnce(ImageInput<'_>) -> T,
) -> MetricResult<T> {
    let (w, h) = (frame.size().0 as usize, frame.size().1 as usize);
    match (frame, domain) {
        (FrameView::Packed(p), NativeDomain::SrgbU8 | NativeDomain::DisplayP3U8)
            if p.is_contiguous() =>
        {
            let bytes = p
                .as_contiguous_bytes()
                .ok_or_else(|| err(ErrorKind::UnsupportedInput))?;
            let color = if domain == NativeDomain::DisplayP3U8 {
                ColorKind::DisplayP3U8
            } else {
                ColorKind::SrgbU8
            };
            Ok(f(ImageInput::U8 {
                rgb: bytes,
                w,
                h,
                color,
            }))
        }
        (FrameView::Packed(p), NativeDomain::Bt2020PqU16 | NativeDomain::DisplayP3PqU16)
            if p.is_contiguous() =>
        {
            let color = if domain == NativeDomain::DisplayP3PqU16 {
                ColorKind::DisplayP3PqU16
            } else {
                ColorKind::Bt2020PqU16
            };
            if let Ok(samples) = p.as_contiguous_samples::<u16>() {
                return Ok(f(ImageInput::U16 {
                    rgb: samples,
                    w,
                    h,
                    color,
                }));
            }
            let owned = OwnedPixels::from_frame(frame, domain)?;
            let OwnedPixels::U16 { rgb: ref buf, .. } = owned else {
                unreachable!()
            };
            Ok(f(ImageInput::U16 {
                rgb: buf,
                w,
                h,
                color,
            }))
        }
        (FrameView::Packed(p), NativeDomain::Linear709PackedF32) => {
            if let Some((bytes, stride_bytes)) = p.as_strided()
                && stride_bytes % 4 == 0
                && let Ok(floats) = bytemuck::try_cast_slice::<u8, f32>(bytes)
            {
                return Ok(f(ImageInput::Linear709RgbF32 {
                    rgb: floats,
                    stride_floats: stride_bytes / 4,
                    w,
                    h,
                }));
            }
            let owned = OwnedPixels::from_frame(frame, domain)?;
            Ok(f(owned.as_input(w, h)))
        }
        (FrameView::Planar(p), NativeDomain::Linear709PlanarF32) => {
            let planes = p.planes();
            if let (Ok(Some((sr, str_r))), Ok(Some((sg, str_g))), Ok(Some((sb, str_b)))) = (
                planes[0].as_strided_samples::<f32>(),
                planes[1].as_strided_samples::<f32>(),
                planes[2].as_strided_samples::<f32>(),
            ) && str_r == str_g
                && str_r == str_b
            {
                return Ok(f(ImageInput::PlanarLinear709 {
                    planes: [sr, sg, sb],
                    stride: str_r,
                    w,
                    h,
                }));
            }
            let owned = OwnedPixels::from_frame(frame, domain)?;
            Ok(f(owned.as_input(w, h)))
        }
        _ => {
            let owned = OwnedPixels::from_frame(frame, domain)?;
            Ok(f(owned.as_input(w, h)))
        }
    }
}
