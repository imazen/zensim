//! Direct pixel input types (`ColorKind`, `ImageInput`), validation, fail-closed finiteness check,
//! and row-stripe linear Rec.709 decoder + color-space conversion.

use archmage::prelude::*;

use crate::c::color::{BT2020_TO_709, P3_TO_709};
use crate::c::color_space::{self, CleanCoreColorSpace};
use crate::c::error::{ZensimCError, ZensimCResult};

/// Borrowed, pre-validated pixel frame for direct [`ZensimC`](crate::c::ZensimC) and
/// [`ZensimCPreparedRef`](crate::c::ZensimCPreparedRef) scoring.
///
/// Construct via typed constructors ([`Self::srgb_u8`], [`Self::display_p3_u8`],
/// [`Self::display_p3_pq_u16`], [`Self::bt2020_pq_u16`], [`Self::linear_bt709_nits_f32`],
/// [`Self::linear_bt709_f32`], [`Self::planar_linear_bt709`]) so invalid sample-type /
/// color-space pairings cannot be constructed.
#[derive(Clone, Copy, Debug)]
pub struct PixelFrame<'a> {
    inner: ImageInput<'a>,
}

impl<'a> PixelFrame<'a> {
    /// Packed 8-bit sRGB (`[r, g, b, ...]`, length `>= width * height * 3`).
    #[track_caller]
    pub fn srgb_u8(rgb: &'a [u8], width: usize, height: usize) -> ZensimCResult<Self> {
        Self::from_validated(ImageInput::U8 {
            rgb,
            w: width,
            h: height,
            color: ColorKind::SrgbU8,
        })
    }

    /// Packed 8-bit Display P3 (`[r, g, b, ...]`, length `>= width * height * 3`).
    #[track_caller]
    pub fn display_p3_u8(rgb: &'a [u8], width: usize, height: usize) -> ZensimCResult<Self> {
        Self::from_validated(ImageInput::U8 {
            rgb,
            w: width,
            h: height,
            color: ColorKind::DisplayP3U8,
        })
    }

    /// Packed 16-bit Display P3 PQ (`[r, g, b, ...]`, ST 2084, length `>= width * height * 3`).
    #[track_caller]
    pub fn display_p3_pq_u16(rgb: &'a [u16], width: usize, height: usize) -> ZensimCResult<Self> {
        Self::from_validated(ImageInput::U16 {
            rgb,
            w: width,
            h: height,
            color: ColorKind::DisplayP3PqU16,
        })
    }

    /// Packed 16-bit BT.2020 PQ (`[r, g, b, ...]`, ST 2084, length `>= width * height * 3`).
    #[track_caller]
    pub fn bt2020_pq_u16(rgb: &'a [u16], width: usize, height: usize) -> ZensimCResult<Self> {
        Self::from_validated(ImageInput::U16 {
            rgb,
            w: width,
            h: height,
            color: ColorKind::Bt2020PqU16,
        })
    }

    /// Packed `f32` linear BT.709 RGB in absolute display nits (`cd/m²`, `203.0` = SDR diffuse white).
    #[track_caller]
    pub fn linear_bt709_nits_f32(
        rgb: &'a [f32],
        width: usize,
        height: usize,
    ) -> ZensimCResult<Self> {
        Self::from_validated(ImageInput::F32Nits {
            rgb,
            w: width,
            h: height,
        })
    }

    /// Strided interleaved `f32` extended linear BT.709 RGB (`1.0 = 203 cd/m²`, preserves negative
    /// wide-gamut and `> 1.0` HDR highlights).
    #[track_caller]
    pub fn linear_bt709_f32(
        rgb: &'a [f32],
        width: usize,
        height: usize,
        stride_floats: usize,
    ) -> ZensimCResult<Self> {
        Self::from_validated(ImageInput::Linear709RgbF32 {
            rgb,
            stride_floats,
            w: width,
            h: height,
        })
    }

    /// Planar `f32` extended linear BT.709 RGB (`[r, g, b]` planes, `1.0 = 203 cd/m²`).
    #[track_caller]
    pub fn planar_linear_bt709(
        planes: [&'a [f32]; 3],
        width: usize,
        height: usize,
        stride: usize,
    ) -> ZensimCResult<Self> {
        Self::from_validated(ImageInput::PlanarLinear709 {
            planes,
            stride,
            w: width,
            h: height,
        })
    }

    /// Width and height in pixels.
    #[must_use]
    pub const fn dims(&self) -> (usize, usize) {
        self.inner.dims()
    }

    #[inline]
    pub(crate) const fn as_input(&self) -> ImageInput<'a> {
        self.inner
    }

    #[track_caller]
    fn from_validated(inner: ImageInput<'a>) -> ZensimCResult<Self> {
        validate_image_input(inner)?;
        Ok(Self { inner })
    }
}

/// Color encoding for packed integer / linear-nit [`ImageInput`] buffers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ColorKind {
    SrgbU8,
    DisplayP3U8,
    DisplayP3PqU16,
    Bt2020PqU16,
}

/// Borrowed image input spanning SDR (`sRGB`, `Display P3`), HDR (`PQ16`, linear nits), and
/// extended linear Rec.709 (`1.0 = 203 cd/m^2`).
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub enum ImageInput<'a> {
    U8 {
        rgb: &'a [u8],
        w: usize,
        h: usize,
        color: ColorKind,
    },
    U16 {
        rgb: &'a [u16],
        w: usize,
        h: usize,
        color: ColorKind,
    },
    F32Nits {
        rgb: &'a [f32],
        w: usize,
        h: usize,
    },
    PlanarLinear709 {
        planes: [&'a [f32]; 3],
        stride: usize,
        w: usize,
        h: usize,
    },
    /// Interleaved linear Rec.709 `f32` (`[r, g, b, ...]`, BT.2408 `1.0 = 203 cd/m^2`,
    /// preserving negative wide-gamut & `> 1.0` HDR).
    Linear709RgbF32 {
        rgb: &'a [f32],
        stride_floats: usize,
        w: usize,
        h: usize,
    },
}

impl<'a> ImageInput<'a> {
    /// Width and height in pixels.
    #[must_use]
    pub const fn dims(&self) -> (usize, usize) {
        match *self {
            Self::U8 { w, h, .. }
            | Self::U16 { w, h, .. }
            | Self::F32Nits { w, h, .. }
            | Self::PlanarLinear709 { w, h, .. }
            | Self::Linear709RgbF32 { w, h, .. } => (w, h),
        }
    }
}

/// Validate that all float samples in `img` (when float-backed) are finite without mutating state.
#[allow(dead_code)]
#[track_caller]
pub(crate) fn validate_image_finite(img: ImageInput<'_>) -> ZensimCResult<()> {
    match img {
        ImageInput::U8 { .. } | ImageInput::U16 { .. } => Ok(()),
        ImageInput::F32Nits { rgb, w, h } => {
            let n = w
                .checked_mul(h)
                .and_then(|p| p.checked_mul(3))
                .ok_or_else(|| {
                    whereat::at(ZensimCError::InvalidInput("image dimensions overflow"))
                })?;
            if !all_finite_f32(&rgb[..n]) {
                return Err(whereat::at(ZensimCError::NonFiniteInput));
            }
            Ok(())
        }
        ImageInput::PlanarLinear709 {
            planes,
            stride,
            w,
            h,
        } => {
            for y in 0..h {
                let s0 = y * stride;
                if !all_finite_f32(&planes[0][s0..s0 + w])
                    || !all_finite_f32(&planes[1][s0..s0 + w])
                    || !all_finite_f32(&planes[2][s0..s0 + w])
                {
                    return Err(whereat::at(ZensimCError::NonFiniteInput));
                }
            }
            Ok(())
        }
        ImageInput::Linear709RgbF32 {
            rgb,
            stride_floats,
            w,
            h,
        } => {
            for y in 0..h {
                let s0 = y * stride_floats;
                if !all_finite_f32(&rgb[s0..s0 + w * 3]) {
                    return Err(whereat::at(ZensimCError::NonFiniteInput));
                }
            }
            Ok(())
        }
    }
}

/// Validate buffer length, stride, and [`ColorKind`] compatibility for direct [`ImageInput`].
#[track_caller]
pub(crate) fn validate_image_input(img: ImageInput<'_>) -> ZensimCResult<()> {
    match img {
        ImageInput::U8 { rgb, w, h, color } => {
            if !matches!(color, ColorKind::SrgbU8 | ColorKind::DisplayP3U8) {
                return Err(whereat::at(ZensimCError::InvalidInput(
                    "ImageInput::U8 requires ColorKind::SrgbU8 or DisplayP3U8",
                )));
            }
            let need = w
                .checked_mul(h)
                .and_then(|n| n.checked_mul(3))
                .ok_or_else(|| {
                    whereat::at(ZensimCError::InvalidInput("image dimensions overflow"))
                })?;
            if rgb.len() < need {
                return Err(whereat::at(ZensimCError::InvalidInput(
                    "ImageInput::U8 buffer shorter than w * h * 3",
                )));
            }
        }
        ImageInput::U16 { rgb, w, h, color } => {
            if !matches!(color, ColorKind::Bt2020PqU16 | ColorKind::DisplayP3PqU16) {
                return Err(whereat::at(ZensimCError::InvalidInput(
                    "ImageInput::U16 requires ColorKind::Bt2020PqU16 or DisplayP3PqU16",
                )));
            }
            let need = w
                .checked_mul(h)
                .and_then(|n| n.checked_mul(3))
                .ok_or_else(|| {
                    whereat::at(ZensimCError::InvalidInput("image dimensions overflow"))
                })?;
            if rgb.len() < need {
                return Err(whereat::at(ZensimCError::InvalidInput(
                    "ImageInput::U16 buffer shorter than w * h * 3",
                )));
            }
        }
        ImageInput::F32Nits { rgb, w, h } => {
            let need = w
                .checked_mul(h)
                .and_then(|n| n.checked_mul(3))
                .ok_or_else(|| {
                    whereat::at(ZensimCError::InvalidInput("image dimensions overflow"))
                })?;
            if rgb.len() < need {
                return Err(whereat::at(ZensimCError::InvalidInput(
                    "ImageInput::F32Nits buffer shorter than w * h * 3",
                )));
            }
        }
        ImageInput::Linear709RgbF32 {
            rgb,
            stride_floats,
            w,
            h,
        } => {
            let row_floats = w
                .checked_mul(3)
                .ok_or_else(|| whereat::at(ZensimCError::InvalidInput("image width overflow")))?;
            if h > 0 {
                if stride_floats < row_floats {
                    return Err(whereat::at(ZensimCError::InvalidInput(
                        "ImageInput::Linear709RgbF32 stride_floats < w * 3",
                    )));
                }
                let need = (h - 1)
                    .checked_mul(stride_floats)
                    .and_then(|n| n.checked_add(row_floats))
                    .ok_or_else(|| {
                        whereat::at(ZensimCError::InvalidInput(
                            "image stride dimensions overflow",
                        ))
                    })?;
                if rgb.len() < need {
                    return Err(whereat::at(ZensimCError::InvalidInput(
                        "ImageInput::Linear709RgbF32 buffer shorter than required stride footprint",
                    )));
                }
            }
        }
        ImageInput::PlanarLinear709 {
            planes,
            stride,
            w,
            h,
        } => {
            if h > 0 {
                if stride < w {
                    return Err(whereat::at(ZensimCError::InvalidInput(
                        "ImageInput::PlanarLinear709 stride < w",
                    )));
                }
                let need = (h - 1)
                    .checked_mul(stride)
                    .and_then(|n| n.checked_add(w))
                    .ok_or_else(|| {
                        whereat::at(ZensimCError::InvalidInput(
                            "image stride dimensions overflow",
                        ))
                    })?;
                if planes[0].len() < need || planes[1].len() < need || planes[2].len() < need {
                    return Err(whereat::at(ZensimCError::InvalidInput(
                        "ImageInput::PlanarLinear709 plane shorter than required stride footprint",
                    )));
                }
            }
        }
    }
    Ok(())
}

/// IEEE-754 branch-free SIMD finiteness check: `v - v` is `0.0` iff `v` is finite,
/// and `NaN` for `NaN`/`+Inf`/`-Inf`.
#[attune(_*_t, +v4(cfg(avx512)), define(f32x16))]
fn all_finite_f32_impl(token: Token, xs: &[f32]) -> bool {
    let mut acc = f32x16::zero_t(token);
    let (chunks, tail) = xs.as_chunks::<16>();
    for c in chunks {
        let v = f32x16::load_t(token, c);
        #[allow(clippy::eq_op)]
        {
            acc += v - v;
        }
    }
    let arr = acc.to_array();
    if arr.iter().any(|v| !v.is_finite()) {
        return false;
    }
    for &x in tail {
        if !x.is_finite() {
            return false;
        }
    }
    true
}

pub(crate) fn all_finite_f32(xs: &[f32]) -> bool {
    attuned!(
        all_finite_f32_impl(xs),
        [_v4(cfg(avx512)), _v3, _neon, _wasm128, _scalar]
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn convert_rows_to_color_space(
    img: ImageInput<'_>,
    y0: usize,
    rh: usize,
    lr: &mut [f32],
    lg: &mut [f32],
    lb: &mut [f32],
    out_y: &mut [f32],
    out_a: &mut [f32],
    out_b: &mut [f32],
    color_space: CleanCoreColorSpace,
) -> ZensimCResult<()> {
    let (w, _h) = img.dims();
    let lrs = &mut lr[..w];
    let lgs = &mut lg[..w];
    let lbs = &mut lb[..w];

    for ry in 0..rh {
        let y = y0 + ry;
        let dst = ry * w;
        match img {
            ImageInput::U8 { rgb, color, .. } => {
                let lut = &crate::c::color::SRGB_U8_LUT;
                let base = y * w * 3;
                let src = &rgb[base..base + w * 3];
                match color {
                    ColorKind::DisplayP3U8 => {
                        for x in 0..w {
                            let r0 = lut[src[x * 3] as usize];
                            let g0 = lut[src[x * 3 + 1] as usize];
                            let b0 = lut[src[x * 3 + 2] as usize];
                            lrs[x] = P3_TO_709[0][0] * r0 + P3_TO_709[0][1] * g0;
                            lgs[x] = P3_TO_709[1][0] * r0 + P3_TO_709[1][1] * g0;
                            lbs[x] =
                                P3_TO_709[2][0] * r0 + P3_TO_709[2][1] * g0 + P3_TO_709[2][2] * b0;
                        }
                    }
                    _ => {
                        color_space::convert_srgb_u8_slice(
                            color_space,
                            src,
                            &mut out_y[dst..dst + w],
                            &mut out_a[dst..dst + w],
                            &mut out_b[dst..dst + w],
                        );
                        continue;
                    }
                }
            }
            ImageInput::U16 { rgb, color, .. } => {
                let lut = crate::c::color::pq_u16_lut();
                let base = y * w * 3;
                let src = &rgb[base..base + w * 3];
                let m = match color {
                    ColorKind::DisplayP3PqU16 => &P3_TO_709,
                    _ => &BT2020_TO_709,
                };
                for x in 0..w {
                    let (r0, g0, b0) = (
                        lut[src[x * 3] as usize],
                        lut[src[x * 3 + 1] as usize],
                        lut[src[x * 3 + 2] as usize],
                    );
                    lrs[x] = m[0][0] * r0 + m[0][1] * g0 + m[0][2] * b0;
                    lgs[x] = m[1][0] * r0 + m[1][1] * g0 + m[1][2] * b0;
                    lbs[x] = m[2][0] * r0 + m[2][1] * g0 + m[2][2] * b0;
                }
            }
            ImageInput::F32Nits { rgb, .. } => {
                const INV203: f32 = 1.0 / 203.0;
                let base = y * w * 3;
                let src = &rgb[base..base + w * 3];
                if !all_finite_f32(src) {
                    return Err(whereat::at(ZensimCError::NonFiniteInput));
                }
                for x in 0..w {
                    lrs[x] = src[x * 3] * INV203;
                    lgs[x] = src[x * 3 + 1] * INV203;
                    lbs[x] = src[x * 3 + 2] * INV203;
                }
            }
            ImageInput::PlanarLinear709 { planes, stride, .. } => {
                let s0 = y * stride;
                let pr = &planes[0][s0..s0 + w];
                let pg = &planes[1][s0..s0 + w];
                let pb = &planes[2][s0..s0 + w];
                if !all_finite_f32(pr) || !all_finite_f32(pg) || !all_finite_f32(pb) {
                    return Err(whereat::at(ZensimCError::NonFiniteInput));
                }
                color_space::convert_lin709_slice(
                    color_space,
                    pr,
                    pg,
                    pb,
                    &mut out_y[dst..dst + w],
                    &mut out_a[dst..dst + w],
                    &mut out_b[dst..dst + w],
                );
                continue;
            }
            ImageInput::Linear709RgbF32 {
                rgb, stride_floats, ..
            } => {
                let s0 = y * stride_floats;
                let row = &rgb[s0..s0 + w * 3];
                if !all_finite_f32(row) {
                    return Err(whereat::at(ZensimCError::NonFiniteInput));
                }
                for x in 0..w {
                    lrs[x] = row[x * 3];
                    lgs[x] = row[x * 3 + 1];
                    lbs[x] = row[x * 3 + 2];
                }
            }
        }

        color_space::convert_lin709_slice(
            color_space,
            lrs,
            lgs,
            lbs,
            &mut out_y[dst..dst + w],
            &mut out_a[dst..dst + w],
            &mut out_b[dst..dst + w],
        );
    }
    Ok(())
}
