//! Adapter for zenpixels pixel types.
//!
//! Provides [`ZenpixelsSource`], a validated wrapper that implements
//! [`ImageSource`] for any zenpixels [`PixelView`] or [`PixelBuf`].
//!
//! # Supported formats
//!
//! | zenpixels format | transfer | result |
//! |------------------|----------|--------|
//! | Rgb8 | sRGB/BT.709 | `Srgb8Rgb`, Opaque |
//! | Rgba8 | sRGB/BT.709 | `Srgb8Rgba`, from alpha mode |
//! | Bgra8 | sRGB/BT.709 | `Srgb8Bgra`, from alpha mode |
//! | Rgbx8 | sRGB/BT.709 | `Srgb8Rgba`, **Opaque** (automatic) |
//! | Bgrx8 | sRGB/BT.709 | `Srgb8Bgra`, **Opaque** (automatic) |
//! | Rgba16 | sRGB/BT.709 | `Srgb16Rgba`, from alpha mode |
//! | RgbF32 | Linear | linear RGB row reader, Opaque |
//! | RgbaF32 | Linear | `LinearF32Rgba`, from alpha mode |
//!
//! Premultiplied alpha is un-premultiplied automatically (one packed allocation).
//! All other formats — including packed, strided, and banded [`PixelView`]s —
//! are borrowed directly with zero copies.
//! RGBX/BGRX padding bytes are ignored automatically (no user action needed).
//!
//! # Rejected formats
//!
//! - HDR transfers (PQ, HLG) or custom diffuse-white anchors — the `ImageSource`
//!   pipeline is SDR; use [`Zensim::compute_hdr`](crate::Zensim::compute_hdr) instead
//! - Non-linear transfer paired with float layouts (or linear transfer with integer layouts)
//! - Custom primaries, ICC, Oklab, XYZ, CMYK, grayscale, or untagged color spaces
//! - Unknown transfer — can't convert losslessly
//! - Narrow signal range — requires expansion first

use zenpixels::{
    AlphaMode as ZpAlpha, ColorSpace, PixelBuf, PixelFormat as ZpFormat, PixelView, Primaries,
    SampleLayout, SignalRange, Transfer,
};

use crate::error::UnsupportedFormat;
use crate::source::{AlphaMode, ColorPrimaries, ImageSource, PixelFormat};

enum Backing<'a> {
    /// Zero-copy borrow of packed, strided, or banded pixels.
    View(PixelView<'a>),
    /// Single tightly-packed un-premultiplied buffer (premultiplied inputs only).
    Owned { data: Vec<u8>, stride: usize },
}

/// Validated adapter wrapping zenpixels pixel data for use with zensim.
///
/// Created via [`try_from_view`](Self::try_from_view) or
/// [`try_from_buf`](Self::try_from_buf). Validates the pixel descriptor
/// and maps it to the correct zensim format, alpha mode, and color primaries.
///
/// For premultiplied alpha, the data is un-premultiplied row-by-row into a
/// single tightly packed buffer. For all other formats — including banded
/// [`PixelView`]s — the original data is borrowed with zero copies.
pub struct ZenpixelsSource<'a> {
    backing: Backing<'a>,
    width: usize,
    height: usize,
    pixel_format: PixelFormat,
    alpha_mode: AlphaMode,
    color_primaries: ColorPrimaries,
    is_rgb_f32: bool,
}

impl<'a> ZenpixelsSource<'a> {
    /// Create from a borrowed [`PixelView`].
    ///
    /// Validates the pixel descriptor and rejects unsupported formats.
    /// For premultiplied alpha, allocates and un-premultiplies the data in one pass.
    pub fn try_from_view(view: &PixelView<'a>) -> Result<Self, UnsupportedFormat> {
        if view.orientation() != zenpixels::Orientation::Identity {
            return Err(UnsupportedFormat("apply orientation before scoring"));
        }
        if view.hdr_ref().is_some_and(|hdr| !hdr.is_empty()) {
            return Err(UnsupportedFormat(
                "HDR metadata is unsupported by the SDR pipeline",
            ));
        }
        let format = view.format();
        let (pixel_format, alpha_mode, color_primaries, is_rgb_f32) = map_format(format)?;
        let width = view.width() as usize;
        let height = view.height() as usize;
        let backing = if format.alpha() == ZpAlpha::Premultiplied {
            let bpp = format.layout().bytes_per_pixel();
            let stride = width
                .checked_mul(bpp)
                .ok_or(UnsupportedFormat("image row byte size overflow"))?;
            let data = unpremultiply_view(view, width, height, format)?;
            Backing::Owned { data, stride }
        } else {
            Backing::View(view.clone())
        };
        Ok(Self {
            backing,
            width,
            height,
            pixel_format,
            alpha_mode,
            color_primaries,
            is_rgb_f32,
        })
    }

    /// Borrow an owned Zenpixels buffer using the same validation as
    /// [`try_from_view`](Self::try_from_view).
    pub fn try_from_buf(buf: &'a PixelBuf) -> Result<Self, UnsupportedFormat> {
        Self::try_from_view(&buf.as_view())
    }
}

impl ImageSource for ZenpixelsSource<'_> {
    #[inline]
    fn width(&self) -> usize {
        self.width
    }
    #[inline]
    fn height(&self) -> usize {
        self.height
    }
    #[inline]
    fn pixel_format(&self) -> PixelFormat {
        self.pixel_format
    }
    #[inline]
    fn alpha_mode(&self) -> AlphaMode {
        self.alpha_mode
    }
    #[inline]
    fn color_primaries(&self) -> ColorPrimaries {
        self.color_primaries
    }
    #[inline]
    fn row_bytes(&self, y: usize) -> &[u8] {
        if self.is_rgb_f32 {
            return &[];
        }
        let bpp = self.pixel_format.bytes_per_pixel();
        match &self.backing {
            Backing::View(view) => &view.row(y as u32)[..self.width * bpp],
            Backing::Owned { data, stride } => {
                let start = y * stride;
                &data[start..start + self.width * bpp]
            }
        }
    }
    #[inline]
    fn read_f32_rgb_row(&self, y: usize, out: &mut [[f32; 3]]) -> bool {
        if !self.is_rgb_f32 {
            return false;
        }
        let Backing::View(view) = &self.backing else {
            unreachable!("RGBF32 has no alpha and never uses owned unpremultiply storage");
        };
        let row = view.row(y as u32);
        for (pixel, bytes) in out[..self.width].iter_mut().zip(row.as_chunks::<12>().0) {
            *pixel = [
                f32::from_ne_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]),
                f32::from_ne_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]),
                f32::from_ne_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]),
            ];
        }
        true
    }
}

/// Map a zenpixels [`PixelFormat`] to zensim types.
fn map_format(
    desc: &ZpFormat,
) -> Result<(PixelFormat, AlphaMode, ColorPrimaries, bool), UnsupportedFormat> {
    let ColorSpace::Rgb {
        primaries,
        transfer,
        range,
        alpha,
        diffuse_white,
        ..
    } = *desc.color()
    else {
        return Err(match desc.color() {
            ColorSpace::Gray { .. } => UnsupportedFormat("grayscale formats not supported"),
            ColorSpace::RgbCustom { .. } => {
                UnsupportedFormat("custom RGB primaries not supported — gamut-convert first")
            }
            _ => UnsupportedFormat("unsupported color space — convert to RGB first"),
        });
    };

    if diffuse_white.is_some() {
        return Err(UnsupportedFormat(
            "custom diffuse white is not supported by the SDR ImageSource pipeline — \
             use Zensim::compute_hdr for HDR inputs",
        ));
    }

    if range != SignalRange::Full {
        return Err(UnsupportedFormat(
            "narrow/limited signal range not supported — expand to full range first",
        ));
    }

    // Validate (layout, transfer) together so float sRGB/BT.709 is never
    // silently misread as linear light, nor integer linear as sRGB.
    let (pixel_format, is_rgb_f32) = match (desc.layout(), transfer) {
        (SampleLayout::RGB8, Transfer::Srgb | Transfer::Bt709) => (PixelFormat::Srgb8Rgb, false),
        (SampleLayout::RGBA8 | SampleLayout::RGBX8, Transfer::Srgb | Transfer::Bt709) => {
            (PixelFormat::Srgb8Rgba, false)
        }
        (SampleLayout::BGRA8 | SampleLayout::BGRX8, Transfer::Srgb | Transfer::Bt709) => {
            (PixelFormat::Srgb8Bgra, false)
        }
        (SampleLayout::RGBA16, Transfer::Srgb | Transfer::Bt709) => {
            (PixelFormat::Srgb16Rgba, false)
        }
        (SampleLayout::RGBF32, Transfer::Linear) => (PixelFormat::LinearF32Rgba, true),
        (SampleLayout::RGBAF32, Transfer::Linear) => (PixelFormat::LinearF32Rgba, false),
        (_, Transfer::Pq | Transfer::Hlg(_)) => {
            return Err(UnsupportedFormat(
                "HDR transfers (PQ, HLG) are not supported by the SDR ImageSource pipeline — \
                 use Zensim::compute_hdr",
            ));
        }
        (_, Transfer::Linear) => {
            return Err(UnsupportedFormat(
                "linear transfer requires RgbF32 or RgbaF32 format",
            ));
        }
        (SampleLayout::RGBF32 | SampleLayout::RGBAF32, Transfer::Srgb | Transfer::Bt709) => {
            return Err(UnsupportedFormat(
                "non-linear float formats are not supported by the SDR ImageSource pipeline — \
                 convert to linear f32 or sRGB integer first",
            ));
        }
        (_, Transfer::Srgb | Transfer::Bt709) => {
            return Err(UnsupportedFormat("unsupported pixel format"));
        }
        _ => {
            return Err(UnsupportedFormat(
                "unsupported or unknown transfer function — cannot convert losslessly",
            ));
        }
    };

    let alpha_mode = match alpha {
        ZpAlpha::Straight | ZpAlpha::Premultiplied => AlphaMode::Straight,
        _ => AlphaMode::Opaque,
    };

    let color_primaries = match primaries {
        Primaries::Bt709 => ColorPrimaries::Srgb,
        Primaries::DisplayP3 => ColorPrimaries::DisplayP3,
        Primaries::Bt2020 => ColorPrimaries::Bt2020,
        _ => return Err(UnsupportedFormat("unsupported RGB primaries")),
    };

    Ok((pixel_format, alpha_mode, color_primaries, is_rgb_f32))
}

/// Un-premultiply a [`PixelView`] directly row-by-row into a single tightly
/// packed buffer with straight alpha (works for packed, strided, and banded views).
///
/// Divides each RGB channel by alpha in the native domain (sRGB for u8/u16,
/// linear for f32). Fully transparent pixels (A=0) get RGB zeroed.
fn unpremultiply_view(
    view: &PixelView<'_>,
    width: usize,
    height: usize,
    desc: &ZpFormat,
) -> Result<Vec<u8>, UnsupportedFormat> {
    let bpp = desc.layout().bytes_per_pixel();
    let row_bytes = width
        .checked_mul(bpp)
        .ok_or(UnsupportedFormat("image row byte size overflow"))?;
    let total = row_bytes
        .checked_mul(height)
        .ok_or(UnsupportedFormat("image byte size overflow"))?;
    let mut out = Vec::new();
    out.try_reserve_exact(total)
        .map_err(|_| UnsupportedFormat("allocation failed while un-premultiplying"))?;
    for y in 0..height {
        let src = &view.row(y as u32)[..row_bytes];
        let row_start = out.len();
        out.extend_from_slice(src);
        unpremultiply_row(
            &mut out[row_start..row_start + row_bytes],
            width,
            desc.layout(),
        );
    }
    Ok(out)
}

fn unpremultiply_row(row: &mut [u8], width: usize, layout: SampleLayout) {
    match layout {
        SampleLayout::RGBA8 | SampleLayout::RGBX8 | SampleLayout::BGRA8 | SampleLayout::BGRX8 => {
            for x in 0..width {
                let off = x * 4;
                let a = row[off + 3];
                if a == 0 {
                    row[off] = 0;
                    row[off + 1] = 0;
                    row[off + 2] = 0;
                } else if a < 255 {
                    let inv = 255.0 / a as f32;
                    // Round-to-nearest: premultiplied stores are already
                    // quantized, so truncating here would compound the
                    // loss (up to ~2 LSB at mid alpha). Rounding is the
                    // closest reconstruction of the straight value.
                    row[off] = (row[off] as f32 * inv).round().min(255.0) as u8;
                    row[off + 1] = (row[off + 1] as f32 * inv).round().min(255.0) as u8;
                    row[off + 2] = (row[off + 2] as f32 * inv).round().min(255.0) as u8;
                }
            }
        }
        SampleLayout::RGBA16 => {
            for x in 0..width {
                let off = x * 8;
                let a = u16::from_ne_bytes([row[off + 6], row[off + 7]]);
                if a == 0 {
                    row[off..off + 6].fill(0);
                } else if a < 65535 {
                    let inv = 65535.0 / a as f32;
                    for c in 0..3 {
                        let co = off + c * 2;
                        let v = u16::from_ne_bytes([row[co], row[co + 1]]);
                        let unpremul = (v as f32 * inv).round().min(65535.0) as u16;
                        row[co..co + 2].copy_from_slice(&unpremul.to_ne_bytes());
                    }
                }
            }
        }
        SampleLayout::RGBAF32 => {
            for x in 0..width {
                let off = x * 16;
                let a = f32::from_ne_bytes([
                    row[off + 12],
                    row[off + 13],
                    row[off + 14],
                    row[off + 15],
                ]);
                if a <= 0.0 {
                    row[off..off + 12].fill(0);
                } else if a < 1.0 {
                    let inv = 1.0 / a;
                    for c in 0..3 {
                        let co = off + c * 4;
                        let v =
                            f32::from_ne_bytes([row[co], row[co + 1], row[co + 2], row[co + 3]]);
                        row[co..co + 4].copy_from_slice(&(v * inv).to_ne_bytes());
                    }
                }
            }
        }
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rgbx_maps_to_opaque() {
        let desc = ZpFormat::RGBX8_SRGB;
        let (fmt, alpha, _, is_rgb_f32) = map_format(&desc).unwrap();
        assert_eq!(fmt, PixelFormat::Srgb8Rgba);
        assert_eq!(alpha, AlphaMode::Opaque);
        assert!(!is_rgb_f32);
    }

    #[test]
    fn bgrx_maps_to_opaque() {
        let desc = ZpFormat::new(
            SampleLayout::BGRX8,
            zenpixels::ColorSpace::SRGB.with_alpha(ZpAlpha::Undefined),
        )
        .unwrap();
        let (fmt, alpha, _, _) = map_format(&desc).unwrap();
        assert_eq!(fmt, PixelFormat::Srgb8Bgra);
        assert_eq!(alpha, AlphaMode::Opaque);
    }

    #[test]
    fn rgba_straight_maps_correctly() {
        let desc = ZpFormat::RGBA8_SRGB;
        let (fmt, alpha, _, _) = map_format(&desc).unwrap();
        assert_eq!(fmt, PixelFormat::Srgb8Rgba);
        assert_eq!(alpha, AlphaMode::Straight);
    }

    #[test]
    fn hdr_rejected() {
        let desc = ZpFormat::RGBA8_SRGB.with_transfer(Transfer::Pq).unwrap();
        assert!(map_format(&desc).is_err());
    }

    #[test]
    fn unknown_transfer_rejected() {
        let desc = ZpFormat::RGBA8_SRGB
            .with_transfer(Transfer::Unknown)
            .unwrap();
        assert!(map_format(&desc).is_err());
    }

    #[test]
    fn grayscale_rejected() {
        let desc = ZpFormat::GRAY8_SRGB;
        assert!(map_format(&desc).is_err());
    }

    #[test]
    fn nonlinear_f32_and_custom_primaries_and_diffuse_white_rejected() {
        for transfer in [Transfer::Srgb, Transfer::Bt709] {
            let rgba_f32_srgb = ZpFormat::RGBAF32_LINEAR.with_transfer(transfer).unwrap();
            assert!(
                map_format(&rgba_f32_srgb).is_err(),
                "RGBAF32 with {transfer:?} must not be silently misread as linear"
            );
            let rgb_f32_srgb = ZpFormat::RGBF32_LINEAR.with_transfer(transfer).unwrap();
            assert!(
                map_format(&rgb_f32_srgb).is_err(),
                "RGBF32 with {transfer:?} must not be silently misread as linear"
            );
        }

        let custom = zenpixels::CustomPrimaries::new(
            (0.7347, 0.2653),
            (0.0, 1.0),
            (0.0001, -0.077),
            (0.3127, 0.3290),
        )
        .unwrap();
        let custom_fmt = ZpFormat::new(
            SampleLayout::RGB8,
            ColorSpace::SRGB.with_custom_primaries(custom),
        )
        .unwrap();
        assert!(map_format(&custom_fmt).is_err());

        let anchored =
            ZpFormat::RGB8_SRGB.with_diffuse_white(zenpixels::DiffuseWhite::new(203.0).unwrap());
        assert!(map_format(&anchored).is_err());
    }

    #[test]
    fn p3_primaries_mapped() {
        let desc = ZpFormat::RGBA8_SRGB
            .with_primaries(Primaries::DisplayP3)
            .unwrap();
        let (_, _, primaries, _) = map_format(&desc).unwrap();
        assert_eq!(primaries, ColorPrimaries::DisplayP3);
    }

    #[test]
    fn rgbf32_linear_supported_zero_copy() {
        let (w, h) = (16usize, 16usize);
        let a: Vec<[f32; 3]> = (0..w * h)
            .map(|i| {
                let v = (i % 97) as f32 / 97.0;
                [v, v * 0.8, 1.0 - v * 0.5]
            })
            .collect();
        let b: Vec<[f32; 3]> = a.iter().map(|p| [p[0] * 0.95, p[1], p[2]]).collect();
        let a_rgba: Vec<[f32; 4]> = a.iter().map(|p| [p[0], p[1], p[2], 1.0]).collect();
        let b_rgba: Vec<[f32; 4]> = b.iter().map(|p| [p[0], p[1], p[2], 1.0]).collect();

        let va = PixelView::new(
            bytemuck::cast_slice(&a),
            w as u32,
            h as u32,
            w * 12,
            ZpFormat::RGBF32_LINEAR,
        )
        .unwrap();
        let vb = PixelView::new(
            bytemuck::cast_slice(&b),
            w as u32,
            h as u32,
            w * 12,
            ZpFormat::RGBF32_LINEAR,
        )
        .unwrap();
        let va4 = PixelView::new(
            bytemuck::cast_slice(&a_rgba),
            w as u32,
            h as u32,
            w * 16,
            ZpFormat::RGBAF32_LINEAR
                .with_alpha(ZpAlpha::Opaque)
                .unwrap(),
        )
        .unwrap();
        let vb4 = PixelView::new(
            bytemuck::cast_slice(&b_rgba),
            w as u32,
            h as u32,
            w * 16,
            ZpFormat::RGBAF32_LINEAR
                .with_alpha(ZpAlpha::Opaque)
                .unwrap(),
        )
        .unwrap();

        let sa = ZenpixelsSource::try_from_view(&va).unwrap();
        let sb = ZenpixelsSource::try_from_view(&vb).unwrap();
        let sa4 = ZenpixelsSource::try_from_view(&va4).unwrap();
        let sb4 = ZenpixelsSource::try_from_view(&vb4).unwrap();

        for profile in [crate::ZensimProfile::A, crate::ZensimProfile::B] {
            let z = crate::Zensim::new(profile).with_parallel(false);
            assert_eq!(
                z.compute(&sa, &sb).unwrap().score().to_bits(),
                z.compute(&sa4, &sb4).unwrap().score().to_bits(),
                "{profile:?}"
            );
        }
    }

    #[test]
    fn banded_pixel_view_is_zero_copy_and_bit_exact() {
        let (w, h) = (32u32, 24u32);
        let src_bytes: Vec<u8> = (0..(w * h * 3) as usize)
            .map(|i| ((i * 41 + 7) % 251) as u8)
            .collect();
        let dst_bytes: Vec<u8> = src_bytes
            .iter()
            .enumerate()
            .map(|(i, &v)| v.wrapping_add(((i % 5) as u8).saturating_sub(2)))
            .collect();

        let mut src_banded = PixelBuf::new_banded(
            w,
            h,
            ZpFormat::RGB8_SRGB,
            zenpixels::BandSizing::RowsPerBand(5),
        )
        .unwrap();
        let mut dst_banded = PixelBuf::new_banded(
            w,
            h,
            ZpFormat::RGB8_SRGB,
            zenpixels::BandSizing::RowsPerBand(7),
        )
        .unwrap();
        assert!(src_banded.is_banded());
        assert!(dst_banded.is_banded());
        for y in 0..h {
            let row_len = w as usize * 3;
            src_banded
                .row_mut(y)
                .copy_from_slice(&src_bytes[y as usize * row_len..(y as usize + 1) * row_len]);
            dst_banded
                .row_mut(y)
                .copy_from_slice(&dst_bytes[y as usize * row_len..(y as usize + 1) * row_len]);
        }

        let pv_s = PixelView::new(&src_bytes, w, h, w as usize * 3, ZpFormat::RGB8_SRGB).unwrap();
        let pv_d = PixelView::new(&dst_bytes, w, h, w as usize * 3, ZpFormat::RGB8_SRGB).unwrap();
        let bv_s = src_banded.as_view();
        let bv_d = dst_banded.as_view();

        let src_p = ZenpixelsSource::try_from_view(&pv_s).unwrap();
        let dst_p = ZenpixelsSource::try_from_view(&pv_d).unwrap();
        let src_b = ZenpixelsSource::try_from_view(&bv_s).unwrap();
        let dst_b = ZenpixelsSource::try_from_view(&bv_d).unwrap();

        // Confirm banded source borrows the original band row pointers directly.
        for y in 0..h as usize {
            assert_eq!(src_b.row_bytes(y).as_ptr(), bv_s.row(y as u32).as_ptr());
        }

        for profile in [crate::ZensimProfile::A, crate::ZensimProfile::B] {
            let z = crate::Zensim::new(profile).with_parallel(false);
            assert_eq!(
                z.compute(&src_b, &dst_b).unwrap().score().to_bits(),
                z.compute(&src_p, &dst_p).unwrap().score().to_bits(),
                "{profile:?}"
            );
        }
    }

    #[test]
    fn unpremultiply_u8_roundtrip() {
        // Premultiplied: R=100 means straight R = 100 * 255/200 ≈ 127
        let data = vec![100u8, 50, 25, 200];
        let fmt = ZpFormat::RGBA8_SRGB
            .with_alpha(ZpAlpha::Premultiplied)
            .unwrap();
        let view = PixelView::new(&data, 1, 1, 4, &fmt).unwrap();
        let result = unpremultiply_view(&view, 1, 1, &fmt).unwrap();
        assert_eq!(result[3], 200); // alpha unchanged
        assert_eq!(result[0], 128); // 100 * 255/200 = 127.5 → 128 (round-to-nearest)
        assert_eq!(result[1], 64); // 50 * 255/200 = 63.75 → 64 (round-to-nearest)
    }

    #[test]
    fn unpremultiply_a0_clears_rgb() {
        let data = vec![255u8, 128, 64, 0];
        let fmt = ZpFormat::RGBA8_SRGB
            .with_alpha(ZpAlpha::Premultiplied)
            .unwrap();
        let view = PixelView::new(&data, 1, 1, 4, &fmt).unwrap();
        let result = unpremultiply_view(&view, 1, 1, &fmt).unwrap();
        assert_eq!(result, [0, 0, 0, 0]);
    }
}
