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
//! | RgbaF32 | Linear | `LinearF32Rgba`, from alpha mode |
//!
//! Premultiplied alpha is un-premultiplied automatically (allocates a copy).
//! RGBX/BGRX padding bytes are ignored automatically (no user action needed).
//!
//! # Rejected formats
//!
//! - HDR transfers (PQ, HLG) — the `ImageSource` pipeline is SDR; decode HDR
//!   to absolute-luminance linear RGB and score it via
//!   [`Zensim::compute_pu_linear`](crate::Zensim::compute_pu_linear) instead
//! - Unknown transfer — can't convert losslessly
//! - Grayscale — not supported
//! - Narrow signal range — requires expansion first

use std::borrow::Cow;

use zenpixels::{
    AlphaMode as ZpAlpha, PixelBuf, PixelFormat as ZpFormat, PixelView, Primaries, SampleLayout,
    SignalRange, Transfer,
};

use crate::error::UnsupportedFormat;
use crate::source::{AlphaMode, ColorPrimaries, ImageSource, PixelFormat};

/// Validated adapter wrapping zenpixels pixel data for use with zensim.
///
/// Created via [`try_from_slice`](Self::try_from_slice) or
/// [`try_from_buffer`](Self::try_from_buffer). Validates the pixel descriptor
/// and maps it to the correct zensim format, alpha mode, and color primaries.
///
/// For premultiplied alpha, the data is un-premultiplied into an internal
/// buffer (one-time allocation). For all other formats, the original data
/// is borrowed with zero copies.
pub struct ZenpixelsSource<'a> {
    data: Cow<'a, [u8]>,
    width: usize,
    height: usize,
    stride: usize,
    pixel_format: PixelFormat,
    alpha_mode: AlphaMode,
    color_primaries: ColorPrimaries,
}

impl<'a> ZenpixelsSource<'a> {
    /// Create from a borrowed [`PixelView`].
    ///
    /// Validates the pixel descriptor and rejects unsupported formats.
    /// For premultiplied alpha, allocates and un-premultiplies the data.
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
        let (pixel_format, alpha_mode, color_primaries) = map_format(format)?;
        let width = view.width() as usize;
        let height = view.height() as usize;
        let (data, stride) = view
            .to_strided_bytes()
            .map_err(|_| UnsupportedFormat("unable to pack pixel bands"))?;
        let data = if format.alpha() == ZpAlpha::Premultiplied {
            Cow::Owned(unpremultiply(&data, width, height, stride, format))
        } else {
            data
        };
        Ok(Self {
            data,
            width,
            height,
            stride,
            pixel_format,
            alpha_mode,
            color_primaries,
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
        let bpp = self.pixel_format.bytes_per_pixel();
        let start = y * self.stride;
        &self.data[start..start + self.width * bpp]
    }
}

/// Map a zenpixels [`PixelFormat`] to zensim types.
fn map_format(
    desc: &ZpFormat,
) -> Result<(PixelFormat, AlphaMode, ColorPrimaries), UnsupportedFormat> {
    // Reject unsupported transfers
    match desc.transfer().unwrap_or(Transfer::Unknown) {
        Transfer::Srgb | Transfer::Bt709 => {}
        Transfer::Linear => {
            if !matches!(desc.layout(), SampleLayout::RGBAF32) {
                return Err(UnsupportedFormat("linear transfer requires RgbaF32 format"));
            }
        }
        Transfer::Pq | Transfer::Hlg(_) => {
            return Err(UnsupportedFormat(
                "HDR transfers (PQ, HLG) are not supported by the SDR ImageSource pipeline — \
                 decode to absolute-luminance linear RGB and use Zensim::compute_pu_linear",
            ));
        }
        _ => {
            return Err(UnsupportedFormat(
                "unknown transfer function — cannot convert losslessly",
            ));
        }
    }

    // Reject narrow signal range
    if desc.range().unwrap_or(SignalRange::Full) != SignalRange::Full {
        return Err(UnsupportedFormat(
            "narrow/limited signal range not supported — expand to full range first",
        ));
    }

    // Map pixel format
    let pixel_format = match desc.layout() {
        SampleLayout::RGB8 => PixelFormat::Srgb8Rgb,
        SampleLayout::RGBA8 | SampleLayout::RGBX8 => PixelFormat::Srgb8Rgba,
        SampleLayout::BGRA8 | SampleLayout::BGRX8 => PixelFormat::Srgb8Bgra,
        SampleLayout::RGBA16 => PixelFormat::Srgb16Rgba,
        SampleLayout::RGBAF32 => PixelFormat::LinearF32Rgba,
        SampleLayout::GRAY8
        | SampleLayout::GRAY16
        | SampleLayout::GRAYF32
        | SampleLayout::GRAYA8
        | SampleLayout::GRAYA16
        | SampleLayout::GRAYAF32 => {
            return Err(UnsupportedFormat("grayscale formats not supported"));
        }
        _ => {
            return Err(UnsupportedFormat("unsupported pixel format"));
        }
    };

    // Map alpha mode
    let alpha_mode = match desc.alpha() {
        ZpAlpha::Straight | ZpAlpha::Premultiplied => AlphaMode::Straight,
        _ => AlphaMode::Opaque,
    };

    // Map color primaries
    let color_primaries = match desc.primaries().unwrap_or(Primaries::Unknown) {
        Primaries::Bt709 => ColorPrimaries::Srgb,
        Primaries::DisplayP3 => ColorPrimaries::DisplayP3,
        Primaries::Bt2020 => ColorPrimaries::Bt2020,
        _ => return Err(UnsupportedFormat("unsupported RGB primaries")),
    };

    Ok((pixel_format, alpha_mode, color_primaries))
}

/// Un-premultiply pixel data, returning a new buffer with straight alpha.
///
/// Divides each RGB channel by alpha in the native domain (sRGB for u8/u16,
/// linear for f32). Fully transparent pixels (A=0) get RGB zeroed.
fn unpremultiply(
    data: &[u8],
    width: usize,
    height: usize,
    stride: usize,
    desc: &ZpFormat,
) -> Vec<u8> {
    let mut out = data.to_vec();

    match desc.layout() {
        SampleLayout::RGBA8 | SampleLayout::RGBX8 | SampleLayout::BGRA8 | SampleLayout::BGRX8 => {
            for y in 0..height {
                let row_start = y * stride;
                for x in 0..width {
                    let off = row_start + x * 4;
                    let a = out[off + 3];
                    if a == 0 {
                        out[off] = 0;
                        out[off + 1] = 0;
                        out[off + 2] = 0;
                    } else if a < 255 {
                        let inv = 255.0 / a as f32;
                        // Round-to-nearest: premultiplied stores are already
                        // quantized, so truncating here would compound the
                        // loss (up to ~2 LSB at mid alpha). Rounding is the
                        // closest reconstruction of the straight value.
                        out[off] = (out[off] as f32 * inv).round().min(255.0) as u8;
                        out[off + 1] = (out[off + 1] as f32 * inv).round().min(255.0) as u8;
                        out[off + 2] = (out[off + 2] as f32 * inv).round().min(255.0) as u8;
                    }
                }
            }
        }
        SampleLayout::RGBA16 => {
            for y in 0..height {
                let row_start = y * stride;
                for x in 0..width {
                    let off = row_start + x * 8;
                    let a = u16::from_ne_bytes([out[off + 6], out[off + 7]]);
                    if a == 0 {
                        out[off..off + 6].fill(0);
                    } else if a < 65535 {
                        let inv = 65535.0 / a as f32;
                        for c in 0..3 {
                            let co = off + c * 2;
                            let v = u16::from_ne_bytes([out[co], out[co + 1]]);
                            let unpremul = (v as f32 * inv).round().min(65535.0) as u16;
                            out[co..co + 2].copy_from_slice(&unpremul.to_ne_bytes());
                        }
                    }
                }
            }
        }
        SampleLayout::RGBAF32 => {
            for y in 0..height {
                let row_start = y * stride;
                for x in 0..width {
                    let off = row_start + x * 16;
                    let a = f32::from_ne_bytes([
                        out[off + 12],
                        out[off + 13],
                        out[off + 14],
                        out[off + 15],
                    ]);
                    if a <= 0.0 {
                        out[off..off + 12].fill(0);
                    } else if a < 1.0 {
                        let inv = 1.0 / a;
                        for c in 0..3 {
                            let co = off + c * 4;
                            let v = f32::from_ne_bytes([
                                out[co],
                                out[co + 1],
                                out[co + 2],
                                out[co + 3],
                            ]);
                            out[co..co + 4].copy_from_slice(&(v * inv).to_ne_bytes());
                        }
                    }
                }
            }
        }
        _ => {}
    }

    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rgbx_maps_to_opaque() {
        let desc = ZpFormat::RGBX8_SRGB;
        let (fmt, alpha, _) = map_format(&desc).unwrap();
        assert_eq!(fmt, PixelFormat::Srgb8Rgba);
        assert_eq!(alpha, AlphaMode::Opaque);
    }

    #[test]
    fn bgrx_maps_to_opaque() {
        let desc = ZpFormat::new(
            SampleLayout::BGRX8,
            zenpixels::ColorSpace::SRGB.with_alpha(ZpAlpha::Undefined),
        )
        .unwrap();
        let (fmt, alpha, _) = map_format(&desc).unwrap();
        assert_eq!(fmt, PixelFormat::Srgb8Bgra);
        assert_eq!(alpha, AlphaMode::Opaque);
    }

    #[test]
    fn rgba_straight_maps_correctly() {
        let desc = ZpFormat::RGBA8_SRGB;
        let (fmt, alpha, _) = map_format(&desc).unwrap();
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
    fn p3_primaries_mapped() {
        let desc = ZpFormat::RGBA8_SRGB
            .with_primaries(Primaries::DisplayP3)
            .unwrap();
        let (_, _, primaries) = map_format(&desc).unwrap();
        assert_eq!(primaries, ColorPrimaries::DisplayP3);
    }

    #[test]
    fn unpremultiply_u8_roundtrip() {
        // Premultiplied: R=100 means straight R = 100 * 255/200 ≈ 127
        let data = vec![100u8, 50, 25, 200];
        let result = unpremultiply(&data, 1, 1, 4, &ZpFormat::RGBA8_SRGB);
        assert_eq!(result[3], 200); // alpha unchanged
        assert_eq!(result[0], 128); // 100 * 255/200 = 127.5 → 128 (round-to-nearest)
        assert_eq!(result[1], 64); // 50 * 255/200 = 63.75 → 64 (round-to-nearest)
    }

    #[test]
    fn unpremultiply_a0_clears_rgb() {
        let data = vec![255u8, 128, 64, 0];
        let result = unpremultiply(&data, 1, 1, 4, &ZpFormat::RGBA8_SRGB);
        assert_eq!(result, [0, 0, 0, 0]);
    }
}
