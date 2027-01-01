//! Color front-end for `CleanFeatureCore` (`DrwCoA05OkRat25`).
//!
//! Maps `[black = 0, diffuse_white = 203 cd/m^2]` onto `Y in [0.0, 0.845]`,
//! preserves exact `0.0` at identity, and fails closed on non-finite inputs upstream in
//! `convert_rows_to_color_space`.

use archmage::prelude::*;
use magemath::SimdMath as _;

use magemath::cbrtf::Cbrtf;
use magemath::log1pf::Log1pf;

use crate::c::color::{
    DRW_C_GLARE, DRW_C3, DRW_CBRT, DRW_INV_SPAN, DRW_LOG1P, DRW_Y_SCALE, OKLAB_CBRT, oklab_rat25_ab,
};

/// Color front-end selector for `CleanFeatureCore`.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum CleanCoreColorSpace {
    /// Promoted `CleanCore` (`D = 234`) front-end: `DRW-CO` luma (`c = 0.008`, `C^1 alpha = 0.5`
    /// HDR) paired with `OKLabRat25` rational-compressed chroma (`c = 0.001934`, `k = 2.5`,
    /// `alpha = 0.5`).
    #[default]
    DrwCoA05OkRat25,
}

impl CleanCoreColorSpace {
    #[cfg(any(test, feature = "training"))]
    pub const ALL: [Self; 1] = [Self::DrwCoA05OkRat25];

    #[must_use]
    pub const fn slug(self) -> &'static str {
        match self {
            Self::DrwCoA05OkRat25 => "drw_a05_okrat25",
        }
    }

    #[must_use]
    #[cfg(any(feature = "custom-models", feature = "training"))]
    pub fn from_slug(s: &str) -> Option<Self> {
        match s {
            "drw_a05_okrat25" => Some(Self::DrwCoA05OkRat25),
            _ => None,
        }
    }
}

const DRW_HDR_K_A05: f32 = 0.826_171_7; // exact C^1 at |x| = 1.0: 2 * 0.41308585

#[inline(always)]
fn drw_a05_transfer_scalar(x: f32) -> f32 {
    let ax = x.abs();
    let mag = if ax <= 1.0 {
        (Cbrtf::<DRW_CBRT>::scalar_infallible(ax + DRW_C_GLARE) - DRW_C3) * DRW_INV_SPAN
    } else {
        1.0 + DRW_HDR_K_A05 * Log1pf::<DRW_LOG1P>::scalar_infallible(0.5 * (ax - 1.0))
    };
    if x < 0.0 { -mag } else { mag }
}

#[inline(always)]
fn linear_rec709_to_drw_a05_okrat25_scalar(r: f32, g: f32, b: f32) -> (f32, f32, f32) {
    let y_lin = (0.2126 * r + 0.7152 * g + 0.0722 * b).max(0.0);
    let y = DRW_Y_SCALE * drw_a05_transfer_scalar(y_lin);
    let (a, bk) = oklab_rat25_ab(r, g, b, true);
    (y, a, bk)
}

#[attune(_*_t, +v4(cfg(avx512)), define(f32x8))]
#[allow(clippy::too_many_arguments)]
fn lin709_slice_to_drw_a05_okrat25_impl(
    token: Token,
    lr: &[f32],
    lg: &[f32],
    lb: &[f32],
    out_y: &mut [f32],
    out_a: &mut [f32],
    out_b: &mut [f32],
) {
    let n = lr.len();
    let chunks = n / 8;
    let v_zero = f32x8::zero_t(token);
    let v_half = f32x8::splat_t(token, 0.5);
    let v_one = f32x8::splat_t(token, 1.0);
    let v_25 = f32x8::splat_t(token, 2.5);
    let v_cgl = f32x8::splat_t(token, DRW_C_GLARE);
    let v_c3 = f32x8::splat_t(token, DRW_C3);
    let v_invspan = f32x8::splat_t(token, DRW_INV_SPAN);
    let v_hdrk = f32x8::splat_t(token, DRW_HDR_K_A05);
    let v_yscale = f32x8::splat_t(token, DRW_Y_SCALE);

    let yr_c = f32x8::splat_t(token, 0.2126);
    let yg_c = f32x8::splat_t(token, 0.7152);
    let yb_c = f32x8::splat_t(token, 0.0722);

    let l_r = f32x8::splat_t(token, 0.412_221_47);
    let l_g = f32x8::splat_t(token, 0.536_332_54);
    let l_b = f32x8::splat_t(token, 0.051_445_99);
    let m_r = f32x8::splat_t(token, 0.211_903_50);
    let m_g = f32x8::splat_t(token, 0.680_699_50);
    let m_b = f32x8::splat_t(token, 0.107_396_96);
    let s_r = f32x8::splat_t(token, 0.088_302_46);
    let s_g = f32x8::splat_t(token, 0.281_718_84);
    let s_b = f32x8::splat_t(token, 0.629_978_70);

    let ok_bias = f32x8::splat_t(token, 0.001_934_467_4);
    let ok_off = f32x8::splat_t(token, 0.124_600_7);
    let ok_scale = f32x8::splat_t(token, 1.141_495_6);
    let ok_hdr = f32x8::splat_t(token, 0.380_008_6 / 0.5);
    let ok_eps = f32x8::splat_t(token, 1e-6);

    let a_l = f32x8::splat_t(token, 1.977_998_5);
    let a_m = f32x8::splat_t(token, -2.428_592_2);
    let a_s = f32x8::splat_t(token, 0.450_593_7);
    let b_l = f32x8::splat_t(token, 0.025_904_037);
    let b_m = f32x8::splat_t(token, 0.782_771_77);
    let b_s = f32x8::splat_t(token, -0.808_675_77);

    macro_rules! oklab_cone_v {
        ($raw:expr) => {{
            let raw = $raw;
            let shifted = raw + ok_bias;
            let ash = shifted.abs();
            let root_mag = f32x8::blend(
                ash.simd_ge(ok_eps),
                ash.max(ok_eps).cbrt::<OKLAB_CBRT>(),
                v_zero,
            );
            let root = f32x8::blend(shifted.simd_ge(v_zero), root_mag, -root_mag);
            let sdr = (root - ok_off) * ok_scale;
            let gt1 = raw.simd_gt(v_one);
            if gt1.bitcast_to_i32().bitmask() != 0 {
                let hdr =
                    v_one + ok_hdr * (v_half * (raw - v_one).max(v_zero)).log1p::<DRW_LOG1P>();
                f32x8::blend(gt1, hdr, sdr)
            } else {
                sdr
            }
        }};
    }

    for ci in 0..chunks {
        let i = ci * 8;
        let r = f32x8::load_t(token, lr[i..i + 8].try_into().unwrap());
        let g = f32x8::load_t(token, lg[i..i + 8].try_into().unwrap());
        let b = f32x8::load_t(token, lb[i..i + 8].try_into().unwrap());

        let y_lin = (r * yr_c + g * yg_c + b * yb_c).max(v_zero);
        let y_sdr = ((y_lin.min(v_one) + v_cgl).cbrt::<DRW_CBRT>() - v_c3) * v_invspan;
        let y_gt1 = y_lin.simd_gt(v_one);
        let y_mag = if y_gt1.bitcast_to_i32().bitmask() != 0 {
            let y_hdr =
                v_one + v_hdrk * (v_half * (y_lin - v_one).max(v_zero)).log1p::<DRW_LOG1P>();
            f32x8::blend(y_gt1, y_hdr, y_sdr)
        } else {
            y_sdr
        };
        let y = y_mag * v_yscale;

        let lc = oklab_cone_v!(r * l_r + g * l_g + b * l_b);
        let mc = oklab_cone_v!(r * m_r + g * m_g + b * m_b);
        let sc = oklab_cone_v!(r * s_r + g * s_g + b * s_b);
        let av = lc * a_l + mc * a_m + sc * a_s;
        let bv = lc * b_l + mc * b_m + sc * b_s;
        let ch = (av * av + bv * bv).max(v_zero).sqrt();
        let inv = v_one / (v_one + v_25 * ch);

        y.store((&mut out_y[i..i + 8]).try_into().unwrap());
        (av * inv).store((&mut out_a[i..i + 8]).try_into().unwrap());
        (bv * inv).store((&mut out_b[i..i + 8]).try_into().unwrap());
    }
    for i in (chunks * 8)..n {
        let (y, a, bk) = linear_rec709_to_drw_a05_okrat25_scalar(lr[i], lg[i], lb[i]);
        out_y[i] = y;
        out_a[i] = a;
        out_b[i] = bk;
    }
}

/// Dispatch linear Rec.709 stripe conversion for [`CleanCoreColorSpace::DrwCoA05OkRat25`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn convert_lin709_slice(
    color_space: CleanCoreColorSpace,
    lr: &[f32],
    lg: &[f32],
    lb: &[f32],
    out_y: &mut [f32],
    out_a: &mut [f32],
    out_b: &mut [f32],
) {
    match color_space {
        CleanCoreColorSpace::DrwCoA05OkRat25 => {
            attuned!(
                lin709_slice_to_drw_a05_okrat25_impl(lr, lg, lb, out_y, out_a, out_b),
                [_v4(cfg(avx512)), _v3, _neon, _wasm128, _scalar]
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use alloc::vec;
    use alloc::vec::Vec;

    use super::*;
    use crate::c::input::{ColorKind, ImageInput};
    use crate::c::prepared::ZensimCPreparedRef;
    use crate::c::pyramid::{extract_clean_core_v26, extract_clean_core_v26_in_color_space};
    use crate::c::v26::D_CLEAN_V26;

    fn make_test_srgb_pair(w: usize, h: usize) -> (Vec<u8>, Vec<u8>) {
        let mut r = vec![0u8; w * h * 3];
        let mut d = vec![0u8; w * h * 3];
        for y in 0..h {
            for x in 0..w {
                let i = (y * w + x) * 3;
                let rv = ((x * 7 + y * 3) % 256) as u8;
                let gv = ((x * 5 + y * 11 + 40) % 256) as u8;
                let bv = ((x * 13 + y * 2 + 90) % 256) as u8;
                r[i] = rv;
                r[i + 1] = gv;
                r[i + 2] = bv;
                d[i] = rv.saturating_add(((x + y) % 9) as u8);
                d[i + 1] = gv.saturating_sub(((x * 3 + y) % 7) as u8);
                d[i + 2] = bv.saturating_add(((x + y * 5) % 11) as u8);
            }
        }
        (r, d)
    }

    fn srgb_u8_to_lin709_planes(rgb: &[u8], w: usize, h: usize) -> [Vec<f32>; 3] {
        let lut = &crate::c::color::SRGB_U8_LUT;
        let n = w * h;
        let mut pr = vec![0.0f32; n];
        let mut pg = vec![0.0f32; n];
        let mut pb = vec![0.0f32; n];
        for i in 0..n {
            pr[i] = lut[rgb[i * 3] as usize];
            pg[i] = lut[rgb[i * 3 + 1] as usize];
            pb[i] = lut[rgb[i * 3 + 2] as usize];
        }
        [pr, pg, pb]
    }

    #[test]
    fn color_space_identity_nonfinite_and_prepared_parity() {
        let (w, h) = (37, 29);
        let (srgb, dist) = make_test_srgb_pair(w, h);
        let u16_pq: Vec<u16> = (0..w * h * 3).map(|i| ((i * 257) % 60000) as u16).collect();
        let f32_nits: Vec<f32> = (0..w * h * 3).map(|i| (i % 1000) as f32 * 0.5).collect();
        let lin_planes = srgb_u8_to_lin709_planes(&srgb, w, h);
        let lin_refs = [
            lin_planes[0].as_slice(),
            lin_planes[1].as_slice(),
            lin_planes[2].as_slice(),
        ];

        let inputs = [
            ImageInput::U8 {
                rgb: &srgb,
                w,
                h,
                color: ColorKind::SrgbU8,
            },
            ImageInput::U8 {
                rgb: &srgb,
                w,
                h,
                color: ColorKind::DisplayP3U8,
            },
            ImageInput::U16 {
                rgb: &u16_pq,
                w,
                h,
                color: ColorKind::DisplayP3PqU16,
            },
            ImageInput::U16 {
                rgb: &u16_pq,
                w,
                h,
                color: ColorKind::Bt2020PqU16,
            },
            ImageInput::F32Nits {
                rgb: &f32_nits,
                w,
                h,
            },
            ImageInput::PlanarLinear709 {
                planes: lin_refs,
                w,
                h,
                stride: w,
            },
        ];

        let ri = ImageInput::U8 {
            rgb: &srgb,
            w,
            h,
            color: ColorKind::SrgbU8,
        };
        let di = ImageInput::U8 {
            rgb: &dist,
            w,
            h,
            color: ColorKind::SrgbU8,
        };

        for cs in CleanCoreColorSpace::ALL {
            for &inp in &inputs {
                let (feats, ctx) = extract_clean_core_v26_in_color_space(inp, inp, cs, 1, None)
                    .expect("identity extract");
                assert!(ctx[0].is_finite() && ctx[0] > 0.0 && ctx[0] <= 1.0);
                for (c, &v) in feats.iter().enumerate() {
                    assert_eq!(v, 0.0, "non-zero identity {cs:?} col {c}: {v}");
                }
            }

            let mut bad_nan = f32_nits.clone();
            bad_nan[17] = f32::NAN;
            assert!(
                extract_clean_core_v26_in_color_space(
                    ImageInput::F32Nits {
                        rgb: &f32_nits,
                        w,
                        h
                    },
                    ImageInput::F32Nits {
                        rgb: &bad_nan,
                        w,
                        h
                    },
                    cs,
                    1,
                    None,
                )
                .is_err()
            );

            let mut bad_inf = f32_nits.clone();
            bad_inf[23] = f32::INFINITY;
            assert!(
                extract_clean_core_v26_in_color_space(
                    ImageInput::F32Nits {
                        rgb: &f32_nits,
                        w,
                        h
                    },
                    ImageInput::F32Nits {
                        rgb: &bad_inf,
                        w,
                        h
                    },
                    cs,
                    1,
                    None,
                )
                .is_err()
            );

            let (f_one, ctx_one) =
                extract_clean_core_v26_in_color_space(ri, di, cs, 1, None).unwrap();
            let prep = ZensimCPreparedRef::try_new_in_color_space_with_kernel(
                ri,
                cs,
                crate::c::bin4_l2::CleanCoreL2Kernel::Haar2x2,
                None,
            )
            .unwrap();
            let (f_warm, _) = prep
                .extract_v26_with_opt_raw_map(di, None, 1, None)
                .unwrap();
            assert_eq!(f_one, f_warm, "{cs:?}: oneshot != warm");
            assert_eq!(ctx_one, prep.ref_ctx, "{cs:?}: ctx mismatch");
        }

        // Default extract_clean_core_v26 uses DrwCoA05OkRat25
        let (f_def, ctx_def) = extract_clean_core_v26(ri, di, 1, None).unwrap();
        let (f_ok, ctx_ok) = extract_clean_core_v26_in_color_space(
            ri,
            di,
            CleanCoreColorSpace::DrwCoA05OkRat25,
            1,
            None,
        )
        .unwrap();
        assert_eq!(f_def, f_ok);
        assert_eq!(ctx_def, ctx_ok);

        // SrgbU8 <-> PlanarLinear709 <-> F32Nits seam <= 1e-4 on DrwCoA05OkRat25
        let d_planes = srgb_u8_to_lin709_planes(&dist, w, h);
        let d_refs = [
            d_planes[0].as_slice(),
            d_planes[1].as_slice(),
            d_planes[2].as_slice(),
        ];
        let (f_lin, _) = extract_clean_core_v26(
            ImageInput::PlanarLinear709 {
                planes: lin_refs,
                w,
                h,
                stride: w,
            },
            ImageInput::PlanarLinear709 {
                planes: d_refs,
                w,
                h,
                stride: w,
            },
            1,
            None,
        )
        .unwrap();
        let mut r_nits = vec![0.0f32; w * h * 3];
        let mut d_nits = vec![0.0f32; w * h * 3];
        for i in 0..w * h {
            r_nits[i * 3] = lin_planes[0][i] * 203.0;
            r_nits[i * 3 + 1] = lin_planes[1][i] * 203.0;
            r_nits[i * 3 + 2] = lin_planes[2][i] * 203.0;
            d_nits[i * 3] = d_planes[0][i] * 203.0;
            d_nits[i * 3 + 1] = d_planes[1][i] * 203.0;
            d_nits[i * 3 + 2] = d_planes[2][i] * 203.0;
        }
        let (f_nits, _) = extract_clean_core_v26(
            ImageInput::F32Nits { rgb: &r_nits, w, h },
            ImageInput::F32Nits { rgb: &d_nits, w, h },
            1,
            None,
        )
        .unwrap();
        for c in 0..D_CLEAN_V26 {
            assert!((f_def[c] - f_lin[c]).abs() <= 1e-4, "sRGB vs lin col {c}");
            assert!((f_def[c] - f_nits[c]).abs() <= 1e-4, "sRGB vs nits col {c}");
        }
    }
}
