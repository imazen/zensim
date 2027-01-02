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
    DRW_C_GLARE, DRW_C3, DRW_CBRT, DRW_INV_SPAN, DRW_LOG1P, DRW_Y_SCALE, OKLAB_CBRT, SRGB_U8_LUT,
    oklab_rat25_ab,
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

#[attune(_*_t, +v4(cfg(avx512)), define(f32x16))]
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
    let chunks = n / 16;
    let v_zero = f32x16::zero_t(token);
    let v_half = f32x16::splat_t(token, 0.5);
    let v_one = f32x16::splat_t(token, 1.0);
    let v_25 = f32x16::splat_t(token, 2.5);
    let v_cgl = f32x16::splat_t(token, DRW_C_GLARE);
    let v_c3 = f32x16::splat_t(token, DRW_C3);
    let v_invspan = f32x16::splat_t(token, DRW_INV_SPAN);
    let v_hdrk = f32x16::splat_t(token, DRW_HDR_K_A05);
    let v_yscale = f32x16::splat_t(token, DRW_Y_SCALE);

    let yr_c = f32x16::splat_t(token, 0.2126);
    let yg_c = f32x16::splat_t(token, 0.7152);
    let yb_c = f32x16::splat_t(token, 0.0722);

    let l_r = f32x16::splat_t(token, 0.412_221_47);
    let l_g = f32x16::splat_t(token, 0.536_332_54);
    let l_b = f32x16::splat_t(token, 0.051_445_99);
    let m_r = f32x16::splat_t(token, 0.211_903_50);
    let m_g = f32x16::splat_t(token, 0.680_699_50);
    let m_b = f32x16::splat_t(token, 0.107_396_96);
    let s_r = f32x16::splat_t(token, 0.088_302_46);
    let s_g = f32x16::splat_t(token, 0.281_718_84);
    let s_b = f32x16::splat_t(token, 0.629_978_70);

    let ok_bias = f32x16::splat_t(token, 0.001_934_467_4);
    let ok_off = f32x16::splat_t(token, 0.124_600_7);
    let ok_scale = f32x16::splat_t(token, 1.141_495_6);
    let ok_hdr = f32x16::splat_t(token, 0.380_008_6 / 0.5);
    let ok_eps = f32x16::splat_t(token, 1e-6);

    let a_l = f32x16::splat_t(token, 1.977_998_5);
    let a_m = f32x16::splat_t(token, -2.428_592_2);
    let a_s = f32x16::splat_t(token, 0.450_593_7);
    let b_l = f32x16::splat_t(token, 0.025_904_037);
    let b_m = f32x16::splat_t(token, 0.782_771_77);
    let b_s = f32x16::splat_t(token, -0.808_675_77);

    macro_rules! oklab_cone_v {
        ($raw:expr) => {{
            let raw = $raw;
            let shifted = raw + ok_bias;
            let ash = shifted.abs();
            let root_mag = f32x16::blend(
                ash.simd_ge(ok_eps),
                ash.max(ok_eps).cbrt::<OKLAB_CBRT>(),
                v_zero,
            );
            let root = f32x16::blend(shifted.simd_ge(v_zero), root_mag, -root_mag);
            let sdr = (root - ok_off) * ok_scale;
            let gt1 = raw.simd_gt(v_one);
            if gt1.bitcast_to_i32().bitmask() != 0 {
                let hdr =
                    v_one + ok_hdr * (v_half * (raw - v_one).max(v_zero)).log1p::<DRW_LOG1P>();
                f32x16::blend(gt1, hdr, sdr)
            } else {
                sdr
            }
        }};
    }

    for ci in 0..chunks {
        let i = ci * 16;
        let r = f32x16::load_t(token, lr[i..i + 16].try_into().unwrap());
        let g = f32x16::load_t(token, lg[i..i + 16].try_into().unwrap());
        let b = f32x16::load_t(token, lb[i..i + 16].try_into().unwrap());

        let y_lin = (r * yr_c + g * yg_c + b * yb_c).max(v_zero);
        let y_sdr = ((y_lin.min(v_one) + v_cgl).cbrt::<DRW_CBRT>() - v_c3) * v_invspan;
        let y_gt1 = y_lin.simd_gt(v_one);
        let y_mag = if y_gt1.bitcast_to_i32().bitmask() != 0 {
            let y_hdr =
                v_one + v_hdrk * (v_half * (y_lin - v_one).max(v_zero)).log1p::<DRW_LOG1P>();
            f32x16::blend(y_gt1, y_hdr, y_sdr)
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

        y.store((&mut out_y[i..i + 16]).try_into().unwrap());
        (av * inv).store((&mut out_a[i..i + 16]).try_into().unwrap());
        (bv * inv).store((&mut out_b[i..i + 16]).try_into().unwrap());
    }
    for i in (chunks * 16)..n {
        let (y, a, bk) = linear_rec709_to_drw_a05_okrat25_scalar(lr[i], lg[i], lb[i]);
        out_y[i] = y;
        out_a[i] = a;
        out_b[i] = bk;
    }
}

/// Fused SDR `sRGB u8` row -> `DRW-CO alpha=0.5` + `OKLabRat25` (`f32x16` on AVX-512).
///
/// Every `(r, g, b)` from `SRGB_U8_LUT` satisfies `0.0 <= Y, L, M, S <= 1.0` in IEEE-754 `f32`
/// (exact `1.0000000` at `(255, 255, 255)`), so `raw + ok_bias >= 0.001_934_467_4 > 1e-6` and
/// `raw <= 1.0` always hold; eliminating HDR/sign/epsilon branches is 0-ULP bit-identical to
/// [`lin709_slice_to_drw_a05_okrat25_impl`].
#[attune(_*_t, +v4(cfg(avx512)), define(f32x16))]
fn srgb_u8_slice_to_drw_a05_okrat25_impl(
    token: Token,
    src_rgb: &[u8],
    out_y: &mut [f32],
    out_a: &mut [f32],
    out_b: &mut [f32],
) {
    let n = out_y.len();
    let chunks = n / 16;
    let lut = &SRGB_U8_LUT;

    let v_zero = f32x16::zero_t(token);
    let v_one = f32x16::splat_t(token, 1.0);
    let v_25 = f32x16::splat_t(token, 2.5);
    let v_cgl = f32x16::splat_t(token, DRW_C_GLARE);
    let v_c3 = f32x16::splat_t(token, DRW_C3);
    let v_invspan = f32x16::splat_t(token, DRW_INV_SPAN);
    let v_yscale = f32x16::splat_t(token, DRW_Y_SCALE);

    let yr_c = f32x16::splat_t(token, 0.2126);
    let yg_c = f32x16::splat_t(token, 0.7152);
    let yb_c = f32x16::splat_t(token, 0.0722);

    let l_r = f32x16::splat_t(token, 0.412_221_47);
    let l_g = f32x16::splat_t(token, 0.536_332_54);
    let l_b = f32x16::splat_t(token, 0.051_445_99);
    let m_r = f32x16::splat_t(token, 0.211_903_50);
    let m_g = f32x16::splat_t(token, 0.680_699_50);
    let m_b = f32x16::splat_t(token, 0.107_396_96);
    let s_r = f32x16::splat_t(token, 0.088_302_46);
    let s_g = f32x16::splat_t(token, 0.281_718_84);
    let s_b = f32x16::splat_t(token, 0.629_978_70);

    let ok_bias = f32x16::splat_t(token, 0.001_934_467_4);
    let ok_off = f32x16::splat_t(token, 0.124_600_7);
    let ok_scale = f32x16::splat_t(token, 1.141_495_6);

    let a_l = f32x16::splat_t(token, 1.977_998_5);
    let a_m = f32x16::splat_t(token, -2.428_592_2);
    let a_s = f32x16::splat_t(token, 0.450_593_7);
    let b_l = f32x16::splat_t(token, 0.025_904_037);
    let b_m = f32x16::splat_t(token, 0.782_771_77);
    let b_s = f32x16::splat_t(token, -0.808_675_77);

    for ci in 0..chunks {
        let i = ci * 16;
        let s = &src_rgb[i * 3..i * 3 + 48];
        let r = f32x16::from_array_t(
            token,
            [
                lut[s[0] as usize],
                lut[s[3] as usize],
                lut[s[6] as usize],
                lut[s[9] as usize],
                lut[s[12] as usize],
                lut[s[15] as usize],
                lut[s[18] as usize],
                lut[s[21] as usize],
                lut[s[24] as usize],
                lut[s[27] as usize],
                lut[s[30] as usize],
                lut[s[33] as usize],
                lut[s[36] as usize],
                lut[s[39] as usize],
                lut[s[42] as usize],
                lut[s[45] as usize],
            ],
        );
        let g = f32x16::from_array_t(
            token,
            [
                lut[s[1] as usize],
                lut[s[4] as usize],
                lut[s[7] as usize],
                lut[s[10] as usize],
                lut[s[13] as usize],
                lut[s[16] as usize],
                lut[s[19] as usize],
                lut[s[22] as usize],
                lut[s[25] as usize],
                lut[s[28] as usize],
                lut[s[31] as usize],
                lut[s[34] as usize],
                lut[s[37] as usize],
                lut[s[40] as usize],
                lut[s[43] as usize],
                lut[s[46] as usize],
            ],
        );
        let b = f32x16::from_array_t(
            token,
            [
                lut[s[2] as usize],
                lut[s[5] as usize],
                lut[s[8] as usize],
                lut[s[11] as usize],
                lut[s[14] as usize],
                lut[s[17] as usize],
                lut[s[20] as usize],
                lut[s[23] as usize],
                lut[s[26] as usize],
                lut[s[29] as usize],
                lut[s[32] as usize],
                lut[s[35] as usize],
                lut[s[38] as usize],
                lut[s[41] as usize],
                lut[s[44] as usize],
                lut[s[47] as usize],
            ],
        );

        let y_lin = r * yr_c + g * yg_c + b * yb_c;
        let y = (((y_lin + v_cgl).cbrt::<DRW_CBRT>() - v_c3) * v_invspan) * v_yscale;

        let lc = ((r * l_r + g * l_g + b * l_b + ok_bias).cbrt::<OKLAB_CBRT>() - ok_off) * ok_scale;
        let mc = ((r * m_r + g * m_g + b * m_b + ok_bias).cbrt::<OKLAB_CBRT>() - ok_off) * ok_scale;
        let sc = ((r * s_r + g * s_g + b * s_b + ok_bias).cbrt::<OKLAB_CBRT>() - ok_off) * ok_scale;
        let av = lc * a_l + mc * a_m + sc * a_s;
        let bv = lc * b_l + mc * b_m + sc * b_s;
        let ch = (av * av + bv * bv).max(v_zero).sqrt();
        let inv = v_one / (v_one + v_25 * ch);

        y.store((&mut out_y[i..i + 16]).try_into().unwrap());
        (av * inv).store((&mut out_a[i..i + 16]).try_into().unwrap());
        (bv * inv).store((&mut out_b[i..i + 16]).try_into().unwrap());
    }
    for i in (chunks * 16)..n {
        let r = lut[src_rgb[i * 3] as usize];
        let g = lut[src_rgb[i * 3 + 1] as usize];
        let b = lut[src_rgb[i * 3 + 2] as usize];
        let (y, a, bk) = linear_rec709_to_drw_a05_okrat25_scalar(r, g, b);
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

#[cfg(all(target_arch = "x86_64", feature = "avx512"))]
const DEINTERLEAVE_RGB16: [u8; 64] = {
    let mut p = [0u8; 64];
    let mut k = 0;
    while k < 16 {
        p[k] = (3 * k) as u8;
        p[16 + k] = (3 * k + 1) as u8;
        p[32 + k] = (3 * k + 2) as u8;
        k += 1;
    }
    p
};

#[cfg(all(target_arch = "x86_64", feature = "avx512"))]
const fn deinterleave_rgb64(c: usize) -> ([u8; 64], [u8; 64], u64) {
    let mut lo = [0u8; 64];
    let mut hi = [0u8; 64];
    let mut mask = 0u64;
    let mut p = 0;
    while p < 64 {
        let q = 16 * ((p % 16) / 4) + 4 * (p / 16) + p % 4;
        let s = 3 * q + c;
        if s < 128 {
            lo[p] = s as u8;
        } else {
            hi[p] = (s - 64) as u8;
            mask |= 1u64 << p;
        }
        p += 1;
    }
    (lo, hi, mask)
}

#[cfg(all(target_arch = "x86_64", feature = "avx512"))]
const DEINTERLEAVE_RGB64: [([u8; 64], [u8; 64], u64); 3] = [
    deinterleave_rgb64(0),
    deinterleave_rgb64(1),
    deinterleave_rgb64(2),
];

/// Compile-time 4-byte-plane representation of `SRGB_U8_LUT` for zero-gather AVX-512 VBMI
/// (`vpermb`) 64-pixel LUT lookup (bit-identical to scalar `SRGB_U8_LUT[u]`).
#[cfg(all(target_arch = "x86_64", feature = "avx512"))]
const SRGB_LUT_BYTE_PLANES: [[[u8; 64]; 4]; 4] = {
    let mut out = [[[0u8; 64]; 4]; 4];
    let mut k = 0;
    while k < 4 {
        let mut q = 0;
        while q < 4 {
            let mut j = 0;
            while j < 64 {
                let bits = SRGB_U8_LUT[q * 64 + j].to_bits();
                out[k][q][j] = bits.to_le_bytes()[k];
                j += 1;
            }
            q += 1;
        }
        k += 1;
    }
    out
};

#[cfg(all(target_arch = "x86_64", feature = "avx512"))]
#[archmage::rite(v4x, import_intrinsics)]
fn srgb_lut_byte_planes_v4x() -> [[__m512i; 4]; 4] {
    core::array::from_fn(|k| {
        core::array::from_fn(|q| _mm512_loadu_si512(&SRGB_LUT_BYTE_PLANES[k][q]))
    })
}

#[cfg(all(target_arch = "x86_64", feature = "avx512"))]
#[archmage::rite(v4x, import_intrinsics)]
fn srgb_lut_regs_v4x() -> [__m512; 16] {
    core::array::from_fn(|k| _mm512_loadu_ps(SRGB_U8_LUT[k * 16..k * 16 + 16].try_into().unwrap()))
}

#[cfg(all(target_arch = "x86_64", feature = "avx512"))]
#[archmage::rite(v4x, import_intrinsics)]
fn srgb64_channel_v4x<const C: usize>(lut: &[[__m512i; 4]; 4], v: &[__m512i; 3]) -> [__m512; 4] {
    let (lo, hi, mask) = &DEINTERLEAVE_RGB64[C];
    let a = _mm512_permutex2var_epi8(v[0], _mm512_loadu_si512(lo), v[1]);
    let b = _mm512_permutex2var_epi8(v[1], _mm512_loadu_si512(hi), v[2]);
    let idx = _mm512_mask_blend_epi8(*mask, a, b);
    let upper = _mm512_movepi8_mask(idx);
    let planes: [__m512i; 4] = core::array::from_fn(|k| {
        let low = _mm512_permutex2var_epi8(lut[k][0], idx, lut[k][1]);
        let high = _mm512_permutex2var_epi8(lut[k][2], idx, lut[k][3]);
        _mm512_mask_blend_epi8(upper, low, high)
    });
    let lo01 = _mm512_unpacklo_epi8(planes[0], planes[1]);
    let hi01 = _mm512_unpackhi_epi8(planes[0], planes[1]);
    let lo23 = _mm512_unpacklo_epi8(planes[2], planes[3]);
    let hi23 = _mm512_unpackhi_epi8(planes[2], planes[3]);
    [
        _mm512_castsi512_ps(_mm512_unpacklo_epi16(lo01, lo23)),
        _mm512_castsi512_ps(_mm512_unpackhi_epi16(lo01, lo23)),
        _mm512_castsi512_ps(_mm512_unpacklo_epi16(hi01, hi23)),
        _mm512_castsi512_ps(_mm512_unpackhi_epi16(hi01, hi23)),
    ]
}

#[cfg(all(target_arch = "x86_64", feature = "avx512"))]
#[archmage::rite(v4x, import_intrinsics)]
fn lut256_v4x(lut: &[__m512; 16], idx: __m512i) -> __m512 {
    let g: [__m512; 8] =
        core::array::from_fn(|k| _mm512_permutex2var_ps(lut[2 * k], idx, lut[2 * k + 1]));
    let b5 = _mm512_test_epi32_mask(idx, _mm512_set1_epi32(32));
    let b6 = _mm512_test_epi32_mask(idx, _mm512_set1_epi32(64));
    let b7 = _mm512_test_epi32_mask(idx, _mm512_set1_epi32(128));
    let s01 = _mm512_mask_blend_ps(b5, g[0], g[1]);
    let s23 = _mm512_mask_blend_ps(b5, g[2], g[3]);
    let s45 = _mm512_mask_blend_ps(b5, g[4], g[5]);
    let s67 = _mm512_mask_blend_ps(b5, g[6], g[7]);
    let s03 = _mm512_mask_blend_ps(b6, s01, s23);
    let s47 = _mm512_mask_blend_ps(b6, s45, s67);
    _mm512_mask_blend_ps(b7, s03, s47)
}

#[cfg(all(target_arch = "x86_64", feature = "avx512"))]
#[archmage::rite(v4x, import_intrinsics)]
fn srgb16_lanes_v4x(lut: &[__m512; 16], bytes: &[u8; 48]) -> (__m512, __m512, __m512) {
    let lo: &[u8; 32] = bytes[..32].try_into().unwrap();
    let hi: &[u8; 16] = bytes[32..48].try_into().unwrap();
    let v = _mm512_inserti32x4::<2>(
        _mm512_castsi256_si512(_mm256_loadu_si256(lo)),
        _mm_loadu_si128(hi),
    );
    let d = _mm512_permutexvar_epi8(_mm512_loadu_si512(&DEINTERLEAVE_RGB16), v);
    let r = _mm512_cvtepu8_epi32(_mm512_castsi512_si128(d));
    let g = _mm512_cvtepu8_epi32(_mm512_extracti32x4_epi32::<1>(d));
    let b = _mm512_cvtepu8_epi32(_mm512_extracti32x4_epi32::<2>(d));
    (lut256_v4x(lut, r), lut256_v4x(lut, g), lut256_v4x(lut, b))
}

/// Zero-gather AVX-512 VBMI (`v4x`) fused `sRGB u8 -> DRW-CO + OKLabRat25` row converter.
/// Processes 64 pixels per group via in-register byte-plane `vpermb` LUTs, 0-ULP bit-identical
/// to [`srgb_u8_slice_to_drw_a05_okrat25_impl`].
#[cfg(all(target_arch = "x86_64", feature = "avx512"))]
#[archmage::arcane(import_intrinsics)]
fn srgb_u8_slice_to_drw_a05_okrat25_v4x(
    token: archmage::X64V4xToken,
    src_rgb: &[u8],
    out_y: &mut [f32],
    out_a: &mut [f32],
    out_b: &mut [f32],
) {
    type F16 = magetypes::simd::generic::f32x16<archmage::X64V4xToken>;
    let n = out_y.len();
    let lut_bytes = srgb_lut_byte_planes_v4x();

    let v_zero = F16::zero_t(token);
    let v_one = F16::splat_t(token, 1.0);
    let v_25 = F16::splat_t(token, 2.5);
    let v_cgl = F16::splat_t(token, DRW_C_GLARE);
    let v_c3 = F16::splat_t(token, DRW_C3);
    let v_invspan = F16::splat_t(token, DRW_INV_SPAN);
    let v_yscale = F16::splat_t(token, DRW_Y_SCALE);

    let yr_c = F16::splat_t(token, 0.2126);
    let yg_c = F16::splat_t(token, 0.7152);
    let yb_c = F16::splat_t(token, 0.0722);

    let l_r = F16::splat_t(token, 0.412_221_47);
    let l_g = F16::splat_t(token, 0.536_332_54);
    let l_b = F16::splat_t(token, 0.051_445_99);
    let m_r = F16::splat_t(token, 0.211_903_50);
    let m_g = F16::splat_t(token, 0.680_699_50);
    let m_b = F16::splat_t(token, 0.107_396_96);
    let s_r = F16::splat_t(token, 0.088_302_46);
    let s_g = F16::splat_t(token, 0.281_718_84);
    let s_b = F16::splat_t(token, 0.629_978_70);

    let ok_bias = F16::splat_t(token, 0.001_934_467_4);
    let ok_off = F16::splat_t(token, 0.124_600_7);
    let ok_scale = F16::splat_t(token, 1.141_495_6);

    let a_l = F16::splat_t(token, 1.977_998_5);
    let a_m = F16::splat_t(token, -2.428_592_2);
    let a_s = F16::splat_t(token, 0.450_593_7);
    let b_l = F16::splat_t(token, 0.025_904_037);
    let b_m = F16::splat_t(token, 0.782_771_77);
    let b_s = F16::splat_t(token, -0.808_675_77);

    macro_rules! eval16 {
        ($r_raw:expr, $g_raw:expr, $b_raw:expr, $o:expr) => {{
            let r = F16::from_raw_t(token, $r_raw);
            let g = F16::from_raw_t(token, $g_raw);
            let b = F16::from_raw_t(token, $b_raw);
            let y_lin = r * yr_c + g * yg_c + b * yb_c;
            let y = (((y_lin + v_cgl).cbrt::<DRW_CBRT>() - v_c3) * v_invspan) * v_yscale;
            let lc =
                ((r * l_r + g * l_g + b * l_b + ok_bias).cbrt::<OKLAB_CBRT>() - ok_off) * ok_scale;
            let mc =
                ((r * m_r + g * m_g + b * m_b + ok_bias).cbrt::<OKLAB_CBRT>() - ok_off) * ok_scale;
            let sc =
                ((r * s_r + g * s_g + b * s_b + ok_bias).cbrt::<OKLAB_CBRT>() - ok_off) * ok_scale;
            let av = lc * a_l + mc * a_m + sc * a_s;
            let bv = lc * b_l + mc * b_m + sc * b_s;
            let ch = (av * av + bv * bv).max(v_zero).sqrt();
            let inv = v_one / (v_one + v_25 * ch);
            y.store((&mut out_y[$o..$o + 16]).try_into().unwrap());
            (av * inv).store((&mut out_a[$o..$o + 16]).try_into().unwrap());
            (bv * inv).store((&mut out_b[$o..$o + 16]).try_into().unwrap());
        }};
    }

    let groups = n / 64;
    for g in 0..groups {
        let base = g * 64;
        let bytes = &src_rgb[base * 3..base * 3 + 192];
        let v: [__m512i; 3] = core::array::from_fn(|q| {
            let b: &[u8; 64] = bytes[64 * q..64 * q + 64].try_into().unwrap();
            _mm512_loadu_si512(b)
        });
        let rv = srgb64_channel_v4x::<0>(&lut_bytes, &v);
        let gv = srgb64_channel_v4x::<1>(&lut_bytes, &v);
        let bv = srgb64_channel_v4x::<2>(&lut_bytes, &v);
        for m in 0..4 {
            let o = base + m * 16;
            eval16!(rv[m], gv[m], bv[m], o);
        }
    }
    let chunks = n / 16;
    if groups * 4 < chunks {
        let lut_regs = srgb_lut_regs_v4x();
        for c in groups * 4..chunks {
            let o = c * 16;
            let bytes: &[u8; 48] = src_rgb[o * 3..o * 3 + 48].try_into().unwrap();
            let (rv, gv, bv) = srgb16_lanes_v4x(&lut_regs, bytes);
            eval16!(rv, gv, bv, o);
        }
    }
    let lut = &SRGB_U8_LUT;
    for i in (chunks * 16)..n {
        let r = lut[src_rgb[i * 3] as usize];
        let g = lut[src_rgb[i * 3 + 1] as usize];
        let b = lut[src_rgb[i * 3 + 2] as usize];
        let (y, a, bk) = linear_rec709_to_drw_a05_okrat25_scalar(r, g, b);
        out_y[i] = y;
        out_a[i] = a;
        out_b[i] = bk;
    }
}

/// Dispatch fused SDR `sRGB u8` row conversion directly to `DRW-CO` + `OKLabRat25`.
pub(crate) fn convert_srgb_u8_slice(
    color_space: CleanCoreColorSpace,
    src_rgb: &[u8],
    out_y: &mut [f32],
    out_a: &mut [f32],
    out_b: &mut [f32],
) {
    match color_space {
        CleanCoreColorSpace::DrwCoA05OkRat25 => {
            #[cfg(all(target_arch = "x86_64", feature = "avx512"))]
            if let Some(tok) = archmage::X64V4xToken::summon() {
                srgb_u8_slice_to_drw_a05_okrat25_v4x(tok, src_rgb, out_y, out_a, out_b);
                return;
            }
            attuned!(
                srgb_u8_slice_to_drw_a05_okrat25_impl(src_rgb, out_y, out_a, out_b),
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

    #[test]
    fn fused_srgb_u8_conversion_is_bit_exact_with_lut_plus_lin709() {
        let vals = [0u8, 1, 2, 17, 64, 127, 128, 191, 254, 255];
        let mut rgb = Vec::with_capacity(vals.len() * vals.len() * vals.len() * 3 + 17 * 3);
        for &r in &vals {
            for &g in &vals {
                for &b in &vals {
                    rgb.push(r);
                    rgb.push(g);
                    rgb.push(b);
                }
            }
        }
        // Add an odd tail (< 64 px) to exercise every SIMD + scalar remainder path.
        for i in 0..17u8 {
            rgb.push(i.wrapping_mul(15));
            rgb.push(i.wrapping_mul(29));
            rgb.push(255 - i.wrapping_mul(11));
        }
        let n = rgb.len() / 3;
        let (mut y_fused, mut a_fused, mut b_fused) =
            (vec![0.0f32; n], vec![0.0f32; n], vec![0.0f32; n]);
        convert_srgb_u8_slice(
            CleanCoreColorSpace::DrwCoA05OkRat25,
            &rgb,
            &mut y_fused,
            &mut a_fused,
            &mut b_fused,
        );

        let (mut lr, mut lg, mut lb) = (vec![0.0f32; n], vec![0.0f32; n], vec![0.0f32; n]);
        for i in 0..n {
            lr[i] = SRGB_U8_LUT[rgb[i * 3] as usize];
            lg[i] = SRGB_U8_LUT[rgb[i * 3 + 1] as usize];
            lb[i] = SRGB_U8_LUT[rgb[i * 3 + 2] as usize];
        }
        let (mut y_ref, mut a_ref, mut b_ref) = (vec![0.0f32; n], vec![0.0f32; n], vec![0.0f32; n]);
        convert_lin709_slice(
            CleanCoreColorSpace::DrwCoA05OkRat25,
            &lr,
            &lg,
            &lb,
            &mut y_ref,
            &mut a_ref,
            &mut b_ref,
        );

        for i in 0..n {
            assert_eq!(
                y_fused[i].to_bits(),
                y_ref[i].to_bits(),
                "Y mismatch at px {i} rgb={:?}",
                &rgb[i * 3..i * 3 + 3]
            );
            assert_eq!(
                a_fused[i].to_bits(),
                a_ref[i].to_bits(),
                "A mismatch at px {i} rgb={:?}",
                &rgb[i * 3..i * 3 + 3]
            );
            assert_eq!(
                b_fused[i].to_bits(),
                b_ref[i].to_bits(),
                "B mismatch at px {i} rgb={:?}",
                &rgb[i * 3..i * 3 + 3]
            );
        }
    }
}
