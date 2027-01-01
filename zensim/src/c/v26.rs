//! `CleanFeatureCore v2.6` additive perceptual features (`+70` cols `164..234`, `D_CLEAN_V26 = 234`)
//! and 5-scalar reference-only context vector `ref_ctx: [f64; 5]` (`ref_ctx[0] == ref_f1` bit-exact).
//!
//! Guarantees:
//! - Columns `0..164` and `ref_ctx[0]` are `0.00e+00` bit-identical to `CleanFeatureCore v2.5`.
//! - Every feature in `164..234` is finite, strictly `>= 0.0`, `0.0` at exact identity, and
//!   bounded/soft-saturated for HDR (`203..10,000` nits) and dial monotonicity safety.
//! - Exact `0.00e+00` deterministic parity across `1T == MT` and `oneshot == CleanCorePreparedRef`.

use archmage::prelude::*;
use magemath::SimdMath as _;
use magemath::log1pf::{Log1pfDomain, Log1pfOptions};

use crate::c::block_accum::{tile_coact_gains_simd, tile_scov_16_simd};
use crate::c::block_simd::{Block16L1Reuse, PreparedBlock16};
use crate::c::model::ModelExecPlan;

/// Bit-exact SIMD `ln(1 + x)` on strictly non-negative inputs (`x >= 0.0`).
const V26_LOG1P: u128 = Log1pfOptions::new()
    .domain(Log1pfDomain::NonNegative)
    .midp()
    .bit_exact()
    .clamp_finite()
    .caller()
    .bits();

macro_rules! sum8_f64 {
    ($v:expr) => {{
        let a = $v.to_array();
        a[0] as f64
            + a[1] as f64
            + a[2] as f64
            + a[3] as f64
            + a[4] as f64
            + a[5] as f64
            + a[6] as f64
            + a[7] as f64
    }};
}

macro_rules! add_sum16_f64 {
    ($acc:expr, $v:expr) => {{
        let a = $v.to_array();
        $acc += a[0] as f64
            + a[1] as f64
            + a[2] as f64
            + a[3] as f64
            + a[4] as f64
            + a[5] as f64
            + a[6] as f64
            + a[7] as f64;
        $acc += a[8] as f64
            + a[9] as f64
            + a[10] as f64
            + a[11] as f64
            + a[12] as f64
            + a[13] as f64
            + a[14] as f64
            + a[15] as f64;
    }};
}
#[cfg(any(feature = "custom-models", feature = "training"))]
use crate::c::features::clean_feature_names;
use crate::c::features::{D_CLEAN, MAD_LO_EPS, SCOV_LUMA_EPS};
use crate::c::pyramid::{extract_4x4, haar2d_plane, haar2d_plane_ll_only};

/// Total number of full-frame `CleanFeatureCore v2.6` features (`164` v2.5 + `70` v2.6).
pub const D_CLEAN_V26: usize = D_CLEAN + D_CLEAN_V26_EXTRA;
/// Number of additive `CleanFeatureCore v2.6` columns (`164..234`).
pub const D_CLEAN_V26_EXTRA: usize = 70;
/// Dimension of the 100% reference-only context vector `[ref_f1, flat, edge, dark, chroma_sat]`.
pub const D_REF_CTX: usize = 5;

/// Names for the `70` additive `CleanFeatureCore v2.6` columns (`164..234`).
#[cfg(any(feature = "custom-models", feature = "training"))]
pub const V26_EXTRA_FEATURE_NAMES: [&str; D_CLEAN_V26_EXTRA] = [
    // G1: Edge-saliency SS_Sim (L0 & L3) + Polar Chroma Desaturation & Hue (164..172)
    "Clean_SS_L0_magSal",
    "Clean_SS_L0_dirSal",
    "Clean_SS_L3_magSal",
    "Clean_SS_L3_magMean",
    "Clean_ChSatLoss_L1",
    "Clean_ChSatLoss_L2",
    "Clean_ChSatLoss_L3",
    "Clean_ChHue_L2",
    // G2: Complete MadLo (L0/L3) + Coarse SwdLite (L2..L4) + Matched Fsim gmPcw (172..186)
    "Clean_MadLo_L0_dSigL2",
    "Clean_MadLo_L0_combL4",
    "Clean_MadLo_L3_dSigL2",
    "Clean_MadLo_L3_combL4",
    "Clean_Swd_Y_L2_w1L2",
    "Clean_Swd_Y_L2_shpL4",
    "Clean_Swd_Y_L3_w1L2",
    "Clean_Swd_Y_L3_shpL4",
    "Clean_Swd_Y_L4_w1L2",
    "Clean_Swd_A_L2_shpMaskL4",
    "Clean_Swd_B_L2_shpMaskL4",
    "Clean_Fsim_L2_gmPcw",
    "Clean_Fsim_L1_gmPcw",
    "Clean_Fsim_L1_dirPcw",
    // G3: Bounded Activity-Normalized HF Gain ("Clean Gain") + L0/L1 Active Chroma (186..194)
    "Clean_Gain_L0_Lap_L2",
    "Clean_Gain_L0_HV_L2",
    "Clean_Gain_L1_D_L2",
    "Clean_Gain_L1_HV_L2",
    "Clean_Gain_L2_Iso_r2_L4",
    "Clean_Gain_L3_Iso_r2_L4",
    "Clean_Act_L0_ActC_L2",
    "Clean_Act_L1_ActC_L2",
    // G4: Separate H/V Split + Coarse L5 Macro-Scale + Soft-Saturated Peak Pooling (194..210)
    "Clean_CoRef_L2_r2_H_L2",
    "Clean_CoRef_L2_r2_V_L2",
    "Clean_CoRef_L3_r2_H_L2",
    "Clean_CoRef_L3_r2_V_L2",
    "Clean_Scov_L3_H_covL1",
    "Clean_Scov_L3_V_covL1",
    "Clean_Scov_L4_H_covL1",
    "Clean_Scov_L4_V_covL1",
    "Clean_CoSym_L5_r2_H_L4",
    "Clean_CoSym_L5_r2_V_L4",
    "Clean_Ch_L5_CoRef_aL2",
    "Clean_Ch_L5_CoRef_bL2",
    "Clean_SoftPeak_L1_Y",
    "Clean_SoftPeak_L2_Y",
    "Clean_SoftPeak_L3_Y",
    "Clean_SoftPeak_L2_C",
    // G5: SIMD DRW-CO MAD-HI (L0..L3 min-quadrant contrast-detection visibility, 210..226)
    "Clean_MadHi_L0_hardL2",
    "Clean_MadHi_L0_hardL4",
    "Clean_MadHi_L0_softL2",
    "Clean_MadHi_L0_softL4",
    "Clean_MadHi_L1_hardL2",
    "Clean_MadHi_L1_hardL4",
    "Clean_MadHi_L1_softL2",
    "Clean_MadHi_L1_softL4",
    "Clean_MadHi_L2_hardL2",
    "Clean_MadHi_L2_hardL4",
    "Clean_MadHi_L2_softL2",
    "Clean_MadHi_L2_softL4",
    "Clean_MadHi_L3_hardL2",
    "Clean_MadHi_L3_hardL4",
    "Clean_MadHi_L3_softL2",
    "Clean_MadHi_L3_softL4",
    // G6: SIMD DRW-CO MAD-LO (L1..L2 Haar-detail moment deviation, 226..234)
    "Clean_MadLo_L1_dStdL2",
    "Clean_MadLo_L1_dSkewL2",
    "Clean_MadLo_L1_dKurtL2",
    "Clean_MadLo_L1_combL4",
    "Clean_MadLo_L2_dStdL2",
    "Clean_MadLo_L2_dSkewL2",
    "Clean_MadLo_L2_dKurtL2",
    "Clean_MadLo_L2_combL4",
];

/// Stable human-readable names for all `D_CLEAN_V26 = 234` features (`0..164` identical to `v2.5`).
#[must_use]
#[cfg(any(feature = "custom-models", feature = "training"))]
pub const fn clean_v26_feature_names() -> [&'static str; D_CLEAN_V26] {
    let base = clean_feature_names();
    let mut out = [""; D_CLEAN_V26];
    let mut i = 0;
    while i < D_CLEAN {
        out[i] = base[i];
        i += 1;
    }
    let mut j = 0;
    while j < D_CLEAN_V26_EXTRA {
        out[D_CLEAN + j] = V26_EXTRA_FEATURE_NAMES[j];
        j += 1;
    }
    out
}

/// Deterministic per-block / per-stripe accumulator for reference-only `ref_ctx[1..5]`.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct RefCtxAcc {
    pub(crate) n_blocks: u64,
    pub(crate) flat_blocks: u64,
    pub(crate) edge_blocks: u64,
    pub(crate) dark_pixels: u64,
    pub(crate) chroma_sat_sum: f64,
}

#[attune(_*_t, +v4(cfg(avx512)), define(f32x8))]
fn ref_ctx_block_stats_impl(token: Token, pb: &PreparedBlock16) -> (u64, u64, u64, f64) {
    let mut h1_v = f32x8::zero_t(token);
    let mut v1_v = f32x8::zero_t(token);
    let mut d1_v = f32x8::zero_t(token);
    for c in 0..8 {
        let base = c * 8;
        let ah = f32x8::load_t(token, pb.ry1_h[base..base + 8].try_into().unwrap()).abs();
        let av = f32x8::load_t(token, pb.ry1_v[base..base + 8].try_into().unwrap()).abs();
        let ad = f32x8::load_t(token, pb.ry1_d[base..base + 8].try_into().unwrap()).abs();
        h1_v += ah;
        v1_v += av;
        d1_v += ad;
    }
    let h1_sum = sum8_f64!(h1_v);
    let v1_sum = sum8_f64!(v1_v);
    let d1_sum = h1_sum + v1_sum + sum8_f64!(d1_v);

    let mut d2_v = f32x8::zero_t(token);
    for c in 0..2 {
        let base = c * 8;
        let ah = f32x8::load_t(token, pb.ry2_h[base..base + 8].try_into().unwrap()).abs();
        let av = f32x8::load_t(token, pb.ry2_v[base..base + 8].try_into().unwrap()).abs();
        let ad = f32x8::load_t(token, pb.ry2_d[base..base + 8].try_into().unwrap()).abs();
        d2_v += ah + av + ad;
    }
    let d2_sum = sum8_f64!(d2_v);

    let detail_mean = 0.5 * (d1_sum / 64.0) + 0.5 * (d2_sum / 16.0);
    let is_flat = u64::from(detail_mean < 0.015);
    let hm = h1_sum / 64.0;
    let vm = v1_sum / 64.0;
    let hv = hm + vm;
    let aniso = (hm - vm).abs() / (hv + 1e-6);
    let is_edge = u64::from(hv > 0.045 && aniso > 0.30);

    let mut dark = 0u64;
    let mut csat = 0.0f64;
    for c in 0..32 {
        let base = c * 8;
        for k in 0..8 {
            if pb.ry0[base + k] < 0.35 {
                dark += 1;
            }
        }
        let a = f32x8::load_t(token, pb.ra0[base..base + 8].try_into().unwrap());
        let b = f32x8::load_t(token, pb.rb0[base..base + 8].try_into().unwrap());
        let sat = (a * a + b * b).sqrt();
        csat += sum8_f64!(sat);
    }
    (is_flat, is_edge, dark, csat)
}

impl RefCtxAcc {
    #[inline]
    pub(crate) fn add_block(&mut self, pb: &PreparedBlock16) {
        let (is_flat, is_edge, dark, csat) = attuned!(
            ref_ctx_block_stats_impl(pb),
            [_v4(cfg(avx512)), _v3, _neon, _wasm128, _scalar]
        );
        self.n_blocks += 1;
        self.flat_blocks += is_flat;
        self.edge_blocks += is_edge;
        self.dark_pixels += dark;
        self.chroma_sat_sum += csat;
    }

    #[inline]
    pub(crate) fn merge(&mut self, other: &Self) {
        self.n_blocks += other.n_blocks;
        self.flat_blocks += other.flat_blocks;
        self.edge_blocks += other.edge_blocks;
        self.dark_pixels += other.dark_pixels;
        self.chroma_sat_sum += other.chroma_sat_sum;
    }

    #[must_use]
    pub(crate) fn finalize(&self, ref_f1: f64) -> [f64; D_REF_CTX] {
        let nb = self.n_blocks.max(1) as f64;
        let np = (self.n_blocks.max(1) * 256) as f64;
        let flat_frac = (self.flat_blocks as f64 / nb).clamp(0.0, 1.0);
        let edge_frac = (self.edge_blocks as f64 / nb).clamp(0.0, 1.0);
        let dark_frac = (self.dark_pixels as f64 / np).clamp(0.0, 1.0);
        let chroma_sat = ((self.chroma_sat_sum / np) / 0.15).clamp(0.0, 2.0);
        [ref_f1, flat_frac, edge_frac, dark_frac, chroma_sat]
    }
}

/// Deterministic associative accumulator for the 25 block-local `CleanCore v2.6` features.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct V26BlockAcc {
    pub(crate) n_blocks: u64,
    // G1 block-local
    pub(crate) ss_l0_wm: f64,
    pub(crate) ss_l0_wd: f64,
    pub(crate) ss_l0_wt: f64,
    pub(crate) ch_satloss_l1_s2: f64,
    pub(crate) ch_satloss_l2_s2: f64,
    pub(crate) ch_hue_l2_s2: f64,
    // G2 block-local
    pub(crate) mad_l0_dsig2: f64,
    pub(crate) mad_l0_comb4: f64,
    pub(crate) swd_y_l2_w1_2: f64,
    pub(crate) swd_y_l2_shp4: f64,
    pub(crate) swd_a_l2_shpm4: f64,
    pub(crate) swd_b_l2_shpm4: f64,
    pub(crate) fsim_l1_gm_num: f64,
    pub(crate) fsim_l1_dir_num: f64,
    pub(crate) fsim_l1_den: f64,
    // G3 block-local
    pub(crate) gain_l0_d_s2: f64,
    pub(crate) gain_l0_hv_s2: f64,
    pub(crate) gain_l1_d_s2: f64,
    pub(crate) gain_l1_hv_s2: f64,
    pub(crate) gain_l2_iso_s4: f64,
    pub(crate) act_l0_c_num: f64,
    pub(crate) act_l0_c_den: f64,
    pub(crate) act_l1_c_num: f64,
    pub(crate) act_l1_c_den: f64,
    // G4 block-local
    pub(crate) coref_l2_h_s2: f64,
    pub(crate) coref_l2_v_s2: f64,
    pub(crate) softpeak_l1_y_s6: f64,
    pub(crate) softpeak_l2_y_s6: f64,
    pub(crate) softpeak_l2_c_s6: f64,
}

impl V26BlockAcc {
    pub(crate) fn add_assign(&mut self, o: &Self) {
        self.n_blocks += o.n_blocks;
        self.ss_l0_wm += o.ss_l0_wm;
        self.ss_l0_wd += o.ss_l0_wd;
        self.ss_l0_wt += o.ss_l0_wt;
        self.ch_satloss_l1_s2 += o.ch_satloss_l1_s2;
        self.ch_satloss_l2_s2 += o.ch_satloss_l2_s2;
        self.ch_hue_l2_s2 += o.ch_hue_l2_s2;
        self.mad_l0_dsig2 += o.mad_l0_dsig2;
        self.mad_l0_comb4 += o.mad_l0_comb4;
        self.swd_y_l2_w1_2 += o.swd_y_l2_w1_2;
        self.swd_y_l2_shp4 += o.swd_y_l2_shp4;
        self.swd_a_l2_shpm4 += o.swd_a_l2_shpm4;
        self.swd_b_l2_shpm4 += o.swd_b_l2_shpm4;
        self.fsim_l1_gm_num += o.fsim_l1_gm_num;
        self.fsim_l1_dir_num += o.fsim_l1_dir_num;
        self.fsim_l1_den += o.fsim_l1_den;
        self.gain_l0_d_s2 += o.gain_l0_d_s2;
        self.gain_l0_hv_s2 += o.gain_l0_hv_s2;
        self.gain_l1_d_s2 += o.gain_l1_d_s2;
        self.gain_l1_hv_s2 += o.gain_l1_hv_s2;
        self.gain_l2_iso_s4 += o.gain_l2_iso_s4;
        self.act_l0_c_num += o.act_l0_c_num;
        self.act_l0_c_den += o.act_l0_c_den;
        self.act_l1_c_num += o.act_l1_c_num;
        self.act_l1_c_den += o.act_l1_c_den;
        self.coref_l2_h_s2 += o.coref_l2_h_s2;
        self.coref_l2_v_s2 += o.coref_l2_v_s2;
        self.softpeak_l1_y_s6 += o.softpeak_l1_y_s6;
        self.softpeak_l2_y_s6 += o.softpeak_l2_y_s6;
        self.softpeak_l2_c_s6 += o.softpeak_l2_c_s6;
    }

    /// Finalize all 25 strict zero-halo block-local `CleanCore v2.6` features directly into their
    /// canonical slots in `out[164..210]` (bit-identical to `write_v26_extra_into_out`).
    pub(crate) fn write_block_features_into(&self, out: &mut [f32; D_CLEAN_V26]) {
        let nb = self.n_blocks.max(1) as f64;
        let l2 = |s: f64, cnt: f64| (s.max(0.0) / cnt).sqrt() as f32;
        let l4 = |s: f64, cnt: f64| (s.max(0.0) / cnt).sqrt().sqrt() as f32;
        let l6 = |s: f64, cnt: f64| {
            let m = s.max(0.0) / cnt;
            if m > 0.0 {
                m.powf(1.0 / 6.0) as f32
            } else {
                0.0
            }
        };

        out[164] = if self.ss_l0_wt > 1e-12 {
            (self.ss_l0_wm / self.ss_l0_wt).max(0.0) as f32
        } else {
            0.0
        };
        out[165] = if self.ss_l0_wt > 1e-12 {
            (self.ss_l0_wd / self.ss_l0_wt).max(0.0) as f32
        } else {
            0.0
        };
        out[168] = l2(self.ch_satloss_l1_s2, nb * 64.0);
        out[169] = l2(self.ch_satloss_l2_s2, nb * 16.0);
        out[171] = l2(self.ch_hue_l2_s2, nb * 16.0);

        out[172] = l2(self.mad_l0_dsig2, nb * 16.0);
        out[173] = l4(self.mad_l0_comb4, nb * 16.0);
        out[176] = l2(self.swd_y_l2_w1_2, nb);
        out[177] = l4(self.swd_y_l2_shp4, nb);
        out[181] = l4(self.swd_a_l2_shpm4, nb);
        out[182] = l4(self.swd_b_l2_shpm4, nb);
        out[184] = if self.fsim_l1_den > 1e-12 {
            (self.fsim_l1_gm_num / self.fsim_l1_den).max(0.0) as f32
        } else {
            0.0
        };
        out[185] = if self.fsim_l1_den > 1e-12 {
            (self.fsim_l1_dir_num / self.fsim_l1_den).max(0.0) as f32
        } else {
            0.0
        };

        out[186] = l2(self.gain_l0_d_s2, nb * 196.0);
        out[187] = l2(self.gain_l0_hv_s2, nb * 64.0);
        out[188] = l2(self.gain_l1_d_s2, nb * 64.0);
        out[189] = l2(self.gain_l1_hv_s2, nb * 64.0);
        out[190] = l4(self.gain_l2_iso_s4, nb * 16.0);
        out[192] = if self.act_l0_c_den > 1e-12 {
            (self.act_l0_c_num.max(0.0) / self.act_l0_c_den).sqrt() as f32
        } else {
            0.0
        };
        out[193] = if self.act_l1_c_den > 1e-12 {
            (self.act_l1_c_num.max(0.0) / self.act_l1_c_den).sqrt() as f32
        } else {
            0.0
        };

        out[194] = l2(self.coref_l2_h_s2, nb * 16.0);
        out[195] = l2(self.coref_l2_v_s2, nb * 16.0);
        out[206] = l6(self.softpeak_l1_y_s6, nb * 64.0);
        out[207] = l6(self.softpeak_l2_y_s6, nb * 16.0);
        out[209] = l6(self.softpeak_l2_c_s6, nb * 16.0);
    }
}

#[inline]
fn pow6(x: f64) -> f64 {
    let x2 = x * x;
    x2 * x2 * x2
}

#[inline]
fn swd_16_w1_and_shape(r: &[f32; 16], d: &[f32; 16]) -> (f64, f64) {
    let mut sr = *r;
    let mut sd = *d;
    sr.sort_unstable_by(f32::total_cmp);
    sd.sort_unstable_by(f32::total_cmp);
    let mut mr = 0.0f64;
    let mut md = 0.0f64;
    let mut w1 = 0.0f64;
    for i in 0..16 {
        let rv = sr[i] as f64;
        let dv = sd[i] as f64;
        mr += rv;
        md += dv;
        w1 += (rv - dv).abs();
    }
    mr *= 1.0 / 16.0;
    md *= 1.0 / 16.0;
    let mut shp = 0.0f64;
    for i in 0..16 {
        shp += ((sr[i] as f64 - mr) - (sd[i] as f64 - md)).abs();
    }
    (w1 * (1.0 / 16.0), shp * (1.0 / 16.0))
}

#[inline]
fn mad_lo_moments_16_scalar(r: &[f32; 16], d: &[f32; 16]) -> (f64, f64) {
    let mut mr = 0.0f64;
    let mut md = 0.0f64;
    for i in 0..16 {
        mr += r[i] as f64;
        md += d[i] as f64;
    }
    mr *= 1.0 / 16.0;
    md *= 1.0 / 16.0;
    let (mut vr, mut vd, mut m3r, mut m3d, mut m4r, mut m4d) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    for i in 0..16 {
        let dr = r[i] as f64 - mr;
        let dd = d[i] as f64 - md;
        let dr2 = dr * dr;
        let dd2 = dd * dd;
        vr += dr2;
        vd += dd2;
        m3r += dr2 * dr;
        m3d += dd2 * dd;
        m4r += dr2 * dr2;
        m4d += dd2 * dd2;
    }
    vr *= 1.0 / 16.0;
    vd *= 1.0 / 16.0;
    m3r *= 1.0 / 16.0;
    m3d *= 1.0 / 16.0;
    m4r *= 1.0 / 16.0;
    m4d *= 1.0 / 16.0;

    let eps = MAD_LO_EPS as f64;
    let sig_r = (vr + eps).sqrt();
    let sig_d = (vd + eps).sqrt();
    let d_sig = (sig_r - sig_d).abs();
    let sk_r = (m3r / (sig_r * sig_r * sig_r)).clamp(-4.0, 4.0);
    let sk_d = (m3d / (sig_d * sig_d * sig_d)).clamp(-4.0, 4.0);
    let ku_r = (m4r / ((vr + eps) * (vr + eps))).clamp(0.0, 10.0);
    let ku_d = (m4d / ((vd + eps) * (vd + eps))).clamp(0.0, 10.0);
    let sal = (sig_r.max(sig_d) / (sig_r.max(sig_d) + 0.02)).min(1.0);
    let d_sk = (sk_r - sk_d).abs() * sal * 0.05;
    let d_ku = (ku_r - ku_d).abs() * sal * 0.02;
    (d_sig, d_sig + d_sk + d_ku)
}

/// Symmetric `L1` (`8×8`) and `L2` (`4×4`) DRW-CO Haar planes for one `16×16` block,
/// reused directly by `MadAcc` (`Clean_MadHi_L1/L2` and `Clean_MadLo_L1/L2`).
pub(crate) struct Block16MadPlanes {
    pub(crate) ry1_l: [f32; 64],
    pub(crate) ry1_h: [f32; 64],
    pub(crate) ry1_v: [f32; 64],
    pub(crate) ry1_d: [f32; 64],
    pub(crate) dy1_l: [f32; 64],
    pub(crate) dy1_h: [f32; 64],
    pub(crate) dy1_v: [f32; 64],
    pub(crate) dy1_d: [f32; 64],
    pub(crate) ry2_l: [f32; 16],
    pub(crate) ry2_h: [f32; 16],
    pub(crate) ry2_v: [f32; 16],
    pub(crate) ry2_d: [f32; 16],
    pub(crate) dy2_l: [f32; 16],
    pub(crate) dy2_h: [f32; 16],
    pub(crate) dy2_v: [f32; 16],
    pub(crate) dy2_d: [f32; 16],
}

impl Default for Block16MadPlanes {
    fn default() -> Self {
        Self {
            ry1_l: [0.0; 64],
            ry1_h: [0.0; 64],
            ry1_v: [0.0; 64],
            ry1_d: [0.0; 64],
            dy1_l: [0.0; 64],
            dy1_h: [0.0; 64],
            dy1_v: [0.0; 64],
            dy1_d: [0.0; 64],
            ry2_l: [0.0; 16],
            ry2_h: [0.0; 16],
            ry2_v: [0.0; 16],
            ry2_d: [0.0; 16],
            dy2_l: [0.0; 16],
            dy2_h: [0.0; 16],
            dy2_v: [0.0; 16],
            dy2_d: [0.0; 16],
        }
    }
}

/// Compute exact `v2.6` reference `L1/L2` Haar detail planes for warm `MAD-LO` stat caching
/// (bit-identical to `eval_block16_v26_extra_impl`).
pub(crate) fn compute_ref_mad_lo_planes(
    pb: &PreparedBlock16,
    ry1_h: &mut [f32; 64],
    ry1_d: &mut [f32; 64],
    ry2_h: &mut [f32; 16],
    ry2_v: &mut [f32; 16],
    ry2_d: &mut [f32; 16],
) {
    for y in 0..8usize {
        let r0 = (2 * y) * 16;
        let r1 = r0 + 16;
        let dst = y * 8;
        for x in 0..8usize {
            let c0 = 2 * x;
            let c1 = c0 + 1;
            let a = pb.ry0[r0 + c0];
            let b = pb.ry0[r0 + c1];
            let c = pb.ry0[r1 + c0];
            let d = pb.ry0[r1 + c1];
            ry1_h[dst + x] = 0.25 * ((a - b) + (c - d));
            ry1_d[dst + x] = 0.25 * ((a - b) - (c - d));
        }
    }
    for y in 0..4usize {
        let r0 = (2 * y) * 8;
        let r1 = r0 + 8;
        for x in 0..4usize {
            let c0 = 2 * x;
            let c1 = c0 + 1;
            let i = y * 4 + x;
            let a = pb.ry1_l[r0 + c0];
            let b = pb.ry1_l[r0 + c1];
            let c = pb.ry1_l[r1 + c0];
            let d = pb.ry1_l[r1 + c1];
            ry2_h[i] = 0.25 * ((a - b) + (c - d));
            ry2_v[i] = 0.25 * ((a + b) - (c + d));
            ry2_d[i] = 0.25 * ((a - b) - (c - d));
        }
    }
}

/// Evaluate all 25 block-local `CleanCore v2.6` additive features on one `16×16` DRW-CO block
/// and return the symmetric `L1/L2` Haar planes for zero-overhead `MadAcc` accumulation.
pub(crate) fn eval_block16_v26_extra(
    pb: &PreparedBlock16,
    dy0: &[f32; 256],
    da0: &[f32; 256],
    db0: &[f32; 256],
) -> (V26BlockAcc, Block16MadPlanes) {
    let mut acc = V26BlockAcc::default();
    let mut planes = Block16MadPlanes::default();
    eval_block16_v26_extra_into(
        pb,
        dy0,
        da0,
        db0,
        None,
        Some(&mut planes),
        ModelExecPlan::FULL,
        &mut acc,
    );
    (acc, planes)
}

/// Evaluate all 25 block-local `CleanCore v2.6` additive features without copying `Block16MadPlanes`.
pub(crate) fn eval_block16_v26_extra_only(
    pb: &PreparedBlock16,
    dy0: &[f32; 256],
    da0: &[f32; 256],
    db0: &[f32; 256],
) -> V26BlockAcc {
    let mut acc = V26BlockAcc::default();
    eval_block16_v26_extra_into(pb, dy0, da0, db0, None, None, ModelExecPlan::FULL, &mut acc);
    acc
}

/// Zero-allocation in-place plan-masked `v2.6` block evaluator that accumulates directly into
/// `acc`, reuses candidate `L1` Haar subbands from `l1_reuse`, and optionally writes
/// `Block16MadPlanes` into a caller-reused stack buffer.
#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_block16_v26_extra_into(
    pb: &PreparedBlock16,
    dy0: &[f32; 256],
    da0: &[f32; 256],
    db0: &[f32; 256],
    l1_reuse: Option<&Block16L1Reuse>,
    planes_out: Option<&mut Block16MadPlanes>,
    plan: ModelExecPlan,
    acc: &mut V26BlockAcc,
) {
    attuned!(
        eval_block16_v26_extra_impl(pb, dy0, da0, db0, l1_reuse, planes_out, plan, acc),
        [_v4(cfg(avx512)), _v3, _neon, _wasm128, _scalar]
    )
}

/// Zero-gather AVX-512 Step 1 for `eval_block16_v26_extra_impl`: processes 2 output rows
/// (16 lanes!) per iteration using contiguous row loads + `_mm512_permutex2var_ps` instead of
/// 192 scalar deinterleaves, bit-exact with the scalar/V3 loop across all `f32`/`f64` outputs.
#[cfg(all(target_arch = "x86_64", feature = "avx512"))]
#[archmage::arcane(import_intrinsics)]
#[allow(clippy::too_many_arguments)]
fn v26_step1_l1_l0_v4(
    _token: archmage::X64V4Token,
    pb: &PreparedBlock16,
    dy0: &[f32; 256],
    da0: &[f32; 256],
    db0: &[f32; 256],
    compute_dy1_lv: bool,
    need_l1_chroma_compute: bool,
    need_l0_grad: bool,
    ry1_h: &mut [f32; 64],
    ry1_d: &mut [f32; 64],
    dy1_h: &mut [f32; 64],
    dy1_d: &mut [f32; 64],
    dy1_l_buf: &mut [f32; 64],
    dy1_v_buf: &mut [f32; 64],
    da1_l_buf: &mut [f32; 64],
    db1_l_buf: &mut [f32; 64],
    acc: &mut V26BlockAcc,
) {
    let pe = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
    let po = _mm512_setr_epi32(1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31);
    let v_zero = _mm512_setzero_ps();
    let v_one = _mm512_set1_ps(1.0);
    let v_half = _mm512_set1_ps(0.5);
    let v_025 = _mm512_set1_ps(0.25);
    let v_0002 = _mm512_set1_ps(0.002);
    let v_0015 = _mm512_set1_ps(0.015);
    let v_004 = _mm512_set1_ps(0.04);
    let v_012 = _mm512_set1_ps(0.12);
    let v_003 = _mm512_set1_ps(0.03);
    let v_4 = _mm512_set1_ps(4.0);
    let sign_mask = _mm512_set1_epi32(0x7fff_ffff_u32 as i32);

    macro_rules! load_2x2_pair {
        ($src:expr, $pair:expr) => {{
            let r0 = (4 * $pair) * 16;
            let r1 = r0 + 16;
            let r2 = r0 + 32;
            let r3 = r0 + 48;
            let v0 = _mm512_loadu_ps($src[r0..r0 + 16].try_into().unwrap());
            let v1 = _mm512_loadu_ps($src[r1..r1 + 16].try_into().unwrap());
            let v2 = _mm512_loadu_ps($src[r2..r2 + 16].try_into().unwrap());
            let v3 = _mm512_loadu_ps($src[r3..r3 + 16].try_into().unwrap());
            (
                _mm512_permutex2var_ps(v0, pe, v2),
                _mm512_permutex2var_ps(v0, po, v2),
                _mm512_permutex2var_ps(v1, pe, v3),
                _mm512_permutex2var_ps(v1, po, v3),
            )
        }};
    }

    macro_rules! add_split8_f64 {
        ($dst:expr, $v:expr) => {{
            let mut a = [0.0f32; 16];
            _mm512_storeu_ps(&mut a, $v);
            $dst += a[0] as f64
                + a[1] as f64
                + a[2] as f64
                + a[3] as f64
                + a[4] as f64
                + a[5] as f64
                + a[6] as f64
                + a[7] as f64;
            $dst += a[8] as f64
                + a[9] as f64
                + a[10] as f64
                + a[11] as f64
                + a[12] as f64
                + a[13] as f64
                + a[14] as f64
                + a[15] as f64;
        }};
    }

    for pair in 0..4usize {
        let dst = pair * 16;
        let (ra, rb, rc, rd) = load_2x2_pair!(&pb.ry0, pair);
        let (da, db, dc, dd) = load_2x2_pair!(dy0, pair);

        let rab = _mm512_sub_ps(ra, rb);
        let rcd = _mm512_sub_ps(rc, rd);
        let dab = _mm512_sub_ps(da, db);
        let dcd = _mm512_sub_ps(dc, dd);
        _mm512_storeu_ps(
            (&mut ry1_h[dst..dst + 16]).try_into().unwrap(),
            _mm512_mul_ps(v_025, _mm512_add_ps(rab, rcd)),
        );
        _mm512_storeu_ps(
            (&mut ry1_d[dst..dst + 16]).try_into().unwrap(),
            _mm512_mul_ps(v_025, _mm512_sub_ps(rab, rcd)),
        );
        _mm512_storeu_ps(
            (&mut dy1_h[dst..dst + 16]).try_into().unwrap(),
            _mm512_mul_ps(v_025, _mm512_add_ps(dab, dcd)),
        );
        _mm512_storeu_ps(
            (&mut dy1_d[dst..dst + 16]).try_into().unwrap(),
            _mm512_mul_ps(v_025, _mm512_sub_ps(dab, dcd)),
        );
        if compute_dy1_lv {
            let dab_p = _mm512_add_ps(da, db);
            let dcd_p = _mm512_add_ps(dc, dd);
            _mm512_storeu_ps(
                (&mut dy1_l_buf[dst..dst + 16]).try_into().unwrap(),
                _mm512_mul_ps(v_025, _mm512_add_ps(dab_p, dcd_p)),
            );
            _mm512_storeu_ps(
                (&mut dy1_v_buf[dst..dst + 16]).try_into().unwrap(),
                _mm512_mul_ps(v_025, _mm512_sub_ps(dab_p, dcd_p)),
            );
        }

        if need_l1_chroma_compute || need_l0_grad {
            let (v_daa, v_dab, v_dac, v_dad) = load_2x2_pair!(da0, pair);
            let (v_dba, v_dbb, v_dbc, v_dbd) = load_2x2_pair!(db0, pair);

            if need_l1_chroma_compute {
                _mm512_storeu_ps(
                    (&mut da1_l_buf[dst..dst + 16]).try_into().unwrap(),
                    _mm512_mul_ps(
                        v_025,
                        _mm512_add_ps(_mm512_add_ps(v_daa, v_dab), _mm512_add_ps(v_dac, v_dad)),
                    ),
                );
                _mm512_storeu_ps(
                    (&mut db1_l_buf[dst..dst + 16]).try_into().unwrap(),
                    _mm512_mul_ps(
                        v_025,
                        _mm512_add_ps(_mm512_add_ps(v_dba, v_dbb), _mm512_add_ps(v_dbc, v_dbd)),
                    ),
                );
            }

            if need_l0_grad {
                let (v_raa, v_rab, v_rac, v_rad) = load_2x2_pair!(&pb.ra0, pair);
                let (v_rba, v_rbb, v_rbc, v_rbd) = load_2x2_pair!(&pb.rb0, pair);

                let rgx = _mm512_mul_ps(
                    v_half,
                    _mm512_add_ps(_mm512_sub_ps(rb, ra), _mm512_sub_ps(rd, rc)),
                );
                let rgy = _mm512_mul_ps(
                    v_half,
                    _mm512_add_ps(_mm512_sub_ps(rc, ra), _mm512_sub_ps(rd, rb)),
                );
                let dgx = _mm512_mul_ps(
                    v_half,
                    _mm512_add_ps(_mm512_sub_ps(db, da), _mm512_sub_ps(dd, dc)),
                );
                let dgy = _mm512_mul_ps(
                    v_half,
                    _mm512_add_ps(_mm512_sub_ps(dc, da), _mm512_sub_ps(dd, db)),
                );
                let r2 = _mm512_add_ps(_mm512_mul_ps(rgx, rgx), _mm512_mul_ps(rgy, rgy));
                let d2 = _mm512_add_ps(_mm512_mul_ps(dgx, dgx), _mm512_mul_ps(dgy, dgy));
                let mr = _mm512_sqrt_ps(r2);
                let md = _mm512_sqrt_ps(d2);
                let dx = _mm512_sub_ps(rgx, dgx);
                let dy = _mm512_sub_ps(rgy, dgy);
                let den = _mm512_add_ps(_mm512_add_ps(r2, d2), v_0002);
                let dm = _mm512_sub_ps(mr, md);
                let em = _mm512_div_ps(_mm512_mul_ps(dm, dm), den);
                let dxy2 = _mm512_add_ps(_mm512_mul_ps(dx, dx), _mm512_mul_ps(dy, dy));
                let ed = _mm512_min_ps(_mm512_div_ps(_mm512_mul_ps(v_half, dxy2), den), v_one);
                let wt = _mm512_add_ps(_mm512_max_ps(mr, md), v_0015);
                add_split8_f64!(acc.ss_l0_wm, _mm512_mul_ps(wt, em));
                add_split8_f64!(acc.ss_l0_wd, _mm512_mul_ps(wt, ed));
                add_split8_f64!(acc.ss_l0_wt, wt);

                let abs_rgx =
                    _mm512_castsi512_ps(_mm512_and_epi32(_mm512_castps_si512(rgx), sign_mask));
                let abs_rgy =
                    _mm512_castsi512_ps(_mm512_and_epi32(_mm512_castps_si512(rgy), sign_mask));
                let abs_dgx =
                    _mm512_castsi512_ps(_mm512_and_epi32(_mm512_castps_si512(dgx), sign_mask));
                let abs_dgy =
                    _mm512_castsi512_ps(_mm512_and_epi32(_mm512_castps_si512(dgy), sign_mask));
                let er_hv = _mm512_mul_ps(v_half, _mm512_add_ps(abs_rgx, abs_rgy));
                let ed_hv = _mm512_mul_ps(v_half, _mm512_add_ps(abs_dgx, abs_dgy));
                let g_hv = _mm512_mul_ps(
                    _mm512_div_ps(
                        _mm512_max_ps(_mm512_sub_ps(ed_hv, er_hv), v_zero),
                        _mm512_add_ps(_mm512_add_ps(er_hv, ed_hv), v_004),
                    ),
                    _mm512_min_ps(ed_hv, v_025),
                );
                add_split8_f64!(acc.gain_l0_hv_s2, _mm512_mul_ps(g_hv, g_hv));

                let wr = _mm512_add_ps(_mm512_div_ps(mr, _mm512_add_ps(mr, v_012)), v_003);
                let ea0 = _mm512_sub_ps(v_raa, v_daa);
                let eb0 = _mm512_sub_ps(v_rba, v_dba);
                let ea1 = _mm512_sub_ps(v_rab, v_dab);
                let eb1 = _mm512_sub_ps(v_rbb, v_dbb);
                let ea2 = _mm512_sub_ps(v_rac, v_dac);
                let eb2 = _mm512_sub_ps(v_rbc, v_dbc);
                let ea3 = _mm512_sub_ps(v_rad, v_dad);
                let eb3 = _mm512_sub_ps(v_rbd, v_dbd);
                let c0 = _mm512_add_ps(_mm512_mul_ps(ea0, ea0), _mm512_mul_ps(eb0, eb0));
                let c1 = _mm512_add_ps(_mm512_mul_ps(ea1, ea1), _mm512_mul_ps(eb1, eb1));
                let c2 = _mm512_add_ps(_mm512_mul_ps(ea2, ea2), _mm512_mul_ps(eb2, eb2));
                let c3 = _mm512_add_ps(_mm512_mul_ps(ea3, ea3), _mm512_mul_ps(eb3, eb3));
                let c_err = _mm512_add_ps(_mm512_add_ps(_mm512_add_ps(c0, c1), c2), c3);
                add_split8_f64!(acc.act_l0_c_num, _mm512_mul_ps(wr, c_err));
                add_split8_f64!(acc.act_l0_c_den, _mm512_mul_ps(v_4, wr));
            }
        }
    }
}

/// Zero-gather AVX-512 `L0 MadLo` over all 16 `4×4` sub-tiles simultaneously using contiguous
/// row loads + register-only `unpacklo/hi` transpose (0-ULP bit-exact with scalar gather).
#[cfg(all(target_arch = "x86_64", feature = "avx512"))]
#[archmage::arcane(import_intrinsics)]
fn madlo_l0_16tiles_v4(
    _token: archmage::X64V4Token,
    ry0: &[f32; 256],
    dy0: &[f32; 256],
) -> (f64, f64) {
    let mut rt_v = [_mm512_setzero_ps(); 16];
    let mut dt_v = [_mm512_setzero_ps(); 16];
    let mut mr = _mm512_setzero_ps();
    let mut md = _mm512_setzero_ps();
    for ly in 0..4usize {
        let rr0 = _mm512_loadu_ps(ry0[ly * 16..ly * 16 + 16].try_into().unwrap());
        let rr1 = _mm512_loadu_ps(ry0[(ly + 4) * 16..(ly + 4) * 16 + 16].try_into().unwrap());
        let rr2 = _mm512_loadu_ps(ry0[(ly + 8) * 16..(ly + 8) * 16 + 16].try_into().unwrap());
        let rr3 = _mm512_loadu_ps(ry0[(ly + 12) * 16..(ly + 12) * 16 + 16].try_into().unwrap());
        let ra0 = _mm512_unpacklo_ps(rr0, rr1);
        let ra1 = _mm512_unpackhi_ps(rr0, rr1);
        let ra2 = _mm512_unpacklo_ps(rr2, rr3);
        let ra3 = _mm512_unpackhi_ps(rr2, rr3);
        rt_v[ly * 4] = _mm512_castpd_ps(_mm512_unpacklo_pd(
            _mm512_castps_pd(ra0),
            _mm512_castps_pd(ra2),
        ));
        rt_v[ly * 4 + 1] = _mm512_castpd_ps(_mm512_unpackhi_pd(
            _mm512_castps_pd(ra0),
            _mm512_castps_pd(ra2),
        ));
        rt_v[ly * 4 + 2] = _mm512_castpd_ps(_mm512_unpacklo_pd(
            _mm512_castps_pd(ra1),
            _mm512_castps_pd(ra3),
        ));
        rt_v[ly * 4 + 3] = _mm512_castpd_ps(_mm512_unpackhi_pd(
            _mm512_castps_pd(ra1),
            _mm512_castps_pd(ra3),
        ));

        let dr0 = _mm512_loadu_ps(dy0[ly * 16..ly * 16 + 16].try_into().unwrap());
        let dr1 = _mm512_loadu_ps(dy0[(ly + 4) * 16..(ly + 4) * 16 + 16].try_into().unwrap());
        let dr2 = _mm512_loadu_ps(dy0[(ly + 8) * 16..(ly + 8) * 16 + 16].try_into().unwrap());
        let dr3 = _mm512_loadu_ps(dy0[(ly + 12) * 16..(ly + 12) * 16 + 16].try_into().unwrap());
        let da0 = _mm512_unpacklo_ps(dr0, dr1);
        let da1 = _mm512_unpackhi_ps(dr0, dr1);
        let da2 = _mm512_unpacklo_ps(dr2, dr3);
        let da3 = _mm512_unpackhi_ps(dr2, dr3);
        dt_v[ly * 4] = _mm512_castpd_ps(_mm512_unpacklo_pd(
            _mm512_castps_pd(da0),
            _mm512_castps_pd(da2),
        ));
        dt_v[ly * 4 + 1] = _mm512_castpd_ps(_mm512_unpackhi_pd(
            _mm512_castps_pd(da0),
            _mm512_castps_pd(da2),
        ));
        dt_v[ly * 4 + 2] = _mm512_castpd_ps(_mm512_unpacklo_pd(
            _mm512_castps_pd(da1),
            _mm512_castps_pd(da3),
        ));
        dt_v[ly * 4 + 3] = _mm512_castpd_ps(_mm512_unpackhi_pd(
            _mm512_castps_pd(da1),
            _mm512_castps_pd(da3),
        ));

        for j in 0..4usize {
            mr = _mm512_add_ps(mr, rt_v[ly * 4 + j]);
            md = _mm512_add_ps(md, dt_v[ly * 4 + j]);
        }
    }
    let v_inv16 = _mm512_set1_ps(1.0 / 16.0);
    mr = _mm512_mul_ps(mr, v_inv16);
    md = _mm512_mul_ps(md, v_inv16);
    let mut vr = _mm512_setzero_ps();
    let mut vd = _mm512_setzero_ps();
    let mut m3r = _mm512_setzero_ps();
    let mut m3d = _mm512_setzero_ps();
    let mut m4r = _mm512_setzero_ps();
    let mut m4d = _mm512_setzero_ps();
    for k in 0..16usize {
        let dr = _mm512_sub_ps(rt_v[k], mr);
        let dd = _mm512_sub_ps(dt_v[k], md);
        let dr2 = _mm512_mul_ps(dr, dr);
        let dd2 = _mm512_mul_ps(dd, dd);
        vr = _mm512_add_ps(vr, dr2);
        vd = _mm512_add_ps(vd, dd2);
        m3r = _mm512_add_ps(m3r, _mm512_mul_ps(dr2, dr));
        m3d = _mm512_add_ps(m3d, _mm512_mul_ps(dd2, dd));
        m4r = _mm512_add_ps(m4r, _mm512_mul_ps(dr2, dr2));
        m4d = _mm512_add_ps(m4d, _mm512_mul_ps(dd2, dd2));
    }
    vr = _mm512_mul_ps(vr, v_inv16);
    vd = _mm512_mul_ps(vd, v_inv16);
    m3r = _mm512_mul_ps(m3r, v_inv16);
    m3d = _mm512_mul_ps(m3d, v_inv16);
    m4r = _mm512_mul_ps(m4r, v_inv16);
    m4d = _mm512_mul_ps(m4d, v_inv16);

    let v_zero = _mm512_setzero_ps();
    let v_one = _mm512_set1_ps(1.0);
    let v_eps = _mm512_set1_ps(MAD_LO_EPS);
    let v_n4 = _mm512_set1_ps(-4.0);
    let v_4 = _mm512_set1_ps(4.0);
    let v_10 = _mm512_set1_ps(10.0);
    let v_002 = _mm512_set1_ps(0.02);
    let v_005 = _mm512_set1_ps(0.05);
    let abs_mask = _mm512_set1_epi32(0x7fff_ffff);
    macro_rules! vabs {
        ($x:expr) => {
            _mm512_castsi512_ps(_mm512_and_epi32(_mm512_castps_si512($x), abs_mask))
        };
    }

    let vre = _mm512_add_ps(vr, v_eps);
    let vde = _mm512_add_ps(vd, v_eps);
    let sig_r = _mm512_sqrt_ps(vre);
    let sig_d = _mm512_sqrt_ps(vde);
    let d_sig = vabs!(_mm512_sub_ps(sig_r, sig_d));
    let sk_r = _mm512_min_ps(
        _mm512_max_ps(
            _mm512_div_ps(m3r, _mm512_mul_ps(_mm512_mul_ps(sig_r, sig_r), sig_r)),
            v_n4,
        ),
        v_4,
    );
    let sk_d = _mm512_min_ps(
        _mm512_max_ps(
            _mm512_div_ps(m3d, _mm512_mul_ps(_mm512_mul_ps(sig_d, sig_d), sig_d)),
            v_n4,
        ),
        v_4,
    );
    let ku_r = _mm512_min_ps(
        _mm512_max_ps(_mm512_div_ps(m4r, _mm512_mul_ps(vre, vre)), v_zero),
        v_10,
    );
    let ku_d = _mm512_min_ps(
        _mm512_max_ps(_mm512_div_ps(m4d, _mm512_mul_ps(vde, vde)), v_zero),
        v_10,
    );
    let smax = _mm512_max_ps(sig_r, sig_d);
    let sal = _mm512_min_ps(_mm512_div_ps(smax, _mm512_add_ps(smax, v_002)), v_one);
    let cb = _mm512_add_ps(
        _mm512_add_ps(
            d_sig,
            _mm512_mul_ps(_mm512_mul_ps(vabs!(_mm512_sub_ps(sk_r, sk_d)), sal), v_005),
        ),
        _mm512_mul_ps(_mm512_mul_ps(vabs!(_mm512_sub_ps(ku_r, ku_d)), sal), v_002),
    );
    let cb2 = _mm512_mul_ps(cb, cb);
    let perm = _mm512_setr_epi32(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);
    let mut ds_arr = [0.0f32; 16];
    let mut cb_arr = [0.0f32; 16];
    _mm512_storeu_ps(
        &mut ds_arr,
        _mm512_permutexvar_ps(perm, _mm512_mul_ps(d_sig, d_sig)),
    );
    _mm512_storeu_ps(
        &mut cb_arr,
        _mm512_permutexvar_ps(perm, _mm512_mul_ps(cb2, cb2)),
    );
    let ds = (ds_arr[0] as f64
        + ds_arr[1] as f64
        + ds_arr[2] as f64
        + ds_arr[3] as f64
        + ds_arr[4] as f64
        + ds_arr[5] as f64
        + ds_arr[6] as f64
        + ds_arr[7] as f64)
        + (ds_arr[8] as f64
            + ds_arr[9] as f64
            + ds_arr[10] as f64
            + ds_arr[11] as f64
            + ds_arr[12] as f64
            + ds_arr[13] as f64
            + ds_arr[14] as f64
            + ds_arr[15] as f64);
    let cb4 = (cb_arr[0] as f64
        + cb_arr[1] as f64
        + cb_arr[2] as f64
        + cb_arr[3] as f64
        + cb_arr[4] as f64
        + cb_arr[5] as f64
        + cb_arr[6] as f64
        + cb_arr[7] as f64)
        + (cb_arr[8] as f64
            + cb_arr[9] as f64
            + cb_arr[10] as f64
            + cb_arr[11] as f64
            + cb_arr[12] as f64
            + cb_arr[13] as f64
            + cb_arr[14] as f64
            + cb_arr[15] as f64);
    (ds, cb4)
}

#[attune(_*_t, +v4(cfg(avx512)), define(f32x8, f32x16))]
#[allow(clippy::too_many_lines)]
fn eval_block16_v26_extra_impl(
    token: Token,
    pb: &PreparedBlock16,
    dy0: &[f32; 256],
    da0: &[f32; 256],
    db0: &[f32; 256],
    l1_reuse: Option<&Block16L1Reuse>,
    planes_out: Option<&mut Block16MadPlanes>,
    plan: ModelExecPlan,
    acc: &mut V26BlockAcc,
) {
    acc.n_blocks += 1;
    let need_planes = planes_out.is_some();
    let need_l1_chroma = plan.v26_l1_sat
        || plan.v26_l1_gain_act
        || plan.v26_l2_swd
        || plan.v26_l2_sat_hue
        || plan.v26_l2_softpeak;
    let need_l2_y = need_planes
        || plan.v26_l1_fsim
        || plan.v26_l2_swd
        || plan.v26_l2_gain
        || plan.v26_l2_coref
        || plan.v26_l2_softpeak;
    let need_l2_c = plan.v26_l2_swd || plan.v26_l2_sat_hue || plan.v26_l2_softpeak;

    let v_zero = f32x8::zero_t(token);
    let v_one = f32x8::splat_t(token, 1.0);
    let v_half = f32x8::splat_t(token, 0.5);
    let v_025 = f32x8::splat_t(token, 0.25);
    let v_0002 = f32x8::splat_t(token, 0.002);
    let v_0015 = f32x8::splat_t(token, 0.015);
    let v_004 = f32x8::splat_t(token, 0.04);
    let v_012 = f32x8::splat_t(token, 0.12);
    let v_003 = f32x8::splat_t(token, 0.03);
    let v_4 = f32x8::splat_t(token, 4.0);

    let v16_zero = f32x16::zero_t(token);
    let v16_one = f32x16::splat_t(token, 1.0);
    let v16_half = f32x16::splat_t(token, 0.5);
    let v16_025 = f32x16::splat_t(token, 0.25);
    let v16_0002 = f32x16::splat_t(token, 0.002);
    let v16_004 = f32x16::splat_t(token, 0.04);
    let v16_012 = f32x16::splat_t(token, 0.12);
    let v16_003 = f32x16::splat_t(token, 0.03);
    let v16_005 = f32x16::splat_t(token, 0.05);
    let v16_4 = f32x16::splat_t(token, 4.0);

    let ry1_l = &pb.ry1_l;
    let mut ry1_h = [0.0f32; 64];
    let ry1_v = &pb.ry1_h;
    let mut ry1_d = [0.0f32; 64];
    let ra1_l = &pb.ra1_l;
    let rb1_l = &pb.rb1_l;
    let mut dy1_l_buf = [0.0f32; 64];
    let mut dy1_h = [0.0f32; 64];
    let mut dy1_v_buf = [0.0f32; 64];
    let mut dy1_d = [0.0f32; 64];
    let mut da1_l_buf = [0.0f32; 64];
    let mut db1_l_buf = [0.0f32; 64];

    let need_l1_chroma_compute = need_l1_chroma && l1_reuse.is_none();
    let need_l1_y_compute = need_planes
        || plan.v26_l0_grad
        || plan.v26_l1_gain_act
        || plan.v26_l1_fsim
        || plan.v26_l1_softpeak
        || (need_l2_y && l1_reuse.is_none())
        || need_l1_chroma_compute;

    // 1. Fused SIMD L1 Haar (reusing dy1_l/dy1_v/da1_l/db1_l from block_simd when available) AND L0
    if need_l1_y_compute {
        #[allow(unused_mut)]
        let mut did_v4 = false;
        #[cfg(all(target_arch = "x86_64", feature = "avx512"))]
        if let Some(t4) = archmage::X64V4Token::summon() {
            v26_step1_l1_l0_v4(
                t4,
                pb,
                dy0,
                da0,
                db0,
                l1_reuse.is_none(),
                need_l1_chroma_compute,
                plan.v26_l0_grad,
                &mut ry1_h,
                &mut ry1_d,
                &mut dy1_h,
                &mut dy1_d,
                &mut dy1_l_buf,
                &mut dy1_v_buf,
                &mut da1_l_buf,
                &mut db1_l_buf,
                acc,
            );
            did_v4 = true;
        }
        if !did_v4 {
            for y in 0..8usize {
                let r0 = (2 * y) * 16;
                let r1 = r0 + 16;
                let dst = y * 8;
                let mut rya = [0.0f32; 8];
                let mut ryb = [0.0f32; 8];
                let mut ryc = [0.0f32; 8];
                let mut ryd = [0.0f32; 8];
                let mut dya = [0.0f32; 8];
                let mut dyb = [0.0f32; 8];
                let mut dyc = [0.0f32; 8];
                let mut dyd = [0.0f32; 8];
                for x in 0..8usize {
                    let c0 = 2 * x;
                    let c1 = c0 + 1;
                    rya[x] = pb.ry0[r0 + c0];
                    ryb[x] = pb.ry0[r0 + c1];
                    ryc[x] = pb.ry0[r1 + c0];
                    ryd[x] = pb.ry0[r1 + c1];
                    dya[x] = dy0[r0 + c0];
                    dyb[x] = dy0[r0 + c1];
                    dyc[x] = dy0[r1 + c0];
                    dyd[x] = dy0[r1 + c1];
                }
                let ra = f32x8::load_t(token, &rya);
                let rb = f32x8::load_t(token, &ryb);
                let rc = f32x8::load_t(token, &ryc);
                let rd = f32x8::load_t(token, &ryd);
                let da = f32x8::load_t(token, &dya);
                let db = f32x8::load_t(token, &dyb);
                let dc = f32x8::load_t(token, &dyc);
                let dd = f32x8::load_t(token, &dyd);

                (v_025 * ((ra - rb) + (rc - rd)))
                    .store((&mut ry1_h[dst..dst + 8]).try_into().unwrap());
                (v_025 * ((ra - rb) - (rc - rd)))
                    .store((&mut ry1_d[dst..dst + 8]).try_into().unwrap());
                (v_025 * ((da - db) + (dc - dd)))
                    .store((&mut dy1_h[dst..dst + 8]).try_into().unwrap());
                (v_025 * ((da - db) - (dc - dd)))
                    .store((&mut dy1_d[dst..dst + 8]).try_into().unwrap());
                if l1_reuse.is_none() {
                    (v_025 * ((da + db) + (dc + dd)))
                        .store((&mut dy1_l_buf[dst..dst + 8]).try_into().unwrap());
                    (v_025 * ((da + db) - (dc + dd)))
                        .store((&mut dy1_v_buf[dst..dst + 8]).try_into().unwrap());
                }

                if need_l1_chroma_compute || plan.v26_l0_grad {
                    let mut daa = [0.0f32; 8];
                    let mut dab = [0.0f32; 8];
                    let mut dac = [0.0f32; 8];
                    let mut dad = [0.0f32; 8];
                    let mut dba = [0.0f32; 8];
                    let mut dbb = [0.0f32; 8];
                    let mut dbc = [0.0f32; 8];
                    let mut dbd = [0.0f32; 8];
                    for x in 0..8usize {
                        let c0 = 2 * x;
                        let c1 = c0 + 1;
                        daa[x] = da0[r0 + c0];
                        dab[x] = da0[r0 + c1];
                        dac[x] = da0[r1 + c0];
                        dad[x] = da0[r1 + c1];
                        dba[x] = db0[r0 + c0];
                        dbb[x] = db0[r0 + c1];
                        dbc[x] = db0[r1 + c0];
                        dbd[x] = db0[r1 + c1];
                    }
                    let v_daa = f32x8::load_t(token, &daa);
                    let v_dab = f32x8::load_t(token, &dab);
                    let v_dac = f32x8::load_t(token, &dac);
                    let v_dad = f32x8::load_t(token, &dad);
                    let v_dba = f32x8::load_t(token, &dba);
                    let v_dbb = f32x8::load_t(token, &dbb);
                    let v_dbc = f32x8::load_t(token, &dbc);
                    let v_dbd = f32x8::load_t(token, &dbd);

                    if need_l1_chroma_compute {
                        (v_025 * ((v_daa + v_dab) + (v_dac + v_dad)))
                            .store((&mut da1_l_buf[dst..dst + 8]).try_into().unwrap());
                        (v_025 * ((v_dba + v_dbb) + (v_dbc + v_dbd)))
                            .store((&mut db1_l_buf[dst..dst + 8]).try_into().unwrap());
                    }

                    if plan.v26_l0_grad {
                        let mut raa = [0.0f32; 8];
                        let mut rab = [0.0f32; 8];
                        let mut rac = [0.0f32; 8];
                        let mut rad = [0.0f32; 8];
                        let mut rba = [0.0f32; 8];
                        let mut rbb = [0.0f32; 8];
                        let mut rbc = [0.0f32; 8];
                        let mut rbd = [0.0f32; 8];
                        for x in 0..8usize {
                            let c0 = 2 * x;
                            let c1 = c0 + 1;
                            raa[x] = pb.ra0[r0 + c0];
                            rab[x] = pb.ra0[r0 + c1];
                            rac[x] = pb.ra0[r1 + c0];
                            rad[x] = pb.ra0[r1 + c1];
                            rba[x] = pb.rb0[r0 + c0];
                            rbb[x] = pb.rb0[r0 + c1];
                            rbc[x] = pb.rb0[r1 + c0];
                            rbd[x] = pb.rb0[r1 + c1];
                        }
                        let v_raa = f32x8::load_t(token, &raa);
                        let v_rab = f32x8::load_t(token, &rab);
                        let v_rac = f32x8::load_t(token, &rac);
                        let v_rad = f32x8::load_t(token, &rad);
                        let v_rba = f32x8::load_t(token, &rba);
                        let v_rbb = f32x8::load_t(token, &rbb);
                        let v_rbc = f32x8::load_t(token, &rbc);
                        let v_rbd = f32x8::load_t(token, &rbd);

                        // L0 SS_L0, Gain_L0_HV, Act_L0_ActC
                        let rgx = v_half * ((rb - ra) + (rd - rc));
                        let rgy = v_half * ((rc - ra) + (rd - rb));
                        let dgx = v_half * ((db - da) + (dd - dc));
                        let dgy = v_half * ((dc - da) + (dd - db));
                        let r2 = rgx * rgx + rgy * rgy;
                        let d2 = dgx * dgx + dgy * dgy;
                        let mr = r2.sqrt();
                        let md = d2.sqrt();
                        let dx = rgx - dgx;
                        let dy = rgy - dgy;
                        let den = r2 + d2 + v_0002;
                        let em = ((mr - md) * (mr - md)) / den;
                        let ed = (v_half * (dx * dx + dy * dy) / den).min(v_one);
                        let wt = mr.max(md) + v_0015;
                        acc.ss_l0_wm += sum8_f64!(wt * em);
                        acc.ss_l0_wd += sum8_f64!(wt * ed);
                        acc.ss_l0_wt += sum8_f64!(wt);

                        let er_hv = v_half * (rgx.abs() + rgy.abs());
                        let ed_hv = v_half * (dgx.abs() + dgy.abs());
                        let g_hv = ((ed_hv - er_hv).max(v_zero) / (er_hv + ed_hv + v_004))
                            * ed_hv.min(v_025);
                        acc.gain_l0_hv_s2 += sum8_f64!(g_hv * g_hv);

                        let wr = mr / (mr + v_012) + v_003;
                        let ea0 = v_raa - v_daa;
                        let eb0 = v_rba - v_dba;
                        let ea1 = v_rab - v_dab;
                        let eb1 = v_rbb - v_dbb;
                        let ea2 = v_rac - v_dac;
                        let eb2 = v_rbc - v_dbc;
                        let ea3 = v_rad - v_dad;
                        let eb3 = v_rbd - v_dbd;
                        let c_err = (ea0 * ea0 + eb0 * eb0)
                            + (ea1 * ea1 + eb1 * eb1)
                            + (ea2 * ea2 + eb2 * eb2)
                            + (ea3 * ea3 + eb3 * eb3);
                        acc.act_l0_c_num += sum8_f64!(wr * c_err);
                        acc.act_l0_c_den += sum8_f64!(v_4 * wr);
                    }
                }
            }
        }
    }
    let dy1_l: &[f32; 64] = l1_reuse.map_or(&dy1_l_buf, |u| &u.dy1_l);
    let dy1_v: &[f32; 64] = l1_reuse.map_or(&dy1_v_buf, |u| &u.dy1_v);
    let da1_l: &[f32; 64] = l1_reuse.map_or(&da1_l_buf, |u| &u.da1_l);
    let db1_l: &[f32; 64] = l1_reuse.map_or(&db1_l_buf, |u| &u.db1_l);

    // L2 Haar (4x4) for ref + dist (exact association matching existing v2.6/v2.7 pins)
    let mut ry2_l = [0.0f32; 16];
    let mut ry2_h = [0.0f32; 16];
    let mut ry2_v = [0.0f32; 16];
    let mut ry2_d = [0.0f32; 16];
    let mut ra2_l = [0.0f32; 16];
    let mut rb2_l = [0.0f32; 16];
    let mut dy2_l = [0.0f32; 16];
    let mut dy2_h = [0.0f32; 16];
    let mut dy2_v = [0.0f32; 16];
    let mut dy2_d = [0.0f32; 16];
    let mut da2_l = [0.0f32; 16];
    let mut db2_l = [0.0f32; 16];
    if need_l2_y || need_l2_c {
        for y in 0..4usize {
            let r0 = (2 * y) * 8;
            let r1 = r0 + 8;
            for x in 0..4usize {
                let c0 = 2 * x;
                let c1 = c0 + 1;
                let i = y * 4 + x;
                if need_l2_y {
                    let a = ry1_l[r0 + c0];
                    let b = ry1_l[r0 + c1];
                    let c = ry1_l[r1 + c0];
                    let d = ry1_l[r1 + c1];
                    ry2_l[i] = 0.25 * ((a + b) + (c + d));
                    ry2_h[i] = 0.25 * ((a - b) + (c - d));
                    ry2_v[i] = 0.25 * ((a + b) - (c + d));
                    ry2_d[i] = 0.25 * ((a - b) - (c - d));

                    let a = dy1_l[r0 + c0];
                    let b = dy1_l[r0 + c1];
                    let c = dy1_l[r1 + c0];
                    let d = dy1_l[r1 + c1];
                    dy2_l[i] = 0.25 * ((a + b) + (c + d));
                    dy2_h[i] = 0.25 * ((a - b) + (c - d));
                    dy2_v[i] = 0.25 * ((a + b) - (c + d));
                    dy2_d[i] = 0.25 * ((a - b) - (c - d));
                }
                if need_l2_c {
                    ra2_l[i] = 0.25
                        * ((ra1_l[r0 + c0] + ra1_l[r0 + c1]) + (ra1_l[r1 + c0] + ra1_l[r1 + c1]));
                    rb2_l[i] = 0.25
                        * ((rb1_l[r0 + c0] + rb1_l[r0 + c1]) + (rb1_l[r1 + c0] + rb1_l[r1 + c1]));
                    da2_l[i] = 0.25
                        * ((da1_l[r0 + c0] + da1_l[r0 + c1]) + (da1_l[r1 + c0] + da1_l[r1 + c1]));
                    db2_l[i] = 0.25
                        * ((db1_l[r0 + c0] + db1_l[r0 + c1]) + (db1_l[r1 + c0] + db1_l[r1 + c1]));
                }
            }
        }
    }

    // 1b. SIMD 4-neighbor Laplacian HF Gain (14x14 interior: ONE f32x16 per row!)
    if plan.v26_l0_lap {
        for y in 1..15usize {
            let rm = (y - 1) * 16;
            let r0 = y * 16;
            let rp = (y + 1) * 16;
            let rc = f32x16::load_t(token, pb.ry0[r0 + 1..r0 + 17].try_into().unwrap());
            let ru = f32x16::load_t(token, pb.ry0[rm + 1..rm + 17].try_into().unwrap());
            let rl = f32x16::load_t(token, pb.ry0[r0..r0 + 16].try_into().unwrap());
            let rr = f32x16::load_t(token, pb.ry0[r0 + 2..r0 + 18].try_into().unwrap());
            let dc = f32x16::load_t(token, dy0[r0 + 1..r0 + 17].try_into().unwrap());
            let du = f32x16::load_t(token, dy0[rm + 1..rm + 17].try_into().unwrap());
            let dl = f32x16::load_t(token, dy0[r0..r0 + 16].try_into().unwrap());
            let dr = f32x16::load_t(token, dy0[r0 + 2..r0 + 18].try_into().unwrap());
            let (rd, dd) = if y < 14 {
                (
                    f32x16::load_t(token, pb.ry0[rp + 1..rp + 17].try_into().unwrap()),
                    f32x16::load_t(token, dy0[rp + 1..rp + 17].try_into().unwrap()),
                )
            } else {
                let mut ra = [0.0f32; 16];
                let mut da = [0.0f32; 16];
                ra[0..15].copy_from_slice(&pb.ry0[rp + 1..rp + 16]);
                da[0..15].copy_from_slice(&dy0[rp + 1..rp + 16]);
                (f32x16::load_t(token, &ra), f32x16::load_t(token, &da))
            };
            let lr = (rc - v16_025 * (ru + rd + rl + rr)).abs();
            let ld = (dc - v16_025 * (du + dd + dl + dr)).abs();
            let gl = ((ld - lr).max(v16_zero) / (lr + ld + v16_004)) * ld.min(v16_025);
            let a = (gl * gl).to_array();
            acc.gain_l0_d_s2 += a[0] as f64
                + a[1] as f64
                + a[2] as f64
                + a[3] as f64
                + a[4] as f64
                + a[5] as f64
                + a[6] as f64
                + a[7] as f64;
            acc.gain_l0_d_s2 += a[8] as f64
                + a[9] as f64
                + a[10] as f64
                + a[11] as f64
                + a[12] as f64
                + a[13] as f64;
        }
    }

    // 2. SIMD L0 MadLo on ALL 16 non-overlapping 4x4 sub-tiles simultaneously in ONE f32x16 pass!
    if plan.v26_l0_madlo {
        #[cfg(all(target_arch = "x86_64", feature = "avx512"))]
        let done_v4 = if let Some(v4) = archmage::X64V4Token::summon() {
            let (ds, cb4) = madlo_l0_16tiles_v4(v4, &pb.ry0, dy0);
            acc.mad_l0_dsig2 += ds;
            acc.mad_l0_comb4 += cb4;
            true
        } else {
            false
        };
        #[cfg(not(all(target_arch = "x86_64", feature = "avx512")))]
        let done_v4 = false;
        if !done_v4 {
            let v_inv16 = f32x16::splat_t(token, 1.0 / 16.0);
            let v_eps = f32x16::splat_t(token, MAD_LO_EPS);
            let v_n4 = f32x16::splat_t(token, -4.0);
            let v_10 = f32x16::splat_t(token, 10.0);
            let v_002 = f32x16::splat_t(token, 0.02);
            let mut rt_v = [v16_zero; 16];
            let mut dt_v = [v16_zero; 16];
            let mut mr = v16_zero;
            let mut md = v16_zero;
            for ly in 0..4usize {
                for lx in 0..4usize {
                    let k = ly * 4 + lx;
                    let mut ra_k = [0.0f32; 16];
                    let mut da_k = [0.0f32; 16];
                    for lane in 0..16usize {
                        let ty = lane >> 2;
                        let tx = lane & 3;
                        let idx = (ty * 4 + ly) * 16 + tx * 4 + lx;
                        ra_k[lane] = pb.ry0[idx];
                        da_k[lane] = dy0[idx];
                    }
                    let rv = f32x16::load_t(token, &ra_k);
                    let dv = f32x16::load_t(token, &da_k);
                    rt_v[k] = rv;
                    dt_v[k] = dv;
                    mr += rv;
                    md += dv;
                }
            }
            mr *= v_inv16;
            md *= v_inv16;
            let mut vr = v16_zero;
            let mut vd = v16_zero;
            let mut m3r = v16_zero;
            let mut m3d = v16_zero;
            let mut m4r = v16_zero;
            let mut m4d = v16_zero;
            for k in 0..16usize {
                let dr = rt_v[k] - mr;
                let dd = dt_v[k] - md;
                let dr2 = dr * dr;
                let dd2 = dd * dd;
                vr += dr2;
                vd += dd2;
                m3r += dr2 * dr;
                m3d += dd2 * dd;
                m4r += dr2 * dr2;
                m4d += dd2 * dd2;
            }
            vr *= v_inv16;
            vd *= v_inv16;
            m3r *= v_inv16;
            m3d *= v_inv16;
            m4r *= v_inv16;
            m4d *= v_inv16;

            let vre = vr + v_eps;
            let vde = vd + v_eps;
            let sig_r = vre.sqrt();
            let sig_d = vde.sqrt();
            let d_sig = (sig_r - sig_d).abs();
            let sk_r = (m3r / (sig_r * sig_r * sig_r)).max(v_n4).min(v16_4);
            let sk_d = (m3d / (sig_d * sig_d * sig_d)).max(v_n4).min(v16_4);
            let ku_r = (m4r / (vre * vre)).max(v16_zero).min(v_10);
            let ku_d = (m4d / (vde * vde)).max(v16_zero).min(v_10);
            let smax = sig_r.max(sig_d);
            let sal = (smax / (smax + v_002)).min(v16_one);
            let cb =
                d_sig + (sk_r - sk_d).abs() * sal * v16_005 + (ku_r - ku_d).abs() * sal * v_002;
            let cb2 = cb * cb;
            add_sum16_f64!(acc.mad_l0_dsig2, d_sig * d_sig);
            add_sum16_f64!(acc.mad_l0_comb4, cb2 * cb2);
        }
    }

    // 3. SIMD L1 (8x8 in 4x f32x16 pairs of rows): ChSatLoss_L1, Gain_L1_D/HV, Act_L1_ActC, Fsim_L1, SoftPeak_L1_Y
    if plan.v26_l1_sat || plan.v26_l1_gain_act || plan.v26_l1_fsim || plan.v26_l1_softpeak {
        let v_pc_tau = f32x16::splat_t(token, 0.0025);
        let v_pc_eps = f32x16::splat_t(token, 1e-4);
        let v_095 = f32x16::splat_t(token, 0.95);
        let v_inv3 = f32x16::splat_t(token, 1.0 / 3.0);
        let v_inv008 = f32x16::splat_t(token, 1.0 / 0.08);
        for pair in 0..4usize {
            let base = pair * 16;
            let ty = pair >> 1;
            let y2 = pair;

            let (ra, rb, da, db) = if plan.v26_l1_sat || plan.v26_l1_gain_act {
                (
                    f32x16::load_t(token, ra1_l[base..base + 16].try_into().unwrap()),
                    f32x16::load_t(token, rb1_l[base..base + 16].try_into().unwrap()),
                    f32x16::load_t(token, da1_l[base..base + 16].try_into().unwrap()),
                    f32x16::load_t(token, db1_l[base..base + 16].try_into().unwrap()),
                )
            } else {
                (v16_zero, v16_zero, v16_zero, v16_zero)
            };

            if plan.v26_l1_sat {
                let sr = (ra * ra + rb * rb).sqrt();
                let sd = (da * da + db * db).sqrt();
                let sloss = (sr - sd).max(v16_zero) / (sr + v16_004);
                let w_sat = sr / (sr + v16_004);
                add_sum16_f64!(acc.ch_satloss_l1_s2, w_sat * sloss * sloss);
            }

            if plan.v26_l1_gain_act || plan.v26_l1_fsim || plan.v26_l1_softpeak {
                let rh = f32x16::load_t(token, ry1_h[base..base + 16].try_into().unwrap());
                let rv = f32x16::load_t(token, ry1_v[base..base + 16].try_into().unwrap());
                let dh = f32x16::load_t(token, dy1_h[base..base + 16].try_into().unwrap());
                let dv = f32x16::load_t(token, dy1_v[base..base + 16].try_into().unwrap());
                let arh = rh.abs();
                let arv = rv.abs();
                let adh = dh.abs();
                let adv = dv.abs();

                if plan.v26_l1_gain_act {
                    let rd = f32x16::load_t(token, ry1_d[base..base + 16].try_into().unwrap());
                    let dd = f32x16::load_t(token, dy1_d[base..base + 16].try_into().unwrap());
                    let ard = rd.abs();
                    let add = dd.abs();

                    let g_d =
                        ((add - ard).max(v16_zero) / (ard + add + v16_004)) * add.min(v16_025);
                    add_sum16_f64!(acc.gain_l1_d_s2, g_d * g_d);

                    let er_hv = v16_half * (arh + arv);
                    let ed_hv = v16_half * (adh + adv);
                    let g_hv = ((ed_hv - er_hv).max(v16_zero) / (er_hv + ed_hv + v16_004))
                        * ed_hv.min(v16_025);
                    add_sum16_f64!(acc.gain_l1_hv_s2, g_hv * g_hv);

                    let er_act = arh + arv + ard;
                    let wr = er_act / (er_act + v16_012) + v16_003;
                    let ea = ra - da;
                    let eb = rb - db;
                    add_sum16_f64!(acc.act_l1_c_num, wr * (ea * ea + eb * eb));
                    add_sum16_f64!(acc.act_l1_c_den, wr);
                }

                let dgh = rh - dh;
                let dgv = rv - dv;

                if plan.v26_l1_fsim {
                    let b2 = y2 * 4;
                    let rh2 = f32x16::from_array_t(
                        token,
                        [
                            ry2_h[b2],
                            ry2_h[b2],
                            ry2_h[b2 + 1],
                            ry2_h[b2 + 1],
                            ry2_h[b2 + 2],
                            ry2_h[b2 + 2],
                            ry2_h[b2 + 3],
                            ry2_h[b2 + 3],
                            ry2_h[b2],
                            ry2_h[b2],
                            ry2_h[b2 + 1],
                            ry2_h[b2 + 1],
                            ry2_h[b2 + 2],
                            ry2_h[b2 + 2],
                            ry2_h[b2 + 3],
                            ry2_h[b2 + 3],
                        ],
                    );
                    let rv2 = f32x16::from_array_t(
                        token,
                        [
                            ry2_v[b2],
                            ry2_v[b2],
                            ry2_v[b2 + 1],
                            ry2_v[b2 + 1],
                            ry2_v[b2 + 2],
                            ry2_v[b2 + 2],
                            ry2_v[b2 + 3],
                            ry2_v[b2 + 3],
                            ry2_v[b2],
                            ry2_v[b2],
                            ry2_v[b2 + 1],
                            ry2_v[b2 + 1],
                            ry2_v[b2 + 2],
                            ry2_v[b2 + 2],
                            ry2_v[b2 + 3],
                            ry2_v[b2 + 3],
                        ],
                    );
                    let dh2 = f32x16::from_array_t(
                        token,
                        [
                            dy2_h[b2],
                            dy2_h[b2],
                            dy2_h[b2 + 1],
                            dy2_h[b2 + 1],
                            dy2_h[b2 + 2],
                            dy2_h[b2 + 2],
                            dy2_h[b2 + 3],
                            dy2_h[b2 + 3],
                            dy2_h[b2],
                            dy2_h[b2],
                            dy2_h[b2 + 1],
                            dy2_h[b2 + 1],
                            dy2_h[b2 + 2],
                            dy2_h[b2 + 2],
                            dy2_h[b2 + 3],
                            dy2_h[b2 + 3],
                        ],
                    );
                    let dv2 = f32x16::from_array_t(
                        token,
                        [
                            dy2_v[b2],
                            dy2_v[b2],
                            dy2_v[b2 + 1],
                            dy2_v[b2 + 1],
                            dy2_v[b2 + 2],
                            dy2_v[b2 + 2],
                            dy2_v[b2 + 3],
                            dy2_v[b2 + 3],
                            dy2_v[b2],
                            dy2_v[b2],
                            dy2_v[b2 + 1],
                            dy2_v[b2 + 1],
                            dy2_v[b2 + 2],
                            dy2_v[b2 + 2],
                            dy2_v[b2 + 3],
                            dy2_v[b2 + 3],
                        ],
                    );

                    let rch_x = rh + rh2;
                    let rch_y = rv + rv2;
                    let r_coh = (rch_x * rch_x + rch_y * rch_y).sqrt();
                    let rtx = arh + rh2.abs();
                    let rty = arv + rv2.abs();
                    let r_tot = (rtx * rtx + rty * rty).sqrt();
                    let rpc = ((r_coh - v_pc_tau).max(v16_zero) / (r_tot + v_pc_eps)).min(v16_one);

                    let dch_x = dh + dh2;
                    let dch_y = dv + dv2;
                    let d_coh = (dch_x * dch_x + dch_y * dch_y).sqrt();
                    let dtx = adh + dh2.abs();
                    let dty = adv + dv2.abs();
                    let d_tot = (dtx * dtx + dty * dty).sqrt();
                    let dpc = ((d_coh - v_pc_tau).max(v16_zero) / (d_tot + v_pc_eps)).min(v16_one);

                    let r2 = rh * rh + rv * rv;
                    let d2 = dh * dh + dv * dv;
                    let mr = r2.sqrt();
                    let md = d2.sqrt();
                    let den_g = r2 + d2 + v16_0002;
                    let fg_m = (((mr - md) * (mr - md)) / den_g).max(v16_zero).min(v16_one);
                    let fg_dir = (v16_half * (dgh * dgh + dgv * dgv) / den_g)
                        .max(v16_zero)
                        .min(v16_one);
                    let w_pc = v16_005 + v_095 * rpc.max(dpc);
                    add_sum16_f64!(acc.fsim_l1_gm_num, fg_m * w_pc);
                    add_sum16_f64!(acc.fsim_l1_dir_num, fg_dir * w_pc);
                    add_sum16_f64!(acc.fsim_l1_den, w_pc);
                }

                if plan.v26_l1_softpeak {
                    let g0 = pb.rg1[ty * 2].1.0;
                    let g1 = pb.rg1[ty * 2 + 1].1.0;
                    let rg1_d = f32x16::from_array_t(
                        token,
                        [
                            g0, g0, g0, g0, g1, g1, g1, g1, g0, g0, g0, g0, g1, g1, g1, g1,
                        ],
                    );
                    let rd = f32x16::load_t(token, ry1_d[base..base + 16].try_into().unwrap());
                    let dd = f32x16::load_t(token, dy1_d[base..base + 16].try_into().unwrap());
                    let e_y = rg1_d * (dgh.abs() + dgv.abs() + (rd - dd).abs()) * v_inv3;
                    let ly = (e_y * v_inv008).log1p::<V26_LOG1P>();
                    let ly2 = ly * ly;
                    add_sum16_f64!(acc.softpeak_l1_y_s6, ly2 * ly2 * ly2);
                }
            }
        }
    }

    // 4. L2 (4x4 block): ONE 6-lane SIMD Green-16 sort for Swd_L2 (Y, A, B) + 1x f32x16 for L2 features
    if plan.v26_l2_swd {
        let rg2_c = pb.rg2.1.1 as f64;
        let mut swd_v = [v_zero; 16];
        for i in 0..16usize {
            swd_v[i] = f32x8::from_array_t(
                token,
                [
                    ry2_l[i], dy2_l[i], ra2_l[i], da2_l[i], rb2_l[i], db2_l[i], 0.0, 0.0,
                ],
            );
        }
        sort16_x8!(swd_v);
        let mut s_cols = [[0.0f64; 6]; 16];
        let mut means = [0.0f64; 6];
        let mut wy2 = 0.0f64;
        for i in 0..16usize {
            let a = swd_v[i].to_array();
            for c in 0..6usize {
                let v = a[c] as f64;
                s_cols[i][c] = v;
                means[c] += v;
            }
            wy2 += (s_cols[i][0] - s_cols[i][1]).abs();
        }
        for m in &mut means {
            *m *= 1.0 / 16.0;
        }
        let (mut sy2, mut sa2, mut sb2) = (0.0f64, 0.0f64, 0.0f64);
        for row in &s_cols {
            sy2 += ((row[0] - means[0]) - (row[1] - means[1])).abs();
            sa2 += ((row[2] - means[2]) - (row[3] - means[3])).abs();
            sb2 += ((row[4] - means[4]) - (row[5] - means[5])).abs();
        }
        wy2 *= 1.0 / 16.0;
        sy2 *= 1.0 / 16.0;
        sa2 *= 1.0 / 16.0;
        sb2 *= 1.0 / 16.0;

        acc.swd_y_l2_w1_2 += wy2 * wy2;
        let sy2_2 = sy2 * sy2;
        acc.swd_y_l2_shp4 += sy2_2 * sy2_2;
        let msa2 = sa2 * rg2_c;
        let msa2_2 = msa2 * msa2;
        acc.swd_a_l2_shpm4 += msa2_2 * msa2_2;
        let msb2 = sb2 * rg2_c;
        let msb2_2 = msb2 * msb2;
        acc.swd_b_l2_shpm4 += msb2_2 * msb2_2;
    }

    if plan.v26_l2_sat_hue || plan.v26_l2_gain || plan.v26_l2_coref || plan.v26_l2_softpeak {
        let sym_g2_d = if plan.v26_l2_gain {
            let dg2 = tile_coact_gains_simd(&dy2_h, &dy2_v, &dy2_d, &dy2_l);
            (pb.rg2.1.0 as f64).min(dg2.1.0 as f64)
        } else {
            0.0
        };
        let v_1e6 = f32x16::splat_t(token, 1e-6);
        let v_030 = f32x16::splat_t(token, 0.30);
        let v_sym_g2_d = f32x16::splat_t(token, sym_g2_d as f32);
        let v_rg2_d = f32x16::splat_t(token, pb.rg2.1.0);
        let v_rg2_c = f32x16::splat_t(token, pb.rg2.1.1);
        let v_inv3 = f32x16::splat_t(token, 1.0 / 3.0);
        let v_inv008 = f32x16::splat_t(token, 1.0 / 0.08);
        let v_inv006 = f32x16::splat_t(token, 1.0 / 0.06);

        if plan.v26_l2_sat_hue || plan.v26_l2_softpeak {
            let ra = f32x16::load_t(token, &ra2_l);
            let rb = f32x16::load_t(token, &rb2_l);
            let da = f32x16::load_t(token, &da2_l);
            let db = f32x16::load_t(token, &db2_l);

            if plan.v26_l2_sat_hue {
                let sr = (ra * ra + rb * rb).sqrt();
                let sd = (da * da + db * db).sqrt();
                let sloss = (sr - sd).max(v16_zero) / (sr + v16_004);
                let w_sat = sr / (sr + v16_004);
                add_sum16_f64!(acc.ch_satloss_l2_s2, w_sat * sloss * sloss);

                let smin = sr.min(sd);
                let valid = smin.simd_gt(v_1e6);
                let sr_s = f32x16::blend(valid, sr, v16_one);
                let sd_s = f32x16::blend(valid, sd, v16_one);
                let dx = ra / sr_s - da / sd_s;
                let dy = rb / sr_s - db / sd_s;
                let eh = (v16_025 * (dx * dx + dy * dy)).min(v16_one);
                let w_h = smin / (smin + v16_004);
                add_sum16_f64!(acc.ch_hue_l2_s2, f32x16::blend(valid, w_h * eh, v16_zero));
            }

            if plan.v26_l2_softpeak {
                let ea = ra - da;
                let eb = rb - db;
                let e_c2 = v_rg2_c * (ea * ea + eb * eb).sqrt();
                let lc2 = (e_c2 * v_inv006).log1p::<V26_LOG1P>();
                let lc2_2 = lc2 * lc2;
                add_sum16_f64!(acc.softpeak_l2_c_s6, lc2_2 * lc2_2 * lc2_2);
            }
        }

        if plan.v26_l2_gain || plan.v26_l2_coref || plan.v26_l2_softpeak {
            let rh = f32x16::load_t(token, &ry2_h);
            let rv = f32x16::load_t(token, &ry2_v);
            let dh = f32x16::load_t(token, &dy2_h);
            let dv = f32x16::load_t(token, &dy2_v);
            let dgh = rh - dh;
            let dgv = rv - dv;

            if plan.v26_l2_coref {
                let eh_m = v_rg2_d * dgh;
                let ev_m = v_rg2_d * dgv;
                add_sum16_f64!(acc.coref_l2_h_s2, eh_m * eh_m);
                add_sum16_f64!(acc.coref_l2_v_s2, ev_m * ev_m);
            }

            if plan.v26_l2_gain || plan.v26_l2_softpeak {
                let rd = f32x16::load_t(token, &ry2_d);
                let dd = f32x16::load_t(token, &dy2_d);
                if plan.v26_l2_gain {
                    let cr = (rh * rh + rv * rv + rd * rd).sqrt();
                    let cd = (dh * dh + dv * dv + dd * dd).sqrt();
                    let g2 = ((cd - cr).max(v16_zero) / (cr + cd + v16_004))
                        * cd.min(v_030)
                        * v_sym_g2_d;
                    let g2_2 = g2 * g2;
                    add_sum16_f64!(acc.gain_l2_iso_s4, g2_2 * g2_2);
                }
                if plan.v26_l2_softpeak {
                    let e_y2 = v_rg2_d * (dgh.abs() + dgv.abs() + (rd - dd).abs()) * v_inv3;
                    let ly2 = (e_y2 * v_inv008).log1p::<V26_LOG1P>();
                    let ly2_2 = ly2 * ly2;
                    add_sum16_f64!(acc.softpeak_l2_y_s6, ly2_2 * ly2_2 * ly2_2);
                }
            }
        }
    }

    if let Some(planes) = planes_out {
        planes.ry1_l = pb.ry1_l;
        planes.ry1_h = ry1_h;
        planes.ry1_v = pb.ry1_h;
        planes.ry1_d = ry1_d;
        planes.dy1_l = *dy1_l;
        planes.dy1_h = dy1_h;
        planes.dy1_v = *dy1_v;
        planes.dy1_d = dy1_d;
        planes.ry2_l = ry2_l;
        planes.ry2_h = ry2_h;
        planes.ry2_v = ry2_v;
        planes.ry2_d = ry2_d;
        planes.dy2_l = dy2_l;
        planes.dy2_h = dy2_h;
        planes.dy2_v = dy2_v;
        planes.dy2_d = dy2_d;
    }
}

/// Evaluate all 21 coarse (`L2` Fsim gmPcw + `L3` + `L4` + `L5`) `CleanCore v2.6` features and
/// combine with the finalized 25 block-local features into `out[164..210]`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn write_v26_extra_into_out(
    blk: &V26BlockAcc,
    fsim_l2_gm_pcw: f32,
    ry3_l: &[f32],
    ry3_h: &[f32],
    ry3_v: &[f32],
    ry3_d: &[f32],
    dy3_l: &[f32],
    dy3_h: &[f32],
    dy3_v: &[f32],
    dy3_d: &[f32],
    ra3_l: &[f32],
    da3_l: &[f32],
    rb3_l: &[f32],
    db3_l: &[f32],
    w3: usize,
    h3: usize,
    ry4_l: &[f32],
    ry4_h: &[f32],
    ry4_v: &[f32],
    ry4_d: &[f32],
    dy4_l: &[f32],
    dy4_h: &[f32],
    dy4_v: &[f32],
    dy4_d: &[f32],
    ra4_l: &[f32],
    da4_l: &[f32],
    rb4_l: &[f32],
    db4_l: &[f32],
    w4: usize,
    h4: usize,
    out: &mut [f32; D_CLEAN_V26],
    plan: ModelExecPlan,
    pulse: Option<&dyn how_far::Pulse>,
) -> crate::c::error::ZensimCResult<()> {
    let nb = blk.n_blocks.max(1) as f64;
    let l2 = |s: f64, cnt: f64| (s.max(0.0) / cnt.max(1.0)).sqrt() as f32;
    let l4 = |s: f64, cnt: f64| (s.max(0.0) / cnt.max(1.0)).sqrt().sqrt() as f32;
    let l6 = |s: f64, cnt: f64| (s.max(0.0) / cnt.max(1.0)).powf(1.0 / 6.0) as f32;

    // --- 2. L3 coarse v2.6 features ---
    let n3 = (w3 * h3).max(1);
    let mut ss3_wm = 0.0f64;
    let mut ss3_wt = 0.0f64;
    let mut ss3_sm = 0.0f64;
    let mut ch_satloss_l3_s2 = 0.0f64;
    for i in 0..(w3 * h3) {
        let rh = ry3_h[i] as f64;
        let rv = ry3_v[i] as f64;
        let rd = ry3_d[i] as f64;
        let dh = dy3_h[i] as f64;
        let dv = dy3_v[i] as f64;
        let dd = dy3_d[i] as f64;
        let r2 = rh * rh + rv * rv + rd * rd;
        let d2 = dh * dh + dv * dv + dd * dd;
        let mr = r2.sqrt();
        let md = d2.sqrt();
        let em = ((mr - md) * (mr - md)) / (r2 + d2 + 0.001);
        let wt = mr.max(md) + 0.015;
        ss3_wm += wt * em;
        ss3_wt += wt;
        ss3_sm += em;

        let ra = ra3_l[i] as f64;
        let rb = rb3_l[i] as f64;
        let da = da3_l[i] as f64;
        let db = db3_l[i] as f64;
        let sr = (ra * ra + rb * rb).sqrt();
        let sd = (da * da + db * db).sqrt();
        let sloss = (sr - sd).max(0.0) / (sr + 0.04);
        let w_sat = sr / (sr + 0.04);
        ch_satloss_l3_s2 += w_sat * sloss * sloss;
    }

    let ntw3 = w3.div_ceil(4);
    let nth3 = h3.div_ceil(4);
    let n_tiles3 = (ntw3 * nth3).max(1) as f64;
    let n_pix3 = n_tiles3 * 16.0;
    let mut mad3_dsig2 = 0.0f64;
    let mut mad3_comb4 = 0.0f64;
    let mut swd3_w1_2 = 0.0f64;
    let mut swd3_shp4 = 0.0f64;
    let mut gain3_iso_s4 = 0.0f64;
    let mut coref3_h_s2 = 0.0f64;
    let mut coref3_v_s2 = 0.0f64;
    let mut scov3_h_l1 = 0.0f64;
    let mut scov3_v_l1 = 0.0f64;
    let mut softpeak3_y_s6 = 0.0f64;

    if w3 > 0 && h3 > 0 {
        for ty in 0..nth3 {
            let y0 = ty * 4;
            for tx in 0..ntw3 {
                let x0 = tx * 4;
                let rl = extract_4x4(ry3_l, w3, h3, x0, y0);
                let rh = extract_4x4(ry3_h, w3, h3, x0, y0);
                let rv = extract_4x4(ry3_v, w3, h3, x0, y0);
                let rd = extract_4x4(ry3_d, w3, h3, x0, y0);
                let dl = extract_4x4(dy3_l, w3, h3, x0, y0);
                let dh = extract_4x4(dy3_h, w3, h3, x0, y0);
                let dv = extract_4x4(dy3_v, w3, h3, x0, y0);
                let dd = extract_4x4(dy3_d, w3, h3, x0, y0);

                let rg = tile_coact_gains_simd(&rh, &rv, &rd, &rl);
                let dg = tile_coact_gains_simd(&dh, &dv, &dd, &dl);
                let rg_d = rg.1.0 as f64;
                let gd_max = rg.1.0.max(dg.1.0) as f64;
                let sym_gd = rg_d.min(dg.1.0 as f64);

                if plan.coarse_l3_v26_madlo {
                    let (ds3, cb3) = mad_lo_moments_16_scalar(&rl, &dl);
                    mad3_dsig2 += ds3 * ds3;
                    let cb3_2 = cb3 * cb3;
                    mad3_comb4 += cb3_2 * cb3_2;
                }

                if plan.coarse_l3_v26_swd {
                    let (w1_3, shp_3) = swd_16_w1_and_shape(&rl, &dl);
                    swd3_w1_2 += w1_3 * w1_3;
                    let shp3_2 = shp_3 * shp_3;
                    swd3_shp4 += shp3_2 * shp3_2;
                }

                let (ch, _) = tile_scov_16_simd(&rh, &dh, SCOV_LUMA_EPS);
                let (cv, _) = tile_scov_16_simd(&rv, &dv, SCOV_LUMA_EPS);
                scov3_h_l1 += ch as f64 * gd_max;
                scov3_v_l1 += cv as f64 * gd_max;

                for i in 0..16 {
                    let erh = rh[i] as f64;
                    let erv = rv[i] as f64;
                    let edh = dh[i] as f64;
                    let edv = dv[i] as f64;

                    let mh = rg_d * (erh - edh);
                    let mv = rg_d * (erv - edv);
                    coref3_h_s2 += mh * mh;
                    coref3_v_s2 += mv * mv;

                    if plan.coarse_l3_v26_gain || plan.coarse_l3_v26_softpeak {
                        let erd = rd[i] as f64;
                        let edd = dd[i] as f64;
                        if plan.coarse_l3_v26_gain {
                            let cr = (erh * erh + erv * erv + erd * erd).sqrt();
                            let cd = (edh * edh + edv * edv + edd * edd).sqrt();
                            let g3 =
                                ((cd - cr).max(0.0) / (cr + cd + 0.04)) * cd.min(0.30) * sym_gd;
                            let g3_2 = g3 * g3;
                            gain3_iso_s4 += g3_2 * g3_2;
                        }
                        if plan.coarse_l3_v26_softpeak {
                            let e_y3 = rg_d
                                * ((erh - edh).abs() + (erv - edv).abs() + (erd - edd).abs())
                                * (1.0 / 3.0);
                            softpeak3_y_s6 += pow6((e_y3 / 0.08).ln_1p());
                        }
                    }
                }
            }
        }
    }

    // --- 3. L4 coarse v2.6 features: Swd_Y_L4_w1L2 + Scov_L4_H/V_covL1 ---
    let ntw4 = w4.div_ceil(4);
    let nth4 = h4.div_ceil(4);
    let n_tiles4 = (ntw4 * nth4).max(1) as f64;
    let mut swd4_w1_2 = 0.0f64;
    let mut scov4_h_l1 = 0.0f64;
    let mut scov4_v_l1 = 0.0f64;
    if w4 > 0 && h4 > 0 {
        for ty in 0..nth4 {
            let y0 = ty * 4;
            for tx in 0..ntw4 {
                let x0 = tx * 4;
                let rl = extract_4x4(ry4_l, w4, h4, x0, y0);
                let rh = extract_4x4(ry4_h, w4, h4, x0, y0);
                let rv = extract_4x4(ry4_v, w4, h4, x0, y0);
                let rd = extract_4x4(ry4_d, w4, h4, x0, y0);
                let dl = extract_4x4(dy4_l, w4, h4, x0, y0);
                let dh = extract_4x4(dy4_h, w4, h4, x0, y0);
                let dv = extract_4x4(dy4_v, w4, h4, x0, y0);
                let dd = extract_4x4(dy4_d, w4, h4, x0, y0);

                let rg = tile_coact_gains_simd(&rh, &rv, &rd, &rl);
                let dg = tile_coact_gains_simd(&dh, &dv, &dd, &dl);
                let gd_max = rg.1.0.max(dg.1.0) as f64;

                if plan.coarse_l4_v26_swd {
                    let (w1_4, _) = swd_16_w1_and_shape(&rl, &dl);
                    swd4_w1_2 += w1_4 * w1_4;
                }
                let (ch, _) = tile_scov_16_simd(&rh, &dh, SCOV_LUMA_EPS);
                let (cv, _) = tile_scov_16_simd(&rv, &dv, SCOV_LUMA_EPS);
                scov4_h_l1 += ch as f64 * gd_max;
                scov4_v_l1 += cv as f64 * gd_max;
            }
        }
    }

    // --- 4. L5 (32x32) macro-scale: CoSym_L5_r2_H/V_L4 + Ch_L5_CoRef_aL2/bL2 ---
    let mut cosym5_h_s4 = 0.0f64;
    let mut cosym5_v_s4 = 0.0f64;
    let mut ch5_a_s2 = 0.0f64;
    let mut ch5_b_s2 = 0.0f64;
    let mut n_pix5 = 1.0f64;
    if plan.coarse_l5 && w4 >= 2 && h4 >= 2 {
        crate::c::error::check_pulse(pulse)?;
        let (w5, h5, ry5_l, ry5_h, ry5_v, ry5_d) = haar2d_plane(ry4_l, w4, h4, pulse)?;
        let (_, _, dy5_l, dy5_h, dy5_v, dy5_d) = haar2d_plane(dy4_l, w4, h4, pulse)?;
        let (_, _, ra5_l) = haar2d_plane_ll_only(ra4_l, w4, h4, pulse)?;
        let (_, _, da5_l) = haar2d_plane_ll_only(da4_l, w4, h4, pulse)?;
        let (_, _, rb5_l) = haar2d_plane_ll_only(rb4_l, w4, h4, pulse)?;
        let (_, _, db5_l) = haar2d_plane_ll_only(db4_l, w4, h4, pulse)?;
        if w5 > 0 && h5 > 0 {
            let ntw5 = w5.div_ceil(4);
            let nth5 = h5.div_ceil(4);
            n_pix5 = (ntw5 * nth5 * 16).max(1) as f64;
            for ty in 0..nth5 {
                let y0 = ty * 4;
                for tx in 0..ntw5 {
                    let x0 = tx * 4;
                    let rl = extract_4x4(&ry5_l, w5, h5, x0, y0);
                    let rh = extract_4x4(&ry5_h, w5, h5, x0, y0);
                    let rv = extract_4x4(&ry5_v, w5, h5, x0, y0);
                    let rd = extract_4x4(&ry5_d, w5, h5, x0, y0);
                    let dl = extract_4x4(&dy5_l, w5, h5, x0, y0);
                    let dh = extract_4x4(&dy5_h, w5, h5, x0, y0);
                    let dv = extract_4x4(&dy5_v, w5, h5, x0, y0);
                    let dd = extract_4x4(&dy5_d, w5, h5, x0, y0);
                    let ra = extract_4x4(&ra5_l, w5, h5, x0, y0);
                    let da = extract_4x4(&da5_l, w5, h5, x0, y0);
                    let rb = extract_4x4(&rb5_l, w5, h5, x0, y0);
                    let db = extract_4x4(&db5_l, w5, h5, x0, y0);

                    let rg = tile_coact_gains_simd(&rh, &rv, &rd, &rl);
                    let dg = tile_coact_gains_simd(&dh, &dv, &dd, &dl);
                    let gd_sym = rg.1.0.max(dg.1.0) as f64;
                    let gch = rg.1.1 as f64;

                    for i in 0..16 {
                        let eh = gd_sym * (rh[i] - dh[i]) as f64;
                        let ev = gd_sym * (rv[i] - dv[i]) as f64;
                        let eh2 = eh * eh;
                        let ev2 = ev * ev;
                        cosym5_h_s4 += eh2 * eh2;
                        cosym5_v_s4 += ev2 * ev2;
                        let ea = gch * (ra[i] - da[i]) as f64;
                        let eb = gch * (rb[i] - db[i]) as f64;
                        ch5_a_s2 += ea * ea;
                        ch5_b_s2 += eb * eb;
                    }
                }
            }
        }
    }

    // --- Write all 46 features into out[164..210] ---
    // G1 (164..172)
    out[164] = if blk.ss_l0_wt > 1e-12 {
        (blk.ss_l0_wm / blk.ss_l0_wt).max(0.0) as f32
    } else {
        0.0
    };
    out[165] = if blk.ss_l0_wt > 1e-12 {
        (blk.ss_l0_wd / blk.ss_l0_wt).max(0.0) as f32
    } else {
        0.0
    };
    out[166] = if ss3_wt > 1e-12 {
        (ss3_wm / ss3_wt).max(0.0) as f32
    } else {
        0.0
    };
    out[167] = (ss3_sm / (n3 as f64)).max(0.0) as f32;
    out[168] = l2(blk.ch_satloss_l1_s2, nb * 64.0);
    out[169] = l2(blk.ch_satloss_l2_s2, nb * 16.0);
    out[170] = l2(ch_satloss_l3_s2, n3 as f64);
    out[171] = l2(blk.ch_hue_l2_s2, nb * 16.0);

    // G2 (172..186)
    out[172] = l2(blk.mad_l0_dsig2, nb * 16.0);
    out[173] = l4(blk.mad_l0_comb4, nb * 16.0);
    out[174] = l2(mad3_dsig2, n_tiles3);
    out[175] = l4(mad3_comb4, n_tiles3);
    out[176] = l2(blk.swd_y_l2_w1_2, nb);
    out[177] = l4(blk.swd_y_l2_shp4, nb);
    out[178] = l2(swd3_w1_2, n_tiles3);
    out[179] = l4(swd3_shp4, n_tiles3);
    out[180] = l2(swd4_w1_2, n_tiles4);
    out[181] = l4(blk.swd_a_l2_shpm4, nb);
    out[182] = l4(blk.swd_b_l2_shpm4, nb);
    out[183] = fsim_l2_gm_pcw;
    out[184] = if blk.fsim_l1_den > 1e-12 {
        (blk.fsim_l1_gm_num / blk.fsim_l1_den).max(0.0) as f32
    } else {
        0.0
    };
    out[185] = if blk.fsim_l1_den > 1e-12 {
        (blk.fsim_l1_dir_num / blk.fsim_l1_den).max(0.0) as f32
    } else {
        0.0
    };

    // G3 (186..194)
    out[186] = l2(blk.gain_l0_d_s2, nb * 196.0);
    out[187] = l2(blk.gain_l0_hv_s2, nb * 64.0);
    out[188] = l2(blk.gain_l1_d_s2, nb * 64.0);
    out[189] = l2(blk.gain_l1_hv_s2, nb * 64.0);
    out[190] = l4(blk.gain_l2_iso_s4, nb * 16.0);
    out[191] = l4(gain3_iso_s4, n_pix3);
    out[192] = if blk.act_l0_c_den > 1e-12 {
        (blk.act_l0_c_num.max(0.0) / blk.act_l0_c_den).sqrt() as f32
    } else {
        0.0
    };
    out[193] = if blk.act_l1_c_den > 1e-12 {
        (blk.act_l1_c_num.max(0.0) / blk.act_l1_c_den).sqrt() as f32
    } else {
        0.0
    };

    // G4 (194..210)
    out[194] = l2(blk.coref_l2_h_s2, nb * 16.0);
    out[195] = l2(blk.coref_l2_v_s2, nb * 16.0);
    out[196] = l2(coref3_h_s2, n_pix3);
    out[197] = l2(coref3_v_s2, n_pix3);
    out[198] = (scov3_h_l1.max(0.0) / n_tiles3) as f32;
    out[199] = (scov3_v_l1.max(0.0) / n_tiles3) as f32;
    out[200] = (scov4_h_l1.max(0.0) / n_tiles4) as f32;
    out[201] = (scov4_v_l1.max(0.0) / n_tiles4) as f32;
    out[202] = l4(cosym5_h_s4, n_pix5);
    out[203] = l4(cosym5_v_s4, n_pix5);
    out[204] = l2(ch5_a_s2, n_pix5);
    out[205] = l2(ch5_b_s2, n_pix5);
    out[206] = l6(blk.softpeak_l1_y_s6, nb * 64.0);
    out[207] = l6(blk.softpeak_l2_y_s6, nb * 16.0);
    out[208] = l6(softpeak3_y_s6, n_pix3);
    out[209] = l6(blk.softpeak_l2_c_s6, nb * 16.0);
    Ok(())
}

#[cfg(test)]
#[path = "v26_tests.rs"]
mod v26_tests;
