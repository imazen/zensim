//! Clean, simple, coordinate-wise monotone scoring models (`riqa.clean_core_model.v3` and
//! `riqa.clean_core_ensemble.v3`) for `CleanCore` (`D = 234`, full-frame and strict zero-halo
//! `16×16` `Patch16` subsets).
//!
//! Guarantees enforced on construction / JSON load:
//! - Exact zero-distortion identity: `score(0) == 0.0` identically.
//! - Coordinate-wise non-decreasing monotonicity (`w >= 0`, monotone transform, monotone 1D link).
//! - Unbounded linear tail (`ZERO` flat upper clamping on OOD / HDR inputs).
//! - Zero `zenanalyze` dependency.

use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;
use core::fmt;

use crate::c::bin4_l2::CleanCoreL2Kernel;
use crate::c::color_space::CleanCoreColorSpace;
#[cfg(feature = "training")]
use crate::c::error::ZensimCError;
use crate::c::error::ZensimCResult;
use crate::c::features::D_CLEAN;
use crate::c::v26::{D_CLEAN_V26, D_REF_CTX};

/// Rust feature-extractor engine version identifier (bumps only when Rust feature math changes).
pub const ENGINE_VERSION: &str = "2.8.0";

/// Bitmask of executed `ZensimC` (`D = 234`) feature groups used for both const-generic sparse
/// dispatch and deterministic middle subset identifiers when not all 234 features execute.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(transparent)]
pub struct ZensimCFeatureMask(u16);

impl ZensimCFeatureMask {
    /// Zero-halo `16×16` base prefix (`0..66`, `120..124`).
    pub const BASE_LOCAL: u16 = 1 << 0;
    /// Zero-halo `v2.5` extras (`126..154`, `162..164`).
    pub const V25_EXTRA: u16 = 1 << 1;
    /// Zero-halo block-local `v2.6` extras (`164..210`).
    pub const V26_BLOCK: u16 = 1 << 2;
    /// Zero-halo `MadHi L0` (`210..214`).
    pub const MAD_HI_L0: u16 = 1 << 3;
    /// Zero-halo `MadHi L1` (`214..218`).
    pub const MAD_HI_L1: u16 = 1 << 4;
    /// Zero-halo `MadHi L2` (`218..222`).
    pub const MAD_HI_L2: u16 = 1 << 5;
    /// Zero-halo `MadLo L1` (`226..230`).
    pub const MAD_LO_L1: u16 = 1 << 6;
    /// Zero-halo `MadLo L2` (`230..234`).
    pub const MAD_LO_L2: u16 = 1 << 7;
    /// Full-frame coarse `L2/L3/L4` pyramid + haloed `MadAcc`.
    pub const COARSE_FULL: u16 = 1 << 8;

    /// Full execution of all 234 features (no sparse subsetting).
    pub const FULL_234: Self = Self(0x01ff);

    /// Construct from raw execution bits (masked to valid bits `0..=8`, with `BASE_LOCAL` set).
    #[must_use]
    pub const fn from_bits(bits: u16) -> Self {
        Self((bits & 0x01ff) | Self::BASE_LOCAL)
    }

    /// Raw bit representation.
    #[must_use]
    pub const fn bits(self) -> u16 {
        self.0
    }

    /// `true` iff all 234 features execute (full pipeline).
    #[must_use]
    pub const fn is_full(self) -> bool {
        (self.0 & Self::FULL_234.0) == Self::FULL_234.0
    }

    /// `true` iff a sparse/subset feature path is executed (`!self.is_full()`).
    #[must_use]
    pub const fn is_sparse(self) -> bool {
        !self.is_full()
    }

    /// `true` iff no coarse/haloed features execute (strict zero-halo `16×16` `Patch16` mode).
    #[must_use]
    pub const fn is_zero_halo(self) -> bool {
        (self.0 & Self::COARSE_FULL) == 0
    }

    /// `true` iff zero-halo `v2.5` extra columns (`126..154`, `162..164`) are executed.
    #[must_use]
    pub const fn uses_v25_extra(self) -> bool {
        (self.0 & Self::V25_EXTRA) != 0
    }

    /// `true` iff zero-halo `v2.6` block columns (`164..210`) are executed.
    #[must_use]
    pub const fn uses_v26_block(self) -> bool {
        (self.0 & Self::V26_BLOCK) != 0
    }

    /// 5-bit zero-halo MAD band mask (`bits 0..=4` = `HiL0`, `HiL1`, `HiL2`, `LoL1`, `LoL2`).
    #[must_use]
    pub const fn mad_zh_mask(self) -> u8 {
        ((self.0 >> 3) & 0x1f) as u8
    }

    /// Canonical middle identifier for sparse/subset models; returns `None` when all 234
    /// features are active (`self.is_full()`).
    ///
    /// Identifies the feature groups read by the model (and executed in const-generic sparse
    /// warm / `PatchSession` evaluation; cold one-shot `evaluate()` runs the full extractor and
    /// produces bit-identical scores).
    #[must_use]
    pub fn subset_id(self) -> Option<String> {
        if self.is_full() {
            return None;
        }
        let mut s = if self.is_zero_halo() {
            String::from("p16")
        } else {
            String::from("coarse")
        };
        if self.uses_v25_extra() {
            s.push_str("+v25x");
        }
        if self.uses_v26_block() {
            s.push_str("+v26b");
        }
        let mad = self.mad_zh_mask();
        if mad != 0 {
            s.push_str(&format!("+mad{mad:02x}"));
        }
        Some(s)
    }
}

/// Combined version identifier separating the Rust feature-extractor code version, an optional
/// middle subset/sparse-mode ID (present only when the model uses a sparse subset of the 234
/// features), and the JSON/model head identifier.
///
/// Formats as:
/// - Full 234-feature model: `e{engine_version}/{model_head_id}`
/// - Sparse/subset model: `e{engine_version}/{subset_id}/{model_head_id}`
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ZensimCVersionId {
    engine_version: &'static str,
    feature_mask: ZensimCFeatureMask,
    subset_id: Option<String>,
    model_head_id: String,
}

impl ZensimCVersionId {
    /// Rust feature-extractor engine version (e.g. `"2.8.0"`).
    #[must_use]
    pub const fn engine_version(&self) -> &'static str {
        self.engine_version
    }

    /// Executed feature bitmask.
    #[must_use]
    pub const fn feature_mask(&self) -> ZensimCFeatureMask {
        self.feature_mask
    }

    /// Optional middle subset/sparse-mode identifier (`None` when all 234 features execute).
    #[must_use]
    pub fn subset_id(&self) -> Option<&str> {
        self.subset_id.as_deref()
    }

    /// JSON/model head identifier (`{name}[@{model_version}]#{fp16}`).
    #[must_use]
    pub fn model_head_id(&self) -> &str {
        &self.model_head_id
    }

    /// Canonical combined version string.
    #[must_use]
    pub fn canonical(&self) -> String {
        self.to_string()
    }
}

impl fmt::Display for ZensimCVersionId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.subset_id {
            Some(sub) => write!(f, "e{}/{}/{}", self.engine_version, sub, self.model_head_id),
            None => write!(f, "e{}/{}", self.engine_version, self.model_head_id),
        }
    }
}

/// Output scale semantics of a [`ZensimCModel`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ZensimCScaleKind {
    /// Calibrated perceptual JND scale (`0.0` = identical, lower is better).
    Jnd,
    /// Ranking-only / link-decoupled distortion scale (`0.0` = identical, lower is better).
    ZeroAic,
}

/// Unbounded monotone per-feature transform `T(0) == 0` (zero flat clamping).
#[derive(Clone, Debug)]
pub(crate) enum CleanCoreTransform {
    /// `t_j = ln(1 + x_j / p99_j) * (p99_j / p90_j)`.
    T1WeberP99 {
        inv_p99: Vec<f64>,
        ratio_p99_p90: Vec<f64>,
        inv_p90: Vec<f64>,
    },
}

impl CleanCoreTransform {
    #[inline]
    fn apply(&self, j: usize, x: f64) -> f64 {
        if x <= 0.0 {
            return 0.0;
        }
        match self {
            Self::T1WeberP99 {
                inv_p99,
                ratio_p99_p90,
                ..
            } => (x * inv_p99[j]).ln_1p() * ratio_p99_p90[j],
        }
    }

    /// Small-signal sensitivity `dT_j/dx_j` near `x = 0` (used for spatial map attribution).
    #[inline]
    pub(crate) fn small_signal_scale(&self, j: usize) -> f64 {
        match self {
            Self::T1WeberP99 { inv_p90, .. } => inv_p90[j],
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) enum CleanCoreLink {
    Identity {
        scale: f64,
    },
    /// 1D monotone PWL integral from `0` with unbounded positive tail slope `slopes[knots.len()] > 0`.
    Pwl1D {
        knots: Vec<f64>,
        slopes: Vec<f64>,
    },
    /// `L(u) = 0.5 * h * (ln(1 + t) + t / (1 + t))`, `t = min((scale / h) * u^p, 1e12)`.
    C3PowLogRat {
        scale: f64,
        h: f64,
        p: f64,
    },
}

impl CleanCoreLink {
    #[inline]
    fn apply(&self, u: f64) -> f64 {
        if !u.is_finite() {
            return f64::NAN;
        }
        if u <= 0.0 {
            return 0.0;
        }
        let y = match self {
            Self::Identity { scale } => scale * u,
            Self::Pwl1D { knots, slopes } => {
                let mut acc = 0.0f64;
                let mut prev = 0.0f64;
                for (i, &k) in knots.iter().enumerate() {
                    if u <= prev {
                        break;
                    }
                    let seg = (u - prev).min(k - prev);
                    acc += seg * slopes[i];
                    prev = k;
                }
                if u > prev {
                    acc += (u - prev) * slopes[knots.len()];
                }
                acc
            }
            Self::C3PowLogRat { scale, h, p } => {
                let raw_t = (scale / h) * u.powf(*p);
                if raw_t.is_nan() {
                    return f64::NAN;
                }
                let t = raw_t.min(1e12);
                0.5 * h * (t.ln_1p() + t / (1.0 + t))
            }
        };
        if !y.is_finite() {
            f64::NAN
        } else if y > 0.0 {
            y
        } else {
            0.0
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) struct CleanCoreV3Extra {
    pub(crate) n_heads: usize,
    /// Shared Weber-scale shaping knots (strictly increasing, `> 0`, e.g. `[0.25, 0.70, 1.35]`).
    pub(crate) sh_knots: Vec<f64>,
    /// Per-feature monotone shaping slopes (`D` entries; empty `Vec` = identity, else len `K+1`, all `>= 0`).
    pub(crate) sh_slopes: Vec<Vec<f64>>,
    /// Per-head non-negative weights (`n_heads × D`).
    pub(crate) w: Vec<Vec<f64>>,
    /// LSE temperature `tau > 0` (used when `n_heads > 1`).
    pub(crate) tau: f64,
}

#[derive(Clone, Debug)]
pub(crate) struct CleanCoreHead {
    pub(crate) name: String,
    pub(crate) member_version: Option<String>,
    pub(crate) scale_kind: ZensimCScaleKind,
    pub(crate) transform: CleanCoreTransform,
    pub(crate) w_photo: Vec<f64>,
    pub(crate) alpha_f1: f64,
    pub(crate) link: CleanCoreLink,
    pub(crate) v3: CleanCoreV3Extra,
}

impl CleanCoreHead {
    fn score_slice_with_ctx(
        &self,
        x: &[f32],
        f1: Option<f64>,
        ref_ctx: Option<&[f64; D_REF_CTX]>,
    ) -> f64 {
        let f1_eff = f1.or_else(|| ref_ctx.map(|c| c[0]));
        if let Some(f1v) = f1_eff
            && !f1v.is_finite()
        {
            return f64::NAN;
        }
        let v3 = &self.v3;
        let h_cnt = v3.n_heads;
        let has_sh = !v3.sh_knots.is_empty();

        let mut hs = [0.0f64; 8];
        for j in 0..D_CLEAN_V26 {
            let raw_xj = x[j] as f64;
            if !raw_xj.is_finite() {
                return f64::NAN;
            }
            let xj = raw_xj.max(0.0);
            if xj == 0.0 {
                continue;
            }
            let mut any_w = false;
            for h in 0..h_cnt {
                if v3.w[h][j] > 0.0 {
                    any_w = true;
                    break;
                }
            }
            if !any_w {
                continue;
            }
            let tj = self.transform.apply(j, xj);
            if !tj.is_finite() {
                return f64::NAN;
            }
            if tj <= 0.0 {
                continue;
            }
            let xs = if has_sh && !v3.sh_slopes[j].is_empty() {
                let sl = &v3.sh_slopes[j];
                let mut acc = 0.0f64;
                let mut prev = 0.0f64;
                for (ki, &kn) in v3.sh_knots.iter().enumerate() {
                    if tj <= prev {
                        break;
                    }
                    acc += (tj - prev).min(kn - prev) * sl[ki];
                    prev = kn;
                }
                if tj > prev {
                    acc += (tj - prev) * sl[v3.sh_knots.len()];
                }
                acc
            } else {
                tj
            };
            if !xs.is_finite() {
                return f64::NAN;
            }
            if xs <= 0.0 {
                continue;
            }
            for h in 0..h_cnt {
                let w = v3.w[h][j];
                if w > 0.0 {
                    hs[h] += w * xs;
                }
            }
        }
        if (0..h_cnt).any(|h| !hs[h].is_finite()) {
            return f64::NAN;
        }

        let u = if h_cnt == 1 {
            hs[0].max(0.0)
        } else {
            let any_pos = (0..h_cnt).any(|h| hs[h] > 0.0);
            if !any_pos {
                return 0.0;
            }
            let inv_tau = 1.0 / v3.tau;
            let mut m = f64::NEG_INFINITY;
            for h in 0..h_cnt {
                let v = hs[h] * inv_tau;
                if v > m {
                    m = v;
                }
            }
            if !m.is_finite() {
                return f64::NAN;
            }
            let mut acc = 0.0f64;
            for h in 0..h_cnt {
                acc += (hs[h] * inv_tau - m).exp();
            }
            (v3.tau * (m + acc.max(1e-300).ln() - (h_cnt as f64).ln())).max(0.0)
        };
        if !u.is_finite() {
            return f64::NAN;
        }
        if u <= 0.0 {
            return 0.0;
        }
        let r = if self.alpha_f1 > 0.0
            && let Some(f1v) = f1_eff
        {
            (u * (1.0 + self.alpha_f1 * f1v.clamp(-0.5, 10.0)).max(0.0)).max(0.0)
        } else {
            u
        };
        if !r.is_finite() {
            f64::NAN
        } else if r <= 0.0 {
            0.0
        } else {
            self.link.apply(r)
        }
    }

    fn add_effective_weights(&self, member_w: f64, out: &mut [f64; D_CLEAN]) {
        for (j, slot) in out.iter_mut().enumerate() {
            let wj = self.w_photo[j];
            let s = self.transform.small_signal_scale(j);
            *slot += member_w * (wj * s).max(0.0);
        }
    }

    fn hash_into(&self, h: &mut u64) {
        const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;
        fn mix_u64(h: &mut u64, v: u64) {
            *h ^= v;
            *h = h.wrapping_mul(FNV_PRIME);
        }
        fn mix_f64(h: &mut u64, v: f64) {
            mix_u64(h, v.to_bits());
        }
        mix_u64(h, D_CLEAN_V26 as u64);
        mix_u64(
            h,
            matches!(self.scale_kind, ZensimCScaleKind::ZeroAic) as u64,
        );
        mix_f64(h, 0.0);
        mix_f64(h, self.alpha_f1);
        match &self.transform {
            CleanCoreTransform::T1WeberP99 {
                inv_p99,
                ratio_p99_p90,
                inv_p90,
            } => {
                mix_u64(h, 0x7402);
                for &v in inv_p99 {
                    mix_f64(h, v);
                }
                for &v in ratio_p99_p90 {
                    mix_f64(h, v);
                }
                for &v in inv_p90 {
                    mix_f64(h, v);
                }
            }
        }
        for &w in &self.w_photo {
            mix_f64(h, w);
        }
        match &self.link {
            CleanCoreLink::Identity { scale } => {
                mix_u64(h, 1);
                mix_f64(h, *scale);
            }
            CleanCoreLink::Pwl1D { knots, slopes } => {
                mix_u64(h, 3);
                for &k in knots {
                    mix_f64(h, k);
                }
                for &s in slopes {
                    mix_f64(h, s);
                }
            }
            CleanCoreLink::C3PowLogRat { scale, h: hh, p } => {
                mix_u64(h, 5);
                mix_f64(h, *scale);
                mix_f64(h, *hh);
                mix_f64(h, *p);
            }
        }
        let v3 = &self.v3;
        mix_u64(h, 0x7633_0002);
        mix_u64(h, v3.n_heads as u64);
        mix_f64(h, v3.tau);
        for &k in &v3.sh_knots {
            mix_f64(h, k);
        }
        for row in &v3.sh_slopes {
            mix_u64(h, row.len() as u64);
            for &sv in row {
                mix_f64(h, sv);
            }
        }
        for row in &v3.w {
            for &w in row {
                mix_f64(h, w);
            }
        }
        if let Some(ref mv) = self.member_version {
            mix_u64(h, 0x6d76_0001);
            mix_u64(h, mv.len() as u64);
            for &b in mv.as_bytes() {
                mix_u64(h, u64::from(b));
            }
        }
    }
}

/// Fine-grained internal execution plan derived from non-zero weights in a [`ZensimCModel`].
///
/// Every flag gates an independent, self-contained feature subgroup whose columns have zero
/// weight in the model, yielding 0-ULP bit-exact scores while skipping dead feature math.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ModelExecPlan {
    // 16×16 base block (`eval_block16_prepared_impl`)
    pub(crate) base_l0_ych: bool,
    pub(crate) swd_l0: bool,
    pub(crate) base_l1_ych: bool,
    pub(crate) ss_l1: bool,
    pub(crate) coref_l1: bool,
    pub(crate) scov_l1_l: bool,
    pub(crate) scov_l1_hv: bool,
    pub(crate) scov_l1_d: bool,
    pub(crate) corr_env_l1: bool,
    pub(crate) ch_l1_cr4: bool,
    pub(crate) mad_l1_base: bool,
    pub(crate) asym_l1_base: bool,
    pub(crate) asym_l1_v25: bool,
    pub(crate) act_l1: bool,
    pub(crate) swd_l1: bool,
    pub(crate) base_l2_y: bool,
    pub(crate) ss_l2: bool,
    pub(crate) coref_l2: bool,
    pub(crate) scov_l2: bool,
    pub(crate) corr_env_l2: bool,
    pub(crate) ch_l2_cr: bool,
    pub(crate) mad_l2_base: bool,
    pub(crate) asym_l2_base: bool,
    pub(crate) asym_l2_v25: bool,
    pub(crate) act_l2: bool,
    pub(crate) flat_l2: bool,
    pub(crate) v25_l3_l4: bool,
    pub(crate) p8_tex: bool,
    // 16×16 v2.6 block extras (`eval_block16_v26_extra_impl`)
    pub(crate) v26_block: bool,
    pub(crate) v26_l0_grad: bool,
    pub(crate) v26_l0_lap: bool,
    pub(crate) v26_l0_madlo: bool,
    pub(crate) v26_l1_sat: bool,
    pub(crate) v26_l1_gain_act: bool,
    pub(crate) v26_l1_fsim: bool,
    pub(crate) v26_l1_softpeak: bool,
    pub(crate) v26_l2_swd: bool,
    pub(crate) v26_l2_sat_hue: bool,
    pub(crate) v26_l2_gain: bool,
    pub(crate) v26_l2_coref: bool,
    pub(crate) v26_l2_softpeak: bool,
    // MAD bands: bit 0..3 = MadHi L0..L3, bit 4..5 = MadLo L1..L2
    pub(crate) mad_mask: u8,
    // Coarse v2.6 flags
    pub(crate) coarse_l3_v26_madlo: bool,
    pub(crate) coarse_l3_v26_swd: bool,
    pub(crate) coarse_l3_v26_gain: bool,
    pub(crate) coarse_l3_v26_softpeak: bool,
    pub(crate) coarse_l4_v26_swd: bool,
    pub(crate) coarse_l5: bool,
    // Context
    pub(crate) need_ref_ctx: bool,
    pub(crate) need_ref_ctx_extras: bool,
}

impl ModelExecPlan {
    pub(crate) const FULL: Self = Self {
        base_l0_ych: true,
        swd_l0: true,
        base_l1_ych: true,
        ss_l1: true,
        coref_l1: true,
        scov_l1_l: true,
        scov_l1_hv: true,
        scov_l1_d: true,
        corr_env_l1: true,
        ch_l1_cr4: true,
        mad_l1_base: true,
        asym_l1_base: true,
        asym_l1_v25: true,
        act_l1: true,
        swd_l1: true,
        base_l2_y: true,
        ss_l2: true,
        coref_l2: true,
        scov_l2: true,
        corr_env_l2: true,
        ch_l2_cr: true,
        mad_l2_base: true,
        asym_l2_base: true,
        asym_l2_v25: true,
        act_l2: true,
        flat_l2: true,
        v25_l3_l4: true,
        p8_tex: true,
        v26_block: true,
        v26_l0_grad: true,
        v26_l0_lap: true,
        v26_l0_madlo: true,
        v26_l1_sat: true,
        v26_l1_gain_act: true,
        v26_l1_fsim: true,
        v26_l1_softpeak: true,
        v26_l2_swd: true,
        v26_l2_sat_hue: true,
        v26_l2_gain: true,
        v26_l2_coref: true,
        v26_l2_softpeak: true,
        mad_mask: 0x3f,
        coarse_l3_v26_madlo: true,
        coarse_l3_v26_swd: true,
        coarse_l3_v26_gain: true,
        coarse_l3_v26_softpeak: true,
        coarse_l4_v26_swd: true,
        coarse_l5: true,
        need_ref_ctx: true,
        need_ref_ctx_extras: true,
    };

    #[inline]
    pub(crate) const fn with_v25_disabled(mut self) -> Self {
        self.asym_l1_v25 = false;
        self.act_l1 = false;
        self.asym_l2_v25 = false;
        self.act_l2 = false;
        self.flat_l2 = false;
        self.v25_l3_l4 = false;
        self.p8_tex = false;
        self
    }

    #[inline]
    pub(crate) const fn with_map_requirements(mut self) -> Self {
        self.scov_l1_l = true;
        self.scov_l1_hv = true;
        self.scov_l1_d = true;
        self.scov_l2 = true;
        self
    }

    /// True iff `MadHi L1/L2` or `MadLo L1/L2` need `Block16MadPlanes`.
    #[inline]
    pub(crate) const fn mad_needs_l1_l2_planes(self) -> bool {
        (self.mad_mask & 0b11_0110) != 0
    }

    fn from_active<F: Fn(usize) -> bool>(col_active: F, need_ref_ctx: bool) -> Self {
        let any_of = |cols: &[usize]| cols.iter().copied().any(&col_active);
        let any_range = |mut r: core::ops::Range<usize>| r.any(&col_active);

        let v26_l0_grad = any_of(&[164, 165, 187, 192]);
        let v26_l0_lap = col_active(186);
        let v26_l0_madlo = any_of(&[172, 173]);
        let v26_l1_sat = col_active(168);
        let v26_l1_gain_act = any_of(&[188, 189, 193]);
        let v26_l1_fsim = any_of(&[184, 185]);
        let v26_l1_softpeak = col_active(206);
        let v26_l2_swd = any_of(&[176, 177, 181, 182]);
        let v26_l2_sat_hue = any_of(&[169, 171]);
        let v26_l2_gain = col_active(190);
        let v26_l2_coref = any_of(&[194, 195]);
        let v26_l2_softpeak = any_of(&[207, 209]);
        let v26_block = v26_l0_grad
            || v26_l0_lap
            || v26_l0_madlo
            || v26_l1_sat
            || v26_l1_gain_act
            || v26_l1_fsim
            || v26_l1_softpeak
            || v26_l2_swd
            || v26_l2_sat_hue
            || v26_l2_gain
            || v26_l2_coref
            || v26_l2_softpeak;

        let mut mad_mask = 0u8;
        if any_range(210..214) {
            mad_mask |= 1 << 0;
        }
        if any_range(214..218) {
            mad_mask |= 1 << 1;
        }
        if any_range(218..222) {
            mad_mask |= 1 << 2;
        }
        if any_range(222..226) {
            mad_mask |= 1 << 3;
        }
        if any_range(226..230) {
            mad_mask |= 1 << 4;
        }
        if any_range(230..234) {
            mad_mask |= 1 << 5;
        }

        Self {
            base_l0_ych: any_of(&[0, 1, 49, 50]),
            swd_l0: col_active(59),
            base_l1_ych: any_of(&[2, 51, 52]),
            ss_l1: any_of(&[43, 44]),
            coref_l1: any_range(7..15),
            scov_l1_l: any_range(23..26),
            scov_l1_hv: any_range(26..30),
            scov_l1_d: any_of(&[30, 31]),
            corr_env_l1: any_of(&[39, 41]),
            ch_l1_cr4: col_active(53),
            mad_l1_base: any_of(&[63, 64]),
            asym_l1_base: any_of(&[120, 121]),
            asym_l1_v25: any_range(144..149),
            act_l1: any_of(&[126, 127]),
            swd_l1: any_range(60..63),
            base_l2_y: col_active(3),
            ss_l2: any_of(&[45, 46]),
            coref_l2: any_range(15..23),
            scov_l2: any_range(32..39),
            corr_env_l2: any_of(&[40, 42]),
            ch_l2_cr: any_of(&[54, 55]),
            mad_l2_base: col_active(65),
            asym_l2_base: any_of(&[122, 123]),
            asym_l2_v25: any_range(149..152),
            act_l2: any_range(128..131),
            flat_l2: any_range(137..140),
            v25_l3_l4: any_range(131..137) || any_range(140..144) || any_of(&[152, 153, 163]),
            p8_tex: col_active(162),
            v26_block,
            v26_l0_grad,
            v26_l0_lap,
            v26_l0_madlo,
            v26_l1_sat,
            v26_l1_gain_act,
            v26_l1_fsim,
            v26_l1_softpeak,
            v26_l2_swd,
            v26_l2_sat_hue,
            v26_l2_gain,
            v26_l2_coref,
            v26_l2_softpeak,
            mad_mask,
            coarse_l3_v26_madlo: any_of(&[174, 175]),
            coarse_l3_v26_swd: any_of(&[178, 179]),
            coarse_l3_v26_gain: col_active(191),
            coarse_l3_v26_softpeak: col_active(208),
            coarse_l4_v26_swd: col_active(180),
            coarse_l5: any_range(202..206),
            need_ref_ctx,
            need_ref_ctx_extras: false,
        }
    }
}

/// Loaded `ZensimC` (`D = 234`, full-frame or strict zero-halo `16×16` RDO subset)
/// perceptual scoring model (single head or `EnsK` convex ensemble of heads).
#[derive(Clone, Debug)]
pub struct ZensimCModel {
    name: String,
    model_version: Option<String>,
    scale_kind: ZensimCScaleKind,
    color_space: CleanCoreColorSpace,
    l2_kernel: CleanCoreL2Kernel,
    feature_mask: ZensimCFeatureMask,
    exec_plan: ModelExecPlan,
    members: Vec<CleanCoreHead>,
    member_weights: Vec<f64>,
    fingerprint: u64,
}

const EMBEDDED_QUALITY_V1_BIN: &[u8] = include_bytes!("../../weights/zensim_c_quality_v1.bin");
const EMBEDDED_RDO_V1_BIN: &[u8] = include_bytes!("../../weights/zensim_c_rdo_v1.bin");
const EMBEDDED_MAP_RDO_V1_BIN: &[u8] = include_bytes!("../../weights/zensim_c_map_rdo_v1.bin");

/// Promoted, immutable `ZensimC` weight-generation presets.
///
/// Each variant pins a specific immutable weight generation (`"quality-1"`, `"rdo-1"`,
/// `"map-rdo-1"`) so downstream codecs and reproducible benchmarks never experience silent score
/// or scale drift across minor releases. Callers who explicitly want the rolling latest promoted
/// generation for a role can use [`Self::QUALITY`], [`Self::RDO`], or [`Self::MAP_RDO`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ZensimCPreset {
    /// Generation-1 calibrated SDR+HDR JND scorer (`"quality-1"`, `7,524 B`).
    ///
    /// Full `234`-feature `DRW-CO alpha = 0.5` luma + `OKLabRat25` chroma + in-place `Bin4Grad4`
    /// `L2`, single 3-head distilled student, 10-knot `pwl_1d`, JND scale, `peak_gamma = 1.0`,
    /// `PerceptualDistance` spatial map.
    ///
    /// Verified SDR+HDR: `Human7 = 0.8057`, `UPIQ-HDR = 0.8000`, `AIC-HDR 2025 = 0.8867`
    /// (`RMSE = 0.784`, bias `-0.010`), `G14 UAE = 7.450`, `Vault-108 NPD = 0.84%`.
    #[default]
    QualityV1,
    /// Generation-1 fast zero-halo `16×16` RDO core (`"rdo-1"`, `7,266 B`).
    ///
    /// Strict zero-halo `16×16` sparse linear `D_rdo` core (`15%` unmasked L0/L1 floor +
    /// zero-halo `MadHi_L0_softL2`, `ZeroAic` ranking scale, `peak_gamma = 1.0`,
    /// `PerceptualDistance` spatial map, supports `PatchSession` / `StagedPatchSession`).
    ///
    /// Verified on 32/32 unseen multi-codec panel: SVT-AV1 `-0.71% [-1.08, -0.40]`
    /// (`MaxUp4 = -0.17`, Butteraugli `-1.78%`), JPEG `-0.58% [-0.81, -0.32]` (`MaxUp4 = +0.31`
    /// with `1.5×` clamp), libaom `-0.32% [-0.67, -0.00]` (`MaxUp4 = +0.28`).
    RdoV1,
    /// Generation-1 full-frame spatial-map RDO core (`"map-rdo-1"`, `9,890 B`).
    ///
    /// Full `234`-feature `DrwCoA05OkRat25` (`haar_2x2`, 8-knot `pwl_1d`, `peak_gamma = 1.0`,
    /// `LinearEnergy` spatial map) tuned for full-frame Lagrangian quant-field loops (e.g. JXL).
    MapRdoV1,
}

impl ZensimCPreset {
    /// Rolling alias for the latest promoted calibrated JND quality preset.
    pub const QUALITY: Self = Self::QualityV1;
    /// Rolling alias for the latest promoted zero-halo `16×16` RDO preset.
    pub const RDO: Self = Self::RdoV1;
    /// Rolling alias for the latest promoted full-frame spatial-map RDO preset.
    pub const MAP_RDO: Self = Self::MapRdoV1;

    const ALL: [Self; 3] = [Self::QualityV1, Self::RdoV1, Self::MapRdoV1];

    /// Every promoted [`ZensimCPreset`] variant in canonical order.
    #[must_use]
    pub const fn all() -> &'static [Self] {
        &Self::ALL
    }

    /// Immutable pinned generation identifier (`"quality-1"`, `"rdo-1"`, `"map-rdo-1"`).
    ///
    /// Always emitted as `MetricId::variant()` so logs, caches, and cross-crate recipes record
    /// the exact immutable weight generation.
    #[must_use]
    pub const fn pinned_name(self) -> &'static str {
        match self {
            Self::QualityV1 => "quality-1",
            Self::RdoV1 => "rdo-1",
            Self::MapRdoV1 => "map-rdo-1",
        }
    }

    /// Human-friendly role name (`"quality"`, `"rdo"`, `"map-rdo"`).
    #[must_use]
    pub const fn role_name(self) -> &'static str {
        match self {
            Self::QualityV1 => "quality",
            Self::RdoV1 => "rdo",
            Self::MapRdoV1 => "map-rdo",
        }
    }

    /// Stable kebab-case `MetricId` variant string for this preset (alias of [`Self::pinned_name`]).
    #[must_use]
    pub const fn variant_name(self) -> &'static str {
        self.pinned_name()
    }

    /// Parse a pinned preset name (`"quality-1"`, `"rdo-1"`, `"map-rdo-1"`) or friendly role alias
    /// (`"quality"`, `"default"`, `"rdo"`, `"local"`, `"patch"`, `"map-rdo"`, `"frame-rdo"`),
    /// case-insensitive and trimmed.
    #[must_use]
    pub fn from_name(name: &str) -> Option<Self> {
        let lower = name.trim().to_ascii_lowercase();
        match lower.as_str() {
            "quality-1" | "quality_1" | "zensimc-quality-1" => Some(Self::QualityV1),
            "quality" | "default" | "score" | "zensimc-quality" => Some(Self::QUALITY),
            "rdo-1" | "rdo_1" | "zensimc-rdo-1" => Some(Self::RdoV1),
            "rdo" | "local" | "patch" | "zensimc-rdo" => Some(Self::RDO),
            "map-rdo-1" | "map_rdo_1" | "zensimc-map-rdo-1" => Some(Self::MapRdoV1),
            "map-rdo" | "map_rdo" | "frame-rdo" | "frame_rdo" | "zensimc-map-rdo" => {
                Some(Self::MAP_RDO)
            }
            _ => None,
        }
    }

    /// Calibrated spatial-map peak-contrast exponent (`peak_gamma`) baked into this preset.
    #[must_use]
    pub const fn default_peak_gamma(self) -> f32 {
        match self {
            Self::QualityV1 | Self::RdoV1 | Self::MapRdoV1 => 1.0,
        }
    }

    /// Whether this preset emits amplitude-scaled `PerceptualDistance` spatial maps by default
    /// (`true` for `QualityV1` and `RdoV1`; `false` for `MapRdoV1`, which emits `LinearEnergy`).
    #[must_use]
    pub const fn is_perceptual_distance_map(self) -> bool {
        match self {
            Self::QualityV1 | Self::RdoV1 => true,
            Self::MapRdoV1 => false,
        }
    }

    /// Load the embedded primary [`ZensimCModel`] for this preset.
    #[must_use]
    pub fn model(self) -> ZensimCModel {
        match self {
            Self::QualityV1 => ZensimCModel::quality_v1(),
            Self::RdoV1 => ZensimCModel::rdo_v1(),
            Self::MapRdoV1 => ZensimCModel::map_rdo_v1(),
        }
    }
}

impl ZensimCModel {
    /// Parse and strictly validate a `ZSC1` compact binary weight payload.
    pub fn from_binary_bytes(bytes: &[u8]) -> ZensimCResult<Self> {
        crate::c::model_bin::decode_model_binary(bytes)
    }

    /// Serialize this validated model into compact, deterministic `ZSC1` binary bytes.
    #[must_use]
    pub fn to_binary_bytes(&self) -> Vec<u8> {
        crate::c::model_bin::encode_model_binary(self)
    }

    /// Parse and strictly validate a `riqa.clean_core_model.v3` or
    /// `riqa.clean_core_ensemble.v3` (`D = 234`) JSON model string
    /// (requires `feature = "custom-models"`).
    #[cfg(feature = "custom-models")]
    pub fn from_json_str(json: &str) -> ZensimCResult<Self> {
        crate::c::model_parse::parse_model_json(json)
    }

    /// Latest promoted calibrated SDR+HDR JND scoring model (currently [`Self::quality_v1`]).
    #[must_use]
    pub fn quality() -> Self {
        Self::quality_v1()
    }

    /// Immutable generation-1 calibrated SDR+HDR JND scoring model (`"quality-1"`, `6,827 B`).
    #[must_use]
    pub fn quality_v1() -> Self {
        Self::from_binary_bytes(EMBEDDED_QUALITY_V1_BIN)
            .expect("embedded quality-1 binary weights valid")
    }

    /// Latest promoted zero-halo `16×16` RDO scoring model (currently [`Self::rdo_v1`]).
    #[must_use]
    pub fn rdo() -> Self {
        Self::rdo_v1()
    }

    /// Immutable generation-1 strict zero-halo `16×16` RDO scoring model (`"rdo-1"`, `6,445 B`).
    #[must_use]
    pub fn rdo_v1() -> Self {
        Self::from_binary_bytes(EMBEDDED_RDO_V1_BIN).expect("embedded rdo-1 binary weights valid")
    }

    /// Latest promoted full-frame spatial-map RDO scoring model (currently [`Self::map_rdo_v1`]).
    #[must_use]
    pub fn map_rdo() -> Self {
        Self::map_rdo_v1()
    }

    /// Immutable generation-1 full-frame spatial-map RDO scoring model (`"map-rdo-1"`, `9,347 B`).
    #[must_use]
    pub fn map_rdo_v1() -> Self {
        Self::from_binary_bytes(EMBEDDED_MAP_RDO_V1_BIN)
            .expect("embedded map-rdo-1 binary weights valid")
    }

    pub(crate) fn from_heads(
        name: String,
        model_version: Option<String>,
        scale_kind: ZensimCScaleKind,
        members: Vec<CleanCoreHead>,
        member_weights: Vec<f64>,
    ) -> Self {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        for (m, &w) in members.iter().zip(&member_weights) {
            m.hash_into(&mut h);
            h ^= w.to_bits();
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
        let col_active = |j: usize| -> bool {
            members.iter().any(|head| {
                head.w_photo.get(j).copied().unwrap_or(0.0) != 0.0
                    || head
                        .v3
                        .w
                        .iter()
                        .any(|row| row.get(j).copied().unwrap_or(0.0) != 0.0)
            })
        };
        let is_patch16 = (0..D_CLEAN_V26).all(|j| Self::is_v26_zero_halo_col(j) || !col_active(j));
        let feature_mask = if !is_patch16 {
            ZensimCFeatureMask::FULL_234
        } else {
            let mut bits = ZensimCFeatureMask::BASE_LOCAL;
            if (126..154).any(col_active) || col_active(162) || col_active(163) {
                bits |= ZensimCFeatureMask::V25_EXTRA;
            }
            if (164..210).any(col_active) {
                bits |= ZensimCFeatureMask::V26_BLOCK;
            }
            if (210..214).any(col_active) {
                bits |= ZensimCFeatureMask::MAD_HI_L0;
            }
            if (214..218).any(col_active) {
                bits |= ZensimCFeatureMask::MAD_HI_L1;
            }
            if (218..222).any(col_active) {
                bits |= ZensimCFeatureMask::MAD_HI_L2;
            }
            if (226..230).any(col_active) {
                bits |= ZensimCFeatureMask::MAD_LO_L1;
            }
            if (230..234).any(col_active) {
                bits |= ZensimCFeatureMask::MAD_LO_L2;
            }
            ZensimCFeatureMask::from_bits(bits)
        };
        let need_ref_ctx = members.iter().any(|m| m.alpha_f1 > 0.0);
        let exec_plan = ModelExecPlan::from_active(col_active, need_ref_ctx);
        if let Some(ref mv) = model_version {
            h ^= 0x6d76_0001;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
            for &b in mv.as_bytes() {
                h ^= u64::from(b);
                h = h.wrapping_mul(0x0000_0100_0000_01b3);
            }
        }
        let color_space = CleanCoreColorSpace::DrwCoA05OkRat25;
        for &b in color_space.slug().as_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
        Self {
            name,
            model_version,
            scale_kind,
            color_space,
            l2_kernel: CleanCoreL2Kernel::Haar2x2,
            feature_mask,
            exec_plan,
            members,
            member_weights,
            fingerprint: h,
        }
    }

    /// `true` iff column `j` of canonical `D_CLEAN_V26 = 234` is strictly zero-halo `16×16`
    /// block-additive (base `0..66`, `120..124`, `v2.5` extras `126..154`+`162..164`, `25`
    /// `V26BlockAcc` slots in `164..210`, and `20` zero-halo `MadHi L0..L2` / `MadLo L1..L2`
    /// slots `210..222` + `226..234`).
    #[must_use]
    pub(crate) const fn is_v26_zero_halo_col(j: usize) -> bool {
        matches!(
            j,
            0..=65
                | 120..=123
                | 126..=153
                | 162..=163
                | 164
                | 165
                | 168
                | 169
                | 171
                | 172
                | 173
                | 176
                | 177
                | 181
                | 182
                | 184
                | 185
                | 186
                | 187
                | 188
                | 189
                | 190
                | 192
                | 193
                | 194
                | 195
                | 206
                | 207
                | 209
                | 210..=221
                | 226..=233
        )
    }

    pub(crate) fn set_color_space(&mut self, color_space: CleanCoreColorSpace) {
        if color_space != self.color_space {
            self.color_space = color_space;
            for &b in color_space.slug().as_bytes() {
                self.fingerprint ^= u64::from(b);
                self.fingerprint = self.fingerprint.wrapping_mul(0x0000_0100_0000_01b3);
            }
        }
    }

    pub(crate) fn set_l2_kernel(&mut self, l2_kernel: CleanCoreL2Kernel) {
        if l2_kernel != self.l2_kernel {
            self.l2_kernel = l2_kernel;
            for &b in l2_kernel.slug().as_bytes() {
                self.fingerprint ^= u64::from(b);
                self.fingerprint = self.fingerprint.wrapping_mul(0x0000_0100_0000_01b3);
            }
        }
    }

    #[must_use]
    pub(crate) const fn color_space_internal(&self) -> CleanCoreColorSpace {
        self.color_space
    }

    #[must_use]
    pub(crate) const fn l2_kernel_internal(&self) -> CleanCoreL2Kernel {
        self.l2_kernel
    }

    #[must_use]
    pub(crate) fn members_internal(&self) -> &[CleanCoreHead] {
        &self.members
    }

    #[must_use]
    pub(crate) fn member_weights_internal(&self) -> &[f64] {
        &self.member_weights
    }

    /// Active color front-end required by this model (requires `feature = "training"`).
    #[cfg(feature = "training")]
    #[must_use]
    pub const fn color_space(&self) -> CleanCoreColorSpace {
        self.color_space
    }

    /// Active `L2` Scharr/FSIM kernel front-end required by this model (requires `feature = "training"`).
    #[cfg(feature = "training")]
    #[must_use]
    pub const fn l2_kernel(&self) -> CleanCoreL2Kernel {
        self.l2_kernel
    }

    /// Human-readable model identifier.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Optional explicit JSON `"model_version"` string declared by the model head.
    #[must_use]
    pub fn model_version(&self) -> Option<&str> {
        self.model_version.as_deref()
    }

    /// JSON/model head identifier (`{name}[@{model_version}]#{fp16}`).
    #[must_use]
    pub fn head_id(&self) -> String {
        match &self.model_version {
            Some(ver) => format!("{}@{}#{:016x}", self.name, ver, self.fingerprint),
            None => format!("{}#{:016x}", self.name, self.fingerprint),
        }
    }

    /// Executed feature bitmask derived from this model's non-zero weights.
    #[must_use]
    pub const fn feature_mask(&self) -> ZensimCFeatureMask {
        self.feature_mask
    }

    #[must_use]
    pub(crate) const fn exec_plan(&self) -> ModelExecPlan {
        self.exec_plan
    }

    /// Combined Rust engine version, optional middle subset/sparse-mode ID (present only when
    /// not all 234 features execute), and JSON/model head identifier.
    #[must_use]
    pub fn version_id(&self) -> ZensimCVersionId {
        ZensimCVersionId {
            engine_version: ENGINE_VERSION,
            feature_mask: self.feature_mask,
            subset_id: self.feature_mask.subset_id(),
            model_head_id: self.head_id(),
        }
    }

    /// Feature dimensionality (`234`).
    #[cfg(feature = "training")]
    #[must_use]
    pub const fn feature_dim(&self) -> usize {
        D_CLEAN_V26
    }

    /// `true` iff this model uses ONLY the strict 145-column zero-halo `16×16` feature subset.
    #[must_use]
    pub const fn is_patch16(&self) -> bool {
        self.feature_mask.is_zero_halo()
    }

    /// `true` iff this model reads any `v2.5` extra feature or operates on full-frame coarse columns.
    #[must_use]
    pub(crate) const fn uses_v25_extra(&self) -> bool {
        self.feature_mask.uses_v25_extra()
    }

    /// `true` iff this model reads any strict zero-halo block-local feature in `164..210`.
    #[must_use]
    pub(crate) const fn uses_v26_block(&self) -> bool {
        self.feature_mask.uses_v26_block()
    }

    /// Bitmask of active zero-halo `16×16` MAD bands (`bit 0 = MadHi L0`, `bit 1 = MadHi L1`,
    /// `bit 2 = MadHi L2`, `bit 3 = MadLo L1`, `bit 4 = MadLo L2`).
    #[must_use]
    pub(crate) const fn mad_zh_mask(&self) -> u8 {
        self.feature_mask.mad_zh_mask()
    }

    /// `true` iff any ensemble member uses non-zero reference texture complexity modulation `alpha_f1`.
    #[cfg(feature = "training")]
    #[must_use]
    pub fn supports_ref_f1(&self) -> bool {
        self.members.iter().any(|m| m.alpha_f1 > 0.0)
    }

    /// Output scale kind (`Jnd` vs `ZeroAic`).
    #[must_use]
    pub const fn scale_kind(&self) -> ZensimCScaleKind {
        self.scale_kind
    }

    /// Number of ensemble heads (`1` for a single model, `K` for `EnsK`).
    #[must_use]
    pub fn member_count(&self) -> usize {
        self.members.len()
    }

    /// Extract the link-decoupled inner RDO core `D` (stripping outer psychometric link `psi`
    /// to `Identity { scale: 1.0 }`, setting `alpha_f1 = 0.0`, and marking `scale_kind` as
    /// ranking-only `ZeroAic`).
    #[must_use]
    pub fn to_rdo_core(&self) -> Self {
        self.clone().into_rdo_core()
    }

    /// Consume and strip this model into its link-decoupled inner RDO core `D`
    /// (`link = Identity(1.0)`, `alpha_f1 = 0.0`, `scale_kind = ZeroAic`).
    #[must_use]
    pub fn into_rdo_core(self) -> Self {
        let color_space = self.color_space;
        let l2_kernel = self.l2_kernel;
        let members = self
            .members
            .into_iter()
            .map(|mut h| {
                h.scale_kind = ZensimCScaleKind::ZeroAic;
                h.alpha_f1 = 0.0;
                h.link = CleanCoreLink::Identity { scale: 1.0 };
                h
            })
            .collect();
        let mut out = Self::from_heads(
            self.name,
            self.model_version,
            ZensimCScaleKind::ZeroAic,
            members,
            self.member_weights,
        );
        out.set_color_space(color_space);
        out.set_l2_kernel(l2_kernel);
        out
    }

    /// Extract the strict zero-halo `16×16` local RDO slice `D_local` from this `D = 234`
    /// model (requires `feature = "training"`).
    #[cfg(feature = "training")]
    pub fn to_local_rdo_slice(&self) -> ZensimCResult<Self> {
        self.clone().into_local_rdo_slice()
    }

    /// Consume and project this model onto its strict zero-halo `16×16` local RDO slice `D_local`
    /// (requires `feature = "training"`).
    #[cfg(feature = "training")]
    pub fn into_local_rdo_slice(self) -> ZensimCResult<Self> {
        let color_space = self.color_space;
        let l2_kernel = self.l2_kernel;
        let mut has_active_nonzero = false;
        let members: Vec<_> = self
            .members
            .into_iter()
            .enumerate()
            .map(|(mi, mut h)| {
                let active_head = self.member_weights.get(mi).copied().unwrap_or(0.0) != 0.0;
                h.scale_kind = ZensimCScaleKind::ZeroAic;
                h.alpha_f1 = 0.0;
                h.link = CleanCoreLink::Identity { scale: 1.0 };
                for j in 0..D_CLEAN_V26 {
                    if !Self::is_v26_zero_halo_col(j) {
                        if j < h.w_photo.len() {
                            h.w_photo[j] = 0.0;
                        }
                        for row in &mut h.v3.w {
                            if j < row.len() {
                                row[j] = 0.0;
                            }
                        }
                    } else if active_head {
                        if h.w_photo.get(j).copied().unwrap_or(0.0) != 0.0 {
                            has_active_nonzero = true;
                        }
                        for row in &h.v3.w {
                            if row.get(j).copied().unwrap_or(0.0) != 0.0 {
                                has_active_nonzero = true;
                            }
                        }
                    }
                }
                h
            })
            .collect();
        if !has_active_nonzero {
            return Err(whereat::at(ZensimCError::InvalidConfig(
                "model has no non-zero weights in the 145-column zero-halo local RDO slice",
            )));
        }
        let mut out = Self::from_heads(
            self.name,
            self.model_version,
            ZensimCScaleKind::ZeroAic,
            members,
            self.member_weights,
        );
        out.set_color_space(color_space);
        out.set_l2_kernel(l2_kernel);
        debug_assert!(out.is_patch16());
        Ok(out)
    }

    /// Deterministic FNV-1a content fingerprint of all model parameters.
    #[must_use]
    pub const fn content_fingerprint(&self) -> u64 {
        self.fingerprint
    }

    #[must_use]
    pub(crate) fn score_clean_v26_internal(
        &self,
        feat: &[f32; D_CLEAN_V26],
        ref_ctx: Option<&[f64; D_REF_CTX]>,
    ) -> f64 {
        let mut acc = 0.0f64;
        for (h, &mw) in self.members.iter().zip(&self.member_weights) {
            acc += mw * h.score_slice_with_ctx(feat, ref_ctx.map(|c| c[0]), ref_ctx);
        }
        if !acc.is_finite() {
            f64::NAN
        } else if acc > 0.0 {
            acc
        } else {
            0.0
        }
    }

    /// Score a full `D_CLEAN_V26 = 234` feature vector with optional 5-scalar reference context
    /// `ref_ctx` (`ref_ctx[0] == ref_f1`) (requires `feature = "training"`).
    #[cfg(feature = "training")]
    #[must_use]
    pub fn score_clean_v26(
        &self,
        feat: &[f32; D_CLEAN_V26],
        ref_ctx: Option<&[f64; D_REF_CTX]>,
    ) -> f64 {
        self.score_clean_v26_internal(feat, ref_ctx)
    }

    /// Score a raw feature slice (`len >= 234`), rejecting non-finite feature values
    /// (requires `feature = "training"`).
    #[cfg(feature = "training")]
    pub fn score_slice(&self, feat: &[f32]) -> ZensimCResult<f64> {
        self.score_slice_with_f1(feat, None)
    }

    /// Score a raw feature slice (`len >= 234`) with optional reference complexity `f1`
    /// (requires `feature = "training"`).
    #[cfg(feature = "training")]
    pub fn score_slice_with_f1(&self, feat: &[f32], f1: Option<f64>) -> ZensimCResult<f64> {
        if feat.len() < D_CLEAN_V26 {
            return Err(whereat::at(ZensimCError::InvalidInput(
                "feature slice shorter than model feature_dim",
            )));
        }
        if feat[..D_CLEAN_V26].iter().any(|v| !v.is_finite()) {
            return Err(whereat::at(ZensimCError::NonFiniteInput));
        }
        if let Some(f1v) = f1
            && !f1v.is_finite()
        {
            return Err(whereat::at(ZensimCError::NonFiniteInput));
        }
        let mut acc = 0.0f64;
        for (m, &mw) in self.members.iter().zip(&self.member_weights) {
            acc += mw * m.score_slice_with_ctx(&feat[..D_CLEAN_V26], f1, None);
        }
        Ok(if !acc.is_finite() {
            f64::NAN
        } else if acc > 0.0 {
            acc
        } else {
            0.0
        })
    }

    /// Small-signal non-negative linear weights `eff[0..164]` (`d/dx_j [w_j * T_j(x_j)]|_{x=0}`)
    /// for native masked spatial-map attribution.
    #[must_use]
    pub(crate) fn effective_linear_weights(&self) -> [f32; D_CLEAN] {
        let mut acc = [0.0f64; D_CLEAN];
        for (m, &mw) in self.members.iter().zip(&self.member_weights) {
            m.add_effective_weights(mw, &mut acc);
        }
        let mut out = [0.0f32; D_CLEAN];
        for i in 0..D_CLEAN {
            out[i] = acc[i].max(0.0) as f32;
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::format;

    #[test]
    fn zensimc_preset_names_aliases_and_scales() {
        assert_eq!(ZensimCPreset::all().len(), 3);
        assert_eq!(ZensimCPreset::QUALITY, ZensimCPreset::QualityV1);
        assert_eq!(ZensimCPreset::RDO, ZensimCPreset::RdoV1);
        assert_eq!(ZensimCPreset::MAP_RDO, ZensimCPreset::MapRdoV1);
        for &preset in ZensimCPreset::all() {
            let name = preset.pinned_name();
            assert_eq!(preset.variant_name(), name);
            assert_eq!(ZensimCPreset::from_name(name), Some(preset), "{name}");
            assert_eq!(
                ZensimCPreset::from_name(&format!("  {}  ", name.to_ascii_uppercase())),
                Some(preset)
            );
            assert_eq!(ZensimCPreset::from_name(preset.role_name()), Some(preset));
            let m = preset.model();
            assert_eq!(
                m.color_space_internal(),
                CleanCoreColorSpace::DrwCoA05OkRat25
            );
            assert_eq!(preset.default_peak_gamma(), 1.0, "{preset:?}");
            // ZSC1 binary round-trip must preserve content_fingerprint bit-for-bit
            let bin = m.to_binary_bytes();
            let roundtrip = ZensimCModel::from_binary_bytes(&bin).expect("ZSC1 roundtrip valid");
            assert_eq!(roundtrip.content_fingerprint(), m.content_fingerprint());
            assert_eq!(roundtrip.name(), m.name());
            assert_eq!(roundtrip.model_version(), m.model_version());
            assert_eq!(roundtrip.scale_kind(), m.scale_kind());
            assert_eq!(roundtrip.feature_mask(), m.feature_mask());
        }
        for (alias, expected) in [
            ("quality-1", ZensimCPreset::QualityV1),
            ("quality", ZensimCPreset::QualityV1),
            ("default", ZensimCPreset::QualityV1),
            ("score", ZensimCPreset::QualityV1),
            ("zensimc-quality-1", ZensimCPreset::QualityV1),
            ("zensimc-quality", ZensimCPreset::QualityV1),
            ("rdo-1", ZensimCPreset::RdoV1),
            ("rdo", ZensimCPreset::RdoV1),
            ("local", ZensimCPreset::RdoV1),
            ("patch", ZensimCPreset::RdoV1),
            ("zensimc-rdo-1", ZensimCPreset::RdoV1),
            ("zensimc-rdo", ZensimCPreset::RdoV1),
            ("map-rdo-1", ZensimCPreset::MapRdoV1),
            ("map-rdo", ZensimCPreset::MapRdoV1),
            ("frame-rdo", ZensimCPreset::MapRdoV1),
            ("zensimc-map-rdo-1", ZensimCPreset::MapRdoV1),
            ("zensimc-map-rdo", ZensimCPreset::MapRdoV1),
        ] {
            assert_eq!(ZensimCPreset::from_name(alias), Some(expected), "{alias}");
        }
        assert_eq!(ZensimCPreset::from_name("nonexistent-preset"), None);
        assert_eq!(
            ZensimCPreset::QualityV1.model().l2_kernel_internal(),
            CleanCoreL2Kernel::Bin4Grad4
        );
        assert!(ZensimCPreset::QualityV1.is_perceptual_distance_map());
        assert!(ZensimCPreset::RdoV1.is_perceptual_distance_map());
        assert!(!ZensimCPreset::MapRdoV1.is_perceptual_distance_map());
        assert!(ZensimCPreset::RdoV1.model().is_patch16());
        assert!(ZensimCPreset::RdoV1.model().uses_v26_block());
        assert!(!ZensimCPreset::RdoV1.model().uses_v25_extra());
    }

    #[test]
    fn zsc1_rejects_corrupted_or_truncated_payloads() {
        let valid = ZensimCModel::quality_v1().to_binary_bytes();
        assert!(ZensimCModel::from_binary_bytes(&valid).is_ok());

        // Truncated
        assert!(ZensimCModel::from_binary_bytes(&valid[..valid.len() - 1]).is_err());
        assert!(ZensimCModel::from_binary_bytes(&valid[..12]).is_err());

        // Trailing garbage
        let mut extra = valid.clone();
        extra.push(0);
        assert!(ZensimCModel::from_binary_bytes(&extra).is_err());

        // Bad magic
        let mut bad_magic = valid.clone();
        bad_magic[0] = b'X';
        assert!(ZensimCModel::from_binary_bytes(&bad_magic).is_err());

        // Corrupted fingerprint checksum
        let mut bad_fp = valid.clone();
        let last = bad_fp.len() - 1;
        bad_fp[last] ^= 0x01;
        assert!(ZensimCModel::from_binary_bytes(&bad_fp).is_err());
    }

    #[test]
    fn embedded_rdo_v1_identity_and_monotonicity() {
        let model = ZensimCModel::rdo_v1();
        assert!(model.is_patch16());
        assert!(model.uses_v26_block());
        assert!(!model.uses_v25_extra());
        assert_eq!(
            model.color_space_internal(),
            CleanCoreColorSpace::DrwCoA05OkRat25
        );
        assert_eq!(model.scale_kind(), ZensimCScaleKind::ZeroAic);
        assert_eq!(
            ZensimCModel::rdo().content_fingerprint(),
            model.content_fingerprint()
        );
        assert_eq!(
            ZensimCPreset::RdoV1.model().content_fingerprint(),
            model.content_fingerprint()
        );

        let zeros = [0.0f32; D_CLEAN_V26];
        let ctx = [0.45, 0.0, 0.0, 0.0, 0.0];
        assert_eq!(
            model.score_clean_v26_internal(&zeros, Some(&ctx)).to_bits(),
            0.0f64.to_bits()
        );

        let x0 = [0.02f32; D_CLEAN_V26];
        let s0 = model.score_clean_v26_internal(&x0, Some(&ctx));
        assert!(s0 > 0.0 && s0.is_finite());
        for j in 0..D_CLEAN_V26 {
            let mut x = x0;
            x[j] = x[j] * 1.5 + 0.05;
            let s1 = model.score_clean_v26_internal(&x, Some(&ctx));
            assert!(
                s1 >= s0,
                "rdo-1 col {j} monotonicity inversion: {s1} < {s0}"
            );
        }
    }

    #[cfg(feature = "custom-models")]
    #[test]
    fn v3_clean_v3s_pwl3_lse_c3_monotone_and_rejects_negative() {
        use alloc::vec;
        let p90 = vec![0.05f64; D_CLEAN_V26];
        let p99 = vec![0.10f64; D_CLEAN_V26];
        let mut w = vec![vec![0.0f64; D_CLEAN_V26]; 3];
        let mut sh_slopes: Vec<Vec<f64>> = vec![Vec::new(); D_CLEAN_V26];
        for j in 0..D_CLEAN_V26 {
            if j % 3 == 0 {
                w[0][j] = 0.03;
                w[1][j] = 0.02;
                w[2][j] = 0.04;
                sh_slopes[j] = vec![1.2, 0.9, 0.7, 0.5];
            }
        }
        let doc = serde_json::json!({
            "schema": "riqa.clean_core_model.v3",
            "name": "TestV3S",
            "color_space": "drw_a05_okrat25",
            "l2_kernel": "haar_2x2",
            "feature_dim": D_CLEAN_V26,
            "scale_kind": "jnd",
            "transform": { "kind": "t1_weber_p99", "p90": p90, "p99": p99 },
            "sh_knots": [0.25, 0.70, 1.35],
            "sh_slopes": sh_slopes,
            "n_heads": 3,
            "w": w,
            "tau": 0.65,
            "alpha_f1": 0.42,
            "link": { "kind": "c3_pow_log_rat", "scale": 1.15, "h": 12.0, "p": 1.12 }
        });
        let m = ZensimCModel::from_json_str(&doc.to_string()).expect("v3s valid");
        let bin = m.to_binary_bytes();
        let m_bin = ZensimCModel::from_binary_bytes(&bin).expect("v3s binary roundtrip valid");
        assert_eq!(m_bin.content_fingerprint(), m.content_fingerprint());

        let zeros = [0.0f32; D_CLEAN_V26];
        let ctx = [0.45, 0.25, 0.08, 0.5, 0.30];
        assert_eq!(m.score_clean_v26_internal(&zeros, Some(&ctx)), 0.0);

        let mut base = [0.02f32; D_CLEAN_V26];
        let s0 = m.score_clean_v26_internal(&base, Some(&ctx));
        assert!(s0 > 0.0 && s0.is_finite());
        assert_eq!(
            m_bin.score_clean_v26_internal(&base, Some(&ctx)).to_bits(),
            s0.to_bits()
        );
        for j in (0..D_CLEAN_V26).step_by(6) {
            base[j] += 0.01;
            let s1 = m.score_clean_v26_internal(&base, Some(&ctx));
            assert!(s1 >= s0, "monotonicity violation at col {j}: {s1} < {s0}");
            base[j] -= 0.01;
        }

        let mut bad_w = doc.clone();
        bad_w["w"][0][0] = serde_json::json!(-0.001);
        assert!(ZensimCModel::from_json_str(&bad_w.to_string()).is_err());

        let mut bad_sl = doc.clone();
        bad_sl["sh_slopes"][0][1] = serde_json::json!(-0.1);
        assert!(ZensimCModel::from_json_str(&bad_sl.to_string()).is_err());

        let mut bad_tau = doc.clone();
        bad_tau["tau"] = serde_json::json!(0.0);
        assert!(ZensimCModel::from_json_str(&bad_tau.to_string()).is_err());

        let mut missing_cs = doc.clone();
        missing_cs.as_object_mut().unwrap().remove("color_space");
        assert!(ZensimCModel::from_json_str(&missing_cs.to_string()).is_err());

        let mut missing_kern = doc.clone();
        missing_kern.as_object_mut().unwrap().remove("l2_kernel");
        assert!(ZensimCModel::from_json_str(&missing_kern.to_string()).is_err());

        let mut bad_link = doc.clone();
        bad_link["link"] = serde_json::json!({"kind": "bogus_link"});
        assert!(ZensimCModel::from_json_str(&bad_link.to_string()).is_err());

        let mut legacy_v2 = doc.clone();
        legacy_v2["schema"] = serde_json::json!("riqa.clean_core_model.v2");
        assert!(ZensimCModel::from_json_str(&legacy_v2.to_string()).is_err());

        let mut alt_psi = doc.clone();
        alt_psi["alpha_f1"] = serde_json::json!(1.75);
        alt_psi["link"] = serde_json::json!({
            "kind": "pwl_1d",
            "knots": [0.2, 0.6, 1.2],
            "slopes": [0.15, 0.85, 2.40, 1.10]
        });
        let m_alt = ZensimCModel::from_json_str(&alt_psi.to_string()).expect("alt_psi valid");
        let core_a = m.to_rdo_core();
        let core_b = m_alt.to_rdo_core();
        assert_eq!(core_a.scale_kind(), ZensimCScaleKind::ZeroAic);
        assert_eq!(core_a.content_fingerprint(), core_b.content_fingerprint());
        assert_eq!(core_a.color_space_internal(), m.color_space_internal());
        assert_eq!(core_a.l2_kernel_internal(), m.l2_kernel_internal());
        let ctx_hi = [2.5, 0.25, 0.08, 0.5, 0.30];
        let sa = core_a.score_clean_v26_internal(&base, Some(&ctx));
        let sb = core_b.score_clean_v26_internal(&base, Some(&ctx_hi));
        assert_eq!(
            sa.to_bits(),
            sb.to_bits(),
            "RDO core must ignore psi and f1"
        );
    }
}
