//! Primary [`ZensimC`] metric handle and [`ZensimCEval`] output type.
//!
//! Available whenever `feature = "c"` is enabled (with or without `feature = "zenpsy"`).
//! When `feature = "zenpsy"` is enabled, [`ZensimC`] also implements
//! `zenpsy_api::{Metric, PrepareReference, PreparePatchSession}` and [`ZensimCEval`]
//! implements `zenpsy_api::Evaluation`.

use alloc::format;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;
use std::sync::LazyLock;

use crate::c::color_space::CleanCoreColorSpace;
use crate::c::error::{ZensimCError, ZensimCResult};
use crate::c::input::PixelFrame;
#[cfg(feature = "zenpsy")]
use crate::c::model::ZensimCScaleKind;
use crate::c::model::{ZensimCModel, ZensimCPreset, ZensimCVersionId};
use crate::c::prepared::ZensimCPreparedRef;
use crate::c::pyramid::extract_clean_core_v26_with_opt_map_in_color_space;
use crate::c::spatial_map::ZensimCMapWeights;

/// Owned evaluation output from [`ZensimC`] (and, under `feature = "zenpsy"`,
/// `ZensimCPrepared` / `ZensimCPatchSession`).
#[derive(Clone, Debug)]
pub struct ZensimCEval {
    pub(crate) score: Option<f64>,
    #[cfg(feature = "zenpsy")]
    pub(crate) scale_kind: ZensimCScaleKind,
    #[cfg(feature = "zenpsy")]
    pub(crate) map_is_pd: bool,
    pub(crate) map: Vec<f32>,
    pub(crate) size: (u32, u32),
}

impl ZensimCEval {
    /// Primary perceptual score (`0.0` = identical, lower is better).
    #[must_use]
    pub const fn score(&self) -> Option<f64> {
        self.score
    }

    /// Borrow the 1:1 non-negative orientation-coherent masked spatial error density map if
    /// requested (`mean(map) == score`).
    #[must_use]
    pub fn diffmap(&self) -> Option<&[f32]> {
        (!self.map.is_empty()).then_some(&self.map)
    }

    /// Width and height `(w, h)` of the evaluated frame.
    #[must_use]
    pub const fn size(&self) -> (u32, u32) {
        self.size
    }
}

/// Configured Zensim-C perceptual metric.
///
/// Use [`ZensimC::quality`], [`ZensimC::rdo`], or [`ZensimC::map_rdo`] for the rolling latest
/// promoted weight set per role, or [`ZensimC::quality_v1`], [`ZensimC::rdo_v1`], and
/// [`ZensimC::map_rdo_v1`] for immutable pinned weight generations.
///
/// Supports direct scoring via [`ZensimC::score`], [`ZensimC::score_with_map`], and
/// [`ZensimC::prepare_reference`], and (with `feature = "zenpsy"`) implements
/// `zenpsy_api::{Metric, PrepareReference, PreparePatchSession}`.
#[derive(Clone)]
pub struct ZensimC {
    pub(crate) model: Arc<ZensimCModel>,
    pub(crate) patch_model: Option<Arc<ZensimCModel>>,
    pub(crate) preset_variant: Option<&'static str>,
    pub(crate) default_peak_gamma: f32,
    pub(crate) map_weights: Option<ZensimCMapWeights>,
    pub(crate) map_is_pd: bool,
    pub(crate) color_space: CleanCoreColorSpace,
    pub(crate) max_threads: usize,
}

impl core::fmt::Debug for ZensimC {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("ZensimC")
            .field("weight_id", &self.weight_id())
            .field("max_threads", &self.max_threads)
            .finish()
    }
}

impl Default for ZensimC {
    fn default() -> Self {
        Self::quality()
    }
}

static EMBEDDED_QUALITY_V1_MODEL: LazyLock<Arc<ZensimCModel>> =
    LazyLock::new(|| Arc::new(ZensimCModel::quality_v1()));
static EMBEDDED_RDO_V1_MODEL: LazyLock<Arc<ZensimCModel>> =
    LazyLock::new(|| Arc::new(ZensimCModel::rdo_v1()));
static EMBEDDED_MAP_RDO_V1_MODEL: LazyLock<Arc<ZensimCModel>> =
    LazyLock::new(|| Arc::new(ZensimCModel::map_rdo_v1()));

impl ZensimC {
    fn from_arc_model_full(
        model: Arc<ZensimCModel>,
        patch_model: Option<Arc<ZensimCModel>>,
        preset_variant: Option<&'static str>,
        default_peak_gamma: f32,
        map_is_pd: bool,
    ) -> Self {
        let color_space = model.color_space_internal();
        Self {
            model,
            patch_model,
            preset_variant,
            default_peak_gamma,
            map_weights: None,
            map_is_pd,
            color_space,
            max_threads: 1,
        }
    }

    fn from_arc_model(model: Arc<ZensimCModel>) -> Self {
        let patch_model = model.is_patch16().then(|| Arc::clone(&model));
        Self::from_arc_model_full(model, patch_model, None, 1.0, false)
    }

    /// Construct from a validated [`ZensimCModel`].
    #[must_use]
    pub fn from_model(model: ZensimCModel) -> Self {
        Self::from_arc_model(Arc::new(model))
    }

    /// Construct from a promoted [`ZensimCPreset`], baking in its calibrated
    /// `default_peak_gamma`, physical `ScoreScale`, and immutable `MetricId` variant name.
    #[must_use]
    pub fn from_preset(preset: ZensimCPreset) -> Self {
        let variant = Some(preset.pinned_name());
        let gamma = preset.default_peak_gamma();
        let is_pd = preset.is_perceptual_distance_map();
        match preset {
            ZensimCPreset::QualityV1 => Self::from_arc_model_full(
                Arc::clone(&EMBEDDED_QUALITY_V1_MODEL),
                None,
                variant,
                gamma,
                is_pd,
            ),
            ZensimCPreset::RdoV1 => Self::from_arc_model_full(
                Arc::clone(&EMBEDDED_RDO_V1_MODEL),
                Some(Arc::clone(&EMBEDDED_RDO_V1_MODEL)),
                variant,
                gamma,
                is_pd,
            ),
            ZensimCPreset::MapRdoV1 => Self::from_arc_model_full(
                Arc::clone(&EMBEDDED_MAP_RDO_V1_MODEL),
                None,
                variant,
                gamma,
                is_pd,
            ),
        }
    }

    /// Latest promoted calibrated SDR+HDR JND scorer (currently [`Self::quality_v1`]).
    #[must_use]
    pub fn quality() -> Self {
        Self::from_preset(ZensimCPreset::QUALITY)
    }

    /// Immutable generation-1 calibrated SDR+HDR JND scorer (`"quality-1"`, `PerceptualDistance`).
    #[must_use]
    pub fn quality_v1() -> Self {
        Self::from_preset(ZensimCPreset::QualityV1)
    }

    /// Latest promoted fast zero-halo `16×16` RDO core (currently [`Self::rdo_v1`]).
    #[must_use]
    pub fn rdo() -> Self {
        Self::from_preset(ZensimCPreset::RDO)
    }

    /// Immutable generation-1 zero-halo `16×16` RDO core (`"rdo-1"`, `PerceptualDistance`,
    /// supports `PatchSession` / `StagedPatchSession`).
    #[must_use]
    pub fn rdo_v1() -> Self {
        Self::from_preset(ZensimCPreset::RdoV1)
    }

    /// Latest promoted full-frame spatial-map RDO core (currently [`Self::map_rdo_v1`]).
    #[must_use]
    pub fn map_rdo() -> Self {
        Self::from_preset(ZensimCPreset::MAP_RDO)
    }

    /// Immutable generation-1 full-frame spatial-map RDO core (`"map-rdo-1"`, `LinearEnergy`).
    #[must_use]
    pub fn map_rdo_v1() -> Self {
        Self::from_preset(ZensimCPreset::MapRdoV1)
    }

    /// Parse and strictly validate a `ZSC1` compact binary weight payload.
    pub fn from_binary_bytes(bytes: &[u8]) -> ZensimCResult<Self> {
        Ok(Self::from_model(ZensimCModel::from_binary_bytes(bytes)?))
    }

    /// Parse and validate a `riqa.clean_core_model.v3` or `riqa.clean_core_ensemble.v3` JSON
    /// string (requires `feature = "custom-models"`).
    #[cfg(feature = "custom-models")]
    pub fn from_json_str(json: &str) -> ZensimCResult<Self> {
        Ok(Self::from_model(ZensimCModel::from_json_str(json)?))
    }

    /// Strip outer psychometric calibration `psi` and `alpha_f1` so scoring, spatial maps, and
    /// `PatchSession` RDO evaluate the link-decoupled inner core `D` (ranking-only `ZeroAic`).
    ///
    /// Clears any pinned `Jnd` preset variant label because the stripped model produces raw
    /// `ZeroAic` scores rather than the pinned preset's calibrated JND scale.
    #[must_use]
    pub fn into_rdo_core(mut self) -> Self {
        let same_patch = self
            .patch_model
            .as_ref()
            .is_some_and(|pm| Arc::ptr_eq(pm, &self.model));
        let prev_fp = self.model.content_fingerprint();
        let new_model = Arc::new(self.model.to_rdo_core());
        if new_model.content_fingerprint() != prev_fp {
            self.preset_variant = None;
        }
        self.patch_model = if same_patch {
            Some(Arc::clone(&new_model))
        } else {
            self.patch_model.map(|pm| Arc::new(pm.to_rdo_core()))
        };
        self.model = new_model;
        self
    }

    /// Borrowed variant of [`Self::into_rdo_core`].
    #[must_use]
    pub fn to_rdo_core(&self) -> Self {
        self.clone().into_rdo_core()
    }

    /// Pair a strict zero-halo `16×16` RDO model for `PatchSession` alongside a full whole-frame
    /// model. Both models must share the same internal front-end and `scale_kind` (call
    /// [`Self::into_rdo_core`] first when pairing a `Jnd` whole-frame metric with a `ZeroAic`
    /// patch model such as [`ZensimCModel::rdo_v1`]).
    pub fn with_patch16_model(mut self, patch_model: ZensimCModel) -> ZensimCResult<Self> {
        if !patch_model.is_patch16() {
            return Err(whereat::at(ZensimCError::InvalidConfig(
                "with_patch16_model requires a Patch16 ZensimCModel",
            )));
        }
        if patch_model.color_space_internal() != self.color_space {
            return Err(whereat::at(ZensimCError::InvalidConfig(
                "with_patch16_model color_space must match metric color_space",
            )));
        }
        if patch_model.scale_kind() != self.model.scale_kind() {
            return Err(whereat::at(ZensimCError::InvalidConfig(
                "with_patch16_model scale_kind must match metric scale_kind (call into_rdo_core() first for ZeroAic RDO patch models)",
            )));
        }
        self.patch_model = Some(Arc::new(patch_model));
        Ok(self)
    }

    /// Override spatial-map band weights / peak gamma (otherwise derived automatically from model).
    #[must_use]
    pub fn with_map_weights(mut self, weights: ZensimCMapWeights) -> Self {
        self.map_weights = Some(weights);
        self
    }

    /// Declare emitted spatial maps as amplitude-scaled `PerceptualDistance` (`d ∝ amp¹` at
    /// `peak_gamma = 1.0`) rather than `LinearEnergy`.
    ///
    /// Automatically falls back to `LinearEnergy` if a caller overrides [`Self::with_map_weights`]
    /// to a non-unit `peak_gamma != 1.0` so downstream codecs never double-square an already
    /// exponentiated map.
    #[must_use]
    pub const fn with_perceptual_distance_map(mut self) -> Self {
        self.map_is_pd = true;
        self
    }

    /// Declare emitted spatial maps as `LinearEnergy`.
    #[must_use]
    pub const fn with_linear_energy_map(mut self) -> Self {
        self.map_is_pd = false;
        self
    }

    #[cfg(feature = "zenpsy")]
    #[inline]
    pub(crate) fn effective_map_is_pd(&self) -> bool {
        self.map_is_pd && (self.effective_map_weights().peak_gamma() - 1.0).abs() <= 1e-6
    }

    /// Configure internal color front-end (requires `feature = "training"`).
    #[cfg(feature = "training")]
    #[must_use]
    pub fn with_color_space(mut self, color_space: CleanCoreColorSpace) -> Self {
        self.color_space = color_space;
        if self.model.color_space_internal() != color_space {
            let mut m = (*self.model).clone();
            m.set_color_space(color_space);
            self.model = Arc::new(m);
            self.preset_variant = None;
        }
        if let Some(ref pm) = self.patch_model
            && pm.color_space_internal() != color_space
        {
            self.patch_model = None;
        }
        self
    }

    /// Active internal color front-end (requires `feature = "training"`).
    #[cfg(feature = "training")]
    #[must_use]
    pub const fn color_space(&self) -> CleanCoreColorSpace {
        self.color_space
    }

    /// Configure intra-frame stripe-parallelism (`1` = serial default, `0` = auto, `>= 2` = cap).
    #[must_use]
    pub fn with_max_threads(mut self, max_threads: usize) -> Self {
        self.max_threads = max_threads;
        self
    }

    /// Access the active scoring model.
    #[must_use]
    pub fn model(&self) -> &ZensimCModel {
        &self.model
    }

    /// Default spatial-map peak-contrast exponent (`peak_gamma`) baked into this metric.
    #[must_use]
    pub const fn default_peak_gamma(&self) -> f32 {
        self.default_peak_gamma
    }

    /// Immutable weight identifier combining the pinned preset name (or custom model name) with
    /// the 64-bit content fingerprint (`"{pinned_name}#{fp16}"`).
    #[must_use]
    pub fn weight_id(&self) -> String {
        let label = self.preset_variant.unwrap_or_else(|| self.model.name());
        format!("{label}#{:016x}", self.model.content_fingerprint())
    }

    /// Combined Rust engine version, optional middle subset/sparse-mode ID (present only when
    /// the primary model uses a sparse subset of the 234 features), and model head identifier.
    #[must_use]
    pub fn version_id(&self) -> ZensimCVersionId {
        self.model.version_id()
    }

    /// Version identifier of a distinct paired `Patch16` model attached via
    /// [`Self::with_patch16_model`], or `None` when no distinct paired patch model is configured.
    #[must_use]
    pub fn patch_version_id(&self) -> Option<ZensimCVersionId> {
        let primary = self.model.version_id();
        self.patch_model
            .as_ref()
            .map(|pm| pm.version_id())
            .filter(|pvid| *pvid != primary)
    }

    /// Effective spatial-map weights resolved from custom overrides or the active model and
    /// [`Self::default_peak_gamma`].
    #[must_use]
    pub fn resolved_map_weights(&self) -> ZensimCMapWeights {
        self.effective_map_weights()
    }

    pub(crate) fn effective_map_weights(&self) -> ZensimCMapWeights {
        self.map_weights.unwrap_or_else(|| {
            ZensimCMapWeights::from_model(&self.model).with_peak_gamma(self.default_peak_gamma)
        })
    }

    /// One-shot perceptual score between two pre-validated [`PixelFrame`]s (`0.0` = identical,
    /// lower is better).
    pub fn score(
        &self,
        reference: PixelFrame<'_>,
        distorted: PixelFrame<'_>,
        pulse: Option<&dyn how_far::Pulse>,
    ) -> ZensimCResult<f64> {
        let (_, _, sc, _) = extract_clean_core_v26_with_opt_map_in_color_space(
            reference.as_input(),
            distorted.as_input(),
            self.color_space,
            &self.model,
            None,
            self.max_threads,
            pulse,
        )?;
        if !sc.is_finite() {
            return Err(whereat::at(ZensimCError::NonFiniteInput));
        }
        Ok(sc)
    }

    /// One-shot perceptual score and 1:1 non-negative masked spatial error density map
    /// (`mean(map) == score`, length `width * height`).
    pub fn score_with_map(
        &self,
        reference: PixelFrame<'_>,
        distorted: PixelFrame<'_>,
        pulse: Option<&dyn how_far::Pulse>,
    ) -> ZensimCResult<(f64, Vec<f32>)> {
        let mw = self.effective_map_weights();
        let (_, _, sc, map) = extract_clean_core_v26_with_opt_map_in_color_space(
            reference.as_input(),
            distorted.as_input(),
            self.color_space,
            &self.model,
            Some(mw),
            self.max_threads,
            pulse,
        )?;
        if !sc.is_finite() {
            return Err(whereat::at(ZensimCError::NonFiniteInput));
        }
        Ok((sc, map))
    }

    /// Precompute a reusable warm reference for repeated candidate scoring and diffmaps.
    pub fn prepare_reference(
        &self,
        reference: PixelFrame<'_>,
        pulse: Option<&dyn how_far::Pulse>,
    ) -> ZensimCResult<ZensimCPreparedRef> {
        let plan = self.model.exec_plan();
        let (swd0, swd1, p8) = if let Some(ref pm) = self.patch_model {
            let pp = pm.exec_plan();
            (
                plan.swd_l0 || pp.swd_l0,
                plan.swd_l1 || pp.swd_l1,
                plan.p8_tex || pp.p8_tex,
            )
        } else {
            (plan.swd_l0, plan.swd_l1, plan.p8_tex)
        };
        let need_mad_l0_theta = (!self.model.is_patch16() && (plan.mad_mask & (1 << 0)) != 0)
            || (self.model.is_patch16()
                && (self.model.mad_zh_mask() & crate::c::v26_mad::MAD_ZH_HI_L0) != 0);
        let need_mad_lo_stats =
            !self.model.is_patch16() && (plan.mad_mask & ((1 << 4) | (1 << 5))) != 0;
        ZensimCPreparedRef::try_new_in_color_space_with_kernel_and_flags(
            reference.as_input(),
            self.color_space,
            self.model.l2_kernel_internal(),
            swd0,
            swd1,
            p8,
            need_mad_l0_theta,
            need_mad_lo_stats,
            plan.need_ref_ctx_extras,
            pulse,
        )
    }
}

const _: fn() = || {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<ZensimC>();
    assert_send_sync::<ZensimCEval>();
    assert_send_sync::<ZensimCModel>();
    assert_send_sync::<ZensimCPreparedRef>();
};
