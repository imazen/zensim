//! Pure safe-Rust Zensim-C perceptual metric (`quality-1`, `rdo-1`, `map-rdo-1`),
//! orientation-coherent masked 1:1 spatial error density map (`zensimc.diffmap`,
//! `mean(map) == score`), and strict zero-halo `16×16` incremental `PatchSession` /
//! `StagedPatchSession`.
//!
//! Unifies SDR (`sRGB`, `Display P3`), HDR (`DisplayP3-PQ16`, `BT.2020-PQ16`, linear nits),
//! and extended linear BT.709 into a single `0.000e+00` identity-invariant pipeline with
//! bit-exact runtime SIMD dispatch (`AVX-512` / `AVX2` / `NEON` / `WASM128` / scalar) and
//! deterministic optional `threads` (Rayon) strip parallelism.
//!
//! Never exposes `archmage`, `magetypes`, `magemath`, or `zenpixels-convert` across the public API.
//!
//! ## Quick start
//!
//! ```
//! use zensim::c::{PixelFrame, ZensimC, ZensimCResult};
//!
//! # fn run() -> ZensimCResult<()> {
//! let (w, h) = (16, 16);
//! let reference = vec![128u8; w * h * 3];
//! let distorted = vec![132u8; w * h * 3];
//! let metric = ZensimC::quality();
//! let jnd = metric.score(
//!     PixelFrame::srgb_u8(&reference, w, h)?,
//!     PixelFrame::srgb_u8(&distorted, w, h)?,
//!     None,
//! )?;
//! assert!(jnd >= 0.0);
//! # Ok(())
//! # }
//! # run().unwrap();
//! ```

// Exact color-matrix f32 constants and inner SIMD index loops are bit-pinned to training oracles.
#![allow(
    clippy::excessive_precision,
    clippy::needless_range_loop,
    clippy::type_complexity
)]

#[macro_use]
mod block_accum;
mod bin4_l2;
mod block_simd;
mod color;
mod color_space;
mod error;
mod features;
#[cfg(feature = "zenpsy")]
mod frame_view;
mod input;
mod metric;
mod model;
mod model_bin;
#[cfg(feature = "custom-models")]
mod model_parse;
#[cfg_attr(not(feature = "training"), allow(dead_code))]
mod patch16;
mod prepared;
mod pyramid;
mod spatial_map;
mod v26;
mod v26_mad;
#[cfg(feature = "zenpsy")]
mod zenpsy_adapter;

pub use error::{ZensimCError, ZensimCResult};
#[cfg(feature = "zenpsy")]
pub use frame_view::{MAP_KEY, SCORE_KEY, ZERO_AIC_SCORE_KEY};
pub use input::PixelFrame;
pub use metric::{ZensimC, ZensimCEval};
pub use model::{
    ENGINE_VERSION, ZensimCFeatureMask, ZensimCModel, ZensimCPreset, ZensimCScaleKind,
    ZensimCVersionId,
};
pub use prepared::ZensimCPreparedRef;
pub use spatial_map::ZensimCMapWeights;
#[cfg(feature = "zenpsy")]
pub use zenpsy_adapter::{ZensimCPatchSession, ZensimCPrepared};

/// Training/research API — requires `features = ["training"]`.
///
/// Exposes raw 234-feature extraction, internal color-space / L2 kernel selectors,
/// low-level `ImageInput` / `ZensimCPatch16Session`, and feature-name tables used for
/// model fitting and research parity checks.
#[cfg(feature = "training")]
pub mod training {
    pub use super::bin4_l2::CleanCoreL2Kernel;
    pub use super::color_space::CleanCoreColorSpace;
    pub use super::input::{ColorKind, ImageInput};
    pub use super::patch16::ZensimCPatch16Session;
    pub use super::pyramid::{
        extract_clean_core_v26, extract_clean_core_v26_in_color_space, extract_clean_core_v27,
    };
    pub use super::spatial_map::{
        extract_clean_core_with_map, extract_clean_core_with_map_in_color_space,
    };
    pub use super::v26::{
        D_CLEAN_V26, D_CLEAN_V26_EXTRA, D_REF_CTX, V26_EXTRA_FEATURE_NAMES, clean_v26_feature_names,
    };
}
