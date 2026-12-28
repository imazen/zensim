# Changelog

[![commits since latest release](https://img.shields.io/github/commits-since/imazen/zensim/latest?style=flat-square)](https://github.com/imazen/zensim/releases)

## [Unreleased]

### QUEUED BREAKING CHANGES
<!-- Breaking changes that ship together in the next major (or minor for 0.x).
     Persist across patch releases. Only clear when the breaking release ships. -->

## Workspace

- Keep feature-plan fixtures identical on 32-bit and 64-bit targets by computing
  their perturbation offsets in `u64` (`b737a353`).
- CI on the 0.3.0 line: generate classification fixtures once and share across test
  jobs; keep test image pairs identical on 32-bit targets; remove macOS Intel runner
  from `release-tools.yml`; add private-fork owner guards across workflows.
- Switch `zenpredict` to crates.io `0.2.0` (byte-identical on all 134,932 parity rows)
  and `zenhash` dev-dependency to crates.io `0.1.0`; update locked `rand` to `0.9.3` (`1624535e`).
- Add the hand-run Pages workflow; the A explorer is live at https://imazen.github.io/zensim/.
- Complete the registered frozen-A assessment on all eight populations, with CLIC 2022
  majority/soft-vote results and the failed KADID TERMINAL confirmation.
- The repository continues the published crates from 0.2.7; development history after
  0.2.7 moved to [imazen/zensimx](https://github.com/imazen/zensimx) (2026-10-28).

## zensim

### [0.3.0] - Unreleased

#### Breaking Changes & Migration
- **New default model (`ZensimProfile::A`):** `ZensimProfile::latest()` now returns `A` (`zensim-a`), and `ZensimProfile::codec_target()` returns `B` (`zensim-b`, `RefMoments2`). Default scores change vs `0.2.7` (`38b16050`).
- **Legacy profiles gated:** The 0.1/0.2 linear preview profiles now require the opt-in `legacy-models` feature (off by default); their scores shift by up to ~1.5e-2 from kernel fusion/summation order and reflect-padding below 64 px (`aab05bd1`). Development profiles `LegacyA`, `E`, and `ECodec` are removed (`7c2bf29c`, `788918cd`).
- **Removed `ZensimResult::{approx_ssim2, approx_dssim, approx_butteraugli}`:** These power-law helpers assumed `PreviewV0_2`'s linear distance in `raw_distance()` and produced inverted values on bake-scored profiles `A` and `B` (`#4`). Use `zensim::mapping::{zensim_to_ssim2, zensim_to_dssim, zensim_to_butteraugli}` on `result.score()` instead.
- **Zenpixels 0.6 migration:** The optional `zenpixels` feature now targets `zenpixels 0.6`. Migrate to `ZenpixelsSource::try_from_view` and `try_from_buf` with `PixelView` and `PixelBuf`.
- **Non-exhaustive API types:** `ZensimError` and `profile::ProfileParams` are now `#[non_exhaustive]`; `ZensimError` adds structured variants (`ImageTooLarge`, `Cancelled`, `ModelLoadFailed`, `ModelForwardFailed`, `UnsupportedPixelFormat`, `FeatureWeightsLengthMismatch`).
- **Pyramid edges & HDR front end:** Profile A replicates the final pixel/row on odd-dimension 2× downscales (matching Profile B), inputs smaller than 64 px in either dimension are reflect-padded instead of rejecting `<8×8` (only empty images error), and `compute_hdr` uses the anchored 203 cd/m² cube-root front end (`0b596aa0`).
- **`training` feature:** Removed `extended_features` and `extended_masking_strength` fields from `ZensimConfig`.
- **MSRV:** Minimum supported Rust version is now **1.93.0**.

#### Added
- `ZensimProfile::A` (`zensim-a`, `latest()`): general-purpose monotone MLP model (`weights/rev7_mix_h128_2026-11-03.bin`, `docs/PROFILES.md`, `docs/MODEL_A_REPORT.md` `588e38a7`).
- `ZensimProfile::B` (`zensim-b`, `codec_target()`): fast 288-input certified-monotone `RefMoments2` codec-tuning model (`weights/zensim_b_d1_2026-11-28.bin`, 8,293 B) with `v4x`/`v4`/`v3`/`neon`/`wasm128`/`scalar` SIMD kernels, `WarmRefMoments2` cached-reference scoring (`1.484` `bc` blurs/px, 0-ULP cold/warm/thread parity, zero-allocation `ZensimScratch` reuse), multi-scale `compute_with_diffmap`, `203 cd/m²` `compute_hdr`, and cancellation.
- Opt-in `zenpsy` feature (`zenpsy-api 0.1.3`):
  - `ZenpsyMetric` and `ZenpsyReference` warm-reference scoring (`score` and concurrent `score_shared`), explicit `zensim` + `zensim.distance` scalar metadata, and closed-form CPU/memory resource planning across Profile A and B (`#23`).
  - Incremental `PatchSession` and `StagedPatchSession` on `ZensimProfile::B` (`supports_patch_session()` returns `true` on B and `false` on A) for zero-allocation multi-candidate block RDO, plus borrowed B regions (`region_alignment_pixels() == Some(8)`) (`#29`).
  - RDO diffmap presets (`ZenpsyMetric::for_rdo`), directional A maps (`detail_loss`, `artifact`), map-only `skip_scores` evaluation, `preferred_input_format` hints (`SrgbU8Packed` on SDR), and full SDR/HDR RGB16, RGBF32, and opaque 4-channel ingress (`#26`, `#29`).
- `StridedPlanar`: native independent-stride `f32` RGB ingress for SDR linear light and declared Linear/PQ/HLG HDR with bit-exact parity vs packed paths.
- `Zensim::compute_hdr` and `HdrEncoding` (`Linear`, `Pq`, `Hlg`): absolute-light HDR scoring at 203 cd/m² SDR white; rejects mismatched automatic/explicit HDR tags before decoding.
- `GamutMapping::Preserve` opt-in for Display P3 and BT.2020 SDR input (clipping remains default).
- `how-far` scoped row/strip/scale progress reporting across preparation, scoring, and B regions, preserving cancellation/timeout reasons.
- `Zensim::with_max_pixels` / `max_pixels`, `Zensim::with_stop` (+ `enough::{Stop, StopReason, Unstoppable}` re-exports), canonical profile `FromStr` (`zensim-a`, `zensim-b`), `PrecomputedReference::{width, height}`, and `try_score_from_features` (`training`).

#### Performance
- Shrink `Rev5StripJob` horizontal-blur scratch to 256-column L1/L2 panels, skip unused streaming plane/fold buffers under `block_walk`, bound wide-frame strip queues, and enable `neon` + `wasm128` SIMD tiers on revision-7 `local11` and `l64` kernels (`benchmarks/a_16t_rss_and_neon_2026-11-25.md`): 16-thread 12 MP peak RSS drops 42–45% (`584 MiB → 329–341 MiB`), 16-thread `1024²` speeds up 1.89× on Arrow Lake AVX2 (`4.03 ms` on Ryzen 9 9950X3D AVX-512, `8.52 ms` on Apple M6 NEON), and all 135,625 split-parity rows remain bit-identical.
- Zero-copy `ZenpixelsSource` borrowing for packed, strided, and banded Zenpixels 0.6 views (including `RGBF32_LINEAR`).
- Zero steady-state heap allocations in Zensim-B warm reference and borrowed-region `zenpsy::WarmReference::with_evaluation` (reusing a cached `BakeScorer` inside `ZensimScratch`, stack strip iteration, and zero-alloc finite scanning).
- Skip progress phase allocation for non-reporting callers and skip parallel streaming extraction below 36,864 pixels (`398578fc`).

#### Changed
- Share diffmap scoring and mask/sqrt/crop postprocessing across RGB and planar paths; bound borrowed-region SIMD tail loads so edge regions borrow parent reference planes without copying.
- Use `mul_add_relaxed` SIMD spelling for `magetypes 0.9.33`, clean up scalar `wasm32` unused-SIMD warnings, and package badge-free `README.crates.md`.
- Remove obsolete research feature families, flags, and commentary after cutting from `imazen/zensimx` (bit-identical to research on split parity).
- Dependencies: `zenpredict 0.2`, `enough 0.4`, `how-far 0.1`, `libm 0.2`, `archmage`/`magetypes 0.9.33`, `linear-srgb 0.7.1` (`#28`), optional `zenpixels 0.6` and `zenpsy-api 0.1.3`.

#### Fixed
- Recover usable state after lock poisoning via `PoisonError::into_inner` across `DEALLOC_THREAD`, cached profile/bake metadata `RwLock`s, and `feature_v2_blocks` (`#24`).

### [0.2.7] - 2026-04-27

### Added
- `ZensimScratch` reusable scratch buffer and `Zensim::compute_with_ref_into` for zero-allocation encoder loops with a precomputed reference (`71cb95c`).

### Changed
- Color conversion now uses magetypes `cbrt_midp` instead of the scalar-bounce + 2-iteration Halley path; score values shift by at most ~1e-2 absolute / ~2e-4 relative — downstream consumers tracking exact numeric scores should rebase their expectations (`0038bc3`).
- Bump archmage/magetypes minimums to 0.9.23 and switch the blur kernel to the two-block tier-natural-width pattern (`9a9f457`, `b88911d`).
- Bump `zenpixels` and `zenpixels-convert` minimums to 0.2.10 (`6836df6`).

### Fixed
- Cross-platform golden scores rebased to track the `cbrt_midp` swap so ARM, WASM, and AVX-512 tiers stay locked (`b3f7006`).
- `images_byte_identical` short-circuit now also requires matching color primaries, alpha mode, and pixel format before short-circuiting to score=100. Previously two byte-identical buffers labeled with different `ColorPrimaries` (e.g. BT.2020 vs sRGB) were collapsed to "identical" even though their actual displayed colors differ.

### Performance
- Multi-scale diffmap upsample fused into a single power-of-two pass: `diffmap_minimal` ≈ -7.7%, score bit-identical (`c2dd26a`).
- `PrecomputedReference::new` allocates all scales up front and downscales out-of-place: precompute ≈ -65% to -70% at 1080p / 4K (`05146dc`).
- Diffmap masking loop split with hoisted `inv_count` and reciprocal-multiply: `diffmap_full` ≈ -7.5% (`34648b8`).
- Synchronous drop path for small working sets reduces streaming-mode overhead on tiny inputs (`c9cf0ca`).
- Hand-tuned f32x8 v3 path for `downscale_2x_into` (`741bc0e`).

## zensim-regress

### [0.4.0] - Unreleased

#### Breaking Changes & Migration
- Adopt `zensim 0.3.0` and its default `A` scoring model; re-exported / referenced error types come from `zensim 0.3.0`.
- `MontageOptions` is now `#[non_exhaustive]`. Out-of-crate callers can no longer use struct-literal construction (with or without `..Default::default()`). Migrate to `Default::default()` + direct field assignment (fields remain public):

```rust
// Before (0.3.x):
let opts = MontageOptions { amplification: 50, ..Default::default() };

// After (0.4.0):
let mut opts = MontageOptions::default();
opts.amplification = 50;
```

- Declare minimum Rust version **1.93.0** (matching `zensim 0.3.0` and `zenpredict 0.2.0`).

#### Added
- `MontageOptions::expected_label` and `actual_label` allow overriding the default `"EXPECTED"` / `"ACTUAL"` panel headers (e.g. `"ORIG"` / `"DEFAULT"` for A/B comparisons) (`c1e2c38`).
- `MontageOptions::show_spatial_heatmap` opt-out for A/B comparisons over lossy encodings where the 3×3 heatmap strip is uniformly red (`17f55e4`).

#### Changed
- Exclude `tests/`, `examples/`, `benches/`, and `docs/` from the published `.crate` tarball and fix redundant explicit intra-doc links under `RUSTDOCFLAGS="-D warnings"`.

#### Fixed
- Recover `ManifestWriter` and `ManifestDir` mutexes after lock poisoning via `PoisonError::into_inner` instead of silently dropping manifest entries (`#24`).
