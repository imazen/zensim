# Changelog

[![commits since latest release](https://img.shields.io/github/commits-since/imazen/zensim/latest?style=flat-square)](https://github.com/imazen/zensim/releases)

## [Unreleased]

### QUEUED BREAKING CHANGES
- Profile A replicates the final pixel of odd rows and the final row of odd-height planes before each 2× downscale. Scores and maps can change when any pyramid level has an odd dimension. Profile B already uses this edge policy.
- zensim 0.3.0: the optional `zenpixels` feature now uses Zenpixels 0.6. Use `ZenpixelsSource::try_from_view` and `try_from_buf` with `PixelView` and `PixelBuf`.
- zensim 0.3.0: the preview profiles require `legacy-models`, off by default; their scores are unchanged (`aab05bd1`).
- zensim 0.3.0: remove the development-only `LegacyA` profile and its revision-1 372-feature MLP serving path (`7c2bf29c`, `788918cd`).
- zensim 0.3.0: `compute_hdr` feeds the cube-root front end at 203 cd/m²; HDR scores change (`0b596aa0`).
- zensim 0.3.0: research profiles `E` and `ECodec` are withdrawn; `ZensimProfile::B` (`zensim-b`, `RefMoments2`) ships as the fast `codec_target()` profile while `latest()` returns `A`.
<!-- Breaking changes that ship together in the next major (or minor for 0.x).
     Persist across patch releases. Only clear when the breaking release ships. -->
- zensim 0.3.0: `ZensimProfile::A` is the adopted general model (the earlier development `A` was renamed
  `LegacyA`, then removed before release); `latest()` returns `A`. Published 0.2.7 had only the
  two preview variants, whose scores remain unchanged by naming and feature gating. Default scores change (`38b16050`).
- zensim 0.3.0: `ZensimError` and `profile::ProfileParams` become `#[non_exhaustive]`; `ZensimError` gains variants.
- zensim 0.3.0: the 0.2.x linear profiles' scores shift by up to about 1.5e-2 (kernel fusion and summation order),
  and inputs smaller than 64 px are reflect-padded, which changes their scores.
- zensim 0.3.0: minimum Rust version 1.93.

### Serving improvements

#### zensim

- Borrow packed, strided, and banded Zenpixels 0.6 views (including `RGBF32_LINEAR`) zero-copy in `ZenpixelsSource`; explicitly reject custom CIE primaries, non-RGB color spaces, nonlinear `f32` layouts, and custom SDR `diffuse_white`.
- Eliminate per-call heap allocations in steady-state Zensim-B warm reference and borrowed-region `zenpsy::WarmReference::with_evaluation` (reusing a cached `BakeScorer` inside `ZensimScratch`, zero-alloc strip iteration, and zero-alloc `Source::new` finite scanning).
- Skip progress phase allocation for non-reporting callers while preserving stop checks; retain parallel A row conversion and reference downsampling.
- Report scoped row/strip/scale progress through `how-far` in native preparation and prepared scoring, including B parent-cache regions; preserve cancellation and timeout reasons.
- Adopt the pinned `zenpsy-testkit` contract and exhaustive progress/cancellation checks for the adapter.

- Bound borrowed-region SIMD tail loads, including spatial neighbors; right/bottom-edge regions retain parent reference planes without copying.
- Reject mismatched automatic HDR declarations and conflicting explicit HDR tags before decoding or identity shortcuts; untagged explicit HDR input remains supported.

- Add native independent-stride F32 RGB ingress for SDR and declared Linear/PQ/HLG HDR; packed score arithmetic is preserved.
- Add B parent-cache region evaluation with checked dyadic alignment, borrowed reference planes, and caller-owned scratch.
- Add opt-in `zenpsy-api` integration for A/B, owned preparation, B region borrowing, explicit diagnostics, and retained B diffmap lending.
- Use the explicit `mul_add_relaxed` SIMD spelling to preserve existing arithmetic with current magetypes deprecation checks.

- Accept strided planar input through the last visible pixel and reuse one warm B scratch strip for serial scoring.
- Reduce Rev7 source dispatch and use the canonical scalar kernel for incomplete SIMD edge groups.
- Add opt-in `GamutMapping::Preserve` for Display P3 and BT.2020 SDR input. Clipping remains the default.

## Workspace

- Keep feature-plan fixtures identical on 32-bit and 64-bit targets by computing
  their perturbation offsets in u64 (`b737a353`).
- Update locked rand to 0.9.3 (`1624535e`).

- CI's first run on the 0.3.0 line: generate the classification fixtures once and share them with the test jobs; keep test image pairs identical on 32-bit targets; silence dead code in feature permutations without AVX-512 or threads. Native scores are unchanged.

- Use the released zenpredict 0.2.0. Scores are byte-identical against the previous git pin on all 134,932 parity rows.

- Add the hand-run Pages workflow; the A explorer is live at https://imazen.github.io/zensim/.

- Complete the registered frozen-A assessment on all eight populations, with CLIC 2022 majority/soft-vote results and the failed KADID TERMINAL confirmation.

- The repository continues the published crates from 0.2.7; development history after 0.2.7 moved to
  [imazen/zensimx](https://github.com/imazen/zensimx) (2026-10-28).

## zensim

### Unreleased (0.3.0)

#### Added
- `docs/MODEL_A_REPORT.md`: how `A` computes a score, the trained network's shape, development process, evaluation and known limits (`588e38a7`).
- `ZensimProfile::A` (`zensim-a`, returned by `latest()`): the general-purpose model adopted on 2026-11-04, with
  full-resolution chroma inputs, trained with the human-rating legs narrowed to TID2013 and MDID
  and continued on the JPEG AIC-2026 public training set with rehearsal (`docs/PROFILES.md`).
- Canonical profile string parsing via `FromStr`, including `zensim-a` and `zensim-b`.
- `ZensimProfile::B` (`zensim-b`, returned by `ZensimProfile::codec_target()`): fast 288-input certified-monotone `RefMoments2` (`UltraFastRefUnifiedS4`) codec-tuning model (`weights/zensim_b_d1_2026-11-28.bin`, `8,293 B`) with `v4x`/`v4` AVX-512, `v3` AVX2, `neon` ARM64, `wasm128`, and `scalar` SIMD kernels, `WarmRefMoments2` cached-reference scoring (`1.484` `bc` blurs/px, `0`-ULP cold/warm/thread parity, zero-allocation `ZensimScratch` reuse), multi-scale `compute_with_diffmap` / `compute_with_ref_and_diffmap_linear_planar`, `203 cd/m²` cube-root `compute_hdr`, and `enough::Stop` cancellation (`docs/PROFILES.md`, `benchmarks/zensim_b_speed_2026-11-28.md`).
- `Zensim::with_max_pixels` / `max_pixels` and `ZensimError::ImageTooLarge`: a pixel-count cap for untrusted input.
- `Zensim::with_stop`, `ZensimError::Cancelled` and the `Stop`, `StopReason`, `Unstoppable` re-exports from `enough`.
- `ZensimError::ModelLoadFailed`, `ModelForwardFailed`, `UnsupportedPixelFormat`, `FeatureWeightsLengthMismatch`.
- `PrecomputedReference::width` / `height`; `try_score_from_features` (`training` feature).
- `Zensim::compute_hdr` and `HdrEncoding` (`Linear`, `Pq`, `Hlg`): HDR input in absolute display light through an anchored cube-root
  front end at 203 cd/m² and the revision-7 feature walk; features bit-identical to the research crate.

#### Performance
- Shrink `Rev5StripJob` horizontal-blur scratch to 256-column L1/L2 panels, skip unused streaming plane/fold buffers under `block_walk`, bound wide-frame strip queues, and enable `neon` + `wasm128` SIMD tiers on revision-7 `local11` and `l64` kernels (`benchmarks/a_16t_rss_and_neon_2026-11-25.md`): 16-thread 12 MP peak RSS drops 42–45% (`584 MiB → 329–341 MiB`), 16-thread `1024²` speeds up 1.89× on Arrow Lake AVX2 (`4.03 ms` on Ryzen 9 9950X3D AVX-512, `8.52 ms` on Apple M6 NEON), and all 135,625 split-parity rows remain bit-identical.

#### Changed
- Skip parallel streaming extraction below 36,864 pixels after existing small-image
  padding; scores are unchanged (`398578fc`).
- Share diffmap scoring and mask/sqrt/crop postprocessing across RGB and planar paths,
  preserving existing score and map bits. Extend revision-7 cross-path contracts to
  feature vectors, scratch reuse, SIMD dispatch, strided planes and map options.
- Remove obsolete research commentary from the extraction and scoring code.
- Remove the constant transducer channel gate after auditing profile, cached, and training paths.
- Fold revision-1 defaults in legacy kernels; canonical kernels retain explicit per-call revisions.
- Remove empty research feature families and their unused planner and accumulator code.
- Remove unused free-feature accumulators. Single-slot MSE plans use the same kernels as full plans,
  and private feature-selection flags survive plan-to-toggle conversion.
- Cut from the research repository imazen/zensimx on 2026-10-28; every kept profile scores bit-identically to it on
  the split parity run (`docs/PROFILES.md`).
- Inputs below 64 px in either dimension are reflect-padded and scored; only empty images are rejected (0.2.7
  rejected images smaller than 8×8).
- New dependencies: `zenpredict` 0.2 (model runtime), `enough` 0.4 (cancellation), `libm`. `archmage` / `magetypes`
  0.9.30.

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

- Adopt zensim 0.3.0 and its default A scoring model; public error types now come
  from zensim 0.3.0. The pending 0.4.0 release is a breaking update from the
  published 0.3.1.
- Declare minimum Rust 1.93, which zensim 0.3.0 and zenpredict 0.2.0 already require.

### Unreleased (0.4.0)

Semver-breaking bump because `MontageOptions` is now `#[non_exhaustive]`.
Out-of-crate callers can no longer use struct-literal construction at all
(with or without `..Default::default()` — the Rust language disallows both
on non-exhaustive structs). Migrate to the `Default` + direct-field-assign
pattern; the fields stay public:

```rust
// Before (0.3.x):
let opts = MontageOptions { amplification: 50, ..Default::default() };

// After (0.4.0):
let mut opts = MontageOptions::default();
opts.amplification = 50;
```

This trade lets us add new option fields in subsequent patch releases
without semver breaks.

### Added
- `MontageOptions::expected_label` and `actual_label` allow overriding the
  default `"EXPECTED"` / `"ACTUAL"` panel headers — useful for A/B
  comparisons where that framing doesn't fit (e.g. `"ORIG"` / `"DEFAULT"`)
  (`c1e2c38`).
- `MontageOptions::show_spatial_heatmap` opt-out for A/B comparisons over
  lossy encodings, where every region has full-magnitude differences and
  the 3×3 heatmap strip is uniformly red (`17f55e4`).

### Changed
- `MontageOptions` is now `#[non_exhaustive]`. Subsequent field additions
  will be additive (no further semver breaks). Callers must switch from
  struct-literal construction to `Default::default()` + field assignment.
