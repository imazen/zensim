# Profiles: models, training data and evaluation

Each `ZensimProfile` names a model embedded in the crate. The tables below map every profile
to its bake file and to the research record it came from. The research history (training
runs, evaluation panels, ablations) lives in [imazen/zensimx](https://github.com/imazen/zensimx);
the record for the revision-7 models is
[`benchmarks/byconstruction_2026-10-22.md`](https://github.com/imazen/zensimx/blob/main/benchmarks/byconstruction_2026-10-22.md).

| Public profile | Research / development name | Status |
|---|---|---|
| `A` (`zensim-a`) | research `F`, `mixF3` (zensimx adoption record, 2026-11-04) | Adopted general model; `latest()` |
| `B` (`zensim-b`) | `RefMoments2` / `ultrafast-D1` (2026-11-28) | Adopted fast codec-target model; `codec_target()` |

The published 0.2.7 API had only `PreviewV0_1` and `PreviewV0_2`; neither is renamed.
Research names stay unchanged.

| Profile | Bake | SHA-256 | Features |
|---|---|---|---|
| `A` | `weights/rev7_mix_h128_2026-11-03.bin` | `d5e2a56db35c32620d9f9d9c19ba3bc78bd8fea2b8cd933cde8447428d85e62a` | 492 revision-7 damage features (with full-resolution chroma) + 492 fragility products |
| `B` | `weights/zensim_b_d1_2026-11-28.bin` | `f3af0b7bc11a8e10773a32ff8de553ea8495398f94ef4c50ca4b2acde8369af6` | 144 `RefMoments2` damage features + 144 scale-fragility products (`288` `fx2` inputs) |

The revision-7 research models `E` and `ECodec` stay in [imazen/zensimx](https://github.com/imazen/zensimx) and are not published.

The 0.1/0.2 linear models are available with the `legacy-models` feature. Extraction
changes in 0.3 can shift their scores; see the [changelog](../CHANGELOG.md).

## The adopted mix (`A`)

How it computes a score, what the trained network turned out to be, the development process and the
full evaluation: [MODEL_A_REPORT.md](MODEL_A_REPORT.md).

**What it is.** `A` (research profile `F`, recipe `mixF3`, "the TID2013 + MDID mix on F3's recipe")
is a monotone network over 492 revision-7 damage features, including full-resolution chroma,
and 492 fragility products. Its 128 hidden units feed 32 tied max-pairs and a calibrated
monotone output spline. The derived-input declaration `fx2` is embedded in the bake. Its base fit keeps the SafeSyn and CID22 SSIMULACRA2 legs, the coverage pool, BAPPS and the
chroma-teacher leg of the round-3 recipe and narrows the human-rating legs to TID2013's training
split and MDID, which share the recipe's MOS weight equally; PIPAL, LIVE-MD, CID:IQ, CID:OA,
IRCCyN/IVC and Colourlab are not trained on. It was then continued for 60 epochs on the JPEG AIC-2026
public training set (group weight 256, 76.25 percent of continuation sampling attempts before skipped
pairs) with the base legs rehearsed; the checkpoint after epoch 59 ships (seed 0 of three; the other seeds agree on every
evaluation within their intervals). The owner adopted it on 2026-11-04 after the E36 candidate
comparison (zensimx `benchmarks/e36_subset_test_2026-11-01.md`). The complete recipe, with every
command, trainer build and hash, is `recipes/MixF3-s0.json` and `docs/RECIPE_MIXF3.md` in the private
training repository, where it replays in the release sandbox.

**Evaluation.** Frozen held-out references, read after model selection. MDID
contributed different references to `A`'s training; the other eight collections were not trained
on.

| Dataset | `A` | SSIMULACRA2 | Butteraugli (3-norm) |
|---|---:|---:|---:|
| CID:IQ | 0.868 | 0.757 | 0.592 |
| CID:OA | 0.911 | 0.847 | 0.577 |
| Colourlab | 0.735 | 0.604 | 0.373 |
| IQA-ODI | 0.867 | 0.854 | 0.806 |
| IRCCyN/IVC | 0.919 | 0.949 | 0.912 |
| LIVE-MD | 0.902 | 0.913 | 0.827 |
| MDID | 0.927 | 0.787 | 0.572 |
| NITS-IQA | 0.734 | 0.777 | 0.706 |
| VCL@FER | 0.950 | 0.945 | 0.877 |

Two-alternative agreement with human choices: FG-IQA `A` 0.757, PieAPP 0.583.
On CLIC 2021's validation questions (learned-codec pairs, read once as a confirmation) `A` agrees
with the raters on 0.642 at the shipped seed (0.644 over three seeds), SSIMULACRA2 on 0.626 and butteraugli's 3-norm on 0.606. One
case of the label-free map-steering gate (an 8-pixel map-rank case on a text screenshot) scores 0.69
against its 0.70 bar; the JPEG XL loop shows no byte cost from it.

**Bake preparation.** The shipped file is the evaluated seed-0 artifact (packed bake SHA-256
`185f43f7…`) with the training-provenance and sampler-statistics entries removed; SHA-256 `d5e2a56d…`. The stripped
copy scored identically on all 1,386 surface and pair rows of the split parity run of 2026-11-04.

## The fast codec-target model (`B`)

**What it is.** `B` (`zensim-b`, returned by `ZensimProfile::codec_target()`) pairs the 4-scale
streaming `RefMoments2` (`UltraFastRefUnifiedS4`) extractor with an `8.1 KB` (`8,293 B`)
certified-monotone ZNPR v3 MLP and a 21-knot PCHIP output calibration spline anchored to exact
`100.0` identity (`fx2` layout: `144` base damage features + `144` scale-fragility products =
`288` inputs). On scales `0..1`, `B` runs a luma-only (`Y`) 2-moment `[ac, bc]` `11×11`
reflect-101 box ring (`0` second-moment `x²` blurs, `0` `sqrt`) plus a zero-ring cross-channel
luma-masked (`k_y = 2.0`) `2×2` Walsh-Hadamard / Haar `(HV, D)` chroma extractor on `X, B` fused
into the `2×2` downsample; on coarse scales `2..3`, it runs a 3-channel `X, Y, B` 2-moment box
ring. It was trained on the `mixF3` multi-corpus recipe (SafeSyn + CID22 teacher + BAPPS +
TID2013/MDID human legs + codec rehearsal) without reading any held-out benchmark split.

**Cached-reference encoder loops.** `Zensim::precompute_reference` (and
`precompute_reference_linear_planar`) builds a dedicated `WarmRefMoments2` cache storing
reference `[ac]` means, `sa_proxy`, and scales `0..1` Haar `(ha, va, da, ymask)` planes without
allocating `A`'s pyramid planes. Subsequent `compute_with_ref` / `compute_with_ref_into` calls run
only `1.484` `bc` blurs per pixel (`0`-ULP bit-identical to cold `compute` and across thread
counts), reusing `ZensimScratch` across candidate iterations with zero steady-state heap
allocations. Multi-scale steering maps (`compute_with_diffmap`, `compute_with_ref_and_diffmap`,
`compute_with_ref_and_diffmap_linear_planar`) and anchored `203 cd/m²` cube-root `compute_hdr`
are supported across all hardware SIMD tiers (`v4x`/`v4` AVX-512, `v3` AVX2, `neon` ARM64,
`wasm128`, and `scalar`).

**Codec-dial verification.** Across multi-codec quality ladders (`JPEG`, `WebP`, `JPEG XL`,
`AVIF`), `B` achieves `2.45%` rate-ladder inversions (vs `2.56%` for `A`), `144 / 144` (`100%`)
monotone near-identity step probes (`q90→q95→q98→q100`), and `0.43` / `0.30` `SSIMULACRA2` error
in 3-step secant quality-targeting loops on `JPEG XL` / `AVIF` (vs `0.46` / `0.32` for `A`), at a
fraction of `A`'s latency and working-set memory (`benchmarks/zensim_b_speed_2026-11-28.md`).

## SDR color scope

The SDR path converts Display P3 or BT.2020 linear RGB to linear sRGB and then
clamps each component to `[0,1]`. This assumes a clipped sRGB display rendition;
it can erase differences between distinct out-of-sRGB colors. The matrix
conversion itself does not require that clamp. These scores therefore do not
establish general wide-gamut fidelity.

Primaries and transfer functions are separate: selecting `Bt2020` with an
`Srgb8*` pixel format still uses sRGB linearization. Supply correctly linearized
float pixels when the source uses another transfer function. This fixes the
transfer interpretation but does not remove the SDR gamut clamp. The HDR path
below preserves extended RGB values through the primaries conversion; its
continuity tests are not human wide-gamut validation.

## HDR input

`Zensim::compute_hdr(source, distorted, encoding)` scores HDR pairs. `HdrEncoding::Linear`
takes `LinearF32Rgba` pixels in absolute cd/m². `Pq { peak_nits }` and
`Hlg { peak_nits, ambient_lux }` take 16-bit or float code values and decode them through
the declared display model. Declared primaries are converted without clipping absolute light.

The fixed front end divides linear nits by **203 cd/m²** (BT.2408 reference white,
also the Ultra HDR SDR-base convention), then uses the SDR cube-root XYB opsin without
clipping values above 1.0. There is no public white-point or front-end knob.
An SDR image shown as HDR at that white therefore follows the same feature arithmetic,
with small floating-point differences from linearizing and rescaling the input.

The [research continuity record](https://github.com/imazen/zensimx/blob/41ea3ecfc0da147e2b4525b3225f52ea3dc44c6a/benchmarks/hc1_continuity_2026-11-04.tsv)
reports a maximum absolute SDR/HDR score gap of **0.0003** for the adopted seed-0 model
on its 24-pair PNG panel. The public test checks 14 synthetic SDR pairs in both thread
modes (28 comparisons), with a measured maximum gap of **0.00055716912091697** and an
asserted bound of **1e-3 per comparison**. This is continuity evidence, not an HDR
accuracy claim: `A` was fitted to SDR content. PU21-era HDR numbers in older records
describe a different front end and do not apply to this public HDR path.

All **166** existing HDR fixture cases reproduce the research `BakeScorer`'s anchored
cube-root scores bit for bit: linear, PQ and HLG; sRGB and BT.2020 primaries; packed
and padded rows; float and 16-bit containers; both thread modes. The fixtures include
identity and nonidentity pairs. See [golden values](../zensim/tests/fixtures/hdr_a_cube_root_203.tsv)
and [reference source and commands](../benchmarks/hdr_cube_root_203_reference_2026-11-04.md).

`A` uses serial streaming extraction below 36,864 pixels after the existing padding
of small images, even when parallel execution is enabled; scores are unchanged.

## Parity with the research crate

For public `A` (research `F` / `mixF3`), run the research `split_parity_golden` example with
`--public-a` and the adopted bake as its general model. This selects A's 156-weight
linear-helper projection and the anchored cube-root HDR front end. Set
`ZENSIM_POW_FORM=libm` to match the public crate's legacy score mapping. Use
`ZENSIM_FORMULA_REV=7` for A/HDR rows and a separate revision-1 run for preview and
linear-configuration rows. The first bake's reference label is `E`; relabel it `A`.
Preview names stay unchanged; exclude research-only profiles, the `bake_scorer`
surface and the removed extended/masked/IW configuration knobs. The research
`a-parallel-gate-parity` recipe checks complete matching row sets and requires an
empty diff. `just profile-split-parity` runs this crate's half of the check.

The crate was cut from imazen/zensimx on 2026-10-28. `examples/split_parity_check.rs` prints the
score, raw distance and a hash of the features and diffmaps for 231 generated image pairs,
every profile and every scoring entry point; zensimx's `split_parity_golden` example prints the
same lines. The expanded gate on 2026-10-28 checked 25,179 rows: 25,175 were
identical, four had prelisted score differences, and none had unexpected differences
or missing golden rows. The four exceptions are E/ECodec `compute_all_features`
scores whose research reference used a process-wide revision pin; their feature
hashes match. The exception list and golden data were unchanged by this audit.
`tests/profiles.rs` retains profile score goldens.

### Zensim B map sync

The stock B map path shares its bake, blend, and covered numerical contract with
the research crate. Use paired PRs for changes to shared map behavior and link
the corresponding commits. Keep research variants under their research features.

Run `just profile-b-map-sync ../zensimx` against current branch checkouts before
merging a shared map change. The manually dispatched CI runs the same check
against research `main` before release. It compares the stock blend and dispatch
exactly and checks the reviewed blob pairs in [the source ledger](b-map-sync.tsv).
Changes to any of the five files require a review even when their shared
blend is identical. The ledger check uses content IDs so rebases and squashes
preserve the review when the file contents agree.

For a ledger update, review the two source diffs and run bit-for-bit comparisons
on the same host with the same feature and thread settings. Include an odd,
strided image with clipped coarse cells and compare the score and every map
pixel. Record the two revisions, witness dimensions, and exact results in the
serving PR. Then regenerate the reviewed ledger.

```sh
bash scripts/check_b_map_sync.sh ../zensimx --print > docs/b-map-sync.tsv
```

The initial review compares the public B branch with research
[`c5c8f1f76`](https://github.com/imazen/zensimx/commit/c5c8f1f7607189e773b99ebf91f3b1cba724ff0b).
Both use the same B bake, stock blend, strided planar input contract, serial
scratch policy and kernel feature gates. The signed linear and score-sensitivity
maps remain available through the research features.

## Pyramid edges and SDR gamut

Profiles A and B downscale each axis to its ceiling half, pairing a final odd
sample with a replica of that sample. For example, 257×193 becomes 129×97, then 65×49,
then 33×25. Profile A's score and map can change when an intermediate scale is
odd. Its small-image reflection step retains the existing input-size policy.
The research A comparison predates this geometry change, so the serving goldens
record the affected SDR cases and the HDR edge overrides separately.

Wide-gamut SDR conversion defaults to `GamutMapping::Clip`. Use
`StridedBytes::with_gamut_mapping(GamutMapping::Preserve)` to retain out-of-range
linear RGB after converting Display P3 or BT.2020 primaries. Scores for this
opt-in path can expose clipping introduced by a codec. The numerical calibration
of the shipped models used clipped SDR input.

### Historical public-name rename parity (2026-11-04)

Before the research-only profiles were withdrawn, on the Ryzen 9 9950X3D all 70 profile/pair score values were bit-identical before
and after the public-name change: 14 each for adopted `A` (formerly `F`), `LegacyA`
(formerly development `A`), `E`, `ECodec` and `PreviewV0_2`. The committed 70 historical
golden constants were not changed. The revision-1 historical goldens already use
a rounding tolerance: on this machine two legacy and thirteen preview values
differ from those reference bits both before and after the rename. This check
compares the two builds on the same host, retaining the historical test contract.

[Per-case score bits](../benchmarks/profile_rename_parity_2026-11-04.tsv) and
[commands and source identities](../benchmarks/profile_rename_parity_2026-11-04.md).
The research crate was not run for this naming-only check.

### Withdrawal parity (2026-11-04)

Removing the two research-only variants and selecting `A` for `codec_target()` left
all 56 checked SDR scores bit-identical: 14 cases each for `A`, `LegacyA`,
`PreviewV0_1` and `PreviewV0_2`, compared with a frozen export of `d97076e1` on the
same Ryzen 9 9950X3D. The same 56 values also remain bit-identical after the
HDR cube-root port. [Per-case score bits](../benchmarks/public_profiles_withdrawal_2026-11-04.tsv).
All 42 retained historical score constants are unchanged. The revision-7 cross-path,
HDR and profile checks passed (2, 2 and 8 tests respectively).

### Optional preview models

`legacy-models` enables `PreviewV0_1` (`zensim-preview-v0.1`) and `PreviewV0_2`
(`zensim-preview-v0.2`), their 228-weight linear scorer and golden tests. `training`
also enables this feature because its custom-configuration entry points use the
linear scorer. The coefficients are inline Rust arrays, not external weight files.
A's steering maps retain their shared 156-coefficient projection independently;
the default build contains no preview variant or 228-weight scoring vector.

A's feature IDs retain the retired f228–f371 gap; those slots are uncomputable,
not renumbered. The v47 alpha/tanh head and revision-1 masked/IW extraction are
removed. A still uses the shared PCHIP evaluator, and its revision-7 masked/IW
features are separate definitions that remain unchanged. `zensim-regress` already
selects `latest()`, so it continues to use A with either feature configuration.

### Final public line and removal parity (2026-11-04)

A is the only default profile; the two previews require `legacy-models`.
Removing the development LegacyA model and gating the previews preserve all
42 retained same-host SDR scores: 14 for A and 14 for each preview. Default and
preview-enabled builds reproduce the frozen Phase 2 values bit for bit.
All 166 HDR reference cases remain bit-identical. The old LegacyA cross-path
bug closes with removal of that model; the historical preview findings remain
recorded separately.

[Per-case SDR comparison](../benchmarks/profile_a_phase3_parity_2026-11-04.tsv),
[validation, removal counts and artifact pointer](../benchmarks/profile_a_phase3_2026-11-04.pointer.md).

## Strided planar and prepared HDR input

`StridedPlanar::new([red, green, blue], width, height, [r_stride, g_stride,
b_stride], primaries)` borrows three F32 planes. Strides count samples and can
vary independently; the final row needs only its active samples. Padding is
never converted. The regular `precompute_reference`, `compute_with_ref_into`,
and `compute_with_ref_and_diffmap` methods accept this `ImageSource` directly.
B reads the planes through its native row front end without an RGBA packing
buffer. SDR values are linear light; `.with_hdr(HdrEncoding::...)` explicitly
selects absolute linear nits, PQ, or HLG and the associated display conditions.
Automatic pairs must have matching HDR declarations, including display
parameters; mixed SDR/HDR pairs are refused in either order. Explicit
`compute_hdr` continues to accept untagged packed inputs, but any declared tag
must match its supplied encoding.
Both A and B preserve the established packed front-end arithmetic, including
HDR light above SDR white. Existing packed sources continue to work.

## Borrowed B regions

`compute_region_with_ref_into(&parent, (x, y, width, height), &candidate,
&mut scratch)` evaluates a region from a B `PrecomputedReference`. Origins must
be divisible by eight. Extents must also be divisible by eight unless they
reach a parent edge; both dimensions must be at least eight. Invalid phase,
overflow, bounds, and candidate dimensions return errors.

A region borrows the parent luma pixels, box means, susceptibility proxies,
coarse RGB planes, and Haar coefficients at each dyadic origin. It performs
zero reference preparation and allocates no persistent crop reference planes.
Each caller owns its candidate scratch; independent calls can share an
immutable parent across threads. Source pixels may be changed or dropped as
soon as preparation completes.

Reference neighborhoods and fragility normalization retain parent context.
Reference color totals come from a small parent-owned summed-area table on the
8×8 lattice, so mean offsets use the actual region. Candidate neighborhoods
reflect at region edges. These
semantics deliberately differ from preparing a fresh crop, particularly near
boundaries and when the crop's texture differs from the whole reference.
A does not expose this B-specific parent-moment region operation.

## zenpsy-api integration

The opt-in `zenpsy` feature (`zenpsy-api 0.1.3`) implements `Metric` and
`PrepareReference` on `Zensim` for SDR input. `zenpsy::ZenpsyMetric` defaults
to B and also supports A; its `.with_hdr(encoding)` configures explicit HDR
display conditions and `.for_rdo(profile)` selects the RDO diffmap preset.
It accepts packed sRGB (`RGB8`, `RGB16`, `RGBF32`, opaque `RGBA8`/`BGRA8`/`RGBA16`,
`RGBX8`/`BGRX8`), packed linear `RGBF32`, and independently-strided planar `F32`
RGB in sRGB, Display P3, or BT.2020 primaries. `preferred_input_format()`
reports `SrgbU8Packed` for SDR, `LinearRgbF32Packed` for linear HDR (absolute
nits), and `Unspecified` for PQ/HLG. HDR transfer tags must match the explicit
configuration; linear HDR refuses relative diffuse-white metadata; HLG input
must be scene code values. Unsupported layouts, non-finite active samples,
non-opaque alpha, narrow range, YCbCr matrices, and pending orientation are
refused.

Prepared references (`ZenpsyReference`) own their caches, retain no caller
pixels or controls, and implement both mutable `evaluate` and concurrent
`&self` `evaluate_shared` (checked callers use `prepare_reference`, then
`score` or `score_shared`). `PrepareRegion` borrows B's parent-cache views
with `region_alignment_pixels() == Some(8)` (minimum `8×8`, with partial
right/bottom frame-edge tiles allowed; misaligned rectangles fail with
`ErrorKind::InvalidInput`, and A returns `UnsupportedRequest`).

Profile B also implements `PreparePatchSession` (`supports_patch_session()` is
`true` on B and `false` on A, with `patch_halo_pixels() == Some(48)`) and
`StagedPatchSession` (`as_staged` / `as_staged_mut`) on `ZenpsyPatchSession`
so encoder loops can compare multiple block candidates and commit the winner
without recomputing or allocating in steady state.

The adapter honors `Zensim::with_parallel` and `EvalOpts::with_max_threads`
(falling back to serial execution when capped to 1 thread), plus operation-local
cancellation and pixel limits. Scalar keys emitted are `zensim` (primary
`Psychophysical` 0–100 score, higher is better, perfect `100.0`) and
`zensim.distance` (`((100 - score).max(0) / 18)^(1/0.7)`, lower is better,
perfect `0.0`, declared `LinearEnergy` so `rdo_score()` selects the uncompressed
monotone rescaling). Diagnostic maps are off by default: `zensim.diffmap`
(`MapNormalization::Density`, `SpatialPooling::Mean`) on A and B, plus
`detail_loss` and `artifact` on A, with `with_map_only` / `skip_scores`
supported. B's `with_evaluation` lends its retained `WarmBScratch` map;
`release_scratch` frees transient candidate and staged buffers while keeping
the reference cache. Closed-form CPU and host-memory plans (`plan_resources`,
`plan_prepare`, `plan_eval`, `plan_region`, `plan_patch_session`, `plan_patch`)
cover cold, warm, region, and dual-slot staged patch operations.

## Zensim-C (`zensim::c`)

Enabled by default via the `c` feature, `zensim::c` provides a Pure safe-Rust
unified SDR+HDR perceptual metric on a lower-is-better JND / distortion scale
(`0.0` = identical, unbounded upper tail), a 1:1 masked spatial error density map
(`zensimc.diffmap`, `mean(map) == score`), and a strict zero-halo `16×16`
`PatchSession` / `StagedPatchSession` under `feature = "zenpsy"`.

Weights are embedded as compact zero-dependency `ZSC1` binary payloads (optional
custom JSON model loading lives behind `feature = "custom-models"`):

| Preset | Pinned ID | Bake | SHA-256 | Map `ScoreScale` | Role |
|---|---|---|---|---|---|
| `ZensimCPreset::QualityV1` (`ZensimC::quality()`) | `quality-1` | `weights/zensim_c_quality_v1.bin` (`6,827 B`) | `02295e46f7ce29b01bf4632b1bafc01d13f14bf385beb867dc71a2e9ca2e22c6` | `PerceptualDistance` | Calibrated SDR+HDR JND scorer (`Bin4Grad4` L2) |
| `ZensimCPreset::RdoV1` (`ZensimC::rdo()`) | `rdo-1` | `weights/zensim_c_rdo_v1.bin` (`6,445 B`) | `984d35b7d48563ed56c7e4cb87ee013c5520d1af0d2c69c1edf9b7f35106fcb9` | `PerceptualDistance` | Fast zero-halo `16×16` RDO core (`PatchSession` + `zenjpeg`/`zenwebp`/`zenav1`/`imi`) |
| `ZensimCPreset::MapRdoV1` (`ZensimC::map_rdo()`) | `map-rdo-1` | `weights/zensim_c_map_rdo_v1.bin` (`9,347 B`) | `752f29dd674870dfce0090ecc155dfd6a8abde0a6038d6c9bcb8b53a79d6253f` | `LinearEnergy` | Full-frame spatial-map RDO core (`jxl-encoder` Lagrangian loop) |

See [RDO_PROFILES.md](RDO_PROFILES.md) for the three-layer cross-codec RDO
coupling and revision-safety contract.
