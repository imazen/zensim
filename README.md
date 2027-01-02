# <img src="https://raw.githubusercontent.com/imazen/zensim/main/assets/icon.svg" width="32" height="32" align="absmiddle" alt=""> zensim

<!-- crates.io:skip-start -->
[![CI](https://img.shields.io/github/actions/workflow/status/imazen/zensim/ci.yml?branch=main&style=flat-square&label=CI)](https://github.com/imazen/zensim/actions/workflows/ci.yml)
[![crates.io](https://img.shields.io/crates/v/zensim?style=flat-square)](https://crates.io/crates/zensim)
[![docs.rs](https://img.shields.io/docsrs/zensim/latest?style=flat-square)](https://docs.rs/zensim/latest/zensim/)
[![MSRV](https://img.shields.io/badge/MSRV-1.93.0-52525b?style=flat-square)](https://github.com/imazen/zensim/blob/main/Cargo.toml)
[![crates.io downloads](https://img.shields.io/crates/d/zensim?style=flat-square)](https://crates.io/crates/zensim)
<!-- crates.io:skip-end -->

<a href="#license--support">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://www.imazen.io/badges/zensim-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="https://www.imazen.io/badges/zensim-light.svg">
    <img alt="Imazen-Supported zensim spec plate" src="https://www.imazen.io/badges/zensim.svg">
  </picture>
</a>

A fast perceptual image similarity metric: 100 means identical, lower means more visible
damage. Use it to compare an image against a reference, or to steer an encoder to a target
quality.

```toml
[dependencies]
zensim = "0.3"
```

```rust
use zensim::{RgbSlice, Zensim, ZensimProfile};

let z = Zensim::new(ZensimProfile::latest());
let result = z.compute(&RgbSlice::new(&src, w, h), &RgbSlice::new(&dst, w, h))?;
println!("{:.2}", result.score());
```

Encoders that search for a target score use `ZensimProfile::codec_target()` and score many
candidates against one reference with `precompute_reference` and `compute_with_ref`.

## Zenpixels, prepared regions, and patch sessions

Enable `zenpsy` to score Zenpixels 0.6 frames through `zensim::zenpsy::ZenpsyMetric`
(`zenpsy-api 0.1.3`, re-exported at `zensim::zenpsy::zenpsy_api`):

- **Warm references:** Call `prepare_reference` once, then score candidates with
  `score` (reusing mutable scratch) or `score_shared` (concurrently across threads).
  Each evaluation emits `zensim` (0–100 perceptual score, higher is better) and
  `zensim.distance` (power-law linearized distortion distance for RDO, lower is better).
- **Borrowed B regions:** On `ZensimProfile::B`, `prepare_region` borrows the parent
  reference cache zero-copy (`8×8` minimum; coordinates and interior dimensions aligned
  to 8 pixels, with partial right/bottom frame-edge tiles allowed).
- **Incremental & staged patch sessions:** On `ZensimProfile::B`, `prepare_patch_session`
  updates a live full-frame candidate over modified rectangles without rescoring unchanged
  areas. Use `stage_patch` + `commit_staged` (`StagedPatchSession`) when comparing several
  candidate patches for one block so the winning candidate commits without recomputation.

## Profiles

| Profile | Name | Use |
|---|---|---|
| `A` (`latest()`) | `zensim-a` | General purpose, the default: compression, noise, blur, colour and contrast changes |
| `B` (`codec_target()`) | `zensim-b` | Fast codec-tuning dial: 2-moment luma + `2×2` Haar chroma with cached-reference candidate scoring |
| `zensim::c` (`ZensimC`) | `quality-1` / `rdo-1` / `map-rdo-1` | Pure safe-Rust unified SDR+HDR JND metric (`0.0` = identical, lower is better), 1:1 masked diffmap, and zero-halo `16×16` `PatchSession` (`c` feature, on by default; see [docs/RDO_PROFILES.md](https://github.com/imazen/zensim/blob/main/docs/RDO_PROFILES.md)) |

`A` uses a network constrained to be monotone in its multi-scale SSIM, edge,
detail-loss and high-frequency damage features in XYB. `B` uses an ultra-fast
288-input monotone network (`RefMoments2`: 2-moment luma on scales `0..1`,
full-resolution luma-masked `2×2` Haar chroma on `X, B`, and 3-channel 2-moment
summaries on scales `2..3`) whose `PrecomputedReference` caches reference
moments and Haar coefficients so candidate scoring runs `1.484` box blurs per
pixel (`0`-ULP bit-identical to cold `compute` and across thread counts).
Neither guarantees correct ordering of every distorted-image pair; severe damage
can score below 0.
Training data and evaluation details: [docs/PROFILES.md](https://github.com/imazen/zensim/blob/main/docs/PROFILES.md). How `A` works and how it was
built: [docs/MODEL_A_REPORT.md](https://github.com/imazen/zensim/blob/main/docs/MODEL_A_REPORT.md).
<!-- crates.io:skip-start -->
Explore its features, score response and weights in the browser: [imazen.github.io/zensim](https://imazen.github.io/zensim/).
Evaluations, scatter diagnostics and runtime benchmarks: [imazen.github.io/zensim/evaluations.html](https://imazen.github.io/zensim/evaluations.html).
<!-- crates.io:skip-end -->

The 0.1/0.2 linear models are available with the `legacy-models` feature. Extraction
changes in 0.3 can shift their scores; see the [changelog](https://github.com/imazen/zensim/blob/main/CHANGELOG.md).

## Accuracy

Spearman rank correlation with human ratings on held-out references, read after
the adopted model was frozen. MDID contributed different references to training;
the other eight collections below were not trained on. The peer metrics were
trained on none of these collections.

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

A separate [registered frozen-A assessment](https://github.com/imazen/zensim/blob/main/docs/FINAL_READ_A_2026-11-05.md) is complete on all eight populations.
KADID TERMINAL failed both registered limits against two research models. CLIC 2022 majority agreement is
0.747 for A, 0.736 for SSIMULACRA2 and 0.688 for butteraugli; the record gives intervals and exposure disclosures.

## Input

sRGB 8-bit RGB or RGBA (`RgbSlice`, `RgbaSlice`, `imgref`), 16-bit and linear `f32` through
`StridedBytes`, Display P3 and BT.2020 primaries (clipped to sRGB by default, or preserved via
`GamutMapping::Preserve`), and `zenpixels` 0.6 packed, strided, or banded views (including
linear `RGBF32`) zero-copy through `ZenpixelsSource` with the `zenpixels` feature.
`StridedPlanar` borrows independent F32 RGB plane strides and declares SDR linear light or
explicit HDR encoding. Both images must have the same size; images smaller than 64
pixels in either dimension are reflect-padded.

`compute_hdr` decodes declared linear, PQ or HLG input to absolute light and uses
the anchored cube-root front end at a fixed 203 cd/m² SDR white, retaining brighter
light without clipping. Details: [HDR input](https://github.com/imazen/zensim/blob/main/docs/PROFILES.md#hdr-input).

## Features

`avx512`, `threads` and `imgref` are on by default. `training` exposes the linear-model
internals, `classification` the error-classification API used by `zensim-regress`, and
`zenpixels` the `ZenpixelsSource` adapter. `zenpsy` enables typed metric, owned
warm-reference, borrowed B region, and diagnostic lending adapters; see
[prepared input and integration](https://github.com/imazen/zensim/blob/main/docs/PROFILES.md#strided-planar-and-prepared-hdr-input).

### Production Supply Chain

`zensim` is Pure safe-Rust with zero third-party image codec dependencies. Default-feature `[dependencies]` graph:

- **Imazen-maintained:** `archmage`, `magetypes`, `linear-srgb`, `zenpredict`, `enough`, `how-far` (plus optional `zenpixels`, `zenpsy-api`, and transitive `archmage-macros`, `magemath`, `whereat`, `winarm-cpufeatures`).
- **Audited external:** `bytemuck` (POD casting), `libm` (`no_std` math), `thiserror` (compile-time error derive), `imgref` + `rgb` (optional `imgref` feature), `rayon` (optional `threads` feature, bringing `rayon-core`, `either`, and `crossbeam-{deque,epoch,utils}`), and `lz4_flex` (pure-Rust LZ4 weight decompression via `zenpredict`).

## AI-Generated Code Notice

Developed with AI coding assistance. Not all code has been manually line-reviewed; review critical paths before production use.

## Repository history

This repository continues the published `zensim` crate from 0.2.7. The
research, training and evaluation history written after 0.2.7 lives in
[imazen/zensimx](https://github.com/imazen/zensimx).

## License & Support
**Imazen-Supported:** Tier 1 — Core Production · **API (Semver):** Evolving

Sustainably maintained by [Imazen](https://www.imazen.io). Our business, for the last 15 years, has been entirely focused on providing reliable OSS libraries, tools, and imaging servers to developers. Need our dual-licensed `zen*` codecs or imaging servers in closed-source or SaaS projects? One [All Products Pack](https://www.imazen.io/pricing) commercial-permissive license covers all of them (starting at $1 for qualifying startups/OSS).

MIT OR Apache-2.0.

## Part of the Imazen Ecosystem

| | |
|:--|:--|
| **Codecs** ¹ | [zenjpeg] · [zenpng] · [zenwebp] · [zengif] · [zenavif] · [zenjxl] · [zenjxl-decoder] · [jxl-encoder] · [zenbitmaps] · [zentiff] · [ultrahdr] |
| Internals & compression | [rav1d-safe] · [zenavif-parse] · [zenavif-serialize] · [zenav1-svt] · [zenflate] · [zenzstd] · [zenhash] |
| Processing & color | [zenresize] · [zenquant] · [zenblend] · [zenfilters] · [zensally] · [zentone] · [zenpixels] · [zenpixels-convert] · [linear-srgb] · [garb] · [zenyuv] · [lcms] |
| Pipeline, metrics & ML | [zenpipe] · [zencodec] · [zencodecs] · [zenlayout] · [zennode] · [zenwasm] · **zensim** · [zensim-regress] · [fast-ssim2] · [butteraugli] · [zenanalyze] · [zenpredict] · [zenpicker] · [zenanalyze-api] · [imazen-26] |
| Rust foundations | [archmage] · [magetypes] · [magemath] · [enough] · [how-far] · [how-far-really] · [whereat] · [zenbench] · [winarm-cpufeatures] · [cargo-copter] · [cargo-read] |
| Products & catalog | [Imageflow] ([.NET][imageflow-dotnet] · [Node][imageflow-node] · [Go][imageflow-go]) · [Imageflow Server] · [ImageResizer] (C#) · [All 80+ crates & support tiers](https://www.imazen.io/open-source) · [All Products Pack](https://www.imazen.io/pricing) |

<sub>¹ 100% safe, pure-Rust codecs</sub>

[Imazen Open Source](https://www.imazen.io/open-source) · [All Products Pack ($1+)](https://www.imazen.io/pricing) · [@imazen](https://github.com/imazen) · [@lilith](https://github.com/lilith) · [lib.rs/~lilith](https://lib.rs/~lilith)

[zenjpeg]: https://github.com/imazen/zenjpeg
[zenpng]: https://github.com/imazen/zenpng
[zenwebp]: https://github.com/imazen/zenwebp
[zengif]: https://github.com/imazen/zengif
[zenavif]: https://github.com/imazen/zenavif
[zenjxl]: https://github.com/imazen/zenjxl
[zenjxl-decoder]: https://github.com/imazen/zenjxl-decoder
[jxl-encoder]: https://github.com/imazen/jxl-encoder
[zenbitmaps]: https://github.com/imazen/zenbitmaps
[zentiff]: https://github.com/imazen/zenextras
[ultrahdr]: https://github.com/imazen/ultrahdr
[rav1d-safe]: https://github.com/imazen/rav1d-safe
[zenavif-parse]: https://github.com/imazen/zenavif
[zenavif-serialize]: https://github.com/imazen/zenavif
[zenav1-svt]: https://github.com/imazen/zenav1-svt
[zenflate]: https://github.com/imazen/zenflate
[zenzstd]: https://github.com/imazen/zenzstd
[zenhash]: https://github.com/imazen/zenhash
[zenresize]: https://github.com/imazen/zenresize
[zenquant]: https://github.com/imazen/zenquant
[zenblend]: https://github.com/imazen/zenblend
[zenfilters]: https://github.com/imazen/zenpipe
[zensally]: https://github.com/imazen/zensally
[zentone]: https://github.com/imazen/zentone
[zenpixels]: https://github.com/imazen/zenpixels
[zenpixels-convert]: https://github.com/imazen/zenpixels
[linear-srgb]: https://github.com/imazen/linear-srgb
[garb]: https://github.com/imazen/garb
[zenyuv]: https://github.com/imazen/zenjpeg
[lcms]: https://github.com/imazen/lcms
[zenpipe]: https://github.com/imazen/zenpipe
[zencodec]: https://github.com/imazen/zencodec
[zencodecs]: https://github.com/imazen/zenpipe
[zenlayout]: https://github.com/imazen/zenpipe
[zennode]: https://github.com/imazen/zennode
[zenwasm]: https://github.com/imazen/zenwasm
[zensim-regress]: https://github.com/imazen/zensim
[fast-ssim2]: https://github.com/imazen/fast-ssim2
[butteraugli]: https://github.com/imazen/butteraugli
[zenanalyze]: https://github.com/imazen/zenanalyze
[zenpredict]: https://github.com/imazen/zenanalyze
[zenpicker]: https://github.com/imazen/zenanalyze
[zenanalyze-api]: https://github.com/imazen/zenanalyze
[imazen-26]: https://github.com/imazen/imazen-26
[archmage]: https://github.com/imazen/archmage
[magetypes]: https://github.com/imazen/archmage
[magemath]: https://github.com/imazen/archmage
[enough]: https://github.com/imazen/enough
[how-far]: https://github.com/imazen/how-far
[how-far-really]: https://github.com/imazen/how-far
[whereat]: https://github.com/lilith/whereat
[zenbench]: https://github.com/imazen/zenbench
[winarm-cpufeatures]: https://github.com/imazen/winarm-cpufeatures
[cargo-copter]: https://github.com/imazen/cargo-copter
[cargo-read]: https://github.com/imazen/cargo-read
[Imageflow]: https://github.com/imazen/imageflow
[Imageflow Server]: https://github.com/imazen/imageflow-dotnet-server
[ImageResizer]: https://github.com/imazen/resizer
[imageflow-dotnet]: https://github.com/imazen/imageflow-dotnet
[imageflow-node]: https://github.com/imazen/imageflow-node
[imageflow-go]: https://github.com/imazen/imageflow-go
