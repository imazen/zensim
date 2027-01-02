# Cross-Crate RDO Profile & Revision-Safety Contract

This document defines how `zensim::c` weight generations couple with Zen codec RDO configurations
(`zenjpeg`, `zenav1-svt`, `zenav1-aom`, `jxl-encoder`, `zenwebp`, `imi`) reliably across
independent crate releases without circular dependencies, string-sniffing, or silent BD-rate
regressions.

---

## Three-Layer Ownership Split

### Layer 1: `zenpsy-api` + Every Codec Crate (Physics Only)

- Metrics declare true physical semantics on `zenpsy_api::ScoreSpec`:
  - `Direction` (`Lower` / `Higher`)
  - `ScoreScale` (`PerceptualDistance` | `LinearEnergy` | `Psychophysical`)
  - `MapNormalization` (`Density` | `AdditiveShare`)
  - `SpatialPooling` (`Mean` | `Lp(p)` | `Max`)
- Codecs derive loop exponents and block pooling purely from `ScoreSpec` and **fail closed** on
  incompatible scales:
  - **`zenjpeg`** (`MapAq`): pools `PerceptualDistance` directly as amplitude, normalizes
    `LinearEnergy` via `sqrt(d)` (validated on unseen 32-image panel with `fast-ssim2`:
    `ExBA4 -0.76% -> -0.83%`, `MaxUp4 +0.93 -> +0.69`), rejects `Psychophysical` with
    `ErrorKind::InvalidConfig`, and defaults per-block multiplier bounds to `[2/3, 1.5]`.
  - **`zenwebp`** (`spatial_rdo`): pools `PerceptualDistance` directly as amplitude, normalizes
    `LinearEnergy` via `sqrt(mean(d))` (validated on unseen 32-image panel with `fast-ssim2`:
    `Avg5 -0.18% -> -0.46%`, `MaxUp4 +1.32 -> +0.79`, Butteraugli `+1.03% -> -0.69%`), and
    rejects `Psychophysical` with `EncodeError::Metric`.
  - **`zenav1-svt` / `zenav1-aom`**: inspect `ScoreScale::PerceptualDistance` vs `LinearEnergy`
    and derive energy-density / RMSE pooling accordingly.
  - **`jxl-encoder`**: inspects `ScoreScale::LinearEnergy` vs `PerceptualDistance` in `Lagrangian`
    tile pooling and rejects `Psychophysical`.
- **No metric-name string-sniffing** for physics inside codecs.

### Layer 2: `zensim::c` (Immutable Pinned Weight Generations)

- `zensim::c` ships **immutable pinned weight generations** (`ZensimCPreset::QualityV1`, `RdoV1`,
  `MapRdoV1` -> `"quality-1"`, `"rdo-1"`, `"map-rdo-1"`) embedded as compact zero-dependency
  `ZSC1` binary files (`22.6 KB` total), alongside rolling role aliases (`ZensimC::quality()`,
  `ZensimC::rdo()`, `ZensimC::map_rdo()`).
- Once shipped, a pinned variant (`rdo-1`) never changes weights, scores, or `ScoreScale` within a
  major crate line. New trainings ship as new generations (`rdo-2`).
- `Metric::id()` exports `"weight_id"` (`"{pinned_name}#{fp16}"`), `"engine_version"`, optional
  `"feature_subset"`, `"model_head"`, and `"map.scale"` (`"perceptual_distance"` or
  `"linear_energy"`).
- `zensim::c` never embeds codec-internal loop parameters (`min_mult`, `sb_q_strength`,
  `lagrangian_block_p_norm`, etc.) inside weight files.

### Layer 3: `zencodecs` Typed Coupled Recipes (`rdo-profiles` Feature)

Once `zensim` and the updated codec crates are published, `zencodecs` hosts typed,
compile-time-checked recipes under an opt-in `rdo-profiles` feature:

| Codec | Pinned Metric | Expected `ScoreScale` | Validated Codec Config |
|---|---|---|---|
| `zenjpeg` | `ZensimC::rdo_v1()` (`rdo-1`) | `PerceptualDistance` | `MapAqConfig::new()` (`iterations = 2`, `strength = 0.6`, `pool = Rms`, `mult_bounds = [2/3, 1.5]`) |
| `zenav1-svt` | `ZensimC::rdo_v1()` (`rdo-1`) | `PerceptualDistance` | `PsyRdoConfig` (`Auto` policy) |
| `zenav1-aom` | `ZensimC::rdo_v1()` (`rdo-1`) | `PerceptualDistance` | `PsyRdoConfig` (`Auto` policy) |
| `jxl-encoder` | `ZensimC::map_rdo_v1()` (`map-rdo-1`) | `LinearEnergy` | `PsyLoopMetric` (`Lagrangian` policy) |
| `zenwebp` | `ZensimC::rdo_v1()` (`rdo-1`) | `PerceptualDistance` | `PsyTarget` with spatial RDO |
| `imij` (`imi`) | `ZensimC::rdo_v1()` (`rdo-1`) | `PerceptualDistance` | `PatchRdoConfig` with pilot `auto_lambda` |

#### CI Invariant Gate in `zencodecs`

Every recipe in `zencodecs::rdo` carries a unit test pinning:
1. `metric.id().variant() == Some(EXPECTED_PINNED_NAME)` (e.g. `"rdo-1"`),
2. `metric.id().config_value("weight_id") == Some(EXPECTED_WEIGHT_ID)`, and
3. `metric.map_specs()[0].scale() == EXPECTED_SCORE_SCALE`.

If a codec renames or rescales a config field, `zencodecs` fails to compile. If a weight ID or
`ScoreScale` changes, the CI invariant test fails loudly before release rather than silently
regressing BD-rate.
