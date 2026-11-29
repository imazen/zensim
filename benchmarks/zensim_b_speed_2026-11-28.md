# `ZensimProfile::B` (`zensim-b`) SIMD speed, warm-reference & diffmap benchmark (2026-11-28)

## Summary

`ZensimProfile::B` (`zensim-b`, `ZensimProfile::codec_target()`) pairs the 4-scale streaming `RefMoments2` (`UltraFastRefUnifiedS4`) extractor (`288` `fx2` inputs) with an `8.1 KB` (`8,293 B`, SHA-256 `f3af0b7bc11a8e10773a32ff8de553ea8495398f94ef4c50ca4b2acde8369af6`) certified-monotone ZNPR v3 MLP + 21-knot PCHIP output calibration spline across `v4x`/`v4` AVX-512, `v3` AVX2, `neon` ARM64, `wasm128`, and `scalar` SIMD tiers.

Compared head-to-head against `ZensimProfile::A` (`zensim-a`, `ZensimProfile::latest()`) in paired interleaved `zenbench` runs (`zensim/benches/bench_profiles.rs`, no `-C target-cpu=native`):

- **Warm candidate scoring (`compute_with_ref_into`, zero steady-state heap allocations via `ZensimScratch`):** **`9.01×` faster** at `64²` `1T` (`31.95 µs`), **`4.66×` faster** at `1024²` `16T` (`0.99 ms`), and **`8.22×` faster** at `4000×3000` (`12 MP`) `16T` (`10.82 ms` vs `88.90 ms`, `>1.1 GP/s`) on AMD Ryzen 9 9950X3D AVX-512 (`4.53×` faster at `12 MP` `12T` on Apple M6 NEON: `30.05 ms` vs `136.24 ms`).
- **Warm planar steering maps (`compute_with_ref_and_diffmap_linear_planar`):** **`16.66×` faster** at `1024²` `16T` (`1.75 ms` vs `29.15 ms`) and **`12.05×` faster** at `12 MP` `16T` (`27.52 ms` vs `331.54 ms`) on AMD Ryzen 9 9950X3D (`7.74×` faster at `12 MP` `12T` on Apple M6 NEON: `36.00 ms` vs `278.74 ms`).
- **Cold pair scoring (`compute`) & Peak RSS:** **`5.92×` faster** at `12 MP` `16T` (`13.76 ms` vs `81.45 ms`) while cutting 16-thread `12 MP` total-process Peak RSS by **`3.17×`** (`337,036 KiB → 106,420 KiB`).

## Verification gates

- **Research reference parity:** `231 / 231` `split_parity_pairs` matched the reference `RefMoments2` `BakedRev8Scorer` (`ultrafast-D1`) and warm `PrecomputedReference` with **`0` ULP** (`max_ulp = 0`).
- **Cross-path & thread determinism (`tests/cross_path.rs`, `tests/profiles.rs`, `tests/hdr.rs`):** `0`-ULP score, feature, and diffmap parity across `1T` and multi-thread runs, `compute == compute_with_ref == compute_with_ref_into`, and planar vs interleaved steering maps across all disabled-token SIMD permutations on both `x86_64` Linux and `aarch64` macOS.
- **`ZensimProfile::A` preservation:** all golden SDR (`tests/profiles.rs`) and 166 `203 cd/m²` HDR (`tests/hdr.rs`) values of `ZensimProfile::A` remain bit-identical.

## Paired `zenbench` latency (`bench_profiles`)

Protocol: resident RGB8 sRGB frames (`compute`, `compute_with_ref_into`) and resident planar `f32` linear-sRGB planes (`compute_with_ref_and_diffmap_linear_planar`), default Cargo `bench` profile without `-C target-cpu=native`, 30 interleaved `zenbench` rounds per cell.

### 1. AMD Ryzen 9 9950X3D (CCD0 `0-7,16-23` enforced cpuset, 96 MiB L3, Linux `x86_64` `v4x` AVX-512)

| Entry point | Geometry | Threads | `zensim-a` (`A`) | `zensim-b` (`B`) | Speedup (`A / B`) |
|---|---|---:|---:|---:|---:|
| Cold `compute` | `64×64` | 1 | `305.27 µs` | `48.94 µs` | `6.24×` |
| Cold `compute` | `64×64` | 16 | `309.05 µs` | `49.02 µs` | `6.30×` |
| Cold `compute` | `256×256` | 1 | `1.51 ms` | `802.60 µs` | `1.88×` |
| Cold `compute` | `256×256` | 16 | `505.64 µs` | `203.52 µs` | `2.48×` |
| Cold `compute` | `1024×1024` | 1 | `18.38 ms` | `9.23 ms` | `1.99×` |
| Cold `compute` | `1024×1024` | 16 | `3.37 ms` | `1.42 ms` | `2.37×` |
| Cold `compute` | `4000×3000` (12 MP) | 1 | `186.27 ms` | `87.91 ms` | `2.12×` |
| Cold `compute` | `4000×3000` (12 MP) | 16 | `81.45 ms` | `13.76 ms` | **`5.92×`** |
| Warm `compute_with_ref_into` | `64×64` | 1 | `287.76 µs` | `31.95 µs` | **`9.01×`** |
| Warm `compute_with_ref_into` | `64×64` | 16 | `284.50 µs` | `32.28 µs` | `8.81×` |
| Warm `compute_with_ref_into` | `256×256` | 1 | `1.38 ms` | `498.24 µs` | `2.77×` |
| Warm `compute_with_ref_into` | `256×256` | 16 | `511.57 µs` | `136.20 µs` | `3.76×` |
| Warm `compute_with_ref_into` | `1024×1024` | 1 | `16.44 ms` | `5.90 ms` | `2.79×` |
| Warm `compute_with_ref_into` | `1024×1024` | 16 | `4.63 ms` | `994.17 µs` | **`4.66×`** |
| Warm `compute_with_ref_into` | `4000×3000` (12 MP) | 1 | `168.02 ms` | `56.61 ms` | `2.97×` |
| Warm `compute_with_ref_into` | `4000×3000` (12 MP) | 16 | `88.90 ms` | `10.82 ms` | **`8.22×`** |
| Warm `diffmap_linear_planar` | `256×256` | 1 | `3.15 ms` | `732.25 µs` | `4.30×` |
| Warm `diffmap_linear_planar` | `256×256` | 16 | `1.69 ms` | `188.15 µs` | **`8.98×`** |
| Warm `diffmap_linear_planar` | `1024×1024` | 1 | `55.78 ms` | `9.66 ms` | `5.77×` |
| Warm `diffmap_linear_planar` | `1024×1024` | 16 | `29.15 ms` | `1.75 ms` | **`16.66×`** |
| Warm `diffmap_linear_planar` | `4000×3000` (12 MP) | 1 | `542.31 ms` | `109.80 ms` | `4.94×` |
| Warm `diffmap_linear_planar` | `4000×3000` (12 MP) | 16 | `331.54 ms` | `27.52 ms` | **`12.05×`** |

### 2. Apple M6 (12 cores, macOS `aarch64` `neon`)

| Entry point | Geometry | Threads | `zensim-a` (`A`) | `zensim-b` (`B`) | Speedup (`A / B`) |
|---|---|---:|---:|---:|---:|
| Cold `compute` | `64×64` | 1 | `362.02 µs` | `74.10 µs` | `4.89×` |
| Cold `compute` | `256×256` | 12 | `889.36 µs` | `518.13 µs` | `1.72×` |
| Cold `compute` | `1024×1024` | 1 | `38.53 ms` | `22.94 ms` | `1.68×` |
| Cold `compute` | `1024×1024` | 12 | `8.44 ms` | `4.89 ms` | `1.73×` |
| Cold `compute` | `4000×3000` (12 MP) | 1 | `468.15 ms` | `234.39 ms` | `2.00×` |
| Cold `compute` | `4000×3000` (12 MP) | 12 | `116.66 ms` | `50.00 ms` | `2.33×` |
| Warm `compute_with_ref_into` | `64×64` | 1 | `331.61 µs` | `52.40 µs` | **`6.33×`** |
| Warm `compute_with_ref_into` | `256×256` | 12 | `888.05 µs` | `333.77 µs` | `2.66×` |
| Warm `compute_with_ref_into` | `1024×1024` | 1 | `36.32 ms` | `14.47 ms` | `2.51×` |
| Warm `compute_with_ref_into` | `1024×1024` | 12 | `10.28 ms` | `2.97 ms` | `3.46×` |
| Warm `compute_with_ref_into` | `4000×3000` (12 MP) | 1 | `423.40 ms` | `143.64 ms` | `2.95×` |
| Warm `compute_with_ref_into` | `4000×3000` (12 MP) | 12 | `136.24 ms` | `30.05 ms` | **`4.53×`** |
| Warm `diffmap_linear_planar` | `256×256` | 12 | `2.08 ms` | `375.12 µs` | `5.55×` |
| Warm `diffmap_linear_planar` | `1024×1024` | 12 | `24.95 ms` | `3.74 ms` | **`6.67×`** |
| Warm `diffmap_linear_planar` | `4000×3000` (12 MP) | 1 | `738.28 ms` | `172.58 ms` | `4.28×` |
| Warm `diffmap_linear_planar` | `4000×3000` (12 MP) | 12 | `278.74 ms` | `36.00 ms` | **`7.74×`** |

## Isolated process Peak RSS (GNU `time -v` `Maximum resident set size`, Linux `x86_64`)

Measured in a fresh OS process per `(profile, mode, size, threads)` scoring 8 distinct candidates:

| Mode | Geometry | Threads | `zensim-a` (`A`) | `zensim-b` (`B`) | Ratio (`A / B`) |
|---|---|---:|---:|---:|---:|
| Cold `compute` | `1024×1024` | 1 | `32,576 KiB` (`31.8 MiB`) | `11,176 KiB` (`10.9 MiB`) | `2.91×` |
| Cold `compute` | `1024×1024` | 16 | `101,780 KiB` (`99.4 MiB`) | `19,256 KiB` (`18.8 MiB`) | **`5.29×`** |
| Cold `compute` | `4000×3000` (12 MP) | 1 | `145,608 KiB` (`142.2 MiB`) | `77,064 KiB` (`75.3 MiB`) | `1.89×` |
| Cold `compute` | `4000×3000` (12 MP) | 16 | `337,036 KiB` (`329.1 MiB`) | `106,420 KiB` (`103.9 MiB`) | **`3.17×`** |
| Warm `compute_with_ref_into` | `1024×1024` | 1 | `40,528 KiB` (`39.6 MiB`) | `42,660 KiB` (`41.7 MiB`) | `0.95×` |
| Warm `compute_with_ref_into` | `1024×1024` | 16 | `108,572 KiB` (`106.0 MiB`) | `43,272 KiB` (`42.3 MiB`) | **`2.51×`** |
| Warm `compute_with_ref_into` | `4000×3000` (12 MP) | 1 | `310,196 KiB` (`302.9 MiB`) | `406,956 KiB` (`397.4 MiB`) | `0.76×` |
| Warm `compute_with_ref_into` | `4000×3000` (12 MP) | 16 | `457,708 KiB` (`447.0 MiB`) | `406,384 KiB` (`396.9 MiB`) | `1.13×` |

## `run-heavy` cgroup receipts

- Test matrix (`clippy` + default + `--all-features` + `--no-default-features` + `--doc`): `rc=0 147s | peak-RSS 1.90GiB | min-avail 27426MiB | peak-load 15.68`
- CCD0 `zenbench` `bench_profiles` (`mem-cap=24G`, `CPU_IDS=0-7,16-23`): `rc=0 107s | peak-RSS 0.01GiB` (outer) / `rc=0 79s | peak-RSS 1.35GiB` (diffmap rerun)
