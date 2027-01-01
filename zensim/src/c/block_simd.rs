//! Single-dispatch `#[attune]` SIMD kernels for `PreparedBlock16` and `eval_block16`.

use archmage::prelude::*;

use crate::c::block_accum::{
    BlockSumExt, INV_FLAT_K2, extract_4x4_from_8x8, haar2d_4x4_full, haar2d_4x4_ll,
    haar2d_8x8_full, haar2d_8x8_ll, pack_12tiles_from_arrays, pack_l0_16tiles_soa, sum_arr8_f64,
    sum_arr16_split8_f64,
};
use crate::c::features::{COACT_SIG_1, COACT_SIG_2, MAD_LO_EPS, SCOV_LUMA_EPS, SS_CM, SS_CS};
use crate::c::model::ModelExecPlan;
use crate::c::patch16::{Block16L2, Patch16Acc};

// ============================================================================
// PreparedBlock16 + Single-Dispatch Block16 SIMD Evaluator
// ============================================================================

/// Precomputed reference data for one `16×16` block (`~7.2 KiB` / block, `~28.0 B/px`).
#[derive(Clone)]
pub(crate) struct PreparedBlock16 {
    pub(crate) ry0: [f32; 256],
    pub(crate) ra0: [f32; 256],
    pub(crate) rb0: [f32; 256],
    pub(crate) ry0_swd_soa: [[f32; 16]; 16],
    pub(crate) ry1_l: [f32; 64],
    pub(crate) ry1_h: [f32; 64],
    pub(crate) ry1_v: [f32; 64],
    pub(crate) ry1_d: [f32; 64],
    pub(crate) ra1_l: [f32; 64],
    pub(crate) rb1_l: [f32; 64],
    pub(crate) l1_swd_soa: [[f32; 12]; 16],
    pub(crate) rg1: [((f32, f32), (f32, f32)); 4],
    pub(crate) ry2_l: [f32; 16],
    pub(crate) ry2_h: [f32; 16],
    pub(crate) ry2_v: [f32; 16],
    pub(crate) ry2_d: [f32; 16],
    pub(crate) ra2_l: [f32; 16],
    pub(crate) rb2_l: [f32; 16],
    pub(crate) rg2: ((f32, f32), (f32, f32)),
    pub(crate) ry3_l: [f32; 4],
    pub(crate) ry3_h: [f32; 4],
    pub(crate) ry3_v: [f32; 4],
    pub(crate) ry3_d: [f32; 4],
    pub(crate) ra3_l: [f32; 4],
    pub(crate) rb3_l: [f32; 4],
    pub(crate) ry4: f64,
    pub(crate) ry4_h: f32,
    pub(crate) ry4_v: f32,
    pub(crate) ry4_d: f32,
    pub(crate) ra4: f64,
    pub(crate) rb4: f64,
    /// Reference-only cumulative Parseval-variance flat weights at L2/L3/L4 (`Clean_FlatCh`).
    pub(crate) wf2: [f32; 16],
    pub(crate) wf3: [f32; 4],
    pub(crate) wf4: f64,
    /// Reference-only anchor-shifted 8×8 sub-block stds (`Clean_Patch8_TexLoss_L4`).
    pub(crate) ref_p8_std: [f64; 4],
    /// Reference-only L1/L2/L3 HF complexity sums for global scalar `f1`.
    pub(crate) ref_g: [f64; 3],
}

/// Candidate `L1` (`8×8`) Haar subbands computed in `eval_block16_prepared_into` and reused
/// directly by `eval_block16_v26_extra_into` (avoiding duplicate `16×16` Haar passes).
pub(crate) struct Block16L1Reuse {
    pub(crate) dy1_l: [f32; 64],
    /// Matches `v26`'s `dy1_v = 0.25 * ((a + b) - (c + d))` (`dy1_h` in `block_simd`).
    pub(crate) dy1_v: [f32; 64],
    pub(crate) da1_l: [f32; 64],
    pub(crate) db1_l: [f32; 64],
}

impl Default for Block16L1Reuse {
    fn default() -> Self {
        Self {
            dy1_l: [0.0; 64],
            dy1_v: [0.0; 64],
            da1_l: [0.0; 64],
            db1_l: [0.0; 64],
        }
    }
}

/// Zero-gather AVX-512 `16×16 -> 8×8` full 2D Haar (2 output rows = 16 outputs per iter).
#[cfg(all(target_arch = "x86_64", feature = "avx512"))]
#[archmage::arcane(import_intrinsics)]
fn haar2d_16x16_full_v4(
    _token: archmage::X64V4Token,
    src: &[f32; 256],
    ll: &mut [f32; 64],
    lh: &mut [f32; 64],
    hl: &mut [f32; 64],
    hh: &mut [f32; 64],
) {
    let pe = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
    let po = _mm512_setr_epi32(1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31);
    let q = _mm512_set1_ps(0.25);
    for pair in 0..4usize {
        let r0 = (4 * pair) * 16;
        let r1 = (4 * pair + 1) * 16;
        let r2 = (4 * pair + 2) * 16;
        let r3 = (4 * pair + 3) * 16;
        let v0 = _mm512_loadu_ps(src[r0..r0 + 16].try_into().unwrap());
        let v1 = _mm512_loadu_ps(src[r1..r1 + 16].try_into().unwrap());
        let v2 = _mm512_loadu_ps(src[r2..r2 + 16].try_into().unwrap());
        let v3 = _mm512_loadu_ps(src[r3..r3 + 16].try_into().unwrap());
        let a = _mm512_permutex2var_ps(v0, pe, v2);
        let b = _mm512_permutex2var_ps(v0, po, v2);
        let c = _mm512_permutex2var_ps(v1, pe, v3);
        let d = _mm512_permutex2var_ps(v1, po, v3);
        let ab = _mm512_add_ps(a, b);
        let cd = _mm512_add_ps(c, d);
        let ac = _mm512_add_ps(a, c);
        let bd = _mm512_add_ps(b, d);
        let ad = _mm512_add_ps(a, d);
        let bc = _mm512_add_ps(b, c);
        let dst = pair * 16;
        _mm512_storeu_ps(
            (&mut ll[dst..dst + 16]).try_into().unwrap(),
            _mm512_mul_ps(_mm512_add_ps(ab, cd), q),
        );
        _mm512_storeu_ps(
            (&mut lh[dst..dst + 16]).try_into().unwrap(),
            _mm512_mul_ps(_mm512_sub_ps(ab, cd), q),
        );
        _mm512_storeu_ps(
            (&mut hl[dst..dst + 16]).try_into().unwrap(),
            _mm512_mul_ps(_mm512_sub_ps(ac, bd), q),
        );
        _mm512_storeu_ps(
            (&mut hh[dst..dst + 16]).try_into().unwrap(),
            _mm512_mul_ps(_mm512_sub_ps(ad, bc), q),
        );
    }
}

/// Zero-gather AVX-512 `16×16 -> 8×8` LL-only 2D Haar (2 output rows = 16 outputs per iter).
#[cfg(all(target_arch = "x86_64", feature = "avx512"))]
#[archmage::arcane(import_intrinsics)]
fn haar2d_16x16_ll_v4(_token: archmage::X64V4Token, src: &[f32; 256], ll: &mut [f32; 64]) {
    let pe = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
    let po = _mm512_setr_epi32(1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31);
    let q = _mm512_set1_ps(0.25);
    for pair in 0..4usize {
        let r0 = (4 * pair) * 16;
        let r1 = (4 * pair + 1) * 16;
        let r2 = (4 * pair + 2) * 16;
        let r3 = (4 * pair + 3) * 16;
        let v0 = _mm512_loadu_ps(src[r0..r0 + 16].try_into().unwrap());
        let v1 = _mm512_loadu_ps(src[r1..r1 + 16].try_into().unwrap());
        let v2 = _mm512_loadu_ps(src[r2..r2 + 16].try_into().unwrap());
        let v3 = _mm512_loadu_ps(src[r3..r3 + 16].try_into().unwrap());
        let a = _mm512_permutex2var_ps(v0, pe, v2);
        let b = _mm512_permutex2var_ps(v0, po, v2);
        let c = _mm512_permutex2var_ps(v1, pe, v3);
        let d = _mm512_permutex2var_ps(v1, po, v3);
        let dst = pair * 16;
        _mm512_storeu_ps(
            (&mut ll[dst..dst + 16]).try_into().unwrap(),
            _mm512_mul_ps(_mm512_add_ps(_mm512_add_ps(a, b), _mm512_add_ps(c, d)), q),
        );
    }
}

/// Zero-gather AVX-512 register-only `16×16` block -> 16 `4×4`-tile SoA transpose + Green-16
/// sorting network. Emits lanes in transposed tile order `(t0, t4, t8, t12, t1, t5, t9, t13,
/// t2, t6, t10, t14, t3, t7, t11, t15)`; both reference prepare and candidate eval use this exact
/// order, and `eval_swd_l0_16tiles_v4` restores `(t0..t15)` with one final `vpermps` on `w1` for
/// 0-ULP bit-exact parity with every other SIMD tier.
#[cfg(all(target_arch = "x86_64", feature = "avx512"))]
#[archmage::arcane(import_intrinsics)]
fn sort_l0_16tiles_v4(_token: archmage::X64V4Token, blk: &[f32; 256]) -> [[f32; 16]; 16] {
    let mut v = [_mm512_setzero_ps(); 16];
    for ly in 0..4usize {
        let r0 = _mm512_loadu_ps(blk[ly * 16..ly * 16 + 16].try_into().unwrap());
        let r1 = _mm512_loadu_ps(blk[(ly + 4) * 16..(ly + 4) * 16 + 16].try_into().unwrap());
        let r2 = _mm512_loadu_ps(blk[(ly + 8) * 16..(ly + 8) * 16 + 16].try_into().unwrap());
        let r3 = _mm512_loadu_ps(blk[(ly + 12) * 16..(ly + 12) * 16 + 16].try_into().unwrap());
        let a0 = _mm512_unpacklo_ps(r0, r1);
        let a1 = _mm512_unpackhi_ps(r0, r1);
        let a2 = _mm512_unpacklo_ps(r2, r3);
        let a3 = _mm512_unpackhi_ps(r2, r3);
        v[ly * 4] = _mm512_castpd_ps(_mm512_unpacklo_pd(
            _mm512_castps_pd(a0),
            _mm512_castps_pd(a2),
        ));
        v[ly * 4 + 1] = _mm512_castpd_ps(_mm512_unpackhi_pd(
            _mm512_castps_pd(a0),
            _mm512_castps_pd(a2),
        ));
        v[ly * 4 + 2] = _mm512_castpd_ps(_mm512_unpacklo_pd(
            _mm512_castps_pd(a1),
            _mm512_castps_pd(a3),
        ));
        v[ly * 4 + 3] = _mm512_castpd_ps(_mm512_unpackhi_pd(
            _mm512_castps_pd(a1),
            _mm512_castps_pd(a3),
        ));
    }
    macro_rules! cas512 {
        ($a:expr, $b:expr) => {{
            let xa = v[$a];
            let xb = v[$b];
            v[$a] = _mm512_min_ps(xa, xb);
            v[$b] = _mm512_max_ps(xa, xb);
        }};
    }
    cas512!(0, 1);
    cas512!(2, 3);
    cas512!(4, 5);
    cas512!(6, 7);
    cas512!(8, 9);
    cas512!(10, 11);
    cas512!(12, 13);
    cas512!(14, 15);
    cas512!(0, 2);
    cas512!(4, 6);
    cas512!(8, 10);
    cas512!(12, 14);
    cas512!(1, 3);
    cas512!(5, 7);
    cas512!(9, 11);
    cas512!(13, 15);
    cas512!(0, 4);
    cas512!(8, 12);
    cas512!(1, 5);
    cas512!(9, 13);
    cas512!(2, 6);
    cas512!(10, 14);
    cas512!(3, 7);
    cas512!(11, 15);
    cas512!(0, 8);
    cas512!(1, 9);
    cas512!(2, 10);
    cas512!(3, 11);
    cas512!(4, 12);
    cas512!(5, 13);
    cas512!(6, 14);
    cas512!(7, 15);
    cas512!(5, 10);
    cas512!(6, 9);
    cas512!(3, 12);
    cas512!(13, 14);
    cas512!(7, 11);
    cas512!(1, 2);
    cas512!(4, 8);
    cas512!(1, 4);
    cas512!(7, 13);
    cas512!(2, 8);
    cas512!(11, 14);
    cas512!(2, 4);
    cas512!(5, 6);
    cas512!(9, 10);
    cas512!(11, 13);
    cas512!(3, 8);
    cas512!(7, 12);
    cas512!(6, 8);
    cas512!(10, 12);
    cas512!(3, 5);
    cas512!(7, 9);
    cas512!(3, 4);
    cas512!(5, 6);
    cas512!(7, 8);
    cas512!(9, 10);
    cas512!(11, 12);
    cas512!(6, 7);
    cas512!(8, 9);

    // Transpose lanes back from (t0,t4,t8,t12, t1,t5,t9,t13, ...) to canonical (t0..t15)
    // so PreparedBlock16 layout is identical across every SIMD tier.
    let perm = _mm512_setr_epi32(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);
    let mut out = [[0.0f32; 16]; 16];
    for k in 0..16 {
        _mm512_storeu_ps(&mut out[k], _mm512_permutexvar_ps(perm, v[k]));
    }
    out
}

/// Zero-gather AVX-512 L0 `SwdLite` evaluation against canonical `ref_soa`.
#[cfg(all(target_arch = "x86_64", feature = "avx512"))]
#[archmage::arcane(import_intrinsics)]
fn eval_swd_l0_16tiles_v4(
    _token: archmage::X64V4Token,
    ref_soa: &[[f32; 16]; 16],
    dy0: &[f32; 256],
) -> f64 {
    let mut v = [_mm512_setzero_ps(); 16];
    for ly in 0..4usize {
        let r0 = _mm512_loadu_ps(dy0[ly * 16..ly * 16 + 16].try_into().unwrap());
        let r1 = _mm512_loadu_ps(dy0[(ly + 4) * 16..(ly + 4) * 16 + 16].try_into().unwrap());
        let r2 = _mm512_loadu_ps(dy0[(ly + 8) * 16..(ly + 8) * 16 + 16].try_into().unwrap());
        let r3 = _mm512_loadu_ps(dy0[(ly + 12) * 16..(ly + 12) * 16 + 16].try_into().unwrap());
        let a0 = _mm512_unpacklo_ps(r0, r1);
        let a1 = _mm512_unpackhi_ps(r0, r1);
        let a2 = _mm512_unpacklo_ps(r2, r3);
        let a3 = _mm512_unpackhi_ps(r2, r3);
        v[ly * 4] = _mm512_castpd_ps(_mm512_unpacklo_pd(
            _mm512_castps_pd(a0),
            _mm512_castps_pd(a2),
        ));
        v[ly * 4 + 1] = _mm512_castpd_ps(_mm512_unpackhi_pd(
            _mm512_castps_pd(a0),
            _mm512_castps_pd(a2),
        ));
        v[ly * 4 + 2] = _mm512_castpd_ps(_mm512_unpacklo_pd(
            _mm512_castps_pd(a1),
            _mm512_castps_pd(a3),
        ));
        v[ly * 4 + 3] = _mm512_castpd_ps(_mm512_unpackhi_pd(
            _mm512_castps_pd(a1),
            _mm512_castps_pd(a3),
        ));
    }
    macro_rules! cas512 {
        ($a:expr, $b:expr) => {{
            let xa = v[$a];
            let xb = v[$b];
            v[$a] = _mm512_min_ps(xa, xb);
            v[$b] = _mm512_max_ps(xa, xb);
        }};
    }
    cas512!(0, 1);
    cas512!(2, 3);
    cas512!(4, 5);
    cas512!(6, 7);
    cas512!(8, 9);
    cas512!(10, 11);
    cas512!(12, 13);
    cas512!(14, 15);
    cas512!(0, 2);
    cas512!(4, 6);
    cas512!(8, 10);
    cas512!(12, 14);
    cas512!(1, 3);
    cas512!(5, 7);
    cas512!(9, 11);
    cas512!(13, 15);
    cas512!(0, 4);
    cas512!(8, 12);
    cas512!(1, 5);
    cas512!(9, 13);
    cas512!(2, 6);
    cas512!(10, 14);
    cas512!(3, 7);
    cas512!(11, 15);
    cas512!(0, 8);
    cas512!(1, 9);
    cas512!(2, 10);
    cas512!(3, 11);
    cas512!(4, 12);
    cas512!(5, 13);
    cas512!(6, 14);
    cas512!(7, 15);
    cas512!(5, 10);
    cas512!(6, 9);
    cas512!(3, 12);
    cas512!(13, 14);
    cas512!(7, 11);
    cas512!(1, 2);
    cas512!(4, 8);
    cas512!(1, 4);
    cas512!(7, 13);
    cas512!(2, 8);
    cas512!(11, 14);
    cas512!(2, 4);
    cas512!(5, 6);
    cas512!(9, 10);
    cas512!(11, 13);
    cas512!(3, 8);
    cas512!(7, 12);
    cas512!(6, 8);
    cas512!(10, 12);
    cas512!(3, 5);
    cas512!(7, 9);
    cas512!(3, 4);
    cas512!(5, 6);
    cas512!(7, 8);
    cas512!(9, 10);
    cas512!(11, 12);
    cas512!(6, 7);
    cas512!(8, 9);

    let perm = _mm512_setr_epi32(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);
    let abs_mask = _mm512_set1_epi32(0x7fff_ffff);
    let mut w1 = _mm512_setzero_ps();
    for k in 0..16 {
        let vr = _mm512_loadu_ps(&ref_soa[k]);
        let vd = _mm512_permutexvar_ps(perm, v[k]);
        let diff = _mm512_castsi512_ps(_mm512_and_epi32(
            _mm512_castps_si512(_mm512_sub_ps(vr, vd)),
            abs_mask,
        ));
        w1 = _mm512_add_ps(w1, diff);
    }
    let inv16 = _mm512_set1_ps(1.0 / 16.0);
    let w1s = _mm512_mul_ps(w1, inv16);
    let mut arr = [0.0f32; 16];
    _mm512_storeu_ps(&mut arr, _mm512_mul_ps(w1s, w1s));
    sum_arr16_split8_f64(arr)
}

#[attune(_*_t, +v4(cfg(avx512)), define(f32x8, f32x16))]
fn prepare_block16_impl(
    token: Token,
    ry0: &[f32; 256],
    ra0: &[f32; 256],
    rb0: &[f32; 256],
    need_swd_l0: bool,
    need_swd_l1: bool,
    need_p8_std: bool,
) -> PreparedBlock16 {
    let mut ry0_swd_soa = [[0.0f32; 16]; 16];
    if need_swd_l0 {
        #[cfg(all(target_arch = "x86_64", feature = "avx512"))]
        let done_v4 = if let Some(v4) = archmage::X64V4Token::summon() {
            ry0_swd_soa = sort_l0_16tiles_v4(v4, ry0);
            true
        } else {
            false
        };
        #[cfg(not(all(target_arch = "x86_64", feature = "avx512")))]
        let done_v4 = false;
        if !done_v4 {
            ry0_swd_soa = pack_l0_16tiles_soa(ry0);
            let mut v = [f32x16::zero_t(token); 16];
            for k in 0..16 {
                v[k] = f32x16::load_t(token, &ry0_swd_soa[k]);
            }
            sort16_x8!(v);
            for k in 0..16 {
                v[k].store(&mut ry0_swd_soa[k]);
            }
        }
    }

    let (mut ry1_l, mut ry1_h, mut ry1_v, mut ry1_d) =
        ([0.0f32; 64], [0.0f32; 64], [0.0f32; 64], [0.0f32; 64]);
    let (mut ra1_l, mut rb1_l) = ([0.0f32; 64], [0.0f32; 64]);
    #[cfg(all(target_arch = "x86_64", feature = "avx512"))]
    let haar_v4 = if let Some(v4) = archmage::X64V4Token::summon() {
        haar2d_16x16_full_v4(v4, ry0, &mut ry1_l, &mut ry1_h, &mut ry1_v, &mut ry1_d);
        haar2d_16x16_ll_v4(v4, ra0, &mut ra1_l);
        haar2d_16x16_ll_v4(v4, rb0, &mut rb1_l);
        true
    } else {
        false
    };
    #[cfg(not(all(target_arch = "x86_64", feature = "avx512")))]
    let haar_v4 = false;
    if !haar_v4 {
        haar2d_16x16_full_t!(token, ry0, ry1_l, ry1_h, ry1_v, ry1_d);
        haar2d_16x16_ll_t!(token, ra0, ra1_l);
        haar2d_16x16_ll_t!(token, rb0, rb1_l);
    }

    let mut ry1_tl = [[0.0f32; 16]; 4];
    let mut ry1_th = [[0.0f32; 16]; 4];
    let mut ry1_tv = [[0.0f32; 16]; 4];
    let mut ry1_td = [[0.0f32; 16]; 4];
    let mut ra1_tl = [[0.0f32; 16]; 4];
    let mut rb1_tl = [[0.0f32; 16]; 4];
    let mut rg1 = [((0.0f32, 0.0f32), (0.0f32, 0.0f32)); 4];

    for ti in 0..4 {
        let ty = ti >> 1;
        let tx = ti & 1;
        ry1_tl[ti] = extract_4x4_from_8x8(&ry1_l, tx, ty);
        ry1_th[ti] = extract_4x4_from_8x8(&ry1_h, tx, ty);
        ry1_tv[ti] = extract_4x4_from_8x8(&ry1_v, tx, ty);
        ry1_td[ti] = extract_4x4_from_8x8(&ry1_d, tx, ty);
        if need_swd_l1 {
            ra1_tl[ti] = extract_4x4_from_8x8(&ra1_l, tx, ty);
            rb1_tl[ti] = extract_4x4_from_8x8(&rb1_l, tx, ty);
        }
        rg1[ti] = tile_coact_gains_t!(token, &ry1_th[ti], &ry1_tv[ti], &ry1_td[ti], &ry1_tl[ti]);
    }

    let mut l1_swd_soa = [[0.0f32; 12]; 16];
    if need_swd_l1 {
        let l1_full = pack_12tiles_from_arrays([
            &ry1_tl[0], &ry1_tl[1], &ry1_tl[2], &ry1_tl[3], &ra1_tl[0], &ra1_tl[1], &ra1_tl[2],
            &ra1_tl[3], &rb1_tl[0], &rb1_tl[1], &rb1_tl[2], &rb1_tl[3],
        ]);
        let mut v = [f32x16::zero_t(token); 16];
        for k in 0..16 {
            v[k] = f32x16::load_t(token, &l1_full[k]);
        }
        sort16_x8!(v);
        for k in 0..16 {
            let arr = v[k].to_array();
            l1_swd_soa[k].copy_from_slice(&arr[0..12]);
        }
    }

    let (mut ry2_l, mut ry2_h, mut ry2_v, mut ry2_d) =
        ([0.0f32; 16], [0.0f32; 16], [0.0f32; 16], [0.0f32; 16]);
    let (mut ra2_l, mut rb2_l) = ([0.0f32; 16], [0.0f32; 16]);
    haar2d_8x8_full(&ry1_l, &mut ry2_l, &mut ry2_h, &mut ry2_v, &mut ry2_d);
    haar2d_8x8_ll(&ra1_l, &mut ra2_l);
    haar2d_8x8_ll(&rb1_l, &mut rb2_l);
    let rg2 = tile_coact_gains_t!(token, &ry2_h, &ry2_v, &ry2_d, &ry2_l);

    let (mut ry3_l, mut ry3_h, mut ry3_v, mut ry3_d) =
        ([0.0f32; 4], [0.0f32; 4], [0.0f32; 4], [0.0f32; 4]);
    let (mut ra3_l, mut rb3_l) = ([0.0f32; 4], [0.0f32; 4]);
    haar2d_4x4_full(&ry2_l, &mut ry3_l, &mut ry3_h, &mut ry3_v, &mut ry3_d);
    haar2d_4x4_ll(&ra2_l, &mut ra3_l);
    haar2d_4x4_ll(&rb2_l, &mut rb3_l);

    let ry4 = 0.25 * (ry3_l[0] + ry3_l[1] + ry3_l[2] + ry3_l[3]) as f64;
    let ra4 = 0.25 * (ra3_l[0] + ra3_l[1] + ra3_l[2] + ra3_l[3]) as f64;
    let rb4 = 0.25 * (rb3_l[0] + rb3_l[1] + rb3_l[2] + rb3_l[3]) as f64;

    let ry4_h = 0.25 * ((ry3_l[0] + ry3_l[1]) - (ry3_l[2] + ry3_l[3]));
    let ry4_v = 0.25 * ((ry3_l[0] + ry3_l[2]) - (ry3_l[1] + ry3_l[3]));
    let ry4_d = 0.25 * ((ry3_l[0] + ry3_l[3]) - (ry3_l[1] + ry3_l[2]));

    // Cumulative multi-scale Haar energy (exact Parseval 4x4/8x8/16x16 block variance)
    // with per-scale Rational Weber FLAT_K2 = [0.000503, 0.001303, 0.002951].
    let mut e_l1 = [0.0f32; 64];
    for i in 0..64 {
        e_l1[i] = ry1_h[i] * ry1_h[i] + ry1_v[i] * ry1_v[i] + ry1_d[i] * ry1_d[i];
    }
    let mut e_l2 = [0.0f32; 16];
    let mut wf2 = [0.0f32; 16];
    for y in 0..4usize {
        for x in 0..4usize {
            let i = y * 4 + x;
            let r0 = (2 * y) * 8 + 2 * x;
            let r1 = (2 * y + 1) * 8 + 2 * x;
            let mean_e1 = 0.25 * (e_l1[r0] + e_l1[r0 + 1] + e_l1[r1] + e_l1[r1 + 1]);
            e_l2[i] = mean_e1 + (ry2_h[i] * ry2_h[i] + ry2_v[i] * ry2_v[i] + ry2_d[i] * ry2_d[i]);
            wf2[i] = 1.0 / (1.0 + e_l2[i] * INV_FLAT_K2[0]);
        }
    }
    let mut e_l3 = [0.0f32; 4];
    let mut wf3 = [0.0f32; 4];
    for y in 0..2usize {
        for x in 0..2usize {
            let i = y * 2 + x;
            let r0 = (2 * y) * 4 + 2 * x;
            let r1 = (2 * y + 1) * 4 + 2 * x;
            let mean_e2 = 0.25 * (e_l2[r0] + e_l2[r0 + 1] + e_l2[r1] + e_l2[r1 + 1]);
            e_l3[i] = mean_e2 + (ry3_h[i] * ry3_h[i] + ry3_v[i] * ry3_v[i] + ry3_d[i] * ry3_d[i]);
            wf3[i] = 1.0 / (1.0 + e_l3[i] * INV_FLAT_K2[1]);
        }
    }
    let mean_e3 = 0.25 * (e_l3[0] + e_l3[1] + e_l3[2] + e_l3[3]);
    let e_l4 = mean_e3 + (ry4_h * ry4_h + ry4_v * ry4_v + ry4_d * ry4_d);
    let wf4 = (1.0 / (1.0 + e_l4 * INV_FLAT_K2[2])) as f64;

    let ref_p8_std = if need_p8_std {
        [
            subblock8_std_t!(token, ry0, 0, 0),
            subblock8_std_t!(token, ry0, 1, 0),
            subblock8_std_t!(token, ry0, 0, 1),
            subblock8_std_t!(token, ry0, 1, 1),
        ]
    } else {
        [0.0; 4]
    };

    let mut rg1_sum = 0.0f64;
    for i in 0..64 {
        rg1_sum += (2.0 * (ry1_h[i].abs() + ry1_v[i].abs() + ry1_d[i].abs())) as f64;
    }
    let mut rg2_sum = 0.0f64;
    for i in 0..16 {
        rg2_sum += (2.0 * (ry2_h[i].abs() + ry2_v[i].abs() + ry2_d[i].abs())) as f64;
    }
    let mut rg3_sum = 0.0f64;
    for i in 0..4 {
        rg3_sum += (2.0 * (ry3_h[i].abs() + ry3_v[i].abs() + ry3_d[i].abs())) as f64;
    }
    let ref_g = [rg1_sum, rg2_sum, rg3_sum];

    PreparedBlock16 {
        ry0: *ry0,
        ra0: *ra0,
        rb0: *rb0,
        ry0_swd_soa,
        ry1_l,
        ry1_h,
        ry1_v,
        ry1_d,
        ra1_l,
        rb1_l,
        l1_swd_soa,
        rg1,
        ry2_l,
        ry2_h,
        ry2_v,
        ry2_d,
        ra2_l,
        rb2_l,
        rg2,
        ry3_l,
        ry3_h,
        ry3_v,
        ry3_d,
        ra3_l,
        rb3_l,
        ry4,
        ry4_h,
        ry4_v,
        ry4_d,
        ra4,
        rb4,
        wf2,
        wf3,
        wf4,
        ref_p8_std,
        ref_g,
    }
}

impl PreparedBlock16 {
    #[cfg(test)]
    pub(crate) fn new(ry0: &[f32; 256], ra0: &[f32; 256], rb0: &[f32; 256]) -> Self {
        Self::new_with_flags(ry0, ra0, rb0, true, true, true)
    }

    pub(crate) fn new_with_flags(
        ry0: &[f32; 256],
        ra0: &[f32; 256],
        rb0: &[f32; 256],
        need_swd_l0: bool,
        need_swd_l1: bool,
        need_p8_std: bool,
    ) -> Self {
        attuned!(
            prepare_block16_impl(ry0, ra0, rb0, need_swd_l0, need_swd_l1, need_p8_std),
            [_v4(cfg(avx512)), _v3, _neon, _wasm128, _scalar]
        )
    }
}

/// Optional per-`16×16`-block spatial error density coefficients.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Block16MapCoeffs {
    pub(crate) w_l0_hf: f32,
    pub(crate) w_l1_detail: f32,
    pub(crate) w_l1_low: f32,
    pub(crate) w_l1_scov: f32,
    pub(crate) w_l1_chroma: f32,
    pub(crate) w_l2_detail: f32,
    pub(crate) w_l2_low: f32,
    pub(crate) w_l2_scov: f32,
    pub(crate) w_l2_chroma: f32,
    pub(crate) gd_floor: f32,
    pub(crate) gl_floor: f32,
}

impl Default for Block16MapCoeffs {
    fn default() -> Self {
        Self {
            w_l0_hf: 0.45,
            w_l1_detail: 1.00,
            w_l1_low: 0.55,
            w_l1_scov: 0.25,
            w_l1_chroma: 0.85,
            w_l2_detail: 0.70,
            w_l2_low: 0.40,
            w_l2_scov: 0.18,
            w_l2_chroma: 0.65,
            gd_floor: 0.18,
            gl_floor: 0.26,
        }
    }
}

#[attune(_*_t, +v4(cfg(avx512)), define(f32x8, f32x16))]
fn eval_block16_prepared_into_impl(
    token: Token,
    r: &PreparedBlock16,
    dy0: &[f32; 256],
    da0: &[f32; 256],
    db0: &[f32; 256],
    out_map_block: Option<(&mut [f32; 256], Block16MapCoeffs)>,
    plan: ModelExecPlan,
    acc: &mut Patch16Acc,
    l1_out: Option<&mut Block16L1Reuse>,
    l2_out: Option<&mut Block16L2>,
) {
    let plan = if out_map_block.is_some() {
        plan.with_map_requirements()
    } else {
        plan
    };
    acc.n_blocks += 1;

    // P0/P4 L0 256-px SIMD
    if plan.base_l0_ych {
        let mut s_y1 = f32x8::zero_t(token);
        let mut s_y2 = f32x8::zero_t(token);
        let mut s_a4 = f32x8::zero_t(token);
        let mut s_b4 = f32x8::zero_t(token);
        for ci in 0..32 {
            let i = ci * 8;
            let ey = (f32x8::load_t(token, r.ry0[i..i + 8].try_into().unwrap())
                - f32x8::load_t(token, dy0[i..i + 8].try_into().unwrap()))
            .abs();
            let ea = f32x8::load_t(token, r.ra0[i..i + 8].try_into().unwrap())
                - f32x8::load_t(token, da0[i..i + 8].try_into().unwrap());
            let eb = f32x8::load_t(token, r.rb0[i..i + 8].try_into().unwrap())
                - f32x8::load_t(token, db0[i..i + 8].try_into().unwrap());
            let ea2 = ea * ea;
            let eb2 = eb * eb;
            s_y1 += ey;
            s_y2 += ey * ey;
            s_a4 += ea2 * ea2;
            s_b4 += eb2 * eb2;
        }
        acc.y_l0_l1 += sum_arr8_f64(s_y1.to_array());
        acc.y_l0_l2 += sum_arr8_f64(s_y2.to_array());
        acc.ch_l0_a4 += sum_arr8_f64(s_a4.to_array());
        acc.ch_l0_b4 += sum_arr8_f64(s_b4.to_array());
    }

    // P5 SwdLite Y L0: ALL 16 tiles sorted in ONE zero-gather f32x16 Green-16 pass!
    let inv16 = f32x16::splat_t(token, 1.0 / 16.0);
    if plan.swd_l0 {
        #[cfg(all(target_arch = "x86_64", feature = "avx512"))]
        let done_v4 = if let Some(v4) = archmage::X64V4Token::summon() {
            acc.swd_y_l0_w1_2 += eval_swd_l0_16tiles_v4(v4, &r.ry0_swd_soa, dy0);
            true
        } else {
            false
        };
        #[cfg(not(all(target_arch = "x86_64", feature = "avx512")))]
        let done_v4 = false;
        if !done_v4 {
            let d_soa = pack_l0_16tiles_soa(dy0);
            let mut vd = [f32x16::zero_t(token); 16];
            for k in 0..16 {
                vd[k] = f32x16::load_t(token, &d_soa[k]);
            }
            sort16_x8!(vd);
            let mut w1 = f32x16::zero_t(token);
            for k in 0..16 {
                let vr = f32x16::load_t(token, &r.ry0_swd_soa[k]);
                w1 += (vr - vd[k]).abs();
            }
            let w1 = w1 * inv16;
            acc.swd_y_l0_w1_2 += sum_arr16_split8_f64((w1 * w1).to_array());
        }
    }

    // L1 Haar (candidate only — reference is cached!)
    let (mut dy1_l, mut dy1_h, mut dy1_v, mut dy1_d) =
        ([0.0f32; 64], [0.0f32; 64], [0.0f32; 64], [0.0f32; 64]);
    let (mut da1_l, mut db1_l) = ([0.0f32; 64], [0.0f32; 64]);
    #[cfg(all(target_arch = "x86_64", feature = "avx512"))]
    let haar_v4 = if let Some(v4) = archmage::X64V4Token::summon() {
        haar2d_16x16_full_v4(v4, dy0, &mut dy1_l, &mut dy1_h, &mut dy1_v, &mut dy1_d);
        haar2d_16x16_ll_v4(v4, da0, &mut da1_l);
        haar2d_16x16_ll_v4(v4, db0, &mut db1_l);
        true
    } else {
        false
    };
    #[cfg(not(all(target_arch = "x86_64", feature = "avx512")))]
    let haar_v4 = false;
    if !haar_v4 {
        haar2d_16x16_full_t!(token, dy0, dy1_l, dy1_h, dy1_v, dy1_d);
        haar2d_16x16_ll_t!(token, da0, da1_l);
        haar2d_16x16_ll_t!(token, db0, db1_l);
    }

    if plan.base_l1_ych {
        let mut sy1 = f32x8::zero_t(token);
        let mut sa1 = f32x8::zero_t(token);
        let mut sb1 = f32x8::zero_t(token);
        for ci in 0..8 {
            let i = ci * 8;
            let ey = f32x8::load_t(token, r.ry1_l[i..i + 8].try_into().unwrap())
                - f32x8::load_t(token, dy1_l[i..i + 8].try_into().unwrap());
            let ea = f32x8::load_t(token, r.ra1_l[i..i + 8].try_into().unwrap())
                - f32x8::load_t(token, da1_l[i..i + 8].try_into().unwrap());
            let eb = f32x8::load_t(token, r.rb1_l[i..i + 8].try_into().unwrap())
                - f32x8::load_t(token, db1_l[i..i + 8].try_into().unwrap());
            sy1 += ey * ey;
            sa1 += ea * ea;
            sb1 += eb * eb;
        }
        acc.y_l1_l2 += sum_arr8_f64(sy1.to_array());
        acc.ch_l1_a2 += sum_arr8_f64(sa1.to_array());
        acc.ch_l1_b2 += sum_arr8_f64(sb1.to_array());
    }

    if plan.ss_l1 {
        let (wm1, wd1, wt1, _) =
            accum_ss_sim_t!(token, &r.ry1_h, &r.ry1_v, &r.ry1_d, &dy1_h, &dy1_v, &dy1_d);
        acc.ss_l1_wm += wm1;
        acc.ss_l1_wd += wd1;
        acc.ss_l1_wt += wt1;
    }

    // L1 2×2 tiles of 4×4
    let mut dy1_tl = [[0.0f32; 16]; 4];
    let mut da1_tl = [[0.0f32; 16]; 4];
    let mut db1_tl = [[0.0f32; 16]; 4];
    let mut l1_tile_g2 = [(0.0f32, 0.0f32, 1.0f32); 4];
    let mut l1_tile_scov = [0.0f32; 4];

    let need_l1_dg = plan.coref_l1 || plan.scov_l1_l || plan.scov_l1_hv || plan.scov_l1_d;
    let need_l1_ch_tiles = plan.ch_l1_cr4 || plan.swd_l1;

    for ti in 0..4 {
        let ty = ti >> 1;
        let tx = ti & 1;
        let rl = extract_4x4_from_8x8(&r.ry1_l, tx, ty);
        let rh = extract_4x4_from_8x8(&r.ry1_h, tx, ty);
        let rv = extract_4x4_from_8x8(&r.ry1_v, tx, ty);
        let rd = extract_4x4_from_8x8(&r.ry1_d, tx, ty);
        let dl = extract_4x4_from_8x8(&dy1_l, tx, ty);
        let dh = extract_4x4_from_8x8(&dy1_h, tx, ty);
        let dv = extract_4x4_from_8x8(&dy1_v, tx, ty);
        let dd = extract_4x4_from_8x8(&dy1_d, tx, ty);
        if plan.swd_l1 {
            dy1_tl[ti] = dl;
        }
        let (ra_t, rb_t, da_t, db_t) = if need_l1_ch_tiles {
            let ra_t = extract_4x4_from_8x8(&r.ra1_l, tx, ty);
            let rb_t = extract_4x4_from_8x8(&r.rb1_l, tx, ty);
            let da_t = extract_4x4_from_8x8(&da1_l, tx, ty);
            let db_t = extract_4x4_from_8x8(&db1_l, tx, ty);
            if plan.swd_l1 {
                da1_tl[ti] = da_t;
                db1_tl[ti] = db_t;
            }
            (ra_t, rb_t, da_t, db_t)
        } else {
            ([0.0; 16], [0.0; 16], [0.0; 16], [0.0; 16])
        };

        let rg = r.rg1[ti];
        let dg = if need_l1_dg {
            tile_coact_gains_t!(token, &dh, &dv, &dd, &dl)
        } else {
            ((0.0, 0.0), (0.0, 0.0))
        };
        if plan.coref_l1 {
            accum_coref_cosym8_t!(
                token, acc.cr_l1, &rl, &dl, &rh, &dh, &rv, &dv, &rd, &dd, rg, dg
            );
        }

        let gl_f = rg.1.1.max(dg.1.1);
        let gd_f = rg.1.0.max(dg.1.0);
        if let Some((_, mc)) = out_map_block.as_ref() {
            let (rgd_m, rgl_m, r_iso) =
                tile_map_gains_t!(token, &rh, &rv, &rd, &rl, mc.gd_floor, mc.gl_floor);
            let (dgd_m, dgl_m, d_iso) =
                tile_map_gains_t!(token, &dh, &dv, &dd, &dl, mc.gd_floor, mc.gl_floor);
            l1_tile_g2[ti] = (rgd_m.max(dgd_m), rgl_m.max(dgl_m), r_iso.min(d_iso));
        }
        let gl = gl_f as f64;
        let gd = gd_f as f64;

        let cl = if plan.scov_l1_l {
            let (cl, _) = tile_scov_16_t!(token, &rl, &dl, SCOV_LUMA_EPS);
            let mcl = cl as f64 * gl;
            let mcl2 = mcl * mcl;
            acc.sc_l1[0] += mcl;
            acc.sc_l1[1] += mcl2;
            acc.sc_l1[2] += mcl2 * mcl2;
            cl
        } else {
            0.0
        };

        let (ch, cv) = if plan.scov_l1_hv {
            let (ch, sh) = tile_scov_16_t!(token, &rh, &dh, SCOV_LUMA_EPS);
            let (cv, sv) = tile_scov_16_t!(token, &rv, &dv, SCOV_LUMA_EPS);
            for (c, s) in [(ch, sh), (cv, sv)] {
                let mc = c as f64 * gd;
                let mc2 = mc * mc;
                let ms = s as f64 * gd;
                let ms2 = ms * ms;
                acc.sc_l1[3] += mc;
                acc.sc_l1[4] += mc2;
                acc.sc_l1[5] += mc2 * mc2;
                acc.sc_l1[6] += ms2 * ms2;
            }
            (ch, cv)
        } else {
            (0.0, 0.0)
        };
        let cd = if plan.scov_l1_d {
            let (cd, _) = tile_scov_16_t!(token, &rd, &dd, SCOV_LUMA_EPS);
            let mcd = cd as f64 * gd;
            let mcd2 = mcd * mcd;
            acc.sc_l1[7] += mcd2;
            acc.sc_l1[8] += mcd2 * mcd2;
            cd
        } else {
            0.0
        };
        if out_map_block.is_some() {
            let (gd_m, gl_m, _) = l1_tile_g2[ti];
            l1_tile_scov[ti] = ((ch + cv + cd) * (1.0 / 3.0) * gd_m) + (cl * gl_m * 0.5);
        }

        if plan.corr_env_l1 {
            let (tc, te_num, te_den) =
                tile_corr_env_16_t!(token, &rl, &dl, &rh, &rv, &rd, &dh, &dv, &dd);
            acc.tc_l1 += tc;
            acc.te_l1_num += te_num;
            acc.te_l1_den += te_den;
        }

        if plan.ch_l1_cr4 {
            let gch2 = f32x16::splat_t(token, rg.1.1 * rg.1.1);
            let ea = f32x16::load_t(token, &ra_t) - f32x16::load_t(token, &da_t);
            let eb = f32x16::load_t(token, &rb_t) - f32x16::load_t(token, &db_t);
            let v2 = gch2 * (ea * ea + eb * eb);
            acc.ch_l1_cr4 += BlockSumExt::sum16_fold8_f64(token, v2 * v2);
        }

        if plan.mad_l1_base {
            let (ds1, cb1) = mad_lo_moments_16_t!(token, &rl, &dl);
            acc.mad_l1_dsig2 += ds1 * ds1;
            let cb1_2 = cb1 * cb1;
            acc.mad_l1_comb4 += cb1_2 * cb1_2;
        }

        if plan.asym_l1_v25 {
            let al1 =
                accum_asym_loss_v24_16_t!(token, &rh, &rv, &rd, &dh, &dv, &dd, rg.0.0, rg.1.0);
            acc.asym_loss_l1_1 += al1[0];
            acc.asym_loss_l1_2 += al1[1];
            acc.asym_loss_l1_r2_4 += al1[2];
            acc.asym_loss_l0_iso_r1_4 += al1[3];
            acc.asym_loss_l1_unm_hv_2 += al1[4];
            acc.asym_loss_l0_hv_4 += al1[5];
            acc.asym_loss_l1_unm_d_2 += al1[6];
        } else if plan.asym_l1_base {
            let al1 = accum_asym_loss_r2_only_16_t!(token, &rh, &rv, &rd, &dh, &dv, &dd, rg.1.0);
            acc.asym_loss_l1_1 += al1[0];
            acc.asym_loss_l1_2 += al1[1];
        }
        if plan.act_l1 {
            let act1 = accum_act_pool_16_t!(
                token, &rh, &rv, &rd, &dh, &dv, &dd, &ra_t, &da_t, &rb_t, &db_t, false
            );
            acc.act_l1_w += act1[0];
            acc.act_l1_rl2 += act1[1];
            acc.act_l1_y4 += act1[3];
        }
    }

    // L1 SwdLite (4 Y + 4 A + 4 B = 12 tiles) -> ONE f32x16 Green-16 sort!
    if plan.swd_l1 {
        let l1_full = pack_12tiles_from_arrays([
            &dy1_tl[0], &dy1_tl[1], &dy1_tl[2], &dy1_tl[3], &da1_tl[0], &da1_tl[1], &da1_tl[2],
            &da1_tl[3], &db1_tl[0], &db1_tl[1], &db1_tl[2], &db1_tl[3],
        ]);
        let mut vd = [f32x16::zero_t(token); 16];
        let mut mr = f32x16::zero_t(token);
        let mut md = f32x16::zero_t(token);
        for k in 0..16 {
            vd[k] = f32x16::load_t(token, &l1_full[k]);
            let r12 = r.l1_swd_soa[k];
            let vr = f32x16::from_array_t(
                token,
                [
                    r12[0], r12[1], r12[2], r12[3], r12[4], r12[5], r12[6], r12[7], r12[8], r12[9],
                    r12[10], r12[11], 0.0, 0.0, 0.0, 0.0,
                ],
            );
            mr += vr;
        }
        sort16_x8!(vd);
        for k in 0..16 {
            md += vd[k];
        }
        mr *= inv16;
        md *= inv16;
        let mut shp = f32x16::zero_t(token);
        for k in 0..16 {
            let r12 = r.l1_swd_soa[k];
            let vr = f32x16::from_array_t(
                token,
                [
                    r12[0], r12[1], r12[2], r12[3], r12[4], r12[5], r12[6], r12[7], r12[8], r12[9],
                    r12[10], r12[11], 0.0, 0.0, 0.0, 0.0,
                ],
            );
            shp += ((vr - mr) - (vd[k] - md)).abs();
        }
        let shp_arr = (shp * inv16).to_array();
        for ti in 0..4 {
            let gch = r.rg1[ti].1.1 as f64;
            let sy = shp_arr[ti] as f64;
            let sy2 = sy * sy;
            acc.swd_y_l1_shp4 += sy2 * sy2;

            let ma = (shp_arr[4 + ti] as f64) * gch;
            let ma2 = ma * ma;
            acc.swd_a_l1_shpm4 += ma2 * ma2;

            let mb = (shp_arr[8 + ti] as f64) * gch;
            let mb2 = mb * mb;
            acc.swd_b_l1_shpm4 += mb2 * mb2;
        }
    }

    // L2 Haar (8×8 -> 4×4, candidate only)
    let (mut dy2_l, mut dy2_h, mut dy2_v, mut dy2_d) =
        ([0.0f32; 16], [0.0f32; 16], [0.0f32; 16], [0.0f32; 16]);
    let (mut da2_l, mut db2_l) = ([0.0f32; 16], [0.0f32; 16]);
    haar2d_8x8_full(&dy1_l, &mut dy2_l, &mut dy2_h, &mut dy2_v, &mut dy2_d);
    haar2d_8x8_ll(&da1_l, &mut da2_l);
    haar2d_8x8_ll(&db1_l, &mut db2_l);

    if plan.base_l2_y {
        let el = f32x16::load_t(token, &r.ry2_l) - f32x16::load_t(token, &dy2_l);
        acc.y_l2_l2 += BlockSumExt::sum16_fold8_f64(token, el * el);
    }

    if plan.ss_l2 {
        let (wm2, wd2, wt2, _) =
            accum_ss_sim_t!(token, &r.ry2_h, &r.ry2_v, &r.ry2_d, &dy2_h, &dy2_v, &dy2_d);
        acc.ss_l2_wm += wm2;
        acc.ss_l2_wd += wd2;
        acc.ss_l2_wt += wt2;
    }

    let rg2 = r.rg2;
    let dg2 = if plan.coref_l2 || plan.scov_l2 {
        tile_coact_gains_t!(token, &dy2_h, &dy2_v, &dy2_d, &dy2_l)
    } else {
        ((0.0, 0.0), (0.0, 0.0))
    };
    if plan.coref_l2 {
        accum_coref_cosym8_t!(
            token, acc.cr_l2, &r.ry2_l, &dy2_l, &r.ry2_h, &dy2_h, &r.ry2_v, &dy2_v, &r.ry2_d,
            &dy2_d, rg2, dg2
        );
    }

    let (cl2, ch2, cv2, cd2) = if plan.scov_l2 {
        let gl2 = rg2.1.1.max(dg2.1.1) as f64;
        let gd2 = rg2.1.0.max(dg2.1.0) as f64;
        let (cl2, _) = tile_scov_16_t!(token, &r.ry2_l, &dy2_l, SCOV_LUMA_EPS);
        let mcl2 = cl2 as f64 * gl2;
        acc.sc_l2[0] += mcl2;
        acc.sc_l2[1] += mcl2 * mcl2;
        let (ch2, sh2) = tile_scov_16_t!(token, &r.ry2_h, &dy2_h, SCOV_LUMA_EPS);
        let (cv2, sv2) = tile_scov_16_t!(token, &r.ry2_v, &dy2_v, SCOV_LUMA_EPS);
        for (c, s) in [(ch2, sh2), (cv2, sv2)] {
            let mc = c as f64 * gd2;
            let mc2 = mc * mc;
            let ms = s as f64 * gd2;
            let ms2 = ms * ms;
            acc.sc_l2[2] += mc;
            acc.sc_l2[3] += mc2;
            acc.sc_l2[4] += mc2 * mc2;
            acc.sc_l2[5] += ms2 * ms2;
        }
        let (cd2, _) = tile_scov_16_t!(token, &r.ry2_d, &dy2_d, SCOV_LUMA_EPS);
        let mcd2 = cd2 as f64 * gd2;
        acc.sc_l2[6] += mcd2 * mcd2;
        (cl2, ch2, cv2, cd2)
    } else {
        (0.0, 0.0, 0.0, 0.0)
    };

    if plan.corr_env_l2 {
        let (tc2, te2_num, te2_den) = tile_corr_env_16_t!(
            token, &r.ry2_l, &dy2_l, &r.ry2_h, &r.ry2_v, &r.ry2_d, &dy2_h, &dy2_v, &dy2_d
        );
        acc.tc_l2 += tc2;
        acc.te_l2_num += te2_num;
        acc.te_l2_den += te2_den;
    }

    if plan.ch_l2_cr {
        let gch2_sq = f32x16::splat_t(token, rg2.1.1 * rg2.1.1);
        let ea = f32x16::load_t(token, &r.ra2_l) - f32x16::load_t(token, &da2_l);
        let eb = f32x16::load_t(token, &r.rb2_l) - f32x16::load_t(token, &db2_l);
        let v2 = gch2_sq * (ea * ea + eb * eb);
        acc.ch_l2_cr2 += BlockSumExt::sum16_fold8_f64(token, v2);
        acc.ch_l2_cr4 += BlockSumExt::sum16_fold8_f64(token, v2 * v2);
    }

    if plan.mad_l2_base {
        let (_, cb2) = mad_lo_moments_16_t!(token, &r.ry2_l, &dy2_l);
        let cb2_2 = cb2 * cb2;
        acc.mad_l2_comb4 += cb2_2 * cb2_2;
    }

    if plan.asym_l2_v25 {
        let al2 = accum_asym_loss_v24_16_t!(
            token, &r.ry2_h, &r.ry2_v, &r.ry2_d, &dy2_h, &dy2_v, &dy2_d, rg2.0.0, rg2.1.0
        );
        acc.asym_loss_l2_1 += al2[0];
        acc.asym_loss_l2_2 += al2[1];
        acc.asym_loss_l2_r2_4 += al2[2];
        acc.asym_loss_l2_unm_hv_2 += al2[4];
        acc.asym_loss_l2_unm_d_2 += al2[6];
    } else if plan.asym_l2_base {
        let al2 = accum_asym_loss_r2_only_16_t!(
            token, &r.ry2_h, &r.ry2_v, &r.ry2_d, &dy2_h, &dy2_v, &dy2_d, rg2.1.0
        );
        acc.asym_loss_l2_1 += al2[0];
        acc.asym_loss_l2_2 += al2[1];
    }
    if plan.act_l2 {
        let act2 = accum_act_pool_16_t!(
            token, &r.ry2_h, &r.ry2_v, &r.ry2_d, &dy2_h, &dy2_v, &dy2_d, &r.ra2_l, &da2_l,
            &r.rb2_l, &db2_l, true
        );
        acc.act_l2_w += act2[0];
        acc.act_l2_rl2 += act2[1];
        acc.act_l2_y2 += act2[2];
        acc.act_l2_c2 += act2[4];
    }
    if plan.flat_l2 {
        let fc2 = accum_flat_ch_weighted_16_t!(token, &r.wf2, &r.ra2_l, &da2_l, &r.rb2_l, &db2_l);
        acc.flat_l2_a2 += fc2[0];
        acc.flat_l2_b2 += fc2[1];
        acc.flat_l2_b4 += fc2[2];
    }

    // L3 Haar (4×4 -> 2×2, candidate only)
    let (mut dy3_l, mut dy3_h, mut dy3_v, mut dy3_d) =
        ([0.0f32; 4], [0.0f32; 4], [0.0f32; 4], [0.0f32; 4]);
    let (mut da3_l, mut db3_l) = ([0.0f32; 4], [0.0f32; 4]);
    haar2d_4x4_full(&dy2_l, &mut dy3_l, &mut dy3_h, &mut dy3_v, &mut dy3_d);
    haar2d_4x4_ll(&da2_l, &mut da3_l);
    haar2d_4x4_ll(&db2_l, &mut db3_l);

    let (_, wd3, wt3, sd3) =
        accum_ss_sim_t!(token, &r.ry3_h, &r.ry3_v, &r.ry3_d, &dy3_h, &dy3_v, &dy3_d);
    acc.ss_l3_sd += sd3;
    acc.ss_l3_wd += wd3;
    acc.ss_l3_wt += wt3;

    for i in 0..4 {
        let e = (r.ry3_l[i] - dy3_l[i]) as f64;
        let e2 = e * e;
        acc.y_p8_l2 += e2;
        acc.y_p8_l4 += e2 * e2;
    }

    let dy4 = 0.25 * (dy3_l[0] + dy3_l[1] + dy3_l[2] + dy3_l[3]) as f64;
    let ey4_2 = (r.ry4 - dy4) * (r.ry4 - dy4);
    acc.y_p16_l4 += ey4_2 * ey4_2;

    let da4 = 0.25 * (da3_l[0] + da3_l[1] + da3_l[2] + da3_l[3]) as f64;
    let db4 = 0.25 * (db3_l[0] + db3_l[1] + db3_l[2] + db3_l[3]) as f64;
    let ea4_2 = (r.ra4 - da4) * (r.ra4 - da4);
    let eb4_2 = (r.rb4 - db4) * (r.rb4 - db4);
    acc.ch_p16_a2 += ea4_2;
    acc.ch_p16_b2 += eb4_2;
    acc.ch_p16_v2 += ea4_2 + eb4_2;

    if plan.v25_l3_l4 {
        // Zero-halo L3 (4 samples/block): Clean_ActPool L3, Clean_FlatCh L3, Clean_AsymLoss_L3_UnmD_L4, Patch8 ChMean
        for i in 0..4 {
            let rh = r.ry3_h[i] as f64;
            let rv = r.ry3_v[i] as f64;
            let rd = r.ry3_d[i] as f64;
            let dh = dy3_h[i] as f64;
            let dv = dy3_v[i] as f64;
            let dd = dy3_d[i] as f64;
            let ea = (r.ra3_l[i] - da3_l[i]) as f64;
            let eb = (r.rb3_l[i] - db3_l[i]) as f64;
            let ea2 = ea * ea;
            let eb2 = eb * eb;

            // Clean_ActPool L3 (zero-halo)
            let er = (rh * rh + rv * rv + rd * rd).sqrt();
            let ed = (dh * dh + dv * dv + dd * dd).sqrt();
            let wr = er / (er + 0.12) + 0.03;
            let dl = (er - ed).max(0.0);
            let dy2 = (rh - dh) * (rh - dh) + (rv - dv) * (rv - dv) + (rd - dd) * (rd - dd);
            acc.act_l3_w += wr;
            acc.act_l3_rl2 += wr * (dl * dl);
            acc.act_l3_y4 += wr * (dy2 * dy2);
            acc.act_l3_c2 += wr * (ea2 + eb2);

            // Clean_FlatCh L3 (unnormalized area-mean, per-scale FLAT_K2)
            let wf3 = r.wf3[i] as f64;
            acc.flat_l3_a2 += wf3 * ea2;
            acc.flat_l3_b4 += wf3 * (eb2 * eb2);

            // Clean_AsymLoss_L3_UnmD_L4 (zero-halo, strictly contrast loss)
            let d_unm = (rd.abs() - dd.abs()).max(0.0);
            let d_unm2 = d_unm * d_unm;
            acc.asym_loss_l3_unm_d_4 += d_unm2 * d_unm2;

            // Clean_Patch8_ChMean_L4 (ra3_l/rb3_l are exact 8×8 sub-block means)
            let dm2 = ea2 + eb2;
            acc.p8_ch_mean4 += dm2 * dm2;
        }

        // Zero-halo L4 (1 sample/block): Clean_ActPool L4, Clean_FlatCh L4, Clean_AsymLoss_L4_UnmD_L4
        let dy4_h = 0.25 * ((dy3_l[0] + dy3_l[1]) - (dy3_l[2] + dy3_l[3]));
        let dy4_v = 0.25 * ((dy3_l[0] + dy3_l[2]) - (dy3_l[1] + dy3_l[3]));
        let dy4_d = 0.25 * ((dy3_l[0] + dy3_l[3]) - (dy3_l[1] + dy3_l[2]));
        {
            let rh = r.ry4_h as f64;
            let rv = r.ry4_v as f64;
            let rd = r.ry4_d as f64;
            let dh = dy4_h as f64;
            let dv = dy4_v as f64;
            let dd = dy4_d as f64;
            let er = (rh * rh + rv * rv + rd * rd).sqrt();
            let ed = (dh * dh + dv * dv + dd * dd).sqrt();
            let wr = er / (er + 0.12) + 0.03;
            let dl = (er - ed).max(0.0);
            let dy2 = (rh - dh) * (rh - dh) + (rv - dv) * (rv - dv) + (rd - dd) * (rd - dd);
            acc.act_l4_w += wr;
            acc.act_l4_rl2 += wr * (dl * dl);
            acc.act_l4_y4 += wr * (dy2 * dy2);
            acc.act_l4_c2 += wr * (ea4_2 + eb4_2);

            let d_unm = (rd.abs() - dd.abs()).max(0.0);
            let d_unm2 = d_unm * d_unm;
            acc.asym_loss_l4_unm_d_4 += d_unm2 * d_unm2;
        }
        acc.flat_l4_a2 += r.wf4 * ea4_2;
        acc.flat_l4_b2 += r.wf4 * eb4_2;
    }

    if plan.p8_tex {
        // Clean_Patch8_TexLoss_L4 across the 4 zero-halo 8×8 sub-blocks
        let dist_p8_std = [
            subblock8_std_t!(token, dy0, 0, 0),
            subblock8_std_t!(token, dy0, 1, 0),
            subblock8_std_t!(token, dy0, 0, 1),
            subblock8_std_t!(token, dy0, 1, 1),
        ];
        for sb in 0..4 {
            let stdr = r.ref_p8_std[sb];
            let stdd = dist_p8_std[sb];
            let wt = (stdr - 0.015).max(0.0);
            if wt > 0.0 {
                let closs = (stdr - stdd).max(0.0) / (stdr + 0.02);
                let c2 = closs * closs;
                acc.p8_tex_w += wt;
                acc.p8_tex_loss4 += wt * (c2 * c2);
            }
        }
    }

    // Optional orientation-coherent masked spatial density map for this 16×16 block
    if let Some((dst_map, mc)) = out_map_block {
        let (rgd2_m, rgl2_m, _) = tile_map_gains_t!(
            token,
            &r.ry2_h,
            &r.ry2_v,
            &r.ry2_d,
            &r.ry2_l,
            mc.gd_floor,
            mc.gl_floor
        );
        let (dgd2_m, dgl2_m, _) = tile_map_gains_t!(
            token,
            &dy2_h,
            &dy2_v,
            &dy2_d,
            &dy2_l,
            mc.gd_floor,
            mc.gl_floor
        );
        let gd2_map = rgd2_m.max(dgd2_m);
        let gl2_map = rgl2_m.max(dgl2_m);
        let l2_scov = ((ch2 + cv2 + cd2) * (1.0 / 3.0) * gd2_map) + (cl2 * gl2_map * 0.5);
        let mut l2_cell = [0.0f32; 16];
        let mut l2_e2_sum = 0.0f32;
        for c2 in 0..16 {
            let eh = r.ry2_h[c2] - dy2_h[c2];
            let ev = r.ry2_v[c2] - dy2_v[c2];
            let ed = r.ry2_d[c2] - dy2_d[c2];
            let el = r.ry2_l[c2] - dy2_l[c2];
            let ea = r.ra2_l[c2] - da2_l[c2];
            let eb = r.rb2_l[c2] - db2_l[c2];
            let e_det2 = (0.5 * (eh * eh + ev * ev) + 0.5 * ed * ed) * (gd2_map * gd2_map);
            let e_low2 = (el * el) * (gl2_map * gl2_map);
            let e_ch2 = (ea * ea + eb * eb) * (gl2_map * gl2_map);
            l2_cell[c2] = mc.w_l2_detail * e_det2 + mc.w_l2_low * e_low2 + mc.w_l2_chroma * e_ch2;
            l2_e2_sum += e_det2 + e_low2;
        }
        if l2_scov > 0.0 && l2_e2_sum > 1e-18 {
            let sc_scale = (mc.w_l2_scov * l2_scov * l2_scov) / l2_e2_sum;
            for c2 in 0..16 {
                let eh = r.ry2_h[c2] - dy2_h[c2];
                let ev = r.ry2_v[c2] - dy2_v[c2];
                let ed = r.ry2_d[c2] - dy2_d[c2];
                let el = r.ry2_l[c2] - dy2_l[c2];
                let w_e = (0.5 * (eh * eh + ev * ev) + 0.5 * ed * ed) * (gd2_map * gd2_map)
                    + (el * el) * (gl2_map * gl2_map);
                l2_cell[c2] += w_e * sc_scale;
            }
        }

        let mut l1_cell = [0.0f32; 64];
        let mut l1_cell_g = [0.0f32; 64];
        for ti in 0..4 {
            let ty = ti >> 1;
            let tx = ti & 1;
            let (gd1, gl1, tile_iso) = l1_tile_g2[ti];
            let iso_scale2 = tile_iso;
            let mut tile_e2 = 0.0f32;
            let mut tile_det2 = [0.0f32; 16];
            for ly in 0..4 {
                for lx in 0..4 {
                    let cy = ty * 4 + ly;
                    let cx = tx * 4 + lx;
                    let c1 = cy * 8 + cx;
                    let eh = r.ry1_h[c1] - dy1_h[c1];
                    let ev = r.ry1_v[c1] - dy1_v[c1];
                    let ed = r.ry1_d[c1] - dy1_d[c1];
                    let el = r.ry1_l[c1] - dy1_l[c1];
                    let ea = r.ra1_l[c1] - da1_l[c1];
                    let eb = r.rb1_l[c1] - db1_l[c1];

                    let r_ac2 = (r.ry1_h[c1] * r.ry1_h[c1]
                        + r.ry1_v[c1] * r.ry1_v[c1]
                        + r.ry1_d[c1] * r.ry1_d[c1])
                        * (1.0 / 3.0);
                    let d_ac2 =
                        (dy1_h[c1] * dy1_h[c1] + dy1_v[c1] * dy1_v[c1] + dy1_d[c1] * dy1_d[c1])
                            * (1.0 / 3.0);
                    let min_ac2 = r_ac2.min(d_ac2);
                    let g_loc = 1.0 / (1.0 + (min_ac2 * iso_scale2) / (0.035 * 0.035));
                    let g_loc_amp = g_loc.sqrt().sqrt();
                    let g_d_eff = (gd1 * g_loc_amp).max(mc.gd_floor);
                    let g_l_eff = (gl1 * (0.65 + 0.35 * g_loc_amp)).max(mc.gl_floor);
                    let g_d_eff2 = g_d_eff * g_d_eff;
                    let g_l_eff2 = g_l_eff * g_l_eff;
                    l1_cell_g[c1] = g_d_eff2;

                    let e_det2 = (0.5 * (eh * eh + ev * ev) + 0.5 * ed * ed) * g_d_eff2;
                    let e_low2 = (el * el) * g_l_eff2;
                    let e_ch2 = (ea * ea + eb * eb) * g_l_eff2;
                    tile_det2[ly * 4 + lx] = e_det2 + e_low2;
                    tile_e2 += e_det2 + e_low2;
                    l1_cell[c1] =
                        mc.w_l1_detail * e_det2 + mc.w_l1_low * e_low2 + mc.w_l1_chroma * e_ch2;
                }
            }
            let sc1 = l1_tile_scov[ti];
            if sc1 > 0.0 && tile_e2 > 1e-18 {
                let sc_scale = (mc.w_l1_scov * sc1 * sc1) / tile_e2;
                for ly in 0..4 {
                    for lx in 0..4 {
                        let c1 = (ty * 4 + ly) * 8 + (tx * 4 + lx);
                        l1_cell[c1] += tile_det2[ly * 4 + lx] * sc_scale;
                    }
                }
            }
        }

        for py in 0..16 {
            let cy = py >> 1;
            let c2y = py >> 2;
            let prow = py * 16;
            for px in 0..16 {
                let cx = px >> 1;
                let c2x = px >> 2;
                let idx = prow + px;
                let c1 = cy * 8 + cx;
                let c2 = c2y * 4 + c2x;
                let ti = ((cy >> 2) << 1) | (cx >> 2);
                let gl1 = l1_tile_g2[ti].1;

                let ey = r.ry0[idx] - dy0[idx];
                let ey_dc = r.ry1_l[c1] - dy1_l[c1];
                let ey_hf = ey - ey_dc;
                let ea = r.ra0[idx] - da0[idx];
                let eb = r.rb0[idx] - db0[idx];
                let px_hf2 =
                    (ey_hf * ey_hf) * l1_cell_g[c1] + 0.35 * (ea * ea + eb * eb) * (gl1 * gl1);

                let total_e2 = mc.w_l0_hf * px_hf2 + l1_cell[c1] + l2_cell[c2];
                dst_map[idx] = total_e2.max(0.0);
            }
        }
    }

    if let Some(l1) = l1_out {
        l1.dy1_l = dy1_l;
        l1.dy1_v = dy1_h;
        l1.da1_l = da1_l;
        l1.db1_l = db1_l;
    }
    if let Some(l2) = l2_out {
        l2.dy = dy2_l;
        l2.dy_h = dy2_h;
        l2.dy_v = dy2_v;
        l2.da = da2_l;
        l2.db = db2_l;
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_block16_prepared_into(
    r: &PreparedBlock16,
    dy0: &[f32; 256],
    da0: &[f32; 256],
    db0: &[f32; 256],
    out_map_block: Option<(&mut [f32; 256], Block16MapCoeffs)>,
    plan: ModelExecPlan,
    acc: &mut Patch16Acc,
    l1_out: Option<&mut Block16L1Reuse>,
    l2_out: Option<&mut Block16L2>,
) {
    attuned!(
        eval_block16_prepared_into_impl(r, dy0, da0, db0, out_map_block, plan, acc, l1_out, l2_out),
        [_v4(cfg(avx512)), _v3, _neon, _wasm128, _scalar]
    )
}

pub(crate) fn eval_block16_prepared_with_opt_map_mode(
    r: &PreparedBlock16,
    dy0: &[f32; 256],
    da0: &[f32; 256],
    db0: &[f32; 256],
    out_map_block: Option<(&mut [f32; 256], Block16MapCoeffs)>,
    compute_v25_extra: bool,
) -> (Patch16Acc, Block16L2) {
    let plan = if compute_v25_extra {
        ModelExecPlan::FULL
    } else {
        ModelExecPlan::FULL.with_v25_disabled()
    };
    let mut acc = Patch16Acc::default();
    let mut l2 = Block16L2 {
        dy: [0.0; 16],
        dy_h: [0.0; 16],
        dy_v: [0.0; 16],
        da: [0.0; 16],
        db: [0.0; 16],
    };
    eval_block16_prepared_into(
        r,
        dy0,
        da0,
        db0,
        out_map_block,
        plan,
        &mut acc,
        None,
        Some(&mut l2),
    );
    (acc, l2)
}
