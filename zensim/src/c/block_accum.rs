//! Pure safe-Rust `4×4` tile SIMD helpers, bitonic `sort16_x8`, and `4×4`/`8×8` Haar kernels.

use archmage::prelude::*;

use crate::c::features::{COACT_SIG_1, COACT_SIG_2, SS_CM, SS_CS};

macro_rules! sort16_x8 {
    ($v:ident) => {{
        macro_rules! cas {
            ($a:expr, $b:expr) => {{
                let xa = $v[$a];
                let xb = $v[$b];
                $v[$a] = xa.min(xb);
                $v[$b] = xa.max(xb);
            }};
        }
        cas!(0, 1);
        cas!(2, 3);
        cas!(4, 5);
        cas!(6, 7);
        cas!(8, 9);
        cas!(10, 11);
        cas!(12, 13);
        cas!(14, 15);
        cas!(0, 2);
        cas!(4, 6);
        cas!(8, 10);
        cas!(12, 14);
        cas!(1, 3);
        cas!(5, 7);
        cas!(9, 11);
        cas!(13, 15);
        cas!(0, 4);
        cas!(8, 12);
        cas!(1, 5);
        cas!(9, 13);
        cas!(2, 6);
        cas!(10, 14);
        cas!(3, 7);
        cas!(11, 15);
        cas!(0, 8);
        cas!(1, 9);
        cas!(2, 10);
        cas!(3, 11);
        cas!(4, 12);
        cas!(5, 13);
        cas!(6, 14);
        cas!(7, 15);
        cas!(5, 10);
        cas!(6, 9);
        cas!(3, 12);
        cas!(13, 14);
        cas!(7, 11);
        cas!(1, 2);
        cas!(4, 8);
        cas!(1, 4);
        cas!(7, 13);
        cas!(2, 8);
        cas!(11, 14);
        cas!(2, 4);
        cas!(5, 6);
        cas!(9, 10);
        cas!(11, 13);
        cas!(3, 8);
        cas!(7, 12);
        cas!(6, 8);
        cas!(10, 12);
        cas!(3, 5);
        cas!(7, 9);
        cas!(3, 4);
        cas!(5, 6);
        cas!(7, 8);
        cas!(9, 10);
        cas!(11, 12);
        cas!(6, 7);
        cas!(8, 9);
    }};
}

macro_rules! tile_coact_gains_t {
    ($tok:expr, $bh:expr, $bv:expr, $bd:expr, $bl:expr) => {{
        let bh: &[f32; 16] = $bh;
        let bv: &[f32; 16] = $bv;
        let bd: &[f32; 16] = $bd;
        let bl: &[f32; 16] = $bl;
        let h0 = f32x8::load_t($tok, bh[0..8].try_into().unwrap());
        let h1 = f32x8::load_t($tok, bh[8..16].try_into().unwrap());
        let v0 = f32x8::load_t($tok, bv[0..8].try_into().unwrap());
        let v1 = f32x8::load_t($tok, bv[8..16].try_into().unwrap());
        let d0 = f32x8::load_t($tok, bd[0..8].try_into().unwrap());
        let d1 = f32x8::load_t($tok, bd[8..16].try_into().unwrap());
        let l0 = f32x8::load_t($tok, bl[0..8].try_into().unwrap());
        let l1 = f32x8::load_t($tok, bl[8..16].try_into().unwrap());

        let sh2 = sum_arr8_f32((h0 * h0 + h1 * h1).to_array());
        let sv2 = sum_arr8_f32((v0 * v0 + v1 * v1).to_array());
        let sd2 = sum_arr8_f32((d0 * d0 + d1 * d1).to_array());
        let mu = sum_arr8_f32((l0 + l1).to_array()) * (1.0 / 16.0);
        let vmu = f32x8::splat_t($tok, mu);
        let dl0 = l0 - vmu;
        let dl1 = l1 - vmu;
        let sl2 = sum_arr8_f32((dl0 * dl0 + dl1 * dl1).to_array());

        let e_iso = ((sh2 + sv2 + sd2) * (1.0 / 16.0)).max(0.0).sqrt();
        let e_l = (sl2 * (1.0 / 16.0)).max(0.0).sqrt();
        let a = (sh2 * (1.0 / 16.0)).max(0.0).sqrt();
        let b = (sv2 * (1.0 / 16.0)).max(0.0).sqrt();
        let c = (sd2 * (1.0 / 16.0)).max(0.0).sqrt();
        let hi_ab = a.max(b);
        let lo_ab = a.min(b);
        let r_max = hi_ab.max(c);
        let r_mid = lo_ab.max(hi_ab.min(c));
        let iso_co = 0.25 + 0.75 * (r_mid / (r_max + 1e-6));
        let e_co = e_iso * iso_co;
        let e_l_co = e_l * iso_co;

        let u1d = (e_co / COACT_SIG_1).min(1e6);
        let u1l = (e_l_co / COACT_SIG_1).min(1e6);
        let u2d = (e_co / COACT_SIG_2).min(1e6);
        let u2l = (e_l_co / COACT_SIG_2).min(1e6);
        (
            (1.0 / (1.0 + u1d), 1.0 / (1.0 + u1l)),
            (1.0 / (1.0 + u2d * u2d), 1.0 / (1.0 + u2l * u2l)),
        )
    }};
}

macro_rules! tile_map_gains_t {
    ($tok:expr, $bh:expr, $bv:expr, $bd:expr, $bl:expr, $gd_floor:expr, $gl_floor:expr) => {{
        let bh: &[f32; 16] = $bh;
        let bv: &[f32; 16] = $bv;
        let bd: &[f32; 16] = $bd;
        let bl: &[f32; 16] = $bl;
        let h0 = f32x8::load_t($tok, bh[0..8].try_into().unwrap());
        let h1 = f32x8::load_t($tok, bh[8..16].try_into().unwrap());
        let v0 = f32x8::load_t($tok, bv[0..8].try_into().unwrap());
        let v1 = f32x8::load_t($tok, bv[8..16].try_into().unwrap());
        let d0 = f32x8::load_t($tok, bd[0..8].try_into().unwrap());
        let d1 = f32x8::load_t($tok, bd[8..16].try_into().unwrap());
        let l0 = f32x8::load_t($tok, bl[0..8].try_into().unwrap());
        let l1 = f32x8::load_t($tok, bl[8..16].try_into().unwrap());

        let sh2 = sum_arr8_f32((h0 * h0 + h1 * h1).to_array());
        let sv2 = sum_arr8_f32((v0 * v0 + v1 * v1).to_array());
        let sd2 = sum_arr8_f32((d0 * d0 + d1 * d1).to_array());
        let mu = sum_arr8_f32((l0 + l1).to_array()) * (1.0 / 16.0);
        let vmu = f32x8::splat_t($tok, mu);
        let dl0 = l0 - vmu;
        let dl1 = l1 - vmu;
        let sl2 = sum_arr8_f32((dl0 * dl0 + dl1 * dl1).to_array());

        let e_iso = ((sh2 + sv2 + sd2) * (1.0 / 16.0)).max(0.0).sqrt();
        let e_l = (sl2 * (1.0 / 16.0)).max(0.0).sqrt();
        let a = (sh2 * (1.0 / 16.0)).max(0.0).sqrt();
        let b = (sv2 * (1.0 / 16.0)).max(0.0).sqrt();
        let c = (sd2 * (1.0 / 16.0)).max(0.0).sqrt();
        let hi_ab = a.max(b);
        let lo_ab = a.min(b);
        let r_max = hi_ab.max(c);
        // Normalize Haar diagonal D (sqrt(2)x higher frequency in 1/f 2D natural textures)
        // and use r_min = min(H, V, D_eq) so crisp orthogonal H+V text strokes & chart borders
        // (high H & V, low D) stay protected while 3-orientation 2D foliage masks strongly.
        let c_eq = (c * 1.6).min(r_max);
        let r_min = lo_ab.min(c_eq);
        let iso_map = 0.20 + 0.80 * (r_min / (r_max + 1e-6));
        let u1d = ((e_iso * iso_map) / COACT_SIG_1).min(1e6);
        let u1l = ((e_l * iso_map) / COACT_SIG_1).min(1e6);
        (
            (1.0 / (1.0 + u1d)).max($gd_floor),
            (1.0 / (1.0 + u1l)).max($gl_floor),
            iso_map,
        )
    }};
}

/// Fused signed contrast-loss ONLY (ZERO Gain!) accumulator over a 4×4 tile:
/// returns `[r2_l1, r2_l2, r2_l4, r1_l4, unm_hv_l2, unm_hv_l4, unm_d_l2, unm_d_l4]`.
macro_rules! accum_asym_loss_r2_only_16_t {
    ($tok:expr, $rh:expr, $rv:expr, $rd:expr, $dh:expr, $dv:expr, $dd:expr, $rg2_d:expr) => {{
        let rh: &[f32; 16] = $rh;
        let rv: &[f32; 16] = $rv;
        let rd: &[f32; 16] = $rd;
        let dh: &[f32; 16] = $dh;
        let dv: &[f32; 16] = $dv;
        let dd: &[f32; 16] = $dd;
        let v_zero = f32x8::zero_t($tok);
        let v_third = f32x8::splat_t($tok, 1.0 / 3.0);
        let v_g2 = f32x8::splat_t($tok, $rg2_d);
        let mut s_r2_1 = v_zero;
        let mut s_r2_2 = v_zero;
        for off in [0usize, 8usize] {
            let vrh = f32x8::load_t($tok, rh[off..off + 8].try_into().unwrap());
            let vrv = f32x8::load_t($tok, rv[off..off + 8].try_into().unwrap());
            let vrd = f32x8::load_t($tok, rd[off..off + 8].try_into().unwrap());
            let vdh = f32x8::load_t($tok, dh[off..off + 8].try_into().unwrap());
            let vdv = f32x8::load_t($tok, dv[off..off + 8].try_into().unwrap());
            let vdd = f32x8::load_t($tok, dd[off..off + 8].try_into().unwrap());

            let rhv2 = vrh * vrh + vrv * vrv;
            let dhv2 = vdh * vdh + vdv * vdv;
            let cr = ((rhv2 + vrd * vrd) * v_third).sqrt();
            let cd = ((dhv2 + vdd * vdd) * v_third).sqrt();
            let iso_loss = (cr - cd).max(v_zero);

            let l_r2 = iso_loss * v_g2;
            s_r2_1 += l_r2;
            s_r2_2 += l_r2 * l_r2;
        }
        [
            sum_arr8_f64(s_r2_1.to_array()),
            sum_arr8_f64(s_r2_2.to_array()),
        ]
    }};
}

macro_rules! accum_asym_loss_v24_16_t {
    ($tok:expr, $rh:expr, $rv:expr, $rd:expr, $dh:expr, $dv:expr, $dd:expr, $rg1_d:expr, $rg2_d:expr) => {{
        let rh: &[f32; 16] = $rh;
        let rv: &[f32; 16] = $rv;
        let rd: &[f32; 16] = $rd;
        let dh: &[f32; 16] = $dh;
        let dv: &[f32; 16] = $dv;
        let dd: &[f32; 16] = $dd;
        let v_zero = f32x8::zero_t($tok);
        let v_half = f32x8::splat_t($tok, 0.5);
        let v_third = f32x8::splat_t($tok, 1.0 / 3.0);
        let v_g1 = f32x8::splat_t($tok, $rg1_d);
        let v_g2 = f32x8::splat_t($tok, $rg2_d);
        let mut s_r2_1 = v_zero;
        let mut s_r2_2 = v_zero;
        let mut s_r2_4 = v_zero;
        let mut s_r1_4 = v_zero;
        let mut s_hv_2 = v_zero;
        let mut s_hv_4 = v_zero;
        let mut s_d_2 = v_zero;
        let mut s_d_4 = v_zero;
        for off in [0usize, 8usize] {
            let vrh = f32x8::load_t($tok, rh[off..off + 8].try_into().unwrap());
            let vrv = f32x8::load_t($tok, rv[off..off + 8].try_into().unwrap());
            let vrd = f32x8::load_t($tok, rd[off..off + 8].try_into().unwrap());
            let vdh = f32x8::load_t($tok, dh[off..off + 8].try_into().unwrap());
            let vdv = f32x8::load_t($tok, dv[off..off + 8].try_into().unwrap());
            let vdd = f32x8::load_t($tok, dd[off..off + 8].try_into().unwrap());

            let rhv2 = vrh * vrh + vrv * vrv;
            let dhv2 = vdh * vdh + vdv * vdv;
            let cr = ((rhv2 + vrd * vrd) * v_third).sqrt();
            let cd = ((dhv2 + vdd * vdd) * v_third).sqrt();
            let iso_loss = (cr - cd).max(v_zero);

            let l_r2 = iso_loss * v_g2;
            let l_r2_2 = l_r2 * l_r2;
            s_r2_1 += l_r2;
            s_r2_2 += l_r2_2;
            s_r2_4 += l_r2_2 * l_r2_2;

            let l_r1 = iso_loss * v_g1;
            let l_r1_2 = l_r1 * l_r1;
            s_r1_4 += l_r1_2 * l_r1_2;

            let hv_r = (rhv2 * v_half).sqrt();
            let hv_d = (dhv2 * v_half).sqrt();
            let hv_l = (hv_r - hv_d).max(v_zero);
            let hv_l2 = hv_l * hv_l;
            s_hv_2 += hv_l2;
            s_hv_4 += hv_l2 * hv_l2;

            let d_l = (vrd.abs() - vdd.abs()).max(v_zero);
            let d_l2 = d_l * d_l;
            s_d_2 += d_l2;
            s_d_4 += d_l2 * d_l2;
        }
        [
            sum_arr8_f64(s_r2_1.to_array()),
            sum_arr8_f64(s_r2_2.to_array()),
            sum_arr8_f64(s_r2_4.to_array()),
            sum_arr8_f64(s_r1_4.to_array()),
            sum_arr8_f64(s_hv_2.to_array()),
            sum_arr8_f64(s_hv_4.to_array()),
            sum_arr8_f64(s_d_2.to_array()),
            sum_arr8_f64(s_d_4.to_array()),
        ]
    }};
}

/// Median `pY` block variance `E_l` at L2 (4x4), L3 (8x8), L4 (16x16) from `flat_oklab.rs`.
const FLAT_K2_L2: f32 = 0.000_503_078_976_180_404_4;
const FLAT_K2_L3: f32 = 0.001_303_064_171_224_832_5;
const FLAT_K2_L4: f32 = 0.002_951_345_872_133_970_3;
pub(crate) const INV_FLAT_K2: [f32; 3] = [1.0 / FLAT_K2_L2, 1.0 / FLAT_K2_L3, 1.0 / FLAT_K2_L4];

/// Soft-capped reference-only activity-pooled error (`Clean_ActPool`) over a 4×4 tile:
/// returns `[w_sum, rl2_sum, y2_sum, y4_sum, c2_sum]`.
macro_rules! accum_act_pool_16_t {
    ($tok:expr, $rh:expr, $rv:expr, $rd:expr, $dh:expr, $dv:expr, $dd:expr, $ra:expr, $da:expr, $rb:expr, $db:expr, $want_c:expr) => {{
        let rh: &[f32; 16] = $rh;
        let rv: &[f32; 16] = $rv;
        let rd: &[f32; 16] = $rd;
        let dh: &[f32; 16] = $dh;
        let dv: &[f32; 16] = $dv;
        let dd: &[f32; 16] = $dd;
        let ra: &[f32; 16] = $ra;
        let da: &[f32; 16] = $da;
        let rb: &[f32; 16] = $rb;
        let db: &[f32; 16] = $db;
        let v_zero = f32x8::zero_t($tok);
        let v_012 = f32x8::splat_t($tok, 0.12);
        let v_003 = f32x8::splat_t($tok, 0.03);
        let mut sw = v_zero;
        let mut srl2 = v_zero;
        let mut sy2 = v_zero;
        let mut sy4 = v_zero;
        let mut sc2 = v_zero;
        for off in [0usize, 8usize] {
            let vrh = f32x8::load_t($tok, rh[off..off + 8].try_into().unwrap());
            let vrv = f32x8::load_t($tok, rv[off..off + 8].try_into().unwrap());
            let vrd = f32x8::load_t($tok, rd[off..off + 8].try_into().unwrap());
            let vdh = f32x8::load_t($tok, dh[off..off + 8].try_into().unwrap());
            let vdv = f32x8::load_t($tok, dv[off..off + 8].try_into().unwrap());
            let vdd = f32x8::load_t($tok, dd[off..off + 8].try_into().unwrap());
            let er = (vrh * vrh + vrv * vrv + vrd * vrd).sqrt();
            let ed = (vdh * vdh + vdv * vdv + vdd * vdd).sqrt();
            let wr = er / (er + v_012) + v_003;
            let dl = (er - ed).max(v_zero);
            let eh = vrh - vdh;
            let ev = vrv - vdv;
            let edd = vrd - vdd;
            let dy2 = eh * eh + ev * ev + edd * edd;
            sw += wr;
            srl2 += wr * (dl * dl);
            sy2 += wr * dy2;
            sy4 += wr * (dy2 * dy2);
            if $want_c {
                let ea = f32x8::load_t($tok, ra[off..off + 8].try_into().unwrap())
                    - f32x8::load_t($tok, da[off..off + 8].try_into().unwrap());
                let eb = f32x8::load_t($tok, rb[off..off + 8].try_into().unwrap())
                    - f32x8::load_t($tok, db[off..off + 8].try_into().unwrap());
                sc2 += wr * (ea * ea + eb * eb);
            }
        }
        [
            sum_arr8_f64(sw.to_array()),
            sum_arr8_f64(srl2.to_array()),
            sum_arr8_f64(sy2.to_array()),
            sum_arr8_f64(sy4.to_array()),
            sum_arr8_f64(sc2.to_array()),
        ]
    }};
}

/// Unnormalized area-mean flat-region chroma error (`Clean_FlatCh`) using precomputed
/// multi-scale Parseval-variance Rational Weber weights `wf[0..16]`: returns `[a2_sum, b2_sum, b4_sum]`.
macro_rules! accum_flat_ch_weighted_16_t {
    ($tok:expr, $wf:expr, $ra:expr, $da:expr, $rb:expr, $db:expr) => {{
        let wf: &[f32; 16] = $wf;
        let ra: &[f32; 16] = $ra;
        let da: &[f32; 16] = $da;
        let rb: &[f32; 16] = $rb;
        let db: &[f32; 16] = $db;
        let v_zero = f32x8::zero_t($tok);
        let mut sa2 = v_zero;
        let mut sb2 = v_zero;
        let mut sb4 = v_zero;
        for off in [0usize, 8usize] {
            let vwf = f32x8::load_t($tok, wf[off..off + 8].try_into().unwrap());
            let ea = f32x8::load_t($tok, ra[off..off + 8].try_into().unwrap())
                - f32x8::load_t($tok, da[off..off + 8].try_into().unwrap());
            let eb = f32x8::load_t($tok, rb[off..off + 8].try_into().unwrap())
                - f32x8::load_t($tok, db[off..off + 8].try_into().unwrap());
            let ea2 = ea * ea;
            let eb2 = eb * eb;
            sa2 += vwf * ea2;
            sb2 += vwf * eb2;
            sb4 += vwf * (eb2 * eb2);
        }
        [
            sum_arr8_f64(sa2.to_array()),
            sum_arr8_f64(sb2.to_array()),
            sum_arr8_f64(sb4.to_array()),
        ]
    }};
}

/// Anchor-shifted `8×8` sub-block std inside a `16×16` block (immune to f32 HDR cancellation).
macro_rules! subblock8_std_t {
    ($tok:expr, $blk:expr, $sx:expr, $sy:expr) => {{
        let blk: &[f32; 256] = $blk;
        let x0 = ($sx) * 8;
        let y0 = ($sy) * 8;
        let anchor = blk[y0 * 16 + x0];
        let v_a = f32x8::splat_t($tok, anchor);
        let mut s1 = 0.0f64;
        let mut s2 = 0.0f64;
        for ly in 0..8usize {
            let off = (y0 + ly) * 16 + x0;
            let v = f32x8::load_t($tok, blk[off..off + 8].try_into().unwrap()) - v_a;
            s1 += sum_arr8_f64(v.to_array());
            s2 += sum_arr8_f64((v * v).to_array());
        }
        let mu = s1 * (1.0 / 64.0);
        (s2 * (1.0 / 64.0) - mu * mu).max(0.0).sqrt()
    }};
}

macro_rules! tile_scov_16_t {
    ($tok:expr, $r:expr, $d:expr, $eps:expr) => {{
        let r: &[f32; 16] = $r;
        let d: &[f32; 16] = $d;
        let r0 = f32x8::load_t($tok, r[0..8].try_into().unwrap());
        let r1 = f32x8::load_t($tok, r[8..16].try_into().unwrap());
        let d0 = f32x8::load_t($tok, d[0..8].try_into().unwrap());
        let d1 = f32x8::load_t($tok, d[8..16].try_into().unwrap());
        let e0 = r0 - d0;
        let e1 = r1 - d1;

        let mr = sum_arr8_f32((r0 + r1).to_array()) * (1.0 / 16.0);
        let md = sum_arr8_f32((d0 + d1).to_array()) * (1.0 / 16.0);
        let me = sum_arr8_f32((e0 + e1).to_array()) * (1.0 / 16.0);

        let vmr = f32x8::splat_t($tok, mr);
        let vmd = f32x8::splat_t($tok, md);
        let vme = f32x8::splat_t($tok, me);

        let dr0 = r0 - vmr;
        let dr1 = r1 - vmr;
        let dd0 = d0 - vmd;
        let dd1 = d1 - vmd;
        let de0 = e0 - vme;
        let de1 = e1 - vme;

        let vr = sum_arr8_f32((dr0 * dr0 + dr1 * dr1).to_array()) * (1.0 / 16.0);
        let vd = sum_arr8_f32((dd0 * dd0 + dd1 * dd1).to_array()) * (1.0 / 16.0);
        let ve = sum_arr8_f32((de0 * de0 + de1 * de1).to_array()) * (1.0 / 16.0);

        let den = vr + vd + $eps;
        let d_cov = (ve / den).clamp(0.0, 2.0);
        let d_str = ((ve + me * me) / den).clamp(0.0, 4.0);
        (d_cov, d_str)
    }};
}

macro_rules! tile_corr_env_16_t {
    ($tok:expr, $r_bl:expr, $d_bl:expr, $r_h:expr, $r_v:expr, $r_d:expr, $d_h:expr, $d_v:expr, $d_d:expr) => {{
        let r_bl: &[f32; 16] = $r_bl;
        let d_bl: &[f32; 16] = $d_bl;
        let r_h: &[f32; 16] = $r_h;
        let r_v: &[f32; 16] = $r_v;
        let r_d: &[f32; 16] = $r_d;
        let d_h: &[f32; 16] = $d_h;
        let d_v: &[f32; 16] = $d_v;
        let d_d: &[f32; 16] = $d_d;

        let rh0 = f32x8::load_t($tok, r_h[0..8].try_into().unwrap());
        let rh1 = f32x8::load_t($tok, r_h[8..16].try_into().unwrap());
        let rv0 = f32x8::load_t($tok, r_v[0..8].try_into().unwrap());
        let rv1 = f32x8::load_t($tok, r_v[8..16].try_into().unwrap());
        let rd0 = f32x8::load_t($tok, r_d[0..8].try_into().unwrap());
        let rd1 = f32x8::load_t($tok, r_d[8..16].try_into().unwrap());

        let dh0 = f32x8::load_t($tok, d_h[0..8].try_into().unwrap());
        let dh1 = f32x8::load_t($tok, d_h[8..16].try_into().unwrap());
        let dv0 = f32x8::load_t($tok, d_v[0..8].try_into().unwrap());
        let dv1 = f32x8::load_t($tok, d_v[8..16].try_into().unwrap());
        let dd0 = f32x8::load_t($tok, d_d[0..8].try_into().unwrap());
        let dd1 = f32x8::load_t($tok, d_d[8..16].try_into().unwrap());

        let sre2 = sum_arr8_f64(
            ((rh0 * rh0 + rv0 * rv0 + rd0 * rd0) + (rh1 * rh1 + rv1 * rv1 + rd1 * rd1)).to_array(),
        ) * (1.0 / 3.0);
        let sed2 = sum_arr8_f64(
            ((dh0 * dh0 + dv0 * dv0 + dd0 * dd0) + (dh1 * dh1 + dv1 * dv1 + dd1 * dd1)).to_array(),
        ) * (1.0 / 3.0);

        let r_te = (sre2 * (1.0 / 16.0)).max(0.0).sqrt();
        let d_te = (sed2 * (1.0 / 16.0)).max(0.0).sqrt();
        let env_err = (r_te - d_te).powi(2) / (r_te * r_te + d_te * d_te + SS_CM as f64);
        let wt = r_te.max(d_te) + 0.01;

        let rl0 = f32x8::load_t($tok, r_bl[0..8].try_into().unwrap());
        let rl1 = f32x8::load_t($tok, r_bl[8..16].try_into().unwrap());
        let dl0 = f32x8::load_t($tok, d_bl[0..8].try_into().unwrap());
        let dl1 = f32x8::load_t($tok, d_bl[8..16].try_into().unwrap());

        let mr = (sum_arr8_f64(rl0.to_array()) + sum_arr8_f64(rl1.to_array())) * (1.0 / 16.0);
        let md = (sum_arr8_f64(dl0.to_array()) + sum_arr8_f64(dl1.to_array())) * (1.0 / 16.0);
        let vmr = f32x8::splat_t($tok, mr as f32);
        let vmd = f32x8::splat_t($tok, md as f32);
        let dr0 = rl0 - vmr;
        let dr1 = rl1 - vmr;
        let dd0l = dl0 - vmd;
        let dd1l = dl1 - vmd;
        let s0 = dr0 - dd0l;
        let s1 = dr1 - dd1l;

        let vr = sum_arr8_f64((dr0 * dr0 + dr1 * dr1).to_array());
        let vd = sum_arr8_f64((dd0l * dd0l + dd1l * dd1l).to_array());
        let msd = sum_arr8_f64((s0 * s0 + s1 * s1).to_array());

        let sig_r = (vr * (1.0 / 16.0)).max(0.0).sqrt();
        let sig_d = (vd * (1.0 / 16.0)).max(0.0).sqrt();
        let dsig = sig_r - sig_d;
        let t_corr = (0.25 * (msd * (1.0 / 16.0) - dsig * dsig).max(0.0)) / (sig_r * sig_d + SS_CS);
        (t_corr, wt * env_err, wt)
    }};
}

macro_rules! mad_lo_moments_16_t {
    ($tok:expr, $r:expr, $d:expr) => {{
        let r: &[f32; 16] = $r;
        let d: &[f32; 16] = $d;
        let r0 = f32x8::load_t($tok, r[0..8].try_into().unwrap());
        let r1 = f32x8::load_t($tok, r[8..16].try_into().unwrap());
        let d0 = f32x8::load_t($tok, d[0..8].try_into().unwrap());
        let d1 = f32x8::load_t($tok, d[8..16].try_into().unwrap());

        let mr = (sum_arr8_f64(r0.to_array()) + sum_arr8_f64(r1.to_array())) * (1.0 / 16.0);
        let md = (sum_arr8_f64(d0.to_array()) + sum_arr8_f64(d1.to_array())) * (1.0 / 16.0);
        let vmr = f32x8::splat_t($tok, mr as f32);
        let vmd = f32x8::splat_t($tok, md as f32);

        let dr0 = r0 - vmr;
        let dr1 = r1 - vmr;
        let dd0 = d0 - vmd;
        let dd1 = d1 - vmd;
        let dr0_2 = dr0 * dr0;
        let dr1_2 = dr1 * dr1;
        let dd0_2 = dd0 * dd0;
        let dd1_2 = dd1 * dd1;

        let vr = sum_arr8_f64((dr0_2 + dr1_2).to_array()) * (1.0 / 16.0);
        let vd = sum_arr8_f64((dd0_2 + dd1_2).to_array()) * (1.0 / 16.0);
        let m3r = sum_arr8_f64((dr0_2 * dr0 + dr1_2 * dr1).to_array()) * (1.0 / 16.0);
        let m3d = sum_arr8_f64((dd0_2 * dd0 + dd1_2 * dd1).to_array()) * (1.0 / 16.0);
        let m4r = sum_arr8_f64((dr0_2 * dr0_2 + dr1_2 * dr1_2).to_array()) * (1.0 / 16.0);
        let m4d = sum_arr8_f64((dd0_2 * dd0_2 + dd1_2 * dd1_2).to_array()) * (1.0 / 16.0);

        let eps = MAD_LO_EPS as f64;
        let sig_r = (vr + eps).sqrt();
        let sig_d = (vd + eps).sqrt();
        let d_sig = (sig_r - sig_d).abs();
        let sk_r = (m3r / (sig_r * sig_r * sig_r)).clamp(-4.0, 4.0);
        let sk_d = (m3d / (sig_d * sig_d * sig_d)).clamp(-4.0, 4.0);
        let ku_r = (m4r / ((vr + eps) * (vr + eps))).clamp(0.0, 10.0);
        let ku_d = (m4d / ((vd + eps) * (vd + eps))).clamp(0.0, 10.0);
        let sal = (sig_r.max(sig_d) / (sig_r.max(sig_d) + 0.02)).min(1.0);
        let d_sk = (sk_r - sk_d).abs() * sal * 0.05;
        let d_ku = (ku_r - ku_d).abs() * sal * 0.02;
        (d_sig, d_sig + d_sk + d_ku)
    }};
}

macro_rules! accum_coref_cosym8_t {
    ($tok:expr, $acc:expr, $r_l:expr, $d_l:expr, $r_h:expr, $d_h:expr, $r_v:expr, $d_v:expr, $r_d:expr, $d_d:expr, $rg:expr, $dg:expr) => {{
        let r_l: &[f32; 16] = $r_l;
        let d_l: &[f32; 16] = $d_l;
        let r_h: &[f32; 16] = $r_h;
        let d_h: &[f32; 16] = $d_h;
        let r_v: &[f32; 16] = $r_v;
        let d_v: &[f32; 16] = $d_v;
        let r_d: &[f32; 16] = $r_d;
        let d_d: &[f32; 16] = $d_d;
        let rg = $rg;
        let dg = $dg;

        let half = f32x8::splat_t($tok, 0.5);
        let v_rg1l = f32x8::splat_t($tok, rg.0.1);
        let v_rg2d = f32x8::splat_t($tok, rg.1.0);
        let v_rg2l = f32x8::splat_t($tok, rg.1.1);
        let v_sg2d = f32x8::splat_t($tok, rg.1.0.max(dg.1.0));
        let v_sg2l = f32x8::splat_t($tok, rg.1.1.max(dg.1.1));

        let mut s0 = f32x8::zero_t($tok);
        let mut s1 = f32x8::zero_t($tok);
        let mut s2 = f32x8::zero_t($tok);
        let mut s3 = f32x8::zero_t($tok);
        let mut s4 = f32x8::zero_t($tok);
        let mut s5 = f32x8::zero_t($tok);
        let mut s6 = f32x8::zero_t($tok);
        let mut s7 = f32x8::zero_t($tok);

        for off in [0usize, 8usize] {
            let el = (f32x8::load_t($tok, r_l[off..off + 8].try_into().unwrap())
                - f32x8::load_t($tok, d_l[off..off + 8].try_into().unwrap()))
            .abs();
            let eh = f32x8::load_t($tok, r_h[off..off + 8].try_into().unwrap())
                - f32x8::load_t($tok, d_h[off..off + 8].try_into().unwrap());
            let ev = f32x8::load_t($tok, r_v[off..off + 8].try_into().unwrap())
                - f32x8::load_t($tok, d_v[off..off + 8].try_into().unwrap());
            let ed = (f32x8::load_t($tok, r_d[off..off + 8].try_into().unwrap())
                - f32x8::load_t($tok, d_d[off..off + 8].try_into().unwrap()))
            .abs();
            let ehv2 = half * (eh * eh + ev * ev);

            let rl1 = v_rg1l * el;
            let rl2 = v_rg2l * el;
            let rhv2_2 = (v_rg2d * v_rg2d) * ehv2;
            let rd2 = v_rg2d * ed;
            let shv2_2 = (v_sg2d * v_sg2d) * ehv2;
            let sl2 = v_sg2l * el;
            let sd2 = v_sg2d * ed;

            s0 += rl1 * rl1;
            s1 += rl2 * rl2;
            s2 += rhv2_2;
            s3 += rhv2_2 * rhv2_2;
            s4 += rd2 * rd2;
            s5 += shv2_2;
            s6 += sl2 * sl2;
            s7 += sd2 * sd2;
        }

        $acc[0] += sum_arr8_f64(s0.to_array());
        $acc[1] += sum_arr8_f64(s1.to_array());
        $acc[2] += sum_arr8_f64(s2.to_array());
        $acc[3] += sum_arr8_f64(s3.to_array());
        $acc[4] += sum_arr8_f64(s4.to_array());
        $acc[5] += sum_arr8_f64(s5.to_array());
        $acc[6] += sum_arr8_f64(s6.to_array());
        $acc[7] += sum_arr8_f64(s7.to_array());
    }};
}

macro_rules! accum_ss_sim_t {
    ($tok:expr, $r_h:expr, $r_v:expr, $r_d:expr, $d_h:expr, $d_v:expr, $d_d:expr) => {{
        let r_h: &[f32] = $r_h;
        let r_v: &[f32] = $r_v;
        let r_d: &[f32] = $r_d;
        let d_h: &[f32] = $d_h;
        let d_v: &[f32] = $d_v;
        let d_d: &[f32] = $d_d;
        let n = r_h.len();
        let chunks = n / 8;
        let third = f32x8::splat_t($tok, 1.0 / 3.0);
        let half = f32x8::splat_t($tok, 0.5);
        let one = f32x8::splat_t($tok, 1.0);
        let cm = f32x8::splat_t($tok, SS_CM);
        let cm3 = f32x8::splat_t($tok, 3.0 * SS_CM);
        let w_floor = f32x8::splat_t($tok, 0.01);

        let mut v_wm = f32x8::zero_t($tok);
        let mut v_wd = f32x8::zero_t($tok);
        let mut v_wt = f32x8::zero_t($tok);
        let mut v_sd = f32x8::zero_t($tok);

        for ci in 0..chunks {
            let i = ci * 8;
            let rh = f32x8::load_t($tok, r_h[i..i + 8].try_into().unwrap());
            let rv = f32x8::load_t($tok, r_v[i..i + 8].try_into().unwrap());
            let rd = f32x8::load_t($tok, r_d[i..i + 8].try_into().unwrap());
            let dh = f32x8::load_t($tok, d_h[i..i + 8].try_into().unwrap());
            let dv = f32x8::load_t($tok, d_v[i..i + 8].try_into().unwrap());
            let dd = f32x8::load_t($tok, d_d[i..i + 8].try_into().unwrap());

            let rsum2 = rh * rh + rv * rv + rd * rd;
            let dsum2 = dh * dh + dv * dv + dd * dd;
            let er2 = rsum2 * third;
            let ed2 = dsum2 * third;
            let er = er2.sqrt();
            let ed = ed2.sqrt();
            let diff_m = er - ed;
            let err_mag = (diff_m * diff_m) / (er2 + ed2 + cm);

            let eh = rh - dh;
            let ev = rv - dv;
            let edd = rd - dd;
            let err_dir = (half * (eh * eh + ev * ev + edd * edd) / (rsum2 + dsum2 + cm3)).min(one);
            let ws = er.max(ed) + w_floor;

            v_wm += ws * err_mag;
            v_wd += ws * err_dir;
            v_wt += ws;
            v_sd += err_dir;
        }

        let mut w_mag = sum_arr8_f64(v_wm.to_array());
        let mut w_dir = sum_arr8_f64(v_wd.to_array());
        let mut w_tot = sum_arr8_f64(v_wt.to_array());
        let mut s_dir = sum_arr8_f64(v_sd.to_array());

        for i in (chunks * 8)..n {
            let rh = r_h[i] as f64;
            let rv = r_v[i] as f64;
            let rd = r_d[i] as f64;
            let dh = d_h[i] as f64;
            let dv = d_v[i] as f64;
            let dd = d_d[i] as f64;
            let er2 = (rh * rh + rv * rv + rd * rd) * (1.0 / 3.0);
            let ed2 = (dh * dh + dv * dv + dd * dd) * (1.0 / 3.0);
            let er = er2.sqrt();
            let ed = ed2.sqrt();
            let err_mag = (er - ed) * (er - ed) / (er2 + ed2 + SS_CM as f64);
            let eh = rh - dh;
            let ev = rv - dv;
            let edd = rd - dd;
            let err_dir = (0.5 * (eh * eh + ev * ev + edd * edd)
                / ((rh * rh + rv * rv + rd * rd)
                    + (dh * dh + dv * dv + dd * dd)
                    + 3.0 * SS_CM as f64))
                .min(1.0);
            let ws = er.max(ed) + 0.01;
            w_mag += ws * err_mag;
            w_dir += ws * err_dir;
            w_tot += ws;
            s_dir += err_dir;
        }
        (w_mag, w_dir, w_tot, s_dir)
    }};
}

macro_rules! haar2d_16x16_full_t {
    ($tok:expr, $src:expr, $ll:expr, $lh:expr, $hl:expr, $hh:expr) => {{
        let src: &[f32; 256] = $src;
        let q = f32x8::splat_t($tok, 0.25);
        for y in 0..8 {
            let r0 = (2 * y) * 16;
            let r1 = (2 * y + 1) * 16;
            let mut a_arr = [0.0f32; 8];
            let mut b_arr = [0.0f32; 8];
            let mut c_arr = [0.0f32; 8];
            let mut d_arr = [0.0f32; 8];
            for x in 0..8 {
                a_arr[x] = src[r0 + 2 * x];
                b_arr[x] = src[r0 + 2 * x + 1];
                c_arr[x] = src[r1 + 2 * x];
                d_arr[x] = src[r1 + 2 * x + 1];
            }
            let a = f32x8::load_t($tok, &a_arr);
            let b = f32x8::load_t($tok, &b_arr);
            let c = f32x8::load_t($tok, &c_arr);
            let d = f32x8::load_t($tok, &d_arr);
            let ab = a + b;
            let cd = c + d;
            let ac = a + c;
            let bd = b + d;
            let ad = a + d;
            let bc = b + c;
            let dst = y * 8;
            ((ab + cd) * q).store((&mut $ll[dst..dst + 8]).try_into().unwrap());
            ((ab - cd) * q).store((&mut $lh[dst..dst + 8]).try_into().unwrap());
            ((ac - bd) * q).store((&mut $hl[dst..dst + 8]).try_into().unwrap());
            ((ad - bc) * q).store((&mut $hh[dst..dst + 8]).try_into().unwrap());
        }
    }};
}

macro_rules! haar2d_16x16_ll_t {
    ($tok:expr, $src:expr, $ll:expr) => {{
        let src: &[f32; 256] = $src;
        let q = f32x8::splat_t($tok, 0.25);
        for y in 0..8 {
            let r0 = (2 * y) * 16;
            let r1 = (2 * y + 1) * 16;
            let mut a_arr = [0.0f32; 8];
            let mut b_arr = [0.0f32; 8];
            let mut c_arr = [0.0f32; 8];
            let mut d_arr = [0.0f32; 8];
            for x in 0..8 {
                a_arr[x] = src[r0 + 2 * x];
                b_arr[x] = src[r0 + 2 * x + 1];
                c_arr[x] = src[r1 + 2 * x];
                d_arr[x] = src[r1 + 2 * x + 1];
            }
            let a = f32x8::load_t($tok, &a_arr);
            let b = f32x8::load_t($tok, &b_arr);
            let c = f32x8::load_t($tok, &c_arr);
            let d = f32x8::load_t($tok, &d_arr);
            let dst = y * 8;
            (((a + b) + (c + d)) * q).store((&mut $ll[dst..dst + 8]).try_into().unwrap());
        }
    }};
}

#[inline(always)]
pub(crate) fn sum_arr8_f64(a: [f32; 8]) -> f64 {
    ((a[0] as f64 + a[1] as f64) + (a[2] as f64 + a[3] as f64))
        + ((a[4] as f64 + a[5] as f64) + (a[6] as f64 + a[7] as f64))
}

#[inline(always)]
pub(crate) fn sum_arr8_f32(a: [f32; 8]) -> f32 {
    ((a[0] + a[1]) + (a[2] + a[3])) + ((a[4] + a[5]) + (a[6] + a[7]))
}

#[inline(always)]
pub(crate) fn extract_4x4_from_8x8(src: &[f32; 64], tx: usize, ty: usize) -> [f32; 16] {
    let mut out = [0.0f32; 16];
    let x0 = tx * 4;
    let y0 = ty * 4;
    for dy in 0..4 {
        let s = (y0 + dy) * 8 + x0;
        let d = dy * 4;
        out[d..d + 4].copy_from_slice(&src[s..s + 4]);
    }
    out
}

#[inline(always)]
pub(crate) fn pack_l0_8tiles_soa(blk: &[f32; 256], batch: usize) -> [[f32; 8]; 16] {
    let mut soa = [[0.0f32; 8]; 16];
    let ty_base = batch * 2;
    for lane in 0..8 {
        let ty = ty_base + (lane >> 2);
        let tx = lane & 3;
        let mut k = 0usize;
        for ly in 0..4 {
            let row = (ty * 4 + ly) * 16 + tx * 4;
            for lx in 0..4 {
                soa[k][lane] = blk[row + lx];
                k += 1;
            }
        }
    }
    soa
}

#[inline(always)]
pub(crate) fn pack_8tiles_from_arrays(tiles: [&[f32; 16]; 8]) -> [[f32; 8]; 16] {
    let mut soa = [[0.0f32; 8]; 16];
    for k in 0..16 {
        soa[k] = [
            tiles[0][k],
            tiles[1][k],
            tiles[2][k],
            tiles[3][k],
            tiles[4][k],
            tiles[5][k],
            tiles[6][k],
            tiles[7][k],
        ];
    }
    soa
}

#[inline(always)]
pub(crate) fn haar2d_8x8_full(
    src: &[f32; 64],
    ll: &mut [f32; 16],
    lh: &mut [f32; 16],
    hl: &mut [f32; 16],
    hh: &mut [f32; 16],
) {
    for y in 0..4 {
        let r0 = (2 * y) * 8;
        let r1 = (2 * y + 1) * 8;
        let dst = y * 4;
        for x in 0..4 {
            let a = src[r0 + 2 * x];
            let b = src[r0 + 2 * x + 1];
            let c = src[r1 + 2 * x];
            let d = src[r1 + 2 * x + 1];
            ll[dst + x] = 0.25 * (a + b + c + d);
            lh[dst + x] = 0.25 * ((a + b) - (c + d));
            hl[dst + x] = 0.25 * ((a + c) - (b + d));
            hh[dst + x] = 0.25 * ((a + d) - (b + c));
        }
    }
}

#[inline(always)]
pub(crate) fn haar2d_8x8_ll(src: &[f32; 64], ll: &mut [f32; 16]) {
    for y in 0..4 {
        let r0 = (2 * y) * 8;
        let r1 = (2 * y + 1) * 8;
        let dst = y * 4;
        for x in 0..4 {
            ll[dst + x] = 0.25
                * (src[r0 + 2 * x] + src[r0 + 2 * x + 1] + src[r1 + 2 * x] + src[r1 + 2 * x + 1]);
        }
    }
}

#[inline(always)]
pub(crate) fn haar2d_4x4_full(
    src: &[f32; 16],
    ll: &mut [f32; 4],
    lh: &mut [f32; 4],
    hl: &mut [f32; 4],
    hh: &mut [f32; 4],
) {
    for y in 0..2 {
        let r0 = (2 * y) * 4;
        let r1 = (2 * y + 1) * 4;
        let dst = y * 2;
        for x in 0..2 {
            let a = src[r0 + 2 * x];
            let b = src[r0 + 2 * x + 1];
            let c = src[r1 + 2 * x];
            let d = src[r1 + 2 * x + 1];
            ll[dst + x] = 0.25 * (a + b + c + d);
            lh[dst + x] = 0.25 * ((a + b) - (c + d));
            hl[dst + x] = 0.25 * ((a + c) - (b + d));
            hh[dst + x] = 0.25 * ((a + d) - (b + c));
        }
    }
}

#[inline(always)]
pub(crate) fn haar2d_4x4_ll(src: &[f32; 16], ll: &mut [f32; 4]) {
    for y in 0..2 {
        let r0 = (2 * y) * 4;
        let r1 = (2 * y + 1) * 4;
        let dst = y * 2;
        for x in 0..2 {
            ll[dst + x] = 0.25
                * (src[r0 + 2 * x] + src[r0 + 2 * x + 1] + src[r1 + 2 * x] + src[r1 + 2 * x + 1]);
        }
    }
}

// ============================================================================
// Public-within-crate SIMD dispatch wrappers (used by coarse L3/L4 & spatial_map)
// ============================================================================

#[attune(_*_t, +v4(cfg(avx512)), define(f32x8))]
fn tile_coact_gains_impl(
    token: Token,
    bh: &[f32; 16],
    bv: &[f32; 16],
    bd: &[f32; 16],
    bl: &[f32; 16],
) -> ((f32, f32), (f32, f32)) {
    tile_coact_gains_t!(token, bh, bv, bd, bl)
}

pub(crate) fn tile_coact_gains_simd(
    bh: &[f32; 16],
    bv: &[f32; 16],
    bd: &[f32; 16],
    bl: &[f32; 16],
) -> ((f32, f32), (f32, f32)) {
    attuned!(
        tile_coact_gains_impl(bh, bv, bd, bl),
        [_v4(cfg(avx512)), _v3, _neon, _wasm128, _scalar]
    )
}

#[attune(_*_t, +v4(cfg(avx512)), define(f32x8))]
fn tile_scov_16_impl(token: Token, r: &[f32; 16], d: &[f32; 16], eps: f32) -> (f32, f32) {
    tile_scov_16_t!(token, r, d, eps)
}

#[attune(_*_t, +v4(cfg(avx512)), define(f32x8))]
#[allow(clippy::too_many_arguments)]
fn tile_map_gains_impl(
    token: Token,
    bh: &[f32; 16],
    bv: &[f32; 16],
    bd: &[f32; 16],
    bl: &[f32; 16],
    gd_floor: f32,
    gl_floor: f32,
) -> (f32, f32, f32) {
    tile_map_gains_t!(token, bh, bv, bd, bl, gd_floor, gl_floor)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn tile_map_gains_simd(
    bh: &[f32; 16],
    bv: &[f32; 16],
    bd: &[f32; 16],
    bl: &[f32; 16],
    gd_floor: f32,
    gl_floor: f32,
) -> (f32, f32, f32) {
    attuned!(
        tile_map_gains_impl(bh, bv, bd, bl, gd_floor, gl_floor),
        [_v4(cfg(avx512)), _v3, _neon, _wasm128, _scalar]
    )
}

#[attune(_*_t, +v4(cfg(avx512)), define(f32x8))]
#[allow(clippy::too_many_arguments)]
fn accum_asym_loss_coarse_16_impl(
    token: Token,
    rh: &[f32; 16],
    rv: &[f32; 16],
    rd: &[f32; 16],
    dh: &[f32; 16],
    dv: &[f32; 16],
    dd: &[f32; 16],
    rg1_d: f32,
    rg2_d: f32,
) -> [f64; 8] {
    accum_asym_loss_v24_16_t!(token, rh, rv, rd, dh, dv, dd, rg1_d, rg2_d)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn accum_asym_loss_coarse_16_simd(
    rh: &[f32; 16],
    rv: &[f32; 16],
    rd: &[f32; 16],
    dh: &[f32; 16],
    dv: &[f32; 16],
    dd: &[f32; 16],
    rg1_d: f32,
    rg2_d: f32,
) -> [f64; 8] {
    attuned!(
        accum_asym_loss_coarse_16_impl(rh, rv, rd, dh, dv, dd, rg1_d, rg2_d),
        [_v4(cfg(avx512)), _v3, _neon, _wasm128, _scalar]
    )
}

pub(crate) fn tile_scov_16_simd(r: &[f32; 16], d: &[f32; 16], eps: f32) -> (f32, f32) {
    attuned!(
        tile_scov_16_impl(r, d, eps),
        [_v4(cfg(avx512)), _v3, _neon, _wasm128, _scalar]
    )
}

#[attune(_*_t, +v4(cfg(avx512)), define(f32x8))]
#[allow(clippy::too_many_arguments)]
fn tile_corr_env_16_impl(
    token: Token,
    r_bl: &[f32; 16],
    d_bl: &[f32; 16],
    r_h: &[f32; 16],
    r_v: &[f32; 16],
    r_d: &[f32; 16],
    d_h: &[f32; 16],
    d_v: &[f32; 16],
    d_d: &[f32; 16],
) -> (f64, f64, f64) {
    tile_corr_env_16_t!(token, r_bl, d_bl, r_h, r_v, r_d, d_h, d_v, d_d)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn tile_corr_env_16_simd(
    r_bl: &[f32; 16],
    d_bl: &[f32; 16],
    r_h: &[f32; 16],
    r_v: &[f32; 16],
    r_d: &[f32; 16],
    d_h: &[f32; 16],
    d_v: &[f32; 16],
    d_d: &[f32; 16],
) -> (f64, f64, f64) {
    attuned!(
        tile_corr_env_16_impl(r_bl, d_bl, r_h, r_v, r_d, d_h, d_v, d_d),
        [_v4(cfg(avx512)), _v3, _neon, _wasm128, _scalar]
    )
}

#[attune(_*_t, +v4(cfg(avx512)), define(f32x8))]
#[allow(clippy::too_many_arguments)]
fn accum_coref_cosym9_tile_impl(
    token: Token,
    acc: &mut [f64; 9],
    r_l: &[f32; 16],
    d_l: &[f32; 16],
    r_h: &[f32; 16],
    d_h: &[f32; 16],
    r_v: &[f32; 16],
    d_v: &[f32; 16],
    r_d: &[f32; 16],
    d_d: &[f32; 16],
    rg: ((f32, f32), (f32, f32)),
    dg: ((f32, f32), (f32, f32)),
) {
    let half = f32x8::splat_t(token, 0.5);
    let v_rg1d = f32x8::splat_t(token, rg.0.0);
    let v_rg1l = f32x8::splat_t(token, rg.0.1);
    let v_rg2d = f32x8::splat_t(token, rg.1.0);
    let v_rg2l = f32x8::splat_t(token, rg.1.1);
    let v_sg2d = f32x8::splat_t(token, rg.1.0.max(dg.1.0));
    let v_sg2l = f32x8::splat_t(token, rg.1.1.max(dg.1.1));

    let mut s = [f32x8::zero_t(token); 9];
    for off in [0usize, 8usize] {
        let el = (f32x8::load_t(token, r_l[off..off + 8].try_into().unwrap())
            - f32x8::load_t(token, d_l[off..off + 8].try_into().unwrap()))
        .abs();
        let eh = f32x8::load_t(token, r_h[off..off + 8].try_into().unwrap())
            - f32x8::load_t(token, d_h[off..off + 8].try_into().unwrap());
        let ev = f32x8::load_t(token, r_v[off..off + 8].try_into().unwrap())
            - f32x8::load_t(token, d_v[off..off + 8].try_into().unwrap());
        let ed = (f32x8::load_t(token, r_d[off..off + 8].try_into().unwrap())
            - f32x8::load_t(token, d_d[off..off + 8].try_into().unwrap()))
        .abs();
        let ehv2 = half * (eh * eh + ev * ev);

        let rl1 = v_rg1l * el;
        let rl2 = v_rg2l * el;
        let rhv1_2 = (v_rg1d * v_rg1d) * ehv2;
        let rhv2_2 = (v_rg2d * v_rg2d) * ehv2;
        let rd2 = v_rg2d * ed;
        let shv2_2 = (v_sg2d * v_sg2d) * ehv2;
        let sl2 = v_sg2l * el;
        let sd2 = v_sg2d * ed;

        s[0] += rl1 * rl1;
        s[1] += rl2 * rl2;
        s[2] += rhv1_2;
        s[3] += rhv2_2;
        s[4] += rhv2_2 * rhv2_2;
        s[5] += rd2 * rd2;
        s[6] += shv2_2;
        s[7] += sl2 * sl2;
        s[8] += sd2 * sd2;
    }
    for i in 0..9 {
        acc[i] += sum_arr8_f64(s[i].to_array());
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn accum_coref_cosym9_tile_simd(
    acc: &mut [f64; 9],
    r_l: &[f32; 16],
    d_l: &[f32; 16],
    r_h: &[f32; 16],
    d_h: &[f32; 16],
    r_v: &[f32; 16],
    d_v: &[f32; 16],
    r_d: &[f32; 16],
    d_d: &[f32; 16],
    rg: ((f32, f32), (f32, f32)),
    dg: ((f32, f32), (f32, f32)),
) {
    attuned!(
        accum_coref_cosym9_tile_impl(acc, r_l, d_l, r_h, d_h, r_v, d_v, r_d, d_d, rg, dg),
        [_v4(cfg(avx512)), _v3, _neon, _wasm128, _scalar]
    );
}

#[attune(_*_t, +v4(cfg(avx512)), define(f32x8))]
#[allow(clippy::too_many_arguments)]
fn accum_ss_sim_slice_impl(
    token: Token,
    r_h: &[f32],
    r_v: &[f32],
    r_d: &[f32],
    d_h: &[f32],
    d_v: &[f32],
    d_d: &[f32],
) -> (f64, f64, f64, f64) {
    accum_ss_sim_t!(token, r_h, r_v, r_d, d_h, d_v, d_d)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn accum_ss_sim_slice_simd(
    r_h: &[f32],
    r_v: &[f32],
    r_d: &[f32],
    d_h: &[f32],
    d_v: &[f32],
    d_d: &[f32],
) -> (f64, f64, f64, f64) {
    attuned!(
        accum_ss_sim_slice_impl(r_h, r_v, r_d, d_h, d_v, d_d),
        [_v4(cfg(avx512)), _v3, _neon, _wasm128, _scalar]
    )
}
