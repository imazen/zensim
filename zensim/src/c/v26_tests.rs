#[cfg(test)]
mod tests {
    use super::super::*;
    use crate::c::input::{ColorKind, ImageInput};
    use crate::c::prepared::ZensimCPreparedRef;
    use crate::c::pyramid::extract_clean_core_v26;

    fn make_synthetic_pair(w: usize, h: usize) -> (Vec<u8>, Vec<u8>) {
        let mut r = vec![0u8; w * h * 3];
        let mut d = vec![0u8; w * h * 3];
        for y in 0..h {
            for x in 0..w {
                let i = (y * w + x) * 3;
                let rv = ((x * 5 + y * 3) % 240) as u8;
                let gv = (((x ^ y) * 7 + 40) % 230) as u8;
                let bv = ((x * 2 + y * 9 + 20) % 220) as u8;
                r[i] = rv;
                r[i + 1] = gv;
                r[i + 2] = bv;
                let dr = rv.saturating_add(((x + y) % 13) as u8).saturating_sub(6);
                let dg = gv
                    .saturating_add(((x * 3 + y) % 11) as u8)
                    .saturating_sub(5);
                let db = bv
                    .saturating_add(((x + y * 2) % 15) as u8)
                    .saturating_sub(7);
                d[i] = dr;
                d[i + 1] = dg;
                d[i + 2] = db;
            }
        }
        (r, d)
    }

    #[test]
    fn v26_prefix_bit_exact_identity_and_mt_parity() {
        let (w, h) = (96, 80);
        let (r_buf, d_buf) = make_synthetic_pair(w, h);
        let r = ImageInput::U8 {
            rgb: &r_buf,
            w,
            h,
            color: ColorKind::SrgbU8,
        };
        let d = ImageInput::U8 {
            rgb: &d_buf,
            w,
            h,
            color: ColorKind::SrgbU8,
        };

        let (f_v26_1t, ctx_1t) = extract_clean_core_v26(r, d, 1, None).unwrap();
        let (f_v26_mt, ctx_mt) = extract_clean_core_v26(r, d, 0, None).unwrap();
        let prep = ZensimCPreparedRef::try_new_in_color_space_with_kernel(
            r,
            crate::c::color_space::CleanCoreColorSpace::DrwCoA05OkRat25,
            crate::c::bin4_l2::CleanCoreL2Kernel::Haar2x2,
            None,
        )
        .unwrap();
        let (f_warm, _) = prep.extract_v26_with_opt_raw_map(d, None, 0, None).unwrap();

        assert_eq!(ctx_1t, ctx_mt, "ctx 1T != MT");
        assert_eq!(ctx_1t, prep.ref_ctx, "ctx oneshot != warm");

        // Exact 0.00e+00 parity across 1T, MT, and warm PreparedRef
        for c in 0..D_CLEAN_V26 {
            assert!(f_v26_1t[c].is_finite() && f_v26_1t[c] >= 0.0);
            assert_eq!(
                f_v26_1t[c].to_bits(),
                f_v26_mt[c].to_bits(),
                "1T!=MT col {c}"
            );
            assert_eq!(
                f_v26_1t[c].to_bits(),
                f_warm[c].to_bits(),
                "1T!=warm col {c}"
            );
        }

        // Exact 0.0 at identity
        let (f_id, _) = extract_clean_core_v26(r, r, 1, None).unwrap();
        for (c, &v) in f_id.iter().enumerate() {
            assert_eq!(v, 0.0, "non-zero identity at col {c}: {v}");
        }

        // Non-trivial signal on distorted image
        let nz_extra = f_v26_1t[D_CLEAN..].iter().filter(|&&v| v > 0.0).count();
        assert!(
            nz_extra >= 55,
            "too few nonzero extra features: {nz_extra}/70"
        );
        let (ow, oh) = (97, 83);
        let (or_b, od_b) = make_synthetic_pair(ow, oh);
        let or_in = ImageInput::U8 {
            rgb: &or_b,
            w: ow,
            h: oh,
            color: ColorKind::SrgbU8,
        };
        let od_in = ImageInput::U8 {
            rgb: &od_b,
            w: ow,
            h: oh,
            color: ColorKind::SrgbU8,
        };
        let (of_1t, _) = extract_clean_core_v26(or_in, od_in, 1, None).unwrap();
        let (of_mt, _) = extract_clean_core_v26(or_in, od_in, 0, None).unwrap();
        let (of_id, _) = extract_clean_core_v26(or_in, or_in, 1, None).unwrap();
        for c in 0..D_CLEAN_V26 {
            assert_eq!(of_1t[c].to_bits(), of_mt[c].to_bits(), "odd 1T!=MT col {c}");
            assert_eq!(of_id[c], 0.0, "odd non-zero identity col {c}: {}", of_id[c]);
        }
    }

    #[cfg(feature = "training")]
    #[test]
    fn prepared_ref_for_model_ref_ctx_matches_full_constructor() {
        use crate::c::input::PixelFrame;
        use crate::c::model::ZensimCModel;

        for (w, h) in [(128usize, 96usize), (97, 83)] {
            let (r_buf, _) = make_synthetic_pair(w, h);
            let r_in = ImageInput::U8 {
                rgb: &r_buf,
                w,
                h,
                color: ColorKind::SrgbU8,
            };
            let r_frame = PixelFrame::srgb_u8(&r_buf, w, h).unwrap();

            let full = ZensimCPreparedRef::try_new(r_in, None).unwrap();
            let expected = full.ref_ctx();
            assert!(
                expected[1..].iter().any(|&v| v > 0.0),
                "expected non-zero ref_ctx extras on {w}x{h}: {expected:?}"
            );

            for (label, model) in [
                ("quality-1", ZensimCModel::quality()),
                ("rdo-1", ZensimCModel::rdo()),
            ] {
                let for_model =
                    ZensimCPreparedRef::try_new_for_model(r_frame, &model, None).unwrap();
                let got = for_model.ref_ctx();
                for k in 0..crate::c::v26::D_REF_CTX {
                    assert_eq!(
                        got[k].to_bits(),
                        expected[k].to_bits(),
                        "{label} {w}x{h} ref_ctx[{k}] mismatch: got={} expected={}",
                        got[k],
                        expected[k]
                    );
                }
            }
        }
    }

    #[test]
    fn v26_simd_matches_scalar_oracle_and_zero_identity() {
        let mut s = 0x5EED_CAFEu32;
        let mut next = || -> f32 {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            ((s & 0xFFFF) as f32) / 65535.0
        };
        let (mut ry0, mut ra0, mut rb0) = ([0.0f32; 256], [0.0f32; 256], [0.0f32; 256]);
        let (mut dy0, mut da0, mut db0) = ([0.0f32; 256], [0.0f32; 256], [0.0f32; 256]);
        for i in 0..256 {
            ry0[i] = next();
            ra0[i] = (next() - 0.5) * 0.4;
            rb0[i] = (next() - 0.5) * 0.4;
            dy0[i] = (ry0[i] + (next() - 0.5) * 0.15).clamp(0.0, 1.0);
            da0[i] = ra0[i] + (next() - 0.5) * 0.08;
            db0[i] = rb0[i] + (next() - 0.5) * 0.08;
        }
        let pb = PreparedBlock16::new(&ry0, &ra0, &rb0);

        // Identity must be exact 0.0 on all 25 block-local accumulators
        let (id_acc, _) = eval_block16_v26_extra(&pb, &ry0, &ra0, &rb0);
        let id_vals = [
            id_acc.ss_l0_wm,
            id_acc.ss_l0_wd,
            id_acc.ch_satloss_l1_s2,
            id_acc.ch_satloss_l2_s2,
            id_acc.ch_hue_l2_s2,
            id_acc.mad_l0_dsig2,
            id_acc.mad_l0_comb4,
            id_acc.swd_y_l2_w1_2,
            id_acc.swd_y_l2_shp4,
            id_acc.swd_a_l2_shpm4,
            id_acc.swd_b_l2_shpm4,
            id_acc.fsim_l1_gm_num,
            id_acc.fsim_l1_dir_num,
            id_acc.gain_l0_d_s2,
            id_acc.gain_l0_hv_s2,
            id_acc.gain_l1_d_s2,
            id_acc.gain_l1_hv_s2,
            id_acc.gain_l2_iso_s4,
            id_acc.act_l0_c_num,
            id_acc.act_l1_c_num,
            id_acc.coref_l2_h_s2,
            id_acc.coref_l2_v_s2,
            id_acc.softpeak_l1_y_s6,
            id_acc.softpeak_l2_y_s6,
            id_acc.softpeak_l2_c_s6,
        ];
        for (k, &v) in id_vals.iter().enumerate() {
            assert_eq!(v, 0.0, "non-zero SIMD identity on acc #{k}: {v}");
        }

        // Compare SIMD vs scalar implementation directly via _scalar tier!
        let (simd_acc, simd_pl) = eval_block16_v26_extra(&pb, &dy0, &da0, &db0);
        let extra_only_acc = eval_block16_v26_extra_only(&pb, &dy0, &da0, &db0);
        let mut scal_pl = Block16MadPlanes {
            ry1_l: pb.ry1_l,
            ry1_h: [0.0; 64],
            ry1_v: pb.ry1_h,
            ry1_d: [0.0; 64],
            dy1_l: [0.0; 64],
            dy1_h: [0.0; 64],
            dy1_v: [0.0; 64],
            dy1_d: [0.0; 64],
            ry2_l: [0.0; 16],
            ry2_h: [0.0; 16],
            ry2_v: [0.0; 16],
            ry2_d: [0.0; 16],
            dy2_l: [0.0; 16],
            dy2_h: [0.0; 16],
            dy2_v: [0.0; 16],
            dy2_d: [0.0; 16],
        };
        let mut scal_acc = V26BlockAcc::default();
        eval_block16_v26_extra_impl_scalar_t(
            archmage::ScalarToken,
            &pb,
            &dy0,
            &da0,
            &db0,
            None,
            Some(&mut scal_pl),
            crate::c::model::ModelExecPlan::FULL,
            &mut scal_acc,
        );
        // Bit-exact cross-tier parity (V4/V3 == scalar) across all computed planes!
        for i in 0..64 {
            assert_eq!(simd_pl.ry1_l[i].to_bits(), scal_pl.ry1_l[i].to_bits());
            assert_eq!(simd_pl.ry1_h[i].to_bits(), scal_pl.ry1_h[i].to_bits());
            assert_eq!(simd_pl.ry1_v[i].to_bits(), scal_pl.ry1_v[i].to_bits());
            assert_eq!(simd_pl.ry1_d[i].to_bits(), scal_pl.ry1_d[i].to_bits());
            assert_eq!(simd_pl.dy1_l[i].to_bits(), scal_pl.dy1_l[i].to_bits());
            assert_eq!(simd_pl.dy1_h[i].to_bits(), scal_pl.dy1_h[i].to_bits());
            assert_eq!(simd_pl.dy1_v[i].to_bits(), scal_pl.dy1_v[i].to_bits());
            assert_eq!(simd_pl.dy1_d[i].to_bits(), scal_pl.dy1_d[i].to_bits());
        }
        for i in 0..16 {
            assert_eq!(simd_pl.ry2_l[i].to_bits(), scal_pl.ry2_l[i].to_bits());
            assert_eq!(simd_pl.ry2_h[i].to_bits(), scal_pl.ry2_h[i].to_bits());
            assert_eq!(simd_pl.ry2_v[i].to_bits(), scal_pl.ry2_v[i].to_bits());
            assert_eq!(simd_pl.ry2_d[i].to_bits(), scal_pl.ry2_d[i].to_bits());
            assert_eq!(simd_pl.dy2_l[i].to_bits(), scal_pl.dy2_l[i].to_bits());
            assert_eq!(simd_pl.dy2_h[i].to_bits(), scal_pl.dy2_h[i].to_bits());
            assert_eq!(simd_pl.dy2_v[i].to_bits(), scal_pl.dy2_v[i].to_bits());
            assert_eq!(simd_pl.dy2_d[i].to_bits(), scal_pl.dy2_d[i].to_bits());
        }
        assert_eq!(
            simd_acc.ss_l0_wm.to_bits(),
            extra_only_acc.ss_l0_wm.to_bits()
        );
        assert_eq!(
            simd_acc.swd_y_l2_shp4.to_bits(),
            extra_only_acc.swd_y_l2_shp4.to_bits()
        );
        assert_eq!(
            simd_acc.softpeak_l2_c_s6.to_bits(),
            extra_only_acc.softpeak_l2_c_s6.to_bits()
        );
        let pairs = [
            ("ss_l0_wm", simd_acc.ss_l0_wm, scal_acc.ss_l0_wm),
            ("ss_l0_wd", simd_acc.ss_l0_wd, scal_acc.ss_l0_wd),
            ("ss_l0_wt", simd_acc.ss_l0_wt, scal_acc.ss_l0_wt),
            (
                "ch_satloss_l1_s2",
                simd_acc.ch_satloss_l1_s2,
                scal_acc.ch_satloss_l1_s2,
            ),
            (
                "ch_satloss_l2_s2",
                simd_acc.ch_satloss_l2_s2,
                scal_acc.ch_satloss_l2_s2,
            ),
            ("ch_hue_l2_s2", simd_acc.ch_hue_l2_s2, scal_acc.ch_hue_l2_s2),
            ("mad_l0_dsig2", simd_acc.mad_l0_dsig2, scal_acc.mad_l0_dsig2),
            ("mad_l0_comb4", simd_acc.mad_l0_comb4, scal_acc.mad_l0_comb4),
            (
                "swd_y_l2_w1_2",
                simd_acc.swd_y_l2_w1_2,
                scal_acc.swd_y_l2_w1_2,
            ),
            (
                "swd_y_l2_shp4",
                simd_acc.swd_y_l2_shp4,
                scal_acc.swd_y_l2_shp4,
            ),
            (
                "swd_a_l2_shpm4",
                simd_acc.swd_a_l2_shpm4,
                scal_acc.swd_a_l2_shpm4,
            ),
            (
                "swd_b_l2_shpm4",
                simd_acc.swd_b_l2_shpm4,
                scal_acc.swd_b_l2_shpm4,
            ),
            (
                "fsim_l1_gm_num",
                simd_acc.fsim_l1_gm_num,
                scal_acc.fsim_l1_gm_num,
            ),
            (
                "fsim_l1_dir_num",
                simd_acc.fsim_l1_dir_num,
                scal_acc.fsim_l1_dir_num,
            ),
            ("fsim_l1_den", simd_acc.fsim_l1_den, scal_acc.fsim_l1_den),
            ("gain_l0_d_s2", simd_acc.gain_l0_d_s2, scal_acc.gain_l0_d_s2),
            (
                "gain_l0_hv_s2",
                simd_acc.gain_l0_hv_s2,
                scal_acc.gain_l0_hv_s2,
            ),
            ("gain_l1_d_s2", simd_acc.gain_l1_d_s2, scal_acc.gain_l1_d_s2),
            (
                "gain_l1_hv_s2",
                simd_acc.gain_l1_hv_s2,
                scal_acc.gain_l1_hv_s2,
            ),
            (
                "gain_l2_iso_s4",
                simd_acc.gain_l2_iso_s4,
                scal_acc.gain_l2_iso_s4,
            ),
            ("act_l0_c_num", simd_acc.act_l0_c_num, scal_acc.act_l0_c_num),
            ("act_l0_c_den", simd_acc.act_l0_c_den, scal_acc.act_l0_c_den),
            ("act_l1_c_num", simd_acc.act_l1_c_num, scal_acc.act_l1_c_num),
            ("act_l1_c_den", simd_acc.act_l1_c_den, scal_acc.act_l1_c_den),
            (
                "coref_l2_h_s2",
                simd_acc.coref_l2_h_s2,
                scal_acc.coref_l2_h_s2,
            ),
            (
                "coref_l2_v_s2",
                simd_acc.coref_l2_v_s2,
                scal_acc.coref_l2_v_s2,
            ),
            (
                "softpeak_l1_y_s6",
                simd_acc.softpeak_l1_y_s6,
                scal_acc.softpeak_l1_y_s6,
            ),
            (
                "softpeak_l2_y_s6",
                simd_acc.softpeak_l2_y_s6,
                scal_acc.softpeak_l2_y_s6,
            ),
            (
                "softpeak_l2_c_s6",
                simd_acc.softpeak_l2_c_s6,
                scal_acc.softpeak_l2_c_s6,
            ),
        ];
        for (nm, a, b) in pairs {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "tier parity mismatch on {nm}: {a} vs {b}"
            );
        }

        // Verify f32x8 SIMD matches f64 scalar oracle on MadLo L0 and SWD L2!
        let mut oracle_dsig2 = 0.0f64;
        let mut oracle_comb4 = 0.0f64;
        for ty in 0..4usize {
            for tx in 0..4usize {
                let mut rt = [0.0f32; 16];
                let mut dt = [0.0f32; 16];
                for ly in 0..4 {
                    let row = (ty * 4 + ly) * 16 + tx * 4;
                    rt[ly * 4..ly * 4 + 4].copy_from_slice(&pb.ry0[row..row + 4]);
                    dt[ly * 4..ly * 4 + 4].copy_from_slice(&dy0[row..row + 4]);
                }
                let (ds, cb) = mad_lo_moments_16_scalar(&rt, &dt);
                oracle_dsig2 += ds * ds;
                let cb2 = cb * cb;
                oracle_comb4 += cb2 * cb2;
            }
        }
        assert!(
            (simd_acc.mad_l0_dsig2 - oracle_dsig2).abs() <= 5e-5,
            "mad_l0_dsig2 drift: {} vs {}",
            simd_acc.mad_l0_dsig2,
            oracle_dsig2
        );
        assert!(
            (simd_acc.mad_l0_comb4 - oracle_comb4).abs() <= 5e-5,
            "mad_l0_comb4 drift: {} vs {}",
            simd_acc.mad_l0_comb4,
            oracle_comb4
        );
        let (wy2, sy2) = swd_16_w1_and_shape(&simd_pl.ry2_l, &simd_pl.dy2_l);
        assert_eq!(simd_acc.swd_y_l2_w1_2.to_bits(), (wy2 * wy2).to_bits());
        assert_eq!(
            simd_acc.swd_y_l2_shp4.to_bits(),
            (sy2 * sy2 * sy2 * sy2).to_bits()
        );
    }
}

#[cfg(test)]
mod v26_haar_tests {
    use crate::c::input::{ColorKind, ImageInput};
    use crate::c::pyramid::extract_clean_core_v26;

    #[test]
    fn constant_image_l2_haar_has_zero_dc_leak() {
        let (w, h) = (32, 32);
        let r = vec![120u8; w * h * 3];
        let d = vec![160u8; w * h * 3];
        let ri = ImageInput::U8 {
            rgb: &r,
            w,
            h,
            color: ColorKind::SrgbU8,
        };
        let di = ImageInput::U8 {
            rgb: &d,
            w,
            h,
            color: ColorKind::SrgbU8,
        };
        let (f, _) = extract_clean_core_v26(ri, di, 1, None).unwrap();
        // Constant ref vs shifted constant dist must have ZERO L2 AC detail (ry2_d == dy2_d == 0)
        assert_eq!(f[190], 0.0, "Clean_Gain_L2_Iso_r2_L4 DC leak: {}", f[190]);
        assert_eq!(f[207], 0.0, "Clean_SoftPeak_L2_Y DC leak: {}", f[207]);
        for c in 230..234 {
            assert_eq!(f[c], 0.0, "Clean_MadLo_L2 col {c} DC leak: {}", f[c]);
        }
    }

    #[test]
    fn patch16_v26_zero_halo_matches_full_frame_bit_exact_on_odd_dims() {
        use crate::c::color_space::CleanCoreColorSpace;
        use crate::c::patch16::ZensimCPatch16Session;
        use crate::c::prepared::ZensimCPreparedRef;
        use crate::c::pyramid::extract_clean_core_v26_in_color_space;

        let (w, h) = (131usize, 129usize);
        let mut r = vec![0u8; w * h * 3];
        let mut d = vec![0u8; w * h * 3];
        for y in 0..h {
            for x in 0..w {
                let o = (y * w + x) * 3;
                let rv = ((x * 5 + y * 3 + ((x ^ y) & 31) * 4) % 256) as u8;
                let gv = ((x * 3 + y * 7 + ((x & y) * 9)) % 256) as u8;
                let bv = ((x * 7 + y * 2 + ((x | y) * 5)) % 256) as u8;
                r[o] = rv;
                r[o + 1] = gv;
                r[o + 2] = bv;
                d[o] = rv.saturating_add(((x + y) % 13) as u8);
                d[o + 1] = gv.saturating_sub(((x * 2 + y) % 11) as u8);
                d[o + 2] = bv.saturating_add(((x + y * 3) % 9) as u8);
            }
        }
        let ri = ImageInput::U8 {
            rgb: &r,
            w,
            h,
            color: ColorKind::SrgbU8,
        };
        let di = ImageInput::U8 {
            rgb: &d,
            w,
            h,
            color: ColorKind::SrgbU8,
        };
        let cs = CleanCoreColorSpace::DrwCoA05OkRat25;
        let (full, _) = extract_clean_core_v26_in_color_space(ri, di, cs, 1, None).unwrap();
        let prep = ZensimCPreparedRef::try_new_in_color_space_with_kernel(
            ri,
            cs,
            crate::c::bin4_l2::CleanCoreL2Kernel::Haar2x2,
            None,
        )
        .unwrap();
        let sess =
            ZensimCPatch16Session::try_from_prepared_with_flags(&prep, di, true, true, 0x1f, None)
                .unwrap();
        let p16 = sess.current_features_v26();

        const ZERO_HALO_V26_COLS: &[usize] = &[
            164, 165, 168, 169, 171, 172, 173, 176, 177, 181, 182, 184, 185, 186, 187, 188, 189,
            190, 192, 193, 194, 195, 206, 207, 209,
        ];
        for c in (0..66)
            .chain(120..124)
            .chain(126..154)
            .chain(162..164)
            .chain(ZERO_HALO_V26_COLS.iter().copied())
            .chain(210..222)
            .chain(226..234)
        {
            let diff = (full[c] - p16[c]).abs();
            assert!(
                diff <= 1e-6,
                "zero-halo col {c} mismatch on 131x129: full={} vs patch16={} (diff={diff:e})",
                full[c],
                p16[c]
            );
        }
    }
}
