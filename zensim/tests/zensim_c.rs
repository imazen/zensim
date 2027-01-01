//! Integration, golden-parity, and `zenpsy-testkit` conformance tests for `zensim::c`.

#![cfg(feature = "c")]

use zensim::c::{
    ENGINE_VERSION, PixelFrame, ZensimC, ZensimCError, ZensimCPreparedRef, ZensimCPreset,
};

fn make_u8_pair(w: usize, h: usize, seed: u32, amp: i32) -> (Vec<u8>, Vec<u8>) {
    let n = w * h * 3;
    let mut r = vec![0u8; n];
    let mut d = vec![0u8; n];
    let mut s = seed ^ 0x9E37_79B9;
    for y in 0..h {
        for x in 0..w {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            let i = (y * w + x) * 3;
            let rv = ((x * 255 / w.max(1)) as u8).wrapping_add((s & 31) as u8);
            let gv = ((y * 255 / h.max(1)) as u8).wrapping_add(((s >> 5) & 31) as u8);
            let bv = (((x ^ y) & 0xFF) as u8).wrapping_add(((s >> 10) & 15) as u8);
            r[i] = rv;
            r[i + 1] = gv;
            r[i + 2] = bv;
            let delta = (((s >> 16) % (2 * amp as u32 + 1)) as i32) - amp;
            d[i] = (rv as i32 + delta).clamp(0, 255) as u8;
            d[i + 1] = (gv as i32 - delta / 2).clamp(0, 255) as u8;
            d[i + 2] = (bv as i32 + delta / 3).clamp(0, 255) as u8;
        }
    }
    (r, d)
}

#[test]
fn direct_pixel_frame_identity_warm_parity_and_validation() {
    let (w, h) = (64usize, 48usize);
    let (r_u8, d_u8) = make_u8_pair(w, h, 2026, 20);
    let rf = PixelFrame::srgb_u8(&r_u8, w, h).unwrap();
    let df = PixelFrame::srgb_u8(&d_u8, w, h).unwrap();

    // Short buffer rejected at construction
    assert!(PixelFrame::srgb_u8(&r_u8[..10], w, h).is_err());

    // Exact 0.0 identity across all 7 PixelFrame constructors
    let r_u16: Vec<u16> = r_u8.iter().map(|&b| u16::from(b) * 257).collect();
    let r_nits: Vec<f32> = r_u8.iter().map(|&b| f32::from(b) * 4.0).collect();
    let r_lin: Vec<f32> = r_u8.iter().map(|&b| f32::from(b) / 255.0).collect();
    let (r_triples, _) = r_u8.as_chunks::<3>();
    let p0: Vec<f32> = r_triples.iter().map(|p| f32::from(p[0]) / 255.0).collect();
    let p1: Vec<f32> = r_triples.iter().map(|p| f32::from(p[1]) / 255.0).collect();
    let p2: Vec<f32> = r_triples.iter().map(|p| f32::from(p[2]) / 255.0).collect();

    let frames = [
        PixelFrame::srgb_u8(&r_u8, w, h).unwrap(),
        PixelFrame::display_p3_u8(&r_u8, w, h).unwrap(),
        PixelFrame::display_p3_pq_u16(&r_u16, w, h).unwrap(),
        PixelFrame::bt2020_pq_u16(&r_u16, w, h).unwrap(),
        PixelFrame::linear_bt709_nits_f32(&r_nits, w, h).unwrap(),
        PixelFrame::linear_bt709_f32(&r_lin, w, h, w * 3).unwrap(),
        PixelFrame::planar_linear_bt709([&p0, &p1, &p2], w, h, w).unwrap(),
    ];
    let q = ZensimC::quality_v1();
    for (idx, f) in frames.iter().enumerate() {
        assert_eq!(f.dims(), (w, h));
        let sc = q.score(*f, *f, None).unwrap();
        assert_eq!(
            sc.to_bits(),
            0.0f64.to_bits(),
            "frame #{idx} non-zero identity"
        );
    }

    // Non-finite input fails closed
    let mut bad_lin = r_lin.clone();
    bad_lin[17] = f32::NAN;
    let bad_f = PixelFrame::linear_bt709_f32(&bad_lin, w, h, w * 3).unwrap();
    let err = q.score(rf, bad_f, None).unwrap_err();
    assert_eq!(*err.error(), ZensimCError::NonFiniteInput);

    // One-shot vs warm PreparedRef vs multi-thread bit-exact parity for all 3 presets
    for &preset in ZensimCPreset::all() {
        let m1 = ZensimC::from_preset(preset).with_max_threads(1);
        let mt = ZensimC::from_preset(preset).with_max_threads(0);
        let (sc1, map1) = m1.score_with_map(rf, df, None).unwrap();
        let (sc_mt, map_mt) = mt.score_with_map(rf, df, None).unwrap();
        assert_eq!(sc1.to_bits(), sc_mt.to_bits(), "{preset:?} 1T != MT score");
        assert_eq!(map1, map_mt, "{preset:?} 1T != MT map");

        let prep = m1.prepare_reference(rf, None).unwrap();
        assert_eq!(prep.dims(), (w, h));
        assert!(prep.retained_bytes() > 0);
        let sc_w = prep.score(df, m1.model(), 1, None).unwrap();
        let (sc_wm, map_wm) = prep
            .score_with_map(df, m1.model(), Some(m1.resolved_map_weights()), 1, None)
            .unwrap();
        assert_eq!(sc1.to_bits(), sc_w.to_bits(), "{preset:?} oneshot != warm");
        assert_eq!(
            sc1.to_bits(),
            sc_wm.to_bits(),
            "{preset:?} oneshot != warm map score"
        );
        assert_eq!(map1, map_wm, "{preset:?} oneshot != warm map");

        // Mean conservation: mean(map) == score
        let mean = map1.iter().map(|&v| f64::from(v)).sum::<f64>() / map1.len() as f64;
        assert!(
            (mean - sc1).abs() <= 1e-5 * sc1.abs().max(1.0),
            "{preset:?} map mean {mean} != score {sc1}"
        );
    }
}

#[test]
fn embedded_presets_pin_exact_scores_and_diffmap_checksums() {
    let (w, h) = (64usize, 48usize);
    let (r, d) = make_u8_pair(w, h, 2026, 20);
    let rf = PixelFrame::srgb_u8(&r, w, h).unwrap();
    let df = PixelFrame::srgb_u8(&d, w, h).unwrap();

    // Exact bit-for-bit parity with lilith/riqa#12 promoted presets.
    let expected: &[(ZensimCPreset, f32, f64, f64, f32, u64)] = &[
        (
            ZensimCPreset::QualityV1,
            1.00,
            0.091868807,
            0.101749307,
            0.409007,
            0x83c3_ebd4_6421_ff02,
        ),
        (
            ZensimCPreset::RdoV1,
            1.00,
            0.620406114,
            0.710124055,
            3.196_72,
            0xd522_d5de_2d2d_11f8,
        ),
        (
            ZensimCPreset::MapRdoV1,
            1.00,
            0.189731867,
            0.208900194,
            0.815397,
            0x92c4_04b8_adbb_480d,
        ),
    ];

    for &(p, exp_gamma, exp_sc, exp_l2, exp_mx, exp_fnv) in expected {
        let m = ZensimC::from_preset(p);
        assert_eq!(m.resolved_map_weights().peak_gamma(), exp_gamma);
        assert_eq!(m.version_id().engine_version(), ENGINE_VERSION);
        let (sc, map) = m.score_with_map(rf, df, None).unwrap();
        let l2 = (map
            .iter()
            .map(|&v| f64::from(v) * f64::from(v))
            .sum::<f64>()
            / map.len() as f64)
            .sqrt();
        let mx = map.iter().copied().fold(0.0f32, f32::max);
        let mut fnv: u64 = 0xcbf2_9ce4_8422_2325;
        for &v in &map {
            fnv ^= u64::from(v.to_bits());
            fnv = fnv.wrapping_mul(0x0000_0100_0000_01b3);
        }
        assert!(
            (sc - exp_sc).abs() <= 1e-6,
            "{p:?} score {sc:.9} != {exp_sc} (l2={l2:.9} mx={mx:.6} fnv={fnv:#018x})"
        );
        assert!((l2 - exp_l2).abs() <= 1e-6, "{p:?} map l2 {l2} != {exp_l2}");
        assert!(
            (mx - exp_mx).abs() <= 1e-5,
            "{p:?} map max {mx} != {exp_mx}"
        );
        #[cfg(target_arch = "x86_64")]
        assert_eq!(
            fnv, exp_fnv,
            "{p:?} map checksum {fnv:#018x} != {exp_fnv:#018x}"
        );
        #[cfg(not(target_arch = "x86_64"))]
        let _ = (fnv, exp_fnv);

        // ZSC1 binary round-trip produces identical score & diffmap
        let bin = m.model().to_binary_bytes();
        let reloaded = ZensimC::from_binary_bytes(&bin).unwrap();
        let (sc2, map2) = reloaded.score_with_map(rf, df, None).unwrap();
        assert_eq!(sc.to_bits(), sc2.to_bits());
        assert_eq!(map, map2);
    }
}

#[test]
fn cancellation_stops_prepare_and_score() {
    struct AlwaysStop;
    impl enough::Stop for AlwaysStop {
        fn check(&self) -> Result<(), enough::StopReason> {
            Err(enough::StopReason::Cancelled)
        }
    }
    let pulse = how_far::StopOnly::borrowed(&AlwaysStop);

    let (w, h) = (32, 32);
    let (r, d) = make_u8_pair(w, h, 99, 10);
    let rf = PixelFrame::srgb_u8(&r, w, h).unwrap();
    let df = PixelFrame::srgb_u8(&d, w, h).unwrap();
    let m = ZensimC::quality_v1();
    let err = m.prepare_reference(rf, Some(&pulse)).unwrap_err();
    assert_eq!(
        *err.error(),
        ZensimCError::Stopped(enough::StopReason::Cancelled)
    );
    let prep = ZensimCPreparedRef::try_new_for_model(rf, m.model(), None).unwrap();
    let err2 = prep.score(df, m.model(), 1, Some(&pulse)).unwrap_err();
    assert_eq!(
        *err2.error(),
        ZensimCError::Stopped(enough::StopReason::Cancelled)
    );
}

#[cfg(feature = "zenpsy")]
#[test]
fn zenpsy_api_contracts_and_7_suite_conformance() {
    use zenpsy_api::zenpixels::{PixelFormat, PixelView};
    use zenpsy_api::{EvalOpts, FrameView, Metric, ScoreScale};
    use zenpsy_testkit::{
        MetricProfile, assert_conformance, check_map_semantics, check_metric, check_patch_session,
        check_prepared, check_prepared_resource_plan, check_resource_plan,
        check_staged_patch_session,
    };
    use zensim::c::{
        MAP_KEY, SCORE_KEY, ZERO_AIC_SCORE_KEY, ZensimCMapWeights, ZensimCModel, ZensimCScaleKind,
    };

    // Regression checks for API-pass ScoreSpec & variant-clearing fixes:
    let q1 = ZensimC::quality_v1();
    assert_eq!(q1.id().variant(), Some("quality-1"));
    assert_eq!(q1.score_specs()[0].key(), SCORE_KEY);
    assert_eq!(q1.score_specs()[0].scale(), ScoreScale::PerceptualDistance);
    assert_eq!(q1.map_specs()[0].scale(), ScoreScale::PerceptualDistance);

    // Stripping JND link clears pinned "quality-1" variant label
    let q1_core = q1.into_rdo_core();
    assert_eq!(q1_core.model().scale_kind(), ZensimCScaleKind::ZeroAic);
    assert_eq!(q1_core.id().variant(), Some("custom"));
    assert_eq!(q1_core.score_specs()[0].key(), ZERO_AIC_SCORE_KEY);
    assert_eq!(
        q1_core.score_specs()[0].scale(),
        ScoreScale::PerceptualDistance
    );

    // ZeroAic + LinearEnergy map declares "dist" unit (not "JND")
    let rdo_le = ZensimC::rdo_v1().with_linear_energy_map();
    assert_eq!(rdo_le.map_specs()[0].scale(), ScoreScale::LinearEnergy);
    assert_eq!(rdo_le.map_specs()[0].unit(), "dist");

    // Overriding peak_gamma != 1.0 falls back from PerceptualDistance to LinearEnergy
    let rdo_g2 = ZensimC::rdo_v1().with_map_weights(
        ZensimCMapWeights::from_model(&ZensimCModel::rdo_v1()).with_peak_gamma(2.0),
    );
    assert_eq!(rdo_g2.map_specs()[0].scale(), ScoreScale::LinearEnergy);

    // Full zenpsy-testkit conformance for all 3 promoted presets + paired patch model
    let jnd_profile = MetricProfile::new()
        .with_min_size((8, 8))
        .with_inputs(true, true, true)
        .with_primary_map(Some(MAP_KEY))
        .with_scalar_keys(&[SCORE_KEY])
        .with_sample_size((64, 64))
        .with_supports_patch_session(false);

    let rdo_patch_profile = MetricProfile::new()
        .with_min_size((8, 8))
        .with_inputs(true, true, true)
        .with_primary_map(Some(MAP_KEY))
        .with_scalar_keys(&[ZERO_AIC_SCORE_KEY])
        .with_sample_size((64, 64))
        .with_supports_patch_session(true);

    let mut m_q1 = ZensimC::quality_v1();
    assert_conformance(check_metric(&mut m_q1, &jnd_profile));
    assert_conformance(check_prepared(&mut m_q1, &jnd_profile));
    assert_conformance(check_map_semantics(&mut m_q1, &jnd_profile));
    assert_conformance(check_resource_plan(&m_q1, &jnd_profile));
    assert_conformance(check_prepared_resource_plan(&m_q1, &jnd_profile));

    let mut m_map_rdo = ZensimC::map_rdo_v1();
    assert_conformance(check_metric(&mut m_map_rdo, &jnd_profile));
    assert_conformance(check_prepared(&mut m_map_rdo, &jnd_profile));
    assert_conformance(check_map_semantics(&mut m_map_rdo, &jnd_profile));
    assert_conformance(check_resource_plan(&m_map_rdo, &jnd_profile));
    assert_conformance(check_prepared_resource_plan(&m_map_rdo, &jnd_profile));

    let mut m_rdo = ZensimC::rdo_v1();
    assert_conformance(check_metric(&mut m_rdo, &rdo_patch_profile));
    assert_conformance(check_prepared(&mut m_rdo, &rdo_patch_profile));
    assert_conformance(check_map_semantics(&mut m_rdo, &rdo_patch_profile));
    assert_conformance(check_resource_plan(&m_rdo, &rdo_patch_profile));
    assert_conformance(check_prepared_resource_plan(&m_rdo, &rdo_patch_profile));
    assert_conformance(check_patch_session(&m_rdo, &rdo_patch_profile, 1e-5));
    assert_conformance(check_staged_patch_session(&m_rdo, &rdo_patch_profile, 1e-5));

    // Paired QualityV1.into_rdo_core() + RdoV1 shares one prepared reference
    assert!(
        ZensimC::quality_v1()
            .with_patch16_model(ZensimCModel::rdo_v1())
            .is_err()
    );
    let mut paired = ZensimC::quality_v1()
        .into_rdo_core()
        .with_patch16_model(ZensimCModel::rdo_v1())
        .unwrap();
    assert_conformance(check_metric(&mut paired, &rdo_patch_profile));
    assert_conformance(check_prepared(&mut paired, &rdo_patch_profile));
    assert_conformance(check_map_semantics(&mut paired, &rdo_patch_profile));

    // Direct FrameView evaluation matches direct PixelFrame evaluation bit-identically
    let (w, h) = (64usize, 48usize);
    let (r, d) = make_u8_pair(w, h, 2026, 20);
    let rfv = FrameView::from(
        PixelView::new(&r, w as u32, h as u32, w * 3, PixelFormat::RGB8_SRGB).unwrap(),
    );
    let dfv = FrameView::from(
        PixelView::new(&d, w as u32, h as u32, w * 3, PixelFormat::RGB8_SRGB).unwrap(),
    );
    let ev = m_q1
        .evaluate(&rfv, &dfv, EvalOpts::new().with_native_map())
        .unwrap();
    let (sc_dir, map_dir) = m_q1
        .score_with_map(
            PixelFrame::srgb_u8(&r, w, h).unwrap(),
            PixelFrame::srgb_u8(&d, w, h).unwrap(),
            None,
        )
        .unwrap();
    assert_eq!(ev.score().unwrap().to_bits(), sc_dir.to_bits());
    assert_eq!(ev.diffmap().unwrap(), map_dir.as_slice());
}
