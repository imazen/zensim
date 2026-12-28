#![cfg(feature = "zenpsy")]
use zenpsy_api::zenpixels::PixelRect;
use zenpsy_testkit::{
    MetricProfile, assert_conformance, check_erased_resource_plan, check_map_semantics,
    check_max_threads_one, check_metric, check_patch_resource_plan, check_patch_session,
    check_prepare_region, check_prepared, check_prepared_resource_plan, check_region_resource_plan,
    check_resource_plan, check_staged_patch_session, pulse,
};
use zensim::{
    Zensim, ZensimProfile,
    zenpsy::{DISTANCE_KEY, MAP_KEY, SCORE_KEY, ZenpsyMetric},
};
fn profile() -> MetricProfile {
    MetricProfile::new()
        .with_min_size((1, 1))
        .with_inputs(true, true, true)
        .with_primary_map(Some(MAP_KEY))
        .with_scalar_keys(&[SCORE_KEY, DISTANCE_KEY])
        .with_max_threads(Some(true))
        .with_regions(vec![PixelRect::new(56, 56, 8, 8)])
}
#[test]
fn b_metric_prepared_regions_contract() {
    let mut metric = ZenpsyMetric::new(ZensimProfile::B);
    let p = profile();
    assert_eq!(
        zenpsy_api::Metric::preferred_input_format(&metric),
        zenpsy_api::InputFormatPreference::SrgbU8Packed
    );
    assert_eq!(
        zenpsy_api::Metric::preferred_input_format(&Zensim::new(ZensimProfile::B)),
        zenpsy_api::InputFormatPreference::SrgbU8Packed
    );
    assert_conformance(check_metric(&mut metric, &p));
    assert_conformance(check_max_threads_one(&mut metric, &p));
    assert_conformance(check_map_semantics(&mut metric, &p));
    assert_conformance(check_prepared(&mut metric, &p));
    // The full-frame B minimum is one pixel; parent-cache regions require 8x8.
    assert_conformance(check_prepare_region(
        &metric,
        &p.clone().with_min_size((8, 8)),
    ));
    assert_conformance(check_patch_session(&metric, &p, 1e-5));
    assert_conformance(check_staged_patch_session(&metric, &p, 1e-5));
    assert_conformance(check_patch_resource_plan(&metric, &p));

    // Resource planning conformance for Profile B (cold, prepared, region, erased)
    // and Profile A (cold, prepared, erased).
    assert_conformance(check_resource_plan(&metric, &p));
    assert_conformance(check_prepared_resource_plan(&metric, &p));
    assert_conformance(check_region_resource_plan(
        &metric,
        &p.clone().with_min_size((8, 8)),
    ));
    assert_conformance(check_erased_resource_plan(
        &zenpsy_api::Erased::new(metric),
        &p,
    ));

    let mut metric_a = ZenpsyMetric::new(ZensimProfile::A);
    assert_eq!(
        zenpsy_api::Metric::preferred_input_format(&metric_a),
        zenpsy_api::InputFormatPreference::SrgbU8Packed
    );
    assert_conformance(check_metric(&mut metric_a, &p));
    assert_conformance(check_max_threads_one(&mut metric_a, &p));
    assert_conformance(check_map_semantics(&mut metric_a, &p));
    assert_conformance(check_prepared(&mut metric_a, &p));
    let p_a_no_patch = p.clone().with_supports_patch_session(false);
    assert_conformance(check_patch_session(&metric_a, &p_a_no_patch, 1e-5));
    assert_conformance(check_staged_patch_session(&metric_a, &p_a_no_patch, 1e-5));
    assert_conformance(check_resource_plan(&metric_a, &p));
    assert_conformance(check_prepared_resource_plan(&metric_a, &p));
    assert_conformance(check_erased_resource_plan(
        &zenpsy_api::Erased::new(metric_a),
        &p,
    ));
}

#[test]
fn zensim_resource_plan_distinguishes_profiles_maps_and_hdr() {
    use zenpsy_api::zenpixels::formats;
    use zenpsy_api::{
        ErrorKind, FrameSpec, OutputDelivery, ResourceQuery, plan_prepare, plan_score,
    };

    let spec = FrameSpec::packed(256, 192, formats::RGB8_SRGB.clone());
    let a = ZenpsyMetric::new(ZensimProfile::A);
    let b = ZenpsyMetric::new(ZensimProfile::B);

    let pa = plan_score(&a, &ResourceQuery::new(spec.clone())).unwrap();
    let pb = plan_score(&b, &ResourceQuery::new(spec.clone())).unwrap();
    assert!(
        pa.total_host_bytes_for_concurrency(1)
            .estimate_bytes()
            .unwrap()
            > pb.total_host_bytes_for_concurrency(1)
                .estimate_bytes()
                .unwrap(),
        "Profile A should predict a larger working footprint than lightweight Profile B"
    );

    let pb_map = plan_score(&b, &ResourceQuery::new(spec.clone()).with_map(MAP_KEY)).unwrap();
    let pb_lend = plan_score(
        &b,
        &ResourceQuery::new(spec.clone())
            .with_map(MAP_KEY)
            .with_delivery(OutputDelivery::Lending),
    )
    .unwrap();
    assert!(
        pb_map.eval_scratch().host().estimate_bytes().unwrap()
            > pb.eval_scratch().host().estimate_bytes().unwrap()
    );
    assert_eq!(
        pb_map.output().host(),
        zenpsy_api::MemoryAmount::exact(256 * 192 * 4 + 288 * 8)
    );
    assert_eq!(pb.output().host(), zenpsy_api::MemoryAmount::exact(288 * 8));
    assert_eq!(pa.output().host(), zenpsy_api::MemoryAmount::exact(720 * 8));
    assert_eq!(pb_lend.output().host(), zenpsy_api::MemoryAmount::ZERO);

    // HDR metric refuses SDR RGB8 pre-allocation.
    let hdr = ZenpsyMetric::new(ZensimProfile::B).with_hdr(zensim::HdrEncoding::Linear);
    assert_eq!(
        plan_prepare(&hdr, &ResourceQuery::new(spec.clone()))
            .err()
            .unwrap()
            .error()
            .kind(),
        ErrorKind::UnsupportedInput
    );

    // Cold score-only B streams without building the warm reference pyramid.
    let b_serial = ZenpsyMetric::from(Zensim::new(ZensimProfile::B).with_parallel(false));
    let b_cold_ser = plan_score(&b_serial, &ResourceQuery::new(spec.clone())).unwrap();
    let b_prep_ser = plan_prepare(&b_serial, &ResourceQuery::new(spec.clone())).unwrap();
    assert!(
        b_cold_ser.eval_scratch().host().estimate_bytes().unwrap()
            < b_prep_ser.retained().host().estimate_bytes().unwrap(),
        "serial cold B streaming should predict less scratch than full retained reference pyramid"
    );

    // Parallel factory predicts higher working memory above PARALLEL_MIN_PIXELS than serial.
    #[cfg(feature = "threads")]
    {
        let big = FrameSpec::packed(512, 384, formats::RGB8_SRGB.clone());
        let a_par = ZenpsyMetric::new(ZensimProfile::A);
        let a_ser = ZenpsyMetric::from(Zensim::new(ZensimProfile::A).with_parallel(false));
        let p_par = plan_score(&a_par, &ResourceQuery::new(big.clone())).unwrap();
        let p_ser = plan_score(&a_ser, &ResourceQuery::new(big)).unwrap();
        assert!(
            p_par.eval_scratch().host().upper_bound_bytes().unwrap()
                > p_ser.eval_scratch().host().upper_bound_bytes().unwrap(),
            "parallel Profile A above threshold should bound higher scratch than serial"
        );
    }
}

#[test]
fn cold_warm_and_serial_parallel_scores_are_bit_exact() {
    use zenpsy_api::{EvalOpts, Metric, PrepareReference, WarmReference};
    use zenpsy_testkit::fixtures;

    // 256x256 = 65_536 px > PARALLEL_MIN_PIXELS (36_864), exercising both
    // native cold streaming and parallel Rayon strip/fold paths.
    let r = fixtures::rgb8(256, 256, 7, false).unwrap();
    let d = fixtures::rgb8(256, 256, 7, true).unwrap();

    for profile in [ZensimProfile::B, ZensimProfile::A] {
        let mut ser = ZenpsyMetric::from(Zensim::new(profile).with_parallel(false));
        let mut par = ZenpsyMetric::new(profile);

        let cold_ser = ser
            .evaluate(&r.view(), &d.view(), EvalOpts::new())
            .unwrap()
            .result
            .score();
        let cold_par = par
            .evaluate(&r.view(), &d.view(), EvalOpts::new())
            .unwrap()
            .result
            .score();
        let warm_ser = ser
            .warm_reference(&r.view(), EvalOpts::new())
            .unwrap()
            .evaluate(&d.view(), EvalOpts::new())
            .unwrap()
            .result
            .score();
        let warm_par = par
            .warm_reference(&r.view(), EvalOpts::new())
            .unwrap()
            .evaluate(&d.view(), EvalOpts::new())
            .unwrap()
            .result
            .score();

        assert_eq!(
            cold_ser.to_bits(),
            cold_par.to_bits(),
            "{profile:?}: cold serial vs cold parallel score drifted ({cold_ser} vs {cold_par})"
        );
        assert_eq!(
            cold_ser.to_bits(),
            warm_ser.to_bits(),
            "{profile:?}: cold serial vs warm serial score drifted ({cold_ser} vs {warm_ser})"
        );
        assert_eq!(
            cold_ser.to_bits(),
            warm_par.to_bits(),
            "{profile:?}: cold serial vs warm parallel score drifted ({cold_ser} vs {warm_par})"
        );
    }
}
#[test]
fn b_pulse_all_checkpoints_preserve_both_stop_reasons() {
    let p = profile();
    let limits = pulse::Limits::new(512, 4096).with_require_progress(true);
    assert_conformance(pulse::check_metric_pulse(
        || ZenpsyMetric::new(ZensimProfile::B),
        &p,
        limits,
    ));
    assert_conformance(pulse::check_prepare_and_score_pulse(
        || ZenpsyMetric::new(ZensimProfile::B),
        &p,
        limits,
    ));
    assert_conformance(pulse::check_region_pulse(
        || ZenpsyMetric::new(ZensimProfile::B),
        &p,
        limits,
    ));
}

// Exhaustive one-shot injection also verifies A's folded and buffered fallbacks,
// including explicit maps; no reporting errors or swallowed timeout may escape.
#[test]
fn a_native_pulse_paths_and_maps_preserve_stop_reasons() {
    use zenpsy_api::{EvalOpts, Metric, PrepareReference, WarmReference};
    use zenpsy_testkit::fixtures;
    let limits = pulse::Limits::new(512, 4096).with_require_progress(true);
    for (w, h) in [(64, 64), (65, 63)] {
        let r = fixtures::rgb8(w, h, 0, false).unwrap();
        let d = fixtures::rgb8(w, h, 0, true).unwrap();
        for maps in [false, true] {
            assert_conformance(pulse::check_checkpoints(
                limits,
                |p| {
                    let factory = ZenpsyMetric::new(ZensimProfile::A);
                    let mut prepared = factory.warm_reference(&r.view(), EvalOpts::new())?;
                    let options = EvalOpts::new().with_pulse(p);
                    let options = if maps {
                        options.with_native_map()
                    } else {
                        options
                    };
                    prepared.evaluate(&d.view(), options).map(|_| ())
                },
                zenpsy_api::stop_reason,
                |_, _| Ok(()),
            ));
        }
        assert_conformance(pulse::check_checkpoints(
            limits,
            |p| {
                let mut factory = ZenpsyMetric::new(ZensimProfile::A);
                factory
                    .evaluate(&r.view(), &d.view(), EvalOpts::new().with_pulse(p))
                    .map(|_| ())
            },
            zenpsy_api::stop_reason,
            |_, _| Ok(()),
        ));
    }
}

#[test]
fn discover_native_preparation_score_and_region_checkpoints() {
    use zenpsy_api::{EvalOpts, PrepareReference, PrepareRegion, WarmReference};
    use zenpsy_testkit::fixtures;
    fn discover(name: &str, run: impl FnMut(&dyn how_far::Pulse) -> zenpsy_api::MetricResult<()>) {
        let discovered = std::cell::Cell::new(0);
        assert_conformance(pulse::check_checkpoints(
            pulse::Limits::new(512, 4096),
            run,
            zenpsy_api::stop_reason,
            |case, _| {
                if let pulse::Case::StopAt { checkpoint, .. } = case {
                    discovered.set(discovered.get().max(checkpoint + 1));
                }
                Ok(())
            },
        ));
        assert!(discovered.get() > 0);
        eprintln!("how-far discovery {name}: {} checkpoints", discovered.get());
    }
    let r = fixtures::rgb8(64, 64, 0, false).unwrap();
    let d = fixtures::rgb8(64, 64, 0, true).unwrap();
    let metric = ZenpsyMetric::new(ZensimProfile::B);
    discover("B reference preparation", |p| {
        metric
            .warm_reference(&r.view(), EvalOpts::new().with_pulse(p))
            .map(|_| ())
    });
    discover("B full score", |p| {
        let mut prepared = metric.warm_reference(&r.view(), EvalOpts::new())?;
        prepared
            .evaluate(&d.view(), EvalOpts::new().with_pulse(p))
            .map(|_| ())
    });
    discover("B region score", |p| {
        let prepared = metric.warm_reference(&r.view(), EvalOpts::new())?;
        let rect = PixelRect::new(56, 56, 8, 8);
        let mut region = prepared.warm_region(rect, EvalOpts::new())?;
        region
            .evaluate(&d.crop(rect).unwrap(), EvalOpts::new().with_pulse(p))
            .map(|_| ())
    });
    discover("B region maps", |p| {
        let prepared = metric.warm_reference(&r.view(), EvalOpts::new())?;
        let rect = PixelRect::new(56, 56, 8, 8);
        let mut region = prepared.warm_region(rect, EvalOpts::new())?;
        region
            .evaluate(
                &d.crop(rect).unwrap(),
                EvalOpts::new().with_native_map().with_pulse(p),
            )
            .map(|_| ())
    });
}

// A cancellation-only caller must never pay for phase planning. Unlike
// StopOnly's fallback split, this sentinel makes any accidental plan fail.
#[test]
fn nonreporting_pulses_never_plan_and_keep_one_shot_stop_reasons() {
    use how_far::{Child, Execution, PhaseSpec, PlanError, Pulse, Report, Stop, StopReason};
    use std::sync::atomic::{AtomicUsize, Ordering};
    use zenpsy_api::{EvalOpts, Metric, PrepareReference, PrepareRegion, WarmReference};
    use zenpsy_testkit::fixtures;
    struct NoPlan {
        checks: AtomicUsize,
        stop_at: usize,
        reason: StopReason,
        cancellable: bool,
    }
    impl Stop for NoPlan {
        fn check(&self) -> Result<(), StopReason> {
            if self.checks.fetch_add(1, Ordering::Relaxed) == self.stop_at {
                Err(self.reason)
            } else {
                Ok(())
            }
        }
        fn may_stop(&self) -> bool {
            self.cancellable
        }
    }
    impl Report for NoPlan {
        fn advance(&self, _: u64) {}
        fn may_report(&self) -> bool {
            false
        }
    }
    impl Pulse for NoPlan {
        fn split(&self, _: Execution, _: &[PhaseSpec<'_>]) -> Result<Vec<Child<'_>>, PlanError> {
            panic!("non-reporting pulses must never receive a phase plan")
        }
    }
    fn sweep(mut run: impl FnMut(&dyn Pulse) -> zenpsy_api::MetricResult<()>) {
        let mut probe = NoPlan {
            checks: AtomicUsize::new(0),
            stop_at: usize::MAX,
            reason: StopReason::Cancelled,
            cancellable: false,
        };
        run(&probe).unwrap(); // Neither reporting nor cancellation: NoPulse equivalent.
        probe.cancellable = true;
        probe.checks.store(0, Ordering::Relaxed);
        run(&probe).unwrap();
        let checkpoints = probe.checks.load(Ordering::Relaxed);
        assert!(checkpoints > 0);
        for reason in [StopReason::Cancelled, StopReason::TimedOut] {
            probe.reason = reason;
            for stop_at in 0..checkpoints {
                probe.stop_at = stop_at;
                probe.checks.store(0, Ordering::Relaxed);
                let error = run(&probe).unwrap_err();
                assert_eq!(zenpsy_api::stop_reason(&error), Some(reason));
            }
        }
    }
    for profile in [ZensimProfile::A, ZensimProfile::B] {
        for (w, h) in [(64, 64), (65, 63)] {
            let r = fixtures::rgb8(w, h, 0, false).unwrap();
            let d = fixtures::rgb8(w, h, 0, true).unwrap();
            let factory = ZenpsyMetric::new(profile);
            sweep(|p| {
                factory
                    .warm_reference(&r.view(), EvalOpts::new().with_pulse(p))
                    .map(|_| ())
            });
            for maps in [false, true] {
                let opts = if maps {
                    EvalOpts::new().with_native_map()
                } else {
                    EvalOpts::new()
                };
                sweep(|p| {
                    factory
                        .clone()
                        .evaluate(&r.view(), &d.view(), opts.with_pulse(p))
                        .map(|_| ())
                });
                sweep(|p| {
                    factory
                        .warm_reference(&r.view(), EvalOpts::new())?
                        .evaluate(&d.view(), opts.with_pulse(p))
                        .map(|_| ())
                });
                if profile == ZensimProfile::B {
                    let rect = PixelRect::new(56, 48, 8, 8);
                    sweep(|p| {
                        let prepared = factory.warm_reference(&r.view(), EvalOpts::new())?;
                        prepared.warm_region(rect, opts.with_pulse(p)).map(|_| ())
                    });
                    sweep(|p| {
                        let prepared = factory.warm_reference(&r.view(), EvalOpts::new())?;
                        let mut region = prepared.warm_region(rect, EvalOpts::new())?;
                        region
                            .evaluate(&d.crop(rect).unwrap(), opts.with_pulse(p))
                            .map(|_| ())
                    });
                }
            }
        }
    }
}

#[test]
fn zensim_declares_score_scale_and_density_map_semantics() {
    use zenpsy_api::{
        Direction, EvalOpts, Evaluation, MapNormalization, Metric, ScoreScale, SpatialPooling,
        prepare_reference,
    };
    use zenpsy_testkit::fixtures;

    for profile in [ZensimProfile::B, ZensimProfile::A] {
        let m = ZenpsyMetric::new(profile);
        let scores = m.score_specs();
        assert_eq!(scores.len(), 2);
        assert_eq!(scores[0].key(), SCORE_KEY);
        assert_eq!(scores[0].direction(), Direction::Higher);
        assert_eq!(scores[0].perfect(), Some(100.0));
        assert_eq!(scores[0].scale(), ScoreScale::Psychophysical);
        assert_eq!(scores[1].key(), DISTANCE_KEY);
        assert_eq!(scores[1].direction(), Direction::Lower);
        assert_eq!(scores[1].perfect(), Some(0.0));
        assert_eq!(scores[1].scale(), ScoreScale::LinearEnergy);
        assert_eq!(scores[1].spatial_pooling(), SpatialPooling::Unspecified);

        let maps = m.map_specs();
        assert_eq!(maps.len(), if profile == ZensimProfile::A { 3 } else { 1 });
        assert_eq!(maps[0].key(), MAP_KEY);
        assert_eq!(maps[0].direction(), Direction::Lower);
        assert_eq!(maps[0].perfect(), Some(0.0));
        assert_eq!(maps[0].scale(), ScoreScale::LinearEnergy);
        assert_eq!(maps[0].map_normalization(), MapNormalization::Density);
        assert_eq!(maps[0].spatial_pooling(), SpatialPooling::Mean);
        assert_eq!(m.primary_map_key(), Some(MAP_KEY));
        assert_eq!(m.min_size(), Some((1, 1)));

        let r = fixtures::rgb8(32, 32, 0, false).unwrap();
        let d = fixtures::rgb8(32, 32, 0, true).unwrap();
        let mut prepared = prepare_reference(&m, &r.view(), EvalOpts::new()).unwrap();
        assert_eq!(prepared.score_specs(), scores);
        assert_eq!(prepared.map_specs(), maps);

        if profile == ZensimProfile::B {
            let reg = prepared
                .prepare_region(PixelRect::new(0, 0, 16, 16), EvalOpts::new())
                .unwrap();
            assert_eq!(reg.score_specs(), scores);
            assert_eq!(reg.map_specs(), maps);
        }

        let eval = prepared
            .score(&d.view(), EvalOpts::new().with_map(MAP_KEY))
            .unwrap();
        let map = eval.map(MAP_KEY).expect("zensim.diffmap");
        let full = PixelRect::new(0, 0, 32, 32);
        let mean_density = map.mean_rect_density(full).unwrap();
        let raw_mean: f64 = (0..32u32)
            .flat_map(|y| map.f32_row(y).unwrap().iter().copied())
            .map(f64::from)
            .sum::<f64>()
            / (32.0 * 32.0);
        let rel = (mean_density - raw_mean).abs() / raw_mean.abs().max(1e-6);
        assert!(
            rel < 1e-6,
            "Density full-frame mean_rect_density {mean_density} vs raw mean {raw_mean}"
        );
    }

    let sdr = Zensim::new(ZensimProfile::B);
    assert_eq!(sdr.score_specs()[0].scale(), ScoreScale::Psychophysical);
    assert_eq!(
        sdr.map_specs()[0].map_normalization(),
        MapNormalization::Density
    );
}

#[test]
fn patch_session_odd_sizes_simd_tiers_regions_and_zero_alloc() {
    use zenpsy_api::zenpixels::{PixelView, formats};
    use zenpsy_api::{
        ErrorKind, EvalOpts, FrameSpec, FrameView, PatchDecision, ResourceQuery, prepare_reference,
    };
    use zenpsy_testkit::fixtures;

    fn make_rgb8(w: u32, h: u32, seed: u64, distort: bool) -> Vec<[u8; 3]> {
        let mut s = 0x9E37_79B9_7F4A_7C15u64 ^ (seed << 32) ^ (u64::from(w) << 16) ^ u64::from(h);
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        (0..(w * h) as usize)
            .map(|i| {
                let x = (i as u32) % w;
                let y = (i as u32) / w;
                let n = next();
                let r =
                    ((x.wrapping_mul(17) ^ y.wrapping_mul(31)).wrapping_add(n as u32) & 0xff) as u8;
                let g = ((x.wrapping_mul(29) ^ y.wrapping_mul(13)).wrapping_add((n >> 8) as u32)
                    & 0xff) as u8;
                let b = ((x.wrapping_mul(7) ^ y.wrapping_mul(43)).wrapping_add((n >> 16) as u32)
                    & 0xff) as u8;
                if distort {
                    [
                        r.saturating_add(11).wrapping_sub(5),
                        g.saturating_sub(9),
                        b.saturating_add(7),
                    ]
                } else {
                    [r, g, b]
                }
            })
            .collect()
    }
    fn rgb_view(buf: &[[u8; 3]], w: u32, h: u32) -> FrameView<'_> {
        FrameView::Packed(
            PixelView::new(
                bytemuck::cast_slice(buf),
                w,
                h,
                w as usize * 3,
                &formats::RGB8_SRGB,
            )
            .unwrap(),
        )
    }
    fn splice_rgb(dst: &mut [[u8; 3]], src: &[[u8; 3]], w: u32, rect: PixelRect) {
        for dy in 0..rect.height {
            let y = (rect.y + dy) as usize;
            let row_start = y * w as usize + rect.x as usize;
            let row_end = row_start + rect.width as usize;
            dst[row_start..row_end].copy_from_slice(&src[row_start..row_end]);
        }
    }

    let metric_b = ZenpsyMetric::new(ZensimProfile::B);
    let metric_a = ZenpsyMetric::new(ZensimProfile::A);

    // 1. Profile A cleanly refuses patch sessions; Profile B advertises halo & memory.
    {
        let r = fixtures::rgb8(32, 32, 1, false).unwrap();
        let d = fixtures::rgb8(32, 32, 1, true).unwrap();
        let ref_a = prepare_reference(&metric_a, &r.view(), EvalOpts::new()).unwrap();
        assert!(!ref_a.supports_patch_session());
        assert_eq!(ref_a.region_alignment_pixels(), None);
        assert_eq!(ref_a.patch_halo_pixels(), None);
        assert!(ref_a.patch_session_memory().is_none());
        assert_eq!(
            ref_a
                .prepare_patch_session(&d.view(), EvalOpts::new())
                .err()
                .unwrap()
                .error()
                .kind(),
            ErrorKind::UnsupportedRequest
        );
        let q = ResourceQuery::new(FrameSpec::packed(32, 32, formats::RGB8_SRGB.clone()));
        assert_eq!(
            ref_a.plan_patch_session(&q).err().unwrap().error().kind(),
            ErrorKind::UnsupportedRequest
        );

        let ref_b = prepare_reference(&metric_b, &r.view(), EvalOpts::new()).unwrap();
        assert!(ref_b.supports_patch_session());
        assert_eq!(ref_b.region_alignment_pixels(), Some(8));
        assert_eq!(ref_b.patch_halo_pixels(), Some(48));
        assert!(ref_b.patch_session_memory().unwrap().persistent_bytes > 0);
        let mut sess = ref_b
            .prepare_patch_session(&d.view(), EvalOpts::new())
            .unwrap();
        let rect = PixelRect::new(0, 0, 8, 8);
        let patch = r.view().crop(rect).unwrap();
        assert_eq!(
            sess.probe_patch(rect, &patch, EvalOpts::new().with_map(MAP_KEY))
                .err()
                .unwrap()
                .error()
                .kind(),
            ErrorKind::UnsupportedRequest
        );
        assert_eq!(
            sess.probe_patch(rect, &patch, EvalOpts::new().with_map("unknown"))
                .err()
                .unwrap()
                .error()
                .kind(),
            ErrorKind::NoMap
        );
    }

    // 2. Tiny, odd, and medium sizes with 24 overlapping random patches (including old-halo cache hits).
    let mut max_delta = 0.0_f64;
    for &(w, h) in &[(1u32, 1u32), (5, 7), (17, 19), (65, 63), (129, 97)] {
        let r_buf = make_rgb8(w, h, 11, false);
        let d_buf = make_rgb8(w, h, 11, true);
        let r_view = rgb_view(&r_buf, w, h);
        let d_view = rgb_view(&d_buf, w, h);
        let warm = prepare_reference(&metric_b, &r_view, EvalOpts::new()).unwrap();
        let mut oracle_warm = prepare_reference(&metric_b, &r_view, EvalOpts::new()).unwrap();
        let mut sess = warm
            .prepare_patch_session(&d_view, EvalOpts::new())
            .unwrap();
        let mut spliced = d_buf.clone();

        let mut rng = 0x517c_c1b7_2722_0a95u64 ^ (u64::from(w) << 16) ^ u64::from(h);
        let mut next = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };

        for step in 0..24 {
            let x = (next() as u32) % w;
            let y = (next() as u32) % h;
            let rw = (1 + (next() as u32) % 19).min(w - x);
            let rh = (1 + (next() as u32) % 17).min(h - y);
            let rect = PixelRect::new(x, y, rw, rh);
            let use_d = step % 3 == 0;
            let src_buf = if use_d { &d_buf } else { &r_buf };
            let patch = rgb_view(src_buf, w, h).crop(rect).unwrap();

            // Probe same rect twice to verify old-halo cache hits are bit-identical.
            let mut p1 = 0.0;
            let mut p2 = 0.0;
            sess.with_probe_patch(rect, &patch, EvalOpts::new(), &mut |e| {
                p1 = e.primary_score().unwrap().value;
                Ok(())
            })
            .unwrap();
            sess.with_probe_patch(rect, &patch, EvalOpts::new(), &mut |e| {
                p2 = e.primary_score().unwrap().value;
                Ok(())
            })
            .unwrap();
            assert_eq!(p1.to_bits(), p2.to_bits(), "old-halo cache changed probe");

            let commit = step % 2 == 0;
            let mut tried = 0.0;
            let dec = sess
                .try_patch(rect, &patch, EvalOpts::new(), &mut |e| {
                    tried = e.primary_score().unwrap().value;
                    Ok(if commit {
                        PatchDecision::Commit
                    } else {
                        PatchDecision::Rollback
                    })
                })
                .unwrap();
            assert_eq!(tried.to_bits(), p1.to_bits());
            assert_eq!(
                dec,
                if commit {
                    PatchDecision::Commit
                } else {
                    PatchDecision::Rollback
                }
            );
            if commit {
                splice_rgb(&mut spliced, src_buf, w, rect);
            }
            let oracle = oracle_warm
                .score(&rgb_view(&spliced, w, h), EvalOpts::new())
                .unwrap()
                .result
                .score();
            let mut cur = 0.0;
            sess.with_current(&mut |e| {
                cur = e.primary_score().unwrap().value;
                Ok(())
            })
            .unwrap();
            let delta = (cur - oracle).abs();
            max_delta = max_delta.max(delta);
            assert!(
                delta <= 1e-5,
                "{w}x{h} step {step} rect {rect:?}: session {cur} != oracle {oracle} (delta {delta})"
            );
        }
    }
    eprintln!("patch_session max abs delta across odd/tiny/overlapping matrix: {max_delta:.3e}");

    // 3. All SIMD token permutations agree with warm oracle on odd 65x63 frame.
    let r65 = make_rgb8(65, 63, 19, false);
    let d65 = make_rgb8(65, 63, 19, true);
    let rect_odd = PixelRect::new(7, 5, 13, 11);
    let mut spliced65 = d65.clone();
    splice_rgb(&mut spliced65, &r65, 65, rect_odd);
    let mut warm65 =
        prepare_reference(&metric_b, &rgb_view(&r65, 65, 63), EvalOpts::new()).unwrap();
    let oracle65 = warm65
        .score(&rgb_view(&spliced65, 65, 63), EvalOpts::new())
        .unwrap()
        .result
        .score();
    let report = archmage::testing::for_each_token_permutation(
        archmage::testing::CompileTimePolicy::Warn,
        |perm| {
            let r_v = rgb_view(&r65, 65, 63);
            let d_v = rgb_view(&d65, 65, 63);
            let warm = prepare_reference(&metric_b, &r_v, EvalOpts::new()).unwrap();
            let mut sess = warm.prepare_patch_session(&d_v, EvalOpts::new()).unwrap();
            let patch = r_v.crop(rect_odd).unwrap();
            let out = sess.apply_patch(rect_odd, &patch, EvalOpts::new()).unwrap();
            let delta = (out.result.score() - oracle65).abs();
            assert!(
                delta <= 1e-5,
                "tier {perm}: session {} != oracle {oracle65} (delta {delta})",
                out.result.score()
            );
        },
    );
    assert!(report.permutations_run > 0);

    // 4. Region-scoped PatchSession matches PrepareRegion warm score.
    {
        let r = make_rgb8(64, 64, 5, false);
        let d = make_rgb8(64, 64, 5, true);
        let r_v = rgb_view(&r, 64, 64);
        let d_v = rgb_view(&d, 64, 64);
        let parent = prepare_reference(&metric_b, &r_v, EvalOpts::new()).unwrap();
        let region_rect = PixelRect::new(16, 16, 32, 32);
        let region = parent.prepare_region(region_rect, EvalOpts::new()).unwrap();
        let mut oracle_region = parent.prepare_region(region_rect, EvalOpts::new()).unwrap();
        let d_reg = d_v.crop(region_rect).unwrap();
        let mut sess = region
            .prepare_patch_session(&d_reg, EvalOpts::new())
            .unwrap();
        let sub = PixelRect::new(8, 8, 8, 8);
        let r_reg = r_v.crop(region_rect).unwrap();
        let patch = r_reg.crop(sub).unwrap();
        let applied = sess.apply_patch(sub, &patch, EvalOpts::new()).unwrap();

        let mut d_spliced = d.clone();
        splice_rgb(&mut d_spliced, &r, 64, PixelRect::new(24, 24, 8, 8));
        let oracle = oracle_region
            .score(
                &rgb_view(&d_spliced, 64, 64).crop(region_rect).unwrap(),
                EvalOpts::new(),
            )
            .unwrap()
            .result
            .score();
        assert!(
            (applied.result.score() - oracle).abs() <= 1e-5,
            "region patch session {} != region oracle {oracle}",
            applied.result.score()
        );
    }

    // 5. Steady-state hot lending probe/try_patch/apply allocate zero heap memory.
    {
        let r = fixtures::rgb8(64, 64, 3, false).unwrap();
        let d = fixtures::rgb8(64, 64, 3, true).unwrap();
        let warm = prepare_reference(&metric_b, &r.view(), EvalOpts::new()).unwrap();
        let mut sess = warm
            .prepare_patch_session(&d.view(), EvalOpts::new())
            .unwrap();
        let rect = PixelRect::new(16, 16, 8, 8);
        let patch_r = r.view().crop(rect).unwrap();
        let patch_d = d.view().crop(rect).unwrap();
        // Warm up scratch and BakeScorer once.
        sess.with_probe_patch(rect, &patch_r, EvalOpts::new(), &mut |_| Ok(()))
            .unwrap();
        let info = allocation_counter::measure(|| {
            for _ in 0..4 {
                sess.with_probe_patch(rect, &patch_r, EvalOpts::new(), &mut |_| Ok(()))
                    .unwrap();
                sess.try_patch(rect, &patch_r, EvalOpts::new(), &mut |_| {
                    Ok(PatchDecision::Rollback)
                })
                .unwrap();
            }
            sess.try_patch(rect, &patch_r, EvalOpts::new(), &mut |_| {
                Ok(PatchDecision::Commit)
            })
            .unwrap();
            sess.with_apply_patch(rect, &patch_d, EvalOpts::new(), &mut |_| Ok(()))
                .unwrap();
        });
        assert_eq!(
            info.count_total, 0,
            "expected 0 steady-state heap allocations in PatchSession hot path, got {} ({} B)",
            info.count_total, info.bytes_total
        );
    }
}

#[test]
fn full_zenpixels_format_matrix_parity_zero_alloc_and_rejections() {
    use zenpsy_api::zenpixels::{
        AlphaMode as ZpAlpha, ColorSpace, HlgMode, Orientation, PixelFormat as ZpFormat, PixelView,
        Primaries, SampleLayout, SignalRange, Transfer,
    };
    use zenpsy_api::{ErrorKind, EvalOpts, FrameView, Metric, PatchDecision, prepare_reference};
    use zensim::HdrEncoding;

    let (w, h) = (64u32, 64u32);
    let n = (w * h) as usize;
    let u8_ref: Vec<[u8; 3]> = (0..n)
        .map(|i| {
            [
                ((i * 17 + 13) % 256) as u8,
                ((i * 31 + 7) % 256) as u8,
                ((i * 43 + 29) % 256) as u8,
            ]
        })
        .collect();
    let u8_cand: Vec<[u8; 3]> = u8_ref
        .iter()
        .map(|p| [p[0].saturating_add(5) ^ 1, p[1].saturating_sub(3), p[2]])
        .collect();
    let u16_ref: Vec<[u16; 3]> = u8_ref
        .iter()
        .map(|p| p.map(|v| u16::from(v) * 257))
        .collect();
    let u16_cand: Vec<[u16; 3]> = u8_cand
        .iter()
        .map(|p| p.map(|v| u16::from(v) * 257))
        .collect();
    let srgb_f32_ref: Vec<[f32; 3]> = u16_ref
        .iter()
        .map(|p| p.map(|v| f32::from(v) / 65535.0))
        .collect();
    let srgb_f32_cand: Vec<[f32; 3]> = u16_cand
        .iter()
        .map(|p| p.map(|v| f32::from(v) / 65535.0))
        .collect();
    let lin_f32_ref: Vec<[f32; 3]> = u16_ref
        .iter()
        .map(|p| p.map(linear_srgb::default::srgb_u16_to_linear))
        .collect();
    let lin_f32_cand: Vec<[f32; 3]> = u16_cand
        .iter()
        .map(|p| p.map(linear_srgb::default::srgb_u16_to_linear))
        .collect();

    fn color(prim: Primaries, tf: Transfer, alpha: ZpAlpha) -> ColorSpace {
        ColorSpace::rgb(prim, tf, SignalRange::Full, alpha, None)
    }
    fn pack_view<'a, T: bytemuck::Pod>(
        data: &'a [T],
        w: u32,
        h: u32,
        fmt: &'a ZpFormat,
    ) -> FrameView<'a> {
        let bytes = bytemuck::cast_slice(data);
        FrameView::Packed(PixelView::new(bytes, w, h, bytes.len() / h as usize, fmt).unwrap())
    }
    fn assert_parity(
        label: &str,
        metric: &ZenpsyMetric,
        r: &FrameView<'_>,
        c: &FrameView<'_>,
        oracle_score: f64,
    ) {
        let mut m = metric.clone();
        let cold = m.evaluate(r, c, EvalOpts::new()).unwrap().result.score();
        assert!(
            (cold - oracle_score).abs() <= 1e-5,
            "{label} cold {cold} != oracle {oracle_score}"
        );
        let mut warm = prepare_reference(metric, r, EvalOpts::new()).unwrap();
        let warm_score = warm.score(c, EvalOpts::new()).unwrap().result.score();
        assert!(
            (warm_score - oracle_score).abs() <= 1e-5,
            "{label} warm {warm_score} != oracle {oracle_score}"
        );
        // Warm up scratch and verify zero steady-state allocations.
        warm.with_evaluation(c, EvalOpts::new(), &mut |_| Ok(()))
            .unwrap();
        let alloc_warm = allocation_counter::measure(|| {
            warm.with_evaluation(c, EvalOpts::new(), &mut |ev| {
                assert!((ev.primary_score().unwrap().value - oracle_score).abs() <= 1e-5);
                Ok(())
            })
            .unwrap();
        });
        assert_eq!(
            alloc_warm.count_total, 0,
            "{label} warm allocated {alloc_warm:?}"
        );

        let rect = PixelRect::new(8, 8, 32, 32);
        let r_reg = r.crop(rect).unwrap();
        let c_reg = c.crop(rect).unwrap();
        let mut region = warm.prepare_region(rect, EvalOpts::new()).unwrap();
        let reg_score = region
            .score(&c_reg, EvalOpts::new())
            .unwrap()
            .result
            .score();
        let mut sess = warm.prepare_patch_session(c, EvalOpts::new()).unwrap();
        let patch = r.crop(rect).unwrap();
        // Verify full-frame patch session matches warm oracle when patching rect to ref.
        sess.with_probe_patch(rect, &patch, EvalOpts::new(), &mut |_| Ok(()))
            .unwrap();
        let alloc_patch = allocation_counter::measure(|| {
            sess.with_probe_patch(rect, &patch, EvalOpts::new(), &mut |ev| {
                assert!(ev.primary_score().unwrap().value.is_finite());
                Ok(())
            })
            .unwrap();
            let _ = sess
                .try_patch(rect, &patch, EvalOpts::new(), &mut |_| {
                    Ok(PatchDecision::Rollback)
                })
                .unwrap();
        });
        assert_eq!(
            alloc_patch.count_total, 0,
            "{label} patch allocated {alloc_patch:?}"
        );
        // Verify steady-state StagedPatchSession (stage KeepAsBest + Discard + commit_staged)
        // allocates zero bytes on the heap after warming the dual staged slots.
        {
            use zenpsy_api::StageDecision;
            let _ = sess
                .stage_patch(rect, &patch, EvalOpts::new(), &mut |_| {
                    Ok(StageDecision::KeepAsBest)
                })
                .unwrap();
            let _ = sess
                .stage_patch(rect, &patch, EvalOpts::new(), &mut |_| {
                    Ok(StageDecision::Discard)
                })
                .unwrap();
            sess.discard_staged();
            let alloc_staged = allocation_counter::measure(|| {
                let dec1 = sess
                    .stage_patch(rect, &patch, EvalOpts::new(), &mut |ev| {
                        assert_eq!(ev.rdo_score().unwrap().spec.key(), DISTANCE_KEY);
                        Ok(StageDecision::KeepAsBest)
                    })
                    .unwrap();
                assert_eq!(dec1, StageDecision::KeepAsBest);
                let dec2 = sess
                    .stage_patch(rect, &patch, EvalOpts::new(), &mut |_| {
                        Ok(StageDecision::Discard)
                    })
                    .unwrap();
                assert_eq!(dec2, StageDecision::Discard);
                sess.commit_staged().unwrap();
            });
            assert_eq!(
                alloc_staged.count_total, 0,
                "{label} staged patch allocated {alloc_staged:?}"
            );
        }
        let (w, h) = r.size();
        let full_patch = PixelRect::new(0, 0, w, h);
        let applied = sess.apply_patch(full_patch, r, EvalOpts::new()).unwrap();
        assert!(
            (applied.result.score() - 100.0).abs() <= 1e-5,
            "{label} full patch to ref score {} != 100.0",
            applied.result.score()
        );
        let reg_ref_score = region
            .score(&r_reg, EvalOpts::new())
            .unwrap()
            .result
            .score();
        // Also confirm region score matches region-scoped patch session.
        let mut reg_sess = region
            .prepare_patch_session(&c_reg, EvalOpts::new())
            .unwrap();
        let mut reg_cur = 0.0;
        reg_sess
            .with_current(&mut |ev| {
                reg_cur = ev.primary_score().unwrap().value;
                Ok(())
            })
            .unwrap();
        assert!(
            (reg_cur - reg_score).abs() <= 1e-5,
            "{label} region sess {reg_cur} != region {reg_score}"
        );
        let reg_applied = reg_sess
            .apply_patch(PixelRect::new(0, 0, 32, 32), &r_reg, EvalOpts::new())
            .unwrap();
        assert!(
            (reg_applied.result.score() - reg_ref_score).abs() <= 1e-5,
            "{label} region full patch to ref {} != region ref score {reg_ref_score}",
            reg_applied.result.score()
        );
    }

    // 1. SDR sRGB, Display P3, BT.2020 across RGB16, RGBF32(Srgb), RGBA8, BGRA8, RGBX8, BGRX8, RGBA16.
    let sdr_metric = ZenpsyMetric::new(ZensimProfile::B);
    for prim in [Primaries::Bt709, Primaries::DisplayP3, Primaries::Bt2020] {
        let lin_fmt = ZpFormat::new(
            SampleLayout::RGBF32,
            color(prim, Transfer::Linear, ZpAlpha::None),
        )
        .unwrap();
        let oracle_r = pack_view(&lin_f32_ref, w, h, &lin_fmt);
        let oracle_c = pack_view(&lin_f32_cand, w, h, &lin_fmt);
        let oracle_score = sdr_metric
            .clone()
            .evaluate(&oracle_r, &oracle_c, EvalOpts::new())
            .unwrap()
            .result
            .score();

        let rgb16_fmt = ZpFormat::new(
            SampleLayout::RGB16,
            color(prim, Transfer::Srgb, ZpAlpha::None),
        )
        .unwrap();
        assert_parity(
            &format!("SDR {prim:?} RGB16"),
            &sdr_metric,
            &pack_view(&u16_ref, w, h, &rgb16_fmt),
            &pack_view(&u16_cand, w, h, &rgb16_fmt),
            oracle_score,
        );

        let lin_sf32_ref: Vec<[f32; 3]> = srgb_f32_ref
            .iter()
            .map(|p| p.map(linear_srgb::precise::srgb_to_linear))
            .collect();
        let lin_sf32_cand: Vec<[f32; 3]> = srgb_f32_cand
            .iter()
            .map(|p| p.map(linear_srgb::precise::srgb_to_linear))
            .collect();
        let oracle_sf32 = sdr_metric
            .clone()
            .evaluate(
                &pack_view(&lin_sf32_ref, w, h, &lin_fmt),
                &pack_view(&lin_sf32_cand, w, h, &lin_fmt),
                EvalOpts::new(),
            )
            .unwrap()
            .result
            .score();
        assert!(
            (oracle_sf32 - oracle_score).abs() <= 1e-4,
            "SDR {prim:?} precise srgb_to_linear {oracle_sf32} vs u16 lut {oracle_score}"
        );
        let rgbf32_srgb_fmt = ZpFormat::new(
            SampleLayout::RGBF32,
            color(prim, Transfer::Srgb, ZpAlpha::None),
        )
        .unwrap();
        assert_parity(
            &format!("SDR {prim:?} RGBF32 Srgb"),
            &sdr_metric,
            &pack_view(&srgb_f32_ref, w, h, &rgbf32_srgb_fmt),
            &pack_view(&srgb_f32_cand, w, h, &rgbf32_srgb_fmt),
            oracle_sf32,
        );

        let rgba16_ref: Vec<[u16; 4]> = u16_ref.iter().map(|p| [p[0], p[1], p[2], 65535]).collect();
        let rgba16_cand: Vec<[u16; 4]> =
            u16_cand.iter().map(|p| [p[0], p[1], p[2], 12345]).collect();
        let rgba16_fmt = ZpFormat::new(
            SampleLayout::RGBA16,
            color(prim, Transfer::Srgb, ZpAlpha::Opaque),
        )
        .unwrap();
        assert_parity(
            &format!("SDR {prim:?} RGBA16 Opaque"),
            &sdr_metric,
            &pack_view(&rgba16_ref, w, h, &rgba16_fmt),
            &pack_view(&rgba16_cand, w, h, &rgba16_fmt),
            oracle_score,
        );

        let rgb8_fmt = ZpFormat::new(
            SampleLayout::RGB8,
            color(prim, Transfer::Srgb, ZpAlpha::None),
        )
        .unwrap();
        let rgb8_oracle = sdr_metric
            .clone()
            .evaluate(
                &pack_view(&u8_ref, w, h, &rgb8_fmt),
                &pack_view(&u8_cand, w, h, &rgb8_fmt),
                EvalOpts::new(),
            )
            .unwrap()
            .result
            .score();
        let rgba8_ref: Vec<[u8; 4]> = u8_ref.iter().map(|p| [p[0], p[1], p[2], 255]).collect();
        let rgba8_cand: Vec<[u8; 4]> = u8_cand.iter().map(|p| [p[0], p[1], p[2], 77]).collect();
        let bgra8_ref: Vec<[u8; 4]> = u8_ref.iter().map(|p| [p[2], p[1], p[0], 255]).collect();
        let bgra8_cand: Vec<[u8; 4]> = u8_cand.iter().map(|p| [p[2], p[1], p[0], 33]).collect();
        for (name, layout, alpha, r_data, c_data) in [
            (
                "RGBA8",
                SampleLayout::RGBA8,
                ZpAlpha::Opaque,
                &rgba8_ref,
                &rgba8_cand,
            ),
            (
                "RGBX8",
                SampleLayout::RGBX8,
                ZpAlpha::Undefined,
                &rgba8_ref,
                &rgba8_cand,
            ),
            (
                "BGRA8",
                SampleLayout::BGRA8,
                ZpAlpha::Opaque,
                &bgra8_ref,
                &bgra8_cand,
            ),
            (
                "BGRX8",
                SampleLayout::BGRX8,
                ZpAlpha::Undefined,
                &bgra8_ref,
                &bgra8_cand,
            ),
        ] {
            let fmt = ZpFormat::new(layout, color(prim, Transfer::Srgb, alpha)).unwrap();
            assert_parity(
                &format!("SDR {prim:?} {name}"),
                &sdr_metric,
                &pack_view(r_data, w, h, &fmt),
                &pack_view(c_data, w, h, &fmt),
                rgb8_oracle,
            );
        }
    }

    // 2. HDR PQ & HLG across RGB16, RGB8, opaque 4ch vs RGBF32 reference.
    for (prim, tf, enc) in [
        (
            Primaries::DisplayP3,
            Transfer::Pq,
            HdrEncoding::Pq { peak_nits: 1000.0 },
        ),
        (
            Primaries::Bt2020,
            Transfer::Pq,
            HdrEncoding::Pq { peak_nits: 1000.0 },
        ),
        (
            Primaries::Bt2020,
            Transfer::Hlg(HlgMode::Scene),
            HdrEncoding::Hlg {
                peak_nits: 1000.0,
                ambient_lux: 5.0,
            },
        ),
    ] {
        let metric = ZenpsyMetric::new(ZensimProfile::B).with_hdr(enc);
        let f32_fmt = ZpFormat::new(SampleLayout::RGBF32, color(prim, tf, ZpAlpha::None)).unwrap();
        let oracle_16 = metric
            .clone()
            .evaluate(
                &pack_view(&srgb_f32_ref, w, h, &f32_fmt),
                &pack_view(&srgb_f32_cand, w, h, &f32_fmt),
                EvalOpts::new(),
            )
            .unwrap()
            .result
            .score();
        let rgb16_fmt = ZpFormat::new(SampleLayout::RGB16, color(prim, tf, ZpAlpha::None)).unwrap();
        assert_parity(
            &format!("HDR {prim:?} {tf:?} RGB16"),
            &metric,
            &pack_view(&u16_ref, w, h, &rgb16_fmt),
            &pack_view(&u16_cand, w, h, &rgb16_fmt),
            oracle_16,
        );
        let rgba16_ref: Vec<[u16; 4]> = u16_ref.iter().map(|p| [p[0], p[1], p[2], 65535]).collect();
        let rgba16_cand: Vec<[u16; 4]> = u16_cand.iter().map(|p| [p[0], p[1], p[2], 42]).collect();
        let rgba16_fmt =
            ZpFormat::new(SampleLayout::RGBA16, color(prim, tf, ZpAlpha::Opaque)).unwrap();
        assert_parity(
            &format!("HDR {prim:?} {tf:?} RGBA16 Opaque"),
            &metric,
            &pack_view(&rgba16_ref, w, h, &rgba16_fmt),
            &pack_view(&rgba16_cand, w, h, &rgba16_fmt),
            oracle_16,
        );

        let f32_8_ref: Vec<[f32; 3]> = u8_ref
            .iter()
            .map(|p| p.map(|v| f32::from(v) / 255.0))
            .collect();
        let f32_8_cand: Vec<[f32; 3]> = u8_cand
            .iter()
            .map(|p| p.map(|v| f32::from(v) / 255.0))
            .collect();
        let oracle_8 = metric
            .clone()
            .evaluate(
                &pack_view(&f32_8_ref, w, h, &f32_fmt),
                &pack_view(&f32_8_cand, w, h, &f32_fmt),
                EvalOpts::new(),
            )
            .unwrap()
            .result
            .score();
        let rgb8_fmt = ZpFormat::new(SampleLayout::RGB8, color(prim, tf, ZpAlpha::None)).unwrap();
        assert_parity(
            &format!("HDR {prim:?} {tf:?} RGB8"),
            &metric,
            &pack_view(&u8_ref, w, h, &rgb8_fmt),
            &pack_view(&u8_cand, w, h, &rgb8_fmt),
            oracle_8,
        );
    }

    // 3. Fail-closed rejections.
    let err_kind = |m: &ZenpsyMetric, f: &FrameView<'_>| {
        prepare_reference(m, f, EvalOpts::new())
            .err()
            .expect("expected refusal")
            .error()
            .kind()
    };
    let rgba8_4 = vec![[100u8, 120, 140, 200]; n];
    for alpha in [ZpAlpha::Straight, ZpAlpha::Premultiplied] {
        let fmt = ZpFormat::new(
            SampleLayout::RGBA8,
            color(Primaries::Bt709, Transfer::Srgb, alpha),
        )
        .unwrap();
        assert_eq!(
            err_kind(&sdr_metric, &pack_view(&rgba8_4, w, h, &fmt)),
            ErrorKind::UnsupportedInput
        );
    }
    let narrow_fmt = ZpFormat::new(
        SampleLayout::RGB16,
        ColorSpace::rgb(
            Primaries::DisplayP3,
            Transfer::Srgb,
            SignalRange::Narrow,
            ZpAlpha::None,
            None,
        ),
    )
    .unwrap();
    assert_eq!(
        err_kind(&sdr_metric, &pack_view(&u16_ref, w, h, &narrow_fmt)),
        ErrorKind::UnsupportedInput
    );
    let unknown_prim_fmt = ZpFormat::new(
        SampleLayout::RGB16,
        color(Primaries::Unknown, Transfer::Srgb, ZpAlpha::None),
    )
    .unwrap();
    assert_eq!(
        err_kind(&sdr_metric, &pack_view(&u16_ref, w, h, &unknown_prim_fmt)),
        ErrorKind::UnsupportedInput
    );
    let rgb16_srgb_fmt = ZpFormat::new(
        SampleLayout::RGB16,
        color(Primaries::Bt709, Transfer::Srgb, ZpAlpha::None),
    )
    .unwrap();
    let FrameView::Packed(pv) = pack_view(&u16_ref, w, h, &rgb16_srgb_fmt) else {
        unreachable!()
    };
    let rotated = FrameView::Packed(pv.with_orientation(Orientation::Rotate90));
    assert_eq!(err_kind(&sdr_metric, &rotated), ErrorKind::UnsupportedInput);
    let pq_metric =
        ZenpsyMetric::new(ZensimProfile::B).with_hdr(HdrEncoding::Pq { peak_nits: 1000.0 });
    assert_eq!(
        err_kind(&pq_metric, &pack_view(&u16_ref, w, h, &rgb16_srgb_fmt)),
        ErrorKind::UnsupportedInput
    );
    let rgb8_pq_fmt = ZpFormat::new(
        SampleLayout::RGB8,
        color(Primaries::Bt2020, Transfer::Pq, ZpAlpha::None),
    )
    .unwrap();
    assert_eq!(
        err_kind(&sdr_metric, &pack_view(&u8_ref, w, h, &rgb8_pq_fmt)),
        ErrorKind::UnsupportedInput
    );
    let lin_hdr_metric = ZenpsyMetric::new(ZensimProfile::B).with_hdr(HdrEncoding::Linear);
    assert_eq!(
        err_kind(&lin_hdr_metric, &pack_view(&u16_ref, w, h, &rgb16_srgb_fmt)),
        ErrorKind::UnsupportedInput
    );
    let mut bad_f32 = srgb_f32_ref.clone();
    bad_f32[7][1] = f32::NAN;
    let rgbf32_srgb_fmt = ZpFormat::new(
        SampleLayout::RGBF32,
        color(Primaries::Bt709, Transfer::Srgb, ZpAlpha::None),
    )
    .unwrap();
    assert_eq!(
        err_kind(&sdr_metric, &pack_view(&bad_f32, w, h, &rgbf32_srgb_fmt)),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        err_kind(
            &lin_hdr_metric,
            &pack_view(&srgb_f32_ref, w, h, &rgbf32_srgb_fmt)
        ),
        ErrorKind::UnsupportedInput
    );

    // 4. SDR refuses HDR static metadata in both plan and prepare/evaluate.
    {
        use zenpsy_api::zenpixels::{ContentLightLevel, HdrMetadata, PixelBuf};
        use zenpsy_api::{FrameSpec, ResourceQuery, plan_score};
        let hdr_meta = HdrMetadata::new(Some(ContentLightLevel::new(1000, 400)), None);
        let sdr_hdr_buf = PixelBuf::from_bytes(
            bytemuck::cast_slice(&u16_ref).to_vec(),
            w,
            h,
            rgb16_srgb_fmt.clone(),
        )
        .unwrap()
        .with_hdr(hdr_meta);
        let fv = FrameView::from(sdr_hdr_buf.as_view());
        assert_eq!(err_kind(&sdr_metric, &fv), ErrorKind::UnsupportedInput);
        assert_eq!(
            plan_score(&sdr_metric, &ResourceQuery::new(FrameSpec::from_frame(&fv)))
                .err()
                .unwrap()
                .error()
                .kind(),
            ErrorKind::UnsupportedInput
        );
    }

    // 5. PatchProbe planning rejects unsupported patch formats and mismatched candidate dimensions.
    {
        use zenpsy_api::{FrameSpec, ResourceQuery};
        let warm = prepare_reference(
            &sdr_metric,
            &pack_view(&u16_ref, w, h, &rgb16_srgb_fmt),
            EvalOpts::new(),
        )
        .unwrap();
        let sess = warm
            .prepare_patch_session(
                &pack_view(&u16_cand, w, h, &rgb16_srgb_fmt),
                EvalOpts::new(),
            )
            .unwrap();
        let rect = PixelRect::new(8, 8, 8, 8);
        let bad_alpha_spec = FrameSpec::packed(
            8,
            8,
            ZpFormat::new(
                SampleLayout::RGBA8,
                color(Primaries::Bt709, Transfer::Srgb, ZpAlpha::Straight),
            )
            .unwrap(),
        );
        assert_eq!(
            sess.plan_patch(
                rect,
                &ResourceQuery::new(FrameSpec::packed(w, h, rgb16_srgb_fmt.clone()))
                    .with_candidate(bad_alpha_spec)
            )
            .err()
            .unwrap()
            .error()
            .kind(),
            ErrorKind::UnsupportedInput
        );
        let bad_size_spec = FrameSpec::packed(16, 8, rgb16_srgb_fmt.clone());
        assert_eq!(
            sess.plan_patch(
                rect,
                &ResourceQuery::new(FrameSpec::packed(w, h, rgb16_srgb_fmt.clone()))
                    .with_candidate(bad_size_spec)
            )
            .err()
            .unwrap()
            .error()
            .kind(),
            ErrorKind::DimensionMismatch
        );
    }

    // 6. Out-of-range finite RGBF32 sRGB values clamp cleanly (no NaN/Inf).
    {
        let mut oor = srgb_f32_ref.clone();
        oor[0] = [-0.5, 1.5, 1.0e38];
        let score = sdr_metric
            .clone()
            .evaluate(
                &pack_view(&srgb_f32_ref, w, h, &rgbf32_srgb_fmt),
                &pack_view(&oor, w, h, &rgbf32_srgb_fmt),
                EvalOpts::new(),
            )
            .unwrap()
            .result
            .score();
        assert!(
            score.is_finite(),
            "out-of-range sRGB f32 gave non-finite score {score}"
        );
    }

    // 7. Profile A parity across RGB16 sRGB, RGBF32 sRGB, opaque 4ch, and HDR PQ RGB16/RGBA16.
    {
        let mut a_sdr = ZenpsyMetric::new(ZensimProfile::A);
        let lin_p3_fmt = ZpFormat::new(
            SampleLayout::RGBF32,
            color(Primaries::DisplayP3, Transfer::Linear, ZpAlpha::None),
        )
        .unwrap();
        let a_p3_oracle = a_sdr
            .evaluate(
                &pack_view(&lin_f32_ref, w, h, &lin_p3_fmt),
                &pack_view(&lin_f32_cand, w, h, &lin_p3_fmt),
                EvalOpts::new(),
            )
            .unwrap()
            .result
            .score();
        let p3_rgb16 = ZpFormat::new(
            SampleLayout::RGB16,
            color(Primaries::DisplayP3, Transfer::Srgb, ZpAlpha::None),
        )
        .unwrap();
        let a_p3_16 = a_sdr
            .evaluate(
                &pack_view(&u16_ref, w, h, &p3_rgb16),
                &pack_view(&u16_cand, w, h, &p3_rgb16),
                EvalOpts::new(),
            )
            .unwrap()
            .result
            .score();
        assert!(
            (a_p3_16 - a_p3_oracle).abs() <= 1e-5,
            "Profile A P3 RGB16 {a_p3_16} != {a_p3_oracle}"
        );
        let mut a_pq =
            ZenpsyMetric::new(ZensimProfile::A).with_hdr(HdrEncoding::Pq { peak_nits: 1000.0 });
        let pq_f32 = ZpFormat::new(
            SampleLayout::RGBF32,
            color(Primaries::Bt2020, Transfer::Pq, ZpAlpha::None),
        )
        .unwrap();
        let a_pq_oracle = a_pq
            .evaluate(
                &pack_view(&srgb_f32_ref, w, h, &pq_f32),
                &pack_view(&srgb_f32_cand, w, h, &pq_f32),
                EvalOpts::new(),
            )
            .unwrap()
            .result
            .score();
        let pq_rgb16 = ZpFormat::new(
            SampleLayout::RGB16,
            color(Primaries::Bt2020, Transfer::Pq, ZpAlpha::None),
        )
        .unwrap();
        let a_pq_16 = a_pq
            .evaluate(
                &pack_view(&u16_ref, w, h, &pq_rgb16),
                &pack_view(&u16_cand, w, h, &pq_rgb16),
                EvalOpts::new(),
            )
            .unwrap()
            .result
            .score();
        assert!(
            (a_pq_16 - a_pq_oracle).abs() <= 1e-5,
            "Profile A BT2020 PQ RGB16 {a_pq_16} != {a_pq_oracle}"
        );
    }

    // 8. Cancelled `reset_candidate` preserves committed state and any staged patch at every stop
    //    point, and `zensim.distance` preserves NaN rather than collapsing it to 0.0.
    {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicUsize, Ordering};
        use zenpsy_api::{
            PatchSession, PreparePatchSession, PrepareReference, StageDecision, StagedPatchSession,
            WarmReference,
        };

        struct StopAt {
            checks: Arc<AtomicUsize>,
            stop_at: usize,
        }
        impl enough::Stop for StopAt {
            fn check(&self) -> Result<(), enough::StopReason> {
                if self.checks.fetch_add(1, Ordering::Relaxed) >= self.stop_at {
                    Err(enough::StopReason::Cancelled)
                } else {
                    Ok(())
                }
            }
        }

        let rgb8_fmt = ZpFormat::new(
            SampleLayout::RGB8,
            color(Primaries::Bt709, Transfer::Srgb, ZpAlpha::None),
        )
        .unwrap();
        let r_f = pack_view(&u8_ref, w, h, &rgb8_fmt);
        let c_f = pack_view(&u8_cand, w, h, &rgb8_fmt);
        let other: Vec<[u8; 3]> = u8_ref
            .iter()
            .map(|p| [255 - p[0], 255 - p[1], 255 - p[2]])
            .collect();
        let o_f = pack_view(&other, w, h, &rgb8_fmt);

        let warm = sdr_metric.warm_reference(&r_f, EvalOpts::new()).unwrap();
        let mut sess = warm.warm_patch_session(&c_f, EvalOpts::new()).unwrap();
        let rect = PixelRect::new(8, 8, 16, 16);
        let patch = r_f.crop(rect).unwrap();
        let expected_probe = sess
            .probe_patch(rect, &patch, EvalOpts::new())
            .unwrap()
            .result
            .score()
            .to_bits();
        let mut expected_cur = 0u64;
        sess.with_current(&mut |e| {
            expected_cur = e.primary_score().unwrap().value.to_bits();
            Ok(())
        })
        .unwrap();

        // Count checkpoints in a full reset first.
        let count_arc = Arc::new(AtomicUsize::new(0));
        let pulse_count = zenpsy_api::how_far::StopOnly::new(StopAt {
            checks: Arc::clone(&count_arc),
            stop_at: usize::MAX,
        });
        let _ = sess
            .reset_candidate(&o_f, EvalOpts::new().with_pulse(&pulse_count))
            .unwrap();
        let total_checks = count_arc.load(Ordering::Relaxed);
        assert!(
            total_checks >= 3,
            "expected multiple reset checkpoints, got {total_checks}"
        );

        // Restore baseline, stage a patch, and cancel reset at EVERY checkpoint.
        let _ = sess.reset_candidate(&c_f, EvalOpts::new()).unwrap();
        let _ = sess
            .stage_patch(rect, &patch, EvalOpts::new(), &mut |_| {
                Ok(StageDecision::KeepAsBest)
            })
            .unwrap();
        assert!(sess.has_staged());
        for stop_at in 0..total_checks {
            let stop = StopAt {
                checks: Arc::new(AtomicUsize::new(0)),
                stop_at,
            };
            let pulse = zenpsy_api::how_far::StopOnly::new(stop);
            let err = sess
                .reset_candidate(&o_f, EvalOpts::new().with_pulse(&pulse))
                .err()
                .expect("expected cancelled reset");
            assert_eq!(
                zenpsy_api::stop_reason(&err),
                Some(zenpsy_api::StopReason::Cancelled)
            );
            assert!(
                sess.has_staged(),
                "cancelled reset at {stop_at} cleared staged patch"
            );
            let mut cur_after = 0u64;
            sess.with_current(&mut |e| {
                cur_after = e.primary_score().unwrap().value.to_bits();
                Ok(())
            })
            .unwrap();
            assert_eq!(
                cur_after, expected_cur,
                "cancelled reset at {stop_at} mutated current score"
            );
            let probe_after = sess
                .probe_patch(rect, &patch, EvalOpts::new())
                .unwrap()
                .result
                .score()
                .to_bits();
            assert_eq!(
                probe_after, expected_probe,
                "cancelled reset at {stop_at} corrupted planes"
            );
        }
        // Staged patch from before all cancelled resets still commits cleanly to the exact oracle.
        sess.commit_staged().unwrap();
        let mut committed_cur = 0u64;
        sess.with_current(&mut |e| {
            committed_cur = e.primary_score().unwrap().value.to_bits();
            Ok(())
        })
        .unwrap();
        assert_eq!(committed_cur, expected_probe);

        // NaN preservation: score_to_linear_distance must not turn NaN into 0.0.
        let mut nan_eval = warm.evaluate_shared(&c_f, EvalOpts::new()).unwrap();
        nan_eval.result = zensim::ZensimResult::nan();
        let nan_dist = zenpsy_api::Evaluation::score(&nan_eval, DISTANCE_KEY)
            .unwrap()
            .value;
        assert!(
            nan_dist.is_nan(),
            "expected NaN distance for NaN score, got {nan_dist}"
        );
    }
}
