#![cfg(feature = "zenpsy")]
use zenpsy_api::zenpixels::PixelRect;
use zenpsy_testkit::{
    MetricProfile, assert_conformance, check_erased_resource_plan, check_map_semantics,
    check_metric, check_prepared, check_prepared_resource_plan, check_region_resource_plan,
    check_regions, check_resource_plan, pulse,
};
use zensim::{
    Zensim, ZensimProfile,
    zenpsy::{MAP_KEY, SCORE_KEY, ZenpsyMetric},
};
fn profile() -> MetricProfile {
    MetricProfile::new()
        .with_min_size((1, 1))
        .with_inputs(true, true, true)
        .with_primary_map(Some(MAP_KEY))
        .with_scalar_keys(&[SCORE_KEY])
        .with_max_threads(Some(true))
        .with_regions(vec![PixelRect::new(56, 56, 8, 8)])
}
#[test]
fn b_metric_prepared_regions_contract() {
    let mut metric = ZenpsyMetric::new(ZensimProfile::B);
    let p = profile();
    assert_conformance(check_metric(&mut metric, &p));
    assert_conformance(check_map_semantics(&mut metric, &p));
    assert_conformance(check_prepared(&mut metric, &p));
    // The full-frame B minimum is one pixel; parent-cache regions require 8x8.
    assert_conformance(check_regions(&metric, &p.clone().with_min_size((8, 8))));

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
    assert_conformance(check_map_semantics(&mut metric_a, &p));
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
        assert_eq!(scores.len(), 1);
        assert_eq!(scores[0].key(), SCORE_KEY);
        assert_eq!(scores[0].direction(), Direction::Higher);
        assert_eq!(scores[0].perfect(), Some(100.0));
        assert_eq!(scores[0].scale(), ScoreScale::Psychophysical);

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
