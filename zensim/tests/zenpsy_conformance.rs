#![cfg(feature = "zenpsy")]
use zenpsy_api::zenpixels::PixelRect;
use zenpsy_testkit::{
    MetricProfile, assert_conformance, check_erased_resource_plan, check_metric, check_prepared,
    check_prepared_resource_plan, check_region_resource_plan, check_regions, check_resource_plan,
    pulse,
};
use zensim::{
    ZensimProfile,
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

    let metric_a = ZenpsyMetric::new(ZensimProfile::A);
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
    assert_eq!(pb_map.output().host().estimate_bytes(), Some(256 * 192 * 4));
    assert_eq!(pb_lend.output().host().estimate_bytes(), Some(0));

    // HDR metric refuses SDR RGB8 pre-allocation.
    let hdr = ZenpsyMetric::new(ZensimProfile::B).with_hdr(zensim::HdrEncoding::Linear);
    assert_eq!(
        plan_prepare(&hdr, &ResourceQuery::new(spec))
            .err()
            .unwrap()
            .error()
            .kind(),
        ErrorKind::UnsupportedInput
    );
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
