#![cfg(feature = "zenpsy")]
use zenpsy_api::zenpixels::PixelRect;
use zenpsy_testkit::{
    MetricProfile, assert_conformance, check_metric, check_prepared, check_regions, pulse,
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
    assert_conformance(check_regions(&metric, &p.with_min_size((8, 8))));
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
