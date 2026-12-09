use zensim::{
    AlphaMode, ColorPrimaries, DiffmapOptions, HdrEncoding, PixelFormat, StridedBytes,
    StridedPlanar, Zensim, ZensimError, ZensimProfile, ZensimScratch,
};

fn image(w: usize, h: usize, scale: f32, distorted: bool) -> Vec<[f32; 4]> {
    (0..w * h)
        .map(|i| {
            let px = core::array::from_fn::<_, 3, _>(|c| {
                let v = ((i * 173 + c * 97 + i / w * 31) % 997) as f32 / 997.0;
                scale
                    * if distorted {
                        (v * 31.0).round() / 31.0
                    } else {
                        v
                    }
            });
            [px[0], px[1], px[2], 1.0]
        })
        .collect()
}
fn packed(p: &[[f32; 4]], w: usize, h: usize, prim: ColorPrimaries) -> StridedBytes<'_> {
    StridedBytes::try_with_alpha_mode(
        bytemuck::cast_slice(p),
        w,
        h,
        w * 16,
        PixelFormat::LinearF32Rgba,
        AlphaMode::Opaque,
    )
    .unwrap()
    .with_color_primaries(prim)
}
fn planes(p: &[[f32; 4]], w: usize, h: usize, strides: [usize; 3]) -> [Vec<f32>; 3] {
    core::array::from_fn(|c| {
        let mut v = vec![f32::NAN; (h - 1) * strides[c] + w];
        for y in 0..h {
            for x in 0..w {
                v[y * strides[c] + x] = p[y * w + x][c];
            }
        }
        v
    })
}
fn equal(a: &zensim::ZensimResult, b: &zensim::ZensimResult, label: &str) {
    assert_eq!(
        a.score().to_bits(),
        b.score().to_bits(),
        "score {label}: {} vs {}",
        a.score(),
        b.score()
    );
    assert_eq!(a.features().len(), b.features().len(), "length {label}");
    for (i, (a, b)) in a.features().iter().zip(b.features()).enumerate() {
        assert_eq!(a.to_bits(), b.to_bits(), "{label}: feature {i}");
    }
}
#[test]
fn b_independent_strides_sdr_hdr_match_packed_zero_ulp() {
    let _lock = archmage::testing::lock_token_testing();
    for (w, h) in [(8, 8), (17, 13), (64, 64), (65, 63), (257, 193)] {
        for prim in [
            ColorPrimaries::Srgb,
            ColorPrimaries::DisplayP3,
            ColorPrimaries::Bt2020,
        ] {
            for enc in [
                None,
                Some(HdrEncoding::Linear),
                Some(HdrEncoding::Pq { peak_nits: 1000.0 }),
                Some(HdrEncoding::Hlg {
                    peak_nits: 1000.0,
                    ambient_lux: 5.0,
                }),
            ] {
                let scale = if enc == Some(HdrEncoding::Linear) {
                    1200.0
                } else {
                    1.0
                };
                let a = image(w, h, scale, false);
                let b = image(w, h, scale, true);
                let strides = [w + 1, w + 7, w + 13];
                let pa = planes(&a, w, h, strides);
                let pb = planes(&b, w, h, strides);
                let mut sa =
                    StridedPlanar::new(pa.each_ref().map(Vec::as_slice), w, h, strides, prim)
                        .unwrap();
                let mut sb =
                    StridedPlanar::new(pb.each_ref().map(Vec::as_slice), w, h, strides, prim)
                        .unwrap();
                if let Some(e) = enc {
                    sa = sa.with_hdr(e).unwrap();
                    sb = sb.with_hdr(e).unwrap();
                }
                let z = Zensim::new(ZensimProfile::B).with_parallel(false);
                let baseline = if let Some(e) = enc {
                    z.compute_hdr(&packed(&a, w, h, prim), &packed(&b, w, h, prim), e)
                        .unwrap()
                } else {
                    z.compute(&packed(&a, w, h, prim), &packed(&b, w, h, prim))
                        .unwrap()
                };
                let cold = z.compute(&sa, &sb).unwrap();
                equal(&baseline, &cold, "cold planar");
                let pre = z.precompute_reference(&sa).unwrap();
                let warm = z
                    .compute_with_ref_into(&pre, &sb, &mut ZensimScratch::new())
                    .unwrap();
                equal(&baseline, &warm, "warm planar");
                let map = z
                    .compute_with_ref_and_diffmap(&pre, &sb, DiffmapOptions::default())
                    .unwrap();
                equal(&baseline, map.result(), "planar map");
                assert_eq!(map.diffmap().len(), w * h);
                if enc.is_none() {
                    let packed_pre = z.precompute_reference(&packed(&a, w, h, prim)).unwrap();
                    let packed_map = z
                        .compute_with_ref_and_diffmap(
                            &packed_pre,
                            &packed(&b, w, h, prim),
                            DiffmapOptions::default(),
                        )
                        .unwrap();
                    assert_eq!(map.diffmap(), packed_map.diffmap());
                }
            }
        }
    }
}
#[test]
fn strided_planar_checks_extents_and_hdr_parameters() {
    let data = [0.0; 128];
    assert_eq!(
        StridedPlanar::new([&data; 3], 8, 8, [7, 8, 8], ColorPrimaries::Srgb).unwrap_err(),
        ZensimError::InvalidStride
    );
    assert_eq!(
        StridedPlanar::new([&data[..63]; 3], 8, 8, [8; 3], ColorPrimaries::Srgb).unwrap_err(),
        ZensimError::InvalidDataLength
    );
    assert_eq!(
        StridedPlanar::new([&data; 3], 8, 8, [usize::MAX; 3], ColorPrimaries::Srgb).unwrap_err(),
        ZensimError::ImageTooLarge
    );
    assert!(
        StridedPlanar::new([&data; 3], 8, 8, [8; 3], ColorPrimaries::Srgb)
            .unwrap()
            .with_hdr(HdrEncoding::Pq {
                peak_nits: f32::NAN
            })
            .is_err()
    );
}
#[test]
fn a_planar_sdr_and_hdr_warm_scores_match_packed() {
    let _lock = archmage::testing::lock_token_testing();
    for (w, h) in [(64, 64), (65, 63)] {
        for prim in [
            ColorPrimaries::Srgb,
            ColorPrimaries::DisplayP3,
            ColorPrimaries::Bt2020,
        ] {
            for enc in [
                None,
                Some(HdrEncoding::Linear),
                Some(HdrEncoding::Pq { peak_nits: 1000.0 }),
                Some(HdrEncoding::Hlg {
                    peak_nits: 1000.0,
                    ambient_lux: 5.0,
                }),
            ] {
                let scale = if enc == Some(HdrEncoding::Linear) {
                    1000.0
                } else {
                    1.0
                };
                let a = image(w, h, scale, false);
                let b = image(w, h, scale, true);
                let strides = [w + 1, w + 5, w + 9];
                let pa = planes(&a, w, h, strides);
                let pb = planes(&b, w, h, strides);
                let mut sa =
                    StridedPlanar::new(pa.each_ref().map(Vec::as_slice), w, h, strides, prim)
                        .unwrap();
                let mut sb =
                    StridedPlanar::new(pb.each_ref().map(Vec::as_slice), w, h, strides, prim)
                        .unwrap();
                if let Some(e) = enc {
                    sa = sa.with_hdr(e).unwrap();
                    sb = sb.with_hdr(e).unwrap();
                }
                let z = Zensim::new(ZensimProfile::A).with_parallel(false);
                let baseline = if let Some(e) = enc {
                    z.compute_hdr(&packed(&a, w, h, prim), &packed(&b, w, h, prim), e)
                        .unwrap()
                } else {
                    z.compute(&packed(&a, w, h, prim), &packed(&b, w, h, prim))
                        .unwrap()
                };
                let cold = z.compute(&sa, &sb).unwrap();
                equal(&baseline, &cold, "A cold planar");
                let pre = z.precompute_reference(&sa).unwrap();
                let warm = z
                    .compute_with_ref_into(&pre, &sb, &mut ZensimScratch::new())
                    .unwrap();
                assert_eq!(
                    baseline.score().to_bits(),
                    warm.score().to_bits(),
                    "A warm {w} {prim:?} {enc:?}"
                );
            }
        }
    }
}

#[test]
fn declared_hdr_reference_rejects_sdr_and_other_display_models() {
    for profile in [ZensimProfile::A, ZensimProfile::B] {
        let p = image(64, 64, 1.0, false);
        let planes = planes(&p, 64, 64, [64; 3]);
        let sdr = StridedPlanar::new(
            planes.each_ref().map(Vec::as_slice),
            64,
            64,
            [64; 3],
            ColorPrimaries::Srgb,
        )
        .unwrap();
        let hdr = sdr.with_hdr(HdrEncoding::Pq { peak_nits: 1000.0 }).unwrap();
        let other = sdr
            .with_hdr(HdrEncoding::Pq { peak_nits: 10000.0 })
            .unwrap();
        let z = Zensim::new(profile).with_parallel(false);
        let reference = z.precompute_reference(&hdr).unwrap();
        for candidate in [sdr, other] {
            assert_eq!(
                z.compute_with_ref_into(&reference, &candidate, &mut ZensimScratch::new())
                    .unwrap_err(),
                ZensimError::UnsupportedPixelFormat
            );
            assert!(z.compute_with_ref(&reference, &candidate).is_err());
            assert!(
                z.compute_with_ref_and_diffmap(&reference, &candidate, DiffmapOptions::default())
                    .is_err()
            );
        }
        let reference = z.precompute_reference(&sdr).unwrap();
        assert!(
            z.compute_with_ref_into(&reference, &hdr, &mut ZensimScratch::new())
                .is_err()
        );
    }
}
#[test]
fn planar_ingress_matches_packed_with_each_available_simd_tier() {
    use archmage::testing::{CompileTimePolicy, for_each_token_permutation, lock_token_testing};
    let _lock = lock_token_testing();
    let (w, h) = (65, 63);
    let a = image(w, h, 1.0, false);
    let b = image(w, h, 1.0, true);
    let strides = [w + 1, w + 7, w + 13];
    let pa = planes(&a, w, h, strides);
    let pb = planes(&b, w, h, strides);
    let mut ran = 0;
    let report = for_each_token_permutation(CompileTimePolicy::Warn, |_tier| {
        ran += 1;
        for prim in [
            ColorPrimaries::Srgb,
            ColorPrimaries::DisplayP3,
            ColorPrimaries::Bt2020,
        ] {
            for enc in [
                None,
                Some(HdrEncoding::Linear),
                Some(HdrEncoding::Pq { peak_nits: 1000.0 }),
                Some(HdrEncoding::Hlg {
                    peak_nits: 1000.0,
                    ambient_lux: 5.0,
                }),
            ] {
                let mut sa =
                    StridedPlanar::new(pa.each_ref().map(Vec::as_slice), w, h, strides, prim)
                        .unwrap();
                let mut sb =
                    StridedPlanar::new(pb.each_ref().map(Vec::as_slice), w, h, strides, prim)
                        .unwrap();
                if let Some(e) = enc {
                    sa = sa.with_hdr(e).unwrap();
                    sb = sb.with_hdr(e).unwrap();
                }
                let z = Zensim::new(ZensimProfile::B).with_parallel(false);
                let expected = if let Some(e) = enc {
                    z.compute_hdr(&packed(&a, w, h, prim), &packed(&b, w, h, prim), e)
                        .unwrap()
                } else {
                    z.compute(&packed(&a, w, h, prim), &packed(&b, w, h, prim))
                        .unwrap()
                };
                let cache = z.precompute_reference(&sa).unwrap();
                equal(
                    &expected,
                    &z.compute_with_ref_into(&cache, &sb, &mut ZensimScratch::new())
                        .unwrap(),
                    "tier planar",
                );
            }
        }
    });
    assert!(ran > 0, "no tier ran: {report:?}");
}

#[test]
fn mixed_packed_planar_identity_keeps_native_identity_shortcut() {
    for profile in [ZensimProfile::A, ZensimProfile::B] {
        for prim in [
            ColorPrimaries::Srgb,
            ColorPrimaries::DisplayP3,
            ColorPrimaries::Bt2020,
        ] {
            for enc in [
                None,
                Some(HdrEncoding::Linear),
                Some(HdrEncoding::Pq { peak_nits: 1000.0 }),
                Some(HdrEncoding::Hlg {
                    peak_nits: 1000.0,
                    ambient_lux: 5.0,
                }),
            ] {
                let (w, h) = (65, 63);
                let a = image(w, h, 1.0, false);
                let p = planes(&a, w, h, [w + 1, w + 3, w + 7]);
                let planar = StridedPlanar::new(
                    p.each_ref().map(Vec::as_slice),
                    w,
                    h,
                    [w + 1, w + 3, w + 7],
                    prim,
                )
                .unwrap();
                let packed = packed(&a, w, h, prim);
                let z = Zensim::new(profile).with_parallel(false);
                let (a, b) = if let Some(e) = enc {
                    (
                        z.compute_hdr(&packed, &planar, e).unwrap(),
                        z.compute_hdr(&planar, &packed, e).unwrap(),
                    )
                } else {
                    (
                        z.compute(&packed, &planar).unwrap(),
                        z.compute(&planar, &packed).unwrap(),
                    )
                };
                assert_eq!(a.score(), 100.0, "{profile:?} {prim:?} {enc:?}");
                assert_eq!(b.score(), 100.0);
            }
        }
    }
}

#[cfg(feature = "zenpsy")]
#[test]
fn parent_edge_and_minimum_regions_score_and_map_in_every_simd_tier() {
    use archmage::testing::{CompileTimePolicy, for_each_token_permutation, lock_token_testing};
    use zenpsy_api::zenpixels as zp;
    use zenpsy_api::{
        EvalOpts, Evaluation, FrameView, PrepareReference, PrepareRegion, WarmReference,
    };
    let _lock = lock_token_testing();
    let mut ran = 0;
    let report = for_each_token_permutation(CompileTimePolicy::Warn, |tier| {
        ran += 1;
        for (pw, ph, rects) in [
            (
                128,
                96,
                vec![
                    (120, 0, 8, 8),
                    (120, 88, 8, 8),
                    (0, 88, 128, 8),
                    (120, 0, 8, 96),
                ],
            ),
            (129, 97, vec![(120, 88, 9, 9), (8, 8, 121, 89)]),
            (8, 8, vec![(0, 0, 8, 8)]),
        ] {
            let reference: Vec<[u8; 3]> = (0..pw * ph)
                .map(|i| {
                    [
                        (i * 17 % 251) as u8,
                        (i * 31 % 253) as u8,
                        (i * 47 % 255) as u8,
                    ]
                })
                .collect();
            let z = Zensim::new(ZensimProfile::B).with_parallel(false);
            let pre = z
                .precompute_reference(&zensim::RgbSlice::new(&reference, pw, ph))
                .unwrap();
            let frame = FrameView::Packed(
                zp::PixelView::new(
                    bytemuck::cast_slice(&reference),
                    pw as u32,
                    ph as u32,
                    pw * 3,
                    &zp::formats::RGB8_SRGB,
                )
                .unwrap(),
            );
            let prepared = z.warm_reference(&frame, EvalOpts::new()).unwrap();
            for (x, y, w, h) in rects {
                let candidate: Vec<[u8; 3]> = (0..w * h)
                    .map(|i| {
                        [
                            (i * 11 % 251) as u8,
                            (i * 23 % 253) as u8,
                            (i * 37 % 255) as u8,
                        ]
                    })
                    .collect();
                let expected = z
                    .compute_region_with_ref_into(
                        &pre,
                        (x, y, w, h),
                        &zensim::RgbSlice::new(&candidate, w, h),
                        &mut ZensimScratch::new(),
                    )
                    .unwrap();
                let candidate = FrameView::Packed(
                    zp::PixelView::new(
                        bytemuck::cast_slice(&candidate),
                        w as u32,
                        h as u32,
                        w * 3,
                        &zp::formats::RGB8_SRGB,
                    )
                    .unwrap(),
                );
                let mut region = prepared
                    .warm_region(
                        zp::PixelRect::new(x as u32, y as u32, w as u32, h as u32),
                        EvalOpts::new(),
                    )
                    .unwrap();
                let scalar = region.evaluate(&candidate, EvalOpts::new()).unwrap();
                equal(
                    &expected,
                    &scalar.result,
                    &format!("{tier:?} ({x},{y},{w},{h}) score"),
                );
                let mapped = region
                    .evaluate(&candidate, EvalOpts::new().with_native_map())
                    .unwrap();
                equal(&expected, &mapped.result, "edge map score");
                let maps: Vec<_> = mapped.maps().collect();
                assert_eq!(maps.len(), 1);
                assert_eq!((maps[0].width(), maps[0].height()), (w as u32, h as u32));
                for row in 0..h as u32 {
                    assert!(
                        maps[0]
                            .f32_row(row)
                            .unwrap()
                            .iter()
                            .all(|v| v.is_finite() && *v >= 0.0)
                    );
                }
            }
        }
    });
    assert!(ran > 0, "no tier ran: {report:?}");
}

#[test]
fn automatic_hdr_requires_matching_declarations_before_scoring_or_identity() {
    let data = image(64, 64, 1.0, false);
    let changed = image(64, 64, 1.0, true);
    let a = planes(&data, 64, 64, [64; 3]);
    let b = planes(&changed, 64, 64, [64; 3]);
    let declarations = [
        None,
        Some(HdrEncoding::Linear),
        Some(HdrEncoding::Pq { peak_nits: 1000.0 }),
        Some(HdrEncoding::Pq { peak_nits: 10000.0 }),
        Some(HdrEncoding::Hlg {
            peak_nits: 1000.0,
            ambient_lux: 5.0,
        }),
        Some(HdrEncoding::Hlg {
            peak_nits: 2000.0,
            ambient_lux: 5.0,
        }),
        Some(HdrEncoding::Hlg {
            peak_nits: 1000.0,
            ambient_lux: 50.0,
        }),
    ];
    let tagged = |p, enc| {
        let s = StridedPlanar::new(p, 64, 64, [64; 3], ColorPrimaries::Srgb).unwrap();
        if let Some(e) = enc {
            s.with_hdr(e).unwrap()
        } else {
            s
        }
    };
    for profile in [ZensimProfile::A, ZensimProfile::B] {
        let z = Zensim::new(profile).with_parallel(false);
        for left in declarations {
            for right in declarations {
                if left == right {
                    continue;
                }
                for candidate in [&a, &b] {
                    let source = tagged(a.each_ref().map(Vec::as_slice), left);
                    let distorted = tagged(candidate.each_ref().map(Vec::as_slice), right);
                    assert_eq!(
                        z.compute(&source, &distorted).unwrap_err(),
                        ZensimError::UnsupportedPixelFormat,
                        "{profile:?}: {left:?} vs {right:?}"
                    );
                    for explicit in [left, right].into_iter().flatten() {
                        // An explicit entry may fill an absent tag, but never override a present one.
                        if left.is_some_and(|e| e != explicit)
                            || right.is_some_and(|e| e != explicit)
                        {
                            assert_eq!(
                                z.compute_hdr(&source, &distorted, explicit).unwrap_err(),
                                ZensimError::UnsupportedPixelFormat
                            );
                        }
                    }
                }
            }
        }
        let packed = packed(&data, 64, 64, ColorPrimaries::Srgb);
        for encoding in declarations.into_iter().flatten() {
            assert_eq!(
                z.compute_hdr(&packed, &packed, encoding).unwrap().score(),
                100.0
            );
            let declared = tagged(a.each_ref().map(Vec::as_slice), Some(encoding));
            assert_eq!(
                z.compute_hdr(&packed, &declared, encoding).unwrap().score(),
                100.0
            );
            assert_eq!(
                z.compute_hdr(&declared, &packed, encoding).unwrap().score(),
                100.0
            );
            assert_eq!(z.compute(&declared, &declared).unwrap().score(), 100.0);
        }
    }
}
