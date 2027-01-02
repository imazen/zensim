//! Paired interleaved `zenbench` speed comparison of `ZensimProfile::A` (`latest()`)
//! vs `ZensimProfile::B` (`codec_target()`) across cold `compute`, warm
//! `compute_with_ref_into` (`ZensimScratch` reuse), and warm
//! `compute_with_ref_and_diffmap_linear_planar`.

use std::hint::black_box;
#[cfg(feature = "c")]
use zensim::c::{PixelFrame, ZensimC, ZensimCPreparedRef};
use zensim::{DiffmapOptions, RgbSlice, Zensim, ZensimProfile, ZensimScratch};

fn make_pair(w: usize, h: usize) -> (Vec<[u8; 3]>, Vec<[u8; 3]>) {
    let mut state = 0x9E37_79B9_7F4A_7C15u64 ^ ((w as u64) << 16) ^ (h as u64);
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let mut src = Vec::with_capacity(w * h);
    let mut dst = Vec::with_capacity(w * h);
    for y in 0..h {
        for x in 0..w {
            let edge = if ((x / 19) + (y / 23)) & 1 == 0 {
                48i32
            } else {
                -36i32
            };
            let tex = ((next() & 0x3f) as i32) - 32;
            let r = (((x * 211 / w.max(1)) as i32) + edge + tex).clamp(0, 255) as u8;
            let g = (((y * 197 / h.max(1)) as i32) - edge / 2 + tex / 2).clamp(0, 255) as u8;
            let b = ((((x + 2 * y) * 149 / (w + 2 * h).max(1)) as i32) + tex).clamp(0, 255) as u8;
            let nr = ((next() % 9) as i32) - 4;
            let ng = ((next() % 7) as i32) - 3;
            let nb = ((next() % 11) as i32) - 5;
            src.push([r, g, b]);
            dst.push([
                (r as i32 + nr).clamp(0, 255) as u8,
                (g as i32 + ng).clamp(0, 255) as u8,
                (b as i32 + nb).clamp(0, 255) as u8,
            ]);
        }
    }
    (src, dst)
}

fn make_planar(rgb: &[[u8; 3]]) -> [Vec<f32>; 3] {
    let mut r = Vec::with_capacity(rgb.len());
    let mut g = Vec::with_capacity(rgb.len());
    let mut b = Vec::with_capacity(rgb.len());
    for &[pr, pg, pb] in rgb {
        r.push(pr as f32 / 255.0);
        g.push(pg as f32 / 255.0);
        b.push(pb as f32 / 255.0);
    }
    [r, g, b]
}

const SIZES: &[(&str, usize, usize)] = &[
    ("64x64", 64, 64),
    ("256x256", 256, 256),
    ("1024x1024", 1024, 1024),
    ("4000x3000", 4000, 3000),
];

fn bench_cold_compute(suite: &mut zenbench::Suite) {
    for &(slabel, w, h) in SIZES {
        for &(tlabel, parallel) in &[("1T", false), ("MT", true)] {
            let gname = format!("cold_compute_{slabel}_{tlabel}");
            suite.group(&gname, |group| {
                for &(pname, profile) in &[
                    ("zensim-a", ZensimProfile::A),
                    ("zensim-b", ZensimProfile::B),
                ] {
                    let (src, dst) = make_pair(w, h);
                    let z = Zensim::new(profile).with_parallel(parallel);
                    group.bench(pname, move |b| {
                        b.iter(|| {
                            let s = RgbSlice::new(black_box(&src), w, h);
                            let d = RgbSlice::new(black_box(&dst), w, h);
                            black_box(z.compute(&s, &d).unwrap().score())
                        })
                    });
                }
                #[cfg(feature = "c")]
                for &(cname, is_rdo) in &[("zensim-c-quality-1", false), ("zensim-c-rdo-1", true)] {
                    let (src, dst) = make_pair(w, h);
                    let src_u8: Vec<u8> = src.iter().flat_map(|p| *p).collect();
                    let dst_u8: Vec<u8> = dst.iter().flat_map(|p| *p).collect();
                    let max_threads = if parallel { 0 } else { 1 };
                    let zc = if is_rdo {
                        ZensimC::rdo().with_max_threads(max_threads)
                    } else {
                        ZensimC::quality().with_max_threads(max_threads)
                    };
                    group.bench(cname, move |b| {
                        b.iter(|| {
                            let rf = PixelFrame::srgb_u8(black_box(&src_u8), w, h).unwrap();
                            let df = PixelFrame::srgb_u8(black_box(&dst_u8), w, h).unwrap();
                            black_box(zc.score(rf, df, None).unwrap())
                        })
                    });
                }
            });
        }
    }
}

fn bench_warm_ref_into(suite: &mut zenbench::Suite) {
    for &(slabel, w, h) in SIZES {
        for &(tlabel, parallel) in &[("1T", false), ("MT", true)] {
            let gname = format!("warm_ref_into_{slabel}_{tlabel}");
            suite.group(&gname, |group| {
                for &(pname, profile) in &[
                    ("zensim-a", ZensimProfile::A),
                    ("zensim-b", ZensimProfile::B),
                ] {
                    let (src, dst) = make_pair(w, h);
                    let z = Zensim::new(profile).with_parallel(parallel);
                    let pre = z.precompute_reference(&RgbSlice::new(&src, w, h)).unwrap();
                    let mut scratch = ZensimScratch::new();
                    z.compute_with_ref_into(&pre, &RgbSlice::new(&dst, w, h), &mut scratch)
                        .unwrap();
                    group.bench(pname, move |b| {
                        b.iter(|| {
                            let d = RgbSlice::new(black_box(&dst), w, h);
                            black_box(
                                z.compute_with_ref_into(&pre, &d, &mut scratch)
                                    .unwrap()
                                    .score(),
                            )
                        })
                    });
                }
                #[cfg(feature = "c")]
                for &(cname, is_rdo) in &[("zensim-c-quality-1", false), ("zensim-c-rdo-1", true)] {
                    let (src, dst) = make_pair(w, h);
                    let src_u8: Vec<u8> = src.iter().flat_map(|p| *p).collect();
                    let dst_u8: Vec<u8> = dst.iter().flat_map(|p| *p).collect();
                    let max_threads = if parallel { 0 } else { 1 };
                    let zc = if is_rdo {
                        ZensimC::rdo().with_max_threads(max_threads)
                    } else {
                        ZensimC::quality().with_max_threads(max_threads)
                    };
                    let rf = PixelFrame::srgb_u8(&src_u8, w, h).unwrap();
                    let prep = ZensimCPreparedRef::try_new_for_model(rf, zc.model(), None).unwrap();
                    group.bench(cname, move |b| {
                        b.iter(|| {
                            let df = PixelFrame::srgb_u8(black_box(&dst_u8), w, h).unwrap();
                            black_box(prep.score(df, zc.model(), max_threads, None).unwrap())
                        })
                    });
                }
            });
        }
    }
}

fn bench_warm_diffmap_planar(suite: &mut zenbench::Suite) {
    for &(slabel, w, h) in &[
        ("256x256", 256usize, 256usize),
        ("1024x1024", 1024, 1024),
        ("4000x3000", 4000, 3000),
    ] {
        for &(tlabel, parallel) in &[("1T", false), ("MT", true)] {
            let gname = format!("warm_diffmap_planar_{slabel}_{tlabel}");
            suite.group(&gname, |group| {
                for &(pname, profile) in &[
                    ("zensim-a", ZensimProfile::A),
                    ("zensim-b", ZensimProfile::B),
                ] {
                    let (src, dst) = make_pair(w, h);
                    let src_pl = make_planar(&src);
                    let dst_pl = make_planar(&dst);
                    let z = Zensim::new(profile).with_parallel(parallel);
                    let pre = z
                        .precompute_reference_linear_planar(
                            [&src_pl[0], &src_pl[1], &src_pl[2]],
                            w,
                            h,
                            w,
                        )
                        .unwrap();
                    group.bench(pname, move |b| {
                        b.iter(|| {
                            let r = z
                                .compute_with_ref_and_diffmap_linear_planar(
                                    &pre,
                                    [
                                        black_box(&dst_pl[0]),
                                        black_box(&dst_pl[1]),
                                        black_box(&dst_pl[2]),
                                    ],
                                    w,
                                    h,
                                    w,
                                    DiffmapOptions::default(),
                                )
                                .unwrap();
                            black_box(r.score())
                        })
                    });
                }
            });
        }
    }
}

zenbench::main!(
    bench_cold_compute,
    bench_warm_ref_into,
    bench_warm_diffmap_planar
);
