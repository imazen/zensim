//! Interleaved `zenbench` comparison of `ZensimProfile::B` full-frame warm
//! `evaluate` vs incremental `PatchSession` (`8×8` block and `16×16` MCU probes,
//! cached same-rect RDO loops, and commits) at `512×512` and `1024×1024`.

use std::hint::black_box;
use zenpsy_api::zenpixels::{PixelRect, PixelView, formats};
use zenpsy_api::{EvalOpts, FrameView, PatchDecision, prepare_reference};
use zensim::{Zensim, ZensimProfile, zenpsy::ZenpsyMetric};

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
            let nr = ((next() % 11) as i32) - 5;
            let ng = ((next() % 9) as i32) - 4;
            let nb = ((next() % 13) as i32) - 6;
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

fn main() {
    // Quick accuracy sanity readout on 1024x1024 before benchmarking.
    {
        let (w, h) = (1024u32, 1024u32);
        let (src, dst) = make_pair(w as usize, h as usize);
        let metric = ZenpsyMetric::from(Zensim::new(ZensimProfile::B).with_parallel(false));
        let mut oracle_ref =
            prepare_reference(&metric, &rgb_view(&src, w, h), EvalOpts::new()).unwrap();
        let warm_ref = prepare_reference(&metric, &rgb_view(&src, w, h), EvalOpts::new()).unwrap();
        let mut sess = warm_ref
            .prepare_patch_session(&rgb_view(&dst, w, h), EvalOpts::new())
            .unwrap();
        let base_score = oracle_ref
            .score(&rgb_view(&dst, w, h), EvalOpts::new())
            .unwrap()
            .result
            .score();
        let rect = PixelRect::new(256, 320, 8, 8);
        let patch = rgb_view(&src, w, h).crop(rect).unwrap();
        let mut probed = 0.0;
        sess.with_probe_patch(rect, &patch, EvalOpts::new(), &mut |e| {
            probed = e.primary_score().unwrap().value;
            Ok(())
        })
        .unwrap();
        let mut spliced = dst.clone();
        for dy in 0..8usize {
            let off = (320 + dy) * 1024 + 256;
            spliced[off..off + 8].copy_from_slice(&src[off..off + 8]);
        }
        let oracle = oracle_ref
            .score(&rgb_view(&spliced, w, h), EvalOpts::new())
            .unwrap()
            .result
            .score();
        eprintln!(
            "1024x1024 8x8 patch: base={base_score:.6} probed={probed:.6} oracle={oracle:.6} delta={:.3e} (signal={:+.6})",
            (probed - oracle).abs(),
            probed - base_score,
        );
    }

    zenbench::run(|suite| {
        for &(label, w, h) in &[("512x512", 512u32, 512u32), ("1024x1024", 1024u32, 1024u32)] {
            suite.group(format!("patch_session_{label}"), |group| {
                // 1. Full-frame warm 1T baseline
                {
                    let (src, dst) = make_pair(w as usize, h as usize);
                    let metric =
                        ZenpsyMetric::from(Zensim::new(ZensimProfile::B).with_parallel(false));
                    let mut warm =
                        prepare_reference(&metric, &rgb_view(&src, w, h), EvalOpts::new()).unwrap();
                    let _ = warm.score(&rgb_view(&dst, w, h), EvalOpts::new()).unwrap();
                    group.bench("full_warm_1T", move |b| {
                        let d_v = rgb_view(&dst, w, h);
                        b.iter(|| {
                            let mut s = 0.0;
                            warm.with_evaluation(&d_v, EvalOpts::new(), &mut |e| {
                                s = e.primary_score().unwrap().value;
                                Ok(())
                            })
                            .unwrap();
                            black_box(s)
                        })
                    });
                }

                // 2. 8x8 block probe (same rect, old-halo cache hit — typical RDO trial #2..N)
                {
                    let (src, dst) = make_pair(w as usize, h as usize);
                    let metric =
                        ZenpsyMetric::from(Zensim::new(ZensimProfile::B).with_parallel(false));
                    let warm =
                        prepare_reference(&metric, &rgb_view(&src, w, h), EvalOpts::new()).unwrap();
                    let rect = PixelRect::new(w / 2, h / 2, 8, 8);
                    group.bench("patch_8x8_rdo_cached", move |b| {
                        let d_v = rgb_view(&dst, w, h);
                        let patch = rgb_view(&src, w, h).crop(rect).unwrap();
                        let mut sess = warm.prepare_patch_session(&d_v, EvalOpts::new()).unwrap();
                        sess.with_probe_patch(rect, &patch, EvalOpts::new(), &mut |_| Ok(()))
                            .unwrap();
                        b.iter(|| {
                            let mut s = 0.0;
                            sess.with_probe_patch(
                                black_box(rect),
                                &patch,
                                EvalOpts::new(),
                                &mut |e| {
                                    s = e.primary_score().unwrap().value;
                                    Ok(())
                                },
                            )
                            .unwrap();
                            black_box(s)
                        })
                    });
                }

                // 3. 8x8 block probe (cold rect each call — alternating blocks, cache miss)
                {
                    let (src, dst) = make_pair(w as usize, h as usize);
                    let metric =
                        ZenpsyMetric::from(Zensim::new(ZensimProfile::B).with_parallel(false));
                    let warm =
                        prepare_reference(&metric, &rgb_view(&src, w, h), EvalOpts::new()).unwrap();
                    let r1 = PixelRect::new(w / 2, h / 2, 8, 8);
                    let r2 = PixelRect::new(w / 2 + 8, h / 2, 8, 8);
                    group.bench("patch_8x8_cold_rect", move |b| {
                        let d_v = rgb_view(&dst, w, h);
                        let p1 = rgb_view(&src, w, h).crop(r1).unwrap();
                        let p2 = rgb_view(&src, w, h).crop(r2).unwrap();
                        let mut sess = warm.prepare_patch_session(&d_v, EvalOpts::new()).unwrap();
                        let mut flip = false;
                        b.iter(|| {
                            flip = !flip;
                            let (rect, patch) = if flip { (r1, &p1) } else { (r2, &p2) };
                            let mut s = 0.0;
                            sess.with_probe_patch(rect, patch, EvalOpts::new(), &mut |e| {
                                s = e.primary_score().unwrap().value;
                                Ok(())
                            })
                            .unwrap();
                            black_box(s)
                        })
                    });
                }

                // 4. 8x8 block try_patch(Commit) — alternating src/dst commits
                {
                    let (src, dst) = make_pair(w as usize, h as usize);
                    let metric =
                        ZenpsyMetric::from(Zensim::new(ZensimProfile::B).with_parallel(false));
                    let warm =
                        prepare_reference(&metric, &rgb_view(&src, w, h), EvalOpts::new()).unwrap();
                    let rect = PixelRect::new(w / 2, h / 2, 8, 8);
                    group.bench("patch_8x8_commit", move |b| {
                        let d_v = rgb_view(&dst, w, h);
                        let ps = rgb_view(&src, w, h).crop(rect).unwrap();
                        let pd = rgb_view(&dst, w, h).crop(rect).unwrap();
                        let mut sess = warm.prepare_patch_session(&d_v, EvalOpts::new()).unwrap();
                        let mut flip = false;
                        b.iter(|| {
                            flip = !flip;
                            let patch = if flip { &ps } else { &pd };
                            let mut s = 0.0;
                            sess.try_patch(rect, patch, EvalOpts::new(), &mut |e| {
                                s = e.primary_score().unwrap().value;
                                Ok(PatchDecision::Commit)
                            })
                            .unwrap();
                            black_box(s)
                        })
                    });
                }

                // 5. 16x16 MCU probe (same rect cached — 4:2:0 RDO trial)
                {
                    let (src, dst) = make_pair(w as usize, h as usize);
                    let metric =
                        ZenpsyMetric::from(Zensim::new(ZensimProfile::B).with_parallel(false));
                    let warm =
                        prepare_reference(&metric, &rgb_view(&src, w, h), EvalOpts::new()).unwrap();
                    let rect = PixelRect::new(w / 2, h / 2, 16, 16);
                    group.bench("patch_16x16_rdo_cached", move |b| {
                        let d_v = rgb_view(&dst, w, h);
                        let patch = rgb_view(&src, w, h).crop(rect).unwrap();
                        let mut sess = warm.prepare_patch_session(&d_v, EvalOpts::new()).unwrap();
                        sess.with_probe_patch(rect, &patch, EvalOpts::new(), &mut |_| Ok(()))
                            .unwrap();
                        b.iter(|| {
                            let mut s = 0.0;
                            sess.with_probe_patch(rect, &patch, EvalOpts::new(), &mut |e| {
                                s = e.primary_score().unwrap().value;
                                Ok(())
                            })
                            .unwrap();
                            black_box(s)
                        })
                    });
                }
            });
        }
    });
}
