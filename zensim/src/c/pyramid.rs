//! L0–L4 coarse pyramid assembly, stripe streaming, and oneshot `CleanCore v2.5` / `v2.6` extraction.

use alloc::vec::Vec;

use archmage::prelude::*;

use crate::c::bin4_l2::{
    Bin4L2Accumulator, Bin4L2Planes, Bin4StripeRows, CleanCoreL2Kernel, bin4_decimate_stripe_horiz,
};
use crate::c::block_accum::{
    accum_asym_loss_coarse_16_simd, accum_coref_cosym9_tile_simd, accum_ss_sim_slice_simd,
    tile_coact_gains_simd, tile_corr_env_16_simd, tile_scov_16_simd,
};
use crate::c::block_simd::{Block16L1Reuse, PreparedBlock16, eval_block16_prepared_into};
use crate::c::color_space::CleanCoreColorSpace;
use crate::c::error::{
    ZensimCError, ZensimCResult, check_pulse, try_vec_f32, try_vec_with_capacity,
};
use crate::c::features::{
    D_CLEAN, D_PATCH16, SCOV_COARSE_EPS, SCOV_LUMA_EPS, T_GRAD_CH, T_GRAD_L2, ref_f1_from_g,
};
use crate::c::input::{ImageInput, convert_rows_to_color_space, validate_image_input};
use crate::c::model::{ModelExecPlan, ZensimCModel};
use crate::c::patch16::{Block16L2, Patch16Acc, eval_block16_sparse_into};
use crate::c::spatial_map::{
    ZensimCMapWeights, add_bilinear_coarse_energy, build_coarse_masked_grid,
    build_l2_grad_masked_grid, finalize_spatial_map,
};
use crate::c::v26::{self, D_CLEAN_V26, D_REF_CTX};

fn ensure_f32_len(v: &mut Vec<f32>, n: usize, what: &'static str) -> ZensimCResult<()> {
    if v.len() < n {
        v.try_reserve_exact(n - v.len())
            .map_err(|_| whereat::at(ZensimCError::AllocationFailed(what)))?;
        v.resize(n, 0.0);
    }
    Ok(())
}

#[derive(Default)]
pub(crate) struct StripeScratch {
    pub(crate) lr: Vec<f32>,
    pub(crate) lg: Vec<f32>,
    pub(crate) lb: Vec<f32>,
    pub(crate) ry: Vec<f32>,
    pub(crate) ra: Vec<f32>,
    pub(crate) rb: Vec<f32>,
    pub(crate) dy: Vec<f32>,
    pub(crate) da: Vec<f32>,
    pub(crate) db: Vec<f32>,
}

impl StripeScratch {
    pub(crate) fn ensure(&mut self, w: usize, n: usize) -> ZensimCResult<()> {
        if self.lr.len() < w {
            for buf in [&mut self.lr, &mut self.lg, &mut self.lb] {
                ensure_f32_len(buf, w, "CleanCore stripe lin-row scratch")?;
            }
        }
        if self.ry.len() < n {
            for buf in [
                &mut self.ry,
                &mut self.ra,
                &mut self.rb,
                &mut self.dy,
                &mut self.da,
                &mut self.db,
            ] {
                ensure_f32_len(buf, n, "CleanCore stripe scratch")?;
            }
        }
        Ok(())
    }

    pub(crate) fn ensure_ref_only(&mut self, w: usize, n: usize) -> ZensimCResult<()> {
        if self.lr.len() < w {
            for buf in [&mut self.lr, &mut self.lg, &mut self.lb] {
                ensure_f32_len(buf, w, "CleanCore stripe lin-row scratch")?;
            }
        }
        if self.ry.len() < n {
            for buf in [&mut self.ry, &mut self.ra, &mut self.rb] {
                ensure_f32_len(buf, n, "CleanCore ref stripe scratch")?;
            }
        }
        Ok(())
    }
}

#[derive(Default)]
pub(crate) struct V26StripeScratch {
    pub(crate) base: StripeScratch,
    pub(crate) ry1_l: Vec<f32>,
    pub(crate) ry1_h: Vec<f32>,
    pub(crate) ry1_v: Vec<f32>,
    pub(crate) ry1_d: Vec<f32>,
    pub(crate) dy1_l: Vec<f32>,
    pub(crate) dy1_h: Vec<f32>,
    pub(crate) dy1_v: Vec<f32>,
    pub(crate) dy1_d: Vec<f32>,
    pub(crate) mad_ry2_l: Vec<f32>,
    pub(crate) mad_ry2_h: Vec<f32>,
    pub(crate) mad_ry2_v: Vec<f32>,
    pub(crate) mad_ry2_d: Vec<f32>,
    pub(crate) mad_dy2_l: Vec<f32>,
    pub(crate) mad_dy2_h: Vec<f32>,
    pub(crate) mad_dy2_v: Vec<f32>,
    pub(crate) mad_dy2_d: Vec<f32>,
    pub(crate) bin4_tmp: Vec<f32>,
}

impl V26StripeScratch {
    pub(crate) fn ensure_v26(
        &mut self,
        w: usize,
        n: usize,
        m1: usize,
        m2: usize,
    ) -> ZensimCResult<()> {
        self.base.ensure(w, n)?;
        if self.ry1_l.len() < m1 {
            for buf in [
                &mut self.ry1_l,
                &mut self.ry1_h,
                &mut self.ry1_v,
                &mut self.ry1_d,
                &mut self.dy1_l,
                &mut self.dy1_h,
                &mut self.dy1_v,
                &mut self.dy1_d,
            ] {
                ensure_f32_len(buf, m1, "CleanCore v26 L1 scratch")?;
            }
        }
        if self.mad_ry2_l.len() < m2 {
            for buf in [
                &mut self.mad_ry2_l,
                &mut self.mad_ry2_h,
                &mut self.mad_ry2_v,
                &mut self.mad_ry2_d,
                &mut self.mad_dy2_l,
                &mut self.mad_dy2_h,
                &mut self.mad_dy2_v,
                &mut self.mad_dy2_d,
            ] {
                ensure_f32_len(buf, m2, "CleanCore v26 L2 scratch")?;
            }
        }
        Ok(())
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn scatter_mad_block_masked(
        &mut self,
        bx_i: usize,
        w_l1: usize,
        l1_rh: usize,
        w_l2: usize,
        l2_rh: usize,
        mp: &v26::Block16MadPlanes,
        mad_mask: u8,
        need_ref_lo_l1: bool,
        need_ref_lo_l2: bool,
    ) {
        let need_hi_l1 = (mad_mask & (1 << 1)) != 0;
        let need_lo_l1 = (mad_mask & (1 << 4)) != 0;
        if need_hi_l1 || need_lo_l1 {
            let x1_base = bx_i * 8;
            let x1_lim = (w_l1 - x1_base).min(8);
            for ly1 in 0..l1_rh {
                let dst = ly1 * w_l1 + x1_base;
                let src = ly1 * 8;
                if need_hi_l1 {
                    self.ry1_l[dst..dst + x1_lim].copy_from_slice(&mp.ry1_l[src..src + x1_lim]);
                    self.dy1_l[dst..dst + x1_lim].copy_from_slice(&mp.dy1_l[src..src + x1_lim]);
                }
                if need_lo_l1 {
                    if need_ref_lo_l1 {
                        self.ry1_h[dst..dst + x1_lim].copy_from_slice(&mp.ry1_h[src..src + x1_lim]);
                        self.ry1_v[dst..dst + x1_lim].copy_from_slice(&mp.ry1_v[src..src + x1_lim]);
                        self.ry1_d[dst..dst + x1_lim].copy_from_slice(&mp.ry1_d[src..src + x1_lim]);
                    }
                    self.dy1_h[dst..dst + x1_lim].copy_from_slice(&mp.dy1_h[src..src + x1_lim]);
                    self.dy1_v[dst..dst + x1_lim].copy_from_slice(&mp.dy1_v[src..src + x1_lim]);
                    self.dy1_d[dst..dst + x1_lim].copy_from_slice(&mp.dy1_d[src..src + x1_lim]);
                }
            }
        }

        let need_hi_l2 = (mad_mask & (1 << 2)) != 0;
        let need_lo_l2 = (mad_mask & (1 << 5)) != 0;
        if need_hi_l2 || need_lo_l2 {
            let x2_base = bx_i * 4;
            let x2_lim = (w_l2 - x2_base).min(4);
            for ly2 in 0..l2_rh {
                let dst = ly2 * w_l2 + x2_base;
                let src = ly2 * 4;
                if need_hi_l2 {
                    self.mad_ry2_l[dst..dst + x2_lim].copy_from_slice(&mp.ry2_l[src..src + x2_lim]);
                    self.mad_dy2_l[dst..dst + x2_lim].copy_from_slice(&mp.dy2_l[src..src + x2_lim]);
                }
                if need_lo_l2 {
                    if need_ref_lo_l2 {
                        self.mad_ry2_h[dst..dst + x2_lim]
                            .copy_from_slice(&mp.ry2_h[src..src + x2_lim]);
                        self.mad_ry2_v[dst..dst + x2_lim]
                            .copy_from_slice(&mp.ry2_v[src..src + x2_lim]);
                        self.mad_ry2_d[dst..dst + x2_lim]
                            .copy_from_slice(&mp.ry2_d[src..src + x2_lim]);
                    }
                    self.mad_dy2_h[dst..dst + x2_lim].copy_from_slice(&mp.dy2_h[src..src + x2_lim]);
                    self.mad_dy2_v[dst..dst + x2_lim].copy_from_slice(&mp.dy2_v[src..src + x2_lim]);
                    self.mad_dy2_d[dst..dst + x2_lim].copy_from_slice(&mp.dy2_d[src..src + x2_lim]);
                }
            }
        }
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn push_to_mad_acc_masked_cached(
        &self,
        mad_acc: &mut crate::c::v26_mad::MadAcc,
        w: usize,
        rh: usize,
        w_l1: usize,
        l1_rh: usize,
        w_l2: usize,
        l2_rh: usize,
        mad_mask: u8,
        theta_l0: Option<&[f32]>,
        lo_l1_stats: Option<&[[f32; 3]]>,
        lo_l2_stats: Option<&[[f32; 3]]>,
    ) {
        let n = w * rh;
        let m1 = w_l1 * l1_rh;
        let m2 = w_l2 * l2_rh;
        if (mad_mask & (1 << 0)) != 0 {
            mad_acc.push_hi_level(0, &self.base.ry[..n], &self.base.dy[..n], w, rh, theta_l0);
        }
        if (mad_mask & (1 << 1)) != 0 {
            mad_acc.push_hi_level(1, &self.ry1_l[..m1], &self.dy1_l[..m1], w_l1, l1_rh, None);
        }
        if (mad_mask & (1 << 2)) != 0 {
            mad_acc.push_hi_level(
                2,
                &self.mad_ry2_l[..m2],
                &self.mad_dy2_l[..m2],
                w_l2,
                l2_rh,
                None,
            );
        }
        if (mad_mask & (1 << 4)) != 0 {
            mad_acc.push_lo_level(
                0,
                &self.ry1_h[..m1],
                &self.ry1_v[..m1],
                &self.ry1_d[..m1],
                &self.dy1_h[..m1],
                &self.dy1_v[..m1],
                &self.dy1_d[..m1],
                w_l1,
                l1_rh,
                lo_l1_stats,
            );
        }
        if (mad_mask & (1 << 5)) != 0 {
            mad_acc.push_lo_level(
                1,
                &self.mad_ry2_h[..m2],
                &self.mad_ry2_v[..m2],
                &self.mad_ry2_d[..m2],
                &self.mad_dy2_h[..m2],
                &self.mad_dy2_v[..m2],
                &self.mad_dy2_d[..m2],
                w_l2,
                l2_rh,
                lo_l2_stats,
            );
        }
    }
}

/// Unified deterministic stripe runner:
/// - Executes stripes `0..nby` in parallel when `rayon` is enabled and `max_threads != 1`.
/// - Honors explicit `max_threads >= 2` caps by chunking into at most `max_threads` tasks.
/// - Checks `how_far::Pulse` before every stripe in BOTH serial and parallel paths.
/// - Returns results strictly ordered `0..nby` for bit-exact `1T == MT` reduction.
pub(crate) fn run_stripes<S, T, F>(
    nby: usize,
    max_threads: usize,
    pulse: Option<&dyn how_far::Pulse>,
    eval_one: F,
) -> ZensimCResult<Vec<T>>
where
    S: Default,
    T: Send,
    F: Fn(usize, &mut S) -> ZensimCResult<T> + Sync,
{
    #[cfg(feature = "threads")]
    {
        let pool_threads = rayon::current_num_threads();
        let use_mt = max_threads != 1 && nby >= 4 && pool_threads > 1;
        if use_mt {
            use rayon::prelude::*;
            if max_threads == 0 || max_threads >= pool_threads {
                return (0..nby)
                    .into_par_iter()
                    .map_init(S::default, |sc, by| {
                        check_pulse(pulse)?;
                        eval_one(by, sc)
                    })
                    .collect::<ZensimCResult<Vec<T>>>();
            }
            let chunks = max_threads.min(nby);
            let per_chunk = nby.div_ceil(chunks);
            let nested = (0..chunks)
                .into_par_iter()
                .map(|c| {
                    let start = c * per_chunk;
                    let end = (start + per_chunk).min(nby);
                    let mut sc = S::default();
                    let mut local =
                        try_vec_with_capacity(end.saturating_sub(start), "stripe chunk")?;
                    for by in start..end {
                        check_pulse(pulse)?;
                        local.push(eval_one(by, &mut sc)?);
                    }
                    Ok(local)
                })
                .collect::<ZensimCResult<Vec<Vec<T>>>>()?;
            let mut flat = try_vec_with_capacity(nby, "stripe outputs")?;
            for chunk in nested {
                flat.extend(chunk);
            }
            return Ok(flat);
        }
    }

    let _ = max_threads;
    let mut sc = S::default();
    let mut out = try_vec_with_capacity(nby, "stripe outputs")?;
    for by in 0..nby {
        check_pulse(pulse)?;
        out.push(eval_one(by, &mut sc)?);
    }
    Ok(out)
}

/// Deterministic batched stripe runner: processes `0..nby` in waves of `batch_size` stripes
/// (preserving exact `1T == MT` reduction order while bounding peak in-flight stripe memory).
/// When executing single-threaded, streams one stripe at a time with a single reused scratch.
pub(crate) fn run_stripes_batched<S, T, F, R>(
    nby: usize,
    batch_size: usize,
    max_threads: usize,
    pulse: Option<&dyn how_far::Pulse>,
    eval_one: F,
    mut on_stripe: R,
) -> ZensimCResult<()>
where
    S: Default,
    T: Send,
    F: Fn(usize, &mut S) -> ZensimCResult<T> + Sync,
    R: FnMut(T),
{
    #[cfg(feature = "threads")]
    let use_mt = max_threads != 1 && nby >= 4 && rayon::current_num_threads() > 1;
    #[cfg(not(feature = "threads"))]
    let use_mt = false;

    if !use_mt {
        let mut sc = S::default();
        for by in 0..nby {
            check_pulse(pulse)?;
            on_stripe(eval_one(by, &mut sc)?);
        }
        return Ok(());
    }

    let step = batch_size.max(1);
    let mut start = 0;
    while start < nby {
        check_pulse(pulse)?;
        let len = (nby - start).min(step);
        let batch =
            run_stripes::<S, T, _>(len, max_threads, pulse, |rel, sc| eval_one(start + rel, sc))?;
        for item in batch {
            on_stripe(item);
        }
        start += len;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn haar2d_plane(
    src: &[f32],
    w: usize,
    h: usize,
    pulse: Option<&dyn how_far::Pulse>,
) -> ZensimCResult<(usize, usize, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>)> {
    let nw = w.div_ceil(2);
    let nh = h.div_ceil(2);
    let m = nw * nh;
    let mut ll = try_vec_f32(m, "haar2d ll")?;
    let mut lh = try_vec_f32(m, "haar2d lh")?;
    let mut hl = try_vec_f32(m, "haar2d hl")?;
    let mut hh = try_vec_f32(m, "haar2d hh")?;
    for y in 0..nh {
        if y & 31 == 0 {
            check_pulse(pulse)?;
        }
        let y0 = 2 * y;
        let y1 = (2 * y + 1).min(h - 1);
        let r0 = y0 * w;
        let r1 = y1 * w;
        let dst = y * nw;
        for x in 0..nw {
            let x0 = 2 * x;
            let x1 = (2 * x + 1).min(w - 1);
            let a = src[r0 + x0];
            let b = src[r0 + x1];
            let c = src[r1 + x0];
            let d = src[r1 + x1];
            ll[dst + x] = 0.25 * (a + b + c + d);
            lh[dst + x] = 0.25 * ((a + b) - (c + d));
            hl[dst + x] = 0.25 * ((a + c) - (b + d));
            hh[dst + x] = 0.25 * ((a + d) - (b + c));
        }
    }
    Ok((nw, nh, ll, lh, hl, hh))
}

pub(crate) fn haar2d_plane_ll_only(
    src: &[f32],
    w: usize,
    h: usize,
    pulse: Option<&dyn how_far::Pulse>,
) -> ZensimCResult<(usize, usize, Vec<f32>)> {
    let nw = w.div_ceil(2);
    let nh = h.div_ceil(2);
    let mut ll = try_vec_f32(nw * nh, "haar2d ll_only")?;
    for y in 0..nh {
        if y & 31 == 0 {
            check_pulse(pulse)?;
        }
        let y0 = 2 * y;
        let y1 = (2 * y + 1).min(h - 1);
        let r0 = y0 * w;
        let r1 = y1 * w;
        let dst = y * nw;
        for x in 0..nw {
            let x0 = 2 * x;
            let x1 = (2 * x + 1).min(w - 1);
            ll[dst + x] = 0.25 * (src[r0 + x0] + src[r0 + x1] + src[r1 + x0] + src[r1 + x1]);
        }
    }
    Ok((nw, nh, ll))
}

#[inline(always)]
pub(crate) fn extract_4x4(buf: &[f32], w: usize, h: usize, x0: usize, y0: usize) -> [f32; 16] {
    let mut out = [0.0f32; 16];
    let mut k = 0;
    for dy in 0..4 {
        let yy = (y0 + dy).min(h - 1) * w;
        for dx in 0..4 {
            out[k] = buf[yy + (x0 + dx).min(w - 1)];
            k += 1;
        }
    }
    out
}

#[inline(always)]
pub(crate) fn extract_block16_from_stripe(
    stripe: &[f32],
    w: usize,
    rh: usize,
    bx: usize,
    dst: &mut [f32; 256],
) {
    if bx + 16 <= w && rh == 16 {
        for ly in 0..16 {
            let s = ly * w + bx;
            dst[ly * 16..(ly + 1) * 16].copy_from_slice(&stripe[s..s + 16]);
        }
    } else {
        for ly in 0..16 {
            let sy = ly.min(rh - 1) * w;
            let drow = ly * 16;
            for lx in 0..16 {
                let sx = (bx + lx).min(w - 1);
                dst[drow + lx] = stripe[sy + sx];
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_coarse_l3(
    r_l: &[f32],
    r_h: &[f32],
    r_v: &[f32],
    r_d: &[f32],
    d_l: &[f32],
    d_h: &[f32],
    d_v: &[f32],
    d_d: &[f32],
    ra_l: &[f32],
    da_l: &[f32],
    rb_l: &[f32],
    db_l: &[f32],
    w: usize,
    h: usize,
    pulse: Option<&dyn how_far::Pulse>,
) -> ZensimCResult<([f32; 9], [f32; 9], f32, f32, [f32; 3], [f32; 3])> {
    let ntw = w.div_ceil(4);
    let nth = h.div_ceil(4);
    let n_tiles = (ntw * nth).max(1) as f64;
    let n_pix = (n_tiles * 16.0).max(1.0);

    let mut cr = [0.0f64; 9];
    let mut sc = [0.0f64; 9];
    let mut tc_sum = 0.0f64;
    let mut te_num = 0.0f64;
    let mut te_den = 0.0f64;
    let mut ch_a2 = 0.0f64;
    let mut ch_b2 = 0.0f64;
    let mut ch_v4 = 0.0f64;
    let mut asym_l3_1 = 0.0f64;
    let mut asym_l3_2 = 0.0f64;
    let mut asym_l3_r2_4 = 0.0f64;

    for ty in 0..nth {
        if ty & 7 == 0 {
            check_pulse(pulse)?;
        }
        let y0 = ty * 4;
        for tx in 0..ntw {
            let x0 = tx * 4;
            let rl = extract_4x4(r_l, w, h, x0, y0);
            let rh = extract_4x4(r_h, w, h, x0, y0);
            let rv = extract_4x4(r_v, w, h, x0, y0);
            let rd = extract_4x4(r_d, w, h, x0, y0);
            let dl = extract_4x4(d_l, w, h, x0, y0);
            let dh = extract_4x4(d_h, w, h, x0, y0);
            let dv = extract_4x4(d_v, w, h, x0, y0);
            let dd = extract_4x4(d_d, w, h, x0, y0);

            let rg = tile_coact_gains_simd(&rh, &rv, &rd, &rl);
            let dg = tile_coact_gains_simd(&dh, &dv, &dd, &dl);
            accum_coref_cosym9_tile_simd(&mut cr, &rl, &dl, &rh, &dh, &rv, &dv, &rd, &dd, rg, dg);

            let gl = rg.1.1.max(dg.1.1) as f64;
            let gd = rg.1.0.max(dg.1.0) as f64;
            let (cl, _) = tile_scov_16_simd(&rl, &dl, SCOV_COARSE_EPS);
            let mcl = cl as f64 * gl;
            sc[0] += mcl;
            sc[1] += mcl * mcl;
            for (rb, db) in [(&rh, &dh), (&rv, &dv)] {
                let (c, s) = tile_scov_16_simd(rb, db, SCOV_LUMA_EPS);
                let mc = c as f64 * gd;
                let mc2 = mc * mc;
                let ms = s as f64 * gd;
                let ms2 = ms * ms;
                sc[2] += mc;
                sc[3] += mc2;
                sc[4] += mc2 * mc2;
                sc[5] += ms2 * ms2;
            }
            let (cd, _) = tile_scov_16_simd(&rd, &dd, SCOV_LUMA_EPS);
            let mcd = cd as f64 * gd;
            let mcd2 = mcd * mcd;
            sc[6] += mcd;
            sc[7] += mcd2;
            sc[8] += mcd2 * mcd2;

            let (tc, tnum, tden) = tile_corr_env_16_simd(&rl, &dl, &rh, &rv, &rd, &dh, &dv, &dd);
            tc_sum += tc;
            te_num += tnum;
            te_den += tden;

            let ra = extract_4x4(ra_l, w, h, x0, y0);
            let da = extract_4x4(da_l, w, h, x0, y0);
            let rb = extract_4x4(rb_l, w, h, x0, y0);
            let db = extract_4x4(db_l, w, h, x0, y0);
            let al3 = accum_asym_loss_coarse_16_simd(&rh, &rv, &rd, &dh, &dv, &dd, rg.0.0, rg.1.0);
            asym_l3_1 += al3[0];
            asym_l3_2 += al3[1];
            asym_l3_r2_4 += al3[2];
            let gch = rg.1.1 as f64;
            for i in 0..16 {
                let ea = (ra[i] - da[i]) as f64 * gch;
                let eb = (rb[i] - db[i]) as f64 * gch;
                let ea2 = ea * ea;
                let eb2 = eb * eb;
                ch_a2 += ea2;
                ch_b2 += eb2;
                let v2 = ea2 + eb2;
                ch_v4 += v2 * v2;
            }
        }
    }

    let l2 = |s: f64, cnt: f64| (s.max(0.0) / cnt).sqrt() as f32;
    let l4 = |s: f64, cnt: f64| (s.max(0.0) / cnt).sqrt().sqrt() as f32;
    let mean = |s: f64, cnt: f64| (s.max(0.0) / cnt) as f32;
    let cr_out = [
        l2(cr[0], n_pix),
        l2(cr[1], n_pix),
        l2(cr[2], n_pix),
        l2(cr[3], n_pix),
        l4(cr[4], n_pix),
        l2(cr[5], n_pix),
        l2(cr[6], n_pix),
        l2(cr[7], n_pix),
        l2(cr[8], n_pix),
    ];
    let sc_out = [
        mean(sc[0], n_tiles),
        l2(sc[1], n_tiles),
        mean(sc[2], n_tiles * 2.0),
        l2(sc[3], n_tiles * 2.0),
        l4(sc[4], n_tiles * 2.0),
        l4(sc[5], n_tiles * 2.0),
        mean(sc[6], n_tiles),
        l2(sc[7], n_tiles),
        l4(sc[8], n_tiles),
    ];
    let te_sal = if te_den > 1e-12 {
        (te_num.max(0.0) / te_den) as f32
    } else {
        0.0
    };
    Ok((
        cr_out,
        sc_out,
        mean(tc_sum, n_tiles),
        te_sal,
        [l2(ch_a2, n_pix), l2(ch_b2, n_pix), l4(ch_v4, n_pix)],
        [
            mean(asym_l3_1, n_pix),
            l2(asym_l3_2, n_pix),
            l4(asym_l3_r2_4, n_pix),
        ],
    ))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_coarse_l4(
    r_l: &[f32],
    r_h: &[f32],
    r_v: &[f32],
    r_d: &[f32],
    d_l: &[f32],
    d_h: &[f32],
    d_v: &[f32],
    d_d: &[f32],
    ra_l: &[f32],
    da_l: &[f32],
    rb_l: &[f32],
    db_l: &[f32],
    w: usize,
    h: usize,
    pulse: Option<&dyn how_far::Pulse>,
) -> ZensimCResult<([f32; 9], [f32; 8], f32, [f32; 3], f32)> {
    let ntw = w.div_ceil(4);
    let nth = h.div_ceil(4);
    let n_tiles = (ntw * nth).max(1) as f64;
    let n_pix = (n_tiles * 16.0).max(1.0);

    let mut cr = [0.0f64; 9];
    let mut sc = [0.0f64; 8];
    let mut tc_sum = 0.0f64;
    let mut ch_a2 = 0.0f64;
    let mut ch_b2 = 0.0f64;
    let mut ch_v4 = 0.0f64;
    let mut asym_l4_r2_4 = 0.0f64;

    for ty in 0..nth {
        if ty & 7 == 0 {
            check_pulse(pulse)?;
        }
        let y0 = ty * 4;
        for tx in 0..ntw {
            let x0 = tx * 4;
            let rl = extract_4x4(r_l, w, h, x0, y0);
            let rh = extract_4x4(r_h, w, h, x0, y0);
            let rv = extract_4x4(r_v, w, h, x0, y0);
            let rd = extract_4x4(r_d, w, h, x0, y0);
            let dl = extract_4x4(d_l, w, h, x0, y0);
            let dh = extract_4x4(d_h, w, h, x0, y0);
            let dv = extract_4x4(d_v, w, h, x0, y0);
            let dd = extract_4x4(d_d, w, h, x0, y0);

            let rg = tile_coact_gains_simd(&rh, &rv, &rd, &rl);
            let dg = tile_coact_gains_simd(&dh, &dv, &dd, &dl);
            accum_coref_cosym9_tile_simd(&mut cr, &rl, &dl, &rh, &dh, &rv, &dv, &rd, &dd, rg, dg);

            let gl = rg.1.1.max(dg.1.1) as f64;
            let gd = rg.1.0.max(dg.1.0) as f64;
            let (cl, _) = tile_scov_16_simd(&rl, &dl, SCOV_COARSE_EPS);
            let mcl = cl as f64 * gl;
            sc[0] += mcl;
            sc[1] += mcl * mcl;
            for (rb, db) in [(&rh, &dh), (&rv, &dv)] {
                let (c, s) = tile_scov_16_simd(rb, db, SCOV_LUMA_EPS);
                let mc = c as f64 * gd;
                let ms = s as f64 * gd;
                sc[2] += mc;
                sc[3] += mc * mc;
                sc[4] += ms * ms;
            }
            let (cd, sd) = tile_scov_16_simd(&rd, &dd, SCOV_LUMA_EPS);
            let mcd = cd as f64 * gd;
            let msd = sd as f64 * gd;
            sc[5] += mcd;
            sc[6] += mcd * mcd;
            sc[7] += msd * msd;

            let (tc, _, _) = tile_corr_env_16_simd(&rl, &dl, &rh, &rv, &rd, &dh, &dv, &dd);
            tc_sum += tc;
            let al4 = accum_asym_loss_coarse_16_simd(&rh, &rv, &rd, &dh, &dv, &dd, rg.0.0, rg.1.0);
            asym_l4_r2_4 += al4[2];

            let ra = extract_4x4(ra_l, w, h, x0, y0);
            let da = extract_4x4(da_l, w, h, x0, y0);
            let rb = extract_4x4(rb_l, w, h, x0, y0);
            let db = extract_4x4(db_l, w, h, x0, y0);
            let gch = rg.1.1 as f64;
            for i in 0..16 {
                let ea = (ra[i] - da[i]) as f64 * gch;
                let eb = (rb[i] - db[i]) as f64 * gch;
                let ea2 = ea * ea;
                let eb2 = eb * eb;
                ch_a2 += ea2;
                ch_b2 += eb2;
                let v2 = ea2 + eb2;
                ch_v4 += v2 * v2;
            }
        }
    }

    let l2 = |s: f64, cnt: f64| (s.max(0.0) / cnt).sqrt() as f32;
    let l4 = |s: f64, cnt: f64| (s.max(0.0) / cnt).sqrt().sqrt() as f32;
    let mean = |s: f64, cnt: f64| (s.max(0.0) / cnt) as f32;
    let cr_out = [
        l2(cr[0], n_pix),
        l2(cr[1], n_pix),
        l2(cr[2], n_pix),
        l2(cr[3], n_pix),
        l4(cr[4], n_pix),
        l2(cr[5], n_pix),
        l2(cr[6], n_pix),
        l2(cr[7], n_pix),
        l2(cr[8], n_pix),
    ];
    let sc_out = [
        mean(sc[0], n_tiles),
        l2(sc[1], n_tiles),
        mean(sc[2], n_tiles * 2.0),
        l2(sc[3], n_tiles * 2.0),
        l2(sc[4], n_tiles * 2.0),
        mean(sc[5], n_tiles),
        l2(sc[6], n_tiles),
        l2(sc[7], n_tiles),
    ];
    Ok((
        cr_out,
        sc_out,
        mean(tc_sum, n_tiles),
        [l2(ch_a2, n_pix), l2(ch_b2, n_pix), l4(ch_v4, n_pix)],
        l4(asym_l4_r2_4, n_pix),
    ))
}

#[attune(_*_t, +v4(cfg(avx512)), define(f32x16))]
#[allow(clippy::too_many_arguments)]
fn compute_clean_pc_l2_row_impl(
    token: Token,
    bh2_row: &[f32],
    bv2_row: &[f32],
    bh3_row: &[f32],
    bv3_row: &[f32],
    bh4_row: &[f32],
    bv4_row: &[f32],
    has3: bool,
    has4: bool,
    dst: &mut [f32],
) {
    const PC_NOISE_TAU: f32 = 0.0025;
    const PC_EPS: f32 = 1e-4;
    let w2 = dst.len();
    let v_zero = f32x16::zero_t(token);
    let v_one = f32x16::splat_t(token, 1.0);
    let v_tau = f32x16::splat_t(token, PC_NOISE_TAU);
    let v_eps = f32x16::splat_t(token, PC_EPS);

    let full_x = if has3 && has4 {
        w2.min(bh3_row.len() * 2).min(bh4_row.len() * 4) & !15
    } else {
        0
    };
    let mut x = 0usize;
    while x < full_x {
        let h0 = f32x16::load_t(token, bh2_row[x..x + 16].try_into().unwrap());
        let v0 = f32x16::load_t(token, bv2_row[x..x + 16].try_into().unwrap());
        let i3 = x >> 1;
        let h1 = f32x16::from_array_t(
            token,
            [
                bh3_row[i3],
                bh3_row[i3],
                bh3_row[i3 + 1],
                bh3_row[i3 + 1],
                bh3_row[i3 + 2],
                bh3_row[i3 + 2],
                bh3_row[i3 + 3],
                bh3_row[i3 + 3],
                bh3_row[i3 + 4],
                bh3_row[i3 + 4],
                bh3_row[i3 + 5],
                bh3_row[i3 + 5],
                bh3_row[i3 + 6],
                bh3_row[i3 + 6],
                bh3_row[i3 + 7],
                bh3_row[i3 + 7],
            ],
        );
        let v1 = f32x16::from_array_t(
            token,
            [
                bv3_row[i3],
                bv3_row[i3],
                bv3_row[i3 + 1],
                bv3_row[i3 + 1],
                bv3_row[i3 + 2],
                bv3_row[i3 + 2],
                bv3_row[i3 + 3],
                bv3_row[i3 + 3],
                bv3_row[i3 + 4],
                bv3_row[i3 + 4],
                bv3_row[i3 + 5],
                bv3_row[i3 + 5],
                bv3_row[i3 + 6],
                bv3_row[i3 + 6],
                bv3_row[i3 + 7],
                bv3_row[i3 + 7],
            ],
        );
        let i4 = x >> 2;
        let h2v = f32x16::from_array_t(
            token,
            [
                bh4_row[i4],
                bh4_row[i4],
                bh4_row[i4],
                bh4_row[i4],
                bh4_row[i4 + 1],
                bh4_row[i4 + 1],
                bh4_row[i4 + 1],
                bh4_row[i4 + 1],
                bh4_row[i4 + 2],
                bh4_row[i4 + 2],
                bh4_row[i4 + 2],
                bh4_row[i4 + 2],
                bh4_row[i4 + 3],
                bh4_row[i4 + 3],
                bh4_row[i4 + 3],
                bh4_row[i4 + 3],
            ],
        );
        let v2v = f32x16::from_array_t(
            token,
            [
                bv4_row[i4],
                bv4_row[i4],
                bv4_row[i4],
                bv4_row[i4],
                bv4_row[i4 + 1],
                bv4_row[i4 + 1],
                bv4_row[i4 + 1],
                bv4_row[i4 + 1],
                bv4_row[i4 + 2],
                bv4_row[i4 + 2],
                bv4_row[i4 + 2],
                bv4_row[i4 + 2],
                bv4_row[i4 + 3],
                bv4_row[i4 + 3],
                bv4_row[i4 + 3],
                bv4_row[i4 + 3],
            ],
        );
        let sh = h0 + h1 + h2v;
        let sv = v0 + v1 + v2v;
        let ah = h0.abs() + h1.abs() + h2v.abs();
        let av = v0.abs() + v1.abs() + v2v.abs();
        let coh = (sh * sh + sv * sv).sqrt();
        let tot = (ah * ah + av * av).sqrt();
        let res = ((coh - v_tau).max(v_zero) / (tot + v_eps))
            .max(v_zero)
            .min(v_one);
        res.store((&mut dst[x..x + 16]).try_into().unwrap());
        x += 16;
    }
    let w3 = bh3_row.len();
    let w4 = bh4_row.len();
    while x < w2 {
        let h0 = bh2_row[x];
        let v0 = bv2_row[x];
        let (h1, v1) = if has3 {
            let i3 = (x >> 1).min(w3 - 1);
            (bh3_row[i3], bv3_row[i3])
        } else {
            (0.0, 0.0)
        };
        let (h2v, v2v) = if has4 {
            let i4 = (x >> 2).min(w4 - 1);
            (bh4_row[i4], bv4_row[i4])
        } else {
            (0.0, 0.0)
        };
        let sh = h0 + h1 + h2v;
        let sv = v0 + v1 + v2v;
        let ah = h0.abs() + h1.abs() + h2v.abs();
        let av = v0.abs() + v1.abs() + v2v.abs();
        let coh = (sh * sh + sv * sv).sqrt();
        let tot = (ah * ah + av * av).sqrt();
        dst[x] = ((coh - PC_NOISE_TAU).max(0.0) / (tot + PC_EPS)).clamp(0.0, 1.0);
        x += 1;
    }
}

/// FFT-free multi-scale cross-scale phase congruency `PC(L2, L3, L4)` on the `L2` grid
/// (`w2 × h2`), matching `fsim_lite.rs` (`PC_NOISE_TAU = 0.0025`, `PC_EPS = 1e-4`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn compute_clean_pc_l2(
    bh2: &[f32],
    bv2: &[f32],
    w2: usize,
    h2: usize,
    bh3: &[f32],
    bv3: &[f32],
    w3: usize,
    h3: usize,
    bh4: &[f32],
    bv4: &[f32],
    w4: usize,
    h4: usize,
    pulse: Option<&dyn how_far::Pulse>,
) -> ZensimCResult<Vec<f32>> {
    let n = w2 * h2;
    if n == 0 {
        return Ok(Vec::new());
    }
    let mut pc = try_vec_f32(n, "CleanCore pc_l2")?;
    let has3 = !bh3.is_empty() && w3 > 0 && h3 > 0;
    let has4 = !bh4.is_empty() && w4 > 0 && h4 > 0;
    for y in 0..h2 {
        if y & 31 == 0 {
            check_pulse(pulse)?;
        }
        let row2 = y * w2;
        let (bh3_row, bv3_row) = if has3 {
            let row3 = (y >> 1).min(h3 - 1) * w3;
            (&bh3[row3..row3 + w3], &bv3[row3..row3 + w3])
        } else {
            (&[][..], &[][..])
        };
        let (bh4_row, bv4_row) = if has4 {
            let row4 = (y >> 2).min(h4 - 1) * w4;
            (&bh4[row4..row4 + w4], &bv4[row4..row4 + w4])
        } else {
            (&[][..], &[][..])
        };
        attuned!(
            compute_clean_pc_l2_row_impl(
                &bh2[row2..row2 + w2],
                &bv2[row2..row2 + w2],
                bh3_row,
                bv3_row,
                bh4_row,
                bv4_row,
                has3,
                has4,
                &mut pc[row2..row2 + w2],
            ),
            [_v4(cfg(avx512)), _v3, _neon, _wasm128, _scalar]
        );
    }
    Ok(pc)
}

#[derive(Default)]
struct GradFsimL2Acc {
    gm_wsum: f64,
    gm_s2: f64,
    dir_wsum: f64,
    dir_s2: f64,
    dir_s4: f64,
    ca_s4: f64,
    cb_s4: f64,
    w_tot: f64,
    f_dir_pcw: f64,
    f_dir_l4: f64,
    f_pc_l4: f64,
    f_comb_l4: f64,
    f_cha_pcw: f64,
    f_chb_pcw: f64,
    f_ref_pc_sum: f64,
    f_gm_pcw_num: f64,
    f_gm_pcw_den: f64,
}

#[attune(_*_t, +v4(cfg(avx512)), define(f32x16))]
#[allow(clippy::too_many_arguments)]
fn eval_grad_fsim_l2_row_impl(
    token: Token,
    ry_m: &[f32],
    ry_0: &[f32],
    ry_p: &[f32],
    dy_m: &[f32],
    dy_0: &[f32],
    dy_p: &[f32],
    ra_0: &[f32],
    da_0: &[f32],
    rb_0: &[f32],
    db_0: &[f32],
    rpc_0: &[f32],
    dpc_0: &[f32],
    w: usize,
    acc: &mut GradFsimL2Acc,
) {
    const SCHARR_NORM: f32 = 1.0 / 16.0;
    const FSIM_T_G: f32 = 0.0020;
    const FSIM_T_PC: f32 = 0.15;
    const FSIM_T_C: f32 = 0.0012;

    macro_rules! eval_scalar_px {
        ($x:expr) => {{
            let x: usize = $x;
            let xm = x.saturating_sub(1);
            let xp = (x + 1).min(w - 1);
            let r_gx = (3.0 * (ry_m[xp] - ry_m[xm])
                + 10.0 * (ry_0[xp] - ry_0[xm])
                + 3.0 * (ry_p[xp] - ry_p[xm]))
                * SCHARR_NORM;
            let r_gy = (3.0 * (ry_p[xm] - ry_m[xm])
                + 10.0 * (ry_p[x] - ry_m[x])
                + 3.0 * (ry_p[xp] - ry_m[xp]))
                * SCHARR_NORM;
            let d_gx = (3.0 * (dy_m[xp] - dy_m[xm])
                + 10.0 * (dy_0[xp] - dy_0[xm])
                + 3.0 * (dy_p[xp] - dy_p[xm]))
                * SCHARR_NORM;
            let d_gy = (3.0 * (dy_p[xm] - dy_m[xm])
                + 10.0 * (dy_p[x] - dy_m[x])
                + 3.0 * (dy_p[xp] - dy_m[xp]))
                * SCHARR_NORM;

            let r2 = r_gx * r_gx + r_gy * r_gy;
            let d2 = d_gx * d_gx + d_gy * d_gy;
            let gm_r = r2.sqrt();
            let gm_d = d2.sqrt();
            let dx = r_gx - d_gx;
            let dy = r_gy - d_gy;

            let egm = ((gm_r - gm_d) * (gm_r - gm_d) / (r2 + d2 + T_GRAD_L2)) as f64;
            let edir = ((0.5 * (dx * dx + dy * dy)) / (r2 + d2 + T_GRAD_L2)).min(1.0) as f64;
            let gm_max = gm_r.max(gm_d) as f64;
            let wt = gm_max + 0.015;
            acc.gm_wsum += wt * egm;
            acc.gm_s2 += egm * egm;
            acc.dir_wsum += wt * edir;
            let edir2 = edir * edir;
            acc.dir_s2 += edir2;
            acc.dir_s4 += edir2 * edir2;
            acc.w_tot += wt;

            let ra = ra_0[x];
            let da_v = da_0[x];
            let rb = rb_0[x];
            let db_v = db_0[x];
            let da = (ra - da_v) as f64;
            let db = (rb - db_v) as f64;
            let eca = (da * da) / ((ra * ra + da_v * da_v) as f64 + T_GRAD_CH as f64);
            let ecb = (db * db) / ((rb * rb + db_v * db_v) as f64 + T_GRAD_CH as f64);
            let eca2 = eca * eca;
            let ecb2 = ecb * ecb;
            acc.ca_s4 += eca2 * eca2;
            acc.cb_s4 += ecb2 * ecb2;

            let den_fg = r2 + d2 + FSIM_T_G;
            let fg_m = (((gm_r - gm_d) * (gm_r - gm_d)) / den_fg).clamp(0.0, 1.0) as f64;
            let f_vec = ((dx * dx + dy * dy) / den_fg).clamp(0.0, 2.0) as f64;
            let rpc = rpc_0[x];
            let dpc = dpc_0[x];
            let dp = rpc - dpc;
            let d_pc = ((dp * dp) / (rpc * rpc + dpc * dpc + FSIM_T_PC)).clamp(0.0, 1.0) as f64;
            let d_comb = (fg_m + d_pc - fg_m * d_pc).clamp(0.0, 1.0);
            let pcm = rpc.max(dpc) as f64;
            let w_edge = 0.25 + 0.75 * pcm;
            let ref_pc_w = 0.05 + 0.95 * (rpc as f64);

            acc.f_dir_pcw += f_vec * pcm;
            acc.f_ref_pc_sum += ref_pc_w;
            let dw = f_vec * w_edge;
            let dw2 = dw * dw;
            acc.f_dir_l4 += dw2 * dw2;
            let pw = d_pc * pcm;
            let pw2 = pw * pw;
            acc.f_pc_l4 += pw2 * pw2;
            let cw = d_comb * pcm;
            let cw2 = cw * cw;
            acc.f_comb_l4 += cw2 * cw2;

            let f_ca =
                ((da * da) / ((ra * ra + da_v * da_v) as f64 + FSIM_T_C as f64)).clamp(0.0, 2.0);
            let f_cb =
                ((db * db) / ((rb * rb + db_v * db_v) as f64 + FSIM_T_C as f64)).clamp(0.0, 2.0);
            let w_ch = 0.05 + 0.95 * pcm;
            acc.f_cha_pcw += f_ca * w_ch;
            acc.f_chb_pcw += f_cb * w_ch;
            acc.f_gm_pcw_num += fg_m * w_ch;
            acc.f_gm_pcw_den += w_ch;
        }};
    }

    eval_scalar_px!(0);

    let v_zero = f32x16::zero_t(token);
    let v_half = f32x16::splat_t(token, 0.5);
    let v_one = f32x16::splat_t(token, 1.0);
    let v_two = f32x16::splat_t(token, 2.0);
    let v_3 = f32x16::splat_t(token, 3.0);
    let v_10 = f32x16::splat_t(token, 10.0);
    let v_norm = f32x16::splat_t(token, SCHARR_NORM);
    let v_tg = f32x16::splat_t(token, T_GRAD_L2);
    let v_ftg = f32x16::splat_t(token, FSIM_T_G);
    let v_ftpc = f32x16::splat_t(token, FSIM_T_PC);

    let mut x = 1usize;
    while x + 16 < w {
        let rm_m = f32x16::load_t(token, ry_m[x - 1..x + 15].try_into().unwrap());
        let rm_0 = f32x16::load_t(token, ry_m[x..x + 16].try_into().unwrap());
        let rm_p = f32x16::load_t(token, ry_m[x + 1..x + 17].try_into().unwrap());
        let r0_m = f32x16::load_t(token, ry_0[x - 1..x + 15].try_into().unwrap());
        let r0_p = f32x16::load_t(token, ry_0[x + 1..x + 17].try_into().unwrap());
        let rp_m = f32x16::load_t(token, ry_p[x - 1..x + 15].try_into().unwrap());
        let rp_0 = f32x16::load_t(token, ry_p[x..x + 16].try_into().unwrap());
        let rp_p = f32x16::load_t(token, ry_p[x + 1..x + 17].try_into().unwrap());

        let dm_m = f32x16::load_t(token, dy_m[x - 1..x + 15].try_into().unwrap());
        let dm_0 = f32x16::load_t(token, dy_m[x..x + 16].try_into().unwrap());
        let dm_p = f32x16::load_t(token, dy_m[x + 1..x + 17].try_into().unwrap());
        let d0_m = f32x16::load_t(token, dy_0[x - 1..x + 15].try_into().unwrap());
        let d0_p = f32x16::load_t(token, dy_0[x + 1..x + 17].try_into().unwrap());
        let dp_m = f32x16::load_t(token, dy_p[x - 1..x + 15].try_into().unwrap());
        let dp_0 = f32x16::load_t(token, dy_p[x..x + 16].try_into().unwrap());
        let dp_p = f32x16::load_t(token, dy_p[x + 1..x + 17].try_into().unwrap());

        let r_gx = (v_3 * (rm_p - rm_m) + v_10 * (r0_p - r0_m) + v_3 * (rp_p - rp_m)) * v_norm;
        let r_gy = (v_3 * (rp_m - rm_m) + v_10 * (rp_0 - rm_0) + v_3 * (rp_p - rm_p)) * v_norm;
        let d_gx = (v_3 * (dm_p - dm_m) + v_10 * (d0_p - d0_m) + v_3 * (dp_p - dp_m)) * v_norm;
        let d_gy = (v_3 * (dp_m - dm_m) + v_10 * (dp_0 - dm_0) + v_3 * (dp_p - dm_p)) * v_norm;

        let r2 = r_gx * r_gx + r_gy * r_gy;
        let d2 = d_gx * d_gx + d_gy * d_gy;
        let gm_r = r2.sqrt();
        let gm_d = d2.sqrt();
        let dx = r_gx - d_gx;
        let dy = r_gy - d_gy;
        let dgm2 = (gm_r - gm_d) * (gm_r - gm_d);
        let dvec2 = dx * dx + dy * dy;

        let den_t = r2 + d2 + v_tg;
        let v_egm = (dgm2 / den_t).to_array();
        let v_edir = ((v_half * dvec2) / den_t).min(v_one).to_array();
        let v_gmmax = gm_r.max(gm_d).to_array();

        let den_fg = r2 + d2 + v_ftg;
        let v_fgm = (dgm2 / den_fg).max(v_zero).min(v_one).to_array();
        let v_fvec = (dvec2 / den_fg).max(v_zero).min(v_two).to_array();

        let rpc = f32x16::load_t(token, rpc_0[x..x + 16].try_into().unwrap());
        let dpc = f32x16::load_t(token, dpc_0[x..x + 16].try_into().unwrap());
        let dp = rpc - dpc;
        let v_dpc = ((dp * dp) / (rpc * rpc + dpc * dpc + v_ftpc))
            .max(v_zero)
            .min(v_one)
            .to_array();
        let v_pcm = rpc.max(dpc).to_array();

        for k in 0..16usize {
            let xx = x + k;
            let egm = v_egm[k] as f64;
            let edir = v_edir[k] as f64;
            let wt = v_gmmax[k] as f64 + 0.015;
            acc.gm_wsum += wt * egm;
            acc.gm_s2 += egm * egm;
            acc.dir_wsum += wt * edir;
            let edir2 = edir * edir;
            acc.dir_s2 += edir2;
            acc.dir_s4 += edir2 * edir2;
            acc.w_tot += wt;

            let ra = ra_0[xx];
            let da_v = da_0[xx];
            let rb = rb_0[xx];
            let db_v = db_0[xx];
            let da = (ra - da_v) as f64;
            let db = (rb - db_v) as f64;
            let rda2 = (ra * ra + da_v * da_v) as f64;
            let rdb2 = (rb * rb + db_v * db_v) as f64;
            let da2 = da * da;
            let db2 = db * db;
            let eca = da2 / (rda2 + T_GRAD_CH as f64);
            let ecb = db2 / (rdb2 + T_GRAD_CH as f64);
            let eca2 = eca * eca;
            let ecb2 = ecb * ecb;
            acc.ca_s4 += eca2 * eca2;
            acc.cb_s4 += ecb2 * ecb2;

            let fg_m = v_fgm[k] as f64;
            let f_vec = v_fvec[k] as f64;
            let d_pc = v_dpc[k] as f64;
            let d_comb = (fg_m + d_pc - fg_m * d_pc).clamp(0.0, 1.0);
            let pcm = v_pcm[k] as f64;
            let w_edge = 0.25 + 0.75 * pcm;
            let ref_pc_w = 0.05 + 0.95 * (rpc_0[xx] as f64);

            acc.f_dir_pcw += f_vec * pcm;
            acc.f_ref_pc_sum += ref_pc_w;
            let dw = f_vec * w_edge;
            let dw2 = dw * dw;
            acc.f_dir_l4 += dw2 * dw2;
            let pw = d_pc * pcm;
            let pw2 = pw * pw;
            acc.f_pc_l4 += pw2 * pw2;
            let cw = d_comb * pcm;
            let cw2 = cw * cw;
            acc.f_comb_l4 += cw2 * cw2;

            let f_ca = (da2 / (rda2 + FSIM_T_C as f64)).clamp(0.0, 2.0);
            let f_cb = (db2 / (rdb2 + FSIM_T_C as f64)).clamp(0.0, 2.0);
            let w_ch = 0.05 + 0.95 * pcm;
            acc.f_cha_pcw += f_ca * w_ch;
            acc.f_chb_pcw += f_cb * w_ch;
            acc.f_gm_pcw_num += fg_m * w_ch;
            acc.f_gm_pcw_den += w_ch;
        }
        x += 16;
    }

    while x < w {
        eval_scalar_px!(x);
        x += 1;
    }
}

/// Single-pass `L2` Scharr gradient (`Clean_Grad_L2`, cols `101..108`, bit-identical to `v2.2`)
/// + FFT-free cross-scale phase-congruency `Clean_Fsim_L2` (`cols 156..162`, exact `fsim_lite` math)
/// + fused `Clean_Fsim_L2_gmPcw` (`col 183`, bit-identical to `v2.6`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_clean_grad_and_fsim_l2(
    r_y: &[f32],
    d_y: &[f32],
    r_a: &[f32],
    d_a: &[f32],
    r_b: &[f32],
    d_b: &[f32],
    r_pc: &[f32],
    d_pc: &[f32],
    w: usize,
    h: usize,
    pulse: Option<&dyn how_far::Pulse>,
) -> ZensimCResult<([f32; 7], [f32; 6], f32)> {
    if w < 3 || h < 3 {
        return Ok(([0.0; 7], [0.0; 6], 0.0));
    }
    let mut acc = GradFsimL2Acc::default();
    for y in 0..h {
        if y & 31 == 0 {
            check_pulse(pulse)?;
        }
        let rm = y.saturating_sub(1) * w;
        let r0 = y * w;
        let rp = (y + 1).min(h - 1) * w;
        attuned!(
            eval_grad_fsim_l2_row_impl(
                &r_y[rm..rm + w],
                &r_y[r0..r0 + w],
                &r_y[rp..rp + w],
                &d_y[rm..rm + w],
                &d_y[r0..r0 + w],
                &d_y[rp..rp + w],
                &r_a[r0..r0 + w],
                &d_a[r0..r0 + w],
                &r_b[r0..r0 + w],
                &d_b[r0..r0 + w],
                &r_pc[r0..r0 + w],
                &d_pc[r0..r0 + w],
                w,
                &mut acc,
            ),
            [_v4(cfg(avx512)), _v3, _neon, _wasm128, _scalar]
        );
    }
    let nf = ((w * h).max(1)) as f64;
    let wt_d = acc.w_tot.max(1e-12);
    let ip = if acc.f_ref_pc_sum > 1e-12 {
        1.0 / acc.f_ref_pc_sum
    } else {
        0.0
    };
    let grad7 = [
        (acc.gm_wsum / wt_d) as f32,
        (acc.gm_s2 / nf).sqrt() as f32,
        (acc.dir_wsum / wt_d) as f32,
        (acc.dir_s2 / nf).sqrt() as f32,
        (acc.dir_s4 / nf).sqrt().sqrt() as f32,
        (acc.ca_s4 / nf).sqrt().sqrt() as f32,
        (acc.cb_s4 / nf).sqrt().sqrt() as f32,
    ];
    let fsim6 = [
        (acc.f_dir_pcw * ip).max(0.0) as f32,
        (acc.f_dir_l4 / nf).max(0.0).sqrt().sqrt() as f32,
        (acc.f_pc_l4 / nf).max(0.0).sqrt().sqrt() as f32,
        (acc.f_comb_l4 / nf).max(0.0).sqrt().sqrt() as f32,
        (acc.f_cha_pcw * ip).max(0.0) as f32,
        (acc.f_chb_pcw * ip).max(0.0) as f32,
    ];
    let fsim_l2_gm_pcw = if acc.f_gm_pcw_den > 1e-12 {
        (acc.f_gm_pcw_num / acc.f_gm_pcw_den) as f32
    } else {
        0.0
    };
    Ok((grad7, fsim6, fsim_l2_gm_pcw))
}

/// Borrowed reference coarse planes shared across oneshot and warm coarse assembly.
#[derive(Clone, Copy)]
pub(crate) struct CoarseRefPlanes<'a> {
    pub(crate) w_l2: usize,
    pub(crate) h_l2: usize,
    pub(crate) ry_l2: &'a [f32],
    pub(crate) ra_l2: &'a [f32],
    pub(crate) rb_l2: &'a [f32],
    pub(crate) r_pc_l2: &'a [f32],
    pub(crate) w3: usize,
    pub(crate) h3: usize,
    pub(crate) ry3_l: &'a [f32],
    pub(crate) ry3_h: &'a [f32],
    pub(crate) ry3_v: &'a [f32],
    pub(crate) ry3_d: &'a [f32],
    pub(crate) ra3_l: &'a [f32],
    pub(crate) rb3_l: &'a [f32],
    pub(crate) w4: usize,
    pub(crate) h4: usize,
    pub(crate) ry4_l: &'a [f32],
    pub(crate) ry4_h: &'a [f32],
    pub(crate) ry4_v: &'a [f32],
    pub(crate) ry4_d: &'a [f32],
    pub(crate) ra4_l: &'a [f32],
    pub(crate) rb4_l: &'a [f32],
    pub(crate) bin4_l2: Option<&'a Bin4L2Planes>,
}

/// Computed distorted coarse `L3/L4` planes + `d_pc_l2` reused by v2.6 extras and coarse diffmaps.
pub(crate) struct CoarseDistL3L4 {
    pub(crate) dy3_l: Vec<f32>,
    pub(crate) dy3_h: Vec<f32>,
    pub(crate) dy3_v: Vec<f32>,
    pub(crate) dy3_d: Vec<f32>,
    pub(crate) da3_l: Vec<f32>,
    pub(crate) db3_l: Vec<f32>,
    pub(crate) dy4_l: Vec<f32>,
    pub(crate) dy4_h: Vec<f32>,
    pub(crate) dy4_v: Vec<f32>,
    pub(crate) dy4_d: Vec<f32>,
    pub(crate) da4_l: Vec<f32>,
    pub(crate) db4_l: Vec<f32>,
    pub(crate) fsim_l2_gm_pcw: f32,
}

/// Single shared coarse assembly for `CleanCore v2.5` (`D = 164`) and `v2.6` base (`0..164`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn assemble_clean_core_base_coarse(
    patch_tot: &Patch16Acc,
    r: &CoarseRefPlanes<'_>,
    dy_l2: &[f32],
    dy2_h: &[f32],
    dy2_v: &[f32],
    da_l2: &[f32],
    db_l2: &[f32],
    d_bin4_l2: Option<&Bin4L2Planes>,
    pulse: Option<&dyn how_far::Pulse>,
) -> ZensimCResult<([f32; D_CLEAN], CoarseDistL3L4)> {
    let mut out = [0.0f32; D_CLEAN];
    out[..D_PATCH16].copy_from_slice(&patch_tot.finalize());
    patch_tot.write_v25_into_clean(&mut out);

    let (_, _, dy3_l, dy3_h, dy3_v, dy3_d) = haar2d_plane(dy_l2, r.w_l2, r.h_l2, pulse)?;
    let (_, _, da3_l) = haar2d_plane_ll_only(da_l2, r.w_l2, r.h_l2, pulse)?;
    let (_, _, db3_l) = haar2d_plane_ll_only(db_l2, r.w_l2, r.h_l2, pulse)?;

    let (cr3, sc3, tc3, te3, ch3, asym_l3) = eval_coarse_l3(
        r.ry3_l, r.ry3_h, r.ry3_v, r.ry3_d, &dy3_l, &dy3_h, &dy3_v, &dy3_d, r.ra3_l, &da3_l,
        r.rb3_l, &db3_l, r.w3, r.h3, pulse,
    )?;

    let (_, _, dy4_l, dy4_h, dy4_v, dy4_d) = haar2d_plane(&dy3_l, r.w3, r.h3, pulse)?;
    let (_, _, da4_l) = haar2d_plane_ll_only(&da3_l, r.w3, r.h3, pulse)?;
    let (_, _, db4_l) = haar2d_plane_ll_only(&db3_l, r.w3, r.h3, pulse)?;

    let (cr4, sc4, tc4, ch4, asym_l4_r2_4) = eval_coarse_l4(
        r.ry4_l, r.ry4_h, r.ry4_v, r.ry4_d, &dy4_l, &dy4_h, &dy4_v, &dy4_d, r.ra4_l, &da4_l,
        r.rb4_l, &db4_l, r.w4, r.h4, pulse,
    )?;

    check_pulse(pulse)?;
    let (wm4, wd4, wt4, sd4) =
        accum_ss_sim_slice_simd(r.ry4_h, r.ry4_v, r.ry4_d, &dy4_h, &dy4_v, &dy4_d);
    let n4 = (r.w4 * r.h4).max(1) as f64;
    let ss4_mag = if wt4 > 1e-12 { (wm4 / wt4) as f32 } else { 0.0 };
    let ss4_dir = if wt4 > 1e-12 { (wd4 / wt4) as f32 } else { 0.0 };
    let ss4_mean = (sd4 / n4) as f32;

    let (grad7, fsim6, fsim_l2_gm_pcw) = if let (Some(rb4), Some(db4)) = (r.bin4_l2, d_bin4_l2) {
        eval_clean_grad_and_fsim_l2(
            &rb4.y2_l, &db4.y2_l, &rb4.a2_l, &db4.a2_l, &rb4.b2_l, &db4.b2_l, &rb4.pc_l2,
            &db4.pc_l2, rb4.w2, rb4.h2, pulse,
        )?
    } else {
        let d_pc = compute_clean_pc_l2(
            dy2_h, dy2_v, r.w_l2, r.h_l2, &dy3_h, &dy3_v, r.w3, r.h3, &dy4_h, &dy4_v, r.w4, r.h4,
            pulse,
        )?;
        eval_clean_grad_and_fsim_l2(
            r.ry_l2, dy_l2, r.ra_l2, da_l2, r.rb_l2, db_l2, r.r_pc_l2, &d_pc, r.w_l2, r.h_l2, pulse,
        )?
    };

    out[66..75].copy_from_slice(&cr3);
    out[75..84].copy_from_slice(&cr4);
    out[84..93].copy_from_slice(&sc3);
    out[93..101].copy_from_slice(&sc4);
    out[101..108].copy_from_slice(&grad7);
    out[108] = tc3;
    out[109] = tc4;
    out[110] = te3;
    out[111] = ss4_mag;
    out[112] = ss4_dir;
    out[113] = ss4_mean;
    out[114..117].copy_from_slice(&ch3);
    out[117..120].copy_from_slice(&ch4);
    out[124..126].copy_from_slice(&asym_l3[0..2]);
    out[154] = asym_l3[2];
    out[155] = asym_l4_r2_4;
    out[156..162].copy_from_slice(&fsim6);

    Ok((
        out,
        CoarseDistL3L4 {
            dy3_l,
            dy3_h,
            dy3_v,
            dy3_d,
            da3_l,
            db3_l,
            dy4_l,
            dy4_h,
            dy4_v,
            dy4_d,
            da4_l,
            db4_l,
            fsim_l2_gm_pcw,
        },
    ))
}

/// Add coarse `L2`-gradient, `L3`, and `L4` masked energy contributions into `map_out`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn add_coarse_map_contributions(
    r: &CoarseRefPlanes<'_>,
    dy_l2: &[f32],
    d: &CoarseDistL3L4,
    mw: ZensimCMapWeights,
    map_out: &mut [f32],
    w: usize,
    h: usize,
    pulse: Option<&dyn how_far::Pulse>,
) -> ZensimCResult<()> {
    if map_out.is_empty() {
        return Ok(());
    }
    if mw.w_grad_l2 > 0.0 {
        let g2 = build_l2_grad_masked_grid(
            r.ry_l2,
            dy_l2,
            r.w_l2,
            r.h_l2,
            mw.w_grad_l2,
            mw.block.gd_floor,
            pulse,
        )?;
        add_bilinear_coarse_energy(&g2, r.w_l2, r.h_l2, 4, map_out, w, h, pulse)?;
    }
    if mw.w_l3_detail > 0.0 || mw.w_l3_low > 0.0 || mw.w_l3_scov > 0.0 || mw.w_l3_chroma > 0.0 {
        let g3 = build_coarse_masked_grid(
            r.ry3_l,
            r.ry3_h,
            r.ry3_v,
            r.ry3_d,
            &d.dy3_l,
            &d.dy3_h,
            &d.dy3_v,
            &d.dy3_d,
            r.ra3_l,
            &d.da3_l,
            r.rb3_l,
            &d.db3_l,
            r.w3,
            r.h3,
            mw.w_l3_detail,
            mw.w_l3_low,
            mw.w_l3_scov,
            mw.w_l3_chroma,
            mw.block.gd_floor,
            mw.block.gl_floor,
            pulse,
        )?;
        add_bilinear_coarse_energy(&g3, r.w3, r.h3, 8, map_out, w, h, pulse)?;
    }
    if mw.w_l4_detail > 0.0 || mw.w_l4_low > 0.0 || mw.w_l4_chroma > 0.0 {
        let g4 = build_coarse_masked_grid(
            r.ry4_l,
            r.ry4_h,
            r.ry4_v,
            r.ry4_d,
            &d.dy4_l,
            &d.dy4_h,
            &d.dy4_v,
            &d.dy4_d,
            r.ra4_l,
            &d.da4_l,
            r.rb4_l,
            &d.db4_l,
            r.w4,
            r.h4,
            mw.w_l4_detail,
            mw.w_l4_low,
            0.0,
            mw.w_l4_chroma,
            mw.block.gd_floor,
            mw.block.gl_floor,
            pulse,
        )?;
        add_bilinear_coarse_energy(&g4, r.w4, r.h4, 16, map_out, w, h, pulse)?;
    }
    Ok(())
}

// ============================================================================
// 4. DETERMINISTIC STRIPE-PARALLEL FULL-FRAME EXTRACTION (`D = 234`) + MAP
// ============================================================================

struct V26OneshotStripe {
    patch: Patch16Acc,
    v26_acc: v26::V26BlockAcc,
    mad_acc: crate::c::v26_mad::MadAcc,
    ref_g: [f64; 3],
    ref_ctx: v26::RefCtxAcc,
    ry_l2: Vec<f32>,
    ry2_h: Vec<f32>,
    ry2_v: Vec<f32>,
    ra_l2: Vec<f32>,
    rb_l2: Vec<f32>,
    dy_l2: Vec<f32>,
    dy2_h: Vec<f32>,
    dy2_v: Vec<f32>,
    da_l2: Vec<f32>,
    db_l2: Vec<f32>,
    r_bin4: Option<Bin4StripeRows>,
    d_bin4: Option<Bin4StripeRows>,
    map_rows: Vec<f32>,
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn assemble_clean_core_v26_coarse(
    patch_tot: &Patch16Acc,
    v26_tot: &v26::V26BlockAcc,
    mut mad_tot: crate::c::v26_mad::MadAcc,
    r: &CoarseRefPlanes<'_>,
    dy_l2: &[f32],
    dy2_h: &[f32],
    dy2_v: &[f32],
    da_l2: &[f32],
    db_l2: &[f32],
    d_bin4_l2: Option<&Bin4L2Planes>,
    map_target: Option<(&mut [f32], usize, usize, ZensimCMapWeights)>,
    plan: ModelExecPlan,
    pulse: Option<&dyn how_far::Pulse>,
) -> ZensimCResult<[f32; D_CLEAN_V26]> {
    let (base_out, dist) = assemble_clean_core_base_coarse(
        patch_tot, r, dy_l2, dy2_h, dy2_v, da_l2, db_l2, d_bin4_l2, pulse,
    )?;

    check_pulse(pulse)?;
    let mut out = [0.0f32; D_CLEAN_V26];
    out[..D_CLEAN].copy_from_slice(&base_out);
    v26::write_v26_extra_into_out(
        v26_tot,
        dist.fsim_l2_gm_pcw,
        r.ry3_l,
        r.ry3_h,
        r.ry3_v,
        r.ry3_d,
        &dist.dy3_l,
        &dist.dy3_h,
        &dist.dy3_v,
        &dist.dy3_d,
        r.ra3_l,
        &dist.da3_l,
        r.rb3_l,
        &dist.db3_l,
        r.w3,
        r.h3,
        r.ry4_l,
        r.ry4_h,
        r.ry4_v,
        r.ry4_d,
        &dist.dy4_l,
        &dist.dy4_h,
        &dist.dy4_v,
        &dist.dy4_d,
        r.ra4_l,
        &dist.da4_l,
        r.rb4_l,
        &dist.db4_l,
        r.w4,
        r.h4,
        &mut out,
        plan,
        pulse,
    )?;
    check_pulse(pulse)?;
    if (plan.mad_mask & (1 << 3)) != 0 {
        mad_tot.push_hi_level(3, r.ry3_l, &dist.dy3_l, r.w3, r.h3, None);
    }
    let mut mad24 = [0.0f32; crate::c::v26_mad::D_MAD];
    mad_tot.finalize(&mut mad24);
    out[D_CLEAN + 46..D_CLEAN_V26].copy_from_slice(&mad24);

    if let Some((map_out, w, h, mw)) = map_target {
        if let (Some(rb4), Some(db4)) = (r.bin4_l2, d_bin4_l2) {
            let mut r_map = *r;
            r_map.ry_l2 = &rb4.y2_l;
            add_coarse_map_contributions(&r_map, &db4.y2_l, &dist, mw, map_out, w, h, pulse)?;
        } else {
            add_coarse_map_contributions(r, dy_l2, &dist, mw, map_out, w, h, pulse)?;
        }
    }
    Ok(out)
}

/// Extract all `D_CLEAN_V26 = 234` `CleanFeatureCore v2.6` features using the promoted
/// `DrwCoA05OkRat25` (`DRW-CO alpha = 0.5` luma + `OKLabRat25` chroma) front-end together with
/// the 5-scalar reference-only context vector `ref_ctx` (`ref_ctx[0] == f1`).
///
/// Streams `16`-row stripes directly in parallel (zero `Vec<PreparedBlock16>` retention) and
/// guarantees `0.00e+00` bit-identical parity across `1T`, multi-threaded `rayon`, and
/// [`crate::c::prepared::ZensimCPreparedRef::extract_features_v26`].
#[cfg(any(test, feature = "training"))]
pub fn extract_clean_core_v26(
    r: ImageInput<'_>,
    d: ImageInput<'_>,
    max_threads: usize,
    pulse: Option<&dyn how_far::Pulse>,
) -> ZensimCResult<([f32; D_CLEAN_V26], [f64; D_REF_CTX])> {
    extract_clean_core_v26_in_color_space(
        r,
        d,
        CleanCoreColorSpace::DrwCoA05OkRat25,
        max_threads,
        pulse,
    )
}

/// Extract all `D_CLEAN_V26 = 234` `CleanFeatureCore v2.7` features (`DrwCoA05OkRat25` +
/// in-place half-pixel-aligned `Bin4Deriv4` on the 14 `L2` Scharr/FSIM slots, zero-halo `16×16`
/// `Patch16` untouched) together with the 5-scalar reference-only context vector `ref_ctx`.
#[cfg(feature = "training")]
pub fn extract_clean_core_v27(
    r: ImageInput<'_>,
    d: ImageInput<'_>,
    max_threads: usize,
    pulse: Option<&dyn how_far::Pulse>,
) -> ZensimCResult<([f32; D_CLEAN_V26], [f64; D_REF_CTX])> {
    extract_clean_core_v26_in_color_space_with_kernel(
        r,
        d,
        CleanCoreColorSpace::DrwCoA05OkRat25,
        CleanCoreL2Kernel::Bin4Deriv4,
        max_threads,
        pulse,
    )
}

#[doc(hidden)]
#[cfg(any(test, feature = "training"))]
pub fn extract_clean_core_v26_in_color_space(
    r: ImageInput<'_>,
    d: ImageInput<'_>,
    color_space: CleanCoreColorSpace,
    max_threads: usize,
    pulse: Option<&dyn how_far::Pulse>,
) -> ZensimCResult<([f32; D_CLEAN_V26], [f64; D_REF_CTX])> {
    extract_clean_core_v26_in_color_space_with_kernel(
        r,
        d,
        color_space,
        CleanCoreL2Kernel::Haar2x2,
        max_threads,
        pulse,
    )
}

#[cfg(any(test, feature = "training"))]
pub(crate) fn extract_clean_core_v26_in_color_space_with_kernel(
    r: ImageInput<'_>,
    d: ImageInput<'_>,
    color_space: CleanCoreColorSpace,
    l2_kernel: CleanCoreL2Kernel,
    max_threads: usize,
    pulse: Option<&dyn how_far::Pulse>,
) -> ZensimCResult<([f32; D_CLEAN_V26], [f64; D_REF_CTX])> {
    let (out, ref_ctx, _) = extract_clean_core_v26_core_in_color_space(
        r,
        d,
        color_space,
        l2_kernel,
        None,
        ModelExecPlan::FULL,
        max_threads,
        pulse,
    )?;
    Ok((out, ref_ctx))
}

/// Cold sparse zero-halo `16×16` extraction for `Patch16` models (e.g. `rdo-1`) when no coarse
/// spatial map is requested: skips all coarse `L2/L3/L4` planes, `Bin4`, and unused MAD bands,
/// producing 0-ULP bit-identical scores and maps to full-frame and warm `ZensimCPreparedRef`.
#[allow(clippy::too_many_arguments)]
fn extract_clean_core_patch16_cold(
    r: ImageInput<'_>,
    d: ImageInput<'_>,
    color_space: CleanCoreColorSpace,
    model: &ZensimCModel,
    map_weights: Option<ZensimCMapWeights>,
    max_threads: usize,
    pulse: Option<&dyn how_far::Pulse>,
) -> ZensimCResult<([f32; D_CLEAN_V26], [f64; D_REF_CTX], Vec<f32>)> {
    check_pulse(pulse)?;
    validate_image_input(r)?;
    validate_image_input(d)?;
    let (w, h) = r.dims();
    if (w, h) != d.dims() {
        return Err(whereat::at(ZensimCError::DimensionMismatch {
            expected: (w, h),
            actual: d.dims(),
        }));
    }
    if w == 0 || h == 0 {
        return Err(whereat::at(ZensimCError::InvalidInput(
            "empty image dimensions",
        )));
    }
    let nbx = w.div_ceil(16);
    let nby = h.div_ceil(16);
    let w_l2 = w.div_ceil(4);
    let l2_pair_lim = (w_l2 / 8) * 2;
    let map_coeffs = map_weights.map(|mw| mw.block);
    let plan = model.exec_plan();
    let use_v25_extra = model.uses_v25_extra();
    let use_v26_block = model.uses_v26_block();
    let mad_zh_mask = model.mad_zh_mask();
    let mad_planes = (mad_zh_mask & crate::c::v26_mad::MAD_ZH_NEEDS_PLANES) != 0;
    let has_mad = mad_zh_mask != 0;
    let need_ref_ctx = plan.need_ref_ctx;

    let mut patch_tot = Patch16Acc::default();
    let mut ref_g_tot = [0.0f64; 3];
    let mut ref_ctx_acc = v26::RefCtxAcc::default();
    let mut map_out = if map_weights.is_some() {
        try_vec_with_capacity(w * h, "CleanCore patch16 cold map_out")?
    } else {
        Vec::new()
    };

    run_stripes_batched::<StripeScratch, _, _, _>(
        nby,
        8,
        max_threads,
        pulse,
        |by, sc| {
            let y0 = by * 16;
            let rh = (h - y0).min(16);
            let n = w * rh;
            sc.ensure(w, n)?;
            let mut map_rows = if map_coeffs.is_some() {
                try_vec_f32(n, "patch16 cold map_rows")?
            } else {
                Vec::new()
            };
            convert_rows_to_color_space(
                r,
                y0,
                rh,
                &mut sc.lr[..w],
                &mut sc.lg[..w],
                &mut sc.lb[..w],
                &mut sc.ry[..n],
                &mut sc.ra[..n],
                &mut sc.rb[..n],
                color_space,
            )?;
            convert_rows_to_color_space(
                d,
                y0,
                rh,
                &mut sc.lr[..w],
                &mut sc.lg[..w],
                &mut sc.lb[..w],
                &mut sc.dy[..n],
                &mut sc.da[..n],
                &mut sc.db[..n],
                color_space,
            )?;

            let mut patch = Patch16Acc::default();
            let mut ref_g = [0.0f64; 3];
            let ref_ctx = v26::RefCtxAcc::default();
            let (mut b_ry, mut b_ra, mut b_rb) = ([0.0f32; 256], [0.0f32; 256], [0.0f32; 256]);
            let (mut b_dy, mut b_da, mut b_db) = ([0.0f32; 256], [0.0f32; 256], [0.0f32; 256]);
            let mut b_map = [0.0f32; 256];
            let mut l1_reuse = Block16L1Reuse::default();
            let mut mp_buf = v26::Block16MadPlanes::default();

            macro_rules! run_cold_sparse_stripe {
                ($v26b:expr, $mp:expr, $hm:expr) => {{
                    for bx_i in 0..nbx {
                        let bx = bx_i * 16;
                        let bw = (w - bx).min(16);
                        extract_block16_from_stripe(&sc.ry[..n], w, rh, bx, &mut b_ry);
                        extract_block16_from_stripe(&sc.ra[..n], w, rh, bx, &mut b_ra);
                        extract_block16_from_stripe(&sc.rb[..n], w, rh, bx, &mut b_rb);
                        extract_block16_from_stripe(&sc.dy[..n], w, rh, bx, &mut b_dy);
                        extract_block16_from_stripe(&sc.da[..n], w, rh, bx, &mut b_da);
                        extract_block16_from_stripe(&sc.db[..n], w, rh, bx, &mut b_db);

                        let pb = PreparedBlock16::new_with_flags(
                            &b_ry,
                            &b_ra,
                            &b_rb,
                            plan.swd_l0,
                            plan.swd_l1,
                            plan.p8_tex,
                        );
                        if need_ref_ctx {
                            ref_g[0] += pb.ref_g[0];
                            ref_g[1] += pb.ref_g[1];
                            ref_g[2] += pb.ref_g[2];
                        }
                        eval_block16_sparse_into::<$v26b, $mp, $hm>(
                            &pb,
                            &b_dy,
                            &b_da,
                            &b_db,
                            map_coeffs.map(|mc| (&mut b_map, mc)),
                            bw,
                            rh,
                            mad_zh_mask,
                            bx_i < l2_pair_lim,
                            None,
                            plan,
                            &mut patch,
                            &mut l1_reuse,
                            &mut mp_buf,
                        );
                        if map_coeffs.is_some() {
                            for ly in 0..rh {
                                let dst = ly * w + bx;
                                let src = ly * 16;
                                map_rows[dst..dst + bw].copy_from_slice(&b_map[src..src + bw]);
                            }
                        }
                    }
                }};
            }

            match (use_v26_block, mad_planes, has_mad) {
                (false, false, false) => run_cold_sparse_stripe!(false, false, false),
                (true, false, false) => run_cold_sparse_stripe!(true, false, false),
                (false, false, true) => run_cold_sparse_stripe!(false, false, true),
                (true, false, true) => run_cold_sparse_stripe!(true, false, true),
                (false, true, _) => run_cold_sparse_stripe!(false, true, true),
                (true, true, _) => run_cold_sparse_stripe!(true, true, true),
            }

            Ok((patch, ref_g, ref_ctx, map_rows))
        },
        |(p, rg, rc, smap)| {
            patch_tot.add_assign_flags(&p, use_v25_extra, use_v26_block, mad_zh_mask);
            if need_ref_ctx {
                ref_g_tot[0] += rg[0];
                ref_g_tot[1] += rg[1];
                ref_g_tot[2] += rg[2];
                ref_ctx_acc.merge(&rc);
            }
            if map_weights.is_some() {
                map_out.extend_from_slice(&smap);
            }
        },
    )?;

    let ref_ctx = if need_ref_ctx {
        let ref_f1 = ref_f1_from_g(ref_g_tot, (nbx * nby) as u64);
        ref_ctx_acc.finalize(ref_f1)
    } else {
        [1.0, 0.0, 0.0, 0.0, 0.0]
    };
    let out = patch_tot.finalize_v26_mode(use_v25_extra, use_v26_block, mad_zh_mask);
    Ok((out, ref_ctx, map_out))
}

#[allow(clippy::too_many_arguments)]
fn extract_clean_core_v26_core_in_color_space(
    r: ImageInput<'_>,
    d: ImageInput<'_>,
    color_space: CleanCoreColorSpace,
    l2_kernel: CleanCoreL2Kernel,
    map_weights: Option<ZensimCMapWeights>,
    plan: ModelExecPlan,
    max_threads: usize,
    pulse: Option<&dyn how_far::Pulse>,
) -> ZensimCResult<([f32; D_CLEAN_V26], [f64; D_REF_CTX], Vec<f32>)> {
    check_pulse(pulse)?;
    validate_image_input(r)?;
    validate_image_input(d)?;
    let (w, h) = r.dims();
    if (w, h) != d.dims() {
        return Err(whereat::at(ZensimCError::DimensionMismatch {
            expected: (w, h),
            actual: d.dims(),
        }));
    }
    if w == 0 || h == 0 {
        return Err(whereat::at(ZensimCError::InvalidInput(
            "empty image dimensions",
        )));
    }
    let nbx = w.div_ceil(16);
    let nby = h.div_ceil(16);
    let w_l1 = w.div_ceil(2);
    let w_l2 = w.div_ceil(4);
    let h_l2 = h.div_ceil(4);
    let map_coeffs = map_weights.map(|mw| mw.block);
    let use_bin4 = l2_kernel.uses_bin4();
    let bin4_hp0 = l2_kernel.hp0();

    let m2_full = w_l2 * h_l2;
    let mut patch_tot = Patch16Acc::default();
    let mut v26_tot = v26::V26BlockAcc::default();
    let mut mad_tot = crate::c::v26_mad::MadAcc::new();
    let mut ref_g_tot = [0.0f64; 3];
    let mut ref_ctx_acc = v26::RefCtxAcc::default();
    let mut ry_l2 = try_vec_with_capacity(m2_full, "v26 ry_l2")?;
    let mut ry2_h = if use_bin4 {
        Vec::new()
    } else {
        try_vec_with_capacity(m2_full, "v26 ry2_h")?
    };
    let mut ry2_v = if use_bin4 {
        Vec::new()
    } else {
        try_vec_with_capacity(m2_full, "v26 ry2_v")?
    };
    let mut ra_l2 = try_vec_with_capacity(m2_full, "v26 ra_l2")?;
    let mut rb_l2 = try_vec_with_capacity(m2_full, "v26 rb_l2")?;
    let mut dy_l2 = try_vec_with_capacity(m2_full, "v26 dy_l2")?;
    let mut dy2_h = if use_bin4 {
        Vec::new()
    } else {
        try_vec_with_capacity(m2_full, "v26 dy2_h")?
    };
    let mut dy2_v = if use_bin4 {
        Vec::new()
    } else {
        try_vec_with_capacity(m2_full, "v26 dy2_v")?
    };
    let mut da_l2 = try_vec_with_capacity(m2_full, "v26 da_l2")?;
    let mut db_l2 = try_vec_with_capacity(m2_full, "v26 db_l2")?;
    let mut map_out = if map_weights.is_some() {
        try_vec_with_capacity(w * h, "CleanCore v26 map_out")?
    } else {
        Vec::new()
    };
    let mut r_bin4_acc = if use_bin4 {
        Some(Bin4L2Accumulator::try_new(w, h, bin4_hp0)?)
    } else {
        None
    };
    let mut d_bin4_acc = if use_bin4 {
        Some(Bin4L2Accumulator::try_new(w, h, bin4_hp0)?)
    } else {
        None
    };

    run_stripes_batched::<V26StripeScratch, V26OneshotStripe, _, _>(
        nby,
        8,
        max_threads,
        pulse,
        |by, sc| {
            let y0 = by * 16;
            let rh = (h - y0).min(16);
            let n = w * rh;
            let l1_rh = rh.div_ceil(2);
            let m1 = l1_rh * w_l1;
            let l2_rh = rh.div_ceil(4);
            let m2 = l2_rh * w_l2;
            sc.ensure_v26(w, n, m1, m2)?;
            let mut s_ry_l2 = try_vec_f32(m2, "v26 stripe ry_l2")?;
            let mut s_ry2_h = if use_bin4 {
                Vec::new()
            } else {
                try_vec_f32(m2, "v26 stripe ry2_h")?
            };
            let mut s_ry2_v = if use_bin4 {
                Vec::new()
            } else {
                try_vec_f32(m2, "v26 stripe ry2_v")?
            };
            let mut s_ra_l2 = try_vec_f32(m2, "v26 stripe ra_l2")?;
            let mut s_rb_l2 = try_vec_f32(m2, "v26 stripe rb_l2")?;
            let mut s_dy_l2 = try_vec_f32(m2, "v26 stripe dy_l2")?;
            let mut s_dy2_h = if use_bin4 {
                Vec::new()
            } else {
                try_vec_f32(m2, "v26 stripe dy2_h")?
            };
            let mut s_dy2_v = if use_bin4 {
                Vec::new()
            } else {
                try_vec_f32(m2, "v26 stripe dy2_v")?
            };
            let mut s_da_l2 = try_vec_f32(m2, "v26 stripe da_l2")?;
            let mut s_db_l2 = try_vec_f32(m2, "v26 stripe db_l2")?;
            let mut map_rows = if map_coeffs.is_some() {
                try_vec_f32(n, "v26 stripe map_rows")?
            } else {
                Vec::new()
            };
            convert_rows_to_color_space(
                r,
                y0,
                rh,
                &mut sc.base.lr[..w],
                &mut sc.base.lg[..w],
                &mut sc.base.lb[..w],
                &mut sc.base.ry[..n],
                &mut sc.base.ra[..n],
                &mut sc.base.rb[..n],
                color_space,
            )?;
            convert_rows_to_color_space(
                d,
                y0,
                rh,
                &mut sc.base.lr[..w],
                &mut sc.base.lg[..w],
                &mut sc.base.lb[..w],
                &mut sc.base.dy[..n],
                &mut sc.base.da[..n],
                &mut sc.base.db[..n],
                color_space,
            )?;

            let r_bin4 = if use_bin4 {
                Some(bin4_decimate_stripe_horiz(
                    &sc.base.ry[..n],
                    &sc.base.ra[..n],
                    &sc.base.rb[..n],
                    w,
                    rh,
                    bin4_hp0,
                    &mut sc.bin4_tmp,
                )?)
            } else {
                None
            };
            let d_bin4 = if use_bin4 {
                Some(bin4_decimate_stripe_horiz(
                    &sc.base.dy[..n],
                    &sc.base.da[..n],
                    &sc.base.db[..n],
                    w,
                    rh,
                    bin4_hp0,
                    &mut sc.bin4_tmp,
                )?)
            } else {
                None
            };

            let mut patch = Patch16Acc::default();
            let mut v26_acc = v26::V26BlockAcc::default();
            let mut mad_acc = crate::c::v26_mad::MadAcc::new();
            let mut ref_g = [0.0f64; 3];
            let mut ref_ctx = v26::RefCtxAcc::default();
            let (mut b_ry, mut b_ra, mut b_rb) = ([0.0f32; 256], [0.0f32; 256], [0.0f32; 256]);
            let (mut b_dy, mut b_da, mut b_db) = ([0.0f32; 256], [0.0f32; 256], [0.0f32; 256]);
            let mut b_map = [0.0f32; 256];
            let mut l1_reuse = Block16L1Reuse::default();
            let mut l2_buf = Block16L2::default();
            let mut mp_buf = v26::Block16MadPlanes::default();
            let need_v26_call = plan.mad_needs_l1_l2_planes() || plan.v26_block;

            for bx_i in 0..nbx {
                let bx = bx_i * 16;
                extract_block16_from_stripe(&sc.base.ry[..n], w, rh, bx, &mut b_ry);
                extract_block16_from_stripe(&sc.base.ra[..n], w, rh, bx, &mut b_ra);
                extract_block16_from_stripe(&sc.base.rb[..n], w, rh, bx, &mut b_rb);
                extract_block16_from_stripe(&sc.base.dy[..n], w, rh, bx, &mut b_dy);
                extract_block16_from_stripe(&sc.base.da[..n], w, rh, bx, &mut b_da);
                extract_block16_from_stripe(&sc.base.db[..n], w, rh, bx, &mut b_db);

                let pb = PreparedBlock16::new_with_flags(
                    &b_ry,
                    &b_ra,
                    &b_rb,
                    plan.swd_l0,
                    plan.swd_l1,
                    plan.p8_tex,
                );
                if plan.need_ref_ctx {
                    ref_g[0] += pb.ref_g[0];
                    ref_g[1] += pb.ref_g[1];
                    ref_g[2] += pb.ref_g[2];
                    if plan.need_ref_ctx_extras {
                        ref_ctx.add_block(&pb);
                    }
                }

                eval_block16_prepared_into(
                    &pb,
                    &b_dy,
                    &b_da,
                    &b_db,
                    map_coeffs.map(|mc| (&mut b_map, mc)),
                    plan,
                    &mut patch,
                    if need_v26_call {
                        Some(&mut l1_reuse)
                    } else {
                        None
                    },
                    Some(&mut l2_buf),
                );
                if map_coeffs.is_some() {
                    let bw = (w - bx).min(16);
                    for ly in 0..rh {
                        let dst = ly * w + bx;
                        let src = ly * 16;
                        map_rows[dst..dst + bw].copy_from_slice(&b_map[src..src + bw]);
                    }
                }
                if plan.mad_needs_l1_l2_planes() {
                    v26::eval_block16_v26_extra_into(
                        &pb,
                        &b_dy,
                        &b_da,
                        &b_db,
                        Some(&l1_reuse),
                        Some(&mut mp_buf),
                        plan,
                        &mut v26_acc,
                    );
                    sc.scatter_mad_block_masked(
                        bx_i,
                        w_l1,
                        l1_rh,
                        w_l2,
                        l2_rh,
                        &mp_buf,
                        plan.mad_mask,
                        true,
                        true,
                    );
                } else if plan.v26_block {
                    v26::eval_block16_v26_extra_into(
                        &pb,
                        &b_dy,
                        &b_da,
                        &b_db,
                        Some(&l1_reuse),
                        None,
                        plan,
                        &mut v26_acc,
                    );
                }

                let x2_base = bx_i * 4;
                let x2_lim = (w_l2 - x2_base).min(4);
                for ly2 in 0..l2_rh {
                    let dst = ly2 * w_l2 + x2_base;
                    let src = ly2 * 4;
                    s_ry_l2[dst..dst + x2_lim].copy_from_slice(&pb.ry2_l[src..src + x2_lim]);
                    s_ra_l2[dst..dst + x2_lim].copy_from_slice(&pb.ra2_l[src..src + x2_lim]);
                    s_rb_l2[dst..dst + x2_lim].copy_from_slice(&pb.rb2_l[src..src + x2_lim]);
                    s_dy_l2[dst..dst + x2_lim].copy_from_slice(&l2_buf.dy[src..src + x2_lim]);
                    s_da_l2[dst..dst + x2_lim].copy_from_slice(&l2_buf.da[src..src + x2_lim]);
                    s_db_l2[dst..dst + x2_lim].copy_from_slice(&l2_buf.db[src..src + x2_lim]);
                    if !use_bin4 {
                        s_ry2_h[dst..dst + x2_lim].copy_from_slice(&pb.ry2_h[src..src + x2_lim]);
                        s_ry2_v[dst..dst + x2_lim].copy_from_slice(&pb.ry2_v[src..src + x2_lim]);
                        s_dy2_h[dst..dst + x2_lim].copy_from_slice(&l2_buf.dy_h[src..src + x2_lim]);
                        s_dy2_v[dst..dst + x2_lim].copy_from_slice(&l2_buf.dy_v[src..src + x2_lim]);
                    }
                }
            }

            if plan.mad_mask != 0 {
                sc.push_to_mad_acc_masked_cached(
                    &mut mad_acc,
                    w,
                    rh,
                    w_l1,
                    l1_rh,
                    w_l2,
                    l2_rh,
                    plan.mad_mask,
                    None,
                    None,
                    None,
                );
            }

            Ok(V26OneshotStripe {
                patch,
                v26_acc,
                mad_acc,
                ref_g,
                ref_ctx,
                ry_l2: s_ry_l2,
                ry2_h: s_ry2_h,
                ry2_v: s_ry2_v,
                ra_l2: s_ra_l2,
                rb_l2: s_rb_l2,
                dy_l2: s_dy_l2,
                dy2_h: s_dy2_h,
                dy2_v: s_dy2_v,
                da_l2: s_da_l2,
                db_l2: s_db_l2,
                r_bin4,
                d_bin4,
                map_rows,
            })
        },
        |st| {
            patch_tot.add_assign(&st.patch);
            v26_tot.add_assign(&st.v26_acc);
            mad_tot.merge(&st.mad_acc);
            ref_g_tot[0] += st.ref_g[0];
            ref_g_tot[1] += st.ref_g[1];
            ref_g_tot[2] += st.ref_g[2];
            ref_ctx_acc.merge(&st.ref_ctx);
            ry_l2.extend_from_slice(&st.ry_l2);
            ra_l2.extend_from_slice(&st.ra_l2);
            rb_l2.extend_from_slice(&st.rb_l2);
            dy_l2.extend_from_slice(&st.dy_l2);
            da_l2.extend_from_slice(&st.da_l2);
            db_l2.extend_from_slice(&st.db_l2);
            if !use_bin4 {
                ry2_h.extend_from_slice(&st.ry2_h);
                ry2_v.extend_from_slice(&st.ry2_v);
                dy2_h.extend_from_slice(&st.dy2_h);
                dy2_v.extend_from_slice(&st.dy2_v);
            }
            if let (Some(acc), Some(ref rb)) = (r_bin4_acc.as_mut(), st.r_bin4) {
                acc.push_stripe(rb);
            }
            if let (Some(acc), Some(ref db)) = (d_bin4_acc.as_mut(), st.d_bin4) {
                acc.push_stripe(db);
            }
            if map_weights.is_some() {
                map_out.extend_from_slice(&st.map_rows);
            }
        },
    )?;

    let ref_f1 = ref_f1_from_g(ref_g_tot, (nbx * nby) as u64);
    let ref_ctx = ref_ctx_acc.finalize(ref_f1);

    let (w3, h3, ry3_l, ry3_h, ry3_v, ry3_d) = haar2d_plane(&ry_l2, w_l2, h_l2, pulse)?;
    let (_, _, ra3_l) = haar2d_plane_ll_only(&ra_l2, w_l2, h_l2, pulse)?;
    let (_, _, rb3_l) = haar2d_plane_ll_only(&rb_l2, w_l2, h_l2, pulse)?;
    let (w4, h4, ry4_l, ry4_h, ry4_v, ry4_d) = haar2d_plane(&ry3_l, w3, h3, pulse)?;
    let (_, _, ra4_l) = haar2d_plane_ll_only(&ra3_l, w3, h3, pulse)?;
    let (_, _, rb4_l) = haar2d_plane_ll_only(&rb3_l, w3, h3, pulse)?;
    let (r_pc_l2, r_bin4_planes, d_bin4_planes) =
        if let (Some(r_acc), Some(d_acc)) = (r_bin4_acc, d_bin4_acc) {
            let r_planes = r_acc.finalize(pulse)?;
            let d_planes = d_acc.finalize(pulse)?;
            (Vec::new(), Some(r_planes), Some(d_planes))
        } else {
            let rpc = compute_clean_pc_l2(
                &ry2_h, &ry2_v, w_l2, h_l2, &ry3_h, &ry3_v, w3, h3, &ry4_h, &ry4_v, w4, h4, pulse,
            )?;
            (rpc, None, None)
        };

    let ref_planes = CoarseRefPlanes {
        w_l2,
        h_l2,
        ry_l2: &ry_l2,
        ra_l2: &ra_l2,
        rb_l2: &rb_l2,
        r_pc_l2: &r_pc_l2,
        w3,
        h3,
        ry3_l: &ry3_l,
        ry3_h: &ry3_h,
        ry3_v: &ry3_v,
        ry3_d: &ry3_d,
        ra3_l: &ra3_l,
        rb3_l: &rb3_l,
        w4,
        h4,
        ry4_l: &ry4_l,
        ry4_h: &ry4_h,
        ry4_v: &ry4_v,
        ry4_d: &ry4_d,
        ra4_l: &ra4_l,
        rb4_l: &rb4_l,
        bin4_l2: r_bin4_planes.as_ref(),
    };

    let map_target = map_weights.map(|mw| (map_out.as_mut_slice(), w, h, mw));
    let out = assemble_clean_core_v26_coarse(
        &patch_tot,
        &v26_tot,
        mad_tot,
        &ref_planes,
        &dy_l2,
        &dy2_h,
        &dy2_v,
        &da_l2,
        &db_l2,
        d_bin4_planes.as_ref(),
        map_target,
        plan,
        pulse,
    )?;
    Ok((out, ref_ctx, map_out))
}

/// Fused single-pass `CleanCore v2.6` / `v2.7` / `v2.8` (`D = 234`) extraction + optional
/// orientation-coherent masked spatial map in any `CleanCoreColorSpace` (streaming, zero
/// `PreparedBlock16` retention). Automatically takes the strict zero-halo sparse fast path for
/// `Patch16` models (e.g. `rdo-1`) when no coarse spatial map is requested.
#[allow(clippy::too_many_arguments)]
pub(crate) fn extract_clean_core_v26_with_opt_map_in_color_space(
    r: ImageInput<'_>,
    d: ImageInput<'_>,
    color_space: CleanCoreColorSpace,
    model: &ZensimCModel,
    map_weights: Option<ZensimCMapWeights>,
    max_threads: usize,
    pulse: Option<&dyn how_far::Pulse>,
) -> ZensimCResult<([f32; D_CLEAN_V26], [f64; D_REF_CTX], f64, Vec<f32>)> {
    let need_coarse = !model.is_patch16() || map_weights.is_some_and(|mw| mw.uses_coarse());
    let (feats, ref_ctx, mut map) = if !need_coarse {
        extract_clean_core_patch16_cold(r, d, color_space, model, map_weights, max_threads, pulse)?
    } else {
        extract_clean_core_v26_core_in_color_space(
            r,
            d,
            color_space,
            model.l2_kernel_internal(),
            map_weights,
            model.exec_plan(),
            max_threads,
            pulse,
        )?
    };
    let score = model.score_clean_v26_internal(&feats, Some(&ref_ctx));
    if let Some(mw) = map_weights {
        finalize_spatial_map(&mut map, score, mw.peak_gamma, pulse)?;
    }
    Ok((feats, ref_ctx, score, map))
}
