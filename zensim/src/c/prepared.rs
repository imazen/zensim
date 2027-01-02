//! Precomputed warm reference ([`ZensimCPreparedRef`]) for fast repeated scoring,
//! native masked diffmaps, and zero-halo `16×16` patch sessions.

use alloc::sync::Arc;
use alloc::vec::Vec;

use crate::c::bin4_l2::{
    Bin4L2Accumulator, Bin4L2Planes, CleanCoreL2Kernel, bin4_decimate_stripe_horiz,
};
use crate::c::block_simd::{Block16L1Reuse, PreparedBlock16, eval_block16_prepared_into};
use crate::c::color_space::CleanCoreColorSpace;
use crate::c::error::{
    ZensimCError, ZensimCResult, check_pulse, try_vec_f32, try_vec_with_capacity,
};
use crate::c::features::ref_f1_from_g;
use crate::c::input::{ImageInput, PixelFrame, convert_rows_to_color_space, validate_image_input};
use crate::c::model::{ModelExecPlan, ZensimCModel};
#[cfg(any(feature = "zenpsy", feature = "training"))]
use crate::c::patch16::ZensimCPatch16Session;
use crate::c::patch16::{Block16L2, Patch16Acc, eval_block16_sparse_into};
use crate::c::pyramid::{
    CoarseRefPlanes, StripeScratch, V26StripeScratch, assemble_clean_core_v26_coarse,
    compute_clean_pc_l2, extract_block16_from_stripe, haar2d_plane, haar2d_plane_ll_only,
    run_stripes_batched,
};
use crate::c::spatial_map::{ZensimCMapWeights, finalize_spatial_map};
use crate::c::v26::{self, D_CLEAN_V26, D_REF_CTX};

/// Precomputed warm reference for [`ZensimCModel`] (`~36 B/px` retained).
/// Eliminates redundant reference color conversion, Haar decomposition, and SWD sorting across
/// repeated evaluations, native masked diffmap generation, and zero-halo `Patch16` sessions.
#[derive(Clone)]
pub struct ZensimCPreparedRef {
    pub(crate) color_space: CleanCoreColorSpace,
    pub(crate) l2_kernel: CleanCoreL2Kernel,
    has_swd_l0: bool,
    has_swd_l1: bool,
    has_p8_std: bool,
    #[cfg(feature = "training")]
    has_ref_ctx_extras: bool,
    pub(crate) w: usize,
    pub(crate) h: usize,
    pub(crate) nbx: usize,
    pub(crate) nby: usize,
    w_l2: usize,
    h_l2: usize,
    pub(crate) ref_f1: f64,
    pub(crate) ref_ctx: [f64; D_REF_CTX],
    pub(crate) blocks: Arc<Vec<PreparedBlock16>>,
    ry_l2: Vec<f32>,
    ra_l2: Vec<f32>,
    rb_l2: Vec<f32>,
    r_pc_l2: Vec<f32>,
    w3: usize,
    h3: usize,
    ry3_l: Vec<f32>,
    ry3_h: Vec<f32>,
    ry3_v: Vec<f32>,
    ry3_d: Vec<f32>,
    ra3_l: Vec<f32>,
    rb3_l: Vec<f32>,
    w4: usize,
    h4: usize,
    ry4_l: Vec<f32>,
    ry4_h: Vec<f32>,
    ry4_v: Vec<f32>,
    ry4_d: Vec<f32>,
    ra4_l: Vec<f32>,
    rb4_l: Vec<f32>,
    bin4_l2: Option<Bin4L2Planes>,
    mad_hi_l0_theta: Vec<f32>,
    mad_lo_l1_r_stats: Vec<[f32; 3]>,
    mad_lo_l2_r_stats: Vec<[f32; 3]>,
}

impl core::fmt::Debug for ZensimCPreparedRef {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("ZensimCPreparedRef")
            .field("dims", &(self.w, self.h))
            .field("retained_bytes", &self.retained_bytes())
            .finish()
    }
}

impl ZensimCPreparedRef {
    /// Prepare and cache all reference `16×16` blocks and coarse `L2/L3/L4` reference planes
    /// in the front-end required by `model`.
    pub fn try_new_for_model(
        r: PixelFrame<'_>,
        model: &ZensimCModel,
        pulse: Option<&dyn how_far::Pulse>,
    ) -> ZensimCResult<Self> {
        let plan = model.exec_plan();
        let need_mad_l0_theta = (!model.is_patch16() && (plan.mad_mask & (1 << 0)) != 0)
            || (model.is_patch16() && (model.mad_zh_mask() & crate::c::v26_mad::MAD_ZH_HI_L0) != 0);
        let need_mad_lo_stats = !model.is_patch16() && (plan.mad_mask & ((1 << 4) | (1 << 5))) != 0;
        Self::try_new_in_color_space_with_kernel_and_flags(
            r.as_input(),
            model.color_space_internal(),
            model.l2_kernel_internal(),
            plan.swd_l0,
            plan.swd_l1,
            plan.p8_tex,
            need_mad_l0_theta,
            need_mad_lo_stats,
            plan.need_ref_ctx_extras,
            pulse,
        )
    }

    /// Prepare and cache all reference `16×16` blocks and coarse `L2/L3/L4` reference planes
    /// from a raw `ImageInput` (requires `feature = "training"`).
    #[cfg(feature = "training")]
    pub fn try_new(r: ImageInput<'_>, pulse: Option<&dyn how_far::Pulse>) -> ZensimCResult<Self> {
        Self::try_new_in_color_space(r, CleanCoreColorSpace::DrwCoA05OkRat25, pulse)
    }

    #[cfg(feature = "training")]
    pub fn try_new_in_color_space(
        r: ImageInput<'_>,
        color_space: CleanCoreColorSpace,
        pulse: Option<&dyn how_far::Pulse>,
    ) -> ZensimCResult<Self> {
        Self::try_new_in_color_space_with_kernel(r, color_space, CleanCoreL2Kernel::Haar2x2, pulse)
    }

    pub(crate) fn try_new_in_color_space_with_kernel(
        r: ImageInput<'_>,
        color_space: CleanCoreColorSpace,
        l2_kernel: CleanCoreL2Kernel,
        pulse: Option<&dyn how_far::Pulse>,
    ) -> ZensimCResult<Self> {
        Self::try_new_in_color_space_with_kernel_and_flags(
            r,
            color_space,
            l2_kernel,
            true,
            true,
            true,
            true,
            true,
            true,
            pulse,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn try_new_in_color_space_with_kernel_and_flags(
        r: ImageInput<'_>,
        color_space: CleanCoreColorSpace,
        l2_kernel: CleanCoreL2Kernel,
        need_swd_l0: bool,
        need_swd_l1: bool,
        need_p8_std: bool,
        need_mad_l0_theta: bool,
        need_mad_lo_stats: bool,
        need_ref_ctx_extras: bool,
        pulse: Option<&dyn how_far::Pulse>,
    ) -> ZensimCResult<Self> {
        check_pulse(pulse)?;
        validate_image_input(r)?;
        let (w, h) = r.dims();
        if w == 0 || h == 0 {
            return Err(whereat::at(ZensimCError::InvalidInput(
                "empty image dimensions",
            )));
        }
        let nbx = w.div_ceil(16);
        let nby = h.div_ceil(16);
        let n_blks = nbx * nby;
        let w_l1 = w.div_ceil(2);
        let h_l1 = h.div_ceil(2);
        let w_l2 = w.div_ceil(4);
        let h_l2 = h.div_ceil(4);
        let m2 = w_l2 * h_l2;
        let use_bin4 = l2_kernel.uses_bin4();
        let bin4_hp0 = l2_kernel.hp0();

        let mut blocks = try_vec_with_capacity(n_blks, "CleanCorePrepared blocks")?;
        let mut mad_hi_l0_theta = if need_mad_l0_theta {
            try_vec_with_capacity(
                w.div_ceil(8) * h.div_ceil(8),
                "CleanCorePrepared mad_l0_theta",
            )?
        } else {
            Vec::new()
        };
        let mut mad_lo_l1_r_stats = if need_mad_lo_stats {
            try_vec_with_capacity(
                w_l1.div_ceil(4) * h_l1.div_ceil(4),
                "CleanCorePrepared mad_lo_l1",
            )?
        } else {
            Vec::new()
        };
        let mut mad_lo_l2_r_stats = if need_mad_lo_stats {
            try_vec_with_capacity(
                w_l2.div_ceil(4) * h_l2.div_ceil(4),
                "CleanCorePrepared mad_lo_l2",
            )?
        } else {
            Vec::new()
        };
        let mut mad_l1_rh_buf = if need_mad_lo_stats {
            try_vec_f32(w_l1 * 8, "CleanCorePrepared mad_l1_rh")?
        } else {
            Vec::new()
        };
        let mut mad_l1_rv_buf = if need_mad_lo_stats {
            try_vec_f32(w_l1 * 8, "CleanCorePrepared mad_l1_rv")?
        } else {
            Vec::new()
        };
        let mut mad_l1_rd_buf = if need_mad_lo_stats {
            try_vec_f32(w_l1 * 8, "CleanCorePrepared mad_l1_rd")?
        } else {
            Vec::new()
        };
        let mut mad_l2_rh_buf = if need_mad_lo_stats {
            try_vec_f32(w_l2 * 4, "CleanCorePrepared mad_l2_rh")?
        } else {
            Vec::new()
        };
        let mut mad_l2_rv_buf = if need_mad_lo_stats {
            try_vec_f32(w_l2 * 4, "CleanCorePrepared mad_l2_rv")?
        } else {
            Vec::new()
        };
        let mut mad_l2_rd_buf = if need_mad_lo_stats {
            try_vec_f32(w_l2 * 4, "CleanCorePrepared mad_l2_rd")?
        } else {
            Vec::new()
        };
        let mut ry_l2 = try_vec_f32(m2, "CleanCorePrepared ry_l2")?;
        let mut ry2_h = if use_bin4 {
            Vec::new()
        } else {
            try_vec_f32(m2, "CleanCorePrepared ry2_h")?
        };
        let mut ry2_v = if use_bin4 {
            Vec::new()
        } else {
            try_vec_f32(m2, "CleanCorePrepared ry2_v")?
        };
        let mut ra_l2 = try_vec_f32(m2, "CleanCorePrepared ra_l2")?;
        let mut rb_l2 = try_vec_f32(m2, "CleanCorePrepared rb_l2")?;
        let mut bin4_acc = if use_bin4 {
            Some(Bin4L2Accumulator::try_new(w, h, bin4_hp0)?)
        } else {
            None
        };
        let mut bin4_tmp = Vec::new();

        let mut sc = StripeScratch::default();
        let mut ref_g_tot = [0.0f64; 3];
        let mut ref_ctx_acc = v26::RefCtxAcc::default();
        let (mut b_ry, mut b_ra, mut b_rb) = ([0.0f32; 256], [0.0f32; 256], [0.0f32; 256]);

        for by in 0..nby {
            check_pulse(pulse)?;
            let y0 = by * 16;
            let rh = (h - y0).min(16);
            let n = w * rh;
            sc.ensure_ref_only(w, n)?;
            let l1_rh = rh.div_ceil(2);
            let l2_y0 = by * 4;
            let l2_rh = rh.div_ceil(4);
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
            if need_mad_l0_theta {
                crate::c::v26_mad::precompute_hi_l0_theta(&sc.ry[..n], w, rh, &mut mad_hi_l0_theta);
            }
            if let Some(acc) = bin4_acc.as_mut() {
                let st = bin4_decimate_stripe_horiz(
                    &sc.ry[..n],
                    &sc.ra[..n],
                    &sc.rb[..n],
                    w,
                    rh,
                    bin4_hp0,
                    &mut bin4_tmp,
                )?;
                acc.push_stripe(&st);
            }
            let mut stripe_ref_g = [0.0f64; 3];
            let mut stripe_ref_ctx = v26::RefCtxAcc::default();
            for bx_i in 0..nbx {
                let bx = bx_i * 16;
                extract_block16_from_stripe(&sc.ry[..n], w, rh, bx, &mut b_ry);
                extract_block16_from_stripe(&sc.ra[..n], w, rh, bx, &mut b_ra);
                extract_block16_from_stripe(&sc.rb[..n], w, rh, bx, &mut b_rb);
                let pb = PreparedBlock16::new_with_flags(
                    &b_ry,
                    &b_ra,
                    &b_rb,
                    need_swd_l0,
                    need_swd_l1,
                    need_p8_std,
                );

                let x2_base = bx_i * 4;
                let x2_lim = (w_l2 - x2_base).min(4);
                for ly2 in 0..l2_rh {
                    let dst = (l2_y0 + ly2) * w_l2 + x2_base;
                    let src = ly2 * 4;
                    ry_l2[dst..dst + x2_lim].copy_from_slice(&pb.ry2_l[src..src + x2_lim]);
                    if !use_bin4 {
                        ry2_h[dst..dst + x2_lim].copy_from_slice(&pb.ry2_h[src..src + x2_lim]);
                        ry2_v[dst..dst + x2_lim].copy_from_slice(&pb.ry2_v[src..src + x2_lim]);
                    }
                    ra_l2[dst..dst + x2_lim].copy_from_slice(&pb.ra2_l[src..src + x2_lim]);
                    rb_l2[dst..dst + x2_lim].copy_from_slice(&pb.rb2_l[src..src + x2_lim]);
                }
                if need_mad_lo_stats {
                    let mut ry1_h = [0.0f32; 64];
                    let mut ry1_d = [0.0f32; 64];
                    let mut ry2_h = [0.0f32; 16];
                    let mut ry2_v = [0.0f32; 16];
                    let mut ry2_d = [0.0f32; 16];
                    v26::compute_ref_mad_lo_planes(
                        &pb, &mut ry1_h, &mut ry1_d, &mut ry2_h, &mut ry2_v, &mut ry2_d,
                    );
                    let x1_base = bx_i * 8;
                    let x1_lim = (w_l1 - x1_base).min(8);
                    for ly1 in 0..l1_rh {
                        let dst = ly1 * w_l1 + x1_base;
                        let src = ly1 * 8;
                        mad_l1_rh_buf[dst..dst + x1_lim].copy_from_slice(&ry1_h[src..src + x1_lim]);
                        mad_l1_rv_buf[dst..dst + x1_lim]
                            .copy_from_slice(&pb.ry1_h[src..src + x1_lim]);
                        mad_l1_rd_buf[dst..dst + x1_lim].copy_from_slice(&ry1_d[src..src + x1_lim]);
                    }
                    let x2_base = bx_i * 4;
                    let x2_lim = (w_l2 - x2_base).min(4);
                    for ly2 in 0..l2_rh {
                        let dst = ly2 * w_l2 + x2_base;
                        let src = ly2 * 4;
                        mad_l2_rh_buf[dst..dst + x2_lim].copy_from_slice(&ry2_h[src..src + x2_lim]);
                        mad_l2_rv_buf[dst..dst + x2_lim].copy_from_slice(&ry2_v[src..src + x2_lim]);
                        mad_l2_rd_buf[dst..dst + x2_lim].copy_from_slice(&ry2_d[src..src + x2_lim]);
                    }
                }
                stripe_ref_g[0] += pb.ref_g[0];
                stripe_ref_g[1] += pb.ref_g[1];
                stripe_ref_g[2] += pb.ref_g[2];
                if need_ref_ctx_extras {
                    stripe_ref_ctx.add_block(&pb);
                }
                blocks.push(pb);
            }
            if need_mad_lo_stats {
                let m1_s = w_l1 * l1_rh;
                let m2_s = w_l2 * l2_rh;
                crate::c::v26_mad::precompute_lo_r_stats(
                    &mad_l1_rh_buf[..m1_s],
                    &mad_l1_rv_buf[..m1_s],
                    &mad_l1_rd_buf[..m1_s],
                    w_l1,
                    l1_rh,
                    &mut mad_lo_l1_r_stats,
                );
                crate::c::v26_mad::precompute_lo_r_stats(
                    &mad_l2_rh_buf[..m2_s],
                    &mad_l2_rv_buf[..m2_s],
                    &mad_l2_rd_buf[..m2_s],
                    w_l2,
                    l2_rh,
                    &mut mad_lo_l2_r_stats,
                );
            }
            ref_g_tot[0] += stripe_ref_g[0];
            ref_g_tot[1] += stripe_ref_g[1];
            ref_g_tot[2] += stripe_ref_g[2];
            if need_ref_ctx_extras {
                ref_ctx_acc.merge(&stripe_ref_ctx);
            }
        }
        let ref_f1 = ref_f1_from_g(ref_g_tot, n_blks as u64);
        let ref_ctx = ref_ctx_acc.finalize(ref_f1);

        check_pulse(pulse)?;
        let (w3, h3, ry3_l, ry3_h, ry3_v, ry3_d) = haar2d_plane(&ry_l2, w_l2, h_l2, pulse)?;
        let (_, _, ra3_l) = haar2d_plane_ll_only(&ra_l2, w_l2, h_l2, pulse)?;
        let (_, _, rb3_l) = haar2d_plane_ll_only(&rb_l2, w_l2, h_l2, pulse)?;
        let (w4, h4, ry4_l, ry4_h, ry4_v, ry4_d) = haar2d_plane(&ry3_l, w3, h3, pulse)?;
        let (_, _, ra4_l) = haar2d_plane_ll_only(&ra3_l, w3, h3, pulse)?;
        let (_, _, rb4_l) = haar2d_plane_ll_only(&rb3_l, w3, h3, pulse)?;
        let (r_pc_l2, bin4_l2) = if let Some(acc) = bin4_acc {
            (Vec::new(), Some(acc.finalize(pulse)?))
        } else {
            let rpc = compute_clean_pc_l2(
                &ry2_h, &ry2_v, w_l2, h_l2, &ry3_h, &ry3_v, w3, h3, &ry4_h, &ry4_v, w4, h4, pulse,
            )?;
            (rpc, None)
        };

        Ok(Self {
            color_space,
            l2_kernel,
            has_swd_l0: need_swd_l0,
            has_swd_l1: need_swd_l1,
            has_p8_std: need_p8_std,
            #[cfg(feature = "training")]
            has_ref_ctx_extras: need_ref_ctx_extras,
            w,
            h,
            nbx,
            nby,
            w_l2,
            h_l2,
            ref_f1,
            ref_ctx,
            blocks: Arc::new(blocks),
            ry_l2,
            ra_l2,
            rb_l2,
            r_pc_l2,
            w3,
            h3,
            ry3_l,
            ry3_h,
            ry3_v,
            ry3_d,
            ra3_l,
            rb3_l,
            w4,
            h4,
            ry4_l,
            ry4_h,
            ry4_v,
            ry4_d,
            ra4_l,
            rb4_l,
            bin4_l2,
            mad_hi_l0_theta,
            mad_lo_l1_r_stats,
            mad_lo_l2_r_stats,
        })
    }

    /// Reference dimensions `(width, height)`.
    #[must_use]
    pub const fn dims(&self) -> (usize, usize) {
        (self.w, self.h)
    }

    /// Color front-end in which this reference was prepared (requires `feature = "training"`).
    #[cfg(feature = "training")]
    #[must_use]
    pub const fn color_space(&self) -> CleanCoreColorSpace {
        self.color_space
    }

    /// `L2` Scharr/FSIM kernel in which this reference was prepared (requires `feature = "training"`).
    #[cfg(feature = "training")]
    #[must_use]
    pub const fn l2_kernel(&self) -> CleanCoreL2Kernel {
        self.l2_kernel
    }

    /// Reference-only texture complexity scalar `f1 in (0, 1]` (requires `feature = "training"`).
    #[cfg(feature = "training")]
    #[must_use]
    pub const fn ref_f1(&self) -> f64 {
        self.ref_f1
    }

    /// 5-scalar reference-only context vector (requires `feature = "training"`).
    ///
    /// When this reference was built via [`Self::try_new_for_model`] (which skips eager
    /// `ref_ctx[1..5]` accumulation during preparation), slots `1..5` are computed on demand
    /// from the retained [`PreparedBlock16`] stripes with `0-ULP` parity against [`Self::try_new`].
    #[cfg(feature = "training")]
    #[must_use]
    pub fn ref_ctx(&self) -> [f64; D_REF_CTX] {
        if self.has_ref_ctx_extras {
            return self.ref_ctx;
        }
        let mut acc = v26::RefCtxAcc::default();
        for by in 0..self.nby {
            let mut stripe = v26::RefCtxAcc::default();
            let row_base = by * self.nbx;
            for bx in 0..self.nbx {
                stripe.add_block(&self.blocks[row_base + bx]);
            }
            acc.merge(&stripe);
        }
        acc.finalize(self.ref_f1)
    }

    /// Retained heap memory in bytes across all cached reference blocks and coarse planes.
    #[must_use]
    pub fn retained_bytes(&self) -> usize {
        let blk_bytes = self.blocks.capacity() * core::mem::size_of::<PreparedBlock16>();
        let f32_elems = self.ry_l2.capacity()
            + self.ra_l2.capacity()
            + self.rb_l2.capacity()
            + self.r_pc_l2.capacity()
            + self.ry3_l.capacity()
            + self.ry3_h.capacity()
            + self.ry3_v.capacity()
            + self.ry3_d.capacity()
            + self.ra3_l.capacity()
            + self.rb3_l.capacity()
            + self.ry4_l.capacity()
            + self.ry4_h.capacity()
            + self.ry4_v.capacity()
            + self.ry4_d.capacity()
            + self.ra4_l.capacity()
            + self.rb4_l.capacity();
        blk_bytes
            + f32_elems * 4
            + self.mad_hi_l0_theta.capacity() * 4
            + self.mad_lo_l1_r_stats.capacity() * 12
            + self.mad_lo_l2_r_stats.capacity() * 12
            + self
                .bin4_l2
                .as_ref()
                .map_or(0, Bin4L2Planes::retained_bytes)
    }

    fn coarse_ref_planes(&self) -> CoarseRefPlanes<'_> {
        CoarseRefPlanes {
            w_l2: self.w_l2,
            h_l2: self.h_l2,
            ry_l2: &self.ry_l2,
            ra_l2: &self.ra_l2,
            rb_l2: &self.rb_l2,
            r_pc_l2: &self.r_pc_l2,
            w3: self.w3,
            h3: self.h3,
            ry3_l: &self.ry3_l,
            ry3_h: &self.ry3_h,
            ry3_v: &self.ry3_v,
            ry3_d: &self.ry3_d,
            ra3_l: &self.ra3_l,
            rb3_l: &self.rb3_l,
            w4: self.w4,
            h4: self.h4,
            ry4_l: &self.ry4_l,
            ry4_h: &self.ry4_h,
            ry4_v: &self.ry4_v,
            ry4_d: &self.ry4_d,
            ra4_l: &self.ra4_l,
            rb4_l: &self.rb4_l,
            bin4_l2: self.bin4_l2.as_ref(),
        }
    }

    /// Warm scalar scoring against a pre-validated [`PixelFrame`] (`0.0` = identical, lower is
    /// better).
    pub fn score(
        &self,
        distorted: PixelFrame<'_>,
        model: &ZensimCModel,
        max_threads: usize,
        pulse: Option<&dyn how_far::Pulse>,
    ) -> ZensimCResult<f64> {
        let (_, score, _) = self.evaluate_v26_with_opt_map_internal(
            distorted.as_input(),
            model,
            None,
            max_threads,
            pulse,
        )?;
        Ok(score)
    }

    /// Warm evaluation returning `(score, map)` where `map` is the 1:1 non-negative masked
    /// spatial error density map (`mean(map) == score`).
    pub fn score_with_map(
        &self,
        distorted: PixelFrame<'_>,
        model: &ZensimCModel,
        map_weights: Option<ZensimCMapWeights>,
        max_threads: usize,
        pulse: Option<&dyn how_far::Pulse>,
    ) -> ZensimCResult<(f64, Vec<f32>)> {
        let mw = map_weights.unwrap_or_else(|| ZensimCMapWeights::from_model(model));
        let (_, score, map) = self.evaluate_v26_with_opt_map_internal(
            distorted.as_input(),
            model,
            Some(mw),
            max_threads,
            pulse,
        )?;
        Ok((score, map))
    }

    /// Warm evaluation returning `(score, optional_map)` (requires `feature = "training"`).
    #[cfg(feature = "training")]
    pub fn evaluate(
        &self,
        d: ImageInput<'_>,
        model: &ZensimCModel,
        map_weights: Option<ZensimCMapWeights>,
        max_threads: usize,
        pulse: Option<&dyn how_far::Pulse>,
    ) -> ZensimCResult<(f64, Vec<f32>)> {
        let (_, score, map) =
            self.evaluate_v26_with_opt_map_internal(d, model, map_weights, max_threads, pulse)?;
        Ok((score, map))
    }

    /// Extract all `D_CLEAN_V26 = 234` features using this warm reference
    /// (requires `feature = "training"`).
    #[cfg(feature = "training")]
    pub fn extract_features_v26(
        &self,
        d: ImageInput<'_>,
        max_threads: usize,
        pulse: Option<&dyn how_far::Pulse>,
    ) -> ZensimCResult<[f32; D_CLEAN_V26]> {
        let (out, _) = self.extract_v26_with_opt_raw_map(d, None, max_threads, pulse)?;
        Ok(out)
    }

    /// Fused single-pass evaluation + optional spatial map (requires `feature = "training"`).
    #[cfg(feature = "training")]
    pub fn evaluate_v26_with_opt_map(
        &self,
        d: ImageInput<'_>,
        model: &ZensimCModel,
        map_weights: Option<ZensimCMapWeights>,
        max_threads: usize,
        pulse: Option<&dyn how_far::Pulse>,
    ) -> ZensimCResult<([f32; D_CLEAN_V26], f64, Vec<f32>)> {
        self.evaluate_v26_with_opt_map_internal(d, model, map_weights, max_threads, pulse)
    }

    pub(crate) fn evaluate_v26_with_opt_map_internal(
        &self,
        d: ImageInput<'_>,
        model: &ZensimCModel,
        map_weights: Option<ZensimCMapWeights>,
        max_threads: usize,
        pulse: Option<&dyn how_far::Pulse>,
    ) -> ZensimCResult<([f32; D_CLEAN_V26], f64, Vec<f32>)> {
        if self.color_space != model.color_space_internal() {
            return Err(whereat::at(ZensimCError::InvalidConfig(
                "model color_space does not match ZensimCPreparedRef",
            )));
        }
        if (!model.is_patch16() || map_weights.is_some_and(|mw| mw.uses_coarse()))
            && self.l2_kernel != model.l2_kernel_internal()
        {
            return Err(whereat::at(ZensimCError::InvalidConfig(
                "model l2_kernel does not match ZensimCPreparedRef",
            )));
        }
        let need_mad = !model.is_patch16();
        let mad_zh_mask = if model.is_patch16() {
            model.mad_zh_mask()
        } else {
            0
        };
        let need_coarse = !model.is_patch16() || map_weights.is_some_and(|mw| mw.uses_coarse());
        let (out, mut map_out) = self.extract_v26_with_opt_raw_map_mode(
            d,
            map_weights,
            need_mad,
            mad_zh_mask,
            need_coarse,
            model.uses_v25_extra(),
            model.uses_v26_block(),
            model.exec_plan(),
            max_threads,
            pulse,
        )?;
        let sc = model.score_clean_v26_internal(&out, Some(&self.ref_ctx));
        if let Some(mw) = map_weights {
            finalize_spatial_map(&mut map_out, sc, mw.peak_gamma, pulse)?;
        }
        Ok((out, sc, map_out))
    }

    #[cfg(any(test, feature = "training"))]
    pub(crate) fn extract_v26_with_opt_raw_map(
        &self,
        d: ImageInput<'_>,
        map_weights: Option<ZensimCMapWeights>,
        max_threads: usize,
        pulse: Option<&dyn how_far::Pulse>,
    ) -> ZensimCResult<([f32; D_CLEAN_V26], Vec<f32>)> {
        self.extract_v26_with_opt_raw_map_mode(
            d,
            map_weights,
            true,
            0,
            true,
            true,
            true,
            ModelExecPlan::FULL,
            max_threads,
            pulse,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn extract_v26_with_opt_raw_map_mode(
        &self,
        d: ImageInput<'_>,
        map_weights: Option<ZensimCMapWeights>,
        need_mad: bool,
        mad_zh_mask: u8,
        need_coarse: bool,
        use_v25_extra: bool,
        use_v26_block: bool,
        plan: ModelExecPlan,
        max_threads: usize,
        pulse: Option<&dyn how_far::Pulse>,
    ) -> ZensimCResult<([f32; D_CLEAN_V26], Vec<f32>)> {
        check_pulse(pulse)?;
        validate_image_input(d)?;
        let (w, h) = (self.w, self.h);
        if d.dims() != (w, h) {
            return Err(whereat::at(ZensimCError::DimensionMismatch {
                expected: (w, h),
                actual: d.dims(),
            }));
        }
        let nbx = self.nbx;
        let nby = self.nby;
        let w_l1 = w.div_ceil(2);
        let w_l2 = self.w_l2;
        let map_coeffs = map_weights.map(|mw| mw.block);
        let use_bin4 = need_coarse && self.bin4_l2.is_some();
        let bin4_hp0 = self.l2_kernel.hp0();

        let m2_full = if need_coarse {
            self.w_l2 * self.h_l2
        } else {
            0
        };
        let mut patch_tot = Patch16Acc::default();
        let mut v26_tot = v26::V26BlockAcc::default();
        let mut mad_tot = crate::c::v26_mad::MadAcc::new();
        let mut mad_zh_tot = crate::c::v26_mad::MadZhAcc::default();
        let mut dy_l2 = try_vec_with_capacity(m2_full, "warm v26 dy_l2")?;
        let mut dy2_h = if !need_coarse || use_bin4 {
            Vec::new()
        } else {
            try_vec_with_capacity(m2_full, "warm v26 dy2_h")?
        };
        let mut dy2_v = if !need_coarse || use_bin4 {
            Vec::new()
        } else {
            try_vec_with_capacity(m2_full, "warm v26 dy2_v")?
        };
        let mut da_l2 = try_vec_with_capacity(m2_full, "warm v26 da_l2")?;
        let mut db_l2 = try_vec_with_capacity(m2_full, "warm v26 db_l2")?;
        let mut map_out = if map_weights.is_some() {
            try_vec_with_capacity(w * h, "CleanCore v26 map_out")?
        } else {
            Vec::new()
        };
        let mut d_bin4_acc = if use_bin4 {
            Some(Bin4L2Accumulator::try_new(w, h, bin4_hp0)?)
        } else {
            None
        };

        run_stripes_batched::<V26StripeScratch, _, _, _>(
            nby,
            8,
            max_threads,
            pulse,
            |by, sc| {
                let y0 = by * 16;
                let rh = (h - y0).min(16);
                let n = w * rh;
                let l1_rh = rh.div_ceil(2);
                let m1 = if need_mad { l1_rh * w_l1 } else { 0 };
                let l2_rh = rh.div_ceil(4);
                let m2_mad = if need_mad { l2_rh * w_l2 } else { 0 };
                let m2 = if need_coarse { l2_rh * w_l2 } else { 0 };
                sc.ensure_v26(w, n, m1, m2_mad)?;
                let mut s_dy_l2 = try_vec_f32(m2, "warm v26 dy_l2")?;
                let mut s_dy2_h = if !need_coarse || use_bin4 {
                    Vec::new()
                } else {
                    try_vec_f32(m2, "warm v26 dy2_h")?
                };
                let mut s_dy2_v = if !need_coarse || use_bin4 {
                    Vec::new()
                } else {
                    try_vec_f32(m2, "warm v26 dy2_v")?
                };
                let mut s_da_l2 = try_vec_f32(m2, "warm v26 da_l2")?;
                let mut s_db_l2 = try_vec_f32(m2, "warm v26 db_l2")?;
                let mut map_rows = if map_coeffs.is_some() {
                    try_vec_f32(n, "warm v26 map_rows")?
                } else {
                    Vec::new()
                };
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
                    self.color_space,
                )?;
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
                let mut mad_zh_acc = crate::c::v26_mad::MadZhAcc::default();
                let (mut b_dy, mut b_da, mut b_db) = ([0.0f32; 256], [0.0f32; 256], [0.0f32; 256]);
                let mut b_map = [0.0f32; 256];
                let mut l1_reuse = Block16L1Reuse::default();
                let mut l2_buf = Block16L2::default();
                let mut mp_buf = v26::Block16MadPlanes::default();

                let need_pb_rebuild = (plan.swd_l0 && !self.has_swd_l0)
                    || (plan.swd_l1 && !self.has_swd_l1)
                    || (plan.p8_tex && !self.has_p8_std);
                if !need_coarse && !need_mad {
                    // Const-generic monomorphized sparse zero-halo stripe loop: dead feature
                    // branches are compiled out across the entire `0..nbx` block sweep.
                    let mad_planes = (mad_zh_mask & crate::c::v26_mad::MAD_ZH_NEEDS_PLANES) != 0;
                    let has_mad = mad_zh_mask != 0;
                    let l2_pair_lim = (w_l2 / 8) * 2;
                    let ntw0 = w.div_ceil(8);
                    let has_l0_theta = !self.mad_hi_l0_theta.is_empty();
                    let l0_th_y0 = by * 2;
                    let l0_th_rows = rh.div_ceil(8);
                    macro_rules! run_sparse_stripe {
                        ($v26b:expr, $mp:expr, $hm:expr) => {{
                            for bx_i in 0..nbx {
                                let bx = bx_i * 16;
                                extract_block16_from_stripe(&sc.base.dy[..n], w, rh, bx, &mut b_dy);
                                extract_block16_from_stripe(&sc.base.da[..n], w, rh, bx, &mut b_da);
                                extract_block16_from_stripe(&sc.base.db[..n], w, rh, bx, &mut b_db);
                                let pb_cached = &self.blocks[by * nbx + bx_i];
                                let pb_rebuilt;
                                let pb = if need_pb_rebuild {
                                    pb_rebuilt = PreparedBlock16::new_with_flags(
                                        &pb_cached.ry0,
                                        &pb_cached.ra0,
                                        &pb_cached.rb0,
                                        plan.swd_l0,
                                        plan.swd_l1,
                                        plan.p8_tex,
                                    );
                                    &pb_rebuilt
                                } else {
                                    pb_cached
                                };
                                let bw = (w - bx).min(16);
                                let mut blk_th = [0.0f32; 4];
                                let precomp_th = if $hm && has_l0_theta {
                                    let t_cols = bw.div_ceil(8);
                                    let tx0 = bx_i * 2;
                                    let mut k = 0usize;
                                    for dy in 0..l0_th_rows {
                                        let row = (l0_th_y0 + dy) * ntw0 + tx0;
                                        for dx in 0..t_cols {
                                            blk_th[k] = self.mad_hi_l0_theta[row + dx];
                                            k += 1;
                                        }
                                    }
                                    Some(&blk_th[..k])
                                } else {
                                    None
                                };
                                eval_block16_sparse_into::<$v26b, $mp, $hm>(
                                    pb,
                                    &b_dy,
                                    &b_da,
                                    &b_db,
                                    map_coeffs.map(|mc| (&mut b_map, mc)),
                                    bw,
                                    rh,
                                    mad_zh_mask,
                                    bx_i < l2_pair_lim,
                                    precomp_th,
                                    plan,
                                    &mut patch,
                                    &mut l1_reuse,
                                    &mut mp_buf,
                                );
                                if map_coeffs.is_some() {
                                    for ly in 0..rh {
                                        let dst = ly * w + bx;
                                        let src = ly * 16;
                                        map_rows[dst..dst + bw]
                                            .copy_from_slice(&b_map[src..src + bw]);
                                    }
                                }
                            }
                        }};
                    }
                    match (use_v26_block, mad_planes, has_mad) {
                        (false, false, false) => run_sparse_stripe!(false, false, false),
                        (true, false, false) => run_sparse_stripe!(true, false, false),
                        (false, false, true) => run_sparse_stripe!(false, false, true),
                        (true, false, true) => run_sparse_stripe!(true, false, true),
                        (false, true, _) => run_sparse_stripe!(false, true, true),
                        (true, true, _) => run_sparse_stripe!(true, true, true),
                    }
                    v26_acc = patch.v26;
                    mad_zh_acc = core::mem::take(&mut patch.mad_zh);
                } else {
                    let need_v26_call = if need_mad {
                        plan.mad_needs_l1_l2_planes() || plan.v26_block
                    } else {
                        (mad_zh_mask & crate::c::v26_mad::MAD_ZH_NEEDS_PLANES) != 0 || use_v26_block
                    };
                    for bx_i in 0..nbx {
                        let bx = bx_i * 16;
                        extract_block16_from_stripe(&sc.base.dy[..n], w, rh, bx, &mut b_dy);
                        extract_block16_from_stripe(&sc.base.da[..n], w, rh, bx, &mut b_da);
                        extract_block16_from_stripe(&sc.base.db[..n], w, rh, bx, &mut b_db);
                        let pb_cached = &self.blocks[by * nbx + bx_i];
                        let pb_rebuilt;
                        let pb = if need_pb_rebuild {
                            pb_rebuilt = PreparedBlock16::new_with_flags(
                                &pb_cached.ry0,
                                &pb_cached.ra0,
                                &pb_cached.rb0,
                                plan.swd_l0,
                                plan.swd_l1,
                                plan.p8_tex,
                            );
                            &pb_rebuilt
                        } else {
                            pb_cached
                        };
                        eval_block16_prepared_into(
                            pb,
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
                            if need_coarse { Some(&mut l2_buf) } else { None },
                        );
                        if map_coeffs.is_some() {
                            let bw = (w - bx).min(16);
                            for ly in 0..rh {
                                let dst = ly * w + bx;
                                let src = ly * 16;
                                map_rows[dst..dst + bw].copy_from_slice(&b_map[src..src + bw]);
                            }
                        }
                        if need_mad {
                            if plan.mad_needs_l1_l2_planes() {
                                v26::eval_block16_v26_extra_into(
                                    pb,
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
                                    self.mad_lo_l1_r_stats.is_empty(),
                                    self.mad_lo_l2_r_stats.is_empty(),
                                );
                            } else if plan.v26_block {
                                v26::eval_block16_v26_extra_into(
                                    pb,
                                    &b_dy,
                                    &b_da,
                                    &b_db,
                                    Some(&l1_reuse),
                                    None,
                                    plan,
                                    &mut v26_acc,
                                );
                            }
                            if (plan.mad_mask & (1 << 0)) != 0 {
                                let x0_lim = (w - bx).min(16);
                                for ly in 0..rh {
                                    sc.base.ry[ly * w + bx..ly * w + bx + x0_lim]
                                        .copy_from_slice(&pb.ry0[ly * 16..ly * 16 + x0_lim]);
                                }
                            }
                        } else if (mad_zh_mask & crate::c::v26_mad::MAD_ZH_NEEDS_PLANES) != 0 {
                            if use_v26_block {
                                v26::eval_block16_v26_extra_into(
                                    pb,
                                    &b_dy,
                                    &b_da,
                                    &b_db,
                                    Some(&l1_reuse),
                                    Some(&mut mp_buf),
                                    plan,
                                    &mut v26_acc,
                                );
                            } else {
                                let mut tmp_v26 = v26::V26BlockAcc::default();
                                v26::eval_block16_v26_extra_into(
                                    pb,
                                    &b_dy,
                                    &b_da,
                                    &b_db,
                                    Some(&l1_reuse),
                                    Some(&mut mp_buf),
                                    plan,
                                    &mut tmp_v26,
                                );
                            }
                            let bw = (w - bx).min(16);
                            mad_zh_acc.push_block16(
                                &pb.ry0,
                                &b_dy,
                                Some(&mp_buf),
                                bw,
                                rh,
                                mad_zh_mask,
                                bx_i < (w_l2 / 8) * 2,
                                None,
                            );
                        } else {
                            if use_v26_block {
                                v26::eval_block16_v26_extra_into(
                                    pb,
                                    &b_dy,
                                    &b_da,
                                    &b_db,
                                    Some(&l1_reuse),
                                    None,
                                    plan,
                                    &mut v26_acc,
                                );
                            }
                            if mad_zh_mask != 0 {
                                let bw = (w - bx).min(16);
                                mad_zh_acc.push_block16(
                                    &pb.ry0,
                                    &b_dy,
                                    None,
                                    bw,
                                    rh,
                                    mad_zh_mask,
                                    bx_i < (w_l2 / 8) * 2,
                                    None,
                                );
                            }
                        }

                        if need_coarse {
                            let x2_base = bx_i * 4;
                            let x2_lim = (w_l2 - x2_base).min(4);
                            for ly2 in 0..l2_rh {
                                let dst = ly2 * w_l2 + x2_base;
                                let src = ly2 * 4;
                                s_dy_l2[dst..dst + x2_lim]
                                    .copy_from_slice(&l2_buf.dy[src..src + x2_lim]);
                                s_da_l2[dst..dst + x2_lim]
                                    .copy_from_slice(&l2_buf.da[src..src + x2_lim]);
                                s_db_l2[dst..dst + x2_lim]
                                    .copy_from_slice(&l2_buf.db[src..src + x2_lim]);
                                if !use_bin4 {
                                    s_dy2_h[dst..dst + x2_lim]
                                        .copy_from_slice(&l2_buf.dy_h[src..src + x2_lim]);
                                    s_dy2_v[dst..dst + x2_lim]
                                        .copy_from_slice(&l2_buf.dy_v[src..src + x2_lim]);
                                }
                            }
                        }
                    }
                }

                if need_mad && plan.mad_mask != 0 {
                    let theta_l0 = if !self.mad_hi_l0_theta.is_empty() {
                        let ntw0 = w.div_ceil(8);
                        let s0 = (by * 2) * ntw0;
                        let e0 = (by * 2 + rh.div_ceil(8)) * ntw0;
                        Some(&self.mad_hi_l0_theta[s0..e0])
                    } else {
                        None
                    };
                    let lo_l1 = if !self.mad_lo_l1_r_stats.is_empty() {
                        let ntw1 = w_l1.div_ceil(4);
                        let s1 = (by * 2) * ntw1;
                        let e1 = (by * 2 + l1_rh.div_ceil(4)) * ntw1;
                        Some(&self.mad_lo_l1_r_stats[s1..e1])
                    } else {
                        None
                    };
                    let lo_l2 = if !self.mad_lo_l2_r_stats.is_empty() {
                        let ntw2 = w_l2.div_ceil(4);
                        let s2 = by * ntw2;
                        let e2 = (by + l2_rh.div_ceil(4)) * ntw2;
                        Some(&self.mad_lo_l2_r_stats[s2..e2])
                    } else {
                        None
                    };
                    sc.push_to_mad_acc_masked_cached(
                        &mut mad_acc,
                        w,
                        rh,
                        w_l1,
                        l1_rh,
                        w_l2,
                        l2_rh,
                        plan.mad_mask,
                        theta_l0,
                        lo_l1,
                        lo_l2,
                    );
                }

                Ok((
                    patch, v26_acc, mad_acc, mad_zh_acc, s_dy_l2, s_dy2_h, s_dy2_v, s_da_l2,
                    s_db_l2, d_bin4, map_rows,
                ))
            },
            |(p, v26_s, mad_s, mad_zh_s, sy, syh, syv, sa, sb, d_b4, smap)| {
                patch_tot.add_assign(&p);
                v26_tot.add_assign(&v26_s);
                if need_mad {
                    mad_tot.merge(&mad_s);
                }
                if mad_zh_mask != 0 {
                    mad_zh_tot.add_assign_masked(&mad_zh_s, mad_zh_mask);
                }
                if need_coarse {
                    dy_l2.extend_from_slice(&sy);
                    da_l2.extend_from_slice(&sa);
                    db_l2.extend_from_slice(&sb);
                    if !use_bin4 {
                        dy2_h.extend_from_slice(&syh);
                        dy2_v.extend_from_slice(&syv);
                    }
                    if let (Some(acc), Some(ref db)) = (d_bin4_acc.as_mut(), d_b4) {
                        acc.push_stripe(db);
                    }
                }
                if map_weights.is_some() {
                    map_out.extend_from_slice(&smap);
                }
            },
        )?;

        if !need_coarse && !need_mad {
            patch_tot.v26 = v26_tot;
            patch_tot.mad_zh = mad_zh_tot;
            let out = patch_tot.finalize_v26_mode(use_v25_extra, use_v26_block, mad_zh_mask);
            return Ok((out, map_out));
        }

        let d_bin4_planes = match d_bin4_acc {
            Some(acc) => Some(acc.finalize(pulse)?),
            None => None,
        };
        let ref_planes = self.coarse_ref_planes();
        let map_target = map_weights.map(|mw| (map_out.as_mut_slice(), w, h, mw));
        let mut out = assemble_clean_core_v26_coarse(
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
        if !need_mad && mad_zh_mask != 0 {
            mad_zh_tot.write_into_v26(&mut out, mad_zh_mask);
        }
        Ok((out, map_out))
    }

    /// Evaluate decoupled `D_rdo` Lagrangian marginal sensitivity weights
    /// `w_b = (e_b / mean_e_act) / (m_b / mean_m_act + eps)` on a `block_size × block_size` grid.
    ///
    /// - Strips the outer psychometric link `ψ` and `alpha_f1` unconditionally via
    ///   [`ZensimCModel::to_rdo_core`] so RDO weights are strictly invariant to JND calibration.
    /// - Computes squared perceptual error energy `e(x, y) = d(x, y)^2` (`peak_gamma = 2.0`) and
    ///   per-block perceptual luma MSE `m_b = mean((Y_ref - Y_dist)^2)` using the cached
    ///   `PreparedBlock16` reference luma (`0` extra retained bytes; works natively on SDR sRGB,
    ///   Display P3, and HDR PQ16).
    /// - Validates `block_size >= 1` and finite `eps >= 1e-6`, returning
    ///   [`ZensimCError::InvalidConfig`] otherwise (preventing `f32` overflow on tiny `eps`).
    /// - Returns `(d_rdo_score, weights, grid_w, grid_h)` with `weights.len() == grid_w * grid_h`.
    ///   Identical frames return `(0.0, vec![0.0; grid_w * grid_h], grid_w, grid_h)`.
    /// - If visible distortion exists (`d_rdo_score > 0`, `e_b >= e_floor`) but luma MSE is
    ///   negligible everywhere (for example pure chroma-only distortion), falls back to
    ///   unit-mean perceptual energy weights `w_b = e_b / mean_e_pos` rather than returning zeros.
    #[cfg(feature = "training")]
    #[allow(clippy::too_many_arguments)]
    pub fn evaluate_marginal_weights(
        &self,
        d: ImageInput<'_>,
        model: &ZensimCModel,
        block_size: usize,
        eps: f64,
        max_threads: usize,
        pulse: Option<&dyn how_far::Pulse>,
    ) -> ZensimCResult<(f64, Vec<f32>, usize, usize)> {
        check_pulse(pulse)?;
        if block_size == 0 {
            return Err(whereat::at(ZensimCError::InvalidConfig(
                "evaluate_marginal_weights requires block_size >= 1",
            )));
        }
        if !eps.is_finite() || eps < 1e-6 {
            return Err(whereat::at(ZensimCError::InvalidConfig(
                "evaluate_marginal_weights requires finite eps >= 1e-6",
            )));
        }
        validate_image_input(d)?;
        let (w, h) = (self.w, self.h);
        if d.dims() != (w, h) {
            return Err(whereat::at(ZensimCError::DimensionMismatch {
                expected: (w, h),
                actual: d.dims(),
            }));
        }
        let rdo = model.to_rdo_core();
        let mw = ZensimCMapWeights::from_model(&rdo).with_peak_gamma(2.0);
        let (_, sc, e_map) =
            self.evaluate_v26_with_opt_map(d, &rdo, Some(mw), max_threads, pulse)?;

        let bs = block_size;
        let gw = w.div_ceil(bs);
        let gh = h.div_ceil(bs);
        let nb = gw * gh;
        let mut weights = try_vec_f32(nb, "CleanCore marginal weights")?;
        if !sc.is_finite() || sc <= 0.0 || e_map.len() != w * h {
            return Ok((0.0, weights, gw, gh));
        }

        let eps_safe = eps;

        let mut e_blk = try_vec_with_capacity::<f64>(nb, "CleanCore marginal e_blk")?;
        e_blk.resize(nb, 0.0);
        let mut m_blk = try_vec_with_capacity::<f64>(nb, "CleanCore marginal m_blk")?;
        m_blk.resize(nb, 0.0);
        let mut cnt = try_vec_with_capacity::<u64>(nb, "CleanCore marginal cnt")?;
        cnt.resize(nb, 0);

        // Stream 16-row strips to compute per-block perceptual luma MSE against cached PreparedBlock16::ry0.
        let strip_px = w.checked_mul(h.min(16)).ok_or_else(|| {
            whereat::at(ZensimCError::AllocationFailed("marginal strip overflow"))
        })?;
        let mut lr = try_vec_f32(w, "marginal lr")?;
        let mut lg = try_vec_f32(w, "marginal lg")?;
        let mut lb = try_vec_f32(w, "marginal lb")?;
        let mut dy = try_vec_f32(strip_px, "marginal dy")?;
        let mut da = try_vec_f32(strip_px, "marginal da")?;
        let mut db = try_vec_f32(strip_px, "marginal db")?;

        for by16 in 0..self.nby {
            check_pulse(pulse)?;
            let y0 = by16 * 16;
            let rh = (h - y0).min(16);
            let n_px = w * rh;
            convert_rows_to_color_space(
                d,
                y0,
                rh,
                &mut lr[..w],
                &mut lg[..w],
                &mut lb[..w],
                &mut dy[..n_px],
                &mut da[..n_px],
                &mut db[..n_px],
                self.color_space,
            )?;
            let blk_row = by16 * self.nbx;
            for r in 0..rh {
                let y = y0 + r;
                let g_by = y / bs;
                let e_row = &e_map[y * w..y * w + w];
                let d_row = &dy[r * w..r * w + w];
                for bx16 in 0..self.nbx {
                    let ref_y_row = &self.blocks[blk_row + bx16].ry0[r * 16..r * 16 + 16];
                    let x0 = bx16 * 16;
                    let rw = (w - x0).min(16);
                    for c in 0..rw {
                        let x = x0 + c;
                        let bi = g_by * gw + (x / bs);
                        let ev = f64::from(e_row[x].max(0.0));
                        let diff = f64::from(ref_y_row[c]) - f64::from(d_row[c]);
                        e_blk[bi] += ev;
                        m_blk[bi] += diff * diff;
                        cnt[bi] += 1;
                    }
                }
            }
        }

        let mut pos_e_sum = 0.0f64;
        let mut pos_e_cnt = 0usize;
        for i in 0..nb {
            if cnt[i] > 0 {
                let inv = 1.0 / (cnt[i] as f64);
                e_blk[i] *= inv;
                m_blk[i] *= inv;
                if e_blk[i] > 0.0 {
                    pos_e_sum += e_blk[i];
                    pos_e_cnt += 1;
                }
            }
        }
        if pos_e_cnt == 0 {
            return Ok((sc, weights, gw, gh));
        }

        let e_floor = (pos_e_sum / (pos_e_cnt as f64) * 1e-4).max(1e-12);
        let m_floor = 1e-10;
        let mut sum_e = 0.0f64;
        let mut sum_m = 0.0f64;
        let mut n_act = 0usize;
        let mut sum_e_pos = 0.0f64;
        let mut n_pos = 0usize;
        for i in 0..nb {
            if e_blk[i] >= e_floor {
                sum_e_pos += e_blk[i];
                n_pos += 1;
                if m_blk[i] >= m_floor {
                    sum_e += e_blk[i];
                    sum_m += m_blk[i];
                    n_act += 1;
                }
            }
        }
        if n_act == 0 {
            // Visible distortion with negligible luma MSE (e.g. chroma-only distortion):
            // normalize cleanly by perceptual energy alone so weights remain positive and unit-mean.
            if n_pos > 0 {
                let mean_e_pos = (sum_e_pos / (n_pos as f64)).max(1e-12);
                for i in 0..nb {
                    if e_blk[i] >= e_floor {
                        let wf = (e_blk[i] / mean_e_pos) as f32;
                        weights[i] = if wf.is_finite() && wf > 0.0 { wf } else { 0.0 };
                    }
                }
            }
            return Ok((sc, weights, gw, gh));
        }
        let mean_e = (sum_e / (n_act as f64)).max(1e-12);
        let mean_m = (sum_m / (n_act as f64)).max(1e-12);
        for i in 0..nb {
            if e_blk[i] >= e_floor {
                let en = e_blk[i] / mean_e;
                let mn = m_blk[i] / mean_m;
                let wf = (en / (mn + eps_safe)) as f32;
                weights[i] = if wf.is_finite() && wf > 0.0 { wf } else { 0.0 };
            }
        }
        Ok((sc, weights, gw, gh))
    }

    /// Start a zero-halo `16×16` [`ZensimCPatch16Session`] tuned for `model`
    /// (requires `feature = "training"`).
    #[cfg(feature = "training")]
    pub fn start_patch16_session_for_model(
        &self,
        baseline: ImageInput<'_>,
        model: &ZensimCModel,
    ) -> ZensimCResult<ZensimCPatch16Session> {
        self.start_patch16_session_for_model_with_pulse(baseline, model, None)
    }

    #[cfg(any(feature = "zenpsy", feature = "training"))]
    pub(crate) fn start_patch16_session_for_model_with_pulse(
        &self,
        baseline: ImageInput<'_>,
        model: &ZensimCModel,
        pulse: Option<&dyn how_far::Pulse>,
    ) -> ZensimCResult<ZensimCPatch16Session> {
        if self.color_space != model.color_space_internal() {
            return Err(whereat::at(ZensimCError::InvalidConfig(
                "patch16 model color_space does not match ZensimCPreparedRef",
            )));
        }
        ZensimCPatch16Session::try_from_prepared_with_flags(
            self,
            baseline,
            model.uses_v25_extra(),
            model.uses_v26_block(),
            model.mad_zh_mask(),
            pulse,
        )
    }
}
