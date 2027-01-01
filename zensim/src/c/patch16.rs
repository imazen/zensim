//! Strict zero-halo `16×16` accumulator (`Patch16Acc`) and incremental [`ZensimCPatch16Session`].

use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;

use crate::c::block_simd::{
    Block16L1Reuse, PreparedBlock16, eval_block16_prepared_into,
    eval_block16_prepared_with_opt_map_mode,
};
use crate::c::color_space::CleanCoreColorSpace;
use crate::c::error::{ZensimCError, ZensimCResult, check_pulse, try_vec_with_capacity};
use crate::c::features::{D_CLEAN, D_PATCH16};
use crate::c::input::{
    ImageInput, convert_rows_to_color_space, validate_image_finite, validate_image_input,
};
use crate::c::model::ModelExecPlan;
use crate::c::prepared::ZensimCPreparedRef;
use crate::c::pyramid::{StripeScratch, extract_block16_from_stripe};
use crate::c::v26::{
    Block16MadPlanes, D_CLEAN_V26, V26BlockAcc, eval_block16_v26_extra,
    eval_block16_v26_extra_into, eval_block16_v26_extra_only,
};
use crate::c::v26_mad::{MAD_ZH_NEEDS_PLANES, MadZhAcc};

#[derive(Clone, Default)]
pub(crate) struct Patch16Acc {
    pub(crate) n_blocks: u64,
    pub(crate) y_l0_l1: f64,
    pub(crate) y_l0_l2: f64,
    pub(crate) y_l1_l2: f64,
    pub(crate) y_l2_l2: f64,
    pub(crate) y_p8_l2: f64,
    pub(crate) y_p8_l4: f64,
    pub(crate) y_p16_l4: f64,
    pub(crate) cr_l1: [f64; 8],
    pub(crate) cr_l2: [f64; 8],
    pub(crate) sc_l1: [f64; 9],
    pub(crate) sc_l2: [f64; 7],
    pub(crate) tc_l1: f64,
    pub(crate) tc_l2: f64,
    pub(crate) te_l1_num: f64,
    pub(crate) te_l1_den: f64,
    pub(crate) te_l2_num: f64,
    pub(crate) te_l2_den: f64,
    pub(crate) ss_l1_wm: f64,
    pub(crate) ss_l1_wd: f64,
    pub(crate) ss_l1_wt: f64,
    pub(crate) ss_l2_wm: f64,
    pub(crate) ss_l2_wd: f64,
    pub(crate) ss_l2_wt: f64,
    pub(crate) ss_l3_sd: f64,
    pub(crate) ss_l3_wd: f64,
    pub(crate) ss_l3_wt: f64,
    pub(crate) ch_l0_a4: f64,
    pub(crate) ch_l0_b4: f64,
    pub(crate) ch_l1_a2: f64,
    pub(crate) ch_l1_b2: f64,
    pub(crate) ch_l1_cr4: f64,
    pub(crate) ch_l2_cr2: f64,
    pub(crate) ch_l2_cr4: f64,
    pub(crate) ch_p16_a2: f64,
    pub(crate) ch_p16_b2: f64,
    pub(crate) ch_p16_v2: f64,
    pub(crate) swd_y_l0_w1_2: f64,
    pub(crate) swd_y_l1_shp4: f64,
    pub(crate) swd_a_l1_shpm4: f64,
    pub(crate) swd_b_l1_shpm4: f64,
    pub(crate) mad_l1_dsig2: f64,
    pub(crate) mad_l1_comb4: f64,
    pub(crate) mad_l2_comb4: f64,
    pub(crate) asym_loss_l1_1: f64,
    pub(crate) asym_loss_l1_2: f64,
    pub(crate) asym_loss_l2_1: f64,
    pub(crate) asym_loss_l2_2: f64,
    // v2.5 zero-halo additions (30 features: 11 ActPool L1..L4, 7 FlatCh L2..L4, 10 AsymLoss L0..L4, 2 Patch8)
    pub(crate) act_l1_w: f64,
    pub(crate) act_l1_rl2: f64,
    pub(crate) act_l1_y4: f64,
    pub(crate) act_l2_w: f64,
    pub(crate) act_l2_rl2: f64,
    pub(crate) act_l2_y2: f64,
    pub(crate) act_l2_c2: f64,
    pub(crate) act_l3_w: f64,
    pub(crate) act_l3_rl2: f64,
    pub(crate) act_l3_y4: f64,
    pub(crate) act_l3_c2: f64,
    pub(crate) act_l4_w: f64,
    pub(crate) act_l4_rl2: f64,
    pub(crate) act_l4_y4: f64,
    pub(crate) act_l4_c2: f64,
    pub(crate) flat_l2_a2: f64,
    pub(crate) flat_l2_b2: f64,
    pub(crate) flat_l2_b4: f64,
    pub(crate) flat_l3_a2: f64,
    pub(crate) flat_l3_b4: f64,
    pub(crate) flat_l4_a2: f64,
    pub(crate) flat_l4_b2: f64,
    pub(crate) asym_loss_l0_hv_4: f64,
    pub(crate) asym_loss_l0_iso_r1_4: f64,
    pub(crate) asym_loss_l1_unm_hv_2: f64,
    pub(crate) asym_loss_l1_unm_d_2: f64,
    pub(crate) asym_loss_l1_r2_4: f64,
    pub(crate) asym_loss_l2_unm_hv_2: f64,
    pub(crate) asym_loss_l2_unm_d_2: f64,
    pub(crate) asym_loss_l2_r2_4: f64,
    pub(crate) asym_loss_l3_unm_d_4: f64,
    pub(crate) asym_loss_l4_unm_d_4: f64,
    pub(crate) p8_tex_w: f64,
    pub(crate) p8_tex_loss4: f64,
    pub(crate) p8_ch_mean4: f64,
    pub(crate) v26: V26BlockAcc,
    pub(crate) mad_zh: MadZhAcc,
}

impl Patch16Acc {
    pub(crate) fn add_assign(&mut self, o: &Self) {
        self.add_assign_flags(o, true, false, 0);
    }

    pub(crate) fn add_assign_flags(
        &mut self,
        o: &Self,
        v25_extra: bool,
        v26_block: bool,
        mad_zh_mask: u8,
    ) {
        self.n_blocks += o.n_blocks;
        self.y_l0_l1 += o.y_l0_l1;
        self.y_l0_l2 += o.y_l0_l2;
        self.y_l1_l2 += o.y_l1_l2;
        self.y_l2_l2 += o.y_l2_l2;
        self.y_p8_l2 += o.y_p8_l2;
        self.y_p8_l4 += o.y_p8_l4;
        self.y_p16_l4 += o.y_p16_l4;
        for i in 0..8 {
            self.cr_l1[i] += o.cr_l1[i];
            self.cr_l2[i] += o.cr_l2[i];
        }
        for i in 0..9 {
            self.sc_l1[i] += o.sc_l1[i];
        }
        for i in 0..7 {
            self.sc_l2[i] += o.sc_l2[i];
        }
        self.tc_l1 += o.tc_l1;
        self.tc_l2 += o.tc_l2;
        self.te_l1_num += o.te_l1_num;
        self.te_l1_den += o.te_l1_den;
        self.te_l2_num += o.te_l2_num;
        self.te_l2_den += o.te_l2_den;
        self.ss_l1_wm += o.ss_l1_wm;
        self.ss_l1_wd += o.ss_l1_wd;
        self.ss_l1_wt += o.ss_l1_wt;
        self.ss_l2_wm += o.ss_l2_wm;
        self.ss_l2_wd += o.ss_l2_wd;
        self.ss_l2_wt += o.ss_l2_wt;
        self.ss_l3_sd += o.ss_l3_sd;
        self.ss_l3_wd += o.ss_l3_wd;
        self.ss_l3_wt += o.ss_l3_wt;
        self.ch_l0_a4 += o.ch_l0_a4;
        self.ch_l0_b4 += o.ch_l0_b4;
        self.ch_l1_a2 += o.ch_l1_a2;
        self.ch_l1_b2 += o.ch_l1_b2;
        self.ch_l1_cr4 += o.ch_l1_cr4;
        self.ch_l2_cr2 += o.ch_l2_cr2;
        self.ch_l2_cr4 += o.ch_l2_cr4;
        self.ch_p16_a2 += o.ch_p16_a2;
        self.ch_p16_b2 += o.ch_p16_b2;
        self.ch_p16_v2 += o.ch_p16_v2;
        self.swd_y_l0_w1_2 += o.swd_y_l0_w1_2;
        self.swd_y_l1_shp4 += o.swd_y_l1_shp4;
        self.swd_a_l1_shpm4 += o.swd_a_l1_shpm4;
        self.swd_b_l1_shpm4 += o.swd_b_l1_shpm4;
        self.mad_l1_dsig2 += o.mad_l1_dsig2;
        self.mad_l1_comb4 += o.mad_l1_comb4;
        self.mad_l2_comb4 += o.mad_l2_comb4;
        self.asym_loss_l1_1 += o.asym_loss_l1_1;
        self.asym_loss_l1_2 += o.asym_loss_l1_2;
        self.asym_loss_l2_1 += o.asym_loss_l2_1;
        self.asym_loss_l2_2 += o.asym_loss_l2_2;
        if v26_block {
            self.v26.add_assign(&o.v26);
        }
        if mad_zh_mask != 0 {
            self.mad_zh.add_assign_masked(&o.mad_zh, mad_zh_mask);
        }
        if !v25_extra {
            return;
        }
        self.act_l1_w += o.act_l1_w;
        self.act_l1_rl2 += o.act_l1_rl2;
        self.act_l1_y4 += o.act_l1_y4;
        self.act_l2_w += o.act_l2_w;
        self.act_l2_rl2 += o.act_l2_rl2;
        self.act_l2_y2 += o.act_l2_y2;
        self.act_l2_c2 += o.act_l2_c2;
        self.act_l3_w += o.act_l3_w;
        self.act_l3_rl2 += o.act_l3_rl2;
        self.act_l3_y4 += o.act_l3_y4;
        self.act_l3_c2 += o.act_l3_c2;
        self.act_l4_w += o.act_l4_w;
        self.act_l4_rl2 += o.act_l4_rl2;
        self.act_l4_y4 += o.act_l4_y4;
        self.act_l4_c2 += o.act_l4_c2;
        self.flat_l2_a2 += o.flat_l2_a2;
        self.flat_l2_b2 += o.flat_l2_b2;
        self.flat_l2_b4 += o.flat_l2_b4;
        self.flat_l3_a2 += o.flat_l3_a2;
        self.flat_l3_b4 += o.flat_l3_b4;
        self.flat_l4_a2 += o.flat_l4_a2;
        self.flat_l4_b2 += o.flat_l4_b2;
        self.asym_loss_l0_hv_4 += o.asym_loss_l0_hv_4;
        self.asym_loss_l0_iso_r1_4 += o.asym_loss_l0_iso_r1_4;
        self.asym_loss_l1_unm_hv_2 += o.asym_loss_l1_unm_hv_2;
        self.asym_loss_l1_unm_d_2 += o.asym_loss_l1_unm_d_2;
        self.asym_loss_l1_r2_4 += o.asym_loss_l1_r2_4;
        self.asym_loss_l2_unm_hv_2 += o.asym_loss_l2_unm_hv_2;
        self.asym_loss_l2_unm_d_2 += o.asym_loss_l2_unm_d_2;
        self.asym_loss_l2_r2_4 += o.asym_loss_l2_r2_4;
        self.asym_loss_l3_unm_d_4 += o.asym_loss_l3_unm_d_4;
        self.asym_loss_l4_unm_d_4 += o.asym_loss_l4_unm_d_4;
        self.p8_tex_w += o.p8_tex_w;
        self.p8_tex_loss4 += o.p8_tex_loss4;
        self.p8_ch_mean4 += o.p8_ch_mean4;
    }

    pub(crate) fn finalize(&self) -> [f32; D_PATCH16] {
        let nb = self.n_blocks.max(1) as f64;
        let n0 = nb * 256.0;
        let n1 = nb * 64.0;
        let n2 = nb * 16.0;
        let n3 = nb * 4.0;
        let nt0 = nb * 16.0;
        let nt1 = nb * 4.0;
        let nt2 = nb;

        let l2 = |s: f64, cnt: f64| (s.max(0.0) / cnt).sqrt() as f32;
        let l4 = |s: f64, cnt: f64| (s.max(0.0) / cnt).sqrt().sqrt() as f32;
        let mean = |s: f64, cnt: f64| (s.max(0.0) / cnt) as f32;
        let ratio = |num: f64, den: f64| {
            if den > 1e-12 {
                (num.max(0.0) / den) as f32
            } else {
                0.0
            }
        };

        let mut f = [0.0f32; D_PATCH16];
        f[0] = mean(self.y_l0_l1, n0);
        f[1] = l2(self.y_l0_l2, n0);
        f[2] = l2(self.y_l1_l2, n1);
        f[3] = l2(self.y_l2_l2, n2);
        f[4] = l2(self.y_p8_l2, n3);
        f[5] = l4(self.y_p8_l4, n3);
        f[6] = l4(self.y_p16_l4, nb);

        for (base, arr, cnt) in [(7usize, &self.cr_l1, n1), (15usize, &self.cr_l2, n2)] {
            f[base] = l2(arr[0], cnt);
            f[base + 1] = l2(arr[1], cnt);
            f[base + 2] = l2(arr[2], cnt);
            f[base + 3] = l4(arr[3], cnt);
            f[base + 4] = l2(arr[4], cnt);
            f[base + 5] = l2(arr[5], cnt);
            f[base + 6] = l2(arr[6], cnt);
            f[base + 7] = l2(arr[7], cnt);
        }

        f[23] = mean(self.sc_l1[0], nt1);
        f[24] = l2(self.sc_l1[1], nt1);
        f[25] = l4(self.sc_l1[2], nt1);
        f[26] = mean(self.sc_l1[3], nt1 * 2.0);
        f[27] = l2(self.sc_l1[4], nt1 * 2.0);
        f[28] = l4(self.sc_l1[5], nt1 * 2.0);
        f[29] = l4(self.sc_l1[6], nt1 * 2.0);
        f[30] = l2(self.sc_l1[7], nt1);
        f[31] = l4(self.sc_l1[8], nt1);

        f[32] = mean(self.sc_l2[0], nt2);
        f[33] = l2(self.sc_l2[1], nt2);
        f[34] = mean(self.sc_l2[2], nt2 * 2.0);
        f[35] = l2(self.sc_l2[3], nt2 * 2.0);
        f[36] = l4(self.sc_l2[4], nt2 * 2.0);
        f[37] = l4(self.sc_l2[5], nt2 * 2.0);
        f[38] = l2(self.sc_l2[6], nt2);

        f[39] = mean(self.tc_l1, nt1);
        f[40] = mean(self.tc_l2, nt2);
        f[41] = ratio(self.te_l1_num, self.te_l1_den);
        f[42] = ratio(self.te_l2_num, self.te_l2_den);

        f[43] = ratio(self.ss_l1_wm, self.ss_l1_wt);
        f[44] = ratio(self.ss_l1_wd, self.ss_l1_wt);
        f[45] = ratio(self.ss_l2_wm, self.ss_l2_wt);
        f[46] = ratio(self.ss_l2_wd, self.ss_l2_wt);
        f[47] = mean(self.ss_l3_sd, n3);
        f[48] = ratio(self.ss_l3_wd, self.ss_l3_wt);

        f[49] = l4(self.ch_l0_a4, n0);
        f[50] = l4(self.ch_l0_b4, n0);
        f[51] = l2(self.ch_l1_a2, n1);
        f[52] = l2(self.ch_l1_b2, n1);
        f[53] = l4(self.ch_l1_cr4, n1);
        f[54] = l2(self.ch_l2_cr2, n2);
        f[55] = l4(self.ch_l2_cr4, n2);
        f[56] = l2(self.ch_p16_a2, nb);
        f[57] = l2(self.ch_p16_b2, nb);
        f[58] = l2(self.ch_p16_v2, nb);

        f[59] = l2(self.swd_y_l0_w1_2, nt0);
        f[60] = l4(self.swd_y_l1_shp4, nt1);
        f[61] = l4(self.swd_a_l1_shpm4, nt1);
        f[62] = l4(self.swd_b_l1_shpm4, nt1);
        f[63] = l2(self.mad_l1_dsig2, nt1);
        f[64] = l4(self.mad_l1_comb4, nt1);
        f[65] = l4(self.mad_l2_comb4, nt2);

        f
    }

    /// Finalize the 10 strict zero-halo `v2.3` features (`AsymLoss L1/L2` + 6 `GlareY L1/L2`).
    pub(crate) fn finalize_v23_extra(&self) -> [f32; 10] {
        let nb = self.n_blocks.max(1) as f64;
        let n1 = nb * 64.0;
        let n2 = nb * 16.0;
        let l2 = |s: f64, cnt: f64| (s.max(0.0) / cnt).sqrt() as f32;
        let mean = |s: f64, cnt: f64| (s.max(0.0) / cnt) as f32;
        [
            mean(self.asym_loss_l1_1, n1),
            l2(self.asym_loss_l1_2, n1),
            mean(self.asym_loss_l2_1, n2),
            l2(self.asym_loss_l2_2, n2),
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
        ]
    }

    /// Finalize all 30 v2.5 zero-halo additions beyond `0..66` + `120..124`:
    /// `[0..11]` ActPool L1..L4, `[11..18]` FlatCh L2..L4, `[18..28]` AsymLoss L0..L4, `[28..30]` Patch8.
    pub(crate) fn finalize_v25_extra(&self) -> [f32; 30] {
        let nb = self.n_blocks.max(1) as f64;
        let n1 = nb * 64.0;
        let n2 = nb * 16.0;
        let n3 = nb * 4.0;
        let n4 = nb;
        let l2 = |s: f64, cnt: f64| (s.max(0.0) / cnt).sqrt() as f32;
        let l4 = |s: f64, cnt: f64| (s.max(0.0) / cnt).sqrt().sqrt() as f32;
        let wl2 = |v: f64, wt: f64| {
            if wt > 1e-12 {
                (v.max(0.0) / wt).sqrt() as f32
            } else {
                0.0
            }
        };
        let wl4 = |v: f64, wt: f64| {
            if wt > 1e-12 {
                (v.max(0.0) / wt).sqrt().sqrt() as f32
            } else {
                0.0
            }
        };
        [
            wl2(self.act_l1_rl2, self.act_l1_w),
            wl4(self.act_l1_y4, self.act_l1_w),
            wl2(self.act_l2_rl2, self.act_l2_w),
            wl2(self.act_l2_y2, self.act_l2_w),
            wl2(self.act_l2_c2, self.act_l2_w),
            wl2(self.act_l3_rl2, self.act_l3_w),
            wl4(self.act_l3_y4, self.act_l3_w),
            wl2(self.act_l3_c2, self.act_l3_w),
            wl2(self.act_l4_rl2, self.act_l4_w),
            wl4(self.act_l4_y4, self.act_l4_w),
            wl2(self.act_l4_c2, self.act_l4_w),
            l2(self.flat_l2_a2, n2),
            l2(self.flat_l2_b2, n2),
            l4(self.flat_l2_b4, n2),
            l2(self.flat_l3_a2, n3),
            l4(self.flat_l3_b4, n3),
            l2(self.flat_l4_a2, n4),
            l2(self.flat_l4_b2, n4),
            l4(self.asym_loss_l0_hv_4, n1),
            l4(self.asym_loss_l0_iso_r1_4, n1),
            l2(self.asym_loss_l1_unm_hv_2, n1),
            l2(self.asym_loss_l1_unm_d_2, n1),
            l4(self.asym_loss_l1_r2_4, n1),
            l2(self.asym_loss_l2_unm_hv_2, n2),
            l2(self.asym_loss_l2_unm_d_2, n2),
            l4(self.asym_loss_l2_r2_4, n2),
            l4(self.asym_loss_l3_unm_d_4, n3),
            l4(self.asym_loss_l4_unm_d_4, n4),
            wl4(self.p8_tex_loss4, self.p8_tex_w),
            l4(self.p8_ch_mean4, n3),
        ]
    }

    /// Finalize strict zero-halo features directly into canonical `D_CLEAN_V26 = 234` layout
    /// (`0..66`, `120..124`, optional `v2.5` extras `126..154`+`162..164`, optional 25
    /// block-local `V26BlockAcc` slots in `164..210`, and optional zero-halo MAD slots in
    /// `210..222` + `226..234`), bit-identical to full-frame `v2.6`/`v2.7`.
    pub(crate) fn finalize_v26_mode(
        &self,
        v25_extra: bool,
        v26_block: bool,
        mad_zh_mask: u8,
    ) -> [f32; D_CLEAN_V26] {
        let mut out = [0.0f32; D_CLEAN_V26];
        out[..D_PATCH16].copy_from_slice(&self.finalize());
        let ex23 = self.finalize_v23_extra();
        out[120..124].copy_from_slice(&ex23[0..4]);
        if v25_extra {
            let ex25 = self.finalize_v25_extra();
            out[126..137].copy_from_slice(&ex25[0..11]);
            out[137..144].copy_from_slice(&ex25[11..18]);
            out[144..154].copy_from_slice(&ex25[18..28]);
            out[162..164].copy_from_slice(&ex25[28..30]);
        }
        if v26_block {
            self.v26.write_block_features_into(&mut out);
        }
        if mad_zh_mask != 0 {
            self.mad_zh.write_into_v26(&mut out, mad_zh_mask);
        }
        out
    }

    pub(crate) fn write_v25_into_clean(&self, out: &mut [f32; D_CLEAN]) {
        let ex23 = self.finalize_v23_extra();
        out[120..124].copy_from_slice(&ex23[0..4]);
        let ex25 = self.finalize_v25_extra();
        out[126..137].copy_from_slice(&ex25[0..11]);
        out[137..144].copy_from_slice(&ex25[11..18]);
        out[144..154].copy_from_slice(&ex25[18..28]);
        out[162..164].copy_from_slice(&ex25[28..30]);
    }
}

#[derive(Default)]
pub(crate) struct Block16L2 {
    pub(crate) dy: [f32; 16],
    pub(crate) dy_h: [f32; 16],
    pub(crate) dy_v: [f32; 16],
    pub(crate) da: [f32; 16],
    pub(crate) db: [f32; 16],
}

// ============================================================================
// 3. COARSE L3/L4 + BOUNDED L2 SCHARR ADDITIONS (`54f`, cols 66..120)
// ============================================================================

#[allow(clippy::too_many_arguments)]
#[derive(Clone)]
pub(crate) struct StagedBlockUpdate {
    idx: usize,
    dy: [f32; 256],
    da: [f32; 256],
    db: [f32; 256],
    acc: Patch16Acc,
}

/// Pre-evaluated candidate patch ready to be installed into a [`ZensimCPatch16Session`]
/// only if the caller decides to keep it.
#[cfg(feature = "zenpsy")]
pub(crate) struct PreparedRegionPatch {
    updates: Vec<StagedBlockUpdate>,
    pub(crate) next_total: Patch16Acc,
}

const TREE_RADIX: usize = 16;

fn build_reduction_tree(
    leaves: &[Patch16Acc],
    use_v25_extra: bool,
    use_v26_block: bool,
    mad_zh_mask: u8,
) -> ZensimCResult<(Vec<Vec<Patch16Acc>>, Patch16Acc)> {
    if leaves.is_empty() {
        return Ok((Vec::new(), Patch16Acc::default()));
    }
    if leaves.len() == 1 {
        return Ok((Vec::new(), leaves[0].clone()));
    }
    let mut levels: Vec<Vec<Patch16Acc>> = Vec::new();
    let mut cur: &[Patch16Acc] = leaves;
    loop {
        let n_parents = cur.len().div_ceil(TREE_RADIX);
        let mut next = try_vec_with_capacity(n_parents, "CleanPatch16 tree")?;
        for p in 0..n_parents {
            let start = p * TREE_RADIX;
            let end = (start + TREE_RADIX).min(cur.len());
            let mut acc = Patch16Acc::default();
            for c in &cur[start..end] {
                acc.add_assign_flags(c, use_v25_extra, use_v26_block, mad_zh_mask);
            }
            next.push(acc);
        }
        levels.push(next);
        if n_parents == 1 {
            break;
        }
        cur = levels.last().unwrap().as_slice();
    }
    let total = levels.last().unwrap()[0].clone();
    Ok((levels, total))
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub(crate) fn eval_block16_sparse_into<
    const V26B: bool,
    const MAD_PLANES: bool,
    const HAS_MAD: bool,
>(
    pb: &PreparedBlock16,
    b_dy: &[f32; 256],
    b_da: &[f32; 256],
    b_db: &[f32; 256],
    out_map_block: Option<(&mut [f32; 256], crate::c::block_simd::Block16MapCoeffs)>,
    bw: usize,
    bh: usize,
    mad_zh_mask: u8,
    l2_pair: bool,
    precomp_l0_theta: Option<&[f32]>,
    plan: ModelExecPlan,
    acc: &mut Patch16Acc,
    l1_buf: &mut Block16L1Reuse,
    mp_buf: &mut Block16MadPlanes,
) {
    let need_l1 = V26B || MAD_PLANES;
    eval_block16_prepared_into(
        pb,
        b_dy,
        b_da,
        b_db,
        out_map_block,
        plan,
        acc,
        if need_l1 { Some(l1_buf) } else { None },
        None,
    );
    if MAD_PLANES {
        if V26B {
            eval_block16_v26_extra_into(
                pb,
                b_dy,
                b_da,
                b_db,
                Some(l1_buf),
                Some(mp_buf),
                plan,
                &mut acc.v26,
            );
        } else {
            let mut tmp_v26 = V26BlockAcc::default();
            eval_block16_v26_extra_into(
                pb,
                b_dy,
                b_da,
                b_db,
                Some(l1_buf),
                Some(mp_buf),
                plan,
                &mut tmp_v26,
            );
        }
        acc.mad_zh.push_block16(
            &pb.ry0,
            b_dy,
            Some(&*mp_buf),
            bw,
            bh,
            mad_zh_mask,
            l2_pair,
            precomp_l0_theta,
        );
    } else {
        if V26B {
            eval_block16_v26_extra_into(
                pb,
                b_dy,
                b_da,
                b_db,
                Some(l1_buf),
                None,
                plan,
                &mut acc.v26,
            );
        }
        if HAS_MAD {
            acc.mad_zh.push_block16(
                &pb.ry0,
                b_dy,
                None,
                bw,
                bh,
                mad_zh_mask,
                l2_pair,
                precomp_l0_theta,
            );
        }
    }
}

/// Const-generic zero-halo `16×16` block evaluator monomorphized over the executed sparse feature
/// subset (`V25X`, `V26B`, `MAD_PLANES`, `HAS_MAD`) so dead branches are eliminated at compile time.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub(crate) fn eval_block16_sparse_const<
    const V25X: bool,
    const V26B: bool,
    const MAD_PLANES: bool,
    const HAS_MAD: bool,
>(
    pb: &PreparedBlock16,
    b_dy: &[f32; 256],
    b_da: &[f32; 256],
    b_db: &[f32; 256],
    out_map_block: Option<(&mut [f32; 256], crate::c::block_simd::Block16MapCoeffs)>,
    bw: usize,
    bh: usize,
    mad_zh_mask: u8,
    l2_pair: bool,
) -> Patch16Acc {
    let (mut acc, _) =
        eval_block16_prepared_with_opt_map_mode(pb, b_dy, b_da, b_db, out_map_block, V25X);
    if MAD_PLANES {
        let (v26, mp) = eval_block16_v26_extra(pb, b_dy, b_da, b_db);
        if V26B {
            acc.v26 = v26;
        }
        acc.mad_zh
            .push_block16(&pb.ry0, b_dy, Some(&mp), bw, bh, mad_zh_mask, l2_pair, None);
    } else {
        if V26B {
            acc.v26 = eval_block16_v26_extra_only(pb, b_dy, b_da, b_db);
        }
        if HAS_MAD {
            acc.mad_zh
                .push_block16(&pb.ry0, b_dy, None, bw, bh, mad_zh_mask, l2_pair, None);
        }
    }
    acc
}

/// Dispatch a single `16×16` zero-halo block to its monomorphized const-generic sparse kernel.
#[allow(clippy::too_many_arguments)]
#[inline]
fn eval_block16_session_acc(
    pb: &PreparedBlock16,
    b_dy: &[f32; 256],
    b_da: &[f32; 256],
    b_db: &[f32; 256],
    bw: usize,
    bh: usize,
    use_v25_extra: bool,
    use_v26_block: bool,
    mad_zh_mask: u8,
    l2_pair: bool,
) -> Patch16Acc {
    let mad_planes = (mad_zh_mask & MAD_ZH_NEEDS_PLANES) != 0;
    let has_mad = mad_zh_mask != 0;
    match (use_v25_extra, use_v26_block, mad_planes, has_mad) {
        (false, false, false, false) => eval_block16_sparse_const::<false, false, false, false>(
            pb, b_dy, b_da, b_db, None, bw, bh, 0, l2_pair,
        ),
        (false, true, false, false) => eval_block16_sparse_const::<false, true, false, false>(
            pb, b_dy, b_da, b_db, None, bw, bh, 0, l2_pair,
        ),
        (true, false, false, false) => eval_block16_sparse_const::<true, false, false, false>(
            pb, b_dy, b_da, b_db, None, bw, bh, 0, l2_pair,
        ),
        (true, true, false, false) => eval_block16_sparse_const::<true, true, false, false>(
            pb, b_dy, b_da, b_db, None, bw, bh, 0, l2_pair,
        ),
        (false, false, false, true) => eval_block16_sparse_const::<false, false, false, true>(
            pb,
            b_dy,
            b_da,
            b_db,
            None,
            bw,
            bh,
            mad_zh_mask,
            l2_pair,
        ),
        (false, true, false, true) => eval_block16_sparse_const::<false, true, false, true>(
            pb,
            b_dy,
            b_da,
            b_db,
            None,
            bw,
            bh,
            mad_zh_mask,
            l2_pair,
        ),
        (true, false, false, true) => eval_block16_sparse_const::<true, false, false, true>(
            pb,
            b_dy,
            b_da,
            b_db,
            None,
            bw,
            bh,
            mad_zh_mask,
            l2_pair,
        ),
        (true, true, false, true) => eval_block16_sparse_const::<true, true, false, true>(
            pb,
            b_dy,
            b_da,
            b_db,
            None,
            bw,
            bh,
            mad_zh_mask,
            l2_pair,
        ),
        (false, false, true, _) => eval_block16_sparse_const::<false, false, true, true>(
            pb,
            b_dy,
            b_da,
            b_db,
            None,
            bw,
            bh,
            mad_zh_mask,
            l2_pair,
        ),
        (false, true, true, _) => eval_block16_sparse_const::<false, true, true, true>(
            pb,
            b_dy,
            b_da,
            b_db,
            None,
            bw,
            bh,
            mad_zh_mask,
            l2_pair,
        ),
        (true, false, true, _) => eval_block16_sparse_const::<true, false, true, true>(
            pb,
            b_dy,
            b_da,
            b_db,
            None,
            bw,
            bh,
            mad_zh_mask,
            l2_pair,
        ),
        (true, true, true, _) => eval_block16_sparse_const::<true, true, true, true>(
            pb,
            b_dy,
            b_da,
            b_db,
            None,
            bw,
            bh,
            mad_zh_mask,
            l2_pair,
        ),
    }
}

/// Strict zero-halo `16×16` incremental patch session for `CleanFeatureCore` (`D_CLEAN_V26 = 234`).
///
/// Uses a radix-16 additive reduction tree so every probe, apply, and commit is
/// history-independent with zero floating-point subtraction drift (restoring all blocks
/// to the reference returns exact `0.0`), while sharing reference blocks via `Arc`.
pub struct ZensimCPatch16Session {
    color_space: CleanCoreColorSpace,
    w: usize,
    h: usize,
    nbx: usize,
    nby: usize,
    ref_f1: f64,
    use_v25_extra: bool,
    use_v26_block: bool,
    mad_zh_mask: u8,
    ref_blocks: Arc<Vec<PreparedBlock16>>,
    cand_blocks: Vec<([f32; 256], [f32; 256], [f32; 256])>,
    block_accs: Vec<Patch16Acc>,
    tree_levels: Vec<Vec<Patch16Acc>>,
    total: Patch16Acc,
    staged: Vec<StagedBlockUpdate>,
    staged_total: Option<Patch16Acc>,
    scratch: StripeScratch,
}

impl ZensimCPatch16Session {
    /// Build a zero-halo `16×16` incremental session from full-frame reference & initial candidate
    /// in `DrwCoA05OkRat25` with all 145 zero-halo columns active.
    pub fn try_new(r: ImageInput<'_>, d: ImageInput<'_>) -> ZensimCResult<Self> {
        let prep = ZensimCPreparedRef::try_new_in_color_space_with_kernel(
            r,
            crate::c::color_space::CleanCoreColorSpace::DrwCoA05OkRat25,
            crate::c::bin4_l2::CleanCoreL2Kernel::Haar2x2,
            None,
        )?;
        Self::try_from_prepared(&prep, d)
    }

    /// Build a zero-halo `16×16` incremental session from an existing [`ZensimCPreparedRef`]
    /// with all 145 zero-halo columns active.
    pub fn try_from_prepared(prep: &ZensimCPreparedRef, d: ImageInput<'_>) -> ZensimCResult<Self> {
        Self::try_from_prepared_with_flags(prep, d, true, true, 0x1f, None)
    }

    pub(crate) fn try_from_prepared_with_flags(
        prep: &ZensimCPreparedRef,
        d: ImageInput<'_>,
        use_v25_extra: bool,
        use_v26_block: bool,
        mad_zh_mask: u8,
        pulse: Option<&dyn how_far::Pulse>,
    ) -> ZensimCResult<Self> {
        check_pulse(pulse)?;
        validate_image_input(d)?;
        let (w, h) = (prep.w, prep.h);
        if (w, h) != d.dims() {
            return Err(whereat::at(ZensimCError::DimensionMismatch {
                expected: (w, h),
                actual: d.dims(),
            }));
        }
        let nbx = prep.nbx;
        let nby = prep.nby;
        let n_blks = nbx * nby;

        let ref_blocks = Arc::clone(&prep.blocks);
        let mut cand_blocks = try_vec_with_capacity(n_blks, "CleanPatch16 cand_blocks")?;
        let mut block_accs = try_vec_with_capacity(n_blks, "CleanPatch16 block_accs")?;

        let mut sc = StripeScratch::default();
        let (mut b_dy, mut b_da, mut b_db) = ([0.0f32; 256], [0.0f32; 256], [0.0f32; 256]);

        for by in 0..nby {
            check_pulse(pulse)?;
            let y0 = by * 16;
            let rh = (h - y0).min(16);
            let n = w * rh;
            sc.ensure(w, n)?;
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
                prep.color_space,
            )?;
            for bx_i in 0..nbx {
                let bx = bx_i * 16;
                let bw = (w - bx).min(16);
                extract_block16_from_stripe(&sc.dy[..n], w, rh, bx, &mut b_dy);
                extract_block16_from_stripe(&sc.da[..n], w, rh, bx, &mut b_da);
                extract_block16_from_stripe(&sc.db[..n], w, rh, bx, &mut b_db);
                let idx = by * nbx + bx_i;
                let acc = eval_block16_session_acc(
                    &ref_blocks[idx],
                    &b_dy,
                    &b_da,
                    &b_db,
                    bw,
                    rh,
                    use_v25_extra,
                    use_v26_block,
                    mad_zh_mask,
                    bx_i < (w.div_ceil(4) / 8) * 2,
                );
                cand_blocks.push((b_dy, b_da, b_db));
                block_accs.push(acc);
            }
        }
        check_pulse(pulse)?;
        let (tree_levels, total) =
            build_reduction_tree(&block_accs, use_v25_extra, use_v26_block, mad_zh_mask)?;

        Ok(Self {
            color_space: prep.color_space,
            w,
            h,
            nbx,
            nby,
            ref_f1: prep.ref_f1,
            use_v25_extra,
            use_v26_block,
            mad_zh_mask,
            ref_blocks,
            cand_blocks,
            block_accs,
            tree_levels,
            total,
            staged: Vec::new(),
            staged_total: None,
            scratch: StripeScratch::default(),
        })
    }

    fn eval_tree_with_single(&self, mut idx: usize, new_acc: &Patch16Acc) -> Patch16Acc {
        if self.tree_levels.is_empty() {
            return new_acc.clone();
        }
        let mut cur_val = new_acc.clone();
        for lv in 0..self.tree_levels.len() {
            let children: &[Patch16Acc] = if lv == 0 {
                &self.block_accs
            } else {
                &self.tree_levels[lv - 1]
            };
            let parent = idx / TREE_RADIX;
            let start = parent * TREE_RADIX;
            let end = (start + TREE_RADIX).min(children.len());
            let mut acc = Patch16Acc::default();
            for (i, ch) in children[start..end].iter().enumerate() {
                let ci = start + i;
                if ci == idx {
                    acc.add_assign_flags(
                        &cur_val,
                        self.use_v25_extra,
                        self.use_v26_block,
                        self.mad_zh_mask,
                    );
                } else {
                    acc.add_assign_flags(
                        ch,
                        self.use_v25_extra,
                        self.use_v26_block,
                        self.mad_zh_mask,
                    );
                }
            }
            cur_val = acc;
            idx = parent;
        }
        cur_val
    }

    fn eval_tree_with_updates(&self, updates: &[StagedBlockUpdate]) -> Patch16Acc {
        if updates.is_empty() {
            return self.total.clone();
        }
        if updates.len() == 1 {
            return self.eval_tree_with_single(updates[0].idx, &updates[0].acc);
        }
        if self.tree_levels.is_empty() {
            return updates[0].acc.clone();
        }
        let mut cur: Vec<(usize, Patch16Acc)> =
            updates.iter().map(|u| (u.idx, u.acc.clone())).collect();
        cur.sort_unstable_by_key(|(idx, _)| *idx);
        let mut next: Vec<(usize, Patch16Acc)> = Vec::new();
        for lv in 0..self.tree_levels.len() {
            let children: &[Patch16Acc] = if lv == 0 {
                &self.block_accs
            } else {
                &self.tree_levels[lv - 1]
            };
            next.clear();
            let mut pos = 0usize;
            while pos < cur.len() {
                let parent = cur[pos].0 / TREE_RADIX;
                let group_start = pos;
                while pos < cur.len() && cur[pos].0 / TREE_RADIX == parent {
                    pos += 1;
                }
                let start = parent * TREE_RADIX;
                let end = (start + TREE_RADIX).min(children.len());
                let mut acc = Patch16Acc::default();
                let mut k = group_start;
                for (offset, ch) in children[start..end].iter().enumerate() {
                    let ci = start + offset;
                    if k < pos && cur[k].0 == ci {
                        acc.add_assign_flags(
                            &cur[k].1,
                            self.use_v25_extra,
                            self.use_v26_block,
                            self.mad_zh_mask,
                        );
                        k += 1;
                    } else {
                        acc.add_assign_flags(
                            ch,
                            self.use_v25_extra,
                            self.use_v26_block,
                            self.mad_zh_mask,
                        );
                    }
                }
                next.push((parent, acc));
            }
            core::mem::swap(&mut cur, &mut next);
        }
        cur.pop().map_or_else(|| self.total.clone(), |(_, acc)| acc)
    }

    fn commit_tree_single(&mut self, mut idx: usize) {
        if self.tree_levels.is_empty() {
            if let Some(first) = self.block_accs.first() {
                self.total = first.clone();
            }
            return;
        }
        for lv in 0..self.tree_levels.len() {
            let parent = idx / TREE_RADIX;
            let start = parent * TREE_RADIX;
            let mut acc = Patch16Acc::default();
            if lv == 0 {
                let end = (start + TREE_RADIX).min(self.block_accs.len());
                for ch in &self.block_accs[start..end] {
                    acc.add_assign_flags(
                        ch,
                        self.use_v25_extra,
                        self.use_v26_block,
                        self.mad_zh_mask,
                    );
                }
            } else {
                let prev = &self.tree_levels[lv - 1];
                let end = (start + TREE_RADIX).min(prev.len());
                for ch in &prev[start..end] {
                    acc.add_assign_flags(
                        ch,
                        self.use_v25_extra,
                        self.use_v26_block,
                        self.mad_zh_mask,
                    );
                }
            }
            self.tree_levels[lv][parent] = acc;
            idx = parent;
        }
        self.total = self.tree_levels.last().unwrap()[0].clone();
    }

    fn commit_tree_indices(&mut self, dirty: &[usize]) {
        if dirty.is_empty() {
            return;
        }
        if dirty.len() == 1 {
            self.commit_tree_single(dirty[0]);
            return;
        }
        if self.tree_levels.is_empty() {
            if let Some(first) = self.block_accs.first() {
                self.total = first.clone();
            }
            return;
        }
        let mut cur: Vec<usize> = dirty.to_vec();
        cur.sort_unstable();
        cur.dedup();
        let mut next: Vec<usize> = Vec::new();
        for lv in 0..self.tree_levels.len() {
            next.clear();
            for &idx in &cur {
                let parent = idx / TREE_RADIX;
                if next.last().copied() != Some(parent) {
                    next.push(parent);
                }
            }
            for &parent in &next {
                let start = parent * TREE_RADIX;
                let mut acc = Patch16Acc::default();
                if lv == 0 {
                    let end = (start + TREE_RADIX).min(self.block_accs.len());
                    for ch in &self.block_accs[start..end] {
                        acc.add_assign_flags(
                            ch,
                            self.use_v25_extra,
                            self.use_v26_block,
                            self.mad_zh_mask,
                        );
                    }
                } else {
                    let prev = &self.tree_levels[lv - 1];
                    let end = (start + TREE_RADIX).min(prev.len());
                    for ch in &prev[start..end] {
                        acc.add_assign_flags(
                            ch,
                            self.use_v25_extra,
                            self.use_v26_block,
                            self.mad_zh_mask,
                        );
                    }
                }
                self.tree_levels[lv][parent] = acc;
            }
            core::mem::swap(&mut cur, &mut next);
        }
        self.total = self.tree_levels.last().unwrap()[0].clone();
    }

    /// Reset candidate image in-place without re-preparing reference blocks.
    fn reset_candidate_inner(
        &mut self,
        baseline: ImageInput<'_>,
        pulse: Option<&dyn how_far::Pulse>,
    ) -> ZensimCResult<()> {
        check_pulse(pulse)?;
        validate_image_input(baseline)?;
        if baseline.dims() != (self.w, self.h) {
            return Err(whereat::at(ZensimCError::DimensionMismatch {
                expected: (self.w, self.h),
                actual: baseline.dims(),
            }));
        }
        // Validate finiteness up front so a non-finite baseline leaves session state untouched.
        validate_image_finite(baseline)?;
        self.discard_staged();
        let (mut b_dy, mut b_da, mut b_db) = ([0.0f32; 256], [0.0f32; 256], [0.0f32; 256]);
        for by in 0..self.nby {
            check_pulse(pulse)?;
            let y0 = by * 16;
            let rh = (self.h - y0).min(16);
            let n = self.w * rh;
            self.scratch.ensure(self.w, n)?;
            convert_rows_to_color_space(
                baseline,
                y0,
                rh,
                &mut self.scratch.lr[..self.w],
                &mut self.scratch.lg[..self.w],
                &mut self.scratch.lb[..self.w],
                &mut self.scratch.dy[..n],
                &mut self.scratch.da[..n],
                &mut self.scratch.db[..n],
                self.color_space,
            )?;
            for bx_i in 0..self.nbx {
                let bx = bx_i * 16;
                let bw = (self.w - bx).min(16);
                extract_block16_from_stripe(&self.scratch.dy[..n], self.w, rh, bx, &mut b_dy);
                extract_block16_from_stripe(&self.scratch.da[..n], self.w, rh, bx, &mut b_da);
                extract_block16_from_stripe(&self.scratch.db[..n], self.w, rh, bx, &mut b_db);
                let idx = by * self.nbx + bx_i;
                let acc = eval_block16_session_acc(
                    &self.ref_blocks[idx],
                    &b_dy,
                    &b_da,
                    &b_db,
                    bw,
                    rh,
                    self.use_v25_extra,
                    self.use_v26_block,
                    self.mad_zh_mask,
                    bx_i < (self.w.div_ceil(4) / 8) * 2,
                );
                self.cand_blocks[idx] = (b_dy, b_da, b_db);
                self.block_accs[idx] = acc;
            }
        }
        check_pulse(pulse)?;
        let (tree_levels, total) = build_reduction_tree(
            &self.block_accs,
            self.use_v25_extra,
            self.use_v26_block,
            self.mad_zh_mask,
        )?;
        self.tree_levels = tree_levels;
        self.total = total;
        Ok(())
    }

    /// Reset candidate image in-place without re-preparing reference blocks.
    pub fn reset_candidate(
        &mut self,
        baseline: ImageInput<'_>,
    ) -> ZensimCResult<[f32; D_CLEAN_V26]> {
        self.reset_candidate_inner(baseline, None)?;
        Ok(self.current_features_v26())
    }

    /// Release internal temporary scratch memory and discard any staged candidate.
    pub fn release_scratch(&mut self) {
        self.discard_staged();
        self.scratch = StripeScratch::default();
        self.staged.shrink_to_fit();
    }

    /// Image dimensions `(width, height)`.
    #[must_use]
    pub const fn dims(&self) -> (usize, usize) {
        (self.w, self.h)
    }

    /// Number of `16×16` blocks along `(x, y)`.
    #[must_use]
    pub const fn block_grid(&self) -> (usize, usize) {
        (self.nbx, self.nby)
    }

    /// Reference-only texture complexity scalar `f1 in (0, 1]` for this session.
    #[must_use]
    pub const fn ref_f1(&self) -> f64 {
        self.ref_f1
    }

    /// `true` iff this session computes the `v2.5` extra accumulators (`126..154`, `162..164`).
    #[must_use]
    pub const fn uses_v25_extra(&self) -> bool {
        self.use_v25_extra
    }

    /// Current whole-frame `D_CLEAN_V26 = 234` strict zero-halo features (bit-identical to full-frame
    /// `extract_clean_core_v26` on all active zero-halo columns; `0.0` on coarse/halo columns).
    #[must_use]
    pub fn current_features_v26(&self) -> [f32; D_CLEAN_V26] {
        self.total
            .finalize_v26_mode(self.use_v25_extra, self.use_v26_block, self.mad_zh_mask)
    }

    #[cfg(feature = "zenpsy")]
    pub(crate) fn current_total(&self) -> &Patch16Acc {
        &self.total
    }

    #[cfg(feature = "zenpsy")]
    pub(crate) fn uses_v26_block(&self) -> bool {
        self.use_v26_block
    }

    #[cfg(feature = "zenpsy")]
    pub(crate) fn mad_zh_mask(&self) -> u8 {
        self.mad_zh_mask
    }

    #[cfg(feature = "zenpsy")]
    pub(crate) fn reset_candidate_acc_with_pulse(
        &mut self,
        baseline: ImageInput<'_>,
        pulse: Option<&dyn how_far::Pulse>,
    ) -> ZensimCResult<&Patch16Acc> {
        self.reset_candidate_inner(baseline, pulse)?;
        Ok(&self.total)
    }

    /// Local `D_CLEAN_V26 = 234` zero-halo feature vector for a single `16×16` block `(bx_idx, by_idx)`.
    pub fn block_features(
        &self,
        bx_idx: usize,
        by_idx: usize,
    ) -> ZensimCResult<[f32; D_CLEAN_V26]> {
        if bx_idx >= self.nbx || by_idx >= self.nby {
            return Err(whereat::at(ZensimCError::InvalidInput(
                "block index out of bounds",
            )));
        }
        Ok(
            self.block_accs[by_idx * self.nbx + bx_idx].finalize_v26_mode(
                self.use_v25_extra,
                self.use_v26_block,
                self.mad_zh_mask,
            ),
        )
    }

    fn eval_cand_block(
        &self,
        bx_idx: usize,
        by_idx: usize,
        cand: ImageInput<'_>,
    ) -> ZensimCResult<(usize, [f32; 256], [f32; 256], [f32; 256], Patch16Acc)> {
        if bx_idx >= self.nbx || by_idx >= self.nby {
            return Err(whereat::at(ZensimCError::InvalidInput(
                "block index out of bounds",
            )));
        }
        validate_image_input(cand)?;
        let exp_w = (self.w - bx_idx * 16).min(16);
        let exp_h = (self.h - by_idx * 16).min(16);
        if cand.dims() != (exp_w, exp_h) {
            return Err(whereat::at(ZensimCError::DimensionMismatch {
                expected: (exp_w, exp_h),
                actual: cand.dims(),
            }));
        }
        let n = exp_w * exp_h;
        let mut lr = [0.0f32; 16];
        let mut lg = [0.0f32; 16];
        let mut lb = [0.0f32; 16];
        let mut dy = [0.0f32; 256];
        let mut da = [0.0f32; 256];
        let mut db = [0.0f32; 256];
        convert_rows_to_color_space(
            cand,
            0,
            exp_h,
            &mut lr[..exp_w],
            &mut lg[..exp_w],
            &mut lb[..exp_w],
            &mut dy[..n],
            &mut da[..n],
            &mut db[..n],
            self.color_space,
        )?;
        let (b_dy, b_da, b_db) = if exp_w == 16 && exp_h == 16 {
            (dy, da, db)
        } else {
            let (mut fy, mut fa, mut fb) = ([0.0f32; 256], [0.0f32; 256], [0.0f32; 256]);
            extract_block16_from_stripe(&dy[..n], exp_w, exp_h, 0, &mut fy);
            extract_block16_from_stripe(&da[..n], exp_w, exp_h, 0, &mut fa);
            extract_block16_from_stripe(&db[..n], exp_w, exp_h, 0, &mut fb);
            (fy, fa, fb)
        };
        let idx = by_idx * self.nbx + bx_idx;
        let acc = eval_block16_session_acc(
            &self.ref_blocks[idx],
            &b_dy,
            &b_da,
            &b_db,
            exp_w,
            exp_h,
            self.use_v25_extra,
            self.use_v26_block,
            self.mad_zh_mask,
            bx_idx < (self.w.div_ceil(4) / 8) * 2,
        );
        Ok((idx, b_dy, b_da, b_db, acc))
    }

    /// Hypothetically probe replacing `16×16` block `(bx_idx, by_idx)` without mutating session state.
    pub fn probe_block(
        &self,
        bx_idx: usize,
        by_idx: usize,
        cand: ImageInput<'_>,
    ) -> ZensimCResult<[f32; D_CLEAN_V26]> {
        let (idx, _, _, _, new_acc) = self.eval_cand_block(bx_idx, by_idx, cand)?;
        let tmp = self.eval_tree_with_single(idx, &new_acc);
        Ok(tmp.finalize_v26_mode(self.use_v25_extra, self.use_v26_block, self.mad_zh_mask))
    }

    /// Commit replacing `16×16` block `(bx_idx, by_idx)` and return updated full-frame `D = 234` features.
    pub fn apply_block(
        &mut self,
        bx_idx: usize,
        by_idx: usize,
        cand: ImageInput<'_>,
    ) -> ZensimCResult<[f32; D_CLEAN_V26]> {
        let (idx, b_dy, b_da, b_db, new_acc) = self.eval_cand_block(bx_idx, by_idx, cand)?;
        self.discard_staged();
        self.cand_blocks[idx] = (b_dy, b_da, b_db);
        self.block_accs[idx] = new_acc;
        self.commit_tree_single(idx);
        Ok(self.current_features_v26())
    }

    #[inline(always)]
    fn validate_region_and_patch(
        &self,
        rx: usize,
        ry: usize,
        rw: usize,
        rh: usize,
        patch: ImageInput<'_>,
    ) -> ZensimCResult<()> {
        if rw == 0
            || rh == 0
            || rx.checked_add(rw).is_none_or(|e| e > self.w)
            || ry.checked_add(rh).is_none_or(|e| e > self.h)
        {
            return Err(whereat::at(ZensimCError::InvalidInput(
                "patch region out of bounds",
            )));
        }
        validate_image_input(patch)?;
        if patch.dims() != (rw, rh) {
            return Err(whereat::at(ZensimCError::DimensionMismatch {
                expected: (rw, rh),
                actual: patch.dims(),
            }));
        }
        Ok(())
    }

    #[inline(always)]
    fn clamp_border_block16(
        b_dy: &mut [f32; 256],
        b_da: &mut [f32; 256],
        b_db: &mut [f32; 256],
        bw_valid: usize,
        bh_valid: usize,
    ) {
        if bw_valid < 16 {
            for ly in 0..bh_valid {
                let drow = ly * 16;
                let last_y = b_dy[drow + bw_valid - 1];
                let last_a = b_da[drow + bw_valid - 1];
                let last_b = b_db[drow + bw_valid - 1];
                for lx in bw_valid..16 {
                    b_dy[drow + lx] = last_y;
                    b_da[drow + lx] = last_a;
                    b_db[drow + lx] = last_b;
                }
            }
        }
        if bh_valid < 16 {
            let last_row = (bh_valid - 1) * 16;
            for ly in bh_valid..16 {
                let dst = ly * 16;
                b_dy.copy_within(last_row..last_row + 16, dst);
                b_da.copy_within(last_row..last_row + 16, dst);
                b_db.copy_within(last_row..last_row + 16, dst);
            }
        }
    }

    /// Zero-allocation stack evaluator for a patch fully contained inside a single `16×16` block
    /// `(bx0, by0)` (aligned `16×16`, aligned/unaligned `8×8`, partial border block, etc.).
    #[inline(always)]
    fn eval_single_subblock(
        &self,
        bx0: usize,
        by0: usize,
        rx: usize,
        ry: usize,
        rw: usize,
        rh: usize,
        patch: ImageInput<'_>,
    ) -> ZensimCResult<StagedBlockUpdate> {
        let block_x = bx0 * 16;
        let block_y = by0 * 16;
        let bw_valid = (self.w - block_x).min(16);
        let bh_valid = (self.h - block_y).min(16);
        if rx == block_x && ry == block_y && rw == bw_valid && rh == bh_valid {
            let (idx, dy, da, db, acc) = self.eval_cand_block(bx0, by0, patch)?;
            return Ok(StagedBlockUpdate {
                idx,
                dy,
                da,
                db,
                acc,
            });
        }
        let n = rw * rh;
        let mut lr = [0.0f32; 16];
        let mut lg = [0.0f32; 16];
        let mut lb = [0.0f32; 16];
        let mut pdy = [0.0f32; 256];
        let mut pda = [0.0f32; 256];
        let mut pdb = [0.0f32; 256];
        convert_rows_to_color_space(
            patch,
            0,
            rh,
            &mut lr[..rw],
            &mut lg[..rw],
            &mut lb[..rw],
            &mut pdy[..n],
            &mut pda[..n],
            &mut pdb[..n],
            self.color_space,
        )?;
        let idx = by0 * self.nbx + bx0;
        let (mut b_dy, mut b_da, mut b_db) = self.cand_blocks[idx];
        let ox = rx - block_x;
        let oy = ry - block_y;
        for py in 0..rh {
            let srow = py * rw;
            let drow = (oy + py) * 16 + ox;
            b_dy[drow..drow + rw].copy_from_slice(&pdy[srow..srow + rw]);
            b_da[drow..drow + rw].copy_from_slice(&pda[srow..srow + rw]);
            b_db[drow..drow + rw].copy_from_slice(&pdb[srow..srow + rw]);
        }
        Self::clamp_border_block16(&mut b_dy, &mut b_da, &mut b_db, bw_valid, bh_valid);
        let acc = eval_block16_session_acc(
            &self.ref_blocks[idx],
            &b_dy,
            &b_da,
            &b_db,
            bw_valid,
            bh_valid,
            self.use_v25_extra,
            self.use_v26_block,
            self.mad_zh_mask,
            bx0 < (self.w.div_ceil(4) / 8) * 2,
        );
        Ok(StagedBlockUpdate {
            idx,
            dy: b_dy,
            da: b_da,
            db: b_db,
            acc,
        })
    }

    fn eval_region_updates(
        &mut self,
        rx: usize,
        ry: usize,
        rw: usize,
        rh: usize,
        patch: ImageInput<'_>,
    ) -> ZensimCResult<(Vec<StagedBlockUpdate>, Patch16Acc)> {
        self.validate_region_and_patch(rx, ry, rw, rh, patch)?;

        let bx0 = rx / 16;
        let by0 = ry / 16;
        let bx1 = (rx + rw - 1) / 16;
        let by1 = (ry + rh - 1) / 16;
        // Fast path: patch contained inside a single 16×16 block (avoids resizing self.scratch).
        if bx0 == bx1 && by0 == by1 {
            let upd = self.eval_single_subblock(bx0, by0, rx, ry, rw, rh, patch)?;
            let next_tot = self.eval_tree_with_single(upd.idx, &upd.acc);
            return Ok((vec![upd], next_tot));
        }

        // General path: multi-block rectangle.
        let n = rw * rh;
        self.scratch.ensure(rw, n)?;
        convert_rows_to_color_space(
            patch,
            0,
            rh,
            &mut self.scratch.lr[..rw],
            &mut self.scratch.lg[..rw],
            &mut self.scratch.lb[..rw],
            &mut self.scratch.dy[..n],
            &mut self.scratch.da[..n],
            &mut self.scratch.db[..n],
            self.color_space,
        )?;

        let mut updates = try_vec_with_capacity(
            (bx1 - bx0 + 1) * (by1 - by0 + 1),
            "CleanPatch16 staged updates",
        )?;

        for by_i in by0..=by1 {
            let block_y = by_i * 16;
            let bh_valid = (self.h - block_y).min(16);
            for bx_i in bx0..=bx1 {
                let block_x = bx_i * 16;
                let bw_valid = (self.w - block_x).min(16);
                let idx = by_i * self.nbx + bx_i;
                let (mut b_dy, mut b_da, mut b_db) = self.cand_blocks[idx];

                let ox0 = block_x.max(rx);
                let oy0 = block_y.max(ry);
                let ox1 = (block_x + bw_valid).min(rx + rw);
                let oy1 = (block_y + bh_valid).min(ry + rh);

                for py in oy0..oy1 {
                    let ly = py - block_y;
                    let srow = (py - ry) * rw;
                    let drow = ly * 16;
                    for px in ox0..ox1 {
                        let lx = px - block_x;
                        let sidx = srow + (px - rx);
                        b_dy[drow + lx] = self.scratch.dy[sidx];
                        b_da[drow + lx] = self.scratch.da[sidx];
                        b_db[drow + lx] = self.scratch.db[sidx];
                    }
                }
                Self::clamp_border_block16(&mut b_dy, &mut b_da, &mut b_db, bw_valid, bh_valid);

                let acc = eval_block16_session_acc(
                    &self.ref_blocks[idx],
                    &b_dy,
                    &b_da,
                    &b_db,
                    bw_valid,
                    bh_valid,
                    self.use_v25_extra,
                    self.use_v26_block,
                    self.mad_zh_mask,
                    bx_i < (self.w.div_ceil(4) / 8) * 2,
                );
                updates.push(StagedBlockUpdate {
                    idx,
                    dy: b_dy,
                    da: b_da,
                    db: b_db,
                    acc,
                });
            }
        }
        let next_tot = self.eval_tree_with_updates(&updates);
        Ok((updates, next_tot))
    }

    fn apply_updates_into_state(&mut self, updates: Vec<StagedBlockUpdate>) {
        let mut dirty: Vec<usize> = Vec::with_capacity(updates.len());
        for u in updates {
            dirty.push(u.idx);
            self.cand_blocks[u.idx] = (u.dy, u.da, u.db);
            self.block_accs[u.idx] = u.acc;
        }
        self.commit_tree_indices(&dirty);
    }

    /// Evaluate a rectangular patch without mutating any staged candidate, returning a handle
    /// that can be installed via [`Self::install_staged`] only if the caller keeps it.
    #[cfg(feature = "zenpsy")]
    pub(crate) fn eval_region_patch_acc(
        &mut self,
        rx: usize,
        ry: usize,
        rw: usize,
        rh: usize,
        patch: ImageInput<'_>,
    ) -> ZensimCResult<PreparedRegionPatch> {
        let (updates, next_total) = self.eval_region_updates(rx, ry, rw, rh, patch)?;
        Ok(PreparedRegionPatch {
            updates,
            next_total,
        })
    }

    /// Zero-allocation fast path for probing any patch that fits inside a single `16×16` block
    /// (aligned `16×16`, aligned/unaligned `8×8`, etc.), falling back to `eval_region_updates`
    /// only for multi-block rectangles.
    fn eval_region_probe_only(
        &mut self,
        rx: usize,
        ry: usize,
        rw: usize,
        rh: usize,
        patch: ImageInput<'_>,
    ) -> ZensimCResult<Patch16Acc> {
        self.validate_region_and_patch(rx, ry, rw, rh, patch)?;

        let bx0 = rx / 16;
        let by0 = ry / 16;
        let bx1 = (rx + rw - 1) / 16;
        let by1 = (ry + rh - 1) / 16;
        if bx0 == bx1 && by0 == by1 {
            let upd = self.eval_single_subblock(bx0, by0, rx, ry, rw, rh, patch)?;
            return Ok(self.eval_tree_with_single(upd.idx, &upd.acc));
        }

        let (_, next_tot) = self.eval_region_updates(rx, ry, rw, rh, patch)?;
        Ok(next_tot)
    }

    #[cfg(feature = "zenpsy")]
    pub(crate) fn probe_region_acc(
        &mut self,
        rx: usize,
        ry: usize,
        rw: usize,
        rh: usize,
        patch: ImageInput<'_>,
    ) -> ZensimCResult<Patch16Acc> {
        self.eval_region_probe_only(rx, ry, rw, rh, patch)
    }

    #[cfg(feature = "zenpsy")]
    pub(crate) fn apply_region_acc(
        &mut self,
        rx: usize,
        ry: usize,
        rw: usize,
        rh: usize,
        patch: ImageInput<'_>,
    ) -> ZensimCResult<&Patch16Acc> {
        if rx % 16 == 0
            && ry % 16 == 0
            && rw > 0
            && rh > 0
            && rx.checked_add(rw).is_some_and(|e| e <= self.w)
            && ry.checked_add(rh).is_some_and(|e| e <= self.h)
            && rw == (self.w - rx).min(16)
            && rh == (self.h - ry).min(16)
        {
            let (idx, b_dy, b_da, b_db, new_acc) = self.eval_cand_block(rx / 16, ry / 16, patch)?;
            self.discard_staged();
            self.cand_blocks[idx] = (b_dy, b_da, b_db);
            self.block_accs[idx] = new_acc;
            self.commit_tree_single(idx);
            return Ok(&self.total);
        }
        let (updates, _) = self.eval_region_updates(rx, ry, rw, rh, patch)?;
        self.discard_staged();
        self.apply_updates_into_state(updates);
        Ok(&self.total)
    }

    /// Install a previously evaluated [`PreparedRegionPatch`] as the active staged candidate.
    #[cfg(feature = "zenpsy")]
    pub(crate) fn install_staged(&mut self, prepared: PreparedRegionPatch) {
        self.staged = prepared.updates;
        self.staged_total = Some(prepared.next_total);
    }

    /// Probe an arbitrary rectangular patch `(rx, ry, rw, rh)` without mutating candidate state.
    pub fn probe_region(
        &mut self,
        rx: usize,
        ry: usize,
        rw: usize,
        rh: usize,
        patch: ImageInput<'_>,
    ) -> ZensimCResult<[f32; D_CLEAN_V26]> {
        let next_tot = self.eval_region_probe_only(rx, ry, rw, rh, patch)?;
        Ok(next_tot.finalize_v26_mode(self.use_v25_extra, self.use_v26_block, self.mad_zh_mask))
    }

    /// Apply an arbitrary rectangular patch `(rx, ry, rw, rh)` and return updated features.
    pub fn apply_region(
        &mut self,
        rx: usize,
        ry: usize,
        rw: usize,
        rh: usize,
        patch: ImageInput<'_>,
    ) -> ZensimCResult<[f32; D_CLEAN_V26]> {
        let (updates, _) = self.eval_region_updates(rx, ry, rw, rh, patch)?;
        self.discard_staged();
        self.apply_updates_into_state(updates);
        Ok(self.current_features_v26())
    }

    /// Stage an arbitrary rectangular patch; call [`Self::commit_staged`] or [`Self::discard_staged`].
    pub fn stage_region(
        &mut self,
        rx: usize,
        ry: usize,
        rw: usize,
        rh: usize,
        patch: ImageInput<'_>,
    ) -> ZensimCResult<[f32; D_CLEAN_V26]> {
        let (updates, next_tot) = self.eval_region_updates(rx, ry, rw, rh, patch)?;
        let feats =
            next_tot.finalize_v26_mode(self.use_v25_extra, self.use_v26_block, self.mad_zh_mask);
        self.staged = updates;
        self.staged_total = Some(next_tot);
        Ok(feats)
    }

    /// `true` iff a staged patch is currently pending commit/discard.
    #[must_use]
    pub fn has_staged(&self) -> bool {
        self.staged_total.is_some()
    }

    /// Discard any staged patch.
    pub fn discard_staged(&mut self) {
        self.staged.clear();
        self.staged_total = None;
    }

    /// Commit the currently staged patch into the live candidate state.
    pub fn commit_staged(&mut self) -> ZensimCResult<[f32; D_CLEAN_V26]> {
        let Some(_next_tot) = self.staged_total.take() else {
            return Err(whereat::at(ZensimCError::InvalidConfig(
                "no staged patch to commit",
            )));
        };
        let updates = core::mem::take(&mut self.staged);
        self.apply_updates_into_state(updates);
        Ok(self.current_features_v26())
    }
}
