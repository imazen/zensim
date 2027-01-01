//! CleanCore feature dimension constants, physical pooling constants, and canonical feature names.

/// Number of strict zero-halo `16×16` base prefix features (`0..66`).
pub(crate) const D_PATCH16: usize = 66;
/// Number of base prefix features (`0..164`) inside `D_CLEAN_V26 = 234`.
pub(crate) const D_CLEAN: usize = 164;

pub(crate) const COACT_SIG_1: f32 = 0.020;
pub(crate) const COACT_SIG_2: f32 = 0.030;
pub(crate) const SCOV_LUMA_EPS: f32 = 1e-3;
pub(crate) const SCOV_COARSE_EPS: f32 = 2e-3;
pub(crate) const SS_CM: f32 = 0.0004;
pub(crate) const SS_CS: f64 = 0.0004;
pub(crate) const T_GRAD_L2: f32 = 0.0008;
pub(crate) const T_GRAD_CH: f32 = 0.0004;
pub(crate) const MAD_LO_EPS: f32 = 1e-4;

/// Compute the bounded reference-only texture complexity scalar `f1 in (0, 1]` from summed
/// reference `L1/L2/L3` Haar HF complexity across `n_blocks` `16×16` blocks.
#[inline]
pub(crate) fn ref_f1_from_g(ref_g: [f64; 3], n_blocks: u64) -> f64 {
    let nb = n_blocks.max(1) as f64;
    let g1 = ref_g[0] / (nb * 64.0);
    let g2 = ref_g[1] / (nb * 16.0);
    let g3 = ref_g[2] / (nb * 4.0);
    let g_glob = 0.45 * g1 + 0.30 * g2 + 0.25 * g3;
    0.05 / (g_glob.max(0.0) + 0.05)
}

/// Stable human-readable names for the `0..164` base feature prefix inside `D_CLEAN_V26 = 234`.
#[must_use]
#[cfg(any(feature = "custom-models", feature = "training"))]
pub(crate) const fn clean_feature_names() -> [&'static str; D_CLEAN] {
    [
        // P0: Direct Luma & Patch-Mean (0..7)
        "Clean_Y_L0_L1",
        "Clean_Y_L0_L2",
        "Clean_Y_L1_Unm_L2",
        "Clean_Y_L2_Unm_L2",
        "Clean_Y_Patch8_L2",
        "Clean_Y_Patch8_L4",
        "Clean_Y_Patch16_L4",
        // P1: Orientation-Coherent 4x4-Tile Masked CoRef & CoSym L1..L2 (7..23)
        "Clean_CoRef_L1_r1_L_L2",
        "Clean_CoRef_L1_r2_L_L2",
        "Clean_CoRef_L1_r2_HV_L2",
        "Clean_CoRef_L1_r2_HV_L4",
        "Clean_CoRef_L1_r2_D_L2",
        "Clean_CoSym_L1_r2_HV_L2",
        "Clean_CoSym_L1_r2_L_L2",
        "Clean_CoSym_L1_r2_D_L2",
        "Clean_CoRef_L2_r1_L_L2",
        "Clean_CoRef_L2_r2_L_L2",
        "Clean_CoRef_L2_r2_HV_L2",
        "Clean_CoRef_L2_r2_HV_L4",
        "Clean_CoRef_L2_r2_D_L2",
        "Clean_CoSym_L2_r2_HV_L2",
        "Clean_CoSym_L2_r2_L_L2",
        "Clean_CoSym_L2_r2_D_L2",
        // P2: 4x4-Tile Masked StructCov + Symmetric TileCorr & TileEnv L1..L2 (23..43)
        "Clean_Scov_L1_L_covL1",
        "Clean_Scov_L1_L_covL2",
        "Clean_Scov_L1_L_covL4",
        "Clean_Scov_L1_HV_covL1",
        "Clean_Scov_L1_HV_covL2",
        "Clean_Scov_L1_HV_covL4",
        "Clean_Scov_L1_HV_strL4",
        "Clean_Scov_L1_D_covL2",
        "Clean_Scov_L1_D_covL4",
        "Clean_Scov_L2_L_covL1",
        "Clean_Scov_L2_L_covL2",
        "Clean_Scov_L2_HV_covL1",
        "Clean_Scov_L2_HV_covL2",
        "Clean_Scov_L2_HV_covL4",
        "Clean_Scov_L2_HV_strL4",
        "Clean_Scov_L2_D_covL2",
        "Clean_TileCorr_L1_Mean",
        "Clean_TileCorr_L2_Mean",
        "Clean_TileEnv_L1_Sal",
        "Clean_TileEnv_L2_Sal",
        // P3: Symmetric Subband Structure & Direction Similarity L1..L3 (43..49)
        "Clean_SS_L1_magSal",
        "Clean_SS_L1_dirSal",
        "Clean_SS_L2_magSal",
        "Clean_SS_L2_dirSal",
        "Clean_SS_L3_dirMean",
        "Clean_SS_L3_dirSal",
        // P4: Pure Cone-Opponent Masked Chroma L0..L2 & Coarse16 (49..59)
        "Clean_Ch_L0_aL4",
        "Clean_Ch_L0_bL4",
        "Clean_Ch_L1_aL2",
        "Clean_Ch_L1_bL2",
        "Clean_Ch_L1_CoRef_L4",
        "Clean_Ch_L2_CoRef_L2",
        "Clean_Ch_L2_CoRef_L4",
        "Clean_Ch_Coarse16_aL2",
        "Clean_Ch_Coarse16_bL2",
        "Clean_Ch_Coarse16_vecL2",
        // P5: Zero-Halo SwdLite (Y L0/L1 + Masked Chroma L1) + MadLo combL4 (59..66)
        "Clean_Swd_Y_L0_w1L2",
        "Clean_Swd_Y_L1_shpL4",
        "Clean_Swd_A_L1_shpMaskL4",
        "Clean_Swd_B_L1_shpMaskL4",
        "Clean_MadLo_L1_dSigL2",
        "Clean_MadLo_L1_combL4",
        "Clean_MadLo_L2_combL4",
        // === Full-Frame Multi-Scale Additions (66..120) ===
        // F1: Coarse L3..L4 Orientation-Coherent Masked CoRef & CoSym (66..84)
        "Clean_CoRef_L3_r1_L_L2",
        "Clean_CoRef_L3_r2_L_L2",
        "Clean_CoRef_L3_r1_HV_L2",
        "Clean_CoRef_L3_r2_HV_L2",
        "Clean_CoRef_L3_r2_HV_L4",
        "Clean_CoRef_L3_r2_D_L2",
        "Clean_CoSym_L3_r2_HV_L2",
        "Clean_CoSym_L3_r2_L_L2",
        "Clean_CoSym_L3_r2_D_L2",
        "Clean_CoRef_L4_r1_L_L2",
        "Clean_CoRef_L4_r2_L_L2",
        "Clean_CoRef_L4_r1_HV_L2",
        "Clean_CoRef_L4_r2_HV_L2",
        "Clean_CoRef_L4_r2_HV_L4",
        "Clean_CoRef_L4_r2_D_L2",
        "Clean_CoSym_L4_r2_HV_L2",
        "Clean_CoSym_L4_r2_L_L2",
        "Clean_CoSym_L4_r2_D_L2",
        // F2: Coarse L3..L4 4x4-Tile Masked StructCov (L1..L4 on L3, L1/L2 on L4) (84..101)
        "Clean_Scov_L3_L_covL1",
        "Clean_Scov_L3_L_covL2",
        "Clean_Scov_L3_HV_covL1",
        "Clean_Scov_L3_HV_covL2",
        "Clean_Scov_L3_HV_covL4",
        "Clean_Scov_L3_HV_strL4",
        "Clean_Scov_L3_D_covL1",
        "Clean_Scov_L3_D_covL2",
        "Clean_Scov_L3_D_covL4",
        "Clean_Scov_L4_L_covL1",
        "Clean_Scov_L4_L_covL2",
        "Clean_Scov_L4_HV_covL1",
        "Clean_Scov_L4_HV_covL2",
        "Clean_Scov_L4_HV_strL2",
        "Clean_Scov_L4_D_covL1",
        "Clean_Scov_L4_D_covL2",
        "Clean_Scov_L4_D_strL2",
        // F3: Clean Bounded L2 Scharr Gradient (101..108)
        "Clean_Grad_L2_gmSal",
        "Clean_Grad_L2_gmL2",
        "Clean_Grad_L2_dirSal",
        "Clean_Grad_L2_dirL2",
        "Clean_Grad_L2_dirL4",
        "Clean_Grad_L2_chAL4",
        "Clean_Grad_L2_chBL4",
        // F4: Coarse L3..L4 TileCorr/TileEnv + L4 SS_Sim (108..114)
        "Clean_TileCorr_L3_Mean",
        "Clean_TileCorr_L4_Mean",
        "Clean_TileEnv_L3_Sal",
        "Clean_SS_L4_magSal",
        "Clean_SS_L4_dirSal",
        "Clean_SS_L4_dirMean",
        // F5: Coarse L3..L4 Masked Chroma (114..120)
        "Clean_Ch_L3_CoRef_aL2",
        "Clean_Ch_L3_CoRef_bL2",
        "Clean_Ch_L3_CoRef_vL4",
        "Clean_Ch_L4_CoRef_aL2",
        "Clean_Ch_L4_CoRef_bL2",
        "Clean_Ch_L4_CoRef_vL4",
        // F6: Clean Signed Contrast-Loss AsymLoss L1..L3 (120..126, zero Gain; L1/L2 zero-halo)
        "Clean_AsymLoss_L1_L1",
        "Clean_AsymLoss_L1_L2",
        "Clean_AsymLoss_L2_L1",
        "Clean_AsymLoss_L2_L2",
        "Clean_AsymLoss_L3_L1",
        "Clean_AsymLoss_L3_L2",
        // F7: Soft-Capped Activity-Pooled Error Clean_ActPool L1..L4 (126..137; ALL 11 zero-halo)
        "Clean_Act_L1_RefLoss_L2",
        "Clean_Act_L1_ActY_L4",
        "Clean_Act_L2_RefLoss_L2",
        "Clean_Act_L2_ActY_L2",
        "Clean_Act_L2_ActC_L2",
        "Clean_Act_L3_RefLoss_L2",
        "Clean_Act_L3_ActY_L4",
        "Clean_Act_L3_ActC_L2",
        "Clean_Act_L4_RefLoss_L2",
        "Clean_Act_L4_ActY_L4",
        "Clean_Act_L4_ActC_L2",
        // F8: Flat-Region Chroma Clean_FlatCh L2..L4 (137..144; ALL 7 zero-halo, area-mean FLAT_K2)
        "Clean_FlatCh_L2_aL2",
        "Clean_FlatCh_L2_bL2",
        "Clean_FlatCh_L2_bL4",
        "Clean_FlatCh_L3_aL2",
        "Clean_FlatCh_L3_bL4",
        "Clean_FlatCh_L4_aL2",
        "Clean_FlatCh_L4_bL2",
        // F9: Signed Contrast-Loss L0..L4 (144..156, ZERO Gain; 144..154 zero-halo, 154..156 full-frame)
        "Clean_AsymLoss_L0_HV_L4",
        "Clean_AsymLoss_L0_Iso_r1_L4",
        "Clean_AsymLoss_L1_UnmHV_L2",
        "Clean_AsymLoss_L1_UnmD_L2",
        "Clean_AsymLoss_L1_r2_L4",
        "Clean_AsymLoss_L2_UnmHV_L2",
        "Clean_AsymLoss_L2_UnmD_L2",
        "Clean_AsymLoss_L2_r2_L4",
        "Clean_AsymLoss_L3_UnmD_L4",
        "Clean_AsymLoss_L4_UnmD_L4",
        "Clean_AsymLoss_L3_r2_L4",
        "Clean_AsymLoss_L4_r2_L4",
        // F10: FFT-Free Cross-Scale Phase-Congruency Clean_Fsim_L2 (156..162; full-frame)
        "Clean_Fsim_L2_dirPcw",
        "Clean_Fsim_L2_dirL4",
        "Clean_Fsim_L2_pcL4",
        "Clean_Fsim_L2_combL4",
        "Clean_Fsim_L2_chAPcw",
        "Clean_Fsim_L2_chBPcw",
        // F11: Zero-Halo 8x8 Patch Texture Loss & Chroma Mean (162..164; BOTH zero-halo)
        "Clean_Patch8_TexLoss_L4",
        "Clean_Patch8_ChMean_L4",
    ]
}
