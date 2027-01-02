//! Strict fail-closed JSON deserialization & validation for `riqa.clean_core_model.v3`
//! and `riqa.clean_core_ensemble.v3` (`D = 234`).

use alloc::string::{String, ToString};
use alloc::vec;
use alloc::vec::Vec;

use serde::Deserialize;

use crate::c::bin4_l2::CleanCoreL2Kernel;
use crate::c::color_space::CleanCoreColorSpace;
use crate::c::error::{ZensimCError, ZensimCResult};
use crate::c::model::{
    CleanCoreHead, CleanCoreLink, CleanCoreTransform, CleanCoreV3Extra, ZensimCModel,
    ZensimCScaleKind,
};
use crate::c::v26::{D_CLEAN_V26, clean_v26_feature_names};

pub(crate) fn parse_model_json(json: &str) -> ZensimCResult<ZensimCModel> {
    let raw: RawJsonEnvelope = serde_json::from_str(json)
        .map_err(|_| whereat::at(ZensimCError::InvalidConfig("invalid CleanCore JSON")))?;
    match raw.schema.as_str() {
        "riqa.clean_core_model.v1"
        | "riqa.clean_core_model.v2"
        | "riqa.clean_core_ensemble.v1"
        | "riqa.clean_core_ensemble.v2" => {
            return Err(whereat::at(ZensimCError::InvalidConfig(
                "retired CleanCore v1/v2 model schema (only v3 D=234 models are supported)",
            )));
        }
        "riqa.clean_core_model.v3" | "riqa.clean_core_ensemble.v3" => {}
        _ => {
            return Err(whereat::at(ZensimCError::InvalidConfig(
                "unsupported CleanCore model schema (expected riqa.clean_core_model.v3 or riqa.clean_core_ensemble.v3)",
            )));
        }
    }
    let color_space = match raw.color_space.as_deref() {
        None => {
            return Err(whereat::at(ZensimCError::InvalidConfig(
                "missing CleanCore v3 color_space",
            )));
        }
        Some("drw_a10") => {
            return Err(whereat::at(ZensimCError::InvalidConfig(
                "retired CleanCore v2.5 color_space drw_a10 (only drw_a05_okrat25 is supported)",
            )));
        }
        Some(slug) => CleanCoreColorSpace::from_slug(slug).ok_or_else(|| {
            whereat::at(ZensimCError::InvalidConfig("unknown CleanCore color_space"))
        })?,
    };
    let l2_kernel = match raw.l2_kernel.as_deref() {
        None => {
            return Err(whereat::at(ZensimCError::InvalidConfig(
                "missing CleanCore v3 l2_kernel",
            )));
        }
        Some(slug) => CleanCoreL2Kernel::from_slug(slug).ok_or_else(|| {
            whereat::at(ZensimCError::InvalidConfig("unknown CleanCore l2_kernel"))
        })?,
    };
    let mut model = match raw.schema.as_str() {
        "riqa.clean_core_model.v3" => {
            let spec: RawModelV3 = serde_json::from_str(json).map_err(|_| {
                whereat::at(ZensimCError::InvalidConfig(
                    "invalid riqa.clean_core_model.v3",
                ))
            })?;
            let model_version = validate_model_version(spec.model_version.clone())?;
            let head = build_head_v3(spec, false)?;
            let name = head.name.clone();
            let scale_kind = head.scale_kind;
            ZensimCModel::from_heads(name, model_version, scale_kind, vec![head], vec![1.0])
        }
        "riqa.clean_core_ensemble.v3" => {
            let spec: RawEnsembleV3 = serde_json::from_str(json).map_err(|_| {
                whereat::at(ZensimCError::InvalidConfig(
                    "invalid riqa.clean_core_ensemble.v3",
                ))
            })?;
            let ens_name = validate_model_name(spec.name, "CleanCoreEnsembleV3")?;
            let model_version = validate_model_version(spec.model_version)?;
            let mut heads = Vec::with_capacity(spec.members.len());
            for m in spec.members {
                if let Some(ref mcs) = m.color_space {
                    let parsed = CleanCoreColorSpace::from_slug(mcs).ok_or_else(|| {
                        whereat::at(ZensimCError::InvalidConfig(
                            "unknown ensemble member color_space",
                        ))
                    })?;
                    if parsed != color_space {
                        return Err(whereat::at(ZensimCError::InvalidConfig(
                            "ensemble member color_space mismatches envelope",
                        )));
                    }
                }
                if let Some(ref ml2) = m.l2_kernel {
                    let parsed = CleanCoreL2Kernel::from_slug(ml2).ok_or_else(|| {
                        whereat::at(ZensimCError::InvalidConfig(
                            "unknown ensemble member l2_kernel",
                        ))
                    })?;
                    if parsed != l2_kernel {
                        return Err(whereat::at(ZensimCError::InvalidConfig(
                            "ensemble member l2_kernel mismatches envelope",
                        )));
                    }
                }
                heads.push(build_head_v3(m, true)?);
            }
            build_ensemble(ens_name, model_version, heads, spec.weights)?
        }
        _ => unreachable!("schema pre-validated above"),
    };
    model.set_color_space(color_space);
    model.set_l2_kernel(l2_kernel);
    Ok(model)
}

fn build_ensemble(
    name: String,
    model_version: Option<String>,
    heads: Vec<CleanCoreHead>,
    raw_weights: Option<Vec<f64>>,
) -> ZensimCResult<ZensimCModel> {
    if heads.is_empty() {
        return Err(whereat::at(ZensimCError::InvalidConfig(
            "ensemble must have at least one member",
        )));
    }
    let scale_kind = heads[0].scale_kind;
    for h in &heads[1..] {
        if h.scale_kind != scale_kind {
            return Err(whereat::at(ZensimCError::InvalidConfig(
                "ensemble members must share scale_kind",
            )));
        }
    }
    let weights = if let Some(ws) = raw_weights {
        if ws.len() != heads.len() {
            return Err(whereat::at(ZensimCError::InvalidConfig(
                "ensemble weights length mismatch",
            )));
        }
        let mut sum = 0.0f64;
        for &w in &ws {
            if !w.is_finite() || w < 0.0 {
                return Err(whereat::at(ZensimCError::InvalidConfig(
                    "ensemble weights must be finite and non-negative",
                )));
            }
            sum += w;
        }
        if !sum.is_finite() || sum <= 0.0 {
            return Err(whereat::at(ZensimCError::InvalidConfig(
                "ensemble weights must have a finite positive sum",
            )));
        }
        let mut norm = Vec::with_capacity(ws.len());
        for w in ws {
            let nw = w / sum;
            if !nw.is_finite() {
                return Err(whereat::at(ZensimCError::InvalidConfig(
                    "normalized ensemble weight non-finite",
                )));
            }
            norm.push(nw);
        }
        norm
    } else {
        vec![1.0 / (heads.len() as f64); heads.len()]
    };
    Ok(ZensimCModel::from_heads(
        name,
        model_version,
        scale_kind,
        heads,
        weights,
    ))
}

fn invert_pos_vec(vs: &[f64], msg: &'static str) -> ZensimCResult<Vec<f64>> {
    let mut out = Vec::with_capacity(vs.len());
    for &v in vs {
        let inv = 1.0 / v;
        if !inv.is_finite() || inv <= 0.0 {
            return Err(whereat::at(ZensimCError::InvalidConfig(msg)));
        }
        out.push(inv);
    }
    Ok(out)
}

fn check_finite_weight_products(ws: &[f64], tr: &CleanCoreTransform) -> ZensimCResult<()> {
    let mut sum = 0.0f64;
    for (j, &w) in ws.iter().enumerate() {
        let prod = w * tr.small_signal_scale(j);
        if !prod.is_finite() {
            return Err(whereat::at(ZensimCError::InvalidConfig(
                "weight * transform scale overflows f64",
            )));
        }
        sum += w;
    }
    if !sum.is_finite() {
        return Err(whereat::at(ZensimCError::InvalidConfig(
            "feature weight sum overflows f64",
        )));
    }
    Ok(())
}

#[derive(Deserialize)]
struct RawJsonEnvelope {
    schema: String,
    #[serde(default)]
    color_space: Option<String>,
    #[serde(default)]
    l2_kernel: Option<String>,
}

#[derive(Deserialize)]
struct RawTransform {
    kind: String,
    p90: Option<Vec<f64>>,
    p99: Option<Vec<f64>>,
}

#[derive(Deserialize)]
struct RawEnsembleV3 {
    name: Option<String>,
    #[serde(default)]
    model_version: Option<String>,
    members: Vec<RawModelV3>,
    weights: Option<Vec<f64>>,
}

#[derive(Deserialize)]
struct RawModelV3 {
    #[serde(default)]
    schema: Option<String>,
    name: Option<String>,
    #[serde(default)]
    model_version: Option<String>,
    #[serde(default)]
    color_space: Option<String>,
    #[serde(default)]
    l2_kernel: Option<String>,
    feature_dim: usize,
    scale_kind: Option<String>,
    feature_names: Option<Vec<String>>,
    transform: RawTransform,
    #[serde(default)]
    sh_knots: Option<Vec<f64>>,
    #[serde(default)]
    sh_slopes: Option<Vec<Vec<f64>>>,
    n_heads: usize,
    w: Vec<Vec<f64>>,
    #[serde(default = "default_tau_one")]
    tau: f64,
    #[serde(default)]
    alpha_f1: Option<f64>,
    link: RawLink,
}

fn validate_model_version(raw: Option<String>) -> ZensimCResult<Option<String>> {
    match raw {
        None => Ok(None),
        Some(v) => {
            if v.is_empty()
                || v.len() > 64
                || !v
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'-' | b'_' | b'+'))
            {
                return Err(whereat::at(ZensimCError::InvalidConfig(
                    "model_version must be 1..=64 ASCII [A-Za-z0-9._+-] chars without whitespace",
                )));
            }
            Ok(Some(v))
        }
    }
}

fn validate_model_name(raw: Option<String>, default_name: &str) -> ZensimCResult<String> {
    match raw {
        None => Ok(default_name.to_string()),
        Some(name) => {
            if name.is_empty()
                || name.len() > 128
                || name.trim() != name
                || name
                    .chars()
                    .any(|c| c.is_control() || matches!(c, '/' | '@' | '#'))
            {
                return Err(whereat::at(ZensimCError::InvalidConfig(
                    "model name must be 1..=128 UTF-8 bytes, trimmed, without control chars or '/', '@', '#'",
                )));
            }
            Ok(name)
        }
    }
}

fn default_tau_one() -> f64 {
    1.0
}

#[derive(Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
enum RawLink {
    Identity {
        scale: Option<f64>,
    },
    LogPower {},
    #[serde(rename = "pwl_1d")]
    Pwl1D {
        knots: Vec<f64>,
        slopes: Vec<f64>,
    },
    RationalLinear {},
    #[serde(rename = "c3_pow_log_rat")]
    C3PowLogRat {
        scale: f64,
        h: f64,
        p: f64,
    },
}

fn check_pos_vec(v: Option<Vec<f64>>, dim: usize, msg: &'static str) -> ZensimCResult<Vec<f64>> {
    let v = v.ok_or_else(|| whereat::at(ZensimCError::InvalidConfig(msg)))?;
    if v.len() != dim || v.iter().any(|&x| !x.is_finite() || x <= 0.0) {
        return Err(whereat::at(ZensimCError::InvalidConfig(msg)));
    }
    Ok(v)
}

fn check_nonneg_vec(v: Vec<f64>, dim: usize, msg: &'static str) -> ZensimCResult<Vec<f64>> {
    if v.len() != dim || v.iter().any(|&x| !x.is_finite() || x < 0.0) {
        return Err(whereat::at(ZensimCError::InvalidConfig(msg)));
    }
    Ok(v)
}

fn parse_raw_link(raw_link: RawLink) -> ZensimCResult<CleanCoreLink> {
    match raw_link {
        RawLink::Identity { scale } => {
            let s = scale.unwrap_or(1.0);
            if !s.is_finite() || s <= 0.0 {
                return Err(whereat::at(ZensimCError::InvalidConfig(
                    "identity link scale must be finite and > 0",
                )));
            }
            Ok(CleanCoreLink::Identity { scale: s })
        }
        RawLink::LogPower {} | RawLink::RationalLinear {} => {
            Err(whereat::at(ZensimCError::InvalidConfig(
                "retired CleanCore v2.5 link kind (expected identity, pwl_1d, or c3_pow_log_rat)",
            )))
        }
        RawLink::Pwl1D { knots, slopes } => {
            if slopes.len() != knots.len() + 1 {
                return Err(whereat::at(ZensimCError::InvalidConfig(
                    "pwl_1d slopes.len() must equal knots.len() + 1",
                )));
            }
            let mut prev = 0.0f64;
            for &k in &knots {
                if !k.is_finite() || k <= prev {
                    return Err(whereat::at(ZensimCError::InvalidConfig(
                        "pwl_1d knots must be strictly increasing and > 0",
                    )));
                }
                prev = k;
            }
            if slopes.iter().any(|&s| !s.is_finite() || s < 0.0)
                || slopes.last().copied().unwrap_or(0.0) <= 0.0
            {
                return Err(whereat::at(ZensimCError::InvalidConfig(
                    "pwl_1d slopes must be finite, >= 0, with positive tail slope",
                )));
            }
            Ok(CleanCoreLink::Pwl1D { knots, slopes })
        }
        RawLink::C3PowLogRat { scale, h, p } => {
            if !scale.is_finite()
                || !h.is_finite()
                || !p.is_finite()
                || scale <= 0.0
                || h <= 0.0
                || p <= 0.0
                || !(scale / h).is_finite()
            {
                return Err(whereat::at(ZensimCError::InvalidConfig(
                    "invalid c3_pow_log_rat link parameters",
                )));
            }
            Ok(CleanCoreLink::C3PowLogRat { scale, h, p })
        }
    }
}

fn build_head_v3(spec: RawModelV3, is_ensemble_member: bool) -> ZensimCResult<CleanCoreHead> {
    if let Some(ref member_schema) = spec.schema {
        match member_schema.as_str() {
            "riqa.clean_core_model.v3" => {}
            "riqa.clean_core_model.v1"
            | "riqa.clean_core_model.v2"
            | "riqa.clean_core_ensemble.v1"
            | "riqa.clean_core_ensemble.v2" => {
                return Err(whereat::at(ZensimCError::InvalidConfig(
                    "retired CleanCore v1/v2 model schema (only v3 D=234 models are supported)",
                )));
            }
            _ => {
                return Err(whereat::at(ZensimCError::InvalidConfig(
                    "ensemble member schema must be riqa.clean_core_model.v3",
                )));
            }
        }
    }
    let head_name = validate_model_name(spec.name, "CleanCoreV3Model")?;
    let member_version = if is_ensemble_member {
        validate_model_version(spec.model_version)?
    } else {
        None
    };
    let d = spec.feature_dim;
    if d != D_CLEAN_V26 {
        return Err(whereat::at(ZensimCError::InvalidConfig(
            "CleanCore v3 feature_dim must be 234",
        )));
    }
    if let Some(ref fnames) = spec.feature_names {
        let expected = clean_v26_feature_names();
        if fnames.len() != d || fnames.iter().zip(expected.iter()).any(|(a, b)| a != b) {
            return Err(whereat::at(ZensimCError::InvalidConfig(
                "v3 feature_names do not match CleanCore D=234 feature ordering",
            )));
        }
    }
    let scale_kind = match spec.scale_kind.as_deref().unwrap_or("jnd") {
        "jnd" => ZensimCScaleKind::Jnd,
        "zero_aic" => ZensimCScaleKind::ZeroAic,
        _ => {
            return Err(whereat::at(ZensimCError::InvalidConfig(
                "scale_kind must be \"jnd\" or \"zero_aic\"",
            )));
        }
    };
    let h_cnt = spec.n_heads;
    if !(1..=8).contains(&h_cnt) {
        return Err(whereat::at(ZensimCError::InvalidConfig(
            "v3 n_heads must be in 1..=8",
        )));
    }
    if spec.w.len() != h_cnt {
        return Err(whereat::at(ZensimCError::InvalidConfig(
            "v3 w.len() must match n_heads",
        )));
    }
    if !spec.tau.is_finite() || spec.tau <= 0.0 || !(1.0 / spec.tau).is_finite() {
        return Err(whereat::at(ZensimCError::InvalidConfig(
            "v3 tau must be finite and > 0 with finite 1/tau",
        )));
    }
    let alpha_f1 = spec.alpha_f1.unwrap_or(0.0);
    if !alpha_f1.is_finite() || !(0.0..=10.0).contains(&alpha_f1) {
        return Err(whereat::at(ZensimCError::InvalidConfig(
            "v3 alpha_f1 must be finite and in [0.0, 10.0]",
        )));
    }

    let transform = match spec.transform.kind.to_ascii_lowercase().as_str() {
        "t1_weber_p99" => {
            let p90 = check_pos_vec(spec.transform.p90, d, "t1_weber_p99 requires positive p90")?;
            let p99 = check_pos_vec(spec.transform.p99, d, "t1_weber_p99 requires positive p99")?;
            let inv_p90 = invert_pos_vec(&p90, "t1_weber_p99 1/p90 overflows f64")?;
            let inv_p99 = invert_pos_vec(&p99, "t1_weber_p99 1/p99 overflows f64")?;
            let mut ratio_p99_p90 = Vec::with_capacity(d);
            for (&a, &b) in p99.iter().zip(&p90) {
                let r = a / b;
                if !r.is_finite() || r <= 0.0 {
                    return Err(whereat::at(ZensimCError::InvalidConfig(
                        "t1_weber_p99 p99/p90 overflows f64",
                    )));
                }
                ratio_p99_p90.push(r);
            }
            CleanCoreTransform::T1WeberP99 {
                inv_p99,
                ratio_p99_p90,
                inv_p90,
            }
        }
        _ => {
            return Err(whereat::at(ZensimCError::InvalidConfig(
                "v3 transform must be t1_weber_p99",
            )));
        }
    };

    let (sh_knots, sh_slopes) = match (spec.sh_knots, spec.sh_slopes) {
        (None, None) => (Vec::new(), Vec::new()),
        (Some(kn), Some(sl_all)) => {
            if kn.is_empty() {
                return Err(whereat::at(ZensimCError::InvalidConfig(
                    "v3 sh_knots must be non-empty when present",
                )));
            }
            let mut prev = 0.0f64;
            for &k in &kn {
                if !k.is_finite() || k <= prev {
                    return Err(whereat::at(ZensimCError::InvalidConfig(
                        "v3 sh_knots must be strictly increasing and > 0",
                    )));
                }
                prev = k;
            }
            if sl_all.len() != d {
                return Err(whereat::at(ZensimCError::InvalidConfig(
                    "v3 sh_slopes.len() must equal feature_dim",
                )));
            }
            let need = kn.len() + 1;
            for row in &sl_all {
                if !row.is_empty()
                    && (row.len() != need || row.iter().any(|&v| !v.is_finite() || v < 0.0))
                {
                    return Err(whereat::at(ZensimCError::InvalidConfig(
                        "v3 sh_slopes row must be empty or len sh_knots.len()+1 with all >= 0",
                    )));
                }
            }
            (kn, sl_all)
        }
        _ => {
            return Err(whereat::at(ZensimCError::InvalidConfig(
                "v3 sh_knots and sh_slopes must both be present or both omitted",
            )));
        }
    };

    let mut w = Vec::with_capacity(h_cnt);
    for row in spec.w {
        let checked = check_nonneg_vec(row, d, "v3 w must be len D, finite, >= 0")?;
        check_finite_weight_products(&checked, &transform)?;
        w.push(checked);
    }
    let link = parse_raw_link(spec.link)?;

    let mut w_photo = vec![0.0f64; d];
    let inv_h = 1.0 / (h_cnt as f64);
    for h in 0..h_cnt {
        for j in 0..d {
            w_photo[j] += inv_h * w[h][j];
        }
    }
    check_finite_weight_products(&w_photo, &transform)?;

    Ok(CleanCoreHead {
        name: head_name,
        member_version,
        scale_kind,
        transform,
        w_photo,
        alpha_f1,
        link,
        v3: CleanCoreV3Extra {
            n_heads: h_cnt,
            sh_knots,
            sh_slopes,
            w,
            tau: spec.tau,
        },
    })
}
