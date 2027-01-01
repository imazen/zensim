//! Compact, zero-dependency, fail-closed little-endian binary serialization (`ZSC1`) for
//! [`ZensimCModel`] weights.
//!
//! Guarantees bit-identical `f64` round-trip and verifies the 64-bit model content fingerprint
//! on load, keeping default `zensim` builds completely free of `serde` / `serde_json`.

use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use crate::c::bin4_l2::CleanCoreL2Kernel;
use crate::c::color_space::CleanCoreColorSpace;
use crate::c::error::{ZensimCError, ZensimCResult};
use crate::c::model::{
    CleanCoreHead, CleanCoreLink, CleanCoreTransform, CleanCoreV3Extra, ZensimCModel,
    ZensimCScaleKind,
};
use crate::c::v26::D_CLEAN_V26;

const MAGIC: &[u8; 4] = b"ZSC1";
const FORMAT_VERSION: u16 = 1;
const MAX_MEMBERS: usize = 64;
const MAX_HEADS: usize = 8;
const MAX_KNOTS: usize = 64;

fn err(msg: &'static str) -> whereat::At<ZensimCError> {
    whereat::at(ZensimCError::InvalidConfig(msg))
}

fn validate_model_name(name: String) -> ZensimCResult<String> {
    if name.is_empty()
        || name.len() > 128
        || name.trim() != name
        || name
            .chars()
            .any(|c| c.is_control() || matches!(c, '/' | '@' | '#'))
    {
        return Err(err("invalid ZSC1 model name"));
    }
    Ok(name)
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
                return Err(err("invalid ZSC1 model_version"));
            }
            Ok(Some(v))
        }
    }
}

fn encode_scale_kind(k: ZensimCScaleKind) -> u8 {
    match k {
        ZensimCScaleKind::Jnd => 0,
        ZensimCScaleKind::ZeroAic => 1,
    }
}

fn decode_scale_kind(b: u8) -> ZensimCResult<ZensimCScaleKind> {
    match b {
        0 => Ok(ZensimCScaleKind::Jnd),
        1 => Ok(ZensimCScaleKind::ZeroAic),
        _ => Err(err("unknown ZSC1 scale_kind")),
    }
}

fn encode_color_space(cs: CleanCoreColorSpace) -> u8 {
    match cs {
        CleanCoreColorSpace::DrwCoA05OkRat25 => 0,
    }
}

fn decode_color_space(b: u8) -> ZensimCResult<CleanCoreColorSpace> {
    match b {
        0 => Ok(CleanCoreColorSpace::DrwCoA05OkRat25),
        _ => Err(err("unknown ZSC1 color_space")),
    }
}

fn encode_l2_kernel(k: CleanCoreL2Kernel) -> u8 {
    match k {
        CleanCoreL2Kernel::Haar2x2 => 0,
        CleanCoreL2Kernel::Bin4Deriv4 => 1,
        CleanCoreL2Kernel::Bin4Grad4 => 2,
    }
}

fn decode_l2_kernel(b: u8) -> ZensimCResult<CleanCoreL2Kernel> {
    match b {
        0 => Ok(CleanCoreL2Kernel::Haar2x2),
        1 => Ok(CleanCoreL2Kernel::Bin4Deriv4),
        2 => Ok(CleanCoreL2Kernel::Bin4Grad4),
        _ => Err(err("unknown ZSC1 l2_kernel")),
    }
}

struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    const fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn take(&mut self, n: usize) -> ZensimCResult<&'a [u8]> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| err("ZSC1 length overflow"))?;
        if end > self.buf.len() {
            return Err(err("truncated ZSC1 payload"));
        }
        let s = &self.buf[self.pos..end];
        self.pos = end;
        Ok(s)
    }

    fn u8(&mut self) -> ZensimCResult<u8> {
        Ok(self.take(1)?[0])
    }

    fn u16(&mut self) -> ZensimCResult<u16> {
        let b = self.take(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    fn u64(&mut self) -> ZensimCResult<u64> {
        let b = self.take(8)?;
        Ok(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn f64(&mut self) -> ZensimCResult<f64> {
        Ok(f64::from_bits(self.u64()?))
    }

    fn str_owned(&mut self) -> ZensimCResult<String> {
        let len = self.u16()? as usize;
        let bytes = self.take(len)?;
        let s = core::str::from_utf8(bytes).map_err(|_| err("invalid UTF-8 in ZSC1 string"))?;
        Ok(String::from(s))
    }

    fn opt_str(&mut self) -> ZensimCResult<Option<String>> {
        let len = self.u16()? as usize;
        if len == 0 {
            return Ok(None);
        }
        let bytes = self.take(len)?;
        let s = core::str::from_utf8(bytes).map_err(|_| err("invalid UTF-8 in ZSC1 string"))?;
        Ok(Some(String::from(s)))
    }

    fn pos_f64_vec(&mut self, n: usize, msg: &'static str) -> ZensimCResult<Vec<f64>> {
        let mut out = Vec::new();
        out.try_reserve_exact(n)
            .map_err(|_| whereat::at(ZensimCError::AllocationFailed("ZSC1 f64 vec")))?;
        for _ in 0..n {
            let v = self.f64()?;
            if !v.is_finite() || v <= 0.0 {
                return Err(err(msg));
            }
            out.push(v);
        }
        Ok(out)
    }
}

fn push_str(out: &mut Vec<u8>, s: &str) {
    let bytes = s.as_bytes();
    out.extend_from_slice(&(bytes.len() as u16).to_le_bytes());
    out.extend_from_slice(bytes);
}

fn push_opt_str(out: &mut Vec<u8>, s: Option<&str>) {
    match s {
        Some(v) => push_str(out, v),
        None => out.extend_from_slice(&0u16.to_le_bytes()),
    }
}

fn push_f64(out: &mut Vec<u8>, v: f64) {
    out.extend_from_slice(&v.to_bits().to_le_bytes());
}

/// Serialize a validated [`ZensimCModel`] into compact, deterministic `ZSC1` binary bytes.
pub(crate) fn encode_model_binary(model: &ZensimCModel) -> Vec<u8> {
    let mut out = Vec::with_capacity(8192);
    out.extend_from_slice(MAGIC);
    out.extend_from_slice(&FORMAT_VERSION.to_le_bytes());
    out.push(encode_scale_kind(model.scale_kind()));
    out.push(encode_color_space(model.color_space_internal()));
    out.push(encode_l2_kernel(model.l2_kernel_internal()));
    push_str(&mut out, model.name());
    push_opt_str(&mut out, model.model_version());

    let members = model.members_internal();
    let member_weights = model.member_weights_internal();
    out.extend_from_slice(&(members.len() as u16).to_le_bytes());
    for &w in member_weights {
        push_f64(&mut out, w);
    }

    for head in members {
        push_str(&mut out, &head.name);
        push_opt_str(&mut out, head.member_version.as_deref());
        out.push(encode_scale_kind(head.scale_kind));
        push_f64(&mut out, head.alpha_f1);

        match &head.transform {
            CleanCoreTransform::T1WeberP99 {
                inv_p99,
                ratio_p99_p90,
                inv_p90,
            } => {
                out.push(1u8);
                for &v in inv_p99 {
                    push_f64(&mut out, v);
                }
                for &v in ratio_p99_p90 {
                    push_f64(&mut out, v);
                }
                for &v in inv_p90 {
                    push_f64(&mut out, v);
                }
            }
        }

        let v3 = &head.v3;
        out.push(v3.n_heads as u8);
        push_f64(&mut out, v3.tau);
        out.extend_from_slice(&(v3.sh_knots.len() as u16).to_le_bytes());
        for &k in &v3.sh_knots {
            push_f64(&mut out, k);
        }
        if v3.sh_knots.is_empty() {
            out.extend_from_slice(&0u16.to_le_bytes());
        } else {
            let non_empty: Vec<(usize, &[f64])> = v3
                .sh_slopes
                .iter()
                .enumerate()
                .filter_map(|(j, row)| (!row.is_empty()).then_some((j, row.as_slice())))
                .collect();
            out.extend_from_slice(&(non_empty.len() as u16).to_le_bytes());
            for (j, row) in non_empty {
                out.extend_from_slice(&(j as u16).to_le_bytes());
                for &sv in row {
                    push_f64(&mut out, sv);
                }
            }
        }

        for row in &v3.w {
            let nz: Vec<(usize, f64)> = row
                .iter()
                .enumerate()
                .filter_map(|(j, &val)| (val != 0.0).then_some((j, val)))
                .collect();
            out.extend_from_slice(&(nz.len() as u16).to_le_bytes());
            for (j, val) in nz {
                out.extend_from_slice(&(j as u16).to_le_bytes());
                push_f64(&mut out, val);
            }
        }

        match &head.link {
            CleanCoreLink::Identity { scale } => {
                out.push(1u8);
                push_f64(&mut out, *scale);
            }
            CleanCoreLink::Pwl1D { knots, slopes } => {
                out.push(3u8);
                out.extend_from_slice(&(knots.len() as u16).to_le_bytes());
                for &k in knots {
                    push_f64(&mut out, k);
                }
                for &s in slopes {
                    push_f64(&mut out, s);
                }
            }
            CleanCoreLink::C3PowLogRat { scale, h, p } => {
                out.push(5u8);
                push_f64(&mut out, *scale);
                push_f64(&mut out, *h);
                push_f64(&mut out, *p);
            }
        }
    }

    out.extend_from_slice(&model.content_fingerprint().to_le_bytes());
    out
}

/// Parse and strictly validate a `ZSC1` binary model payload.
pub(crate) fn decode_model_binary(bytes: &[u8]) -> ZensimCResult<ZensimCModel> {
    let mut r = Reader::new(bytes);
    if r.take(4)? != MAGIC {
        return Err(err("invalid ZSC1 magic header"));
    }
    let version = r.u16()?;
    if version != FORMAT_VERSION {
        return Err(err("unsupported ZSC1 format version"));
    }
    let scale_kind = decode_scale_kind(r.u8()?)?;
    let color_space = decode_color_space(r.u8()?)?;
    let l2_kernel = decode_l2_kernel(r.u8()?)?;
    let name = validate_model_name(r.str_owned()?)?;
    let model_version = validate_model_version(r.opt_str()?)?;

    let member_count = r.u16()? as usize;
    if member_count == 0 || member_count > MAX_MEMBERS {
        return Err(err("ZSC1 member_count out of range"));
    }
    let mut raw_weights = Vec::with_capacity(member_count);
    let mut w_sum = 0.0f64;
    for _ in 0..member_count {
        let mw = r.f64()?;
        if !mw.is_finite() || mw < 0.0 {
            return Err(err("ZSC1 member weight must be finite and >= 0"));
        }
        w_sum += mw;
        raw_weights.push(mw);
    }
    if !w_sum.is_finite() || w_sum <= 0.0 {
        return Err(err("ZSC1 member weights must have positive finite sum"));
    }
    let member_weights = if (w_sum - 1.0).abs() == 0.0 {
        raw_weights
    } else {
        raw_weights.into_iter().map(|w| w / w_sum).collect()
    };

    let mut members = Vec::with_capacity(member_count);
    for _ in 0..member_count {
        let h_name = validate_model_name(r.str_owned()?)?;
        let h_ver = validate_model_version(r.opt_str()?)?;
        let h_scale = decode_scale_kind(r.u8()?)?;
        if h_scale != scale_kind {
            return Err(err("ZSC1 member scale_kind mismatches header"));
        }
        let alpha_f1 = r.f64()?;
        if !alpha_f1.is_finite() || !(0.0..=10.0).contains(&alpha_f1) {
            return Err(err("ZSC1 alpha_f1 out of [0, 10]"));
        }

        let tr_kind = r.u8()?;
        if tr_kind != 1 {
            return Err(err("unsupported ZSC1 transform kind"));
        }
        let inv_p99 = r.pos_f64_vec(D_CLEAN_V26, "ZSC1 inv_p99 must be finite > 0")?;
        let ratio_p99_p90 = r.pos_f64_vec(D_CLEAN_V26, "ZSC1 ratio_p99_p90 must be finite > 0")?;
        let inv_p90 = r.pos_f64_vec(D_CLEAN_V26, "ZSC1 inv_p90 must be finite > 0")?;
        let transform = CleanCoreTransform::T1WeberP99 {
            inv_p99,
            ratio_p99_p90,
            inv_p90,
        };

        let n_heads = r.u8()? as usize;
        if !(1..=MAX_HEADS).contains(&n_heads) {
            return Err(err("ZSC1 n_heads out of 1..=8"));
        }
        let tau = r.f64()?;
        if !tau.is_finite() || tau <= 0.0 || !(1.0 / tau).is_finite() {
            return Err(err("ZSC1 tau must be finite > 0"));
        }

        let n_knots = r.u16()? as usize;
        if n_knots > MAX_KNOTS {
            return Err(err("ZSC1 sh_knots count out of range"));
        }
        let mut sh_knots = Vec::with_capacity(n_knots);
        let mut prev_k = 0.0f64;
        for _ in 0..n_knots {
            let k = r.f64()?;
            if !k.is_finite() || k <= prev_k {
                return Err(err("ZSC1 sh_knots must be strictly increasing > 0"));
            }
            prev_k = k;
            sh_knots.push(k);
        }

        let n_sh_rows = r.u16()? as usize;
        let sh_slopes = if n_knots == 0 {
            if n_sh_rows != 0 {
                return Err(err("ZSC1 sh_slopes non-empty with zero sh_knots"));
            }
            Vec::new()
        } else {
            if n_sh_rows > D_CLEAN_V26 {
                return Err(err("ZSC1 sh_slopes row count out of range"));
            }
            let mut rows = vec![Vec::new(); D_CLEAN_V26];
            let mut prev_col: Option<usize> = None;
            for _ in 0..n_sh_rows {
                let col = r.u16()? as usize;
                if col >= D_CLEAN_V26 || prev_col.is_some_and(|p| col <= p) {
                    return Err(err("ZSC1 sh_slopes column index invalid or unsorted"));
                }
                prev_col = Some(col);
                let mut sl = Vec::with_capacity(n_knots + 1);
                for _ in 0..=n_knots {
                    let v = r.f64()?;
                    if !v.is_finite() || v < 0.0 {
                        return Err(err("ZSC1 sh_slope must be finite >= 0"));
                    }
                    sl.push(v);
                }
                rows[col] = sl;
            }
            rows
        };

        let mut w = Vec::with_capacity(n_heads);
        for _ in 0..n_heads {
            let nz = r.u16()? as usize;
            if nz > D_CLEAN_V26 {
                return Err(err("ZSC1 weight count out of range"));
            }
            let mut row = vec![0.0f64; D_CLEAN_V26];
            let mut prev_col: Option<usize> = None;
            let mut w_row_sum = 0.0f64;
            for _ in 0..nz {
                let col = r.u16()? as usize;
                if col >= D_CLEAN_V26 || prev_col.is_some_and(|p| col <= p) {
                    return Err(err("ZSC1 weight column index invalid or unsorted"));
                }
                prev_col = Some(col);
                let val = r.f64()?;
                if !val.is_finite()
                    || val < 0.0
                    || !(val * transform.small_signal_scale(col)).is_finite()
                {
                    return Err(err("ZSC1 weight invalid or overflows f64"));
                }
                w_row_sum += val;
                row[col] = val;
            }
            if !w_row_sum.is_finite() {
                return Err(err("ZSC1 feature weight sum overflows f64"));
            }
            w.push(row);
        }

        let link_kind = r.u8()?;
        let link = match link_kind {
            1 => {
                let scale = r.f64()?;
                if !scale.is_finite() || scale <= 0.0 {
                    return Err(err("ZSC1 identity link scale invalid"));
                }
                CleanCoreLink::Identity { scale }
            }
            3 => {
                let k_len = r.u16()? as usize;
                if k_len > MAX_KNOTS {
                    return Err(err("ZSC1 pwl_1d knots count out of range"));
                }
                let mut knots = Vec::with_capacity(k_len);
                let mut prev = 0.0f64;
                for _ in 0..k_len {
                    let k = r.f64()?;
                    if !k.is_finite() || k <= prev {
                        return Err(err("ZSC1 pwl_1d knots must be strictly increasing > 0"));
                    }
                    prev = k;
                    knots.push(k);
                }
                let mut slopes = Vec::with_capacity(k_len + 1);
                for _ in 0..=k_len {
                    let s = r.f64()?;
                    if !s.is_finite() || s < 0.0 {
                        return Err(err("ZSC1 pwl_1d slopes must be finite >= 0"));
                    }
                    slopes.push(s);
                }
                if slopes.last().copied().unwrap_or(0.0) <= 0.0 {
                    return Err(err("ZSC1 pwl_1d tail slope must be > 0"));
                }
                CleanCoreLink::Pwl1D { knots, slopes }
            }
            5 => {
                let scale = r.f64()?;
                let h = r.f64()?;
                let p = r.f64()?;
                if !scale.is_finite()
                    || !h.is_finite()
                    || !p.is_finite()
                    || scale <= 0.0
                    || h <= 0.0
                    || p <= 0.0
                    || !(scale / h).is_finite()
                {
                    return Err(err("ZSC1 c3_pow_log_rat parameters invalid"));
                }
                CleanCoreLink::C3PowLogRat { scale, h, p }
            }
            _ => return Err(err("unknown ZSC1 link kind")),
        };

        let mut w_photo = vec![0.0f64; D_CLEAN_V26];
        let inv_h = 1.0 / (n_heads as f64);
        for row in &w {
            for j in 0..D_CLEAN_V26 {
                w_photo[j] += inv_h * row[j];
            }
        }
        let mut wp_sum = 0.0f64;
        for (j, &wp) in w_photo.iter().enumerate() {
            if !(wp * transform.small_signal_scale(j)).is_finite() {
                return Err(err("ZSC1 w_photo * transform overflows f64"));
            }
            wp_sum += wp;
        }
        if !wp_sum.is_finite() {
            return Err(err("ZSC1 w_photo sum overflows f64"));
        }

        members.push(CleanCoreHead {
            name: h_name,
            member_version: h_ver,
            scale_kind: h_scale,
            transform,
            w_photo,
            alpha_f1,
            link,
            v3: CleanCoreV3Extra {
                n_heads,
                sh_knots,
                sh_slopes,
                w,
                tau,
            },
        });
    }

    let expected_fp = r.u64()?;
    if r.pos != bytes.len() {
        return Err(err("unexpected trailing bytes in ZSC1 payload"));
    }

    let mut model =
        ZensimCModel::from_heads(name, model_version, scale_kind, members, member_weights);
    model.set_color_space(color_space);
    model.set_l2_kernel(l2_kernel);
    if model.content_fingerprint() != expected_fp {
        return Err(err("ZSC1 fingerprint checksum mismatch"));
    }
    Ok(model)
}
