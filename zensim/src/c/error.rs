//! Typed, `#[non_exhaustive]` error surface with `whereat::At` provenance and `enough::StopReason`
//! cancellation support. Zero internal SIMD crate types are exposed.

use core::fmt;

/// Error returned by fallible, cancellation-aware Zensim-C preparation and scoring APIs.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ZensimCError {
    /// Operation was cancelled via `how_far::Pulse` / `enough::Stop`.
    Stopped(enough::StopReason),
    /// Reference or distorted input contained `NaN` or `±Inf`.
    NonFiniteInput,
    /// Invalid image buffer length, stride, or color-kind combination.
    InvalidInput(&'static str),
    /// Reference and distorted inputs had mismatched dimensions.
    DimensionMismatch {
        expected: (usize, usize),
        actual: (usize, usize),
    },
    /// Invalid model or scoring configuration.
    InvalidConfig(&'static str),
    /// Fallible buffer allocation failed (out of memory or capacity overflow).
    AllocationFailed(&'static str),
}

impl fmt::Display for ZensimCError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::Stopped(reason) => write!(f, "zensimc operation stopped: {reason:?}"),
            Self::NonFiniteInput => {
                f.write_str("zensimc input contained non-finite (NaN/Inf) pixel")
            }
            Self::InvalidInput(msg) => write!(f, "zensimc invalid input: {msg}"),
            Self::DimensionMismatch { expected, actual } => write!(
                f,
                "zensimc dimension mismatch: expected {}x{}, got {}x{}",
                expected.0, expected.1, actual.0, actual.1
            ),
            Self::InvalidConfig(msg) => write!(f, "zensimc invalid configuration: {msg}"),
            Self::AllocationFailed(what) => write!(f, "zensimc allocation failed: {what}"),
        }
    }
}

impl core::error::Error for ZensimCError {}

impl From<enough::StopReason> for ZensimCError {
    fn from(reason: enough::StopReason) -> Self {
        Self::Stopped(reason)
    }
}

/// Result alias using `whereat::At<ZensimCError>` for lightweight error-site tracking.
pub type ZensimCResult<T> = core::result::Result<T, whereat::At<ZensimCError>>;

#[inline]
#[track_caller]
pub(crate) fn check_pulse(pulse: Option<&dyn how_far::Pulse>) -> ZensimCResult<()> {
    if let Some(p) = pulse
        && let Err(reason) = p.check()
    {
        return Err(whereat::at(ZensimCError::Stopped(reason)));
    }
    Ok(())
}

/// Fallibly allocate a zero-initialized `Vec<f32>` of length `len`, returning
/// [`ZensimCError::AllocationFailed`] instead of aborting on OOM.
#[inline]
#[track_caller]
pub(crate) fn try_vec_f32(len: usize, what: &'static str) -> ZensimCResult<alloc::vec::Vec<f32>> {
    let mut v = alloc::vec::Vec::new();
    v.try_reserve_exact(len)
        .map_err(|_| whereat::at(ZensimCError::AllocationFailed(what)))?;
    v.resize(len, 0.0f32);
    Ok(v)
}

/// Fallibly allocate an empty `Vec<T>` with exact capacity `cap`, returning
/// [`ZensimCError::AllocationFailed`] instead of aborting on OOM.
#[inline]
#[track_caller]
pub(crate) fn try_vec_with_capacity<T>(
    cap: usize,
    what: &'static str,
) -> ZensimCResult<alloc::vec::Vec<T>> {
    let mut v = alloc::vec::Vec::new();
    v.try_reserve_exact(cap)
        .map_err(|_| whereat::at(ZensimCError::AllocationFailed(what)))?;
    Ok(v)
}
