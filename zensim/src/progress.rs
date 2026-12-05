//! Scoped observation: never retain caller controls or complete their phase.
//!
//! B preparation counts RGB rows, luma/moment rows at each scale, and color
//! tile rows. Candidate walks count active scale-0 rows once (excluding halo
//! replay). A counts conversion rows and pyramid scales or produced strips.
//! Every exact leaf flushes its `Paced` reporter before completing its scope.
//! `StopOnly::borrowed` keeps the existing non-static borrowed Stop contract;
//! `NoPulse` leaves `Paced` inactive, avoiding callbacks in the hot loops.
use crate::ZensimError;
use how_far::{Complete, PhaseSpec, ProgressExt, Pulse, Stages, Total};
use std::sync::OnceLock;

pub(crate) fn with_stop<T>(
    stop: Option<&dyn enough::Stop>,
    work: impl FnOnce(&dyn Pulse) -> T,
) -> T {
    match stop {
        Some(stop) => work(&how_far::StopOnly::borrowed(stop)),
        None => work(&how_far::NoPulse),
    }
}
pub(crate) fn stage<T>(
    pulse: &dyn Pulse,
    name: &'static str,
    total: u64,
    work: impl FnOnce(&dyn Pulse) -> Result<T, ZensimError>,
) -> Result<T, ZensimError> {
    if pulse.live().is_none() {
        return work(&how_far::NoPulse);
    }
    let mut stages = Stages::new(pulse, &[PhaseSpec::new(name, 1, Total::Exact(total))]);
    let result = stages.run(work);
    stages.complete(result)
}

/// Older extraction walks return partial accumulators after stopping. Retain
/// the first reason even for a one-shot callback, then discard partial output.
pub(crate) struct Latched<'a> {
    pulse: &'a dyn Pulse,
    reason: OnceLock<enough::StopReason>,
}
impl<'a> Latched<'a> {
    pub(crate) fn new(pulse: &'a dyn Pulse) -> Self {
        Self {
            pulse,
            reason: OnceLock::new(),
        }
    }
}
impl enough::Stop for Latched<'_> {
    fn check(&self) -> Result<(), enough::StopReason> {
        if let Some(reason) = self.reason.get() {
            return Err(*reason);
        }
        self.pulse.check().inspect_err(|reason| {
            let _ = self.reason.set(*reason);
        })
    }
    fn may_stop(&self) -> bool {
        self.pulse.may_stop()
    }
}
impl how_far::Report for Latched<'_> {
    fn advance(&self, n: u64) {
        self.pulse.advance(n)
    }
    fn may_report(&self) -> bool {
        self.pulse.may_report()
    }
}
impl Pulse for Latched<'_> {
    fn split(
        &self,
        e: how_far::Execution,
        p: &[PhaseSpec<'_>],
    ) -> Result<Vec<how_far::Child<'_>>, how_far::PlanError> {
        self.pulse.split(e, p)
    }
    fn record_issue(&self, e: how_far::PlanError) {
        self.pulse.record_issue(e)
    }
    fn start(&self) -> Result<(), how_far::PlanError> {
        self.pulse.start()
    }
    fn set_total(&self, t: Total) -> Result<(), how_far::PlanError> {
        self.pulse.set_total(t)
    }
}
