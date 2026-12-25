//! Why the engine cut off a tool call or did not run it: see
//! [`EngineStop`].

use crate::stream::AbortReason;

/// Why the engine cut off a tool call, or did not run it, and so has to
/// answer it with a text of its own.
///
/// The `stopped_result` method of the tool traits and
/// [`RunConfig::stopped_result`](crate::RunConfig::stopped_result)
/// receive it to say what the model reads in that case.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum EngineStop {
    /// [`RunControl::cancel_tool`](crate::RunControl::cancel_tool)
    /// stopped the call before the tool was invoked.
    CancelledBeforeRun,
    /// [`RunControl::cancel_tool`](crate::RunControl::cancel_tool)
    /// stopped the call while the tool ran, or the tool cancelled its own
    /// token (`ToolContext::cancellation`) while it ran and the call had
    /// not been moved to the background. The tool may have had its effect
    /// already.
    CancelledWhileRunning,
    /// The run was aborted before the call ran.
    NotRun(AbortReason),
    /// The run was aborted while the call ran. The tool may have had its
    /// effect already.
    AbortedWhileRunning(AbortReason),
    /// The call has an output, but the run was aborted before the
    /// `after` hooks finished processing it, so the output is not shown.
    ResultWithheld(AbortReason),
    /// The call was running when a resumed run failed or was dropped.
    /// The suspension that is put back records this as the call's
    /// result. The tool may have had its effect already.
    InterruptedOnResume,
    /// [`RunControl::cancel_background_tool`](crate::RunControl::cancel_background_tool)
    /// stopped a call that had been moved to the background, or the tool
    /// cancelled its own token after the move. The tool may have had its
    /// effect already.
    CancelledInBackground,
    /// A suspended run was abandoned while the call had no result yet.
    AbandonedSuspension {
        /// The reason given when abandoning the suspension.
        reason: String,
    },
}
