#![cfg(test)]

use ailoop::{AbortReason, CancelPolicy, EngineStop, ToolDyn, ToolResultContent, ailoop_tool};

fn describe(why: &EngineStop) -> Option<ToolResultContent> {
    Some(ToolResultContent::text(format!("top: {why:?}")))
}

mod texts {
    pub mod es {
        use ailoop::{EngineStop, ToolResultContent};

        pub fn stopped(why: &EngineStop) -> Option<ToolResultContent> {
            match why {
                EngineStop::AbandonedSuspension { reason } => {
                    Some(ToolResultContent::text(format!("abandonada: {reason}")))
                }
                EngineStop::NotRun(_) => None,
                other => Some(ToolResultContent::text(format!("detenida: {other:?}"))),
            }
        }
    }
}

#[ailoop_tool(description = "plain path", stopped_result = describe)]
async fn plain(x: i32) -> i32 {
    x
}

#[ailoop_tool(
    stopped_result = texts::es::stopped,
    name = "renamed_tool",
    description = "module path",
    cancel_await
)]
async fn nested(x: i32) -> i32 {
    x
}

#[ailoop_tool(description = "absolute path", stopped_result = crate::texts::es::stopped)]
fn rooted() {}

#[ailoop_tool(description = "function named like the method", stopped_result = stopped_result)]
async fn shadowing() {}

fn stopped_result(_why: &EngineStop) -> Option<ToolResultContent> {
    Some(ToolResultContent::text("free function"))
}

#[ailoop_tool(description = "no stopped_result")]
async fn silent() {}

#[test]
fn stopped_result_returns_the_function_text_for_the_reason_received() {
    let tool: &dyn ToolDyn = &Plain;
    for why in [
        EngineStop::CancelledBeforeRun,
        EngineStop::NotRun(AbortReason::Cancelled),
    ] {
        assert_eq!(tool.stopped_result(&why), describe(&why));
    }
}

#[test]
fn stopped_result_accepts_a_module_path_next_to_other_arguments() {
    let tool: &dyn ToolDyn = &Nested;
    assert_eq!(tool.tool_definition().name, "renamed_tool");
    assert_eq!(tool.cancel_policy(), CancelPolicy::Await);

    let abandoned = EngineStop::AbandonedSuspension {
        reason: "user left".into(),
    };
    assert_eq!(
        tool.stopped_result(&abandoned),
        Some(ToolResultContent::text("abandonada: user left"))
    );
    assert_eq!(
        tool.stopped_result(&EngineStop::NotRun(AbortReason::Cancelled)),
        None
    );
}

#[test]
fn stopped_result_accepts_a_path_from_the_crate_root() {
    let tool: &dyn ToolDyn = &Rooted;
    assert_eq!(
        tool.stopped_result(&EngineStop::InterruptedOnResume),
        Some(ToolResultContent::text("detenida: InterruptedOnResume"))
    );
}

#[test]
fn stopped_result_calls_a_free_function_named_like_the_method() {
    let tool: &dyn ToolDyn = &Shadowing;
    assert_eq!(
        tool.stopped_result(&EngineStop::CancelledInBackground),
        Some(ToolResultContent::text("free function"))
    );
}

#[test]
fn a_tool_without_stopped_result_returns_none() {
    let tool: &dyn ToolDyn = &Silent;
    assert_eq!(
        tool.stopped_result(&EngineStop::CancelledWhileRunning),
        None
    );
}
