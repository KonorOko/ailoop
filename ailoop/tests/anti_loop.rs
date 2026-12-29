#![cfg(test)]

//! Engine-level integration tests for `AntiLoop`. The unit-style tests
//! in `anti_loop.rs` itself would call hooks directly, which cannot
//! catch a regression where the engine stops invoking the right hook on
//! the right chunk; these tests drive `run_chat` end-to-end against a
//! `ScriptedModel` so the full middleware contract is exercised.

use std::sync::Arc;

use ailoop::{AntiLoop, Message, ToolDefinition, ToolResultContent, advanced::run_chat};
use ailoop_core::testing::ScriptedModel;
use ailoop_core::{
    AbortReason, ChatMiddleware, FinishReason, RunConfig, RunFinishedInfo, RunId, StepId,
    StreamChunk, ToolCallInfo, ToolDecision, Usage,
};
use ailoop_tools::{ToolContext, ToolDyn, ToolRegistry};
use futures::StreamExt;
use serde_json::{Value, json};

struct GetWeather;

#[async_trait::async_trait]
impl ToolDyn for GetWeather {
    fn name(&self) -> &str {
        "get_weather"
    }
    fn tool_definition(&self) -> ToolDefinition {
        ToolDefinition::new(
            "get_weather",
            "stub",
            json!({"type":"object","properties":{},"required":[]}),
            vec![],
        )
    }
    async fn call(&self, _: Value, _ctx: &ToolContext) -> ToolResultContent {
        ToolResultContent::text("sunny")
    }
}

/// One turn that emits a tool call with the given id/args plus a text
/// preamble. The engine treats `FinishReason::ToolUse` as "keep
/// iterating", so chaining N of these in a `ScriptedModel` produces an
/// N-iteration run.
fn tool_turn(id: &str, args: Value, text: Option<&str>) -> Vec<StreamChunk> {
    let mut chunks = Vec::new();
    if let Some(t) = text {
        chunks.push(StreamChunk::TextDelta { delta: t.into() });
    }
    chunks.push(StreamChunk::ToolCallStarted {
        call_id: id.into(),
        name: "get_weather".into(),
    });
    chunks.push(StreamChunk::ToolCallFinished {
        call_id: id.into(),
        name: "get_weather".into(),
        args,
    });
    chunks.push(StreamChunk::TurnFinished {
        reason: FinishReason::ToolUse,
        usage: Usage::default(),
        service_tier: None,
        model: None,
    });
    chunks
}

fn registry_with_weather() -> ToolRegistry {
    let mut r = ToolRegistry::new();
    r.register(Arc::new(GetWeather)).unwrap();
    r
}

async fn collect_finish_reason(model: ScriptedModel, mw: Arc<AntiLoop>) -> FinishReason {
    let registry = registry_with_weather();
    let mut config = RunConfig::default();
    config.middlewares = vec![mw];
    let stream = run_chat(&model, vec![Message::user("hi")], &registry, config)
        .await
        .expect("run_chat should start");
    let chunks: Vec<_> = stream.collect().await;
    chunks
        .into_iter()
        .find_map(|c| match c {
            Ok(StreamChunk::RunFinished { reason, .. }) => Some(reason),
            _ => None,
        })
        .expect("run should emit RunFinished")
}

#[tokio::test]
async fn tool_call_loop_aborts_on_third_identical_call() {
    let turns = (0..3).map(|i| tool_turn(&format!("toolu_{i}"), json!({}), None));
    let model = ScriptedModel::new(turns);
    let mw = Arc::new(AntiLoop::new());

    let reason = collect_finish_reason(model, mw).await;
    match reason {
        FinishReason::Aborted(AbortReason::ToolTerminated {
            tool_name,
            reason: r,
            ..
        }) => {
            assert_eq!(tool_name, "get_weather");
            assert!(
                r.starts_with("anti-loop: tool 'get_weather' called"),
                "got: {r}"
            );
            assert!(r.contains("3 times"), "got: {r}");
        }
        other => panic!("expected Aborted, got {other:?}"),
    }
}

#[tokio::test]
async fn tool_call_loop_does_not_fire_with_distinct_args() {
    let turns = vec![
        tool_turn("toolu_a", json!({"q": "a"}), None),
        tool_turn("toolu_b", json!({"q": "b"}), None),
        tool_turn("toolu_c", json!({"q": "c"}), None),
        vec![StreamChunk::TurnFinished {
            reason: FinishReason::EndTurn,
            usage: Usage::default(),
            service_tier: None,
            model: None,
        }],
    ];
    let model = ScriptedModel::new(turns);
    let mw = Arc::new(AntiLoop::new());

    let reason = collect_finish_reason(model, mw).await;
    assert!(
        matches!(reason, FinishReason::EndTurn),
        "different args must not trip the detector, got {reason:?}",
    );
}

#[tokio::test]
async fn tool_call_loop_does_not_fire_below_threshold() {
    let turns = vec![
        tool_turn("toolu_a", json!({}), None),
        tool_turn("toolu_b", json!({}), None),
        vec![StreamChunk::TurnFinished {
            reason: FinishReason::EndTurn,
            usage: Usage::default(),
            service_tier: None,
            model: None,
        }],
    ];
    let model = ScriptedModel::new(turns);
    let mw = Arc::new(AntiLoop::new());

    let reason = collect_finish_reason(model, mw).await;
    assert!(
        matches!(reason, FinishReason::EndTurn),
        "two identical calls must not trip default threshold of 3, got {reason:?}",
    );
}

#[tokio::test]
async fn text_loop_aborts_after_three_identical_turns() {
    let turns = vec![
        tool_turn("toolu_a", json!({"q": "a"}), Some("checking now")),
        tool_turn("toolu_b", json!({"q": "b"}), Some("checking now")),
        tool_turn("toolu_c", json!({"q": "c"}), Some("checking now")),
    ];
    let model = ScriptedModel::new(turns);
    let mw = Arc::new(AntiLoop::new());

    let reason = collect_finish_reason(model, mw).await;
    match reason {
        FinishReason::Aborted(AbortReason::ToolTerminated { reason: r, .. }) => {
            assert!(
                r.starts_with("anti-loop: assistant text repeated identically across"),
                "args differ per turn, so only the text path may fire, got: {r}"
            );
            assert!(r.contains("3 turns"), "got: {r}");
        }
        other => panic!("expected Aborted, got {other:?}"),
    }
}

#[tokio::test]
async fn state_clears_between_runs_so_second_run_re_arms() {
    let mw = Arc::new(AntiLoop::new());

    let model1 =
        ScriptedModel::new((0..3).map(|i| tool_turn(&format!("toolu_{i}"), json!({}), None)));
    let reason1 = collect_finish_reason(model1, mw.clone()).await;
    assert!(
        matches!(reason1, FinishReason::Aborted(_)),
        "first run should abort on the loop, got {reason1:?}",
    );

    let model2 =
        ScriptedModel::new((0..3).map(|i| tool_turn(&format!("toolu2_{i}"), json!({}), None)));
    let reason2 = collect_finish_reason(model2, mw).await;
    match reason2 {
        FinishReason::Aborted(AbortReason::ToolTerminated { reason: r, .. }) => {
            assert!(r.contains("3 times"), "got: {r}")
        }
        other => panic!("expected Aborted on second run, got {other:?}"),
    }
}

#[tokio::test]
async fn a_finished_run_leaves_no_streak_behind() {
    let mw = AntiLoop::new().with_max_repeated_tool_calls(2);
    let run_id = RunId::default();
    let call = |id: &str| ToolCallInfo::new(run_id.clone(), StepId::new(), id, "get_weather");

    let first = mw.on_before_tool_call(&call("toolu_a"), &json!({})).await;
    assert!(matches!(first, ToolDecision::Continue), "got {first:?}");

    mw.on_run_finished(&RunFinishedInfo::new(
        &run_id,
        &FinishReason::EndTurn,
        &Usage::default(),
        &[],
    ))
    .await;

    let after = mw.on_before_tool_call(&call("toolu_b"), &json!({})).await;
    assert!(
        matches!(after, ToolDecision::Continue),
        "the same call under the same run id starts a new streak, got {after:?}"
    );
}

#[tokio::test]
async fn threshold_zero_disables_tool_call_detector() {
    let turns: Vec<Vec<StreamChunk>> = (0..4)
        .map(|i| tool_turn(&format!("toolu_{i}"), json!({}), None))
        .chain(std::iter::once(vec![StreamChunk::TurnFinished {
            reason: FinishReason::EndTurn,
            usage: Usage::default(),
            service_tier: None,
            model: None,
        }]))
        .collect();
    let model = ScriptedModel::new(turns);
    let mw = Arc::new(AntiLoop::new().with_max_repeated_tool_calls(0));

    let reason = collect_finish_reason(model, mw).await;
    assert!(
        matches!(reason, FinishReason::EndTurn),
        "threshold 0 must disable the detector even for many identical calls, got {reason:?}",
    );
}

#[tokio::test]
async fn custom_text_predicate_starts_with_fires() {
    let turns = vec![
        tool_turn("toolu_a", json!({"q": "a"}), Some("step")),
        tool_turn("toolu_b", json!({"q": "b"}), Some("step done")),
        tool_turn("toolu_c", json!({"q": "c"}), Some("step done extra")),
    ];
    let model = ScriptedModel::new(turns);
    let mw = Arc::new(
        AntiLoop::new()
            .with_text_predicate(|prev, current| current.starts_with(prev))
            .with_max_repeated_tool_calls(0),
    );

    let reason = collect_finish_reason(model, mw).await;
    match reason {
        FinishReason::Aborted(AbortReason::ToolTerminated { reason: r, .. }) => assert!(
            r.starts_with("anti-loop: assistant text repeated identically across"),
            "the tool-call detector is off, so only the text path may fire, got: {r}"
        ),
        other => panic!("expected Aborted from custom predicate, got {other:?}"),
    }
}

/// Custom identity callback that collapses cosmetic variation
/// (whitespace field changes) between otherwise-equal tool calls. The
/// default detector would see three distinct `args` and never trip; the
/// identity callback keys equivalence on `path` alone so the streak
/// builds and the run aborts at the third call.
#[tokio::test]
async fn custom_tool_call_identity_collapses_cosmetic_variation() {
    let turns = vec![
        tool_turn(
            "toolu_a",
            json!({"path": "/etc/hosts", "whitespace": " "}),
            None,
        ),
        tool_turn(
            "toolu_b",
            json!({"path": "/etc/hosts", "whitespace": "  "}),
            None,
        ),
        tool_turn(
            "toolu_c",
            json!({"path": "/etc/hosts", "whitespace": "   "}),
            None,
        ),
    ];
    let model = ScriptedModel::new(turns);
    let mw = Arc::new(AntiLoop::new().with_tool_call_identity(|name, args| {
        let path = args
            .get("path")
            .and_then(|v| v.as_str())
            .unwrap_or_default();
        format!("{name}|{path}")
    }));

    let reason = collect_finish_reason(model, mw).await;
    match reason {
        FinishReason::Aborted(AbortReason::ToolTerminated { reason: r, .. }) => {
            assert!(
                r.starts_with("anti-loop: tool 'get_weather' with identity '"),
                "reason should surface the identity prefix, got: {r}"
            );
            assert!(
                r.contains("get_weather|/etc/hosts"),
                "reason should embed the computed identity string, got: {r}"
            );
            assert!(r.contains("3 times"), "got: {r}");
        }
        other => panic!("expected Aborted from custom identity, got {other:?}"),
    }
}

/// Sanity check that the default path is unchanged when no identity
/// callback is configured: structurally equal args fire at the threshold
/// with the legacy "identical args" reason. Complements the existing
/// `tool_call_loop_aborts_on_third_identical_call`, which uses `json!({})`,
/// by using a non-trivial args payload assembled from differently ordered
/// keys (relying on `serde_json::Value` `PartialEq` ignoring key order).
#[tokio::test]
async fn default_tool_call_identity_preserves_legacy_reason() {
    let turns = vec![
        tool_turn("toolu_a", json!({"path": "/tmp", "mode": "r"}), None),
        tool_turn("toolu_b", json!({"mode": "r", "path": "/tmp"}), None),
        tool_turn("toolu_c", json!({"path": "/tmp", "mode": "r"}), None),
    ];
    let model = ScriptedModel::new(turns);
    let mw = Arc::new(AntiLoop::new());

    let reason = collect_finish_reason(model, mw).await;
    match reason {
        FinishReason::Aborted(AbortReason::ToolTerminated { reason: r, .. }) => {
            assert!(
                r.starts_with("anti-loop: tool 'get_weather' called"),
                "default path must keep its reason wording, got: {r}"
            );
            assert!(r.contains("identical args"), "got: {r}");
            assert!(
                !r.contains("identity"),
                "default path must not mention identity, got: {r}"
            );
        }
        other => panic!("expected Aborted, got {other:?}"),
    }
}

/// A change in computed identity must reset the streak. Fires three
/// distinct identities, then three identical ones — the run must reach
/// the second batch (no premature abort) and only abort once the same
/// identity has repeated up to the threshold.
#[tokio::test]
async fn custom_tool_call_identity_change_resets_streak() {
    let turns = vec![
        tool_turn("toolu_a", json!({"path": "/a"}), None),
        tool_turn("toolu_b", json!({"path": "/b"}), None),
        tool_turn("toolu_c", json!({"path": "/c"}), None),
        tool_turn("toolu_d", json!({"path": "/c"}), None),
        tool_turn("toolu_e", json!({"path": "/c"}), None),
    ];
    let model = ScriptedModel::new(turns);
    let mw = Arc::new(AntiLoop::new().with_tool_call_identity(|name, args| {
        let path = args
            .get("path")
            .and_then(|v| v.as_str())
            .unwrap_or_default();
        format!("{name}|{path}")
    }));

    let reason = collect_finish_reason(model, mw).await;
    match reason {
        FinishReason::Aborted(AbortReason::ToolTerminated { reason: r, .. }) => {
            assert!(
                r.contains("get_weather|/c"),
                "the firing identity should be the repeated one, got: {r}"
            );
            assert!(r.contains("3 times"), "got: {r}");
        }
        other => panic!("expected Aborted on streak rebuild, got {other:?}"),
    }
}

/// Exercises the public surface end-to-end: register `AntiLoop` via the
/// `ConversationBuilder` middleware entry point and ensure the wiring
/// keeps `ToolDecision::Continue` as the default for non-looping calls.
#[tokio::test]
async fn anti_loop_wires_through_conversation_builder() {
    use ailoop::Conversation;

    let model = ScriptedModel::new([vec![StreamChunk::TurnFinished {
        reason: FinishReason::EndTurn,
        usage: Usage::default(),
        service_tier: None,
        model: None,
    }]]);

    let mut conv = Conversation::builder(model)
        .middleware(Arc::new(AntiLoop::new()))
        .build()
        .expect("builder should succeed");
    let outcome = conv.run("hi").await.expect("run should complete");
    assert!(matches!(outcome.finish_reason, FinishReason::EndTurn));
}
