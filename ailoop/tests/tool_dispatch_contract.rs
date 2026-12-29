#![cfg(test)]

//! Contracts of tool dispatch seen from outside: which arguments the
//! gates see, which calls of a turn can run, what a
//! resumed step answers, what a suspended or aborted step leaves queued
//! and where progress updates and injected messages land.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use ailoop::{
    AssistantBlock, CallState, CancellationToken, ChatMiddleware, ChatRequest, FinishReason,
    Inbound, Message, Resume, ResumeDecision, RunConfig, RunControl, RunId, StepId, StepInfo,
    StreamChunk, SuspendedCall, Suspension, ToolCallInfo, ToolContext, ToolDecision,
    ToolDefinition, ToolDyn, ToolProgress, ToolResultContent, Usage, UserBlock, advanced::run_chat,
};
use ailoop_core::testing::ScriptedModel;
use ailoop_tools::ToolRegistry;
use async_trait::async_trait;
use futures::StreamExt;
use serde_json::{Value, json};

fn turn_finished(reason: FinishReason) -> StreamChunk {
    StreamChunk::TurnFinished {
        reason,
        usage: Usage::default(),
        service_tier: None,
        model: None,
    }
}

fn tool_turn(calls: &[(&str, &str)]) -> Vec<StreamChunk> {
    let mut chunks = Vec::new();
    for (id, name) in calls {
        chunks.push(StreamChunk::ToolCallStarted {
            call_id: (*id).into(),
            name: (*name).into(),
        });
        chunks.push(StreamChunk::ToolCallFinished {
            call_id: (*id).into(),
            name: (*name).into(),
            args: json!({}),
        });
    }
    chunks.push(turn_finished(FinishReason::ToolUse));
    chunks
}

fn text_turn(text: &str) -> Vec<StreamChunk> {
    vec![
        StreamChunk::TextDelta { delta: text.into() },
        turn_finished(FinishReason::EndTurn),
    ]
}

#[derive(Clone, Copy, Default)]
enum Does {
    #[default]
    Return,
    Activate(&'static str),
    ReportProgress,
}

#[derive(Default)]
struct Work {
    name: &'static str,
    does: Does,
    cancels_run: Option<CancellationToken>,
    runs: AtomicUsize,
}

impl Work {
    fn new(name: &'static str) -> Self {
        Self {
            name,
            ..Self::default()
        }
    }
}

#[async_trait]
impl ToolDyn for Work {
    fn name(&self) -> &str {
        self.name
    }

    fn tool_definition(&self) -> ToolDefinition {
        ToolDefinition::new(
            self.name,
            "test tool",
            json!({"type":"object","properties":{}}),
            vec![],
        )
    }

    async fn call(&self, _: Value, ctx: &ToolContext) -> ToolResultContent {
        self.runs.fetch_add(1, Ordering::SeqCst);
        match self.does {
            Does::Return => {}
            Does::Activate(name) => ctx.tools().activate(name).expect("registered tool"),
            Does::ReportProgress => ctx.progress(ToolProgress::message("almost")),
        }
        if let Some(token) = &self.cancels_run {
            token.cancel();
        }
        ToolResultContent::text("done")
    }
}

fn registry(tools: impl IntoIterator<Item = Arc<Work>>) -> ToolRegistry {
    let mut registry = ToolRegistry::new();
    for tool in tools {
        registry.register(tool).expect("unique name");
    }
    registry
}

async fn run(
    model: &ScriptedModel,
    messages: Vec<Message>,
    tools: &ToolRegistry,
    config: RunConfig,
) -> Vec<StreamChunk> {
    run_chat(model, messages, tools, config)
        .await
        .expect("run_chat should start")
        .map(|chunk| chunk.expect("no error"))
        .collect()
        .await
}

fn hi() -> Vec<Message> {
    vec![Message::user("hi")]
}

fn run_finished(chunks: &[StreamChunk]) -> (&FinishReason, &[Message]) {
    match chunks.last() {
        Some(StreamChunk::RunFinished {
            reason,
            new_messages,
            ..
        }) => (reason, new_messages),
        other => panic!("expected RunFinished last, got {other:?}"),
    }
}

/// `(call_id, content, cancelled)` of every `ToolResult` chunk.
fn result_chunks(chunks: &[StreamChunk]) -> Vec<(&str, &ToolResultContent, bool)> {
    chunks
        .iter()
        .filter_map(|chunk| match chunk {
            StreamChunk::ToolResult {
                call_id,
                content,
                cancelled,
                ..
            } => Some((call_id.as_str(), content, *cancelled)),
            _ => None,
        })
        .collect()
}

fn suspended(calls: &[(&str, &str, CallState)]) -> (Vec<Message>, Suspension) {
    let blocks = calls
        .iter()
        .map(|(id, name, _)| AssistantBlock::tool_call(*id, *name, json!({})))
        .collect();
    let messages = vec![Message::user("hi"), Message::Assistant { blocks }];
    let calls = calls
        .iter()
        .map(|(id, name, state)| SuspendedCall::new(*id, *name, json!({}), state.clone()))
        .collect();
    (
        messages,
        Suspension::new(RunId::default(), StepId::new(), calls),
    )
}

fn deferred() -> CallState {
    CallState::Deferred {
        reason: "ask".into(),
    }
}

fn resuming(suspension: Suspension, id: &str, decision: ResumeDecision) -> RunConfig {
    let mut config = RunConfig::default();
    config.resume =
        Some(Resume::new(suspension, [(id.to_string(), decision)]).expect("matching decisions"));
    config
}

struct Defers;

#[async_trait]
impl ChatMiddleware for Defers {
    async fn on_before_tool_call(&self, _: &ToolCallInfo, _: &Value) -> ToolDecision {
        ToolDecision::Defer {
            reason: "ask".into(),
        }
    }
}

struct Rewrites;

#[async_trait]
impl ChatMiddleware for Rewrites {
    async fn on_before_tool_call_mut(&self, _: &ToolCallInfo, args: &mut Value) {
        args["rewritten"] = json!(true);
    }
}

#[derive(Default)]
struct SeesArgs(Mutex<Vec<Value>>);

#[async_trait]
impl ChatMiddleware for SeesArgs {
    async fn on_before_tool_call(&self, _: &ToolCallInfo, args: &Value) -> ToolDecision {
        self.0.lock().unwrap().push(args.clone());
        ToolDecision::Continue
    }
}

#[tokio::test]
async fn a_gate_sees_what_a_later_middleware_rewrote() {
    let gate = Arc::new(SeesArgs::default());
    let mut config = RunConfig::default();
    config.middlewares = vec![gate.clone(), Arc::new(Rewrites)];
    let model = ScriptedModel::new([tool_turn(&[("t1", "work")]), text_turn("end")]);
    let tools = registry([Arc::new(Work::new("work"))]);

    run(&model, hi(), &tools, config).await;

    assert_eq!(*gate.0.lock().unwrap(), [json!({"rewritten": true})]);
}

#[tokio::test]
async fn a_tool_activated_by_an_earlier_call_of_the_turn_runs() {
    let activator = Arc::new(Work {
        does: Does::Activate("late"),
        ..Work::new("activator")
    });
    let late = Arc::new(Work::new("late"));
    let mut tools = registry([activator, late.clone()]);
    tools.deactivate("late").expect("registered tool");
    let model = ScriptedModel::new([
        tool_turn(&[("t1", "activator"), ("t2", "late")]),
        text_turn("end"),
    ]);

    run(&model, hi(), &tools, RunConfig::default()).await;

    assert_eq!(late.runs.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn a_call_answered_in_the_suspended_run_gets_no_result_chunk_on_resume() {
    let answered = CallState::Answered {
        content: ToolResultContent::text("kept"),
    };
    let (messages, suspension) = suspended(&[("t1", "work", answered), ("t2", "work", deferred())]);
    let config = resuming(suspension, "t2", ResumeDecision::Approve);
    let model = ScriptedModel::new([text_turn("end")]);
    let tools = registry([Arc::new(Work::new("work"))]);

    let chunks = run(&model, messages, &tools, config).await;

    let ids: Vec<&str> = result_chunks(&chunks).iter().map(|r| r.0).collect();
    assert_eq!(ids, ["t2"]);
}

struct CancelsOtherCall {
    control: RunControl,
    other: &'static str,
}

#[async_trait]
impl ChatMiddleware for CancelsOtherCall {
    async fn on_before_tool_call(&self, _: &ToolCallInfo, _: &Value) -> ToolDecision {
        assert!(self.control.cancel_tool(self.other));
        ToolDecision::Continue
    }
}

#[tokio::test]
async fn an_answer_given_on_resume_is_not_marked_cancelled() {
    let (messages, suspension) = suspended(&[
        ("t1", "work", CallState::Waiting),
        ("t2", "work", deferred()),
    ]);
    let answer = ToolResultContent::text("from the caller");
    let decision = ResumeDecision::Answer {
        content: answer.clone(),
    };
    let control = RunControl::new();
    let mut config = resuming(suspension, "t2", decision);
    config.control = Some(control.clone());
    config.middlewares = vec![Arc::new(CancelsOtherCall {
        control,
        other: "t2",
    })];
    let model = ScriptedModel::new([text_turn("end")]);
    let tools = registry([Arc::new(Work::new("work"))]);

    let chunks = run(&model, messages, &tools, config).await;

    assert_eq!(result_chunks(&chunks)[1], ("t2", &answer, false));
}

#[tokio::test]
async fn an_approved_call_to_a_tool_that_is_gone_is_answered_as_not_found() {
    let (messages, suspension) = suspended(&[("t1", "gone", deferred())]);
    let config = resuming(suspension, "t1", ResumeDecision::Approve);
    let model = ScriptedModel::new([text_turn("end")]);
    let tools = registry([Arc::new(Work::new("work"))]);

    let chunks = run(&model, messages, &tools, config).await;

    assert_eq!(run_finished(&chunks).0, &FinishReason::EndTurn);
    assert_eq!(
        result_chunks(&chunks),
        [(
            "t1",
            &ToolResultContent::error("Tool 'gone' not found. Available tools: [work]"),
            false
        )]
    );
}

#[tokio::test]
async fn an_update_sent_as_the_call_returns_precedes_its_result() {
    let reporter = Arc::new(Work {
        does: Does::ReportProgress,
        ..Work::new("work")
    });
    let model = ScriptedModel::new([tool_turn(&[("t1", "work")]), text_turn("end")]);

    let chunks = run(&model, hi(), &registry([reporter]), RunConfig::default()).await;

    let order: Vec<&str> = chunks
        .iter()
        .filter_map(|chunk| match chunk {
            StreamChunk::ToolProgress { .. } => Some("progress"),
            StreamChunk::ToolResult { .. } => Some("result"),
            _ => None,
        })
        .collect();
    assert_eq!(order, ["progress", "result"]);
}

fn queued(control: &RunControl) -> Vec<String> {
    control.take_pending().into_iter().map(|m| m.id).collect()
}

#[tokio::test]
async fn a_suspending_step_leaves_the_queued_messages() {
    let control = RunControl::new();
    control.push(Inbound::text("m1", "steer"));
    let mut config = RunConfig::default();
    config.control = Some(control.clone());
    config.middlewares = vec![Arc::new(Defers)];
    let model = ScriptedModel::new([tool_turn(&[("t1", "work")])]);
    let tools = registry([Arc::new(Work::new("work"))]);

    let chunks = run(&model, hi(), &tools, config).await;

    assert_eq!(run_finished(&chunks).0, &FinishReason::Suspended);
    assert_eq!(queued(&control), ["m1"]);
}

#[tokio::test]
async fn an_aborted_step_leaves_the_queued_messages() {
    let control = RunControl::new();
    control.push(Inbound::text("m1", "steer"));
    let token = CancellationToken::new();
    let tool = Arc::new(Work {
        cancels_run: Some(token.clone()),
        ..Work::new("work")
    });
    let mut config = RunConfig::default();
    config.control = Some(control.clone());
    config.cancellation = Some(token);
    let model = ScriptedModel::new([tool_turn(&[("t1", "work")])]);

    let chunks = run(&model, hi(), &registry([tool]), config).await;

    assert!(matches!(run_finished(&chunks).0, FinishReason::Aborted(_)));
    assert_eq!(queued(&control), ["m1"]);
}

#[tokio::test]
async fn a_suspended_call_can_no_longer_be_cancelled() {
    let control = RunControl::new();
    let mut config = RunConfig::default();
    config.control = Some(control.clone());
    config.middlewares = vec![Arc::new(Defers)];
    let model = ScriptedModel::new([tool_turn(&[("t1", "work")])]);
    let tools = registry([Arc::new(Work::new("work"))]);
    let mut stream = run_chat(&model, hi(), &tools, config)
        .await
        .expect("run_chat should start");

    loop {
        let chunk = stream.next().await.expect("the run suspends");
        if matches!(chunk.expect("no error"), StreamChunk::RunSuspended { .. }) {
            break;
        }
    }

    assert!(!control.cancel_tool("t1"));
}

#[derive(Default)]
struct Requests(Mutex<Vec<Vec<Message>>>);

#[async_trait]
impl ChatMiddleware for Requests {
    async fn on_chat_request(&self, _: &StepInfo, req: &mut ChatRequest) {
        self.0.lock().unwrap().push(req.messages.clone());
    }
}

/// An empty turn adds no assistant message, so what is injected after
/// it is a second user message in a row, not merged into the first.
#[tokio::test]
async fn a_message_injected_after_an_empty_turn_is_a_user_message_of_its_own() {
    let control = RunControl::new();
    control.push(Inbound::text("m1", "steer"));
    let requests = Arc::new(Requests::default());
    let mut config = RunConfig::default();
    config.control = Some(control);
    config.middlewares = vec![requests.clone()];
    let model = ScriptedModel::new([vec![turn_finished(FinishReason::EndTurn)], text_turn("end")]);

    run(&model, hi(), &ToolRegistry::new(), config).await;

    let injected = Message::User {
        blocks: vec![UserBlock::text("steer")],
    };
    assert_eq!(
        requests.0.lock().unwrap()[1],
        [Message::user("hi"), injected]
    );
}
