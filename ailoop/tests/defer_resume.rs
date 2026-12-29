#![cfg(test)]

//! `ToolDecision::Defer`: a gate suspends the run mid-step instead of
//! waiting for an approval, the conversation keeps the suspension (in
//! its snapshot too), and `resume` finishes the step with a decision per
//! deferred call: approved calls run with the stored arguments, denied
//! ones are answered, waiting ones take their gates, and nothing that
//! already ran runs again.

use std::collections::HashSet;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use ailoop::{
    CallState, ChatMiddleware, ChatRequest, Conversation, ConversationBuilder,
    ConversationSnapshot, EngineError, FinishReason, Message, ResumeDecision, ResumeError, RunId,
    RunOptions, RunStartInfo, StepInfo, StreamChunk, SubAgentTool, ToolCallInfo, ToolDecision,
    ToolDefinition, ToolResultContent, Usage, UserBlock,
};
use ailoop_core::testing::{ScriptedError, ScriptedModel};
use ailoop_tools::{ToolContext, ToolDyn};
use futures::StreamExt;
use serde_json::{Value, json};

/// Counts its calls and keeps the arguments of the last one.
struct Probe {
    name: &'static str,
    safe: bool,
    calls: AtomicUsize,
    last_args: Mutex<Option<Value>>,
}

impl Probe {
    fn new(name: &'static str) -> Arc<Self> {
        Self::with_safety(name, false)
    }
    fn with_safety(name: &'static str, safe: bool) -> Arc<Self> {
        Arc::new(Self {
            name,
            safe,
            calls: AtomicUsize::new(0),
            last_args: Mutex::new(None),
        })
    }
    fn calls(&self) -> usize {
        self.calls.load(Ordering::SeqCst)
    }
}

#[async_trait::async_trait]
impl ToolDyn for Probe {
    fn name(&self) -> &str {
        self.name
    }
    fn tool_definition(&self) -> ToolDefinition {
        ToolDefinition::new(self.name, "probe", json!({"type": "object"}), vec![])
    }
    fn concurrency_safe(&self) -> bool {
        self.safe
    }
    async fn call(&self, args: Value, ctx: &ToolContext) -> ToolResultContent {
        self.calls.fetch_add(1, Ordering::SeqCst);
        *self.last_args.lock().unwrap() = Some(args);
        ToolResultContent::text(format!("{} ran", ctx.call_id()))
    }
}

/// Defers every call to a tool in `defer`, stamps `"seen": true` into
/// the arguments first (as a sanitizer would), and logs the tool hooks
/// and the runs it sees.
#[derive(Default)]
struct Gate {
    defer: HashSet<&'static str>,
    log: Mutex<Vec<String>>,
    resumed_from: Mutex<Vec<Option<RunId>>>,
    finished: AtomicUsize,
    requests: Mutex<Vec<Vec<Message>>>,
}

impl Gate {
    fn deferring(names: &[&'static str]) -> Arc<Self> {
        Arc::new(Self {
            defer: names.iter().copied().collect(),
            ..Self::default()
        })
    }
    fn log(&self) -> Vec<String> {
        self.log.lock().unwrap().clone()
    }
}

#[async_trait::async_trait]
impl ChatMiddleware for Gate {
    async fn on_run_started(&self, run: &RunStartInfo<'_>) -> ailoop::HookAction {
        self.resumed_from
            .lock()
            .unwrap()
            .push(run.config.resumed_from.clone());
        ailoop::HookAction::Continue
    }
    async fn on_chat_request(&self, _step: &StepInfo, req: &mut ChatRequest) {
        self.requests.lock().unwrap().push(req.messages.clone());
    }
    async fn on_before_tool_call_mut(&self, _call: &ToolCallInfo, args: &mut Value) {
        args["seen"] = json!(true);
    }
    async fn on_before_tool_call(&self, call: &ToolCallInfo, _args: &Value) -> ToolDecision {
        self.log
            .lock()
            .unwrap()
            .push(format!("before:{}", call.call_id));
        if self.defer.contains(call.name.as_str()) {
            return ToolDecision::Defer {
                reason: format!("{} needs approval", call.name),
            };
        }
        ToolDecision::Continue
    }
    async fn on_after_tool_call(&self, call: &ToolCallInfo, _: &Value, _: &ToolResultContent) {
        self.log
            .lock()
            .unwrap()
            .push(format!("after:{}", call.call_id));
    }
    async fn on_run_finished(&self, _run: &ailoop::RunFinishedInfo<'_>) {
        self.finished.fetch_add(1, Ordering::SeqCst);
    }
}

fn calls_turn(calls: &[(&str, &str)]) -> Vec<StreamChunk> {
    let mut chunks = Vec::new();
    for (id, name) in calls {
        chunks.push(StreamChunk::ToolCallStarted {
            call_id: (*id).into(),
            name: (*name).into(),
        });
        chunks.push(StreamChunk::ToolCallFinished {
            call_id: (*id).into(),
            name: (*name).into(),
            args: json!({"target": *id}),
        });
    }
    chunks.push(StreamChunk::TurnFinished {
        reason: FinishReason::ToolUse,
        usage: Usage::default(),
        service_tier: None,
        model: None,
    });
    chunks
}

fn text_turn(text: &str) -> Vec<StreamChunk> {
    vec![
        StreamChunk::TextDelta { delta: text.into() },
        StreamChunk::TurnFinished {
            reason: FinishReason::EndTurn,
            usage: Usage::default(),
            service_tier: None,
            model: None,
        },
    ]
}

struct Setup {
    chat: Conversation<ScriptedModel>,
    gate: Arc<Gate>,
    read: Arc<Probe>,
    delete: Arc<Probe>,
}

fn setup(turns: Vec<Vec<StreamChunk>>, defer: &[&'static str], concurrency: usize) -> Setup {
    setup_behind(None, turns, defer, concurrency)
}

/// [`setup`] with `first` ahead of the deferring gate.
fn setup_behind(
    first: Option<Arc<dyn ChatMiddleware>>,
    turns: Vec<Vec<StreamChunk>>,
    defer: &[&'static str],
    concurrency: usize,
) -> Setup {
    let gate = Gate::deferring(defer);
    let read = Probe::with_safety("read", concurrency > 1);
    let delete = Probe::with_safety("delete", concurrency > 1);
    let mut builder = Conversation::builder(ScriptedModel::new(turns))
        .tool_dyn(read.clone())
        .tool_dyn(delete.clone());
    if let Some(first) = first {
        builder = builder.middleware(first);
    }
    let chat = builder
        .middleware(gate.clone())
        .tool_concurrency(concurrency)
        .build()
        .expect("build");
    Setup {
        chat,
        gate,
        read,
        delete,
    }
}

fn states(chat: &Conversation<ScriptedModel>) -> Vec<(String, &'static str)> {
    chat.suspension()
        .expect("suspended")
        .calls
        .iter()
        .map(|c| {
            let state = match c.state {
                CallState::Answered { .. } => "answered",
                CallState::Deferred { .. } => "deferred",
                CallState::Waiting => "waiting",
                _ => "other",
            };
            (c.call_id.clone(), state)
        })
        .collect()
}

fn tool_result_ids(message: &Message) -> Vec<String> {
    match message {
        Message::User { blocks } => blocks
            .iter()
            .filter_map(|b| match b {
                UserBlock::ToolResult { call_id, .. } => Some(call_id.clone()),
                _ => None,
            })
            .collect(),
        _ => vec![],
    }
}

fn result_text(history: &[Message], id: &str) -> Option<String> {
    history.iter().find_map(|m| match m {
        Message::User { blocks } => blocks.iter().find_map(|b| match b {
            UserBlock::ToolResult {
                call_id, content, ..
            } if call_id == id => content.as_text().map(str::to_string),
            _ => None,
        }),
        _ => None,
    })
}

/// Every `tool_use` in the history has its `tool_result` right after.
fn assert_no_orphans(history: &[Message]) {
    for (i, message) in history.iter().enumerate() {
        if let Message::Assistant { blocks } = message {
            let ids: Vec<String> = blocks
                .iter()
                .filter_map(|b| match b {
                    ailoop::AssistantBlock::ToolCall { call_id, .. } => Some(call_id.clone()),
                    _ => None,
                })
                .collect();
            if !ids.is_empty() {
                let next = history.get(i + 1).expect("tool calls need results");
                assert_eq!(tool_result_ids(next), ids);
            }
        }
    }
}

/// A deferred call suspends the run: the calls before it keep their
/// result, the ones after it wait with their gates not yet run, and the
/// conversation refuses a new run until it is resumed.
#[tokio::test]
async fn defer_suspends_the_run_mid_step() {
    let mut s = setup(
        vec![calls_turn(&[
            ("t1", "read"),
            ("t2", "delete"),
            ("t3", "read"),
        ])],
        &["delete"],
        1,
    );
    let mut stream = s.chat.stream("clean up").await.expect("starts");
    let mut kinds = Vec::new();
    while let Some(chunk) = stream.next().await {
        match chunk.expect("no error") {
            StreamChunk::RunSuspended { .. } => kinds.push("suspended"),
            StreamChunk::RunFinished { reason, .. } => {
                assert_eq!(reason, FinishReason::Suspended);
                kinds.push("finished");
            }
            _ => {}
        }
    }
    drop(stream);

    assert_eq!(kinds, ["suspended", "finished"]);
    assert_eq!(
        states(&s.chat),
        [
            ("t1".into(), "answered"),
            ("t2".into(), "deferred"),
            ("t3".into(), "waiting")
        ]
    );
    let pending: Vec<_> = s.chat.suspension().unwrap().pending().collect();
    assert_eq!(pending.len(), 1);
    assert_eq!(pending[0].args, json!({"target": "t2", "seen": true}));
    assert_eq!((s.read.calls(), s.delete.calls()), (1, 0));
    assert_eq!(s.gate.log(), ["before:t1", "after:t1", "before:t2"]);
    assert_eq!(s.gate.finished.load(Ordering::SeqCst), 1);
    assert!(matches!(
        s.chat.messages().last(),
        Some(Message::Assistant { .. })
    ));

    let err = s.chat.run("anything else?").await.unwrap_err();
    assert!(matches!(err.kind(), EngineError::Suspended));
}

/// Approving runs the call with the stored arguments, without its
/// `before` hooks; the waiting call takes its gates; the call that
/// already ran does not run again; the model gets every result of the
/// step in one message, in order.
#[tokio::test]
async fn approve_runs_the_stored_call_and_finishes_the_step() {
    let mut s = setup(
        vec![
            calls_turn(&[("t1", "read"), ("t2", "delete"), ("t3", "read")]),
            text_turn("done"),
        ],
        &["delete"],
        1,
    );
    let first = s.chat.run("clean up").await.expect("runs");
    assert_eq!(first.finish_reason, FinishReason::Suspended);

    let outcome = s
        .chat
        .resume([("t2".into(), ResumeDecision::Approve)])
        .await
        .expect("resumes");

    assert_eq!(outcome.finish_reason, FinishReason::EndTurn);
    assert!(s.chat.suspension().is_none());
    assert_eq!((s.read.calls(), s.delete.calls()), (2, 1));
    assert_eq!(
        *s.delete.last_args.lock().unwrap(),
        Some(json!({"target": "t2", "seen": true}))
    );
    assert_eq!(
        s.gate.log(),
        [
            "before:t1",
            "after:t1",
            "before:t2",
            "after:t2",
            "before:t3",
            "after:t3"
        ]
    );
    let requests = s.gate.requests.lock().unwrap();
    assert_eq!(requests.len(), 2, "the resumed step makes no request");
    assert_eq!(
        tool_result_ids(requests[1].last().unwrap()),
        ["t1", "t2", "t3"]
    );
    assert_eq!(
        *s.gate.resumed_from.lock().unwrap(),
        [None, Some(first.run_id)]
    );
    assert_no_orphans(s.chat.messages());
}

/// Denying answers the call without running it; its `after` hooks
/// still fire.
#[tokio::test]
async fn deny_answers_the_call_without_running_it() {
    let mut s = setup(
        vec![calls_turn(&[("t1", "delete")]), text_turn("ok")],
        &["delete"],
        1,
    );
    s.chat.run("clean up").await.expect("runs");
    s.chat
        .resume([("t1".into(), ResumeDecision::deny("not today"))])
        .await
        .expect("resumes");

    assert_eq!(s.delete.calls(), 0);
    assert_eq!(
        result_text(s.chat.messages(), "t1").as_deref(),
        Some("Tool denied: not today")
    );
    assert_eq!(s.gate.log(), ["before:t1", "after:t1"]);
    assert_no_orphans(s.chat.messages());
}

/// A waiting call deferred in turn suspends the resumed run again; a
/// second resume finishes the step.
#[tokio::test]
async fn a_waiting_call_can_suspend_the_resumed_run() {
    let mut s = setup(
        vec![
            calls_turn(&[("t1", "delete"), ("t2", "delete")]),
            text_turn("ok"),
        ],
        &["delete"],
        1,
    );
    s.chat.run("clean up").await.expect("runs");
    let second = s
        .chat
        .resume([("t1".into(), ResumeDecision::Approve)])
        .await
        .expect("resumes");
    assert_eq!(second.finish_reason, FinishReason::Suspended);
    assert_eq!(
        states(&s.chat),
        [("t1".into(), "answered"), ("t2".into(), "deferred")]
    );

    s.chat
        .resume([("t2".into(), ResumeDecision::Approve)])
        .await
        .expect("resumes");
    assert_eq!(s.delete.calls(), 2);
    assert!(s.chat.suspension().is_none());
    assert_no_orphans(s.chat.messages());
}

/// Approves `id` and returns the calls whose `ToolResult` went out.
async fn approve_listing_results(chat: &mut Conversation<ScriptedModel>, id: &str) -> Vec<String> {
    let mut stream = chat
        .resume_stream([(id.into(), ResumeDecision::Approve)], RunOptions::new())
        .await
        .expect("starts");
    let mut results = Vec::new();
    while let Some(chunk) = stream.next().await {
        if let StreamChunk::ToolResult { call_id, .. } = chunk.expect("no error") {
            results.push(call_id);
        }
    }
    results
}

/// Takes a step suspended on `t1`, with `t2` waiting and `t3` already
/// answered behind it, through a second suspension on `t2` to the end:
/// `t3` keeps its result, sends no other `ToolResult` and never runs.
async fn assert_answered_call_survives_a_second_suspension(s: &mut Setup) {
    assert_eq!(
        states(&s.chat),
        [
            ("t1".into(), "deferred"),
            ("t2".into(), "waiting"),
            ("t3".into(), "answered")
        ]
    );
    let kept = answered_text(&s.chat, "t3").expect("answered");

    assert_eq!(approve_listing_results(&mut s.chat, "t1").await, ["t1"]);
    assert_eq!(
        states(&s.chat),
        [
            ("t1".into(), "answered"),
            ("t2".into(), "deferred"),
            ("t3".into(), "answered")
        ]
    );
    assert_eq!(answered_text(&s.chat, "t3").as_ref(), Some(&kept));

    assert_eq!(approve_listing_results(&mut s.chat, "t2").await, ["t2"]);
    assert_eq!((s.delete.calls(), s.read.calls()), (2, 0));
    assert!(s.chat.suspension().is_none());
    assert_eq!(result_text(s.chat.messages(), "t3"), Some(kept));
    assert_no_orphans(s.chat.messages());
}

/// Two calls to defer one after the other, then a `read` whose arguments
/// are not JSON.
fn turn_ending_in_a_malformed_call() -> Vec<StreamChunk> {
    let mut turn = calls_turn(&[("t1", "delete"), ("t2", "delete")]);
    turn.insert(
        turn.len() - 1,
        StreamChunk::ToolCallMalformed {
            call_id: "t3".into(),
            name: "read".into(),
            raw: "{not json".into(),
            error: "expected value".into(),
        },
    );
    turn
}

/// A malformed call behind a second suspension stays answered: it does
/// not run with empty arguments on the next resume.
#[tokio::test]
async fn a_malformed_call_stays_answered_through_a_second_suspension() {
    let mut s = setup(
        vec![turn_ending_in_a_malformed_call(), text_turn("done")],
        &["delete"],
        1,
    );
    s.chat.run("clean up").await.expect("suspends");

    assert_answered_call_survives_a_second_suspension(&mut s).await;
    assert!(
        result_text(s.chat.messages(), "t3")
            .unwrap()
            .contains("{not json")
    );
}

/// A call cancelled before the first suspension stays cancelled through
/// the second one.
#[tokio::test]
async fn a_cancelled_call_stays_answered_through_a_second_suspension() {
    let control = ailoop::RunControl::new();
    let mut s = setup_behind(
        Some(Arc::new(CancelAtGate {
            control: control.clone(),
            on: "t1",
            target: "t3",
        })),
        vec![
            calls_turn(&[("t1", "delete"), ("t2", "delete"), ("t3", "read")]),
            text_turn("done"),
        ],
        &["delete"],
        1,
    );
    s.chat
        .run_with_options("clean up", RunOptions::new().control(control))
        .await
        .expect("suspends");

    assert_answered_call_survives_a_second_suspension(&mut s).await;
    assert_eq!(
        result_text(s.chat.messages(), "t3").as_deref(),
        Some("Tool not run: cancelled by the caller")
    );
}

/// An abort that lands as the resumed run is about to suspend again
/// commits the result an answered call already had. `t4`, cancelled
/// while it waited, is answered last, so its result is the cue to abort.
#[tokio::test]
async fn abort_as_the_run_suspends_again_keeps_an_answered_calls_result() {
    let control = ailoop::RunControl::new();
    let token = ailoop::CancellationToken::new();
    let mut turn = turn_ending_in_a_malformed_call();
    let end = turn.len() - 1;
    turn.splice(
        end..end,
        [
            StreamChunk::ToolCallStarted {
                call_id: "t4".into(),
                name: "read".into(),
            },
            StreamChunk::ToolCallFinished {
                call_id: "t4".into(),
                name: "read".into(),
                args: json!({}),
            },
        ],
    );
    let mut s = setup_behind(
        Some(Arc::new(CancelAtGate {
            control: control.clone(),
            on: "t2",
            target: "t4",
        })),
        vec![turn],
        &["delete"],
        1,
    );
    s.chat.run("clean up").await.expect("suspends");
    let kept = answered_text(&s.chat, "t3").expect("answered");

    let mut stream = s
        .chat
        .resume_stream(
            [("t1".into(), ResumeDecision::Approve)],
            RunOptions::new()
                .control(control)
                .cancellation(token.clone()),
        )
        .await
        .expect("starts");
    let mut results = Vec::new();
    let mut finished = None;
    while let Some(chunk) = stream.next().await {
        match chunk.expect("no error") {
            StreamChunk::ToolResult { call_id, .. } => {
                if call_id == "t4" {
                    token.cancel();
                }
                results.push(call_id);
            }
            StreamChunk::RunFinished { reason, .. } => finished = Some(reason),
            _ => {}
        }
    }
    drop(stream);

    assert_eq!(
        finished,
        Some(FinishReason::Aborted(ailoop::AbortReason::Cancelled))
    );
    assert_eq!(results, ["t1", "t4", "t2"]);
    assert_eq!((s.delete.calls(), s.read.calls()), (1, 0));
    assert_eq!(result_text(s.chat.messages(), "t3"), Some(kept));
    assert!(s.chat.suspension().is_none());
    assert_no_orphans(s.chat.messages());
}

/// In a batch of concurrency-safe calls, every deferral of the batch
/// lands in one suspension and the other calls of the batch run.
#[tokio::test]
async fn a_batch_can_defer_several_calls() {
    let mut s = setup(
        vec![calls_turn(&[
            ("t1", "read"),
            ("t2", "delete"),
            ("t3", "delete"),
        ])],
        &["delete"],
        3,
    );
    s.chat.run("clean up").await.expect("runs");
    let pending: Vec<_> = s
        .chat
        .suspension()
        .unwrap()
        .pending()
        .map(|c| c.call_id.clone())
        .collect();
    assert_eq!(pending, ["t2", "t3"]);
    assert_eq!(s.read.calls(), 1);
}

/// The suspension survives a snapshot through JSON and a new
/// conversation built from it, and resumes there.
#[tokio::test]
async fn suspension_survives_a_snapshot_round_trip() {
    let mut s = setup(
        vec![calls_turn(&[("t1", "read"), ("t2", "delete")])],
        &["delete"],
        1,
    );
    s.chat.run("clean up").await.expect("runs");
    let json = serde_json::to_string(&s.chat.snapshot()).unwrap();
    drop(s);

    let snapshot: ConversationSnapshot = serde_json::from_str(&json).unwrap();
    let gate = Gate::deferring(&["delete"]);
    let read = Probe::new("read");
    let delete = Probe::new("delete");
    let mut chat =
        ConversationBuilder::from_snapshot(ScriptedModel::new([text_turn("ok")]), snapshot)
            .tool_dyn(read.clone())
            .tool_dyn(delete.clone())
            .middleware(gate.clone())
            .build()
            .expect("build");
    assert!(chat.suspension().is_some());

    let outcome = chat
        .resume([("t2".into(), ResumeDecision::Approve)])
        .await
        .expect("resumes");
    assert_eq!(outcome.finish_reason, FinishReason::EndTurn);
    assert_eq!((read.calls(), delete.calls()), (0, 1));
    assert_eq!(
        result_text(chat.messages(), "t1").as_deref(),
        Some("t1 ran")
    );
    assert_no_orphans(chat.messages());
}

/// Decisions that do not match the deferred calls fail before anything
/// runs, and the suspension is kept.
#[tokio::test]
async fn mismatched_decisions_are_rejected() {
    let mut s = setup(vec![calls_turn(&[("t1", "delete")])], &["delete"], 1);
    s.chat.run("clean up").await.expect("runs");

    let missing = s.chat.resume([]).await.unwrap_err();
    assert!(matches!(
        missing.kind(),
        EngineError::Resume(ResumeError::MissingDecision(id)) if id == "t1"
    ));
    let extra = s
        .chat
        .resume([
            ("t1".into(), ResumeDecision::Approve),
            ("t9".into(), ResumeDecision::Approve),
        ])
        .await
        .unwrap_err();
    assert!(matches!(
        extra.kind(),
        EngineError::Resume(ResumeError::NotDeferred(id)) if id == "t9"
    ));
    assert!(s.chat.suspension().is_some());
    assert_eq!(s.delete.calls(), 0);
}

/// Abandoning closes the step without a model call: what has no result
/// gets "not run", the history is valid again, and the next run starts.
#[tokio::test]
async fn abandon_closes_the_step_and_unblocks_the_conversation() {
    let mut s = setup(
        vec![
            calls_turn(&[("t1", "read"), ("t2", "delete"), ("t3", "read")]),
            text_turn("fresh start"),
        ],
        &["delete"],
        1,
    );
    s.chat.run("clean up").await.expect("runs");
    s.chat.abandon_suspension("dismissed").expect("abandons");

    assert!(s.chat.suspension().is_none());
    assert_eq!(
        result_text(s.chat.messages(), "t1").as_deref(),
        Some("t1 ran")
    );
    assert_eq!(
        result_text(s.chat.messages(), "t2").as_deref(),
        Some("Tool not run: dismissed")
    );
    assert_eq!(
        result_text(s.chat.messages(), "t3").as_deref(),
        Some("Tool not run: dismissed")
    );
    assert_no_orphans(s.chat.messages());

    let next = s.chat.run("never mind").await.expect("runs");
    assert_eq!(next.final_text.as_deref(), Some("fresh start"));
    assert_eq!(
        s.chat.abandon_suspension("again").unwrap_err(),
        ResumeError::NotSuspended
    );
}

/// A dropped resume stream puts the suspension back, with the calls
/// that already ran answered.
#[tokio::test]
async fn dropped_resume_keeps_the_suspension() {
    let mut s = setup(
        vec![calls_turn(&[("t1", "delete")]), text_turn("ok")],
        &["delete"],
        1,
    );
    s.chat.run("clean up").await.expect("runs");
    let suspended = s.chat.messages().to_vec();
    let mut stream = s
        .chat
        .resume_stream([("t1".into(), ResumeDecision::Approve)], RunOptions::new())
        .await
        .expect("starts");
    while let Some(chunk) = stream.next().await {
        if matches!(chunk.expect("no error"), StreamChunk::StepFinished { .. }) {
            break;
        }
    }
    drop(stream);

    assert_eq!(s.delete.calls(), 1);
    assert!(s.chat.suspension().is_some());
    assert_eq!(s.chat.messages(), suspended.as_slice());
    assert_eq!(states(&s.chat), [("t1".into(), "answered")]);
    s.chat.resume([]).await.expect("resumes again");
    assert_eq!(s.delete.calls(), 1);
}

/// A sub-agent whose run suspends reports an error to the parent and
/// stays usable for the next call.
#[tokio::test]
async fn suspended_sub_agent_is_abandoned_and_reports_an_error() {
    let child = Conversation::builder(ScriptedModel::new([
        calls_turn(&[("c1", "delete")]),
        text_turn("child ok"),
    ]))
    .tool_dyn(Probe::new("delete"))
    .middleware(Gate::deferring(&["delete"]))
    .build()
    .expect("child");
    let researcher = SubAgentTool::new("researcher", "delegate", child);

    let call = |id: &str| {
        vec![
            StreamChunk::ToolCallStarted {
                call_id: id.into(),
                name: "researcher".into(),
            },
            StreamChunk::ToolCallFinished {
                call_id: id.into(),
                name: "researcher".into(),
                args: json!({"prompt": "go"}),
            },
            StreamChunk::TurnFinished {
                reason: FinishReason::ToolUse,
                usage: Usage::default(),
                service_tier: None,
                model: None,
            },
        ]
    };
    let mut parent = Conversation::builder(ScriptedModel::new([
        call("p1"),
        call("p2"),
        text_turn("parent done"),
    ]))
    .tool(researcher)
    .build()
    .expect("parent");
    parent.run("research").await.expect("runs");

    let first = result_text(parent.messages(), "p1").unwrap();
    assert!(first.contains("cannot defer"), "got {first}");
    assert_eq!(
        result_text(parent.messages(), "p2").as_deref(),
        Some("child ok")
    );
}

/// A resumed run that aborts before it gets to the suspended step (a
/// caller token already cancelled, a `Terminate` in `on_run_started`)
/// still closes that step: every call gets a result, so the history
/// has no `tool_use` left without one and the next run can go out.
#[tokio::test]
async fn abort_before_the_resumed_step_still_closes_it() {
    let mut s = setup(
        vec![
            calls_turn(&[("t1", "read"), ("t2", "delete"), ("t3", "read")]),
            text_turn("ok"),
        ],
        &["delete"],
        1,
    );
    s.chat.run("clean up").await.expect("runs");
    assert!(s.chat.suspension().is_some());

    let cancelled = tokio_util::sync::CancellationToken::new();
    cancelled.cancel();
    let outcome = s
        .chat
        .resume_with_options(
            [("t2".into(), ResumeDecision::Approve)],
            RunOptions::new().cancellation(cancelled),
        )
        .await
        .expect("an abort is not an error");

    assert!(matches!(outcome.finish_reason, FinishReason::Aborted(_)));
    assert!(s.chat.suspension().is_none());
    assert_eq!(s.delete.calls(), 0, "the approved call never ran");
    assert_no_orphans(s.chat.messages());
    assert_eq!(
        result_text(s.chat.messages(), "t1").as_deref(),
        Some("t1 ran")
    );
    assert!(
        result_text(s.chat.messages(), "t2")
            .unwrap()
            .starts_with("Tool not run")
    );
    assert_eq!(s.gate.finished.load(Ordering::SeqCst), 2);

    s.chat
        .run("what now?")
        .await
        .expect("the conversation goes on");
    assert_no_orphans(s.chat.messages());
}

/// A call with malformed arguments after the deferred one is answered
/// with its error in the suspension, not left waiting: resuming must
/// not run the tool with the empty arguments that stand in for the
/// ones the model failed to produce.
#[tokio::test]
async fn a_malformed_call_after_a_deferral_is_answered_not_run() {
    let mut turn = calls_turn(&[("t1", "delete")]);
    turn.insert(
        2,
        StreamChunk::ToolCallMalformed {
            call_id: "t2".into(),
            name: "read".into(),
            raw: "{not json".into(),
            error: "expected value".into(),
        },
    );
    let mut s = setup(vec![turn, text_turn("done")], &["delete"], 1);
    let mut stream = s.chat.stream("clean up").await.expect("starts");
    let mut results = Vec::new();
    while let Some(chunk) = stream.next().await {
        if let StreamChunk::ToolResult { call_id, .. } = chunk.expect("no error") {
            results.push(call_id);
        }
    }
    drop(stream);
    assert_eq!(
        results,
        ["t2"],
        "the rejection goes out as the run suspends"
    );
    assert_eq!(
        states(&s.chat),
        [("t1".into(), "deferred"), ("t2".into(), "answered")]
    );

    s.chat
        .resume([("t1".into(), ResumeDecision::Approve)])
        .await
        .expect("resumes");
    assert_eq!((s.delete.calls(), s.read.calls()), (1, 0));
    assert_no_orphans(s.chat.messages());
    assert!(
        result_text(s.chat.messages(), "t2")
            .unwrap()
            .contains("{not json")
    );
}

/// Cancels the run from inside a call's `after` hook and then hangs, so
/// the abort lands while the batch is in phase 3.
struct CancelInAfter {
    token: tokio_util::sync::CancellationToken,
}

#[async_trait::async_trait]
impl ChatMiddleware for CancelInAfter {
    async fn on_after_tool_call(&self, _: &ToolCallInfo, _: &Value, _: &ToolResultContent) {
        self.token.cancel();
        std::future::pending::<()>().await;
    }
}

/// An abort while a batch runs its `after` hooks still answers the
/// batch's deferred call, so the step has a result for every call.
#[tokio::test(start_paused = true)]
async fn abort_in_after_hooks_answers_a_deferred_call_of_the_batch() {
    let token = tokio_util::sync::CancellationToken::new();
    let gate = Gate::deferring(&["delete"]);
    let mut chat = Conversation::builder(ScriptedModel::new(vec![calls_turn(&[
        ("t1", "delete"),
        ("t2", "read"),
    ])]))
    .tool_dyn(Probe::with_safety("read", true))
    .tool_dyn(Probe::with_safety("delete", true))
    .middleware(gate)
    .middleware(Arc::new(CancelInAfter {
        token: token.clone(),
    }))
    .tool_concurrency(2)
    .build()
    .expect("build");

    let outcome = chat
        .run_with_options("clean up", RunOptions::new().cancellation(token))
        .await
        .expect("an abort is not an error");

    assert!(matches!(outcome.finish_reason, FinishReason::Aborted(_)));
    assert!(chat.suspension().is_none());
    assert_no_orphans(chat.messages());
    assert!(
        result_text(chat.messages(), "t1")
            .unwrap()
            .starts_with("Tool not run")
    );
}

/// Cancels `target` through the run's control from the `before` hook of
/// `on`.
struct CancelAtGate {
    control: ailoop::RunControl,
    on: &'static str,
    target: &'static str,
}

#[async_trait::async_trait]
impl ChatMiddleware for CancelAtGate {
    async fn on_before_tool_call(&self, call: &ToolCallInfo, _args: &Value) -> ToolDecision {
        if call.call_id == self.on {
            assert!(self.control.cancel_tool(self.target));
        }
        ToolDecision::Continue
    }
}

/// A waiting call cancelled before the run suspends stays cancelled:
/// the suspension answers it, and the resume does not run it.
#[tokio::test]
async fn a_waiting_call_cancelled_before_the_suspension_never_runs() {
    let control = ailoop::RunControl::new();
    let gate = Gate::deferring(&["delete"]);
    let read = Probe::new("read");
    let delete = Probe::new("delete");
    let mut chat = Conversation::builder(ScriptedModel::new(vec![
        calls_turn(&[("t1", "delete"), ("t2", "read")]),
        text_turn("done"),
    ]))
    .tool_dyn(read.clone())
    .tool_dyn(delete.clone())
    .middleware(Arc::new(CancelAtGate {
        control: control.clone(),
        on: "t1",
        target: "t2",
    }))
    .middleware(gate)
    .build()
    .expect("build");

    chat.run_with_options("clean up", RunOptions::new().control(control))
        .await
        .expect("runs");
    assert_eq!(
        states(&chat),
        [("t1".into(), "deferred"), ("t2".into(), "answered")]
    );

    chat.resume([("t1".into(), ResumeDecision::Approve)])
        .await
        .expect("resumes");
    assert_eq!((delete.calls(), read.calls()), (1, 0));
    assert_eq!(
        result_text(chat.messages(), "t2").as_deref(),
        Some("Tool not run: cancelled by the caller")
    );
    assert_no_orphans(chat.messages());
}

/// Signals when `on_run_finished` starts, then never returns.
#[derive(Default)]
struct HangOnFinish {
    entered: tokio::sync::Notify,
}

#[async_trait::async_trait]
impl ChatMiddleware for HangOnFinish {
    async fn on_run_finished(&self, _run: &ailoop::RunFinishedInfo<'_>) {
        self.entered.notify_one();
        std::future::pending::<()>().await;
    }
}

/// A suspending run dropped while its closing hooks run is rolled back
/// as a whole: the history does not end on tool calls without results
/// while the conversation has no suspension to resume.
#[tokio::test]
async fn drop_during_closing_hooks_rolls_the_suspension_back_too() {
    let hang = Arc::new(HangOnFinish::default());
    let mut chat = Conversation::builder(ScriptedModel::new(vec![
        calls_turn(&[("t1", "delete")]),
        text_turn("done"),
    ]))
    .tool_dyn(Probe::new("delete"))
    .middleware(Gate::deferring(&["delete"]))
    .middleware(hang.clone())
    .build()
    .expect("build");
    let mut stream = chat.stream("clean up").await.expect("starts");
    loop {
        tokio::select! {
            biased;
            _ = hang.entered.notified() => break,
            chunk = stream.next() => {
                chunk.expect("the run reaches its closing hooks").expect("no error");
            }
        }
    }
    drop(stream);

    assert!(chat.suspension().is_none());
    assert_no_orphans(chat.messages());
}

const INTERRUPTED: &str = "Tool interrupted while running: the resumed run ended before it \
                           finished; it may have partly completed";

/// A model whose turns are `turns`, with a setup error in place of
/// every `None`.
fn failing_model(turns: Vec<Option<Vec<StreamChunk>>>) -> ScriptedModel {
    ScriptedModel::with_turns(turns.into_iter().map(|turn| match turn {
        Some(chunks) => Ok(chunks.into_iter().map(Ok).collect()),
        None => Err(ScriptedError("model down".into())),
    }))
}

/// Suspends on `delete` (`t1`), then resumes with `decision` against a
/// model that fails on the turn after the resumed step.
async fn failed_resume(decision: ResumeDecision, after: Vec<Vec<StreamChunk>>) -> Setup {
    let gate = Gate::deferring(&["delete"]);
    let read = Probe::new("read");
    let delete = Probe::new("delete");
    let mut turns = vec![Some(calls_turn(&[("t1", "delete")])), None];
    turns.extend(after.into_iter().map(Some));
    let mut chat = Conversation::builder(failing_model(turns))
        .tool_dyn(read.clone())
        .tool_dyn(delete.clone())
        .middleware(gate.clone())
        .build()
        .expect("build");
    chat.run("clean up").await.expect("suspends");
    let suspended = chat.messages().to_vec();
    chat.resume([("t1".into(), decision)])
        .await
        .expect_err("the model fails after the resumed step");
    assert_eq!(chat.messages(), suspended.as_slice(), "history rolled back");
    Setup {
        chat,
        gate,
        read,
        delete,
    }
}

fn answered_text(chat: &Conversation<ScriptedModel>, id: &str) -> Option<String> {
    chat.suspension()?
        .calls
        .iter()
        .find(|c| c.call_id == id)
        .and_then(|c| match &c.state {
            CallState::Answered { content } => content.as_text().map(str::to_string),
            _ => None,
        })
}

/// An approved call that ran before the resumed run failed is answered
/// in the suspension put back, so resuming again does not run it a
/// second time and the model still gets its result.
#[tokio::test]
async fn approved_call_does_not_run_again_after_a_failed_resume() {
    let mut s = failed_resume(ResumeDecision::Approve, vec![text_turn("ok")]).await;

    assert_eq!(s.delete.calls(), 1);
    assert_eq!(states(&s.chat), [("t1".into(), "answered")]);
    assert_eq!(answered_text(&s.chat, "t1").as_deref(), Some("t1 ran"));
    assert_eq!(s.chat.suspension().unwrap().pending().count(), 0);

    let outcome = s.chat.resume([]).await.expect("resumes again");
    assert_eq!(outcome.finish_reason, FinishReason::EndTurn);
    assert_eq!(s.delete.calls(), 1, "ran once");
    let requests = s.gate.requests.lock().unwrap();
    assert_eq!(
        result_text(requests.last().unwrap(), "t1").as_deref(),
        Some("t1 ran")
    );
    assert_eq!(
        result_text(s.chat.messages(), "t1").as_deref(),
        Some("t1 ran")
    );
    assert_no_orphans(s.chat.messages());
}

/// The updated suspension survives a snapshot between the two resumes.
#[tokio::test]
async fn updated_suspension_survives_a_snapshot_between_resumes() {
    let s = failed_resume(ResumeDecision::Approve, vec![]).await;
    let snapshot = s.chat.snapshot();
    assert_eq!(snapshot.version, 2);
    let json = serde_json::to_string(&snapshot).unwrap();
    drop(s);

    let snapshot: ConversationSnapshot = serde_json::from_str(&json).unwrap();
    let delete = Probe::new("delete");
    let gate = Gate::deferring(&["delete"]);
    let mut chat =
        ConversationBuilder::from_snapshot(ScriptedModel::new([text_turn("ok")]), snapshot)
            .tool_dyn(delete.clone())
            .middleware(gate.clone())
            .build()
            .expect("build");
    assert_eq!(states(&chat), [("t1".into(), "answered")]);

    let outcome = chat.resume([]).await.expect("resumes");
    assert_eq!(outcome.finish_reason, FinishReason::EndTurn);
    assert_eq!(delete.calls(), 0);
    assert_eq!(
        result_text(chat.messages(), "t1").as_deref(),
        Some("t1 ran")
    );
    assert_no_orphans(chat.messages());
}

/// A denied call answered before the failure stays answered: the next
/// resume names no decision for it, and naming one is rejected.
#[tokio::test]
async fn denied_call_stays_answered_after_a_failed_resume() {
    let mut s = failed_resume(ResumeDecision::deny("not today"), vec![text_turn("ok")]).await;

    assert_eq!(s.delete.calls(), 0);
    assert_eq!(
        answered_text(&s.chat, "t1").as_deref(),
        Some("Tool denied: not today")
    );
    let err = s
        .chat
        .resume([("t1".into(), ResumeDecision::Approve)])
        .await
        .unwrap_err();
    assert!(matches!(
        err.kind(),
        EngineError::Resume(ResumeError::NotDeferred(id)) if id == "t1"
    ));
    s.chat.resume([]).await.expect("resumes");
    assert_eq!(s.delete.calls(), 0);
    assert_eq!(
        result_text(s.chat.messages(), "t1").as_deref(),
        Some("Tool denied: not today")
    );
}

/// A waiting call that went through its gates and ran is answered too.
#[tokio::test]
async fn waiting_call_that_ran_is_answered_after_a_failed_resume() {
    let gate = Gate::deferring(&["delete"]);
    let read = Probe::new("read");
    let delete = Probe::new("delete");
    let chat = Conversation::builder(failing_model(vec![
        Some(calls_turn(&[("t1", "delete"), ("t2", "read")])),
        None,
    ]))
    .tool_dyn(read.clone())
    .tool_dyn(delete.clone())
    .middleware(gate.clone())
    .build()
    .expect("build");
    let mut s = Setup {
        chat,
        gate,
        read,
        delete,
    };
    s.chat.run("clean up").await.expect("suspends");
    assert_eq!(
        states(&s.chat),
        [("t1".into(), "deferred"), ("t2".into(), "waiting")]
    );
    s.chat
        .resume([("t1".into(), ResumeDecision::Approve)])
        .await
        .expect_err("the model fails");

    assert_eq!((s.read.calls(), s.delete.calls()), (1, 1));
    assert_eq!(
        states(&s.chat),
        [("t1".into(), "answered"), ("t2".into(), "answered")]
    );
    assert_eq!(answered_text(&s.chat, "t2").as_deref(), Some("t2 ran"));
}

/// Abandoning after a failed resume keeps the results of the calls
/// that ran instead of answering them as not run.
#[tokio::test]
async fn abandon_after_a_failed_resume_keeps_real_results() {
    let mut s = failed_resume(ResumeDecision::Approve, vec![]).await;
    s.chat.abandon_suspension("dismissed").expect("abandons");
    assert_eq!(
        result_text(s.chat.messages(), "t1").as_deref(),
        Some("t1 ran")
    );
    assert_no_orphans(s.chat.messages());
}

/// Signals when it starts, then never returns.
struct Hang {
    name: &'static str,
    started: tokio::sync::Notify,
    calls: AtomicUsize,
}

#[async_trait::async_trait]
impl ToolDyn for Hang {
    fn name(&self) -> &str {
        self.name
    }
    fn tool_definition(&self) -> ToolDefinition {
        ToolDefinition::new(self.name, "hangs", json!({"type": "object"}), vec![])
    }
    fn concurrency_safe(&self) -> bool {
        true
    }
    async fn call(&self, _: Value, _ctx: &ToolContext) -> ToolResultContent {
        self.calls.fetch_add(1, Ordering::SeqCst);
        self.started.notify_one();
        std::future::pending().await
    }
}

/// A resume stream dropped while an approved call runs puts back a
/// suspension where that call is answered as interrupted (it may have
/// had its effect), and a call that never started keeps its state (a
/// waiting call takes its gates again).
#[tokio::test(start_paused = true)]
async fn dropped_resume_answers_the_call_in_flight_as_interrupted() {
    for _ in 0..20 {
        let slow = Arc::new(Hang {
            name: "slow",
            started: tokio::sync::Notify::new(),
            calls: AtomicUsize::new(0),
        });
        let delete = Probe::new("delete");
        let mut chat = Conversation::builder(ScriptedModel::new([calls_turn(&[
            ("t1", "slow"),
            ("t2", "delete"),
        ])]))
        .tool_dyn(slow.clone())
        .tool_dyn(delete.clone())
        .middleware(Gate::deferring(&["slow", "delete"]))
        .build()
        .expect("build");
        chat.run("clean up").await.expect("suspends");
        assert_eq!(
            states(&chat),
            [("t1".into(), "deferred"), ("t2".into(), "waiting")]
        );

        let mut stream = chat
            .resume_stream([("t1".into(), ResumeDecision::Approve)], RunOptions::new())
            .await
            .expect("starts");
        loop {
            tokio::select! {
                biased;
                _ = slow.started.notified() => break,
                chunk = stream.next() => {
                    chunk.expect("the call starts").expect("no error");
                }
            }
        }
        drop(stream);

        assert_eq!((slow.calls.load(Ordering::SeqCst), delete.calls()), (1, 0));
        assert_eq!(
            states(&chat),
            [("t1".into(), "answered"), ("t2".into(), "waiting")]
        );
        assert_eq!(answered_text(&chat, "t1").as_deref(), Some(INTERRUPTED));
        assert_eq!(chat.suspension().unwrap().pending().count(), 0);
    }
}

/// An approved call that had not started when the resume stream was
/// dropped keeps its decision pending: it never ran, so it needs one
/// again.
#[tokio::test(start_paused = true)]
async fn dropped_resume_keeps_an_approved_call_that_never_started_deferred() {
    for _ in 0..20 {
        let slow = Arc::new(Hang {
            name: "slow",
            started: tokio::sync::Notify::new(),
            calls: AtomicUsize::new(0),
        });
        let delete = Probe::with_safety("delete", true);
        let mut chat = Conversation::builder(ScriptedModel::new([calls_turn(&[
            ("t1", "slow"),
            ("t2", "delete"),
        ])]))
        .tool_dyn(slow.clone())
        .tool_dyn(delete.clone())
        .middleware(Gate::deferring(&["slow", "delete"]))
        .tool_concurrency(2)
        .build()
        .expect("build");
        chat.run("clean up").await.expect("suspends");
        assert_eq!(
            states(&chat),
            [("t1".into(), "deferred"), ("t2".into(), "deferred")]
        );

        let mut stream = chat
            .resume_stream(
                [
                    ("t1".into(), ResumeDecision::Approve),
                    ("t2".into(), ResumeDecision::Approve),
                ],
                RunOptions::new(),
            )
            .await
            .expect("starts");
        loop {
            tokio::select! {
                biased;
                _ = slow.started.notified() => break,
                chunk = stream.next() => {
                    chunk.expect("the call starts").expect("no error");
                }
            }
        }
        drop(stream);

        assert_eq!(delete.calls(), 0);
        assert_eq!(
            states(&chat),
            [("t1".into(), "answered"), ("t2".into(), "deferred")]
        );
        let pending: Vec<_> = chat.suspension().unwrap().pending().collect();
        assert_eq!(pending.len(), 1);
        assert_eq!(pending[0].call_id, "t2");
    }
}

/// The `ToolResult` block for `id` in `history`.
fn result_content(history: &[Message], id: &str) -> Option<ToolResultContent> {
    history.iter().find_map(|m| match m {
        Message::User { blocks } => blocks.iter().find_map(|b| match b {
            UserBlock::ToolResult {
                call_id, content, ..
            } if call_id == id => Some(content.clone()),
            _ => None,
        }),
        _ => None,
    })
}

/// Answering a deferred call gives the model exactly the given result,
/// error flag included, without invoking the tool: its `after` hooks
/// run, its `before` hooks do not, and its `ToolResult` goes out.
#[tokio::test]
async fn answer_gives_the_model_the_content_without_running_the_tool() {
    for content in [
        ToolResultContent::text("the user said yes"),
        ToolResultContent::error("the user declined"),
    ] {
        let mut s = setup(
            vec![calls_turn(&[("t1", "delete")]), text_turn("ok")],
            &["delete"],
            1,
        );
        s.chat.run("clean up").await.expect("suspends");
        assert_eq!(s.gate.log(), ["before:t1"]);

        let mut stream = s
            .chat
            .resume_stream(
                [("t1".into(), ResumeDecision::answer(content.clone()))],
                RunOptions::new(),
            )
            .await
            .expect("starts");
        let mut emitted = None;
        while let Some(chunk) = stream.next().await {
            if let StreamChunk::ToolResult {
                call_id,
                content: result,
                ..
            } = chunk.expect("no error")
                && call_id == "t1"
            {
                emitted = Some(result);
            }
        }
        drop(stream);

        assert_eq!(s.delete.calls(), 0);
        assert_eq!(emitted.as_ref(), Some(&content));
        assert_eq!(s.gate.log(), ["before:t1", "after:t1"]);
        let requests = s.gate.requests.lock().unwrap();
        assert_eq!(
            result_content(requests.last().unwrap(), "t1").as_ref(),
            Some(&content)
        );
        assert!(s.chat.suspension().is_none());
        assert_no_orphans(s.chat.messages());
    }
}

/// An answered call is answered in the suspension put back after a
/// failed resume, and the next resume gives the model its content.
#[tokio::test]
async fn answered_call_stays_answered_after_a_failed_resume() {
    let mut s = failed_resume(ResumeDecision::answer("42"), vec![text_turn("ok")]).await;

    assert_eq!(s.delete.calls(), 0);
    assert_eq!(answered_text(&s.chat, "t1").as_deref(), Some("42"));
    s.chat.resume([]).await.expect("resumes again");
    assert_eq!(s.delete.calls(), 0);
    let requests = s.gate.requests.lock().unwrap();
    assert_eq!(
        result_text(requests.last().unwrap(), "t1").as_deref(),
        Some("42")
    );
}

/// Drives a resume stream to its end: the run's finish reason and its
/// `new_messages`.
async fn resume_to_end(
    chat: &mut Conversation<ScriptedModel>,
    decisions: Vec<(String, ResumeDecision)>,
    options: RunOptions,
) -> (FinishReason, Vec<Message>) {
    let mut stream = chat
        .resume_stream(decisions, options)
        .await
        .expect("starts");
    let mut finished = None;
    while let Some(chunk) = stream.next().await {
        if let StreamChunk::RunFinished {
            reason,
            new_messages,
            ..
        } = chunk.expect("no error")
        {
            finished = Some((reason, new_messages));
        }
    }
    finished.expect("RunFinished")
}

/// A resumed run aborted before it reaches the suspended step still
/// gives an answered call its given result, not "not run".
#[tokio::test]
async fn abort_before_the_resumed_step_keeps_a_given_answer() {
    let mut s = setup(
        vec![calls_turn(&[("t1", "delete")]), text_turn("ok")],
        &["delete"],
        1,
    );
    s.chat.run("clean up").await.expect("suspends");
    let token = ailoop::CancellationToken::new();
    token.cancel();

    let (reason, new_messages) = resume_to_end(
        &mut s.chat,
        vec![("t1".into(), ResumeDecision::answer("the user said yes"))],
        RunOptions::new().cancellation(token),
    )
    .await;

    assert_eq!(
        reason,
        FinishReason::Aborted(ailoop::AbortReason::Cancelled)
    );
    assert_eq!(
        result_content(&new_messages, "t1"),
        Some(ToolResultContent::text("the user said yes"))
    );
    assert_eq!(s.delete.calls(), 0);
    assert!(s.chat.suspension().is_none());
    assert_no_orphans(s.chat.messages());
}

/// A resumed run that times out while an earlier call of the step runs
/// gives a later answered call its given result.
#[tokio::test(start_paused = true)]
async fn abort_while_an_earlier_call_runs_keeps_a_given_answer() {
    for _ in 0..20 {
        let slow = Arc::new(Hang {
            name: "slow",
            started: tokio::sync::Notify::new(),
            calls: AtomicUsize::new(0),
        });
        let delete = Probe::with_safety("delete", true);
        let mut chat = Conversation::builder(ScriptedModel::new([calls_turn(&[
            ("t1", "slow"),
            ("t2", "delete"),
        ])]))
        .tool_dyn(slow.clone())
        .tool_dyn(delete.clone())
        .middleware(Gate::deferring(&["slow", "delete"]))
        .tool_concurrency(2)
        .build()
        .expect("build");
        chat.run("clean up").await.expect("suspends");

        let (reason, new_messages) = resume_to_end(
            &mut chat,
            vec![
                ("t1".into(), ResumeDecision::Approve),
                ("t2".into(), ResumeDecision::answer("42")),
            ],
            RunOptions::new().timeout(std::time::Duration::from_secs(1)),
        )
        .await;

        assert!(matches!(
            reason,
            FinishReason::Aborted(ailoop::AbortReason::Timeout { .. })
        ));
        assert_eq!(
            result_content(&new_messages, "t2"),
            Some(ToolResultContent::text("42"))
        );
        assert_eq!(delete.calls(), 0);
        assert_no_orphans(chat.messages());
    }
}

/// Cancels `token` when call `t1`'s `ToolResult` goes out, a hook the
/// run does not race against its abort, so the abort lands at the next
/// call's turn.
struct CancelAfterFirst(ailoop::CancellationToken);

#[async_trait::async_trait]
impl ChatMiddleware for CancelAfterFirst {
    async fn on_chunk(&self, chunk: &StreamChunk) {
        if matches!(chunk, StreamChunk::ToolResult { call_id, .. } if call_id == "t1") {
            self.0.cancel();
        }
    }
}

/// A resumed run cancelled just before an answered call's turn comes
/// gives that call its given result.
#[tokio::test]
async fn abort_at_an_answered_calls_turn_keeps_its_answer() {
    let token = ailoop::CancellationToken::new();
    let delete = Probe::with_safety("delete", true);
    let read = Probe::with_safety("read", true);
    let mut chat = Conversation::builder(ScriptedModel::new([calls_turn(&[
        ("t1", "delete"),
        ("t2", "read"),
    ])]))
    .tool_dyn(delete.clone())
    .tool_dyn(read.clone())
    .middleware(Gate::deferring(&["delete", "read"]))
    .middleware(Arc::new(CancelAfterFirst(token.clone())))
    .tool_concurrency(2)
    .build()
    .expect("build");
    chat.run("clean up").await.expect("suspends");

    let (reason, new_messages) = resume_to_end(
        &mut chat,
        vec![
            ("t1".into(), ResumeDecision::Approve),
            ("t2".into(), ResumeDecision::answer("from a person")),
        ],
        RunOptions::new().cancellation(token),
    )
    .await;

    assert_eq!(
        reason,
        FinishReason::Aborted(ailoop::AbortReason::Cancelled)
    );
    assert_eq!((delete.calls(), read.calls()), (1, 0));
    assert_eq!(
        result_content(&new_messages, "t2"),
        Some(ToolResultContent::text("from a person"))
    );
    assert_no_orphans(chat.messages());
}
