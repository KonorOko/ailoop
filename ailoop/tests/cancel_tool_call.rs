#![cfg(test)]

//! `RunControl::cancel_tool`: one tool call is stopped and the run goes
//! on. What the model sees depends on when the cancel lands (before the
//! call's turn, during its `before` hooks, or while it runs), sibling
//! calls are untouched, and a run abort is still an abort. A tool with
//! `CancelPolicy::Await` is waited for, and what it returns is its
//! result.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use ailoop::{
    AbortReason, CancelPolicy, CancellationToken, ChatMiddleware, FinishReason, Message, RunConfig,
    RunControl, RunErrorInfo, RunFinishedInfo, RunId, StreamChunk, ToolCallInfo, ToolDecision,
    ToolDefinition, ToolResultContent, Usage, UserBlock, advanced::run_chat,
};
use ailoop_core::testing::ScriptedModel;
use ailoop_tools::{ToolContext, ToolDyn, ToolRegistry};
use futures::StreamExt;
use serde_json::{Value, json};
use tokio::sync::Notify;

const NOT_RUN: &str = "Tool not run: cancelled by the caller";
const WHILE_RUNNING: &str =
    "Tool cancelled by the caller while running; it may have partly completed";

fn tool_calls_turn(calls: &[(&str, &str)]) -> Vec<StreamChunk> {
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

fn definition(name: &str) -> ToolDefinition {
    ToolDefinition::new(name, "test tool", json!({"type": "object"}), vec![])
}

/// Signals when it starts, keeps its token, then hangs without ever
/// looking at the token: only the engine dropping it can stop it.
#[derive(Default)]
struct Hang {
    started: Notify,
    token: Mutex<Option<CancellationToken>>,
}

#[async_trait::async_trait]
impl ToolDyn for Hang {
    fn name(&self) -> &str {
        "hang"
    }
    fn tool_definition(&self) -> ToolDefinition {
        definition("hang")
    }
    async fn call(&self, _: Value, ctx: &ToolContext) -> ToolResultContent {
        *self.token.lock().unwrap() = Some(ctx.cancellation().clone());
        self.started.notify_one();
        tokio::time::sleep(Duration::from_secs(60)).await;
        ToolResultContent::text("never")
    }
}

/// A non-idempotent edit with `CancelPolicy::Await`: writes the first
/// half to `file`, signals `started`, waits for its token, signals
/// `saw_cancel`, then writes the second half and reports the edit
/// applied.
#[derive(Default)]
struct Edit {
    started: Notify,
    saw_cancel: Notify,
    file: Arc<Mutex<String>>,
}

#[async_trait::async_trait]
impl ToolDyn for Edit {
    fn name(&self) -> &str {
        "edit"
    }
    fn tool_definition(&self) -> ToolDefinition {
        definition("edit")
    }
    fn cancel_policy(&self) -> CancelPolicy {
        CancelPolicy::Await
    }
    async fn call(&self, _: Value, ctx: &ToolContext) -> ToolResultContent {
        self.file.lock().unwrap().push_str("first half");
        self.started.notify_one();
        ctx.cancellation().cancelled().await;
        self.saw_cancel.notify_one();
        self.file.lock().unwrap().push_str(", second half");
        ToolResultContent::text("edit applied")
    }
}

/// Counts its invocations, keeps its token, and answers at once; with
/// `cancel` set, cancels that call id first. With `awaits`, its cancel
/// policy is `CancelPolicy::Await`.
#[derive(Default)]
struct Quick {
    name: &'static str,
    safe: bool,
    awaits: bool,
    calls: AtomicUsize,
    token: Mutex<Option<CancellationToken>>,
    cancel: Option<(RunControl, &'static str)>,
}

impl Quick {
    fn named(name: &'static str) -> Self {
        Self {
            name,
            ..Self::default()
        }
    }
    fn calls(&self) -> usize {
        self.calls.load(Ordering::SeqCst)
    }
}

#[async_trait::async_trait]
impl ToolDyn for Quick {
    fn name(&self) -> &str {
        self.name
    }
    fn tool_definition(&self) -> ToolDefinition {
        definition(self.name)
    }
    fn concurrency_safe(&self) -> bool {
        self.safe
    }
    fn cancel_policy(&self) -> CancelPolicy {
        if self.awaits {
            CancelPolicy::Await
        } else {
            CancelPolicy::Race
        }
    }
    async fn call(&self, _: Value, ctx: &ToolContext) -> ToolResultContent {
        self.calls.fetch_add(1, Ordering::SeqCst);
        *self.token.lock().unwrap() = Some(ctx.cancellation().clone());
        if let Some((control, id)) = &self.cancel {
            assert!(control.cancel_tool(id), "{id} should be cancellable");
        }
        ToolResultContent::text("ok")
    }
}

/// Records which call ids the tool hooks saw, and what the `after`
/// hook saw as the result. With `cancel_in_before`, cancels the call
/// from its own `before` hook, as if the user cancelled while an
/// approval was being asked.
#[derive(Default)]
struct Hooks {
    before: Mutex<Vec<String>>,
    after: Mutex<Vec<(String, ToolResultContent)>>,
    cancel_in_before: Option<RunControl>,
}

#[async_trait::async_trait]
impl ChatMiddleware for Hooks {
    async fn on_before_tool_call(&self, call: &ToolCallInfo, _args: &Value) -> ToolDecision {
        self.before.lock().unwrap().push(call.call_id.clone());
        if let Some(control) = &self.cancel_in_before {
            control.cancel_tool(&call.call_id);
        }
        ToolDecision::Continue
    }
    async fn on_after_tool_call(
        &self,
        call: &ToolCallInfo,
        _args: &Value,
        result: &ToolResultContent,
    ) {
        self.after
            .lock()
            .unwrap()
            .push((call.call_id.clone(), result.clone()));
    }
}

fn config(control: &RunControl, middlewares: Vec<Arc<dyn ChatMiddleware>>) -> RunConfig {
    let mut config = RunConfig::default();
    config.control = Some(control.clone());
    config.middlewares = middlewares;
    config
}

async fn collect(
    model: &ScriptedModel,
    registry: &ToolRegistry,
    config: RunConfig,
) -> Vec<StreamChunk> {
    run_chat(model, vec![Message::user("hi")], registry, config)
        .await
        .expect("run starts")
        .map(|c| c.expect("no error"))
        .collect()
        .await
}

fn result_of<'a>(chunks: &'a [StreamChunk], call: &str) -> &'a ToolResultContent {
    chunks
        .iter()
        .find_map(|c| match c {
            StreamChunk::ToolResult {
                call_id, content, ..
            } if call_id == call => Some(content),
            _ => None,
        })
        .unwrap_or_else(|| panic!("no ToolResult for {call}"))
}

/// The `cancelled` mark on the call's `ToolResult` chunk.
fn cancelled_of(chunks: &[StreamChunk], call: &str) -> bool {
    chunks
        .iter()
        .find_map(|c| match c {
            StreamChunk::ToolResult {
                call_id, cancelled, ..
            } if call_id == call => Some(*cancelled),
            _ => None,
        })
        .unwrap_or_else(|| panic!("no ToolResult for {call}"))
}

/// The tool results the run committed to its `new_messages`, in order,
/// as `(call_id, text)`.
fn committed_results(chunks: &[StreamChunk]) -> Vec<(String, Option<String>)> {
    let Some(StreamChunk::RunFinished { new_messages, .. }) = chunks.last() else {
        panic!("stream must end in RunFinished");
    };
    new_messages
        .iter()
        .filter_map(|message| match message {
            Message::User { blocks } => Some(blocks),
            _ => None,
        })
        .flatten()
        .filter_map(|block| match block {
            UserBlock::ToolResult {
                call_id, content, ..
            } => Some((call_id.clone(), content.as_text().map(str::to_owned))),
            _ => None,
        })
        .collect()
}

/// `(call_id, text)` pairs from string literals, to compare against.
fn pairs(expected: &[(&str, &str)]) -> Vec<(String, Option<String>)> {
    expected
        .iter()
        .map(|(id, text)| ((*id).to_owned(), Some((*text).to_owned())))
        .collect()
}

fn finish_reason(chunks: &[StreamChunk]) -> FinishReason {
    match chunks.last() {
        Some(StreamChunk::RunFinished { reason, .. }) => reason.clone(),
        other => panic!("stream must end in RunFinished, got {other:?}"),
    }
}

fn assert_error(content: &ToolResultContent, text: &str) {
    assert!(
        content.is_error,
        "expected an error result, got {content:?}"
    );
    assert_eq!(content.as_text(), Some(text));
}

/// Cancelling a running call drops it (the tool never checks its
/// token), fires its token, and the run goes on to the next turn while
/// the sibling call runs normally with a token of its own.
#[tokio::test]
async fn cancel_while_running_stops_only_that_call() {
    let control = RunControl::new();
    let hang = Arc::new(Hang::default());
    let quick = Arc::new(Quick::named("quick"));
    let mut registry = ToolRegistry::new();
    registry.register(hang.clone()).unwrap();
    registry.register(quick.clone()).unwrap();
    let model = ScriptedModel::new([
        tool_calls_turn(&[("t1", "hang"), ("t2", "quick")]),
        text_turn("done"),
    ]);

    let canceller = {
        let (control, hang) = (control.clone(), hang.clone());
        tokio::spawn(async move {
            hang.started.notified().await;
            assert!(control.cancel_tool("t1"));
        })
    };
    let hooks = Arc::new(Hooks::default());
    let chunks = collect(&model, &registry, config(&control, vec![hooks.clone()])).await;
    canceller.await.unwrap();

    assert_error(result_of(&chunks, "t1"), WHILE_RUNNING);
    assert!(cancelled_of(&chunks, "t1"));
    assert!(hang.token.lock().unwrap().as_ref().unwrap().is_cancelled());
    assert_eq!(result_of(&chunks, "t2").as_text(), Some("ok"));
    assert!(!cancelled_of(&chunks, "t2"));
    assert!(!quick.token.lock().unwrap().as_ref().unwrap().is_cancelled());
    let after = hooks.after.lock().unwrap();
    assert_eq!(after[0].0, "t1");
    assert_eq!(after[0].1.as_text(), Some(WHILE_RUNNING));
    assert!(matches!(finish_reason(&chunks), FinishReason::EndTurn));
}

/// A call cancelled before its turn comes is never invoked and no tool
/// hook fires for it; the call that cancelled it finishes normally.
#[tokio::test]
async fn cancel_before_the_calls_turn_skips_it_and_its_hooks() {
    let control = RunControl::new();
    let first = Arc::new(Quick {
        cancel: Some((control.clone(), "t2")),
        ..Quick::named("first")
    });
    let second = Arc::new(Quick::named("second"));
    let mut registry = ToolRegistry::new();
    registry.register(first.clone()).unwrap();
    registry.register(second.clone()).unwrap();
    let model = ScriptedModel::new([
        tool_calls_turn(&[("t1", "first"), ("t2", "second")]),
        text_turn("done"),
    ]);
    let hooks = Arc::new(Hooks::default());
    let chunks = collect(&model, &registry, config(&control, vec![hooks.clone()])).await;

    assert_eq!(result_of(&chunks, "t1").as_text(), Some("ok"));
    assert_error(result_of(&chunks, "t2"), NOT_RUN);
    assert!(cancelled_of(&chunks, "t2"));
    assert!(!cancelled_of(&chunks, "t1"));
    assert_eq!(second.calls(), 0);
    assert_eq!(*hooks.before.lock().unwrap(), ["t1"]);
    assert_eq!(hooks.after.lock().unwrap().len(), 1);
    assert!(matches!(finish_reason(&chunks), FinishReason::EndTurn));
}

/// A cancel during the `before` hooks (an approval being asked) does
/// not run the tool, and the `after` hooks see the synthesized result.
#[tokio::test]
async fn cancel_during_before_hooks_skips_the_tool_but_pairs_hooks() {
    let control = RunControl::new();
    let quick = Arc::new(Quick::named("quick"));
    let mut registry = ToolRegistry::new();
    registry.register(quick.clone()).unwrap();
    let model = ScriptedModel::new([tool_calls_turn(&[("t1", "quick")]), text_turn("done")]);
    let hooks = Arc::new(Hooks {
        cancel_in_before: Some(control.clone()),
        ..Hooks::default()
    });
    let chunks = collect(&model, &registry, config(&control, vec![hooks.clone()])).await;

    assert_eq!(quick.calls(), 0);
    assert_error(result_of(&chunks, "t1"), NOT_RUN);
    assert!(cancelled_of(&chunks, "t1"));
    let after = hooks.after.lock().unwrap();
    assert_eq!(after.len(), 1);
    assert_eq!(after[0].1.as_text(), Some(NOT_RUN));
    assert!(matches!(finish_reason(&chunks), FinishReason::EndTurn));
}

/// `cancel_tool` is a no-op for an unknown id, a call that already has
/// its result, and any call once the run is over.
#[tokio::test]
async fn cancel_tool_is_false_outside_the_step_in_flight() {
    let control = RunControl::new();
    struct CancelFinished(RunControl, Mutex<Option<bool>>);
    #[async_trait::async_trait]
    impl ToolDyn for CancelFinished {
        fn name(&self) -> &str {
            "second"
        }
        fn tool_definition(&self) -> ToolDefinition {
            definition("second")
        }
        async fn call(&self, _: Value, _ctx: &ToolContext) -> ToolResultContent {
            *self.1.lock().unwrap() =
                Some(self.0.cancel_tool("t1") || self.0.cancel_tool("unknown"));
            ToolResultContent::text("ok")
        }
    }
    let probe = Arc::new(CancelFinished(control.clone(), Mutex::new(None)));
    let mut registry = ToolRegistry::new();
    registry.register(Arc::new(Quick::named("first"))).unwrap();
    registry.register(probe.clone()).unwrap();
    let model = ScriptedModel::new([
        tool_calls_turn(&[("t1", "first"), ("t2", "second")]),
        text_turn("done"),
    ]);
    let chunks = collect(&model, &registry, config(&control, vec![])).await;

    assert_eq!(
        *probe.1.lock().unwrap(),
        Some(false),
        "`t1` already has its result and `unknown` does not exist"
    );
    assert!(matches!(finish_reason(&chunks), FinishReason::EndTurn));
    assert!(!control.cancel_tool("t2"), "the run is over");
}

/// Cancelling the caller's token while a tool runs is still a run
/// abort, not a per-call cancel.
#[tokio::test]
async fn caller_cancellation_still_aborts_the_run() {
    let control = RunControl::new();
    let hang = Arc::new(Hang::default());
    let mut registry = ToolRegistry::new();
    registry.register(hang.clone()).unwrap();
    let model = ScriptedModel::new([tool_calls_turn(&[("t1", "hang")]), text_turn("done")]);
    let caller = CancellationToken::new();
    let mut config = config(&control, vec![]);
    config.cancellation = Some(caller.clone());

    let canceller = {
        let (caller, hang) = (caller.clone(), hang.clone());
        tokio::spawn(async move {
            hang.started.notified().await;
            caller.cancel();
        })
    };
    let chunks = collect(&model, &registry, config).await;
    canceller.await.unwrap();

    assert_eq!(
        finish_reason(&chunks),
        FinishReason::Aborted(AbortReason::Cancelled)
    );
    assert!(!control.cancel_tool("t1"));
}

/// Cancels `target` from the `before` hook of `on`.
struct CancelAtGate {
    control: RunControl,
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

/// A call of a batch cancelled after its gates passed, but before the
/// batch started running, never ran: the model is told so rather than
/// that it may have partly completed.
#[tokio::test]
async fn a_batch_call_cancelled_before_it_starts_is_not_run() {
    let control = RunControl::new();
    let quick = Arc::new(Quick {
        safe: true,
        ..Quick::named("quick")
    });
    let mut registry = ToolRegistry::new();
    registry.register(quick.clone()).unwrap();
    let model = ScriptedModel::new([
        tool_calls_turn(&[("t1", "quick"), ("t2", "quick")]),
        text_turn("done"),
    ]);
    let gate = Arc::new(CancelAtGate {
        control: control.clone(),
        on: "t2",
        target: "t1",
    });
    let mut config = config(&control, vec![gate]);
    config.tool_concurrency = 2;
    let chunks = collect(&model, &registry, config).await;

    assert_error(result_of(&chunks, "t1"), NOT_RUN);
    assert!(cancelled_of(&chunks, "t1"));
    assert_eq!(result_of(&chunks, "t2").as_text(), Some("ok"));
    assert_eq!(quick.calls(), 1);
}

/// A call can be cancelled as soon as its `ToolCallStarted` chunk goes
/// out, while the model is still streaming the turn: it is not
/// invoked once the turn ends.
#[tokio::test]
async fn cancel_from_tool_call_started_works_mid_turn() {
    let control = RunControl::new();
    let quick = Arc::new(Quick::named("quick"));
    let mut registry = ToolRegistry::new();
    registry.register(quick.clone()).unwrap();
    let model = ScriptedModel::new([
        tool_calls_turn(&[("t1", "quick"), ("t2", "quick")]),
        text_turn("done"),
    ]);
    let mut stream = run_chat(
        &model,
        vec![Message::user("hi")],
        &registry,
        config(&control, vec![]),
    )
    .await
    .expect("run starts");
    let mut chunks = Vec::new();
    let mut accepted = None;
    while let Some(chunk) = stream.next().await {
        let chunk = chunk.expect("no error");
        if let StreamChunk::ToolCallStarted { call_id, .. } = &chunk
            && call_id == "t1"
        {
            accepted = Some(control.cancel_tool("t1"));
        }
        chunks.push(chunk);
    }

    assert_eq!(accepted, Some(true));
    assert_error(result_of(&chunks, "t1"), NOT_RUN);
    assert!(cancelled_of(&chunks, "t1"));
    assert_eq!(result_of(&chunks, "t2").as_text(), Some("ok"));
    assert_eq!(quick.calls(), 1);
}

/// Tries to cancel each call when its `ToolResult` chunk goes by.
#[derive(Default)]
struct CancelOnResult {
    control: RunControl,
    accepted: Mutex<Vec<bool>>,
}

#[async_trait::async_trait]
impl ChatMiddleware for CancelOnResult {
    async fn on_chunk(&self, chunk: &StreamChunk) {
        if let StreamChunk::ToolResult { call_id, .. } = chunk {
            let accepted = self.control.cancel_tool(call_id);
            self.accepted.lock().unwrap().push(accepted);
        }
    }
}

/// Once a call's result is out, `cancel_tool` says it was too late.
#[tokio::test]
async fn cancel_tool_is_false_once_the_result_is_out() {
    let control = RunControl::new();
    let mut registry = ToolRegistry::new();
    registry.register(Arc::new(Quick::named("quick"))).unwrap();
    let model = ScriptedModel::new([
        tool_calls_turn(&[("t1", "quick"), ("t2", "quick")]),
        text_turn("done"),
    ]);
    let observer = Arc::new(CancelOnResult {
        control: control.clone(),
        ..CancelOnResult::default()
    });
    let chunks = collect(&model, &registry, config(&control, vec![observer.clone()])).await;

    assert_eq!(result_of(&chunks, "t1").as_text(), Some("ok"));
    assert_eq!(*observer.accepted.lock().unwrap(), [false, false]);
}

/// An `Await` edit cancelled halfway through is waited for: it finishes
/// its write, its result is what it returned (in the `ToolResult`
/// chunk, marked cancelled, in what the `after` hooks see, and in
/// `new_messages`), while a `Race` call cancelled in the same step
/// still gets the engine's text.
#[tokio::test]
async fn await_policy_records_what_the_tool_returned_after_its_cancel() {
    let control = RunControl::new();
    let edit = Arc::new(Edit::default());
    let hang = Arc::new(Hang::default());
    let mut registry = ToolRegistry::new();
    registry.register(edit.clone()).unwrap();
    registry.register(hang.clone()).unwrap();
    let model = ScriptedModel::new([
        tool_calls_turn(&[("t1", "edit"), ("t2", "hang")]),
        text_turn("done"),
    ]);

    let canceller = {
        let (control, edit, hang) = (control.clone(), edit.clone(), hang.clone());
        tokio::spawn(async move {
            edit.started.notified().await;
            assert!(control.cancel_tool("t1"));
            hang.started.notified().await;
            assert!(control.cancel_tool("t2"));
        })
    };
    let hooks = Arc::new(Hooks::default());
    let chunks = collect(&model, &registry, config(&control, vec![hooks.clone()])).await;
    canceller.await.unwrap();

    assert_eq!(*edit.file.lock().unwrap(), "first half, second half");
    let applied = result_of(&chunks, "t1");
    assert!(!applied.is_error);
    assert_eq!(applied.as_text(), Some("edit applied"));
    assert!(cancelled_of(&chunks, "t1"));
    assert_error(result_of(&chunks, "t2"), WHILE_RUNNING);
    assert!(cancelled_of(&chunks, "t2"));

    let expected = pairs(&[("t1", "edit applied"), ("t2", WHILE_RUNNING)]);
    let after: Vec<_> = hooks
        .after
        .lock()
        .unwrap()
        .iter()
        .map(|(id, content)| (id.clone(), content.as_text().map(str::to_owned)))
        .collect();
    assert_eq!(after, expected);
    assert_eq!(committed_results(&chunks), expected);
    assert!(matches!(finish_reason(&chunks), FinishReason::EndTurn));
}

/// [`Hang`] or [`Edit`], safe to run alongside other calls.
struct Safe(Arc<dyn ToolDyn>);

#[async_trait::async_trait]
impl ToolDyn for Safe {
    fn name(&self) -> &str {
        self.0.name()
    }
    fn tool_definition(&self) -> ToolDefinition {
        self.0.tool_definition()
    }
    fn concurrency_safe(&self) -> bool {
        true
    }
    fn cancel_policy(&self) -> CancelPolicy {
        self.0.cancel_policy()
    }
    async fn call(&self, args: Value, ctx: &ToolContext) -> ToolResultContent {
        self.0.call(args, ctx).await
    }
}

/// In a batch, an `Await` call cancelled while it runs is waited for
/// while its `Race` sibling cancelled alongside it is dropped, and the
/// results keep the order of the calls.
#[tokio::test]
async fn await_policy_in_a_batch_keeps_the_calls_order() {
    let control = RunControl::new();
    let hang = Arc::new(Hang::default());
    let edit = Arc::new(Edit::default());
    let mut registry = ToolRegistry::new();
    registry.register(Arc::new(Safe(hang.clone()))).unwrap();
    registry.register(Arc::new(Safe(edit.clone()))).unwrap();
    let model = ScriptedModel::new([
        tool_calls_turn(&[("t1", "hang"), ("t2", "edit")]),
        text_turn("done"),
    ]);
    let canceller = {
        let (control, edit, hang) = (control.clone(), edit.clone(), hang.clone());
        tokio::spawn(async move {
            hang.started.notified().await;
            edit.started.notified().await;
            assert!(control.cancel_tool("t2"));
            assert!(control.cancel_tool("t1"));
        })
    };
    let mut config = config(&control, vec![]);
    config.tool_concurrency = 2;
    let chunks = collect(&model, &registry, config).await;
    canceller.await.unwrap();

    assert_eq!(
        committed_results(&chunks),
        pairs(&[("t1", WHILE_RUNNING), ("t2", "edit applied")])
    );
    assert!(cancelled_of(&chunks, "t1"));
    assert!(cancelled_of(&chunks, "t2"));
    assert_eq!(*edit.file.lock().unwrap(), "first half, second half");
}

/// An `Await` call cancelled before its turn is never invoked: there is
/// nothing to wait for.
#[tokio::test]
async fn await_policy_cancelled_before_its_turn_is_not_run() {
    let control = RunControl::new();
    let first = Arc::new(Quick {
        cancel: Some((control.clone(), "t2")),
        ..Quick::named("first")
    });
    let second = Arc::new(Quick {
        awaits: true,
        ..Quick::named("second")
    });
    let mut registry = ToolRegistry::new();
    registry.register(first.clone()).unwrap();
    registry.register(second.clone()).unwrap();
    let model = ScriptedModel::new([
        tool_calls_turn(&[("t1", "first"), ("t2", "second")]),
        text_turn("done"),
    ]);
    let chunks = collect(&model, &registry, config(&control, vec![])).await;

    assert_eq!(second.calls(), 0);
    assert_error(result_of(&chunks, "t2"), NOT_RUN);
    assert!(cancelled_of(&chunks, "t2"));
}

/// Counts the closing hooks it receives.
#[derive(Default)]
struct Closes {
    count: AtomicUsize,
}

#[async_trait::async_trait]
impl ChatMiddleware for Closes {
    async fn on_run_finished(&self, _: &RunFinishedInfo<'_>) {
        self.count.fetch_add(1, Ordering::SeqCst);
    }
    async fn on_run_error(&self, _: &RunErrorInfo<'_>) {
        self.count.fetch_add(1, Ordering::SeqCst);
    }
    fn on_run_dropped(&self, _: &RunId) {
        self.count.fetch_add(1, Ordering::SeqCst);
    }
}

/// A run cancellation while the engine waits for an `Await` call that
/// `cancel_tool` stopped: the engine keeps waiting, the call keeps what
/// the tool returned, marked cancelled and through its `after` hooks,
/// the run ends aborted by the cancellation, and each middleware gets
/// one closing hook.
#[tokio::test]
async fn run_cancel_while_awaiting_a_cancelled_call_keeps_waiting() {
    let control = RunControl::new();
    let slow = Arc::new(Slow::new(Some(Duration::from_millis(100)), true));
    let mut registry = ToolRegistry::new();
    registry.register(slow.clone()).unwrap();
    let model = ScriptedModel::new([tool_calls_turn(&[("t1", "slow")]), text_turn("done")]);
    let caller = CancellationToken::new();
    let hooks = Arc::new(Hooks::default());
    let closes = Arc::new(Closes::default());
    let mut config = config(&control, vec![hooks.clone(), closes.clone()]);
    config.cancellation = Some(caller.clone());

    let canceller = {
        let (control, caller, slow) = (control.clone(), caller.clone(), slow.clone());
        tokio::spawn(async move {
            slow.started.notified().await;
            assert!(control.cancel_tool("t1"));
            slow.saw_cancel.notified().await;
            caller.cancel();
        })
    };
    let chunks = collect(&model, &registry, config).await;
    canceller.await.unwrap();

    assert_eq!(
        finish_reason(&chunks),
        FinishReason::Aborted(AbortReason::Cancelled)
    );
    assert!(slow.finished.load(Ordering::SeqCst));
    assert_error(result_of(&chunks, "t1"), REAL_FAILURE);
    assert!(cancelled_of(&chunks, "t1"));
    assert_eq!(count_results(&chunks, "t1"), 1);
    assert_eq!(committed_results(&chunks), pairs(&[("t1", REAL_FAILURE)]));
    let after = hooks.after.lock().unwrap();
    assert_eq!(after.len(), 1);
    assert_eq!(after[0].0, "t1");
    assert_error(&after[0].1, REAL_FAILURE);
    assert_eq!(closes.count.load(Ordering::SeqCst), 1);
}

/// `Await` tool: counts its calls, signals `started`, waits for its
/// token if `watch_token` and signals `saw_cancel`, then returns an
/// error result after `tail` (or never).
struct Slow {
    started: Notify,
    saw_cancel: Notify,
    finished: AtomicBool,
    calls: AtomicUsize,
    tail: Option<Duration>,
    watch_token: bool,
}

impl Slow {
    fn new(tail: Option<Duration>, watch_token: bool) -> Self {
        Self {
            started: Notify::new(),
            saw_cancel: Notify::new(),
            finished: AtomicBool::new(false),
            calls: AtomicUsize::new(0),
            tail,
            watch_token,
        }
    }
}

const REAL_FAILURE: &str = "real failure after cancel";

#[async_trait::async_trait]
impl ToolDyn for Slow {
    fn name(&self) -> &str {
        "slow"
    }
    fn tool_definition(&self) -> ToolDefinition {
        definition("slow")
    }
    fn cancel_policy(&self) -> CancelPolicy {
        CancelPolicy::Await
    }
    async fn call(&self, _: Value, ctx: &ToolContext) -> ToolResultContent {
        self.calls.fetch_add(1, Ordering::SeqCst);
        self.started.notify_one();
        if self.watch_token {
            ctx.cancellation().cancelled().await;
            self.saw_cancel.notify_one();
        }
        match self.tail {
            Some(tail) => tokio::time::sleep(tail).await,
            None => std::future::pending::<()>().await,
        }
        self.finished.store(true, Ordering::SeqCst);
        ToolResultContent::error(REAL_FAILURE)
    }
}

/// How many `ToolResult` chunks the call got.
fn count_results(chunks: &[StreamChunk], call: &str) -> usize {
    chunks
        .iter()
        .filter(|c| matches!(c, StreamChunk::ToolResult { call_id, .. } if call_id == call))
        .count()
}

/// The timeout fires while the engine waits for a cancelled `Await`
/// call: the run aborts and drops it, the call gets one result, not
/// marked cancelled, and each middleware one closing hook.
#[tokio::test]
async fn timeout_while_awaiting_a_cancelled_call_aborts() {
    let control = RunControl::new();
    let slow = Arc::new(Slow::new(None, true));
    let mut registry = ToolRegistry::new();
    registry.register(slow.clone()).unwrap();
    let model = ScriptedModel::new([tool_calls_turn(&[("t1", "slow")]), text_turn("done")]);
    let closes = Arc::new(Closes::default());
    let mut config = config(&control, vec![closes.clone()]);
    config.timeout = Some(Duration::from_millis(300));
    let saw_cancel = {
        let (control, slow) = (control.clone(), slow.clone());
        tokio::spawn(async move {
            slow.started.notified().await;
            assert!(control.cancel_tool("t1"));
            slow.saw_cancel.notified().await;
        })
    };
    let chunks = collect(&model, &registry, config).await;
    tokio::time::timeout(Duration::from_secs(1), saw_cancel)
        .await
        .expect("the engine never got to the wait")
        .unwrap();

    assert!(!slow.finished.load(Ordering::SeqCst));
    assert!(
        matches!(
            finish_reason(&chunks),
            FinishReason::Aborted(AbortReason::Timeout(_))
        ),
        "{:?}",
        finish_reason(&chunks)
    );
    assert!(result_of(&chunks, "t1").is_error);
    assert!(!cancelled_of(&chunks, "t1"));
    assert_eq!(count_results(&chunks, "t1"), 1);
    assert_eq!(closes.count.load(Ordering::SeqCst), 1);
}

/// An `Await` tool that never looks at its token is still waited for,
/// and an error result it returns is recorded as-is (not replaced by
/// the engine's text), marked cancelled; `after` sees it once.
#[tokio::test]
async fn await_tool_ignoring_its_token_is_waited_for_and_its_error_kept() {
    let control = RunControl::new();
    let slow = Arc::new(Slow::new(Some(Duration::from_millis(150)), false));
    let mut registry = ToolRegistry::new();
    registry.register(slow.clone()).unwrap();
    let model = ScriptedModel::new([tool_calls_turn(&[("t1", "slow")]), text_turn("done")]);
    let hooks = Arc::new(Hooks::default());
    let closes = Arc::new(Closes::default());
    let canceller = {
        let (control, slow) = (control.clone(), slow.clone());
        tokio::spawn(async move {
            slow.started.notified().await;
            assert!(control.cancel_tool("t1"));
        })
    };
    let chunks = collect(
        &model,
        &registry,
        config(&control, vec![hooks.clone(), closes.clone()]),
    )
    .await;
    canceller.await.unwrap();

    assert!(slow.finished.load(Ordering::SeqCst));
    assert_error(result_of(&chunks, "t1"), REAL_FAILURE);
    assert!(cancelled_of(&chunks, "t1"));
    assert_eq!(count_results(&chunks, "t1"), 1);
    let after = hooks.after.lock().unwrap();
    assert_eq!(after.len(), 1);
    assert_eq!(after[0].1.as_text(), Some(REAL_FAILURE));
    assert!(matches!(finish_reason(&chunks), FinishReason::EndTurn));
    assert_eq!(closes.count.load(Ordering::SeqCst), 1);
}

/// Cancelled during its `before` hooks, an `Await` tool is not invoked
/// (nothing to wait for), its hooks pair up and the chunk is marked.
#[tokio::test]
async fn await_tool_cancelled_in_before_hooks_is_not_invoked() {
    let control = RunControl::new();
    let slow = Arc::new(Slow::new(None, true));
    let mut registry = ToolRegistry::new();
    registry.register(slow.clone()).unwrap();
    let model = ScriptedModel::new([tool_calls_turn(&[("t1", "slow")]), text_turn("done")]);
    let hooks = Arc::new(Hooks {
        cancel_in_before: Some(control.clone()),
        ..Hooks::default()
    });
    let chunks = tokio::time::timeout(
        Duration::from_secs(10),
        collect(&model, &registry, config(&control, vec![hooks.clone()])),
    )
    .await
    .expect("must not wait for a tool never invoked");

    assert_eq!(slow.calls.load(Ordering::SeqCst), 0);
    assert_error(result_of(&chunks, "t1"), NOT_RUN);
    assert!(cancelled_of(&chunks, "t1"));
    assert_eq!(hooks.before.lock().unwrap().len(), 1);
    assert_eq!(hooks.after.lock().unwrap().len(), 1);
}

/// Without any `cancel_tool`, an `Await` tool that finishes is not
/// marked cancelled.
#[tokio::test]
async fn await_tool_not_cancelled_is_not_marked() {
    let control = RunControl::new();
    let slow = Arc::new(Slow::new(Some(Duration::from_millis(1)), false));
    let mut registry = ToolRegistry::new();
    registry.register(slow.clone()).unwrap();
    let model = ScriptedModel::new([tool_calls_turn(&[("t1", "slow")]), text_turn("done")]);
    let chunks = collect(&model, &registry, config(&control, vec![])).await;

    assert_error(result_of(&chunks, "t1"), REAL_FAILURE);
    assert!(!cancelled_of(&chunks, "t1"));
}

/// Cancels the run from its `before` hook and lets the call go on.
struct CancelRunInBefore(CancellationToken);

#[async_trait::async_trait]
impl ChatMiddleware for CancelRunInBefore {
    async fn on_before_tool_call(&self, _: &ToolCallInfo, _: &Value) -> ToolDecision {
        self.0.cancel();
        ToolDecision::Continue
    }
}

/// A run cancellation (not `cancel_tool`) landing at the end of a
/// call's `before` hooks fires the call's token too, but it is an
/// abort: the call is answered as not run by the abort, not marked
/// cancelled.
#[tokio::test]
async fn run_cancel_during_before_hooks_is_not_marked_cancelled() {
    let control = RunControl::new();
    let slow = Arc::new(Slow::new(None, true));
    let mut registry = ToolRegistry::new();
    registry.register(slow.clone()).unwrap();
    let model = ScriptedModel::new([tool_calls_turn(&[("t1", "slow")]), text_turn("done")]);
    let caller = CancellationToken::new();
    let mut config = config(&control, vec![Arc::new(CancelRunInBefore(caller.clone()))]);
    config.cancellation = Some(caller.clone());
    let chunks = collect(&model, &registry, config).await;

    assert_eq!(
        finish_reason(&chunks),
        FinishReason::Aborted(AbortReason::Cancelled)
    );
    assert_eq!(slow.calls.load(Ordering::SeqCst), 0);
    assert_error(
        result_of(&chunks, "t1"),
        "Tool not run: the run was aborted (cancelled by caller)",
    );
    assert!(!cancelled_of(&chunks, "t1"));
}
