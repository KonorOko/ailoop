#![cfg(test)]

//! A run aborted part-way through a step still runs the `after` hooks of
//! the calls that have a result, under one deadline for the whole step:
//! what a hook transforms reaches the history and the `ToolResult`
//! chunk, and what a hook that does not finish in time leaves unprocessed
//! is withheld rather than shown raw. The clock is paused, so the
//! deadline is measured exactly.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use ailoop::{
    AbortReason, CancelPolicy, CancellationToken, ChatMiddleware, Conversation, FinishReason,
    Message, ResumeDecision, RunControl, RunFinishedInfo, RunOptions, RunOutcome, Sanitize,
    StreamChunk, ToolCallInfo, ToolDecision, ToolDefinition, ToolResultBlock, ToolResultContent,
    UserBlock,
};
use ailoop_core::testing::ScriptedModel;
use ailoop_tools::{ToolContext, ToolDyn};
use async_trait::async_trait;
use serde_json::{Value, json};
use tokio::sync::Notify;
use tokio::time::Instant;

/// How long the engine gives the `after` hooks of an aborted step.
const CLOSE: Duration = Duration::from_secs(2);
const TIMEOUT: Duration = Duration::from_secs(10);
const SECRET: &str = "secret";
const REDACTED: &str = "[redacted]";

fn definition(name: &str) -> ToolDefinition {
    ToolDefinition::new(
        name,
        "stub",
        json!({"type":"object","properties":{},"required":[]}),
        vec![],
    )
}

fn calls(ids_and_names: &[(&str, &str)]) -> Vec<StreamChunk> {
    ids_and_names
        .iter()
        .map(|(id, name)| StreamChunk::ToolCallFinished {
            call_id: (*id).into(),
            name: (*name).into(),
            args: json!({}),
        })
        .chain(std::iter::once(StreamChunk::TurnFinished {
            reason: FinishReason::ToolUse,
            usage: ailoop::Usage::default(),
            service_tier: None,
            model: None,
        }))
        .collect()
}

fn text(content: &ToolResultContent) -> &str {
    match content.blocks.as_slice() {
        [ToolResultBlock::Text { text }] => text,
        other => panic!("expected one text block, got {other:?}"),
    }
}

fn tool_results(messages: &[Message]) -> Vec<(String, ToolResultContent)> {
    messages
        .iter()
        .filter_map(|m| match m {
            Message::User { blocks } => Some(blocks),
            _ => None,
        })
        .flatten()
        .filter_map(|b| match b {
            UserBlock::ToolResult {
                call_id, content, ..
            } => Some((call_id.clone(), content.clone())),
            _ => None,
        })
        .collect()
}

fn withheld(reason: &str) -> String {
    format!("Tool result withheld: the run was aborted ({reason}) before its output was processed")
}

fn assert_withheld(content: &ToolResultContent, reason: &str) {
    assert!(content.is_error, "a withheld result is an error");
    assert_eq!(text(content), withheld(reason));
}

fn assert_aborted_while_running(content: &ToolResultContent, reason: &str) {
    assert!(content.is_error);
    assert_eq!(
        text(content),
        format!("the run was aborted ({reason}) while it ran; it may have partly completed")
    );
}

/// Returns `"secret"` at once, and keeps the token it was given.
#[derive(Default)]
struct Returns {
    token: Mutex<Option<CancellationToken>>,
}

#[async_trait]
impl ToolDyn for Returns {
    fn name(&self) -> &str {
        "returns"
    }
    fn tool_definition(&self) -> ToolDefinition {
        definition("returns")
    }
    fn concurrency_safe(&self) -> bool {
        true
    }
    async fn call(&self, _: Value, ctx: &ToolContext) -> ToolResultContent {
        *self.token.lock().unwrap() = Some(ctx.cancellation().clone());
        ToolResultContent::text(SECRET)
    }
}

/// Never returns; cancels `cancel` as it starts when set.
struct Stall {
    cancel: Option<CancellationToken>,
}

#[async_trait]
impl ToolDyn for Stall {
    fn name(&self) -> &str {
        "stall"
    }
    fn tool_definition(&self) -> ToolDefinition {
        definition("stall")
    }
    fn concurrency_safe(&self) -> bool {
        true
    }
    async fn call(&self, _: Value, _: &ToolContext) -> ToolResultContent {
        if let Some(token) = &self.cancel {
            token.cancel();
        }
        std::future::pending().await
    }
}

/// `CancelPolicy::Await`: cancels the run as it starts, waits for its
/// token and still answers `"secret"`.
struct Awaits {
    cancel: CancellationToken,
}

#[async_trait]
impl ToolDyn for Awaits {
    fn name(&self) -> &str {
        "awaits"
    }
    fn tool_definition(&self) -> ToolDefinition {
        definition("awaits")
    }
    fn concurrency_safe(&self) -> bool {
        true
    }
    fn cancel_policy(&self) -> CancelPolicy {
        CancelPolicy::Await
    }
    async fn call(&self, _: Value, ctx: &ToolContext) -> ToolResultContent {
        self.cancel.cancel();
        tokio::task::yield_now().await;
        ctx.cancellation().cancelled().await;
        ToolResultContent::text(SECRET)
    }
}

/// Stops its own call with `RunControl::cancel_tool`. With `awaits` it
/// is a `CancelPolicy::Await` tool and still answers `"secret"` after;
/// otherwise it never returns.
struct Stops {
    name: &'static str,
    control: RunControl,
    awaits: bool,
}

#[async_trait]
impl ToolDyn for Stops {
    fn name(&self) -> &str {
        self.name
    }
    fn tool_definition(&self) -> ToolDefinition {
        definition(self.name)
    }
    fn concurrency_safe(&self) -> bool {
        true
    }
    fn cancel_policy(&self) -> CancelPolicy {
        if self.awaits {
            CancelPolicy::Await
        } else {
            CancelPolicy::Race
        }
    }
    async fn call(&self, _: Value, ctx: &ToolContext) -> ToolResultContent {
        assert!(self.control.cancel_tool(ctx.call_id()));
        if self.awaits {
            tokio::task::yield_now().await;
            ctx.cancellation().cancelled().await;
            ToolResultContent::text(SECRET)
        } else {
            std::future::pending().await
        }
    }
}

/// Backgroundable, never returns; signals `started`.
#[derive(Default)]
struct Moves {
    started: Notify,
}

#[async_trait]
impl ToolDyn for Moves {
    fn name(&self) -> &str {
        "moves"
    }
    fn tool_definition(&self) -> ToolDefinition {
        definition("moves")
    }
    fn concurrency_safe(&self) -> bool {
        true
    }
    fn backgroundable(&self) -> bool {
        true
    }
    async fn call(&self, _: Value, _: &ToolContext) -> ToolResultContent {
        self.started.notify_one();
        std::future::pending().await
    }
}

/// The middleware under test: its `_mut` hook redacts `"secret"`, and
/// what it records tells which hooks ran, in which order, and what the
/// chunks carried.
#[derive(Default)]
struct Probe {
    /// Calls whose `before` hook skips them.
    skip: Vec<&'static str>,
    /// Calls whose `before` hook defers them.
    defer: Vec<&'static str>,
    /// Calls whose `before` hook stops them with `cancel_tool`.
    cancel_in_before: Vec<&'static str>,
    control: Option<RunControl>,
    /// Each `_mut` hook waits this long before it redacts.
    mut_delay: Duration,
    /// Calls whose `_mut` hook never ends.
    hang_mut: Vec<&'static str>,
    /// Calls whose `_mut` hook appends a note and then never ends.
    edit_then_hang_mut: Vec<&'static str>,
    /// Calls whose observer never ends.
    hang_observer: Vec<&'static str>,
    /// The token a tool saw, to check from the first `_mut` hook.
    watch: Option<Arc<Returns>>,
    /// Cancels this token when the chunk of the call arrives.
    cancel_on_result: Mutex<Option<(&'static str, CancellationToken)>>,
    mut_started: Mutex<Vec<String>>,
    mut_done: Mutex<Vec<String>>,
    observed: Mutex<Vec<(String, ToolResultContent)>>,
    /// `(call_id, content, cancelled)` of each `ToolResult` chunk.
    results: Mutex<Vec<(String, ToolResultContent, bool)>>,
    /// `"backgrounded:<id>"` and `"result:<id>"`, in the order they came.
    events: Mutex<Vec<String>>,
    cancelled_when_first_hook_ran: Mutex<Vec<bool>>,
    closing: AtomicUsize,
}

impl Probe {
    fn mut_started(&self) -> Vec<String> {
        self.mut_started.lock().unwrap().clone()
    }
    fn mut_done(&self) -> Vec<String> {
        self.mut_done.lock().unwrap().clone()
    }
    fn observed_ids(&self) -> Vec<String> {
        self.observed
            .lock()
            .unwrap()
            .iter()
            .map(|(id, _)| id.clone())
            .collect()
    }
    fn results(&self) -> Vec<(String, ToolResultContent, bool)> {
        self.results.lock().unwrap().clone()
    }
    fn chunk_results(&self) -> Vec<(String, ToolResultContent)> {
        self.results()
            .into_iter()
            .map(|(id, content, _)| (id, content))
            .collect()
    }
    fn marked(&self) -> Vec<String> {
        self.results()
            .into_iter()
            .filter(|(.., cancelled)| *cancelled)
            .map(|(id, ..)| id)
            .collect()
    }
    fn events(&self) -> Vec<String> {
        self.events.lock().unwrap().clone()
    }
}

#[async_trait]
impl ChatMiddleware for Probe {
    async fn on_before_tool_call(&self, call: &ToolCallInfo, _: &Value) -> ToolDecision {
        let id = call.call_id.as_str();
        if self.cancel_in_before.contains(&id) {
            self.control.as_ref().unwrap().cancel_tool(id);
        }
        if self.skip.contains(&id) {
            ToolDecision::Skip {
                reason: "nope".into(),
            }
        } else if self.defer.contains(&id) {
            ToolDecision::Defer {
                reason: "ask".into(),
            }
        } else {
            ToolDecision::Continue
        }
    }

    async fn on_after_tool_call_mut(
        &self,
        call: &ToolCallInfo,
        _: &Value,
        result: &mut ToolResultContent,
    ) {
        let id = call.call_id.as_str();
        self.mut_started.lock().unwrap().push(id.to_string());
        if let Some(returns) = &self.watch {
            let token = returns.token.lock().unwrap().clone().expect("tool ran");
            self.cancelled_when_first_hook_ran
                .lock()
                .unwrap()
                .push(token.is_cancelled());
        }
        if self.edit_then_hang_mut.contains(&id) {
            if let Some(ToolResultBlock::Text { text }) = result.blocks.first_mut() {
                text.push_str(" [partial edit]");
            }
            std::future::pending::<()>().await;
        }
        if self.hang_mut.contains(&id) {
            std::future::pending::<()>().await;
        }
        if !self.mut_delay.is_zero() {
            tokio::time::sleep(self.mut_delay).await;
        }
        for block in &mut result.blocks {
            if let ToolResultBlock::Text { text } = block {
                *text = text.replace(SECRET, REDACTED);
            }
        }
        self.mut_done.lock().unwrap().push(id.to_string());
    }

    async fn on_after_tool_call(&self, call: &ToolCallInfo, _: &Value, result: &ToolResultContent) {
        self.observed
            .lock()
            .unwrap()
            .push((call.call_id.clone(), result.clone()));
        if self.hang_observer.contains(&call.call_id.as_str()) {
            std::future::pending::<()>().await;
        }
    }

    async fn on_chunk(&self, chunk: &StreamChunk) {
        match chunk {
            StreamChunk::ToolResult {
                call_id,
                content,
                cancelled,
                ..
            } => {
                self.results
                    .lock()
                    .unwrap()
                    .push((call_id.clone(), content.clone(), *cancelled));
                self.events
                    .lock()
                    .unwrap()
                    .push(format!("result:{call_id}"));
                let mut watched = self.cancel_on_result.lock().unwrap();
                if let Some((id, token)) = watched.as_ref()
                    && id == call_id
                {
                    token.cancel();
                    *watched = None;
                }
            }
            StreamChunk::ToolBackgrounded { call_id, .. } => {
                self.events
                    .lock()
                    .unwrap()
                    .push(format!("backgrounded:{call_id}"));
            }
            _ => {}
        }
    }

    async fn on_run_finished(&self, _: &RunFinishedInfo<'_>) {
        self.closing.fetch_add(1, Ordering::SeqCst);
    }
}

/// What aborts the run.
#[derive(Clone, Copy, Debug)]
enum Abort {
    /// A tool cancels the run's token.
    Cancel,
    /// The run's timeout passes.
    Timeout,
}

impl Abort {
    fn reason(self) -> String {
        match self {
            Abort::Cancel => AbortReason::Cancelled.to_string(),
            Abort::Timeout => AbortReason::Timeout(TIMEOUT).to_string(),
        }
    }

    /// When the abort starts, from the start of the run.
    fn at(self) -> Duration {
        match self {
            Abort::Cancel => Duration::ZERO,
            Abort::Timeout => TIMEOUT,
        }
    }

    fn options(self, token: &CancellationToken) -> RunOptions {
        match self {
            Abort::Cancel => RunOptions::new().cancellation(token.clone()),
            Abort::Timeout => RunOptions::new().timeout(TIMEOUT),
        }
    }

    /// The call that never returns, and that ends the run when this
    /// abort is a cancellation.
    fn stall(self, token: &CancellationToken) -> Arc<Stall> {
        Arc::new(Stall {
            cancel: matches!(self, Abort::Cancel).then(|| token.clone()),
        })
    }
}

struct Ran {
    outcome: RunOutcome,
    chat: Conversation<ScriptedModel>,
    /// How long the run took after the abort started.
    closing_took: Duration,
}

impl Ran {
    fn results(&self) -> Vec<(String, ToolResultContent)> {
        tool_results(&self.outcome.new_messages)
    }

    fn ids(&self) -> Vec<String> {
        self.results().into_iter().map(|(id, _)| id).collect()
    }

    fn content(&self, id: &str) -> ToolResultContent {
        self.results()
            .into_iter()
            .find(|(call, _)| call == id)
            .unwrap_or_else(|| panic!("no result for {id}"))
            .1
    }
}

/// Runs one step of `calls` over `tools` with `middlewares` until `abort`
/// ends it.
async fn run_aborted(
    abort: Abort,
    options: RunOptions,
    tools: Vec<Arc<dyn ToolDyn>>,
    middlewares: Vec<Arc<dyn ChatMiddleware>>,
    call_list: &[(&str, &str)],
) -> Ran {
    let mut builder = Conversation::builder(ScriptedModel::new([calls(call_list)]))
        .tool_concurrency(call_list.len());
    for tool in tools {
        builder = builder.tool_dyn(tool);
    }
    for middleware in middlewares {
        builder = builder.middleware(middleware);
    }
    let mut chat = builder.build().expect("build");
    let start = Instant::now();
    let outcome = chat
        .run_with_options("hi", options)
        .await
        .expect("aborts are Ok");
    let closing_took = start.elapsed() - abort.at();
    assert_eq!(
        outcome.finish_reason,
        FinishReason::Aborted(match abort {
            Abort::Cancel => AbortReason::Cancelled,
            Abort::Timeout => AbortReason::Timeout(TIMEOUT),
        })
    );
    Ran {
        outcome,
        chat,
        closing_took,
    }
}

/// The usual shape: `probe` and the `calls` over `returns`, `stall` and
/// any `extra` tools.
async fn run_probe(
    abort: Abort,
    probe: Probe,
    call_list: &[(&str, &str)],
    extra: Vec<Arc<dyn ToolDyn>>,
) -> (Ran, Arc<Probe>) {
    let token = CancellationToken::new();
    let probe = Arc::new(probe);
    let returns: Arc<dyn ToolDyn> = match &probe.watch {
        Some(watched) => watched.clone(),
        None => Arc::new(Returns::default()),
    };
    let mut tools: Vec<Arc<dyn ToolDyn>> = vec![returns, abort.stall(&token)];
    tools.extend(extra);
    let ran = run_aborted(
        abort,
        abort.options(&token),
        tools,
        vec![probe.clone()],
        call_list,
    )
    .await;
    (ran, probe)
}

fn assert_paired(ran: &Ran) {
    let calls_in_history: Vec<String> = ran
        .chat
        .messages()
        .iter()
        .flat_map(|m| match m {
            Message::Assistant { blocks } => blocks
                .iter()
                .filter_map(|b| match b {
                    ailoop::AssistantBlock::ToolCall { call_id, .. } => Some(call_id.clone()),
                    _ => None,
                })
                .collect::<Vec<_>>(),
            _ => vec![],
        })
        .collect();
    assert_eq!(calls_in_history, ran.ids(), "every tool_use has its result");
}

/// A call that returned goes through its hooks, once each, in the
/// model's order; the one still running is answered by the abort and
/// goes through none.
async fn returned_calls_pass_through_the_hooks(abort: Abort) {
    let (ran, probe) = run_probe(
        abort,
        Probe::default(),
        &[("a", "returns"), ("b", "returns"), ("z", "stall")],
        vec![],
    )
    .await;
    assert_eq!(ran.ids(), ["a", "b", "z"]);
    assert_eq!(text(&ran.content("a")), REDACTED);
    assert_eq!(text(&ran.content("b")), REDACTED);
    assert_aborted_while_running(&ran.content("z"), &abort.reason());
    assert_eq!(probe.mut_started(), ["a", "b"]);
    assert_eq!(probe.mut_done(), ["a", "b"]);
    assert_eq!(probe.observed_ids(), ["a", "b"]);
    assert_eq!(probe.chunk_results(), ran.results());
    assert_eq!(probe.closing.load(Ordering::SeqCst), 1);
    assert_eq!(ran.closing_took, Duration::ZERO);
    assert_paired(&ran);
}

#[tokio::test(start_paused = true)]
async fn returned_calls_pass_through_the_hooks_on_cancellation() {
    returned_calls_pass_through_the_hooks(Abort::Cancel).await;
}

#[tokio::test(start_paused = true)]
async fn returned_calls_pass_through_the_hooks_on_timeout() {
    returned_calls_pass_through_the_hooks(Abort::Timeout).await;
}

/// The run's cancellation waited for an `Await` call; what it returned
/// goes through the hooks, and the chunk keeps its `cancelled` mark.
#[tokio::test(start_paused = true)]
async fn await_call_the_cancellation_waited_for_passes_through_the_hooks() {
    let token = CancellationToken::new();
    let probe = Arc::new(Probe::default());
    let ran = run_aborted(
        Abort::Cancel,
        RunOptions::new().cancellation(token.clone()),
        vec![
            Arc::new(Awaits {
                cancel: token.clone(),
            }),
            Arc::new(Returns::default()),
        ],
        vec![probe.clone()],
        &[("b", "returns"), ("w", "awaits")],
    )
    .await;
    assert_eq!(ran.ids(), ["b", "w"]);
    assert_eq!(text(&ran.content("w")), REDACTED);
    assert_eq!(text(&ran.content("b")), REDACTED);
    assert_eq!(probe.observed_ids(), ["b", "w"]);
    assert_eq!(probe.marked(), ["w"]);
    assert_eq!(probe.chunk_results(), ran.results());
    assert_eq!(probe.closing.load(Ordering::SeqCst), 1);
    assert_paired(&ran);
}

/// A call a `before` hook skipped has its engine-written result; its
/// hooks run and nothing withholds it.
async fn skipped_call_passes_through_the_hooks(abort: Abort) {
    let (ran, probe) = run_probe(
        abort,
        Probe {
            skip: vec!["s"],
            ..Probe::default()
        },
        &[("s", "returns"), ("z", "stall")],
        vec![],
    )
    .await;
    let skipped = ran.content("s");
    assert!(skipped.is_error);
    assert_eq!(text(&skipped), "Tool skipped: nope");
    assert_aborted_while_running(&ran.content("z"), &abort.reason());
    assert_eq!(probe.mut_done(), ["s"]);
    assert_eq!(probe.observed_ids(), ["s"]);
    assert_eq!(probe.chunk_results(), ran.results());
    assert_eq!(probe.closing.load(Ordering::SeqCst), 1);
    assert_paired(&ran);
}

#[tokio::test(start_paused = true)]
async fn skipped_call_passes_through_the_hooks_on_cancellation() {
    skipped_call_passes_through_the_hooks(Abort::Cancel).await;
}

#[tokio::test(start_paused = true)]
async fn skipped_call_passes_through_the_hooks_on_timeout() {
    skipped_call_passes_through_the_hooks(Abort::Timeout).await;
}

/// `cancel_tool` stopped a call during its `before` hook: it never ran,
/// its hooks do, and its chunk is marked cancelled.
async fn call_stopped_before_its_tool_passes_through_the_hooks(abort: Abort) {
    let control = RunControl::new();
    let token = CancellationToken::new();
    let probe = Arc::new(Probe {
        cancel_in_before: vec!["c"],
        control: Some(control.clone()),
        ..Probe::default()
    });
    let ran = run_aborted(
        abort,
        abort.options(&token).control(control),
        vec![Arc::new(Returns::default()), abort.stall(&token)],
        vec![probe.clone()],
        &[("c", "returns"), ("z", "stall")],
    )
    .await;
    let stopped = ran.content("c");
    assert!(stopped.is_error);
    assert_eq!(text(&stopped), "Tool not run: cancelled by the caller");
    assert_aborted_while_running(&ran.content("z"), &abort.reason());
    assert_eq!(probe.mut_done(), ["c"]);
    assert_eq!(probe.observed_ids(), ["c"]);
    assert_eq!(probe.marked(), ["c"]);
    assert_eq!(probe.chunk_results(), ran.results());
    assert_paired(&ran);
}

#[tokio::test(start_paused = true)]
async fn call_stopped_before_its_tool_passes_through_the_hooks_on_cancellation() {
    call_stopped_before_its_tool_passes_through_the_hooks(Abort::Cancel).await;
}

#[tokio::test(start_paused = true)]
async fn call_stopped_before_its_tool_passes_through_the_hooks_on_timeout() {
    call_stopped_before_its_tool_passes_through_the_hooks(Abort::Timeout).await;
}

/// `cancel_tool` stopped two calls while their tools ran: the one that
/// is let go of keeps the engine's text, the `Await` one what it returned
/// (redacted); both go through the hooks and both chunks are marked.
#[tokio::test(start_paused = true)]
async fn calls_stopped_during_their_tool_pass_through_the_hooks() {
    let control = RunControl::new();
    let token = CancellationToken::new();
    let probe = Arc::new(Probe::default());
    let ran = run_aborted(
        Abort::Timeout,
        RunOptions::new().timeout(TIMEOUT).control(control.clone()),
        vec![
            Arc::new(Stops {
                name: "stops",
                control: control.clone(),
                awaits: false,
            }),
            Arc::new(Stops {
                name: "stops_await",
                control: control.clone(),
                awaits: true,
            }),
            Abort::Timeout.stall(&token),
        ],
        vec![probe.clone()],
        &[("p", "stops"), ("q", "stops_await"), ("z", "stall")],
    )
    .await;
    let stopped = ran.content("p");
    assert!(stopped.is_error);
    assert_eq!(
        text(&stopped),
        "Tool cancelled by the caller while running; it may have partly completed"
    );
    assert_eq!(text(&ran.content("q")), REDACTED);
    assert_aborted_while_running(&ran.content("z"), &Abort::Timeout.reason());
    assert_eq!(probe.mut_done(), ["p", "q"]);
    assert_eq!(probe.observed_ids(), ["p", "q"]);
    assert_eq!(probe.marked(), ["p", "q"]);
    assert_eq!(probe.chunk_results(), ran.results());
    assert_paired(&ran);
}

/// A call moved to the background keeps its provisional result, goes
/// through the hooks, and its `tool_backgrounded` chunk comes first.
async fn moved_call_passes_through_the_hooks(abort: Abort) {
    let control = RunControl::new();
    let token = CancellationToken::new();
    let moves = Arc::new(Moves::default());
    let probe = Arc::new(Probe::default());
    let driver = {
        let (control, moves, token) = (control.clone(), moves.clone(), token.clone());
        tokio::spawn(async move {
            moves.started.notified().await;
            assert!(control.background_tool("m"));
            if matches!(abort, Abort::Cancel) {
                token.cancel();
            }
        })
    };
    let ran = run_aborted(
        abort,
        abort.options(&token).control(control),
        vec![
            moves,
            Arc::new(Stall { cancel: None }),
            Arc::new(Returns::default()),
        ],
        vec![probe.clone()],
        &[("m", "moves"), ("a", "returns"), ("z", "stall")],
    )
    .await;
    driver.await.unwrap();
    let moved = ran.content("m");
    assert!(text(&moved).starts_with("Moved to the background while running (call id m)"));
    assert_eq!(text(&ran.content("a")), REDACTED);
    assert_aborted_while_running(&ran.content("z"), &abort.reason());
    assert_eq!(probe.mut_done(), ["m", "a"]);
    assert_eq!(probe.observed_ids(), ["m", "a"]);
    assert_eq!(
        probe.events(),
        ["backgrounded:m", "result:m", "result:a", "result:z"]
    );
    assert_eq!(probe.chunk_results(), ran.results());
    assert_paired(&ran);
}

#[tokio::test(start_paused = true)]
async fn moved_call_passes_through_the_hooks_on_cancellation() {
    moved_call_passes_through_the_hooks(Abort::Cancel).await;
}

#[tokio::test(start_paused = true)]
async fn moved_call_passes_through_the_hooks_on_timeout() {
    moved_call_passes_through_the_hooks(Abort::Timeout).await;
}

/// A resumed step the run's cancellation aborts after its first call:
/// the next call, decided on resume, keeps what the decision gave and
/// goes through the hooks. The calls after it are answered as not run.
async fn resumed_call_passes_through_the_hooks(decision: ResumeDecision, expected: &str) {
    let token = CancellationToken::new();
    let probe = Arc::new(Probe {
        defer: vec!["d1", "d2"],
        ..Probe::default()
    });
    let model = ScriptedModel::new([calls(&[
        ("d1", "returns"),
        ("d2", "returns"),
        ("q", "returns"),
    ])]);
    let mut chat = Conversation::builder(model)
        .tool_dyn(Arc::new(Returns::default()))
        .tool_concurrency(3)
        .middleware(probe.clone())
        .build()
        .expect("build");
    let first = chat.run("hi").await.expect("suspends");
    assert_eq!(first.finish_reason, FinishReason::Suspended);
    *probe.cancel_on_result.lock().unwrap() = Some(("d1", token.clone()));
    let observed_before = probe.observed_ids().len();

    let outcome = chat
        .resume_with_options(
            [
                (
                    "d1".to_string(),
                    ResumeDecision::answer(ToolResultContent::text(SECRET)),
                ),
                ("d2".to_string(), decision),
            ],
            RunOptions::new().cancellation(token),
        )
        .await
        .expect("aborts are Ok");

    assert_eq!(
        outcome.finish_reason,
        FinishReason::Aborted(AbortReason::Cancelled)
    );
    let results = tool_results(&outcome.new_messages);
    let ids: Vec<&str> = results.iter().map(|(id, _)| id.as_str()).collect();
    assert_eq!(ids, ["d1", "d2", "q"]);
    assert_eq!(text(&results[0].1), REDACTED);
    assert_eq!(text(&results[1].1), expected);
    assert_eq!(text(&results[2].1), REDACTED, "answered in the first run");
    let observed: Vec<String> = probe.observed_ids().split_off(observed_before);
    assert_eq!(observed, ["d1", "d2"]);
}

#[tokio::test(start_paused = true)]
async fn call_answered_on_resume_passes_through_the_hooks_when_the_run_is_cancelled() {
    resumed_call_passes_through_the_hooks(
        ResumeDecision::answer(ToolResultContent::text(SECRET)),
        REDACTED,
    )
    .await;
}

#[tokio::test(start_paused = true)]
async fn call_denied_on_resume_passes_through_the_hooks_when_the_run_is_cancelled() {
    resumed_call_passes_through_the_hooks(ResumeDecision::deny("no"), "Tool denied: no").await;
}

/// No middleware to run, so nothing is withheld or changed.
#[tokio::test(start_paused = true)]
async fn a_batch_without_middlewares_keeps_what_returned() {
    for abort in [Abort::Cancel, Abort::Timeout] {
        let token = CancellationToken::new();
        let ran = run_aborted(
            abort,
            abort.options(&token),
            vec![Arc::new(Returns::default()), abort.stall(&token)],
            vec![],
            &[("a", "returns"), ("z", "stall")],
        )
        .await;
        assert_eq!(text(&ran.content("a")), SECRET, "{abort:?}");
        assert_eq!(ran.closing_took, Duration::ZERO, "{abort:?}");
    }
}

/// `Sanitize` transforms what an aborted batch kept, as it does a
/// result without an abort.
#[tokio::test(start_paused = true)]
async fn sanitize_redacts_the_results_an_aborted_batch_keeps() {
    for abort in [Abort::Cancel, Abort::Timeout] {
        let token = CancellationToken::new();
        let sanitize = Sanitize::new().on_tool_result(|_, result| {
            for block in &mut result.blocks {
                if let ToolResultBlock::Text { text } = block {
                    *text = text.replace(SECRET, REDACTED);
                }
            }
        });
        let ran = run_aborted(
            abort,
            abort.options(&token),
            vec![Arc::new(Returns::default()), abort.stall(&token)],
            vec![Arc::new(sanitize)],
            &[("a", "returns"), ("z", "stall")],
        )
        .await;
        assert_eq!(text(&ran.content("a")), REDACTED, "{abort:?}");
    }
}

/// The deadline the hooks get is 2 seconds from the start of the close,
/// however many hooks hang: the first hook that never ends costs the
/// whole wait, the others never start, and every call whose output the
/// hooks did not process is withheld.
async fn hanging_mut_hook_withholds_what_it_did_not_process(abort: Abort) {
    let (ran, probe) = run_probe(
        abort,
        Probe {
            hang_mut: vec!["a", "b"],
            ..Probe::default()
        },
        &[("a", "returns"), ("b", "returns"), ("z", "stall")],
        vec![],
    )
    .await;
    assert_eq!(ran.closing_took, CLOSE);
    assert_withheld(&ran.content("a"), &abort.reason());
    assert_withheld(&ran.content("b"), &abort.reason());
    assert_aborted_while_running(&ran.content("z"), &abort.reason());
    assert_eq!(
        probe.mut_started(),
        ["a"],
        "one hook hangs, not one per call"
    );
    assert!(probe.observed_ids().is_empty());
    assert_eq!(probe.chunk_results(), ran.results());
    for (_, content) in ran.results() {
        assert!(!format!("{content:?}").contains(SECRET));
    }
    assert!(!format!("{:?}", ran.outcome.new_messages).contains(SECRET));
    assert_eq!(probe.closing.load(Ordering::SeqCst), 1);
    assert_paired(&ran);
}

#[tokio::test(start_paused = true)]
async fn hanging_mut_hook_withholds_what_it_did_not_process_on_cancellation() {
    hanging_mut_hook_withholds_what_it_did_not_process(Abort::Cancel).await;
}

#[tokio::test(start_paused = true)]
async fn hanging_mut_hook_withholds_what_it_did_not_process_on_timeout() {
    hanging_mut_hook_withholds_what_it_did_not_process(Abort::Timeout).await;
}

/// A hang on a later call: the calls before it keep their transformed
/// result.
#[tokio::test(start_paused = true)]
async fn hanging_mut_hook_keeps_the_calls_it_already_processed() {
    let (ran, probe) = run_probe(
        Abort::Timeout,
        Probe {
            hang_mut: vec!["b"],
            ..Probe::default()
        },
        &[
            ("a", "returns"),
            ("b", "returns"),
            ("c", "returns"),
            ("z", "stall"),
        ],
        vec![],
    )
    .await;
    assert_eq!(ran.closing_took, CLOSE);
    assert_eq!(text(&ran.content("a")), REDACTED);
    assert_withheld(&ran.content("b"), &Abort::Timeout.reason());
    assert_withheld(&ran.content("c"), &Abort::Timeout.reason());
    assert_eq!(probe.mut_started(), ["a", "b"]);
    assert_eq!(probe.observed_ids(), ["a"]);
}

/// A hook that returns before the deadline, late, still counts.
#[tokio::test(start_paused = true)]
async fn a_hook_that_returns_before_the_deadline_keeps_its_result() {
    for abort in [Abort::Cancel, Abort::Timeout] {
        let (ran, probe) = run_probe(
            abort,
            Probe {
                mut_delay: Duration::from_millis(500),
                ..Probe::default()
            },
            &[("a", "returns"), ("b", "returns"), ("z", "stall")],
            vec![],
        )
        .await;
        assert_eq!(ran.closing_took, Duration::from_millis(1000), "{abort:?}");
        assert_eq!(text(&ran.content("a")), REDACTED, "{abort:?}");
        assert_eq!(text(&ran.content("b")), REDACTED, "{abort:?}");
        assert_eq!(probe.observed_ids(), ["a", "b"], "{abort:?}");
    }
}

/// The deadline is one for the whole step, not one per call: with five
/// calls whose hooks take 600 ms each, the first three finish by 1.8 s;
/// the fourth is cut off at 2 s and the fifth never starts.
#[tokio::test(start_paused = true)]
async fn the_deadline_is_one_for_the_whole_step() {
    let (ran, probe) = run_probe(
        Abort::Timeout,
        Probe {
            mut_delay: Duration::from_millis(600),
            ..Probe::default()
        },
        &[
            ("r1", "returns"),
            ("r2", "returns"),
            ("r3", "returns"),
            ("r4", "returns"),
            ("r5", "returns"),
            ("z", "stall"),
        ],
        vec![],
    )
    .await;
    assert_eq!(ran.closing_took, CLOSE);
    for id in ["r1", "r2", "r3"] {
        assert_eq!(text(&ran.content(id)), REDACTED, "{id}");
    }
    for id in ["r4", "r5"] {
        assert_withheld(&ran.content(id), &Abort::Timeout.reason());
    }
    assert_eq!(probe.mut_started(), ["r1", "r2", "r3", "r4"]);
    assert_eq!(probe.observed_ids(), ["r1", "r2", "r3"]);
    assert_eq!(probe.chunk_results(), ran.results());
}

/// A `_mut` hook let go of half way leaves no partial edit: the text the
/// engine wrote stays as the last finished hook left it, and it is not
/// replaced by the withheld text, which is only for a tool's output.
async fn hanging_mut_hook_leaves_the_engine_text_as_it_was(abort: Abort) {
    let (ran, probe) = run_probe(
        abort,
        Probe {
            skip: vec!["s"],
            edit_then_hang_mut: vec!["s"],
            ..Probe::default()
        },
        &[("s", "returns"), ("a", "returns"), ("z", "stall")],
        vec![],
    )
    .await;
    assert_eq!(ran.closing_took, CLOSE);
    let skipped = ran.content("s");
    assert!(skipped.is_error);
    assert_eq!(text(&skipped), "Tool skipped: nope");
    assert_withheld(&ran.content("a"), &abort.reason());
    assert_eq!(probe.chunk_results(), ran.results());
}

#[tokio::test(start_paused = true)]
async fn hanging_mut_hook_leaves_the_engine_text_as_it_was_on_cancellation() {
    hanging_mut_hook_leaves_the_engine_text_as_it_was(Abort::Cancel).await;
}

#[tokio::test(start_paused = true)]
async fn hanging_mut_hook_leaves_the_engine_text_as_it_was_on_timeout() {
    hanging_mut_hook_leaves_the_engine_text_as_it_was(Abort::Timeout).await;
}

/// A hanging observer leaves the transformed result as it is; a call
/// after it, whose `_mut` hook the deadline stops from starting, is
/// withheld.
async fn hanging_observer_keeps_the_transformed_result(abort: Abort) {
    let (ran, probe) = run_probe(
        abort,
        Probe {
            hang_observer: vec!["a"],
            ..Probe::default()
        },
        &[("a", "returns"), ("c", "returns"), ("z", "stall")],
        vec![],
    )
    .await;
    assert_eq!(ran.closing_took, CLOSE);
    assert_eq!(text(&ran.content("a")), REDACTED);
    assert_withheld(&ran.content("c"), &abort.reason());
    assert_eq!(probe.mut_started(), ["a"]);
    assert_eq!(probe.observed_ids(), ["a"]);
    assert_eq!(probe.chunk_results(), ran.results());
    assert_paired(&ran);
}

#[tokio::test(start_paused = true)]
async fn hanging_observer_keeps_the_transformed_result_on_cancellation() {
    hanging_observer_keeps_the_transformed_result(Abort::Cancel).await;
}

#[tokio::test(start_paused = true)]
async fn hanging_observer_keeps_the_transformed_result_on_timeout() {
    hanging_observer_keeps_the_transformed_result(Abort::Timeout).await;
}

/// Tools see the run's abort before the first hook of the close runs,
/// so work they left behind stops during the deadline.
#[tokio::test(start_paused = true)]
async fn the_tool_cancellation_is_fired_when_the_first_close_hook_runs() {
    let returns = Arc::new(Returns::default());
    let (_, probe) = run_probe(
        Abort::Timeout,
        Probe {
            watch: Some(returns),
            ..Probe::default()
        },
        &[("a", "returns"), ("z", "stall")],
        vec![],
    )
    .await;
    assert_eq!(*probe.cancelled_when_first_hook_ran.lock().unwrap(), [true]);
}
