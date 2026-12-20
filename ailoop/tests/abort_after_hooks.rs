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
    AbortReason, CallState, CancelPolicy, CancellationToken, ChatMiddleware, ChatRequest,
    ContinueDecision, Conversation, FinishReason, HookAction, Message, ResumeDecision, RunControl,
    RunErrorInfo, RunFinishedInfo, RunId, RunOptions, RunOutcome, RunStartInfo, Sanitize, StepInfo,
    StreamChunk, ToolCallInfo, ToolDecision, ToolDefinition, ToolResultBlock, ToolResultContent,
    TurnEndInfo, UserBlock,
};
use ailoop_core::testing::ScriptedModel;
use ailoop_tools::{ToolContext, ToolDyn};
use async_trait::async_trait;
use futures::StreamExt;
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
    calls: AtomicUsize,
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
        self.calls.fetch_add(1, Ordering::SeqCst);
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
    /// Calls whose `before` hook ends the run with `Terminate`.
    terminate: Vec<&'static str>,
    /// Calls whose `before` hook stops them with `cancel_tool`.
    cancel_in_before: Vec<&'static str>,
    control: Option<RunControl>,
    /// Each `_mut` hook waits this long before it redacts.
    mut_delay: Duration,
    /// Calls whose `_mut` hook never ends.
    hang_mut: Vec<&'static str>,
    /// Calls whose `_mut` hook never ends the first time it runs.
    hang_mut_once: Mutex<Vec<&'static str>>,
    /// Calls whose `_mut` hook appends a note and then never ends.
    edit_then_hang_mut: Vec<&'static str>,
    /// Calls whose observer never ends.
    hang_observer: Vec<&'static str>,
    /// Extra time a call's `_mut` hook waits before it redacts.
    mut_delays: Vec<(&'static str, Duration)>,
    /// How long a call's observer waits before it ends.
    observer_delays: Vec<(&'static str, Duration)>,
    /// The run's token, which the hooks of `cancel_in_mut` and
    /// `cancel_in_observer` cancel as they start.
    token: Option<CancellationToken>,
    cancel_in_mut: Vec<&'static str>,
    cancel_in_observer: Vec<&'static str>,
    /// Calls whose `before` hook cancels the run's token and never ends.
    hang_before_cancelling: Vec<&'static str>,
    /// Calls whose `before` hook never ends.
    hang_before: Vec<&'static str>,
    /// Appended to the text of every result by the `_mut` hook, to tell
    /// what each middleware did.
    suffix: &'static str,
    /// `"mut:<name>:<id>"` and `"observer:<name>:<id>"`, in the order the
    /// hooks started, in a log shared between probes.
    name: &'static str,
    order: Option<Arc<Mutex<Vec<String>>>>,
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
    observer_done: Mutex<Vec<String>>,
    /// The identity each `_mut` hook was given.
    infos: Mutex<Vec<ToolCallInfo>>,
    /// The `step_id` of each `StepStarted` chunk.
    steps: Mutex<Vec<String>>,
}

impl Probe {
    fn mut_started(&self) -> Vec<String> {
        self.mut_started.lock().unwrap().clone()
    }
    fn mut_done(&self) -> Vec<String> {
        self.mut_done.lock().unwrap().clone()
    }
    fn observer_done(&self) -> Vec<String> {
        self.observer_done.lock().unwrap().clone()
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
    fn infos(&self) -> Vec<ToolCallInfo> {
        self.infos.lock().unwrap().clone()
    }
    fn steps(&self) -> Vec<String> {
        self.steps.lock().unwrap().clone()
    }
}

#[async_trait]
impl ChatMiddleware for Probe {
    async fn on_before_tool_call(&self, call: &ToolCallInfo, _: &Value) -> ToolDecision {
        let id = call.call_id.as_str();
        if self.cancel_in_before.contains(&id) {
            self.control.as_ref().unwrap().cancel_tool(id);
        }
        if self.hang_before_cancelling.contains(&id) {
            self.token.as_ref().expect("a token").cancel();
        }
        if self.hang_before.contains(&id) || self.hang_before_cancelling.contains(&id) {
            std::future::pending::<()>().await;
        }
        if self.terminate.contains(&id) {
            ToolDecision::Terminate {
                reason: "stop".into(),
            }
        } else if self.skip.contains(&id) {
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
        self.infos.lock().unwrap().push(call.clone());
        self.mut_started.lock().unwrap().push(id.to_string());
        if let Some(order) = &self.order {
            order
                .lock()
                .unwrap()
                .push(format!("mut:{}:{id}", self.name));
        }
        if let Some(returns) = &self.watch {
            let token = returns.token.lock().unwrap().clone().expect("tool ran");
            self.cancelled_when_first_hook_ran
                .lock()
                .unwrap()
                .push(token.is_cancelled());
        }
        if self.cancel_in_mut.contains(&id) {
            self.token.as_ref().expect("a token").cancel();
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
        let hangs_now = {
            let mut once = self.hang_mut_once.lock().unwrap();
            once.iter()
                .position(|call| *call == id)
                .map(|at| once.remove(at))
        };
        if hangs_now.is_some() {
            std::future::pending::<()>().await;
        }
        let extra = self
            .mut_delays
            .iter()
            .find(|(call, _)| *call == id)
            .map_or(Duration::ZERO, |(_, delay)| *delay);
        if !(self.mut_delay + extra).is_zero() {
            tokio::time::sleep(self.mut_delay + extra).await;
        }
        for block in &mut result.blocks {
            if let ToolResultBlock::Text { text } = block {
                *text = text.replace(SECRET, REDACTED);
                text.push_str(self.suffix);
            }
        }
        self.mut_done.lock().unwrap().push(id.to_string());
    }

    async fn on_after_tool_call(&self, call: &ToolCallInfo, _: &Value, result: &ToolResultContent) {
        self.observed
            .lock()
            .unwrap()
            .push((call.call_id.clone(), result.clone()));
        let id = call.call_id.as_str();
        if let Some(order) = &self.order {
            order
                .lock()
                .unwrap()
                .push(format!("observer:{}:{id}", self.name));
        }
        if self.cancel_in_observer.contains(&id) {
            self.token.as_ref().expect("a token").cancel();
        }
        if self.hang_observer.contains(&id) {
            std::future::pending::<()>().await;
        }
        if let Some((_, delay)) = self.observer_delays.iter().find(|(call, _)| *call == id) {
            tokio::time::sleep(*delay).await;
        }
        self.observer_done
            .lock()
            .unwrap()
            .push(call.call_id.clone());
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
            StreamChunk::StepStarted { step_id, .. } => {
                self.steps.lock().unwrap().push(format!("{step_id:?}"));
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
}

/// Wraps a middleware and counts the closing hooks it receives
/// (`on_run_finished`, `on_run_error` and `on_run_dropped`): a run must
/// give each middleware exactly one.
struct Counted {
    inner: Arc<dyn ChatMiddleware>,
    closings: AtomicUsize,
}

impl Counted {
    fn new(inner: Arc<dyn ChatMiddleware>) -> Arc<Self> {
        Arc::new(Self {
            inner,
            closings: AtomicUsize::new(0),
        })
    }

    fn assert_closed_once(&self, which: usize) {
        assert_eq!(
            self.closings.load(Ordering::SeqCst),
            1,
            "middleware {which} must get exactly one closing hook"
        );
    }
}

#[async_trait]
impl ChatMiddleware for Counted {
    async fn on_run_started(&self, run: &RunStartInfo<'_>) -> HookAction {
        self.inner.on_run_started(run).await
    }
    async fn on_chat_request(&self, step: &StepInfo, req: &mut ChatRequest) {
        self.inner.on_chat_request(step, req).await;
    }
    async fn on_chunk(&self, chunk: &StreamChunk) {
        self.inner.on_chunk(chunk).await;
    }
    async fn on_chunk_mut(&self, chunk: &mut StreamChunk) {
        self.inner.on_chunk_mut(chunk).await;
    }
    async fn on_run_finished(&self, run: &RunFinishedInfo<'_>) {
        self.closings.fetch_add(1, Ordering::SeqCst);
        self.inner.on_run_finished(run).await;
    }
    async fn on_turn_end(&self, turn: &TurnEndInfo<'_>) -> ContinueDecision {
        self.inner.on_turn_end(turn).await
    }
    async fn on_run_error(&self, run: &RunErrorInfo<'_>) {
        self.closings.fetch_add(1, Ordering::SeqCst);
        self.inner.on_run_error(run).await;
    }
    fn on_run_dropped(&self, run_id: &RunId) {
        self.closings.fetch_add(1, Ordering::SeqCst);
        self.inner.on_run_dropped(run_id);
    }
    async fn on_before_tool_call(&self, call: &ToolCallInfo, args: &Value) -> ToolDecision {
        self.inner.on_before_tool_call(call, args).await
    }
    async fn on_before_tool_call_mut(&self, call: &ToolCallInfo, args: &mut Value) {
        self.inner.on_before_tool_call_mut(call, args).await;
    }
    async fn on_after_tool_call(
        &self,
        call: &ToolCallInfo,
        args: &Value,
        result: &ToolResultContent,
    ) {
        self.inner.on_after_tool_call(call, args, result).await;
    }
    async fn on_after_tool_call_mut(
        &self,
        call: &ToolCallInfo,
        args: &Value,
        result: &mut ToolResultContent,
    ) {
        self.inner.on_after_tool_call_mut(call, args, result).await;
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
    let counted: Vec<Arc<Counted>> = middlewares.into_iter().map(Counted::new).collect();
    for middleware in &counted {
        builder = builder.middleware(middleware.clone());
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
    for (which, middleware) in counted.iter().enumerate() {
        middleware.assert_closed_once(which);
    }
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
    let (ran, mut probes) = run_probes(abort, vec![probe], call_list, extra).await;
    (ran, probes.remove(0))
}

/// [`run_probe`] with one or more middlewares, in order. Each gets the
/// run's token as its own.
async fn run_probes(
    abort: Abort,
    probes: Vec<Probe>,
    call_list: &[(&str, &str)],
    extra: Vec<Arc<dyn ToolDyn>>,
) -> (Ran, Vec<Arc<Probe>>) {
    let token = CancellationToken::new();
    let probes: Vec<Arc<Probe>> = probes
        .into_iter()
        .map(|mut probe| {
            probe.token = Some(token.clone());
            Arc::new(probe)
        })
        .collect();
    let returns: Arc<dyn ToolDyn> = match &probes[0].watch {
        Some(watched) => watched.clone(),
        None => Arc::new(Returns::default()),
    };
    let mut tools: Vec<Arc<dyn ToolDyn>> = vec![returns, abort.stall(&token)];
    tools.extend(extra);
    let middlewares: Vec<Arc<dyn ChatMiddleware>> = probes
        .iter()
        .map(|probe| probe.clone() as Arc<dyn ChatMiddleware>)
        .collect();
    let ran = run_aborted(abort, abort.options(&token), tools, middlewares, call_list).await;
    (ran, probes)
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
async fn resumed_call_passes_through_the_hooks(
    decision: ResumeDecision,
    expected: &str,
    hang: bool,
) {
    let token = CancellationToken::new();
    let probe = Arc::new(Probe {
        defer: vec!["d1", "d2"],
        hang_mut: if hang { vec!["d2"] } else { vec![] },
        ..Probe::default()
    });
    let model = ScriptedModel::new([calls(&[
        ("d1", "returns"),
        ("d2", "returns"),
        ("q", "returns"),
    ])]);
    let counted = Counted::new(probe.clone());
    let mut chat = Conversation::builder(model)
        .tool_dyn(Arc::new(Returns::default()))
        .tool_concurrency(3)
        .middleware(counted.clone())
        .build()
        .expect("build");
    let first = chat.run("hi").await.expect("suspends");
    assert_eq!(first.finish_reason, FinishReason::Suspended);
    assert_eq!(counted.closings.load(Ordering::SeqCst), 1);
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
    assert_eq!(observed, if hang { vec!["d1"] } else { vec!["d1", "d2"] });
    assert_eq!(
        counted.closings.load(Ordering::SeqCst),
        2,
        "one closing hook for each of the two runs"
    );
}

#[tokio::test(start_paused = true)]
async fn call_answered_on_resume_passes_through_the_hooks_when_the_run_is_cancelled() {
    resumed_call_passes_through_the_hooks(
        ResumeDecision::answer(ToolResultContent::text(SECRET)),
        REDACTED,
        false,
    )
    .await;
}

#[tokio::test(start_paused = true)]
async fn call_denied_on_resume_passes_through_the_hooks_when_the_run_is_cancelled() {
    resumed_call_passes_through_the_hooks(ResumeDecision::deny("no"), "Tool denied: no", false)
        .await;
}

/// The same, with the `_mut` hook of the call hanging: what the decision
/// answered goes out as the fixed text, but a denial the engine wrote
/// stays.
#[tokio::test(start_paused = true)]
async fn answer_on_resume_is_withheld_when_its_hook_hangs() {
    resumed_call_passes_through_the_hooks(
        ResumeDecision::answer(ToolResultContent::text(SECRET)),
        &withheld(&AbortReason::Cancelled.to_string()),
        true,
    )
    .await;
}

#[tokio::test(start_paused = true)]
async fn denial_on_resume_stays_when_its_hook_hangs() {
    resumed_call_passes_through_the_hooks(ResumeDecision::deny("no"), "Tool denied: no", true)
        .await;
}

/// No middlewares of the user's to run (the builder's own does not touch
/// results), so nothing is withheld or changed.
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

impl Probe {
    /// A probe whose `_mut` hook for `id` is where `abort` lands: it ends
    /// `after` the abort, or never when `after` is `None`.
    fn aborted_in_mut(abort: Abort, id: &'static str, after: Option<Duration>) -> Probe {
        let mut probe = Probe::default();
        if matches!(abort, Abort::Cancel) {
            probe.cancel_in_mut.push(id);
        }
        match after {
            Some(after) => probe.mut_delays.push((id, abort.at() + after)),
            None => probe.hang_mut.push(id),
        }
        probe
    }

    /// The same for the observer of `id`.
    fn aborted_in_observer(abort: Abort, id: &'static str, after: Option<Duration>) -> Probe {
        let mut probe = Probe::default();
        if matches!(abort, Abort::Cancel) {
            probe.cancel_in_observer.push(id);
        }
        match after {
            Some(after) => probe.observer_delays.push((id, abort.at() + after)),
            None => probe.hang_observer.push(id),
        }
        probe
    }

    fn with_token(mut self, token: &CancellationToken) -> Arc<Probe> {
        self.token = Some(token.clone());
        Arc::new(self)
    }
}

const HALF_SECOND: Duration = Duration::from_millis(500);

/// The abort lands in a `_mut` hook that ends 500 ms into the close: that
/// hook goes on from where it was (started once, ended once), the call
/// comes out transformed, and the other hooks of the call and the calls
/// after it run once, in order.
async fn abort_inside_a_mut_hook_that_ends(abort: Abort) {
    let (ran, probe) = run_probe(
        abort,
        Probe::aborted_in_mut(abort, "a", Some(HALF_SECOND)),
        &[("a", "returns"), ("b", "returns"), ("c", "returns")],
        vec![],
    )
    .await;
    assert_eq!(ran.closing_took, HALF_SECOND);
    assert_eq!(ran.ids(), ["a", "b", "c"]);
    for id in ["a", "b", "c"] {
        assert_eq!(text(&ran.content(id)), REDACTED, "{id}");
    }
    assert_eq!(probe.mut_started(), ["a", "b", "c"]);
    assert_eq!(probe.mut_done(), ["a", "b", "c"]);
    assert_eq!(probe.observed_ids(), ["a", "b", "c"]);
    assert_eq!(
        probe
            .observed
            .lock()
            .unwrap()
            .iter()
            .map(|(_, content)| text(content).to_string())
            .collect::<Vec<_>>(),
        [REDACTED, REDACTED, REDACTED],
        "observers see the transformed content"
    );
    assert_eq!(probe.chunk_results(), ran.results());
    assert_paired(&ran);
}

#[tokio::test(start_paused = true)]
async fn abort_inside_a_mut_hook_that_ends_on_cancellation() {
    abort_inside_a_mut_hook_that_ends(Abort::Cancel).await;
}

#[tokio::test(start_paused = true)]
async fn abort_inside_a_mut_hook_that_ends_on_timeout() {
    abort_inside_a_mut_hook_that_ends(Abort::Timeout).await;
}

/// The same inside an observer: the call keeps what the `_mut` hooks made
/// of it and the observer ends.
async fn abort_inside_an_observer_that_ends(abort: Abort) {
    let (ran, probe) = run_probe(
        abort,
        Probe::aborted_in_observer(abort, "a", Some(HALF_SECOND)),
        &[("a", "returns"), ("b", "returns")],
        vec![],
    )
    .await;
    assert_eq!(ran.closing_took, HALF_SECOND);
    assert_eq!(text(&ran.content("a")), REDACTED);
    assert_eq!(text(&ran.content("b")), REDACTED);
    assert_eq!(probe.mut_started(), ["a", "b"]);
    assert_eq!(probe.observed_ids(), ["a", "b"]);
    assert_eq!(probe.observer_done(), ["a", "b"]);
    assert_eq!(probe.chunk_results(), ran.results());
    assert_paired(&ran);
}

#[tokio::test(start_paused = true)]
async fn abort_inside_an_observer_that_ends_on_cancellation() {
    abort_inside_an_observer_that_ends(Abort::Cancel).await;
}

#[tokio::test(start_paused = true)]
async fn abort_inside_an_observer_that_ends_on_timeout() {
    abort_inside_an_observer_that_ends(Abort::Timeout).await;
}

/// The abort lands in an observer that never ends: the deadline cuts it
/// off 2 s after the abort, the call keeps its transformed content, and
/// the calls after it, whose hooks the deadline stops from starting, are
/// withheld.
async fn abort_inside_an_observer_that_never_ends(abort: Abort) {
    let (ran, probe) = run_probe(
        abort,
        Probe::aborted_in_observer(abort, "a", None),
        &[("a", "returns"), ("b", "returns")],
        vec![],
    )
    .await;
    assert_eq!(ran.closing_took, CLOSE);
    assert_eq!(text(&ran.content("a")), REDACTED);
    assert_withheld(&ran.content("b"), &abort.reason());
    assert_eq!(probe.mut_started(), ["a"]);
    assert_eq!(probe.observed_ids(), ["a"]);
    assert_eq!(probe.chunk_results(), ran.results());
    assert_paired(&ran);
}

#[tokio::test(start_paused = true)]
async fn abort_inside_an_observer_that_never_ends_on_cancellation() {
    abort_inside_an_observer_that_never_ends(Abort::Cancel).await;
}

#[tokio::test(start_paused = true)]
async fn abort_inside_an_observer_that_never_ends_on_timeout() {
    abort_inside_an_observer_that_never_ends(Abort::Timeout).await;
}

/// The abort lands in a `_mut` hook that never ends: the run closes 2 s
/// after the abort, that call and the ones after it carry the fixed text,
/// and the raw output is in no message and no chunk.
async fn abort_inside_a_mut_hook_that_never_ends(abort: Abort) {
    let (ran, probe) = run_probe(
        abort,
        Probe::aborted_in_mut(abort, "a", None),
        &[("a", "returns"), ("b", "returns"), ("c", "returns")],
        vec![],
    )
    .await;
    assert_eq!(ran.closing_took, CLOSE);
    for id in ["a", "b", "c"] {
        assert_withheld(&ran.content(id), &abort.reason());
    }
    assert_eq!(
        probe.mut_started(),
        ["a"],
        "one hook hangs, not one per call"
    );
    assert!(probe.observed_ids().is_empty());
    assert_eq!(probe.chunk_results(), ran.results());
    assert!(!format!("{:?}", ran.outcome.new_messages).contains(SECRET));
    assert!(!format!("{:?}", ran.chat.messages()).contains(SECRET));
    assert!(!format!("{:?}", probe.results()).contains(SECRET));
    assert_paired(&ran);
}

#[tokio::test(start_paused = true)]
async fn abort_inside_a_mut_hook_that_never_ends_on_cancellation() {
    abort_inside_a_mut_hook_that_never_ends(Abort::Cancel).await;
}

#[tokio::test(start_paused = true)]
async fn abort_inside_a_mut_hook_that_never_ends_on_timeout() {
    abort_inside_a_mut_hook_that_never_ends(Abort::Timeout).await;
}

/// With two middlewares the abort lands in the `_mut` hook of the first:
/// when it ends, the second one still runs on that call and on the next.
async fn abort_inside_the_first_of_two_middlewares(abort: Abort) {
    let (ran, probes) = run_probes(
        abort,
        vec![
            Probe::aborted_in_mut(abort, "a", Some(HALF_SECOND)),
            Probe::default(),
        ],
        &[("a", "returns"), ("b", "returns")],
        vec![],
    )
    .await;
    assert_eq!(ran.closing_took, HALF_SECOND);
    assert_eq!(text(&ran.content("a")), REDACTED);
    assert_eq!(text(&ran.content("b")), REDACTED);
    for probe in &probes {
        assert_eq!(probe.mut_started(), ["a", "b"]);
        assert_eq!(probe.mut_done(), ["a", "b"]);
        assert_eq!(probe.observed_ids(), ["a", "b"]);
        assert_eq!(probe.chunk_results(), ran.results());
    }
    assert_paired(&ran);
}

#[tokio::test(start_paused = true)]
async fn abort_inside_the_first_of_two_middlewares_on_cancellation() {
    abort_inside_the_first_of_two_middlewares(Abort::Cancel).await;
}

#[tokio::test(start_paused = true)]
async fn abort_inside_the_first_of_two_middlewares_on_timeout() {
    abort_inside_the_first_of_two_middlewares(Abort::Timeout).await;
}

/// The first middleware's `_mut` hook never ends, so the second never
/// runs on that call: everything is withheld, and each middleware still
/// gets its one closing hook.
async fn abort_inside_a_hanging_first_middleware(abort: Abort) {
    let (ran, probes) = run_probes(
        abort,
        vec![Probe::aborted_in_mut(abort, "a", None), Probe::default()],
        &[("a", "returns"), ("b", "returns")],
        vec![],
    )
    .await;
    assert_eq!(ran.closing_took, CLOSE);
    assert_withheld(&ran.content("a"), &abort.reason());
    assert_withheld(&ran.content("b"), &abort.reason());
    assert_eq!(probes[0].mut_started(), ["a"]);
    assert!(probes[1].mut_started().is_empty());
    assert!(probes[1].observed_ids().is_empty());
    assert_eq!(probes[1].chunk_results(), ran.results());
    assert_paired(&ran);
}

#[tokio::test(start_paused = true)]
async fn abort_inside_a_hanging_first_middleware_on_cancellation() {
    abort_inside_a_hanging_first_middleware(Abort::Cancel).await;
}

#[tokio::test(start_paused = true)]
async fn abort_inside_a_hanging_first_middleware_on_timeout() {
    abort_inside_a_hanging_first_middleware(Abort::Timeout).await;
}

/// The deadline is shared between the interrupted hook and the hooks of
/// the calls after it: `a` ends 1.5 s into the close, `b` needs 1 s and is
/// cut off at 2 s, and `c` never starts.
async fn the_deadline_is_shared_with_the_interrupted_hook(abort: Abort) {
    let mut probe = Probe::aborted_in_mut(abort, "a", Some(Duration::from_millis(1500)));
    probe.mut_delays.push(("b", Duration::from_secs(1)));
    let (ran, probe) = run_probe(
        abort,
        probe,
        &[("a", "returns"), ("b", "returns"), ("c", "returns")],
        vec![],
    )
    .await;
    assert_eq!(ran.closing_took, CLOSE);
    assert_eq!(text(&ran.content("a")), REDACTED);
    assert_withheld(&ran.content("b"), &abort.reason());
    assert_withheld(&ran.content("c"), &abort.reason());
    assert_eq!(probe.mut_started(), ["a", "b"]);
    assert_eq!(probe.mut_done(), ["a"]);
    assert_eq!(probe.observed_ids(), ["a"]);
    assert_eq!(probe.chunk_results(), ran.results());
    assert_paired(&ran);
}

#[tokio::test(start_paused = true)]
async fn the_deadline_is_shared_with_the_interrupted_hook_on_cancellation() {
    the_deadline_is_shared_with_the_interrupted_hook(Abort::Cancel).await;
}

#[tokio::test(start_paused = true)]
async fn the_deadline_is_shared_with_the_interrupted_hook_on_timeout() {
    the_deadline_is_shared_with_the_interrupted_hook(Abort::Timeout).await;
}

/// The abort lands in the hook of a call moved to the background: it keeps
/// its provisional result and its `tool_backgrounded` chunk, which comes
/// first. Whether its hook ends or hangs, it is not withheld (the text is
/// the engine's); the call after it is, if the hook hangs.
async fn abort_inside_the_hook_of_a_moved_call(abort: Abort, ends: bool) {
    let control = RunControl::new();
    let token = CancellationToken::new();
    let moves = Arc::new(Moves::default());
    let after = ends.then_some(HALF_SECOND);
    let probe = Probe::aborted_in_mut(abort, "m", after).with_token(&token);
    let driver = {
        let (control, moves) = (control.clone(), moves.clone());
        tokio::spawn(async move {
            moves.started.notified().await;
            assert!(control.background_tool("m"));
        })
    };
    let ran = run_aborted(
        abort,
        abort.options(&token).control(control),
        vec![moves, Arc::new(Returns::default())],
        vec![probe.clone()],
        &[("m", "moves"), ("a", "returns")],
    )
    .await;
    driver.await.unwrap();
    assert!(
        text(&ran.content("m")).starts_with("Moved to the background while running (call id m)")
    );
    if ends {
        assert_eq!(ran.closing_took, HALF_SECOND);
        assert_eq!(text(&ran.content("a")), REDACTED);
        assert_eq!(probe.mut_done(), ["m", "a"]);
    } else {
        assert_eq!(ran.closing_took, CLOSE);
        assert_withheld(&ran.content("a"), &abort.reason());
        assert_eq!(probe.mut_started(), ["m"]);
    }
    assert_eq!(
        probe.events(),
        ["backgrounded:m", "result:m", "result:a"],
        "the call keeps its tool_backgrounded chunk, first"
    );
    assert_eq!(probe.chunk_results(), ran.results());
    assert_paired(&ran);
}

#[tokio::test(start_paused = true)]
async fn abort_inside_the_hook_of_a_moved_call_on_cancellation() {
    abort_inside_the_hook_of_a_moved_call(Abort::Cancel, true).await;
    abort_inside_the_hook_of_a_moved_call(Abort::Cancel, false).await;
}

#[tokio::test(start_paused = true)]
async fn abort_inside_the_hook_of_a_moved_call_on_timeout() {
    abort_inside_the_hook_of_a_moved_call(Abort::Timeout, true).await;
    abort_inside_the_hook_of_a_moved_call(Abort::Timeout, false).await;
}

/// The abort lands in the hook of the first of two calls `cancel_tool`
/// stopped while their tool ran. Both chunks keep their `cancelled` mark;
/// the call let go of keeps the engine's text and the `Await` one, which
/// returned `"secret"`, is redacted, or withheld if the hook hangs.
async fn abort_inside_the_hook_of_a_call_stopped_by_cancel_tool(abort: Abort, ends: bool) {
    let control = RunControl::new();
    let token = CancellationToken::new();
    let after = ends.then_some(HALF_SECOND);
    let probe = Probe::aborted_in_mut(abort, "p", after).with_token(&token);
    let ran = run_aborted(
        abort,
        abort.options(&token).control(control.clone()),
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
        ],
        vec![probe.clone()],
        &[("p", "stops"), ("q", "stops_await")],
    )
    .await;
    let stopped = ran.content("p");
    assert!(stopped.is_error);
    assert_eq!(
        text(&stopped),
        "Tool cancelled by the caller while running; it may have partly completed"
    );
    if ends {
        assert_eq!(ran.closing_took, HALF_SECOND);
        assert_eq!(text(&ran.content("q")), REDACTED);
        assert_eq!(probe.mut_done(), ["p", "q"]);
    } else {
        assert_eq!(ran.closing_took, CLOSE);
        assert_withheld(&ran.content("q"), &abort.reason());
        assert_eq!(probe.mut_started(), ["p"]);
    }
    assert_eq!(probe.marked(), ["p", "q"]);
    assert_eq!(probe.chunk_results(), ran.results());
    assert_paired(&ran);
}

#[tokio::test(start_paused = true)]
async fn abort_inside_the_hook_of_a_call_stopped_by_cancel_tool_on_cancellation() {
    abort_inside_the_hook_of_a_call_stopped_by_cancel_tool(Abort::Cancel, true).await;
    abort_inside_the_hook_of_a_call_stopped_by_cancel_tool(Abort::Cancel, false).await;
}

#[tokio::test(start_paused = true)]
async fn abort_inside_the_hook_of_a_call_stopped_by_cancel_tool_on_timeout() {
    abort_inside_the_hook_of_a_call_stopped_by_cancel_tool(Abort::Timeout, true).await;
    abort_inside_the_hook_of_a_call_stopped_by_cancel_tool(Abort::Timeout, false).await;
}

/// The reason is the first one seen: cancellation inside a hook, and the
/// run's timeout elapsing during the 2 s that follow, changes neither the
/// finish reason nor the text of what is withheld.
#[tokio::test(start_paused = true)]
async fn a_timeout_during_the_close_does_not_change_a_cancellation() {
    let token = CancellationToken::new();
    let probe = Probe::aborted_in_mut(Abort::Cancel, "a", None).with_token(&token);
    let ran = run_aborted(
        Abort::Cancel,
        RunOptions::new()
            .cancellation(token.clone())
            .timeout(Duration::from_secs(1)),
        vec![Arc::new(Returns::default())],
        vec![probe.clone()],
        &[("a", "returns"), ("b", "returns")],
    )
    .await;
    assert_eq!(ran.closing_took, CLOSE);
    assert_withheld(&ran.content("a"), &Abort::Cancel.reason());
    assert_withheld(&ran.content("b"), &Abort::Cancel.reason());
}

/// And the other way: the timeout aborts, the caller cancels during the
/// close, and the reason stays the timeout.
#[tokio::test(start_paused = true)]
async fn a_cancellation_during_the_close_does_not_change_a_timeout() {
    let token = CancellationToken::new();
    let probe = Probe::aborted_in_mut(Abort::Timeout, "a", None).with_token(&token);
    let late = {
        let token = token.clone();
        tokio::spawn(async move {
            tokio::time::sleep(TIMEOUT + Duration::from_secs(1)).await;
            token.cancel();
        })
    };
    let ran = run_aborted(
        Abort::Timeout,
        RunOptions::new()
            .timeout(TIMEOUT)
            .cancellation(token.clone()),
        vec![Arc::new(Returns::default())],
        vec![probe.clone()],
        &[("a", "returns"), ("b", "returns")],
    )
    .await;
    late.await.unwrap();
    assert_eq!(ran.closing_took, CLOSE);
    assert_withheld(&ran.content("a"), &Abort::Timeout.reason());
    assert_withheld(&ran.content("b"), &Abort::Timeout.reason());
}

/// Two middlewares, the abort during a tool (not inside a hook): each call
/// goes through every `_mut` hook and then every observer before the next
/// call starts.
async fn two_middlewares_run_all_the_mut_hooks_then_all_the_observers(abort: Abort) {
    let order = Arc::new(Mutex::new(Vec::new()));
    let first = Probe {
        name: "one",
        order: Some(order.clone()),
        ..Probe::default()
    };
    let second = Probe {
        name: "two",
        order: Some(order.clone()),
        ..Probe::default()
    };
    let (ran, _) = run_probes(
        abort,
        vec![first, second],
        &[("a", "returns"), ("b", "returns"), ("z", "stall")],
        vec![],
    )
    .await;
    assert_eq!(
        *order.lock().unwrap(),
        [
            "mut:one:a",
            "mut:two:a",
            "observer:one:a",
            "observer:two:a",
            "mut:one:b",
            "mut:two:b",
            "observer:one:b",
            "observer:two:b",
        ]
    );
    assert_eq!(text(&ran.content("a")), REDACTED);
    assert_paired(&ran);
}

#[tokio::test(start_paused = true)]
async fn two_middlewares_run_all_the_mut_hooks_then_all_the_observers_on_cancellation() {
    two_middlewares_run_all_the_mut_hooks_then_all_the_observers(Abort::Cancel).await;
}

#[tokio::test(start_paused = true)]
async fn two_middlewares_run_all_the_mut_hooks_then_all_the_observers_on_timeout() {
    two_middlewares_run_all_the_mut_hooks_then_all_the_observers(Abort::Timeout).await;
}

/// Two middlewares, the abort during a tool, and the `_mut` hook of the
/// second hangs. The output of a tool is withheld; the engine's text of a
/// skipped call keeps what the first middleware made of it.
async fn a_hanging_second_middleware_withholds_the_tool_output(
    abort: Abort,
    hang_on: &'static str,
) {
    let first = Probe {
        skip: vec!["s"],
        suffix: " [one]",
        ..Probe::default()
    };
    let second = Probe {
        hang_mut: vec![hang_on],
        ..Probe::default()
    };
    let (ran, probes) = run_probes(
        abort,
        vec![first, second],
        &[("s", "returns"), ("a", "returns"), ("z", "stall")],
        vec![],
    )
    .await;
    assert_eq!(ran.closing_took, CLOSE);
    assert_eq!(text(&ran.content("s")), "Tool skipped: nope [one]");
    assert_withheld(&ran.content("a"), &abort.reason());
    assert_aborted_while_running(&ran.content("z"), &abort.reason());
    assert_eq!(
        probes[0].mut_started(),
        if hang_on == "s" {
            vec!["s"]
        } else {
            vec!["s", "a"]
        }
    );
    assert_eq!(
        probes[1].mut_started(),
        if hang_on == "s" {
            vec!["s"]
        } else {
            vec!["s", "a"]
        }
    );
    assert!(!format!("{:?}", ran.outcome.new_messages).contains(SECRET));
    assert_eq!(probes[1].chunk_results(), ran.results());
    assert_paired(&ran);
}

#[tokio::test(start_paused = true)]
async fn a_hanging_second_middleware_withholds_the_tool_output_on_cancellation() {
    a_hanging_second_middleware_withholds_the_tool_output(Abort::Cancel, "a").await;
}

#[tokio::test(start_paused = true)]
async fn a_hanging_second_middleware_withholds_the_tool_output_on_timeout() {
    a_hanging_second_middleware_withholds_the_tool_output(Abort::Timeout, "a").await;
}

/// The hang is on the skipped call itself: its engine text stays as the
/// first middleware left it, and the call after it never gets a hook.
#[tokio::test(start_paused = true)]
async fn a_hanging_second_middleware_keeps_what_the_first_did_to_a_skipped_call() {
    a_hanging_second_middleware_withholds_the_tool_output(Abort::Cancel, "s").await;
    a_hanging_second_middleware_withholds_the_tool_output(Abort::Timeout, "s").await;
}

/// The run's cancellation waited for an `Await` call whose `_mut` hook
/// hangs: the fixed text, and its chunk keeps the `cancelled` mark.
#[tokio::test(start_paused = true)]
async fn an_await_call_whose_hook_hangs_is_withheld_and_marked_cancelled() {
    let token = CancellationToken::new();
    let probe = Probe {
        hang_mut: vec!["w"],
        ..Probe::default()
    }
    .with_token(&token);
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
    assert_eq!(ran.closing_took, CLOSE);
    assert_eq!(text(&ran.content("b")), REDACTED);
    assert_withheld(&ran.content("w"), &Abort::Cancel.reason());
    assert_eq!(probe.marked(), ["w"]);
    assert_eq!(probe.chunk_results(), ran.results());
    assert!(!format!("{:?}", ran.outcome.new_messages).contains(SECRET));
    assert_paired(&ran);
}

/// The abort lands in the `before` hook of a later call of the batch, with
/// a skipped call before it: the skipped one goes through its hooks once,
/// and the others are answered as not run, with no hook.
async fn abort_in_the_before_hook_of_a_later_call(abort: Abort) {
    let mut probe = Probe {
        skip: vec!["s"],
        ..Probe::default()
    };
    match abort {
        Abort::Cancel => probe.hang_before_cancelling.push("c"),
        Abort::Timeout => probe.hang_before.push("c"),
    }
    let (ran, probe) = run_probe(
        abort,
        probe,
        &[("s", "returns"), ("c", "returns"), ("d", "returns")],
        vec![],
    )
    .await;
    assert_eq!(ran.closing_took, Duration::ZERO);
    assert_eq!(text(&ran.content("s")), "Tool skipped: nope");
    for id in ["c", "d"] {
        let content = ran.content(id);
        assert!(content.is_error);
        assert_eq!(
            text(&content),
            format!("Tool not run: the run was aborted ({})", abort.reason())
        );
    }
    assert_eq!(probe.mut_started(), ["s"]);
    assert_eq!(probe.observed_ids(), ["s"]);
    assert_eq!(probe.chunk_results(), ran.results());
    assert_paired(&ran);
}

#[tokio::test(start_paused = true)]
async fn abort_in_the_before_hook_of_a_later_call_on_cancellation() {
    abort_in_the_before_hook_of_a_later_call(Abort::Cancel).await;
}

#[tokio::test(start_paused = true)]
async fn abort_in_the_before_hook_of_a_later_call_on_timeout() {
    abort_in_the_before_hook_of_a_later_call(Abort::Timeout).await;
}

fn text_turn(text: &str) -> Vec<StreamChunk> {
    vec![
        StreamChunk::TextDelta { delta: text.into() },
        StreamChunk::TurnFinished {
            reason: FinishReason::EndTurn,
            usage: ailoop::Usage::default(),
            service_tier: None,
            model: None,
        },
    ]
}

const INTERRUPTED: &str = "Tool interrupted while running: the resumed run ended before it \
                           finished; it may have partly completed";

impl Abort {
    fn finish(self) -> FinishReason {
        FinishReason::Aborted(match self {
            Abort::Cancel => AbortReason::Cancelled,
            Abort::Timeout => AbortReason::Timeout(TIMEOUT),
        })
    }
}

/// Not concurrency safe, so a call to it is a batch of its own.
struct Plain;

#[async_trait]
impl ToolDyn for Plain {
    fn name(&self) -> &str {
        "plain"
    }
    fn tool_definition(&self) -> ToolDefinition {
        definition("plain")
    }
    async fn call(&self, _: Value, _: &ToolContext) -> ToolResultContent {
        ToolResultContent::text("plain")
    }
}

/// `Stall` that counts the times it started.
struct Hangs {
    cancel: Option<CancellationToken>,
    calls: AtomicUsize,
}

#[async_trait]
impl ToolDyn for Hangs {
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
        self.calls.fetch_add(1, Ordering::SeqCst);
        if let Some(token) = &self.cancel {
            token.cancel();
        }
        std::future::pending().await
    }
}

/// Keeps the messages of every request the model got.
#[derive(Default)]
struct Requests {
    seen: Mutex<Vec<Vec<Message>>>,
}

#[async_trait]
impl ChatMiddleware for Requests {
    async fn on_chat_request(&self, _: &StepInfo, req: &mut ChatRequest) {
        self.seen.lock().unwrap().push(req.messages.clone());
    }
}

/// On a resumed run, ends or stalls `on_run_started`.
struct AtStart {
    /// Ends the run with `Terminate`.
    terminate: bool,
    /// Cancelled before the hook never ends.
    cancel: Option<CancellationToken>,
}

#[async_trait]
impl ChatMiddleware for AtStart {
    async fn on_run_started(&self, run: &RunStartInfo<'_>) -> HookAction {
        if run.config.resumed_from.is_none() {
            return HookAction::Continue;
        }
        if self.terminate {
            return HookAction::Terminate {
                reason: "stop".into(),
            };
        }
        if let Some(token) = &self.cancel {
            token.cancel();
        }
        std::future::pending().await
    }
}

/// Sleeps `by` when the `ToolResult` chunk of `call` arrives, a hook the
/// run does not race against its abort.
struct SleepAfter {
    call: &'static str,
    by: Duration,
}

#[async_trait]
impl ChatMiddleware for SleepAfter {
    async fn on_chunk(&self, chunk: &StreamChunk) {
        if matches!(chunk, StreamChunk::ToolResult { call_id, .. } if call_id == self.call) {
            tokio::time::sleep(self.by).await;
        }
    }
}

fn resumable(
    tools: Vec<Arc<dyn ToolDyn>>,
    middlewares: Vec<Arc<dyn ChatMiddleware>>,
    turns: Vec<Vec<StreamChunk>>,
    concurrency: usize,
) -> (Conversation<ScriptedModel>, Vec<Arc<Counted>>) {
    let mut builder =
        Conversation::builder(ScriptedModel::new(turns)).tool_concurrency(concurrency);
    for tool in tools {
        builder = builder.tool_dyn(tool);
    }
    let counted: Vec<Arc<Counted>> = middlewares.into_iter().map(Counted::new).collect();
    for middleware in &counted {
        builder = builder.middleware(middleware.clone());
    }
    (builder.build().expect("build"), counted)
}

/// Runs the first turn of `chat`, which must suspend, and returns the id
/// of the suspended step.
async fn suspend(chat: &mut Conversation<ScriptedModel>) -> String {
    let first = chat.run("hi").await.expect("suspends");
    assert_eq!(first.finish_reason, FinishReason::Suspended);
    format!("{:?}", chat.suspension().expect("suspended").step_id)
}

fn decided(list: Vec<(&str, ResumeDecision)>) -> Vec<(String, ResumeDecision)> {
    list.into_iter()
        .map(|(id, decision)| (id.to_string(), decision))
        .collect()
}

struct Resumed {
    outcome: RunOutcome,
    /// How long the resumed run took after the abort started.
    closing_took: Duration,
    /// The id of the step the suspension holds.
    suspended_step: String,
}

impl Resumed {
    fn results(&self) -> Vec<(String, ToolResultContent)> {
        tool_results(&self.outcome.new_messages)
    }

    fn content(&self, id: &str) -> ToolResultContent {
        self.results()
            .into_iter()
            .find(|(call, _)| call == id)
            .unwrap_or_else(|| panic!("no result for {id}"))
            .1
    }

    fn abort_reason(&self) -> String {
        match &self.outcome.finish_reason {
            FinishReason::Aborted(reason) => reason.to_string(),
            other => panic!("the run was not aborted: {other:?}"),
        }
    }
}

/// Suspends a step with every call of `call_list` deferred, and resumes
/// it with `decisions` and `options`, which abort the run `abort_at`
/// after it starts.
async fn resume_aborted(
    tools: Vec<Arc<dyn ToolDyn>>,
    middlewares: Vec<Arc<dyn ChatMiddleware>>,
    call_list: &[(&str, &str)],
    decisions: Vec<(&str, ResumeDecision)>,
    options: RunOptions,
    abort_at: Duration,
) -> Resumed {
    let (mut chat, counted) =
        resumable(tools, middlewares, vec![calls(call_list)], call_list.len());
    let suspended_step = suspend(&mut chat).await;
    let start = Instant::now();
    let outcome = chat
        .resume_with_options(decided(decisions), options)
        .await
        .expect("aborts are Ok");
    let closing_took = start.elapsed() - abort_at;
    assert!(matches!(outcome.finish_reason, FinishReason::Aborted(_)));
    assert!(chat.suspension().is_none());
    for (which, middleware) in counted.iter().enumerate() {
        assert_eq!(
            middleware.closings.load(Ordering::SeqCst),
            2,
            "middleware {which} must get one closing hook for each of the two runs"
        );
    }
    Resumed {
        outcome,
        closing_took,
        suspended_step,
    }
}

fn not_run(reason: &str) -> String {
    format!("Tool not run: the run was aborted ({reason})")
}

fn assert_no_secret(resumed: &Resumed, probe: &Probe) {
    assert!(!format!("{:?}", resumed.outcome.new_messages).contains(SECRET));
    assert!(!format!("{:?}", probe.results()).contains(SECRET));
}

/// `Terminate` in the `before` hook of a call ends the batch: the call
/// skipped before it goes through its hooks once, and the call that
/// ended the run and the ones after it are answered as not run.
#[tokio::test(start_paused = true)]
async fn terminate_passes_the_calls_skipped_before_it_through_the_hooks() {
    let probe = Arc::new(Probe {
        skip: vec!["s"],
        terminate: vec!["t"],
        suffix: "!",
        ..Probe::default()
    });
    let (mut chat, counted) = resumable(
        vec![Arc::new(Returns::default())],
        vec![probe.clone()],
        vec![calls(&[
            ("s", "returns"),
            ("t", "returns"),
            ("u", "returns"),
        ])],
        3,
    );
    let outcome = chat.run("hi").await.expect("aborts are Ok");
    let FinishReason::Aborted(reason) = &outcome.finish_reason else {
        panic!("the run was not aborted: {:?}", outcome.finish_reason);
    };
    assert!(matches!(reason, AbortReason::ToolTerminated { .. }));
    let results = tool_results(&outcome.new_messages);
    let ids: Vec<&str> = results.iter().map(|(id, _)| id.as_str()).collect();
    assert_eq!(ids, ["s", "t", "u"]);
    assert_eq!(text(&results[0].1), "Tool skipped: nope!");
    assert_eq!(text(&results[1].1), not_run(&reason.to_string()));
    assert_eq!(text(&results[2].1), not_run(&reason.to_string()));
    assert_eq!(probe.mut_started(), ["s"]);
    assert_eq!(probe.observed_ids(), ["s"]);
    assert_eq!(probe.chunk_results(), results);
    counted[0].assert_closed_once(0);
}

/// An answer given on resume whose turn never came, because an earlier
/// call of the step ended the run, goes through the hooks once and
/// reaches the history and the chunk transformed. With a `_mut` hook
/// that never ends it is the fixed text, and the raw answer is nowhere.
async fn unturned_answer_in_the_step(abort: Abort, hang: bool) {
    let token = CancellationToken::new();
    let probe = Probe {
        defer: vec!["s", "d"],
        hang_mut: if hang { vec!["d"] } else { vec![] },
        ..Probe::default()
    }
    .with_token(&token);
    let resumed = resume_aborted(
        vec![Arc::new(Returns::default()), abort.stall(&token)],
        vec![probe.clone()],
        &[("s", "stall"), ("d", "returns")],
        vec![
            ("s", ResumeDecision::Approve),
            ("d", ResumeDecision::answer(SECRET)),
        ],
        abort.options(&token),
        abort.at(),
    )
    .await;
    assert_eq!(resumed.outcome.finish_reason, abort.finish());
    assert_eq!(
        resumed.closing_took,
        if hang { CLOSE } else { Duration::ZERO }
    );
    assert_aborted_while_running(&resumed.content("s"), &abort.reason());
    if hang {
        assert_withheld(&resumed.content("d"), &abort.reason());
        assert!(probe.observed_ids().is_empty());
    } else {
        assert_eq!(text(&resumed.content("d")), REDACTED);
        assert_eq!(probe.observed_ids(), ["d"]);
    }
    assert_eq!(probe.mut_started(), ["d"]);
    let infos = probe.infos();
    assert_eq!(infos.len(), 1);
    assert_eq!(
        (infos[0].call_id.as_str(), infos[0].name.as_str()),
        ("d", "returns")
    );
    assert_eq!(
        format!("{:?}", infos[0].step_id),
        probe.steps()[1],
        "the step of the resumed run"
    );
    assert_eq!(probe.chunk_results(), resumed.results());
    assert_no_secret(&resumed, &probe);
}

#[tokio::test(start_paused = true)]
async fn unturned_answer_passes_through_the_hooks_on_cancellation() {
    unturned_answer_in_the_step(Abort::Cancel, false).await;
}

#[tokio::test(start_paused = true)]
async fn unturned_answer_passes_through_the_hooks_on_timeout() {
    unturned_answer_in_the_step(Abort::Timeout, false).await;
}

#[tokio::test(start_paused = true)]
async fn unturned_answer_is_withheld_when_its_hook_hangs_on_cancellation() {
    unturned_answer_in_the_step(Abort::Cancel, true).await;
}

#[tokio::test(start_paused = true)]
async fn unturned_answer_is_withheld_when_its_hook_hangs_on_timeout() {
    unturned_answer_in_the_step(Abort::Timeout, true).await;
}

/// What stops a resumed run before its first step.
#[derive(Clone, Copy, Debug)]
enum Before {
    /// `on_run_started` returns `Terminate`.
    Terminate,
    /// The run is cancelled during `on_run_started`.
    Cancel,
    /// The timeout passes during `on_run_started`.
    Timeout,
    /// `max_iterations(0)`.
    MaxIterations,
}

/// The same for a run aborted before the step: the answer goes through
/// the hooks of every middleware, the one that never saw
/// `on_run_started` included, with the step of the suspension. A call
/// approved or denied on resume is answered as not run, with no hook.
async fn unturned_answer_before_the_step(before: Before, hang: bool) {
    let token = CancellationToken::new();
    let probe = Arc::new(Probe {
        defer: vec!["d", "a", "n"],
        hang_mut: if hang { vec!["d"] } else { vec![] },
        ..Probe::default()
    });
    let (start, options, abort_at, finish): (
        Option<Arc<dyn ChatMiddleware>>,
        RunOptions,
        Duration,
        FinishReason,
    ) = match before {
        Before::Terminate => (
            Some(Arc::new(AtStart {
                terminate: true,
                cancel: None,
            })),
            RunOptions::new(),
            Duration::ZERO,
            FinishReason::Aborted(AbortReason::terminated("stop")),
        ),
        Before::Cancel => (
            Some(Arc::new(AtStart {
                terminate: false,
                cancel: Some(token.clone()),
            })),
            RunOptions::new().cancellation(token),
            Duration::ZERO,
            FinishReason::Aborted(AbortReason::Cancelled),
        ),
        Before::Timeout => (
            Some(Arc::new(AtStart {
                terminate: false,
                cancel: None,
            })),
            RunOptions::new().timeout(TIMEOUT),
            TIMEOUT,
            FinishReason::Aborted(AbortReason::Timeout(TIMEOUT)),
        ),
        Before::MaxIterations => (
            None,
            RunOptions::new().max_iterations(0),
            Duration::ZERO,
            FinishReason::Aborted(AbortReason::MaxIterations(0)),
        ),
    };
    let mut middlewares: Vec<Arc<dyn ChatMiddleware>> = start.into_iter().collect();
    middlewares.push(probe.clone());
    let resumed = resume_aborted(
        vec![Arc::new(Returns::default())],
        middlewares,
        &[("d", "returns"), ("a", "returns"), ("n", "returns")],
        vec![
            ("d", ResumeDecision::answer(SECRET)),
            ("a", ResumeDecision::Approve),
            ("n", ResumeDecision::deny("no")),
        ],
        options,
        abort_at,
    )
    .await;
    assert_eq!(resumed.outcome.finish_reason, finish, "{before:?}");
    assert_eq!(
        resumed.closing_took,
        if hang { CLOSE } else { Duration::ZERO },
        "{before:?}"
    );
    let ids: Vec<String> = resumed.results().into_iter().map(|(id, _)| id).collect();
    assert_eq!(ids, ["d", "a", "n"], "{before:?}");
    if hang {
        assert_withheld(&resumed.content("d"), &resumed.abort_reason());
        assert!(probe.observed_ids().is_empty());
    } else {
        assert_eq!(text(&resumed.content("d")), REDACTED, "{before:?}");
        assert_eq!(probe.observed_ids(), ["d"], "{before:?}");
    }
    for id in ["a", "n"] {
        let content = resumed.content(id);
        assert!(content.is_error);
        assert_eq!(
            text(&content),
            not_run(&resumed.abort_reason()),
            "{before:?}"
        );
    }
    assert_eq!(probe.mut_started(), ["d"], "{before:?}");
    let infos = probe.infos();
    assert_eq!(infos.len(), 1, "{before:?}");
    assert_eq!(
        (infos[0].call_id.as_str(), infos[0].name.as_str()),
        ("d", "returns")
    );
    assert_eq!(
        format!("{:?}", infos[0].step_id),
        resumed.suspended_step,
        "{before:?}: the step of the suspension"
    );
    assert_eq!(probe.chunk_results(), resumed.results(), "{before:?}");
    assert_no_secret(&resumed, &probe);
}

#[tokio::test(start_paused = true)]
async fn unturned_answer_passes_through_the_hooks_when_on_run_started_terminates() {
    unturned_answer_before_the_step(Before::Terminate, false).await;
}

#[tokio::test(start_paused = true)]
async fn unturned_answer_passes_through_the_hooks_when_cancelled_in_on_run_started() {
    unturned_answer_before_the_step(Before::Cancel, false).await;
}

#[tokio::test(start_paused = true)]
async fn unturned_answer_passes_through_the_hooks_when_on_run_started_times_out() {
    unturned_answer_before_the_step(Before::Timeout, false).await;
}

#[tokio::test(start_paused = true)]
async fn unturned_answer_passes_through_the_hooks_with_no_iterations() {
    unturned_answer_before_the_step(Before::MaxIterations, false).await;
}

#[tokio::test(start_paused = true)]
async fn unturned_answer_is_withheld_when_its_hook_hangs_before_the_step() {
    for before in [
        Before::Terminate,
        Before::Cancel,
        Before::Timeout,
        Before::MaxIterations,
    ] {
        unturned_answer_before_the_step(before, true).await;
    }
}

/// A call decided on resume that gets its turn in a batch the timeout
/// aborts goes through the hooks like one a cancellation aborts: the
/// first call's chunk takes long enough to bring the deadline.
async fn resumed_call_passes_through_the_hooks_on_timeout(
    decision: ResumeDecision,
    expected: &str,
) {
    let probe = Arc::new(Probe {
        defer: vec!["d1", "d2"],
        ..Probe::default()
    });
    let resumed = resume_aborted(
        vec![Arc::new(Returns::default())],
        vec![
            probe.clone(),
            Arc::new(SleepAfter {
                call: "d1",
                by: TIMEOUT,
            }),
        ],
        &[("d1", "returns"), ("d2", "returns"), ("q", "returns")],
        vec![("d1", ResumeDecision::answer(SECRET)), ("d2", decision)],
        RunOptions::new().timeout(TIMEOUT),
        TIMEOUT,
    )
    .await;
    assert_eq!(resumed.outcome.finish_reason, Abort::Timeout.finish());
    let results = resumed.results();
    let ids: Vec<&str> = results.iter().map(|(id, _)| id.as_str()).collect();
    assert_eq!(ids, ["d1", "d2", "q"]);
    assert_eq!(text(&results[0].1), REDACTED);
    assert_eq!(text(&results[1].1), expected);
    assert_eq!(text(&results[2].1), REDACTED, "answered in the first run");
    assert_eq!(probe.observed_ids(), ["q", "d1", "d2"]);
    assert_eq!(resumed.closing_took, Duration::ZERO);
}

#[tokio::test(start_paused = true)]
async fn call_answered_on_resume_passes_through_the_hooks_when_the_run_times_out() {
    resumed_call_passes_through_the_hooks_on_timeout(
        ResumeDecision::answer(ToolResultContent::text(SECRET)),
        REDACTED,
    )
    .await;
}

#[tokio::test(start_paused = true)]
async fn call_denied_on_resume_passes_through_the_hooks_when_the_run_times_out() {
    resumed_call_passes_through_the_hooks_on_timeout(ResumeDecision::deny("no"), "Tool denied: no")
        .await;
}

/// `(call_id, state)` of the calls of the conversation's suspension:
/// `answered: <text>`, `deferred` or `waiting`.
fn call_states(chat: &Conversation<ScriptedModel>) -> Vec<(String, String)> {
    chat.suspension()
        .expect("the suspension was put back")
        .calls
        .iter()
        .map(|call| {
            let state = match &call.state {
                CallState::Answered { content } => format!("answered: {}", text(content)),
                CallState::Deferred { .. } => "deferred".to_string(),
                CallState::Waiting => "waiting".to_string(),
                other => format!("{other:?}"),
            };
            (call.call_id.clone(), state)
        })
        .collect()
}

fn states(list: &[(&str, &str)]) -> Vec<(String, String)> {
    list.iter()
        .map(|(id, state)| (id.to_string(), state.to_string()))
        .collect()
}

fn answered(content: &str) -> String {
    format!("answered: {content}")
}

/// Polls `stream` until `limit` has passed on the paused clock, then
/// drops it: the consumer lets go of a run that is still closing.
async fn let_go_after(mut stream: ailoop::RunStream<'_, ScriptedModel>, limit: Duration) {
    let mut limit = std::pin::pin!(tokio::time::sleep(limit));
    loop {
        tokio::select! {
            biased;
            () = &mut limit => break,
            chunk = stream.next() => {
                chunk.expect("the run is still closing").expect("no error");
            }
        }
    }
    drop(stream);
}

/// Resumes the conversation once more, without an abort, and returns
/// what the model read: the tool results of its last request.
async fn resume_and_read(
    chat: &mut Conversation<ScriptedModel>,
    requests: &Requests,
    decisions: Vec<(&str, ResumeDecision)>,
) -> Vec<(String, ToolResultContent)> {
    let outcome = chat
        .resume_with_options(decided(decisions), RunOptions::new())
        .await
        .expect("resumes");
    assert_eq!(outcome.finish_reason, FinishReason::EndTurn);
    assert!(chat.suspension().is_none());
    let read = tool_results(requests.seen.lock().unwrap().last().expect("a request"));
    assert_eq!(read, tool_results(chat.messages()));
    read
}

fn texts(results: &[(String, ToolResultContent)]) -> Vec<(&str, &str)> {
    results
        .iter()
        .map(|(id, content)| (id.as_str(), text(content)))
        .collect()
}

/// A step the resumed run closes after an abort, the stream let go of
/// while the second call's hook hangs: the calls that were running or
/// were hooked in the batch keep what they got, and the rest need their
/// decision again.
///
/// `d` is answered in the resumed run's first batch; `r1` and `r2` return
/// and `z` is what aborts. `r1` has its hooks done, `r2` is cut off.
async fn dropped_while_hooked_calls_close(abort: Abort) {
    let token = CancellationToken::new();
    let probe = Probe {
        defer: vec!["d"],
        hang_mut_once: Mutex::new(vec!["r2"]),
        ..Probe::default()
    }
    .with_token(&token);
    let returns = Arc::new(Returns::default());
    let stall = Arc::new(Hangs {
        cancel: matches!(abort, Abort::Cancel).then(|| token.clone()),
        calls: AtomicUsize::new(0),
    });
    let requests = Arc::new(Requests::default());
    let (mut chat, _) = resumable(
        vec![Arc::new(Plain), returns.clone(), stall.clone()],
        vec![probe.clone(), requests.clone()],
        vec![
            calls(&[
                ("d", "plain"),
                ("r1", "returns"),
                ("r2", "returns"),
                ("z", "stall"),
            ]),
            text_turn("done"),
        ],
        4,
    );
    suspend(&mut chat).await;
    assert_eq!(
        call_states(&chat),
        states(&[
            ("d", "deferred"),
            ("r1", "waiting"),
            ("r2", "waiting"),
            ("z", "waiting")
        ])
    );

    let stream = chat
        .resume_stream(
            decided(vec![("d", ResumeDecision::answer(SECRET))]),
            abort.options(&token),
        )
        .await
        .expect("starts");
    let_go_after(stream, abort.at() + Duration::from_secs(1)).await;

    assert_eq!(
        call_states(&chat),
        [
            ("d".to_string(), answered(REDACTED)),
            ("r1".to_string(), answered(REDACTED)),
            ("r2".to_string(), answered(INTERRUPTED)),
            ("z".to_string(), answered(INTERRUPTED)),
        ]
    );
    assert!(!format!("{:?}", chat.suspension()).contains(SECRET));

    let read = resume_and_read(&mut chat, &requests, vec![]).await;
    assert_eq!(
        texts(&read),
        [
            ("d", REDACTED),
            ("r1", REDACTED),
            ("r2", INTERRUPTED),
            ("z", INTERRUPTED)
        ]
    );
    assert_eq!(returns.calls.load(Ordering::SeqCst), 2, "no tool ran again");
    assert_eq!(stall.calls.load(Ordering::SeqCst), 1);
}

#[tokio::test(start_paused = true)]
async fn dropped_resume_keeps_the_hooked_calls_whose_hooks_ended_on_cancellation() {
    dropped_while_hooked_calls_close(Abort::Cancel).await;
}

#[tokio::test(start_paused = true)]
async fn dropped_resume_keeps_the_hooked_calls_whose_hooks_ended_on_timeout() {
    dropped_while_hooked_calls_close(Abort::Timeout).await;
}

/// The abort lands in the hook of the first answered call and that hook
/// ends; the next answer, whose turn never comes, hangs. The stream is
/// let go of then.
async fn dropped_after_the_interrupted_hook_ended(abort: Abort) {
    let token = CancellationToken::new();
    let mut probe = Probe::aborted_in_mut(abort, "d1", Some(HALF_SECOND));
    probe.defer = vec!["d1", "d2"];
    probe.hang_mut_once = Mutex::new(vec!["d2"]);
    let probe = probe.with_token(&token);
    let returns = Arc::new(Returns::default());
    let requests = Arc::new(Requests::default());
    let (mut chat, _) = resumable(
        vec![returns.clone()],
        vec![probe.clone(), requests.clone()],
        vec![
            calls(&[("d1", "returns"), ("d2", "returns")]),
            text_turn("done"),
        ],
        2,
    );
    suspend(&mut chat).await;

    let stream = chat
        .resume_stream(
            decided(vec![
                ("d1", ResumeDecision::answer(SECRET)),
                ("d2", ResumeDecision::answer(SECRET)),
            ]),
            abort.options(&token),
        )
        .await
        .expect("starts");
    let_go_after(stream, abort.at() + Duration::from_secs(1)).await;

    assert_eq!(
        call_states(&chat),
        [
            ("d1".to_string(), answered(REDACTED)),
            ("d2".to_string(), "deferred".to_string()),
        ]
    );
    assert!(!format!("{:?}", chat.suspension()).contains(SECRET));

    let read = resume_and_read(
        &mut chat,
        &requests,
        vec![("d2", ResumeDecision::answer("fine"))],
    )
    .await;
    assert_eq!(texts(&read), [("d1", REDACTED), ("d2", "fine")]);
    assert_eq!(returns.calls.load(Ordering::SeqCst), 0);
}

#[tokio::test(start_paused = true)]
async fn dropped_resume_keeps_the_call_whose_hook_the_abort_interrupted_on_cancellation() {
    dropped_after_the_interrupted_hook_ended(Abort::Cancel).await;
}

#[tokio::test(start_paused = true)]
async fn dropped_resume_keeps_the_call_whose_hook_the_abort_interrupted_on_timeout() {
    dropped_after_the_interrupted_hook_ended(Abort::Timeout).await;
}

/// The call that stops the run is approved; then an answer whose hooks
/// end, and one whose `_mut` hook hangs: the first stays answered with
/// the transformed text, the second is not left with the raw one.
/// With `deny`, the call after the hung one is a denial that never got
/// its hooks.
async fn dropped_with_an_answer_already_processed(abort: Abort, deny: bool) {
    let token = CancellationToken::new();
    let probe = Probe {
        defer: vec!["s", "d1", "d2", "d3"],
        hang_mut_once: Mutex::new(vec!["d2"]),
        ..Probe::default()
    }
    .with_token(&token);
    let returns = Arc::new(Returns::default());
    let stall = Arc::new(Hangs {
        cancel: matches!(abort, Abort::Cancel).then(|| token.clone()),
        calls: AtomicUsize::new(0),
    });
    let requests = Arc::new(Requests::default());
    let (mut chat, _) = resumable(
        vec![returns.clone(), stall.clone()],
        vec![probe.clone(), requests.clone()],
        vec![
            calls(&[
                ("s", "stall"),
                ("d1", "returns"),
                ("d2", "returns"),
                ("d3", "returns"),
            ]),
            text_turn("done"),
        ],
        4,
    );
    suspend(&mut chat).await;

    let third = if deny {
        ResumeDecision::deny("no")
    } else {
        ResumeDecision::answer(SECRET)
    };
    let stream = chat
        .resume_stream(
            decided(vec![
                ("s", ResumeDecision::Approve),
                ("d1", ResumeDecision::answer(SECRET)),
                ("d2", ResumeDecision::answer(SECRET)),
                ("d3", third),
            ]),
            abort.options(&token),
        )
        .await
        .expect("starts");
    let_go_after(stream, abort.at() + Duration::from_secs(1)).await;

    assert_eq!(
        call_states(&chat),
        [
            ("s".to_string(), answered(INTERRUPTED)),
            ("d1".to_string(), answered(REDACTED)),
            ("d2".to_string(), "deferred".to_string()),
            ("d3".to_string(), "deferred".to_string()),
        ]
    );
    assert!(!format!("{:?}", chat.suspension()).contains(SECRET));

    let read = resume_and_read(
        &mut chat,
        &requests,
        vec![
            ("d2", ResumeDecision::answer(SECRET)),
            ("d3", ResumeDecision::deny("no")),
        ],
    )
    .await;
    assert_eq!(
        texts(&read),
        [
            ("s", INTERRUPTED),
            ("d1", REDACTED),
            ("d2", REDACTED),
            ("d3", "Tool denied: no")
        ]
    );
    assert_eq!(stall.calls.load(Ordering::SeqCst), 1);
    assert_eq!(returns.calls.load(Ordering::SeqCst), 0);
}

#[tokio::test(start_paused = true)]
async fn dropped_resume_does_not_keep_an_answer_whose_hook_never_ended_on_cancellation() {
    dropped_with_an_answer_already_processed(Abort::Cancel, false).await;
    dropped_with_an_answer_already_processed(Abort::Cancel, true).await;
}

#[tokio::test(start_paused = true)]
async fn dropped_resume_does_not_keep_an_answer_whose_hook_never_ended_on_timeout() {
    dropped_with_an_answer_already_processed(Abort::Timeout, false).await;
    dropped_with_an_answer_already_processed(Abort::Timeout, true).await;
}

/// An `on_chunk` that takes longer than the deadline, on the chunk of
/// the first of two calls that returned in an aborted batch: the time
/// counts against the deadline, so the first keeps its transformed
/// result and the second is withheld.
#[tokio::test(start_paused = true)]
async fn chunk_hooks_count_against_the_deadline() {
    let token = CancellationToken::new();
    let probe = Arc::new(Probe::default());
    let ran = run_aborted(
        Abort::Cancel,
        Abort::Cancel.options(&token),
        vec![Arc::new(Returns::default()), Abort::Cancel.stall(&token)],
        vec![
            probe.clone(),
            Arc::new(SleepAfter {
                call: "r1",
                by: Duration::from_secs(3),
            }),
        ],
        &[("r1", "returns"), ("r2", "returns"), ("z", "stall")],
    )
    .await;
    assert_eq!(ran.closing_took, Duration::from_secs(3));
    assert_eq!(text(&ran.content("r1")), REDACTED);
    assert_withheld(&ran.content("r2"), &Abort::Cancel.reason());
    assert_eq!(probe.mut_started(), ["r1"], "the hooks of r2 never started");
}

/// Ends the first resumed run in `on_run_started`, and lets the next
/// ones go on.
#[derive(Default)]
struct StopFirstResume {
    stopped: std::sync::atomic::AtomicBool,
}

#[async_trait]
impl ChatMiddleware for StopFirstResume {
    async fn on_run_started(&self, run: &RunStartInfo<'_>) -> HookAction {
        if run.config.resumed_from.is_some() && !self.stopped.swap(true, Ordering::SeqCst) {
            return HookAction::Terminate {
                reason: "stop".into(),
            };
        }
        HookAction::Continue
    }
}

/// A resumed run ends before its step, with two answers decided on
/// resume; the hook of the second hangs and the stream is let go of
/// during the deadline. The suspension keeps the first answer as the
/// hooks left it and the second still deferred, and resuming again with
/// only the second decided makes the model read the first transformed.
#[tokio::test(start_paused = true)]
async fn answers_before_the_step_are_kept_when_the_stream_is_let_go() {
    let probe = Arc::new(Probe {
        defer: vec!["d1", "d2"],
        hang_mut_once: Mutex::new(vec!["d2"]),
        ..Probe::default()
    });
    let requests = Arc::new(Requests::default());
    let (mut chat, _) = resumable(
        vec![Arc::new(Returns::default())],
        vec![
            Arc::new(StopFirstResume::default()),
            probe.clone(),
            requests.clone(),
        ],
        vec![
            calls(&[("d1", "returns"), ("d2", "returns")]),
            text_turn("done"),
        ],
        2,
    );
    suspend(&mut chat).await;

    let stream = chat
        .resume_stream(
            decided(vec![
                ("d1", ResumeDecision::answer(SECRET)),
                ("d2", ResumeDecision::answer(SECRET)),
            ]),
            RunOptions::new(),
        )
        .await
        .expect("starts");
    let_go_after(stream, Duration::from_secs(1)).await;

    assert_eq!(
        call_states(&chat),
        [
            ("d1".to_string(), answered(REDACTED)),
            ("d2".to_string(), "deferred".to_string()),
        ]
    );
    assert!(!format!("{:?}", chat.suspension()).contains(SECRET));

    let read = resume_and_read(
        &mut chat,
        &requests,
        vec![("d2", ResumeDecision::answer(SECRET))],
    )
    .await;
    assert_eq!(texts(&read), [("d1", REDACTED), ("d2", REDACTED)]);
}
