#![cfg(test)]

//! A run that aborts part-way through a step still answers every tool
//! call of that step: calls that completed keep their result, and the
//! calls the abort stopped get an error result plus a `ToolResult`
//! chunk. The history never holds a `tool_use` without its
//! `tool_result`, so the conversation can go on after the abort.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use ailoop::{
    AbortReason, AssistantBlock, CancelPolicy, CancellationToken, ChatMiddleware, ChatRequest,
    CompletionModel, Conversation, FinishReason, Message, ResumeDecision, RunControl, RunErrorInfo,
    RunFinishedInfo, RunId, RunOptions, StreamChunk, ToolCallInfo, ToolDecision, ToolDefinition,
    ToolResultBlock, ToolResultContent, Usage, UserBlock,
};
use ailoop_core::testing::{ScriptedError, ScriptedModel};
use ailoop_tools::{ToolContext, ToolDyn};
use async_trait::async_trait;
use futures::StreamExt;
use futures::stream::BoxStream;
use serde_json::{Value, json};
use tokio::sync::Notify;

fn definition(name: &str) -> ToolDefinition {
    ToolDefinition::new(
        name,
        "stub",
        json!({"type":"object","properties":{},"required":[]}),
        vec![],
    )
}

struct GetWeather;

#[async_trait]
impl ToolDyn for GetWeather {
    fn name(&self) -> &str {
        "get_weather"
    }
    fn tool_definition(&self) -> ToolDefinition {
        definition("get_weather")
    }
    async fn call(&self, _: Value, _ctx: &ToolContext) -> ToolResultContent {
        ToolResultContent::text("sunny")
    }
}

/// Never returns; cancels `cancel` first when set, so the run aborts
/// while this tool is in flight.
struct Hang {
    cancel: Option<CancellationToken>,
}

#[async_trait]
impl ToolDyn for Hang {
    fn name(&self) -> &str {
        "hang"
    }
    fn tool_definition(&self) -> ToolDefinition {
        definition("hang")
    }
    async fn call(&self, _: Value, _ctx: &ToolContext) -> ToolResultContent {
        if let Some(token) = &self.cancel {
            token.cancel();
        }
        std::future::pending().await
    }
}

/// Records every `ToolResult` chunk, which of them are marked
/// `cancelled`, and counts the `after` hooks and the run's closing
/// hooks.
#[derive(Default)]
struct ToolResultChunks {
    results: Mutex<Vec<(String, ToolResultContent)>>,
    marked: Mutex<Vec<String>>,
    after_ids: Mutex<Vec<String>>,
    after_hooks: AtomicUsize,
    closing_hooks: AtomicUsize,
}

impl ToolResultChunks {
    fn ids(&self) -> Vec<String> {
        self.results
            .lock()
            .unwrap()
            .iter()
            .map(|(id, _)| id.clone())
            .collect()
    }

    fn results(&self) -> Vec<(String, ToolResultContent)> {
        self.results.lock().unwrap().clone()
    }

    fn marked(&self) -> Vec<String> {
        self.marked.lock().unwrap().clone()
    }

    fn after_ids(&self) -> Vec<String> {
        self.after_ids.lock().unwrap().clone()
    }

    fn after_hooks(&self) -> usize {
        self.after_hooks.load(Ordering::SeqCst)
    }

    fn closing_hooks(&self) -> usize {
        self.closing_hooks.load(Ordering::SeqCst)
    }
}

#[async_trait]
impl ChatMiddleware for ToolResultChunks {
    async fn on_chunk(&self, chunk: &StreamChunk) {
        if let StreamChunk::ToolResult {
            call_id,
            content,
            cancelled,
            ..
        } = chunk
        {
            self.results
                .lock()
                .unwrap()
                .push((call_id.clone(), content.clone()));
            if *cancelled {
                self.marked.lock().unwrap().push(call_id.clone());
            }
        }
    }

    async fn on_after_tool_call(&self, call: &ToolCallInfo, _: &Value, _: &ToolResultContent) {
        self.after_ids.lock().unwrap().push(call.call_id.clone());
        self.after_hooks.fetch_add(1, Ordering::SeqCst);
    }

    async fn on_run_finished(&self, _: &RunFinishedInfo<'_>) {
        self.closing_hooks.fetch_add(1, Ordering::SeqCst);
    }

    async fn on_run_error(&self, _: &RunErrorInfo<'_>) {
        self.closing_hooks.fetch_add(1, Ordering::SeqCst);
    }

    fn on_run_dropped(&self, _: &RunId) {
        self.closing_hooks.fetch_add(1, Ordering::SeqCst);
    }
}

fn call(id: &str, name: &str) -> StreamChunk {
    StreamChunk::ToolCallFinished {
        call_id: id.into(),
        name: name.into(),
        args: json!({}),
    }
}

fn turn_finished(reason: FinishReason) -> StreamChunk {
    StreamChunk::TurnFinished {
        reason,
        usage: Usage::default(),
        service_tier: None,
        model: None,
    }
}

/// One turn calling `first` then `get_weather`.
fn two_calls(first: &str) -> Vec<StreamChunk> {
    vec![
        call("toolu_a", first),
        call("toolu_b", "get_weather"),
        turn_finished(FinishReason::ToolUse),
    ]
}

fn end_turn() -> Vec<StreamChunk> {
    vec![
        StreamChunk::TextDelta { delta: "ok".into() },
        turn_finished(FinishReason::EndTurn),
    ]
}

/// The `(call_id, content)` of every tool result in `messages`.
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

/// What a provider checks on replay: every assistant message with tool
/// calls is followed by a user message answering exactly those calls.
fn check_pairing(messages: &[Message]) -> Result<(), String> {
    for (i, message) in messages.iter().enumerate() {
        let Message::Assistant { blocks } = message else {
            continue;
        };
        let calls: Vec<&str> = blocks
            .iter()
            .filter_map(|b| match b {
                AssistantBlock::ToolCall { call_id: id, .. } => Some(id.as_str()),
                _ => None,
            })
            .collect();
        if calls.is_empty() {
            continue;
        }
        let answered: Vec<String> = tool_results(&messages[i + 1..(i + 2).min(messages.len())])
            .into_iter()
            .map(|(id, _)| id)
            .collect();
        if answered != calls {
            return Err(format!(
                "message {i}: tool_use {calls:?} answered by {answered:?}"
            ));
        }
    }
    Ok(())
}

fn assert_aborted_while_running(content: &ToolResultContent, reason: &str) {
    assert!(content.is_error, "a call the abort stopped is an error");
    assert_eq!(
        content.blocks,
        vec![ToolResultBlock::Text {
            text: format!(
                "the run was aborted ({reason}) while it ran; it may have partly completed"
            ),
        }]
    );
}

fn assert_not_run(content: &ToolResultContent, reason: &str) {
    assert!(content.is_error, "a call that did not run is an error");
    assert_eq!(
        content.blocks,
        vec![ToolResultBlock::Text {
            text: format!("Tool not run: the run was aborted ({reason})"),
        }]
    );
}

#[tokio::test]
async fn timeout_during_first_call_answers_both_calls() {
    let timeout = Duration::from_millis(20);
    let chunks = Arc::new(ToolResultChunks::default());
    let mut chat = Conversation::builder(ScriptedModel::new([two_calls("hang")]))
        .tool(Hang { cancel: None })
        .tool(GetWeather)
        .middleware(chunks.clone())
        .build()
        .expect("build");

    let outcome = chat
        .run_with_options("hi", RunOptions::new().timeout(timeout))
        .await
        .expect("aborts are Ok");

    assert!(matches!(
        outcome.finish_reason,
        FinishReason::Aborted(AbortReason::Timeout(_))
    ));
    let results = tool_results(&outcome.new_messages);
    let ids: Vec<&str> = results.iter().map(|(id, _)| id.as_str()).collect();
    assert_eq!(ids, ["toolu_a", "toolu_b"]);
    let reason = AbortReason::Timeout(timeout).to_string();
    assert_aborted_while_running(&results[0].1, &reason);
    assert_not_run(&results[1].1, &reason);
    assert_eq!(chunks.ids(), ["toolu_a", "toolu_b"]);
    check_pairing(chat.messages()).unwrap();
}

#[tokio::test]
async fn cancellation_during_first_call_answers_both_calls() {
    let token = CancellationToken::new();
    let chunks = Arc::new(ToolResultChunks::default());
    let mut chat = Conversation::builder(ScriptedModel::new([two_calls("hang")]))
        .tool(Hang {
            cancel: Some(token.clone()),
        })
        .tool(GetWeather)
        .middleware(chunks.clone())
        .build()
        .expect("build");

    let outcome = chat
        .run_with_options("hi", RunOptions::new().cancellation(token))
        .await
        .expect("aborts are Ok");

    assert!(matches!(
        outcome.finish_reason,
        FinishReason::Aborted(AbortReason::Cancelled)
    ));
    let results = tool_results(&outcome.new_messages);
    let ids: Vec<&str> = results.iter().map(|(id, _)| id.as_str()).collect();
    assert_eq!(ids, ["toolu_a", "toolu_b"]);
    assert_aborted_while_running(&results[0].1, "cancelled by caller");
    assert_not_run(&results[1].1, "cancelled by caller");
    assert_eq!(chunks.ids(), ["toolu_a", "toolu_b"]);
    check_pairing(chat.messages()).unwrap();
}

/// Streams one finished tool call, then never ends.
struct StallsAfterToolCall;

#[async_trait]
impl CompletionModel for StallsAfterToolCall {
    type Error = ScriptedError;

    fn name(&self) -> &str {
        "stalls"
    }

    fn model(&self) -> &str {
        "stalls"
    }

    async fn chat_stream(
        &self,
        _req: ChatRequest,
    ) -> Result<BoxStream<'static, Result<StreamChunk, Self::Error>>, Self::Error> {
        Ok(futures::stream::iter([Ok(call("toolu_a", "get_weather"))])
            .chain(futures::stream::pending())
            .boxed())
    }
}

#[tokio::test]
async fn abort_mid_stream_answers_finished_tool_calls() {
    let chunks = Arc::new(ToolResultChunks::default());
    let mut chat = Conversation::builder(StallsAfterToolCall)
        .tool(GetWeather)
        .middleware(chunks.clone())
        .build()
        .expect("build");

    let outcome = chat
        .run_with_options("hi", RunOptions::new().timeout(Duration::from_millis(20)))
        .await
        .expect("aborts are Ok");

    assert!(matches!(
        outcome.finish_reason,
        FinishReason::Aborted(AbortReason::Timeout(_))
    ));
    let results = tool_results(&outcome.new_messages);
    assert_eq!(results.len(), 1);
    assert_eq!(results[0].0, "toolu_a");
    assert!(results[0].1.is_error);
    assert_eq!(chunks.ids(), ["toolu_a"]);
    check_pairing(chat.messages()).unwrap();
}

/// Rejects a request whose history leaves a `tool_use` unanswered, the
/// way providers do; otherwise plays the scripted turns.
struct StrictModel(ScriptedModel);

#[async_trait]
impl CompletionModel for StrictModel {
    type Error = ScriptedError;

    fn name(&self) -> &str {
        self.0.name()
    }

    fn model(&self) -> &str {
        self.0.model()
    }

    async fn chat_stream(
        &self,
        req: ChatRequest,
    ) -> Result<BoxStream<'static, Result<StreamChunk, Self::Error>>, Self::Error> {
        check_pairing(&req.messages).map_err(ScriptedError)?;
        self.0.chat_stream(req).await
    }
}

#[tokio::test]
async fn conversation_continues_after_terminate_mid_step() {
    struct TerminateFirst;

    #[async_trait]
    impl ChatMiddleware for TerminateFirst {
        async fn on_before_tool_call(&self, call: &ToolCallInfo, _: &Value) -> ToolDecision {
            if call.call_id == "toolu_a" {
                ToolDecision::Terminate {
                    reason: "policy".into(),
                }
            } else {
                ToolDecision::Continue
            }
        }
    }

    let model = StrictModel(ScriptedModel::new([two_calls("get_weather"), end_turn()]));
    let mut chat = Conversation::builder(model)
        .tool(GetWeather)
        .middleware(Arc::new(TerminateFirst))
        .build()
        .expect("build");

    let outcome = chat.run("hi").await.expect("aborts are Ok");
    assert!(matches!(
        outcome.finish_reason,
        FinishReason::Aborted(AbortReason::ToolTerminated { .. })
    ));
    check_pairing(chat.messages()).unwrap();

    let next = chat
        .run("go on")
        .await
        .expect("history after the abort is a valid request");
    assert!(matches!(next.finish_reason, FinishReason::EndTurn));
}

/// Answers at once with `"done"`; may run alongside other calls.
struct Quick;

#[async_trait]
impl ToolDyn for Quick {
    fn name(&self) -> &str {
        "quick"
    }
    fn tool_definition(&self) -> ToolDefinition {
        definition("quick")
    }
    fn concurrency_safe(&self) -> bool {
        true
    }
    async fn call(&self, _: Value, _ctx: &ToolContext) -> ToolResultContent {
        ToolResultContent::text("done")
    }
}

/// Works until its token fires and then still finishes, with
/// `"finished late"`: its result comes only after the abort. With
/// `cancel` set it cancels that token instead and never returns, so the
/// run aborts while it is in flight. May run alongside other calls.
struct Lingers {
    name: &'static str,
    cancel: Option<CancellationToken>,
}

#[async_trait]
impl ToolDyn for Lingers {
    fn name(&self) -> &str {
        self.name
    }
    fn tool_definition(&self) -> ToolDefinition {
        definition(self.name)
    }
    fn concurrency_safe(&self) -> bool {
        true
    }
    async fn call(&self, _: Value, ctx: &ToolContext) -> ToolResultContent {
        if let Some(token) = &self.cancel {
            token.cancel();
            return std::future::pending().await;
        }
        ctx.cancellation().cancelled().await;
        ToolResultContent::text("finished late")
    }
}

fn calls(ids_and_names: &[(&str, &str)]) -> Vec<StreamChunk> {
    ids_and_names
        .iter()
        .map(|(id, name)| call(id, name))
        .chain(std::iter::once(turn_finished(FinishReason::ToolUse)))
        .collect()
}

fn text(content: &ToolResultContent) -> &str {
    match content.blocks.as_slice() {
        [ToolResultBlock::Text { text }] => text,
        other => panic!("expected one text block, got {other:?}"),
    }
}

/// One batch of up to two calls at a time: `toolu_q` returns at once,
/// which lets `toolu_r2` start beside `toolu_r1`, and `toolu_w` waits
/// for a free slot that never comes. `cancels` makes `toolu_r2` cancel
/// the run as it starts.
fn batch_of_four(
    cancels: Option<CancellationToken>,
) -> (Conversation<ScriptedModel>, Arc<ToolResultChunks>) {
    let chunks = Arc::new(ToolResultChunks::default());
    let model = ScriptedModel::new([calls(&[
        ("toolu_q", "quick"),
        ("toolu_r1", "linger"),
        ("toolu_r2", "linger_cancels"),
        ("toolu_w", "quick"),
    ])]);
    let chat = Conversation::builder(model)
        .tool(Quick)
        .tool(Lingers {
            name: "linger",
            cancel: None,
        })
        .tool(Lingers {
            name: "linger_cancels",
            cancel: cancels,
        })
        .tool_concurrency(2)
        .middleware(chunks.clone())
        .build()
        .expect("build");
    (chat, chunks)
}

/// What each case of an aborted batch gets: a call that returned keeps
/// its result, the calls that were running get the "while it ran"
/// error, and the call still waiting for its turn the "not run" one.
/// The same results go out as `ToolResult` chunks, in the calls' order.
fn assert_batch_of_four(
    new_messages: &[Message],
    chat: &Conversation<ScriptedModel>,
    chunks: &ToolResultChunks,
    reason: &str,
) {
    let results = tool_results(new_messages);
    let ids: Vec<&str> = results.iter().map(|(id, _)| id.as_str()).collect();
    assert_eq!(ids, ["toolu_q", "toolu_r1", "toolu_r2", "toolu_w"]);
    assert!(!results[0].1.is_error);
    assert_eq!(text(&results[0].1), "done");
    assert_aborted_while_running(&results[1].1, reason);
    assert_aborted_while_running(&results[2].1, reason);
    assert_not_run(&results[3].1, reason);
    assert_eq!(chunks.results(), results);
    assert_eq!(chunks.closing_hooks(), 1);
    check_pairing(chat.messages()).unwrap();
}

#[tokio::test]
async fn timeout_mid_batch_keeps_what_returned_and_tells_running_from_waiting() {
    let timeout = Duration::from_millis(50);
    let (mut chat, chunks) = batch_of_four(None);

    let outcome = chat
        .run_with_options("hi", RunOptions::new().timeout(timeout))
        .await
        .expect("aborts are Ok");

    assert!(matches!(
        outcome.finish_reason,
        FinishReason::Aborted(AbortReason::Timeout(_))
    ));
    assert_batch_of_four(
        &outcome.new_messages,
        &chat,
        &chunks,
        &AbortReason::Timeout(timeout).to_string(),
    );
}

#[tokio::test]
async fn cancellation_mid_batch_keeps_what_returned_and_tells_running_from_waiting() {
    let token = CancellationToken::new();
    let (mut chat, chunks) = batch_of_four(Some(token.clone()));

    let outcome = chat
        .run_with_options("hi", RunOptions::new().cancellation(token))
        .await
        .expect("aborts are Ok");

    assert!(matches!(
        outcome.finish_reason,
        FinishReason::Aborted(AbortReason::Cancelled)
    ));
    assert_batch_of_four(&outcome.new_messages, &chat, &chunks, "cancelled by caller");
}

/// Never lets the `after` hooks of `toolu_a` end; cancels `cancel`
/// there first when set, so the run aborts during them.
struct StallsAfterFirstCall {
    cancel: Option<CancellationToken>,
}

#[async_trait]
impl ChatMiddleware for StallsAfterFirstCall {
    async fn on_after_tool_call(&self, call: &ToolCallInfo, _: &Value, _: &ToolResultContent) {
        if call.call_id == "toolu_a" {
            if let Some(token) = &self.cancel {
                token.cancel();
            }
            std::future::pending::<()>().await;
        }
    }
}

/// Two calls that run together and both return; the run aborts during
/// the `after` hooks of the first, which never end. The hook is let go
/// of 2 s later: the first call keeps its content (an observer hung, so
/// every `_mut` hook had run), the second, whose hooks the deadline
/// stops from starting, carries the fixed text instead of its output.
/// Each gets one `ToolResult` chunk carrying it, in the calls' order.
async fn abort_during_after_hooks(
    options: RunOptions,
    cancel: Option<CancellationToken>,
) -> FinishReason {
    let chunks = Arc::new(ToolResultChunks::default());
    let model = ScriptedModel::new([calls(&[("toolu_a", "quick"), ("toolu_b", "quick")])]);
    let mut chat = Conversation::builder(model)
        .tool(Quick)
        .tool_concurrency(2)
        .middleware(chunks.clone())
        .middleware(Arc::new(StallsAfterFirstCall { cancel }))
        .build()
        .expect("build");

    let outcome = chat
        .run_with_options("hi", options)
        .await
        .expect("aborts are Ok");

    let results = tool_results(&outcome.new_messages);
    let ids: Vec<&str> = results.iter().map(|(id, _)| id.as_str()).collect();
    assert_eq!(ids, ["toolu_a", "toolu_b"]);
    assert!(!results[0].1.is_error);
    assert_eq!(text(&results[0].1), "done");
    assert!(results[1].1.is_error);
    assert!(
        text(&results[1].1).starts_with("Tool result withheld: the run was aborted ("),
        "{:?}",
        results[1].1
    );
    assert_eq!(chunks.results(), results);
    assert_eq!(chunks.closing_hooks(), 1);
    check_pairing(chat.messages()).unwrap();
    outcome.finish_reason
}

#[tokio::test(start_paused = true)]
async fn timeout_during_after_hooks_keeps_the_results_of_the_batch() {
    let reason =
        abort_during_after_hooks(RunOptions::new().timeout(Duration::from_millis(50)), None).await;
    assert!(matches!(
        reason,
        FinishReason::Aborted(AbortReason::Timeout(_))
    ));
}

#[tokio::test(start_paused = true)]
async fn cancellation_during_after_hooks_keeps_the_results_of_the_batch() {
    let token = CancellationToken::new();
    let reason =
        abort_during_after_hooks(RunOptions::new().cancellation(token.clone()), Some(token)).await;
    assert!(matches!(
        reason,
        FinishReason::Aborted(AbortReason::Cancelled)
    ));
}

/// Cancels `cancel` and returns `"done"` at once; may run alongside
/// other calls.
struct CancelsAndReturns {
    cancel: CancellationToken,
}

#[async_trait]
impl ToolDyn for CancelsAndReturns {
    fn name(&self) -> &str {
        "cancels"
    }
    fn tool_definition(&self) -> ToolDefinition {
        definition("cancels")
    }
    fn concurrency_safe(&self) -> bool {
        true
    }
    async fn call(&self, _: Value, _ctx: &ToolContext) -> ToolResultContent {
        self.cancel.cancel();
        ToolResultContent::text("done")
    }
}

/// The run is cancelled by a call that then returns, and the call still
/// running ends on its token in the same poll, so the batch ends before
/// the abort is seen. The step still aborts: the call that returned
/// keeps its result, the one the cancellation stopped is answered as
/// stopped by the abort rather than by `cancel_tool`.
#[tokio::test]
async fn cancellation_as_the_batch_ends_still_aborts_the_step() {
    let token = CancellationToken::new();
    let chunks = Arc::new(ToolResultChunks::default());
    let model = ScriptedModel::new([calls(&[("toolu_r", "linger"), ("toolu_c", "cancels")])]);
    let mut chat = Conversation::builder(model)
        .tool(Lingers {
            name: "linger",
            cancel: None,
        })
        .tool(CancelsAndReturns {
            cancel: token.clone(),
        })
        .tool_concurrency(2)
        .middleware(chunks.clone())
        .build()
        .expect("build");

    let outcome = chat
        .run_with_options("hi", RunOptions::new().cancellation(token))
        .await
        .expect("aborts are Ok");

    assert!(matches!(
        outcome.finish_reason,
        FinishReason::Aborted(AbortReason::Cancelled)
    ));
    let results = tool_results(&outcome.new_messages);
    let ids: Vec<&str> = results.iter().map(|(id, _)| id.as_str()).collect();
    assert_eq!(ids, ["toolu_r", "toolu_c"]);
    assert_aborted_while_running(&results[0].1, "cancelled by caller");
    assert!(!results[1].1.is_error);
    assert_eq!(text(&results[1].1), "done");
    assert_eq!(chunks.results(), results);
    assert_eq!(chunks.closing_hooks(), 1);
    check_pairing(chat.messages()).unwrap();
}

/// Never returns; may be moved to the background, so with a
/// `RunControl` its calls run in a task of their own.
struct HangsInTask;

#[async_trait]
impl ToolDyn for HangsInTask {
    fn name(&self) -> &str {
        "hangs_in_task"
    }
    fn tool_definition(&self) -> ToolDefinition {
        definition("hangs_in_task")
    }
    fn backgroundable(&self) -> bool {
        true
    }
    async fn call(&self, _: Value, _ctx: &ToolContext) -> ToolResultContent {
        std::future::pending().await
    }
}

/// A call running in a task of its own (never moved) and stopped by
/// the abort is answered like an inline one.
#[tokio::test]
async fn timeout_during_a_call_in_its_own_task_answers_it_as_stopped_while_running() {
    let timeout = Duration::from_millis(50);
    let model = ScriptedModel::new([calls(&[("toolu_h", "hangs_in_task")])]);
    let mut chat = Conversation::builder(model)
        .tool(HangsInTask)
        .build()
        .expect("build");

    let outcome = chat
        .run_with_options(
            "hi",
            RunOptions::new()
                .timeout(timeout)
                .control(RunControl::new()),
        )
        .await
        .expect("aborts are Ok");

    assert!(matches!(
        outcome.finish_reason,
        FinishReason::Aborted(AbortReason::Timeout(_))
    ));
    let results = tool_results(&outcome.new_messages);
    assert_eq!(results.len(), 1);
    assert_eq!(results[0].0, "toolu_h");
    assert_aborted_while_running(&results[0].1, &AbortReason::Timeout(timeout).to_string());
    check_pairing(chat.messages()).unwrap();
}

/// Where a batch's running calls run: inline in the run, or each in a
/// task of its own (backgroundable tools with a `RunControl`, never
/// moved).
#[derive(Clone, Copy, Debug)]
enum Route {
    Inline,
    Task,
}

impl Route {
    fn options(self) -> RunOptions {
        match self {
            Route::Inline => RunOptions::new(),
            Route::Task => RunOptions::new().control(RunControl::new()),
        }
    }
}

/// `CancelPolicy::Await` tool named `name` (`"saves"` by default):
/// signals `started` and cancels `cancel` as it starts when set, waits
/// for its token unless `ignores_token`, then still works for `tail`
/// before answering `"saved"` (or panicking, with `panics`). May run
/// alongside other calls; on `Route::Task` it is backgroundable.
struct Saves {
    name: &'static str,
    route: Route,
    cancel: Option<CancellationToken>,
    ignores_token: bool,
    tail: Duration,
    panics: bool,
    started: Notify,
    calls: AtomicUsize,
    finished: AtomicBool,
}

impl Saves {
    fn new(route: Route, tail: Duration) -> Self {
        Self {
            name: "saves",
            route,
            cancel: None,
            ignores_token: false,
            tail,
            panics: false,
            started: Notify::new(),
            calls: AtomicUsize::new(0),
            finished: AtomicBool::new(false),
        }
    }

    fn finished(&self) -> bool {
        self.finished.load(Ordering::SeqCst)
    }
}

#[async_trait]
impl ToolDyn for Saves {
    fn name(&self) -> &str {
        self.name
    }
    fn tool_definition(&self) -> ToolDefinition {
        definition(self.name)
    }
    fn concurrency_safe(&self) -> bool {
        true
    }
    fn backgroundable(&self) -> bool {
        matches!(self.route, Route::Task)
    }
    fn cancel_policy(&self) -> CancelPolicy {
        CancelPolicy::Await
    }
    async fn call(&self, _: Value, ctx: &ToolContext) -> ToolResultContent {
        self.calls.fetch_add(1, Ordering::SeqCst);
        self.started.notify_one();
        if let Some(token) = &self.cancel {
            token.cancel();
        }
        if !self.ignores_token {
            ctx.cancellation().cancelled().await;
        }
        tokio::time::sleep(self.tail).await;
        if self.panics {
            panic!("saves panicked");
        }
        self.finished.store(true, Ordering::SeqCst);
        ToolResultContent::text("saved")
    }
}

/// `CancelPolicy::Race`: waits for its token, then still finishes after
/// a moment with `"finished late"`. May run alongside other calls; on
/// `Route::Task` it is backgroundable.
struct Races {
    route: Route,
    finished: AtomicBool,
}

#[async_trait]
impl ToolDyn for Races {
    fn name(&self) -> &str {
        "races"
    }
    fn tool_definition(&self) -> ToolDefinition {
        definition("races")
    }
    fn concurrency_safe(&self) -> bool {
        true
    }
    fn backgroundable(&self) -> bool {
        matches!(self.route, Route::Task)
    }
    async fn call(&self, _: Value, ctx: &ToolContext) -> ToolResultContent {
        ctx.cancellation().cancelled().await;
        tokio::time::sleep(Duration::from_millis(20)).await;
        self.finished.store(true, Ordering::SeqCst);
        ToolResultContent::text("finished late")
    }
}

/// Counts its calls and answers `"done"`; may run alongside others.
#[derive(Default)]
struct Counted(AtomicUsize);

#[async_trait]
impl ToolDyn for Counted {
    fn name(&self) -> &str {
        "counted"
    }
    fn tool_definition(&self) -> ToolDefinition {
        definition("counted")
    }
    fn concurrency_safe(&self) -> bool {
        true
    }
    async fn call(&self, _: Value, _ctx: &ToolContext) -> ToolResultContent {
        self.0.fetch_add(1, Ordering::SeqCst);
        ToolResultContent::text("done")
    }
}

/// A batch of up to two calls at a time: `toolu_q` returns at once,
/// which lets `toolu_a` start beside the `Race` call `toolu_r`;
/// `toolu_a` (`Await`) cancels the run as it starts, and `toolu_w`
/// still waits for a free slot. The run waits for `toolu_a` and keeps
/// its result, marked cancelled; `toolu_r` is let go of as stopped
/// while it ran, `toolu_w` is never invoked and answered as not run,
/// `toolu_q` keeps its result. Results and chunks follow the calls'
/// order, the `after` hooks run once for `toolu_q` and `toolu_a` and for
/// none of the others, and one closing hook fires.
async fn run_cancel_waits_for_the_await_call_of_a_batch(route: Route) {
    let token = CancellationToken::new();
    let chunks = Arc::new(ToolResultChunks::default());
    let mut saves = Saves::new(route, Duration::from_millis(50));
    saves.cancel = Some(token.clone());
    let saves = Arc::new(saves);
    let races = Arc::new(Races {
        route,
        finished: AtomicBool::new(false),
    });
    let waiter = Arc::new(Counted::default());
    let model = ScriptedModel::new([calls(&[
        ("toolu_q", "quick"),
        ("toolu_r", "races"),
        ("toolu_a", "saves"),
        ("toolu_w", "counted"),
    ])]);
    let mut chat = Conversation::builder(model)
        .tool(Quick)
        .tool_dyn(saves.clone())
        .tool_dyn(races.clone())
        .tool_dyn(waiter.clone())
        .tool_concurrency(2)
        .middleware(chunks.clone())
        .build()
        .expect("build");

    let outcome = tokio::time::timeout(
        Duration::from_secs(10),
        chat.run_with_options("hi", route.options().cancellation(token)),
    )
    .await
    .expect("the run ends once the awaited call returns")
    .expect("aborts are Ok");

    assert_eq!(
        outcome.finish_reason,
        FinishReason::Aborted(AbortReason::Cancelled)
    );
    assert!(saves.finished(), "{route:?}: the Await call was waited for");
    assert!(
        !races.finished.load(Ordering::SeqCst),
        "{route:?}: the Race call was let go of"
    );
    assert_eq!(waiter.0.load(Ordering::SeqCst), 0);
    let results = tool_results(&outcome.new_messages);
    let ids: Vec<&str> = results.iter().map(|(id, _)| id.as_str()).collect();
    assert_eq!(ids, ["toolu_q", "toolu_r", "toolu_a", "toolu_w"]);
    assert_eq!(text(&results[0].1), "done");
    assert_aborted_while_running(&results[1].1, "cancelled by caller");
    assert!(!results[2].1.is_error);
    assert_eq!(text(&results[2].1), "saved");
    assert_not_run(&results[3].1, "cancelled by caller");
    assert_eq!(chunks.results(), results);
    assert_eq!(chunks.marked(), ["toolu_a"]);
    assert_eq!(chunks.after_ids(), ["toolu_q", "toolu_a"]);
    assert_eq!(chunks.closing_hooks(), 1);
    check_pairing(chat.messages()).unwrap();
}

#[tokio::test]
async fn run_cancel_waits_for_the_await_call_of_a_batch_inline() {
    run_cancel_waits_for_the_await_call_of_a_batch(Route::Inline).await;
}

#[tokio::test]
async fn run_cancel_waits_for_the_await_call_of_a_batch_in_its_own_task() {
    run_cancel_waits_for_the_await_call_of_a_batch(Route::Task).await;
}

/// An `Await` tool that never looks at its token, cancelling the run as
/// it starts, is still waited for: the run ends aborted by the
/// cancellation with what the tool returned, marked cancelled.
#[tokio::test]
async fn run_cancel_waits_for_an_await_call_ignoring_its_token() {
    for route in [Route::Inline, Route::Task] {
        let token = CancellationToken::new();
        let chunks = Arc::new(ToolResultChunks::default());
        let mut saves = Saves::new(route, Duration::from_millis(100));
        saves.cancel = Some(token.clone());
        saves.ignores_token = true;
        let saves = Arc::new(saves);
        let model = ScriptedModel::new([calls(&[("toolu_a", "saves")])]);
        let mut chat = Conversation::builder(model)
            .tool_dyn(saves.clone())
            .middleware(chunks.clone())
            .build()
            .expect("build");

        let outcome = chat
            .run_with_options("hi", route.options().cancellation(token))
            .await
            .expect("aborts are Ok");

        assert_eq!(
            outcome.finish_reason,
            FinishReason::Aborted(AbortReason::Cancelled),
            "{route:?}"
        );
        assert!(saves.finished(), "{route:?}");
        let results = tool_results(&outcome.new_messages);
        assert_eq!(results.len(), 1, "{route:?}");
        assert_eq!(text(&results[0].1), "saved", "{route:?}");
        assert_eq!(chunks.results(), results, "{route:?}");
        assert_eq!(chunks.marked(), ["toolu_a"], "{route:?}");
        assert_eq!(chunks.closing_hooks(), 1, "{route:?}");
        check_pairing(chat.messages()).unwrap();
    }
}

/// The run's timeout does not wait for a running `Await` call: it is
/// let go of as stopped while it ran, not marked cancelled.
#[tokio::test]
async fn timeout_lets_go_of_a_running_await_call() {
    for route in [Route::Inline, Route::Task] {
        let timeout = Duration::from_millis(50);
        let chunks = Arc::new(ToolResultChunks::default());
        let mut saves = Saves::new(route, Duration::from_secs(60));
        saves.ignores_token = true;
        let saves = Arc::new(saves);
        let model = ScriptedModel::new([calls(&[("toolu_a", "saves")])]);
        let mut chat = Conversation::builder(model)
            .tool_dyn(saves.clone())
            .middleware(chunks.clone())
            .build()
            .expect("build");

        let outcome = tokio::time::timeout(
            Duration::from_secs(10),
            chat.run_with_options("hi", route.options().timeout(timeout)),
        )
        .await
        .expect("the timeout does not wait for the call")
        .expect("aborts are Ok");

        assert_eq!(
            outcome.finish_reason,
            FinishReason::Aborted(AbortReason::Timeout(timeout)),
            "{route:?}"
        );
        assert_eq!(saves.calls.load(Ordering::SeqCst), 1, "{route:?}");
        assert!(!saves.finished(), "{route:?}");
        let results = tool_results(&outcome.new_messages);
        assert_eq!(results.len(), 1, "{route:?}");
        assert_aborted_while_running(&results[0].1, &AbortReason::Timeout(timeout).to_string());
        assert_eq!(chunks.results(), results, "{route:?}");
        assert!(chunks.marked().is_empty(), "{route:?}");
        assert_eq!(chunks.closing_hooks(), 1, "{route:?}");
        check_pairing(chat.messages()).unwrap();
    }
}

/// The timeout passing while the run's cancellation waits for an
/// `Await` call wins: the call is let go of as stopped while it ran,
/// not marked cancelled, and the run ends aborted by the timeout.
#[tokio::test]
async fn timeout_while_the_run_cancel_waits_lets_go_of_the_await_call() {
    for route in [Route::Inline, Route::Task] {
        let timeout = Duration::from_millis(200);
        let token = CancellationToken::new();
        let chunks = Arc::new(ToolResultChunks::default());
        let mut saves = Saves::new(route, Duration::from_secs(60));
        saves.cancel = Some(token.clone());
        let saves = Arc::new(saves);
        let model = ScriptedModel::new([calls(&[("toolu_q", "quick"), ("toolu_a", "saves")])]);
        let mut chat = Conversation::builder(model)
            .tool(Quick)
            .tool_dyn(saves.clone())
            .tool_concurrency(2)
            .middleware(chunks.clone())
            .build()
            .expect("build");

        let outcome = tokio::time::timeout(
            Duration::from_secs(10),
            chat.run_with_options("hi", route.options().cancellation(token).timeout(timeout)),
        )
        .await
        .expect("the timeout ends the wait")
        .expect("aborts are Ok");

        assert_eq!(
            outcome.finish_reason,
            FinishReason::Aborted(AbortReason::Timeout(timeout)),
            "{route:?}"
        );
        assert!(!saves.finished(), "{route:?}");
        let results = tool_results(&outcome.new_messages);
        let ids: Vec<&str> = results.iter().map(|(id, _)| id.as_str()).collect();
        assert_eq!(ids, ["toolu_q", "toolu_a"], "{route:?}");
        assert_eq!(text(&results[0].1), "done");
        assert_aborted_while_running(&results[1].1, &AbortReason::Timeout(timeout).to_string());
        assert_eq!(chunks.results(), results, "{route:?}");
        assert!(chunks.marked().is_empty(), "{route:?}");
        assert_eq!(chunks.closing_hooks(), 1, "{route:?}");
        check_pairing(chat.messages()).unwrap();
    }
}

/// Defers `toolu_d` and cancels the run once `toolu_q`'s result is out.
struct DefersAndCancels(CancellationToken);

#[async_trait]
impl ChatMiddleware for DefersAndCancels {
    async fn on_before_tool_call(&self, call: &ToolCallInfo, _: &Value) -> ToolDecision {
        if call.call_id == "toolu_d" {
            ToolDecision::Defer {
                reason: "needs approval".into(),
            }
        } else {
            ToolDecision::Continue
        }
    }

    async fn on_chunk(&self, chunk: &StreamChunk) {
        if matches!(chunk, StreamChunk::ToolResult { call_id, .. } if call_id == "toolu_q") {
            self.0.cancel();
        }
    }
}

/// A step about to suspend (a gate deferred `toolu_d`) when the run is
/// cancelled, after the deferring batch: the step is aborted rather
/// than suspended, and `toolu_p`, a later call whose token the
/// cancellation fired, is answered as not run by the abort, not as
/// cancelled by `cancel_tool`.
#[tokio::test]
async fn run_cancel_as_a_step_suspends_aborts_it() {
    let token = CancellationToken::new();
    let chunks = Arc::new(ToolResultChunks::default());
    let model = ScriptedModel::new([calls(&[
        ("toolu_q", "quick"),
        ("toolu_d", "quick"),
        ("toolu_p", "get_weather"),
    ])]);
    let mut chat = Conversation::builder(model)
        .tool(Quick)
        .tool(GetWeather)
        .tool_concurrency(2)
        .middleware(Arc::new(DefersAndCancels(token.clone())))
        .middleware(chunks.clone())
        .build()
        .expect("build");

    let outcome = chat
        .run_with_options(
            "hi",
            RunOptions::new()
                .cancellation(token)
                .control(RunControl::new()),
        )
        .await
        .expect("aborts are Ok");

    assert_eq!(
        outcome.finish_reason,
        FinishReason::Aborted(AbortReason::Cancelled)
    );
    let results = tool_results(&outcome.new_messages);
    let ids: Vec<&str> = results.iter().map(|(id, _)| id.as_str()).collect();
    assert_eq!(ids, ["toolu_q", "toolu_d", "toolu_p"]);
    assert_eq!(text(&results[0].1), "done");
    assert_not_run(&results[1].1, "cancelled by caller");
    assert_not_run(&results[2].1, "cancelled by caller");
    assert_eq!(chunks.results(), results);
    assert!(chunks.marked().is_empty());
    assert_eq!(chunks.closing_hooks(), 1);
    check_pairing(chat.messages()).unwrap();
}

/// The timeout passing while the run's cancellation waits for two
/// `Await` calls: the one that returned by then keeps what it returned,
/// marked cancelled, after its `after` hooks; the one still running is
/// let go of as stopped while it ran, with none.
#[tokio::test]
async fn timeout_during_the_cancel_wait_keeps_the_await_call_that_returned() {
    for route in [Route::Inline, Route::Task] {
        let token = CancellationToken::new();
        let timeout = Duration::from_millis(300);
        let chunks = Arc::new(ToolResultChunks::default());
        let mut fast = Saves::new(route, Duration::from_millis(20));
        fast.name = "fast";
        fast.cancel = Some(token.clone());
        let fast = Arc::new(fast);
        let mut slow = Saves::new(route, Duration::from_secs(60));
        slow.name = "slow";
        let slow = Arc::new(slow);
        let model = ScriptedModel::new([calls(&[("toolu_s", "slow"), ("toolu_f", "fast")])]);
        let mut chat = Conversation::builder(model)
            .tool_dyn(slow.clone())
            .tool_dyn(fast.clone())
            .tool_concurrency(2)
            .middleware(chunks.clone())
            .build()
            .expect("build");

        let outcome = tokio::time::timeout(
            Duration::from_secs(10),
            chat.run_with_options("hi", route.options().cancellation(token).timeout(timeout)),
        )
        .await
        .expect("the timeout ends the wait")
        .expect("aborts are Ok");

        assert_eq!(
            outcome.finish_reason,
            FinishReason::Aborted(AbortReason::Timeout(timeout)),
            "{route:?}"
        );
        assert!(fast.finished() && !slow.finished(), "{route:?}");
        let results = tool_results(&outcome.new_messages);
        let ids: Vec<&str> = results.iter().map(|(id, _)| id.as_str()).collect();
        assert_eq!(ids, ["toolu_s", "toolu_f"], "{route:?}");
        assert_aborted_while_running(&results[0].1, &AbortReason::Timeout(timeout).to_string());
        assert_eq!(text(&results[1].1), "saved", "{route:?}");
        assert_eq!(chunks.results(), results, "{route:?}");
        assert_eq!(chunks.marked(), ["toolu_f"], "{route:?}");
        assert_eq!(chunks.after_ids(), ["toolu_f"], "{route:?}");
        assert_eq!(chunks.closing_hooks(), 1, "{route:?}");
        check_pairing(chat.messages()).unwrap();
    }
}

/// One call at a time: an `Await` call still waiting for its turn when
/// the running one cancels the run is never invoked; only running
/// calls are waited for.
#[tokio::test]
async fn run_cancel_does_not_start_a_queued_await_call() {
    for route in [Route::Inline, Route::Task] {
        let token = CancellationToken::new();
        let chunks = Arc::new(ToolResultChunks::default());
        let mut first = Saves::new(route, Duration::from_millis(20));
        first.name = "first";
        first.cancel = Some(token.clone());
        let first = Arc::new(first);
        let mut second = Saves::new(route, Duration::from_millis(20));
        second.name = "second";
        let second = Arc::new(second);
        let model = ScriptedModel::new([calls(&[("toolu_1", "first"), ("toolu_2", "second")])]);
        let mut chat = Conversation::builder(model)
            .tool_dyn(first.clone())
            .tool_dyn(second.clone())
            .tool_concurrency(1)
            .middleware(chunks.clone())
            .build()
            .expect("build");

        let outcome = tokio::time::timeout(
            Duration::from_secs(10),
            chat.run_with_options("hi", route.options().cancellation(token)),
        )
        .await
        .expect("the run ends once the awaited call returns")
        .expect("aborts are Ok");

        assert_eq!(
            outcome.finish_reason,
            FinishReason::Aborted(AbortReason::Cancelled),
            "{route:?}"
        );
        assert_eq!(second.calls.load(Ordering::SeqCst), 0, "{route:?}");
        let results = tool_results(&outcome.new_messages);
        assert_eq!(text(&results[0].1), "saved", "{route:?}");
        assert_not_run(&results[1].1, "cancelled by caller");
        assert_eq!(chunks.marked(), ["toolu_1"], "{route:?}");
        assert_eq!(chunks.closing_hooks(), 1, "{route:?}");
        check_pairing(chat.messages()).unwrap();
    }
}

/// Defers `toolu_d`; gates do not run again on resume.
struct DefersD;

#[async_trait]
impl ChatMiddleware for DefersD {
    async fn on_before_tool_call(&self, call: &ToolCallInfo, _: &Value) -> ToolDecision {
        if call.call_id == "toolu_d" {
            ToolDecision::Defer {
                reason: "needs approval".into(),
            }
        } else {
            ToolDecision::Continue
        }
    }
}

/// Resuming a suspension: an approved `Await` call that cancels the
/// resumed run is waited for and keeps what it returned, marked
/// cancelled, after its `after` hooks.
#[tokio::test]
async fn resumed_await_call_is_waited_for_when_the_run_is_cancelled() {
    for route in [Route::Inline, Route::Task] {
        let token = CancellationToken::new();
        let chunks = Arc::new(ToolResultChunks::default());
        let mut saves = Saves::new(route, Duration::from_millis(30));
        saves.cancel = Some(token.clone());
        let saves = Arc::new(saves);
        let model = ScriptedModel::new([calls(&[("toolu_d", "saves")])]);
        let mut chat = Conversation::builder(model)
            .tool_dyn(saves.clone())
            .middleware(Arc::new(DefersD))
            .middleware(chunks.clone())
            .build()
            .expect("build");

        let first = chat
            .run_with_options("hi", route.options())
            .await
            .expect("suspends");
        assert_eq!(first.finish_reason, FinishReason::Suspended, "{route:?}");

        let outcome = tokio::time::timeout(
            Duration::from_secs(10),
            chat.resume_with_options(
                [("toolu_d".into(), ResumeDecision::Approve)],
                route.options().cancellation(token),
            ),
        )
        .await
        .expect("the run ends once the awaited call returns")
        .expect("aborts are Ok");

        assert_eq!(
            outcome.finish_reason,
            FinishReason::Aborted(AbortReason::Cancelled),
            "{route:?}"
        );
        assert!(saves.finished(), "{route:?}");
        let results = tool_results(chat.messages());
        assert_eq!(results.len(), 1, "{route:?}");
        assert_eq!(text(&results[0].1), "saved", "{route:?}");
        assert_eq!(chunks.marked(), ["toolu_d"], "{route:?}");
        assert_eq!(chunks.after_ids(), ["toolu_d"], "{route:?}");
        assert_eq!(chunks.closing_hooks(), 2, "{route:?}");
        check_pairing(chat.messages()).unwrap();
    }
}

/// Resuming a suspension: `cancel_tool` on an approved `Await` call
/// stops only that call. The tool keeps working after its token fires,
/// and what it returned is recorded, marked cancelled. The run goes on
/// to its next turn, the `after` hook runs once, and the resumed run
/// closes once.
#[tokio::test]
async fn resumed_await_call_stopped_by_cancel_tool_records_what_it_returned() {
    for route in [Route::Inline, Route::Task] {
        let control = RunControl::new();
        let chunks = Arc::new(ToolResultChunks::default());
        let saves = Arc::new(Saves::new(route, Duration::from_millis(30)));
        let model = ScriptedModel::new([calls(&[("toolu_d", "saves")]), end_turn()]);
        let mut chat = Conversation::builder(model)
            .tool_dyn(saves.clone())
            .middleware(Arc::new(DefersD))
            .middleware(chunks.clone())
            .build()
            .expect("build");

        let first = chat
            .run_with_options("hi", RunOptions::new().control(control.clone()))
            .await
            .expect("suspends");
        assert_eq!(first.finish_reason, FinishReason::Suspended, "{route:?}");

        let canceller = {
            let (control, saves) = (control.clone(), saves.clone());
            tokio::spawn(async move {
                saves.started.notified().await;
                assert!(control.cancel_tool("toolu_d"));
            })
        };
        let outcome = tokio::time::timeout(
            Duration::from_secs(10),
            chat.resume_with_options(
                [("toolu_d".into(), ResumeDecision::Approve)],
                RunOptions::new().control(control.clone()),
            ),
        )
        .await
        .expect("the run ends once the awaited call returns")
        .expect("the run ends normally");
        tokio::time::timeout(Duration::from_secs(10), canceller)
            .await
            .expect("the canceller ends")
            .unwrap();

        assert_eq!(outcome.finish_reason, FinishReason::EndTurn, "{route:?}");
        assert!(saves.finished(), "{route:?}");
        let results = tool_results(chat.messages());
        assert_eq!(results.len(), 1, "{route:?}");
        assert!(!results[0].1.is_error, "{route:?}");
        assert_eq!(text(&results[0].1), "saved", "{route:?}");
        assert_eq!(chunks.results(), results, "{route:?}");
        assert_eq!(chunks.marked(), ["toolu_d"], "{route:?}");
        assert_eq!(chunks.after_hooks(), 1, "{route:?}");
        assert_eq!(chunks.closing_hooks(), 2, "{route:?}");
        check_pairing(chat.messages()).unwrap();
    }
}

/// An `Await` tool that panics while the run's cancellation waits for
/// it takes the run down, as any tool's panic does.
async fn run_cancel_wait_ends_in_a_panic(route: Route) {
    let token = CancellationToken::new();
    let mut saves = Saves::new(route, Duration::from_millis(20));
    saves.cancel = Some(token.clone());
    saves.panics = true;
    let model = ScriptedModel::new([calls(&[("toolu_a", "saves")]), end_turn()]);
    let mut chat = Conversation::builder(model)
        .tool_dyn(Arc::new(saves))
        .build()
        .expect("build");
    let run = chat.run_with_options("hi", route.options().cancellation(token));
    let ended = tokio::time::timeout(Duration::from_secs(10), run).await;
    panic!("the tool's panic should have taken the run down, got {ended:?}");
}

#[tokio::test]
#[should_panic(expected = "saves panicked")]
async fn awaited_panic_while_the_run_cancel_waits_reaches_the_run_inline() {
    run_cancel_wait_ends_in_a_panic(Route::Inline).await;
}

#[tokio::test]
#[should_panic(expected = "saves panicked")]
async fn awaited_panic_while_the_run_cancel_waits_reaches_the_run_in_its_own_task() {
    run_cancel_wait_ends_in_a_panic(Route::Task).await;
}
