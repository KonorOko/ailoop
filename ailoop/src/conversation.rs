use ailoop_core::{
    AssistantBlock, BackgroundConfig, CallState, CancellationToken, ChatMiddleware, ChatRequest,
    CompletionModel, EngineStop, FinishReason, Message, ProviderError, ReasoningEffort, Resume,
    ResumeDecision, ResumeError, RunConfig, RunControl, RunId, StreamChunk, Suspension, ToolChoice,
    ToolResultContent, ToolTag, Usage, UserBlock,
};
use ailoop_history::{ConversationSnapshot, History, HistoryBuilder};
use ailoop_prompts::{Prompt, PromptSection};
use ailoop_tools::{ToolDyn, ToolRegistry, ToolRegistryError, UsageSink};
use futures::{Stream, StreamExt, stream::BoxStream};
use serde_json::Value;
use std::{
    collections::{HashMap, HashSet},
    path::Path,
    sync::Arc,
    time::Duration,
};

use crate::{
    engine::{ContextOptions, ResumeLedger, StoppedResultFn, StoppedResults, run_with_history},
    errors::{BuildError, EngineError, RunError},
    middleware::{
        ApprovalCallback, ApprovalMiddleware, ApprovalRequest, RequestDefaults,
        RequestDefaultsMiddleware, SystemPromptMiddleware, ToolPromptGroup, wrap_callback,
    },
};

/// Default token budget the internal [`History`] is configured
/// with when [`ConversationBuilder::history`] is **not** called.
///
/// Sized for a typical 200K-context Claude model with a real tokenizer
/// wired in (leaves ample headroom for tool definitions, system prompt
/// and the response). With the fallback
/// [`ailoop_core::CharTokenizer`] this corresponds to roughly 400 KB of
/// transcript before compaction kicks in.
///
/// Only the history's messages count against this budget. The default
/// bakes the headroom into the number itself; when overriding it, you
/// can instead set `max_tokens` to the model's context window and
/// express the headroom explicitly with
/// [`HistoryBuilder::reserved_tokens`].
///
/// Override via
/// [`ConversationBuilder::history`](ConversationBuilder::history)
/// when your model has a smaller window, when you want compaction to
/// fire earlier, or when you wire a non-default tokenizer / strategy.
pub const DEFAULT_HISTORY_MAX_TOKENS: usize = 100_000;

/// An agent loop bound to a single [`CompletionModel`], with history,
/// tool registry, and middleware chain configured up front. Construct
/// via [`Conversation::builder`].
///
/// Two entry points drive a turn: [`Conversation::run`] for one-shot
/// flows that materialise a [`RunOutcome`], and [`Conversation::stream`]
/// for code that wants to consume each [`StreamChunk`] as it lands.
/// Both extend the conversation's history with the run's `new_messages`
/// exactly once.
///
/// **Aborts are not errors.** [`RunConfig::cancellation`] firing,
/// [`RunConfig::timeout`] elapsing, [`RunConfig::max_iterations`]
/// being reached, and middleware/tool returning `Terminate` all
/// surface as `Ok(_)` carrying
/// [`FinishReason::Aborted`] — never as `Err(EngineError::_)`. Only
/// model / tool-registry / context errors produce an `Err`: a
/// [`RunError`] carrying the [`EngineError`] cause and the steps the
/// run completed before failing.
///
/// **Tool calls of one step have no guaranteed order.** Tool results
/// land in history in the order the model issued the calls, but the
/// calls themselves may run in another order, and with
/// [`ConversationBuilder::tool_concurrency`] calls to concurrency-safe
/// tools run at the same time. Tools and middlewares must not depend on
/// one call of a step finishing before another starts; see
/// [Tool calls within a step](ChatMiddleware#tool-calls-within-a-step).
pub struct Conversation<M: CompletionModel> {
    model: M,
    history: History,
    tools: ToolRegistry,
    middlewares: Vec<Arc<dyn ChatMiddleware>>,
    max_tokens: Option<u32>,
    max_iterations: Option<usize>,
    tool_concurrency: usize,
    background: BackgroundConfig,
    context_options: ContextOptions,
    stopped_result: Option<Arc<StoppedResultFn>>,
    /// The suspended run, while there is one: the history ends on its
    /// step's tool calls.
    suspension: Option<Suspension>,
}

/// Summary of a completed (or aborted) run, returned by
/// [`Conversation::run`].
///
/// `final_text` concatenates every [`AssistantBlock::Text`] of the last
/// assistant message in `new_messages` — what most callers think of as
/// "the answer". It is `None` when the run aborted before the assistant
/// produced any text, or when the last assistant message contains only
/// non-text blocks (`ToolCall`, `Reasoning`, `RedactedReasoning`).
#[derive(Debug)]
#[non_exhaustive]
pub struct RunOutcome {
    /// Identifier shared by every [`StreamChunk`] emitted during the
    /// run. Useful for cross-referencing logs from middlewares like
    /// [`JsonTracer`](crate::JsonTracer) (or `TracingMiddleware` when
    /// the `tracing` feature is on) with the outcome.
    pub run_id: RunId,
    /// How the run ended. Aborts (cancellation, timeout,
    /// `max_iterations`, hook/tool `Terminate`) surface as
    /// [`FinishReason::Aborted`](ailoop_core::FinishReason::Aborted) —
    /// they do **not** become `Err`.
    pub finish_reason: FinishReason,
    /// Token-level accounting summed across every step in the run,
    /// including provider cache fields when reported, plus the usage
    /// tools reported through
    /// [`ToolContext::report_usage`](crate::ToolContext::report_usage)
    /// (a [`SubAgentTool`](crate::SubAgentTool)'s child run,
    /// recursively) and what history compactions spent. Same value as
    /// `RunFinished.usage`.
    pub usage: Usage,
    /// Every [`Message`] the run added to history (assistant turns,
    /// `User { ToolResult }` user-role turns synthesised from tool
    /// replies, and any in-flight blocks preserved across an abort).
    pub new_messages: Vec<Message>,
    /// Concatenation of every [`AssistantBlock::Text`] in the last
    /// assistant message of `new_messages` — what most callers think
    /// of as "the answer". `None` when the run aborted before the
    /// assistant produced any text, or when the last assistant
    /// message contains only non-text blocks (`ToolCall`,
    /// `Reasoning`, `RedactedReasoning`).
    pub final_text: Option<String>,
}

/// Per-call overrides for a single [`Conversation::stream_with_options`]
/// or [`Conversation::run_with_options`] invocation.
///
/// Every field is `Option<T>`; `None` (the default) means "fall back to
/// the engine default for this run". `RunOptions::default()` is
/// therefore behaviourally identical to calling [`Conversation::stream`]
/// or [`Conversation::run`] directly.
///
/// `RunOptions` is deliberately narrower than [`ailoop_core::RunConfig`]:
/// `middlewares` and `system_prompt` are not exposed because the
/// [`Conversation`] composes them from the builder (RequestDefaults +
/// user middlewares + SystemPromptMiddleware + ApprovalMiddleware) and
/// allowing per-call overrides there would introduce ambiguous merge
/// semantics. Drop down to [`crate::advanced::run_chat`] if you need
/// engine-level control over the full [`ailoop_core::RunConfig`].
#[derive(Default, Clone)]
#[non_exhaustive]
pub struct RunOptions {
    /// Wall-clock deadline for this run. Same semantics as
    /// [`ailoop_core::RunConfig::timeout`]: the engine checks the
    /// deadline at every await boundary (the pre-run compaction, HTTP
    /// setup, SSE chunks, tool execution, retry backoff inside
    /// `RetryingModel`). On expiry the
    /// run aborts with [`ailoop_core::FinishReason::Aborted`] —
    /// **never** an `Err`. It can take up to 2 seconds longer to close,
    /// while the results an aborted step keeps go through their `after`
    /// hooks (see [`ChatMiddleware::on_after_tool_call_mut`]).
    pub timeout: Option<Duration>,
    /// External cancellation handle for this run. Calling `cancel()`
    /// from another task aborts the in-flight run at the next await
    /// boundary with the same persistence discipline as `timeout`, and
    /// the same up to 2 seconds longer to close.
    /// Pass `parent.child_token()` if you want to cancel one run
    /// without affecting siblings sharing the parent.
    pub cancellation: Option<CancellationToken>,
    /// Maximum number of provider turns before the engine aborts with
    /// [`ailoop_core::FinishReason::Aborted`] carrying
    /// [`ailoop_core::AbortReason::MaxIterations`] — **never** an `Err`;
    /// the partial turns are kept in history. Override per-run when a
    /// particular agentic task is known to be longer-running than the
    /// default would allow. This is a safety brake, not a budget; see
    /// [`RunConfig::max_iterations`].
    ///
    /// Precedence, highest first: this field >
    /// [`ConversationBuilder::max_iterations`] > the engine default
    /// ([`DEFAULT_MAX_ITERATIONS`](crate::DEFAULT_MAX_ITERATIONS), 25). `None` falls through to the builder default. The resolved
    /// value is what [`RunConfig::max_iterations`] carries.
    pub max_iterations: Option<usize>,
    /// Per-run `max_tokens` cap for every `ChatRequest` of this run.
    ///
    /// Precedence, highest first: a user middleware that rewrites
    /// `req.max_tokens` in `on_chat_request` > this field >
    /// [`ConversationBuilder::max_tokens`] > the engine default
    /// ([`DEFAULT_MAX_TOKENS`](crate::DEFAULT_MAX_TOKENS), 4096).
    /// `None` falls through to the builder default. The resolved value
    /// is what [`RunConfig::max_tokens`] carries, so `on_run_started`
    /// observers (e.g. [`JsonTracer`](crate::JsonTracer)) see the cap
    /// actually sent.
    pub max_tokens: Option<u32>,
    /// Caller-supplied id for the run. When `None`, the engine mints a
    /// fresh UUID v4. Set this when an outer system needs to correlate
    /// the run with its own trace id.
    pub run_id: Option<RunId>,
    /// Handle for controlling this run from outside while it is in
    /// flight: messages pushed on it are delivered between turns and
    /// end up in the conversation history like any other message of
    /// the run (unless the run fails with an error: then they are in
    /// the error's partial messages, not back in the queue), and
    /// `cancel_tool` stops one tool call while the run goes on. Same semantics as [`ailoop_core::RunConfig::control`];
    /// see [`RunControl`](crate::RunControl). The handle can outlive the
    /// run: what it did not deliver stays queued for the next one.
    pub control: Option<RunControl>,
    /// How this run handles tool calls moved to the background with
    /// [`RunControl::background_tool`]: the provisional result a moved
    /// call gets and the callback its real result goes to. Same
    /// semantics as [`ailoop_core::RunConfig::background`]. The callback
    /// is kept by each moved call's task, so it outlives the run.
    ///
    /// Precedence, highest first: this field >
    /// [`ConversationBuilder::background`] > [`BackgroundConfig::default`].
    /// `None` falls through to the builder default.
    pub background: Option<BackgroundConfig>,
    /// Run-scoped middlewares appended after the builder's chain
    /// (after `ApprovalMiddleware`). Internal: used by
    /// [`crate::SubAgentTool`] to install its wrap-up middleware for a
    /// single child run without touching the public ordering contract.
    pub(crate) extra_middlewares: Vec<Arc<dyn ChatMiddleware>>,
    /// Sink of an enclosing run that this run's spend rolls up into.
    /// Internal: set by [`crate::SubAgentTool`] so the child's usage
    /// lands in the parent's `RunFinished.usage`.
    pub(crate) usage_parent: Option<UsageSink>,
}

impl RunOptions {
    /// Fresh `RunOptions` with every field unset (equivalent to
    /// [`Default::default`]).
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the wall-clock deadline for this run. See
    /// [`Self::timeout`] for semantics, including the up to 2 seconds
    /// an aborted run can take to close.
    pub fn timeout(mut self, duration: Duration) -> Self {
        self.timeout = Some(duration);
        self
    }

    /// Wire an external cancellation token for this run. See
    /// [`Self::cancellation`] for semantics, including the up to 2
    /// seconds an aborted run can take to close.
    pub fn cancellation(mut self, token: CancellationToken) -> Self {
        self.cancellation = Some(token);
        self
    }

    /// Override [`ailoop_core::RunConfig::max_iterations`] for this
    /// run. See [`Self::max_iterations`] for semantics.
    pub fn max_iterations(mut self, n: usize) -> Self {
        self.max_iterations = Some(n);
        self
    }

    /// Override the `max_tokens` cap for this run, taking precedence
    /// over [`ConversationBuilder::max_tokens`]. See
    /// [`Self::max_tokens`] for the precedence contract.
    pub fn max_tokens(mut self, n: u32) -> Self {
        self.max_tokens = Some(n);
        self
    }

    /// Use `id` as the run identifier. See [`Self::run_id`] for
    /// semantics.
    pub fn run_id(mut self, id: RunId) -> Self {
        self.run_id = Some(id);
        self
    }

    /// Attach a [`RunControl`] to this run. See [`Self::control`] for
    /// semantics.
    pub fn control(mut self, control: RunControl) -> Self {
        self.control = Some(control);
        self
    }

    /// Set how this run handles calls moved to the background, in
    /// place of the builder default. See [`Self::background`] for
    /// semantics.
    pub fn background(mut self, background: BackgroundConfig) -> Self {
        self.background = Some(background);
        self
    }
}

impl<M> Conversation<M>
where
    M: CompletionModel,
    M::Error: ProviderError,
{
    /// Start a [`ConversationBuilder`] for `model`. Equivalent to
    /// [`ConversationBuilder::new(model)`](ConversationBuilder::new) and
    /// is the canonical entry point — most code should never call
    /// `ConversationBuilder::new` directly.
    pub fn builder(model: M) -> ConversationBuilder<M> {
        ConversationBuilder::new(model)
    }

    /// Read-only view of the conversation history. Useful for asserting
    /// in tests and for callers who want to inspect or persist the
    /// conversation state outside of [`Conversation::run`] /
    /// [`Conversation::stream`].
    pub fn messages(&self) -> &[Message] {
        self.history.messages()
    }

    /// Append a message to history without going through a run. Lets
    /// callers seed history (e.g. for resume scenarios or tests that
    /// need to overflow the compaction budget before issuing a real
    /// turn). Compaction is **not** triggered here — that happens on
    /// the next [`Conversation::run`] / [`Conversation::stream`] call.
    ///
    /// Do not use it while [`Self::suspension`] is set: the history then
    /// ends on tool calls whose results only a resume (or
    /// [`Self::abandon_suspension`]) may add.
    pub fn push_message(&mut self, message: Message) {
        self.history.add_message(message);
    }

    /// Append several messages to history without going through a run,
    /// in order. Same contract as [`Self::push_message`]: compaction
    /// waits for the next run.
    ///
    /// The main use is keeping the steps a failed run completed: a run
    /// that ends in `Err` rolls the history back, and
    /// [`RunError::partial_messages`] holds those steps. Every `tool_use`
    /// in them has its `tool_result`, so appending them after the
    /// rollback leaves a valid history:
    ///
    /// ```no_run
    /// # async fn demo<M>(chat: &mut ailoop::Conversation<M>)
    /// # where M: ailoop::CompletionModel, M::Error: ailoop::ProviderError {
    /// if let Err(err) = chat.run("migrate the database").await {
    ///     chat.extend_messages(err.partial_messages().iter().cloned());
    /// }
    /// # }
    /// ```
    pub fn extend_messages(&mut self, messages: impl IntoIterator<Item = Message>) {
        for message in messages {
            self.history.add_message(message);
        }
    }

    /// Persistable snapshot of this conversation's logical state:
    /// the message vector and the parallel pin mask. Pair with
    /// [`ConversationBuilder::from_snapshot`] to rebuild a
    /// `Conversation` after a restart — the model, tools, and
    /// middlewares must be re-supplied at resume time.
    pub fn snapshot(&self) -> ConversationSnapshot {
        ConversationSnapshot::new(
            self.history.messages().to_vec(),
            self.history.pinned().to_vec(),
        )
        .expect("history maintains messages.len() == pinned.len() invariant")
        .with_suspension(self.suspension.clone())
    }

    /// The suspended run, if a gate deferred a tool call
    /// ([`ToolDecision::Defer`](ailoop_core::ToolDecision::Defer)) and the
    /// run has not been resumed or abandoned yet. Its
    /// [`pending`](Suspension::pending) calls are the ones waiting for
    /// a decision. While it is set the history ends on that step's tool
    /// calls, and starting a new run fails with
    /// [`EngineError::Suspended`]. A snapshot carries it.
    pub fn suspension(&self) -> Option<&Suspension> {
        self.suspension.as_ref()
    }

    /// Close the suspended step without running anything: every call
    /// that has no result yet (deferred or waiting) gets an error
    /// result, the step's results are appended to the history as one
    /// user message, and the suspension is cleared. No model call is
    /// made; the next run starts as usual.
    ///
    /// By default that error result reads `"Tool not run: <reason>"`.
    /// [`ToolDyn::stopped_result`](ailoop_tools::ToolDyn::stopped_result)
    /// or [`ConversationBuilder::stopped_result`] change it; they
    /// receive [`EngineStop::AbandonedSuspension`] with `reason`. No
    /// `after` tool hook sees these results.
    pub fn abandon_suspension(&mut self, reason: &str) -> Result<(), ResumeError> {
        let suspension = self.suspension.take().ok_or(ResumeError::NotSuspended)?;
        let stopped = self.stopped_results();
        let why = EngineStop::AbandonedSuspension {
            reason: reason.to_string(),
        };
        let blocks = suspension
            .calls
            .into_iter()
            .map(|call| {
                let content = match call.state {
                    CallState::Answered { content } => content,
                    _ => stopped.result(&call.name, &why),
                };
                UserBlock::tool_result(call.call_id, content)
            })
            .collect();
        self.history.add_message(Message::User { blocks });
        Ok(())
    }

    /// Resume the suspended run with a decision for each deferred call,
    /// by `call_id`, and drive it to the end. See [`Self::resume_stream`].
    pub async fn resume(
        &mut self,
        decisions: impl IntoIterator<Item = (String, ResumeDecision)>,
    ) -> Result<RunOutcome, RunError<M::Error>> {
        self.resume_with_options(decisions, RunOptions::default())
            .await
    }

    /// Same as [`Self::resume`] with per-run [`RunOptions`].
    pub async fn resume_with_options(
        &mut self,
        decisions: impl IntoIterator<Item = (String, ResumeDecision)>,
        options: RunOptions,
    ) -> Result<RunOutcome, RunError<M::Error>> {
        let stream = self.resume_stream(decisions, options).await?;
        Self::outcome_of(stream).await
    }

    /// Resume the suspended run as a stream.
    ///
    /// `decisions` must name every deferred call of the suspension and
    /// nothing else; otherwise this fails with [`EngineError::Resume`]
    /// before anything runs, and the suspension is kept. The resumed run
    /// is a new run (its own [`RunId`]; `RunConfig::resumed_from` names
    /// the suspended one). It first finishes the suspended step, with no
    /// model call:
    ///
    /// - an approved call runs with the arguments stored in the
    ///   suspension, without its `before` hooks (they ran in the
    ///   suspended run), then its `after` hooks;
    /// - a denied call gets an error result reading `"Tool denied:
    ///   <reason>"` and goes through its `after` hooks;
    /// - an answered call ([`ResumeDecision::Answer`]) is not run: its
    ///   given result goes through its `after` hooks;
    /// - a call that was waiting goes through its gates as usual, and
    ///   may be deferred again, which suspends the new run (since that
    ///   step makes no request, an [`ApprovalRequest`](crate::ApprovalRequest)
    ///   for it carries no `messages`);
    /// - a call that already had its result keeps it and never runs
    ///   again.
    ///
    /// Then the step's results go to the model in one user message and
    /// the run goes on as usual. That first step counts as an iteration,
    /// and no pre-run compaction runs (the history ends on the suspended
    /// step's tool calls). If the resumed run ends in `Err` or its
    /// stream is dropped, the history is rolled back and the suspension
    /// is put back, updated so it can be resumed again without repeating
    /// anything (at most once):
    ///
    /// - every call of the step that got its result (it ran, was
    ///   denied, or went through its gates and ran) is
    ///   [`CallState::Answered`] with that result, as it came out of its
    ///   `after` hooks. Its [`StreamChunk::ToolResult`] may not have
    ///   come out if the stream was dropped before delivering it (in a
    ///   run that aborts, the step's chunks come out when its closing
    ///   ends), and the next resume does not emit it: read the result
    ///   from the suspension;
    /// - a call that was running when the run ended is `Answered` with an
    ///   error result that by default says it was interrupted and may
    ///   have partly completed
    ///   ([`ToolDyn::stopped_result`](ailoop_tools::ToolDyn::stopped_result)
    ///   or [`ConversationBuilder::stopped_result`] can replace that text,
    ///   for [`EngineStop::InterruptedOnResume`]);
    /// - a call that never started keeps its state: a deferred one still
    ///   needs a decision, a waiting one takes its gates again.
    ///
    /// The next resume's `decisions` name only the calls still deferred
    /// ([`Suspension::pending`]); naming an answered one fails with
    /// [`ResumeError::NotDeferred`].
    ///
    /// If the resumed run aborts (timeout, cancellation, `Terminate`),
    /// the step is closed instead: a call answered with
    /// [`ResumeDecision::Answer`] gets its given result, after its
    /// `after` hooks (see [`ChatMiddleware::on_after_tool_call_mut`] for
    /// their deadline), the other calls without a result are answered as
    /// not run, and the suspension is gone.
    ///
    /// The resumed run is a run like any other, configured by `options`
    /// alone: per-run state starts afresh, so `max_iterations` and
    /// per-run middleware budgets (`MaxToolCalls`, `AntiLoop`) count
    /// from zero, tools activated at runtime during the suspended run
    /// are inactive again, and a [`RunControl`](crate::RunControl) given
    /// to the suspended run reaches this one only if it is passed again
    /// in `options`.
    pub async fn resume_stream(
        &mut self,
        decisions: impl IntoIterator<Item = (String, ResumeDecision)>,
        options: RunOptions,
    ) -> Result<RunStream<'_, M>, RunError<M::Error>> {
        let suspension = self
            .suspension
            .clone()
            .ok_or(EngineError::Resume(ResumeError::NotSuspended))?;
        let resume = Resume::new(suspension, decisions).map_err(EngineError::Resume)?;
        Ok(self.start_run(None, options, Some(resume)))
    }

    /// Names of every tool currently active for this conversation.
    ///
    /// Useful for asserting in tests and for surfacing the effective tool
    /// set after `capabilities` filtering.
    pub fn active_tool_names(&self) -> Vec<String> {
        self.tools
            .active_tools()
            .map(|t| t.tool_definition().name)
            .collect()
    }

    /// Non-streaming convenience for one-question / one-answer flows
    /// (CLI tools, notebooks, batch evaluation). Drains the underlying
    /// [`Conversation::stream`] and materialises a [`RunOutcome`]
    /// summarising the run.
    ///
    /// `input` accepts anything that converts into a [`Message`]:
    /// - `&str` / `String` for the common plain-text kickoff;
    /// - a [`UserBlock`](ailoop_core::UserBlock) for an image- or
    ///   document-only turn (`chat.run(UserBlock::image(source))`);
    /// - `Vec<UserBlock>` or [`Message::user_with_blocks`] for a
    ///   multimodal turn that interleaves text, images, and documents
    ///   in a single user message;
    /// - a hand-built `Message::User { blocks }` for full control.
    ///
    /// The kickoff must be a [`Message::User`] semantically — passing
    /// a `Message::Assistant` is undefined at the engine level and
    /// trips a `debug_assert` in debug builds.
    ///
    /// Errors from the model, tools, or context management surface as
    /// `Err(RunError)`, exactly as they would on the streaming path. The
    /// [`RunError`] carries the [`EngineError`] cause and the steps the
    /// run completed before failing; the history is rolled back either
    /// way (see [`Self::stream`]).
    /// Aborted runs (timeout, cancellation, hook/tool `Terminate`) are
    /// **not** errors — they return `Ok(RunOutcome)` with
    /// `finish_reason = FinishReason::Aborted(_)`. The caller decides
    /// whether to treat that as success or failure.
    ///
    /// History is extended with the run's `new_messages` exactly once,
    /// the same way it is on the streaming path.
    pub async fn run(
        &mut self,
        input: impl Into<Message>,
    ) -> Result<RunOutcome, RunError<M::Error>> {
        self.run_with_options(input, RunOptions::default()).await
    }

    /// Same as [`Self::run`] but parameterised by a [`RunOptions`] so
    /// the caller can attach a per-run `timeout` / `cancellation`,
    /// override `max_iterations` / `max_tokens`, or supply a
    /// caller-minted [`RunId`] for cross-system correlation. The
    /// per-call options layer on top of any builder defaults; see
    /// [`RunOptions`] for the contract.
    ///
    /// `input` accepts the same forms as [`Self::run`] — `&str` /
    /// `String` for plain text, a [`UserBlock`](ailoop_core::UserBlock)
    /// or `Vec<UserBlock>` for multimodal, or a `Message::User { .. }`
    /// directly. The kickoff must resolve to a `Message::User`; a
    /// `Message::Assistant` trips a `debug_assert` in debug builds.
    pub async fn run_with_options(
        &mut self,
        input: impl Into<Message>,
        options: RunOptions,
    ) -> Result<RunOutcome, RunError<M::Error>> {
        let stream = self.stream_with_options(input, options).await?;
        Self::outcome_of(stream).await
    }

    /// Drive `stream` to its end and summarize the run.
    async fn outcome_of(mut stream: RunStream<'_, M>) -> Result<RunOutcome, RunError<M::Error>> {
        let mut finished: Option<(RunId, FinishReason, Usage, Vec<Message>)> = None;
        while let Some(chunk) = stream.next().await {
            if let StreamChunk::RunFinished {
                run_id,
                reason,
                usage,
                new_messages,
                ..
            } = chunk?
            {
                finished = Some((run_id, reason, usage, new_messages));
            }
        }

        let (run_id, finish_reason, usage, new_messages) =
            finished.expect("engine guarantees a RunFinished chunk before the stream terminates");

        let final_text = new_messages
            .iter()
            .rev()
            .find_map(|m| match m {
                Message::Assistant { blocks } => Some(blocks),
                _ => None,
            })
            .and_then(|blocks| {
                let mut buf = String::new();
                for b in blocks {
                    if let AssistantBlock::Text { text: t, .. } = b {
                        buf.push_str(t);
                    }
                }
                if buf.is_empty() { None } else { Some(buf) }
            });

        Ok(RunOutcome {
            run_id,
            finish_reason,
            usage,
            new_messages,
            final_text,
        })
    }

    /// Drive a turn and yield each [`StreamChunk`] as it lands — for
    /// callers that want to render tokens, observe tool calls, or
    /// thread events through their own UI as the run unfolds.
    ///
    /// `input` accepts anything that converts into a [`Message`]:
    /// - `&str` / `String` for the common plain-text kickoff;
    /// - a [`UserBlock`](ailoop_core::UserBlock) for an image- or
    ///   document-only turn (`chat.stream(UserBlock::image(source))`);
    /// - `Vec<UserBlock>` or [`Message::user_with_blocks`] for a
    ///   multimodal turn that interleaves text, images, and documents
    ///   in a single user message;
    /// - a hand-built `Message::User { blocks }` for full control.
    ///
    /// The kickoff must be a [`Message::User`] semantically — passing
    /// a `Message::Assistant` is undefined at the engine level and
    /// trips a `debug_assert` in debug builds.
    ///
    /// The returned [`RunStream`] always terminates with a
    /// [`StreamChunk::RunFinished`], whether the run completed
    /// normally or aborted (cancellation, timeout, or hook/tool
    /// `Terminate`). Aborts surface as `RunFinished` carrying
    /// [`FinishReason::Aborted`] — they are never `Err`. The same
    /// failure surface as [`Conversation::run`] applies otherwise:
    /// model, tool-registry, and context errors yield
    /// `Err(RunError)`.
    ///
    /// History is extended with the run's `new_messages` exactly once,
    /// keyed off the terminal `RunFinished` chunk — pair this with
    /// [`Conversation::messages`] only after the stream has
    /// fully drained.
    ///
    /// The run starts when the stream is first polled: the kickoff is
    /// already in the history, then come
    /// [`on_run_started`](ChatMiddleware::on_run_started) and
    /// [`StreamChunk::RunStarted`], and then, before the first step,
    /// the pre-run compaction ([`History::compact_if_needed`]). If it
    /// compacts, a [`StreamChunk::HistoryCompacted`] follows `RunStarted`.
    /// Compactions during the run
    /// ([`ConversationBuilder::compact_between_iterations`],
    /// [`ConversationBuilder::recover_from_context_overflow`]) are
    /// reported the same way, in stream order.
    ///
    /// The pre-run compaction is part of the run: the run's `timeout`
    /// and `cancellation` interrupt it, and the run then ends in an
    /// aborted `RunFinished` with the kickoff still in the history and
    /// no message lost. If it fails, the failure arrives as an `Err` in
    /// the stream, after `RunStarted`, and fires
    /// [`on_run_error`](ChatMiddleware::on_run_error); the kickoff stays
    /// in the history. The future returned by this method only fails when
    /// the conversation is suspended.
    ///
    /// The history is updated in place while the run proceeds and
    /// committed on `RunFinished`. If the run ends in `Err`, or the
    /// stream is dropped before `RunFinished`, the history is rolled
    /// back to its state right after the kickoff was added (and the
    /// pre-run compaction, if any, finished: a summary already paid for
    /// is kept). On `Err`, the steps the run
    /// completed before failing travel in
    /// [`RunError::partial_messages`]; append them with
    /// [`Self::extend_messages`] to keep them.
    pub async fn stream(
        &mut self,
        input: impl Into<Message>,
    ) -> Result<RunStream<'_, M>, RunError<M::Error>> {
        self.stream_with_options(input, RunOptions::default()).await
    }

    /// Same as [`Self::stream`] but parameterised by a [`RunOptions`]
    /// so the caller can attach a per-run `timeout` / `cancellation`,
    /// override `max_iterations` / `max_tokens`, or supply a
    /// caller-minted [`RunId`]. The cancellation race lives inside the
    /// engine's `select!`, so it interrupts every await — including the
    /// pre-run compaction and the backoff sleeps inside `RetryingModel`.
    /// See [`RunOptions`] for the per-field contract.
    ///
    /// `input` accepts the same forms as [`Self::stream`] — `&str` /
    /// `String` for plain text, a [`UserBlock`](ailoop_core::UserBlock)
    /// or `Vec<UserBlock>` for multimodal, or a `Message::User { .. }`
    /// directly. The kickoff must resolve to a `Message::User`; a
    /// `Message::Assistant` trips a `debug_assert` in debug builds.
    pub async fn stream_with_options(
        &mut self,
        input: impl Into<Message>,
        options: RunOptions,
    ) -> Result<RunStream<'_, M>, RunError<M::Error>> {
        if self.suspension.is_some() {
            return Err(EngineError::Suspended.into());
        }
        let msg: Message = input.into();
        debug_assert!(
            matches!(msg, Message::User { .. }),
            "Conversation kickoff must be a Message::User; got {msg:?}"
        );
        Ok(self.start_run(Some(msg), options, None))
    }

    /// The texts for the calls of a suspended step that the engine does
    /// not run or finish, from this conversation's tools and fallback.
    fn stopped_results(&self) -> StoppedResults {
        StoppedResults::new(self.tools.catalog_arc(), self.stopped_result.clone())
    }

    /// Start a run: from `kickoff` (added to the history here; the
    /// engine runs the pre-run compaction), or resuming the suspension
    /// in `resume`.
    fn start_run(
        &mut self,
        kickoff: Option<Message>,
        options: RunOptions,
        resume: Option<Resume>,
    ) -> RunStream<'_, M> {
        if let Some(msg) = kickoff {
            self.history.add_message(msg);
        }

        let mut config = RunConfig::default();
        config.middlewares = self.middlewares.clone();
        config.middlewares.extend(options.extra_middlewares);
        config.run_id = Some(options.run_id.unwrap_or_default());
        config.timeout = options.timeout;
        config.cancellation = options.cancellation;
        config.control = options.control;
        config.background = options
            .background
            .unwrap_or_else(|| self.background.clone());
        config.tool_concurrency = self.tool_concurrency;
        config.stopped_result = self.stopped_result.clone();
        // A resumed run takes the suspension; the stream puts it back if
        // the run fails or is dropped, since the history is rolled back.
        let restore = resume.as_ref().map(|r| r.suspension.clone());
        let resumed = resume
            .as_ref()
            .map(|_| (ResumeLedger::default(), self.stopped_results()));
        config.resume = resume;
        self.suspension = None;
        if let Some(n) = options.max_iterations.or(self.max_iterations) {
            config.max_iterations = n;
        }
        if let Some(n) = options.max_tokens.or(self.max_tokens) {
            config.max_tokens = n;
        }

        let inner = run_with_history(
            &self.model,
            &mut self.history,
            &self.tools,
            config,
            self.context_options,
            M::Error::is_context_overflow,
            options.usage_parent,
            resumed.as_ref().map(|(ledger, _)| ledger.clone()),
        );

        RunStream {
            inner,
            suspension: &mut self.suspension,
            restore,
            resumed,
            pending: None,
            done: false,
        }
    }
}

struct ApprovalSpec {
    callback: ApprovalCallback,
    tags: Option<Vec<ToolTag>>,
}

/// Configuration builder for a [`Conversation`]. Returned by
/// [`Conversation::builder`].
///
/// Each method consumes `self` and returns the builder so calls chain.
/// Errors encountered during configuration (a tool that fails to
/// register, a prompt file that fails to load) are accumulated and
/// surfaced when [`build`](Self::build) is called.
///
/// Tools register via [`tool`](Self::tool) (compile-time-known type)
/// or [`tool_dyn`](Self::tool_dyn) (runtime-discovered). Gating
/// happens via [`capabilities`](Self::capabilities) (tag
/// allow-list) and [`approval`](Self::approval) /
/// [`approval_for_tags`](Self::approval_for_tags) /
/// [`approval_for_all`](Self::approval_for_all)
/// (per-call human-in-the-loop). Per-request controls (
/// [`temperature`](Self::temperature), [`max_tokens`](Self::max_tokens),
/// etc.) are applied as floors — see [`build`](Self::build) for the
/// middleware-insertion-order contract.
pub struct ConversationBuilder<M: CompletionModel> {
    model: M,
    prompt: Prompt,
    history: HistoryBuilder,
    seeded_history: Option<(Vec<Message>, Vec<bool>)>,
    seeded_suspension: Option<Suspension>,
    tools: ToolRegistry,
    tool_prompts: Vec<ToolPromptGroup>,
    middlewares: Vec<Arc<dyn ChatMiddleware>>,
    capabilities: Option<Vec<ToolTag>>,
    initial_active: Option<Vec<String>>,
    approval: Option<ApprovalSpec>,
    request_defaults: RequestDefaults,
    max_tokens: Option<u32>,
    max_iterations: Option<usize>,
    tool_concurrency: usize,
    background: BackgroundConfig,
    context_options: ContextOptions,
    stopped_result: Option<Arc<StoppedResultFn>>,
    errors: Vec<BuildError>,
}

impl<M: CompletionModel> ConversationBuilder<M> {
    /// Construct a fresh builder for `model`. Equivalent to
    /// [`Conversation::builder(model)`](Conversation::builder); prefer
    /// the latter as the canonical entry point.
    pub fn new(model: M) -> Self {
        let history = History::builder(DEFAULT_HISTORY_MAX_TOKENS);
        let tools = ToolRegistry::new();
        let tool_prompts: Vec<ToolPromptGroup> = Vec::new();
        let prompt = Prompt::new();

        Self {
            model,
            prompt,
            tool_prompts,
            history,
            seeded_history: None,
            seeded_suspension: None,
            tools,
            middlewares: vec![],
            capabilities: None,
            initial_active: None,
            approval: None,
            request_defaults: RequestDefaults::default(),
            max_tokens: None,
            max_iterations: None,
            tool_concurrency: 1,
            background: BackgroundConfig::default(),
            context_options: ContextOptions {
                compact_between_iterations: false,
                recover_from_overflow: true,
            },
            stopped_result: None,
            errors: vec![],
        }
    }

    /// Build a fresh `ConversationBuilder` whose history is seeded
    /// from a previously captured [`ConversationSnapshot`]. Tools and
    /// middlewares must be re-registered through the usual builder
    /// methods before `build()` — the snapshot intentionally carries
    /// only the message vector and pin mask.
    ///
    /// The snapshot's invariants (length match, supported version)
    /// are enforced when the snapshot is constructed or deserialized,
    /// so this constructor is infallible.
    ///
    /// Compose with [`history`](Self::history) if you want
    /// the resumed conversation to use a different budget, reserve,
    /// tokenizer or strategy than the default — the seeded messages and pin mask
    /// are preserved regardless of call order.
    pub fn from_snapshot(model: M, snapshot: ConversationSnapshot) -> Self {
        let mut builder = Self::new(model);
        builder.seeded_history = Some((snapshot.messages, snapshot.pinned));
        builder.seeded_suspension = snapshot.suspension;
        builder
    }

    /// Register a tool whose type is known at compile time. The
    /// `#[ailoop_tool]` macro lowers a plain Rust function into a
    /// `T: Tool` that is also `T: ToolDyn` and slots in here.
    /// For runtime-discovered tools (MCP servers, plugin loaders),
    /// use [`tool_dyn`](Self::tool_dyn) instead.
    ///
    /// A failing registration (duplicate tool name) is captured and
    /// surfaced from [`build`](Self::build).
    pub fn tool<T>(mut self, tool: T) -> Self
    where
        T: ToolDyn + 'static,
    {
        if let Err(e) = self.tools.register(Arc::new(tool)) {
            self.errors.push(e.into());
        }
        self
    }

    /// Register a tool whose name is not known at compile time. Useful
    /// for runtime-discovered tools (MCP servers, plugin loaders,
    /// configuration-driven tool sets) where the concrete type is
    /// erased behind `Arc<dyn ToolDyn>`. The static counterpart
    /// [`tool`](Self::tool) only accepts `Sized` values, so it cannot
    /// take a trait object directly.
    pub fn tool_dyn(mut self, tool: Arc<dyn ToolDyn>) -> Self {
        if let Err(e) = self.tools.register(tool) {
            self.errors.push(e.into());
        }
        self
    }

    /// Register a tool plus a [`PromptSection`] read from disk that is
    /// appended to the system prompt only when the tool is included in
    /// a given [`ChatRequest`]. Useful for tool-specific usage hints
    /// that should not leak into runs that don't expose the tool.
    ///
    /// **Sync I/O at builder time.** The file is read with
    /// [`std::fs::read_to_string`] when this method is called (not
    /// when [`build`](Self::build) runs); failures land in the same
    /// error queue as registration failures and surface from
    /// [`build`](Self::build). Run the builder off the async runtime
    /// (e.g. inside `tokio::task::spawn_blocking`) if your prompt
    /// files are large or live on a slow filesystem.
    ///
    /// **Sharing a guide across tools.** This method is the 1:1
    /// sugar — one tool, one file. When several tools share the same
    /// guide (e.g. an `excel_*` family pointing at one Excel cheat
    /// sheet), use
    /// [`tools_with_prompt_file`](Self::tools_with_prompt_file)
    /// instead: it reads the file once and emits the section a single
    /// time per turn no matter how many of the grouped tools are
    /// active, whereas calling `tool_with_prompt_file` once per tool
    /// duplicates the section in the system prompt.
    pub fn tool_with_prompt_file<T>(mut self, tool: T, prompt_path: impl AsRef<Path>) -> Self
    where
        T: ToolDyn + 'static,
    {
        let arc_tool = Arc::new(tool);
        let name = arc_tool.name().to_string();

        match PromptSection::from_file(prompt_path) {
            Ok(section) => {
                let mut tools = HashSet::new();
                tools.insert(name);
                self.tool_prompts.push(ToolPromptGroup { tools, section });
            }

            Err(e) => self.errors.push(e.into()),
        }

        if let Err(e) = self.tools.register(arc_tool) {
            self.errors.push(e.into());
        }

        self
    }

    /// Associate a single [`PromptSection`] read from disk with a
    /// *group* of tool names. The section is appended to the system
    /// prompt at most once per turn when at least one tool in the
    /// group is active in the request — solving the duplication that
    /// arises if you call [`tool_with_prompt_file`](Self::tool_with_prompt_file)
    /// once per tool with the same path.
    ///
    /// **Registration is separate.** Unlike `tool_with_prompt_file`,
    /// this method does *not* register the tools — pair it with the
    /// usual [`tool`](Self::tool) / [`tool_dyn`](Self::tool_dyn) calls.
    /// The contract is "associate a guide with a group of tools you
    /// are also registering", not "register them".
    ///
    /// **Render order** follows the order in which groups are added to
    /// the builder, not the order of tools in the request. If you
    /// register group `G1` before group `G2`, `G1`'s section appears
    /// first in the rendered system prompt.
    ///
    /// **Sync I/O at builder time.** Same caveats as
    /// [`tool_with_prompt_file`](Self::tool_with_prompt_file): the
    /// file is read once with [`std::fs::read_to_string`] when this
    /// method is called and any error is queued for
    /// [`build`](Self::build).
    ///
    /// Passing an empty `names` iterator queues a
    /// [`BuildError::EmptyToolGroup`](crate::BuildError::EmptyToolGroup)
    /// — a group with no tools could never fire, so the builder
    /// refuses it rather than silently dropping the section.
    pub fn tools_with_prompt_file<I, S, P>(mut self, names: I, prompt_path: P) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
        P: AsRef<Path>,
    {
        let tools: HashSet<String> = names.into_iter().map(Into::into).collect();

        if tools.is_empty() {
            self.errors.push(BuildError::EmptyToolGroup);
            return self;
        }

        match PromptSection::from_file(prompt_path) {
            Ok(section) => {
                self.tool_prompts.push(ToolPromptGroup { tools, section });
            }
            Err(e) => self.errors.push(e.into()),
        }

        self
    }

    /// Append a [`ChatMiddleware`] to the chain. Middlewares run in
    /// registration order at every hook point; user-supplied
    /// middlewares run *after* the internal request-defaults
    /// middleware inserted by [`build`](Self::build), so a user
    /// override of a per-request control unconditionally wins over a
    /// builder default.
    pub fn middleware(mut self, middleware: Arc<dyn ChatMiddleware>) -> Self {
        self.middlewares.push(middleware);
        self
    }

    /// Configure the internal [`History`] that owns the
    /// conversation's message vector and drives compaction. Replaces
    /// the [default][DEFAULT_HISTORY_MAX_TOKENS] (`100_000` tokens with
    /// the fallback [`ailoop_core::CharTokenizer`]) — call this whenever you need a
    /// different budget, a
    /// [reserve](HistoryBuilder::reserved_tokens) for the system prompt,
    /// tool schemas and output, a real tokenizer for accurate sizing, a custom
    /// [`CompactionStrategy`](ailoop_history::CompactionStrategy)
    /// (e.g. [`SummarizeStrategy`](ailoop_history::SummarizeStrategy)),
    /// or a non-default `preserve_n_last`.
    ///
    /// ```ignore
    /// Conversation::builder(model)
    ///     .history(
    ///         History::builder(200_000)
    ///             .reserved_tokens(20_000)
    ///             .tokenizer(Box::new(my_tokenizer)),
    ///     )
    ///     .build()?;
    /// ```
    ///
    /// Composes with [`from_snapshot`](Self::from_snapshot): the
    /// seeded message vector and pin mask are preserved regardless of
    /// call order, only the budget / reserve / tokenizer / strategy /
    /// `preserve_n_last` come from this builder. Successive calls
    /// overwrite each other.
    pub fn history(mut self, history: HistoryBuilder) -> Self {
        self.history = history;
        self
    }

    /// Check the history budget before **every** model call of a run,
    /// not only before the first one. Default: `false`.
    ///
    /// Without it, compaction runs once per run, after
    /// [`StreamChunk::RunStarted`] and before the first step (never on
    /// [`Conversation::resume_stream`]). With or without it, that
    /// pre-run compaction runs and a failure in it ends the run. A run
    /// that loops through many tool calls then grows its context with
    /// every tool result until the provider rejects it. With it, before
    /// each call after the first, the engine runs
    /// [`History::compact_if_needed`] on the live history. When that
    /// compacts, a [`StreamChunk::HistoryCompacted`] carrying the run's
    /// [`RunId`] is emitted before the next [`StreamChunk::StepStarted`].
    ///
    /// The built-in strategies only cut at a user message that is not a
    /// tool result, which inside a run means the run's own kickoff. So
    /// mid-run compaction reclaims earlier turns and never splits the
    /// run's tool_use / tool_result pairs, but it cannot shrink the run
    /// itself. If a compaction leaves the history over budget, or does
    /// not reduce it at all, the engine stops checking for the rest of
    /// the run instead of repeating the work every iteration.
    /// [`CompactionError::NotEnoughHistory`](ailoop_history::CompactionError::NotEnoughHistory)
    /// is ignored here, because compacting mid-run is best-effort;
    /// [`recover_from_context_overflow`](Self::recover_from_context_overflow)
    /// is the safety net.
    ///
    /// Off by default because each compaction has a cost: with
    /// [`SummarizeStrategy`](ailoop_history::SummarizeStrategy) it is an
    /// extra model call.
    pub fn compact_between_iterations(mut self, enabled: bool) -> Self {
        self.context_options.compact_between_iterations = enabled;
        self
    }

    /// Recover when the provider rejects a request because the prompt
    /// exceeds the context window. Default: `true`.
    ///
    /// When a model call fails with an error whose
    /// [`ProviderError::is_context_overflow`] is `true` (the token
    /// estimate said the prompt fits, the provider disagreed), the
    /// engine forces a compaction ([`History::force_compact`]), emits
    /// [`StreamChunk::HistoryCompacted`], and reissues the request
    /// once. Every middleware's `on_chat_request` runs again for the
    /// same step. At most one retry happens per model call. If the
    /// retry overflows too, or the compaction cannot shrink the
    /// history, the run fails with [`EngineError::ContextOverflow`] and
    /// the history is rolled back to its state when the run started.
    ///
    /// Only errors returned when opening the stream are recovered
    /// (both supported providers report overflow that way); an error
    /// in the middle of a stream is not retried.
    ///
    /// With `false`, an overflow surfaces as [`EngineError::Model`], as
    /// in earlier releases.
    pub fn recover_from_context_overflow(mut self, enabled: bool) -> Self {
        self.context_options.recover_from_overflow = enabled;
        self
    }

    /// Keep only the tools whose declared tags overlap with
    /// `capabilities`. Applied at `build()` time, so call order
    /// relative to `tool(...)` does not matter.
    ///
    /// **Default-deny.** Every other tool is removed from the
    /// conversation, not just hidden: the model cannot call it by name,
    /// [`initial_active_tools`](Self::initial_active_tools) cannot list
    /// it, and a handler cannot activate it with
    /// [`ToolContext::tools`](ailoop_tools::ToolContext::tools)
    /// (`activate` returns `NotFound`, and `list_all` does not show it).
    /// Tools with no declared tags are removed under any `capabilities`
    /// filter — capability mode treats unknown tools as unknown risk.
    /// If you call this with an empty slice the result is *no* tools.
    ///
    /// Successive calls overwrite the previous filter.
    pub fn capabilities(mut self, capabilities: &[ToolTag]) -> Self {
        self.capabilities = Some(capabilities.to_vec());
        self
    }

    /// Restrict the *initial* active set to the named tools, by exact
    /// wire name. Other registered tools stay in the catalog (so a
    /// handler can flip them on via
    /// [`ToolContext::tools`](ailoop_tools::ToolContext::tools)) but
    /// are not sent to the model on the first turn, and the model
    /// cannot call them until they are activated: a call to an
    /// inactive tool gets a "not found" error result and the run goes
    /// on.
    ///
    /// This is the entry point for the deferred-tools pattern: register
    /// every tool the agent might ever need, expose only a meta-tool
    /// like `search_tools` initially, and let the model expand the
    /// active set on demand.
    ///
    /// Applied at `build()` time *after* [`capabilities`](Self::capabilities),
    /// so `initial_active_tools` operates on the capability-filtered
    /// set — names not in the filtered catalog are silently ignored.
    /// Successive calls overwrite the previous list.
    pub fn initial_active_tools<I, S>(mut self, names: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.initial_active = Some(names.into_iter().map(Into::into).collect());
        self
    }

    /// Run `callback` before every Destructive or WritesFiles tool call;
    /// the callback's [`ToolDecision`] is forwarded to the engine.
    ///
    /// The callback receives an [`ApprovalRequest`]: the tool name,
    /// args and tags, the run and step ids, and the messages sent to the
    /// model on that step (so a verifier can check the call against
    /// what the user asked for). See [`ApprovalRequest`] for the
    /// model-based verifier pattern.
    ///
    /// Tool name resolution happens at `build()` time over the **whole
    /// registered catalog**, not just the initial active set. Tools that
    /// start deferred (via [`initial_active_tools`](Self::initial_active_tools))
    /// are still gated if a handler activates them mid-run with
    /// [`ToolContext::tools`](ailoop_tools::ToolContext::tools). Tools
    /// removed by [`capabilities`](Self::capabilities) can
    /// never run, so they never reach it. Untagged tools never trigger
    /// the callback.
    ///
    /// [`ToolDecision`]: ailoop_core::ToolDecision
    pub fn approval<F, Fut>(self, callback: F) -> Self
    where
        F: Fn(ApprovalRequest) -> Fut + Send + Sync + 'static,
        Fut: std::future::Future<Output = ailoop_core::ToolDecision> + Send + 'static,
    {
        self.approval_for_tags(&[ToolTag::Destructive, ToolTag::WritesFiles], callback)
    }

    /// Same as [`approval`](Self::approval) but with a custom
    /// tag set. The callback fires for tool calls whose declared tags
    /// overlap with `tags`. Pass an empty slice to disable the gate.
    ///
    /// As with [`approval`](Self::approval), the gated set is
    /// resolved over every registered tool, so deferred tools activated
    /// at runtime are covered too.
    pub fn approval_for_tags<F, Fut>(mut self, tags: &[ToolTag], callback: F) -> Self
    where
        F: Fn(ApprovalRequest) -> Fut + Send + Sync + 'static,
        Fut: std::future::Future<Output = ailoop_core::ToolDecision> + Send + 'static,
    {
        self.approval = Some(ApprovalSpec {
            callback: wrap_callback(callback),
            tags: Some(tags.to_vec()),
        });
        self
    }

    /// Run `callback` before every tool call (untagged or otherwise).
    /// Useful for `Conversation::run` flows where every action is
    /// surfaced to the human.
    pub fn approval_for_all<F, Fut>(mut self, callback: F) -> Self
    where
        F: Fn(ApprovalRequest) -> Fut + Send + Sync + 'static,
        Fut: std::future::Future<Output = ailoop_core::ToolDecision> + Send + 'static,
    {
        self.approval = Some(ApprovalSpec {
            callback: wrap_callback(callback),
            tags: None,
        });
        self
    }

    /// Append `prompt` as an unnamed [`PromptSection`] to the system
    /// prompt. Successive calls accumulate — sections render in
    /// registration order, separated by blank lines.
    pub fn system_prompt(mut self, prompt: impl Into<String>) -> Self {
        self.prompt.add_section(PromptSection::new(prompt));
        self
    }

    /// Append a [`PromptSection`] read from `path` to the system
    /// prompt. **Sync I/O at builder time:** the file is read with
    /// [`std::fs::read_to_string`] when this method is called; a
    /// failure lands in the builder's error queue and surfaces from
    /// [`build`](Self::build). See [`tool_with_prompt_file`](Self::tool_with_prompt_file)
    /// for the same caveat applied to per-tool prompts.
    pub fn system_prompt_file(mut self, path: impl AsRef<Path>) -> Self {
        match PromptSection::from_file(path) {
            Ok(section) => self.prompt.add_section(section),
            Err(e) => self.errors.push(e.into()),
        }

        self
    }

    /// Default `temperature` applied to every [`ChatRequest`] in this
    /// conversation. Set as a floor: a user-supplied [`ChatMiddleware`]
    /// can still override it from `on_chat_request`. Successive calls
    /// overwrite the previous value.
    pub fn temperature(mut self, t: f32) -> Self {
        self.request_defaults.temperature = Some(t);
        self
    }

    /// Default `top_p` applied to every [`ChatRequest`]. See
    /// [`Self::temperature`] for precedence rules.
    pub fn top_p(mut self, p: f32) -> Self {
        self.request_defaults.top_p = Some(p);
        self
    }

    /// Default `top_k` applied to every [`ChatRequest`]. See
    /// [`Self::temperature`] for precedence rules.
    pub fn top_k(mut self, k: u32) -> Self {
        self.request_defaults.top_k = Some(k);
        self
    }

    /// Default `stop_sequences` applied to every [`ChatRequest`]. The
    /// default is only honoured when the request still has an empty
    /// `stop_sequences` (the engine's initial value); a user middleware
    /// that populates it earlier wins. Successive calls replace the
    /// list.
    pub fn stop_sequences<I, S>(mut self, seqs: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.request_defaults.stop_sequences = seqs.into_iter().map(Into::into).collect();
        self
    }

    /// Default `tool_choice` applied to every [`ChatRequest`]. See
    /// [`Self::temperature`] for precedence rules.
    pub fn tool_choice(mut self, choice: ToolChoice) -> Self {
        self.request_defaults.tool_choice = Some(choice);
        self
    }

    /// Default `parallel_tool_use` applied to every [`ChatRequest`]:
    /// `false` limits the model to one tool call per turn. See
    /// [`Self::temperature`] for precedence rules.
    pub fn parallel_tool_use(mut self, v: bool) -> Self {
        self.request_defaults.parallel_tool_use = Some(v);
        self
    }

    /// Default `reasoning_effort` applied to every [`ChatRequest`]. The
    /// adapter translates this to its native shape — `thinking` budget
    /// on Anthropic, `reasoning_effort` string on Chat Completions; see
    /// the variant docs on [`ReasoningEffort`] for the per-variant
    /// mapping. See [`Self::temperature`] for precedence rules.
    pub fn reasoning_effort(mut self, effort: ReasoningEffort) -> Self {
        self.request_defaults.reasoning_effort = Some(effort);
        self
    }

    /// Default `max_tokens` cap for every [`ChatRequest`] of every
    /// run, replacing the engine default
    /// ([`DEFAULT_MAX_TOKENS`](crate::DEFAULT_MAX_TOKENS), 4096).
    ///
    /// A per-run [`RunOptions::max_tokens`] (and therefore
    /// [`SubAgentConfig::max_tokens`](crate::SubAgentConfig::max_tokens)
    /// on a sub-agent's child conversation) overrides it, and a user
    /// middleware rewriting `req.max_tokens` in `on_chat_request`
    /// overrides both. The value is resolved into
    /// [`RunConfig::max_tokens`] before the run starts rather than
    /// applied by a middleware.
    pub fn max_tokens(mut self, n: u32) -> Self {
        self.max_tokens = Some(n);
        self
    }

    /// Default iteration cap for every run, replacing the engine
    /// default ([`DEFAULT_MAX_ITERATIONS`](crate::DEFAULT_MAX_ITERATIONS),
    /// 25; see [`RunConfig::max_iterations`]).
    ///
    /// A per-run [`RunOptions::max_iterations`] (and therefore
    /// [`SubAgentConfig::max_iterations`](crate::SubAgentConfig::max_iterations)
    /// on a sub-agent's child conversation) overrides it. The value is
    /// resolved into [`RunConfig::max_iterations`] before the run
    /// starts, so `on_run_started` observers see the cap in effect.
    /// Like the engine default, it is a safety brake, not a budget.
    pub fn max_iterations(mut self, n: usize) -> Self {
        self.max_iterations = Some(n);
        self
    }

    /// Let up to `n` tool calls of one step run at the same time
    /// (default 1: one at a time; `0` counts as `1`). Only calls to tools that report
    /// [`ToolDyn::concurrency_safe`](ailoop_tools::ToolDyn::concurrency_safe)
    /// (`#[ailoop_tool(concurrency_safe)]`) run together; any other call
    /// runs alone, in order. Approvals and every `on_before_tool_call*`
    /// hook still run one call at a time in the model's order, and
    /// results reach the history in the model's order. See
    /// [`RunConfig::tool_concurrency`] for the full contract.
    pub fn tool_concurrency(mut self, n: usize) -> Self {
        self.tool_concurrency = n;
        self
    }

    /// Set the conversation's fallback text for a tool call that the
    /// engine cut off or did not run. `f` receives the name of the tool
    /// and the [`EngineStop`] saying why, and returns what the model
    /// reads as the result. It fills [`RunConfig::stopped_result`] of
    /// every run, resumed ones included. Calling this again replaces
    /// the previous `f`.
    ///
    /// The tool's own
    /// [`ToolDyn::stopped_result`](ailoop_tools::ToolDyn::stopped_result)
    /// wins; this is the fallback for when it returns `None`. When both
    /// return `None`, the engine's own text stands. For a call whose
    /// name is not in the tool catalog, only `f` is asked. The engine
    /// records the returned content with `is_error: true`.
    ///
    /// `f` may run inside a `Drop` (dropping a resumed run), so it must
    /// not block or panic.
    ///
    /// ```
    /// use ailoop::{CompletionModel, ConversationBuilder, EngineStop, ToolResultContent};
    ///
    /// fn in_spanish<M: CompletionModel>(builder: ConversationBuilder<M>) -> ConversationBuilder<M> {
    ///     builder.stopped_result(|tool, why| {
    ///         let text = match why {
    ///             EngineStop::CancelledBeforeRun => format!("{tool} se canceló sin ejecutarse."),
    ///             EngineStop::CancelledWhileRunning => {
    ///                 format!("{tool} se canceló a media ejecución.")
    ///             }
    ///             EngineStop::NotRun(_) => format!("{tool} no se ejecutó."),
    ///             _ => return None,
    ///         };
    ///         Some(ToolResultContent::text(text))
    ///     })
    /// }
    /// ```
    pub fn stopped_result(
        mut self,
        f: impl Fn(&str, &EngineStop) -> Option<ToolResultContent> + Send + Sync + 'static,
    ) -> Self {
        self.stopped_result = Some(Arc::new(f));
        self
    }

    /// Default handling of tool calls moved to the background with
    /// [`RunControl::background_tool`] for every run: the provisional
    /// result a moved call gets and the callback its real result goes
    /// to (see [`BackgroundConfig`]). The callback usually belongs to
    /// the whole application, so it can be set once here; a per-run
    /// [`RunOptions::background`] replaces it for that run. Defaults to
    /// [`BackgroundConfig::default`].
    pub fn background(mut self, background: BackgroundConfig) -> Self {
        self.background = background;
        self
    }

    /// Default `additional_params` applied to every [`ChatRequest`].
    /// Useful for provider-specific knobs that don't yet have a typed
    /// surface (e.g. Anthropic `thinking`). See [`Self::temperature`]
    /// for precedence rules.
    pub fn additional_params(mut self, v: Value) -> Self {
        self.request_defaults.additional_params = Some(v);
        self
    }

    /// Escape hatch for fields not covered by the dedicated builder
    /// methods. The closure runs *after* the per-field defaults (so it
    /// can layer on top of them) and *before* any user-supplied
    /// middleware (so user middlewares still win unconditionally).
    /// Successive calls overwrite the previous closure.
    pub fn request_defaults<F>(mut self, f: F) -> Self
    where
        F: Fn(&mut ChatRequest) + Send + Sync + 'static,
    {
        self.request_defaults.overlay = Some(Arc::new(f));
        self
    }

    /// Finalise the builder into a [`Conversation`].
    ///
    /// Returns the first accumulated [`BuildError`] if any tool /
    /// prompt-file registration failed. (Multiple errors are not
    /// surfaced together at this stage — the first one wins.)
    ///
    /// **Internal middleware insertion order** is load-bearing and
    /// stable:
    ///
    /// 1. The internal `RequestDefaultsMiddleware` is prepended *only*
    ///    when at least one per-request default was set on the
    ///    builder ([`temperature`](Self::temperature),
    ///    [`request_defaults`](Self::request_defaults), …). It runs
    ///    first, so user middlewares see the defaults already applied
    ///    and can override unconditionally — defaults are a *floor*,
    ///    not a *ceiling*.
    /// 2. Every middleware registered via
    ///    [`middleware`](Self::middleware) is appended next, in
    ///    registration order.
    /// 3. The system-prompt assembly middleware is appended last on
    ///    the request side so it sees the request after every other
    ///    middleware has touched it (in particular the final
    ///    `req.tools`, which decides the per-tool-group sections). It
    ///    *composes* rather than overwrites: if a user middleware set
    ///    `req.system_prompt`, the request that reaches the model
    ///    carries the builder prompt first and the user's after it.
    ///    A [`SystemPrompt::Plain`](ailoop_core::SystemPrompt::Plain)
    ///    overlay is joined with a blank line; a
    ///    [`SystemPrompt::Blocks`](ailoop_core::SystemPrompt::Blocks)
    ///    overlay yields `Blocks`, with the builder prompt as a leading
    ///    block and the user's blocks (including their
    ///    `cache_control`) kept as-is. If the builder prompt renders
    ///    empty, the user's prompt passes through untouched. Because
    ///    this runs after them, user middlewares never observe the
    ///    builder prompt in `on_chat_request`.
    /// 4. If any [`approval*`](Self::approval) variant was
    ///    called, an internal `ApprovalMiddleware` is appended after
    ///    the system-prompt one. Tool-name resolution for the
    ///    capability-tag form happens here, over the whole registered
    ///    catalog (active and inactive tools alike), so a deferred tool
    ///    activated mid-run is still gated.
    ///    Untagged tools never trigger it.
    ///
    /// Within the `RequestDefaultsMiddleware` itself, per-field
    /// defaults are applied first and the
    /// [`request_defaults`](Self::request_defaults) closure runs
    /// *after* them — so the closure can layer on top of typed
    /// defaults and still lose to user middlewares.
    pub fn build(self) -> Result<Conversation<M>, BuildError> {
        if let Some(first) = self.errors.into_iter().next() {
            return Err(first);
        }

        let mut middlewares: Vec<Arc<dyn ChatMiddleware>> = Vec::new();

        // Internal: applies builder-supplied per-request defaults at
        // the head of the chain, so user middlewares run after and can
        // override unconditionally. Skipped when no defaults are set.
        if self.request_defaults.has_overrides() {
            middlewares.push(Arc::new(RequestDefaultsMiddleware {
                defaults: self.request_defaults,
            }));
        }

        middlewares.extend(self.middlewares);

        let sp_mw = SystemPromptMiddleware {
            base: self.prompt,
            tools_sections: self.tool_prompts,
        };

        middlewares.push(Arc::new(sp_mw));

        let mut tools = self.tools;
        if let Some(capabilities) = self.capabilities {
            // Unregister, not just deactivate: a filtered tool must not
            // be reachable by name, by `initial_active_tools`, or by a
            // handler's `ctx.tools().activate(...)`.
            tools.retain_by_tags(&capabilities);
        }
        if let Some(initial_active) = self.initial_active {
            tools.deactivate_all();
            for name in initial_active {
                // Names outside the (capability-filtered) catalog are
                // skipped so that `initial_active_tools` composes
                // cleanly with `capabilities`.
                match tools.activate(&name) {
                    Ok(()) | Err(ToolRegistryError::NotFound(_)) => {}
                    Err(e) => return Err(e.into()),
                }
            }
        }

        if let Some(spec) = self.approval {
            // Resolve over the whole catalog, not just the initial
            // active set: deferred tools can be activated mid-run via
            // `ctx.tools().activate(...)` and must still hit the gate
            // (and carry their tags when they do).
            let tool_tags: HashMap<String, Arc<[ToolTag]>> = tools
                .all_tools()
                .map(|tool| {
                    let def = tool.tool_definition();
                    (def.name, Arc::from(def.tags))
                })
                .collect();
            let approval_mw = match spec.tags {
                None => ApprovalMiddleware::from_parts_all(spec.callback, tool_tags),
                Some(tags) => {
                    let names: HashSet<String> = tool_tags
                        .iter()
                        .filter(|(_, tool_tags)| tool_tags.iter().any(|tag| tags.contains(tag)))
                        .map(|(name, _)| name.clone())
                        .collect();
                    ApprovalMiddleware::from_parts(spec.callback, names, tool_tags)
                }
            };
            middlewares.push(Arc::new(approval_mw));
        }

        let history = match self.seeded_history {
            Some((messages, pinned)) => History::from_messages(self.history, messages, pinned)
                .expect("snapshot guarantees messages.len() == pinned.len()"),
            None => self.history.build(),
        };

        Ok(Conversation {
            model: self.model,
            history,
            tools,
            middlewares,
            max_tokens: self.max_tokens,
            max_iterations: self.max_iterations,
            tool_concurrency: self.tool_concurrency,
            background: self.background,
            context_options: self.context_options,
            stopped_result: self.stopped_result,
            suspension: self.seeded_suspension,
        })
    }
}

/// [`Stream`] of [`StreamChunk`]s for a single in-flight run, returned
/// by [`Conversation::stream`].
///
/// The lifetime `'a` ties the stream to the parent [`Conversation`]'s
/// history so the caller cannot start a second turn while the first is
/// still draining. Dropping the stream early stops emission and
/// releases the borrow — any tools already spawned by the engine
/// continue to completion via tokio's normal drop-cancellation rules.
///
/// The run's changes to the conversation history are committed on the
/// terminal [`StreamChunk::RunFinished`], atomically with delivery of
/// that chunk to the consumer. Dropping the stream earlier (or a run
/// ending in `Err`) rolls them back. The `Err` item is a [`RunError`]
/// that keeps a copy of the steps completed before the failure.
pub struct RunStream<'a, M: CompletionModel> {
    inner: BoxStream<'a, Result<StreamChunk, RunError<M::Error>>>,
    /// The conversation's suspension slot, committed together with the
    /// history: set from `RunSuspended` when the run finishes, put back
    /// to `restore` when it fails or is dropped, updated by the ledger
    /// in `resumed`.
    suspension: &'a mut Option<Suspension>,
    restore: Option<Suspension>,
    /// For a resumed run, what became of the resumed step's calls and
    /// the texts for the ones it cut off.
    resumed: Option<(ResumeLedger, StoppedResults)>,
    pending: Option<Suspension>,
    done: bool,
}

impl<'a, M: CompletionModel> Stream for RunStream<'a, M> {
    type Item = Result<StreamChunk, RunError<M::Error>>;

    fn poll_next(
        self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Option<Self::Item>> {
        let this = self.get_mut();
        let item = std::task::ready!(this.inner.poll_next_unpin(cx));
        match &item {
            Some(Ok(StreamChunk::RunSuspended { suspension, .. })) => {
                this.pending = Some(suspension.clone());
            }
            Some(Ok(StreamChunk::RunFinished { .. })) => {
                *this.suspension = this.pending.take();
                this.restore = None;
                this.done = true;
            }
            Some(Err(_)) => {
                *this.suspension = this.restored();
                this.done = true;
            }
            _ => {}
        }
        std::task::Poll::Ready(item)
    }
}

impl<M: CompletionModel> RunStream<'_, M> {
    /// The suspension to put back when the run fails or is dropped: the
    /// one it resumed, with every call of the resumed step that has a
    /// result (or was running) answered, so resuming again does not
    /// repeat it.
    fn restored(&mut self) -> Option<Suspension> {
        let suspension = self.restore.take()?;
        Some(match &self.resumed {
            Some((ledger, stopped)) => ledger.apply(suspension, stopped),
            None => suspension,
        })
    }
}

impl<M: CompletionModel> Drop for RunStream<'_, M> {
    fn drop(&mut self) {
        if !self.done {
            *self.suspension = self.restored();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ailoop_core::{ChatRequest, CompletionModel, StreamChunk, ToolCallInfo, ToolDecision};
    use serde_json::json;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct MockModel;

    #[async_trait::async_trait]
    impl CompletionModel for MockModel {
        type Error = std::convert::Infallible;
        fn name(&self) -> &str {
            "mock"
        }
        fn model(&self) -> &str {
            "mock"
        }
        async fn chat_stream(
            &self,
            _req: ChatRequest,
        ) -> Result<BoxStream<'static, Result<StreamChunk, Self::Error>>, Self::Error> {
            Ok(Box::pin(futures::stream::empty()))
        }
    }

    #[derive(Default)]
    struct FakeTool {
        name: &'static str,
        tags: Vec<ToolTag>,
    }

    #[async_trait::async_trait]
    impl ToolDyn for FakeTool {
        fn name(&self) -> &str {
            self.name
        }
        fn tool_definition(&self) -> ailoop_core::ToolDefinition {
            ailoop_core::ToolDefinition::new(
                self.name,
                "fake",
                json!({"type":"object","properties":{},"required":[]}),
                self.tags.clone(),
            )
        }
        async fn call(
            &self,
            _args: serde_json::Value,
            _ctx: &ailoop_tools::ToolContext,
        ) -> ailoop_core::ToolResultContent {
            ailoop_core::ToolResultContent::text("")
        }
    }

    async fn dispatch_through_chain(
        chat: &Conversation<MockModel>,
        name: &str,
        args: &serde_json::Value,
    ) -> ToolDecision {
        let run_id = ailoop_core::RunId::new();
        let step_id = ailoop_core::StepId::new();
        for mw in &chat.middlewares {
            match mw
                .on_before_tool_call(
                    &ToolCallInfo::new(run_id.clone(), step_id.clone(), "toolu_test", name),
                    args,
                )
                .await
            {
                ToolDecision::Continue => continue,
                other => return other,
            }
        }
        ToolDecision::Continue
    }

    #[tokio::test]
    async fn with_approval_gates_only_destructive_writesfiles_tools() {
        let counter = Arc::new(AtomicUsize::new(0));
        let counter_cb = counter.clone();
        let chat = Conversation::builder(MockModel)
            .tool(FakeTool {
                name: "list_dir",
                tags: vec![ToolTag::ReadOnly],
            })
            .tool(FakeTool {
                name: "delete_file",
                tags: vec![ToolTag::Destructive, ToolTag::WritesFiles],
            })
            .tool(FakeTool {
                name: "untagged",
                tags: vec![],
            })
            .approval(move |_req| {
                let c = counter_cb.clone();
                async move {
                    c.fetch_add(1, Ordering::SeqCst);
                    ToolDecision::Continue
                }
            })
            .build()
            .unwrap();

        dispatch_through_chain(&chat, "list_dir", &json!({})).await;
        dispatch_through_chain(&chat, "delete_file", &json!({})).await;
        dispatch_through_chain(&chat, "untagged", &json!({})).await;

        assert_eq!(counter.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn with_approval_for_tags_uses_custom_set() {
        let counter = Arc::new(AtomicUsize::new(0));
        let counter_cb = counter.clone();
        let chat = Conversation::builder(MockModel)
            .tool(FakeTool {
                name: "list_dir",
                tags: vec![ToolTag::ReadOnly],
            })
            .tool(FakeTool {
                name: "delete_file",
                tags: vec![ToolTag::Destructive],
            })
            .approval_for_tags(&[ToolTag::ReadOnly], move |_req| {
                let c = counter_cb.clone();
                async move {
                    c.fetch_add(1, Ordering::SeqCst);
                    ToolDecision::Continue
                }
            })
            .build()
            .unwrap();

        dispatch_through_chain(&chat, "list_dir", &json!({})).await;
        dispatch_through_chain(&chat, "delete_file", &json!({})).await;

        assert_eq!(counter.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn with_approval_for_all_fires_for_untagged() {
        let counter = Arc::new(AtomicUsize::new(0));
        let counter_cb = counter.clone();
        let chat = Conversation::builder(MockModel)
            .tool(FakeTool {
                name: "untagged",
                tags: vec![],
            })
            .approval_for_all(move |_req| {
                let c = counter_cb.clone();
                async move {
                    c.fetch_add(1, Ordering::SeqCst);
                    ToolDecision::Continue
                }
            })
            .build()
            .unwrap();

        dispatch_through_chain(&chat, "untagged", &json!({})).await;

        assert_eq!(counter.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn tool_dyn_registers_runtime_tool() {
        let chat = Conversation::builder(MockModel)
            .tool_dyn(Arc::new(FakeTool {
                name: "runtime_tool",
                tags: vec![],
            }))
            .build()
            .unwrap();

        assert_eq!(chat.active_tool_names(), vec!["runtime_tool".to_string()]);
    }

    #[tokio::test]
    async fn tool_dyn_accepts_a_runtime_built_vector() {
        let discovered: Vec<Arc<dyn ToolDyn>> = vec![
            Arc::new(FakeTool {
                name: "alpha",
                tags: vec![],
            }),
            Arc::new(FakeTool {
                name: "beta",
                tags: vec![],
            }),
            Arc::new(FakeTool {
                name: "gamma",
                tags: vec![],
            }),
        ];

        let mut builder = Conversation::builder(MockModel);
        for t in discovered {
            builder = builder.tool_dyn(t);
        }
        let chat = builder.build().unwrap();

        assert_eq!(
            chat.active_tool_names(),
            vec!["alpha".to_string(), "beta".into(), "gamma".into()]
        );
    }

    #[tokio::test]
    async fn approval_skip_decision_short_circuits_chain() {
        let chat = Conversation::builder(MockModel)
            .tool(FakeTool {
                name: "delete_file",
                tags: vec![ToolTag::Destructive],
            })
            .approval(|_req| async move {
                ToolDecision::Skip {
                    reason: "user denied".into(),
                }
            })
            .build()
            .unwrap();

        let decision = dispatch_through_chain(&chat, "delete_file", &json!({})).await;
        match decision {
            ToolDecision::Skip { reason } => assert_eq!(reason, "user denied"),
            _ => panic!("expected Skip"),
        }
    }

    /// `Conversation::stream` runs registered middlewares' `on_chunk`
    /// against the pre-run `HistoryCompacted` before yielding it, so a
    /// subscriber sees the event under a real run (not just when a test
    /// pokes `on_chunk` directly). Companion to the engine-side test
    /// that asserts `StepFinished` reaches `on_chunk`.
    #[cfg(feature = "tracing")]
    #[tokio::test]
    async fn stream_logs_history_compacted_through_subscriber() {
        use crate::TracingMiddleware;
        use ailoop_core::testing::ScriptedModel;
        use ailoop_core::{FinishReason, Usage};
        use std::io;
        use std::sync::Mutex;
        use tracing_subscriber::fmt::MakeWriter;

        #[derive(Clone)]
        struct BufferWriter(Arc<Mutex<Vec<u8>>>);

        impl io::Write for BufferWriter {
            fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
                self.0.lock().unwrap().extend_from_slice(buf);
                Ok(buf.len())
            }
            fn flush(&mut self) -> io::Result<()> {
                Ok(())
            }
        }

        impl<'a> MakeWriter<'a> for BufferWriter {
            type Writer = BufferWriter;
            fn make_writer(&'a self) -> Self::Writer {
                self.clone()
            }
        }

        let buffer = Arc::new(Mutex::new(Vec::<u8>::new()));
        let writer = BufferWriter(buffer.clone());

        let subscriber = tracing_subscriber::fmt()
            .with_writer(writer)
            .with_max_level(tracing::Level::INFO)
            .with_ansi(false)
            .finish();

        let model = ScriptedModel::new([vec![StreamChunk::TurnFinished {
            reason: FinishReason::EndTurn,
            usage: Usage::default(),
            service_tier: None,
            model: None,
        }]]);

        let mut chat = Conversation::builder(model)
            .history(History::builder(460))
            .middleware(Arc::new(TracingMiddleware::new()))
            .build()
            .expect("builder should succeed");

        // Pre-seed enough history to overflow `max_tokens=460`
        // (CharTokenizer = len()/4) so `compact_if_needed` fires on
        // `stream`. The 460 budget is explicitly low so this test runs
        // quickly; production defaults are much higher (see
        // `DEFAULT_HISTORY_MAX_TOKENS`).
        let big = "x".repeat(200);
        for _ in 0..15 {
            chat.history.add_message(Message::user(big.clone()));
            chat.history
                .add_message(Message::assistant_text(big.clone()));
        }

        tracing::subscriber::with_default(subscriber, || {
            futures::executor::block_on(async {
                let mut stream = chat
                    .stream("trigger run")
                    .await
                    .expect("stream should start");
                while (stream.next().await).is_some() {}
            });
        });

        let log = String::from_utf8(buffer.lock().unwrap().clone()).unwrap();
        assert!(
            log.contains("history compacted"),
            "expected log to contain `history compacted`, got:\n{log}"
        );
    }

    /// When `compact_if_needed` runs, `Conversation::stream` must emit
    /// `HistoryCompacted` right after `RunStarted`, carrying the same
    /// `RunId` as every other chunk of the run. This is the contract
    /// observability middlewares rely on to attribute compaction to a
    /// specific run.
    #[tokio::test]
    async fn stream_emits_history_compacted_with_matching_run_id() {
        let mut chat = Conversation::builder(MockModel)
            .history(History::builder(460))
            .build()
            .expect("builder should succeed");

        // 460 (CharTokenizer = len()/4) is a deliberately low budget
        // for this test. Stuff enough text to overshoot it so the call
        // to `stream` triggers compaction. Pre-seed messages directly
        // into the private history field; we want compaction to fire
        // on the call we observe, not on `add_message`.
        let big = "x".repeat(200);
        for _ in 0..15 {
            chat.history.add_message(Message::user(big.clone()));
            chat.history
                .add_message(Message::assistant_text(big.clone()));
        }

        let mut stream = chat
            .stream("trigger run")
            .await
            .expect("stream should start");

        let started_run_id = match stream.next().await.expect("RunStarted").unwrap() {
            StreamChunk::RunStarted { run_id, .. } => run_id,
            other => panic!("expected RunStarted first, got {other:?}"),
        };
        let second = stream
            .next()
            .await
            .expect("expected a chunk after RunStarted")
            .unwrap();
        let compacted_run_id = match second {
            StreamChunk::HistoryCompacted {
                run_id,
                before_count,
                after_count,
                strategy,
                ..
            } => {
                assert!(after_count < before_count, "compaction must shrink history");
                assert_eq!(strategy, "truncate");
                run_id
            }
            other => panic!("expected HistoryCompacted after RunStarted, got {other:?}"),
        };
        assert_eq!(compacted_run_id, started_run_id);

        // Every subsequent engine-emitted chunk must carry the same RunId.
        while let Some(chunk) = stream.next().await {
            let chunk = chunk.unwrap();
            match &chunk {
                StreamChunk::StepStarted { run_id, .. }
                | StreamChunk::StepFinished { run_id, .. }
                | StreamChunk::ToolResult { run_id, .. }
                | StreamChunk::RunFinished { run_id, .. } => {
                    assert_eq!(
                        *run_id, compacted_run_id,
                        "engine RunId must match HistoryCompacted RunId"
                    );
                }
                _ => {}
            }
        }
    }

    /// Runs one turn and reports whether `HistoryCompacted` came right
    /// after `RunStarted`.
    async fn opens_with_compaction(chat: &mut Conversation<MockModel>) -> bool {
        let mut stream = chat.stream("kickoff").await.expect("stream should start");
        let first = stream.next().await.expect("RunStarted").unwrap();
        assert!(matches!(first, StreamChunk::RunStarted { .. }));
        let second = stream
            .next()
            .await
            .expect("a chunk after RunStarted")
            .unwrap();
        while stream.next().await.is_some() {}
        matches!(second, StreamChunk::HistoryCompacted { .. })
    }

    fn big_turns() -> Vec<Message> {
        // ~300 tokens under CharTokenizer (len()/4): fits in 2_000 but
        // not in 2_000 - 1_800.
        let big = "x".repeat(200);
        (0..3)
            .flat_map(|_| {
                [
                    Message::user(big.clone()),
                    Message::assistant_text(big.clone()),
                ]
            })
            .collect()
    }

    #[tokio::test]
    async fn with_history_respects_reserved_tokens() {
        for (reserved, expect_compaction) in [(0, false), (1_800, true)] {
            let mut chat = Conversation::builder(MockModel)
                .history(History::builder(2_000).reserved_tokens(reserved))
                .build()
                .expect("builder should succeed");
            chat.history.extend(big_turns());
            assert_eq!(
                opens_with_compaction(&mut chat).await,
                expect_compaction,
                "reserved_tokens = {reserved}"
            );
        }
    }

    #[tokio::test]
    async fn from_snapshot_respects_reserved_tokens() {
        for (reserved, expect_compaction) in [(0, false), (1_800, true)] {
            let turns = big_turns();
            let pinned = vec![false; turns.len()];
            let snapshot = ConversationSnapshot::new(turns, pinned).unwrap();
            let mut chat = ConversationBuilder::from_snapshot(MockModel, snapshot)
                .history(History::builder(2_000).reserved_tokens(reserved))
                .build()
                .expect("builder should succeed");
            assert_eq!(
                opens_with_compaction(&mut chat).await,
                expect_compaction,
                "reserved_tokens = {reserved}"
            );
        }
    }

    // ---- request_defaults / per-request controls ----
    //
    // These exercise the builder shortcuts (`temperature`, `top_p`,
    // `top_k`, `stop_sequences`, `tool_choice`,
    // `parallel_tool_use`, `max_tokens`, `additional_params`)
    // and the `request_defaults` closure escape hatch. The shape is the
    // same in each test: drive a one-turn `ScriptedModel` through
    // `Conversation::run`, with a `RecordingMiddleware` registered last
    // so it captures the final `ChatRequest` after every other
    // middleware has run.

    use ailoop_core::testing::ScriptedModel;
    use ailoop_core::{FinishReason, RunId, RunStartInfo, StepInfo, ToolChoice, Usage};
    use std::sync::Mutex;

    #[derive(Clone, Default)]
    struct Recorded {
        temperature: Option<f32>,
        top_p: Option<f32>,
        top_k: Option<u32>,
        stop_sequences: Vec<String>,
        tool_choice: Option<ToolChoice>,
        parallel_tool_use: Option<bool>,
        reasoning_effort: Option<ReasoningEffort>,
        max_tokens: u32,
        additional_params: Option<serde_json::Value>,
    }

    struct RecordingMiddleware {
        out: Arc<Mutex<Option<Recorded>>>,
    }

    #[async_trait::async_trait]
    impl ChatMiddleware for RecordingMiddleware {
        async fn on_chat_request(&self, _step: &StepInfo, req: &mut ChatRequest) {
            *self.out.lock().unwrap() = Some(Recorded {
                temperature: req.temperature,
                top_p: req.top_p,
                top_k: req.top_k,
                stop_sequences: req.stop_sequences.clone(),
                tool_choice: req.tool_choice.clone(),
                parallel_tool_use: req.parallel_tool_use,
                reasoning_effort: req.reasoning_effort,
                max_tokens: req.max_tokens,
                additional_params: req.additional_params.clone(),
            });
        }
    }

    fn one_turn_model() -> ScriptedModel {
        ScriptedModel::new([vec![StreamChunk::TurnFinished {
            reason: FinishReason::EndTurn,
            usage: Usage::default(),
            service_tier: None,
            model: None,
        }]])
    }

    /// Per-field builder methods land on the outgoing `ChatRequest`.
    #[tokio::test]
    async fn builder_per_field_defaults_reach_chat_request() {
        let captured = Arc::new(Mutex::new(None));
        let mut chat = Conversation::builder(one_turn_model())
            .temperature(0.7)
            .top_p(0.9)
            .top_k(40)
            .stop_sequences(["STOP", "END"])
            .tool_choice(ToolChoice::Any)
            .parallel_tool_use(false)
            .reasoning_effort(ReasoningEffort::Medium)
            .max_tokens(1234)
            .additional_params(json!({"thinking": {"type": "enabled"}}))
            .middleware(Arc::new(RecordingMiddleware {
                out: captured.clone(),
            }))
            .build()
            .expect("builder should succeed");

        chat.run("hi").await.expect("run should succeed");

        let rec = captured.lock().unwrap().clone().expect("recorded");
        assert_eq!(rec.temperature, Some(0.7));
        assert_eq!(rec.top_p, Some(0.9));
        assert_eq!(rec.top_k, Some(40));
        assert_eq!(rec.stop_sequences, vec!["STOP".to_string(), "END".into()]);
        assert_eq!(rec.tool_choice, Some(ToolChoice::Any));
        assert_eq!(rec.parallel_tool_use, Some(false));
        assert_eq!(rec.reasoning_effort, Some(ReasoningEffort::Medium));
        assert_eq!(rec.max_tokens, 1234);
        assert_eq!(
            rec.additional_params,
            Some(json!({"thinking": {"type": "enabled"}}))
        );
    }

    /// Without any builder defaults the request reflects the engine's
    /// raw initial state — `Option`s are `None` and `stop_sequences`
    /// is an empty `Vec` (not unset). The internal middleware is also
    /// not inserted in this case.
    #[tokio::test]
    async fn builder_with_no_defaults_leaves_request_pristine() {
        let captured = Arc::new(Mutex::new(None));
        let mut chat = Conversation::builder(one_turn_model())
            .middleware(Arc::new(RecordingMiddleware {
                out: captured.clone(),
            }))
            .build()
            .expect("builder should succeed");

        chat.run("hi").await.expect("run should succeed");

        let rec = captured.lock().unwrap().clone().expect("recorded");
        assert_eq!(rec.temperature, None);
        assert_eq!(rec.top_p, None);
        assert_eq!(rec.top_k, None);
        assert!(rec.stop_sequences.is_empty());
        assert_eq!(rec.tool_choice, None);
        assert_eq!(rec.parallel_tool_use, None);
        assert_eq!(rec.reasoning_effort, None);
        assert_eq!(rec.max_tokens, 4096); // RunConfig::default().max_tokens
        assert_eq!(rec.additional_params, None);
    }

    /// User middlewares run *after* the internal `RequestDefaults`
    /// middleware, so a user override unconditionally wins over a
    /// builder default.
    #[tokio::test]
    async fn user_middleware_override_wins_over_builder_default() {
        struct Override;
        #[async_trait::async_trait]
        impl ChatMiddleware for Override {
            async fn on_chat_request(&self, _step: &StepInfo, req: &mut ChatRequest) {
                req.temperature = Some(1.0);
            }
        }

        let captured = Arc::new(Mutex::new(None));
        let mut chat = Conversation::builder(one_turn_model())
            .temperature(0.7)
            .middleware(Arc::new(Override))
            .middleware(Arc::new(RecordingMiddleware {
                out: captured.clone(),
            }))
            .build()
            .expect("builder should succeed");

        chat.run("hi").await.expect("run should succeed");

        let rec = captured.lock().unwrap().clone().expect("recorded");
        assert_eq!(
            rec.temperature,
            Some(1.0),
            "user middleware must override the builder default"
        );
    }

    /// `max_tokens` recorded in the `run_started` line of a
    /// [`JsonTracer`](crate::JsonTracer) log.
    fn traced_run_started_max_tokens(path: &Path) -> u64 {
        let raw = std::fs::read_to_string(path).expect("trace file should exist");
        raw.lines()
            .map(|l| serde_json::from_str::<Value>(l).expect("valid JSON line"))
            .find(|l| l["kind"] == "run_started")
            .expect("run_started line")["max_tokens"]
            .as_u64()
            .expect("max_tokens is a number")
    }

    /// A per-run `RunOptions::max_tokens` beats the builder default,
    /// both on the wire and in what `run_started` observers see.
    #[tokio::test]
    async fn run_options_max_tokens_overrides_builder_default() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("trace.ndjson");
        let captured = Arc::new(Mutex::new(None));
        let mut chat = Conversation::builder(one_turn_model())
            .max_tokens(1000)
            .middleware(Arc::new(crate::JsonTracer::new(&path).unwrap()))
            .middleware(Arc::new(RecordingMiddleware {
                out: captured.clone(),
            }))
            .build()
            .expect("builder should succeed");

        chat.run_with_options("hi", RunOptions::new().max_tokens(321))
            .await
            .expect("run should succeed");
        drop(chat);

        let rec = captured.lock().unwrap().clone().expect("recorded");
        assert_eq!(rec.max_tokens, 321, "RunOptions must win over the builder");
        assert_eq!(traced_run_started_max_tokens(&path), 321);
    }

    /// Without a per-run override the builder default applies, and a
    /// builder whose only per-request default is `max_tokens` does
    /// not insert the internal `RequestDefaultsMiddleware`.
    #[tokio::test]
    async fn builder_max_tokens_applies_without_run_override() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("trace.ndjson");
        let captured = Arc::new(Mutex::new(None));
        let mut chat = Conversation::builder(one_turn_model())
            .max_tokens(1000)
            .middleware(Arc::new(crate::JsonTracer::new(&path).unwrap()))
            .middleware(Arc::new(RecordingMiddleware {
                out: captured.clone(),
            }))
            .build()
            .expect("builder should succeed");
        // JsonTracer + RecordingMiddleware + SystemPromptMiddleware.
        assert_eq!(chat.middlewares.len(), 3);

        chat.run("hi").await.expect("run should succeed");
        drop(chat);

        let rec = captured.lock().unwrap().clone().expect("recorded");
        assert_eq!(rec.max_tokens, 1000);
        assert_eq!(traced_run_started_max_tokens(&path), 1000);
    }

    /// A user middleware rewriting `req.max_tokens` still beats both
    /// the builder default and `RunOptions::max_tokens`.
    #[tokio::test]
    async fn user_middleware_max_tokens_wins_over_run_options() {
        struct Override;
        #[async_trait::async_trait]
        impl ChatMiddleware for Override {
            async fn on_chat_request(&self, _step: &StepInfo, req: &mut ChatRequest) {
                req.max_tokens = 77;
            }
        }

        let captured = Arc::new(Mutex::new(None));
        let mut chat = Conversation::builder(one_turn_model())
            .max_tokens(1000)
            .middleware(Arc::new(Override))
            .middleware(Arc::new(RecordingMiddleware {
                out: captured.clone(),
            }))
            .build()
            .expect("builder should succeed");

        chat.run_with_options("hi", RunOptions::new().max_tokens(321))
            .await
            .expect("run should succeed");

        let rec = captured.lock().unwrap().clone().expect("recorded");
        assert_eq!(rec.max_tokens, 77);
    }

    /// The `request_defaults(closure)` overlay runs *after* the
    /// per-field defaults inside the same internal middleware, so it
    /// can override them. (It still loses to user middlewares.)
    #[tokio::test]
    async fn request_defaults_closure_overrides_per_field_defaults() {
        let captured = Arc::new(Mutex::new(None));
        let mut chat = Conversation::builder(one_turn_model())
            .temperature(0.7)
            .request_defaults(|req| {
                req.temperature = Some(0.3);
            })
            .middleware(Arc::new(RecordingMiddleware {
                out: captured.clone(),
            }))
            .build()
            .expect("builder should succeed");

        chat.run("hi").await.expect("run should succeed");

        let rec = captured.lock().unwrap().clone().expect("recorded");
        assert_eq!(rec.temperature, Some(0.3));
    }

    /// `Conversation::snapshot()` captures the live history; rebuilding
    /// a fresh `Conversation` via `ConversationBuilder::from_snapshot`
    /// makes a follow-up turn see every pre-snapshot message in its
    /// outgoing `ChatRequest`. Mirrors the
    /// `sub_agent_history_persists_between_calls` shape but across a
    /// snapshot boundary.
    #[tokio::test]
    async fn snapshot_resume_round_trip_carries_history() {
        struct Recorder {
            captures: Arc<Mutex<Vec<Vec<Message>>>>,
        }
        #[async_trait::async_trait]
        impl ChatMiddleware for Recorder {
            async fn on_chat_request(&self, _step: &StepInfo, req: &mut ChatRequest) {
                self.captures.lock().unwrap().push(req.messages.clone());
            }
        }

        // First conversation: one turn, then snapshot.
        let model = ScriptedModel::new([vec![
            StreamChunk::TextDelta {
                delta: "first reply".into(),
            },
            StreamChunk::TurnFinished {
                reason: FinishReason::EndTurn,
                usage: Usage::default(),
                service_tier: None,
                model: None,
            },
        ]]);
        let mut chat = Conversation::builder(model)
            .build()
            .expect("builder should succeed");
        chat.run("first prompt").await.expect("run");

        let snapshot = chat.snapshot();
        assert_eq!(
            snapshot.messages.len(),
            2,
            "user + assistant after one turn"
        );
        assert_eq!(snapshot.pinned, vec![false, false]);

        // Snapshots round-trip through JSON unchanged.
        let json = serde_json::to_string(&snapshot).expect("serialize");
        let restored: ConversationSnapshot = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(restored, snapshot);

        // Resume into a fresh conversation with a brand new model and a
        // recording middleware. The next turn must replay the pre-snapshot
        // history.
        let captures = Arc::new(Mutex::new(Vec::new()));
        let resumed_model = ScriptedModel::new([vec![
            StreamChunk::TextDelta {
                delta: "second reply".into(),
            },
            StreamChunk::TurnFinished {
                reason: FinishReason::EndTurn,
                usage: Usage::default(),
                service_tier: None,
                model: None,
            },
        ]]);
        let mut resumed = ConversationBuilder::from_snapshot(resumed_model, restored)
            .middleware(Arc::new(Recorder {
                captures: captures.clone(),
            }))
            .build()
            .expect("builder should succeed");

        let outcome = resumed.run("second prompt").await.expect("run");
        assert_eq!(outcome.final_text.as_deref(), Some("second reply"));

        let captures = captures.lock().unwrap();
        assert_eq!(
            captures.len(),
            1,
            "one ChatRequest captured for the resumed turn"
        );
        let request_messages = &captures[0];
        assert_eq!(
            request_messages.len(),
            3,
            "first prompt + first reply + second prompt must reach the model"
        );
        match &request_messages[0] {
            Message::User { blocks } => match &blocks[0] {
                ailoop_core::UserBlock::Text { text, .. } => assert_eq!(text, "first prompt"),
                other => panic!("expected user text, got {other:?}"),
            },
            other => panic!("expected user message, got {other:?}"),
        }
        match &request_messages[2] {
            Message::User { blocks } => match &blocks[0] {
                ailoop_core::UserBlock::Text { text, .. } => assert_eq!(text, "second prompt"),
                other => panic!("expected user text, got {other:?}"),
            },
            other => panic!("expected user message, got {other:?}"),
        }
    }

    // ---- RunOptions ----
    //
    // These exercise the per-call overrides exposed via
    // `stream_with_options` / `run_with_options`: caller-supplied
    // `RunId`, `max_iterations` reaching the engine, and an external
    // `CancellationToken` aborting the run.

    /// A caller-supplied `RunId` rides through to the outcome — useful
    /// for correlating an ailoop run with an outer trace id.
    #[tokio::test]
    async fn run_options_run_id_threads_through_to_outcome() {
        let mut chat = Conversation::builder(one_turn_model())
            .build()
            .expect("builder should succeed");
        let caller_id = RunId::new();
        let outcome = chat
            .run_with_options("hi", RunOptions::new().run_id(caller_id.clone()))
            .await
            .expect("run should succeed");
        assert_eq!(
            outcome.run_id, caller_id,
            "outcome must echo the caller-supplied RunId"
        );
    }

    /// `max_iterations` set via `RunOptions` reaches the engine, where
    /// middlewares see it through `on_run_started`'s `&RunConfig`.
    #[tokio::test]
    async fn run_options_max_iterations_reaches_run_config() {
        struct ConfigSpy {
            captured: Arc<Mutex<Option<usize>>>,
        }
        #[async_trait::async_trait]
        impl ChatMiddleware for ConfigSpy {
            async fn on_run_started(&self, run: &RunStartInfo<'_>) -> ailoop_core::HookAction {
                *self.captured.lock().unwrap() = Some(run.config.max_iterations);
                ailoop_core::HookAction::Continue
            }
        }

        let captured = Arc::new(Mutex::new(None));
        let mut chat = Conversation::builder(one_turn_model())
            .middleware(Arc::new(ConfigSpy {
                captured: captured.clone(),
            }))
            .build()
            .expect("builder should succeed");

        chat.run_with_options("hi", RunOptions::new().max_iterations(42))
            .await
            .expect("run should succeed");

        assert_eq!(*captured.lock().unwrap(), Some(42));
    }

    /// Spy that records the `max_iterations` each run starts with.
    struct MaxIterationsSpy {
        captured: Arc<Mutex<Option<usize>>>,
    }

    #[async_trait::async_trait]
    impl ChatMiddleware for MaxIterationsSpy {
        async fn on_run_started(&self, run: &RunStartInfo<'_>) -> ailoop_core::HookAction {
            *self.captured.lock().unwrap() = Some(run.config.max_iterations);
            ailoop_core::HookAction::Continue
        }
    }

    /// `ConversationBuilder::max_iterations` replaces the engine
    /// default in the `RunConfig` the engine runs with.
    #[tokio::test]
    async fn builder_max_iterations_reaches_run_config() {
        let captured = Arc::new(Mutex::new(None));
        let mut chat = Conversation::builder(one_turn_model())
            .max_iterations(7)
            .middleware(Arc::new(MaxIterationsSpy {
                captured: captured.clone(),
            }))
            .build()
            .expect("builder should succeed");

        chat.run("hi").await.expect("run should succeed");

        assert_eq!(*captured.lock().unwrap(), Some(7));
    }

    /// A per-run `RunOptions::max_iterations` wins over the builder
    /// default.
    #[tokio::test]
    async fn run_options_max_iterations_beats_builder_default() {
        let captured = Arc::new(Mutex::new(None));
        let mut chat = Conversation::builder(one_turn_model())
            .max_iterations(7)
            .middleware(Arc::new(MaxIterationsSpy {
                captured: captured.clone(),
            }))
            .build()
            .expect("builder should succeed");

        chat.run_with_options("hi", RunOptions::new().max_iterations(42))
            .await
            .expect("run should succeed");

        assert_eq!(*captured.lock().unwrap(), Some(42));
    }

    /// Spy that calls the `RunConfig::stopped_result` a run starts
    /// with for a `probe` tool, if it has one.
    struct StoppedResultSpy {
        captured: Arc<Mutex<Option<Option<ToolResultContent>>>>,
    }

    #[async_trait::async_trait]
    impl ChatMiddleware for StoppedResultSpy {
        async fn on_run_started(&self, run: &RunStartInfo<'_>) -> ailoop_core::HookAction {
            *self.captured.lock().unwrap() = run
                .config
                .stopped_result
                .as_ref()
                .map(|f| f("probe", &EngineStop::CancelledBeforeRun));
            ailoop_core::HookAction::Continue
        }
    }

    #[tokio::test]
    async fn builder_stopped_result_reaches_run_config() {
        let captured = Arc::new(Mutex::new(None));
        let mut chat = Conversation::builder(one_turn_model())
            .stopped_result(|_, _| Some(ToolResultContent::text("replaced")))
            .stopped_result(|tool, why| Some(ToolResultContent::text(format!("{tool}: {why:?}"))))
            .middleware(Arc::new(StoppedResultSpy {
                captured: captured.clone(),
            }))
            .build()
            .expect("builder should succeed");

        chat.run("hi").await.expect("run should succeed");

        assert_eq!(
            *captured.lock().unwrap(),
            Some(Some(ToolResultContent::text("probe: CancelledBeforeRun")))
        );
    }

    #[tokio::test]
    async fn run_config_has_no_stopped_result_unless_the_builder_sets_one() {
        let captured = Arc::new(Mutex::new(Some(None)));
        let mut chat = Conversation::builder(one_turn_model())
            .middleware(Arc::new(StoppedResultSpy {
                captured: captured.clone(),
            }))
            .build()
            .expect("builder should succeed");

        chat.run("hi").await.expect("run should succeed");

        assert_eq!(*captured.lock().unwrap(), None);
    }

    /// A token pre-cancelled before `stream_with_options` is awaited
    /// aborts the run at the first await boundary. The outcome is
    /// `FinishReason::Aborted(AbortReason::Cancelled)` — never `Err`.
    #[tokio::test]
    async fn run_options_cancellation_aborts_run() {
        let mut chat = Conversation::builder(one_turn_model())
            .build()
            .expect("builder should succeed");

        let token = CancellationToken::new();
        token.cancel();

        let outcome = chat
            .run_with_options("hi", RunOptions::new().cancellation(token))
            .await
            .expect("aborted runs must be Ok, never Err");

        match outcome.finish_reason {
            FinishReason::Aborted(ref reason) => {
                assert_eq!(*reason, ailoop_core::AbortReason::Cancelled);
            }
            other => panic!("expected Aborted, got {other:?}"),
        }
    }

    /// `stream()` and `stream_with_options(_, RunOptions::default())`
    /// must produce equivalent runs — the convenience wrapper is the
    /// no-options path.
    #[tokio::test]
    async fn stream_default_options_matches_bare_stream() {
        let mut chat = Conversation::builder(one_turn_model())
            .build()
            .expect("builder should succeed");
        let outcome = chat
            .run_with_options("hi", RunOptions::default())
            .await
            .expect("run should succeed");
        assert!(matches!(outcome.finish_reason, FinishReason::EndTurn));
    }

    /// Pin state survives the snapshot → resume round-trip.
    #[tokio::test]
    async fn snapshot_preserves_pin_mask_across_resume() {
        let mut chat = Conversation::builder(one_turn_model())
            .build()
            .expect("builder should succeed");
        chat.push_message(Message::user("anchor"));
        chat.history.pin_last();
        chat.push_message(Message::assistant_text("ack"));

        let snapshot = chat.snapshot();
        assert_eq!(snapshot.pinned, vec![true, false]);

        let resumed = ConversationBuilder::from_snapshot(one_turn_model(), snapshot)
            .build()
            .expect("builder should succeed");
        assert_eq!(resumed.messages().len(), 2);
        assert!(resumed.history.is_pinned(0));
        assert!(!resumed.history.is_pinned(1));
    }

    // ---- Kickoff input forms (`impl Into<Message>`) ----
    //
    // The four kickoff entry points (`run`, `run_with_options`,
    // `stream`, `stream_with_options`) accept anything that converts
    // into a `Message`. These tests pin the conversions exposed via
    // the `From` impls on `Message`, plus the `Message::user_with_blocks`
    // constructor used to assemble multimodal turns.

    /// `&str` kickoff (the legacy shape) lands in history as a single
    /// text block — same as before the kickoff signatures opened up to
    /// `impl Into<Message>`.
    #[tokio::test]
    async fn kickoff_str_lands_as_single_text_block() {
        use ailoop_core::UserBlock;

        let mut chat = Conversation::builder(one_turn_model())
            .build()
            .expect("builder should succeed");
        chat.run("hi").await.expect("run should succeed");

        match &chat.messages()[0] {
            Message::User { blocks } => {
                assert_eq!(blocks.len(), 1);
                match &blocks[0] {
                    UserBlock::Text { text, .. } => assert_eq!(text, "hi"),
                    other => panic!("expected Text block, got {other:?}"),
                }
            }
            other => panic!("expected first message to be User, got {other:?}"),
        }
    }

    /// `String` kickoff is equivalent to `&str` kickoff — both go
    /// through `From<String> for Message` / `From<&str> for Message`.
    #[tokio::test]
    async fn kickoff_string_lands_as_single_text_block() {
        use ailoop_core::UserBlock;

        let mut chat = Conversation::builder(one_turn_model())
            .build()
            .expect("builder should succeed");
        chat.run(String::from("hi"))
            .await
            .expect("run should succeed");

        match &chat.messages()[0] {
            Message::User { blocks } => match &blocks[0] {
                UserBlock::Text { text, .. } => assert_eq!(text, "hi"),
                other => panic!("expected Text block, got {other:?}"),
            },
            other => panic!("expected User, got {other:?}"),
        }
    }

    /// Multimodal kickoff: `Message::user_with_blocks([text, image])`
    /// puts BOTH blocks on the User turn in the order supplied — no
    /// middleware needed to inject attachments.
    #[tokio::test]
    async fn kickoff_user_with_blocks_preserves_multimodal_order() {
        use ailoop_core::{Source, UserBlock};

        let mut chat = Conversation::builder(one_turn_model())
            .build()
            .expect("builder should succeed");

        chat.run(Message::user_with_blocks([
            UserBlock::text("describe this"),
            UserBlock::image(Source::Base64 {
                media_type: "image/png".into(),
                data: "AAAA".into(),
            }),
        ]))
        .await
        .expect("run should succeed");

        match &chat.messages()[0] {
            Message::User { blocks } => {
                assert_eq!(blocks.len(), 2);
                match &blocks[0] {
                    UserBlock::Text { text, .. } => assert_eq!(text, "describe this"),
                    other => panic!("expected Text first, got {other:?}"),
                }
                match &blocks[1] {
                    UserBlock::Image { source, .. } => assert!(matches!(
                        source,
                        Source::Base64 { media_type, data }
                            if media_type == "image/png" && data == "AAAA"
                    )),
                    other => panic!("expected Image second, got {other:?}"),
                }
            }
            other => panic!("expected User, got {other:?}"),
        }
    }

    /// Single-block convenience: a bare `UserBlock` is the kickoff,
    /// useful for an image-only or document-only turn with no prompt.
    #[tokio::test]
    async fn kickoff_bare_user_block_image_only() {
        use ailoop_core::{Source, UserBlock};

        let mut chat = Conversation::builder(one_turn_model())
            .build()
            .expect("builder should succeed");

        chat.run(UserBlock::image(Source::Url {
            url: "https://example.com/x.png".into(),
        }))
        .await
        .expect("run should succeed");

        match &chat.messages()[0] {
            Message::User { blocks } => {
                assert_eq!(blocks.len(), 1);
                assert!(matches!(blocks[0], UserBlock::Image { .. }));
            }
            other => panic!("expected User, got {other:?}"),
        }
    }

    /// `Vec<UserBlock>` is accepted directly and produces the same
    /// shape as `Message::user_with_blocks([...])`.
    #[tokio::test]
    async fn kickoff_vec_user_blocks_matches_user_with_blocks() {
        use ailoop_core::{Source, UserBlock};

        let blocks = vec![
            UserBlock::text("caption"),
            UserBlock::image(Source::Url {
                url: "https://example.com/x.png".into(),
            }),
        ];

        let mut chat = Conversation::builder(one_turn_model())
            .build()
            .expect("builder should succeed");
        chat.run(blocks).await.expect("run should succeed");

        match &chat.messages()[0] {
            Message::User { blocks } => {
                assert_eq!(blocks.len(), 2);
                assert!(matches!(blocks[0], UserBlock::Text { .. }));
                assert!(matches!(blocks[1], UserBlock::Image { .. }));
            }
            other => panic!("expected User, got {other:?}"),
        }
    }

    struct DeferEveryCall;

    #[async_trait::async_trait]
    impl ChatMiddleware for DeferEveryCall {
        async fn on_before_tool_call(&self, _: &ToolCallInfo, _: &Value) -> ToolDecision {
            ToolDecision::Defer {
                reason: "ask".into(),
            }
        }
    }

    /// Through the public API a resumed run cannot end in `Err` while a
    /// call of its step is still running, so the stream and its ledger
    /// are built by hand.
    #[tokio::test]
    async fn failed_resume_asks_for_the_text_of_the_call_in_flight() {
        use ailoop_core::testing::{ScriptedError, ScriptedModel};

        let call = vec![
            StreamChunk::ToolCallStarted {
                call_id: "t1".into(),
                name: "probe".into(),
            },
            StreamChunk::ToolCallFinished {
                call_id: "t1".into(),
                name: "probe".into(),
                args: json!({}),
            },
            StreamChunk::TurnFinished {
                reason: ailoop_core::FinishReason::ToolUse,
                usage: ailoop_core::Usage::default(),
                service_tier: None,
                model: None,
            },
        ];
        let mut chat = Conversation::builder(ScriptedModel::new([call]))
            .tool_dyn(Arc::new(FakeTool {
                name: "probe",
                tags: vec![],
            }))
            .middleware(Arc::new(DeferEveryCall))
            .stopped_result(|tool, why| Some(ToolResultContent::text(format!("{tool}: {why:?}"))))
            .build()
            .expect("build");
        chat.run("hi").await.expect("suspends");

        let ledger = ResumeLedger::default();
        ledger.started("t1");
        let stopped = chat.stopped_results();
        let restore = chat.suspension.take();
        let failure = RunError::new(
            EngineError::Model(ScriptedError("model down".into())),
            ailoop_core::Usage::default(),
            Vec::new(),
        );
        let mut stream: RunStream<'_, ScriptedModel> = RunStream {
            inner: futures::stream::iter([Err(failure)]).boxed(),
            suspension: &mut chat.suspension,
            restore,
            resumed: Some((ledger, stopped)),
            pending: None,
            done: false,
        };
        assert!(stream.next().await.expect("one item").is_err());
        drop(stream);

        chat.resume([]).await.expect("resumes");

        let results: Vec<_> = chat
            .messages()
            .iter()
            .filter_map(|message| match message {
                Message::User { blocks } => Some(blocks),
                _ => None,
            })
            .flatten()
            .filter(|block| matches!(block, UserBlock::ToolResult { .. }))
            .collect();
        let own = ToolResultContent::error("probe: InterruptedOnResume");
        assert_eq!(results, [&UserBlock::tool_result("t1", own)]);
    }
}
