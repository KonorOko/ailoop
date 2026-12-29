#![cfg(test)]

//! Contracts of the agent loop seen from outside: what a request
//! offers, when the history is compacted, what an aborted or resumed
//! step records and which chunks it emits, and which calls can still be
//! cancelled.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use ailoop::{
    AbortReason, AssistantBlock, CallState, CancellationToken, ChatMiddleware, ChatRequest,
    CompactionError, CompactionOutput, CompactionStrategy, CompletionModel, Conversation,
    EngineError, FinishReason, History, Message, Resume, ResumeDecision, RunConfig, RunControl,
    RunFinishedInfo, RunId, StepId, StepInfo, StreamChunk, SuspendedCall, Suspension, ToolCallInfo,
    ToolContext, ToolDecision, ToolDefinition, ToolDyn, ToolResultContent, Usage, UserBlock,
    advanced::run_chat,
};
use ailoop_core::testing::{ScriptedError, ScriptedModel, ScriptedTurn};
use ailoop_tools::ToolRegistry;
use async_trait::async_trait;
use futures::StreamExt;
use futures::stream::BoxStream;
use serde_json::{Value, json};

fn turn_finished(reason: FinishReason) -> StreamChunk {
    StreamChunk::TurnFinished {
        reason,
        usage: Usage::default(),
        service_tier: None,
        model: None,
    }
}

fn call_chunks(id: &str, name: &str) -> [StreamChunk; 2] {
    [
        StreamChunk::ToolCallStarted {
            call_id: id.into(),
            name: name.into(),
        },
        StreamChunk::ToolCallFinished {
            call_id: id.into(),
            name: name.into(),
            args: json!({}),
        },
    ]
}

fn tool_turn(calls: &[(&str, &str)]) -> Vec<StreamChunk> {
    let mut chunks: Vec<StreamChunk> = calls
        .iter()
        .flat_map(|(id, name)| call_chunks(id, name))
        .collect();
    chunks.push(turn_finished(FinishReason::ToolUse));
    chunks
}

fn text_turn(text: &str) -> Vec<StreamChunk> {
    vec![
        StreamChunk::TextDelta { delta: text.into() },
        turn_finished(FinishReason::EndTurn),
    ]
}

#[derive(Default)]
struct Work {
    name: &'static str,
    reply: String,
    activates: Option<&'static str>,
    token: Mutex<Option<CancellationToken>>,
    runs: AtomicUsize,
}

impl Work {
    fn new(name: &'static str) -> Arc<Self> {
        Arc::new(Self {
            name,
            reply: "done".into(),
            ..Self::default()
        })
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

    fn concurrency_safe(&self) -> bool {
        true
    }

    async fn call(&self, _: Value, ctx: &ToolContext) -> ToolResultContent {
        self.runs.fetch_add(1, Ordering::SeqCst);
        *self.token.lock().unwrap() = Some(ctx.cancellation().clone());
        if let Some(name) = self.activates {
            ctx.tools().activate(name).expect("registered tool");
        }
        ToolResultContent::text(self.reply.clone())
    }
}

fn registry(tools: &[Arc<Work>]) -> ToolRegistry {
    let mut registry = ToolRegistry::new();
    for tool in tools {
        registry.register(tool.clone()).expect("unique name");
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

fn results(messages: &[Message]) -> Vec<(String, ToolResultContent)> {
    messages
        .iter()
        .filter_map(|message| match message {
            Message::User { blocks } => Some(blocks),
            _ => None,
        })
        .flatten()
        .filter_map(|block| match block {
            UserBlock::ToolResult {
                call_id, content, ..
            } => Some((call_id.clone(), content.clone())),
            _ => None,
        })
        .collect()
}

fn result_chunk_ids(chunks: &[StreamChunk]) -> Vec<&str> {
    chunks
        .iter()
        .filter_map(|chunk| match chunk {
            StreamChunk::ToolResult { call_id, .. } => Some(call_id.as_str()),
            _ => None,
        })
        .collect()
}

#[derive(Default)]
struct Offered(Mutex<Vec<Vec<String>>>);

#[async_trait]
impl ChatMiddleware for Offered {
    async fn on_chat_request(&self, _: &StepInfo, req: &mut ChatRequest) {
        let names = req.tools.iter().flatten().map(|t| t.name.clone()).collect();
        self.0.lock().unwrap().push(names);
    }
}

#[tokio::test]
async fn a_tool_activated_mid_run_is_offered_on_the_next_turn() {
    let enable = Arc::new(Work {
        name: "enable",
        activates: Some("hidden"),
        ..Work::default()
    });
    let mut tools = registry(&[enable, Work::new("hidden")]);
    tools.deactivate("hidden").expect("registered tool");
    let offered = Arc::new(Offered::default());
    let mut config = RunConfig::default();
    config.middlewares = vec![offered.clone()];
    let model = ScriptedModel::new([tool_turn(&[("t1", "enable")]), text_turn("end")]);

    run(&model, vec![Message::user("hi")], &tools, config).await;

    assert_eq!(
        *offered.0.lock().unwrap(),
        [vec!["enable"], vec!["enable", "hidden"]]
    );
}

#[derive(Default)]
struct SeesCancelled {
    tool: Option<Arc<Work>>,
    at_close: Mutex<Vec<bool>>,
}

#[async_trait]
impl ChatMiddleware for SeesCancelled {
    async fn on_run_finished(&self, _: &RunFinishedInfo<'_>) {
        let tool = self.tool.as_ref().expect("a tool to watch");
        let token = tool.token.lock().unwrap().clone().expect("the tool ran");
        self.at_close.lock().unwrap().push(token.is_cancelled());
    }
}

#[tokio::test]
async fn closing_hooks_of_a_run_out_of_iterations_see_the_tools_cancelled() {
    let work = Work::new("work");
    let tools = registry(std::slice::from_ref(&work));
    let watcher = Arc::new(SeesCancelled {
        tool: Some(work),
        ..SeesCancelled::default()
    });
    let mut config = RunConfig::default();
    config.max_iterations = 1;
    config.middlewares = vec![watcher.clone()];
    let model = ScriptedModel::new([tool_turn(&[("t1", "work")])]);

    run(&model, vec![Message::user("hi")], &tools, config).await;

    assert_eq!(*watcher.at_close.lock().unwrap(), [true]);
}

fn suspended(states: [(&str, CallState); 2]) -> (Vec<Message>, Suspension) {
    let blocks = states
        .iter()
        .map(|(id, _)| AssistantBlock::tool_call(*id, "work", json!({})))
        .collect();
    let messages = vec![Message::user("hi"), Message::Assistant { blocks }];
    let calls = states
        .into_iter()
        .map(|(id, state)| SuspendedCall::new(id, "work", json!({}), state))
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

#[tokio::test]
async fn an_answered_call_of_a_resume_aborted_before_its_step_gets_no_second_chunk() {
    let kept = ToolResultContent::text("kept");
    let answered = CallState::Answered {
        content: kept.clone(),
    };
    let (messages, suspension) = suspended([("t1", answered), ("t2", deferred())]);
    let decisions = [("t2".to_string(), ResumeDecision::Approve)];
    let mut config = RunConfig::default();
    config.resume = Some(Resume::new(suspension, decisions).expect("matching decisions"));
    config.max_iterations = 0;
    let model = ScriptedModel::new(Vec::<Vec<StreamChunk>>::new());

    let chunks = run(&model, messages, &registry(&[Work::new("work")]), config).await;

    assert_eq!(result_chunk_ids(&chunks), ["t2"]);
    let recorded = results(run_finished(&chunks).1);
    assert_eq!(recorded[0], ("t1".to_string(), kept));
    assert_eq!(recorded[1].0, "t2");
}

#[tokio::test]
async fn a_deferred_call_whose_decision_was_removed_is_denied() {
    let (messages, suspension) = suspended([("t1", deferred()), ("t2", CallState::Waiting)]);
    let decisions = [("t1".to_string(), ResumeDecision::Approve)];
    let mut resume = Resume::new(suspension, decisions).expect("matching decisions");
    resume.decisions.clear();
    let mut config = RunConfig::default();
    config.resume = Some(resume);
    let work = Work::new("work");
    let tools = registry(std::slice::from_ref(&work));
    let model = ScriptedModel::new([text_turn("end")]);

    let chunks = run(&model, messages, &tools, config).await;

    let recorded = results(run_finished(&chunks).1);
    assert_eq!(
        recorded[0],
        (
            "t1".to_string(),
            ToolResultContent::error("Tool denied: no decision was given")
        )
    );
    assert_eq!(work.runs.load(Ordering::SeqCst), 1, "only the waiting call");
}

struct DefersFirstAndCancelsInAfter(CancellationToken);

#[async_trait]
impl ChatMiddleware for DefersFirstAndCancelsInAfter {
    async fn on_before_tool_call(&self, call: &ToolCallInfo, _: &Value) -> ToolDecision {
        if call.call_id == "t1" {
            ToolDecision::Defer {
                reason: "ask".into(),
            }
        } else {
            ToolDecision::Continue
        }
    }

    async fn on_after_tool_call(&self, call: &ToolCallInfo, _: &Value, _: &ToolResultContent) {
        if call.call_id == "t3" {
            self.0.cancel();
            std::future::pending::<()>().await;
        }
    }
}

#[tokio::test(start_paused = true)]
async fn results_of_an_aborted_step_follow_the_order_of_its_calls() {
    let token = CancellationToken::new();
    let mut config = RunConfig::default();
    config.tool_concurrency = 3;
    config.cancellation = Some(token.clone());
    config.middlewares = vec![Arc::new(DefersFirstAndCancelsInAfter(token))];
    let calls = [("t1", "work"), ("t2", "work"), ("t3", "work")];
    let model = ScriptedModel::new([tool_turn(&calls)]);

    let chunks = run(
        &model,
        vec![Message::user("hi")],
        &registry(&[Work::new("work")]),
        config,
    )
    .await;

    let (reason, new_messages) = run_finished(&chunks);
    assert_eq!(reason, &FinishReason::Aborted(AbortReason::Cancelled));
    let ids: Vec<String> = results(new_messages).into_iter().map(|r| r.0).collect();
    assert_eq!(ids, ["t1", "t2", "t3"]);
}

/// Streams an unfinished call and some text, then nothing, ever.
struct Stalls;

#[async_trait]
impl CompletionModel for Stalls {
    type Error = ScriptedError;

    fn name(&self) -> &str {
        "stalls"
    }

    fn model(&self) -> &str {
        "stalls"
    }

    async fn chat_stream(
        &self,
        _: ChatRequest,
    ) -> Result<BoxStream<'static, Result<StreamChunk, Self::Error>>, Self::Error> {
        let chunks = [
            StreamChunk::ToolCallStarted {
                call_id: "t1".into(),
                name: "work".into(),
            },
            StreamChunk::TextDelta {
                delta: "partial".into(),
            },
        ];
        Ok(futures::stream::iter(chunks.map(Ok))
            .chain(futures::stream::pending())
            .boxed())
    }
}

struct CancelsOnText(CancellationToken);

#[async_trait]
impl ChatMiddleware for CancelsOnText {
    async fn on_chunk(&self, chunk: &StreamChunk) {
        if matches!(chunk, StreamChunk::TextDelta { .. }) {
            self.0.cancel();
        }
    }
}

#[tokio::test]
async fn an_abort_mid_stream_keeps_the_text_and_drops_the_unfinished_call() {
    let token = CancellationToken::new();
    let mut config = RunConfig::default();
    config.cancellation = Some(token.clone());
    config.middlewares = vec![Arc::new(CancelsOnText(token))];
    let tools = ToolRegistry::new();

    let chunks: Vec<StreamChunk> = run_chat(&Stalls, vec![Message::user("hi")], &tools, config)
        .await
        .expect("run_chat should start")
        .map(|chunk| chunk.expect("no error"))
        .collect()
        .await;

    let blocks = vec![AssistantBlock::text("partial")];
    assert_eq!(run_finished(&chunks).1, [Message::Assistant { blocks }]);
}

#[tokio::test]
async fn text_before_a_tool_call_keeps_its_place() {
    let mut turn = vec![StreamChunk::TextDelta {
        delta: "first".into(),
    }];
    turn.extend(tool_turn(&[("t1", "work")]));
    let model = ScriptedModel::new([turn, text_turn("end")]);
    let tools = registry(&[Work::new("work")]);

    let chunks = run(
        &model,
        vec![Message::user("hi")],
        &tools,
        RunConfig::default(),
    )
    .await;

    let blocks = vec![
        AssistantBlock::text("first"),
        AssistantBlock::tool_call("t1", "work", json!({})),
    ];
    assert_eq!(run_finished(&chunks).1[0], Message::Assistant { blocks });
}

#[tokio::test]
async fn assistant_blocks_replay_in_the_order_they_streamed() {
    let model = ScriptedModel::new([vec![
        StreamChunk::TextDelta {
            delta: "first".into(),
        },
        StreamChunk::ReasoningDelta {
            delta: "why".into(),
        },
        StreamChunk::ReasoningFinished {
            signature: Some("sig".into()),
        },
        StreamChunk::TextDelta {
            delta: "second".into(),
        },
        StreamChunk::RedactedReasoningBlock {
            data: "opaque".into(),
        },
        turn_finished(FinishReason::EndTurn),
    ]]);

    let chunks = run(
        &model,
        vec![Message::user("hi")],
        &ToolRegistry::new(),
        RunConfig::default(),
    )
    .await;

    let blocks = vec![
        AssistantBlock::text("first"),
        AssistantBlock::Reasoning {
            text: "why".into(),
            signature: Some("sig".into()),
        },
        AssistantBlock::text("second"),
        AssistantBlock::RedactedReasoning {
            data: "opaque".into(),
        },
    ];
    assert_eq!(run_finished(&chunks).1, [Message::Assistant { blocks }]);
}

struct CancelsUnrunnable {
    control: RunControl,
    cancelled: Mutex<Vec<bool>>,
}

#[async_trait]
impl ChatMiddleware for CancelsUnrunnable {
    async fn on_before_tool_call(&self, _: &ToolCallInfo, _: &Value) -> ToolDecision {
        let mut cancelled = self.cancelled.lock().unwrap();
        for id in ["malformed", "unfinished"] {
            cancelled.push(self.control.cancel_tool(id));
        }
        ToolDecision::Continue
    }
}

#[tokio::test]
async fn a_call_that_cannot_run_is_not_cancellable_once_the_turn_ends() {
    let control = RunControl::new();
    let gate = Arc::new(CancelsUnrunnable {
        control: control.clone(),
        cancelled: Mutex::default(),
    });
    let mut config = RunConfig::default();
    config.control = Some(control);
    config.middlewares = vec![gate.clone()];
    let mut turn = Vec::from(call_chunks("t1", "work"));
    turn.extend([
        StreamChunk::ToolCallStarted {
            call_id: "malformed".into(),
            name: "work".into(),
        },
        StreamChunk::ToolCallMalformed {
            call_id: "malformed".into(),
            name: "work".into(),
            raw: "{".into(),
            error: "eof".into(),
        },
        StreamChunk::ToolCallStarted {
            call_id: "unfinished".into(),
            name: "work".into(),
        },
        turn_finished(FinishReason::ToolUse),
    ]);
    let model = ScriptedModel::new([turn, text_turn("end")]);

    run(
        &model,
        vec![Message::user("hi")],
        &registry(&[Work::new("work")]),
        config,
    )
    .await;

    assert_eq!(*gate.cancelled.lock().unwrap(), [false, false]);
}

struct CancelsOnStart {
    control: RunControl,
    cancelled: Mutex<Vec<bool>>,
}

#[async_trait]
impl ChatMiddleware for CancelsOnStart {
    async fn on_chunk(&self, chunk: &StreamChunk) {
        if let StreamChunk::ToolCallStarted { call_id, .. } = chunk {
            let cancelled = self.control.cancel_tool(call_id);
            self.cancelled.lock().unwrap().push(cancelled);
        }
    }
}

#[tokio::test]
async fn a_call_is_cancellable_from_the_on_chunk_of_its_start() {
    let control = RunControl::new();
    let observer = Arc::new(CancelsOnStart {
        control: control.clone(),
        cancelled: Mutex::default(),
    });
    let mut config = RunConfig::default();
    config.control = Some(control);
    config.middlewares = vec![observer.clone()];
    let model = ScriptedModel::new([tool_turn(&[("t1", "work")]), text_turn("end")]);

    run(
        &model,
        vec![Message::user("hi")],
        &registry(&[Work::new("work")]),
        config,
    )
    .await;

    assert_eq!(*observer.cancelled.lock().unwrap(), [true]);
}

/// Says when it was called, then never answers.
#[derive(Default)]
struct Hangs(tokio::sync::Notify);

#[async_trait]
impl ToolDyn for Hangs {
    fn name(&self) -> &str {
        "work"
    }

    fn tool_definition(&self) -> ToolDefinition {
        ToolDefinition::new(
            "work",
            "test tool",
            json!({"type":"object","properties":{}}),
            vec![],
        )
    }

    async fn call(&self, _: Value, _: &ToolContext) -> ToolResultContent {
        self.0.notify_one();
        std::future::pending().await
    }
}

#[tokio::test]
async fn no_call_stays_cancellable_after_the_stream_is_dropped() {
    let control = RunControl::new();
    let mut config = RunConfig::default();
    config.control = Some(control.clone());
    let tool = Arc::new(Hangs::default());
    let mut tools = ToolRegistry::new();
    tools.register(tool.clone()).expect("unique name");
    let model = ScriptedModel::new([tool_turn(&[("t1", "work")])]);
    let mut stream = run_chat(&model, vec![Message::user("hi")], &tools, config)
        .await
        .expect("run_chat should start");
    let drive = async { while stream.next().await.is_some() {} };
    tokio::select! {
        () = drive => panic!("the run ended with its tool still running"),
        () = tool.0.notified() => {}
    }

    drop(stream);

    assert!(!control.cancel_tool("t1"));
}

#[tokio::test]
async fn no_call_stays_cancellable_after_the_run_fails() {
    let control = RunControl::new();
    let mut config = RunConfig::default();
    config.control = Some(control.clone());
    let started = StreamChunk::ToolCallStarted {
        call_id: "t1".into(),
        name: "work".into(),
    };
    let turn: ScriptedTurn = Ok(vec![Ok(started), Err(ScriptedError("permanent".into()))]);
    let model = ScriptedModel::with_turns([turn]);
    let tools = registry(&[Work::new("work")]);

    let chunks: Vec<_> = run_chat(&model, vec![Message::user("hi")], &tools, config)
        .await
        .expect("run_chat should start")
        .collect()
        .await;

    assert!(matches!(chunks.last(), Some(Err(_))), "the run must fail");
    assert!(!control.cancel_tool("t1"));
}

/// What a [`Counted`] strategy does with each request to compact.
#[derive(Clone, Copy)]
enum Compacts {
    Nothing,
    Refuses,
    DropsFirst,
}

struct Counted {
    compacts: Compacts,
    calls: Arc<AtomicUsize>,
}

#[async_trait]
impl CompactionStrategy for Counted {
    fn name(&self) -> &'static str {
        "counted"
    }

    async fn compact(
        &self,
        messages: &[Message],
        pinned: &[bool],
        _: usize,
    ) -> Result<CompactionOutput, CompactionError> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        let from = match self.compacts {
            Compacts::Refuses => return Err(CompactionError::NotEnoughHistory),
            Compacts::Nothing => 0,
            Compacts::DropsFirst => 1,
        };
        Ok(CompactionOutput::new(
            messages[from..].to_vec(),
            pinned[from..].to_vec(),
        ))
    }
}

fn counted(compacts: Compacts) -> (Box<Counted>, Arc<AtomicUsize>) {
    let calls = Arc::new(AtomicUsize::new(0));
    let strategy = Counted {
        compacts,
        calls: calls.clone(),
    };
    (Box::new(strategy), calls)
}

async fn run_compacting(
    compacts: Compacts,
    prompt: &str,
    turns: Vec<Vec<StreamChunk>>,
    reply: &str,
) -> (FinishReason, usize) {
    let (strategy, calls) = counted(compacts);
    let work = Arc::new(Work {
        name: "work",
        reply: reply.into(),
        ..Work::default()
    });
    let mut chat = Conversation::builder(ScriptedModel::new(turns))
        .history(History::builder(50).strategy(strategy))
        .compact_between_iterations(true)
        .tool_dyn(work)
        .build()
        .expect("build");
    let outcome = chat.run(prompt).await.expect("run");
    (outcome.finish_reason, calls.load(Ordering::SeqCst))
}

#[tokio::test]
async fn a_compaction_that_stays_over_budget_is_not_tried_again_between_iterations() {
    let turns = vec![
        tool_turn(&[("t1", "work")]),
        tool_turn(&[("t2", "work")]),
        text_turn("end"),
    ];

    let (_, calls) = run_compacting(Compacts::Nothing, &"q".repeat(400), turns, "done").await;

    assert_eq!(calls, 2, "before the run and once between iterations");
}

#[tokio::test]
async fn a_compaction_that_progresses_but_stays_over_budget_is_not_tried_again_between_iterations()
{
    let turns = vec![
        tool_turn(&[("t1", "work")]),
        tool_turn(&[("t2", "work")]),
        tool_turn(&[("t3", "work")]),
        text_turn("end"),
    ];
    let (strategy, calls) = counted(Compacts::DropsFirst);
    let work = Arc::new(Work {
        name: "work",
        reply: "r".repeat(400),
        ..Work::default()
    });
    let mut chat = Conversation::builder(ScriptedModel::new(turns))
        .history(History::builder(50).strategy(strategy))
        .compact_between_iterations(true)
        .tool_dyn(work)
        .build()
        .expect("build");
    for i in 0..6 {
        chat.push_message(Message::user(format!("question number {i} of six")));
    }

    chat.run("hi").await.expect("run");

    assert_eq!(
        calls.load(Ordering::SeqCst),
        1,
        "once between iterations, and not before the run"
    );
}

#[tokio::test]
async fn the_first_step_is_not_compacted_a_second_time() {
    let turns = vec![text_turn("end")];

    let (_, calls) = run_compacting(Compacts::Nothing, &"q".repeat(400), turns, "done").await;

    assert_eq!(calls, 1);
}

#[tokio::test]
async fn nothing_to_drop_between_iterations_neither_fails_the_run_nor_is_tried_again() {
    let turns = vec![
        tool_turn(&[("t1", "work")]),
        tool_turn(&[("t2", "work")]),
        text_turn("end"),
    ];

    let (reason, calls) = run_compacting(Compacts::Refuses, "hi", turns, &"r".repeat(400)).await;

    assert_eq!(reason, FinishReason::EndTurn);
    assert_eq!(calls, 1);
}

#[derive(Default)]
struct RequestSteps(Mutex<Vec<StepId>>);

#[async_trait]
impl ChatMiddleware for RequestSteps {
    async fn on_chat_request(&self, step: &StepInfo, _: &mut ChatRequest) {
        self.0.lock().unwrap().push(step.step_id.clone());
    }
}

#[tokio::test]
async fn an_overflow_is_recovered_once_per_step_under_the_same_step_id() {
    let overflow = || -> ScriptedTurn { Err(ScriptedError("context_overflow".into())) };
    let steps = Arc::new(RequestSteps::default());
    let (strategy, _) = counted(Compacts::DropsFirst);
    let mut chat = Conversation::builder(ScriptedModel::with_turns([
        overflow(),
        overflow(),
        overflow(),
    ]))
    .history(History::builder(10_000).strategy(strategy))
    .middleware(steps.clone())
    .build()
    .expect("build");
    for i in 0..4 {
        chat.push_message(Message::user(format!("question {i}")));
        chat.push_message(Message::assistant_text(format!("answer {i}")));
    }

    let error = chat.run("hi").await.expect_err("still too long");

    assert!(matches!(error.kind(), EngineError::ContextOverflow(_)));
    let steps = steps.0.lock().unwrap();
    assert_eq!(steps.len(), 2);
    assert_eq!(steps[0], steps[1]);
}
