#![cfg(test)]

//! What the model reads for a call the engine cut off or did not run:
//! the tool's `stopped_result`, else the run's, else the engine's own
//! text. Each hook is asked once, and only for a result that is
//! recorded. A call with `CancelPolicy::Await` that is waited for keeps
//! what it returned.

use std::sync::{Arc, Mutex};
use std::time::Duration;

use ailoop::{
    AbortReason, BackgroundConfig, BackgroundToolResult, CallState, CancelPolicy,
    CancellationToken, ChatMiddleware, Conversation, ConversationBuilder, EngineStop, FinishReason,
    Message, Resume, ResumeDecision, RunConfig, RunControl, RunOptions, StreamChunk, Suspension,
    ToolCallInfo, ToolDecision, ToolDefinition, ToolResultBlock, ToolResultContent, Usage,
    UserBlock, advanced::run_chat,
};
use ailoop_core::testing::ScriptedModel;
use ailoop_tools::{ToolContext, ToolDyn, ToolRegistry};
use futures::StreamExt;
use serde_json::{Value, json};
use tokio::sync::{Notify, mpsc};

const TIMEOUT: Duration = Duration::from_secs(10);

const BEFORE_RUN: &str = "Tool not run: cancelled by the caller";
const WHILE_RUNNING: &str =
    "Tool cancelled by the caller while running; it may have partly completed";
const IN_BACKGROUND: &str =
    "Background tool call cancelled by the caller; it may have partly completed";
const INTERRUPTED: &str = "Tool interrupted while running: the resumed run ended before it \
                           finished; it may have partly completed";

fn not_run(reason: &AbortReason) -> String {
    format!("Tool not run: the run was aborted ({reason})")
}

fn aborted_while_running(reason: &AbortReason) -> String {
    format!("the run was aborted ({reason}) while it ran; it may have partly completed")
}

fn withheld(reason: &AbortReason) -> String {
    format!("Tool result withheld: the run was aborted ({reason}) before its output was processed")
}

/// Which of the two hooks answers. Below `Tool` the tool's one returns
/// `None`; at `Engine` both do. The run's hook answers at `Tool` too, so
/// that the tool's winning shows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Level {
    Tool,
    Run,
    Engine,
}

const LEVELS: [Level; 3] = [Level::Tool, Level::Run, Level::Engine];

/// `(hook, tool name, why)` of one question to a `stopped_result`.
type Asked = (&'static str, String, EngineStop);

#[derive(Clone)]
struct Rig {
    level: Level,
    log: Arc<Mutex<Vec<Asked>>>,
    control: RunControl,
}

impl Rig {
    fn new(level: Level) -> Self {
        Self {
            level,
            log: Arc::default(),
            control: RunControl::new(),
        }
    }

    fn ask(&self, hook: &'static str, name: &str, why: &EngineStop) {
        self.log
            .lock()
            .unwrap()
            .push((hook, name.to_owned(), why.clone()));
    }

    fn asked(&self) -> Vec<Asked> {
        self.log.lock().unwrap().clone()
    }

    /// The questions expected for these cut calls, in order. A name
    /// outside the catalog (`ghost`) has no tool to ask.
    fn questions(&self, calls: &[(&str, EngineStop)]) -> Vec<Asked> {
        let mut questions = Vec::new();
        for (name, why) in calls {
            if *name != "ghost" {
                questions.push(("tool", (*name).to_owned(), why.clone()));
            }
            if *name == "ghost" || self.level != Level::Tool {
                questions.push(("run", (*name).to_owned(), why.clone()));
            }
        }
        questions
    }

    /// The result expected for a cut call to `name`.
    fn expected(&self, name: &str, engine: &str) -> ToolResultContent {
        match self.level {
            Level::Tool if name != "ghost" => ToolResultContent::error(format!("tool: {name}")),
            Level::Tool | Level::Run => ToolResultContent::error(format!("run: {name}")),
            Level::Engine => ToolResultContent::error(engine),
        }
    }

    /// The run's hook. It answers with `is_error: false`, which the
    /// engine overrides.
    fn fallback(
        &self,
    ) -> impl Fn(&str, &EngineStop) -> Option<ToolResultContent> + Send + Sync + 'static {
        let rig = self.clone();
        move |name, why| {
            rig.ask("run", name, why);
            (rig.level != Level::Engine).then(|| ToolResultContent::text(format!("run: {name}")))
        }
    }

    fn config(&self, mw: &Arc<Mw>) -> RunConfig {
        let mut config = RunConfig::default();
        config.control = Some(self.control.clone());
        config.middlewares = vec![mw.clone()];
        config.stopped_result = Some(Arc::new(self.fallback()));
        config
    }

    fn tool(&self, name: &'static str, does: Does) -> Probe {
        Probe {
            name,
            does,
            rig: self.clone(),
            safe: false,
            awaits: false,
            backgroundable: false,
            started: Notify::new(),
        }
    }

    fn cancel_when_started(&self, tool: &Arc<Probe>, call: &'static str) {
        let (control, tool) = (self.control.clone(), tool.clone());
        tokio::spawn(async move {
            tool.started.notified().await;
            assert!(control.cancel_tool(call), "{call} should be cancellable");
        });
    }
}

enum Does {
    Return,
    /// Never returns, and never looks at its token.
    Hang,
    /// Returns once its token fires.
    Finish,
    /// Cancels the call with this id, then returns.
    Cancel(&'static str),
    /// Cancels its own token, then never returns.
    CancelItself,
}

struct Probe {
    name: &'static str,
    does: Does,
    rig: Rig,
    safe: bool,
    awaits: bool,
    backgroundable: bool,
    started: Notify,
}

#[async_trait::async_trait]
impl ToolDyn for Probe {
    fn name(&self) -> &str {
        self.name
    }
    fn tool_definition(&self) -> ToolDefinition {
        ToolDefinition::new(self.name, "test tool", json!({"type": "object"}), vec![])
    }
    fn concurrency_safe(&self) -> bool {
        self.safe
    }
    fn backgroundable(&self) -> bool {
        self.backgroundable
    }
    fn cancel_policy(&self) -> CancelPolicy {
        if self.awaits {
            CancelPolicy::Await
        } else {
            CancelPolicy::Race
        }
    }
    fn stopped_result(&self, why: &EngineStop) -> Option<ToolResultContent> {
        self.rig.ask("tool", self.name, why);
        (self.rig.level == Level::Tool)
            .then(|| ToolResultContent::text(format!("tool: {}", self.name)))
    }
    async fn call(&self, _: Value, ctx: &ToolContext) -> ToolResultContent {
        self.started.notify_one();
        match self.does {
            Does::Return => {}
            Does::Hang => std::future::pending().await,
            Does::Finish => ctx.cancellation().cancelled().await,
            Does::Cancel(call) => assert!(self.rig.control.cancel_tool(call)),
            Does::CancelItself => {
                ctx.cancellation().cancel();
                std::future::pending().await
            }
        }
        ToolResultContent::text("finished")
    }
}

enum Gate {
    Cancel(&'static str),
    Defer,
    CancelThenDefer(&'static str),
    Terminate,
}

/// Gates the calls listed in `gates`, by call id. Its `after` `_mut`
/// hook records what it saw and appends `edited`, or never returns when
/// `stalls`.
#[derive(Default)]
struct Mw {
    control: RunControl,
    gates: Vec<(&'static str, Gate)>,
    stalls: bool,
    seen: Mutex<Vec<(String, ToolResultContent)>>,
}

impl Mw {
    fn seen(&self) -> Vec<(String, ToolResultContent)> {
        self.seen.lock().unwrap().clone()
    }
}

#[async_trait::async_trait]
impl ChatMiddleware for Mw {
    async fn on_before_tool_call(&self, call: &ToolCallInfo, _: &Value) -> ToolDecision {
        let gate = self.gates.iter().find(|(id, _)| *id == call.call_id);
        match gate.map(|(_, gate)| gate) {
            Some(Gate::Cancel(id)) => {
                assert!(self.control.cancel_tool(id));
                ToolDecision::Continue
            }
            Some(Gate::Defer) => ToolDecision::Defer {
                reason: "ask".into(),
            },
            Some(Gate::CancelThenDefer(id)) => {
                assert!(self.control.cancel_tool(id));
                ToolDecision::Defer {
                    reason: "ask".into(),
                }
            }
            Some(Gate::Terminate) => ToolDecision::Terminate {
                reason: "stop".into(),
            },
            None => ToolDecision::Continue,
        }
    }
    async fn on_after_tool_call_mut(
        &self,
        call: &ToolCallInfo,
        _: &Value,
        result: &mut ToolResultContent,
    ) {
        if self.stalls {
            std::future::pending::<()>().await;
        }
        self.seen
            .lock()
            .unwrap()
            .push((call.call_id.clone(), result.clone()));
        result.blocks.push(ToolResultBlock::text("edited"));
    }
}

fn mw(rig: &Rig, gates: Vec<(&'static str, Gate)>) -> Arc<Mw> {
    Arc::new(Mw {
        control: rig.control.clone(),
        gates,
        ..Mw::default()
    })
}

/// `content` after [`Mw`]'s `after` hook.
fn edited(mut content: ToolResultContent) -> ToolResultContent {
    content.blocks.push(ToolResultBlock::text("edited"));
    content
}

fn registry<const N: usize>(tools: [&Arc<Probe>; N]) -> ToolRegistry {
    let mut registry = ToolRegistry::new();
    for tool in tools {
        registry.register(tool.clone()).unwrap();
    }
    registry
}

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

fn text_turn() -> Vec<StreamChunk> {
    vec![
        StreamChunk::TextDelta {
            delta: "done".into(),
        },
        StreamChunk::TurnFinished {
            reason: FinishReason::EndTurn,
            usage: Usage::default(),
            service_tier: None,
            model: None,
        },
    ]
}

fn model(calls: &[(&str, &str)]) -> ScriptedModel {
    ScriptedModel::new([tool_calls_turn(calls), text_turn()])
}

async fn run(
    model: &ScriptedModel,
    messages: Vec<Message>,
    registry: &ToolRegistry,
    config: RunConfig,
) -> Vec<StreamChunk> {
    run_chat(model, messages, registry, config)
        .await
        .expect("run starts")
        .map(|c| c.expect("no error"))
        .collect()
        .await
}

async fn collect(
    calls: &[(&str, &str)],
    registry: &ToolRegistry,
    config: RunConfig,
) -> Vec<StreamChunk> {
    run(&model(calls), vec![Message::user("hi")], registry, config).await
}

/// The content and `cancelled` mark of the call's `ToolResult` chunk.
fn chunk_of<'a>(chunks: &'a [StreamChunk], call: &str) -> (&'a ToolResultContent, bool) {
    chunks
        .iter()
        .find_map(|c| match c {
            StreamChunk::ToolResult {
                call_id,
                content,
                cancelled,
                ..
            } if call_id == call => Some((content, *cancelled)),
            _ => None,
        })
        .unwrap_or_else(|| panic!("no ToolResult for {call}"))
}

fn tool_results(messages: &[Message]) -> Vec<(String, ToolResultContent)> {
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

/// The results the run committed, in order.
fn committed(chunks: &[StreamChunk]) -> Vec<(String, ToolResultContent)> {
    let Some(StreamChunk::RunFinished { new_messages, .. }) = chunks.last() else {
        panic!("stream must end in RunFinished");
    };
    tool_results(new_messages)
}

fn results(expected: &[(&str, &ToolResultContent)]) -> Vec<(String, ToolResultContent)> {
    expected
        .iter()
        .map(|(id, content)| ((*id).to_owned(), (*content).clone()))
        .collect()
}

#[tokio::test]
async fn cancelled_before_its_turn_is_not_given_to_the_after_hooks() {
    for level in LEVELS {
        let rig = Rig::new(level);
        let first = Arc::new(rig.tool("first", Does::Cancel("t2")));
        let probe = Arc::new(rig.tool("probe", Does::Return));
        let mw = mw(&rig, vec![]);
        let calls = [("t1", "first"), ("t2", "probe")];
        let chunks = collect(&calls, &registry([&first, &probe]), rig.config(&mw)).await;

        let expected = rig.expected("probe", BEFORE_RUN);
        assert_eq!(chunk_of(&chunks, "t2"), (&expected, true), "{level:?}");
        assert_eq!(committed(&chunks)[1].1, expected);
        assert_eq!(mw.seen().len(), 1, "only t1 reaches the after hooks");
        assert_eq!(
            rig.asked(),
            rig.questions(&[("probe", EngineStop::CancelledBeforeRun)])
        );
    }
}

#[tokio::test]
async fn cancelled_during_its_gates_goes_through_the_after_hooks() {
    for level in LEVELS {
        let rig = Rig::new(level);
        let probe = Arc::new(rig.tool("probe", Does::Return));
        let mw = mw(&rig, vec![("t1", Gate::Cancel("t1"))]);
        let calls = [("t1", "probe")];
        let chunks = collect(&calls, &registry([&probe]), rig.config(&mw)).await;

        let own = rig.expected("probe", BEFORE_RUN);
        assert_eq!(mw.seen(), results(&[("t1", &own)]), "{level:?}");
        assert_eq!(chunk_of(&chunks, "t1"), (&edited(own), true));
        assert_eq!(
            rig.asked(),
            rig.questions(&[("probe", EngineStop::CancelledBeforeRun)])
        );
    }
}

#[tokio::test]
async fn cancelled_between_its_gates_and_its_turn_to_run() {
    for level in LEVELS {
        let rig = Rig::new(level);
        let mut first = rig.tool("first", Does::Return);
        let mut second = rig.tool("second", Does::Return);
        (first.safe, second.safe) = (true, true);
        let (first, second) = (Arc::new(first), Arc::new(second));
        let mw = mw(&rig, vec![("t2", Gate::Cancel("t1"))]);
        let mut config = rig.config(&mw);
        config.tool_concurrency = 2;
        let calls = [("t1", "first"), ("t2", "second")];
        let chunks = collect(&calls, &registry([&first, &second]), config).await;

        let own = rig.expected("first", BEFORE_RUN);
        assert_eq!(chunk_of(&chunks, "t1"), (&edited(own), true), "{level:?}");
        assert_eq!(
            rig.asked(),
            rig.questions(&[("first", EngineStop::CancelledBeforeRun)])
        );
    }
}

#[tokio::test]
async fn cancelled_call_of_a_suspending_step_is_answered_in_the_suspension() {
    for level in LEVELS {
        let rig = Rig::new(level);
        let first = Arc::new(rig.tool("first", Does::Return));
        let probe = Arc::new(rig.tool("probe", Does::Return));
        let mw = mw(&rig, vec![("t1", Gate::CancelThenDefer("t2"))]);
        let calls = [("t1", "first"), ("t2", "probe")];
        let chunks = collect(&calls, &registry([&first, &probe]), rig.config(&mw)).await;

        let expected = rig.expected("probe", BEFORE_RUN);
        assert_eq!(chunk_of(&chunks, "t2"), (&expected, true), "{level:?}");
        let state = &suspension(&chunks).calls[1].state;
        assert_eq!(
            *state,
            CallState::Answered {
                content: expected.clone()
            }
        );
        assert!(mw.seen().is_empty());
        assert_eq!(
            rig.asked(),
            rig.questions(&[("probe", EngineStop::CancelledBeforeRun)])
        );
    }
}

fn suspension(chunks: &[StreamChunk]) -> Suspension {
    chunks
        .iter()
        .find_map(|c| match c {
            StreamChunk::RunSuspended { suspension, .. } => Some(suspension.clone()),
            _ => None,
        })
        .expect("RunSuspended")
}

/// Suspends on the `calls`, all deferred in one batch, and returns the
/// history and the `Resume` approving them.
async fn suspend(calls: &[(&str, &str)], registry: &ToolRegistry) -> (Vec<Message>, Resume) {
    let gates = Arc::new(Mw {
        gates: vec![("t1", Gate::Defer), ("t2", Gate::Defer)],
        ..Mw::default()
    });
    let mut config = RunConfig::default();
    config.middlewares = vec![gates];
    config.tool_concurrency = 2;
    let chunks = collect(calls, registry, config).await;
    let Some(StreamChunk::RunFinished { new_messages, .. }) = chunks.last() else {
        panic!("stream must end in RunFinished");
    };
    let mut messages = vec![Message::user("hi")];
    messages.extend(new_messages.iter().cloned());
    let approvals = calls
        .iter()
        .map(|(id, _)| ((*id).to_owned(), ResumeDecision::Approve));
    let resume = Resume::new(suspension(&chunks), approvals).expect("every call decided");
    (messages, resume)
}

#[tokio::test]
async fn approved_call_cancelled_before_its_turn_on_resume() {
    for level in LEVELS {
        let rig = Rig::new(level);
        let mut first = rig.tool("first", Does::Cancel("t2"));
        let mut probe = rig.tool("probe", Does::Return);
        (first.safe, probe.safe) = (true, true);
        let registry = registry([&Arc::new(first), &Arc::new(probe)]);
        let (messages, resume) = suspend(&[("t1", "first"), ("t2", "probe")], &registry).await;
        assert!(rig.asked().is_empty());

        let mw = mw(&rig, vec![]);
        let mut config = rig.config(&mw);
        config.resume = Some(resume);
        let model = ScriptedModel::new([text_turn()]);
        let chunks = run(&model, messages, &registry, config).await;

        let own = rig.expected("probe", BEFORE_RUN);
        assert_eq!(chunk_of(&chunks, "t2"), (&edited(own), true), "{level:?}");
        assert_eq!(
            rig.asked(),
            rig.questions(&[("probe", EngineStop::CancelledBeforeRun)])
        );
    }
}

#[tokio::test]
async fn approved_calls_of_a_run_aborted_before_the_step_are_not_run() {
    for level in LEVELS {
        let rig = Rig::new(level);
        let probe = Arc::new(rig.tool("probe", Does::Return));
        let registry = registry([&probe]);
        let (messages, resume) = suspend(&[("t1", "probe")], &registry).await;

        let mw = mw(&rig, vec![]);
        let mut config = rig.config(&mw);
        config.resume = Some(resume);
        let cancellation = CancellationToken::new();
        cancellation.cancel();
        config.cancellation = Some(cancellation);
        let model = ScriptedModel::new([text_turn()]);
        let chunks = run(&model, messages, &registry, config).await;

        let reason = AbortReason::Cancelled;
        let expected = rig.expected("probe", &not_run(&reason));
        assert_eq!(chunk_of(&chunks, "t1"), (&expected, false), "{level:?}");
        assert_eq!(
            rig.asked(),
            rig.questions(&[("probe", EngineStop::NotRun(reason))])
        );
    }
}

#[tokio::test]
async fn cancelled_while_running_goes_through_the_after_hooks() {
    for level in LEVELS {
        let rig = Rig::new(level);
        let probe = Arc::new(rig.tool("probe", Does::Hang));
        let mw = mw(&rig, vec![]);
        rig.cancel_when_started(&probe, "t1");
        let calls = [("t1", "probe")];
        let chunks = collect(&calls, &registry([&probe]), rig.config(&mw)).await;

        let own = rig.expected("probe", WHILE_RUNNING);
        assert_eq!(mw.seen(), results(&[("t1", &own)]), "{level:?}");
        assert_eq!(chunk_of(&chunks, "t1"), (&edited(own.clone()), true));
        assert_eq!(committed(&chunks), results(&[("t1", &edited(own))]));
        assert_eq!(
            rig.asked(),
            rig.questions(&[("probe", EngineStop::CancelledWhileRunning)])
        );
    }
}

/// A running call, one waiting its turn and one to a name outside the
/// catalog, in a run that aborts for `reason` while the first one runs.
async fn check_abort_while_running(level: Level, reason: AbortReason) {
    let rig = Rig::new(level);
    let hang = Arc::new(rig.tool("hang", Does::Hang));
    let probe = Arc::new(rig.tool("probe", Does::Return));
    let mw = mw(&rig, vec![]);
    let mut config = rig.config(&mw);
    if reason == AbortReason::Cancelled {
        let cancellation = CancellationToken::new();
        config.cancellation = Some(cancellation.clone());
        let hang = hang.clone();
        tokio::spawn(async move {
            hang.started.notified().await;
            cancellation.cancel();
        });
    } else {
        config.timeout = Some(TIMEOUT);
    }
    let calls = [("t1", "hang"), ("t2", "probe"), ("t3", "ghost")];
    let chunks = collect(&calls, &registry([&hang, &probe]), config).await;

    let expected = [
        rig.expected("hang", &aborted_while_running(&reason)),
        rig.expected("probe", &not_run(&reason)),
        rig.expected("ghost", &not_run(&reason)),
    ];
    let expected = results(&[
        ("t1", &expected[0]),
        ("t2", &expected[1]),
        ("t3", &expected[2]),
    ]);
    assert_eq!(committed(&chunks), expected, "{level:?}");
    for (call, content) in &expected {
        assert_eq!(chunk_of(&chunks, call), (content, false));
    }
    assert!(mw.seen().is_empty(), "no after hook for the engine's text");
    assert_eq!(
        rig.asked(),
        rig.questions(&[
            ("hang", EngineStop::AbortedWhileRunning(reason.clone())),
            ("probe", EngineStop::NotRun(reason.clone())),
            ("ghost", EngineStop::NotRun(reason)),
        ])
    );
}

#[tokio::test(start_paused = true)]
async fn run_timeout_while_a_call_runs() {
    for level in LEVELS {
        check_abort_while_running(level, AbortReason::Timeout(TIMEOUT)).await;
    }
}

#[tokio::test(start_paused = true)]
async fn run_cancelled_while_a_call_runs() {
    for level in LEVELS {
        check_abort_while_running(level, AbortReason::Cancelled).await;
    }
}

#[tokio::test]
async fn gate_terminating_the_run_leaves_every_call_not_run() {
    for level in LEVELS {
        let rig = Rig::new(level);
        let mut first = rig.tool("first", Does::Return);
        let mut second = rig.tool("second", Does::Return);
        (first.safe, second.safe) = (true, true);
        let (first, second) = (Arc::new(first), Arc::new(second));
        let mw = mw(&rig, vec![("t2", Gate::Terminate)]);
        let mut config = rig.config(&mw);
        config.tool_concurrency = 2;
        let calls = [("t1", "first"), ("t2", "second"), ("t3", "ghost")];
        let chunks = collect(&calls, &registry([&first, &second]), config).await;

        let reason = AbortReason::tool_terminated("second", "t2", "stop");
        let expected = [
            rig.expected("first", &not_run(&reason)),
            rig.expected("second", &not_run(&reason)),
            rig.expected("ghost", &not_run(&reason)),
        ];
        assert_eq!(
            committed(&chunks),
            results(&[
                ("t1", &expected[0]),
                ("t2", &expected[1]),
                ("t3", &expected[2]),
            ]),
            "{level:?}"
        );
        assert!(mw.seen().is_empty());
        assert_eq!(
            rig.asked(),
            rig.questions(&[
                ("first", EngineStop::NotRun(reason.clone())),
                ("second", EngineStop::NotRun(reason.clone())),
                ("ghost", EngineStop::NotRun(reason)),
            ])
        );
    }
}

#[tokio::test(start_paused = true)]
async fn output_the_after_hooks_did_not_finish_is_withheld() {
    for level in LEVELS {
        for awaits in [false, true] {
            let rig = Rig::new(level);
            let does = if awaits { Does::Finish } else { Does::Return };
            let mut probe = rig.tool("probe", does);
            probe.awaits = awaits;
            let probe = Arc::new(probe);
            if awaits {
                rig.cancel_when_started(&probe, "t1");
            }
            let mw = Arc::new(Mw {
                stalls: true,
                ..Mw::default()
            });
            let mut config = rig.config(&mw);
            config.timeout = Some(TIMEOUT);
            let calls = [("t1", "probe")];
            let chunks = collect(&calls, &registry([&probe]), config).await;

            let reason = AbortReason::Timeout(TIMEOUT);
            let expected = rig.expected("probe", &withheld(&reason));
            assert_eq!(chunk_of(&chunks, "t1"), (&expected, awaits), "{level:?}");
            assert_eq!(committed(&chunks), results(&[("t1", &expected)]));
            assert_eq!(
                rig.asked(),
                rig.questions(&[("probe", EngineStop::ResultWithheld(reason))])
            );
        }
    }
}

fn background(
    rig: &Rig,
    mw: &Arc<Mw>,
) -> (RunConfig, mpsc::UnboundedReceiver<BackgroundToolResult>) {
    let (tx, rx) = mpsc::unbounded_channel();
    let mut config = rig.config(mw);
    config.background = BackgroundConfig::new().on_result(move |result| {
        let _sent = tx.send(result);
    });
    (config, rx)
}

/// Runs one backgroundable call that is moved once it starts, then
/// cancelled after the run ended, and returns its real result.
async fn cancel_in_background(rig: &Rig, probe: Arc<Probe>, mw: &Arc<Mw>) -> BackgroundToolResult {
    let (config, mut delivered) = background(rig, mw);
    let mover = {
        let (control, probe) = (rig.control.clone(), probe.clone());
        tokio::spawn(async move {
            probe.started.notified().await;
            assert!(control.background_tool("t1"));
        })
    };
    collect(&[("t1", "probe")], &registry([&probe]), config).await;
    mover.await.unwrap();
    assert!(rig.asked().is_empty(), "moving a call asks nothing");
    assert!(rig.control.cancel_background_tool("t1"));
    delivered.recv().await.expect("result")
}

#[tokio::test]
async fn cancelled_in_background_goes_through_the_after_hooks() {
    for level in LEVELS {
        let rig = Rig::new(level);
        let mut probe = rig.tool("probe", Does::Hang);
        probe.backgroundable = true;
        let mw = mw(&rig, vec![]);
        let result = cancel_in_background(&rig, Arc::new(probe), &mw).await;

        let own = rig.expected("probe", IN_BACKGROUND);
        assert_eq!(result.content, edited(own.clone()), "{level:?}");
        assert!(result.cancelled);
        assert_eq!(mw.seen().last(), Some(&("t1".to_owned(), own)));
        assert_eq!(
            rig.asked(),
            rig.questions(&[("probe", EngineStop::CancelledInBackground)])
        );
    }
}

#[tokio::test]
async fn call_cancelling_its_own_token_is_answered_as_cancelled() {
    for backgroundable in [false, true] {
        for level in LEVELS {
            let rig = Rig::new(level);
            let mut probe = rig.tool("probe", Does::CancelItself);
            probe.backgroundable = backgroundable;
            let mw = mw(&rig, vec![]);
            let (config, _delivered) = background(&rig, &mw);
            let calls = [("t1", "probe")];
            let chunks = collect(&calls, &registry([&Arc::new(probe)]), config).await;

            let own = rig.expected("probe", WHILE_RUNNING);
            assert_eq!(chunk_of(&chunks, "t1"), (&edited(own), true), "{level:?}");
            assert_eq!(
                rig.asked(),
                rig.questions(&[("probe", EngineStop::CancelledWhileRunning)])
            );
        }
    }
}

#[tokio::test(start_paused = true)]
async fn run_cancelled_after_a_call_cancelled_its_own_token_answers_it_as_aborted() {
    for backgroundable in [false, true] {
        let rig = Rig::new(Level::Tool);
        let mut probe = rig.tool("probe", Does::CancelItself);
        (probe.safe, probe.backgroundable) = (true, backgroundable);
        let mut hang = rig.tool("hang", Does::Hang);
        hang.safe = true;
        let hang = Arc::new(hang);
        let mw = mw(&rig, vec![]);
        let cancellation = CancellationToken::new();
        let mut config = rig.config(&mw);
        config.cancellation = Some(cancellation.clone());
        config.tool_concurrency = 2;
        let started = hang.clone();
        tokio::spawn(async move {
            started.started.notified().await;
            tokio::time::sleep(TIMEOUT).await;
            cancellation.cancel();
        });
        let calls = [("t1", "probe"), ("t2", "hang")];
        let chunks = collect(&calls, &registry([&Arc::new(probe), &hang]), config).await;

        let reason = AbortReason::Cancelled;
        let expected = [
            rig.expected("probe", &aborted_while_running(&reason)),
            rig.expected("hang", &aborted_while_running(&reason)),
        ];
        assert_eq!(
            committed(&chunks),
            results(&[("t1", &expected[0]), ("t2", &expected[1])]),
            "{backgroundable}"
        );
        assert!(mw.seen().is_empty());
        assert_eq!(
            rig.asked(),
            rig.questions(&[
                ("probe", EngineStop::AbortedWhileRunning(reason.clone())),
                ("hang", EngineStop::AbortedWhileRunning(reason)),
            ])
        );
    }
}

#[tokio::test(start_paused = true)]
async fn cancelled_call_whose_after_hook_stalls_keeps_its_stop_text() {
    for backgroundable in [false, true] {
        for level in LEVELS {
            let rig = Rig::new(level);
            let mut probe = rig.tool("probe", Does::Hang);
            probe.backgroundable = backgroundable;
            let probe = Arc::new(probe);
            rig.cancel_when_started(&probe, "t1");
            let mw = Arc::new(Mw {
                stalls: true,
                ..Mw::default()
            });
            let mut config = rig.config(&mw);
            config.timeout = Some(TIMEOUT);
            let calls = [("t1", "probe")];
            let chunks = collect(&calls, &registry([&probe]), config).await;

            let own = rig.expected("probe", WHILE_RUNNING);
            assert_eq!(chunk_of(&chunks, "t1"), (&own, true), "{level:?}");
            assert_eq!(committed(&chunks), results(&[("t1", &own)]));
            assert_eq!(
                rig.asked(),
                rig.questions(&[("probe", EngineStop::CancelledWhileRunning)])
            );
        }
    }
}

#[tokio::test]
async fn await_call_waited_for_keeps_its_result_after_cancel_tool() {
    for backgroundable in [false, true] {
        let rig = Rig::new(Level::Tool);
        let mut probe = rig.tool("probe", Does::Finish);
        (probe.awaits, probe.backgroundable) = (true, backgroundable);
        let probe = Arc::new(probe);
        let mw = mw(&rig, vec![]);
        rig.cancel_when_started(&probe, "t1");
        let calls = [("t1", "probe")];
        let chunks = collect(&calls, &registry([&probe]), rig.config(&mw)).await;

        let returned = edited(ToolResultContent::text("finished"));
        assert_eq!(chunk_of(&chunks, "t1"), (&returned, true));
        assert!(rig.asked().is_empty());
    }
}

#[tokio::test]
async fn await_call_waited_for_keeps_its_result_after_the_run_is_cancelled() {
    for backgroundable in [false, true] {
        let rig = Rig::new(Level::Tool);
        let mut probe = rig.tool("probe", Does::Finish);
        (probe.awaits, probe.backgroundable) = (true, backgroundable);
        let probe = Arc::new(probe);
        let mw = mw(&rig, vec![]);
        let cancellation = CancellationToken::new();
        let mut config = rig.config(&mw);
        config.cancellation = Some(cancellation.clone());
        let started = probe.clone();
        tokio::spawn(async move {
            started.started.notified().await;
            cancellation.cancel();
        });
        let calls = [("t1", "probe")];
        let chunks = collect(&calls, &registry([&probe]), config).await;

        let returned = edited(ToolResultContent::text("finished"));
        assert_eq!(committed(&chunks), results(&[("t1", &returned)]));
        assert!(rig.asked().is_empty());
    }
}

#[tokio::test]
async fn await_call_moved_to_the_background_keeps_its_result_when_cancelled() {
    let rig = Rig::new(Level::Tool);
    let mut probe = rig.tool("probe", Does::Finish);
    (probe.awaits, probe.backgroundable) = (true, true);
    let mw = mw(&rig, vec![]);
    let result = cancel_in_background(&rig, Arc::new(probe), &mw).await;

    assert_eq!(result.content, edited(ToolResultContent::text("finished")));
    assert!(result.cancelled);
    assert!(rig.asked().is_empty());
}

#[tokio::test(start_paused = true)]
async fn await_call_dropped_by_the_timeout_is_asked_about() {
    for backgroundable in [false, true] {
        for level in LEVELS {
            let rig = Rig::new(level);
            let mut probe = rig.tool("probe", Does::Hang);
            (probe.awaits, probe.backgroundable) = (true, backgroundable);
            let mw = mw(&rig, vec![]);
            let mut config = rig.config(&mw);
            config.timeout = Some(TIMEOUT);
            let calls = [("t1", "probe")];
            let chunks = collect(&calls, &registry([&Arc::new(probe)]), config).await;

            let reason = AbortReason::Timeout(TIMEOUT);
            let expected = rig.expected("probe", &aborted_while_running(&reason));
            assert_eq!(chunk_of(&chunks, "t1"), (&expected, false), "{level:?}");
            assert_eq!(
                rig.asked(),
                rig.questions(&[("probe", EngineStop::AbortedWhileRunning(reason))])
            );
        }
    }
}

#[tokio::test]
async fn await_call_cancelled_before_it_started_is_asked_about() {
    for level in LEVELS {
        let rig = Rig::new(level);
        let first = Arc::new(rig.tool("first", Does::Cancel("t2")));
        let mut probe = rig.tool("probe", Does::Return);
        probe.awaits = true;
        let mw = mw(&rig, vec![]);
        let calls = [("t1", "first"), ("t2", "probe")];
        let registry = registry([&first, &Arc::new(probe)]);
        let chunks = collect(&calls, &registry, rig.config(&mw)).await;

        let expected = rig.expected("probe", BEFORE_RUN);
        assert_eq!(chunk_of(&chunks, "t2"), (&expected, true), "{level:?}");
        assert_eq!(
            rig.asked(),
            rig.questions(&[("probe", EngineStop::CancelledBeforeRun)])
        );
    }
}

#[tokio::test]
async fn conversation_fallback_reaches_the_history() {
    let rig = Rig::new(Level::Run);
    let probe = Arc::new(rig.tool("probe", Does::Return));
    let mut chat = Conversation::builder(model(&[("t1", "probe")]))
        .tool_dyn(probe)
        .middleware(mw(&rig, vec![("t1", Gate::Terminate)]))
        .stopped_result(rig.fallback())
        .build()
        .expect("build");
    let outcome = chat.run("hi").await.expect("run");

    let reason = AbortReason::tool_terminated("probe", "t1", "stop");
    let expected = results(&[("t1", &ToolResultContent::error("run: probe"))]);
    assert_eq!(tool_results(&outcome.new_messages), expected);
    assert_eq!(tool_results(chat.messages()), expected);
    assert_eq!(
        rig.asked(),
        rig.questions(&[("probe", EngineStop::NotRun(reason))])
    );
}

/// A conversation suspended on `t2`, the deferred call to `probe`: `t1`
/// already has its result and `t3` waits for its turn.
async fn suspended_chat(rig: &Rig, probe: &Arc<Probe>) -> (Conversation<ScriptedModel>, Arc<Mw>) {
    let mw = mw(rig, vec![("t2", Gate::Defer)]);
    let calls = [("t1", "first"), ("t2", "probe"), ("t3", "later")];
    let mut chat = Conversation::builder(model(&calls))
        .tool_dyn(Arc::new(rig.tool("first", Does::Return)))
        .tool_dyn(probe.clone())
        .tool_dyn(Arc::new(rig.tool("later", Does::Return)))
        .middleware(mw.clone())
        .stopped_result(rig.fallback())
        .build()
        .expect("build");
    chat.run("hi").await.expect("suspends");
    assert!(rig.asked().is_empty());
    (chat, mw)
}

/// What `first` and `later` return, before and after [`Mw`]'s hook.
fn finished() -> (ToolResultContent, ToolResultContent) {
    let raw = ToolResultContent::text("finished");
    (raw.clone(), edited(raw))
}

#[tokio::test(start_paused = true)]
async fn dropped_resume_asks_about_the_call_in_flight_only() {
    for level in LEVELS {
        for awaits in [false, true] {
            let rig = Rig::new(level);
            let mut probe = rig.tool("probe", Does::Hang);
            probe.awaits = awaits;
            let probe = Arc::new(probe);
            let (mut chat, mw) = suspended_chat(&rig, &probe).await;

            let approve = [("t2".into(), ResumeDecision::Approve)];
            let mut stream = chat
                .resume_stream(approve, RunOptions::new())
                .await
                .expect("starts");
            loop {
                tokio::select! {
                    biased;
                    () = probe.started.notified() => break,
                    chunk = stream.next() => {
                        chunk.expect("the call starts").expect("no error");
                    }
                }
            }
            assert!(rig.asked().is_empty());
            drop(stream);

            let own = rig.expected("probe", INTERRUPTED);
            let (raw, first) = finished();
            let states: Vec<_> = chat
                .suspension()
                .expect("put back")
                .calls
                .iter()
                .map(|call| call.state.clone())
                .collect();
            assert_eq!(
                states,
                [
                    CallState::Answered {
                        content: first.clone()
                    },
                    CallState::Answered {
                        content: own.clone()
                    },
                    CallState::Waiting,
                ],
                "{level:?}, awaits: {awaits}"
            );
            let questions = rig.questions(&[("probe", EngineStop::InterruptedOnResume)]);
            assert_eq!(rig.asked(), questions);
            assert_eq!(mw.seen(), results(&[("t1", &raw)]));

            tokio::time::timeout(TIMEOUT, chat.resume([]))
                .await
                .expect("the interrupted call does not run again")
                .expect("resumes");
            assert_eq!(
                tool_results(chat.messages()),
                results(&[("t1", &first), ("t2", &own), ("t3", &first)])
            );
            assert_eq!(rig.asked(), questions);
        }
    }
}

#[tokio::test]
async fn resume_aborted_before_its_step_skips_the_after_hooks() {
    for level in LEVELS {
        let rig = Rig::new(level);
        let probe = Arc::new(rig.tool("probe", Does::Return));
        let (mut chat, mw) = suspended_chat(&rig, &probe).await;
        let cancellation = CancellationToken::new();
        cancellation.cancel();

        let outcome = chat
            .resume_with_options(
                [("t2".into(), ResumeDecision::Approve)],
                RunOptions::new().cancellation(cancellation),
            )
            .await
            .expect("an abort is not an error");

        let reason = AbortReason::Cancelled;
        let engine = not_run(&reason);
        let (raw, first) = finished();
        let own = rig.expected("probe", &engine);
        let later = rig.expected("later", &engine);
        assert_eq!(
            tool_results(&outcome.new_messages),
            results(&[("t1", &first), ("t2", &own), ("t3", &later)]),
            "{level:?}"
        );
        let why = EngineStop::NotRun(reason);
        assert_eq!(
            rig.asked(),
            rig.questions(&[("probe", why.clone()), ("later", why)])
        );
        assert_eq!(mw.seen(), results(&[("t1", &raw)]));
    }
}

#[tokio::test]
async fn abandoned_suspension_asks_about_the_calls_with_no_result() {
    let reason = " the user said \"no\"\n";
    for level in LEVELS {
        let rig = Rig::new(level);
        let probe = Arc::new(rig.tool("probe", Does::Return));
        let (mut chat, mw) = suspended_chat(&rig, &probe).await;

        chat.abandon_suspension(reason).expect("abandons");

        let engine = format!("Tool not run: {reason}");
        let (raw, first) = finished();
        let own = rig.expected("probe", &engine);
        let later = rig.expected("later", &engine);
        assert_eq!(
            tool_results(chat.messages()),
            results(&[("t1", &first), ("t2", &own), ("t3", &later)]),
            "{level:?}"
        );
        let why = EngineStop::AbandonedSuspension {
            reason: reason.into(),
        };
        assert_eq!(
            rig.asked(),
            rig.questions(&[("probe", why.clone()), ("later", why)])
        );
        assert_eq!(mw.seen(), results(&[("t1", &raw)]));
    }
}

#[tokio::test]
async fn abandoned_call_to_a_tool_that_is_gone_asks_the_conversation_only() {
    for level in LEVELS {
        let rig = Rig::new(level);
        let mut chat = Conversation::builder(model(&[("t1", "ghost")]))
            .tool_dyn(Arc::new(rig.tool("ghost", Does::Return)))
            .middleware(mw(&rig, vec![("t1", Gate::Defer)]))
            .build()
            .expect("build");
        chat.run("hi").await.expect("suspends");
        let mut restored = ConversationBuilder::from_snapshot(model(&[]), chat.snapshot())
            .stopped_result(rig.fallback())
            .build()
            .expect("build");

        restored.abandon_suspension("gone").expect("abandons");

        let expected = rig.expected("ghost", "Tool not run: gone");
        assert_eq!(
            tool_results(restored.messages()),
            results(&[("t1", &expected)]),
            "{level:?}"
        );
        let why = EngineStop::AbandonedSuspension {
            reason: "gone".into(),
        };
        assert_eq!(rig.asked(), rig.questions(&[("ghost", why)]));
    }
}
