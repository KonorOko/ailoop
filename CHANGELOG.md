# Changelog

All notable changes to this project are documented here.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [1.0.0-rc.8] — 2026-12-29

This release adds a provider-agnostic error kind, a model with its type
erased, and control over what happens when a tool call is cut short.
`ailoop-openai` is published for the first time: it talks to OpenAI,
Azure OpenAI and compatible servers, and replaces `ailoop-azure-openai`,
which is removed. The breaking changes affect code that builds or fully
destructures `StreamChunk::TurnFinished`, that matches Anthropic's
`"refusal"` stop reason or its exhausted-credit error, that sends a
`ReasoningEffort` to an Anthropic model under an alias or relies on what
`Minimal` and `Budget(n)` send, that passes a huge `timeout` such as
`Duration::MAX` to mean "no limit", that aborts runs on a Tokio runtime
without timers, that connects to an MCP server with a protocol version
`rmcp` does not know, or that uses Azure OpenAI. A project that stays on
1.0.0-rc.7 has to pin every `ailoop` crate. The MSRV is still 1.88.
Every entry describes the change against 1.0.0-rc.7; the Migration
section at the end has the before/after snippets.

### Added

- `ProviderErrorKind` and `ProviderError::kind()` say what went wrong at
  the provider without downcasting the adapter's error: `Network`,
  `Auth`, `Permission`, `RateLimited`, `Unavailable`, `QuotaExhausted`,
  `ContextOverflow`, `RequestTooLarge`, `ContentFilter`, `ModelNotFound`,
  `Unsupported(Capability)`, `Interrupted`, `InvalidRequest` and `Other`.
  The enum is `Copy`, `#[non_exhaustive]` and carries no data: how long
  to wait stays in `Retryable::retry_classification()`, so combine the
  two. `Capability` (`Images`, `Tools`) is `#[non_exhaustive]` too. Both
  are re-exported from `ailoop`.
  - `is_context_overflow()` now defaults to `kind() == ContextOverflow`,
    so an adapter implements only `kind()`. `kind()` defaults to `Other`,
    so an existing impl that overrides only `is_context_overflow()` keeps
    compiling and behaving the same.
  - `AnthropicError` implements it. HTTP envelopes and mid-stream error
    events map from their typed kind
    (`AnthropicApiErrorKind::provider_kind()`), and a body that is not an
    error envelope maps from its status (401, 403, 404, 413, 429, 5xx).
    `Http` and an SSE transport failure are `Network`; other SSE
    failures, `Json` and `Config` are `Other`.
- `EngineError::provider_kind()` and `RunError::provider_kind()` return
  the provider's kind for `EngineError::Model` and
  `EngineError::ContextOverflow`, and `None` for the other variants.
- `CompactionError::SummarizationFailed` has a `kind` field, the
  summarizer error's `ProviderErrorKind`, read with
  `CompactionError::provider_kind()`. `summarization_failed_from` fills
  it; `summarization_failed` leaves it `None`.
- `ScriptedError` markers for every kind: `network`, `auth`,
  `permission`, `rate_limited`, `unavailable`, `quota`,
  `context_overflow`, `request_too_large`, `content_filter`,
  `model_not_found`, `unsupported:images`, `unsupported:tools`,
  `interrupted`, `invalid_request` and `other`. A marker counts only at
  the start of the message, alone or followed by `:`, so
  `"network outage"` is not `network`. `Retryable` reads them the way a
  real adapter classifies the kind: `network`, `rate_limited`,
  `unavailable` and `interrupted` are transient, with an optional
  `:<ms>` delay in milliseconds, and the rest are permanent.
  `ScriptedError::of(kind, Option<Duration>)` writes the marker. In a
  message that does not start with a marker, the older `permanent`,
  `transient[:<ms>]` and `context_overflow` still work anywhere; one that
  does is classified by the marker alone (see "Changed" below).
- New crate `ailoop-openai`: a Chat Completions adapter for OpenAI,
  Azure OpenAI and the servers that speak the same API, such as
  OpenRouter, Ollama, LM Studio, vLLM and llama.cpp. It streams text,
  tool calls and the visible reasoning of local models, and sends images
  as `data:` URIs.
  - `OpenAIClient::new(base_url)` takes any base URL, and the key is
    optional, so a local server works without one. `openai`,
    `openrouter`, `ollama`, `lm_studio` and `from_env`
    (`OPENAI_BASE_URL`, `OPENAI_API_KEY`) are shortcuts. `header`,
    `http_client`, `stream_usage` and `max_tokens_field` adjust the
    requests; `MaxTokensField` says whether the output limit is sent as
    `max_tokens` or `max_completion_tokens`, the default for OpenAI and
    Azure.
  - `OpenAIClient::azure(endpoint, AzureAuth)` targets an Azure
    resource's v1 API (`{endpoint}/openai/v1`), and
    `OpenAIClient::azure_from_env()` reads the `AZURE_OPENAI_*`
    variables. `AzureAuth` is `ApiKey` (sent as `api-key:`), `Token` or
    `Provider(Arc<dyn TokenProvider>)`, and `CachingTokenProvider` caches
    the tokens of another provider.
  - `OpenAIClient::list_models` reads `GET /models` into `ModelInfo`
    values. On Azure it lists base models, not deployments.
  - `OpenAIClient::model_capabilities` says whether a model accepts
    images and tools when the server states it (OpenRouter's listing,
    Ollama's `/api/show`, LM Studio's `/api/v1/models`, the last two only
    for local servers), and leaves the answer unknown otherwise. On Azure
    it answers unknown without sending a request.
  - `OpenAIChatModel::with_capabilities(ModelCapabilities)` records what
    a model accepts, so that `CompletionModel::supports` answers with it.
    Pass what `model_capabilities` returned, or a value built with
    `ModelCapabilities::new`. Nothing is inferred from the model's name.
  - `OpenAIError` implements `ProviderError::kind()`. A connection
    failure is `Network`, and `OpenAIClient::is_local()` tells a local
    server that is not running apart from a missing network. A failed
    connection to a local or private address (`OpenAIError::Unreachable`
    with `local: true`) is `Permanent`, so `RetryingModel` does not retry
    it; to any other address it is transient. Quota and
    credit errors (OpenAI's `insufficient_quota`, OpenRouter's 402) are
    `QuotaExhausted`, and "does not support images/tools" is
    `Unsupported(Capability)`. The retry delay comes from `Retryable`,
    read from `retry-after-ms`, `retry-after` or OpenAI's
    `x-ratelimit-reset-*` headers.
  - A stream that ends without `[DONE]` or a `finish_reason` is
    `OpenAIError::Interrupted`, not a complete answer. `[DONE]` without a
    `finish_reason` is a normal end, because some local servers never
    send one.
- `BoxedModel`, a `CompletionModel` with its type erased, for code that
  picks a provider at runtime and stores the models in one field, `Vec`
  or map. `BoxedModel::new(model)` takes any model whose error
  implements `ProviderError` and `Retryable`. The model sits behind an
  `Arc`, so `clone()` is cheap and clones share it. Wrapping a
  `BoxedModel` again adds no layer. Re-exported from `ailoop`.
- `BoxedError`, the error of a `BoxedModel`, from opening the stream and
  mid-stream alike. It reads `kind()` and `retry_classification()` once,
  when it wraps the original error, so `RetryingModel<BoxedModel>`
  retries and `SummarizeStrategy<BoxedModel>` compacts exactly like the
  typed model. `Display` is the original error's text, `source()` is the
  original error, and `downcast_ref`, `downcast` and `into_inner` give
  it back. A compaction error from a boxed summarizer has the
  `BoxedError` as its `source()`, one level above the adapter's error.
- `CompletionModel::supports(Capability) -> Option<bool>`: whether a
  model accepts images or tools, asked without knowing the adapter.
  `None` means the adapter does not know, and is the default, so existing
  implementations keep compiling. It answers from what the adapter
  already knows, without going to the network, and does not change what
  requests send. `BoxedModel` and `RetryingModel` forward it; a wrapper of
  your own around a `CompletionModel` should forward it too, or it answers
  `None` whatever the inner model says.
  - `ailoop-anthropic` answers from the model id: `Some(true)` for images
    and tools on Claude 3 and later (`opus`, `sonnet`, `haiku`, `fable`
    and `mythos`, in their bare, dated, Vertex and Bedrock spellings),
    `None` for any other id. Never `Some(false)`.
  - `ailoop-openai` answers what `OpenAIChatModel::with_capabilities` was
    given, `None` without it.
- `ReasoningEffort::XHigh` and `ReasoningEffort::Max`. On adaptive
  Anthropic models they send `"xhigh"` and `"max"` (`XHigh` is sent as
  `"high"` to Claude Opus 4.6 and Sonnet 4.6, which predate it); on
  legacy models they send `budget_tokens` 32768 and 65536. Chat
  Completions (`ailoop-openai`, Azure included) sends both as `"high"`.
- `AnthropicChatModel::thinking_mode(ThinkingMode::Budget | Adaptive)`
  forces the wire shape for ids the model list cannot read, such as an
  alias behind a proxy.
- `AnthropicChatModel::server_fallbacks(true)` opts into Anthropic's
  server-side fallbacks: every request sends the
  `server-side-fallback-2026-07-01` beta header and `"fallbacks":
  "default"`, so a request a safety classifier declines is re-run on the
  model Anthropic recommends for that refusal category. It is sent for
  every model id and never dropped silently. A `fallbacks` key in
  `additional_params` replaces `"default"`.
- `AnthropicClient::list_models` lists the models the API key can use,
  from `GET /v1/models`, following the pagination to the last page. Each
  one is an `AnthropicModelInfo` (`#[non_exhaustive]`) with `id`,
  `display_name`, `created_at` and, when the server reports them,
  `images`, `max_input_tokens` and `max_tokens`. The endpoint does not say
  whether a model accepts tools. The URL is the messages URL with
  `messages` replaced by `models`; `AnthropicClient::with_models_url` sets
  another one, for a proxy with a different layout. `list_models` fails
  with `AnthropicError::Config`, before sending anything, when the models
  URL is not a valid `http` or `https` URL, or when none was set and the
  messages URL does not end in `/messages`; and also when the server
  answers 404, which means it has no model list at that URL. A list that
  says there are more pages but gives no cursor, or repeats one, is
  `AnthropicError::Json`.
- `CancelPolicy` (`Race`, the default, or `Await`) in `ailoop-tools`,
  re-exported from `ailoop`: what the engine does with a running tool
  call when that call is cancelled. `Race` drops the call; `Await` fires
  its token, waits for it to return and records what it returned. A
  tool reports it through `ToolDyn::cancel_policy` (default `Race`); a
  typed `Tool` sets `const CANCEL_POLICY`, which the blanket impl
  forwards, and `#[ailoop_tool(cancel_await)]` sets it to `Await`.
  `TimeoutTool` forwards the policy of the tool it wraps; `McpTool` and
  `SubAgentTool` stay `Race`. See the `ailoop-tools` README.
  With an `Await` tool:
  - `RunControl::cancel_tool` and `RunControl::cancel_background_tool`
    fire the call's token and wait for it. The call's result is what the
    tool returned, with `cancelled = true` (on `StreamChunk::ToolResult`
    or `BackgroundToolResult`), instead of the engine's cancellation
    error.
  - Cancelling the run through `RunConfig::cancellation` waits for the
    `Await` calls that were running and records their real results, with
    `cancelled = true`, before the run ends as aborted. The `Race` calls
    of the same step are dropped, and the calls still waiting for their
    turn do not start.
  - The run timeout never waits: it drops an `Await` call like a `Race`
    one, also when it passes while the run's cancellation is waiting (the
    run then ends as `Aborted(Timeout)`). A dropped run stream drops
    every running call, whatever its policy.
- `StreamChunk::ToolResult` has a `cancelled: bool` field, set when
  `RunControl::cancel_tool` stopped the call or the run's cancellation
  waited for a `CancelPolicy::Await` call, and
  `StreamChunk::cancelled_tool_result` builds it with `cancelled` set
  (`StreamChunk::tool_result` leaves it unset). The variant was already
  `#[non_exhaustive]`. `JsonTracer` writes the field to every
  `tool_result` line, like on `background_tool_finished`.
- What the model reads when the engine cuts off a tool call or does not
  run it can be changed, per tool and per conversation. `EngineStop`, in
  `ailoop-core` and re-exported from `ailoop`, says why the call was
  stopped: `CancelledBeforeRun`, `CancelledWhileRunning`,
  `NotRun(AbortReason)`, `AbortedWhileRunning(AbortReason)`,
  `ResultWithheld(AbortReason)`, `InterruptedOnResume`,
  `CancelledInBackground` and `AbandonedSuspension { reason }`. It is
  `#[non_exhaustive]`. The text comes from the first of these that gives
  one:
  1. The tool: `ToolDyn::stopped_result`, `Tool::stopped_result` (which
     the blanket impl forwards) or `#[ailoop_tool(stopped_result =
     path)]`, with a `fn(&EngineStop) -> Option<ToolResultContent>`.
     `TimeoutTool` forwards the one of the tool it wraps.
  2. The conversation: `ConversationBuilder::stopped_result`, or
     `RunConfig::stopped_result` without a `Conversation`. It also
     receives the tool's name.
  3. The engine's own text, when both return `None` (the default).

  The result is always recorded with `is_error: true`. Neither is called
  when the engine waits for a `CancelPolicy::Await` call and records what
  it returned. Both may run inside a `Drop`, so they must not block or
  panic. See the `ailoop-tools` README.
- `Tool::invalid_args` and `Tool::render_error`: a typed tool chooses what
  the model reads when the arguments of a call don't deserialize and when
  `call` returns `Err`. They return a `ToolResultContent`, whose blocks
  are kept and which is always recorded with `is_error: true`. The
  defaults are the texts from before, `Invalid args: {err}` and the
  error's `Display`, so nothing changes for a tool that does not
  implement them. See the `ailoop-tools` README.
- `ailoop-mcp`: `McpConnection::discover_tools` lists the server's tools
  like `list_tools`, in the same order, with what the server says about
  each. A `DiscoveredTool` (`#[non_exhaustive]`) has the `tool` to
  register, its `name` at the server, its `title` and its
  `read_only_hint` (`None` when the server did not say). The title and
  the hint are the server's claims, not a guarantee.

### Changed (BREAKING)

- `StreamChunk::TurnFinished` has a new `model: Option<String>` field with
  the model that produced the turn, as the provider reports it. Code that
  builds the variant (scripted models, test fixtures, custom adapters)
  must set it, usually to `None`; patterns that list every field need
  `model` or `..`. The Anthropic adapter reads it from `message_start` and
  from the `fallback` block, so after a server-side fallback it names the
  fallback model. `JsonTracer` writes it to `turn_finished` and
  `TracingMiddleware` logs it.
- `FinishReason::Refusal`: the provider declined to answer. Anthropic's
  `stop_reason: "refusal"` arrives as this variant instead of
  `FinishReason::Other("refusal")`, and `JsonTracer` writes its kind as
  `"refusal"` instead of `"other"`.
- `ailoop-anthropic`: a `ReasoningEffort` is sent as adaptive thinking to
  every model id that is not on the list of legacy models (see "Fixed"
  below), where every id used to get `budget_tokens`:
  - An id the adapter does not recognise, such as a proxy's alias, counts
    as adaptive. If it names a legacy model, set
    `thinking_mode(ThinkingMode::Budget)`.
  - `ReasoningEffort::Minimal` is sent as `effort: "low"` and does
    **not** turn thinking off: adaptive models cannot disable it, and
    several reject `{"type":"disabled"}` with a 400. On legacy models it
    still sends `{"type":"disabled"}`.
  - `ReasoningEffort::Budget(n)` is bucketised like Chat Completions:
    below 2048 is `"low"`, below 8192 is `"medium"`, otherwise `"high"`.
    Legacy models still get `n` verbatim.
- `AnthropicApiErrorKind::InsufficientCredit`: `from_error` recognises an
  exhausted credit balance by the `"credit balance"` phrase in the
  message (on an `invalid_request_error`, a `permission_error` or an
  unknown type). Its kind is `QuotaExhausted` and it is `Permanent`;
  before, it was a plain `InvalidRequest`, `Permission` or `Other`.
- A `timeout` too large to add to the current time, such as
  `Duration::MAX`, panics with `overflow when adding duration to instant`
  when the run's stream is first polled. Before, it worked as "no limit".
  This applies to `RunOptions::timeout`, `RunConfig::timeout` and the
  `timeout` a `SubAgentTool` gives its child runs
  (`SubAgentConfig::timeout`). Leave `timeout` unset for no limit.
- Aborting a run can need the Tokio runtime's timers (`enable_time`), also
  without a `timeout`: when results still have `after` hooks to run, those
  hooks now run under a deadline (see "Changed" below). On a runtime built
  without timers, such an abort can panic, for example when a middleware
  is set and one call of a concurrent batch had already returned. An
  abort with no `after` hooks left to run does not need them.
- `ailoop-mcp`: `connect` fails with `McpError::Service` when the server
  answers `initialize` with a protocol version `rmcp` does not know, such
  as `2024-10-07` or a draft. Before, it connected.
- Azure OpenAI, now used through `OpenAIClient::azure`, differs from
  `ailoop-azure-openai` 1.0.0-rc.7 in more than its names:
  - The HTTP status decides an error's kind first, and the body's code
    refines it; before, only the code counted. An error code the adapter
    does not know is no longer always retried: only when the status is
    429, 5xx, 408 or 409, or when it arrives mid-stream with no status.
    `insufficient_quota` is not retried.
  - A non-JSON error body (an Azure Front Door page) is
    `OpenAIError::Api`, with up to 2000 characters of the body as
    `message`.
  - A stream cut off early fails with `OpenAIError::Interrupted`, which
    is retryable. Before, one that just ended gave `TurnFinished`, and one
    whose connection failed gave `AzureOpenAIError::Sse`, which was
    permanent.
  - Visible reasoning is no longer ignored: `reasoning_content` in a delta
    arrives as `ReasoningDelta` and `ReasoningFinished`, and
    `new_messages`, and so the history, gains a `Reasoning` block. It is
    still not sent back to the server.
  - A turn with tool calls that the server closes with
    `finish_reason: "stop"` ends in `FinishReason::ToolUse`; before, in
    `EndTurn`.
  - A tool call still open when `[DONE]` arrives without a
    `finish_reason` gets its `ToolCallFinished`, and the turn ends in
    `ToolUse`. Before, the call was never closed and the turn ended in
    `EndTurn`.
  - A failed connection to a local or private address, such as a gateway
    on the internal network, is `OpenAIError::Unreachable { local: true,
    .. }` and `Permanent`, so `RetryingModel` no longer retries it.
    Before, it was transient, as it still is for any other address.
  - The errors' `Display` texts change: `Azure OpenAI API error (…)` is
    `API error (…)`, `Azure OpenAI error event (…)` is `error event in
    stream (…)`, `missing required configuration: …` is `invalid
    configuration: …`, `malformed event payload: …` is `malformed
    payload: …`, and a failed connection is `could not reach {url}: …`
    instead of `HTTP request failed: …`.
  - The output limit is sent as `max_completion_tokens`, which Azure
    documents as replacing the deprecated `max_tokens`. Go back with
    `max_tokens_field(MaxTokensField::MaxTokens)`.
  - Connecting gives up after 10 seconds (`DEFAULT_CONNECT_TIMEOUT`);
    `http_client` sets another client.
  - `azure_from_env` treats a blank variable as unset.

### Removed (BREAKING)

- `ailoop-azure-openai` is removed from the workspace. Azure OpenAI is
  now `OpenAIClient::azure` in `ailoop-openai`; see the migration notes
  below. Version `1.0.0-rc.7` of `ailoop-azure-openai` stays on
  crates.io, but it stops compiling (`E0063`, a missing `model` field)
  once cargo resolves its `ailoop-core` to 1.0.0-rc.8, which its
  requirement accepts, so staying on it takes pinning every `ailoop`
  crate (see "Migration" below).

### Changed

- `ScriptedError`: a message that starts with a marker (see "Added" above)
  is classified by it, whatever the rest says. Before, only `permanent`,
  `transient[:<ms>]` and `context_overflow` counted, anywhere in the
  message. So `"network"` and `"network: permanent failure"` were
  permanent and are now transient, `"auth: transient"`,
  `"other: transient:5"` and `"context_overflow: transient"` were
  transient and are now permanent, and `"auth: context_overflow"` is no
  longer a context overflow.
- A run cancelled (or timed out) once the batch with a deferred call has
  finished, but before the run suspends, now ends as aborted instead of
  suspended: the step's deferred and pending calls get the abort's
  `not run` text. This happens, for example, when the run is cancelled on
  receiving the `ToolResult` of another call of that batch. Cancelling
  earlier, such as inside the hook that defers, already aborted the run.
- The results an aborted step keeps go through their
  `on_after_tool_call_mut` and `on_after_tool_call` hooks, once each and
  in the model's order, before they reach the history and the
  `ToolResult` chunk, so a middleware that redacts tool output
  (`Sanitize`) covers them. This holds for every abort (cancellation,
  timeout, `Terminate`, `max_iterations`) and every call that already has
  a result: returned, awaited (`CancelPolicy::Await`), skipped by a
  `before` hook, denied or answered on resume, stopped by `cancel_tool`
  once its turn had come, or moved to the background (its provisional
  result). The calls the abort itself answers fire no `after` hooks. A
  hook the abort lands in carries on from where it was. The hooks have
  one deadline of 2 seconds for the whole step, not configurable, so an
  aborted run can take that much longer to close. When it passes, the
  hook in progress is dropped and no other starts: output of a tool, or
  of a `ResumeDecision::Answer`, that had not been through every
  `on_after_tool_call_mut` is replaced by the `is_error` result `Tool
  result withheld: the run was aborted ({reason}) before its output was
  processed`, and texts the engine wrote are kept. One exception: if the
  run is cancelled before the batch ends, a call `cancel_tool` stopped
  that had returned nothing gets the abort's text, with no hooks and
  `cancelled` unset (a `CancelPolicy::Await` call keeps its result).
- `#[ailoop_tool]` and the `ToolJsonType` impls describe integers as
  integers in the schema. Before, every number was `{"type": "number"}`.
  Now `i8` to `i128` and `isize` are `{"type": "integer"}`, and `u8` to
  `u128` and `usize` are `{"type": "integer", "minimum": 0}`, also inside
  `Option`, `Vec`, maps, tuples and `Box`; `f32` and `f64` stay
  `{"type": "number"}`. The model is no longer told that an integer may
  have decimals. Existing tools change without touching their code, so
  anything that compares or stores the schema, such as a snapshot test,
  sees the difference.
- `ailoop-mcp`: on Windows, the MCP server and every process it starts end
  with the application, also when it is killed; before, a server that did
  not exit when its stdin closed was left running. Closing the connection
  also ends every process the server started that is still running 3
  seconds later, even if the server has already exited by itself and even
  if the process is detached, such as a daemon or a browser it opened;
  before, those survived. The server cannot exempt a process: starting one
  with `CREATE_BREAKAWAY_FROM_JOB` now fails with "access denied" (error
  5), where before it worked if the application's own job allowed it.
- `ailoop-mcp`: on Windows, an application without a console no longer gets
  a console window when it starts a server. With a console, the server
  shares it, as before.
- `ailoop-mcp`: on macOS and Linux, a server that is still running 3
  seconds after its stdin is closed gets a `SIGTERM` and up to 3 more
  seconds before it is killed. Before, it was killed after the first 3.
- `ailoop-mcp` uses `rmcp` 3.17 (was 1.6). No `rmcp` type is part of the
  public API, and the protocol version offered in `initialize` is still
  `2025-11-25`. It brings two limits: a response in a line of more than
  16 MiB fails its request with an error, and so do `list_tools` and
  `discover_tools` when the server's list has more than 64 pages.
- `ailoop-anthropic`: the `Display` text of `AnthropicError::Config` is now
  `invalid configuration: {0}` (was `missing required configuration: {0}`),
  and that of `AnthropicError::Json` is `malformed payload: {0}` (was
  `malformed event payload: {0}`).
- The `ailoop*` crates ask for each other at the exact version
  (`=1.0.0-rc.8`), so a project that pins `ailoop` no longer gets a later
  `ailoop-core` that does not compile with it, and all the `ailoop*` crates
  of a project have to be the same version. Before, the requirement on one
  release candidate accepted any later one.

### Fixed

- `ailoop-anthropic`: `ReasoningEffort` no longer gets a 400 on current
  Claude models. Claude 4.6 and later reject `thinking.budget_tokens`, so
  they now receive `thinking: {"type":"adaptive"}` and
  `output_config.effort`. `budget_tokens` is only sent to a closed list
  of legacy models: Claude 4.5 and earlier (`claude-haiku-4-5`,
  `claude-sonnet-4-5`, `claude-opus-4-5`, `claude-opus-4-1`,
  `claude-*-4-0`) and the `claude-3-*` family, in their bare, dated,
  Vertex (`@`) and Bedrock (`anthropic.`) spellings. Any other id,
  including unknown ones, is treated as adaptive.
  `additional_params.output_config` is merged key by key into the
  `output_config` the adapter builds, so `output_config.format` or
  `task_budget` can be sent along with the typed `effort`; a key set on
  both sides takes the `additional_params` value. Every other
  `additional_params` key still replaces the typed value wholesale.
- `ailoop-anthropic`: a stream cut off before Anthropic finished the
  message no longer looks complete. Before, a body that stopped early
  ended in `TurnFinished { reason: EndTurn }`. Now, if the stream ends
  without `message_stop`, or `message_stop` arrives without a
  `stop_reason` in an earlier `message_delta`, it fails with the new
  `AnthropicError::Interrupted` instead of emitting `TurnFinished`. Its
  `kind()` is `Interrupted` and `RetryingModel` treats it as transient.
  Chunks received before the cut are still delivered.
- A step aborted by cancelling the run or by its timeout no longer
  throws away the results of its tool calls. A call that had already
  returned keeps its result, also when it finished in the same
  concurrent batch or when the abort lands in another call's
  `on_after_tool_call*` hooks; the kept results go through those hooks
  first, with a deadline (see "Changed" above). The call that was
  running gets `the run was aborted ({reason}) while it ran; it may have
  partly completed` instead of `Tool not run: the run was aborted
  ({reason})`, which now only goes to calls that never started (a call
  waiting for its turn, since tools that are not `concurrency_safe` run
  one at a time). The call whose `after` hooks the abort lands in now
  gets its `StreamChunk::ToolResult` too, so each call of a step gets
  exactly one.
- Cancelling the run is no longer taken for `RunControl::cancel_tool`
  when it lands after a call's result and before the next call's turn, for
  example on receiving that `ToolResult`. The next call read `Tool not
  run: cancelled by the caller`; now it gets the abort text, `Tool not
  run: the run was aborted ({reason})`, and its `ToolResult` has
  `cancelled = false`.
- A `backgroundable` tool that cancels its own token
  (`ToolContext::cancellation`) without having been moved to the
  background is now recorded as cancelled while it ran: the model reads
  the `EngineStop::CancelledWhileRunning` text (by default `Tool cancelled
  by the caller while running; it may have partly completed`) and its
  `StreamChunk::ToolResult` has `cancelled: true`. Before, it read
  `Background tool call cancelled by the caller; it may have partly
  completed`.
- `ailoop`: a resumed run that suspends again keeps the calls already
  answered that come after the deferred one. Before, the new suspension
  stored them as `CallState::Waiting`, so the next resume ran them: a call
  with malformed arguments ran with `{}`, and one stopped with
  `RunControl::cancel_tool` ran anyway.
- `ailoop-mcp`: the progress an MCP server reports reaches the call again.
  With `rmcp` 1.8 or later, which is what a new project resolved to, the
  `progressToken` the adapter chose was overwritten before the request was
  sent, so every `ToolProgress` of an MCP tool was dropped without a
  warning. The adapter now uses the token that is actually sent.
- `#[ailoop_tool]` compiles in a crate with `#![forbid(unused_variables)]`.
  Before, the code it generated had an `#[allow(unused_variables)]`, which
  failed with `error[E0453]: allow(unused_variables) incompatible with
  previous forbid`.

### Migration

- `StreamChunk::TurnFinished` has a `model` field:

  ```rust
  // Before
  yield StreamChunk::TurnFinished { reason, usage, service_tier: None };
  if let StreamChunk::TurnFinished { reason, usage, service_tier } = &chunk {
      record(reason, usage, service_tier);
  }

  // After
  yield StreamChunk::TurnFinished { reason, usage, service_tier: None, model: None };
  if let StreamChunk::TurnFinished { reason, usage, service_tier, .. } = &chunk {
      record(reason, usage, service_tier);
  }
  ```

- An Anthropic refusal has its own variant:

  ```rust
  // Before
  FinishReason::Other(reason) if reason == "refusal" => show_refusal(),
  // After
  FinishReason::Refusal => show_refusal(),
  ```

- `ReasoningEffort` for an alias of a legacy Anthropic model (Claude 4.5
  or earlier). The same setting makes `Minimal` send
  `{"type":"disabled"}` and `Budget(n)` send `n` to any model that still
  accepts them:

  ```rust
  // Before
  let model = client.model("my-proxy-alias");
  // After
  use ailoop_anthropic::ThinkingMode;
  let model = client.model("my-proxy-alias").thinking_mode(ThinkingMode::Budget);
  ```

- Anthropic's exhausted credit has its own kind:

  ```rust
  // Before
  AnthropicError::Api { kind: AnthropicApiErrorKind::InvalidRequest, message, .. }
      if message.contains("credit balance") => ask_to_add_credit(),
  // After
  AnthropicError::Api { kind: AnthropicApiErrorKind::InsufficientCredit, .. } => {
      ask_to_add_credit()
  }
  // Or, for any provider:
  if err.kind() == ProviderErrorKind::QuotaExhausted {
      ask_to_add_credit();
  }
  ```

- A run without a time limit leaves `timeout` unset. The same goes for
  `RunConfig::timeout` (`None`) and `SubAgentConfig::timeout`:

  ```rust
  // Before
  let options = RunOptions::new().timeout(Duration::MAX);
  // After
  let options = RunOptions::new();
  ```

- A Tokio runtime built by hand needs its timers to abort a run.
  `#[tokio::main]` and `Runtime::new()` already enable them:

  ```rust
  // Before
  let runtime = tokio::runtime::Builder::new_current_thread().enable_io().build()?;
  // After
  let runtime = tokio::runtime::Builder::new_current_thread().enable_all().build()?;
  ```

- An MCP server that only speaks a protocol version `rmcp` does not know
  has to be updated; until then, `connect` returns an error to handle:

  ```rust
  // Before: connected to a server that answers "2024-10-07".
  let connection = builder.connect().await?;
  // After
  let connection = match builder.connect().await {
      Ok(connection) => connection,
      Err(McpError::Service(message)) => return report_unusable_server(message),
      Err(other) => return Err(other.into()),
  };
  ```

- From `ailoop-azure-openai` to `ailoop-openai`:

  ```toml
  # Before
  ailoop-azure-openai = "1.0.0-rc.7"
  # After
  ailoop-openai = "1.0.0-rc.8"
  ```

  ```rust
  // Before
  use ailoop_azure_openai::{AzureOpenAIAuth, AzureOpenAIClient, AzureOpenAIError, TokenProvider};

  #[async_trait::async_trait]
  impl TokenProvider for Entra {
      async fn token(&self) -> Result<String, AzureOpenAIError> { /* ... */ }
  }
  let client = AzureOpenAIClient::with_provider(endpoint, Entra::new());
  let model = client.model("my-deployment");

  // After
  use ailoop_openai::{AzureAuth, OpenAIClient, OpenAIError, TokenProvider};

  #[async_trait::async_trait]
  impl TokenProvider for Entra {
      async fn token(&self) -> Result<String, OpenAIError> { /* ... */ }
  }
  let client = OpenAIClient::azure(endpoint, AzureAuth::provider(Entra::new()));
  let model = client.model("my-deployment");
  ```

  | Before (`ailoop-azure-openai`) | After (`ailoop-openai`) |
  | --- | --- |
  | `AzureOpenAIClient::new(endpoint, auth)` | `OpenAIClient::azure(endpoint, auth)` |
  | `AzureOpenAIClient::with_api_key(endpoint, key)` | `OpenAIClient::azure(endpoint, AzureAuth::ApiKey(key.into()))` |
  | `AzureOpenAIClient::with_token(endpoint, token)` | `OpenAIClient::azure(endpoint, AzureAuth::Token(token.into()))` |
  | `AzureOpenAIClient::with_provider(endpoint, p)` | `OpenAIClient::azure(endpoint, AzureAuth::provider(p))` |
  | `AzureOpenAIClient::from_env()` | `OpenAIClient::azure_from_env()` (same `AZURE_OPENAI_ENDPOINT`, `AZURE_OPENAI_API_KEY`, `AZURE_OPENAI_TOKEN`) |
  | `AzureOpenAIClient::{ENDPOINT_ENV, API_KEY_ENV, TOKEN_ENV}` | `OpenAIClient::{AZURE_ENDPOINT_ENV, AZURE_API_KEY_ENV, AZURE_TOKEN_ENV}` |
  | `AzureOpenAIAuth` | `AzureAuth` |
  | `AzureOpenAIChatModel` | `OpenAIChatModel` (`name()` is still `"azure-openai"`) |
  | `TokenProvider::token() -> Result<String, AzureOpenAIError>` | `TokenProvider::token() -> Result<String, OpenAIError>` |
  | `ailoop_azure_openai::CachingTokenProvider` | `ailoop_openai::CachingTokenProvider` |
  | `AzureOpenAIError` | `OpenAIError` |
  | `AzureOpenAIError::Http(e)` | `OpenAIError::Unreachable { url, local, source, .. }` when no connection was made, `OpenAIError::Http(e)` otherwise |
  | `AzureOpenAIError::Status { status, body }` | `OpenAIError::Api { status, message, .. }` |
  | `AzureOpenAIError::Sse(e)` | `OpenAIError::Interrupted { .. }` when the connection failed, `OpenAIError::Sse(text)` otherwise |
  | `AzureOpenAIApiErrorKind` | `OpenAIApiErrorKind` |
  | `AzureOpenAIApiErrorKind::from_error_code(code)` | none; read `kind` from `OpenAIError::Api` or `OpenAIError::Provider` |

  What each error kind becomes, as `OpenAIApiErrorKind` and as the new
  `ProviderError::kind()`:

  | `AzureOpenAIApiErrorKind` | `OpenAIApiErrorKind` | `ProviderErrorKind` |
  | --- | --- | --- |
  | `RateLimit` | `RateLimit` | `RateLimited` |
  | `InvalidRequest` | `InvalidRequest` | `InvalidRequest` |
  | `ContextOverflow` | `ContextOverflow` | `ContextOverflow` |
  | `ContentFilter` | `ContentFilter` | `ContentFilter` |
  | `Authentication` | `Authentication` | `Auth` |
  | `Permission` | `Permission` | `Permission` |
  | `NotFound`, when the message names the model or deployment | `ModelNotFound` | `ModelNotFound` |
  | `NotFound`, otherwise | `NotFound` | `Other` |
  | `DeploymentNotFound` | `ModelNotFound` | `ModelNotFound` |
  | `ServerError` | `ServerError` | `Unavailable` |
  | `Other("insufficient_quota")` | `QuotaExceeded` | `QuotaExhausted` |
  | `Other(code)`, when the status says more | the kind of the status, such as `InvalidRequest` for a 400 | the matching kind |
  | `Other(code)`, otherwise | `Other(code)` | `Other` |

  A request with images or tools that the deployment does not support,
  which used to be `InvalidRequest` or `Other`, is `UnsupportedImages` or
  `UnsupportedTools`, with the kind `Unsupported(Capability)`.

  The table holds when the HTTP status agrees with the code. Otherwise a
  401, 403, 404, 413, 429 or 5xx wins over the code: a 401 with
  `PermissionDenied` is `Authentication`, and a 404 with `BadRequest` is
  `NotFound`. Only an exhausted quota, a context overflow and unsupported
  images or tools are recognised before the status. An error that arrives
  mid-stream has no status, so one the adapter does not recognise is
  `Other` and is retried. That includes `code: "NotFound"` and an error
  with only `type: "invalid_request_error"`, which used to be permanent.

- To stay on 1.0.0-rc.7, with or without `ailoop-azure-openai`, keep your
  `Cargo.lock` or pin every `ailoop` crate it resolves, the transitive
  ones too. The published crates ask for `ailoop-core = "1.0.0-rc.7"`,
  which also accepts 1.0.0-rc.8, so with a new resolution or a `cargo
  update` they stop compiling (`E0063` or `E0027`, a missing `model`
  field), even when `ailoop` itself is pinned. Pin `ailoop-anthropic` and
  `ailoop-mcp` the same way if you use them:

  ```toml
  # Before
  ailoop = "1.0.0-rc.7"
  ailoop-azure-openai = "1.0.0-rc.7"
  # After
  ailoop = "=1.0.0-rc.7"
  ailoop-azure-openai = "=1.0.0-rc.7"
  ailoop-core = "=1.0.0-rc.7"
  ailoop-derive = "=1.0.0-rc.7"
  ailoop-history = "=1.0.0-rc.7"
  ailoop-prompts = "=1.0.0-rc.7"
  ailoop-tools = "=1.0.0-rc.7"
  ```

## [1.0.0-rc.7] — 2026-11-04

This release is about history compaction, and most of its breaking
changes affect code that matches compaction errors or watches the start
of a run. `SummarizationFailed` is now a struct variant, and
`SummarizeStrategy<M>` requires `M::Error: ProviderError`. The pre-run
compaction runs inside the run, so `HistoryCompacted` comes after
`RunStarted`, a failure arrives through the stream, and the run's timeout
includes it. `RunFinished.usage` now includes compaction, so runs that
summarize report a higher value. Every entry describes the change against
1.0.0-rc.6; the Migration section at the end has the before/after
snippets.

### Added

- `CompactionError::is_context_overflow()` tells whether a failed summary
  was too large for the model, for a failure when the stream opens and
  for one mid-stream, and also when the error arrives inside
  `EngineError::Context`. Before, the only way to tell was comparing the
  error's text. `CompactionError::summarization_failed_from(error)` and
  `CompactionError::summarization_failed(message, context_overflow,
  source)` build the error for third-party strategies. The model's
  original error is now readable through `std::error::Error::source()`
  and `downcast_ref`.
- `SummarizeStrategy` now summarizes a prefix larger than the model
  accepts instead of failing the compaction, so recovering from a context
  overflow no longer fails for the reason it runs. The real limit is only
  known to the provider, so the strategy reacts to its rejection: a
  prefix that fits still takes one request; on an overflow, from opening
  the stream or mid-stream, it summarizes the older part and carries that
  summary forward with the rest. It cuts between whole messages,
  avoiding a cut between a tool call and its result when it can. Only a
  message rejected on its own is trimmed, by successive halving, and
  marked as truncated, in the copy sent to the summarizer and never in
  the history. A summary that does not fit next to the following
  message is set aside, and the final summary joins it with the later
  ones. Any other error propagates unchanged.
- `SummarizeStrategy::with_max_requests(n)` caps the requests of one
  compaction, rejected ones included. The default is 16, `1` keeps the
  previous behaviour, and `0` is treated as `1`. Past the cap, the result
  is `SummarizationFailed` with `context_overflow: true` and the last
  provider error as `source`, and the summaries from that call are
  discarded.
- Compacting now reports what it cost, which used to appear nowhere.
  `StreamChunk::HistoryCompacted`, `CompactionStats` and
  `CompactionOutput` have a `usage` field: the sum of every request of
  that compaction. A request rejected or cut off before the provider
  reported its usage counts as nothing, and `TruncateStrategy` reports
  zero. `JsonTracer` and `TracingMiddleware` include it in their
  compaction event. The chunk carries it separately because the
  summarizer can be a different model from the run's.
- Third-party strategies keep compiling and report zero through
  `CompactionOutput::new`. To report a spend, use
  `CompactionOutput::with_usage(usage)`, or
  `CompactionError::with_usage(usage)` on a failure; both
  `summarization_failed` constructors keep their signatures.
  `StreamChunk::history_compacted` also keeps its signature, and
  `StreamChunk::history_compacted_with_usage` sets the usage.
- `CompactionError::usage()` and a `usage` field on
  `SummarizationFailed` hold what a failed compaction spent before
  failing. The value is zero for other variants.

### Changed (BREAKING)

- `RunFinished.usage`, `RunOutcome::usage`, `RunError::usage()` and the
  usage middlewares receive now include history compactions, at all
  three points a run compacts (pre-run, between iterations and overflow
  recovery), so runs that summarize report a higher value. Before, a
  run's total left out tokens the provider billed. The total can mix
  prices when the summarizer is another model. A sub-agent's compaction
  reaches its parent's total the same way. A failed compaction counts
  what its earlier requests spent, so a failed pre-run compaction no
  longer always has zero usage. A compaction cut short by an abort or a
  dropped stream is not counted, including its finished requests,
  because its running total is dropped with it.

- `CompactionError::SummarizationFailed(String)` is now
  `SummarizationFailed { message, context_overflow, source }`, marked
  `#[non_exhaustive]`, because a string lost the original error and
  `ProviderError::is_context_overflow`. Its `Display` text is unchanged
  (`Summarization failed: {message}`). A summarizer that returns no text
  has `source: None` and `context_overflow: false`.
- `SummarizeStrategy<M>` implements `CompactionStrategy` only when
  `M::Error: ProviderError`, which it needs to classify the error. The
  bundled adapters already implement it.

- The pre-run compaction now runs inside the run, in the stream's body,
  because it could not be aborted from outside it (see Fixed). It runs
  after `on_run_started` and `RunStarted`, before the first step, only
  for runs with a kickoff (never on resume), whatever
  `compact_between_iterations` says. This has four visible effects:
  - `StreamChunk::HistoryCompacted` is no longer the first chunk of a
    run that compacts; it comes right after `RunStarted`.
  - A failed pre-run compaction no longer fails the `.await` of
    `Conversation::stream` / `stream_with_options`. It arrives as an
    `Err` item after `RunStarted` and fires `on_run_error`, once, with
    what that compaction spent and no partial messages.
    `Conversation::run` still returns `Err`, and the kickoff stays in
    the history, as before.
  - The run's `timeout` now includes the compaction, so a run that
    spends its time summarizing can abort before its first step.
  - `RunStartInfo::messages` holds the history before the compaction,
    so the first request may carry fewer messages than
    `on_run_started` saw.
- A run stopped before the compaction (a middleware returning
  `Terminate` from `on_run_started`, or an abort that fired earlier)
  no longer compacts, and a stream that is never polled does not either.
  The next run compacts instead.

### Fixed

- `DEFAULT_SUMMARIZER_PROMPT` no longer lets a summary answer what the
  conversation left open. Asked to summarize a transcript with an
  unanswered question, some models wrote the answer into the summary,
  and after compacting the run read it as something that had been said.
  With a question like "what is 17 times 23?", `claude-sonnet-4-6` did
  this in 6 of 8 summaries, and in none of 8 with the new prompt. The
  prompt now asks for only what the transcript states and for unanswered
  questions to be reported as unanswered. Results the transcript does
  state are still kept. Code passing its own prompt to
  `SummarizeStrategy::with_prompt` is unaffected.

- `SummarizeStrategy` now sends the prefix as one user message holding a
  labelled transcript (`User: …`, `Assistant: …`, with tool calls, tool
  results and placeholders as text). It used to send the messages as
  they were, so the request normally ended in an assistant message.
  Models that do not support prefill answer that with a 400 whatever its
  size, and others may read it as a turn to continue. A custom prompt
  set with `with_prompt` now sees this transcript instead of separate
  messages, so review any prompt that relied on the old shape.
  `DEFAULT_SUMMARIZER_PROMPT` now says the conversation arrives as one
  transcript to summarize, not to answer or continue, including any
  instructions inside it, because a transcript in a user message could
  otherwise be read as a request.
- Cancellation and timeout now interrupt the pre-run compaction.
  `Conversation::stream` awaited it before the stream, and the abort
  race, existed: cancelling during a summary did nothing until the
  summary finished, and it was paid for, although
  `stream_with_options` promised that the race interrupts every await.
  The run now ends promptly in `RunFinished` with
  `FinishReason::Aborted(AbortReason::Cancelled)` or `Timeout`, and the
  summary request is dropped. `on_run_finished` fires once. The history
  is left as it was: the kickoff stays, as it does when a run aborts an
  instant later or fails in its first step, and no earlier message is
  lost, because the history only changes once the strategy returns. A
  stream dropped during the compaction rolls back the same way and fires
  `on_run_dropped`. A compaction that finished is kept even if the run
  then fails or its stream is dropped, so an `Err` does not throw away a
  summary already paid for; mid-run compactions are still rolled back.

### Migration

- Matching and building `SummarizationFailed`:

  ```rust
  // Before
  if let CompactionError::SummarizationFailed(message) = &err {
      overflow = message.contains("prompt is too long");
  }
  return Err(CompactionError::SummarizationFailed("no budget".into()));

  // After
  if let CompactionError::SummarizationFailed { message, .. } = &err {
      log(message);
  }
  overflow = err.is_context_overflow();
  return Err(CompactionError::summarization_failed("no budget", false, None));
  // Or, from a model error whose type implements ProviderError:
  return Err(CompactionError::summarization_failed_from(model_error));
  ```

- A custom model used with `SummarizeStrategy` needs `ProviderError` on
  its error type. The default method reports no overflow:

  ```rust
  // Before: not needed.
  // After
  impl ailoop::ProviderError for MyModelError {}
  ```

- `HistoryCompacted` position: look for it among the chunks instead of
  expecting it first.

  ```rust
  // Before
  let first = stream.next().await;
  if let Some(Ok(StreamChunk::HistoryCompacted { after_count, .. })) = first {
      show_compacted(after_count);
  }
  // After
  while let Some(chunk) = stream.next().await {
      if let StreamChunk::HistoryCompacted { after_count, .. } = chunk? {
          show_compacted(after_count);
      }
  }
  ```

- Failed pre-run compaction: handle context errors where the stream's
  other errors are handled. A code path that reported the `.await`
  error by hand and also reports from `on_run_error` now sees it twice,
  so keep one.

  ```rust
  // Before
  let mut stream = match chat.stream(input).await {
      Ok(stream) => stream,
      Err(e) => return show_compaction_failed(e),
  };
  while let Some(chunk) = stream.next().await {
      render(chunk?);
  }
  // After
  let mut stream = chat.stream(input).await?;
  while let Some(chunk) = stream.next().await {
      match chunk {
          Ok(chunk) => render(chunk),
          Err(e) if matches!(e.kind(), EngineError::Context(_)) => {
              return show_compaction_failed(e);
          }
          Err(e) => return Err(e),
      }
  }
  ```

- Timeout: a deadline meant only for the model and tools has to leave
  room for a summary.

  ```rust
  // Before
  let options = RunOptions::new().timeout(run_budget);
  // After
  let options = RunOptions::new().timeout(run_budget + summary_budget);
  ```

- `on_run_started`: to see what the first request carries, read it in
  `on_chat_request`.

  ```rust
  // Before
  async fn on_run_started(&self, run: &RunStartInfo<'_>) -> HookAction {
      self.record_prompt_size(run.messages.len());
      HookAction::Continue
  }
  // After
  async fn on_chat_request(&self, _step: &StepInfo, req: &mut ChatRequest) {
      self.record_prompt_size(req.messages.len());
  }

  ```

- Compaction in `RunFinished.usage`: a caller that adds its own
  compaction cost now counts it twice, so remove that. A caller computing
  cost per model takes the compaction out of the total, using the chunk:

  ```rust
  // Before
  let total = run_usage + my_summarizer_usage;
  let cost = price(run_model, run_usage) + price(summarizer_model, my_summarizer_usage);

  // After
  let total = run_usage;
  // Sum `usage` from each `StreamChunk::HistoryCompacted`.
  let run_model_usage = sub_usage(run_usage, compacted_usage);
  let cost = price(run_model, run_model_usage) + price(summarizer_model, compacted_usage);
  ```

  Tool-reported spend is now the total minus the turns minus the
  compactions. A caller still using the old formula, the total minus the
  turns, attributes compaction to tools:

  ```rust
  // Before
  let tools = sub_usage(run_usage, turns_usage);

  // After
  let tools = sub_usage(sub_usage(run_usage, turns_usage), compacted_usage);
  ```

## [1.0.0-rc.6] — 2026-10-24

This release contains two breaking changes, both around resuming a
suspended run: `ResumeDecision` no longer implements `Eq`, and a failed
resume now puts back an updated suspension, so retrying it with the same
decisions fails with `ResumeError::NotDeferred`. Every entry describes
the change against 1.0.0-rc.5; the Migration section at the end has the
before/after snippets.

### Added

- `RunControl::retract(id)` and `RunControl::replace(id, Inbound)`
  withdraw or edit a queued message in one step. Before, editing meant
  `take_pending` followed by `restore`; if the engine drained the queue
  between the two calls it found it empty, and every other queued
  message waited one more turn. Both act on the oldest queued message
  with that id and leave the order of the rest untouched; `replace`
  keeps the message's place in the queue, and the replacement may carry
  a new id, which is the one `InboundDelivered` reports. An id that is
  no longer queued (delivered, retracted, or never queued) changes
  nothing: `retract` returns `None`, and `replace` returns `Err` with
  the message handed back so the caller can push it or drop it.
- `RunControl::background_tool(call_id)` moves a running tool call to
  the background. Before, a long tool held its step (and every message
  queued on the inbox) until it finished, and the only way out,
  `cancel_tool`, threw its work away. A moved call is answered at once
  with a provisional result (`"Moved to the background while running
  … Its result may arrive later in a user message …"`, or the text set
  with `BackgroundConfig::notice`, built from the call and its
  arguments; the default says "may" because a result the run does not
  take reaches the model only if the caller delivers it), which stays
  in the history as its tool result; the step goes on, so a message
  pushed while the tool ran enters at that turn close, and a moved call
  in a parallel batch stops holding the batch. The tool keeps running
  in a task of its own, with a cancellation token no longer tied to the
  run: ending, aborting or cancelling the run does not stop it, and
  `cancel_tool` no longer applies; `RunControl::cancel_background_tool`
  does, even for a tool that ignores its token. Its real result goes
  through the run's `on_after_tool_call_mut` hooks (so `Sanitize`
  applies), then into the same run as an inbox message whose id is the
  call id, reported with `StreamChunk::BackgroundToolFinished` and on
  `InboundDelivered`, if the run still takes it, and always to the
  `BackgroundConfig::on_result` callback. A run takes results until it
  ends; deciding that and handing back the results it did not drain
  happen under one lock, and the callback's `BackgroundToolResult::delivered` says which happened, so
  a result is never delivered twice nor left in a queue no run will
  drain. A run whose stream is dropped before it hands `RunFinished`
  over is rolled back: the results it took are reported as not
  delivered and, unlike queued messages, not put back in the queue.
  `BackgroundToolResult::to_inbound` builds the message the run would
  have delivered, so a caller can hand an undelivered result to its
  next run in the same shape. Configure it with `RunConfig::background`, or on a
  `Conversation` with `ConversationBuilder::background` as the default
  for every run (the callback usually belongs to the whole application)
  and `RunOptions::background` to replace it for one run. Only tools that opt in can be moved:
  `ToolDyn::backgroundable` (default `false`), `Tool::BACKGROUNDABLE`,
  `#[ailoop_tool(backgroundable)]`, and
  `McpConnectionBuilder::backgroundable` for every tool of an MCP
  server; `TimeoutTool` forwards the flag (its timeout still applies)
  and `SubAgentTool` does not opt in. With a `RunControl` on the run,
  calls to such tools run in a `tokio` task from the start, so they can
  be moved without restarting; until moved they behave as before
  (aborts and `cancel_tool` stop them, a panic reaches the run). A
  moved call's progress updates are dropped, and a call moved in a
  step that suspends is answered in the suspension with its
  provisional result, its real result going to the callback. Also new:
  `StreamChunk::ToolBackgrounded`, emitted before the provisional
  `ToolResult`, `StreamChunk::BackgroundToolFinished` (with the tool's
  name and whether the call was cancelled, so a consumer of the stream
  alone needs neither the callback nor an earlier chunk), and matching
  `JsonTracer` / `TracingMiddleware` events.
- `ResumeDecision::Answer { content }` (and `ResumeDecision::answer`)
  resumes a deferred call with a result given from outside the run,
  such as a person's answer or a result computed elsewhere, without
  invoking the tool. Before, the only options were `Approve` (run the
  tool) and `Deny` (an error result), so a given answer had to be
  faked with `Approve` and a tool built around the answer, and traces
  and hooks saw a call approved and run that never ran. The call gets
  `content` as given (`is_error` included) after its
  `on_after_tool_call_mut` hooks (so `Sanitize` covers it too), its
  `after` hooks run and its `ToolResult` goes out; its `before` hooks
  do not run again, as with `Approve` and `Deny`. Nothing is invoked
  even if the call was cancelled before its turn came, and an abort of
  the resumed run (timeout, cancellation, `Terminate`) before the
  call's turn answers it with `content` (without hooks, like every call
  an abort answers) instead of "Tool not run", so a person's answer is
  not lost. If the resumed run fails, the suspension put back has the
  call answered with its content.

### Changed (BREAKING)

- `ResumeDecision` no longer implements `Eq`, since its new `Answer`
  variant carries a `ToolResultContent`, which is only `PartialEq`.
- A resumed run that ends in `Err` or whose stream is dropped now puts
  back an updated suspension instead of the one it resumed, so resuming
  again runs each call at most once. Before, the suspension came back
  whole: an approved call that had already run (say, the model failed
  on the turn after the resumed step) ran a second time on the next
  resume, and `abandon_suspension` answered it as not run. Now every
  call of the resumed step that got its result (approved and run,
  denied, or waiting and run through its gates) is `CallState::Answered`
  with that result, as it came out of its `after` hooks; a call that
  was running when the run ended is `Answered` with `"Tool interrupted
  while running: the resumed run ended before it finished; it may have
  partly completed"`; a call that never started keeps its state. The
  history is still rolled back as before. No signature changes, but it
  is breaking for a caller that retries a failed resume with the same
  decisions: the next resume's decisions must name only the calls
  still deferred (`Suspension::pending`), and a decision for a call
  that is now answered fails with `ResumeError::NotDeferred`, before
  anything runs and with the suspension kept. The
  updated suspension is in snapshots like any other.

### Changed

- `ConversationSnapshot` is written as version 2 when it carries a
  suspension; without one it is still version 1, byte for byte the same
  shape as before. In rc.5 the suspension was added to version 1, so a
  reader that predates it (rc.4 or earlier: a rollback, or workers of
  different versions sharing one store) accepted the payload, dropped
  the suspension without a word and loaded a history ending on tool
  calls with no results, which the next provider request rejected. Such
  a reader now refuses the payload instead. Reading accepts versions 1
  and 2, including a version-1 payload with a suspension as rc.5 wrote
  it. `ConversationSnapshot::VERSION` is now 2 (the newest version
  read and written) and the new `ConversationSnapshot::MIN_VERSION` is
  1. The written version follows the contents, whatever the public
  `version` field says. Compatibility: rc.5 rejects a suspended
  snapshot written by this release; snapshots without a suspension
  stay readable by every earlier release. The rule from here on: the
  version goes up when a reader that ignores a new field would misread
  the payload, and a field that can be ignored safely does not raise
  it.
### Fixed

- A run no longer takes messages or background results from its
  `RunControl` at the close of the last step `RunConfig::max_iterations`
  allows. Before, that turn drained the queue and the run went on, only
  to hit the cap: a run that was about to end well finished as
  `Aborted(MaxIterations)`, with the message in the history and no
  answer to it. Now the run ends as it would have without the queue
  (`on_turn_end` runs as usual, and a last step ending in tool calls
  still aborts at the cap), queued messages stay on the `RunControl`
  for the next run (read them back with `take_pending`), and background
  results waiting for the run go to `BackgroundConfig::on_result` with
  `delivered: false`, no `InboundDelivered` or `BackgroundToolFinished`
  being emitted. The rule: a run does not take what it cannot answer.
  The cap stays strict; runs with steps to spare are unchanged.

### Migration

- Retrying a failed resume: pass decisions only for the calls still
  deferred in the suspension put back; those already answered keep
  their result.

  ```rust
  // Before
  if chat.resume(decisions.clone()).await.is_err() {
      chat.resume(decisions).await?;
  }
  // After
  if chat.resume(decisions.clone()).await.is_err() {
      let pending: Vec<String> = chat
          .suspension()
          .map(|s| s.pending().map(|call| call.call_id.clone()).collect())
          .unwrap_or_default();
      decisions.retain(|(call_id, _)| pending.contains(call_id));
      chat.resume(decisions).await?;
  }
  ```

- `ResumeDecision` without `Eq`: comparisons with `==` and
  `assert_eq!` keep working through `PartialEq`. A type of yours that
  holds one and derives `Eq` derives only `PartialEq` instead:

  ```rust
  // Before
  #[derive(Debug, Clone, PartialEq, Eq)]
  struct PendingApproval {
      call_id: String,
      decision: ResumeDecision,
  }
  // After
  #[derive(Debug, Clone, PartialEq)]
  struct PendingApproval {
      call_id: String,
      decision: ResumeDecision,
  }
  ```

## [1.0.0-rc.5] — 2026-10-23

This release contains one breaking change: a tool that cancels its own
`ToolContext::cancellation` token now stops only its own call, not the
run. Every entry describes the change against 1.0.0-rc.4; the
Migration section at the end has the before/after snippet.

### Added

- `StepInfo::iteration` and `StepInfo::max_iterations`, so
  `on_chat_request` knows which step it is in and how many are left
  (`max_iterations - iteration`, counting this one). Before, a
  middleware had to record `StepStarted { iteration }` from `on_chunk`
  and the cap from `on_run_started`, keyed by run. Counting
  `on_chat_request` calls is not a substitute: since the
  context-overflow recovery of 1.0.0-rc.4, the hook can run twice for
  one step. `StepInfo::with_iteration` sets both when building one in
  a test.
- Progress from running tools. `ToolContext::progress(ToolProgress)`
  (or a clone of `ToolContext::progress_sink()` for a task the tool
  spawns) reports progress, a total and a message, all optional, and
  the run's stream carries each update as
  `StreamChunk::ToolProgress { run_id, step_id, call_id, progress }`.
  Before, a long tool was silent until it returned, so a UI could only
  show a spinner. Updates go out while the call runs and always before
  its `ToolResult`, and they never enter the history. Delivery is
  best-effort: reporting never blocks the tool, a run buffers 64
  updates and drops the rest, and an update sent once its call is over
  (from a task left running, or after `cancel_tool`) is dropped, even
  while other calls of its batch still run. `JsonTracer` logs
  `tool_progress` (the message only in verbose mode), and
  `TracingMiddleware` logs a debug `ailoop.tool` event.
- `ailoop-mcp` forwards MCP progress: every `tools/call` carries a
  `progressToken`, and the server's `notifications/progress` for it
  arrive as `ToolProgress` chunks of that call.

- `RunControl`: a handle for controlling a run from outside while it is
  in flight, passed through `RunOptions::control` (or
  `RunConfig::control`). For now it carries an inbox:
  `control.push(Inbound::text(id, text))` from any task queues a
  message, and the engine delivers what is queued each time a turn
  that did not abort closes, after all of that turn's tool calls have
  finished. The blocks go behind the turn's tool results in the same
  user message, so they are persisted and compacted like any other
  message of the run. Before, nothing from outside could reach a run
  in progress: `on_turn_end` does not fire on a turn that ends in tool
  calls, and what `on_chat_request` adds to a request is not
  persisted. This is what lets a user correct an agent while it works.
  Behaviour:
  - If the turn did not end in tool calls and something was
    delivered, the run continues instead of finishing, without asking
    `on_turn_end` that turn; the continuation counts against
    `max_iterations`.
  - `StreamChunk::InboundDelivered { run_id, step_id, ids }` reports
    which messages entered and at which step. `JsonTracer` logs it as
    `inbound_delivered` (count; ids in verbose mode) and
    `TracingMiddleware` as an `ailoop.step` event.
  - The queue belongs to the caller: what the run did not deliver
    stays queued (`take_pending` reads it back), and a run whose
    stream is dropped puts back what it took. A run that fails with an
    error does not; its delivered messages are in the error's partial
    messages.
  - Without a `RunControl`, runs behave as before.

- `RunControl::cancel_tool(call_id)`: stop one tool call and let the run
  go on, with the `call_id` from its `ToolCallStarted` chunk, from the
  moment that chunk goes out (the model may still be streaming the
  turn). Before,
  the only way to stop a tool was to cancel the whole run. Every call
  of the step in flight can be cancelled, including one still waiting
  its turn; `cancel_tool` returns `false` for any other id, including
  a call whose result is already decided (its `ToolResult` chunk is
  about to go out, or has) and every call of a step that aborted or
  suspended. The call
  gets an `is_error` result and the run continues:
  - cancelled before its turn: the tool is not invoked and no tool hook
    fires; the result reads "Tool not run: cancelled by the caller";
  - cancelled while its `before` hooks run (an approval being asked):
    those hooks are not interrupted, and if they let the call through
    the tool is not invoked; the `after` hooks fire with the same
    result. A `Skip` or `Terminate` from the hooks still wins. The same
    holds for a call of a batch cancelled after its hooks, before the
    batch got to run it;
  - cancelled while running: the call's token fires and the engine
    drops the tool future, so it stops even if the tool ignores the
    token. The result reads "Tool cancelled by the caller while
    running; it may have partly completed", because the tool may
    already have had its effect. The `after` hooks fire with it.

  To make this possible, `ToolContext::cancellation` is now a token per
  call, a child of the run's: it still fires on every run abort, but
  cancelling it (from the engine or from the tool) stops only that
  call.

- Concurrent tool execution, opt-in: `ConversationBuilder::tool_concurrency(n)`
  (or `RunConfig::tool_concurrency`) lets up to `n` tool calls of one
  step run at the same time, for tools that declare it safe with
  `ToolDyn::concurrency_safe` (`Tool::CONCURRENCY_SAFE`, or
  `#[ailoop_tool(concurrency_safe)]`). Before, calls always ran one at a
  time, so a turn that asked for several independent reads waited for
  each in turn. The default stays `1` and every tool defaults to not
  safe, so nothing changes unless both are set. How a step runs:
  - Consecutive calls to safe tools form a batch; a call to any other
    tool runs alone, in order, as a barrier.
  - Within a batch, every call's `on_before_tool_call*` hooks
    (approvals included) run first, one call at a time in the model's
    order, so `ApprovalMiddleware` still asks once at a time and
    `AntiLoop` / `MaxToolCalls` see the same sequence as before. Then
    the calls that passed run together, each still cancellable with
    `cancel_tool`. Then the `on_after_tool_call*` hooks and `ToolResult`
    chunks follow in the model's order, once the whole batch is done.
  - The calls of a batch run concurrently on the run's own task, not
    in parallel threads: a tool that blocks the thread (CPU-bound work,
    blocking I/O) holds its siblings up, and should move that work to
    `spawn_blocking`.
  - A `Terminate` at any gate of a batch runs no call of it, including
    the calls whose gates had already passed. So when `MaxToolCalls` or
    `AntiLoop` stops a run partway through a batch, the calls before
    the one it stopped do not run either, where one at a time they
    would have. If the run aborts while the calls of a batch run, every
    call of that batch is answered as not run, including those that had
    finished: their `after` hooks have not run, and a result must not
    skip a transform such as `Sanitize`. An abort during the `after`
    hooks keeps the results already through them, and the call whose
    hooks were cut short keeps the result they left.
  - `SubAgentTool` is not concurrency-safe (its child conversation is
    behind a lock), and MCP tools are not either for now. `TimeoutTool`
    is as safe as the tool it wraps.

  The middleware contract in "Tool calls within a step" now describes
  this order instead of reserving it for a later release.

- Suspend and resume a run on a deferred tool call. A gate (an
  `on_before_tool_call` hook, typically the approval callback) can
  return `ToolDecision::Defer { reason }` instead of answering now. The
  run then ends with `FinishReason::Suspended`, which is neither an
  abort nor an error, and a `Suspension` that the conversation keeps
  (`Conversation::suspension`). Later, possibly in another process, the
  run continues with `Conversation::resume(decisions)`, giving a
  `ResumeDecision::Approve` or `Deny { reason }` for each deferred
  call. Before, an approval nobody could answer left two options: wait
  on a timeout, or `Terminate`, which shows the model a refusal nobody
  made and forces a fresh run.
  - With calls running one at a time, the step stops at the deferred
    call and the calls after it wait without running their gates, so
    none of them runs before the deferred one. A call after it whose
    arguments were malformed is answered with its error right away,
    since it can never run, and so is one stopped with
    `RunControl::cancel_tool` before the run suspended. In a batch of
    concurrency-safe calls the rest of the batch still goes through its
    gates and runs, so one suspension can hold several deferred calls.
  - The suspension records every call of the step in the model's
    order: answered (with its result), deferred (with the arguments its
    gate saw, after the `before_mut` hooks) or waiting. Resuming runs
    approved calls with those stored arguments, without their `before`
    hooks again but with their `after` hooks; answers denied ones with
    "Tool denied: <reason>"; takes waiting calls through their gates
    (they may defer again); and never reruns a call that already has a
    result. The step's results then go to the model in one user
    message.
  - A resumed run is a new run with its own `RunId`;
    `RunConfig::resumed_from` names the suspended one, so
    `on_run_finished` still fires exactly once per run. Its first step
    makes no model request and counts as an iteration.
  - While suspended, the history ends on the step's tool calls. This is
    the one exception to "every `tool_use` has its `tool_result`" in
    `new_messages`. Starting a new run fails with
    `EngineError::Suspended`; `Conversation::abandon_suspension(reason)`
    closes the step without a model call, answering what has no result
    as "Tool not run: <reason>". Decisions that do not match the
    deferred calls fail with `EngineError::Resume` before anything runs.
    A resume that fails or is dropped keeps the suspension, so it can
    be resumed again; an approved call that had already run then runs a
    second time, so approved tools should be idempotent (or the caller
    should record what ran and deny it on the retry). A resume that
    aborts (timeout, cancellation, `Terminate`), even before it reaches
    the step, closes it instead: approved and waiting calls without a
    result are answered as not run, and the suspension is gone.
  - The resumed run is configured by its own `RunOptions`: per-run
    state such as `max_iterations` and the budgets of `MaxToolCalls` and
    `AntiLoop` starts afresh, and a `RunControl` reaches it only if it is
    passed again.
  - `ConversationSnapshot::suspension` carries it, so a suspended
    conversation survives a restart. The field is omitted when empty
    and defaults to `None`, so existing version-1 snapshots load
    unchanged.
  - `StreamChunk::RunSuspended { run_id, suspension }` precedes the
    `RunFinished` of a suspending run, for callers of
    `advanced::run_chat`, which resume through `RunConfig::resume`
    (`Resume::new` checks the decisions). `JsonTracer` logs it as
    `run_suspended` and `TracingMiddleware` as an `ailoop.run` event.
  - A sub-agent cannot suspend: `SubAgentTool` abandons the child's
    suspension and returns an error result to the parent.
  - `RunId` and `StepId` now implement `Serialize` / `Deserialize`.

### Changed (BREAKING)

- A tool cancelling its own `ToolContext::cancellation` token now
  stops only its own call, not the run. Before, the token was a clone
  of the caller's `RunConfig::cancellation`, so `ctx.cancellation()
  .cancel()` aborted the whole run (and cancelled the caller's token);
  now each call gets a child token (see `RunControl::cancel_tool`), so
  the same line drops the tool's own future and answers the call as
  cancelled by the caller, and the run goes on. Code that used it to
  stop the run must end the run another way; see Migration.

### Fixed

- A `Conversation` run is now committed when its `RunFinished` reaches
  the consumer, as the `RunStream` docs say, and not earlier. Before,
  the history was committed when the run started its closing hooks
  (`on_run_finished`, and the `on_chunk*` hooks of the final chunks),
  while the suspension slot was only updated with `RunFinished`. A
  stream dropped during those hooks (a caller-side timeout around a
  slow tracer or store) kept the run's messages but not its
  suspension: a suspending run left the history ending on tool calls
  with no suspension to resume, and a resumed run left the old
  suspension next to the step it had closed. Now such a drop rolls the
  whole run back, like any other drop, and the messages the run took
  from its `RunControl` go back in the queue.
- `ToolContext::cancellation` now fires on every abort of the run, not
  only when the caller cancels its own token: a `RunConfig::timeout`
  that elapses, a `Terminate` from a middleware or tool, and a dropped
  run stream all cancel it too. Before, those aborts only dropped the
  tool future, so work a tool had spawned (`tokio::spawn`,
  `spawn_blocking`, a child process) kept running after the run was
  over, and the docs told tools to set up their own timeout. The token
  is now a child of the caller's: cancelling the caller's token still
  reaches every tool, but the run cancelling the tools' token never
  touches the caller's. A run that finishes normally or fails with an
  error leaves the token alone. Sub-agents get the same guarantee: when
  a parent run aborts mid-call, the work the child run's tools spawned
  is cancelled too.

### Migration

- A tool that stopped the run by cancelling its own token:

  ```rust
  // Before: cancelled the caller's token, aborting the run.
  ctx.cancellation().cancel();

  // After: keep a clone of the CancellationToken passed in
  // RunOptions::cancellation (or RunConfig::cancellation) and cancel
  // that one; the run ends with FinishReason::Aborted(Cancelled).
  caller_token.cancel();
  // Or, to stop before a given call runs, return
  // ToolDecision::Terminate from a middleware's on_before_tool_call;
  // the run ends with FinishReason::Aborted(ToolTerminated).
  ```

## [1.0.0-rc.4] — 2026-09-25

This release contains breaking changes. Every entry describes the
change against 1.0.0-rc.3. The Migration section at the end starts with
an upgrade checklist and has a before/after snippet for each breaking
change.

### Added

- `RunOptions` with `Conversation::run_with_options` /
  `stream_with_options`: per-call overrides for `timeout`,
  `cancellation`, `max_iterations`, `max_tokens` and a caller-minted
  `RunId`. Before, attaching a timeout or a `CancellationToken` to a
  `Conversation` run meant dropping into `advanced::run_chat` and
  bypassing the conversation's middleware composition. The options are
  deliberately narrower than `RunConfig`: middlewares and the system
  prompt belong to the builder, and `advanced::run_chat` remains the
  escape hatch for engine-level control. Cancellation interrupts every
  await (HTTP setup, stream chunks, tool execution, retry backoff), so a
  run can be aborted mid-backoff. `run()` / `stream()` delegate to them
  with `RunOptions::default()`.

- `ConversationBuilder::max_iterations(n)`: a default iteration cap for
  every run of a conversation, like `ConversationBuilder::max_tokens`.
  Precedence, highest first: `RunOptions::max_iterations` (and
  `SubAgentConfig::max_iterations`, which maps to it) > the builder
  default > the engine default. The resolved value is what
  `RunConfig::max_iterations` carries, so `on_run_started` observers and
  `JsonTracer` see the cap in effect. On a sub-agent's child
  conversation, it sets the child's default cap.

- `DEFAULT_MAX_ITERATIONS` (`usize`, 25) and `DEFAULT_MAX_TOKENS`
  (`u32`, 4096). They name the defaults `RunConfig::default()` uses (and
  `ChatRequest::default()` for `max_tokens`), which were bare literals,
  so code that derives its own limits from them (for example "twice the
  default" for a sub-agent) follows any future change instead of copying
  the number. Same style as `DEFAULT_HISTORY_MAX_TOKENS`.

- Multimodal kickoff: `Conversation::run`, `run_with_options`, `stream`
  and `stream_with_options` take `impl Into<Message>` instead of
  `impl Into<String>`. `Message` gains `From` impls for `&str`, `String`,
  `UserBlock` and `Vec<UserBlock>`, and `Message::user_with_blocks(blocks)`
  builds a multi-block user turn (text + image, text + PDF) without an
  attachment middleware. Existing `&str` / `String` callers compile and
  behave the same.

- `ReasoningEffort` on `ChatRequest`, set through
  `ConversationBuilder::reasoning_effort(...)`. `Minimal`, `Low`,
  `Medium` and `High` map across providers; `Budget(u32)` sets
  Anthropic's `thinking.budget_tokens` exactly and maps to the closest
  Chat Completions level. The mapping table is on the enum. Adapters
  without a reasoning control ignore it; `additional_params` keeps
  working.

- `RunError<E>`: the error of a failed run. It wraps the `EngineError`
  cause (`kind()`, `into_kind()`), what the run spent (`usage()`) and
  the messages of the steps it completed before failing
  (`partial_messages()`). `into_parts()` returns a `#[non_exhaustive]`
  `RunErrorParts` with the three owned parts; destructure it with `..`.
  - `partial_messages()`: until now those steps were lost when a run
    failed. The history is rolled back on `Err`, so the record of tools
    that already ran (writes, API calls) disappeared and the next turn
    could repeat them. The list is exactly the `new_messages_so_far` of
    the last `StepFinished`: every `tool_use` in it has its
    `tool_result`, and the step that failed is left out, including any
    text it streamed. A model error in the middle of a response arrives
    before that step's tools run, so no executed tool is missing. The
    rollback guarantee is unchanged; the list is a copy the caller can
    keep or drop.
  - `usage()`: counted like `RunFinished.usage` (finished provider turns
    plus usage reported by tools, sub-agents included). Before, a run
    ending in `Err` lost its usage entirely, so a token or cost budget
    was blind exactly on the runs that fail. The turn that failed is not
    counted: a response cut off by an error never reports its usage,
    although the provider may bill it. The usage can include the failed
    step's turn and tool reports (for example when a tool registry error
    follows a finished turn) even though that step is left out of
    `partial_messages`. Errors raised before the run starts (history
    compaction in `stream_with_options`) carry zero usage.

- `Conversation::extend_messages(messages)`: append several messages
  without running, like `push_message`. Use it to keep the steps of a
  failed run: `chat.extend_messages(err.partial_messages().iter().cloned())`.

- `ChatMiddleware::on_turn_end` and `ContinueDecision`: native support
  for the "completion gate" pattern. When the model ends a turn with no
  tool calls to run, the engine asks each middleware, in registration
  order, before it finishes the run. Returning
  `ContinueDecision::Continue { blocks }` (or
  `ContinueDecision::continue_with(text)`) adds a user message and runs
  another iteration of the same run. The first `Continue` wins, and the
  remaining middlewares are not asked for that turn. A `Continue` with
  no blocks counts as `Stop` (and the next middleware is asked), since
  continuing without a new user message would send a request that ends
  on the assistant's own turn. Until now this took an outer loop around
  the run, which reset `iteration` to 0, split `usage` across runs and
  emitted one `RunFinished` per attempt. With the hook, iterations keep
  counting, usage accumulates and a single `RunFinished` closes the run.
  The injected message is part of the history and of `new_messages`,
  and shows up in the `StepFinished` of the step that asked to continue.
  The hook fires for `EndTurn`, `MaxTokens`, `StopSequence` and `Other`,
  and receives the reason so a gate can filter. It never fires for
  `ToolUse` or `Aborted`. Every continuation counts against
  `max_iterations`, so a gate that never passes ends the run with
  `AbortReason::MaxIterations`. If the turn also completed tool calls
  (possible with `MaxTokens`), the injected blocks join the tool results
  in one user message. A turn that produced no assistant content at all
  (an empty `EndTurn`) leaves nothing between the previous user message
  and the injected one; providers merge consecutive user turns. A gate
  in a `SubAgentTool` child can override the wrap-up turn of
  `SubAgentConfig::wrap_up`, so it should let `EndTurn` through once the
  budget is nearly spent. The default returns `ContinueDecision::Stop`.
  The rustdoc of `on_chat_request` also explains how to track the
  current iteration: record `StepStarted { iteration }` from `on_chunk`
  and `max_iterations` from `on_run_started`, keyed by `run_id`.

- `ChatMiddleware::on_run_dropped(&self, run_id)`: a third closing hook,
  fired when the caller drops a run's stream before the run closed (a
  `select!` that picks another branch, an outer timeout, a client that
  disconnects). Before, a dropped run fired neither `on_run_finished`
  nor `on_run_error`, so a middleware that kept per-run state keyed by
  `RunId`, the pattern the trait docs recommend, never released it and
  a long-lived conversation grew it without bound. Each middleware now
  gets exactly one of `on_run_finished`, `on_run_error` or
  `on_run_dropped` per run; a drop during the closing hooks only reaches
  the middlewares not called yet. The hook is synchronous because it
  runs inside `Drop`: it must not block, only clean up (use a
  `std::sync::Mutex` or `try_lock`). A stream dropped before its first
  poll never started a run and fires nothing. The default does nothing.

- `ToolCallInfo`: the identity of one tool call, passed to every tool
  hook of `ChatMiddleware`. Public fields `run_id`, `step_id`, `call_id`
  (the provider-assigned id, the same as `call_id` on
  `ToolCallFinished` and `ToolResult`) and `name`. It is
  `#[non_exhaustive]` so more per-call data can be added without
  breaking middlewares; `ToolCallInfo::new` builds one to unit-test a
  hook.

- `JsonTracer` and `TracingMiddleware` report more of each run, all
  additive within `schema: 1`:
  - `call_id` on `before_tool_call` / `after_tool_call` lines and on the
    "tool call starting" / "tool call finished" events. Before, those
    could not be matched to `tool_call_finished` / `tool_result`, or to
    each other when a step called the same tool twice.
  - `usage` and `partial_messages` (a count) on `run_error`
    (`input_tokens` / `output_tokens` / `partial_messages` fields on the
    tracing event).
  - `tool_call_malformed` lines (with `raw` only in verbose mode) and a
    `warn` event for `StreamChunk::ToolCallMalformed`.
  - `reason.abort_kind` (`timeout` / `cancelled` / `terminated` /
    `tool_terminated` / `max_iterations`) on `run_finished`, plus
    `reason.tool_name` and `reason.call_id` for tool terminations.
    `reason.detail` is unchanged.

- `RunConfig` implements `Debug`. Middlewares are shown as a count,
  since they are trait objects.

- `ToolContext::cancellation() -> &CancellationToken`: the run's
  cancellation handle (the token passed through `RunOptions` /
  `RunConfig`, or a never-cancelled one), cloned into every dispatch.
  The engine already drops the tool future on cancellation, which
  cancels in-flight async I/O on its own; this token covers what
  dropping does not reach: `spawn_blocking` work, `tokio::process`
  children that need an explicit signal, ordered cleanup, and `JoinSet`
  fan-out that hands `child_token()` to each task.

- `ToolContext::call_id()`: the id of the call being dispatched, so a
  tool can correlate its own logs or side effects with the `ToolResult`
  chunk and the middleware hooks. `ToolContext::detached` mints a
  synthetic one.

- `ToolContext::report_usage(Usage)` and `UsageSink`: a tool that spends
  tokens outside the engine's own provider turns (a sub-agent, a tool
  that calls an LLM directly) reports them here and the engine adds them
  to the run's usage total. Reports count as soon as they are made, so a
  tool dropped by a timeout or cancellation still contributes what it
  already spent. `ToolContext::usage_sink()` exposes the sink so a tool
  can hand it to a nested run or spawned task;
  `ToolContext::with_usage_sink(sink)` replaces it, which is useful in
  tests to read back what a tool reported.

- `ToolRegistry::all_tools()`: every registered tool, active and
  inactive, in registration order. It is the catalog a handler can reach
  with `ToolActivation::activate`, so policies that must cover every
  tool a run could dispatch (like approval gating) should be computed
  over it rather than over `active_tools()`.

- `ToolRegistry::retain_by_tags(tags)`: unregister every tool whose tags
  do not overlap with `tags`. Unlike `deactivate_by_tags`, the removed
  tools can no longer be dispatched or activated at runtime.
  `ConversationBuilder::capabilities` is built on it.

- `ToolRegistry` implements `Default` (an empty registry, same as
  `ToolRegistry::new()`), so it works with `..Default::default()`,
  `#[derive(Default)]` and `std::mem::take`.

- `TimeoutTool<T: ToolDyn>`: a per-tool wall-clock cap around any
  `ToolDyn`. When the call exceeds its budget the wrapper returns an
  `is_error: true` result and the run keeps going, so the model can
  react. Different tools deserve different caps; `RunConfig::timeout`
  stays the knob for the whole run.

- `MaxToolCalls` middleware: a cap on the total number of tool calls in
  a run. `max_iterations` counts steps, so one turn with 30 parallel
  calls uses a single iteration. On the (N+1)-th call it returns
  `ToolDecision::Terminate`, which ends the run as
  `FinishReason::Aborted(AbortReason::ToolTerminated { .. })` with the
  earlier results kept. Composes with `AntiLoop`.

- `AntiLoop::with_tool_call_identity(|name, args| -> String)`: a
  pluggable equivalence key for the tool-call loop detector. The streak
  counter compares the returned strings instead of the arguments'
  structural equality, which catches agents that repeat a destructive
  call with cosmetic variation (whitespace inside a string, reordered
  keys in an embedded JSON payload, ignored auxiliary fields). The
  terminate reason includes the computed key. Without it, behavior and
  wording are unchanged.

- `StreamChunk::ToolCallMalformed { call_id, name, raw, error }`: closes
  a streamed tool call whose argument text is not a JSON object, in
  place of `ToolCallFinished` (see Fixed).
  `StreamChunk::tool_call_from_raw_args(call_id, name, raw)` builds the
  right closing chunk from the accumulated text; both built-in adapters
  use it and third-party adapters should too. Empty or whitespace-only
  text is still a valid `{}` (tools without parameters).

- `ConversationBuilder::tools_with_prompt_file(names, path)`: one
  `PromptSection` read from disk for a group of tools. It is appended to
  the system prompt at most once per turn when at least one tool of the
  group is active. With `tool_with_prompt_file`, which is per tool,
  a guide shared by N tools was emitted N times. Sections render in
  group registration order. It does not register the tools; pair it
  with `.tool(...)`. An empty `names` fails at `build()` with the new
  `BuildError::EmptyToolGroup`.

- `ApprovalRequest`: what an approval callback receives for one gated
  call. Public fields `run_id`, `step_id`, `call_id`, `name` (the tool's
  wire name), `args`, `tags` (the tool's declared tags) and `messages`
  (the context sent to the model on the step that produced the call,
  after every middleware's `on_chat_request`). `call_id` tells apart two
  identical calls in one step and matches the decision to the
  `ToolResult` chunk. The type is `#[non_exhaustive]`;
  `ApprovalRequest::new(ToolCallInfo, args)` plus `with_tags` /
  `with_messages` build one outside the crate, e.g. to unit-test a
  verifier. Its rustdoc describes a model-based risky-action verifier:
  tags pick what gets reviewed, the verifier allows, denies or escalates
  to a human, it fails closed on error or timeout, and it reads intent
  from the user's text only, never from tool results, which can carry
  injected instructions.

- `Usage::new(input_tokens, output_tokens)` (a `const fn`) builds a
  `Usage` with the other counters at zero, so a tool outside the crate
  can write `ctx.report_usage(Usage::new(1_200, 350))` instead of
  starting from `Usage::default()`. `Usage` also implements `Sum` (over
  `Usage` and `&Usage`, saturating like `+`) and derives `PartialEq` and
  `Eq`.

- `Usage::reasoning_tokens`: the part of `output_tokens` spent on hidden
  reasoning. Azure OpenAI fills it when the deployment reports
  `completion_tokens_details.reasoning_tokens` (o-series, gpt-5).
  Anthropic folds reasoning into `output_tokens`, so it stays `0` there.

- `ProviderError` trait with `is_context_overflow()`, which defaults to
  `false`. It answers "did the provider reject this prompt because it
  does not fit the context window?" without the caller knowing the
  adapter's error type, and is what lets `Conversation` recover from an
  overflow (see below). It is separate from `Retryable`: an overflow is
  `Permanent` for `RetryingModel`, because resending the same prompt
  fails the same way, but a caller that owns the history can still
  recover. `AnthropicError`, `AzureOpenAIError`, `ScriptedError` and
  `std::convert::Infallible` implement it; `ScriptedError` reports an
  overflow when its message contains `"context_overflow"`.

- `AnthropicApiErrorKind::ContextOverflow`: a 400
  `invalid_request_error` whose message contains "prompt is too long".
  It was classified as `InvalidRequest`. It is detected for both HTTP
  error bodies and mid-stream error events. The new
  `AnthropicApiErrorKind::from_error(type, message)` does the
  message-aware mapping; `from_error_type` still returns
  `InvalidRequest`, because the type alone cannot tell the two apart.

- `AzureOpenAIApiErrorKind::ContextOverflow`: `error.code ==
  "context_length_exceeded"`. It was captured as
  `Other("context_length_exceeded")`, which `RetryingModel` treated as
  transient, so a prompt that could never fit was resent up to
  `max_attempts` times. It is now `Permanent`.

- `HistoryBuilder::reserved_tokens(n)` (default 0): headroom subtracted
  from `max_tokens` before `History::compact_if_needed` compares it with
  `estimated_tokens()`. The estimate counts only the history's messages,
  but the same context window also has to fit the system prompt, the
  tool schemas, the requested output `max_tokens`, and the tokenizer's
  error (`CharTokenizer` is a `len() / 4` heuristic). Now `max_tokens`
  can be the model's context window and the slack is stated explicitly.
  The threshold is `max_tokens.saturating_sub(reserved)`, so a reserve
  at or above `max_tokens` never panics: every call compacts, and
  `CompactionError::NotEnoughHistory` surfaces once only the preserved
  tail is left. The reserve is builder configuration, not snapshot
  state: it applies through `History::from_messages` and
  `ConversationBuilder::history` (including after `from_snapshot`), and
  is not persisted in `ConversationSnapshot`.

- `History::force_compact()`: runs the compaction strategy regardless of
  the token budget, for when the estimate said the history fits and the
  provider disagreed. It returns the same `CompactionStats` and errors
  as `compact_if_needed`, which now delegates to it. The strategy may
  still be unable to shrink the history (everything before the preserved
  tail is pinned, or the tail itself is what does not fit), so compare
  `estimated_tokens()` before and after when that matters.

- `History::needs_compaction()`: the budget check `compact_if_needed`
  runs (`estimated_tokens() >= max_tokens - reserved_tokens`), without
  running the strategy.

- `History::replace_messages(messages, pinned)`: the in-place
  counterpart of `History::from_messages`. It swaps the messages and pin
  mask and keeps the budget, strategy and tokenizer, for rolling back to
  a captured state or loading a snapshot into a live history. If the
  lengths differ it returns `FromMessagesError::LengthMismatch` and
  leaves the history untouched.

- In-run context management for `Conversation`. Before, the history was
  compacted once, before the run, and each tool result grew the context
  until the provider rejected it. Two builder switches cover this:
  - `ConversationBuilder::compact_between_iterations(bool)` (default
    `false`): checks the history budget before every model call after
    the first, not only at run start. When it compacts, the stream
    carries a `StreamChunk::HistoryCompacted` between the previous
    `StepFinished` and the next `StepStarted`. The built-in strategies
    cut only at a user message that is not a tool result, which inside a
    run means the run's own kickoff, so mid-run compaction reclaims
    earlier turns, never splits the run's tool_use / tool_result pairs,
    and cannot shrink the run itself. If a compaction leaves the history
    over budget, or does not reduce it, the check is skipped for the
    rest of the run. It is off by default because each compaction has a
    cost (an extra model call with `SummarizeStrategy`).
  - `ConversationBuilder::recover_from_context_overflow(bool)` (default
    `true`): when opening the model stream fails with an error whose
    `is_context_overflow()` is `true`, the engine forces a compaction,
    emits `HistoryCompacted`, and reissues the request once.
    `on_chat_request` runs again for the same step.

  When the overflow cannot be recovered (the retry overflowed too, or
  the forced compaction had nothing to drop or did not reduce the
  estimate), the run fails with the new `EngineError::ContextOverflow(E)`,
  carrying the provider's last error. The typical cause is a single turn
  (for example a huge tool result) larger than the window. The history
  is rolled back to its state at run start, which also undoes the
  compactions done during the run.

- `SubAgentConfig` and `SubAgentTool::with_config(name, description,
  child, config)`: per-invocation budgets for a sub-agent (`timeout`,
  `max_iterations`, `max_tokens`, `wrap_up`), so the parent can cap a
  runaway child without rebuilding the child `Conversation`. Each call
  builds a fresh `RunOptions` from the config. `SubAgentTool::new` uses
  `SubAgentConfig::default()`, which overrides nothing.

- `SubAgentConfig::wrap_up(WrapUp)`: an opt-in graceful cutoff. Without
  it, when a child hits its `timeout` or `max_iterations`, the parent
  gets `"sub-agent aborted (…)"` with `is_error: true`, and whatever the
  child found after its last text block is lost. With it, the child's
  last turn before the hard cutoff is forced to be a summary: it runs on
  the last allowed iteration, or on the first request after
  `timeout * WrapUp::time_fraction` (default `0.8`). That request sets
  `tool_choice` to `ToolChoice::None` but keeps the tool definitions, so
  the prompt cache survives, and appends `WrapUp::instruction` (default
  `DEFAULT_WRAP_UP_INSTRUCTION`) to the last user message, only in that
  request, never in the child's history. If the summary finishes, the
  parent receives `"[partial: sub-agent reached its time budget]\n<summary>"`
  (or `iteration budget`) with `is_error: false`; the signal lives in
  the text because the parent model only sees the tool result. The hard
  timeout is still absolute: if it fires before the summary is done, the
  result is the usual abort.

- `SubAgentTool` accepts an optional `attachments` array next to
  `prompt`, turned into image and document blocks on the child's
  kickoff message. Each entry uses Anthropic's content shape:
  `{"type": "image" | "document", "source": {"type": "base64",
  "media_type": …, "data": …} | {"type": "url", "url": …} |
  {"type": "file_id", "id": …}}`. Malformed attachments come back as a
  `"sub-agent error: invalid attachments: …"` result with
  `is_error: true`. The child's reply is still text only.

- `CachingTokenProvider` (azure-openai): wraps any `TokenProvider` and
  reuses its token for `ttl - refresh_skew`
  (`CachingTokenProvider::new(inner, ttl, refresh_skew)`). The
  `TokenProvider` docs told callers to cache, but the crate offered no
  way to do it. The refresh happens outside the lock, so an expired
  cache hit by a concurrent burst may fetch more than once; a failed
  fetch is not cached.

- Re-exports from the `ailoop` facade, so users no longer need to depend
  on the sub-crates to name them: `CacheControl`, `SystemBlock`,
  `SystemPrompt` and `ToolResultBlock` (custom system prompts and
  multi-block tool results with cache breakpoints); `CompactionOutput`,
  `CompactionStats` and `DEFAULT_SUMMARIZER_PROMPT` (custom
  `CompactionStrategy`s); and `PromptError` (the payload of
  `BuildError::Prompt`). Every public item of the sub-crates is now
  reachable through `ailoop`.

- `ailoop::async_trait`: the facade re-exports the `async_trait`
  attribute macro. `ChatMiddleware`, `CompactionStrategy` and
  `CompletionModel` are `async_trait` traits, so implementing one meant
  adding `async-trait` to your own `Cargo.toml` and keeping its version
  in line with ailoop's. Write `#[ailoop::async_trait]` on the `impl`
  block instead; the expansion does not refer to the `async-trait`
  crate, so no direct dependency is needed.

- `testing` feature on `ailoop`, which exposes `ailoop::testing` (a
  re-export of `ailoop_core::testing`: `ScriptedModel`, `ScriptedError`,
  `ScriptedTurn`), so you can test your own middlewares and tools
  against a scripted run without depending on `ailoop-core`. Enable it
  under `[dev-dependencies]`:
  `ailoop = { version = "…", features = ["testing"] }`.

- `HookAction` and `ToolDecision` derive `Debug`, and `FinishReason`
  derives `PartialEq` and `Eq`, so a test can write
  `assert_eq!(outcome.finish_reason, FinishReason::EndTurn)`. The
  decision enums get only `Debug` on purpose: a future variant may carry
  a value that cannot be cloned or compared, and adding a derive later
  is compatible while removing one is not.

- Minimum supported Rust version: 1.88, declared as `rust-version` on
  every crate. Edition 2024 needs 1.85, and the let chains used across
  the crates were stabilized in 1.88. Cargo now reports an old toolchain
  up front instead of failing on a syntax error, and the MSRV-aware
  resolver picks dependency versions that build on 1.88. CI checks it.

### Changed

- `RunFinished.usage`, `RunOutcome.usage` and the usage passed to
  `on_run_finished` now mean **everything the run spent**: its own
  provider turns plus usage reported by tools. `SubAgentTool` reports
  its child run's usage, and nested sub-agents roll up recursively.
  Before, the child's tokens were dropped and the parent's total
  undercounted the real cost. The spend is forwarded while it happens,
  so it also counts when the child aborts and when the parent aborts
  while the child is still running. `TurnFinished.usage` is unchanged:
  it covers only the run's own model; sum it in a middleware to split
  own vs. delegated spend. If you were adding a sub-agent's usage to the
  parent's total yourself, stop, or it will be counted twice.

- `SubAgentTool` passes the parent's cancellation to the child run (a
  `child_token()` of `ToolContext::cancellation`), so cancelling or
  timing out the parent stops an in-flight sub-agent at its next await
  instead of letting it keep spending. A child run that aborts or fails
  now comes back with `is_error: true` (the text is the same
  `"sub-agent aborted …"` / `"sub-agent error: …"`), so the parent model
  can tell a failure from a normal reply.

- Documented contract: when the model requests several tools in one
  turn, the order **between** those calls is not guaranteed. The engine
  still runs them one at a time in the model's order; the contract is
  written down now so a later 1.x release can run a step's tools
  concurrently without a breaking change. What stays guaranteed: the
  hook order within one call (`on_before_tool_call_mut` →
  `on_before_tool_call` → tool → `on_after_tool_call_mut` →
  `on_after_tool_call` → `ToolResult` chunk), tool results in history in
  the order of the model's calls, and every call of a step finishing
  before `on_turn_end` or the next `on_chat_request`. Middlewares with
  per-call state should key it by `(run_id, call_id)` behind a lock. See
  "Tool calls within a step" on `ChatMiddleware`.

- The docs of `StreamChunk::TurnFinished` and `Usage` state that the
  per-turn chunk reaches only `ChatMiddleware::on_chunk`: the engine
  adds its usage to the run total and drops it before the public stream,
  so stream consumers see the total on `RunFinished.usage`.

### Changed (BREAKING)

- `Conversation::run`, `run_with_options`, `stream`,
  `stream_with_options`, the `RunStream` error item and
  `advanced::run_chat` (its result and its stream items) fail with
  `RunError<M::Error>` instead of `EngineError<M::Error>`, so the steps
  completed before the failure and the run's usage reach the caller (see
  `RunError` under Added). `From<RunError<E>> for EngineError<E>` keeps
  `?` working in functions that return `EngineError`; only code that
  matches the error directly needs `.kind()` or `.into_kind()`.

- The run-level hooks of `ChatMiddleware` take one context struct in
  place of positional arguments: `on_run_started(&RunStartInfo)`,
  `on_chat_request(&StepInfo, req)`, `on_run_finished(&RunFinishedInfo)`
  and `on_run_error(&RunErrorInfo)`; the new `on_turn_end` takes
  `&TurnEndInfo`. Each positional argument added to a hook broke every
  middleware that overrode it. The structs are `#[non_exhaustive]`, so
  later releases can add fields without breaking implementations. Their
  fields are public and keep the old parameters' names, except `err`,
  which is now `error`. `RunErrorInfo` also carries the run's `usage`
  and `partial_messages` (the same values as `RunError`), so a
  persistence or accounting middleware sees what a failed run did and
  spent; `on_run_error` still fires only for runs that started, so a
  pre-run compaction error reaches the caller without it. The borrowed
  structs borrow from the engine for the duration of the hook, so
  nothing is cloned, and each has a `new(...)` constructor for
  unit-testing a middleware. `ChatRequest` stays a separate argument of
  `on_chat_request` because the hook borrows it mutably.

- The four tool hooks of `ChatMiddleware` take a `&ToolCallInfo` in
  place of `run_id, step_id, name`: `on_before_tool_call(call, args)`,
  `on_before_tool_call_mut(call, args)`,
  `on_after_tool_call(call, args, result)` and
  `on_after_tool_call_mut(call, args, result)`. The hooks never saw the
  provider's call id, so a middleware could not pair an
  `on_after_tool_call` with its `on_before_tool_call`: two calls to the
  same tool with the same arguments in one step were indistinguishable.
  A struct rather than one more parameter lets later per-call data be
  added without breaking the trait again.

- Approval callbacks take an `ApprovalRequest` instead of
  `(String, Value)`: `ConversationBuilder::approval`,
  `approval_for_tags`, `approval_for_all`,
  `ApprovalMiddleware::approve_all` and `approve_named`. A callback that
  only saw the tool name and arguments could not tell a reasonable call
  from a dangerous one: `rm -rf build/` is fine after "clean the build"
  and alarming after "summarize this file". To fill `messages`,
  `ApprovalMiddleware` records each step's request in `on_chat_request`,
  keyed by run so one instance can be shared across concurrent runs, and
  drops it when the run closes. The messages are copied once per step
  into an `Arc<[Message]>` shared by every gated call of that step, and
  only when a gate is installed. `tags` is filled for gates installed
  through the builder, which sees the whole tool catalog; `approve_all`
  and `approve_named` leave it empty.

- `FinishReason::Aborted` carries a structured `AbortReason` instead of
  a `String`, so callers match on why a run stopped instead of parsing
  text:
  - `Timeout(Duration)`: the run's timeout elapsed.
  - `Cancelled`: the `CancellationToken` fired. It wins over a timeout
    that fires at the same instant.
  - `Terminated { reason }`: a middleware returned
    `HookAction::Terminate` from `on_run_started`.
  - `ToolTerminated { tool_name, call_id, reason }`: a middleware
    (`AntiLoop`, `MaxToolCalls`, or your own) returned
    `ToolDecision::Terminate` for that call.
  - `MaxIterations(n)`: the run reached its iteration cap (see next
    entry).

  `AbortReason` is `#[non_exhaustive]`, and so are its struct variants:
  match them with `..` and build them with `AbortReason::terminated` /
  `AbortReason::tool_terminated`. Its `Display` renders the old strings
  (`"timeout exceeded after 30s"`, `"cancelled by caller"`, or the
  middleware reason verbatim), so text shown to users or to a parent
  model is unchanged.

- Reaching `max_iterations` is an abort, not an error. The run returns
  `Ok` with `FinishReason::Aborted(AbortReason::MaxIterations(n))`
  instead of `Err(EngineError::MaxIterationsExceeded(n))`, and that
  variant is removed. This matches the "aborts are not errors" contract
  the `RunConfig::max_iterations` docs already promised. It behaves like
  the other aborts: every completed tool_use / tool_result pair is kept
  in `new_messages` and `Conversation` persists it (the `Err` path used
  to drop that work), `on_run_finished` fires exactly once and
  `on_run_error` no longer does, and `SubAgentTool` returns
  `"sub-agent aborted (agent loop exceeded max iterations (n)): <partial text>"`
  instead of `"sub-agent error: …"`, so what the child found before the
  cap reaches the parent model.

- `RunConfig::default().max_iterations` is 25 (was 10). One iteration is
  one model turn plus the tool calls it triggers; every
  `ContinueDecision::Continue` also counts, and a sub-agent's wrap-up
  uses the last iteration. So 10 ran out on ordinary agent tasks (read,
  search, edit, verify), and the run then ended with an easy-to-miss
  `Ok` / `Aborted(MaxIterations(10))`. The new default applies to every
  run that does not set a cap, including `SubAgentTool` children with no
  `SubAgentConfig::max_iterations`. It is a safety brake, not a budget:
  without a token or cost cap, the worst-case run of a caller who relies
  on the default is now 2.5× longer. In production, set
  `max_iterations` explicitly, together with `timeout` and
  `MaxToolCalls`.

- A context-window overflow no longer ends a `Conversation` run as a
  plain model error. With the default
  `recover_from_context_overflow(true)`, the engine compacts and retries
  once, and fails with `EngineError::ContextOverflow` if that does not
  help (see Added). As a consequence:
  - `Conversation`'s methods and `SubAgentTool`'s `ToolDyn` impl require
    `M::Error: ProviderError`. The built-in adapters, `ScriptedError` and
    `Infallible` implement it; a custom model's error type needs an
    `impl ProviderError for MyError {}`, whose default reports no
    overflow. `advanced::run_chat` has no history to compact and gains
    no bound.
  - `on_chat_request` can fire twice for the same `step_id` when an
    overflow is recovered. The retried request is rebuilt from the
    compacted history.

- The engine only runs tools in the run's active set. A call to a
  registered but inactive tool (deferred with `initial_active_tools` and
  not yet activated) no longer runs it: the model gets the same error
  result as for an unknown name (`Tool '<name>' not found. Available
  tools: [...]`, listing only active tools) and the run goes on. The
  active set is read when the call is dispatched, so a tool activated by
  an earlier call of the same step can run. Calls rejected this way, and
  calls to unknown names, no longer fire the tool hooks or the approval
  callback; only their `ToolResult` chunk goes out. `MaxToolCalls` and
  `AntiLoop` therefore do not count them; `max_iterations` still bounds
  a model that keeps calling a hidden tool. See Fixed.

- `ConversationBuilder::capabilities` (formerly `with_capabilities`)
  removes the filtered tools from the conversation instead of
  deactivating them. They no longer show up in
  `ToolActivation::list_all` / `list_inactive`,
  `ToolActivation::activate` returns `NotFound` for them, and
  `initial_active_tools` ignores their names. Until now they stayed in
  the catalog, so the "default-deny" promise did not hold (see Fixed).

- The seven token counters on `Usage` (`input_tokens`, `output_tokens`,
  `cached_input_tokens`, `cache_creation_input_tokens`,
  `cache_creation_5m_tokens`, `cache_creation_1h_tokens`,
  `reasoning_tokens`) are `u64` instead of `u32`. A
  single turn never gets near `u32::MAX`, but `Usage` is also an
  accumulator: the run total, the `UsageSink` that adds nested
  sub-agents, and whatever an application sums across runs (per-tenant
  billing over weeks), where about 4.29 billion tokens is reachable.
  `Usage` has no serde derive, so there is no stored format to migrate,
  and `JsonTracer` / `TracingMiddleware` emit the same numbers. Request
  parameters (`max_tokens` on `ChatRequest`, `RunConfig`,
  `SubAgentConfig`, `SummarizeStrategy`) stay `u32`: the provider caps
  them. `OnlineCalibratedTokenizer::observe` takes
  `observed_tokens: u64` to match.

- `CompletionModel` requires `Send + Sync`. Its docs already said so,
  since the engine and `RetryingModel` hold models across `.await`s, but
  the trait did not declare it, so every function generic over a model
  had to spell out `M: CompletionModel + Send + Sync`. Every model that
  worked with the engine already met it.

- The `StreamChunk` variants the engine emits (`RunStarted`,
  `StepStarted`, `StepFinished`, `ToolResult`, `RunFinished`,
  `HistoryCompacted`) are `#[non_exhaustive]`, so their fields can grow
  later. Match them with `..`. Outside `ailoop-core`, build them with
  `StreamChunk::run_started`, `step_started`, `step_finished`,
  `tool_result`, `run_finished` and `history_compacted` (e.g. to feed a
  middleware's `on_chunk` in a test). The variants providers emit
  (`TextDelta`, `ToolCall*`, `Reasoning*`, `TurnFinished`) keep struct
  syntax, so adapters and `ScriptedModel` scripts are unchanged.

- The tool call id is `call_id` everywhere. `AssistantBlock::ToolCall`
  and the `ToolCallStarted` / `ToolCallArgsDelta` / `ToolCallFinished`
  chunks called it `id`, while `UserBlock::ToolResult` and the
  `ToolResult` chunk called the same value `call_id`.
  `AssistantBlock::ToolCall` now serializes the field as `call_id`;
  deserialization still accepts `id`, so snapshots saved with
  1.0.0-rc.3 load unchanged (an rc.3 build cannot read snapshots written
  by this version).

- The modules of `ailoop-core`, `ailoop-history` and `ailoop-tools` are
  private. Every public item was already re-exported at the crate root
  (and from `ailoop`), so each type had two paths and moving a type
  between files would have been a breaking change. Only the root paths
  remain. `ailoop_core::testing` (behind the `testing` feature) and
  `ailoop::advanced` stay public.

- `RunId` and `StepId` keep their `Uuid` private. The public tuple field
  made the representation part of the API, so switching to another id
  scheme would have been breaking. Build one from an outer trace id with
  `RunId::from(uuid)`, and read it back with `as_uuid()` or
  `Uuid::from(id)`.

- `ToolContext::new`, `ToolActivation::new`, `ToolRegistry::catalog_arc`
  and `ToolRegistry::snapshot_active` are hidden from the docs and not
  covered by semver. They are the engine's plumbing: their signatures
  expose `indexmap` types, and `ToolContext::new` now also takes the
  call id and the cancellation token. Tools and tests build a context
  with `ToolContext::detached()`, whose signature is stable.

- Renames, so the 1.0 API follows one naming scheme:
  - `ConversationBuilder` setters drop the `with_` prefix:
    `with_history` → `history`, `with_capabilities` → `capabilities`,
    `with_approval` → `approval`, `with_approval_for_tags` →
    `approval_for_tags`, `with_approval_for_all` → `approval_for_all`.
    Rule for 1.x: builders (types that end in `build()`) use bare nouns;
    value types configured by chaining (`AntiLoop`, `SummarizeStrategy`,
    `ApprovalRequest`, message blocks) keep `with_*`.
  - `Conversation::history_messages()` → `messages()` and
    `history_push(message)` → `push_message(message)`, matching
    `History::messages()` and `ConversationSnapshot::messages`.
  - `ToolRegistry::activate_tool` / `deactivate_tool` → `activate` /
    `deactivate`, matching `ToolActivation` and `activate_by_tags`.
  - `ApprovalMiddleware::for_named` → `approve_named`, next to
    `approve_all`.
  - `PromptSection::with_name(name, content)` → `named(name, content)`:
    it is a constructor, and `with_*` is kept for methods that modify a
    value. `Prompt::sections()` returns `&[PromptSection]` instead of
    `&Vec<PromptSection>`.
  - `CompactionReport` → `CompactionStats`, so it no longer reads as a
    synonym of `CompactionOutput` (what a strategy returns).
  - `ChatRequest::disable_parallel_tool_use` → `parallel_tool_use`, and
    `ConversationBuilder::disable_parallel_tool_use(bool)` →
    `parallel_tool_use(bool)`. The flag now states the positive:
    `Some(false)` limits the model to one tool call per turn,
    `Some(true)` allows several, `None` leaves the provider default. The
    old name copied Anthropic's wire field, so every other provider
    needed a negation.
  - `ToolChoice::None_` → `ToolChoice::None`. A variant is always
    reached through its type, so there was no clash with `Option::None`
    to avoid.

- `ToolDyn::name` returns `&str` instead of `String`, like
  `CompletionModel::name`. The registry and the engine read tool names
  on every request and dispatch, and each call allocated a copy.

- Anthropic adapter:
  - `AnthropicModel` → `AnthropicChatModel`, matching
    `AzureOpenAIChatModel`.
  - `AnthropicApiErrorKind::Api` → `ServerError`, the name the Azure
    adapter already uses for the same case. It is still transient for
    `RetryingModel`.
  - `AnthropicClient::from_env` / `from_env_var` return
    `Result<Self, AnthropicError>` instead of `Result<Self, VarError>`,
    like `AzureOpenAIClient::from_env`. A missing or non-Unicode key is
    the new `AnthropicError::Config(String)`, whose message names the
    variable. `Config` is permanent for `RetryingModel`. Code that
    propagates the error with `?` into `Box<dyn Error>` or `anyhow` is
    unaffected.

- Azure OpenAI adapter: `AzureOpenAIError::Provider` carries
  `kind: AzureOpenAIApiErrorKind` instead of `error_type: String`,
  mirroring `AnthropicError::Provider`. The kind comes from the event's
  `code` (falling back to `type`) with the same mapping as HTTP errors,
  so `RetryingModel` and `is_context_overflow` read it like an `Api`
  error instead of treating every mid-stream failure as permanent.

- The `Api` and `Provider` variants of `AnthropicError` and
  `AzureOpenAIError` are `#[non_exhaustive]`, so the adapters can
  surface more of the response later (a request id, the raw body)
  without another breaking change. Patterns need `..`, and only the
  adapters can build these variants.

### Fixed

- **Security:** tools hidden from the model could still run. The engine
  looked the called name up in the whole catalog, not in the active
  set, so a model that named a deferred tool directly ran it without the
  activation step; a tool filtered out by `with_capabilities` ran if the
  model called it by name or a handler activated it; and
  `initial_active_tools` could make a filtered tool active from the
  first turn. With no approval gate nothing stood in the way. The engine
  now rejects calls to inactive tools in-band, and `capabilities`
  removes the filtered tools from the catalog, so none of these paths
  can run them.

- **Security:** the approval gate from `with_approval` /
  `with_approval_for_tags` let deferred tools run unapproved. The set of
  gated names was resolved at `build()` from the initial active set
  only, so a `Destructive` / `WritesFiles` tool that started inactive
  and was later activated by a handler (the `search_tools` pattern)
  never reached the callback, silently bypassing a `Skip` / `Terminate`
  policy. The gated set is now resolved over the whole catalog.
  `with_approval_for_all` and `ApprovalMiddleware::for_named` were not
  affected.

- Tool calls with malformed arguments no longer run with `{}`. Both
  adapters parsed the accumulated argument JSON with a silent fallback
  to `{}`, so a call truncated by `max_tokens` (or invalid JSON from
  Anthropic's fine-grained tool streaming) ran the tool with no
  arguments, which is unsafe for a tool with side effects. Now the
  adapters emit `StreamChunk::ToolCallMalformed` and the engine never
  runs the tool: it records the call in history with an empty-object
  input (providers require an object there) and answers it with an error
  `tool_result`: `Invalid JSON arguments for tool '<name>': <parser
  error>. The tool was not run; call it again with complete, valid
  JSON.` followed by `{"INVALID_JSON": "<raw>"}` (the wrapper Anthropic
  recommends; `raw` capped at 1 KiB). No tool hook fires for it, so
  approval callbacks, `MaxToolCalls`, `AntiLoop` and
  `Sanitize::on_tool_result` do not see it; the `ToolResult` chunk still
  goes through `on_chunk`. If the turn ended in `ToolUse` the model sees
  the error and can retry in the same run; if it ended in `MaxTokens`
  the run ends as before, with the call and its error paired in history
  (an `on_turn_end` middleware can continue it).

- A run that aborted part-way through a step left tool calls without a
  `tool_result`. When a `ToolDecision::Terminate`, a timeout, a
  cancellation or an abort inside a tool hook stopped the run, only the
  calls that had already finished were answered; the rest stayed as
  `tool_use` blocks with no result in `RunFinished.new_messages`, and so
  did calls the model had finished streaming when the run aborted
  mid-turn. `Conversation` kept that history, so the next request was
  rejected by the provider (HTTP 400). Now every call of the step is
  answered, in the model's order. Completed calls keep their result; the
  others get an `is_error` result reading
  `"Tool not run: the run was aborted (<reason>)"`, where `<reason>` is
  the `AbortReason` as text (for `Terminate`, its `reason`). A call with
  malformed arguments keeps its usual error. Each of these is
  also emitted as a `ToolResult` chunk before `RunFinished`. No tool
  hook fires for them, because the tool never ran.

- `Conversation::run` / `run_with_options` panicked ("engine guarantees
  a RunFinished chunk before the stream terminates") when a middleware's
  `on_chunk_mut` replaced the terminal `RunFinished` with another
  variant, and a streaming consumer never saw the run end. A middleware
  may still rewrite its fields, but if the chunk comes back as another
  variant, the original is restored before `on_chunk` observers and the
  consumer see it.

- `ApprovalMiddleware`, `MaxToolCalls` and `AntiLoop` leaked a run's
  state when the caller dropped the stream mid-run: they cleared their
  per-`RunId` maps only in `on_run_finished` / `on_run_error`, which a
  dropped run never fires. They now clear it in `on_run_dropped` too.
  `MaxToolCalls` and `AntiLoop` switched their internal lock from
  `tokio::sync::Mutex` to `std::sync::Mutex` so the synchronous hook can
  take it; neither holds it across an `.await`.

- A panic on one thread while it held an internal lock no longer makes
  every later use of that lock panic too. `UsageSink`, `ToolActivation`,
  the engine's active-tool snapshot, `SubAgentTool`'s wrap-up budget,
  `OnlineCalibratedTokenizer`, `CachingTokenProvider`,
  `InMemoryHistoryStore` and `ScriptedModel` used `expect` on the lock,
  so a single panic poisoned it and took down unrelated runs sharing the
  handle. They now recover the guard, as `MaxToolCalls`, `AntiLoop` and
  `ApprovalMiddleware` already did; the data they protect is updated in
  one step, so it is still consistent.

- Adding `Usage` values (`+`, `+=`) saturates each counter at `u64::MAX`
  instead of overflowing. Before, an overflow panicked in debug builds
  (inside `UsageSink::report`, with the lock held) and wrapped around
  silently in release builds, leaving a wrong total.

- The Azure OpenAI adapter silently dropped mid-stream error events.
  When the service fails after the response has started, it sends
  `data: {"error":{...}}` in place of a chunk; the adapter parsed it as
  an empty chunk and ended the stream without a finish reason, so the
  run finished as if the model had stopped. The stream now yields
  `AzureOpenAIError::Provider` with the typed kind and the message.

- A `system_prompt` set by a user middleware in `on_chat_request` is no
  longer discarded. The internal system-prompt middleware runs after
  user middlewares and used to overwrite `req.system_prompt` with the
  builder prompt. It now composes: the builder prompt goes first (a
  stable prefix that keeps prompt-cache hits) and the user's prompt
  after it. `Plain + Plain` is joined with a blank line; a
  `SystemPrompt::Blocks` overlay produces `Blocks`, with the builder
  prompt as a leading block and the user's blocks (and their
  `cache_control` breakpoints) kept as they are. When the builder prompt
  renders empty, the user's prompt reaches the model untouched.

- `RunOptions::max_tokens` and `SubAgentConfig::max_tokens` are no
  longer ignored when the conversation was built with
  `ConversationBuilder::max_tokens`: the builder default used to
  overwrite `req.max_tokens` on every request. The cap is now resolved
  before the run with the precedence `RunOptions` > builder > engine
  default; a user middleware rewriting `req.max_tokens` in
  `on_chat_request` still wins. `RunConfig::max_tokens` carries the
  resolved value, so `JsonTracer`'s `run_started` reports the cap
  actually sent.

- The `StreamChunk::HistoryCompacted` that `Conversation` emits for the
  compaction before a run now also passes through
  `ChatMiddleware::on_chunk_mut`, like every other engine chunk.

### Migration

Upgrade checklist, in the order of the snippets below. Most code only
hits the first group.

1. Match run errors through `RunError` (`.kind()` / `.into_kind()`).
2. Middlewares: rewrite the run-level hooks to take context structs and
   the tool hooks to take `&ToolCallInfo`.
3. Approval callbacks take one `ApprovalRequest`.
4. Match `FinishReason::Aborted(AbortReason::…)` instead of a string;
   `max_iterations` is now one of those aborts, not an `Err`.
5. Set `max_iterations` explicitly if you relied on the old default of
   10.
6. Custom models: `impl ProviderError` for the error type; match
   `EngineError::ContextOverflow` for overflows.
7. Activate deferred tools before the model calls them; do not activate
   tools filtered by `capabilities`.
8. Widen stored `Usage` counters to `u64`.
9. Mechanical: `..` in engine-chunk patterns, `call_id` instead of `id`,
   root import paths, `RunId::from`, `ToolContext::detached`, and the
   renames.
10. Adapters: `AnthropicChatModel`, `ServerError`, `from_env` errors,
    Azure `Provider { kind, .. }`, `..` in `Api` / `Provider` patterns.

A failed run returns `RunError`. `?` into `EngineError` still compiles;
direct matches go through `.kind()` or `.into_kind()`:

```rust
// Before (1.0.0-rc.3)
match chat.run("go").await {
    Err(EngineError::Model(e)) => report(e),
    Err(e) => return Err(e),
    Ok(outcome) => use_it(outcome),
}

// After
match chat.run("go").await {
    Err(err) => match err.into_kind() {
        EngineError::Model(e) => report(e),
        e => return Err(e),
    },
    Ok(outcome) => use_it(outcome),
}

// New: keep the steps that completed before the failure
if let Err(err) = chat.run("go").await {
    chat.extend_messages(err.partial_messages().iter().cloned());
}
```

Run-level hooks take a context struct; read the old arguments from its
fields:

```rust
use ailoop::{RunErrorInfo, RunFinishedInfo, RunStartInfo, StepInfo, TurnEndInfo};

// Before (1.0.0-rc.3)
async fn on_run_started(&self, run_id: &RunId, messages: &[Message], config: &RunConfig) -> HookAction {
    self.start(run_id, config.max_iterations);
    HookAction::Continue
}
async fn on_chat_request(&self, run_id: &RunId, step_id: &StepId, req: &mut ChatRequest) { /* .. */ }
async fn on_run_finished(&self, run_id: &RunId, reason: &FinishReason, usage: &Usage, new_messages: &[Message]) {
    self.finish(run_id, usage);
}
async fn on_run_error(&self, run_id: &RunId, err: &(dyn Error + Send + Sync)) {
    self.fail(run_id, err);
}

// After
async fn on_run_started(&self, run: &RunStartInfo<'_>) -> HookAction {
    self.start(run.run_id, run.config.max_iterations);
    HookAction::Continue
}
async fn on_chat_request(&self, step: &StepInfo, req: &mut ChatRequest) {
    // step.run_id, step.step_id
}
async fn on_run_finished(&self, run: &RunFinishedInfo<'_>) {
    self.finish(run.run_id, run.usage);
}
async fn on_run_error(&self, run: &RunErrorInfo<'_>) {
    self.fail(run.run_id, run.error); // also run.usage, run.partial_messages
}
// New hook
async fn on_turn_end(&self, turn: &TurnEndInfo<'_>) -> ContinueDecision {
    // turn.run_id, turn.step_id, turn.reason, turn.new_messages
    ContinueDecision::Stop
}
```

To unit-test a middleware, build the context with its constructor,
e.g. `RunFinishedInfo::new(&run_id, &FinishReason::EndTurn, &usage, &[])`.

Tool hooks take a `&ToolCallInfo`; read the run, step, call id and tool
name from its fields:

```rust
use ailoop::ToolCallInfo;

// Before (1.0.0-rc.3)
async fn on_before_tool_call(
    &self,
    run_id: &RunId,
    step_id: &StepId,
    name: &str,
    args: &Value,
) -> ToolDecision {
    if name == "rm" { self.seen(run_id); }
    ToolDecision::Continue
}
async fn on_after_tool_call(
    &self,
    run_id: &RunId,
    step_id: &StepId,
    name: &str,
    args: &Value,
    result: &ToolResultContent,
) {}

// After
async fn on_before_tool_call(&self, call: &ToolCallInfo, args: &Value) -> ToolDecision {
    if call.name == "rm" { self.seen(&call.run_id); }
    ToolDecision::Continue
}
async fn on_after_tool_call(
    &self,
    call: &ToolCallInfo,
    args: &Value,
    result: &ToolResultContent,
) {}
```

`on_before_tool_call_mut` and `on_after_tool_call_mut` change the same
way. Per-call state that paired `before` and `after` by position should
be keyed by `(call.run_id.clone(), call.call_id.clone())` instead. To
call a hook directly in a test, build the argument with
`ToolCallInfo::new(run_id, step_id, "toolu_1", "rm")`.

Approval callbacks take one `ApprovalRequest`; read the name and
arguments from its fields (the builder method also drops `with_`):

```rust
// Before (1.0.0-rc.3)
.with_approval(|name, args| async move {
    ask_human(&name, &args).await
})

// After
.approval(|req| async move {
    ask_human(&req.name, &req.args).await
})
```

The same applies to `approval_for_tags`, `approval_for_all`,
`ApprovalMiddleware::approve_all` and `ApprovalMiddleware::approve_named`.

`FinishReason::Aborted` carries `AbortReason`: match the variant, or
call `.to_string()` where the old `String` was used.

```rust
// Before (1.0.0-rc.3)
match outcome.finish_reason {
    FinishReason::Aborted(msg) if msg.starts_with("timeout") => retry_later(),
    FinishReason::Aborted(msg) => log::warn!("aborted: {msg}"),
    _ => {}
}

// After
use ailoop::AbortReason;
match outcome.finish_reason {
    FinishReason::Aborted(AbortReason::Timeout(_)) => retry_later(),
    FinishReason::Aborted(reason) => log::warn!("aborted: {reason}"),
    _ => {}
}
```

`max_iterations` no longer produces an `Err`; check the outcome instead.
Because the partial turns are now persisted, drop any code that
re-appended them by hand.

```rust
// Before (1.0.0-rc.3)
match chat.run(input).await {
    Err(EngineError::MaxIterationsExceeded(n)) => hit_cap(n),
    Err(e) => return Err(e.into()),
    Ok(outcome) => use_answer(outcome),
}

// After
let outcome = chat.run(input).await?;
match outcome.finish_reason {
    FinishReason::Aborted(AbortReason::MaxIterations(n)) => hit_cap(n),
    _ => use_answer(outcome),
}
```

To keep the old cap of 10 iterations, set it explicitly:

```rust
// Every run of a conversation (also a sub-agent's child)
let chat = Conversation::builder(model).max_iterations(10).build()?;

// Per run
chat.run_with_options(input, RunOptions::new().max_iterations(10)).await?;

// Engine entry point
let config = RunConfig { max_iterations: 10, ..Default::default() };

// Sub-agent children
SubAgentTool::with_config(name, description, child, SubAgentConfig::new().max_iterations(10));
```

Custom `CompletionModel` error types used with `Conversation` must
implement `ProviderError`. An empty impl keeps the old behavior (no
overflow is ever reported); override `is_context_overflow` to opt in to
recovery. Generic code over `Conversation<M>` gains the bound, and
drops `Send + Sync`, which `CompletionModel` now implies:

```rust
// Before (1.0.0-rc.3)
async fn ask<M: CompletionModel + Send + Sync>(chat: &mut Conversation<M>) { /* ... */ }

// After
impl ailoop::ProviderError for MyError {} // or override is_context_overflow

async fn ask<M>(chat: &mut Conversation<M>)
where
    M: CompletionModel,
    M::Error: ailoop::ProviderError,
{ /* ... */ }
```

Overflow errors surface as a dedicated variant after recovery. To keep
the old behavior (no compaction, no retry), build the conversation with
`.recover_from_context_overflow(false)`:

```rust
// Before (1.0.0-rc.3): an overflow was an opaque model error
match chat.run(input).await {
    Err(EngineError::Model(e)) if looks_like_overflow(&e) => start_new_session(),
    other => handle(other),
}

// After
match chat.run(input).await {
    Err(err) if matches!(err.kind(), EngineError::ContextOverflow(_)) => start_new_session(),
    other => handle(other),
}
```

A model can no longer call a deferred tool it has not activated. If you
relied on that, activate the tool before the model calls it (from a
meta-tool with `ctx.tools().activate(name)`), or start with it active:

```rust
// Before (1.0.0-rc.3): "fetch" was callable by name while hidden
Conversation::builder(model)
    .tool(SearchTools)
    .tool(Fetch)
    .initial_active_tools(["search_tools"])

// After: list it if the model must be able to call it from the start
Conversation::builder(model)
    .tool(SearchTools)
    .tool(Fetch)
    .initial_active_tools(["search_tools", "fetch"])
```

Tools filtered out by `capabilities` cannot be activated any more. To
expose them on demand, register them without a capability filter, defer
them with `initial_active_tools`, and add `approval` if they need a
gate.

Code that stores `Usage` counters in `u32` converts them, or widens its
own type. `OnlineCalibratedTokenizer::observe` takes a `u64`:

```rust
// Before (1.0.0-rc.3)
let input: u32 = usage.input_tokens;
tokenizer.observe(chars, billed_u32);

// After
let input: u64 = usage.input_tokens;
// or, where a u32 is required:
let input = u32::try_from(usage.input_tokens).unwrap_or(u32::MAX);
tokenizer.observe(chars, u64::from(billed_u32));
```

Engine-emitted chunks need `..` in patterns and a constructor outside
`ailoop-core`:

```rust
// Before (1.0.0-rc.3)
if let StreamChunk::StepStarted { run_id, step_id, iteration } = &chunk { /* .. */ }
let chunk = StreamChunk::RunFinished { run_id, reason, usage, new_messages };

// After
if let StreamChunk::StepStarted { run_id, step_id, iteration, .. } = &chunk { /* .. */ }
let chunk = StreamChunk::run_finished(run_id, reason, usage, new_messages);
```

Rename `id` to `call_id` when matching or building tool call blocks and
chunks:

```rust
// Before (1.0.0-rc.3)
if let StreamChunk::ToolCallFinished { id, name, args } = chunk { /* .. */ }
AssistantBlock::ToolCall { id, name, args, .. } => { /* .. */ }

// After
if let StreamChunk::ToolCallFinished { call_id, name, args } = chunk { /* .. */ }
AssistantBlock::ToolCall { call_id, name, args, .. } => { /* .. */ }
```

Import from the crate root (or from `ailoop`) instead of a module path:

```rust
// Before (1.0.0-rc.3)
use ailoop_core::stream::StreamChunk;
use ailoop_tools::errors::ToolRegistryError;

// After
use ailoop::{StreamChunk, ToolRegistryError};
```

Replace the tuple constructor and `.0` access on `RunId` / `StepId`:

```rust
// Before (1.0.0-rc.3)
let run_id = RunId(trace_uuid);
let uuid = run_id.0;

// After
let run_id = RunId::from(trace_uuid);
let uuid = *run_id.as_uuid();
```

Build a `ToolContext` outside the engine with `detached()`:

```rust
// Before (1.0.0-rc.3)
let ctx = ToolContext::new(run_id, step_id, activation);

// After
let ctx = ToolContext::detached();
```

Drop `with_` from the `ConversationBuilder` setters:

```rust
// Before (1.0.0-rc.3)
Conversation::builder(model)
    .with_history(History::builder(100_000))
    .with_capabilities(&[ToolTag::ReadOnly])
    .with_approval_for_tags(&[ToolTag::Destructive], gate)

// After
Conversation::builder(model)
    .history(History::builder(100_000))
    .capabilities(&[ToolTag::ReadOnly])
    .approval_for_tags(&[ToolTag::Destructive], gate)
```

Rename the `Conversation` history accessors:

```rust
// Before (1.0.0-rc.3)
let msgs = chat.history_messages();
chat.history_push(Message::user("seed"));

// After
let msgs = chat.messages();
chat.push_message(Message::user("seed"));
```

Rename the `ToolRegistry` activation methods and
`ApprovalMiddleware::for_named`:

```rust
// Before (1.0.0-rc.3)
registry.activate_tool("search")?;
registry.deactivate_tool("search")?;
ApprovalMiddleware::for_named(["delete_file"], gate)

// After
registry.activate("search")?;
registry.deactivate("search")?;
ApprovalMiddleware::approve_named(["delete_file"], gate)
```

Build named prompt sections with `named`, and rename `CompactionReport`:

```rust
// Before (1.0.0-rc.3)
PromptSection::with_name("Tone", "Be concise.")
let report: Option<CompactionReport> = history.compact_if_needed().await?;

// After
PromptSection::named("Tone", "Be concise.")
let stats: Option<CompactionStats> = history.compact_if_needed().await?;
```

Invert the value when moving to `parallel_tool_use`, and drop the
trailing underscore from `ToolChoice::None_`:

```rust
// Before (1.0.0-rc.3)
builder.disable_parallel_tool_use(true);
req.disable_parallel_tool_use = Some(true);
builder.tool_choice(ToolChoice::None_)

// After
builder.parallel_tool_use(false);
req.parallel_tool_use = Some(false);
builder.tool_choice(ToolChoice::None)
```

Manual `ToolDyn` impls return a borrowed name:

```rust
// Before (1.0.0-rc.3)
fn name(&self) -> String {
    self.name.clone()
}

// After
fn name(&self) -> &str {
    &self.name
}
```

Anthropic adapter: rename the model type and the server-error kind, and
match the typed error from `from_env`:

```rust
// Before (1.0.0-rc.3)
let model: AnthropicModel = client.model("claude-sonnet-4-6");
AnthropicApiErrorKind::Api => { /* ... */ }
match AnthropicClient::from_env() {
    Err(std::env::VarError::NotPresent) => { /* ... */ }
    // ...
}

// After
let model: AnthropicChatModel = client.model("claude-sonnet-4-6");
AnthropicApiErrorKind::ServerError => { /* ... */ }
match AnthropicClient::from_env() {
    Err(AnthropicError::Config(msg)) => { /* ... */ }
    // ...
}
```

Azure OpenAI adapter: match the typed kind on mid-stream errors. In both
adapters, add `..` when destructuring `Api` / `Provider`:

```rust
// Before (1.0.0-rc.3)
AzureOpenAIError::Provider { error_type, message } => { /* ... */ }
AnthropicError::Api { status, kind, message, retry_after } => { /* ... */ }

// After
AzureOpenAIError::Provider { kind, message, .. } => { /* ... */ }
AnthropicError::Api { status, kind, message, retry_after, .. } => { /* ... */ }
```

## [1.0.0-rc.3] — 2026-05-11

### Added

- `Conversation::builder().with_history(HistoryBuilder)`: configure
  the internal `History` (token budget, tokenizer, compaction
  strategy, `preserve_n_last`) at build time. Composes with
  `from_snapshot` in any call order — seeded messages and pin mask are
  preserved.
- `DEFAULT_HISTORY_MAX_TOKENS = 100_000`: public constant used when
  `with_history` is not called. Sized for a 200K-context Claude with a
  real tokenizer; ≈ 400 KB of transcript under the `CharTokenizer`
  fallback. Previously the budget was hardcoded to `460` (a test-only
  value) with no way to override it.

### Changed (BREAKING)

- Crate `ailoop-context` renamed to `ailoop-history`. The previous
  name is yanked on crates.io and republished as a `#[deprecated]`
  re-export shim.
- Type `ContextManager` renamed to `History`; `ContextManagerBuilder`
  renamed to `HistoryBuilder`. The crate already used "history" as
  the vocabulary for persistence (`HistoryStore`, `HistoryStore`
  implementations, `ConversationSnapshot`) — the rename aligns the
  in-memory container with that.
- `ConversationBuilder::from_snapshot` no longer eagerly builds the
  internal `History`: it stores the seeded messages until `build()`
  runs, so it composes with `with_history`. Public surface unchanged;
  callers should not observe the difference.

### Migration

```toml
# before
ailoop-context = "1.0.0-rc.2"

# after
ailoop-history = "1.0.0-rc.3"
```

```rust
// before
use ailoop_context::{ContextManager, ContextManagerBuilder};

// after
use ailoop_history::{History, HistoryBuilder};
```

To raise the history budget (recommended for any conversation that
will live beyond a handful of turns under a real tokenizer):

```rust
use ailoop::{Conversation, History};

let chat = Conversation::builder(model)
    .with_history(History::builder(150_000))
    .build()?;
```

The deprecated `ailoop-context` crate keeps re-exporting everything
from `ailoop-history`, so existing code compiles with a
`#[deprecated]` warning until you migrate.

## [1.0.0-rc.2] — 2026-05-10

### Added

- `ToolContext` and `ToolActivation` (`ailoop-tools`): per-dispatch
  context handed to every tool handler, exposing the run/step ids and
  a handle into the per-run active tool set. Tools that need to flip
  other tools on or off mid-run (deferred-tools / `search_tools`-style
  meta-tools) can call `ctx.tools().activate(name)` /
  `ctx.tools().list_inactive()` instead of threading
  `Arc<Mutex<HashSet<String>>>` through middleware.
- `ConversationBuilder::initial_active_tools(...)`: restrict the
  initial active set to a named subset. Other registered tools stay
  in the catalog and can be activated at runtime via the new
  `ToolContext` handle. Composes with `with_capabilities` (capability
  filter applies first).
- `ToolRegistry::tool_call_with_ctx`, `ToolRegistry::catalog_arc`,
  `ToolRegistry::snapshot_active`: lower-level building blocks the
  engine uses to thread `ToolContext` through dispatch.
- `examples/deferred-tools`: end-to-end demonstration of the
  `search_tools` pattern.

### Changed (BREAKING)

- `Tool::call` and `ToolDyn::call` now take an extra `&ToolContext`
  parameter. The `#[ailoop_tool]` macro absorbs this transparently
  for handlers that don't need it; functions that do need it can opt
  in by adding a trailing `ctx: &ToolContext` parameter to the
  function signature, and the macro routes the engine-supplied
  context through.
- Manual `impl ToolDyn for ...` (MCP-style adapters, plugin loaders)
  must add the new `ctx: &ToolContext` parameter to `call`. Handlers
  that don't use it can ignore the argument (`_ctx`).
- `ToolRegistry::tool_call(name, args)` keeps the same signature for
  standalone callers; internally it now constructs a detached
  `ToolContext`. Engine-level dispatch goes through the new
  `tool_call_with_ctx`.

### Migration

```rust
// Before
impl ToolDyn for MyTool {
    async fn call(&self, args: Value) -> ToolResultContent { ... }
}

// After
use ailoop::ToolContext;
impl ToolDyn for MyTool {
    async fn call(&self, args: Value, _ctx: &ToolContext) -> ToolResultContent { ... }
}
```

For the deferred-tools pattern, register every tool but expose only a
meta-tool initially:

```rust
let mut chat = Conversation::builder(model)
    .tool(SearchTools)
    .tool(Add).tool(Multiply).tool(Haversine)
    .initial_active_tools(["search_tools"])
    .build()?;
```

The `search_tools` handler reaches the active set through `ctx`:

```rust
#[ailoop_tool(description = "Activate tools matching a query")]
async fn search_tools(query: String, ctx: &ToolContext) -> String {
    for def in ctx.tools().list_inactive() {
        if def.name.contains(&query) {
            ctx.tools().activate(&def.name).ok();
        }
    }
    "done".into()
}
```

## [1.0.0-rc.1] — 2026-05-10

First release candidate. ailoop iterated under `0.1.x` without
stability guarantees; this is the first version published to
crates.io with a frozen public surface. The freeze landed after a
workspace-wide API audit (closed 2026-05-10).

### What ships

- **Streaming chat** with a unified `StreamChunk` event model
  covering tokens, tool calls, reasoning, history compaction, and
  per-turn / per-run lifecycle events.
- **Provider-agnostic** abstraction over `CompletionClient` +
  `CompletionModel`. Two adapters ship in-tree:
  - `ailoop-anthropic` — Messages API with explicit prompt caching
    (TTL-broken-down `cache_creation` counters, per-turn
    `service_tier`), configurable `anthropic-version` and
    `anthropic-beta` headers, tool use, sampling controls.
  - `ailoop-azure-openai` — v1 Chat Completions with API-key,
    Bearer, and bring-your-own `TokenProvider` (Entra), tool use
    with `parallel_tool_calls`, streaming usage with
    `cached_tokens`.
- **MCP MVP** (`ailoop-mcp`) — stdio transport, `tools/*` surface,
  wraps the official `rmcp` SDK. Tools discovered from any MCP
  server register through `ConversationBuilder::tool_dyn` like
  native ailoop tools.
- **Tool registry** with a type-safe `Tool` trait, the
  `#[ailoop_tool]` proc macro (including capability `tags(...)`),
  capability-based tool filtering with default-deny for untagged
  tools, and `ApprovalMiddleware` for human-in-the-loop gating.
- **Conversation history** with pin-aware compaction that
  preserves tool-call / tool-result pairing. Persistence via
  `Conversation::snapshot()` ↔ `ConversationBuilder::from_snapshot`,
  with an async `HistoryStore` trait (`InMemoryHistoryStore`,
  `JsonFileHistoryStore`).
- **Middleware** surface (`ChatMiddleware`) with `Started` /
  `Finished` lifecycle hooks, request transformation, tool gating,
  and a `Sanitize` middleware for closure-driven text rewriting at
  the model boundary.
- **`Conversation::run`** non-streaming helper for one-shot CLI
  and notebook flows (aborts surface as `FinishReason::Aborted(_)`
  on the outcome, never as `Err`).
- **Multimodal input**: image and document blocks on `UserBlock`,
  with Anthropic and Azure OpenAI Chat Completions mapping (Azure
  fails typed on tool-result images, which it cannot represent).

### Public-surface posture

- `#[non_exhaustive]` on ~24 public types so future variant /
  field additions remain non-breaking.
- Every type that appears in a public signature is nameable via
  `use ailoop::*`. Most application code only needs the
  `ailoop` façade (plus a provider adapter) as a direct
  dependency.
- `ScriptedModel` is opt-in via the `testing` feature on
  `ailoop-core`; production builds do not pull in test
  scaffolding.
- `#![deny(missing_docs)]` workspace-wide; `cargo doc --workspace
  --no-deps` is clean with and without `--features tracing`.

### Known gaps

- The Azure OpenAI adapter implements Chat Completions only; the
  Responses API is tracked for a later release.
- `ailoop-mcp` ships stdio + `tools/*`. SSE / HTTP transports,
  resources, prompts, and sampling are tracked for follow-up.
- Other providers (OpenAI public, Bedrock, Vertex, local engines)
  are not implemented.

[Unreleased]: https://github.com/KonorOko/ailoop/compare/v1.0.0-rc.8...HEAD
[1.0.0-rc.8]: https://github.com/KonorOko/ailoop/releases/tag/v1.0.0-rc.8
[1.0.0-rc.7]: https://github.com/KonorOko/ailoop/releases/tag/v1.0.0-rc.7
[1.0.0-rc.6]: https://github.com/KonorOko/ailoop/releases/tag/v1.0.0-rc.6
[1.0.0-rc.5]: https://github.com/KonorOko/ailoop/releases/tag/v1.0.0-rc.5
[1.0.0-rc.4]: https://github.com/KonorOko/ailoop/releases/tag/v1.0.0-rc.4
[1.0.0-rc.3]: https://github.com/KonorOko/ailoop/releases/tag/v1.0.0-rc.3
[1.0.0-rc.2]: https://github.com/KonorOko/ailoop/releases/tag/v1.0.0-rc.2
[1.0.0-rc.1]: https://github.com/KonorOko/ailoop/releases/tag/v1.0.0-rc.1
