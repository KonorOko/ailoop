# ailoop-tools

Tool registry and trait surface for
[`ailoop`](https://crates.io/crates/ailoop).

Defines:

- `Tool` trait — type-safe input/output backed by `serde`. Implement
  it directly or use `#[ailoop_tool]` from `ailoop-derive` for the
  ergonomic path.
- `ToolRegistry` — collects `Tool` impls, dispatches the
  model-requested invocations, returns typed errors.
- `ToolTag` — capability declarations used by
  `ConversationBuilder::capabilities` and the `ApprovalMiddleware`.
- `ToolJsonType` — derive-friendly JSON Schema fragment generator
  for tool parameter types.

Most application code reaches the tool surface through the `ailoop`
façade re-exports rather than depending on this crate directly.

## Cancel policy

`CancelPolicy` says what the engine does with a running call when that
call is cancelled. A tool reports it through `ToolDyn::cancel_policy`;
a typed `Tool` sets `const CANCEL_POLICY`, and `#[ailoop_tool]` sets it
with the `cancel_await` flag, next to `concurrency_safe` and
`backgroundable`:

```rust
use ailoop::{ToolContext, ailoop_tool};

#[ailoop_tool(description = "apply a database migration", cancel_await)]
async fn migrate(target: String, ctx: &ToolContext) -> String {
    // Stop between steps once `ctx.cancellation()` fires, and report
    // how far the migration got.
    run_migration(&target, ctx.cancellation()).await
}
```

- `Race` (the default): the engine drops the call without waiting for
  it, and the model reads an engine error saying the call was stopped
  while it ran and may have partly completed.
- `Await`: the engine fires the call's token (`ctx.cancellation()`),
  waits for the tool to return, and records what it returned as the
  call's result, so the model reads what the tool actually did.

`TimeoutTool` forwards the policy of the tool it wraps, so wrapping an
`Await` tool in a timeout does not quietly turn it into a `Race` one.

The engine waits for an `Await` call when it is cut by
`RunControl::cancel_tool`, by `RunControl::cancel_background_tool`
(after the call was moved to the background), or by cancelling the
whole run through `RunConfig::cancellation`. A result recorded after
`cancel_tool`, `cancel_background_tool` or the run's cancellation is
marked `cancelled = true` (on `StreamChunk::ToolResult` or
`BackgroundToolResult`). When the run
is cancelled, the engine waits for the `Await` calls that were running
and records their results before the run ends as aborted; it drops the
`Race` calls of the same step and does not start the calls still
waiting for their turn. The run timeout (`RunConfig::timeout`) never
waits: it drops an `Await` call like a `Race` one.

A dropped run stream cannot wait for anything: dropping it drops every
call still running, whatever its policy. A tool whose work must never
be left half done has to spawn its own task for that work.

See the [workspace README](https://github.com/KonorOko/ailoop) for
the big picture.

## License

Licensed under either of Apache-2.0 or MIT, at your option.
