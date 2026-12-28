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
with the `cancel_await` flag, next to `concurrency_safe`,
`backgroundable` and `stopped_result = path` (see
[Stop texts](#stop-texts)):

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
  it, and the model reads an error that by default says the call was
  stopped while it ran and may have partly completed.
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

## Error texts

A typed `Tool` chooses what the model reads when a call fails:

- `invalid_args`: the arguments don't deserialize into `Args`, so `call`
  does not run. By default, `Invalid args: {err}`.
- `render_error`: `call` returned `Err`. By default, the error's
  `Display`.

```rust
use ailoop::{Tool, ToolContext, ToolDefinition, ToolResultContent};

#[derive(serde::Deserialize)]
struct ReadNoteArgs {
    path: String,
}

struct ReadNote;

impl Tool for ReadNote {
    const NAME: &'static str = "read_note";

    type Args = ReadNoteArgs;
    type Output = String;
    type Error = std::io::Error;

    fn definition(&self) -> ToolDefinition {
        ToolDefinition::new(
            Self::NAME,
            "Read a note",
            serde_json::json!({
                "type": "object",
                "properties": { "path": { "type": "string" } },
                "required": ["path"],
            }),
            vec![],
        )
    }

    async fn call(&self, args: ReadNoteArgs, _ctx: &ToolContext) -> Result<String, std::io::Error> {
        std::fs::read_to_string(args.path)
    }

    fn invalid_args(&self, err: serde_json::Error) -> ToolResultContent {
        ToolResultContent::text(format!("Send `path` as a string: {err}"))
    }

    fn render_error(&self, err: &std::io::Error) -> ToolResultContent {
        match err.kind() {
            std::io::ErrorKind::NotFound => {
                ToolResultContent::text("There is no note at that path. List the notes first.")
            }
            _ => ToolResultContent::text(format!("Could not read the note: {err}")),
        }
    }
}
```

Whatever they return is recorded with `is_error: true`, and its blocks are
kept as they are. The text for an `Output` that fails to serialize
(`Failed to serialize tool output: …`) cannot be changed.

## Stop texts

When the engine cuts off a call or does not run it, it answers the call
itself. What the model reads then is the first of these that is set:

1. The tool's text: `ToolDyn::stopped_result`, the same method on a typed
   `Tool`, or `#[ailoop_tool(stopped_result = path)]`.
2. The conversation's: `ConversationBuilder::stopped_result`, or
   `RunConfig::stopped_result` when calling `run_chat` directly. It also
   receives the tool's name.
3. The engine's default text.

The first two receive an `EngineStop`, which says why the call was
stopped, and return `Option<ToolResultContent>`: `None` passes to the next
one. Whatever they return is recorded with `is_error: true`.

They are not called when the engine waits for a `CancelPolicy::Await` call
and records what it returned: that tool writes its own result. They are
called for an `Await` call the engine does not run, or drops because the
run timed out.

They may run inside a `Drop` (dropping a resumed run), so they must not
block or panic. `TimeoutTool` forwards the `stopped_result` of the tool it
wraps.

See the [workspace README](https://github.com/KonorOko/ailoop) for
the big picture.

## License

Licensed under either of Apache-2.0 or MIT, at your option.
