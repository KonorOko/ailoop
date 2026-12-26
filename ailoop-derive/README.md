# ailoop-derive

Procedural macros for [`ailoop`](https://crates.io/crates/ailoop):

- `#[ailoop_tool]` — annotate an `async fn` to register it as an
  agent tool. Generates parameter parsing, JSON Schema, and the
  `Tool` impl.
- `#[derive(ToolJsonType)]` — derive a JSON Schema fragment for a
  struct used as a tool parameter type.

These macros are re-exported from the `ailoop` façade, so most
application code does not need a direct dependency on
`ailoop-derive`.

## `#[ailoop_tool]` arguments

- `description = "..."`: what the model reads about the tool.
- `name = "..."`: the tool's name, when it is not the function's.
- `params(arg = "...")`: a description for each parameter.
- `required(arg, ...)`: the parameters the model must send. By default,
  every one that is not an `Option`.
- `tags(...)`: the tool's `ToolTag`s.
- `concurrency_safe`, `backgroundable`, `cancel_await`: flags that set
  the matching constants of the `Tool` trait.
- `stopped_result = path`: a function that says what the model reads
  when the engine cuts off a call to the tool or does not run it. `path`
  names a `fn(&EngineStop) -> Option<ToolResultContent>`; the macro
  implements `Tool::stopped_result` with it. `None` falls back to the
  conversation's text or, without one, to the engine's.

```rust
use ailoop::{EngineStop, ToolResultContent, ailoop_tool};

fn deploy_stopped(why: &EngineStop) -> Option<ToolResultContent> {
    match why {
        EngineStop::CancelledWhileRunning => Some(ToolResultContent::text(
            "The deploy was cancelled halfway. Check its status before retrying.",
        )),
        _ => None,
    }
}

#[ailoop_tool(description = "Deploy a service", stopped_result = deploy_stopped)]
async fn deploy(service: String) -> String {
    format!("{service} deployed")
}
```

See the `ailoop-tools` README for when the engine asks for that text.

`#[ailoop_tool]` has no argument for what the model reads when the
arguments don't parse or the function returns `Err`: to change those
texts, implement `Tool` by hand (see "Error texts" in the
`ailoop-tools` README).

## Numbers in the schema

| Rust type | JSON Schema |
| --- | --- |
| `i8` to `i128`, `isize` | `{"type": "integer"}` |
| `u8` to `u128`, `usize` | `{"type": "integer", "minimum": 0}` |
| `f32`, `f64` | `{"type": "number"}` |

The same holds inside `Option`, `Vec`, maps, tuples and `Box`. The
schema does not state the upper bound of a type, or the lower bound of a
signed one: a value that does not fit fails when the arguments are
parsed.

See the [workspace README](https://github.com/KonorOko/ailoop) for
the big picture.

## License

Licensed under either of Apache-2.0 or MIT, at your option.
