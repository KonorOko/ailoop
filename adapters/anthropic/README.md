# ailoop-anthropic

[Anthropic Messages API](https://docs.anthropic.com/claude/reference/messages_post)
adapter for [`ailoop`](https://crates.io/crates/ailoop).

Streams Claude responses through ailoop's unified `StreamChunk`
event model, with support for:

- Configurable `anthropic-version` and `anthropic-beta` headers
- Tool use (typed tools registered through `ailoop-tools`)
- Explicit prompt caching via per-block `cache_control` (system +
  messages + tools)
- TTL-broken-down `cache_creation` counters (5m / 1h) and per-turn
  `service_tier` on `StreamChunk::TurnFinished`
- Sampling controls (`temperature`, `top_p`, `top_k`,
  `stop_sequences`) and `tool_choice`
- `list_models()` over `GET /v1/models`, and `supports()` for whether
  a model accepts images and tools

```toml
[dependencies]
ailoop = "1.0.0-rc.8"
ailoop-anthropic = "1.0.0-rc.8"
```

```rust,no_run
use ailoop::Conversation;
use ailoop_anthropic::AnthropicClient;

# async fn run() -> Result<(), Box<dyn std::error::Error>> {
let model = AnthropicClient::from_env()?.model("claude-sonnet-4-6");
let mut chat = Conversation::builder(model).build()?;
let outcome = chat.run("Hello!").await?;
# Ok(()) }
```

List the models the key can use, and ask a model what it accepts:

```rust,no_run
use ailoop::{Capability, CompletionModel};
use ailoop_anthropic::AnthropicClient;

# async fn run() -> Result<(), Box<dyn std::error::Error>> {
let client = AnthropicClient::from_env()?;
for info in client.list_models().await? {
    println!("{} ({}), images: {:?}", info.id, info.display_name, info.images);
}

let model = client.model("claude-sonnet-4-6");
assert_eq!(model.supports(Capability::Tools), Some(true));
# Ok(()) }
```

`list_models()` reports images and token limits when the server does; it
does not say whether a model accepts tools. `supports()` does not use
that list: it reads the model id, without a request, and answers
`Some(true)` for Claude 3 and later (`opus`, `sonnet`, `haiku`, `fable`
and `mythos`) and `None` for an id it does not recognize, such as an
alias behind a proxy. If your proxy does not serve the list next to
`/messages`, set its URL with `with_models_url`.

Set `ANTHROPIC_API_KEY` in your environment (a `.env` file at the
repo root also works).

See the [workspace README](https://github.com/KonorOko/ailoop) for
the big picture.

## License

Licensed under either of Apache-2.0 or MIT, at your option.
