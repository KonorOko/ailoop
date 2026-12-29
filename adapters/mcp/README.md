# ailoop-mcp

[Model Context Protocol](https://modelcontextprotocol.io) adapter
for [`ailoop`](https://crates.io/crates/ailoop).

Wraps the official `rmcp` SDK so tools discovered from any MCP
server register through `ConversationBuilder::tool_dyn` like any
other ailoop tool.

Current MVP scope (1.0):

- **Transport:** stdio (child process)
- **Surface:** `tools/*` — `list_tools`, `discover_tools`, `call_tool`.
  `discover_tools` adds each tool's name at the server, its title and
  its `readOnlyHint`. The title and the hint are what the server says,
  not a guarantee: do not base decisions on them unless you trust the
  server
- **Error mapping:** typed `McpError` for connection and protocol
  failures, with in-band `ToolResultContent::Error` for
  model-visible tool failures

```toml
[dependencies]
ailoop = "1.0.0-rc.1"
ailoop-anthropic = "1.0.0-rc.1"
ailoop-mcp = "1.0.0-rc.1"
```

## Lifetime of the server

The server runs until the connection and every tool obtained from it
are dropped. Then its stdin is closed, it gets up to 3 seconds to exit
(on macOS and Linux, a `SIGTERM` and up to 3 more), and it is killed if
it is still running. That needs the Tokio runtime to stay alive.

If the application exits before that, or is killed:

- **Windows:** the server and every process it started end with the
  application. The server does not open a console window when the
  application has no console.
- **macOS and Linux:** the server only ends if it exits by itself when
  its stdin is closed.

The
[`McpConnection` docs](https://docs.rs/ailoop-mcp/latest/ailoop_mcp/struct.McpConnection.html)
have the details.

## More

Advanced MCP features (resources, prompts, sampling, SSE / HTTP
transports) are tracked for follow-up releases driven by real use
cases.

See the
[`mcp-time` example](https://github.com/KonorOko/ailoop/tree/main/examples/mcp-time)
for a working setup, and the
[workspace README](https://github.com/KonorOko/ailoop) for the big
picture.

## License

Licensed under either of Apache-2.0 or MIT, at your option.
