use std::sync::Arc;

use ailoop_tools::ToolDyn;

/// One tool as the server listed it, returned by
/// [`McpConnection::discover_tools`](crate::McpConnection::discover_tools).
///
/// [`title`](Self::title) and [`read_only_hint`](Self::read_only_hint)
/// are what the server says about its own tool, not a guarantee: the
/// MCP specification asks clients not to make decisions based on them
/// when the server is not trusted.
#[derive(Clone)]
#[non_exhaustive]
pub struct DiscoveredTool {
    /// The wrapper to register with the engine, the same kind
    /// [`McpConnection::list_tools`](crate::McpConnection::list_tools)
    /// returns. It keeps the connection alive.
    pub tool: Arc<dyn ToolDyn>,
    /// The tool's name at the server. The engine sees a different one,
    /// `tool.name()`, namespaced and sanitized.
    pub name: String,
    /// Human-readable title: the tool's own `title` or, if it has none,
    /// the one in its annotations. `None` if the server sent neither.
    /// Passed through as received, so it may be empty.
    pub title: Option<String>,
    /// The `readOnlyHint` annotation: whether the server says the tool
    /// does not modify its environment. `None` means the server did not
    /// say, which the MCP specification has clients treat as `false`
    /// (the tool may modify it).
    pub read_only_hint: Option<bool>,
}
