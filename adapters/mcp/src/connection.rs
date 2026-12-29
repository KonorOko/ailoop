use std::sync::Arc;

use ailoop_core::{ToolDefinition, ToolTag};
use ailoop_tools::ToolDyn;
use rmcp::service::{RoleClient, RunningService, ServiceExt};
use tokio::process::Command;

use crate::errors::McpError;
use crate::launch;
use crate::naming;
use crate::progress::ProgressRouter;
use crate::tool::McpTool;

/// Live connection to an MCP server over stdio.
///
/// Wraps the `rmcp` peer behind an [`Arc`] so the connection survives
/// for as long as any tool wrapper derived from it is alive. Dropping
/// the last reference closes the underlying child process.
pub struct McpConnection {
    server_label: String,
    inner: Arc<RunningService<RoleClient, ProgressRouter>>,
    progress: ProgressRouter,
    backgroundable: bool,
}

impl McpConnection {
    /// Start configuring a new connection. The `server_label` is the
    /// human-friendly identifier used as the namespace prefix when
    /// discovered tools are exposed to the engine
    /// (`mcp__<server_label>__<tool_name>`); pick something short and
    /// unique within the conversation (e.g. `"time"`, `"fetch"`).
    pub fn builder(server_label: impl Into<String>) -> McpConnectionBuilder {
        McpConnectionBuilder {
            server_label: server_label.into(),
            command: None,
            args: Vec::new(),
            envs: Vec::new(),
            backgroundable: false,
        }
    }

    /// Label supplied at connection time. The naming convention for
    /// discovered tools is `mcp__<server_label>__<tool_name>`.
    pub fn server_label(&self) -> &str {
        &self.server_label
    }

    /// Server-reported metadata returned during the `initialize`
    /// handshake (server name, version, declared capabilities).
    /// Returns `None` if the peer never completed initialization or did
    /// not identify itself.
    pub fn server_name(&self) -> Option<String> {
        self.inner
            .peer_info()
            .and_then(|info| info.server_info.as_ref().map(|server| server.name.clone()))
    }

    /// Discover the server's tools and wrap each one as
    /// `Arc<dyn ToolDyn>`. Each wrapper holds an `Arc` clone of the
    /// underlying rmcp client, so the connection survives as long as
    /// any returned tool is alive.
    ///
    /// Tools are exposed to the engine as
    /// `mcp__<server_label>__<tool_name>` (Claude-Desktop convention).
    /// Characters outside `[A-Za-z0-9_-]` are replaced with `_`; if the
    /// composed name still exceeds 64 chars it is truncated and a short
    /// deterministic hash suffix is appended so distinct long names do
    /// not collide.
    ///
    /// Every tool is tagged with `[Network, Custom("mcp")]`. Use the
    /// `Custom("mcp")` tag with `approval_for_tags` if you want
    /// to gate every MCP call through a single approval callback.
    ///
    /// Every tool reports
    /// [`ToolDyn::backgroundable`](ailoop_tools::ToolDyn::backgroundable)
    /// as set with [`McpConnectionBuilder::backgroundable`].
    pub async fn list_tools(&self) -> Result<Vec<Arc<dyn ToolDyn>>, McpError> {
        let tools = self
            .inner
            .list_all_tools()
            .await
            .map_err(|e| McpError::Service(e.to_string()))?;

        let default_tags = vec![ToolTag::Network, ToolTag::Custom("mcp".into())];

        let wrappers = tools
            .into_iter()
            .map(|t| {
                let name_at_server = t.name.to_string();
                let name_for_engine = naming::compose(&self.server_label, &name_at_server);
                let definition = ToolDefinition::new(
                    &name_for_engine,
                    &t.description.map(|d| d.to_string()).unwrap_or_default(),
                    serde_json::Value::Object((*t.input_schema).clone()),
                    default_tags.clone(),
                );
                Arc::new(McpTool {
                    client: self.inner.clone(),
                    progress: self.progress.clone(),
                    name_for_engine,
                    name_at_server,
                    definition,
                    backgroundable: self.backgroundable,
                }) as Arc<dyn ToolDyn>
            })
            .collect();

        Ok(wrappers)
    }
}

/// Fluent builder for [`McpConnection`]. Most options go into the
/// [`tokio::process::Command`] that launches the MCP server;
/// [`Self::backgroundable`] applies to the tools the connection
/// discovers.
pub struct McpConnectionBuilder {
    server_label: String,
    command: Option<String>,
    args: Vec<String>,
    envs: Vec<(String, String)>,
    backgroundable: bool,
}

impl McpConnectionBuilder {
    /// Executable to launch (e.g. `"uvx"`, `"npx"`, `"python"`).
    pub fn command(mut self, cmd: impl Into<String>) -> Self {
        self.command = Some(cmd.into());
        self
    }

    /// Arguments passed verbatim to the executable. Successive calls
    /// replace the list.
    pub fn args<I, S>(mut self, args: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.args = args.into_iter().map(Into::into).collect();
        self
    }

    /// Add a single environment variable on top of the parent's
    /// environment. Calls accumulate.
    pub fn env(mut self, key: impl Into<String>, val: impl Into<String>) -> Self {
        self.envs.push((key.into(), val.into()));
        self
    }

    /// Whether calls to this server's tools may be moved to the
    /// background (`RunControl::background_tool`); see
    /// [`ToolDyn::backgroundable`](ailoop_tools::ToolDyn::backgroundable).
    /// Applies to every tool [`McpConnection::list_tools`] returns.
    /// Defaults to `false`: turn it on only for a server whose calls
    /// can finish on their own after the run moves on (MCP has no
    /// per-tool hint for this).
    pub fn backgroundable(mut self, backgroundable: bool) -> Self {
        self.backgroundable = backgroundable;
        self
    }

    /// Spawn the MCP server child process and complete the
    /// `initialize` handshake. Returns a connected [`McpConnection`]
    /// ready for tool discovery.
    pub async fn connect(mut self) -> Result<McpConnection, McpError> {
        let exe = self
            .command
            .take()
            .ok_or_else(|| McpError::TransportCreation("missing command".into()))?;

        let mut command = Command::new(&exe);
        for arg in &self.args {
            command.arg(arg);
        }
        for (k, v) in &self.envs {
            command.env(k, v);
        }

        let transport =
            launch::spawn(command).map_err(|e| McpError::TransportCreation(e.to_string()))?;

        let progress = ProgressRouter::default();
        let inner = progress
            .clone()
            .serve(transport)
            .await
            .map_err(|e| McpError::Service(e.to_string()))?;

        Ok(self.into_connection(inner, progress))
    }

    /// The connection over an initialized `inner`, with what the
    /// builder sets that is not about launching the server.
    fn into_connection(
        self,
        inner: RunningService<RoleClient, ProgressRouter>,
        progress: ProgressRouter,
    ) -> McpConnection {
        McpConnection {
            server_label: self.server_label,
            inner: Arc::new(inner),
            progress,
            backgroundable: self.backgroundable,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builder_stores_label() {
        let b = McpConnection::builder("time");
        assert_eq!(b.server_label, "time");
    }

    #[test]
    fn builder_backgroundable_defaults_to_false() {
        assert!(!McpConnection::builder("x").backgroundable);
        assert!(
            McpConnection::builder("x")
                .backgroundable(true)
                .backgroundable
        );
    }

    /// Lists one tool and serves nothing else.
    struct OneToolServer;

    impl rmcp::ServerHandler for OneToolServer {
        async fn list_tools(
            &self,
            _request: Option<rmcp::model::PaginatedRequestParams>,
            _context: rmcp::service::RequestContext<rmcp::RoleServer>,
        ) -> Result<rmcp::model::ListToolsResult, rmcp::ErrorData> {
            Ok(rmcp::model::ListToolsResult::with_all_items(vec![
                rmcp::model::Tool::new("work", "does work", Arc::new(Default::default())),
            ]))
        }

        fn get_info(&self) -> rmcp::model::ServerConfig {
            rmcp::model::ServerConfig::new(
                rmcp::model::ServerCapabilities::builder()
                    .enable_tools()
                    .build(),
            )
        }
    }

    /// A connection to an in-process [`OneToolServer`], built the way
    /// `connect` builds one.
    async fn connect_in_process(builder: McpConnectionBuilder) -> McpConnection {
        use rmcp::ServiceExt;

        let (client_io, server_io) = tokio::io::duplex(4096);
        tokio::spawn(async move {
            let running = OneToolServer
                .serve(server_io)
                .await
                .expect("server handshake");
            running.waiting().await.expect("server task");
        });
        let progress = ProgressRouter::default();
        let inner = progress
            .clone()
            .serve(client_io)
            .await
            .expect("client handshake");
        builder.into_connection(inner, progress)
    }

    #[tokio::test]
    async fn listed_tools_carry_the_connection_backgroundable_flag() {
        for backgroundable in [false, true] {
            let connection =
                connect_in_process(McpConnection::builder("test").backgroundable(backgroundable))
                    .await;
            let tools = connection.list_tools().await.expect("list tools");
            assert_eq!(tools.len(), 1);
            assert_eq!(tools[0].name(), "mcp__test__work");
            assert_eq!(tools[0].backgroundable(), backgroundable);
        }
    }

    #[tokio::test]
    async fn connect_without_command_returns_error() {
        let result = McpConnection::builder("x").connect().await;
        match result {
            Ok(_) => panic!("connect with no command should fail"),
            Err(McpError::TransportCreation(msg)) => assert!(msg.contains("missing command")),
            Err(other) => panic!("expected TransportCreation, got {other:?}"),
        }
    }
}
