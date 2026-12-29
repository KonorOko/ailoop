use std::sync::Arc;

use ailoop_core::{ToolDefinition, ToolTag};
use ailoop_tools::ToolDyn;
use rmcp::service::{ClientCacheConfig, RoleClient, RunningService, ServiceExt};
use tokio::process::Command;

use crate::discovery::DiscoveredTool;
use crate::errors::McpError;
use crate::launch;
use crate::naming;
use crate::progress::ProgressRouter;
use crate::tool::McpTool;

/// Live connection to an MCP server over stdio.
///
/// # Lifetime of the server
///
/// The server process runs for as long as the connection or any tool
/// obtained from it is alive: every tool holds a reference to the
/// connection, so dropping the `McpConnection` alone does not stop the
/// server while a tool is still registered somewhere.
///
/// Dropping the last reference starts the shutdown and returns without
/// waiting for it. The server's stdin is closed and it gets up to 3
/// seconds to exit; on macOS and Linux it then gets a `SIGTERM` and up to
/// 3 more seconds; if it is still running, it is killed.
///
/// On macOS and Linux the signals reach only the process that was
/// launched: a server started by a launcher in between has to exit by
/// itself when its stdin ends, or be stopped by the launcher.
///
/// On Windows the shutdown covers the server and every process it
/// started, directly or through another, even if the server itself has
/// already exited: whatever is still running after the 3 seconds is
/// killed. That includes what was meant to outlive the server, such as a
/// daemon started as a detached process, or a browser or an editor it
/// opened. A server cannot exempt a process from this: starting one with
/// `CREATE_BREAKAWAY_FROM_JOB` fails with "access denied" (error 5). A
/// server that exits while the connection is still in use starts the same
/// shutdown, so the processes it left behind end then too.
///
/// # When the application exits
///
/// The shutdown runs on the Tokio runtime the connection was made on, so
/// it only completes while that runtime is alive. What happens to a server
/// that is still running when the application ends, whether it exits right
/// after dropping the connection or is killed, depends on the system:
///
/// - On Windows, the server and every process it started end with the
///   application, at once.
/// - On macOS and Linux, the server's stdin is closed and nothing else: a
///   server that does not exit when its stdin ends is left running.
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
    ///
    /// [`Self::discover_tools`] also reports what the server says about
    /// each. Its errors apply here too.
    pub async fn list_tools(&self) -> Result<Vec<Arc<dyn ToolDyn>>, McpError> {
        let discovered = self.discover_tools().await?;
        Ok(discovered.into_iter().map(|found| found.tool).collect())
    }

    /// Like [`Self::list_tools`], with what the server says about each
    /// tool: its name at the server, its title and its `readOnlyHint`.
    /// Tools come in the order the server lists them, and each
    /// [`DiscoveredTool::tool`] is named, tagged and configured as
    /// [`Self::list_tools`] describes.
    ///
    /// [`DiscoveredTool::name`] is the name at the server, not the one
    /// the engine sees (`tool.name()`). The title and
    /// [`DiscoveredTool::read_only_hint`] are the server's claims, not a
    /// guarantee: the MCP specification asks clients not to make
    /// decisions based on them when the server is not trusted. A `None`
    /// hint means the server did not say, and the specification has it
    /// treated as a tool that does modify its environment. The title is
    /// passed through as received, even when empty.
    ///
    /// # Errors
    ///
    /// [`McpError::Service`] if the `tools/list` request fails, for
    /// example because the server answered with an error or the connection
    /// closed. No partial list is returned.
    pub async fn discover_tools(&self) -> Result<Vec<DiscoveredTool>, McpError> {
        let tools = self
            .inner
            .list_all_tools()
            .await
            .map_err(|e| McpError::Service(e.to_string()))?;

        let default_tags = vec![ToolTag::Network, ToolTag::Custom("mcp".into())];

        let discovered = tools
            .into_iter()
            .map(|t| {
                let name_at_server = t.name.to_string();
                let name_for_engine = naming::compose(&self.server_label, &name_at_server);
                let annotations = t.annotations.unwrap_or_default();
                let definition = ToolDefinition::new(
                    &name_for_engine,
                    &t.description.map(|d| d.to_string()).unwrap_or_default(),
                    serde_json::Value::Object((*t.input_schema).clone()),
                    default_tags.clone(),
                );
                DiscoveredTool {
                    name: name_at_server.clone(),
                    title: t.title.or(annotations.title),
                    read_only_hint: annotations.read_only_hint,
                    tool: Arc::new(McpTool {
                        client: self.inner.clone(),
                        progress: self.progress.clone(),
                        name_for_engine,
                        name_at_server,
                        definition,
                        backgroundable: self.backgroundable,
                    }),
                }
            })
            .collect();

        Ok(discovered)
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
    /// Applies to every tool [`McpConnection::list_tools`] and
    /// [`McpConnection::discover_tools`] return.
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
    ///
    /// On Windows, the server and every process it starts end with the
    /// application, also when it is killed, or shortly after the connection
    /// closes, even if the server has already exited by itself. If the
    /// application has no console, the server starts without opening one;
    /// if it has one, the server shares it, so what the server writes to
    /// stderr shows up there. For the other systems, and for how the
    /// server is stopped, see [`McpConnection`].
    ///
    /// There is no built-in timeout: a server that never answers keeps
    /// this waiting. Dropping the future, for example with
    /// `tokio::time::timeout`, kills the server without the grace period
    /// that dropping a connection gives it. As there, on macOS and Linux
    /// that reaches only the process that was launched, and the runtime
    /// has to stay alive for it to happen.
    ///
    /// # Errors
    ///
    /// - [`McpError::TransportCreation`] if no
    ///   [`command`](Self::command) was set or the process could not be
    ///   started, for example because the executable was not found.
    /// - [`McpError::Service`] if the handshake failed, for example
    ///   because the server exited, answered with an error or chose a
    ///   protocol version this crate does not know. The server is killed,
    ///   as when the future is dropped.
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

        Ok(self.into_connection(inner, progress).await)
    }

    /// The connection over an initialized `inner`, with what the
    /// builder sets that is not about launching the server. Response
    /// caching is off, so every discovery asks the server.
    async fn into_connection(
        self,
        inner: RunningService<RoleClient, ProgressRouter>,
        progress: ProgressRouter,
    ) -> McpConnection {
        inner
            .set_response_cache_config(ClientCacheConfig::disabled())
            .await;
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

    /// Lists the tools it is given and serves nothing else.
    struct ListingServer(Vec<rmcp::model::Tool>);

    impl rmcp::ServerHandler for ListingServer {
        async fn list_tools(
            &self,
            _request: Option<rmcp::model::PaginatedRequestParams>,
            _context: rmcp::service::RequestContext<rmcp::RoleServer>,
        ) -> Result<rmcp::model::ListToolsResult, rmcp::ErrorData> {
            Ok(rmcp::model::ListToolsResult::with_all_items(self.0.clone()))
        }

        fn get_info(&self) -> rmcp::model::ServerConfig {
            tool_server_config()
        }
    }

    /// Lists the tools it is given, one per page.
    struct PagedServer(Vec<rmcp::model::Tool>);

    impl rmcp::ServerHandler for PagedServer {
        async fn list_tools(
            &self,
            request: Option<rmcp::model::PaginatedRequestParams>,
            _context: rmcp::service::RequestContext<rmcp::RoleServer>,
        ) -> Result<rmcp::model::ListToolsResult, rmcp::ErrorData> {
            let page = request
                .and_then(|r| r.cursor)
                .map_or(0, |c| c.parse().expect("a cursor this server sent"));
            let tools = self.0.get(page).cloned().into_iter().collect();
            let mut result = rmcp::model::ListToolsResult::with_all_items(tools);
            result.next_cursor = (page + 1 < self.0.len()).then(|| (page + 1).to_string());
            Ok(result)
        }

        fn get_info(&self) -> rmcp::model::ServerConfig {
            tool_server_config()
        }
    }

    /// Answers over `io` with a list of one tool that may be cached for a
    /// minute, named after how many times the list was asked for before.
    /// Speaks JSON by hand because the server of `rmcp` leaves `ttlMs` out
    /// for the protocol version this crate offers.
    async fn serve_cacheable_list(io: tokio::io::DuplexStream) {
        use serde_json::{Value, json};
        use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};

        let (reader, mut writer) = tokio::io::split(io);
        let mut lines = BufReader::new(reader).lines();
        let mut asked_before = 0;
        while let Some(line) = lines.next_line().await.expect("read a message") {
            let message: Value = serde_json::from_str(&line).expect("JSON");
            let result = match message["method"].as_str() {
                Some("initialize") => json!({
                    "protocolVersion": message["params"]["protocolVersion"],
                    "capabilities": { "tools": {} },
                    "serverInfo": { "name": "cacheable", "version": "1" },
                }),
                Some("tools/list") => {
                    let name = format!("asked_{asked_before}");
                    asked_before += 1;
                    json!({
                        "tools": [{ "name": name, "inputSchema": { "type": "object" } }],
                        "ttlMs": 60_000,
                    })
                }
                _ => continue,
            };
            let reply = json!({ "jsonrpc": "2.0", "id": message["id"], "result": result });
            writer
                .write_all(format!("{reply}\n").as_bytes())
                .await
                .expect("reply");
        }
    }

    /// A connection to [`serve_cacheable_list`] and the task that runs it.
    async fn connect_to_cacheable_list() -> (McpConnection, tokio::task::JoinHandle<()>) {
        let (client_io, server_io) = tokio::io::duplex(4096);
        let server = tokio::spawn(serve_cacheable_list(server_io));
        let connection = connect_over(McpConnection::builder("test"), client_io).await;
        (connection, server)
    }

    fn tool_server_config() -> rmcp::model::ServerConfig {
        rmcp::model::ServerConfig::new(
            rmcp::model::ServerCapabilities::builder()
                .enable_tools()
                .build(),
        )
    }

    fn server_tool(name: &'static str) -> rmcp::model::Tool {
        rmcp::model::Tool::new(name, "does work", Arc::new(Default::default()))
    }

    /// A connection to an in-process `server`, built the way `connect`
    /// builds one.
    async fn connect_in_process(
        builder: McpConnectionBuilder,
        server: impl rmcp::ServerHandler,
    ) -> McpConnection {
        use rmcp::ServiceExt;

        let (client_io, server_io) = tokio::io::duplex(4096);
        tokio::spawn(async move {
            let running = server.serve(server_io).await.expect("server handshake");
            running.waiting().await.expect("server task");
        });
        connect_over(builder, client_io).await
    }

    /// A connection to the server at the other end of `client_io`.
    async fn connect_over(
        builder: McpConnectionBuilder,
        client_io: tokio::io::DuplexStream,
    ) -> McpConnection {
        let progress = ProgressRouter::default();
        let inner = progress
            .clone()
            .serve(client_io)
            .await
            .expect("client handshake");
        builder.into_connection(inner, progress).await
    }

    #[tokio::test]
    async fn listed_tools_carry_the_connection_backgroundable_flag() {
        for backgroundable in [false, true] {
            let connection = connect_in_process(
                McpConnection::builder("test").backgroundable(backgroundable),
                ListingServer(vec![server_tool("work")]),
            )
            .await;
            let tools = connection.list_tools().await.expect("list tools");
            assert_eq!(tools.len(), 1);
            assert_eq!(tools[0].name(), "mcp__test__work");
            assert_eq!(tools[0].backgroundable(), backgroundable);
        }
    }

    async fn discover(tools: Vec<rmcp::model::Tool>) -> Vec<DiscoveredTool> {
        connect_in_process(McpConnection::builder("test"), ListingServer(tools))
            .await
            .discover_tools()
            .await
            .expect("discover tools")
    }

    #[tokio::test]
    async fn discovered_tools_carry_the_read_only_hint_the_server_sent() {
        use rmcp::model::ToolAnnotations;

        let found = discover(vec![
            server_tool("reads").annotate(ToolAnnotations::new().read_only(true)),
            server_tool("writes").annotate(ToolAnnotations::new().read_only(false)),
            server_tool("bare"),
            server_tool("silent").annotate(ToolAnnotations::new().destructive(false)),
        ])
        .await;

        let hints: Vec<_> = found
            .iter()
            .map(|d| (d.name.as_str(), d.read_only_hint))
            .collect();
        assert_eq!(
            hints,
            [
                ("reads", Some(true)),
                ("writes", Some(false)),
                ("bare", None),
                ("silent", None),
            ]
        );
    }

    #[tokio::test]
    async fn discovered_title_prefers_the_tool_over_its_annotations() {
        use rmcp::model::ToolAnnotations;

        let annotated = ToolAnnotations::with_title("From annotations");
        let found = discover(vec![
            server_tool("own").with_title("From tool"),
            server_tool("annotated").annotate(annotated.clone()),
            server_tool("both")
                .with_title("From tool")
                .annotate(annotated.clone()),
            server_tool("neither"),
            server_tool("empty").with_title("").annotate(annotated),
        ])
        .await;

        let titles: Vec<_> = found
            .iter()
            .map(|d| (d.name.as_str(), d.title.as_deref()))
            .collect();
        assert_eq!(
            titles,
            [
                ("own", Some("From tool")),
                ("annotated", Some("From annotations")),
                ("both", Some("From tool")),
                ("neither", None),
                ("empty", Some("")),
            ]
        );
    }

    #[tokio::test]
    async fn discovered_name_is_the_servers_and_the_wrapper_has_the_engines() {
        let found = discover(vec![server_tool("files.read text")]).await;

        assert_eq!(found[0].name, "files.read text");
        assert_eq!(found[0].tool.name(), "mcp__test__files_read_text");
    }

    #[tokio::test]
    async fn list_tools_returns_the_discovered_tools_in_the_same_order() {
        let connection = connect_in_process(
            McpConnection::builder("test"),
            ListingServer(vec![
                server_tool("zeta"),
                server_tool("alpha"),
                server_tool("mid"),
            ]),
        )
        .await;

        let discovered = connection.discover_tools().await.expect("discover tools");
        let listed = connection.list_tools().await.expect("list tools");

        let expected = ["mcp__test__zeta", "mcp__test__alpha", "mcp__test__mid"];
        let discovered: Vec<_> = discovered.iter().map(|d| d.tool.name()).collect();
        let listed: Vec<_> = listed.iter().map(|t| t.name()).collect();
        assert_eq!(discovered, expected);
        assert_eq!(listed, expected);
    }

    #[tokio::test]
    async fn discover_tools_follows_every_page_in_order() {
        let server = PagedServer(vec![
            server_tool("zeta"),
            server_tool("alpha"),
            server_tool("mid"),
        ]);
        let connection = connect_in_process(McpConnection::builder("test"), server).await;

        let found = connection.discover_tools().await.expect("discover tools");

        let names: Vec<_> = found.iter().map(|d| d.name.as_str()).collect();
        assert_eq!(names, ["zeta", "alpha", "mid"]);
    }

    #[tokio::test]
    async fn every_discovery_asks_a_server_that_allows_caching() {
        let (connection, _server) = connect_to_cacheable_list().await;

        for expected in ["asked_0", "asked_1"] {
            let found = connection.discover_tools().await.expect("discover tools");
            assert_eq!(found[0].name, expected);
        }
        let listed = connection.list_tools().await.expect("list tools");
        assert_eq!(listed[0].name(), "mcp__test__asked_2");
    }

    #[tokio::test]
    async fn discovery_fails_once_the_connection_closed_even_if_the_list_was_cacheable() {
        let (connection, server) = connect_to_cacheable_list().await;
        connection.discover_tools().await.expect("discover tools");

        server.abort();
        tokio::time::timeout(std::time::Duration::from_secs(5), async {
            while !connection.inner.is_transport_closed() {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("the connection should close");

        let result = connection.discover_tools().await;
        assert!(
            matches!(result, Err(McpError::Service(_))),
            "a closed connection should fail, got {:?}",
            result.map(|found| found.len())
        );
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
