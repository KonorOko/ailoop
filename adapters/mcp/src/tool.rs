use std::sync::Arc;

use ailoop_core::{ToolDefinition, ToolResultContent};
use ailoop_tools::{ToolContext, ToolDyn};
use rmcp::model::{
    CallToolRequest, CallToolRequestParams, ClientRequest, ContentBlock, ServerResult,
};
use rmcp::service::{PeerRequestOptions, RoleClient, RunningService, ServiceError};

use crate::progress::{ProgressRouter, token_key};

/// `ToolDyn` wrapper around a single tool exposed by an MCP server.
///
/// One `McpTool` instance per tool discovered on the server. All
/// instances built from the same [`McpConnection`] share the same
/// underlying `Arc<RunningService>`, so the connection survives as
/// long as any tool is registered.
///
/// Errors from the wire (transport drops, server-side `isError: true`,
/// schema mismatches) are mapped to a [`ToolResultContent`] with
/// `is_error: true` so the model sees them as a tool reply — never as
/// an `Err` to the engine. This mirrors the [`SubAgentTool`]
/// convention.
///
/// [`ToolResultContent`]: ailoop_core::ToolResultContent
///
/// Each call asks the server for progress (a `progressToken` in the
/// request's `_meta`); the server's `notifications/progress` for it are
/// forwarded through [`ToolContext::progress`], so they reach the run's
/// stream as `ToolProgress` chunks. Servers that do not report progress
/// simply send none.
///
/// [`McpConnection`]: crate::McpConnection
/// [`SubAgentTool`]: https://docs.rs/ailoop
pub struct McpTool {
    pub(crate) client: Arc<RunningService<RoleClient, ProgressRouter>>,
    pub(crate) progress: ProgressRouter,
    /// Engine-facing name (`mcp__<server>__<tool>`).
    pub(crate) name_for_engine: String,
    /// Original name as exposed by the server — what we send back on
    /// `tools/call`.
    pub(crate) name_at_server: String,
    pub(crate) definition: ToolDefinition,
    /// Set per connection with `McpConnectionBuilder::backgroundable`.
    pub(crate) backgroundable: bool,
}

#[async_trait::async_trait]
impl ToolDyn for McpTool {
    fn name(&self) -> &str {
        &self.name_for_engine
    }

    fn tool_definition(&self) -> ToolDefinition {
        self.definition.clone()
    }

    fn backgroundable(&self) -> bool {
        self.backgroundable
    }

    async fn call(&self, args: serde_json::Value, ctx: &ToolContext) -> ToolResultContent {
        let mut req = CallToolRequestParams::new(self.name_at_server.clone());
        if let serde_json::Value::Object(map) = args {
            req = req.with_arguments(map);
        }

        let request = ClientRequest::CallToolRequest(CallToolRequest::new(req));
        let result = async {
            let sending = self.progress.hold_delivery().await;
            let handle = self
                .client
                .send_request_with_option(request, PeerRequestOptions::no_options())
                .await?;
            let _routed = sending.register(
                token_key(&handle.progress_token),
                ctx.progress_sink().clone(),
            );
            match handle.await_response().await? {
                ServerResult::CallToolResult(result) => Ok(result),
                _ => Err(ServiceError::UnexpectedResponse),
            }
        }
        .await;

        match result {
            Err(e) => ToolResultContent::error(format!("MCP transport error: {e}")),
            Ok(result) => {
                let text = stringify_content(&result.content);
                if result.is_error.unwrap_or(false) {
                    ToolResultContent::error(text)
                } else {
                    ToolResultContent::text(text)
                }
            }
        }
    }
}

/// Concatenate every text block in `content` and replace non-text
/// blocks with short placeholders so the model still sees the
/// structure even when binary data is involved.
pub(crate) fn stringify_content(content: &[ContentBlock]) -> String {
    let mut buf = String::new();
    for (i, c) in content.iter().enumerate() {
        if i > 0 {
            buf.push('\n');
        }
        match c {
            ContentBlock::Text(t) => buf.push_str(&t.text),
            ContentBlock::Image(img) => buf.push_str(&format!(
                "[image: {} base64 chars, {}]",
                img.data.len(),
                img.mime_type
            )),
            ContentBlock::Audio(a) => buf.push_str(&format!(
                "[audio: {} base64 chars, {}]",
                a.data.len(),
                a.mime_type
            )),
            ContentBlock::Resource(_) => buf.push_str("[embedded resource]"),
            ContentBlock::ResourceLink(r) => buf.push_str(&format!("[resource: {}]", r.uri)),
            _ => buf.push_str("[unsupported content]"),
        }
    }
    buf
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::task::Poll;

    use super::*;

    fn text(s: &str) -> ContentBlock {
        ContentBlock::text(s)
    }

    fn image(data: &str, mime: &str) -> ContentBlock {
        ContentBlock::image(data, mime)
    }

    #[test]
    fn stringify_concatenates_text_blocks_with_newlines() {
        let blocks = vec![text("hello"), text("world")];
        assert_eq!(stringify_content(&blocks), "hello\nworld");
    }

    #[test]
    fn stringify_replaces_non_text_with_placeholders() {
        let blocks = vec![text("here is an image:"), image("AAAA", "image/png")];
        let s = stringify_content(&blocks);
        assert!(s.starts_with("here is an image:\n["));
        assert!(s.contains("image/png"));
    }

    #[test]
    fn stringify_handles_empty_content() {
        assert_eq!(stringify_content(&[]), "");
    }

    /// Reports progress on the token the request carries, then holds
    /// the call open until the test has seen the update.
    struct ReportingServer {
        release: Arc<tokio::sync::Notify>,
    }

    impl rmcp::ServerHandler for ReportingServer {
        async fn call_tool(
            &self,
            _request: CallToolRequestParams,
            context: rmcp::service::RequestContext<rmcp::RoleServer>,
        ) -> Result<rmcp::model::CallToolResponse, rmcp::ErrorData> {
            let token = context.meta.get_progress_token().expect("a progress token");
            let mut update = rmcp::model::ProgressNotificationParam::new(token, 1.0);
            update.total = Some(2.0);
            context.peer.notify_progress(update).await.expect("notify");
            self.release.notified().await;
            Ok(rmcp::model::CallToolResult::success(vec![ContentBlock::text("done")]).into())
        }
    }

    /// Counts the `tools/call` requests that reach it.
    struct CountingServer {
        calls: Arc<AtomicUsize>,
    }

    impl rmcp::ServerHandler for CountingServer {
        async fn call_tool(
            &self,
            _request: CallToolRequestParams,
            _context: rmcp::service::RequestContext<rmcp::RoleServer>,
        ) -> Result<rmcp::model::CallToolResponse, rmcp::ErrorData> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            Ok(rmcp::model::CallToolResult::success(vec![ContentBlock::text("done")]).into())
        }
    }

    /// Keeps the `arguments` of each `tools/call` it receives.
    struct RecordingServer {
        received: Arc<Mutex<Vec<Option<rmcp::model::JsonObject>>>>,
    }

    impl rmcp::ServerHandler for RecordingServer {
        async fn call_tool(
            &self,
            request: CallToolRequestParams,
            _context: rmcp::service::RequestContext<rmcp::RoleServer>,
        ) -> Result<rmcp::model::CallToolResponse, rmcp::ErrorData> {
            self.received.lock().unwrap().push(request.arguments);
            Ok(rmcp::model::CallToolResult::success(vec![ContentBlock::text("done")]).into())
        }
    }

    /// A tool of an in-process `server`.
    async fn connect_in_process(server: impl rmcp::ServerHandler) -> McpTool {
        use rmcp::ServiceExt;

        let (client_io, server_io) = tokio::io::duplex(4096);
        tokio::spawn(async move {
            let running = server.serve(server_io).await.expect("server handshake");
            running.waiting().await.expect("server task");
        });
        let progress = ProgressRouter::default();
        let client = progress
            .clone()
            .serve(client_io)
            .await
            .expect("client handshake");
        McpTool {
            client: Arc::new(client),
            progress,
            name_for_engine: "mcp__test__work".into(),
            name_at_server: "work".into(),
            definition: ToolDefinition::new("mcp__test__work", "", serde_json::json!({}), vec![]),
            backgroundable: false,
        }
    }

    #[tokio::test]
    async fn server_progress_reaches_the_call() {
        let release = Arc::new(tokio::sync::Notify::new());
        let tool = connect_in_process(ReportingServer {
            release: release.clone(),
        })
        .await;

        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        let ctx = ToolContext::detached()
            .with_progress_sink(ailoop_tools::ProgressSink::new("call_1", tx));
        let call = tokio::spawn(async move { tool.call(serde_json::json!({}), &ctx).await });

        let (call_id, update) = tokio::time::timeout(std::time::Duration::from_secs(5), rx.recv())
            .await
            .expect("the server's progress should reach the call")
            .expect("sink open");
        assert_eq!(call_id, "call_1");
        assert_eq!(
            update,
            ailoop_core::ToolProgress::new()
                .with_progress(1.0)
                .with_total(2.0)
        );

        release.notify_one();
        let result = call.await.expect("call task");
        assert!(!result.is_error);
    }

    /// A queued delivery holds back new [`ProgressRouter::hold_delivery`]
    /// calls, so a call that takes it before sending cannot send yet.
    #[tokio::test]
    async fn a_call_holds_delivery_before_it_sends() {
        let calls = Arc::new(AtomicUsize::new(0));
        let tool = connect_in_process(CountingServer {
            calls: calls.clone(),
        })
        .await;
        let router = tool.progress.clone();

        let earlier_call = router.hold_delivery().await;
        let update = rmcp::model::ProgressNotificationParam::new(
            rmcp::model::ProgressToken(rmcp::model::NumberOrString::Number(0)),
            1.0,
        );
        let mut delivery = std::pin::pin!(router.deliver(update));
        let first_poll = std::future::poll_fn(|cx| Poll::Ready(delivery.as_mut().poll(cx))).await;
        assert!(first_poll.is_pending(), "queued behind the earlier call");

        let call = tokio::spawn(async move {
            tool.call(serde_json::json!({}), &ToolContext::detached())
                .await
        });
        for _ in 0..1000 {
            tokio::task::yield_now().await;
        }
        assert_eq!(calls.load(Ordering::SeqCst), 0, "sent before holding");

        drop(earlier_call);
        delivery.await;
        let result = call.await.expect("call task");
        assert!(!result.is_error);
        assert_eq!(calls.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn only_object_arguments_are_sent() {
        let received = Arc::new(Mutex::new(Vec::new()));
        let tool = connect_in_process(RecordingServer {
            received: received.clone(),
        })
        .await;

        for args in [
            serde_json::Value::Null,
            serde_json::json!([1]),
            serde_json::json!("x"),
            serde_json::json!({ "q": 1 }),
        ] {
            let result = tool.call(args, &ToolContext::detached()).await;
            assert!(!result.is_error, "{result:?}");
        }

        let object = serde_json::json!({ "q": 1 }).as_object().cloned();
        assert_eq!(*received.lock().unwrap(), vec![None, None, None, object]);
    }
}
