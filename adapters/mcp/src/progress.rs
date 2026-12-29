//! Routes MCP `notifications/progress` to the tool call that asked for
//! them.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, MutexGuard};

use ailoop_core::ToolProgress;
use ailoop_tools::ProgressSink;
use rmcp::ClientHandler;
use rmcp::model::{
    ClientConfig, NumberOrString, ProgressNotificationParam, ProgressToken, ProtocolVersion,
};
use rmcp::service::{NotificationContext, RoleClient};
use tokio::sync::{RwLock, RwLockReadGuard};

/// The client side of an MCP connection: does what `()` does, but offers
/// a protocol version with an `initialize` handshake and forwards each
/// progress notification to the [`ProgressSink`] of the call whose
/// `progressToken` it carries.
#[derive(Clone, Default)]
pub(crate) struct ProgressRouter {
    sinks: Arc<Mutex<HashMap<String, ProgressSink>>>,
    /// Read-held by each call whose request may be out while its token
    /// is not in `sinks` yet.
    registering: Arc<RwLock<()>>,
}

impl ProgressRouter {
    /// Hold back [`Self::deliver`] while the returned value lives. A
    /// call takes it before sending its request, because the token to
    /// register is only known once the request is out, and then
    /// registers through it.
    pub(crate) async fn hold_delivery(&self) -> HeldDelivery<'_> {
        HeldDelivery {
            router: self,
            _guard: self.registering.read().await,
        }
    }

    /// Route `params` once every [`Self::hold_delivery`] guard taken
    /// before this call is dropped.
    pub(crate) async fn deliver(&self, params: ProgressNotificationParam) {
        let _registered = self.registering.write().await;
        self.route(params);
    }

    /// Forward `params` to its call; unknown tokens (a call that already
    /// finished, or a token we never sent) are dropped.
    fn route(&self, params: ProgressNotificationParam) {
        let token = token_key(&params.progress_token);
        let Some(sink) = self.sinks().get(&token).cloned() else {
            return;
        };
        let mut progress = ToolProgress::new().with_progress(params.progress);
        if let Some(total) = params.total {
            progress = progress.with_total(total);
        }
        if let Some(message) = params.message {
            progress = progress.with_message(message);
        }
        sink.report(progress);
    }

    fn sinks(&self) -> MutexGuard<'_, HashMap<String, ProgressSink>> {
        self.sinks.lock().unwrap_or_else(|e| e.into_inner())
    }
}

/// Deliveries held back by [`ProgressRouter::hold_delivery`], until this
/// is dropped or consumed by [`Self::register`].
pub(crate) struct HeldDelivery<'a> {
    router: &'a ProgressRouter,
    _guard: RwLockReadGuard<'a, ()>,
}

impl HeldDelivery<'_> {
    /// Send updates for `token` to `sink` until the returned guard is
    /// dropped, which also covers a call whose future is dropped
    /// mid-flight (a cancelled tool call). Deliveries resume once the
    /// token is in place.
    pub(crate) fn register(self, token: String, sink: ProgressSink) -> Registration {
        self.router.sinks().insert(token.clone(), sink);
        Registration {
            router: self.router.clone(),
            token,
        }
    }
}

/// Keeps a token routed; unregisters it on drop.
#[must_use = "dropping it stops the progress of the call"]
pub(crate) struct Registration {
    router: ProgressRouter,
    token: String,
}

impl Drop for Registration {
    fn drop(&mut self) {
        self.router.sinks().remove(&self.token);
    }
}

/// The map key for a progress token, string or number.
pub(crate) fn token_key(token: &ProgressToken) -> String {
    match &token.0 {
        NumberOrString::String(s) => s.to_string(),
        NumberOrString::Number(n) => n.to_string(),
    }
}

impl ClientHandler for ProgressRouter {
    async fn on_progress(
        &self,
        params: ProgressNotificationParam,
        _context: NotificationContext<RoleClient>,
    ) {
        self.deliver(params).await;
    }

    /// The default offers a protocol version that has no `initialize`
    /// handshake, which stricter servers reject.
    fn get_info(&self) -> ClientConfig {
        ClientConfig::default().with_protocol_version(ProtocolVersion::LATEST_WITH_INITIALIZE)
    }
}

#[cfg(test)]
mod tests {
    use std::task::Poll;

    use super::*;

    fn param(token: &str, progress: f64) -> ProgressNotificationParam {
        ProgressNotificationParam::new(
            ProgressToken(NumberOrString::String(token.into())),
            progress,
        )
    }

    #[tokio::test]
    async fn routes_by_token_and_drops_unknown_ones() {
        let router = ProgressRouter::default();
        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        let registration = router
            .hold_delivery()
            .await
            .register("run:call_1".into(), ProgressSink::new("call_1", tx));

        let mut with_fields = param("run:call_1", 2.0);
        with_fields.total = Some(4.0);
        with_fields.message = Some("halfway".into());
        router.route(with_fields);
        router.route(param("run:other", 1.0));

        let (call_id, progress) = rx.try_recv().expect("routed");
        assert_eq!(call_id, "call_1");
        assert_eq!(
            progress,
            ToolProgress::new()
                .with_progress(2.0)
                .with_total(4.0)
                .with_message("halfway")
        );
        assert!(rx.try_recv().is_err(), "unknown token is dropped");

        drop(registration);
        router.route(param("run:call_1", 3.0));
        assert!(rx.try_recv().is_err(), "unregistered token is dropped");
    }

    #[tokio::test]
    async fn initialize_offers_a_version_with_a_handshake() {
        use rmcp::ServiceExt;
        use tokio::io::{AsyncBufReadExt, BufReader};

        let (client_io, server_io) = tokio::io::duplex(4096);
        let client = tokio::spawn(ProgressRouter::default().serve(client_io));
        let line = BufReader::new(server_io)
            .lines()
            .next_line()
            .await
            .expect("read the request")
            .expect("a request");
        client.abort();

        let request: serde_json::Value = serde_json::from_str(&line).expect("JSON");
        assert_eq!(request["method"], "initialize");
        assert_eq!(request["params"]["protocolVersion"], "2025-11-25");
    }

    #[tokio::test]
    async fn a_notification_ahead_of_its_registration_is_delivered() {
        let router = ProgressRouter::default();
        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        let sending = router.hold_delivery().await;

        let early_router = router.clone();
        let mut early = std::pin::pin!(early_router.deliver(param("7", 1.0)));
        let first_poll = std::future::poll_fn(|cx| Poll::Ready(early.as_mut().poll(cx))).await;
        assert!(first_poll.is_pending(), "waits for the registration");

        let _registration = sending.register("7".into(), ProgressSink::new("call_1", tx));
        early.await;
        router.deliver(param("8", 2.0)).await;

        let (call_id, progress) = rx.try_recv().expect("delivered");
        assert_eq!(call_id, "call_1");
        assert_eq!(progress, ToolProgress::new().with_progress(1.0));
        assert!(
            rx.try_recv().is_err(),
            "a token nobody waits for is dropped"
        );
    }

    #[test]
    fn numeric_tokens_have_a_key_too() {
        assert_eq!(token_key(&ProgressToken(NumberOrString::Number(7))), "7");
    }

    #[tokio::test]
    async fn a_poisoned_sink_map_still_routes() {
        let router = ProgressRouter::default();
        let poisoner = router.clone();
        std::thread::spawn(move || {
            let _sinks = poisoner.sinks.lock();
            panic!("poisoning the sink map on purpose");
        })
        .join()
        .unwrap_err();
        assert!(router.sinks.is_poisoned());

        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        let registration = router
            .hold_delivery()
            .await
            .register("7".into(), ProgressSink::new("call_1", tx));
        router.deliver(param("7", 1.0)).await;
        drop(registration);

        let (call_id, _) = rx.try_recv().expect("routed");
        assert_eq!(call_id, "call_1");
    }
}
