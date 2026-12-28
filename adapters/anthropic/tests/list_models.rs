#![cfg(test)]

//! `AnthropicClient::list_models` against a fake HTTP server.

mod support;

use std::time::Duration;

use ailoop_anthropic::{AnthropicClient, AnthropicError, AnthropicModelInfo};
use ailoop_core::{ProviderError, ProviderErrorKind, RetryClassification, Retryable};
use serde_json::{Value, json};
use support::{FakeServer, Recorded, Reply, closed_local_url};

const MODELS: &str = "/v1/models";

fn client(server: &FakeServer) -> AnthropicClient {
    AnthropicClient::with_base_url("test-key", format!("{}/v1/messages", server.url()))
}

fn model(id: &str) -> Value {
    json!({
        "type": "model",
        "id": id,
        "display_name": format!("Name of {id}"),
        "created_at": "2026-02-04T00:00:00Z",
    })
}

fn page(ids: &[&str], has_more: bool, last_id: Value) -> Reply {
    let data: Vec<Value> = ids.iter().map(|id| model(id)).collect();
    Reply::json(
        200,
        json!({"data": data, "has_more": has_more, "first_id": ids.first(), "last_id": last_id}),
    )
}

fn api_error(status: u16, error_type: &str) -> Reply {
    Reply::json(
        status,
        json!({"type": "error", "error": {"type": error_type, "message": "nope"}}),
    )
}

fn ids(models: &[AnthropicModelInfo]) -> Vec<&str> {
    models.iter().map(|m| m.id.as_str()).collect()
}

fn assert_blames_nothing_else(err: &AnthropicError) {
    let text = err.to_string();
    assert!(!text.contains("missing required configuration"), "{text}");
    assert!(!text.contains("event payload"), "{text}");
}

fn pairs(request: &Recorded) -> Vec<(&str, &str)> {
    request
        .query
        .iter()
        .map(|(k, v)| (k.as_str(), v.as_str()))
        .collect()
}

async fn error_of(client: AnthropicClient) -> AnthropicError {
    client.list_models().await.expect_err("list_models fails")
}

#[tokio::test]
async fn reads_every_field_and_tolerates_missing_capabilities() {
    let server = FakeServer::start().await;
    let with = |id: &str, extra: Value| {
        let mut entry = model(id);
        for (k, v) in extra.as_object().expect("object") {
            entry[k] = v.clone();
        }
        entry
    };
    let data = [
        with(
            "full",
            json!({
                "capabilities": {"image_input": {"supported": true}, "other": {}},
                "max_input_tokens": 200_000,
                "max_tokens": 64_000,
            }),
        ),
        with(
            "no-images",
            json!({"capabilities": {"image_input": {"supported": false}}}),
        ),
        model("absent"),
        with(
            "null",
            json!({"capabilities": null, "max_input_tokens": null, "max_tokens": null}),
        ),
        with("no-image-input", json!({"capabilities": {}})),
        with(
            "null-image-input",
            json!({"capabilities": {"image_input": null}}),
        ),
        with("no-supported", json!({"capabilities": {"image_input": {}}})),
        with(
            "null-supported",
            json!({"capabilities": {"image_input": {"supported": null}}}),
        ),
    ];
    server.push(
        MODELS,
        Reply::json(
            200,
            json!({"data": data, "has_more": false, "first_id": "full", "last_id": "null-supported"}),
        ),
    );

    let models = client(&server).list_models().await.expect("list");

    assert_eq!(
        ids(&models),
        [
            "full",
            "no-images",
            "absent",
            "null",
            "no-image-input",
            "null-image-input",
            "no-supported",
            "null-supported",
        ]
    );
    assert_eq!(models[0].display_name, "Name of full");
    assert_eq!(models[0].created_at, "2026-02-04T00:00:00Z");
    assert_eq!(models[0].images, Some(true));
    assert_eq!(models[0].max_input_tokens, Some(200_000));
    assert_eq!(models[0].max_tokens, Some(64_000));
    assert_eq!(models[1].images, Some(false));
    for unknown in &models[2..] {
        assert_eq!(unknown.images, None, "{}", unknown.id);
        assert_eq!(unknown.max_input_tokens, None, "{}", unknown.id);
        assert_eq!(unknown.max_tokens, None, "{}", unknown.id);
    }
    assert_eq!(server.requests().len(), 1);
}

#[tokio::test]
async fn follows_every_page_in_order() {
    let server = FakeServer::start().await;
    server
        .push(MODELS, page(&["c", "a"], true, json!("a")))
        .push(MODELS, page(&["d"], true, json!("d")))
        .push(MODELS, page(&["b"], false, json!("b")));
    let client = client(&server)
        .version("2099-01-01")
        .beta("first-beta")
        .beta("second-beta");

    let models = client.list_models().await.expect("list");

    assert_eq!(ids(&models), ["c", "a", "d", "b"]);
    let requests = server.requests();
    assert_eq!(requests.len(), 3);
    assert_eq!(pairs(&requests[0]), [("limit", "1000")]);
    assert_eq!(pairs(&requests[1]), [("limit", "1000"), ("after_id", "a")]);
    assert_eq!(pairs(&requests[2]), [("limit", "1000"), ("after_id", "d")]);
    for request in &requests {
        assert_eq!(request.method, "GET");
        assert_eq!(request.path, MODELS);
        assert_eq!(request.headers["x-api-key"], "test-key");
        assert_eq!(request.headers["anthropic-version"], "2099-01-01");
        assert_eq!(request.headers["accept"], "application/json");
        assert_eq!(request.headers["anthropic-beta"], "first-beta,second-beta");
    }
}

#[tokio::test]
async fn sends_no_beta_header_without_betas() {
    let server = FakeServer::start().await;
    server.push(MODELS, page(&[], false, Value::Null));

    let models = client(&server).list_models().await.expect("list");

    assert!(models.is_empty());
    assert!(!server.requests()[0].headers.contains_key("anthropic-beta"));
}

#[tokio::test]
async fn encodes_the_cursor() {
    let server = FakeServer::start().await;
    let cursor = "a&limit=1 #+%/?=ñ";
    server
        .push(MODELS, page(&["a"], true, json!(cursor)))
        .push(MODELS, page(&["b"], false, Value::Null));

    client(&server).list_models().await.expect("list");

    assert_eq!(
        pairs(&server.requests()[1]),
        [("limit", "1000"), ("after_id", cursor)]
    );
}

#[tokio::test]
async fn classifies_an_authentication_error() {
    let server = FakeServer::start().await;
    server.push(MODELS, api_error(401, "authentication_error"));

    let err = error_of(client(&server)).await;

    assert!(matches!(err, AnthropicError::Api { .. }), "{err:?}");
    assert_eq!(err.kind(), ProviderErrorKind::Auth);
}

#[tokio::test]
async fn classifies_a_rate_limit_with_its_wait() {
    let server = FakeServer::start().await;
    server.push(
        MODELS,
        Reply::status_with_headers(
            429,
            &[("retry-after", "7")],
            r#"{"type":"error","error":{"type":"rate_limit_error","message":"slow down"}}"#,
        ),
    );

    let err = error_of(client(&server)).await;

    assert_eq!(err.kind(), ProviderErrorKind::RateLimited);
    match err {
        AnthropicError::Api { retry_after, .. } => {
            assert_eq!(retry_after, Some(Duration::from_secs(7)));
        }
        other => panic!("expected Api, got {other:?}"),
    }
}

#[tokio::test]
async fn an_error_on_a_later_page_fails_the_call() {
    let server = FakeServer::start().await;
    server
        .push(MODELS, page(&["a"], true, json!("a")))
        .push(MODELS, api_error(529, "overloaded_error"));

    let err = error_of(client(&server)).await;

    assert_eq!(err.kind(), ProviderErrorKind::Unavailable);
    assert_eq!(server.requests().len(), 2);
}

#[tokio::test]
async fn a_404_means_there_is_no_model_list_at_the_url() {
    for reply in [
        Reply::status_with_headers(404, &[], "404 page not found"),
        api_error(404, "not_found_error"),
    ] {
        let server = FakeServer::start().await;
        server.push(MODELS, reply);

        let err = error_of(client(&server)).await;

        assert!(matches!(err, AnthropicError::Config(_)), "{err:?}");
        assert_eq!(err.kind(), ProviderErrorKind::Other);
        assert!(
            matches!(err.retry_classification(), RetryClassification::Permanent),
            "{err}"
        );
        let text = err.to_string();
        assert!(text.contains("404"), "{text}");
        assert!(text.contains("with_models_url"), "{text}");
        assert!(!text.contains(&server.url()), "{text}");
        assert_blames_nothing_else(&err);
    }
}

#[tokio::test]
async fn keeps_the_body_of_an_error_that_is_not_json() {
    let server = FakeServer::start().await;
    server.push(
        MODELS,
        Reply::status_with_headers(500, &[], "<html>boom</html>"),
    );

    let err = error_of(client(&server)).await;

    assert_eq!(err.kind(), ProviderErrorKind::Unavailable);
    match err {
        AnthropicError::Status { status, body } => {
            assert_eq!(status.as_u16(), 500);
            assert_eq!(body, "<html>boom</html>");
        }
        other => panic!("expected Status, got {other:?}"),
    }
}

#[tokio::test]
async fn rejects_a_successful_body_that_is_not_a_model_list() {
    let without = |field: &str| {
        let mut entry = model("broken");
        entry.as_object_mut().expect("object").remove(field);
        json!({"data": [model("ok"), entry], "has_more": false}).to_string()
    };
    let bodies = [
        "<html>".to_string(),
        "{}".to_string(),
        json!({"data": []}).to_string(),
        json!({"has_more": false}).to_string(),
        without("id"),
        without("display_name"),
        without("created_at"),
    ];
    for body in bodies {
        let server = FakeServer::start().await;
        server.push(MODELS, Reply::status_with_headers(200, &[], &body));

        let err = error_of(client(&server)).await;

        assert!(matches!(err, AnthropicError::Json(_)), "{body}: {err:?}");
        assert_eq!(err.kind(), ProviderErrorKind::Other);
        assert_blames_nothing_else(&err);
    }
}

#[tokio::test]
async fn a_body_cut_short_is_a_network_error() {
    let server = FakeServer::start().await;
    server.push(MODELS, Reply::truncated(r#"{"data":["#));

    let err = error_of(client(&server)).await;

    assert!(matches!(err, AnthropicError::Http(_)), "{err:?}");
    assert_eq!(err.kind(), ProviderErrorKind::Network);
}

#[tokio::test]
async fn more_pages_without_a_cursor_is_an_error() {
    for body in [
        json!({"data": [model("a")], "has_more": true, "last_id": null}),
        json!({"data": [model("a")], "has_more": true}),
    ] {
        let server = FakeServer::start().await;
        server.push(MODELS, Reply::json(200, body));

        let err = error_of(client(&server)).await;

        assert!(matches!(err, AnthropicError::Json(_)), "{err:?}");
        assert!(err.to_string().contains("last_id"), "{err}");
        assert_eq!(err.kind(), ProviderErrorKind::Other);
        assert_blames_nothing_else(&err);
        assert_eq!(server.requests().len(), 1);
    }
}

#[tokio::test]
async fn a_repeated_cursor_is_an_error() {
    let server = FakeServer::start().await;
    server
        .push(MODELS, page(&["a"], true, json!("a")))
        .push(MODELS, page(&["b"], true, json!("b")))
        .push(MODELS, page(&["a"], true, json!("a")));

    let err = error_of(client(&server)).await;

    assert!(matches!(err, AnthropicError::Json(_)), "{err:?}");
    assert!(err.to_string().contains("cursor"), "{err}");
    assert_eq!(err.kind(), ProviderErrorKind::Other);
    assert_blames_nothing_else(&err);
    assert_eq!(server.requests().len(), 3);
}

#[tokio::test]
async fn derives_the_url_by_replacing_the_last_segment() {
    let server = FakeServer::start().await;
    server.push("/proxy/messages/models", page(&["a"], false, Value::Null));
    let base = format!("{}/proxy/messages/messages", server.url());

    let models = AnthropicClient::with_base_url("k", base)
        .list_models()
        .await
        .expect("list");

    assert_eq!(ids(&models), ["a"]);
}

#[tokio::test]
async fn with_models_url_wins_and_keeps_its_query() {
    let server = FakeServer::start().await;
    server
        .push("/catalog", page(&["a"], true, json!("a")))
        .push("/catalog", page(&["b"], false, Value::Null));
    let client = AnthropicClient::with_base_url("k", format!("{}/invoke", server.url()))
        .with_models_url(format!("{}/catalog?tenant=x%26y", server.url()));

    let models = client.list_models().await.expect("list");

    assert_eq!(ids(&models), ["a", "b"]);
    let requests = server.requests();
    assert_eq!(pairs(&requests[0]), [("tenant", "x&y"), ("limit", "1000")]);
    assert_eq!(
        pairs(&requests[1]),
        [("tenant", "x&y"), ("limit", "1000"), ("after_id", "a")]
    );
}

#[tokio::test]
async fn a_base_url_without_a_messages_segment_sends_nothing() {
    let server = FakeServer::start().await;
    for suffix in [
        "",
        "/v1",
        "/v1/my-messages",
        "/v1/messages/",
        "/v1/messages?x=1",
        "/v1/messages#x",
    ] {
        let base = format!("{}{suffix}", server.url());

        let err = error_of(AnthropicClient::with_base_url("k", base)).await;

        assert!(
            matches!(err, AnthropicError::Config(_)),
            "{suffix}: {err:?}"
        );
        assert!(err.to_string().contains("with_models_url"), "{err}");
    }
    assert!(server.requests().is_empty());
}

#[tokio::test]
async fn a_host_named_messages_is_not_a_segment() {
    let err = error_of(AnthropicClient::with_base_url("k", "http://messages")).await;

    assert!(matches!(err, AnthropicError::Config(_)), "{err:?}");
}

#[tokio::test]
async fn an_unreadable_url_is_a_config_error() {
    for url in ["not a url", "localhost:1234/v1/models"] {
        let client = AnthropicClient::new("k".into()).with_models_url(url);

        let err = error_of(client).await;

        assert!(matches!(err, AnthropicError::Config(_)), "{url}: {err:?}");
        assert_blames_nothing_else(&err);
    }
}

#[tokio::test]
async fn a_refused_connection_is_a_network_error() {
    let base = format!("{}/v1/messages", closed_local_url().await);

    let err = error_of(AnthropicClient::with_base_url("k", base)).await;

    assert!(matches!(err, AnthropicError::Http(_)), "{err:?}");
    assert_eq!(err.kind(), ProviderErrorKind::Network);
}
