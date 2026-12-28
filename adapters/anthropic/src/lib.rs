//! Anthropic Messages API adapter for ailoop.
//!
//! Implements [`CompletionClient`] / [`CompletionModel`] against
//! Anthropic's `POST /v1/messages` streaming endpoint (Server-Sent
//! Events). Plug an [`AnthropicChatModel`] into a
//! [`Conversation`](https://docs.rs/ailoop) by chaining
//! `Conversation::builder(client.model("claude-…"))`.
//!
//! ## Provider features honoured
//!
//! - Configurable `anthropic-version` and `anthropic-beta` headers via
//!   [`AnthropicClient::version`] / [`AnthropicClient::beta`].
//! - Per-block `cache_control` (system + messages + tools) emitted on
//!   the wire whenever the corresponding [`CacheControl`] is attached
//!   in [`ailoop_core`]; the adapter surfaces TTL-broken-down
//!   `cache_creation_5m_tokens` / `cache_creation_1h_tokens` plus
//!   per-turn `service_tier` on [`StreamChunk::TurnFinished`].
//! - [`ReasoningEffort`](ailoop_core::ReasoningEffort) sent as adaptive
//!   thinking (`thinking.type = "adaptive"` + `output_config.effort`)
//!   on Claude 4.6 and later, and as `budget_tokens` on Claude 4.5 and
//!   earlier; override with [`AnthropicChatModel::thinking_mode`].
//! - Extended thinking blocks (`thinking` / `redacted_thinking`)
//!   round-tripped end-to-end via [`AssistantBlock::Reasoning`] /
//!   [`AssistantBlock::RedactedReasoning`].
//! - Server-side fallbacks (`fallbacks: "default"`) opted into with
//!   [`AnthropicChatModel::server_fallbacks`]; the model that produced
//!   each turn is reported on [`StreamChunk::TurnFinished`], and a
//!   `refusal` stop reason maps to
//!   [`FinishReason::Refusal`](ailoop_core::FinishReason::Refusal).
//! - Typed HTTP errors via [`AnthropicError`] +
//!   [`AnthropicApiErrorKind`], wired into [`Retryable`] for
//!   [`RetryingModel`] backoff.
//!
//! ## Mini-index
//!
//! - [`AnthropicClient`] — connection + auth + header configuration.
//! - [`AnthropicClient::list_models`] — the models the API key can use,
//!   each as an [`AnthropicModelInfo`].
//! - [`AnthropicChatModel`] — the [`CompletionModel`] implementation
//!   built by [`AnthropicClient::model`] /
//!   [`CompletionClient::completion_model`](ailoop_core::CompletionClient::completion_model).
//!   Its [`supports`](ailoop_core::CompletionModel::supports) answers
//!   for images and tools from the model id, without a request.
//! - [`AnthropicError`] / [`AnthropicApiErrorKind`] — typed failure
//!   surface.
//! - [`OnlineCalibratedTokenizer`] — recommended production
//!   [`Tokenizer`](ailoop_core::Tokenizer) implementation;
//!   self-tunes from observed `Usage` reports.
//!
//! [`CompletionClient`]: ailoop_core::CompletionClient
//! [`CompletionModel`]: ailoop_core::CompletionModel
//! [`CacheControl`]: ailoop_core::CacheControl
//! [`StreamChunk::TurnFinished`]: ailoop_core::StreamChunk::TurnFinished
//! [`AssistantBlock::Reasoning`]: ailoop_core::AssistantBlock::Reasoning
//! [`AssistantBlock::RedactedReasoning`]: ailoop_core::AssistantBlock::RedactedReasoning
//! [`Retryable`]: ailoop_core::Retryable
//! [`RetryingModel`]: ailoop_core::RetryingModel

#![deny(missing_docs)]

mod client;
mod error_body;
mod errors;
mod events;
mod model;
mod models;
mod request;
mod stream;
mod thinking;
mod tokenizer;

pub use client::AnthropicClient;
pub use errors::{AnthropicApiErrorKind, AnthropicError};
pub use model::AnthropicChatModel;
pub use models::AnthropicModelInfo;
pub use thinking::ThinkingMode;
pub use tokenizer::OnlineCalibratedTokenizer;
