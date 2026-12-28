use std::collections::HashSet;

use reqwest::{StatusCode, Url};
use serde::Deserialize;
use serde::de::Error as _;

use crate::client::AnthropicClient;
use crate::error_body::{classify_http_error, parse_retry_after};
use crate::errors::AnthropicError;

const PAGE_LIMIT: &str = "1000";

/// One model of `GET /v1/models`, as
/// [`AnthropicClient::list_models`] returns it.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct AnthropicModelInfo {
    /// The id to pass to [`AnthropicClient::model`].
    pub id: String,
    /// The name to show to a person.
    pub display_name: String,
    /// When the model was released, as the RFC 3339 text the server
    /// sent. Anthropic may send the epoch date when it does not know the
    /// release date.
    pub created_at: String,
    /// Whether the model accepts images
    /// (`capabilities.image_input.supported`). `None` when the server
    /// did not say.
    pub images: Option<bool>,
    /// The largest input the model accepts, in tokens, when the server
    /// says.
    pub max_input_tokens: Option<u64>,
    /// The largest `max_tokens` the model accepts, when the server says.
    pub max_tokens: Option<u64>,
}

#[derive(Deserialize)]
struct Page {
    data: Vec<Entry>,
    has_more: bool,
    last_id: Option<String>,
}

#[derive(Deserialize)]
struct Entry {
    id: String,
    display_name: String,
    created_at: String,
    capabilities: Option<Capabilities>,
    max_input_tokens: Option<u64>,
    max_tokens: Option<u64>,
}

#[derive(Deserialize)]
struct Capabilities {
    image_input: Option<Support>,
}

#[derive(Deserialize)]
struct Support {
    supported: Option<bool>,
}

impl From<Entry> for AnthropicModelInfo {
    fn from(entry: Entry) -> Self {
        Self {
            id: entry.id,
            display_name: entry.display_name,
            created_at: entry.created_at,
            images: entry
                .capabilities
                .and_then(|c| c.image_input)
                .and_then(|i| i.supported),
            max_input_tokens: entry.max_input_tokens,
            max_tokens: entry.max_tokens,
        }
    }
}

impl AnthropicClient {
    /// List the models the API key can use, from `GET /v1/models`, in
    /// the server's order. Follows the pagination to the last page, so
    /// the list is complete.
    ///
    /// The URL is the messages URL with its last segment, `messages`,
    /// replaced by `models`, unless
    /// [`with_models_url`](Self::with_models_url) set one.
    ///
    /// # Errors
    ///
    /// A failure on any page fails the whole call; no partial list is
    /// returned.
    ///
    /// - [`AnthropicError::Config`], before anything is sent, when the
    ///   models URL is not a valid `http` or `https` URL, or when none
    ///   was set and the messages URL does not end in `/messages` (a
    ///   trailing slash or a query counts as not ending in it).
    /// - [`AnthropicError::Config`] for a 404: the server has no model
    ///   list at the models URL. Set the right one with
    ///   [`with_models_url`](Self::with_models_url).
    /// - [`AnthropicError::Api`] or [`AnthropicError::Status`] for any
    ///   other non-success status.
    /// - [`AnthropicError::Http`] for a transport failure.
    /// - [`AnthropicError::Json`] when a successful response is not a
    ///   model list, including a model without `id`, `display_name` or
    ///   `created_at`, or when it says there are more pages but gives no
    ///   cursor, or one already requested.
    pub async fn list_models(&self) -> Result<Vec<AnthropicModelInfo>, AnthropicError> {
        let url = self.resolve_models_url()?;
        let mut models = Vec::new();
        let mut requested = HashSet::new();
        let mut after_id: Option<String> = None;
        loop {
            let page = self.models_page(url.clone(), after_id.as_deref()).await?;
            models.extend(page.data.into_iter().map(AnthropicModelInfo::from));
            if !page.has_more {
                return Ok(models);
            }
            let cursor = page.last_id.ok_or_else(|| {
                serde_json::Error::custom(
                    "the model list says it has more pages but has no last_id",
                )
            })?;
            if !requested.insert(cursor.clone()) {
                return Err(serde_json::Error::custom(format!(
                    "the model list repeated the cursor {cursor:?}"
                ))
                .into());
            }
            after_id = Some(cursor);
        }
    }

    fn resolve_models_url(&self) -> Result<Url, AnthropicError> {
        let given = self.models_url.as_deref();
        let mut url = Url::parse(given.unwrap_or(&self.base_url))
            .ok()
            .filter(|url| matches!(url.scheme(), "http" | "https"))
            .ok_or_else(|| {
                let which = if given.is_some() { "models" } else { "base" };
                AnthropicError::Config(format!("the {which} URL is not a valid http(s) URL"))
            })?;
        if given.is_some() {
            return Ok(url);
        }
        let path = url
            .path()
            .strip_suffix("/messages")
            .filter(|_| url.query().is_none() && url.fragment().is_none())
            .map(|parent| format!("{parent}/models"))
            .ok_or_else(|| {
                AnthropicError::Config(
                    "the base URL does not end in /messages; set the models URL with \
                     with_models_url"
                        .into(),
                )
            })?;
        url.set_path(&path);
        Ok(url)
    }

    async fn models_page(
        &self,
        mut url: Url,
        after_id: Option<&str>,
    ) -> Result<Page, AnthropicError> {
        {
            let mut query = url.query_pairs_mut();
            query.append_pair("limit", PAGE_LIMIT);
            if let Some(after_id) = after_id {
                query.append_pair("after_id", after_id);
            }
        }

        let mut request = self
            .http_client
            .get(url)
            .header("x-api-key", &self.api_key)
            .header("anthropic-version", &self.anthropic_version)
            .header("accept", "application/json");
        if !self.beta_features.is_empty() {
            request = request.header("anthropic-beta", self.beta_features.join(","));
        }

        let response = request.send().await?;
        if response.status() == StatusCode::NOT_FOUND {
            return Err(AnthropicError::Config(
                "the server has no model list at the models URL (404); set the models URL \
                 with with_models_url"
                    .into(),
            ));
        }
        if !response.status().is_success() {
            let status = response.status();
            let retry_after = parse_retry_after(response.headers());
            let body = response.text().await.unwrap_or_default();
            return Err(classify_http_error(status, body, retry_after));
        }
        let body = response.bytes().await?;
        Ok(serde_json::from_slice(&body)?)
    }
}
