use ailoop_core::{Capability, ChatRequest, CompletionModel, StreamChunk};
use futures::stream::BoxStream;

use crate::client::OpenAIClient;
use crate::error_body::classify_http_error;
use crate::errors::OpenAIError;
use crate::models::ModelCapabilities;
use crate::request::{BodyOptions, build_body, request_features};
use crate::stream::process_response;

/// Chat Completions model bound to one model id. Built with
/// [`OpenAIClient::model`] or
/// [`CompletionClient::completion_model`](ailoop_core::CompletionClient::completion_model).
///
/// Reasoning the model streams (`reasoning` / `reasoning_content`, sent
/// by Ollama, LM Studio, OpenRouter and DeepSeek) arrives as
/// [`StreamChunk::ReasoningDelta`]; reasoning blocks are dropped when the
/// history is sent back, because Chat Completions has no slot for them.
#[derive(Clone, Debug)]
pub struct OpenAIChatModel {
    client: OpenAIClient,
    model: String,
    capabilities: ModelCapabilities,
}

impl OpenAIChatModel {
    /// Bind `client` to `model`.
    pub fn new(client: OpenAIClient, model: impl Into<String>) -> Self {
        Self {
            client,
            model: model.into(),
            capabilities: ModelCapabilities::default(),
        }
    }

    /// Record what this model accepts, so that
    /// [`supports`](CompletionModel::supports) answers with it.
    ///
    /// Pass what [`OpenAIClient::model_capabilities`] returned, or a
    /// value built with [`ModelCapabilities::new`]. A field left `None`
    /// stays unknown. Calling it again replaces the whole value. Without
    /// it, `supports` answers `None`: nothing is inferred from the
    /// model's name. It does not change what requests send.
    ///
    /// # Example
    ///
    /// ```no_run
    /// use ailoop_core::{Capability, CompletionModel};
    /// use ailoop_openai::{OpenAIClient, OpenAIError};
    ///
    /// # async fn run() -> Result<(), OpenAIError> {
    /// let client = OpenAIClient::new("http://localhost:11434/v1");
    /// let capabilities = client.model_capabilities("llava:7b").await?;
    /// let model = client.model("llava:7b").with_capabilities(capabilities);
    /// if model.supports(Capability::Images) == Some(false) {
    ///     println!("{} does not take images", model.model());
    /// }
    /// # Ok(())
    /// # }
    /// ```
    #[must_use]
    pub fn with_capabilities(mut self, capabilities: ModelCapabilities) -> Self {
        self.capabilities = capabilities;
        self
    }

    /// The client this model sends through.
    pub fn client(&self) -> &OpenAIClient {
        &self.client
    }
}

#[async_trait::async_trait]
impl CompletionModel for OpenAIChatModel {
    type Error = OpenAIError;

    /// `"azure-openai"` for a client built with
    /// [`OpenAIClient::azure`], `"openai"` otherwise.
    fn name(&self) -> &str {
        if self.client.is_azure() {
            "azure-openai"
        } else {
            "openai"
        }
    }

    fn model(&self) -> &str {
        &self.model
    }

    /// What [`OpenAIChatModel::with_capabilities`] was given, `None`
    /// without it.
    fn supports(&self, capability: Capability) -> Option<bool> {
        match capability {
            Capability::Images => self.capabilities.images,
            Capability::Tools => self.capabilities.tools,
            _ => None,
        }
    }

    async fn chat_stream(
        &self,
        req: ChatRequest,
    ) -> Result<BoxStream<'static, Result<StreamChunk, OpenAIError>>, OpenAIError> {
        let url = self.client.endpoint("chat/completions");
        let options = BodyOptions {
            max_tokens_field: self.client.max_tokens_field,
            stream_usage: self.client.stream_usage,
        };
        let body = build_body(&self.model, &req, &options)?;
        let features = request_features(&req);

        let builder = self
            .client
            .authorize(self.client.http_client.post(&url))
            .await?
            .header("accept", "text/event-stream")
            .json(&body);
        let response = builder
            .send()
            .await
            .map_err(|e| self.client.send_error(&url, e))?;

        if !response.status().is_success() {
            let status = response.status();
            let headers = response.headers().clone();
            let body = response.text().await.unwrap_or_default();
            return Err(classify_http_error(status, &headers, body, features));
        }

        Ok(process_response(response, features))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::azure::AzureAuth;

    fn answers(model: &OpenAIChatModel) -> (Option<bool>, Option<bool>) {
        (
            model.supports(Capability::Images),
            model.supports(Capability::Tools),
        )
    }

    fn local_model() -> OpenAIChatModel {
        OpenAIClient::new("http://localhost:11434/v1").model("gpt-4o")
    }

    #[test]
    fn supports_is_unknown_without_capabilities_even_for_a_known_name() {
        let openai = OpenAIClient::new("https://api.openai.com/v1").model("gpt-4o");
        let azure = OpenAIClient::azure(
            "https://res.openai.azure.com",
            AzureAuth::ApiKey("k".into()),
        )
        .model("gpt-4o");
        for model in [openai, azure] {
            assert_eq!(answers(&model), (None, None), "{}", model.name());
        }
    }

    #[test]
    fn supports_answers_each_field_of_the_capabilities() {
        for (images, tools) in [
            (Some(true), Some(false)),
            (Some(false), Some(true)),
            (Some(true), None),
            (None, Some(false)),
        ] {
            let model = local_model().with_capabilities(ModelCapabilities::new(images, tools));
            assert_eq!(answers(&model), (images, tools));
        }
    }

    #[test]
    fn a_second_call_replaces_the_capabilities() {
        let model = local_model()
            .with_capabilities(ModelCapabilities::new(Some(true), Some(true)))
            .with_capabilities(ModelCapabilities::new(Some(false), None));
        assert_eq!(answers(&model), (Some(false), None));
    }

    #[test]
    fn a_clone_keeps_the_capabilities() {
        let model =
            local_model().with_capabilities(ModelCapabilities::new(Some(true), Some(false)));
        assert_eq!(answers(&model.clone()), (Some(true), Some(false)));
    }
}
