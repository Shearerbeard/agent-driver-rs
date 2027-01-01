//! Anthropic/Claude provider implementation using the Messages API with SSE streaming.
//!
//! Communicates directly with the Anthropic API (`https://api.anthropic.com/v1/messages`)
//! using `reqwest` + `reqwest_eventsource` for server-sent events. Supports:
//! - Streaming text and thinking deltas
//! - Tool/function calling in Claude's native format
//! - Extended thinking (when configured via [`ThinkingConfig`](crate::config::ThinkingConfig))

use std::future::Future;
use std::pin::Pin;

use reqwest::header::{CONTENT_TYPE, HeaderMap, HeaderValue};
use reqwest_eventsource::EventSource;
use serde::Deserialize;
use serde_json::Value as JsonValue;

use crate::config::{AnthropicConfig, AnthropicModel};
use crate::error::{AuthErrorKind, ProviderError, StreamError, StreamErrorKind};
use crate::streaming::{
    CompletionMetadata, ContentBlockType, StopReason, StreamDelta, StreamEvent, StreamHandle,
    TokenUsage,
};
use crate::tool::ToolFormat;
use crate::types::{
    ContentBlock, ImageSource, ModelId, ToolCallId, ToolName, ToolResultBlock, ToolResultContent,
};

use super::image_validation::{ToolImageHandling, tool_image_handling};
use super::{
    CompletionRequest, ModelInfo, Provider, ProviderCapabilities, ProviderContext, ProviderInfo,
};

const ANTHROPIC_API_URL: &str = "https://api.anthropic.com/v1/messages";
const ANTHROPIC_VERSION: &str = "2023-06-01";

/// Anthropic/Claude provider
pub struct AnthropicProvider {
    config: AnthropicConfig,
    client: reqwest::Client,
    info: ProviderInfo,
    /// Loopback endpoint override used by unit tests.
    #[cfg(test)]
    endpoint: Option<String>,
}

impl AnthropicProvider {
    /// Create a new Anthropic provider
    pub fn new(config: AnthropicConfig) -> Result<Self, ProviderError> {
        config
            .validate()
            .map_err(|e| ProviderError::InvalidRequest {
                provider: super::ProviderKind::Anthropic,
                message: e.to_string(),
            })?;
        let client = reqwest::Client::new();

        let info = ProviderInfo {
            kind: super::ProviderKind::Anthropic,
            name: "Anthropic",
            capabilities: ProviderCapabilities {
                streaming: true,
                tools: true,
                // Depends on the model, which is not tracked here.
                vision: crate::provider::VisionSupport::Supported,
                image_urls: true,
                tool_result_images: true,
                extended_thinking: config.thinking.is_some(),
                max_context_tokens: config.model.context_window(),
            },
        };

        Ok(Self {
            config,
            client,
            info,
            #[cfg(test)]
            endpoint: None,
        })
    }

    /// Point unit-test requests at a loopback fixture endpoint.
    #[cfg(test)]
    fn with_endpoint(mut self, endpoint: impl Into<String>) -> Self {
        self.endpoint = Some(endpoint.into());
        self
    }

    /// Messages API endpoint for this provider.
    fn messages_endpoint(&self) -> &str {
        #[cfg(test)]
        if let Some(endpoint) = self.endpoint.as_deref() {
            return endpoint;
        }
        ANTHROPIC_API_URL
    }

    /// Build the request body for the API
    fn build_request_body(&self, request: &CompletionRequest) -> JsonValue {
        let mut body = serde_json::json!({
            "model": request.model.as_str(),
            "max_tokens": request.config.max_tokens.get(),
            "stream": true,
        });

        // Add system prompt
        if let Some(ref system) = request.system {
            if !system.is_empty() {
                body["system"] = JsonValue::String(system.as_str().to_owned());
            }
        }

        // Add temperature
        if let Some(temp) = request.config.temperature {
            let Some(number) = serde_json::Number::from_f64(temp.get() as f64) else {
                unreachable!("validated Temperature is finite")
            };
            body["temperature"] = JsonValue::Number(number);
        }

        // Add stop sequences
        if !request.config.stop_sequences.is_empty() {
            body["stop_sequences"] = JsonValue::Array(
                request
                    .config
                    .stop_sequences
                    .iter()
                    .map(|s| JsonValue::String(s.clone()))
                    .collect(),
            );
        }

        // Add tools
        if !request.tools.is_empty() {
            body["tools"] = ToolFormat::claude().serialize_tools(&request.tools);
        }

        // Add messages. A message whose blocks all drop in serialization
        // (e.g. an OpenAI encrypted-reasoning-only assistant turn) is
        // omitted: the API rejects empty content arrays.
        let tool_images = tool_image_handling(&self.info, request.config.tool_image_policy);
        let messages: Vec<JsonValue> = request
            .messages
            .iter()
            .filter_map(|msg| self.serialize_message(msg, tool_images))
            .collect();
        body["messages"] = JsonValue::Array(messages);

        // Add extended thinking if configured
        if let Some(ref thinking) = self.config.thinking {
            body["thinking"] = serde_json::json!({
                "type": "enabled",
                "budget_tokens": thinking.budget_tokens()
            });
        }

        body
    }

    /// Serialize a message for the API. Returns `None` when every block
    /// is dropped and the message would serialize to empty content.
    fn serialize_message(
        &self,
        msg: &crate::types::Message,
        tool_images: ToolImageHandling,
    ) -> Option<JsonValue> {
        let role = match msg.role {
            crate::types::Role::User => "user",
            crate::types::Role::Assistant => "assistant",
            crate::types::Role::Tool => "user", // Tool results come as user messages
            crate::types::Role::System => "user", // System should be handled separately
        };

        let content: Vec<JsonValue> = msg
            .content
            .iter()
            .filter_map(|block| match block {
                ContentBlock::Text { text } => Some(serde_json::json!({
                    "type": "text",
                    "text": text
                })),
                ContentBlock::Thinking { text } => Some(serde_json::json!({
                    "type": "thinking",
                    "thinking": text
                })),
                ContentBlock::SignedThinking { text, signature } => Some(serde_json::json!({
                    "type": "thinking",
                    "thinking": text,
                    "signature": signature
                })),
                ContentBlock::RedactedThinking { data } => Some(serde_json::json!({
                    "type": "redacted_thinking",
                    "data": data
                })),
                ContentBlock::ToolUse { id, name, input } => Some(serde_json::json!({
                    "type": "tool_use",
                    "id": id.as_str(),
                    "name": name.as_str(),
                    "input": input
                })),
                // OpenAI Responses replay token: no Anthropic wire
                // equivalent, dropped rather than guessed at.
                ContentBlock::EncryptedReasoning { .. } => None,
                // Opaque Bedrock bytes have no Anthropic wire form.
                ContentBlock::OpaqueReasoning { .. } => None,
                // OpenRouter structured details have no Anthropic wire form.
                ContentBlock::OpenRouterReasoningDetails { .. } => None,
                ContentBlock::Image { source } => Some(image_block(source)),
                ContentBlock::ToolResult {
                    tool_use_id,
                    content,
                    is_error,
                } => Some(serde_json::json!({
                    "type": "tool_result",
                    "tool_use_id": tool_use_id.as_str(),
                    "content": tool_result_content(content, tool_images),
                    "is_error": is_error
                })),
            })
            .collect();

        if content.is_empty() {
            return None;
        }

        Some(serde_json::json!({
            "role": role,
            "content": content
        }))
    }

    /// Build headers for the API request.
    ///
    /// Returns an error if the API key contains characters invalid for HTTP headers
    /// (e.g. non-visible ASCII). This fails loudly rather than silently sending
    /// an empty auth header.
    fn build_headers(&self) -> Result<HeaderMap, ProviderError> {
        let mut headers = HeaderMap::new();
        headers.insert(CONTENT_TYPE, HeaderValue::from_static("application/json"));
        headers.insert(
            "x-api-key",
            HeaderValue::from_str(self.config.api_key.as_str()).map_err(|_| {
                ProviderError::Auth {
                    provider: super::ProviderKind::Anthropic,
                    kind: AuthErrorKind::InvalidApiKey,
                    message: "ANTHROPIC_API_KEY contains invalid header characters".to_owned(),
                }
            })?,
        );
        headers.insert(
            "anthropic-version",
            HeaderValue::from_static(ANTHROPIC_VERSION),
        );
        Ok(headers)
    }
}

/// An image as an Anthropic content block.
fn image_block(source: &ImageSource) -> JsonValue {
    let source = match source {
        ImageSource::Base64 { media_type, data } => serde_json::json!({
            "type": "base64",
            "media_type": media_type.as_mime(),
            "data": data.as_str()
        }),
        ImageSource::Url { url } => serde_json::json!({
            "type": "url",
            "url": url.as_str()
        }),
    };
    serde_json::json!({ "type": "image", "source": source })
}

/// Tool result content: a plain string, or text and image blocks when the
/// result holds images that are sent natively.
fn tool_result_content(content: &ToolResultContent, tool_images: ToolImageHandling) -> JsonValue {
    match content {
        ToolResultContent::Blocks(blocks)
            if tool_images == ToolImageHandling::Native && content.has_images() =>
        {
            blocks
                .iter()
                .filter_map(|block| match block {
                    // The API rejects an empty or whitespace-only text block.
                    ToolResultBlock::Text { text } if text.trim().is_empty() => None,
                    ToolResultBlock::Text { text } => {
                        Some(serde_json::json!({ "type": "text", "text": text }))
                    }
                    ToolResultBlock::Image { source } => Some(image_block(source)),
                })
                .collect()
        }
        ToolResultContent::Text(_) | ToolResultContent::Blocks(_) => {
            JsonValue::String(content.summary().into_owned())
        }
    }
}

impl Provider for AnthropicProvider {
    fn info(&self) -> &ProviderInfo {
        &self.info
    }

    fn complete_stream(
        &self,
        request: CompletionRequest,
        ctx: ProviderContext,
    ) -> Pin<Box<dyn Future<Output = Result<StreamHandle, ProviderError>> + Send + '_>> {
        Box::pin(async move {
            crate::provider::validate_image_content(
                &self.info,
                &request.messages,
                request.config.tool_image_policy,
            )?;
            let Ok(request_model) = request.model.as_str().parse::<AnthropicModel>();
            request_model
                .validate_request_options(
                    request.config.max_tokens,
                    request.config.temperature,
                    self.config.thinking.as_ref(),
                )
                .map_err(|e| ProviderError::InvalidRequest {
                    provider: super::ProviderKind::Anthropic,
                    message: e.to_string(),
                })?;
            let body = self.build_request_body(&request);
            let headers = self.build_headers()?;

            let request_builder = self
                .client
                .post(self.messages_endpoint())
                .headers(headers)
                .json(&body);

            let event_source = EventSource::new(request_builder).map_err(|e| {
                ProviderError::Stream(StreamError::ConnectionLost {
                    kind: StreamErrorKind::ConnectionDropped,
                    message: e.to_string(),
                })
            })?;

            let stream = create_anthropic_stream(event_source, ctx.cancellation.clone());

            Ok(StreamHandle::new(
                Box::pin(stream),
                ctx.cancellation,
                ctx.correlation_id,
            ))
        })
    }

    fn list_models(
        &self,
        _ctx: ProviderContext,
    ) -> Pin<Box<dyn Future<Output = Result<Vec<ModelInfo>, ProviderError>> + Send + '_>> {
        #[allow(
            clippy::expect_used,
            reason = "listed Anthropic model IDs are hardcoded valid constants"
        )]
        Box::pin(async move {
            // All model IDs below are hardcoded valid strings
            let model = |id: &str, name: &str| ModelInfo {
                id: ModelId::new(id).expect("hardcoded valid model ID"),
                name: name.to_owned(),
                context_window: Some(1_000_000),
            };
            Ok(vec![
                model("claude-fable-5-2", "Claude Fable 5.2"),
                model("claude-opus-5-5", "Claude Opus 5.5"),
                model("claude-sonnet-5-5", "Claude Sonnet 5.5"),
                model("claude-haiku-5-5", "Claude Haiku 5.5"),
            ])
        })
    }
}

/// Create a stream from Anthropic SSE events.
///
/// Uses the shared [`buffered_sse_stream`](super::stream_adapter::buffered_sse_stream)
/// adapter with Anthropic-specific event parsing. Anthropic doesn't use a done
/// marker — the stream terminates when the `EventSource` closes.
fn create_anthropic_stream(
    event_source: EventSource,
    cancellation: tokio_util::sync::CancellationToken,
) -> impl futures::Stream<Item = Result<StreamEvent, StreamError>> {
    super::stream_adapter::buffered_sse_stream(
        event_source,
        cancellation,
        StreamState::default(),
        None,  // Anthropic has no done marker
        false, // A closed stream is an error for Anthropic.
        parse_anthropic_event,
        |_state| Vec::new(), // No done marker: no final events
    )
}

/// State for tracking stream parsing
#[derive(Default)]
struct StreamState {
    current_block_index: usize,
    current_block_type: Option<ContentBlockType>,
    /// Tool call ID per block index, carried from ContentBlockStart to
    /// subsequent ContentBlockDelta events so that `input_json_delta`
    /// can reference the correct `ToolCallId` instead of using an empty string.
    tool_call_ids: std::collections::HashMap<usize, String>,
    /// Input token count from `message_start`. `message_delta` usually
    /// carries only the output count, so the final usage reuses this.
    input_tokens: u32,
}

/// Parse an Anthropic SSE event
fn parse_anthropic_event(
    data: &str,
    state: &mut StreamState,
) -> Option<Result<Vec<StreamEvent>, StreamError>> {
    let parsed: AnthropicStreamEvent = match serde_json::from_str(data) {
        Ok(event) => event,
        Err(e) => {
            tracing::warn!(data = %data, error = %e, "Failed to parse Anthropic SSE event");
            return None;
        }
    };

    let events = match parsed {
        AnthropicStreamEvent::MessageStart { message } => {
            if let Some(input_tokens) = message.usage.as_ref().and_then(|u| u.input_tokens) {
                state.input_tokens = input_tokens;
            }
            vec![StreamEvent::Started {
                metadata: CompletionMetadata {
                    model: ModelId::new(message.model).ok(),
                    stop_reason: None,
                    usage: message.usage.map(|u| TokenUsage {
                        input_tokens: u.input_tokens.unwrap_or_default(),
                        output_tokens: u.output_tokens.unwrap_or_default(),
                    }),
                },
            }]
        }
        AnthropicStreamEvent::ContentBlockStart {
            index,
            content_block,
        } => {
            state.current_block_index = index;
            let block_type = match content_block.r#type.as_str() {
                "text" => ContentBlockType::Text,
                "thinking" | "redacted_thinking" => ContentBlockType::Thinking,
                "tool_use" => ContentBlockType::ToolUse,
                _ => ContentBlockType::Text,
            };
            state.current_block_type = Some(block_type);

            let mut events = vec![StreamEvent::ContentBlockStart { index, block_type }];

            // For tool_use, store the ID and emit the start delta
            if block_type == ContentBlockType::ToolUse {
                if let (Some(id), Some(name)) = (content_block.id, content_block.name) {
                    let name = match ToolName::new(name) {
                        Ok(name) => name,
                        Err(e) => {
                            return Some(Err(StreamError::Deserialize {
                                message: format!("invalid Anthropic tool name: {e}"),
                                raw_data: Some(data.to_owned()),
                            }));
                        }
                    };
                    state.tool_call_ids.insert(index, id.clone());
                    events.push(StreamEvent::Delta(StreamDelta::ToolUseStart {
                        id: ToolCallId::new(id),
                        name,
                    }));
                }
            }

            // Redacted thinking arrives whole on the block start, not as a
            // delta. The payload is opaque and replayed unchanged.
            if content_block.r#type == "redacted_thinking" {
                let Some(payload) = content_block.data else {
                    return Some(Err(StreamError::Deserialize {
                        message: "Anthropic redacted_thinking block has no data".to_owned(),
                        raw_data: Some(data.to_owned()),
                    }));
                };
                events.push(StreamEvent::Delta(StreamDelta::RedactedThinkingDelta {
                    data: payload,
                }));
            }

            events
        }
        AnthropicStreamEvent::ContentBlockDelta { index, delta } => {
            match delta.r#type.as_str() {
                "text_delta" => {
                    if let Some(text) = delta.text {
                        vec![StreamEvent::Delta(StreamDelta::TextDelta { text })]
                    } else {
                        vec![]
                    }
                }
                "thinking_delta" => {
                    if let Some(thinking) = delta.thinking {
                        vec![StreamEvent::Delta(StreamDelta::ThinkingDelta { thinking })]
                    } else {
                        vec![]
                    }
                }
                "input_json_delta" => {
                    if let Some(partial_json) = delta.partial_json {
                        // Look up the tool call ID stored from the preceding
                        // ContentBlockStart event for this block index.
                        let Some(id) = state.tool_call_ids.get(&index).map(ToolCallId::new) else {
                            return Some(Err(StreamError::Deserialize {
                                message: format!(
                                    "Anthropic tool input delta for unknown block index {index}"
                                ),
                                raw_data: Some(data.to_owned()),
                            }));
                        };
                        vec![StreamEvent::Delta(StreamDelta::ToolInputDelta {
                            id,
                            partial_json,
                        })]
                    } else {
                        vec![]
                    }
                }
                "signature_delta" => {
                    if let Some(signature) = delta.signature {
                        vec![StreamEvent::Delta(StreamDelta::SignatureDelta {
                            signature,
                        })]
                    } else {
                        vec![]
                    }
                }
                _ => vec![],
            }
        }
        AnthropicStreamEvent::ContentBlockStop { index } => {
            let _block_type = state
                .current_block_type
                .take()
                .unwrap_or(ContentBlockType::Text);
            // Clean up stored tool call ID for this block index
            state.tool_call_ids.remove(&index);
            vec![StreamEvent::ContentBlockStop { index }]
        }
        AnthropicStreamEvent::MessageDelta { delta, usage } => {
            let stop_reason = delta.stop_reason.and_then(|r| match r.as_str() {
                "end_turn" => Some(StopReason::EndTurn),
                "max_tokens" => Some(StopReason::MaxTokens),
                "tool_use" => Some(StopReason::ToolUse),
                "stop_sequence" => Some(StopReason::StopSequence),
                _ => None,
            });
            vec![StreamEvent::Completed {
                metadata: CompletionMetadata {
                    model: None,
                    stop_reason,
                    usage: usage.map(|u| TokenUsage {
                        // Absent, null or zero all mean "see message_start".
                        input_tokens: u.input_tokens.unwrap_or(0).max(state.input_tokens),
                        output_tokens: u.output_tokens.unwrap_or_default(),
                    }),
                },
            }]
        }
        AnthropicStreamEvent::MessageStop => {
            vec![]
        }
        AnthropicStreamEvent::Ping => vec![],
        AnthropicStreamEvent::Error { error } => {
            let message = match (&error.error_type, &error.message) {
                (Some(t), Some(m)) => format!("{t}: {m}"),
                (None, Some(m)) => m.clone(),
                (Some(t), None) => t.clone(),
                (None, None) => "Unknown error".into(),
            };
            return Some(Err(StreamError::ConnectionLost {
                kind: StreamErrorKind::ProviderError,
                message,
            }));
        }
    };

    if events.is_empty() {
        None
    } else {
        Some(Ok(events))
    }
}

// Anthropic streaming event types

#[derive(Debug, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum AnthropicStreamEvent {
    MessageStart {
        message: MessageStartData,
    },
    ContentBlockStart {
        index: usize,
        content_block: ContentBlockData,
    },
    ContentBlockDelta {
        index: usize,
        delta: DeltaData,
    },
    ContentBlockStop {
        index: usize,
    },
    MessageDelta {
        delta: MessageDeltaData,
        usage: Option<UsageData>,
    },
    MessageStop,
    Ping,
    Error {
        error: ErrorData,
    },
}

#[derive(Debug, Deserialize)]
struct MessageStartData {
    model: String,
    usage: Option<UsageData>,
}

#[derive(Debug, Deserialize)]
struct ContentBlockData {
    r#type: String,
    id: Option<String>,
    name: Option<String>,
    data: Option<String>,
}

#[derive(Debug, Deserialize)]
struct DeltaData {
    r#type: String,
    text: Option<String>,
    thinking: Option<String>,
    partial_json: Option<String>,
    signature: Option<String>,
}

#[derive(Debug, Deserialize)]
struct MessageDeltaData {
    stop_reason: Option<String>,
}

#[derive(Debug, Deserialize)]
struct UsageData {
    /// Absent or `null` in `message_delta` unless the count changed.
    #[serde(default)]
    input_tokens: Option<u32>,
    #[serde(default)]
    output_tokens: Option<u32>,
}

#[derive(Debug, Deserialize)]
struct ErrorData {
    #[serde(rename = "type")]
    error_type: Option<String>,
    message: Option<String>,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture_provider() -> AnthropicProvider {
        let config: AnthropicConfig = serde_json::from_value(serde_json::json!({
            "api_key": "offline-fixture",
            "model": "claude-sonnet-4",
            "max_tokens": 100
        }))
        .unwrap();
        AnthropicProvider::new(config).unwrap()
    }

    fn request_messages(messages: Vec<crate::types::Message>) -> JsonValue {
        let request = CompletionRequest::new(ModelId::new("claude-sonnet-4").unwrap(), messages);
        fixture_provider().build_request_body(&request)["messages"].take()
    }

    #[test]
    fn image_capabilities() {
        let capabilities = fixture_provider().info().capabilities.clone();
        assert_eq!(
            capabilities.vision,
            crate::provider::VisionSupport::Supported
        );
        assert!(capabilities.image_urls);
        assert!(capabilities.tool_result_images);
    }

    #[tokio::test]
    async fn complete_stream_validates_image_content() {
        crate::provider::image_validation::assert_provider_rejects_misplaced_image(
            &fixture_provider(),
        )
        .await;
    }

    #[test]
    fn user_images_are_sent_as_image_blocks() {
        use crate::types::{ImageMediaType, Message, Role};

        let inline = ImageSource::from_bytes(ImageMediaType::Jpeg, b"hello").unwrap();
        let remote = ImageSource::url("https://example.com/a.png?sig=1").unwrap();
        let messages = request_messages(vec![
            Message::new(
                Role::User,
                vec![
                    ContentBlock::text("what is this?"),
                    ContentBlock::image(inline),
                ],
            ),
            // An image-only message is still sent.
            Message::new(Role::User, vec![ContentBlock::image(remote)]),
        ]);

        assert_eq!(
            messages,
            serde_json::json!([
                {"role": "user", "content": [
                    {"type": "text", "text": "what is this?"},
                    {"type": "image", "source": {
                        "type": "base64", "media_type": "image/jpeg", "data": "aGVsbG8="
                    }}
                ]},
                {"role": "user", "content": [
                    {"type": "image", "source": {
                        "type": "url", "url": "https://example.com/a.png?sig=1"
                    }}
                ]}
            ])
        );
    }

    #[test]
    fn empty_text_next_to_a_tool_result_image_is_left_out() {
        use crate::types::{ImageMediaType, Message};

        let source = ImageSource::from_bytes(ImageMediaType::Png, b"hello").unwrap();
        let messages = request_messages(vec![Message::tool_result(
            ToolCallId::new("call_1"),
            vec![
                ToolResultBlock::Text {
                    text: String::new(),
                },
                ToolResultBlock::Image { source },
            ],
            false,
        )]);

        let content = messages[0]["content"][0]["content"].as_array().unwrap();
        assert_eq!(content.len(), 1);
        assert_eq!(content[0]["type"], "image");
    }

    #[test]
    fn tool_result_images_are_sent_inside_the_tool_result() {
        use crate::types::{ImageMediaType, Message};

        let source = ImageSource::from_bytes(ImageMediaType::Png, b"hello").unwrap();
        let messages = request_messages(vec![
            Message::tool_result(
                ToolCallId::new("call_1"),
                vec![
                    ToolResultBlock::Text {
                        text: "screenshot".to_owned(),
                    },
                    ToolResultBlock::Image { source },
                ],
                false,
            ),
            // Blocks without an image stay a plain string.
            Message::tool_result(
                ToolCallId::new("call_2"),
                vec![
                    ToolResultBlock::Text {
                        text: "a".to_owned(),
                    },
                    ToolResultBlock::Text {
                        text: "b".to_owned(),
                    },
                ],
                false,
            ),
        ]);

        assert_eq!(
            messages[0]["content"][0]["content"],
            serde_json::json!([
                {"type": "text", "text": "screenshot"},
                {"type": "image", "source": {
                    "type": "base64", "media_type": "image/png", "data": "aGVsbG8="
                }}
            ])
        );
        assert_eq!(messages[1]["content"][0]["content"], "a\nb");
    }

    #[test]
    fn parse_message_start() {
        let data = r#"{"type":"message_start","message":{"id":"msg_123","type":"message","role":"assistant","model":"claude-sonnet-4-20250514","content":[],"stop_reason":null,"stop_sequence":null,"usage":{"input_tokens":100,"output_tokens":0}}}"#;

        let mut state = StreamState::default();
        let result = parse_anthropic_event(data, &mut state);

        let events = result.unwrap().unwrap();
        assert!(!events.is_empty());
        assert!(matches!(events[0], StreamEvent::Started { .. }));
    }

    #[test]
    fn parse_text_delta() {
        let data = r#"{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Hello"}}"#;

        let mut state = StreamState::default();
        let result = parse_anthropic_event(data, &mut state);

        let events = result.unwrap().unwrap();
        assert!(!events.is_empty());
        assert!(matches!(
            &events[0],
            StreamEvent::Delta(StreamDelta::TextDelta { text }) if text == "Hello"
        ));
    }

    #[test]
    fn parse_tool_use_content_block_start() {
        let data = r#"{"type":"content_block_start","index":1,"content_block":{"type":"tool_use","id":"toolu_01abc","name":"read_file"}}"#;
        let mut state = StreamState::default();
        let result = parse_anthropic_event(data, &mut state);

        let events = result.unwrap().unwrap();
        assert_eq!(events.len(), 2);
        assert!(matches!(
            events[0],
            StreamEvent::ContentBlockStart {
                index: 1,
                block_type: ContentBlockType::ToolUse
            }
        ));
        assert!(matches!(
            &events[1],
            StreamEvent::Delta(StreamDelta::ToolUseStart { id, name })
                if id.as_str() == "toolu_01abc" && name.as_str() == "read_file"
        ));
        // State should track the tool call ID for subsequent input deltas
        assert_eq!(state.tool_call_ids.get(&1).unwrap(), "toolu_01abc");
    }

    #[test]
    fn parse_tool_input_json_delta() {
        let data = r#"{"type":"content_block_delta","index":1,"delta":{"type":"input_json_delta","partial_json":"partial"}}"#;
        let mut state = StreamState::default();
        state.tool_call_ids.insert(1, "toolu_01abc".to_owned());

        let result = parse_anthropic_event(data, &mut state);
        let events = result.unwrap().unwrap();
        assert_eq!(events.len(), 1);
        assert!(matches!(
            &events[0],
            StreamEvent::Delta(StreamDelta::ToolInputDelta { id, partial_json })
                if id.as_str() == "toolu_01abc" && partial_json == "partial"
        ));
    }

    #[test]
    fn parse_thinking_delta() {
        let data = r#"{"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"Let me think..."}}"#;
        let mut state = StreamState::default();
        let result = parse_anthropic_event(data, &mut state);

        let events = result.unwrap().unwrap();
        assert!(matches!(
            &events[0],
            StreamEvent::Delta(StreamDelta::ThinkingDelta { thinking })
                if thinking == "Let me think..."
        ));
    }

    #[test]
    fn parse_signature_delta() {
        let data = r#"{"type":"content_block_delta","index":0,"delta":{"type":"signature_delta","signature":"sig_abc123"}}"#;
        let mut state = StreamState::default();
        let result = parse_anthropic_event(data, &mut state);

        let events = result.unwrap().unwrap();
        assert!(matches!(
            &events[0],
            StreamEvent::Delta(StreamDelta::SignatureDelta { signature })
                if signature == "sig_abc123"
        ));
    }

    #[test]
    fn parse_error_event() {
        let data = r#"{"type":"error","error":{"type":"overloaded_error","message":"Overloaded"}}"#;
        let mut state = StreamState::default();
        let result = parse_anthropic_event(data, &mut state);

        assert!(matches!(
            result.unwrap(),
            Err(StreamError::ConnectionLost { message: ref msg, .. }) if msg == "overloaded_error: Overloaded"
        ));
    }

    #[test]
    fn parse_message_delta_with_tool_use_stop_reason() {
        let data = r#"{"type":"message_delta","delta":{"stop_reason":"tool_use"},"usage":{"output_tokens":42}}"#;
        let mut state = StreamState::default();
        let result = parse_anthropic_event(data, &mut state);

        let events = result.unwrap().unwrap();
        assert!(matches!(
            &events[0],
            StreamEvent::Completed { metadata }
                if metadata.stop_reason == Some(StopReason::ToolUse)
                && metadata.usage.map(|u| u.output_tokens) == Some(42)
        ));
    }

    #[test]
    fn final_usage_keeps_the_input_tokens_from_message_start() {
        let start = r#"{"type":"message_start","message":{"id":"msg_123","type":"message","role":"assistant","model":"claude-sonnet-5-5","content":[],"stop_reason":null,"stop_sequence":null,"usage":{"input_tokens":100,"output_tokens":1}}}"#;
        let delta = r#"{"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":42}}"#;
        let mut state = StreamState::default();
        parse_anthropic_event(start, &mut state).unwrap().unwrap();

        let events = parse_anthropic_event(delta, &mut state).unwrap().unwrap();
        let StreamEvent::Completed { metadata } = &events[0] else {
            panic!("expected a completed event");
        };
        let usage = metadata.usage.unwrap();
        assert_eq!((usage.input_tokens, usage.output_tokens), (100, 42));
    }

    #[test]
    fn null_usage_counts_in_message_delta_do_not_break_the_stream() {
        let delta = r#"{"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"input_tokens":null,"output_tokens":42}}"#;
        let mut state = StreamState {
            input_tokens: 100,
            ..StreamState::default()
        };

        let events = parse_anthropic_event(delta, &mut state).unwrap().unwrap();
        let StreamEvent::Completed { metadata } = &events[0] else {
            panic!("expected a completed event");
        };
        let usage = metadata.usage.unwrap();
        assert_eq!((usage.input_tokens, usage.output_tokens), (100, 42));
    }

    #[test]
    fn parse_content_block_stop_cleans_tool_id() {
        let data = r#"{"type":"content_block_stop","index":1}"#;
        let mut state = StreamState::default();
        state.tool_call_ids.insert(1, "toolu_01abc".to_owned());
        state.current_block_type = Some(ContentBlockType::ToolUse);

        let result = parse_anthropic_event(data, &mut state);
        let events = result.unwrap().unwrap();
        assert!(matches!(
            events[0],
            StreamEvent::ContentBlockStop { index: 1 }
        ));
        assert!(!state.tool_call_ids.contains_key(&1));
    }

    #[test]
    fn parse_malformed_json_returns_none() {
        let mut state = StreamState::default();
        assert!(parse_anthropic_event("not json", &mut state).is_none());
    }

    #[tokio::test]
    async fn clean_stream_close_stays_a_connection_error() {
        use crate::provider::stream_adapter::test_support::serve_sse;
        use crate::types::CorrelationId;
        use tokio_util::sync::CancellationToken;

        let url = serve_sse(String::new()).await;
        let request = reqwest::Client::new()
            .post(url)
            .header(reqwest::header::CONTENT_TYPE, "application/json")
            .body("{}");
        let event_source = EventSource::new(request).expect("fixture event source must build");
        let stream = create_anthropic_stream(event_source, CancellationToken::new());
        let result = StreamHandle::new(
            Box::pin(stream),
            CancellationToken::new(),
            CorrelationId::generate(),
        )
        .collect()
        .await;

        assert!(
            matches!(
                result,
                Err(StreamError::ConnectionLost { ref message, .. })
                    if message == "Stream ended"
            ),
            "a closed Anthropic stream must stay an error, got: {result:?}",
        );
    }

    #[tokio::test]
    async fn http_error_status_reports_the_response_body() {
        use crate::provider::stream_adapter::test_support::serve_response;
        use crate::types::CorrelationId;
        use tokio_util::sync::CancellationToken;

        let body = r#"{"type":"error","error":{"type":"invalid_request_error","message":"prompt is too long"}}"#;
        let url = serve_response("400 Bad Request", "application/json", body.to_owned()).await;
        let request = reqwest::Client::new()
            .post(url)
            .header(reqwest::header::CONTENT_TYPE, "application/json")
            .body("{}");
        let event_source = EventSource::new(request).expect("fixture event source must build");
        let stream = create_anthropic_stream(event_source, CancellationToken::new());
        let error = StreamHandle::new(
            Box::pin(stream),
            CancellationToken::new(),
            CorrelationId::generate(),
        )
        .collect()
        .await
        .unwrap_err();

        let StreamError::ConnectionLost { message, .. } = &error else {
            panic!("expected a connection error, got: {error:?}");
        };
        assert_eq!(
            message,
            &format!("Invalid status code: 400 Bad Request: {body}")
        );
        assert!(crate::error::is_context_window_message(message));
    }

    #[tokio::test]
    async fn http_error_redacts_echoed_image_payloads_in_error_and_observer() {
        use std::sync::{Arc, Mutex};

        use crate::agent::{AgentEvent, AgentLoop, AgentObserver};
        use crate::provider::stream_adapter::test_support::serve_response;
        use crate::session::SessionBuilder;

        struct RecordingObserver(Arc<Mutex<Vec<String>>>);
        #[async_trait::async_trait]
        impl AgentObserver for RecordingObserver {
            async fn on_event(&self, event: &AgentEvent) {
                self.0.lock().unwrap().push(format!("{event:?}"));
            }
        }

        let sentinel = "U0VOU0lORUw=";
        let secret = "SignedCredSecret99";

        for (label, body) in [
            (
                "native_base64_and_url",
                format!(
                    r#"{{"type":"error","error":{{"type":"invalid_request_error","message":"prompt is too long for https://user:pw@img.example.com/a.png?sig={secret}","source":{{"type":"base64","media_type":"image/png","data":"{sentinel}"}}}}}}"#
                ),
            ),
            (
                "escaped_data_url",
                format!(
                    r#"{{"type":"error","error":{{"type":"invalid_request_error","message":"prompt is too long: data:image\/png;base64,{sentinel} and https:\/\/img.example.com\/a.png?sig={secret}"}}}}"#
                ),
            ),
        ] {
            let endpoint = serve_response("400 Bad Request", "application/json", body).await;
            let config: AnthropicConfig = serde_json::from_value(serde_json::json!({
                "api_key": "offline-test-key",
                "model": "claude-sonnet-5-5",
                "max_tokens": 1024
            }))
            .unwrap();
            let provider = AnthropicProvider::new(config)
                .unwrap()
                .with_endpoint(endpoint);
            let session = SessionBuilder::new()
                .with_provider(provider)
                .model(ModelId::new("claude-sonnet-5-5").unwrap())
                .build()
                .await
                .unwrap();

            let observed = Arc::new(Mutex::new(Vec::new()));
            let err = AgentLoop::new(&session)
                .with_observer(RecordingObserver(Arc::clone(&observed)))
                .run("hello")
                .await
                .unwrap_err();

            let rendered = err.to_string();
            assert!(
                rendered.contains("400 Bad Request"),
                "{label}: status must be preserved: {rendered}"
            );
            assert!(
                err.is_context_overflow(),
                "{label}: context-overflow classification must be preserved: {rendered}"
            );
            assert!(
                !rendered.contains(sentinel) && !rendered.contains(secret),
                "{label}: sensitive payload leaked in error: {rendered}"
            );
            assert!(
                rendered.contains("[redacted image data]"),
                "{label}: expected image redaction marker: {rendered}"
            );

            let events = observed.lock().unwrap().join("\n");
            assert!(
                !events.contains(sentinel) && !events.contains(secret),
                "{label}: sensitive payload leaked in observer events: {events}"
            );
        }
    }

    #[tokio::test]
    async fn complete_stream_rejects_request_temperature_override_on_sonnet_5_5() {
        use crate::provider::CompletionConfig;
        use crate::types::{CorrelationId, Message, Temperature};
        use tokio_util::sync::CancellationToken;
        use tokio_util::task::TaskTracker;

        let config: AnthropicConfig = serde_json::from_value(serde_json::json!({
            "api_key": "offline-test-key",
            "model": "claude-sonnet-5-5",
            "max_tokens": 1024
        }))
        .unwrap();
        // Port 9 (discard) is never contacted: validation rejects before transport.
        let provider = AnthropicProvider::new(config)
            .unwrap()
            .with_endpoint("http://127.0.0.1:9");

        let mut request = CompletionRequest::new(
            ModelId::new("claude-sonnet-5-5").unwrap(),
            vec![Message::user("hi")],
        );
        request.config =
            CompletionConfig::default().with_temperature(Temperature::new(0.7).unwrap());

        let ctx = ProviderContext::new(
            CorrelationId::generate(),
            CancellationToken::new(),
            TaskTracker::new(),
        );
        let err = provider.complete_stream(request, ctx).await.err().unwrap();
        assert!(
            matches!(err, ProviderError::InvalidRequest { .. }),
            "expected InvalidRequest before transport, got {err:?}"
        );
        assert!(err.to_string().contains("claude-sonnet-5-5"), "{err}");

        // Temperature-free default still builds a request body without a temperature key.
        let default_req = CompletionRequest::new(
            ModelId::new("claude-sonnet-5-5").unwrap(),
            vec![Message::user("hi")],
        );
        let body = provider.build_request_body(&default_req);
        assert!(body.get("temperature").is_none());
    }

    #[tokio::test]
    async fn complete_stream_rejects_configured_thinking_budget_on_incompatible_request() {
        use crate::types::{CorrelationId, MaxTokens, Message};
        use tokio_util::sync::CancellationToken;
        use tokio_util::task::TaskTracker;

        // Valid config: Claude 4 model with an explicit thinking budget.
        let config: AnthropicConfig = serde_json::from_value(serde_json::json!({
            "api_key": "offline-test-key",
            "model": "claude-sonnet-4-5-20250929",
            "max_tokens": 4096,
            "thinking": { "budget_tokens": 1024 }
        }))
        .unwrap();
        // Port 9 (discard) is never contacted: validation rejects before transport.
        let provider = AnthropicProvider::new(config)
            .unwrap()
            .with_endpoint("http://127.0.0.1:9");

        let make_ctx = || {
            ProviderContext::new(
                CorrelationId::generate(),
                CancellationToken::new(),
                TaskTracker::new(),
            )
        };

        // Per-request model override to Sonnet 5.5 must be rejected before sending
        // the provider's thinking budget.
        let sonnet_5_5_req = CompletionRequest::new(
            ModelId::new("claude-sonnet-5-5").unwrap(),
            vec![Message::user("hi")],
        );
        let err = provider
            .complete_stream(sonnet_5_5_req, make_ctx())
            .await
            .err()
            .unwrap();
        assert!(
            matches!(err, ProviderError::InvalidRequest { .. }),
            "expected InvalidRequest before transport, got {err:?}"
        );
        assert!(err.to_string().contains("claude-sonnet-5-5"), "{err}");
        assert!(err.to_string().contains("thinking"), "{err}");

        // Per-request max_tokens override <= thinking.budget_tokens must also be
        // rejected before transport even on the Claude 4 model.
        let mut small_max_tokens_req = CompletionRequest::new(
            ModelId::new("claude-sonnet-4-5-20250929").unwrap(),
            vec![Message::user("hi")],
        );
        small_max_tokens_req.config.max_tokens = MaxTokens::new(1024).unwrap();
        let err = provider
            .complete_stream(small_max_tokens_req, make_ctx())
            .await
            .err()
            .unwrap();
        assert!(
            matches!(err, ProviderError::InvalidRequest { .. }),
            "expected InvalidRequest before transport, got {err:?}"
        );
        assert!(err.to_string().contains("max_tokens"), "{err}");

        // Valid Claude 4 request with max_tokens > budget_tokens still succeeds.
        let sse = concat!(
            "event: message_start\n",
            "data: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_1\",\"type\":\"message\",\"role\":\"assistant\",\"content\":[],\"model\":\"claude-sonnet-4-5-20250929\",\"stop_reason\":null,\"usage\":{\"input_tokens\":10,\"output_tokens\":0}}}\n\n",
            "event: content_block_start\n",
            "data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n",
            "event: content_block_delta\n",
            "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"ok\"}}\n\n",
            "event: content_block_stop\n",
            "data: {\"type\":\"content_block_stop\",\"index\":0}\n\n",
            "event: message_delta\n",
            "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":2}}\n\n",
            "event: message_stop\n",
            "data: {\"type\":\"message_stop\"}\n\n",
        );
        let endpoint =
            crate::provider::stream_adapter::test_support::serve_sse(sse.to_owned()).await;
        let ok_provider = AnthropicProvider::new(
            serde_json::from_value(serde_json::json!({
                "api_key": "offline-test-key",
                "model": "claude-sonnet-4-5-20250929",
                "max_tokens": 4096,
                "thinking": { "budget_tokens": 1024 }
            }))
            .unwrap(),
        )
        .unwrap()
        .with_endpoint(endpoint);
        let mut valid_req = CompletionRequest::new(
            ModelId::new("claude-sonnet-4-5-20250929").unwrap(),
            vec![Message::user("hi")],
        );
        valid_req.config.max_tokens = MaxTokens::new(4096).unwrap();
        let response = ok_provider
            .complete_stream(valid_req, make_ctx())
            .await
            .unwrap()
            .collect()
            .await
            .unwrap();
        assert_eq!(response.text(), "ok");
    }
}

#[cfg(test)]
mod replay_tests;
