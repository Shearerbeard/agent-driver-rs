//! OpenRouter provider implementation
//!
//! OpenRouter provides access to multiple LLM providers through a unified API.
//! Uses OpenAI-compatible format with SSE streaming.

use std::future::Future;
use std::pin::Pin;

use reqwest::header::{AUTHORIZATION, CONTENT_TYPE, HeaderMap, HeaderValue};
use reqwest_eventsource::EventSource;
use serde::Deserialize;
use serde_json::Value as JsonValue;

use crate::config::OpenRouterConfig;
use crate::error::{AuthErrorKind, ProviderError, StreamError, StreamErrorKind};
use crate::provider::image_validation::tool_image_handling;
use crate::provider::ordered_runs::OrderedRuns;
use crate::provider::tool_image_hoist::{CallIdLabels, tool_images_for_text_only_tools};
use crate::streaming::{CompletionMetadata, StopReason, StreamEvent, StreamHandle, TokenUsage};
use crate::tool::ToolFormat;
use crate::types::{ContentBlock, ModelId, ToolName};

use super::{
    CompletionRequest, ModelInfo, Provider, ProviderCapabilities, ProviderContext, ProviderInfo,
};

const OPENROUTER_API_URL: &str = "https://openrouter.ai/api/v1/chat/completions";

/// OpenRouter provider
pub struct OpenRouterProvider {
    config: OpenRouterConfig,
    client: reqwest::Client,
    info: ProviderInfo,
}

impl OpenRouterProvider {
    /// Create a new OpenRouter provider
    pub fn new(config: OpenRouterConfig) -> Result<Self, ProviderError> {
        let client = reqwest::Client::new();

        let info = ProviderInfo {
            kind: super::ProviderKind::OpenRouter,
            name: "OpenRouter",
            capabilities: ProviderCapabilities {
                streaming: true,
                tools: true,
                // Depends on the routed model, which is not tracked here.
                vision: crate::provider::VisionSupport::Supported,
                image_urls: true,
                // Some upstream models may accept images in tool messages,
                // but that cannot be assumed.
                tool_result_images: false,
                extended_thinking: false,
                max_context_tokens: None, // Varies by model
            },
        };

        Ok(Self {
            config,
            client,
            info,
        })
    }

    /// Build the request body for the API (OpenAI-compatible format)
    fn build_request_body(&self, request: &CompletionRequest) -> JsonValue {
        let mut body = serde_json::json!({
            "model": request.model.as_str(),
            "max_tokens": request.config.max_tokens.get(),
            "stream": true,
        });

        // Add temperature
        if let Some(temp) = request.config.temperature {
            // Fallback to 1.0 if f32->f64 produces NaN/Inf (shouldn't happen for
            // validated Temperature values in [0.0, 2.0], but from_f64 returns None for those).
            body["temperature"] = JsonValue::Number(
                serde_json::Number::from_f64(temp.get() as f64).unwrap_or_else(|| 1.into()),
            );
        }

        // Add stop sequences
        if !request.config.stop_sequences.is_empty() {
            body["stop"] = JsonValue::Array(
                request
                    .config
                    .stop_sequences
                    .iter()
                    .map(|s| JsonValue::String(s.clone()))
                    .collect(),
            );
        }

        // Add tools (OpenAI function format)
        if !request.tools.is_empty() {
            body["tools"] = ToolFormat::openai().serialize_tools(&request.tools);
            body["tool_choice"] = serde_json::json!("auto");
        }

        // Add provider preferences if configured
        if let Some(ref prefs) = self.config.provider_preferences {
            let mut provider_obj = serde_json::json!({});
            if !prefs.allow.is_empty() {
                provider_obj["allow"] = JsonValue::Array(
                    prefs
                        .allow
                        .iter()
                        .map(|s| JsonValue::String(s.clone()))
                        .collect(),
                );
            }
            if !prefs.deny.is_empty() {
                provider_obj["deny"] = JsonValue::Array(
                    prefs
                        .deny
                        .iter()
                        .map(|s| JsonValue::String(s.clone()))
                        .collect(),
                );
            }
            if prefs.require_primary {
                provider_obj["require_primary"] = JsonValue::Bool(true);
            }
            body["provider"] = provider_obj;
        }

        // Build messages array (OpenAI format)
        let mut messages = Vec::new();

        // Add system prompt as first message
        if let Some(ref system) = request.system {
            if !system.is_empty() {
                messages.push(serde_json::json!({
                    "role": "system",
                    "content": system.as_str()
                }));
            }
        }

        // Add conversation messages. Tool messages are text-only here, so
        // tool-result images follow the request's policy.
        let outbound = tool_images_for_text_only_tools(
            &request.messages,
            tool_image_handling(&self.info.capabilities, request.config.tool_image_policy),
            CallIdLabels::Include,
        );
        for msg in outbound.iter() {
            // Each tool result is its own message in the OpenAI format.
            let tool_results = tool_result_messages(msg);
            if !tool_results.is_empty() {
                messages.extend(tool_results);
                continue;
            }
            if let Some(message) = self.serialize_message(msg) {
                messages.push(message);
            }
        }

        body["messages"] = JsonValue::Array(messages);
        body
    }

    /// Serialize a message for the OpenAI-compatible API
    fn serialize_message(&self, msg: &crate::types::Message) -> Option<JsonValue> {
        let role = match msg.role {
            crate::types::Role::User => "user",
            crate::types::Role::Assistant => "assistant",
            crate::types::Role::Tool => "tool",
            crate::types::Role::System => "system",
        };

        // Handle assistant messages with tool calls
        if msg.role == crate::types::Role::Assistant {
            let mut text = String::new();
            let mut reasoning = String::new();
            let mut reasoning_details = Vec::new();
            let mut tool_calls = Vec::new();
            for block in &msg.content {
                match block {
                    ContentBlock::Text { text: part } => text.push_str(part),
                    ContentBlock::Thinking { text: part } => reasoning.push_str(part),
                    ContentBlock::SignedThinking { text: part, .. } => reasoning.push_str(part),
                    ContentBlock::OpenRouterReasoningDetails { details } => {
                        reasoning_details.extend(details.iter().cloned());
                    }
                    ContentBlock::ToolUse { id, name, input } => {
                        tool_calls.push(serde_json::json!({
                            "id": id.as_str(),
                            "type": "function",
                            "function": {
                                "name": name.as_str(),
                                "arguments": serde_json::to_string(input).unwrap_or_default()
                            }
                        }));
                    }
                    ContentBlock::EncryptedReasoning { .. }
                    | ContentBlock::RedactedThinking { .. }
                    | ContentBlock::OpaqueReasoning { .. }
                    | ContentBlock::ToolResult { .. }
                    | ContentBlock::Image { .. } => {}
                }
            }

            if text.is_empty()
                && reasoning.is_empty()
                && reasoning_details.is_empty()
                && tool_calls.is_empty()
            {
                return None;
            }

            let mut message = serde_json::json!({ "role": role });
            if !text.is_empty() {
                message["content"] = JsonValue::String(text);
            }
            if !reasoning.is_empty() {
                message["reasoning"] = JsonValue::String(reasoning);
            }
            if !reasoning_details.is_empty() {
                message["reasoning_details"] = JsonValue::Array(reasoning_details);
            }
            if !tool_calls.is_empty() {
                message["tool_calls"] = JsonValue::Array(tool_calls);
            }
            return Some(message);
        }

        // A user message with images: text and image parts in block order.
        if msg.role == crate::types::Role::User
            && msg
                .content
                .iter()
                .any(|b| matches!(b, ContentBlock::Image { .. }))
        {
            let parts: Vec<JsonValue> = msg
                .content
                .iter()
                .filter_map(|b| match b {
                    ContentBlock::Text { text } => {
                        Some(serde_json::json!({ "type": "text", "text": text }))
                    }
                    ContentBlock::Image { source } => Some(serde_json::json!({
                        "type": "image_url",
                        "image_url": { "url": source.to_url_string() }
                    })),
                    ContentBlock::Thinking { .. }
                    | ContentBlock::SignedThinking { .. }
                    | ContentBlock::RedactedThinking { .. }
                    | ContentBlock::OpaqueReasoning { .. }
                    | ContentBlock::OpenRouterReasoningDetails { .. }
                    | ContentBlock::EncryptedReasoning { .. }
                    | ContentBlock::ToolUse { .. }
                    | ContentBlock::ToolResult { .. } => None,
                })
                .collect();
            return Some(serde_json::json!({ "role": role, "content": parts }));
        }

        // Regular user/system messages
        let content: String = msg
            .content
            .iter()
            .filter_map(|b| match b {
                ContentBlock::Text { text } => Some(text.as_str()),
                ContentBlock::Thinking { .. }
                | ContentBlock::SignedThinking { .. }
                | ContentBlock::RedactedThinking { .. }
                | ContentBlock::OpaqueReasoning { .. }
                | ContentBlock::EncryptedReasoning { .. }
                | ContentBlock::OpenRouterReasoningDetails { .. }
                | ContentBlock::ToolUse { .. }
                | ContentBlock::ToolResult { .. }
                | ContentBlock::Image { .. } => None,
            })
            .collect::<Vec<_>>()
            .join("");

        Some(serde_json::json!({
            "role": role,
            "content": content
        }))
    }

    /// Build headers for the API request.
    ///
    /// Returns an error if the API key contains characters invalid for HTTP headers.
    fn build_headers(&self) -> Result<HeaderMap, ProviderError> {
        let mut headers = HeaderMap::new();
        headers.insert(CONTENT_TYPE, HeaderValue::from_static("application/json"));

        // Bearer token auth
        let auth_value = format!("Bearer {}", self.config.api_key.as_str());
        headers.insert(
            AUTHORIZATION,
            HeaderValue::from_str(&auth_value).map_err(|_| ProviderError::Auth {
                provider: super::ProviderKind::OpenRouter,
                kind: AuthErrorKind::InvalidApiKey,
                message: "OPENROUTER_API_KEY contains invalid header characters".to_owned(),
            })?,
        );

        // OpenRouter recommended headers
        headers.insert(
            "HTTP-Referer",
            HeaderValue::from_static("https://github.com/Shearerbeard/agent-driver-rs"),
        );
        headers.insert("X-Title", HeaderValue::from_static("agent-driver-rs"));

        Ok(headers)
    }
}

/// One OpenAI-format tool message per tool result in a tool-role message.
/// Images are rendered as text markers; the hoist has already moved any
/// image that is sent.
fn tool_result_messages(msg: &crate::types::Message) -> Vec<JsonValue> {
    if msg.role != crate::types::Role::Tool {
        return Vec::new();
    }
    msg.content
        .iter()
        .filter_map(|block| {
            if let ContentBlock::ToolResult {
                tool_use_id,
                content,
                ..
            } = block
            {
                Some(serde_json::json!({
                    "role": "tool",
                    "tool_call_id": tool_use_id.as_str(),
                    "content": content.summary()
                }))
            } else {
                None
            }
        })
        .collect()
}

impl Provider for OpenRouterProvider {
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
            let body = self.build_request_body(&request);
            let headers = self.build_headers()?;

            let request_builder = self
                .client
                .post(OPENROUTER_API_URL)
                .headers(headers)
                .json(&body);

            let event_source = EventSource::new(request_builder).map_err(|e| {
                ProviderError::Stream(StreamError::ConnectionLost {
                    kind: StreamErrorKind::ConnectionDropped,
                    message: e.to_string(),
                })
            })?;

            let stream = create_openrouter_stream(event_source, ctx.cancellation.clone());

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
            reason = "listed OpenRouter model IDs are hardcoded valid constants"
        )]
        Box::pin(async move {
            // All model IDs below are hardcoded valid strings
            Ok(vec![
                ModelInfo {
                    id: ModelId::new("anthropic/claude-sonnet-4")
                        .expect("hardcoded valid model ID"),
                    name: "Claude Sonnet 4".to_owned(),
                    context_window: Some(200_000),
                },
                ModelInfo {
                    id: ModelId::new("anthropic/claude-opus-4").expect("hardcoded valid model ID"),
                    name: "Claude Opus 4".to_owned(),
                    context_window: Some(200_000),
                },
                ModelInfo {
                    id: ModelId::new("openai/gpt-4o").expect("hardcoded valid model ID"),
                    name: "GPT-4o".to_owned(),
                    context_window: Some(128_000),
                },
                ModelInfo {
                    id: ModelId::new("google/gemini-2.0-flash").expect("hardcoded valid model ID"),
                    name: "Gemini 2.0 Flash".to_owned(),
                    context_window: Some(1_000_000),
                },
                ModelInfo {
                    id: ModelId::new("meta-llama/llama-3.3-70b").expect("hardcoded valid model ID"),
                    name: "Llama 3.3 70B".to_owned(),
                    context_window: Some(128_000),
                },
            ])
        })
    }
}

/// Create a stream from OpenRouter SSE events.
///
/// Uses the shared [`buffered_sse_stream`](super::stream_adapter::buffered_sse_stream)
/// adapter with OpenRouter-specific event parsing. OpenRouter uses `"[DONE]"` as
/// its stream termination marker; finalization emits the authoritative block
/// sequence and a `Completed` event with the model, stop reason, and usage
/// accumulated in state.
fn create_openrouter_stream(
    event_source: EventSource,
    cancellation: tokio_util::sync::CancellationToken,
) -> impl futures::Stream<Item = Result<StreamEvent, StreamError>> {
    super::stream_adapter::buffered_sse_stream(
        event_source,
        cancellation,
        StreamState::default(),
        Some("[DONE]"),
        true, // OpenRouter may close without the done marker.
        parse_openrouter_event,
        finalize_openrouter_stream,
    )
}

/// State for tracking stream parsing
#[derive(Default)]
struct StreamState {
    model: Option<ModelId>,
    stop_reason: Option<StopReason>,
    usage: Option<TokenUsage>,
    runs: OrderedRuns,
    started: bool,
}

/// Finalize a clean OpenRouter stream as authoritative indexed blocks.
fn finalize_openrouter_stream(state: &StreamState) -> Vec<Result<StreamEvent, StreamError>> {
    let mut events = Vec::new();
    state.runs.finish(&mut events);
    events.push(Ok(StreamEvent::Completed {
        metadata: CompletionMetadata {
            model: state.model.clone(),
            stop_reason: state.stop_reason,
            usage: state.usage,
        },
    }));
    events
}

/// Parse an OpenRouter SSE event (OpenAI-compatible format)
fn parse_openrouter_event(
    data: &str,
    state: &mut StreamState,
) -> Option<Result<Vec<StreamEvent>, StreamError>> {
    let parsed: OpenRouterStreamChunk = match serde_json::from_str(data) {
        Ok(chunk) => chunk,
        Err(e) => {
            tracing::warn!(data = %data, error = %e, "Failed to parse OpenRouter SSE chunk");
            return None;
        }
    };

    if let Some(error) = &parsed.error {
        return Some(Err(StreamError::ConnectionLost {
            kind: StreamErrorKind::ProviderError,
            message: error
                .message
                .clone()
                .unwrap_or_else(|| "OpenRouter stream error".to_owned()),
        }));
    }

    let Some(choices) = &parsed.choices else {
        tracing::warn!(data = %data, "OpenRouter SSE chunk missing choices");
        return None;
    };

    let mut events: Vec<Result<StreamEvent, StreamError>> = Vec::new();

    // Track model
    if state.model.is_none() {
        state.model = ModelId::new(&parsed.model).ok();
    }

    // Send started event on first chunk
    if !state.started {
        state.started = true;
        events.push(Ok(StreamEvent::Started {
            metadata: CompletionMetadata {
                model: ModelId::new(&parsed.model).ok(),
                stop_reason: None,
                usage: None,
            },
        }));
    }

    for choice in choices {
        // Check finish reason
        if let Some(ref reason) = choice.finish_reason {
            state.stop_reason = Some(match reason.as_str() {
                "stop" => StopReason::EndTurn,
                "length" => StopReason::MaxTokens,
                "tool_calls" => StopReason::ToolUse,
                "content_filter" => StopReason::ContentFilter,
                "function_call" => StopReason::ToolUse,
                other => {
                    tracing::warn!(finish_reason = other, "Unknown OpenRouter finish reason");
                    StopReason::EndTurn
                }
            });
        }

        // Process delta
        if let Some(ref delta) = choice.delta {
            if let Some(reasoning) = delta
                .reasoning
                .as_ref()
                .filter(|text| !text.is_empty())
                .or_else(|| {
                    delta
                        .reasoning_content
                        .as_ref()
                        .filter(|text| !text.is_empty())
                })
            {
                state.runs.push_thinking(reasoning, &mut events);
            }

            if let Some(ref details) = delta.reasoning_details {
                state.runs.push_details(details, &mut events);
            }

            // Text content
            if let Some(ref content) = delta.content {
                if !content.is_empty() {
                    state.runs.push_text(content, &mut events);
                }
            }

            // Tool calls
            if let Some(ref tool_calls) = delta.tool_calls {
                for tc in tool_calls {
                    let Some(tc_index) = tc.index else {
                        return Some(Err(StreamError::Deserialize {
                            message: "OpenRouter tool call delta missing index".to_owned(),
                            raw_data: Some(data.to_owned()),
                        }));
                    };

                    let name = match tc.function.as_ref().and_then(|f| f.name.as_deref()) {
                        Some(name) => match ToolName::new(name) {
                            Ok(name) => Some(name),
                            Err(e) => {
                                return Some(Err(StreamError::Deserialize {
                                    message: format!("invalid OpenRouter tool name: {e}"),
                                    raw_data: Some(data.to_owned()),
                                }));
                            }
                        },
                        None => None,
                    };
                    let arguments = tc.function.as_ref().and_then(|f| f.arguments.as_deref());
                    state.runs.push_tool_delta(
                        tc_index,
                        tc.id.as_deref(),
                        name.as_ref(),
                        arguments,
                        &mut events,
                    );
                }
            }
        }
    }

    // Check for usage in response
    if let Some(ref usage) = parsed.usage {
        state.usage = Some(TokenUsage {
            input_tokens: usage.prompt_tokens.unwrap_or(0),
            output_tokens: usage.completion_tokens.unwrap_or(0),
        });
    }

    if events.is_empty() {
        None
    } else {
        Some(events.into_iter().collect())
    }
}

// OpenRouter/OpenAI streaming types

#[derive(Debug, Deserialize)]
struct OpenRouterStreamChunk {
    #[serde(default)]
    model: String,
    choices: Option<Vec<ChunkChoice>>,
    usage: Option<UsageData>,
    error: Option<OpenRouterError>,
}

#[derive(Debug, Deserialize)]
struct OpenRouterError {
    message: Option<String>,
}

#[derive(Debug, Deserialize)]
struct ChunkChoice {
    delta: Option<DeltaData>,
    finish_reason: Option<String>,
}

#[derive(Debug, Deserialize)]
struct DeltaData {
    reasoning: Option<String>,
    reasoning_content: Option<String>,
    reasoning_details: Option<Vec<JsonValue>>,
    content: Option<String>,
    tool_calls: Option<Vec<ToolCallDelta>>,
}

#[derive(Debug, Deserialize)]
struct ToolCallDelta {
    index: Option<usize>,
    id: Option<String>,
    function: Option<FunctionDelta>,
}

#[derive(Debug, Deserialize)]
struct FunctionDelta {
    name: Option<String>,
    arguments: Option<String>,
}

#[derive(Debug, Deserialize)]
struct UsageData {
    prompt_tokens: Option<u32>,
    completion_tokens: Option<u32>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{ApiKey, OpenRouterModel};
    use crate::streaming::{CollectedResponse, ContentBlockType, StreamDelta};
    use crate::types::{CorrelationId, MaxTokens, Message, Role, ToolCallId};
    use futures::StreamExt as _;
    use serde_json::json;
    use std::sync::{Arc, Mutex};
    use tokio_util::sync::CancellationToken;

    use crate::provider::stream_adapter::test_support::serve_sse;

    async fn sse_handle(body: String) -> StreamHandle {
        let url = serve_sse(body).await;
        let request = reqwest::Client::new()
            .post(url)
            .header(reqwest::header::CONTENT_TYPE, "application/json")
            .body("{}");
        let event_source = EventSource::new(request).expect("fixture event source must build");
        let cancellation = CancellationToken::new();
        let stream = create_openrouter_stream(event_source, cancellation.clone());
        StreamHandle::new(Box::pin(stream), cancellation, CorrelationId::generate())
    }

    /// Drive the production native stream through a loopback fixture.
    async fn collect_sse(body: String) -> CollectedResponse {
        sse_handle(body)
            .await
            .collect()
            .await
            .expect("native fixture stream must collect")
    }

    fn sse_body(chunks: &[JsonValue], done: bool) -> String {
        let mut body = String::new();
        for chunk in chunks {
            body.push_str("data: ");
            body.push_str(&chunk.to_string());
            body.push_str("\n\n");
        }
        if done {
            body.push_str("data: [DONE]\n\n");
        }
        body
    }

    #[derive(Debug)]
    struct ObservedStream {
        response: CollectedResponse,
        events: Vec<String>,
    }

    #[allow(
        clippy::wildcard_enum_match_arm,
        reason = "StreamEvent and StreamDelta are non-exhaustive; future events are observed as other"
    )]
    fn event_label(event: &StreamEvent) -> String {
        match event {
            StreamEvent::Started { .. } => "started".to_owned(),
            StreamEvent::ContentBlockStart { index, block_type } => {
                format!("block-start:{index}:{block_type:?}")
            }
            StreamEvent::ContentBlockStop { index } => format!("block-stop:{index}"),
            StreamEvent::Delta(StreamDelta::TextDelta { text }) => format!("text:{text}"),
            StreamEvent::Delta(StreamDelta::ThinkingDelta { thinking }) => {
                format!("thinking:{thinking}")
            }
            StreamEvent::Delta(StreamDelta::ToolUseStart { id, name }) => {
                format!("tool-start:{id}:{name}")
            }
            StreamEvent::Delta(StreamDelta::ToolInputDelta { id, partial_json }) => {
                format!("tool-input:{id}:{partial_json}")
            }
            StreamEvent::Completed { .. } => "completed".to_owned(),
            _ => "other".to_owned(),
        }
    }

    /// Drive the production native stream while observing every event.
    async fn observe_sse(body: String) -> ObservedStream {
        let handle = sse_handle(body).await;
        let cancellation = handle.cancellation_token().clone();
        let correlation_id = handle.correlation_id();
        let sink = Arc::new(Mutex::new(Vec::new()));
        let sink_for_stream = Arc::clone(&sink);
        let stream = Box::pin(handle.into_stream().inspect(move |item| {
            if let Ok(event) = item {
                sink_for_stream
                    .lock()
                    .expect("event observation sink poisoned")
                    .push(event_label(event));
            }
        }));
        let handle = StreamHandle::new(stream, cancellation, correlation_id);
        let response = handle
            .collect()
            .await
            .expect("native fixture stream must collect");
        let events = sink
            .lock()
            .expect("event observation sink poisoned")
            .clone();
        ObservedStream { response, events }
    }

    fn chunk(delta: JsonValue, finish_reason: Option<&str>) -> JsonValue {
        json!({
            "model": "openrouter/fixture",
            "choices": [{
                "index": 0,
                "delta": delta,
                "finish_reason": finish_reason,
            }],
        })
    }

    fn tool_use(id: &str, name: &str, input: JsonValue) -> ContentBlock {
        ContentBlock::ToolUse {
            id: ToolCallId::new(id),
            name: ToolName::new(name).expect("hardcoded valid tool name"),
            input,
        }
    }

    fn tool_calls_wire(id: &str, name: &str, arguments: &str) -> JsonValue {
        json!([{
            "id": id,
            "type": "function",
            "function": {
                "name": name,
                "arguments": arguments,
            },
        }])
    }

    #[tokio::test]
    async fn native_interleaved_reasoning_and_text_collect_in_arrival_order() {
        let body = sse_body(
            &[
                chunk(json!({ "reasoning": "R-ONE" }), None),
                chunk(json!({ "content": "T-ONE" }), None),
                chunk(json!({ "reasoning": "R-TWO" }), None),
                chunk(json!({ "content": "T-TWO" }), None),
                chunk(json!({}), Some("stop")),
            ],
            true,
        );
        let response = collect_sse(body).await;

        assert_eq!(
            response.content,
            vec![
                ContentBlock::Thinking {
                    text: "R-ONE".to_owned(),
                },
                ContentBlock::Text {
                    text: "T-ONE".to_owned(),
                },
                ContentBlock::Thinking {
                    text: "R-TWO".to_owned(),
                },
                ContentBlock::Text {
                    text: "T-TWO".to_owned(),
                },
            ],
            "native collection must keep interleaved reasoning and text in arrival order",
        );
        assert_eq!(
            response.text(),
            "T-ONET-TWO",
            "visible text must contain only text deltas",
        );
        assert_eq!(
            response.thinking(),
            "R-ONER-TWO",
            "thinking must contain only reasoning deltas",
        );

        let history = vec![
            Message::user("interleave"),
            Message::new(Role::Assistant, response.content),
        ];
        let saved = serde_json::to_string(&history).expect("history must serialize");
        let reloaded: Vec<Message> =
            serde_json::from_str(&saved).expect("saved history must deserialize");
        assert_eq!(
            reloaded, history,
            "serde round-trip must preserve ordered assistant blocks",
        );

        let mut next_messages = reloaded;
        next_messages.push(Message::user("next"));
        let body = fixture_provider().build_request_body(&CompletionRequest::new(
            ModelId::new("openrouter/fixture").unwrap(),
            next_messages,
        ));
        assert_eq!(
            body["messages"][1],
            json!({
                "role": "assistant",
                "content": "T-ONET-TWO",
                "reasoning": "R-ONER-TWO",
            }),
            "native replay must keep the visible answer and plaintext reasoning separate",
        );
        assert_eq!(
            body["messages"][2],
            json!({ "role": "user", "content": "next" }),
            "native replay must keep the caller's appended user turn",
        );
    }

    #[tokio::test]
    async fn native_reasoning_details_preserve_and_replay() {
        let first_frame = json!([
            {
                "type": "reasoning.text",
                "text": "PLAN-ONE",
                "signature": null,
                "id": "detail-0",
                "index": 0,
                "format": "anthropic-claude-v1",
                "shared_unknown": "first",
                "fixture_unknown": { "trace": "keep-me" },
            },
            {
                "type": "reasoning.text",
                "text": "PLAN-TWO",
                "signature": "sig-fixture",
                "id": "detail-1",
                "index": 0,
                "format": "anthropic-claude-v1",
                "shared_unknown": "second",
                "later_unknown": ["kept"],
            },
        ]);
        let second_frame = json!([
            {
                "type": "reasoning.text",
                "text": "PLAN-THREE",
                "signature": null,
                "index": 2,
                "frame_unknown": "third",
            },
            {
                "type": "reasoning.encrypted",
                "data": "ENCRYPTED-BLOB",
                "index": 1,
            },
        ]);
        let expected_details: Vec<JsonValue> = first_frame
            .as_array()
            .expect("first frame must be an array")
            .iter()
            .chain(
                second_frame
                    .as_array()
                    .expect("second frame must be an array"),
            )
            .cloned()
            .collect();
        let body = sse_body(
            &[
                chunk(json!({ "reasoning_details": first_frame }), None),
                chunk(json!({ "reasoning_details": second_frame }), None),
                chunk(json!({}), Some("stop")),
            ],
            true,
        );
        let response = collect_sse(body).await;

        assert_eq!(
            response.text(),
            "",
            "details-only stream must not leak a visible answer",
        );
        assert_eq!(
            response.thinking(),
            "",
            "structured details are not plaintext thinking",
        );

        let [ContentBlock::OpenRouterReasoningDetails { details }] = &response.content[..] else {
            panic!(
                "details-only stream must collect one details block, got: {:?}",
                response.content,
            );
        };
        assert_eq!(
            details, &expected_details,
            "native collection must append frame entries unchanged",
        );

        let blocks = serde_json::to_value(&response.content).expect("content must serialize");
        assert_eq!(
            blocks,
            json!([{
                "type": "open_router_reasoning_details",
                "details": expected_details.clone(),
            }]),
            "native collection must preserve the ordered details array across frames",
        );

        let history = vec![
            Message::user("details"),
            Message::new(Role::Assistant, response.content),
        ];
        let mut next_messages = serde_json::from_str::<Vec<Message>>(
            &serde_json::to_string(&history).expect("history must serialize"),
        )
        .expect("saved history must deserialize");
        next_messages.push(Message::user("next"));
        let request_body = fixture_provider().build_request_body(&CompletionRequest::new(
            ModelId::new("openrouter/fixture").unwrap(),
            next_messages,
        ));
        let assistant = &request_body["messages"][1];
        assert_eq!(
            assistant,
            &json!({
                "role": "assistant",
                "reasoning_details": expected_details,
            }),
            "native replay must send the original ordered details array",
        );
        assert!(
            assistant.get("content").is_none(),
            "details-only replay must not invent visible content, got: {assistant}",
        );
        assert!(
            assistant.get("reasoning").is_none(),
            "structured details must not be flattened into plaintext reasoning, got: {assistant}",
        );
        assert_eq!(
            request_body["messages"][2],
            json!({ "role": "user", "content": "next" }),
            "native replay must keep the caller's appended user turn",
        );
    }

    #[tokio::test]
    async fn native_reasoning_details_preserve_large_unknown_numbers() {
        let body = format!(
            "data: {}\n\ndata: {}\n\ndata: [DONE]\n\n",
            r#"{"model":"openrouter/fixture","choices":[{"index":0,"delta":{"reasoning_details":[{"type":"reasoning.text","text":"PLAN","index":0,"big_a":18446744073709551616,"big_b":18446744073709551617}]},"finish_reason":null}]}"#,
            r#"{"model":"openrouter/fixture","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}"#,
        );
        let response = collect_sse(body).await;

        assert_eq!(
            response.text(),
            "",
            "details-only stream must not leak a visible answer",
        );

        let collected = serde_json::to_string(&response.content).expect("content must serialize");
        assert!(
            collected.contains("\"big_a\":18446744073709551616"),
            "collection must preserve big_a exactly, got: {collected}",
        );
        assert!(
            collected.contains("\"big_b\":18446744073709551617"),
            "collection must preserve big_b exactly, got: {collected}",
        );

        let history = vec![
            Message::user("large numbers"),
            Message::new(Role::Assistant, response.content),
        ];
        let mut next_messages: Vec<Message> =
            serde_json::from_str(&serde_json::to_string(&history).expect("history must serialize"))
                .expect("saved history must deserialize");
        next_messages.push(Message::user("next"));
        let request_body = fixture_provider().build_request_body(&CompletionRequest::new(
            ModelId::new("openrouter/fixture").unwrap(),
            next_messages,
        ));

        let follow_up = serde_json::to_string(&request_body).expect("follow-up must serialize");
        assert!(
            follow_up.contains("\"big_a\":18446744073709551616"),
            "follow-up must preserve big_a exactly, got: {follow_up}",
        );
        assert!(
            follow_up.contains("\"big_b\":18446744073709551617"),
            "follow-up must preserve big_b exactly, got: {follow_up}",
        );
        let assistant = &request_body["messages"][1];
        assert!(
            assistant.get("content").is_none() && assistant.get("reasoning").is_none(),
            "details-only follow-up must not add visible or plaintext content, got: {assistant}",
        );
    }

    #[tokio::test]
    async fn native_parallel_late_tool_ids_keep_live_start_adjacent_and_final_order() {
        let body = sse_body(
            &[
                chunk(
                    json!({
                        "tool_calls": [{
                            "index": 0,
                            "type": "function",
                            "function": {
                                "name": "read_file",
                                "arguments": "{\"path\":\"/a\"}",
                            },
                        }],
                    }),
                    None,
                ),
                chunk(
                    json!({
                        "tool_calls": [{
                            "index": 1,
                            "type": "function",
                            "function": {
                                "name": "list_dir",
                                "arguments": "{\"path\":\"/b\"}",
                            },
                        }],
                    }),
                    None,
                ),
                chunk(
                    json!({
                        "tool_calls": [{
                            "index": 2,
                            "type": "function",
                            "function": {
                                "name": "read_file",
                                "arguments": "{\"path\":\"/never\"}",
                            },
                        }],
                    }),
                    None,
                ),
                chunk(
                    json!({ "tool_calls": [{ "index": 1, "id": "call_b" }] }),
                    None,
                ),
                chunk(
                    json!({ "tool_calls": [{ "index": 0, "id": "call_a" }] }),
                    None,
                ),
                chunk(json!({}), Some("tool_calls")),
            ],
            true,
        );
        let observed = observe_sse(body).await;

        assert_eq!(
            observed.response.content,
            vec![
                tool_use("call_a", "read_file", json!({ "path": "/a" })),
                tool_use("call_b", "list_dir", json!({ "path": "/b" })),
            ],
            "authoritative final order must remain first-seen: A then B",
        );

        let events = &observed.events;
        let b_start = events
            .iter()
            .position(|event| event == "block-start:1:ToolUse")
            .expect("B must emit a live tool start");
        let b_tool = events
            .iter()
            .position(|event| event == "tool-start:call_b:list_dir")
            .expect("B must emit ToolUseStart");
        assert_eq!(
            b_start + 1,
            b_tool,
            "B's ContentBlockStart must be adjacent to B's ToolUseStart, got: {events:?}",
        );

        let a_start = events
            .iter()
            .position(|event| event == "block-start:0:ToolUse")
            .expect("A must emit a live tool start");
        let a_tool = events
            .iter()
            .position(|event| event == "tool-start:call_a:read_file")
            .expect("A must emit ToolUseStart");
        assert_eq!(
            a_start + 1,
            a_tool,
            "A's ContentBlockStart must be adjacent to A's ToolUseStart, got: {events:?}",
        );
        assert!(
            b_start < a_start,
            "reverse announcement order must start B before A, got: {events:?}",
        );
        assert!(
            !events.iter().any(|event| event == "block-start:2:ToolUse"),
            "a never-announced call must not emit a live tool start, got: {events:?}",
        );
        assert!(
            !events.iter().any(|event| event == "block-stop:2"),
            "a never-announced call must not emit an unmatched tool stop, got: {events:?}",
        );

        let history = vec![
            Message::user("parallel late ids"),
            Message::new(Role::Assistant, observed.response.content),
        ];
        let mut next_messages = serde_json::from_str::<Vec<Message>>(
            &serde_json::to_string(&history).expect("history must serialize"),
        )
        .expect("saved history must deserialize");
        next_messages.push(Message::user("next"));
        let body = fixture_provider().build_request_body(&CompletionRequest::new(
            ModelId::new("openrouter/fixture").unwrap(),
            next_messages,
        ));
        let assistant = &body["messages"][1];
        assert_eq!(
            assistant["tool_calls"],
            json!([
                {
                    "id": "call_a",
                    "type": "function",
                    "function": {
                        "name": "read_file",
                        "arguments": "{\"path\":\"/a\"}",
                    },
                },
                {
                    "id": "call_b",
                    "type": "function",
                    "function": {
                        "name": "list_dir",
                        "arguments": "{\"path\":\"/b\"}",
                    },
                },
            ]),
            "native replay must keep first-seen tool order and complete arguments",
        );
        assert!(
            assistant.get("reasoning").is_none() && assistant.get("content").is_none(),
            "a tool-only turn must not invent visible or reasoning content, got: {assistant}",
        );
    }

    #[tokio::test]
    async fn native_error_envelope_surfaces_provider_error() {
        for (name, chunks) in [
            (
                "error without choices",
                vec![json!({ "error": { "message": "upstream failed" } })],
            ),
            (
                "error alongside choices",
                vec![json!({
                    "model": "openrouter/fixture",
                    "choices": [{
                        "index": 0,
                        "delta": { "content": "PARTIAL" },
                        "finish_reason": null,
                    }],
                    "error": { "message": "upstream failed" },
                })],
            ),
        ] {
            let body = sse_body(&chunks, false);
            let result = sse_handle(body).await.collect().await;

            assert!(
                matches!(
                    result,
                    Err(StreamError::ConnectionLost {
                        kind: StreamErrorKind::ProviderError,
                        ref message,
                        ..
                    }) if message == "upstream failed"
                ),
                "{name} must surface the provider error, got: {result:?}",
            );
        }
    }

    #[tokio::test]
    async fn native_raw_cancellation_preempts_queued_completion() {
        let body = sse_body(
            &[
                chunk(json!({ "content": "TEXT" }), None),
                chunk(json!({}), Some("stop")),
            ],
            true,
        );
        let url = serve_sse(body).await;
        let request = reqwest::Client::new()
            .post(url)
            .header(reqwest::header::CONTENT_TYPE, "application/json")
            .body("{}");
        let event_source = EventSource::new(request).expect("fixture event source must build");
        let cancellation = CancellationToken::new();
        let mut stream = Box::pin(create_openrouter_stream(event_source, cancellation.clone()));

        let mut saw_stop = false;
        while let Some(item) = stream.next().await {
            let event = item.expect("fixture stream must yield events");
            if matches!(event, StreamEvent::ContentBlockStop { .. }) {
                saw_stop = true;
                cancellation.cancel();
                break;
            }
        }

        assert!(saw_stop, "fixture must reach a content block stop");
        assert!(
            stream.next().await.is_none(),
            "cancellation after a block stop must preempt queued terminal events",
        );
    }

    #[tokio::test]
    async fn native_clean_eof_finalizes_metadata_and_tool_order() {
        let body = sse_body(
            &[
                chunk(
                    json!({
                        "tool_calls": [{
                            "index": 0,
                            "id": "call_eof",
                            "type": "function",
                            "function": {
                                "name": "read_file",
                                "arguments": "{\"path\":\"/eof\"}",
                            },
                        }],
                    }),
                    None,
                ),
                chunk(json!({ "content": "VISIBLE" }), None),
                json!({
                    "model": "openrouter/fixture",
                    "choices": [],
                    "usage": {
                        "prompt_tokens": 7,
                        "completion_tokens": 3,
                    },
                }),
            ],
            false,
        );
        let response = collect_sse(body).await;

        assert_eq!(
            response.content,
            vec![
                tool_use("call_eof", "read_file", json!({ "path": "/eof" })),
                ContentBlock::Text {
                    text: "VISIBLE".to_owned(),
                },
            ],
            "clean EOF must finalize tool and text in start order",
        );
        assert_eq!(
            response.metadata.model,
            Some(ModelId::new("openrouter/fixture").unwrap()),
            "clean EOF must preserve the provider model",
        );
        let usage = response
            .metadata
            .usage
            .expect("clean EOF must preserve token usage");
        assert_eq!(
            (usage.input_tokens, usage.output_tokens),
            (7, 3),
            "clean EOF must preserve token usage",
        );

        let history = vec![
            Message::user("clean eof"),
            Message::new(Role::Assistant, response.content),
        ];
        let mut next_messages = serde_json::from_str::<Vec<Message>>(
            &serde_json::to_string(&history).expect("history must serialize"),
        )
        .expect("saved history must deserialize");
        next_messages.push(Message::user("next"));
        let body = fixture_provider().build_request_body(&CompletionRequest::new(
            ModelId::new("openrouter/fixture").unwrap(),
            next_messages,
        ));
        let assistant = &body["messages"][1];
        assert_eq!(
            assistant["tool_calls"],
            tool_calls_wire("call_eof", "read_file", "{\"path\":\"/eof\"}"),
            "clean-EOF replay must keep the complete tool argument value",
        );
        assert_eq!(
            assistant["content"], "VISIBLE",
            "clean-EOF replay must keep the visible answer",
        );
    }

    #[test]
    fn image_capabilities() {
        let capabilities = fixture_provider().info().capabilities.clone();
        assert_eq!(
            capabilities.vision,
            crate::provider::VisionSupport::Supported
        );
        assert!(capabilities.image_urls);
        assert!(!capabilities.tool_result_images);
    }

    #[tokio::test]
    async fn complete_stream_validates_image_content() {
        crate::provider::image_validation::assert_provider_rejects_misplaced_image(
            &fixture_provider(),
        )
        .await;
    }

    #[test]
    fn user_image_is_sent_as_image_url_part() {
        use crate::types::{ImageMediaType, ImageSource, Message, Role};

        let inline = ImageSource::from_bytes(ImageMediaType::Png, b"hello").unwrap();
        let remote = ImageSource::url("https://example.com/a.png?sig=1").unwrap();
        let request = CompletionRequest::new(
            ModelId::new("test/model").unwrap(),
            vec![
                Message::new(
                    Role::User,
                    vec![
                        ContentBlock::text("what is this?"),
                        ContentBlock::image(inline),
                    ],
                ),
                // An image-only message is still sent.
                Message::new(Role::User, vec![ContentBlock::image(remote)]),
            ],
        );

        let body = fixture_provider().build_request_body(&request);

        assert_eq!(
            body["messages"],
            serde_json::json!([
                {"role": "user", "content": [
                    {"type": "text", "text": "what is this?"},
                    {"type": "image_url",
                     "image_url": {"url": "data:image/png;base64,aGVsbG8="}}
                ]},
                {"role": "user", "content": [
                    {"type": "image_url",
                     "image_url": {"url": "https://example.com/a.png?sig=1"}}
                ]}
            ])
        );
    }

    #[test]
    fn tool_result_image_follows_the_request_policy() {
        use crate::provider::{CompletionConfig, ToolImagePolicy};
        use crate::types::{
            ImageMediaType, ImageSource, Message, Role, ToolCallId, ToolResultBlock,
        };

        let history = vec![
            Message::new(
                Role::Assistant,
                vec![ContentBlock::ToolUse {
                    id: ToolCallId::new("call_1"),
                    name: ToolName::new("screenshot").unwrap(),
                    input: serde_json::json!({}),
                }],
            ),
            Message::tool_result(
                ToolCallId::new("call_1"),
                vec![
                    ToolResultBlock::Text {
                        text: "captured".to_owned(),
                    },
                    ToolResultBlock::Image {
                        source: ImageSource::from_bytes(ImageMediaType::Png, b"hello").unwrap(),
                    },
                ],
                false,
            ),
        ];
        let model = ModelId::new("test/model").unwrap();

        let hoisted = fixture_provider()
            .build_request_body(&CompletionRequest::new(model.clone(), history.clone()));
        let messages = hoisted["messages"].as_array().unwrap();
        assert_eq!(messages.len(), 3);
        assert_eq!(
            messages[1]["content"],
            "captured\n[image 1 attached in the next user message]"
        );
        assert_eq!(messages[2]["role"], "user");
        assert_eq!(
            messages[2]["content"][1]["text"],
            "Image 1: output of tool `screenshot` (call `call_1`)"
        );
        assert_eq!(
            messages[2]["content"][2]["image_url"]["url"],
            "data:image/png;base64,aGVsbG8="
        );

        let marker = fixture_provider().build_request_body(
            &CompletionRequest::new(model, history).with_config(
                CompletionConfig::default().with_tool_image_policy(ToolImagePolicy::Marker),
            ),
        );
        let messages = marker["messages"].as_array().unwrap();
        assert_eq!(messages.len(), 2);
        assert_eq!(
            messages[1]["content"],
            "captured\n[image: image/png, 5 bytes]"
        );
    }

    #[test]
    fn hoisting_a_tool_image_keeps_reasoning_details_on_the_assistant_turn() {
        use crate::types::{
            ImageMediaType, ImageSource, Message, Role, ToolCallId, ToolResultBlock,
        };

        let details = serde_json::json!([
            {"type": "reasoning.text", "text": "PLAN", "index": 0},
            {"type": "reasoning.encrypted", "data": "opaque", "index": 1}
        ]);
        let history = vec![
            Message::new(
                Role::Assistant,
                vec![
                    ContentBlock::OpenRouterReasoningDetails {
                        details: details.as_array().unwrap().clone(),
                    },
                    ContentBlock::ToolUse {
                        id: ToolCallId::new("call_1"),
                        name: ToolName::new("screenshot").unwrap(),
                        input: serde_json::json!({}),
                    },
                ],
            ),
            Message::tool_result(
                ToolCallId::new("call_1"),
                vec![ToolResultBlock::Image {
                    source: ImageSource::from_bytes(ImageMediaType::Png, b"hello").unwrap(),
                }],
                false,
            ),
        ];

        let body = fixture_provider().build_request_body(&CompletionRequest::new(
            ModelId::new("test/model").unwrap(),
            history,
        ));
        let messages = body["messages"].as_array().unwrap();

        // Assistant turn with its details, the tool message, then the hoist.
        assert_eq!(messages.len(), 3);
        assert_eq!(messages[0]["role"], "assistant");
        assert_eq!(messages[0]["reasoning_details"], details);
        assert_eq!(messages[0]["tool_calls"][0]["id"], "call_1");
        assert_eq!(messages[1]["role"], "tool");
        assert_eq!(messages[2]["role"], "user");
        assert_eq!(
            messages[2]["content"][2]["image_url"]["url"],
            "data:image/png;base64,aGVsbG8="
        );
        assert!(messages[2].get("reasoning_details").is_none());
    }

    #[test]
    fn every_result_in_a_tool_message_gets_its_own_tool_message() {
        use crate::types::{
            ImageMediaType, ImageSource, Message, Role, ToolCallId, ToolResultBlock,
        };

        let image = || ToolResultBlock::Image {
            source: ImageSource::from_bytes(ImageMediaType::Png, b"hello").unwrap(),
        };
        let call = |id: &str, name: &str| ContentBlock::ToolUse {
            id: ToolCallId::new(id),
            name: ToolName::new(name).unwrap(),
            input: serde_json::json!({}),
        };
        let request = CompletionRequest::new(
            ModelId::new("test/model").unwrap(),
            vec![
                Message::new(Role::Assistant, vec![call("a", "shot"), call("b", "plot")]),
                Message::new(
                    Role::Tool,
                    vec![
                        ContentBlock::ToolResult {
                            tool_use_id: ToolCallId::new("a"),
                            content: vec![image()].into(),
                            is_error: false,
                        },
                        ContentBlock::ToolResult {
                            tool_use_id: ToolCallId::new("b"),
                            content: vec![
                                ToolResultBlock::Text {
                                    text: "chart".to_owned(),
                                },
                                image(),
                            ]
                            .into(),
                            is_error: false,
                        },
                    ],
                ),
            ],
        );

        let body = fixture_provider().build_request_body(&request);
        let messages = body["messages"].as_array().unwrap();

        assert_eq!(messages.len(), 4, "{messages:?}");
        assert_eq!(messages[1]["tool_call_id"], "a");
        assert_eq!(messages[2]["tool_call_id"], "b");
        assert_eq!(
            messages[2]["content"],
            "chart\n[image 2 attached in the next user message]"
        );
        assert_eq!(messages[3]["role"], "user");
    }

    fn fixture_provider() -> OpenRouterProvider {
        OpenRouterProvider::new(OpenRouterConfig {
            api_key: ApiKey::new("offline-fixture").unwrap(),
            model: OpenRouterModel::Custom("test/model".to_owned()),
            max_tokens: MaxTokens::default(),
            temperature: None,
            provider_preferences: None,
        })
        .unwrap()
    }

    #[test]
    fn reasoning_spelling_frames() {
        for (delta, thinking) in [
            (json!({"reasoning": "plan"}), Some("plan")),
            (json!({"reasoning_content": "plan"}), Some("plan")),
            (
                json!({"reasoning": "native", "reasoning_content": "alias"}),
                Some("native"),
            ),
            (
                json!({"reasoning": "", "reasoning_content": "alias"}),
                Some("alias"),
            ),
            (
                json!({"reasoning": null, "reasoning_content": "alias"}),
                Some("alias"),
            ),
            (
                json!({"reasoning": "native", "reasoning_content": ""}),
                Some("native"),
            ),
            (json!({"reasoning": "", "reasoning_content": ""}), None),
            (json!({"reasoning": null, "reasoning_content": null}), None),
            (json!({}), None),
            (
                json!({"reasoning_details": [{"type": "reasoning.text", "text": "detail"}]}),
                None,
            ),
        ] {
            let mut delta = delta;
            delta["content"] = json!("answer");
            let data = json!({"model": "test/model", "choices": [{"delta": delta}]}).to_string();
            let mut state = StreamState {
                started: true,
                ..Default::default()
            };
            let events = parse_openrouter_event(&data, &mut state).unwrap().unwrap();
            let deltas: Vec<_> = events
                .into_iter()
                .filter(|event| matches!(event, StreamEvent::Delta(_)))
                .collect();
            let mut expected = Vec::new();
            if let Some(text) = thinking {
                expected.push(StreamEvent::Delta(StreamDelta::ThinkingDelta {
                    thinking: text.to_owned(),
                }));
            }
            expected.push(StreamEvent::Delta(StreamDelta::TextDelta {
                text: "answer".to_owned(),
            }));
            assert_eq!(format!("{deltas:?}"), format!("{expected:?}"), "{delta}");
        }
    }

    #[test]
    fn reasoning_only_first_frame_and_empty_followups() {
        let mut state = StreamState::default();
        let events = parse_openrouter_event(
            r#"{"model":"test/model","choices":[{"delta":{"reasoning":"plan"}}]}"#,
            &mut state,
        )
        .unwrap()
        .unwrap();
        let expected = vec![
            StreamEvent::Started {
                metadata: CompletionMetadata {
                    model: Some(ModelId::new("test/model").unwrap()),
                    ..Default::default()
                },
            },
            StreamEvent::ContentBlockStart {
                index: 0,
                block_type: ContentBlockType::Thinking,
            },
            StreamEvent::Delta(StreamDelta::ThinkingDelta {
                thinking: "plan".to_owned(),
            }),
        ];
        assert_eq!(format!("{events:?}"), format!("{expected:?}"));
        for delta in [
            json!({}),
            json!({"reasoning": null}),
            json!({"reasoning": "", "reasoning_content": ""}),
        ] {
            let data = json!({"choices": [{"delta": delta}]}).to_string();
            assert!(parse_openrouter_event(&data, &mut state).is_none());
        }
    }

    #[test]
    fn reasoning_replay_message_frames() {
        let provider = fixture_provider();
        let tool = ContentBlock::ToolUse {
            id: ToolCallId::new("call_1"),
            name: ToolName::new("lookup").unwrap(),
            input: json!({}),
        };
        for (blocks, expected) in [
            (
                vec![ContentBlock::thinking("plan")],
                Some(json!({"role":"assistant","reasoning":"plan"})),
            ),
            (
                vec![
                    ContentBlock::thinking("plan "),
                    ContentBlock::text("answer"),
                    ContentBlock::thinking("more"),
                ],
                Some(json!({"role":"assistant","content":"answer","reasoning":"plan more"})),
            ),
            (
                vec![ContentBlock::thinking("plan"), tool.clone()],
                Some(
                    json!({"role":"assistant","reasoning":"plan","tool_calls":[{"id":"call_1","type":"function","function":{"name":"lookup","arguments":"{}"}}]}),
                ),
            ),
            (
                vec![
                    ContentBlock::thinking("plan"),
                    ContentBlock::text("answer"),
                    tool,
                ],
                Some(
                    json!({"role":"assistant","content":"answer","reasoning":"plan","tool_calls":[{"id":"call_1","type":"function","function":{"name":"lookup","arguments":"{}"}}]}),
                ),
            ),
            (
                vec![ContentBlock::thinking(""), ContentBlock::text("answer")],
                Some(json!({"role":"assistant","content":"answer"})),
            ),
            (vec![ContentBlock::thinking("")], None),
            (
                vec![ContentBlock::EncryptedReasoning {
                    id: "rs_1".to_owned(),
                    encrypted: "opaque".to_owned(),
                }],
                None,
            ),
        ] {
            assert_eq!(
                provider.serialize_message(&Message::new(Role::Assistant, blocks)),
                expected
            );
        }
        for role in [Role::User, Role::System] {
            assert_eq!(
                provider.serialize_message(&Message::new(
                    role,
                    vec![
                        ContentBlock::thinking("private"),
                        ContentBlock::text("visible")
                    ]
                )),
                Some(json!({"role": role, "content": "visible"})),
            );
        }
    }

    #[tokio::test]
    async fn reasoning_collection_and_tool_replay_frame() {
        let mut state = StreamState::default();
        let mut events = Vec::new();
        for data in [
            r#"{"model":"test/model","choices":[{"delta":{"reasoning":"plan "}}]}"#,
            r#"{"model":"test/model","choices":[{"delta":{"reasoning_content":"more","content":"answer","tool_calls":[{"index":0,"id":"call_1","function":{"name":"lookup","arguments":"{}"}}]},"finish_reason":"tool_calls"}],"usage":{"prompt_tokens":12,"completion_tokens":8}}"#,
        ] {
            events.extend(parse_openrouter_event(data, &mut state).unwrap().unwrap());
        }
        let expected = vec![
            StreamEvent::Started {
                metadata: CompletionMetadata {
                    model: Some(ModelId::new("test/model").unwrap()),
                    ..Default::default()
                },
            },
            StreamEvent::ContentBlockStart {
                index: 0,
                block_type: ContentBlockType::Thinking,
            },
            StreamEvent::Delta(StreamDelta::ThinkingDelta {
                thinking: "plan ".to_owned(),
            }),
            StreamEvent::Delta(StreamDelta::ThinkingDelta {
                thinking: "more".to_owned(),
            }),
            StreamEvent::ContentBlockStop { index: 0 },
            StreamEvent::ContentBlockStart {
                index: 1,
                block_type: ContentBlockType::Text,
            },
            StreamEvent::Delta(StreamDelta::TextDelta {
                text: "answer".to_owned(),
            }),
            StreamEvent::ContentBlockStop { index: 1 },
            StreamEvent::ContentBlockStart {
                index: 2,
                block_type: ContentBlockType::ToolUse,
            },
            StreamEvent::Delta(StreamDelta::ToolUseStart {
                id: ToolCallId::new("call_1"),
                name: ToolName::new("lookup").unwrap(),
            }),
            StreamEvent::Delta(StreamDelta::ToolInputDelta {
                id: ToolCallId::new("call_1"),
                partial_json: "{}".to_owned(),
            }),
        ];
        assert_eq!(format!("{events:?}"), format!("{expected:?}"));
        let response = StreamHandle::new(
            Box::pin(futures::stream::iter(
                events
                    .into_iter()
                    .map(Ok)
                    .chain(finalize_openrouter_stream(&state)),
            )),
            CancellationToken::new(),
            CorrelationId::generate(),
        )
        .collect()
        .await
        .unwrap();
        assert_eq!(
            response.content,
            vec![
                ContentBlock::thinking("plan more"),
                ContentBlock::text("answer"),
                ContentBlock::ToolUse {
                    id: ToolCallId::new("call_1"),
                    name: ToolName::new("lookup").unwrap(),
                    input: json!({})
                },
            ]
        );
        assert_eq!(response.metadata.stop_reason, Some(StopReason::ToolUse));
        let usage = response.metadata.usage.unwrap();
        assert_eq!((usage.input_tokens, usage.output_tokens), (12, 8));
        let request = CompletionRequest::new(
            ModelId::new("test/model").unwrap(),
            vec![
                Message::user("question"),
                Message::new(Role::Assistant, response.content),
                Message::tool_result(ToolCallId::new("call_1"), "result", false),
            ],
        )
        .with_config(super::super::CompletionConfig::new(
            MaxTokens::new(64).unwrap(),
        ));
        assert_eq!(
            fixture_provider().build_request_body(&request),
            json!({
                "model":"test/model","max_tokens":64,"stream":true,
                "messages":[
                    {"role":"user","content":"question"},
                    {"role":"assistant","reasoning":"plan more","content":"answer","tool_calls":[{"id":"call_1","type":"function","function":{"name":"lookup","arguments":"{}"}}]},
                    {"role":"tool","tool_call_id":"call_1","content":"result"}
                ]
            })
        );
    }

    #[tokio::test]
    #[ignore = "requires OPENROUTER_API_KEY and a plaintext-reasoning OPENROUTER_MODEL; makes live requests"]
    async fn live_reasoning_retention_and_tool_replay() {
        use futures::StreamExt as _;

        let config = OpenRouterConfig::from_env().unwrap();
        let model = ModelId::new(config.model.as_str()).unwrap();
        let completion_config = super::super::CompletionConfig {
            max_tokens: config.max_tokens,
            temperature: config.temperature,
            stop_sequences: vec![],
            ..super::super::CompletionConfig::default()
        };
        let provider = OpenRouterProvider::new(config).unwrap();
        let tool = crate::tool::ToolDefinition::simple(
            ToolName::new("lookup_secret").unwrap(),
            "Return the secret value. Takes no arguments.",
        );
        let mut request = CompletionRequest::new(model, vec![Message::user(
            "Call lookup_secret to obtain the secret value. After the tool returns, reply with its exact value. Do not invent the value.",
        )]).with_config(completion_config).with_tools(vec![tool]);
        let secret = format!("fixture-{}", CorrelationId::generate());
        for turn in 0..2 {
            let ctx = ProviderContext::new(
                CorrelationId::generate(),
                CancellationToken::new(),
                tokio_util::task::TaskTracker::new(),
            );
            let mut handle = provider
                .complete_stream(request.clone(), ctx)
                .await
                .unwrap();
            let mut events = Vec::new();
            while let Some(event) = handle.next().await {
                let event = event.unwrap();
                let completed = matches!(event, StreamEvent::Completed { .. });
                events.push(event);
                if completed {
                    break;
                }
            }
            assert!(
                events
                    .iter()
                    .any(|e| matches!(e, StreamEvent::Completed { .. })),
                "live stream must complete"
            );
            let thinking: String = events
                .iter()
                .filter_map(|e| {
                    if let StreamEvent::Delta(StreamDelta::ThinkingDelta { thinking }) = e {
                        Some(thinking.as_str())
                    } else {
                        None
                    }
                })
                .collect();
            assert!(
                !thinking.is_empty(),
                "live model must expose plaintext reasoning on each turn"
            );
            let response = StreamHandle::new(
                Box::pin(futures::stream::iter(events.into_iter().map(Ok))),
                CancellationToken::new(),
                CorrelationId::generate(),
            )
            .collect()
            .await
            .unwrap();
            assert!(
                response.thinking() == thinking,
                "collector must retain every reasoning byte"
            );
            let answer = response.text();
            let assistant = Message::new(Role::Assistant, response.content);
            let wire = provider.serialize_message(&assistant).unwrap();
            assert!(
                wire["reasoning"] == thinking,
                "assistant replay must retain every reasoning byte"
            );
            assert!(
                wire.get("content")
                    .and_then(JsonValue::as_str)
                    .unwrap_or("")
                    == answer,
                "answer content must exclude reasoning"
            );
            if turn == 0 {
                let tools = assistant.tool_uses();
                assert_eq!(
                    tools.len(),
                    1,
                    "live model must call the requested tool once"
                );
                let (id, name, _) = tools[0];
                assert_eq!(name.as_str(), "lookup_secret");
                let result = Message::tool_result(id.clone(), &secret, false);
                request.messages.extend([assistant, result]);
            } else {
                assert_eq!(response.metadata.stop_reason, Some(StopReason::EndTurn));
                assert!(
                    assistant.tool_uses().is_empty(),
                    "continuation must finish without another tool call"
                );
                assert!(
                    answer.contains(&secret),
                    "answer must use the actual tool result"
                );
            }
        }
    }

    #[test]
    fn parse_text_chunk() {
        let data = r#"{"id":"gen-123","model":"anthropic/claude-sonnet-4","choices":[{"index":0,"delta":{"content":"Hello"},"finish_reason":null}]}"#;

        let mut state = StreamState::default();
        let result = parse_openrouter_event(data, &mut state);

        assert!(result.is_some());
        let events = result.unwrap().unwrap();
        // First chunk: Started + ContentBlockStart + TextDelta
        assert!(!events.is_empty());
    }

    #[test]
    fn parse_finish_chunk() {
        let data = r#"{"id":"gen-123","model":"anthropic/claude-sonnet-4","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}"#;

        let mut state = StreamState {
            started: true,
            ..Default::default()
        };
        drop(parse_openrouter_event(data, &mut state));

        // Should update stop_reason in state
        assert_eq!(state.stop_reason, Some(StopReason::EndTurn));
    }

    #[test]
    fn parse_tool_call_chunk() {
        let data = r#"{"id":"gen-123","model":"anthropic/claude-sonnet-4","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_abc","function":{"name":"read_file","arguments":""}}]},"finish_reason":null}]}"#;

        let mut state = StreamState {
            started: true,
            ..Default::default()
        };
        let result = parse_openrouter_event(data, &mut state);

        assert!(result.is_some());
        let events = result.unwrap().unwrap();
        assert!(!events.is_empty());
    }

    #[test]
    fn parse_tool_call_with_arguments() {
        let data = r#"{"id":"gen-456","model":"anthropic/claude-sonnet-4","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_xyz","function":{"name":"list_dir","arguments":"{\"path\":\"/tmp\"}"}}]},"finish_reason":null}]}"#;
        let mut state = StreamState {
            started: true,
            ..Default::default()
        };

        let result = parse_openrouter_event(data, &mut state);
        let events = result.unwrap().unwrap();

        // Should include ContentBlockStart, ToolUseStart, and ToolInputDelta
        assert!(events.iter().any(|e| matches!(
            e,
            StreamEvent::Delta(StreamDelta::ToolUseStart { name, .. })
                if name.as_str() == "list_dir"
        )));
        assert!(events.iter().any(|e| matches!(
            e,
            StreamEvent::Delta(StreamDelta::ToolInputDelta { partial_json, .. })
                if partial_json == r#"{"path":"/tmp"}"#
        )));
    }

    #[test]
    fn parse_usage_tracking() {
        let data = r#"{"id":"gen-789","model":"anthropic/claude-sonnet-4","choices":[{"index":0,"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":100,"completion_tokens":50}}"#;
        let mut state = StreamState {
            started: true,
            ..Default::default()
        };

        drop(parse_openrouter_event(data, &mut state));

        assert_eq!(state.stop_reason, Some(StopReason::EndTurn));
        let usage = state.usage.unwrap();
        assert_eq!(usage.input_tokens, 100);
        assert_eq!(usage.output_tokens, 50);
    }

    #[test]
    fn parse_malformed_json_returns_none() {
        let mut state = StreamState::default();
        assert!(parse_openrouter_event("not json", &mut state).is_none());
    }

    #[test]
    fn parse_tool_call_without_index_errors() {
        let data = r#"{"id":"gen-123","model":"anthropic/claude-sonnet-4","choices":[{"index":0,"delta":{"tool_calls":[{"id":"call_abc","function":{"name":"read_file","arguments":""}}]},"finish_reason":null}]}"#;

        let mut state = StreamState {
            started: true,
            ..Default::default()
        };

        let err = parse_openrouter_event(data, &mut state)
            .unwrap()
            .unwrap_err();

        assert!(matches!(
            err,
            StreamError::Deserialize { message, raw_data: Some(_) }
                if message == "OpenRouter tool call delta missing index"
        ));
    }
}
