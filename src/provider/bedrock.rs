//! AWS Bedrock provider implementation using the `converse_stream` API.
//!
//! Bedrock uses the AWS SDK's `ConverseStream` operation, which has its own event
//! format distinct from Anthropic's direct API. This module handles:
//! - AWS credential loading and region configuration
//! - Converting between library message types and Bedrock's `ContentBlock`/`Message` types
//! - Converting `serde_json::Value` to `aws_smithy_types::Document`
//! - Parsing `ConverseStreamOutput` events into the library's `StreamEvent` enum
//! - Inference profile support for cross-region routing

use std::collections::{HashMap, HashSet};
use std::future::Future;
use std::pin::Pin;

use aws_config::BehaviorVersion;
use aws_sdk_bedrockruntime::Client;
use aws_sdk_bedrockruntime::types::{
    ContentBlock as BedrockContentBlock, ConversationRole, ImageBlock, ImageFormat,
    ImageSource as BedrockImageSource, Message as BedrockMessage, SystemContentBlock, Tool,
    ToolConfiguration, ToolInputSchema, ToolResultBlock, ToolResultContentBlock, ToolSpecification,
    ToolUseBlock,
};
use aws_smithy_types::{Blob, Document};

use crate::config::BedrockConfig;
use crate::error::{
    AuthErrorKind, ProviderError, StreamError, StreamErrorKind, is_content_policy_message,
    is_context_window_message,
};
use crate::streaming::{
    CompletionMetadata, ContentBlockType, StopReason, StreamDelta, StreamEvent, StreamHandle,
    TokenUsage,
};
use crate::types::{
    ContentBlock, ImageMediaType, ImageSource, ModelId, ToolCallId, ToolName,
    ToolResultBlock as DriverToolResultBlock, ToolResultContent, VisionSupport,
};

use super::image_validation::{ToolImageHandling, tool_image_handling};
use super::{
    CompletionRequest, ModelInfo, Provider, ProviderCapabilities, ProviderContext, ProviderInfo,
};

/// AWS Bedrock provider
pub struct BedrockProvider {
    config: BedrockConfig,
    client: Client,
    info: ProviderInfo,
}

impl BedrockProvider {
    /// Create a new Bedrock provider
    ///
    /// This is async because it needs to load AWS credentials.
    pub async fn new(config: BedrockConfig) -> Result<Self, ProviderError> {
        // Load AWS config from environment
        let aws_config = aws_config::defaults(BehaviorVersion::latest())
            .region(aws_config::Region::new(config.region.as_str().to_owned()))
            .load()
            .await;

        let client = Client::new(&aws_config);

        let info = provider_info(&config);

        Ok(Self {
            config,
            client,
            info,
        })
    }

    /// Convert our messages to Bedrock format, merging consecutive same-role messages.
    fn convert_messages(
        &self,
        messages: &[crate::types::Message],
        target: ReasoningTarget,
        tool_images: ToolImageHandling,
    ) -> Result<Vec<BedrockMessage>, ProviderError> {
        let thinking_enabled = self.config.thinking.is_some();
        convert_messages(messages, thinking_enabled, target, tool_images)
    }

    /// Convert our tools to Bedrock format
    fn convert_tools(
        &self,
        tools: &[crate::tool::ToolDefinition],
    ) -> Result<Option<ToolConfiguration>, ProviderError> {
        if tools.is_empty() {
            return Ok(None);
        }

        let mut bedrock_tools = Vec::new();
        for t in tools {
            let schema_doc = json_to_document(&t.input_schema.to_value());

            let spec = ToolSpecification::builder()
                .name(t.name.as_str())
                .description(t.description.clone())
                .input_schema(ToolInputSchema::Json(schema_doc))
                .build()
                .map_err(|e| ProviderError::InvalidRequest {
                    provider: super::ProviderKind::Bedrock,
                    message: format!("Failed to build tool spec: {e}"),
                })?;

            bedrock_tools.push(Tool::ToolSpec(spec));
        }

        Ok(Some(
            ToolConfiguration::builder()
                .set_tools(Some(bedrock_tools))
                .build()
                .map_err(|e| ProviderError::InvalidRequest {
                    provider: super::ProviderKind::Bedrock,
                    message: format!("Failed to build tool config: {e}"),
                })?,
        ))
    }
}

/// How the target Bedrock model accepts replayed reasoning history.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ReasoningTarget {
    /// Claude-family target.
    Claude,
    /// Kimi K3 target.
    KimiK3,
    /// Target with the budget-driven replay behavior.
    Legacy,
}

impl ReasoningTarget {
    /// Resolve the replay target from the wire model. System inference-profile
    /// ARNs use their resource ID; opaque application profiles use the
    /// configured model.
    fn resolve(wire_model: &str, configured_model: &str) -> Self {
        Self::from_known_id(resolve_target_id(wire_model, configured_model))
    }

    fn from_known_id(model_id: &str) -> Self {
        if is_kimi_k3(model_id) {
            Self::KimiK3
        } else if is_claude_model(model_id) {
            Self::Claude
        } else {
            Self::Legacy
        }
    }
}

/// Wire model identifier sent to Bedrock `ConverseStream`.
fn wire_model_id(config: &BedrockConfig) -> &str {
    config
        .inference_profile
        .as_deref()
        .unwrap_or_else(|| config.model.model_id())
}

/// Resolve the underlying Bedrock model/profile identifier for capability and
/// replay decisions.
///
/// System inference-profile ARNs and foundation-model ARNs expose their
/// resource ID; opaque ARNs (such as application inference-profile or
/// provisioned-model ARNs) fall back to the configured model ID.
fn resolve_target_id<'a>(wire_model: &'a str, configured_model: &'a str) -> &'a str {
    if let Some(resource_id) =
        system_inference_profile_id(wire_model).or_else(|| foundation_model_arn_id(wire_model))
    {
        return resource_id;
    }
    if wire_model.starts_with("arn:") {
        return configured_model;
    }
    wire_model
}

/// Return the resource ID of a system inference-profile ARN.
///
/// Application inference-profile ARNs carry an opaque application ID and are
/// not system profiles.
fn system_inference_profile_id(model_id: &str) -> Option<&str> {
    if !model_id.starts_with("arn:") {
        return None;
    }
    model_id
        .split_once(":inference-profile/")
        .map(|(_, resource_id)| resource_id)
}

/// Return the model ID of a Bedrock foundation-model ARN.
fn foundation_model_arn_id(model_id: &str) -> Option<&str> {
    if !model_id.starts_with("arn:") {
        return None;
    }
    model_id
        .split_once(":foundation-model/")
        .map(|(_, resource_id)| resource_id)
}

/// Documented Kimi K3 Converse inference profile IDs.
const KIMI_K3_MODEL_IDS: &[&str] = &[
    "moonshotai.kimi-k3",
    "us.moonshotai.kimi-k3",
    "in.moonshotai.kimi-k3",
    "global.moonshotai.kimi-k3",
];

/// Claude model and inference-profile ID prefixes.
const CLAUDE_MODEL_PREFIXES: &[&str] = &[
    "anthropic.claude-",
    "us.anthropic.claude-",
    "eu.anthropic.claude-",
    "apac.anthropic.claude-",
    "global.anthropic.claude-",
    "au.anthropic.claude-",
    "jp.anthropic.claude-",
    "ca.anthropic.claude-",
    "us-gov.anthropic.claude-",
];

fn is_kimi_k3(model_id: &str) -> bool {
    KIMI_K3_MODEL_IDS.contains(&model_id)
}

fn is_claude_model(model_id: &str) -> bool {
    CLAUDE_MODEL_PREFIXES
        .iter()
        .any(|prefix| model_id.starts_with(prefix))
}

/// Claude 3.5 Haiku is text-only on AWS Bedrock.
fn is_claude_3_5_haiku(model_id: &str) -> bool {
    CLAUDE_MODEL_PREFIXES.iter().any(|prefix| {
        model_id
            .strip_prefix(prefix)
            .is_some_and(|rest| rest.starts_with("3-5-haiku"))
    })
}

/// Convert library messages to Bedrock format, merging consecutive same-role messages.
///
/// Bedrock's converse API requires strictly alternating User/Assistant roles.
/// When the model makes multiple tool calls in one response, the agent loop
/// appends a separate `Role::Tool` message per result. Since `Role::Tool` maps
/// to `ConversationRole::User`, consecutive tool-result messages must be merged
/// into a single Bedrock User message to satisfy the alternation constraint.
///
/// Claude targets replay signed reasoning and byte-valued opaque reasoning as
/// `ReasoningContent` whether or not a generation budget is configured. Kimi
/// K3 omits prior reasoning blocks and keeps visible content and tool results.
/// Other targets keep the budget-driven replay behavior.
fn convert_messages(
    messages: &[crate::types::Message],
    thinking_enabled: bool,
    target: ReasoningTarget,
    tool_images: ToolImageHandling,
) -> Result<Vec<BedrockMessage>, ProviderError> {
    // Phase 1: Convert content blocks, merging consecutive same-role entries.
    let mut pairs: Vec<(ConversationRole, Vec<BedrockContentBlock>)> = Vec::new();

    for msg in messages {
        let role = match msg.role {
            crate::types::Role::User => ConversationRole::User,
            crate::types::Role::Assistant => ConversationRole::Assistant,
            crate::types::Role::Tool => ConversationRole::User, // Tool results come as user
            crate::types::Role::System => continue,             // System handled separately
        };

        let mut content_blocks = Vec::new();

        for block in &msg.content {
            match block {
                ContentBlock::Text { text } => {
                    content_blocks.push(BedrockContentBlock::Text(text.clone()));
                }
                ContentBlock::Thinking { text } => match target {
                    ReasoningTarget::KimiK3 => continue,
                    ReasoningTarget::Claude | ReasoningTarget::Legacy => {
                        if let Some(block) = replay_thinking_block(text, None, thinking_enabled) {
                            content_blocks.push(block);
                        }
                    }
                },
                ContentBlock::SignedThinking { text, signature } => match target {
                    ReasoningTarget::KimiK3 => continue,
                    ReasoningTarget::Claude => {
                        if let Some(block) = replay_thinking_block(text, Some(signature), true) {
                            content_blocks.push(block);
                        }
                    }
                    ReasoningTarget::Legacy => {
                        if let Some(block) =
                            replay_thinking_block(text, Some(signature), thinking_enabled)
                        {
                            content_blocks.push(block);
                        }
                    }
                },
                // Anthropic redacted_thinking data is provider-specific opaque
                // text, not Bedrock raw bytes; dropped rather than reinterpreted.
                ContentBlock::RedactedThinking { .. } => continue,
                ContentBlock::OpaqueReasoning { data } => match target {
                    ReasoningTarget::KimiK3 | ReasoningTarget::Legacy => continue,
                    ReasoningTarget::Claude => {
                        content_blocks.push(redacted_reasoning_block(data.clone()));
                    }
                },
                // OpenAI Responses replay token: no Bedrock wire
                // equivalent, dropped rather than guessed at.
                ContentBlock::EncryptedReasoning { .. } => continue,
                // OpenRouter structured details have no Bedrock wire form.
                ContentBlock::OpenRouterReasoningDetails { .. } => continue,
                ContentBlock::Image { source } => {
                    content_blocks.push(BedrockContentBlock::Image(image_block(source)?));
                }
                ContentBlock::ToolUse { id, name, input } => {
                    content_blocks.push(BedrockContentBlock::ToolUse(
                        ToolUseBlock::builder()
                            .tool_use_id(id.as_str())
                            .name(name.as_str())
                            .input(Document::Object(
                                input
                                    .as_object()
                                    .map(|o| {
                                        o.iter()
                                            .map(|(k, v)| (k.clone(), json_to_document(v)))
                                            .collect()
                                    })
                                    .unwrap_or_default(),
                            ))
                            .build()
                            .map_err(|e| ProviderError::InvalidRequest {
                                provider: super::ProviderKind::Bedrock,
                                message: format!("Failed to build tool use: {e}"),
                            })?,
                    ));
                }
                ContentBlock::ToolResult {
                    tool_use_id,
                    content,
                    is_error,
                } => {
                    content_blocks.push(BedrockContentBlock::ToolResult(
                        ToolResultBlock::builder()
                            .tool_use_id(tool_use_id.as_str())
                            .set_content(Some(tool_result_content(content, tool_images)?))
                            .status(if *is_error {
                                aws_sdk_bedrockruntime::types::ToolResultStatus::Error
                            } else {
                                aws_sdk_bedrockruntime::types::ToolResultStatus::Success
                            })
                            .build()
                            .map_err(|e| ProviderError::InvalidRequest {
                                provider: super::ProviderKind::Bedrock,
                                message: format!("Failed to build tool result: {e}"),
                            })?,
                    ));
                }
            }
        }

        if content_blocks.is_empty() {
            continue;
        }

        // Merge into previous entry if same role and compatible content types,
        // otherwise push new pair. Bedrock rejects messages that mix
        // conversation blocks (Text, ToolUse) with tool result blocks in the
        // same turn on several model families.
        if let Some(last) = pairs.last_mut() {
            if last.0 == role && blocks_compatible(&last.1, &content_blocks) {
                last.1.extend(content_blocks);
                continue;
            }
        }
        pairs.push((role, content_blocks));
    }

    // Phase 2: Build BedrockMessages from accumulated pairs.
    pairs
        .into_iter()
        .map(|(role, blocks)| {
            BedrockMessage::builder()
                .role(role)
                .set_content(Some(blocks))
                .build()
                .map_err(|e| ProviderError::InvalidRequest {
                    provider: super::ProviderKind::Bedrock,
                    message: format!("Failed to build message: {e}"),
                })
        })
        .collect()
}

/// Convert serde_json::Value to AWS Document
fn json_to_document(value: &serde_json::Value) -> Document {
    match value {
        serde_json::Value::Null => Document::Null,
        serde_json::Value::Bool(b) => Document::Bool(*b),
        serde_json::Value::Number(n) => {
            if let Some(u) = n.as_u64() {
                Document::Number(aws_smithy_types::Number::PosInt(u))
            } else if let Some(i) = n.as_i64() {
                Document::Number(aws_smithy_types::Number::NegInt(i))
            } else if let Some(f) = n.as_f64() {
                Document::Number(aws_smithy_types::Number::Float(f))
            } else {
                Document::Null
            }
        }
        serde_json::Value::String(s) => Document::String(s.clone()),
        serde_json::Value::Array(arr) => {
            Document::Array(arr.iter().map(json_to_document).collect())
        }
        serde_json::Value::Object(obj) => Document::Object(
            obj.iter()
                .map(|(k, v)| (k.clone(), json_to_document(v)))
                .collect(),
        ),
    }
}

impl Provider for BedrockProvider {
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

            // ── Resolve model ID ────────────────────────────────────────
            let model_id = wire_model_id(&self.config).to_owned();

            // ── Build the Bedrock converse_stream request ────────────────
            let reasoning_target =
                ReasoningTarget::resolve(&model_id, self.config.model.model_id());
            let tool_images = tool_image_handling(&self.info, request.config.tool_image_policy);
            let messages =
                self.convert_messages(&request.messages, reasoning_target, tool_images)?;
            let mut req = self
                .client
                .converse_stream()
                .model_id(&model_id)
                .set_messages(Some(messages))
                .inference_config(
                    aws_sdk_bedrockruntime::types::InferenceConfiguration::builder()
                        .max_tokens(
                            i32::try_from(request.config.max_tokens.get()).unwrap_or(i32::MAX),
                        )
                        .set_temperature(request.config.temperature.map(|t| t.get()))
                        .set_stop_sequences(if request.config.stop_sequences.is_empty() {
                            None
                        } else {
                            Some(request.config.stop_sequences.clone())
                        })
                        .build(),
                );

            // Add system prompt
            if let Some(ref system) = request.system {
                if !system.is_empty() {
                    req = req.system(SystemContentBlock::Text(system.as_str().to_owned()));
                }
            }

            // Add tools if present
            if let Some(tool_config) = self.convert_tools(&request.tools)? {
                req = req.tool_config(tool_config);
            }

            // Add the thinking block when extended thinking is configured.
            // Kimi K3 reasons by default and must not receive a Claude budget.
            if let Some(thinking) = &self.config.thinking {
                if reasoning_target != ReasoningTarget::KimiK3 {
                    req = req.additional_model_request_fields(thinking_request_fields(
                        thinking.budget_tokens(),
                    ));
                }
            }

            // ── Send request and classify errors ────────────────────────
            let response = req.send().await.map_err(|e| {
                let msg = e.to_string();
                if msg.contains("AccessDenied") || msg.contains("UnauthorizedException") {
                    ProviderError::Auth { provider: super::ProviderKind::Bedrock, kind: AuthErrorKind::Rejected, message: msg }
                } else if msg.contains("ThrottlingException") {
                    ProviderError::RateLimited { provider: super::ProviderKind::Bedrock, retry_after: None }
                } else if msg.contains("ModelNotFound") || msg.contains("ResourceNotFoundException")
                {
                    ProviderError::ModelNotFound { provider: super::ProviderKind::Bedrock, model: model_id.clone() }
                } else if msg.contains("inference profile") || msg.contains("InferenceProfile") {
                    ProviderError::InvalidRequest { provider: super::ProviderKind::Bedrock, message: format!(
                        "Model requires an inference profile. Set BEDROCK_INFERENCE_PROFILE env var. Error: {msg}"
                    ) }
                } else if is_context_window_message(&msg) {
                    ProviderError::ContextWindowExceeded { provider: super::ProviderKind::Bedrock, message: msg, context_window: None, tokens_used: None }
                } else if is_content_policy_message(&msg) {
                    ProviderError::ContentPolicyViolation { provider: super::ProviderKind::Bedrock, message: msg }
                } else {
                    ProviderError::InvalidRequest { provider: super::ProviderKind::Bedrock, message: msg }
                }
            })?;

            // ── Wrap the SDK stream as a cancellation-aware StreamHandle ─
            let stream = response.stream;
            let cancellation = ctx.cancellation.clone();

            // Buffer for events: parse_bedrock_event can return multiple events per
            // Bedrock stream event (e.g. ContentBlockStart + ToolUseStart), so we
            // drain the buffer before fetching the next raw event.
            //
            // Buffer bound: parse_bedrock_event returns at most 2
            // events per Bedrock stream event. A tool-use start emits
            // ContentBlockStart + ToolUseStart; the first delta of a
            // block without an emitted start emits ContentBlockStart
            // + that delta; and a stop emits ContentBlockStop plus any
            // accumulated opaque reasoning delta. All other event types
            // produce 0 or 1 events. The buffer is fully drained before
            // fetching the next raw event, so it never accumulates across
            // events.
            let event_stream = futures::stream::unfold(
                (
                    stream,
                    cancellation,
                    StreamState::default(),
                    std::collections::VecDeque::new(),
                ),
                |(mut stream, cancel, mut state, mut pending)| async move {
                    // Drain pending events first
                    if let Some(event) = pending.pop_front() {
                        return Some((event, (stream, cancel, state, pending)));
                    }

                    loop {
                        if cancel.is_cancelled() {
                            return None;
                        }

                        tokio::select! {
                            biased;

                            _ = cancel.cancelled() => {
                                return None;
                            }

                            event = stream.recv() => {
                                match event {
                                    Ok(Some(event)) => {
                                        let mut events = parse_bedrock_event(event, &mut state);
                                        if events.is_empty() {
                                            // No events to emit (e.g. MessageStop); keep polling
                                            continue;
                                        }
                                        let first = events.remove(0);
                                        pending.extend(events);
                                        return Some((first, (stream, cancel, state, pending)));
                                    }
                                    Ok(None) => return None,
                                    Err(e) => {
                                        return Some((Err(StreamError::ConnectionLost { kind: StreamErrorKind::TransportError, message: e.to_string() }), (stream, cancel, state, pending)));
                                    }
                                }
                            }
                        }
                    }
                },
            );

            Ok(StreamHandle::new(
                Box::pin(event_stream),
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
            reason = "listed Bedrock model IDs are hardcoded valid constants"
        )]
        Box::pin(async move {
            // All model IDs below are hardcoded valid strings
            Ok(vec![
                ModelInfo {
                    id: ModelId::new("anthropic.claude-opus-4-5-20251101-v1:0")
                        .expect("hardcoded valid model ID"),
                    name: "Claude Opus 4.5 (Bedrock)".to_owned(),
                    context_window: Some(200_000),
                },
                ModelInfo {
                    id: ModelId::new("anthropic.claude-sonnet-4-5-20250929-v1:0")
                        .expect("hardcoded valid model ID"),
                    name: "Claude Sonnet 4.5 (Bedrock)".to_owned(),
                    context_window: Some(200_000),
                },
                ModelInfo {
                    id: ModelId::new("anthropic.claude-haiku-4-5-20251001-v1:0")
                        .expect("hardcoded valid model ID"),
                    name: "Claude Haiku 4.5 (Bedrock)".to_owned(),
                    context_window: Some(200_000),
                },
                ModelInfo {
                    id: ModelId::new("anthropic.claude-sonnet-4-20250514-v1:0")
                        .expect("hardcoded valid model ID"),
                    name: "Claude Sonnet 4 (Bedrock)".to_owned(),
                    context_window: Some(200_000),
                },
            ])
        })
    }
}

/// State for tracking stream parsing
#[derive(Default)]
struct StreamState {
    tool_call_ids: HashMap<usize, String>,
    /// Block indexes whose typed `ContentBlockStart` has been emitted.
    typed_starts: HashSet<usize>,
    /// Opaque reasoning bytes accumulated per block index.
    redacted_bytes: HashMap<usize, Vec<u8>>,
    /// Stored from MessageStop, emitted with Metadata for a single Completed event
    stop_reason: Option<StopReason>,
}

impl StreamState {
    /// Emit the `ContentBlockStart` for a block unless one was already emitted.
    /// The type comes from the first delta when the start frame supplied none.
    fn ensure_typed_start(
        &mut self,
        index: usize,
        block_type: ContentBlockType,
    ) -> Vec<Result<StreamEvent, StreamError>> {
        if self.typed_starts.insert(index) {
            vec![Ok(StreamEvent::ContentBlockStart { index, block_type })]
        } else {
            Vec::new()
        }
    }
}

/// Provider identity and capabilities for a Bedrock configuration.
fn provider_info(config: &BedrockConfig) -> ProviderInfo {
    let target_id = resolve_target_id(wire_model_id(config), config.model.model_id());
    let (vision, tool_result_images) = if is_claude_3_5_haiku(target_id) {
        // Claude 3.5 Haiku is text-only on AWS Bedrock.
        (VisionSupport::Unsupported, false)
    } else if is_claude_model(target_id) {
        (VisionSupport::Supported, true)
    } else {
        // Converse accepts user-level images on multimodal targets, but
        // non-Claude targets handled here (e.g. Kimi K3 or custom models)
        // cannot be assumed to accept `ToolResultContentBlock::Image`. They
        // follow `ToolImagePolicy` instead. Vision stays assumed supported
        // because Bedrock does not track a per-model vision catalog.
        (VisionSupport::Supported, false)
    };

    ProviderInfo {
        kind: super::ProviderKind::Bedrock,
        name: "AWS Bedrock",
        capabilities: ProviderCapabilities {
            streaming: true,
            tools: true,
            // Converse takes image bytes only, so there is no URL form.
            vision,
            image_urls: false,
            tool_result_images,
            extended_thinking: config.thinking.is_some(),
            max_context_tokens: Some(200_000),
        },
    }
}

/// An inline image as a Bedrock image block.
///
/// Converse takes raw bytes and has no URL form. A URL source is rejected by
/// request validation; the error here covers callers that skip it.
fn image_block(source: &ImageSource) -> Result<ImageBlock, ProviderError> {
    let invalid = |message: String| ProviderError::InvalidRequest {
        provider: super::ProviderKind::Bedrock,
        message,
    };
    let ImageSource::Base64 { media_type, data } = source else {
        return Err(invalid(
            "Bedrock has no URL form for images; send the image as base64 data".to_owned(),
        ));
    };
    let format = match media_type {
        ImageMediaType::Png => ImageFormat::Png,
        ImageMediaType::Jpeg => ImageFormat::Jpeg,
        ImageMediaType::Gif => ImageFormat::Gif,
        ImageMediaType::Webp => ImageFormat::Webp,
    };
    ImageBlock::builder()
        .format(format)
        .source(BedrockImageSource::Bytes(Blob::new(data.decode())))
        .build()
        .map_err(|e| invalid(format!("Failed to build image block: {e}")))
}

/// Tool result content. A result without images stays one text block; with
/// images under [`ToolImageHandling::Native`], each block maps to a text or
/// image block in order. Under any other handling, images are represented as
/// text summaries and never emitted inside `toolResult`.
fn tool_result_content(
    content: &ToolResultContent,
    tool_images: ToolImageHandling,
) -> Result<Vec<ToolResultContentBlock>, ProviderError> {
    match content {
        ToolResultContent::Blocks(blocks)
            if tool_images == ToolImageHandling::Native && content.has_images() =>
        {
            blocks
                .iter()
                .filter_map(|block| match block {
                    // Converse rejects an empty text block.
                    DriverToolResultBlock::Text { text } if text.trim().is_empty() => None,
                    DriverToolResultBlock::Text { text } => {
                        Some(Ok(ToolResultContentBlock::Text(text.clone())))
                    }
                    DriverToolResultBlock::Image { source } => {
                        Some(image_block(source).map(ToolResultContentBlock::Image))
                    }
                })
                .collect()
        }
        ToolResultContent::Text(_) | ToolResultContent::Blocks(_) => {
            Ok(vec![ToolResultContentBlock::Text(
                content.summary().into_owned(),
            )])
        }
    }
}

/// Check if two sets of content blocks can be merged into a single Bedrock message.
///
/// Bedrock rejects messages that mix conversation blocks (Text, ToolUse) with
/// tool result blocks (ToolResult) in the same turn on several model families.
fn blocks_compatible(existing: &[BedrockContentBlock], new: &[BedrockContentBlock]) -> bool {
    let existing_has_tool_result = existing
        .iter()
        .any(|b| matches!(b, BedrockContentBlock::ToolResult(_)));
    let new_has_tool_result = new
        .iter()
        .any(|b| matches!(b, BedrockContentBlock::ToolResult(_)));
    // Compatible if both are tool results, or neither is
    existing_has_tool_result == new_has_tool_result
}

/// Build the wire shape for one replayed `Thinking` block.
///
/// When `thinking_enabled` is true, the block replays as a `ReasoningContent`
/// block carrying the signature when present. Otherwise it flattens to
/// `<thinking>` text. An empty unsigned block returns `None`; a signed block
/// keeps its empty text so the signature survives.
fn replay_thinking_block(
    text: &str,
    signature: Option<&str>,
    thinking_enabled: bool,
) -> Option<BedrockContentBlock> {
    if !thinking_enabled {
        return Some(BedrockContentBlock::Text(format!(
            "<thinking>{text}</thinking>"
        )));
    }
    if text.is_empty() && signature.is_none() {
        return None;
    }
    #[allow(
        clippy::expect_used,
        reason = "text is always set by the builder call, including when empty"
    )]
    let reasoning = aws_sdk_bedrockruntime::types::ReasoningTextBlock::builder()
        .text(text)
        .set_signature(signature.map(str::to_owned))
        .build()
        .expect("text is set, the only required field");
    Some(BedrockContentBlock::ReasoningContent(
        aws_sdk_bedrockruntime::types::ReasoningContentBlock::ReasoningText(reasoning),
    ))
}

/// Build the wire shape for one opaque redacted reasoning block.
fn redacted_reasoning_block(data: Vec<u8>) -> BedrockContentBlock {
    BedrockContentBlock::ReasoningContent(
        aws_sdk_bedrockruntime::types::ReasoningContentBlock::RedactedContent(Blob::new(data)),
    )
}

/// Build the `additionalModelRequestFields` document for a configured
/// thinking budget (Claude family).
fn thinking_request_fields(budget_tokens: u32) -> Document {
    let mut thinking = std::collections::HashMap::new();
    thinking.insert("type".to_owned(), Document::String("enabled".to_owned()));
    thinking.insert(
        "budget_tokens".to_owned(),
        Document::Number(aws_smithy_types::Number::PosInt(u64::from(budget_tokens))),
    );
    let mut fields = std::collections::HashMap::new();
    fields.insert("thinking".to_owned(), Document::Object(thinking));
    Document::Object(fields)
}

/// Check if a `BedrockContentBlock` is a `ToolResult` variant (for test assertions).
#[cfg(test)]
fn is_tool_result(block: &BedrockContentBlock) -> bool {
    matches!(block, BedrockContentBlock::ToolResult(_))
}

/// Parse a Bedrock streaming event
fn parse_bedrock_event(
    event: aws_sdk_bedrockruntime::types::ConverseStreamOutput,
    state: &mut StreamState,
) -> Vec<Result<StreamEvent, StreamError>> {
    use aws_sdk_bedrockruntime::types::ConverseStreamOutput;

    // ConverseStreamOutput is #[non_exhaustive] in the AWS SDK
    #[allow(
        clippy::wildcard_enum_match_arm,
        reason = "AWS SDK enum is #[non_exhaustive]"
    )]
    match event {
        ConverseStreamOutput::MessageStart(_msg) => {
            vec![Ok(StreamEvent::Started {
                metadata: CompletionMetadata {
                    model: None,
                    stop_reason: None,
                    usage: None,
                },
            })]
        }
        ConverseStreamOutput::ContentBlockStart(block) => {
            let index = usize::try_from(block.content_block_index()).unwrap_or(0);

            if let Some(start) = block.start() {
                // ContentBlockStart is #[non_exhaustive] in the AWS SDK
                #[allow(
                    clippy::wildcard_enum_match_arm,
                    reason = "AWS SDK enum is #[non_exhaustive]"
                )]
                match start {
                    aws_sdk_bedrockruntime::types::ContentBlockStart::ToolUse(tool) => {
                        let name = match ToolName::new(tool.name()) {
                            Ok(name) => name,
                            Err(e) => {
                                return vec![Err(StreamError::Deserialize {
                                    message: format!("invalid Bedrock tool name: {e}"),
                                    raw_data: None,
                                })];
                            }
                        };

                        state
                            .tool_call_ids
                            .insert(index, tool.tool_use_id().to_owned());
                        state.typed_starts.insert(index);

                        vec![
                            Ok(StreamEvent::ContentBlockStart {
                                index,
                                block_type: ContentBlockType::ToolUse,
                            }),
                            Ok(StreamEvent::Delta(StreamDelta::ToolUseStart {
                                id: ToolCallId::new(tool.tool_use_id()),
                                name,
                            })),
                        ]
                    }
                    _ => {
                        state.typed_starts.insert(index);
                        vec![Ok(StreamEvent::ContentBlockStart {
                            index,
                            block_type: ContentBlockType::Text,
                        })]
                    }
                }
            } else {
                vec![]
            }
        }
        ConverseStreamOutput::ContentBlockDelta(delta) => {
            if let Some(d) = delta.delta() {
                let index = usize::try_from(delta.content_block_index()).unwrap_or(0);
                // ContentBlockDelta is #[non_exhaustive] in the AWS SDK
                #[allow(
                    clippy::wildcard_enum_match_arm,
                    reason = "AWS SDK enum is #[non_exhaustive]"
                )]
                match d {
                    aws_sdk_bedrockruntime::types::ContentBlockDelta::Text(text) => {
                        let mut events = state.ensure_typed_start(index, ContentBlockType::Text);
                        events.push(Ok(StreamEvent::Delta(StreamDelta::TextDelta {
                            text: text.clone(),
                        })));
                        events
                    }
                    aws_sdk_bedrockruntime::types::ContentBlockDelta::ToolUse(tool) => {
                        let Some(id) = state.tool_call_ids.get(&index) else {
                            return vec![Err(StreamError::Deserialize {
                                message: format!(
                                    "Bedrock tool input delta for unknown block index {index}"
                                ),
                                raw_data: None,
                            })];
                        };
                        vec![Ok(StreamEvent::Delta(StreamDelta::ToolInputDelta {
                            id: ToolCallId::new(id),
                            partial_json: tool.input().to_owned(),
                        }))]
                    }
                    aws_sdk_bedrockruntime::types::ContentBlockDelta::ReasoningContent(
                        reasoning,
                    ) => {
                        // ReasoningContentBlockDelta is #[non_exhaustive] in the AWS SDK
                        #[allow(
                            clippy::wildcard_enum_match_arm,
                            reason = "AWS SDK enum is #[non_exhaustive]"
                        )]
                        match reasoning {
                            aws_sdk_bedrockruntime::types::ReasoningContentBlockDelta::Text(
                                text,
                            ) => {
                                let mut events =
                                    state.ensure_typed_start(index, ContentBlockType::Thinking);
                                events.push(Ok(StreamEvent::Delta(StreamDelta::ThinkingDelta {
                                    thinking: text.clone(),
                                })));
                                events
                            }
                            aws_sdk_bedrockruntime::types::ReasoningContentBlockDelta::Signature(
                                signature,
                            ) => {
                                let mut events =
                                    state.ensure_typed_start(index, ContentBlockType::Thinking);
                                events.push(Ok(StreamEvent::Delta(StreamDelta::SignatureDelta {
                                    signature: signature.clone(),
                                })));
                                events
                            }
                            aws_sdk_bedrockruntime::types::ReasoningContentBlockDelta::RedactedContent(
                                blob,
                            ) => {
                                state
                                    .redacted_bytes
                                    .entry(index)
                                    .or_default()
                                    .extend_from_slice(blob.as_ref());
                                state.ensure_typed_start(index, ContentBlockType::Thinking)
                            }
                            _ => vec![],
                        }
                    }
                    _ => vec![],
                }
            } else {
                vec![]
            }
        }
        ConverseStreamOutput::ContentBlockStop(stop) => {
            let index = usize::try_from(stop.content_block_index()).unwrap_or(0);
            state.tool_call_ids.remove(&index);
            let mut events = state.ensure_typed_start(index, ContentBlockType::Text);
            if let Some(data) = state.redacted_bytes.remove(&index) {
                events.push(Ok(StreamEvent::Delta(StreamDelta::OpaqueReasoningDelta {
                    data,
                })));
            }
            state.typed_starts.remove(&index);
            events.push(Ok(StreamEvent::ContentBlockStop { index }));
            events
        }
        ConverseStreamOutput::MessageStop(stop) => {
            // Store stop_reason in state; emit Completed only from Metadata
            // to avoid duplicate Completed events.
            // Bedrock StopReason is #[non_exhaustive] in the AWS SDK
            #[allow(
                clippy::wildcard_enum_match_arm,
                reason = "AWS SDK enum is #[non_exhaustive]"
            )]
            let reason = match stop.stop_reason() {
                aws_sdk_bedrockruntime::types::StopReason::EndTurn => Some(StopReason::EndTurn),
                aws_sdk_bedrockruntime::types::StopReason::MaxTokens => Some(StopReason::MaxTokens),
                aws_sdk_bedrockruntime::types::StopReason::ToolUse => Some(StopReason::ToolUse),
                aws_sdk_bedrockruntime::types::StopReason::StopSequence => {
                    Some(StopReason::StopSequence)
                }
                other => {
                    // Match string representation for ContentFiltered and
                    // GuardrailIntervened variants.
                    let s = other.as_str();
                    if s == "content_filtered" || s == "guardrail_intervened" {
                        Some(StopReason::ContentFilter)
                    } else {
                        Some(StopReason::EndTurn)
                    }
                }
            };
            state.stop_reason = reason;
            vec![]
        }
        ConverseStreamOutput::Metadata(meta) => {
            let usage = meta.usage().map(|u| TokenUsage {
                input_tokens: u32::try_from(u.input_tokens()).unwrap_or(0),
                output_tokens: u32::try_from(u.output_tokens()).unwrap_or(0),
            });

            vec![Ok(StreamEvent::Completed {
                metadata: CompletionMetadata {
                    model: None,
                    stop_reason: state.stop_reason.take(),
                    usage,
                },
            })]
        }
        _ => vec![],
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{Message, Role, ToolResultContent};
    use aws_sdk_bedrockruntime::types::{
        ContentBlockDelta as BedrockContentBlockDelta,
        ContentBlockDeltaEvent as BedrockContentBlockDeltaEvent,
        ContentBlockStart as BedrockContentBlockStart,
        ContentBlockStartEvent as BedrockContentBlockStartEvent,
        ContentBlockStopEvent as BedrockContentBlockStopEvent,
        ConverseStreamOutput as BedrockConverseStreamOutput,
        ToolUseBlockDelta as BedrockToolUseBlockDelta,
        ToolUseBlockStart as BedrockToolUseBlockStart,
    };

    /// Build a simple user text message.
    fn user_msg(text: &str) -> Message {
        Message::new(Role::User, vec![ContentBlock::Text { text: text.into() }])
    }

    /// Build an assistant message with N tool_use blocks.
    fn assistant_tool_use(calls: &[(&str, &str)]) -> Message {
        let blocks = calls
            .iter()
            .map(|(id, name)| ContentBlock::ToolUse {
                id: ToolCallId::new(*id),
                name: ToolName::new(*name).unwrap(),
                input: serde_json::json!({}),
            })
            .collect();
        Message::new(Role::Assistant, blocks)
    }

    #[test]
    fn user_image_becomes_an_image_block_with_decoded_bytes() {
        use crate::types::ImageMediaType;

        let source = ImageSource::from_bytes(ImageMediaType::Webp, b"hello").unwrap();
        // An image-only user message is still sent.
        let messages = vec![Message::new(Role::User, vec![ContentBlock::image(source)])];

        let bedrock = convert_messages(
            &messages,
            false,
            ReasoningTarget::Legacy,
            ToolImageHandling::Native,
        )
        .unwrap();

        assert_eq!(bedrock.len(), 1);
        let [BedrockContentBlock::Image(image)] = bedrock[0].content() else {
            panic!("expected one image block, got {:?}", bedrock[0].content());
        };
        assert_eq!(image.format(), &ImageFormat::Webp);
        let Some(BedrockImageSource::Bytes(bytes)) = image.source() else {
            panic!("expected inline bytes");
        };
        assert_eq!(bytes.as_ref(), b"hello");
    }

    #[test]
    fn tool_result_image_is_sent_inside_the_tool_result() {
        use crate::types::ImageMediaType;

        let source = ImageSource::from_bytes(ImageMediaType::Png, b"hello").unwrap();
        let messages = vec![Message::tool_result(
            ToolCallId::new("tu1"),
            vec![
                DriverToolResultBlock::Text {
                    text: "screenshot".to_owned(),
                },
                DriverToolResultBlock::Image { source },
            ],
            false,
        )];

        let bedrock = convert_messages(
            &messages,
            false,
            ReasoningTarget::Legacy,
            ToolImageHandling::Native,
        )
        .unwrap();

        let [BedrockContentBlock::ToolResult(result)] = bedrock[0].content() else {
            panic!("expected one tool result, got {:?}", bedrock[0].content());
        };
        let [
            ToolResultContentBlock::Text(text),
            ToolResultContentBlock::Image(image),
        ] = result.content()
        else {
            panic!("expected text then image, got {:?}", result.content());
        };
        assert_eq!(text, "screenshot");
        assert_eq!(image.format(), &ImageFormat::Png);
    }

    #[test]
    fn tool_result_image_under_non_native_handling_stays_text_only() {
        use crate::types::ImageMediaType;

        let source = ImageSource::from_bytes(ImageMediaType::Png, b"hello").unwrap();
        let messages = vec![
            assistant_tool_use(&[("a", "shot")]),
            Message::tool_result(
                ToolCallId::new("a"),
                vec![
                    DriverToolResultBlock::Text {
                        text: "screenshot".to_owned(),
                    },
                    DriverToolResultBlock::Image { source },
                ],
                false,
            ),
        ];

        for handling in [
            ToolImageHandling::Marker,
            ToolImageHandling::Hoist,
            ToolImageHandling::Reject,
        ] {
            let bedrock =
                convert_messages(&messages, false, ReasoningTarget::KimiK3, handling).unwrap();

            assert_eq!(bedrock.len(), 2);
            let [BedrockContentBlock::ToolResult(result)] = bedrock[1].content() else {
                panic!("expected one tool result, got {:?}", bedrock[1].content());
            };
            assert_eq!(
                result.content(),
                &[ToolResultContentBlock::Text(
                    "screenshot\n[image: image/png, 5 bytes]".to_owned()
                )]
            );
        }
    }

    #[test]
    fn url_image_is_an_invalid_request_when_validation_is_skipped() {
        let source = ImageSource::url("https://example.com/a.png").unwrap();
        let messages = vec![Message::new(Role::User, vec![ContentBlock::image(source)])];

        let error = convert_messages(
            &messages,
            false,
            ReasoningTarget::Legacy,
            ToolImageHandling::Native,
        )
        .unwrap_err();

        assert!(
            matches!(error, ProviderError::InvalidRequest { .. }),
            "{error:?}"
        );
    }

    #[test]
    fn every_media_type_maps_to_its_bedrock_format() {
        use crate::types::ImageMediaType;

        for (media_type, format) in [
            (ImageMediaType::Png, ImageFormat::Png),
            (ImageMediaType::Jpeg, ImageFormat::Jpeg),
            (ImageMediaType::Gif, ImageFormat::Gif),
            (ImageMediaType::Webp, ImageFormat::Webp),
        ] {
            let source = ImageSource::from_bytes(media_type, b"x").unwrap();
            assert_eq!(image_block(&source).unwrap().format(), &format);
        }
    }

    /// Build a tool-result message.
    fn tool_result(tool_use_id: &str, output: &str) -> Message {
        Message::new(
            Role::Tool,
            vec![ContentBlock::ToolResult {
                tool_use_id: ToolCallId::new(tool_use_id),
                content: ToolResultContent::Text(output.into()),
                is_error: false,
            }],
        )
    }

    fn bedrock_block_stop(index: i32) -> BedrockConverseStreamOutput {
        BedrockConverseStreamOutput::ContentBlockStop(
            BedrockContentBlockStopEvent::builder()
                .content_block_index(index)
                .build()
                .unwrap(),
        )
    }

    fn bedrock_tool_start(index: i32, id: &str, name: &str) -> BedrockConverseStreamOutput {
        BedrockConverseStreamOutput::ContentBlockStart(
            BedrockContentBlockStartEvent::builder()
                .content_block_index(index)
                .start(BedrockContentBlockStart::ToolUse(
                    BedrockToolUseBlockStart::builder()
                        .tool_use_id(id)
                        .name(name)
                        .build()
                        .unwrap(),
                ))
                .build()
                .unwrap(),
        )
    }

    fn bedrock_tool_delta(index: i32, input: &str) -> BedrockConverseStreamOutput {
        BedrockConverseStreamOutput::ContentBlockDelta(
            BedrockContentBlockDeltaEvent::builder()
                .content_block_index(index)
                .delta(BedrockContentBlockDelta::ToolUse(
                    BedrockToolUseBlockDelta::builder()
                        .input(input)
                        .build()
                        .unwrap(),
                ))
                .build()
                .unwrap(),
        )
    }

    #[test]
    fn multi_tool_results_merged_into_single_user_message() {
        // Simulate: user asks, assistant calls 2 tools, 2 separate tool results
        let messages = vec![
            user_msg("List files in /tmp"),
            assistant_tool_use(&[
                ("tu1", "list_allowed_directories"),
                ("tu2", "list_directory"),
            ]),
            tool_result("tu1", "[/tmp]"),
            tool_result("tu2", "file1.txt\nfile2.txt"),
        ];

        let bedrock = convert_messages(
            &messages,
            false,
            ReasoningTarget::Legacy,
            ToolImageHandling::Native,
        )
        .unwrap();

        // Should be 3 messages: User, Assistant, User (merged tool results)
        assert_eq!(
            bedrock.len(),
            3,
            "expected 3 Bedrock messages, got {}",
            bedrock.len()
        );

        assert_eq!(bedrock[0].role(), &ConversationRole::User);
        assert_eq!(bedrock[1].role(), &ConversationRole::Assistant);
        assert_eq!(bedrock[2].role(), &ConversationRole::User);

        // The merged User message should contain both tool results
        let merged_content = bedrock[2].content();
        assert_eq!(
            merged_content.len(),
            2,
            "merged message should have 2 content blocks"
        );
        assert!(merged_content.iter().all(is_tool_result));
    }

    #[test]
    fn single_tool_result_not_merged_with_prior_user() {
        // Single tool call: should still produce alternating roles
        let messages = vec![
            user_msg("What time is it?"),
            assistant_tool_use(&[("tu1", "get_time")]),
            tool_result("tu1", "12:00"),
        ];

        let bedrock = convert_messages(
            &messages,
            false,
            ReasoningTarget::Legacy,
            ToolImageHandling::Native,
        )
        .unwrap();

        assert_eq!(bedrock.len(), 3);
        assert_eq!(bedrock[0].role(), &ConversationRole::User);
        assert_eq!(bedrock[1].role(), &ConversationRole::Assistant);
        assert_eq!(bedrock[2].role(), &ConversationRole::User);

        // Single tool result, no merging needed
        assert_eq!(bedrock[2].content().len(), 1);
    }

    #[test]
    fn system_messages_skipped() {
        let messages = vec![
            Message::new(
                Role::System,
                vec![ContentBlock::Text {
                    text: "You are helpful.".into(),
                }],
            ),
            user_msg("Hello"),
        ];

        let bedrock = convert_messages(
            &messages,
            false,
            ReasoningTarget::Legacy,
            ToolImageHandling::Native,
        )
        .unwrap();

        assert_eq!(bedrock.len(), 1);
        assert_eq!(bedrock[0].role(), &ConversationRole::User);
    }

    #[test]
    fn json_to_document_all_types() {
        use aws_smithy_types::Document;

        // Null
        assert!(matches!(
            json_to_document(&serde_json::json!(null)),
            Document::Null
        ));

        // Bool
        assert!(matches!(
            json_to_document(&serde_json::json!(true)),
            Document::Bool(true)
        ));
        assert!(matches!(
            json_to_document(&serde_json::json!(false)),
            Document::Bool(false)
        ));

        // Positive integer
        match json_to_document(&serde_json::json!(42)) {
            Document::Number(n) => assert!((n.to_f64_lossy() - 42.0).abs() < f64::EPSILON),
            other @ (Document::Object(_)
            | Document::Array(_)
            | Document::String(_)
            | Document::Bool(_)
            | Document::Null) => panic!("expected Number, got {other:?}"),
        }

        // Negative integer
        match json_to_document(&serde_json::json!(-7)) {
            Document::Number(n) => assert!((n.to_f64_lossy() - -7.0).abs() < f64::EPSILON),
            other @ (Document::Object(_)
            | Document::Array(_)
            | Document::String(_)
            | Document::Bool(_)
            | Document::Null) => panic!("expected Number, got {other:?}"),
        }

        // Float
        match json_to_document(&serde_json::json!(2.72)) {
            Document::Number(n) => assert!((n.to_f64_lossy() - 2.72).abs() < f64::EPSILON),
            other @ (Document::Object(_)
            | Document::Array(_)
            | Document::String(_)
            | Document::Bool(_)
            | Document::Null) => panic!("expected Number, got {other:?}"),
        }

        // String
        match json_to_document(&serde_json::json!("hello")) {
            Document::String(s) => assert_eq!(s, "hello"),
            other @ (Document::Object(_)
            | Document::Array(_)
            | Document::Number(_)
            | Document::Bool(_)
            | Document::Null) => panic!("expected String, got {other:?}"),
        }

        // Array
        match json_to_document(&serde_json::json!([1, "two", null])) {
            Document::Array(arr) => assert_eq!(arr.len(), 3),
            other @ (Document::Object(_)
            | Document::Number(_)
            | Document::String(_)
            | Document::Bool(_)
            | Document::Null) => panic!("expected Array, got {other:?}"),
        }

        // Nested object
        match json_to_document(&serde_json::json!({"key": "value", "nested": {"a": 1}})) {
            Document::Object(map) => {
                assert!(map.contains_key("key"));
                assert!(map.contains_key("nested"));
            }
            other @ (Document::Array(_)
            | Document::Number(_)
            | Document::String(_)
            | Document::Bool(_)
            | Document::Null) => panic!("expected Object, got {other:?}"),
        }
    }

    #[test]
    fn text_and_tool_result_not_merged() {
        // If a User text message is adjacent to a Tool result (shouldn't happen
        // in practice, but guard against it), they must NOT be merged because
        // Bedrock rejects messages mixing conversation and tool result blocks.
        let messages = vec![user_msg("Hello"), tool_result("tu1", "result")];
        let bedrock = convert_messages(
            &messages,
            false,
            ReasoningTarget::Legacy,
            ToolImageHandling::Native,
        )
        .unwrap();
        // Should be 2 separate messages, not merged
        assert_eq!(bedrock.len(), 2);
        assert_eq!(bedrock[0].role(), &ConversationRole::User);
        assert_eq!(bedrock[1].role(), &ConversationRole::User);
    }

    #[test]
    fn parser_emits_tool_start_and_tracks_index() {
        let mut state = StreamState::default();

        let events = parse_bedrock_event(bedrock_tool_start(2, "toolu_1", "get_time"), &mut state);

        assert_eq!(events.len(), 2);
        assert!(matches!(
            events[0].as_ref().unwrap(),
            StreamEvent::ContentBlockStart {
                index: 2,
                block_type: ContentBlockType::ToolUse,
            }
        ));
        assert!(matches!(
            events[1].as_ref().unwrap(),
            StreamEvent::Delta(StreamDelta::ToolUseStart { id, name })
                if id.as_str() == "toolu_1" && name.as_str() == "get_time"
        ));
        assert_eq!(
            state.tool_call_ids.get(&2).map(String::as_str),
            Some("toolu_1")
        );
    }

    #[test]
    fn parser_routes_tool_input_delta_by_block_index() {
        let mut state = StreamState::default();
        parse_bedrock_event(bedrock_tool_start(0, "toolu_1", "first_tool"), &mut state);
        parse_bedrock_event(bedrock_tool_start(1, "toolu_2", "second_tool"), &mut state);

        let events = parse_bedrock_event(bedrock_tool_delta(1, "{\"city\":"), &mut state);

        assert_eq!(events.len(), 1);
        assert!(matches!(
            events[0].as_ref().unwrap(),
            StreamEvent::Delta(StreamDelta::ToolInputDelta { id, partial_json })
                if id.as_str() == "toolu_2" && partial_json == "{\"city\":"
        ));
    }

    #[test]
    fn parser_rejects_tool_input_delta_for_unknown_index() {
        let mut state = StreamState::default();

        let events = parse_bedrock_event(bedrock_tool_delta(7, "{}"), &mut state);

        assert_eq!(events.len(), 1);
        assert!(matches!(
            events[0].as_ref().unwrap_err(),
            StreamError::Deserialize { message, raw_data: None }
                if message.contains("unknown block index 7")
        ));
    }

    // -------------------------------------------------------------------
    // Reasoning capture, replay shape, and the thinking request field
    // -------------------------------------------------------------------

    use aws_sdk_bedrockruntime::types::ReasoningContentBlockDelta as BedrockReasoningContentBlockDelta;

    fn bedrock_reasoning_delta(
        delta: BedrockReasoningContentBlockDelta,
    ) -> BedrockConverseStreamOutput {
        BedrockConverseStreamOutput::ContentBlockDelta(
            BedrockContentBlockDeltaEvent::builder()
                .content_block_index(0)
                .delta(BedrockContentBlockDelta::ReasoningContent(delta))
                .build()
                .unwrap(),
        )
    }

    fn reasoning_text_delta(text: &str) -> BedrockReasoningContentBlockDelta {
        BedrockReasoningContentBlockDelta::Text(text.to_owned())
    }

    fn reasoning_signature_delta(signature: &str) -> BedrockReasoningContentBlockDelta {
        BedrockReasoningContentBlockDelta::Signature(signature.to_owned())
    }

    /// A reasoning text delta surfaces as a ThinkingDelta after its typed start.
    #[test]
    fn reasoning_text_delta_surfaces_as_thinking_delta() {
        let mut state = StreamState::default();
        let events = parse_bedrock_event(
            bedrock_reasoning_delta(reasoning_text_delta("91 is not prime")),
            &mut state,
        );
        assert_eq!(
            events.len(),
            2,
            "the first reasoning delta emits its typed start",
        );
        assert!(matches!(
            &events[0],
            Ok(StreamEvent::ContentBlockStart {
                index: 0,
                block_type: ContentBlockType::Thinking,
            })
        ));
        match events.into_iter().nth(1).unwrap().unwrap() {
            StreamEvent::Delta(StreamDelta::ThinkingDelta { thinking }) => {
                assert_eq!(thinking, "91 is not prime");
            }
            other => panic!("expected ThinkingDelta, got {other:?}"),
        }
    }

    /// A reasoning signature delta surfaces as a SignatureDelta after its
    /// typed start: the stream vocabulary carries it so downstream
    /// accumulation can retain it.
    #[test]
    fn reasoning_signature_delta_surfaces_as_signature_delta() {
        let mut state = StreamState::default();
        let events = parse_bedrock_event(
            bedrock_reasoning_delta(reasoning_signature_delta("sig-1")),
            &mut state,
        );
        assert_eq!(
            events.len(),
            2,
            "the first reasoning delta emits its typed start",
        );
        assert!(matches!(
            &events[0],
            Ok(StreamEvent::ContentBlockStart {
                index: 0,
                block_type: ContentBlockType::Thinking,
            })
        ));
        match events.into_iter().nth(1).unwrap().unwrap() {
            StreamEvent::Delta(StreamDelta::SignatureDelta { signature }) => {
                assert_eq!(signature, "sig-1");
            }
            other => panic!("expected SignatureDelta, got {other:?}"),
        }
    }

    /// Redacted reasoning chunks wait for the block stop and then emit one
    /// opaque delta with the accumulated bytes.
    #[test]
    fn redacted_reasoning_chunks_emit_one_opaque_delta_at_stop() {
        let mut state = StreamState::default();
        let first = parse_bedrock_event(
            bedrock_reasoning_delta(BedrockReasoningContentBlockDelta::RedactedContent(
                aws_smithy_types::Blob::new(vec![0xff, 0x00]),
            )),
            &mut state,
        );
        assert!(matches!(
            &first[0],
            Ok(StreamEvent::ContentBlockStart {
                index: 0,
                block_type: ContentBlockType::Thinking,
            })
        ));

        let second = parse_bedrock_event(
            bedrock_reasoning_delta(BedrockReasoningContentBlockDelta::RedactedContent(
                aws_smithy_types::Blob::new(vec![0x80, 0xfe]),
            )),
            &mut state,
        );
        assert!(second.is_empty(), "later chunks wait for the block stop");

        let stop = parse_bedrock_event(bedrock_block_stop(0), &mut state);
        assert_eq!(stop.len(), 2);
        match &stop[0] {
            Ok(StreamEvent::Delta(StreamDelta::OpaqueReasoningDelta { data })) => {
                assert_eq!(data, &vec![0xff, 0x00, 0x80, 0xfe]);
            }
            other => panic!("expected opaque reasoning delta, got {other:?}"),
        }
        assert!(matches!(
            &stop[1],
            Ok(StreamEvent::ContentBlockStop { index: 0 })
        ));
    }

    /// With thinking configured, a replayed Thinking block becomes a
    /// ReasoningContent block carrying the text.
    #[test]
    fn thinking_replays_as_reasoning_content_when_configured() {
        let messages = vec![Message::new(
            Role::Assistant,
            vec![ContentBlock::Thinking {
                text: "7 times 13".to_owned(),
            }],
        )];

        let bedrock = convert_messages(
            &messages,
            true,
            ReasoningTarget::Legacy,
            ToolImageHandling::Native,
        )
        .unwrap();
        let block = &bedrock[0].content()[0];
        match block {
            BedrockContentBlock::ReasoningContent(reasoning) => {
                let text = reasoning.as_reasoning_text().unwrap();
                assert_eq!(text.text(), "7 times 13");
                assert_eq!(
                    text.signature(),
                    None,
                    "signature is not stored on Thinking content blocks"
                );
            }
            other => panic!("expected ReasoningContent, got {other:?}"),
        }
    }

    /// Without thinking configured, a replayed Thinking block keeps the
    /// historical text flattening.
    #[test]
    fn thinking_replays_as_text_flattening_when_not_configured() {
        let messages = vec![Message::new(
            Role::Assistant,
            vec![ContentBlock::Thinking {
                text: "7 times 13".to_owned(),
            }],
        )];

        let bedrock = convert_messages(
            &messages,
            false,
            ReasoningTarget::Legacy,
            ToolImageHandling::Native,
        )
        .unwrap();
        let block = &bedrock[0].content()[0];
        match block {
            BedrockContentBlock::Text(text) => {
                assert_eq!(text, "<thinking>7 times 13</thinking>");
            }
            other => panic!("expected flattened text, got {other:?}"),
        }
    }

    /// An unsigned empty text block has no replayable content and is dropped.
    #[test]
    fn empty_unsigned_thinking_replays_no_block() {
        let messages = vec![Message::new(
            Role::Assistant,
            vec![ContentBlock::Thinking {
                text: String::new(),
            }],
        )];

        let bedrock = convert_messages(
            &messages,
            true,
            ReasoningTarget::Legacy,
            ToolImageHandling::Native,
        )
        .unwrap();
        assert!(
            bedrock.is_empty(),
            "an unsigned empty reasoning block must not reach Bedrock",
        );
    }

    /// Without thinking configured, an empty signed block keeps the
    /// historical flattening rather than becoming an empty reasoning block.
    #[test]
    fn empty_signed_thinking_flattens_when_not_configured() {
        let messages = vec![Message::new(
            Role::Assistant,
            vec![ContentBlock::SignedThinking {
                text: String::new(),
                signature: "sig-1".to_owned(),
            }],
        )];

        let bedrock = convert_messages(
            &messages,
            false,
            ReasoningTarget::Legacy,
            ToolImageHandling::Native,
        )
        .unwrap();
        assert_eq!(
            bedrock[0].content()[0],
            BedrockContentBlock::Text("<thinking></thinking>".to_owned()),
        );
    }

    #[test]
    fn reasoning_target_matches_exact_k3_and_claude_ids() {
        for id in [
            "moonshotai.kimi-k3",
            "us.moonshotai.kimi-k3",
            "in.moonshotai.kimi-k3",
            "global.moonshotai.kimi-k3",
        ] {
            assert_eq!(
                ReasoningTarget::from_known_id(id),
                ReasoningTarget::KimiK3,
                "documented K3 ID {id} must select the K3 target",
            );
        }
        assert_eq!(
            ReasoningTarget::from_known_id("us.moonshotai.kimi-k2"),
            ReasoningTarget::Legacy,
        );
        assert_eq!(
            ReasoningTarget::from_known_id("my-anthropic.claude-fake"),
            ReasoningTarget::Legacy,
            "a Claude prefix inside another name must not select Claude",
        );
        assert_eq!(
            ReasoningTarget::from_known_id("anthropic.claude-sonnet-4-20250514-v1:0"),
            ReasoningTarget::Claude,
        );
        assert_eq!(
            ReasoningTarget::from_known_id("us.anthropic.claude-sonnet-4-6"),
            ReasoningTarget::Claude,
        );
        assert_eq!(
            ReasoningTarget::from_known_id("global.anthropic.claude-sonnet-4-6"),
            ReasoningTarget::Claude,
        );

        let application =
            "arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/opaque";
        assert_eq!(
            ReasoningTarget::resolve(application, "global.moonshotai.kimi-k3"),
            ReasoningTarget::KimiK3,
            "an application profile falls back to the configured K3 model",
        );
        assert_eq!(
            ReasoningTarget::resolve(application, "us.anthropic.claude-sonnet-4-6"),
            ReasoningTarget::Claude,
            "an application profile falls back to the configured Claude model",
        );

        let system_k3 =
            "arn:aws:bedrock:us-east-1:123456789012:inference-profile/us.moonshotai.kimi-k3";
        assert_eq!(
            ReasoningTarget::resolve(system_k3, "us.anthropic.claude-sonnet-4-6"),
            ReasoningTarget::KimiK3,
            "a system inference-profile ARN must use its resource ID",
        );
        let system_claude = "arn:aws:bedrock:us-east-1:123456789012:inference-profile/us.anthropic.claude-sonnet-4-6";
        assert_eq!(
            ReasoningTarget::resolve(system_claude, "us.moonshotai.kimi-k3"),
            ReasoningTarget::Claude,
            "a system Claude ARN must use its resource ID",
        );
        let system_k2 =
            "arn:aws:bedrock:us-east-1:123456789012:inference-profile/us.moonshotai.kimi-k2";
        assert_eq!(
            ReasoningTarget::resolve(system_k2, "us.anthropic.claude-sonnet-4-6"),
            ReasoningTarget::Legacy,
            "an explicit system legacy ID must win over the configured model",
        );
        let application_k3_like = "arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/us.moonshotai.kimi-k3";
        assert_eq!(
            ReasoningTarget::resolve(application_k3_like, "us.anthropic.claude-sonnet-4-6"),
            ReasoningTarget::Claude,
            "an application profile resource ID must not be treated as a model",
        );

        assert_eq!(
            ReasoningTarget::resolve(
                "global.moonshotai.kimi-k3",
                "us.anthropic.claude-sonnet-4-6"
            ),
            ReasoningTarget::KimiK3,
            "a known bare wire model wins over the configured model",
        );
    }

    #[test]
    fn kimi_k3_omits_reasoning_and_keeps_visible_and_tool_blocks() {
        let history = vec![Message::new(
            Role::Assistant,
            vec![
                ContentBlock::Thinking {
                    text: "unsigned".to_owned(),
                },
                ContentBlock::SignedThinking {
                    text: "plan".to_owned(),
                    signature: "sig".to_owned(),
                },
                ContentBlock::OpaqueReasoning {
                    data: vec![0xff, 0x00],
                },
                ContentBlock::Text {
                    text: "ANSWER".to_owned(),
                },
                ContentBlock::ToolUse {
                    id: ToolCallId::new("toolu_1"),
                    name: ToolName::new("echo").unwrap(),
                    input: serde_json::json!({"x": 1}),
                },
            ],
        )];
        let original = history.clone();

        let bedrock = convert_messages(
            &history,
            true,
            ReasoningTarget::KimiK3,
            ToolImageHandling::Hoist,
        )
        .unwrap();
        let blocks = bedrock[0].content();
        assert_eq!(
            blocks.len(),
            2,
            "K3 must keep only visible text and the tool call",
        );
        assert!(matches!(&blocks[0], BedrockContentBlock::Text(text) if text == "ANSWER"));
        assert!(matches!(&blocks[1], BedrockContentBlock::ToolUse(tool) if tool.name() == "echo"));
        assert_eq!(
            history, original,
            "outbound conversion must not mutate persisted history",
        );
    }

    #[test]
    fn claude_signed_reasoning_replays_without_a_budget() {
        let messages = vec![Message::new(
            Role::Assistant,
            vec![ContentBlock::SignedThinking {
                text: "plan".to_owned(),
                signature: "sig-1".to_owned(),
            }],
        )];

        let bedrock = convert_messages(
            &messages,
            false,
            ReasoningTarget::Claude,
            ToolImageHandling::Native,
        )
        .unwrap();
        let reasoning = bedrock[0].content()[0]
            .as_reasoning_content()
            .unwrap()
            .as_reasoning_text()
            .unwrap();
        assert_eq!(reasoning.text(), "plan");
        assert_eq!(reasoning.signature(), Some("sig-1"));
    }

    #[test]
    fn provider_redacted_string_is_omitted_for_every_target() {
        for target in [
            ReasoningTarget::Claude,
            ReasoningTarget::KimiK3,
            ReasoningTarget::Legacy,
        ] {
            for thinking_enabled in [false, true] {
                let messages = vec![Message::new(
                    Role::Assistant,
                    vec![
                        ContentBlock::RedactedThinking {
                            data: "opaque".to_owned(),
                        },
                        ContentBlock::Text {
                            text: "ANSWER".to_owned(),
                        },
                    ],
                )];

                let bedrock = convert_messages(
                    &messages,
                    thinking_enabled,
                    target,
                    ToolImageHandling::Native,
                )
                .unwrap();
                assert_eq!(
                    bedrock[0].content().len(),
                    1,
                    "provider redacted text must stay omitted for {target:?}",
                );
                assert!(
                    matches!(&bedrock[0].content()[0], BedrockContentBlock::Text(text) if text == "ANSWER"),
                );
            }
        }
    }

    #[test]
    fn claude_preserves_signed_and_opaque_reasoning_order_without_a_budget() {
        let messages = vec![Message::new(
            Role::Assistant,
            vec![
                ContentBlock::SignedThinking {
                    text: "plan".to_owned(),
                    signature: "sig".to_owned(),
                },
                ContentBlock::RedactedThinking {
                    data: "opaque".to_owned(),
                },
                ContentBlock::OpaqueReasoning {
                    data: vec![0xff, 0x00],
                },
                ContentBlock::Text {
                    text: "ANSWER".to_owned(),
                },
                ContentBlock::ToolUse {
                    id: ToolCallId::new("toolu_1"),
                    name: ToolName::new("echo").unwrap(),
                    input: serde_json::json!({"x": 1}),
                },
            ],
        )];

        let bedrock = convert_messages(
            &messages,
            false,
            ReasoningTarget::Claude,
            ToolImageHandling::Native,
        )
        .unwrap();
        let blocks = bedrock[0].content();
        assert_eq!(
            blocks.len(),
            4,
            "provider redacted text is omitted; signed, opaque, text, and tool remain",
        );
        let signed = blocks[0]
            .as_reasoning_content()
            .unwrap()
            .as_reasoning_text()
            .unwrap();
        assert_eq!(signed.text(), "plan");
        assert_eq!(signed.signature(), Some("sig"));
        let byte_redacted = blocks[1]
            .as_reasoning_content()
            .unwrap()
            .as_redacted_content()
            .unwrap();
        assert_eq!(byte_redacted.as_ref(), &[0xff, 0x00]);
        assert!(matches!(&blocks[2], BedrockContentBlock::Text(text) if text == "ANSWER"));
        assert!(matches!(&blocks[3], BedrockContentBlock::ToolUse(tool) if tool.name() == "echo"));
    }

    #[test]
    fn thinking_request_fields_shape() {
        let Document::Object(fields) = thinking_request_fields(2048) else {
            panic!("expected an object document");
        };
        let Document::Object(thinking) = fields.get("thinking").unwrap() else {
            panic!("expected a thinking object");
        };
        assert_eq!(
            thinking.get("type"),
            Some(&Document::String("enabled".to_owned()))
        );
        assert_eq!(
            thinking.get("budget_tokens"),
            Some(&Document::Number(aws_smithy_types::Number::PosInt(2048)))
        );
    }
}

#[cfg(test)]
mod replay_tests;
