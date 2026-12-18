//! Streaming types for LLM completions.
//!
//! This module provides the event-driven streaming infrastructure:
//! - [`StreamEvent`] -- lifecycle events emitted during streaming (started, delta, completed)
//! - [`StreamDelta`] -- incremental content updates (text, thinking, tool use)
//! - [`StreamHandle`] -- owned handle to a running stream with cancellation support
//! - [`CollectedResponse`] -- accumulator that assembles deltas into complete content blocks
//! - [`CompletionStream`] -- the underlying `Pin<Box<dyn Stream>>` type alias
//!
//! All providers emit the same `StreamEvent` types, so consumers write
//! provider-agnostic streaming code.

use std::collections::HashMap;
use std::pin::Pin;
use std::task::{Context, Poll};

use futures::Stream;
use serde::{Deserialize, Serialize};
use serde_json::Value as JsonValue;
use tokio_util::sync::CancellationToken;

use crate::error::StreamError;
use crate::types::{ContentBlock, CorrelationId, ModelId, ToolCallId, ToolName};

/// Incremental content during streaming
#[derive(Debug, Clone)]
#[non_exhaustive]
pub enum StreamDelta {
    /// Text content being generated
    TextDelta { text: String },

    /// Thinking/reasoning content (Claude extended thinking, OpenAI o1/o3)
    ThinkingDelta { thinking: String },

    /// Thinking block signature (Claude extended thinking)
    SignatureDelta { signature: String },

    /// Complete opaque safety-flagged reasoning payload (Claude redacted
    /// thinking). Each delta is a whole value, not an incremental chunk.
    RedactedThinkingDelta { data: String },

    /// Opaque reasoning payload with arbitrary bytes.
    OpaqueReasoningDelta { data: Vec<u8> },

    /// A fully materialized reasoning item (OpenAI Responses encrypted
    /// reasoning). Atomic, not incremental: the whole replayable item
    /// arrives at once when the request asked for encrypted content.
    ReasoningItemDelta { id: String, encrypted: String },

    /// Start of a tool use block
    ToolUseStart { id: ToolCallId, name: ToolName },

    /// Incremental JSON input for a tool call
    ToolInputDelta {
        id: ToolCallId,
        partial_json: String,
    },
}

/// Stream events with proper block lifecycle
#[derive(Debug, Clone)]
#[non_exhaustive]
pub enum StreamEvent {
    /// Stream started, initial metadata
    Started { metadata: CompletionMetadata },

    /// Content block started (needed to know block type before deltas)
    ContentBlockStart {
        index: usize,
        block_type: ContentBlockType,
    },

    /// Incremental content
    Delta(StreamDelta),

    /// Content block finished
    ContentBlockStop { index: usize },

    /// Authoritative complete block, in provider output order.
    ///
    /// Responses emits these from its terminal output array. `index` is
    /// a consecutive zero-based ordinal independent of the live
    /// `ContentBlockStart` and `ContentBlockStop` indexes. Collectors
    /// replace provisional delta content with this sequence.
    BlockComplete { index: usize, block: ContentBlock },

    /// Stream completed successfully
    Completed { metadata: CompletionMetadata },

    /// Stream error
    Error { error: StreamError },
}

/// Type of content block
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ContentBlockType {
    Text,
    Thinking,
    ToolUse,
}

/// Metadata about a completion, available at stream start and end.
#[derive(Debug, Clone, Default)]
#[non_exhaustive]
pub struct CompletionMetadata {
    /// The model that generated this completion (provider-reported).
    ///
    /// Uses `ModelId` to maintain the newtype pattern. Providers convert
    /// API-returned model strings via `ModelId::new().ok()`, so this is
    /// `None` if the provider doesn't report a model or if the reported
    /// string fails validation.
    pub model: Option<ModelId>,
    /// Why the completion stopped (end of turn, max tokens, tool use, etc.).
    pub stop_reason: Option<StopReason>,
    /// Token usage statistics (input and output token counts).
    pub usage: Option<TokenUsage>,
}

/// Reason the completion stopped
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum StopReason {
    EndTurn,
    MaxTokens,
    ToolUse,
    StopSequence,
    /// The provider's content filter triggered, blocking further output.
    ContentFilter,
}

/// Token usage information reported by the provider.
#[derive(Debug, Clone, Copy, Default)]
pub struct TokenUsage {
    /// Number of tokens in the input (prompt + message history).
    pub input_tokens: u32,
    /// Number of tokens generated in the output.
    pub output_tokens: u32,
}

/// Pending tool use accumulator
#[derive(Debug, Clone)]
struct PendingToolUse {
    id: ToolCallId,
    name: ToolName,
    input_json: String,
}

/// Pending redaction payload in its provider-native form.
#[derive(Debug, Clone)]
enum PendingRedactionPayload {
    /// Provider text payload.
    Text(String),
    /// Provider byte payload.
    Bytes(Vec<u8>),
}

/// Fully collected response from streaming.
///
/// Built by accumulating [`StreamDelta`]s via [`apply_delta`](Self::apply_delta) and
/// [`finalize_block`](Self::finalize_block), or by calling [`StreamHandle::collect`].
///
/// # Example
///
/// ```
/// use agent_driver::streaming::{CollectedResponse, StreamDelta, ContentBlockType};
///
/// let mut response = CollectedResponse::new();
/// response.apply_delta(StreamDelta::TextDelta { text: "Hello!".into() });
/// response.finalize_block(0, ContentBlockType::Text);
/// assert_eq!(response.text(), "Hello!");
/// ```
#[derive(Debug, Clone, Default)]
pub struct CollectedResponse {
    /// The accumulated content blocks (text, thinking, tool use).
    pub content: Vec<ContentBlock>,
    /// Metadata from the completion (model, stop reason, token usage).
    pub metadata: CompletionMetadata,
    // Internal: accumulation state for streaming
    pending_text: String,
    pending_thinking: String,
    /// Signature chunks for the current thinking block, concatenated in
    /// arrival order. Empty means the block is unsigned.
    pending_signature: String,
    /// Pending redaction payload for the current block. `Some` means the
    /// block is redacted, even when the payload is empty.
    pending_redaction: Option<Box<PendingRedactionPayload>>,
    /// Replayable reasoning items, buffered so the flushed order is
    /// deterministic (reasoning precedes its message content, matching
    /// how reasoning streams arrive before the answer).
    pending_reasoning: Vec<ContentBlock>,
    pending_tool_uses: HashMap<ToolCallId, PendingToolUse>,
    pending_tool_index: Option<usize>,
    tool_block_indices: HashMap<usize, ToolCallId>,
}

impl CollectedResponse {
    /// Create an empty response
    pub fn new() -> Self {
        Self::default()
    }

    /// Record that a `ContentBlockStart` with a tool-use block type was seen
    /// at the given index. The next `ToolUseStart` delta will be associated
    /// with this index so that a later `ContentBlockStop` at the same index
    /// finalizes the correct pending tool.
    pub fn start_tool_block(&mut self, index: usize) {
        self.pending_tool_index = Some(index);
    }

    /// Apply a stream delta to accumulate content
    pub fn apply_delta(&mut self, delta: StreamDelta) {
        match delta {
            StreamDelta::TextDelta { text } => {
                self.pending_text.push_str(&text);
            }
            StreamDelta::ThinkingDelta { thinking } => {
                self.pending_thinking.push_str(&thinking);
            }
            StreamDelta::ToolUseStart { id, name } => {
                // Associate the tool id with the most recently started tool-use
                // block index so we can finalize the right tool when the matching
                // ContentBlockStop arrives. If a tool with the same id is already
                // pending, finalize it defensively (should not happen in normal
                // provider event streams).
                if let Some(index) = self.pending_tool_index.take() {
                    self.tool_block_indices.insert(index, id.clone());
                }
                if let Some(prev) = self.pending_tool_uses.remove(&id) {
                    let input = serde_json::from_str(&prev.input_json)
                        .unwrap_or_else(|_| serde_json::json!({}));
                    self.content.push(ContentBlock::ToolUse {
                        id: prev.id,
                        name: prev.name,
                        input,
                    });
                }
                let pending_id = id.clone();
                self.pending_tool_uses.insert(
                    id,
                    PendingToolUse {
                        id: pending_id,
                        name,
                        input_json: String::new(),
                    },
                );
            }
            StreamDelta::ToolInputDelta { id, partial_json } => {
                if let Some(pending) = self.pending_tool_uses.get_mut(&id) {
                    pending.input_json.push_str(&partial_json);
                }
            }
            StreamDelta::SignatureDelta { signature } => {
                // Signature chunks belong to the current thinking block and
                // are concatenated in arrival order; block ownership is
                // settled when that block finalizes.
                self.pending_signature.push_str(&signature);
            }
            StreamDelta::RedactedThinkingDelta { data } => {
                // A pending byte payload wins over later text.
                if !matches!(
                    self.pending_redaction.as_deref(),
                    Some(PendingRedactionPayload::Bytes(_))
                ) {
                    self.pending_redaction = Some(Box::new(PendingRedactionPayload::Text(data)));
                }
            }
            StreamDelta::OpaqueReasoningDelta { data } => {
                if let Some(PendingRedactionPayload::Bytes(existing)) =
                    self.pending_redaction.as_deref_mut()
                {
                    existing.extend_from_slice(&data);
                } else {
                    self.pending_redaction = Some(Box::new(PendingRedactionPayload::Bytes(data)));
                }
            }
            StreamDelta::ReasoningItemDelta { id, encrypted } => {
                // Atomic replayable reasoning item: buffered whole, and
                // flushed ahead of the message text it precedes.
                self.pending_reasoning
                    .push(ContentBlock::EncryptedReasoning { id, encrypted });
            }
        }
    }

    /// Finalize a content block (called on ContentBlockStop)
    pub fn finalize_block(&mut self, index: usize, block_type: ContentBlockType) {
        match block_type {
            ContentBlockType::Text if !self.pending_text.is_empty() => {
                self.content.push(ContentBlock::Text {
                    text: std::mem::take(&mut self.pending_text),
                });
            }
            ContentBlockType::Thinking => self.push_pending_thinking(),
            ContentBlockType::ToolUse => {
                if let Some(id) = self.tool_block_indices.remove(&index) {
                    if let Some(pending) = self.pending_tool_uses.remove(&id) {
                        // Fallback to empty object if accumulated JSON fragments are incomplete
                        // (e.g., stream interrupted mid-tool-input).
                        let input = serde_json::from_str(&pending.input_json)
                            .unwrap_or_else(|_| serde_json::json!({}));
                        self.content.push(ContentBlock::ToolUse {
                            id: pending.id,
                            name: pending.name,
                            input,
                        });
                    }
                }
            }
            // Guard-failed fallthrough: empty pending text
            ContentBlockType::Text => {}
        }
    }

    /// Push the pending thinking-family block, if any.
    ///
    /// A pending redaction payload wins over text and signatures. A signature
    /// turns the block into signed thinking even when its text is empty.
    /// Unsigned, non-redacted text keeps the plain thinking block.
    fn push_pending_thinking(&mut self) {
        if let Some(payload) = self.pending_redaction.take() {
            self.pending_thinking.clear();
            self.pending_signature.clear();
            match *payload {
                PendingRedactionPayload::Text(data) => {
                    self.content.push(ContentBlock::RedactedThinking { data });
                }
                PendingRedactionPayload::Bytes(data) => {
                    self.content.push(ContentBlock::OpaqueReasoning { data });
                }
            }
        } else if !self.pending_signature.is_empty() {
            self.content.push(ContentBlock::SignedThinking {
                text: std::mem::take(&mut self.pending_thinking),
                signature: std::mem::take(&mut self.pending_signature),
            });
        } else if !self.pending_thinking.is_empty() {
            self.content.push(ContentBlock::Thinking {
                text: std::mem::take(&mut self.pending_thinking),
            });
        }
    }

    /// Flush any pending (unfinalized) content blocks.
    ///
    /// This should be called when the stream ends (e.g., on `Completed`) to ensure
    /// any accumulated content that wasn't explicitly closed with `ContentBlockStop`
    /// is captured. Some providers do not emit `ContentBlockStop`.
    pub fn flush_pending(&mut self) {
        self.content.append(&mut self.pending_reasoning);
        if !self.pending_text.is_empty() {
            self.content.push(ContentBlock::Text {
                text: std::mem::take(&mut self.pending_text),
            });
        }
        self.push_pending_thinking();
        for (_, pending) in std::mem::take(&mut self.pending_tool_uses) {
            // Fallback to empty object if accumulated JSON fragments are incomplete
            // (e.g., stream ended without explicit ContentBlockStop).
            let input =
                serde_json::from_str(&pending.input_json).unwrap_or_else(|_| serde_json::json!({}));
            self.content.push(ContentBlock::ToolUse {
                id: pending.id,
                name: pending.name,
                input,
            });
        }
    }

    /// Get text content as a single string (convenience method)
    #[must_use]
    pub fn text(&self) -> String {
        self.content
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
            .join("")
    }

    /// Get thinking content as a single string
    #[must_use]
    pub fn thinking(&self) -> String {
        self.content
            .iter()
            .filter_map(|b| match b {
                ContentBlock::Thinking { text } | ContentBlock::SignedThinking { text, .. } => {
                    Some(text.as_str())
                }
                ContentBlock::Text { .. }
                | ContentBlock::RedactedThinking { .. }
                | ContentBlock::OpaqueReasoning { .. }
                | ContentBlock::EncryptedReasoning { .. }
                | ContentBlock::OpenRouterReasoningDetails { .. }
                | ContentBlock::ToolUse { .. }
                | ContentBlock::ToolResult { .. }
                | ContentBlock::Image { .. } => None,
            })
            .collect::<Vec<_>>()
            .join("")
    }

    /// Get all tool use blocks
    #[must_use]
    pub fn tool_uses(&self) -> Vec<(&ToolCallId, &ToolName, &JsonValue)> {
        self.content
            .iter()
            .filter_map(|b| match b {
                ContentBlock::ToolUse { id, name, input } => Some((id, name, input)),
                ContentBlock::Text { .. }
                | ContentBlock::Thinking { .. }
                | ContentBlock::SignedThinking { .. }
                | ContentBlock::RedactedThinking { .. }
                | ContentBlock::OpaqueReasoning { .. }
                | ContentBlock::EncryptedReasoning { .. }
                | ContentBlock::OpenRouterReasoningDetails { .. }
                | ContentBlock::ToolResult { .. }
                | ContentBlock::Image { .. } => None,
            })
            .collect()
    }

    /// Check if the response contains any tool use requests
    #[must_use]
    pub fn has_tool_use(&self) -> bool {
        self.content
            .iter()
            .any(|b| matches!(b, ContentBlock::ToolUse { .. }))
    }

    /// Scan text blocks for embedded tool calls and convert them to `ToolUse` blocks.
    ///
    /// This is a safety net for models that emit tool calls as text instead of using
    /// the native structured format (common with Qwen, GLM, Ministral, etc.).
    ///
    /// Returns the number of tool calls extracted. Extracted calls are appended to
    /// `self.content` and the source text is cleaned up in the original text block.
    ///
    /// Supported patterns (checked in order of specificity):
    /// 1. `<tool_call>{"name": "...", "arguments": {...}}</tool_call>` — XML-tagged
    /// 2. `` ```json\n{"name": "...", "arguments": {...}}\n``` `` — fenced code block
    /// 3. Bare JSON object with `"name"` + `"arguments"` keys at end of text
    pub fn extract_fallback_tool_calls(&mut self) -> usize {
        let mut extracted = Vec::new();
        let mut counter = 0u32;

        // Process each text block, collecting tool calls and cleaned text
        let mut new_content = Vec::new();
        for block in self.content.drain(..) {
            match block {
                ContentBlock::Text { ref text } => {
                    let (calls, remaining) = parse_embedded_tool_calls(text, &mut counter);
                    extracted.extend(calls);
                    if !remaining.trim().is_empty() {
                        new_content.push(ContentBlock::Text { text: remaining });
                    }
                }
                ContentBlock::Thinking { .. }
                | ContentBlock::SignedThinking { .. }
                | ContentBlock::RedactedThinking { .. }
                | ContentBlock::OpaqueReasoning { .. }
                | ContentBlock::EncryptedReasoning { .. }
                | ContentBlock::OpenRouterReasoningDetails { .. }
                | ContentBlock::ToolUse { .. }
                | ContentBlock::ToolResult { .. }
                | ContentBlock::Image { .. } => new_content.push(block),
            }
        }

        let count = extracted.len();
        self.content = new_content;
        self.content.extend(extracted);

        if count > 0 {
            // Update stop reason to ToolUse since we found tool calls
            self.metadata.stop_reason = Some(StopReason::ToolUse);
        }

        count
    }
}

/// Private accumulator used by the shared collectors.
///
/// Holds a [`CollectedResponse`] plus the live block-type tracking and
/// authoritative-mode state that is internal to streaming collection.
/// Keeping these fields out of [`CollectedResponse`] keeps the public
/// response type small (it is embedded in [`AgentEvent::IterationComplete`]).
#[derive(Debug, Clone, Default)]
pub(crate) struct ResponseAccumulator {
    response: CollectedResponse,
    /// Tracks the block type announced by each live
    /// `ContentBlockStart` so the matching `ContentBlockStop` finalizes
    /// the correct pending buffer.
    block_types: HashMap<usize, ContentBlockType>,
    /// Set when at least one `StreamEvent::BlockComplete` has been
    /// applied. Terminal complete blocks are authoritative; provisional
    /// delta buffers must not be appended once this is set.
    has_complete_blocks: bool,
}

impl ResponseAccumulator {
    /// Create an empty accumulator.
    pub(crate) fn new() -> Self {
        Self::default()
    }

    /// Apply a single stream event to the accumulator.
    ///
    /// Centralizes the logic that is shared between [`StreamHandle::collect`]
    /// and the agent's observer-driven collector. Returns an error when the
    /// event violates accumulation invariants, such as a `BlockComplete` with
    /// a duplicate or out-of-sequence ordinal.
    pub(crate) fn apply_event(&mut self, event: StreamEvent) -> Result<(), StreamError> {
        match event {
            StreamEvent::Started { .. } => {}
            StreamEvent::BlockComplete { index, block } => {
                if !self.has_complete_blocks {
                    self.enter_authoritative_mode();
                }
                if index != self.response.content.len() {
                    return Err(StreamError::Deserialize {
                        message: format!(
                            "BlockComplete ordinal {index} out of sequence (expected {})",
                            self.response.content.len()
                        ),
                        raw_data: None,
                    });
                }
                self.response.content.push(block);
            }
            StreamEvent::Completed { metadata } => {
                self.response.metadata = metadata;
                if !self.has_complete_blocks {
                    self.response.flush_pending();
                }
            }
            StreamEvent::Error { error } => return Err(error),
            StreamEvent::ContentBlockStart { .. }
            | StreamEvent::Delta(..)
            | StreamEvent::ContentBlockStop { .. }
                if self.has_complete_blocks => {}
            StreamEvent::ContentBlockStart { index, block_type } => {
                self.block_types.insert(index, block_type);
                if block_type == ContentBlockType::ToolUse {
                    self.response.start_tool_block(index);
                }
            }
            StreamEvent::Delta(delta) => {
                self.response.apply_delta(delta);
            }
            StreamEvent::ContentBlockStop { index } => {
                if let Some(block_type) = self.block_types.remove(&index) {
                    self.response.finalize_block(index, block_type);
                }
            }
        }
        Ok(())
    }

    /// Consume the accumulator and return the collected response.
    pub(crate) fn into_response(self) -> CollectedResponse {
        self.response
    }

    /// Flush any pending provisional content.
    pub(crate) fn flush_pending(&mut self) {
        if self.has_complete_blocks {
            return;
        }
        self.response.flush_pending();
    }

    /// Discard all provisional content and enter authoritative mode.
    ///
    /// The first `BlockComplete` proves the provider is supplying terminal
    /// output blocks, so any content finalized from live deltas and any
    /// pending buffers are discarded. The ordinal counter restarts from
    /// zero against the now-empty response content vector.
    fn enter_authoritative_mode(&mut self) {
        self.response.content.clear();
        self.response.pending_text.clear();
        self.response.pending_thinking.clear();
        self.response.pending_signature.clear();
        self.response.pending_redaction = None;
        self.response.pending_reasoning.clear();
        self.response.pending_tool_uses.clear();
        self.response.pending_tool_index = None;
        self.response.tool_block_indices.clear();
        self.block_types.clear();
        self.has_complete_blocks = true;
    }
}

/// Parse embedded tool calls from a text string.
///
/// Returns (extracted_tool_use_blocks, remaining_text).
#[allow(
    clippy::string_slice,
    reason = "offsets from .find() on ASCII delimiters are valid char boundaries"
)]
fn parse_embedded_tool_calls(text: &str, counter: &mut u32) -> (Vec<ContentBlock>, String) {
    let mut tool_calls = Vec::new();
    let mut remaining = text.to_owned();

    // Pattern 1: <tool_call>...</tool_call>
    while let Some(start) = remaining.find("<tool_call>") {
        if let Some(end) = remaining[start..].find("</tool_call>") {
            let json_start = start + "<tool_call>".len();
            let json_end = start + end;
            let json_str = remaining[json_start..json_end].trim();

            if let Some(block) = try_parse_tool_call_json(json_str, counter) {
                tool_calls.push(block);
                let tag_end = json_end + "</tool_call>".len();
                remaining = format!("{}{}", &remaining[..start], &remaining[tag_end..]);
                continue;
            }
        }
        break;
    }

    // Pattern 2: ```json\n{...}\n``` (fenced code blocks)
    while let Some(fence_start) = remaining.find("```json") {
        let content_start = fence_start + "```json".len();
        let fence_end = if let Some(pos) = remaining[content_start..].find("```") {
            content_start + pos
        } else {
            break;
        };

        let json_str = remaining[content_start..fence_end].trim();
        if let Some(block) = try_parse_tool_call_json(json_str, counter) {
            tool_calls.push(block);
            let tag_end = fence_end + "```".len();
            remaining = format!("{}{}", &remaining[..fence_start], &remaining[tag_end..]);
        } else {
            break;
        }
    }

    // Pattern 3: Bare JSON object at end of text with "name" + "arguments" keys.
    // Scan from right to left for '{' positions, trying each as a potential
    // tool call object start. We search right-to-left because tool calls
    // typically appear at the end of text.
    if tool_calls.is_empty() {
        let trimmed = remaining.trim();
        let bytes = trimmed.as_bytes();
        let mut pos = bytes.len();
        while pos > 0 {
            pos -= 1;
            if bytes[pos] == b'{' {
                let candidate = &trimmed[pos..];
                if let Some(block) = try_parse_tool_call_json(candidate, counter) {
                    tool_calls.push(block);
                    remaining = trimmed[..pos].to_owned();
                    break;
                }
            }
        }
    }

    (tool_calls, remaining)
}

/// Try to parse a JSON string as a tool call with "name" and "arguments" fields.
fn try_parse_tool_call_json(json_str: &str, counter: &mut u32) -> Option<ContentBlock> {
    let parsed: serde_json::Value = serde_json::from_str(json_str).ok()?;
    let obj = parsed.as_object()?;

    let name_str = obj.get("name")?.as_str()?;
    let arguments = obj.get("arguments")?;

    // Validate name is a valid ToolName
    let name = ToolName::new(name_str).ok()?;

    let id = ToolCallId::new(format!("fallback_call_{counter}"));
    *counter += 1;

    Some(ContentBlock::ToolUse {
        id,
        name,
        input: arguments.clone(),
    })
}

/// Type alias for the stream of completion events
pub type CompletionStream = Pin<Box<dyn Stream<Item = Result<StreamEvent, StreamError>> + Send>>;

/// Handle to a streaming completion with built-in cancellation support.
///
/// Obtained from [`Provider::complete_stream`](crate::provider::Provider::complete_stream)
/// or [`Session::send_streaming`](crate::session::Session::send_streaming). Implements
/// the `Stream` trait, so you can consume events one at a time, or call
/// [`collect`](Self::collect) to accumulate everything into a [`CollectedResponse`].
///
/// # Cancellation latency
///
/// The [`Stream`] implementation performs a **synchronous** `is_cancelled()`
/// check at the start of each [`poll_next`](futures::Stream::poll_next) call.
/// This means that if the inner stream is blocked waiting for a network read
/// (i.e., the inner `poll_next` returned `Poll::Pending` and registered a
/// waker), cancellation will **not** be observed until the inner stream
/// yields its next item or error, which then triggers another `poll_next`
/// on this `StreamHandle`.
///
/// In contrast, [`collect()`](Self::collect) uses `tokio::select!` with
/// `biased` to race the cancellation future against the stream, so it
/// responds to cancellation even while the inner stream is parked. **If
/// responsive cancellation is important, prefer `collect()` or use
/// `tokio::select!` manually when consuming the stream.**
///
/// Provider implementations further mitigate this by checking
/// `ctx.cancellation` inside their own stream loops (see the
/// [cancellation contract](crate::provider::Provider#cancellation-contract)),
/// so in practice the inner stream also exits promptly on cancellation.
///
/// # Example
///
/// ```no_run
/// # async fn example(session: &agent_driver::Session) -> Result<(), Box<dyn std::error::Error>> {
/// use futures::StreamExt;
///
/// let mut handle = session.send_streaming("Hello!").await?;
///
/// // Option A: consume events one at a time
/// while let Some(event) = handle.next().await {
///     println!("{:?}", event?);
/// }
///
/// // Option B: collect all events into a response
/// // let response = handle.collect().await?;
/// // println!("{}", response.text());
/// # Ok(())
/// # }
/// ```
pub struct StreamHandle {
    stream: CompletionStream,
    cancellation: CancellationToken,
    correlation_id: CorrelationId,
}

impl std::fmt::Debug for StreamHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StreamHandle")
            .field("correlation_id", &self.correlation_id)
            .field("is_cancelled", &self.cancellation.is_cancelled())
            .finish_non_exhaustive()
    }
}

impl StreamHandle {
    /// Create a new stream handle
    pub fn new(
        stream: CompletionStream,
        cancellation: CancellationToken,
        correlation_id: CorrelationId,
    ) -> Self {
        Self {
            stream,
            cancellation,
            correlation_id,
        }
    }

    /// Request cancellation of the stream
    pub fn cancel(&self) {
        self.cancellation.cancel();
    }

    /// Check if cancellation has been requested
    #[must_use]
    pub fn is_cancelled(&self) -> bool {
        self.cancellation.is_cancelled()
    }

    /// Get the correlation ID
    #[must_use]
    pub fn correlation_id(&self) -> CorrelationId {
        self.correlation_id
    }

    /// Get a reference to the cancellation token
    pub fn cancellation_token(&self) -> &CancellationToken {
        &self.cancellation
    }

    /// Convert to the inner stream
    pub fn into_stream(self) -> CompletionStream {
        self.stream
    }

    /// Collect entire stream into response (blocks until complete or cancelled)
    ///
    /// Uses tokio::select! to properly handle cancellation during await.
    /// Complete blocks replace provisional content when the provider emits
    /// an authoritative output sequence.
    pub async fn collect(self) -> Result<CollectedResponse, StreamError> {
        use futures::StreamExt as _;

        // Destructure self to avoid partial move issues
        let Self {
            mut stream,
            cancellation,
            correlation_id,
        } = self;

        let mut accumulator = ResponseAccumulator::new();

        loop {
            // Use select! to race stream polling against cancellation
            tokio::select! {
                biased; // Check cancellation first

                _ = cancellation.cancelled() => {
                    tracing::debug!(correlation_id = %correlation_id, "stream collect cancelled");
                    return Err(StreamError::Cancelled);
                }

                event_opt = stream.next() => {
                    match event_opt {
                        Some(Ok(event)) => {
                            let is_completed = matches!(event, StreamEvent::Completed { .. });
                            accumulator.apply_event(event)?;
                            if is_completed {
                                return Ok(accumulator.into_response());
                            }
                        }
                        Some(Err(e)) => return Err(e),
                        None => {
                            accumulator.flush_pending();
                            return Ok(accumulator.into_response()); // Stream ended
                        }
                    }
                }
            }
        }
    }
}

// Implement Stream trait for StreamHandle with cancellation checking.
//
// NOTE: The `is_cancelled()` check here is synchronous and only runs when
// `poll_next` is called. If the inner stream has returned `Pending` and
// registered a waker for a network read, cancellation won't be noticed
// until the waker fires and this method is called again. For responsive
// cancellation while awaiting, use `collect()` or `tokio::select!`
// externally. See the "Cancellation latency" section on `StreamHandle`.
impl Stream for StreamHandle {
    type Item = Result<StreamEvent, StreamError>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        // Check cancellation first - if cancelled, end stream cleanly.
        // This is a synchronous (non-blocking) check, so it only catches
        // cancellation that occurred *before* this poll_next invocation.
        // Cancellation that occurs while the inner stream is Pending will
        // not be observed until the next poll_next call.
        if self.cancellation.is_cancelled() {
            return Poll::Ready(None);
        }

        // Safe to project: CompletionStream is Pin<Box<...>> which is Unpin
        Pin::new(&mut self.stream).poll_next(cx)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn collected_response_apply_text_delta() {
        let mut response = CollectedResponse::new();
        response.apply_delta(StreamDelta::TextDelta {
            text: "Hello ".into(),
        });
        response.apply_delta(StreamDelta::TextDelta {
            text: "world!".into(),
        });
        response.finalize_block(0, ContentBlockType::Text);

        assert_eq!(response.text(), "Hello world!");
    }

    #[test]
    fn collected_response_apply_thinking_delta() {
        let mut response = CollectedResponse::new();
        response.apply_delta(StreamDelta::ThinkingDelta {
            thinking: "Let me think...".into(),
        });
        response.finalize_block(0, ContentBlockType::Thinking);

        assert_eq!(response.thinking(), "Let me think...");
    }

    #[test]
    fn collected_response_joins_opaque_reasoning_chunks_into_one_block() {
        let mut response = CollectedResponse::new();
        response.apply_delta(StreamDelta::OpaqueReasoningDelta {
            data: vec![0xff, 0x00],
        });
        response.apply_delta(StreamDelta::OpaqueReasoningDelta {
            data: vec![0x80, 0xfe],
        });
        response.finalize_block(0, ContentBlockType::Thinking);

        assert_eq!(
            response.content,
            vec![ContentBlock::OpaqueReasoning {
                data: vec![0xff, 0x00, 0x80, 0xfe],
            }],
        );
    }

    #[test]
    fn empty_redaction_payloads_remain_distinct() {
        let mut text = CollectedResponse::new();
        text.apply_delta(StreamDelta::RedactedThinkingDelta {
            data: String::new(),
        });
        text.finalize_block(0, ContentBlockType::Thinking);
        assert_eq!(
            text.content,
            vec![ContentBlock::RedactedThinking {
                data: String::new(),
            }],
        );

        let mut bytes = CollectedResponse::new();
        bytes.apply_delta(StreamDelta::OpaqueReasoningDelta { data: Vec::new() });
        bytes.finalize_block(0, ContentBlockType::Thinking);
        assert_eq!(
            bytes.content,
            vec![ContentBlock::OpaqueReasoning { data: Vec::new() }],
        );
    }

    #[test]
    fn pending_redaction_does_not_grow_the_response() {
        assert!(
            std::mem::size_of::<Option<Box<PendingRedactionPayload>>>()
                <= std::mem::size_of::<Option<String>>(),
            "pending redaction must not grow CollectedResponse",
        );
    }

    /// Verify that malformed/empty tool input JSON produces `{}` (empty object),
    /// not `null`. This ensures `ContentBlock::ToolUse { input }` always contains
    /// a valid object that passes MCP schema validation.
    #[test]
    fn tool_use_with_empty_input_produces_empty_object() {
        let mut response = CollectedResponse::new();
        response.start_tool_block(0);
        response.apply_delta(StreamDelta::ToolUseStart {
            id: ToolCallId::new("call_empty"),
            name: ToolName::new("list_dirs").unwrap(),
        });
        // No ToolInputDelta — simulates a tool with no arguments
        response.finalize_block(0, ContentBlockType::ToolUse);

        let tool_uses = response.tool_uses();
        assert_eq!(tool_uses.len(), 1);
        assert!(
            tool_uses[0].2.is_object(),
            "tool input should be an object, got: {:?}",
            tool_uses[0].2,
        );
    }

    /// Verify that interrupted/malformed tool input JSON produces `{}`,
    /// not `null`, when flushed at stream end.
    #[test]
    fn tool_use_with_malformed_input_produces_empty_object() {
        let mut response = CollectedResponse::new();
        response.apply_delta(StreamDelta::ToolUseStart {
            id: ToolCallId::new("call_bad"),
            name: ToolName::new("broken_tool").unwrap(),
        });
        response.apply_delta(StreamDelta::ToolInputDelta {
            id: ToolCallId::new("call_bad"),
            partial_json: "{\"truncated\":".into(),
        });
        // Flush without finalize — simulates stream ending abruptly
        response.flush_pending();

        let tool_uses = response.tool_uses();
        assert_eq!(tool_uses.len(), 1);
        assert!(
            tool_uses[0].2.is_object(),
            "malformed input should fall back to empty object, got: {:?}",
            tool_uses[0].2,
        );
    }

    #[test]
    fn collected_response_tool_use() {
        let mut response = CollectedResponse::new();
        response.start_tool_block(0);
        response.apply_delta(StreamDelta::ToolUseStart {
            id: ToolCallId::new("call_123"),
            name: ToolName::new("read_file").unwrap(),
        });
        response.apply_delta(StreamDelta::ToolInputDelta {
            id: ToolCallId::new("call_123"),
            partial_json: r#"{"path": "/test"}"#.into(),
        });
        response.finalize_block(0, ContentBlockType::ToolUse);

        assert!(response.has_tool_use());
        let tool_uses = response.tool_uses();
        assert_eq!(tool_uses.len(), 1);
        assert_eq!(tool_uses[0].0.as_str(), "call_123");
        assert_eq!(tool_uses[0].1.as_str(), "read_file");
    }

    /// Parallel tool calls must accumulate JSON fragments by their ToolCallId,
    /// not by arrival order. This regression test sends two tool calls with
    /// interleaved deltas and asserts each tool receives its own arguments.
    #[test]
    fn parallel_tool_calls_accumulate_by_id() {
        let mut response = CollectedResponse::new();

        // Provider starts two tool-use blocks.
        response.start_tool_block(0);
        response.apply_delta(StreamDelta::ToolUseStart {
            id: ToolCallId::new("call_a"),
            name: ToolName::new("read_file").unwrap(),
        });
        response.start_tool_block(1);
        response.apply_delta(StreamDelta::ToolUseStart {
            id: ToolCallId::new("call_b"),
            name: ToolName::new("list_dir").unwrap(),
        });

        // Deltas arrive out of order (B then A).
        response.apply_delta(StreamDelta::ToolInputDelta {
            id: ToolCallId::new("call_b"),
            partial_json: r#"{"path": "/tmp"}"#.into(),
        });
        response.apply_delta(StreamDelta::ToolInputDelta {
            id: ToolCallId::new("call_a"),
            partial_json: r#"{"path": "/test.txt"}"#.into(),
        });

        // Both blocks stop.
        response.finalize_block(0, ContentBlockType::ToolUse);
        response.finalize_block(1, ContentBlockType::ToolUse);

        let tool_uses = response.tool_uses();
        assert_eq!(tool_uses.len(), 2);

        let a = tool_uses
            .iter()
            .find(|(id, _, _)| id.as_str() == "call_a")
            .expect("call_a should be present");
        assert_eq!(a.1.as_str(), "read_file");
        assert_eq!(a.2, &serde_json::json!({"path": "/test.txt"}));

        let b = tool_uses
            .iter()
            .find(|(id, _, _)| id.as_str() == "call_b")
            .expect("call_b should be present");
        assert_eq!(b.1.as_str(), "list_dir");
        assert_eq!(b.2, &serde_json::json!({"path": "/tmp"}));
    }

    /// If a provider emits a second ToolUseStart with the same id before the
    /// first one was finalized, the first pending tool is flushed defensively
    /// and the new one takes its place. This guards against malformed or
    /// interleaved provider event streams.
    #[test]
    fn duplicate_tool_use_start_defensively_finalizes_prior() {
        let mut response = CollectedResponse::new();

        // First tool-use block starts and receives partial input.
        response.start_tool_block(0);
        response.apply_delta(StreamDelta::ToolUseStart {
            id: ToolCallId::new("call_a"),
            name: ToolName::new("read_file").unwrap(),
        });
        response.apply_delta(StreamDelta::ToolInputDelta {
            id: ToolCallId::new("call_a"),
            partial_json: r#"{"path": "/first"}"#.into(),
        });

        // A second block starts and re-uses the same id. The prior pending tool
        // should be finalized immediately so its input is not lost.
        response.start_tool_block(1);
        response.apply_delta(StreamDelta::ToolUseStart {
            id: ToolCallId::new("call_a"),
            name: ToolName::new("read_file").unwrap(),
        });
        response.apply_delta(StreamDelta::ToolInputDelta {
            id: ToolCallId::new("call_a"),
            partial_json: r#"{"path": "/second"}"#.into(),
        });
        response.finalize_block(1, ContentBlockType::ToolUse);

        let tool_uses = response.tool_uses();
        assert_eq!(tool_uses.len(), 2, "both occurrences should be present");
        assert!(tool_uses.iter().all(|(id, _, _)| id.as_str() == "call_a"));

        let inputs: std::collections::HashSet<String> = tool_uses
            .iter()
            .map(|(_, _, input)| input["path"].as_str().unwrap().to_owned())
            .collect();
        assert_eq!(
            inputs,
            ["/first", "/second"]
                .iter()
                .map(|s| (*s).to_owned())
                .collect::<std::collections::HashSet<String>>()
        );
    }

    // --- Fallback tool parsing tests ---

    #[test]
    fn extract_xml_tagged_tool_call() {
        let mut response = CollectedResponse::new();
        response.content.push(ContentBlock::Text {
            text: "I'll read that file for you.\n<tool_call>{\"name\": \"read_file\", \"arguments\": {\"path\": \"/tmp/test.txt\"}}</tool_call>".into(),
        });

        let count = response.extract_fallback_tool_calls();
        assert_eq!(count, 1);
        assert!(response.has_tool_use());

        let tool_uses = response.tool_uses();
        assert_eq!(tool_uses[0].1.as_str(), "read_file");
        assert_eq!(tool_uses[0].0.as_str(), "fallback_call_0");

        // Text should be preserved without the tag
        let text = response.text();
        assert!(text.contains("read that file"));
        assert!(!text.contains("<tool_call>"));
    }

    #[test]
    fn extract_json_code_block() {
        let mut response = CollectedResponse::new();
        response.content.push(ContentBlock::Text {
            text: "Let me list the directory.\n```json\n{\"name\": \"list_dir\", \"arguments\": {\"path\": \"/tmp\"}}\n```".into(),
        });

        let count = response.extract_fallback_tool_calls();
        assert_eq!(count, 1);
        assert!(response.has_tool_use());

        let tool_uses = response.tool_uses();
        assert_eq!(tool_uses[0].1.as_str(), "list_dir");
    }

    #[test]
    fn extract_bare_json() {
        let mut response = CollectedResponse::new();
        response.content.push(ContentBlock::Text {
            text: "I'll read the file now.\n{\"name\": \"read_file\", \"arguments\": {\"path\": \"/a.txt\"}}".into(),
        });

        let count = response.extract_fallback_tool_calls();
        assert_eq!(count, 1);
        assert!(response.has_tool_use());
    }

    #[test]
    fn extract_multiple_calls() {
        let mut response = CollectedResponse::new();
        response.content.push(ContentBlock::Text {
            text: "<tool_call>{\"name\": \"read_file\", \"arguments\": {\"path\": \"/a.txt\"}}</tool_call>\n<tool_call>{\"name\": \"list_dir\", \"arguments\": {\"path\": \"/tmp\"}}</tool_call>".into(),
        });

        let count = response.extract_fallback_tool_calls();
        assert_eq!(count, 2);

        let tool_uses = response.tool_uses();
        assert_eq!(tool_uses.len(), 2);
        assert_eq!(tool_uses[0].1.as_str(), "read_file");
        assert_eq!(tool_uses[1].1.as_str(), "list_dir");
    }

    #[test]
    fn no_false_positives() {
        let mut response = CollectedResponse::new();
        response.content.push(ContentBlock::Text {
            text: "Here's some normal text about JSON objects and tool calls. Nothing to extract here.".into(),
        });

        let count = response.extract_fallback_tool_calls();
        assert_eq!(count, 0);
        assert!(!response.has_tool_use());
        assert!(!response.text().is_empty());
    }

    #[test]
    fn remaining_text_preserved() {
        let mut response = CollectedResponse::new();
        response.content.push(ContentBlock::Text {
            text: "Before the call.\n<tool_call>{\"name\": \"echo\", \"arguments\": {}}</tool_call>\nAfter the call.".into(),
        });

        response.extract_fallback_tool_calls();

        let text = response.text();
        assert!(text.contains("Before the call."));
        assert!(text.contains("After the call."));
        assert!(!text.contains("<tool_call>"));
    }

    /// `BlockComplete` events append authoritative blocks in ordinal
    /// order and suppress provisional delta buffers at stream end.
    #[test]
    fn accumulator_block_complete_authoritative_order() {
        let mut acc = ResponseAccumulator::new();
        acc.apply_event(StreamEvent::BlockComplete {
            index: 0,
            block: ContentBlock::Text {
                text: "first".into(),
            },
        })
        .unwrap();
        acc.apply_event(StreamEvent::BlockComplete {
            index: 1,
            block: ContentBlock::Text {
                text: "second".into(),
            },
        })
        .unwrap();
        acc.apply_event(StreamEvent::Completed {
            metadata: CompletionMetadata::default(),
        })
        .unwrap();

        let response = acc.into_response();
        assert_eq!(response.content.len(), 2);
        assert_eq!(response.text(), "firstsecond");
    }

    /// A `BlockComplete` ordinal that is not the next expected value is
    /// an accumulation error (duplicate or missing block).
    #[test]
    fn accumulator_block_complete_rejects_out_of_sequence_ordinal() {
        let mut acc = ResponseAccumulator::new();
        acc.apply_event(StreamEvent::BlockComplete {
            index: 1,
            block: ContentBlock::Text {
                text: "skip".into(),
            },
        })
        .unwrap_err();
    }

    /// A `BlockComplete` ordinal that repeats one already applied is a
    /// duplicate and must be rejected.
    #[test]
    fn accumulator_block_complete_rejects_duplicate_ordinal() {
        let mut acc = ResponseAccumulator::new();
        acc.apply_event(StreamEvent::BlockComplete {
            index: 0,
            block: ContentBlock::Text { text: "a".into() },
        })
        .unwrap();
        acc.apply_event(StreamEvent::BlockComplete {
            index: 0,
            block: ContentBlock::Text { text: "b".into() },
        })
        .unwrap_err();

        let response = acc.into_response();
        assert_eq!(response.content.len(), 1);
        assert_eq!(response.text(), "a");
    }

    /// A `BlockComplete` ordinal that skips a value is a missing block and
    /// must be rejected.
    #[test]
    fn accumulator_block_complete_rejects_missing_ordinal() {
        let mut acc = ResponseAccumulator::new();
        acc.apply_event(StreamEvent::BlockComplete {
            index: 0,
            block: ContentBlock::Text { text: "a".into() },
        })
        .unwrap();
        acc.apply_event(StreamEvent::BlockComplete {
            index: 2,
            block: ContentBlock::Text { text: "c".into() },
        })
        .unwrap_err();

        let response = acc.into_response();
        assert_eq!(response.content.len(), 1);
    }

    /// Once `BlockComplete` events have been applied, pending delta
    /// buffers must not be flushed as additional content.
    #[test]
    fn accumulator_block_complete_suppresses_pending_delta_flush() {
        let mut acc = ResponseAccumulator::new();
        acc.apply_event(StreamEvent::Delta(StreamDelta::TextDelta {
            text: "provisional".into(),
        }))
        .unwrap();
        acc.apply_event(StreamEvent::BlockComplete {
            index: 0,
            block: ContentBlock::Text {
                text: "authoritative".into(),
            },
        })
        .unwrap();

        acc.flush_pending();

        let response = acc.into_response();
        assert_eq!(response.content.len(), 1);
        assert_eq!(response.text(), "authoritative");
    }

    /// A live `ContentBlockStop` that finalizes provisional content
    /// before the first `BlockComplete` must not make ordinal 0 fail;
    /// the first `BlockComplete` discards all provisional content and
    /// restarts the ordinal counter.
    #[test]
    fn accumulator_block_complete_discards_provisional_finalized_content() {
        let mut acc = ResponseAccumulator::new();
        acc.apply_event(StreamEvent::ContentBlockStart {
            index: 0,
            block_type: ContentBlockType::Text,
        })
        .unwrap();
        acc.apply_event(StreamEvent::Delta(StreamDelta::TextDelta {
            text: "provisional".into(),
        }))
        .unwrap();
        acc.apply_event(StreamEvent::ContentBlockStop { index: 0 })
            .unwrap();

        acc.apply_event(StreamEvent::BlockComplete {
            index: 0,
            block: ContentBlock::Text {
                text: "authoritative".into(),
            },
        })
        .unwrap();

        let response = acc.into_response();
        assert_eq!(response.content.len(), 1);
        assert_eq!(response.text(), "authoritative");
    }

    /// After the first `BlockComplete`, later live
    /// ContentBlockStart/Delta/Stop events must not append duplicate
    /// content to the authoritative blocks.
    #[test]
    fn accumulator_provisional_events_after_block_complete_are_ignored() {
        let mut acc = ResponseAccumulator::new();
        acc.apply_event(StreamEvent::BlockComplete {
            index: 0,
            block: ContentBlock::Text {
                text: "authoritative".into(),
            },
        })
        .unwrap();

        acc.apply_event(StreamEvent::ContentBlockStart {
            index: 0,
            block_type: ContentBlockType::Text,
        })
        .unwrap();
        acc.apply_event(StreamEvent::Delta(StreamDelta::TextDelta {
            text: "late".into(),
        }))
        .unwrap();
        acc.apply_event(StreamEvent::ContentBlockStop { index: 0 })
            .unwrap();

        let response = acc.into_response();
        assert_eq!(response.content.len(), 1);
        assert_eq!(response.text(), "authoritative");
    }

    /// Legacy providers (no `BlockComplete`) still finalize live deltas
    /// on `Completed` and bare EOF.
    #[test]
    fn accumulator_legacy_provider_finalizes_live_deltas() {
        let mut acc = ResponseAccumulator::new();
        acc.apply_event(StreamEvent::ContentBlockStart {
            index: 0,
            block_type: ContentBlockType::Text,
        })
        .unwrap();
        acc.apply_event(StreamEvent::Delta(StreamDelta::TextDelta {
            text: "legacy ".into(),
        }))
        .unwrap();
        acc.apply_event(StreamEvent::Delta(StreamDelta::TextDelta {
            text: "provider".into(),
        }))
        .unwrap();
        acc.apply_event(StreamEvent::ContentBlockStop { index: 0 })
            .unwrap();
        acc.apply_event(StreamEvent::Completed {
            metadata: CompletionMetadata::default(),
        })
        .unwrap();

        let response = acc.into_response();
        assert_eq!(response.content.len(), 1);
        assert_eq!(response.text(), "legacy provider");
    }
}
