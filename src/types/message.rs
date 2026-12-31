//! Message types for LLM conversations.
//!
//! This module defines the core message primitives used throughout the library:
//! - [`Role`] -- participant role in a conversation (user, assistant, tool, system)
//! - [`Message`] -- a single message with role and content blocks
//! - [`ContentBlock`] -- typed content within a message (text, thinking, tool use, tool result, image)
//! - [`ToolResultContent`] -- a tool's output: plain text, or text and image blocks
//! - [`ToolName`] -- validated tool name with format constraints
//! - [`ToolCallId`] -- opaque provider-assigned identifier for tool calls
//! - [`SystemPrompt`] -- cheap-to-clone system prompt wrapper using `Arc<str>`

use serde::{Deserialize, Serialize};
use serde_json::Value as JsonValue;
use std::borrow::Cow;
use std::sync::Arc;

use super::image::ImageSource;
use crate::error::ToolNameError;

/// Message role in conversation
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Role {
    System,
    User,
    Assistant,
    Tool,
}

impl std::fmt::Display for Role {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::System => "system",
            Self::User => "user",
            Self::Assistant => "assistant",
            Self::Tool => "tool",
        })
    }
}

/// Validated tool name
///
/// Tool names must be non-empty, at most [`MAX_LEN`](ToolName::MAX_LEN) characters,
/// and contain only alphanumeric characters, underscores, hyphens, and dots
/// (for MCP namespaced tools).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize)]
#[serde(transparent)]
pub struct ToolName(String);

impl ToolName {
    /// Maximum allowed length for a tool name.
    pub const MAX_LEN: usize = 128;

    /// Create a new ToolName with validation
    #[must_use = "this returns a Result that should be checked"]
    pub fn new(name: impl Into<String>) -> Result<Self, ToolNameError> {
        let name = name.into();
        if name.is_empty() {
            return Err(ToolNameError::Empty);
        }
        if name.chars().count() > Self::MAX_LEN {
            return Err(ToolNameError::TooLong);
        }
        // Allow alphanumeric, underscore, hyphen, and dot (for MCP namespaced tools like mcp__filesystem__read)
        if !name
            .chars()
            .all(|c| c.is_alphanumeric() || matches!(c, '_' | '-' | '.'))
        {
            return Err(ToolNameError::InvalidFormat);
        }
        Ok(Self(name))
    }

    /// Get the tool name as a string slice
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl<'de> Deserialize<'de> for ToolName {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let s = String::deserialize(deserializer)?;
        Self::new(s).map_err(serde::de::Error::custom)
    }
}

impl std::fmt::Display for ToolName {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// Tool call identifier (provider-assigned, opaque)
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct ToolCallId(String);

impl ToolCallId {
    /// Create a new ToolCallId
    ///
    /// No validation - this is assigned by providers.
    #[must_use]
    pub fn new(id: impl Into<String>) -> Self {
        Self(id.into())
    }

    /// Get the ID as a string slice
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl std::fmt::Display for ToolCallId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// System prompt wrapper
///
/// Uses `Arc<str>` for cheap cloning across async boundaries.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SystemPrompt(Arc<str>);

impl SystemPrompt {
    /// Create a new system prompt
    pub fn new(prompt: impl AsRef<str>) -> Self {
        Self(Arc::from(prompt.as_ref()))
    }

    /// Create an empty system prompt
    pub fn empty() -> Self {
        Self(Arc::from(""))
    }

    /// Get the prompt as a string slice
    pub fn as_str(&self) -> &str {
        &self.0
    }

    /// Check if the prompt is empty
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

impl std::fmt::Display for SystemPrompt {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.0)
    }
}

impl From<&str> for SystemPrompt {
    fn from(s: &str) -> Self {
        Self::new(s)
    }
}

impl From<String> for SystemPrompt {
    fn from(s: String) -> Self {
        Self::new(s)
    }
}

impl Serialize for SystemPrompt {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        serializer.serialize_str(&self.0)
    }
}

impl<'de> Deserialize<'de> for SystemPrompt {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let s = String::deserialize(deserializer)?;
        Ok(Self::new(s))
    }
}

/// Content returned from tool execution.
///
/// Serializes as a bare string for [`Text`](Self::Text) and as an array of
/// blocks for [`Blocks`](Self::Blocks), so histories stored before `Blocks`
/// existed still load. `Blocks` without an image means the same as `Text`
/// with its text blocks joined by newlines.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(untagged)]
#[non_exhaustive]
pub enum ToolResultContent {
    Text(String),
    Blocks(Vec<ToolResultBlock>),
}

// Written by hand so a bad block reports its own error (for example invalid
// base64) rather than serde's generic "did not match any variant".
impl<'de> Deserialize<'de> for ToolResultContent {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        struct ContentVisitor;

        impl<'de> serde::de::Visitor<'de> for ContentVisitor {
            type Value = ToolResultContent;

            fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                formatter.write_str("a string or an array of tool result blocks")
            }

            fn visit_str<E: serde::de::Error>(self, v: &str) -> Result<Self::Value, E> {
                Ok(ToolResultContent::Text(v.to_owned()))
            }

            fn visit_string<E: serde::de::Error>(self, v: String) -> Result<Self::Value, E> {
                Ok(ToolResultContent::Text(v))
            }

            fn visit_seq<A: serde::de::SeqAccess<'de>>(
                self,
                seq: A,
            ) -> Result<Self::Value, A::Error> {
                Vec::deserialize(serde::de::value::SeqAccessDeserializer::new(seq))
                    .map(ToolResultContent::Blocks)
            }
        }

        deserializer.deserialize_any(ContentVisitor)
    }
}

/// One part of a structured tool result.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
#[non_exhaustive]
pub enum ToolResultBlock {
    Text { text: String },
    Image { source: ImageSource },
}

impl ToolResultContent {
    /// The result as text, with each image reduced to a description such as
    /// `[image: image/png, 1024 bytes]`. Blocks are joined with newlines.
    ///
    /// Safe to log; never contains image data or a full image URL.
    #[must_use]
    pub fn summary(&self) -> Cow<'_, str> {
        match self {
            Self::Text(text) => Cow::Borrowed(text),
            Self::Blocks(blocks) => Cow::Owned(
                blocks
                    .iter()
                    .map(|block| match block {
                        ToolResultBlock::Text { text } => Cow::Borrowed(text.as_str()),
                        ToolResultBlock::Image { source } => {
                            Cow::Owned(format!("[image: {source}]"))
                        }
                    })
                    .collect::<Vec<_>>()
                    .join("\n"),
            ),
        }
    }

    /// The images in this result, in order.
    pub fn images(&self) -> impl Iterator<Item = &ImageSource> {
        let blocks = match self {
            Self::Text(_) => &[][..],
            Self::Blocks(blocks) => blocks,
        };
        blocks.iter().filter_map(|block| match block {
            ToolResultBlock::Image { source } => Some(source),
            ToolResultBlock::Text { .. } => None,
        })
    }

    /// Whether this result holds at least one image.
    #[must_use]
    pub fn has_images(&self) -> bool {
        self.images().next().is_some()
    }
}

impl From<Vec<ToolResultBlock>> for ToolResultContent {
    fn from(blocks: Vec<ToolResultBlock>) -> Self {
        Self::Blocks(blocks)
    }
}

impl From<String> for ToolResultContent {
    fn from(s: String) -> Self {
        Self::Text(s)
    }
}

impl From<&String> for ToolResultContent {
    fn from(s: &String) -> Self {
        Self::Text(s.clone())
    }
}

impl From<&str> for ToolResultContent {
    fn from(s: &str) -> Self {
        Self::Text(s.to_owned())
    }
}

/// Content block within a message
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
#[non_exhaustive]
pub enum ContentBlock {
    /// Standard text content
    Text { text: String },

    /// Reasoning/thinking content (from extended thinking, o1, GPT-5.x)
    Thinking { text: String },

    /// Reasoning text and the provider signature for the block (Anthropic
    /// extended thinking). `text` may be empty.
    SignedThinking { text: String, signature: String },

    /// Opaque safety-flagged reasoning block (Anthropic redacted thinking).
    /// Carries the provider's data string verbatim; it has no human-readable
    /// text.
    RedactedThinking { data: String },

    /// Opaque provider reasoning payload with arbitrary bytes. Carries the
    /// provider's block verbatim; it has no human-readable text.
    OpaqueReasoning { data: Vec<u8> },

    /// Replayable reasoning payload (OpenAI Responses API). Carries the
    /// reasoning item id and its encrypted content so multi-turn
    /// conversations can round-trip reasoning statelessly
    /// (`store: false`); not human-readable content.
    EncryptedReasoning { id: String, encrypted: String },

    /// Ordered OpenRouter `reasoning_details` array captured from a
    /// response. Replays the provider's objects, including fields this
    /// crate does not interpret; not human-readable content.
    OpenRouterReasoningDetails { details: Vec<JsonValue> },

    /// Tool invocation request from model
    ToolUse {
        id: ToolCallId,
        name: ToolName,
        input: JsonValue,
    },

    /// Result of tool execution
    ToolResult {
        tool_use_id: ToolCallId,
        content: ToolResultContent,
        is_error: bool,
    },

    /// Image input. Valid directly in a user message only; a tool's image
    /// goes inside [`ToolResultContent::Blocks`].
    Image { source: ImageSource },
}

impl ContentBlock {
    /// Create a text content block
    pub fn text(text: impl Into<String>) -> Self {
        Self::Text { text: text.into() }
    }

    /// Create an image content block
    pub fn image(source: ImageSource) -> Self {
        Self::Image { source }
    }

    /// Create a thinking content block
    pub fn thinking(text: impl Into<String>) -> Self {
        Self::Thinking { text: text.into() }
    }

    /// Check if this is a text block and get the text
    #[must_use]
    pub fn as_text(&self) -> Option<&str> {
        match self {
            Self::Text { text } => Some(text),
            Self::Thinking { .. }
            | Self::SignedThinking { .. }
            | Self::RedactedThinking { .. }
            | Self::OpaqueReasoning { .. }
            | Self::EncryptedReasoning { .. }
            | Self::OpenRouterReasoningDetails { .. }
            | Self::ToolUse { .. }
            | Self::ToolResult { .. }
            | Self::Image { .. } => None,
        }
    }

    /// Check if this is a tool use block
    #[must_use]
    pub fn as_tool_use(&self) -> Option<(&ToolCallId, &ToolName, &JsonValue)> {
        match self {
            Self::ToolUse { id, name, input } => Some((id, name, input)),
            Self::Text { .. }
            | Self::Thinking { .. }
            | Self::SignedThinking { .. }
            | Self::RedactedThinking { .. }
            | Self::OpaqueReasoning { .. }
            | Self::EncryptedReasoning { .. }
            | Self::OpenRouterReasoningDetails { .. }
            | Self::ToolResult { .. }
            | Self::Image { .. } => None,
        }
    }
}

/// A message in the conversation
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Message {
    pub role: Role,
    pub content: Vec<ContentBlock>,
}

impl Message {
    /// Create a new message with the given role and content blocks
    pub fn new(role: Role, content: Vec<ContentBlock>) -> Self {
        Self { role, content }
    }

    /// Create a user message with text content
    pub fn user(text: impl Into<String>) -> Self {
        Self {
            role: Role::User,
            content: vec![ContentBlock::Text { text: text.into() }],
        }
    }

    /// Create an assistant message with text content
    pub fn assistant(text: impl Into<String>) -> Self {
        Self {
            role: Role::Assistant,
            content: vec![ContentBlock::Text { text: text.into() }],
        }
    }

    /// Create a tool result message
    pub fn tool_result(
        tool_use_id: ToolCallId,
        content: impl Into<ToolResultContent>,
        is_error: bool,
    ) -> Self {
        Self {
            role: Role::Tool,
            content: vec![ContentBlock::ToolResult {
                tool_use_id,
                content: content.into(),
                is_error,
            }],
        }
    }

    /// Get all text content concatenated
    #[must_use]
    pub fn text(&self) -> String {
        self.content
            .iter()
            .filter_map(|b| b.as_text())
            .collect::<Vec<_>>()
            .join("")
    }

    /// Get all tool use blocks
    #[must_use]
    pub fn tool_uses(&self) -> Vec<(&ToolCallId, &ToolName, &JsonValue)> {
        self.content
            .iter()
            .filter_map(|b| b.as_tool_use())
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::ImageMediaType;

    fn png() -> ImageSource {
        ImageSource::from_bytes(ImageMediaType::Png, b"hello").unwrap()
    }

    #[test]
    fn tool_result_stored_before_blocks_existed_still_loads() {
        let stored = serde_json::json!({
            "role": "tool",
            "content": [{
                "type": "tool_result",
                "tool_use_id": "call_1",
                "content": "plain text",
                "is_error": false
            }]
        });
        let message: Message = serde_json::from_value(stored.clone()).unwrap();
        assert_eq!(
            message,
            Message::tool_result(ToolCallId::new("call_1"), "plain text", false)
        );
        assert_eq!(serde_json::to_value(&message).unwrap(), stored);
    }

    #[test]
    fn tool_result_blocks_round_trip() {
        let message = Message::tool_result(
            ToolCallId::new("call_1"),
            vec![
                ToolResultBlock::Text {
                    text: "see image".to_owned(),
                },
                ToolResultBlock::Image { source: png() },
            ],
            false,
        );
        let json = serde_json::to_value(&message).unwrap();
        assert_eq!(
            json["content"][0]["content"],
            serde_json::json!([
                {"type": "text", "text": "see image"},
                {"type": "image", "source": {
                    "type": "base64", "media_type": "image/png", "data": "aGVsbG8="
                }}
            ])
        );
        assert_eq!(serde_json::from_value::<Message>(json).unwrap(), message);
    }

    #[test]
    fn image_block_round_trips_in_a_user_message() {
        let message = Message::new(
            Role::User,
            vec![
                ContentBlock::text("what is this?"),
                ContentBlock::image(png()),
            ],
        );
        let json = serde_json::to_value(&message).unwrap();
        assert_eq!(json["content"][1]["type"], "image");
        assert_eq!(serde_json::from_value::<Message>(json).unwrap(), message);
        assert_eq!(message.text(), "what is this?");
    }

    #[test]
    fn stored_message_with_invalid_image_is_rejected() {
        for source in [
            serde_json::json!({"type": "base64", "media_type": "image/png", "data": "%%%"}),
            serde_json::json!({"type": "url", "url": "data:image/png;base64,aGVsbG8="}),
        ] {
            let in_user_message = serde_json::json!({
                "role": "user",
                "content": [{"type": "image", "source": source}]
            });
            serde_json::from_value::<Message>(in_user_message).unwrap_err();

            let in_tool_result = serde_json::json!({
                "role": "tool",
                "content": [{
                    "type": "tool_result",
                    "tool_use_id": "call_1",
                    "content": [{"type": "image", "source": source}],
                    "is_error": false
                }]
            });
            serde_json::from_value::<Message>(in_tool_result).unwrap_err();
        }
    }

    #[test]
    fn invalid_image_in_a_tool_result_reports_the_real_reason() {
        let content = serde_json::json!([{
            "type": "image",
            "source": {"type": "base64", "media_type": "image/png", "data": "%%%"}
        }]);
        let error = serde_json::from_value::<ToolResultContent>(content).unwrap_err();
        assert!(error.to_string().contains("base64"), "{error}");

        for wrong_shape in [serde_json::json!(null), serde_json::json!({"text": "x"})] {
            serde_json::from_value::<ToolResultContent>(wrong_shape).unwrap_err();
        }
    }

    #[test]
    fn tool_result_summary_describes_images_without_their_data() {
        let text = ToolResultContent::from("plain");
        assert_eq!(text.summary(), "plain");
        assert!(!text.has_images());

        let blocks = ToolResultContent::from(vec![
            ToolResultBlock::Text {
                text: "before".to_owned(),
            },
            ToolResultBlock::Image { source: png() },
            ToolResultBlock::Text {
                text: "after".to_owned(),
            },
        ]);
        assert_eq!(
            blocks.summary(),
            "before\n[image: image/png, 5 bytes]\nafter"
        );
        assert!(blocks.has_images());
        assert_eq!(blocks.images().count(), 1);
        assert!(!format!("{blocks:?}").contains("aGVsbG8="));
    }

    #[test]
    fn tool_name_valid() {
        ToolName::new("read_file").unwrap();
        ToolName::new("mcp__filesystem__read").unwrap();
        ToolName::new("tool-name").unwrap();
        ToolName::new("tool.name").unwrap();
    }

    #[test]
    fn tool_name_invalid() {
        assert!(matches!(ToolName::new(""), Err(ToolNameError::Empty)));
        assert!(matches!(
            ToolName::new("tool name"),
            Err(ToolNameError::InvalidFormat)
        ));
        assert!(matches!(
            ToolName::new("tool@name"),
            Err(ToolNameError::InvalidFormat)
        ));
        assert!(matches!(
            ToolName::new("a".repeat(ToolName::MAX_LEN + 1)),
            Err(ToolNameError::TooLong)
        ));
    }

    #[test]
    fn message_user() {
        let msg = Message::user("Hello");
        assert_eq!(msg.role, Role::User);
        assert_eq!(msg.text(), "Hello");
    }

    #[test]
    fn message_assistant() {
        let msg = Message::assistant("Hi there");
        assert_eq!(msg.role, Role::Assistant);
        assert_eq!(msg.text(), "Hi there");
    }

    #[test]
    fn system_prompt_clone_is_cheap() {
        let prompt = SystemPrompt::new("A long system prompt that would be expensive to clone");
        let cloned = prompt.clone();
        // Arc makes cloning cheap - just incrementing ref count
        assert_eq!(prompt.as_str(), cloned.as_str());
    }
}
