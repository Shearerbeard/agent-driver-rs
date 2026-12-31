//! Core types for agent-driver-rs
//!
//! This module contains fundamental types used throughout the library.

mod capabilities;
mod correlation;
mod image;
mod message;
mod model;

// Re-export all types
pub use capabilities::{ToolImagePolicy, VisionSupport};
pub use correlation::{CorrelationContext, CorrelationId};
pub use image::{Base64Data, ImageMediaType, ImageSource, ImageUrl};
pub use message::{
    ContentBlock, Message, Role, SystemPrompt, ToolCallId, ToolName, ToolResultBlock,
    ToolResultContent,
};
pub use model::{MaxTokens, ModelId, Temperature};
