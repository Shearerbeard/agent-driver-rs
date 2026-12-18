//! agent-driver-rs: A unified abstraction over multiple LLM providers
//!
//! This library provides:
//! - Streaming completions with multiple LLM providers (Claude, OpenAI, Bedrock, OpenRouter, Ollama)
//! - Dynamic tool registration and execution
//! - Mutable system prompts
//! - Robust task tracking with cascading cancellation
//!
//! # Example
//!
//! ```no_run
//! use agent_driver::{Session, SessionBuilder, SystemPrompt};
//! use agent_driver::config::ProviderConfig;
//!
//! #[tokio::main]
//! async fn main() -> Result<(), Box<dyn std::error::Error>> {
//!     let config = ProviderConfig::from_env()?;
//!     // ... build session and use
//!     Ok(())
//! }
//! ```

// Core modules
pub mod agent;
pub mod config;
pub mod error;
pub mod otel;
pub mod provider;
pub mod session;
pub mod streaming;
pub mod task;
pub mod tool;
pub mod types;

// Re-exports for convenience
pub use error::{
    AgentDriverError, AgentLoopError, AuthErrorKind, ConfigError, ImageSourceError, McpToolError,
    ModelIdError, ProviderError, SessionError, StreamError, StreamErrorKind, TaskPoolError,
    TemperatureError, ToolError, ToolNameError,
};

pub use types::{
    Base64Data, ContentBlock, CorrelationId, ImageMediaType, ImageSource, ImageUrl, MaxTokens,
    Message, ModelId, Role, SystemPrompt, Temperature, ToolCallId, ToolName, ToolResultBlock,
    ToolResultContent,
};

pub use config::ProviderConfig;

pub use streaming::{
    CollectedResponse, CompletionMetadata, CompletionStream, ContentBlockType, StopReason,
    StreamDelta, StreamEvent, StreamHandle, TokenUsage,
};

pub use tool::{
    DynTool, McpServerName, PluginId, Tool, ToolContext, ToolDefinition, ToolInput, ToolRegistry,
    ToolResult, ToolSchema, ToolSource,
};

pub use task::{TaskHandle, TaskPool, spawn_tracked};

pub use provider::{
    BoxedProvider, CompletionConfig, CompletionRequest, Provider, ProviderCapabilities,
    ProviderContext, ProviderInfo, SharedProvider, ToolImagePolicy, VisionSupport,
};

#[cfg(feature = "phoenix")]
pub use otel::{
    AgentLoopSpan, SessionOperationSpan, SpanKind as OpenInferenceSpanKind, ToolSpan, attr,
    get_tracer, get_tracer_provider, init_phoenix, init_tracer_provider, shutdown_phoenix,
};

#[cfg(any(test, feature = "test-support"))]
pub use provider::mock;

pub use session::{Session, SessionBuilder, SessionConfig};
