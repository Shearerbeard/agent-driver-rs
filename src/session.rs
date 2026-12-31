//! Session management for LLM conversations
//!
//! A session manages:
//! - Mutable system prompt
//! - Conversation message history
//! - Tool registry
//! - Cancellation and lifecycle

use std::sync::Arc;

use tokio::sync::RwLock;
use tokio_util::sync::CancellationToken;
use tokio_util::task::TaskTracker;

use crate::error::{ConfigError, SessionError, ToolError};
use crate::provider::{
    CompletionConfig, CompletionRequest, Provider, ProviderContext, validate_image_content,
};
use crate::streaming::{CollectedResponse, StreamHandle};
use crate::tool::{DynTool, ToolContext, ToolDefinition, ToolInput, ToolRegistry, ToolResult};
use crate::types::{
    ContentBlock, CorrelationId, MaxTokens, Message, ModelId, Role, SystemPrompt, ToolCallId,
    ToolName,
};

#[cfg(feature = "phoenix")]
use opentelemetry_sdk::trace::Tracer;

/// Default max history to prevent unbounded memory growth
pub const DEFAULT_MAX_HISTORY_MESSAGES: usize = 1000;

/// Configuration for a session
#[derive(Debug, Clone)]
pub struct SessionConfig {
    /// Model to use for completions
    pub model: ModelId,
    /// Default completion configuration
    pub completion_config: CompletionConfig,
    /// Maximum messages to retain in history (None = unlimited).
    ///
    /// An assistant tool call and its results (including any interleaved
    /// system messages before the next user or assistant turn) are trimmed
    /// together. A closed tool turn that straddles the limit is dropped whole,
    /// so the history can hold fewer messages than this (far fewer after a
    /// large parallel tool run). It holds more while the newest open tool turn
    /// alone is larger than the limit.
    pub max_history_messages: Option<usize>,
    /// Timeout for provider requests
    pub request_timeout: Option<std::time::Duration>,
    /// Sanitize tool schemas for OpenAI strict function calling (default: false)
    ///
    /// When true, tool schemas in outbound requests have all properties made
    /// required+nullable and `additionalProperties: false` added at every
    /// object level. This is needed for models/providers that require strict
    /// JSON Schema compliance.
    #[cfg(feature = "schema-sanitize")]
    pub sanitize_schemas: bool,
}

/// A conversation session with an LLM.
///
/// Sessions manage mutable state with split locks to avoid contention:
/// - System prompt (rarely changes)
/// - Message history (frequently appended)
/// - Tool registry (dynamically updated)
///
/// Use [`SessionBuilder`] to construct a session, then call [`send`](Self::send)
/// for one-shot completions or [`send_streaming`](Self::send_streaming) for
/// real-time streaming.
///
/// # Example
///
/// ```no_run
/// # async fn example() -> Result<(), Box<dyn std::error::Error>> {
/// use agent_driver::{SessionBuilder, SystemPrompt, ModelId};
///
/// // Build a session (provider must be set via SessionBuilder::provider)
/// let session = SessionBuilder::new()
///     .model(ModelId::new("claude-sonnet-4")?)
///     // .provider(my_provider)
///     // .system_prompt(SystemPrompt::new("You are helpful."))
///     .build()
///     .await?;
///
/// // Send a message and collect the response
/// let response = session.send("Hello!").await?;
/// println!("{}", response.text());
///
/// // Update the system prompt mid-conversation
/// session.set_system_prompt(SystemPrompt::new("Be concise.")).await;
///
/// // Shut down gracefully
/// session.shutdown().await;
/// # Ok(())
/// # }
/// ```
pub struct Session {
    provider: Arc<dyn Provider>,
    config: SessionConfig,

    // Split locks - independent mutation
    system_prompt: RwLock<SystemPrompt>,
    messages: RwLock<Vec<Message>>,
    tools: Arc<ToolRegistry>,

    cancellation: CancellationToken,
    task_tracker: TaskTracker,
    session_id: CorrelationId,
    #[cfg(feature = "phoenix")]
    otel_tracer: Option<std::sync::Arc<Tracer>>,
}

impl Session {
    /// Get the session ID
    pub fn session_id(&self) -> CorrelationId {
        self.session_id
    }

    /// Get the model ID
    pub fn model(&self) -> &ModelId {
        &self.config.model
    }

    /// Get the OTEL tracer if Phoenix tracing is enabled
    #[cfg(feature = "phoenix")]
    pub fn otel_tracer(&self) -> Option<std::sync::Arc<Tracer>> {
        self.otel_tracer.clone()
    }

    // System prompt management

    /// Get the current system prompt
    pub async fn system_prompt(&self) -> SystemPrompt {
        self.system_prompt.read().await.clone()
    }

    /// Set the system prompt
    pub async fn set_system_prompt(&self, prompt: SystemPrompt) {
        *self.system_prompt.write().await = prompt;
    }

    /// Get a reference to the tool registry
    pub fn tool_registry(&self) -> &Arc<ToolRegistry> {
        &self.tools
    }

    // Tool management (delegated to ToolRegistry)

    /// Register a tool
    pub async fn register_tool(&self, tool: DynTool) {
        self.tools.register(tool).await;
    }

    /// Remove a tool by name
    pub async fn remove_tool(&self, name: &ToolName) -> Option<DynTool> {
        self.tools.unregister(name).await
    }

    /// Get a tool by name
    pub async fn get_tool(&self, name: &ToolName) -> Option<DynTool> {
        self.tools.get(name).await
    }

    /// List all registered tools
    pub async fn list_tools(&self) -> Vec<ToolDefinition> {
        self.tools.list().await
    }

    // Message management

    /// Add a message to the history
    pub async fn add_message(&self, message: Message) {
        let mut msgs = self.messages.write().await;
        msgs.push(message);

        if let Some(max) = self.config.max_history_messages {
            let cut = history_trim_point(&msgs, max);
            msgs.drain(..cut);
        }
    }

    /// Get all messages in the history
    pub async fn messages(&self) -> Vec<Message> {
        self.messages.read().await.clone()
    }

    /// Clear the message history
    pub async fn clear_messages(&self) {
        self.messages.write().await.clear();
    }

    /// Get the number of messages in history
    pub async fn message_count(&self) -> usize {
        self.messages.read().await.len()
    }

    // Completions

    /// Send a message and get a streaming response
    #[must_use = "ignoring this result can silently drop session errors"]
    pub async fn send_streaming(
        &self,
        msg: impl Into<String>,
    ) -> Result<StreamHandle, SessionError> {
        self.send_message_streaming(Message::user(msg)).await
    }

    /// Send a full user message, for example one with images, and get a
    /// streaming response.
    ///
    /// Like [`send_streaming`](Self::send_streaming), this stores the message
    /// but not the assistant reply.
    ///
    /// The message is checked before it is stored, and a message that fails
    /// is not added to history. A message without the user role fails with
    /// [`SessionError::NotUserMessage`]. A message with an image this provider
    /// and model cannot take fails with
    /// [`ProviderError::UnsupportedContent`](crate::error::ProviderError::UnsupportedContent).
    /// Any later failure, such as the provider rejecting the request, leaves
    /// the message in history, as [`send_streaming`](Self::send_streaming) does.
    #[must_use = "ignoring this result can silently drop session errors"]
    pub async fn send_message_streaming(
        &self,
        message: Message,
    ) -> Result<StreamHandle, SessionError> {
        if message.role != Role::User {
            return Err(SessionError::NotUserMessage { role: message.role });
        }
        validate_image_content(
            self.provider.info(),
            std::slice::from_ref(&message),
            self.config.completion_config.tool_image_policy,
        )?;
        self.add_message(message).await;
        self.start_completion_stream().await
    }

    /// Continue a streaming conversation without adding a new user message
    ///
    /// Use this after processing tool calls: the assistant's tool_use message and
    /// the tool result messages are already in history, so we just need to send
    /// the current history back to the provider for the next turn.
    #[must_use = "ignoring this result can silently drop session errors"]
    pub async fn continue_streaming(&self) -> Result<StreamHandle, SessionError> {
        self.start_completion_stream().await
    }

    /// Start a completion stream from the current session state.
    async fn start_completion_stream(&self) -> Result<StreamHandle, SessionError> {
        let request = self.build_completion_request().await;
        let ctx = self.new_provider_context();
        Ok(self.provider.complete_stream(request, ctx).await?)
    }

    /// Snapshot session state into a completion request.
    ///
    /// Reads system prompt, messages, and tools under their respective locks,
    /// releasing each lock before moving to the next.
    async fn build_completion_request(&self) -> CompletionRequest {
        let system = self.system_prompt.read().await.clone();
        let messages = self.messages.read().await.clone();
        #[allow(
            unused_mut,
            reason = "mutated only when schema-sanitize feature is enabled"
        )]
        let mut tools = self.tools.list().await;

        // Apply schema sanitization if configured
        #[cfg(feature = "schema-sanitize")]
        if self.config.sanitize_schemas {
            for tool in &mut tools {
                tool.input_schema = tool.input_schema.sanitize_openai();
            }
        }

        CompletionRequest {
            model: self.config.model.clone(),
            system: Some(system),
            messages,
            tools,
            config: self.config.completion_config.clone(),
        }
    }

    /// Create a fresh provider context with a child cancellation token.
    fn new_provider_context(&self) -> ProviderContext {
        ProviderContext::new(
            self.session_id,
            self.cancellation.child_token(),
            self.task_tracker.clone(),
        )
    }

    /// Send a message and collect the full response
    #[must_use = "ignoring this result can silently drop session errors"]
    pub async fn send(&self, msg: impl Into<String>) -> Result<CollectedResponse, SessionError> {
        self.send_message(Message::user(msg)).await
    }

    /// Send a full user message, for example one with images, and collect the
    /// full response.
    ///
    /// Like [`send`](Self::send), this stores both the message and the
    /// assistant reply. See
    /// [`send_message_streaming`](Self::send_message_streaming) for the checks
    /// made before the message is stored.
    #[must_use = "ignoring this result can silently drop session errors"]
    pub async fn send_message(&self, message: Message) -> Result<CollectedResponse, SessionError> {
        let handle = self.send_message_streaming(message).await?;
        let response = handle.collect().await?;

        // Add assistant response to history
        if !response.content.is_empty() {
            self.add_message(Message::new(Role::Assistant, response.content.clone()))
                .await;
        }

        Ok(response)
    }

    /// Send a completion request with explicit messages (doesn't add to history)
    #[must_use = "ignoring this result can silently drop session errors"]
    pub async fn complete(
        &self,
        request: CompletionRequest,
    ) -> Result<CollectedResponse, SessionError> {
        let ctx = self.new_provider_context();
        let handle = self.provider.complete_stream(request, ctx).await?;
        Ok(handle.collect().await?)
    }

    // Tool execution

    /// Execute a tool and add the result to history
    #[must_use = "ignoring this result can silently drop session errors"]
    pub async fn execute_tool(
        &self,
        id: ToolCallId,
        name: &ToolName,
        input: ToolInput,
    ) -> Result<ToolResult, SessionError> {
        let tool = self
            .tools
            .get(name)
            .await
            .ok_or_else(|| ToolError::NotFound(name.clone()))?;

        let result = tool
            .execute(&input, &ToolContext::new(self.cancellation.child_token()))
            .await?;
        let result = self.storable_tool_result(result);

        // Add tool result to history, images included
        self.add_message(Message::tool_result(
            id,
            result.clone().into_content(),
            result.is_error(),
        ))
        .await;

        Ok(result)
    }

    /// Turn a tool result this session cannot send into an error result.
    ///
    /// A tool-result image can be one the request validator rejects: any
    /// image under [`ToolImagePolicy::Error`](crate::provider::ToolImagePolicy::Error)
    /// on a provider that cannot take it, or a URL image on a provider with no
    /// URL form (unless it would only be sent as a marker). Storing it would make every later request fail, so the
    /// result is replaced here by an error result that describes it. Other
    /// results pass through.
    pub(crate) fn storable_tool_result(&self, result: ToolResult) -> ToolResult {
        let ToolResult::Success { content } = &result else {
            return result;
        };
        if !content.has_images() {
            return result;
        }
        let candidate = Message::tool_result(ToolCallId::new("candidate"), content.clone(), false);
        match validate_image_content(
            self.provider.info(),
            std::slice::from_ref(&candidate),
            self.config.completion_config.tool_image_policy,
        ) {
            Ok(()) => result,
            Err(_) => ToolResult::error(format!(
                "The tool returned an image that this provider and model cannot take in a \
                 tool result. The image was dropped. Tool output: {}",
                content.summary()
            )),
        }
    }

    /// Process tool calls from a response
    ///
    /// Executes each tool call and adds results to history.
    /// Returns the tool results.
    #[must_use = "ignoring this result can silently drop session errors"]
    pub async fn process_tool_calls(
        &self,
        response: &CollectedResponse,
    ) -> Result<Vec<ToolResult>, SessionError> {
        let mut results = Vec::new();

        for block in &response.content {
            if let ContentBlock::ToolUse { id, name, input } = block {
                let tool_input =
                    ToolInput::from_value(input.clone()).map_err(|e| ToolError::InvalidInput {
                        tool_name: Some(name.clone()),
                        message: e.to_string(),
                    })?;
                let result = self.execute_tool(id.clone(), name, tool_input).await?;
                results.push(result);
            }
        }

        Ok(results)
    }

    // Lifecycle

    /// Request cancellation of all operations
    pub fn cancel(&self) {
        self.cancellation.cancel();
    }

    /// Check if cancellation has been requested
    pub fn is_cancelled(&self) -> bool {
        self.cancellation.is_cancelled()
    }

    /// Get a child cancellation token
    pub fn child_token(&self) -> CancellationToken {
        self.cancellation.child_token()
    }

    /// Shut down the session gracefully
    pub async fn shutdown(&self) {
        self.cancellation.cancel();
        self.task_tracker.close();
        self.task_tracker.wait().await;
    }
}

impl std::fmt::Debug for Session {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Session")
            .field("session_id", &self.session_id)
            .field("model", &self.config.model)
            .field("is_cancelled", &self.is_cancelled())
            .finish_non_exhaustive()
    }
}

/// Whether a message role ends a preceding assistant tool-call turn.
///
/// Matches the hoisting pass in `provider::tool_image_hoist`: tool results and
/// interleaved system messages belong to the open tool turn until the next
/// assistant or user message.
fn ends_tool_turn(role: Role) -> bool {
    match role {
        Role::Assistant | Role::User => true,
        Role::Tool | Role::System => false,
    }
}

/// Number of leading messages to drop so the history fits `max` messages.
///
/// An assistant tool-call message and the tool results (including any
/// interleaved system messages) that answer it are one unit: the kept history
/// never starts with a tool result whose call was dropped. When a cut lands
/// inside a closed tool turn, the whole turn is dropped, which can keep fewer
/// than `max` messages. When it lands inside the newest open tool turn (no
/// later user or assistant message yet), that whole turn is kept instead,
/// which can keep more than `max` until a later user or assistant turn closes
/// it.
fn history_trim_point(msgs: &[Message], max: usize) -> usize {
    let Some(excess) = msgs.len().checked_sub(max).filter(|&n| n > 0) else {
        return 0;
    };

    // If the naive cut would start on orphaned tool results with no owning
    // assistant tool call, advance past them unless nothing else would remain.
    let skip_leading_tools = || {
        let orphans = msgs[excess..]
            .iter()
            .take_while(|m| m.role == Role::Tool)
            .count();
        if excess + orphans < msgs.len() {
            excess + orphans
        } else {
            excess
        }
    };

    let Some(turn_start) = msgs[..excess].iter().rposition(|m| ends_tool_turn(m.role)) else {
        return skip_leading_tools();
    };

    if msgs[turn_start].role != Role::Assistant || msgs[turn_start].tool_uses().is_empty() {
        return skip_leading_tools();
    }

    let turn_end = msgs[excess..]
        .iter()
        .position(|m| ends_tool_turn(m.role))
        .map_or(msgs.len(), |offset| excess + offset);

    if turn_end == msgs.len() {
        // Still an open turn: keep it whole even if it exceeds `max`.
        turn_start
    } else {
        // A later user or assistant turn allows dropping this turn as a unit.
        turn_end
    }
}

/// Builder for creating sessions
pub struct SessionBuilder {
    provider: Option<Arc<dyn Provider>>,
    model: Option<ModelId>,
    completion_config: Option<CompletionConfig>,
    system_prompt: Option<SystemPrompt>,
    max_history_messages: Option<usize>,
    request_timeout: Option<std::time::Duration>,
    tools: Vec<DynTool>,
    #[cfg(feature = "schema-sanitize")]
    sanitize_schemas: bool,
    #[cfg(feature = "phoenix")]
    otel_tracer: Option<std::sync::Arc<Tracer>>,
}

impl SessionBuilder {
    /// Create a new session builder
    #[must_use]
    pub fn new() -> Self {
        Self {
            provider: None,
            model: None,
            completion_config: None,
            system_prompt: None,
            max_history_messages: None,
            request_timeout: None,
            tools: Vec::new(),
            #[cfg(feature = "schema-sanitize")]
            sanitize_schemas: false,
            #[cfg(feature = "phoenix")]
            otel_tracer: None,
        }
    }

    /// Set the provider (accepts `Arc<dyn Provider>`)
    #[must_use]
    pub fn provider(mut self, p: Arc<dyn Provider>) -> Self {
        self.provider = Some(p);
        self
    }

    /// Convenience: wrap a concrete provider in Arc
    #[must_use]
    pub fn with_provider(mut self, p: impl Provider + 'static) -> Self {
        self.provider = Some(Arc::new(p));
        self
    }

    /// Set the model to use
    #[must_use]
    pub fn model(mut self, m: ModelId) -> Self {
        self.model = Some(m);
        self
    }

    /// Set the completion configuration
    #[must_use]
    pub fn completion_config(mut self, c: CompletionConfig) -> Self {
        self.completion_config = Some(c);
        self
    }

    /// Set max tokens (convenience method)
    #[must_use]
    pub fn max_tokens(mut self, tokens: MaxTokens) -> Self {
        let config = self
            .completion_config
            .get_or_insert_with(CompletionConfig::default);
        config.max_tokens = tokens;
        self
    }

    /// Set the system prompt
    #[must_use]
    pub fn system_prompt(mut self, p: SystemPrompt) -> Self {
        self.system_prompt = Some(p);
        self
    }

    /// Add a tool
    #[must_use]
    pub fn tool(mut self, t: DynTool) -> Self {
        self.tools.push(t);
        self
    }

    /// Add multiple tools
    #[must_use]
    pub fn tools(mut self, tools: impl IntoIterator<Item = DynTool>) -> Self {
        self.tools.extend(tools);
        self
    }

    /// Set the maximum message history size.
    ///
    /// See [`SessionConfig::max_history_messages`] for how tool turns are kept
    /// whole.
    #[must_use]
    pub fn max_history(mut self, max: usize) -> Self {
        self.max_history_messages = Some(max);
        self
    }

    /// Set the request timeout
    #[must_use]
    pub fn timeout(mut self, t: std::time::Duration) -> Self {
        self.request_timeout = Some(t);
        self
    }

    /// Enable schema sanitization for OpenAI strict function calling
    ///
    /// When true, tool schemas in outbound requests have all properties made
    /// required+nullable and `additionalProperties: false` added at every
    /// object level.
    #[cfg(feature = "schema-sanitize")]
    #[must_use]
    pub fn sanitize_schemas(mut self, enabled: bool) -> Self {
        self.sanitize_schemas = enabled;
        self
    }

    /// Set the Phoenix tracer for tracing
    #[cfg(feature = "phoenix")]
    #[must_use]
    pub fn otel_tracer(mut self, tracer: std::sync::Arc<Tracer>) -> Self {
        self.otel_tracer = Some(tracer);
        self
    }

    /// Build the session
    ///
    /// This is async to properly register tools.
    pub async fn build(self) -> Result<Session, ConfigError> {
        let provider = self
            .provider
            .ok_or(ConfigError::MissingField { field: "provider" })?;
        let model = self
            .model
            .ok_or(ConfigError::MissingField { field: "model" })?;
        let completion_config = self.completion_config.unwrap_or_default();

        let registry = Arc::new(ToolRegistry::new());

        let config = SessionConfig {
            model,
            completion_config,
            // Use provided value, or default to prevent unbounded memory growth
            max_history_messages: self
                .max_history_messages
                .or(Some(DEFAULT_MAX_HISTORY_MESSAGES)),
            request_timeout: self.request_timeout,
            #[cfg(feature = "schema-sanitize")]
            sanitize_schemas: self.sanitize_schemas,
        };

        // Register initial tools
        for tool in self.tools {
            registry.register(tool).await;
        }

        let session = Session {
            provider,
            config,
            system_prompt: RwLock::new(self.system_prompt.unwrap_or_else(SystemPrompt::empty)),
            messages: RwLock::new(Vec::new()),
            tools: registry,
            cancellation: CancellationToken::new(),
            task_tracker: TaskTracker::new(),
            session_id: CorrelationId::generate(),
            #[cfg(feature = "phoenix")]
            otel_tracer: self.otel_tracer,
        };

        Ok(session)
    }
}

impl Default for SessionBuilder {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::provider::{MockProvider, mock_text_response};
    use crate::tool::{FnTool, ToolDefinition, ToolInput, ToolResult, ToolSchema};
    use futures::FutureExt as _;
    use std::sync::Arc;

    fn model() -> ModelId {
        ModelId::new("mock-model").unwrap()
    }

    fn mock_session(responses: Vec<Vec<crate::streaming::StreamEvent>>) -> SessionBuilder {
        SessionBuilder::new()
            .with_provider(MockProvider::new(responses))
            .model(model())
    }

    #[tokio::test]
    async fn send_adds_user_and_assistant_messages() {
        let session = mock_session(vec![mock_text_response("Hello back!")])
            .build()
            .await
            .unwrap();

        let response = session.send("hi").await.unwrap();
        assert_eq!(response.text(), "Hello back!");

        let msgs = session.messages().await;
        assert_eq!(msgs.len(), 2);
        assert_eq!(msgs[0].role, Role::User);
        assert_eq!(msgs[0].text(), "hi");
        assert_eq!(msgs[1].role, Role::Assistant);
        assert_eq!(msgs[1].text(), "Hello back!");
    }

    #[tokio::test]
    async fn send_streaming_adds_user_message() {
        let session = mock_session(vec![mock_text_response("streamed")])
            .build()
            .await
            .unwrap();

        let handle = session.send_streaming("hello").await.unwrap();
        let response = handle.collect().await.unwrap();
        assert_eq!(response.text(), "streamed");

        let msgs = session.messages().await;
        // send_streaming only adds the user message; assistant is NOT auto-added
        assert_eq!(msgs.len(), 1);
        assert_eq!(msgs[0].role, Role::User);
        assert_eq!(msgs[0].text(), "hello");
    }

    #[tokio::test]
    async fn history_trimming() {
        let session = mock_session(vec![
            mock_text_response("r1"),
            mock_text_response("r2"),
            mock_text_response("r3"),
        ])
        .max_history(4)
        .build()
        .await
        .unwrap();

        // Each send() adds 2 messages (user + assistant)
        session.send("m1").await.unwrap(); // history: [user, assistant] = 2
        session.send("m2").await.unwrap(); // history: [user, assistant, user, assistant] = 4
        session.send("m3").await.unwrap(); // history would be 6, trimmed to 4

        let msgs = session.messages().await;
        assert_eq!(msgs.len(), 4);
        // Oldest 2 messages were trimmed (user m1, assistant r1)
        assert_eq!(msgs[0].role, Role::User);
        assert_eq!(msgs[0].text(), "m2");
        assert_eq!(msgs[1].role, Role::Assistant);
        assert_eq!(msgs[1].text(), "r2");
    }

    fn tool_call(ids: &[&str]) -> Message {
        let blocks = ids
            .iter()
            .map(|id| ContentBlock::ToolUse {
                id: ToolCallId::new(*id),
                name: ToolName::new("echo").unwrap(),
                input: serde_json::json!({}),
            })
            .collect();
        Message::new(Role::Assistant, blocks)
    }

    fn tool_result(id: &str) -> Message {
        Message::tool_result(ToolCallId::new(id), "ok", false)
    }

    async fn roles_after(max: usize, messages: Vec<Message>) -> Vec<Role> {
        let session = mock_session(vec![]).max_history(max).build().await.unwrap();
        for message in messages {
            session.add_message(message).await;
        }
        session.messages().await.iter().map(|m| m.role).collect()
    }

    #[tokio::test]
    async fn trimming_drops_results_with_their_tool_call() {
        // Plain trimming to 3 would keep [tool, assistant, user].
        let roles = roles_after(
            3,
            vec![
                Message::user("q1"),
                tool_call(&["a"]),
                tool_result("a"),
                Message::assistant("done"),
                Message::user("q2"),
            ],
        )
        .await;
        assert_eq!(roles, vec![Role::Assistant, Role::User]);
    }

    #[tokio::test]
    async fn trimming_does_not_split_parallel_results() {
        // Plain trimming to 3 would keep the second result without the first.
        let roles = roles_after(
            3,
            vec![
                tool_call(&["a", "b"]),
                tool_result("a"),
                tool_result("b"),
                Message::assistant("done"),
                Message::user("q2"),
            ],
        )
        .await;
        assert_eq!(roles, vec![Role::Assistant, Role::User]);
    }

    #[tokio::test]
    async fn trimming_keeps_newest_tool_turn_larger_than_limit() {
        let roles = roles_after(
            2,
            vec![
                Message::user("q1"),
                tool_call(&["a", "b"]),
                tool_result("a"),
                tool_result("b"),
            ],
        )
        .await;
        assert_eq!(roles, vec![Role::Assistant, Role::Tool, Role::Tool]);
    }

    #[tokio::test]
    async fn trimming_drops_whole_turn_when_user_message_follows() {
        let roles = roles_after(
            3,
            vec![
                tool_call(&["a", "b"]),
                tool_result("a"),
                tool_result("b"),
                Message::user("q2"),
            ],
        )
        .await;
        assert_eq!(roles, vec![Role::User]);
    }

    #[tokio::test]
    async fn trimming_keeps_only_newest_of_consecutive_tool_turns() {
        let roles = roles_after(
            3,
            vec![
                Message::user("q1"),
                tool_call(&["a"]),
                tool_result("a"),
                tool_call(&["b"]),
                tool_result("b"),
            ],
        )
        .await;
        assert_eq!(roles, vec![Role::Assistant, Role::Tool]);
    }

    #[tokio::test]
    async fn trimming_orphan_results_falls_back_to_plain_cut() {
        let roles = roles_after(
            1,
            vec![Message::user("q1"), tool_result("a"), tool_result("b")],
        )
        .await;
        assert_eq!(roles, vec![Role::Tool]);
    }

    #[tokio::test]
    async fn trimming_with_zero_limit_keeps_only_an_open_tool_turn() {
        let open_turn = vec![tool_call(&["a"]), tool_result("a")];
        assert_eq!(
            roles_after(0, open_turn.clone()).await,
            vec![Role::Assistant, Role::Tool]
        );

        let mut closed_turn = open_turn;
        closed_turn.push(Message::assistant("done"));
        assert_eq!(roles_after(0, closed_turn).await, Vec::<Role>::new());
    }

    #[tokio::test]
    async fn trimming_keeps_whole_tool_turn_that_fits() {
        let roles = roles_after(
            3,
            vec![
                Message::user("q1"),
                Message::assistant("r1"),
                tool_call(&["a"]),
                tool_result("a"),
                Message::assistant("done"),
            ],
        )
        .await;
        assert_eq!(roles, vec![Role::Assistant, Role::Tool, Role::Assistant]);
    }

    fn tool_call_ids(message: &Message) -> Vec<&str> {
        message
            .tool_uses()
            .into_iter()
            .map(|(id, _, _)| id.as_str())
            .collect()
    }

    fn tool_result_ids(message: &Message) -> Vec<&str> {
        message
            .content
            .iter()
            .filter_map(|block| match block {
                ContentBlock::ToolResult { tool_use_id, .. } => Some(tool_use_id.as_str()),
                ContentBlock::Text { .. }
                | ContentBlock::Thinking { .. }
                | ContentBlock::SignedThinking { .. }
                | ContentBlock::RedactedThinking { .. }
                | ContentBlock::OpaqueReasoning { .. }
                | ContentBlock::OpenRouterReasoningDetails { .. }
                | ContentBlock::EncryptedReasoning { .. }
                | ContentBlock::ToolUse { .. }
                | ContentBlock::Image { .. } => None,
            })
            .collect()
    }

    #[tokio::test]
    async fn trimming_keeps_open_tool_turn_across_system_message_and_trims_as_unit() {
        let session = mock_session(vec![]).max_history(3).build().await.unwrap();
        session.add_message(tool_call(&["a", "b"])).await;
        session.add_message(tool_result("a")).await;
        session
            .add_message(Message::new(
                Role::System,
                vec![ContentBlock::text("instruction")],
            ))
            .await;
        session.add_message(tool_result("b")).await;

        let kept = session.messages().await;
        let roles: Vec<Role> = kept.iter().map(|m| m.role).collect();
        assert_eq!(
            roles,
            vec![Role::Assistant, Role::Tool, Role::System, Role::Tool]
        );
        assert_eq!(tool_call_ids(&kept[0]), vec!["a", "b"]);
        assert_eq!(tool_result_ids(&kept[1]), vec!["a"]);
        assert_eq!(kept[2].text(), "instruction");
        assert_eq!(tool_result_ids(&kept[3]), vec!["b"]);

        // Once a later assistant turn arrives, the whole tool turn trims as a unit.
        session.add_message(Message::assistant("done")).await;
        let after_assistant = session.messages().await;
        assert_eq!(after_assistant.len(), 1);
        assert_eq!(after_assistant[0].role, Role::Assistant);
        assert_eq!(after_assistant[0].text(), "done");
        assert!(tool_call_ids(&after_assistant[0]).is_empty());
        assert!(tool_result_ids(&after_assistant[0]).is_empty());
    }

    #[tokio::test]
    async fn trimming_drops_tool_turn_with_system_message_when_user_turn_follows() {
        let session = mock_session(vec![]).max_history(2).build().await.unwrap();
        session.add_message(tool_call(&["a", "b"])).await;
        session.add_message(tool_result("a")).await;
        session
            .add_message(Message::new(
                Role::System,
                vec![ContentBlock::text("instruction")],
            ))
            .await;

        // Still open after the system message: keep the turn whole even above max_history(2).
        let mid = session.messages().await;
        assert_eq!(
            mid.iter().map(|m| m.role).collect::<Vec<_>>(),
            vec![Role::Assistant, Role::Tool, Role::System]
        );
        assert_eq!(tool_call_ids(&mid[0]), vec!["a", "b"]);
        assert_eq!(tool_result_ids(&mid[1]), vec!["a"]);

        session.add_message(tool_result("b")).await;
        let open = session.messages().await;
        assert_eq!(
            open.iter().map(|m| m.role).collect::<Vec<_>>(),
            vec![Role::Assistant, Role::Tool, Role::System, Role::Tool]
        );
        assert_eq!(tool_call_ids(&open[0]), vec!["a", "b"]);
        assert_eq!(tool_result_ids(&open[1]), vec!["a"]);
        assert_eq!(tool_result_ids(&open[3]), vec!["b"]);

        // A later user turn closes the open turn and trims it as a unit.
        session.add_message(Message::user("next")).await;
        let closed = session.messages().await;
        assert_eq!(closed.len(), 1);
        assert_eq!(closed[0].role, Role::User);
        assert_eq!(closed[0].text(), "next");
    }

    #[tokio::test]
    async fn trimming_skips_late_orphan_tool_result_at_boundary() {
        let session = mock_session(vec![]).max_history(2).build().await.unwrap();
        session.add_message(tool_call(&["a", "b"])).await;
        session.add_message(tool_result("a")).await;
        session.add_message(Message::user("wait")).await;
        // Late result arrives after the turn was closed and trimmed.
        session.add_message(tool_result("b")).await;
        session.add_message(Message::assistant("done")).await;

        let kept = session.messages().await;
        assert_eq!(kept.len(), 1);
        assert_eq!(kept[0].role, Role::Assistant);
        assert_eq!(kept[0].text(), "done");
    }

    #[tokio::test]
    async fn image_request_to_a_model_without_vision_is_rejected_before_sending() {
        use crate::types::{ImageMediaType, ImageSource};

        let session = mock_session(vec![mock_text_response("reply")])
            .build()
            .await
            .unwrap();
        let source = ImageSource::from_bytes(ImageMediaType::Png, b"png").unwrap();
        session
            .add_message(Message::new(Role::User, vec![ContentBlock::image(source)]))
            .await;

        let error = session.continue_streaming().await.err().unwrap();
        assert!(
            matches!(
                error,
                SessionError::Provider(crate::error::ProviderError::UnsupportedContent { .. })
            ),
            "{error:?}"
        );

        // The queued response was not consumed by the rejected request.
        session.clear_messages().await;
        assert_eq!(session.send("hi").await.unwrap().text(), "reply");
    }

    /// A mock that accepts images, shared so the test can read its requests.
    fn vision_mock(responses: Vec<Vec<crate::streaming::StreamEvent>>) -> Arc<MockProvider> {
        let mock = MockProvider::new(responses);
        let mut capabilities = mock.capabilities();
        capabilities.vision = crate::provider::VisionSupport::Supported;
        capabilities.tool_result_images = true;
        Arc::new(mock.with_capabilities(capabilities))
    }

    fn image_message() -> Message {
        use crate::types::{ImageMediaType, ImageSource};

        let source = ImageSource::from_bytes(ImageMediaType::Png, b"png").unwrap();
        Message::new(
            Role::User,
            vec![
                ContentBlock::text("what is this?"),
                ContentBlock::image(source),
            ],
        )
    }

    #[tokio::test]
    async fn send_message_stores_the_image_message_and_the_reply() {
        let mock = vision_mock(vec![mock_text_response("a cat")]);
        let session = SessionBuilder::new()
            .provider(Arc::clone(&mock) as Arc<dyn Provider>)
            .model(model())
            .build()
            .await
            .unwrap();

        let response = session.send_message(image_message()).await.unwrap();
        assert_eq!(response.text(), "a cat");

        let history = session.messages().await;
        assert_eq!(history.len(), 2);
        assert_eq!(history[0], image_message());
        assert_eq!(history[1].role, Role::Assistant);

        let requests = mock.requests();
        assert_eq!(requests.len(), 1);
        assert_eq!(requests[0].messages, vec![image_message()]);
    }

    #[tokio::test]
    async fn send_message_streaming_stores_only_the_user_message() {
        let mock = vision_mock(vec![mock_text_response("a cat")]);
        let session = SessionBuilder::new()
            .provider(mock as Arc<dyn Provider>)
            .model(model())
            .build()
            .await
            .unwrap();

        let handle = session
            .send_message_streaming(image_message())
            .await
            .unwrap();
        handle.collect().await.unwrap();

        assert_eq!(session.messages().await, vec![image_message()]);
    }

    #[tokio::test]
    async fn rejected_image_message_is_not_stored() {
        let mock = Arc::new(MockProvider::new(vec![mock_text_response("reply")]));
        let session = SessionBuilder::new()
            .provider(Arc::clone(&mock) as Arc<dyn Provider>)
            .model(model())
            .build()
            .await
            .unwrap();
        session.add_message(Message::user("earlier")).await;

        let error = session.send_message(image_message()).await.unwrap_err();
        assert!(
            matches!(
                error,
                SessionError::Provider(crate::error::ProviderError::UnsupportedContent { .. })
            ),
            "{error:?}"
        );
        assert_eq!(session.messages().await, vec![Message::user("earlier")]);
        assert!(mock.requests().is_empty(), "nothing should be sent");

        // The session still works for a text turn.
        assert_eq!(session.send("hi").await.unwrap().text(), "reply");
    }

    #[tokio::test]
    async fn send_message_rejects_a_non_user_message_without_storing_it() {
        let session = mock_session(vec![]).build().await.unwrap();

        for message in [
            Message::assistant("I am the model"),
            Message::new(Role::System, vec![ContentBlock::text("rules")]),
            Message::tool_result(ToolCallId::new("call_1"), "out", false),
        ] {
            let expected = message.role;
            let error = session.send_message_streaming(message).await.err().unwrap();
            assert!(
                matches!(error, SessionError::NotUserMessage { role } if role == expected),
                "{error:?}"
            );
        }
        assert!(session.messages().await.is_empty());
    }

    #[tokio::test]
    async fn execute_tool_stores_image_blocks_in_history() {
        use crate::types::{ImageMediaType, ImageSource, ToolResultBlock, ToolResultContent};

        let session = mock_session(vec![]).build().await.unwrap();
        let definition = ToolDefinition::new(
            ToolName::new("screenshot").unwrap(),
            "Takes a screenshot",
            ToolSchema::empty(),
        );
        let blocks = vec![
            ToolResultBlock::Text {
                text: "the page".to_owned(),
            },
            ToolResultBlock::Image {
                source: ImageSource::from_bytes(ImageMediaType::Png, b"png").unwrap(),
            },
        ];
        let returned = blocks.clone();
        let tool: crate::tool::DynTool = Arc::new(FnTool::new(definition, move |_input, _ctx| {
            let blocks = returned.clone();
            async move { Ok(ToolResult::blocks(blocks)) }.boxed()
        }));
        session.register_tool(tool).await;

        let result = session
            .execute_tool(
                ToolCallId::new("call_1"),
                &ToolName::new("screenshot").unwrap(),
                ToolInput::default(),
            )
            .await
            .unwrap();
        assert_eq!(result.summary(), "the page\n[image: image/png, 3 bytes]");

        let history = session.messages().await;
        let [
            ContentBlock::ToolResult {
                content, is_error, ..
            },
        ] = history[0].content.as_slice()
        else {
            panic!("expected one tool result, got {:?}", history[0].content);
        };
        assert!(!is_error);
        assert_eq!(content, &ToolResultContent::Blocks(blocks));
    }

    #[tokio::test]
    async fn send_message_rejects_a_tool_result_image_in_a_user_message() {
        use crate::types::{ImageMediaType, ImageSource, ToolResultBlock};

        let session = mock_session(vec![]).build().await.unwrap();
        let source = ImageSource::from_bytes(ImageMediaType::Png, b"png").unwrap();
        let message = Message::new(
            Role::User,
            vec![ContentBlock::ToolResult {
                tool_use_id: ToolCallId::new("call_1"),
                content: vec![ToolResultBlock::Image { source }].into(),
                is_error: false,
            }],
        );

        let error = session.send_message_streaming(message).await.err().unwrap();
        let SessionError::Provider(crate::error::ProviderError::UnsupportedContent {
            message, ..
        }) = &error
        else {
            panic!("expected unsupported content, got {error:?}");
        };
        assert!(message.contains("must be in a tool message"), "{message}");
        assert!(session.messages().await.is_empty());
    }

    #[tokio::test]
    async fn tool_image_under_the_error_policy_is_stored_as_a_text_error() {
        use crate::provider::ToolImagePolicy;
        use crate::types::{ImageMediaType, ImageSource, ToolResultBlock, ToolResultContent};

        let session = mock_session(vec![mock_text_response("ok")])
            .completion_config(
                CompletionConfig::default().with_tool_image_policy(ToolImagePolicy::Error),
            )
            .build()
            .await
            .unwrap();
        let definition = ToolDefinition::new(
            ToolName::new("screenshot").unwrap(),
            "Takes a screenshot",
            ToolSchema::empty(),
        );
        let tool: crate::tool::DynTool = Arc::new(FnTool::new(definition, |_input, _ctx| {
            async {
                Ok(ToolResult::blocks(vec![
                    ToolResultBlock::Text {
                        text: "the page".to_owned(),
                    },
                    ToolResultBlock::Image {
                        source: ImageSource::from_bytes(ImageMediaType::Png, b"png").unwrap(),
                    },
                ]))
            }
            .boxed()
        }));
        session.register_tool(tool).await;

        let result = session
            .execute_tool(
                ToolCallId::new("call_1"),
                &ToolName::new("screenshot").unwrap(),
                ToolInput::default(),
            )
            .await
            .unwrap();
        assert!(result.is_error());
        assert!(
            result
                .summary()
                .ends_with("the page\n[image: image/png, 3 bytes]")
        );

        let history = session.messages().await;
        let [
            ContentBlock::ToolResult {
                content: ToolResultContent::Text(_),
                is_error: true,
                ..
            },
        ] = history[0].content.as_slice()
        else {
            panic!("expected a text error result, got {:?}", history[0].content);
        };

        // History holds no image, so the next request is accepted.
        assert_eq!(
            session
                .continue_streaming()
                .await
                .unwrap()
                .collect()
                .await
                .unwrap()
                .text(),
            "ok"
        );
    }

    #[tokio::test]
    async fn tool_url_image_on_a_provider_without_urls_is_stored_as_a_text_error() {
        use crate::types::{ImageSource, ToolResultBlock};

        // Vision and native tool images, but no URL form: as on Bedrock.
        let mock = MockProvider::new(vec![mock_text_response("ok")]);
        let mut capabilities = mock.capabilities();
        capabilities.vision = crate::provider::VisionSupport::Supported;
        capabilities.tool_result_images = true;
        let session = SessionBuilder::new()
            .with_provider(mock.with_capabilities(capabilities))
            .model(model())
            .build()
            .await
            .unwrap();
        let definition = ToolDefinition::new(
            ToolName::new("chart").unwrap(),
            "Draws a chart",
            ToolSchema::empty(),
        );
        let tool: crate::tool::DynTool = Arc::new(FnTool::new(definition, |_input, _ctx| {
            async {
                Ok(ToolResult::blocks(vec![ToolResultBlock::Image {
                    source: ImageSource::url("https://example.com/a.png?sig=SECRET").unwrap(),
                }]))
            }
            .boxed()
        }));
        session.register_tool(tool).await;

        let result = session
            .execute_tool(
                ToolCallId::new("call_1"),
                &ToolName::new("chart").unwrap(),
                ToolInput::default(),
            )
            .await
            .unwrap();
        assert!(result.is_error());
        assert!(result.summary().ends_with("[image: image at example.com]"));

        let history = session.messages().await;
        assert!(!format!("{history:?}").contains("SECRET"));
        let reply = session.continue_streaming().await.unwrap();
        assert_eq!(reply.collect().await.unwrap().text(), "ok");
    }

    #[tokio::test]
    async fn direct_complete_stream_and_session_agree_on_caller_built_tool_image_history() {
        use crate::provider::ProviderCapabilities;
        use crate::types::{
            ImageMediaType, ImageSource, ToolImagePolicy, ToolResultBlock, VisionSupport,
        };

        let png = ImageSource::from_bytes(ImageMediaType::Png, b"png").unwrap();
        let history = vec![
            Message::user("check the screen"),
            tool_call(&["call_1"]),
            Message::tool_result(
                ToolCallId::new("call_1"),
                vec![
                    ToolResultBlock::Text {
                        text: "captured".to_owned(),
                    },
                    ToolResultBlock::Image { source: png },
                ],
                false,
            ),
        ];

        for vision in [
            VisionSupport::Supported,
            VisionSupport::Unsupported,
            VisionSupport::Undeclared,
        ] {
            for tool_result_images in [true, false] {
                for policy in [
                    ToolImagePolicy::Hoist,
                    ToolImagePolicy::Marker,
                    ToolImagePolicy::Error,
                ] {
                    let capabilities = ProviderCapabilities {
                        streaming: true,
                        tools: true,
                        vision,
                        image_urls: false,
                        tool_result_images,
                        extended_thinking: false,
                        max_context_tokens: Some(4096),
                    };
                    let config = CompletionConfig::default().with_tool_image_policy(policy);

                    let direct_mock = Arc::new(
                        MockProvider::new(vec![mock_text_response("ok")])
                            .with_capabilities(capabilities.clone()),
                    );
                    let direct_req = CompletionRequest {
                        model: model(),
                        system: Some(SystemPrompt::empty()),
                        messages: history.clone(),
                        tools: Vec::new(),
                        config: config.clone(),
                    };
                    let direct_ctx = ProviderContext::new(
                        CorrelationId::generate(),
                        CancellationToken::new(),
                        tokio_util::task::TaskTracker::new(),
                    );
                    let direct_res = direct_mock.complete_stream(direct_req, direct_ctx).await;

                    let session_mock = Arc::new(
                        MockProvider::new(vec![mock_text_response("ok")])
                            .with_capabilities(capabilities),
                    );
                    let session = SessionBuilder::new()
                        .provider(Arc::clone(&session_mock) as Arc<dyn Provider>)
                        .model(model())
                        .completion_config(config)
                        .build()
                        .await
                        .unwrap();
                    for msg in &history {
                        session.add_message(msg.clone()).await;
                    }
                    let session_res = session.continue_streaming().await;

                    assert_eq!(
                        direct_res.is_ok(),
                        session_res.is_ok(),
                        "disagreed for vision={vision:?}, tool_result_images={tool_result_images}, policy={policy:?}"
                    );
                    if let (Ok(direct_handle), Ok(session_handle)) = (direct_res, session_res) {
                        assert_eq!(direct_handle.collect().await.unwrap().text(), "ok");
                        assert_eq!(session_handle.collect().await.unwrap().text(), "ok");
                        assert_eq!(
                            direct_mock.requests()[0].messages,
                            session_mock.requests()[0].messages,
                            "forwarded messages differed"
                        );
                        assert_eq!(
                            direct_mock.requests()[0].config.tool_image_policy,
                            session_mock.requests()[0].config.tool_image_policy,
                            "forwarded policy differed"
                        );
                    }
                }
            }
        }
    }

    #[tokio::test]
    async fn execute_tool_adds_result_to_history() {
        let session = mock_session(vec![]).build().await.unwrap();

        let definition = ToolDefinition::new(
            ToolName::new("echo").unwrap(),
            "Echoes input",
            ToolSchema::empty(),
        );
        let tool: crate::tool::DynTool = Arc::new(FnTool::new(definition, |_input, _ctx| {
            async { Ok(ToolResult::text("echoed!")) }.boxed()
        }));
        session.register_tool(tool).await;

        let result = session
            .execute_tool(
                ToolCallId::new("call_1"),
                &ToolName::new("echo").unwrap(),
                ToolInput::default(),
            )
            .await
            .unwrap();
        assert!(result.is_success());
        assert_eq!(result.summary(), "echoed!");

        let msgs = session.messages().await;
        assert_eq!(msgs.len(), 1);
        assert_eq!(msgs[0].role, Role::Tool);
    }

    #[tokio::test]
    async fn execute_tool_not_found() {
        let session = mock_session(vec![]).build().await.unwrap();

        let result = session
            .execute_tool(
                ToolCallId::new("call_1"),
                &ToolName::new("nonexistent").unwrap(),
                ToolInput::default(),
            )
            .await;
        assert!(result.is_err());
        let err = result.unwrap_err();
        assert!(
            matches!(&err, SessionError::Tool(ToolError::NotFound(_))),
            "expected NotFound, got: {err:?}"
        );
    }

    #[tokio::test]
    async fn system_prompt_update() {
        let session = mock_session(vec![])
            .system_prompt(SystemPrompt::new("initial"))
            .build()
            .await
            .unwrap();

        assert_eq!(session.system_prompt().await.as_str(), "initial");

        session
            .set_system_prompt(SystemPrompt::new("updated"))
            .await;
        assert_eq!(session.system_prompt().await.as_str(), "updated");
    }

    #[tokio::test]
    async fn clear_messages() {
        let session = mock_session(vec![mock_text_response("hi")])
            .build()
            .await
            .unwrap();

        session.send("hello").await.unwrap();
        assert_eq!(session.message_count().await, 2);

        session.clear_messages().await;
        assert_eq!(session.message_count().await, 0);
        assert!(session.messages().await.is_empty());
    }

    #[tokio::test]
    async fn cancellation() {
        let session = mock_session(vec![]).build().await.unwrap();

        assert!(!session.is_cancelled());
        session.cancel();
        assert!(session.is_cancelled());
    }
}
