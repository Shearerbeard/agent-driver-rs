//! Integration tests for the agent loop.
//!
//! These tests exercise the full agent loop through the public API using
//! `MockProvider` for deterministic, network-free testing.
//!
//! Requires `--features test-support` to compile because `MockProvider` is
//! behind `#[cfg(any(test, feature = "test-support"))]` in the library, and
//! integration tests are a separate crate where `cfg(test)` does not apply
//! to the library.

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Mutex};

    use async_trait::async_trait;
    use futures::FutureExt as _;
    use tokio_util::sync::CancellationToken;

    use agent_driver::agent::{
        AgentEvent, AgentLoop, AgentLoopConfig, AgentObserver, LoopStopReason, MaxToolDepth,
    };
    use agent_driver::error::AgentLoopError;
    use agent_driver::provider::mock::*;
    use agent_driver::session::SessionBuilder;
    use agent_driver::tool::{DynTool, FnTool, ToolDefinition, ToolResult, ToolSchema};
    use agent_driver::types::{ModelId, ToolName};

    // ---------------------------------------------------------------------------
    // Helpers
    // ---------------------------------------------------------------------------

    fn model() -> ModelId {
        ModelId::new("mock-model").unwrap()
    }

    /// Observer that records all events as short string tags for test assertions.
    struct RecordingObserver {
        events: Arc<Mutex<Vec<String>>>,
    }

    impl RecordingObserver {
        fn new() -> (Self, Arc<Mutex<Vec<String>>>) {
            let events = Arc::new(Mutex::new(Vec::new()));
            (
                Self {
                    events: Arc::clone(&events),
                },
                events,
            )
        }
    }

    #[async_trait]
    impl AgentObserver for RecordingObserver {
        async fn on_event(&self, event: &AgentEvent) {
            let tag = match event {
                AgentEvent::TextDelta { text } => format!("TextDelta:{text}"),
                AgentEvent::ThinkingDelta { .. } => "ThinkingDelta".to_owned(),
                AgentEvent::IterationStart { iteration } => format!("IterationStart:{iteration}"),
                AgentEvent::ToolCallStart { name, .. } => format!("ToolCallStart:{name}"),
                AgentEvent::ToolCallComplete { name, .. } => format!("ToolCallComplete:{name}"),
                AgentEvent::IterationComplete { iteration, .. } => {
                    format!("IterationComplete:{iteration}")
                }
                AgentEvent::LoopComplete { reason, .. } => format!("LoopComplete:{reason}"),
                _ => "Unknown".to_owned(),
            };
            self.events
                .lock()
                .expect("observer events mutex poisoned")
                .push(tag);
        }
    }

    /// Extract text content from a tool result message.
    fn tool_result_text(msg: &agent_driver::types::Message) -> String {
        msg.content
            .iter()
            .filter_map(|b| {
                if let agent_driver::types::ContentBlock::ToolResult { content, .. } = b {
                    match content {
                        agent_driver::types::ToolResultContent::Text(t) => Some(t.as_str()),
                        _ => None,
                    }
                } else {
                    None
                }
            })
            .collect::<Vec<_>>()
            .join("")
    }

    /// Create a simple echo tool that returns "echoed!" for any input.
    fn echo_tool() -> DynTool {
        let definition = ToolDefinition::new(
            ToolName::new("echo").expect("hardcoded valid tool name"),
            "Echoes back",
            ToolSchema::empty(),
        );
        Arc::new(FnTool::new(definition, |_input, _ctx| {
            async { Ok(ToolResult::text("echoed!")) }.boxed()
        }))
    }

    // "png-bytes" in padded standard base64.
    const IMAGE_B64: &str = "cG5nLWJ5dGVz";

    fn image_source() -> agent_driver::ImageSource {
        agent_driver::ImageSource::base64(agent_driver::ImageMediaType::Png, IMAGE_B64)
            .expect("hardcoded valid image")
    }

    fn image_message() -> agent_driver::types::Message {
        agent_driver::types::Message::new(
            agent_driver::types::Role::User,
            vec![
                agent_driver::types::ContentBlock::text("look at this"),
                agent_driver::types::ContentBlock::image(image_source()),
            ],
        )
    }

    /// A tool that returns a line of text followed by an image.
    fn screenshot_tool() -> DynTool {
        let definition = ToolDefinition::new(
            ToolName::new("screenshot").expect("hardcoded valid tool name"),
            "Takes a screenshot",
            ToolSchema::empty(),
        );
        Arc::new(FnTool::new(definition, |_input, _ctx| {
            async {
                Ok(ToolResult::blocks(vec![
                    agent_driver::ToolResultBlock::Text {
                        text: "the page".to_owned(),
                    },
                    agent_driver::ToolResultBlock::Image {
                        source: image_source(),
                    },
                ]))
            }
            .boxed()
        }))
    }

    /// Observer that keeps the result string of every completed tool call.
    struct ToolResultObserver {
        results: Arc<Mutex<Vec<String>>>,
    }

    #[async_trait]
    impl AgentObserver for ToolResultObserver {
        async fn on_event(&self, event: &AgentEvent) {
            if let AgentEvent::ToolCallComplete { result, .. } = event {
                self.results
                    .lock()
                    .expect("observer results mutex poisoned")
                    .push(result.clone());
            }
        }
    }

    // ---------------------------------------------------------------------------
    // Tests
    // ---------------------------------------------------------------------------

    /// A loop started from an image message, with a tool that returns an
    /// image: both images reach the provider and stay in history, and the
    /// observer sees a description instead of the data.
    #[tokio::test]
    async fn run_message_carries_user_and_tool_images() {
        let mock = MockProvider::new(vec![
            mock_tool_call_response("call_1", "screenshot", "{}"),
            mock_text_response("done"),
        ]);
        let mut capabilities = mock.capabilities();
        capabilities.vision = agent_driver::VisionSupport::Supported;
        capabilities.tool_result_images = true;
        let mock = Arc::new(mock.with_capabilities(capabilities));

        let session = SessionBuilder::new()
            .provider(Arc::clone(&mock) as Arc<dyn agent_driver::provider::Provider>)
            .model(model())
            .tool(screenshot_tool())
            .build()
            .await
            .expect("session should build");

        let results = Arc::new(Mutex::new(Vec::new()));
        let outcome = AgentLoop::new(&session)
            .with_observer(ToolResultObserver {
                results: Arc::clone(&results),
            })
            .run_message(image_message())
            .await
            .expect("loop should succeed");
        assert_eq!(outcome.final_response.text(), "done");

        let observed = results.lock().expect("results mutex poisoned").clone();
        assert_eq!(observed, vec!["the page\n[image: image/png, 9 bytes]"]);

        let history = session.messages().await;
        assert_eq!(history[0], image_message());
        let stored: Vec<_> = history
            .iter()
            .flat_map(|m| &m.content)
            .filter_map(|block| {
                if let agent_driver::types::ContentBlock::ToolResult { content, .. } = block {
                    Some(content)
                } else {
                    None
                }
            })
            .collect();
        assert_eq!(stored.len(), 1);
        assert_eq!(
            stored[0].images().collect::<Vec<_>>(),
            vec![&image_source()]
        );

        // The follow-up request carried the whole history, images included.
        let requests = mock.requests();
        assert_eq!(requests.len(), 2);
        assert_eq!(requests[0].messages, vec![image_message()]);
        assert_eq!(requests[1].messages, history[..3]);
    }

    /// A URL image from a tool stays whole in history, while the observer
    /// event and `Debug` output show only its host.
    #[tokio::test]
    async fn tool_image_url_is_redacted_outside_history() {
        let url = "https://user:pw@example.com/a.png?sig=SECRET";
        let source = agent_driver::ImageSource::url(url).expect("valid url");
        let returned = source.clone();
        let definition = ToolDefinition::new(
            ToolName::new("chart").expect("hardcoded valid tool name"),
            "Draws a chart",
            ToolSchema::empty(),
        );
        let tool: DynTool = Arc::new(FnTool::new(definition, move |_input, _ctx| {
            let source = returned.clone();
            async move {
                Ok(ToolResult::blocks(vec![
                    agent_driver::ToolResultBlock::Image { source },
                ]))
            }
            .boxed()
        }));

        let mock = MockProvider::new(vec![
            mock_tool_call_response("call_1", "chart", "{}"),
            mock_text_response("done"),
        ]);
        let mut capabilities = mock.capabilities();
        capabilities.vision = agent_driver::VisionSupport::Supported;
        capabilities.tool_result_images = true;
        capabilities.image_urls = true;
        let session = SessionBuilder::new()
            .with_provider(mock.with_capabilities(capabilities))
            .model(model())
            .tool(tool)
            .build()
            .await
            .expect("session should build");

        let results = Arc::new(Mutex::new(Vec::new()));
        AgentLoop::new(&session)
            .with_observer(ToolResultObserver {
                results: Arc::clone(&results),
            })
            .run("draw it")
            .await
            .expect("loop should succeed");

        let observed = results.lock().expect("results mutex poisoned").clone();
        assert_eq!(observed, vec!["[image: image at example.com]"]);

        let history = session.messages().await;
        let debug = format!("{history:?}");
        assert!(
            !debug.contains("SECRET") && !debug.contains("pw@"),
            "{debug}"
        );
        assert!(
            history
                .iter()
                .flat_map(|m| &m.content)
                .any(|block| matches!(
                    block,
                    agent_driver::types::ContentBlock::ToolResult { content, .. }
                        if content.images().any(|image| image == &source)
                )),
            "history should keep the full image source"
        );
    }

    /// Under the Error policy a tool image never reaches history: the tool
    /// call is recorded as a failure and the session stays usable.
    #[tokio::test]
    async fn tool_image_under_error_policy_does_not_poison_the_session() {
        let session = SessionBuilder::new()
            .with_provider(MockProvider::new(vec![
                mock_tool_call_response("call_1", "screenshot", "{}"),
                mock_text_response("recovered"),
            ]))
            .model(model())
            .completion_config(
                agent_driver::CompletionConfig::default()
                    .with_tool_image_policy(agent_driver::ToolImagePolicy::Error),
            )
            .tool(screenshot_tool())
            .build()
            .await
            .expect("session should build");

        let results = Arc::new(Mutex::new(Vec::new()));
        let outcome = AgentLoop::new(&session)
            .with_observer(ToolResultObserver {
                results: Arc::clone(&results),
            })
            .run("go")
            .await;

        // The model is told the call failed and the loop carries on.
        let outcome = outcome.expect("loop should continue after the tool error");
        assert_eq!(outcome.final_response.text(), "recovered");

        let observed = results.lock().expect("results mutex poisoned").clone();
        assert_eq!(observed.len(), 1);
        assert!(observed[0].contains("cannot take"), "{observed:?}");

        let stored: Vec<_> = session
            .messages()
            .await
            .iter()
            .flat_map(|m| m.content.clone())
            .filter_map(|block| {
                if let agent_driver::types::ContentBlock::ToolResult {
                    content, is_error, ..
                } = block
                {
                    Some((content, is_error))
                } else {
                    None
                }
            })
            .collect();
        assert_eq!(stored.len(), 1);
        assert!(stored[0].1, "the stored result must be flagged as an error");
        assert!(
            matches!(stored[0].0, agent_driver::types::ToolResultContent::Text(_)),
            "no image may be stored under the Error policy: {:?}",
            stored[0].0
        );
    }

    /// A model without vision rejects the image message before it is stored.
    #[tokio::test]
    async fn run_message_rejects_an_image_the_model_cannot_take() {
        let session = SessionBuilder::new()
            .with_provider(MockProvider::new(vec![mock_text_response("unused")]))
            .model(model())
            .build()
            .await
            .expect("session should build");

        let error = AgentLoop::new(&session)
            .run_message(image_message())
            .await
            .expect_err("image should be rejected");
        assert!(
            matches!(
                error.as_provider_error(),
                Some(agent_driver::error::ProviderError::UnsupportedContent { .. })
            ),
            "{error:?}"
        );
        assert!(session.messages().await.is_empty());
    }

    /// The loop can only start from a user message.
    #[tokio::test]
    async fn run_message_rejects_a_non_user_message() {
        let session = SessionBuilder::new()
            .with_provider(MockProvider::new(vec![]))
            .model(model())
            .build()
            .await
            .expect("session should build");

        let error = AgentLoop::new(&session)
            .run_message(agent_driver::types::Message::assistant("not a user"))
            .await
            .expect_err("assistant message should be rejected");
        assert!(
            matches!(
                error,
                AgentLoopError::Session(agent_driver::error::SessionError::NotUserMessage { .. })
            ),
            "{error:?}"
        );
        assert!(session.messages().await.is_empty());
    }

    /// Three consecutive tool call rounds followed by a text response.
    /// Verifies the loop counts iterations correctly and the final text is returned.
    #[tokio::test]
    async fn multi_round_tool_chain_depth_3() {
        let provider = MockProvider::new(vec![
            mock_tool_call_response("call_1", "echo", "{}"),
            mock_tool_call_response("call_2", "echo", "{}"),
            mock_tool_call_response("call_3", "echo", "{}"),
            mock_text_response("All done after 3 rounds"),
        ]);

        let session = SessionBuilder::new()
            .with_provider(provider)
            .model(model())
            .tool(echo_tool())
            .build()
            .await
            .unwrap();

        let config = AgentLoopConfig {
            max_tool_depth: MaxToolDepth::new(5).unwrap(),
            continue_on_tool_error: true,
            ..Default::default()
        };

        let outcome = AgentLoop::new(&session)
            .with_config(config)
            .run("go")
            .await
            .unwrap();

        assert_eq!(outcome.iterations, 3);
        assert_eq!(outcome.final_response.text(), "All done after 3 rounds");
        assert!(matches!(outcome.stop_reason, LoopStopReason::EndTurn));

        // History: user + (assistant_tool_use + tool_result)*3 + assistant_text = 1 + 6 + 1 = 8
        let msgs = session.messages().await;
        assert_eq!(
            msgs.len(),
            8,
            "expected 8 messages in history, got {}",
            msgs.len()
        );
    }

    /// A single response with two parallel tool calls (both "echo").
    /// Verifies both tool calls are executed and the loop completes in one iteration.
    #[tokio::test]
    async fn parallel_tool_calls_single_response() {
        let provider = MockProvider::new(vec![
            mock_multi_tool_response(&[("call_a", "echo", "{}"), ("call_b", "echo", "{}")]),
            mock_text_response("Done!"),
        ]);

        let session = SessionBuilder::new()
            .with_provider(provider)
            .model(model())
            .tool(echo_tool())
            .build()
            .await
            .unwrap();

        let outcome = AgentLoop::new(&session).run("parallel").await.unwrap();

        assert_eq!(outcome.iterations, 1);
        assert_eq!(outcome.final_response.text(), "Done!");
        assert!(matches!(outcome.stop_reason, LoopStopReason::EndTurn));

        // History: user + assistant(2 tool_use) + 2 tool_results + assistant(text) = 1 + 1 + 2 + 1 = 5
        let msgs = session.messages().await;
        assert_eq!(
            msgs.len(),
            5,
            "expected 5 messages in history, got {}",
            msgs.len()
        );
    }

    /// A tool that returns an error stops the loop when `continue_on_tool_error` is false.
    #[tokio::test]
    async fn tool_error_stops_loop() {
        let fail_def = ToolDefinition::new(
            ToolName::new("fail_tool").expect("hardcoded valid tool name"),
            "Always fails",
            ToolSchema::empty(),
        );
        let fail_tool: DynTool = Arc::new(FnTool::new(fail_def, |_input, _ctx| {
            async { Ok(ToolResult::error("boom")) }.boxed()
        }));

        let provider = MockProvider::new(vec![
            mock_tool_call_response("call_1", "fail_tool", "{}"),
            // This text response should NOT be reached
            mock_text_response("should not see this"),
        ]);

        let session = SessionBuilder::new()
            .with_provider(provider)
            .model(model())
            .tool(fail_tool)
            .build()
            .await
            .unwrap();

        let config = AgentLoopConfig {
            max_tool_depth: MaxToolDepth::new(5).unwrap(),
            continue_on_tool_error: false,
            ..Default::default()
        };

        let outcome = AgentLoop::new(&session)
            .with_config(config)
            .run("fail please")
            .await
            .unwrap();

        assert!(
            matches!(outcome.stop_reason, LoopStopReason::ToolError { .. }),
            "expected ToolError stop reason, got: {:?}",
            outcome.stop_reason
        );
        assert_eq!(outcome.iterations, 1);
    }

    /// A tool that returns an error does NOT stop the loop when `continue_on_tool_error` is true.
    /// The loop continues and the model can recover.
    #[tokio::test]
    async fn tool_error_continues_when_configured() {
        let fail_def = ToolDefinition::new(
            ToolName::new("fail_tool").expect("hardcoded valid tool name"),
            "Always fails",
            ToolSchema::empty(),
        );
        let fail_tool: DynTool = Arc::new(FnTool::new(fail_def, |_input, _ctx| {
            async { Ok(ToolResult::error("boom")) }.boxed()
        }));

        let provider = MockProvider::new(vec![
            mock_tool_call_response("call_1", "fail_tool", "{}"),
            mock_text_response("recovered"),
        ]);

        let session = SessionBuilder::new()
            .with_provider(provider)
            .model(model())
            .tool(fail_tool)
            .build()
            .await
            .unwrap();

        let config = AgentLoopConfig {
            max_tool_depth: MaxToolDepth::new(5).unwrap(),
            continue_on_tool_error: true,
            ..Default::default()
        };

        let outcome = AgentLoop::new(&session)
            .with_config(config)
            .run("fail then recover")
            .await
            .unwrap();

        assert_eq!(outcome.final_response.text(), "recovered");
        assert!(matches!(outcome.stop_reason, LoopStopReason::EndTurn));
        assert_eq!(outcome.iterations, 1);
    }

    /// Pre-cancelling the token causes the first `collect_with_observer` to return
    /// `Err(AgentLoopError::Cancelled)` immediately, before the loop body executes.
    #[tokio::test]
    async fn cancellation_stops_loop() {
        let provider = MockProvider::new(vec![mock_tool_call_response("call_1", "echo", "{}")]);

        let session = SessionBuilder::new()
            .with_provider(provider)
            .model(model())
            .tool(echo_tool())
            .build()
            .await
            .unwrap();

        let token = CancellationToken::new();
        token.cancel(); // Cancel BEFORE running

        let result = AgentLoop::new(&session)
            .with_cancellation(token)
            .run("should be cancelled")
            .await;

        assert!(
            matches!(&result, Err(AgentLoopError::Cancelled)),
            "expected Cancelled error, got: {result:?}"
        );
    }

    /// Verifies the full event sequence emitted by the observer during a single
    /// tool call round followed by a text response.
    #[tokio::test]
    async fn observer_event_sequence_full_round() {
        let provider = MockProvider::new(vec![
            mock_tool_call_response("call_1", "echo", "{}"),
            mock_text_response("final answer"),
        ]);

        let session = SessionBuilder::new()
            .with_provider(provider)
            .model(model())
            .tool(echo_tool())
            .build()
            .await
            .unwrap();

        let (observer, events) = RecordingObserver::new();

        let outcome = AgentLoop::new(&session)
            .with_observer(observer)
            .run("observe me")
            .await
            .unwrap();

        assert_eq!(outcome.final_response.text(), "final answer");

        let recorded = events.lock().expect("observer events mutex poisoned");

        // Verify all expected events are present
        assert!(
            recorded.iter().any(|e| e == "IterationStart:1"),
            "missing IterationStart:1, got: {:?}",
            *recorded
        );
        assert!(
            recorded.iter().any(|e| e == "ToolCallStart:echo"),
            "missing ToolCallStart:echo, got: {:?}",
            *recorded
        );
        assert!(
            recorded.iter().any(|e| e == "ToolCallComplete:echo"),
            "missing ToolCallComplete:echo, got: {:?}",
            *recorded
        );
        assert!(
            recorded.iter().any(|e| e == "IterationComplete:1"),
            "missing IterationComplete:1, got: {:?}",
            *recorded
        );
        assert!(
            recorded
                .iter()
                .any(|e| e.starts_with("LoopComplete:end_turn")),
            "missing LoopComplete:end_turn, got: {:?}",
            *recorded
        );
        assert!(
            recorded
                .iter()
                .any(|e| e.starts_with("TextDelta:final answer")),
            "missing TextDelta for final answer, got: {:?}",
            *recorded
        );
    }

    /// Verifies that ThinkingDelta events from extended thinking are forwarded
    /// to the observer.
    #[tokio::test]
    async fn observer_receives_thinking_deltas() {
        let provider = MockProvider::new(vec![mock_thinking_response(
            "let me think about this",
            "the answer is 42",
        )]);

        let session = SessionBuilder::new()
            .with_provider(provider)
            .model(model())
            .build()
            .await
            .unwrap();

        let (observer, events) = RecordingObserver::new();

        let outcome = AgentLoop::new(&session)
            .with_observer(observer)
            .run("think hard")
            .await
            .unwrap();

        assert_eq!(outcome.final_response.text(), "the answer is 42");

        let recorded = events.lock().expect("observer events mutex poisoned");
        assert!(
            recorded.iter().any(|e| e == "ThinkingDelta"),
            "expected ThinkingDelta event, got: {:?}",
            *recorded
        );
    }

    // ---------------------------------------------------------------------------
    // Parallel tool execution tests
    // ---------------------------------------------------------------------------

    /// Two tools where the second completes before the first (via sleep).
    /// Verifies that history messages appear in response order, not completion order.
    #[tokio::test]
    async fn parallel_tool_preserves_history_order() {
        use std::time::Duration;
        use tokio::time::sleep;

        // "slow_tool" takes 50ms, "fast_tool" returns instantly
        let slow_def = ToolDefinition::new(
            ToolName::new("slow_tool").expect("hardcoded valid tool name"),
            "Slow tool",
            ToolSchema::empty(),
        );
        let slow_tool: DynTool = Arc::new(FnTool::new(slow_def, |_input, _ctx| {
            async {
                sleep(Duration::from_millis(50)).await;
                Ok(ToolResult::text("slow_result"))
            }
            .boxed()
        }));

        let fast_def = ToolDefinition::new(
            ToolName::new("fast_tool").expect("hardcoded valid tool name"),
            "Fast tool",
            ToolSchema::empty(),
        );
        let fast_tool: DynTool = Arc::new(FnTool::new(fast_def, |_input, _ctx| {
            async { Ok(ToolResult::text("fast_result")) }.boxed()
        }));

        // Response has slow_tool first, fast_tool second
        let provider = MockProvider::new(vec![
            mock_multi_tool_response(&[
                ("call_slow", "slow_tool", "{}"),
                ("call_fast", "fast_tool", "{}"),
            ]),
            mock_text_response("Done!"),
        ]);

        let session = SessionBuilder::new()
            .with_provider(provider)
            .model(model())
            .tool(slow_tool)
            .tool(fast_tool)
            .build()
            .await
            .unwrap();

        let outcome = AgentLoop::new(&session)
            .run("parallel order")
            .await
            .unwrap();

        assert_eq!(outcome.iterations, 1);
        assert_eq!(outcome.final_response.text(), "Done!");

        // History: user + assistant(2 tool_use) + tool_result(slow) + tool_result(fast) + assistant(text)
        let msgs = session.messages().await;
        assert_eq!(
            msgs.len(),
            5,
            "expected 5 messages in history, got {}",
            msgs.len()
        );

        // Tool results should be in response order: slow first, fast second
        // msgs[2] = tool_result for slow_tool, msgs[3] = tool_result for fast_tool
        assert_eq!(msgs[2].role, agent_driver::types::Role::Tool);
        assert_eq!(msgs[3].role, agent_driver::types::Role::Tool);

        // Check content of tool results is in response order
        let slow_content = tool_result_text(&msgs[2]);
        let fast_content = tool_result_text(&msgs[3]);
        assert!(
            slow_content.contains("slow_result"),
            "expected slow_result first, got: {slow_content}"
        );
        assert!(
            fast_content.contains("fast_result"),
            "expected fast_result second, got: {fast_content}"
        );
    }

    /// With RecordingObserver, verify all ToolCallStart events precede all ToolCallComplete events
    /// when multiple tools are executed in parallel.
    #[tokio::test]
    async fn parallel_tool_observer_batching() {
        // Two tools in one response
        let provider = MockProvider::new(vec![
            mock_multi_tool_response(&[("call_a", "echo", "{}"), ("call_b", "echo", "{}")]),
            mock_text_response("Done!"),
        ]);

        let session = SessionBuilder::new()
            .with_provider(provider)
            .model(model())
            .tool(echo_tool())
            .build()
            .await
            .unwrap();

        let (observer, events) = RecordingObserver::new();

        AgentLoop::new(&session)
            .with_observer(observer)
            .run("parallel observe")
            .await
            .unwrap();

        let recorded = events.lock().expect("observer events mutex poisoned");

        // Find indices of ToolCallStart and ToolCallComplete events
        let start_indices: Vec<usize> = recorded
            .iter()
            .enumerate()
            .filter(|(_, e)| e.starts_with("ToolCallStart:"))
            .map(|(i, _)| i)
            .collect();
        let complete_indices: Vec<usize> = recorded
            .iter()
            .enumerate()
            .filter(|(_, e)| e.starts_with("ToolCallComplete:"))
            .map(|(i, _)| i)
            .collect();

        assert_eq!(
            start_indices.len(),
            2,
            "expected 2 ToolCallStart events, got: {:?}",
            *recorded
        );
        assert_eq!(
            complete_indices.len(),
            2,
            "expected 2 ToolCallComplete events, got: {:?}",
            *recorded
        );

        // All ToolCallStart events should precede all ToolCallComplete events
        let last_start = *start_indices.last().unwrap();
        let first_complete = *complete_indices.first().unwrap();
        assert!(
            last_start < first_complete,
            "All ToolCallStart events should precede all ToolCallComplete events. \
         Last start at {}, first complete at {}. Events: {:?}",
            last_start,
            first_complete,
            *recorded
        );
    }

    /// One tool succeeds, one returns ToolResult::error. Both results should appear
    /// in history; the first error should be captured.
    #[tokio::test]
    async fn parallel_tool_mixed_success_failure() {
        let ok_def = ToolDefinition::new(
            ToolName::new("ok_tool").expect("hardcoded valid tool name"),
            "Always succeeds",
            ToolSchema::empty(),
        );
        let ok_tool: DynTool = Arc::new(FnTool::new(ok_def, |_input, _ctx| {
            async { Ok(ToolResult::text("success")) }.boxed()
        }));

        let fail_def = ToolDefinition::new(
            ToolName::new("fail_tool").expect("hardcoded valid tool name"),
            "Always fails",
            ToolSchema::empty(),
        );
        let fail_tool: DynTool = Arc::new(FnTool::new(fail_def, |_input, _ctx| {
            async { Ok(ToolResult::error("boom")) }.boxed()
        }));

        // fail_tool is first in response, ok_tool is second
        let provider = MockProvider::new(vec![
            mock_multi_tool_response(&[
                ("call_fail", "fail_tool", "{}"),
                ("call_ok", "ok_tool", "{}"),
            ]),
            mock_text_response("recovered"),
        ]);

        let session = SessionBuilder::new()
            .with_provider(provider)
            .model(model())
            .tool(ok_tool)
            .tool(fail_tool)
            .build()
            .await
            .unwrap();

        let config = AgentLoopConfig {
            max_tool_depth: MaxToolDepth::new(5).unwrap(),
            continue_on_tool_error: true,
            ..Default::default()
        };

        let outcome = AgentLoop::new(&session)
            .with_config(config)
            .run("mixed results")
            .await
            .unwrap();

        assert_eq!(outcome.final_response.text(), "recovered");
        assert_eq!(outcome.iterations, 1);

        // History: user + assistant(2 tool_use) + tool_result(fail) + tool_result(ok) + assistant(text)
        let msgs = session.messages().await;
        assert_eq!(
            msgs.len(),
            5,
            "expected 5 messages in history, got {}",
            msgs.len()
        );

        // Both tool results should be in history
        assert_eq!(msgs[2].role, agent_driver::types::Role::Tool);
        assert_eq!(msgs[3].role, agent_driver::types::Role::Tool);

        // Verify error result comes first (response order), success second
        let fail_content = tool_result_text(&msgs[2]);
        let ok_content = tool_result_text(&msgs[3]);
        assert!(
            fail_content.contains("boom"),
            "expected fail result first, got: {fail_content}"
        );
        assert!(
            ok_content.contains("success"),
            "expected success result second, got: {ok_content}"
        );
    }

    /// When continue_on_tool_error is false and a parallel batch has an error,
    /// the first error (in response order) should be captured as ToolError stop reason.
    #[tokio::test]
    async fn parallel_tool_error_stops_loop() {
        let ok_def = ToolDefinition::new(
            ToolName::new("ok_tool").expect("hardcoded valid tool name"),
            "Always succeeds",
            ToolSchema::empty(),
        );
        let ok_tool: DynTool = Arc::new(FnTool::new(ok_def, |_input, _ctx| {
            async { Ok(ToolResult::text("success")) }.boxed()
        }));

        let fail_def = ToolDefinition::new(
            ToolName::new("fail_tool").expect("hardcoded valid tool name"),
            "Always fails",
            ToolSchema::empty(),
        );
        let fail_tool: DynTool = Arc::new(FnTool::new(fail_def, |_input, _ctx| {
            async { Ok(ToolResult::error("boom")) }.boxed()
        }));

        // fail_tool first in response
        let provider = MockProvider::new(vec![
            mock_multi_tool_response(&[
                ("call_fail", "fail_tool", "{}"),
                ("call_ok", "ok_tool", "{}"),
            ]),
            mock_text_response("should not see this"),
        ]);

        let session = SessionBuilder::new()
            .with_provider(provider)
            .model(model())
            .tool(ok_tool)
            .tool(fail_tool)
            .build()
            .await
            .unwrap();

        let config = AgentLoopConfig {
            max_tool_depth: MaxToolDepth::new(5).unwrap(),
            continue_on_tool_error: false,
            ..Default::default()
        };

        let outcome = AgentLoop::new(&session)
            .with_config(config)
            .run("parallel fail stops")
            .await
            .unwrap();

        assert!(
            matches!(&outcome.stop_reason, LoopStopReason::ToolError { tool_name, .. } if tool_name.as_str() == "fail_tool"),
            "expected ToolError for fail_tool, got: {:?}",
            outcome.stop_reason
        );
        assert_eq!(outcome.iterations, 1);
    }

    /// With `max_tool_depth: 1`, the loop executes one tool round and then stops
    /// even if the model wants to call more tools.
    #[tokio::test]
    async fn max_tool_depth_1() {
        let provider = MockProvider::new(vec![
            mock_tool_call_response("call_1", "echo", "{}"),
            // The loop should stop after depth 1, so this second tool call
            // response will be fetched but the loop will exit at the depth check.
            mock_tool_call_response("call_2", "echo", "{}"),
        ]);

        let session = SessionBuilder::new()
            .with_provider(provider)
            .model(model())
            .tool(echo_tool())
            .build()
            .await
            .unwrap();

        let config = AgentLoopConfig {
            max_tool_depth: MaxToolDepth::new(1).unwrap(),
            continue_on_tool_error: true,
            ..Default::default()
        };

        let outcome = AgentLoop::new(&session)
            .with_config(config)
            .run("only one round")
            .await
            .unwrap();

        assert_eq!(outcome.iterations, 1);
        assert!(
            matches!(outcome.stop_reason, LoopStopReason::MaxToolDepthReached),
            "expected MaxToolDepthReached, got: {:?}",
            outcome.stop_reason
        );
    }

    /// When a provider returns `StopReason::ContentFilter`, the agent loop should
    /// surface `LoopStopReason::ContentFilter` (not EndTurn).
    #[tokio::test]
    async fn content_filter_stop_reason() {
        let provider = MockProvider::new(vec![mock_content_filter_response("partial output")]);

        let session = SessionBuilder::new()
            .with_provider(provider)
            .model(model())
            .build()
            .await
            .unwrap();

        let (observer, events) = RecordingObserver::new();

        let outcome = AgentLoop::new(&session)
            .with_observer(observer)
            .run("trigger filter")
            .await
            .unwrap();

        assert!(
            matches!(outcome.stop_reason, LoopStopReason::ContentFilter),
            "expected ContentFilter stop reason, got: {:?}",
            outcome.stop_reason
        );
        assert_eq!(outcome.final_response.text(), "partial output");
        assert_eq!(outcome.iterations, 0);

        let recorded = events.lock().expect("observer events mutex poisoned");
        assert!(
            recorded
                .iter()
                .any(|e| e.starts_with("LoopComplete:content_filter")),
            "expected LoopComplete:content_filter, got: {:?}",
            *recorded
        );
    }
}
