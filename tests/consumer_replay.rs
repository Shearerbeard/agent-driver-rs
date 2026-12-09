//! Shared public-API consumer contract for reasoning replay.
//!
//! Unit 1 covers the caller boundary, not provider wire codecs: one pass
//! observes deltas and collects the authoritative response, the accepted
//! turn keeps its block order, and serialized history reloads into a fresh
//! second request the way the Epoch consumer rebuilds it.
//!
//! Everything here is offline. Streams are synthesized through the public
//! `StreamHandle` constructor; no provider inference or credentials are
//! involved.

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "fixture setup and assertions panic on unexpected failures"
)]
mod tests {
    use std::collections::VecDeque;
    use std::pin::Pin;
    use std::sync::{Arc, Mutex};

    use agent_driver::StopReason;
    use agent_driver::agent::AgentLoop;
    use agent_driver::error::{ProviderError, StreamError};
    use agent_driver::provider::{
        CompletionRequest, ModelInfo, Provider, ProviderCapabilities, ProviderContext,
        ProviderInfo, ProviderKind,
    };
    use agent_driver::session::SessionBuilder;
    use agent_driver::streaming::{
        CollectedResponse, CompletionMetadata, CompletionStream, ContentBlockType, StreamDelta,
        StreamEvent, StreamHandle,
    };
    use agent_driver::tool::{DynTool, FnTool, ToolDefinition, ToolResult, ToolSchema};
    use agent_driver::types::{
        ContentBlock, CorrelationId, Message, ModelId, Role, ToolCallId, ToolName,
    };
    use futures::{Future, FutureExt as _, StreamExt as _};
    use tokio_util::sync::CancellationToken;
    use tokio_util::task::TaskTracker;

    fn started() -> StreamEvent {
        StreamEvent::Started {
            metadata: CompletionMetadata::default(),
        }
    }

    fn block_start(index: usize, block_type: ContentBlockType) -> StreamEvent {
        StreamEvent::ContentBlockStart { index, block_type }
    }

    fn block_stop(index: usize) -> StreamEvent {
        StreamEvent::ContentBlockStop { index }
    }

    fn delta(delta: StreamDelta) -> StreamEvent {
        StreamEvent::Delta(delta)
    }

    fn completed() -> StreamEvent {
        let mut metadata = CompletionMetadata::default();
        metadata.stop_reason = Some(StopReason::EndTurn);
        StreamEvent::Completed { metadata }
    }

    fn handle_from(events: Vec<StreamEvent>) -> StreamHandle {
        let stream: CompletionStream = Box::pin(futures::stream::iter(events.into_iter().map(Ok)));
        StreamHandle::new(stream, CancellationToken::new(), CorrelationId::generate())
    }

    #[derive(Debug)]
    struct ObservedStream {
        response: CollectedResponse,
        text_deltas: Vec<String>,
        thinking_deltas: Vec<String>,
        signature_deltas: Vec<String>,
        redacted_deltas: Vec<String>,
        opaque_deltas: Vec<Vec<u8>>,
        correlation_id: CorrelationId,
    }

    /// Observe every delta while the same handle collects the authoritative
    /// response. The original stream is wrapped, not replaced; its
    /// cancellation token and correlation id move to the rebuilt handle, so
    /// collection still applies the crate-private authoritative
    /// `BlockComplete` replacement instead of a caller-side fold.
    async fn tee_and_collect(handle: StreamHandle) -> Result<ObservedStream, StreamError> {
        let correlation_id = handle.correlation_id();
        let cancellation = handle.cancellation_token().clone();

        let text_sink = Arc::new(Mutex::new(Vec::new()));
        let thinking_sink = Arc::new(Mutex::new(Vec::new()));
        let signature_sink = Arc::new(Mutex::new(Vec::new()));
        let redacted_sink = Arc::new(Mutex::new(Vec::new()));
        let opaque_sink = Arc::new(Mutex::new(Vec::new()));
        let text_for_stream = Arc::clone(&text_sink);
        let thinking_for_stream = Arc::clone(&thinking_sink);
        let signature_for_stream = Arc::clone(&signature_sink);
        let redacted_for_stream = Arc::clone(&redacted_sink);
        let opaque_for_stream = Arc::clone(&opaque_sink);

        let stream = handle.into_stream().inspect(move |item| match item {
            Ok(StreamEvent::Delta(StreamDelta::TextDelta { text })) => text_for_stream
                .lock()
                .expect("text observation sink poisoned")
                .push(text.clone()),
            Ok(StreamEvent::Delta(StreamDelta::ThinkingDelta { thinking })) => thinking_for_stream
                .lock()
                .expect("thinking observation sink poisoned")
                .push(thinking.clone()),
            Ok(StreamEvent::Delta(StreamDelta::SignatureDelta { signature })) => {
                signature_for_stream
                    .lock()
                    .expect("signature observation sink poisoned")
                    .push(signature.clone());
            }
            Ok(StreamEvent::Delta(StreamDelta::RedactedThinkingDelta { data })) => {
                redacted_for_stream
                    .lock()
                    .expect("redacted observation sink poisoned")
                    .push(data.clone());
            }
            Ok(StreamEvent::Delta(StreamDelta::OpaqueReasoningDelta { data })) => {
                opaque_for_stream
                    .lock()
                    .expect("opaque observation sink poisoned")
                    .push(data.clone());
            }
            _ => {}
        });

        let handle = StreamHandle::new(Box::pin(stream), cancellation, correlation_id);
        let response = handle.collect().await?;

        Ok(ObservedStream {
            response,
            text_deltas: text_sink.lock().expect("text sink poisoned").clone(),
            thinking_deltas: thinking_sink
                .lock()
                .expect("thinking sink poisoned")
                .clone(),
            signature_deltas: signature_sink
                .lock()
                .expect("signature sink poisoned")
                .clone(),
            redacted_deltas: redacted_sink
                .lock()
                .expect("redacted sink poisoned")
                .clone(),
            opaque_deltas: opaque_sink.lock().expect("opaque sink poisoned").clone(),
            correlation_id,
        })
    }

    /// One turn with explicit block boundaries: a split signature, an empty
    /// signed block, an opaque redacted block, then the visible answer.
    fn signed_turn_events() -> Vec<StreamEvent> {
        vec![
            started(),
            block_start(0, ContentBlockType::Thinking),
            delta(StreamDelta::ThinkingDelta {
                thinking: "plan ".to_owned(),
            }),
            delta(StreamDelta::ThinkingDelta {
                thinking: "more".to_owned(),
            }),
            delta(StreamDelta::SignatureDelta {
                signature: "sig_".to_owned(),
            }),
            delta(StreamDelta::SignatureDelta {
                signature: "abc".to_owned(),
            }),
            block_stop(0),
            block_start(1, ContentBlockType::Thinking),
            delta(StreamDelta::SignatureDelta {
                signature: "sig_empty".to_owned(),
            }),
            block_stop(1),
            block_start(2, ContentBlockType::Thinking),
            delta(StreamDelta::RedactedThinkingDelta {
                data: "opaque-redacted".to_owned(),
            }),
            block_stop(2),
            block_start(3, ContentBlockType::Text),
            delta(StreamDelta::TextDelta {
                text: "ANSWER".to_owned(),
            }),
            block_stop(3),
            completed(),
        ]
    }

    #[tokio::test]
    async fn one_pass_collects_signed_redacted_and_visible_blocks_in_order() {
        let observed = tee_and_collect(handle_from(signed_turn_events()))
            .await
            .expect("synthetic stream must collect");

        assert!(
            !observed.correlation_id.as_str().is_empty(),
            "one-pass consumer must preserve the stream correlation id",
        );
        assert_eq!(
            observed.text_deltas,
            ["ANSWER"],
            "caller must observe only the visible delta as text",
        );
        assert_eq!(
            observed.thinking_deltas,
            ["plan ", "more"],
            "caller must observe thinking chunks in arrival order",
        );
        assert_eq!(
            observed.signature_deltas,
            ["sig_", "abc", "sig_empty"],
            "caller must observe signature chunks in arrival order",
        );
        assert_eq!(
            observed.redacted_deltas,
            ["opaque-redacted"],
            "caller must observe the opaque redacted payload",
        );

        assert_eq!(
            observed.response.content,
            vec![
                ContentBlock::SignedThinking {
                    text: "plan more".to_owned(),
                    signature: "sig_abc".to_owned(),
                },
                ContentBlock::SignedThinking {
                    text: String::new(),
                    signature: "sig_empty".to_owned(),
                },
                ContentBlock::RedactedThinking {
                    data: "opaque-redacted".to_owned(),
                },
                ContentBlock::Text {
                    text: "ANSWER".to_owned(),
                },
            ],
            "explicit block boundaries must keep signed, redacted, and answer blocks in order",
        );
        assert_eq!(
            observed.response.text(),
            "ANSWER",
            "visible text must contain only the answer block",
        );
        assert_eq!(
            observed.response.thinking(),
            "plan more",
            "reasoning view must include signed text but not opaque or visible content",
        );
    }

    #[tokio::test]
    async fn opaque_reasoning_chunks_persist_as_one_byte_block() {
        let events = vec![
            started(),
            block_start(0, ContentBlockType::Thinking),
            delta(StreamDelta::OpaqueReasoningDelta {
                data: vec![0xff, 0x00],
            }),
            delta(StreamDelta::OpaqueReasoningDelta {
                data: vec![0x80, 0xfe],
            }),
            block_stop(0),
            block_start(1, ContentBlockType::Text),
            delta(StreamDelta::TextDelta {
                text: "ANSWER".to_owned(),
            }),
            block_stop(1),
            completed(),
        ];
        let observed = tee_and_collect(handle_from(events))
            .await
            .expect("synthetic stream must collect");

        assert_eq!(
            observed.opaque_deltas,
            vec![vec![0xff, 0x00], vec![0x80, 0xfe]],
            "caller must observe each opaque chunk in arrival order",
        );
        let assistant = Message::new(
            Role::Assistant,
            vec![
                ContentBlock::OpaqueReasoning {
                    data: vec![0xff, 0x00, 0x80, 0xfe],
                },
                ContentBlock::Text {
                    text: "ANSWER".to_owned(),
                },
            ],
        );
        assert_eq!(
            observed.response.content, assistant.content,
            "the authoritative fold must join the opaque chunks into one block",
        );

        let saved = serde_json::to_string(&assistant).expect("history must serialize");
        assert!(
            saved.contains(r#""type":"opaque_reasoning""#),
            "opaque blocks must keep their own tag, got: {saved}",
        );
        assert!(
            saved.contains(r#""data":[255,0,128,254]"#),
            "opaque blocks must persist exact bytes, got: {saved}",
        );
        let reloaded: Message =
            serde_json::from_str(&saved).expect("saved history must deserialize");
        assert_eq!(
            reloaded, assistant,
            "opaque history must survive a serde round-trip unchanged",
        );
    }

    #[tokio::test]
    async fn unsigned_history_stays_plain_and_legacy_json_still_loads() {
        let events = vec![
            started(),
            block_start(0, ContentBlockType::Thinking),
            delta(StreamDelta::ThinkingDelta {
                thinking: "unsigned plan".to_owned(),
            }),
            block_stop(0),
            block_start(1, ContentBlockType::Text),
            delta(StreamDelta::TextDelta {
                text: "OLD-ANSWER".to_owned(),
            }),
            block_stop(1),
            completed(),
        ];
        let observed = tee_and_collect(handle_from(events))
            .await
            .expect("synthetic stream must collect");

        assert_eq!(
            observed.response.content,
            vec![
                ContentBlock::Thinking {
                    text: "unsigned plan".to_owned(),
                },
                ContentBlock::Text {
                    text: "OLD-ANSWER".to_owned(),
                },
            ],
            "unsigned thinking must keep the existing plain block",
        );

        let assistant = Message::new(Role::Assistant, observed.response.content);
        let saved = serde_json::to_string(&assistant).expect("history must serialize");
        assert!(
            saved.contains(r#""type":"thinking""#),
            "unsigned history must keep the existing thinking tag, got: {saved}",
        );
        assert!(
            !saved.contains("signature"),
            "unsigned history must not invent a signature field, got: {saved}",
        );
        let reloaded: Message =
            serde_json::from_str(&saved).expect("saved history must deserialize");
        assert_eq!(
            reloaded, assistant,
            "unsigned history must survive a serde round-trip unchanged",
        );

        let legacy: Message = serde_json::from_str(
            r#"{"role":"assistant","content":[{"type":"thinking","text":"old plan"},{"type":"text","text":"old answer"}]}"#,
        )
        .expect("legacy unsigned history must deserialize");
        assert_eq!(
            legacy.content,
            vec![
                ContentBlock::Thinking {
                    text: "old plan".to_owned(),
                },
                ContentBlock::Text {
                    text: "old answer".to_owned(),
                },
            ],
            "pre-change histories must keep loading as plain thinking",
        );
    }

    /// The Epoch consumer shape: keep the accepted turn, serialize it,
    /// reopen it, then build a fresh second request from the reloaded
    /// history.
    #[tokio::test]
    async fn collected_signed_history_reloads_into_a_fresh_second_request() {
        let observed = tee_and_collect(handle_from(signed_turn_events()))
            .await
            .expect("synthetic stream must collect");
        let history = vec![
            Message::user("What is 2+2? Think first."),
            Message::new(Role::Assistant, observed.response.content),
        ];

        let saved = serde_json::to_string(&history).expect("history must serialize");
        assert!(
            saved.contains(r#""type":"signed_thinking""#),
            "signed blocks must survive serialization with their own tag, got: {saved}",
        );
        assert!(
            saved.contains(r#""signature":"sig_abc""#),
            "signed blocks must keep their accumulated signature, got: {saved}",
        );
        assert!(
            saved.contains(r#""signature":"sig_empty""#),
            "empty signed blocks must keep their signature, got: {saved}",
        );
        assert!(
            saved.contains(r#""type":"redacted_thinking""#),
            "redacted blocks must survive serialization with their own tag, got: {saved}",
        );
        let reloaded: Vec<Message> =
            serde_json::from_str(&saved).expect("saved history must deserialize");
        assert_eq!(
            reloaded, history,
            "serde round-trip must preserve ordered reasoning blocks",
        );

        let mut second_messages = reloaded;
        second_messages.push(Message::user("Now what is 2+3?"));
        let second = CompletionRequest::new(
            ModelId::new("shared-fixture-model").unwrap(),
            second_messages,
        );

        assert_eq!(
            second.messages.len(),
            3,
            "fresh second request must include both reloaded turns and the new prompt",
        );
        assert_eq!(
            second.messages[1].content,
            vec![
                ContentBlock::SignedThinking {
                    text: "plan more".to_owned(),
                    signature: "sig_abc".to_owned(),
                },
                ContentBlock::SignedThinking {
                    text: String::new(),
                    signature: "sig_empty".to_owned(),
                },
                ContentBlock::RedactedThinking {
                    data: "opaque-redacted".to_owned(),
                },
                ContentBlock::Text {
                    text: "ANSWER".to_owned(),
                },
            ],
            "second request must retain typed reasoning and its association",
        );
        assert_eq!(
            second.messages[1].text(),
            "ANSWER",
            "second request must keep the visible answer isolated",
        );
    }

    #[tokio::test]
    async fn authoritative_block_complete_replaces_provisional_reasoning() {
        let events = vec![
            started(),
            block_start(0, ContentBlockType::Thinking),
            delta(StreamDelta::ThinkingDelta {
                thinking: "provisional plan".to_owned(),
            }),
            delta(StreamDelta::SignatureDelta {
                signature: "provisional_sig".to_owned(),
            }),
            delta(StreamDelta::TextDelta {
                text: "PROVISIONAL-ANSWER".to_owned(),
            }),
            StreamEvent::BlockComplete {
                index: 0,
                block: ContentBlock::SignedThinking {
                    text: "authoritative plan".to_owned(),
                    signature: "authoritative_sig".to_owned(),
                },
            },
            StreamEvent::BlockComplete {
                index: 1,
                block: ContentBlock::RedactedThinking {
                    data: "authoritative-redacted".to_owned(),
                },
            },
            StreamEvent::BlockComplete {
                index: 2,
                block: ContentBlock::Text {
                    text: "AUTHORITATIVE-ANSWER".to_owned(),
                },
            },
            completed(),
        ];
        let observed = tee_and_collect(handle_from(events))
            .await
            .expect("synthetic stream must collect");

        assert_eq!(
            observed.thinking_deltas,
            ["provisional plan"],
            "caller must observe provisional reasoning live",
        );
        assert_eq!(
            observed.text_deltas,
            ["PROVISIONAL-ANSWER"],
            "caller must observe provisional text live",
        );
        assert_eq!(
            observed.response.content,
            vec![
                ContentBlock::SignedThinking {
                    text: "authoritative plan".to_owned(),
                    signature: "authoritative_sig".to_owned(),
                },
                ContentBlock::RedactedThinking {
                    data: "authoritative-redacted".to_owned(),
                },
                ContentBlock::Text {
                    text: "AUTHORITATIVE-ANSWER".to_owned(),
                },
            ],
            "authoritative BlockComplete blocks must replace provisional content",
        );
        assert_eq!(
            observed.response.text(),
            "AUTHORITATIVE-ANSWER",
            "visible text must come only from the authoritative sequence",
        );
    }

    /// A redacted block with an empty payload is still a present block. The
    /// collector must distinguish absence from present-empty data and keep it
    /// ahead of the answer.
    #[tokio::test]
    async fn empty_redacted_payload_survives_before_the_answer() {
        let events = vec![
            started(),
            block_start(0, ContentBlockType::Thinking),
            delta(StreamDelta::RedactedThinkingDelta {
                data: String::new(),
            }),
            block_stop(0),
            block_start(1, ContentBlockType::Text),
            delta(StreamDelta::TextDelta {
                text: "ANSWER".to_owned(),
            }),
            block_stop(1),
            completed(),
        ];
        let observed = tee_and_collect(handle_from(events))
            .await
            .expect("synthetic stream must collect");

        assert_eq!(
            observed.redacted_deltas,
            [String::new()],
            "caller must still observe the empty redacted payload as a delta",
        );
        assert_eq!(
            observed.response.content,
            vec![
                ContentBlock::RedactedThinking {
                    data: String::new(),
                },
                ContentBlock::Text {
                    text: "ANSWER".to_owned(),
                },
            ],
            "an empty redacted payload must survive as its own block before the answer",
        );
        assert_eq!(
            observed.response.text(),
            "ANSWER",
            "the empty redacted block must not leak into visible text",
        );
    }

    #[tokio::test]
    async fn text_only_control_collects_one_visible_block() {
        let events = vec![
            started(),
            block_start(0, ContentBlockType::Text),
            delta(StreamDelta::TextDelta {
                text: "TEXT-ONLY-MARKER".to_owned(),
            }),
            block_stop(0),
            completed(),
        ];
        let observed = tee_and_collect(handle_from(events))
            .await
            .expect("synthetic stream must collect");

        assert_eq!(
            observed.text_deltas,
            ["TEXT-ONLY-MARKER"],
            "caller must observe the text-only delta",
        );
        assert!(
            observed.thinking_deltas.is_empty()
                && observed.signature_deltas.is_empty()
                && observed.redacted_deltas.is_empty(),
            "text-only control must not observe reasoning deltas",
        );
        assert_eq!(
            observed.response.content,
            vec![ContentBlock::Text {
                text: "TEXT-ONLY-MARKER".to_owned(),
            }],
            "text-only control must collect exactly one visible block",
        );
        assert_eq!(
            observed.response.text(),
            "TEXT-ONLY-MARKER",
            "text-only control must preserve visible text isolation",
        );
        assert_eq!(
            observed.response.thinking(),
            "",
            "text-only control must expose no reasoning text",
        );
    }

    #[tokio::test]
    async fn one_pass_tee_preserves_cancellation_token() {
        let handle = handle_from(vec![completed()]);
        let cancellation = handle.cancellation_token().clone();
        cancellation.cancel();

        let error = tee_and_collect(handle)
            .await
            .expect_err("cancelled stream must not collect");

        assert!(
            matches!(error, StreamError::Cancelled),
            "collection must observe the preserved cancellation token, got: {error:?}",
        );
    }

    fn text_turn_events(text: &str) -> Vec<StreamEvent> {
        vec![
            started(),
            block_start(0, ContentBlockType::Text),
            delta(StreamDelta::TextDelta {
                text: text.to_owned(),
            }),
            block_stop(0),
            completed(),
        ]
    }

    fn reasoning_tool_events() -> Vec<StreamEvent> {
        let call_id = ToolCallId::new("call_1");
        let mut metadata = CompletionMetadata::default();
        metadata.stop_reason = Some(StopReason::ToolUse);
        vec![
            started(),
            block_start(0, ContentBlockType::Thinking),
            delta(StreamDelta::ThinkingDelta {
                thinking: "tool plan".to_owned(),
            }),
            delta(StreamDelta::SignatureDelta {
                signature: "tool_sig".to_owned(),
            }),
            block_stop(0),
            block_start(1, ContentBlockType::ToolUse),
            delta(StreamDelta::ToolUseStart {
                id: call_id.clone(),
                name: ToolName::new("echo").expect("hardcoded valid tool name"),
            }),
            delta(StreamDelta::ToolInputDelta {
                id: call_id,
                partial_json: "{}".to_owned(),
            }),
            block_stop(1),
            StreamEvent::Completed { metadata },
        ]
    }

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

    /// A deterministic provider that records every explicit request.
    #[derive(Clone)]
    struct RecordingProvider {
        responses: Arc<Mutex<VecDeque<Vec<StreamEvent>>>>,
        requests: Arc<Mutex<Vec<CompletionRequest>>>,
        info: ProviderInfo,
    }

    #[allow(
        clippy::field_reassign_with_default,
        reason = "ProviderCapabilities is non-exhaustive outside the crate"
    )]
    fn capabilities() -> ProviderCapabilities {
        let mut capabilities = ProviderCapabilities::default();
        capabilities.streaming = true;
        capabilities.tools = true;
        capabilities.extended_thinking = true;
        capabilities.max_context_tokens = Some(200_000);
        capabilities
    }

    impl RecordingProvider {
        fn new(responses: Vec<Vec<StreamEvent>>) -> Self {
            Self {
                responses: Arc::new(Mutex::new(VecDeque::from(responses))),
                requests: Arc::new(Mutex::new(Vec::new())),
                info: ProviderInfo {
                    kind: ProviderKind::Bedrock,
                    name: "Recording",
                    capabilities: capabilities(),
                },
            }
        }

        fn request_count(&self) -> usize {
            self.requests.lock().expect("requests mutex poisoned").len()
        }

        fn requests(&self) -> Vec<CompletionRequest> {
            self.requests
                .lock()
                .expect("requests mutex poisoned")
                .clone()
        }
    }

    impl Provider for RecordingProvider {
        fn info(&self) -> &ProviderInfo {
            &self.info
        }

        fn complete_stream(
            &self,
            request: CompletionRequest,
            ctx: ProviderContext,
        ) -> Pin<Box<dyn Future<Output = Result<StreamHandle, ProviderError>> + Send + '_>>
        {
            self.requests
                .lock()
                .expect("requests mutex poisoned")
                .push(request);
            let events = self
                .responses
                .lock()
                .expect("responses mutex poisoned")
                .pop_front()
                .expect("RecordingProvider: no queued response");
            Box::pin(async move {
                let stream: CompletionStream =
                    Box::pin(futures::stream::iter(events.into_iter().map(Ok)));
                Ok(StreamHandle::new(
                    stream,
                    ctx.cancellation,
                    ctx.correlation_id,
                ))
            })
        }

        fn list_models(
            &self,
            _ctx: ProviderContext,
        ) -> Pin<Box<dyn Future<Output = Result<Vec<ModelInfo>, ProviderError>> + Send + '_>>
        {
            Box::pin(async { Ok(Vec::new()) })
        }
    }

    fn provider_context() -> ProviderContext {
        ProviderContext::new(
            CorrelationId::generate(),
            CancellationToken::new(),
            TaskTracker::new(),
        )
    }

    #[tokio::test]
    async fn granular_call_does_not_submit_a_second_request() {
        let provider = RecordingProvider::new(vec![signed_turn_events(), signed_turn_events()]);
        let request = CompletionRequest::new(
            ModelId::new("shared-fixture-model").unwrap(),
            vec![Message::user("What is 2+2? Think first.")],
        );
        let handle = provider
            .complete_stream(request, provider_context())
            .await
            .expect("first explicit call must start");
        let observed = tee_and_collect(handle)
            .await
            .expect("synthetic stream must collect");

        assert_eq!(
            provider.request_count(),
            1,
            "one explicit call must produce one request",
        );
        assert_eq!(
            observed.thinking_deltas,
            ["plan ", "more"],
            "caller must observe reasoning deltas before folding them",
        );

        let history = vec![
            Message::user("What is 2+2? Think first."),
            Message::new(Role::Assistant, observed.response.content),
        ];
        let saved = serde_json::to_string(&history).expect("history must serialize");
        let mut reloaded: Vec<Message> =
            serde_json::from_str(&saved).expect("saved history must deserialize");
        assert_eq!(
            reloaded, history,
            "ordered reasoning must survive the reload",
        );
        assert_eq!(
            provider.request_count(),
            1,
            "collection and reload must not submit another request",
        );

        reloaded.push(Message::user("Now what is 2+3?"));
        let second = CompletionRequest::new(
            ModelId::new("shared-fixture-model").unwrap(),
            reloaded.clone(),
        );
        provider
            .complete_stream(second, provider_context())
            .await
            .expect("explicit second call must start");

        assert_eq!(
            provider.request_count(),
            2,
            "only the caller's explicit second call may add a request",
        );
        let requests = provider.requests();
        assert_eq!(
            requests[1].messages, reloaded,
            "the second request must carry the reloaded ordered history",
        );
    }

    #[tokio::test]
    async fn agent_loop_tool_continuation_preserves_reasoning_order() {
        let provider =
            RecordingProvider::new(vec![reasoning_tool_events(), text_turn_events("done")]);
        let session = SessionBuilder::new()
            .with_provider(provider.clone())
            .model(ModelId::new("mock-model").unwrap())
            .tool(echo_tool())
            .build()
            .await
            .expect("session must build");

        let outcome = AgentLoop::new(&session)
            .run("go")
            .await
            .expect("agent loop must complete");

        assert_eq!(outcome.final_response.text(), "done");
        assert_eq!(
            provider.request_count(),
            2,
            "the agent loop must continue once after the tool call",
        );
        let requests = provider.requests();
        let continuation = &requests[1].messages;
        assert_eq!(continuation.len(), 3, "user, assistant, and tool result");
        assert_eq!(continuation[0].role, Role::User);
        assert!(
            matches!(
                continuation[1].content.as_slice(),
                [
                    ContentBlock::SignedThinking { text, signature },
                    ContentBlock::ToolUse { .. }
                ] if text.as_str() == "tool plan" && signature.as_str() == "tool_sig"
            ),
            "continuation must keep signed reasoning ahead of the tool call, got: {:?}",
            continuation[1].content,
        );
        assert_eq!(continuation[2].role, Role::Tool);
        assert!(
            matches!(
                continuation[2].content.as_slice(),
                [ContentBlock::ToolResult { tool_use_id, .. }] if tool_use_id.as_str() == "call_1"
            ),
            "continuation must carry the tool result, got: {:?}",
            continuation[2].content,
        );
    }
}
