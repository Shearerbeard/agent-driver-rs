//! Offline wire-contract tests for the OpenAI-compatible Chat Completions
//! path.
//!
//! The tests drive the production `OpenAiProvider` against a loopback TCP
//! fixture, observe the public stream one event at a time, collect the
//! authoritative response, serialize caller history, and inspect the JSON the
//! adapter sends on the next turn. No hosted inference or credentials are
//! involved.
//!
//! Endpoint field support and outbound-history statements are taken from
//! vendor documentation on 2026-12-08:
//!
//! - OpenRouter Chat Completions supports a plaintext `reasoning` field and a
//!   structured `reasoning_details` field. This unit covers the plaintext
//!   field only; structured details remain separate. OpenRouter documents
//!   `message.reasoning` or `message.reasoning_details` for preserving
//!   reasoning across turns. `OpenAiChatReasoningReplay::Reasoning` opts in to
//!   sending plaintext `message.reasoning`; the default sends ordinary Chat
//!   `content`/`tool_calls` only. The fixture uses the plaintext alias shape
//!   the adapter supports; it does not claim the structured streaming shape.
//!   <https://openrouter.ai/docs/guides/best-practices/reasoning-tokens>
//! - Baseten documents reasoning in `message.reasoning_content`. Its published
//!   streaming delta schema lists only `content` and `tool_calls`, so the
//!   fixture exercises the adapter's tolerant `reasoning_content` delta parse;
//!   it does not claim a Baseten streaming-field contract. Beam's history
//!   contract requires `reasoning_content` on prior assistant messages and
//!   returns HTTP 400 when it is missing.
//!   `OpenAiChatReasoningReplay::ReasoningContent` opts in to sending
//!   plaintext assistant-history `reasoning_content`; the default does not.
//!   <https://docs.baseten.co/inference/model-apis/reasoning>
//! - Fireworks returns `reasoning_content` in the message and in streaming
//!   deltas. Its interleaved-thinking contract documents passing
//!   `reasoning_content` back on prior assistant messages.
//!   `OpenAiChatReasoningReplay::ReasoningContent` opts in to that plaintext
//!   history field; the default does not.
//!   <https://docs.fireworks.ai/guides/reasoning>
//! - `llama-server` returns `reasoning_content` with
//!   `--reasoning-format deepseek` and supports reasoning input in history.
//!   `OpenAiChatReasoningReplay::ReasoningContent` opts in to the plaintext
//!   history field; the default does not.
//!   <https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md>
//!
//! The fixtures below are inbound endpoint-shaped chunks for the field each
//! endpoint documents. The outbound assertions inspect the JSON this adapter
//! actually sends for the default and the opt-in plaintext replay setting;
//! they are not claims about structured or opaque replay.

#![cfg(feature = "openai")]

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "offline fixture setup and assertions panic on unexpected failures"
)]
mod tests {
    use std::sync::{Arc, Mutex};
    use std::time::Duration;

    use agent_driver::config::{
        ApiKey, CustomModelCapabilities, OpenAiApi, OpenAiChatReasoningOutput,
        OpenAiChatReasoningReplay, OpenAiConfig, OpenAiModel,
    };
    use agent_driver::error::{ProviderError, StreamError};
    use agent_driver::provider::{
        CompletionRequest, OpenAiProvider, Provider as _, ProviderContext, ProviderExt as _,
    };
    use agent_driver::streaming::{CollectedResponse, StreamDelta, StreamEvent, StreamHandle};
    use agent_driver::tool::ToolDefinition;
    use agent_driver::types::{
        ContentBlock, CorrelationId, MaxTokens, Message, ModelId, Role, ToolCallId, ToolName,
    };
    use futures::StreamExt as _;
    use serde_json::{Value as JsonValue, json};
    use tokio::io::{AsyncBufReadExt as _, AsyncReadExt as _, AsyncWriteExt as _, BufReader};
    use tokio::net::TcpListener;
    use tokio_util::sync::CancellationToken;
    use tokio_util::task::TaskTracker;

    const FIXTURE_MODEL: &str = "offline-chat-fixture";

    // Endpoint-shaped inbound SSE. The model names inside the chunks are the
    // vendor-style names; the provider pin is `FIXTURE_MODEL` and is
    // independent of provider-reported model metadata.
    const OPENROUTER_SSE: &str = include_str!("fixtures/compatible_chat/openrouter.sse");
    const BASETEN_SSE: &str = include_str!("fixtures/compatible_chat/baseten.sse");
    const FIREWORKS_SSE: &str = include_str!("fixtures/compatible_chat/fireworks.sse");
    const LLAMACPP_SSE: &str = include_str!("fixtures/compatible_chat/llamacpp.sse");

    fn provider_config(
        endpoint: &str,
        output: OpenAiChatReasoningOutput,
        replay: OpenAiChatReasoningReplay,
    ) -> OpenAiConfig {
        OpenAiConfig {
            api_key: ApiKey::new("offline-fixture-key").unwrap(),
            api: OpenAiApi::ChatCompletions,
            base_url: Some(endpoint.to_owned()),
            model: OpenAiModel::Custom(FIXTURE_MODEL.to_owned()),
            max_tokens: MaxTokens::new(64).unwrap(),
            temperature: None,
            reasoning: None,
            structured_output: false,
            chat_reasoning_output: output,
            chat_reasoning_replay: replay,
            custom_capabilities: Some(CustomModelCapabilities::new(false, true, true)),
        }
    }

    fn provider(endpoint: &str, output: OpenAiChatReasoningOutput) -> OpenAiProvider {
        provider_with_replay(endpoint, output, OpenAiChatReasoningReplay::None)
    }

    fn provider_with_replay(
        endpoint: &str,
        output: OpenAiChatReasoningOutput,
        replay: OpenAiChatReasoningReplay,
    ) -> OpenAiProvider {
        OpenAiProvider::new(provider_config(endpoint, output, replay))
            .unwrap()
            .without_retries()
            .unwrap()
    }

    fn request(messages: Vec<Message>) -> CompletionRequest {
        CompletionRequest::new(ModelId::new(FIXTURE_MODEL).unwrap(), messages)
    }

    fn context() -> ProviderContext {
        ProviderContext::new(
            CorrelationId::generate(),
            CancellationToken::new(),
            TaskTracker::new(),
        )
    }

    /// One streamed Chat chunk. `delta` is the raw `delta` object.
    fn chunk(delta: JsonValue, finish_reason: Option<&str>) -> String {
        let value = json!({
            "id": "chatcmpl-fixture",
            "object": "chat.completion.chunk",
            "created": 0,
            "model": FIXTURE_MODEL,
            "choices": [{
                "index": 0,
                "delta": delta,
                "finish_reason": finish_reason,
            }],
        });
        format!("data: {value}\n\n")
    }

    fn sse_response(chunks: Vec<String>) -> String {
        let mut response = String::new();
        for frame in chunks {
            response.push_str(&frame);
        }
        response.push_str("data: [DONE]\n\n");
        response
    }

    /// A loopback Chat endpoint that captures each request body and serves the
    /// next queued SSE response.
    struct Loopback {
        base_url: String,
        requests: Arc<Mutex<Vec<JsonValue>>>,
    }

    async fn loopback(responses: Vec<String>) -> Loopback {
        let listener = TcpListener::bind("127.0.0.1:0")
            .await
            .expect("fixture listener must bind");
        let address = listener
            .local_addr()
            .expect("fixture listener must have an address");
        let requests = Arc::new(Mutex::new(Vec::new()));
        let captured = Arc::clone(&requests);

        tokio::spawn(async move {
            for response in responses {
                let (socket, _) = listener
                    .accept()
                    .await
                    .expect("fixture must accept one connection");
                let (read_half, mut write_half) = socket.into_split();
                let mut reader = BufReader::new(read_half);

                let mut content_length = None;
                loop {
                    let mut line = String::new();
                    let read = reader
                        .read_line(&mut line)
                        .await
                        .expect("fixture must read request headers");
                    if read == 0 {
                        return;
                    }
                    if line == "\r\n" {
                        break;
                    }
                    if let Some((name, value)) = line.split_once(':') {
                        if name.eq_ignore_ascii_case("content-length") {
                            content_length = Some(
                                value
                                    .trim()
                                    .parse::<usize>()
                                    .expect("fixture request must carry a numeric content-length"),
                            );
                        }
                    }
                }

                let length =
                    content_length.expect("fixture request must carry a content-length header");
                let mut body = vec![0_u8; length];
                reader
                    .read_exact(&mut body)
                    .await
                    .expect("fixture must read the request body");
                let body: JsonValue =
                    serde_json::from_slice(&body).expect("fixture request body must be JSON");
                captured
                    .lock()
                    .expect("request capture mutex poisoned")
                    .push(body);

                let head = format!(
                    "HTTP/1.1 200 OK\r\n\
                     Content-Type: text/event-stream\r\n\
                     Content-Length: {}\r\n\
                     Connection: close\r\n\r\n",
                    response.len()
                );
                write_half
                    .write_all(head.as_bytes())
                    .await
                    .expect("fixture must write response headers");
                write_half
                    .write_all(response.as_bytes())
                    .await
                    .expect("fixture must write the SSE response");
                write_half.flush().await.expect("fixture must flush");
            }
        });

        Loopback {
            base_url: format!("http://{address}/v1"),
            requests,
        }
    }

    fn request_count(server: &Loopback) -> usize {
        server
            .requests
            .lock()
            .expect("request capture mutex poisoned")
            .len()
    }

    fn captured_requests(server: &Loopback) -> Vec<JsonValue> {
        server
            .requests
            .lock()
            .expect("request capture mutex poisoned")
            .clone()
    }

    #[derive(Debug)]
    struct ObservedStream {
        response: CollectedResponse,
        events: Vec<String>,
        correlation_id: CorrelationId,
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

    /// Observe every event while the same handle collects the authoritative
    /// response. `inspect` runs as `collect` polls one event at a time, so this
    /// is the Epoch consumer shape: live observation and one collected turn in
    /// the same pass.
    async fn tee_and_collect(handle: StreamHandle) -> Result<ObservedStream, StreamError> {
        let correlation_id = handle.correlation_id();
        let cancellation = handle.cancellation_token().clone();
        let sink = Arc::new(Mutex::new(Vec::new()));
        let sink_for_stream = Arc::clone(&sink);

        let stream = handle.into_stream().inspect(move |item| {
            if let Ok(event) = item {
                sink_for_stream
                    .lock()
                    .expect("event observation sink poisoned")
                    .push(event_label(event));
            }
        });

        let handle = StreamHandle::new(Box::pin(stream), cancellation, correlation_id);
        let response = handle.collect().await?;
        let events = sink
            .lock()
            .expect("event observation sink poisoned")
            .clone();

        Ok(ObservedStream {
            response,
            events,
            correlation_id,
        })
    }

    async fn one_pass(
        provider: &OpenAiProvider,
        request: CompletionRequest,
    ) -> Result<ObservedStream, ProviderError> {
        let handle = provider.complete_stream(request, context()).await?;
        tee_and_collect(handle).await.map_err(ProviderError::from)
    }

    async fn complete(provider: &OpenAiProvider, request: CompletionRequest) -> CollectedResponse {
        provider
            .complete(request, context())
            .await
            .expect("fixture request must complete")
    }

    /// Append the accepted turn to caller-owned history. A failed call leaves
    /// history untouched.
    async fn converse(
        history: &mut Vec<Message>,
        provider: &OpenAiProvider,
        user: &str,
    ) -> Result<ObservedStream, ProviderError> {
        let mut messages = history.clone();
        messages.push(Message::user(user));
        let turn = one_pass(provider, request(messages)).await?;
        history.push(Message::user(user));
        history.push(Message::new(Role::Assistant, turn.response.content.clone()));
        Ok(turn)
    }

    fn save_and_reload(history: &[Message]) -> Vec<Message> {
        let saved = serde_json::to_string(history).expect("history must serialize");
        let reloaded: Vec<Message> =
            serde_json::from_str(&saved).expect("saved history must deserialize");
        assert_eq!(
            reloaded, history,
            "serde round-trip must preserve ordered assistant blocks",
        );
        reloaded
    }

    fn text_turn(text: &str) -> String {
        sse_response(vec![
            chunk(json!({ "role": "assistant", "content": text }), None),
            chunk(json!({}), Some("stop")),
        ])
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
    async fn text_only_control_keeps_visible_answer_isolated() {
        let server = loopback(vec![text_turn("TEXT-ONLY-MARKER")]).await;
        let provider = provider(&server.base_url, OpenAiChatReasoningOutput::None);
        let mut history = Vec::new();
        let turn = converse(&mut history, &provider, "say the marker")
            .await
            .expect("fixture request must succeed");

        assert!(
            !turn.correlation_id.as_str().is_empty(),
            "one-pass consumer must preserve the stream correlation id",
        );
        assert_eq!(
            turn.response.content,
            vec![ContentBlock::Text {
                text: "TEXT-ONLY-MARKER".to_owned(),
            }],
            "text-only control must collect exactly one text block",
        );
        assert_eq!(
            turn.response.text(),
            "TEXT-ONLY-MARKER",
            "visible text must contain only the marker",
        );
        assert_eq!(
            turn.response.thinking(),
            "",
            "text-only control must expose no reasoning",
        );
        assert_eq!(
            history.len(),
            2,
            "accepted call must commit one user and one assistant turn",
        );

        let reloaded = save_and_reload(&history);
        let mut second_messages = reloaded;
        second_messages.push(Message::user("and now?"));
        let second = request(second_messages);
        assert_eq!(
            second.messages.len(),
            3,
            "fresh second request must include reloaded turns plus the new prompt",
        );
        assert_eq!(
            second.messages[1].text(),
            "TEXT-ONLY-MARKER",
            "second request must retain the visible answer",
        );
    }

    #[tokio::test]
    async fn reasoning_then_text_observed_and_replayed_in_order() {
        let server = loopback(vec![sse_response(vec![
            chunk(
                json!({
                    "role": "assistant",
                    "reasoning_content": "EPOCH-PLAN",
                }),
                None,
            ),
            chunk(json!({ "content": "EPOCH-" }), None),
            chunk(json!({ "content": "ANSWER" }), None),
            chunk(json!({}), Some("stop")),
        ])])
        .await;
        let provider = provider(&server.base_url, OpenAiChatReasoningOutput::None);
        let mut history = Vec::new();
        let turn = converse(&mut history, &provider, "think first")
            .await
            .expect("fixture request must succeed");

        let thinking_pos = turn
            .events
            .iter()
            .position(|event| event == "thinking:EPOCH-PLAN")
            .expect("caller must observe the reasoning delta");
        let text_pos = turn
            .events
            .iter()
            .position(|event| event == "text:EPOCH-")
            .expect("caller must observe the first visible delta");
        assert!(
            thinking_pos < text_pos,
            "caller must observe reasoning before the answer, got: {:?}",
            turn.events,
        );
        assert_eq!(
            turn.response.content,
            vec![
                ContentBlock::Thinking {
                    text: "EPOCH-PLAN".to_owned(),
                },
                ContentBlock::Text {
                    text: "EPOCH-ANSWER".to_owned(),
                },
            ],
            "collected history must keep reasoning ahead of the visible answer",
        );
        assert_eq!(
            turn.response.text(),
            "EPOCH-ANSWER",
            "visible text must contain only the answer",
        );

        let reloaded = save_and_reload(&history);
        let assistant = &reloaded[1];
        assert_eq!(
            assistant.content[0],
            ContentBlock::Thinking {
                text: "EPOCH-PLAN".to_owned(),
            },
            "reloaded history must keep the reasoning block first",
        );
        assert_eq!(
            assistant.content[1],
            ContentBlock::Text {
                text: "EPOCH-ANSWER".to_owned(),
            },
            "reloaded history must keep the visible answer after reasoning",
        );
    }

    /// Interleaving is not limited to one reasoning block followed by one text
    /// block. The collected response must follow the order the deltas arrived.
    #[tokio::test]
    async fn interleaved_reasoning_and_text_preserve_arrival_order() {
        let server = loopback(vec![sse_response(vec![
            chunk(json!({ "reasoning_content": "R-ONE" }), None),
            chunk(json!({ "content": "T-ONE" }), None),
            chunk(json!({ "reasoning_content": "R-TWO" }), None),
            chunk(json!({ "content": "T-TWO" }), None),
            chunk(json!({}), Some("stop")),
        ])])
        .await;
        let provider = provider(&server.base_url, OpenAiChatReasoningOutput::None);
        let response = complete(&provider, request(vec![Message::user("interleave")])).await;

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
            "interleaved reasoning and text must keep their arrival order",
        );
        assert_eq!(
            response.text(),
            "T-ONET-TWO",
            "visible text must contain only the text deltas",
        );
        assert_eq!(
            response.thinking(),
            "R-ONER-TWO",
            "thinking must contain only the reasoning deltas",
        );
    }

    #[tokio::test]
    async fn text_then_reasoning_also_preserves_arrival_order() {
        let server = loopback(vec![sse_response(vec![
            chunk(json!({ "content": "T-FIRST" }), None),
            chunk(json!({ "reasoning_content": "R-SECOND" }), None),
            chunk(json!({}), Some("stop")),
        ])])
        .await;
        let provider = provider(&server.base_url, OpenAiChatReasoningOutput::None);
        let response = complete(&provider, request(vec![Message::user("text first")])).await;

        assert_eq!(
            response.content,
            vec![
                ContentBlock::Text {
                    text: "T-FIRST".to_owned(),
                },
                ContentBlock::Thinking {
                    text: "R-SECOND".to_owned(),
                },
            ],
            "a later reasoning block must not jump ahead of earlier text",
        );
    }

    #[tokio::test]
    async fn endpoint_reasoning_fields_reach_the_public_collector() {
        let cases = [
            (
                "OpenRouter",
                OPENROUTER_SSE,
                "OPENROUTER-PLAN",
                "OPENROUTER-ANSWER",
            ),
            ("Baseten", BASETEN_SSE, "BASETEN-PLAN", "BASETEN-ANSWER"),
            (
                "Fireworks",
                FIREWORKS_SSE,
                "FIREWORKS-PLAN",
                "FIREWORKS-ANSWER",
            ),
            (
                "llama.cpp",
                LLAMACPP_SSE,
                "LLAMACPP-PLAN",
                "LLAMACPP-ANSWER",
            ),
        ];

        for (name, fixture, plan, answer) in cases {
            let server = loopback(vec![fixture.to_owned(), text_turn("SECOND")]).await;
            let provider = provider(&server.base_url, OpenAiChatReasoningOutput::None);
            let response = complete(&provider, request(vec![Message::user("endpoint")])).await;

            assert_eq!(
                response.content,
                vec![
                    ContentBlock::Thinking {
                        text: plan.to_owned(),
                    },
                    ContentBlock::Text {
                        text: answer.to_owned(),
                    },
                ],
                "{name} inbound reasoning field must collect ahead of the answer",
            );
            assert_eq!(
                response.text(),
                answer,
                "{name} visible text must contain only the answer",
            );

            let history = vec![
                Message::user("endpoint"),
                Message::new(Role::Assistant, response.content),
            ];
            let mut second_messages = save_and_reload(&history);
            second_messages.push(Message::user("next"));
            complete(&provider, request(second_messages)).await;

            let requests = captured_requests(&server);
            assert_eq!(
                requests.len(),
                2,
                "{name} fixture must capture the replay request",
            );
            let assistant = &requests[1]["messages"][1];
            assert_eq!(
                assistant["content"],
                format!("{plan}\n{answer}"),
                "{name} outbound history must flatten reasoning ahead of the visible answer",
            );
            assert!(
                assistant.get("reasoning").is_none()
                    && assistant.get("reasoning_content").is_none()
                    && assistant.get("reasoning_details").is_none(),
                "{name} outbound history must not invent a provider-specific reasoning field, got: {assistant}",
            );
        }
    }

    #[tokio::test]
    async fn reasoning_field_selection_and_fallback_use_the_wire_fields() {
        let cases = [
            (
                OpenAiChatReasoningOutput::None,
                json!({ "reasoning_content": "CONTENT-FIELD", "reasoning": "ALT-FIELD" }),
                "CONTENT-FIELD",
            ),
            (
                OpenAiChatReasoningOutput::ReasoningContent,
                json!({ "reasoning_content": "CONTENT-FIELD", "reasoning": "ALT-FIELD" }),
                "CONTENT-FIELD",
            ),
            (
                OpenAiChatReasoningOutput::Reasoning,
                json!({ "reasoning_content": "CONTENT-FIELD", "reasoning": "ALT-FIELD" }),
                "ALT-FIELD",
            ),
            (
                OpenAiChatReasoningOutput::ReasoningContent,
                json!({ "reasoning": "ONLY-ALT" }),
                "ONLY-ALT",
            ),
            (
                OpenAiChatReasoningOutput::Reasoning,
                json!({ "reasoning_content": "ONLY-CONTENT" }),
                "ONLY-CONTENT",
            ),
        ];

        for (output, delta, expected) in cases {
            let server = loopback(vec![sse_response(vec![
                chunk(delta, None),
                chunk(json!({}), Some("stop")),
            ])])
            .await;
            let provider = provider(&server.base_url, output);
            let response = complete(&provider, request(vec![Message::user("fields")])).await;

            assert_eq!(
                response.thinking(),
                expected,
                "output mode {output:?} must select or fall back to the documented field",
            );
        }
    }

    #[tokio::test]
    async fn tool_calls_and_tool_results_keep_order_and_outbound_shape() {
        let mut first_response = sse_response(vec![
            chunk(json!({ "reasoning_content": "TOOL-PLAN" }), None),
            chunk(
                json!({
                    "tool_calls": [
                        {
                            "index": 0,
                            "id": "call_a",
                            "type": "function",
                            "function": {
                                "name": "read_file",
                                "arguments": "{\"path\":\"/a\"}",
                            },
                        },
                        {
                            "index": 1,
                            "id": "call_b",
                            "type": "function",
                            "function": {
                                "name": "list_dir",
                                "arguments": "{\"path\":\"/b\"}",
                            },
                        },
                    ],
                }),
                None,
            ),
            chunk(json!({}), Some("tool_calls")),
        ]);
        first_response.push_str("data: [DONE]\n\n");
        let server = loopback(vec![first_response, text_turn("TOOL-DONE")]).await;
        let provider = provider(&server.base_url, OpenAiChatReasoningOutput::None);

        let tools = vec![
            ToolDefinition::simple(ToolName::new("read_file").unwrap(), "Read a file."),
            ToolDefinition::simple(ToolName::new("list_dir").unwrap(), "List a directory."),
        ];
        let first = complete(
            &provider,
            request(vec![Message::user("use both tools")]).with_tools(tools.clone()),
        )
        .await;

        assert_eq!(
            first.content,
            vec![
                ContentBlock::Thinking {
                    text: "TOOL-PLAN".to_owned(),
                },
                ContentBlock::ToolUse {
                    id: ToolCallId::new("call_a"),
                    name: ToolName::new("read_file").unwrap(),
                    input: json!({ "path": "/a" }),
                },
                ContentBlock::ToolUse {
                    id: ToolCallId::new("call_b"),
                    name: ToolName::new("list_dir").unwrap(),
                    input: json!({ "path": "/b" }),
                },
            ],
            "tool calls must keep reasoning ahead of them and their provider order",
        );

        let history = vec![
            Message::user("use both tools"),
            Message::new(Role::Assistant, first.content),
            Message::tool_result(ToolCallId::new("call_a"), "A-CONTENT", false),
            Message::tool_result(ToolCallId::new("call_b"), "B-CONTENT", false),
        ];
        let reloaded = save_and_reload(&history);
        complete(
            &provider,
            request(reloaded.clone()).with_tools(tools.clone()),
        )
        .await;

        let requests = captured_requests(&server);
        assert_eq!(requests.len(), 2, "fixture must capture both requests");
        let assistant = &requests[1]["messages"][1];
        assert_eq!(
            assistant["role"], "assistant",
            "second request must replay the assistant turn",
        );
        assert_eq!(
            assistant["content"], "TOOL-PLAN",
            "reasoning is flattened into the ordinary Chat content field",
        );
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
            "outbound tool_calls must keep provider order",
        );
        assert_eq!(
            requests[1]["messages"][2],
            json!({
                "role": "tool",
                "tool_call_id": "call_a",
                "content": "A-CONTENT",
            }),
            "first tool result must follow the assistant turn",
        );
        assert_eq!(
            requests[1]["messages"][3],
            json!({
                "role": "tool",
                "tool_call_id": "call_b",
                "content": "B-CONTENT",
            }),
            "second tool result must keep its provider order",
        );
        assert!(
            assistant.get("reasoning").is_none()
                && assistant.get("reasoning_content").is_none()
                && assistant.get("reasoning_details").is_none(),
            "this adapter must not invent provider-specific reasoning history fields, got: {assistant}",
        );
    }

    #[tokio::test]
    async fn epoch_one_pass_does_not_submit_a_second_request_until_asked() {
        let first = sse_response(vec![
            chunk(json!({ "reasoning_content": "ONE-PASS-PLAN" }), None),
            chunk(json!({ "content": "ONE-PASS-ANSWER" }), None),
            chunk(json!({}), Some("stop")),
        ]);
        let server = loopback(vec![first, text_turn("SECOND-TURN")]).await;
        let provider = provider(&server.base_url, OpenAiChatReasoningOutput::None);

        let handle = provider
            .complete_stream(request(vec![Message::user("first turn")]), context())
            .await
            .expect("first explicit call must start");
        let observed = tee_and_collect(handle)
            .await
            .expect("first turn must collect");
        assert_eq!(
            observed.response.content,
            vec![
                ContentBlock::Thinking {
                    text: "ONE-PASS-PLAN".to_owned(),
                },
                ContentBlock::Text {
                    text: "ONE-PASS-ANSWER".to_owned(),
                },
            ],
            "one-pass collection must keep ordered reasoning and answer",
        );
        assert_eq!(
            request_count(&server),
            1,
            "one explicit call must produce one request",
        );

        let history = vec![
            Message::user("first turn"),
            Message::new(Role::Assistant, observed.response.content),
        ];
        let reloaded = save_and_reload(&history);
        tokio::time::sleep(Duration::from_millis(100)).await;
        assert_eq!(
            request_count(&server),
            1,
            "collection and reload must not submit another request",
        );

        let mut second_messages = reloaded;
        second_messages.push(Message::user("second turn"));
        complete(&provider, request(second_messages)).await;

        assert_eq!(
            request_count(&server),
            2,
            "only the caller's explicit second call may add a request",
        );
        let requests = captured_requests(&server);
        assert_eq!(
            requests[1]["messages"][1]["content"], "ONE-PASS-PLAN\nONE-PASS-ANSWER",
            "outbound history must preserve the visible answer; reasoning is flattened into content",
        );
        assert_eq!(
            requests[1]["messages"][2],
            json!({ "role": "user", "content": "second turn" }),
            "the second request must append the caller's new prompt",
        );
        assert!(
            requests[1]["messages"][1].get("reasoning").is_none()
                && requests[1]["messages"][1]
                    .get("reasoning_content")
                    .is_none()
                && requests[1]["messages"][1]
                    .get("reasoning_details")
                    .is_none(),
            "this adapter must not send a provider-specific reasoning history field",
        );
    }

    #[tokio::test]
    async fn failed_call_does_not_commit_partial_history() {
        let mut response = chunk(json!({ "content": "PARTIAL-" }), None);
        response.push_str("data: {not-json\n\n");
        let server = loopback(vec![response]).await;
        let provider = provider(&server.base_url, OpenAiChatReasoningOutput::None);

        let mut history = Vec::new();
        let result = converse(&mut history, &provider, "say something").await;
        assert!(
            result.is_err(),
            "malformed fixture frame must surface as a caller-visible error",
        );
        assert!(
            history.is_empty(),
            "failed call must not commit a partial assistant turn, got: {history:?}",
        );
    }

    #[tokio::test]
    async fn replay_none_keeps_default_content_flattening() {
        let server = loopback(vec![BASETEN_SSE.to_owned(), text_turn("SECOND")]).await;
        let provider = provider_with_replay(
            &server.base_url,
            OpenAiChatReasoningOutput::None,
            OpenAiChatReasoningReplay::None,
        );
        let first = complete(&provider, request(vec![Message::user("default")])).await;
        let history = vec![
            Message::user("default"),
            Message::new(Role::Assistant, first.content),
        ];
        let mut second_messages = save_and_reload(&history);
        second_messages.push(Message::user("next"));
        complete(&provider, request(second_messages)).await;

        let requests = captured_requests(&server);
        let assistant = &requests[1]["messages"][1];
        assert_eq!(
            assistant["content"], "BASETEN-PLAN\nBASETEN-ANSWER",
            "default replay must keep the existing reasoning-plus-answer flattening",
        );
        assert!(
            assistant.get("reasoning").is_none()
                && assistant.get("reasoning_content").is_none()
                && assistant.get("reasoning_details").is_none(),
            "default replay must not add a provider-specific reasoning field, got: {assistant}",
        );
    }

    #[tokio::test]
    async fn opt_in_replay_uses_each_endpoint_field_after_collection_and_reload() {
        let cases = [
            (
                "OpenRouter",
                OPENROUTER_SSE,
                OpenAiChatReasoningReplay::Reasoning,
                "reasoning",
                "OPENROUTER-PLAN",
                "OPENROUTER-ANSWER",
            ),
            (
                "Baseten",
                BASETEN_SSE,
                OpenAiChatReasoningReplay::ReasoningContent,
                "reasoning_content",
                "BASETEN-PLAN",
                "BASETEN-ANSWER",
            ),
            (
                "Fireworks",
                FIREWORKS_SSE,
                OpenAiChatReasoningReplay::ReasoningContent,
                "reasoning_content",
                "FIREWORKS-PLAN",
                "FIREWORKS-ANSWER",
            ),
            (
                "llama.cpp",
                LLAMACPP_SSE,
                OpenAiChatReasoningReplay::ReasoningContent,
                "reasoning_content",
                "LLAMACPP-PLAN",
                "LLAMACPP-ANSWER",
            ),
        ];

        for (name, fixture, replay, field, plan, answer) in cases {
            let server = loopback(vec![fixture.to_owned(), text_turn("SECOND")]).await;
            let provider =
                provider_with_replay(&server.base_url, OpenAiChatReasoningOutput::None, replay);
            let first = complete(&provider, request(vec![Message::user("endpoint")])).await;

            assert_eq!(
                first.content,
                vec![
                    ContentBlock::Thinking {
                        text: plan.to_owned(),
                    },
                    ContentBlock::Text {
                        text: answer.to_owned(),
                    },
                ],
                "{name} first turn must keep reasoning ahead of the answer",
            );

            let history = vec![
                Message::user("endpoint"),
                Message::new(Role::Assistant, first.content),
            ];
            let mut second_messages = save_and_reload(&history);
            second_messages.push(Message::user("next"));
            complete(&provider, request(second_messages)).await;

            let requests = captured_requests(&server);
            assert_eq!(
                requests.len(),
                2,
                "{name} fixture must capture the replay request",
            );
            assert_eq!(
                requests[1]["messages"][0],
                json!({ "role": "user", "content": "endpoint" }),
                "{name} opt-in history must preserve the user turn",
            );
            assert_eq!(
                requests[1]["messages"][2],
                json!({ "role": "user", "content": "next" }),
                "{name} opt-in history must preserve the appended user turn",
            );
            let assistant = &requests[1]["messages"][1];
            assert_eq!(
                assistant["content"], answer,
                "{name} replay content must contain only the visible answer",
            );
            assert_eq!(
                assistant[field], plan,
                "{name} replay must use the selected plaintext history field",
            );
            let other = if field == "reasoning" {
                "reasoning_content"
            } else {
                "reasoning"
            };
            assert!(
                assistant.get(other).is_none(),
                "{name} replay must not send the other plaintext field, got: {assistant}",
            );
            assert!(
                assistant.get("reasoning_details").is_none(),
                "{name} replay must not send structured details, got: {assistant}",
            );
        }
    }

    #[tokio::test]
    async fn opt_in_replay_interleaves_plaintext_thinking_and_preserves_order() {
        for (replay, field) in [
            (OpenAiChatReasoningReplay::Reasoning, "reasoning"),
            (
                OpenAiChatReasoningReplay::ReasoningContent,
                "reasoning_content",
            ),
        ] {
            let server = loopback(vec![
                sse_response(vec![
                    chunk(json!({ "reasoning_content": "R-ONE" }), None),
                    chunk(json!({ "content": "T-ONE" }), None),
                    chunk(json!({ "reasoning_content": "R-TWO" }), None),
                    chunk(json!({ "content": "T-TWO" }), None),
                    chunk(json!({}), Some("stop")),
                ]),
                text_turn("SECOND"),
            ])
            .await;
            let provider =
                provider_with_replay(&server.base_url, OpenAiChatReasoningOutput::None, replay);
            let first = complete(&provider, request(vec![Message::user("interleave")])).await;

            let history = vec![
                Message::user("interleave"),
                Message::new(Role::Assistant, first.content),
            ];
            let mut second_messages = save_and_reload(&history);
            second_messages.push(Message::user("next"));
            complete(&provider, request(second_messages)).await;

            let requests = captured_requests(&server);
            let assistant = &requests[1]["messages"][1];
            assert_eq!(
                assistant["content"], "T-ONET-TWO",
                "{field} replay must send only the visible answer in content",
            );
            assert_eq!(
                assistant[field], "R-ONER-TWO",
                "{field} replay must concatenate plaintext thinking in original order",
            );
            let other = if field == "reasoning" {
                "reasoning_content"
            } else {
                "reasoning"
            };
            assert!(
                assistant.get(other).is_none(),
                "{field} replay must not send the other plaintext field, got: {assistant}",
            );
            assert!(
                assistant.get("reasoning_details").is_none(),
                "{field} replay must not send structured reasoning details, got: {assistant}",
            );
        }
    }

    #[tokio::test]
    async fn opt_in_replay_hides_opaque_and_encrypted_reasoning() {
        let history = vec![
            Message::user("opaque"),
            Message::new(
                Role::Assistant,
                vec![
                    ContentBlock::Thinking {
                        text: "PLAIN-".to_owned(),
                    },
                    ContentBlock::RedactedThinking {
                        data: "REDACTED-SECRET".to_owned(),
                    },
                    ContentBlock::OpaqueReasoning {
                        data: vec![0xff, 0x00],
                    },
                    ContentBlock::EncryptedReasoning {
                        id: "item_1".to_owned(),
                        encrypted: "ENCRYPTED-SECRET".to_owned(),
                    },
                    ContentBlock::SignedThinking {
                        text: "MORE".to_owned(),
                        signature: "SIG".to_owned(),
                    },
                    ContentBlock::Text {
                        text: "VISIBLE".to_owned(),
                    },
                ],
            ),
            Message::user("next"),
        ];
        let reloaded = save_and_reload(&history);
        let server = loopback(vec![text_turn("SECOND")]).await;
        let provider = provider_with_replay(
            &server.base_url,
            OpenAiChatReasoningOutput::None,
            OpenAiChatReasoningReplay::ReasoningContent,
        );
        complete(&provider, request(reloaded)).await;

        let requests = captured_requests(&server);
        let assistant = &requests[0]["messages"][1];
        assert_eq!(
            assistant["content"], "VISIBLE",
            "opted-in replay must keep only the visible answer in content",
        );
        assert_eq!(
            assistant["reasoning_content"], "PLAIN-MORE",
            "opted-in replay must concatenate only plaintext thinking",
        );
        let wire = serde_json::to_string(assistant).expect("assistant history must serialize");
        assert!(
            !wire.contains("REDACTED-SECRET"),
            "redacted reasoning data must not reach the wire, got: {wire}",
        );
        assert!(
            !wire.contains("ENCRYPTED-SECRET"),
            "encrypted reasoning data must not reach the wire, got: {wire}",
        );
        assert!(
            !wire.contains("item_1"),
            "reasoning item identifiers must not reach the wire, got: {wire}",
        );
        assert!(
            !wire.contains("[255,0]"),
            "opaque reasoning bytes must not reach the wire, got: {wire}",
        );
        assert!(
            !wire.contains("SIG"),
            "signed-thinking signatures must not reach the wire, got: {wire}",
        );
    }

    #[tokio::test]
    async fn opt_in_replay_preserves_tool_only_turn_and_tool_results() {
        for (replay, field) in [
            (OpenAiChatReasoningReplay::Reasoning, "reasoning"),
            (
                OpenAiChatReasoningReplay::ReasoningContent,
                "reasoning_content",
            ),
        ] {
            let first_response = sse_response(vec![
                chunk(json!({ "reasoning_content": "TOOL-PLAN" }), None),
                chunk(
                    json!({
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "call_a",
                                "type": "function",
                                "function": {
                                    "name": "read_file",
                                    "arguments": "{\"path\":\"/a\"}",
                                },
                            },
                            {
                                "index": 1,
                                "id": "call_b",
                                "type": "function",
                                "function": {
                                    "name": "list_dir",
                                    "arguments": "{\"path\":\"/b\"}",
                                },
                            },
                        ],
                    }),
                    None,
                ),
                chunk(json!({}), Some("tool_calls")),
            ]);
            let server = loopback(vec![first_response, text_turn("TOOL-DONE")]).await;
            let provider =
                provider_with_replay(&server.base_url, OpenAiChatReasoningOutput::None, replay);
            let tools = vec![
                ToolDefinition::simple(ToolName::new("read_file").unwrap(), "Read a file."),
                ToolDefinition::simple(ToolName::new("list_dir").unwrap(), "List a directory."),
            ];
            let first = complete(
                &provider,
                request(vec![Message::user("use both tools")]).with_tools(tools.clone()),
            )
            .await;
            let history = vec![
                Message::user("use both tools"),
                Message::new(Role::Assistant, first.content),
                Message::tool_result(ToolCallId::new("call_a"), "A-CONTENT", false),
                Message::tool_result(ToolCallId::new("call_b"), "B-CONTENT", false),
                Message::user("after tools"),
            ];
            let reloaded = save_and_reload(&history);
            complete(&provider, request(reloaded).with_tools(tools)).await;

            let requests = captured_requests(&server);
            let assistant = &requests[1]["messages"][1];
            assert!(
                assistant.get("content").is_none(),
                "{field} tool-only turn must not invent visible content, got: {assistant}",
            );
            assert_eq!(
                assistant[field], "TOOL-PLAN",
                "{field} tool-only turn must keep its plaintext reasoning in the selected field",
            );
            let other = if field == "reasoning" {
                "reasoning_content"
            } else {
                "reasoning"
            };
            assert!(
                assistant.get(other).is_none(),
                "{field} tool-only turn must not send the other plaintext field, got: {assistant}",
            );
            assert!(
                assistant.get("reasoning_details").is_none(),
                "{field} tool-only turn must not send structured details, got: {assistant}",
            );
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
                "{field} tool-only replay must preserve provider tool order",
            );
            assert_eq!(
                requests[1]["messages"][2],
                json!({
                    "role": "tool",
                    "tool_call_id": "call_a",
                    "content": "A-CONTENT",
                }),
                "{field} first tool result must follow the opted-in assistant turn",
            );
            assert_eq!(
                requests[1]["messages"][3],
                json!({
                    "role": "tool",
                    "tool_call_id": "call_b",
                    "content": "B-CONTENT",
                }),
                "{field} second tool result must follow the opted-in assistant turn",
            );
            assert_eq!(
                requests[1]["messages"][4],
                json!({ "role": "user", "content": "after tools" }),
                "{field} caller's next user message must follow the tool results",
            );
        }
    }

    #[tokio::test]
    async fn opt_in_replay_keeps_visible_text_with_tool_calls() {
        let first_response = sse_response(vec![
            chunk(json!({ "reasoning_content": "TEXT-TOOL-PLAN" }), None),
            chunk(json!({ "content": "TEXT-TOOL-ANSWER" }), None),
            chunk(
                json!({
                    "tool_calls": [{
                        "index": 0,
                        "id": "call_text",
                        "type": "function",
                        "function": {
                            "name": "read_file",
                            "arguments": "{\"path\":\"/text\"}",
                        },
                    }],
                }),
                None,
            ),
            chunk(json!({}), Some("tool_calls")),
        ]);
        let server = loopback(vec![first_response, text_turn("TOOL-DONE")]).await;
        let provider = provider_with_replay(
            &server.base_url,
            OpenAiChatReasoningOutput::None,
            OpenAiChatReasoningReplay::ReasoningContent,
        );
        let tools = vec![ToolDefinition::simple(
            ToolName::new("read_file").unwrap(),
            "Read a file.",
        )];
        let first = complete(
            &provider,
            request(vec![Message::user("read and answer")]).with_tools(tools.clone()),
        )
        .await;
        let history = vec![
            Message::user("read and answer"),
            Message::new(Role::Assistant, first.content),
            Message::tool_result(ToolCallId::new("call_text"), "TEXT-TOOL-CONTENT", false),
            Message::user("after tools"),
        ];
        let reloaded = save_and_reload(&history);
        complete(&provider, request(reloaded).with_tools(tools)).await;

        let requests = captured_requests(&server);
        let assistant = &requests[1]["messages"][1];
        assert_eq!(
            assistant["content"], "TEXT-TOOL-ANSWER",
            "visible text must stay in content when the turn also has tool calls",
        );
        assert_eq!(
            assistant["reasoning_content"], "TEXT-TOOL-PLAN",
            "plaintext reasoning must stay in the selected field when the turn has tool calls",
        );
        assert_eq!(
            assistant["tool_calls"],
            json!([{
                "id": "call_text",
                "type": "function",
                "function": {
                    "name": "read_file",
                    "arguments": "{\"path\":\"/text\"}",
                },
            }]),
            "tool calls must stay alongside visible text",
        );
        assert_eq!(
            requests[1]["messages"][2],
            json!({
                "role": "tool",
                "tool_call_id": "call_text",
                "content": "TEXT-TOOL-CONTENT",
            }),
            "tool result must follow the visible-text tool turn",
        );
    }

    #[tokio::test]
    async fn replay_setting_is_independent_of_inbound_output_and_generation() {
        let server_a = loopback(vec![BASETEN_SSE.to_owned(), text_turn("SECOND")]).await;
        let provider_a = provider_with_replay(
            &server_a.base_url,
            OpenAiChatReasoningOutput::ReasoningContent,
            OpenAiChatReasoningReplay::Reasoning,
        );
        let first_a = complete(&provider_a, request(vec![Message::user("a")])).await;
        let history_a = vec![
            Message::user("a"),
            Message::new(Role::Assistant, first_a.content),
        ];
        let mut second_a = save_and_reload(&history_a);
        second_a.push(Message::user("next"));
        complete(&provider_a, request(second_a)).await;

        let server_b = loopback(vec![OPENROUTER_SSE.to_owned(), text_turn("SECOND")]).await;
        let provider_b = provider_with_replay(
            &server_b.base_url,
            OpenAiChatReasoningOutput::Reasoning,
            OpenAiChatReasoningReplay::ReasoningContent,
        );
        let first_b = complete(&provider_b, request(vec![Message::user("b")])).await;
        let history_b = vec![
            Message::user("b"),
            Message::new(Role::Assistant, first_b.content),
        ];
        let mut second_b = save_and_reload(&history_b);
        second_b.push(Message::user("next"));
        complete(&provider_b, request(second_b)).await;

        let requests_a = captured_requests(&server_a);
        let assistant_a = &requests_a[1]["messages"][1];
        assert_eq!(
            assistant_a["reasoning"], "BASETEN-PLAN",
            "outbound replay must be independent of the inbound reasoning_content preference",
        );
        assert!(
            assistant_a.get("reasoning_content").is_none(),
            "outbound replay must use only the selected field, got: {assistant_a}",
        );
        assert!(
            requests_a[1].get("reasoning").is_none()
                && requests_a[1].get("reasoning_effort").is_none(),
            "the outbound replay setting must not add a generation reasoning parameter, got: {}",
            requests_a[1],
        );

        let requests_b = captured_requests(&server_b);
        let assistant_b = &requests_b[1]["messages"][1];
        assert_eq!(
            assistant_b["reasoning_content"], "OPENROUTER-PLAN",
            "outbound replay must be independent of the inbound reasoning preference",
        );
        assert!(
            assistant_b.get("reasoning").is_none(),
            "outbound replay must use only the selected field, got: {assistant_b}",
        );
        assert!(
            requests_b[1].get("reasoning").is_none()
                && requests_b[1].get("reasoning_effort").is_none(),
            "the outbound replay setting must not add a generation reasoning parameter, got: {}",
            requests_b[1],
        );
    }

    #[tokio::test]
    async fn mixed_visible_text_between_tool_argument_fragments_keeps_complete_tool_input() {
        let first_response = sse_response(vec![
            chunk(
                json!({
                    "tool_calls": [{
                        "index": 0,
                        "id": "call_mixed",
                        "type": "function",
                        "function": {
                            "name": "read_file",
                            "arguments": "{\"path\":",
                        },
                    }],
                }),
                None,
            ),
            chunk(json!({ "content": "VISIBLE" }), None),
            chunk(
                json!({
                    "tool_calls": [{
                        "index": 0,
                        "function": { "arguments": "\"/x\"}" },
                    }],
                }),
                None,
            ),
            chunk(json!({}), Some("tool_calls")),
        ]);
        let server = loopback(vec![first_response, text_turn("SECOND")]).await;
        let provider = provider(&server.base_url, OpenAiChatReasoningOutput::None);
        let first = complete(&provider, request(vec![Message::user("mixed")])).await;

        assert_eq!(
            first.content,
            vec![
                tool_use("call_mixed", "read_file", json!({ "path": "/x" })),
                ContentBlock::Text {
                    text: "VISIBLE".to_owned(),
                },
            ],
            "a visible delta must not finalize an unfinished tool block",
        );

        let history = vec![
            Message::user("mixed"),
            Message::new(Role::Assistant, first.content),
        ];
        let mut second_messages = save_and_reload(&history);
        second_messages.push(Message::user("next"));
        complete(&provider, request(second_messages)).await;

        let requests = captured_requests(&server);
        assert_eq!(
            requests[1]["messages"][1]["tool_calls"],
            tool_calls_wire("call_mixed", "read_file", "{\"path\":\"/x\"}"),
            "outbound tool_calls must keep the complete argument value",
        );
    }

    #[tokio::test]
    async fn mixed_thinking_between_tool_argument_fragments_keeps_complete_tool_input() {
        for (replay, expected_reasoning_field) in [
            (OpenAiChatReasoningReplay::None, None),
            (
                OpenAiChatReasoningReplay::ReasoningContent,
                Some("reasoning_content"),
            ),
        ] {
            let first_response = sse_response(vec![
                chunk(
                    json!({
                        "tool_calls": [{
                            "index": 0,
                            "id": "call_mixed",
                            "type": "function",
                            "function": {
                                "name": "read_file",
                                "arguments": "{\"path\":",
                            },
                        }],
                    }),
                    None,
                ),
                chunk(json!({ "reasoning_content": "THINKING" }), None),
                chunk(
                    json!({
                        "tool_calls": [{
                            "index": 0,
                            "function": { "arguments": "\"/x\"}" },
                        }],
                    }),
                    None,
                ),
                chunk(json!({}), Some("tool_calls")),
            ]);
            let server = loopback(vec![first_response, text_turn("SECOND")]).await;
            let provider =
                provider_with_replay(&server.base_url, OpenAiChatReasoningOutput::None, replay);
            let first = complete(&provider, request(vec![Message::user("mixed")])).await;

            assert_eq!(
                first.content,
                vec![
                    tool_use("call_mixed", "read_file", json!({ "path": "/x" })),
                    ContentBlock::Thinking {
                        text: "THINKING".to_owned(),
                    },
                ],
                "a thinking delta must not finalize an unfinished tool block",
            );

            let history = vec![
                Message::user("mixed"),
                Message::new(Role::Assistant, first.content),
            ];
            let mut second_messages = save_and_reload(&history);
            second_messages.push(Message::user("next"));
            complete(&provider, request(second_messages)).await;

            let requests = captured_requests(&server);
            let assistant = &requests[1]["messages"][1];
            assert_eq!(
                assistant["tool_calls"],
                tool_calls_wire("call_mixed", "read_file", "{\"path\":\"/x\"}"),
                "outbound tool_calls must keep the complete argument value",
            );
            match expected_reasoning_field {
                Some(field) => {
                    assert_eq!(
                        assistant[field], "THINKING",
                        "opted-in replay must keep plaintext thinking in the selected field",
                    );
                    assert!(
                        assistant.get("content").is_none(),
                        "a thinking-only turn must not invent visible content, got: {assistant}",
                    );
                }
                None => {
                    assert_eq!(
                        assistant["content"], "THINKING",
                        "default replay must flatten thinking into content",
                    );
                }
            }
        }
    }

    #[tokio::test]
    async fn late_tool_id_after_name_and_arguments_keeps_complete_tool_input() {
        let first_response = sse_response(vec![
            chunk(
                json!({
                    "tool_calls": [{
                        "index": 0,
                        "type": "function",
                        "function": {
                            "name": "read_file",
                            "arguments": "{\"path\":\"/late\"}",
                        },
                    }],
                }),
                None,
            ),
            chunk(
                json!({ "tool_calls": [{"index": 0, "id": "call_late"}] }),
                None,
            ),
            chunk(json!({}), Some("tool_calls")),
        ]);
        let server = loopback(vec![first_response, text_turn("SECOND")]).await;
        let provider = provider(&server.base_url, OpenAiChatReasoningOutput::None);
        let first = complete(&provider, request(vec![Message::user("late id")])).await;

        assert_eq!(
            first.content,
            vec![tool_use(
                "call_late",
                "read_file",
                json!({ "path": "/late" })
            )],
            "a late id must announce the tool once with its accumulated arguments",
        );

        let history = vec![
            Message::user("late id"),
            Message::new(Role::Assistant, first.content),
        ];
        let mut second_messages = save_and_reload(&history);
        second_messages.push(Message::user("next"));
        complete(&provider, request(second_messages)).await;

        let requests = captured_requests(&server);
        assert_eq!(
            requests[1]["messages"][1]["tool_calls"],
            tool_calls_wire("call_late", "read_file", "{\"path\":\"/late\"}"),
            "outbound tool_calls must keep the late-id argument value",
        );
    }

    #[tokio::test]
    async fn late_tool_id_with_accumulated_argument_fragments_keeps_complete_tool_input() {
        let first_response = sse_response(vec![
            chunk(
                json!({
                    "tool_calls": [{
                        "index": 0,
                        "type": "function",
                        "function": {
                            "name": "read_file",
                            "arguments": "{\"path\":",
                        },
                    }],
                }),
                None,
            ),
            chunk(
                json!({
                    "tool_calls": [{
                        "index": 0,
                        "function": { "arguments": "\"/late\"}" },
                    }],
                }),
                None,
            ),
            chunk(
                json!({ "tool_calls": [{"index": 0, "id": "call_late"}] }),
                None,
            ),
            chunk(json!({}), Some("tool_calls")),
        ]);
        let server = loopback(vec![first_response, text_turn("SECOND")]).await;
        let provider = provider(&server.base_url, OpenAiChatReasoningOutput::None);
        let first = complete(&provider, request(vec![Message::user("late id")])).await;

        assert_eq!(
            first.content,
            vec![tool_use(
                "call_late",
                "read_file",
                json!({ "path": "/late" })
            )],
            "late-id fragments must be accumulated and flushed exactly once",
        );

        let history = vec![
            Message::user("late id"),
            Message::new(Role::Assistant, first.content),
        ];
        let mut second_messages = save_and_reload(&history);
        second_messages.push(Message::user("next"));
        complete(&provider, request(second_messages)).await;

        let requests = captured_requests(&server);
        assert_eq!(
            requests[1]["messages"][1]["tool_calls"],
            tool_calls_wire("call_late", "read_file", "{\"path\":\"/late\"}"),
            "outbound tool_calls must keep the accumulated late-id argument value",
        );
    }

    #[tokio::test]
    async fn parallel_tools_with_mixed_text_keep_deterministic_order_and_inputs() {
        for (delta, expected_block, expected_content) in [
            (
                json!({ "content": "VISIBLE" }),
                ContentBlock::Text {
                    text: "VISIBLE".to_owned(),
                },
                "VISIBLE",
            ),
            (
                json!({ "reasoning_content": "THINKING" }),
                ContentBlock::Thinking {
                    text: "THINKING".to_owned(),
                },
                "THINKING",
            ),
        ] {
            let first_response = sse_response(vec![
                chunk(
                    json!({
                        "tool_calls": [{
                            "index": 0,
                            "id": "call_a",
                            "type": "function",
                            "function": {
                                "name": "read_file",
                                "arguments": "{\"path\":",
                            },
                        }],
                    }),
                    None,
                ),
                chunk(
                    json!({
                        "tool_calls": [{
                            "index": 1,
                            "id": "call_b",
                            "type": "function",
                            "function": {
                                "name": "list_dir",
                                "arguments": "{\"path\":",
                            },
                        }],
                    }),
                    None,
                ),
                chunk(delta, None),
                chunk(
                    json!({
                        "tool_calls": [{
                            "index": 0,
                            "function": { "arguments": "\"/a\"}" },
                        }],
                    }),
                    None,
                ),
                chunk(
                    json!({
                        "tool_calls": [{
                            "index": 1,
                            "function": { "arguments": "\"/b\"}" },
                        }],
                    }),
                    None,
                ),
                chunk(json!({}), Some("tool_calls")),
            ]);
            let server = loopback(vec![first_response, text_turn("SECOND")]).await;
            let provider = provider(&server.base_url, OpenAiChatReasoningOutput::None);
            let first = complete(&provider, request(vec![Message::user("parallel")])).await;

            assert_eq!(
                first.content,
                vec![
                    tool_use("call_a", "read_file", json!({ "path": "/a" })),
                    tool_use("call_b", "list_dir", json!({ "path": "/b" })),
                    expected_block,
                ],
                "parallel tool blocks must keep deterministic start order around text/thinking",
            );

            let history = vec![
                Message::user("parallel"),
                Message::new(Role::Assistant, first.content),
            ];
            let mut second_messages = save_and_reload(&history);
            second_messages.push(Message::user("next"));
            complete(&provider, request(second_messages)).await;

            let requests = captured_requests(&server);
            let assistant = &requests[1]["messages"][1];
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
                "parallel outbound tool_calls must keep deterministic order and complete arguments",
            );
            assert_eq!(
                assistant["content"], expected_content,
                "default replay must preserve the mixed text/thinking content",
            );
        }
    }

    #[tokio::test]
    async fn ordered_text_runs_around_thinking_with_open_tool_do_not_merge() {
        let first_response = sse_response(vec![
            chunk(
                json!({
                    "tool_calls": [{
                        "index": 0,
                        "id": "call_run",
                        "type": "function",
                        "function": {
                            "name": "read_file",
                            "arguments": "{\"path\":",
                        },
                    }],
                }),
                None,
            ),
            chunk(json!({ "content": "A" }), None),
            chunk(json!({ "reasoning_content": "R" }), None),
            chunk(json!({ "content": "B" }), None),
            chunk(
                json!({
                    "tool_calls": [{
                        "index": 0,
                        "function": { "arguments": "\"/x\"}" },
                    }],
                }),
                None,
            ),
            chunk(json!({}), Some("tool_calls")),
        ]);
        let server = loopback(vec![first_response, text_turn("SECOND")]).await;
        let provider = provider(&server.base_url, OpenAiChatReasoningOutput::None);
        let first = complete(&provider, request(vec![Message::user("runs")])).await;

        assert_eq!(
            first.content,
            vec![
                tool_use("call_run", "read_file", json!({ "path": "/x" })),
                ContentBlock::Text {
                    text: "A".to_owned(),
                },
                ContentBlock::Thinking {
                    text: "R".to_owned(),
                },
                ContentBlock::Text {
                    text: "B".to_owned(),
                },
            ],
            "text runs separated by thinking must not merge while a tool is open",
        );

        let history = vec![
            Message::user("runs"),
            Message::new(Role::Assistant, first.content),
        ];
        let mut second_messages = save_and_reload(&history);
        second_messages.push(Message::user("next"));
        complete(&provider, request(second_messages)).await;

        let requests = captured_requests(&server);
        let assistant = &requests[1]["messages"][1];
        assert_eq!(
            assistant["tool_calls"],
            tool_calls_wire("call_run", "read_file", "{\"path\":\"/x\"}"),
            "outbound tool_calls must keep the complete argument value",
        );
        assert_eq!(
            assistant["content"], "A\nR\nB",
            "default replay must preserve ordered text/thinking runs",
        );
    }

    #[tokio::test]
    async fn late_id_first_tool_keeps_provider_index_order_and_complete_inputs() {
        let first_response = sse_response(vec![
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
                        "id": "call_b",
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
                json!({ "tool_calls": [{"index": 0, "id": "call_a"}] }),
                None,
            ),
            chunk(json!({}), Some("tool_calls")),
        ]);
        let server = loopback(vec![first_response, text_turn("SECOND")]).await;
        let provider = provider(&server.base_url, OpenAiChatReasoningOutput::None);
        let first = complete(&provider, request(vec![Message::user("late index zero")])).await;

        assert_eq!(
            first.content,
            vec![
                tool_use("call_a", "read_file", json!({ "path": "/a" })),
                tool_use("call_b", "list_dir", json!({ "path": "/b" })),
            ],
            "a late id on the first provider index must not reverse tool order",
        );

        let history = vec![
            Message::user("late index zero"),
            Message::new(Role::Assistant, first.content),
        ];
        let mut second_messages = save_and_reload(&history);
        second_messages.push(Message::user("next"));
        complete(&provider, request(second_messages)).await;

        let requests = captured_requests(&server);
        assert_eq!(
            requests[1]["messages"][1]["tool_calls"],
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
            "outbound tool_calls must keep provider-index order and complete arguments",
        );
    }

    #[tokio::test]
    async fn clean_eof_without_finish_reason_keeps_tool_before_text() {
        for (delta, expected_block, expected_content) in [
            (
                json!({ "content": "VISIBLE" }),
                ContentBlock::Text {
                    text: "VISIBLE".to_owned(),
                },
                "VISIBLE",
            ),
            (
                json!({ "reasoning_content": "THINKING" }),
                ContentBlock::Thinking {
                    text: "THINKING".to_owned(),
                },
                "THINKING",
            ),
        ] {
            let first_response = sse_response(vec![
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
                chunk(delta, None),
            ]);
            let server = loopback(vec![first_response, text_turn("SECOND")]).await;
            let provider = provider(&server.base_url, OpenAiChatReasoningOutput::None);
            let first = complete(&provider, request(vec![Message::user("clean eof")])).await;

            assert_eq!(
                first.content,
                vec![
                    tool_use("call_eof", "read_file", json!({ "path": "/eof" })),
                    expected_block,
                ],
                "clean EOF without finish_reason must finalize in start order",
            );

            let history = vec![
                Message::user("clean eof"),
                Message::new(Role::Assistant, first.content),
            ];
            let mut second_messages = save_and_reload(&history);
            second_messages.push(Message::user("next"));
            complete(&provider, request(second_messages)).await;

            let requests = captured_requests(&server);
            let assistant = &requests[1]["messages"][1];
            assert_eq!(
                assistant["tool_calls"],
                tool_calls_wire("call_eof", "read_file", "{\"path\":\"/eof\"}"),
                "outbound tool_calls must keep the complete argument value",
            );
            assert_eq!(
                assistant["content"], expected_content,
                "default replay must preserve clean-EOF content",
            );
        }
    }

    #[tokio::test]
    async fn clean_eof_finalization_preserves_usage_and_model() {
        let usage_frame = format!(
            "data: {}\n\n",
            json!({
                "id": "chatcmpl-fixture",
                "object": "chat.completion.chunk",
                "created": 0,
                "model": FIXTURE_MODEL,
                "choices": [],
                "usage": {
                    "prompt_tokens": 7,
                    "completion_tokens": 3,
                    "total_tokens": 10,
                },
            })
        );
        let first_response = sse_response(vec![
            chunk(json!({ "content": "USAGE" }), None),
            chunk(json!({}), Some("stop")),
            usage_frame,
        ]);
        let server = loopback(vec![first_response]).await;
        let provider = provider(&server.base_url, OpenAiChatReasoningOutput::None);
        let collected = complete(&provider, request(vec![Message::user("usage")])).await;

        assert_eq!(
            collected.content,
            vec![ContentBlock::Text {
                text: "USAGE".to_owned(),
            }],
            "clean-EOF finalization must keep the content block",
        );
        let usage = collected.metadata.usage.expect("usage must be preserved");
        assert_eq!(
            (usage.input_tokens, usage.output_tokens),
            (7, 3),
            "clean-EOF finalization must preserve token usage",
        );
        assert_eq!(
            collected.metadata.model,
            Some(ModelId::new(FIXTURE_MODEL).unwrap()),
            "clean-EOF finalization must preserve the provider model",
        );
    }

    #[tokio::test]
    async fn finish_reason_before_stream_error_does_not_report_success() {
        let mut first_response = chunk(json!({ "content": "PARTIAL-" }), None);
        first_response.push_str(&chunk(json!({}), Some("stop")));
        first_response.push_str("data: {not-json\n\n");
        let server = loopback(vec![first_response]).await;
        let provider = provider(&server.base_url, OpenAiChatReasoningOutput::None);

        let result = provider
            .complete(
                request(vec![Message::user("error after finish")]),
                context(),
            )
            .await;
        assert!(
            result.is_err(),
            "a transport/parse error after finish_reason must not become success",
        );
    }

    #[tokio::test]
    async fn parallel_late_ids_keep_live_start_adjacent_and_final_order() {
        let first_response = sse_response(vec![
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
                json!({ "tool_calls": [{"index": 1, "id": "call_b"}] }),
                None,
            ),
            chunk(
                json!({ "tool_calls": [{"index": 0, "id": "call_a"}] }),
                None,
            ),
            chunk(json!({}), Some("tool_calls")),
        ]);
        let server = loopback(vec![first_response, text_turn("SECOND")]).await;
        let provider = provider(&server.base_url, OpenAiChatReasoningOutput::None);
        let handle = provider
            .complete_stream(request(vec![Message::user("parallel late ids")]), context())
            .await
            .expect("stream must start");
        let observed = tee_and_collect(handle).await.expect("stream must collect");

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
        let mut second_messages = save_and_reload(&history);
        second_messages.push(Message::user("next"));
        complete(&provider, request(second_messages)).await;

        let requests = captured_requests(&server);
        assert_eq!(
            requests[1]["messages"][1]["tool_calls"],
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
            "replay must keep first-seen tool order after a reverse live announcement",
        );
    }

    #[tokio::test]
    async fn cancel_before_collect_does_not_finalize_success() {
        let server = loopback(vec![sse_response(vec![
            chunk(json!({ "content": "CANCELLED" }), None),
            chunk(json!({}), Some("stop")),
        ])])
        .await;
        let provider = provider(&server.base_url, OpenAiChatReasoningOutput::None);
        let handle = provider
            .complete_stream(request(vec![Message::user("cancel")]), context())
            .await
            .expect("stream must start");
        handle.cancel();

        let result = handle.collect().await;
        assert!(
            matches!(result, Err(StreamError::Cancelled)),
            "cancellation must not finalize a successful Chat response, got: {result:?}",
        );
    }
}
