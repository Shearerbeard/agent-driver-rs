//! Offline loopback replay tests for the Anthropic provider wire codec.
//!
//! A loopback server returns provider-shaped SSE and captures the raw request
//! JSON. Each scenario collects the first response through the real provider,
//! reloads caller-owned history through serde, and inspects the next request.

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "fixture setup and assertions panic on unexpected failures"
)]
mod tests {
    use std::sync::{Arc, Mutex};

    use serde_json::{Value as JsonValue, json};
    use tokio::io::{AsyncBufReadExt as _, AsyncReadExt as _, AsyncWriteExt as _, BufReader};
    use tokio::net::TcpListener;
    use tokio_util::sync::CancellationToken;
    use tokio_util::task::TaskTracker;

    use crate::config::{AnthropicConfig, AnthropicModel, ApiKey, ThinkingConfig};
    use crate::provider::{
        AnthropicProvider, CompletionRequest, ProviderContext, ProviderExt as _,
    };
    use crate::streaming::CollectedResponse;
    use crate::tool::ToolDefinition;
    use crate::types::{
        ContentBlock, CorrelationId, MaxTokens, Message, ModelId, Role, ToolCallId, ToolName,
    };

    const MODEL: &str = "claude-sonnet-4-5-20250929";

    struct Loopback {
        endpoint: String,
        requests: Arc<Mutex<Vec<JsonValue>>>,
    }

    fn model() -> ModelId {
        ModelId::new(MODEL).unwrap()
    }

    fn config(thinking: Option<ThinkingConfig>) -> AnthropicConfig {
        AnthropicConfig {
            api_key: ApiKey::new("offline-test-key").unwrap(),
            model: AnthropicModel::Custom(MODEL.to_owned()),
            max_tokens: MaxTokens::new(4096).unwrap(),
            temperature: None,
            thinking,
        }
    }

    fn provider(endpoint: &str, thinking: Option<ThinkingConfig>) -> AnthropicProvider {
        AnthropicProvider::new(config(thinking))
            .unwrap()
            .with_endpoint(endpoint)
    }

    async fn complete(
        provider: &AnthropicProvider,
        request: CompletionRequest,
    ) -> CollectedResponse {
        provider
            .complete(
                request,
                ProviderContext::new(
                    CorrelationId::generate(),
                    CancellationToken::new(),
                    TaskTracker::new(),
                ),
            )
            .await
            .unwrap()
    }

    async fn loopback(responses: Vec<String>) -> Loopback {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let endpoint = format!("http://{address}/v1/messages");
        let requests = Arc::new(Mutex::new(Vec::new()));
        let captured = Arc::clone(&requests);

        tokio::spawn(async move {
            for response in responses {
                let (socket, _) = listener.accept().await.unwrap();
                let mut socket = BufReader::new(socket);
                let mut content_length = 0usize;
                loop {
                    let mut line = String::new();
                    socket.read_line(&mut line).await.unwrap();
                    if line == "\r\n" {
                        break;
                    }
                    if let Some((name, value)) = line.split_once(':') {
                        if name.eq_ignore_ascii_case("content-length") {
                            content_length = value.trim().parse().unwrap();
                        }
                    }
                }

                let mut body = vec![0; content_length];
                socket.read_exact(&mut body).await.unwrap();
                captured
                    .lock()
                    .unwrap()
                    .push(serde_json::from_slice(&body).unwrap());

                let length = response.len();
                let head = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {length}\r\nConnection: close\r\n\r\n"
                );
                socket.write_all(head.as_bytes()).await.unwrap();
                socket.write_all(response.as_bytes()).await.unwrap();
                socket.flush().await.unwrap();
            }
        });

        Loopback { endpoint, requests }
    }

    fn sse(events: &[(&str, JsonValue)]) -> String {
        let mut body = String::new();
        for (name, data) in events {
            body.push_str("event: ");
            body.push_str(name);
            body.push_str("\ndata: ");
            body.push_str(&data.to_string());
            body.push_str("\n\n");
        }
        body
    }

    fn message_start() -> JsonValue {
        json!({
            "type": "message_start",
            "message": {
                "id": "msg_fixture",
                "type": "message",
                "role": "assistant",
                "model": MODEL,
                "content": [],
                "stop_reason": null,
                "stop_sequence": null,
                "usage": {"input_tokens": 11, "output_tokens": 0}
            }
        })
    }

    fn message_delta(stop_reason: &str) -> JsonValue {
        json!({
            "type": "message_delta",
            "delta": {"stop_reason": stop_reason},
            "usage": {"output_tokens": 9}
        })
    }

    fn text_response(text: &str) -> String {
        sse(&[
            ("message_start", message_start()),
            (
                "content_block_start",
                json!({
                    "type": "content_block_start",
                    "index": 0,
                    "content_block": {"type": "text", "text": ""}
                }),
            ),
            (
                "content_block_delta",
                json!({
                    "type": "content_block_delta",
                    "index": 0,
                    "delta": {"type": "text_delta", "text": text}
                }),
            ),
            (
                "content_block_stop",
                json!({"type": "content_block_stop", "index": 0}),
            ),
            ("message_delta", message_delta("end_turn")),
            ("message_stop", json!({"type": "message_stop"})),
        ])
    }

    /// Provider-shaped thinking turn: the signature arrives in two deltas and
    /// the redacted payload arrives whole on the block start.
    fn signed_redacted_response() -> String {
        sse(&[
            ("message_start", message_start()),
            (
                "content_block_start",
                json!({
                    "type": "content_block_start",
                    "index": 0,
                    "content_block": {"type": "thinking", "thinking": ""}
                }),
            ),
            (
                "content_block_delta",
                json!({
                    "type": "content_block_delta",
                    "index": 0,
                    "delta": {"type": "thinking_delta", "thinking": "plan "}
                }),
            ),
            (
                "content_block_delta",
                json!({
                    "type": "content_block_delta",
                    "index": 0,
                    "delta": {"type": "thinking_delta", "thinking": "more"}
                }),
            ),
            (
                "content_block_delta",
                json!({
                    "type": "content_block_delta",
                    "index": 0,
                    "delta": {"type": "signature_delta", "signature": "sig_"}
                }),
            ),
            (
                "content_block_delta",
                json!({
                    "type": "content_block_delta",
                    "index": 0,
                    "delta": {"type": "signature_delta", "signature": "abc"}
                }),
            ),
            (
                "content_block_stop",
                json!({"type": "content_block_stop", "index": 0}),
            ),
            (
                "content_block_start",
                json!({
                    "type": "content_block_start",
                    "index": 1,
                    "content_block": {
                        "type": "redacted_thinking",
                        "data": "opaque-redacted"
                    }
                }),
            ),
            (
                "content_block_stop",
                json!({"type": "content_block_stop", "index": 1}),
            ),
            (
                "content_block_start",
                json!({
                    "type": "content_block_start",
                    "index": 2,
                    "content_block": {"type": "text", "text": ""}
                }),
            ),
            (
                "content_block_delta",
                json!({
                    "type": "content_block_delta",
                    "index": 2,
                    "delta": {"type": "text_delta", "text": "ANSWER"}
                }),
            ),
            (
                "content_block_stop",
                json!({"type": "content_block_stop", "index": 2}),
            ),
            ("message_delta", message_delta("end_turn")),
            ("message_stop", json!({"type": "message_stop"})),
        ])
    }

    fn tool_response() -> String {
        sse(&[
            ("message_start", message_start()),
            (
                "content_block_start",
                json!({
                    "type": "content_block_start",
                    "index": 0,
                    "content_block": {"type": "thinking", "thinking": ""}
                }),
            ),
            (
                "content_block_delta",
                json!({
                    "type": "content_block_delta",
                    "index": 0,
                    "delta": {"type": "thinking_delta", "thinking": "tool plan"}
                }),
            ),
            (
                "content_block_delta",
                json!({
                    "type": "content_block_delta",
                    "index": 0,
                    "delta": {"type": "signature_delta", "signature": "tool_sig"}
                }),
            ),
            (
                "content_block_stop",
                json!({"type": "content_block_stop", "index": 0}),
            ),
            (
                "content_block_start",
                json!({
                    "type": "content_block_start",
                    "index": 1,
                    "content_block": {
                        "type": "tool_use",
                        "id": "toolu_fixture",
                        "name": "read_file"
                    }
                }),
            ),
            (
                "content_block_delta",
                json!({
                    "type": "content_block_delta",
                    "index": 1,
                    "delta": {"type": "input_json_delta", "partial_json": "{\"path\":\""}
                }),
            ),
            (
                "content_block_delta",
                json!({
                    "type": "content_block_delta",
                    "index": 1,
                    "delta": {"type": "input_json_delta", "partial_json": "/tmp/a\"}"}
                }),
            ),
            (
                "content_block_stop",
                json!({"type": "content_block_stop", "index": 1}),
            ),
            ("message_delta", message_delta("tool_use")),
            ("message_stop", json!({"type": "message_stop"})),
        ])
    }

    #[tokio::test]
    async fn signed_redacted_history_replays_with_thinking_off_and_on() {
        let server = loopback(vec![
            signed_redacted_response(),
            text_response("OFF-SECOND"),
            text_response("ON-SECOND"),
        ])
        .await;
        let thinking_on = provider(&server.endpoint, Some(ThinkingConfig::new(1024).unwrap()));
        let first = complete(
            &thinking_on,
            CompletionRequest::new(model(), vec![Message::user("Think first.")]),
        )
        .await;

        assert_eq!(
            first.content,
            vec![
                ContentBlock::SignedThinking {
                    text: "plan more".to_owned(),
                    signature: "sig_abc".to_owned(),
                },
                ContentBlock::RedactedThinking {
                    data: "opaque-redacted".to_owned(),
                },
                ContentBlock::Text {
                    text: "ANSWER".to_owned(),
                },
            ],
            "first response must join split signatures and keep the redacted block",
        );

        let history = vec![
            Message::user("Think first."),
            Message::new(Role::Assistant, first.content),
        ];
        let saved = serde_json::to_string(&history).unwrap();
        assert!(
            saved.contains(r#""type":"signed_thinking""#),
            "signed blocks must keep their own tag, got: {saved}",
        );
        assert!(
            saved.contains(r#""signature":"sig_abc""#),
            "signed blocks must keep the joined signature, got: {saved}",
        );
        assert!(
            saved.contains(r#""type":"redacted_thinking""#),
            "redacted blocks must keep their own tag, got: {saved}",
        );
        let mut reloaded: Vec<Message> = serde_json::from_str(&saved).unwrap();
        assert_eq!(
            reloaded, history,
            "serde round-trip must preserve ordered reasoning blocks",
        );
        reloaded.push(Message::user("Continue."));

        let thinking_off = provider(&server.endpoint, None);
        complete(
            &thinking_off,
            CompletionRequest::new(model(), reloaded.clone()),
        )
        .await;
        complete(
            &thinking_on,
            CompletionRequest::new(model(), reloaded.clone()),
        )
        .await;

        let requests = server.requests.lock().unwrap();
        assert_eq!(requests.len(), 3, "fixture must capture three requests");
        assert_eq!(
            requests[0]["thinking"],
            json!({"type": "enabled", "budget_tokens": 1024}),
            "the first request must enable thinking",
        );
        assert!(
            requests[1].get("thinking").is_none(),
            "the thinking-off replay must not send a thinking key, got: {}",
            requests[1],
        );
        assert_eq!(
            requests[2]["thinking"],
            json!({"type": "enabled", "budget_tokens": 1024}),
            "the thinking-on replay must keep the configured budget",
        );

        let expected = json!([
            {"type": "thinking", "thinking": "plan more", "signature": "sig_abc"},
            {"type": "redacted_thinking", "data": "opaque-redacted"},
            {"type": "text", "text": "ANSWER"}
        ]);
        assert_eq!(
            requests[1]["messages"][1]["role"], "assistant",
            "the thinking-off replay must stay on the assistant turn",
        );
        assert_eq!(
            requests[1]["messages"][1]["content"], expected,
            "the thinking-off replay must keep the exact ordered reasoning blocks",
        );
        assert_eq!(
            requests[2]["messages"][1]["content"], expected,
            "the thinking-on replay must keep the exact ordered reasoning blocks",
        );
        assert!(
            requests[1].get("tools").is_none(),
            "the thinking-off replay must not add tools, got: {}",
            requests[1],
        );
        assert!(
            requests[2].get("tools").is_none(),
            "the thinking-on replay must not add tools, got: {}",
            requests[2],
        );
    }

    #[tokio::test]
    async fn tool_result_continuation_keeps_signed_thinking() {
        let server = loopback(vec![tool_response(), text_response("TOOL-ANSWER")]).await;
        let provider = provider(&server.endpoint, Some(ThinkingConfig::new(1024).unwrap()));
        let tool = ToolDefinition::simple(ToolName::new("read_file").unwrap(), "Read a file.");
        let first = complete(
            &provider,
            CompletionRequest::new(model(), vec![Message::user("read it")])
                .with_tools(vec![tool.clone()]),
        )
        .await;

        assert_eq!(
            first.content,
            vec![
                ContentBlock::SignedThinking {
                    text: "tool plan".to_owned(),
                    signature: "tool_sig".to_owned(),
                },
                ContentBlock::ToolUse {
                    id: ToolCallId::new("toolu_fixture"),
                    name: ToolName::new("read_file").unwrap(),
                    input: json!({"path": "/tmp/a"}),
                },
            ],
            "first response must keep signed thinking ahead of the tool call",
        );

        let history = vec![
            Message::user("read it"),
            Message::new(Role::Assistant, first.content),
            Message::tool_result(ToolCallId::new("toolu_fixture"), "file-contents", false),
        ];
        let saved = serde_json::to_string(&history).unwrap();
        let reloaded: Vec<Message> = serde_json::from_str(&saved).unwrap();
        assert_eq!(
            reloaded, history,
            "tool continuation history must survive a serde round-trip",
        );
        complete(
            &provider,
            CompletionRequest::new(model(), reloaded).with_tools(vec![tool]),
        )
        .await;

        let requests = server.requests.lock().unwrap();
        assert_eq!(requests.len(), 2, "fixture must capture both requests");
        assert_eq!(
            requests[1]["messages"][1]["content"],
            json!([
                {"type": "thinking", "thinking": "tool plan", "signature": "tool_sig"},
                {
                    "type": "tool_use",
                    "id": "toolu_fixture",
                    "name": "read_file",
                    "input": {"path": "/tmp/a"}
                }
            ]),
            "tool continuation must replay signed thinking ahead of the tool call",
        );
        assert_eq!(
            requests[1]["messages"][2],
            json!({
                "role": "user",
                "content": [{
                    "type": "tool_result",
                    "tool_use_id": "toolu_fixture",
                    "content": "file-contents",
                    "is_error": false
                }]
            }),
            "tool result must follow the replayed assistant turn",
        );
    }
}
