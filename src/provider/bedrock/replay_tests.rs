//! Offline replay tests for the Bedrock `ConverseStream` wire codec.
//!
//! Each test builds indexed stream frames for a reasoning turn, decodes them
//! through the production parser, collects the response through the production
//! stream handle, reloads caller history through serde, and inspects the
//! `ConverseStream` request built for the next turn.

#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "fixture setup and assertions panic on unexpected failures"
)]
mod tests {
    use std::sync::{Arc, Mutex};

    use aws_sdk_bedrockruntime::Client;
    use aws_sdk_bedrockruntime::config::{BehaviorVersion, Credentials, Region};
    use aws_sdk_bedrockruntime::types::{
        ContentBlock as BedrockContentBlock, ContentBlockDelta as BedrockContentBlockDelta,
        ContentBlockDeltaEvent as BedrockContentBlockDeltaEvent,
        ContentBlockStartEvent as BedrockContentBlockStartEvent,
        ContentBlockStopEvent as BedrockContentBlockStopEvent,
        ConversationRole as BedrockConversationRole,
        ConverseStreamMetadataEvent as BedrockMetadataEvent,
        ConverseStreamOutput as BedrockConverseStreamOutput,
        MessageStartEvent as BedrockMessageStartEvent, MessageStopEvent as BedrockMessageStopEvent,
        ReasoningContentBlockDelta as BedrockReasoningContentBlockDelta,
        StopReason as BedrockStopReason, TokenUsage as BedrockTokenUsage,
    };
    use aws_smithy_types::Blob;
    use tokio::io::{AsyncBufReadExt as _, AsyncReadExt as _, AsyncWriteExt as _, BufReader};
    use tokio::net::TcpListener;
    use tokio_util::sync::CancellationToken;
    use tokio_util::task::TaskTracker;

    use crate::config::{AwsRegion, BedrockConfig, BedrockModel};
    use crate::error::StreamError;
    use crate::provider::{CompletionRequest, Provider as _, ProviderContext};
    use crate::streaming::{CollectedResponse, StreamEvent, StreamHandle};
    use crate::types::{ContentBlock, CorrelationId, MaxTokens, Message, ModelId, Role};

    use super::super::{
        BedrockProvider, ReasoningTarget, StreamState, convert_messages, parse_bedrock_event,
    };

    const REASONING: &str = "CHECK-REASONING";
    const SIGNATURE: &str = "CHECK-SIGNATURE";
    const ANSWER: &str = "CHECK-ANSWER";
    const CLAUDE_MODEL_ID: &str = "us.anthropic.claude-sonnet-4-6";
    const KIMI_MODEL_ID: &str = "us.moonshotai.kimi-k3";
    const GLOBAL_KIMI_MODEL_ID: &str = "global.moonshotai.kimi-k3";
    const APPLICATION_PROFILE: &str =
        "arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/opaque";
    const SYSTEM_K3_PROFILE_ARN: &str =
        "arn:aws:bedrock:us-east-1:123456789012:inference-profile/us.moonshotai.kimi-k3";
    const APPLICATION_K3_LIKE_ARN: &str = "arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/us.moonshotai.kimi-k3";

    fn message_start() -> BedrockConverseStreamOutput {
        BedrockConverseStreamOutput::MessageStart(
            BedrockMessageStartEvent::builder()
                .role(BedrockConversationRole::Assistant)
                .build()
                .unwrap(),
        )
    }

    /// A block start without a `start` value: the frame does not distinguish
    /// reasoning from text, so the parser learns the type from the first delta.
    fn block_start(index: i32) -> BedrockConverseStreamOutput {
        BedrockConverseStreamOutput::ContentBlockStart(
            BedrockContentBlockStartEvent::builder()
                .content_block_index(index)
                .build()
                .unwrap(),
        )
    }

    fn block_stop(index: i32) -> BedrockConverseStreamOutput {
        BedrockConverseStreamOutput::ContentBlockStop(
            BedrockContentBlockStopEvent::builder()
                .content_block_index(index)
                .build()
                .unwrap(),
        )
    }

    fn block_delta(index: i32, delta: BedrockContentBlockDelta) -> BedrockConverseStreamOutput {
        BedrockConverseStreamOutput::ContentBlockDelta(
            BedrockContentBlockDeltaEvent::builder()
                .content_block_index(index)
                .delta(delta)
                .build()
                .unwrap(),
        )
    }

    fn message_stop() -> BedrockConverseStreamOutput {
        BedrockConverseStreamOutput::MessageStop(
            BedrockMessageStopEvent::builder()
                .stop_reason(BedrockStopReason::EndTurn)
                .build()
                .unwrap(),
        )
    }

    fn metadata() -> BedrockConverseStreamOutput {
        BedrockConverseStreamOutput::Metadata(
            BedrockMetadataEvent::builder()
                .usage(
                    BedrockTokenUsage::builder()
                        .input_tokens(11)
                        .output_tokens(7)
                        .total_tokens(18)
                        .build()
                        .unwrap(),
                )
                .build(),
        )
    }

    /// Frames for one signed reasoning block followed by one visible answer.
    fn reasoning_then_answer_frames() -> Vec<BedrockConverseStreamOutput> {
        vec![
            message_start(),
            block_start(0),
            block_delta(
                0,
                BedrockContentBlockDelta::ReasoningContent(
                    BedrockReasoningContentBlockDelta::Text(REASONING.to_owned()),
                ),
            ),
            block_delta(
                0,
                BedrockContentBlockDelta::ReasoningContent(
                    BedrockReasoningContentBlockDelta::Signature(SIGNATURE.to_owned()),
                ),
            ),
            block_stop(0),
            block_start(1),
            block_delta(1, BedrockContentBlockDelta::Text(ANSWER.to_owned())),
            block_stop(1),
            message_stop(),
            metadata(),
        ]
    }

    /// Frames for a signature-only reasoning block followed by a visible
    /// answer, with no content-block start frames. The parser learns each
    /// block type from its first delta.
    fn signature_only_then_answer_frames() -> Vec<BedrockConverseStreamOutput> {
        vec![
            message_start(),
            block_delta(
                0,
                BedrockContentBlockDelta::ReasoningContent(
                    BedrockReasoningContentBlockDelta::Signature(SIGNATURE.to_owned()),
                ),
            ),
            block_stop(0),
            block_delta(1, BedrockContentBlockDelta::Text(ANSWER.to_owned())),
            block_stop(1),
            message_stop(),
            metadata(),
        ]
    }

    /// Frames for an unsigned reasoning block followed by a visible answer.
    fn unsigned_reasoning_then_answer_frames() -> Vec<BedrockConverseStreamOutput> {
        vec![
            message_start(),
            block_start(0),
            block_delta(
                0,
                BedrockContentBlockDelta::ReasoningContent(
                    BedrockReasoningContentBlockDelta::Text(REASONING.to_owned()),
                ),
            ),
            block_stop(0),
            block_start(1),
            block_delta(1, BedrockContentBlockDelta::Text(ANSWER.to_owned())),
            block_stop(1),
            message_stop(),
            metadata(),
        ]
    }

    /// Frames for a redacted reasoning block split across two non-UTF8 byte
    /// chunks, followed by a visible answer.
    fn redacted_then_answer_frames() -> Vec<BedrockConverseStreamOutput> {
        vec![
            message_start(),
            block_start(0),
            block_delta(
                0,
                BedrockContentBlockDelta::ReasoningContent(
                    BedrockReasoningContentBlockDelta::RedactedContent(Blob::new(vec![0xff, 0x00])),
                ),
            ),
            block_delta(
                0,
                BedrockContentBlockDelta::ReasoningContent(
                    BedrockReasoningContentBlockDelta::RedactedContent(Blob::new(vec![0x80, 0xfe])),
                ),
            ),
            block_stop(0),
            block_start(1),
            block_delta(1, BedrockContentBlockDelta::Text(ANSWER.to_owned())),
            block_stop(1),
            message_stop(),
            metadata(),
        ]
    }

    async fn collect(frames: Vec<BedrockConverseStreamOutput>) -> CollectedResponse {
        let mut state = StreamState::default();
        let events: Vec<Result<StreamEvent, StreamError>> = frames
            .into_iter()
            .flat_map(|frame| parse_bedrock_event(frame, &mut state))
            .collect();
        StreamHandle::new(
            Box::pin(futures::stream::iter(events)),
            CancellationToken::new(),
            CorrelationId::generate(),
        )
        .collect()
        .await
        .unwrap()
    }

    #[test]
    fn image_capabilities() {
        let caps = |config: BedrockConfig| {
            provider(config, "http://127.0.0.1:9")
                .info()
                .capabilities
                .clone()
        };

        // Vision-capable Claude target supports native tool-result images.
        let claude = caps(bedrock_config(BedrockModel::ClaudeSonnet4_6, None));
        assert_eq!(claude.vision, crate::types::VisionSupport::Supported);
        assert!(!claude.image_urls);
        assert!(claude.tool_result_images);

        // Claude 3.5 Haiku is text-only on Bedrock.
        let haiku35 = caps(bedrock_config(BedrockModel::ClaudeHaiku3_5, None));
        assert_eq!(haiku35.vision, crate::types::VisionSupport::Unsupported);
        assert!(!haiku35.image_urls);
        assert!(!haiku35.tool_result_images);

        // Non-Claude target (e.g. Kimi K3) does not report native tool-result images.
        let kimi = caps(bedrock_config(
            BedrockModel::Custom(KIMI_MODEL_ID.to_owned()),
            None,
        ));
        assert_eq!(kimi.vision, crate::types::VisionSupport::Supported);
        assert!(!kimi.image_urls);
        assert!(!kimi.tool_result_images);

        // System inference profile ARN overrides configured Claude model.
        let mut sys_k3 = bedrock_config(BedrockModel::ClaudeSonnet4_6, None);
        sys_k3.inference_profile = Some(SYSTEM_K3_PROFILE_ARN.to_owned());
        assert!(!caps(sys_k3).tool_result_images);

        // Opaque application profile ARN falls back to the configured model.
        let mut app_claude = bedrock_config(BedrockModel::ClaudeSonnet4_6, None);
        app_claude.inference_profile = Some(APPLICATION_PROFILE.to_owned());
        assert!(caps(app_claude).tool_result_images);

        let mut app_k3 = bedrock_config(BedrockModel::Custom(KIMI_MODEL_ID.to_owned()), None);
        app_k3.inference_profile = Some(APPLICATION_PROFILE.to_owned());
        assert!(!caps(app_k3).tool_result_images);

        // Foundation-model ARNs unwrap to their underlying model ID.
        let mut fm_claude = bedrock_config(BedrockModel::Custom("unused".to_owned()), None);
        fm_claude.inference_profile = Some(
            "arn:aws:bedrock:us-east-1::foundation-model/anthropic.claude-sonnet-4-5-20250929-v1:0"
                .to_owned(),
        );
        assert!(caps(fm_claude).tool_result_images);

        let mut fm_haiku35 = bedrock_config(BedrockModel::Custom("unused".to_owned()), None);
        fm_haiku35.inference_profile = Some(
            "arn:aws:bedrock:us-east-1::foundation-model/anthropic.claude-3-5-haiku-20241022-v1:0"
                .to_owned(),
        );
        let fm_haiku35_caps = caps(fm_haiku35);
        assert_eq!(
            fm_haiku35_caps.vision,
            crate::types::VisionSupport::Unsupported
        );
        assert!(!fm_haiku35_caps.tool_result_images);

        // Newer cross-region prefixes (e.g. jp.) resolve like us./eu./apac./global.
        let jp_claude = caps(bedrock_config(
            BedrockModel::Custom("jp.anthropic.claude-sonnet-4-6".to_owned()),
            None,
        ));
        assert!(jp_claude.tool_result_images);

        // Unrecognized opaque ARNs (such as provisioned-model ARNs) fall back
        // to the configured model.
        let mut provisioned = bedrock_config(BedrockModel::ClaudeSonnet4_6, None);
        provisioned.inference_profile = Some(
            "arn:aws:bedrock:us-east-1:123456789012:provisioned-model/my-claude-throughput"
                .to_owned(),
        );
        assert!(caps(provisioned).tool_result_images);
    }

    #[tokio::test]
    async fn complete_stream_validates_image_content() {
        // Port 9 (discard) is never contacted: validation fails first.
        let provider = provider(
            bedrock_config(BedrockModel::ClaudeSonnet4_6, None),
            "http://127.0.0.1:9",
        );
        crate::provider::image_validation::assert_provider_rejects_misplaced_image(&provider).await;
    }

    fn bedrock_config(model: BedrockModel, thinking_budget: Option<u32>) -> BedrockConfig {
        // The tested target uses the same ID as its cross-region profile.
        let inference_profile = Some(model.model_id().to_owned());
        BedrockConfig {
            region: AwsRegion::US_EAST_1,
            model,
            max_tokens: MaxTokens::new(4096).unwrap(),
            temperature: None,
            inference_profile,
            thinking: thinking_budget.map(|budget| {
                serde_json::from_value(serde_json::json!({ "budget_tokens": budget })).unwrap()
            }),
        }
    }

    /// Build the production provider against a loopback endpoint with static
    /// offline credentials. The `BedrockProvider` fields are private to the
    /// parent module, which this child test module can reach.
    fn provider(config: BedrockConfig, endpoint: &str) -> BedrockProvider {
        let client = Client::from_conf(
            aws_sdk_bedrockruntime::Config::builder()
                .behavior_version(BehaviorVersion::latest())
                .region(Region::new(config.region.as_str().to_owned()))
                .credentials_provider(Credentials::new(
                    "offline",
                    "offline",
                    None,
                    None,
                    "offline-test",
                ))
                .endpoint_url(endpoint)
                .build(),
        );
        let info = super::super::provider_info(&config);
        BedrockProvider {
            config,
            client,
            info,
        }
    }

    #[derive(Clone)]
    struct CapturedRequest {
        path: String,
        body: serde_json::Value,
    }

    struct Loopback {
        endpoint: String,
        requests: Arc<Mutex<Vec<CapturedRequest>>>,
    }

    /// Accept one SDK request, capture its path and JSON body, then return a
    /// non-retryable 400 so the stream fails after the request is built.
    async fn loopback() -> Loopback {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let endpoint = format!("http://{address}");
        let requests = Arc::new(Mutex::new(Vec::new()));
        let captured = Arc::clone(&requests);

        tokio::spawn(async move {
            let (socket, _) = listener.accept().await.unwrap();
            let mut socket = BufReader::new(socket);
            let mut request_line = String::new();
            socket.read_line(&mut request_line).await.unwrap();
            let path = request_line
                .split_whitespace()
                .nth(1)
                .unwrap_or_default()
                .to_owned();
            let mut content_length = 0;
            loop {
                let mut line = String::new();
                if socket.read_line(&mut line).await.unwrap() == 0 {
                    return;
                }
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
            captured.lock().unwrap().push(CapturedRequest {
                path,
                body: serde_json::from_slice(&body).unwrap(),
            });
            let response = concat!(
                "HTTP/1.1 400 Bad Request\r\n",
                "Content-Type: application/json\r\n",
                "Content-Length: 2\r\n",
                "Connection: close\r\n\r\n",
                "{}",
            );
            socket.write_all(response.as_bytes()).await.unwrap();
            socket.flush().await.unwrap();
        });

        Loopback { endpoint, requests }
    }

    fn reloaded_history(collected: CollectedResponse) -> Vec<Message> {
        let history = vec![
            Message::user("Original question."),
            Message::new(Role::Assistant, collected.content),
        ];
        let saved = serde_json::to_string(&history).unwrap();
        let reloaded: Vec<Message> = serde_json::from_str(&saved).unwrap();
        assert_eq!(
            reloaded, history,
            "history must survive a serde round-trip with its signature",
        );
        reloaded
    }

    /// Build the next request through `BedrockProvider::complete_stream` and
    /// return the captured SDK request.
    async fn capture_next_request(
        config: BedrockConfig,
        frames: Vec<BedrockConverseStreamOutput>,
    ) -> CapturedRequest {
        config
            .validate()
            .expect("the tested model and profile IDs must form a valid config");
        let server = loopback().await;
        let collected = collect(frames).await;
        let mut history = reloaded_history(collected);
        history.push(Message::user("Followup question."));

        let provider = provider(config, &server.endpoint);
        let request =
            CompletionRequest::new(ModelId::new("request-model-placeholder").unwrap(), history);
        let context = ProviderContext::new(
            CorrelationId::generate(),
            CancellationToken::new(),
            TaskTracker::new(),
        );
        let result = provider.complete_stream(request, context).await;
        assert!(
            result.is_err(),
            "the loopback 400 must fail the stream after the request is built",
        );

        let requests = server.requests.lock().unwrap();
        assert_eq!(requests.len(), 1, "the mock must capture one request");
        requests[0].clone()
    }

    /// Reload the collected content through serde and assert the next
    /// `ConverseStream` assistant message is the signed reasoning block
    /// followed by the visible answer.
    fn assert_replays_ordered(collected: CollectedResponse, expected_reasoning: &str) {
        let history = vec![
            Message::user("Original question."),
            Message::new(Role::Assistant, collected.content),
        ];
        let saved = serde_json::to_string(&history).unwrap();
        let mut reloaded: Vec<Message> = serde_json::from_str(&saved).unwrap();
        assert_eq!(
            reloaded, history,
            "history must survive a serde round-trip with its signature",
        );
        reloaded.push(Message::user("Followup question."));

        let next = convert_messages(
            &reloaded,
            true,
            ReasoningTarget::Legacy,
            super::super::ToolImageHandling::Native,
        )
        .unwrap();
        assert_eq!(next.len(), 3, "history plus followup must stay three turns");
        assert_eq!(next[1].role(), &BedrockConversationRole::Assistant);
        assert_eq!(
            next[1].content().len(),
            2,
            "the assistant turn must replay one reasoning block then one text block",
        );
        let reasoning = next[1].content()[0]
            .as_reasoning_content()
            .unwrap()
            .as_reasoning_text()
            .expect("expected a reasoning text block");
        assert_eq!(reasoning.text(), expected_reasoning);
        assert_eq!(reasoning.signature(), Some(SIGNATURE));
        assert_eq!(
            next[1].content()[1],
            BedrockContentBlock::Text(ANSWER.to_owned()),
        );
        assert_eq!(next[2].role(), &BedrockConversationRole::User);
    }

    #[tokio::test]
    async fn signed_reasoning_replays_before_the_visible_answer() {
        let collected = collect(reasoning_then_answer_frames()).await;
        assert_eq!(
            collected.content,
            vec![
                ContentBlock::SignedThinking {
                    text: REASONING.to_owned(),
                    signature: SIGNATURE.to_owned(),
                },
                ContentBlock::Text {
                    text: ANSWER.to_owned(),
                },
            ],
            "the collector must keep signed reasoning ahead of the visible answer",
        );
        assert_replays_ordered(collected, REASONING);
    }

    #[tokio::test]
    async fn signature_only_reasoning_replays_before_the_visible_answer() {
        let collected = collect(signature_only_then_answer_frames()).await;
        assert_eq!(
            collected.content,
            vec![
                ContentBlock::SignedThinking {
                    text: String::new(),
                    signature: SIGNATURE.to_owned(),
                },
                ContentBlock::Text {
                    text: ANSWER.to_owned(),
                },
            ],
            "the collector must keep the signature-only block ahead of the answer",
        );
        assert_replays_ordered(collected, "");
    }

    #[tokio::test]
    async fn claude_signed_reasoning_uses_the_production_model_and_thinking() {
        let config = bedrock_config(BedrockModel::ClaudeSonnet4_6, Some(2048));
        let captured = capture_next_request(config, reasoning_then_answer_frames()).await;

        assert!(
            captured
                .path
                .contains(&format!("/model/{CLAUDE_MODEL_ID}/converse-stream")),
            "the production path must select the configured model ID, got {}",
            captured.path,
        );
        assert_eq!(
            captured.body["messages"][1]["content"],
            serde_json::json!([
                {
                    "reasoningContent": {
                        "reasoningText": {
                            "text": REASONING,
                            "signature": SIGNATURE,
                        }
                    }
                },
                {"text": ANSWER},
            ]),
            "the next SDK message must keep signed reasoning before the answer",
        );
        assert_eq!(
            captured.body["additionalModelRequestFields"],
            serde_json::json!({"thinking": {"type": "enabled", "budget_tokens": 2048}}),
            "the Claude request must carry its configured thinking budget",
        );
        assert!(
            captured.body.get("toolConfig").is_none(),
            "the replay must not add tools, got: {}",
            captured.body,
        );
    }

    #[tokio::test]
    async fn claude_empty_signed_reasoning_round_trips_with_thinking_on() {
        let config = bedrock_config(BedrockModel::ClaudeSonnet4_6, Some(2048));
        let captured = capture_next_request(config, signature_only_then_answer_frames()).await;

        assert_eq!(
            captured.body["messages"][1]["content"],
            serde_json::json!([
                {
                    "reasoningContent": {
                        "reasoningText": {
                            "text": "",
                            "signature": SIGNATURE,
                        }
                    }
                },
                {"text": ANSWER},
            ]),
            "the empty signed block must keep its signature in the next SDK message",
        );
        assert_eq!(
            captured.body["additionalModelRequestFields"]["thinking"]["budget_tokens"],
            2048,
        );
    }

    #[tokio::test]
    async fn claude_signed_reasoning_preserves_signature_with_thinking_off() {
        let config = bedrock_config(BedrockModel::ClaudeSonnet4_6, None);
        let captured = capture_next_request(config, reasoning_then_answer_frames()).await;

        assert_eq!(
            captured.body["messages"][1]["content"],
            serde_json::json!([
                {
                    "reasoningContent": {
                        "reasoningText": {
                            "text": REASONING,
                            "signature": SIGNATURE,
                        }
                    }
                },
                {"text": ANSWER},
            ]),
            "Claude signed reasoning must keep its signature without a budget",
        );
        assert!(
            captured.body.get("additionalModelRequestFields").is_none(),
            "an unset budget must omit thinking fields, got: {}",
            captured.body,
        );
    }

    #[tokio::test]
    async fn claude_empty_signed_reasoning_preserves_signature_with_thinking_off() {
        let config = bedrock_config(BedrockModel::ClaudeSonnet4_6, None);
        let captured = capture_next_request(config, signature_only_then_answer_frames()).await;

        assert_eq!(
            captured.body["messages"][1]["content"],
            serde_json::json!([
                {
                    "reasoningContent": {
                        "reasoningText": {
                            "text": "",
                            "signature": SIGNATURE,
                        }
                    }
                },
                {"text": ANSWER},
            ]),
            "Claude empty signed reasoning must keep its signature without a budget",
        );
        assert!(captured.body.get("additionalModelRequestFields").is_none());
    }

    #[tokio::test]
    async fn claude_unsigned_thinking_flattens_with_thinking_off() {
        let config = bedrock_config(BedrockModel::ClaudeSonnet4_6, None);
        let captured = capture_next_request(config, unsigned_reasoning_then_answer_frames()).await;

        assert_eq!(
            captured.body["messages"][1]["content"],
            serde_json::json!([
                {"text": "<thinking>CHECK-REASONING</thinking>"},
                {"text": ANSWER},
            ]),
            "unsigned thinking must keep the legacy text fallback",
        );
        assert!(captured.body.get("additionalModelRequestFields").is_none());
    }

    #[tokio::test]
    async fn claude_redacted_reasoning_round_trips_with_budget_on() {
        let config = bedrock_config(BedrockModel::ClaudeSonnet4_6, Some(2048));
        let captured = capture_next_request(config, redacted_then_answer_frames()).await;

        assert_eq!(
            captured.body["messages"][1]["content"],
            serde_json::json!([
                {
                    "reasoningContent": {
                        "redactedContent": "/wCA/g==",
                    }
                },
                {"text": ANSWER},
            ]),
            "Claude redacted reasoning must replay its exact bytes",
        );
        assert_eq!(
            captured.body["additionalModelRequestFields"]["thinking"]["budget_tokens"],
            2048,
        );
    }

    #[tokio::test]
    async fn claude_redacted_reasoning_round_trips_with_budget_off() {
        let config = bedrock_config(BedrockModel::ClaudeSonnet4_6, None);
        let captured = capture_next_request(config, redacted_then_answer_frames()).await;

        assert_eq!(
            captured.body["messages"][1]["content"],
            serde_json::json!([
                {
                    "reasoningContent": {
                        "redactedContent": "/wCA/g==",
                    }
                },
                {"text": ANSWER},
            ]),
            "Claude redacted reasoning must survive without a generation budget",
        );
        assert!(captured.body.get("additionalModelRequestFields").is_none());
    }

    #[tokio::test]
    async fn kimi_model_selects_real_id_without_a_claude_budget() {
        let config = bedrock_config(BedrockModel::Custom(KIMI_MODEL_ID.to_owned()), None);
        let captured = capture_next_request(config, unsigned_reasoning_then_answer_frames()).await;

        assert!(
            captured
                .path
                .contains(&format!("/model/{KIMI_MODEL_ID}/converse-stream")),
            "the production path must select the configured Kimi model ID, got {}",
            captured.path,
        );
        assert!(
            captured.body.get("additionalModelRequestFields").is_none(),
            "Kimi must not inherit a Claude thinking budget, got: {}",
            captured.body,
        );
        assert_eq!(
            captured.body["messages"][1]["content"],
            serde_json::json!([{"text": ANSWER}]),
            "K3 Converse must omit unsigned native reasoning",
        );
    }

    #[tokio::test]
    async fn claude_signed_reasoning_keeps_signature_with_budget_unset() {
        let config = bedrock_config(BedrockModel::ClaudeSonnet4_6, None);
        let captured = capture_next_request(config, reasoning_then_answer_frames()).await;

        assert!(
            captured.body.get("additionalModelRequestFields").is_none(),
            "an unset budget must omit generation fields, got: {}",
            captured.body,
        );
        assert_eq!(
            captured.body["messages"][1]["content"],
            serde_json::json!([
                {
                    "reasoningContent": {
                        "reasoningText": {
                            "text": REASONING,
                            "signature": SIGNATURE,
                        }
                    }
                },
                {"text": ANSWER},
            ]),
            "Claude signed reasoning must survive without a generation budget",
        );
    }

    #[tokio::test]
    async fn kimi_k3_omits_claude_budget_and_prior_reasoning() {
        let config = bedrock_config(BedrockModel::Custom(KIMI_MODEL_ID.to_owned()), Some(2048));
        let captured = capture_next_request(config, reasoning_then_answer_frames()).await;

        assert!(
            captured.body.get("additionalModelRequestFields").is_none(),
            "Kimi K3 must not receive a Claude budget, got: {}",
            captured.body,
        );
        assert_eq!(
            captured.body["messages"][1]["content"],
            serde_json::json!([{"text": ANSWER}]),
            "K3 Converse must omit prior reasoning instead of flattening it",
        );
    }

    #[tokio::test]
    async fn kimi_k3_omits_redacted_reasoning() {
        let config = bedrock_config(BedrockModel::Custom(KIMI_MODEL_ID.to_owned()), None);
        let captured = capture_next_request(config, redacted_then_answer_frames()).await;

        assert_eq!(
            captured.body["messages"][1]["content"],
            serde_json::json!([{"text": ANSWER}]),
            "K3 Converse must omit redacted reasoning instead of flattening it",
        );
        assert!(captured.body.get("additionalModelRequestFields").is_none());
    }

    #[tokio::test]
    async fn global_kimi_k3_omits_prior_reasoning() {
        let config = bedrock_config(BedrockModel::Custom(GLOBAL_KIMI_MODEL_ID.to_owned()), None);
        let captured = capture_next_request(config, reasoning_then_answer_frames()).await;

        assert!(
            captured
                .path
                .contains(&format!("/model/{GLOBAL_KIMI_MODEL_ID}/converse-stream")),
            "the production path must select the global K3 profile, got {}",
            captured.path,
        );
        assert!(captured.body.get("additionalModelRequestFields").is_none());
        assert_eq!(
            captured.body["messages"][1]["content"],
            serde_json::json!([{"text": ANSWER}]),
            "global K3 must omit prior reasoning",
        );
    }

    #[tokio::test]
    async fn application_profile_falls_back_to_configured_claude() {
        let mut config = bedrock_config(BedrockModel::ClaudeSonnet4_6, None);
        config.inference_profile = Some(APPLICATION_PROFILE.to_owned());
        let captured = capture_next_request(config, reasoning_then_answer_frames()).await;

        assert!(
            captured.path.contains("opaque"),
            "the wire model must be the configured profile, got {}",
            captured.path,
        );
        assert_eq!(
            captured.body["messages"][1]["content"],
            serde_json::json!([
                {
                    "reasoningContent": {
                        "reasoningText": {
                            "text": REASONING,
                            "signature": SIGNATURE,
                        }
                    }
                },
                {"text": ANSWER},
            ]),
            "an application profile must fall back to the configured Claude target",
        );
        assert!(captured.body.get("additionalModelRequestFields").is_none());
    }

    #[tokio::test]
    async fn application_profile_falls_back_to_configured_k3() {
        let mut config = bedrock_config(BedrockModel::Custom(KIMI_MODEL_ID.to_owned()), Some(2048));
        config.inference_profile = Some(APPLICATION_PROFILE.to_owned());
        let captured = capture_next_request(config, reasoning_then_answer_frames()).await;

        assert!(
            captured.path.contains("opaque"),
            "the wire model must be the configured profile, got {}",
            captured.path,
        );
        assert!(
            captured.body.get("additionalModelRequestFields").is_none(),
            "the configured K3 target must suppress the Claude budget, got: {}",
            captured.body,
        );
        assert_eq!(
            captured.body["messages"][1]["content"],
            serde_json::json!([{"text": ANSWER}]),
            "the configured K3 target must omit prior reasoning",
        );
    }

    #[tokio::test]
    async fn system_inference_profile_arn_selects_addressed_k3() {
        let mut config = bedrock_config(BedrockModel::ClaudeSonnet4_6, Some(2048));
        config.inference_profile = Some(SYSTEM_K3_PROFILE_ARN.to_owned());
        let captured = capture_next_request(config, reasoning_then_answer_frames()).await;

        assert!(
            captured.path.contains("inference-profile")
                && captured.path.contains("us.moonshotai.kimi-k3"),
            "the request must address the system inference-profile ARN, got {}",
            captured.path,
        );
        assert!(
            captured.body.get("additionalModelRequestFields").is_none(),
            "the addressed K3 profile must not receive a Claude budget, got: {}",
            captured.body,
        );
        assert_eq!(
            captured.body["messages"][1]["content"],
            serde_json::json!([{"text": ANSWER}]),
            "the addressed K3 profile must omit prior reasoning",
        );
    }

    #[tokio::test]
    async fn application_profile_k3_like_id_does_not_override_configured_claude() {
        let mut config = bedrock_config(BedrockModel::ClaudeSonnet4_6, Some(2048));
        config.inference_profile = Some(APPLICATION_K3_LIKE_ARN.to_owned());
        let captured = capture_next_request(config, reasoning_then_answer_frames()).await;

        assert!(
            captured.path.contains("application-inference-profile"),
            "the request must address the application profile ARN, got {}",
            captured.path,
        );
        assert_eq!(
            captured.body["messages"][1]["content"],
            serde_json::json!([
                {
                    "reasoningContent": {
                        "reasoningText": {
                            "text": REASONING,
                            "signature": SIGNATURE,
                        }
                    }
                },
                {"text": ANSWER},
            ]),
            "an application profile resource ID must not be treated as a model",
        );
        assert_eq!(
            captured.body["additionalModelRequestFields"]["thinking"]["budget_tokens"],
            2048,
        );
    }

    fn tool_image_history() -> Vec<Message> {
        use crate::types::{ImageMediaType, ImageSource, ToolCallId, ToolName, ToolResultBlock};

        let png = ImageSource::from_bytes(ImageMediaType::Png, b"png-bytes").unwrap();
        vec![
            Message::user("check the screen"),
            Message::new(
                Role::Assistant,
                vec![ContentBlock::ToolUse {
                    id: ToolCallId::new("a"),
                    name: ToolName::new("screenshot").unwrap(),
                    input: serde_json::json!({}),
                }],
            ),
            Message::tool_result(
                ToolCallId::new("a"),
                vec![
                    ToolResultBlock::Text {
                        text: "captured".to_owned(),
                    },
                    ToolResultBlock::Image { source: png },
                ],
                false,
            ),
        ]
    }

    async fn capture_bedrock_wire(
        config: BedrockConfig,
        history: Vec<Message>,
        policy: crate::types::ToolImagePolicy,
    ) -> CapturedRequest {
        use crate::provider::CompletionConfig;

        let server = loopback().await;
        let provider = provider(config, &server.endpoint);
        let request = CompletionRequest::new(ModelId::new("placeholder").unwrap(), history)
            .with_config(CompletionConfig::default().with_tool_image_policy(policy));
        let context = ProviderContext::new(
            CorrelationId::generate(),
            CancellationToken::new(),
            TaskTracker::new(),
        );
        let result = provider.complete_stream(request, context).await;
        assert!(
            result.is_err(),
            "the loopback 400 must fail after the request is built"
        );
        let requests = server.requests.lock().unwrap();
        assert_eq!(requests.len(), 1);
        requests[0].clone()
    }

    #[tokio::test]
    async fn claude_bedrock_target_sends_native_tool_result_image() {
        use crate::types::ToolImagePolicy;

        let captured = capture_bedrock_wire(
            bedrock_config(BedrockModel::ClaudeSonnet4_6, None),
            tool_image_history(),
            ToolImagePolicy::Hoist,
        )
        .await;

        let turn = &captured.body["messages"][2];
        assert_eq!(turn["role"], "user");
        let content = turn["content"].as_array().unwrap();
        assert_eq!(content.len(), 1, "Claude keeps image inside toolResult");
        let tool_content = content[0]["toolResult"]["content"].as_array().unwrap();
        assert_eq!(tool_content[0]["text"], "captured");
        assert_eq!(tool_content[1]["image"]["format"], "png");
    }

    #[tokio::test]
    async fn non_claude_bedrock_target_degrades_hoist_to_marker_without_mixing_turn_blocks() {
        use crate::types::ToolImagePolicy;

        let captured = capture_bedrock_wire(
            bedrock_config(BedrockModel::Custom(KIMI_MODEL_ID.to_owned()), None),
            tool_image_history(),
            ToolImagePolicy::Hoist,
        )
        .await;

        let turn = &captured.body["messages"][2];
        assert_eq!(turn["role"], "user");
        let content = turn["content"].as_array().unwrap();
        assert_eq!(
            content.len(),
            1,
            "non-Claude Bedrock must not mix conversation blocks with toolResult: {content:?}"
        );
        assert_eq!(
            content[0]["toolResult"]["content"],
            serde_json::json!([{"text": "captured\n[image: image/png, 9 bytes]"}])
        );
    }

    #[tokio::test]
    async fn non_claude_bedrock_target_respects_marker_and_error_policies() {
        use crate::error::ProviderError;
        use crate::provider::CompletionConfig;
        use crate::types::ToolImagePolicy;

        let kimi = || bedrock_config(BedrockModel::Custom(KIMI_MODEL_ID.to_owned()), None);

        // Marker: text summary only, no image anywhere on the wire.
        let captured =
            capture_bedrock_wire(kimi(), tool_image_history(), ToolImagePolicy::Marker).await;
        let turn = &captured.body["messages"][2];
        let content = turn["content"].as_array().unwrap();
        assert_eq!(content.len(), 1);
        assert_eq!(
            content[0]["toolResult"]["content"],
            serde_json::json!([{"text": "captured\n[image: image/png, 9 bytes]"}])
        );

        // Error: rejected before transport (port 9 is never contacted).
        let p = provider(kimi(), "http://127.0.0.1:9");
        let req =
            CompletionRequest::new(ModelId::new("placeholder").unwrap(), tool_image_history())
                .with_config(
                    CompletionConfig::default().with_tool_image_policy(ToolImagePolicy::Error),
                );
        let ctx = ProviderContext::new(
            CorrelationId::generate(),
            CancellationToken::new(),
            TaskTracker::new(),
        );
        let err = p.complete_stream(req, ctx).await.err().unwrap();
        assert!(
            matches!(err, ProviderError::UnsupportedContent { .. }),
            "expected UnsupportedContent, got {err:?}"
        );
    }

    #[tokio::test]
    async fn bedrock_direct_complete_stream_and_session_agree_on_wire_and_validation() {
        use crate::error::{ProviderError, SessionError};
        use crate::provider::CompletionConfig;
        use crate::session::SessionBuilder;
        use crate::types::ToolImagePolicy;

        let kimi = || bedrock_config(BedrockModel::Custom(KIMI_MODEL_ID.to_owned()), None);

        // Hoist and Marker: wire JSON matches identically between direct provider and Session.
        for policy in [ToolImagePolicy::Hoist, ToolImagePolicy::Marker] {
            let direct = capture_bedrock_wire(kimi(), tool_image_history(), policy).await;

            let server = loopback().await;
            let session = SessionBuilder::new()
                .with_provider(provider(kimi(), &server.endpoint))
                .model(ModelId::new("placeholder").unwrap())
                .completion_config(CompletionConfig::default().with_tool_image_policy(policy))
                .build()
                .await
                .unwrap();
            for msg in tool_image_history() {
                session.add_message(msg).await;
            }
            assert!(session.continue_streaming().await.is_err());
            let session_captured = server.requests.lock().unwrap()[0].clone();

            assert_eq!(
                direct.body["messages"], session_captured.body["messages"],
                "wire messages diverged for policy {policy:?}"
            );
        }

        // Error: both reject with UnsupportedContent before touching the network.
        let p = provider(kimi(), "http://127.0.0.1:9");
        let direct_err = p
            .complete_stream(
                CompletionRequest::new(ModelId::new("placeholder").unwrap(), tool_image_history())
                    .with_config(
                        CompletionConfig::default().with_tool_image_policy(ToolImagePolicy::Error),
                    ),
                ProviderContext::new(
                    CorrelationId::generate(),
                    CancellationToken::new(),
                    TaskTracker::new(),
                ),
            )
            .await
            .err()
            .unwrap();
        assert!(matches!(
            direct_err,
            ProviderError::UnsupportedContent { .. }
        ));

        let session = SessionBuilder::new()
            .with_provider(provider(kimi(), "http://127.0.0.1:9"))
            .model(ModelId::new("placeholder").unwrap())
            .completion_config(
                CompletionConfig::default().with_tool_image_policy(ToolImagePolicy::Error),
            )
            .build()
            .await
            .unwrap();
        for msg in tool_image_history() {
            session.add_message(msg).await;
        }
        let session_err = session.continue_streaming().await.err().unwrap();
        assert!(matches!(
            session_err,
            SessionError::Provider(ProviderError::UnsupportedContent { .. })
        ));
    }
}
