//! Offline replay tests for the Bedrock `ConverseStream` wire codec.
//!
//! Each test builds the indexed stream frames a Claude reasoning turn emits,
//! decodes them through the production parser, collects the response through
//! the production stream handle, reloads caller history through serde, and
//! inspects the `Message` the production converter builds for the next
//! `ConverseStream` call.

#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "fixture setup and assertions panic on unexpected failures"
)]
mod tests {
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
    use tokio_util::sync::CancellationToken;

    use crate::error::StreamError;
    use crate::streaming::{CollectedResponse, StreamEvent, StreamHandle};
    use crate::types::{ContentBlock, CorrelationId, Message, Role};

    use super::super::{StreamState, convert_messages, parse_bedrock_event};

    const REASONING: &str = "CHECK-REASONING";
    const SIGNATURE: &str = "CHECK-SIGNATURE";
    const ANSWER: &str = "CHECK-ANSWER";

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

        let next = convert_messages(&reloaded, true).unwrap();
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
}
