//! Checks that a request's images can be sent to the target provider.
//!
//! The library rejects what it knows cannot work instead of letting a
//! provider drop an image silently. See ADR-0009.

use crate::error::ProviderError;
use crate::types::{ContentBlock, ImageSource, Message, Role};

use super::{ProviderInfo, ProviderKind, ToolImagePolicy, VisionSupport};

/// What a provider does with an image found inside a tool result.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ToolImageHandling {
    /// Sent inside the tool result.
    Native,
    /// Sent in a synthetic user message after the tool results.
    Hoist,
    /// Replaced with a text marker.
    Marker,
    /// The request is rejected.
    Reject,
}

/// Decide how tool-result images are handled for this provider and policy.
///
/// A model without declared vision support never receives a tool-result
/// image: the model chose the tool, so the image degrades to a marker rather
/// than ending an agent loop, unless the caller asked for an error.
///
/// Non-native Bedrock targets also degrade `Hoist` to `Marker`: Bedrock
/// Converse forbids consecutive `user` turns and rejects mixing conversation
/// blocks with `toolResult` blocks on several non-Claude model families, so
/// Bedrock does not hoist tool images until a safe wire shape is confirmed
/// live.
pub(crate) fn tool_image_handling(
    info: &ProviderInfo,
    policy: ToolImagePolicy,
) -> ToolImageHandling {
    let capabilities = &info.capabilities;
    let sees_images = capabilities.vision == VisionSupport::Supported;
    if sees_images && capabilities.tool_result_images {
        return ToolImageHandling::Native;
    }
    match policy {
        ToolImagePolicy::Error => ToolImageHandling::Reject,
        ToolImagePolicy::Marker => ToolImageHandling::Marker,
        ToolImagePolicy::Hoist if sees_images && info.kind != ProviderKind::Bedrock => {
            ToolImageHandling::Hoist
        }
        ToolImagePolicy::Hoist => ToolImageHandling::Marker,
    }
}

/// Check that every image in `messages` can be sent to this provider.
///
/// Returns [`ProviderError::UnsupportedContent`] for:
///
/// - an image block placed directly in an assistant, system or tool message
///   (a tool's image belongs inside its tool result),
/// - a user-message image when the model's vision support is unsupported or
///   undeclared,
/// - a tool-result image the `policy` says to reject,
/// - a tool-result image that sits outside a tool
///   message, where a provider can drop it,
/// - a URL image that would be sent to a provider with no URL form.
///
/// Built-in providers call this on entry to
/// [`Provider::complete_stream`](super::Provider::complete_stream). A custom
/// [`Provider`](super::Provider) implementation must call it itself.
pub fn validate_image_content(
    info: &ProviderInfo,
    messages: &[Message],
    policy: ToolImagePolicy,
) -> Result<(), ProviderError> {
    let capabilities = &info.capabilities;
    let unsupported = |message: String| ProviderError::UnsupportedContent {
        provider: info.kind,
        message,
    };
    let check_url = |source: &ImageSource| {
        match source {
        ImageSource::Url { .. } if !capabilities.image_urls => Err(unsupported(
            "this provider has no URL form for images and the library does not fetch URLs; send the image as base64 data".to_owned(),
        )),
        ImageSource::Url { .. } | ImageSource::Base64 { .. } => Ok(()),
    }
    };

    for message in messages {
        for block in &message.content {
            match block {
                ContentBlock::Image { source } => {
                    if message.role != Role::User {
                        return Err(unsupported(format!(
                            "an image block is only valid in a user message, found one in a {:?} message; a tool's image belongs inside its tool result",
                            message.role
                        )));
                    }
                    match capabilities.vision {
                        VisionSupport::Supported => {}
                        VisionSupport::Unsupported => {
                            return Err(unsupported(
                                "the configured model does not accept image input".to_owned(),
                            ));
                        }
                        VisionSupport::Undeclared => {
                            return Err(unsupported(
                                "image input is not declared for the configured model; declare vision support before sending images (custom OpenAI models: CustomModelCapabilities::with_vision or OPENAI_CUSTOM_VISION)".to_owned(),
                            ));
                        }
                    }
                    check_url(source)?;
                }
                ContentBlock::ToolResult { content, .. } => {
                    if !content.has_images() {
                        continue;
                    }
                    // Providers map tool results only from tool messages;
                    // elsewhere the result, and its image, can be dropped.
                    if message.role != Role::Tool {
                        return Err(unsupported(format!(
                            "a tool result with an image must be in a tool message, found one in a {} message",
                            message.role
                        )));
                    }
                    match tool_image_handling(info, policy) {
                        ToolImageHandling::Reject => {
                            return Err(unsupported(
                                "a tool result contains an image, which the tool image policy rejects for this provider and model".to_owned(),
                            ));
                        }
                        ToolImageHandling::Marker => {}
                        ToolImageHandling::Native | ToolImageHandling::Hoist => {
                            content.images().try_for_each(check_url)?;
                        }
                    }
                }
                ContentBlock::Text { .. }
                | ContentBlock::Thinking { .. }
                | ContentBlock::SignedThinking { .. }
                | ContentBlock::RedactedThinking { .. }
                | ContentBlock::OpaqueReasoning { .. }
                | ContentBlock::EncryptedReasoning { .. }
                | ContentBlock::OpenRouterReasoningDetails { .. }
                | ContentBlock::ToolUse { .. } => {}
            }
        }
    }
    Ok(())
}

/// Assert that `provider` runs the validator before doing anything else: an
/// image block in an assistant message is invalid on every provider, whatever
/// its capabilities, and must be rejected without a network call.
#[cfg(test)]
pub(crate) async fn assert_provider_rejects_misplaced_image(provider: &dyn super::Provider) {
    use crate::types::{ImageMediaType, ModelId};

    let source = ImageSource::from_bytes(ImageMediaType::Png, b"png").unwrap();
    let request = super::CompletionRequest::new(
        ModelId::new("test-model").unwrap(),
        vec![
            Message::user("hi"),
            Message::new(Role::Assistant, vec![ContentBlock::image(source)]),
        ],
    );
    let ctx = super::ProviderContext::new(
        crate::types::CorrelationId::generate(),
        tokio_util::sync::CancellationToken::new(),
        tokio_util::task::TaskTracker::new(),
    );
    let Err(error) = provider.complete_stream(request, ctx).await else {
        panic!("{:?} accepted a misplaced image", provider.info().kind);
    };
    assert!(
        matches!(error, ProviderError::UnsupportedContent { provider: kind, .. } if kind == provider.info().kind),
        "{error:?}"
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::provider::ProviderKind;
    use crate::types::{ImageMediaType, ToolCallId, ToolResultBlock};

    fn info(vision: VisionSupport, image_urls: bool, tool_result_images: bool) -> ProviderInfo {
        use super::super::ProviderCapabilities;
        ProviderInfo {
            kind: ProviderKind::OpenAi,
            name: "test",
            capabilities: ProviderCapabilities {
                vision,
                image_urls,
                tool_result_images,
                ..ProviderCapabilities::default()
            },
        }
    }

    fn inline() -> ImageSource {
        ImageSource::from_bytes(ImageMediaType::Png, b"png").unwrap()
    }

    fn remote() -> ImageSource {
        ImageSource::url("https://example.com/a.png").unwrap()
    }

    fn image_message(role: Role, source: ImageSource) -> Message {
        Message::new(role, vec![ContentBlock::image(source)])
    }

    fn tool_image_message(source: ImageSource) -> Message {
        Message::tool_result(
            ToolCallId::new("call_1"),
            vec![
                ToolResultBlock::Text {
                    text: "screenshot".to_owned(),
                },
                ToolResultBlock::Image { source },
            ],
            false,
        )
    }

    fn rejection(result: Result<(), ProviderError>) -> String {
        match result {
            Err(ProviderError::UnsupportedContent { provider, message }) => {
                assert_eq!(provider, ProviderKind::OpenAi);
                message
            }
            other => panic!("expected UnsupportedContent, got {other:?}"),
        }
    }

    const ALL_POLICIES: [ToolImagePolicy; 3] = [
        ToolImagePolicy::Hoist,
        ToolImagePolicy::Marker,
        ToolImagePolicy::Error,
    ];

    #[test]
    fn text_only_requests_pass_whatever_the_capabilities() {
        let messages = [
            Message::user("hi"),
            Message::tool_result(ToolCallId::new("call_1"), "ok", false),
        ];
        for vision in [
            VisionSupport::Supported,
            VisionSupport::Unsupported,
            VisionSupport::Undeclared,
        ] {
            for policy in ALL_POLICIES {
                validate_image_content(&info(vision, false, false), &messages, policy).unwrap();
            }
        }
    }

    #[test]
    fn user_image_needs_declared_vision() {
        let messages = [image_message(Role::User, inline())];
        let policy = ToolImagePolicy::default();

        validate_image_content(
            &info(VisionSupport::Supported, false, false),
            &messages,
            policy,
        )
        .unwrap();

        let message = rejection(validate_image_content(
            &info(VisionSupport::Unsupported, true, true),
            &messages,
            policy,
        ));
        assert!(message.contains("does not accept image input"), "{message}");

        let message = rejection(validate_image_content(
            &info(VisionSupport::Undeclared, true, true),
            &messages,
            policy,
        ));
        assert!(message.contains("with_vision"), "{message}");
    }

    #[test]
    fn image_block_outside_a_user_message_is_rejected() {
        for role in [Role::Assistant, Role::System, Role::Tool] {
            let message = rejection(validate_image_content(
                &info(VisionSupport::Supported, true, true),
                &[image_message(role, inline())],
                ToolImagePolicy::default(),
            ));
            assert!(
                message.contains("only valid in a user message"),
                "{message}"
            );
        }
    }

    #[test]
    fn url_image_needs_a_provider_url_form() {
        let no_urls = info(VisionSupport::Supported, false, true);
        let policy = ToolImagePolicy::default();
        for messages in [
            [image_message(Role::User, remote())],
            [tool_image_message(remote())],
        ] {
            let message = rejection(validate_image_content(&no_urls, &messages, policy));
            assert!(message.contains("no URL form"), "{message}");
            validate_image_content(
                &info(VisionSupport::Supported, true, true),
                &messages,
                policy,
            )
            .unwrap();
        }
    }

    #[test]
    fn hoisted_url_image_needs_a_provider_url_form() {
        let messages = [tool_image_message(remote())];
        let message = rejection(validate_image_content(
            &info(VisionSupport::Supported, false, false),
            &messages,
            ToolImagePolicy::Hoist,
        ));
        assert!(message.contains("no URL form"), "{message}");
        validate_image_content(
            &info(VisionSupport::Supported, true, false),
            &messages,
            ToolImagePolicy::Hoist,
        )
        .unwrap();
    }

    #[test]
    fn tool_image_handling_follows_capabilities_then_policy() {
        use ToolImageHandling::{Hoist, Marker, Native, Reject};
        use ToolImagePolicy as Policy;

        let cases = [
            // Vision supported, images allowed in tool results: always native.
            (VisionSupport::Supported, true, Policy::Hoist, Native),
            (VisionSupport::Supported, true, Policy::Marker, Native),
            (VisionSupport::Supported, true, Policy::Error, Native),
            // Vision supported, text-only tool messages: the policy decides.
            (VisionSupport::Supported, false, Policy::Hoist, Hoist),
            (VisionSupport::Supported, false, Policy::Marker, Marker),
            (VisionSupport::Supported, false, Policy::Error, Reject),
            // No declared vision: marker everywhere, unless the caller wants
            // an error.
            (VisionSupport::Unsupported, true, Policy::Hoist, Marker),
            (VisionSupport::Unsupported, false, Policy::Hoist, Marker),
            (VisionSupport::Undeclared, true, Policy::Marker, Marker),
            (VisionSupport::Undeclared, false, Policy::Marker, Marker),
            (VisionSupport::Unsupported, true, Policy::Error, Reject),
            (VisionSupport::Undeclared, false, Policy::Error, Reject),
        ];
        for (vision, tool_result_images, policy, expected) in cases {
            let provider = info(vision, true, tool_result_images);
            assert_eq!(
                tool_image_handling(&provider, policy),
                expected,
                "{vision:?}, tool_result_images={tool_result_images}, {policy:?}"
            );
        }

        // Non-native Bedrock targets degrade Hoist to Marker while keeping
        // Native on Claude vision targets and Reject under Error.
        let mut bedrock_non_native = info(VisionSupport::Supported, false, false);
        bedrock_non_native.kind = ProviderKind::Bedrock;
        assert_eq!(
            tool_image_handling(&bedrock_non_native, Policy::Hoist),
            Marker
        );
        assert_eq!(
            tool_image_handling(&bedrock_non_native, Policy::Marker),
            Marker
        );
        assert_eq!(
            tool_image_handling(&bedrock_non_native, Policy::Error),
            Reject
        );
        // URL tool-result image is allowed on non-native Bedrock under Hoist
        // because Hoist degrades to Marker and never sends the URL.
        validate_image_content(
            &bedrock_non_native,
            &[tool_image_message(remote())],
            Policy::Hoist,
        )
        .unwrap();

        let mut bedrock_native = info(VisionSupport::Supported, false, true);
        bedrock_native.kind = ProviderKind::Bedrock;
        assert_eq!(tool_image_handling(&bedrock_native, Policy::Hoist), Native);
    }

    #[test]
    fn tool_result_image_is_rejected_only_when_handling_says_so() {
        let messages = [tool_image_message(inline())];

        let message = rejection(validate_image_content(
            &info(VisionSupport::Supported, true, false),
            &messages,
            ToolImagePolicy::Error,
        ));
        assert!(message.contains("tool image policy"), "{message}");

        // Marker handling: accepted without vision, and a URL is fine because
        // the image is never sent.
        validate_image_content(
            &info(VisionSupport::Undeclared, false, false),
            &[tool_image_message(remote())],
            ToolImagePolicy::Hoist,
        )
        .unwrap();
        validate_image_content(
            &info(VisionSupport::Supported, false, false),
            &[tool_image_message(remote())],
            ToolImagePolicy::Marker,
        )
        .unwrap();
    }

    #[test]
    fn tool_result_image_must_be_in_a_tool_message() {
        let misplaced = [Message::new(
            Role::User,
            tool_image_message(inline()).content,
        )];
        let message = rejection(validate_image_content(
            &info(VisionSupport::Supported, true, false),
            &misplaced,
            ToolImagePolicy::Hoist,
        ));
        assert!(message.contains("must be in a tool message"), "{message}");

        // The same holds natively and as a marker: a provider can drop a
        // tool result that is not in a tool message.
        let message = rejection(validate_image_content(
            &info(VisionSupport::Supported, true, true),
            &misplaced,
            ToolImagePolicy::Hoist,
        ));
        assert!(message.contains("must be in a tool message"), "{message}");
        let message = rejection(validate_image_content(
            &info(VisionSupport::Supported, true, false),
            &misplaced,
            ToolImagePolicy::Marker,
        ));
        assert!(message.contains("must be in a tool message"), "{message}");
    }

    #[test]
    fn error_tool_result_with_image_is_treated_like_any_other() {
        let messages = [Message::tool_result(
            ToolCallId::new("call_1"),
            vec![ToolResultBlock::Image { source: inline() }],
            true,
        )];
        validate_image_content(
            &info(VisionSupport::Supported, true, true),
            &messages,
            ToolImagePolicy::default(),
        )
        .unwrap();
    }
}
