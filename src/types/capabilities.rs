//! Shared capability and image-handling vocabulary.
//!
//! These types live in `types` so both `config` and `provider` can use them
//! without configuration importing from provider implementations.

use serde::{Deserialize, Serialize};

/// How a tool-result image is sent on a wire format or model target that does
/// not accept images inside tool results.
///
/// Providers and targets that accept images inside tool results ignore the
/// policy, with one exception: [`Error`](Self::Error) also rejects a
/// tool-result image bound for a model without declared vision support, on any
/// provider.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[non_exhaustive]
pub enum ToolImagePolicy {
    /// Send the tool result as text and attach its images in user-role
    /// content placed after the tool results.
    ///
    /// The model sees the image, but it arrives with user-role authority. A
    /// screenshot can contain text that reads as instructions. Prefer
    /// [`Marker`](Self::Marker) or [`Error`](Self::Error) for untrusted tools.
    #[default]
    Hoist,
    /// Replace each image with a text marker. The model never sees it.
    Marker,
    /// Reject the request with
    /// [`ProviderError::UnsupportedContent`](crate::error::ProviderError::UnsupportedContent).
    ///
    /// That applies to a history the caller built. When a session or agent
    /// loop runs the tool itself, an image the request would reject is never
    /// stored: the tool call is recorded as a failed call whose text says an
    /// image was dropped, so the session stays usable. The same happens to a
    /// URL image on a provider that takes no URLs, unless the image would
    /// only be sent as a marker.
    Error,
}

/// Whether a model accepts image input.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VisionSupport {
    /// The model accepts images.
    Supported,
    /// The model is known not to accept images.
    Unsupported,
    /// Nothing is known. Text requests are unaffected; a user-message image
    /// is rejected until support is declared.
    #[default]
    Undeclared,
}
