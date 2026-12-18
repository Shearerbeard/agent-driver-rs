//! Image sources for user messages and tool results.
//!
//! An [`ImageSource`] is either inline base64 data or an `http`/`https` URL.
//! Both forms are validated on construction and on deserialization, and
//! neither prints its payload: `Debug` and `Display` show the media type and
//! decoded size for inline data, and the host alone for a URL.

use std::fmt;
use std::str::FromStr;
use std::sync::Arc;

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD;
use serde::{Deserialize, Serialize};

use crate::error::ImageSourceError;

/// Image formats every supported provider accepts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[non_exhaustive]
pub enum ImageMediaType {
    #[serde(rename = "image/png")]
    Png,
    #[serde(rename = "image/jpeg")]
    Jpeg,
    #[serde(rename = "image/gif")]
    Gif,
    #[serde(rename = "image/webp")]
    Webp,
}

impl ImageMediaType {
    /// The MIME type, for example `image/png`.
    #[must_use]
    pub const fn as_mime(self) -> &'static str {
        match self {
            Self::Png => "image/png",
            Self::Jpeg => "image/jpeg",
            Self::Gif => "image/gif",
            Self::Webp => "image/webp",
        }
    }
}

impl FromStr for ImageMediaType {
    type Err = ImageSourceError;

    /// Parse a MIME type. Matching ignores ASCII case and accepts
    /// `image/jpg` for JPEG.
    fn from_str(mime: &str) -> Result<Self, Self::Err> {
        match mime.trim().to_ascii_lowercase().as_str() {
            "image/png" => Ok(Self::Png),
            "image/jpeg" | "image/jpg" => Ok(Self::Jpeg),
            "image/gif" => Ok(Self::Gif),
            "image/webp" => Ok(Self::Webp),
            _ => Err(ImageSourceError::UnsupportedMediaType {
                media_type: mime.to_owned(),
            }),
        }
    }
}

impl fmt::Display for ImageMediaType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_mime())
    }
}

/// Validated standard base64 (RFC 4648, padded) image data.
///
/// The encoded text sits behind an `Arc`, so cloning a message history does
/// not copy image bytes.
#[derive(Clone, PartialEq, Eq, Hash)]
pub struct Base64Data {
    encoded: Arc<str>,
    decoded_len: usize,
}

impl Base64Data {
    /// Validate base64 text. Rejects empty input and anything that is not
    /// standard padded base64.
    pub fn new(encoded: impl Into<String>) -> Result<Self, ImageSourceError> {
        let encoded = encoded.into();
        if encoded.is_empty() {
            return Err(ImageSourceError::EmptyData);
        }
        let decoded = STANDARD
            .decode(&encoded)
            .map_err(|e| ImageSourceError::InvalidBase64 {
                reason: e.to_string(),
            })?;
        Ok(Self {
            encoded: Arc::from(encoded),
            decoded_len: decoded.len(),
        })
    }

    /// Encode raw image bytes. Rejects empty input.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, ImageSourceError> {
        if bytes.is_empty() {
            return Err(ImageSourceError::EmptyData);
        }
        Ok(Self {
            encoded: Arc::from(STANDARD.encode(bytes)),
            decoded_len: bytes.len(),
        })
    }

    /// The base64 text.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.encoded
    }

    /// Size of the decoded image in bytes.
    #[must_use]
    pub const fn decoded_len(&self) -> usize {
        self.decoded_len
    }

    /// Decode to raw image bytes.
    #[must_use]
    pub fn decode(&self) -> Vec<u8> {
        #[allow(
            clippy::expect_used,
            reason = "both constructors guarantee the text is valid base64"
        )]
        STANDARD
            .decode(self.encoded.as_bytes())
            .expect("Base64Data holds validated base64")
    }
}

impl fmt::Debug for Base64Data {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Base64Data({} bytes)", self.decoded_len)
    }
}

impl Serialize for Base64Data {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(&self.encoded)
    }
}

impl<'de> Deserialize<'de> for Base64Data {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let encoded = String::deserialize(deserializer)?;
        Self::new(encoded).map_err(serde::de::Error::custom)
    }
}

/// Validated `http` or `https` image URL.
///
/// `data:` URLs are rejected: inline data belongs in [`Base64Data`], where it
/// is validated and kept out of logs. The URL is kept exactly as given, so a
/// signed URL reaches the provider unchanged.
#[derive(Clone, PartialEq, Eq, Hash)]
pub struct ImageUrl {
    url: Arc<str>,
    host: Arc<str>,
}

impl ImageUrl {
    /// Validate a URL. Rejects whitespace and control characters, anything
    /// that does not parse, and schemes other than `http` and `https`.
    pub fn new(url: impl AsRef<str>) -> Result<Self, ImageSourceError> {
        let url = url.as_ref();
        if url.chars().any(|c| c.is_whitespace() || c.is_control()) {
            return Err(ImageSourceError::InvalidUrl {
                reason: "contains whitespace or control characters".to_owned(),
            });
        }
        let parsed = url::Url::parse(url).map_err(|e| ImageSourceError::InvalidUrl {
            reason: e.to_string(),
        })?;
        if !matches!(parsed.scheme(), "http" | "https") {
            return Err(ImageSourceError::UnsupportedUrlScheme {
                scheme: parsed.scheme().to_owned(),
            });
        }
        let host = parsed
            .host_str()
            .ok_or_else(|| ImageSourceError::InvalidUrl {
                reason: "missing host".to_owned(),
            })?;
        Ok(Self {
            url: Arc::from(url),
            host: Arc::from(host),
        })
    }

    /// The full URL as given, including any query string.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.url
    }

    /// The URL's host. This is the only part that is safe to log, because a
    /// query string can hold signed credentials.
    #[must_use]
    pub fn host(&self) -> &str {
        &self.host
    }
}

impl fmt::Debug for ImageUrl {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "ImageUrl({})", self.host())
    }
}

impl Serialize for ImageUrl {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(self.as_str())
    }
}

impl<'de> Deserialize<'de> for ImageUrl {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let url = String::deserialize(deserializer)?;
        Self::new(url).map_err(serde::de::Error::custom)
    }
}

/// Where an image comes from.
///
/// `Display` gives a description that is safe to log or show to a model in
/// place of the image: `image/png, 1024 bytes` or `image at example.com`.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
#[non_exhaustive]
pub enum ImageSource {
    /// Inline image data.
    Base64 {
        media_type: ImageMediaType,
        data: Base64Data,
    },
    /// An image the provider fetches itself. The library never fetches it.
    Url { url: ImageUrl },
}

impl ImageSource {
    /// Inline image from base64 text.
    pub fn base64(
        media_type: ImageMediaType,
        encoded: impl Into<String>,
    ) -> Result<Self, ImageSourceError> {
        Ok(Self::Base64 {
            media_type,
            data: Base64Data::new(encoded)?,
        })
    }

    /// Inline image from raw bytes.
    pub fn from_bytes(media_type: ImageMediaType, bytes: &[u8]) -> Result<Self, ImageSourceError> {
        Ok(Self::Base64 {
            media_type,
            data: Base64Data::from_bytes(bytes)?,
        })
    }

    /// Image referenced by an `http` or `https` URL.
    pub fn url(url: impl AsRef<str>) -> Result<Self, ImageSourceError> {
        Ok(Self::Url {
            url: ImageUrl::new(url)?,
        })
    }

    /// The image as a single URL string: the URL itself, or a `data:` URL
    /// for inline data. This is the form OpenAI-style wire formats take.
    pub(crate) fn to_url_string(&self) -> String {
        match self {
            Self::Base64 { media_type, data } => {
                format!("data:{media_type};base64,{}", data.as_str())
            }
            Self::Url { url } => url.as_str().to_owned(),
        }
    }
}

impl fmt::Display for ImageSource {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Base64 { media_type, data } => {
                write!(f, "{media_type}, {} bytes", data.decoded_len())
            }
            Self::Url { url } => write!(f, "image at {}", url.host()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // "hello" in standard base64.
    const HELLO: &str = "aGVsbG8=";

    #[test]
    fn base64_data_round_trips_and_reports_length() {
        let data = Base64Data::new(HELLO).unwrap();
        assert_eq!(data.as_str(), HELLO);
        assert_eq!(data.decoded_len(), 5);
        assert_eq!(data.decode(), b"hello");
        assert_eq!(Base64Data::from_bytes(b"hello").unwrap(), data);
    }

    #[test]
    fn base64_data_rejects_empty_and_malformed() {
        assert_eq!(Base64Data::new(""), Err(ImageSourceError::EmptyData));
        assert_eq!(
            Base64Data::from_bytes(b""),
            Err(ImageSourceError::EmptyData)
        );
        for bad in ["not base64!", "aGVsbG8", "aGVs\nbG8=", "aGVsbG8-"] {
            assert!(
                matches!(
                    Base64Data::new(bad),
                    Err(ImageSourceError::InvalidBase64 { .. })
                ),
                "{bad:?} should be rejected"
            );
        }
    }

    #[test]
    fn image_url_accepts_only_http_and_https() {
        ImageUrl::new("https://example.com/a.png").unwrap();
        ImageUrl::new("http://example.com/a.png").unwrap();
        for (url, scheme) in [
            ("data:image/png;base64,aGVsbG8=", "data"),
            ("file:///etc/passwd", "file"),
            ("ftp://example.com/a.png", "ftp"),
        ] {
            assert_eq!(
                ImageUrl::new(url),
                Err(ImageSourceError::UnsupportedUrlScheme {
                    scheme: scheme.to_owned()
                })
            );
        }
        for bad in [
            "not a url",
            "https://example.com/a b.png",
            " https://example.com/",
        ] {
            assert!(
                matches!(ImageUrl::new(bad), Err(ImageSourceError::InvalidUrl { .. })),
                "{bad:?} should be rejected"
            );
        }
    }

    #[test]
    fn image_url_is_kept_verbatim_and_logs_only_the_host() {
        let raw = "https://user:pass@Example.com:8443/a/../b.png?sig=a%20b";
        let url = ImageUrl::new(raw).unwrap();
        assert_eq!(url.as_str(), raw);
        assert_eq!(url.host(), "example.com");
        assert_eq!(format!("{url:?}"), "ImageUrl(example.com)");
    }

    #[test]
    fn media_type_parses_mime_strings() {
        assert_eq!("image/png".parse(), Ok(ImageMediaType::Png));
        assert_eq!("IMAGE/JPEG".parse(), Ok(ImageMediaType::Jpeg));
        assert_eq!("image/jpg".parse(), Ok(ImageMediaType::Jpeg));
        assert_eq!(
            "image/svg+xml".parse::<ImageMediaType>(),
            Err(ImageSourceError::UnsupportedMediaType {
                media_type: "image/svg+xml".to_owned()
            })
        );
    }

    #[test]
    fn debug_and_display_hide_payloads() {
        let inline = ImageSource::base64(ImageMediaType::Png, HELLO).unwrap();
        let debug = format!("{inline:?}");
        assert!(!debug.contains(HELLO), "{debug}");
        assert!(debug.contains("5 bytes"), "{debug}");
        assert_eq!(inline.to_string(), "image/png, 5 bytes");

        let remote = ImageSource::url("https://example.com/a.png?sig=SECRET").unwrap();
        let debug = format!("{remote:?}");
        assert!(!debug.contains("SECRET"), "{debug}");
        assert!(!debug.contains("a.png"), "{debug}");
        assert_eq!(remote.to_string(), "image at example.com");
    }

    #[test]
    fn source_serde_shape_and_round_trip() {
        let inline = ImageSource::base64(ImageMediaType::Jpeg, HELLO).unwrap();
        let json = serde_json::to_value(&inline).unwrap();
        assert_eq!(
            json,
            serde_json::json!({"type": "base64", "media_type": "image/jpeg", "data": HELLO})
        );
        assert_eq!(serde_json::from_value::<ImageSource>(json).unwrap(), inline);

        let remote = ImageSource::url("https://example.com/a.png?sig=1").unwrap();
        let json = serde_json::to_value(&remote).unwrap();
        assert_eq!(
            json,
            serde_json::json!({"type": "url", "url": "https://example.com/a.png?sig=1"})
        );
        assert_eq!(serde_json::from_value::<ImageSource>(json).unwrap(), remote);
    }

    #[test]
    fn deserialization_runs_the_validating_constructors() {
        for bad in [
            serde_json::json!({"type": "base64", "media_type": "image/png", "data": "!!!"}),
            serde_json::json!({"type": "base64", "media_type": "image/png", "data": ""}),
            serde_json::json!({"type": "base64", "media_type": "image/bmp", "data": HELLO}),
            serde_json::json!({"type": "url", "url": "data:image/png;base64,aGVsbG8="}),
            serde_json::json!({"type": "url", "url": "file:///etc/passwd"}),
        ] {
            serde_json::from_value::<ImageSource>(bad).unwrap_err();
        }
    }
}
