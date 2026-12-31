//! Shared streaming infrastructure for all providers.
//!
//! [`buffered_sse_stream`] encapsulates the common pattern used by
//! Anthropic and OpenRouter providers: `futures::stream::unfold` over an
//! `EventSource` with a `VecDeque` buffer, cancellation-aware `tokio::select!`,
//! and drain-before-fetch ordering.
//!
//! [`buffered_sdk_stream`] provides the equivalent for SDK-based providers
//! (OpenAI, Ollama) that yield items from a `futures::Stream`.

use std::collections::VecDeque;

use futures::{Stream, StreamExt as _};
use reqwest_eventsource::{Error as EventSourceError, Event, EventSource};
use tokio_util::sync::CancellationToken;

use crate::error::{StreamError, StreamErrorKind};
use crate::streaming::StreamEvent;

/// Create a cancellation-aware buffered stream from an SSE `EventSource`.
///
/// This handles the common pattern shared by Anthropic and OpenRouter:
/// - `VecDeque` drain on each poll (multi-event SSE messages)
/// - `tokio::select! { biased; }` with cancellation
/// - `Event::Open` is skipped
/// - A `done_message` check for provider-specific termination (e.g. `"[DONE]"`)
///
/// `parse_fn` receives the SSE `data` string and mutable state, returning:
/// - `Some(Ok(events))` — parsed events to emit
/// - `Some(Err(e))` — stream error to emit
/// - `None` — skip this SSE message (continue polling)
///
/// `stream_end_is_clean` selects how a source close is reported. When true,
/// `on_end` runs and the stream completes; when false, the close becomes a
/// `ConnectionLost` error. A provider done marker always runs `on_end`.
///
/// `on_end` returns the final events to emit before the stream terminates.
/// It is not called after a parse or transport error, cancellation, or an
/// earlier end.
pub fn buffered_sse_stream<State, F, D>(
    event_source: EventSource,
    cancellation: CancellationToken,
    initial_state: State,
    done_message: Option<&'static str>,
    stream_end_is_clean: bool,
    parse_fn: F,
    on_end: D,
) -> impl Stream<Item = Result<StreamEvent, StreamError>>
where
    State: Send + 'static,
    F: Fn(&str, &mut State) -> Option<Result<Vec<StreamEvent>, StreamError>> + Send + 'static,
    D: Fn(&State) -> Vec<Result<StreamEvent, StreamError>> + Send + 'static,
{
    struct SseState<S> {
        event_source: EventSource,
        cancellation: CancellationToken,
        state: S,
        pending: VecDeque<Result<StreamEvent, StreamError>>,
        done_msg: Option<&'static str>,
        ended: bool,
    }

    let sse = SseState {
        event_source,
        cancellation,
        state: initial_state,
        pending: VecDeque::new(),
        done_msg: done_message,
        ended: false,
    };

    futures::stream::unfold(
        (sse, parse_fn, on_end),
        move |(mut s, parse, end)| async move {
            loop {
                if s.cancellation.is_cancelled() {
                    return None;
                }
                // Drain buffered events first
                if let Some(event) = s.pending.pop_front() {
                    return Some((event, (s, parse, end)));
                }
                if s.ended {
                    return None;
                }

                tokio::select! {
                    biased;

                    _ = s.cancellation.cancelled() => {
                        return None;
                    }

                    event = s.event_source.next() => {
                        match event {
                            Some(Ok(Event::Open)) => continue,
                            Some(Ok(Event::Message(msg))) => {
                                // Check for provider-specific done marker
                                if let Some(done_str) = s.done_msg {
                                    if msg.data == done_str {
                                        s.ended = true;
                                        s.pending.extend(end(&s.state));
                                        continue;
                                    }
                                }

                                match parse(&msg.data, &mut s.state) {
                                    Some(Ok(events)) => {
                                        if events.is_empty() {
                                            continue;
                                        }
                                        s.pending.extend(events.into_iter().map(Ok));
                                    }
                                    Some(Err(e)) => {
                                        s.ended = true;
                                        s.pending.push_back(Err(e));
                                    }
                                    None => continue,
                                }
                            }
                            Some(Err(EventSourceError::StreamEnded)) => {
                                s.ended = true;
                                if stream_end_is_clean {
                                    s.pending.extend(end(&s.state));
                                } else {
                                    let err = StreamError::ConnectionLost {
                                        kind: StreamErrorKind::ConnectionDropped,
                                        message: EventSourceError::StreamEnded.to_string(),
                                    };
                                    s.pending.push_back(Err(err));
                                }
                            }
                            Some(Err(EventSourceError::InvalidStatusCode(status, response))) => {
                                s.ended = true;
                                // The body says why the request was refused.
                                let body = tokio::select! {
                                    biased;
                                    _ = s.cancellation.cancelled() => return None,
                                    body = read_error_body(response) => body,
                                };
                                let err = StreamError::ConnectionLost {
                                    kind: StreamErrorKind::ConnectionDropped,
                                    message: status_error_message(status, &body),
                                };
                                s.pending.push_back(Err(err));
                            }
                            Some(Err(e)) => {
                                s.ended = true;
                                let err = StreamError::ConnectionLost {
                                    kind: StreamErrorKind::ConnectionDropped,
                                    message: e.to_string(),
                                };
                                s.pending.push_back(Err(err));
                            }
                            None => {
                                s.ended = true;
                                if stream_end_is_clean {
                                    s.pending.extend(end(&s.state));
                                }
                            }
                        }
                    }
                }
            }
        },
    )
}

/// Longest error body kept in a status error message, in characters.
const MAX_ERROR_BODY_CHARS: usize = 2000;

/// Most bytes read from an error response body. Enough for
/// [`MAX_ERROR_BODY_CHARS`] characters of any script.
const MAX_ERROR_BODY_BYTES: usize = MAX_ERROR_BODY_CHARS * 4;

/// Longest wait for an error response body.
const ERROR_BODY_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(10);

/// Read the start of an error response body: at most
/// [`MAX_ERROR_BODY_BYTES`], for at most [`ERROR_BODY_TIMEOUT`]. A read error
/// or the timeout ends the read and keeps what has arrived.
async fn read_error_body(mut response: reqwest::Response) -> String {
    let mut bytes = Vec::new();
    let read = async {
        while bytes.len() < MAX_ERROR_BODY_BYTES {
            match response.chunk().await {
                Ok(Some(chunk)) => {
                    let room = MAX_ERROR_BODY_BYTES - bytes.len();
                    bytes.extend(chunk.iter().take(room));
                }
                Ok(None) | Err(_) => break,
            }
        }
    };
    let _timed_out = tokio::time::timeout(ERROR_BODY_TIMEOUT, read).await;
    String::from_utf8_lossy(&bytes).into_owned()
}

/// Cut every `http` or `https` URL in `text` down to its scheme and host,
/// and drop inline image payloads (`data:image/...` URLs and JSON base64
/// `"data"` fields).
///
/// A provider can echo a request's image URL or base64 payload in its error,
/// and the path or query of a URL can carry a credential. This matches what
/// [`ImageSource`](crate::types::ImageSource) shows of an image.
///
/// The text is usually JSON, so a URL may be written with `\/` for `/` and
/// `\u0026` for `&`. A backslash therefore does not end a URL; only
/// whitespace, a quote or an angle bracket does. That can swallow a little
/// text after the URL, which is the safe direction.
fn redact_error_body(text: &str) -> String {
    let lowercase = text.to_ascii_lowercase();
    let mentions_inline_image = lowercase.contains("base64")
        || lowercase.contains("image/")
        || lowercase.contains("image\\/")
        || lowercase.contains("image\\\\/");
    let after_urls = redact_urls(text);
    let after_data = redact_base64_data_fields(&after_urls, mentions_inline_image);
    redact_long_base64_runs(&after_data)
}

fn redact_urls(text: &str) -> String {
    const ENDS_URL: &[char] = &['"', '\'', '<', '>', '`'];
    const STARTS_URL: &[&str] = &[
        "https://",
        "http://",
        "https:\\/\\/",
        "http:\\/\\/",
        "https:\\\\/\\\\/",
        "http:\\\\/\\\\/",
        "data:image/",
        "data:image\\/",
        "data:image\\\\/",
    ];
    // ASCII lowercasing keeps byte offsets, so the two strings split alike.
    let lowercase = text.to_ascii_lowercase();
    let mut redacted = String::with_capacity(text.len());
    let (mut rest, mut lowercase_rest) = (text, lowercase.as_str());
    while let Some(start) = STARTS_URL
        .iter()
        .filter_map(|scheme| lowercase_rest.find(scheme))
        .min()
    {
        let (Some((before, from_url)), Some((_, lowercase_from_url))) = (
            rest.split_at_checked(start),
            lowercase_rest.split_at_checked(start),
        ) else {
            break;
        };
        let length = from_url
            .find(|c: char| c.is_whitespace() || ENDS_URL.contains(&c))
            .unwrap_or(from_url.len());
        let (Some((found, after)), Some((_, lowercase_after))) = (
            from_url.split_at_checked(length),
            lowercase_from_url.split_at_checked(length),
        ) else {
            break;
        };
        redacted.push_str(before);
        if lowercase_from_url.starts_with("data:") {
            redacted.push_str("[redacted image data]");
        } else {
            let normalized = found.replace("\\\\/", "/").replace("\\/", "/");
            let host = url::Url::parse(&normalized).ok().and_then(|url| {
                url.host_str()
                    .map(|host| format!("{}://{host}", url.scheme()))
            });
            match host {
                Some(host) => {
                    redacted.push_str(&host);
                    redacted.push_str("/[redacted]");
                }
                None => redacted.push_str("[redacted url]"),
            }
        }
        (rest, lowercase_rest) = (after, lowercase_after);
    }
    redacted.push_str(rest);
    redacted
}

/// Return whether `value` looks like an inline RFC 4648 base64 payload.
///
/// Uses the strict standard base64 alphabet (no `_` or `-`, so error codes
/// like `context_length_exceeded` never match), allows JSON-escaped solidi
/// (`\/` and `\\/`) and a trailing `\` or `\\` from an 8 KB read truncation,
/// and requires either `=` padding (length >= 8) or length >= 24.
fn looks_like_base64_payload(value: &str) -> bool {
    if value.is_empty() {
        return false;
    }
    let bytes = value.as_bytes();
    let mut i = 0;
    let mut decoded_chars = 0usize;
    while i < bytes.len() {
        match bytes[i] {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'+' | b'/' | b'=' => {
                decoded_chars += 1;
                i += 1;
            }
            b'\\' if bytes.get(i + 1) == Some(&b'/') => {
                decoded_chars += 1;
                i += 2;
            }
            b'\\' if bytes.get(i + 1) == Some(&b'\\') && bytes.get(i + 2) == Some(&b'/') => {
                decoded_chars += 1;
                i += 3;
            }
            // Truncation right inside a `\/` or `\\/` escape at end of input.
            b'\\' if i + 1 == bytes.len() => i += 1,
            b'\\' if bytes.get(i + 1) == Some(&b'\\') && i + 2 == bytes.len() => i += 2,
            _ => return false,
        }
    }
    (value.ends_with('=') && decoded_chars >= 8) || decoded_chars >= 24
}

/// Redact key-independent runs of 64+ standard base64 characters (catching
/// Python-style dicts, deeply escaped JSON strings, and bare base64 payloads
/// echoed in prose).
fn redact_long_base64_runs(text: &str) -> String {
    const MIN_BASE64_RUN_CHARS: usize = 64;
    let bytes = text.as_bytes();
    let mut out = String::with_capacity(text.len());
    let mut copied = 0usize;
    let mut i = 0usize;

    while i < bytes.len() {
        if !bytes[i].is_ascii_alphanumeric() && !matches!(bytes[i], b'+' | b'/') {
            i += 1;
            continue;
        }
        let start = i;
        let mut count = 0usize;
        let mut has_upper = false;
        let mut has_lower = false;
        let mut has_digit = false;
        let mut has_symbol = false;

        while i < bytes.len() {
            match bytes[i] {
                b'A'..=b'Z' => {
                    has_upper = true;
                    count += 1;
                    i += 1;
                }
                b'a'..=b'z' => {
                    has_lower = true;
                    count += 1;
                    i += 1;
                }
                b'0'..=b'9' => {
                    has_digit = true;
                    count += 1;
                    i += 1;
                }
                b'+' | b'/' | b'=' => {
                    has_symbol = true;
                    count += 1;
                    i += 1;
                }
                b'\\' if bytes.get(i + 1) == Some(&b'/') => {
                    has_symbol = true;
                    count += 1;
                    i += 2;
                }
                b'\\' if bytes.get(i + 1) == Some(&b'\\') && bytes.get(i + 2) == Some(&b'/') => {
                    has_symbol = true;
                    count += 1;
                    i += 3;
                }
                b'\\' if i + 1 == bytes.len() => i += 1,
                b'\\' if bytes.get(i + 1) == Some(&b'\\') && i + 2 == bytes.len() => i += 2,
                _ => break,
            }
        }

        let classes = usize::from(has_upper)
            + usize::from(has_lower)
            + usize::from(has_digit)
            + usize::from(has_symbol);
        if count >= MIN_BASE64_RUN_CHARS && classes >= 2 {
            if let Some(prefix) = text.get(copied..start) {
                out.push_str(prefix);
            }
            out.push_str("[redacted image data]");
            copied = i;
        }
    }

    if let Some(tail) = text.get(copied..) {
        out.push_str(tail);
    }
    out
}

/// Find the next `"data"` or escaped `\"data\"` JSON key in `lowercase`.
fn find_next_data_key(lowercase: &str) -> Option<(usize, bool)> {
    match (lowercase.find(r#"\"data\""#), lowercase.find(r#""data""#)) {
        (Some(escaped), Some(plain)) => {
            if escaped <= plain {
                Some((escaped, true))
            } else {
                Some((plain, false))
            }
        }
        (Some(escaped), None) => Some((escaped, true)),
        (None, Some(plain)) => Some((plain, false)),
        (None, None) => None,
    }
}

/// Byte offset of the closing quote for a JSON string value starting at
/// `value_start`, or `value_start.len()` when truncated mid-string.
fn find_json_string_end(value_start: &str, escaped_quotes: bool) -> usize {
    if escaped_quotes {
        let mut iter = value_start.char_indices().peekable();
        while let Some((idx, ch)) = iter.next() {
            if ch == '"' {
                return idx;
            }
            if ch == '\\' {
                if let Some(&(_, '"')) = iter.peek() {
                    return idx;
                }
                // Consume the escaped character (e.g. `\\` or `\/`).
                let _ = iter.next();
            }
        }
        return value_start.len();
    }

    let mut iter = value_start.char_indices();
    while let Some((idx, ch)) = iter.next() {
        if ch == '\\' {
            let _ = iter.next();
            continue;
        }
        if ch == '"' {
            return idx;
        }
    }
    value_start.len()
}

/// Replace string values of JSON `"data"` (and escaped `\"data\"`) fields with
/// `[redacted image data]` when the body mentions inline image/base64 content
/// or the value itself looks like base64 (covering sorted JSON truncated
/// before sibling `"media_type"`/`"type"` keys appear).
fn redact_base64_data_fields(text: &str, mentions_inline_image: bool) -> String {
    let lowercase = text.to_ascii_lowercase();
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    let mut lowercase_rest = lowercase.as_str();

    while let Some((key_start, escaped)) = find_next_data_key(lowercase_rest) {
        let key_len = if escaped {
            r#"\"data\""#.len()
        } else {
            r#""data""#.len()
        };
        let (Some((before, from_key)), Some((_, lower_from_key))) = (
            rest.split_at_checked(key_start),
            lowercase_rest.split_at_checked(key_start),
        ) else {
            break;
        };
        let (Some((key, after_key)), Some((_, lower_after_key))) = (
            from_key.split_at_checked(key_len),
            lower_from_key.split_at_checked(key_len),
        ) else {
            break;
        };

        out.push_str(before);
        out.push_str(key);

        let trimmed_ws = after_key.trim_start();
        let ws_before_colon = after_key.len() - trimmed_ws.len();
        let Some(after_colon) = trimmed_ws.strip_prefix(':') else {
            rest = after_key;
            lowercase_rest = lower_after_key;
            continue;
        };
        let trimmed_after_colon = after_colon.trim_start();
        let ws_after_colon = after_colon.len() - trimmed_after_colon.len();
        let open_quote = if escaped { r#"\""# } else { "\"" };
        let Some(value_start) = trimmed_after_colon.strip_prefix(open_quote) else {
            rest = after_key;
            lowercase_rest = lower_after_key;
            continue;
        };

        let prefix_len = ws_before_colon + 1 + ws_after_colon + open_quote.len();
        let (Some((between, _)), Some((_, lower_value_start))) = (
            after_key.split_at_checked(prefix_len),
            lower_after_key.split_at_checked(prefix_len),
        ) else {
            break;
        };
        out.push_str(between);

        let value_len = find_json_string_end(value_start, escaped);
        let (Some((value, after_value)), Some((_, lower_after_value))) = (
            value_start.split_at_checked(value_len),
            lower_value_start.split_at_checked(value_len),
        ) else {
            break;
        };
        let redact_for_image_context =
            mentions_inline_image && !value.is_empty() && !value.chars().any(char::is_whitespace);
        if redact_for_image_context || looks_like_base64_payload(value) {
            out.push_str("[redacted image data]");
        } else {
            out.push_str(value);
        }
        rest = after_value;
        lowercase_rest = lower_after_value;
    }

    out.push_str(rest);
    out
}

/// Message for a non-success HTTP status, with the response body appended
/// when there is one. URLs in the body are cut down to their host and inline
/// image data is redacted. The wording before the body is
/// `reqwest_eventsource`'s.
fn status_error_message(status: reqwest::StatusCode, body: &str) -> String {
    let body = redact_error_body(body.trim());
    let body = body.as_str();
    if body.is_empty() {
        return format!("Invalid status code: {status}");
    }
    let mut kept: String = body.chars().take(MAX_ERROR_BODY_CHARS).collect();
    if kept.len() < body.len() {
        kept.push_str("...");
    }
    format!("Invalid status code: {status}: {kept}")
}

/// Create a cancellation-aware buffered stream from a `futures::Stream`.
///
/// This handles the common pattern shared by OpenAI and Ollama SDK providers:
/// - `VecDeque` drain on each poll (multi-event chunks)
/// - `tokio::select! { biased; }` with cancellation
/// - Skips chunks where `parse_fn` returns empty vec (continues polling)
/// - `on_end` callback when the inner stream terminates
///
/// `parse_fn` receives an item from the inner stream and mutable state,
/// returning a `Vec` of events to emit (may be empty to skip).
///
/// `on_end` is called when the inner stream yields `None`. Return an optional
/// final event (typically `Completed`) to emit before the stream terminates.
pub fn buffered_sdk_stream<Inner, Item, State, F, E>(
    inner: Inner,
    cancellation: CancellationToken,
    initial_state: State,
    parse_fn: F,
    on_end: E,
) -> impl Stream<Item = Result<StreamEvent, StreamError>>
where
    Inner: Stream<Item = Item> + Send + Unpin + 'static,
    State: Send + 'static,
    F: Fn(Item, &mut State) -> Vec<Result<StreamEvent, StreamError>> + Send + 'static,
    E: Fn(&State) -> Option<Result<StreamEvent, StreamError>> + Send + 'static,
{
    struct SdkState<S, I> {
        inner: I,
        cancellation: CancellationToken,
        state: S,
        pending: VecDeque<Result<StreamEvent, StreamError>>,
        ended: bool,
    }

    let sdk = SdkState {
        inner,
        cancellation,
        state: initial_state,
        pending: VecDeque::new(),
        ended: false,
    };

    futures::stream::unfold((sdk, parse_fn, on_end), |(mut s, parse, end)| async move {
        // Drain buffered events first
        if let Some(event) = s.pending.pop_front() {
            return Some((event, (s, parse, end)));
        }

        loop {
            if s.cancellation.is_cancelled() {
                return None;
            }

            tokio::select! {
                biased;

                _ = s.cancellation.cancelled() => {
                    return None;
                }

                item = s.inner.next() => {
                    match item {
                        Some(raw) => {
                            let events = parse(raw, &mut s.state);
                            if events.is_empty() {
                                continue;
                            }
                            let mut iter = events.into_iter();
                            if let Some(first) = iter.next() {
                                for remaining in iter {
                                    s.pending.push_back(remaining);
                                }
                                return Some((first, (s, parse, end)));
                            }
                        }
                        None => {
                            if s.ended {
                                return None;
                            }
                            s.ended = true;
                            return end(&s.state).map(|evt| (evt, (s, parse, end)));
                        }
                    }
                }
            }
        }
    })
}

/// Create a cancellation-aware buffered stream with several final events.
///
/// This is [`buffered_sdk_stream`] with `end_events` allowed to return more
/// than one event on a clean end. After a parse error or cancellation,
/// `end_events` is never called, so neither can produce a successful terminal
/// sequence.
pub fn buffered_sdk_stream_with_final<Inner, Item, State, F, E>(
    inner: Inner,
    cancellation: CancellationToken,
    initial_state: State,
    parse_fn: F,
    end_events: E,
) -> impl Stream<Item = Result<StreamEvent, StreamError>>
where
    Inner: Stream<Item = Item> + Send + Unpin + 'static,
    State: Send + 'static,
    F: Fn(Item, &mut State) -> Vec<Result<StreamEvent, StreamError>> + Send + 'static,
    E: Fn(&State) -> Vec<Result<StreamEvent, StreamError>> + Send + 'static,
{
    struct SdkState<S, I> {
        inner: I,
        cancellation: CancellationToken,
        state: S,
        pending: VecDeque<Result<StreamEvent, StreamError>>,
        ended: bool,
        failed: bool,
    }

    let sdk = SdkState {
        inner,
        cancellation,
        state: initial_state,
        pending: VecDeque::new(),
        ended: false,
        failed: false,
    };

    futures::stream::unfold(
        (sdk, parse_fn, end_events),
        |(mut s, parse, end)| async move {
            loop {
                // Drain buffered events first.
                if let Some(event) = s.pending.pop_front() {
                    return Some((event, (s, parse, end)));
                }
                if s.ended {
                    return None;
                }
                if s.cancellation.is_cancelled() {
                    return None;
                }

                tokio::select! {
                    biased;

                    _ = s.cancellation.cancelled() => {
                        return None;
                    }

                    item = s.inner.next() => {
                        match item {
                            Some(raw) => {
                                let events = parse(raw, &mut s.state);
                                if events.iter().any(Result::is_err) {
                                    s.failed = true;
                                }
                                if events.is_empty() {
                                    continue;
                                }
                                s.pending.extend(events);
                            }
                            None => {
                                s.ended = true;
                                if s.failed {
                                    return None;
                                }
                                s.pending.extend(end(&s.state));
                            }
                        }
                    }
                }
            }
        },
    )
}

#[cfg(test)]
mod error_body_tests {
    use super::*;

    #[test]
    fn urls_in_an_error_body_keep_only_scheme_and_host() {
        let body = r#"{"message":"Unable to download https://user:pw@bucket.example.com/a/b.png?X-Amz-Signature=SECRET, see HTTP://docs.example.com"}"#;
        let message = status_error_message(reqwest::StatusCode::BAD_REQUEST, body);

        assert!(
            message.contains("https://bucket.example.com/[redacted] see"),
            "{message}"
        );
        assert!(
            message.contains("http://docs.example.com/[redacted]\"}"),
            "{message}"
        );
        for secret in ["SECRET", "user:pw", "/a/b.png"] {
            assert!(!message.contains(secret), "{message}");
        }
    }

    #[test]
    fn json_escaped_urls_and_inline_image_data_are_redacted() {
        let ampersand = r#"{"message":"no https://b.example.com/a.png?X-Amz-Algorithm=A\u0026X-Amz-Signature=SECRET"}"#;
        let solidus =
            r#"{"message":"no https:\/\/b.example.com\/a.png?X-Amz-Signature=SECRET here"}"#;
        let inline = r#"{"url":"data:image/png;base64,SECRETDATA"}"#;
        let escaped_inline = r#"{"url":"data:image\/png;base64,SECRETDATA"}"#;

        assert_eq!(
            redact_error_body(ampersand),
            r#"{"message":"no https://b.example.com/[redacted]"}"#
        );
        assert_eq!(
            redact_error_body(solidus),
            r#"{"message":"no https://b.example.com/[redacted] here"}"#
        );
        assert_eq!(
            redact_error_body(inline),
            r#"{"url":"[redacted image data]"}"#
        );
        assert_eq!(
            redact_error_body(escaped_inline),
            r#"{"url":"[redacted image data]"}"#
        );
    }

    #[test]
    fn native_anthropic_base64_image_payload_is_redacted_while_preserving_diagnostics() {
        let native = r#"{"type":"error","error":{"type":"invalid_request_error","message":"prompt is too long","source":{"type":"base64","media_type":"image/png","data":"U0VOU0lORUw="}}}"#;
        let escaped = r#"{"type":"error","error":{"message":"prompt is too long: {\"source\":{\"type\":\"base64\",\"media_type\":\"image\\/png\",\"data\":\"U0VOU0lORUw=\"}}"}}"#;
        let truncated =
            r#"{"source":{"type":"base64","media_type":"image/png","data":"U0VOU0lORUw"#;

        for (case, input) in [
            ("native", native),
            ("escaped", escaped),
            ("truncated", truncated),
        ] {
            let msg = status_error_message(reqwest::StatusCode::BAD_REQUEST, input);
            assert!(
                !msg.contains("U0VOU0lORUw"),
                "{case}: sentinel leaked into {msg}"
            );
            assert!(msg.contains("400 Bad Request"), "{case}: {msg}");
            assert!(msg.contains("[redacted image data]"), "{case}: {msg}");
        }

        let native_msg = status_error_message(reqwest::StatusCode::BAD_REQUEST, native);
        assert!(
            crate::error::is_context_window_message(&native_msg),
            "context-overflow classification must survive redaction: {native_msg}"
        );
    }

    #[test]
    fn truncated_sorted_json_field_only_and_double_escaped_payloads_are_redacted() {
        // Sorted JSON truncated inside `"data"` before `"media_type"` or `"type"` appear.
        let truncated_sorted = format!(r#"{{"source":{{"data":"U0VOU0lORUw{}"#, "A".repeat(4000));
        let msg = status_error_message(reqwest::StatusCode::BAD_REQUEST, &truncated_sorted);
        assert!(!msg.contains("U0VOU0lORUw"), "{msg}");
        assert!(msg.contains("[redacted image data]"), "{msg}");

        // Field-only echo with no sibling `"base64"` or `"image/"`.
        let field_only = r#"{"error":{"message":"invalid source.data","data":"U0VOU0lORUw="}}"#;
        let msg = status_error_message(reqwest::StatusCode::BAD_REQUEST, field_only);
        assert!(!msg.contains("U0VOU0lORUw"), "{msg}");
        assert!(msg.contains("[redacted image data]"), "{msg}");

        // Double-escaped JSON strings inside `"message"` for both data URLs and HTTPS URLs.
        let double_escaped_data =
            r#"{"message":"bad: {\"url\":\"data:image\\/png;base64,SECRETDATA\"}"}"#;
        let msg = status_error_message(reqwest::StatusCode::BAD_REQUEST, double_escaped_data);
        assert!(!msg.contains("SECRETDATA"), "{msg}");
        assert!(msg.contains("[redacted image data]"), "{msg}");

        let double_escaped_https = r#"{"message":"bad: {\"url\":\"https:\\/\\/user:pw@img.example.com\\/a.png?sig=SECRET\"}"}"#;
        let msg = status_error_message(reqwest::StatusCode::BAD_REQUEST, double_escaped_https);
        assert!(!msg.contains("SECRET") && !msg.contains("user:pw"), "{msg}");
        assert!(msg.contains("https://img.example.com/[redacted]"), "{msg}");

        // Plain prose inside `"data"` with no image markers stays readable.
        let prose_data =
            r#"{"error":{"message":"prompt is too long","data":"unexpected token in body"}}"#;
        let msg = status_error_message(reqwest::StatusCode::BAD_REQUEST, prose_data);
        assert!(msg.contains("unexpected token in body"), "{msg}");

        // Diagnostic codes like `context_length_exceeded` in `"data"` are not
        // mistaken for base64, and prose in `"data"` survives even alongside image markers.
        let overflow_code =
            r#"{"error":{"message":"Bad request","data":"context_length_exceeded"}}"#;
        let msg = status_error_message(reqwest::StatusCode::BAD_REQUEST, overflow_code);
        assert!(
            crate::error::is_context_window_message(&msg),
            "overflow code in data field must not be redacted: {msg}"
        );
        let prose_with_image_marker =
            r#"{"error":{"media_type":"image/png","data":"prompt is too long"}}"#;
        let msg = status_error_message(reqwest::StatusCode::BAD_REQUEST, prose_with_image_marker);
        assert!(msg.contains("prompt is too long"), "{msg}");

        // Truncation right after a backslash inside `\/` still redacts.
        let trailing_slash = format!(r#"{{"source":{{"data":"U0VOU0lORUw{}\\"#, "A".repeat(40));
        let msg = status_error_message(reqwest::StatusCode::BAD_REQUEST, &trailing_slash);
        assert!(!msg.contains("U0VOU0lORUw"), "{msg}");
        assert!(msg.contains("[redacted image data]"), "{msg}");

        // Long base64 payloads in Python dicts, triple-escaped JSON, and prose are caught.
        let long_b64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==";
        for (label, body) in [
            (
                "python_dict",
                format!(
                    r#"{{"message":"input_value={{'type': 'base64', 'data': '{long_b64}'}}"}}"#
                ),
            ),
            (
                "triple_escaped",
                format!(r#"{{"message":"\\\"data\\\":\\\"{long_b64}\\\""}}"#),
            ),
            (
                "bare_prose",
                format!(r#"{{"message":"invalid base64: {long_b64}"}}"#),
            ),
        ] {
            let msg = status_error_message(reqwest::StatusCode::BAD_REQUEST, &body);
            assert!(!msg.contains("iVBORw0KGgo"), "{label}: leaked into {msg}");
            assert!(msg.contains("[redacted image data]"), "{label}: {msg}");
        }
    }

    #[test]
    fn text_without_urls_is_unchanged() {
        assert_eq!(
            redact_urls("credit balance is too low"),
            "credit balance is too low"
        );
        assert_eq!(redact_urls("https://"), "[redacted url]");
    }

    #[tokio::test]
    async fn a_large_error_body_is_read_only_up_to_the_cap() {
        let body = "x".repeat(MAX_ERROR_BODY_BYTES * 20);
        let url = test_support::serve_response("502 Bad Gateway", "text/plain", body).await;
        let response = reqwest::get(url).await.unwrap();

        assert_eq!(read_error_body(response).await.len(), MAX_ERROR_BODY_BYTES);
    }
}

#[cfg(test)]
pub(crate) mod test_support {
    use tokio::io::{AsyncBufReadExt as _, AsyncWriteExt as _, BufReader};
    use tokio::net::TcpListener;

    /// Serve one offline SSE response over loopback. Returns the endpoint URL.
    pub(crate) async fn serve_sse(body: String) -> String {
        serve_response("200 OK", "text/event-stream", body).await
    }

    /// Serve one offline HTTP response over loopback. Returns the endpoint URL.
    pub(crate) async fn serve_response(
        status: &'static str,
        content_type: &'static str,
        body: String,
    ) -> String {
        let listener = TcpListener::bind("127.0.0.1:0")
            .await
            .expect("fixture listener must bind");
        let address = listener
            .local_addr()
            .expect("fixture listener must have an address");
        tokio::spawn(async move {
            let (socket, _) = listener
                .accept()
                .await
                .expect("fixture must accept one connection");
            let (read_half, mut write_half) = socket.into_split();
            let mut reader = BufReader::new(read_half);
            loop {
                let mut line = String::new();
                if reader
                    .read_line(&mut line)
                    .await
                    .expect("fixture must read request headers")
                    == 0
                    || line == "\r\n"
                {
                    break;
                }
            }
            let head = format!(
                "HTTP/1.1 {status}\r\n\
                 Content-Type: {content_type}\r\n\
                 Content-Length: {}\r\n\
                 Connection: close\r\n\r\n",
                body.len()
            );
            write_half
                .write_all(head.as_bytes())
                .await
                .expect("fixture must write response headers");
            write_half
                .write_all(body.as_bytes())
                .await
                .expect("fixture must write the SSE response");
            write_half.flush().await.expect("fixture must flush");
        });
        format!("http://{address}/v1/chat/completions")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::streaming::{CompletionMetadata, ContentBlockType, StreamDelta};
    use crate::types::ContentBlock;

    #[tokio::test]
    async fn sdk_stream_emits_events_and_on_end() {
        let inner = futures::stream::iter(vec!["hello", "world"]);
        let cancel = CancellationToken::new();

        let stream = buffered_sdk_stream(
            inner,
            cancel,
            0u32,
            |item: &str, state: &mut u32| {
                *state += 1;
                vec![Ok(StreamEvent::Delta(StreamDelta::TextDelta {
                    text: item.to_owned(),
                }))]
            },
            |_state| {
                Some(Ok(StreamEvent::Completed {
                    metadata: CompletionMetadata::default(),
                }))
            },
        );

        let events: Vec<_> = stream.collect().await;
        assert_eq!(events.len(), 3);
        assert!(matches!(
            &events[0],
            Ok(StreamEvent::Delta(StreamDelta::TextDelta { text })) if text == "hello"
        ));
        assert!(matches!(
            &events[1],
            Ok(StreamEvent::Delta(StreamDelta::TextDelta { text })) if text == "world"
        ));
        assert!(matches!(&events[2], Ok(StreamEvent::Completed { .. })));
    }

    #[tokio::test]
    async fn sdk_stream_pre_cancelled_yields_nothing() {
        let inner = futures::stream::iter(vec!["hello"]);
        let cancel = CancellationToken::new();
        cancel.cancel();

        let stream = buffered_sdk_stream(
            inner,
            cancel,
            (),
            |item: &str, _: &mut ()| {
                vec![Ok(StreamEvent::Delta(StreamDelta::TextDelta {
                    text: item.to_owned(),
                }))]
            },
            |_| {
                Some(Ok(StreamEvent::Completed {
                    metadata: CompletionMetadata::default(),
                }))
            },
        );

        let events: Vec<_> = stream.collect().await;
        assert!(events.is_empty(), "cancelled stream should yield no events");
    }

    #[tokio::test]
    async fn sdk_stream_multi_event_buffering() {
        let inner = futures::stream::iter(vec!["chunk"]);
        let cancel = CancellationToken::new();

        let stream = buffered_sdk_stream(
            inner,
            cancel,
            (),
            |_item: &str, _: &mut ()| {
                vec![
                    Ok(StreamEvent::ContentBlockStart {
                        index: 0,
                        block_type: ContentBlockType::Text,
                    }),
                    Ok(StreamEvent::Delta(StreamDelta::TextDelta {
                        text: "hello".to_owned(),
                    })),
                    Ok(StreamEvent::ContentBlockStop { index: 0 }),
                ]
            },
            |_| None,
        );

        let events: Vec<_> = stream.collect().await;
        assert_eq!(events.len(), 3);
        assert!(matches!(
            &events[0],
            Ok(StreamEvent::ContentBlockStart { .. })
        ));
        assert!(matches!(&events[1], Ok(StreamEvent::Delta(..))));
        assert!(matches!(
            &events[2],
            Ok(StreamEvent::ContentBlockStop { .. })
        ));
    }

    #[tokio::test]
    async fn sdk_stream_on_end_none_yields_no_final_event() {
        let inner = futures::stream::iter(vec!["only"]);
        let cancel = CancellationToken::new();

        let stream = buffered_sdk_stream(
            inner,
            cancel,
            (),
            |item: &str, _: &mut ()| {
                vec![Ok(StreamEvent::Delta(StreamDelta::TextDelta {
                    text: item.to_owned(),
                }))]
            },
            |_| None, // No final event
        );

        let events: Vec<_> = stream.collect().await;
        assert_eq!(events.len(), 1); // Just the text delta, no Completed
    }

    #[tokio::test]
    async fn sdk_stream_terminates_after_on_end() {
        // Verifies the on_end infinite-poll bug is fixed:
        // collect() should return without needing .take().
        let inner = futures::stream::iter(vec!["a", "b"]);
        let cancel = CancellationToken::new();

        let stream = buffered_sdk_stream(
            inner,
            cancel,
            0u32,
            |item: &str, state: &mut u32| {
                *state += 1;
                vec![Ok(StreamEvent::Delta(StreamDelta::TextDelta {
                    text: item.to_owned(),
                }))]
            },
            |_state| {
                Some(Ok(StreamEvent::Completed {
                    metadata: CompletionMetadata {
                        model: None,
                        stop_reason: Some(crate::streaming::StopReason::EndTurn),
                        usage: None,
                    },
                }))
            },
        );

        // This would hang forever before the fix
        let events: Vec<_> = stream.collect().await;
        assert_eq!(events.len(), 3); // "a", "b", Completed
        assert!(matches!(&events[2], Ok(StreamEvent::Completed { .. })));
    }

    #[tokio::test]
    async fn sdk_stream_with_final_emits_multiple_end_events() {
        let inner = futures::stream::iter(vec!["chunk"]);
        let cancel = CancellationToken::new();

        let stream = buffered_sdk_stream_with_final(
            inner,
            cancel,
            (),
            |_item: &str, _: &mut ()| {
                vec![Ok(StreamEvent::Delta(StreamDelta::TextDelta {
                    text: "x".to_owned(),
                }))]
            },
            |_state| {
                vec![
                    Ok(StreamEvent::BlockComplete {
                        index: 0,
                        block: ContentBlock::Text {
                            text: "x".to_owned(),
                        },
                    }),
                    Ok(StreamEvent::Completed {
                        metadata: CompletionMetadata::default(),
                    }),
                ]
            },
        );

        let events: Vec<_> = stream.collect().await;
        assert_eq!(events.len(), 3, "delta, BlockComplete, and Completed");
        assert!(matches!(
            &events[1],
            Ok(StreamEvent::BlockComplete { index: 0, .. })
        ));
        assert!(matches!(&events[2], Ok(StreamEvent::Completed { .. })));
    }

    #[tokio::test]
    async fn sdk_stream_with_final_suppresses_end_after_error() {
        let inner = futures::stream::iter(vec!["chunk"]);
        let cancel = CancellationToken::new();

        let stream = buffered_sdk_stream_with_final(
            inner,
            cancel,
            (),
            |_item: &str, _: &mut ()| {
                vec![Err(StreamError::Deserialize {
                    message: "bad chunk".to_owned(),
                    raw_data: None,
                })]
            },
            |_state| {
                vec![Ok(StreamEvent::Completed {
                    metadata: CompletionMetadata::default(),
                })]
            },
        );

        let events: Vec<_> = stream.collect().await;
        assert_eq!(events.len(), 1, "no terminal event after an error");
        assert!(matches!(
            &events[0],
            Err(StreamError::Deserialize { message, .. }) if message == "bad chunk"
        ));
    }
}
