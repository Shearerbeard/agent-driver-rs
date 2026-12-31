# ADR-0009: Image Input in User Messages and Tool Results

**Status:** Proposed
**Date:** 2026-12-18
**Context tags:** [provider] [tool-system] [mcp] [types] [multimodal]

---

## Context

The library cannot send images to a model today, and it throws away images
that tools return.

- `ContentBlock::Image` and `ToolResultContent::Image` exist only as
  commented-out placeholders in `src/types/message.rs`.
- `ToolResult::Success` carries a `String`, so no tool can return anything but
  text.
- `extract_text_content` in `src/tool/mcp.rs` keeps `RawContent::Text` and
  silently drops every other MCP content kind. An MCP screenshot or chart tool
  therefore returns an empty string to the model.
- `ProviderCapabilities.vision` is set per provider but nothing reads it.

The library is a client only. It has no inbound HTTP surface, so images enter
through the Rust API (`Message`, `ContentBlock`) or come back from tools. Two
callers need this: applications that attach an image to a user turn, and agent
loops whose MCP tools return images.

### What each provider accepts

Checked against the pinned crates (`async-openai` 0.41.1, `ollama-rs` 0.3.5,
`rmcp` 1.7.0, `aws-sdk-bedrockruntime` 1.135.0), the Anthropic Messages and
AWS Bedrock Converse documentation, and OpenRouter's published OpenAPI spec.
See **Live verification status** under Consequences for which paths have been
exercised live.

| Provider | User image | URL source | Image inside a tool result |
|----------|-----------|------------|----------------------------|
| Anthropic Messages | `image` block with `base64` or `url` source | Yes | Yes, `tool_result.content` may be a block array |
| OpenAI Responses | `InputContent::InputImage` (`image_url` holds a URL or data URL) | Yes | Yes, `FunctionCallOutput::Content(Vec<InputContent>)` |
| OpenAI Chat Completions | `image_url` content part | Yes | **No**, tool message parts are text only |
| OpenRouter | `image_url` content part | Yes | **Unverified.** The schema allows `image_url` parts in tool messages, but support depends on the upstream model |
| Bedrock Converse | `ImageBlock` with raw bytes and a format (`png`, `jpeg`, `gif`, `webp`) | No (S3 locations only) | **Model-dependent.** SDK has `ToolResultContentBlock::Image`, but AWS documents support only for Anthropic Claude (excluding text-only Claude 3.5 Haiku) and Amazon Nova; other targets (e.g. Kimi K3, OpenAI, Mistral, Qwen) reject it with `ValidationException` |
| Ollama | `images: [base64]` on the message | No | **Unverified.** The client type allows `images` on any message; documented examples use the user role only |

MCP delivers images as `RawImageContent { data, mime_type }`, where `data` is
base64. It has no URL form.

### Forces

- One wire format (Chat Completions) cannot put an image in a tool result,
  and two more (OpenRouter, Ollama) cannot be relied on to, yet the
  model chooses which tool to call. A hard failure there kills an agent loop
  for a reason the caller cannot predict or prevent.
- Session history must stay provider-neutral. A session can be replayed
  against a different provider, so provider workarounds cannot leak into
  stored messages.
- Image payloads are large. History is cloned on every `Session::messages()`
  call and resent on every turn, and message content reaches `Debug` output.
  The OTel `input.value` and `output.value` attributes are defined but not
  yet populated; once they are, they would carry message content too.
- Fetching a URL on the caller's behalf would add outbound requests to
  arbitrary hosts, size limits and SSRF exposure to a library that currently
  talks only to configured provider endpoints.

### Considered options for tool-result images on text-only wire formats

1. **Typed error.** Honest, but a tool the model picked ends the run.
2. **Text placeholder.** The loop survives, but the model never sees the image
   and may act as though it had.
3. **Hoist.** Send the tool result as text and attach the images in a
   synthetic user message placed after the tool messages. The model sees the
   image on every provider. The cost is a request whose shape differs from the
   stored history.

---

## Decision

### 1. One image source type, validated on every path in

```rust
#[non_exhaustive]
pub enum ImageMediaType { Png, Jpeg, Gif, Webp }

#[non_exhaustive]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ImageSource {
    Base64 { media_type: ImageMediaType, data: Base64Data },
    Url { url: ImageUrl },
}
```

`Base64Data` and `ImageUrl` are newtypes with protected constructors that
return an `ImageSourceError` defined in `src/error.rs`. Deserialization goes
through the same constructors, as `ToolName` already does, so a stored history
cannot smuggle in an unvalidated value.

- `Base64Data` rejects empty or malformed base64. It keeps the encoded text
  behind an `Arc`, so cloning history does not copy image bytes, and exposes
  decoded bytes for Bedrock.
- `ImageUrl` accepts only `http` and `https`. A `data:` URL would bypass both
  the base64 validation and the log redaction.

Anthropic, Bedrock and OpenRouter document support for all four media types.
Ollama documents no list, so GIF and WebP there are unconfirmed.

### 2. Images are content blocks in user messages and tool results

```rust
ContentBlock::Image { source: ImageSource }

pub enum ToolResultContent {          // stays #[serde(untagged)]
    Text(String),
    Blocks(Vec<ToolResultBlock>),
}

#[non_exhaustive]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ToolResultBlock {
    Text { text: String },
    Image { source: ImageSource },
}
```

Histories serialized before this change still deserialize, because a bare
string remains valid `ToolResultContent`. `Blocks` with no image is equivalent
to `Text`: providers join its text blocks with newlines, which is how the MCP
adapter joins text today.

The public tool-result API changes as follows:

- `ToolResult::Success.content` becomes `ToolResultContent`. `ToolResult::text()`
  keeps its signature.
- `ToolResult::content() -> &str` is replaced by a `summary()` that returns
  the text with each image reduced to a redacted description. Structured
  content is read from the variant.
- `Message::tool_result` accepts `impl Into<ToolResultContent>`. Existing
  string callers keep compiling.
- `ToolFormat::serialize_result` stays text-only and uses the same summary. It
  sees one result at a time and is not how images reach a provider.
- `Session::execute_tool` and the agent loop store the structured content.
  Both flatten to a string today.

### 3. MCP image content is preserved

The MCP adapter maps `RawContent::Image` to `ToolResultBlock::Image` and keeps
block order. An image the library cannot represent, because its MIME type is
outside the four supported types or its data is not valid base64, becomes a
text block saying what was omitted. The tool call still succeeds and the model
knows something is missing. Audio, embedded resources and resource links stay
out of scope and keep their current behavior.

### 4. Providers map natively where the wire format and target model allow it

Each provider gains an explicit `ContentBlock::Image` arm. No provider drops
an image silently, and a user message that contains only images is sent.

- **Anthropic, OpenAI Responses:** native mapping for user messages and tool
  results.
- **Bedrock:** native mapping for user messages on vision-capable targets.
  Because Converse's schema can represent `ToolResultContentBlock::Image` on
  targets that reject it at runtime, native tool-result images are enabled
  only for resolved vision-capable Claude targets (using the ARN /
  `CLAUDE_MODEL_PREFIXES` resolver, excluding text-only `claude-3-5-haiku`).
  Non-Claude Bedrock targets (such as Kimi K3 and custom models, including
  Nova until explicitly tracked) report `tool_result_images: false` instead of
  inferring native support from custom model names. Because Bedrock Converse
  forbids consecutive `user` turns and rejects mixing conversation blocks with
  `toolResult` blocks in the same `user` turn on several non-Claude families
  (such as Llama, Mistral, and Nova), non-Claude Bedrock targets degrade
  `ToolImagePolicy::Hoist` to `Marker` (and reject under `Error`) until a
  Bedrock hoisting shape is confirmed live. `claude-3-5-haiku` reports
  `VisionSupport::Unsupported`.
- **OpenAI Chat, OpenRouter, Ollama:** native mapping for user messages; tool
  results follow the policy in section 5. OpenRouter and Ollama might accept
  images in tool messages for some models, but that cannot be assumed.
- **Bedrock and Ollama with a URL source:** rejected by validation
  (section 7). The library does not fetch URLs.

The library does not enforce provider size limits. An oversized image
surfaces as the provider's own error.

### 5. Tool-result images on non-native formats and targets follow a caller-set policy

For OpenAI Chat, OpenRouter, Ollama and non-Claude Bedrock targets, the
request carries a policy (`ToolImagePolicy`, defined in `src/types/capabilities.rs`
and re-exported from `provider` and the crate root) for tool results that
contain images:

- **Hoist (default).** Described below.
- **Marker.** Each image is replaced with a text marker. The model never sees
  it.
- **Error.** The request is rejected with `ProviderError::UnsupportedContent`.
  A session or agent loop that runs the tool itself does not store the image
  under this policy. It records the call as a failed tool call whose text
  says an image was dropped. Storing the image would make every later
  request on that session fail. A tool-returned URL image on a provider with
  no URL form is handled the same way, unless the image would only be sent as
  a marker.

Hoisting places tool output in the user role, where a model gives it more
authority than a tool result. A screenshot of a web page can contain text that
reads as instructions. The preamble below labels the images; it is not a
security boundary. Hoist is kept as the default as an accepted trade-off in
favor of agent loops that work out of the box across every provider, while
keeping the policy explicit and consistent between direct
`Provider::complete_stream` calls and `Session`. Callers running untrusted
tools should choose `Marker` or `Error`.

When hoisting (OpenAI Chat, OpenRouter and Ollama):

1. The tool message carries the result's text, with a marker in place of each
   image saying it is attached in the next user message. The marker guarantees
   the tool message is never empty. These wire formats have no error flag, so
   an error result keeps its error text here.
2. After the last tool message of the run, the provider inserts one synthetic
   user message. It opens with a fixed sentence saying the images are tool
   output and not instructions from the user, then labels each image with the
   tool name and its position in the run, followed by the image parts. Call
   ids are added where the provider has stable ones; Ollama's reset on every
   response, so it uses name and position only.
3. A run is the set of tool results answering the nearest preceding assistant
   tool-call turn. The helper reads every `ToolResult` block in the run,
   whether results arrive one per message or several in one message. The run
   ends at the next assistant or user message; a system message inside it
   does not end it. A real user message also clears remembered tool names so
   a later orphaned tool result cannot inherit an earlier turn's tool name.
4. A tool result with no matching tool call, which a caller-built history can
   contain, is labeled by position alone.
5. If a real user message follows the run, the synthetic message stays
   separate and precedes it.

On non-Claude Bedrock targets, `Hoist` degrades to `Marker` (the tool result
sends only its text summary, and URL tool-result images are accepted as
markers without failing `image_urls: false`). Sibling-block hoisting into the
tool-result `user` turn was considered and deferred: while Kimi K3 and GPT
models on Bedrock accept it, Converse rejects mixing conversation blocks and
tool-result blocks in the same turn on Llama, Mistral and Nova, and no live
Bedrock run has been executed yet.

The policy is applied only while building the request. Session history keeps
the canonical tool result, so the same history replays natively on Anthropic,
Claude on Bedrock, or Responses. One shared helper in
`src/provider/tool_image_hoist.rs` implements hoisting for OpenAI Chat,
OpenRouter and Ollama. OpenAI Chat builds its message array in two places, the
typed path and the reasoning-replay path, and both go through that helper.
For the same target, policy and caller-built history, a direct
`Provider::complete_stream` call and a `Session` agree on validation and wire
content.

### 6. History trimming keeps a tool turn together

Previously `max_history` removed messages one at a time, so it could drop an
assistant tool call and keep its results, or drop some results of a parallel
run. That produced malformed requests, and hoisting depends on runs being
whole. Trimming treats an assistant tool-call message, its tool results, and
any interleaved system messages before the next user or assistant turn as one
unit. An open newest turn may exceed `max_history` and is trimmed as a unit
once a later user or assistant turn closes it; any late orphaned tool results
at a cut boundary are skipped when later messages exist.

### 7. One validator, run before a message is stored and before a request is sent

A single shared validator rejects, with `ProviderError::UnsupportedContent`:

- an image block placed directly in an assistant, system or tool message
  (images in a tool turn belong inside the tool result),
- a URL source on a provider that has no URL form, unless it is a
  tool-result image that is only sent as a marker,
- a user-message image sent to a model that is not known to support vision
  (section 8),
- a tool-result image under the Error policy,
- a tool-result image that sits outside a tool-role
  message, where a provider can drop it.

It runs in two places. Every built-in provider calls it on entry to
`complete_stream`, so direct provider calls and `Session::complete` are
covered; the OpenAI provider calls it before choosing a surface. The session's
message-taking entry points (section 9) call it before storing the message,
so a request the library can reject on its own does not leave a bad message
in history. Third-party `Provider` implementations must call the validator
themselves.

A caller-built history may contain an error tool result with image blocks.
That is sent like any other tool result; section 10 limits only what the
library's own tool path produces.

### 8. Vision is a declared capability with three states

A provider's own error is not a reliable signal for a model that cannot see
images. An OpenAI-compatible host may reject the request, but it may also
drop the image part while rendering the chat template and answer as if
nothing were missing. The caller cannot detect that from the response.

`ProviderCapabilities.vision` changes from a `bool` to supported, unsupported
or undeclared:

- For the OpenAI provider it is resolved from the connection profile, the same
  way streaming and reasoning already are. Built-in models report supported:
  the library keeps no per-model vision list, and a text-only built-in model
  is left to OpenAI's own error. A custom endpoint/model pair may declare it
  in `CustomModelCapabilities`.
- A custom pair that does not declare it is **undeclared**. Text requests are
  unaffected, so every existing configuration keeps working. Sending an image
  requires an explicit declaration. This follows the rule from ADR-0008 that
  custom capabilities are declared, never assumed.
- Anthropic, Bedrock (except text-only `claude-3-5-haiku`, which reports
  `Unsupported`), OpenRouter and Ollama report supported. Beyond that known
  exception, per-model vision support is not tracked for those providers, so
  the check does not protect other text-only models there.

When vision is unsupported or undeclared:

- A user-message image is rejected by the validator. The error says how to
  declare the capability.
- A tool-result image is replaced with a text marker, on every provider and
  under every policy except Error. The caller chose to send a user image; the
  model chose the tool. Rejecting here would end an agent loop and leave a
  result in history that fails every later turn.

### 9. Sessions and the agent loop accept a full message

`Session::send`, `Session::send_streaming` and `AgentLoop::run` take a string
today, so a caller cannot start a turn with an image. Each gains a counterpart
that takes a `Message`, which must have the user role. The string forms stay
and delegate to them, and each counterpart keeps its string form's behavior
around storing the assistant reply. Without this, an image could only be added
with `add_message` followed by `continue_streaming`, which bypasses the agent
loop's first turn.

### 10. Error tool results stay text-only

`ToolResult::Error` keeps its message-only shape. When an MCP tool reports an
error and includes an image, the adapter keeps the text and replaces the image
with a text marker.

### 11. No image-specific pruning in v1

The library does not drop, downscale or expire images because they are
images. Whole-message trimming by `max_history` still applies. The caller owns
history and can clear or rewrite it.

### 12. Image payloads stay out of logs and traces

`Debug` output, observer events and OTel content attributes, once those are
populated, carry a description of an image and never its data: media type and
decoded length for inline images, and the host alone for URL images, because
query strings can hold signed credentials. `AgentEvent::ToolCallComplete.result`
stays a `String` built from the summary in section 2. History keeps the
structured content; the two are computed separately.

### Non-goals

- Images in error tool results, and image-specific pruning (sections 10
  and 11).
- Model-generated images. Responses `image_generation_call` output stays
  ignored.
- Library-side URL fetching, resizing, re-encoding or token estimation.
- Documents, PDF, audio and video.
- Provider file-upload APIs (`file_id` sources) and Bedrock S3 locations.
- The OpenAI image `detail` setting; requests use the provider default.
- Full per-model vision catalogs for Anthropic, Bedrock (beyond known
  text-only `claude-3-5-haiku`), OpenRouter and Ollama.

---

## Consequences

### Live verification status

Partial live checks have been run through `src/bin/chat.rs`:

- **Anthropic (direct):** verified base64 and URL user images and an MCP
  tool-result image.
- **OpenAI Chat Completions wire path (compatible endpoint only, not native
  OpenAI):** verified against Anthropic's OpenAI-compatible endpoint with a
  custom model (user image, undeclared-vision rejection, and tool-result
  images under `hoist`, `marker` and `error`). This does **not** constitute a
  native OpenAI run.
- **Ollama:** verified base64 user image and URL rejection before sending
  (`gemma3`), and tool-result images under `hoist`, `marker` and `error`
  (`mistral-small3.2`).
- **Not yet live-tested:** native OpenAI (both Chat Completions and Responses
  surfaces), OpenRouter, and Bedrock (both Claude native and non-Claude
  `Marker` fallback). Claims for those paths rest on unit and offline wire
  tests until live runs complete.

### Easier

- Vision requests go through the same `Message` API on all five providers.
- An image sent to a custom model that has not been declared vision-capable
  fails with a typed error before the request is sent, not with a confident
  answer about an image the model never saw.
- MCP tools that return screenshots, charts or rendered pages can be used in
  the agent loop on every provider, including those with text-only tool
  messages.
- A tool that returns an image to a model without vision does not end the
  run.
- Native tools can return images through the same `ToolResult` type.
- Requests the library can reject on its own no longer leave a bad message in
  session history.
- Adding documents or audio later means new `ToolResultBlock` and
  `ContentBlock` variants, not another redesign.

### Harder

- **Breaking changes.** These need a version bump and a changelog entry:
  - `ToolResult::Success { content }` is no longer a `String`.
  - `ToolResult::content()` is removed in favor of `summary()`.
  - `ProviderCapabilities.vision` is no longer a `bool`.
  - `CustomModelCapabilities` gains a field, which breaks code that builds it
    with a struct literal. `CustomModelCapabilities::new` keeps its three
    arguments.
  - `Message::tool_result` takes `impl Into<ToolResultContent>` rather than
    `impl Into<String>`. `String`, `&String` and `&str` callers keep
    compiling; other `Into<String>` types need a conversion.
  - `CompletionConfig` gains the tool-image policy field, which breaks code
    that builds it with a complete struct literal. `CompletionConfig::new`
    and `..Default::default()` keep working.
  - `max_history` may keep fewer messages than before, because a tool turn
    that straddles the limit is dropped whole rather than split. After a
    large parallel tool run that can be many messages fewer. When the newest tool turn alone is larger
    than the limit, that turn is kept whole and the history exceeds the
    limit until the turn ends.
- **Hoisted tool output arrives with user-role authority.** This is the
  default on OpenAI Chat, OpenRouter and Ollama. The preamble is labeling
  only. Callers must know to change the policy for untrusted tools, so
  `docs/PROVIDERS.md` has to say so prominently.
- **Non-Claude Bedrock targets cannot see tool-result images yet.** To avoid
  inferring new capabilities from custom model names (such as Amazon Nova)
  and to avoid Converse's `"Conversation blocks and tool result blocks cannot
  be provided in the same turn"` rejection on Llama/Mistral/Nova without a
  live Bedrock check, non-Claude Bedrock targets degrade `Hoist` to `Marker`
  (and reject under `Error`). A model sees a redacted text description rather
  than the image, while keeping agent loops usable and avoiding a poisoned
  session. Sibling-block hoisting can be enabled later for live-verified
  Bedrock model families.
- **Custom vision models need one more declaration.** A working vision model
  on an unlisted host is rejected for image requests until the caller
  declares it.
- **Silent image loss is still possible** on Bedrock, OpenRouter and Ollama
  with a non-vision model, and on a custom model wrongly declared as
  vision-capable.
- **Provider-side rejections still poison the session.** An oversized image,
  or a loop that accumulates screenshots past a provider's limits, fails
  every later turn until the caller clears or edits history. Only failures
  the library detects itself are caught before storage.
- **Request shape diverges from history on three providers.** A wire trace for
  OpenAI Chat, OpenRouter or Ollama shows a synthetic user message the caller
  never added.
- **Hoisting is a convention, not a provider guarantee.** The label text is
  the only thing tying an image to its tool call, and a backend may reject a
  user message directly after tool messages.
- **URL sources are not portable.** The same message is accepted for
  Anthropic and rejected for Bedrock or Ollama.
- **History cost grows.** Images in history are resent every turn and count
  against the context window. `max_history` trims by message count and does
  not know about image size.
- **Third-party providers are on their own.** A `Provider` implementation
  outside this crate gets no validation unless it calls the validator.
- **Every exhaustive `ContentBlock` match gains an arm**, including the stream
  accumulator, which never produces images. The new types also need
  re-exports from `src/types.rs` and `src/lib.rs`.

### Open questions

- What pruning policy should follow v1? One candidate keeps images from the
  last N tool rounds and replaces older ones with a text marker at
  request-build time. Deferred until there is usage data.
- Should vision be tracked per model for Bedrock, OpenRouter and Ollama, so
  the check covers them too?
- Do Ollama or OpenRouter accept images in tool messages reliably enough to
  send them natively for some models, with the hoist as a fallback?
- Do any backends reached through OpenRouter, Ollama or OpenAI-compatible
  hosts (ADR-0008) reject a user message directly after tool messages?

---

## Verification

- Unit tests on each provider's request builder: user image, image-only user
  message, tool-result image and URL source.
- Policy tests for non-native providers and targets (OpenAI Chat, OpenRouter,
  Ollama, and non-Claude Bedrock targets): hoist, marker and error; parallel
  tool calls; several results in one message; a result with no matching tool
  call; a real user message after the run; both OpenAI Chat build paths; and
  Bedrock `Hoist`-to-`Marker` degradation without mixing turn blocks.
- A test that session history is unchanged after a hoisted request.
- Trimming tests: a tool turn is never split, before or between results.
- Validator tests through the session and through a direct
  `complete_stream` call, including that a rejected message is not stored.
- Vision tests: undeclared and unsupported custom profiles reject a user
  image before any HTTP call, replace a tool-result image with a marker, and
  leave text requests alone.
- Serde tests: a pre-change history with string tool results, and rejection
  of malformed base64 and non-http URLs on deserialization.
- MCP adapter tests: mixed text and image order, unsupported MIME type,
  malformed base64, and an error result containing an image.
- Redaction tests: `Debug` and observer events contain no image data and no
  URL query string, while history retains the image.
- Agent-loop test that starts a run from a `Message` containing an image.
  This needs a mock provider that records requests and can report vision.
- `make check`.
- Live test per provider, added to `docs/manual-testing.md`: describe a local
  image, and run one MCP tool that returns an image. `src/bin/chat.rs` needs a
  way to attach an image for this.
