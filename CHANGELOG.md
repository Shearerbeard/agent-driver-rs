# Changelog

Notable project changes are recorded here for humans and cold agents. This file
is intentionally high level; implementation detail stays in ADRs, PRs, and
commit history.

## [Unreleased]

- Changed the default Anthropic model to `claude-sonnet-5-5`. The previous
  default, `claude-sonnet-4-5-20250929`, was retired on 2026-11-30 and every
  request with it failed. Added the current models to
  `WellKnownAnthropicModel` and to `list_models`; the retired ids still parse.
- Fixed HTTP error responses from Anthropic and OpenRouter losing their body.
  The error now includes the provider's message, not just the status.
  The body is read up to a cap, URLs in it are cut down to their host, and
  echoed inline image data (`data:image/...` URLs and base64 payloads) is
  redacted while keeping status and context-overflow diagnostics intact.
- Fixed Anthropic reporting 0 input tokens in the final usage of a
  streamed response, and a `null` usage count ending the stream as an error.
- Fixed an Ollama request that the server fails mid-stream ending as an
  empty successful reply. It is now a stream error.
- Anthropic configuration now rejects a thinking token budget on a known
  model that does not take one, rejects non-default temperatures (`!= 1.0`) on
  known Claude 5.x models (and out-of-range or thinking-incompatible
  temperatures) in both config and per-request validation under API version
  `2023-06-01`, and `max_context_tokens` follows the model.
  `AnthropicProvider::new` now runs that validation.
- Added image input (ADR-0009). A user message can hold
  `ContentBlock::Image`, and a tool result can hold images through
  `ToolResultContent::Blocks`. An `ImageSource` is validated base64 data or
  an `http`/`https` URL; Bedrock and Ollama take base64 only. Anthropic,
  vision-capable Claude Bedrock targets, and OpenAI Responses send
  tool-result images inside the tool result. OpenAI Chat, OpenRouter and
  Ollama have text-only tool messages, so `CompletionConfig::tool_image_policy`
  decides: `Hoist` (default) attaches the images in a synthetic user message
  after the tool results, `Marker` replaces them with text, `Error` rejects
  the request. Non-Claude Bedrock targets report `tool_result_images: false`
  and degrade `Hoist` to `Marker` (rejecting under `Error`) until a live
  Bedrock hoisting shape is confirmed, and text-only `claude-3-5-haiku` on
  Bedrock reports `VisionSupport::Unsupported`. Requests are
  validated before sending and fail with `ProviderError::UnsupportedContent`.
  A custom OpenAI model must declare vision with `OPENAI_CUSTOM_VISION` or
  `CustomModelCapabilities::with_vision` before it is sent a user image.
  A turn can start from a full message with `Session::send_message`,
  `Session::send_message_streaming` and `AgentLoop::run_message`. The message
  must have the user role and is checked before it is stored, so a rejected
  image leaves history unchanged. A tool returns images with
  `ToolResult::blocks`, and MCP image content is kept in order; an MCP image
  with an unsupported type or invalid base64 becomes a text note. Error tool
  results stay text-only. A tool image the request would reject (any image
  under `ToolImagePolicy::Error` on a provider that cannot take it, or a URL
  image on Bedrock or Ollama unless it is only sent as a marker) is recorded
  as a failed tool call and is not stored. A tool result with an image must
  be in a tool message. The chat binary gains `/image <path or URL>` and
  `--tool-image-policy`. Observers and `ToolFormat::serialize_result` get a
  text summary with each image reduced to a description.
  Breaking: `ProviderCapabilities.vision` is a `VisionSupport`,
  `CompletionConfig` and `CustomModelCapabilities` each gain a field,
  `Message::tool_result` takes `impl Into<ToolResultContent>`,
  `ToolResult::Success.content` is a `ToolResultContent`, and
  `ToolResult::content()` is replaced by `summary()` and `into_content()`.
- Fixed `max_history` trimming splitting a tool turn. An assistant tool call
  and its results are now dropped or kept together. A turn that straddles
  the limit is dropped whole, so the history can hold fewer messages than the
  limit, and it holds more while the newest tool turn alone is larger than it.
- Added opt-in Chat assistant-history plaintext reasoning replay through
  `OpenAiConfig::chat_reasoning_replay` /
  `OPENAI_CHAT_REASONING_REPLAY`. `reasoning` targets OpenRouter;
  `reasoning_content` targets Baseten, Fireworks, and llama.cpp. The setting
  is independent of the inbound output field and generation configuration.
  When enabled, `content` carries only visible answer text, plaintext thinking
  is concatenated in block order, and opaque/redacted/encrypted/structured
  reasoning is not sent. The default `none` keeps the existing
  reasoning-plus-answer content flattening. Programmatic `OpenAiConfig`
  literals need the new `chat_reasoning_replay` field; serde input without it
  defaults to `none`.
- Added native OpenRouter `reasoning_details` capture and assistant-history
  replay. Streamed detail objects are appended unchanged in wire order across
  frames, including unknown fields, and replayed unchanged on the next
  request. Plaintext `reasoning`/`reasoning_content` behavior is unchanged;
  other providers ignore the foreign block.

## [0.2.1] - 2026-12-02

- Fixed native OpenRouter plaintext reasoning capture and assistant replay.
  Both `reasoning` and `reasoning_content` stream as `ThinkingDelta`.
  Thinking stays separate from answer content across tool turns.
- Structured `reasoning_details` replay remains unsupported.

## [0.2.0] - 2026-11-24

- Added `OpenAiProvider::without_retries()` to disable SDK and HTTP-transport
  retries when the caller owns request accounting. Constructor defaults are
  unchanged.
- OpenAI Responses API surface: `OPENAI_API=responses` (or
  `OpenAiConfig.api`) selects the Responses API as an alternative to
  Chat Completions on the same provider. Runs statelessly (`store:
  false`) with the session owning history; reasoning summaries stream
  as `ThinkingDelta`, tool calls round-trip as function items, and
  reasoning replays across turns via the new
  `ContentBlock::EncryptedReasoning` block and
  `StreamDelta::ReasoningItemDelta` (requested with
  `include: ["reasoning.encrypted_content"]`). `ReasoningConfig` maps
  natively to `reasoning: { effort, summary }`. Non-OpenAI providers
  drop the encrypted-reasoning block rather than replay it.
- OpenAI config migration: custom model IDs require explicit
  `OPENAI_CUSTOM_TEMPERATURE`, `OPENAI_CUSTOM_REASONING`, and
  `OPENAI_CUSTOM_STREAMING` declarations. Programmatic `OpenAiConfig`
  literals need `api`, `chat_reasoning_output`, and `custom_capabilities`.
  See [provider configuration](docs/PROVIDERS.md#openai) for the supported
  values.
- The OpenAI provider rejects requests whose model differs from its configured
  model. Unknown `OPENAI_REASONING_EFFORT` values fail config loading rather
  than selecting a default.
- `o3` and `o3-mini` support streaming on Responses, but not on Chat Completions.
- Responses rejects nonempty stop sequences because that surface does not
  support them.

## [0.1.0] - 2026-10-22

- Crate renamed `agent-driver-rs` → `agent-driver` for the crates.io
  release; the repository keeps its name. Import paths change from
  `agent_driver_rs` to `agent_driver`.
- First crates.io release, published by the new tag-driven workflow
  (`.github/workflows/publish.yml`): tag, Cargo.toml version, and the
  matching CHANGELOG entry must agree before upload.
- Bedrock extended thinking support: `BedrockConfig.thinking`
  (`BEDROCK_THINKING_BUDGET`) sends the `additionalModelRequestFields`
  thinking block for Claude-family models; `reasoningContent` deltas from
  `converse_stream` surface as `ThinkingDelta` (text) and `SignatureDelta`
  (signature) instead of being dropped; replayed `Thinking` blocks take the
  `ReasoningContent` wire shape when thinking is configured and keep the
  `<thinking>` text flattening otherwise. The reasoning signature is
  emitted on the stream but not yet retained on the message type.
- Toolchain modernization: MSRV 1.91.1 declared, `rust-toolchain.toml` pins
  stable, migrated to edition 2024.
- Dependency modernization: `async-openai` 0.28→0.41 (removes transitive
  `backoff`), AWS SDK 1.124→1.135 (drops legacy rustls 0.21 stack), `thiserror`
  1→2, `backoff` direct dependency replaced with hand-rolled retry logic.
- OpenTelemetry 0.27→0.32 (`SdkTracerProvider` rename, `with_batch_exporter` no
  longer takes runtime, `SimpleSpanProcessor` now generic, `InMemorySpanExporter`
  moved to `trace` module). Clears the last cargo-deny RUSTSEC exception
  (async-std). cargo-deny exceptions now at 0.
- cargo-deny RUSTSEC exceptions reduced from 6 to 0.
- `ollama-rs` bumped 0.3.3→0.3.5 (fixed `Ollama::new` deprecation).
- Added ADR-0007 for codex-style lint and tooling adoption.
- Clarified the documented first-run path: Anthropic is the `.env.example`
  default; Bedrock is a supported production smoke path that requires AWS
  credentials and `BEDROCK_INFERENCE_PROFILE`.
- Added a README run/test cheat sheet and marked `TODO.md` as the canonical
  active roadmap.
- Added a minimal CI compile workflow for the public feature set.
- Replaced the private `mcp-openai-bridge` git dependency behind `schema-sanitize`
  with a local port of the two sanitizer functions from `mezmo/aura` (Apache-2.0,
  attribution in `src/tool/schema_sanitize.rs` and `NOTICE`); every `cargo`
  command now works without SSH access, and CI checks `schema-sanitize`.
- Prepared the repository for public release: licence files, environment-
  specific values moved to env vars, board state moved out of the repo, and
  the git history rewritten to drop the board and internal identifiers.

## 2026-06-20

- Ran a documentation bus-test audit (16/24 using the `docs-bustest` skill's
  24-item checklist) and a rust-design review.
- Compared the existing rust-seed lint baseline with openai/codex `codex-rs`
  lint tooling (`clippy.toml`, `deny.toml`, and cargo-shear metadata).

## 2026-02-09

- Added a standalone benchmark harness in `bench/` covering cold start,
  time-to-first-token, tool round trip, MCP discovery, and MCP round trip.
  Run it yourself; published figures are not carried here, since results
  depend heavily on provider, network, and machine.
