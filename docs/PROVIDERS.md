# Provider Comparison

This document compares the five LLM providers supported by `agent-driver-rs`,
covering authentication, streaming mechanisms, tool formats, configuration, and
known gotchas.

## Comparison Table

| Aspect | Anthropic | OpenAI | Bedrock | OpenRouter | Ollama |
|---|---|---|---|---|---|
| Auth | API key (`ANTHROPIC_API_KEY`) | API key (`OPENAI_API_KEY`) | AWS IAM (auto from env) | API key (`OPENROUTER_API_KEY`) | None (local) |
| Streaming | SSE (HTTP) | SDK stream | SDK `.recv()` | SSE (HTTP) | SDK stream |
| Stream adapter | `buffered_sse_stream` | `buffered_sdk_stream` | Custom `.recv()` loop | `buffered_sse_stream` | `buffered_sdk_stream` |
| Tool format | `input_schema` | `parameters` | `inputSchema` (Converse API) | `parameters` (OpenAI compat) | `parameters` (OpenAI compat) |
| Tool serializer | `ToolFormat::Claude` | `ToolFormat::OpenAi` | `ToolFormat::Claude` | `ToolFormat::OpenAi` | `ToolFormat::OpenAi` |
| Tool stop signal | `stop_reason: "tool_use"` | `finish_reason: "tool_calls"` | `stopReason: "tool_use"` | `finish_reason: "tool_calls"` | `done_reason: "stop"` |
| Model naming | `claude-sonnet-5-5` | `gpt-4o` | Inference profile ARN | `provider/model` (must contain `/`) | `llama3.2:3b` |
| Temperature | 0.0-1.0 on older models; omitted (or 1.0 default on `2023-06-01`) on 5.x models | 0.0-2.0 (not on reasoning models) | 0.0-1.0 | Varies by model | 0.0-2.0 |
| Parallel tool calls | Yes | Yes | Yes | Yes | Yes |
| Extended thinking | Retired models only (`budget_tokens`) | o1/o3/GPT-5 reasoning (`reasoning_effort`) | Via Claude models | Depends on underlying model | No |
| Image input | Base64, URL | Base64, URL | Base64 | Base64, URL | Base64 |
| Tool-result images | In the tool result | Responses: in the tool result. Chat: by policy | Claude (vision models): in the tool result. Other targets: `Marker` (or `Error` under `Error` policy) | By policy | By policy |
| Feature flag | `anthropic` | `openai` | `bedrock` | `openrouter` | `ollama` |
| Extra deps | None | `async-openai` | `aws-sdk-bedrockruntime`, `aws-config`, `aws-smithy-types` | None | `ollama-rs` |

## Image Input

A user message can carry images, and a tool or MCP server can return them.
ADR-0009 has the full design. An image is an `ImageSource`: base64 data in
PNG, JPEG, GIF or WebP, or an `http`/`https` URL. The library never fetches a
URL, so Bedrock and Ollama, which have no URL form, reject URL images.

```rust
use agent_driver::{ContentBlock, ImageMediaType, ImageSource, Message, Role};

let image = ImageSource::from_bytes(ImageMediaType::Png, &std::fs::read("chart.png")?)?;
let message = Message::new(
    Role::User,
    vec![ContentBlock::text("What does this chart show?"), ContentBlock::image(image)],
);
let reply = session.send_message(message).await?;
```

`AgentLoop::run_message` and `Session::send_message_streaming` take the same
message. A tool returns images with `ToolResult::blocks`.

**Tool-result images can arrive with user authority.** OpenAI Chat,
OpenRouter and Ollama have text-only tool messages, so
`CompletionConfig::tool_image_policy` decides what happens to an image a tool
returns:

| Policy | Effect | Use when |
|---|---|---|
| `Hoist` (default) | The image is attached in an extra user message placed after the tool results, labeled as tool output. On non-Claude Bedrock targets, `Hoist` degrades to `Marker` (see below). | Tools are trusted. |
| `Marker` | The image is replaced by a text description. The model never sees it. | Tools are untrusted and images are optional. |
| `Error` | The image is refused. See below. | An unseen image should be loud. |

Three details:

- `Error` depends on who ran the tool. When a session or agent loop runs it,
  the call is recorded as a failed tool call and the image is dropped, so the
  session stays usable. A history you build yourself is rejected with
  `ProviderError::UnsupportedContent` when it is sent.
- `Error` also applies on any provider, including Anthropic, Bedrock and
  OpenAI Responses, when the model's vision support is not declared.
- `Hoist` acts as `Marker` for a model whose vision support is not declared,
  because the model could not read the hoisted image, and on non-Claude
  Bedrock targets, where Bedrock Converse rejects mixing conversation blocks
  with `toolResult` blocks on several model families (such as Llama, Mistral,
  and Nova) and no live Bedrock hoist run has been confirmed.

With `Hoist`, a model reads the image as part of a user turn. A screenshot of
a web page can contain text that reads as instructions, and the label is not a
security boundary. Choose `Marker` or `Error` for tools that return content
you do not control.

Which requests are rejected before sending, with
`ProviderError::UnsupportedContent`:

- An image in a user message for a model whose vision support is unsupported
  or undeclared. Only a custom OpenAI model can be undeclared; set
  `OPENAI_CUSTOM_VISION` or `CustomModelCapabilities::with_vision`.
- A URL image on Bedrock or Ollama. A tool-result image that is only sent as
  a marker is the exception.
- An image block placed directly in an assistant, system or tool message.
- A tool-result image in a caller-built history under the `Error` policy,
  when the provider or model cannot take it.
- A tool-result image that sits outside a tool-role
  message.

Anthropic, Bedrock (except text-only `claude-3.5-haiku`), OpenRouter, Ollama
and the built-in OpenAI models are assumed to take images. If the model is
text-only, the provider may ignore the image or return its own error.
Images stay in history and are resent every turn, so they count against the
context window on each request.

## Per-Provider Configuration

### Anthropic

```bash
ANTHROPIC_API_KEY=sk-ant-...
ANTHROPIC_MODEL=claude-sonnet-5-5
ANTHROPIC_MAX_TOKENS=4096
```

**Model variants:**
- `claude-fable-5-2`
- `claude-opus-5-5`
- `claude-sonnet-5-5` (default)
- `claude-haiku-5-5`
- Any custom string

The older dated ids (`claude-opus-4-20250514`, `claude-sonnet-4-20250514`,
`claude-sonnet-4-5-20250929`, `claude-3-5-haiku-20241022`) are still accepted
by the config but have been retired on the Claude API, which answers them with
a 404.

**Extended thinking:** Set `ANTHROPIC_THINKING_BUDGET` to enable. Must be at
least 1024 tokens and strictly less than `ANTHROPIC_MAX_TOKENS`. This sends a
token budget, which only the retired Claude 4 models accepted. The current
models think adaptively and reject a budget, so leave it unset for them;
adaptive thinking is tracked in ADR-0002.

**Gotchas:**
- **Sampling temperature on current models:** The driver pins API version
  `2023-06-01`. On `claude-fable-5-2`, `claude-opus-5-5`, `claude-sonnet-5-5`
  and `claude-haiku-5-5`, non-default temperatures (anything other than `1.0`)
  are rejected with HTTP 400. Leave `ANTHROPIC_TEMPERATURE` unset and omit
  per-request `temperature` overrides for these models; the driver rejects
  invalid combinations before sending.

---

### OpenAI

```bash
OPENAI_API_KEY=sk-...
OPENAI_MODEL=gpt-4o                # default
OPENAI_API=chat-completions        # chat-completions (default) | responses
# OPENAI_BASE_URL=http://localhost:8000/v1  # optional compatible endpoint
OPENAI_MAX_TOKENS=4096
OPENAI_TEMPERATURE=0.7             # optional, not allowed on reasoning models
# OPENAI_REASONING_EFFORT=medium   # optional on Responses reasoning models: none/minimal/low/medium/high/xhigh
OPENAI_CHAT_REASONING_OUTPUT=none  # optional: none | reasoning_content | reasoning
OPENAI_CHAT_REASONING_REPLAY=none  # optional outbound history: none | reasoning | reasoning_content
# Custom models require all three explicit capability declarations:
# OPENAI_CUSTOM_TEMPERATURE=true
# OPENAI_CUSTOM_REASONING=false
# OPENAI_CUSTOM_STREAMING=true
# Optional for custom models; image input is rejected until it is declared:
# OPENAI_CUSTOM_VISION=true
```

**Model variants:**
- `gpt-4o` (default), `gpt-4o-mini`
- `gpt-5`, `gpt-5.1`, `gpt-5.2`
- `o1`, `o1-mini`, `o3`, `o3-mini`
- Any custom string

**Gotchas:**
- **o3 and o3-mini do not support streaming on Chat Completions.** They do
  stream on the Responses surface (`OPENAI_API=responses`). Streaming
  support is computed per selected surface.
- **Retry ownership:** `OpenAiProvider::new(config)?.without_retries()?`
  disables SDK and HTTP-transport retries. Use it when the caller accounts
  for individual requests. The default constructor keeps its retry policy;
  explicit repeated calls and the separate `with_retry` helper are unaffected.
- **Temperature is not allowed on reasoning models.** GPT-5.x, o1, o3 series
  models do not support the temperature parameter. Config validation rejects
  a temperature setting on these models.
- **Reasoning effort** is sent on Responses for models that support it. Chat
  Completions does not send this option. For compatible Chat endpoints,
  `OPENAI_CHAT_REASONING_OUTPUT` selects which streamed field wins if both
  `reasoning_content` and `reasoning` appear; either field remains readable.
- **Chat reasoning replay is opt-in.** `OPENAI_CHAT_REASONING_REPLAY` selects
  the assistant-history field for plaintext thinking: `reasoning`
  (OpenRouter) or `reasoning_content` (Baseten, Fireworks, llama.cpp). The
  setting is independent of `OPENAI_CHAT_REASONING_OUTPUT` and generation
  settings. When enabled, `content` carries only the visible answer and
  plaintext thinking is concatenated in its original order into the selected
  field. Opaque, redacted, encrypted, and structured reasoning is not sent.
  The default `none` keeps the existing reasoning-plus-answer content
  flattening and sends no reasoning field. The setting is rejected on
  `OPENAI_API=responses`. Programmatic callers set
  `OpenAiConfig::chat_reasoning_replay` or
  `CustomOpenAiConfigBuilder::with_chat_reasoning_replay`.
- **Custom models must declare capabilities.** Set
  `OPENAI_CUSTOM_TEMPERATURE`, `OPENAI_CUSTOM_REASONING`, and
  `OPENAI_CUSTOM_STREAMING` (each `true` or `false`) for any model that is
  not a well-known ID; capability is never inferred from the model name.
  `OPENAI_CUSTOM_VISION` (or `CustomModelCapabilities::with_vision`) is
  optional. Until it is set, a custom model's vision support is undeclared
  and a user-message image is rejected before the request is sent.
  The model configured on the provider must match the session's request model.
  Custom Chat endpoints cannot request reasoning effort until their request
  dialect is supported. A compatible base URL must include its API prefix,
  usually `/v1`.

---

### Bedrock

```bash
AWS_REGION=us-east-1               # or via AWS config/credentials chain
BEDROCK_MODEL=claude-sonnet-4.5    # default
BEDROCK_MAX_TOKENS=4096
BEDROCK_TEMPERATURE=0.7            # optional
BEDROCK_INFERENCE_PROFILE=us.anthropic.claude-sonnet-4-5-20250929-v1:0
```

**Model variants:**
- `claude-sonnet-4`, `claude-sonnet-4.5` (default)
- `claude-opus-4`, `claude-opus-4.5`
- `claude-haiku-4.5`, `claude-haiku-3.5` (alias: `claude-3.5-haiku`)
- Any custom model ID string

**Gotchas:**
- **Modern Claude models require inference profiles.** You must set
  `BEDROCK_INFERENCE_PROFILE` to a valid inference profile ARN like
  `us.anthropic.claude-sonnet-4-5-20250929-v1:0`. Without this, the API
  call will fail for recent Claude models.
- **`EventReceiver` uses `.recv()`, not `StreamExt::next()`.** The AWS SDK's
  streaming response does not implement `futures::Stream`, so the Bedrock
  provider has its own polling loop instead of using the shared `buffered_sdk_stream`
  adapter. This means the cancellation pattern is slightly different -- the
  provider manually checks cancellation around each `.recv()` call.
- **`aws_smithy_types::Document::Null`** is a unit variant, not `Null(true)`.
  Tool input JSON conversion must handle this correctly.

---

### OpenRouter

```bash
OPENROUTER_API_KEY=sk-or-...
OPENROUTER_MODEL=anthropic/claude-sonnet-4    # must contain "/"
OPENROUTER_MAX_TOKENS=4096
OPENROUTER_TEMPERATURE=0.7                    # optional
```

**Model variants:**
- `anthropic/claude-sonnet-4` (default)
- `openai/gpt-4o`
- `google/gemini-2.0-flash`
- `meta-llama/llama-3.3-70b`
- Any custom string in `provider/model` format

**Provider preferences:** The config supports optional `ProviderPreferences`
with `allow`, `deny`, and `require_primary` fields for routing control.

**Gotchas:**
- **Model names must be in `provider/model` format** (i.e., they must contain
  a `/`). Config validation enforces this for custom model strings.
- **Finalizes on `[DONE]` or a clean stream close.** Text, thinking, and tool
  blocks follow delta arrival order. A tool id may arrive after its name or
  arguments, and parallel calls stay in first-seen order.
- **Uses the same SSE format as Anthropic** but with OpenAI-compatible tool
  serialization (`ToolFormat::OpenAi`).

---

### Ollama

```bash
OLLAMA_BASE_URL=http://localhost:11434    # optional, this is the default
OLLAMA_MODEL=llama3.2                     # default
OLLAMA_NUM_CTX=8192                       # REQUIRED: context window size
OLLAMA_MAX_TOKENS=4096                    # optional
OLLAMA_TEMPERATURE=0.7                    # optional
OLLAMA_KEEP_ALIVE=5m                      # optional: minutes, "indefinite"/-1, "unload"/0
```

**Well-known model variants:**
- `llama3.2`, `llama3.2:3b`
- `qwen3:30b`, `qwen3:14b`, `qwen3-coder:14b`
- `deepseek-r1`, `mistral`
- Any custom model string (matching what Ollama has pulled locally)

**Context window (`OLLAMA_NUM_CTX`):** This is **required** and must be a
positive integer. Ollama does not auto-detect context window sizes, so the
library requires explicit configuration. Uses the `NumCtx` newtype with
`NonZeroU32` validation.

**Keep-alive options:**
- `indefinite` or `-1`: Keep model loaded in VRAM indefinitely
- A number: Minutes to keep the model loaded (e.g., `5` for 5 minutes)
- `unload` or `0`: Unload model immediately after each request

**Gotchas:**
- **Ollama must be running locally** (or at the configured `OLLAMA_BASE_URL`).
  The library does not start Ollama for you.
- **Some models do not support tool calling.** Not all Ollama models have been
  fine-tuned for function calling. Models like `qwen3` and `llama3.2` generally
  support it; smaller or older models may not.
- **No extended thinking support.** Ollama models do not emit thinking/reasoning
  content blocks.

## Streaming Format Differences

All providers emit the same `StreamEvent` types, but the raw wire formats differ
significantly. Here is how each provider's events map to the standard types:

### Anthropic and OpenRouter (SSE)

These providers use Server-Sent Events over HTTP. The SSE event types map to
`StreamEvent` as follows:

| SSE event type | StreamEvent |
|---|---|
| `message_start` | `Started { metadata }` |
| `content_block_start` | `ContentBlockStart { index, block_type }` |
| `content_block_delta` (text) | `Delta(TextDelta { text })` |
| `content_block_delta` (thinking) | `Delta(ThinkingDelta { thinking })` |
| `content_block_delta` (tool input) | `Delta(ToolInputDelta { id, partial_json })` |
| `content_block_stop` | `ContentBlockStop { index }` |
| `message_stop` / `message_delta` | `Completed { metadata }` |

Both use the `buffered_sse_stream` adapter. OpenRouter additionally checks for a
`[DONE]` marker in the SSE data stream (configured via the `done_message` parameter).

### OpenAI and Ollama (SDK Stream)

These providers use SDK client libraries that return `futures::Stream` items:

| SDK event | StreamEvent |
|---|---|
| First chunk (role present) | `Started { metadata }` |
| `delta.content` | `Delta(TextDelta { text })` |
| `delta.tool_calls[].function.name` | `Delta(ToolUseStart { id, name })` |
| `delta.tool_calls[].function.arguments` | `Delta(ToolInputDelta { id, partial_json })` |
| Chat stream ends (inner yields `None`) | `Completed { metadata }` (via `on_end` callback) |
| Responses `response.completed` / supported `response.incomplete` | one `BlockComplete { index, block }` per representable terminal block, then `Completed { metadata }` at EOF |

Both use the `buffered_sdk_stream` adapter. A Responses stream that ends
without a terminal event returns an error. Live deltas and balanced
`ContentBlockStart`/`ContentBlockStop` pairs are synthesised by the parse
function as items and content parts arrive.

On `response.completed` or a supported `response.incomplete`, the Responses
parser walks the terminal `response.output` array in provider order and emits
one `BlockComplete { index, block }` per representable text, thinking-summary,
encrypted-reasoning, or tool-use block, using consecutive zero-based ordinals
and always before the final `Completed`. Those complete blocks are the
authoritative collection carrier: `StreamHandle::collect` and the agent loop
discard their provisional delta buffers once the first one arrives, while
direct consumers still see the live deltas. Function-call arguments that are
not valid JSON, a terminal status that contradicts the event type (a
`response.completed` that is not `completed`), encrypted reasoning without a
usable id, unknown or missing incomplete reasons, and hosted output items
(web/file search, code interpreter, MCP, and similar) fail the stream loudly
rather than being dropped or empty-filled. Refusals surface as answer text,
and an empty terminal output is valid only when no content delta streamed
earlier.

### Bedrock (AWS SDK `.recv()`)

Bedrock uses the AWS SDK's `ConverseStreamOutput` enum with its own variant names:

| SDK variant | StreamEvent |
|---|---|
| `ContentBlockStart` | `ContentBlockStart { index, block_type }` |
| `ContentBlockDelta` (text) | `Delta(TextDelta { text })` |
| `ContentBlockDelta` (tool input) | `Delta(ToolInputDelta { id, partial_json })` |
| `ContentBlockStop` | `ContentBlockStop { index }` |
| `MessageStart` | `Started { metadata }` |
| `MessageStop` | `Completed { metadata }` |
| `Metadata` | Updates `CompletionMetadata` (stop reason, usage) |

Bedrock does not use either shared stream adapter. Its provider implementation
has a manual `loop` that calls `event_receiver.recv().await` and converts each
variant to `StreamEvent`, checking cancellation on each iteration via
`tokio::select! { biased; }`.

## Tool Serialization Formats

The `ToolFormat` enum in `tool/serializer.rs` handles the two JSON shapes:

### Claude format (`ToolFormat::Claude`)

Used by Anthropic (direct API) and Bedrock (Converse API):

```json
{
  "name": "read_file",
  "description": "Read a file from disk",
  "input_schema": {
    "type": "object",
    "properties": { "path": { "type": "string" } },
    "required": ["path"]
  }
}
```

### OpenAI format (`ToolFormat::OpenAi`)

Used by OpenAI, OpenRouter, and Ollama:

```json
{
  "type": "function",
  "function": {
    "name": "read_file",
    "description": "Read a file from disk",
    "parameters": {
      "type": "object",
      "properties": { "path": { "type": "string" } },
      "required": ["path"]
    },
    "strict": true
  }
}
```

The `strict` field is only included when using `ToolFormat::openai_strict()`.

### Tool result formats

Claude format:
```json
{
  "type": "tool_result",
  "tool_use_id": "call_123",
  "content": "File contents here",
  "is_error": false
}
```

OpenAI format:
```json
{
  "role": "tool",
  "tool_call_id": "call_123",
  "content": "File contents here"
}
```
