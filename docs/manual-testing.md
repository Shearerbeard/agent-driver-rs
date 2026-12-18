# Manual Testing Guide

Run through this checklist before committing a feature. Every step must pass.

## 1. Automated Checks (required, every change)

```bash
# Compile check — default features plus Bedrock
cargo check --features bedrock

# Compile check — all features together (catches conditional compilation issues)
cargo check --all-features

# Unit tests — default features plus Bedrock
cargo test --features bedrock

# Unit tests — all features
cargo test --all-features

# Clippy — default features plus Bedrock, zero warnings policy
cargo clippy --features bedrock -- -D warnings
```

If your change touches provider-agnostic code (`types/`, `agent/`, `tool/`,
`session.rs`, `streaming.rs`), also run:

```bash
cargo clippy --all-features -- -D warnings
```

## 2. Live Smoke Test — Basic Chat (required for provider changes)

Verify the active provider still works end-to-end with streaming. Anthropic is
the default in `.env.example`; Bedrock remains the primary production smoke path
when AWS credentials and `BEDROCK_INFERENCE_PROFILE` are available.

```bash
# Anthropic default from .env.example
echo "What is 2 + 2? Answer in one sentence." | \
    PROVIDER=anthropic cargo run --features anthropic --bin chat

# Bedrock production smoke path
echo "What is 2 + 2? Answer in one sentence." | \
    PROVIDER=bedrock cargo run --features bedrock --bin chat
```

Expected: streamed text appears before the token usage line, then the process
exits cleanly.

If your change touches a specific provider, test that provider too:

```bash
# Anthropic
echo "What is 2 + 2?" | PROVIDER=anthropic cargo run --features anthropic --bin chat

# OpenRouter
echo "What is 2 + 2?" | PROVIDER=openrouter cargo run --features openrouter --bin chat

# Ollama (requires local server)
echo "What is 2 + 2?" | PROVIDER=ollama cargo run --features ollama --bin chat
```

## 3. Live Smoke Test — Tool Calling (required for agent/tool/provider changes)

Verify the agent loop can call tools and send results back to the provider.

### Single tool call

```bash
echo "List the contents of the docs/adr directory" | \
    PROVIDER=bedrock cargo run --features "bedrock mcp" --bin chat -- \
    --mcp "npx -y @modelcontextprotocol/server-filesystem $(pwd)"
```

Expected:
- `[calling tool: list_directory]` appears
- `[tool list_directory done: ...]` appears (green)
- Model responds with file listing text
- `[loop done: end_turn, 1 tool iteration(s)]`

### Multi-tool call (exercises message merging)

```bash
echo "Get the file info for $(pwd)/docs/adr/README.md and also list the $(pwd)/docs/adr directory. Do both at once." | \
    PROVIDER=bedrock cargo run --features "bedrock mcp" --bin chat -- \
    --mcp "npx -y @modelcontextprotocol/server-filesystem $(pwd)"
```

Expected:
- Two `[calling tool: ...]` lines in the same iteration
- Both tools complete successfully
- Model summarizes both results
- No Bedrock `ValidationException` errors

## 4. Live Smoke Test — Image Input (required for image or provider-mapping changes)

Use any small PNG or JPEG and a vision-capable model. Run each provider you
changed.

### User image

```bash
printf '/image %s\nWhat is in this image? Answer in one sentence.\n' "$(pwd)/path/to/test.png" | \
    PROVIDER=anthropic cargo run --bin chat
```

Expected:
- `Attached image/png, N bytes. It is sent with your next message.`
- The model describes the image

Repeat the same input on the other providers. Bedrock and Ollama are not
default features:

```bash
PROVIDER=openai OPENAI_API=chat-completions cargo run --bin chat
PROVIDER=openai OPENAI_API=responses cargo run --bin chat
PROVIDER=openrouter cargo run --bin chat
PROVIDER=bedrock cargo run --features bedrock --bin chat
PROVIDER=ollama OLLAMA_MODEL=llava OLLAMA_NUM_CTX=4096 cargo run --features ollama --bin chat
```

### URL image

The provider fetches the URL, not the library. Any publicly reachable image
works, but some hosts refuse provider fetchers: Anthropic returns
`media_download_failed` for hosts whose `robots.txt` disallows it.

```bash
printf '/image https://httpbin.org/image/png\nDescribe this image.\n' | \
    PROVIDER=anthropic cargo run --bin chat
```

If the provider cannot fetch the URL, the turn fails and the message stays in
history; use `/clear` before the next test.

Expected:
- Anthropic, OpenAI and OpenRouter describe the image
- Bedrock and Ollama print an `unsupported content` error saying the provider
  has no URL form, and the next text message still works

### Rejected before sending

Replace `my-custom-model` with a real model id that is not in the library's
built-in OpenAI list, or point `OPENAI_BASE_URL` at a compatible host that
serves it. The second message needs a model that exists.

```bash
printf '/image %s\nDescribe this.\nSay hello.\n' "$(pwd)/path/to/test.png" | \
    PROVIDER=openai OPENAI_MODEL=my-custom-model OPENAI_CUSTOM_TEMPERATURE=true \
    OPENAI_CUSTOM_REASONING=false OPENAI_CUSTOM_STREAMING=true \
    cargo run --features openai --bin chat
```

Expected:
- The image turn fails with an error that names `OPENAI_CUSTOM_VISION`
- "Say hello." gets a normal reply, which shows the rejected message was not
  stored

### Tool-result image

Needs an MCP server with a tool that returns an image. The reference
`@modelcontextprotocol/server-everything` server has `get-tiny-image`; check
`/tools` if the name has changed.

```bash
echo "Call get-tiny-image and describe the colors of the image it returns." | \
    PROVIDER=anthropic cargo run --features "anthropic mcp" --bin chat -- \
    --mcp "npx -y @modelcontextprotocol/server-everything"
```

Expected:
- `[tool ... done: ... [image: image/png, N bytes]]`, with no base64 in the output
- The model describes the image

Then run the same prompt on a text-only tool format with each policy:

```bash
PROVIDER=openrouter cargo run --features "openrouter mcp" --bin chat -- \
    --tool-image-policy hoist --mcp "npx -y @modelcontextprotocol/server-everything"
```

Expected:
- `hoist`: the model describes the image
- `marker`: the model says it received a description but no image
- `error`: `[tool ... error: The tool returned an image that this provider and
  model cannot take ...]`, and the chat keeps working

## 5. Debug Logging

When something fails and the error is unclear:

```bash
RUST_LOG=debug PROVIDER=bedrock cargo run --features bedrock --bin chat
```

## Summary Checklist

Copy this into your PR or commit notes:

```
- [ ] `cargo check --features bedrock`
- [ ] `cargo check --all-features`
- [ ] `cargo test --features bedrock`
- [ ] `cargo test --all-features`
- [ ] `cargo clippy --features bedrock -- -D warnings`
- [ ] Live: basic chat smoke test
- [ ] Live: tool calling smoke test (if agent/tool/provider changed)
- [ ] Live: image input smoke test (if images or provider mapping changed)
- [ ] Phoenix: mock provider tracing test (if tracing changes)
```

## Phoenix Integration Testing

Test OpenTelemetry/Phoenix tracing integration:

```bash
# Run mock tests (no external dependencies)
cargo run --example phoenix_integration_mock --features phoenix

# Run Bedrock tests (requires AWS credentials)
cargo run --example phoenix_integration_bedrock --features "phoenix bedrock"

# Run Ollama tests (requires Ollama running)
cargo run --example phoenix_integration_ollama --features "phoenix ollama"

# Run all tests with OTel collector
./scripts/test-phoenix-integration.sh all

# Start OTel Collector
docker compose -f docker-compose.phoenix.yaml up -d

# View OTel Collector logs
docker compose -f docker-compose.phoenix.yaml logs -f phoenix
```

## Known Gotchas

- **MCP package name**: Use `@modelcontextprotocol/server-filesystem`, not the
  old `@anthropic/mcp-filesystem-server` (removed from npm).
- **macOS `/tmp`**: Symlinks to `/private/tmp`. MCP filesystem server rejects
  `/tmp` if only `/private/tmp` is allowed. Use `$(pwd)` or absolute real paths.
- **MCP no-argument tools**: Tools that take no arguments (e.g.
  `list_allowed_directories`) may fail with `expected object` validation error.
  Pre-existing MCP/model issue — not a sign your change broke something.
- **Bedrock "service error" after MCP error results**: When a tool returns an
  MCP error containing JSON/special characters, the follow-up Bedrock request
  sometimes fails with a generic "service error". Pre-existing issue — test with
  tools that succeed to get a clean signal.
