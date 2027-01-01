# Agent guide

## Project Overview

`agent-driver-rs` is a Rust library providing a unified abstraction over multiple LLM providers (Anthropic, OpenAI, Bedrock, OpenRouter, Ollama) with streaming completions, dynamic tool registration, mutable system prompts, and robust task tracking with cascading cancellation.

## Quick Start

Use `README.md` as the canonical source for first-run setup, feature flags,
environment variables, and the run/test cheat sheet. Use
`docs/manual-testing.md` for the full provider smoke-test checklist.

## Architecture

Use `docs/ARCHITECTURE.md` for the canonical architecture overview and module
map. See [provider boundaries](docs/ARCHITECTURE.md#provider-boundaries) for
where shared behavior belongs. This file records contribution conventions.

## Contribution scope and process

Start with the assigned [GitHub issue](https://github.com/Shearerbeard/agent-driver-rs/issues)
or PR review. Check open PRs before changing shared types or provider interfaces.
A roadmap entry or proposed ADR alone does not authorize implementation.

Make design choices within the assigned scope and record architectural tradeoffs
in the relevant ADR. Maintainers review public contracts and defaults before
merge. Keep unrelated fixes independently reviewable and link dependencies.

GitHub issues describe independently useful changes. Use
[boardkit](https://github.com/Shearerbeard/boardkit#quick-start) for smaller
steps and review gates when useful; don't open an issue for every test or
implementation step. For a new Rust type surface, consult
[rust-holes](https://github.com/Shearerbeard/rust-holes/blob/master/CONSUMING.md)
for the type-first workflow and examples.

Agents: use boardkit, rust-holes and our
[shared skills](https://github.com/Shearerbeard/agent-skills).
Before starting work, make sure all three are installed and up to date.

These kits are optional for human contributors. No installed skill pack, private
board or wiki is required. Keep contributor-facing scope and decisions in this
repo or its GitHub records.

## Key Design Principles

### 1. Error Types First

Always define errors in `src/error.rs` before other modules. Other code depends on these.

### 2. Newtype Pattern with Validation

All domain types use newtypes with protected constructors:

```rust
// Good: Validation on construction
let model = ModelId::new("claude-sonnet-4.5")?;

// Types derive Eq + Hash when used as HashMap keys
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ToolName(String);
```

### 3. Split Locks

Separate RwLocks for independent state to avoid contention:

```rust
pub struct Session {
    system_prompt: RwLock<SystemPrompt>,  // Independent
    messages: RwLock<Vec<Message>>,        // Independent
    tools: Arc<ToolRegistry>,              // Has own lock
}
```

### 4. Streaming First

All providers implement streaming. Non-streaming via `collect()`:

```rust
let handle = provider.complete_stream(request, ctx).await?;
let response = handle.collect().await?;  // Accumulates stream
```

### 5. Cancellation Everywhere

Use `CancellationToken` from tokio-util. Providers MUST check cancellation in stream loops:

```rust
tokio::select! {
    biased;
    _ = ctx.cancellation.cancelled() => return None,
    event = stream.next() => { /* handle */ }
}
```

### 6. No Free Spawning

All tasks go through `TaskPool` with registration-before-execution guarantee.

### 7. Agent Loop = Typed Infrastructure

The agent loop (`src/agent/`) is lower-level infrastructure, not a prompting strategy:

```rust
// The loop drives: send → detect tool_use → execute → continue
let outcome = AgentLoop::new(&session)
    .with_observer(MyObserver)
    .run("Use tools to answer this")
    .await?;
```

- **Observer-driven streaming**: Loop owns the stream, forwards `TextDelta`/`ThinkingDelta` to observer
- **Tool depth counting**: Counts tool execution rounds, not model responses. Safety limit via `MaxToolDepth`
- **Re-reads registry each turn**: `continue_streaming()` snapshots tools, so tools added/removed between turns are picked up
- ReAct and other strategies compose _on top_ of this loop

## Provider Implementation Checklist

When implementing a new provider:

1. [ ] Add config in `src/config/{provider}.rs`
2. [ ] Add variant to `ProviderConfig` enum
3. [ ] Implement `Provider` trait with `complete_stream`
4. [ ] Handle rate limiting with `RetryConfig` in `src/provider/retry.rs`
5. [ ] Check `ctx.cancellation` in stream poll loop
6. [ ] Map provider errors to `ProviderError` variants
7. [ ] Add feature flag to `Cargo.toml`
8. [ ] Update `src/bin/chat.rs` to handle new provider
9. [ ] Test with live API

## Common Patterns

### Adding a new model to existing provider

```rust
// In config/{provider}.rs
pub enum ProviderModel {
    ExistingModel,
    NewModel,  // Add variant
    Custom(String),
}

impl ProviderModel {
    pub fn model_id(&self) -> &str {
        match self {
            Self::NewModel => "actual-api-model-id",
            // ...
        }
    }
}
```

### Handling provider-specific streaming formats

Each provider has different SSE formats. Parse in provider, emit standard `StreamEvent`:

```rust
// Provider receives: {"type": "content_block_delta", "delta": {"text": "Hi"}}
// Emit: StreamEvent::Delta(StreamDelta::TextDelta { text: "Hi".into() })
```

## Testing

Before committing a feature, run through `docs/manual-testing.md`. For ordinary
docs-only changes, run the relevant link/coherence checks instead of provider
smoke tests. For source changes, `make check` is the default gate.

## Contributing

### Commit conventions

Use [Conventional Commits](https://www.conventionalcommits.org/). First line lowercase, no trailing period, under 72 characters.

Format: `<type>(<optional scope>): <description>`

Types: `feat`, `fix`, `docs`, `style`, `refactor`, `perf`, `test`, `chore`

### Branch naming

`<type>/<short-description>` — e.g. `feat/gemini-provider`, `fix/bedrock-tool-loop`

### Before submitting

```bash
make check  # runs fmt, clippy, test
```

All clippy warnings must be resolved. See `LINT_WAVES.md` for the lint configuration.

### PR process

Open a PR against `master`. Include what changed and why. Link relevant ADRs if applicable.

## Architecture Decision Records

Read the relevant records in [the ADR index](docs/adr/README.md) before
architectural changes. Accepted records establish decisions; proposed records
remain under consideration. Check the implementation and linked PRs when a
record's premises are out of date.

When proposing a significant architectural change (new subsystem, protocol integration, cross-cutting concern), write an ADR first. ADRs focus on _context and consequences_, not implementation details.

## Task Tracking

Use [GitHub issues](https://github.com/Shearerbeard/agent-driver-rs/issues) and
PR reviews for assigned work. [TODO.md](TODO.md) is the broader roadmap;
[CHANGELOG.md](CHANGELOG.md) records shipped behavior. Check merged work before
treating an older roadmap item as an outstanding defect.

## Gotchas

1. **Bedrock models need inference profiles** - Modern Claude models require `BEDROCK_INFERENCE_PROFILE` env var
2. **aws_smithy_types::Document::Null** - Unit variant, not `Null(true)`
3. **OpenAI o3/o3-mini don't support streaming on Chat Completions** - The `responses` surface does stream them; capability is computed per selected surface
4. **Temperature not allowed on reasoning models** - GPT-5, o1, o3 series
5. **OpenAI Responses API is stateless** - `OPENAI_API=responses` sets `store:false`; the session owns history. Reasoning replays only via `ContentBlock::EncryptedReasoning` (needs `include: reasoning.encrypted_content`, sent when reasoning is configured)
6. **Edition 2024** - MSRV 1.94.1, `rust-toolchain.toml` pins 1.95.0
