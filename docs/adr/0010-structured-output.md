# ADR-0010: Request structured output for a single completion

**Status:** Proposed
**Date:** 2026-12-31
**Deciders:** Project maintainers
**Context tags:** [provider] [streaming] [validation]

## Context

A caller extracting an invoice number needs more than valid JSON. Both
`{"invoice":"0042"}` and `{"invoice":42}` parse, but only the first preserves
the leading zeros. The caller needs a way to request a schema that requires
a string, even when it calls `Provider::complete_stream` directly.

[`CompletionConfig`](../../src/provider.rs) has no response schema.
[`OpenAiConfig::structured_output`](../../src/config/openai.rs) is a boolean
that neither OpenAI request builder reads. It cannot describe the expected
answer.

## Decision drivers

- The driver MUST check the final model and API after request overrides.
  A caller who asks for a schema MUST NOT silently get plain text or a
  weaker JSON guarantee.
- A caller MUST be able to request one completion without registering a tool
  or running an agent loop.
- Only the caller may request another completion to repair an invalid
  answer. Existing [rate-limit retries](../ARCHITECTURE.md#retry-logic)
  still apply.

## Decision

We propose an optional JSON Schema on each completion request. The driver
would send it through the target API's native schema field only when the
selected model supports the requested schema on that API. Otherwise the
driver would return an explicit error before sending the request.
Requests without a schema keep their current behavior.

The same model can need different request fields. OpenAI uses
[`response_format` in Chat Completions and `text.format` in Responses](https://developers.openai.com/api/docs/guides/migrate-to-responses/).
[Anthropic Messages](https://platform.claude.com/docs/en/build-with-claude/structured-outputs)
uses `output_config.format`. [Bedrock Converse](https://docs.aws.amazon.com/bedrock/latest/userguide/structured-output.html)
uses `outputConfig.textFormat`. These examples describe the APIs. They
do not establish support for every model or SDK version.

[Ollama](https://ollama.com/blog/structured-outputs) accepts a schema in
`format`. For [OpenRouter](https://openrouter.ai/docs/features/structured-outputs),
the selected endpoint also matters. A route that can drop the schema
cannot meet this contract.

### When an answer is complete

Today [`collect()`](../../src/streaming.rs) can return `Ok` when a stream
ends without `StreamEvent::Completed`. Even a complete JSON object at that
point could be a partial answer.

For schema requests the driver MUST report an incomplete response if the
stream ends without a provider-confirmed completion. Both streaming and
collection must distinguish a normal finish from a refusal or truncation.
Return tool calls to the caller as tool requests, never as schema matches.
Only after a normal finish does the caller parse the answer and validate
it against the original schema.

If the provider rejects a schema that passed local checks, return the
provider error. The driver must not retry without the schema. A schema
does not disable tool execution in `AgentLoop`. For extraction without
tool side effects, call the provider directly without offering tools.

## Alternatives

- Prompt for JSON and validate it in the application. This works with more
  models, but callers lose native constraints and have to repeat provider
  checks to use them where available.
- Force a tool call and read its arguments as the answer. This can work on
  some targets, but it changes a text answer into a tool request. An agent
  loop could try to execute it. This proposal rules out that fallback.

## Consequences

Callers can switch between supported targets without rewriting requests.
They still own parsing and recovery. The driver can reject a request to an
unknown gateway even when the upstream model supports the schema. Adding
support requires evidence for that route and its schema restrictions.

Before implementation, maintainers need to decide how to retire the unused
OpenAI flag without breaking callers that construct the public config.

See [issue #8](https://github.com/Shearerbeard/agent-driver-rs/issues/8)
and [provider boundaries](../ARCHITECTURE.md#provider-boundaries).
