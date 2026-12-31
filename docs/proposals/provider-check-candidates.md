# Provider boundary and documentation check candidates

Discussion draft following #23 and #24. This does not enable checks or approve
new lint policy. Review the candidates in person before implementation.

## Candidates

| Candidate | Why it came up | Possible check | Decision still needed |
|---|---|---|---|
| Config-to-provider dependencies | #24 introduces shared `VisionSupport` vocabulary in `provider`, then imports it from config. | A resolved Rust dependency check for new references from config to provider modules, including qualified paths and re-exports. | Whether to move shared types first or explicitly baseline current facade dependencies such as `ProviderKind`. |
| Broken local documentation links | The ADR index and ADR-0006 reference files absent from a public clone. | Validate relative Markdown links against tracked files, including symlink targets. Keep anchors and external URLs separate. | Fix the known links before making the check required; choose tooling and anchor support. |
| Runnable Rust examples | Validation must work for direct provider callers as well as sessions. | Put runnable API examples in doctests so `cargo test` checks them. Mark schematic snippets as `text`. | Which examples are actual usage contracts, and which are intentionally incomplete sketches. |

Start with the local-link check if we want a small first change. Keep any
dependency check separate until shared-type ownership is settled. Use existing
tooling where possible; no custom lint framework is proposed.

## Behaviors that need tests, not lexical lints

- Preserve tool-call/result identity across system messages and history limits.
- End an interrupted stream with an error rather than successful completion.
- Reject unsupported model options before transport, including request overrides.
- Keep image bytes and signed URL credentials out of surfaced errors and observers.

These are provider and history contracts. Checking for a function name, role
string or redaction call would not prove them.

The crate already denies `wildcard_enum_match_arm`,
`allow_attributes_without_reason`, and `clone_on_ref_ptr`; don't add duplicate
rules. [ADR-0007](../adr/0007-codex-style-lint-tooling-adoption.md) owns the
existing lint policy and [LINT_WAVES.md](../../LINT_WAVES.md) records adoption.

No file-length caps, forbidden-phrase lists or wording heuristics are proposed.
Review scope and provider deduplication remain design judgments.
