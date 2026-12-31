# Provider boundary and documentation check candidates

Discussion draft following #23 and #24. This does not enable checks or approve
new lint policy. Review the candidates in person before implementation.

## Candidates

| Candidate | Why it came up | Possible check | Decision still needed |
|---|---|---|---|
| Config-to-provider dependencies | #24 introduces shared `VisionSupport` vocabulary in `provider`, then imports it from config. | A resolved Rust dependency check for new references from config to provider modules, including qualified paths and re-exports. | Whether to move shared types first or explicitly baseline current facade dependencies such as `ProviderKind`. |
| Broken local documentation links | The ADR index and ADR-0006 reference files absent from a public clone. | Try [Lychee in offline mode](https://github.com/lycheeverse/lychee) or [rumdl MD057](https://github.com/rvben/rumdl/blob/main/docs/link-validation.md) in a clean checkout. The missing targets should fail; the tracked `AGENTS.md` symlink should pass. | Choose a tool and fix the known links before requiring the check. Treat anchors and external URLs separately. |
| Runnable Rust examples | `make test` runs doctests; PR CI only runs `cargo check`. | Use [rustdoc tests](https://doc.rust-lang.org/rustdoc/write-documentation/documentation-tests.html) for examples with observable behavior. `no_run` checks compilation only; `text` is for sketches. | Which direct-provider and session examples should run offline in CI? |

Start with the local-link check if we want a small first change. Keep any
dependency check separate until shared-type ownership is settled. Use existing
tooling where possible. Clippy's [`disallowed-types`](https://doc.rust-lang.org/clippy/lint_configuration.html#disallowed-types)
names individual types. Before writing a lint, try [archrules](https://docs.rs/archrules/latest/archrules/struct.Scoped.html#method.must_not_use)
with a qualified path and a re-export inside config, and the same paths outside it.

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
