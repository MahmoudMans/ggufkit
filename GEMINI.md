# GEMINI.md

Follow all permanent autonomous engineering rules in [`AGENTS.md`](./AGENTS.md).

## Non-Negotiable Summary
- Operate 100% autonomously: never ask questions, pause for confirmation, or wait for plan approval. Log minor design decisions in `DECISIONS.md`.
- `SPEC.md` is the single source of truth.
- Never leave `todo!()`, `unimplemented!()`, stubbed tests, or `#[ignore]` tests.
- Never panic on untrusted/malformed GGUF inputs: bounds-check every length/count before allocating, use checked arithmetic, cap array recursion depth, and validate booleans strictly (`0` or `1`).
- Watch GGML pitfalls: `dims[0]` is `ne0` (inner-most); `Q4_0` is split-nibble (`0..16` low, `16..32` high); `Q4_K` unpacks 6-bit scales/mins differently for `0..4` vs `4..8`; `qwen2` uses half-split RoPE and optional QKV biases; tied `output.weight` falls back to `token_embd.weight`; repeat penalty divides positive logits and multiplies negative logits.
- Ensure `PATH` includes `$HOME/.cargo/bin` when invoking `cargo`/`rustc`.
- Before EVERY commit, run: `cargo fmt --check && cargo clippy --all-targets -- -D warnings && cargo test` (plus `cargo bench --no-run` when benchmarks/public APIs change).
- Commit every feature/subfeature atomically with Conventional Commits and update `PROGRESS.md` after each milestone or hardening round.
