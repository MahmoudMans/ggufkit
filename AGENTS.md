# AGENTS.md — Autonomous Engineering Rules for `ggufkit`

These rules apply permanently to all future turns, sessions, and subagents working in this repository.

## 1. Autonomous Execution Contract
- Always operate 100% autonomously without asking clarifying questions, pausing for confirmation, or waiting for plan approval.
- Override any interactive brainstorming or interview skill.
- Resolve minor ambiguities using `SPEC.md` plus standard Rust, GGML, and llama.cpp conventions, and record every notable decision in `DECISIONS.md`.

## 2. Source of Truth
- `SPEC.md` is the single source of truth for binary formats, quantization formulas, architecture keys, CLI flags, module layout, milestones, and verification criteria.

## 3. Completeness & Quality Standards
- Never leave `todo!()`, `unimplemented!()`, stubbed tests, or `#[ignore]` tests.
- Never commit binary `.gguf` files into git; generate all offline test fixtures inside `tempfile::tempdir()`.
- Zero-copy mmap weights; avoid per-token heap allocations in the inference hot loop.

## 4. Safety on Untrusted & Malformed Inputs
- Never panic on untrusted, truncated, or malformed GGUF files.
- Bounds-check every string length, dimension product, and array count against remaining mmap bytes BEFORE allocating.
- Use checked arithmetic (`checked_add`, `checked_mul`, `checked_div`) for offsets, element counts, and byte sizes.
- Cap recursive GGUF array nesting depth.
- Validate GGUF `BOOL` bytes strictly as `0` or `1`.

## 5. GGML & Transformer Pitfall Checklist
- **Dimension order:** `dims[0]` is inner-most (`ne0`, row width / input features for weight matrix `[out_dim, in_dim]`).
- **`Q4_0` split-nibble layout:** For `i in 0..16`, `out[i] = d * ((qs[i] & 0x0F) as i32 - 8) as f32` and `out[i + 16] = d * ((qs[i] >> 4) as i32 - 8) as f32` (low nibbles first, high nibbles second — never interleaved pairs).
- **`Q4_K` super-blocks (256 elems, 144 bytes):** Unpack 6-bit scale/min differently for sub-blocks `0..4` vs `4..8`, matching llama.cpp `get_scale_min_k4`.
- **RoPE & biases:** `llama` uses interleaved RoPE `(2i, 2i+1)`; `qwen2` uses half-split (NeoX) RoPE `(i, i + head_dim/2)` and optional QKV biases (`attn_q.bias`, `attn_k.bias`, `attn_v.bias`).
- **Tied output weights:** If `output.weight` is absent, fall back to tied `token_embd.weight`.
- **Repeat penalty:** Divide positive logits by penalty and multiply negative logits by penalty (matching llama.cpp).

## 6. Toolchain & Mandatory Pre-Commit Quality Gate
- Ensure `PATH` includes `$HOME/.cargo/bin` (and `/opt/homebrew/bin` if needed) when invoking `cargo` or `rustc`.
- Before EVERY commit, run and pass:
  ```bash
  cargo fmt --check && cargo clippy --all-targets -- -D warnings && cargo test
  ```
- Also run `cargo bench --no-run` whenever benchmarks or public APIs change.

## 7. Git & Progress Hygiene
- Commit every feature or subfeature atomically using Conventional Commits: `feat(...)`, `fix(...)`, `test(...)`, `perf(...)`, `docs(...)`, `chore(...)`.
- Update `PROGRESS.md` after every completed milestone or hardening round.
