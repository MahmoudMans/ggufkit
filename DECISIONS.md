# Architecture & Design Decisions (`DECISIONS.md`)

This log records autonomous engineering decisions made while implementing `ggufkit` against `SPEC.md`.

## ADR-001: Standardize on Rust Edition 2021
- **Status:** Accepted (Phase 0)
- **Context:** `cargo init` created `Cargo.toml` with `edition = "2024"`, while `SPEC.md` Section 2 specifies `edition = "2021"` (and the overview table notes `Edition 2021 / 2024`).
- **Decision:** Standardize on `edition = "2021"` to match the `SPEC.md` `Cargo.toml` blueprint cleanly and avoid edition-2024 lint or macro compatibility divergence across crates and environments.

## ADR-002: Offline Synthetic Test Fixtures
- **Status:** Accepted (Phase 0)
- **Context:** Automated tests must run in < 2 seconds completely offline without downloading external weights.
- **Decision:** Synthesize all test `.gguf` files deterministically in `tempfile::tempdir()`. Exclude `*.gguf` from version control via `.gitignore`.

## ADR-003: Commit `Cargo.lock` for Binary Reproducibility
- **Status:** Accepted (Phase 0)
- **Context:** `ggufkit` is primarily distributed and run as a binary CLI crate.
- **Decision:** Track `Cargo.lock` in git so offline builds, CI, and future hardening rounds resolve identical dependency versions.

## ADR-004: Memory-Fit Units, Default Headroom, and Batch Size
- **Status:** Accepted (Milestone 2)
- **Context:** `SPEC.md` Section 4.2 specifies `--ram-gb`, `--bandwidth-gbs`, 75% macOS unified-memory safe ceiling, and a `batch_size` term in `scratch_bytes`.
- **Decision:** Treat `--ram-gb` and memory reporting in binary GiB (`1024^3` bytes) matching OS RAM reporting, treat `--bandwidth-gbs` against decimal model weight GB (`10^9` bytes) matching vendor memory bandwidth specs, default `headroom_pct` to `75.0%` on macOS and `80.0%` on Linux/other platforms, and use `batch_size = 1` for single-stream decode fit estimation.

## ADR-005: Validated `QuantTensorRef` Invariants and `f64` Accumulation in Math Kernels
- **Status:** Accepted (Milestone 4)
- **Context:** Quantized matrix-vector kernels and transformer ops run in the inference hot loop and must never allocate per token or panic on malformed GGUF tensors while maintaining `< 1e-4` agreement against an `f64` reference, even under intra-block cancellation or outlier activations.
- **Decision:** Enforce all tensor invariants (`SupportedQuant`, non-zero 1D/2D dims, `ne0 % block_elems == 0`, overflow-checked `row_bytes * ne1 == data.len()`) when constructing `QuantTensorRef<'a>`, allowing `ops::matvec` to remain zero-allocation and free of unreachable quant branches. Accumulate every lane in `f64` inside scalar `vec_dot_*` (including direct `(d * sc * q - dmin * m) * x` accumulation for `Q4_K` to avoid factored offset cancellation), accumulate sum-of-squares and normalization in `f64` in `rmsnorm` and `softmax_inplace` (returning uniform `NaN` on `+inf`/`NaN`), compute RoPE angles and 2D rotations in `f64`, and reject non-finite inputs while clamping large finite block scales to `f16::MAX` in `quantize_row_{q8_0,q4_0,q4_k}`.

## ADR-006: Zero-Copy 2D Weights, Pre-Dequantized 1D Vectors, Explicit `q_dim`, and Deduplicated Repeat Penalty
- **Status:** Accepted (Milestone 5)
- **Context:** Real-world Llama and Qwen2/Qwen2.5 GGUFs may store 1D norm/bias tensors as `F32` or `F16` (potentially at arbitrary alignment), pad `token_embd.weight` `dims[1]` beyond `tokenizer.ggml.tokens.len()`, specify explicit `attention.key_length` where `q_dim = n_heads * head_dim != n_embd`, and repeat tokens multiple times inside the repetition penalty window.
- **Decision:** Keep all 2D weight matrices zero-copy as `QuantTensorRef<'a>` directly inside the mmap buffer while dequantizing tiny 1D norm and optional QKV bias vectors once at model-load time (avoiding alignment UB and supporting `F16` norms/biases with zero per-token allocations). Prefer `token_embd.weight` `dims[1]` over `tokenizer.ggml.tokens` when inferring `vocab_size` so padded embedding tables match tensor shapes. Track `q_dim = n_heads * head_dim` separately from `n_embd` (sizing `ScratchBuffers.q` and `ScratchBuffers.xb2` to `q_dim`), accumulate GQA attention scores and value sums in `f64` using stack-allocated 64-element strips, and deduplicate unique token IDs in the trailing `repeat_last_n` window inside `Sampler` (matching llama.cpp's single-application repeat penalty semantics) with reusable scratch buffers and `f64` temperature-scaled softmax subtracting `max_logit` before dividing by `temp`.

## ADR-007: Embedded BPE Token Filtering, Conditional Pre-Tokenization, Clamped Context/Vocab, and Zero-Dependency `SIGINT`
- **Status:** Accepted (Milestone 6)
- **Context:** Real-world Llama and Qwen2/SmolLM2 GGUFs embed SentencePiece or GPT-2 byte-level BPE metadata with control/byte tokens, optional `tokenizer.ggml.pre` splitting hints, padded embedding rows exceeding `tokenizer.ggml.tokens.len()`, and diverse `context_length` limits, while `Cargo.toml` stays strictly faithful to `SPEC.md` Section 2 (no extra `regex` or `ctrlc` dependencies).
- **Decision:** Exclude `Control`, `Unused`, and active SentencePiece `<0xNN>` byte-fallback tokens (including non-`Byte`-typed `<0xNN>` fallback entries) from the BPE merge lookup table so literal user text such as `"<s>"` or `"<0x41>"` never merges into control or byte-fallback tokens, track `<0x00>..=<0xFF>` byte tokens consistently across encode and decode in an O(1) 256-slot table, and emit a single `<unk>` per unknown SentencePiece symbol when `<0xNN>` byte tokens are absent. Only strip a single leading SentencePiece dummy space in `decode()` when `add_space_prefix` is enabled and the first non-empty non-control token starts with `▁` (preserving explicit `<0x20>` byte tokens and streaming continuation boundaries). Apply mode-specific pure-Rust lossless pre-tokenization matching GPT-2 (`gpt-2`/`default`), SmolLM2 (`smollm`/`smollm2`), Qwen2 (`qwen2`), and Llama-3 (`llama-bpe`/`llama3`) splitting rules when `tokenizer.ggml.pre` specifies a known mode, falling back to direct whole-string byte-level BPE when absent, and reject malformed multi-space merge entries. In `ggufkit run`, validate prompt token IDs against `model.config().vocab_size` before buffer allocation, clamp `--ctx-size` to `model.config().context_length`, clamp sampled logits to `model.config().vocab_size.min(tokenizer.vocab_size())` so padded Qwen2 embedding rows can never be sampled, reuse a pre-allocated decode buffer via `StreamingDecoder::push_into`/`flush_into` to avoid per-token heap allocations, and handle Unix `Ctrl+C` (`SIGINT`) with a minimal async-signal-safe `AtomicBool` RAII guard over POSIX `signal()` so generation flushes `StreamingDecoder`, emits valid UTF-8, and prints stats to `stderr` cleanly.

## ADR-008: Isolated Rayon Pools and `aarch64` NEON `float64x2_t` FMA Kernels
- **Status:** Accepted (Milestone 7)
- **Context:** `ggufkit bench --threads 1,4,8` must benchmark multiple thread counts in one process, while Rayon's global thread pool can only be initialized once. On `aarch64`, naive `f32x4` NEON dot accumulation would regress intra-block cancellation and `Q4_K` offset-cancellation accuracy established in ADR-005.
- **Decision:** Provide `ops::build_thread_pool(n)` / `ops::with_threads(opt, f)` building isolated `rayon::ThreadPool` instances, parallelize `ops::matvec` via `par_chunks_mut` when `out.len() >= 64` and `rayon::current_num_threads() > 1`, and implement `#[cfg(target_arch = "aarch64")]` NEON dot-product fast paths for `F32`, `Q8_0`, `Q4_0`, and `Q4_K` using `float64x2_t` FMA (`vfmaq_f64`) with unaligned byte loads (`vld1q_u8` / `vld1q_s8`), preserving full `f64` accuracy and agreement with scalar fallback kernels within `< 1e-4`.

## ADR-009: Exact `u128` Fit Verdict Boundaries, Row-Width Block Verification, and CLI `--repeat-last-n`
- **Status:** Accepted (Hardening Round 1)
- **Context:** Hardening Round 1 identified minor spec-compliance edge cases: IEEE 754 `f64` multiplication by `0.85` underestimates exact 85% thresholds (e.g. `60.0 * 0.85 < 51.0`), `verify` allowed 2D quantized tensors with non-divisible `dims[0]` when `dims[0] * dims[1]` was divisible, `general.alignment` and `fit` metadata readers omitted narrower GGUF integer types, the TUI Host RAM gauge marked exact `100%` (`TIGHT`) as `Red`, and `SPEC.md` Section 4.7's repetition penalty recent window (`repeat_last_n`) was hardcoded to `64` in `ggufkit run`.
- **Decision:** Classify `FITS` using exact `u128` rational arithmetic (`total * 100 <= budget * 85`) in both `fit::classify_verdict` and the TUI RAM gauge; check `dims[0] % block_elems == 0` in `verify::verify_gguf_file`; accept all 8 GGUF integer scalar variants consistently across `reader.rs`, `fit.rs`, `model/config.rs`, and `tokenizer.rs`; and expose `--repeat-last-n` (default `64`, matching llama.cpp and `SamplerConfig::default()`) on `ggufkit run` and `RunOptions`.
