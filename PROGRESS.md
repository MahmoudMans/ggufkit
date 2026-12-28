# Implementation & Hardening Progress (`PROGRESS.md`)

Single status tracker for `ggufkit` across Bootstrap, Milestones M1–M7 (per `SPEC.md` Section 7), and Hardening Rounds 1–5.

## Phase 0 — Bootstrap & Guardrails
- [x] `SPEC.md` saved verbatim
- [x] `AGENTS.md` and `GEMINI.md` autonomous rules
- [x] `DECISIONS.md` and `PROGRESS.md` tracking docs
- [x] `Cargo.toml` matching `SPEC.md` blueprint (`edition = "2021"`, `license = "MIT OR Apache-2.0"`, dependencies, `[[bench]]`)
- [x] `.gitignore` updated (`*.gguf`, `.DS_Store`, `*.profraw`)
- [x] Crate skeleton (`src/lib.rs`, `src/main.rs`, `src/cli.rs`, `src/error.rs`, `benches/kernels_bench.rs`)
- [x] Quality gates passing (`cargo fetch`, `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings`, `cargo test`, `cargo bench --no-run`)

## Milestones (M1–M7)
- [x] **M1 — Zero-Copy GGUF v2/v3 Parser**: `gguf/{header,value,tensor,reader}.rs`, `tests/synthetic_gguf.rs` test helper. Parses synthetic `.gguf` and real `.gguf` headers instantaneously; rejects invalid magic/version/overflow counts cleanly.
- [x] **M2 — Fit Calculator & Integrity Verifier**: `fit.rs`, `verify.rs`, CLI `fit` and `verify` (with `--json`). Exact KV-cache and weight math matches hand calculation; `verify` detects overlapping or truncated tensor ranges.
- [x] **M3 — `ratatui` Inspector TUI**: `tui.rs` (3 tabs: Overview/Fit, KV Browser with search, Tensor Breakdown with layer filter & bar chart). Opens multi-GB `.gguf` in < 50 ms with minimal RAM.
- [x] **M4 — Quantization & Math Kernels**: `quant.rs` (F32, F16, Q8_0, Q4_0 + Q4_K) + `ops.rs` (`matvec`, `rmsnorm`, `rope`, `softmax`, `silu`) + `tests/quant_accuracy.rs`. Matches `f64` reference within `< 1e-4`.
- [x] **M5 — Llama / Qwen2 Forward Pass + KV-Cache**: `model/{config,kv_cache,llama}.rs`, `sampler.rs`, `tests/forward_pass.rs`. Tiny 2-layer synthetic model passes `f64` logits and KV-cache incremental equivalence tests.
- [x] **M6 — Embedded BPE Tokenizer & `run`**: `tokenizer.rs` (SentencePiece + GPT-2/Qwen byte BPE + `StreamingDecoder`), `run` & `tokenize` streaming CLI with graceful `SIGINT`, `tests/tokenizer_and_run.rs`, `Q4_K` integration. Generates deterministic streaming output on Llama and Qwen2 GGUFs.
- [x] **M7 — Parallel Optimization, NEON & Benchmarks**: `rayon` row parallelism (`MATVEC_PAR_THRESHOLD = 64`), `aarch64` NEON `float64x2_t` FMA dot kernels verified against scalar, `bench` CLI (`--threads 1,4,8`), full Criterion `benches/kernels_bench.rs`, and `README.md`.

## Hardening Rounds (1–5)
- [x] **Round 1 — Spec Compliance & Full E2E Matrix** (`tests/round1_spec_matrix.rs`): Audited every requirement in `SPEC.md` Sections 4.1–4.7, 5, 6, and 8. Fixed 10 spec-compliance and edge-case bugs with atomic commits and regression tests: (1) `gguf/reader.rs` all-integer `general.alignment` support, (2) `gguf/tensor.rs` centralized GGML `dims[0]` row-width block divisibility check in `TensorInfo::byte_size()` (preventing invalid 2D quantized tensors from passing `fit`/`tensor_data` or polluting `verify` byte totals/overlaps), (3) `fit.rs` exact `u128` 85% verdict boundary, `Int8`/`Int16` metadata support, strict `general.architecture` type check, and finite decode ceiling guard, (4) `fit.rs` exact `u128` `compute_safe_budget` (fixing `100 GiB @ 29%/57%/58%` `-1 B` truncation) and rejecting overflowing `--ram-gb`, (5) `fit.rs` rejecting zero `block_count`/`embedding_length`, validating fallback `{arch}.vocab_size`, and preferring 2D padded `token_embd.weight` `dims[1]` over `tokenizer.ggml.tokens.len()` to match `ModelConfig`, (6) `verify.rs` flagging duplicate metadata keys (`DuplicateMetadataKey`) and duplicate tensor names (`DuplicateTensor`), (7) `tui.rs` exact `fit::classify_verdict` RAM gauge color thresholds, headroom-adjusted no-fit RAM gauge fallback, and architecture fallback consistency, and (8) `cli.rs` `--repeat-last-n` recent window flag (default `64`) on `run`. Added 7 CLI end-to-end matrix tests (`tests/round1_spec_matrix.rs`) covering all 6 subcommands, GGUF v2 & v3 value types `0..=12`, all 29 `GgmlType` entries (`0..=30`), Llama `F32`/`F16`/`Q8_0`/`Q4_0`/`Q4_K` + Qwen2 `Q8_0` (QKV bias + GQA + tied output), 70B `gemma2` fit matrix, verify checks (alignment, 1D/2D block divisibility, bounds, overlaps, duplicates, `--sha256`), EOS/bias/repeat-window behaviors, and corrupt/overflowing input exit codes. **Test count:** `136` passing (`75` unit + `61` integration, `0` warnings, `0` ignored).
- [ ] **Round 2 — Mathematical & Numerical Precision Audit** (`tests/round2_math_audit.rs`)
- [ ] **Round 3 — Adversarial Fuzzing, Hostile GGUFs & Safety Audit** (`tests/round3_fuzz_safety.rs`)
- [ ] **Round 4 — TUI Stress, Tokenizer Torture, Zero-Copy Latency & Concurrency** (`tests/round4_tui_tok_perf.rs`)
- [ ] **Round 5 — Clean-Room Release Audit, 3-Way Review & Sign-Off** (`AUDIT_REPORT.md`)
