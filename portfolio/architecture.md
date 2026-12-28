# `ggufkit` — System & Module Architecture

`ggufkit` is structured as a single zero-FFI Rust crate (`20` source files in `src/`, `14` direct runtime dependencies, `0` C/Python bindings) built around one central invariant: **parse GGUF metadata and tensor directories once over a read-only `memmap2` mapping, validate every layout bound upfront, and operate zero-copy with zero per-token heap allocations in the inference hot loop.**

---

## 1. End-to-End Architecture Diagram

```mermaid
flowchart LR
    File["GGUF v2/v3 File on Disk"] --> Guard["stat + fstat Regular-File Guard"]
    Guard --> Mmap["memmap2 Read-Only Mmap (Zero-Copy Backing)"]

    subgraph parser["Zero-Copy Parser (src/gguf/)"]
        Header["header.rs: Magic, Version, ByteCursor"]
        Value["value.rs: 13 GgufValueTypes, max depth 16, BOOL 0/1"]
        Tensor["tensor.rs: 29 GgmlTypes, ne0 Block Checks"]
        Reader["reader.rs: GgufFile, Pre-Alloc Cap 4096, align_up"]
        Header --> Value --> Tensor --> Reader
    end

    Mmap --> Header

    subgraph tooling["Inspection, Sizing and Integrity Tooling"]
        Fit["fit.rs: Exact u128 RAM + 2k..128k KV Matrix + --json"]
        Verify["verify.rs: Alignment, Bounds, Duplicates, Overlap Sweep, 64 KiB SHA-256"]
        Tui["tui.rs: 3-Tab ratatui App, ANSI/BiDi Sanitizer, TerminalGuard"]
    end

    subgraph engine["Pure-Rust CPU Inference Engine"]
        Tok["tokenizer.rs: SentencePiece + GPT-2/Qwen/SmolLM BPE + StreamingDecoder"]
        Quant["quant.rs: QuantTensorRef + F32/F16/Q8_0/Q4_0/Q4_K + aarch64 NEON f64 FMA"]
        Ops["ops.rs: Isolated Rayon matvec, rmsnorm, softmax, SwiGLU, Dual-Mode RoPE"]
        Model["model/: ModelConfig, Pre-Allocated KvCache, ScratchBuffers, LlamaModel"]
        Sampler["sampler.rs: Repeat Penalty, Temp, Top-K, Unnormalized Top-P, ChaCha8Rng"]
        Quant --> Ops
        Quant --> Model
        Ops --> Model
    end

    subgraph entry["CLI Entry and Dispatch Shell (src/main.rs, src/cli.rs)"]
        Main["main.rs: Command Dispatch, POSIX SIGINT RAII Guard, Fallible Locked I/O"]
        Cli["cli.rs: clap Commands + execute_run, execute_tokenize, execute_bench"]
        Main --> Cli
    end

    Reader --> Fit
    Reader --> Verify
    File --> Verify
    Reader --> Tui
    Fit --> Tui

    Reader --> Tok
    Reader --> Quant
    Reader --> Model

    Main --> Reader
    Main --> Fit
    Main --> Verify
    Main --> Tui

    Cli --> Tok
    Cli --> Quant
    Cli --> Ops
    Cli --> Model
    Cli --> Sampler
```

---

## 2. Streaming Autoregressive Token Loop

```mermaid
sequenceDiagram
    participant CLI as CLI execute_run
    participant Tok as Tokenizer and StreamingDecoder
    participant Model as LlamaModel (Zero-Copy mmap)
    participant Ops as Ops and Quant (NEON f64 FMA + Rayon)
    participant Buffers as Pre-Allocated KvCache and ScratchBuffers
    participant Samp as Sampler (ChaCha8Rng)
    participant IO as Locked Stdout and Stderr

    CLI->>Tok: encode(prompt, add_bos_token)
    Tok-->>CLI: prompt_tokens (validated against model vocab_size)
    CLI->>Model: new_kv_cache(effective_ctx) and new_scratch(effective_ctx)
    Model->>Buffers: allocate KvCache and ScratchBuffers via try_reserve_exact
    CLI->>Samp: Sampler::with_capacity(config, active_vocab)

    loop Prefill each prompt_token at pos = 0..prompt_len
        CLI->>Model: forward(tok, pos, kv_cache, scratch) [optional isolated Rayon pool]
        Model->>Ops: dequantize_row(token_id) from token_embd.weight into scratch.x
        loop Layers 0..n_layers
            Model->>Ops: rmsnorm, matvec(Wq, Wk, Wv), optional QKV bias
            Model->>Ops: rope_inplace(q, k, pos, Interleaved or HalfSplit)
            Model->>Buffers: KvCache.store(layer, pos, k, v)
            Model->>Buffers: read keys_range and values_range[0..=pos] for GQA head
            Note over Model: f64 GQA dot scores scaled by 1/sqrt(head_dim)
            Model->>Ops: softmax_inplace(att_scores)
            Note over Model: f64 stack-strip (64) weighted V accumulation
            Model->>Ops: matvec(Wo) + residual, rmsnorm, SwiGLU (Wgate, Wup, Wdown) + residual
        end
        Model->>Ops: final rmsnorm, matvec(output.weight or tied token_embd.weight)
        Model-->>CLI: scratch.logits slice (0 heap allocations)
    end

    loop Decode until EOS, max_tokens, effective_ctx, or SIGINT
        CLI->>Samp: sample(logits[..active_vocab], recent_tokens)
        Note over Samp: Deduplicated repeat penalty, greedy or f64 temp + Top-K + unnormalized Top-P
        Samp-->>CLI: next_token
        alt next_token equals eos_token_id
            Note over CLI: Stop loop cleanly with StopReason::Eos
        else emit and advance
            CLI->>Tok: push_into(next_token, piece_buf)
            Note over Tok: Buffers incomplete multi-byte UTF-8 sequences until valid
            Tok-->>CLI: completed UTF-8 bytes in reused piece_buf
            CLI->>IO: stdout.write_all(piece_buf) and flush() per token
            opt generated < max_tokens, pos + 1 < effective_ctx, and not interrupted
                CLI->>Model: forward(next_token, pos, kv_cache, scratch)
                Model-->>CLI: scratch.logits slice (0 heap allocations)
            end
        end
    end

    CLI->>Tok: flush_into(piece_buf)
    Tok-->>CLI: trailing buffered UTF-8 in piece_buf
    CLI->>IO: stdout.write_all(piece_buf) and flush()
    CLI->>IO: stderr prefill tok/s, decode tok/s, ctx used / max
```

---

## 3. Module Breakdown

| Module | Primary Types & Entrypoints | Responsibility & Invariants |
| --- | --- | --- |
| **`src/gguf/`** (`mod.rs`, `header.rs`, `value.rs`, `tensor.rs`, `reader.rs`) | `GgufFile`, `GgufHeader`, `ByteCursor`, `GgufValue`, `GgufValueType`, `GgmlType`, `TensorInfo`, `align_up` | Zero-copy GGUF v2/v3 parser over `memmap2::Mmap` (or owned test bytes). Pre-open `stat(2)` + post-open `fstat(2)` reject FIFOs/devices; caps untrusted pre-allocations at `4096` with `try_reserve`; bounds array recursion at `MAX_ARRAY_DEPTH = 16`; validates `BOOL` strictly as `0`/`1`; recognizes all `29` `GgmlType` variants (`0..=30`); enforces `dims[0] % block_elems == 0` centrally inside `TensorInfo::byte_size()`. |
| **`src/fit.rs`** | `FitOptions`, `FitReport`, `ModelMemoryStats`, `QuantBreakdown`, `KvDtype`, `FitVerdict`, `calculate_fit`, `compute_safe_budget`, `classify_verdict` | Computes exact `weights_bytes` from the GGUF tensor directory, exact KV-cache bytes across `[2k..128k]` × `[F16, Q8_0, Q4_0]`, single-stream activation scratch (`batch_size = 1`), and optional decimal-GB bandwidth decode ceilings. Uses exact `u128` rational comparisons (`total * 100 <= budget * 85`) and IEEE 754 dyadic percentage decoding to eliminate floating-point boundary drift. |
| **`src/verify.rs`** | `VerifyReport`, `VerifyIssue`, `verify_gguf`, `verify_gguf_file`, `compute_file_sha256` | Validates `tensor_data_start` and tensor offset alignment, `dims[0]` block divisibility, EOF bounds, duplicate metadata keys, duplicate tensor names, and byte-range overlaps (partial and nested) via a sorted-sweep interval scan. Optional `--sha256` streams files in fixed `64 KiB` chunks with `EINTR` retry and non-blocking regular-file checks. |
| **`src/tui.rs`** | `App`, `Tab`, `InputMode`, `TensorSort`, `LayerFilter`, `TerminalGuard`, `draw`, `run_tui` | Interactive 3-tab `ratatui` inspector (`[1] Overview & Fit`, `[2] Metadata KV`, `[3] Tensors`). Pure testable state decoupled from terminal I/O (`TestBackend`-verified), RAII `TerminalGuard` for raw-mode/alt-screen cleanup, `0..=100` clamped `BarChart` percentages, `100`-item / `4096`-char bounded previews, numeric `blk.<n>` layer filtering, and full ANSI/C1/BiDi control-character sanitization. |
| **`src/quant.rs`** | `QuantTensorRef<'a>`, `dequantize_row_*`, `quantize_row_*`, `vec_dot_*`, `mod neon` | Zero-copy validated tensor views (`ne0 = dims[0]`, `ne1 = dims[1]`) enforcing format, alignment, and exact slice length at construction time. Implements `F32`, `F16`, `Q8_0`, split-nibble `Q4_0`, and 256-elem/144-B `Q4_K` super-blocks (`get_scale_min_k4`). Accumulates in `f64` across scalar paths and `#[cfg(target_arch = "aarch64")]` NEON `float64x2_t` FMA (`vfmaq_f64`) kernels, with subnormal `f16` (`±2^-24`) quantization scale preservation. |
| **`src/ops.rs`** | `matvec`, `rmsnorm`, `softmax_inplace`, `rope_inplace`, `RopeMode`, `silu`, `swiglu_inplace`, `build_thread_pool`, `with_threads` | Allocation-free transformer math kernels. Parallelizes `matvec` via `rayon::par_chunks_mut` when `out.len() >= MATVEC_PAR_THRESHOLD` (`64`) inside isolated `rayon::ThreadPool` instances capped at `MAX_THREADS = 1024`. Uses `f64` accumulation for `rmsnorm`, `softmax_inplace`, `swiglu_inplace`, and dual-mode RoPE (`Interleaved` vs `HalfSplit`). |
| **`src/model/`** (`mod.rs`, `config.rs`, `kv_cache.rs`, `llama.rs`) | `ModelArchitecture`, `ModelConfig`, `KvCache`, `ScratchBuffers`, `LayerWeights<'a>`, `LlamaModel<'a>` | Extracts validated `llama` and `qwen2` hyperparameters (tracking `q_dim = n_heads * head_dim` separately from `n_embd` and inferring `vocab_size` from padded `token_embd.weight`). Keeps 2D weights zero-copy inside mmap, pre-dequantizes 1D norms/optional QKV biases at load time, supports tied `output.weight` fallback, allocates `KvCache` and `ScratchBuffers` fallibly via `try_reserve_exact`, and executes GQA with stack `ATTN_ACCUM_STRIP = 64` `f64` accumulators. |
| **`src/tokenizer.rs`** | `Tokenizer`, `TokenizerModel`, `TokenType`, `StreamingDecoder`, `gpt2_bytes_to_unicode` | Loads vocabularies, scores/merges, token types, pre-tokenizer hints (`gpt-2`/`gpt2`, `smollm`/`smollm2`, `qwen2`, `llama-bpe`/`llama3`), and BOS/EOS config directly from GGUF metadata. Supports SentencePiece (`▁` + O(1) 256-slot `<0xNN>` table) and byte-level BPE while excluding `Control`/`Unused`/active `<0xNN>` tokens from merge lookups. `StreamingDecoder::push_into`/`flush_into` reuses caller buffers and holds partial multi-byte UTF-8 sequences until complete. |
| **`src/sampler.rs`** | `Sampler`, `SamplerConfig`, `argmax_greedy`, `apply_repeat_penalty` | Seeded `ChaCha8Rng` sampler supporting greedy (`temp <= 0.0`), temperature scaling, Top-K truncation, unnormalized-mass Top-P nucleus filtering (`cumsum >= top_p * weight_sum` eliminating `1/n` ULP bias), and deduplicated trailing-window repetition penalty (`repeat_last_n`, dividing positive logits and multiplying non-positive logits). Reuses pre-allocated scratch buffers for zero per-token allocations. |
| **`src/cli.rs` & `src/main.rs`** | `Cli`, `Commands`, `RunOptions`, `BenchOptions`, `execute_run`, `execute_tokenize`, `execute_bench`, `SigintGuard` | `src/cli.rs` defines the `clap` derive `Cli`/`Commands` structs (with `allow_hyphen_values = true` on float flags) and the `execute_run`, `execute_tokenize`, and `execute_bench` runners; `src/main.rs` opens `GgufFile`, dispatches `fit`/`inspect`/`verify` directly and `run`/`tokenize`/`bench` through `cli`, installs the zero-dependency async-signal-safe POSIX `SIGINT` RAII guard, and performs fallible locked stdout/stderr writes (eliminating `EPIPE` panics). |
| **`src/error.rs` & `src/lib.rs`** | `GgufError`, `Result<T>` | Unified `thiserror` error taxonomy covering I/O, magic/version, EOF, UTF-8, strict `BOOL`, bounds/overflow, alignment, overlap, unsupported quant/architecture, inference, tokenizer, and CLI argument validation. Re-exports all subsystems as a library crate. |

---

## 4. Safety Boundaries, Memory Model & Verification Harness

- **Zero-Copy Lifetime Coupling:** `LlamaModel<'a>` and `LayerWeights<'a>` borrow `QuantTensorRef<'a>` views directly from `&'a GgufFile`, making use-after-unmap impossible at compile time while keeping resident weight RAM proportional only to pages touched by active layers.
- **Fail-Closed Untrusted Input Handling:** Every parser length, array count, dimension product, and buffer allocation is checked via `checked_add`/`checked_mul` and fallible `try_reserve`/`try_reserve_exact`. Zero `.unwrap()`, `.expect()`, or `panic!()` calls exist in production code across all 20 `src/` files.
- **Offline Verification & Benchmark Architecture:** `175` automated tests (`84` unit tests in `src/` + `91` integration tests across `12` test crates in `tests/` sharing `tests/common/mod.rs`) synthesize deterministic GGUF v2/v3 fixtures inside `tempfile::tempdir()`, covering clean-room `f64`/`llama.cpp` math parity, `GlobalAlloc` zero-allocation proofs (`tests/forward_pass.rs`), hostile fuzz/FIFO/truncation safety (`tests/round3_fuzz_safety.rs`), `< 50 ms` sparse 70B latency (`tests/round4_tui_tok_perf.rs`), and `10` Criterion kernel benchmarks (`benches/kernels_bench.rs` using `iter_batched_ref`).
