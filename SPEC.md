# ggufkit — GGUF Memory Calculator, Inspector & Pure-Rust Inference Engine

| Field | Value |
| --- | --- |
| Repository folder name | `ggufkit` |
| Crate name | `ggufkit` |
| Quick setup | `mkdir ggufkit && cd ggufkit && cargo init --name ggufkit` |
| Language | Rust (Edition 2021 / 2024, stable toolchain via rustup) |
| License & Cost | 100% FOSS (MIT / Apache-2.0 crates), $0, zero API keys, zero cloud accounts |
| Platform | macOS (great on Apple Silicon) & Linux (100% local, offline) |
| Domain | AI Systems / Model Internals / Quantization / Pure-Rust Inference |

Copy this document into your new repository as SPEC.md and follow the 7-milestone roadmap from start to finish.

## 1. Vision, Goals & Non-Goals

### Vision

`ggufkit` combines two high-value local-AI capabilities in one pure-Rust binary—with zero Ollama, zero llama.cpp, and zero Python dependencies:

- **Everyday Utility — GGUF Inspector, Verifier & Memory-Fit Calculator:** Open any multi-GB `.gguf` file instantly via zero-copy mmap, inspect metadata and tensor quantization breakdowns inside a `ratatui` TUI, verify file integrity, and calculate exact weight + KV-cache + activation RAM across context lengths (2k → 128k) and KV precisions (F16, Q8_0, Q4_0) so you know whether a model fits your Mac's unified memory before running or downloading it.
- **Pure-Rust Transformer Inference Engine:** Run small free open-weight Llama / Qwen2-architecture GGUF models (e.g., SmolLM2-135M/360M, TinyLlama-1.1B, Qwen2.5-0.5B) directly on CPU in pure Rust—implementing Q4_0, Q8_0, F16, and F32 (plus Q4_K stretch), embedded GGUF BPE tokenization, RMSNorm, RoPE, Grouped-Query Attention (GQA), KV-Cache, SwiGLU FFN, and streaming token sampling.

### Goals

- **Zero-copy inspection:** Parse headers and tensor layouts of a 70B `.gguf` file in milliseconds without loading weights into RAM.
- **Truthful memory math:** Compute exact weight bytes directly from the GGUF tensor directory and exact KV-cache bytes from `n_layers`, `n_kv_heads`, `head_dim`, and context length.
- **Accurate pure-Rust math:** Match an `f64` reference implementation (and real llama.cpp greedy output on free open-weight models) across quantization and attention kernels.
- **100% offline test suite:** Ship a synthetic GGUF fixture builder in `tests/` so every automated test runs in < 2 seconds without downloading any external model weights!

### Non-Goals (v1.0)

- Not a model trainer or fine-tuning library.
- Not a RAG / PDF / document chat application.
- Not a wrapper around llama.cpp, ollama, or candle.
- Multimodal (vision/audio encoders), GPU/Metal shaders, and Mixture-of-Experts (MoE) routing are out of scope for v1.0 (optional v2 stretch goals).

## 2. 100% Free & Open-Source Stack (Cargo.toml Blueprint)

```toml
[package]
name = "ggufkit"
version = "0.1.0"
edition = "2021"
license = "MIT OR Apache-2.0"

[dependencies]
# Zero-copy mapping, parallelism & FP16 conversion
memmap2 = "0.9"
rayon = "1"
half = "2"
# TUI, CLI, host RAM detection & sampling
ratatui = "0.29"
crossterm = "0.28"
clap = { version = "4", features = ["derive"] }
sysinfo = "0.33"
rand = "0.8"
rand_chacha = "0.3"
# Export, checksums & errors
serde = { version = "1", features = ["derive"] }
serde_json = "1"
sha2 = "0.10"
hex = "0.4"
thiserror = "2"

[dev-dependencies]
tempfile = "3"
criterion = { version = "0.5", features = ["html_reports"] }
approx = "0.5"

[[bench]]
name = "kernels_bench"
harness = false
```

Free open-weight models for optional manual end-to-end testing (all publicly downloadable without API keys, $0): SmolLM2-135M-Instruct (Q8_0 / Q4_0), Qwen2.5-0.5B-Instruct (Q8_0 / Q4_0), TinyLlama-1.1B-Chat (Q4_0).

## 3. System Architecture

(See Section 6 for repository & module structure and Section 4 for component specifications.)

## 4. Core Requirements & Exact Technical Specifications

### 4.1 GGUF v2 / v3 Binary Parser (`src/gguf/`)

All multi-byte integers are little-endian.

#### Header

```text
offset  0..4  : magic              (b"GGUF" / 0x46554747)
offset  4..8  : version            (u32: must be 2 or 3)
offset  8..16 : tensor_count       (u64)
offset 16..24 : metadata_kv_count  (u64)
```

#### Metadata KV Entries (`metadata_kv_count` items)

Each entry: `[key: GgufString][value_type: u32][value]`, where `GgufString = [len: u64][utf8_bytes]`.

Supported value types (`src/gguf/value.rs`):

- `0 = UINT8 (u8)`
- `1 = INT8 (i8)`
- `2 = UINT16 (u16)`
- `3 = INT16 (i16)`
- `4 = UINT32 (u32)`
- `5 = INT32 (i32)`
- `6 = FLOAT32 (f32)`
- `7 = BOOL (u8, validate 0 or 1)`
- `8 = STRING (GgufString)`
- `9 = ARRAY ([elem_type: u32][count: u64][elem_0..elem_count-1], recursive!)`
- `10 = UINT64 (u64)`
- `11 = INT64 (i64)`
- `12 = FLOAT64 (f64)`

(Note: Never allocate gigantic vectors unconditionally if a malicious/corrupt file claims `count = u64::MAX`; bounds-check against remaining mmap bytes first!)

#### Tensor Info Directory (`tensor_count` items)

Each entry: `[name: GgufString][n_dims: u32][dims: u64 * n_dims][ggml_type: u32][offset: u64]`.

- `offset` is relative to `tensor_data_start`: `tensor_data_start = align_up(header_end_offset, general.alignment.unwrap_or(32))`.
- Remember GGML dimension ordering is column-major / inner-most first: `dims[0]` is `ne0` (row width / input features for weight matrix `[out_dim, in_dim]`).
- Recognize full `GgmlType` enum for accurate inspection & fit calculation (`F32=0, F16=1, Q4_0=2, Q4_1=3, Q5_0=6, Q5_1=7, Q8_0=8, Q8_1=9, Q2_K=10, Q3_K=11, Q4_K=12, Q5_K=13, Q6_K=14, Q8_K=15, IQ2_XXS=16..IQ4_XS=23, BF16=30`) with exact `(block_elems, block_bytes)` table!

### 4.2 Memory & KV-Cache Fit Calculator (`src/fit.rs`)

- Reads host total & available RAM via `sysinfo::System`. Supports `--ram-gb <f64>` override (to check fit for another machine or GPU VRAM) and `--bandwidth-gbs <f64>` (optional theoretical decode ceiling estimate: `bw_gb_s / weights_gb`).
- On macOS Apple Silicon, defaults usable GPU/unified-memory safe ceiling to 75% of total RAM (configurable via `--headroom-pct`).
- Exact Formulas:
  - `weights_bytes`: exact sum of `(num_elements / block_elems) * block_bytes` across every tensor in the GGUF directory.
  - `head_dim = key_length.unwrap_or(embedding_length / n_heads)`
  - `kv_cache_bytes(ctx_len, kv_dtype) = 2 * n_layers * n_kv_heads * head_dim * ctx_len * bytes_per_elem`
    - F16: `2.0` bytes/elem
    - Q8_0: `34.0 / 32.0 = 1.0625` bytes/elem
    - Q4_0: `18.0 / 32.0 = 0.5625` bytes/elem
  - `scratch_bytes`: conservative compute buffer estimate (`batch_size * n_embd * 4 * 6 + vocab_size * 4 + n_heads * ctx_len * 4`).
  - `total_bytes = weights_bytes + kv_cache_bytes + scratch_bytes`.
- Verdict Matrix: Outputs table across context sizes `[2048, 4096, 8192, 16384, 32768, 65536, 131072]` and KV dtypes `[F16, Q8_0, Q4_0]`:
  - `FITS` if `total_bytes <= safe_budget * 0.85`
  - `TIGHT` if `total_bytes <= safe_budget`
  - `OOM` if `total_bytes > safe_budget`
- Supports `--json` export for scripting.

### 4.3 Integrity Verifier & Interactive `ratatui` Inspector (`src/verify.rs`, `src/tui.rs`)

- `ggufkit verify <model.gguf> [--sha256]`:
  - Checks `tensor_data_start` alignment.
  - Verifies every tensor's element count is divisible by its quantization `block_elems`.
  - Verifies `[abs_start, abs_end]` lies within `file_len` and detects any overlapping byte ranges between tensors after sorting by offset.
  - Optionally streams the full file through `sha2::Sha256`.
- `ggufkit inspect <model.gguf>` (`ratatui` TUI, 3 tabs):
  - `[1] Overview & Memory Fit` — Architecture, parameter count, quantization mix bar chart, host RAM gauge, and context-length fit matrix.
  - `[2] Metadata KV Browser` — Searchable (`/`) key-value table (truncates long token arrays cleanly with expandable preview).
  - `[3] Tensor Breakdown` — Filterable/sortable table of every tensor (`NAME | SHAPE | DTYPE | SIZE | OFFSET`), grouped optionally by layer (`blk.0 .. blk.N`).

### 4.4 Exact GGML Quantization Formats & Math Kernels (`src/quant.rs`, `src/ops.rs`)

All tensors remain compressed inside the mmap buffer; rows are dequantized on the fly during matrix-vector multiplication (`matvec`), keeping RAM usage tiny!

| Format | Block Elements | Block Bytes | Exact Layout & Dequantization Formula |
| --- | --- | --- | --- |
| `F32` | 1 | 4 | Direct IEEE 754 `f32` LE |
| `F16` | 1 | 2 | `half::f16::from_le_bytes(...).to_f32()` |
| `Q8_0` | 32 | 34 | `[d: f16 (2 B)][qs: [i8; 32]]` → `out[i] = d * qs[i] as f32` |
| `Q4_0` | 32 | 18 | `[d: f16 (2 B)][qs: [u8; 16]]` → Split-nibble layout! For `i in 0..16`: `out[i] = d * ((qs[i] & 0x0F) as i32 - 8) as f32; out[i + 16] = d * ((qs[i] >> 4) as i32 - 8) as f32` |
| `Q4_K` (M6 upgrade) | 256 | 144 | `[d: f16][dmin: f16][scales: [u8; 12]][qs: [u8; 128]]` — standard `Q4_K_M` super-block so most community HuggingFace GGUFs run directly |

Core Vector Ops (`src/ops.rs`):

- `matvec(out: &mut [f32], weights: QuantTensorRef<'_>, x: &[f32])` — parallelized across output rows via `rayon::par_chunks_mut` (when `out_dim >= 64`). Include clean scalar reference path and optional `#[cfg(target_arch = "aarch64")]` NEON dot-product fast path!
- `rmsnorm(out: &mut [f32], x: &[f32], weight: &[f32], eps: f32)`
- `softmax_inplace(x: &mut [f32])` (numerically stable: subtract max before exp).
- `rope_inplace(vec: &mut [f32], pos: usize, head_dim: usize, freq_base: f32, mode: RopeMode)` supporting both Llama interleaved pairs `(2i, 2i+1)` and Qwen2/NeoX half-split pairs `(i, i + head_dim/2)`.
- `silu(x: f32) -> f32 = x / (1.0 + (-x).exp())`.

### 4.5 Pure-Rust Llama / Qwen2 Transformer Forward Pass (`src/model/`)

Reads architecture keys using `{arch}.*` prefix (supporting `llama` and `qwen2`):

- `block_count`, `embedding_length`, `feed_forward_length`, `attention.head_count`, `attention.head_count_kv`, `attention.layer_norm_rms_epsilon`, `rope.freq_base`, `context_length`.
- Weight tensor mapping:
  - `token_embd.weight`
  - `output_norm.weight`
  - `output.weight` (falls back to tied `token_embd.weight` if absent!)
  - Per layer `i`: `blk.{i}.attn_norm.weight`, `blk.{i}.attn_q.weight` (+ optional `.bias`), `blk.{i}.attn_k.weight` (+ optional `.bias`), `blk.{i}.attn_v.weight` (+ optional `.bias`), `blk.{i}.attn_output.weight`, `blk.{i}.ffn_norm.weight`, `blk.{i}.ffn_gate.weight`, `blk.{i}.ffn_up.weight`, `blk.{i}.ffn_down.weight`.
- Forward pass per token at position `pos`:
  1. Dequantize row `token_id` from `token_embd.weight` into `x`.
  2. For each layer `0..n_layers`:
     - `xb = rmsnorm(x, attn_norm)`
     - `q, k, v = matvec(W_q/W_k/W_v, xb)` (+ optional bias for Qwen2)
     - Apply RoPE to each head of `q` and `k` at position `pos`
     - Store `k, v` into pre-allocated `KvCache[layer][pos]`
     - Grouped-Query Attention (GQA): For each query head `h`, map to KV head `kv_h = h / (n_heads / n_kv_heads)`; compute scaled dot products `q_h · k_kv_h[0..=pos] / sqrt(head_dim)`, apply softmax, accumulate weighted `v_kv_h[0..=pos]`.
     - `x += matvec(W_o, attn_out)` (residual)
     - `xb = rmsnorm(x, ffn_norm)`
     - SwiGLU FFN: `h = silu(matvec(W_gate, xb)) * matvec(W_up, xb)` → `x += matvec(W_down, h)` (residual).
  3. Final `rmsnorm(x, output_norm)` → `logits = matvec(W_out, x)`.

### 4.6 Embedded Pure-Rust BPE Tokenizer (`src/tokenizer.rs`)

Reads directly from GGUF metadata (no external `tokenizer.json` needed!):

- `tokenizer.ggml.model` (`"llama"` = SentencePiece score-based BPE, `"gpt2"` = byte-level merge-rank BPE).
- `tokenizer.ggml.tokens` (string array), `tokenizer.ggml.scores` (float array) or `tokenizer.ggml.merges` (string array), `tokenizer.ggml.token_type` (`1=normal, 3=control, 6=byte`), `tokenizer.ggml.bos_token_id`, `tokenizer.ggml.eos_token_id`, `tokenizer.ggml.add_bos_token`.
- **Encoding:**
  - SentencePiece mode: replace leading/internal spaces with `▁` (`\u{2581}`), repeatedly merge highest-scoring adjacent pair via min/max priority queue, fall back to `<0xNN>` byte tokens for unknown bytes.
  - GPT-2/Qwen mode: apply byte-to-unicode mapping, repeatedly merge lowest-rank adjacent pair from `merges`.
- **Decoding:** reverse `▁` / `Ġ` markers and `<0xNN>` byte fallbacks into clean UTF-8 streaming output (buffering partial multi-byte UTF-8 sequences until complete!).

### 4.7 Sampler & Streaming Generation (`src/sampler.rs`)

- Supports:
  - Greedy decoding (`--temp 0.0`)
  - Temperature scaling
  - Top-K filtering (`--top-k`)
  - Top-P nucleus filtering (`--top-p`)
  - Repetition penalty (`--repeat-penalty`, optional recent window)
  - Seeded `ChaCha8Rng` (`--seed`) for 100% reproducible generation
- Stops on `eos_token_id`, configurable `--max-tokens`, or Ctrl+C.
- Prints tokens immediately to `stdout` (`flush()` per token) and prints stats to `stderr`: `prefill: X tok/s | decode: Y tok/s | ctx: Z / max`.

## 5. Complete CLI Reference

```text
# Memory & KV-cache fit calculator (works on any GGUF architecture, even 70B!)
ggufkit fit model.gguf [--ram-gb 16] [--headroom-pct 75] [--bandwidth-gbs 100] [--json]
# Interactive 3-tab ratatui inspector
ggufkit inspect model.gguf
# Structural integrity, bounds, overlap & optional SHA-256 verification
ggufkit verify model.gguf [--sha256]
# Pure-Rust local inference (zero Ollama / llama.cpp wrapper)
ggufkit run model.gguf \
  --prompt "Explain Rust ownership in two sentences." \
  --max-tokens 128 \
  --ctx-size 2048 \
  --temp 0.0 \
  --top-k 40 --top-p 0.9 \
  --seed 42 \
  --threads 8
# Debug tokenization & token IDs
ggufkit tokenize model.gguf "Hello world!"
# Benchmark matvec kernels & prefill/decode tok/s
ggufkit bench model.gguf [--tokens 64] [--threads 1,4,8]
```

## 6. Repository & Module Structure

```text
ggufkit/
├── Cargo.toml
├── SPEC.md
├── README.md
├── benches/
│   └── kernels_bench.rs       # Criterion benchmarks (Q4_0 / Q8_0 / F16 / F32 matvec)
├── src/
│   ├── main.rs                # CLI entry point
│   ├── lib.rs                 # Public API exports
│   ├── cli.rs                 # clap subcommands
│   ├── error.rs               # GgufError enum
│   ├── fit.rs                 # Memory, KV-cache & bandwidth fit calculator
│   ├── verify.rs              # Bounds, alignment, overlap & SHA-256 verifier
│   ├── tui.rs                 # 3-tab ratatui GGUF explorer
│   ├── quant.rs               # F32, F16, Q8_0, Q4_0 (+ Q4_K) exact dequant/dot kernels
│   ├── ops.rs                 # matvec (rayon + optional NEON), rmsnorm, rope, softmax, silu
│   ├── tokenizer.rs           # SentencePiece & GPT-2/Qwen BPE tokenizer from GGUF metadata
│   ├── sampler.rs             # Greedy, temp, top-k, top-p, repeat penalty (ChaCha8Rng)
│   ├── gguf/
│   │   ├── mod.rs
│   │   ├── header.rs          # Magic, version, counts
│   │   ├── value.rs           # Typed KV values (incl. recursive arrays)
│   │   ├── tensor.rs          # GgmlType enum + exact block sizes + TensorInfo
│   │   └── reader.rs          # memmap2 zero-copy GgufFile reader
│   └── model/
│       ├── mod.rs
│       ├── config.rs          # Hyperparameters extracted for llama / qwen2
│       ├── kv_cache.rs        # Pre-allocated layer KV cache
│       └── llama.rs           # Forward pass (GQA, RoPE modes, optional QKV bias, SwiGLU)
└── tests/
    ├── synthetic_gguf.rs      # Offline generator creating valid tiny 2-layer .gguf files
    ├── quant_accuracy.rs      # Q4_0/Q8_0/F16 vs f64 reference math
    └── forward_pass.rs        # 2-layer forward pass + KV-cache equivalence + fit calc tests
```

## 7. Step-by-Step Implementation Roadmap (7 Milestones)

| Milestone | Scope | Exit Criteria |
| --- | --- | --- |
| M1 — Zero-Copy GGUF v2/v3 Parser | `gguf/{header,value,tensor,reader}.rs`, `synthetic_gguf.rs` test helper. | Parses synthetic `.gguf` and any real `.gguf` header instantaneously; rejects invalid magic/version/overflow counts cleanly. |
| M2 — Fit Calculator & Integrity Verifier | `fit.rs`, `verify.rs`, CLI `fit` and `verify` (with `--json`). | Exact KV-cache and weight math matches hand calculation; `verify` detects overlapping or truncated tensor ranges. |
| M3 — `ratatui` Inspector TUI | `tui.rs` (3 tabs: Overview/Fit, KV Browser with search, Tensor Breakdown with layer filter & bar chart). | Inspecting a real multi-GB `.gguf` opens in < 50 ms and uses minimal RAM. |
| M4 — Quantization & Math Kernels | `quant.rs` (F32, F16, Q8_0, Q4_0) + `ops.rs` (matvec, rmsnorm, rope, softmax, silu) + `quant_accuracy.rs`. | Q4_0 split-nibble & Q8_0 dot products match `f64` reference within `< 1e-4` error tolerance. |
| M5 — Llama / Qwen2 Forward Pass + KV-Cache | `model/{config,kv_cache,llama}.rs`, `sampler.rs`, `forward_pass.rs`. | Tiny 2-layer synthetic model passes exact `f64` logits test and KV-cache incremental equivalence test. |
| M6 — Embedded BPE Tokenizer & `run` (+ optional Q4_K) | `tokenizer.rs` (SentencePiece + GPT-2/Qwen byte BPE), `run` streaming CLI, optional Q4_K super-block kernel. | Generates coherent greedy text from a local open-weight SmolLM2-135M / Qwen2.5-0.5B GGUF matching llama.cpp! |
| M7 — Parallel Optimization, NEON & Benchmarks | `rayon` row parallelism, optional `aarch64` NEON dot kernel, `benches/kernels_bench.rs`, clippy, `README.md`. | `cargo test`, `cargo clippy --all-targets -- -D warnings`, and `cargo bench --no-run` all pass cleanly. |

## 8. Verification & Offline Testing Plan

### Automated Offline Tests (Zero External Model Downloads Needed)

- `tests/synthetic_gguf.rs`: Helper constructing valid GGUF v3 bytes in `tempdir()` containing metadata, tiny vocabulary, and deterministic 2-layer transformer weights encoded as F32, F16, Q8_0, and Q4_0.
- `tests/quant_accuracy.rs`:
  - Verifies Q4_0 split-nibble ordering (indices `0..16` = low nibbles, `16..32` = high nibbles—the #1 bug in custom GGML implementations!).
  - Checks fused quantized `matvec` against explicit `dequantize_to_f64` + dot product.
- `tests/forward_pass.rs`:
  - Runs a 10-token prompt token-by-token through `KvCache` and asserts final logits match a fresh no-cache reference pass within `1e-4`.
  - Asserts `fit` reports `OOM` when `--ram-gb 0.1` and `FITS` when `--ram-gb 64.0`.
  - Asserts corrupt tensor offsets fail `verify` cleanly without panic.

### Quality Gate Commands

```bash
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test
cargo bench --no-run
```
