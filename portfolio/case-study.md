# `ggufkit` — Zero-Copy GGUF Inspector, Memory-Fit Calculator & Pure-Rust LLM Inference Engine

![ggufkit Overview Composite](assets/cover.png)

## 1. Executive Overview

**`ggufkit`** (`v0.1.0`, Rust Edition 2021, `MIT OR Apache-2.0`) is a single **2.23 MiB** pure-Rust CLI, 3-tab `ratatui` TUI, and library crate for inspecting, sizing, verifying, and running GGUF models locally—with **zero** Ollama, **zero** `llama.cpp`, and **zero** Python dependencies.

Across **20 Rust source modules**, **14 direct runtime crates**, **11 Architecture Decision Records**, and **5 structured adversarial hardening rounds**, `ggufkit` bridges two traditionally separate worlds in one offline binary:

1. **Sub-50 ms Zero-Copy GGUF Tooling:** Opens a 41.89 GiB, 723-tensor sparse Llama-3-70B GGUF layout via `memmap2` in **7.29 ms** (without faulting weight payload pages into RAM), calculates exact `u128` rational RAM + KV-cache budgets across `2k → 128k` contexts and `F16`/`Q8_0`/`Q4_0` KV precisions, verifies structural alignment/bounds/overlaps/SHA-256, and exposes everything inside a keyboard-driven 3-tab terminal inspector.
2. **From-Scratch Pure-Rust CPU Transformer Engine:** Runs real open-weight Llama and Qwen2 GGUFs (`F32`, `F16`, `Q8_0`, split-nibble `Q4_0`, and 256-element `Q4_K` super-blocks) directly from memory-mapped weights using `aarch64` NEON `float64x2_t` FMA kernels, isolated `rayon` thread pools, embedded dual-mode BPE tokenizers, and a hot loop proven to allocate **0 bytes per token** via a custom `#[global_allocator]` harness. On Apple M4 Max CPU, it streams coherent greedy English from real `SmolLM2-135M-Instruct-Q8_0.gguf` at **106.67 tok/s decode** (4 threads) and scales `Q8_0` matvec **4.19×** from 7.07 to **29.63 GB/s** across 1–8 threads.

| Dimension | Verified Measure |
| --- | --- |
| Release Binary | `2.23 MiB` (`2,335,488` bytes), zero C/Python bindings |
| Surface Area | `6` CLI subcommands (`fit`, `inspect`, `verify`, `run`, `tokenize`, `bench`), `3` TUI tabs |
| Format Coverage | GGUF v2/v3 (`13` value types), `29` recognized `GgmlType` formats, `5` inference kernels |
| Safety & Verification | `175/175` offline tests (`84` unit + `91` integration across `12` test crates), `10` Criterion benches, `0` prod `.unwrap()`/`.expect()`/`panic!()`, `0` warnings |
| Local Apple Silicon Proof | `7.29 ms` 70B TUI open+init · `106.67 tok/s` SmolLM2-135M decode (4T) · `29.63 GB/s` Q8_0 matvec (8T) |

---

## 2. The Problem & Target Users

Local AI developers and ML systems engineers run into three recurring friction points when working with GGUF checkpoints on macOS Apple Silicon and Linux workstations:

1. **Memory-fit guesswork on unified memory:** Downloading a 42 GiB 70B `Q4_K_M` checkpoint only to discover that a 32k `F16` KV cache pushes total memory past macOS's 75% safe unified-memory ceiling wastes bandwidth and triggers swap thrashing or OOM kills. Existing calculators rely on rough parameter-count heuristics instead of exact GGUF tensor directories and GQA KV-cache formulas.
2. **Opaque binary files and brittle downloads:** GGUF files embed tens of thousands of vocabulary strings, Jinja chat templates, mixed quantization recipes (`Q4_K` + `Q6_K` + `F32`), and aligned byte offsets. Inspecting a multi-GB file without loading weights into RAM—or catching misaligned offsets, truncated payloads, and overlapping tensor byte ranges before deployment—usually requires ad-hoc Python scripts.
3. **Black-box C++/Python runtimes:** Production wrappers like Ollama or Python bindings hide the mechanics of quantized matrix-vector multiplication, split-nibble decoding, K-quant super-blocks, dual-mode RoPE, GQA KV-caching, and embedded BPE tokenization behind massive CMake/CUDA/Python dependency trees.

**Target users** are systems engineers, local-LLM practitioners on Apple Silicon/Linux, and ML tooling developers who want both an instant, scriptable GGUF utility (`fit`, `inspect`, `verify`, `tokenize`) and a transparent, auditable pure-Rust inference engine (`run`, `bench`) they can read, verify, and embed as a crate.

---

## 3. The Solution & Key Flows

`ggufkit` packages six cohesive subcommands inside one zero-runtime binary.

### Flow 1 — Unified 6-Command CLI Surface (`ggufkit --help`)
![CLI Overview and Quick-Start Workflow](screenshots/terminal/01-cli-overview-help.png)

All six subcommands share one validated zero-copy `GgufFile` reader (`src/gguf/`) and structured `GgufError` type (`src/error.rs`). Every CLI invocation starts in milliseconds (`6.95 ms` for `--help`), uses fallible locked writes to avoid `EPIPE` broken-pipe panics when piped into `head` or `jq`, and enables `allow_hyphen_values = true` on numeric flags so negative inputs flow cleanly into domain validation rather than confusing `clap`.

### Flow 2 — Interactive 3-Tab `ratatui` Inspector (`ggufkit inspect`)

Opening a 41.89 GiB logical, 723-tensor sparse Llama-3-70B layout maps the file read-only into virtual memory via `memmap2` and parses only the file header, metadata directory, and tensor table—without faulting the 41.89 GiB of weight payload pages into RAM. A RAII `TerminalGuard` guarantees raw mode, alternate screen, and cursor visibility are restored on normal exit or error.

- **Tab `[1] Overview & Fit` (`7.29 ms` open+init, `0.67 ms` draw):** Renders Model Summary (`70.55B params`, `80 layers`, `embd 8192`, `64/8` GQA heads, `head_dim 128`), a Host RAM gauge aligned with `fit::classify_verdict`, a Cyan weight-share `BarChart` (`Q4_K` 63%, `Q6_K` 37%, `F32`), and a scrollable `2k → 128k` × `F16`/`Q8_0`/`Q4_0` verdict table color-coded Green (`FITS`), Yellow (`TIGHT`), and Red (`OOM`).

![Interactive TUI Tab 1 Overview & Memory Fit](screenshots/terminal/02-tui-overview-fit-70b.png)

- **Tab `[2] Metadata KV` (`15.83 ms` open+init on real SmolLM2-135M):** Provides live `/` substring search across keys, types, and values (`12 / 37` matches for `/tokenizer`) and `Enter`/`Space` expandable preview panes bounded to 100 array items (`49,052 more items truncated`) and `4096` string characters—sanitizing ANSI CSI escapes, C1 control characters, and Unicode BiDi overrides across every rendered cell.

![Interactive TUI Tab 2 Metadata KV Search & Bounded Preview](screenshots/terminal/03-tui-metadata-search-preview.png)

- **Tab `[3] Tensors`:** Supports live search (`/`), 4 sort orders (`s`: `Offset`, `Size desc`, `Name`, `Dtype`), and numeric layer grouping (`l`: `All`, `Globals`, `blk.0..blk.79`). Filtering the 723-tensor 70B directory to `blk.0` sorted by descending size surfaces all 9 block tensors (`518.88 MiB`) with GGML inner-most-first `[ne0, ne1]` shapes, mixed `Q6_K`/`Q4_K`/`F32` types, and relative hex offsets.

![Interactive TUI Tab 3 Tensor Breakdown Filtered to blk.0](screenshots/terminal/04-tui-tensor-breakdown.png)

### Flow 3 — Exact Memory, KV-Cache & Bandwidth Calculator (`ggufkit fit`)

`ggufkit fit` reads exact weight sizes directly from the GGUF tensor directory across all 29 recognized `GgmlType` variants, computes KV-cache size from `(n_layers, n_kv_heads, head_dim, ctx_len, kv_dtype)`, adds conservative single-stream activation scratch (`batch_size = 1`), and optionally computes theoretical decode ceiling (`bandwidth_gbs / weights_gb_decimal`).

![Side-by-Side 64 GiB vs 96 GiB 70B Memory Fit Matrix](screenshots/terminal/05-fit-memory-matrix.png)

Comparing `--ram-gb 64` (`48.00 GiB` safe budget @ 75% headroom, `17.34 ms`) against `--ram-gb 96` (`72.00 GiB` safe budget, `13.22 ms`) immediately exposes the cliff: on 64 GiB unified memory, `41.89 GiB` weights already exceed the 85% `FITS` threshold (`40.80 GiB`), leaving every runnable cell `TIGHT` and hitting `OOM` at 32k `F16` KV; on 96 GiB, `32k F16` and even `128k Q4_0` (`53.17 GiB`) stay cleanly `FITS` at an `8.9 tok/s` ceiling (`400 GB/s`). Adding `--json` emits a deterministic 5.5 KB `serde_json` `FitReport` in `12.54 ms` with zero stderr noise for scripts and CI gates.

![Structured JSON Export from ggufkit fit --json](screenshots/terminal/06-fit-json-export.png)

### Flow 4 — Structural Integrity & Streaming SHA-256 Verifier (`ggufkit verify`)

![Pass vs Corrupt Structural Integrity and SHA-256 Verification](screenshots/terminal/07-verify-integrity-sha256.png)

`ggufkit verify` validates `tensor_data_start` and tensor offset alignment, centralized row-width block divisibility (`dims[0] % block_elems == 0`), duplicate metadata keys and tensor names, EOF bounds, and overlapping byte ranges via a sorted-sweep interval scan (catching both partial and nested overlaps). Passing `--sha256` streams the file through `sha2::Sha256` in fixed 64 KiB chunks with `EINTR` retry (`323.69 ms` on the 144.8 MB real SmolLM2 checkpoint). Structural verification of the 723-tensor 70B layout takes `12.19 ms`, while a deliberately corrupted file exits `1` in `5.87 ms` reporting misalignment, OOB truncation, and range overlap with zero panics.

### Flow 5 — Embedded Pure-Rust BPE Tokenizer Debugger (`ggufkit tokenize`)

![Embedded Pure-Rust GGUF BPE Tokenizer Debugger](screenshots/terminal/08-tokenize-bpe-debug.png)

`ggufkit tokenize` extracts `tokenizer.ggml.model`, `tokens`, `scores`/`merges`, `token_type`, `pre`, and BOS/EOS settings straight from GGUF metadata—needing no external `tokenizer.json`. On real `SmolLM2-135M-Instruct-Q8_0.gguf`, it applies `smollm` pre-tokenization and reversible 256-byte GPT-2 Unicode mapping (`Ġ` for `0x20`) in `20.08 ms`, printing exact IDs `[66, 467, 6708, 29, 9654, 452, 55, 69, 54, 23630, 17]`, token types, raw pieces, and lossless decoded UTF-8.

### Flow 6 — Pure-Rust Streaming Inference (`ggufkit run`) & Multi-Thread Benchmarks (`ggufkit bench`)

![Pure-Rust CPU Transformer Inference on Real SmolLM2-135M-Q8_0](screenshots/terminal/09-run-pure-rust-inference.png)

Running `ggufkit run` on real open-weight `SmolLM2-135M-Instruct-Q8_0.gguf` (`--prompt "Rust is a systems programming language that" --temp 0.0 --max-tokens 48 --threads 4`) streams coherent English token-by-token to `stdout` (`590.30 ms` wall time) and emits telemetry to `stderr`: `prefill: 82.24 tok/s | decode: 106.67 tok/s | ctx: 56 / 2048`. A zero-dependency POSIX `SIGINT` RAII guard (`AtomicBool`) ensures `Ctrl+C` flushes pending multi-byte UTF-8 and prints stats cleanly.

![Multi-Thread Scaling Benchmark on Apple M4 Max](screenshots/terminal/10-bench-scaling-threads.png)

`ggufkit bench --tokens 16 --threads 1,2,4,8` builds an isolated `rayon::ThreadPool` per thread count inside one process and measures both representative `matvec` bandwidth (`blk.0.ffn_gate.weight [576, 1536] Q8_0`) and full 30-layer prefill/decode throughput—scaling matvec **4.19×** (`7.07 → 29.63 GB/s`), prefill **3.33×** (`46.17 → 153.87 tok/s`), and decode **2.95×** (`45.37 → 133.69 tok/s`) on Apple M4 Max.

---

## 4. Deep Dive: Zero-Copy Systems, Quantization Math & Pure-Rust Inference

### Zero-Copy `memmap2` Layout & `QuantTensorRef<'a>` Invariants
`GgufFile::open` validates that the target path is a regular file via `stat(2)` before `File::open` and re-checks `fstat(2)` after opening before calling `unsafe { Mmap::map(&file) }`. Metadata and tensor headers are parsed via a bounds-checked little-endian `ByteCursor<'a>` that caps array recursion at `MAX_ARRAY_DEPTH = 16`, validates `BOOL` strictly as `0` or `1`, and verifies byte budgets before allocating.

When constructing `LlamaModel<'a>`, every large 2D weight matrix stays compressed inside the mmap slice as a `QuantTensorRef<'a>`. All layout invariants—supported quantization format (`F32`/`F16`/`Q8_0`/`Q4_0`/`Q4_K`), non-zero GGML inner-most dimension `ne0 = dims[0]`, row block divisibility `ne0 % block_elems == 0`, and overflow-checked `row_bytes * ne1 == data.len()`—are enforced once at construction time (ADR-005). Tiny 1D norm and optional QKV bias vectors are pre-dequantized once at load time (ADR-006), supporting `F16` norms/biases without alignment UB or per-token heap allocations.

### Exact GGML Quantization Formats (`Q4_0` Split-Nibble & `Q4_K` Super-Blocks)
All rows are dequantized on the fly during fused dot products, keeping resident RAM minimal:
- **`Q4_0` (32 elems, 18 bytes — `[d: f16][qs: [u8; 16]]`):** Implements GGML's split-nibble layout—not interleaved pairs. For `i in 0..16`, `out[i] = d * ((qs[i] & 0x0F) as i32 - 8) as f32` and `out[i + 16] = d * ((qs[i] >> 4) as i32 - 8) as f32`.
- **`Q4_K` (256 elems, 144 bytes — `[d: f16][dmin: f16][scales: [u8; 12]][qs: [u8; 128]]`):** Unpacks 6-bit sub-block scales and mins differently for sub-blocks `0..4` vs `4..8` (matching `llama.cpp`'s `get_scale_min_k4`), and evaluates `(d * sc * q - dmin * m) * x` directly per element in `f64` rather than factoring `sum(q * x)` and `sum(x)` separately—avoiding catastrophic offset cancellation when weights and activations carry large opposing signs.
- **`Q8_0` (32 elems, 34 bytes), `F16` (2 bytes via `half::f16`), and `F32` (4 bytes):** All fused dot kernels are differentially tested in `tests/quant_accuracy.rs` and `tests/round2_math_audit.rs` against clean-room `f64` and `llama.cpp` oracles within `< 1e-4` error tolerance.

### `aarch64` NEON `float64x2_t` FMA & Isolated `rayon` Parallelism
Naive `f32x4` SIMD dot accumulation would break intra-block cancellation accuracy under outlier activations. Instead, `src/quant.rs` implements `#[cfg(target_arch = "aarch64")]` NEON fast paths for `F32` (little-endian gated), `Q8_0`, `Q4_0`, and `Q4_K` using unaligned byte loads (`vld1q_u8`/`vld1q_s8`), widening integer/float conversions, and 64-bit fused multiply-add (`vfmaq_f64` over `float64x2_t` lanes). Across output rows, `ops::matvec` splits work with `rayon::par_chunks_mut` when `out.len() >= MATVEC_PAR_THRESHOLD` (`64`) and `rayon::current_num_threads() > 1`, executing inside isolated `rayon::ThreadPool` instances so `run --threads N` and `bench --threads 1,2,4,8` never fight Rayon's one-time global pool.

### Zero-Allocation Forward Loop Proven by `#[global_allocator]`
Inside `LlamaModel::forward`, every activation vector (`x`, `xb`, `xb2`, `q`, `k`, `v`, `att`, `hb`, `hb2`, `logits`) lives inside pre-allocated `ScratchBuffers`, every layer's key/value history lives inside contiguous `KvCache` (`[n_layers][max_ctx_len][kv_dim]`), GQA attention accumulates scores and weighted value strips in `f64` on the stack (`ATTN_ACCUM_STRIP = 64`), `Sampler` reuses its candidate/seen buffers, and `StreamingDecoder::push_into` writes into a reused `String`. `tests/forward_pass.rs` installs a thread-local counting `#[global_allocator]` (`CountingAlloc`) and asserts **exact `0` heap allocations** across `LlamaModel::forward` (including `KvCache::store`), `KvCache::clear`/`reset`, and `Sampler::sample` (both `Sampler::with_capacity` from the first call and `Sampler::new` in steady state).

### Dual-Mode RoPE, GQA, Tied Weights & Embedded Dual-Mode BPE
- **Architectures (`llama` & `qwen2`):** `ModelConfig` tracks `q_dim = n_heads * head_dim` independently of `n_embd` (handling explicit `attention.key_length`), applies interleaved RoPE `(2i, 2i+1)` for `llama` and half-split NeoX RoPE `(i, i + head_dim/2)` for `qwen2`, adds optional `attn_q/k/v.bias` tensors, falls back from missing `output.weight` to tied `token_embd.weight`, and clamps sampled logits to `model.vocab_size.min(tokenizer.vocab_size())` so padded Qwen2 embedding rows are never sampled.
- **Tokenizers (`src/tokenizer.rs`):** Implements both SentencePiece score-based BPE (`▁` space markers, priority-queue highest-score merges, O(1) 256-slot `<0xNN>` byte fallback) and GPT-2/Qwen2/SmolLM2/Llama-3 byte-level merge-rank BPE with pure-Rust lossless pre-tokenization (zero `regex` crate) and exclusion of `Control`/`Unused`/active `<0xNN>` entries from merge tables so literal user strings like `"<s>"` cannot forge control tokens.

---

## 5. Tech Stack & Key Trade-offs

Every major architectural boundary is documented in `DECISIONS.md` (ADR-001 through ADR-011):

| Decision | Choice Made | Trade-off & Rationale |
| --- | --- | --- |
| **Pure Rust, Zero FFI** | 14 focused Rust crates (`Cargo.toml`), zero C/C++/Python bindings | Trades peak hand-tuned CUDA/Metal GPU throughput for a `2.23 MiB` portable, auditable single binary with deterministic cross-platform builds and zero runtime setup. |
| **Exact `u128` Rational Fit Math** (ADR-009, ADR-010) | `u128` rational comparisons & IEEE 754 dyadic percentage decoding | Slightly more code than `bytes as f64 * 0.85`, but eliminates boundary drift (`60.0 * 0.85 < 51.0`) and precision loss above `2^53` bytes. |
| **`f64` Accumulation & `float64x2_t` NEON** (ADR-005, ADR-008) | `vfmaq_f64` NEON + `f64` `rmsnorm`/`softmax`/`swiglu`/`rope`/GQA | Halves theoretical SIMD lane width vs `f32x4`, but eliminates intra-block and `Q4_K` offset cancellation so quantized kernels match `f64` oracles `< 1e-4` while still scaling `4.19×` across threads. |
| **Zero-Copy 2D Matrices vs Pre-Dequantized 1D Vectors** (ADR-006) | `QuantTensorRef<'a>` for 2D projections; load-time `Vec<f32>` for 1D norms/biases | Tiny one-time load-time RAM cost (tens of KiB), but avoids unaligned `F32` casts, transparently supports `F16` norms/biases, and keeps the hot loop allocation-free. |
| **Isolated `rayon::ThreadPool`** (ADR-008, ADR-011) | Per-call pool capped at `MAX_THREADS = 1024` | Avoids Rayon's irreversible global pool lock so `bench --threads 1,2,4,8` works in one process while preventing hostile `--threads` OOM/registry panics. |
| **100% Offline Synthetic Fixtures** (ADR-002) | Deterministic `tempfile::tempdir()` GGUF builder; zero `.gguf` blobs in git | Keeps the repo lean and runs all `175` tests completely offline in seconds, supplemented by clean-room verification against real open-weight `SmolLM2-135M-Instruct-Q8_0.gguf`. |

---

## 6. Real Engineering Challenges Solved

Five adversarial hardening rounds (`AUDIT_REPORT.md`) uncovered and eliminated subtle systems and numerical bugs that unit happy-paths routinely miss:

### 1. `Q4_K` Offset Cancellation, SwiGLU Subnormal Underflow & `f16` Scale Preservation (M4/M7 & Round 2)
Under adversarial outlier activations, factoring `Q4_K` dot products loses precision via opposing-sign offset cancellation, so M4 (ADR-005) and M7 (ADR-008) accumulate `(d * sc * q - dmin * m) * x` directly per element in scalar `f64` and `aarch64` NEON `float64x2_t` FMA. Hardening Round 2 (ADR-010) then uncovered three deeper numerical bugs against clean-room `f64` and `llama.cpp` oracles: `ops::swiglu_inplace` cast `silu(gate)` to `f32` before multiplying by `up` (causing subnormal precision loss/underflow on negative gates with large `up`), `quantize_row_{q8_0,q4_0,q4_k}` flushed low-amplitude blocks (`1e-6`..`4e-7`) to zero on `f16` scale underflow, and `quant.rs` gated `vec_dot_f32_neon` imports without `target_endian = "little"`. Promoting `swiglu_inplace` multiplication to `f64` via `silu_f64`, falling back to signed subnormal `f16` scales (`±2^-24` when block peak reaches `>= 0.5 * 2^-24`) with `sc_q = 1` retention in `Q4_K`, and scoping `vec_dot_f32_neon` to little-endian `aarch64` resolved every discrepancy.

### 2. IEEE 754 `f64` Fit-Budget Drift & Top-P 1-ULP Nucleus Leaks (Rounds 1 & 2)
Three distinct floating-point edge bugs surfaced under exhaustive sweeps: `60.0 * 0.85 < 51.0` misclassified exact 85% `FITS` boundaries as `TIGHT`; `(pct * 100.0).fract() == 0.0` missed 1,146 of 9,999 two-decimal percentages (e.g., `75.1%`, `0.55%`) and lost byte precision above `2^53`; and dividing softmax weights by `sum` before Top-P truncation caused `1/n` downward rounding on non-power-of-two uniform distributions (`n = 12, 14, 20, 24, 30, 48, 60`) to retain an extra token at exact dyadic `top_p` (`0.25`, `0.5`, `0.75`). Replacing floating thresholds with exact `u128` rational/dyadic arithmetic and evaluating Top-P against unnormalized mass (`cumsum >= f64::from(top_p) * weight_sum`) before a single normalization pass fixed all three cleanly.

### 3. Hostile GGUF DoS, POSIX FIFO Hangs, `EPIPE` Panics & TUI Escape Injection (Rounds 3 & 4)
Auditing every `unsafe` block, allocation, and I/O site caught adversarial failure modes: corrupt GGUFs passing `min_bytes <= remaining` could trigger multi-GB speculative `Vec::with_capacity` allocations before failing on element 0; passing a named pipe (POSIX FIFO) hung `File::open` indefinitely; piped stdout (`ggufkit ... | head`) panicked `println!` on `EPIPE`; and malicious GGUF metadata could inject ANSI/C1/BiDi terminal escapes or overflow `ratatui::widgets::BarChart` `u64` scaling. Fixes included capping initial parser pre-allocations at `4096` + fallible `try_reserve_exact`, pre-open `stat(2)` + post-open `fstat(2)` regular-file guards, fallible locked stdout/stderr writes, `0..=100` BarChart clamping, `4096`-char preview bounds, ANSI/C1/BiDi sanitization across all 3 tabs, and eliminating 100% of production `.unwrap()`, `.expect()`, and `panic!()` calls.

### 4. Sub-50 ms Zero-Copy 70B Open Latency & Per-Tensor Allocation Removal (Round 4)
Profiling 70B sparse layouts (`723` tensors, `41.89 GiB`, `128,256` vocabulary tokens) exposed unnecessary per-tensor `String` allocations inside `fit::extract_model_memory_stats` and `tui::summarize_tensors_fallback`. Switching `tui::summarize_tensors_fallback` to `BTreeMap<&'static str, _>` and `fit::extract_model_memory_stats` to borrowed `by_type.get_mut(info.ggml_type.name())` lookups eliminated per-tensor allocation churn, driving measured 70B TUI open+init down to **7.29 ms** and CLI `fit` to **10.88–17.34 ms**, locked in by a `< 50 ms` integration test gate in `tests/round4_tui_tok_perf.rs`.

---

## 7. Resume & LinkedIn Highlights

- **Engineered `ggufkit`, a 2.23 MiB pure-Rust GGUF inspector, memory-fit calculator, and CPU LLM inference engine** with zero C, Ollama, `llama.cpp`, or Python dependencies (`20` modules, `14` runtime crates, `MIT OR Apache-2.0`).
- **Built a zero-copy `memmap2` GGUF v2/v3 parser and 3-tab `ratatui` TUI** that opens 41.89 GiB / 723-tensor 70B model layouts in **7.29 ms** and computes exact `u128` rational RAM + KV-cache matrices (`2k–128k` × `F16`/`Q8_0`/`Q4_0`) across all 29 GGML quantization types.
- **Implemented from-scratch Llama & Qwen2 CPU inference** (`F32`, `F16`, `Q8_0`, split-nibble `Q4_0`, `Q4_K` super-blocks, GQA, dual-mode RoPE, SwiGLU, embedded SentencePiece & GPT-2/Qwen2/SmolLM2 BPE) with `aarch64` NEON `float64x2_t` FMA kernels and isolated Rayon pools—reaching **106.67 tok/s decode** and **4.19× matvec scaling (29.63 GB/s)** on real `SmolLM2-135M-Q8_0` (Apple M4 Max).
- **Proved 0-byte per-token heap allocation in the autoregressive hot loop** via a custom counting `#[global_allocator]` harness over pre-allocated `KvCache`, `ScratchBuffers`, stack attention accumulators, and reusable streaming UTF-8 decode buffers.
- **Executed 5 structured adversarial hardening rounds** catching and fixing 25+ numerical, fuzzing, FIFO/TOCTOU, `EPIPE`, and terminal-sanitization defects—delivering **0 production `.unwrap()`/`panic!()`**, **175/175 offline tests**, **10 Criterion benchmarks**, **11 ADRs**, and **0 `clippy`/`rustdoc` warnings**.
