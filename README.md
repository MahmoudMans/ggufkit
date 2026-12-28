# `ggufkit` — GGUF Memory Calculator, Inspector & Pure-Rust Inference Engine

`ggufkit` is a single, 100% pure-Rust CLI and TUI tool for inspecting, verifying, sizing, and running GGUF models locally—with **zero** Ollama, **zero** llama.cpp, and **zero** Python dependencies.

- **License:** MIT OR Apache-2.0
- **Platforms:** macOS (including Apple Silicon `aarch64` NEON) & Linux
- **Cost / External Keys:** \$0, 100% local & offline

## Highlights

- **Zero-copy GGUF v2/v3 parser:** Opens multi-GB `.gguf` headers and tensor directories instantaneously via `memmap2`, with strict bounds checking, checked arithmetic, recursion depth limits, and strict `BOOL` (`0`/`1`) validation.
- **Truthful memory-fit calculator (`fit`):** Sums exact tensor weight bytes directly from the GGUF directory and computes exact KV-cache + activation scratch RAM across context lengths (`2k → 128k`) and KV precisions (`F16`, `Q8_0`, `Q4_0`), plus optional memory-bandwidth decode ceiling estimates and `--json` export.
- **Integrity & SHA-256 verifier (`verify`):** Checks `tensor_data_start` and tensor offsets for alignment, element-count block divisibility, file bounds, sorted-sweep byte-range overlaps (including nested overlaps), and optional streaming `sha2::Sha256` digests.
- **Interactive 3-tab `ratatui` TUI (`inspect`):** Overview & Memory Fit (model summary, RAM gauge, quantization mix bar chart, color-coded fit matrix), searchable Metadata KV Browser with expandable array preview, and filterable/sortable/layer-grouped Tensor Breakdown.
- **Pure-Rust CPU transformer inference engine (`run` / `tokenize` / `bench`):** Runs Llama and Qwen2-architecture models with `F32`, `F16`, `Q8_0`, `Q4_0` (split-nibble), and `Q4_K` (256-elem / 144-byte super-blocks), embedded SentencePiece & GPT-2/Qwen/SmolLM2 BPE tokenization, `StreamingDecoder` for multi-byte UTF-8, RMSNorm, dual-mode RoPE (interleaved & half-split), GQA, KV-cache, SwiGLU FFN, tied `output.weight` fallback, optional QKV biases, `ChaCha8Rng` sampling, `rayon` row-parallel `matvec`, and `aarch64` NEON `float64x2_t` FMA dot products.

## Build

Requires a stable Rust toolchain (Edition 2021):

```bash
cargo build --release
```

The compiled binary is at `./target/release/ggufkit`.

## CLI Usage

### 1. Memory & KV-Cache Fit Calculator (`fit`)

```bash
# Auto-detect host RAM (75% safe headroom on macOS, 80% on Linux/other)
ggufkit fit model.gguf

# Override target RAM/VRAM, headroom %, bandwidth (GB/s), and emit JSON
ggufkit fit model.gguf --ram-gb 16 --headroom-pct 75 --bandwidth-gbs 100 --json
```

Exact formulas:
- `weights_bytes` = sum of `(num_elements / block_elems) * block_bytes` across all tensors
- `head_dim = key_length.unwrap_or(embedding_length / n_heads)`
- `kv_cache_bytes = 2 * n_layers * n_kv_heads * head_dim * ctx_len * bytes_per_elem`
  - `F16`: `2.0` bytes/elem
  - `Q8_0`: `34.0 / 32.0 = 1.0625` bytes/elem
  - `Q4_0`: `18.0 / 32.0 = 0.5625` bytes/elem
- `scratch_bytes = batch_size * n_embd * 4 * 6 + vocab_size * 4 + n_heads * ctx_len * 4` (`batch_size = 1`)
- `total_bytes = weights_bytes + kv_cache_bytes + scratch_bytes`
- Verdicts: `FITS` (`<= 0.85 * safe_budget`), `TIGHT` (`<= safe_budget`), `OOM` (`> safe_budget`)

### 2. Interactive Inspector (`inspect`)

```bash
ggufkit inspect model.gguf
```

Keybindings:
- `1` / `2` / `3`, `Tab` / `Shift+Tab`, `←` / `→`: switch tabs
- `j` / `k` / `↑` / `↓` / `PgUp` / `PgDn` / `g` / `G`: scroll/navigate
- `/`: live substring search (`Enter` to keep, `Esc` to clear) on Metadata KV and Tensors tabs
- `Enter` / `Space`: toggle expandable preview pane for long strings/arrays on Metadata KV tab
- `s`: cycle sort order (`Offset`, `Size desc`, `Name`, `Dtype`) on Tensors tab
- `l`: cycle layer filter (`All`, `Globals`, `blk.0..blk.N`) on Tensors tab
- `q` / `Esc` / `Ctrl+C`: quit cleanly (terminal raw mode & alternate screen always restored via RAII guard)

### 3. Integrity & Checksum Verifier (`verify`)

```bash
ggufkit verify model.gguf
ggufkit verify model.gguf --sha256
ggufkit verify model.gguf --sha256 --json
```

Exits with status `0` when all structural checks pass and non-zero on any alignment, block divisibility, bounds, overlap, or parsing failure.

### 4. Tokenization Debugger (`tokenize`)

```bash
ggufkit tokenize model.gguf "Hello world!"
ggufkit tokenize model.gguf "Hello world!" --no-bos
```

Prints tokenizer model, vocab size, BOS/EOS metadata, token IDs, token types, raw pieces, and decoded text.

### 5. Pure-Rust Streaming Inference (`run`)

```bash
ggufkit run model.gguf \
  --prompt "Explain Rust ownership in two sentences." \
  --max-tokens 128 \
  --ctx-size 2048 \
  --temp 0.0 \
  --top-k 40 \
  --top-p 0.9 \
  --repeat-penalty 1.1 \
  --repeat-last-n 64 \
  --seed 42 \
  --threads 8
```

Generated UTF-8 tokens stream immediately to `stdout` (flushed per token). Generation stops cleanly on `eos_token_id`, `--max-tokens`, `ctx_size` exhaustion, or `Ctrl+C` (`SIGINT`), and prints stats to `stderr`:

```text
prefill: X.XX tok/s | decode: Y.YY tok/s | ctx: Z / max
```

### 6. Kernel & Model Throughput Benchmark (`bench`)

```bash
ggufkit bench model.gguf --tokens 64 --threads 1,4,8
```

Runs `matvec` bandwidth and prefill/decode `tok/s` benchmarks using isolated `rayon::ThreadPool` instances for each requested thread count.

## Supported Quantization Formats

Inspection (`inspect`), fit calculation (`fit`), and verification (`verify`) recognize the full GGML type table (`F32`, `F16`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `Q8_1`, `Q2_K`–`Q8_K`, `IQ2_XXS`–`IQ4_XS`, `I8`–`I64`, `F64`, `IQ1_M`, `BF16`).

Inference kernels (`run` / `bench`) support:

| Format | Block Elements | Block Bytes | Notes |
| --- | --- | --- | --- |
| `F32` | 1 | 4 | IEEE 754 `f32` LE (`aarch64` NEON `float64x2_t` FMA + scalar fallback) |
| `F16` | 1 | 2 | IEEE 754 `f16` LE via `half::f16` |
| `Q8_0` | 32 | 34 | `[d: f16][qs: [i8; 32]]` (`aarch64` NEON + scalar fallback) |
| `Q4_0` | 32 | 18 | Split-nibble layout (`0..16` low, `16..32` high; `aarch64` NEON + scalar fallback) |
| `Q4_K` | 256 | 144 | 6-bit packed scales/mins super-block (`aarch64` NEON + scalar fallback) |

All fused dot kernels accumulate in `f64` (including `float64x2_t` FMA on `aarch64`) to preserve numerical accuracy under intra-block cancellation and `Q4_K` offset cancellation.

## Repository Layout

```text
src/
├── main.rs            # CLI entry point & POSIX SIGINT RAII guard
├── lib.rs             # Public crate exports
├── cli.rs             # clap definitions & fit/verify/run/tokenize/bench runners
├── error.rs           # GgufError enum (thiserror)
├── fit.rs             # Memory, KV-cache & bandwidth fit calculator
├── verify.rs          # Alignment, bounds, overlap & streaming SHA-256 verifier
├── tui.rs             # 3-tab ratatui inspector & TerminalGuard
├── quant.rs           # F32/F16/Q8_0/Q4_0/Q4_K dequant, quant & scalar/NEON dot kernels
├── ops.rs             # matvec (rayon), rmsnorm, softmax, silu, swiglu, dual-mode RoPE
├── tokenizer.rs       # SentencePiece & GPT-2/Qwen/SmolLM2 BPE + StreamingDecoder
├── sampler.rs         # ChaCha8Rng greedy, top-k, top-p & repeat-penalty sampler
├── gguf/              # Zero-copy GGUF v2/v3 header, value, tensor & memmap2 reader
└── model/             # Llama/Qwen2 config, pre-allocated KvCache & forward pass
benches/
└── kernels_bench.rs   # Criterion benchmarks (matvec & core ops)
tests/                 # 100% offline test suites using synthetic tempdir() fixtures
```

## Testing & Benchmarking

All automated tests run 100% offline using synthetic GGUF fixtures generated inside `tempfile::tempdir()` (no `.gguf` files are committed to git):

```bash
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test
cargo bench --no-run
cargo bench -- --test   # fast Criterion smoke check
cargo bench            # full Criterion benchmark run
```

Free open-weight models suitable for optional manual end-to-end checks (publicly downloadable, no API keys): SmolLM2-135M-Instruct (`Q8_0` / `Q4_0`), Qwen2.5-0.5B-Instruct (`Q8_0` / `Q4_0`), TinyLlama-1.1B-Chat (`Q4_0`).

## License

Dual-licensed under [MIT](https://opensource.org/licenses/MIT) or [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0).
