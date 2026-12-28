//! Command-line interface definitions and execution helpers for `ggufkit`.

use std::io::Write;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use clap::{Parser, Subcommand};

use crate::error::{GgufError, Result};
use crate::gguf::GgufFile;
use crate::model::{KvCache, LlamaModel, ScratchBuffers};
use crate::ops;
use crate::quant::QuantTensorRef;
use crate::sampler::{argmax_greedy, Sampler, SamplerConfig};
use crate::tokenizer::{StreamingDecoder, TokenType, Tokenizer};

/// GGUF memory calculator, inspector, verifier, and pure-Rust inference engine.
#[derive(Debug, Parser)]
#[command(
    name = "ggufkit",
    version,
    about = "GGUF memory calculator, inspector, verifier, and pure-Rust inference engine"
)]
pub struct Cli {
    /// Selected subcommand.
    #[command(subcommand)]
    pub command: Commands,
}

/// Supported `ggufkit` CLI subcommands.
#[derive(Debug, Subcommand)]
pub enum Commands {
    /// Calculate memory, KV-cache, and theoretical bandwidth fit for a GGUF model.
    Fit {
        /// Path to the `.gguf` model file.
        model: PathBuf,
        /// Override host RAM (or target VRAM) capacity in GiB.
        #[arg(long, allow_hyphen_values = true)]
        ram_gb: Option<f64>,
        /// Safe usable percentage of total RAM (default: 75% on macOS, 80% on other platforms).
        #[arg(long, allow_hyphen_values = true)]
        headroom_pct: Option<f64>,
        /// Optional memory bandwidth in GB/s for theoretical decode ceiling estimate.
        #[arg(long, allow_hyphen_values = true)]
        bandwidth_gbs: Option<f64>,
        /// Emit machine-readable JSON output.
        #[arg(long)]
        json: bool,
    },

    /// Launch the interactive 3-tab ratatui GGUF inspector.
    Inspect {
        /// Path to the `.gguf` model file.
        model: PathBuf,
    },

    /// Verify GGUF alignment, block divisibility, bounds, tensor overlaps, and optional SHA-256.
    Verify {
        /// Path to the `.gguf` model file.
        model: PathBuf,
        /// Stream the full file through SHA-256.
        #[arg(long)]
        sha256: bool,
        /// Emit machine-readable JSON output.
        #[arg(long)]
        json: bool,
    },

    /// Run pure-Rust CPU transformer inference on a Llama or Qwen2 GGUF model.
    Run {
        /// Path to the `.gguf` model file.
        model: PathBuf,
        /// Input prompt text.
        #[arg(long)]
        prompt: String,
        /// Maximum number of new tokens to generate.
        #[arg(long, default_value_t = 128)]
        max_tokens: usize,
        /// Context window length (KV-cache capacity).
        #[arg(long, default_value_t = 2048)]
        ctx_size: usize,
        /// Sampling temperature (`<= 0.0` enables greedy decoding).
        #[arg(long, default_value_t = 0.0, allow_hyphen_values = true)]
        temp: f32,
        /// Top-K sampling cutoff.
        #[arg(long, default_value_t = 40)]
        top_k: usize,
        /// Top-P nucleus sampling threshold.
        #[arg(long, default_value_t = 0.9, allow_hyphen_values = true)]
        top_p: f32,
        /// Repetition penalty factor.
        #[arg(long, default_value_t = 1.1, allow_hyphen_values = true)]
        repeat_penalty: f32,
        /// Trailing token window length for repetition penalty (`0` disables penalty).
        #[arg(long, default_value_t = 64)]
        repeat_last_n: usize,
        /// Deterministic RNG seed for `ChaCha8Rng`.
        #[arg(long, default_value_t = 42)]
        seed: u64,
        /// Number of worker threads for parallel matvec.
        #[arg(long)]
        threads: Option<usize>,
    },

    /// Debug embedded GGUF tokenization and print token IDs, raw pieces, and decoded text.
    Tokenize {
        /// Path to the `.gguf` model file.
        model: PathBuf,
        /// Text to tokenize.
        text: String,
        /// Do not prepend BOS even when `tokenizer.ggml.add_bos_token` is true.
        #[arg(long)]
        no_bos: bool,
    },

    /// Benchmark matvec kernels and prefill/decode throughput.
    Bench {
        /// Path to the `.gguf` model file.
        model: PathBuf,
        /// Number of decode tokens to benchmark.
        #[arg(long, default_value_t = 64)]
        tokens: usize,
        /// Comma-separated list of thread counts to benchmark (e.g. `1,4,8`).
        #[arg(long, value_delimiter = ',')]
        threads: Option<Vec<usize>>,
    },
}

/// Execution parameters for [`execute_run`].
#[derive(Debug, Clone)]
pub struct RunOptions {
    /// Input prompt text.
    pub prompt: String,
    /// Maximum number of newly generated tokens.
    pub max_tokens: usize,
    /// Requested KV-cache context size (clamped to the model's `context_length`).
    pub ctx_size: usize,
    /// Sampling temperature (`<= 0.0` selects greedy argmax).
    pub temp: f32,
    /// Top-K sampling cutoff (`0` disables top-K filtering).
    pub top_k: usize,
    /// Top-P nucleus probability threshold in `(0.0, 1.0]`.
    pub top_p: f32,
    /// Repetition penalty factor (`1.0` disables repetition penalty).
    pub repeat_penalty: f32,
    /// Trailing token window length for repetition penalty (`0` disables penalty).
    pub repeat_last_n: usize,
    /// Deterministic RNG seed for `ChaCha8Rng`.
    pub seed: u64,
    /// Optional worker thread count for rayon thread pool execution.
    pub threads: Option<usize>,
}

impl Default for RunOptions {
    fn default() -> Self {
        Self {
            prompt: String::new(),
            max_tokens: 128,
            ctx_size: 2048,
            temp: 0.0,
            top_k: 40,
            top_p: 0.9,
            repeat_penalty: 1.1,
            repeat_last_n: 64,
            seed: 42,
            threads: None,
        }
    }
}

/// Reason why autoregressive token generation stopped.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StopReason {
    /// Model sampled `eos_token_id`.
    Eos,
    /// Reached the requested `--max-tokens` limit.
    MaxTokens,
    /// Context window (`ctx_size`) filled to capacity.
    ContextExhausted,
    /// Gracefully interrupted via `SIGINT` (`Ctrl+C`) or caller interrupt flag.
    Interrupted,
}

/// Summary throughput and context statistics emitted to `stderr` after [`execute_run`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RunStats {
    /// Number of prompt tokens processed during prefill.
    pub prefill_tokens: usize,
    /// Number of newly generated tokens emitted during decode.
    pub generated_tokens: usize,
    /// Prefill throughput in tokens per second.
    pub prefill_tok_s: f64,
    /// Decode throughput in tokens per second.
    pub decode_tok_s: f64,
    /// Total tokens occupying the context (`prefill_tokens + generated_tokens`).
    pub ctx_used: usize,
    /// Effective maximum context window length.
    pub ctx_max: usize,
    /// Termination reason for generation.
    pub stop_reason: StopReason,
}

/// Configuration for [`execute_bench`].
#[derive(Debug, Clone)]
pub struct BenchOptions {
    /// Number of decode tokens to benchmark per thread count.
    pub tokens: usize,
    /// Thread counts to evaluate using isolated Rayon thread pools.
    pub threads: Vec<usize>,
}

/// Benchmark metrics captured for a single thread count.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ThreadBenchResult {
    /// Worker thread count used for this run.
    pub threads: usize,
    /// Completed `matvec` invocations per second on the representative weight matrix.
    pub matvec_calls_per_sec: f64,
    /// Effective weight-read bandwidth in decimal GB/s (`bytes_read / secs / 1e9`).
    pub matvec_gb_s: f64,
    /// Prompt tokens processed during timed prefill.
    pub prefill_tokens: usize,
    /// Tokens generated during timed autoregressive decode.
    pub decode_tokens: usize,
    /// Prefill throughput in tokens/sec.
    pub prefill_tok_s: f64,
    /// Decode throughput in tokens/sec.
    pub decode_tok_s: f64,
}

/// Structured summary emitted by [`execute_bench`].
#[derive(Debug, Clone)]
pub struct BenchReport {
    /// Human-readable model name (`general.name` or `"<unnamed>"`).
    pub model_name: String,
    /// Model architecture prefix (`llama` or `qwen2`).
    pub architecture: String,
    /// Name of the representative 2D tensor benchmarked for `matvec`.
    pub bench_tensor: String,
    /// Shape `[ne0, ne1]` of the benchmarked tensor.
    pub bench_tensor_shape: [usize; 2],
    /// Quantization format name of the benchmarked tensor.
    pub bench_tensor_type: String,
    /// Results ordered by the requested thread counts.
    pub results: Vec<ThreadBenchResult>,
}

/// Executes `ggufkit bench` across each requested thread count using isolated Rayon pools.
pub fn execute_bench(
    gguf: &GgufFile,
    options: &BenchOptions,
    out: &mut impl Write,
) -> Result<BenchReport> {
    if options.tokens == 0 {
        return Err(GgufError::InvalidArgument(
            "tokens must be greater than 0".to_string(),
        ));
    }
    if options.threads.is_empty() {
        return Err(GgufError::InvalidArgument(
            "threads list must not be empty".to_string(),
        ));
    }
    if let Some(&bad) = options
        .threads
        .iter()
        .find(|&&t| t == 0 || t > ops::MAX_THREADS)
    {
        return Err(GgufError::InvalidArgument(format!(
            "threads must be in 1..={}, got {bad}",
            ops::MAX_THREADS
        )));
    }

    let model = LlamaModel::from_gguf(gguf)?;
    let model_name = gguf
        .get_metadata("general.name")
        .and_then(crate::gguf::GgufValue::as_str)
        .unwrap_or("<unnamed>")
        .to_string();
    let architecture = model.config().architecture.as_str().to_string();

    let (bench_tensor_name, bench_weights) = select_bench_tensor(gguf)?;
    let ne0 = bench_weights.ne0();
    let ne1 = bench_weights.ne1();
    let tensor_bytes = bench_weights.data().len() as f64;
    let bench_tensor_type = bench_weights.ggml_type().to_string();

    let max_ctx = model.config().context_length;
    let prefill_tokens = (options.tokens / 2)
        .clamp(1, 16)
        .min(max_ctx.saturating_sub(1).max(1));
    let decode_tokens = options.tokens.min(max_ctx.saturating_sub(prefill_tokens));
    let ctx_len = prefill_tokens.saturating_add(decode_tokens).max(1);

    let mut kv_cache = model.new_kv_cache(ctx_len)?;
    let mut scratch = model.new_scratch(ctx_len)?;
    let mut x = Vec::new();
    x.try_reserve_exact(ne0).map_err(|err| {
        GgufError::BoundsOverflow(format!(
            "bench input vector allocation failed ({ne0} f32 elements): {err}"
        ))
    })?;
    for i in 0..ne0 {
        x.push((((i.wrapping_mul(31)) % 97) as f32 - 48.0) * 0.01);
    }
    let mut y = Vec::new();
    y.try_reserve_exact(ne1).map_err(|err| {
        GgufError::BoundsOverflow(format!(
            "bench output vector allocation failed ({ne1} f32 elements): {err}"
        ))
    })?;
    y.resize(ne1, 0.0_f32);

    let mut results = Vec::with_capacity(options.threads.len());
    for &num_threads in &options.threads {
        let pool = ops::build_thread_pool(num_threads)?;
        let res = pool.install(|| -> Result<ThreadBenchResult> {
            // Warm up matvec kernels
            for _ in 0..2 {
                ops::matvec(&mut y, bench_weights, &x);
                std::hint::black_box(&y);
            }

            // Timed matvec loop: at least 16 iterations, stop after ~20 ms or 256 iterations
            let target_duration = std::time::Duration::from_millis(20);
            let matvec_start = Instant::now();
            let mut iters = 0usize;
            while iters < 256 && (iters < 16 || matvec_start.elapsed() < target_duration) {
                ops::matvec(&mut y, bench_weights, &x);
                std::hint::black_box(&y);
                iters += 1;
            }
            let matvec_secs = matvec_start.elapsed().as_secs_f64();
            let matvec_calls_per_sec = if matvec_secs > 0.0 {
                (iters as f64) / matvec_secs
            } else {
                0.0
            };
            let matvec_gb_s = if matvec_secs > 0.0 {
                (tensor_bytes * (iters as f64)) / matvec_secs / 1_000_000_000.0
            } else {
                0.0
            };

            // Timed prefill + autoregressive greedy decode
            kv_cache.reset();
            let vocab = model.config().vocab_size;
            let prefill_start = Instant::now();
            for pos in 0..prefill_tokens {
                let tok = pos % vocab;
                let _ = model.forward(tok, pos, &mut kv_cache, &mut scratch)?;
            }
            let prefill_secs = prefill_start.elapsed().as_secs_f64();
            let prefill_tok_s = compute_tok_s(prefill_tokens, prefill_secs);

            let decode_start = Instant::now();
            for pos in prefill_tokens..prefill_tokens + decode_tokens {
                let next_tok = argmax_greedy(&scratch.logits)?;
                let _ = model.forward(next_tok, pos, &mut kv_cache, &mut scratch)?;
            }
            let decode_secs = decode_start.elapsed().as_secs_f64();
            let decode_tok_s = compute_tok_s(decode_tokens, decode_secs);

            Ok(ThreadBenchResult {
                threads: num_threads,
                matvec_calls_per_sec,
                matvec_gb_s,
                prefill_tokens,
                decode_tokens,
                prefill_tok_s,
                decode_tok_s,
            })
        })?;
        results.push(res);
    }

    writeln!(out, "Model:   {model_name} ({architecture})")?;
    writeln!(
        out,
        "Matvec:  {bench_tensor_name} [{ne0}, {ne1}] {bench_tensor_type} ({:.2} KiB)",
        tensor_bytes / 1024.0
    )?;
    writeln!(
        out,
        "Passes:  {prefill_tokens} prefill tokens | {decode_tokens} decode tokens"
    )?;
    writeln!(out)?;
    writeln!(
        out,
        "{:<8} | {:<14} | {:<16} | {:<15}",
        "THREADS", "MATVEC (GB/s)", "PREFILL (tok/s)", "DECODE (tok/s)"
    )?;
    writeln!(out, "{:-<8}-+-{:-<14}-+-{:-<16}-+-{:-<15}", "", "", "", "")?;
    for r in &results {
        writeln!(
            out,
            "{:<8} | {:<14.2} | {:<16.2} | {:<15.2}",
            r.threads, r.matvec_gb_s, r.prefill_tok_s, r.decode_tok_s
        )?;
    }
    out.flush()?;

    Ok(BenchReport {
        model_name,
        architecture,
        bench_tensor: bench_tensor_name,
        bench_tensor_shape: [ne0, ne1],
        bench_tensor_type,
        results,
    })
}

fn select_bench_tensor(gguf: &GgufFile) -> Result<(String, QuantTensorRef<'_>)> {
    for name in [
        "blk.0.ffn_gate.weight",
        "blk.0.attn_q.weight",
        "token_embd.weight",
    ] {
        if gguf.tensor_by_name(name).is_some() {
            let tensor = QuantTensorRef::from_gguf(gguf, name)?;
            return Ok((name.to_string(), tensor));
        }
    }
    Err(GgufError::MissingTensor(
        "no suitable 2D benchmark tensor found".to_string(),
    ))
}

/// Executes the `tokenize` subcommand, writing token IDs, raw pieces, and decoded text to `out`.
pub fn execute_tokenize(
    gguf: &GgufFile,
    text: &str,
    no_bos: bool,
    out: &mut impl Write,
) -> Result<Vec<usize>> {
    let tokenizer = Tokenizer::from_gguf(gguf)?;
    let add_bos = !no_bos && tokenizer.add_bos_token();
    let ids = tokenizer.encode(text, add_bos)?;
    let decoded = tokenizer.decode(&ids)?;

    writeln!(
        out,
        "Model:   {} (vocab: {}, bos: {:?}, eos: {:?}, add_bos: {})",
        tokenizer.model().as_str(),
        tokenizer.vocab_size(),
        tokenizer.bos_token_id(),
        tokenizer.eos_token_id(),
        add_bos,
    )?;
    writeln!(out, "Count:   {}", ids.len())?;
    writeln!(out, "IDs:     {ids:?}")?;
    writeln!(out, "Pieces:")?;
    for (idx, &id) in ids.iter().enumerate() {
        let piece = tokenizer.token_piece(id).unwrap_or("");
        let kind = tokenizer.token_type(id).map_or("unknown", |tt| tt.as_str());
        writeln!(out, "  [{idx}] {id} ({kind}) {piece:?}")?;
    }
    writeln!(out, "Decoded: {decoded}")?;
    out.flush()?;
    Ok(ids)
}

/// Executes streaming autoregressive inference on `gguf`, writing each newly completed UTF-8
/// token chunk immediately to `stdout` (flushing per token) and printing throughput/context
/// stats to `stderr`.
pub fn execute_run(
    gguf: &GgufFile,
    options: &RunOptions,
    interrupted: &AtomicBool,
    stdout: &mut impl Write,
    stderr: &mut impl Write,
) -> Result<RunStats> {
    if options.ctx_size == 0 {
        return Err(GgufError::InvalidArgument(
            "ctx_size must be greater than 0".to_string(),
        ));
    }
    if let Some(num_threads) = options.threads {
        if num_threads == 0 || num_threads > ops::MAX_THREADS {
            return Err(GgufError::InvalidArgument(format!(
                "threads must be in 1..={}, got {num_threads}",
                ops::MAX_THREADS
            )));
        }
    }

    let sampler_cfg = SamplerConfig {
        temp: options.temp,
        top_k: options.top_k,
        top_p: options.top_p,
        repeat_penalty: options.repeat_penalty,
        repeat_last_n: options.repeat_last_n,
        seed: options.seed,
    };
    sampler_cfg.validate()?;

    let model = LlamaModel::from_gguf(gguf)?;
    let tokenizer = Tokenizer::from_gguf(gguf)?;
    let effective_ctx = options.ctx_size.min(model.config().context_length);

    let mut prompt_tokens = tokenizer.encode(&options.prompt, tokenizer.add_bos_token())?;
    if prompt_tokens.is_empty() {
        if let Some(bos) = tokenizer.bos_token_id() {
            prompt_tokens.push(bos);
        } else if let Some(eos) = tokenizer.eos_token_id() {
            prompt_tokens.push(eos);
        } else {
            return Err(GgufError::InvalidArgument(
                "prompt tokenized to 0 tokens and model has no BOS or EOS token".to_string(),
            ));
        }
    }
    if prompt_tokens.len() > effective_ctx {
        return Err(GgufError::InvalidArgument(format!(
            "prompt length ({} tokens) exceeds effective context size ({effective_ctx})",
            prompt_tokens.len()
        )));
    }
    let model_vocab = model.config().vocab_size;
    if let Some(&bad_tok) = prompt_tokens.iter().find(|&&tok| tok >= model_vocab) {
        return Err(GgufError::Inference(format!(
            "prompt token_id {bad_tok} exceeds model vocab_size ({model_vocab})"
        )));
    }

    let mut kv_cache = model.new_kv_cache(effective_ctx)?;
    let mut scratch = model.new_scratch(effective_ctx)?;
    let active_vocab = model.config().vocab_size.min(tokenizer.vocab_size());
    let mut sampler = Sampler::with_capacity(sampler_cfg, active_vocab)?;

    let thread_pool = match options.threads {
        Some(num_threads) => Some(crate::ops::build_thread_pool(num_threads)?),
        None => None,
    };

    let recent_cap = prompt_tokens
        .len()
        .saturating_add(options.max_tokens)
        .min(effective_ctx);
    let mut recent_tokens = Vec::new();
    recent_tokens.try_reserve_exact(recent_cap).map_err(|err| {
        GgufError::BoundsOverflow(format!(
            "recent_tokens buffer allocation failed (capacity {recent_cap}): {err}"
        ))
    })?;
    let mut pos = 0usize;
    let mut stopped_in_prefill = false;

    let prefill_start = Instant::now();
    for &tok in &prompt_tokens {
        if interrupted.load(Ordering::Relaxed) {
            stopped_in_prefill = true;
            break;
        }
        forward_in_pool(
            thread_pool.as_ref(),
            &model,
            tok,
            pos,
            &mut kv_cache,
            &mut scratch,
        )?;
        recent_tokens.push(tok);
        pos += 1;
    }
    let prefill_elapsed = prefill_start.elapsed();
    let prefill_tokens = pos;

    let decode_start = Instant::now();
    let mut generated_tokens = 0usize;
    let mut stop_reason = if stopped_in_prefill {
        StopReason::Interrupted
    } else if options.max_tokens == 0 {
        StopReason::MaxTokens
    } else if pos >= effective_ctx {
        StopReason::ContextExhausted
    } else {
        StopReason::MaxTokens
    };

    if !stopped_in_prefill && options.max_tokens > 0 && pos < effective_ctx {
        let strip_leading_space = prompt_tokens.iter().all(|&tok| {
            matches!(
                tokenizer.token_type(tok),
                Some(TokenType::Control | TokenType::Unused)
            ) || tokenizer.token_piece(tok).is_some_and(str::is_empty)
        });
        let mut decoder =
            StreamingDecoder::with_strip_leading_space(&tokenizer, strip_leading_space);
        let mut piece_buf = String::with_capacity(64);
        loop {
            if interrupted.load(Ordering::Relaxed) {
                stop_reason = StopReason::Interrupted;
                break;
            }
            if generated_tokens >= options.max_tokens {
                stop_reason = StopReason::MaxTokens;
                break;
            }
            if pos >= effective_ctx {
                stop_reason = StopReason::ContextExhausted;
                break;
            }

            let next_token = sampler.sample(&scratch.logits[..active_vocab], &recent_tokens)?;
            if tokenizer.eos_token_id() == Some(next_token) {
                stop_reason = StopReason::Eos;
                break;
            }

            piece_buf.clear();
            decoder.push_into(next_token, &mut piece_buf)?;
            if !piece_buf.is_empty() {
                stdout.write_all(piece_buf.as_bytes())?;
                stdout.flush()?;
            }

            generated_tokens += 1;
            recent_tokens.push(next_token);

            if generated_tokens >= options.max_tokens {
                pos += 1;
                stop_reason = StopReason::MaxTokens;
                break;
            }
            if pos + 1 >= effective_ctx {
                pos += 1;
                stop_reason = StopReason::ContextExhausted;
                break;
            }
            if interrupted.load(Ordering::Relaxed) {
                pos += 1;
                stop_reason = StopReason::Interrupted;
                break;
            }

            forward_in_pool(
                thread_pool.as_ref(),
                &model,
                next_token,
                pos,
                &mut kv_cache,
                &mut scratch,
            )?;
            pos += 1;
        }

        piece_buf.clear();
        decoder.flush_into(&mut piece_buf);
        if !piece_buf.is_empty() {
            stdout.write_all(piece_buf.as_bytes())?;
            stdout.flush()?;
        }
    }
    let decode_elapsed = decode_start.elapsed();

    let prefill_tok_s = compute_tok_s(prefill_tokens, prefill_elapsed.as_secs_f64());
    let decode_tok_s = compute_tok_s(generated_tokens, decode_elapsed.as_secs_f64());

    let stats = RunStats {
        prefill_tokens,
        generated_tokens,
        prefill_tok_s,
        decode_tok_s,
        ctx_used: pos,
        ctx_max: effective_ctx,
        stop_reason,
    };

    writeln!(
        stderr,
        "prefill: {:.2} tok/s | decode: {:.2} tok/s | ctx: {} / {}",
        stats.prefill_tok_s, stats.decode_tok_s, stats.ctx_used, stats.ctx_max
    )?;
    stderr.flush()?;

    Ok(stats)
}

fn forward_in_pool(
    pool: Option<&rayon::ThreadPool>,
    model: &LlamaModel<'_>,
    token_id: usize,
    pos: usize,
    kv_cache: &mut KvCache,
    scratch: &mut ScratchBuffers,
) -> Result<()> {
    match pool {
        Some(p) => p.install(|| model.forward(token_id, pos, kv_cache, scratch).map(|_| ())),
        None => model.forward(token_id, pos, kv_cache, scratch).map(|_| ()),
    }
}

fn compute_tok_s(tokens: usize, elapsed_secs: f64) -> f64 {
    if tokens > 0 && elapsed_secs > 0.0 && elapsed_secs.is_finite() {
        (tokens as f64) / elapsed_secs
    } else {
        0.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_fit_subcommand() {
        let cli = Cli::try_parse_from([
            "ggufkit",
            "fit",
            "model.gguf",
            "--ram-gb",
            "16",
            "--headroom-pct",
            "75",
            "--bandwidth-gbs",
            "100",
            "--json",
        ])
        .expect("fit should parse");

        match cli.command {
            Commands::Fit {
                model,
                ram_gb,
                headroom_pct,
                bandwidth_gbs,
                json,
            } => {
                assert_eq!(model, PathBuf::from("model.gguf"));
                assert_eq!(ram_gb, Some(16.0));
                assert_eq!(headroom_pct, Some(75.0));
                assert_eq!(bandwidth_gbs, Some(100.0));
                assert!(json);
            }
            other => panic!("expected Fit command, got {other:?}"),
        }
    }

    #[test]
    fn parses_inspect_and_verify_subcommands() {
        let inspect =
            Cli::try_parse_from(["ggufkit", "inspect", "a.gguf"]).expect("inspect should parse");
        assert!(matches!(
            inspect.command,
            Commands::Inspect { model } if model == *"a.gguf"
        ));

        let verify = Cli::try_parse_from(["ggufkit", "verify", "b.gguf", "--sha256"])
            .expect("verify should parse");
        assert!(matches!(
            verify.command,
            Commands::Verify { model, sha256: true, json: false } if model == *"b.gguf"
        ));

        let verify_json =
            Cli::try_parse_from(["ggufkit", "verify", "b.gguf", "--sha256", "--json"])
                .expect("verify --json should parse");
        assert!(matches!(
            verify_json.command,
            Commands::Verify { model, sha256: true, json: true } if model == *"b.gguf"
        ));
    }

    #[test]
    fn parses_run_subcommand_with_defaults_and_overrides() {
        let defaults = Cli::try_parse_from(["ggufkit", "run", "m.gguf", "--prompt", "hi"])
            .expect("run defaults should parse");
        match defaults.command {
            Commands::Run {
                model,
                prompt,
                max_tokens,
                ctx_size,
                temp,
                top_k,
                top_p,
                repeat_penalty,
                repeat_last_n,
                seed,
                threads,
            } => {
                assert_eq!(model, PathBuf::from("m.gguf"));
                assert_eq!(prompt, "hi");
                assert_eq!(max_tokens, 128);
                assert_eq!(ctx_size, 2048);
                assert_eq!(temp, 0.0);
                assert_eq!(top_k, 40);
                assert_eq!(top_p, 0.9);
                assert_eq!(repeat_penalty, 1.1);
                assert_eq!(repeat_last_n, 64);
                assert_eq!(seed, 42);
                assert_eq!(threads, None);
            }
            other => panic!("expected Run command, got {other:?}"),
        }

        let overrides = Cli::try_parse_from([
            "ggufkit",
            "run",
            "m.gguf",
            "--prompt",
            "Explain Rust ownership",
            "--max-tokens",
            "64",
            "--ctx-size",
            "1024",
            "--temp",
            "0.7",
            "--top-k",
            "20",
            "--top-p",
            "0.95",
            "--repeat-penalty",
            "1.05",
            "--repeat-last-n",
            "32",
            "--seed",
            "7",
            "--threads",
            "8",
        ])
        .expect("run overrides should parse");
        assert!(matches!(
            overrides.command,
            Commands::Run {
                max_tokens: 64,
                ctx_size: 1024,
                top_k: 20,
                repeat_last_n: 32,
                seed: 7,
                threads: Some(8),
                ..
            }
        ));
    }

    #[test]
    fn parses_tokenize_and_bench_subcommands() {
        let tok = Cli::try_parse_from(["ggufkit", "tokenize", "m.gguf", "Hello world!"])
            .expect("tokenize should parse");
        assert!(matches!(
            tok.command,
            Commands::Tokenize {
                model,
                text,
                no_bos: false
            } if model == *"m.gguf" && text == "Hello world!"
        ));

        let tok_no_bos =
            Cli::try_parse_from(["ggufkit", "tokenize", "m.gguf", "Hello world!", "--no-bos"])
                .expect("tokenize --no-bos should parse");
        assert!(matches!(
            tok_no_bos.command,
            Commands::Tokenize {
                model,
                text,
                no_bos: true
            } if model == *"m.gguf" && text == "Hello world!"
        ));

        let bench = Cli::try_parse_from([
            "ggufkit",
            "bench",
            "m.gguf",
            "--tokens",
            "32",
            "--threads",
            "1,4,8",
        ])
        .expect("bench should parse");
        assert!(matches!(
            bench.command,
            Commands::Bench {
                model,
                tokens: 32,
                threads: Some(threads),
            } if model == *"m.gguf" && threads == [1, 4, 8]
        ));
    }

    #[test]
    fn execute_bench_rejects_zero_tokens_and_invalid_threads() {
        let raw = {
            let mut b = Vec::new();
            b.extend_from_slice(b"GGUF");
            b.extend_from_slice(&3u32.to_le_bytes());
            b.extend_from_slice(&0u64.to_le_bytes());
            b.extend_from_slice(&0u64.to_le_bytes());
            b
        };
        let gguf = GgufFile::from_bytes(raw).unwrap();
        let mut out = Vec::new();

        assert!(matches!(
            execute_bench(
                &gguf,
                &BenchOptions {
                    tokens: 0,
                    threads: vec![1],
                },
                &mut out,
            ),
            Err(GgufError::InvalidArgument(_))
        ));
        assert!(matches!(
            execute_bench(
                &gguf,
                &BenchOptions {
                    tokens: 4,
                    threads: vec![],
                },
                &mut out,
            ),
            Err(GgufError::InvalidArgument(_))
        ));
        assert!(matches!(
            execute_bench(
                &gguf,
                &BenchOptions {
                    tokens: 4,
                    threads: vec![1, 0],
                },
                &mut out,
            ),
            Err(GgufError::InvalidArgument(_))
        ));
    }

    #[test]
    fn run_options_default_matches_cli_spec_defaults() {
        let opts = RunOptions::default();
        assert_eq!(opts.max_tokens, 128);
        assert_eq!(opts.ctx_size, 2048);
        assert_eq!(opts.temp, 0.0);
        assert_eq!(opts.top_k, 40);
        assert_eq!(opts.top_p, 0.9);
        assert_eq!(opts.repeat_penalty, 1.1);
        assert_eq!(opts.repeat_last_n, 64);
        assert_eq!(opts.seed, 42);
        assert_eq!(opts.threads, None);

        let zero_window = Cli::try_parse_from([
            "ggufkit",
            "run",
            "m.gguf",
            "--prompt",
            "hi",
            "--repeat-last-n",
            "0",
        ])
        .expect("--repeat-last-n 0 should parse");
        assert!(matches!(
            zero_window.command,
            Commands::Run {
                repeat_last_n: 0,
                ..
            }
        ));
    }

    #[test]
    fn execute_run_strips_spm_leading_space_only_for_control_only_prompt() {
        use crate::gguf::{GgmlType, GgufValue, GgufValueType, DEFAULT_ALIGNMENT, GGUF_MAGIC};

        fn push_str(buf: &mut Vec<u8>, s: &str) {
            buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
            buf.extend_from_slice(s.as_bytes());
        }
        fn push_val(buf: &mut Vec<u8>, val: &GgufValue) {
            match val {
                GgufValue::Uint32(v) => buf.extend_from_slice(&v.to_le_bytes()),
                GgufValue::Int32(v) => buf.extend_from_slice(&v.to_le_bytes()),
                GgufValue::Float32(v) => buf.extend_from_slice(&v.to_le_bytes()),
                GgufValue::Bool(v) => buf.push(u8::from(*v)),
                GgufValue::String(s) => push_str(buf, s),
                GgufValue::Array(items) => {
                    let et = items
                        .first()
                        .map(GgufValue::value_type)
                        .unwrap_or(GgufValueType::Uint32);
                    buf.extend_from_slice(&(et as u32).to_le_bytes());
                    buf.extend_from_slice(&(items.len() as u64).to_le_bytes());
                    for item in items {
                        push_val(buf, item);
                    }
                }
                _ => panic!("unsupported test value"),
            }
        }
        fn f32_bytes(xs: &[f32]) -> Vec<u8> {
            let mut b = Vec::with_capacity(xs.len() * 4);
            for &x in xs {
                b.extend_from_slice(&x.to_le_bytes());
            }
            b
        }

        // Vocab: 0=<unk>, 1=<s>, 2=</s>, 3=▁hello, 4=▁world
        let tokens = vec![
            GgufValue::String("<unk>".into()),
            GgufValue::String("<s>".into()),
            GgufValue::String("</s>".into()),
            GgufValue::String("\u{2581}hello".into()),
            GgufValue::String("\u{2581}world".into()),
        ];
        let scores = vec![
            GgufValue::Float32(0.0),
            GgufValue::Float32(0.0),
            GgufValue::Float32(0.0),
            GgufValue::Float32(-1.0),
            GgufValue::Float32(-1.0),
        ];
        let types = vec![
            GgufValue::Int32(2),
            GgufValue::Int32(3),
            GgufValue::Int32(3),
            GgufValue::Int32(1),
            GgufValue::Int32(1),
        ];

        let kvs: Vec<(&str, GgufValue)> = vec![
            ("general.architecture", GgufValue::String("llama".into())),
            ("llama.block_count", GgufValue::Uint32(1)),
            ("llama.embedding_length", GgufValue::Uint32(4)),
            ("llama.feed_forward_length", GgufValue::Uint32(4)),
            ("llama.attention.head_count", GgufValue::Uint32(1)),
            ("llama.attention.head_count_kv", GgufValue::Uint32(1)),
            (
                "llama.attention.layer_norm_rms_epsilon",
                GgufValue::Float32(1e-5),
            ),
            ("llama.rope.freq_base", GgufValue::Float32(10_000.0)),
            ("llama.context_length", GgufValue::Uint32(16)),
            ("tokenizer.ggml.model", GgufValue::String("llama".into())),
            ("tokenizer.ggml.tokens", GgufValue::Array(tokens)),
            ("tokenizer.ggml.scores", GgufValue::Array(scores)),
            ("tokenizer.ggml.token_type", GgufValue::Array(types)),
            ("tokenizer.ggml.unknown_token_id", GgufValue::Uint32(0)),
            ("tokenizer.ggml.bos_token_id", GgufValue::Uint32(1)),
            ("tokenizer.ggml.eos_token_id", GgufValue::Uint32(2)),
            ("tokenizer.ggml.add_bos_token", GgufValue::Bool(true)),
            ("tokenizer.ggml.add_space_prefix", GgufValue::Bool(true)),
        ];

        let n_embd = 4u64;
        let vocab = 5u64;
        // Ensure token_embd rows all have +1.0 at index 0, zero layer weights, and output.weight
        // row 4 (`▁world`) has +10.0 at index 0 so greedy always picks `▁world` (id 4).
        let mut embd = vec![0.0f32; (n_embd * vocab) as usize];
        for r in 0..vocab as usize {
            embd[r * n_embd as usize] = 1.0;
        }
        let mut out_w = vec![0.0f32; (n_embd * vocab) as usize];
        out_w[4 * n_embd as usize] = 10.0;
        let ones4 = vec![1.0f32; 4];
        let zeros16 = vec![0.0f32; 16];

        let tensors: Vec<(&str, Vec<u64>, Vec<u8>)> = vec![
            ("token_embd.weight", vec![n_embd, vocab], f32_bytes(&embd)),
            ("output_norm.weight", vec![n_embd], f32_bytes(&ones4)),
            ("output.weight", vec![n_embd, vocab], f32_bytes(&out_w)),
            ("blk.0.attn_norm.weight", vec![n_embd], f32_bytes(&ones4)),
            (
                "blk.0.attn_q.weight",
                vec![n_embd, n_embd],
                f32_bytes(&zeros16),
            ),
            (
                "blk.0.attn_k.weight",
                vec![n_embd, n_embd],
                f32_bytes(&zeros16),
            ),
            (
                "blk.0.attn_v.weight",
                vec![n_embd, n_embd],
                f32_bytes(&zeros16),
            ),
            (
                "blk.0.attn_output.weight",
                vec![n_embd, n_embd],
                f32_bytes(&zeros16),
            ),
            ("blk.0.ffn_norm.weight", vec![n_embd], f32_bytes(&ones4)),
            (
                "blk.0.ffn_gate.weight",
                vec![n_embd, n_embd],
                f32_bytes(&zeros16),
            ),
            (
                "blk.0.ffn_up.weight",
                vec![n_embd, n_embd],
                f32_bytes(&zeros16),
            ),
            (
                "blk.0.ffn_down.weight",
                vec![n_embd, n_embd],
                f32_bytes(&zeros16),
            ),
        ];

        let mut buf = Vec::new();
        buf.extend_from_slice(&GGUF_MAGIC);
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        buf.extend_from_slice(&(kvs.len() as u64).to_le_bytes());
        for (k, v) in &kvs {
            push_str(&mut buf, k);
            buf.extend_from_slice(&(v.value_type() as u32).to_le_bytes());
            push_val(&mut buf, v);
        }
        let mut rel_offset = 0u64;
        for (name, dims, data) in &tensors {
            push_str(&mut buf, name);
            buf.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for &d in dims {
                buf.extend_from_slice(&d.to_le_bytes());
            }
            buf.extend_from_slice(&(GgmlType::F32 as u32).to_le_bytes());
            buf.extend_from_slice(&rel_offset.to_le_bytes());
            let aligned_len = (data.len() + DEFAULT_ALIGNMENT - 1) & !(DEFAULT_ALIGNMENT - 1);
            rel_offset += aligned_len as u64;
        }
        let data_start = (buf.len() + DEFAULT_ALIGNMENT - 1) & !(DEFAULT_ALIGNMENT - 1);
        buf.resize(data_start, 0);
        for (_, _, data) in &tensors {
            buf.extend_from_slice(data);
            let aligned = (buf.len() + DEFAULT_ALIGNMENT - 1) & !(DEFAULT_ALIGNMENT - 1);
            buf.resize(aligned, 0);
        }
        let gguf = GgufFile::from_bytes(buf).unwrap();
        let interrupted = AtomicBool::new(false);

        // 1. Empty prompt (control-only prefill `[<s>]`): first generated `"▁world"` strips dummy space.
        let mut out_empty = Vec::new();
        let mut err_empty = Vec::new();
        execute_run(
            &gguf,
            &RunOptions {
                prompt: String::new(),
                max_tokens: 1,
                ctx_size: 16,
                temp: 0.0,
                ..RunOptions::default()
            },
            &interrupted,
            &mut out_empty,
            &mut err_empty,
        )
        .unwrap();
        assert_eq!(String::from_utf8(out_empty).unwrap(), "world");

        // 2. Non-empty prompt `"hello"` (prefill `[<s>, ▁hello]`): generated `"▁world"` preserves `" world"`.
        let mut out_non_empty = Vec::new();
        let mut err_non_empty = Vec::new();
        execute_run(
            &gguf,
            &RunOptions {
                prompt: "hello".to_string(),
                max_tokens: 1,
                ctx_size: 16,
                temp: 0.0,
                ..RunOptions::default()
            },
            &interrupted,
            &mut out_non_empty,
            &mut err_non_empty,
        )
        .unwrap();
        assert_eq!(String::from_utf8(out_non_empty).unwrap(), " world");
    }
}
