//! Command-line interface definitions and execution helpers for `ggufkit`.

use std::io::Write;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use clap::{Parser, Subcommand};

use crate::error::{GgufError, Result};
use crate::gguf::GgufFile;
use crate::model::{KvCache, LlamaModel, ScratchBuffers};
use crate::sampler::{Sampler, SamplerConfig};
use crate::tokenizer::Tokenizer;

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
        #[arg(long)]
        ram_gb: Option<f64>,
        /// Safe usable percentage of total RAM (default: 75% on macOS).
        #[arg(long)]
        headroom_pct: Option<f64>,
        /// Optional memory bandwidth in GB/s for theoretical decode ceiling estimate.
        #[arg(long)]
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
        /// Sampling temperature (`0.0` enables greedy decoding).
        #[arg(long, default_value_t = 0.0)]
        temp: f32,
        /// Top-K sampling cutoff.
        #[arg(long, default_value_t = 40)]
        top_k: usize,
        /// Top-P nucleus sampling threshold.
        #[arg(long, default_value_t = 0.9)]
        top_p: f32,
        /// Repetition penalty factor.
        #[arg(long, default_value_t = 1.1)]
        repeat_penalty: f32,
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
    /// Deterministic RNG seed for `ChaCha8Rng`.
    pub seed: u64,
    /// Optional worker thread count for rayon thread pool execution.
    pub threads: Option<usize>,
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
    if options.threads == Some(0) {
        return Err(GgufError::InvalidArgument(
            "threads must be greater than 0".to_string(),
        ));
    }

    let sampler_cfg = SamplerConfig {
        temp: options.temp,
        top_k: options.top_k,
        top_p: options.top_p,
        repeat_penalty: options.repeat_penalty,
        repeat_last_n: 64,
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
        Some(num_threads) => Some(
            rayon::ThreadPoolBuilder::new()
                .num_threads(num_threads)
                .build()
                .map_err(|err| {
                    GgufError::Inference(format!("failed to create rayon thread pool: {err}"))
                })?,
        ),
        None => None,
    };

    let mut recent_tokens = Vec::with_capacity(effective_ctx);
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
        let mut decoder = tokenizer.streaming_decoder();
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
}
