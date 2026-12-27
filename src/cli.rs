//! Command-line interface definitions for `ggufkit`.

use std::path::PathBuf;

use clap::{Parser, Subcommand};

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

    /// Debug embedded GGUF tokenization and print token IDs.
    Tokenize {
        /// Path to the `.gguf` model file.
        model: PathBuf,
        /// Text to tokenize.
        text: String,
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
            Commands::Tokenize { model, text }
                if model == *"m.gguf" && text == "Hello world!"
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
