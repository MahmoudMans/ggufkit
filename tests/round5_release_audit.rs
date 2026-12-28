mod common;

use std::fs;
use std::path::Path;
use std::process::Command;

use common::{deterministic_weights, encode_f32, encode_q8_0, SyntheticGgufBuilder};
use ggufkit::gguf::{GgmlType, GgufValue};
use serde_json::Value;
use sha2::{Digest, Sha256};
use tempfile::tempdir;

fn ggufkit_bin() -> &'static str {
    env!("CARGO_BIN_EXE_ggufkit")
}

/// Builds a compact 2-layer Q8_0 Llama GGUF with a 32-token SentencePiece vocabulary
/// (`<s>`, `</s>`, `▁`, `a..=z`, `!`, `.`, `,`) so CLI `tokenize` and `run` handle
/// arbitrary lowercase ASCII prompts without needing external model weights.
fn build_smoke_llama_gguf() -> Vec<u8> {
    let n_embd: u64 = 64;
    let n_layers: u32 = 2;
    let n_heads: u32 = 4;
    let n_kv_heads: u32 = 2;
    let head_dim: u64 = n_embd / u64::from(n_heads);
    let kv_dim: u64 = head_dim * u64::from(n_kv_heads);
    let ffn_dim: u64 = n_embd * 2;
    let ctx_len: u32 = 128;

    let mut vocab = vec![
        "<s>".to_string(),
        "</s>".to_string(),
        "\u{2581}".to_string(),
    ];
    for ch in 'a'..='z' {
        vocab.push(ch.to_string());
    }
    vocab.extend(["!".to_string(), ".".to_string(), ",".to_string()]);
    let vocab_size = vocab.len() as u64;
    assert_eq!(vocab_size, 32);

    let tokens: Vec<GgufValue> = vocab.into_iter().map(GgufValue::String).collect();
    let token_types: Vec<GgufValue> = (0..vocab_size)
        .map(|i| GgufValue::Int32(if i < 2 { 3 } else { 1 }))
        .collect();
    let scores: Vec<GgufValue> = (0..vocab_size)
        .map(|i| GgufValue::Float32(-(i as f32) * 0.1))
        .collect();

    let mut builder = SyntheticGgufBuilder::new()
        .add_kv(
            "general.architecture",
            GgufValue::String("llama".to_string()),
        )
        .add_kv(
            "general.name",
            GgufValue::String("synthetic-llama-smoke".to_string()),
        )
        .add_kv("llama.block_count", GgufValue::Uint32(n_layers))
        .add_kv("llama.embedding_length", GgufValue::Uint32(n_embd as u32))
        .add_kv(
            "llama.feed_forward_length",
            GgufValue::Uint32(ffn_dim as u32),
        )
        .add_kv("llama.attention.head_count", GgufValue::Uint32(n_heads))
        .add_kv(
            "llama.attention.head_count_kv",
            GgufValue::Uint32(n_kv_heads),
        )
        .add_kv(
            "llama.attention.layer_norm_rms_epsilon",
            GgufValue::Float32(1e-5),
        )
        .add_kv("llama.rope.freq_base", GgufValue::Float32(10000.0))
        .add_kv("llama.context_length", GgufValue::Uint32(ctx_len))
        .add_kv(
            "tokenizer.ggml.model",
            GgufValue::String("llama".to_string()),
        )
        .add_kv("tokenizer.ggml.tokens", GgufValue::Array(tokens))
        .add_kv("tokenizer.ggml.scores", GgufValue::Array(scores))
        .add_kv("tokenizer.ggml.token_type", GgufValue::Array(token_types))
        .add_kv("tokenizer.ggml.bos_token_id", GgufValue::Uint32(0))
        .add_kv("tokenizer.ggml.eos_token_id", GgufValue::Uint32(1))
        .add_kv("tokenizer.ggml.add_bos_token", GgufValue::Bool(true));

    let mut seed = 10u64;
    let mut next_q8 = |len: usize| {
        seed += 1;
        let w = deterministic_weights(len, seed, 0.05);
        encode_q8_0(&w)
    };

    let ones = vec![1.0f32; n_embd as usize];
    builder = builder
        .add_tensor_raw(
            "token_embd.weight",
            vec![n_embd, vocab_size],
            GgmlType::Q8_0,
            next_q8((n_embd * vocab_size) as usize),
        )
        .add_tensor_raw(
            "output_norm.weight",
            vec![n_embd],
            GgmlType::F32,
            encode_f32(&ones),
        )
        .add_tensor_raw(
            "output.weight",
            vec![n_embd, vocab_size],
            GgmlType::Q8_0,
            next_q8((n_embd * vocab_size) as usize),
        );

    for layer in 0..n_layers {
        let prefix = format!("blk.{layer}");
        builder = builder
            .add_tensor_raw(
                format!("{prefix}.attn_norm.weight"),
                vec![n_embd],
                GgmlType::F32,
                encode_f32(&ones),
            )
            .add_tensor_raw(
                format!("{prefix}.attn_q.weight"),
                vec![n_embd, n_embd],
                GgmlType::Q8_0,
                next_q8((n_embd * n_embd) as usize),
            )
            .add_tensor_raw(
                format!("{prefix}.attn_k.weight"),
                vec![n_embd, kv_dim],
                GgmlType::Q8_0,
                next_q8((n_embd * kv_dim) as usize),
            )
            .add_tensor_raw(
                format!("{prefix}.attn_v.weight"),
                vec![n_embd, kv_dim],
                GgmlType::Q8_0,
                next_q8((n_embd * kv_dim) as usize),
            )
            .add_tensor_raw(
                format!("{prefix}.attn_output.weight"),
                vec![n_embd, n_embd],
                GgmlType::Q8_0,
                next_q8((n_embd * n_embd) as usize),
            )
            .add_tensor_raw(
                format!("{prefix}.ffn_norm.weight"),
                vec![n_embd],
                GgmlType::F32,
                encode_f32(&ones),
            )
            .add_tensor_raw(
                format!("{prefix}.ffn_gate.weight"),
                vec![n_embd, ffn_dim],
                GgmlType::Q8_0,
                next_q8((n_embd * ffn_dim) as usize),
            )
            .add_tensor_raw(
                format!("{prefix}.ffn_up.weight"),
                vec![n_embd, ffn_dim],
                GgmlType::Q8_0,
                next_q8((n_embd * ffn_dim) as usize),
            )
            .add_tensor_raw(
                format!("{prefix}.ffn_down.weight"),
                vec![ffn_dim, n_embd],
                GgmlType::Q8_0,
                next_q8((ffn_dim * n_embd) as usize),
            );
    }

    builder.build_bytes()
}

#[test]
fn license_files_exist_with_valid_mit_and_apache_headers() {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));

    let mit_path = manifest_dir.join("LICENSE-MIT");
    assert!(mit_path.is_file(), "LICENSE-MIT must exist at crate root");
    let mit_text = fs::read_to_string(&mit_path).expect("failed to read LICENSE-MIT");
    assert!(
        mit_text.contains("MIT License"),
        "LICENSE-MIT missing 'MIT License' header"
    );
    assert!(
        mit_text.contains("Permission is hereby granted, free of charge"),
        "LICENSE-MIT missing standard MIT grant clause"
    );
    assert!(
        mit_text.contains("THE SOFTWARE IS PROVIDED \"AS IS\""),
        "LICENSE-MIT missing standard MIT warranty disclaimer"
    );

    let apache_path = manifest_dir.join("LICENSE-APACHE");
    assert!(
        apache_path.is_file(),
        "LICENSE-APACHE must exist at crate root"
    );
    let apache_text = fs::read_to_string(&apache_path).expect("failed to read LICENSE-APACHE");
    assert!(
        apache_text.contains("Apache License")
            && apache_text.contains("Version 2.0, January 2004")
            && apache_text.contains("http://www.apache.org/licenses/"),
        "LICENSE-APACHE missing standard Apache-2.0 header"
    );
    assert!(
        apache_text.contains("TERMS AND CONDITIONS FOR USE, REPRODUCTION, AND DISTRIBUTION"),
        "LICENSE-APACHE missing standard Apache-2.0 terms section"
    );

    let cargo_toml =
        fs::read_to_string(manifest_dir.join("Cargo.toml")).expect("failed to read Cargo.toml");
    assert!(
        cargo_toml.contains("license = \"MIT OR Apache-2.0\""),
        "Cargo.toml must declare `license = \"MIT OR Apache-2.0\"`"
    );
}

#[test]
fn cli_help_documents_all_subcommands_flags_and_defaults() {
    let help_cases: &[(&[&str], &[&str])] = &[
        (
            &["--help"],
            &["fit", "inspect", "verify", "run", "tokenize", "bench"],
        ),
        (
            &["fit", "--help"],
            &[
                "<MODEL>",
                "--ram-gb",
                "--headroom-pct",
                "75% on macOS, 80% on other platforms",
                "--bandwidth-gbs",
                "--json",
            ],
        ),
        (&["inspect", "--help"], &["<MODEL>", "ratatui"]),
        (&["verify", "--help"], &["<MODEL>", "--sha256", "--json"]),
        (
            &["run", "--help"],
            &[
                "<MODEL>",
                "--prompt",
                "--max-tokens",
                "[default: 128]",
                "--ctx-size",
                "[default: 2048]",
                "--temp",
                "[default: 0]",
                "--top-k",
                "[default: 40]",
                "--top-p",
                "[default: 0.9]",
                "--repeat-penalty",
                "[default: 1.1]",
                "--repeat-last-n",
                "[default: 64]",
                "--seed",
                "[default: 42]",
                "--threads",
            ],
        ),
        (&["tokenize", "--help"], &["<MODEL>", "<TEXT>", "--no-bos"]),
        (
            &["bench", "--help"],
            &["<MODEL>", "--tokens", "[default: 64]", "--threads"],
        ),
    ];

    for (args, expected_snippets) in help_cases {
        let out = Command::new(ggufkit_bin())
            .args(*args)
            .output()
            .unwrap_or_else(|err| panic!("failed to run ggufkit {args:?}: {err}"));
        assert!(
            out.status.success(),
            "ggufkit {args:?} exited non-zero: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let stdout = String::from_utf8(out.stdout).expect("help output must be valid UTF-8");
        for snippet in *expected_snippets {
            assert!(
                stdout.contains(snippet),
                "ggufkit {args:?} help missing `{snippet}`.\nActual stdout:\n{stdout}"
            );
        }
    }
}

#[test]
fn cli_end_to_end_smoke_on_synthetic_llama_gguf() {
    let dir = tempdir().expect("failed to create tempdir");
    let model_path = dir.path().join("tiny_llama_smoke.gguf");
    let raw_bytes = build_smoke_llama_gguf();
    fs::write(&model_path, &raw_bytes).expect("failed to write synthetic GGUF");
    let model_arg = model_path.to_str().expect("tempdir path must be UTF-8");

    let expected_sha256 = hex::encode(Sha256::digest(&raw_bytes));

    // 1. fit (human-readable)
    let fit_out = Command::new(ggufkit_bin())
        .args([
            "fit",
            model_arg,
            "--ram-gb",
            "16",
            "--headroom-pct",
            "75",
            "--bandwidth-gbs",
            "100",
        ])
        .output()
        .expect("fit command should execute");
    assert!(
        fit_out.status.success(),
        "fit failed: {}",
        String::from_utf8_lossy(&fit_out.stderr)
    );
    let fit_stdout = String::from_utf8(fit_out.stdout).expect("fit stdout must be UTF-8");
    assert!(fit_stdout.contains("FITS"), "fit stdout:\n{fit_stdout}");
    assert!(fit_stdout.contains("F16"), "fit stdout:\n{fit_stdout}");
    assert!(fit_stdout.contains("Q8_0"), "fit stdout:\n{fit_stdout}");
    assert!(fit_stdout.contains("Q4_0"), "fit stdout:\n{fit_stdout}");

    // 2. fit --json
    let fit_json_out = Command::new(ggufkit_bin())
        .args(["fit", model_arg, "--ram-gb", "16", "--json"])
        .output()
        .expect("fit --json command should execute");
    assert!(
        fit_json_out.status.success(),
        "fit --json failed: {}",
        String::from_utf8_lossy(&fit_json_out.stderr)
    );
    let fit_json: Value =
        serde_json::from_slice(&fit_json_out.stdout).expect("fit --json output must be valid JSON");
    assert_eq!(fit_json["model"]["architecture"], "llama");
    assert_eq!(fit_json["matrix"].as_array().map(Vec::len), Some(7));

    // 3. verify
    let verify_out = Command::new(ggufkit_bin())
        .args(["verify", model_arg])
        .output()
        .expect("verify command should execute");
    assert!(
        verify_out.status.success(),
        "verify failed: {}",
        String::from_utf8_lossy(&verify_out.stderr)
    );
    let verify_stdout = String::from_utf8(verify_out.stdout).expect("verify stdout must be UTF-8");
    assert!(
        verify_stdout.contains("Verify: OK"),
        "verify stdout:\n{verify_stdout}"
    );

    // 4. verify --sha256
    let verify_sha_out = Command::new(ggufkit_bin())
        .args(["verify", model_arg, "--sha256"])
        .output()
        .expect("verify --sha256 command should execute");
    assert!(
        verify_sha_out.status.success(),
        "verify --sha256 failed: {}",
        String::from_utf8_lossy(&verify_sha_out.stderr)
    );
    let verify_sha_stdout =
        String::from_utf8(verify_sha_out.stdout).expect("verify --sha256 stdout must be UTF-8");
    assert!(
        verify_sha_stdout.contains("Verify: OK") && verify_sha_stdout.contains(&expected_sha256),
        "verify --sha256 stdout:\n{verify_sha_stdout}"
    );

    // 5. tokenize (default + --no-bos)
    let tok_out = Command::new(ggufkit_bin())
        .args(["tokenize", model_arg, "hello world"])
        .output()
        .expect("tokenize command should execute");
    assert!(
        tok_out.status.success(),
        "tokenize failed: {}",
        String::from_utf8_lossy(&tok_out.stderr)
    );
    let tok_stdout = String::from_utf8(tok_out.stdout).expect("tokenize stdout must be UTF-8");
    assert!(
        tok_stdout.contains("add_bos: true")
            && tok_stdout.contains("IDs:")
            && tok_stdout.contains("Pieces:")
            && tok_stdout.contains("Decoded: hello world"),
        "tokenize stdout:\n{tok_stdout}"
    );

    let tok_nobos_out = Command::new(ggufkit_bin())
        .args(["tokenize", model_arg, "hello world", "--no-bos"])
        .output()
        .expect("tokenize --no-bos command should execute");
    assert!(
        tok_nobos_out.status.success(),
        "tokenize --no-bos failed: {}",
        String::from_utf8_lossy(&tok_nobos_out.stderr)
    );
    let tok_nobos_stdout =
        String::from_utf8(tok_nobos_out.stdout).expect("tokenize --no-bos stdout must be UTF-8");
    assert!(
        tok_nobos_stdout.contains("add_bos: false")
            && tok_nobos_stdout.contains("Decoded: hello world"),
        "tokenize --no-bos stdout:\n{tok_nobos_stdout}"
    );

    // 6. run
    let run_out = Command::new(ggufkit_bin())
        .args([
            "run",
            model_arg,
            "--prompt",
            "hello",
            "--max-tokens",
            "4",
            "--ctx-size",
            "32",
            "--temp",
            "0.0",
            "--seed",
            "42",
            "--threads",
            "1",
        ])
        .output()
        .expect("run command should execute");
    assert!(
        run_out.status.success(),
        "run failed: {}",
        String::from_utf8_lossy(&run_out.stderr)
    );
    let _run_stdout = String::from_utf8(run_out.stdout).expect("run stdout must be valid UTF-8");
    let run_stderr = String::from_utf8(run_out.stderr).expect("run stderr must be valid UTF-8");
    assert!(
        run_stderr.contains("prefill:")
            && run_stderr.contains("decode:")
            && run_stderr.contains("ctx:"),
        "run stderr missing stats:\n{run_stderr}"
    );

    // 7. bench
    let bench_out = Command::new(ggufkit_bin())
        .args(["bench", model_arg, "--tokens", "4", "--threads", "1"])
        .output()
        .expect("bench command should execute");
    assert!(
        bench_out.status.success(),
        "bench failed: {}",
        String::from_utf8_lossy(&bench_out.stderr)
    );
    let bench_stdout = String::from_utf8(bench_out.stdout).expect("bench stdout must be UTF-8");
    assert!(
        bench_stdout.contains("MATVEC (GB/s)")
            && bench_stdout.contains("PREFILL (tok/s)")
            && bench_stdout.contains("DECODE (tok/s)")
            && bench_stdout.contains("\n1 "),
        "bench stdout:\n{bench_stdout}"
    );
}
