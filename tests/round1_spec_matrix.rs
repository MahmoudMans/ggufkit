mod common;

use std::collections::HashMap;
use std::fs;
use std::path::Path;
use std::process::Command;

use approx::assert_relative_eq;
use common::{deterministic_weights, encode_f32, encode_tensor, SyntheticGgufBuilder};
use ggufkit::fit::{
    default_headroom_pct, FitOptions, FitVerdict, KvDtype, BYTES_PER_GB, BYTES_PER_GIB,
    CONTEXT_LENGTHS,
};
use ggufkit::gguf::{GgmlType, GgufFile, GgufValue, GgufValueType, GGUF_MAGIC};
use ggufkit::tokenizer::{gpt2_byte_to_char, SENTENCEPIECE_SPACE};
use ggufkit::tui::{draw, App};
use ratatui::backend::TestBackend;
use ratatui::Terminal;
use serde_json::Value;
use sha2::{Digest, Sha256};
use tempfile::tempdir;

fn ggufkit_bin() -> &'static str {
    env!("CARGO_BIN_EXE_ggufkit")
}

/// Parses and strictly validates the SPEC 4.7 stderr stats line:
/// `prefill: X.XX tok/s | decode: Y.YY tok/s | ctx: Z / max`
fn parse_and_assert_stderr_stats(stderr_bytes: &[u8]) -> (f64, f64, usize, usize) {
    let stderr = std::str::from_utf8(stderr_bytes).expect("run stderr must be valid UTF-8");
    let non_empty_lines: Vec<&str> = stderr.lines().filter(|l| !l.trim().is_empty()).collect();
    assert_eq!(
        non_empty_lines.len(),
        1,
        "run stderr should contain exactly one stats line, got: {stderr:?}"
    );
    let line = non_empty_lines[0];
    let parts: Vec<&str> = line.split(" | ").collect();
    assert_eq!(
        parts.len(),
        3,
        "stats line must have 3 ' | '-delimited fields, got: {line:?}"
    );

    let prefill_s = parts[0]
        .strip_prefix("prefill: ")
        .and_then(|s| s.strip_suffix(" tok/s"))
        .unwrap_or_else(|| panic!("malformed prefill segment: {:?}", parts[0]));
    let decode_s = parts[1]
        .strip_prefix("decode: ")
        .and_then(|s| s.strip_suffix(" tok/s"))
        .unwrap_or_else(|| panic!("malformed decode segment: {:?}", parts[1]));
    let ctx_s = parts[2]
        .strip_prefix("ctx: ")
        .unwrap_or_else(|| panic!("malformed ctx segment: {:?}", parts[2]));

    let prefill: f64 = prefill_s.parse().expect("prefill tok/s must be numeric");
    let decode: f64 = decode_s.parse().expect("decode tok/s must be numeric");
    assert!(prefill.is_finite() && prefill >= 0.0);
    assert!(decode.is_finite() && decode >= 0.0);

    let (used_s, max_s) = ctx_s
        .split_once(" / ")
        .unwrap_or_else(|| panic!("malformed ctx fraction: {ctx_s:?}"));
    let used: usize = used_s.parse().expect("ctx used must be usize");
    let max: usize = max_s.parse().expect("ctx max must be usize");
    assert!(used <= max, "ctx used ({used}) > ctx max ({max})");

    (prefill, decode, used, max)
}

/// Complete GGML type table from SPEC Section 4.1 (`0..=30`, excluding removed IDs `4` and `5`).
const ALL_GGML_TYPES: [(u32, GgmlType, usize, usize); 29] = [
    (0, GgmlType::F32, 1, 4),
    (1, GgmlType::F16, 1, 2),
    (2, GgmlType::Q4_0, 32, 18),
    (3, GgmlType::Q4_1, 32, 20),
    (6, GgmlType::Q5_0, 32, 22),
    (7, GgmlType::Q5_1, 32, 24),
    (8, GgmlType::Q8_0, 32, 34),
    (9, GgmlType::Q8_1, 32, 36),
    (10, GgmlType::Q2_K, 256, 84),
    (11, GgmlType::Q3_K, 256, 110),
    (12, GgmlType::Q4_K, 256, 144),
    (13, GgmlType::Q5_K, 256, 176),
    (14, GgmlType::Q6_K, 256, 210),
    (15, GgmlType::Q8_K, 256, 292),
    (16, GgmlType::IQ2_XXS, 256, 66),
    (17, GgmlType::IQ2_XS, 256, 74),
    (18, GgmlType::IQ3_XXS, 256, 98),
    (19, GgmlType::IQ1_S, 256, 50),
    (20, GgmlType::IQ4_NL, 32, 18),
    (21, GgmlType::IQ3_S, 256, 110),
    (22, GgmlType::IQ2_S, 256, 82),
    (23, GgmlType::IQ4_XS, 256, 136),
    (24, GgmlType::I8, 1, 1),
    (25, GgmlType::I16, 1, 2),
    (26, GgmlType::I32, 1, 4),
    (27, GgmlType::I64, 1, 8),
    (28, GgmlType::F64, 1, 8),
    (29, GgmlType::IQ1_M, 256, 56),
    (30, GgmlType::BF16, 1, 2),
];

fn build_spm_vocab() -> (Vec<GgufValue>, Vec<GgufValue>, Vec<GgufValue>, usize) {
    let mut tokens = Vec::new();
    let mut scores = Vec::new();
    let mut types = Vec::new();

    for (tok, tt) in [("<unk>", 2), ("<s>", 3), ("</s>", 3)] {
        tokens.push(GgufValue::String(tok.to_string()));
        scores.push(GgufValue::Float32(0.0));
        types.push(GgufValue::Int32(tt));
    }
    for b in 0u8..=255 {
        tokens.push(GgufValue::String(format!("<0x{b:02X}>")));
        scores.push(GgufValue::Float32(0.0));
        types.push(GgufValue::Int32(6));
    }
    tokens.push(GgufValue::String(SENTENCEPIECE_SPACE.to_string()));
    scores.push(GgufValue::Float32(-10.0));
    types.push(GgufValue::Int32(1));
    for b in 0x21u8..=0x7Eu8 {
        tokens.push(GgufValue::String((b as char).to_string()));
        scores.push(GgufValue::Float32(-10.0));
        types.push(GgufValue::Int32(1));
    }
    for &(piece, score) in &[
        ("▁h", -2.5f32),
        ("▁he", -2.0),
        ("▁hel", -1.5),
        ("▁hell", -1.2),
        ("▁hello", -0.5),
        ("▁w", -2.5),
        ("▁wo", -2.0),
        ("▁wor", -1.5),
        ("▁worl", -1.2),
        ("▁world", -0.6),
    ] {
        tokens.push(GgufValue::String(piece.to_string()));
        scores.push(GgufValue::Float32(score));
        types.push(GgufValue::Int32(1));
    }
    let len = tokens.len();
    (tokens, scores, types, len)
}

fn build_gpt2_vocab() -> (
    Vec<GgufValue>,
    Vec<GgufValue>,
    Vec<GgufValue>,
    u32,
    u32,
    usize,
) {
    let mut tokens = Vec::new();
    let mut types = Vec::new();
    for b in 0u8..=255 {
        tokens.push(GgufValue::String(gpt2_byte_to_char(b).to_string()));
        types.push(GgufValue::Int32(1));
    }
    for tok in [
        "he", "hel", "hell", "hello", "Ġw", "Ġwo", "Ġwor", "Ġworl", "Ġworld",
    ] {
        tokens.push(GgufValue::String(tok.to_string()));
        types.push(GgufValue::Int32(1));
    }
    let bos_id = tokens.len() as u32;
    tokens.push(GgufValue::String("<|im_start|>".to_string()));
    types.push(GgufValue::Int32(3));
    let eos_id = tokens.len() as u32;
    tokens.push(GgufValue::String("<|endoftext|>".to_string()));
    types.push(GgufValue::Int32(3));

    let merges: Vec<GgufValue> = [
        "h e", "he l", "hel l", "hell o", "Ġ w", "Ġw o", "Ġwo r", "Ġwor l", "Ġworl d",
    ]
    .iter()
    .map(|m| GgufValue::String((*m).to_string()))
    .collect();
    let len = tokens.len();
    (tokens, types, merges, bos_id, eos_id, len)
}

struct MatrixModelSpec {
    label: &'static str,
    version: u32,
    arch: &'static str,
    quant: GgmlType,
    with_qkv_bias: bool,
    tied_output: bool,
    bias_scale: f32,
    force_output_row: Option<usize>,
    two_logit_override: Option<(usize, f32, usize, f32)>,
}

fn build_matrix_model(spec: &MatrixModelSpec) -> (Vec<u8>, usize) {
    let n_embd: u64 = if spec.quant == GgmlType::Q4_K {
        256
    } else {
        64
    };
    let n_layers: u32 = 2;
    let n_heads: u32 = 4;
    let n_kv_heads: u32 = 2;
    let head_dim: u64 = n_embd / u64::from(n_heads);
    let kv_dim: u64 = head_dim * u64::from(n_kv_heads);
    let ffn_dim: u64 = n_embd * 2;
    let ctx_len: u32 = 128;

    let mut builder = SyntheticGgufBuilder::new()
        .version(spec.version)
        .add_kv("general.architecture", GgufValue::String(spec.arch.into()))
        .add_kv("general.name", GgufValue::String(spec.label.into()))
        .add_kv(
            format!("{}.block_count", spec.arch),
            GgufValue::Uint32(n_layers),
        )
        .add_kv(
            format!("{}.embedding_length", spec.arch),
            GgufValue::Uint32(n_embd as u32),
        )
        .add_kv(
            format!("{}.feed_forward_length", spec.arch),
            GgufValue::Uint32(ffn_dim as u32),
        )
        .add_kv(
            format!("{}.attention.head_count", spec.arch),
            GgufValue::Uint32(n_heads),
        )
        .add_kv(
            format!("{}.attention.head_count_kv", spec.arch),
            GgufValue::Uint32(n_kv_heads),
        )
        .add_kv(
            format!("{}.attention.layer_norm_rms_epsilon", spec.arch),
            GgufValue::Float32(1e-5),
        )
        .add_kv(
            format!("{}.rope.freq_base", spec.arch),
            GgufValue::Float32(if spec.arch == "qwen2" {
                1_000_000.0
            } else {
                10_000.0
            }),
        )
        .add_kv(
            format!("{}.context_length", spec.arch),
            GgufValue::Uint32(ctx_len),
        );

    let (vocab_size, eos_id) = if spec.arch == "llama" {
        let (tokens, scores, types, vocab_size) = build_spm_vocab();
        builder = builder
            .add_kv("tokenizer.ggml.model", GgufValue::String("llama".into()))
            .add_kv("tokenizer.ggml.tokens", GgufValue::Array(tokens))
            .add_kv("tokenizer.ggml.scores", GgufValue::Array(scores))
            .add_kv("tokenizer.ggml.token_type", GgufValue::Array(types))
            .add_kv("tokenizer.ggml.unknown_token_id", GgufValue::Uint32(0))
            .add_kv("tokenizer.ggml.bos_token_id", GgufValue::Uint32(1))
            .add_kv("tokenizer.ggml.eos_token_id", GgufValue::Uint32(2))
            .add_kv("tokenizer.ggml.add_bos_token", GgufValue::Bool(true));
        (vocab_size, 2usize)
    } else {
        let (tokens, types, merges, bos_id, eos_id, vocab_size) = build_gpt2_vocab();
        builder = builder
            .add_kv("tokenizer.ggml.model", GgufValue::String("gpt2".into()))
            .add_kv("tokenizer.ggml.pre", GgufValue::String("qwen2".into()))
            .add_kv("tokenizer.ggml.tokens", GgufValue::Array(tokens))
            .add_kv("tokenizer.ggml.token_type", GgufValue::Array(types))
            .add_kv("tokenizer.ggml.merges", GgufValue::Array(merges))
            .add_kv("tokenizer.ggml.bos_token_id", GgufValue::Uint32(bos_id))
            .add_kv("tokenizer.ggml.eos_token_id", GgufValue::Uint32(eos_id))
            .add_kv("tokenizer.ggml.add_bos_token", GgufValue::Bool(false));
        (vocab_size, eos_id as usize)
    };

    let mut seed = 700u64;
    let mut next_w = |len: usize, scale: f32| {
        seed += 1;
        deterministic_weights(len, seed, scale)
    };

    let controlled_output = spec.force_output_row.is_some() || spec.two_logit_override.is_some();
    let mut embd = next_w((n_embd * vocab_size as u64) as usize, 0.08);
    if controlled_output {
        embd.fill(0.0);
        for row in 0..vocab_size {
            embd[row * n_embd as usize] = 1.0;
        }
    } else if spec.tied_output {
        // Keep EOS embedding negatively aligned with printable ASCII rows so tied models
        // consistently emit readable tokens rather than terminating on step 0.
        let eos_start = eos_id * n_embd as usize;
        embd[eos_start..eos_start + n_embd as usize].fill(-0.15);
    }

    builder = builder
        .add_tensor_raw(
            "token_embd.weight",
            vec![n_embd, vocab_size as u64],
            spec.quant,
            encode_tensor(&embd, spec.quant),
        )
        .add_tensor_raw(
            "output_norm.weight",
            vec![n_embd],
            GgmlType::F32,
            encode_f32(&vec![1.0; n_embd as usize]),
        );

    if !spec.tied_output {
        let mut out_w = next_w((n_embd * vocab_size as u64) as usize, 0.08);
        if let Some(target) = spec.force_output_row {
            out_w.fill(0.0);
            out_w[target * n_embd as usize] = 4.0;
        } else if let Some((row_a, val_a, row_b, val_b)) = spec.two_logit_override {
            out_w.fill(0.0);
            out_w[row_a * n_embd as usize] = val_a;
            out_w[row_b * n_embd as usize] = val_b;
        } else {
            // Suppress EOS so matrix runs always emit tokens.
            let eos_start = eos_id * n_embd as usize;
            out_w[eos_start..eos_start + n_embd as usize].fill(-4.0);
            let printable = if spec.arch == "llama" {
                260 + (b'a' - 0x21) as usize
            } else {
                b'a' as usize
            };
            out_w[printable * n_embd as usize] = 2.5;
        }
        builder = builder.add_tensor_raw(
            "output.weight",
            vec![n_embd, vocab_size as u64],
            spec.quant,
            encode_tensor(&out_w, spec.quant),
        );
    }

    let layer_scale = if controlled_output { 0.0 } else { 0.05 };
    for layer in 0..n_layers {
        let p = format!("blk.{layer}");
        let wq = next_w((n_embd * n_embd) as usize, layer_scale);
        let wk = next_w((n_embd * kv_dim) as usize, layer_scale);
        let wv = next_w((n_embd * kv_dim) as usize, layer_scale);
        let wo = next_w((n_embd * n_embd) as usize, layer_scale);
        let wg = next_w((n_embd * ffn_dim) as usize, layer_scale);
        let wu = next_w((n_embd * ffn_dim) as usize, layer_scale);
        let wd = next_w((ffn_dim * n_embd) as usize, layer_scale);

        builder = builder
            .add_tensor_raw(
                format!("{p}.attn_norm.weight"),
                vec![n_embd],
                GgmlType::F32,
                encode_f32(&vec![1.0; n_embd as usize]),
            )
            .add_tensor_raw(
                format!("{p}.attn_q.weight"),
                vec![n_embd, n_embd],
                spec.quant,
                encode_tensor(&wq, spec.quant),
            )
            .add_tensor_raw(
                format!("{p}.attn_k.weight"),
                vec![n_embd, kv_dim],
                spec.quant,
                encode_tensor(&wk, spec.quant),
            )
            .add_tensor_raw(
                format!("{p}.attn_v.weight"),
                vec![n_embd, kv_dim],
                spec.quant,
                encode_tensor(&wv, spec.quant),
            )
            .add_tensor_raw(
                format!("{p}.attn_output.weight"),
                vec![n_embd, n_embd],
                spec.quant,
                encode_tensor(&wo, spec.quant),
            );

        if spec.with_qkv_bias {
            let bq = next_w(n_embd as usize, spec.bias_scale);
            let bk = next_w(kv_dim as usize, spec.bias_scale);
            let bv = next_w(kv_dim as usize, spec.bias_scale);
            builder = builder
                .add_tensor_raw(
                    format!("{p}.attn_q.bias"),
                    vec![n_embd],
                    GgmlType::F32,
                    encode_f32(&bq),
                )
                .add_tensor_raw(
                    format!("{p}.attn_k.bias"),
                    vec![kv_dim],
                    GgmlType::F32,
                    encode_f32(&bk),
                )
                .add_tensor_raw(
                    format!("{p}.attn_v.bias"),
                    vec![kv_dim],
                    GgmlType::F32,
                    encode_f32(&bv),
                );
        }

        builder = builder
            .add_tensor_raw(
                format!("{p}.ffn_norm.weight"),
                vec![n_embd],
                GgmlType::F32,
                encode_f32(&vec![1.0; n_embd as usize]),
            )
            .add_tensor_raw(
                format!("{p}.ffn_gate.weight"),
                vec![n_embd, ffn_dim],
                spec.quant,
                encode_tensor(&wg, spec.quant),
            )
            .add_tensor_raw(
                format!("{p}.ffn_up.weight"),
                vec![n_embd, ffn_dim],
                spec.quant,
                encode_tensor(&wu, spec.quant),
            )
            .add_tensor_raw(
                format!("{p}.ffn_down.weight"),
                vec![ffn_dim, n_embd],
                spec.quant,
                encode_tensor(&wd, spec.quant),
            );
    }

    (builder.build_bytes(), eos_id)
}

// ---------------------------------------------------------------------------
// 1. GGUF v2 & v3 all 13 value types (0..=12) + all 29 GgmlTypes (0..=30)
// ---------------------------------------------------------------------------

#[test]
fn gguf_v2_and_v3_all_13_value_types_and_all_ggml_types_cli_verify_and_fit() {
    let dir = tempdir().unwrap();

    // Verify discriminants 0..=12 and rejection of unknown value types.
    for id in 0..=12u32 {
        assert!(GgufValueType::try_from(id).is_ok());
    }
    for unknown_vt in [13u32, 99, u32::MAX] {
        assert!(GgufValueType::try_from(unknown_vt).is_err());
    }
    // Verify removed/unknown GGML type IDs are rejected cleanly.
    for unknown_gt in [4u32, 5, 31, 100, u32::MAX] {
        assert!(GgmlType::try_from(unknown_gt).is_err());
    }

    let expected_total_bytes: u64 = ALL_GGML_TYPES.iter().map(|&(_, _, _, bb)| bb as u64).sum();
    let expected_total_elems: u64 = ALL_GGML_TYPES.iter().map(|&(_, _, be, _)| be as u64).sum();

    for version in [2u32, 3u32] {
        let mut builder = SyntheticGgufBuilder::new()
            .version(version)
            .alignment(64)
            .add_kv("general.architecture", GgufValue::String("gemma2".into()))
            .add_kv(
                "general.name",
                GgufValue::String(format!("all-types-v{version}")),
            )
            // Exercise every GGUF value type 0..=12, including Bool false/true and recursive Array.
            .add_kv("t.u8", GgufValue::Uint8(200))
            .add_kv("t.i8", GgufValue::Int8(-42))
            .add_kv("t.u16", GgufValue::Uint16(65_000))
            .add_kv("t.i16", GgufValue::Int16(-12_345))
            .add_kv("t.u32", GgufValue::Uint32(123_456))
            .add_kv("t.i32", GgufValue::Int32(-987_654))
            .add_kv("t.f32", GgufValue::Float32(3.25))
            .add_kv("t.bool_false", GgufValue::Bool(false))
            .add_kv("t.bool_true", GgufValue::Bool(true))
            .add_kv("t.string", GgufValue::String("hello-gguf".into()))
            .add_kv(
                "t.nested_array",
                GgufValue::Array(vec![
                    GgufValue::Array(vec![GgufValue::Int16(-7), GgufValue::Int16(9)]),
                    GgufValue::Array(vec![]),
                ]),
            )
            .add_kv("t.u64", GgufValue::Uint64(9_000_000_001))
            .add_kv("t.i64", GgufValue::Int64(-9_000_000_001))
            .add_kv("t.f64", GgufValue::Float64(6.125))
            // Architecture metadata using mixed integer types (including Int8 & Int16!).
            .add_kv("gemma2.block_count", GgufValue::Int8(4))
            .add_kv("gemma2.embedding_length", GgufValue::Int16(128))
            .add_kv("gemma2.attention.head_count", GgufValue::Uint8(8))
            .add_kv("gemma2.attention.head_count_kv", GgufValue::Uint16(2))
            .add_kv("gemma2.attention.key_length", GgufValue::Uint32(32))
            .add_kv("gemma2.vocab_size", GgufValue::Uint64(1024));

        for &(id, ty, block_elems, block_bytes) in &ALL_GGML_TYPES {
            assert_eq!(GgmlType::try_from(id).unwrap(), ty);
            assert_eq!(ty.block_info(), (block_elems, block_bytes));
            builder = builder.add_tensor_raw(
                format!("tensor_{id:02}_{}", ty.name()),
                vec![block_elems as u64],
                ty,
                vec![0u8; block_bytes],
            );
        }

        let path = builder.write_to_dir(dir.path(), &format!("all_types_v{version}.gguf"));
        let raw_bytes = fs::read(&path).unwrap();
        let expected_sha = hex::encode(Sha256::digest(&raw_bytes));

        // Direct parser round-trip checks
        let parsed = GgufFile::open(&path).expect("all-types gguf should open");
        assert_eq!(parsed.header().version, version);
        assert_eq!(parsed.alignment(), 64);
        assert_eq!(parsed.tensors().len(), ALL_GGML_TYPES.len());
        assert_eq!(parsed.get_metadata("t.u8").unwrap().as_u8(), Some(200));
        assert_eq!(parsed.get_metadata("t.i8").unwrap().as_i8(), Some(-42));
        assert_eq!(parsed.get_metadata("t.u16").unwrap().as_u16(), Some(65_000));
        assert_eq!(
            parsed.get_metadata("t.i16").unwrap().as_i16(),
            Some(-12_345)
        );
        assert_eq!(parsed.metadata_u32("t.u32").unwrap(), 123_456);
        assert_eq!(
            parsed.get_metadata("t.i32").unwrap().as_i32(),
            Some(-987_654)
        );
        assert_eq!(parsed.metadata_f32("t.f32").unwrap(), 3.25);
        assert!(!parsed.metadata_bool("t.bool_false").unwrap());
        assert!(parsed.metadata_bool("t.bool_true").unwrap());
        assert_eq!(parsed.metadata_str("t.string").unwrap(), "hello-gguf");
        assert_eq!(parsed.metadata_u64("t.u64").unwrap(), 9_000_000_001);
        assert_eq!(
            parsed.get_metadata("t.i64").unwrap().as_i64(),
            Some(-9_000_000_001)
        );
        assert_eq!(parsed.get_metadata("t.f64").unwrap().as_f64(), Some(6.125));
        let nested = parsed
            .get_metadata("t.nested_array")
            .unwrap()
            .as_array()
            .unwrap();
        assert_eq!(nested.len(), 2);
        assert_eq!(nested[0].as_array().unwrap()[0].as_i16(), Some(-7));
        assert!(nested[1].as_array().unwrap().is_empty());

        // CLI `verify --sha256 --json`
        let ver = Command::new(ggufkit_bin())
            .args(["verify", path.to_str().unwrap(), "--sha256", "--json"])
            .output()
            .expect("verify should run");
        assert!(
            ver.status.success(),
            "v{version} verify stderr: {}",
            String::from_utf8_lossy(&ver.stderr)
        );
        assert!(ver.stderr.is_empty(), "verify stdout/stderr separation");
        let ver_json: Value = serde_json::from_slice(&ver.stdout).expect("valid verify JSON");
        assert_eq!(ver_json["ok"].as_bool(), Some(true));
        assert_eq!(ver_json["version"].as_u64(), Some(u64::from(version)));
        assert_eq!(ver_json["alignment"].as_u64(), Some(64));
        assert_eq!(
            ver_json["tensor_count"].as_u64(),
            Some(ALL_GGML_TYPES.len() as u64)
        );
        assert_eq!(
            ver_json["total_tensor_bytes"].as_u64(),
            Some(expected_total_bytes)
        );
        assert_eq!(ver_json["sha256"].as_str(), Some(expected_sha.as_str()));
        assert_eq!(ver_json["issues"].as_array().unwrap().len(), 0);

        // CLI `fit --ram-gb 16 --headroom-pct 75 --bandwidth-gbs 100 --json`
        let fit = Command::new(ggufkit_bin())
            .args([
                "fit",
                path.to_str().unwrap(),
                "--ram-gb",
                "16",
                "--headroom-pct",
                "75",
                "--bandwidth-gbs",
                "100",
                "--json",
            ])
            .output()
            .expect("fit should run");
        assert!(
            fit.status.success(),
            "v{version} fit stderr: {}",
            String::from_utf8_lossy(&fit.stderr)
        );
        assert!(fit.stderr.is_empty(), "fit stderr must be empty on success");
        let fit_json: Value = serde_json::from_slice(&fit.stdout).expect("valid fit JSON");
        assert_eq!(fit_json["model"]["architecture"].as_str(), Some("gemma2"));
        assert_eq!(fit_json["model"]["head_dim"].as_u64(), Some(32)); // explicit key_length overrides 128/8=16
        assert_eq!(
            fit_json["model"]["weights_bytes"].as_u64(),
            Some(expected_total_bytes)
        );
        assert_eq!(
            fit_json["model"]["total_params"].as_u64(),
            Some(expected_total_elems)
        );

        let breakdown = fit_json["model"]["quant_breakdown"].as_array().unwrap();
        assert_eq!(breakdown.len(), ALL_GGML_TYPES.len());
        let mut by_name: HashMap<&str, (u64, u64)> = HashMap::new();
        for item in breakdown {
            by_name.insert(
                item["ggml_type"].as_str().unwrap(),
                (
                    item["element_count"].as_u64().unwrap(),
                    item["bytes"].as_u64().unwrap(),
                ),
            );
        }
        for &(_, ty, be, bb) in &ALL_GGML_TYPES {
            assert_eq!(
                by_name.get(ty.name()).copied(),
                Some((be as u64, bb as u64)),
                "quant_breakdown mismatch for {ty}"
            );
        }
    }
}

// ---------------------------------------------------------------------------
// 2. Full 6-model End-to-End Matrix through the ACTUAL compiled CLI binary
// ---------------------------------------------------------------------------

#[test]
fn cli_end_to_end_matrix_across_llama_quants_and_qwen2_gqa_bias_tied() {
    let dir = tempdir().unwrap();

    let matrix = [
        MatrixModelSpec {
            label: "llama-f32",
            version: 3,
            arch: "llama",
            quant: GgmlType::F32,
            with_qkv_bias: false,
            tied_output: false,
            bias_scale: 0.0,
            force_output_row: None,
            two_logit_override: None,
        },
        MatrixModelSpec {
            label: "llama-f16",
            version: 3,
            arch: "llama",
            quant: GgmlType::F16,
            with_qkv_bias: false,
            tied_output: false,
            bias_scale: 0.0,
            force_output_row: None,
            two_logit_override: None,
        },
        MatrixModelSpec {
            label: "llama-q8_0",
            version: 2, // Also exercise GGUF v2 end-to-end across all subcommands!
            arch: "llama",
            quant: GgmlType::Q8_0,
            with_qkv_bias: false,
            tied_output: false,
            bias_scale: 0.0,
            force_output_row: None,
            two_logit_override: None,
        },
        MatrixModelSpec {
            label: "llama-q4_0-tied",
            version: 3,
            arch: "llama",
            quant: GgmlType::Q4_0,
            with_qkv_bias: false,
            tied_output: true,
            bias_scale: 0.0,
            force_output_row: None,
            two_logit_override: None,
        },
        MatrixModelSpec {
            label: "llama-q4_k",
            version: 3,
            arch: "llama",
            quant: GgmlType::Q4_K,
            with_qkv_bias: false,
            tied_output: false,
            bias_scale: 0.0,
            force_output_row: None,
            two_logit_override: None,
        },
        MatrixModelSpec {
            label: "qwen2-q8_0-bias-gqa-tied",
            version: 3,
            arch: "qwen2",
            quant: GgmlType::Q8_0,
            with_qkv_bias: true,
            tied_output: true,
            bias_scale: 0.02,
            force_output_row: None,
            two_logit_override: None,
        },
    ];

    for spec in &matrix {
        let (bytes, _eos_id) = build_matrix_model(spec);
        let model_path = dir.path().join(format!("{}.gguf", spec.label));
        fs::write(&model_path, &bytes).unwrap();
        let expected_sha = hex::encode(Sha256::digest(&bytes));
        let path_str = model_path.to_str().unwrap();

        // Confirm tied_output and QKV biases on disk
        let parsed = GgufFile::open(&model_path).unwrap();
        assert_eq!(
            parsed.tensor_by_name("output.weight").is_none(),
            spec.tied_output,
            "{}: tied output mismatch",
            spec.label
        );
        assert_eq!(
            parsed.tensor_by_name("blk.0.attn_q.bias").is_some(),
            spec.with_qkv_bias,
            "{}: QKV bias mismatch",
            spec.label
        );
        let expected_weights: u64 = parsed
            .tensors()
            .iter()
            .map(|t| t.byte_size().unwrap())
            .sum();

        // (a) `verify --sha256 --json`
        let ver = Command::new(ggufkit_bin())
            .args(["verify", path_str, "--sha256", "--json"])
            .output()
            .expect("verify failed to spawn");
        assert!(
            ver.status.success(),
            "{}: verify failed: {}",
            spec.label,
            String::from_utf8_lossy(&ver.stderr)
        );
        assert!(ver.stderr.is_empty(), "{}: verify wrote stderr", spec.label);
        let ver_json: Value = serde_json::from_slice(&ver.stdout).unwrap();
        assert_eq!(ver_json["ok"].as_bool(), Some(true));
        assert_eq!(ver_json["sha256"].as_str(), Some(expected_sha.as_str()));
        assert_eq!(
            ver_json["total_tensor_bytes"].as_u64(),
            Some(expected_weights)
        );

        // (b) `fit --ram-gb 16 --headroom-pct 75 --bandwidth-gbs 100 --json`
        let fit = Command::new(ggufkit_bin())
            .args([
                "fit",
                path_str,
                "--ram-gb",
                "16",
                "--headroom-pct",
                "75",
                "--bandwidth-gbs",
                "100",
                "--json",
            ])
            .output()
            .expect("fit failed to spawn");
        assert!(
            fit.status.success(),
            "{}: fit failed: {}",
            spec.label,
            String::from_utf8_lossy(&fit.stderr)
        );
        assert!(fit.stderr.is_empty(), "{}: fit wrote stderr", spec.label);
        let fit_json: Value = serde_json::from_slice(&fit.stdout).unwrap();
        assert_eq!(
            fit_json["model"]["architecture"].as_str(),
            Some(spec.arch),
            "{}: arch mismatch",
            spec.label
        );
        assert_eq!(
            fit_json["model"]["weights_bytes"].as_u64(),
            Some(expected_weights)
        );
        assert_eq!(fit_json["matrix"].as_array().unwrap().len(), 7);
        assert_eq!(
            fit_json["matrix"][0]["entries"][0]["verdict"].as_str(),
            Some("FITS")
        );

        // (c) `tokenize` (default BOS and `--no-bos`)
        let tok = Command::new(ggufkit_bin())
            .args(["tokenize", path_str, "hello world!"])
            .output()
            .expect("tokenize failed to spawn");
        assert!(
            tok.status.success(),
            "{}: tokenize failed: {}",
            spec.label,
            String::from_utf8_lossy(&tok.stderr)
        );
        assert!(
            tok.stderr.is_empty(),
            "{}: tokenize wrote stderr",
            spec.label
        );
        let tok_out = String::from_utf8(tok.stdout).unwrap();
        assert!(tok_out.contains("Decoded: hello world!"));
        if spec.arch == "llama" {
            assert!(tok_out.contains("Model:   llama"));
            assert!(tok_out.contains("Count:   4"));
        } else {
            assert!(tok_out.contains("Model:   gpt2"));
            assert!(tok_out.contains("Count:   3"));
        }

        let tok_nb = Command::new(ggufkit_bin())
            .args(["tokenize", path_str, "hello world!", "--no-bos"])
            .output()
            .expect("tokenize --no-bos failed to spawn");
        assert!(tok_nb.status.success());
        assert!(tok_nb.stderr.is_empty());
        let tok_nb_out = String::from_utf8(tok_nb.stdout).unwrap();
        assert!(tok_nb_out.contains("Count:   3"));
        assert!(tok_nb_out.contains("Decoded: hello world!"));

        // (d) `run` deterministic greedy (`--temp 0.0`) x2 + clean stdout/stderr separation
        let run_greedy = || {
            Command::new(ggufkit_bin())
                .args([
                    "run",
                    path_str,
                    "--prompt",
                    "hello world",
                    "--max-tokens",
                    "6",
                    "--ctx-size",
                    "64",
                    "--temp",
                    "0.0",
                    "--top-k",
                    "40",
                    "--top-p",
                    "0.9",
                    "--repeat-penalty",
                    "1.1",
                    "--repeat-last-n",
                    "64",
                    "--seed",
                    "42",
                    "--threads",
                    "2",
                ])
                .output()
                .expect("run greedy failed to spawn")
        };
        let r1 = run_greedy();
        let r2 = run_greedy();
        assert!(
            r1.status.success(),
            "{}: run failed: {}",
            spec.label,
            String::from_utf8_lossy(&r1.stderr)
        );
        assert!(r2.status.success());
        assert_eq!(
            r1.stdout, r2.stdout,
            "{}: greedy run not deterministic",
            spec.label
        );
        let stdout_text = String::from_utf8(r1.stdout)
            .unwrap_or_else(|e| panic!("{}: stdout not valid UTF-8: {e}", spec.label));
        assert!(
            !stdout_text.contains("prefill:") && !stdout_text.contains("tok/s"),
            "{}: stats leaked into stdout: {stdout_text:?}",
            spec.label
        );
        let (prefill_tps, _decode_tps, ctx_used, ctx_max) =
            parse_and_assert_stderr_stats(&r1.stderr);
        assert!(prefill_tps > 0.0);
        assert_eq!(ctx_max, 64);
        assert!((2..=9).contains(&ctx_used));

        // (e) `run` deterministic seeded stochastic sampling x2
        let run_stochastic = || {
            Command::new(ggufkit_bin())
                .args([
                    "run",
                    path_str,
                    "--prompt",
                    "hello",
                    "--max-tokens",
                    "6",
                    "--ctx-size",
                    "64",
                    "--temp",
                    "0.8",
                    "--top-k",
                    "16",
                    "--top-p",
                    "0.9",
                    "--repeat-penalty",
                    "1.15",
                    "--repeat-last-n",
                    "32",
                    "--seed",
                    "777",
                ])
                .output()
                .expect("run stochastic failed to spawn")
        };
        let s1 = run_stochastic();
        let s2 = run_stochastic();
        assert!(s1.status.success());
        assert!(s2.status.success());
        assert_eq!(
            s1.stdout, s2.stdout,
            "{}: seeded sampling not deterministic",
            spec.label
        );
        assert!(String::from_utf8(s1.stdout).is_ok());
        let _ = parse_and_assert_stderr_stats(&s1.stderr);

        // (f) `bench --tokens 6 --threads 1,2`
        let bench = Command::new(ggufkit_bin())
            .args(["bench", path_str, "--tokens", "6", "--threads", "1,2"])
            .output()
            .expect("bench failed to spawn");
        assert!(
            bench.status.success(),
            "{}: bench failed: {}",
            spec.label,
            String::from_utf8_lossy(&bench.stderr)
        );
        assert!(
            bench.stderr.is_empty(),
            "{}: bench wrote stderr",
            spec.label
        );
        let bench_out = String::from_utf8(bench.stdout).unwrap();
        assert!(bench_out.contains("MATVEC (GB/s)"));
        assert!(bench_out.contains("\n1 "));
        assert!(bench_out.contains("\n2 "));

        // (g) `inspect` TUI renders cleanly across all 3 tabs for every matrix model
        let mut app = App::from_gguf(&parsed, Some(spec.label.into()), &FitOptions::default());
        let mut term = Terminal::new(TestBackend::new(100, 32)).unwrap();
        for tab in [
            ggufkit::tui::Tab::Overview,
            ggufkit::tui::Tab::Metadata,
            ggufkit::tui::Tab::Tensors,
        ] {
            app.active_tab = tab;
            term.draw(|f| draw(f, &app)).unwrap();
        }
    }
}

// ---------------------------------------------------------------------------
// 3. Complete `fit` formula, thresholds (FITS/TIGHT/OOM), defaults & JSON schema
// ---------------------------------------------------------------------------

#[test]
fn cli_fit_json_schema_exact_formulas_70b_scale_and_all_three_verdicts() {
    let dir = tempdir().unwrap();

    // Build a realistic 7B-scale metadata fixture (weights ~1024 B, KV dominates so 2k..128k spans FITS/TIGHT/OOM).
    // 32 layers, 32 heads, 8 kv_heads, head_dim = 128, vocab = 32000.
    // F16 KV at 2k  = 2 * 32 * 8 * 128 * 2048 * 2   = 268_435_456 B (256 MiB)
    // F16 KV at 4k  = 536_870_912 B (512 MiB)
    // F16 KV at 8k  = 1_073_741_824 B (1 GiB)
    // With ram_gb = 1.0 GiB, headroom = 75% -> safe_budget = 768 MiB (805_306_368 B)
    // 85% of safe_budget = 652.8 MiB (684_510_412.8 B)
    // At 4k F16: ~512 MiB <= 652.8 MiB -> FITS
    // At 8k Q8_0: 1_073_741_824 * 17/32 = 570_425_344 B (~544 MiB) -> FITS
    // Tune ram_gb = 0.72 GiB @ 100% headroom -> safe_budget = 773_094_113 B (737.28 MiB), 85% = 626.69 MiB:
    //   2k F16 (~256 MiB) -> FITS
    //   4k F16 (~512 MiB) -> FITS
    //   8k Q8_0 (~544 MiB) -> FITS
    //   16k Q4_0 (~576 MiB) -> FITS
    //   8k F16 (~1024 MiB) -> OOM
    // Tune safe_budget right around 560 MiB (ram_gb = 0.546875 GiB @ 100%):
    //   85% = 476 MiB; 4k F16 (~512.8 MiB) -> TIGHT! 2k F16 (~256.5 MiB) -> FITS! 8k F16 (~1025 MiB) -> OOM!
    let path = SyntheticGgufBuilder::new()
        .add_kv("general.architecture", GgufValue::String("llama".into()))
        .add_kv("general.name", GgufValue::String("llama-7b-meta".into()))
        .add_kv("llama.block_count", GgufValue::Uint32(32))
        .add_kv("llama.embedding_length", GgufValue::Uint32(4096))
        .add_kv("llama.attention.head_count", GgufValue::Uint32(32))
        .add_kv("llama.attention.head_count_kv", GgufValue::Uint32(8))
        .add_kv("llama.context_length", GgufValue::Uint32(8192))
        .add_kv("llama.vocab_size", GgufValue::Uint32(32_000))
        .add_tensor_raw(
            "blk.0.attn_q.weight",
            vec![256, 2],
            GgmlType::Q4_K,
            vec![0u8; 288],
        )
        .write_to_dir(dir.path(), "llama_7b_meta.gguf");

    // 1. Default invocation without --ram-gb or --headroom-pct: validates host RAM detection & platform default headroom.
    let def_out = Command::new(ggufkit_bin())
        .args(["fit", path.to_str().unwrap(), "--json"])
        .output()
        .expect("fit default should run");
    assert!(def_out.status.success());
    assert!(def_out.stderr.is_empty());
    let def_json: Value = serde_json::from_slice(&def_out.stdout).unwrap();
    assert!(def_json["host_total_ram_bytes"].as_u64().unwrap() > 0);
    assert_eq!(
        def_json["headroom_pct"].as_f64(),
        Some(default_headroom_pct())
    );
    if cfg!(target_os = "macos") {
        assert_eq!(def_json["headroom_pct"].as_f64(), Some(75.0));
    }
    assert!(def_json["bandwidth_gbs"].is_null());
    assert!(def_json["theoretical_decode_tok_s"].is_null());

    // 2. Tuned RAM invocation verifying exact JSON schema, exact formulas across all 7x3 cells, and FITS + TIGHT + OOM!
    let ram_gb = 0.546_875_f64; // 560 MiB
    let out = Command::new(ggufkit_bin())
        .args([
            "fit",
            path.to_str().unwrap(),
            "--ram-gb",
            &ram_gb.to_string(),
            "--headroom-pct",
            "100",
            "--bandwidth-gbs",
            "200",
            "--json",
        ])
        .output()
        .expect("fit tuned should run");
    assert!(out.status.success());
    assert!(out.stderr.is_empty());
    let json: Value = serde_json::from_slice(&out.stdout).unwrap();

    // Schema fields
    assert_eq!(json["model"]["architecture"].as_str(), Some("llama"));
    assert_eq!(json["model"]["model_name"].as_str(), Some("llama-7b-meta"));
    assert_eq!(json["model"]["n_layers"].as_u64(), Some(32));
    assert_eq!(json["model"]["n_embd"].as_u64(), Some(4096));
    assert_eq!(json["model"]["n_heads"].as_u64(), Some(32));
    assert_eq!(json["model"]["n_kv_heads"].as_u64(), Some(8));
    assert_eq!(json["model"]["head_dim"].as_u64(), Some(128));
    assert_eq!(json["model"]["vocab_size"].as_u64(), Some(32_000));
    assert_eq!(json["model"]["train_context_length"].as_u64(), Some(8192));
    assert_eq!(json["model"]["weights_bytes"].as_u64(), Some(288));

    let expected_target = (ram_gb * BYTES_PER_GIB).round() as u64;
    assert_eq!(json["target_ram_bytes"].as_u64(), Some(expected_target));
    assert_eq!(json["safe_budget_bytes"].as_u64(), Some(expected_target));
    assert_eq!(json["bandwidth_gbs"].as_f64(), Some(200.0));
    assert_relative_eq!(
        json["theoretical_decode_tok_s"].as_f64().unwrap(),
        200.0 / (288.0 / BYTES_PER_GB),
        epsilon = 1e-6
    );

    let matrix = json["matrix"].as_array().unwrap();
    assert_eq!(matrix.len(), CONTEXT_LENGTHS.len());

    let mut seen_fits = false;
    let mut seen_tight = false;
    let mut seen_oom = false;

    for (row, &ctx_len) in matrix.iter().zip(CONTEXT_LENGTHS.iter()) {
        assert_eq!(row["ctx_len"].as_u64(), Some(ctx_len as u64));
        let expected_scratch = 4096 * 24 + 32_000 * 4 + 32 * (ctx_len as u64) * 4;
        let kv_elems = 2_u128 * 32 * 8 * 128 * (ctx_len as u128);
        let expected_entries = [
            ("F16", (kv_elems * 2) as u64),
            ("Q8_0", (kv_elems * 34).div_ceil(32) as u64),
            ("Q4_0", (kv_elems * 18).div_ceil(32) as u64),
        ];

        let entries = row["entries"].as_array().unwrap();
        assert_eq!(entries.len(), KvDtype::ALL.len());
        for (entry, (dtype_name, exp_kv)) in entries.iter().zip(expected_entries) {
            assert_eq!(entry["kv_dtype"].as_str(), Some(dtype_name));
            assert_eq!(entry["kv_cache_bytes"].as_u64(), Some(exp_kv));
            assert_eq!(entry["scratch_bytes"].as_u64(), Some(expected_scratch));
            let exp_total = 288 + exp_kv + expected_scratch;
            assert_eq!(entry["total_bytes"].as_u64(), Some(exp_total));

            let exp_verdict = if u128::from(exp_total) * 100 <= u128::from(expected_target) * 85 {
                seen_fits = true;
                FitVerdict::Fits.name()
            } else if exp_total <= expected_target {
                seen_tight = true;
                FitVerdict::Tight.name()
            } else {
                seen_oom = true;
                FitVerdict::Oom.name()
            };
            assert_eq!(entry["verdict"].as_str(), Some(exp_verdict));
        }
    }

    assert!(
        seen_fits && seen_tight && seen_oom,
        "expected FITS, TIGHT, and OOM in matrix (got fits={seen_fits}, tight={seen_tight}, oom={seen_oom})"
    );

    // 3. 70B-scale non-Llama architecture (`gemma2`, 80 layers, 8192 embd, 64/8 heads, key_length=128, 128k vocab):
    // Verify exact 40 GiB F16 KV cache at 131072 ctx, human output without --json, and clean rejection by `run`/`bench`.
    let path_70b = SyntheticGgufBuilder::new()
        .add_kv("general.architecture", GgufValue::String("gemma2".into()))
        .add_kv("general.name", GgufValue::String("gemma2-70b-meta".into()))
        .add_kv("gemma2.block_count", GgufValue::Uint32(80))
        .add_kv("gemma2.embedding_length", GgufValue::Uint32(8192))
        .add_kv("gemma2.attention.head_count", GgufValue::Uint32(64))
        .add_kv("gemma2.attention.head_count_kv", GgufValue::Uint32(8))
        .add_kv("gemma2.attention.key_length", GgufValue::Uint32(128))
        .add_kv("gemma2.vocab_size", GgufValue::Uint32(128_256))
        .add_tensor_raw(
            "blk.0.attn_q.weight",
            vec![256],
            GgmlType::Q6_K,
            vec![0u8; 210],
        )
        .add_tensor_raw(
            "blk.0.attn_k.weight",
            vec![256],
            GgmlType::IQ4_XS,
            vec![0u8; 136],
        )
        .add_tensor_raw(
            "blk.0.attn_norm.weight",
            vec![32],
            GgmlType::BF16,
            vec![0u8; 64],
        )
        .write_to_dir(dir.path(), "gemma2_70b_meta.gguf");

    let out_70b = Command::new(ggufkit_bin())
        .args([
            "fit",
            path_70b.to_str().unwrap(),
            "--ram-gb",
            "64",
            "--headroom-pct",
            "75",
            "--json",
        ])
        .output()
        .unwrap();
    assert!(out_70b.status.success());
    assert!(out_70b.stderr.is_empty());
    let j70: Value = serde_json::from_slice(&out_70b.stdout).unwrap();
    assert_eq!(j70["model"]["weights_bytes"].as_u64(), Some(210 + 136 + 64));
    // At 128k (index 6), F16 KV = 2 * 80 * 8 * 128 * 131072 * 2 = 42_949_672_960 (40 GiB)
    let row_128k = &j70["matrix"][6];
    assert_eq!(row_128k["ctx_len"].as_u64(), Some(131_072));
    assert_eq!(
        row_128k["entries"][0]["kv_cache_bytes"].as_u64(),
        Some(42_949_672_960)
    );
    // 64 GiB * 75% = 48 GiB safe budget; 85% of 48 GiB = 40.8 GiB; 40 GiB + ~33 MiB scratch <= 40.8 GiB -> FITS
    assert_eq!(row_128k["entries"][0]["verdict"].as_str(), Some("FITS"));

    // Human-readable `fit` output without `--json`
    let human_70b = Command::new(ggufkit_bin())
        .args(["fit", path_70b.to_str().unwrap(), "--ram-gb", "48"])
        .output()
        .unwrap();
    assert!(human_70b.status.success());
    assert!(human_70b.stderr.is_empty());
    let human_txt = String::from_utf8(human_70b.stdout).unwrap();
    assert!(human_txt.contains("gemma2-70b-meta (gemma2)"));
    assert!(human_txt.contains("F16 KV"));
    assert!(human_txt.contains("Q8_0 KV"));
    assert!(human_txt.contains("Q4_0 KV"));
    assert!(human_txt.contains("128k"));

    // 4. Exact u128 headroom math via CLI (100 GiB @ 29%, 57%, 58% where f64 truncates by -1 B)
    // and padded token_embd.weight dims[1] precedence over tokenizer.ggml.tokens.
    let gib = 1024_u64 * 1024 * 1024;
    for pct in [29_u64, 57, 58] {
        let out_exact = Command::new(ggufkit_bin())
            .args([
                "fit",
                path.to_str().unwrap(),
                "--ram-gb",
                "100",
                "--headroom-pct",
                &pct.to_string(),
                "--json",
            ])
            .output()
            .unwrap();
        assert!(out_exact.status.success());
        let j_exact: Value = serde_json::from_slice(&out_exact.stdout).unwrap();
        assert_eq!(
            j_exact["safe_budget_bytes"].as_u64(),
            Some(pct * gib),
            "100 GiB @ {pct}% must be exact {pct} GiB"
        );
    }

    let padded_path = SyntheticGgufBuilder::new()
        .add_kv("general.architecture", GgufValue::String("qwen2".into()))
        .add_kv("qwen2.block_count", GgufValue::Uint32(2))
        .add_kv("qwen2.embedding_length", GgufValue::Uint32(64))
        .add_kv("qwen2.attention.head_count", GgufValue::Uint32(4))
        .add_kv(
            "tokenizer.ggml.tokens",
            GgufValue::Array(
                (0..10)
                    .map(|i| GgufValue::String(format!("t{i}")))
                    .collect(),
            ),
        )
        .add_tensor_raw(
            "token_embd.weight",
            vec![64, 32],
            GgmlType::F32,
            encode_f32(&vec![0.0; 64 * 32]),
        )
        .write_to_dir(dir.path(), "qwen2_padded_fit.gguf");
    let padded_out = Command::new(ggufkit_bin())
        .args([
            "fit",
            padded_path.to_str().unwrap(),
            "--ram-gb",
            "16",
            "--json",
        ])
        .output()
        .unwrap();
    assert!(padded_out.status.success());
    let padded_j: Value = serde_json::from_slice(&padded_out.stdout).unwrap();
    assert_eq!(padded_j["model"]["vocab_size"].as_u64(), Some(32));

    // Zero block_count / zero embedding_length must fail `fit` cleanly.
    let zero_layers_path = SyntheticGgufBuilder::new()
        .add_kv("general.architecture", GgufValue::String("llama".into()))
        .add_kv("llama.block_count", GgufValue::Uint32(0))
        .add_kv("llama.embedding_length", GgufValue::Uint32(64))
        .add_kv("llama.attention.head_count", GgufValue::Uint32(4))
        .write_to_dir(dir.path(), "zero_layers.gguf");
    let zero_out = Command::new(ggufkit_bin())
        .args(["fit", zero_layers_path.to_str().unwrap(), "--ram-gb", "16"])
        .output()
        .unwrap();
    assert!(!zero_out.status.success());
    assert!(zero_out.stdout.is_empty());
    assert!(!String::from_utf8_lossy(&zero_out.stderr).trim().is_empty());

    // Unsupported architecture `gemma2` is rejected cleanly by `run` and `bench`
    for args in [
        vec!["run", path_70b.to_str().unwrap(), "--prompt", "hi"],
        vec!["bench", path_70b.to_str().unwrap(), "--tokens", "2"],
    ] {
        let rej = Command::new(ggufkit_bin()).args(&args).output().unwrap();
        assert!(!rej.status.success());
        assert!(rej.stdout.is_empty());
        let err_s = String::from_utf8_lossy(&rej.stderr);
        assert!(
            err_s.contains("gemma2"),
            "expected architecture name in stderr for {args:?}, got {err_s:?}"
        );
    }
}

// ---------------------------------------------------------------------------
// 4. Exhaustive `verify` CLI checks (alignment, block divisibility, 2D ne0, bounds, overlaps)
// ---------------------------------------------------------------------------

#[test]
fn cli_verify_checks_alignment_block_divisibility_2d_ne0_bounds_and_overlaps() {
    let dir = tempdir().unwrap();

    // (a) Custom alignment 64 with tensor at offset 32 -> MisalignedTensor
    let mis64 = SyntheticGgufBuilder::new()
        .alignment(64)
        .add_tensor_at_offset("t0", vec![8], GgmlType::F32, 0, encode_f32(&[0.0; 8]))
        .add_tensor_at_offset("t1", vec![8], GgmlType::F32, 32, encode_f32(&[0.0; 8]))
        .write_to_dir(dir.path(), "misaligned_64.gguf");
    let out = Command::new(ggufkit_bin())
        .args(["verify", mis64.to_str().unwrap(), "--json"])
        .output()
        .unwrap();
    assert!(!out.status.success());
    let j: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(j["ok"].as_bool(), Some(false));
    assert!(j["issues"]
        .as_array()
        .unwrap()
        .iter()
        .any(|i| i["kind"].as_str() == Some("misaligned_tensor")
            && i["name"].as_str() == Some("t1")
            && i["alignment"].as_u64() == Some(64)));

    // (b) 2D Q4_0 tensor [16, 2]: total elements = 32 (divisible by 32), but ne0 = 16 is NOT!
    let bad_2d = SyntheticGgufBuilder::new()
        .add_kv("general.architecture", GgufValue::String("llama".into()))
        .add_kv("llama.block_count", GgufValue::Uint32(2))
        .add_kv("llama.embedding_length", GgufValue::Uint32(64))
        .add_kv("llama.attention.head_count", GgufValue::Uint32(4))
        .add_tensor_raw("bad_2d_q4", vec![16, 2], GgmlType::Q4_0, vec![0u8; 18])
        .write_to_dir(dir.path(), "bad_2d_ne0.gguf");
    let out = Command::new(ggufkit_bin())
        .args(["verify", bad_2d.to_str().unwrap(), "--json"])
        .output()
        .unwrap();
    assert!(!out.status.success());
    let j: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(j["ok"].as_bool(), Some(false));
    assert_eq!(j["total_tensor_bytes"].as_u64(), Some(0));
    assert!(j["issues"]
        .as_array()
        .unwrap()
        .iter()
        .any(|i| i["kind"].as_str() == Some("block_alignment")
            && i["name"].as_str() == Some("bad_2d_q4")
            && i["elements"].as_u64() == Some(16)
            && i["block_elems"].as_u64() == Some(32)));
    // `fit` must also reject the invalid 2D row-width quantized tensor instead of sizing it.
    let bad_2d_fit = Command::new(ggufkit_bin())
        .args(["fit", bad_2d.to_str().unwrap(), "--ram-gb", "16"])
        .output()
        .unwrap();
    assert!(!bad_2d_fit.status.success());
    assert!(bad_2d_fit.stdout.is_empty());
    assert!(!String::from_utf8_lossy(&bad_2d_fit.stderr)
        .trim()
        .is_empty());

    // (c) 1D Q4_K tensor [128] (not divisible by 256) -> BlockAlignment
    let bad_q4k = SyntheticGgufBuilder::new()
        .add_tensor_raw("bad_q4k", vec![128], GgmlType::Q4_K, vec![0u8; 144])
        .write_to_dir(dir.path(), "bad_q4k_block.gguf");
    let out = Command::new(ggufkit_bin())
        .args(["verify", bad_q4k.to_str().unwrap(), "--json"])
        .output()
        .unwrap();
    assert!(!out.status.success());
    let j: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert!(j["issues"]
        .as_array()
        .unwrap()
        .iter()
        .any(|i| i["kind"].as_str() == Some("block_alignment")
            && i["name"].as_str() == Some("bad_q4k")));

    // (d) Out-of-bounds truncated file + `--sha256` still computes exact digest and fails non-zero
    let mut trunc = SyntheticGgufBuilder::new()
        .add_tensor_raw("w", vec![16], GgmlType::F32, encode_f32(&[1.0; 16]))
        .build_bytes();
    trunc.truncate(trunc.len() - 8);
    let trunc_path = dir.path().join("trunc.gguf");
    fs::write(&trunc_path, &trunc).unwrap();
    let expected_sha = hex::encode(Sha256::digest(&trunc));
    let out = Command::new(ggufkit_bin())
        .args(["verify", trunc_path.to_str().unwrap(), "--sha256", "--json"])
        .output()
        .unwrap();
    assert!(!out.status.success());
    let j: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(j["ok"].as_bool(), Some(false));
    assert_eq!(j["sha256"].as_str(), Some(expected_sha.as_str()));
    assert!(j["issues"]
        .as_array()
        .unwrap()
        .iter()
        .any(|i| i["kind"].as_str() == Some("out_of_bounds")));

    // (e) Overlapping tensors (same offset and partial overlap)
    let overlap = SyntheticGgufBuilder::new()
        .add_tensor_at_offset("a", vec![32], GgmlType::F32, 0, encode_f32(&[0.0; 32]))
        .add_tensor_at_offset("b", vec![16], GgmlType::F32, 64, encode_f32(&[0.0; 16]))
        .write_to_dir(dir.path(), "overlap.gguf");
    let out = Command::new(ggufkit_bin())
        .args(["verify", overlap.to_str().unwrap(), "--json"])
        .output()
        .unwrap();
    assert!(!out.status.success());
    let j: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert!(j["issues"]
        .as_array()
        .unwrap()
        .iter()
        .any(|i| i["kind"].as_str() == Some("overlap")));

    // (f) Duplicate metadata keys and duplicate non-overlapping tensor names must fail verify!
    let dups = SyntheticGgufBuilder::new()
        .add_kv("general.name", GgufValue::String("first".into()))
        .add_kv("general.name", GgufValue::String("second".into()))
        .add_tensor_at_offset(
            "dup.weight",
            vec![8],
            GgmlType::F32,
            0,
            encode_f32(&[0.0; 8]),
        )
        .add_tensor_at_offset(
            "dup.weight",
            vec![8],
            GgmlType::F32,
            32,
            encode_f32(&[0.0; 8]),
        )
        .write_to_dir(dir.path(), "duplicates.gguf");
    let out = Command::new(ggufkit_bin())
        .args(["verify", dups.to_str().unwrap(), "--json"])
        .output()
        .unwrap();
    assert!(!out.status.success());
    assert!(out.stderr.is_empty());
    let j: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(j["ok"].as_bool(), Some(false));
    let dup_issues = j["issues"].as_array().unwrap();
    assert!(dup_issues.iter().any(|i| {
        i["kind"].as_str() == Some("duplicate_metadata_key")
            && i["key"].as_str() == Some("general.name")
    }));
    assert!(dup_issues.iter().any(|i| {
        i["kind"].as_str() == Some("duplicate_tensor") && i["name"].as_str() == Some("dup.weight")
    }));
}

// ---------------------------------------------------------------------------
// 5. Targeted `run` behaviors via CLI: EOS stopping, Qwen2 QKV bias impact, --repeat-last-n
// ---------------------------------------------------------------------------

#[test]
fn cli_run_eos_stopping_qwen2_qkv_biases_and_repeat_last_n_window() {
    let dir = tempdir().unwrap();

    // (a) EOS stopping via CLI for both Llama and Qwen2: emits 0 stdout bytes and stops immediately.
    for (label, arch) in [("llama-eos", "llama"), ("qwen2-eos", "qwen2")] {
        let eos_target = if arch == "llama" { 2 } else { 266 }; // eos_id in build_spm_vocab / build_gpt2_vocab
        let (bytes, actual_eos) = build_matrix_model(&MatrixModelSpec {
            label,
            version: 3,
            arch,
            quant: GgmlType::F32,
            with_qkv_bias: arch == "qwen2",
            tied_output: false,
            bias_scale: 0.0,
            force_output_row: Some(eos_target),
            two_logit_override: None,
        });
        assert_eq!(actual_eos, eos_target);
        let path = dir.path().join(format!("{label}.gguf"));
        fs::write(&path, bytes).unwrap();

        let out = Command::new(ggufkit_bin())
            .args([
                "run",
                path.to_str().unwrap(),
                "--prompt",
                "hello",
                "--max-tokens",
                "16",
                "--temp",
                "0.0",
                "--repeat-penalty",
                "1.0",
            ])
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "{label} stderr: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(
            out.stdout.is_empty(),
            "{label}: expected 0 stdout bytes on immediate EOS, got {:?}",
            String::from_utf8_lossy(&out.stdout)
        );
        let expected_prefill = if arch == "llama" { 2 } else { 1 };
        let (_, decode_tps, ctx_used, _) = parse_and_assert_stderr_stats(&out.stderr);
        assert_eq!(ctx_used, expected_prefill);
        assert_eq!(decode_tps, 0.0);
    }

    // (b) Qwen2 optional QKV biases visibly change CLI `run` output compared to identical no-bias model.
    let (qwen_with_bias, _) = build_matrix_model(&MatrixModelSpec {
        label: "qwen2-bias-on",
        version: 3,
        arch: "qwen2",
        quant: GgmlType::Q8_0,
        with_qkv_bias: true,
        tied_output: true,
        bias_scale: 0.8,
        force_output_row: None,
        two_logit_override: None,
    });
    let (qwen_no_bias, _) = build_matrix_model(&MatrixModelSpec {
        label: "qwen2-bias-off",
        version: 3,
        arch: "qwen2",
        quant: GgmlType::Q8_0,
        with_qkv_bias: false,
        tied_output: true,
        bias_scale: 0.0,
        force_output_row: None,
        two_logit_override: None,
    });
    let bias_on_path = dir.path().join("qwen2_bias_on.gguf");
    let bias_off_path = dir.path().join("qwen2_bias_off.gguf");
    fs::write(&bias_on_path, qwen_with_bias).unwrap();
    fs::write(&bias_off_path, qwen_no_bias).unwrap();

    let run_q = |p: &Path| {
        Command::new(ggufkit_bin())
            .args([
                "run",
                p.to_str().unwrap(),
                "--prompt",
                "hello world",
                "--max-tokens",
                "12",
                "--temp",
                "0.0",
                "--repeat-penalty",
                "1.0",
            ])
            .output()
            .unwrap()
    };
    let on_out = run_q(&bias_on_path);
    let off_out = run_q(&bias_off_path);
    assert!(on_out.status.success());
    assert!(off_out.status.success());
    assert_ne!(
        on_out.stdout, off_out.stdout,
        "Qwen2 QKV biases must measurably affect CLI generation output"
    );

    // (c) `--repeat-penalty` + `--repeat-last-n`:
    // Output row 'a' has logit ~3.0, row 'b' has logit ~2.2 (all other rows 0.0).
    // - `--repeat-last-n 0` disables penalty -> emits "aaaa"
    // - `--repeat-last-n 64 --repeat-penalty 2.0` halves 'a' (3.0 -> 1.5 < 2.2) after step 0 -> emits "ab..."
    let row_a = 260 + (b'a' - 0x21) as usize;
    let row_b = 260 + (b'b' - 0x21) as usize;
    let (rep_bytes, _) = build_matrix_model(&MatrixModelSpec {
        label: "llama-repeat-window",
        version: 3,
        arch: "llama",
        quant: GgmlType::F32,
        with_qkv_bias: false,
        tied_output: false,
        bias_scale: 0.0,
        force_output_row: None,
        two_logit_override: Some((row_a, 3.0, row_b, 2.2)),
    });
    let rep_path = dir.path().join("llama_repeat.gguf");
    fs::write(&rep_path, rep_bytes).unwrap();

    let no_window = Command::new(ggufkit_bin())
        .args([
            "run",
            rep_path.to_str().unwrap(),
            "--prompt",
            "hello",
            "--max-tokens",
            "4",
            "--temp",
            "0.0",
            "--repeat-penalty",
            "2.0",
            "--repeat-last-n",
            "0",
        ])
        .output()
        .unwrap();
    assert!(no_window.status.success());
    assert_eq!(String::from_utf8(no_window.stdout).unwrap(), "aaaa");

    let with_window = Command::new(ggufkit_bin())
        .args([
            "run",
            rep_path.to_str().unwrap(),
            "--prompt",
            "hello",
            "--max-tokens",
            "4",
            "--temp",
            "0.0",
            "--repeat-penalty",
            "2.0",
            "--repeat-last-n",
            "64",
        ])
        .output()
        .unwrap();
    assert!(with_window.status.success());
    let penalized = String::from_utf8(with_window.stdout).unwrap();
    assert!(
        penalized.starts_with("ab"),
        "expected repeat-penalty with --repeat-last-n 64 to switch from 'a' to 'b', got {penalized:?}"
    );
}

// ---------------------------------------------------------------------------
// 6. All 6 CLI subcommands: error exit codes & clean stdout/stderr on corrupt/invalid inputs
// ---------------------------------------------------------------------------

#[test]
fn all_six_subcommands_exit_nonzero_with_stderr_on_corrupt_and_missing_inputs() {
    let dir = tempdir().unwrap();

    // Corrupt magic file
    let bad_magic = dir.path().join("bad_magic.gguf");
    fs::write(&bad_magic, b"NOPE\x03\x00\x00\x000123456789abcdef").unwrap();

    // Unsupported GGUF v1 file
    let mut v1 = Vec::new();
    v1.extend_from_slice(&GGUF_MAGIC);
    v1.extend_from_slice(&1u32.to_le_bytes());
    v1.extend_from_slice(&0u64.to_le_bytes());
    v1.extend_from_slice(&0u64.to_le_bytes());
    let v1_path = dir.path().join("v1.gguf");
    fs::write(&v1_path, v1).unwrap();

    // Missing path
    let missing = dir.path().join("does_not_exist.gguf");

    for bad_path in [&bad_magic, &v1_path, &missing] {
        let p = bad_path.to_str().unwrap();
        let invocations: Vec<Vec<&str>> = vec![
            vec!["fit", p],
            vec!["inspect", p],
            vec!["verify", p],
            vec!["run", p, "--prompt", "hi"],
            vec!["tokenize", p, "hi"],
            vec!["bench", p],
        ];
        for args in invocations {
            let out = Command::new(ggufkit_bin())
                .args(&args)
                .output()
                .unwrap_or_else(|e| panic!("failed to run {args:?}: {e}"));
            assert!(!out.status.success(), "expected non-zero exit for {args:?}");
            assert!(
                out.stdout.is_empty(),
                "expected empty stdout on error for {args:?}, got {:?}",
                String::from_utf8_lossy(&out.stdout)
            );
            assert!(
                !String::from_utf8_lossy(&out.stderr).trim().is_empty(),
                "expected error message on stderr for {args:?}"
            );
        }
    }

    // Help & version flags exit 0 cleanly
    for args in [vec!["--help"], vec!["--version"]] {
        let out = Command::new(ggufkit_bin()).args(&args).output().unwrap();
        assert!(out.status.success(), "{args:?} should exit 0");
        assert!(!out.stdout.is_empty());
        assert!(out.stderr.is_empty());
    }
}

#[test]
fn cli_defaults_human_outputs_and_invalid_flag_rejections() {
    let dir = tempdir().unwrap();
    let row_a = 260 + (b'a' - 0x21) as usize;
    let row_b = 260 + (b'b' - 0x21) as usize;
    let (bytes, _) = build_matrix_model(&MatrixModelSpec {
        label: "defaults-check-llama",
        version: 3,
        arch: "llama",
        quant: GgmlType::Q8_0,
        with_qkv_bias: false,
        tied_output: false,
        bias_scale: 0.0,
        force_output_row: None,
        two_logit_override: Some((row_a, 3.0, row_b, 2.5)),
    });
    let model_path = dir.path().join("defaults_llama.gguf");
    fs::write(&model_path, bytes).unwrap();
    let p = model_path.to_str().unwrap();

    // 1. `run` with ONLY `--prompt` (exercises all default flags: max_tokens=128, ctx_size=2048 clamped to 128,
    // temp=0.0, top_k=40, top_p=0.9, repeat_penalty=1.1, repeat_last_n=64, seed=42, threads=None).
    let run_def = Command::new(ggufkit_bin())
        .args(["run", p, "--prompt", "hello"])
        .output()
        .unwrap();
    assert!(
        run_def.status.success(),
        "run defaults stderr: {}",
        String::from_utf8_lossy(&run_def.stderr)
    );
    let out_txt = String::from_utf8(run_def.stdout).expect("valid UTF-8 stdout");
    assert_eq!(out_txt.len(), 126); // 2 prompt tokens + 126 single-byte ASCII tokens = ctx_max 128
    let (_, _, ctx_used, ctx_max) = parse_and_assert_stderr_stats(&run_def.stderr);
    assert_eq!(ctx_max, 128);
    assert_eq!(ctx_used, 128); // ContextExhausted at model context_length (128 < default ctx_size 2048)

    // 2. `bench` with default `--tokens 64` and default host threads
    let bench_def = Command::new(ggufkit_bin())
        .args(["bench", p])
        .output()
        .unwrap();
    assert!(
        bench_def.status.success(),
        "bench defaults stderr: {}",
        String::from_utf8_lossy(&bench_def.stderr)
    );
    assert!(bench_def.stderr.is_empty());
    let bench_txt = String::from_utf8(bench_def.stdout).unwrap();
    assert!(bench_txt.contains("16 prefill tokens | 64 decode tokens"));
    assert!(bench_txt.contains("MATVEC (GB/s)"));

    // 3. `verify` human-readable output (OK and FAILED)
    let ver_ok = Command::new(ggufkit_bin())
        .args(["verify", p, "--sha256"])
        .output()
        .unwrap();
    assert!(ver_ok.status.success());
    assert!(ver_ok.stderr.is_empty());
    let ver_txt = String::from_utf8(ver_ok.stdout).unwrap();
    assert!(ver_txt.contains("Verify: OK"));
    assert!(ver_txt.contains("SHA-256:"));

    // 4. Invalid CLI argument values across `fit`, `run`, `bench` exit non-zero with empty stdout and stderr error.
    let bad_cli_cases: Vec<Vec<&str>> = vec![
        vec!["fit", p, "--ram-gb", "0"],
        vec!["fit", p, "--ram-gb", "1e20"],
        vec!["fit", p, "--ram-gb", "1e300"],
        vec!["fit", p, "--headroom-pct", "0"],
        vec!["fit", p, "--headroom-pct", "101"],
        vec!["fit", p, "--bandwidth-gbs", "0"],
        vec!["run", p, "--prompt", "hi", "--ctx-size", "0"],
        vec!["run", p, "--prompt", "hi", "--threads", "0"],
        vec!["run", p, "--prompt", "hi", "--top-p", "0.0"],
        vec!["run", p, "--prompt", "hi", "--top-p", "1.5"],
        vec!["run", p, "--prompt", "hi", "--repeat-penalty", "0.0"],
        vec!["bench", p, "--tokens", "0"],
        vec!["bench", p, "--threads", "0"],
        vec!["bench", p, "--threads", "1,0"],
    ];
    for args in bad_cli_cases {
        let out = Command::new(ggufkit_bin()).args(&args).output().unwrap();
        assert!(
            !out.status.success(),
            "expected non-zero exit for invalid flags {args:?}"
        );
        assert!(
            out.stdout.is_empty(),
            "expected empty stdout for invalid flags {args:?}"
        );
        assert!(
            !String::from_utf8_lossy(&out.stderr).trim().is_empty(),
            "expected error on stderr for invalid flags {args:?}"
        );
    }
}
