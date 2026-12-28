mod common;

use std::fs;
use std::io::{self, Write};
use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use common::{deterministic_weights, encode_f32, encode_tensor, SyntheticGgufBuilder};
use ggufkit::cli::{execute_run, execute_tokenize, RunOptions, StopReason};
use ggufkit::gguf::{GgmlType, GgufFile, GgufValue};
use ggufkit::tokenizer::{
    gpt2_byte_to_char, gpt2_bytes_to_unicode, gpt2_char_to_byte, gpt2_unicode_to_bytes,
    parse_spm_byte_token, StreamingDecoder, TokenType, Tokenizer, TokenizerModel,
    SENTENCEPIECE_SPACE,
};
use ggufkit::GgufError;
use tempfile::tempdir;

fn ggufkit_bin() -> &'static str {
    env!("CARGO_BIN_EXE_ggufkit")
}

/// Parses and validates `prefill: X.XX tok/s | decode: Y.YY tok/s | ctx: Z / max`.
fn parse_run_stderr_stats(stderr: &str) -> (f64, f64, usize, usize) {
    let line = stderr
        .lines()
        .rev()
        .find(|l| !l.trim().is_empty())
        .unwrap_or_else(|| panic!("expected stats line in stderr, got: {stderr:?}"));
    let parts: Vec<&str> = line.split(" | ").collect();
    assert_eq!(
        parts.len(),
        3,
        "stderr stats line must have 3 ' | '-delimited sections, got: {line:?}"
    );

    let prefill_str = parts[0]
        .strip_prefix("prefill: ")
        .and_then(|s| s.strip_suffix(" tok/s"))
        .unwrap_or_else(|| panic!("bad prefill segment: {:?}", parts[0]));
    let decode_str = parts[1]
        .strip_prefix("decode: ")
        .and_then(|s| s.strip_suffix(" tok/s"))
        .unwrap_or_else(|| panic!("bad decode segment: {:?}", parts[1]));
    let ctx_str = parts[2]
        .strip_prefix("ctx: ")
        .unwrap_or_else(|| panic!("bad ctx segment: {:?}", parts[2]));

    // Verify `X.XX` / `Y.YY` two-decimal formatting.
    for num in [prefill_str, decode_str] {
        let (_, frac) = num
            .split_once('.')
            .unwrap_or_else(|| panic!("expected 2-decimal float, got {num:?}"));
        assert_eq!(frac.len(), 2, "expected 2 decimal places in {num:?}");
    }

    let prefill: f64 = prefill_str.parse().expect("valid prefill float");
    let decode: f64 = decode_str.parse().expect("valid decode float");
    assert!(prefill.is_finite() && prefill >= 0.0);
    assert!(decode.is_finite() && decode >= 0.0);

    let (used_s, max_s) = ctx_str
        .split_once(" / ")
        .unwrap_or_else(|| panic!("bad ctx format: {ctx_str:?}"));
    let used: usize = used_s.parse().expect("valid ctx used");
    let max: usize = max_s.parse().expect("valid ctx max");
    assert!(used <= max, "ctx used ({used}) must be <= ctx max ({max})");

    (prefill, decode, used, max)
}

/// Builds a rich SentencePiece (`llama`) tokenizer metadata list with `<unk>`, `<s>`, `</s>`,
/// all 256 `<0x00>..=<0xFF>` byte tokens, `▁`, printable ASCII, and extra merged pieces.
fn build_spm_vocab(
    extra: &[(&str, f32)],
) -> (Vec<GgufValue>, Vec<GgufValue>, Vec<GgufValue>, usize) {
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
    for &(piece, score) in extra {
        tokens.push(GgufValue::String(piece.to_string()));
        scores.push(GgufValue::Float32(score));
        types.push(GgufValue::Int32(1));
    }
    let vocab_size = tokens.len();
    (tokens, scores, types, vocab_size)
}

/// Builds a rich GPT-2 / Qwen (`gpt2`) tokenizer metadata list with all 256 byte-to-unicode
/// tokens, extra merged tokens, BOS (`<|im_start|>`), and EOS (`<|endoftext|>`).
fn build_gpt2_vocab(extra_tokens: &[&str]) -> (Vec<GgufValue>, Vec<GgufValue>, u32, u32, usize) {
    let mut tokens = Vec::new();
    let mut types = Vec::new();

    for b in 0u8..=255 {
        tokens.push(GgufValue::String(gpt2_byte_to_char(b).to_string()));
        types.push(GgufValue::Int32(1));
    }
    for &tok in extra_tokens {
        tokens.push(GgufValue::String(tok.to_string()));
        types.push(GgufValue::Int32(1));
    }
    let bos_id = tokens.len() as u32;
    tokens.push(GgufValue::String("<|im_start|>".to_string()));
    types.push(GgufValue::Int32(3));
    let eos_id = tokens.len() as u32;
    tokens.push(GgufValue::String("<|endoftext|>".to_string()));
    types.push(GgufValue::Int32(3));

    let vocab_size = tokens.len();
    (tokens, types, bos_id, eos_id, vocab_size)
}

/// Builds a complete runnable 2-layer synthetic Llama or Qwen2 `.gguf` with a real full-byte
/// SentencePiece or GPT-2/Qwen tokenizer and valid quantized weights.
#[allow(clippy::too_many_arguments)]
fn build_runnable_synthetic_gguf(
    arch: &str,
    quant: GgmlType,
    with_qkv_bias: bool,
    tied_output: bool,
    ctx_len: u32,
    padded_embd_vocab: Option<usize>,
    force_output_row: Option<usize>,
    suppress_eos_row: bool,
) -> Vec<u8> {
    let n_embd: u64 = if quant == GgmlType::Q4_K { 256 } else { 64 };
    let n_layers: u32 = 2;
    let n_heads: u32 = 4;
    let n_kv_heads: u32 = 2;
    let head_dim: u64 = n_embd / u64::from(n_heads);
    let kv_dim: u64 = head_dim * u64::from(n_kv_heads);
    let ffn_dim: u64 = n_embd * 2;

    let mut builder = SyntheticGgufBuilder::new()
        .add_kv("general.architecture", GgufValue::String(arch.to_string()))
        .add_kv(
            "general.name",
            GgufValue::String(format!("synthetic-{arch}-runnable")),
        )
        .add_kv(format!("{arch}.block_count"), GgufValue::Uint32(n_layers))
        .add_kv(
            format!("{arch}.embedding_length"),
            GgufValue::Uint32(n_embd as u32),
        )
        .add_kv(
            format!("{arch}.feed_forward_length"),
            GgufValue::Uint32(ffn_dim as u32),
        )
        .add_kv(
            format!("{arch}.attention.head_count"),
            GgufValue::Uint32(n_heads),
        )
        .add_kv(
            format!("{arch}.attention.head_count_kv"),
            GgufValue::Uint32(n_kv_heads),
        )
        .add_kv(
            format!("{arch}.attention.layer_norm_rms_epsilon"),
            GgufValue::Float32(1e-5),
        )
        .add_kv(
            format!("{arch}.rope.freq_base"),
            GgufValue::Float32(10_000.0),
        )
        .add_kv(format!("{arch}.context_length"), GgufValue::Uint32(ctx_len));

    let (tok_vocab_size, eos_id) = if arch == "llama" {
        let (tokens, scores, types, vocab_size) = build_spm_vocab(&[
            ("▁h", -2.5),
            ("▁he", -2.0),
            ("▁hel", -1.5),
            ("▁hell", -1.2),
            ("▁hello", -0.5),
            ("▁w", -2.5),
            ("▁wo", -2.0),
            ("▁wor", -1.5),
            ("▁worl", -1.2),
            ("▁world", -0.6),
            ("▁r", -2.5),
            ("▁ru", -2.0),
            ("▁rus", -1.5),
            ("▁rust", -0.4),
        ]);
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
        let extra = [
            "he", "hel", "hell", "hello", "Ġw", "Ġwo", "Ġwor", "Ġworl", "Ġworld", "Ġr", "Ġru",
            "Ġrus", "Ġrust",
        ];
        let merges = [
            "h e", "he l", "hel l", "hell o", "Ġ w", "Ġw o", "Ġwo r", "Ġwor l", "Ġworl d", "Ġ r",
            "Ġr u", "Ġru s", "Ġrus t",
        ];
        let (tokens, types, bos_id, eos_id, vocab_size) = build_gpt2_vocab(&extra);
        let merge_vals: Vec<GgufValue> = merges
            .iter()
            .map(|m| GgufValue::String((*m).to_string()))
            .collect();
        builder = builder
            .add_kv("tokenizer.ggml.model", GgufValue::String("gpt2".into()))
            .add_kv("tokenizer.ggml.pre", GgufValue::String("qwen2".into()))
            .add_kv("tokenizer.ggml.tokens", GgufValue::Array(tokens))
            .add_kv("tokenizer.ggml.token_type", GgufValue::Array(types))
            .add_kv("tokenizer.ggml.merges", GgufValue::Array(merge_vals))
            .add_kv("tokenizer.ggml.bos_token_id", GgufValue::Uint32(bos_id))
            .add_kv("tokenizer.ggml.eos_token_id", GgufValue::Uint32(eos_id))
            .add_kv("tokenizer.ggml.add_bos_token", GgufValue::Bool(false));
        (vocab_size, eos_id as usize)
    };

    let tensor_vocab_size = padded_embd_vocab.unwrap_or(tok_vocab_size) as u64;
    let mut seed = 101u64;
    let mut next_weights = |len: usize, scale: f32| {
        seed += 1;
        deterministic_weights(len, seed, scale)
    };

    let mut embd = next_weights((n_embd * tensor_vocab_size) as usize, 0.08);
    if force_output_row.is_some() || suppress_eos_row {
        // Ensure positive residual signal along dim 0 so output projection is predictable.
        for row in 0..tensor_vocab_size as usize {
            embd[row * n_embd as usize] = 1.0;
        }
    }
    builder = builder.add_tensor_raw(
        "token_embd.weight",
        vec![n_embd, tensor_vocab_size],
        quant,
        encode_tensor(&embd, quant),
    );

    let out_norm = vec![1.0f32; n_embd as usize];
    builder = builder.add_tensor_raw(
        "output_norm.weight",
        vec![n_embd],
        GgmlType::F32,
        encode_f32(&out_norm),
    );

    if !tied_output {
        let mut out_w = next_weights((n_embd * tensor_vocab_size) as usize, 0.08);
        if let Some(target_row) = force_output_row {
            out_w.fill(0.0);
            out_w[target_row * n_embd as usize] = 5.0;
            // Also give a moderate fallback row on normal ASCII 'a' (never EOS) when forcing padding row.
            let fallback_row = 300.min(tok_vocab_size - 1);
            if fallback_row != target_row {
                out_w[fallback_row * n_embd as usize] = 1.5;
            }
        } else if suppress_eos_row {
            // Bias a printable ASCII token strongly positive and EOS strongly negative so
            // generation runs smoothly without prematurely terminating on EOS.
            let eos_start = eos_id * n_embd as usize;
            out_w[eos_start..eos_start + n_embd as usize].fill(-4.0);
            let printable_row = if arch == "llama" {
                260 + (b'a' - 0x21) as usize
            } else {
                b'a' as usize
            };
            let p_start = printable_row * n_embd as usize;
            out_w[p_start] = 3.0;
        }
        builder = builder.add_tensor_raw(
            "output.weight",
            vec![n_embd, tensor_vocab_size],
            quant,
            encode_tensor(&out_w, quant),
        );
    }

    for layer in 0..n_layers {
        let prefix = format!("blk.{layer}");
        let norm_ones = vec![1.0f32; n_embd as usize];
        let layer_scale = if force_output_row.is_some() || suppress_eos_row {
            0.005
        } else {
            0.05
        };

        let wq = next_weights((n_embd * n_embd) as usize, layer_scale);
        let wk = next_weights((n_embd * kv_dim) as usize, layer_scale);
        let wv = next_weights((n_embd * kv_dim) as usize, layer_scale);
        let wo = next_weights((n_embd * n_embd) as usize, layer_scale);

        builder = builder
            .add_tensor_raw(
                format!("{prefix}.attn_norm.weight"),
                vec![n_embd],
                GgmlType::F32,
                encode_f32(&norm_ones),
            )
            .add_tensor_raw(
                format!("{prefix}.attn_q.weight"),
                vec![n_embd, n_embd],
                quant,
                encode_tensor(&wq, quant),
            )
            .add_tensor_raw(
                format!("{prefix}.attn_k.weight"),
                vec![n_embd, kv_dim],
                quant,
                encode_tensor(&wk, quant),
            )
            .add_tensor_raw(
                format!("{prefix}.attn_v.weight"),
                vec![n_embd, kv_dim],
                quant,
                encode_tensor(&wv, quant),
            )
            .add_tensor_raw(
                format!("{prefix}.attn_output.weight"),
                vec![n_embd, n_embd],
                quant,
                encode_tensor(&wo, quant),
            );

        if with_qkv_bias {
            let bq = next_weights(n_embd as usize, 0.01);
            let bk = next_weights(kv_dim as usize, 0.01);
            let bv = next_weights(kv_dim as usize, 0.01);
            builder = builder
                .add_tensor_raw(
                    format!("{prefix}.attn_q.bias"),
                    vec![n_embd],
                    GgmlType::F32,
                    encode_f32(&bq),
                )
                .add_tensor_raw(
                    format!("{prefix}.attn_k.bias"),
                    vec![kv_dim],
                    GgmlType::F32,
                    encode_f32(&bk),
                )
                .add_tensor_raw(
                    format!("{prefix}.attn_v.bias"),
                    vec![kv_dim],
                    GgmlType::F32,
                    encode_f32(&bv),
                );
        }

        let w_gate = next_weights((n_embd * ffn_dim) as usize, layer_scale);
        let w_up = next_weights((n_embd * ffn_dim) as usize, layer_scale);
        let w_down = next_weights((ffn_dim * n_embd) as usize, layer_scale);
        builder = builder
            .add_tensor_raw(
                format!("{prefix}.ffn_norm.weight"),
                vec![n_embd],
                GgmlType::F32,
                encode_f32(&norm_ones),
            )
            .add_tensor_raw(
                format!("{prefix}.ffn_gate.weight"),
                vec![n_embd, ffn_dim],
                quant,
                encode_tensor(&w_gate, quant),
            )
            .add_tensor_raw(
                format!("{prefix}.ffn_up.weight"),
                vec![n_embd, ffn_dim],
                quant,
                encode_tensor(&w_up, quant),
            )
            .add_tensor_raw(
                format!("{prefix}.ffn_down.weight"),
                vec![ffn_dim, n_embd],
                quant,
                encode_tensor(&w_down, quant),
            );
    }

    builder.build_bytes()
}

#[test]
fn sentencepiece_encoding_decoding_spaces_merges_byte_fallback_and_bos_eos() {
    let (tokens, scores, types, _) = build_spm_vocab(&[
        ("é", -5.0),
        ("▁h", -2.5),
        ("▁he", -2.0),
        ("▁hel", -1.5),
        ("▁hell", -1.2),
        ("▁hello", -0.4),
        ("▁w", -2.5),
        ("▁wo", -2.0),
        ("▁wor", -1.5),
        ("▁worl", -1.2),
        ("▁world", -0.5),
        ("▁▁", -0.8),
        ("ab", -1.5),
        ("bc", -0.2),
        ("aa", -0.7),
    ]);
    let bytes = SyntheticGgufBuilder::new()
        .add_kv("tokenizer.ggml.model", GgufValue::String("llama".into()))
        .add_kv("tokenizer.ggml.tokens", GgufValue::Array(tokens))
        .add_kv("tokenizer.ggml.scores", GgufValue::Array(scores))
        .add_kv("tokenizer.ggml.token_type", GgufValue::Array(types))
        .add_kv("tokenizer.ggml.unknown_token_id", GgufValue::Uint32(0))
        .add_kv("tokenizer.ggml.bos_token_id", GgufValue::Uint32(1))
        .add_kv("tokenizer.ggml.eos_token_id", GgufValue::Uint32(2))
        .add_kv("tokenizer.ggml.add_bos_token", GgufValue::Bool(true))
        .build_bytes();
    let gguf = GgufFile::from_bytes(bytes).unwrap();
    let tok = Tokenizer::from_gguf(&gguf).unwrap();

    assert_eq!(tok.model(), TokenizerModel::SentencePiece);
    assert_eq!(tok.bos_token_id(), Some(1));
    assert_eq!(tok.eos_token_id(), Some(2));
    assert_eq!(tok.unk_token_id(), Some(0));
    assert!(tok.add_bos_token());
    assert!(tok.add_space_prefix());

    // Spaces + merges + BOS/EOS handling.
    let ids = tok.encode("hello world!", true).unwrap();
    let pieces: Vec<&str> = ids.iter().map(|&id| tok.token_piece(id).unwrap()).collect();
    assert_eq!(pieces, vec!["<s>", "▁hello", "▁world", "!"]);
    assert_eq!(tok.decode(&ids).unwrap(), "hello world!");

    // Appending EOS does not emit control token text.
    let mut with_eos = ids.clone();
    with_eos.push(tok.eos_token_id().unwrap());
    assert_eq!(tok.decode(&with_eos).unwrap(), "hello world!");

    // No BOS flag omits `<s>`.
    let no_bos = tok.encode("hello world!", false).unwrap();
    assert_eq!(no_bos, ids[1..]);
    assert_eq!(tok.decode(&no_bos).unwrap(), "hello world!");

    // Leading, double internal, and trailing spaces round-trip exactly.
    for sample in [" ", " hello", "hello  world", "  hello  world  ", ""] {
        let encoded = tok.encode(sample, true).unwrap();
        assert_eq!(encoded[0], 1, "BOS expected for {sample:?}");
        assert_eq!(tok.decode(&encoded).unwrap(), sample);
    }

    // Score priority ("bc" -0.2 beats "ab" -1.5) and equal-score left-to-right tie-break.
    let abc = tok.encode("abc", false).unwrap();
    let abc_pieces: Vec<&str> = abc.iter().map(|&id| tok.token_piece(id).unwrap()).collect();
    assert_eq!(abc_pieces, vec!["▁", "a", "bc"]);
    assert_eq!(tok.decode(&abc).unwrap(), "abc");

    let aaa = tok.encode("aaa", false).unwrap();
    let aaa_pieces: Vec<&str> = aaa.iter().map(|&id| tok.token_piece(id).unwrap()).collect();
    assert_eq!(aaa_pieces, vec!["▁", "aa", "a"]);

    // Mixed in-vocab Unicode ("é") + `<0xNN>` fallback for 3-byte CJK and 4-byte emojis!
    let unicode_text = "café 🚀 日本語 🦀!";
    let uni_ids = tok.encode(unicode_text, false).unwrap();
    let uni_pieces: Vec<&str> = uni_ids
        .iter()
        .map(|&id| tok.token_piece(id).unwrap())
        .collect();
    assert!(uni_pieces.contains(&"é"));
    assert!(uni_pieces.contains(&"<0xF0>"));
    assert!(uni_pieces.contains(&"<0x9F>"));
    assert!(uni_pieces.contains(&"<0x9A>"));
    assert!(uni_pieces.contains(&"<0x80>"));
    assert!(uni_pieces.contains(&"<0xA6>"));
    assert_eq!(tok.decode(&uni_ids).unwrap(), unicode_text);

    // Literal "<0x41>" must tokenize as ASCII chars, NOT byte token 0x41 ('A').
    let lit = tok.encode("<0x41>", false).unwrap();
    assert_eq!(tok.decode(&lit).unwrap(), "<0x41>");

    // Direct byte token `<0x20>` at index 0 must NOT be stripped as a SentencePiece dummy space.
    let byte_space_id = 3 + 0x20usize;
    assert_eq!(
        parse_spm_byte_token(tok.token_piece(byte_space_id).unwrap()),
        Some(0x20)
    );
    assert_eq!(tok.token_type(byte_space_id), Some(TokenType::Byte));
    let a_id = (0..tok.vocab_size())
        .find(|&id| tok.token_piece(id) == Some("a"))
        .unwrap();
    assert_eq!(tok.decode(&[byte_space_id, a_id]).unwrap(), " a");

    // Stream 4 `<0xNN>` tokens forming 🦀 through StreamingDecoder.
    let crab_bytes = "🦀".as_bytes();
    assert_eq!(crab_bytes, &[0xF0, 0x9F, 0xA6, 0x80]);
    let mut streamer = StreamingDecoder::new(&tok);
    assert_eq!(streamer.push(3 + 0xF0).unwrap(), "");
    assert!(streamer.has_pending());
    assert_eq!(streamer.push(3 + 0x9F).unwrap(), "");
    assert_eq!(streamer.push(3 + 0xA6).unwrap(), "");
    assert_eq!(streamer.push(3 + 0x80).unwrap(), "🦀");
    assert!(!streamer.has_pending());
    assert_eq!(streamer.flush(), "");
}

#[test]
fn gpt2_qwen_all_256_bytes_merge_ranks_and_streaming_utf8() {
    let extra = [
        "bc",
        "ab",
        "aa",
        "he",
        "hel",
        "hell",
        "hello",
        "Ġw",
        "Ġwo",
        "Ġwor",
        "Ġworl",
        "Ġworld",
        "ĊĊ",
        "ab_unused",
    ];
    let merges = [
        "b c", "a b", "a a", "h e", "he l", "hel l", "hell o", "Ġ w", "Ġw o", "Ġwo r", "Ġwor l",
        "Ġworl d", "Ċ Ċ",
    ];
    let (tokens, types, bos_id, eos_id, _) = build_gpt2_vocab(&extra);
    let merge_vals: Vec<GgufValue> = merges
        .iter()
        .map(|m| GgufValue::String((*m).to_string()))
        .collect();

    let bytes = SyntheticGgufBuilder::new()
        .add_kv("tokenizer.ggml.model", GgufValue::String("gpt2".into()))
        .add_kv("tokenizer.ggml.tokens", GgufValue::Array(tokens.clone()))
        .add_kv("tokenizer.ggml.token_type", GgufValue::Array(types.clone()))
        .add_kv(
            "tokenizer.ggml.merges",
            GgufValue::Array(merge_vals.clone()),
        )
        .add_kv("tokenizer.ggml.bos_token_id", GgufValue::Uint32(bos_id))
        .add_kv("tokenizer.ggml.eos_token_id", GgufValue::Uint32(eos_id))
        .add_kv("tokenizer.ggml.add_bos_token", GgufValue::Bool(false))
        .build_bytes();
    let gguf = GgufFile::from_bytes(bytes).unwrap();
    let tok = Tokenizer::from_gguf(&gguf).unwrap();

    assert_eq!(tok.model(), TokenizerModel::Gpt2);
    assert!(!tok.add_bos_token());
    assert_eq!(tok.merge_count(), merges.len());

    // 1. Verify GPT-2 byte-to-unicode table bijection across all 256 byte values.
    assert_eq!(gpt2_byte_to_char(0x20), 'Ġ');
    assert_eq!(gpt2_byte_to_char(0x0A), 'Ċ');
    for b in 0u8..=255 {
        let ch = gpt2_byte_to_char(b);
        assert_eq!(gpt2_char_to_byte(ch), Some(b));
    }
    let all_256: Vec<u8> = (0u8..=255).collect();
    assert_eq!(
        gpt2_unicode_to_bytes(&gpt2_bytes_to_unicode(&all_256)),
        all_256
    );

    // 2. Round-trip ALL 256 byte values through the full BPE encoder & decoder (with merges active!).
    let all_256_ids = tok.encode_bytes(&all_256, false).unwrap();
    assert_eq!(tok.decode_to_bytes(&all_256_ids).unwrap(), all_256);

    // Also test each individual byte 0..=255 in isolation.
    for b in 0u8..=255 {
        let ids = tok.encode_bytes(&[b], false).unwrap();
        assert_eq!(ids, vec![b as usize]);
        assert_eq!(tok.decode_to_bytes(&ids).unwrap(), vec![b]);
    }

    // 3. Merge-rank ordering: rank 0 ("b c") merges before rank 1 ("a b"); stale ("a","b") ignored!
    let abc_ids = tok.encode("abc", false).unwrap();
    let abc_pieces: Vec<&str> = abc_ids
        .iter()
        .map(|&id| tok.token_piece(id).unwrap())
        .collect();
    assert_eq!(abc_pieces, vec!["a", "bc"]);
    assert_eq!(tok.decode(&abc_ids).unwrap(), "abc");

    // Equal-rank leftmost tie-breaking on "aaa" -> ["aa", "a"].
    let aaa_ids = tok.encode("aaa", false).unwrap();
    let aaa_pieces: Vec<&str> = aaa_ids
        .iter()
        .map(|&id| tok.token_piece(id).unwrap())
        .collect();
    assert_eq!(aaa_pieces, vec!["aa", "a"]);

    // Multi-level merges with space (`Ġ`) and newline (`Ċ`) markers.
    let hw = tok.encode("hello world\n\n", false).unwrap();
    let hw_pieces: Vec<&str> = hw.iter().map(|&id| tok.token_piece(id).unwrap()).collect();
    assert_eq!(hw_pieces, vec!["hello", "Ġworld", "ĊĊ"]);
    assert_eq!(tok.decode(&hw).unwrap(), "hello world\n\n");

    // 4. Multi-byte UTF-8 split across 4 separate byte tokens streamed via StreamingDecoder.
    let emoji = "🦀"; // UTF-8: [0xF0, 0x9F, 0xA6, 0x80]
    let emoji_ids = tok.encode(emoji, false).unwrap();
    assert_eq!(emoji_ids, vec![0xF0, 0x9F, 0xA6, 0x80]);
    let mut decoder = StreamingDecoder::new(&tok);
    assert_eq!(decoder.push(emoji_ids[0]).unwrap(), "");
    assert!(decoder.has_pending());
    assert_eq!(decoder.push(emoji_ids[1]).unwrap(), "");
    assert!(decoder.has_pending());
    // Control token arriving mid-character must not corrupt buffered UTF-8 bytes.
    assert_eq!(decoder.push(bos_id as usize).unwrap(), "");
    assert!(decoder.has_pending());
    assert_eq!(decoder.push(emoji_ids[2]).unwrap(), "");
    assert!(decoder.has_pending());
    assert_eq!(decoder.push(emoji_ids[3]).unwrap(), "🦀");
    assert!(!decoder.has_pending());
    assert_eq!(decoder.flush(), "");

    // Stream mixed 1-, 2-, 3-, and 4-byte UTF-8 text byte-by-byte and verify exact reconstruction.
    let mixed = "Hi! café € 日本語 🚀 𝄞\n";
    let mixed_ids = tok.encode(mixed, false).unwrap();
    let mut streamed = String::new();
    for &id in &mixed_ids {
        streamed.push_str(&decoder.push(id).unwrap());
    }
    streamed.push_str(&decoder.flush());
    assert_eq!(streamed, mixed);

    // Invalid UTF-8 byte (0xFF) followed by valid ASCII emits U+FFFD + ASCII without stalling.
    assert_eq!(decoder.push(0xFF).unwrap(), "\u{FFFD}");
    assert_eq!(decoder.push(b'o' as usize).unwrap(), "o");
    assert_eq!(decoder.push(b'k' as usize).unwrap(), "k");
    assert!(!decoder.has_pending());

    // Truncated multi-byte sequence followed by EOS flush() emits U+FFFD cleanly.
    assert_eq!(decoder.push(0xF0).unwrap(), "");
    assert_eq!(decoder.push(0x9F).unwrap(), "");
    assert!(decoder.has_pending());
    assert_eq!(decoder.flush(), "\u{FFFD}");
    assert!(!decoder.has_pending());

    // 5. Qwen2 pre-tokenizer mode preserves exact lossless round-trip across edge inputs.
    let qwen_bytes = SyntheticGgufBuilder::new()
        .add_kv("tokenizer.ggml.model", GgufValue::String("gpt2".into()))
        .add_kv("tokenizer.ggml.pre", GgufValue::String("qwen2".into()))
        .add_kv("tokenizer.ggml.tokens", GgufValue::Array(tokens))
        .add_kv("tokenizer.ggml.token_type", GgufValue::Array(types))
        .add_kv("tokenizer.ggml.merges", GgufValue::Array(merge_vals))
        .add_kv("tokenizer.ggml.bos_token_id", GgufValue::Uint32(bos_id))
        .add_kv("tokenizer.ggml.eos_token_id", GgufValue::Uint32(eos_id))
        .build_bytes();
    let qwen_tok = Tokenizer::from_gguf(&GgufFile::from_bytes(qwen_bytes).unwrap()).unwrap();
    for sample in [
        "Hello world!\n",
        "Don't stop!  12345\r\n\t\thello world 🚀 're 'M   ",
        "   ",
        "日本語 123 !?!!",
    ] {
        let ids = qwen_tok.encode(sample, false).unwrap();
        assert_eq!(qwen_tok.decode(&ids).unwrap(), sample);
    }
}

#[test]
fn tokenizer_rejects_malformed_and_hostile_metadata_without_panic() {
    // Missing model key
    let missing_model = SyntheticGgufBuilder::new().build_bytes();
    assert!(matches!(
        Tokenizer::from_gguf(&GgufFile::from_bytes(missing_model).unwrap()),
        Err(GgufError::MissingMetadata(ref k)) if k == "tokenizer.ggml.model"
    ));

    // Unsupported model name
    let bad_model = SyntheticGgufBuilder::new()
        .add_kv(
            "tokenizer.ggml.model",
            GgufValue::String("wordpiece".into()),
        )
        .add_kv(
            "tokenizer.ggml.tokens",
            GgufValue::Array(vec![GgufValue::String("a".into())]),
        )
        .build_bytes();
    assert!(matches!(
        Tokenizer::from_gguf(&GgufFile::from_bytes(bad_model).unwrap()),
        Err(GgufError::Tokenizer(_))
    ));

    // Empty tokens array
    let empty_tokens = SyntheticGgufBuilder::new()
        .add_kv("tokenizer.ggml.model", GgufValue::String("llama".into()))
        .add_kv("tokenizer.ggml.tokens", GgufValue::Array(vec![]))
        .build_bytes();
    assert!(matches!(
        Tokenizer::from_gguf(&GgufFile::from_bytes(empty_tokens).unwrap()),
        Err(GgufError::Tokenizer(_))
    ));

    // Scores length mismatch
    let bad_scores = SyntheticGgufBuilder::new()
        .add_kv("tokenizer.ggml.model", GgufValue::String("llama".into()))
        .add_kv(
            "tokenizer.ggml.tokens",
            GgufValue::Array(vec![
                GgufValue::String("a".into()),
                GgufValue::String("b".into()),
            ]),
        )
        .add_kv(
            "tokenizer.ggml.scores",
            GgufValue::Array(vec![GgufValue::Float32(0.0)]),
        )
        .build_bytes();
    assert!(matches!(
        Tokenizer::from_gguf(&GgufFile::from_bytes(bad_scores).unwrap()),
        Err(GgufError::Tokenizer(_))
    ));

    // Invalid token_type integer (99)
    let bad_tt = SyntheticGgufBuilder::new()
        .add_kv("tokenizer.ggml.model", GgufValue::String("llama".into()))
        .add_kv(
            "tokenizer.ggml.tokens",
            GgufValue::Array(vec![GgufValue::String("a".into())]),
        )
        .add_kv(
            "tokenizer.ggml.token_type",
            GgufValue::Array(vec![GgufValue::Int32(99)]),
        )
        .build_bytes();
    assert!(matches!(
        Tokenizer::from_gguf(&GgufFile::from_bytes(bad_tt).unwrap()),
        Err(GgufError::Tokenizer(_))
    ));

    // Malformed GPT-2 merge entry lacking space
    let bad_merge = SyntheticGgufBuilder::new()
        .add_kv("tokenizer.ggml.model", GgufValue::String("gpt2".into()))
        .add_kv(
            "tokenizer.ggml.tokens",
            GgufValue::Array(vec![GgufValue::String("a".into())]),
        )
        .add_kv(
            "tokenizer.ggml.merges",
            GgufValue::Array(vec![GgufValue::String("nospace".into())]),
        )
        .build_bytes();
    assert!(matches!(
        Tokenizer::from_gguf(&GgufFile::from_bytes(bad_merge).unwrap()),
        Err(GgufError::Tokenizer(_))
    ));

    // Out-of-bounds token ID in StreamingDecoder::push returns error and preserves buffered bytes.
    let (tokens, types, _, _, vocab) = build_gpt2_vocab(&[]);
    let valid_gpt2 = SyntheticGgufBuilder::new()
        .add_kv("tokenizer.ggml.model", GgufValue::String("gpt2".into()))
        .add_kv("tokenizer.ggml.tokens", GgufValue::Array(tokens))
        .add_kv("tokenizer.ggml.token_type", GgufValue::Array(types))
        .build_bytes();
    let tok = Tokenizer::from_gguf(&GgufFile::from_bytes(valid_gpt2).unwrap()).unwrap();
    let mut dec = StreamingDecoder::new(&tok);
    assert_eq!(dec.push(0xC3).unwrap(), ""); // first byte of 'é'
    assert!(matches!(dec.push(vocab + 10), Err(GgufError::Tokenizer(_))));
    assert!(dec.has_pending());
    assert_eq!(dec.push(0xA9).unwrap(), "é");
}

#[test]
fn cli_tokenize_and_run_end_to_end_llama_and_qwen2_deterministic() {
    let dir = tempdir().unwrap();

    let llama_path = dir.path().join("synthetic_llama_q8.gguf");
    fs::write(
        &llama_path,
        build_runnable_synthetic_gguf("llama", GgmlType::Q8_0, false, false, 128, None, None, true),
    )
    .unwrap();

    let qwen2_path = dir.path().join("synthetic_qwen2_q4.gguf");
    fs::write(
        &qwen2_path,
        build_runnable_synthetic_gguf("qwen2", GgmlType::Q4_0, true, true, 128, None, None, false),
    )
    .unwrap();

    let qwen2_q4k_path = dir.path().join("synthetic_qwen2_q4k.gguf");
    fs::write(
        &qwen2_q4k_path,
        build_runnable_synthetic_gguf("qwen2", GgmlType::Q4_K, true, false, 64, None, None, true),
    )
    .unwrap();

    // 1. Subprocess CLI `tokenize` on Llama (default BOS + `--no-bos`).
    let tok_bos = Command::new(ggufkit_bin())
        .args(["tokenize", llama_path.to_str().unwrap(), "hello world!"])
        .output()
        .expect("cli tokenize should execute");
    assert!(
        tok_bos.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&tok_bos.stderr)
    );
    let tok_bos_stdout = String::from_utf8(tok_bos.stdout).unwrap();
    assert!(tok_bos_stdout.contains("Model:   llama"));
    assert!(tok_bos_stdout.contains("Count:   4"));
    assert!(tok_bos_stdout.contains("\"<s>\""));
    assert!(tok_bos_stdout.contains("\"▁hello\""));
    assert!(tok_bos_stdout.contains("\"▁world\""));
    assert!(tok_bos_stdout.contains("\"!\""));
    assert!(tok_bos_stdout.contains("Decoded: hello world!"));

    let tok_no_bos = Command::new(ggufkit_bin())
        .args([
            "tokenize",
            llama_path.to_str().unwrap(),
            "hello world!",
            "--no-bos",
        ])
        .output()
        .expect("cli tokenize --no-bos should execute");
    assert!(tok_no_bos.status.success());
    let tok_no_bos_stdout = String::from_utf8(tok_no_bos.stdout).unwrap();
    assert!(tok_no_bos_stdout.contains("Count:   3"));
    assert!(!tok_no_bos_stdout.contains("\"<s>\""));
    assert!(tok_no_bos_stdout.contains("Decoded: hello world!"));

    // 2. Subprocess CLI `tokenize` on Qwen2 (`gpt2` mode).
    let qwen_tok = Command::new(ggufkit_bin())
        .args(["tokenize", qwen2_path.to_str().unwrap(), "hello world\n"])
        .output()
        .expect("cli tokenize qwen2 should execute");
    assert!(qwen_tok.status.success());
    let qwen_tok_stdout = String::from_utf8(qwen_tok.stdout).unwrap();
    assert!(qwen_tok_stdout.contains("Model:   gpt2"));
    assert!(qwen_tok_stdout.contains("\"hello\""));
    assert!(qwen_tok_stdout.contains("\"Ġworld\""));
    assert!(qwen_tok_stdout.contains("\"Ċ\""));

    // 3. Subprocess CLI `run --temp 0.0 --seed 42 --max-tokens 8` on Llama (deterministic across runs).
    let run_llama = || {
        Command::new(ggufkit_bin())
            .args([
                "run",
                llama_path.to_str().unwrap(),
                "--prompt",
                "hello world",
                "--temp",
                "0.0",
                "--seed",
                "42",
                "--max-tokens",
                "8",
            ])
            .output()
            .expect("cli run llama should execute")
    };
    let r1 = run_llama();
    let r2 = run_llama();
    assert!(
        r1.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&r1.stderr)
    );
    assert!(r2.status.success());
    assert_eq!(
        r1.stdout, r2.stdout,
        "greedy llama run must be deterministic"
    );
    let llama_text = String::from_utf8(r1.stdout).expect("stdout must be valid UTF-8");
    assert!(!llama_text.is_empty());
    let (prefill_tps, decode_tps, ctx_used, ctx_max) =
        parse_run_stderr_stats(&String::from_utf8(r1.stderr).unwrap());
    assert!(prefill_tps > 0.0);
    assert!(decode_tps > 0.0);
    // Prompt "hello world" = [<s>, ▁hello, ▁world] (3 tokens) + 8 generated = 11 tokens; ctx clamped to 128.
    assert_eq!(ctx_used, 11);
    assert_eq!(ctx_max, 128);

    // 4. Subprocess CLI `run` on Qwen2 (`Q4_0` tied + QKV biases + `--threads 2`) & Qwen2 (`Q4_K`).
    let run_qwen = |path: &std::path::Path| {
        Command::new(ggufkit_bin())
            .args([
                "run",
                path.to_str().unwrap(),
                "--prompt",
                "hello world",
                "--temp",
                "0.0",
                "--seed",
                "42",
                "--max-tokens",
                "8",
                "--threads",
                "2",
            ])
            .output()
            .expect("cli run qwen2 should execute")
    };
    let q1 = run_qwen(&qwen2_path);
    let q2 = run_qwen(&qwen2_path);
    assert!(
        q1.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&q1.stderr)
    );
    assert!(q2.status.success());
    assert_eq!(
        q1.stdout, q2.stdout,
        "greedy qwen2 run must be deterministic"
    );
    let _ = String::from_utf8(q1.stdout).expect("qwen2 stdout must be valid UTF-8");
    let (_, _, q_used, q_max) = parse_run_stderr_stats(&String::from_utf8(q1.stderr).unwrap());
    assert!((2..=10).contains(&q_used));
    assert_eq!(q_max, 128);

    let q4k = run_qwen(&qwen2_q4k_path);
    assert!(
        q4k.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&q4k.stderr)
    );
    let _ = String::from_utf8(q4k.stdout).expect("q4k stdout must be valid UTF-8");
    let (_, _, q4k_used, q4k_max) = parse_run_stderr_stats(&String::from_utf8(q4k.stderr).unwrap());
    assert_eq!(q4k_used, 10); // 2 prompt tokens + 8 generated
    assert_eq!(q4k_max, 64);

    // 5. Stochastic seeded sampling reproducibility via CLI.
    let run_seeded = || {
        Command::new(ggufkit_bin())
            .args([
                "run",
                llama_path.to_str().unwrap(),
                "--prompt",
                "hello",
                "--temp",
                "0.8",
                "--top-k",
                "16",
                "--top-p",
                "0.9",
                "--repeat-penalty",
                "1.15",
                "--seed",
                "12345",
                "--max-tokens",
                "8",
            ])
            .output()
            .expect("cli seeded run should execute")
    };
    let s1 = run_seeded();
    let s2 = run_seeded();
    assert!(s1.status.success());
    assert_eq!(s1.stdout, s2.stdout);
}

#[test]
fn run_stop_conditions_eos_ctx_exhaustion_padded_vocab_and_interrupt() {
    // 1. Immediate EOS stop: bias output.weight exclusively onto EOS token (id = 2 for Llama).
    let eos_gguf = GgufFile::from_bytes(build_runnable_synthetic_gguf(
        "llama",
        GgmlType::F32,
        false,
        false,
        32,
        None,
        Some(2),
        false,
    ))
    .unwrap();
    let mut out = Vec::new();
    let mut err = Vec::new();
    let stats = execute_run(
        &eos_gguf,
        &RunOptions {
            prompt: "hello".into(),
            max_tokens: 16,
            ctx_size: 32,
            temp: 0.0,
            top_k: 40,
            top_p: 0.9,
            repeat_penalty: 1.0,
            repeat_last_n: 64,
            seed: 42,
            threads: None,
        },
        &AtomicBool::new(false),
        &mut out,
        &mut err,
    )
    .unwrap();
    assert_eq!(stats.stop_reason, StopReason::Eos);
    assert_eq!(stats.generated_tokens, 0);
    assert_eq!(stats.prefill_tokens, 2); // <s>, ▁hello
    assert_eq!(stats.ctx_used, 2);
    assert!(out.is_empty());
    let _ = parse_run_stderr_stats(&String::from_utf8(err).unwrap());

    // 2. Context exhaustion stop: prompt = 2 tokens, ctx_size = 4, max_tokens = 20 -> 2 generated, ctx 4/4.
    let normal_gguf = GgufFile::from_bytes(build_runnable_synthetic_gguf(
        "llama",
        GgmlType::F32,
        false,
        false,
        32,
        None,
        None,
        true,
    ))
    .unwrap();
    let mut out = Vec::new();
    let mut err = Vec::new();
    let stats = execute_run(
        &normal_gguf,
        &RunOptions {
            prompt: "hello".into(),
            max_tokens: 20,
            ctx_size: 4,
            temp: 0.0,
            top_k: 40,
            top_p: 0.9,
            repeat_penalty: 1.1,
            repeat_last_n: 64,
            seed: 42,
            threads: None,
        },
        &AtomicBool::new(false),
        &mut out,
        &mut err,
    )
    .unwrap();
    assert_eq!(stats.stop_reason, StopReason::ContextExhausted);
    assert_eq!(stats.prefill_tokens, 2);
    assert_eq!(stats.generated_tokens, 2);
    assert_eq!(stats.ctx_used, 4);
    assert_eq!(stats.ctx_max, 4);
    let (_, _, u, m) = parse_run_stderr_stats(&String::from_utf8(err).unwrap());
    assert_eq!((u, m), (4, 4));

    // 3. Padded embedding table: tensor vocab = 400 while tokenizer vocab = 368, output row 399
    // has massive weight. Sampling must clamp to tokenizer vocab and never emit out-of-vocab IDs.
    let padded_gguf = GgufFile::from_bytes(build_runnable_synthetic_gguf(
        "llama",
        GgmlType::F32,
        false,
        false,
        32,
        Some(400),
        Some(399),
        false,
    ))
    .unwrap();
    let mut out = Vec::new();
    let mut err = Vec::new();
    let padded_stats = execute_run(
        &padded_gguf,
        &RunOptions {
            prompt: "hello".into(),
            max_tokens: 4,
            ctx_size: 32,
            temp: 0.0,
            top_k: 40,
            top_p: 0.9,
            repeat_penalty: 1.1,
            repeat_last_n: 64,
            seed: 42,
            threads: None,
        },
        &AtomicBool::new(false),
        &mut out,
        &mut err,
    )
    .unwrap();
    assert_eq!(padded_stats.generated_tokens, 4);
    assert!(String::from_utf8(out).is_ok());

    // 4. Verify per-token flush + mid-stream interrupt via custom FlushCountingWriter.
    struct InterruptingWriter {
        buf: Vec<u8>,
        flushes: usize,
        stop_after_flushes: usize,
        flag: Arc<AtomicBool>,
    }
    impl Write for InterruptingWriter {
        fn write(&mut self, data: &[u8]) -> io::Result<usize> {
            self.buf.extend_from_slice(data);
            Ok(data.len())
        }
        fn flush(&mut self) -> io::Result<()> {
            self.flushes += 1;
            if self.flushes >= self.stop_after_flushes {
                self.flag.store(true, Ordering::Relaxed);
            }
            Ok(())
        }
    }

    let flag = Arc::new(AtomicBool::new(false));
    let mut writer = InterruptingWriter {
        buf: Vec::new(),
        flushes: 0,
        stop_after_flushes: 2,
        flag: Arc::clone(&flag),
    };
    let mut err = Vec::new();
    let int_stats = execute_run(
        &normal_gguf,
        &RunOptions {
            prompt: "hello".into(),
            max_tokens: 20,
            ctx_size: 32,
            temp: 0.0,
            top_k: 40,
            top_p: 0.9,
            repeat_penalty: 1.1,
            repeat_last_n: 64,
            seed: 42,
            threads: None,
        },
        &flag,
        &mut writer,
        &mut err,
    )
    .unwrap();
    assert_eq!(int_stats.stop_reason, StopReason::Interrupted);
    assert_eq!(int_stats.generated_tokens, 2);
    assert_eq!(writer.flushes, 2);
    assert!(String::from_utf8(writer.buf).is_ok());

    // 5. Invalid arguments fail cleanly without panic.
    let mut dummy = Vec::new();
    assert!(matches!(
        execute_run(
            &normal_gguf,
            &RunOptions {
                prompt: "hello".into(),
                max_tokens: 4,
                ctx_size: 0,
                temp: 0.0,
                top_k: 40,
                top_p: 0.9,
                repeat_penalty: 1.1,
                repeat_last_n: 64,
                seed: 42,
                threads: None,
            },
            &AtomicBool::new(false),
            &mut dummy,
            &mut Vec::new(),
        ),
        Err(GgufError::InvalidArgument(_))
    ));
    assert!(matches!(
        execute_run(
            &normal_gguf,
            &RunOptions {
                prompt: "hello".into(),
                max_tokens: 4,
                ctx_size: 16,
                temp: 0.0,
                top_k: 40,
                top_p: 0.9,
                repeat_penalty: 1.1,
                repeat_last_n: 64,
                seed: 42,
                threads: Some(0),
            },
            &AtomicBool::new(false),
            &mut dummy,
            &mut Vec::new(),
        ),
        Err(GgufError::InvalidArgument(_))
    ));
    assert!(matches!(
        execute_run(
            &normal_gguf,
            &RunOptions {
                prompt: "hello world!".into(), // 4 tokens > ctx_size 2
                max_tokens: 4,
                ctx_size: 2,
                temp: 0.0,
                top_k: 40,
                top_p: 0.9,
                repeat_penalty: 1.1,
                repeat_last_n: 64,
                seed: 42,
                threads: None,
            },
            &AtomicBool::new(false),
            &mut dummy,
            &mut Vec::new(),
        ),
        Err(GgufError::InvalidArgument(_))
    ));

    // Verify execute_tokenize API directly as well.
    let mut tok_out = Vec::new();
    let ids = execute_tokenize(&normal_gguf, "hello", false, &mut tok_out).unwrap();
    assert_eq!(ids.len(), 2);
    let rendered = String::from_utf8(tok_out).unwrap();
    assert!(rendered.contains("Decoded: hello"));
}

#[test]
fn run_edge_cases_partial_utf8_flush_vocab_mismatch_max_tokens_zero_and_empty_prompt() {
    // 1. Mid-character `--max-tokens 1` cutoff on partial 4-byte UTF-8 starter `0xF0`
    // (byte token id = 3 + 0xF0 = 243 in build_spm_vocab): decoder.flush_into must emit U+FFFD!
    let partial_utf8_gguf = GgufFile::from_bytes(build_runnable_synthetic_gguf(
        "llama",
        GgmlType::F32,
        false,
        false,
        32,
        None,
        Some(3 + 0xF0),
        false,
    ))
    .unwrap();
    let mut out = Vec::new();
    let mut err = Vec::new();
    let stats = execute_run(
        &partial_utf8_gguf,
        &RunOptions {
            prompt: "hello".into(),
            max_tokens: 1,
            ctx_size: 32,
            temp: 0.0,
            top_k: 40,
            top_p: 0.9,
            repeat_penalty: 1.0,
            repeat_last_n: 64,
            seed: 42,
            threads: None,
        },
        &AtomicBool::new(false),
        &mut out,
        &mut err,
    )
    .unwrap();
    assert_eq!(stats.stop_reason, StopReason::MaxTokens);
    assert_eq!(stats.generated_tokens, 1);
    assert_eq!(String::from_utf8(out).unwrap(), "\u{FFFD}");

    // 2. `--max-tokens 0` prefills cleanly and emits 0 decode tokens with decode_tok_s == 0.0.
    let mut out = Vec::new();
    let mut err = Vec::new();
    let zero_stats = execute_run(
        &partial_utf8_gguf,
        &RunOptions {
            prompt: "hello".into(),
            max_tokens: 0,
            ctx_size: 32,
            temp: 0.0,
            top_k: 40,
            top_p: 0.9,
            repeat_penalty: 1.0,
            repeat_last_n: 64,
            seed: 42,
            threads: None,
        },
        &AtomicBool::new(false),
        &mut out,
        &mut err,
    )
    .unwrap();
    assert_eq!(zero_stats.stop_reason, StopReason::MaxTokens);
    assert_eq!(zero_stats.prefill_tokens, 2);
    assert_eq!(zero_stats.generated_tokens, 0);
    assert_eq!(zero_stats.decode_tok_s, 0.0);
    assert!(out.is_empty());

    // 3. `prompt_tokens.len() == effective_ctx` fills context during prefill -> ContextExhausted.
    let mut out = Vec::new();
    let mut err = Vec::new();
    let full_ctx_stats = execute_run(
        &partial_utf8_gguf,
        &RunOptions {
            prompt: "hello".into(), // 2 tokens: [<s>, ▁hello]
            max_tokens: 8,
            ctx_size: 2,
            temp: 0.0,
            top_k: 40,
            top_p: 0.9,
            repeat_penalty: 1.0,
            repeat_last_n: 64,
            seed: 42,
            threads: None,
        },
        &AtomicBool::new(false),
        &mut out,
        &mut err,
    )
    .unwrap();
    assert_eq!(full_ctx_stats.stop_reason, StopReason::ContextExhausted);
    assert_eq!(full_ctx_stats.prefill_tokens, 2);
    assert_eq!(full_ctx_stats.generated_tokens, 0);
    assert_eq!(full_ctx_stats.ctx_used, 2);
    assert_eq!(full_ctx_stats.ctx_max, 2);
    assert!(out.is_empty());

    // 4. `tokenizer.vocab_size() > model.config().vocab_size`: prompt containing token ID
    // >= model_vocab fails cleanly upfront with GgufError::Inference without panicking.
    // `build_runnable_synthetic_gguf` Llama tokenizer has 368 tokens ("▁hello" is near the end);
    // give the embedding tensor only 260 rows so "▁hello" exceeds model.config().vocab_size.
    let shrunk_embd_gguf = GgufFile::from_bytes(build_runnable_synthetic_gguf(
        "llama",
        GgmlType::F32,
        false,
        false,
        32,
        Some(260),
        None,
        false,
    ))
    .unwrap();
    assert!(matches!(
        execute_run(
            &shrunk_embd_gguf,
            &RunOptions {
                prompt: "hello".into(),
                max_tokens: 4,
                ctx_size: 32,
                temp: 0.0,
                top_k: 40,
                top_p: 0.9,
                repeat_penalty: 1.0,
                repeat_last_n: 64,
                seed: 42,
                threads: None,
            },
            &AtomicBool::new(false),
            &mut Vec::new(),
            &mut Vec::new(),
        ),
        Err(GgufError::Inference(_))
    ));

    // 5. Empty prompt on a model with NO BOS and NO EOS fails cleanly with InvalidArgument.
    let n_embd = 64u64;
    let kv_dim = 32u64;
    let ffn_dim = 128u64;
    let (tokens, types, _, _, vocab_size) = build_gpt2_vocab(&[]);
    let no_bos_eos = SyntheticGgufBuilder::new()
        .add_kv("general.architecture", GgufValue::String("qwen2".into()))
        .add_kv("qwen2.block_count", GgufValue::Uint32(1))
        .add_kv("qwen2.embedding_length", GgufValue::Uint32(n_embd as u32))
        .add_kv(
            "qwen2.feed_forward_length",
            GgufValue::Uint32(ffn_dim as u32),
        )
        .add_kv("qwen2.attention.head_count", GgufValue::Uint32(4))
        .add_kv("qwen2.attention.head_count_kv", GgufValue::Uint32(2))
        .add_kv(
            "qwen2.attention.layer_norm_rms_epsilon",
            GgufValue::Float32(1e-5),
        )
        .add_kv("qwen2.context_length", GgufValue::Uint32(16))
        .add_kv("tokenizer.ggml.model", GgufValue::String("gpt2".into()))
        .add_kv("tokenizer.ggml.tokens", GgufValue::Array(tokens))
        .add_kv("tokenizer.ggml.token_type", GgufValue::Array(types))
        .add_tensor_raw(
            "token_embd.weight",
            vec![n_embd, vocab_size as u64],
            GgmlType::F32,
            encode_f32(&vec![0.01; n_embd as usize * vocab_size]),
        )
        .add_tensor_raw(
            "output_norm.weight",
            vec![n_embd],
            GgmlType::F32,
            encode_f32(&vec![1.0; n_embd as usize]),
        )
        .add_tensor_raw(
            "blk.0.attn_norm.weight",
            vec![n_embd],
            GgmlType::F32,
            encode_f32(&vec![1.0; n_embd as usize]),
        )
        .add_tensor_raw(
            "blk.0.attn_q.weight",
            vec![n_embd, n_embd],
            GgmlType::F32,
            encode_f32(&vec![0.01; (n_embd * n_embd) as usize]),
        )
        .add_tensor_raw(
            "blk.0.attn_k.weight",
            vec![n_embd, kv_dim],
            GgmlType::F32,
            encode_f32(&vec![0.01; (n_embd * kv_dim) as usize]),
        )
        .add_tensor_raw(
            "blk.0.attn_v.weight",
            vec![n_embd, kv_dim],
            GgmlType::F32,
            encode_f32(&vec![0.01; (n_embd * kv_dim) as usize]),
        )
        .add_tensor_raw(
            "blk.0.attn_output.weight",
            vec![n_embd, n_embd],
            GgmlType::F32,
            encode_f32(&vec![0.01; (n_embd * n_embd) as usize]),
        )
        .add_tensor_raw(
            "blk.0.ffn_norm.weight",
            vec![n_embd],
            GgmlType::F32,
            encode_f32(&vec![1.0; n_embd as usize]),
        )
        .add_tensor_raw(
            "blk.0.ffn_gate.weight",
            vec![n_embd, ffn_dim],
            GgmlType::F32,
            encode_f32(&vec![0.01; (n_embd * ffn_dim) as usize]),
        )
        .add_tensor_raw(
            "blk.0.ffn_up.weight",
            vec![n_embd, ffn_dim],
            GgmlType::F32,
            encode_f32(&vec![0.01; (n_embd * ffn_dim) as usize]),
        )
        .add_tensor_raw(
            "blk.0.ffn_down.weight",
            vec![ffn_dim, n_embd],
            GgmlType::F32,
            encode_f32(&vec![0.01; (ffn_dim * n_embd) as usize]),
        );
    let no_bos_eos_gguf = GgufFile::from_bytes(no_bos_eos.build_bytes()).unwrap();
    assert!(matches!(
        execute_run(
            &no_bos_eos_gguf,
            &RunOptions {
                prompt: String::new(),
                max_tokens: 4,
                ctx_size: 16,
                temp: 0.0,
                top_k: 40,
                top_p: 0.9,
                repeat_penalty: 1.0,
                repeat_last_n: 64,
                seed: 42,
                threads: None,
            },
            &AtomicBool::new(false),
            &mut Vec::new(),
            &mut Vec::new(),
        ),
        Err(GgufError::InvalidArgument(_))
    ));
}

#[cfg(unix)]
#[test]
fn cli_run_handles_real_sigint_gracefully_without_corrupting_output() {
    use std::ffi::c_int;
    use std::io::Read;
    use std::process::Stdio;

    extern "C" {
        fn kill(pid: c_int, sig: c_int) -> c_int;
    }

    let dir = tempdir().unwrap();
    let model_path = dir.path().join("sigint_llama.gguf");
    fs::write(
        &model_path,
        build_runnable_synthetic_gguf(
            "llama",
            GgmlType::Q4_0,
            false,
            false,
            4096,
            None,
            None,
            true,
        ),
    )
    .unwrap();

    let mut child = Command::new(ggufkit_bin())
        .args([
            "run",
            model_path.to_str().unwrap(),
            "--prompt",
            "hello",
            "--max-tokens",
            "4000",
            "--ctx-size",
            "4096",
            "--temp",
            "0.0",
            "--seed",
            "42",
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn ggufkit run");

    let mut child_stdout = child.stdout.take().expect("piped stdout");
    let mut child_stderr = child.stderr.take().expect("piped stderr");

    // Wait for the very first streamed byte: guarantees SigintGuard is installed and per-token
    // stdout flushing is active in the decode loop.
    let mut first_byte = [0u8; 1];
    child_stdout
        .read_exact(&mut first_byte)
        .expect("child should flush first token immediately");

    // Send real POSIX SIGINT (2).
    let pid = child.id() as c_int;
    let rc = unsafe { kill(pid, 2) };
    assert_eq!(rc, 0, "kill(SIGINT) should succeed");

    let mut rest_stdout = Vec::from(first_byte);
    child_stdout
        .read_to_end(&mut rest_stdout)
        .expect("read remaining stdout");
    let mut stderr_bytes = Vec::new();
    child_stderr
        .read_to_end(&mut stderr_bytes)
        .expect("read stderr");

    let status = child.wait().expect("wait for child");
    assert!(
        status.success(),
        "child should exit gracefully on SIGINT, got status {status:?}, stderr: {}",
        String::from_utf8_lossy(&stderr_bytes)
    );

    let text = String::from_utf8(rest_stdout).expect("streamed stdout must be valid UTF-8");
    assert!(!text.is_empty());

    let stderr_text = String::from_utf8(stderr_bytes).expect("stderr must be valid UTF-8");
    let (_, _, ctx_used, ctx_max) = parse_run_stderr_stats(&stderr_text);
    assert_eq!(ctx_max, 4096);
    assert!(
        ctx_used < 4000,
        "expected SIGINT to stop generation well before 4000 tokens, got ctx_used={ctx_used}"
    );
}
