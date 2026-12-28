//! Hardening Round 3 — Adversarial Fuzzing, Hostile GGUFs, Unsafe & Panic Safety Audit.
//!
//! Deterministic security & reliability test suite verifying that untrusted, truncated,
//! mutated, overflowing, or hostile GGUF files and CLI/inference arguments never panic,
//! OOM-abort, hang, or trigger undefined behavior.

mod common;

use std::fs;
use std::process::Command;
use std::sync::atomic::AtomicBool;

use ggufkit::cli::{execute_bench, execute_run, BenchOptions, RunOptions, StopReason};
use ggufkit::fit::{self, FitOptions};
use ggufkit::gguf::{
    align_up, GgmlType, GgufFile, GgufValue, GgufValueType, DEFAULT_ALIGNMENT, GGUF_MAGIC,
    MAX_ARRAY_DEPTH,
};
use ggufkit::model::{KvCache, LlamaModel, ScratchBuffers};
use ggufkit::ops::{self, MAX_THREADS};
use ggufkit::sampler::{Sampler, SamplerConfig};
use ggufkit::tokenizer::Tokenizer;
use ggufkit::tui::{self, App};
use ggufkit::verify::{compute_file_sha256, verify_gguf, verify_gguf_file, VerifyIssue};
use ggufkit::GgufError;
use ratatui::backend::TestBackend;
use ratatui::Terminal;
use tempfile::tempdir;

use common::{
    build_tiny_llama_gguf, build_tiny_qwen2_gguf, encode_f32, encode_q4_0, encode_q8_0,
    write_gguf_string, SyntheticGgufBuilder,
};
use ggufkit::quant::QuantTensorRef;

fn ggufkit_bin() -> Command {
    Command::new(env!("CARGO_BIN_EXE_ggufkit"))
}

fn header_bytes(magic: [u8; 4], version: u32, tensor_count: u64, kv_count: u64) -> Vec<u8> {
    let mut buf = Vec::with_capacity(24);
    buf.extend_from_slice(&magic);
    buf.extend_from_slice(&version.to_le_bytes());
    buf.extend_from_slice(&tensor_count.to_le_bytes());
    buf.extend_from_slice(&kv_count.to_le_bytes());
    buf
}

fn write_raw_tensor_entry(
    buf: &mut Vec<u8>,
    name: &str,
    dims: &[u64],
    ggml_type_id: u32,
    offset: u64,
) {
    write_gguf_string(buf, name);
    buf.extend_from_slice(&(dims.len() as u32).to_le_bytes());
    for &d in dims {
        buf.extend_from_slice(&d.to_le_bytes());
    }
    buf.extend_from_slice(&ggml_type_id.to_le_bytes());
    buf.extend_from_slice(&offset.to_le_bytes());
}

/// Deterministic SplitMix64 PRNG for 100% reproducible mutation fuzzing.
struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_usize(&mut self, upper: usize) -> usize {
        if upper == 0 {
            0
        } else {
            (self.next_u64() as usize) % upper
        }
    }
}

/// 1. Truncated GGUF files at EVERY byte boundary from `0..=header+kv+tensor_info` (and beyond).
#[test]
fn truncated_gguf_at_every_byte_boundary_never_panics() {
    let dir = tempdir().expect("tempdir");

    // Compact GGUF with diverse KV types (string, u32, f32, bool, array<string>, nested array)
    // and multiple tensor types (F32, Q8_0, Q4_0).
    let raw = SyntheticGgufBuilder::new()
        .alignment(32)
        .add_kv("general.architecture", GgufValue::String("llama".into()))
        .add_kv("general.name", GgufValue::String("trunc-test".into()))
        .add_kv("llama.block_count", GgufValue::Uint32(1))
        .add_kv("llama.embedding_length", GgufValue::Uint32(32))
        .add_kv("llama.attention.head_count", GgufValue::Uint32(2))
        .add_kv(
            "llama.attention.layer_norm_rms_epsilon",
            GgufValue::Float32(1e-5),
        )
        .add_kv("tokenizer.ggml.add_bos_token", GgufValue::Bool(true))
        .add_kv(
            "tokenizer.ggml.tokens",
            GgufValue::Array(vec![
                GgufValue::String("<s>".into()),
                GgufValue::String("</s>".into()),
                GgufValue::String("hello".into()),
            ]),
        )
        .add_kv(
            "custom.nested",
            GgufValue::Array(vec![GgufValue::Array(vec![
                GgufValue::Uint8(1),
                GgufValue::Uint8(2),
            ])]),
        )
        .add_tensor_raw("t_f32", vec![8], GgmlType::F32, encode_f32(&[0.25; 8]))
        .add_tensor_raw("t_q8", vec![32, 2], GgmlType::Q8_0, encode_q8_0(&[0.1; 64]))
        .add_tensor_raw(
            "t_q4",
            vec![32, 2],
            GgmlType::Q4_0,
            encode_q4_0(&[-0.1; 64]),
        )
        .build_bytes();

    let valid = GgufFile::from_bytes(raw.clone()).expect("baseline GGUF must parse");
    let header_end = valid.header_end_offset();
    let data_start = valid.tensor_data_start() as usize;
    assert!(header_end > 24 && data_start >= header_end && raw.len() > data_start);
    assert!(verify_gguf_file(&valid).ok);

    // Exhaustively test EVERY single byte boundary 0..=raw.len() via `from_bytes`,
    // and EVERY single byte boundary 0..=data_start via on-disk mmap `GgufFile::open`.
    let trunc_path = dir.path().join("trunc.gguf");
    for len in 0..=raw.len() {
        let prefix = raw[..len].to_vec();
        let mem_res = GgufFile::from_bytes(prefix.clone());

        if len < header_end {
            assert!(
                matches!(
                    mem_res,
                    Err(GgufError::UnexpectedEof { .. } | GgufError::BoundsOverflow(_))
                ),
                "truncation at byte {len}/{header_end} must fail cleanly, got {:?}",
                mem_res.as_ref().map(|g| g.file_len())
            );
        } else {
            let parsed = mem_res.unwrap_or_else(|e| {
                panic!("len={len} >= header_end={header_end} should parse directory: {e}")
            });
            let report = verify_gguf_file(&parsed);
            if len < raw.len() {
                assert!(
                    !report.ok
                        && report
                            .issues
                            .iter()
                            .any(|i| matches!(i, VerifyIssue::OutOfBounds { .. })),
                    "truncated payload at len={len} (< {}) must fail verify with OutOfBounds",
                    raw.len()
                );
                // Last tensor must fail zero-copy slice access cleanly.
                assert!(matches!(
                    parsed.tensor_data_by_name("t_q4"),
                    Err(GgufError::TensorOutOfBounds { .. })
                ));
            } else {
                assert!(report.ok);
            }
            // Fit and LlamaModel::from_gguf must never panic on truncated payloads.
            let _ = fit::calculate_fit(&parsed, &FitOptions::default());
            let _ = LlamaModel::from_gguf(&parsed);
        }

        // Exercise actual mmap `GgufFile::open` across every header+kv+tensor_info+padding byte
        // plus key payload truncation boundaries.
        if len <= data_start || len == raw.len() - 1 || len == raw.len() {
            fs::write(&trunc_path, &prefix).expect("write truncated file");
            let file_res = GgufFile::open(&trunc_path);
            if len < header_end {
                assert!(
                    file_res.is_err(),
                    "mmap open at byte {len}/{header_end} must return Err"
                );
            } else {
                assert!(
                    file_res.is_ok(),
                    "mmap open at byte {len} >= header_end={header_end} should parse header"
                );
            }
        }
    }

    // Opening a directory (non-regular file) must fail cleanly without touching mmap UB.
    assert!(matches!(GgufFile::open(dir.path()), Err(GgufError::Io(_))));
}

/// 2. Hostile headers and metadata KV entries: bad magic, invalid versions, u64::MAX counts/lengths,
///    deep recursive arrays (depth 100), invalid UTF-8, invalid bools, unknown value types.
#[test]
fn hostile_headers_and_metadata_kvs_return_clean_errors() {
    // (a) Bad magic bytes
    for bad_magic in [*b"NOPE", *b"\0\0\0\0", *b"gguf", *b"GGU\0"] {
        let raw = header_bytes(bad_magic, 3, 0, 0);
        assert!(matches!(
            GgufFile::from_bytes(raw),
            Err(GgufError::InvalidMagic(m)) if m == bad_magic
        ));
    }

    // (b) Unsupported versions: 0, 1, 4, u32::MAX
    for bad_ver in [0_u32, 1, 4, u32::MAX] {
        let raw = header_bytes(GGUF_MAGIC, bad_ver, 0, 0);
        assert!(matches!(
            GgufFile::from_bytes(raw),
            Err(GgufError::UnsupportedVersion(v)) if v == bad_ver
        ));
    }

    // (c) tensor_count = u64::MAX and metadata_kv_count = u64::MAX
    assert!(matches!(
        GgufFile::from_bytes(header_bytes(GGUF_MAGIC, 3, u64::MAX, 0)),
        Err(GgufError::BoundsOverflow(_))
    ));
    assert!(matches!(
        GgufFile::from_bytes(header_bytes(GGUF_MAGIC, 3, 0, u64::MAX)),
        Err(GgufError::BoundsOverflow(_))
    ));
    assert!(matches!(
        GgufFile::from_bytes(header_bytes(GGUF_MAGIC, 3, u64::MAX, u64::MAX)),
        Err(GgufError::BoundsOverflow(_))
    ));

    // (d) string.len = u64::MAX in KV key, KV string value, and tensor name
    {
        let mut raw = header_bytes(GGUF_MAGIC, 3, 0, 1);
        raw.extend_from_slice(&u64::MAX.to_le_bytes());
        raw.extend_from_slice(&[0u8; 16]);
        assert!(matches!(
            GgufFile::from_bytes(raw),
            Err(GgufError::UnexpectedEof { .. } | GgufError::BoundsOverflow(_))
        ));
    }
    {
        let mut raw = header_bytes(GGUF_MAGIC, 3, 0, 1);
        write_gguf_string(&mut raw, "k");
        raw.extend_from_slice(&(GgufValueType::String as u32).to_le_bytes());
        raw.extend_from_slice(&u64::MAX.to_le_bytes());
        raw.extend_from_slice(&[0u8; 16]);
        assert!(matches!(
            GgufFile::from_bytes(raw),
            Err(GgufError::UnexpectedEof { .. } | GgufError::BoundsOverflow(_))
        ));
    }
    {
        let mut raw = header_bytes(GGUF_MAGIC, 3, 1, 0);
        raw.extend_from_slice(&u64::MAX.to_le_bytes());
        raw.extend_from_slice(&[0u8; 32]);
        assert!(matches!(
            GgufFile::from_bytes(raw),
            Err(GgufError::UnexpectedEof { .. } | GgufError::BoundsOverflow(_))
        ));
    }

    // (e) array.count = u64::MAX and speculative prealloc bomb (256 KiB file claiming 256k bools
    //     where byte 0 is invalid bool 0xFF -> must fail immediately without huge allocation).
    {
        let mut raw = header_bytes(GGUF_MAGIC, 3, 0, 1);
        write_gguf_string(&mut raw, "huge_arr");
        raw.extend_from_slice(&(GgufValueType::Array as u32).to_le_bytes());
        raw.extend_from_slice(&(GgufValueType::Uint8 as u32).to_le_bytes());
        raw.extend_from_slice(&u64::MAX.to_le_bytes());
        assert!(matches!(
            GgufFile::from_bytes(raw),
            Err(GgufError::BoundsOverflow(_))
        ));
    }
    {
        let mut raw = header_bytes(GGUF_MAGIC, 3, 0, 1);
        write_gguf_string(&mut raw, "bool_bomb");
        raw.extend_from_slice(&(GgufValueType::Array as u32).to_le_bytes());
        raw.extend_from_slice(&(GgufValueType::Bool as u32).to_le_bytes());
        raw.extend_from_slice(&200_000_u64.to_le_bytes());
        raw.push(0xFF);
        raw.resize(raw.len() + 200_000, 0);
        assert!(matches!(
            GgufFile::from_bytes(raw),
            Err(GgufError::InvalidBool(0xFF))
        ));
    }

    // (f) Deeply nested recursive arrays (depth 100 and boundary depth MAX_ARRAY_DEPTH + 1)
    for depth in [MAX_ARRAY_DEPTH + 1, 100] {
        let mut raw = header_bytes(GGUF_MAGIC, 3, 0, 1);
        write_gguf_string(&mut raw, "deep");
        raw.extend_from_slice(&(GgufValueType::Array as u32).to_le_bytes());
        for _ in 0..depth {
            raw.extend_from_slice(&(GgufValueType::Array as u32).to_le_bytes());
            raw.extend_from_slice(&1u64.to_le_bytes());
        }
        raw.extend_from_slice(&(GgufValueType::Uint8 as u32).to_le_bytes());
        raw.extend_from_slice(&0u64.to_le_bytes());
        assert!(matches!(
            GgufFile::from_bytes(raw),
            Err(GgufError::RecursionLimitExceeded(limit)) if limit == MAX_ARRAY_DEPTH
        ));
    }

    // Exact boundary depth MAX_ARRAY_DEPTH with empty leaf array must parse cleanly.
    {
        let mut raw = header_bytes(GGUF_MAGIC, 3, 0, 1);
        write_gguf_string(&mut raw, "exact_max_depth");
        raw.extend_from_slice(&(GgufValueType::Array as u32).to_le_bytes());
        for _ in 0..(MAX_ARRAY_DEPTH - 1) {
            raw.extend_from_slice(&(GgufValueType::Array as u32).to_le_bytes());
            raw.extend_from_slice(&1u64.to_le_bytes());
        }
        raw.extend_from_slice(&(GgufValueType::Uint8 as u32).to_le_bytes());
        raw.extend_from_slice(&0u64.to_le_bytes());
        assert!(GgufFile::from_bytes(raw).is_ok());
    }

    // (g) Invalid UTF-8 in KV key, KV string value, array string element, and tensor name
    {
        let mut raw = header_bytes(GGUF_MAGIC, 3, 0, 1);
        raw.extend_from_slice(&3u64.to_le_bytes());
        raw.extend_from_slice(&[0xFF, 0xFE, 0x80]);
        raw.extend_from_slice(&(GgufValueType::Uint8 as u32).to_le_bytes());
        raw.push(1);
        assert!(matches!(
            GgufFile::from_bytes(raw),
            Err(GgufError::InvalidUtf8)
        ));
    }
    {
        let mut raw = header_bytes(GGUF_MAGIC, 3, 0, 1);
        write_gguf_string(&mut raw, "bad_val");
        raw.extend_from_slice(&(GgufValueType::String as u32).to_le_bytes());
        raw.extend_from_slice(&4u64.to_le_bytes());
        raw.extend_from_slice(&[0xF0, 0x28, 0x8C, 0xBC]);
        assert!(matches!(
            GgufFile::from_bytes(raw),
            Err(GgufError::InvalidUtf8)
        ));
    }
    {
        let mut raw = header_bytes(GGUF_MAGIC, 3, 0, 1);
        write_gguf_string(&mut raw, "bad_arr_str");
        raw.extend_from_slice(&(GgufValueType::Array as u32).to_le_bytes());
        raw.extend_from_slice(&(GgufValueType::String as u32).to_le_bytes());
        raw.extend_from_slice(&1u64.to_le_bytes());
        raw.extend_from_slice(&2u64.to_le_bytes());
        raw.extend_from_slice(&[0xC0, 0xAF]);
        assert!(matches!(
            GgufFile::from_bytes(raw),
            Err(GgufError::InvalidUtf8)
        ));
    }
    {
        let mut raw = header_bytes(GGUF_MAGIC, 3, 1, 0);
        raw.extend_from_slice(&2u64.to_le_bytes());
        raw.extend_from_slice(&[0x80, 0xFF]);
        raw.extend_from_slice(&1u32.to_le_bytes());
        raw.extend_from_slice(&4u64.to_le_bytes());
        raw.extend_from_slice(&(GgmlType::F32 as u32).to_le_bytes());
        raw.extend_from_slice(&0u64.to_le_bytes());
        assert!(matches!(
            GgufFile::from_bytes(raw),
            Err(GgufError::InvalidUtf8)
        ));
    }

    // (h) Invalid BOOL values: 2 and 255
    for bad_bool in [2u8, 255u8] {
        let mut raw = header_bytes(GGUF_MAGIC, 3, 0, 1);
        write_gguf_string(&mut raw, "flag");
        raw.extend_from_slice(&(GgufValueType::Bool as u32).to_le_bytes());
        raw.push(bad_bool);
        assert!(matches!(
            GgufFile::from_bytes(raw),
            Err(GgufError::InvalidBool(b)) if b == bad_bool
        ));
    }

    // (i) Unknown value types: 13, 99, u32::MAX (standalone and inside array elem_type)
    for bad_ty in [13u32, 99, u32::MAX] {
        let mut raw = header_bytes(GGUF_MAGIC, 3, 0, 1);
        write_gguf_string(&mut raw, "unknown_kv");
        raw.extend_from_slice(&bad_ty.to_le_bytes());
        raw.extend_from_slice(&0u64.to_le_bytes());
        assert!(matches!(
            GgufFile::from_bytes(raw),
            Err(GgufError::UnknownValueType(v)) if v == bad_ty
        ));

        let mut arr_raw = header_bytes(GGUF_MAGIC, 3, 0, 1);
        write_gguf_string(&mut arr_raw, "unknown_arr");
        arr_raw.extend_from_slice(&(GgufValueType::Array as u32).to_le_bytes());
        arr_raw.extend_from_slice(&bad_ty.to_le_bytes());
        arr_raw.extend_from_slice(&0u64.to_le_bytes());
        assert!(matches!(
            GgufFile::from_bytes(arr_raw),
            Err(GgufError::UnknownValueType(v)) if v == bad_ty
        ));
    }
}

/// 3. Hostile tensor directory entries: invalid rank/dims, dimension mul overflow, unknown GgmlType,
///    invalid alignments, non-divisible blocks, OOB offsets, offset+size overflow, and overlaps.
#[test]
fn hostile_tensors_alignments_overflows_and_overlaps() {
    // (a) n_dims = 0, n_dims = 100, n_dims = u32::MAX
    {
        let mut raw = header_bytes(GGUF_MAGIC, 3, 1, 0);
        write_raw_tensor_entry(&mut raw, "zero_rank", &[], 0, 0);
        raw.resize(raw.len() + 64, 0);
        assert!(matches!(
            GgufFile::from_bytes(raw),
            Err(GgufError::InvalidTensorDimensions { ref name, .. }) if name == "zero_rank"
        ));
    }
    for bad_rank in [9u32, 100, u32::MAX] {
        let mut raw = header_bytes(GGUF_MAGIC, 3, 1, 0);
        write_gguf_string(&mut raw, "huge_rank");
        raw.extend_from_slice(&bad_rank.to_le_bytes());
        raw.resize(raw.len() + 64, 0);
        assert!(matches!(
            GgufFile::from_bytes(raw),
            Err(GgufError::InvalidTensorDimensions { ref name, .. }) if name == "huge_rank"
        ));
    }

    // (b) dims = [0], dims = [32, 0]
    for dims in [&[0u64][..], &[32u64, 0][..]] {
        let mut raw = header_bytes(GGUF_MAGIC, 3, 1, 0);
        write_raw_tensor_entry(&mut raw, "zero_dim", dims, 0, 0);
        raw.resize(raw.len() + 64, 0);
        assert!(matches!(
            GgufFile::from_bytes(raw),
            Err(GgufError::InvalidTensorDimensions { ref name, .. }) if name == "zero_dim"
        ));
    }

    // (c) dims = [u64::MAX, 2] (mul overflow)
    {
        let mut raw = header_bytes(GGUF_MAGIC, 3, 1, 0);
        write_raw_tensor_entry(&mut raw, "mul_overflow", &[u64::MAX, 2], 0, 0);
        raw.resize(raw.len() + 64, 0);
        assert!(matches!(
            GgufFile::from_bytes(raw),
            Err(GgufError::BoundsOverflow(_))
        ));
    }

    // (d) Unknown GgmlType ids: 4, 5, 31, 99, u32::MAX
    for bad_ggml in [4u32, 5, 31, 99, u32::MAX] {
        let mut raw = header_bytes(GGUF_MAGIC, 3, 1, 0);
        write_raw_tensor_entry(&mut raw, "bad_type", &[32], bad_ggml, 0);
        raw.resize(raw.len() + 128, 0);
        assert!(matches!(
            GgufFile::from_bytes(raw),
            Err(GgufError::UnknownGgmlType(t)) if t == bad_ggml
        ));
    }

    // (e) general.alignment = 0, 3 (non-power-of-two), negative, wrong type, and 1 << 63
    for bad_align in [0u32, 3, 6, 48, u32::MAX] {
        let mut raw = header_bytes(GGUF_MAGIC, 3, 0, 1);
        write_gguf_string(&mut raw, "general.alignment");
        raw.extend_from_slice(&(GgufValueType::Uint32 as u32).to_le_bytes());
        raw.extend_from_slice(&bad_align.to_le_bytes());
        assert!(matches!(
            GgufFile::from_bytes(raw),
            Err(GgufError::InvalidAlignment(_))
        ));
    }
    {
        let mut raw = header_bytes(GGUF_MAGIC, 3, 1, 1);
        write_gguf_string(&mut raw, "general.alignment");
        raw.extend_from_slice(&(GgufValueType::Uint64 as u32).to_le_bytes());
        raw.extend_from_slice(&(1u64 << 63).to_le_bytes());
        write_raw_tensor_entry(&mut raw, "t", &[4], GgmlType::F32 as u32, 0);
        let parsed = GgufFile::from_bytes(raw).expect("power-of-two alignment 2^63 parses header");
        assert!(matches!(
            parsed.tensor_data_by_name("t"),
            Err(GgufError::TensorOutOfBounds { .. })
        ));
        let rep = verify_gguf_file(&parsed);
        assert!(!rep.ok);
        assert!(rep
            .issues
            .iter()
            .any(|i| matches!(i, VerifyIssue::OutOfBounds { .. })));
    }

    // (f) Non-divisible block counts (1D and 2D row-width violations)
    for (name, dims, ty) in [
        ("bad_q4_1d", &[30u64][..], GgmlType::Q4_0),
        ("bad_q8_1d", &[31u64][..], GgmlType::Q8_0),
        ("bad_q4k_1d", &[128u64][..], GgmlType::Q4_K),
        ("bad_q4_2d_row", &[16u64, 2][..], GgmlType::Q4_0),
        ("bad_q4k_2d_row", &[128u64, 2][..], GgmlType::Q4_K),
    ] {
        let mut raw = header_bytes(GGUF_MAGIC, 3, 1, 0);
        write_raw_tensor_entry(&mut raw, name, dims, ty as u32, 0);
        let start = align_up(raw.len(), DEFAULT_ALIGNMENT).unwrap();
        raw.resize(start + 512, 0);
        let gguf = GgufFile::from_bytes(raw).expect("directory parses");
        assert!(matches!(
            gguf.tensor_data_by_name(name),
            Err(GgufError::TensorBlockAlignment { .. })
        ));
        let rep = verify_gguf_file(&gguf);
        assert!(!rep.ok);
        assert!(rep
            .issues
            .iter()
            .any(|i| matches!(i, VerifyIssue::BlockAlignment { name: n, .. } if n == name)));
    }

    // (g) Offset past EOF and offset + size overflow (and byte_size overflow via dims=[u64::MAX])
    {
        let mut raw = header_bytes(GGUF_MAGIC, 3, 3, 0);
        write_raw_tensor_entry(&mut raw, "past_eof", &[8], GgmlType::F32 as u32, 4096);
        write_raw_tensor_entry(
            &mut raw,
            "off_overflow",
            &[8],
            GgmlType::F32 as u32,
            u64::MAX - 31,
        );
        write_raw_tensor_entry(
            &mut raw,
            "size_overflow",
            &[u64::MAX],
            GgmlType::F32 as u32,
            0,
        );
        let start = align_up(raw.len(), DEFAULT_ALIGNMENT).unwrap();
        raw.resize(start + 64, 0);
        let gguf = GgufFile::from_bytes(raw).expect("directory parses");

        assert!(matches!(
            gguf.tensor_data_by_name("past_eof"),
            Err(GgufError::TensorOutOfBounds { .. })
        ));
        assert!(matches!(
            gguf.tensor_data_by_name("off_overflow"),
            Err(GgufError::BoundsOverflow(_))
        ));
        assert!(matches!(
            gguf.tensor_data_by_name("size_overflow"),
            Err(GgufError::BoundsOverflow(_))
        ));

        let rep = verify_gguf_file(&gguf);
        assert!(!rep.ok);
        assert!(rep
            .issues
            .iter()
            .any(|i| matches!(i, VerifyIssue::OutOfBounds { name, .. } if name == "past_eof")));
        assert!(rep
            .issues
            .iter()
            .any(|i| matches!(i, VerifyIssue::Overflow { name, .. } if name == "off_overflow")));
        assert!(rep
            .issues
            .iter()
            .any(|i| matches!(i, VerifyIssue::Overflow { name, .. } if name == "size_overflow")));
    }

    // (h) Overlapping tensor ranges: partial, nested, and identical offsets
    let check_overlap = |label: &str, tensors: &[(&str, u64, u64)]| {
        let mut raw = header_bytes(GGUF_MAGIC, 3, tensors.len() as u64, 0);
        for &(name, ne0, offset) in tensors {
            write_raw_tensor_entry(&mut raw, name, &[ne0], GgmlType::F32 as u32, offset);
        }
        let start = align_up(raw.len(), DEFAULT_ALIGNMENT).unwrap();
        raw.resize(start + 512, 0);
        let gguf = GgufFile::from_bytes(raw).expect("overlap gguf parses");
        let rep = verify_gguf_file(&gguf);
        assert!(
            !rep.ok
                && rep
                    .issues
                    .iter()
                    .any(|i| matches!(i, VerifyIssue::Overlap { .. })),
            "{label}: expected VerifyIssue::Overlap, got {:?}",
            rep.issues
        );
    };
    // Partial overlap: [0, 64) and [32, 96)
    check_overlap("partial", &[("a", 16, 0), ("b", 16, 32)]);
    // Nested overlap: [0, 128) and [32, 64)
    check_overlap("nested", &[("outer", 32, 0), ("inner", 8, 32)]);
    // Identical offsets & sizes: [0, 64) and [0, 64)
    check_overlap("identical_same_size", &[("x", 16, 0), ("y", 16, 0)]);
    // Identical offsets & different sizes: [0, 32) and [0, 96)
    check_overlap("identical_diff_size", &[("short", 8, 0), ("long", 24, 0)]);
}

/// 4. Deterministic byte-flip mutation loop (250 seeded mutations of valid synthetic Llama & Qwen2
///    GGUFs) fed into `GgufFile::open`, `verify`, `fit`, `LlamaModel::from_gguf`, `Tokenizer`, and TUI.
///    Must NEVER panic, OOM, or hang — only return `Ok` or `Err`.
#[test]
fn deterministic_seeded_mutation_fuzz_loop_never_panics_or_hangs() {
    let dir = tempdir().expect("tempdir");
    let llama_base = build_tiny_llama_gguf(GgmlType::Q4_0, false);
    let qwen_base = build_tiny_qwen2_gguf(GgmlType::Q8_0, true, true);
    let q4k_base = build_tiny_llama_gguf(GgmlType::Q4_K, true);
    let bases = [&llama_base, &qwen_base, &q4k_base];

    let base_header_ends: Vec<usize> = bases
        .iter()
        .map(|b| {
            GgufFile::from_bytes((*b).clone())
                .expect("base valid")
                .header_end_offset()
        })
        .collect();

    let mut rng = SplitMix64::new(0x5EED_F00D_CAFE_BABE);
    let mut open_ok = 0usize;
    let mut open_err = 0usize;
    let mut verify_failed = 0usize;
    let mut model_ok = 0usize;
    let mut model_err = 0usize;

    let interesting_u64: [u64; 8] = [
        0,
        1,
        2,
        3,
        0x7FFF_FFFF,
        0x8000_0000,
        u32::MAX as u64,
        u64::MAX,
    ];

    let mut_path = dir.path().join("mutated.gguf");
    const TOTAL_MUTATIONS: usize = 400;

    for iter in 0..TOTAL_MUTATIONS {
        let base_idx = iter % bases.len();
        let mut data = bases[base_idx].clone();
        let hdr_end = base_header_ends[base_idx];

        // Focus 75% of mutations on header/KV/tensor_info where parser/config/bounds bugs hide,
        // and 25% across the full file including quantized tensor payloads.
        let region_len = if iter % 4 == 3 {
            data.len()
        } else {
            hdr_end.min(data.len())
        };

        match iter % 6 {
            0 => {
                // Single bit flip
                let pos = rng.next_usize(region_len);
                let bit = 1u8 << (rng.next_u64() & 7);
                data[pos] ^= bit;
            }
            1 => {
                // Multi-byte random overwrite (1..=8 bytes)
                let count = 1 + rng.next_usize(8);
                for _ in 0..count {
                    let pos = rng.next_usize(region_len);
                    data[pos] = rng.next_u64() as u8;
                }
            }
            2 => {
                // Inject interesting boundary u64/u32 integer at random offset
                let val = interesting_u64[rng.next_usize(interesting_u64.len())];
                let bytes = val.to_le_bytes();
                let pos = rng.next_usize(region_len.saturating_sub(8).max(1));
                let copy_len = bytes.len().min(data.len().saturating_sub(pos));
                data[pos..pos + copy_len].copy_from_slice(&bytes[..copy_len]);
            }
            3 => {
                // Zero-out or 0xFF-fill a contiguous span (4..=24 bytes)
                let fill = if rng.next_u64() & 1 == 0 { 0x00 } else { 0xFF };
                let span = 4 + rng.next_usize(21);
                let pos = rng.next_usize(region_len);
                let end = (pos + span).min(data.len());
                data[pos..end].fill(fill);
            }
            4 => {
                // Random truncation
                let new_len = rng.next_usize(data.len());
                data.truncate(new_len);
            }
            _ => {
                // Targeted mutation in first 24-byte header OR tensor directory + trailing garbage
                let pos = rng.next_usize(24.min(data.len()));
                data[pos] = rng.next_u64() as u8;
                let extra = rng.next_usize(17);
                for _ in 0..extra {
                    data.push(rng.next_u64() as u8);
                }
            }
        }

        fs::write(&mut_path, &data).expect("write mutated file");

        match GgufFile::open(&mut_path) {
            Err(_) => {
                open_err += 1;
            }
            Ok(gguf) => {
                open_ok += 1;

                // 1. Verify (with SHA-256 on every 10th valid open to cover streaming I/O too)
                let report = if iter % 10 == 0 {
                    verify_gguf(&mut_path, true).expect("verify_gguf on opened file")
                } else {
                    verify_gguf_file(&gguf)
                };
                if !report.ok {
                    verify_failed += 1;
                }

                // 2. Fit calculator
                let fit_opts = FitOptions {
                    ram_gb: Some(16.0),
                    headroom_pct: Some(75.0),
                    bandwidth_gbs: Some(100.0),
                    batch_size: 1,
                };
                let _ = fit::calculate_fit(&gguf, &fit_opts);

                // 3. LlamaModel::from_gguf (+ bounded 1-step forward if model loaded and small)
                match LlamaModel::from_gguf(&gguf) {
                    Ok(model) => {
                        model_ok += 1;
                        let cfg = model.config();
                        if cfg.n_layers <= 16 && cfg.n_embd <= 4096 && cfg.vocab_size <= 4096 {
                            if let (Ok(mut kv), Ok(mut scratch)) =
                                (model.new_kv_cache(4), model.new_scratch(4))
                            {
                                let _ = model.forward(0, 0, &mut kv, &mut scratch);
                            }
                        }
                    }
                    Err(_) => {
                        model_err += 1;
                    }
                }

                // 4. Embedded Tokenizer
                if let Ok(tok) = Tokenizer::from_gguf(&gguf) {
                    let _ = tok.encode("hello world!", true);
                    let _ = tok.decode(&[0]);
                }

                // 5. TUI state & headless rendering across all 3 tabs
                if iter % 5 == 0 {
                    let mut app = App::from_gguf(&gguf, Some("fuzz.gguf".into()), &fit_opts);
                    let mut terminal = Terminal::new(TestBackend::new(80, 24)).unwrap();
                    for tab in tui::Tab::ALL {
                        app.active_tab = tab;
                        terminal.draw(|f| tui::draw(f, &app)).unwrap();
                    }
                }
            }
        }
    }

    assert_eq!(open_ok + open_err, TOTAL_MUTATIONS);
    assert!(
        open_err > 20,
        "mutation loop must exercise parser rejections (open_err={open_err})"
    );
    assert!(
        open_ok > 20,
        "mutation loop must exercise post-parse verify/fit/model paths (open_ok={open_ok})"
    );
    assert!(
        verify_failed > 0 || model_err > 0,
        "mutations must trigger structural/model failures (verify_failed={verify_failed}, model_err={model_err}, model_ok={model_ok})"
    );
}

/// 5. Hostile CLI & inference arguments: zero/negative/NaN/overflow flags, oversized prompt,
///    empty prompt (with and without BOS/EOS), and fallible OOM guards.
#[test]
fn hostile_cli_and_inference_arguments_handled_cleanly() {
    let dir = tempdir().expect("tempdir");
    let model_path = dir.path().join("runnable_llama.gguf");
    let raw = build_runnable_ascii_llama_gguf(true, true);
    fs::write(&model_path, &raw).expect("write model");
    let gguf = GgufFile::from_bytes(raw).expect("parse model");
    let interrupted = AtomicBool::new(false);

    // (a) Invalid `run` CLI arguments -> clean non-zero exit with expected domain error substring
    let invalid_run_cases: &[(&str, &[&str], &str)] = &[
        (
            "--ctx-size 0",
            &["--prompt", "hello", "--ctx-size", "0"],
            "ctx_size",
        ),
        (
            "--top-p 0.0",
            &["--prompt", "hello", "--top-p", "0.0"],
            "top_p",
        ),
        (
            "--top-p 2.0",
            &["--prompt", "hello", "--top-p", "2.0"],
            "top_p",
        ),
        (
            "--top-p -0.5",
            &["--prompt", "hello", "--top-p", "-0.5"],
            "top_p",
        ),
        (
            "--top-p nan",
            &["--prompt", "hello", "--top-p", "nan"],
            "top_p",
        ),
        (
            "--temp nan",
            &["--prompt", "hello", "--temp", "nan"],
            "temp",
        ),
        (
            "--temp inf",
            &["--prompt", "hello", "--temp", "inf"],
            "temp",
        ),
        (
            "--temp -inf",
            &["--prompt", "hello", "--temp", "-inf"],
            "temp",
        ),
        (
            "--repeat-penalty 0.0",
            &["--prompt", "hello", "--repeat-penalty", "0.0"],
            "repeat_penalty",
        ),
        (
            "--repeat-penalty -1.0",
            &["--prompt", "hello", "--repeat-penalty", "-1.0"],
            "repeat_penalty",
        ),
        (
            "--threads 0",
            &["--prompt", "hello", "--threads", "0"],
            "threads",
        ),
        (
            "--threads 999999",
            &["--prompt", "hello", "--threads", "999999"],
            "threads",
        ),
        (
            "prompt longer than ctx_size",
            &[
                "--prompt",
                "hello world rust is fast safe",
                "--ctx-size",
                "2",
                "--max-tokens",
                "1",
            ],
            "exceeds effective context size",
        ),
    ];

    for &(label, extra_args, expected_substr) in invalid_run_cases {
        let out = ggufkit_bin()
            .arg("run")
            .arg(&model_path)
            .args(extra_args)
            .output()
            .expect("spawn ggufkit run");
        assert!(
            !out.status.success(),
            "run case '{label}' must fail cleanly, got stdout={} stderr={}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            !stderr.contains("panicked at"),
            "run case '{label}' panicked: {stderr}"
        );
        assert!(
            stderr.contains(expected_substr),
            "run case '{label}' stderr must mention '{expected_substr}', got: {stderr}"
        );
    }

    // (b) Boundary-valid `run` CLI arguments: --max-tokens 0, --temp -5.0, --top-k 0, empty prompt
    // --max-tokens 0
    {
        let out = ggufkit_bin()
            .args(["run"])
            .arg(&model_path)
            .args(["--prompt", "hello", "--max-tokens", "0", "--ctx-size", "16"])
            .output()
            .expect("run --max-tokens 0");
        assert!(
            out.status.success(),
            "--max-tokens 0 should succeed cleanly: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(out.stdout.is_empty());
    }
    // --temp -5.0 must parse cleanly (via allow_hyphen_values) and match greedy --temp 0.0
    {
        let greedy = ggufkit_bin()
            .args(["run"])
            .arg(&model_path)
            .args([
                "--prompt",
                "hello",
                "--max-tokens",
                "4",
                "--ctx-size",
                "16",
                "--temp",
                "0.0",
            ])
            .output()
            .expect("run --temp 0.0");
        assert!(greedy.status.success());

        let neg_temp = ggufkit_bin()
            .args(["run"])
            .arg(&model_path)
            .args([
                "--prompt",
                "hello",
                "--max-tokens",
                "4",
                "--ctx-size",
                "16",
                "--temp",
                "-5.0",
            ])
            .output()
            .expect("run --temp -5.0");
        assert!(
            neg_temp.status.success(),
            "--temp -5.0 should deterministically run greedy decoding: {}",
            String::from_utf8_lossy(&neg_temp.stderr)
        );
        assert_eq!(neg_temp.stdout, greedy.stdout);
    }
    // --top-k 0 (disables top-K filtering; must not underflow k - 1)
    {
        let out = ggufkit_bin()
            .args(["run"])
            .arg(&model_path)
            .args([
                "--prompt",
                "hello",
                "--max-tokens",
                "4",
                "--ctx-size",
                "16",
                "--temp",
                "0.8",
                "--top-k",
                "0",
                "--top-p",
                "0.9",
            ])
            .output()
            .expect("run --top-k 0");
        assert!(
            out.status.success(),
            "--top-k 0 should succeed cleanly: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
    // Empty prompt with BOS present -> falls back to BOS cleanly
    {
        let mut stdout = Vec::new();
        let mut stderr = Vec::new();
        let stats = execute_run(
            &gguf,
            &RunOptions {
                prompt: String::new(),
                max_tokens: 3,
                ctx_size: 16,
                temp: 0.0,
                ..Default::default()
            },
            &interrupted,
            &mut stdout,
            &mut stderr,
        )
        .expect("empty prompt with BOS should run cleanly");
        assert_eq!(stats.prefill_tokens, 1);
        assert!(matches!(
            stats.stop_reason,
            StopReason::MaxTokens | StopReason::Eos
        ));
    }
    // Empty prompt on model with NO BOS and NO EOS -> clean InvalidArgument error
    {
        let no_special = build_runnable_ascii_llama_gguf(false, false);
        let gguf_no_special = GgufFile::from_bytes(no_special).unwrap();
        let mut stdout = Vec::new();
        let mut stderr = Vec::new();
        let err = execute_run(
            &gguf_no_special,
            &RunOptions {
                prompt: String::new(),
                max_tokens: 3,
                ctx_size: 16,
                ..Default::default()
            },
            &interrupted,
            &mut stdout,
            &mut stderr,
        );
        assert!(matches!(err, Err(GgufError::InvalidArgument(_))));
    }

    // (c) Invalid `fit` CLI arguments: --ram-gb 0, -1, nan, inf; --headroom-pct 0, 150, -5;
    //     --bandwidth-gbs 0, -10
    let invalid_fit_cases: &[(&str, &[&str])] = &[
        ("--ram-gb 0", &["--ram-gb", "0"]),
        ("--ram-gb -1", &["--ram-gb", "-1"]),
        ("--ram-gb nan", &["--ram-gb", "nan"]),
        ("--ram-gb inf", &["--ram-gb", "inf"]),
        ("--ram-gb 1e30", &["--ram-gb", "1e30"]),
        ("--headroom-pct 0", &["--headroom-pct", "0"]),
        ("--headroom-pct 150", &["--headroom-pct", "150"]),
        ("--headroom-pct -5", &["--headroom-pct", "-5"]),
        ("--headroom-pct nan", &["--headroom-pct", "nan"]),
        ("--bandwidth-gbs 0", &["--bandwidth-gbs", "0"]),
        ("--bandwidth-gbs -10", &["--bandwidth-gbs", "-10"]),
        ("--bandwidth-gbs inf", &["--bandwidth-gbs", "inf"]),
    ];
    for &(label, extra_args) in invalid_fit_cases {
        let out = ggufkit_bin()
            .arg("fit")
            .arg(&model_path)
            .args(extra_args)
            .output()
            .expect("spawn ggufkit fit");
        assert!(
            !out.status.success(),
            "fit case '{label}' must exit non-zero"
        );
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            !stderr.contains("panicked at"),
            "fit case '{label}' panicked: {stderr}"
        );
        // Verify our domain InvalidArgument error (not a clap unknown-flag error) handled -1/-5/-10
        assert!(
            stderr.contains("error: invalid argument"),
            "fit case '{label}' should emit clean InvalidArgument, got: {stderr}"
        );
    }

    // (d) Hostile `bench` arguments and library-level fallible OOM/thread-cap guards
    assert!(matches!(
        execute_bench(
            &gguf,
            &BenchOptions {
                tokens: 0,
                threads: vec![1],
            },
            &mut Vec::new()
        ),
        Err(GgufError::InvalidArgument(_))
    ));
    assert!(matches!(
        execute_bench(
            &gguf,
            &BenchOptions {
                tokens: 4,
                threads: vec![0],
            },
            &mut Vec::new()
        ),
        Err(GgufError::InvalidArgument(_))
    ));
    assert!(matches!(
        execute_bench(
            &gguf,
            &BenchOptions {
                tokens: 4,
                threads: vec![MAX_THREADS + 1],
            },
            &mut Vec::new()
        ),
        Err(GgufError::InvalidArgument(_))
    ));
    assert!(matches!(
        ops::build_thread_pool(0),
        Err(GgufError::InvalidArgument(_))
    ));
    assert!(matches!(
        ops::build_thread_pool(usize::MAX),
        Err(GgufError::InvalidArgument(_))
    ));

    // Fallible allocation guards must return BoundsOverflow instead of OOM-aborting
    assert!(matches!(
        KvCache::new(1, 1usize << 48, 128),
        Err(GgufError::BoundsOverflow(_))
    ));
    let model = LlamaModel::from_gguf(&gguf).expect("load model");
    assert!(matches!(
        ScratchBuffers::new(model.config(), 1usize << 48),
        Err(GgufError::BoundsOverflow(_))
    ));
    assert!(matches!(
        Sampler::with_capacity(SamplerConfig::default(), usize::MAX / 2),
        Err(GgufError::BoundsOverflow(_))
    ));
}

/// 6. Missing required model tensors, wrong tensor shapes, unsupported dtypes, and NaN weights.
#[test]
fn hostile_model_missing_tensors_wrong_shapes_dtypes_and_nan_weights() {
    let dir = tempdir().expect("tempdir");

    // (a) Missing each required tensor one at a time
    let required_tensors = [
        "token_embd.weight",
        "output_norm.weight",
        "blk.0.attn_norm.weight",
        "blk.0.attn_q.weight",
        "blk.0.attn_k.weight",
        "blk.0.attn_v.weight",
        "blk.0.attn_output.weight",
        "blk.0.ffn_norm.weight",
        "blk.0.ffn_gate.weight",
        "blk.0.ffn_up.weight",
        "blk.0.ffn_down.weight",
    ];
    for missing in required_tensors {
        let raw = build_1layer_model_with_override(Some(missing), None, None, false);
        let gguf = GgufFile::from_bytes(raw).expect("gguf directory parses");
        let err = LlamaModel::from_gguf(&gguf);
        assert!(
            matches!(err, Err(GgufError::MissingTensor(ref n)) if n == missing),
            "dropping '{missing}' must fail with MissingTensor, got {err:?}"
        );
    }

    // (b) Wrong tensor shapes (1D/3D/wrong dims on matrices, vectors, and optional bias)
    let bad_shapes: &[(&str, &[u64])] = &[
        ("token_embd.weight", &[32]),       // 1D instead of [32, 8]
        ("token_embd.weight", &[32, 4, 2]), // 3D instead of [32, 8]
        ("token_embd.weight", &[16, 8]),    // wrong ne0
        ("output_norm.weight", &[32, 1]),   // 2D instead of [32]
        ("output_norm.weight", &[16]),      // wrong length
        ("output.weight", &[32, 4]),        // wrong vocab_size
        ("blk.0.attn_q.weight", &[32, 16]), // wrong q_dim
        ("blk.0.attn_k.weight", &[32, 32]), // wrong kv_dim
        ("blk.0.attn_v.weight", &[16, 16]), // wrong ne0
        ("blk.0.attn_output.weight", &[16, 32]),
        ("blk.0.ffn_gate.weight", &[32, 32]),
        ("blk.0.ffn_down.weight", &[32, 32]),
        ("blk.0.attn_q.bias", &[16]), // optional QKV bias with wrong length
    ];
    for &(name, dims) in bad_shapes {
        let raw =
            build_1layer_model_with_override(None, Some((name, dims, GgmlType::F32)), None, false);
        let gguf = GgufFile::from_bytes(raw).expect("gguf parses");
        let err = LlamaModel::from_gguf(&gguf);
        assert!(
            matches!(
                err,
                Err(GgufError::ShapeMismatch { .. } | GgufError::InvalidTensorDimensions { .. })
            ),
            "bad shape {dims:?} on '{name}' must fail with ShapeMismatch/InvalidTensorDimensions, got {err:?}"
        );
    }

    // (c) Unsupported tensor dtypes (Q6_K, Q4_1, BF16, I8) on weight matrix and norm vector
    let bad_dtypes: &[(&str, &[u64], GgmlType)] = &[
        ("blk.0.attn_q.weight", &[32, 32], GgmlType::Q4_1),
        ("blk.0.ffn_up.weight", &[32, 64], GgmlType::BF16),
        ("output_norm.weight", &[32], GgmlType::BF16),
        ("token_embd.weight", &[32, 8], GgmlType::I8),
        ("output.weight", &[32, 8], GgmlType::F64),
    ];
    for &(name, dims, bad_ty) in bad_dtypes {
        let raw = build_1layer_model_with_override(None, Some((name, dims, bad_ty)), None, false);
        let gguf = GgufFile::from_bytes(raw).expect("gguf parses");
        let err = LlamaModel::from_gguf(&gguf);
        assert!(
            matches!(err, Err(GgufError::UnsupportedQuantType(_))),
            "unsupported dtype {bad_ty} on '{name}' must fail with UnsupportedQuantType, got {err:?}"
        );

        // Also confirm CLI `run` exits non-zero cleanly without panicking.
        let p = dir.path().join(format!("bad_dtype_{bad_ty}.gguf"));
        fs::write(&p, gguf.raw_bytes()).unwrap();
        let out = ggufkit_bin()
            .args(["run"])
            .arg(&p)
            .args(["--prompt", "a", "--max-tokens", "2", "--ctx-size", "8"])
            .output()
            .expect("spawn ggufkit run");
        assert!(!out.status.success());
        assert!(!String::from_utf8_lossy(&out.stderr).contains("panicked at"));
    }

    // (d) NaN-poisoned weights must never panic during forward pass or sampling;
    //     `execute_run` must surface clean `GgufError::Inference("cannot sample: all logits are NaN")`.
    {
        let raw = build_1layer_model_with_override(None, None, None, true);
        let gguf = GgufFile::from_bytes(raw).expect("nan-weight gguf parses");
        let model = LlamaModel::from_gguf(&gguf).expect("model loads");
        let mut kv = model.new_kv_cache(8).unwrap();
        let mut scratch = model.new_scratch(8).unwrap();
        let logits = model
            .forward(0, 0, &mut kv, &mut scratch)
            .expect("forward with NaN weights must not panic");
        assert!(logits.iter().all(|v| v.is_nan()));

        let mut stdout = Vec::new();
        let mut stderr = Vec::new();
        let err = execute_run(
            &gguf,
            &RunOptions {
                prompt: "a".to_string(),
                max_tokens: 2,
                ctx_size: 8,
                temp: 0.0,
                ..Default::default()
            },
            &AtomicBool::new(false),
            &mut stdout,
            &mut stderr,
        );
        assert!(matches!(err, Err(GgufError::Inference(_))));
    }
}

/// Builds a compact 1-layer synthetic Llama model (`n_embd=32, ffn_dim=64, vocab=8, heads=4/2`)
/// with optional tensor omission, shape/dtype override, or NaN payload injection.
fn build_1layer_model_with_override(
    omit_tensor: Option<&str>,
    override_tensor: Option<(&str, &[u64], GgmlType)>,
    extra_kv: Option<(&str, GgufValue)>,
    nan_weights: bool,
) -> Vec<u8> {
    let n_embd = 32u64;
    let kv_dim = 16u64;
    let ffn_dim = 64u64;
    let vocab_size = 8u64;

    let tokens: Vec<GgufValue> = ["<s>", "</s>", "▁a", "a", "b", "c", "d", "e"]
        .into_iter()
        .map(|s| GgufValue::String(s.to_string()))
        .collect();
    let token_types: Vec<GgufValue> = (0..vocab_size)
        .map(|i| GgufValue::Int32(if i < 2 { 3 } else { 1 }))
        .collect();
    let scores: Vec<GgufValue> = (0..vocab_size)
        .map(|i| GgufValue::Float32(-(i as f32) * 0.1))
        .collect();

    let mut builder = SyntheticGgufBuilder::new()
        .add_kv("general.architecture", GgufValue::String("llama".into()))
        .add_kv("llama.block_count", GgufValue::Uint32(1))
        .add_kv("llama.embedding_length", GgufValue::Uint32(n_embd as u32))
        .add_kv(
            "llama.feed_forward_length",
            GgufValue::Uint32(ffn_dim as u32),
        )
        .add_kv("llama.attention.head_count", GgufValue::Uint32(4))
        .add_kv("llama.attention.head_count_kv", GgufValue::Uint32(2))
        .add_kv(
            "llama.attention.layer_norm_rms_epsilon",
            GgufValue::Float32(1e-5),
        )
        .add_kv("llama.context_length", GgufValue::Uint32(32))
        .add_kv("tokenizer.ggml.model", GgufValue::String("llama".into()))
        .add_kv("tokenizer.ggml.tokens", GgufValue::Array(tokens))
        .add_kv("tokenizer.ggml.token_type", GgufValue::Array(token_types))
        .add_kv("tokenizer.ggml.scores", GgufValue::Array(scores))
        .add_kv("tokenizer.ggml.bos_token_id", GgufValue::Uint32(0))
        .add_kv("tokenizer.ggml.eos_token_id", GgufValue::Uint32(1))
        .add_kv("tokenizer.ggml.add_bos_token", GgufValue::Bool(true));

    if let Some((k, v)) = extra_kv {
        builder = builder.add_kv(k, v);
    }

    let mut specs: Vec<(&str, Vec<u64>, GgmlType)> = vec![
        ("token_embd.weight", vec![n_embd, vocab_size], GgmlType::F32),
        ("output_norm.weight", vec![n_embd], GgmlType::F32),
        ("output.weight", vec![n_embd, vocab_size], GgmlType::F32),
        ("blk.0.attn_norm.weight", vec![n_embd], GgmlType::F32),
        ("blk.0.attn_q.weight", vec![n_embd, n_embd], GgmlType::F32),
        ("blk.0.attn_k.weight", vec![n_embd, kv_dim], GgmlType::F32),
        ("blk.0.attn_v.weight", vec![n_embd, kv_dim], GgmlType::F32),
        (
            "blk.0.attn_output.weight",
            vec![n_embd, n_embd],
            GgmlType::F32,
        ),
        ("blk.0.ffn_norm.weight", vec![n_embd], GgmlType::F32),
        (
            "blk.0.ffn_gate.weight",
            vec![n_embd, ffn_dim],
            GgmlType::F32,
        ),
        ("blk.0.ffn_up.weight", vec![n_embd, ffn_dim], GgmlType::F32),
        (
            "blk.0.ffn_down.weight",
            vec![ffn_dim, n_embd],
            GgmlType::F32,
        ),
    ];

    if let Some((ov_name, ov_dims, ov_ty)) = override_tensor {
        if let Some(slot) = specs.iter_mut().find(|(n, _, _)| *n == ov_name) {
            slot.1 = ov_dims.to_vec();
            slot.2 = ov_ty;
        } else {
            specs.push((ov_name, ov_dims.to_vec(), ov_ty));
        }
    }

    for (name, dims, ty) in specs {
        if omit_tensor == Some(name) {
            continue;
        }
        let elems: u64 = dims.iter().product();
        let (be, bb) = ty.block_info();
        let byte_len = ((elems / be as u64) * bb as u64) as usize;
        let data = if ty == GgmlType::F32 {
            let fill = if nan_weights && name == "output.weight" {
                f32::NAN
            } else if name.ends_with("norm.weight") {
                1.0_f32
            } else {
                0.05_f32
            };
            encode_f32(&vec![fill; elems as usize])
        } else {
            vec![0u8; byte_len]
        };
        builder = builder.add_tensor_raw(name, dims, ty, data);
    }

    builder.build_bytes()
}

/// 7. Hostile tokenizer metadata & streaming invalid UTF-8 byte sequences never panic.
#[test]
fn hostile_tokenizer_metadata_and_streaming_utf8_boundaries() {
    // Empty vocab rejected
    let empty_vocab = SyntheticGgufBuilder::new()
        .add_kv("tokenizer.ggml.model", GgufValue::String("llama".into()))
        .add_kv("tokenizer.ggml.tokens", GgufValue::Array(vec![]))
        .build_bytes();
    assert!(matches!(
        Tokenizer::from_gguf(&GgufFile::from_bytes(empty_vocab).unwrap()),
        Err(GgufError::Tokenizer(_))
    ));

    // NaN score rejected
    let nan_score = SyntheticGgufBuilder::new()
        .add_kv("tokenizer.ggml.model", GgufValue::String("llama".into()))
        .add_kv(
            "tokenizer.ggml.tokens",
            GgufValue::Array(vec![GgufValue::String("a".into())]),
        )
        .add_kv(
            "tokenizer.ggml.scores",
            GgufValue::Array(vec![GgufValue::Float32(f32::NAN)]),
        )
        .build_bytes();
    assert!(matches!(
        Tokenizer::from_gguf(&GgufFile::from_bytes(nan_score).unwrap()),
        Err(GgufError::Tokenizer(_))
    ));

    // Out-of-bounds and negative BOS/EOS IDs rejected
    for bad_bos in [
        GgufValue::Uint32(99),
        GgufValue::Int32(-1),
        GgufValue::Uint64(u64::MAX),
    ] {
        let raw = SyntheticGgufBuilder::new()
            .add_kv("tokenizer.ggml.model", GgufValue::String("llama".into()))
            .add_kv(
                "tokenizer.ggml.tokens",
                GgufValue::Array(vec![GgufValue::String("a".into())]),
            )
            .add_kv("tokenizer.ggml.bos_token_id", bad_bos)
            .build_bytes();
        assert!(matches!(
            Tokenizer::from_gguf(&GgufFile::from_bytes(raw).unwrap()),
            Err(GgufError::Tokenizer(_))
        ));
    }

    // Invalid token_type values (-1, 7, 999) rejected
    for bad_tt in [-1i32, 7, 999] {
        let raw = SyntheticGgufBuilder::new()
            .add_kv("tokenizer.ggml.model", GgufValue::String("llama".into()))
            .add_kv(
                "tokenizer.ggml.tokens",
                GgufValue::Array(vec![GgufValue::String("a".into())]),
            )
            .add_kv(
                "tokenizer.ggml.token_type",
                GgufValue::Array(vec![GgufValue::Int32(bad_tt)]),
            )
            .build_bytes();
        assert!(matches!(
            Tokenizer::from_gguf(&GgufFile::from_bytes(raw).unwrap()),
            Err(GgufError::Tokenizer(_))
        ));
    }

    // Malformed GPT-2 merge strings rejected cleanly
    for bad_merge in ["", "onlyone", "a ", " b", "a b c"] {
        let raw = SyntheticGgufBuilder::new()
            .add_kv("tokenizer.ggml.model", GgufValue::String("gpt2".into()))
            .add_kv(
                "tokenizer.ggml.tokens",
                GgufValue::Array(vec![
                    GgufValue::String("a".into()),
                    GgufValue::String("b".into()),
                    GgufValue::String("ab".into()),
                ]),
            )
            .add_kv(
                "tokenizer.ggml.merges",
                GgufValue::Array(vec![GgufValue::String(bad_merge.into())]),
            )
            .build_bytes();
        assert!(matches!(
            Tokenizer::from_gguf(&GgufFile::from_bytes(raw).unwrap()),
            Err(GgufError::Tokenizer(_))
        ));
    }

    // StreamingDecoder with lone continuation bytes, truncated 4-byte emoji, and out-of-range ID
    let mut byte_tokens = Vec::with_capacity(256);
    let mut byte_types = Vec::with_capacity(256);
    for b in 0u8..=255 {
        byte_tokens.push(GgufValue::String(format!("<0x{b:02X}>")));
        byte_types.push(GgufValue::Int32(6));
    }
    let byte_gguf = SyntheticGgufBuilder::new()
        .add_kv("tokenizer.ggml.model", GgufValue::String("llama".into()))
        .add_kv("tokenizer.ggml.tokens", GgufValue::Array(byte_tokens))
        .add_kv("tokenizer.ggml.token_type", GgufValue::Array(byte_types))
        .build_bytes();
    let tok = Tokenizer::from_gguf(&GgufFile::from_bytes(byte_gguf).unwrap()).unwrap();
    let mut dec = tok.streaming_decoder();
    // Invalid standalone 0xFF and 0x80 emit replacement chars; incomplete [0xF0, 0x9F] buffers until flush
    assert_eq!(dec.push(0xFF).unwrap(), "\u{FFFD}");
    assert_eq!(dec.push(0x80).unwrap(), "\u{FFFD}");
    assert_eq!(dec.push(0xF0).unwrap(), "");
    assert_eq!(dec.push(0x9F).unwrap(), "");
    assert!(dec.has_pending());
    assert_eq!(dec.flush(), "\u{FFFD}");
    assert!(!dec.has_pending());
    assert!(matches!(dec.push(999), Err(GgufError::Tokenizer(_))));
}

/// 8. Pure random GGUF v2/v3 byte blobs, hostile NaN/Inf quantized kernels (serial + parallel),
///    exact `ctx_size = 1` boundary, and degenerate TUI dimensions / mutated indices.
#[test]
fn random_blobs_hostile_quant_bytes_and_tui_edge_resilience() {
    // (a) 150 pure pseudo-random blobs prefixed with valid GGUF v2 or v3 magic+version
    let mut rng = SplitMix64::new(0xBAD5_EED1_2345_6789);
    for iter in 0..150usize {
        let ver = if iter % 2 == 0 { 3u32 } else { 2u32 };
        let body_len = rng.next_usize(384);
        let mut blob = Vec::with_capacity(8 + body_len);
        blob.extend_from_slice(&GGUF_MAGIC);
        blob.extend_from_slice(&ver.to_le_bytes());
        for _ in 0..body_len {
            blob.push(rng.next_u64() as u8);
        }
        if let Ok(gguf) = GgufFile::from_bytes(blob) {
            let _ = verify_gguf_file(&gguf);
            let _ = fit::calculate_fit(&gguf, &FitOptions::default());
            let _ = LlamaModel::from_gguf(&gguf);
            let _ = Tokenizer::from_gguf(&gguf);
        }
    }

    // (b) All-0xFF (NaN scales/floats) and 0x7C00 (+inf f16) raw weight rows across all 5
    //     supported quant formats, exercised in parallel matvec (`ne1 = 64 >= MATVEC_PAR_THRESHOLD`).
    let x = vec![1.0_f32; 256];
    for (ty, row_bytes) in [
        (GgmlType::F32, 256 * 4),
        (GgmlType::F16, 256 * 2),
        (GgmlType::Q8_0, (256 / 32) * 34),
        (GgmlType::Q4_0, (256 / 32) * 18),
        (GgmlType::Q4_K, 144),
    ] {
        let ne1 = 64usize;
        let nan_raw = vec![0xFFu8; row_bytes * ne1];
        let tensor = QuantTensorRef::new(&nan_raw, ty, 256, ne1).expect("valid shape");
        let mut out = vec![0.0_f32; ne1];
        ops::with_threads(Some(2), || {
            ops::matvec(&mut out, tensor, &x);
        })
        .expect("parallel matvec with hostile NaN raw bytes must not panic");

        let mut deq = vec![0.0_f32; 256];
        tensor
            .dequantize_row(0, &mut deq)
            .expect("dequantize_row with NaN bytes must not panic");
    }

    // (c) Exact ctx_size = 1 boundary with 1-token empty prompt (BOS fallback) -> ContextExhausted
    let runnable = GgufFile::from_bytes(build_runnable_ascii_llama_gguf(true, true)).unwrap();
    let mut stdout = Vec::new();
    let mut stderr = Vec::new();
    let stats = execute_run(
        &runnable,
        &RunOptions {
            prompt: String::new(),
            max_tokens: 4,
            ctx_size: 1,
            temp: 0.0,
            ..Default::default()
        },
        &AtomicBool::new(false),
        &mut stdout,
        &mut stderr,
    )
    .expect("ctx_size=1 with 1-token prompt must complete cleanly");
    assert_eq!(stats.prefill_tokens, 1);
    assert_eq!(stats.generated_tokens, 0);
    assert_eq!(stats.stop_reason, StopReason::ContextExhausted);

    // (d) TUI resilience on degenerate terminal sizes (0x0..10x5) and out-of-sync public App fields
    let mut app = App::from_gguf(&runnable, Some("edge.gguf".into()), &FitOptions::default());
    app.layer_filter_idx = usize::MAX;
    app.active_tab = tui::Tab::Tensors;
    app.handle_key(crossterm::event::KeyEvent::new(
        crossterm::event::KeyCode::Char('l'),
        crossterm::event::KeyModifiers::NONE,
    ));
    assert!(app.layer_filter_idx < app.layer_filters.len());

    // Even if a caller manually injects out-of-range filtered indices, draw() must never panic.
    app.kv_filtered.push(usize::MAX);
    app.kv_preview_expanded = true;
    app.tensor_filtered.push(usize::MAX);
    for (w, h) in [(0u16, 0u16), (1, 1), (2, 2), (10, 5), (40, 15)] {
        let mut terminal = Terminal::new(TestBackend::new(w, h)).unwrap();
        for tab in tui::Tab::ALL {
            app.active_tab = tab;
            terminal.draw(|f| tui::draw(f, &app)).unwrap();
        }
    }
}

/// Builds a compact runnable 1-layer Llama model whose SentencePiece vocabulary includes
/// `▁` and lowercase ASCII letters so arbitrary lowercase prompts tokenize cleanly.
fn build_runnable_ascii_llama_gguf(with_bos: bool, with_eos: bool) -> Vec<u8> {
    let n_embd = 32u64;
    let kv_dim = 16u64;
    let ffn_dim = 64u64;

    let mut tokens: Vec<GgufValue> = Vec::new();
    let mut token_types: Vec<GgufValue> = Vec::new();
    let mut scores: Vec<GgufValue> = Vec::new();

    if with_bos {
        tokens.push(GgufValue::String("<s>".into()));
        token_types.push(GgufValue::Int32(3));
        scores.push(GgufValue::Float32(0.0));
    }
    if with_eos {
        tokens.push(GgufValue::String("</s>".into()));
        token_types.push(GgufValue::Int32(3));
        scores.push(GgufValue::Float32(0.0));
    }
    tokens.push(GgufValue::String("\u{2581}".into()));
    token_types.push(GgufValue::Int32(1));
    scores.push(GgufValue::Float32(-5.0));

    for ch in 'a'..='z' {
        tokens.push(GgufValue::String(ch.to_string()));
        token_types.push(GgufValue::Int32(1));
        scores.push(GgufValue::Float32(-5.0));
    }
    let vocab_size = tokens.len() as u64;

    let mut builder = SyntheticGgufBuilder::new()
        .add_kv("general.architecture", GgufValue::String("llama".into()))
        .add_kv("llama.block_count", GgufValue::Uint32(1))
        .add_kv("llama.embedding_length", GgufValue::Uint32(n_embd as u32))
        .add_kv(
            "llama.feed_forward_length",
            GgufValue::Uint32(ffn_dim as u32),
        )
        .add_kv("llama.attention.head_count", GgufValue::Uint32(4))
        .add_kv("llama.attention.head_count_kv", GgufValue::Uint32(2))
        .add_kv(
            "llama.attention.layer_norm_rms_epsilon",
            GgufValue::Float32(1e-5),
        )
        .add_kv("llama.context_length", GgufValue::Uint32(32))
        .add_kv("tokenizer.ggml.model", GgufValue::String("llama".into()))
        .add_kv("tokenizer.ggml.tokens", GgufValue::Array(tokens))
        .add_kv("tokenizer.ggml.token_type", GgufValue::Array(token_types))
        .add_kv("tokenizer.ggml.scores", GgufValue::Array(scores))
        .add_kv("tokenizer.ggml.add_bos_token", GgufValue::Bool(with_bos));

    if with_bos {
        builder = builder.add_kv("tokenizer.ggml.bos_token_id", GgufValue::Uint32(0));
    }
    if with_eos {
        let eos_id = if with_bos { 1u32 } else { 0u32 };
        builder = builder.add_kv("tokenizer.ggml.eos_token_id", GgufValue::Uint32(eos_id));
    }

    for (name, dims, fill) in [
        ("token_embd.weight", vec![n_embd, vocab_size], 0.05_f32),
        ("output_norm.weight", vec![n_embd], 1.0_f32),
        ("blk.0.attn_norm.weight", vec![n_embd], 1.0_f32),
        ("blk.0.attn_q.weight", vec![n_embd, n_embd], 0.05_f32),
        ("blk.0.attn_k.weight", vec![n_embd, kv_dim], 0.05_f32),
        ("blk.0.attn_v.weight", vec![n_embd, kv_dim], 0.05_f32),
        ("blk.0.attn_output.weight", vec![n_embd, n_embd], 0.05_f32),
        ("blk.0.ffn_norm.weight", vec![n_embd], 1.0_f32),
        ("blk.0.ffn_gate.weight", vec![n_embd, ffn_dim], 0.05_f32),
        ("blk.0.ffn_up.weight", vec![n_embd, ffn_dim], 0.05_f32),
        ("blk.0.ffn_down.weight", vec![ffn_dim, n_embd], 0.05_f32),
    ] {
        let elems: usize = dims.iter().product::<u64>() as usize;
        builder = builder.add_tensor_raw(name, dims, GgmlType::F32, encode_f32(&vec![fill; elems]));
    }
    builder.build_bytes()
}

/// 9. Named pipes (FIFOs), special devices (`/dev/zero`, `/dev/null`), directories, and broken
///    stdout pipes (`EPIPE`) must fail immediately and cleanly — never hang or panic.
#[test]
fn fifo_special_files_and_broken_pipes_never_hang_or_panic() {
    let dir = tempdir().expect("tempdir");

    // Directory rejected immediately by both `GgufFile::open` and `compute_file_sha256`.
    assert!(matches!(GgufFile::open(dir.path()), Err(GgufError::Io(_))));
    assert!(matches!(
        compute_file_sha256(dir.path()),
        Err(GgufError::Io(_))
    ));

    // On Unix, test real FIFO (named pipe with no writer) plus `/dev/zero` and `/dev/null`.
    #[cfg(unix)]
    {
        use std::path::Path;
        use std::sync::mpsc;
        use std::time::Duration;

        for special in [Path::new("/dev/null"), Path::new("/dev/zero")] {
            if special.exists() {
                assert!(
                    matches!(GgufFile::open(special), Err(GgufError::Io(_))),
                    "GgufFile::open({special:?}) must fail with Io error"
                );
                assert!(
                    matches!(compute_file_sha256(special), Err(GgufError::Io(_))),
                    "compute_file_sha256({special:?}) must fail immediately instead of hanging"
                );
            }
        }

        let fifo_path = dir.path().join("hostile_fifo.gguf");
        let mkfifo_status = Command::new("mkfifo")
            .arg(&fifo_path)
            .status()
            .expect("spawn mkfifo");
        assert!(mkfifo_status.success(), "mkfifo failed");

        // Run FIFO checks on a background thread with a strict 2-second deadline so a
        // regression fails the test quickly instead of hanging the suite forever.
        let fifo_clone = fifo_path.clone();
        let (tx, rx) = mpsc::channel();
        std::thread::spawn(move || {
            let r1 = matches!(GgufFile::open(&fifo_clone), Err(GgufError::Io(_)));
            let r2 = matches!(verify_gguf(&fifo_clone, false), Err(GgufError::Io(_)));
            let r3 = matches!(verify_gguf(&fifo_clone, true), Err(GgufError::Io(_)));
            let r4 = matches!(compute_file_sha256(&fifo_clone), Err(GgufError::Io(_)));
            let _ = tx.send((r1, r2, r3, r4));
        });
        let (r1, r2, r3, r4) = rx
            .recv_timeout(Duration::from_secs(2))
            .expect("FIFO open/verify/sha256 hung for >2s!");
        assert!(r1 && r2 && r3 && r4, "all FIFO calls must return Io error");
    }

    // Broken stdout pipe (`EPIPE`) on `verify` and `fit` (human & JSON) must exit cleanly,
    // never panic with exit code 101.
    let model_path = dir.path().join("epipe_model.gguf");
    fs::write(&model_path, build_tiny_llama_gguf(GgmlType::F32, false)).expect("write model");
    for args in [
        &["verify"][..],
        &["verify", "--json"][..],
        &["fit"][..],
        &["fit", "--json"][..],
    ] {
        let mut child = ggufkit_bin()
            .args(args)
            .arg(&model_path)
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .expect("spawn ggufkit");
        // Drop the read end of stdout immediately so writing triggers EPIPE (Rust ignores SIGPIPE).
        drop(child.stdout.take());
        let output = child.wait_with_output().expect("wait child");
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            !stderr.contains("panicked at"),
            "subcommand {args:?} panicked on broken pipe: {stderr}"
        );
        assert_ne!(
            output.status.code(),
            Some(101),
            "subcommand {args:?} exited with Rust panic code 101: {stderr}"
        );
    }
}

/// 10. Duplicate `general.alignment` masking, unaligned `alignment = 1` NEON inference,
///     TUI `BarChart` overflow clamping, bounded huge string previews, and empty-row `TableState`.
#[test]
fn duplicate_alignment_masking_unaligned_models_and_hostile_tui_barchart_and_strings() {
    // (a) Duplicate `general.alignment` where first entry is invalid and second is valid (32)
    //     must be rejected rather than silently masked by last-wins HashMap insertion.
    let invalid_first_cases: &[(GgufValueType, &[u8], bool)] = &[
        (GgufValueType::Uint32, &0u32.to_le_bytes(), true),
        (GgufValueType::Uint32, &3u32.to_le_bytes(), true),
        (GgufValueType::Int32, &(-32i32).to_le_bytes(), true),
        (GgufValueType::String, &[0, 0, 0, 0, 0, 0, 0, 0], false),
    ];
    for &(vt, val_bytes, expect_align_err) in invalid_first_cases {
        let mut raw = header_bytes(GGUF_MAGIC, 3, 0, 2);
        write_gguf_string(&mut raw, "general.alignment");
        raw.extend_from_slice(&(vt as u32).to_le_bytes());
        raw.extend_from_slice(val_bytes);
        write_gguf_string(&mut raw, "general.alignment");
        raw.extend_from_slice(&(GgufValueType::Uint32 as u32).to_le_bytes());
        raw.extend_from_slice(&32u32.to_le_bytes());

        let res = GgufFile::from_bytes(raw);
        if expect_align_err {
            assert!(
                matches!(res, Err(GgufError::InvalidAlignment(_))),
                "invalid earlier alignment ({vt}) must not be masked by later valid duplicate"
            );
        } else {
            assert!(
                matches!(res, Err(GgufError::InvalidMetadataType { .. })),
                "wrong-type earlier alignment ({vt}) must not be masked by later valid duplicate"
            );
        }
    }

    // Duplicate *valid* `general.alignment` (32 then 64) still parses so `verify` reports it.
    {
        let mut raw = header_bytes(GGUF_MAGIC, 3, 0, 2);
        write_gguf_string(&mut raw, "general.alignment");
        raw.extend_from_slice(&(GgufValueType::Uint32 as u32).to_le_bytes());
        raw.extend_from_slice(&32u32.to_le_bytes());
        write_gguf_string(&mut raw, "general.alignment");
        raw.extend_from_slice(&(GgufValueType::Uint32 as u32).to_le_bytes());
        raw.extend_from_slice(&64u32.to_le_bytes());
        let parsed = GgufFile::from_bytes(raw).expect("duplicate valid alignments parse");
        assert_eq!(parsed.alignment(), 64);
        let rep = verify_gguf_file(&parsed);
        assert!(!rep.ok);
        assert!(rep.issues.iter().any(|i| matches!(
            i,
            VerifyIssue::DuplicateMetadataKey { key } if key == "general.alignment"
        )));
    }

    // (b) End-to-end unaligned `general.alignment = 1` forward pass across F32/Q8_0/Q4_0
    //     (verifies unaligned mmap tensor slices through NEON/scalar matvec with no UB/panic).
    for ty in [GgmlType::F32, GgmlType::Q8_0, GgmlType::Q4_0] {
        let mut raw = SyntheticGgufBuilder::new()
            .alignment(1)
            // Odd-length value ensures header_end_offset % 4 != 0
            .add_kv("general.architecture", GgufValue::String("llama".into()))
            .add_kv("general.name", GgufValue::String("odd".into()))
            .add_kv("llama.block_count", GgufValue::Uint32(1))
            .add_kv("llama.embedding_length", GgufValue::Uint32(32))
            .add_kv("llama.feed_forward_length", GgufValue::Uint32(64))
            .add_kv("llama.attention.head_count", GgufValue::Uint32(4))
            .add_kv("llama.attention.head_count_kv", GgufValue::Uint32(2))
            .add_kv(
                "llama.attention.layer_norm_rms_epsilon",
                GgufValue::Float32(1e-5),
            )
            .add_kv("llama.context_length", GgufValue::Uint32(8));

        let encode_mat = |rows: usize, cols: usize| -> Vec<u8> {
            let vals = vec![0.05_f32; rows * cols];
            match ty {
                GgmlType::F32 => encode_f32(&vals),
                GgmlType::Q8_0 => encode_q8_0(&vals),
                GgmlType::Q4_0 => encode_q4_0(&vals),
                _ => unreachable!(),
            }
        };
        raw = raw
            .add_tensor_raw("token_embd.weight", vec![32, 4], ty, encode_mat(4, 32))
            .add_tensor_raw(
                "output_norm.weight",
                vec![32],
                GgmlType::F32,
                encode_f32(&[1.0; 32]),
            )
            .add_tensor_raw(
                "blk.0.attn_norm.weight",
                vec![32],
                GgmlType::F32,
                encode_f32(&[1.0; 32]),
            )
            .add_tensor_raw("blk.0.attn_q.weight", vec![32, 32], ty, encode_mat(32, 32))
            .add_tensor_raw("blk.0.attn_k.weight", vec![32, 16], ty, encode_mat(16, 32))
            .add_tensor_raw("blk.0.attn_v.weight", vec![32, 16], ty, encode_mat(16, 32))
            .add_tensor_raw(
                "blk.0.attn_output.weight",
                vec![32, 32],
                ty,
                encode_mat(32, 32),
            )
            .add_tensor_raw(
                "blk.0.ffn_norm.weight",
                vec![32],
                GgmlType::F32,
                encode_f32(&[1.0; 32]),
            )
            .add_tensor_raw(
                "blk.0.ffn_gate.weight",
                vec![32, 64],
                ty,
                encode_mat(64, 32),
            )
            .add_tensor_raw("blk.0.ffn_up.weight", vec![32, 64], ty, encode_mat(64, 32))
            .add_tensor_raw(
                "blk.0.ffn_down.weight",
                vec![64, 32],
                ty,
                encode_mat(32, 64),
            );

        let gguf = GgufFile::from_bytes(raw.build_bytes()).expect("alignment=1 model parses");
        assert_eq!(gguf.alignment(), 1);
        let model = LlamaModel::from_gguf(&gguf).expect("alignment=1 model loads");
        let mut kv = model.new_kv_cache(4).unwrap();
        let mut scratch = model.new_scratch(4).unwrap();
        let logits = model.forward(0, 0, &mut kv, &mut scratch).unwrap();
        assert!(logits.iter().all(|v| v.is_finite()));
    }

    // (c) TUI BarChart overflow clamping, huge string preview bounds, and empty-row TableState
    let huge_str = "A".repeat(200_000);
    let huge_arr = vec![GgufValue::String("B".repeat(50_000)); 5];
    let hostile_tui_gguf = GgufFile::from_bytes(
        SyntheticGgufBuilder::new()
            .add_kv("general.name", GgufValue::String(huge_str))
            .add_kv("huge.array", GgufValue::Array(huge_arr))
            .add_tensor_raw("w", vec![32], GgmlType::F32, encode_f32(&[1.0; 32]))
            .build_bytes(),
    )
    .expect("hostile tui gguf parses");

    let mut app = App::from_gguf(
        &hostile_tui_gguf,
        Some("hostile.gguf".into()),
        &FitOptions::default(),
    );
    // Summaries and expanded previews must stay strictly bounded regardless of input string sizes.
    for entry in &app.kv_entries {
        assert!(
            entry.summary.len() < 1024,
            "KV summary for '{}' was unbounded ({} bytes)",
            entry.key,
            entry.summary.len()
        );
        assert!(
            entry.expanded.len() <= 16_384,
            "KV expanded preview for '{}' was unbounded ({} bytes)",
            entry.key,
            entry.expanded.len()
        );
    }

    // Inject BarChart overflow condition (q.bytes = u64::MAX while weights_bytes = 1)
    // and all-invalid filtered indices -> draw() must never overflow or panic across any shape.
    app.weights_bytes = 1;
    if let Some(first) = app.quant_breakdown.first_mut() {
        first.bytes = u64::MAX;
    }
    app.kv_filtered = vec![usize::MAX];
    app.kv_preview_expanded = true;
    app.tensor_filtered = vec![usize::MAX];

    for (w, h) in [
        (0u16, 20u16),
        (20, 0),
        (1, 20),
        (2, 20),
        (3, 20),
        (20, 1),
        (20, 3),
        (20, 4),
        (80, 24),
    ] {
        let mut terminal = Terminal::new(TestBackend::new(w, h)).unwrap();
        for tab in tui::Tab::ALL {
            app.active_tab = tab;
            terminal.draw(|f| tui::draw(f, &app)).unwrap();
        }
    }
}

/// 11. Hostile `bench` CLI flags, extreme subnormal/`±inf` sampler configs, and pathological
///     tokenizer inputs across SentencePiece and all 4 GPT-2 pre-tokenizers.
#[test]
fn hostile_bench_cli_extreme_sampler_and_pathological_pretokenizers() {
    let dir = tempdir().expect("tempdir");
    let model_path = dir.path().join("bench_model.gguf");
    fs::write(&model_path, build_tiny_llama_gguf(GgmlType::Q4_0, false)).expect("write model");

    // (a) Hostile `bench` subprocess invocations must fail cleanly without panicking
    for args in [
        &["--tokens", "0"][..],
        &["--threads", "0"][..],
        &["--threads", "1,0"][..],
        &["--threads", "999999"][..],
        &["--threads", ""][..],
        &["--threads", ","][..],
    ] {
        let out = ggufkit_bin()
            .arg("bench")
            .arg(&model_path)
            .args(args)
            .output()
            .expect("spawn ggufkit bench");
        assert!(
            !out.status.success(),
            "bench with {args:?} must exit non-zero"
        );
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            !stderr.contains("panicked at"),
            "bench with {args:?} panicked: {stderr}"
        );
    }

    // (b) Extreme Sampler configurations (subnormal temp/top_p/repeat_penalty, ±inf/NaN logits)
    let extreme_cfgs = [
        SamplerConfig {
            temp: f32::from_bits(1),
            top_k: usize::MAX,
            top_p: f32::from_bits(1),
            repeat_penalty: f32::from_bits(1),
            repeat_last_n: usize::MAX,
            seed: 1,
        },
        SamplerConfig {
            temp: f32::MAX,
            top_k: 0,
            top_p: 1.0,
            repeat_penalty: f32::MAX,
            repeat_last_n: 16,
            seed: 2,
        },
    ];
    let extreme_logits: &[&[f32]] = &[
        &[f32::INFINITY, f32::INFINITY, 1.0],
        &[f32::NEG_INFINITY, f32::NEG_INFINITY],
        &[f32::NAN, f32::MAX, -f32::MAX, 0.0],
        &[-0.0, 0.0, f32::NAN],
    ];
    for cfg in extreme_cfgs {
        let mut sampler = Sampler::with_capacity(cfg, 4).expect("valid extreme sampler");
        for &logits in extreme_logits {
            let tok = sampler
                .sample(logits, &[0, 1, 9999])
                .expect("non-all-NaN logits must sample cleanly");
            assert!(tok < logits.len());
        }
    }

    // (c) Extreme SentencePiece (±inf scores, empty token "", control-only vocab)
    let spm_inf = SyntheticGgufBuilder::new()
        .add_kv("tokenizer.ggml.model", GgufValue::String("llama".into()))
        .add_kv(
            "tokenizer.ggml.tokens",
            GgufValue::Array(vec![
                GgufValue::String("".into()),
                GgufValue::String("\u{2581}".into()),
                GgufValue::String("a".into()),
                GgufValue::String("b".into()),
                GgufValue::String("ab".into()),
            ]),
        )
        .add_kv(
            "tokenizer.ggml.scores",
            GgufValue::Array(vec![
                GgufValue::Float32(0.0),
                GgufValue::Float32(f32::NEG_INFINITY),
                GgufValue::Float32(-1.0),
                GgufValue::Float32(-1.0),
                GgufValue::Float32(f32::INFINITY),
            ]),
        )
        .build_bytes();
    let tok_inf = Tokenizer::from_gguf(&GgufFile::from_bytes(spm_inf).unwrap()).unwrap();
    let ids = tok_inf.encode("ab", false).unwrap();
    assert_eq!(tok_inf.decode(&ids).unwrap(), "ab");

    // Control-only vocab returns clean Tokenizer error instead of panicking
    let ctrl_only = SyntheticGgufBuilder::new()
        .add_kv("tokenizer.ggml.model", GgufValue::String("llama".into()))
        .add_kv(
            "tokenizer.ggml.tokens",
            GgufValue::Array(vec![GgufValue::String("<s>".into())]),
        )
        .add_kv(
            "tokenizer.ggml.token_type",
            GgufValue::Array(vec![GgufValue::Int32(3)]),
        )
        .build_bytes();
    let ctrl_tok = Tokenizer::from_gguf(&GgufFile::from_bytes(ctrl_only).unwrap()).unwrap();
    assert!(matches!(
        ctrl_tok.encode("abc", false),
        Err(GgufError::Tokenizer(_))
    ));

    // (d) All 4 GPT-2 pre-tokenizers on pathological inputs (lossless round-trip, no hang/panic)
    let mut gpt2_vocab = Vec::with_capacity(256);
    for b in 0u8..=255 {
        gpt2_vocab.push(GgufValue::String(
            ggufkit::tokenizer::gpt2_byte_to_char(b).to_string(),
        ));
    }
    let pathological = format!(
        "{} 's 'T 'RE 've\r\n\r\n\t\t  \u{00A0}ⅠⅡ1234567890 e\u{0301} 🦀\0\x1b[31m!!!\n  ",
        " ".repeat(4096)
    );
    for pre in ["gpt-2", "smollm2", "qwen2", "llama3"] {
        let raw = SyntheticGgufBuilder::new()
            .add_kv("tokenizer.ggml.model", GgufValue::String("gpt2".into()))
            .add_kv("tokenizer.ggml.pre", GgufValue::String(pre.into()))
            .add_kv(
                "tokenizer.ggml.tokens",
                GgufValue::Array(gpt2_vocab.clone()),
            )
            .build_bytes();
        let tok = Tokenizer::from_gguf(&GgufFile::from_bytes(raw).unwrap()).unwrap();
        let ids = tok.encode(&pathological, false).unwrap();
        assert_eq!(
            tok.decode(&ids).unwrap(),
            pathological,
            "pre-tokenizer '{pre}' must be lossless on pathological UTF-8"
        );
    }
}
