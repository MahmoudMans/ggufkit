mod common;

use std::fs;
use std::process::Command;

use approx::assert_relative_eq;
use common::{build_tiny_llama_gguf, build_tiny_qwen2_gguf, encode_f32, SyntheticGgufBuilder};
use ggufkit::fit::{
    calculate_fit, classify_verdict, FitOptions, FitVerdict, KvDtype, BYTES_PER_GB, BYTES_PER_GIB,
    CONTEXT_LENGTHS,
};
use ggufkit::gguf::{GgmlType, GgufFile, GgufValue};
use ggufkit::verify::{verify_gguf, VerifyIssue};
use ggufkit::GgufError;
use serde_json::Value;
use sha2::{Digest, Sha256};
use tempfile::tempdir;

fn ggufkit_bin() -> &'static str {
    env!("CARGO_BIN_EXE_ggufkit")
}

#[test]
fn fit_matches_hand_calculated_kv_cache_weights_scratch_and_bandwidth() {
    for (label, bytes) in [
        ("llama_q8", build_tiny_llama_gguf(GgmlType::Q8_0, false)),
        (
            "qwen2_q4",
            build_tiny_qwen2_gguf(GgmlType::Q4_0, true, true),
        ),
    ] {
        let gguf = GgufFile::from_bytes(bytes).expect(label);
        let expected_weights: u64 = gguf.tensors().iter().map(|t| t.byte_size().unwrap()).sum();

        let opts = FitOptions {
            ram_gb: Some(16.0),
            headroom_pct: Some(75.0),
            bandwidth_gbs: Some(120.0),
            batch_size: 1,
        };
        let report = calculate_fit(&gguf, &opts).unwrap();

        assert_eq!(report.model.weights_bytes, expected_weights);
        assert_eq!(report.model.n_layers, 2);
        assert_eq!(report.model.n_embd, 64);
        assert_eq!(report.model.n_heads, 4);
        assert_eq!(report.model.n_kv_heads, 2);
        assert_eq!(report.model.head_dim, 16);
        assert_eq!(report.model.vocab_size, 32);

        let expected_target = (16.0 * BYTES_PER_GIB).round() as u64;
        let expected_budget = ((expected_target as f64) * 0.75).floor() as u64;
        assert_eq!(report.target_ram_bytes, expected_target);
        assert_eq!(report.safe_budget_bytes, expected_budget);

        let expected_tok_s = 120.0 / (expected_weights as f64 / BYTES_PER_GB);
        assert_relative_eq!(
            report.theoretical_decode_tok_s.unwrap(),
            expected_tok_s,
            epsilon = 1e-9
        );

        assert_eq!(report.matrix.len(), CONTEXT_LENGTHS.len());
        for (row, &ctx_len) in report.matrix.iter().zip(CONTEXT_LENGTHS.iter()) {
            assert_eq!(row.ctx_len, ctx_len);
            let expected_scratch = 64 * 24 + 32 * 4 + 4 * (ctx_len as u64) * 4;
            let kv_elems = 2_u128 * 2 * 2 * 16 * (ctx_len as u128);
            let expected_kv = [
                (KvDtype::F16, (kv_elems * 2) as u64),
                (KvDtype::Q8_0, (kv_elems * 34).div_ceil(32) as u64),
                (KvDtype::Q4_0, (kv_elems * 18).div_ceil(32) as u64),
            ];
            assert_eq!(row.entries.len(), 3);
            for (entry, (dtype, kv_b)) in row.entries.iter().zip(expected_kv) {
                assert_eq!(entry.kv_dtype, dtype);
                assert_eq!(entry.kv_cache_bytes, kv_b);
                assert_eq!(entry.scratch_bytes, expected_scratch);
                assert_eq!(
                    entry.total_bytes,
                    expected_weights + kv_b + expected_scratch
                );
                assert_eq!(entry.verdict, FitVerdict::Fits);
            }
        }
    }
}

#[test]
fn fit_reports_oom_for_tiny_ram_fits_for_64gb_and_respects_boundaries() {
    // 7B-style metadata (tiny file payload for fast offline testing)
    let bytes = SyntheticGgufBuilder::new()
        .add_kv("general.architecture", GgufValue::String("llama".into()))
        .add_kv("llama.block_count", GgufValue::Uint32(32))
        .add_kv("llama.embedding_length", GgufValue::Uint32(4096))
        .add_kv("llama.attention.head_count", GgufValue::Uint32(32))
        .add_kv("llama.attention.head_count_kv", GgufValue::Uint32(8))
        .add_kv("llama.context_length", GgufValue::Uint32(8192))
        .add_tensor_raw(
            "token_embd.weight",
            vec![64, 32],
            GgmlType::F32,
            encode_f32(&vec![0.0; 64 * 32]),
        )
        .build_bytes();
    let gguf = GgufFile::from_bytes(bytes).unwrap();

    let oom = calculate_fit(
        &gguf,
        &FitOptions {
            ram_gb: Some(0.1),
            headroom_pct: Some(75.0),
            ..Default::default()
        },
    )
    .unwrap();
    assert!(oom
        .matrix
        .iter()
        .all(|row| row.entries[0].verdict == FitVerdict::Oom));

    let fits = calculate_fit(
        &gguf,
        &FitOptions {
            ram_gb: Some(64.0),
            headroom_pct: Some(75.0),
            ..Default::default()
        },
    )
    .unwrap();
    assert!(fits
        .matrix
        .iter()
        .all(|row| row.entries.iter().all(|e| e.verdict == FitVerdict::Fits)));

    // Exact 0.85 and 1.00 boundary checks
    let budget = 10_000_000_u64;
    assert_eq!(classify_verdict(8_500_000, budget), FitVerdict::Fits);
    assert_eq!(classify_verdict(8_500_001, budget), FitVerdict::Tight);
    assert_eq!(classify_verdict(10_000_000, budget), FitVerdict::Tight);
    assert_eq!(classify_verdict(10_000_001, budget), FitVerdict::Oom);

    // Invalid overrides
    for opts in [
        FitOptions {
            ram_gb: Some(0.0),
            ..Default::default()
        },
        FitOptions {
            headroom_pct: Some(101.0),
            ..Default::default()
        },
        FitOptions {
            bandwidth_gbs: Some(-5.0),
            ..Default::default()
        },
    ] {
        assert!(matches!(
            calculate_fit(&gguf, &opts),
            Err(GgufError::InvalidArgument(_))
        ));
    }
}

#[test]
fn cli_fit_json_and_human_output() {
    let dir = tempdir().unwrap();
    let model_path = dir.path().join("tiny_llama.gguf");
    fs::write(&model_path, build_tiny_llama_gguf(GgmlType::Q8_0, false)).unwrap();

    let json_out = Command::new(ggufkit_bin())
        .args([
            "fit",
            model_path.to_str().unwrap(),
            "--ram-gb",
            "64",
            "--headroom-pct",
            "75",
            "--bandwidth-gbs",
            "100",
            "--json",
        ])
        .output()
        .expect("cli fit --json should run");
    assert!(
        json_out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&json_out.stderr)
    );
    let parsed: Value = serde_json::from_slice(&json_out.stdout).expect("valid json");
    assert!(parsed["model"]["weights_bytes"].as_u64().unwrap() > 0);
    assert!(parsed["safe_budget_bytes"].as_u64().unwrap() > 0);
    assert!(parsed["theoretical_decode_tok_s"].as_f64().unwrap() > 0.0);
    assert_eq!(parsed["matrix"].as_array().unwrap().len(), 7);

    let oom_out = Command::new(ggufkit_bin())
        .args(["fit", model_path.to_str().unwrap(), "--ram-gb", "0.0001"])
        .output()
        .expect("cli fit human should run");
    assert!(oom_out.status.success());
    let text = String::from_utf8(oom_out.stdout).unwrap();
    assert!(text.contains("OOM"));
    assert!(text.contains("CONTEXT"));
}

#[test]
fn verify_valid_sha256_and_all_corrupt_fixtures_via_api_and_cli() {
    let dir = tempdir().unwrap();

    // Valid fixture + SHA-256 verification
    let valid_bytes = build_tiny_llama_gguf(GgmlType::Q4_0, true);
    let valid_path = dir.path().join("valid.gguf");
    fs::write(&valid_path, &valid_bytes).unwrap();
    let expected_sha = hex::encode(Sha256::digest(&valid_bytes));

    let out = Command::new(ggufkit_bin())
        .args(["verify", valid_path.to_str().unwrap(), "--sha256", "--json"])
        .output()
        .expect("cli verify should run");
    assert!(out.status.success());
    let parsed: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(parsed["ok"].as_bool(), Some(true));
    assert_eq!(parsed["sha256"].as_str(), Some(expected_sha.as_str()));

    // Truncated tensor payload -> OutOfBounds
    let mut truncated = SyntheticGgufBuilder::new()
        .add_tensor_raw("t0", vec![16], GgmlType::F32, encode_f32(&[0.0; 16]))
        .build_bytes();
    truncated.truncate(truncated.len() - 4);
    let trunc_path = dir.path().join("truncated.gguf");
    fs::write(&trunc_path, &truncated).unwrap();
    let trunc_report = verify_gguf(&trunc_path, false).unwrap();
    assert!(!trunc_report.ok);
    assert!(trunc_report
        .issues
        .iter()
        .any(|i| matches!(i, VerifyIssue::OutOfBounds { .. })));
    let status = Command::new(ggufkit_bin())
        .args(["verify", trunc_path.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(!status.status.success());

    // Partial & nested overlapping offsets -> Overlap
    let overlap_path = SyntheticGgufBuilder::new()
        .add_tensor_at_offset("first", vec![32], GgmlType::F32, 0, encode_f32(&[1.0; 32]))
        .add_tensor_at_offset(
            "partial",
            vec![16],
            GgmlType::F32,
            96,
            encode_f32(&[2.0; 16]),
        )
        .add_tensor_at_offset("nested", vec![8], GgmlType::F32, 32, encode_f32(&[3.0; 8]))
        .write_to_dir(dir.path(), "overlap.gguf");
    let overlap_report = verify_gguf(&overlap_path, false).unwrap();
    assert!(!overlap_report.ok);
    assert!(
        overlap_report
            .issues
            .iter()
            .filter(|i| matches!(i, VerifyIssue::Overlap { .. }))
            .count()
            >= 2
    );
    assert!(!Command::new(ggufkit_bin())
        .args(["verify", overlap_path.to_str().unwrap()])
        .output()
        .unwrap()
        .status
        .success());

    // Misaligned tensor offset (offset=5 with alignment=32)
    let mis_path = SyntheticGgufBuilder::new()
        .add_tensor_at_offset("odd", vec![4], GgmlType::F32, 5, encode_f32(&[0.0; 4]))
        .write_to_dir(dir.path(), "misaligned.gguf");
    let mis_report = verify_gguf(&mis_path, false).unwrap();
    assert!(!mis_report.ok);
    assert!(mis_report.issues.iter().any(
        |i| matches!(i, VerifyIssue::MisalignedTensor { name, offset: 5, .. } if name == "odd")
    ));
    assert!(!Command::new(ggufkit_bin())
        .args(["verify", mis_path.to_str().unwrap()])
        .output()
        .unwrap()
        .status
        .success());

    // Non-divisible block size (Q4_0 with 30 elems)
    let block_path = SyntheticGgufBuilder::new()
        .add_tensor_raw("bad_q4", vec![30], GgmlType::Q4_0, vec![0u8; 18])
        .write_to_dir(dir.path(), "bad_block.gguf");
    let block_report = verify_gguf(&block_path, false).unwrap();
    assert!(!block_report.ok);
    assert!(block_report
        .issues
        .iter()
        .any(|i| matches!(i, VerifyIssue::BlockAlignment { name, .. } if name == "bad_q4")));
    assert!(!Command::new(ggufkit_bin())
        .args(["verify", block_path.to_str().unwrap()])
        .output()
        .unwrap()
        .status
        .success());

    // Corrupt magic -> CLI exits non-zero and prints error to stderr
    let corrupt_path = dir.path().join("corrupt.gguf");
    fs::write(&corrupt_path, b"NOT_A_GGUF_FILE_AT_ALL_123456").unwrap();
    let corrupt_out = Command::new(ggufkit_bin())
        .args(["verify", corrupt_path.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(!corrupt_out.status.success());
    assert!(!String::from_utf8_lossy(&corrupt_out.stderr)
        .trim()
        .is_empty());
}
