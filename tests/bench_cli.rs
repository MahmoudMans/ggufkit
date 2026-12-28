mod common;

use std::fs;
use std::process::Command;

use common::build_tiny_llama_gguf;
use ggufkit::gguf::GgmlType;
use tempfile::tempdir;

#[test]
fn cli_bench_runs_multiple_thread_counts_and_rejects_invalid_args() {
    let dir = tempdir().unwrap();
    let model_path = dir.path().join("tiny_llama_q8.gguf");
    fs::write(&model_path, build_tiny_llama_gguf(GgmlType::Q8_0, false)).unwrap();

    let out = Command::new(env!("CARGO_BIN_EXE_ggufkit"))
        .args([
            "bench",
            model_path.to_str().unwrap(),
            "--tokens",
            "8",
            "--threads",
            "1,2,4",
        ])
        .output()
        .expect("ggufkit bench should run");
    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8(out.stdout).unwrap();
    assert!(stdout.contains("MATVEC (GB/s)"));
    assert!(stdout.contains("PREFILL (tok/s)"));
    assert!(stdout.contains("DECODE (tok/s)"));
    assert!(stdout.contains("\n1 "));
    assert!(stdout.contains("\n2 "));
    assert!(stdout.contains("\n4 "));

    for bad_args in [
        vec!["bench", model_path.to_str().unwrap(), "--tokens", "0"],
        vec!["bench", model_path.to_str().unwrap(), "--threads", "0"],
    ] {
        let bad = Command::new(env!("CARGO_BIN_EXE_ggufkit"))
            .args(bad_args)
            .output()
            .unwrap();
        assert!(!bad.status.success());
        assert!(!String::from_utf8_lossy(&bad.stderr).trim().is_empty());
    }
}
