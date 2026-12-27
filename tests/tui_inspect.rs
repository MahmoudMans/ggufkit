mod common;

use std::fs;
use std::process::Command;
use std::time::Instant;

use common::{build_tiny_llama_gguf, build_tiny_qwen2_gguf, encode_f32, SyntheticGgufBuilder};
use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
use ggufkit::fit::FitOptions;
use ggufkit::gguf::{GgmlType, GgufFile, GgufValue};
use ggufkit::tui::{draw, App, LayerFilter, TensorSort};
use ratatui::backend::TestBackend;
use ratatui::Terminal;
use tempfile::tempdir;

fn key(code: KeyCode) -> KeyEvent {
    KeyEvent::new(code, KeyModifiers::NONE)
}

fn buffer_text(terminal: &Terminal<TestBackend>) -> String {
    let buf = terminal.backend().buffer();
    let mut out = String::new();
    for y in 0..buf.area.height {
        for x in 0..buf.area.width {
            out.push_str(buf[(x, y)].symbol());
        }
        out.push('\n');
    }
    out
}

#[test]
fn renders_all_three_tabs_for_llama_and_qwen2_with_interactions() {
    let dir = tempdir().unwrap();
    let llama_path = dir.path().join("llama_q8.gguf");
    fs::write(&llama_path, build_tiny_llama_gguf(GgmlType::Q8_0, false)).unwrap();

    let gguf = GgufFile::open(&llama_path).unwrap();
    let opts = FitOptions {
        ram_gb: Some(16.0),
        headroom_pct: Some(75.0),
        ..Default::default()
    };
    let mut app = App::from_gguf(&gguf, Some("llama_q8.gguf".into()), &opts);
    let mut terminal = Terminal::new(TestBackend::new(100, 32)).unwrap();

    // Tab 1: Overview & Memory Fit
    terminal.draw(|frame| draw(frame, &app)).unwrap();
    let tab1 = buffer_text(&terminal);
    assert!(tab1.contains("synthetic-llama-tiny"));
    assert!(tab1.contains("Q8_0"));
    assert!(tab1.contains("F16 KV"));
    assert!(tab1.contains("FITS"));

    // Tab 2: Metadata KV Browser + search + preview toggle
    app.handle_key(key(KeyCode::Char('2')));
    app.handle_key(key(KeyCode::Char('/')));
    for c in "tokens".chars() {
        app.handle_key(key(KeyCode::Char(c)));
    }
    app.handle_key(key(KeyCode::Enter));
    app.handle_key(key(KeyCode::Char(' ')));
    terminal.draw(|frame| draw(frame, &app)).unwrap();
    let tab2 = buffer_text(&terminal);
    assert!(tab2.contains("tokenizer.ggml.tokens"));
    assert!(tab2.contains("Preview: tokenizer.ggml.tokens"));
    assert!(tab2.contains("Array length: 32"));

    // Tab 3: Tensor Breakdown + sort + layer filter + search
    app.handle_key(key(KeyCode::Char('3')));
    app.handle_key(key(KeyCode::Char('s')));
    assert_eq!(app.tensor_sort, TensorSort::SizeDesc);
    app.handle_key(key(KeyCode::Char('l')));
    assert_eq!(app.active_layer_filter(), LayerFilter::Globals);
    app.handle_key(key(KeyCode::Char('l')));
    assert_eq!(app.active_layer_filter(), LayerFilter::Block(0));
    app.handle_key(key(KeyCode::Char('/')));
    for c in "attn_q".chars() {
        app.handle_key(key(KeyCode::Char(c)));
    }
    terminal.draw(|frame| draw(frame, &app)).unwrap();
    let tab3 = buffer_text(&terminal);
    assert!(tab3.contains("Sort: Size desc"));
    assert!(tab3.contains("Layer: blk.0"));
    assert!(tab3.contains("blk.0.attn_q.weight"));
    assert!(tab3.contains("1 /"));

    // Qwen2 with QKV biases and tied output weights
    let qwen_gguf =
        GgufFile::from_bytes(build_tiny_qwen2_gguf(GgmlType::Q4_0, true, true)).unwrap();
    let qwen_app = App::from_gguf(&qwen_gguf, Some("qwen2.gguf".into()), &opts);
    terminal.draw(|frame| draw(frame, &qwen_app)).unwrap();
    let qwen_text = buffer_text(&terminal);
    assert!(qwen_text.contains("synthetic-qwen2-tiny"));
    assert!(qwen_text.contains("Q4_0"));
}

#[test]
fn handles_empty_metadata_only_gguf_and_tiny_terminal_sizes() {
    let empty_gguf = GgufFile::from_bytes(
        SyntheticGgufBuilder::new()
            .add_kv("general.name", GgufValue::String("meta-only".into()))
            .build_bytes(),
    )
    .unwrap();
    let mut empty_app = App::from_gguf(
        &empty_gguf,
        Some("meta.gguf".into()),
        &FitOptions::default(),
    );
    assert!(empty_app.fit_report.is_none());

    for (w, h) in [(40, 12), (20, 8), (10, 5)] {
        let mut terminal = Terminal::new(TestBackend::new(w, h)).unwrap();
        for tab_key in ['1', '2', '3'] {
            empty_app.handle_key(key(KeyCode::Char(tab_key)));
            terminal.draw(|frame| draw(frame, &empty_app)).unwrap();
        }
    }

    let llama = GgufFile::from_bytes(build_tiny_llama_gguf(GgmlType::F16, false)).unwrap();
    let mut app = App::from_gguf(&llama, Some("tiny.gguf".into()), &FitOptions::default());
    app.handle_key(key(KeyCode::Char('2')));
    app.handle_key(key(KeyCode::Char(' ')));
    for (w, h) in [(40, 12), (20, 8)] {
        let mut terminal = Terminal::new(TestBackend::new(w, h)).unwrap();
        for tab_key in ['1', '2', '3'] {
            app.handle_key(key(KeyCode::Char(tab_key)));
            terminal.draw(|frame| draw(frame, &app)).unwrap();
        }
    }
}

#[test]
fn opens_large_token_array_and_many_tensors_quickly() {
    let tokens: Vec<GgufValue> = (0..2_000)
        .map(|i| GgufValue::String(format!("tok_{i}")))
        .collect();
    let mut builder = SyntheticGgufBuilder::new()
        .add_kv("general.architecture", GgufValue::String("llama".into()))
        .add_kv("llama.block_count", GgufValue::Uint32(16))
        .add_kv("llama.embedding_length", GgufValue::Uint32(64))
        .add_kv("llama.attention.head_count", GgufValue::Uint32(4))
        .add_kv("tokenizer.ggml.tokens", GgufValue::Array(tokens));

    let payload = encode_f32(&[0.0; 32]);
    for layer in 0..16 {
        for name in [
            "attn_q",
            "attn_k",
            "attn_v",
            "attn_output",
            "ffn_gate",
            "ffn_up",
            "ffn_down",
        ] {
            builder = builder.add_tensor_raw(
                format!("blk.{layer}.{name}.weight"),
                vec![32],
                GgmlType::F32,
                payload.clone(),
            );
        }
    }

    let dir = tempdir().unwrap();
    let path = builder.write_to_dir(dir.path(), "many_tensors.gguf");

    let start = Instant::now();
    let gguf = GgufFile::open(&path).unwrap();
    let mut app = App::from_gguf(&gguf, Some("many.gguf".into()), &FitOptions::default());
    let elapsed = start.elapsed();
    assert!(
        elapsed.as_millis() < 500,
        "App::from_gguf took unexpectedly long: {elapsed:?}"
    );
    assert_eq!(app.tensors.len(), 112);

    app.handle_key(key(KeyCode::Char('2')));
    app.handle_key(key(KeyCode::Char('/')));
    for c in "tokenizer".chars() {
        app.handle_key(key(KeyCode::Char(c)));
    }
    app.handle_key(key(KeyCode::Enter));
    app.handle_key(key(KeyCode::Enter));
    let mut terminal = Terminal::new(TestBackend::new(100, 32)).unwrap();
    terminal.draw(|frame| draw(frame, &app)).unwrap();
    let text = buffer_text(&terminal);
    assert!(text.contains("2000 items"));
    assert!(text.contains("more items truncated"));
}

#[test]
fn cli_inspect_nonexistent_file_exits_nonzero_with_stderr() {
    let output = Command::new(env!("CARGO_BIN_EXE_ggufkit"))
        .args(["inspect", "/tmp/ggufkit_does_not_exist_12345.gguf"])
        .output()
        .expect("ggufkit inspect should execute");
    assert!(!output.status.success());
    assert!(!String::from_utf8_lossy(&output.stderr).trim().is_empty());
}
