mod common;

use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::Path;
use std::process::Command;
use std::sync::{Arc, Barrier};
use std::thread;
use std::time::Instant;

use common::{
    deterministic_weights, encode_f32, encode_tensor, write_gguf_string, write_gguf_value,
    SyntheticGgufBuilder,
};
use crossterm::event::{KeyCode, KeyEvent, KeyEventKind, KeyModifiers};
use ggufkit::cli::{execute_bench, execute_run, BenchOptions, RunOptions};
use ggufkit::fit::{self, FitOptions, FitVerdict, KvDtype};
use ggufkit::gguf::{GgmlType, GgufFile, GgufValue, DEFAULT_ALIGNMENT, GGUF_MAGIC};
use ggufkit::model::LlamaModel;
use ggufkit::ops;
use ggufkit::tokenizer::{
    gpt2_byte_to_char, gpt2_bytes_to_unicode, gpt2_char_to_byte, gpt2_unicode_to_bytes,
    StreamingDecoder, TokenType, Tokenizer, TokenizerModel, SENTENCEPIECE_SPACE,
};
use ggufkit::tui::{draw, parse_layer_index, App, InputMode, LayerFilter, Tab, TensorSort};
use ggufkit::verify::{verify_gguf, VerifyIssue};
use ratatui::backend::TestBackend;
use ratatui::Terminal;
use tempfile::tempdir;

fn ggufkit_bin() -> &'static str {
    env!("CARGO_BIN_EXE_ggufkit")
}

fn key(code: KeyCode) -> KeyEvent {
    KeyEvent::new(code, KeyModifiers::NONE)
}

fn key_mod(code: KeyCode, modifiers: KeyModifiers) -> KeyEvent {
    KeyEvent::new(code, modifiers)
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

fn is_forbidden_tui_char(c: char) -> bool {
    c.is_control() || matches!(c, '\u{202A}'..='\u{202E}' | '\u{2066}'..='\u{2069}')
}

fn assert_buffer_clean_of_controls_and_bidi(terminal: &Terminal<TestBackend>, context: &str) {
    let buf = terminal.backend().buffer();
    for y in 0..buf.area.height {
        for x in 0..buf.area.width {
            let sym = buf[(x, y)].symbol();
            for ch in sym.chars() {
                assert!(
                    !is_forbidden_tui_char(ch),
                    "{context}: found forbidden control/bidi char {:?} (U+{:04X}) at ({x}, {y}) in cell {:?}",
                    ch,
                    ch as u32,
                    sym
                );
            }
        }
    }
}

// ============================================================================
// 1. TUI Stress Audit (src/tui.rs)
// ============================================================================

#[test]
fn tui_extreme_terminal_sizes_empty_and_50k_514_tensors_stress() {
    // 1. Empty metadata + 0 tensors across extreme terminal dimensions.
    let empty_gguf = GgufFile::from_bytes(SyntheticGgufBuilder::new().build_bytes()).unwrap();
    let mut empty_app = App::from_gguf(&empty_gguf, None, &FitOptions::default());
    assert!(empty_app.fit_report.is_none());
    assert!(empty_app.kv_entries.is_empty());
    assert!(empty_app.tensors.is_empty());
    assert_eq!(
        empty_app.layer_filters,
        vec![LayerFilter::All, LayerFilter::Globals]
    );

    for (w, h) in [(0, 0), (1, 1), (10, 5), (40, 12), (80, 24), (200, 60)] {
        let mut terminal = Terminal::new(TestBackend::new(w, h)).unwrap();
        for tab in ['1', '2', '3'] {
            empty_app.handle_key(key(KeyCode::Char(tab)));
            terminal.draw(|frame| draw(frame, &empty_app)).unwrap();
        }
        // Navigation and search on empty lists must never underflow/panic.
        empty_app.handle_key(key(KeyCode::Char('2')));
        empty_app.handle_key(key(KeyCode::Char('/')));
        empty_app.handle_key(key(KeyCode::Backspace));
        empty_app.handle_key(key(KeyCode::Esc));
        empty_app.handle_key(key(KeyCode::Char(' ')));
        empty_app.handle_key(key(KeyCode::PageDown));
        empty_app.handle_key(key(KeyCode::PageUp));
        empty_app.handle_key(key(KeyCode::End));
        empty_app.handle_key(key(KeyCode::Home));
        terminal.draw(|frame| draw(frame, &empty_app)).unwrap();

        empty_app.handle_key(key(KeyCode::Char('3')));
        empty_app.handle_key(key(KeyCode::Char('s')));
        empty_app.handle_key(key(KeyCode::Char('l')));
        empty_app.handle_key(key(KeyCode::PageDown));
        empty_app.handle_key(key(KeyCode::End));
        terminal.draw(|frame| draw(frame, &empty_app)).unwrap();
    }

    // 2. 50,000-element token array + 514 tensors across blk.0..blk.31.
    let tokens: Vec<GgufValue> = (0..50_000)
        .map(|i| GgufValue::String(format!("tok_{i}")))
        .collect();
    let mut builder = SyntheticGgufBuilder::new()
        .add_kv("general.architecture", GgufValue::String("llama".into()))
        .add_kv("general.name", GgufValue::String("stress-514".into()))
        .add_kv("llama.block_count", GgufValue::Uint32(32))
        .add_kv("llama.embedding_length", GgufValue::Uint32(64))
        .add_kv("llama.attention.head_count", GgufValue::Uint32(4))
        .add_kv("llama.attention.head_count_kv", GgufValue::Uint32(2))
        .add_kv("tokenizer.ggml.tokens", GgufValue::Array(tokens));

    let vec_payload = encode_f32(&[0.0; 32]);
    builder = builder
        .add_tensor_raw(
            "token_embd.weight",
            vec![32],
            GgmlType::F32,
            vec_payload.clone(),
        )
        .add_tensor_raw(
            "output_norm.weight",
            vec![32],
            GgmlType::F32,
            vec_payload.clone(),
        );
    // 32 layers * 16 tensors + 2 globals = 514 tensors.
    for layer in 0..32 {
        for idx in 0..16 {
            builder = builder.add_tensor_raw(
                format!("blk.{layer}.w_{idx:02}.weight"),
                vec![32],
                GgmlType::F32,
                vec_payload.clone(),
            );
        }
    }

    let dir = tempdir().unwrap();
    let path = builder.write_to_dir(dir.path(), "stress_514.gguf");
    let gguf = GgufFile::open(&path).unwrap();
    let mut app = App::from_gguf(
        &gguf,
        Some("stress_514.gguf".into()),
        &FitOptions::default(),
    );

    assert_eq!(app.tensors.len(), 514);
    assert_eq!(app.layer_filters.len(), 34); // All, Globals, blk.0..blk.31
    assert_eq!(app.active_layer_filter(), LayerFilter::All);

    // Extreme terminal sizes with populated app across all tabs + expanded preview.
    app.handle_key(key(KeyCode::Char('2')));
    for _ in 0..10 {
        app.handle_key(key(KeyCode::Down));
    }
    app.handle_key(key(KeyCode::Char(' '))); // Expand preview
    for (w, h) in [(0, 0), (1, 1), (10, 5), (40, 12), (80, 24), (200, 60)] {
        let mut terminal = Terminal::new(TestBackend::new(w, h)).unwrap();
        for tab in ['1', '2', '3'] {
            app.handle_key(key(KeyCode::Char(tab)));
            terminal.draw(|frame| draw(frame, &app)).unwrap();
        }
    }

    // Overview scroll clamp on 200x60: all 7 rows (2k..128k) fit, so End/PageDown must keep 2k visible.
    let mut term200 = Terminal::new(TestBackend::new(200, 60)).unwrap();
    app.handle_key(key(KeyCode::Char('1')));
    for _ in 0..5 {
        app.handle_key(key(KeyCode::PageDown));
        app.handle_key(key(KeyCode::End));
    }
    term200.draw(|frame| draw(frame, &app)).unwrap();
    let overview_200 = buffer_text(&term200);
    assert!(overview_200.contains("2k"));
    assert!(overview_200.contains("128k"));

    // Rapid key sequences: Tab / BackTab / 1 / 2 / 3 cycling.
    app.handle_key(key(KeyCode::Tab));
    assert_eq!(app.active_tab, Tab::Metadata);
    app.handle_key(key(KeyCode::Tab));
    assert_eq!(app.active_tab, Tab::Tensors);
    app.handle_key(key(KeyCode::Tab));
    assert_eq!(app.active_tab, Tab::Overview);
    app.handle_key(key(KeyCode::BackTab));
    assert_eq!(app.active_tab, Tab::Tensors);
    app.handle_key(key(KeyCode::BackTab));
    assert_eq!(app.active_tab, Tab::Metadata);
    app.handle_key(key(KeyCode::BackTab));
    assert_eq!(app.active_tab, Tab::Overview);

    // Release events must be ignored.
    app.handle_key(KeyEvent {
        code: KeyCode::Char('q'),
        modifiers: KeyModifiers::NONE,
        kind: KeyEventKind::Release,
        state: crossterm::event::KeyEventState::NONE,
    });
    assert!(!app.should_quit);

    // Tab 2: search with no matches, regex punctuation, Esc/Enter, expand, PageUp/PageDown/Home/End.
    app.handle_key(key(KeyCode::Char('2')));
    app.handle_key(key(KeyCode::Char('/')));
    for c in ".*+?[](){}\\^$|".chars() {
        app.handle_key(key(KeyCode::Char(c)));
    }
    assert!(app.kv_filtered.is_empty());
    assert!(!app.kv_preview_expanded);
    term200.draw(|frame| draw(frame, &app)).unwrap();
    let no_match_text = buffer_text(&term200);
    assert!(no_match_text.contains("[0 / 7 matches]"));

    app.handle_key(key(KeyCode::Esc)); // Clears search & exits Search mode
    assert_eq!(app.input_mode, InputMode::Normal);
    assert_eq!(app.kv_filtered.len(), 7);

    // Expand 50k tokens array and render.
    app.handle_key(key(KeyCode::Char('/')));
    for c in "tokens".chars() {
        app.handle_key(key(KeyCode::Char(c)));
    }
    app.handle_key(key(KeyCode::Enter));
    assert_eq!(app.input_mode, InputMode::Normal);
    app.handle_key(key(KeyCode::Char(' ')));
    assert!(app.kv_preview_expanded);
    term200.draw(|frame| draw(frame, &app)).unwrap();
    let tok_preview = buffer_text(&term200);
    assert!(tok_preview.contains("50000 items"));
    assert!(tok_preview.contains("more items truncated"));

    // Clear search and test PageUp/PageDown/Home/End past ends.
    app.handle_key(key(KeyCode::Char('/')));
    app.handle_key(key(KeyCode::Esc));
    app.handle_key(key(KeyCode::End));
    assert_eq!(app.kv_selected, 6);
    app.handle_key(key(KeyCode::PageDown));
    assert_eq!(app.kv_selected, 6);
    app.handle_key(key(KeyCode::Home));
    assert_eq!(app.kv_selected, 0);
    app.handle_key(key(KeyCode::PageUp));
    assert_eq!(app.kv_selected, 0);

    // Tab 3: cycle all sort orders and all layer filters + PageUp/PageDown/Home/End.
    app.handle_key(key(KeyCode::Char('3')));
    assert_eq!(app.tensor_sort, TensorSort::OffsetAsc);
    app.handle_key(key(KeyCode::Char('s')));
    assert_eq!(app.tensor_sort, TensorSort::SizeDesc);
    app.handle_key(key(KeyCode::Char('s')));
    assert_eq!(app.tensor_sort, TensorSort::NameAsc);
    app.handle_key(key(KeyCode::Char('s')));
    assert_eq!(app.tensor_sort, TensorSort::DtypeAsc);
    app.handle_key(key(KeyCode::Char('s')));
    assert_eq!(app.tensor_sort, TensorSort::OffsetAsc);

    // Cycle through all 34 layer filters and back to All.
    assert_eq!(app.active_layer_filter(), LayerFilter::All);
    app.handle_key(key(KeyCode::Char('l')));
    assert_eq!(app.active_layer_filter(), LayerFilter::Globals);
    assert_eq!(app.tensor_filtered.len(), 2);
    for expected_blk in 0..32 {
        app.handle_key(key(KeyCode::Char('l')));
        assert_eq!(app.active_layer_filter(), LayerFilter::Block(expected_blk));
        assert_eq!(app.tensor_filtered.len(), 16);
    }
    app.handle_key(key(KeyCode::Char('l')));
    assert_eq!(app.active_layer_filter(), LayerFilter::All);
    assert_eq!(app.tensor_filtered.len(), 514);

    // PageDown/PageUp/End/Home past bounds on 514 rows.
    app.handle_key(key(KeyCode::End));
    assert_eq!(app.tensor_selected, 513);
    app.handle_key(key(KeyCode::PageDown));
    assert_eq!(app.tensor_selected, 513);
    app.handle_key(key(KeyCode::Home));
    assert_eq!(app.tensor_selected, 0);
    app.handle_key(key(KeyCode::PageUp));
    assert_eq!(app.tensor_selected, 0);
    term200.draw(|frame| draw(frame, &app)).unwrap();
    assert!(buffer_text(&term200).contains("514 / 514 tensors"));
}

#[test]
fn tui_sanitizes_hostile_control_ansi_bidi_across_all_tabs_and_guards_search() {
    let hostile = "\x1b[31mRED\x1b[0m\x1b]0;PWN\x07\r\n\t\0\x08\x7f\u{009B}32m\u{202E}BIDI";
    let hostile_long = format!("{hostile}_{}", "X".repeat(120));

    // Omit `{arch}.block_count` so `fit::calculate_fit` embeds hostile `general.architecture`
    // directly into `fit_error`!
    let gguf = GgufFile::from_bytes(
        SyntheticGgufBuilder::new()
            .add_kv("general.architecture", GgufValue::String(hostile.into()))
            .add_kv("general.name", GgufValue::String(hostile.into()))
            .add_kv(format!("kv.{hostile}"), GgufValue::String(hostile.into()))
            .add_kv(
                format!("long.{hostile}"),
                GgufValue::String(hostile_long.clone()),
            )
            .add_kv(
                "hostile.array",
                GgufValue::Array(vec![
                    GgufValue::String(hostile.into()),
                    GgufValue::String(hostile_long),
                ]),
            )
            .add_tensor_raw(
                format!("blk.0.{hostile}.weight"),
                vec![32],
                GgmlType::F32,
                encode_f32(&[0.0; 32]),
            )
            .build_bytes(),
    )
    .unwrap();

    let mut app = App::from_gguf(&gguf, Some(hostile.into()), &FitOptions::default());
    assert!(app.fit_error.is_some());

    let mut terminal = Terminal::new(TestBackend::new(100, 35)).unwrap();

    // Tab 1 (Overview with hostile title, general.name, general.architecture, fit_error).
    app.handle_key(key(KeyCode::Char('1')));
    terminal.draw(|frame| draw(frame, &app)).unwrap();
    assert_buffer_clean_of_controls_and_bidi(&terminal, "Tab 1 Overview");

    // Tab 2 (Metadata table + expanded preview for every KV row, plus Search mode).
    app.handle_key(key(KeyCode::Char('2')));
    app.handle_key(key(KeyCode::Char(' '))); // Expand preview
    for idx in 0..app.kv_entries.len() {
        app.kv_selected = idx;
        terminal.draw(|frame| draw(frame, &app)).unwrap();
        assert_buffer_clean_of_controls_and_bidi(&terminal, &format!("Tab 2 Preview row {idx}"));
    }

    // Verify search mode ignores Ctrl+A, Alt+x, and literal `\x1b` Char events.
    app.handle_key(key(KeyCode::Char('/')));
    assert_eq!(app.input_mode, InputMode::Search);
    app.handle_key(key_mod(KeyCode::Char('a'), KeyModifiers::CONTROL));
    app.handle_key(key_mod(KeyCode::Char('x'), KeyModifiers::ALT));
    app.handle_key(key(KeyCode::Char('\x1b')));
    app.handle_key(key(KeyCode::Char('\n')));
    assert!(
        app.kv_search.is_empty(),
        "search mode must ignore Ctrl/Alt/control chars, got {:?}",
        app.kv_search
    );
    app.handle_key(key(KeyCode::Char('R')));
    app.handle_key(key(KeyCode::Char('E')));
    app.handle_key(key(KeyCode::Char('D')));
    assert_eq!(app.kv_search, "RED");
    terminal.draw(|frame| draw(frame, &app)).unwrap();
    assert_buffer_clean_of_controls_and_bidi(&terminal, "Tab 2 Search mode");

    // Even if public `kv_search` field is mutated directly with hostile characters, render is sanitized.
    app.kv_search = hostile.to_string();
    terminal.draw(|frame| draw(frame, &app)).unwrap();
    assert_buffer_clean_of_controls_and_bidi(&terminal, "Tab 2 Direct hostile kv_search");
    app.handle_key(key(KeyCode::Esc));

    // Tab 3 (Tensors table + Search mode + hostile tensor_search).
    app.handle_key(key(KeyCode::Char('3')));
    terminal.draw(|frame| draw(frame, &app)).unwrap();
    assert_buffer_clean_of_controls_and_bidi(&terminal, "Tab 3 Tensors");

    app.handle_key(key(KeyCode::Char('/')));
    app.handle_key(key_mod(KeyCode::Char('a'), KeyModifiers::CONTROL));
    app.handle_key(key_mod(KeyCode::Char('x'), KeyModifiers::ALT));
    app.handle_key(key(KeyCode::Char('\x1b')));
    assert!(app.tensor_search.is_empty());
    app.tensor_search = hostile.to_string();
    terminal.draw(|frame| draw(frame, &app)).unwrap();
    assert_buffer_clean_of_controls_and_bidi(&terminal, "Tab 3 Direct hostile tensor_search");
}

#[test]
fn tui_short_multiline_string_expandable_and_parse_layer_index_edge_cases() {
    assert_eq!(parse_layer_index("blk.+5.weight"), None);
    assert_eq!(parse_layer_index("blk.-1.weight"), None);
    assert_eq!(parse_layer_index("blk..weight"), None);
    assert_eq!(parse_layer_index("blk.0.attn_q.weight"), Some(0));
    assert_eq!(parse_layer_index("blk.100.weight"), Some(100));

    let gguf = GgufFile::from_bytes(
        SyntheticGgufBuilder::new()
            .add_kv("short.multiline", GgufValue::String("line1\nline2".into()))
            .add_tensor_raw(
                "blk.+5.weight",
                vec![32],
                GgmlType::F32,
                encode_f32(&[0.0; 32]),
            )
            .add_tensor_raw(
                "blk.100.weight",
                vec![32],
                GgmlType::F32,
                encode_f32(&[0.0; 32]),
            )
            .build_bytes(),
    )
    .unwrap();

    let mut app = App::from_gguf(&gguf, Some("edge.gguf".into()), &FitOptions::default());
    assert_eq!(
        app.layer_filters,
        vec![
            LayerFilter::All,
            LayerFilter::Globals,
            LayerFilter::Block(100)
        ]
    );

    let entry = app
        .kv_entries
        .iter()
        .find(|e| e.key == "short.multiline")
        .unwrap();
    assert!(
        entry.is_expandable,
        "short multi-line string <= 80 chars must be marked expandable"
    );
    assert_eq!(entry.summary, "line1\\nline2");
    assert_eq!(entry.expanded, "line1\nline2");

    app.handle_key(key(KeyCode::Char('2')));
    app.handle_key(key(KeyCode::Char(' ')));
    let mut terminal = Terminal::new(TestBackend::new(90, 24)).unwrap();
    terminal.draw(|frame| draw(frame, &app)).unwrap();
    let rendered = buffer_text(&terminal);
    assert!(rendered.contains("+ short.multiline"));
    assert!(rendered.contains("line1\\nline2"));
    assert!(rendered.contains("Preview: short.multiline"));
}

// ============================================================================
// 2. Tokenizer Torture Audit (src/tokenizer.rs)
// ============================================================================

fn build_spm_torture_tokenizer(
    extra: &[(&str, f32)],
    include_byte_tokens: bool,
    byte_token_type: Option<i32>,
    add_space_prefix: bool,
    add_bos_token: bool,
    add_eos_token: bool,
) -> Tokenizer {
    let mut tokens = Vec::new();
    let mut scores = Vec::new();
    let mut types = Vec::new();

    for (tok, tt) in [("<unk>", 2), ("<s>", 3), ("</s>", 3)] {
        tokens.push(GgufValue::String(tok.to_string()));
        scores.push(GgufValue::Float32(0.0));
        types.push(GgufValue::Int32(tt));
    }
    if include_byte_tokens {
        let tt = byte_token_type.unwrap_or(6);
        for b in 0u8..=255 {
            tokens.push(GgufValue::String(format!("<0x{b:02X}>")));
            scores.push(GgufValue::Float32(0.0));
            types.push(GgufValue::Int32(tt));
        }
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

    let mut builder = SyntheticGgufBuilder::new()
        .add_kv("tokenizer.ggml.model", GgufValue::String("llama".into()))
        .add_kv("tokenizer.ggml.tokens", GgufValue::Array(tokens))
        .add_kv("tokenizer.ggml.scores", GgufValue::Array(scores))
        .add_kv("tokenizer.ggml.unknown_token_id", GgufValue::Uint32(0))
        .add_kv("tokenizer.ggml.bos_token_id", GgufValue::Uint32(1))
        .add_kv("tokenizer.ggml.eos_token_id", GgufValue::Uint32(2))
        .add_kv(
            "tokenizer.ggml.add_space_prefix",
            GgufValue::Bool(add_space_prefix),
        )
        .add_kv(
            "tokenizer.ggml.add_bos_token",
            GgufValue::Bool(add_bos_token),
        )
        .add_kv(
            "tokenizer.ggml.add_eos_token",
            GgufValue::Bool(add_eos_token),
        );

    if byte_token_type.is_some() {
        builder = builder.add_kv("tokenizer.ggml.token_type", GgufValue::Array(types));
    }

    let gguf = GgufFile::from_bytes(builder.build_bytes()).unwrap();
    Tokenizer::from_gguf(&gguf).unwrap()
}

fn build_gpt2_torture_tokenizer(
    extra_tokens: &[&str],
    merges: &[&str],
    pre: Option<&str>,
    add_bos_token: bool,
    add_eos_token: bool,
) -> Tokenizer {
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

    let merge_vals: Vec<GgufValue> = merges
        .iter()
        .map(|m| GgufValue::String((*m).to_string()))
        .collect();

    let mut builder = SyntheticGgufBuilder::new()
        .add_kv("tokenizer.ggml.model", GgufValue::String("gpt2".into()))
        .add_kv("tokenizer.ggml.tokens", GgufValue::Array(tokens))
        .add_kv("tokenizer.ggml.token_type", GgufValue::Array(types))
        .add_kv("tokenizer.ggml.merges", GgufValue::Array(merge_vals))
        .add_kv("tokenizer.ggml.bos_token_id", GgufValue::Uint32(bos_id))
        .add_kv("tokenizer.ggml.eos_token_id", GgufValue::Uint32(eos_id))
        .add_kv(
            "tokenizer.ggml.add_bos_token",
            GgufValue::Bool(add_bos_token),
        )
        .add_kv(
            "tokenizer.ggml.add_eos_token",
            GgufValue::Bool(add_eos_token),
        );

    if let Some(pre_key) = pre {
        builder = builder.add_kv("tokenizer.ggml.pre", GgufValue::String(pre_key.into()));
    }

    let gguf = GgufFile::from_bytes(builder.build_bytes()).unwrap();
    Tokenizer::from_gguf(&gguf).unwrap()
}

#[test]
fn tokenizer_spm_torture_whitespace_fallbacks_multibyte_ties_and_streaming() {
    let extra = [
        ("▁▁", -0.5),
        ("▁hello", -0.4),
        ("▁world", -0.4),
        ("م", -2.0),
        ("رح", -1.5),
        ("با", -1.5),
        ("你", -2.0),
        ("好", -2.0),
        ("🚀", -1.0),
        ("ab", -0.0),
        ("bc", 0.0),
        ("de", 0.0),
        ("ef", -0.0),
    ];

    for add_space in [true, false] {
        let tok = build_spm_torture_tokenizer(&extra, true, Some(6), add_space, true, true);
        assert_eq!(tok.model(), TokenizerModel::SentencePiece);
        assert!(tok.add_bos_token());
        assert!(tok.add_eos_token());
        assert_eq!(tok.add_space_prefix(), add_space);

        for sample in [
            "",
            " ",
            "   ",
            "\t",
            "\n",
            " \n ",
            "a  b",
            "   hello   world   ",
            "\nhello\n",
            "\n\n",
            "مرحبا بالعالم",
            "你好世界",
            "🦀🚀✨",
            "Hi مرحبا 你好 🦀🚀✨  end!",
            "<0x41>",
        ] {
            let ids = tok.encode(sample, false).unwrap();
            assert_eq!(
                tok.decode(&ids).unwrap(),
                sample,
                "SPM roundtrip failed (add_space={add_space}, sample={sample:?})"
            );
            let ids_bos = tok.encode(sample, true).unwrap();
            assert_eq!(ids_bos[0], 1);
            assert_eq!(tok.decode(&ids_bos).unwrap(), sample);
        }

        // Literal "<0x41>" must tokenize as ASCII chars, NOT byte token `3 + 0x41`.
        let lit_ids = tok.encode("<0x41>", false).unwrap();
        assert!(!lit_ids.contains(&(3 + 0x41)));
        assert_eq!(tok.decode(&lit_ids).unwrap(), "<0x41>");
    }

    // Equal-score tie-breaking including -0.0 vs +0.0: leftmost pair always wins.
    let tok = build_spm_torture_tokenizer(&extra, true, Some(6), false, true, false);
    assert!(tok.add_bos_token());
    assert!(!tok.add_eos_token());

    let abc_pieces: Vec<&str> = tok
        .encode("abc", false)
        .unwrap()
        .iter()
        .map(|&id| tok.token_piece(id).unwrap())
        .collect();
    assert_eq!(abc_pieces, vec!["ab", "c"]);

    let def_pieces: Vec<&str> = tok
        .encode("def", false)
        .unwrap()
        .iter()
        .map(|&id| tok.token_piece(id).unwrap())
        .collect();
    assert_eq!(def_pieces, vec!["de", "f"]);

    // encode_with_options across all (add_bos, add_eos) combinations.
    for add_bos in [false, true] {
        for add_eos in [false, true] {
            let ids = tok.encode_with_options("hello", add_bos, add_eos).unwrap();
            assert_eq!(ids.first() == Some(&1), add_bos);
            assert_eq!(ids.last() == Some(&2), add_eos);
            assert_eq!(tok.decode(&ids).unwrap(), "hello");
        }
    }
    assert_eq!(tok.encode_with_options("", false, false).unwrap(), vec![]);
    assert_eq!(tok.encode_with_options("", true, false).unwrap(), vec![1]);
    assert_eq!(tok.encode_with_options("", false, true).unwrap(), vec![2]);
    assert_eq!(tok.encode_with_options("", true, true).unwrap(), vec![1, 2]);

    // <0xNN> fallback with token_type=1 (Normal) and missing token_type (None).
    assert_eq!(tok.token_type(3 + 0xF0), Some(TokenType::Byte));
    for tt in [Some(1), None] {
        let tok_fb = build_spm_torture_tokenizer(&[], true, tt, true, true, false);
        let crab_ids = tok_fb.encode("🦀", false).unwrap();
        let crab_pieces: Vec<&str> = crab_ids
            .iter()
            .map(|&id| tok_fb.token_piece(id).unwrap())
            .collect();
        assert_eq!(
            crab_pieces,
            vec!["▁", "<0xF0>", "<0x9F>", "<0xA6>", "<0x80>"]
        );
        assert_eq!(tok_fb.decode(&crab_ids).unwrap(), "🦀");
        // Literal "<0x41>" still not hijacked.
        let lit = tok_fb.encode("<0x41>", false).unwrap();
        assert_eq!(tok_fb.decode(&lit).unwrap(), "<0x41>");
    }

    // Absent <0xNN> tokens: unknown emoji emits a single `<unk>` (id 0).
    let tok_no_bytes = build_spm_torture_tokenizer(&[], false, Some(1), false, false, false);
    assert!(!tok_no_bytes.add_bos_token());
    let unk_ids = tok_no_bytes.encode("🦀", false).unwrap();
    assert_eq!(unk_ids, vec![0]);

    // StreamingDecoder: with_strip_leading_space(false) vs (true) & 4-byte <0xNN> streaming.
    let tok_sp = build_spm_torture_tokenizer(&[("▁hello", -0.4)], true, Some(6), true, true, false);
    let ids = tok_sp.encode("hello", true).unwrap();

    let mut dec_preserve = StreamingDecoder::new(&tok_sp);
    let mut out_preserve = String::new();
    for &id in &ids {
        out_preserve.push_str(&dec_preserve.push(id).unwrap());
    }
    out_preserve.push_str(&dec_preserve.flush());
    assert_eq!(out_preserve, " hello");

    let mut dec_strip = StreamingDecoder::with_strip_leading_space(&tok_sp, true);
    let mut out_strip = String::new();
    for &id in &ids {
        out_strip.push_str(&dec_strip.push(id).unwrap());
    }
    out_strip.push_str(&dec_strip.flush());
    assert_eq!(out_strip, "hello");

    // Stream 4 <0xNN> byte tokens forming 🦀.
    let mut dec_crab = StreamingDecoder::new(&tok_sp);
    assert_eq!(dec_crab.push(3 + 0xF0).unwrap(), "");
    assert!(dec_crab.has_pending());
    assert_eq!(dec_crab.push(3 + 0x9F).unwrap(), "");
    assert_eq!(dec_crab.push(3 + 0xA6).unwrap(), "");
    assert_eq!(dec_crab.push(3 + 0x80).unwrap(), "🦀");
    assert!(!dec_crab.has_pending());
    assert_eq!(dec_crab.flush(), "");

    // CLI `ggufkit run --prompt ""` vs `--prompt "hello"` on SentencePiece model.
    // Force output row for "▁world" so the first generated token starts with `▁`.
    let spm_cli_bytes = build_cli_spm_model_forcing_piece("▁world");
    let dir = tempdir().unwrap();
    let spm_path = dir.path().join("spm_prompt_strip.gguf");
    fs::write(&spm_path, spm_cli_bytes).unwrap();

    let empty_prompt_out = Command::new(ggufkit_bin())
        .args([
            "run",
            spm_path.to_str().unwrap(),
            "--prompt",
            "",
            "--max-tokens",
            "1",
            "--temp",
            "0.0",
            "--seed",
            "42",
        ])
        .output()
        .expect("ggufkit run --prompt '' should execute");
    assert!(
        empty_prompt_out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&empty_prompt_out.stderr)
    );
    assert_eq!(String::from_utf8(empty_prompt_out.stdout).unwrap(), "world");

    let non_empty_prompt_out = Command::new(ggufkit_bin())
        .args([
            "run",
            spm_path.to_str().unwrap(),
            "--prompt",
            "hello",
            "--max-tokens",
            "1",
            "--temp",
            "0.0",
            "--seed",
            "42",
        ])
        .output()
        .expect("ggufkit run --prompt 'hello' should execute");
    assert!(non_empty_prompt_out.status.success());
    assert_eq!(
        String::from_utf8(non_empty_prompt_out.stdout).unwrap(),
        " world"
    );
}

fn build_cli_spm_model_forcing_piece(target_piece: &str) -> Vec<u8> {
    let n_embd = 64u64;
    let n_heads = 4u32;
    let n_kv_heads = 2u32;
    let kv_dim = (n_embd / u64::from(n_heads)) * u64::from(n_kv_heads);
    let ffn_dim = n_embd * 2;

    let mut tokens = vec![
        GgufValue::String("<unk>".into()),
        GgufValue::String("<s>".into()),
        GgufValue::String("</s>".into()),
        GgufValue::String("▁hello".into()),
        GgufValue::String("▁world".into()),
    ];
    let mut scores = vec![
        GgufValue::Float32(0.0),
        GgufValue::Float32(0.0),
        GgufValue::Float32(0.0),
        GgufValue::Float32(-0.5),
        GgufValue::Float32(-0.5),
    ];
    let mut types = vec![
        GgufValue::Int32(2),
        GgufValue::Int32(3),
        GgufValue::Int32(3),
        GgufValue::Int32(1),
        GgufValue::Int32(1),
    ];
    for b in 0x21u8..=0x7Eu8 {
        tokens.push(GgufValue::String((b as char).to_string()));
        scores.push(GgufValue::Float32(-10.0));
        types.push(GgufValue::Int32(1));
    }
    let vocab_size = tokens.len() as u64;
    let target_row = tokens
        .iter()
        .position(|v| v.as_str() == Some(target_piece))
        .expect("target piece must exist");

    let mut embd = vec![0.0f32; (n_embd * vocab_size) as usize];
    for row in 0..vocab_size as usize {
        embd[row * n_embd as usize] = 1.0;
    }
    let mut out_w = vec![0.0f32; (n_embd * vocab_size) as usize];
    out_w[target_row * n_embd as usize] = 10.0;

    let zeros_q = vec![0.0f32; (n_embd * n_embd) as usize];
    let zeros_kv = vec![0.0f32; (n_embd * kv_dim) as usize];
    let zeros_ffn = vec![0.0f32; (n_embd * ffn_dim) as usize];
    let ones_norm = vec![1.0f32; n_embd as usize];

    SyntheticGgufBuilder::new()
        .add_kv("general.architecture", GgufValue::String("llama".into()))
        .add_kv("llama.block_count", GgufValue::Uint32(1))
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
        .add_kv("llama.context_length", GgufValue::Uint32(32))
        .add_kv("tokenizer.ggml.model", GgufValue::String("llama".into()))
        .add_kv("tokenizer.ggml.tokens", GgufValue::Array(tokens))
        .add_kv("tokenizer.ggml.scores", GgufValue::Array(scores))
        .add_kv("tokenizer.ggml.token_type", GgufValue::Array(types))
        .add_kv("tokenizer.ggml.unknown_token_id", GgufValue::Uint32(0))
        .add_kv("tokenizer.ggml.bos_token_id", GgufValue::Uint32(1))
        .add_kv("tokenizer.ggml.eos_token_id", GgufValue::Uint32(2))
        .add_kv("tokenizer.ggml.add_bos_token", GgufValue::Bool(true))
        .add_tensor_raw(
            "token_embd.weight",
            vec![n_embd, vocab_size],
            GgmlType::F32,
            encode_f32(&embd),
        )
        .add_tensor_raw(
            "output_norm.weight",
            vec![n_embd],
            GgmlType::F32,
            encode_f32(&ones_norm),
        )
        .add_tensor_raw(
            "output.weight",
            vec![n_embd, vocab_size],
            GgmlType::F32,
            encode_f32(&out_w),
        )
        .add_tensor_raw(
            "blk.0.attn_norm.weight",
            vec![n_embd],
            GgmlType::F32,
            encode_f32(&ones_norm),
        )
        .add_tensor_raw(
            "blk.0.attn_q.weight",
            vec![n_embd, n_embd],
            GgmlType::F32,
            encode_f32(&zeros_q),
        )
        .add_tensor_raw(
            "blk.0.attn_k.weight",
            vec![n_embd, kv_dim],
            GgmlType::F32,
            encode_f32(&zeros_kv),
        )
        .add_tensor_raw(
            "blk.0.attn_v.weight",
            vec![n_embd, kv_dim],
            GgmlType::F32,
            encode_f32(&zeros_kv),
        )
        .add_tensor_raw(
            "blk.0.attn_output.weight",
            vec![n_embd, n_embd],
            GgmlType::F32,
            encode_f32(&zeros_q),
        )
        .add_tensor_raw(
            "blk.0.ffn_norm.weight",
            vec![n_embd],
            GgmlType::F32,
            encode_f32(&ones_norm),
        )
        .add_tensor_raw(
            "blk.0.ffn_gate.weight",
            vec![n_embd, ffn_dim],
            GgmlType::F32,
            encode_f32(&zeros_ffn),
        )
        .add_tensor_raw(
            "blk.0.ffn_up.weight",
            vec![n_embd, ffn_dim],
            GgmlType::F32,
            encode_f32(&zeros_ffn),
        )
        .add_tensor_raw(
            "blk.0.ffn_down.weight",
            vec![ffn_dim, n_embd],
            GgmlType::F32,
            encode_f32(&zeros_ffn),
        )
        .build_bytes()
}

#[test]
fn tokenizer_gpt2_qwen_256_bytes_merges_pretokenizers_and_streaming_utf8() {
    // 1. Exact bijective round-trip of ALL 256 bytes 0x00..=0xFF.
    let all_256: Vec<u8> = (0u8..=255).collect();
    let mut seen_chars = std::collections::HashSet::new();
    for b in 0u8..=255 {
        let ch = gpt2_byte_to_char(b);
        assert!(seen_chars.insert(ch), "duplicate char for byte {b:#04x}");
        assert_eq!(gpt2_char_to_byte(ch), Some(b));
    }
    assert_eq!(seen_chars.len(), 256);
    assert_eq!(
        gpt2_unicode_to_bytes(&gpt2_bytes_to_unicode(&all_256)),
        all_256
    );

    let tok_plain = build_gpt2_torture_tokenizer(&[], &[], None, false, false);
    assert_eq!(tok_plain.model(), TokenizerModel::Gpt2);
    let ids_256 = tok_plain.encode_bytes(&all_256, false).unwrap();
    assert_eq!(tok_plain.decode_to_bytes(&ids_256).unwrap(), all_256);
    for b in 0u8..=255 {
        let id = tok_plain.encode_bytes(&[b], false).unwrap();
        assert_eq!(id, vec![b as usize]);
        assert_eq!(tok_plain.decode_to_bytes(&id).unwrap(), vec![b]);
    }

    // 2. Merge rank priority ordering: lowest rank first, leftmost tie-break, duplicate merges.
    let tok_rank = build_gpt2_torture_tokenizer(
        &["bc", "ab", "aa"],
        &["b c", "a b", "b c", "a a"],
        Some("gpt2"),
        false,
        true,
    );
    assert!(tok_rank.add_eos_token());
    let abc_pieces: Vec<&str> = tok_rank
        .encode("abc", false)
        .unwrap()
        .iter()
        .map(|&id| tok_rank.token_piece(id).unwrap())
        .collect();
    assert_eq!(abc_pieces, vec!["a", "bc"]);

    let aaa_pieces: Vec<&str> = tok_rank
        .encode("aaa", false)
        .unwrap()
        .iter()
        .map(|&id| tok_rank.token_piece(id).unwrap())
        .collect();
    assert_eq!(aaa_pieces, vec!["aa", "a"]);

    // Duplicate merge ("a b" at rank 0 and rank 2) keeps rank 0 priority over "b c" (rank 1).
    let tok_dup = build_gpt2_torture_tokenizer(
        &["ab", "bc"],
        &["a b", "b c", "a b"],
        Some("gpt-2"),
        false,
        false,
    );
    let dup_pieces: Vec<&str> = tok_dup
        .encode("abc", false)
        .unwrap()
        .iter()
        .map(|&id| tok_dup.token_piece(id).unwrap())
        .collect();
    assert_eq!(dup_pieces, vec!["ab", "c"]);

    // 3. All pre-tokenizer modes (`gpt-2`, `gpt2`, `default`, `qwen2`, `smollm2`, `llama-bpe`, None).
    for pre in [
        None,
        Some("gpt-2"),
        Some("gpt2"),
        Some("default"),
        Some("qwen2"),
        Some("smollm2"),
        Some("llama-bpe"),
    ] {
        let tok_pre = build_gpt2_torture_tokenizer(
            &["ab", "Ġw", "Ġwo", "Ġwor", "Ġworl", "Ġworld", "ĊĊ"],
            &["a b", "Ġ w", "Ġw o", "Ġwo r", "Ġwor l", "Ġworl d", "Ċ Ċ"],
            pre,
            false,
            false,
        );
        for sample in [
            "",
            " ",
            "   ",
            "\t",
            "\n",
            " \n ",
            "a  b",
            "   hello   world   ",
            "\nhello\n",
            "\n\n",
            "Don't 'S 'RE 123456\r\n مرحبا 你好 🦀🚀✨ 👨‍👩‍👧‍👦",
        ] {
            let ids = tok_pre.encode(sample, false).unwrap();
            assert_eq!(
                tok_pre.decode(&ids).unwrap(),
                sample,
                "pre={pre:?} sample={sample:?}"
            );
            let mut dec = tok_pre.streaming_decoder();
            let mut streamed = String::new();
            for &id in &ids {
                streamed.push_str(&dec.push(id).unwrap());
            }
            streamed.push_str(&dec.flush());
            assert_eq!(streamed, sample, "streaming pre={pre:?} sample={sample:?}");
        }
    }

    // 4. Streaming decode of 4-byte emoji 🦀 (F0 9F A6 80) split across 4 single-byte tokens.
    let mut dec = StreamingDecoder::new(&tok_plain);
    assert_eq!(dec.push(0xF0).unwrap(), "");
    assert!(dec.has_pending());
    assert_eq!(dec.push(0x9F).unwrap(), "");
    assert_eq!(dec.push(0xA6).unwrap(), "");
    assert_eq!(dec.push(0x80).unwrap(), "🦀");
    assert!(!dec.has_pending());
    assert_eq!(dec.flush(), "");

    // 5. Invalid UTF-8 byte sequences handled losslessly matching String::from_utf8_lossy.
    let invalid_cases: &[&[u8]] = &[
        &[0xFF],
        &[0xF0, 0x9F, b'a'],
        &[0xC0, 0xAF],             // Overlong NUL
        &[0xED, 0xA0, 0x80],       // UTF-16 surrogate U+D800
        &[0xF0, 0x9F, 0xA6],       // Truncated 4-byte emoji
        &[0xF4, 0x90, 0x80, 0x80], // Out-of-range > U+10FFFF
    ];
    for &bytes in invalid_cases {
        let token_ids: Vec<usize> = bytes.iter().map(|&b| b as usize).collect();
        let expected = String::from_utf8_lossy(bytes).into_owned();
        assert_eq!(tok_plain.decode(&token_ids).unwrap(), expected);

        let mut stream_dec = StreamingDecoder::new(&tok_plain);
        let mut streamed = String::new();
        for &id in &token_ids {
            streamed.push_str(&stream_dec.push(id).unwrap());
        }
        streamed.push_str(&stream_dec.flush());
        assert_eq!(streamed, expected, "streamed mismatch for {bytes:02X?}");
        assert!(!stream_dec.has_pending());
    }
}

// ============================================================================
// 3. Zero-Copy & Large-Model Inspection Audit
// ============================================================================

fn tensor_byte_len(dims: &[u64], ty: GgmlType) -> u64 {
    let elems: u64 = dims.iter().product();
    let (be, bb) = ty.block_info();
    assert_eq!(elems % (be as u64), 0);
    (elems / (be as u64)) * (bb as u64)
}

fn align_up_u64(v: u64, align: u64) -> u64 {
    let mask = align - 1;
    (v + mask) & !mask
}

struct Sparse70BResult {
    tensor_data_start: u64,
    total_file_len: u64,
    total_payload_bytes: u64,
}

fn write_sparse_70b_gguf(
    path: &Path,
    include_128k_tokens: bool,
    overlap_output_bytes: u64,
) -> Sparse70BResult {
    let n_layers = 80u32;
    let hidden = 8192u64;
    let ffn = 28672u64;
    let kv_dim = 1024u64; // 8 kv_heads * 128 head_dim
    let vocab = 128_256u64;

    let mut kvs: Vec<(String, GgufValue)> = vec![
        (
            "general.architecture".into(),
            GgufValue::String("llama".into()),
        ),
        (
            "general.name".into(),
            GgufValue::String("Llama-3-70B-Synthetic-Sparse".into()),
        ),
        ("llama.block_count".into(), GgufValue::Uint32(n_layers)),
        (
            "llama.embedding_length".into(),
            GgufValue::Uint32(hidden as u32),
        ),
        (
            "llama.feed_forward_length".into(),
            GgufValue::Uint32(ffn as u32),
        ),
        ("llama.attention.head_count".into(), GgufValue::Uint32(64)),
        ("llama.attention.head_count_kv".into(), GgufValue::Uint32(8)),
        ("llama.attention.key_length".into(), GgufValue::Uint32(128)),
        ("llama.context_length".into(), GgufValue::Uint32(131_072)),
        ("llama.vocab_size".into(), GgufValue::Uint32(vocab as u32)),
    ];
    if include_128k_tokens {
        let tokens: Vec<GgufValue> = (0..vocab)
            .map(|i| GgufValue::String(format!("t{i}")))
            .collect();
        kvs.push(("tokenizer.ggml.tokens".into(), GgufValue::Array(tokens)));
    }

    let mut tensors: Vec<(String, Vec<u64>, GgmlType, u64)> = Vec::with_capacity(723);
    let mut cursor = 0u64;
    let mut push_tensor = |name: String, dims: Vec<u64>, ty: GgmlType, shift_back: u64| {
        let aligned = align_up_u64(cursor, DEFAULT_ALIGNMENT as u64);
        let offset = aligned.saturating_sub(shift_back);
        let sz = tensor_byte_len(&dims, ty);
        cursor = offset + sz;
        tensors.push((name, dims, ty, offset));
    };

    push_tensor(
        "token_embd.weight".into(),
        vec![hidden, vocab],
        GgmlType::Q4_K,
        0,
    );
    push_tensor("output_norm.weight".into(), vec![hidden], GgmlType::F32, 0);
    for l in 0..n_layers {
        let p = format!("blk.{l}");
        push_tensor(
            format!("{p}.attn_norm.weight"),
            vec![hidden],
            GgmlType::F32,
            0,
        );
        push_tensor(
            format!("{p}.attn_q.weight"),
            vec![hidden, hidden],
            GgmlType::Q4_K,
            0,
        );
        push_tensor(
            format!("{p}.attn_k.weight"),
            vec![hidden, kv_dim],
            GgmlType::Q4_K,
            0,
        );
        push_tensor(
            format!("{p}.attn_v.weight"),
            vec![hidden, kv_dim],
            GgmlType::Q6_K,
            0,
        );
        push_tensor(
            format!("{p}.attn_output.weight"),
            vec![hidden, hidden],
            GgmlType::Q4_K,
            0,
        );
        push_tensor(
            format!("{p}.ffn_norm.weight"),
            vec![hidden],
            GgmlType::F32,
            0,
        );
        push_tensor(
            format!("{p}.ffn_gate.weight"),
            vec![hidden, ffn],
            GgmlType::Q4_K,
            0,
        );
        push_tensor(
            format!("{p}.ffn_up.weight"),
            vec![hidden, ffn],
            GgmlType::Q4_K,
            0,
        );
        push_tensor(
            format!("{p}.ffn_down.weight"),
            vec![ffn, hidden],
            GgmlType::Q6_K,
            0,
        );
    }
    push_tensor(
        "output.weight".into(),
        vec![hidden, vocab],
        GgmlType::Q6_K,
        overlap_output_bytes,
    );

    let mut header = Vec::with_capacity(if include_128k_tokens {
        3 * 1024 * 1024
    } else {
        128 * 1024
    });
    header.extend_from_slice(&GGUF_MAGIC);
    header.extend_from_slice(&3u32.to_le_bytes());
    header.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    header.extend_from_slice(&(kvs.len() as u64).to_le_bytes());

    for (key, value) in &kvs {
        write_gguf_string(&mut header, key);
        header.extend_from_slice(&(value.value_type() as u32).to_le_bytes());
        write_gguf_value(&mut header, value);
    }
    for (name, dims, ty, offset) in &tensors {
        write_gguf_string(&mut header, name);
        header.extend_from_slice(&(dims.len() as u32).to_le_bytes());
        for &d in dims {
            header.extend_from_slice(&d.to_le_bytes());
        }
        header.extend_from_slice(&(*ty as u32).to_le_bytes());
        header.extend_from_slice(&offset.to_le_bytes());
    }

    let tensor_data_start = align_up_u64(header.len() as u64, DEFAULT_ALIGNMENT as u64);
    header.resize(tensor_data_start as usize, 0);

    let mut file = OpenOptions::new()
        .create(true)
        .truncate(true)
        .read(true)
        .write(true)
        .open(path)
        .unwrap();
    file.write_all(&header).unwrap();
    let total_file_len = tensor_data_start + cursor;
    file.set_len(total_file_len).unwrap();
    file.sync_all().unwrap();

    Sparse70BResult {
        tensor_data_start,
        total_file_len,
        total_payload_bytes: cursor,
    }
}

#[test]
fn sparse_70b_open_fit_verify_tui_truncation_and_overlap() {
    let dir = tempdir().unwrap();

    // 1. Timed sparse 70B fixture (723 tensors, 41.89 GiB logical size, no 128k string heap overhead).
    let path_fast = dir.path().join("llama70b_sparse.gguf");
    let info = write_sparse_70b_gguf(&path_fast, false, 0);
    assert!(info.total_file_len > 40 * 1024 * 1024 * 1024);
    assert_eq!(info.total_payload_bytes, 44_979_306_496);

    let fit_opts = FitOptions {
        ram_gb: Some(64.0),
        headroom_pct: Some(75.0),
        bandwidth_gbs: Some(400.0),
        batch_size: 1,
    };

    // Measure best of 3 runs so cold OS cache jitter doesn't cause spurious debug-mode flakes.
    let mut best_ms = u128::MAX;
    let mut last_report = None;
    for _ in 0..3 {
        let t0 = Instant::now();
        let gguf = GgufFile::open(&path_fast).unwrap();
        let report = fit::calculate_fit(&gguf, &fit_opts).unwrap();
        let elapsed_ms = t0.elapsed().as_millis();
        best_ms = best_ms.min(elapsed_ms);
        last_report = Some(report);
    }
    assert!(
        best_ms < 50,
        "70B GgufFile::open + fit::calculate_fit took {best_ms} ms (expected < 50 ms)"
    );

    let report = last_report.unwrap();
    assert_eq!(report.model.n_layers, 80);
    assert_eq!(report.model.n_embd, 8192);
    assert_eq!(report.model.n_heads, 64);
    assert_eq!(report.model.n_kv_heads, 8);
    assert_eq!(report.model.head_dim, 128);
    assert_eq!(report.model.vocab_size, 128_256);
    assert_eq!(report.model.total_params, 70_553_706_496);
    assert_eq!(report.model.weights_bytes, 44_979_306_496);

    let row_128k = report
        .matrix
        .iter()
        .find(|r| r.ctx_len == 131_072)
        .expect("128k row");
    let f16_128k = row_128k
        .entries
        .iter()
        .find(|e| e.kv_dtype == KvDtype::F16)
        .unwrap();
    assert_eq!(f16_128k.kv_cache_bytes, 42_949_672_960);
    assert_eq!(f16_128k.verdict, FitVerdict::Oom);

    let v_ok = verify_gguf(&path_fast, false).unwrap();
    assert!(v_ok.ok, "unexpected verify issues: {:?}", v_ok.issues);
    assert_eq!(v_ok.tensor_count, 723);
    assert_eq!(v_ok.total_tensor_bytes, 44_979_306_496);
    assert_eq!(v_ok.tensor_data_start, info.tensor_data_start);

    let gguf_fast = GgufFile::open(&path_fast).unwrap();
    let app_fast = App::from_gguf(&gguf_fast, Some("70b.gguf".into()), &fit_opts);
    assert_eq!(app_fast.tensors.len(), 723);
    assert_eq!(app_fast.layer_filters.len(), 82); // All, Globals, blk.0..blk.79
    assert_eq!(app_fast.total_params, 70_553_706_496);
    assert_eq!(app_fast.weights_bytes, 44_979_306_496);

    // 2. Second sparse 70B fixture with 128,256 `tokenizer.ggml.tokens` + 1-byte truncation + ~40 GiB overlap.
    let path_tok = dir.path().join("llama70b_128k_tokens.gguf");
    let info_tok = write_sparse_70b_gguf(&path_tok, true, 0);
    let gguf_tok = GgufFile::open(&path_tok).unwrap();
    let report_tok = fit::calculate_fit(&gguf_tok, &fit_opts).unwrap();
    assert_eq!(report_tok.model.vocab_size, 128_256);
    assert_eq!(report_tok.model.weights_bytes, 44_979_306_496);

    let app_tok = App::from_gguf(&gguf_tok, Some("70b_tok.gguf".into()), &fit_opts);
    assert_eq!(app_tok.tensors.len(), 723);
    assert_eq!(app_tok.layer_filters.len(), 82);
    let tok_kv = app_tok
        .kv_entries
        .iter()
        .find(|e| e.key == "tokenizer.ggml.tokens")
        .unwrap();
    assert!(tok_kv.is_expandable);
    assert!(tok_kv.summary.contains("128256 items"));
    assert!(tok_kv.expanded.contains("more items truncated"));
    drop(gguf_tok);

    // Truncate by 1 byte -> OutOfBounds on `output.weight`.
    let file = OpenOptions::new().write(true).open(&path_tok).unwrap();
    file.set_len(info_tok.total_file_len - 1).unwrap();
    file.sync_all().unwrap();
    drop(file);

    let v_trunc = verify_gguf(&path_tok, false).unwrap();
    assert!(!v_trunc.ok);
    assert!(v_trunc.issues.iter().any(|issue| matches!(
        issue,
        VerifyIssue::OutOfBounds { name, end, file_len, .. }
            if name == "output.weight" && *end == info_tok.total_file_len && *file_len == info_tok.total_file_len - 1
    )));

    // Overlap detection at ~40 GiB offset: shift `output.weight` back by 32 bytes into `blk.79.ffn_down.weight`.
    let path_overlap = dir.path().join("llama70b_overlap.gguf");
    let _ = write_sparse_70b_gguf(&path_overlap, false, 32);
    let v_overlap = verify_gguf(&path_overlap, false).unwrap();
    assert!(!v_overlap.ok);
    assert!(v_overlap.issues.iter().any(|issue| matches!(
        issue,
        VerifyIssue::Overlap { first, second, .. }
            if first == "blk.79.ffn_down.weight" && second == "output.weight"
    )));
}

// ============================================================================
// 4. Concurrency & Benchmark Audit
// ============================================================================

#[allow(clippy::too_many_arguments)]
fn build_wide_synthetic_model(
    arch: &str,
    quant: GgmlType,
    with_qkv_bias: bool,
    tied_output: bool,
    ctx_len: u32,
    n_embd: u64,
    ffn_dim: u64,
) -> Vec<u8> {
    let n_layers = 2u32;
    let n_heads = 4u32;
    let n_kv_heads = 2u32;
    let head_dim = n_embd / u64::from(n_heads);
    let kv_dim = head_dim * u64::from(n_kv_heads);

    let mut tokens = Vec::new();
    let mut scores = Vec::new();
    let mut types = Vec::new();
    if arch == "llama" {
        for (tok, tt) in [("<unk>", 2), ("<s>", 3), ("</s>", 3)] {
            tokens.push(GgufValue::String(tok.to_string()));
            scores.push(GgufValue::Float32(0.0));
            types.push(GgufValue::Int32(tt));
        }
        for piece in ["▁", "▁hello", "▁world", "a", "b", "c", "d", "e", "f", "g"] {
            tokens.push(GgufValue::String(piece.to_string()));
            scores.push(GgufValue::Float32(-1.0));
            types.push(GgufValue::Int32(1));
        }
        for i in tokens.len()..64 {
            tokens.push(GgufValue::String(format!("t{i}")));
            scores.push(GgufValue::Float32(-5.0));
            types.push(GgufValue::Int32(1));
        }
    } else {
        for b in 0u8..=255 {
            tokens.push(GgufValue::String(gpt2_byte_to_char(b).to_string()));
            types.push(GgufValue::Int32(1));
        }
        tokens.push(GgufValue::String("<|im_start|>".into()));
        types.push(GgufValue::Int32(3));
        tokens.push(GgufValue::String("<|endoftext|>".into()));
        types.push(GgufValue::Int32(3));
    }
    let vocab_size = tokens.len() as u64;

    let mut builder = SyntheticGgufBuilder::new()
        .add_kv("general.architecture", GgufValue::String(arch.to_string()))
        .add_kv("general.name", GgufValue::String(format!("wide-{arch}")))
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
        .add_kv(format!("{arch}.context_length"), GgufValue::Uint32(ctx_len))
        .add_kv(
            "tokenizer.ggml.model",
            GgufValue::String(if arch == "qwen2" { "gpt2" } else { "llama" }.into()),
        )
        .add_kv("tokenizer.ggml.tokens", GgufValue::Array(tokens))
        .add_kv("tokenizer.ggml.token_type", GgufValue::Array(types));

    if arch == "llama" {
        builder = builder
            .add_kv("tokenizer.ggml.scores", GgufValue::Array(scores))
            .add_kv("tokenizer.ggml.unknown_token_id", GgufValue::Uint32(0))
            .add_kv("tokenizer.ggml.bos_token_id", GgufValue::Uint32(1))
            .add_kv("tokenizer.ggml.eos_token_id", GgufValue::Uint32(2))
            .add_kv("tokenizer.ggml.add_bos_token", GgufValue::Bool(true));
    } else {
        builder = builder
            .add_kv("tokenizer.ggml.pre", GgufValue::String("qwen2".into()))
            .add_kv("tokenizer.ggml.merges", GgufValue::Array(vec![]))
            .add_kv(
                "tokenizer.ggml.bos_token_id",
                GgufValue::Uint32((vocab_size - 2) as u32),
            )
            .add_kv(
                "tokenizer.ggml.eos_token_id",
                GgufValue::Uint32((vocab_size - 1) as u32),
            )
            .add_kv("tokenizer.ggml.add_bos_token", GgufValue::Bool(false));
    }

    let mut seed = 77u64;
    let mut next_weights = |len: usize, scale: f32| {
        seed += 1;
        deterministic_weights(len, seed, scale)
    };

    let embd = next_weights((n_embd * vocab_size) as usize, 0.08);
    builder = builder.add_tensor_raw(
        "token_embd.weight",
        vec![n_embd, vocab_size],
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
        let mut out_w = next_weights((n_embd * vocab_size) as usize, 0.08);
        // Suppress EOS so greedy decoding always runs full --max-tokens.
        let eos_idx = if arch == "llama" {
            2
        } else {
            (vocab_size - 1) as usize
        };
        let eos_start = eos_idx * n_embd as usize;
        out_w[eos_start..eos_start + n_embd as usize].fill(-5.0);
        builder = builder.add_tensor_raw(
            "output.weight",
            vec![n_embd, vocab_size],
            quant,
            encode_tensor(&out_w, quant),
        );
    }

    for layer in 0..n_layers {
        let p = format!("blk.{layer}");
        let wq = next_weights((n_embd * n_embd) as usize, 0.05);
        let wk = next_weights((n_embd * kv_dim) as usize, 0.05);
        let wv = next_weights((n_embd * kv_dim) as usize, 0.05);
        let wo = next_weights((n_embd * n_embd) as usize, 0.05);
        builder = builder
            .add_tensor_raw(
                format!("{p}.attn_norm.weight"),
                vec![n_embd],
                GgmlType::F32,
                encode_f32(&out_norm),
            )
            .add_tensor_raw(
                format!("{p}.attn_q.weight"),
                vec![n_embd, n_embd],
                quant,
                encode_tensor(&wq, quant),
            )
            .add_tensor_raw(
                format!("{p}.attn_k.weight"),
                vec![n_embd, kv_dim],
                quant,
                encode_tensor(&wk, quant),
            )
            .add_tensor_raw(
                format!("{p}.attn_v.weight"),
                vec![n_embd, kv_dim],
                quant,
                encode_tensor(&wv, quant),
            )
            .add_tensor_raw(
                format!("{p}.attn_output.weight"),
                vec![n_embd, n_embd],
                quant,
                encode_tensor(&wo, quant),
            );
        if with_qkv_bias {
            let bq = next_weights(n_embd as usize, 0.02);
            let bk = next_weights(kv_dim as usize, 0.02);
            let bv = next_weights(kv_dim as usize, 0.02);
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
        let w_gate = next_weights((n_embd * ffn_dim) as usize, 0.05);
        let w_up = next_weights((n_embd * ffn_dim) as usize, 0.05);
        let w_down = next_weights((ffn_dim * n_embd) as usize, 0.05);
        builder = builder
            .add_tensor_raw(
                format!("{p}.ffn_norm.weight"),
                vec![n_embd],
                GgmlType::F32,
                encode_f32(&out_norm),
            )
            .add_tensor_raw(
                format!("{p}.ffn_gate.weight"),
                vec![n_embd, ffn_dim],
                quant,
                encode_tensor(&w_gate, quant),
            )
            .add_tensor_raw(
                format!("{p}.ffn_up.weight"),
                vec![n_embd, ffn_dim],
                quant,
                encode_tensor(&w_up, quant),
            )
            .add_tensor_raw(
                format!("{p}.ffn_down.weight"),
                vec![ffn_dim, n_embd],
                quant,
                encode_tensor(&w_down, quant),
            );
    }

    builder.build_bytes()
}

fn forward_3_tokens_logits(gguf: &GgufFile, threads: usize) -> Vec<f32> {
    let model = LlamaModel::from_gguf(gguf).unwrap();
    let mut kv = model.new_kv_cache(16).unwrap();
    let mut scratch = model.new_scratch(16).unwrap();
    ops::with_threads(Some(threads), || {
        let mut last = Vec::new();
        for (pos, tok) in [1usize, 3, 4].into_iter().enumerate() {
            last = model
                .forward(tok, pos, &mut kv, &mut scratch)
                .unwrap()
                .to_vec();
        }
        last
    })
    .unwrap()
}

#[test]
fn forward_and_cli_run_bit_identical_across_threads_1_2_4_8() {
    // 1. In-process LlamaModel::forward parity across all 5 quants + Qwen2 GQA with QKV biases.
    let configs = [
        ("llama", GgmlType::F32, false, false),
        ("llama", GgmlType::F16, false, false),
        ("llama", GgmlType::Q8_0, false, false),
        ("llama", GgmlType::Q4_0, false, false),
        ("llama", GgmlType::Q4_K, false, false),
        ("qwen2", GgmlType::Q8_0, true, false),
    ];
    for (arch, quant, qkv_bias, tied) in configs {
        let bytes = build_wide_synthetic_model(arch, quant, qkv_bias, tied, 32, 256, 512);
        let gguf = GgufFile::from_bytes(bytes).unwrap();
        let ref_logits = forward_3_tokens_logits(&gguf, 1);
        assert!(ref_logits.iter().all(|x| x.is_finite()));

        for threads in [2usize, 4, 8] {
            let par_logits = forward_3_tokens_logits(&gguf, threads);
            assert_eq!(par_logits.len(), ref_logits.len());
            for (i, (&a, &b)) in ref_logits.iter().zip(par_logits.iter()).enumerate() {
                assert!(
                    (a - b).abs() < 1e-4,
                    "{arch}/{quant} threads={threads} logit[{i}] diff: {a} vs {b}"
                );
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "{arch}/{quant} threads={threads} logit[{i}] not bit-exact"
                );
            }
        }
    }

    // 2. CLI `ggufkit run --temp 0.0 --seed 42 --threads {1,2,4,8}` identical outputs.
    let dir = tempdir().unwrap();
    let llama_path = dir.path().join("wide_llama_q8.gguf");
    fs::write(
        &llama_path,
        build_wide_synthetic_model("llama", GgmlType::Q8_0, false, false, 64, 256, 512),
    )
    .unwrap();
    let qwen_path = dir.path().join("wide_qwen2_q8.gguf");
    fs::write(
        &qwen_path,
        build_wide_synthetic_model("qwen2", GgmlType::Q8_0, true, false, 64, 256, 512),
    )
    .unwrap();

    for path in [&llama_path, &qwen_path] {
        let mut baseline_stdout: Option<Vec<u8>> = None;
        for threads in ["1", "2", "4", "8"] {
            let out = Command::new(ggufkit_bin())
                .args([
                    "run",
                    path.to_str().unwrap(),
                    "--prompt",
                    "hello",
                    "--max-tokens",
                    "6",
                    "--temp",
                    "0.0",
                    "--seed",
                    "42",
                    "--threads",
                    threads,
                ])
                .output()
                .expect("cli run should execute");
            assert!(
                out.status.success(),
                "threads={threads} stderr: {}",
                String::from_utf8_lossy(&out.stderr)
            );
            assert!(String::from_utf8(out.stdout.clone()).is_ok());
            if let Some(ref base) = baseline_stdout {
                assert_eq!(
                    &out.stdout,
                    base,
                    "CLI output differed at --threads {threads} for {}",
                    path.display()
                );
            } else {
                baseline_stdout = Some(out.stdout);
            }
        }
    }
}

#[test]
fn concurrent_os_threads_share_arc_gguf_and_nested_pool_isolation() {
    // 1. Nested ops::with_threads(Some(1)) inside ops::with_threads(Some(4)).
    let (outer_before, inner, outer_after) = ops::with_threads(Some(4), || {
        let before = rayon::current_num_threads();
        let inner = ops::with_threads(Some(1), rayon::current_num_threads).unwrap();
        let after = rayon::current_num_threads();
        (before, inner, after)
    })
    .unwrap();
    assert_eq!(outer_before, 4);
    assert_eq!(inner, 1);
    assert_eq!(outer_after, 4);

    // 2. 8 concurrent OS threads sharing Arc<GgufFile> running forward + execute_run.
    let gguf = Arc::new(
        GgufFile::from_bytes(build_wide_synthetic_model(
            "llama",
            GgmlType::Q8_0,
            false,
            false,
            32,
            256,
            512,
        ))
        .unwrap(),
    );

    let expected_logits = forward_3_tokens_logits(&gguf, 1);
    let mut expected_run_out = Vec::new();
    let expected_stats = execute_run(
        &gguf,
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
            threads: Some(1),
        },
        &std::sync::atomic::AtomicBool::new(false),
        &mut expected_run_out,
        &mut Vec::new(),
    )
    .unwrap();

    let barrier = Arc::new(Barrier::new(8));
    let mut handles = Vec::with_capacity(8);
    for tid in 0..8usize {
        let shared = Arc::clone(&gguf);
        let b = Arc::clone(&barrier);
        let thread_cnt = [1, 2, 4, 8][tid % 4];
        handles.push(thread::spawn(move || {
            b.wait();
            let logits = forward_3_tokens_logits(&shared, thread_cnt);
            let mut out = Vec::new();
            let mut err = Vec::new();
            let stats = execute_run(
                &shared,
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
                    threads: Some(thread_cnt),
                },
                &std::sync::atomic::AtomicBool::new(false),
                &mut out,
                &mut err,
            )
            .unwrap();
            (logits, out, stats)
        }));
    }

    for (tid, h) in handles.into_iter().enumerate() {
        let (logits, out, stats) = h.join().expect("worker thread must not panic");
        assert_eq!(logits.len(), expected_logits.len());
        for (i, (&a, &b)) in logits.iter().zip(expected_logits.iter()).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "worker {tid} logit[{i}] mismatch");
        }
        assert_eq!(
            out, expected_run_out,
            "worker {tid} execute_run stdout mismatch"
        );
        assert_eq!(stats.generated_tokens, expected_stats.generated_tokens);
        assert_eq!(stats.stop_reason, expected_stats.stop_reason);
    }
}

#[test]
fn bench_cli_and_execute_bench_threads_and_ctx_len_1() {
    let dir = tempdir().unwrap();
    let wide_path = dir.path().join("wide_bench.gguf");
    fs::write(
        &wide_path,
        build_wide_synthetic_model("llama", GgmlType::Q8_0, false, false, 64, 256, 512),
    )
    .unwrap();

    // 1. CLI `ggufkit bench --threads 1,2,4`
    let cli_out = Command::new(ggufkit_bin())
        .args([
            "bench",
            wide_path.to_str().unwrap(),
            "--tokens",
            "4",
            "--threads",
            "1,2,4",
        ])
        .output()
        .expect("ggufkit bench should execute");
    assert!(
        cli_out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&cli_out.stderr)
    );
    let cli_stdout = String::from_utf8(cli_out.stdout).unwrap();
    assert!(cli_stdout.contains("MATVEC (GB/s)"));
    assert!(cli_stdout.contains("\n1 "));
    assert!(cli_stdout.contains("\n2 "));
    assert!(cli_stdout.contains("\n4 "));

    // 2. Direct `execute_bench` verifying finite metrics across 1, 2, 4 threads.
    let gguf = GgufFile::open(&wide_path).unwrap();
    let mut bench_buf = Vec::new();
    let report = execute_bench(
        &gguf,
        &BenchOptions {
            tokens: 4,
            threads: vec![1, 2, 4],
        },
        &mut bench_buf,
    )
    .unwrap();
    assert_eq!(report.results.len(), 3);
    for (idx, expected_t) in [1usize, 2, 4].into_iter().enumerate() {
        let r = &report.results[idx];
        assert_eq!(r.threads, expected_t);
        assert!(r.matvec_calls_per_sec.is_finite() && r.matvec_calls_per_sec > 0.0);
        assert!(r.matvec_gb_s.is_finite() && r.matvec_gb_s > 0.0);
        assert!(r.prefill_tok_s.is_finite() && r.prefill_tok_s > 0.0);
        assert!(r.decode_tok_s.is_finite() && r.decode_tok_s > 0.0);
    }

    // 3. `context_length = 1` edge case: prefill = 1, decode = 0, decode_tok_s = 0.0, all finite.
    let ctx1_gguf = GgufFile::from_bytes(build_wide_synthetic_model(
        "llama",
        GgmlType::Q8_0,
        false,
        false,
        1,
        128,
        256,
    ))
    .unwrap();
    let mut ctx1_buf = Vec::new();
    let ctx1_report = execute_bench(
        &ctx1_gguf,
        &BenchOptions {
            tokens: 8,
            threads: vec![1, 2],
        },
        &mut ctx1_buf,
    )
    .unwrap();
    assert_eq!(ctx1_report.results.len(), 2);
    for r in &ctx1_report.results {
        assert_eq!(r.prefill_tokens, 1);
        assert_eq!(r.decode_tokens, 0);
        assert_eq!(r.decode_tok_s, 0.0);
        assert!(r.matvec_calls_per_sec.is_finite() && r.matvec_calls_per_sec >= 0.0);
        assert!(r.matvec_gb_s.is_finite() && r.matvec_gb_s >= 0.0);
        assert!(r.prefill_tok_s.is_finite() && r.prefill_tok_s >= 0.0);
    }
}
