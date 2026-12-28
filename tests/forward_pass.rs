mod common;

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::collections::HashSet;
use std::fs;
use std::hint::black_box;

use common::{
    build_tiny_llama_gguf, build_tiny_qwen2_gguf, deterministic_weights, encode_f16, encode_f32,
    encode_tensor, SyntheticGgufBuilder,
};
use ggufkit::fit::{calculate_fit, FitOptions, FitVerdict};
use ggufkit::gguf::{GgmlType, GgufFile, GgufValue};
use ggufkit::model::{KvCache, LlamaModel, ModelArchitecture, ModelConfig, ScratchBuffers};
use ggufkit::ops::RopeMode;
use ggufkit::sampler::{apply_repeat_penalty, argmax_greedy, Sampler, SamplerConfig};
use ggufkit::verify::{verify_gguf, VerifyIssue};
use ggufkit::GgufError;
use half::f16;
use tempfile::tempdir;

// ---------------------------------------------------------------------------
// Thread-local counting GlobalAlloc to prove zero heap allocations on hot paths
// ---------------------------------------------------------------------------

thread_local! {
    static COUNT_ALLOCS: Cell<bool> = const { Cell::new(false) };
    static ALLOC_CALLS: Cell<usize> = const { Cell::new(0) };
}

struct CountingAlloc;

#[global_allocator]
static GLOBAL_ALLOC: CountingAlloc = CountingAlloc;

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        COUNT_ALLOCS.with(|enabled| {
            if enabled.get() {
                ALLOC_CALLS.with(|n| n.set(n.get() + 1));
            }
        });
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        COUNT_ALLOCS.with(|enabled| {
            if enabled.get() {
                ALLOC_CALLS.with(|n| n.set(n.get() + 1));
            }
        });
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        COUNT_ALLOCS.with(|enabled| {
            if enabled.get() {
                ALLOC_CALLS.with(|n| n.set(n.get() + 1));
            }
        });
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

fn measure_allocs<F: FnOnce() -> R, R>(f: F) -> (usize, R) {
    struct ResetGuard;
    impl Drop for ResetGuard {
        fn drop(&mut self) {
            COUNT_ALLOCS.with(|enabled| enabled.set(false));
        }
    }
    ALLOC_CALLS.with(|n| n.set(0));
    COUNT_ALLOCS.with(|enabled| enabled.set(true));
    let _guard = ResetGuard;
    let out = f();
    let count = ALLOC_CALLS.with(Cell::get);
    (count, out)
}

// ---------------------------------------------------------------------------
// Standalone naive f64 reference transformer (no KV-cache, independent of crate ops/quant)
// ---------------------------------------------------------------------------

fn ref_get_scale_min_k4(j: usize, scales: &[u8]) -> (u8, u8) {
    if j < 4 {
        (scales[j] & 63, scales[j + 4] & 63)
    } else {
        let sc = (scales[j + 4] & 0x0F) | ((scales[j - 4] >> 6) << 4);
        let m = (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4);
        (sc, m)
    }
}

fn ref_dequantize_to_f64(gguf: &GgufFile, name: &str) -> (Vec<u64>, Vec<f64>) {
    let info = gguf
        .tensor_by_name(name)
        .unwrap_or_else(|| panic!("missing tensor {name}"));
    let raw = gguf.tensor_data(info).expect("valid tensor bytes");
    let total_elems = info.num_elements().unwrap() as usize;
    let mut out = vec![0.0_f64; total_elems];

    match info.ggml_type {
        GgmlType::F32 => {
            for (i, chunk) in raw.as_chunks::<4>().0.iter().enumerate() {
                out[i] = f64::from(f32::from_le_bytes(*chunk));
            }
        }
        GgmlType::F16 => {
            for (i, chunk) in raw.as_chunks::<2>().0.iter().enumerate() {
                out[i] = f64::from(f16::from_le_bytes(*chunk).to_f32());
            }
        }
        GgmlType::Q8_0 => {
            for (b, block) in raw.as_chunks::<34>().0.iter().enumerate() {
                let d = f64::from(f16::from_le_bytes([block[0], block[1]]).to_f32());
                for i in 0..32 {
                    out[b * 32 + i] = d * f64::from(block[2 + i] as i8);
                }
            }
        }
        GgmlType::Q4_0 => {
            for (b, block) in raw.as_chunks::<18>().0.iter().enumerate() {
                let d = f64::from(f16::from_le_bytes([block[0], block[1]]).to_f32());
                let qs = &block[2..18];
                for i in 0..16 {
                    let q0 = ((qs[i] & 0x0F) as i32 - 8) as f64;
                    let q1 = ((qs[i] >> 4) as i32 - 8) as f64;
                    out[b * 32 + i] = d * q0;
                    out[b * 32 + i + 16] = d * q1;
                }
            }
        }
        GgmlType::Q4_K => {
            for (b, block) in raw.as_chunks::<144>().0.iter().enumerate() {
                let d = f64::from(f16::from_le_bytes([block[0], block[1]]).to_f32());
                let dmin = f64::from(f16::from_le_bytes([block[2], block[3]]).to_f32());
                let scales = &block[4..16];
                let qs = &block[16..144];
                for chunk in 0..4 {
                    let (sc1, m1) = ref_get_scale_min_k4(2 * chunk, scales);
                    let (sc2, m2) = ref_get_scale_min_k4(2 * chunk + 1, scales);
                    let d1 = d * f64::from(sc1);
                    let min1 = dmin * f64::from(m1);
                    let d2 = d * f64::from(sc2);
                    let min2 = dmin * f64::from(m2);
                    let q = &qs[chunk * 32..(chunk + 1) * 32];
                    for l in 0..32 {
                        out[b * 256 + chunk * 64 + l] = d1 * f64::from(q[l] & 0x0F) - min1;
                        out[b * 256 + chunk * 64 + 32 + l] = d2 * f64::from(q[l] >> 4) - min2;
                    }
                }
            }
        }
        other => panic!("unsupported quant in f64 reference: {other}"),
    }

    (info.dims.clone(), out)
}

fn ref_matvec_f64(weights: &[f64], ne0: usize, ne1: usize, x: &[f64]) -> Vec<f64> {
    assert_eq!(x.len(), ne0);
    assert_eq!(weights.len(), ne0 * ne1);
    let mut out = vec![0.0_f64; ne1];
    for (row, dst) in out.iter_mut().enumerate() {
        let mut sum = 0.0_f64;
        let base = row * ne0;
        for col in 0..ne0 {
            sum += weights[base + col] * x[col];
        }
        *dst = sum;
    }
    out
}

fn ref_rmsnorm_f64(x: &[f64], weight: &[f64], eps: f64) -> Vec<f64> {
    let mean_sq = x.iter().map(|v| v * v).sum::<f64>() / (x.len() as f64);
    let inv_rms = 1.0_f64 / (mean_sq + eps).sqrt();
    x.iter()
        .zip(weight.iter())
        .map(|(&xv, &wv)| xv * inv_rms * wv)
        .collect()
}

fn ref_rope_f64(vec: &mut [f64], pos: usize, head_dim: usize, freq_base: f64, mode: RopeMode) {
    let half_dim = head_dim / 2;
    for head in vec.chunks_exact_mut(head_dim) {
        for i in 0..half_dim {
            let angle = (pos as f64) * freq_base.powf(-2.0 * (i as f64) / (head_dim as f64));
            let (s, c) = angle.sin_cos();
            let (i0, i1) = match mode {
                RopeMode::Interleaved => (2 * i, 2 * i + 1),
                RopeMode::HalfSplit => (i, i + half_dim),
            };
            let x0 = head[i0];
            let x1 = head[i1];
            head[i0] = x0 * c - x1 * s;
            head[i1] = x0 * s + x1 * c;
        }
    }
}

fn ref_softmax_f64(xs: &[f64]) -> Vec<f64> {
    let max = xs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let exps: Vec<f64> = xs.iter().map(|&v| (v - max).exp()).collect();
    let sum: f64 = exps.iter().sum();
    exps.into_iter().map(|e| e / sum).collect()
}

/// Full-sequence naive `f64` reference forward pass without KV-cache.
///
/// Recomputes full causal attention matrices from scratch for every layer and position,
/// returning `logits[pos][vocab]` for every position `pos in 0..tokens.len()`.
fn reference_forward_f64(
    gguf: &GgufFile,
    tokens: &[usize],
    rope_mode_override: Option<RopeMode>,
) -> Vec<Vec<f64>> {
    let cfg = ModelConfig::from_gguf(gguf).expect("valid config");
    let rope_mode = rope_mode_override.unwrap_or(cfg.rope_mode);
    let n_embd = cfg.n_embd;
    let q_dim = cfg.q_dim();
    let kv_dim = cfg.kv_dim();
    let ffn_dim = cfg.ffn_dim;
    let n_heads = cfg.n_heads;
    let head_dim = cfg.head_dim;
    let kv_group_size = cfg.kv_group_size();
    let eps = f64::from(cfg.rms_norm_eps);
    let freq_base = f64::from(cfg.rope_freq_base);
    let seq_len = tokens.len();

    let (_, token_embd) = ref_dequantize_to_f64(gguf, "token_embd.weight");
    let (_, output_norm) = ref_dequantize_to_f64(gguf, "output_norm.weight");
    let output_weight = if gguf.tensor_by_name("output.weight").is_some() {
        ref_dequantize_to_f64(gguf, "output.weight").1
    } else {
        token_embd.clone()
    };

    // Initial hidden states H[t] = token_embd[tokens[t]].
    let mut hidden: Vec<Vec<f64>> = tokens
        .iter()
        .map(|&tok| token_embd[tok * n_embd..(tok + 1) * n_embd].to_vec())
        .collect();

    for layer in 0..cfg.n_layers {
        let prefix = format!("blk.{layer}");
        let (_, attn_norm) = ref_dequantize_to_f64(gguf, &format!("{prefix}.attn_norm.weight"));
        let (_, wq) = ref_dequantize_to_f64(gguf, &format!("{prefix}.attn_q.weight"));
        let (_, wk) = ref_dequantize_to_f64(gguf, &format!("{prefix}.attn_k.weight"));
        let (_, wv) = ref_dequantize_to_f64(gguf, &format!("{prefix}.attn_v.weight"));
        let (_, wo) = ref_dequantize_to_f64(gguf, &format!("{prefix}.attn_output.weight"));
        let bq = gguf
            .tensor_by_name(&format!("{prefix}.attn_q.bias"))
            .map(|_| ref_dequantize_to_f64(gguf, &format!("{prefix}.attn_q.bias")).1);
        let bk = gguf
            .tensor_by_name(&format!("{prefix}.attn_k.bias"))
            .map(|_| ref_dequantize_to_f64(gguf, &format!("{prefix}.attn_k.bias")).1);
        let bv = gguf
            .tensor_by_name(&format!("{prefix}.attn_v.bias"))
            .map(|_| ref_dequantize_to_f64(gguf, &format!("{prefix}.attn_v.bias")).1);

        let (_, ffn_norm) = ref_dequantize_to_f64(gguf, &format!("{prefix}.ffn_norm.weight"));
        let (_, w_gate) = ref_dequantize_to_f64(gguf, &format!("{prefix}.ffn_gate.weight"));
        let (_, w_up) = ref_dequantize_to_f64(gguf, &format!("{prefix}.ffn_up.weight"));
        let (_, w_down) = ref_dequantize_to_f64(gguf, &format!("{prefix}.ffn_down.weight"));

        // Project Q, K, V across the entire sequence without any KV-cache.
        let mut qs = Vec::with_capacity(seq_len);
        let mut ks = Vec::with_capacity(seq_len);
        let mut vs = Vec::with_capacity(seq_len);
        for (pos, h_vec) in hidden.iter().enumerate() {
            let normed = ref_rmsnorm_f64(h_vec, &attn_norm, eps);
            let mut q = ref_matvec_f64(&wq, n_embd, q_dim, &normed);
            let mut k = ref_matvec_f64(&wk, n_embd, kv_dim, &normed);
            let mut v = ref_matvec_f64(&wv, n_embd, kv_dim, &normed);
            if let Some(ref bias) = bq {
                for (dst, &b) in q.iter_mut().zip(bias.iter()) {
                    *dst += b;
                }
            }
            if let Some(ref bias) = bk {
                for (dst, &b) in k.iter_mut().zip(bias.iter()) {
                    *dst += b;
                }
            }
            if let Some(ref bias) = bv {
                for (dst, &b) in v.iter_mut().zip(bias.iter()) {
                    *dst += b;
                }
            }
            ref_rope_f64(&mut q, pos, head_dim, freq_base, rope_mode);
            ref_rope_f64(&mut k, pos, head_dim, freq_base, rope_mode);
            qs.push(q);
            ks.push(k);
            vs.push(v);
        }

        // Full causal GQA attention recomputed from scratch for every query position `t`.
        let scale = 1.0_f64 / (head_dim as f64).sqrt();
        for t in 0..seq_len {
            let mut attn_concat = vec![0.0_f64; q_dim];
            for h in 0..n_heads {
                let kv_h = h / kv_group_size;
                let q_h = &qs[t][h * head_dim..(h + 1) * head_dim];
                let mut scores = Vec::with_capacity(t + 1);
                for k_vec in &ks[..=t] {
                    let k_h = &k_vec[kv_h * head_dim..(kv_h + 1) * head_dim];
                    let dot: f64 = q_h.iter().zip(k_h.iter()).map(|(&a, &b)| a * b).sum();
                    scores.push(dot * scale);
                }
                let probs = ref_softmax_f64(&scores);
                let out_h = &mut attn_concat[h * head_dim..(h + 1) * head_dim];
                for (s, &p) in probs.iter().enumerate() {
                    let v_h = &vs[s][kv_h * head_dim..(kv_h + 1) * head_dim];
                    for d in 0..head_dim {
                        out_h[d] += p * v_h[d];
                    }
                }
            }

            // Attention output projection + residual.
            let proj = ref_matvec_f64(&wo, q_dim, n_embd, &attn_concat);
            for d in 0..n_embd {
                hidden[t][d] += proj[d];
            }

            // Pre-FFN RMSNorm + SwiGLU FFN + residual.
            let ffn_in = ref_rmsnorm_f64(&hidden[t], &ffn_norm, eps);
            let gate = ref_matvec_f64(&w_gate, n_embd, ffn_dim, &ffn_in);
            let up = ref_matvec_f64(&w_up, n_embd, ffn_dim, &ffn_in);
            let swiglu: Vec<f64> = gate
                .iter()
                .zip(up.iter())
                .map(|(&g, &u)| (g / (1.0_f64 + (-g).exp())) * u)
                .collect();
            let ffn_out = ref_matvec_f64(&w_down, ffn_dim, n_embd, &swiglu);
            for d in 0..n_embd {
                hidden[t][d] += ffn_out[d];
            }
        }
    }

    // Final RMSNorm + LM head for every position.
    hidden
        .iter()
        .map(|h_vec| {
            let normed = ref_rmsnorm_f64(h_vec, &output_norm, eps);
            ref_matvec_f64(&output_weight, n_embd, cfg.vocab_size, &normed)
        })
        .collect()
}

fn max_abs_diff(actual: &[f32], reference: &[f64]) -> f64 {
    assert_eq!(actual.len(), reference.len());
    actual
        .iter()
        .zip(reference.iter())
        .map(|(&a, &r)| (f64::from(a) - r).abs())
        .fold(0.0_f64, f64::max)
}

/// Builds a rich custom 2-layer Qwen2 fixture exercising non-unit F16/F32 norm weights,
/// custom `rope.freq_base`, `rms_norm_eps = 1e-6`, explicit `attention.key_length` with
/// `q_dim != n_embd`, GQA (`n_heads=4, n_kv_heads=2`), QKV biases, and tied `output.weight`.
fn build_rich_qwen2_fixture(quant: GgmlType, key_length: Option<u32>, with_bias: bool) -> Vec<u8> {
    let n_embd: u64 = 64;
    let n_layers: u32 = 2;
    let n_heads: u32 = 4;
    let n_kv_heads: u32 = 2;
    let head_dim: u64 = key_length
        .map(u64::from)
        .unwrap_or(n_embd / u64::from(n_heads));
    let q_dim: u64 = head_dim * u64::from(n_heads);
    let kv_dim: u64 = head_dim * u64::from(n_kv_heads);
    let ffn_dim: u64 = 128;
    let vocab_size: u64 = 32;

    let mut builder = SyntheticGgufBuilder::new()
        .add_kv("general.architecture", GgufValue::String("qwen2".into()))
        .add_kv("general.name", GgufValue::String("rich-qwen2-test".into()))
        .add_kv("qwen2.block_count", GgufValue::Uint32(n_layers))
        .add_kv("qwen2.embedding_length", GgufValue::Uint32(n_embd as u32))
        .add_kv(
            "qwen2.feed_forward_length",
            GgufValue::Uint32(ffn_dim as u32),
        )
        .add_kv("qwen2.attention.head_count", GgufValue::Uint32(n_heads))
        .add_kv(
            "qwen2.attention.head_count_kv",
            GgufValue::Uint32(n_kv_heads),
        )
        .add_kv(
            "qwen2.attention.layer_norm_rms_epsilon",
            GgufValue::Float32(1e-6),
        )
        .add_kv("qwen2.rope.freq_base", GgufValue::Float32(1_000_000.0))
        .add_kv("qwen2.context_length", GgufValue::Uint32(128));

    if let Some(kl) = key_length {
        builder = builder.add_kv("qwen2.attention.key_length", GgufValue::Uint32(kl));
    }

    let mut seed = 100u64;
    let next_w = |seed: &mut u64, len: usize, scale: f32| {
        *seed += 1;
        deterministic_weights(len, *seed, scale)
    };
    let next_norm = |seed: &mut u64, len: usize| -> Vec<f32> {
        *seed += 1;
        deterministic_weights(len, *seed, 0.35)
            .into_iter()
            .map(|v| 1.0 + v)
            .collect()
    };

    let embd = next_w(&mut seed, (n_embd * vocab_size) as usize, 0.12);
    let out_norm = next_norm(&mut seed, n_embd as usize);
    builder = builder
        .add_tensor_raw(
            "token_embd.weight",
            vec![n_embd, vocab_size],
            quant,
            encode_tensor(&embd, quant),
        )
        .add_tensor_raw(
            "output_norm.weight",
            vec![n_embd],
            GgmlType::F16, // Exercise F16 1D norm weight dequantization at load time
            encode_f16(&out_norm),
        );

    for layer in 0..n_layers {
        let p = format!("blk.{layer}");
        let attn_norm = next_norm(&mut seed, n_embd as usize);
        let ffn_norm = next_norm(&mut seed, n_embd as usize);
        let wq = next_w(&mut seed, (n_embd * q_dim) as usize, 0.10);
        let wk = next_w(&mut seed, (n_embd * kv_dim) as usize, 0.10);
        let wv = next_w(&mut seed, (n_embd * kv_dim) as usize, 0.10);
        let wo = next_w(&mut seed, (q_dim * n_embd) as usize, 0.10);
        let w_gate = next_w(&mut seed, (n_embd * ffn_dim) as usize, 0.10);
        let w_up = next_w(&mut seed, (n_embd * ffn_dim) as usize, 0.10);
        let w_down = next_w(&mut seed, (ffn_dim * n_embd) as usize, 0.10);

        builder = builder
            .add_tensor_raw(
                format!("{p}.attn_norm.weight"),
                vec![n_embd],
                GgmlType::F32,
                encode_f32(&attn_norm),
            )
            .add_tensor_raw(
                format!("{p}.attn_q.weight"),
                vec![n_embd, q_dim],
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
                vec![q_dim, n_embd],
                quant,
                encode_tensor(&wo, quant),
            )
            .add_tensor_raw(
                format!("{p}.ffn_norm.weight"),
                vec![n_embd],
                GgmlType::F16,
                encode_f16(&ffn_norm),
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

        if with_bias {
            let bq = next_w(&mut seed, q_dim as usize, 0.08);
            let bk = next_w(&mut seed, kv_dim as usize, 0.08);
            let bv = next_w(&mut seed, kv_dim as usize, 0.08);
            builder = builder
                .add_tensor_raw(
                    format!("{p}.attn_q.bias"),
                    vec![q_dim],
                    GgmlType::F32,
                    encode_f32(&bq),
                )
                .add_tensor_raw(
                    format!("{p}.attn_k.bias"),
                    vec![kv_dim],
                    GgmlType::F16,
                    encode_f16(&bk),
                )
                .add_tensor_raw(
                    format!("{p}.attn_v.bias"),
                    vec![kv_dim],
                    GgmlType::F32,
                    encode_f32(&bv),
                );
        }
    }

    builder.build_bytes()
}

// ---------------------------------------------------------------------------
// Test 1: 2-layer synthetic Llama across F32, F16, Q8_0, Q4_0, Q4_K vs f64 reference
// ---------------------------------------------------------------------------

#[test]
fn llama_2layer_kv_cache_matches_f64_reference_across_all_quant_formats() {
    let dir = tempdir().unwrap();
    let prompt = [0usize, 2, 3, 4, 5, 6, 7, 12, 15, 29];
    assert_eq!(prompt.len(), 10);

    for quant in [
        GgmlType::F32,
        GgmlType::F16,
        GgmlType::Q8_0,
        GgmlType::Q4_0,
        GgmlType::Q4_K,
    ] {
        for tied in [false, true] {
            let bytes = build_tiny_llama_gguf(quant, tied);
            let path = dir.path().join(format!("llama_{quant}_{tied}.gguf"));
            fs::write(&path, bytes).unwrap();
            let gguf = GgufFile::open(&path).expect("mmap llama gguf should open");

            let model = LlamaModel::from_gguf(&gguf).expect("llama model should load");
            assert_eq!(model.config().architecture, ModelArchitecture::Llama);
            assert_eq!(model.config().rope_mode, RopeMode::Interleaved);
            assert_eq!(model.has_tied_output(), tied);

            let ref_logits = reference_forward_f64(&gguf, &prompt, None);
            assert_eq!(ref_logits.len(), prompt.len());

            let mut kv = model.new_kv_cache(32).unwrap();
            let mut scratch = model.new_scratch(32).unwrap();

            let mut first_run_final = Vec::new();
            for (pos, &tok) in prompt.iter().enumerate() {
                let logits = model
                    .forward(tok, pos, &mut kv, &mut scratch)
                    .expect("forward pass should succeed");
                let err = max_abs_diff(logits, &ref_logits[pos]);
                assert!(
                    err < 1e-4,
                    "Llama ({quant}, tied={tied}) pos={pos}: max abs diff {err:.3e} >= 1e-4"
                );
                if pos == prompt.len() - 1 {
                    first_run_final = logits.to_vec();
                }
            }

            // Pollute KV cache with a different sequence, then reset() and verify bit-exact replay.
            for pos in 0..5 {
                let _ = model.forward(31 - pos, pos, &mut kv, &mut scratch).unwrap();
            }
            kv.reset();

            let mut replay_final = Vec::new();
            for (pos, &tok) in prompt.iter().enumerate() {
                let logits = model.forward(tok, pos, &mut kv, &mut scratch).unwrap();
                if pos == prompt.len() - 1 {
                    replay_final = logits.to_vec();
                }
            }
            assert_eq!(
                first_run_final, replay_final,
                "KvCache::reset() replay must be bit-identical ({quant}, tied={tied})"
            );
        }
    }
}

// ---------------------------------------------------------------------------
// Test 2: 2-layer synthetic Qwen2 with GQA, QKV biases, HalfSplit RoPE & tied output
// ---------------------------------------------------------------------------

#[test]
fn qwen2_2layer_gqa_biases_halfsplit_rope_and_tied_output_match_f64_reference() {
    let dir = tempdir().unwrap();
    let prompt = [0usize, 5, 2, 19, 7, 11, 3, 28, 1, 14];

    for quant in [
        GgmlType::F32,
        GgmlType::F16,
        GgmlType::Q8_0,
        GgmlType::Q4_0,
        GgmlType::Q4_K,
    ] {
        let bytes = build_tiny_qwen2_gguf(quant, true, true);
        let path = dir.path().join(format!("qwen2_{quant}.gguf"));
        fs::write(&path, bytes).unwrap();
        let gguf = GgufFile::open(&path).expect("mmap qwen2 gguf should open");

        let model = LlamaModel::from_gguf(&gguf).expect("qwen2 model should load");
        assert_eq!(model.config().architecture, ModelArchitecture::Qwen2);
        assert_eq!(model.config().rope_mode, RopeMode::HalfSplit);
        assert_eq!(model.config().n_heads, 4);
        assert_eq!(model.config().n_kv_heads, 2);
        assert_eq!(model.config().kv_group_size(), 2);
        assert!(model.has_tied_output());
        assert!(model.layers().iter().all(|l| l.has_qkv_bias()));

        let ref_logits = reference_forward_f64(&gguf, &prompt, None);

        let mut kv = model.new_kv_cache(32).unwrap();
        let mut scratch = model.new_scratch(32).unwrap();
        for (pos, &tok) in prompt.iter().enumerate() {
            let logits = model.forward(tok, pos, &mut kv, &mut scratch).unwrap();
            let err = max_abs_diff(logits, &ref_logits[pos]);
            assert!(
                err < 1e-4,
                "Qwen2 ({quant}) pos={pos}: max abs diff {err:.3e} >= 1e-4"
            );
        }
    }

    // Rich Qwen2 fixture: non-unit F32/F16 norm weights, rope.freq_base=1e6, eps=1e-6,
    // F16/F32 QKV biases, tied output, and explicit key_length=24 (q_dim=96 != n_embd=64).
    let rich_bytes = build_rich_qwen2_fixture(GgmlType::F32, Some(24), true);
    let rich_gguf = GgufFile::from_bytes(rich_bytes).unwrap();
    let rich_model = LlamaModel::from_gguf(&rich_gguf).unwrap();
    assert_eq!(rich_model.config().head_dim, 24);
    assert_eq!(rich_model.config().q_dim(), 96);
    assert_eq!(rich_model.config().kv_dim(), 48);
    assert_eq!(rich_model.config().rope_freq_base, 1_000_000.0);
    assert_eq!(rich_model.config().rms_norm_eps, 1e-6);
    assert!(rich_model.has_tied_output());

    let rich_ref = reference_forward_f64(&rich_gguf, &prompt, None);
    let mut kv = rich_model.new_kv_cache(32).unwrap();
    let mut scratch = rich_model.new_scratch(32).unwrap();
    let mut final_with_bias = Vec::new();
    for (pos, &tok) in prompt.iter().enumerate() {
        let logits = rich_model.forward(tok, pos, &mut kv, &mut scratch).unwrap();
        let err = max_abs_diff(logits, &rich_ref[pos]);
        assert!(
            err < 1e-4,
            "Rich Qwen2 (key_length=24) pos={pos}: max abs diff {err:.3e} >= 1e-4"
        );
        if pos == prompt.len() - 1 {
            final_with_bias = logits.to_vec();
        }
    }

    // Sensitivity check 1: wrong RoPE mode (Interleaved instead of HalfSplit) measurably diverges.
    let wrong_rope_ref = reference_forward_f64(&rich_gguf, &prompt, Some(RopeMode::Interleaved));
    let wrong_rope_diff = max_abs_diff(&final_with_bias, &wrong_rope_ref[prompt.len() - 1]);
    assert!(
        wrong_rope_diff > 1e-4,
        "Expected Interleaved vs HalfSplit RoPE to diverge on rich Qwen2 model, got diff={wrong_rope_diff:.3e}"
    );

    // Sensitivity check 2: QKV biases genuinely change output logits.
    let no_bias_gguf =
        GgufFile::from_bytes(build_rich_qwen2_fixture(GgmlType::F32, Some(24), false)).unwrap();
    let no_bias_model = LlamaModel::from_gguf(&no_bias_gguf).unwrap();
    assert!(no_bias_model.layers().iter().all(|l| !l.has_qkv_bias()));
    let mut kv2 = no_bias_model.new_kv_cache(32).unwrap();
    let mut scratch2 = no_bias_model.new_scratch(32).unwrap();
    let mut final_no_bias = Vec::new();
    for (pos, &tok) in prompt.iter().enumerate() {
        let logits = no_bias_model
            .forward(tok, pos, &mut kv2, &mut scratch2)
            .unwrap();
        if pos == prompt.len() - 1 {
            final_no_bias = logits.to_vec();
        }
    }
    let bias_diff = final_with_bias
        .iter()
        .zip(final_no_bias.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        bias_diff > 1e-3,
        "Expected QKV biases to noticeably affect logits, got max diff={bias_diff:.3e}"
    );

    // Multi-strip attention accumulation check: head_dim = 80 > 64 spans two accumulation strips (64 + 16).
    let wide_head_gguf =
        GgufFile::from_bytes(build_rich_qwen2_fixture(GgmlType::F32, Some(80), true)).unwrap();
    let wide_model = LlamaModel::from_gguf(&wide_head_gguf).unwrap();
    assert_eq!(wide_model.config().head_dim, 80);
    assert_eq!(wide_model.config().q_dim(), 320);
    assert_eq!(wide_model.config().kv_dim(), 160);
    let wide_ref = reference_forward_f64(&wide_head_gguf, &prompt, None);
    let mut wide_kv = wide_model.new_kv_cache(32).unwrap();
    let mut wide_scratch = wide_model.new_scratch(32).unwrap();
    for (pos, &tok) in prompt.iter().enumerate() {
        let logits = wide_model
            .forward(tok, pos, &mut wide_kv, &mut wide_scratch)
            .unwrap();
        let err = max_abs_diff(logits, &wide_ref[pos]);
        assert!(
            err < 1e-4,
            "Wide-head Qwen2 (head_dim=80) pos={pos}: max abs diff {err:.3e} >= 1e-4"
        );
    }
}

// ---------------------------------------------------------------------------
// Test 3: Sampler determinism, greedy argmax, top-k, top-p, repeat penalty & autoregressive loop
// ---------------------------------------------------------------------------

#[test]
fn sampler_determinism_greedy_topk_topp_and_repeat_penalty() {
    // 3a. Greedy argmax with lowest-index tie-breaking
    assert_eq!(argmax_greedy(&[0.5, 2.0, 2.0, 1.9]).unwrap(), 1);
    assert_eq!(argmax_greedy(&[-3.0, -3.0, -4.0]).unwrap(), 0);
    assert_eq!(argmax_greedy(&[f32::NAN, -10.0, -10.0]).unwrap(), 1);

    let mut greedy = Sampler::new(SamplerConfig {
        temp: 0.0,
        top_k: 40,
        top_p: 0.9,
        repeat_penalty: 1.0,
        repeat_last_n: 0,
        seed: 1,
    })
    .unwrap();
    assert_eq!(greedy.sample(&[1.0, 4.0, 4.0, 2.0], &[]).unwrap(), 1);

    // 3b. Repeat penalty on positive AND negative logits (matching llama.cpp)
    let mut logits = [3.0_f32, 2.2, -1.0, -1.5, 0.0];
    // Penalize tokens 0 (positive) and 2 (negative) with penalty=2.0.
    // Repeat token 0 three times in history to confirm deduplication (applied once!).
    apply_repeat_penalty(&mut logits, &[0, 0, 2, 0], 2.0, 10).unwrap();
    assert!((logits[0] - 1.5).abs() < 1e-6); // 3.0 / 2.0 = 1.5 (drops below 2.2!)
    assert!((logits[1] - 2.2).abs() < 1e-6); // unchanged
    assert!((logits[2] - (-2.0)).abs() < 1e-6); // -1.0 * 2.0 = -2.0 (drops below -1.5!)
    assert!((logits[3] - (-1.5)).abs() < 1e-6); // unchanged
    assert_eq!(logits[4], 0.0);

    // Under greedy decoding with repeat penalty:
    // - Positive case: token 0 (3.0) penalized to 1.5 -> token 1 (2.2) wins.
    let mut greedy_pen = Sampler::new(SamplerConfig {
        temp: 0.0,
        top_k: 0,
        top_p: 1.0,
        repeat_penalty: 2.0,
        repeat_last_n: 4,
        seed: 42,
    })
    .unwrap();
    assert_eq!(greedy_pen.sample(&[3.0, 2.2, -5.0], &[0]).unwrap(), 1);
    // - Negative case: token 0 (-1.0) penalized to -2.0 -> token 1 (-1.5) wins.
    assert_eq!(greedy_pen.sample(&[-1.0, -1.5, -5.0], &[0]).unwrap(), 1);
    // - Window expiration: token 0 is 5 tokens ago (> repeat_last_n=4), so NOT penalized.
    assert_eq!(
        greedy_pen
            .sample(&[3.0, 2.2, -5.0], &[0, 2, 2, 2, 2])
            .unwrap(),
        0
    );

    // 3c. Seeded determinism (same seed -> identical sequence; reseed replays identically)
    let flat_logits = [1.2_f32, 1.1, 1.0, 0.9, 0.8, 0.7, 0.6, 0.5];
    let cfg = SamplerConfig {
        temp: 1.0,
        top_k: 6,
        top_p: 0.9,
        repeat_penalty: 1.05,
        repeat_last_n: 8,
        seed: 2026,
    };
    let mut s1 = Sampler::new(cfg.clone()).unwrap();
    let mut s2 = Sampler::new(cfg).unwrap();
    let mut hist1 = Vec::new();
    let mut hist2 = Vec::new();
    for _ in 0..80 {
        let t1 = s1.sample(&flat_logits, &hist1).unwrap();
        let t2 = s2.sample(&flat_logits, &hist2).unwrap();
        assert_eq!(t1, t2);
        hist1.push(t1);
        hist2.push(t2);
    }
    s1.reseed(2026);
    let mut hist_replay = Vec::new();
    for _ in 0..80 {
        let t = s1.sample(&flat_logits, &hist_replay).unwrap();
        hist_replay.push(t);
    }
    assert_eq!(hist1, hist_replay);

    // Different seed diverges on non-degenerate logits.
    let mut s_other = Sampler::new(SamplerConfig {
        temp: 1.0,
        top_k: 6,
        top_p: 0.9,
        repeat_penalty: 1.05,
        repeat_last_n: 8,
        seed: 9999,
    })
    .unwrap();
    let mut hist_other = Vec::new();
    for _ in 0..80 {
        let t = s_other.sample(&flat_logits, &hist_other).unwrap();
        hist_other.push(t);
    }
    assert_ne!(hist1, hist_other);

    // 3d. Top-K strict bounds: logits rank indices [4, 2, 7] highest; top_k=3 must only emit {2, 4, 7}.
    let topk_logits = [-1.0_f32, 0.0, 5.1, 1.0, 5.2, 2.0, -3.0, 5.0];
    let mut topk_sampler = Sampler::new(SamplerConfig {
        temp: 1.0,
        top_k: 3,
        top_p: 1.0,
        repeat_penalty: 1.0,
        repeat_last_n: 0,
        seed: 77,
    })
    .unwrap();
    let mut seen_topk = HashSet::new();
    for _ in 0..400 {
        let tok = topk_sampler.sample(&topk_logits, &[]).unwrap();
        assert!(
            matches!(tok, 2 | 4 | 7),
            "top_k=3 emitted out-of-set token {tok}"
        );
        seen_topk.insert(tok);
    }
    assert_eq!(
        seen_topk.len(),
        3,
        "top_k=3 should visit all 3 near-equal top tokens"
    );

    // 3e. Top-P nucleus strict bounds:
    // Construct logits whose exact softmax probabilities at temp=1.0 are [0.60, 0.25, 0.10, 0.05].
    let topp_logits = [0.60_f32.ln(), 0.25_f32.ln(), 0.10_f32.ln(), 0.05_f32.ln()];
    // With top_p = 0.80: 0.60 < 0.80, 0.60 + 0.25 = 0.85 >= 0.80 -> only {0, 1} allowed!
    let mut topp_sampler = Sampler::new(SamplerConfig {
        temp: 1.0,
        top_k: 0,
        top_p: 0.80,
        repeat_penalty: 1.0,
        repeat_last_n: 0,
        seed: 88,
    })
    .unwrap();
    let mut seen_topp = HashSet::new();
    for _ in 0..400 {
        let tok = topp_sampler.sample(&topp_logits, &[]).unwrap();
        assert!(
            tok == 0 || tok == 1,
            "top_p=0.80 emitted token {tok} outside nucleus {{0, 1}}"
        );
        seen_topp.insert(tok);
    }
    assert_eq!(
        seen_topp.len(),
        2,
        "top_p=0.80 should visit both nucleus tokens"
    );

    // Edge cases: top_k=1, top_k > vocab_size, +inf ties, all -inf, and subnormal/MIN_POSITIVE temp.
    let mut topk1 = Sampler::new(SamplerConfig {
        temp: 1.5,
        top_k: 1,
        top_p: 1.0,
        repeat_penalty: 1.0,
        repeat_last_n: 0,
        seed: 5,
    })
    .unwrap();
    for _ in 0..16 {
        assert_eq!(topk1.sample(&[1.0, 2.5, 2.5, 0.5], &[]).unwrap(), 1);
    }

    let mut topk_huge = Sampler::new(SamplerConfig {
        temp: 0.9,
        top_k: 999,
        top_p: 1.0,
        repeat_penalty: 1.0,
        repeat_last_n: 0,
        seed: 9,
    })
    .unwrap();
    assert!(
        topk_huge
            .sample(&[f32::INFINITY, 1.0, f32::INFINITY], &[])
            .unwrap()
            % 2
            == 0
    );
    assert!(topk_huge.sample(&[f32::NEG_INFINITY; 3], &[]).unwrap() < 3);

    let mut min_temp = Sampler::new(SamplerConfig {
        temp: f32::MIN_POSITIVE,
        top_k: 0,
        top_p: 1.0,
        repeat_penalty: 1.0,
        repeat_last_n: 0,
        seed: 11,
    })
    .unwrap();
    assert_eq!(min_temp.sample(&[0.5, 1.5, 1.4], &[]).unwrap(), 1);

    // 3f. End-to-end model + sampler autoregressive loop reproducibility
    let gguf = GgufFile::from_bytes(build_tiny_qwen2_gguf(GgmlType::Q8_0, true, true)).unwrap();
    let model = LlamaModel::from_gguf(&gguf).unwrap();
    let run_decode = |seed: u64| -> Vec<usize> {
        let mut kv = model.new_kv_cache(32).unwrap();
        let mut scratch = model.new_scratch(32).unwrap();
        let mut sampler = Sampler::new(SamplerConfig {
            temp: 0.7,
            top_k: 8,
            top_p: 0.9,
            repeat_penalty: 1.15,
            repeat_last_n: 16,
            seed,
        })
        .unwrap();
        let mut tokens = vec![0usize, 2, 3];
        let mut next = 0usize;
        for (pos, &tok) in tokens.iter().enumerate() {
            let logits = model.forward(tok, pos, &mut kv, &mut scratch).unwrap();
            next = sampler.sample(logits, &tokens[..=pos]).unwrap();
        }
        for step in 0..8 {
            let pos = 3 + step;
            tokens.push(next);
            let logits = model.forward(next, pos, &mut kv, &mut scratch).unwrap();
            next = sampler.sample(logits, &tokens).unwrap();
        }
        tokens.push(next);
        tokens
    };
    assert_eq!(run_decode(42), run_decode(42));
}

// ---------------------------------------------------------------------------
// Test 4: SPEC.md Section 8 checks (fit OOM/FITS & verify corrupt offsets)
// ---------------------------------------------------------------------------

#[test]
fn fit_reports_oom_at_0_1gb_and_fits_at_64gb_and_verify_catches_corrupt_offsets() {
    let dir = tempdir().unwrap();

    // Synthetic metadata representing a 7B-class Llama layout (32 layers, 4096 embd, 32/8 heads)
    // with tiny dummy tensor payload so the test stays fast and offline while KV-cache alone
    // exceeds 0.1 GiB at 2048 context and fits trivially in 64 GiB.
    let fit_gguf_bytes = SyntheticGgufBuilder::new()
        .add_kv("general.architecture", GgufValue::String("llama".into()))
        .add_kv("llama.block_count", GgufValue::Uint32(32))
        .add_kv("llama.embedding_length", GgufValue::Uint32(4096))
        .add_kv("llama.feed_forward_length", GgufValue::Uint32(14336))
        .add_kv("llama.attention.head_count", GgufValue::Uint32(32))
        .add_kv("llama.attention.head_count_kv", GgufValue::Uint32(8))
        .add_kv("llama.context_length", GgufValue::Uint32(8192))
        .add_kv("llama.vocab_size", GgufValue::Uint32(32000))
        .add_tensor_raw(
            "blk.0.attn_norm.weight",
            vec![4096],
            GgmlType::F32,
            encode_f32(&vec![1.0; 4096]),
        )
        .build_bytes();
    let fit_gguf = GgufFile::from_bytes(fit_gguf_bytes).unwrap();

    let oom_report = calculate_fit(
        &fit_gguf,
        &FitOptions {
            ram_gb: Some(0.1),
            headroom_pct: Some(75.0),
            ..Default::default()
        },
    )
    .unwrap();
    // F16 KV at 2048 ctx = 2 * 32 * 8 * 128 * 2048 * 2 = 256 MiB > 76.8 MiB budget -> OOM.
    assert_eq!(oom_report.matrix[0].ctx_len, 2048);
    assert_eq!(oom_report.matrix[0].entries[0].verdict, FitVerdict::Oom);

    let fits_report = calculate_fit(
        &fit_gguf,
        &FitOptions {
            ram_gb: Some(64.0),
            headroom_pct: Some(75.0),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(fits_report.matrix[0].entries[0].verdict, FitVerdict::Fits);

    // Corrupt overlapping tensor offsets fail verify cleanly without panic.
    let overlap_path = SyntheticGgufBuilder::new()
        .add_tensor_at_offset("a", vec![8], GgmlType::F32, 0, encode_f32(&[0.0; 8]))
        .add_tensor_at_offset("b", vec![8], GgmlType::F32, 16, encode_f32(&[1.0; 8]))
        .write_to_dir(dir.path(), "overlap.gguf");
    let overlap_report =
        verify_gguf(&overlap_path, false).expect("verify returns structured report");
    assert!(!overlap_report.ok);
    assert!(
        overlap_report
            .issues
            .iter()
            .any(|i| matches!(i, VerifyIssue::Overlap { .. })),
        "expected overlap issue, got {:?}",
        overlap_report.issues
    );

    // Corrupt out-of-bounds offset fails verify cleanly without panic.
    let oob_path = SyntheticGgufBuilder::new()
        .add_tensor_at_offset("a", vec![8], GgmlType::F32, 0, encode_f32(&[0.0; 8]))
        .write_to_dir(dir.path(), "oob.gguf");
    let mut raw = fs::read(&oob_path).unwrap();
    raw.truncate(raw.len() - 8);
    fs::write(&oob_path, raw).unwrap();
    let oob_report = verify_gguf(&oob_path, false).expect("verify returns structured report");
    assert!(!oob_report.ok);
    assert!(
        oob_report
            .issues
            .iter()
            .any(|i| matches!(i, VerifyIssue::OutOfBounds { .. })),
        "expected out-of-bounds issue, got {:?}",
        oob_report.issues
    );
}

// ---------------------------------------------------------------------------
// Test 5: Hostile metadata, malformed tensor shapes, and runtime bounds safety
// ---------------------------------------------------------------------------

#[test]
fn model_loading_and_forward_reject_hostile_and_mismatched_inputs_without_panic() {
    // Hostile huge block_count must fail cleanly with MissingTensor without OOM.
    let hostile = SyntheticGgufBuilder::new()
        .add_kv("general.architecture", GgufValue::String("llama".into()))
        .add_kv("llama.block_count", GgufValue::Uint32(1_000_000_000))
        .add_kv("llama.embedding_length", GgufValue::Uint32(64))
        .add_kv("llama.feed_forward_length", GgufValue::Uint32(128))
        .add_kv("llama.attention.head_count", GgufValue::Uint32(4))
        .add_kv(
            "llama.attention.layer_norm_rms_epsilon",
            GgufValue::Float32(1e-5),
        )
        .add_kv("llama.context_length", GgufValue::Uint32(128))
        .add_tensor_raw(
            "token_embd.weight",
            vec![64, 8],
            GgmlType::F32,
            encode_f32(&vec![0.0; 64 * 8]),
        )
        .add_tensor_raw(
            "output_norm.weight",
            vec![64],
            GgmlType::F32,
            encode_f32(&vec![1.0; 64]),
        )
        .build_bytes();
    let gguf = GgufFile::from_bytes(hostile).unwrap();
    assert!(matches!(
        LlamaModel::from_gguf(&gguf),
        Err(GgufError::MissingTensor(ref name)) if name == "blk.0.attn_norm.weight"
    ));

    // Wrong output.weight shape must NOT silently fall back to tied token_embd.weight.
    let bad_output = SyntheticGgufBuilder::new()
        .add_kv("general.architecture", GgufValue::String("llama".into()))
        .add_kv("llama.block_count", GgufValue::Uint32(1))
        .add_kv("llama.embedding_length", GgufValue::Uint32(64))
        .add_kv("llama.feed_forward_length", GgufValue::Uint32(128))
        .add_kv("llama.attention.head_count", GgufValue::Uint32(4))
        .add_kv(
            "llama.attention.layer_norm_rms_epsilon",
            GgufValue::Float32(1e-5),
        )
        .add_kv("llama.context_length", GgufValue::Uint32(128))
        .add_tensor_raw(
            "token_embd.weight",
            vec![64, 8],
            GgmlType::F32,
            encode_f32(&vec![0.0; 64 * 8]),
        )
        .add_tensor_raw(
            "output_norm.weight",
            vec![64],
            GgmlType::F32,
            encode_f32(&vec![1.0; 64]),
        )
        .add_tensor_raw(
            "output.weight",
            vec![64, 4], // Wrong vocab_size (4 instead of 8)
            GgmlType::F32,
            encode_f32(&vec![0.0; 64 * 4]),
        )
        .build_bytes();
    assert!(matches!(
        LlamaModel::from_gguf(&GgufFile::from_bytes(bad_output).unwrap()),
        Err(GgufError::ShapeMismatch { ref name, .. }) if name == "output.weight"
    ));

    // ScratchBuffers overflow protection
    let valid_gguf = GgufFile::from_bytes(build_tiny_llama_gguf(GgmlType::F32, false)).unwrap();
    let cfg = ModelConfig::from_gguf(&valid_gguf).unwrap();
    assert!(matches!(
        ScratchBuffers::new(&cfg, 0),
        Err(GgufError::InvalidArgument(_))
    ));
    assert!(matches!(
        ScratchBuffers::new(&cfg, usize::MAX),
        Err(GgufError::BoundsOverflow(_))
    ));
    assert!(matches!(
        KvCache::from_config(&cfg, usize::MAX),
        Err(GgufError::BoundsOverflow(_))
    ));
}

// ---------------------------------------------------------------------------
// Test 6: Global allocator proof of strictly zero heap allocations on hot paths
// ---------------------------------------------------------------------------

#[test]
fn hot_loop_forward_kv_reset_and_sampler_perform_zero_heap_allocations() {
    // Sanity check: confirm CountingAlloc genuinely detects heap allocations on this thread.
    let (probe_allocs, boxed) = measure_allocs(|| black_box(Box::new([1u8; 64])));
    drop(boxed);
    assert!(
        probe_allocs >= 1,
        "CountingAlloc must detect deliberate heap allocations, got {probe_allocs}"
    );

    // 6a. LlamaModel::forward + KvCache::clear/reset across all 5 quantization formats (Llama & Qwen2)
    // Run inside a pre-built 1-thread Rayon pool so Rayon's one-time global pool bootstrap
    // does not occur inside `measure_allocs`.
    let single_pool = ggufkit::ops::build_thread_pool(1).unwrap();
    let quad_pool = ggufkit::ops::build_thread_pool(4).unwrap();
    for quant in [
        GgmlType::F32,
        GgmlType::F16,
        GgmlType::Q8_0,
        GgmlType::Q4_0,
        GgmlType::Q4_K,
    ] {
        let gguf = GgufFile::from_bytes(build_tiny_llama_gguf(quant, false)).unwrap();
        let model = LlamaModel::from_gguf(&gguf).unwrap();
        let mut kv = model.new_kv_cache(16).unwrap();
        let mut scratch = model.new_scratch(16).unwrap();

        let (allocs, single_logits) = single_pool.install(|| {
            measure_allocs(|| {
                let mut last = [0.0_f32; 32];
                for pos in 0..8 {
                    let logits = model.forward(pos % 32, pos, &mut kv, &mut scratch).unwrap();
                    black_box(logits);
                    if pos == 7 {
                        last.copy_from_slice(logits);
                    }
                }
                kv.clear();
                kv.reset();
                last
            })
        });
        assert_eq!(
            allocs, 0,
            "LlamaModel::forward ({quant}) and KvCache::clear/reset allocated {allocs} times"
        );

        let quad_logits = quad_pool.install(|| {
            let mut last = [0.0_f32; 32];
            for pos in 0..8 {
                let logits = model.forward(pos % 32, pos, &mut kv, &mut scratch).unwrap();
                if pos == 7 {
                    last.copy_from_slice(logits);
                }
            }
            kv.reset();
            last
        });
        assert_eq!(
            single_logits, quad_logits,
            "1-thread vs 4-thread forward logits must match bit-identically ({quant})"
        );
    }

    // 6b. Wide-head Qwen2 (head_dim=80 > 64 multi-strip attention + QKV biases + tied output)
    let wide_gguf =
        GgufFile::from_bytes(build_rich_qwen2_fixture(GgmlType::F32, Some(80), true)).unwrap();
    let wide_model = LlamaModel::from_gguf(&wide_gguf).unwrap();
    let mut wide_kv = wide_model.new_kv_cache(16).unwrap();
    let mut wide_scratch = wide_model.new_scratch(16).unwrap();
    let (wide_allocs, ()) = single_pool.install(|| {
        measure_allocs(|| {
            for pos in 0..8 {
                let logits = wide_model
                    .forward(pos % 32, pos, &mut wide_kv, &mut wide_scratch)
                    .unwrap();
                black_box(logits);
            }
        })
    });
    assert_eq!(
        wide_allocs, 0,
        "Wide-head Qwen2 forward pass allocated {wide_allocs} times"
    );

    // 6c. Sampler::with_capacity performs zero allocations from the very first call,
    // and Sampler::new performs zero allocations in steady state.
    let logits = [0.2_f32, 1.5, -0.3, 2.1, 0.8, -1.2, 1.9, 0.0];
    let history = [0usize, 1, 3, 1, 5, 7, 2, 3];
    let cfg = SamplerConfig {
        temp: 0.8,
        top_k: 5,
        top_p: 0.9,
        repeat_penalty: 1.15,
        repeat_last_n: 16,
        seed: 42,
    };

    let mut prealloc_sampler = Sampler::with_capacity(cfg.clone(), logits.len()).unwrap();
    let (first_call_allocs, ()) = measure_allocs(|| {
        for _ in 0..32 {
            let tok = prealloc_sampler.sample(&logits, &history).unwrap();
            black_box(tok);
        }
    });
    assert_eq!(
        first_call_allocs, 0,
        "Sampler::with_capacity allocated {first_call_allocs} times"
    );

    let mut lazy_sampler = Sampler::new(cfg).unwrap();
    // Warm up internal buffers with full window length.
    let _ = lazy_sampler.sample(&logits, &[0; 16]).unwrap();
    let (steady_allocs, ()) = measure_allocs(|| {
        for _ in 0..32 {
            let tok = lazy_sampler.sample(&logits, &history).unwrap();
            black_box(tok);
        }
    });
    assert_eq!(
        steady_allocs, 0,
        "Sampler::new steady-state sampling allocated {steady_allocs} times"
    );
}

// ---------------------------------------------------------------------------
// Test 7: Long context, MHA defaults, RoPE sensitivity, overwrite pos, & adversarial weights
// ---------------------------------------------------------------------------

#[test]
fn long_context_overwrite_pos_mha_defaults_and_adversarial_weights() {
    // Build a 1-layer Llama MHA fixture omitting head_count_kv and rope.freq_base (exercising
    // defaults) while setting llama.rope.dimension_count == head_dim.
    let n_embd: u64 = 16;
    let n_heads: u32 = 4;
    let head_dim: u64 = 4;
    let ffn_dim: u64 = 32;
    let vocab_size: u64 = 16;
    let mut seed = 700u64;
    let next_w = |seed: &mut u64, len: usize, scale: f32| {
        *seed += 1;
        deterministic_weights(len, *seed, scale)
    };
    let next_norm = |seed: &mut u64, len: usize| -> Vec<f32> {
        *seed += 1;
        deterministic_weights(len, *seed, 0.3)
            .into_iter()
            .map(|v| 1.0 + v)
            .collect()
    };

    let mha_bytes = SyntheticGgufBuilder::new()
        .add_kv("general.architecture", GgufValue::String("llama".into()))
        .add_kv("llama.block_count", GgufValue::Uint32(1))
        .add_kv("llama.embedding_length", GgufValue::Uint32(n_embd as u32))
        .add_kv(
            "llama.feed_forward_length",
            GgufValue::Uint32(ffn_dim as u32),
        )
        .add_kv("llama.attention.head_count", GgufValue::Uint32(n_heads))
        .add_kv(
            "llama.rope.dimension_count",
            GgufValue::Uint32(head_dim as u32),
        )
        .add_kv(
            "llama.attention.layer_norm_rms_epsilon",
            GgufValue::Float32(1e-5),
        )
        .add_kv("llama.context_length", GgufValue::Uint32(128))
        .add_tensor_raw(
            "token_embd.weight",
            vec![n_embd, vocab_size],
            GgmlType::F32,
            encode_f32(&next_w(&mut seed, (n_embd * vocab_size) as usize, 0.2)),
        )
        .add_tensor_raw(
            "output_norm.weight",
            vec![n_embd],
            GgmlType::F32,
            encode_f32(&next_norm(&mut seed, n_embd as usize)),
        )
        .add_tensor_raw(
            "output.weight",
            vec![n_embd, vocab_size],
            GgmlType::F32,
            encode_f32(&next_w(&mut seed, (n_embd * vocab_size) as usize, 0.2)),
        )
        .add_tensor_raw(
            "blk.0.attn_norm.weight",
            vec![n_embd],
            GgmlType::F32,
            encode_f32(&next_norm(&mut seed, n_embd as usize)),
        )
        .add_tensor_raw(
            "blk.0.attn_q.weight",
            vec![n_embd, n_embd],
            GgmlType::F32,
            encode_f32(&next_w(&mut seed, (n_embd * n_embd) as usize, 0.15)),
        )
        .add_tensor_raw(
            "blk.0.attn_k.weight",
            vec![n_embd, n_embd],
            GgmlType::F32,
            encode_f32(&next_w(&mut seed, (n_embd * n_embd) as usize, 0.15)),
        )
        .add_tensor_raw(
            "blk.0.attn_v.weight",
            vec![n_embd, n_embd],
            GgmlType::F32,
            encode_f32(&next_w(&mut seed, (n_embd * n_embd) as usize, 0.15)),
        )
        .add_tensor_raw(
            "blk.0.attn_output.weight",
            vec![n_embd, n_embd],
            GgmlType::F32,
            encode_f32(&next_w(&mut seed, (n_embd * n_embd) as usize, 0.15)),
        )
        .add_tensor_raw(
            "blk.0.ffn_norm.weight",
            vec![n_embd],
            GgmlType::F32,
            encode_f32(&next_norm(&mut seed, n_embd as usize)),
        )
        .add_tensor_raw(
            "blk.0.ffn_gate.weight",
            vec![n_embd, ffn_dim],
            GgmlType::F32,
            encode_f32(&next_w(&mut seed, (n_embd * ffn_dim) as usize, 0.15)),
        )
        .add_tensor_raw(
            "blk.0.ffn_up.weight",
            vec![n_embd, ffn_dim],
            GgmlType::F32,
            encode_f32(&next_w(&mut seed, (n_embd * ffn_dim) as usize, 0.15)),
        )
        .add_tensor_raw(
            "blk.0.ffn_down.weight",
            vec![ffn_dim, n_embd],
            GgmlType::F32,
            encode_f32(&next_w(&mut seed, (ffn_dim * n_embd) as usize, 0.15)),
        )
        .build_bytes();

    let gguf = GgufFile::from_bytes(mha_bytes).unwrap();
    let model = LlamaModel::from_gguf(&gguf).unwrap();
    assert_eq!(model.config().n_kv_heads, 4);
    assert_eq!(model.config().rope_freq_base, 10_000.0);
    assert_eq!(model.config().rope_mode, RopeMode::Interleaved);

    // 7a. 128-token sequence matches full no-cache f64 reference at every position.
    let long_prompt: Vec<usize> = (0..128).map(|i| (i * 7 + 3) % 16).collect();
    let ref_logits = reference_forward_f64(&gguf, &long_prompt, None);
    let mut kv = model.new_kv_cache(128).unwrap();
    let mut scratch = model.new_scratch(128).unwrap();
    let mut last_actual = Vec::new();
    for (pos, &tok) in long_prompt.iter().enumerate() {
        let logits = model.forward(tok, pos, &mut kv, &mut scratch).unwrap();
        let err = max_abs_diff(logits, &ref_logits[pos]);
        assert!(
            err < 1e-4,
            "Long-context Llama MHA pos={pos}: max abs diff {err:.3e} >= 1e-4"
        );
        if pos == long_prompt.len() - 1 {
            last_actual = logits.to_vec();
        }
    }

    // 7b. Llama Interleaved RoPE genuinely diverges from HalfSplit RoPE.
    let wrong_rope_ref = reference_forward_f64(&gguf, &long_prompt, Some(RopeMode::HalfSplit));
    let rope_diff = max_abs_diff(&last_actual, &wrong_rope_ref[long_prompt.len() - 1]);
    assert!(
        rope_diff > 1e-4,
        "Expected Llama Interleaved vs HalfSplit RoPE to diverge, got {rope_diff:.3e}"
    );

    // 7c. Non-monotonic overwrite at pos=3 matches a fresh cache run on the overwritten prefix.
    let alt_prefix = [long_prompt[0], long_prompt[1], long_prompt[2], 15usize];
    let overwritten = model
        .forward(alt_prefix[3], 3, &mut kv, &mut scratch)
        .unwrap()
        .to_vec();
    let mut fresh_kv = model.new_kv_cache(16).unwrap();
    let mut fresh_scratch = model.new_scratch(16).unwrap();
    let mut fresh_logits = Vec::new();
    for (pos, &tok) in alt_prefix.iter().enumerate() {
        fresh_logits = model
            .forward(tok, pos, &mut fresh_kv, &mut fresh_scratch)
            .unwrap()
            .to_vec();
    }
    assert_eq!(overwritten, fresh_logits);

    // 7d. Zero rms_norm_eps with all-zero embeddings stays finite 0.0 (no NaN or panic).
    let zero_eps_bytes = SyntheticGgufBuilder::new()
        .add_kv("general.architecture", GgufValue::String("llama".into()))
        .add_kv("llama.block_count", GgufValue::Uint32(1))
        .add_kv("llama.embedding_length", GgufValue::Uint32(4))
        .add_kv("llama.feed_forward_length", GgufValue::Uint32(8))
        .add_kv("llama.attention.head_count", GgufValue::Uint32(2))
        .add_kv(
            "llama.attention.layer_norm_rms_epsilon",
            GgufValue::Float32(0.0),
        )
        .add_kv("llama.context_length", GgufValue::Uint32(8))
        .add_tensor_raw(
            "token_embd.weight",
            vec![4, 4],
            GgmlType::F32,
            encode_f32(&[0.0; 16]),
        )
        .add_tensor_raw(
            "output_norm.weight",
            vec![4],
            GgmlType::F32,
            encode_f32(&[1.0; 4]),
        )
        .add_tensor_raw(
            "blk.0.attn_norm.weight",
            vec![4],
            GgmlType::F32,
            encode_f32(&[1.0; 4]),
        )
        .add_tensor_raw(
            "blk.0.attn_q.weight",
            vec![4, 4],
            GgmlType::F32,
            encode_f32(&[0.5; 16]),
        )
        .add_tensor_raw(
            "blk.0.attn_k.weight",
            vec![4, 4],
            GgmlType::F32,
            encode_f32(&[0.5; 16]),
        )
        .add_tensor_raw(
            "blk.0.attn_v.weight",
            vec![4, 4],
            GgmlType::F32,
            encode_f32(&[0.5; 16]),
        )
        .add_tensor_raw(
            "blk.0.attn_output.weight",
            vec![4, 4],
            GgmlType::F32,
            encode_f32(&[0.5; 16]),
        )
        .add_tensor_raw(
            "blk.0.ffn_norm.weight",
            vec![4],
            GgmlType::F32,
            encode_f32(&[1.0; 4]),
        )
        .add_tensor_raw(
            "blk.0.ffn_gate.weight",
            vec![4, 8],
            GgmlType::F32,
            encode_f32(&[0.5; 32]),
        )
        .add_tensor_raw(
            "blk.0.ffn_up.weight",
            vec![4, 8],
            GgmlType::F32,
            encode_f32(&[0.5; 32]),
        )
        .add_tensor_raw(
            "blk.0.ffn_down.weight",
            vec![8, 4],
            GgmlType::F32,
            encode_f32(&[0.5; 32]),
        )
        .build_bytes();
    let zero_gguf = GgufFile::from_bytes(zero_eps_bytes).unwrap();
    let zero_model = LlamaModel::from_gguf(&zero_gguf).unwrap();
    let mut zkv = zero_model.new_kv_cache(4).unwrap();
    let mut zscratch = zero_model.new_scratch(4).unwrap();
    let zlogits = zero_model.forward(0, 0, &mut zkv, &mut zscratch).unwrap();
    assert_eq!(zlogits, &[0.0; 4]);

    // 7e. Adversarial NaN / Inf weights inside GGUF F32/F16 tensors never panic.
    let nan_bytes = SyntheticGgufBuilder::new()
        .add_kv("general.architecture", GgufValue::String("llama".into()))
        .add_kv("llama.block_count", GgufValue::Uint32(1))
        .add_kv("llama.embedding_length", GgufValue::Uint32(4))
        .add_kv("llama.feed_forward_length", GgufValue::Uint32(8))
        .add_kv("llama.attention.head_count", GgufValue::Uint32(2))
        .add_kv(
            "llama.attention.layer_norm_rms_epsilon",
            GgufValue::Float32(1e-5),
        )
        .add_kv("llama.context_length", GgufValue::Uint32(8))
        .add_tensor_raw(
            "token_embd.weight",
            vec![4, 4],
            GgmlType::F32,
            encode_f32(&[f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 1.0].repeat(4)),
        )
        .add_tensor_raw(
            "output_norm.weight",
            vec![4],
            GgmlType::F16,
            encode_f16(&[f32::NAN, 1.0, f32::INFINITY, 1.0]),
        )
        .add_tensor_raw(
            "blk.0.attn_norm.weight",
            vec![4],
            GgmlType::F32,
            encode_f32(&[1.0; 4]),
        )
        .add_tensor_raw(
            "blk.0.attn_q.weight",
            vec![4, 4],
            GgmlType::F16,
            encode_f16(&[f32::INFINITY; 16]),
        )
        .add_tensor_raw(
            "blk.0.attn_k.weight",
            vec![4, 4],
            GgmlType::F32,
            encode_f32(&[f32::NAN; 16]),
        )
        .add_tensor_raw(
            "blk.0.attn_v.weight",
            vec![4, 4],
            GgmlType::F32,
            encode_f32(&[1.0; 16]),
        )
        .add_tensor_raw(
            "blk.0.attn_output.weight",
            vec![4, 4],
            GgmlType::F32,
            encode_f32(&[1.0; 16]),
        )
        .add_tensor_raw(
            "blk.0.ffn_norm.weight",
            vec![4],
            GgmlType::F32,
            encode_f32(&[1.0; 4]),
        )
        .add_tensor_raw(
            "blk.0.ffn_gate.weight",
            vec![4, 8],
            GgmlType::F32,
            encode_f32(&[1.0; 32]),
        )
        .add_tensor_raw(
            "blk.0.ffn_up.weight",
            vec![4, 8],
            GgmlType::F32,
            encode_f32(&[1.0; 32]),
        )
        .add_tensor_raw(
            "blk.0.ffn_down.weight",
            vec![8, 4],
            GgmlType::F32,
            encode_f32(&[1.0; 32]),
        )
        .build_bytes();
    let nan_gguf = GgufFile::from_bytes(nan_bytes).unwrap();
    let nan_model = LlamaModel::from_gguf(&nan_gguf).unwrap();
    let mut nkv = nan_model.new_kv_cache(4).unwrap();
    let mut nscratch = nan_model.new_scratch(4).unwrap();
    let nlogits = nan_model.forward(0, 0, &mut nkv, &mut nscratch).unwrap();
    assert_eq!(nlogits.len(), 4);
}

// ---------------------------------------------------------------------------
// Test 8: Sampler chi-squared categorical goodness-of-fit and tail exclusion stress
// ---------------------------------------------------------------------------

#[test]
fn sampler_matches_exact_categorical_distribution_and_excludes_impossible_tail() {
    let target_probs = [0.50_f64, 0.30, 0.15, 0.05];
    let logits: Vec<f32> = target_probs.iter().map(|&p| p.ln() as f32).collect();
    let mut sampler = Sampler::with_capacity(
        SamplerConfig {
            temp: 1.0,
            top_k: 0,
            top_p: 1.0,
            repeat_penalty: 1.0,
            repeat_last_n: 0,
            seed: 2026_1227,
        },
        logits.len(),
    )
    .unwrap();

    let draws = 20_000usize;
    let mut counts = [0usize; 4];
    for _ in 0..draws {
        counts[sampler.sample(&logits, &[]).unwrap()] += 1;
    }

    // Pearson's chi-squared statistic with df = 3 (99.9% critical value is 16.266).
    let mut chi_sq = 0.0_f64;
    for (obs, &p) in counts.iter().zip(target_probs.iter()) {
        let expected = p * (draws as f64);
        let diff = (*obs as f64) - expected;
        chi_sq += (diff * diff) / expected;
    }
    assert!(
        chi_sq < 16.266,
        "Chi-squared goodness-of-fit failed: chi_sq={chi_sq:.3}, counts={counts:?}"
    );

    // Long-tail CDF rounding stress with trailing -inf and NaN: -inf/NaN must never be emitted.
    let mut tail_logits = Vec::with_capacity(2003);
    tail_logits.push(0.0_f32);
    tail_logits.extend(std::iter::repeat_n(-36.73_f32, 2000));
    tail_logits.push(f32::NEG_INFINITY);
    tail_logits.push(f32::NAN);

    let mut tail_sampler = Sampler::new(SamplerConfig {
        temp: 1.0,
        top_k: 0,
        top_p: 1.0,
        repeat_penalty: 1.0,
        repeat_last_n: 0,
        seed: 99,
    })
    .unwrap();
    for _ in 0..256 {
        let tok = tail_sampler.sample(&tail_logits, &[]).unwrap();
        assert!(
            tok < 2001,
            "Impossible -inf/NaN token {tok} was sampled from long-tail logits"
        );
    }
}
