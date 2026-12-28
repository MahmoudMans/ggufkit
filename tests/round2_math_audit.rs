mod common;

use common::{deterministic_weights, encode_f16, encode_f32, encode_tensor, SyntheticGgufBuilder};
use ggufkit::fit::{
    calculate_fit, classify_verdict, compute_safe_budget, kv_cache_bytes, scratch_bytes,
    FitOptions, FitVerdict, KvDtype, BYTES_PER_GB, BYTES_PER_GIB, CONTEXT_LENGTHS,
};
use ggufkit::gguf::{GgmlType, GgufFile, GgufValue};
use ggufkit::model::{LlamaModel, ModelConfig};
use ggufkit::ops::{
    matvec, rmsnorm, rope_inplace, silu, softmax_inplace, swiglu_inplace, with_threads, RopeMode,
};
use ggufkit::quant::{
    dequantize_row, dequantize_row_f16, dequantize_row_f32, dequantize_row_q4_0,
    dequantize_row_q4_k, dequantize_row_q8_0, encode_q4_k_block, get_scale_min_k4,
    pack_scale_min_k4, quantize_row_f16, quantize_row_f32, quantize_row_q4_0, quantize_row_q4_k,
    quantize_row_q8_0, vec_dot, vec_dot_f16, vec_dot_f32, vec_dot_q4_0, vec_dot_q4_k, vec_dot_q8_0,
    QuantTensorRef, K_SCALE_SIZE, Q4_0_BLOCK_BYTES, Q4_K_BLOCK_BYTES, Q8_0_BLOCK_BYTES, QK4_0,
    QK8_0, QK_K,
};
use ggufkit::sampler::{apply_repeat_penalty, argmax_greedy, Sampler, SamplerConfig};
use half::f16;

// ===========================================================================
// Independent Clean-Room f64 Oracles (zero dependency on crate math or half::to_f32)
// ===========================================================================

/// Independent bit-level IEEE 754 binary16 -> f64 decoder.
///
/// Decodes raw 16-bit half-precision bit patterns directly from sign, exponent,
/// and significand bits without calling `half::f16::to_f32`.
fn oracle_f16_bits_to_f64(bits: u16) -> f64 {
    let sign = if (bits & 0x8000) != 0 {
        -1.0_f64
    } else {
        1.0_f64
    };
    let exp = ((bits >> 10) & 0x1F) as i32;
    let frac = (bits & 0x03FF) as u32;
    match exp {
        0 => {
            if frac == 0 {
                sign * 0.0_f64
            } else {
                // Subnormal: (-1)^s * 2^(-14) * (frac / 2^10) = (-1)^s * frac * 2^(-24)
                sign * (f64::from(frac)) * 2.0_f64.powi(-24)
            }
        }
        31 => {
            if frac == 0 {
                sign * f64::INFINITY
            } else {
                f64::NAN
            }
        }
        _ => {
            // Normal: (-1)^s * 2^(exp - 15) * (1 + frac / 2^10)
            let significand = 1.0_f64 + f64::from(frac) * 2.0_f64.powi(-10);
            sign * significand * 2.0_f64.powi(exp - 15)
        }
    }
}

fn oracle_f16_le_to_f64(bytes: [u8; 2]) -> f64 {
    oracle_f16_bits_to_f64(u16::from_le_bytes(bytes))
}

/// Independent transcription of llama.cpp `get_scale_min_k4`.
fn oracle_get_scale_min_k4(j: usize, q: &[u8; 12]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        let d = (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4);
        let m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
        (d, m)
    }
}

/// Independent transcription of llama.cpp `dequantize_row_q4_K` in `f64`.
fn oracle_dequantize_q4_k_f64(src: &[u8], k: usize) -> Vec<f64> {
    assert_eq!(k % 256, 0);
    assert_eq!(src.len(), (k / 256) * 144);
    let nb = k / 256;
    let mut y = Vec::with_capacity(k);

    for i in 0..nb {
        let blk = &src[i * 144..(i + 1) * 144];
        let d = oracle_f16_le_to_f64([blk[0], blk[1]]);
        let min = oracle_f16_le_to_f64([blk[2], blk[3]]);
        let scales: &[u8; 12] = blk[4..16].try_into().unwrap();
        let mut q = &blk[16..144];

        let mut is = 0usize;
        for _ in (0..256).step_by(64) {
            let (sc1, m1) = oracle_get_scale_min_k4(is, scales);
            let d1 = d * f64::from(sc1);
            let min1 = min * f64::from(m1);
            let (sc2, m2) = oracle_get_scale_min_k4(is + 1, scales);
            let d2 = d * f64::from(sc2);
            let min2 = min * f64::from(m2);

            for &qb in q.iter().take(32) {
                y.push(d1 * f64::from(qb & 0x0F) - min1);
            }
            for &qb in q.iter().take(32) {
                y.push(d2 * f64::from(qb >> 4) - min2);
            }
            q = &q[32..];
            is += 2;
        }
    }
    y
}

fn oracle_dequantize_to_f64(ty: GgmlType, src: &[u8], n_elems: usize) -> Vec<f64> {
    match ty {
        GgmlType::F32 => {
            assert_eq!(src.len(), n_elems * 4);
            src.as_chunks::<4>()
                .0
                .iter()
                .map(|c| f64::from(f32::from_le_bytes(*c)))
                .collect()
        }
        GgmlType::F16 => {
            assert_eq!(src.len(), n_elems * 2);
            src.as_chunks::<2>()
                .0
                .iter()
                .map(|c| oracle_f16_le_to_f64(*c))
                .collect()
        }
        GgmlType::Q8_0 => {
            assert_eq!(n_elems % 32, 0);
            assert_eq!(src.len(), (n_elems / 32) * 34);
            let mut out = Vec::with_capacity(n_elems);
            for blk in src.as_chunks::<34>().0 {
                let d = oracle_f16_le_to_f64([blk[0], blk[1]]);
                for &b in &blk[2..34] {
                    out.push(d * f64::from(b as i8));
                }
            }
            out
        }
        GgmlType::Q4_0 => {
            assert_eq!(n_elems % 32, 0);
            assert_eq!(src.len(), (n_elems / 32) * 18);
            let mut out = vec![0.0_f64; n_elems];
            for (bi, blk) in src.as_chunks::<18>().0.iter().enumerate() {
                let d = oracle_f16_le_to_f64([blk[0], blk[1]]);
                let base = bi * 32;
                for j in 0..16 {
                    let x0 = i32::from(blk[2 + j] & 0x0F) - 8;
                    let x1 = i32::from(blk[2 + j] >> 4) - 8;
                    out[base + j] = f64::from(x0) * d;
                    out[base + j + 16] = f64::from(x1) * d;
                }
            }
            out
        }
        GgmlType::Q4_K => oracle_dequantize_q4_k_f64(src, n_elems),
        other => panic!("unexpected quant type {other}"),
    }
}

fn oracle_dot_f64(w: &[f64], x: &[f32]) -> f64 {
    assert_eq!(w.len(), x.len());
    w.iter()
        .zip(x.iter())
        .map(|(&a, &b)| a * f64::from(b))
        .sum()
}

/// Relative + L1 backward-error tolerance for an `f64`-accumulated dot product rounded to `f32`.
///
/// Unlike `1e-5 * want.abs().max(1.0)`, this never masks errors on subnormal `f16` scales
/// (`~1e-6`), and enforces exact `0.0` when all element products are zero (`l1 == 0.0`).
fn dot_tolerance(oracle_w: &[f64], x: &[f32], want: f64) -> f64 {
    let l1: f64 = oracle_w
        .iter()
        .zip(x.iter())
        .map(|(&w, &v)| (w * f64::from(v)).abs())
        .sum();
    1e-5_f64 * want.abs() + 1e-12_f64 * l1
}

fn oracle_rmsnorm_f64(x: &[f32], w: &[f32], eps: f32) -> Vec<f64> {
    assert_eq!(x.len(), w.len());
    let ss: f64 = x.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
    let mean_sq = ss / (x.len() as f64);
    let denom = (mean_sq + f64::from(eps)).sqrt();
    let inv_rms = if denom == 0.0 { 0.0 } else { 1.0_f64 / denom };
    x.iter()
        .zip(w.iter())
        .map(|(&xv, &wv)| f64::from(xv) * inv_rms * f64::from(wv))
        .collect()
}

fn oracle_softmax_f64(xs: &[f64]) -> Vec<f64> {
    let max = xs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let exps: Vec<f64> = xs.iter().map(|&v| (v - max).exp()).collect();
    let sum: f64 = exps.iter().sum();
    exps.into_iter().map(|e| e / sum).collect()
}

fn oracle_rope_f64(vec: &mut [f64], pos: usize, head_dim: usize, freq_base: f64, mode: RopeMode) {
    let half = head_dim / 2;
    for head in vec.chunks_exact_mut(head_dim) {
        for i in 0..half {
            let theta = (pos as f64) * freq_base.powf(-2.0 * (i as f64) / (head_dim as f64));
            let (s, c) = theta.sin_cos();
            let (i0, i1) = match mode {
                RopeMode::Interleaved => (2 * i, 2 * i + 1),
                RopeMode::HalfSplit => (i, i + half),
            };
            let x0 = head[i0];
            let x1 = head[i1];
            head[i0] = x0 * c - x1 * s;
            head[i1] = x0 * s + x1 * c;
        }
    }
}

/// Independent full-sequence causal transformer oracle in `f64` (no KV-cache).
///
/// `striped_gqa = true` intentionally swaps `h / group_size` for `h % n_kv_heads`
/// to prove our model implements true Llama/Qwen2 grouped-query head mapping.
fn oracle_forward_f64(gguf: &GgufFile, tokens: &[usize], striped_gqa: bool) -> Vec<Vec<f64>> {
    let cfg = ModelConfig::from_gguf(gguf).expect("valid model config");
    let n_embd = cfg.n_embd;
    let q_dim = cfg.q_dim();
    let kv_dim = cfg.kv_dim();
    let ffn_dim = cfg.ffn_dim;
    let n_heads = cfg.n_heads;
    let n_kv_heads = cfg.n_kv_heads;
    let head_dim = cfg.head_dim;
    let group_size = cfg.kv_group_size();
    let eps = f64::from(cfg.rms_norm_eps);
    let freq_base = f64::from(cfg.rope_freq_base);
    let seq_len = tokens.len();

    let load = |name: &str| -> Vec<f64> {
        let info = gguf.tensor_by_name(name).unwrap();
        let raw = gguf.tensor_data(info).unwrap();
        oracle_dequantize_to_f64(info.ggml_type, raw, info.num_elements().unwrap() as usize)
    };
    let matvec_f64 = |w: &[f64], ne0: usize, ne1: usize, x: &[f64]| -> Vec<f64> {
        (0..ne1)
            .map(|r| {
                w[r * ne0..(r + 1) * ne0]
                    .iter()
                    .zip(x.iter())
                    .map(|(&a, &b)| a * b)
                    .sum()
            })
            .collect()
    };
    let rmsnorm_f64 = |x: &[f64], w: &[f64]| -> Vec<f64> {
        let mean_sq = x.iter().map(|v| v * v).sum::<f64>() / (x.len() as f64);
        let inv = 1.0_f64 / (mean_sq + eps).sqrt();
        x.iter().zip(w.iter()).map(|(&a, &b)| a * inv * b).collect()
    };

    let embd = load("token_embd.weight");
    let out_norm = load("output_norm.weight");
    let out_w = if gguf.tensor_by_name("output.weight").is_some() {
        load("output.weight")
    } else {
        embd.clone()
    };

    let mut hidden: Vec<Vec<f64>> = tokens
        .iter()
        .map(|&tok| embd[tok * n_embd..(tok + 1) * n_embd].to_vec())
        .collect();

    for layer in 0..cfg.n_layers {
        let p = format!("blk.{layer}");
        let attn_norm = load(&format!("{p}.attn_norm.weight"));
        let wq = load(&format!("{p}.attn_q.weight"));
        let wk = load(&format!("{p}.attn_k.weight"));
        let wv = load(&format!("{p}.attn_v.weight"));
        let wo = load(&format!("{p}.attn_output.weight"));
        let bq = gguf
            .tensor_by_name(&format!("{p}.attn_q.bias"))
            .map(|_| load(&format!("{p}.attn_q.bias")));
        let bk = gguf
            .tensor_by_name(&format!("{p}.attn_k.bias"))
            .map(|_| load(&format!("{p}.attn_k.bias")));
        let bv = gguf
            .tensor_by_name(&format!("{p}.attn_v.bias"))
            .map(|_| load(&format!("{p}.attn_v.bias")));
        let ffn_norm = load(&format!("{p}.ffn_norm.weight"));
        let w_gate = load(&format!("{p}.ffn_gate.weight"));
        let w_up = load(&format!("{p}.ffn_up.weight"));
        let w_down = load(&format!("{p}.ffn_down.weight"));

        let mut qs = Vec::with_capacity(seq_len);
        let mut ks = Vec::with_capacity(seq_len);
        let mut vs = Vec::with_capacity(seq_len);
        for (pos, h) in hidden.iter().enumerate() {
            let xn = rmsnorm_f64(h, &attn_norm);
            let mut q = matvec_f64(&wq, n_embd, q_dim, &xn);
            let mut k = matvec_f64(&wk, n_embd, kv_dim, &xn);
            let mut v = matvec_f64(&wv, n_embd, kv_dim, &xn);
            if let Some(ref b) = bq {
                for (d, &bv) in q.iter_mut().zip(b.iter()) {
                    *d += bv;
                }
            }
            if let Some(ref b) = bk {
                for (d, &bv) in k.iter_mut().zip(b.iter()) {
                    *d += bv;
                }
            }
            if let Some(ref b) = bv {
                for (d, &bv) in v.iter_mut().zip(b.iter()) {
                    *d += bv;
                }
            }
            oracle_rope_f64(&mut q, pos, head_dim, freq_base, cfg.rope_mode);
            oracle_rope_f64(&mut k, pos, head_dim, freq_base, cfg.rope_mode);
            qs.push(q);
            ks.push(k);
            vs.push(v);
        }

        let scale = 1.0_f64 / (head_dim as f64).sqrt();
        for t in 0..seq_len {
            let mut attn_out = vec![0.0_f64; q_dim];
            for h in 0..n_heads {
                let kv_h = if striped_gqa {
                    h % n_kv_heads
                } else {
                    h / group_size
                };
                let qh = &qs[t][h * head_dim..(h + 1) * head_dim];
                let scores: Vec<f64> = (0..=t)
                    .map(|s| {
                        let kh = &ks[s][kv_h * head_dim..(kv_h + 1) * head_dim];
                        qh.iter().zip(kh.iter()).map(|(&a, &b)| a * b).sum::<f64>() * scale
                    })
                    .collect();
                let probs = oracle_softmax_f64(&scores);
                let out_h = &mut attn_out[h * head_dim..(h + 1) * head_dim];
                for (s, &w) in probs.iter().enumerate() {
                    let vh = &vs[s][kv_h * head_dim..(kv_h + 1) * head_dim];
                    for d in 0..head_dim {
                        out_h[d] += w * vh[d];
                    }
                }
            }
            let proj = matvec_f64(&wo, q_dim, n_embd, &attn_out);
            for d in 0..n_embd {
                hidden[t][d] += proj[d];
            }
            let fn_in = rmsnorm_f64(&hidden[t], &ffn_norm);
            let gate = matvec_f64(&w_gate, n_embd, ffn_dim, &fn_in);
            let up = matvec_f64(&w_up, n_embd, ffn_dim, &fn_in);
            let swiglu: Vec<f64> = gate
                .iter()
                .zip(up.iter())
                .map(|(&g, &u)| (g / (1.0_f64 + (-g).exp())) * u)
                .collect();
            let ffn_out = matvec_f64(&w_down, ffn_dim, n_embd, &swiglu);
            for d in 0..n_embd {
                hidden[t][d] += ffn_out[d];
            }
        }
    }

    hidden
        .iter()
        .map(|h| {
            let xn = rmsnorm_f64(h, &out_norm);
            matvec_f64(&out_w, n_embd, cfg.vocab_size, &xn)
        })
        .collect()
}

#[derive(Clone, Copy)]
struct GqaTestSpec {
    arch: &'static str,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u64,
    with_bias: bool,
    quant: GgmlType,
    check_striped_divergence: bool,
    n_embd: u64,
    tied_output: bool,
}

fn build_gqa_test_model(spec: GqaTestSpec) -> GgufFile {
    let GqaTestSpec {
        arch,
        n_heads,
        n_kv_heads,
        head_dim,
        with_bias,
        quant,
        n_embd,
        tied_output,
        ..
    } = spec;
    let n_layers: u32 = 2;
    let q_dim = u64::from(n_heads) * head_dim;
    let kv_dim = u64::from(n_kv_heads) * head_dim;
    let ffn_dim: u64 = n_embd.max(128);
    let vocab_size: u64 = 24;

    let mut b = SyntheticGgufBuilder::new()
        .add_kv("general.architecture", GgufValue::String(arch.to_string()))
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
            format!("{arch}.attention.key_length"),
            GgufValue::Uint32(head_dim as u32),
        )
        .add_kv(
            format!("{arch}.attention.layer_norm_rms_epsilon"),
            GgufValue::Float32(if arch == "qwen2" { 1e-6 } else { 1e-5 }),
        )
        .add_kv(
            format!("{arch}.rope.freq_base"),
            GgufValue::Float32(if arch == "qwen2" {
                1_000_000.0
            } else {
                10_000.0
            }),
        )
        .add_kv(format!("{arch}.context_length"), GgufValue::Uint32(64));

    let mut seed = u64::from(n_heads) * 1000 + u64::from(n_kv_heads) * 100 + head_dim;
    let next_w = |seed: &mut u64, len: usize, scale: f32| {
        *seed += 1;
        deterministic_weights(len, *seed, scale)
    };
    let next_norm = |seed: &mut u64, len: usize| -> Vec<f32> {
        *seed += 1;
        deterministic_weights(len, *seed, 0.25)
            .into_iter()
            .map(|v| 1.0 + v)
            .collect()
    };

    let embd = next_w(&mut seed, (n_embd * vocab_size) as usize, 0.15);
    let out_norm = next_norm(&mut seed, n_embd as usize);
    b = b
        .add_tensor_raw(
            "token_embd.weight",
            vec![n_embd, vocab_size],
            quant,
            encode_tensor(&embd, quant),
        )
        .add_tensor_raw(
            "output_norm.weight",
            vec![n_embd],
            GgmlType::F32,
            encode_f32(&out_norm),
        );
    if !tied_output {
        let out_w = next_w(&mut seed, (n_embd * vocab_size) as usize, 0.12);
        b = b.add_tensor_raw(
            "output.weight",
            vec![n_embd, vocab_size],
            quant,
            encode_tensor(&out_w, quant),
        );
    }

    for layer in 0..n_layers {
        let p = format!("blk.{layer}");
        let an = next_norm(&mut seed, n_embd as usize);
        let fn_w = next_norm(&mut seed, n_embd as usize);
        let wq = next_w(&mut seed, (n_embd * q_dim) as usize, 0.12);
        let wk = next_w(&mut seed, (n_embd * kv_dim) as usize, 0.12);
        let wv = next_w(&mut seed, (n_embd * kv_dim) as usize, 0.12);
        let wo = next_w(&mut seed, (q_dim * n_embd) as usize, 0.12);
        let wg = next_w(&mut seed, (n_embd * ffn_dim) as usize, 0.12);
        let wu = next_w(&mut seed, (n_embd * ffn_dim) as usize, 0.12);
        let wd = next_w(&mut seed, (ffn_dim * n_embd) as usize, 0.12);

        b = b
            .add_tensor_raw(
                format!("{p}.attn_norm.weight"),
                vec![n_embd],
                GgmlType::F32,
                encode_f32(&an),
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
                encode_f16(&fn_w),
            )
            .add_tensor_raw(
                format!("{p}.ffn_gate.weight"),
                vec![n_embd, ffn_dim],
                quant,
                encode_tensor(&wg, quant),
            )
            .add_tensor_raw(
                format!("{p}.ffn_up.weight"),
                vec![n_embd, ffn_dim],
                quant,
                encode_tensor(&wu, quant),
            )
            .add_tensor_raw(
                format!("{p}.ffn_down.weight"),
                vec![ffn_dim, n_embd],
                quant,
                encode_tensor(&wd, quant),
            );

        if with_bias {
            let bq = next_w(&mut seed, q_dim as usize, 0.08);
            let bk = next_w(&mut seed, kv_dim as usize, 0.08);
            let bv = next_w(&mut seed, kv_dim as usize, 0.08);
            b = b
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

    GgufFile::from_bytes(b.build_bytes()).expect("synthetic gqa gguf should parse")
}

// ===========================================================================
// 1. Quantization Bit-Exact Audit (`src/quant.rs`)
// ===========================================================================

#[test]
fn q4_0_bit_exact_split_nibble_extremes_negative_zero_and_subnormal_scales() {
    // Test every critical f16 scale bit pattern:
    // +0.0, -0.0, smallest +/- subnormal (2^-24), mid subnormal, max +/- subnormal,
    // min positive normal (2^-14), +/- normal scales, and +/- f16::MAX (65504.0).
    let scale_bits: [u16; 13] = [
        0x0000, // +0.0
        0x8000, // -0.0
        0x0001, // +2^-24 (min positive subnormal)
        0x8001, // -2^-24 (max negative subnormal)
        0x0155, // mid positive subnormal
        0x03FF, // max positive subnormal
        0x83FF, // max negative subnormal
        0x0400, // min positive normal (2^-14)
        0x3400, // +0.25
        0xB800, // -0.5
        0x3C00, // +1.0
        0x7BFF, // +65504.0 (f16::MAX)
        0xFBFF, // -65504.0 (-f16::MAX)
    ];

    // Pack ALL 256 possible nibble-pair byte values (0x00..=0xFF) into 16 Q4_0 blocks (512 elems),
    // exercising every combination of lo in -8..=+7 and hi in -8..=+7.
    let x512 = deterministic_weights(512, 0xA11CE, 1.25);

    for &d_bits in &scale_bits {
        let d_le = d_bits.to_le_bytes();
        let d_oracle = oracle_f16_bits_to_f64(d_bits);

        let mut raw = Vec::with_capacity(16 * Q4_0_BLOCK_BYTES);
        for blk in 0..16u16 {
            raw.extend_from_slice(&d_le);
            for i in 0..16u16 {
                raw.push((blk * 16 + i) as u8);
            }
        }

        let mut deq = vec![0.0_f32; 512];
        dequantize_row_q4_0(&raw, &mut deq);
        let oracle = oracle_dequantize_to_f64(GgmlType::Q4_0, &raw, 512);

        // Bit-exact dequantization verification against clean-room binary16 oracle.
        for idx in 0..512 {
            let blk = idx / 32;
            let lane = idx % 32;
            let byte = if lane < 16 {
                (blk * 16 + lane) as u8
            } else {
                (blk * 16 + (lane - 16)) as u8
            };
            let signed_q = if lane < 16 {
                i32::from(byte & 0x0F) - 8
            } else {
                i32::from(byte >> 4) - 8
            };
            let expected = (d_oracle * f64::from(signed_q)) as f32;
            assert_eq!(
                f64::from(deq[idx]),
                oracle[idx],
                "Q4_0 dequant mismatch at scale=0x{d_bits:04X}, idx={idx}"
            );
            assert_eq!(
                deq[idx], expected,
                "Q4_0 split-nibble exact value mismatch at scale=0x{d_bits:04X}, idx={idx}"
            );
        }

        // Verify extreme -8 and +7 values explicitly in block 0 (byte 0xF0 = lo 0 (-8), hi 15 (+7))
        // and block 15 (byte 0x0F = lo 15 (+7), hi 0 (-8)).
        assert_eq!(deq[0], (d_oracle * -8.0) as f32); // byte 0x00 -> lo=-8
        assert_eq!(deq[16], (d_oracle * -8.0) as f32); // byte 0x00 -> hi=-8
        assert_eq!(deq[15], (d_oracle * 7.0) as f32); // byte 0x0F -> lo=+7
        assert_eq!(deq[31], (d_oracle * -8.0) as f32); // byte 0x0F -> hi=-8
        assert_eq!(deq[15 * 32], (d_oracle * -8.0) as f32); // byte 0xF0 -> lo=-8
        assert_eq!(deq[15 * 32 + 16], (d_oracle * 7.0) as f32); // byte 0xF0 -> hi=+7
        assert_eq!(deq[15 * 32 + 15], (d_oracle * 7.0) as f32); // byte 0xFF -> lo=+7
        assert_eq!(deq[15 * 32 + 31], (d_oracle * 7.0) as f32); // byte 0xFF -> hi=+7

        // One-hot basis probe on block 0 for all 32 positions verifies fused split-nibble indexing.
        let blk0 = &raw[..Q4_0_BLOCK_BYTES];
        for pos in 0..QK4_0 {
            let mut basis = [0.0_f32; QK4_0];
            basis[pos] = 1.0;
            assert_eq!(
                vec_dot_q4_0(blk0, &basis),
                deq[pos],
                "Q4_0 vec_dot basis probe failed at scale=0x{d_bits:04X}, pos={pos}"
            );
        }

        // Dense 512-element dot product vs clean-room f64 oracle (strict relative + L1 tolerance).
        let got_dot = vec_dot_q4_0(&raw, &x512);
        let want_dot = oracle_dot_f64(&oracle, &x512);
        let tol = dot_tolerance(&oracle, &x512, want_dot);
        assert!(
            (f64::from(got_dot) - want_dot).abs() <= tol,
            "Q4_0 dense dot mismatch at scale=0x{d_bits:04X}: got={got_dot:e}, want={want_dot:e}, tol={tol:e}"
        );
    }

    // Regression audit: quantize_row_q4_0 must preserve small non-zero magnitudes via subnormal f16
    // scale fallback instead of underflowing d = max_signed / -8.0 to zero.
    for val in [2e-7_f32, -2e-7_f32, 4e-7_f32, -4e-7_f32] {
        let src = [val; QK4_0];
        let enc = quantize_row_q4_0(&src).unwrap();
        let mut deq = [0.0_f32; QK4_0];
        dequantize_row_q4_0(&enc, &mut deq);
        assert!(
            deq.iter().all(|&v| v != 0.0 && v.signum() == val.signum()),
            "quantize_row_q4_0 wiped subnormal-scale value {val} to {:?}",
            deq[0]
        );
        assert!(
            (deq[0] - val).abs() < 6e-8,
            "quantize_row_q4_0 subnormal accuracy for {val}: got {}",
            deq[0]
        );
    }
}

#[test]
fn q4_k_bit_exact_llamacpp_reference_all_8_sub_blocks_scales_mins_and_vec_dot() {
    // 1. Single-bit isolation across all 96 bits of the 12-byte `scales` array:
    //    verify our `get_scale_min_k4` matches llama.cpp `oracle_get_scale_min_k4` bit-for-bit
    //    and that every single bit maps to exactly one (sub-block, sc/m, bit_pos) with zero bleed.
    for byte_idx in 0..K_SCALE_SIZE {
        for bit in 0..8u8 {
            let mut scales = [0u8; K_SCALE_SIZE];
            scales[byte_idx] = 1u8 << bit;

            let mut total_bits_set = 0u32;
            for j in 0..8 {
                let got = get_scale_min_k4(j, &scales);
                let want = oracle_get_scale_min_k4(j, &scales);
                assert_eq!(
                    got, want,
                    "get_scale_min_k4 bit-isolation mismatch at byte={byte_idx} bit={bit} j={j}"
                );
                assert!(got.0 < 64 && got.1 < 64);
                total_bits_set += got.0.count_ones() + got.1.count_ones();
            }
            assert_eq!(
                total_bits_set, 1,
                "single bit (byte={byte_idx}, bit={bit}) must affect exactly 1 unpacked bit, affected {total_bits_set}"
            );
        }
    }

    // 2. Randomized + boundary exhaustive check of pack_scale_min_k4 <-> oracle_get_scale_min_k4.
    let scale_patterns: [([u8; 8], [u8; 8]); 5] = [
        ([0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0]),
        (
            [63, 63, 63, 63, 63, 63, 63, 63],
            [63, 63, 63, 63, 63, 63, 63, 63],
        ),
        ([1, 2, 4, 8, 16, 32, 48, 63], [63, 48, 32, 16, 8, 4, 2, 1]),
        ([0, 63, 0, 63, 63, 0, 63, 0], [63, 0, 63, 0, 0, 63, 0, 63]),
        (
            [5, 19, 37, 58, 11, 29, 46, 62],
            [61, 43, 25, 13, 54, 38, 21, 7],
        ),
    ];

    let d_dmin_pairs: [(u16, u16); 12] = [
        (0x3C00, 0x3800), // (+1.0, +0.5)
        (0x3000, 0x2C00), // (+0.125, +0.0625)
        (0xB400, 0xBC00), // (-0.25, -1.0)
        (0xB400, 0x3800), // (-0.25, +0.5)
        (0x3400, 0xB800), // (+0.25, -0.5)
        (0x0000, 0x3C00), // (0.0, +1.0)
        (0x3C00, 0x0000), // (+1.0, 0.0)
        (0x0000, 0x8000), // (+0.0, -0.0)
        (0x0001, 0x8001), // (+2^-24 subnormal, -2^-24 subnormal)
        (0x7BFF, 0x0001), // (+65504.0, +2^-24 asymmetric extreme)
        (0x0001, 0x7BFF), // (+2^-24, +65504.0 asymmetric extreme)
        (0x7BFF, 0x7BFF), // (+65504.0, +65504.0)
    ];

    // Diverse 4-bit quants covering 0..=15 across every sub-block and every lane 0..32.
    let mut quants = [0u8; QK_K];
    for (idx, q) in quants.iter_mut().enumerate() {
        *q = ((idx * 7 + (idx / 32) * 3) % 16) as u8;
    }
    let x256 = deterministic_weights(QK_K, 0x0404_CAFE, 1.5);

    for &(sc, m) in &scale_patterns {
        let packed_scales = pack_scale_min_k4(&sc, &m);
        for j in 0..8 {
            assert_eq!(oracle_get_scale_min_k4(j, &packed_scales), (sc[j], m[j]));
        }

        for &(d_bits, dmin_bits) in &d_dmin_pairs {
            let block = encode_q4_k_block(
                f16::from_bits(d_bits),
                f16::from_bits(dmin_bits),
                &sc,
                &m,
                &quants,
            );
            assert_eq!(block.len(), Q4_K_BLOCK_BYTES);

            let mut deq = [0.0_f32; QK_K];
            dequantize_row_q4_k(&block, &mut deq);
            let oracle = oracle_dequantize_q4_k_f64(&block, QK_K);

            for idx in 0..QK_K {
                assert_eq!(
                    deq[idx], oracle[idx] as f32,
                    "Q4_K dequant mismatch d=0x{d_bits:04X} dmin=0x{dmin_bits:04X} idx={idx}"
                );
            }

            // Dense fused vec_dot_q4_k parity with clean-room dequantize_to_f64 (strict relative + L1 tol).
            let fused = vec_dot_q4_k(&block, &x256);
            let want = oracle_dot_f64(&oracle, &x256);
            let tol = dot_tolerance(&oracle, &x256, want);
            assert!(
                (f64::from(fused) - want).abs() <= tol,
                "Q4_K vec_dot mismatch d=0x{d_bits:04X} dmin=0x{dmin_bits:04X}: got={fused:e}, want={want:e}, tol={tol:e}"
            );
        }
    }

    // 3. Exhaustive 256-position one-hot basis probe verifying exact sub-block & nibble routing
    //    across every single element of a Q4_K super-block (both scalar and aarch64 NEON path).
    let (sc_rich, m_rich) = scale_patterns[4];
    let rich_block = encode_q4_k_block(
        f16::from_f32(0.125),
        f16::from_f32(0.0625),
        &sc_rich,
        &m_rich,
        &quants,
    );
    let oracle_rich = oracle_dequantize_q4_k_f64(&rich_block, QK_K);
    for idx in 0..QK_K {
        let mut basis = [0.0_f32; QK_K];
        basis[idx] = 1.0;
        let got = vec_dot_q4_k(&rich_block, &basis);
        assert_eq!(
            f64::from(got),
            oracle_rich[idx],
            "Q4_K one-hot probe mismatch at element {idx} (sub-block {})",
            idx / 32
        );
    }

    // 4. Regression audit: quantize_row_q4_k must preserve small positive sub-blocks (4e-7)
    //    where span / 15.0 < 0.5 * F16_MIN_SUBNORMAL but span >= 0.5 * F16_MIN_SUBNORMAL,
    //    and preserve small-amplitude sub-blocks alongside large sub-blocks in the same super-block.
    let small_4e7 = [4e-7_f32; QK_K];
    let enc_4e7 = quantize_row_q4_k(&small_4e7).unwrap();
    let mut deq_4e7 = [0.0_f32; QK_K];
    dequantize_row_q4_k(&enc_4e7, &mut deq_4e7);
    assert!(
        deq_4e7.iter().all(|&v| v > 0.0 && (v - 4e-7).abs() < 4e-8),
        "quantize_row_q4_k wiped 4e-7 block to {:?}",
        deq_4e7[0]
    );

    let mut mixed_range = [0.0_f32; QK_K];
    mixed_range[..32].fill(1.0);
    mixed_range[32..64].fill(2e-3);
    let enc_mixed = quantize_row_q4_k(&mixed_range).unwrap();
    let mut deq_mixed = [0.0_f32; QK_K];
    dequantize_row_q4_k(&enc_mixed, &mut deq_mixed);
    assert!(
        deq_mixed[32..64].iter().all(|&v| (v - 2e-3).abs() < 5e-4),
        "quantize_row_q4_k wiped small sub-block (2e-3 alongside 1.0) to {:?}",
        deq_mixed[32]
    );

    // 5. Multi-superblock extreme cancellation: blocks 0 & 1 have opposite +/-65504 scales and
    //    cancel identically, leaving only block 2's small signal.
    let mut multi_raw = Vec::with_capacity(3 * Q4_K_BLOCK_BYTES);
    multi_raw.extend_from_slice(&encode_q4_k_block(
        f16::from_bits(0x7BFF),
        f16::ZERO,
        &[63; 8],
        &[0; 8],
        &[15; QK_K],
    ));
    multi_raw.extend_from_slice(&encode_q4_k_block(
        f16::from_bits(0xFBFF),
        f16::ZERO,
        &[63; 8],
        &[0; 8],
        &[15; QK_K],
    ));
    multi_raw.extend_from_slice(&encode_q4_k_block(
        f16::from_f32(0.0625),
        f16::ZERO,
        &[1; 8],
        &[0; 8],
        &[2; QK_K],
    ));
    let x768 = [1.0_f32; 3 * QK_K];
    let got_cancel = vec_dot_q4_k(&multi_raw, &x768);
    let expected_cancel = 0.0625_f64 * 2.0 * (QK_K as f64); // 32.0
    assert!(
        (f64::from(got_cancel) - expected_cancel).abs() < 1e-4,
        "Q4_K multi-block cancellation failed: got={got_cancel}, want={expected_cancel}"
    );

    // 6. Multi-superblock arbitrary-scale Q4_K (512, 768, 1024 elems) mixing signed/subnormal/normal blocks.
    for n_blocks in [2usize, 3, 4] {
        let len = n_blocks * QK_K;
        let mut raw = Vec::with_capacity(n_blocks * Q4_K_BLOCK_BYTES);
        for b in 0..n_blocks {
            let (d_bits, dmin_bits) = d_dmin_pairs[(b * 3 + 1) % d_dmin_pairs.len()];
            let (sc, m) = scale_patterns[(b + 2) % scale_patterns.len()];
            let mut blk_q = [0u8; QK_K];
            for (idx, q) in blk_q.iter_mut().enumerate() {
                *q = ((idx * 11 + b * 5 + 1) % 16) as u8;
            }
            raw.extend_from_slice(&encode_q4_k_block(
                f16::from_bits(d_bits),
                f16::from_bits(dmin_bits),
                &sc,
                &m,
                &blk_q,
            ));
        }
        let x = deterministic_weights(len, 0x4400 + len as u64, 1.25);
        let mut deq = vec![0.0_f32; len];
        dequantize_row_q4_k(&raw, &mut deq);
        let oracle = oracle_dequantize_q4_k_f64(&raw, len);
        for i in 0..len {
            assert_eq!(deq[i], oracle[i] as f32);
        }
        let got = vec_dot_q4_k(&raw, &x);
        let want = oracle_dot_f64(&oracle, &x);
        let tol = dot_tolerance(&oracle, &x, want);
        assert!(
            (f64::from(got) - want).abs() <= tol,
            "Q4_K multi-block len={len}: got={got:e}, want={want:e}, tol={tol:e}"
        );
    }
}

#[test]
fn quant_f32_f16_q8_0_q4_0_q4_k_and_neon_parity_across_varied_lengths() {
    // 1. Exhaustive verification of ALL 63,488 finite IEEE 754 binary16 bit patterns!
    let mut all_f16_bytes = Vec::with_capacity(63_488 * 2);
    let mut all_f16_oracle = Vec::with_capacity(63_488);
    for bits in 0u16..=u16::MAX {
        let exp = (bits >> 10) & 0x1F;
        if exp == 31 {
            continue; // skip +/-Inf and NaN
        }
        all_f16_bytes.extend_from_slice(&bits.to_le_bytes());
        all_f16_oracle.push(oracle_f16_bits_to_f64(bits));
    }
    assert_eq!(all_f16_oracle.len(), 63_488);
    let mut all_f16_deq = vec![0.0_f32; all_f16_oracle.len()];
    dequantize_row_f16(&all_f16_bytes, &mut all_f16_deq);
    for (i, (&got, &want)) in all_f16_deq.iter().zip(all_f16_oracle.iter()).enumerate() {
        assert_eq!(
            f64::from(got),
            want,
            "exhaustive F16 dequant mismatch at finite index {i}"
        );
    }

    // 2. Q8_0 edge cases: i8::MIN (-128), i8::MAX (+127), 0, negative/zero/subnormal f16 scales,
    //    and quantize_row_q8_0 subnormal scale preservation for small non-zero blocks.
    let x32 = deterministic_weights(QK8_0, 0x8080, 1.5);
    for d_bits in [
        0x0000u16, 0x8000, 0x0001, 0x8001, 0x03FF, 0xB800, 0x3C00, 0x7BFF,
    ] {
        let mut blk = [0u8; Q8_0_BLOCK_BYTES];
        blk[0..2].copy_from_slice(&d_bits.to_le_bytes());
        for i in 0..QK8_0 {
            let q: i8 = match i {
                0 => i8::MIN,
                1 => i8::MAX,
                2 => 0,
                3 => -1,
                4 => 1,
                _ => ((i as i32 * 11) % 256 - 128) as i8,
            };
            blk[2 + i] = q as u8;
        }
        let mut deq = [0.0_f32; QK8_0];
        dequantize_row_q8_0(&blk, &mut deq);
        let oracle = oracle_dequantize_to_f64(GgmlType::Q8_0, &blk, QK8_0);
        for i in 0..QK8_0 {
            assert_eq!(
                deq[i], oracle[i] as f32,
                "Q8_0 dequant mismatch d=0x{d_bits:04X} idx={i}"
            );
        }
        let got = vec_dot_q8_0(&blk, &x32);
        let want = oracle_dot_f64(&oracle, &x32);
        let tol = dot_tolerance(&oracle, &x32, want);
        assert!(
            (f64::from(got) - want).abs() <= tol,
            "Q8_0 vec_dot mismatch d=0x{d_bits:04X}: got={got:e}, want={want:e}, tol={tol:e}"
        );
    }

    // Regression audit: quantize_row_q8_0 must preserve small non-zero magnitudes (1e-6 / -1e-6)
    // via subnormal f16 fallback rather than underflowing amax / 127.0 to zero.
    for val in [1e-6_f32, -1e-6_f32, 3e-7_f32, -3e-7_f32] {
        let src = [val; QK8_0];
        let enc = quantize_row_q8_0(&src).unwrap();
        let mut deq = [0.0_f32; QK8_0];
        dequantize_row_q8_0(&enc, &mut deq);
        assert!(
            deq.iter().all(|&v| v != 0.0 && v.signum() == val.signum()),
            "quantize_row_q8_0 wiped subnormal-scale value {val} to {:?}",
            deq[0]
        );
        assert!(
            (deq[0] - val).abs() < 4e-8,
            "quantize_row_q8_0 subnormal accuracy for {val}: got {}",
            deq[0]
        );
    }

    // 3. Varied vector lengths (32, 64, 96, 128, 256, 512, 768, 1024) + unaligned byte offsets
    //    verifying F32, F16, Q8_0, Q4_0, Q4_K (including all aarch64 NEON fast paths) against f64.
    let lengths = [32usize, 64, 96, 128, 256, 512, 768, 1024];
    for &len in &lengths {
        let w = deterministic_weights(len, 1000 + len as u64, 1.75);
        let x = deterministic_weights(len, 9000 + len as u64, 1.25);

        let quant_list: &[GgmlType] = if len.is_multiple_of(QK_K) {
            &[
                GgmlType::F32,
                GgmlType::F16,
                GgmlType::Q8_0,
                GgmlType::Q4_0,
                GgmlType::Q4_K,
            ]
        } else {
            &[GgmlType::F32, GgmlType::F16, GgmlType::Q8_0, GgmlType::Q4_0]
        };

        for &ty in quant_list {
            let encoded = match ty {
                GgmlType::F32 => quantize_row_f32(&w),
                GgmlType::F16 => quantize_row_f16(&w),
                GgmlType::Q8_0 => quantize_row_q8_0(&w).unwrap(),
                GgmlType::Q4_0 => quantize_row_q4_0(&w).unwrap(),
                GgmlType::Q4_K => quantize_row_q4_k(&w).unwrap(),
                _ => unreachable!(),
            };
            let oracle_w = oracle_dequantize_to_f64(ty, &encoded, len);
            let want_dot = oracle_dot_f64(&oracle_w, &x);

            // Check aligned AND misaligned (+1, +2, +3 byte offset) slices to stress NEON unaligned loads.
            for misalign in 0..4usize {
                let mut padded = vec![0xAAu8; misalign + encoded.len() + 3];
                padded[misalign..misalign + encoded.len()].copy_from_slice(&encoded);
                let slice = &padded[misalign..misalign + encoded.len()];

                let mut deq = vec![0.0_f32; len];
                dequantize_row(ty, slice, &mut deq).unwrap();
                for (col, (&g, &o)) in deq.iter().zip(oracle_w.iter()).enumerate() {
                    assert!(
                        (f64::from(g) - o).abs() <= 1e-6 * o.abs().max(1.0),
                        "{ty} len={len} misalign={misalign} col={col}: got={g}, want={o}"
                    );
                }

                let got_dot = vec_dot(ty, slice, &x).unwrap();
                let tol = dot_tolerance(&oracle_w, &x, want_dot);
                assert!(
                    (f64::from(got_dot) - want_dot).abs() <= tol,
                    "{ty} len={len} misalign={misalign}: got={got_dot:e}, want={want_dot:e}, tol={tol:e}"
                );
            }
        }
    }

    // 4. Non-multiple-of-4 SIMD tail lengths for F32 & F16 (exercising NEON scalar remainder loop).
    for len in [1usize, 2, 3, 5, 7, 15, 31, 33, 63, 65, 129] {
        let w = deterministic_weights(len, 50_000 + len as u64, 2.0);
        let x = deterministic_weights(len, 60_000 + len as u64, 2.0);

        let raw_f32 = quantize_row_f32(&w);
        let mut deq_f32 = vec![0.0_f32; len];
        dequantize_row_f32(&raw_f32, &mut deq_f32);
        assert_eq!(deq_f32, w);
        let want32 = oracle_dot_f64(&oracle_dequantize_to_f64(GgmlType::F32, &raw_f32, len), &x);
        assert!((f64::from(vec_dot_f32(&raw_f32, &x)) - want32).abs() < 1e-5);

        let raw_f16 = quantize_row_f16(&w);
        let want16 = oracle_dot_f64(&oracle_dequantize_to_f64(GgmlType::F16, &raw_f16, len), &x);
        assert!((f64::from(vec_dot_f16(&raw_f16, &x)) - want16).abs() < 1e-5);
    }

    // 5. Parallel matvec (>= 64 rows) vs serial vs clean-room f64 across all 5 quants.
    for (ty, ne0, ne1) in [
        (GgmlType::F32, 96usize, 70usize),
        (GgmlType::F16, 128, 70),
        (GgmlType::Q8_0, 256, 70),
        (GgmlType::Q4_0, 512, 70),
        (GgmlType::Q4_K, 768, 70),
    ] {
        let w = deterministic_weights(ne0 * ne1, 777 + ne0 as u64, 1.0);
        let x = deterministic_weights(ne0, 888 + ne0 as u64, 1.0);
        let mut raw = Vec::new();
        for row in w.chunks_exact(ne0) {
            raw.extend_from_slice(&encode_tensor(row, ty));
        }
        let tensor = QuantTensorRef::new(&raw, ty, ne0, ne1).unwrap();
        let serial = with_threads(Some(1), || {
            let mut out = vec![0.0_f32; ne1];
            matvec(&mut out, tensor, &x);
            out
        })
        .unwrap();
        let parallel = with_threads(Some(4), || {
            let mut out = vec![0.0_f32; ne1];
            matvec(&mut out, tensor, &x);
            out
        })
        .unwrap();
        assert_eq!(serial, parallel, "matvec serial != parallel for {ty}");

        for (r, &got) in serial.iter().enumerate() {
            let oracle_row = oracle_dequantize_to_f64(ty, tensor.row_data(r).unwrap(), ne0);
            let want = oracle_dot_f64(&oracle_row, &x);
            let tol = dot_tolerance(&oracle_row, &x, want);
            assert!(
                (f64::from(got) - want).abs() <= tol,
                "matvec {ty} row {r}: got={got:e}, want={want:e}, tol={tol:e}"
            );
        }
    }
}

// ===========================================================================
// 2. Transformer Math Audit (`src/ops.rs`, `src/model/`, `src/sampler.rs`)
// ===========================================================================

#[test]
fn rope_interleaved_and_halfsplit_exact_f64_sin_cos_audit() {
    let positions = [0usize, 1, 17, 511, 4096];
    let freq_bases = [10_000.0_f32, 1_000_000.0_f32];
    let head_dims = [2usize, 4, 16, 64, 128];

    for mode in [RopeMode::Interleaved, RopeMode::HalfSplit] {
        for &freq_base in &freq_bases {
            for &head_dim in &head_dims {
                let n_heads = 4usize;
                let orig = deterministic_weights(n_heads * head_dim, 0x209E + head_dim as u64, 2.0);

                for &pos in &positions {
                    let mut actual = orig.clone();
                    rope_inplace(&mut actual, pos, head_dim, freq_base, mode);

                    let mut expected_f64: Vec<f64> = orig.iter().map(|&v| f64::from(v)).collect();
                    oracle_rope_f64(&mut expected_f64, pos, head_dim, f64::from(freq_base), mode);

                    if pos == 0 {
                        assert_eq!(actual, orig, "pos=0 must be bit-exact identity");
                    }

                    // Coordinate-by-coordinate match against explicit f64 sin/cos formula.
                    for (idx, (&got, &want)) in actual.iter().zip(expected_f64.iter()).enumerate() {
                        let err = (f64::from(got) - want).abs();
                        assert!(
                            err < 1e-6,
                            "RoPE {mode:?} base={freq_base} head_dim={head_dim} pos={pos} idx={idx}: got={got}, want={want}, err={err:.3e}"
                        );
                    }

                    // Exact L2 norm preservation per head.
                    for h in 0..n_heads {
                        let s = h * head_dim;
                        let norm_before: f64 = orig[s..s + head_dim]
                            .iter()
                            .map(|&v| f64::from(v).powi(2))
                            .sum::<f64>()
                            .sqrt();
                        let norm_after: f64 = actual[s..s + head_dim]
                            .iter()
                            .map(|&v| f64::from(v).powi(2))
                            .sum::<f64>()
                            .sqrt();
                        assert!(
                            (norm_after - norm_before).abs() < 1e-5,
                            "RoPE norm drift {mode:?} base={freq_base} head_dim={head_dim} pos={pos}"
                        );
                    }
                }

                // Relative-position dot-product invariance across audit positions:
                // dot(RoPE(q, m), RoPE(k, n)) == dot(RoPE(q, m - n), RoPE(k, 0)).
                let q = deterministic_weights(head_dim, 0x1111 + head_dim as u64, 1.0);
                let k = deterministic_weights(head_dim, 0x2222 + head_dim as u64, 1.0);
                for &(m, n) in &[(4096usize, 511usize), (511, 17), (17, 1)] {
                    let mut qm = q.clone();
                    let mut kn = k.clone();
                    let mut q_rel = q.clone();
                    rope_inplace(&mut qm, m, head_dim, freq_base, mode);
                    rope_inplace(&mut kn, n, head_dim, freq_base, mode);
                    rope_inplace(&mut q_rel, m - n, head_dim, freq_base, mode);

                    let dot_abs: f64 = qm
                        .iter()
                        .zip(kn.iter())
                        .map(|(&a, &b)| f64::from(a) * f64::from(b))
                        .sum();
                    let dot_rel: f64 = q_rel
                        .iter()
                        .zip(k.iter())
                        .map(|(&a, &b)| f64::from(a) * f64::from(b))
                        .sum();
                    assert!(
                        (dot_abs - dot_rel).abs() < 1e-4,
                        "RoPE relative dot invariance failed {mode:?} base={freq_base} hd={head_dim} ({m},{n}): {dot_abs} vs {dot_rel}"
                    );
                }
            }
        }
    }
}

#[test]
fn gqa_attention_all_ratios_1_2_4_8_and_causal_masking_across_kv_reuse_and_reset() {
    // Ratios 1:1, 2:1, 4:1, 8:1 (both 8:1 MQA and 16:2 GQA) across Llama & Qwen2,
    // covering F32, Q8_0, Q4_0, and Q4_K super-blocks, tied & untied output weights,
    // QKV biases, and multi-strip attention accumulation (head_dim=80 and head_dim=130).
    let configs: &[GqaTestSpec] = &[
        GqaTestSpec {
            arch: "llama",
            n_heads: 8,
            n_kv_heads: 8,
            head_dim: 8,
            with_bias: false,
            quant: GgmlType::F32,
            check_striped_divergence: false,
            n_embd: 64,
            tied_output: false,
        }, // 1:1 MHA
        GqaTestSpec {
            arch: "llama",
            n_heads: 8,
            n_kv_heads: 4,
            head_dim: 8,
            with_bias: false,
            quant: GgmlType::F32,
            check_striped_divergence: true,
            n_embd: 64,
            tied_output: false,
        }, // 2:1 GQA
        GqaTestSpec {
            arch: "llama",
            n_heads: 4,
            n_kv_heads: 2,
            head_dim: 16,
            with_bias: false,
            quant: GgmlType::Q4_0,
            check_striped_divergence: true,
            n_embd: 64,
            tied_output: true,
        }, // 2:1 GQA + Q4_0 + tied output
        GqaTestSpec {
            arch: "qwen2",
            n_heads: 8,
            n_kv_heads: 2,
            head_dim: 8,
            with_bias: true,
            quant: GgmlType::F32,
            check_striped_divergence: true,
            n_embd: 64,
            tied_output: false,
        }, // 4:1 GQA + QKV bias + HalfSplit
        GqaTestSpec {
            arch: "qwen2",
            n_heads: 8,
            n_kv_heads: 2,
            head_dim: 32,
            with_bias: true,
            quant: GgmlType::Q4_K,
            check_striped_divergence: true,
            n_embd: 256,
            tied_output: true,
        }, // 4:1 GQA + Q4_K + QKV bias + tied
        GqaTestSpec {
            arch: "llama",
            n_heads: 8,
            n_kv_heads: 1,
            head_dim: 8,
            with_bias: false,
            quant: GgmlType::F32,
            check_striped_divergence: false,
            n_embd: 64,
            tied_output: false,
        }, // 8:1 MQA
        GqaTestSpec {
            arch: "qwen2",
            n_heads: 16,
            n_kv_heads: 2,
            head_dim: 8,
            with_bias: true,
            quant: GgmlType::Q8_0,
            check_striped_divergence: true,
            n_embd: 64,
            tied_output: false,
        }, // 8:1 GQA (2 KV heads) + Q8_0
        GqaTestSpec {
            arch: "llama",
            n_heads: 4,
            n_kv_heads: 1,
            head_dim: 80,
            with_bias: false,
            quant: GgmlType::F32,
            check_striped_divergence: false,
            n_embd: 64,
            tied_output: false,
        }, // 4:1 GQA + 2-strip head_dim=80
        GqaTestSpec {
            arch: "llama",
            n_heads: 4,
            n_kv_heads: 1,
            head_dim: 130,
            with_bias: false,
            quant: GgmlType::F32,
            check_striped_divergence: false,
            n_embd: 64,
            tied_output: false,
        }, // 4:1 GQA + 3-strip head_dim=130
    ];

    let seq_a = [0usize, 3, 7, 12, 19, 2, 15, 8, 21, 5, 11, 4];
    let seq_b = [9usize, 1, 18, 6, 14, 23];

    for &spec in configs {
        let GqaTestSpec {
            arch,
            n_heads,
            n_kv_heads,
            head_dim,
            check_striped_divergence,
            tied_output,
            ..
        } = spec;
        let gguf = build_gqa_test_model(spec);
        let model = LlamaModel::from_gguf(&gguf).unwrap();
        assert_eq!(model.has_tied_output(), tied_output);
        assert_eq!(
            model.config().kv_group_size(),
            (n_heads / n_kv_heads) as usize
        );

        // 1. Differential match against independent clean-room f64 full-sequence oracle.
        let oracle_a = oracle_forward_f64(&gguf, &seq_a, false);
        let mut kv = model.new_kv_cache(16).unwrap();
        let mut scratch = model.new_scratch(16).unwrap();
        let mut last_a = Vec::new();
        for (pos, &tok) in seq_a.iter().enumerate() {
            let logits = model.forward(tok, pos, &mut kv, &mut scratch).unwrap();
            let max_err = logits
                .iter()
                .zip(oracle_a[pos].iter())
                .map(|(&a, &r)| (f64::from(a) - r).abs())
                .fold(0.0_f64, f64::max);
            assert!(
                max_err < 1e-4,
                "GQA {arch} {n_heads}:{n_kv_heads} hd={head_dim} pos={pos}: max_err={max_err:.3e}"
            );
            if pos == seq_a.len() - 1 {
                last_a = logits.to_vec();
            }
        }

        // Prove grouped mapping (h / group_size) vs striped mapping (h % n_kv_heads).
        if check_striped_divergence {
            let striped_oracle = oracle_forward_f64(&gguf, &seq_a, true);
            let striped_diff = last_a
                .iter()
                .zip(striped_oracle[seq_a.len() - 1].iter())
                .map(|(&a, &r)| (f64::from(a) - r).abs())
                .fold(0.0_f64, f64::max);
            assert!(
                striped_diff > 1e-4,
                "Expected grouped vs striped GQA to diverge on {arch} {n_heads}:{n_kv_heads}, got {striped_diff:.3e}"
            );
        }

        // 2. Causal baseline for seq_b in a brand-new KvCache.
        let mut fresh_kv = model.new_kv_cache(16).unwrap();
        let mut fresh_scratch = model.new_scratch(16).unwrap();
        let mut fresh_b_logits = Vec::with_capacity(seq_b.len());
        for (pos, &tok) in seq_b.iter().enumerate() {
            fresh_b_logits.push(
                model
                    .forward(tok, pos, &mut fresh_kv, &mut fresh_scratch)
                    .unwrap()
                    .to_vec(),
            );
        }

        // 3. Causal masking under dirty KvCache REUSE WITHOUT reset():
        //    `kv` still contains all 12 positions of `seq_a`!
        //    Running `seq_b` over positions 0..6 MUST NEVER attend to stale future slots `> pos`.
        for (pos, &tok) in seq_b.iter().enumerate() {
            let logits = model.forward(tok, pos, &mut kv, &mut scratch).unwrap();
            assert_eq!(
                logits,
                fresh_b_logits[pos].as_slice(),
                "Dirty KvCache reuse leaked future position at pos={pos} ({arch} {n_heads}:{n_kv_heads})"
            );
        }

        // 4. Adversarial NaN/+Inf poisoning of EVERY future KV slot (`> pos`) AND every scratch
        //    buffer before each forward step: causal masking must still produce bit-identical logits!
        let kv_dim = model.config().kv_dim();
        let nan_kv = vec![f32::NAN; kv_dim];
        let inf_kv = vec![f32::INFINITY; kv_dim];
        for (pos, &tok) in seq_b.iter().enumerate() {
            for layer in 0..model.config().n_layers {
                for future in (pos + 1)..16 {
                    kv.store(layer, future, &nan_kv, &inf_kv).unwrap();
                }
            }
            scratch.x.fill(f32::NAN);
            scratch.xb.fill(f32::NAN);
            scratch.xb2.fill(f32::NAN);
            scratch.q.fill(f32::NAN);
            scratch.k.fill(f32::NAN);
            scratch.v.fill(f32::NAN);
            scratch.att.fill(f32::NAN);
            scratch.hb.fill(f32::NAN);
            scratch.hb2.fill(f32::NAN);
            scratch.logits.fill(f32::NAN);

            let logits = model.forward(tok, pos, &mut kv, &mut scratch).unwrap();
            assert_eq!(
                logits,
                fresh_b_logits[pos].as_slice(),
                "NaN-poisoned future KV or scratch contaminated pos={pos} ({arch} {n_heads}:{n_kv_heads})"
            );
        }

        // 5. After kv.reset(), every slot is zeroed and replaying seq_b is bit-identical.
        kv.reset();
        for layer in 0..model.config().n_layers {
            for p in 0..16 {
                assert!(kv.keys(layer, p).unwrap().iter().all(|&v| v == 0.0));
                assert!(kv.values(layer, p).unwrap().iter().all(|&v| v == 0.0));
            }
        }
        for (pos, &tok) in seq_b.iter().enumerate() {
            let logits = model.forward(tok, pos, &mut kv, &mut scratch).unwrap();
            assert_eq!(logits, fresh_b_logits[pos].as_slice());
        }
    }
}

#[test]
fn rmsnorm_softmax_swiglu_and_sampler_extreme_numerical_audit() {
    // --- A. RMSNorm: tiny (subnormal / 1e-38 / 1e-20) and huge (1e20 / 1e30 / f32::MAX) ---
    let base = deterministic_weights(64, 0x7777, 1.0);
    let weights = deterministic_weights(64, 0x8888, 1.5);
    let mut unit_out = vec![0.0_f32; 64];
    rmsnorm(&mut unit_out, &base, &weights, 0.0);

    for scale in [
        1e-20_f32, -1e-20_f32, 1e-35_f32, 1e20_f32, -1e20_f32, 1e30_f32,
    ] {
        let scaled: Vec<f32> = base.iter().map(|&v| v * scale).collect();
        let mut out = vec![0.0_f32; 64];
        rmsnorm(&mut out, &scaled, &weights, 0.0);
        let oracle = oracle_rmsnorm_f64(&scaled, &weights, 0.0);
        for i in 0..64 {
            assert!(out[i].is_finite(), "rmsnorm non-finite at scale={scale}");
            assert!(
                (f64::from(out[i]) - oracle[i]).abs() < 1e-5,
                "rmsnorm scale={scale} idx={i}: got={}, want={}",
                out[i],
                oracle[i]
            );
            let expected_scaled = scale.signum() * unit_out[i];
            assert!((out[i] - expected_scaled).abs() < 1e-5);
        }
    }

    // Extreme subnormal f32::from_bits(1) and f32::MAX with both eps=0.0 and eps=1e-5.
    for x_val in [f32::from_bits(1), f32::MIN_POSITIVE, f32::MAX] {
        let x_vec = [x_val; 16];
        let w_vec = [2.5_f32; 16];
        let mut out0 = [0.0_f32; 16];
        rmsnorm(&mut out0, &x_vec, &w_vec, 0.0);
        assert!(
            out0.iter().all(|&v| (v - 2.5).abs() < 1e-6),
            "rmsnorm eps=0 failed for x={x_val:e}: got {:?}",
            out0[0]
        );

        let mut out_eps = [0.0_f32; 16];
        rmsnorm(&mut out_eps, &x_vec, &w_vec, 1e-5);
        let oracle = oracle_rmsnorm_f64(&x_vec, &w_vec, 1e-5);
        for i in 0..16 {
            assert!(out_eps[i].is_finite());
            assert!(
                (f64::from(out_eps[i]) - oracle[i]).abs() <= 1e-6 * oracle[i].abs().max(1.0),
                "rmsnorm eps=1e-5 failed for x={x_val:e}: got={}, want={}",
                out_eps[i],
                oracle[i]
            );
        }
    }

    // --- B. Softmax: +1e4 / -1e4 / identical logits / shift invariance ---
    let mut spread = [1e4_f32, 1e4 - 1.0, 1e4 - 2.0, -1e4];
    let spread_oracle = oracle_softmax_f64(&[1e4, 1e4 - 1.0, 1e4 - 2.0, -1e4]);
    softmax_inplace(&mut spread);
    for (i, (&got, &want)) in spread.iter().zip(spread_oracle.iter()).enumerate() {
        assert!(got.is_finite());
        assert!(
            (f64::from(got) - want).abs() < 1e-6,
            "softmax +1e4/-1e4 idx={i}: got={got}, want={want}"
        );
    }
    assert_eq!(spread[3], 0.0);

    let mut all_neg_1e4 = [-1e4_f32, -1e4 + 0.5, -1e4 + 1.5];
    let neg_oracle = oracle_softmax_f64(&[-1e4, -1e4 + 0.5, -1e4 + 1.5]);
    softmax_inplace(&mut all_neg_1e4);
    for (i, (&got, &want)) in all_neg_1e4.iter().zip(neg_oracle.iter()).enumerate() {
        assert!(
            (f64::from(got) - want).abs() < 1e-6,
            "softmax -1e4 idx={i}: got={got}, want={want}"
        );
    }

    for &constant in &[-1e4_f32, -1.0, 0.0, 1.0, 1e4, f32::MIN, f32::MAX] {
        for len in [1usize, 2, 3, 7, 64, 256] {
            let mut v = vec![constant; len];
            softmax_inplace(&mut v);
            let want = 1.0_f64 / (len as f64);
            for &p in &v {
                assert!(
                    (f64::from(p) - want).abs() < 1e-6,
                    "softmax identical({constant}, len={len}): got={p}, want={want}"
                );
            }
            let sum: f64 = v.iter().map(|&p| f64::from(p)).sum();
            assert!((sum - 1.0).abs() < 1e-5);
        }
    }

    // --- C. SiLU & SwiGLU precision audit (including extreme subnormal-silu * large-up) ---
    let silu_points = [
        -1000.0_f32,
        -110.0,
        -105.0,
        -50.0,
        -10.0,
        -1.0,
        -1e-4,
        0.0,
        1e-4,
        1.0,
        10.0,
        50.0,
        1000.0,
    ];
    for &x in &silu_points {
        let got = silu(x);
        let xf = f64::from(x);
        let want = (xf / (1.0_f64 + (-xf).exp())) as f32;
        assert_eq!(got, want, "silu({x}) exact f64->f32 mismatch");
    }

    // Regression audit: swiglu_inplace must multiply in f64 before casting to f32 so
    // negative gates whose silu(g) is subnormal/underflows in f32 do not lose precision
    // when paired with large `up` values.
    let mut extreme_gate = [-105.0_f32, -110.0_f32, 1.25_f32, -2.75_f32];
    let extreme_up = [1e38_f32, 1e38_f32, 3.5_f32, -4.25_f32];
    let expected_swiglu: Vec<f32> = extreme_gate
        .iter()
        .zip(extreme_up.iter())
        .map(|(&g, &u)| {
            let gf = f64::from(g);
            ((gf / (1.0_f64 + (-gf).exp())) * f64::from(u)) as f32
        })
        .collect();
    swiglu_inplace(&mut extreme_gate, &extreme_up);
    for i in 0..extreme_gate.len() {
        assert!(
            (f64::from(extreme_gate[i]) - f64::from(expected_swiglu[i])).abs()
                <= 1e-6 * f64::from(expected_swiglu[i]).abs().max(1e-12),
            "swiglu_inplace precision loss at idx={i}: got={:e}, want={:e}",
            extreme_gate[i],
            expected_swiglu[i]
        );
    }

    // --- D. Sampler: repeat penalty (+/- logits), top-k/top-p edge cases, and distribution check ---
    let mut pen_logits = [6.0_f32, -6.0, 0.0, -0.0, 0.001, -0.001, 5.0, -5.0];
    // Duplicate IDs (0, 1) in window must only be penalized once; token 6 is outside window (last_n=6).
    let history = [6usize, 0, 1, 2, 3, 4, 5, 0, 1, 999];
    apply_repeat_penalty(&mut pen_logits, &history, 2.0, 9).unwrap();
    assert_eq!(pen_logits[0], 3.0); // +6.0 / 2.0
    assert_eq!(pen_logits[1], -12.0); // -6.0 * 2.0
    assert_eq!(pen_logits[2], 0.0); // +0.0 * 2.0
    assert_eq!(pen_logits[3], 0.0); // -0.0 * 2.0
    assert!((pen_logits[4] - 0.0005).abs() < 1e-8); // +0.001 / 2.0
    assert!((pen_logits[5] - (-0.002)).abs() < 1e-8); // -0.001 * 2.0
    assert_eq!(pen_logits[6], 5.0); // outside trailing 9-token window -> untouched
    assert_eq!(pen_logits[7], -5.0); // never appeared -> untouched

    // Boost (repeat_penalty < 1.0): positive logits increase, negative logits become less negative.
    let mut boost_logits = [4.0_f32, -4.0, 0.0];
    apply_repeat_penalty(&mut boost_logits, &[0, 1, 2], 0.5, 4).unwrap();
    assert_eq!(boost_logits[0], 8.0);
    assert_eq!(boost_logits[1], -2.0);
    assert_eq!(boost_logits[2], 0.0);

    // Greedy tie-breaking + negative-logit repeat penalty flips winner cleanly.
    assert_eq!(argmax_greedy(&[-2.0, -2.0, -3.0]).unwrap(), 0);
    let mut greedy_neg = Sampler::new(SamplerConfig {
        temp: 0.0,
        top_k: 0,
        top_p: 1.0,
        repeat_penalty: 1.5,
        repeat_last_n: 4,
        seed: 1,
    })
    .unwrap();
    assert_eq!(greedy_neg.sample(&[-2.0, -2.5, -10.0], &[0]).unwrap(), 1); // -2.0*1.5=-3.0 < -2.5

    // Top-P edge cases: exact dyadic cutoffs (0.25, 0.5, 0.75) and tiny MIN_POSITIVE top_p.
    let uniform4 = [1.0_f32; 4];
    for (top_p, max_allowed_idx) in [(f32::MIN_POSITIVE, 0usize), (0.25, 0), (0.5, 1), (0.75, 2)] {
        let mut s = Sampler::new(SamplerConfig {
            temp: 1.0,
            top_k: 0,
            top_p,
            repeat_penalty: 1.0,
            repeat_last_n: 0,
            seed: 1234,
        })
        .unwrap();
        for _ in 0..128 {
            let tok = s.sample(&uniform4, &[]).unwrap();
            assert!(
                tok <= max_allowed_idx,
                "top_p={top_p} on uniform4 emitted tok={tok} > {max_allowed_idx}"
            );
        }
    }

    // Regression audit: exact dyadic top_p cutoffs on non-power-of-two uniform distributions
    // (where 1/n rounds down in f64) must NEVER leak an extra token across finite, +inf, or -inf logits.
    for &(n, top_p, expected_keep) in &[
        (12usize, 0.5_f32, 6usize),
        (14, 0.5, 7),
        (20, 0.5, 10),
        (24, 0.25, 6),
        (24, 0.75, 18),
        (30, 0.5, 15),
        (48, 0.5, 24),
        (60, 0.25, 15),
        (60, 0.5, 30),
    ] {
        for &fill in &[0.0_f32, f32::INFINITY, f32::NEG_INFINITY] {
            let uniform = vec![fill; n];
            let mut s = Sampler::new(SamplerConfig {
                temp: 1.0,
                top_k: 0,
                top_p,
                repeat_penalty: 1.0,
                repeat_last_n: 0,
                seed: 202_603,
            })
            .unwrap();
            for _ in 0..128 {
                let tok = s.sample(&uniform, &[]).unwrap();
                assert!(
                    tok < expected_keep,
                    "top_p={top_p} on uniform[{n}] (fill={fill}) leaked tok={tok} >= {expected_keep}"
                );
            }
        }
    }

    // Combined top_k=2 + top_p=0.5 on identical logits [0, 0, 0, 0]:
    // top_k keeps {0, 1} -> probs [0.5, 0.5] -> top_p=0.5 keeps ONLY {0}!
    let mut combo = Sampler::new(SamplerConfig {
        temp: 1.0,
        top_k: 2,
        top_p: 0.5,
        repeat_penalty: 1.0,
        repeat_last_n: 0,
        seed: 55,
    })
    .unwrap();
    for _ in 0..64 {
        assert_eq!(combo.sample(&[0.0; 4], &[]).unwrap(), 0);
    }

    // Statistical distribution check: temperature=0.5 on [0.0, ln(3.0)] gives exact probs [0.1, 0.9].
    let mut dist_sampler = Sampler::new(SamplerConfig {
        temp: 0.5,
        top_k: 0,
        top_p: 1.0,
        repeat_penalty: 1.0,
        repeat_last_n: 0,
        seed: 202_602,
    })
    .unwrap();
    let dist_logits = [0.0_f32, 3.0_f32.ln()];
    let n_draws = 4000usize;
    let mut count_1 = 0usize;
    for _ in 0..n_draws {
        if dist_sampler.sample(&dist_logits, &[]).unwrap() == 1 {
            count_1 += 1;
        }
    }
    let p_hat = (count_1 as f64) / (n_draws as f64);
    let se = (0.9_f64 * 0.1_f64 / (n_draws as f64)).sqrt();
    assert!(
        (p_hat - 0.9).abs() < 4.5 * se,
        "Temperature-scaled distribution drifted: p_hat={p_hat:.4}, expected 0.9000 +/- {:.4}",
        4.5 * se
    );
}

// ===========================================================================
// 3. `fit.rs` Math & Boundary Oracle Audit
// ===========================================================================

#[test]
fn fit_math_exact_f64_oracle_all_contexts_dtypes_and_exact_085_100_boundaries() {
    // 1. Multi-quant synthetic model with exact hand-computable weights and hyperparameters:
    //    n_layers=32, n_embd=4096, n_heads=32, n_kv_heads=8, head_dim=128 (explicit key_length),
    //    vocab_size=128_256 (Llama-3-8B-like layout with small real tensors covering all 5 quants).
    let n_layers: u64 = 32;
    let n_embd: u64 = 4096;
    let n_heads: u64 = 32;
    let n_kv_heads: u64 = 8;
    let head_dim: u64 = 128;
    let vocab_size: u64 = 128_256;

    // Exact expected weight bytes across 5 tensors:
    // - F32 [256]      -> 256 * 4               = 1_024 B
    // - F16 [512]      -> 512 * 2               = 1_024 B
    // - Q8_0 [64, 4]   -> (256 / 32) * 34       =   272 B
    // - Q4_0 [64, 4]   -> (256 / 32) * 18       =   144 B
    // - Q4_K [256, 4]  -> (1024 / 256) * 144    =   576 B
    // Total weights_bytes = 3_040 B, total_params = 2_304.
    let expected_weights_bytes: u64 = 1_024 + 1_024 + 272 + 144 + 576;
    assert_eq!(expected_weights_bytes, 3_040);

    let gguf_bytes = SyntheticGgufBuilder::new()
        .add_kv("general.architecture", GgufValue::String("llama".into()))
        .add_kv("llama.block_count", GgufValue::Uint32(n_layers as u32))
        .add_kv("llama.embedding_length", GgufValue::Uint32(n_embd as u32))
        .add_kv(
            "llama.attention.head_count",
            GgufValue::Uint32(n_heads as u32),
        )
        .add_kv(
            "llama.attention.head_count_kv",
            GgufValue::Uint32(n_kv_heads as u32),
        )
        .add_kv(
            "llama.attention.key_length",
            GgufValue::Uint32(head_dim as u32),
        )
        .add_kv("llama.vocab_size", GgufValue::Uint32(vocab_size as u32))
        .add_tensor_raw("t_f32", vec![256], GgmlType::F32, vec![0u8; 1_024])
        .add_tensor_raw("t_f16", vec![512], GgmlType::F16, vec![0u8; 1_024])
        .add_tensor_raw("t_q8", vec![64, 4], GgmlType::Q8_0, vec![0u8; 272])
        .add_tensor_raw("t_q4", vec![64, 4], GgmlType::Q4_0, vec![0u8; 144])
        .add_tensor_raw("t_q4k", vec![256, 4], GgmlType::Q4_K, vec![0u8; 576])
        .build_bytes();
    let gguf = GgufFile::from_bytes(gguf_bytes).unwrap();

    for batch_size in [1usize, 4] {
        let ram_gb = 16.0_f64;
        let headroom_pct = 75.0_f64;
        let bw_gbs = 200.0_f64;
        let report = calculate_fit(
            &gguf,
            &FitOptions {
                ram_gb: Some(ram_gb),
                headroom_pct: Some(headroom_pct),
                bandwidth_gbs: Some(bw_gbs),
                batch_size,
            },
        )
        .unwrap();

        assert_eq!(report.model.weights_bytes, expected_weights_bytes);
        assert_eq!(report.model.total_params, 2_304);
        let expected_target = (ram_gb * BYTES_PER_GIB) as u64; // 16 GiB
        let expected_budget = (expected_target * 75) / 100; // 12 GiB
        assert_eq!(report.target_ram_bytes, expected_target);
        assert_eq!(report.safe_budget_bytes, expected_budget);

        let expected_tok_s = bw_gbs / ((expected_weights_bytes as f64) / BYTES_PER_GB);
        assert!(
            (report.theoretical_decode_tok_s.unwrap() - expected_tok_s).abs()
                <= 1e-9 * expected_tok_s
        );

        // Verify EVERY SINGLE ONE of the 7 context lengths x 3 KV dtypes against independent f64 oracle!
        assert_eq!(report.matrix.len(), CONTEXT_LENGTHS.len());
        for (row, &ctx) in report.matrix.iter().zip(CONTEXT_LENGTHS.iter()) {
            assert_eq!(row.ctx_len, ctx);
            let oracle_scratch = (batch_size as f64) * (n_embd as f64) * 4.0 * 6.0
                + (vocab_size as f64) * 4.0
                + (n_heads as f64) * (ctx as f64) * 4.0;
            assert_eq!(
                scratch_bytes(batch_size, n_embd, vocab_size, n_heads, ctx).unwrap(),
                oracle_scratch as u64
            );

            assert_eq!(row.entries.len(), 3);
            for (entry, &(dtype, bpe)) in row.entries.iter().zip(
                [
                    (KvDtype::F16, 2.0_f64),
                    (KvDtype::Q8_0, 34.0_f64 / 32.0),
                    (KvDtype::Q4_0, 18.0_f64 / 32.0),
                ]
                .iter(),
            ) {
                assert_eq!(entry.kv_dtype, dtype);
                let oracle_kv = 2.0_f64
                    * (n_layers as f64)
                    * (n_kv_heads as f64)
                    * (head_dim as f64)
                    * (ctx as f64)
                    * bpe;
                assert_eq!(entry.kv_cache_bytes, oracle_kv as u64);
                assert_eq!(
                    kv_cache_bytes(n_layers, n_kv_heads, head_dim, ctx, dtype).unwrap(),
                    oracle_kv as u64
                );
                assert_eq!(entry.scratch_bytes, oracle_scratch as u64);
                let oracle_total =
                    expected_weights_bytes + (oracle_kv as u64) + (oracle_scratch as u64);
                assert_eq!(entry.total_bytes, oracle_total);

                let expected_verdict =
                    if u128::from(oracle_total) * 100 <= u128::from(expected_budget) * 85 {
                        FitVerdict::Fits
                    } else if oracle_total <= expected_budget {
                        FitVerdict::Tight
                    } else {
                        FitVerdict::Oom
                    };
                assert_eq!(entry.verdict, expected_verdict);
            }
        }
    }

    // 2. Exact 0.85 and 1.00 verdict boundaries (including tricky IEEE 754 multiples like 60, 200,
    //    60 GiB, and > 2^53) plus end-to-end calculate_fit boundary checks.
    for budget in [20_u64, 60, 100, 1_000, 60 * (1u64 << 30), 20 * (1u64 << 54)] {
        let exact_85 = ((u128::from(budget) * 85) / 100) as u64;
        assert_eq!(u128::from(exact_85) * 100, u128::from(budget) * 85);
        assert_eq!(classify_verdict(exact_85, budget), FitVerdict::Fits);
        assert_eq!(classify_verdict(exact_85 + 1, budget), FitVerdict::Tight);
        assert_eq!(classify_verdict(budget, budget), FitVerdict::Tight);
        assert_eq!(classify_verdict(budget + 1, budget), FitVerdict::Oom);
    }
    assert_eq!(classify_verdict(0, 0), FitVerdict::Fits);
    assert_eq!(classify_verdict(1, 0), FitVerdict::Oom);

    // End-to-end exact 0.85 and 1.00 boundary check through calculate_fit():
    // Extract exact total_bytes at ctx=2048 F16 KV, then set target RAM at headroom=100% so
    // safe_budget equals total_bytes (exact 1.00 -> TIGHT), total_bytes - 1 (OOM),
    // and exact total_bytes / 0.85 (exact 0.85 -> FITS).
    let probe = calculate_fit(
        &gguf,
        &FitOptions {
            ram_gb: Some(16.0),
            headroom_pct: Some(100.0),
            ..Default::default()
        },
    )
    .unwrap();
    let total_2k_f16 = probe.matrix[0].entries[0].total_bytes;

    // Exact 1.00 boundary via ram_gb = total / 2^30 (total_2k_f16 is ~269 MiB < 2^53, exact round-trip).
    let exact_100 = calculate_fit(
        &gguf,
        &FitOptions {
            ram_gb: Some((total_2k_f16 as f64) / BYTES_PER_GIB),
            headroom_pct: Some(100.0),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(exact_100.safe_budget_bytes, total_2k_f16);
    assert_eq!(exact_100.matrix[0].entries[0].verdict, FitVerdict::Tight);

    // 1 byte below 1.00 boundary -> OOM.
    let below_100 = calculate_fit(
        &gguf,
        &FitOptions {
            ram_gb: Some(((total_2k_f16 - 1) as f64) / BYTES_PER_GIB),
            headroom_pct: Some(100.0),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(below_100.safe_budget_bytes, total_2k_f16 - 1);
    assert_eq!(below_100.matrix[0].entries[0].verdict, FitVerdict::Oom);

    // Exact 0.85 boundary using headroom_pct = 85.0 with target_ram such that
    // total_bytes == safe_budget * 0.85: construct a tiny model whose 2k F16 total is divisible by 17.
    // Even simpler: compute ceil(total * 100 / 85) and verify exact 85% via a 17-divisible model.
    // Here total_2k_f16 = 3040 + 268_435_456 + 873_472 = 269_311_968.
    // Add padding tensor of `pad` F32 elements so total_2k_f16 % 17 == 0 -> exact 0.85 budget!
    let rem = total_2k_f16 % 17;
    // Each F32 element adds 4 bytes; find k in 0..17 such that (rem + 4*k) % 17 == 0.
    let pad_elems = (0u64..17).find(|&k| (rem + 4 * k) % 17 == 0).unwrap();
    let exact85_bytes = SyntheticGgufBuilder::new()
        .add_kv("general.architecture", GgufValue::String("llama".into()))
        .add_kv("llama.block_count", GgufValue::Uint32(n_layers as u32))
        .add_kv("llama.embedding_length", GgufValue::Uint32(n_embd as u32))
        .add_kv(
            "llama.attention.head_count",
            GgufValue::Uint32(n_heads as u32),
        )
        .add_kv(
            "llama.attention.head_count_kv",
            GgufValue::Uint32(n_kv_heads as u32),
        )
        .add_kv(
            "llama.attention.key_length",
            GgufValue::Uint32(head_dim as u32),
        )
        .add_kv("llama.vocab_size", GgufValue::Uint32(vocab_size as u32))
        .add_tensor_raw(
            "t_f32",
            vec![256 + pad_elems],
            GgmlType::F32,
            vec![0u8; ((256 + pad_elems) * 4) as usize],
        )
        .add_tensor_raw("t_f16", vec![512], GgmlType::F16, vec![0u8; 1_024])
        .add_tensor_raw("t_q8", vec![64, 4], GgmlType::Q8_0, vec![0u8; 272])
        .add_tensor_raw("t_q4", vec![64, 4], GgmlType::Q4_0, vec![0u8; 144])
        .add_tensor_raw("t_q4k", vec![256, 4], GgmlType::Q4_K, vec![0u8; 576])
        .build_bytes();
    let gguf_85 = GgufFile::from_bytes(exact85_bytes).unwrap();
    let total_div17 = total_2k_f16 + pad_elems * 4;
    assert_eq!(total_div17 % 17, 0);
    let exact_85_budget = (total_div17 / 17) * 20;

    let at_85 = calculate_fit(
        &gguf_85,
        &FitOptions {
            ram_gb: Some((exact_85_budget as f64) / BYTES_PER_GIB),
            headroom_pct: Some(100.0),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(at_85.safe_budget_bytes, exact_85_budget);
    assert_eq!(at_85.matrix[0].entries[0].total_bytes, total_div17);
    assert_eq!(at_85.matrix[0].entries[0].verdict, FitVerdict::Fits);

    let just_over_85 = calculate_fit(
        &gguf_85,
        &FitOptions {
            ram_gb: Some(((exact_85_budget - 1) as f64) / BYTES_PER_GIB),
            headroom_pct: Some(100.0),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(just_over_85.matrix[0].entries[0].verdict, FitVerdict::Tight);

    // 3. Regression audit: compute_safe_budget must be exact across ALL 9,999 two-decimal
    //    percentages (0.01%..99.99%, including 75.1%, 85.1%, 0.29%, 0.57%) AND exact for
    //    non-hundredth binary floats like 75.125% even when target_ram_bytes > 2^53.
    let gib = 1024_u64 * 1024 * 1024;
    for k in 1u128..10_000 {
        let pct = (k as f64) / 100.0;
        for &ram in &[10_000_u64, 100 * gib, (1u64 << 60) + 1000] {
            let want = ((u128::from(ram) * k) / 10_000) as u64;
            let got = compute_safe_budget(ram, pct);
            assert_eq!(
                got, want,
                "compute_safe_budget({ram}, {pct}%) lost precision: got={got}, want={want}"
            );
        }
    }

    // Exact binary float 75.125% = 601/800 at > 2^53 where f64 cast loses hundreds of bytes.
    let huge_ram = (1u64 << 60) + 1000;
    let exact_75_125 = ((u128::from(huge_ram) * 601) / 800) as u64;
    assert_eq!(
        compute_safe_budget(huge_ram, 75.125),
        exact_75_125,
        "compute_safe_budget must stay exact above 2^53 for non-hundredth percentages"
    );
}
