#![allow(dead_code)]

use std::fs;
use std::path::{Path, PathBuf};

use ggufkit::gguf::{GgmlType, GgufValue, GgufValueType, DEFAULT_ALIGNMENT, GGUF_MAGIC};
use half::f16;

struct SyntheticTensor {
    name: String,
    dims: Vec<u64>,
    ggml_type: GgmlType,
    offset: Option<u64>,
    data: Vec<u8>,
}

/// Deterministic builder for offline synthetic GGUF v2/v3 files.
pub struct SyntheticGgufBuilder {
    version: u32,
    alignment: Option<u32>,
    kvs: Vec<(String, GgufValue)>,
    tensors: Vec<SyntheticTensor>,
}

impl Default for SyntheticGgufBuilder {
    fn default() -> Self {
        Self::new()
    }
}

impl SyntheticGgufBuilder {
    pub fn new() -> Self {
        Self {
            version: 3,
            alignment: None,
            kvs: Vec::new(),
            tensors: Vec::new(),
        }
    }

    pub fn version(mut self, version: u32) -> Self {
        self.version = version;
        self
    }

    pub fn alignment(mut self, alignment: u32) -> Self {
        self.alignment = Some(alignment);
        self
    }

    pub fn add_kv(mut self, key: impl Into<String>, value: GgufValue) -> Self {
        self.kvs.push((key.into(), value));
        self
    }

    pub fn add_tensor_raw(
        mut self,
        name: impl Into<String>,
        dims: Vec<u64>,
        ggml_type: GgmlType,
        data: Vec<u8>,
    ) -> Self {
        self.tensors.push(SyntheticTensor {
            name: name.into(),
            dims,
            ggml_type,
            offset: None,
            data,
        });
        self
    }

    pub fn add_tensor_at_offset(
        mut self,
        name: impl Into<String>,
        dims: Vec<u64>,
        ggml_type: GgmlType,
        offset: u64,
        data: Vec<u8>,
    ) -> Self {
        self.tensors.push(SyntheticTensor {
            name: name.into(),
            dims,
            ggml_type,
            offset: Some(offset),
            data,
        });
        self
    }

    pub fn build_bytes(&self) -> Vec<u8> {
        let mut all_kvs = self.kvs.clone();
        if let Some(align) = self.alignment {
            if !all_kvs.iter().any(|(k, _)| k == "general.alignment") {
                all_kvs.push(("general.alignment".to_string(), GgufValue::Uint32(align)));
            }
        }

        let align_usize = self.alignment.unwrap_or(DEFAULT_ALIGNMENT as u32) as usize;
        let effective_align = if align_usize > 0 && align_usize.is_power_of_two() {
            align_usize
        } else {
            DEFAULT_ALIGNMENT
        };

        let mut offsets = Vec::with_capacity(self.tensors.len());
        let mut cursor = 0usize;
        for tensor in &self.tensors {
            let off = match tensor.offset {
                Some(explicit) => explicit,
                None => {
                    let aligned = align_up_usize(cursor, effective_align);
                    cursor = aligned.saturating_add(tensor.data.len());
                    aligned as u64
                }
            };
            offsets.push(off);
        }

        let mut buf = Vec::new();
        buf.extend_from_slice(&GGUF_MAGIC);
        buf.extend_from_slice(&self.version.to_le_bytes());
        buf.extend_from_slice(&(self.tensors.len() as u64).to_le_bytes());
        buf.extend_from_slice(&(all_kvs.len() as u64).to_le_bytes());

        for (key, value) in &all_kvs {
            write_gguf_string(&mut buf, key);
            buf.extend_from_slice(&(value.value_type() as u32).to_le_bytes());
            write_gguf_value(&mut buf, value);
        }

        for (tensor, &offset) in self.tensors.iter().zip(offsets.iter()) {
            write_gguf_string(&mut buf, &tensor.name);
            buf.extend_from_slice(&(tensor.dims.len() as u32).to_le_bytes());
            for &dim in &tensor.dims {
                buf.extend_from_slice(&dim.to_le_bytes());
            }
            buf.extend_from_slice(&(tensor.ggml_type as u32).to_le_bytes());
            buf.extend_from_slice(&offset.to_le_bytes());
        }

        let data_start = align_up_usize(buf.len(), effective_align);
        buf.resize(data_start, 0);

        for (tensor, &offset) in self.tensors.iter().zip(offsets.iter()) {
            let abs_start = data_start + offset as usize;
            let abs_end = abs_start + tensor.data.len();
            if buf.len() < abs_end {
                buf.resize(abs_end, 0);
            }
            buf[abs_start..abs_end].copy_from_slice(&tensor.data);
        }

        buf
    }

    pub fn write_to_dir(&self, dir: &Path, filename: &str) -> PathBuf {
        let path = dir.join(filename);
        let bytes = self.build_bytes();
        fs::write(&path, bytes).expect("failed to write synthetic gguf");
        path
    }
}

fn align_up_usize(offset: usize, alignment: usize) -> usize {
    let mask = alignment - 1;
    (offset + mask) & !mask
}

pub fn write_gguf_string(buf: &mut Vec<u8>, s: &str) {
    buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
}

pub fn write_gguf_value(buf: &mut Vec<u8>, value: &GgufValue) {
    match value {
        GgufValue::Uint8(v) => buf.push(*v),
        GgufValue::Int8(v) => buf.extend_from_slice(&v.to_le_bytes()),
        GgufValue::Uint16(v) => buf.extend_from_slice(&v.to_le_bytes()),
        GgufValue::Int16(v) => buf.extend_from_slice(&v.to_le_bytes()),
        GgufValue::Uint32(v) => buf.extend_from_slice(&v.to_le_bytes()),
        GgufValue::Int32(v) => buf.extend_from_slice(&v.to_le_bytes()),
        GgufValue::Float32(v) => buf.extend_from_slice(&v.to_le_bytes()),
        GgufValue::Bool(v) => buf.push(u8::from(*v)),
        GgufValue::String(s) => write_gguf_string(buf, s),
        GgufValue::Array(items) => {
            let elem_type = items
                .first()
                .map(GgufValue::value_type)
                .unwrap_or(GgufValueType::Uint32);
            buf.extend_from_slice(&(elem_type as u32).to_le_bytes());
            buf.extend_from_slice(&(items.len() as u64).to_le_bytes());
            for item in items {
                write_gguf_value(buf, item);
            }
        }
        GgufValue::Uint64(v) => buf.extend_from_slice(&v.to_le_bytes()),
        GgufValue::Int64(v) => buf.extend_from_slice(&v.to_le_bytes()),
        GgufValue::Float64(v) => buf.extend_from_slice(&v.to_le_bytes()),
    }
}

pub fn deterministic_weights(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut state = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        let unit = ((z >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0;
        out.push(unit * scale);
    }
    out
}

pub fn encode_f32(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 4);
    for &v in values {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

pub fn encode_f16(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 2);
    for &v in values {
        out.extend_from_slice(&f16::from_f32(v).to_le_bytes());
    }
    out
}

pub fn encode_q8_0(values: &[f32]) -> Vec<u8> {
    assert_eq!(
        values.len() % 32,
        0,
        "Q8_0 input length must be a multiple of 32"
    );
    let mut out = Vec::with_capacity((values.len() / 32) * 34);
    for block in values.as_chunks::<32>().0 {
        let amax = block.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        let d_f16 = f16::from_f32(amax / 127.0);
        let d = d_f16.to_f32();
        let inv_d = if d == 0.0 { 0.0 } else { 1.0 / d };
        out.extend_from_slice(&d_f16.to_le_bytes());
        for &v in block {
            let q = (v * inv_d).round().clamp(-127.0, 127.0) as i8;
            out.push(q as u8);
        }
    }
    out
}

/// Encodes `values` as GGML `Q4_0` using split-nibble layout:
/// indices `0..16` in low nibbles, indices `16..32` in high nibbles.
pub fn encode_q4_0(values: &[f32]) -> Vec<u8> {
    assert_eq!(
        values.len() % 32,
        0,
        "Q4_0 input length must be a multiple of 32"
    );
    let mut out = Vec::with_capacity((values.len() / 32) * 18);
    for block in values.as_chunks::<32>().0 {
        let mut amax = 0.0f32;
        let mut max_signed = 0.0f32;
        for &v in block {
            if v.abs() > amax {
                amax = v.abs();
                max_signed = v;
            }
        }
        let d_f16 = f16::from_f32(max_signed / -8.0);
        let d = d_f16.to_f32();
        let inv_d = if d == 0.0 { 0.0 } else { 1.0 / d };
        out.extend_from_slice(&d_f16.to_le_bytes());
        for i in 0..16 {
            let q_lo = ((block[i] * inv_d + 8.5) as i32).clamp(0, 15) as u8;
            let q_hi = ((block[i + 16] * inv_d + 8.5) as i32).clamp(0, 15) as u8;
            out.push((q_lo & 0x0F) | ((q_hi & 0x0F) << 4));
        }
    }
    out
}

/// Encodes `values` as GGML `Q4_K` super-blocks (256 elems / 144 bytes).
pub fn encode_q4_k(values: &[f32]) -> Vec<u8> {
    assert_eq!(
        values.len() % 256,
        0,
        "Q4_K input length must be a multiple of 256"
    );
    let mut out = Vec::with_capacity((values.len() / 256) * 144);
    for super_block in values.as_chunks::<256>().0 {
        let mut sub_scales = [0.0f32; 8];
        let mut sub_mins = [0.0f32; 8];
        let mut max_scale = 0.0f32;
        let mut max_min = 0.0f32;

        for (j, sub) in super_block.as_chunks::<32>().0.iter().enumerate() {
            let mut min_v = 0.0f32;
            let mut max_v = sub[0];
            for &v in sub {
                if v < min_v {
                    min_v = v;
                }
                if v > max_v {
                    max_v = v;
                }
            }
            let m = -min_v;
            let sc = ((max_v - min_v) / 15.0).max(0.0);
            sub_scales[j] = sc;
            sub_mins[j] = m;
            if sc > max_scale {
                max_scale = sc;
            }
            if m > max_min {
                max_min = m;
            }
        }

        let d_f16 = f16::from_f32(max_scale / 63.0);
        let dmin_f16 = f16::from_f32(max_min / 63.0);
        let d = d_f16.to_f32();
        let dmin = dmin_f16.to_f32();

        let mut sc_q = [0u8; 8];
        let mut mn_q = [0u8; 8];
        for j in 0..8 {
            sc_q[j] = if d == 0.0 {
                0
            } else {
                (sub_scales[j] / d).round().clamp(0.0, 63.0) as u8
            };
            mn_q[j] = if dmin == 0.0 {
                0
            } else {
                (sub_mins[j] / dmin).round().clamp(0.0, 63.0) as u8
            };
        }

        let mut scales = [0u8; 12];
        for j in 0..4 {
            scales[j] = sc_q[j] & 63;
            scales[j + 4] = mn_q[j] & 63;
        }
        for j in 4..8 {
            scales[j + 4] = (sc_q[j] & 0x0F) | ((mn_q[j] & 0x0F) << 4);
            scales[j - 4] |= (sc_q[j] >> 4) << 6;
            scales[j] |= (mn_q[j] >> 4) << 6;
        }

        out.extend_from_slice(&d_f16.to_le_bytes());
        out.extend_from_slice(&dmin_f16.to_le_bytes());
        out.extend_from_slice(&scales);

        let mut qs = [0u8; 128];
        for chunk in 0..4 {
            let b0 = 2 * chunk;
            let b1 = b0 + 1;
            let s0 = d * f32::from(sc_q[b0]);
            let m0 = dmin * f32::from(mn_q[b0]);
            let s1 = d * f32::from(sc_q[b1]);
            let m1 = dmin * f32::from(mn_q[b1]);

            for l in 0..32 {
                let v0 = super_block[b0 * 32 + l];
                let v1 = super_block[b1 * 32 + l];
                let q0 = if s0 == 0.0 {
                    0
                } else {
                    ((v0 + m0) / s0).round().clamp(0.0, 15.0) as u8
                };
                let q1 = if s1 == 0.0 {
                    0
                } else {
                    ((v1 + m1) / s1).round().clamp(0.0, 15.0) as u8
                };
                qs[chunk * 32 + l] = (q0 & 0x0F) | ((q1 & 0x0F) << 4);
            }
        }
        out.extend_from_slice(&qs);
    }
    out
}

pub fn encode_tensor(values: &[f32], ggml_type: GgmlType) -> Vec<u8> {
    match ggml_type {
        GgmlType::F32 => encode_f32(values),
        GgmlType::F16 => encode_f16(values),
        GgmlType::Q8_0 => encode_q8_0(values),
        GgmlType::Q4_0 => encode_q4_0(values),
        GgmlType::Q4_K => encode_q4_k(values),
        other => panic!("synthetic encoder does not support {other}"),
    }
}

fn tiny_vocab(vocab_size: usize) -> Vec<GgufValue> {
    let base = [
        "<s>", "</s>", "▁hello", "▁world", "▁rust", "▁is", "▁fast", "▁safe", "!", ".", ",", "?",
        "a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k", "l", "m", "n", "o", "p", "q", "r",
        "s", "t",
    ];
    (0..vocab_size)
        .map(|i| {
            let s = base
                .get(i)
                .map(|t| (*t).to_string())
                .unwrap_or_else(|| format!("tok{i}"));
            GgufValue::String(s)
        })
        .collect()
}

/// Builds a valid synthetic 2-layer Llama GGUF v3 file in memory.
pub fn build_tiny_llama_gguf(quant: GgmlType, tied_output: bool) -> Vec<u8> {
    build_tiny_model_gguf("llama", quant, false, tied_output)
}

/// Builds a valid synthetic 2-layer Qwen2 GGUF v3 file in memory.
pub fn build_tiny_qwen2_gguf(quant: GgmlType, with_qkv_bias: bool, tied_output: bool) -> Vec<u8> {
    build_tiny_model_gguf("qwen2", quant, with_qkv_bias, tied_output)
}

fn build_tiny_model_gguf(
    arch: &str,
    quant: GgmlType,
    with_qkv_bias: bool,
    tied_output: bool,
) -> Vec<u8> {
    let n_embd: u64 = if quant == GgmlType::Q4_K { 256 } else { 64 };
    let n_layers: u32 = 2;
    let n_heads: u32 = 4;
    let n_kv_heads: u32 = 2;
    let head_dim: u64 = n_embd / u64::from(n_heads);
    let kv_dim: u64 = head_dim * u64::from(n_kv_heads);
    let ffn_dim: u64 = n_embd * 2;
    let vocab_size: u64 = 32;
    let ctx_len: u32 = 128;

    let tok_model = if arch == "qwen2" { "gpt2" } else { "llama" };
    let tokens = tiny_vocab(vocab_size as usize);
    let token_types: Vec<GgufValue> = (0..vocab_size)
        .map(|i| GgufValue::Int32(if i < 2 { 3 } else { 1 }))
        .collect();
    let scores: Vec<GgufValue> = (0..vocab_size)
        .map(|i| GgufValue::Float32(-(i as f32) * 0.1))
        .collect();

    let mut builder = SyntheticGgufBuilder::new()
        .add_kv("general.architecture", GgufValue::String(arch.to_string()))
        .add_kv(
            "general.name",
            GgufValue::String(format!("synthetic-{arch}-tiny")),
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
            GgufValue::Float32(10000.0),
        )
        .add_kv(format!("{arch}.context_length"), GgufValue::Uint32(ctx_len))
        .add_kv(
            "tokenizer.ggml.model",
            GgufValue::String(tok_model.to_string()),
        )
        .add_kv("tokenizer.ggml.tokens", GgufValue::Array(tokens))
        .add_kv("tokenizer.ggml.token_type", GgufValue::Array(token_types))
        .add_kv("tokenizer.ggml.bos_token_id", GgufValue::Uint32(0))
        .add_kv("tokenizer.ggml.eos_token_id", GgufValue::Uint32(1))
        .add_kv("tokenizer.ggml.add_bos_token", GgufValue::Bool(true));

    if tok_model == "llama" {
        builder = builder.add_kv("tokenizer.ggml.scores", GgufValue::Array(scores));
    } else {
        builder = builder.add_kv(
            "tokenizer.ggml.merges",
            GgufValue::Array(vec![GgufValue::String("a b".to_string())]),
        );
    }

    let mut seed = 1u64;
    let mut next_weights = |len: usize, scale: f32| {
        seed += 1;
        deterministic_weights(len, seed, scale)
    };

    let embd = next_weights((n_embd * vocab_size) as usize, 0.05);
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
        let out_w = next_weights((n_embd * vocab_size) as usize, 0.05);
        builder = builder.add_tensor_raw(
            "output.weight",
            vec![n_embd, vocab_size],
            quant,
            encode_tensor(&out_w, quant),
        );
    }

    for layer in 0..n_layers {
        let prefix = format!("blk.{layer}");
        let norm_ones = vec![1.0f32; n_embd as usize];
        builder = builder.add_tensor_raw(
            format!("{prefix}.attn_norm.weight"),
            vec![n_embd],
            GgmlType::F32,
            encode_f32(&norm_ones),
        );

        let wq = next_weights((n_embd * n_embd) as usize, 0.05);
        let wk = next_weights((n_embd * kv_dim) as usize, 0.05);
        let wv = next_weights((n_embd * kv_dim) as usize, 0.05);
        let wo = next_weights((n_embd * n_embd) as usize, 0.05);
        builder = builder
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

        let w_gate = next_weights((n_embd * ffn_dim) as usize, 0.05);
        let w_up = next_weights((n_embd * ffn_dim) as usize, 0.05);
        let w_down = next_weights((ffn_dim * n_embd) as usize, 0.05);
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
