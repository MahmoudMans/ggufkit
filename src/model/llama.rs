//! Zero-copy Llama and Qwen2 transformer weights, pre-allocated scratch buffers,
//! and zero-allocation per-token CPU forward pass with Grouped-Query Attention (GQA).

use std::mem::size_of;

use crate::error::{GgufError, Result};
use crate::gguf::GgufFile;
use crate::model::config::ModelConfig;
use crate::model::kv_cache::KvCache;
use crate::ops;
use crate::quant::QuantTensorRef;

/// Stack strip width for zero-allocation `f64` value accumulation in attention.
const ATTN_ACCUM_STRIP: usize = 64;

/// Per-layer weights for a Llama or Qwen2 transformer decoder block.
///
/// Large 2D projection matrices remain zero-copy [`QuantTensorRef`] views directly
/// inside the memory-mapped GGUF buffer; small 1D norm and optional QKV bias vectors
/// are dequantized once at load time so the hot loop stays safe and allocation-free.
#[derive(Debug, Clone)]
pub struct LayerWeights<'a> {
    attn_norm: Vec<f32>,
    attn_q: QuantTensorRef<'a>,
    attn_k: QuantTensorRef<'a>,
    attn_v: QuantTensorRef<'a>,
    attn_output: QuantTensorRef<'a>,
    attn_q_bias: Option<Vec<f32>>,
    attn_k_bias: Option<Vec<f32>>,
    attn_v_bias: Option<Vec<f32>>,
    ffn_norm: Vec<f32>,
    ffn_gate: QuantTensorRef<'a>,
    ffn_up: QuantTensorRef<'a>,
    ffn_down: QuantTensorRef<'a>,
}

impl<'a> LayerWeights<'a> {
    /// Returns whether this layer has any optional QKV biases (typically present in Qwen2).
    pub const fn has_qkv_bias(&self) -> bool {
        self.attn_q_bias.is_some() || self.attn_k_bias.is_some() || self.attn_v_bias.is_some()
    }

    /// Attention RMSNorm weight vector `[n_embd]`.
    pub fn attn_norm(&self) -> &[f32] {
        &self.attn_norm
    }

    /// Query projection matrix `[n_embd, q_dim]`.
    pub const fn attn_q(&self) -> QuantTensorRef<'a> {
        self.attn_q
    }

    /// Key projection matrix `[n_embd, kv_dim]`.
    pub const fn attn_k(&self) -> QuantTensorRef<'a> {
        self.attn_k
    }

    /// Value projection matrix `[n_embd, kv_dim]`.
    pub const fn attn_v(&self) -> QuantTensorRef<'a> {
        self.attn_v
    }

    /// Attention output projection matrix `[q_dim, n_embd]`.
    pub const fn attn_output(&self) -> QuantTensorRef<'a> {
        self.attn_output
    }

    /// Optional query bias `[q_dim]`.
    pub fn attn_q_bias(&self) -> Option<&[f32]> {
        self.attn_q_bias.as_deref()
    }

    /// Optional key bias `[kv_dim]`.
    pub fn attn_k_bias(&self) -> Option<&[f32]> {
        self.attn_k_bias.as_deref()
    }

    /// Optional value bias `[kv_dim]`.
    pub fn attn_v_bias(&self) -> Option<&[f32]> {
        self.attn_v_bias.as_deref()
    }

    /// FFN RMSNorm weight vector `[n_embd]`.
    pub fn ffn_norm(&self) -> &[f32] {
        &self.ffn_norm
    }

    /// SwiGLU gate projection matrix `[n_embd, ffn_dim]`.
    pub const fn ffn_gate(&self) -> QuantTensorRef<'a> {
        self.ffn_gate
    }

    /// SwiGLU up projection matrix `[n_embd, ffn_dim]`.
    pub const fn ffn_up(&self) -> QuantTensorRef<'a> {
        self.ffn_up
    }

    /// SwiGLU down projection matrix `[ffn_dim, n_embd]`.
    pub const fn ffn_down(&self) -> QuantTensorRef<'a> {
        self.ffn_down
    }
}

/// Pre-allocated activation and attention scratch buffers for zero-allocation inference.
#[derive(Debug, Clone)]
pub struct ScratchBuffers {
    /// Current residual-stream activation `[n_embd]`.
    pub x: Vec<f32>,
    /// Normalized / projected hidden state `[n_embd]`.
    pub xb: Vec<f32>,
    /// Multi-head attention output before `W_o` `[q_dim]` (`n_heads * head_dim`).
    pub xb2: Vec<f32>,
    /// Query projection buffer `[q_dim]`.
    pub q: Vec<f32>,
    /// Key projection buffer `[kv_dim]`.
    pub k: Vec<f32>,
    /// Value projection buffer `[kv_dim]`.
    pub v: Vec<f32>,
    /// Per-head attention scores and weights `[n_heads * max_ctx_len]`.
    pub att: Vec<f32>,
    /// FFN gate activation buffer `[ffn_dim]`.
    pub hb: Vec<f32>,
    /// FFN up-projection buffer `[ffn_dim]`.
    pub hb2: Vec<f32>,
    /// Output vocabulary logits `[vocab_size]`.
    pub logits: Vec<f32>,
    max_ctx_len: usize,
}

impl ScratchBuffers {
    /// Pre-allocates all per-token inference scratch buffers for `config` and `max_ctx_len`.
    pub fn new(config: &ModelConfig, max_ctx_len: usize) -> Result<Self> {
        config.validate()?;
        if max_ctx_len == 0 {
            return Err(GgufError::InvalidArgument(
                "ScratchBuffers max_ctx_len must be greater than 0".to_string(),
            ));
        }

        let q_dim = config.q_dim();
        let kv_dim = config.kv_dim();
        let att_len = config.n_heads.checked_mul(max_ctx_len).ok_or_else(|| {
            GgufError::BoundsOverflow(format!(
                "ScratchBuffers att length overflows usize (n_heads={} x max_ctx_len={max_ctx_len})",
                config.n_heads
            ))
        })?;

        Ok(Self {
            x: alloc_zeroed_f32("x", config.n_embd)?,
            xb: alloc_zeroed_f32("xb", config.n_embd)?,
            xb2: alloc_zeroed_f32("xb2", q_dim)?,
            q: alloc_zeroed_f32("q", q_dim)?,
            k: alloc_zeroed_f32("k", kv_dim)?,
            v: alloc_zeroed_f32("v", kv_dim)?,
            att: alloc_zeroed_f32("att", att_len)?,
            hb: alloc_zeroed_f32("hb", config.ffn_dim)?,
            hb2: alloc_zeroed_f32("hb2", config.ffn_dim)?,
            logits: alloc_zeroed_f32("logits", config.vocab_size)?,
            max_ctx_len,
        })
    }

    /// Maximum sequence length supported by the pre-allocated attention buffer.
    pub const fn max_ctx_len(&self) -> usize {
        self.max_ctx_len
    }
}

/// Zero-copy Llama / Qwen2 transformer model backed directly by a [`GgufFile`].
#[derive(Debug, Clone)]
pub struct LlamaModel<'a> {
    config: ModelConfig,
    token_embd: QuantTensorRef<'a>,
    output_norm: Vec<f32>,
    output_weight: QuantTensorRef<'a>,
    tied_output: bool,
    layers: Vec<LayerWeights<'a>>,
}

impl<'a> LlamaModel<'a> {
    /// Loads and validates all zero-copy weight handles for a Llama or Qwen2 GGUF file.
    ///
    /// If `output.weight` is absent, automatically ties output logits to `token_embd.weight`.
    pub fn from_gguf(gguf: &'a GgufFile) -> Result<Self> {
        let config = ModelConfig::from_gguf(gguf)?;
        let n_embd = config.n_embd;
        let q_dim = config.q_dim();
        let kv_dim = config.kv_dim();
        let ffn_dim = config.ffn_dim;
        let vocab_size = config.vocab_size;

        let token_embd = load_matrix(gguf, "token_embd.weight", n_embd, vocab_size)?;
        let output_norm = load_vector(gguf, "output_norm.weight", n_embd)?;
        let (output_weight, tied_output) = if gguf.tensor_by_name("output.weight").is_some() {
            (
                load_matrix(gguf, "output.weight", n_embd, vocab_size)?,
                false,
            )
        } else {
            (token_embd, true)
        };

        // Bound pre-allocation by actual tensor directory length to stay safe on hostile metadata.
        let mut layers = Vec::with_capacity(config.n_layers.min(gguf.tensors().len()));
        for i in 0..config.n_layers {
            let prefix = format!("blk.{i}");
            let attn_norm = load_vector(gguf, &format!("{prefix}.attn_norm.weight"), n_embd)?;
            let attn_q = load_matrix(gguf, &format!("{prefix}.attn_q.weight"), n_embd, q_dim)?;
            let attn_k = load_matrix(gguf, &format!("{prefix}.attn_k.weight"), n_embd, kv_dim)?;
            let attn_v = load_matrix(gguf, &format!("{prefix}.attn_v.weight"), n_embd, kv_dim)?;
            let attn_output =
                load_matrix(gguf, &format!("{prefix}.attn_output.weight"), q_dim, n_embd)?;

            let attn_q_bias = load_optional_vector(gguf, &format!("{prefix}.attn_q.bias"), q_dim)?;
            let attn_k_bias = load_optional_vector(gguf, &format!("{prefix}.attn_k.bias"), kv_dim)?;
            let attn_v_bias = load_optional_vector(gguf, &format!("{prefix}.attn_v.bias"), kv_dim)?;

            let ffn_norm = load_vector(gguf, &format!("{prefix}.ffn_norm.weight"), n_embd)?;
            let ffn_gate =
                load_matrix(gguf, &format!("{prefix}.ffn_gate.weight"), n_embd, ffn_dim)?;
            let ffn_up = load_matrix(gguf, &format!("{prefix}.ffn_up.weight"), n_embd, ffn_dim)?;
            let ffn_down =
                load_matrix(gguf, &format!("{prefix}.ffn_down.weight"), ffn_dim, n_embd)?;

            layers.push(LayerWeights {
                attn_norm,
                attn_q,
                attn_k,
                attn_v,
                attn_output,
                attn_q_bias,
                attn_k_bias,
                attn_v_bias,
                ffn_norm,
                ffn_gate,
                ffn_up,
                ffn_down,
            });
        }

        Ok(Self {
            config,
            token_embd,
            output_norm,
            output_weight,
            tied_output,
            layers,
        })
    }

    /// Validated model hyperparameters.
    pub const fn config(&self) -> &ModelConfig {
        &self.config
    }

    /// Returns `true` when `output.weight` was absent and logits reuse `token_embd.weight`.
    pub const fn has_tied_output(&self) -> bool {
        self.tied_output
    }

    /// Token embedding matrix `[n_embd, vocab_size]`.
    pub const fn token_embd(&self) -> QuantTensorRef<'a> {
        self.token_embd
    }

    /// Output RMSNorm weight vector `[n_embd]`.
    pub fn output_norm(&self) -> &[f32] {
        &self.output_norm
    }

    /// Output projection matrix `[n_embd, vocab_size]` (equal to `token_embd` when tied).
    pub const fn output_weight(&self) -> QuantTensorRef<'a> {
        self.output_weight
    }

    /// Per-layer weight handles in decoder order `0..n_layers`.
    pub fn layers(&self) -> &[LayerWeights<'a>] {
        &self.layers
    }

    /// Convenience constructor for a [`KvCache`] matching this model and `max_ctx_len`.
    pub fn new_kv_cache(&self, max_ctx_len: usize) -> Result<KvCache> {
        KvCache::from_config(&self.config, max_ctx_len)
    }

    /// Convenience constructor for [`ScratchBuffers`] matching this model and `max_ctx_len`.
    pub fn new_scratch(&self, max_ctx_len: usize) -> Result<ScratchBuffers> {
        ScratchBuffers::new(&self.config, max_ctx_len)
    }

    /// Runs a single autoregressive forward pass for `token_id` at sequence position `pos`.
    ///
    /// Performs zero heap allocations: writes the resulting vocabulary logits into
    /// `scratch.logits` and returns a shared slice pointing to them.
    pub fn forward<'s>(
        &self,
        token_id: usize,
        pos: usize,
        kv_cache: &mut KvCache,
        scratch: &'s mut ScratchBuffers,
    ) -> Result<&'s [f32]> {
        self.validate_forward_inputs(token_id, pos, kv_cache, scratch)?;

        let n_embd = self.config.n_embd;
        let n_heads = self.config.n_heads;
        let head_dim = self.config.head_dim;
        let kv_dim = self.config.kv_dim();
        let kv_group_size = self.config.kv_group_size();
        let eps = self.config.rms_norm_eps;
        let rope_freq_base = self.config.rope_freq_base;
        let rope_mode = self.config.rope_mode;
        let att_stride = scratch.max_ctx_len;
        let seq_len = pos + 1;
        let inv_sqrt_head_dim = 1.0_f64 / (head_dim as f64).sqrt();

        // 1. Dequantize token embedding row into residual stream `x`.
        self.token_embd.dequantize_row(token_id, &mut scratch.x)?;

        // 2. Transformer decoder layers.
        for (layer_idx, layer) in self.layers.iter().enumerate() {
            // 2a. Pre-attention RMSNorm.
            ops::rmsnorm(&mut scratch.xb, &scratch.x, &layer.attn_norm, eps);

            // 2b. Q, K, V projections + optional Qwen2 biases.
            ops::matvec(&mut scratch.q, layer.attn_q, &scratch.xb);
            ops::matvec(&mut scratch.k, layer.attn_k, &scratch.xb);
            ops::matvec(&mut scratch.v, layer.attn_v, &scratch.xb);

            if let Some(bq) = &layer.attn_q_bias {
                add_inplace(&mut scratch.q, bq);
            }
            if let Some(bk) = &layer.attn_k_bias {
                add_inplace(&mut scratch.k, bk);
            }
            if let Some(bv) = &layer.attn_v_bias {
                add_inplace(&mut scratch.v, bv);
            }

            // 2c. Apply RoPE to Q and K heads at position `pos`.
            ops::rope_inplace(&mut scratch.q, pos, head_dim, rope_freq_base, rope_mode);
            ops::rope_inplace(&mut scratch.k, pos, head_dim, rope_freq_base, rope_mode);

            // 2d. Store post-RoPE K and V in pre-allocated KV-cache.
            kv_cache.store(layer_idx, pos, &scratch.k, &scratch.v)?;

            // 2e. Grouped-Query Attention (GQA) across positions 0..=pos.
            let k_cache = kv_cache.keys_range(layer_idx, seq_len)?;
            let v_cache = kv_cache.values_range(layer_idx, seq_len)?;

            for h in 0..n_heads {
                let kv_h = h / kv_group_size;
                let q_head = &scratch.q[h * head_dim..(h + 1) * head_dim];
                let att_scores = &mut scratch.att[h * att_stride..h * att_stride + seq_len];

                for (t, score) in att_scores.iter_mut().enumerate() {
                    let k_base = t * kv_dim + kv_h * head_dim;
                    let k_head = &k_cache[k_base..k_base + head_dim];
                    let mut dot = 0.0_f64;
                    for d in 0..head_dim {
                        dot += f64::from(q_head[d]) * f64::from(k_head[d]);
                    }
                    *score = (dot * inv_sqrt_head_dim) as f32;
                }

                ops::softmax_inplace(att_scores);

                let out_head = &mut scratch.xb2[h * head_dim..(h + 1) * head_dim];
                for (chunk_idx, out_chunk) in out_head.chunks_mut(ATTN_ACCUM_STRIP).enumerate() {
                    let d_base = chunk_idx * ATTN_ACCUM_STRIP;
                    let chunk_len = out_chunk.len();
                    let mut acc = [0.0_f64; ATTN_ACCUM_STRIP];

                    for (t, &weight) in att_scores.iter().enumerate() {
                        let w = f64::from(weight);
                        let v_base = t * kv_dim + kv_h * head_dim + d_base;
                        let v_slice = &v_cache[v_base..v_base + chunk_len];
                        for d in 0..chunk_len {
                            acc[d] += w * f64::from(v_slice[d]);
                        }
                    }

                    for d in 0..chunk_len {
                        out_chunk[d] = acc[d] as f32;
                    }
                }
            }

            // 2f. Output projection `W_o` + residual connection.
            ops::matvec(&mut scratch.xb, layer.attn_output, &scratch.xb2);
            debug_assert_eq!(scratch.x.len(), n_embd);
            add_inplace(&mut scratch.x, &scratch.xb);

            // 2g. Pre-FFN RMSNorm + SwiGLU FFN + residual connection.
            ops::rmsnorm(&mut scratch.xb, &scratch.x, &layer.ffn_norm, eps);
            ops::matvec(&mut scratch.hb, layer.ffn_gate, &scratch.xb);
            ops::matvec(&mut scratch.hb2, layer.ffn_up, &scratch.xb);
            ops::swiglu_inplace(&mut scratch.hb, &scratch.hb2);
            ops::matvec(&mut scratch.xb, layer.ffn_down, &scratch.hb);
            add_inplace(&mut scratch.x, &scratch.xb);
        }

        // 3. Final RMSNorm and output logits projection.
        ops::rmsnorm(&mut scratch.xb, &scratch.x, &self.output_norm, eps);
        ops::matvec(&mut scratch.logits, self.output_weight, &scratch.xb);

        Ok(&scratch.logits)
    }

    fn validate_forward_inputs(
        &self,
        token_id: usize,
        pos: usize,
        kv_cache: &KvCache,
        scratch: &ScratchBuffers,
    ) -> Result<()> {
        if token_id >= self.config.vocab_size {
            return Err(GgufError::InvalidArgument(format!(
                "token_id {token_id} out of bounds for vocab_size {}",
                self.config.vocab_size
            )));
        }
        if kv_cache.n_layers() != self.config.n_layers {
            return Err(GgufError::InvalidArgument(format!(
                "KvCache n_layers ({}) does not match model n_layers ({})",
                kv_cache.n_layers(),
                self.config.n_layers
            )));
        }
        if kv_cache.kv_dim() != self.config.kv_dim() {
            return Err(GgufError::InvalidArgument(format!(
                "KvCache kv_dim ({}) does not match model kv_dim ({})",
                kv_cache.kv_dim(),
                self.config.kv_dim()
            )));
        }
        if pos >= kv_cache.max_ctx_len() {
            return Err(GgufError::Inference(format!(
                "position {pos} exceeds KvCache max_ctx_len ({})",
                kv_cache.max_ctx_len()
            )));
        }
        if pos >= scratch.max_ctx_len {
            return Err(GgufError::Inference(format!(
                "position {pos} exceeds ScratchBuffers max_ctx_len ({})",
                scratch.max_ctx_len
            )));
        }

        let expected_att = self
            .config
            .n_heads
            .checked_mul(scratch.max_ctx_len)
            .ok_or_else(|| GgufError::BoundsOverflow("attention scratch length overflow".into()))?;
        let checks = [
            ("x", scratch.x.len(), self.config.n_embd),
            ("xb", scratch.xb.len(), self.config.n_embd),
            ("xb2", scratch.xb2.len(), self.config.q_dim()),
            ("q", scratch.q.len(), self.config.q_dim()),
            ("k", scratch.k.len(), self.config.kv_dim()),
            ("v", scratch.v.len(), self.config.kv_dim()),
            ("att", scratch.att.len(), expected_att),
            ("hb", scratch.hb.len(), self.config.ffn_dim),
            ("hb2", scratch.hb2.len(), self.config.ffn_dim),
            ("logits", scratch.logits.len(), self.config.vocab_size),
        ];
        for (name, actual, expected) in checks {
            if actual != expected {
                return Err(GgufError::InvalidArgument(format!(
                    "ScratchBuffers.{name} length ({actual}) does not match expected {expected}"
                )));
            }
        }
        Ok(())
    }
}

#[inline]
fn add_inplace(dst: &mut [f32], src: &[f32]) {
    debug_assert_eq!(dst.len(), src.len());
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d += s;
    }
}

fn alloc_zeroed_f32(label: &str, len: usize) -> Result<Vec<f32>> {
    let bytes = len.checked_mul(size_of::<f32>()).ok_or_else(|| {
        GgufError::BoundsOverflow(format!(
            "buffer '{label}' byte size overflows usize ({len} f32 elements)"
        ))
    })?;
    if bytes > isize::MAX as usize {
        return Err(GgufError::BoundsOverflow(format!(
            "buffer '{label}' size ({bytes} bytes) exceeds isize::MAX"
        )));
    }
    let mut buf = Vec::new();
    buf.try_reserve_exact(len).map_err(|err| {
        GgufError::BoundsOverflow(format!(
            "buffer '{label}' allocation failed ({len} f32 elements): {err}"
        ))
    })?;
    buf.resize(len, 0.0);
    Ok(buf)
}

fn load_matrix<'a>(
    gguf: &'a GgufFile,
    name: &str,
    expected_ne0: usize,
    expected_ne1: usize,
) -> Result<QuantTensorRef<'a>> {
    let info = gguf
        .tensor_by_name(name)
        .ok_or_else(|| GgufError::MissingTensor(name.to_string()))?;
    let expected_dims = [expected_ne0 as u64, expected_ne1 as u64];
    if info.dims.as_slice() != expected_dims {
        return Err(GgufError::ShapeMismatch {
            name: name.to_string(),
            expected: format!("[{expected_ne0}, {expected_ne1}]"),
            actual: format!("{:?}", info.dims),
        });
    }
    QuantTensorRef::from_tensor_info(gguf, info)
}

fn load_vector(gguf: &GgufFile, name: &str, expected_len: usize) -> Result<Vec<f32>> {
    let info = gguf
        .tensor_by_name(name)
        .ok_or_else(|| GgufError::MissingTensor(name.to_string()))?;
    let expected_dims = [expected_len as u64];
    if info.dims.as_slice() != expected_dims {
        return Err(GgufError::ShapeMismatch {
            name: name.to_string(),
            expected: format!("[{expected_len}]"),
            actual: format!("{:?}", info.dims),
        });
    }
    let tensor = QuantTensorRef::from_tensor_info(gguf, info)?;
    let mut dst = alloc_zeroed_f32(name, expected_len)?;
    tensor.dequantize_row(0, &mut dst)?;
    Ok(dst)
}

fn load_optional_vector(
    gguf: &GgufFile,
    name: &str,
    expected_len: usize,
) -> Result<Option<Vec<f32>>> {
    if gguf.tensor_by_name(name).is_none() {
        return Ok(None);
    }
    load_vector(gguf, name, expected_len).map(Some)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::{GgmlType, GgufValue, DEFAULT_ALIGNMENT, GGUF_MAGIC};

    fn write_string(buf: &mut Vec<u8>, s: &str) {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }

    fn write_f32s(vals: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    fn build_minimal_model_gguf(
        arch: &str,
        tied_output: bool,
        with_bias: bool,
        bad_q_shape: bool,
    ) -> GgufFile {
        let n_embd = 4u64;
        let ffn_dim = 8u64;
        let vocab_size = 6u64;
        let kv_dim = 2u64; // n_heads=2, n_kv_heads=1, head_dim=2

        let kvs: Vec<(String, GgufValue)> = vec![
            (
                "general.architecture".into(),
                GgufValue::String(arch.into()),
            ),
            (format!("{arch}.block_count"), GgufValue::Uint32(1)),
            (
                format!("{arch}.embedding_length"),
                GgufValue::Uint32(n_embd as u32),
            ),
            (
                format!("{arch}.feed_forward_length"),
                GgufValue::Uint32(ffn_dim as u32),
            ),
            (format!("{arch}.attention.head_count"), GgufValue::Uint32(2)),
            (
                format!("{arch}.attention.head_count_kv"),
                GgufValue::Uint32(1),
            ),
            (
                format!("{arch}.attention.layer_norm_rms_epsilon"),
                GgufValue::Float32(1e-5),
            ),
            (format!("{arch}.context_length"), GgufValue::Uint32(16)),
        ];

        let mut tensors: Vec<(String, Vec<u64>, Vec<u8>)> = vec![
            (
                "token_embd.weight".into(),
                vec![n_embd, vocab_size],
                write_f32s(&vec![0.25; (n_embd * vocab_size) as usize]),
            ),
            (
                "output_norm.weight".into(),
                vec![n_embd],
                write_f32s(&vec![1.0; n_embd as usize]),
            ),
        ];
        if !tied_output {
            tensors.push((
                "output.weight".into(),
                vec![n_embd, vocab_size],
                write_f32s(&vec![0.1; (n_embd * vocab_size) as usize]),
            ));
        }
        let q_dims = if bad_q_shape {
            vec![n_embd, 2]
        } else {
            vec![n_embd, n_embd]
        };
        let q_elems = (q_dims[0] * q_dims[1]) as usize;
        tensors.extend([
            (
                "blk.0.attn_norm.weight".into(),
                vec![n_embd],
                write_f32s(&vec![1.0; n_embd as usize]),
            ),
            (
                "blk.0.attn_q.weight".into(),
                q_dims,
                write_f32s(&vec![0.05; q_elems]),
            ),
            (
                "blk.0.attn_k.weight".into(),
                vec![n_embd, kv_dim],
                write_f32s(&vec![0.05; (n_embd * kv_dim) as usize]),
            ),
            (
                "blk.0.attn_v.weight".into(),
                vec![n_embd, kv_dim],
                write_f32s(&vec![0.05; (n_embd * kv_dim) as usize]),
            ),
            (
                "blk.0.attn_output.weight".into(),
                vec![n_embd, n_embd],
                write_f32s(&vec![0.05; (n_embd * n_embd) as usize]),
            ),
            (
                "blk.0.ffn_norm.weight".into(),
                vec![n_embd],
                write_f32s(&vec![1.0; n_embd as usize]),
            ),
            (
                "blk.0.ffn_gate.weight".into(),
                vec![n_embd, ffn_dim],
                write_f32s(&vec![0.05; (n_embd * ffn_dim) as usize]),
            ),
            (
                "blk.0.ffn_up.weight".into(),
                vec![n_embd, ffn_dim],
                write_f32s(&vec![0.05; (n_embd * ffn_dim) as usize]),
            ),
            (
                "blk.0.ffn_down.weight".into(),
                vec![ffn_dim, n_embd],
                write_f32s(&vec![0.05; (ffn_dim * n_embd) as usize]),
            ),
        ]);
        if with_bias {
            tensors.extend([
                (
                    "blk.0.attn_q.bias".into(),
                    vec![n_embd],
                    write_f32s(&vec![0.01; n_embd as usize]),
                ),
                (
                    "blk.0.attn_k.bias".into(),
                    vec![kv_dim],
                    write_f32s(&vec![0.02; kv_dim as usize]),
                ),
                (
                    "blk.0.attn_v.bias".into(),
                    vec![kv_dim],
                    write_f32s(&vec![0.03; kv_dim as usize]),
                ),
            ]);
        }

        let mut buf = Vec::new();
        buf.extend_from_slice(&GGUF_MAGIC);
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        buf.extend_from_slice(&(kvs.len() as u64).to_le_bytes());
        for (k, v) in &kvs {
            write_string(&mut buf, k);
            buf.extend_from_slice(&(v.value_type() as u32).to_le_bytes());
            match v {
                GgufValue::Uint32(n) => buf.extend_from_slice(&n.to_le_bytes()),
                GgufValue::Float32(f) => buf.extend_from_slice(&f.to_le_bytes()),
                GgufValue::String(s) => write_string(&mut buf, s),
                _ => unreachable!(),
            }
        }
        let mut offset = 0u64;
        for (name, dims, data) in &tensors {
            write_string(&mut buf, name);
            buf.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for &d in dims {
                buf.extend_from_slice(&d.to_le_bytes());
            }
            buf.extend_from_slice(&(GgmlType::F32 as u32).to_le_bytes());
            buf.extend_from_slice(&offset.to_le_bytes());
            offset += data.len() as u64;
        }
        let aligned = (buf.len() + DEFAULT_ALIGNMENT - 1) & !(DEFAULT_ALIGNMENT - 1);
        buf.resize(aligned, 0);
        for (_, _, data) in &tensors {
            buf.extend_from_slice(data);
        }
        GgufFile::from_bytes(buf).expect("minimal model gguf should parse")
    }

    #[test]
    fn loads_tied_and_untied_zero_copy_weights_and_runs_without_reallocation() {
        let gguf = build_minimal_model_gguf("qwen2", true, true, false);
        let model = LlamaModel::from_gguf(&gguf).expect("tied qwen2 model should load");
        assert!(model.has_tied_output());
        assert_eq!(model.output_weight(), model.token_embd());
        assert!(model.layers()[0].has_qkv_bias());

        // Verify zero-copy pointers directly inside gguf raw_bytes.
        let base_start = gguf.raw_bytes().as_ptr() as usize;
        let base_end = base_start + gguf.raw_bytes().len();
        let emb_ptr = model.token_embd().data().as_ptr() as usize;
        assert!(emb_ptr >= base_start && emb_ptr < base_end);

        let mut kv = model.new_kv_cache(8).unwrap();
        let mut scratch = model.new_scratch(8).unwrap();
        let ptrs_before = (
            scratch.x.as_ptr(),
            scratch.xb.as_ptr(),
            scratch.xb2.as_ptr(),
            scratch.q.as_ptr(),
            scratch.k.as_ptr(),
            scratch.v.as_ptr(),
            scratch.att.as_ptr(),
            scratch.hb.as_ptr(),
            scratch.hb2.as_ptr(),
            scratch.logits.as_ptr(),
        );

        for pos in 0..4 {
            let logits = model.forward(pos % 6, pos, &mut kv, &mut scratch).unwrap();
            assert_eq!(logits.len(), 6);
            assert!(logits.iter().all(|v| v.is_finite()));
        }

        let ptrs_after = (
            scratch.x.as_ptr(),
            scratch.xb.as_ptr(),
            scratch.xb2.as_ptr(),
            scratch.q.as_ptr(),
            scratch.k.as_ptr(),
            scratch.v.as_ptr(),
            scratch.att.as_ptr(),
            scratch.hb.as_ptr(),
            scratch.hb2.as_ptr(),
            scratch.logits.as_ptr(),
        );
        assert_eq!(ptrs_before, ptrs_after);
    }

    #[test]
    fn rejects_shape_mismatch_and_invalid_forward_inputs() {
        let bad_shape = build_minimal_model_gguf("llama", false, false, true);
        assert!(matches!(
            LlamaModel::from_gguf(&bad_shape),
            Err(GgufError::ShapeMismatch { ref name, .. }) if name == "blk.0.attn_q.weight"
        ));

        let gguf = build_minimal_model_gguf("llama", false, false, false);
        let model = LlamaModel::from_gguf(&gguf).unwrap();
        assert!(!model.has_tied_output());
        assert!(!model.layers()[0].has_qkv_bias());

        let mut kv = model.new_kv_cache(4).unwrap();
        let mut scratch = model.new_scratch(4).unwrap();

        // Out-of-bounds token_id
        assert!(matches!(
            model.forward(6, 0, &mut kv, &mut scratch),
            Err(GgufError::InvalidArgument(_))
        ));
        // Out-of-bounds pos
        assert!(matches!(
            model.forward(0, 4, &mut kv, &mut scratch),
            Err(GgufError::Inference(_))
        ));
        // Mismatched KV cache
        let mut wrong_kv = KvCache::new(2, 4, 2).unwrap();
        assert!(matches!(
            model.forward(0, 0, &mut wrong_kv, &mut scratch),
            Err(GgufError::InvalidArgument(_))
        ));
        // Mismatched scratch buffer length
        scratch.logits.pop();
        assert!(matches!(
            model.forward(0, 0, &mut kv, &mut scratch),
            Err(GgufError::InvalidArgument(_))
        ));
    }
}
