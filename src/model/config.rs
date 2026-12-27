//! Hyperparameter configuration extraction and validation for Llama and Qwen2 GGUF models.

use std::fmt;

use crate::error::{GgufError, Result};
use crate::gguf::{GgufFile, GgufValue};
use crate::ops::RopeMode;

/// Default RoPE frequency base (`10000.0`) when `{arch}.rope.freq_base` is absent.
pub const DEFAULT_ROPE_FREQ_BASE: f32 = 10_000.0;

/// Supported transformer architectures for pure-Rust CPU inference.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ModelArchitecture {
    /// Meta Llama family (interleaved RoPE, optional GQA).
    Llama,
    /// Alibaba Qwen2 / Qwen2.5 family (half-split / NeoX RoPE, optional QKV biases and GQA).
    Qwen2,
}

impl ModelArchitecture {
    /// Canonical GGUF `general.architecture` prefix string.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Llama => "llama",
            Self::Qwen2 => "qwen2",
        }
    }

    /// Rotary Position Embedding channel-pairing mode used by this architecture.
    pub const fn rope_mode(self) -> RopeMode {
        match self {
            Self::Llama => RopeMode::Interleaved,
            Self::Qwen2 => RopeMode::HalfSplit,
        }
    }

    /// Parses a GGUF `general.architecture` string into a supported inference architecture.
    pub fn from_gguf_name(name: &str) -> Result<Self> {
        match name {
            "llama" => Ok(Self::Llama),
            "qwen2" => Ok(Self::Qwen2),
            other => Err(GgufError::UnsupportedArchitecture(other.to_string())),
        }
    }
}

impl fmt::Display for ModelArchitecture {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Validated Llama / Qwen2 transformer hyperparameters extracted from GGUF metadata.
#[derive(Debug, Clone, PartialEq)]
pub struct ModelConfig {
    /// Model architecture (`llama` or `qwen2`).
    pub architecture: ModelArchitecture,
    /// Number of transformer decoder layers (`{arch}.block_count`).
    pub n_layers: usize,
    /// Hidden embedding width (`{arch}.embedding_length`).
    pub n_embd: usize,
    /// SwiGLU feed-forward intermediate width (`{arch}.feed_forward_length`).
    pub ffn_dim: usize,
    /// Number of query attention heads (`{arch}.attention.head_count`).
    pub n_heads: usize,
    /// Number of key/value heads (`{arch}.attention.head_count_kv`, defaults to `n_heads`).
    pub n_kv_heads: usize,
    /// Per-head dimension (`{arch}.attention.key_length` or `n_embd / n_heads`).
    pub head_dim: usize,
    /// Vocabulary size inferred from `token_embd.weight` `dims[1]` or `tokenizer.ggml.tokens`.
    pub vocab_size: usize,
    /// Model context window length (`{arch}.context_length`).
    pub context_length: usize,
    /// RMSNorm epsilon (`{arch}.attention.layer_norm_rms_epsilon`).
    pub rms_norm_eps: f32,
    /// RoPE base frequency (`{arch}.rope.freq_base`, defaults to `10000.0`).
    pub rope_freq_base: f32,
    /// RoPE pairing convention (`Interleaved` for `llama`, `HalfSplit` for `qwen2`).
    pub rope_mode: RopeMode,
}

impl ModelConfig {
    /// Extracts and validates Llama/Qwen2 hyperparameters from a parsed [`GgufFile`].
    pub fn from_gguf(gguf: &GgufFile) -> Result<Self> {
        let arch_str = gguf.metadata_str("general.architecture")?;
        let architecture = ModelArchitecture::from_gguf_name(arch_str)?;
        let rope_mode = architecture.rope_mode();

        let n_layers = read_required_usize(gguf, &format!("{arch_str}.block_count"))?;
        let n_embd = read_required_usize(gguf, &format!("{arch_str}.embedding_length"))?;
        if n_embd == 0 {
            return Err(GgufError::InvalidArgument(format!(
                "{arch_str}.embedding_length must be greater than 0"
            )));
        }
        let ffn_dim = read_required_usize(gguf, &format!("{arch_str}.feed_forward_length"))?;
        let n_heads = read_required_usize(gguf, &format!("{arch_str}.attention.head_count"))?;
        if n_heads == 0 {
            return Err(GgufError::InvalidArgument(format!(
                "{arch_str}.attention.head_count must be greater than 0"
            )));
        }

        let n_kv_heads = read_optional_usize(gguf, &format!("{arch_str}.attention.head_count_kv"))?
            .unwrap_or(n_heads);

        let key_length = read_optional_usize(gguf, &format!("{arch_str}.attention.key_length"))?;
        let head_dim = match key_length {
            Some(kl) => kl,
            None => {
                if !n_embd.is_multiple_of(n_heads) {
                    return Err(GgufError::InvalidArgument(format!(
                        "{arch_str}.embedding_length ({n_embd}) must be divisible by \
                         {arch_str}.attention.head_count ({n_heads}) when attention.key_length is absent"
                    )));
                }
                n_embd / n_heads
            }
        };

        if let Some(value_length) =
            read_optional_usize(gguf, &format!("{arch_str}.attention.value_length"))?
        {
            if value_length != head_dim {
                return Err(GgufError::InvalidArgument(format!(
                    "{arch_str}.attention.value_length ({value_length}) must equal head_dim ({head_dim})"
                )));
            }
        }

        if let Some(rope_dim) =
            read_optional_usize(gguf, &format!("{arch_str}.rope.dimension_count"))?
        {
            if rope_dim != head_dim {
                return Err(GgufError::InvalidArgument(format!(
                    "{arch_str}.rope.dimension_count ({rope_dim}) must equal head_dim ({head_dim}); \
                     partial RoPE is not supported"
                )));
            }
        }

        let rms_norm_eps_f64 = read_required_f64(
            gguf,
            &format!("{arch_str}.attention.layer_norm_rms_epsilon"),
        )?;
        if !rms_norm_eps_f64.is_finite() || rms_norm_eps_f64 < 0.0 {
            return Err(GgufError::InvalidArgument(format!(
                "rms_norm_eps must be finite and non-negative, got {rms_norm_eps_f64}"
            )));
        }
        let rms_norm_eps = rms_norm_eps_f64 as f32;

        let rope_freq_base = match read_optional_f64(gguf, &format!("{arch_str}.rope.freq_base"))? {
            Some(base_f64) => {
                if !base_f64.is_finite() || base_f64 <= 0.0 {
                    return Err(GgufError::InvalidArgument(format!(
                        "rope_freq_base must be finite and positive, got {base_f64}"
                    )));
                }
                base_f64 as f32
            }
            None => DEFAULT_ROPE_FREQ_BASE,
        };

        let context_length = read_required_usize(gguf, &format!("{arch_str}.context_length"))?;
        let vocab_size = infer_vocab_size(gguf, arch_str, n_embd)?;

        let config = Self {
            architecture,
            n_layers,
            n_embd,
            ffn_dim,
            n_heads,
            n_kv_heads,
            head_dim,
            vocab_size,
            context_length,
            rms_norm_eps,
            rope_freq_base,
            rope_mode,
        };
        config.validate()?;
        Ok(config)
    }

    /// Validates all structural and numerical invariants of this configuration.
    pub fn validate(&self) -> Result<()> {
        if self.n_layers == 0 {
            return Err(GgufError::InvalidArgument(
                "n_layers (block_count) must be greater than 0".to_string(),
            ));
        }
        if self.n_embd == 0 {
            return Err(GgufError::InvalidArgument(
                "n_embd (embedding_length) must be greater than 0".to_string(),
            ));
        }
        if self.ffn_dim == 0 {
            return Err(GgufError::InvalidArgument(
                "ffn_dim (feed_forward_length) must be greater than 0".to_string(),
            ));
        }
        if self.n_heads == 0 {
            return Err(GgufError::InvalidArgument(
                "n_heads (attention.head_count) must be greater than 0".to_string(),
            ));
        }
        if self.n_kv_heads == 0 {
            return Err(GgufError::InvalidArgument(
                "n_kv_heads (attention.head_count_kv) must be greater than 0".to_string(),
            ));
        }
        if !self.n_heads.is_multiple_of(self.n_kv_heads) {
            return Err(GgufError::InvalidArgument(format!(
                "n_heads ({}) must be divisible by n_kv_heads ({})",
                self.n_heads, self.n_kv_heads
            )));
        }
        if self.head_dim == 0 || !self.head_dim.is_multiple_of(2) {
            return Err(GgufError::InvalidArgument(format!(
                "head_dim ({}) must be a positive even integer",
                self.head_dim
            )));
        }
        if self.n_heads.checked_mul(self.head_dim).is_none() {
            return Err(GgufError::BoundsOverflow(format!(
                "q_dim overflows usize (n_heads={} x head_dim={})",
                self.n_heads, self.head_dim
            )));
        }
        if self.n_kv_heads.checked_mul(self.head_dim).is_none() {
            return Err(GgufError::BoundsOverflow(format!(
                "kv_dim overflows usize (n_kv_heads={} x head_dim={})",
                self.n_kv_heads, self.head_dim
            )));
        }
        if self.vocab_size == 0 {
            return Err(GgufError::InvalidArgument(
                "vocab_size must be greater than 0".to_string(),
            ));
        }
        if self.context_length == 0 {
            return Err(GgufError::InvalidArgument(
                "context_length must be greater than 0".to_string(),
            ));
        }
        if !self.rms_norm_eps.is_finite() || self.rms_norm_eps < 0.0 {
            return Err(GgufError::InvalidArgument(format!(
                "rms_norm_eps must be finite and non-negative, got {}",
                self.rms_norm_eps
            )));
        }
        if !self.rope_freq_base.is_finite() || self.rope_freq_base <= 0.0 {
            return Err(GgufError::InvalidArgument(format!(
                "rope_freq_base must be finite and positive, got {}",
                self.rope_freq_base
            )));
        }
        Ok(())
    }

    /// Total query projection dimension (`n_heads * head_dim`).
    ///
    /// Assumes [`Self::validate`] holds; see [`Self::checked_q_dim`] for a panic-free alternative.
    pub const fn q_dim(&self) -> usize {
        self.n_heads * self.head_dim
    }

    /// Checked total query projection dimension (`n_heads * head_dim`).
    pub const fn checked_q_dim(&self) -> Option<usize> {
        self.n_heads.checked_mul(self.head_dim)
    }

    /// Total key/value projection dimension (`n_kv_heads * head_dim`).
    ///
    /// Assumes [`Self::validate`] holds; see [`Self::checked_kv_dim`] for a panic-free alternative.
    pub const fn kv_dim(&self) -> usize {
        self.n_kv_heads * self.head_dim
    }

    /// Checked total key/value projection dimension (`n_kv_heads * head_dim`).
    pub const fn checked_kv_dim(&self) -> Option<usize> {
        self.n_kv_heads.checked_mul(self.head_dim)
    }

    /// Number of query heads sharing each KV head (`n_heads / n_kv_heads`).
    ///
    /// Assumes [`Self::validate`] holds; see [`Self::checked_kv_group_size`] for a panic-free
    /// alternative.
    pub const fn kv_group_size(&self) -> usize {
        self.n_heads / self.n_kv_heads
    }

    /// Checked number of query heads sharing each KV head (`n_heads / n_kv_heads`).
    pub const fn checked_kv_group_size(&self) -> Option<usize> {
        self.n_heads.checked_div(self.n_kv_heads)
    }
}

fn value_as_usize(key: &str, value: &GgufValue) -> Result<usize> {
    let as_u64 = match value {
        GgufValue::Uint8(v) => u64::from(*v),
        GgufValue::Uint16(v) => u64::from(*v),
        GgufValue::Uint32(v) => u64::from(*v),
        GgufValue::Uint64(v) => *v,
        GgufValue::Int8(v) => {
            if *v < 0 {
                return Err(GgufError::InvalidArgument(format!(
                    "metadata key '{key}' must be non-negative, got {v}"
                )));
            }
            *v as u64
        }
        GgufValue::Int16(v) => {
            if *v < 0 {
                return Err(GgufError::InvalidArgument(format!(
                    "metadata key '{key}' must be non-negative, got {v}"
                )));
            }
            *v as u64
        }
        GgufValue::Int32(v) => {
            if *v < 0 {
                return Err(GgufError::InvalidArgument(format!(
                    "metadata key '{key}' must be non-negative, got {v}"
                )));
            }
            *v as u64
        }
        GgufValue::Int64(v) => {
            if *v < 0 {
                return Err(GgufError::InvalidArgument(format!(
                    "metadata key '{key}' must be non-negative, got {v}"
                )));
            }
            *v as u64
        }
        other => {
            return Err(GgufError::InvalidMetadataType {
                key: key.to_string(),
                expected: "integer",
                actual: other.value_type().to_string(),
            });
        }
    };

    usize::try_from(as_u64).map_err(|_| {
        GgufError::BoundsOverflow(format!("metadata key '{key}' value {as_u64} exceeds usize"))
    })
}

fn read_required_usize(gguf: &GgufFile, key: &str) -> Result<usize> {
    let value = gguf
        .get_metadata(key)
        .ok_or_else(|| GgufError::MissingMetadata(key.to_string()))?;
    value_as_usize(key, value)
}

fn read_optional_usize(gguf: &GgufFile, key: &str) -> Result<Option<usize>> {
    match gguf.get_metadata(key) {
        Some(value) => value_as_usize(key, value).map(Some),
        None => Ok(None),
    }
}

fn value_as_f64(key: &str, value: &GgufValue) -> Result<f64> {
    match value {
        GgufValue::Float32(v) => Ok(f64::from(*v)),
        GgufValue::Float64(v) => Ok(*v),
        other => Err(GgufError::InvalidMetadataType {
            key: key.to_string(),
            expected: "FLOAT32 or FLOAT64",
            actual: other.value_type().to_string(),
        }),
    }
}

fn read_required_f64(gguf: &GgufFile, key: &str) -> Result<f64> {
    let value = gguf
        .get_metadata(key)
        .ok_or_else(|| GgufError::MissingMetadata(key.to_string()))?;
    value_as_f64(key, value)
}

fn read_optional_f64(gguf: &GgufFile, key: &str) -> Result<Option<f64>> {
    match gguf.get_metadata(key) {
        Some(value) => value_as_f64(key, value).map(Some),
        None => Ok(None),
    }
}

fn infer_vocab_size(gguf: &GgufFile, arch: &str, n_embd: usize) -> Result<usize> {
    if let Some(embd) = gguf.tensor_by_name("token_embd.weight") {
        if embd.dims.len() != 2 {
            return Err(GgufError::InvalidTensorDimensions {
                name: "token_embd.weight".to_string(),
                reason: format!(
                    "expected 2D tensor [n_embd, vocab_size], got {}D ({:?})",
                    embd.dims.len(),
                    embd.dims
                ),
            });
        }
        if embd.dims[0] != n_embd as u64 {
            return Err(GgufError::ShapeMismatch {
                name: "token_embd.weight".to_string(),
                expected: format!("[{n_embd}, vocab_size]"),
                actual: format!("{:?}", embd.dims),
            });
        }
        return usize::try_from(embd.dims[1]).map_err(|_| {
            GgufError::BoundsOverflow(format!(
                "token_embd.weight dims[1] ({}) exceeds usize::MAX",
                embd.dims[1]
            ))
        });
    }

    if let Some(tokens) = gguf.get_metadata("tokenizer.ggml.tokens") {
        let items = tokens
            .as_array()
            .ok_or_else(|| GgufError::InvalidMetadataType {
                key: "tokenizer.ggml.tokens".to_string(),
                expected: "ARRAY",
                actual: tokens.value_type().to_string(),
            })?;
        return Ok(items.len());
    }

    let vocab_key = format!("{arch}.vocab_size");
    if let Some(vocab) = read_optional_usize(gguf, &vocab_key)? {
        return Ok(vocab);
    }

    Err(GgufError::MissingMetadata(
        "vocab_size (token_embd.weight or tokenizer.ggml.tokens)".to_string(),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::{GgmlType, GgufValueType, DEFAULT_ALIGNMENT, GGUF_MAGIC};

    fn write_string(buf: &mut Vec<u8>, s: &str) {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }

    fn write_value(buf: &mut Vec<u8>, value: &GgufValue) {
        match value {
            GgufValue::Uint8(v) => buf.push(*v),
            GgufValue::Int8(v) => buf.extend_from_slice(&v.to_le_bytes()),
            GgufValue::Uint16(v) => buf.extend_from_slice(&v.to_le_bytes()),
            GgufValue::Int16(v) => buf.extend_from_slice(&v.to_le_bytes()),
            GgufValue::Uint32(v) => buf.extend_from_slice(&v.to_le_bytes()),
            GgufValue::Int32(v) => buf.extend_from_slice(&v.to_le_bytes()),
            GgufValue::Float32(v) => buf.extend_from_slice(&v.to_le_bytes()),
            GgufValue::Bool(v) => buf.push(u8::from(*v)),
            GgufValue::String(s) => write_string(buf, s),
            GgufValue::Array(items) => {
                let elem_type = items
                    .first()
                    .map(GgufValue::value_type)
                    .unwrap_or(GgufValueType::String);
                buf.extend_from_slice(&(elem_type as u32).to_le_bytes());
                buf.extend_from_slice(&(items.len() as u64).to_le_bytes());
                for item in items {
                    write_value(buf, item);
                }
            }
            GgufValue::Uint64(v) => buf.extend_from_slice(&v.to_le_bytes()),
            GgufValue::Int64(v) => buf.extend_from_slice(&v.to_le_bytes()),
            GgufValue::Float64(v) => buf.extend_from_slice(&v.to_le_bytes()),
        }
    }

    fn build_gguf(
        kvs: Vec<(&str, GgufValue)>,
        tensors: Vec<(&str, Vec<u64>, GgmlType)>,
    ) -> GgufFile {
        let mut buf = Vec::new();
        buf.extend_from_slice(&GGUF_MAGIC);
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        buf.extend_from_slice(&(kvs.len() as u64).to_le_bytes());
        for (k, v) in &kvs {
            write_string(&mut buf, k);
            buf.extend_from_slice(&(v.value_type() as u32).to_le_bytes());
            write_value(&mut buf, v);
        }
        let mut offset = 0u64;
        let mut total_payload = 0usize;
        for (name, dims, ty) in &tensors {
            write_string(&mut buf, name);
            buf.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for &d in dims {
                buf.extend_from_slice(&d.to_le_bytes());
            }
            buf.extend_from_slice(&(*ty as u32).to_le_bytes());
            buf.extend_from_slice(&offset.to_le_bytes());
            let elems: u64 = dims.iter().product();
            let (be, bb) = ty.block_info();
            let bytes = (elems / be as u64) * bb as u64;
            offset += bytes;
            total_payload += bytes as usize;
        }
        let aligned = (buf.len() + DEFAULT_ALIGNMENT - 1) & !(DEFAULT_ALIGNMENT - 1);
        buf.resize(aligned + total_payload, 0);
        GgufFile::from_bytes(buf).expect("test gguf should parse")
    }

    fn base_kvs(arch: &str) -> Vec<(&'static str, GgufValue)> {
        match arch {
            "llama" => vec![
                ("general.architecture", GgufValue::String("llama".into())),
                ("llama.block_count", GgufValue::Uint32(4)),
                ("llama.embedding_length", GgufValue::Uint32(64)),
                ("llama.feed_forward_length", GgufValue::Uint32(128)),
                ("llama.attention.head_count", GgufValue::Uint32(4)),
                (
                    "llama.attention.layer_norm_rms_epsilon",
                    GgufValue::Float32(1e-5),
                ),
                ("llama.context_length", GgufValue::Uint32(512)),
            ],
            "qwen2" => vec![
                ("general.architecture", GgufValue::String("qwen2".into())),
                ("qwen2.block_count", GgufValue::Uint32(2)),
                ("qwen2.embedding_length", GgufValue::Uint32(64)),
                ("qwen2.feed_forward_length", GgufValue::Uint32(128)),
                ("qwen2.attention.head_count", GgufValue::Uint32(4)),
                ("qwen2.attention.head_count_kv", GgufValue::Uint32(2)),
                (
                    "qwen2.attention.layer_norm_rms_epsilon",
                    GgufValue::Float32(1e-6),
                ),
                ("qwen2.rope.freq_base", GgufValue::Float32(1_000_000.0)),
                ("qwen2.context_length", GgufValue::Uint32(4096)),
            ],
            _ => unreachable!(),
        }
    }

    #[test]
    fn extracts_llama_config_with_defaults_and_inferred_vocab() {
        let mut kvs = base_kvs("llama");
        kvs.push((
            "tokenizer.ggml.tokens",
            GgufValue::Array(vec![
                GgufValue::String("a".into()),
                GgufValue::String("b".into()),
                GgufValue::String("c".into()),
            ]),
        ));
        let gguf = build_gguf(kvs, vec![]);
        let cfg = ModelConfig::from_gguf(&gguf).expect("llama config should parse");

        assert_eq!(cfg.architecture, ModelArchitecture::Llama);
        assert_eq!(cfg.rope_mode, RopeMode::Interleaved);
        assert_eq!(cfg.n_layers, 4);
        assert_eq!(cfg.n_embd, 64);
        assert_eq!(cfg.ffn_dim, 128);
        assert_eq!(cfg.n_heads, 4);
        assert_eq!(cfg.n_kv_heads, 4); // defaults to head_count
        assert_eq!(cfg.head_dim, 16); // 64 / 4
        assert_eq!(cfg.q_dim(), 64);
        assert_eq!(cfg.kv_dim(), 64);
        assert_eq!(cfg.kv_group_size(), 1);
        assert_eq!(cfg.vocab_size, 3);
        assert_eq!(cfg.context_length, 512);
        assert_eq!(cfg.rms_norm_eps, 1e-5);
        assert_eq!(cfg.rope_freq_base, DEFAULT_ROPE_FREQ_BASE);
    }

    #[test]
    fn extracts_qwen2_config_with_gqa_custom_key_length_and_padded_tensor_vocab() {
        let mut kvs = base_kvs("qwen2");
        kvs.push(("qwen2.attention.key_length", GgufValue::Uint32(24)));
        kvs.push((
            "tokenizer.ggml.tokens",
            GgufValue::Array(vec![GgufValue::String("a".into()); 10]),
        ));
        // Padded token_embd.weight dims[1] = 16 takes precedence over tokenizer token count (10).
        let gguf = build_gguf(
            kvs,
            vec![("token_embd.weight", vec![64, 16], GgmlType::F32)],
        );
        let cfg = ModelConfig::from_gguf(&gguf).expect("qwen2 config should parse");

        assert_eq!(cfg.architecture, ModelArchitecture::Qwen2);
        assert_eq!(cfg.rope_mode, RopeMode::HalfSplit);
        assert_eq!(cfg.n_heads, 4);
        assert_eq!(cfg.n_kv_heads, 2);
        assert_eq!(cfg.head_dim, 24);
        assert_eq!(cfg.q_dim(), 96);
        assert_eq!(cfg.kv_dim(), 48);
        assert_eq!(cfg.kv_group_size(), 2);
        assert_eq!(cfg.vocab_size, 16);
        assert_eq!(cfg.rms_norm_eps, 1e-6);
        assert_eq!(cfg.rope_freq_base, 1_000_000.0);
    }

    #[test]
    fn rejects_unsupported_arch_missing_keys_and_invalid_invariants() {
        // Unsupported architecture
        let unsupported = build_gguf(
            vec![("general.architecture", GgufValue::String("mistral".into()))],
            vec![],
        );
        assert!(matches!(
            ModelConfig::from_gguf(&unsupported),
            Err(GgufError::UnsupportedArchitecture(ref a)) if a == "mistral"
        ));

        // n_heads not divisible by n_kv_heads
        let mut bad_gqa = base_kvs("llama");
        bad_gqa.push(("llama.attention.head_count_kv", GgufValue::Uint32(3)));
        bad_gqa.push((
            "tokenizer.ggml.tokens",
            GgufValue::Array(vec![GgufValue::String("x".into())]),
        ));
        assert!(matches!(
            ModelConfig::from_gguf(&build_gguf(bad_gqa, vec![])),
            Err(GgufError::InvalidArgument(_))
        ));

        // Odd head_dim via key_length
        let mut odd_head = base_kvs("llama");
        odd_head.push(("llama.attention.key_length", GgufValue::Uint32(15)));
        odd_head.push((
            "tokenizer.ggml.tokens",
            GgufValue::Array(vec![GgufValue::String("x".into())]),
        ));
        assert!(matches!(
            ModelConfig::from_gguf(&build_gguf(odd_head, vec![])),
            Err(GgufError::InvalidArgument(_))
        ));

        // n_embd not divisible by n_heads when key_length is absent
        let bad_div = build_gguf(
            vec![
                ("general.architecture", GgufValue::String("llama".into())),
                ("llama.block_count", GgufValue::Uint32(2)),
                ("llama.embedding_length", GgufValue::Uint32(66)),
                ("llama.feed_forward_length", GgufValue::Uint32(128)),
                ("llama.attention.head_count", GgufValue::Uint32(4)),
                (
                    "llama.attention.layer_norm_rms_epsilon",
                    GgufValue::Float32(1e-5),
                ),
                ("llama.context_length", GgufValue::Uint32(128)),
                (
                    "tokenizer.ggml.tokens",
                    GgufValue::Array(vec![GgufValue::String("x".into())]),
                ),
            ],
            vec![],
        );
        assert!(matches!(
            ModelConfig::from_gguf(&bad_div),
            Err(GgufError::InvalidArgument(_))
        ));

        // Zero block_count
        let zero_layers = build_gguf(
            vec![
                ("general.architecture", GgufValue::String("llama".into())),
                ("llama.block_count", GgufValue::Uint32(0)),
                ("llama.embedding_length", GgufValue::Uint32(64)),
                ("llama.feed_forward_length", GgufValue::Uint32(128)),
                ("llama.attention.head_count", GgufValue::Uint32(4)),
                (
                    "llama.attention.layer_norm_rms_epsilon",
                    GgufValue::Float32(1e-5),
                ),
                ("llama.context_length", GgufValue::Uint32(128)),
                (
                    "tokenizer.ggml.tokens",
                    GgufValue::Array(vec![GgufValue::String("x".into())]),
                ),
            ],
            vec![],
        );
        assert!(matches!(
            ModelConfig::from_gguf(&zero_layers),
            Err(GgufError::InvalidArgument(_))
        ));

        // Non-positive rope_freq_base
        let mut bad_rope = base_kvs("llama");
        bad_rope.push(("llama.rope.freq_base", GgufValue::Float32(0.0)));
        bad_rope.push((
            "tokenizer.ggml.tokens",
            GgufValue::Array(vec![GgufValue::String("x".into())]),
        ));
        assert!(matches!(
            ModelConfig::from_gguf(&build_gguf(bad_rope, vec![])),
            Err(GgufError::InvalidArgument(_))
        ));

        // Negative rms_norm_eps
        let mut bad_eps = base_kvs("llama");
        bad_eps[5] = (
            "llama.attention.layer_norm_rms_epsilon",
            GgufValue::Float32(-1e-5),
        );
        bad_eps.push((
            "tokenizer.ggml.tokens",
            GgufValue::Array(vec![GgufValue::String("x".into())]),
        ));
        assert!(matches!(
            ModelConfig::from_gguf(&build_gguf(bad_eps, vec![])),
            Err(GgufError::InvalidArgument(_))
        ));

        // Missing vocab_size (no token_embd.weight, no tokenizer.ggml.tokens)
        assert!(matches!(
            ModelConfig::from_gguf(&build_gguf(base_kvs("llama"), vec![])),
            Err(GgufError::MissingMetadata(_))
        ));

        // Asymmetric value_length != head_dim
        let mut asym_v = base_kvs("llama");
        asym_v.push(("llama.attention.value_length", GgufValue::Uint32(32)));
        asym_v.push((
            "tokenizer.ggml.tokens",
            GgufValue::Array(vec![GgufValue::String("x".into())]),
        ));
        assert!(matches!(
            ModelConfig::from_gguf(&build_gguf(asym_v, vec![])),
            Err(GgufError::InvalidArgument(_))
        ));

        // Partial RoPE (rope.dimension_count != head_dim) is rejected instead of silently ignored
        let mut partial_rope = base_kvs("llama");
        partial_rope.push(("llama.rope.dimension_count", GgufValue::Uint32(8)));
        partial_rope.push((
            "tokenizer.ggml.tokens",
            GgufValue::Array(vec![GgufValue::String("x".into())]),
        ));
        assert!(matches!(
            ModelConfig::from_gguf(&build_gguf(partial_rope, vec![])),
            Err(GgufError::InvalidArgument(_))
        ));

        // Matching rope.dimension_count == head_dim (as emitted by llama.cpp) is accepted
        let mut full_rope = base_kvs("llama");
        full_rope.push(("llama.rope.dimension_count", GgufValue::Uint32(16)));
        full_rope.push((
            "tokenizer.ggml.tokens",
            GgufValue::Array(vec![GgufValue::String("x".into())]),
        ));
        assert!(ModelConfig::from_gguf(&build_gguf(full_rope, vec![])).is_ok());

        // token_embd.weight dims[0] != embedding_length rejected cleanly
        let mismatched_embd = build_gguf(
            base_kvs("llama"),
            vec![("token_embd.weight", vec![32, 16], GgmlType::F32)],
        );
        assert!(matches!(
            ModelConfig::from_gguf(&mismatched_embd),
            Err(GgufError::ShapeMismatch { ref name, .. }) if name == "token_embd.weight"
        ));

        // Negative Float64 that underflows to -0.0 in f32 is still rejected as negative
        let mut neg_f64_eps = base_kvs("llama");
        neg_f64_eps[5] = (
            "llama.attention.layer_norm_rms_epsilon",
            GgufValue::Float64(-1e-50),
        );
        neg_f64_eps.push((
            "tokenizer.ggml.tokens",
            GgufValue::Array(vec![GgufValue::String("x".into())]),
        ));
        assert!(matches!(
            ModelConfig::from_gguf(&build_gguf(neg_f64_eps, vec![])),
            Err(GgufError::InvalidArgument(_))
        ));

        // Non-string general.architecture rejected with InvalidMetadataType
        let bad_arch_type =
            build_gguf(vec![("general.architecture", GgufValue::Uint32(1))], vec![]);
        assert!(matches!(
            ModelConfig::from_gguf(&bad_arch_type),
            Err(GgufError::InvalidMetadataType { ref key, .. }) if key == "general.architecture"
        ));
    }

    #[test]
    fn supports_all_integer_and_float_metadata_variants_and_checked_accessors() {
        let gguf = build_gguf(
            vec![
                ("general.architecture", GgufValue::String("qwen2".into())),
                ("qwen2.block_count", GgufValue::Uint8(2)),
                ("qwen2.embedding_length", GgufValue::Int16(64)),
                ("qwen2.feed_forward_length", GgufValue::Uint16(128)),
                ("qwen2.attention.head_count", GgufValue::Int8(4)),
                ("qwen2.attention.head_count_kv", GgufValue::Int32(2)),
                ("qwen2.attention.key_length", GgufValue::Int64(16)),
                ("qwen2.rope.dimension_count", GgufValue::Uint64(16)),
                (
                    "qwen2.attention.layer_norm_rms_epsilon",
                    GgufValue::Float64(1e-6),
                ),
                ("qwen2.rope.freq_base", GgufValue::Float64(1_000_000.0)),
                ("qwen2.context_length", GgufValue::Uint64(2048)),
                ("qwen2.vocab_size", GgufValue::Int64(32)),
            ],
            vec![],
        );
        let cfg = ModelConfig::from_gguf(&gguf).expect("all integer/f64 variants should parse");
        assert_eq!(cfg.n_layers, 2);
        assert_eq!(cfg.n_embd, 64);
        assert_eq!(cfg.ffn_dim, 128);
        assert_eq!(cfg.n_heads, 4);
        assert_eq!(cfg.n_kv_heads, 2);
        assert_eq!(cfg.head_dim, 16);
        assert_eq!(cfg.vocab_size, 32);
        assert_eq!(cfg.context_length, 2048);
        assert_eq!(cfg.checked_q_dim(), Some(64));
        assert_eq!(cfg.checked_kv_dim(), Some(32));
        assert_eq!(cfg.checked_kv_group_size(), Some(2));

        // Negative signed integer rejected cleanly
        let neg_int = build_gguf(
            vec![
                ("general.architecture", GgufValue::String("llama".into())),
                ("llama.block_count", GgufValue::Int8(-1)),
            ],
            vec![],
        );
        assert!(matches!(
            ModelConfig::from_gguf(&neg_int),
            Err(GgufError::InvalidArgument(_))
        ));

        // Checked accessors never panic on manually constructed invalid configs
        let mut invalid = cfg;
        invalid.n_kv_heads = 0;
        assert_eq!(invalid.checked_kv_group_size(), None);
        invalid.n_heads = usize::MAX;
        invalid.head_dim = 2;
        assert_eq!(invalid.checked_q_dim(), None);
        invalid.n_kv_heads = usize::MAX;
        assert_eq!(invalid.checked_kv_dim(), None);
    }
}
