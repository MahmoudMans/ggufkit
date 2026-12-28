//! Memory, KV-cache, activation scratch, and bandwidth fit calculator.

use std::collections::BTreeMap;
use std::fmt;

use serde::Serialize;
use sysinfo::System;

use crate::error::{GgufError, Result};
use crate::gguf::{GgufFile, GgufValue};

/// Standard context lengths evaluated in the fit verdict matrix.
pub const CONTEXT_LENGTHS: [usize; 7] = [2048, 4096, 8192, 16384, 32768, 65536, 131072];

/// Binary gibibyte (used for RAM capacities and human-readable memory sizes).
pub const BYTES_PER_GIB: f64 = 1024.0 * 1024.0 * 1024.0;

/// Decimal gigabyte (used for memory bandwidth GB/s ceiling estimates).
pub const BYTES_PER_GB: f64 = 1_000_000_000.0;

/// Returns the platform default safe usable RAM ceiling percentage.
///
/// macOS / Apple Silicon defaults to `75.0%` per `SPEC.md` Section 4.2;
/// Linux and other platforms default to `80.0%` (recorded in `DECISIONS.md` ADR-004).
pub const fn default_headroom_pct() -> f64 {
    if cfg!(target_os = "macos") {
        75.0
    } else {
        80.0
    }
}

/// KV-cache element storage precision evaluated by the fit calculator.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize)]
#[allow(non_camel_case_types)]
pub enum KvDtype {
    /// IEEE 754 FP16 KV cache (`2.0` bytes/elem).
    F16,
    /// GGML Q8_0 quantized KV cache (`34.0 / 32.0 = 1.0625` bytes/elem).
    Q8_0,
    /// GGML Q4_0 quantized KV cache (`18.0 / 32.0 = 0.5625` bytes/elem).
    Q4_0,
}

impl KvDtype {
    /// All KV precisions included in the fit verdict matrix.
    pub const ALL: [Self; 3] = [Self::F16, Self::Q8_0, Self::Q4_0];

    /// Effective storage cost per element in bytes.
    pub const fn bytes_per_elem(self) -> f64 {
        match self {
            Self::F16 => 2.0,
            Self::Q8_0 => 34.0 / 32.0,
            Self::Q4_0 => 18.0 / 32.0,
        }
    }

    /// Canonical display name.
    pub const fn name(self) -> &'static str {
        match self {
            Self::F16 => "F16",
            Self::Q8_0 => "Q8_0",
            Self::Q4_0 => "Q4_0",
        }
    }
}

impl fmt::Display for KvDtype {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// Memory-fit classification against the safe RAM budget.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "UPPERCASE")]
pub enum FitVerdict {
    /// `total_bytes <= safe_budget_bytes * 0.85`.
    Fits,
    /// `safe_budget_bytes * 0.85 < total_bytes <= safe_budget_bytes`.
    Tight,
    /// `total_bytes > safe_budget_bytes`.
    Oom,
}

impl FitVerdict {
    /// Uppercase label displayed in tables and JSON.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Fits => "FITS",
            Self::Tight => "TIGHT",
            Self::Oom => "OOM",
        }
    }
}

impl fmt::Display for FitVerdict {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// Caller-configurable parameters for [`calculate_fit`].
#[derive(Debug, Clone)]
pub struct FitOptions {
    /// Optional target RAM (or VRAM) capacity override in GiB.
    pub ram_gb: Option<f64>,
    /// Optional safe usable RAM ceiling percentage `(0, 100]`.
    pub headroom_pct: Option<f64>,
    /// Optional memory bandwidth in GB/s for theoretical decode ceiling estimate.
    pub bandwidth_gbs: Option<f64>,
    /// Micro-batch size used in activation scratch buffer estimation.
    pub batch_size: usize,
}

impl Default for FitOptions {
    fn default() -> Self {
        Self {
            ram_gb: None,
            headroom_pct: None,
            bandwidth_gbs: None,
            batch_size: 1,
        }
    }
}

/// Per-quantization-format byte and tensor summary.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct QuantBreakdown {
    /// GGML type label (e.g. `Q4_K`, `Q8_0`, `F32`).
    pub ggml_type: String,
    /// Number of tensors stored in this format.
    pub tensor_count: usize,
    /// Total logical elements across tensors of this format.
    pub element_count: u64,
    /// Exact encoded payload bytes across tensors of this format.
    pub bytes: u64,
}

/// Single cell in the `(context_length, kv_dtype)` fit matrix.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct KvFitEntry {
    /// KV-cache precision.
    pub kv_dtype: KvDtype,
    /// Exact KV-cache bytes for this context length and precision.
    pub kv_cache_bytes: u64,
    /// Conservative activation/compute scratch buffer bytes.
    pub scratch_bytes: u64,
    /// Total required bytes (`weights_bytes + kv_cache_bytes + scratch_bytes`).
    pub total_bytes: u64,
    /// Fit verdict against `safe_budget_bytes`.
    pub verdict: FitVerdict,
}

/// One row of the fit matrix corresponding to a single context length.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ContextFitRow {
    /// Context length in tokens.
    pub ctx_len: usize,
    /// Entries ordered as `[F16, Q8_0, Q4_0]`.
    pub entries: Vec<KvFitEntry>,
}

/// Exact architecture and tensor-size summary extracted from a [`GgufFile`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ModelMemoryStats {
    /// Architecture prefix from `general.architecture` (defaults to `"llama"` if absent).
    pub architecture: String,
    /// Optional human-readable model name (`general.name`).
    pub model_name: Option<String>,
    /// Transformer layer count (`{arch}.block_count`).
    pub n_layers: u64,
    /// Hidden embedding width (`{arch}.embedding_length`).
    pub n_embd: u64,
    /// Number of query attention heads (`{arch}.attention.head_count`).
    pub n_heads: u64,
    /// Number of key/value heads (`{arch}.attention.head_count_kv`, defaults to `n_heads`).
    pub n_kv_heads: u64,
    /// Per-head dimension (`{arch}.attention.key_length` or `n_embd / n_heads`).
    pub head_dim: u64,
    /// Vocabulary size inferred from metadata or `token_embd.weight`.
    pub vocab_size: u64,
    /// Optional model training context length (`{arch}.context_length`).
    pub train_context_length: Option<u64>,
    /// Total parameter count summed across all tensors.
    pub total_params: u64,
    /// Exact total weight payload bytes summed across all tensors.
    pub weights_bytes: u64,
    /// Full GGUF file length in bytes.
    pub file_bytes: u64,
    /// Per-quantization breakdown sorted by descending byte count.
    pub quant_breakdown: Vec<QuantBreakdown>,
}

/// Full memory-fit calculation report for a GGUF model.
#[derive(Debug, Clone, Serialize)]
pub struct FitReport {
    /// Model architecture and exact weight statistics.
    pub model: ModelMemoryStats,
    /// Detected host total physical RAM in bytes.
    pub host_total_ram_bytes: u64,
    /// Detected host currently available RAM in bytes.
    pub host_available_ram_bytes: u64,
    /// Target RAM bytes used for the fit calculation (override or host total).
    pub target_ram_bytes: u64,
    /// Applied usable RAM headroom percentage.
    pub headroom_pct: f64,
    /// Safe usable memory ceiling in bytes (`floor(target_ram_bytes * headroom_pct / 100)`).
    pub safe_budget_bytes: u64,
    /// Optional memory bandwidth in GB/s supplied by the caller.
    pub bandwidth_gbs: Option<f64>,
    /// Theoretical decode ceiling in tokens/sec (`bandwidth_gbs / weights_gb`).
    pub theoretical_decode_tok_s: Option<f64>,
    /// Verdict matrix across `2k..128k` × `[F16, Q8_0, Q4_0]`.
    pub matrix: Vec<ContextFitRow>,
}

/// Computes exact KV-cache bytes for `(n_layers, n_kv_heads, head_dim, ctx_len, kv_dtype)`.
///
/// Formula: `2 * n_layers * n_kv_heads * head_dim * ctx_len * bytes_per_elem`,
/// computed in exact `u128` rational arithmetic (ceiling for quantized blocks).
pub fn kv_cache_bytes(
    n_layers: u64,
    n_kv_heads: u64,
    head_dim: u64,
    ctx_len: usize,
    kv_dtype: KvDtype,
) -> Result<u64> {
    let elems = 2_u128
        .checked_mul(u128::from(n_layers))
        .and_then(|v| v.checked_mul(u128::from(n_kv_heads)))
        .and_then(|v| v.checked_mul(u128::from(head_dim)))
        .and_then(|v| v.checked_mul(ctx_len as u128))
        .ok_or_else(|| GgufError::BoundsOverflow("KV-cache element count overflow".to_string()))?;

    let bytes_u128 = match kv_dtype {
        KvDtype::F16 => elems
            .checked_mul(2)
            .ok_or_else(|| GgufError::BoundsOverflow("KV-cache F16 byte overflow".to_string()))?,
        KvDtype::Q8_0 => elems
            .checked_mul(34)
            .map(|v| v.div_ceil(32))
            .ok_or_else(|| GgufError::BoundsOverflow("KV-cache Q8_0 byte overflow".to_string()))?,
        KvDtype::Q4_0 => elems
            .checked_mul(18)
            .map(|v| v.div_ceil(32))
            .ok_or_else(|| GgufError::BoundsOverflow("KV-cache Q4_0 byte overflow".to_string()))?,
    };

    u64::try_from(bytes_u128)
        .map_err(|_| GgufError::BoundsOverflow("KV-cache byte count exceeds u64::MAX".to_string()))
}

/// Computes the conservative activation/compute scratch buffer estimate:
/// `batch_size * n_embd * 4 * 6 + vocab_size * 4 + n_heads * ctx_len * 4`.
pub fn scratch_bytes(
    batch_size: usize,
    n_embd: u64,
    vocab_size: u64,
    n_heads: u64,
    ctx_len: usize,
) -> Result<u64> {
    let act_term = (batch_size as u128)
        .checked_mul(u128::from(n_embd))
        .and_then(|v| v.checked_mul(24))
        .ok_or_else(|| GgufError::BoundsOverflow("scratch activation term overflow".to_string()))?;
    let logit_term = u128::from(vocab_size)
        .checked_mul(4)
        .ok_or_else(|| GgufError::BoundsOverflow("scratch logits term overflow".to_string()))?;
    let attn_term = u128::from(n_heads)
        .checked_mul(ctx_len as u128)
        .and_then(|v| v.checked_mul(4))
        .ok_or_else(|| GgufError::BoundsOverflow("scratch attention term overflow".to_string()))?;
    let total = act_term
        .checked_add(logit_term)
        .and_then(|v| v.checked_add(attn_term))
        .ok_or_else(|| GgufError::BoundsOverflow("scratch bytes overflow".to_string()))?;

    u64::try_from(total)
        .map_err(|_| GgufError::BoundsOverflow("scratch bytes exceed u64::MAX".to_string()))
}

/// Computes `floor(target_ram_bytes * headroom_pct / 100.0)` using exact `u128`
/// rational arithmetic so binary `f64` rounding of `headroom_pct / 100.0`
/// (e.g. `100 GiB * (29.0 / 100.0) = 29 GiB - 1 B`, `1000 * 75.1%`, or `0.55%`)
/// and `u64 -> f64` truncation above `2^53` never lose or gain a byte.
pub fn compute_safe_budget(target_ram_bytes: u64, headroom_pct: f64) -> u64 {
    if !headroom_pct.is_finite() || headroom_pct <= 0.0 || target_ram_bytes == 0 {
        return 0;
    }
    if headroom_pct >= 100.0 {
        return target_ram_bytes;
    }
    if headroom_pct.fract() == 0.0 {
        return ((u128::from(target_ram_bytes) * (headroom_pct as u128)) / 100) as u64;
    }
    // Match every two-decimal percentage `0.01..=99.99` via exact IEEE 754 round-trip
    // (direct `fract() == 0.0` on `pct * 100.0` misses 1,146 of 9,999 values such as `75.1` and `0.55`).
    let hundredths = (headroom_pct * 100.0).round();
    if hundredths > 0.0 && hundredths < 10_000.0 && (hundredths / 100.0) == headroom_pct {
        return ((u128::from(target_ram_bytes) * (hundredths as u128)) / 10_000) as u64;
    }
    // Exact dyadic rational fallback for arbitrary finite IEEE 754 `f64` percentages in `(0, 100)`:
    // decode `headroom_pct = mantissa * 2^(-shift)` (53-bit significand) and compute
    // `floor((target_ram_bytes * mantissa) / (100 * 2^shift)) == ((ram * mantissa) / 100) >> shift`
    // in `u128` without ever casting `target_ram_bytes` to `f64`.
    let bits = headroom_pct.to_bits();
    let exp_bits = ((bits >> 52) & 0x7FF) as u32;
    if exp_bits == 0 {
        // Subnormal `f64` (< 2^-1022): `u64::MAX * headroom_pct / 100 < 1`.
        return 0;
    }
    let frac_bits = bits & ((1_u64 << 52) - 1);
    let mantissa = (1_u64 << 52) | frac_bits;
    // Since `0 < headroom_pct < 100 < 2^7`, `exp_bits <= 1023 + 6 = 1029`, so `shift >= 46`.
    let Some(shift) = 1075_u32.checked_sub(exp_bits) else {
        return target_ram_bytes;
    };
    if shift >= 128 {
        return 0;
    }
    let prod = u128::from(target_ram_bytes) * u128::from(mantissa);
    (((prod / 100) >> shift) as u64).min(target_ram_bytes)
}

/// Classifies total required memory against `safe_budget_bytes`.
///
/// Uses exact `u128` rational arithmetic (`total * 100 <= budget * 85`) so exact
/// 85% boundaries (such as `51 / 60` or `51 GiB / 60 GiB`) and values above `2^53`
/// never suffer binary floating-point rounding drift.
pub fn classify_verdict(total_bytes: u64, safe_budget_bytes: u64) -> FitVerdict {
    if u128::from(total_bytes) * 100 <= u128::from(safe_budget_bytes) * 85 {
        FitVerdict::Fits
    } else if total_bytes <= safe_budget_bytes {
        FitVerdict::Tight
    } else {
        FitVerdict::Oom
    }
}

/// Extracts exact model hyperparameters and weight byte breakdown from `gguf`.
pub fn extract_model_memory_stats(gguf: &GgufFile) -> Result<ModelMemoryStats> {
    let architecture = match gguf.get_metadata("general.architecture") {
        Some(value) => value
            .as_str()
            .ok_or_else(|| GgufError::InvalidMetadataType {
                key: "general.architecture".to_string(),
                expected: "STRING",
                actual: value.value_type().to_string(),
            })?
            .to_string(),
        None => "llama".to_string(),
    };
    let model_name = gguf
        .get_metadata("general.name")
        .and_then(GgufValue::as_str)
        .map(str::to_owned);

    let n_layers = read_required_u64(gguf, &format!("{architecture}.block_count"))?;
    if n_layers == 0 {
        return Err(GgufError::InvalidArgument(format!(
            "{architecture}.block_count must be greater than 0"
        )));
    }
    let n_embd = read_required_u64(gguf, &format!("{architecture}.embedding_length"))?;
    if n_embd == 0 {
        return Err(GgufError::InvalidArgument(format!(
            "{architecture}.embedding_length must be greater than 0"
        )));
    }
    let n_heads = read_required_u64(gguf, &format!("{architecture}.attention.head_count"))?;
    if n_heads == 0 {
        return Err(GgufError::InvalidArgument(format!(
            "{architecture}.attention.head_count must be greater than 0"
        )));
    }

    let n_kv_heads = read_optional_u64(gguf, &format!("{architecture}.attention.head_count_kv"))?
        .unwrap_or(n_heads);
    if n_kv_heads == 0 {
        return Err(GgufError::InvalidArgument(format!(
            "{architecture}.attention.head_count_kv must be greater than 0"
        )));
    }

    let key_length = read_optional_u64(gguf, &format!("{architecture}.attention.key_length"))?;
    let head_dim = key_length.unwrap_or(n_embd / n_heads);
    if head_dim == 0 {
        return Err(GgufError::InvalidArgument(
            "computed head_dim must be greater than 0".to_string(),
        ));
    }

    let train_context_length = read_optional_u64(gguf, &format!("{architecture}.context_length"))?;
    let vocab_size = infer_vocab_size(gguf, &architecture)?;

    let mut total_params: u64 = 0;
    let mut weights_bytes: u64 = 0;
    let mut by_type: BTreeMap<String, (usize, u64, u64)> = BTreeMap::new();

    for info in gguf.tensors() {
        let elems = info.num_elements()?;
        let bytes = info.byte_size()?;
        total_params = total_params.checked_add(elems).ok_or_else(|| {
            GgufError::BoundsOverflow("model parameter count overflow".to_string())
        })?;
        weights_bytes = weights_bytes.checked_add(bytes).ok_or_else(|| {
            GgufError::BoundsOverflow("model weight byte sum overflow".to_string())
        })?;

        let type_name = info.ggml_type.name();
        if let Some(entry) = by_type.get_mut(type_name) {
            entry.0 += 1;
            entry.1 = entry.1.saturating_add(elems);
            entry.2 = entry.2.saturating_add(bytes);
        } else {
            by_type.insert(type_name.to_string(), (1, elems, bytes));
        }
    }

    let mut quant_breakdown: Vec<QuantBreakdown> = by_type
        .into_iter()
        .map(
            |(ggml_type, (tensor_count, element_count, bytes))| QuantBreakdown {
                ggml_type,
                tensor_count,
                element_count,
                bytes,
            },
        )
        .collect();
    quant_breakdown.sort_by(|a, b| {
        b.bytes
            .cmp(&a.bytes)
            .then_with(|| a.ggml_type.cmp(&b.ggml_type))
    });

    Ok(ModelMemoryStats {
        architecture,
        model_name,
        n_layers,
        n_embd,
        n_heads,
        n_kv_heads,
        head_dim,
        vocab_size,
        train_context_length,
        total_params,
        weights_bytes,
        file_bytes: gguf.file_len(),
        quant_breakdown,
    })
}

/// Computes the complete memory-fit report for `gguf` using host RAM or overrides.
pub fn calculate_fit(gguf: &GgufFile, options: &FitOptions) -> Result<FitReport> {
    if options.batch_size == 0 {
        return Err(GgufError::InvalidArgument(
            "batch_size must be at least 1".to_string(),
        ));
    }

    let headroom_pct = options.headroom_pct.unwrap_or_else(default_headroom_pct);
    if !headroom_pct.is_finite() || headroom_pct <= 0.0 || headroom_pct > 100.0 {
        return Err(GgufError::InvalidArgument(format!(
            "headroom_pct must be in (0, 100], got {headroom_pct}"
        )));
    }

    let override_target_ram_bytes = match options.ram_gb {
        Some(ram_gb) => {
            if !ram_gb.is_finite() || ram_gb <= 0.0 {
                return Err(GgufError::InvalidArgument(format!(
                    "ram_gb must be a positive finite number, got {ram_gb}"
                )));
            }
            let scaled = (ram_gb * BYTES_PER_GIB).round();
            if !scaled.is_finite() || scaled >= 18_446_744_073_709_551_616.0_f64 {
                return Err(GgufError::InvalidArgument(format!(
                    "ram_gb ({ram_gb}) exceeds maximum representable byte capacity"
                )));
            }
            Some(scaled.max(1.0) as u64)
        }
        None => None,
    };

    if let Some(bw) = options.bandwidth_gbs {
        if !bw.is_finite() || bw <= 0.0 {
            return Err(GgufError::InvalidArgument(format!(
                "bandwidth_gbs must be a positive finite number, got {bw}"
            )));
        }
    }

    let model = extract_model_memory_stats(gguf)?;

    let mut sys = System::new();
    sys.refresh_memory();
    let host_total_ram_bytes = sys.total_memory();
    let host_available_ram_bytes = sys.available_memory();

    let target_ram_bytes = override_target_ram_bytes.unwrap_or(host_total_ram_bytes);

    let safe_budget_bytes = compute_safe_budget(target_ram_bytes, headroom_pct);

    let theoretical_decode_tok_s = options.bandwidth_gbs.and_then(|bw| {
        if model.weights_bytes == 0 {
            None
        } else {
            let weights_gb = (model.weights_bytes as f64) / BYTES_PER_GB;
            let tok_s = bw / weights_gb;
            tok_s.is_finite().then_some(tok_s)
        }
    });

    let mut matrix = Vec::with_capacity(CONTEXT_LENGTHS.len());
    for &ctx_len in &CONTEXT_LENGTHS {
        let scratch = scratch_bytes(
            options.batch_size,
            model.n_embd,
            model.vocab_size,
            model.n_heads,
            ctx_len,
        )?;
        let mut entries = Vec::with_capacity(KvDtype::ALL.len());
        for &kv_dtype in &KvDtype::ALL {
            let kv_bytes = kv_cache_bytes(
                model.n_layers,
                model.n_kv_heads,
                model.head_dim,
                ctx_len,
                kv_dtype,
            )?;
            let total_bytes = model
                .weights_bytes
                .checked_add(kv_bytes)
                .and_then(|v| v.checked_add(scratch))
                .ok_or_else(|| {
                    GgufError::BoundsOverflow(format!(
                        "total memory bytes overflow at ctx_len={ctx_len}, kv_dtype={kv_dtype}"
                    ))
                })?;
            let verdict = classify_verdict(total_bytes, safe_budget_bytes);
            entries.push(KvFitEntry {
                kv_dtype,
                kv_cache_bytes: kv_bytes,
                scratch_bytes: scratch,
                total_bytes,
                verdict,
            });
        }
        matrix.push(ContextFitRow { ctx_len, entries });
    }

    Ok(FitReport {
        model,
        host_total_ram_bytes,
        host_available_ram_bytes,
        target_ram_bytes,
        headroom_pct,
        safe_budget_bytes,
        bandwidth_gbs: options.bandwidth_gbs,
        theoretical_decode_tok_s,
        matrix,
    })
}

/// Formats a byte count in human-readable binary units (`B`, `KiB`, `MiB`, `GiB`).
pub fn format_bytes(bytes: u64) -> String {
    const KIB: f64 = 1024.0;
    const MIB: f64 = KIB * 1024.0;
    const GIB: f64 = MIB * 1024.0;

    let b = bytes as f64;
    if b >= GIB {
        format!("{:.2} GiB", b / GIB)
    } else if b >= MIB {
        format!("{:.2} MiB", b / MIB)
    } else if b >= KIB {
        format!("{:.2} KiB", b / KIB)
    } else {
        format!("{bytes} B")
    }
}

/// Formats a parameter count using compact suffixes (`K`, `M`, `B`).
pub fn format_params(params: u64) -> String {
    let p = params as f64;
    if p >= 1_000_000_000.0 {
        format!("{:.2}B", p / 1_000_000_000.0)
    } else if p >= 1_000_000.0 {
        format!("{:.2}M", p / 1_000_000.0)
    } else if p >= 1_000.0 {
        format!("{:.2}K", p / 1_000.0)
    } else {
        params.to_string()
    }
}

impl fmt::Display for FitReport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let name = self.model.model_name.as_deref().unwrap_or("<unnamed>");
        writeln!(f, "Model:          {name} ({})", self.model.architecture)?;
        writeln!(
            f,
            "Parameters:     {} | Weights: {} | File: {}",
            format_params(self.model.total_params),
            format_bytes(self.model.weights_bytes),
            format_bytes(self.model.file_bytes),
        )?;
        writeln!(
            f,
            "Architecture:   {} layers | embd {} | heads {}/{} | head_dim {} | vocab {}",
            self.model.n_layers,
            self.model.n_embd,
            self.model.n_heads,
            self.model.n_kv_heads,
            self.model.head_dim,
            self.model.vocab_size,
        )?;
        writeln!(
            f,
            "Memory Budget:  {} target RAM x {:.1}% headroom = {} safe budget",
            format_bytes(self.target_ram_bytes),
            self.headroom_pct,
            format_bytes(self.safe_budget_bytes),
        )?;
        writeln!(
            f,
            "Host RAM:       {} total | {} available",
            format_bytes(self.host_total_ram_bytes),
            format_bytes(self.host_available_ram_bytes),
        )?;
        if let (Some(bw), Some(tok_s)) = (self.bandwidth_gbs, self.theoretical_decode_tok_s) {
            writeln!(
                f,
                "Decode Ceiling: {:.1} tok/s (theoretical @ {:.1} GB/s)",
                tok_s, bw
            )?;
        }
        writeln!(f)?;
        writeln!(
            f,
            "{:<8} | {:<20} | {:<20} | {:<20}",
            "CONTEXT", "F16 KV", "Q8_0 KV", "Q4_0 KV"
        )?;
        writeln!(f, "{:-<8}-+-{:-<20}-+-{:-<20}-+-{:-<20}", "", "", "", "")?;
        for row in &self.matrix {
            let ctx_label = if row.ctx_len >= 1024 && row.ctx_len % 1024 == 0 {
                format!("{}k", row.ctx_len / 1024)
            } else {
                row.ctx_len.to_string()
            };
            let cell = |idx: usize| -> String {
                match row.entries.get(idx) {
                    Some(entry) => {
                        format!("{} ({})", format_bytes(entry.total_bytes), entry.verdict)
                    }
                    None => "n/a".to_string(),
                }
            };
            writeln!(
                f,
                "{:<8} | {:<20} | {:<20} | {:<20}",
                ctx_label,
                cell(0),
                cell(1),
                cell(2),
            )?;
        }
        Ok(())
    }
}

fn value_as_u64_flexible(key: &str, value: &GgufValue) -> Result<u64> {
    match value {
        GgufValue::Uint8(v) => Ok(u64::from(*v)),
        GgufValue::Uint16(v) => Ok(u64::from(*v)),
        GgufValue::Uint32(v) => Ok(u64::from(*v)),
        GgufValue::Uint64(v) => Ok(*v),
        GgufValue::Int8(v) if *v >= 0 => Ok(*v as u64),
        GgufValue::Int16(v) if *v >= 0 => Ok(*v as u64),
        GgufValue::Int32(v) if *v >= 0 => Ok(*v as u64),
        GgufValue::Int64(v) if *v >= 0 => Ok(*v as u64),
        other => Err(GgufError::InvalidMetadataType {
            key: key.to_string(),
            expected: "non-negative integer",
            actual: other.value_type().to_string(),
        }),
    }
}

fn read_optional_u64(gguf: &GgufFile, key: &str) -> Result<Option<u64>> {
    match gguf.get_metadata(key) {
        Some(value) => value_as_u64_flexible(key, value).map(Some),
        None => Ok(None),
    }
}

fn read_required_u64(gguf: &GgufFile, key: &str) -> Result<u64> {
    let value = gguf
        .get_metadata(key)
        .ok_or_else(|| GgufError::MissingMetadata(key.to_string()))?;
    value_as_u64_flexible(key, value)
}

fn infer_vocab_size(gguf: &GgufFile, arch: &str) -> Result<u64> {
    if let Some(embd) = gguf.tensor_by_name("token_embd.weight") {
        if embd.dims.len() == 2 {
            return Ok(embd.dims[1]);
        }
    }
    if let Some(tokens) = gguf.get_metadata("tokenizer.ggml.tokens") {
        let items = tokens
            .as_array()
            .ok_or_else(|| GgufError::InvalidMetadataType {
                key: "tokenizer.ggml.tokens".to_string(),
                expected: "ARRAY",
                actual: tokens.value_type().to_string(),
            })?;
        return Ok(items.len() as u64);
    }
    Ok(read_optional_u64(gguf, &format!("{arch}.vocab_size"))?.unwrap_or(0))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn computes_exact_kv_cache_and_scratch_bytes() {
        // 32 layers, 8 kv heads, 128 head_dim, 4096 ctx
        // elems = 2 * 32 * 8 * 128 * 4096 = 268_435_456
        assert_eq!(
            kv_cache_bytes(32, 8, 128, 4096, KvDtype::F16).unwrap(),
            536_870_912
        );
        assert_eq!(
            kv_cache_bytes(32, 8, 128, 4096, KvDtype::Q8_0).unwrap(),
            285_212_672
        );
        assert_eq!(
            kv_cache_bytes(32, 8, 128, 4096, KvDtype::Q4_0).unwrap(),
            150_994_944
        );

        // batch=1, n_embd=4096, vocab=32000, n_heads=32, ctx=2048
        // 1*4096*24 + 32000*4 + 32*2048*4 = 98_304 + 128_000 + 262_144 = 488_448
        assert_eq!(scratch_bytes(1, 4096, 32_000, 32, 2048).unwrap(), 488_448);
    }

    #[test]
    fn classifies_exact_verdict_boundaries() {
        let budget = 1000;
        assert_eq!(classify_verdict(850, budget), FitVerdict::Fits);
        assert_eq!(classify_verdict(851, budget), FitVerdict::Tight);
        assert_eq!(classify_verdict(1000, budget), FitVerdict::Tight);
        assert_eq!(classify_verdict(1001, budget), FitVerdict::Oom);
    }

    #[test]
    fn rejects_invalid_fit_options() {
        let bytes = {
            let mut b = Vec::new();
            b.extend_from_slice(b"GGUF");
            b.extend_from_slice(&3u32.to_le_bytes());
            b.extend_from_slice(&0u64.to_le_bytes());
            b.extend_from_slice(&0u64.to_le_bytes());
            b
        };
        let gguf = GgufFile::from_bytes(bytes).unwrap();

        for bad_ram in [0.0, -1.0, f64::NAN, f64::INFINITY, 1e20, 1e300] {
            let opts = FitOptions {
                ram_gb: Some(bad_ram),
                ..Default::default()
            };
            assert!(matches!(
                calculate_fit(&gguf, &opts),
                Err(GgufError::InvalidArgument(_))
            ));
        }
        for bad_pct in [0.0, -5.0, 100.1, f64::NAN] {
            let opts = FitOptions {
                headroom_pct: Some(bad_pct),
                ..Default::default()
            };
            assert!(matches!(
                calculate_fit(&gguf, &opts),
                Err(GgufError::InvalidArgument(_))
            ));
        }
        for bad_bw in [0.0, -10.0, f64::INFINITY] {
            let opts = FitOptions {
                bandwidth_gbs: Some(bad_bw),
                ..Default::default()
            };
            assert!(matches!(
                calculate_fit(&gguf, &opts),
                Err(GgufError::InvalidArgument(_))
            ));
        }
        let zero_batch = FitOptions {
            batch_size: 0,
            ..Default::default()
        };
        assert!(matches!(
            calculate_fit(&gguf, &zero_batch),
            Err(GgufError::InvalidArgument(_))
        ));
    }

    #[test]
    fn formats_bytes_and_params_cleanly() {
        assert_eq!(format_bytes(512), "512 B");
        assert_eq!(format_bytes(2048), "2.00 KiB");
        assert_eq!(format_bytes(5 * 1024 * 1024), "5.00 MiB");
        assert_eq!(format_bytes(2 * 1024 * 1024 * 1024), "2.00 GiB");
        assert_eq!(format_params(42), "42");
        assert_eq!(format_params(135_000_000), "135.00M");
        assert_eq!(format_params(7_200_000_000), "7.20B");
    }

    #[test]
    fn classify_verdict_is_exact_at_85_pct_where_f64_underestimates() {
        // In IEEE 754 f64, `60.0 * 0.85 = 50.99999999999999 < 51.0` even though 51 / 60 == 85%.
        assert_eq!(classify_verdict(51, 60), FitVerdict::Fits);
        assert_eq!(classify_verdict(52, 60), FitVerdict::Tight);
        assert_eq!(classify_verdict(60, 60), FitVerdict::Tight);
        assert_eq!(classify_verdict(61, 60), FitVerdict::Oom);

        // 51 GiB out of 60 GiB safe budget (e.g., 80 GiB RAM * 75% headroom) is exact 85%.
        let gib = 1024_u64 * 1024 * 1024;
        assert_eq!(classify_verdict(51 * gib, 60 * gib), FitVerdict::Fits);
        assert_eq!(classify_verdict(51 * gib + 1, 60 * gib), FitVerdict::Tight);

        // Exact above 2^53 where f64 loses integer precision.
        let big_budget = 20_u64 * (1_u64 << 54);
        let big_85 = 17_u64 * (1_u64 << 54);
        assert_eq!(classify_verdict(big_85, big_budget), FitVerdict::Fits);
        assert_eq!(classify_verdict(big_85 + 1, big_budget), FitVerdict::Tight);
    }

    #[test]
    fn fit_supports_int8_int16_metadata_and_rejects_non_string_arch() {
        use crate::gguf::{GgufValueType, GGUF_MAGIC};

        let write_str = |buf: &mut Vec<u8>, s: &str| {
            buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
            buf.extend_from_slice(s.as_bytes());
        };

        // Valid GGUF using Int8 and Int16 hyperparameters.
        let mut buf = Vec::new();
        buf.extend_from_slice(&GGUF_MAGIC);
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes());
        buf.extend_from_slice(&5u64.to_le_bytes());

        write_str(&mut buf, "general.architecture");
        buf.extend_from_slice(&(GgufValueType::String as u32).to_le_bytes());
        write_str(&mut buf, "qwen2");

        write_str(&mut buf, "qwen2.block_count");
        buf.extend_from_slice(&(GgufValueType::Int8 as u32).to_le_bytes());
        buf.push(2i8 as u8);

        write_str(&mut buf, "qwen2.embedding_length");
        buf.extend_from_slice(&(GgufValueType::Int16 as u32).to_le_bytes());
        buf.extend_from_slice(&64i16.to_le_bytes());

        write_str(&mut buf, "qwen2.attention.head_count");
        buf.extend_from_slice(&(GgufValueType::Int8 as u32).to_le_bytes());
        buf.push(4i8 as u8);

        write_str(&mut buf, "qwen2.attention.head_count_kv");
        buf.extend_from_slice(&(GgufValueType::Int16 as u32).to_le_bytes());
        buf.extend_from_slice(&2i16.to_le_bytes());

        let gguf = GgufFile::from_bytes(buf).unwrap();
        let report = calculate_fit(
            &gguf,
            &FitOptions {
                ram_gb: Some(16.0),
                ..Default::default()
            },
        )
        .expect("fit should accept Int8/Int16 metadata");
        assert_eq!(report.model.architecture, "qwen2");
        assert_eq!(report.model.n_layers, 2);
        assert_eq!(report.model.n_embd, 64);
        assert_eq!(report.model.n_heads, 4);
        assert_eq!(report.model.n_kv_heads, 2);
        assert_eq!(report.model.head_dim, 16);

        // Non-string general.architecture must fail with InvalidMetadataType instead of silently falling back.
        let mut bad_arch = Vec::new();
        bad_arch.extend_from_slice(&GGUF_MAGIC);
        bad_arch.extend_from_slice(&3u32.to_le_bytes());
        bad_arch.extend_from_slice(&0u64.to_le_bytes());
        bad_arch.extend_from_slice(&1u64.to_le_bytes());
        write_str(&mut bad_arch, "general.architecture");
        bad_arch.extend_from_slice(&(GgufValueType::Uint32 as u32).to_le_bytes());
        bad_arch.extend_from_slice(&7u32.to_le_bytes());

        let bad_gguf = GgufFile::from_bytes(bad_arch).unwrap();
        assert!(matches!(
            extract_model_memory_stats(&bad_gguf),
            Err(GgufError::InvalidMetadataType { ref key, .. }) if key == "general.architecture"
        ));
    }

    #[test]
    fn compute_safe_budget_avoids_f64_headroom_truncation() {
        let gib = 1024_u64 * 1024 * 1024;
        // In IEEE 754 f64, `100 GiB * (29.0 / 100.0)` truncates to `29 GiB - 1` (likewise 57%, 58%).
        for pct in [29_u64, 57, 58, 60, 70, 75, 80, 85, 90, 100] {
            assert_eq!(
                compute_safe_budget(100 * gib, pct as f64),
                pct * gib,
                "100 GiB @ {pct}% must equal exact {pct} GiB"
            );
        }
        assert_eq!(compute_safe_budget(200, 29.0), 58);
        assert_eq!(compute_safe_budget(200, 85.0), 170);
        assert_eq!(compute_safe_budget(1000, 75.5), 755);
        // Hundredths where `(pct * 100.0).fract() != 0.0` in binary f64 must still be exact.
        assert_eq!(compute_safe_budget(1000, 75.1), 751);
        assert_eq!(compute_safe_budget(1000, 85.1), 851);
        assert_eq!(compute_safe_budget(10_000, 0.29), 29);
        assert_eq!(compute_safe_budget(10_000, 0.57), 57);
        assert_eq!(
            compute_safe_budget((1_u64 << 60) + 1000, 0.55),
            (((u128::from((1_u64 << 60) + 1000)) * 55) / 10_000) as u64
        );
        // Non-hundredth exact binary float (75.125% = 601/800) above 2^53 must stay exact.
        assert_eq!(
            compute_safe_budget((1_u64 << 60) + 1000, 75.125),
            (((u128::from((1_u64 << 60) + 1000)) * 601) / 800) as u64
        );
        assert_eq!(compute_safe_budget(u64::MAX, 100.0), u64::MAX);
        assert_eq!(compute_safe_budget(u64::MAX, 50.0), u64::MAX / 2);
        assert_eq!(compute_safe_budget(u64::MAX, f64::from_bits(1)), 0);
        assert!(compute_safe_budget(u64::MAX, 99.9999) > u64::MAX / 2);
    }

    #[test]
    fn rejects_zero_layers_zero_embd_bad_vocab_and_prefers_padded_embd_vocab() {
        use crate::gguf::{align_up, GgmlType, GgufValueType, GGUF_MAGIC};

        let write_str = |buf: &mut Vec<u8>, s: &str| {
            buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
            buf.extend_from_slice(s.as_bytes());
        };
        let make_gguf = |block_count: u32,
                         n_embd: u32,
                         extra_kv: Option<(&str, GgufValueType, Vec<u8>)>,
                         with_padded_embd: bool| {
            let tensor_count = u64::from(with_padded_embd);
            let kv_count = 5u64 + u64::from(extra_kv.is_some());
            let mut buf = Vec::new();
            buf.extend_from_slice(&GGUF_MAGIC);
            buf.extend_from_slice(&3u32.to_le_bytes());
            buf.extend_from_slice(&tensor_count.to_le_bytes());
            buf.extend_from_slice(&kv_count.to_le_bytes());

            write_str(&mut buf, "general.architecture");
            buf.extend_from_slice(&(GgufValueType::String as u32).to_le_bytes());
            write_str(&mut buf, "qwen2");

            write_str(&mut buf, "qwen2.block_count");
            buf.extend_from_slice(&(GgufValueType::Uint32 as u32).to_le_bytes());
            buf.extend_from_slice(&block_count.to_le_bytes());

            write_str(&mut buf, "qwen2.embedding_length");
            buf.extend_from_slice(&(GgufValueType::Uint32 as u32).to_le_bytes());
            buf.extend_from_slice(&n_embd.to_le_bytes());

            write_str(&mut buf, "qwen2.attention.head_count");
            buf.extend_from_slice(&(GgufValueType::Uint32 as u32).to_le_bytes());
            buf.extend_from_slice(&4u32.to_le_bytes());

            write_str(&mut buf, "qwen2.attention.key_length");
            buf.extend_from_slice(&(GgufValueType::Uint32 as u32).to_le_bytes());
            buf.extend_from_slice(&16u32.to_le_bytes());

            if let Some((k, vt, raw)) = extra_kv {
                write_str(&mut buf, k);
                buf.extend_from_slice(&(vt as u32).to_le_bytes());
                buf.extend_from_slice(&raw);
            }

            if with_padded_embd {
                write_str(&mut buf, "token_embd.weight");
                buf.extend_from_slice(&2u32.to_le_bytes());
                buf.extend_from_slice(&64u64.to_le_bytes());
                buf.extend_from_slice(&32u64.to_le_bytes());
                buf.extend_from_slice(&(GgmlType::F32 as u32).to_le_bytes());
                buf.extend_from_slice(&0u64.to_le_bytes());
                let start = align_up(buf.len(), 32).unwrap();
                buf.resize(start + 64 * 32 * 4, 0);
            }
            GgufFile::from_bytes(buf).unwrap()
        };

        // Zero block_count rejected
        let zero_layers = make_gguf(0, 64, None, false);
        assert!(matches!(
            extract_model_memory_stats(&zero_layers),
            Err(GgufError::InvalidArgument(ref msg)) if msg.contains("block_count")
        ));

        // Zero embedding_length rejected even when key_length is explicitly non-zero
        let zero_embd = make_gguf(2, 0, None, false);
        assert!(matches!(
            extract_model_memory_stats(&zero_embd),
            Err(GgufError::InvalidArgument(ref msg)) if msg.contains("embedding_length")
        ));

        // Negative fallback {arch}.vocab_size rejected instead of silently defaulting to 0
        let bad_vocab = make_gguf(
            2,
            64,
            Some((
                "qwen2.vocab_size",
                GgufValueType::Int32,
                (-50i32).to_le_bytes().to_vec(),
            )),
            false,
        );
        assert!(matches!(
            extract_model_memory_stats(&bad_vocab),
            Err(GgufError::InvalidMetadataType { ref key, .. }) if key == "qwen2.vocab_size"
        ));

        // Padded token_embd.weight dims[1] = 32 takes precedence over 10-item tokenizer.ggml.tokens
        let mut tok_raw = Vec::new();
        tok_raw.extend_from_slice(&(GgufValueType::String as u32).to_le_bytes());
        tok_raw.extend_from_slice(&10u64.to_le_bytes());
        for i in 0..10 {
            write_str(&mut tok_raw, &format!("t{i}"));
        }
        let padded = make_gguf(
            2,
            64,
            Some(("tokenizer.ggml.tokens", GgufValueType::Array, tok_raw)),
            true,
        );
        let stats = extract_model_memory_stats(&padded).expect("padded model stats");
        assert_eq!(stats.vocab_size, 32);
    }
}
