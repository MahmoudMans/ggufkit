//! Core vector and transformer math operations for pure-Rust CPU inference.
//!
//! All operations run with zero heap allocations in the hot loop and use `f64`
//! accumulation where numerical stability matters (`rmsnorm`, `softmax_inplace`, `rope_inplace`).

use rayon::prelude::*;

use crate::error::{GgufError, Result};
use crate::quant::QuantTensorRef;

/// Minimum output row count (`ne1`) before [`matvec`] parallelizes across rayon workers.
pub const MATVEC_PAR_THRESHOLD: usize = 64;

/// Maximum worker threads permitted when building an isolated [`rayon::ThreadPool`].
///
/// Prevents capacity-overflow panics inside Rayon's worker registry and OS thread exhaustion
/// when untrusted or hostile CLI `--threads` values are passed.
pub const MAX_THREADS: usize = 1024;

/// Builds an isolated [`rayon::ThreadPool`] with `num_threads` workers.
///
/// Using isolated pools allows CLI subcommands such as `run --threads N` and
/// `bench --threads 1,4,8` to switch thread counts freely within a single process
/// without conflicting with Rayon's one-time global pool initialization.
pub fn build_thread_pool(num_threads: usize) -> Result<rayon::ThreadPool> {
    if num_threads == 0 || num_threads > MAX_THREADS {
        return Err(GgufError::InvalidArgument(format!(
            "threads must be in 1..={MAX_THREADS}, got {num_threads}"
        )));
    }
    rayon::ThreadPoolBuilder::new()
        .num_threads(num_threads)
        .build()
        .map_err(|err| GgufError::Inference(format!("failed to create rayon thread pool: {err}")))
}

/// Runs `f` inside an isolated [`rayon::ThreadPool`] of size `threads`, or directly when `None`.
pub fn with_threads<F, R>(threads: Option<usize>, f: F) -> Result<R>
where
    F: FnOnce() -> R + Send,
    R: Send,
{
    match threads {
        Some(n) => {
            let pool = build_thread_pool(n)?;
            Ok(pool.install(f))
        }
        None => Ok(f()),
    }
}

/// Rotary Position Embedding (RoPE) channel-pairing convention.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RopeMode {
    /// Llama / GGML standard interleaved pairing: `(2*i, 2*i + 1)` for `i in 0..head_dim/2`.
    Interleaved,
    /// Qwen2 / GPT-NeoX half-split pairing: `(i, i + head_dim/2)` for `i in 0..head_dim/2`.
    HalfSplit,
}

/// Computes matrix-vector product `out = weights * x` over a quantized 2D weight tensor.
///
/// Follows GGML dimension ordering:
/// - `weights.ne0()` is the input feature dimension (`x.len()`).
/// - `weights.ne1()` is the output feature dimension (`out.len()`).
pub fn matvec(out: &mut [f32], weights: QuantTensorRef<'_>, x: &[f32]) {
    assert_eq!(
        x.len(),
        weights.ne0(),
        "matvec input length ({}) must equal weights.ne0 ({})",
        x.len(),
        weights.ne0()
    );
    assert_eq!(
        out.len(),
        weights.ne1(),
        "matvec output length ({}) must equal weights.ne1 ({})",
        out.len(),
        weights.ne1()
    );

    if out.len() >= MATVEC_PAR_THRESHOLD && rayon::current_num_threads() > 1 {
        let chunk_size = (out.len() / rayon::current_num_threads().saturating_mul(4)).clamp(1, 32);
        out.par_chunks_mut(chunk_size)
            .enumerate()
            .for_each(|(chunk_idx, chunk)| {
                let row_start = chunk_idx * chunk_size;
                for (offset, dst) in chunk.iter_mut().enumerate() {
                    *dst = weights.vec_dot_row_checked(row_start + offset, x);
                }
            });
    } else {
        for (row, dst) in out.iter_mut().enumerate() {
            *dst = weights.vec_dot_row_checked(row, x);
        }
    }
}

/// Computes RMS normalization: `out[i] = (x[i] / sqrt(mean(x^2) + eps)) * weight[i]`.
///
/// Accumulates sum-of-squares in `f64` to prevent overflow on large activations and
/// preserve accuracy on long embedding dimensions. Empty slices are handled as a no-op.
pub fn rmsnorm(out: &mut [f32], x: &[f32], weight: &[f32], eps: f32) {
    assert_eq!(
        out.len(),
        x.len(),
        "rmsnorm out length ({}) must equal x length ({})",
        out.len(),
        x.len()
    );
    assert_eq!(
        weight.len(),
        x.len(),
        "rmsnorm weight length ({}) must equal x length ({})",
        weight.len(),
        x.len()
    );
    assert!(
        eps >= 0.0 && eps.is_finite(),
        "rmsnorm requires non-negative finite eps, got {eps}"
    );

    if x.is_empty() {
        return;
    }

    let mut ss = 0.0_f64;
    for &v in x {
        let vf = f64::from(v);
        ss += vf * vf;
    }
    let mean_sq = ss / (x.len() as f64);
    let denom = (mean_sq + f64::from(eps)).sqrt();
    let inv_rms = if denom == 0.0 { 0.0 } else { 1.0_f64 / denom };

    for ((dst, &xv), &wv) in out.iter_mut().zip(x.iter()).zip(weight.iter()) {
        *dst = (f64::from(xv) * inv_rms * f64::from(wv)) as f32;
    }
}

/// Applies numerically stable in-place softmax over `x`.
///
/// Subtracts `max(x)` before exponentiation and accumulates the normalization denominator
/// in `f64`. Empty slices are a safe no-op; all-`-inf` slices resolve cleanly to `0.0`;
/// slices containing `NaN` or `+inf` resolve consistently to `NaN` across all entries.
pub fn softmax_inplace(x: &mut [f32]) {
    if x.is_empty() {
        return;
    }

    let mut max = x[0];
    for &v in &x[1..] {
        if v > max || v.is_nan() {
            max = v;
        }
    }
    if max == f32::NEG_INFINITY {
        x.fill(0.0);
        return;
    }
    if max.is_nan() || max == f32::INFINITY {
        x.fill(f32::NAN);
        return;
    }

    let max_f64 = f64::from(max);
    let mut sum = 0.0_f64;
    for v in x.iter_mut() {
        let e = (f64::from(*v) - max_f64).exp();
        *v = e as f32;
        sum += e;
    }

    let inv_sum = 1.0_f64 / sum;
    for v in x.iter_mut() {
        *v = (f64::from(*v) * inv_sum) as f32;
    }
}

#[inline]
fn silu_f64(x: f32) -> f64 {
    if x == f32::NEG_INFINITY {
        return 0.0;
    }
    let xf = f64::from(x);
    xf / (1.0_f64 + (-xf).exp())
}

/// Computes the SiLU (Swish-1) activation: `x / (1 + exp(-x))`.
#[inline]
pub fn silu(x: f32) -> f32 {
    silu_f64(x) as f32
}

/// Computes SwiGLU in-place: `gate[i] = silu(gate[i]) * up[i]`.
///
/// Performs the `silu(gate) * up` product in `f64` before casting to `f32` to avoid
/// double-rounding and premature `f32` subnormal underflow on negative gate activations.
pub fn swiglu_inplace(gate: &mut [f32], up: &[f32]) {
    assert_eq!(
        gate.len(),
        up.len(),
        "swiglu_inplace gate length ({}) must equal up length ({})",
        gate.len(),
        up.len()
    );
    for (g, &u) in gate.iter_mut().zip(up.iter()) {
        *g = (silu_f64(*g) * f64::from(u)) as f32;
    }
}

/// Applies Rotary Position Embeddings (RoPE) in-place across all contiguous heads in `vec`.
///
/// `vec.len()` must be a multiple of `head_dim`, and `head_dim` must be positive and even.
/// Angles `pos * freq_base^(-2*i / head_dim)` and 2D rotations are computed in `f64` for
/// long-context phase accuracy.
pub fn rope_inplace(vec: &mut [f32], pos: usize, head_dim: usize, freq_base: f32, mode: RopeMode) {
    assert!(
        head_dim > 0 && head_dim.is_multiple_of(2),
        "rope_inplace requires a positive even head_dim, got {head_dim}"
    );
    assert!(
        vec.len().is_multiple_of(head_dim),
        "rope_inplace vec length ({}) must be a multiple of head_dim ({head_dim})",
        vec.len()
    );
    assert!(
        freq_base > 0.0 && freq_base.is_finite(),
        "rope_inplace requires a positive finite freq_base, got {freq_base}"
    );

    if pos == 0 || vec.is_empty() {
        return;
    }

    let half_dim = head_dim / 2;
    let pos_f64 = pos as f64;
    let base_f64 = f64::from(freq_base);
    let head_dim_f64 = head_dim as f64;

    for i in 0..half_dim {
        let exponent = -2.0 * (i as f64) / head_dim_f64;
        let angle = pos_f64 * base_f64.powf(exponent);
        let (sin, cos) = angle.sin_cos();

        match mode {
            RopeMode::Interleaved => {
                let i0 = 2 * i;
                let i1 = i0 + 1;
                for head in vec.chunks_exact_mut(head_dim) {
                    let x0 = f64::from(head[i0]);
                    let x1 = f64::from(head[i1]);
                    head[i0] = (x0 * cos - x1 * sin) as f32;
                    head[i1] = (x0 * sin + x1 * cos) as f32;
                }
            }
            RopeMode::HalfSplit => {
                let i0 = i;
                let i1 = i + half_dim;
                for head in vec.chunks_exact_mut(head_dim) {
                    let x0 = f64::from(head[i0]);
                    let x1 = f64::from(head[i1]);
                    head[i0] = (x0 * cos - x1 * sin) as f32;
                    head[i1] = (x0 * sin + x1 * cos) as f32;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::GgmlType;
    use crate::quant::quantize_row_f32;

    #[test]
    fn matvec_computes_exact_f32_matrix_vector_product() {
        // 3 rows (ne1=3), 4 cols (ne0=4)
        let w = [
            1.0_f32, 2.0, 3.0, 4.0, // row 0
            -1.0, 0.5, 2.0, -0.5, // row 1
            0.0, 0.0, 1.0, 1.0, // row 2
        ];
        let raw = quantize_row_f32(&w);
        let tensor = QuantTensorRef::new(&raw, GgmlType::F32, 4, 3).unwrap();
        let x = [2.0_f32, -1.0, 0.5, 3.0];
        let mut out = [0.0_f32; 3];
        matvec(&mut out, tensor, &x);
        assert_eq!(out, [13.5, -3.0, 3.5]);
    }

    #[test]
    fn rmsnorm_handles_normal_empty_zero_and_large_magnitude_inputs() {
        let mut empty_out: [f32; 0] = [];
        rmsnorm(&mut empty_out, &[], &[], 1e-5);

        let x = [3.0_f32, 4.0];
        let w = [2.0_f32, 0.5];
        let mut out = [0.0_f32; 2];
        rmsnorm(&mut out, &x, &w, 0.0);
        // rms = sqrt((9 + 16)/2) = sqrt(12.5)
        let rms = 12.5_f64.sqrt();
        assert!((f64::from(out[0]) - (3.0 / rms) * 2.0).abs() < 1e-6);
        assert!((f64::from(out[1]) - (4.0 / rms) * 0.5).abs() < 1e-6);

        // Large magnitude where f32 x^2 would overflow to infinity.
        let huge = [1e20_f32; 8];
        let ones = [1.0_f32; 8];
        let mut huge_out = [0.0_f32; 8];
        rmsnorm(&mut huge_out, &huge, &ones, 1e-5);
        for &v in &huge_out {
            assert!((v - 1.0).abs() < 1e-6, "got {v}");
        }

        // Zero vector with zero eps stays finite 0.0.
        let zeros = [0.0_f32; 4];
        let mut zero_out = [1.0_f32; 4];
        rmsnorm(&mut zero_out, &zeros, &[1.0; 4], 0.0);
        assert_eq!(zero_out, [0.0; 4]);
    }

    #[test]
    fn softmax_inplace_handles_empty_single_extreme_and_neg_inf() {
        let mut empty: [f32; 0] = [];
        softmax_inplace(&mut empty);

        let mut single = [42.0_f32];
        softmax_inplace(&mut single);
        assert_eq!(single, [1.0]);

        let mut extreme = [1000.0_f32, 1000.0, -1000.0];
        softmax_inplace(&mut extreme);
        assert!((extreme[0] - 0.5).abs() < 1e-6);
        assert!((extreme[1] - 0.5).abs() < 1e-6);
        assert_eq!(extreme[2], 0.0);

        let mut masked = [f32::NEG_INFINITY, 0.0, f32::NEG_INFINITY];
        softmax_inplace(&mut masked);
        assert_eq!(masked, [0.0, 1.0, 0.0]);

        let mut all_neg_inf = [f32::NEG_INFINITY; 3];
        softmax_inplace(&mut all_neg_inf);
        assert_eq!(all_neg_inf, [0.0; 3]);
    }

    #[test]
    fn silu_and_swiglu_match_exact_formulas() {
        assert_eq!(silu(0.0), 0.0);
        assert!((silu(1.0) - (1.0 / (1.0 + (-1.0_f32).exp()))).abs() < 1e-6);
        assert_eq!(silu(f32::NEG_INFINITY), 0.0);
        assert!(silu(-1000.0).abs() < 1e-30);
        assert_eq!(silu(1000.0), 1000.0);

        let mut gate = [0.0_f32, 1.0, -2.0];
        let up = [5.0_f32, 2.0, -3.0];
        swiglu_inplace(&mut gate, &up);
        assert_eq!(gate[0], 0.0);
        assert!((gate[1] - silu(1.0) * 2.0).abs() < 1e-6);
        assert!((gate[2] - silu(-2.0) * -3.0).abs() < 1e-6);

        // Negative gates whose silu(g) is subnormal/underflows in f32 preserve precision when multiplied by large `up`.
        let mut extreme_gate = [-105.0_f32, -110.0_f32];
        let extreme_up = [1e38_f32, 1e38_f32];
        let want0 = (silu_f64(-105.0) * f64::from(1e38_f32)) as f32;
        let want1 = (silu_f64(-110.0) * f64::from(1e38_f32)) as f32;
        swiglu_inplace(&mut extreme_gate, &extreme_up);
        assert_eq!(extreme_gate[0], want0);
        assert_eq!(extreme_gate[1], want1);
        assert!(extreme_gate[1] != 0.0);
    }

    #[test]
    fn rope_inplace_supports_both_interleaved_and_half_split_modes() {
        // pos == 0 is identity
        let orig = [1.0_f32, 2.0, 3.0, 4.0, -1.0, 0.5, 2.5, -3.5];
        let mut v0 = orig;
        rope_inplace(&mut v0, 0, 4, 10000.0, RopeMode::Interleaved);
        assert_eq!(v0, orig);
        rope_inplace(&mut v0, 0, 4, 10000.0, RopeMode::HalfSplit);
        assert_eq!(v0, orig);

        // Single head of dim 4 at pos = 1 with base = 10000.0:
        // pair i=0: angle0 = 1.0 * 10000^0 = 1.0 rad
        // pair i=1: angle1 = 1.0 * 10000^(-0.5) = 0.01 rad
        let (s0, c0) = 1.0_f64.sin_cos();
        let (s1, c1) = 0.01_f64.sin_cos();

        let mut inter = [1.0_f32, 2.0, 3.0, 4.0];
        rope_inplace(&mut inter, 1, 4, 10000.0, RopeMode::Interleaved);
        assert!((f64::from(inter[0]) - (1.0 * c0 - 2.0 * s0)).abs() < 1e-6);
        assert!((f64::from(inter[1]) - (1.0 * s0 + 2.0 * c0)).abs() < 1e-6);
        assert!((f64::from(inter[2]) - (3.0 * c1 - 4.0 * s1)).abs() < 1e-6);
        assert!((f64::from(inter[3]) - (3.0 * s1 + 4.0 * c1)).abs() < 1e-6);

        let mut split = [1.0_f32, 2.0, 3.0, 4.0];
        rope_inplace(&mut split, 1, 4, 10000.0, RopeMode::HalfSplit);
        assert!((f64::from(split[0]) - (1.0 * c0 - 3.0 * s0)).abs() < 1e-6);
        assert!((f64::from(split[2]) - (1.0 * s0 + 3.0 * c0)).abs() < 1e-6);
        assert!((f64::from(split[1]) - (2.0 * c1 - 4.0 * s1)).abs() < 1e-6);
        assert!((f64::from(split[3]) - (2.0 * s1 + 4.0 * c1)).abs() < 1e-6);
    }

    #[test]
    fn build_thread_pool_rejects_zero_threads() {
        assert!(matches!(
            build_thread_pool(0),
            Err(GgufError::InvalidArgument(_))
        ));
    }

    #[test]
    fn matvec_parallel_and_serial_agree_bit_identically_across_threads_and_quants() {
        use crate::quant::{
            quantize_row_f16, quantize_row_q4_0, quantize_row_q4_k, quantize_row_q8_0,
        };

        let make_vals = |len: usize, seed: usize| -> Vec<f32> {
            (0..len)
                .map(|i| (((i.wrapping_mul(37).wrapping_add(seed)) % 101) as f32 - 50.0) * 0.03)
                .collect()
        };

        let cases = [
            (GgmlType::F32, 32usize, 16usize),
            (GgmlType::F32, 32, 128),
            (GgmlType::F16, 64, 128),
            (GgmlType::Q8_0, 64, 96),
            (GgmlType::Q4_0, 64, 96),
            (GgmlType::Q4_K, 256, 80),
        ];

        for (ty, ne0, ne1) in cases {
            let weights_f32 = make_vals(ne0 * ne1, ne1 + ty as usize);
            let x = make_vals(ne0, 999);
            let mut raw = Vec::new();
            for row in weights_f32.chunks_exact(ne0) {
                match ty {
                    GgmlType::F32 => raw.extend_from_slice(&quantize_row_f32(row)),
                    GgmlType::F16 => raw.extend_from_slice(&quantize_row_f16(row)),
                    GgmlType::Q8_0 => raw.extend_from_slice(&quantize_row_q8_0(row).unwrap()),
                    GgmlType::Q4_0 => raw.extend_from_slice(&quantize_row_q4_0(row).unwrap()),
                    GgmlType::Q4_K => raw.extend_from_slice(&quantize_row_q4_k(row).unwrap()),
                    _ => unreachable!(),
                }
            }
            let tensor = QuantTensorRef::new(&raw, ty, ne0, ne1).unwrap();

            let baseline = with_threads(Some(1), || {
                let mut out = vec![0.0_f32; ne1];
                matvec(&mut out, tensor, &x);
                out
            })
            .unwrap();

            for n_threads in [2usize, 4] {
                let par = with_threads(Some(n_threads), || {
                    let mut out = vec![0.0_f32; ne1];
                    matvec(&mut out, tensor, &x);
                    out
                })
                .unwrap();
                assert_eq!(
                    par, baseline,
                    "matvec {ty} [{ne0}x{ne1}] mismatch with threads={n_threads}"
                );
            }
        }
    }
}
