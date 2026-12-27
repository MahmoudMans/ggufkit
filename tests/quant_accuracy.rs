mod common;

use common::{build_tiny_llama_gguf, deterministic_weights, SyntheticGgufBuilder};
use ggufkit::gguf::{GgmlType, GgufFile, GgufValue};
use ggufkit::ops::{
    matvec, rmsnorm, rope_inplace, silu, softmax_inplace, swiglu_inplace, RopeMode,
};
use ggufkit::quant::{
    dequantize_row, dequantize_row_q4_0, dequantize_row_q4_k, encode_q4_k_block, get_scale_min_k4,
    pack_scale_min_k4, quantize_row_f16, quantize_row_f32, quantize_row_q4_0, quantize_row_q4_k,
    quantize_row_q8_0, vec_dot, vec_dot_q4_0, vec_dot_q4_k, QuantTensorRef, Q4_0_BLOCK_BYTES,
    Q4_K_BLOCK_BYTES, Q8_0_BLOCK_BYTES, QK4_0, QK8_0, QK_K,
};
use ggufkit::GgufError;
use half::f16;
use tempfile::tempdir;

/// Independent `f64` reference dequantizer implemented directly from the GGML binary specification.
fn dequantize_to_f64(ggml_type: GgmlType, src: &[u8], n_elems: usize) -> Vec<f64> {
    match ggml_type {
        GgmlType::F32 => {
            assert_eq!(src.len(), n_elems * 4);
            src.as_chunks::<4>()
                .0
                .iter()
                .map(|b| f64::from(f32::from_le_bytes(*b)))
                .collect()
        }
        GgmlType::F16 => {
            assert_eq!(src.len(), n_elems * 2);
            src.as_chunks::<2>()
                .0
                .iter()
                .map(|b| f64::from(f16::from_le_bytes(*b).to_f32()))
                .collect()
        }
        GgmlType::Q8_0 => {
            assert!(n_elems.is_multiple_of(QK8_0));
            assert_eq!(src.len(), (n_elems / QK8_0) * Q8_0_BLOCK_BYTES);
            let mut out = Vec::with_capacity(n_elems);
            for block in src.as_chunks::<Q8_0_BLOCK_BYTES>().0 {
                let d = f64::from(f16::from_le_bytes([block[0], block[1]]).to_f32());
                for &raw_q in &block[2..34] {
                    out.push(d * f64::from(raw_q as i8));
                }
            }
            out
        }
        GgmlType::Q4_0 => {
            assert!(n_elems.is_multiple_of(QK4_0));
            assert_eq!(src.len(), (n_elems / QK4_0) * Q4_0_BLOCK_BYTES);
            let mut out = vec![0.0_f64; n_elems];
            for (b_idx, block) in src.as_chunks::<Q4_0_BLOCK_BYTES>().0.iter().enumerate() {
                let d = f64::from(f16::from_le_bytes([block[0], block[1]]).to_f32());
                let base = b_idx * QK4_0;
                for i in 0..16 {
                    let byte = block[2 + i];
                    let q_lo = i32::from(byte & 0x0F) - 8;
                    let q_hi = i32::from(byte >> 4) - 8;
                    out[base + i] = d * f64::from(q_lo);
                    out[base + i + 16] = d * f64::from(q_hi);
                }
            }
            out
        }
        GgmlType::Q4_K => {
            assert!(n_elems.is_multiple_of(QK_K));
            assert_eq!(src.len(), (n_elems / QK_K) * Q4_K_BLOCK_BYTES);
            let mut out = vec![0.0_f64; n_elems];
            for (b_idx, block) in src.as_chunks::<Q4_K_BLOCK_BYTES>().0.iter().enumerate() {
                let d = f64::from(f16::from_le_bytes([block[0], block[1]]).to_f32());
                let dmin = f64::from(f16::from_le_bytes([block[2], block[3]]).to_f32());
                let sc_bytes = &block[4..16];
                let qs = &block[16..144];
                let base = b_idx * QK_K;

                let unpack_ref = |j: usize| -> (u8, u8) {
                    if j < 4 {
                        (sc_bytes[j] & 63, sc_bytes[j + 4] & 63)
                    } else {
                        let sc = (sc_bytes[j + 4] & 0x0F) | ((sc_bytes[j - 4] >> 6) << 4);
                        let m = (sc_bytes[j + 4] >> 4) | ((sc_bytes[j] >> 6) << 4);
                        (sc, m)
                    }
                };

                for chunk in 0..4 {
                    let (sc1, m1) = unpack_ref(2 * chunk);
                    let (sc2, m2) = unpack_ref(2 * chunk + 1);
                    let d1 = d * f64::from(sc1);
                    let min1 = dmin * f64::from(m1);
                    let d2 = d * f64::from(sc2);
                    let min2 = dmin * f64::from(m2);
                    for l in 0..32 {
                        let byte = qs[chunk * 32 + l];
                        out[base + chunk * 64 + l] = d1 * f64::from(byte & 0x0F) - min1;
                        out[base + chunk * 64 + 32 + l] = d2 * f64::from(byte >> 4) - min2;
                    }
                }
            }
            out
        }
        other => panic!("unsupported test reference format {other}"),
    }
}

fn matvec_f64_ref(weights: QuantTensorRef<'_>, x: &[f32]) -> Vec<f64> {
    let mut out = Vec::with_capacity(weights.ne1());
    for row in 0..weights.ne1() {
        let raw_row = weights.row_data(row).unwrap();
        let w_f64 = dequantize_to_f64(weights.ggml_type(), raw_row, weights.ne0());
        let dot: f64 = w_f64
            .iter()
            .zip(x.iter())
            .map(|(&w, &xv)| w * f64::from(xv))
            .sum();
        out.push(dot);
    }
    out
}

fn quantize_matrix(ggml_type: GgmlType, values: &[f32], ne0: usize, ne1: usize) -> Vec<u8> {
    assert_eq!(values.len(), ne0 * ne1);
    let mut bytes = Vec::new();
    for row in values.chunks_exact(ne0) {
        let row_bytes = match ggml_type {
            GgmlType::F32 => quantize_row_f32(row),
            GgmlType::F16 => quantize_row_f16(row),
            GgmlType::Q8_0 => quantize_row_q8_0(row).unwrap(),
            GgmlType::Q4_0 => quantize_row_q4_0(row).unwrap(),
            GgmlType::Q4_K => quantize_row_q4_k(row).unwrap(),
            other => panic!("unsupported quantize_matrix type {other}"),
        };
        bytes.extend_from_slice(&row_bytes);
    }
    bytes
}

#[test]
fn q4_0_split_nibble_layout_reads_low_nibbles_for_0_16_and_high_for_16_32() {
    for scale in [0.25_f32, -0.5_f32] {
        let mut raw_block = [0u8; Q4_0_BLOCK_BYTES];
        raw_block[0..2].copy_from_slice(&f16::from_f32(scale).to_le_bytes());

        // Pack distinct low nibbles (0..15) and high nibbles (15..0) into qs[0..16].
        for i in 0..16 {
            let lo = i as u8; // -> signed (i - 8): -8..+7
            let hi = (15 - i) as u8; // -> signed (7 - i): +7..-8
            raw_block[2 + i] = lo | (hi << 4);
        }

        let mut deq = [0.0_f32; QK4_0];
        dequantize_row_q4_0(&raw_block, &mut deq);

        // Verify exact split-nibble positions: 0..16 from low nibbles, 16..32 from high nibbles.
        let mut wrong_interleaved = [0.0_f32; QK4_0];
        for i in 0..16 {
            let expected_lo = scale * (i as i32 - 8) as f32;
            let expected_hi = scale * ((15 - i as i32) - 8) as f32;
            assert_eq!(deq[i], expected_lo, "low nibble mismatch at idx {i}");
            assert_eq!(
                deq[i + 16],
                expected_hi,
                "high nibble mismatch at idx {}",
                i + 16
            );

            wrong_interleaved[2 * i] = expected_lo;
            wrong_interleaved[2 * i + 1] = expected_hi;
        }
        assert_ne!(
            deq, wrong_interleaved,
            "Q4_0 output must use split-nibble ordering, NOT adjacent-pair interleaving"
        );

        // Probe every single position 0..32 with one-hot basis vectors via fused vec_dot_q4_0.
        for idx in 0..QK4_0 {
            let mut basis = [0.0_f32; QK4_0];
            basis[idx] = 1.0;
            let got = vec_dot_q4_0(&raw_block, &basis);
            assert_eq!(
                got, deq[idx],
                "fused vec_dot_q4_0 basis probe mismatch at index {idx} (scale={scale})"
            );
        }
    }

    // Also verify quantize_row_q4_0 packs indices 0..16 in low nibbles and 16..32 in high nibbles.
    let mut src = [0.0_f32; QK4_0];
    for (i, v) in src.iter_mut().enumerate() {
        *v = if i < 16 { -4.0 } else { 3.5 };
    }
    let encoded = quantize_row_q4_0(&src).unwrap();
    let d = f16::from_le_bytes([encoded[0], encoded[1]]).to_f32();
    assert!(d > 0.0, "max_signed=-4.0 should produce positive d=0.5");
    for i in 0..16 {
        let byte = encoded[2 + i];
        let q_lo = (byte & 0x0F) as i32 - 8;
        let q_hi = (byte >> 4) as i32 - 8;
        assert_eq!(q_lo, -8, "low nibble must represent src[{i}] = -4.0");
        assert_eq!(q_hi, 7, "high nibble must represent src[{}] = +3.5", i + 16);
    }
}

#[test]
fn q4_k_bit_unpacking_verifies_all_8_sub_blocks_against_hand_computed_reference() {
    // Distinct 6-bit scales & mins across all 8 sub-blocks exercising every bit position,
    // including high 2 bits of j=4..8 stored in upper bits of scales[0..8].
    let expected_sc: [u8; 8] = [13, 27, 45, 58, 19, 37, 50, 63];
    let expected_m: [u8; 8] = [6, 21, 39, 53, 28, 42, 55, 61];

    // Independently hand-computed 12 packed scale/min bytes:
    // sc[4..8] = [0b01_0011, 0b10_0101, 0b11_0010, 0b11_1111] -> hi2 = [1, 2, 3, 3], lo4 = [3, 5, 2, 15]
    // m [4..8] = [0b01_1100, 0b10_1010, 0b11_0111, 0b11_1101] -> hi2 = [1, 2, 3, 3], lo4 = [12, 10, 7, 13]
    let hand_scales: [u8; 12] = [
        13 | (1 << 6),    // scales[0]  = 0x4D
        27 | (2 << 6),    // scales[1]  = 0x9B
        45 | (3 << 6),    // scales[2]  = 0xED
        58 | (3 << 6),    // scales[3]  = 0xFA
        6 | (1 << 6),     // scales[4]  = 0x46
        21 | (2 << 6),    // scales[5]  = 0x95
        39 | (3 << 6),    // scales[6]  = 0xE7
        53 | (3 << 6),    // scales[7]  = 0xF5
        0x3 | (0xC << 4), // scales[8]  = 0xC3
        0x5 | (0xA << 4), // scales[9]  = 0xA5
        0x2 | (0x7 << 4), // scales[10] = 0x72
        0xF | (0xD << 4), // scales[11] = 0xDF
    ];

    assert_eq!(pack_scale_min_k4(&expected_sc, &expected_m), hand_scales);
    for j in 0..8 {
        let (sc, m) = get_scale_min_k4(j, &hand_scales);
        assert_eq!(sc, expected_sc[j], "sub-block {j} scale unpacking mismatch");
        assert_eq!(m, expected_m[j], "sub-block {j} min unpacking mismatch");
    }

    // Build raw 144-byte Q4_K block manually with exact dyadic f16 scales (zero rounding error).
    let d_f16 = f16::from_f32(0.125);
    let dmin_f16 = f16::from_f32(0.0625);
    let mut raw_block = [0u8; Q4_K_BLOCK_BYTES];
    raw_block[0..2].copy_from_slice(&d_f16.to_le_bytes());
    raw_block[2..4].copy_from_slice(&dmin_f16.to_le_bytes());
    raw_block[4..16].copy_from_slice(&hand_scales);

    let mut quants = [0u8; QK_K];
    for chunk in 0..4 {
        for l in 0..32 {
            let q_lo = ((chunk * 7 + l * 3 + 1) % 16) as u8;
            let q_hi = ((chunk * 5 + l * 11 + 2) % 16) as u8;
            quants[chunk * 64 + l] = q_lo;
            quants[chunk * 64 + 32 + l] = q_hi;
            raw_block[16 + chunk * 32 + l] = q_lo | (q_hi << 4);
        }
    }

    assert_eq!(
        encode_q4_k_block(d_f16, dmin_f16, &expected_sc, &expected_m, &quants),
        raw_block
    );

    let mut deq = [0.0_f32; QK_K];
    dequantize_row_q4_k(&raw_block, &mut deq);

    // Verify all 256 elements against hand-computed exact formula d * sc * q - dmin * m.
    for j in 0..8 {
        let d_eff = 0.125_f64 * f64::from(expected_sc[j]);
        let m_eff = 0.0625_f64 * f64::from(expected_m[j]);
        for l in 0..32 {
            let idx = j * 32 + l;
            let expected = d_eff * f64::from(quants[idx]) - m_eff;
            assert_eq!(
                f64::from(deq[idx]),
                expected,
                "Q4_K element mismatch at sub-block {j}, lane {l} (idx {idx})"
            );
        }
    }

    // Probe boundaries of all 8 sub-blocks via one-hot vec_dot_q4_k.
    for j in 0..8 {
        for lane in [0usize, 15, 31] {
            let idx = j * 32 + lane;
            let mut basis = [0.0_f32; QK_K];
            basis[idx] = 1.0;
            let got = vec_dot_q4_k(&raw_block, &basis);
            assert_eq!(
                got, deq[idx],
                "vec_dot_q4_k basis probe mismatch at sub-block {j}, lane {lane}"
            );
        }
    }

    // Dense vector dot check against independent f64 reference.
    let x = deterministic_weights(QK_K, 4242, 1.5);
    let fused = vec_dot_q4_k(&raw_block, &x);
    let ref_f64: f64 = dequantize_to_f64(GgmlType::Q4_K, &raw_block, QK_K)
        .iter()
        .zip(x.iter())
        .map(|(&w, &xv)| w * f64::from(xv))
        .sum();
    assert!(
        (f64::from(fused) - ref_f64).abs() < 1e-4,
        "Q4_K fused={fused} ref={ref_f64}"
    );
}

#[test]
fn differential_matvec_matches_f64_reference_for_all_quant_formats() {
    let cases: &[(GgmlType, &[(usize, usize)])] = &[
        (GgmlType::F32, &[(1, 1), (37, 13), (256, 16)]),
        (GgmlType::F16, &[(1, 1), (37, 13), (256, 16)]),
        (GgmlType::Q8_0, &[(32, 1), (96, 12), (512, 24)]),
        (GgmlType::Q4_0, &[(32, 1), (96, 12), (512, 24)]),
        (GgmlType::Q4_K, &[(256, 1), (512, 16), (768, 12)]),
    ];

    let mut seed = 100u64;
    for &(ggml_type, shapes) in cases {
        for &(ne0, ne1) in shapes {
            seed += 1;
            let weights_f32 = deterministic_weights(ne0 * ne1, seed, 1.25);
            let x = deterministic_weights(ne0, seed + 10_000, 1.0);
            let raw = quantize_matrix(ggml_type, &weights_f32, ne0, ne1);
            let tensor = QuantTensorRef::new(&raw, ggml_type, ne0, ne1).unwrap();

            // Verify row-by-row dequantization against independent f64 reference.
            let mut row_buf = vec![0.0_f32; ne0];
            for row in 0..ne1 {
                tensor.dequantize_row(row, &mut row_buf).unwrap();
                let ref_row = dequantize_to_f64(ggml_type, tensor.row_data(row).unwrap(), ne0);
                for (col, (&got, &want)) in row_buf.iter().zip(ref_row.iter()).enumerate() {
                    assert!(
                        (f64::from(got) - want).abs() < 1e-6,
                        "{ggml_type} [{ne0}x{ne1}] dequant mismatch at ({row},{col}): got={got}, want={want}"
                    );
                }
            }

            // Verify fused matvec against explicit dequantize_to_f64 + f64 dot product within < 1e-4.
            let mut fused_out = vec![0.0_f32; ne1];
            matvec(&mut fused_out, tensor, &x);
            let ref_out = matvec_f64_ref(tensor, &x);

            for (row, (&got, &want)) in fused_out.iter().zip(ref_out.iter()).enumerate() {
                let err = (f64::from(got) - want).abs();
                assert!(
                    err < 1e-4,
                    "{ggml_type} [{ne0}x{ne1}] matvec row {row} error {err:.3e} >= 1e-4 (got={got}, want={want})"
                );
            }
        }
    }
}

#[test]
fn differential_matvec_over_zero_copy_mmap_synthetic_gguf_models() {
    let dir = tempdir().unwrap();
    for quant in [
        GgmlType::F32,
        GgmlType::F16,
        GgmlType::Q8_0,
        GgmlType::Q4_0,
        GgmlType::Q4_K,
    ] {
        let bytes = build_tiny_llama_gguf(quant, false);
        let path = dir.path().join(format!("matvec_{quant}.gguf"));
        std::fs::write(&path, bytes).unwrap();
        let file = GgufFile::open(&path).unwrap();

        for tensor_name in [
            "token_embd.weight",
            "blk.0.attn_q.weight",
            "blk.0.attn_k.weight",
            "blk.0.ffn_gate.weight",
            "blk.1.ffn_down.weight",
            "output.weight",
        ] {
            let weights = QuantTensorRef::from_gguf(&file, tensor_name).unwrap();
            let x = deterministic_weights(weights.ne0(), 777, 0.75);
            let mut out = vec![0.0_f32; weights.ne1()];
            matvec(&mut out, weights, &x);
            let ref_out = matvec_f64_ref(weights, &x);

            for (row, (&got, &want)) in out.iter().zip(ref_out.iter()).enumerate() {
                let err = (f64::from(got) - want).abs();
                assert!(
                    err < 1e-4,
                    "mmap {quant} {tensor_name} row {row} error {err:.3e} >= 1e-4"
                );
            }
        }
    }
}

#[test]
fn rmsnorm_numerical_stability_scale_invariance_and_f64_accuracy() {
    // Compare against explicit f64 reference across varied lengths.
    for (idx, len) in [1usize, 7, 64, 512, 4096].into_iter().enumerate() {
        let x = deterministic_weights(len, 2000 + idx as u64, 3.0);
        let w = deterministic_weights(len, 3000 + idx as u64, 1.5);
        let eps = 1e-5_f32;
        let mut out = vec![0.0_f32; len];
        rmsnorm(&mut out, &x, &w, eps);

        let ss: f64 = x.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
        let inv_rms = 1.0_f64 / (ss / (len as f64) + f64::from(eps)).sqrt();
        for i in 0..len {
            let expected = f64::from(x[i]) * inv_rms * f64::from(w[i]);
            let err = (f64::from(out[i]) - expected).abs();
            assert!(
                err < 1e-5,
                "rmsnorm len={len} idx={i} err={err:.3e} (got={}, want={expected})",
                out[i]
            );
        }
    }

    // Extreme magnitudes that would overflow/underflow f32 sum-of-squares (1e20^2 = 1e40 > f32::MAX).
    let base = deterministic_weights(128, 999, 1.0);
    let weights = vec![1.0_f32; 128];
    let mut ref_unit = vec![0.0_f32; 128];
    rmsnorm(&mut ref_unit, &base, &weights, 0.0);

    for scale in [1e20_f32, 1e-20_f32, -1e18_f32] {
        let scaled: Vec<f32> = base.iter().map(|&v| v * scale).collect();
        let mut out = vec![0.0_f32; 128];
        rmsnorm(&mut out, &scaled, &weights, 0.0);
        let sign = scale.signum();
        for i in 0..128 {
            assert!(
                out[i].is_finite(),
                "non-finite rmsnorm output at scale={scale}"
            );
            let expected = sign * ref_unit[i];
            assert!(
                (out[i] - expected).abs() < 1e-5,
                "scale invariance failed at scale={scale}, idx={i}: got={}, want={expected}",
                out[i]
            );
        }
    }

    // Zero vector with eps > 0 and eps == 0, plus empty slice.
    let zeros = [0.0_f32; 16];
    let mut out = [99.0_f32; 16];
    rmsnorm(&mut out, &zeros, &[2.0; 16], 1e-5);
    assert_eq!(out, [0.0; 16]);
    rmsnorm(&mut out, &zeros, &[2.0; 16], 0.0);
    assert_eq!(out, [0.0; 16]);

    let mut empty: [f32; 0] = [];
    rmsnorm(&mut empty, &[], &[], 1e-5);
}

#[test]
fn softmax_inplace_numerical_stability_extreme_logits_and_f64_reference() {
    // Empty and single element edge cases.
    let mut empty: [f32; 0] = [];
    softmax_inplace(&mut empty);

    let mut single = [-999.0_f32];
    softmax_inplace(&mut single);
    assert_eq!(single, [1.0]);

    // Extreme logits (+1000 / -1000) where naive exp(x) overflows to Inf or underflows to 0/0 NaN.
    let mut spread = [1000.0_f32, 0.0, -1000.0];
    softmax_inplace(&mut spread);
    assert!(spread.iter().all(|v| v.is_finite()));
    assert!((spread[0] - 1.0).abs() < 1e-6);
    assert_eq!(spread[1], 0.0);
    assert_eq!(spread[2], 0.0);

    let mut all_neg = [-1000.0_f32, -1001.0, -1002.0];
    softmax_inplace(&mut all_neg);
    assert!(all_neg.iter().all(|v| v.is_finite() && *v > 0.0));
    let sum_neg: f64 = all_neg.iter().map(|&v| f64::from(v)).sum();
    assert!((sum_neg - 1.0).abs() < 1e-6);

    // Shift invariance: softmax(x + 1000) == softmax(x) == softmax(x - 1000).
    let logits = deterministic_weights(256, 5555, 5.0);
    let mut s_base = logits.clone();
    let mut s_plus: Vec<f32> = logits.iter().map(|&v| v + 1000.0).collect();
    let mut s_minus: Vec<f32> = logits.iter().map(|&v| v - 1000.0).collect();
    softmax_inplace(&mut s_base);
    softmax_inplace(&mut s_plus);
    softmax_inplace(&mut s_minus);

    // Independent f64 reference.
    let max_f64 = logits
        .iter()
        .copied()
        .map(f64::from)
        .fold(f64::NEG_INFINITY, f64::max);
    let exps: Vec<f64> = logits
        .iter()
        .map(|&v| (f64::from(v) - max_f64).exp())
        .collect();
    let denom: f64 = exps.iter().sum();

    for i in 0..logits.len() {
        let want = exps[i] / denom;
        assert!((f64::from(s_base[i]) - want).abs() < 1e-6);
        assert!((s_plus[i] - s_base[i]).abs() < 1e-5);
        assert!((s_minus[i] - s_base[i]).abs() < 1e-5);
    }
    let total: f64 = s_base.iter().map(|&v| f64::from(v)).sum();
    assert!((total - 1.0).abs() < 1e-6);

    // Causal attention mask (-inf entries must become exact 0.0).
    let mut causal = [1.25_f32, -0.5, 2.0, f32::NEG_INFINITY, f32::NEG_INFINITY];
    softmax_inplace(&mut causal);
    assert_eq!(causal[3], 0.0);
    assert_eq!(causal[4], 0.0);
    let unmasked_sum: f64 = causal[..3].iter().map(|&v| f64::from(v)).sum();
    assert!((unmasked_sum - 1.0).abs() < 1e-6);

    // Large vocab vector sums accurately to 1.0.
    let mut vocab_logits = deterministic_weights(32_000, 8888, 2.0);
    softmax_inplace(&mut vocab_logits);
    assert!(vocab_logits.iter().all(|v| v.is_finite() && *v >= 0.0));
    let vocab_sum: f64 = vocab_logits.iter().map(|&v| f64::from(v)).sum();
    assert!((vocab_sum - 1.0).abs() < 1e-5, "vocab_sum={vocab_sum}");
}

#[test]
fn silu_and_swiglu_match_f64_reference_and_handle_extremes() {
    let samples = [
        -1000.0_f32,
        -89.0,
        -20.0,
        -5.0,
        -1.0,
        -0.25,
        0.0,
        0.25,
        1.0,
        5.0,
        20.0,
        1000.0,
    ];
    for &x in &samples {
        let got = silu(x);
        assert!(got.is_finite(), "silu({x}) returned non-finite {got}");
        let xf = f64::from(x);
        let want = xf / (1.0 + (-xf).exp());
        assert!(
            (f64::from(got) - want).abs() <= 1e-6 * want.abs().max(1.0),
            "silu({x}): got={got}, want={want}"
        );
    }
    assert_eq!(silu(f32::NEG_INFINITY), 0.0);

    let gate_orig = deterministic_weights(128, 31415, 4.0);
    let up = deterministic_weights(128, 27182, 2.0);
    let mut gate = gate_orig.clone();
    swiglu_inplace(&mut gate, &up);
    for i in 0..128 {
        let g = f64::from(gate_orig[i]);
        let want = (g / (1.0 + (-g).exp())) * f64::from(up[i]);
        assert!(
            (f64::from(gate[i]) - want).abs() < 1e-5,
            "swiglu idx {i}: got={}, want={want}",
            gate[i]
        );
    }

    let mut empty_gate: [f32; 0] = [];
    swiglu_inplace(&mut empty_gate, &[]);
}

#[test]
fn rope_both_modes_verify_f64_reference_norm_preservation_and_relative_dot_invariance() {
    for mode in [RopeMode::Interleaved, RopeMode::HalfSplit] {
        for &(head_dim, freq_base) in &[(4usize, 10_000.0_f32), (16, 10_000.0), (64, 1_000_000.0)] {
            let n_heads = 4usize;
            let orig = deterministic_weights(n_heads * head_dim, 6000 + head_dim as u64, 2.0);

            for &pos in &[0usize, 1, 7, 128, 4096, 32768] {
                let mut rotated = orig.clone();
                rope_inplace(&mut rotated, pos, head_dim, freq_base, mode);

                // 1. Check per-head norm preservation: ||RoPE(v)||_2 == ||v||_2.
                for h in 0..n_heads {
                    let s = h * head_dim;
                    let orig_norm: f64 = orig[s..s + head_dim]
                        .iter()
                        .map(|&v| f64::from(v).powi(2))
                        .sum::<f64>()
                        .sqrt();
                    let rot_norm: f64 = rotated[s..s + head_dim]
                        .iter()
                        .map(|&v| f64::from(v).powi(2))
                        .sum::<f64>()
                        .sqrt();
                    assert!(
                        (rot_norm - orig_norm).abs() < 1e-5,
                        "{mode:?} head_dim={head_dim} pos={pos} head={h}: norm drift {} vs {}",
                        rot_norm,
                        orig_norm
                    );
                }

                // 2. Check exact match against independent f64 reference rotation.
                let half = head_dim / 2;
                for h in 0..n_heads {
                    let base_idx = h * head_dim;
                    for i in 0..half {
                        let angle = (pos as f64)
                            * f64::from(freq_base).powf(-2.0 * (i as f64) / (head_dim as f64));
                        let (sin, cos) = angle.sin_cos();
                        let (i0, i1) = match mode {
                            RopeMode::Interleaved => (base_idx + 2 * i, base_idx + 2 * i + 1),
                            RopeMode::HalfSplit => (base_idx + i, base_idx + i + half),
                        };
                        let x0 = f64::from(orig[i0]);
                        let x1 = f64::from(orig[i1]);
                        let want0 = x0 * cos - x1 * sin;
                        let want1 = x0 * sin + x1 * cos;
                        assert!(
                            (f64::from(rotated[i0]) - want0).abs() < 1e-5,
                            "{mode:?} pos={pos} i0={i0} mismatch"
                        );
                        assert!(
                            (f64::from(rotated[i1]) - want1).abs() < 1e-5,
                            "{mode:?} pos={pos} i1={i1} mismatch"
                        );
                    }
                }
            }

            // 3. Relative-position invariance: dot(RoPE(q, m), RoPE(k, n)) == dot(RoPE(q, m - n), RoPE(k, 0)).
            let q = deterministic_weights(head_dim, 9001, 1.0);
            let k = deterministic_weights(head_dim, 9002, 1.0);
            let m = 517usize;
            let n = 143usize;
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
                "{mode:?} head_dim={head_dim} relative invariance failed: dot_abs={dot_abs}, dot_rel={dot_rel}"
            );
        }
    }

    // 4. Verify Interleaved and HalfSplit are exact conjugates under the Llama<->NeoX permutation
    //    and produce distinct outputs on non-symmetric vectors.
    let head_dim = 16usize;
    let half = head_dim / 2;
    let v_inter = deterministic_weights(head_dim, 12345, 1.5);
    let mut v_split = vec![0.0_f32; head_dim];
    for i in 0..half {
        v_split[i] = v_inter[2 * i];
        v_split[i + half] = v_inter[2 * i + 1];
    }

    let mut r_inter = v_inter.clone();
    let mut r_split = v_split.clone();
    rope_inplace(&mut r_inter, 37, head_dim, 10_000.0, RopeMode::Interleaved);
    rope_inplace(&mut r_split, 37, head_dim, 10_000.0, RopeMode::HalfSplit);

    let mut r_inter_as_split = vec![0.0_f32; head_dim];
    for i in 0..half {
        r_inter_as_split[i] = r_inter[2 * i];
        r_inter_as_split[i + half] = r_inter[2 * i + 1];
    }
    assert_eq!(r_inter_as_split, r_split);

    // Same raw input produces different results under the two modes.
    let mut same_as_split = v_inter.clone();
    rope_inplace(
        &mut same_as_split,
        37,
        head_dim,
        10_000.0,
        RopeMode::HalfSplit,
    );
    assert_ne!(r_inter, same_as_split);
}

#[test]
fn malformed_quant_tensors_and_dispatch_errors_fail_cleanly_without_panic() {
    // 1. Row-misaligned 2D Q4_0 tensor ([16, 2] = 32 elems total, but ne0=16 is not a multiple of 32).
    let gguf_bytes = SyntheticGgufBuilder::new()
        .add_kv("general.name", GgufValue::String("bad-quant".into()))
        .add_tensor_raw("row_misaligned", vec![16, 2], GgmlType::Q4_0, vec![0u8; 18])
        .add_tensor_raw("rank3", vec![4, 2, 2], GgmlType::F32, vec![0u8; 64])
        .add_tensor_raw("unsupported_q6k", vec![256], GgmlType::Q6_K, vec![0u8; 210])
        .build_bytes();

    let file = GgufFile::from_bytes(gguf_bytes).unwrap();
    assert!(matches!(
        QuantTensorRef::from_gguf(&file, "missing"),
        Err(GgufError::MissingTensor(_))
    ));
    assert!(matches!(
        QuantTensorRef::from_gguf(&file, "row_misaligned"),
        Err(GgufError::TensorBlockAlignment {
            elements: 16,
            block_elems: 32,
            ..
        })
    ));
    assert!(matches!(
        QuantTensorRef::from_gguf(&file, "rank3"),
        Err(GgufError::InvalidTensorDimensions { .. })
    ));
    assert!(matches!(
        QuantTensorRef::from_gguf(&file, "unsupported_q6k"),
        Err(GgufError::UnsupportedQuantType(_))
    ));

    // 2. Dispatch helpers reject unsupported quant types, wrong block alignment, and wrong byte sizes.
    let mut dst = [0.0_f32; 32];
    assert!(matches!(
        dequantize_row(GgmlType::Q6_K, &[0u8; 210], &mut dst),
        Err(GgufError::UnsupportedQuantType(_))
    ));
    assert!(matches!(
        vec_dot(GgmlType::BF16, &[0u8; 64], &dst),
        Err(GgufError::UnsupportedQuantType(_))
    ));
    assert!(matches!(
        dequantize_row(GgmlType::Q4_0, &[0u8; 18], &mut [0.0_f32; 30]),
        Err(GgufError::TensorBlockAlignment { .. })
    ));
    assert!(matches!(
        vec_dot(GgmlType::Q4_K, &[0u8; 140], &[0.0_f32; 256]),
        Err(GgufError::InvalidArgument(_))
    ));
}

#[test]
fn edge_case_constant_and_zero_blocks_quantize_and_dot_accurately() {
    let x256 = deterministic_weights(QK_K, 40404, 1.0);
    for (label, vals) in [
        ("all_zero", vec![0.0_f32; QK_K]),
        ("const_positive", vec![2.5_f32; QK_K]),
        ("const_negative", vec![-2.5_f32; QK_K]),
    ] {
        for ggml_type in [
            GgmlType::F32,
            GgmlType::F16,
            GgmlType::Q8_0,
            GgmlType::Q4_0,
            GgmlType::Q4_K,
        ] {
            let encoded = quantize_matrix(ggml_type, &vals, QK_K, 1);
            let mut deq = vec![0.0_f32; QK_K];
            dequantize_row(ggml_type, &encoded, &mut deq).unwrap();
            assert!(
                deq.iter().all(|v| v.is_finite()),
                "{label} {ggml_type} produced non-finite dequant"
            );
            let fused = vec_dot(ggml_type, &encoded, &x256).unwrap();
            let ref_f64: f64 = dequantize_to_f64(ggml_type, &encoded, QK_K)
                .iter()
                .zip(x256.iter())
                .map(|(&w, &xv)| w * f64::from(xv))
                .sum();
            assert!(
                (f64::from(fused) - ref_f64).abs() < 1e-4,
                "{label} {ggml_type} fused={fused} ref={ref_f64}"
            );
        }
    }
}
