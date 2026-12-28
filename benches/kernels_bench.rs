use criterion::{
    black_box, criterion_group, criterion_main, BatchSize, BenchmarkId, Criterion, Throughput,
};
use ggufkit::gguf::GgmlType;
use ggufkit::ops::{self, RopeMode};
use ggufkit::quant::{
    quantize_row_f16, quantize_row_f32, quantize_row_q4_0, quantize_row_q4_k, quantize_row_q8_0,
    QuantTensorRef,
};

const NE0: usize = 1024;
const NE1: usize = 256;

fn make_data(len: usize, seed: usize) -> Vec<f32> {
    (0..len)
        .map(|i| (((i.wrapping_mul(37).wrapping_add(seed)) % 197) as f32 - 98.0) * 0.02)
        .collect()
}

fn encode_matrix(ggml_type: GgmlType, values: &[f32], ne0: usize) -> Vec<u8> {
    let mut out = Vec::new();
    for row in values.chunks_exact(ne0) {
        let encoded = match ggml_type {
            GgmlType::F32 => quantize_row_f32(row),
            GgmlType::F16 => quantize_row_f16(row),
            GgmlType::Q8_0 => quantize_row_q8_0(row).expect("valid Q8_0 row"),
            GgmlType::Q4_0 => quantize_row_q4_0(row).expect("valid Q4_0 row"),
            GgmlType::Q4_K => quantize_row_q4_k(row).expect("valid Q4_K row"),
            other => panic!("unsupported benchmark format {other}"),
        };
        out.extend_from_slice(&encoded);
    }
    out
}

fn bench_matvec_kernels(c: &mut Criterion) {
    let weights_f32 = make_data(NE0 * NE1, 13);
    let x = make_data(NE0, 99);
    let mut out = vec![0.0_f32; NE1];

    let mut group = c.benchmark_group("matvec_1024x256");
    for ggml_type in [
        GgmlType::F32,
        GgmlType::F16,
        GgmlType::Q8_0,
        GgmlType::Q4_0,
        GgmlType::Q4_K,
    ] {
        let raw = encode_matrix(ggml_type, &weights_f32, NE0);
        let tensor = QuantTensorRef::new(&raw, ggml_type, NE0, NE1).expect("valid tensor");
        group.throughput(Throughput::Bytes(tensor.data().len() as u64));
        group.bench_with_input(
            BenchmarkId::from_parameter(ggml_type.name()),
            &tensor,
            |bencher, &w| {
                bencher.iter(|| {
                    ops::matvec(black_box(&mut out), black_box(w), black_box(&x));
                });
            },
        );
    }
    group.finish();
}

fn bench_core_ops(c: &mut Criterion) {
    let x = make_data(2048, 7);
    let w = make_data(2048, 19);
    let mut out = vec![0.0_f32; 2048];
    let logits_init = make_data(4096, 41);
    let rope_init = make_data(1024, 53);
    let gate_init = make_data(4096, 61);
    let up = make_data(4096, 67);

    let mut group = c.benchmark_group("core_ops");
    group.bench_function("rmsnorm_2048", |b| {
        b.iter(|| ops::rmsnorm(black_box(&mut out), black_box(&x), black_box(&w), 1e-5));
    });
    group.bench_function("softmax_4096", |b| {
        b.iter_batched_ref(
            || logits_init.clone(),
            |logits| ops::softmax_inplace(black_box(logits.as_mut_slice())),
            BatchSize::SmallInput,
        );
    });
    group.bench_function("rope_interleaved_1024_hd64", |b| {
        b.iter_batched_ref(
            || rope_init.clone(),
            |rope_inter| {
                ops::rope_inplace(
                    black_box(rope_inter.as_mut_slice()),
                    128,
                    64,
                    10_000.0,
                    RopeMode::Interleaved,
                );
            },
            BatchSize::SmallInput,
        );
    });
    group.bench_function("rope_halfsplit_1024_hd64", |b| {
        b.iter_batched_ref(
            || rope_init.clone(),
            |rope_split| {
                ops::rope_inplace(
                    black_box(rope_split.as_mut_slice()),
                    128,
                    64,
                    1_000_000.0,
                    RopeMode::HalfSplit,
                );
            },
            BatchSize::SmallInput,
        );
    });
    group.bench_function("swiglu_4096", |b| {
        b.iter_batched_ref(
            || gate_init.clone(),
            |gate| ops::swiglu_inplace(black_box(gate.as_mut_slice()), black_box(&up)),
            BatchSize::SmallInput,
        );
    });
    group.finish();
}

criterion_group!(benches, bench_matvec_kernels, bench_core_ops);
criterion_main!(benches);
