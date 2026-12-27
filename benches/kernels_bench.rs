use criterion::{black_box, criterion_group, criterion_main, Criterion};

fn dot_f32_placeholder(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

fn bench_placeholder(c: &mut Criterion) {
    let a = vec![1.0_f32; 256];
    let b = vec![0.5_f32; 256];
    c.bench_function("f32_dot_placeholder_256", |bencher| {
        bencher.iter(|| dot_f32_placeholder(black_box(&a), black_box(&b)));
    });
}

criterion_group!(benches, bench_placeholder);
criterion_main!(benches);
