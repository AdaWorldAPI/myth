//! v7-002 physical throughput probe: batched GEMM, quat_mul_x16,
//! vssin/vscos, PmMac weighted fold. ns/µs medians, this x86 VM only.
use std::time::Instant;

fn bench<F: FnMut()>(name: &str, iters: usize, mut f: F) {
    for _ in 0..iters.min(100) { f(); }
    let mut ts = Vec::new();
    for _ in 0..7 {
        let t0 = Instant::now();
        for _ in 0..iters { f(); }
        ts.push(t0.elapsed().as_nanos() as f64 / iters as f64);
    }
    ts.sort_by(|a, b| a.partial_cmp(b).unwrap());
    println!("{name}: {:.1} ns (median of 7 x {iters})", ts[3]);
}

fn main() {
    // 1. batched GEMM f32: 32 batches of 24x8 @ 8x16
    let x = vec![1.0f32; 32 * 24 * 8];
    let y = vec![1.0f32; 32 * 8 * 16];
    let mut out = vec![0.0f32; 32 * 24 * 16];
    bench("batched_gemm_f32 32x(24x8 @ 8x16)", 2000, || {
        ndarray::hpc::linalg::batched::batched_gemm_f32(
            &x, &y, &mut out, 32, 24, 8, 16, 1.0, 0.0);
    });

    // 2. quat_mul_x16
    let mut qa = [ndarray::hpc::linalg::quat::Quat::from_axis_angle([0.0, 0.0, 1.0], 0.01); 16];
    let mut qb = [ndarray::hpc::linalg::quat::Quat::from_axis_angle([1.0, 0.0, 0.0], 0.02); 16];
    let mut qo = qb;
    bench("quat_mul_x16", 20000, || {
        std::hint::black_box(&mut qa);
        ndarray::hpc::linalg::quat::quat_mul_x16(&qa, &qb, &mut qo);
        std::hint::black_box(&qo);
    });

    // 3. vssin on 1024 elems
    let xx = ndarray::Array1::<f32>::ones(1024);
    let mut yy = ndarray::Array1::<f32>::zeros(1024);
    bench("vssin 1024 lanes", 20000, || {
        ndarray::hpc::vml::vssin(xx.view(), yy.view_mut());
    });

    // 4. PmMacWide weighted fold: 16 products of 64-lane blocks
    use ndarray::hpc::abakus::pm::{Pm, PmMacWide};
    use ndarray::simd::U8x64;
    let a = Pm { mag: U8x64::splat(3), pos: u64::MAX };
    let b = Pm { mag: U8x64::splat(5), pos: u64::MAX };
    let mut acc = PmMacWide::new(1.0);
    bench("PmMacWide 16 x 64-lane products", 20000, || {
        let mut w = PmMacWide::new(1.0);
        for _ in 0..16 { w = w.add_mul(a, b); }
        std::hint::black_box(w);
    });
    let _ = &mut acc;
}
