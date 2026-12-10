//! Checks the Rust port against reference values from the Python model (make_fixture.py).

use std::collections::HashMap;
use trainer::{loss_and_grads, norm_weighted_dim, Batch, Rng, Run, Work};

fn close(name: &str, got: &[f32], want: &[f64], tol: f64) {
    assert_eq!(got.len(), want.len(), "{name}: length");
    let scale = want.iter().fold(0.0f64, |a, b| a.max(b.abs()));
    let err = got.iter().zip(want).fold(0.0f64, |a, (g, w)| a.max((*g as f64 - w).abs()));
    println!("{name}: max error {:.1e} of max |value| {scale:.3}", err / scale);
    assert!(err <= tol * scale, "{name}: max error {err} against max |value| {scale}");
}

fn check<const M: usize>(text: &str) {
    let f: HashMap<&str, Vec<f64>> = text
        .lines()
        .map(|l| {
            let mut it = l.split(' ');
            (it.next().unwrap(), it.map(|v| v.parse().unwrap()).collect())
        })
        .collect();
    let f32s = |k: &str| f[k].iter().map(|&v| v as f32).collect::<Vec<f32>>();
    let idx = |k: &str| f[k].iter().map(|&v| v as usize).collect::<Vec<usize>>();
    let batch = || Batch { ptr: idx("ptr"), cols: idx("cols"), vals: f32s("vals") };
    let w = f32s("w0");
    let n = w.len() / M;

    let b = batch();
    let mut work = Work::<M>::new(b.num(), n);
    let loss = loss_and_grads::<M, true>(&w, &vec![0.0; n], &b, &mut work);
    close("loss0", &[loss as f32], &f["loss0"], 1e-5);
    close("gw0", &work.gw, &f["gw0"], 1e-5);
    close("gb0", &work.gb, &f["gb0"], 1e-5);
    let qf = norm_weighted_dim::<M>((0..n).map(|j| std::array::from_fn(|k| w[k * n + j])));
    let qd = norm_weighted_dim::<M>(work.h.iter().copied());
    close("metric0", &[(qf / (qf + qd)) as f32, qf as f32, qd as f32], &f["metric0"], 1e-5);

    let mut run = Run::<M>::with(w, batch(), None, 400);
    run.advance(100);
    close("w1", &run.w, &f["w1"], 1e-3);
    close("b1", &run.b, &f["b1"], 1e-3);
    close("loss1", &[run.stats()[0] as f32], &f["loss1"], 1e-4);
}

#[test]
fn matches_python_m2() {
    check::<2>(include_str!("fixture_m2.txt"));
}

#[test]
fn matches_python_m3() {
    check::<3>(include_str!("fixture_m3.txt"));
}

#[test]
fn generated_data_has_the_right_distribution() {
    let b = Batch::generate(2_000, 1_000, 0.99, &mut Rng::new(3));
    let per_row = b.cols.len() as f64 / 2_000.0;
    assert!((per_row - 10.0).abs() < 0.3, "{per_row} active features per example");
    let mean_col = b.cols.iter().sum::<usize>() as f64 / b.cols.len() as f64;
    assert!((mean_col - 499.5).abs() < 10.0, "mean active feature {mean_col}");
    for i in 0..b.num() {
        let r = b.ptr[i]..b.ptr[i + 1];
        assert!(!r.is_empty() && b.cols[r.clone()].windows(2).all(|c| c[0] < c[1]));
        let sq: f32 = b.vals[r].iter().map(|v| v * v).sum();
        assert!((sq - 1.0).abs() < 1e-5);
    }
    // Extreme sparsity: almost every draw is empty and must be redrawn.
    let b = Batch::generate(100, 10, 0.99999, &mut Rng::new(1));
    assert!((0..100).all(|i| b.ptr[i + 1] > b.ptr[i]));
}
