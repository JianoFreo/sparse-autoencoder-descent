//! The toy ReLU autoencoder and its full-batch AdamW training, for the browser.
//!
//! This is a port of training/toymodel. The functions compute the same thing as the Python code
//! (tests/parity.rs checks that), but the random numbers differ from PyTorch's.

mod simd;
use simd::F4;

/// Features handled at a time, so every array the inner loop touches stays in L1 cache.
const TILE: usize = 512;
const WARMUP_FRAC: f64 = 0.05;
const BASE_LR: f64 = 1e-3;
const WEIGHT_DECAY: f64 = 1e-2;
const N_TEST: usize = 10_000;

// ---------------------------------------------------------------- random numbers and data

/// SplitMix64.
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Rng(seed.wrapping_mul(0xD134_2543_DE82_EF95) ^ 0x2545_F491_4F6C_DD1D)
    }
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    /// Uniform on (0, 1].
    fn uniform(&mut self) -> f64 {
        ((self.next_u64() >> 11) + 1) as f64 / (1u64 << 53) as f64
    }
}

/// Sparse examples in CSR form: the entries of example i are ptr[i]..ptr[i + 1].
pub struct Batch {
    pub ptr: Vec<usize>,
    pub cols: Vec<usize>,
    pub vals: Vec<f32>,
}

impl Batch {
    pub fn num(&self) -> usize {
        self.ptr.len() - 1
    }

    /// Unit-norm examples with feature sparsity s in (0, 1). Examples with no active feature are redrawn.
    pub fn generate(num: usize, n: usize, s: f64, rng: &mut Rng) -> Batch {
        let mut b = Batch { ptr: vec![0], cols: vec![], vals: vec![] };
        let ln_s = s.ln();
        for _ in 0..num {
            let start = b.cols.len();
            while b.cols.len() == start {
                // The gaps between active features are geometric, so draw those directly.
                let mut j = (rng.uniform().ln() / ln_s) as usize;
                while j < n {
                    b.cols.push(j);
                    b.vals.push(rng.uniform() as f32);
                    j = j.saturating_add(1 + (rng.uniform().ln() / ln_s) as usize);
                }
            }
            let row = &mut b.vals[start..];
            let norm = row.iter().map(|v| v * v).sum::<f32>().sqrt();
            row.iter_mut().for_each(|v| *v /= norm);
            b.ptr.push(b.cols.len());
        }
        b
    }
}

// ---------------------------------------------------------------- loss and gradients

/// Scratch space and outputs of `loss_and_grads`. Matrices with m rows are stored row by row.
pub struct Work<const M: usize> {
    pub h: Vec<[f32; M]>,
    gh: Vec<[f32; M]>,
    pub gw: Vec<f32>, // m x n
    pub gb: Vec<f32>,
}

impl<const M: usize> Work<M> {
    pub fn new(num: usize, n: usize) -> Self {
        Work { h: vec![[0.0; M]; num], gh: vec![[0.0; M]; num], gw: vec![0.0; M * n], gb: vec![0.0; n] }
    }
}

/// One example against one tile of features, with x treated as zero. Returns (loss, dL/dh).
#[inline(always)]
fn tile_pass<const M: usize, const GRAD: bool>(
    h: &[f32; M], scale: f32, w: [&[f32]; M], b: &[f32], gw: &mut [&mut [f32]; M], gb: &mut [f32],
) -> (f32, [f32; M]) {
    let len = b.len();
    let simd_len = len & !3;
    let hv: [F4; M] = std::array::from_fn(|k| F4::splat(h[k]));
    let sv = F4::splat(scale);
    let mut loss = F4::splat(0.0);
    let mut dh = [F4::splat(0.0); M];
    let mut j = 0;
    while j < simd_len {
        let wj: [F4; M] = std::array::from_fn(|k| F4::load(&w[k][j..]));
        let mut z = F4::load(&b[j..]);
        for k in 0..M {
            z = z.add(hv[k].mul(wj[k]));
        }
        let r = z.relu();
        loss = loss.add(r.mul(r));
        if GRAD {
            let g = sv.mul(r);
            F4::load(&gb[j..]).add(g).store(&mut gb[j..]);
            for k in 0..M {
                F4::load(&gw[k][j..]).add(hv[k].mul(g)).store(&mut gw[k][j..]);
                dh[k] = dh[k].add(g.mul(wj[k]));
            }
        }
        j += 4;
    }
    let mut loss = loss.sum();
    let mut dh: [f32; M] = std::array::from_fn(|k| dh[k].sum());
    for j in simd_len..len {
        let mut z = b[j];
        for k in 0..M {
            z += h[k] * w[k][j];
        }
        let r = z.max(0.0);
        loss += r * r;
        if GRAD {
            let g = scale * r;
            gb[j] += g;
            for k in 0..M {
                gw[k][j] += h[k] * g;
                dh[k] += g * w[k][j];
            }
        }
    }
    (loss, dh)
}

/// Mean loss over the batch. Fills `work.h`, and the gradients when GRAD is set.
pub fn loss_and_grads<const M: usize, const GRAD: bool>(
    w: &[f32], b: &[f32], batch: &Batch, work: &mut Work<M>,
) -> f64 {
    let (n, num) = (b.len(), batch.num());
    let scale = 2.0 / num as f32;
    let Work { h, gh, gw, gb } = work;
    if GRAD {
        gw.fill(0.0);
        gb.fill(0.0);
        gh.fill([0.0; M]);
    }
    // Encoder: h_i = W x_i.
    for i in 0..num {
        h[i] = [0.0; M];
        for p in batch.ptr[i]..batch.ptr[i + 1] {
            for k in 0..M {
                h[i][k] += batch.vals[p] * w[k * n + batch.cols[p]];
            }
        }
    }
    // Decoder, dense part.
    let mut loss = 0.0f64;
    let mut a = 0;
    while a < n {
        let e = (a + TILE).min(n);
        let wt: [&[f32]; M] = std::array::from_fn(|k| &w[k * n + a..k * n + e]);
        let mut rows = gw.chunks_exact_mut(n);
        let mut gwt: [&mut [f32]; M] = std::array::from_fn(|_| &mut rows.next().unwrap()[a..e]);
        for i in 0..num {
            let (l, dh) = tile_pass::<M, GRAD>(&h[i], scale, wt, &b[a..e], &mut gwt, &mut gb[a..e]);
            loss += l as f64;
            if GRAD {
                for k in 0..M {
                    gh[i][k] += dh[k];
                }
            }
        }
        a = e;
    }
    // Correction where x is nonzero: loss (v - r)^2 instead of r^2, gradient scale * (r - v).
    for i in 0..num {
        for p in batch.ptr[i]..batch.ptr[i + 1] {
            let (j, v) = (batch.cols[p], batch.vals[p]);
            let mut z = b[j];
            for k in 0..M {
                z += h[i][k] * w[k * n + j];
            }
            let r = z.max(0.0);
            loss += ((v - r) * (v - r) - r * r) as f64;
            if GRAD && r > 0.0 {
                let g = -scale * v;
                gb[j] += g;
                for k in 0..M {
                    gw[k * n + j] += h[i][k] * g;
                    gh[i][k] += g * w[k * n + j];
                }
            }
        }
        // Encoder path: dL/dW[:, j] += x_ij * dL/dh_i.
        if GRAD {
            for p in batch.ptr[i]..batch.ptr[i + 1] {
                for k in 0..M {
                    gw[k * n + batch.cols[p]] += batch.vals[p] * gh[i][k];
                }
            }
        }
    }
    loss / num as f64
}

// ---------------------------------------------------------------- optimizer

/// Linear warmup over 5% of the steps, then cosine decay to zero.
pub fn lr_at(step: usize, steps: usize) -> f64 {
    let warm = ((WARMUP_FRAC * steps as f64).round_ties_even() as usize).max(1);
    if step < warm {
        return BASE_LR * (step + 1) as f64 / warm as f64;
    }
    let progress = (step - warm) as f64 / (steps - warm).max(1) as f64;
    BASE_LR * 0.5 * (1.0 + (std::f64::consts::PI * progress.min(1.0)).cos())
}

pub struct AdamW {
    m: Vec<f32>,
    v: Vec<f32>,
    decay: f64,
}

impl AdamW {
    pub fn new(len: usize, decay: f64) -> Self {
        AdamW { m: vec![0.0; len], v: vec![0.0; len], decay }
    }
    /// `t` counts from 1.
    pub fn step(&mut self, p: &mut [f32], g: &[f32], lr: f64, t: usize) {
        let keep = (1.0 - lr * self.decay) as f32;
        let step = (lr / (1.0 - 0.9f64.powi(t as i32))) as f32;
        let inv_bias2 = (1.0 / (1.0 - 0.999f64.powi(t as i32)).sqrt()) as f32;
        for (((p, &g), m), v) in p.iter_mut().zip(g).zip(&mut self.m).zip(&mut self.v) {
            *m += 0.1 * (g - *m);
            *v = 0.999 * *v + 0.001 * g * g;
            *p = *p * keep - step * *m / (v.sqrt() * inv_bias2 + 1e-8);
        }
    }
}

// ---------------------------------------------------------------- geometry metric

/// Q = sum_i D_i |v_i|^2 / sum_i |v_i|^2, see training/toymodel/metrics.py.
pub fn norm_weighted_dim<const M: usize>(vecs: impl Iterator<Item = [f32; M]> + Clone) -> f64 {
    let vecs = vecs.map(|v| v.map(|x| x as f64));
    let mut gram = [[0.0f64; M]; M];
    for v in vecs.clone() {
        for a in 0..M {
            for b in 0..M {
                gram[a][b] += v[a] * v[b];
            }
        }
    }
    let total: f64 = (0..M).map(|k| gram[k][k]).sum();
    if total <= 0.0 {
        return 0.0;
    }
    let mut weighted = 0.0;
    for v in vecs {
        let sq: f64 = v.iter().map(|x| x * x).sum();
        let mut quad = 0.0;
        for a in 0..M {
            for b in 0..M {
                quad += v[a] * gram[a][b] * v[b];
            }
        }
        if quad > 1e-12 {
            weighted += sq * sq / quad * sq;
        }
    }
    weighted / total
}

// ---------------------------------------------------------------- training run

pub struct Run<const M: usize> {
    pub w: Vec<f32>, // m x n
    pub b: Vec<f32>,
    pub work: Work<M>,
    train: Batch,
    test: Option<(Batch, Work<M>)>,
    opt_w: AdamW,
    opt_b: AdamW,
    step: usize,
    steps: usize,
}

impl<const M: usize> Run<M> {
    pub fn with(w: Vec<f32>, train: Batch, test: Option<Batch>, steps: usize) -> Self {
        let n = w.len() / M;
        Run {
            b: vec![0.0; n],
            work: Work::new(train.num(), n),
            test: test.map(|t| {
                let work = Work::new(t.num(), n);
                (t, work)
            }),
            opt_w: AdamW::new(w.len(), WEIGHT_DECAY),
            opt_b: AdamW::new(n, 0.0), // no decay on the bias
            w, train, step: 0, steps,
        }
    }

    pub fn new(t: usize, n: usize, s: f64, steps: usize, seed: u64) -> Self {
        // Separate streams, so the test set and the initial weights are the same for every T.
        let stream = |id: u64| Rng::new(seed.wrapping_mul(1_000_003).wrapping_add(id));
        let mut rng = stream(888_888_888);
        let bound = 1.0 / (n as f64).sqrt();
        let w = (0..M * n).map(|_| ((rng.uniform() * 2.0 - 1.0) * bound) as f32).collect();
        let train = Batch::generate(t, n, s, &mut stream(t as u64));
        let test = Batch::generate(N_TEST, n, s, &mut stream(999_999_937));
        Run::with(w, train, Some(test), steps)
    }

    pub fn advance(&mut self, count: usize) {
        for _ in 0..count.min(self.steps - self.step) {
            loss_and_grads::<M, true>(&self.w, &self.b, &self.train, &mut self.work);
            let lr = lr_at(self.step, self.steps);
            self.step += 1;
            self.opt_w.step(&mut self.w, &self.work.gw, lr, self.step);
            self.opt_b.step(&mut self.b, &self.work.gb, lr, self.step);
        }
    }

    /// [train_loss, test_loss, frac_features, dim_features, dim_data]
    pub fn stats(&mut self) -> [f64; 5] {
        let train = loss_and_grads::<M, false>(&self.w, &self.b, &self.train, &mut self.work);
        let test = match &mut self.test {
            Some((batch, work)) => loss_and_grads::<M, false>(&self.w, &self.b, batch, work),
            None => 0.0,
        };
        let n = self.b.len();
        let w = &self.w;
        let qf = norm_weighted_dim::<M>((0..n).map(|j| std::array::from_fn(|k| w[k * n + j])));
        let qd = norm_weighted_dim::<M>(self.work.h.iter().copied());
        let frac = if qf + qd > 0.0 { qf / (qf + qd) } else { 0.5 };
        [train, test, frac, qf, qd]
    }
}

// ---------------------------------------------------------------- exports for trainer.worker.ts

/// One worker trains one model, so the module holds a single run.
enum Active {
    M2(Run<2>),
    M3(Run<3>),
}

#[derive(Default)]
struct State {
    run: Option<Active>,
    stats: [f64; 5],
}

thread_local! {
    static STATE: std::cell::RefCell<State> = std::cell::RefCell::default();
}

macro_rules! with_run {
    ($state:ident, $run:ident => $body:expr) => {
        match $state.run.as_mut().expect("call init first") {
            Active::M2($run) => $body,
            Active::M3($run) => $body,
        }
    };
}

#[no_mangle]
pub extern "C" fn init(t: u32, n: u32, m: u32, s: f64, steps: u32, seed: u32) {
    let (t, n, steps, seed) = (t as usize, n as usize, steps as usize, seed as u64);
    let run = match m {
        2 => Active::M2(Run::new(t, n, s, steps, seed)),
        3 => Active::M3(Run::new(t, n, s, steps, seed)),
        _ => panic!("m must be 2 or 3"),
    };
    STATE.with_borrow_mut(|st| st.run = Some(run));
}

/// Train for up to `count` more steps.
#[no_mangle]
pub extern "C" fn advance(count: u32) {
    STATE.with_borrow_mut(|st| with_run!(st, run => run.advance(count as usize)));
}

/// Evaluate the model and return a pointer to 5 f64s (see Run::stats). Also refreshes `h_ptr`'s data.
#[no_mangle]
pub extern "C" fn stats() -> *const f64 {
    STATE.with_borrow_mut(|st| {
        st.stats = with_run!(st, run => run.stats());
        st.stats.as_ptr()
    })
}

/// W, as m rows of n f32s.
#[no_mangle]
pub extern "C" fn w_ptr() -> *const f32 {
    STATE.with_borrow_mut(|st| with_run!(st, run => run.w.as_ptr()))
}

/// The hidden vectors of the training examples, as T rows of m f32s.
#[no_mangle]
pub extern "C" fn h_ptr() -> *const f32 {
    STATE.with_borrow_mut(|st| with_run!(st, run => run.work.h.as_ptr() as *const f32))
}
