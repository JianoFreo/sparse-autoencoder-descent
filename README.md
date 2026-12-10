# Memorize or Generalize?

**[Try it live](https://memorize-or-generalize.onrender.com/)**

An interactive replication of the toy model from Anthropic's
[*Superposition, Memorization, and Double Descent*](https://transformer-circuits.pub/2023/toy-double-descent/index.html)
(Henighan et al., 2023).

A ReLU autoencoder with a 2D (or 3D) bottleneck is trained on a fixed set of `T` sparse examples.
With few examples, the hidden vectors of the *training examples* form a regular polygon: the
model memorizes. With many examples, the *columns of W* form the polygon: the model learns
features. In between, test loss spikes. That spike is the double descent.

```
backend/    Python + PyTorch model, sweep precompute script, unit tests
frontend/   React + TypeScript + Vite + KaTeX app, and the precomputed results (public/data)
trainer/    Rust port of the training loop, compiled to WebAssembly for live runs in the browser
render.yaml deploy config
```

## Background

### The setup
<img width="100%" alt="Animation" src="https://github.com/user-attachments/assets/1a6cd028-4e3d-4e91-ad03-caccda51bbcd" />

Inputs $x \in \mathbb{R}^n$ with $n = 10{,}000$ features. Each feature is zero with probability $S$ and otherwise uniform on $[0, 1]$; then $\lVert x \rVert = 1$. The model squeezes $x$ through $m = 2$ dimensions and back, with a single shared matrix $W \in \mathbb{R}^{m \times n}$:

$$
h = Wx, \qquad x' = \mathrm{ReLU}\left(W^{\top} h + b\right)
$$

$$
\mathcal{L} = \frac{1}{T} \sum_{i=1}^{T} \lVert x_i - x'_i \rVert^2
$$

AdamW, learning rate $10^{-3}$ with warmup and cosine decay, weight decay $10^{-2}$, 50,000 full-batch steps.

### Superposition

Column $W_j$ is the direction that feature $j$ is written to. With $m \ll n$ the columns cannot be orthogonal, but when inputs are sparse two features are rarely active together, so their interference is rarely paid for. The ReLU and a negative bias filter out small overlaps. A few features can then share the plane as the vertices of a regular polygon, which is the shape the columns of $W$ form at large $T$ (the feature plot in the app).

<p align="center">
  <img width="49%" alt="feats" src="https://github.com/user-attachments/assets/49c66ee2-03cf-4a16-8622-b039182d0e13" />
  <img width="49%" alt="datapoints" src="https://github.com/user-attachments/assets/3f424327-c094-42b1-8383-c48ad56e1ae6" />
</p>

## The model

| | |
|---|---|
| Data | `x ∈ R^n`, `n = 10,000`. Each feature is nonzero with probability `1 − S` (default `S = 0.999`), with values uniform on `(0, 1]`. Each example is scaled to unit norm. An example with no active feature is redrawn. |
| Model | `h = W x`, `x' = ReLU(Wᵀ h + b)`, `W ∈ R^(m×n)`, `m ∈ {2, 3}` |
| Loss | `(1/T) Σᵢ ‖xᵢ − x'ᵢ‖²` (sum over features, mean over examples) |
| Optimizer | AdamW, lr `1e-3`, linear warmup over 5% of steps then cosine decay to 0, weight decay `1e-2` on `W` (not `b`), 50,000 full-batch steps |
| Init | `W ~ U(−1/√n, 1/√n)` (the `nn.Linear` default), `b = 0` |
| Test set | 10,000 fresh examples, the same set for every `T` |
| Sweep | 15 log-spaced values of `T` from 3 to 10,000, one seed each |

### The "geometry in features" metric

The paper defines the fractional dimensionality of a vector within its set as
`Dᵢ = ‖vᵢ‖² / Σⱼ (v̂ᵢ · vⱼ)²`: a regular k-gon gives `2/k`, and a cloud of many vectors gives values
near 0. Summing `Dᵢ` over a set does **not** separate the regimes: in our runs the sum is about `m`
for both the feature set and the data set at every `T`. The app instead reports a norm-weighted mean
per set,

```
Q = Σᵢ Dᵢ ‖vᵢ‖² / Σᵢ ‖vᵢ‖²,        feature share = Q_W / (Q_W + Q_h)
```

This is near 0 when the training points carry the shape and near 1 when W's columns do.

### Where this replication may differ from the paper

The paper does not specify these details, so they were chosen here:

- warmup length (5%)
- weight decay on `b` (none)
- loss scale (sum over features)
- the treatment of empty examples (redrawn)
- the number of seeds (one)

The exact `T` at which the test-loss peak falls depends on these choices and on the seed.

## Setup

The app is a static site: there is no server and no database. It needs Node 22.12+. Python 3.10+ is
only needed to precompute sweeps, and Rust only to change the trainer.

A GPU is not needed. Precomputing runs on the CPU with a fused
[Numba](https://numba.pydata.org/) kernel, about 8 times faster than plain PyTorch for this model.

### Python model

```bash
cd backend
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
pytest                                   # unit tests (about 10 s)
```

### Precompute the sweep

```bash
python precompute.py --n 10000 --S 0.999            # the main sweep, m = 2
python precompute.py --n 10000 --S 0.999 --m 3      # optional: the 3D version
python precompute.py --grid                          # optional: S ∈ {0.99, 0.999, 0.9999} × m ∈ {2, 3}
python precompute.py --steps 5000                    # quick, rougher version for testing
```

Results go to `frontend/public/data/sweeps/<key>/` as JSON, and `frontend/public/data/sweeps.json` lists
every sweep. Each value of `T` has three files:

- one row in `index.json`
- `T<T>.json` with the final `W` and all hidden vectors
- `T<T>_frames.json` with snapshots every 1,000 steps (the top 256 columns of `W` by norm, and up to 2,000 hidden vectors)

The script skips any `T` that is already on disk, so an interrupted run can be restarted. Pass
`--force` to retrain.

Approximate times on a 12-thread laptop CPU, 50,000 steps:

- `T ≤ 100`: about 1 minute per value
- `T = 10,000`: about 20 minutes
- the full 15-value sweep: about 1 hour

`m = 3` is somewhat slower.

### Run the app

```bash
cd frontend
npm install
npm run dev            # http://localhost:5173
```

### Deploy on Render

In Render choose **New > Blueprint** and select this repository. `render.yaml` sets up a static site
that rebuilds on every push to the default branch.

### Rebuild the trainer

The compiled `frontend/src/trainer.wasm` is committed, so this is only needed after changing `trainer/`.

```bash
rustup target add wasm32-unknown-unknown      # once
cd trainer
cargo test --release                          # checks it against reference values from the Python model
cargo build --release --target wasm32-unknown-unknown
cp target/wasm32-unknown-unknown/release/trainer.wasm ../frontend/src/trainer.wasm
```

### Links

You can link to a starting state with URL parameters, for example
`http://localhost:5173/?T=1758&anim=1&explainer=0`. The parameters are `S`, `m`, `T`, `anim=1`
and `explainer=0`.

## Using the app

- **T slider** (log-spaced): moves both geometry panels and the marker on the double-descent chart. The arrow keys step through T.
- **Play T sweep** (or Space): runs T from small to large, so you can watch the shape move from data points to features.
- **Animate training**: replays the training snapshots for the current T.
- **Sparsity S / hidden size m**: choose a precomputed sweep. Options without one are grey; choosing one offers to **train live**. Your browser trains that `(S, m, T)` in a Web Worker. Finished runs are added to the chart and last until the page is reloaded. Their random numbers differ from PyTorch's, so they will not exactly match a Python run with the same seed.
- **Feature panel**: the n columns of W, with point size proportional to norm and rays to the largest columns. Scroll, pinch or use the buttons to zoom, drag to pan (with `m = 3`, to rotate), and double-click to reset. **Data point panel**: the hidden vectors `hᵢ = W xᵢ` of the training set.
- **Double descent**: test loss (black), train loss (dotted) and feature share (blue, right axis) against T. The current T is circled and the peak is marked. Click a point to jump to that T.

## Implementation notes

- **Live training runs in the browser.** [`trainer/`](trainer/src/lib.rs) is a single-threaded Rust port
  of the training loop using WebAssembly SIMD. It walks over the features in small tiles so the inner
  loop stays in L1 cache.

- **The full-batch cost is dense.** `ReLU(Wᵀh + b)` can be positive where `x` is zero, so every
  step must evaluate all `T × n` outputs: 10⁸ at `T = n = 10,000`.
  [`toymodel/kernel.py`](backend/toymodel/kernel.py) computes the loss and every gradient in one
  fused pass, without storing that matrix. The data stays sparse: about 10 nonzeros per example.
- **There is a pure-PyTorch fallback.** [`model.py`](backend/toymodel/model.py) contains a blocked
  PyTorch path, used when Numba is not installed, and a plain dense reference. The tests check that
  all three agree with autograd.
- **OpenMP error on Windows.** Some Windows Python installs abort with `OMP: Error #15` when torch
  loads. The `toymodel` package sets `KMP_DUPLICATE_LIB_OK=TRUE` to avoid this.
