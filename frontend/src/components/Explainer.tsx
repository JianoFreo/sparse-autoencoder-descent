import { Tex } from './Tex';

const r = String.raw;

export function Explainer() {
  return (
    <article className="explainer">
      <h2 className="explainer__title">What you are looking at</h2>
      <p className="explainer__lede">
        A replication of the toy model in Henighan et al. (2023),{' '}
        <em>Superposition, Memorization, and Double Descent</em>. A tiny network is trained on a
        fixed set of <Tex>T</Tex> examples. As <Tex>T</Tex> grows it stops storing examples and
        starts storing features.
      </p>

      <h3>The model</h3>
      <p>
        Inputs <Tex>{r`x \in \mathbb{R}^n`}</Tex> with <Tex>{r`n = 10{,}000`}</Tex> features. Each
        feature is zero with probability <Tex>S</Tex> and otherwise uniform on <Tex>[0,1]</Tex>;
        then <Tex>{r`\lVert x \rVert = 1`}</Tex>. The model squeezes <Tex>x</Tex> through
        <Tex>{r`\;m = 2`}</Tex> dimensions and back, with a single shared matrix{' '}
        <Tex>{r`W \in \mathbb{R}^{m \times n}`}</Tex>:
      </p>
      <Tex block>{r`h = Wx, \qquad x' = \operatorname{ReLU}\!\left(W^{\top} h + b\right)`}</Tex>
      <Tex block>{r`\mathcal{L} = \frac{1}{T}\sum_{i=1}^{T} \lVert x_i - x'_i \rVert^2`}</Tex>
      <p>
        AdamW, learning rate <Tex>{r`10^{-3}`}</Tex> with warmup and cosine decay, weight decay{' '}
        <Tex>{r`10^{-2}`}</Tex>, 50,000 full-batch steps.
      </p>

      <h3>Superposition</h3>
      <p>
        Column <Tex>{r`W_j`}</Tex> is the direction that feature <Tex>j</Tex> is written to. With{' '}
        <Tex>{r`m \ll n`}</Tex> the columns cannot be orthogonal, but when inputs are sparse two
        features are rarely active together, so their interference is rarely paid for. The ReLU
        and a negative bias filter out small overlaps. A few features can then share the plane as
        the vertices of a regular polygon, which is the shape you see in the left panel at large{' '}
        <Tex>T</Tex>.
      </p>

      <h3>Memorization</h3>
      <p>
        With few examples there is a cheaper solution. Treat each <em>training example</em> as if
        it were a feature: arrange the hidden vectors <Tex>{r`h_i = Wx_i`}</Tex> as a polygon and
        set the columns of <Tex>W</Tex> so that each example lights up only its own output pattern.
        Training loss goes to zero, but nothing transfers to a new <Tex>x</Tex>. The polygon now
        appears in the right panel, and <Tex>W</Tex> is a spread of small, bundled columns.
      </p>

      <h3>Double descent</h3>
      <p>
        Between the two regimes, neither solution fits. There are too many examples to give each
        one a vertex and too few to pin down which features recur. Test loss peaks there, then
        falls again as the model switches to features. This is the classic double-descent curve,
        here with a geometric explanation: the peak is where the model stops storing examples and
        starts storing features.
      </p>

      <h3>The feature-share metric</h3>
      <p>The paper measures how much of a dimension each vector gets:</p>
      <Tex block>{r`D_i = \frac{\lVert v_i \rVert^2}{\sum_j \left(\hat v_i \cdot v_j\right)^2}`}</Tex>
      <p>
        A regular <Tex>k</Tex>-gon gives <Tex>{r`D_i = 2/k`}</Tex>; a cloud of many vectors gives
        values near zero. We average <Tex>{r`D_i`}</Tex> with weights <Tex>{r`\lVert v_i\rVert^2`}</Tex>{' '}
        within each set (columns of <Tex>W</Tex>, or the vectors <Tex>{r`h_i`}</Tex>) to get{' '}
        <Tex>{r`Q_W`}</Tex> and <Tex>{r`Q_h`}</Tex>, and report{' '}
        <Tex>{r`Q_W / (Q_W + Q_h)`}</Tex>. We weight by norm because the plain sums{' '}
        <Tex>{r`\sum_i D_i`}</Tex> come out close to <Tex>m</Tex> for both sets in every regime,
        so their ratio says nothing.
      </p>

      <h3>Where this replication may differ from the paper</h3>
      <ul>
        <li>The paper does not give the warmup length; we use 5% of the steps.</li>
        <li>We apply weight decay to <Tex>W</Tex> only, not to <Tex>b</Tex>.</li>
        <li>Examples with no active features are redrawn, which matters only at extreme sparsity.</li>
        <li>One seed per <Tex>T</Tex>, so the exact location of the peak is noisy.</li>
      </ul>
    </article>
  );
}
