---
title: "Information Theory: From Shannon Entropy to KL Divergence and Machine Learning Loss Functions"
description: "A mathematical journey from Shannon's axioms of surprise and entropy to cross-entropy, Kullback–Leibler divergence, mutual information, and maximum likelihood training in machine learning."
pubDate: 2026-12-15
tags:
  - Information Theory
  - Mathematics
  - Statistics
  - Machine Learning
  - Deep Learning
draft: false
---

# Information Theory: From Shannon Entropy to KL Divergence and Machine Learning Loss Functions

Every machine learning model is ultimately an engine for reducing uncertainty. When a classifier predicts an image label, a language model predicts the next token, or a variational autoencoder approximates a latent distribution, the training objective asks a fundamental question: *how well does our model's probability distribution match reality?*

Information theory provides the mathematical language to answer that question rigorously. Originally developed by Claude Shannon in 1948 to analyze noisy communication channels, its core quantities—entropy, cross-entropy, Kullback–Leibler divergence, and mutual information—have become the foundation of modern statistical learning.

Understanding why these formulas take their exact logarithmic form turns common deep learning loss functions from black-box recipes into transparent consequences of probability theory.

## 1. Quantifying surprise from first principles

Suppose an event $x$ occurs with probability $p = P(x) \in (0, 1]$. We want to define a function $I(p)$ that measures the **information content** (or **surprise**) gained upon observing $x$.

Intuitively, $I(p)$ should satisfy three natural requirements:

1. **Certainty carries zero surprise:** $I(1) = 0$.
2. **Monotonicity:** Rarer events carry more information than common ones, so $I(p)$ decreases strictly as $p$ increases.
3. **Additivity for independent events:** If two independent events occur with probabilities $p_1$ and $p_2$, their joint probability is $p_1 p_2$, and the total surprise should equal the sum of their individual surprises:

   $$
   I(p_1 p_2) = I(p_1) + I(p_2).
   $$

The unique continuous solution to Cauchy's logarithmic functional equation that satisfies these axioms is the negative logarithm:

$$
\boxed{I(x) = -\log_b P(x) = \log_b \frac{1}{P(x)}.}
$$

The choice of base $b$ simply fixes the unit of measurement:

- Base $b = 2$ measures information in **bits** (shannons), where a fair coin toss ($p = 0.5$) yields $-\log_2(0.5) = 1\text{ bit}$.
- Base $b = e$ measures information in **nats**, the natural unit for calculus and gradient-based optimization.

## 2. Shannon entropy: Expected uncertainty

While $I(x)$ measures the surprise of a single outcome, **Shannon entropy** $H(P)$ measures the average surprise across an entire discrete probability distribution $P$:

$$
\boxed{H(P) = \mathbb{E}_{X \sim P}\!\left[-\log_b P(X)\right] = -\sum_{x \in \mathcal{X}} P(x)\log_b P(x),}
$$

with the standard continuity convention $0 \log_b 0 = 0$.

Entropy quantifies the irreducible uncertainty inherent in a random variable before we observe its realization:

- If a distribution puts all probability mass on a single outcome ($P(x_0) = 1$), there is no uncertainty and $H(P) = 0$.
- For a binary random variable $\operatorname{Bernoulli}(p)$, the binary entropy function is

  $$
  H_b(p) = -p\log_2 p - (1 - p)\log_2(1 - p),
  $$

  which is strictly concave and attains its unique maximum of $1\text{ bit}$ at $p = 0.5$.

![Information content curve alongside the binary Shannon entropy function peaking at p equals 0.5.](/images/blog/information-theory-kl-divergence/shannon-entropy.svg)

*Figure 1. Left: self-information $I(p) = -\log_2 p$ grows without bound as events become rarer. Right: binary Shannon entropy $H_b(p)$ is strictly concave and reaches its maximum of $1\text{ bit}$ when outcomes are maximally unpredictable ($p = 0.5$).*

More generally, among all distributions supported on $K$ discrete outcomes, entropy is maximized by the **uniform distribution** $P(x) = 1/K$, yielding $H(P) = \log_b K$. This **principle of maximum entropy** formalizes a clean statistical rule: when we know nothing beyond the support of a distribution, the uniform distribution makes the fewest unstated assumptions.

## 3. Cross-entropy and the cost of the wrong model

In practice, we rarely know the true data-generating distribution $P$. Instead, we construct a model distribution $Q$ that approximates $P$.

From Shannon's source coding theorem, an optimal prefix-free compression scheme designed for distribution $Q$ assigns a codeword of length approximately $-\log_2 Q(x)$ bits to outcome $x$. If the true outcomes actually arrive according to $P$, the expected message length under our mismatched code is the **cross-entropy** between $P$ and $Q$:

$$
\boxed{H(P, Q) = \mathbb{E}_{X \sim P}\!\left[-\log_b Q(X)\right] = -\sum_{x \in \mathcal{X}} P(x)\log_b Q(x).}
$$

Cross-entropy measures the average number of bits required to encode events from $P$ using a coding scheme optimized for $Q$. Whenever $Q$ assigns low probability to events that frequently occur under $P$, $-\log_b Q(x)$ becomes large and cross-entropy incurs a heavy penalty.

## 4. Kullback–Leibler divergence and Gibbs' inequality

How much extra information—or excess codeword length—do we lose by using $Q$ instead of the true distribution $P$? Subtracting the true entropy $H(P)$ from the cross-entropy $H(P, Q)$ yields the **Kullback–Leibler (KL) divergence** (or **relative entropy**):

$$
\boxed{
\begin{aligned}
D_{\mathrm{KL}}(P \,\|\, Q)
&= H(P, Q) - H(P) \\
&= \sum_{x \in \mathcal{X}} P(x)\log_b \frac{P(x)}{Q(x)}.
\end{aligned}
}
$$

For continuous distributions with densities $p(x)$ and $q(x)$, the sum becomes an integral:

$$
D_{\mathrm{KL}}(P \,\|\, Q) = \int_{-\infty}^{\infty} p(x)\log \frac{p(x)}{q(x)}\,dx.
$$

### Proof of Gibbs' inequality

A fundamental theorem of information theory states that KL divergence is always nonnegative. Working in natural logarithms, since $f(t) = -\ln t$ is strictly convex on $(0, \infty)$, applying **Jensen's inequality** gives

$$
\begin{aligned}
D_{\mathrm{KL}}(P \,\|\, Q)
&= \sum_{x : P(x) > 0} P(x)\left(-\ln \frac{Q(x)}{P(x)}\right) \\
&\ge -\ln\!\left(\sum_{x : P(x) > 0} P(x)\frac{Q(x)}{P(x)}\right) \\
&= -\ln\!\left(\sum_{x : P(x) > 0} Q(x)\right) \\
&\ge -\ln 1 = 0,
\end{aligned}
$$

with equality if and only if $P(x) = Q(x)$ for every $x$.

Although KL divergence behaves intuitively like a measure of discrepancy, it is **not a true distance metric**:

1. **Asymmetry:** In general, $D_{\mathrm{KL}}(P \,\|\, Q) \neq D_{\mathrm{KL}}(Q \,\|\, P)$.
2. **No triangle inequality:** KL divergence does not satisfy $D_{\mathrm{KL}}(P \,\|\, R) \le D_{\mathrm{KL}}(P \,\|\, Q) + D_{\mathrm{KL}}(Q \,\|\, R)$.

That asymmetry is not a mathematical nuisance—it has profound geometric consequences when fitting models to complex data.

## 5. The geometry of asymmetry: Forward versus reverse KL

Suppose the true distribution $P(x)$ is bimodal (for instance, a mixture of two separated Gaussians), and we wish to approximate it using a single unimodal Gaussian $Q_\theta(x) = \mathcal{N}(x \mid \mu, \sigma^2)$. Depending on the direction of the divergence, optimization produces two completely different approximations:

- **Forward KL ($\min_\theta D_{\mathrm{KL}}(P \,\|\, Q_\theta)$):**
  Expanding the objective gives
  $$
  D_{\mathrm{KL}}(P \,\|\, Q_\theta) = \mathbb{E}_{X \sim P}[\log P(X) - \log Q_\theta(X)].
  $$
  Wherever $P(x) > 0$, forcing $Q_\theta(x) \to 0$ sends $-\log Q_\theta(x) \to +\infty$. To avoid infinite loss, $Q_\theta$ must stretch across all regions where $P$ has mass. This behavior is **zero-avoiding** (or **mass-covering**), matching the global mean and variance of $P$.

- **Reverse KL ($\min_\theta D_{\mathrm{KL}}(Q_\theta \,\|\, P)$):**
  Reversing the arguments gives
  $$
  D_{\mathrm{KL}}(Q_\theta \,\|\, P) = \mathbb{E}_{X \sim Q_\theta}[\log Q_\theta(X) - \log P(X)].
  $$
  Wherever $P(x) \approx 0$, any positive mass in $Q_\theta(x)$ incurs a massive penalty from $-\log P(x)$. Consequently, $Q_\theta$ collapses onto a single dominant peak and ignores the other mode. This behavior is **zero-forcing** (or **mode-seeking**).

![Comparison of forward KL mass-covering and reverse KL mode-seeking Gaussian approximations to a bimodal target distribution.](/images/blog/information-theory-kl-divergence/kl-asymmetry.svg)

*Figure 2. Approximating a bimodal Gaussian mixture $P(x)$ with a single Gaussian $Q_\theta(x)$. Left: minimizing forward KL $D_{\mathrm{KL}}(P \,\|\, Q_\theta)$ spreads $Q_\theta$ across both peaks to cover all probability mass. Right: minimizing reverse KL $D_{\mathrm{KL}}(Q_\theta \,\|\, P)$ locks sharply onto one mode while placing almost zero mass in the low-density valley.*

This distinction explains why variational inference (which minimizes reverse KL) tends to underestimate posterior variance, while expectation propagation and maximum likelihood estimation (which minimize forward KL) cover the full support of the data.

## 6. Mutual information: Measuring nonlinear dependence

KL divergence also provides a natural way to measure how much knowing one random variable tells us about another.

Two random variables $X$ and $Y$ are statistically independent if and only if their joint distribution equals the product of their marginals: $P_{X,Y}(x, y) = P_X(x)P_Y(y)$. Measuring the KL divergence between the true joint distribution and the independent product distribution defines **mutual information**:

$$
\boxed{
\begin{aligned}
I(X; Y)
&= D_{\mathrm{KL}}(P_{X,Y} \,\|\, P_X \otimes P_Y) \\
&= \sum_{x, y} P(x, y)\log_b \frac{P(x, y)}{P(x)P(y)}.
\end{aligned}
}
$$

Algebraic rearrangement connects mutual information directly to conditional entropy:

$$
I(X; Y) = H(X) - H(X \mid Y) = H(Y) - H(Y \mid X).
$$

In words, $I(X; Y)$ is the exact reduction in uncertainty about $X$ achieved by observing $Y$. By Gibbs' inequality, $I(X; Y) \ge 0$, with equality if and only if $X$ and $Y$ are independent.

Crucially, unlike Pearson correlation $\rho(X, Y)$—which only detects linear relationships—mutual information is invariant under smooth invertible transformations and captures arbitrary nonlinear dependence.

![A noisy circular dataset with near-zero Pearson correlation contrasted with normalized mutual information across linear, quadratic, circular, and independent relationships.](/images/blog/information-theory-kl-divergence/mutual-information.svg)

*Figure 3. Left: points sampled around a noisy circle ($n = 2,500$) have near-zero linear correlation ($r \approx 0.00$) due to symmetry, yet share nearly $1\text{ bit}$ of mutual information. Right: comparing $|r|$ against normalized mutual information (NMI) across four synthetic regimes shows that NMI detects nonlinear quadratic and circular structure where correlation vanishes.*

## 7. From maximum likelihood to cross-entropy loss

We can now connect information theory directly to how neural networks are trained.

Suppose we observe an i.i.d. dataset $\mathcal{D} = \{(x_i, y_i)\}_{i=1}^n$ drawn from an unknown true distribution $P_{\text{data}}(x, y)$, and we train a probabilistic model $Q_\theta(y \mid x)$ parameterized by weights $\theta$.

By the **principle of maximum likelihood estimation (MLE)**, we seek parameters $\theta$ that maximize the average log-likelihood of the observed labels:

$$
\hat{\theta}_{\text{MLE}}
= \arg\max_\theta \frac{1}{n}\sum_{i=1}^n \log Q_\theta(y_i \mid x_i)
= \arg\min_\theta \left(-\frac{1}{n}\sum_{i=1}^n \log Q_\theta(y_i \mid x_i)\right).
$$

Let $\hat{P}_{\text{data}}$ denote the empirical distribution of the training sample. Rewriting the average negative log-likelihood as an expectation over $\hat{P}_{\text{data}}$ gives

$$
\mathbb{E}_{(x, y) \sim \hat{P}_{\text{data}}}\!\left[-\log Q_\theta(y \mid x)\right]
= H\!\left(\hat{P}_{\text{data}}, Q_\theta\right)
= H\!\left(\hat{P}_{\text{data}}\right) + D_{\mathrm{KL}}\!\left(\hat{P}_{\text{data}} \,\|\, Q_\theta\right).
$$

Because the empirical data entropy $H(\hat{P}_{\text{data}})$ does not depend on the model parameters $\theta$, we obtain the central equivalence of supervised and self-supervised learning:

$$
\boxed{\arg\max_\theta \sum_{i=1}^n \log Q_\theta(y_i \mid x_i) \;=\; \arg\min_\theta H\!\left(\hat{P}_{\text{data}}, Q_\theta\right) \;=\; \arg\min_\theta D_{\mathrm{KL}}\!\left(\hat{P}_{\text{data}} \,\|\, Q_\theta\right).}
$$

Whether we are training a binary logistic regression classifier, a multi-class vision network with softmax outputs, or an autoregressive large language model predicting the next token across a vocabulary of $50,000$ subwords, **minimizing cross-entropy loss is mathematically identical to minimizing forward KL divergence from the empirical data distribution**.

## 8. Practical considerations: Numerical stability, calibration, and support mismatch

While the mathematical bridge between KL divergence and cross-entropy is exact, implementing these objectives in finite-precision arithmetic introduces important subtleties.

### Floating-point stability and the log-sum-exp trick

In multi-class classification, a network outputs unnormalized logits $z \in \mathbb{R}^K$ and converts them into probabilities via the softmax function:

$$
q_k = \frac{e^{z_k}}{\sum_{j=1}^K e^{z_j}}.
$$

Evaluating $e^{z_k}$ directly when $z_k = 1000$ causes floating-point overflow, while $z_k = -1000$ underflows to zero and produces $\log(0) = -\infty$. Subtracting $m = \max_j z_j$ leaves the probabilities unchanged while keeping every exponent bounded above by $1$:

$$
\log q_k = z_k - m - \log \sum_{j=1}^K e^{z_j - m}.
$$

### Overconfidence and label smoothing

When target labels are hard one-hot vectors ($y_k = 1$ for the true class and $0$ otherwise), minimizing $-\log q_k$ encourages the model to push the true logit $z_k$ toward $+\infty$ relative to all other logits. In deep networks, this drives extreme overconfidence and poor probability calibration.

**Label smoothing** replaces the hard target with a mixture between the one-hot vector and a uniform distribution over $K$ classes:

$$
y'_k = (1 - \varepsilon)y_k + \frac{\varepsilon}{K}, \qquad \varepsilon \in (0, 1).
$$

Minimizing $H(y', q)$ is equivalent to adding a reverse-KL penalty $D_{\mathrm{KL}}(u \,\|\, q)$ against the uniform distribution $u_k = 1/K$, preventing logits from diverging to infinity and stabilizing calibration.

![Cross-entropy loss and gradient magnitude across predicted probabilities alongside optimal logit margins under label smoothing.](/images/blog/information-theory-kl-divergence/cross-entropy-calibration.svg)

*Figure 4. Left: cross-entropy loss $-\ln q$ penalizes confident errors steeply while maintaining a clean linear gradient $|q - 1|$ with respect to the logit. Right: for a $K = 10$ classifier, hard targets ($\varepsilon = 0$) push the optimal logit gap $z_{\text{true}} - z_{\text{other}}$ to infinity, whereas label smoothing bounds the margin at a finite, well-calibrated value.*

### Support mismatch and the Wasserstein alternative

KL divergence requires **absolute continuity**: wherever $P(x) > 0$, we must also have $Q(x) > 0$. If $P$ and $Q$ are supported on disjoint low-dimensional manifolds—a common occurrence in early-stage generative modeling—then $D_{\mathrm{KL}}(P \,\|\, Q) = +\infty$ identically, providing zero useful gradient signal.

In such regimes, practitioners turn to smoothed divergences such as the symmetric **Jensen–Shannon divergence**

$$
D_{\mathrm{JS}}(P \,\|\, Q) = \frac{1}{2}D_{\mathrm{KL}}(P \,\|\, M) + \frac{1}{2}D_{\mathrm{KL}}(Q \,\|\, M), \qquad M = \frac{1}{2}(P + Q),
$$

or optimal transport metrics such as the **Wasserstein distance**, which measures the geometric cost of moving probability mass even when supports do not overlap.

## 9. From counting bits to training models

We began with three simple axioms asking how to quantify the surprise of an uncertain event:

$$
I(x) = -\log_b P(x).
$$

Taking expectations gave Shannon entropy $H(P)$; comparing a true distribution against an approximate model gave cross-entropy $H(P, Q)$ and KL divergence $D_{\mathrm{KL}}(P \,\|\, Q)$; applying the same divergence to joint versus product distributions yielded mutual information $I(X; Y)$.

The chain of reasoning connecting information theory to machine learning is direct:

1. Measure uncertainty in bits or nats through expected logarithmic surprise.
2. Quantify model mismatch as excess coding overhead via $D_{\mathrm{KL}}(P \,\|\, Q) = H(P, Q) - H(P)$.
3. Guarantee nonnegativity through convexity and Jensen's inequality.
4. Choose between mass-covering (forward KL) and mode-seeking (reverse KL) approximations intentionally.
5. Recognize cross-entropy training as maximum likelihood estimation projected onto empirical data.

Cross-entropy is not an arbitrary formula chosen because its derivatives happen to be convenient. It is the unique information-theoretic measure of how faithfully a probabilistic model compresses and explains the data it observes.