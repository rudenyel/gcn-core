# 06. Deriving the GCN formula: from spectral convolution to $S$

[English](06_gcn_derivation.md) | [Русский](06_gcn_derivation.ru.md) | [Čeština](06_gcn_derivation.cs.md)

[Contents](README.md) | [← 05. Spectral graph theory](05_spectral_graph_theory.md) | [07. Task and training →](07_task_and_training.md)

## Why this part

Kipf and Welling did not make up the layer formula

```math
H^{(l+1)}=\sigma\!\left(\widetilde D^{-1/2}\widetilde A\widetilde D^{-1/2}H^{(l)}W^{(l)}\right)
```

"out of thin air". In section 2 of the paper it is obtained by a chain of simplifications of the spectral convolution from part 05. Each simplification solves a specific problem and pays for it with something. This part goes through the chain step by step and explains where the self-loops and the symmetric normalization in the formula come from, and why the spectrum of $S$ lies in $(-1,1]$.

Needed: functions of a matrix $p(M)=U p(\Lambda)U^\top$ (part 01), $A^k$ and neighbourhoods (part 02), the spectral filter $U g(\Lambda)U^\top$, $L_{\mathrm{sym}}$, $\widetilde L_{\mathrm{sym}}=I-S$ (part 05).

## 0. Map of the derivation

| Step | Filter formula | What it solves | What it costs |
|---|---|---|---|
| 1. Spectral convolution | $U g_\theta(\Lambda) U^\top x$ | the definition of convolution on a graph | expensive, not local, $N$ parameters |
| 2. Polynomial filter | $\sum_k\theta_kL^k x$ | no eigendecomposition, locality | a numerically inconvenient basis |
| 3. Chebyshev (ChebNet) | $\sum_k\theta_k'T_k(\bar L) x$ | stability, cost $O(K\lvert E\rvert)$ | $K+1$ parameters per filter |
| 4. $K=1$, $\lambda_{\max}\approx2$ | $\theta_0'x-\theta_1'D^{-1/2}AD^{-1/2}x$ | one step over the graph | narrow coverage, an approximation of $\lambda_{\max}$ |
| 5. Parameter tying | $\theta(I+D^{-1/2}AD^{-1/2})x$ | fewer parameters | the filter shape is fixed |
| 6. Renormalization trick | $\theta \widetilde D^{-1/2}\widetilde A\widetilde D^{-1/2}x$ | the graph operator does not amplify the norm, isolated nodes | a different operator, not an exact equality |
| 7. Many channels | $Z=SX\Theta$ | the matrix form of the layer | – |

## 1. Step 1. Spectral convolution

In part 05 the convolution of a signal $x\in\mathbb R^N$ with a filter was defined through the frequency domain:

```math
g_\theta\star x=U g_\theta(\Lambda) U^\top x,
```

where $L_{\mathrm{sym}}=I-D^{-1/2}AD^{-1/2}=U\Lambda U^\top$ (equation 3 in Kipf and Welling). In the most general version (Bruna et al., 2014) the filter is an arbitrary diagonal matrix $g_\theta=\mathrm{diag}(\theta_1,\dots,\theta_N)$: its own trainable factor for each frequency.

Problems:

1. **Cost.** The eigendecomposition of $L$ is needed – on the order of $N^3$ operations. Multiplication by the dense $U$ costs on the order of $N^2$ for each signal. For a graph with millions of nodes this is impossible.
2. **Non-locality.** An arbitrary set of factors over the frequencies gives an operator $U g_\theta U^\top$ that is in general dense: the output of a node depends on all nodes of the graph, not on its neighbourhood.
3. **Number of parameters.** $N$ parameters per filter – a lot, and it is easy to overfit.
4. **Tied to the graph.** Each graph has its own basis $U$; a filter given by numbers over the frequencies of one graph does not transfer to another.

## 2. Step 2. Polynomial filter

Restrict the filter to a polynomial of degree $K$ in the eigenvalue:

```math
g_\theta(\lambda)=\sum_{k=0}^{K}\theta_k\lambda^k .
```

By the rule for functions of a matrix (part 01):

```math
U g_\theta(\Lambda) U^\top=\sum_{k=0}^K\theta_k U\Lambda^kU^\top=\sum_{k=0}^K\theta_kL^k .
```

**Eigenvectors are no longer needed**: it is enough to multiply the signal by the sparse $L$ $K$ times.

**Locality.** The nonzero entries of $L$ are only where the nonzero entries of $A+I$ are, so $(L^k)_{vu}=0$ if $\mathrm{dist}(u,v)>k$ (part 02). A filter of degree $K$ mixes only nodes at distance $\le K$ – it is **$K$-local**, like a convolution kernel of size $K$ on an image.

There are $K+1$ **parameters** instead of $N$, and the filter is given as a function of $L$ rather than as numbers at specific frequencies.

A problem remains: the monomials $\lambda^k$ are a poor basis. For large $k$ the values of $\lambda^k$ grow quickly, and the graphs of $\lambda^k$ and $\lambda^{k+1}$ are almost identical in shape. Fitting the coefficients is numerically unstable.

## 3. Step 3. Chebyshev polynomials (ChebNet)

### 3.1 Chebyshev polynomials

They are defined recursively:

```math
T_0(x)=1,\qquad T_1(x)=x,\qquad T_k(x)=2x T_{k-1}(x)-T_{k-2}(x).
```

For example, $T_2(x)=2x^2-1$, $T_3(x)=4x^3-3x$. The main property: **on the interval $[-1,1]$ all $|T_k(x)|\le1$**, and $T_k(\cos t)=\cos kt$. This is a well-conditioned basis for approximating functions on $[-1,1]$.

| $x$ | −1 | −0.5 | 0 | 0.5 | 1 |
|---|---|---|---|---|---|
| $T_0$ | 1 | 1 | 1 | 1 | 1 |
| $T_1$ | −1 | −0.5 | 0 | 0.5 | 1 |
| $T_2$ | 1 | −0.5 | −1 | −0.5 | 1 |
| $T_3$ | −1 | 1 | 0 | −1 | 1 |

### 3.2 Rescaling the spectrum

The spectrum of $L_{\mathrm{sym}}$ lies in $[0,2]$, while Chebyshev is good on $[-1,1]$. Therefore one introduces

```math
\bar L=\frac{2}{\lambda_{\max}}L_{\mathrm{sym}}-I,
```

whose spectrum lies in $[-1,1]$. (Kipf and Welling denote this matrix $\tilde L$; here it is $\bar L$ so as not to confuse it with the graph with self-loops.)

### 3.3 The filter

```math
g_{\theta'}\star x\approx\sum_{k=0}^{K}\theta_k' T_k(\bar L) x .
```

These are equations 4–5 of the paper; the technique was proposed by Hammond et al. (2011) for wavelets on graphs, and Defferrard et al. (2016) built the convolutional network **ChebNet** on it.

The computation uses the same recursion directly on vectors: $\bar x_0=x$, $\bar x_1=\bar Lx$, $\bar x_k=2\bar L\bar x_{k-1}-\bar x_{k-2}$. Each step is one multiplication by a sparse matrix, in total on the order of $K\lvert E\rvert$ operations. The filter is $K$-local, has $K+1$ parameters, and the **shape** of the frequency response is learned.

## 4. Step 4. First order: $K=1$, $\lambda_{\max}\approx2$

Kipf and Welling make a radical simplification: they take $K=1$ and approximate $\lambda_{\max}\approx2$ (the upper bound of the spectrum of $L_{\mathrm{sym}}$). Then

```math
\bar L=L_{\mathrm{sym}}-I=-D^{-1/2}AD^{-1/2},\qquad T_0(\bar L)=I,\quad T_1(\bar L)=\bar L,
```

and

```math
g_{\theta'}\star x\approx\theta_0'x-\theta_1'D^{-1/2}AD^{-1/2}x
```

(equation 6). Read spatially: the value of the signal at the node itself with weight $\theta_0'$ plus the normalized sum of the neighbours with weight $-\theta_1'$. This filter is **linear in $\lambda$**, and it looks only at neighbours at distance 1.

**Why this is not too crude.**

- Wide coverage comes back through **depth**: $L$ layers of one step each cover the $L$-neighbourhood, and the nonlinearities between layers give more flexibility than a single polynomial of degree $L$.
- According to the authors' argument, restricting to one step reduces overfitting to the local structure in graphs with very uneven degrees (some nodes have a handful of neighbours, others hundreds).
- The approximation $\lambda_{\max}\approx2$ removes the need to compute it; the trainable parameters can compensate for the scale error.

## 5. Step 5. One parameter per filter

A further simplification: set $\theta=\theta_0'=-\theta_1'$. Then

```math
g_\theta\star x\approx\theta\left(I+D^{-1/2}AD^{-1/2}\right)x
```

(equation 7). One parameter instead of two: less overfitting and fewer operations.

**Frequency response.** Since $I+D^{-1/2}AD^{-1/2}=2I-L_{\mathrm{sym}}$, the filter in the spectral domain is

```math
g(\lambda)=\theta (2-\lambda),\qquad\lambda\in[0,2].
```

This is already a **low-pass filter**: the frequency $\lambda=0$ is multiplied by $2\theta$, the highest $\lambda=2$ by zero. But the shape of the response is now fixed; only the scale $\theta$ is learned.

## 6. Step 6. Renormalization trick

### 6.1 The problem

The eigenvalues of the operator $I+D^{-1/2}AD^{-1/2}$ lie in $[0,2]$. When it is applied repeatedly in a deep network, components with eigenvalue close to 2 are multiplied by $2^k$, and those close to 0 tend to zero. Values and gradients explode or vanish; training becomes numerically unstable.

On the star component of graph C1 the spectrum of this operator is $\{0,1,1,2\}$, and the spectral norm of its $k$-th power equals $2^k$:

| $k$ | 1 | 5 | 10 |
|---|---|---|---|
| norm of $(I+D^{-1/2}AD^{-1/2})^k$ | 2 | 32 | 1024 |
| norm of $S^k$ | 1 | 1 | 1 |

In addition, $D^{-1/2}$ is not defined for an isolated node.

### 6.2 The solution

Replace $I+D^{-1/2}AD^{-1/2}$ with

```math
\widetilde D^{-1/2}\widetilde A\widetilde D^{-1/2},\qquad\widetilde A=A+I,\quad\widetilde D_{vv}=\sum_u\widetilde A_{vu}.
```

That is, add the self-loop **before** normalization instead of adding $I$ afterwards. This is the **renormalization trick**.

Important: these are **different matrices**, not two ways of writing the same one. For leaf 0 of graph C1: in the old operator the diagonal is 1 and the weight of the link to the centre is $1/\sqrt{1\cdot3}\approx0.577$; in $S$ the diagonal is $1/2$ and the link weight is $1/\sqrt{2\cdot4}\approx0.354$.

### 6.3 Why it helps

$S=I-\widetilde L_{\mathrm{sym}}$, where $\widetilde L_{\mathrm{sym}}$ is the normalized Laplacian of the graph with self-loops. Its spectrum lies in $[0,2)$: the value 2 is possible only for a bipartite component, and a graph with self-loops is never bipartite (part 05). Consequently:

- the spectrum of $S$ lies in $(-1,1]$, the spectral radius equals 1, and repeated multiplication **by $S$ itself** does not blow up the values;
- for C1 the spectrum of $S$ is $\{1,1,0.5,0.5,-0.25\}$;
- all degrees are $\ge1$, and isolated nodes are handled without special cases ($S_{vv}=1$).

Wu et al. (2019, SGC) additionally showed that adding self-loops **shrinks** the largest eigenvalue of the normalized Laplacian. Therefore $S$ works as a "cleaner" low-pass filter: the negative part of the response becomes smaller in modulus.

### 6.4 What the renormalization trick does not guarantee

From $\lVert S\rVert_2=1$ it follows only that the **graph operator** does not amplify the norm. A trainable layer without bias also contains a weight matrix:

```math
\lVert S H W\rVert_F\le\lVert S\rVert_2 \lVert H\rVert_F \lVert W\rVert_2=\lVert H\rVert_F \lVert W\rVert_2 .
```

If $\lVert W\rVert_2>1$, the layer can amplify the signal, and in the backward pass the gradients; with small $\lVert W\rVert_2$ it can weaken them. So the correct formulation is: the renormalization trick removes a particular source of amplification **in the graph operator** and improves numerical stability, but it **does not guarantee** stable training of a deep GCN. Training deep models also depends on the weights, the nonlinearities and the optimization (part 08).

## 7. Step 7. Many channels and the full layer

The input is not one signal but $C$ channels: $X\in\mathbb R^{N\times C}$. We need $F$ output channels. Each pair (input channel $c$, output channel $f$) gets its own parameter $\theta_{cf}$, and the outputs are summed over the input channels:

```math
Z=S X \Theta,\qquad\Theta\in\mathbb R^{C\times F}
```

(equation 8), at a cost on the order of $\lvert E\rvert FC$. The matrix $\Theta$ is exactly the $W$ of the layer. Adding a nonlinearity and stacking layers, we obtain GCN:

```math
H^{(l+1)}=\sigma\!\left(S H^{(l)}W^{(l)}\right).
```

## 8. What we got in frequency terms

Denote by $\widetilde\lambda\in[0,2)$ the frequencies of the graph with self-loops (the eigenvalues of $\widetilde L_{\mathrm{sym}}$). The layer applies to each channel the filter

```math
g(\widetilde\lambda)=1-\widetilde\lambda
```

with a trainable scale $W_{cf}$.

| $\widetilde\lambda$ | 0 | 0.5 | 1 | 1.25 (max in C1) | $\to2$ |
|---|---|---|---|---|---|
| $g=1-\widetilde\lambda$ | 1 | 0.5 | 0 | −0.25 | $\to-1$ |

- the lowest frequencies pass unchanged;
- medium ones are weakened, $\widetilde\lambda=1$ is suppressed completely;
- high ones change sign, but their modulus is less than 1;
- after $k$ applications of $S$ (ignoring $W$ and the nonlinearities) the response is $(1-\widetilde\lambda)^k$: only frequencies near zero survive.

**The response is not monotone.** The modulus $\lvert1-\widetilde\lambda\rvert$ decreases to zero at $\widetilde\lambda=1$ and then grows again. Therefore one step of $S$ does not necessarily suppress every higher frequency more strongly than every lower one. If we compare the values of the response itself at two points, $g(1)=0$, while $g(1.25)=-0.25$: the frequency 1 would be suppressed completely, while the higher frequency 1.25 keeps a factor of $0.25$ in modulus. (These are points of the function $g$, not the spectrum of a particular graph: the frequencies of C1 are $0, 0, 0.5, 0.5, 1.25$, and the frequency 1 is not among them.) "Low-pass filter" here means that the neighbourhood of $\widetilde\lambda=0$ is preserved and all other frequencies are weakened, although not in order of increasing frequency.

**The main conclusion – with caveats.** In a single basic layer the **graph operator is fixed**: its response $1-\widetilde\lambda$ is not learned; what is learned is the channel mixing $W$. ChebNet, on the contrary, learns the shape of the filter ($K+1$ coefficients per pair of channels). But the whole network with ReLU and trainable $W$ is no longer described by a single fixed linear filter. The spectral description is exact for $S$ and for linear propagation $S^KX$ (this is how SGC is analysed, part 08); to the full GCN it can be carried over only as intuition. In this sense it is clear why GCN usually works well when the useful information is low-frequency (homophily), and worse when it is not (part 08).

## 9. The same result in spatial terms

Li, Han and Wu (2018) noticed that a GCN layer is a special case of **Laplacian smoothing**:

```math
y=(I-\gamma\widetilde L) x .
```

With $\gamma=1$ and $\widetilde L=\widetilde L_{\mathrm{rw}}=I-\widetilde D^{-1}\widetilde A$ one obtains the ordinary mean $\widetilde D^{-1}\widetilde Ax$; with $\widetilde L=\widetilde L_{\mathrm{sym}}$ – exactly $Sx$. In the second case the result is a **local weighted sum** of the values of the node and its neighbours with smoothing properties, but not a mean: the row sums of $S$ can differ from 1 (part 04, section 2.5). Symmetric normalization acquires an averaging interpretation after the change of variables $x_v'=x_v/\sqrt{\widetilde d_v}$: then $(Sx)_v/\sqrt{\widetilde d_v}=\sum_u\frac{\widetilde A_{vu}}{\widetilde d_v} x_u'$ – the ordinary mean of the rescaled values.

The two views meet: **an operator that preserves low frequencies is a local weighted sum with smoothing properties**. The spectral derivation explains why exactly these weights and why repetition leads to smoothing; the spatial one explains what concretely happens to each node (part 04).

## 10. What the derivation explains in practice

| Detail of the formula or behaviour | Explanation from the derivation |
|---|---|
| self-loops $A+I$ | renormalization trick: the graph operator does not amplify the norm, isolated nodes are handled without special cases |
| symmetric normalization | inherited from $L_{\mathrm{sym}}$ in the spectral convolution |
| one step over the graph per layer | $K=1$ |
| one matrix $W$ per layer | the tying $\theta_0'=-\theta_1'$ plus many channels |
| 2–3 layers are optimal | one possible reason: repeated application of $S$ smooths the features; optimization and overfitting also play a role |
| works well on homophilous graphs | the labels are low-frequency |
| linear complexity in the number of edges | a polynomial of a sparse matrix, without $U$ |

## 11. Honest caveats

- The derivation is a **motivation**, not a proof of optimality. The approximation $\lambda_{\max}\approx2$, the parameter tying and the replacement of the operator are engineering decisions. The final $S$ is not exactly equal to any of the intermediate filters.
- In appendix A the authors themselves propose a different motivation – through the Weisfeiler–Leman algorithm: a GCN layer can be viewed as a differentiable parameterized generalization of its step (part 08).
- The layer can also be understood purely spatially, without any spectral theory – as a special case of message passing (part 04). Many later models (GraphSAGE, GAT, GIN) were built exactly this way.

## 12. Connection to the project

The stage 03 notebook implements the result of steps 6–7: $Z=S(XW)+b$ with $S=\widetilde D^{-1/2}\widetilde A\widetilde D^{-1/2}$. The section "Why the normalization is symmetric" of the stage 03 guide briefly mentions steps 4–6 (the operator $I+D^{-1/2}AD^{-1/2}$, the spectrum $[0,2]$, the renormalization trick). Steps 1–3 are not covered in the guide – they are described only here. The numbers for C1 (the spectrum, the norms of the powers) were obtained by a separate calculation in NumPy.

## Self-check questions

1. Why is spectral convolution with an arbitrary $g_\theta$ unsuitable for large graphs? Name four reasons.
2. How does a polynomial filter get rid of the eigendecomposition?
3. Why is the filter $\sum_{k\le K}\theta_kL^k$ $K$-local?
4. Why move from monomials to Chebyshev polynomials, and why rescale the spectrum?
5. Derive the formula of step 4 from step 3 with $K=1$, $\lambda_{\max}=2$.
6. What is the frequency response of the operator $I+D^{-1/2}AD^{-1/2}$, and why is its repeated application unstable?
7. What is the renormalization trick? Is it the same as $I+D^{-1/2}AD^{-1/2}$?
8. Why can the spectrum of $S$ not contain $-1$?
9. What is learned in GCN and what is fixed, in frequency terms?
10. What does a GCN layer look like in terms of Laplacian smoothing?
11. Why is the derivation called a motivation rather than a proof?
12. Does the renormalization trick guarantee stable training of a deep GCN?

## Answers

1. An eigendecomposition on the order of $N^3$; multiplication by the dense $U$ on the order of $N^2$; non-locality; $N$ parameters and being tied to the basis of a particular graph.
2. $U p(\Lambda) U^\top=p(L)$, and $p(L)x$ is computed by repeated multiplications by the sparse $L$.
3. $L^k$ has nonzero entries only for pairs at distance $\le k$.
4. Monomials are numerically ill-conditioned; Chebyshev polynomials are bounded in modulus by one on $[-1,1]$, so the spectrum is mapped into $[-1,1]$.
5. $\bar L=L_{\mathrm{sym}}-I=-D^{-1/2}AD^{-1/2}$; $\theta_0'T_0(\bar L)x+\theta_1'T_1(\bar L)x=\theta_0'x-\theta_1'D^{-1/2}AD^{-1/2}x$.
6. $g(\lambda)=\theta(2-\lambda)$ on $[0,2]$; eigenvalues up to 2 give growth $2^k$, values near 0 give decay.
7. Adding self-loops before normalization: $\widetilde D^{-1/2}(A+I)\widetilde D^{-1/2}$. It is a different matrix with different entries and spectrum $(-1,1]$.
8. $-1$ for $S$ corresponds to $\widetilde\lambda=2$ for $\widetilde L_{\mathrm{sym}}$, and that is possible only for a bipartite component; a graph with self-loops is not bipartite.
9. In a single layer the graph operator with response $1-\widetilde\lambda$ is fixed; the channel-mixing coefficients $W$ are learned. The whole network with ReLU does not reduce to a single fixed linear filter.
10. $y=(I-\gamma\widetilde L_{\mathrm{sym}})x$ with $\gamma=1$, that is, $Sx$.
11. The intermediate approximations and the final replacement of the operator are not derived rigorously; they are justified by convenience, stability and experiments.
12. No. It guarantees only that the graph operator $S$ does not amplify the norm. The layer $SHW$ can amplify the signal and the gradients when $\lVert W\rVert_2>1$; the stability of a deep network also depends on the weights, the nonlinearities and the optimization.

## Sources

- T. N. Kipf, M. Welling, *Semi-Supervised Classification with Graph Convolutional Networks*, ICLR 2017, section 2 and appendices A–B: <https://arxiv.org/abs/1609.02907>
- J. Bruna, W. Zaremba, A. Szlam, Y. LeCun, *Spectral Networks and Locally Connected Networks on Graphs*, ICLR 2014: <https://arxiv.org/abs/1312.6203>
- D. K. Hammond, P. Vandergheynst, R. Gribonval, *Wavelets on Graphs via Spectral Graph Theory*, Applied and Computational Harmonic Analysis, 2011: <https://arxiv.org/abs/0912.3848>
- M. Defferrard, X. Bresson, P. Vandergheynst, *Convolutional Neural Networks on Graphs with Fast Localized Spectral Filtering* (ChebNet), NeurIPS 2016: <https://arxiv.org/abs/1606.09375>
- F. Wu et al., *Simplifying Graph Convolutional Networks* (SGC), ICML 2019: <https://arxiv.org/abs/1902.07153>
- Q. Li, Z. Han, X.-M. Wu, *Deeper Insights into Graph Convolutional Networks for Semi-Supervised Learning*, AAAI 2018: <https://arxiv.org/abs/1801.07606>

---

[Contents](README.md) | [← 05. Spectral graph theory](05_spectral_graph_theory.md) | [07. Task and training →](07_task_and_training.md)
