# 05. Spectral graph theory

[English](05_spectral_graph_theory.md) | [Русский](05_spectral_graph_theory.ru.md) | [Čeština](05_spectral_graph_theory.cs.md)

[Contents](README.md) | [← 04. The GCN layer as message passing](04_message_passing.md) | [06. Deriving the GCN formula →](06_gcn_derivation.md)

## Why this part

The word "convolution" in the name GCN comes from signal processing: a convolution is a filter that passes some frequencies and suppresses others. For an image or a sound it is clear what a frequency is. For a graph it is not: nodes have no "time" or "coordinate". Spectral graph theory gives a graph an analogue of frequencies through the eigenvectors of the **Laplacian**. Then a convolution can be defined as a filter in the frequency domain, and in part 06 the formula of the GCN layer is derived from this definition.

Needed from part 01: eigenvectors, the spectral theorem, functions of a matrix, the quadratic form. From part 02: $A$, $D$, components, bipartiteness.

## 1. A signal on a graph

A **signal on a graph** is a function $f:V\to\mathbb R$, that is, one number at each node. It is written as a column vector $f\in\mathbb R^N$. Each column of the feature matrix $X$ is a separate signal; an $X$ with $F$ columns is $F$ signals (**channels**) on one graph.

The main question: is the signal **smooth**? Smooth means that connected nodes have close values. If the graph is homophilous, the class labels are a smooth signal: neighbours usually have the same class. The labels, however, must be represented not by class numbers (a number is an arbitrary code, and the difference "class 5 minus class 2" is meaningless) but by **indicator signals**: for each class $k$ its own signal $y^{(k)}$, where $y^{(k)}_v=1$ if node $v$ belongs to class $k$, and 0 otherwise. These are the columns of the label matrix in one-hot encoding.

## 2. The graph Laplacian

### 2.1 Definition

```math
L=D-A.
```

For graph C1 (without self-loops):

```math
L=\begin{pmatrix}1&-1&0&0&0\\-1&3&-1&-1&0\\0&-1&1&0&0\\0&-1&0&1&0\\0&0&0&0&0\end{pmatrix}.
```

The diagonal holds the degrees, off the diagonal there is $-1$ in the positions of the edges. The row sums are zero.

### 2.2 What multiplication by $L$ does

```math
(Lf)_v=d_vf_v-\sum_{u\in\mathcal N(v)}f_u=\sum_{u\in\mathcal N(v)}(f_v-f_u).
```

This is the sum of the differences between a node and its neighbours. If the signal at a node coincides with all its neighbours, $(Lf)_v=0$.

**Analogy.** On a path $\dots,v-1,v,v+1,\dots$

```math
(Lf)_v=2f_v-f_{v-1}-f_{v+1}=-(f_{v+1}-2f_v+f_{v-1}),
```

and $f_{v+1}-2f_v+f_{v-1}$ is the finite-difference second derivative. The graph Laplacian is a generalization of (minus) the second derivative, that is, of the Laplace operator from physics. Hence the name.

## 3. The quadratic form: a measure of non-smoothness

```math
f^\top Lf=\sum_{\{u,v\}\in E}(f_u-f_v)^2 .
```

The sum runs over undirected edges (each once). Derivation: $f^\top Lf=\sum_vd_vf_v^2-\sum_{u,v}A_{vu}f_vf_u$; each edge enters the first sum as $f_u^2+f_v^2$, the second as $2f_uf_v$, together $(f_u-f_v)^2$.

Consequences:

- $f^\top Lf\ge0$ for every $f$: $L$ is positive semidefinite, all its eigenvalues are $\ge0$;
- the larger the value, the more strongly the signal changes between neighbours.

**Example on the path P4** ($0-1-2-3$, three edges):

| Signal | $f^\top Lf$ | Character |
|---|---|---|
| $(1,2,3,4)$ | $1+1+1=3$ | smooth growth |
| $(1,-1,1,-1)$ | $4+4+4=12$ | sign change on every edge |
| $(5,5,5,5)$ | $0$ | constant |

## 4. The spectrum of the Laplacian

$L$ is symmetric, so (part 01) $L=U\Lambda U^\top$ with real $0\le\lambda_1\le\lambda_2\le\dots\le\lambda_N$ and orthonormal eigenvectors $u_1,\dots,u_N$.

**Property 1.** $\lambda_1=0$, and the eigenvector is constant: $L\mathbf 1=D\mathbf 1-A\mathbf 1=d-d=0$.

**Property 2.** The number of zero eigenvalues equals the number of connected components. Why: $f^\top Lf=0$ exactly when $f_u=f_v$ on every edge, that is, $f$ is constant on each component. There are as many such independent vectors as there are components.

For C1 the spectrum of $L$ is $\{0, 0, 1, 1, 4\}$: two zeros – two components ($\{0,1,2,3\}$ and $\{4\}$).

## 5. Eigenvectors as frequencies

For an eigenvector $u_i$ of unit length

```math
\lambda_i=u_i^\top Lu_i=\sum_{\{u,v\}\in E}\big(u_i(u)-u_i(v)\big)^2 .
```

**An eigenvalue equals the non-smoothness of its eigenvector.** A small $\lambda$ means the vector changes smoothly over the graph (**low frequency**), a large one means it changes sharply (**high frequency**).

### 5.1 The path P4

| $k$ | $\lambda_k=2-2\cos\frac{\pi k}{4}$ | eigenvector (up to sign) | sign changes |
|---|---|---|---|
| 0 | 0 | $(0.5;\ 0.5;\ 0.5;\ 0.5)$ | 0 |
| 1 | 0.586 | $(0.653;\ 0.271;\ -0.271;\ -0.653)$ | 1 |
| 2 | 2 | $(0.5;\ -0.5;\ -0.5;\ 0.5)$ | 2 |
| 3 | 3.414 | $(0.271;\ -0.653;\ 0.653;\ -0.271)$ | 3 |

These are discrete cosines $\cos\frac{\pi k(v+1/2)}{4}$ of increasing frequency – like the harmonics of a string.

### 5.2 Connection to classical Fourier analysis

On a **cycle** of $N$ nodes, the eigenvectors of the Laplacian are the sines and cosines of $2\pi kv/N$, that is, exactly the basis of the discrete Fourier transform, with eigenvalues $2-2\cos(2\pi k/N)$. Classical Fourier analysis is a special case of spectral graph theory for the cycle graph. This is what justifies carrying the word "frequency" over to arbitrary graphs.

### 5.3 The Fiedler vector

The eigenvector $u_2$ (the smallest nonzero $\lambda$ of a connected graph) is called the **Fiedler vector**. Its signs split the graph into two "natural" parts: for P4 – $\{0,1\}$ and $\{2,3\}$. Spectral clustering is built on this.

## 6. The graph Fourier transform

The **forward transform** gives the coordinates of a signal in the eigenvector basis:

```math
\hat f=U^\top f,\qquad\hat f_i=u_i^\top f .
```

**The inverse:** $f=U\hat f=\sum_i\hat f_iu_i$.

$\hat f_i$ shows how much of the "frequency" $\lambda_i$ the signal contains. Since $U$ is orthogonal, energy is preserved: $\lVert\hat f\rVert=\lVert f\rVert$ (Parseval's identity).

**Example on P4** (the basis from table 5.1):

| Signal | $\hat f_0$ | $\hat f_1$ | $\hat f_2$ | $\hat f_3$ |
|---|---|---|---|---|
| $(1,2,3,4)$ | 5 | −2.23 | 0 | −0.16 |
| $(1,-1,1,-1)$ | 0 | 0.77 | 0 | 1.85 |

A smooth signal is concentrated on low frequencies, an alternating one on high frequencies. The energy check for the first: $25+4.97+0+0.03\approx30=1+4+9+16$.

## 7. Spectral filters

A **filter** is a function $g(\lambda)$ that says by how much to multiply each frequency:

```math
y=U g(\Lambda) U^\top f .
```

Three steps: the Fourier transform, multiplying $\hat f_i$ by $g(\lambda_i)$, the inverse transform. $g$ is called the **frequency response**.

| Filter | $g(\lambda)$ | Effect |
|---|---|---|
| low-pass | large for small $\lambda$, small for large ones | smooths |
| high-pass | the opposite | highlights sharp jumps |
| identity | $g\equiv1$ | changes nothing |

**Example.** An ideal low-pass filter on P4 that keeps the frequencies $k=0,1$: the signal $f=(1; -1; 3; 2)$, $\hat f=(2.5; -1.74; 0.5; 2.34)$, after the filter

```math
y=2.5 u_0-1.74 u_1=(0.12;\ 0.78;\ 1.72;\ 2.38).
```

The jumps have disappeared, smooth growth remains.

**Why a filter is called a convolution.** Classical signal processing has the **convolution theorem**: convolution in time equals the elementwise product in the frequency domain. A graph has no "shift" operation, so a convolution cannot be defined directly, but it can be defined through the frequency domain. The spectral convolution of a graph signal with a filter $g$ is by definition $U g(\Lambda) U^\top f$. Part 06 starts from this definition.

## 8. Normalized Laplacians

The ordinary $L$ depends on the scale of the degrees: a hub has large diagonal entries. This is why normalized variants are used.

| Laplacian | Formula | Properties |
|---|---|---|
| combinatorial | $L=D-A$ | spectrum in $[0,2d_{\max}]$ |
| symmetric normalized | $L_{\mathrm{sym}}=D^{-1/2}LD^{-1/2}=I-D^{-1/2}AD^{-1/2}$ | symmetric, spectrum in $[0,2]$ |
| random-walk | $L_{\mathrm{rw}}=D^{-1}L=I-D^{-1}A$ | not symmetric, the same spectrum as $L_{\mathrm{sym}}$ |

Properties of $L_{\mathrm{sym}}$:

- a quadratic form with normalized differences: $f^\top L_{\mathrm{sym}}f=\sum_{\{u,v\}\in E}\left(\dfrac{f_u}{\sqrt{d_u}}-\dfrac{f_v}{\sqrt{d_v}}\right)^2$;
- the eigenvalue 0 with eigenvector $D^{1/2}\mathbf 1$ (not constant, but proportional to $\sqrt{d_v}$);
- the eigenvalue 2 is present if and only if the graph has a bipartite component (with at least one edge).

For an isolated node $D^{-1/2}$ is not defined, and different authors use different conventions. So we take the example for the star component $\{0,1,2,3\}$ of graph C1: the spectrum of $L_{\mathrm{sym}}$ is $\{0, 1, 1, 2\}$. The 2 appears because the star is bipartite (part 02).

## 9. The Laplacian of the graph with self-loops – what GCN uses

Add self-loops: $\widetilde A=A+I$, $\widetilde D$. Then

```math
\widetilde L_{\mathrm{sym}}=I-\widetilde D^{-1/2}\widetilde A\widetilde D^{-1/2}=I-S .
```

**The matrix of the GCN layer is the identity minus the normalized Laplacian of the graph with self-loops.** $S$ and $\widetilde L_{\mathrm{sym}}$ have common eigenvectors, and their eigenvalues are related by $\mu=1-\widetilde\lambda$.

For C1 (all 5 nodes; the isolated node is no longer a problem):

| $\widetilde\lambda$ (frequency) | $\mu=1-\widetilde\lambda$ (eigenvalue of $S$) | eigenvector | meaning |
|---|---|---|---|
| 0 | 1 | $\propto(\sqrt2, 2, \sqrt2, \sqrt2, 0)$ | the "constant" signal of the star, weighted by $\sqrt{\widetilde d}$ |
| 0 | 1 | $(0,0,0,0,1)$ | the isolated node |
| 0.5 | 0.5 | the leaves differ, the centre is 0 | medium frequency |
| 0.5 | 0.5 | (a second one of the same kind) | medium frequency |
| 1.25 | −0.25 | $(0.37; -0.77; 0.37; 0.37; 0)$ | centre against leaves – the highest frequency |

Note: the largest frequency is now $1.25<2$. The self-loops destroyed bipartiteness, and the spectrum of $\widetilde L_{\mathrm{sym}}$ lies in $[0,2)$, while the spectrum of $S$ lies in $(-1,1]$. Why this matters will become clear in part 06.

A check from the stage 03 guide: $S\sqrt{\widetilde d}=\sqrt{\widetilde d}$, where the root is taken elementwise. For C1: $\sqrt{\widetilde d}=(1.414; 2; 1.414; 1.414; 1)$, and multiplication by $S$ does not change it.

## 10. The diffusion intuition

The heat equation on a graph: $\dfrac{df}{dt}=-Lf$. Each node "cools down" or "warms up" towards the mean of its neighbours. The solution:

```math
f(t)=e^{-tL}f(0)=U e^{-t\Lambda} U^\top f(0),
```

that is, a filter with response $g(\lambda)=e^{-t\lambda}$: high frequencies die out faster than low ones. As $t\to\infty$ only the frequencies $\lambda=0$ remain – the signal becomes constant on each component.

A GCN layer is one discrete step of a similar smoothing. If it is repeated many times, the same "equalization of temperature" results – this is oversmoothing (part 08).

## 11. Why this matters for machine learning

- **Smoothness of labels.** In a homophilous graph the indicator signals of the classes (section 1) are low-frequency. Low-pass filtering of the features brings them closer to the labels and suppresses noise.
- **Laplacian regularization.** Before GCN, semi-supervised learning on graphs often added a penalty $f^\top Lf$ for non-smooth predictions to the loss function (for several output channels – $\operatorname{tr}(F^\top LF)$, part 07).
- **Spectral clustering** uses the first eigenvectors of $L$ as node coordinates.
- **Positional encodings.** In graph transformers the eigenvectors of the Laplacian are used as "coordinates" of the nodes (part 08).

## 12. Connection to the project

The stage 03 notebook does not compute eigenvectors. Spectral properties are mentioned in the section "Why the normalization is symmetric" of the stage 03 guide: the formula $\widetilde L_{\mathrm{sym}}=I-S$, the quadratic form, the eigenvector $\sqrt{\widetilde d}$, the spectrum of $S$ in $[-1,1]$. The numbers in this part (the spectrum of C1, the examples on P4) were obtained by a separate calculation in NumPy and are easy to reproduce with the function `numpy.linalg.eigh`.

## Self-check questions

1. What is a signal on a graph? How many signals does the Cora feature matrix contain?
2. Why are the row sums of $L$ zero?
3. What is $f^\top Lf$ for $f=(0,1,0,0,0)$ on graph C1?
4. Why does the number of zero eigenvalues of $L$ equal the number of components?
5. What does a "high-frequency eigenvector" on a graph mean?
6. What is the graph Fourier transform and its inverse?
7. The signal $(1,2,3,4)$ on P4 after an ideal high-pass filter ($k=2,3$): what remains?
8. Why does $L_{\mathrm{sym}}$ of the star have the eigenvalue 2, while $\widetilde L_{\mathrm{sym}}$ of graph C1 does not?
9. How are the eigenvalues of $S$ and $\widetilde L_{\mathrm{sym}}$ related?
10. Why is the solution of the heat equation constant on components as $t\to\infty$?

## Answers

1. A function "node → number", a vector of length $N$. The Cora matrix contains 1433 signals.
2. $L\mathbf 1=d-A\mathbf 1=d-d=0$.
3. The signal is 1 at the centre and 0 at its three neighbours: $3\cdot(1-0)^2=3$.
4. $f^\top Lf=0$ if and only if $f$ is constant on each component; the dimension of the space of such vectors equals the number of components.
5. A vector whose values often change sign between neighbours; it has a large eigenvalue (large non-smoothness).
6. $\hat f=U^\top f$ – the coordinates in the basis of eigenvectors of the Laplacian; $f=U\hat f$.
7. $\hat f_2u_2+\hat f_3u_3=0\cdot u_2-0.16 u_3\approx(-0.04;\ 0.10;\ -0.10;\ 0.04)$ – small oscillations.
8. The star is bipartite; self-loops create "cycles of length 1", and the graph with self-loops is no longer bipartite.
9. $\mu=1-\widetilde\lambda$; the eigenvectors are common.
10. The factor $e^{-t\lambda}$ tends to zero for all $\lambda>0$; only the components with $\lambda=0$ remain, and these are vectors constant on the components.

## Sources

- F. R. K. Chung, *Spectral Graph Theory*, AMS, 1997 (the classic textbook; chapter 1 – the normalized Laplacian).
- D. I. Shuman et al., *The Emerging Field of Signal Processing on Graphs*, IEEE Signal Processing Magazine, 2013: <https://arxiv.org/abs/1211.0053>
- U. von Luxburg, *A Tutorial on Spectral Clustering*, 2007: <https://arxiv.org/abs/0711.0189>
- W. L. Hamilton, *Graph Representation Learning*, chapters 2 and 7: <https://www.cs.mcgill.ca/~wlh/grl_book/>
- The stage 03 guide of the gcn-core project, section "Why the normalization is symmetric".

---

[Contents](README.md) | [← 04. The GCN layer as message passing](04_message_passing.md) | [06. Deriving the GCN formula →](06_gcn_derivation.md)
