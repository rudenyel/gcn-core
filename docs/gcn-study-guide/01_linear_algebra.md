# 01. Linear algebra for GCN

[English](01_linear_algebra.md) | [Русский](01_linear_algebra.ru.md) | [Čeština](01_linear_algebra.cs.md)

[Contents](README.md) | [02. A graph and its matrices →](02_graphs_and_matrices.md)

## Course map

The theoretical foundations of GCN are split into eight parts. Each part relies only on the previous ones.

| No. | Topic | What it covers |
|---|---|---|
| 01 | Linear algebra | matrices, eigenvectors, spectral decomposition |
| 02 | [A graph and its matrices](02_graphs_and_matrices.md) | adjacency, degrees, paths, components, `edge_index` |
| 03 | [Neural network: the forward pass](03_neural_network_forward.md) | linear layer, bias, ReLU, MLP, initialization |
| 04 | [The GCN layer as message passing](04_message_passing.md) | neighbour aggregation, normalization, receptive field, equivariance |
| 05 | [Spectral graph theory](05_spectral_graph_theory.md) | Laplacian, graph frequencies, graph Fourier transform, filters |
| 06 | [Deriving the GCN formula](06_gcn_derivation.md) | from spectral convolution through Chebyshev polynomials to $S=\widetilde D^{-1/2}\widetilde A\widetilde D^{-1/2}$ |
| 07 | [Task and training](07_task_and_training.md) | semi-supervised classification, softmax, cross-entropy, regularization |
| 08 | [Properties and limitations of GCN](08_properties_and_limits.md) | oversmoothing, heterophily, the Weisfeiler–Leman test, related models |
| AA | [Appendix: a history of GCN](AA_gcn_history.md) | methods before GCN, the key optimization, a walkthrough of the Kipf and Welling (2017) paper |
| AB | [Appendix: GCN on the example graph](AB_gcn_on_example.md) | layer diagram, graph C1, matrices $A$, $D$, $S$, a step-by-step layer computation on concrete numbers |

All parts use one running example – graph C1 from the stage 03 notebook: five nodes, edges $(0,1)$, $(1,2)$, $(1,3)$, node 4 is isolated.

## Why this part

A GCN layer is a single matrix expression $Z = S X W$. To understand what it does, you need to be able to read a matrix product "row by row". To understand **where** it comes from (part 06) and why deep GCNs smooth the features (part 08), you need eigenvectors and the spectral decomposition of a symmetric matrix. This part collects only the minimum of linear algebra that is actually used later.

## 1. Vectors and matrices: conventions

A **vector** is an ordered collection of numbers. A **matrix** is a rectangular table of numbers; the notation $M \in \mathbb{R}^{m\times n}$ means $m$ rows and $n$ columns, $M_{ij}$ is the entry in row $i$ and column $j$.

Graph neural networks use the convention: **a row is an object (node), a column is a feature**. The feature matrix $X \in \mathbb{R}^{N\times F}$ has $N$ rows (nodes) and $F$ columns (features). Row $X_v$ describes node $v$. For Cora $N=2708$, $F=1433$.

Row vectors and column vectors are different: if $x$ is a column of length $n$, then $x^\top$ is a row. In formulas where a vector is multiplied by a matrix on the right ($x W$), $x$ is a row.

## 2. Matrix product

### 2.1 Definition

If $A\in\mathbb{R}^{m\times n}$ and $B\in\mathbb{R}^{n\times p}$, then $C=AB\in\mathbb{R}^{m\times p}$ and

```math
C_{ij}=\sum_{k=1}^{n}A_{ik}B_{kj}.
```

The inner dimensions must match ($n$), the outer ones give the size of the result ($m\times p$). Checking dimensions is the fastest way to find an error in a formula: $(N\times F_{\mathrm{in}})\cdot(F_{\mathrm{in}}\times F_{\mathrm{out}}) = N\times F_{\mathrm{out}}$.

### 2.2 Three ways to read a product

1. **Entry by entry**: $C_{ij}$ is the dot product of row $i$ of matrix $A$ and column $j$ of matrix $B$.
2. **By rows**: row $i$ of the result is a linear combination of the **rows** of $B$ with coefficients from row $i$ of matrix $A$:
   ```math
   C_i=\sum_k A_{ik} B_k .
   ```
3. **By columns**: column $j$ of the result is a linear combination of the **columns** of $A$ with coefficients from column $j$ of matrix $B$.

For GCN the second way is the important one. In the expression $SH$, row $v$ of the result equals $\sum_u S_{vu} H_u$: node $v$ collects the rows of other nodes with weights $S_{vu}$. If $S_{vu}=0$, node $u$ does not take part. All of the "graph nature" of the layer lies in which $S_{vu}$ are nonzero.

In the expression $XW$, the third way is at work: each column of $W$ defines one linear combination of the input features, and it is applied to every row (node) in the same way.

### 2.3 Example

```math
\begin{pmatrix}1&2\\0&1\end{pmatrix}\begin{pmatrix}3&0\\1&4\end{pmatrix}=\begin{pmatrix}1\cdot3+2\cdot1 & 1\cdot0+2\cdot4\\ 0\cdot3+1\cdot1 & 0\cdot0+1\cdot4\end{pmatrix}=\begin{pmatrix}5&8\\1&4\end{pmatrix}.
```

By rows: the first row of the result $=1\cdot(3,0)+2\cdot(1,4)=(5,8)$.

### 2.4 Properties

- **Associativity**: $(AB)C=A(BC)$. Therefore $(SX)W=S(XW)$ is one and the same matrix. The order of evaluation affects only the cost (section 10).
- **Non-commutativity**: in general $AB\ne BA$, and often one of the products is not even defined because of the dimensions.
- **Distributivity**: $A(B+C)=AB+AC$.

## 3. Transposition and symmetric matrices

**Transposition** swaps rows and columns: $(M^\top)_{ij}=M_{ji}$. The rule for a product:

```math
(AB)^\top=B^\top A^\top
```

(the order is reversed). It appears constantly in gradient formulas, for example $\partial L/\partial W=(SX)^\top R$ from the stage 03 guide.

A matrix is **symmetric** if $M=M^\top$, that is, $M_{ij}=M_{ji}$. The adjacency matrix of an undirected graph is symmetric; so is the normalized matrix $S$ of the GCN layer. Symmetry is not decoration: it is exactly what guarantees good spectral properties (section 6).

## 4. Special matrices

### 4.1 Identity matrix

$I$ is a square matrix with ones on the diagonal and zeros elsewhere. $IM=MI=M$. In GCN, $\widetilde A=A+I$ gives every node a connection to itself.

### 4.2 Diagonal matrix

$D=\mathrm{diag}(d_1,\dots,d_n)$ has nonzero entries only on the diagonal. Multiplying by it is very simple:

- **on the left**, $DM$ multiplies row $i$ of matrix $M$ by $d_i$;
- **on the right**, $MD$ multiplies column $j$ by $d_j$.

A power of a diagonal matrix is computed entrywise: $D^{k}=\mathrm{diag}(d_1^{k},\dots,d_n^{k})$, including $D^{-1/2}=\mathrm{diag}(1/\sqrt{d_1},\dots,1/\sqrt{d_n})$ (if all $d_i>0$).

This immediately gives the formula for an entry of the normalized matrix:

```math
\left(D^{-1/2}AD^{-1/2}\right)_{ij}=\frac{1}{\sqrt{d_i}} A_{ij} \frac{1}{\sqrt{d_j}}.
```

The left factor scales row $i$, the right one scales column $j$. This is exactly $S_{vu}=\widetilde A_{vu}/\sqrt{\widetilde d_v\widetilde d_u}$ from the stage 03 notebook.

### 4.3 Permutation matrix

A **permutation matrix** $P$ is obtained from $I$ by permuting rows. Every row and every column contains exactly one 1. Properties:

- $PX$ permutes the rows of $X$;
- $P^\top P=PP^\top=I$, that is, $P^{-1}=P^\top$;
- $PMP^\top$ permutes both the rows and the columns of $M$ by the same permutation.

The last one is the mathematical notation for renumbering the nodes of a graph: $A'=PAP^\top$. Check C8 (permutation equivariance, part 04) is built on it.

## 5. Eigenvectors and eigenvalues

### 5.1 Definition

A nonzero vector $u$ is called an **eigenvector** of a square matrix $M$ if

```math
Mu=\lambda u
```

for some number $\lambda$, which is called an **eigenvalue**. Meaning: the matrix acts on this direction as a simple stretch (or a compression, or a reflection when $\lambda<0$) without rotating it.

The set of all eigenvalues is called the **spectrum** of the matrix. This is where the word "spectral" in all the following parts comes from.

### 5.2 Example

```math
M=\begin{pmatrix}2&1\\1&2\end{pmatrix}.
```

- $u_1=\tfrac{1}{\sqrt2}(1,1)^\top$: $Mu_1=\tfrac{1}{\sqrt2}(3,3)^\top=3u_1$, so $\lambda_1=3$.
- $u_2=\tfrac{1}{\sqrt2}(1,-1)^\top$: $Mu_2=\tfrac{1}{\sqrt2}(1,-1)^\top=1\cdot u_2$, so $\lambda_2=1$.

The direction "both are equal" is amplified 3 times, the direction "they are opposite" is preserved. For a graph of two connected nodes with adjacency matrix $A=\begin{pmatrix}0&1\\1&0\end{pmatrix}$ this is $M=A+2I$: the value at the node itself with weight 2 plus the value of the neighbour. (For comparison, $A+I=\begin{pmatrix}1&1\\1&1\end{pmatrix}$ has eigenvalues 2 and 0.) An agreeing signal is amplified more than a disagreeing one. This is the first hint that graph operations work as a filter that smooths the signal.

Eigenvalues are found from the equation $\det(M-\lambda I)=0$ (the characteristic polynomial); for matrices larger than $3\times3$ they are computed numerically (`numpy.linalg.eigh`, `torch.linalg.eigh`).

## 6. The spectral theorem for symmetric matrices

This is the main theorem of the whole part.

> If $M$ is a real symmetric $n\times n$ matrix, then
> 1. all its eigenvalues are real;
> 2. one can choose $n$ eigenvectors $u_1,\dots,u_n$ that are pairwise orthogonal and have unit length (an orthonormal basis);
> 3. $M=U\Lambda U^\top$, where the columns of $U$ are these vectors and $\Lambda=\mathrm{diag}(\lambda_1,\dots,\lambda_n)$.

The matrix $U$ is **orthogonal**: $U^\top U=UU^\top=I$. The notation $M=U\Lambda U^\top$ is called the **spectral decomposition**. An equivalent form:

```math
M=\sum_{i=1}^{n}\lambda_i u_iu_i^\top .
```

### 6.1 How to read it

Any vector $x$ can be expanded in the eigenvectors:

```math
x=\sum_i c_i u_i,\qquad c=U^\top x\quad(c_i=u_i^\top x).
```

Then the action of the matrix is simply multiplying each coordinate by its own eigenvalue:

```math
Mx=\sum_i \lambda_i c_i u_i .
```

Three steps: **move to the eigenvector basis** ($U^\top x$), **multiply the coordinates by $\lambda_i$** ($\Lambda$), **go back** ($U$). In part 05 the first step will be named the "graph Fourier transform", and in part 06 the whole convolution on a graph will be defined exactly this way.

## 7. Functions of a matrix

From $M=U\Lambda U^\top$ and $U^\top U=I$ it follows that

```math
M^2=U\Lambda U^\top U\Lambda U^\top=U\Lambda^2U^\top,\qquad M^k=U\Lambda^kU^\top .
```

Hence, for any polynomial $p(t)=\theta_0+\theta_1t+\dots+\theta_Kt^K$

```math
p(M)=\theta_0I+\theta_1M+\dots+\theta_KM^K=U p(\Lambda) U^\top,
```

where $p(\Lambda)=\mathrm{diag}(p(\lambda_1),\dots,p(\lambda_n))$. **A polynomial of a matrix acts on each eigendirection as the same polynomial of the eigenvalue.** This is the key to part 06: a polynomial filter can be applied without computing the eigenvectors; it is enough to multiply by $M$ several times.

### 7.1 Matrix powers and the dominant direction

The example from 5.2: $x=(1,0)^\top=\tfrac{1}{\sqrt2}(u_1+u_2)$. Then

```math
M^kx=\tfrac{1}{\sqrt2}\left(3^ku_1+1^ku_2\right)=\tfrac12\left(3^k+1,\;3^k-1\right)^\top .
```

For $k=1$: $(2,1)$; for $k=5$: $(122,121)$. As $k$ grows, the vector points more and more along $u_1$, the direction with the largest $|\lambda|$, and its length grows like $3^k$. Two conclusions that will be needed later:

- if the largest $|\lambda|$ is greater than 1 and the vector has a nonzero component along the corresponding eigendirection, repeated multiplication blows the vector up; if all $|\lambda|<1$, it damps it (part 06: why the renormalization trick is needed);
- if $\lambda=1$ is the only eigenvalue of largest modulus, repeated multiplication reduces the vector to a single direction (part 08: oversmoothing). If instead the only dominant value is $-1$, the component along it does not decay but changes sign at every step: the vector alternates rather than converges.

## 8. Quadratic form and positive semidefiniteness

For a symmetric $M$ and a vector $x$, the number

```math
x^\top Mx=\sum_{i,j}M_{ij}x_ix_j
```

is called a **quadratic form**. In the spectral basis it looks simple: $x^\top Mx=\sum_i\lambda_ic_i^2$.

A matrix is **positive semidefinite** (PSD) if $x^\top Mx\ge0$ for every $x$. For a symmetric matrix this is equivalent to all $\lambda_i\ge0$. The graph Laplacian (part 05) is a PSD matrix, and its quadratic form measures how strongly a signal changes between neighbours.

The **Rayleigh quotient** $\dfrac{x^\top Mx}{x^\top x}$ always lies between the smallest and the largest eigenvalues; the minimum is attained at the eigenvector with $\lambda_{\min}$, the maximum at the one with $\lambda_{\max}$. In part 05 this gives an interpretation: the eigenvectors of the Laplacian with small $\lambda$ are the "smoothest" signals on the graph.

## 9. Norm and spectral radius

The **length** (Euclidean norm) of a vector: $\lVert x\rVert=\sqrt{\sum_ix_i^2}$. For a symmetric $M$

```math
\lVert Mx\rVert\le\rho(M) \lVert x\rVert,\qquad\rho(M)=\max_i|\lambda_i|,
```

where $\rho(M)$ is the **spectral radius**. If the spectrum lies in $[-1,1]$, multiplying by $M$ never increases the length of a vector. The spectrum of the matrix $S$ of the GCN layer lies in $(-1,1]$ (part 06), so applying $S$ many times does not make the values explode.

## 10. Sparse matrices

A matrix is **sparse** if almost all of its entries are zero. **nnz** (number of non-zeros) is the number of nonzero entries. For graph C1, the $5\times5$ matrix $S$ has 11 nonzero entries out of 25; for Cora it would be $13264$ out of $\approx7.3$ million.

The **COO** (coordinate) format stores only "row, column, value" triples. The product of a sparse $S$ and a dense $H\in\mathbb{R}^{N\times F}$ takes on the order of $\mathrm{nnz}(S)\cdot F$ operations instead of $N^2F$ for a dense one. This is exactly why GCN scales linearly in the number of edges.

The cost of choosing the order $(SX)W$ or $S(XW)$: the dense $XW$ costs $\sim NF_{\mathrm{in}}F_{\mathrm{out}}$, the sparse multiplication costs $\sim\mathrm{nnz}(S)\cdot(\text{number of columns})$. If $F_{\mathrm{out}}<F_{\mathrm{in}}$, it is cheaper to compute $XW$ first: fewer columns are propagated over the graph.

## 11. Connection to the project

| Concept | Where it appears in the stage 03 notebook |
|---|---|
| row-wise reading of $SH$ | the hand-computed row $z_1=\tfrac14h_1+\tfrac1{\sqrt8}(h_0+h_2+h_3)$ in C1 |
| associativity | the implementation computes $S(XW)$, the paper's formula is written as $(SX)W$ |
| diagonal normalization | $S_{vu}=\widetilde A_{vu}/\sqrt{\widetilde d_v\widetilde d_u}$ |
| transposition | `lin.weight` in PyG stores $W^\top$; gradients in C3 |
| permutation matrix | C8: $S'=PSP^\top$, $Z'=PZ$ |
| sparsity, COO | `torch.sparse_coo_tensor`, `torch.sparse.mm`, nnz 11 |

## Self-check questions

1. What is the size of $S(XW)$ if $S$ is $5\times5$, $X$ is $5\times3$, $W$ is $3\times2$?
2. Row 1 of the matrix $S$ of graph C1 is $(0.354;\ 0.25;\ 0.354;\ 0.354;\ 0)$. Which rows of $H$ take part in row 1 of the product $SH$, and with which weights?
3. What is $(XW)^\top$ in terms of $X^\top$ and $W^\top$?
4. What does multiplying a matrix by a diagonal matrix on the left and on the right do?
5. Why can one speak of "coordinates in the eigenvector basis" for a symmetric matrix without losing information?
6. A matrix has eigenvalues $1$, $0.5$, $-0.25$. What happens to the components of a vector along the corresponding directions after 10 multiplications?
7. How do you compute $p(M)=2I-3M+M^2$ if the spectral decomposition of $M$ is known?
8. Why is the quadratic form of a PSD matrix nonnegative?
9. Roughly how many operations does $SH$ take for a sparse $S$ with nnz $=13264$ and $H$ of width 16?

## Answers

1. $5\times2$: $XW$ has size $5\times2$, and multiplying by a $5\times5$ matrix preserves it.
2. Rows $H_0$, $H_2$, $H_3$ with weight $1/\sqrt8\approx0.354$ and $H_1$ with weight $1/4$; $H_4$ does not take part.
3. $(XW)^\top=W^\top X^\top$.
4. On the left it scales the rows, on the right it scales the columns.
5. By the spectral theorem the eigenvectors form an orthonormal basis: $c=U^\top x$ and $x=Uc$ map a vector there and back uniquely.
6. The component with $\lambda=1$ is preserved, the one with $0.5$ shrinks by a factor of $2^{10}\approx1000$, the one with $-0.25$ shrinks by a factor of about $10^6$ (and its sign alternates at every step).
7. $p(M)=U \mathrm{diag}(2-3\lambda_i+\lambda_i^2) U^\top$.
8. $x^\top Mx=\sum_i\lambda_ic_i^2$, and all $\lambda_i\ge0$ and $c_i^2\ge0$.
9. On the order of $13264\cdot16\approx2.1\cdot10^5$ multiply-adds.

## Sources

- G. Strang, *Introduction to Linear Algebra* and the MIT 18.06 course: <https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/>
- 3Blue1Brown, *Essence of Linear Algebra* (visual videos about matrices and eigenvectors): <https://www.3blue1brown.com/topics/linear-algebra>
- I. Goodfellow, Y. Bengio, A. Courville, *Deep Learning*, chapter 2: <https://www.deeplearningbook.org/contents/linear_algebra.html>

---

[Contents](README.md) | [02. A graph and its matrices →](02_graphs_and_matrices.md)
