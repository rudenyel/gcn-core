# 02. A graph and its matrices

[English](02_graphs_and_matrices.md) | [Русский](02_graphs_and_matrices.ru.md) | [Čeština](02_graphs_and_matrices.cs.md)

[Contents](README.md) | [← 01. Linear algebra](01_linear_algebra.md) | [03. Neural network: the forward pass →](03_neural_network_forward.md)

## Why this part

GCN does not work with a "picture" of a graph but with its matrices. This part translates intuitive notions (neighbours, connectivity, distance) into the language of the matrices $A$, $D$, $\widetilde A$ and shows that powers of the adjacency matrix describe walks in the graph. From this, part 04 will obtain the receptive field of a layer, and part 05 the Laplacian.

Needed from part 01: the row-wise matrix product, diagonal matrices, the permutation matrix.

## 1. Graph

A **graph** $G=(V,E)$ is a set of **nodes** (vertices) $V$ and a set of **edges** (links) $E$ between them. The number of nodes is denoted $N=|V|$. Nodes are numbered $0,1,\dots,N-1$.

In Cora a node is a scientific paper and an edge is a citation of one paper by another. A citation is directed by its meaning, but in the Planetoid data every link is stored in both directions, and the graph is treated as undirected.

### 1.1 Kinds of graphs

| Kind | What it means | In the project |
|---|---|---|
| **undirected** | the link $u$–$v$ is symmetric | yes |
| **directed** | an edge $u\to v$ does not imply $v\to u$ | rejected by the layer contract |
| **weighted** | an edge has a numerical weight | not supported |
| **simple** | no self-loops and no repeated edges | yes |
| **self-loop** | an edge from a node to itself | removed from the input, then exactly one is added |
| **multi-edge** | several edges between the same pair | repeats are counted as one edge |

### 1.2 The running example: graph C1

$N=5$, edges $(0,1)$, $(1,2)$, $(1,3)$. Node 1 is the centre (a "hub") with three neighbours, nodes 0, 2, 3 are leaves, node 4 is isolated.

```
  0       2
   \     /
    \   /
      1        4
      |
      3
```

## 2. Neighbours and degree

The **neighbours** of a node $v$ are the set $\mathcal N(v)$ of nodes connected to it by an edge. The **degree** $d_v=|\mathcal N(v)|$ is the number of neighbours.

In C1: $\mathcal N(1)=\{0,2,3\}$, degrees $d=[1,3,1,1,0]$.

**Handshake lemma**: $\sum_vd_v=2\lvert E\rvert$, because each undirected edge contributes one to each of its two endpoints. In C1: $1+3+1+1+0=6=2\cdot3$.

An **isolated node** is a node of degree 0. It has no neighbours but does have its own features, and the GCN layer still transforms them.

## 3. Walks, distances, components

A **walk** of length $k$ is a sequence of nodes $v_0,v_1,\dots,v_k$ in which consecutive nodes are connected by edges; nodes may repeat. A **path** is a walk without repeated nodes. The **distance** $\mathrm{dist}(u,v)$ is the length of a shortest path.

The **$k$-neighbourhood** of a node $v$ is all nodes at distance at most $k$. In C1 the 1-neighbourhood of node 0 is $\{0,1\}$, the 2-neighbourhood is $\{0,1,2,3\}$.

A graph is **connected** if there is a path between any two nodes. The maximal connected parts of a graph are called **connected components**. C1 has two components: $\{0,1,2,3\}$ and $\{4\}$. An isolated node is a separate component of one node.

Information in GCN is passed only along edges, so nodes of different components never affect each other's outputs in the forward pass (check C6).

## 4. Adjacency matrix

The **adjacency matrix** $A\in\{0,1\}^{N\times N}$:

```math
A_{vu}=\begin{cases}1,&\text{if }u\text{ and }v\text{ are connected},\\0,&\text{otherwise.}\end{cases}
```

The convention of the project (and of PyG): **row is the receiver, column is the source**. Then row $v$ of the product $AX$ collects what arrives at $v$. For an undirected graph $A=A^\top$, and this convention does not affect the result, but for a directed graph it would.

For C1:

```math
A=\begin{pmatrix}0&1&0&0&0\\1&0&1&1&0\\0&1&0&0&0\\0&1&0&0&0\\0&0&0&0&0\end{pmatrix}.
```

Properties that are visible at once:

- symmetric (the graph is undirected);
- the diagonal is zero (no self-loops);
- the sum of row $v$ equals the degree $d_v$: $d=A\mathbf 1$, where $\mathbf 1$ is the all-ones vector;
- the row of an isolated node is entirely zero.

### 4.1 Degree matrix

$D=\mathrm{diag}(d_0,\dots,d_{N-1})$. For C1 $D=\mathrm{diag}(1,3,1,1,0)$. For an isolated node $d=0$, so $D^{-1/2}$ is not defined for it. This is one of the reasons why GCN adds self-loops first.

### 4.2 Matrix with self-connections

```math
\widetilde A=A+I,\qquad\widetilde d_v=\sum_u\widetilde A_{vu}=d_v+1,\qquad\widetilde D=\mathrm{diag}(\widetilde d).
```

For C1 $\widetilde d=[2,4,2,2,1]$. All degrees are at least 1, and $\widetilde D^{-1/2}$ is always defined.

An important convention: the "degree with a self-loop" here is the **row sum of the matrix**, and the one on the diagonal is counted once. In classical graph theory a self-loop sometimes adds 2 to the degree; GCN uses precisely the row sum.

## 5. Multiplication by $A$: a sum over neighbours

If $x$ is a column where $x_u$ is the number stored at node $u$ (a signal on the graph), then

```math
(Ax)_v=\sum_uA_{vu}x_u=\sum_{u\in\mathcal N(v)}x_u .
```

Multiplication by $A$ replaces the value at each node with the sum of the neighbours' values. **The value of the signal at the node itself is lost** – this is why GCN uses $\widetilde A=A+I$:

```math
(\widetilde Ax)_v=x_v+\sum_{u\in\mathcal N(v)}x_u .
```

For a feature matrix $X$ the same thing happens to every row as a whole: $(AX)_v=\sum_{u\in\mathcal N(v)}X_u$.

## 6. Powers of the adjacency matrix and walks

**Claim.** $(A^k)_{vu}$ equals the number of walks of length $k$ from $u$ to $v$.

Why: $(A^2)_{vu}=\sum_wA_{vw}A_{wu}$, and a term equals 1 exactly when there is a step $u\to w$ and a step $w\to v$. Then by induction.

For C1:

```math
A^2=\begin{pmatrix}1&0&1&1&0\\0&3&0&0&0\\1&0&1&1&0\\1&0&1&1&0\\0&0&0&0&0\end{pmatrix},\qquad (A^3)_{10}=3 .
```

How to read it:

- $(A^2)_{11}=3$: from node 1 one can return to it in two steps by three walks ($1\to0\to1$, $1\to2\to1$, $1\to3\to1$); the diagonal of $A^2$ holds the degrees;
- $(A^2)_{02}=1$: the walk $2\to1\to0$, the leaves "see" each other through the centre;
- $(A^2)_{01}=0$: there is no walk of length exactly 2 from 1 to 0 (graph C1 is bipartite, section 8);
- $(A^3)_{10}=3$: the walks $0\to1\to0\to1$, $0\to1\to2\to1$, $0\to1\to3\to1$.

**Corollary for neighbourhoods.** $(\widetilde A^k)_{vu}\ne0$ if and only if $\mathrm{dist}(u,v)\le k$: self-loops make it possible to "stay in place", and a walk of length exactly $k$ with self-loops replaces any path of length $\le k$. The same holds for $S^k$, because $S$ has the same pattern of nonzero entries as $\widetilde A$. Therefore $L$ GCN layers cover the $L$-neighbourhood of a node (part 04).

## 7. How a graph is stored in code

| Representation | What it stores | Memory |
|---|---|---|
| dense matrix $A$ | all $N^2$ cells | $O(N^2)$ |
| adjacency list | for each node – its neighbours | $O(N+\lvert E\rvert)$ |
| edge list `edge_index` | a $2\times E$ tensor of (source, receiver) pairs | $O(\lvert E\rvert)$ |
| sparse COO | coordinates and values of the nonzeros | $O(\mathrm{nnz})$ |

`edge_index` of graph C1:

```
[[0, 1, 1, 2, 1, 3],   # source
 [1, 0, 2, 1, 3, 1]]   # receiver
```

Six columns – two directions for each of the three links. Column $(u,v)$ corresponds to the entry $A_{vu}$. In Cora `edge_index` has 10,556 columns, that is, 5,278 undirected links. (The table in the Kipf and Welling paper lists 5,429 edges for Cora; at stage 01 the project relies on the data actually loaded.)

## 8. Bipartite graphs

A graph is **bipartite** if its nodes can be split into two groups so that every edge connects nodes from different groups. The component $\{0,1,2,3\}$ of graph C1 is bipartite: the groups are $\{1\}$ and $\{0,2,3\}$. A path is a bipartite graph too.

In a bipartite graph a walk between nodes of the same group always has even length, and between different groups odd length. This is why $A^2$ for C1 has zeros in the positions of the edges. In part 05 bipartiteness will show up in the spectrum: the normalized Laplacian of a bipartite component has an eigenvalue of exactly 2. The self-loops of $A+I$ destroy bipartiteness – and this is one of the reasons why the renormalization trick improves the spectrum (part 06).

## 9. Renumbering nodes and isomorphism

A node's number is only its position in the tensors, not a property of the paper. A renumbering is given by a permutation matrix $P$:

```math
A'=PAP^\top,\qquad X'=PX .
```

Two graphs are called **isomorphic** if one is obtained from the other by renumbering. Any reasonable graph model must give "the same" answers for isomorphic graphs up to the same renumbering (part 04, equivariance). The question of whether a model can **distinguish** non-isomorphic graphs is a question about its expressive power (part 08, the Weisfeiler–Leman test).

## 10. The Planetoid data in these terms

| Notation | Cora | CiteSeer | PubMed |
|---|---|---|---|
| $N$ (nodes) | 2,708 | 3,327 | 19,717 |
| $F$ (features) | 1,433 | 3,703 | 500 |
| classes | 7 | 6 | 3 |

The graph defines $A$, the features define $X\in\mathbb R^{N\times F}$, the labels are a vector of classes. These data are discussed in detail in the guides of stages 01–02.

## 11. Connection to the project

| Concept | Where it appears |
|---|---|
| `edge_index`, source/receiver | section 2.1 of the stage 03 guide, the graph contract |
| self-loops, repeats, symmetry | `canonical_edge_index`, check C7 |
| $\widetilde A$, $\widetilde d$ | `normalized_adjacency`, check C1 |
| components, isolated nodes | check C6, explicit $N$ |
| renumbering | check C8 |
| receptive field via $A^k$ | section 9.1 of the stage 01 guide |

## Self-check questions

1. How many columns does `edge_index` have for an undirected simple graph with 7 links?
2. Why is the number of nodes passed to the layer explicitly rather than computed as the largest index plus one?
3. What is the sum of row $v$ of the matrix $\widetilde A$?
4. What does $(A^2)_{02}=1$ mean in graph C1?
5. Which nodes are in the 2-neighbourhood of node 4 in graph C1?
6. Why is $(\widetilde A^2)_{01}\ne0$ even though $(A^2)_{01}=0$?
7. Why is $D^{-1/2}$ not defined for an isolated node, while $\widetilde D^{-1/2}$ is?
8. Is the triangle graph bipartite?
9. How do you write a renumbering of nodes for the adjacency matrix and for the feature matrix?

## Answers

1. 14 – two directions for each link.
2. Isolated nodes with the largest numbers do not appear in `edge_index` and would be lost (check C6).
3. $\widetilde d_v=d_v+1$.
4. There is exactly one walk of length 2 from node 2 to node 0 – through the centre 1.
5. Only node 4 itself: it has no neighbours.
6. $(\widetilde A^2)_{01}=\sum_w\widetilde A_{0w}\widetilde A_{w1}$ includes walks with a self-loop, for example $1\to1\to0$ and $1\to0\to0$.
7. $d=0$ gives a division by zero; after adding a self-loop $\widetilde d=1$.
8. No: it contains a cycle of odd length 3, and its nodes cannot be split into two groups.
9. $A'=PAP^\top$, $X'=PX$.

## Sources

- W. L. Hamilton, *Graph Representation Learning*, chapters 1–2 (free book): <https://www.cs.mcgill.ca/~wlh/grl_book/>
- M. Newman, *Networks*, Oxford University Press, the chapters on the matrix representation of graphs.
- T. N. Kipf, M. Welling, *Semi-Supervised Classification with Graph Convolutional Networks*, ICLR 2017, table 1: <https://arxiv.org/abs/1609.02907>
- The guides of stages 01–03 of the gcn-core project.

---

[Contents](README.md) | [← 01. Linear algebra](01_linear_algebra.md) | [03. Neural network: the forward pass →](03_neural_network_forward.md)
