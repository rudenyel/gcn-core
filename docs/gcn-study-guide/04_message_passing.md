# 04. The GCN layer as message passing

[English](04_message_passing.md) | [Русский](04_message_passing.ru.md) | [Čeština](04_message_passing.cs.md)

[Contents](README.md) | [← 03. Neural network: the forward pass](03_neural_network_forward.md) | [05. Spectral graph theory →](05_spectral_graph_theory.md)

## Why this part

A GCN layer can be viewed in two ways. The **spatial** view: each node collects the features of its neighbours and of itself, weights them and transforms them with a shared matrix $W$. The **spectral** view: the layer is a filter that suppresses the "high frequencies" of a signal on the graph. This part covers the first view – it is intuitive and corresponds directly to the code. The second is covered in parts 05–06, and at the end the two will meet.

Needed: the row-wise reading of the product $SH$ (part 01), $\widetilde A$, degrees, $A^k$ (part 02), $XW$, bias, ReLU (part 03).

## 1. The idea: a node is similar to its neighbours

Papers that cite each other usually belong to the same topic. This property is called **homophily** (in detail in part 07). If it holds, it is useful to describe a node not only by its own features but also by the features of its neighbourhood: for a paper with a poor set of words, its neighbours can "hint" at the topic.

Hence the basic operation of a graph neural network – **aggregation**: the new representation of a node is assembled from the representations of its neighbours and of itself.

## 2. Aggregation step by step

Let $H=XW$ be the features after the linear transformation (row $h_u$ for node $u$). For clarity, take only the first column of $H$ from the stage 03 notebook:

```math
h_{\cdot,1}=(-1.2983;\ 1.8983;\ 1.1499;\ -1.4028;\ 0.4107).
```

### 2.1 Attempt 1: the sum of neighbours $AH$

$(AH)_v=\sum_{u\in\mathcal N(v)}h_u$. Two problems:

- the node's own features are lost, and an isolated node gets zero;
- the scale depends on the number of neighbours: a node with 168 neighbours gets a sum of 168 terms, a node with one neighbour a sum of one.

### 2.2 Attempt 2: the sum including itself $\widetilde AH$

$\widetilde A=A+I$ brings back the node's own features (the self-loop is added deliberately, one per node). The scale problem remains.

### 2.3 Attempt 3: the mean $\widetilde D^{-1}\widetilde AH$

Dividing a row by $\widetilde d_v$ gives the ordinary mean over the node and its neighbours; the row sums of the operator equal 1. This is **row normalization**.

### 2.4 The GCN variant: symmetric normalization

```math
S=\widetilde D^{-1/2}\widetilde A\widetilde D^{-1/2},\qquad S_{vu}=\frac{\widetilde A_{vu}}{\sqrt{\widetilde d_v\widetilde d_u}}.
```

A message from $u$ is divided by $\sqrt{\widetilde d_u}$ when sent and by $\sqrt{\widetilde d_v}$ when received.

### 2.5 Comparison on graph C1

Degrees $\widetilde d=[2,4,2,2,1]$.

| Node | sum $\widetilde AH$ | mean $\widetilde D^{-1}\widetilde AH$ | symmetric $SH$ |
|---|---|---|---|
| 0 (leaf) | 0.6000 | 0.3000 | 0.0220 |
| 1 (centre) | 0.3471 | 0.0868 | −0.0739 |
| 2 (leaf) | 3.0482 | 1.5241 | 1.2461 |
| 4 (isolated) | 0.4107 | 0.4107 | 0.4107 |

| Row sum of the operator | node 0 | node 1 | node 4 |
|---|---|---|---|
| sum | 2 | 4 | 1 |
| mean | 1 | 1 | 1 |
| symmetric | 0.854 | 1.311 | 1 |

How to read it:

- for the isolated node all three variants coincide: it has only the self-loop;
- symmetric normalization is **not a mean**: for the centre the row sum is greater than 1, for the leaves it is smaller;
- the weight of the message centre → leaf: the mean gives $1/2$, the symmetric version $1/\sqrt8\approx0.354$ (smaller); leaf → centre: the mean gives $1/4$, the symmetric version $0.354$ (larger).

### 2.6 Why symmetric

Three arguments at different levels.

1. **Intuition.** A node with a large degree sends its message to many nodes, so each copy is weakened. A message from a "popular" paper that everyone cites is less specific to a particular receiver.
2. **Algebra.** $S$ is symmetric ($S=S^\top$), while $\widetilde D^{-1}\widetilde A$ is not. By the spectral theorem (part 01), a symmetric matrix has a real spectrum and an orthonormal basis of eigenvectors. This makes the behaviour of repeated applications of $S$ predictable.
3. **Derivation.** It is exactly $S$ that comes out of spectral convolution after the simplifications of Kipf and Welling (part 06). Symmetric normalization is not an arbitrary choice but the result of the derivation plus the renormalization trick.

In practice both normalizations work similarly; the choice between them is also a matter for experiments. GraphSAGE, for example, uses the mean.

## 3. The full layer

```math
H^{(l+1)}=\sigma\!\left(S H^{(l)}W^{(l)}+\mathbf 1b^{(l)\top}\right).
```

The order of operations in code:

1. $H^{(l)}W^{(l)}$ – a linear transformation of every node (dense multiplication);
2. $S\cdot(\dots)$ – aggregation over the graph (sparse multiplication);
3. $+ b$ – the bias, the same for all nodes;
4. $\sigma$ – the nonlinearity (outside the layer in the stage 03 notebook).

By associativity $(SH)W=S(HW)$; computing $HW$ first is cheaper if $F_{\mathrm{out}}<F_{\mathrm{in}}$.

**Example – one row.** Node 1 of graph C1, without bias:

```math
z_1=\tfrac14h_1+\tfrac1{\sqrt8}(h_0+h_2+h_3)=(-0.0739;\ 0.2327).
```

Its own contribution has weight $1/\widetilde d_1=1/4$, each neighbour $1/\sqrt{4\cdot2}$. The isolated node: $z_4=h_4$.

## 4. The general message-passing scheme

Gilmer et al. (2017) proposed a general framework, the **message passing neural network (MPNN)**. A layer consists of three steps:

```math
m_{u\to v}=\psi(h_v,h_u)\quad\text{(message)},
```
```math
m_v=\bigoplus_{u\in\mathcal N(v)}m_{u\to v}\quad\text{(aggregation)},
```
```math
h_v'=\phi(h_v,m_v)\quad\text{(update)}.
```

The aggregation $\bigoplus$ must not depend on the order of the neighbours: sum, mean, maximum.

GCN in this framework: the self-connection is counted as one of the neighbours, the message is $m_{u\to v}=h_uW/\sqrt{\widetilde d_v\widetilde d_u}$, the aggregation is a sum, the update is $\sigma(m_v+b)$.

| Model | Message | Aggregation | Update |
|---|---|---|---|
| GCN | $h_uW/\sqrt{\widetilde d_v\widetilde d_u}$ | sum (with self-loop) | $\sigma(\cdot+b)$ |
| GraphSAGE-mean | $h_u$ | mean over neighbours | $\sigma([h_v \Vert m_v]W)$ |
| GAT | $\alpha_{vu}h_uW$, the weight $\alpha_{vu}$ is learned | sum | $\sigma(\cdot)$ |
| GIN | $h_u$ | sum | $\mathrm{MLP}((1+\varepsilon)h_v+m_v)$ |

($\Vert$ is vector concatenation.) In GCN the edge weights are **fixed** by the graph; in GAT they are computed from the features. More on related models in part 08.

## 5. Receptive field

One layer: the output of a node depends on its 1-neighbourhood. Two layers: $S \sigma(SXW_0)W_1$ – a dependence on the 2-neighbourhood, because the nonzero entries of $S^2$ correspond to pairs at distance $\le2$ (part 02). For C1:

```math
S^2=\begin{pmatrix}0.375&0.265&0.125&0.125&0\\0.265&0.438&0.265&0.265&0\\0.125&0.265&0.375&0.125&0\\0.125&0.265&0.125&0.375&0\\0&0&0&0&1\end{pmatrix}.
```

In $S$ the entry $(0,2)$ is zero, in $S^2$ it is $0.125$: after two layers the leaves "see" each other through the centre. The isolated node still sees only itself.

It is convenient to picture a **computation tree**: to obtain the output of a node after $L$ layers, you unfold its neighbours, their neighbours, and so on down to depth $L$. Every node of the tree uses the same $W^{(l)}$ at its level.

Kipf and Welling use **two** layers. More layers mean wider coverage, but stronger smoothing (part 08).

## 6. Permutation equivariance

Node numbers are arbitrary. If the nodes are renumbered by a matrix $P$ ($X'=PX$, $\widetilde A'=P\widetilde AP^\top$), the degrees are simply permuted, $\widetilde D'=P\widetilde DP^\top$, and

```math
S'=PSP^\top,\qquad Z'=S'X'W+\mathbf 1b^\top=PSP^\top PXW+P\mathbf 1b^\top=PZ,
```

because $P^\top P=I$ and $P\mathbf 1=\mathbf 1$. The output is permuted together with the nodes – this is **equivariance**. It is required of any node-level model: the prediction for a paper must not depend on the number under which it is stored in the file.

For tasks on whole graphs (for example, classifying a molecule) one needs **invariance**: a single answer for the whole graph that does not depend on the numbering. It is obtained by applying an invariant readout operation to the node outputs: a sum, mean or maximum over nodes.

Within a single node, aggregation also does not depend on the order of the neighbours: a sum is commutative. This distinguishes graph convolution from convolution on images.

## 7. Comparison with convolution on images

An image is a grid graph: a pixel is connected to its neighbours. A CNN convolutional layer:

- is **local**: it looks at a $3\times3$ window;
- **shares weights**: one kernel for all positions;
- **distinguishes neighbours by position**: the top, left, etc. neighbour each has its own kernel weight.

GCN keeps the first two properties. The third is impossible: graph nodes have different numbers of neighbours and no canonical "top/left" order. Therefore GCN uses **one** weight $W$ for all neighbours, distinguishing them only by a numerical coefficient $S_{vu}$ that depends on the degrees. Such a filter is called **isotropic**. This simplification is one of the reasons for the limited expressive power of GCN (part 08).

## 8. Complexity

| Step | Cost |
|---|---|
| $HW$ (dense) | $\sim N F_{\mathrm{in}}F_{\mathrm{out}}$ |
| $S\cdot(HW)$ (sparse) | $\sim\mathrm{nnz}(S) F_{\mathrm{out}}=(\lvert E\rvert+N)F_{\mathrm{out}}$ |

The time of a layer grows linearly in the number of edges. Kipf and Welling write this as $O(\lvert E\rvert FC)$. Memory for the whole graph is needed all at once (full-batch training); for very large graphs this is a limitation (part 08).

## 9. Connection to the project

| Concept | Check in the stage 03 notebook |
|---|---|
| the hand-computed row $z_1$ | C1 |
| agreement of our own implementation, the dense formula and PyG | C2 |
| without edges the layer equals `nn.Linear` | C5 |
| components do not affect each other | C6 |
| repeated edges and self-loops in the input do not change $S$ | C7 |
| equivariance $Z'=PZ$ | C8 |
| different weights $1/\sqrt6$ and $1/3$ in their positions | C10 |

## Self-check questions

1. Why is the plain sum $AH$ poorly suited for aggregation?
2. Why add the identity matrix to $A$?
3. How does row normalization differ from symmetric normalization? Which of them gives the mean?
4. What is the row sum of the centre in $S$ of graph C1, and why is it greater than 1?
5. How do you write a GCN layer in the "message – aggregation – update" framework?
6. How many layers are needed for the leaves of C1 to influence each other?
7. Prove that $Z'=PZ$ under a renumbering of nodes.
8. How does equivariance differ from invariance?
9. Which property of convolution on images does GCN lose, and why?
10. Why are the edge weights fixed in GCN but not in GAT?

## Answers

1. The node's own features are lost, and the scale of the result grows with the number of neighbours.
2. So that a node takes its own features into account and so that isolated nodes have degree 1 rather than 0.
3. Row normalization divides a row by $\widetilde d_v$, the row sums equal 1, and this is the mean. The symmetric one divides by $\sqrt{\widetilde d_v\widetilde d_u}$, and the row sums are in general not equal to 1.
4. $1/4+3/\sqrt8\approx1.311$; the neighbouring leaves have a smaller degree than the centre, so each of them gets weight $1/\sqrt8>1/4$.
5. The message is $h_uW/\sqrt{\widetilde d_v\widetilde d_u}$, the aggregation is a sum over the neighbours and the self-loop, the update is $\sigma(m_v+b)$.
6. Two: the nonzero entry $(0,2)$ appears only in $S^2$.
7. See section 6: $PSP^\top PXW+P\mathbf 1b^\top=P(SXW+\mathbf 1b^\top)$.
8. An equivariant output is permuted together with the nodes; an invariant one does not change at all.
9. Distinguishing neighbours by position: graph nodes have no order of neighbours, and their number varies.
10. In GCN the coefficients $S_{vu}$ are determined only by the degrees; in GAT they are computed by an attention mechanism from the features of the endpoints.

## Sources

- T. N. Kipf, M. Welling, *Semi-Supervised Classification with Graph Convolutional Networks*, ICLR 2017: <https://arxiv.org/abs/1609.02907>
- J. Gilmer et al., *Neural Message Passing for Quantum Chemistry*, ICML 2017: <https://arxiv.org/abs/1704.01212>
- W. L. Hamilton, *Graph Representation Learning*, chapter 5: <https://www.cs.mcgill.ca/~wlh/grl_book/>
- W. L. Hamilton, R. Ying, J. Leskovec, *Inductive Representation Learning on Large Graphs* (GraphSAGE), NeurIPS 2017: <https://arxiv.org/abs/1706.02216>
- P. Veličković et al., *Graph Attention Networks*, ICLR 2018: <https://arxiv.org/abs/1710.10903>
- The stage 03 guide of the gcn-core project.

---

[Contents](README.md) | [← 03. Neural network: the forward pass](03_neural_network_forward.md) | [05. Spectral graph theory →](05_spectral_graph_theory.md)
