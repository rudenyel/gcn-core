# Appendix AB. How GCN works on the stage 03 example graph

[English](AB_gcn_on_example.md) | [Русский](AB_gcn_on_example.ru.md) | [Čeština](AB_gcn_on_example.cs.md)

[Contents](README.md) | [01. Course map](01_linear_algebra.md) | [04. The GCN layer as message passing](04_message_passing.md) | [AA. A history of GCN](AA_gcn_history.md)

## Why this appendix

Parts 01–08 explain GCN with general formulas. Here the same layer is worked through step by step on the small graph from the stage 03 notebook, with concrete numbers in every matrix and every vector. All values are taken from the notebook `03_gcn_layer_check.ipynb` or recomputed from its inputs; they can be checked by hand on a calculator.

The stage 03 layer is described by two formulas:

```math
\text{Formula 1:}\quad S=\widetilde D^{-1/2}(A+I) \widetilde D^{-1/2},
```

```math
\text{Formula 2:}\quad Z=S (XW)+b .
```

The first is built from the graph alone, the second is the layer itself. In the paper by Kipf and Welling they are written as a single rule $H^{(l+1)}=\sigma(\hat AH^{(l)}W^{(l)})$, where $\hat A$ is our $S$ and $\sigma$ is ReLU.

## 1. Layer diagram

```mermaid
graph TD
  E["edge_index<br/>graph: source → receiver pairs"] --> C["canonical_edge_index<br/>contract check, no self-loops"]
  C --> N["normalized_adjacency<br/>A + I, degrees, normalization"]
  N --> S["S<br/>sparse COO, not trained"]
  X["X<br/>node features, N × F_in"] --> XW["X @ W<br/>W – trainable parameter"]
  XW --> H["H = XW<br/>N × F_out, no graph"]
  S --> M["torch.sparse.mm(S, H)<br/>aggregation: node + neighbours"]
  H --> M
  M --> B["+ b<br/>bias after aggregation"]
  B --> Z["Z<br/>layer output, N × F_out"]
  Z -.-> R["ReLU – outside the layer"]
  classDef f1 fill:#E1F5EE,stroke:#0F6E56,color:#085041
  classDef f2 fill:#EEEDFE,stroke:#534AB7,color:#3C3489
  class E,C,N,S f1
  class X,XW,H,M,B,Z f2
```

| Branch | Formula | What it does | Trained? | Stage 03 checks |
|---|---|---|---|---|
| left (graph) | 1 | turns the edge list into the weight matrix $S$ | no, computed once | C1, C7, C10 |
| right (features and layer) | 2 | transforms the features and mixes them over the graph | yes: $W$ and $b$ | C2, C3, C4, C5, C6, C8 |

## 2. The example graph C1

```mermaid
graph LR
  n0((0)) --- n1((1))
  n1 --- n2((2))
  n1 --- n3((3))
  n4((4))
```

Five nodes, three edges: $(0,1)$, $(1,2)$, $(1,3)$. The graph is chosen so that it contains three different situations: a centre, leaves and an isolated node.

| Node | Role | Neighbours | Degree $d$ | Degree with self-loop $\widetilde d=d+1$ |
|---|---|---|---|---|
| 0 | leaf | 1 | 1 | 2 |
| 1 | centre | 0, 2, 3 | 3 | 4 |
| 2 | leaf | 1 | 1 | 2 |
| 3 | leaf | 1 | 1 | 2 |
| 4 | isolated | – | 0 | 1 |

| Parameter | Value |
|---|---|
| nodes $N$ | 5 |
| undirected edges | 3 |
| columns of `edge_index` | 6 (each edge in both directions) |
| connected components | 2: $\{0,1,2,3\}$ and $\{4\}$ |
| input features $F_{\mathrm{in}}$ | 3 |
| output features $F_{\mathrm{out}}$ | 2 |

`edge_index` – this is how the graph is passed to the code:

```
[[0, 1, 1, 2, 1, 3],   # source
 [1, 0, 2, 1, 3, 1]]   # receiver
```

A column $(u,v)$ means "a message from $u$ to $v$" and corresponds to the entry $A_{vu}$: the row is the receiver, the column is the source.

## 3. The graph matrices (formula 1 step by step)

### 3.1 Adjacency matrix $A$

$A_{vu}=1$ if the nodes are connected:

```math
A=\begin{pmatrix}0&1&0&0&0\\1&0&1&1&0\\0&1&0&0&0\\0&1&0&0&0\\0&0&0&0&0\end{pmatrix}.
```

The matrix is symmetric (the graph is undirected), the diagonal is zero (no self-loops), and the row of the isolated node 4 is entirely zero. The row sum is the degree of the node.

### 3.2 Degree matrix $D$

```math
D=\mathrm{diag}(1, 3, 1, 1, 0).
```

Node 4 has degree 0, so $D^{-1/2}$ is not defined for it ($1/\sqrt0$). This is one of the reasons why GCN adds self-loops first.

### 3.3 Adding self-loops: $\widetilde A=A+I$

```math
\widetilde A=\begin{pmatrix}1&1&0&0&0\\1&1&1&1&0\\0&1&1&0&0\\0&1&0&1&0\\0&0&0&0&1\end{pmatrix},\qquad\widetilde D=\mathrm{diag}(2, 4, 2, 2, 1).
```

Now the aggregation of each node includes its own row as well, and the isolated node has degree 1.

### 3.4 The normalizing factor $\widetilde D^{-1/2}$

```math
\widetilde D^{-1/2}=\mathrm{diag}\!\left(\tfrac1{\sqrt2},\ \tfrac12,\ \tfrac1{\sqrt2},\ \tfrac1{\sqrt2},\ 1\right)\approx\mathrm{diag}(0.7071;\ 0.5;\ 0.7071;\ 0.7071;\ 1).
```

### 3.5 Result: the matrix $S$

Each nonzero entry of $\widetilde A$ is divided by the square root of the product of the degrees of its two endpoints: $S_{vu}=\widetilde A_{vu}/\sqrt{\widetilde d_v\widetilde d_u}$.

```math
S=\begin{pmatrix}\tfrac12&\tfrac1{\sqrt8}&0&0&0\\\tfrac1{\sqrt8}&\tfrac14&\tfrac1{\sqrt8}&\tfrac1{\sqrt8}&0\\0&\tfrac1{\sqrt8}&\tfrac12&0&0\\0&\tfrac1{\sqrt8}&0&\tfrac12&0\\0&0&0&0&1\end{pmatrix}\approx\begin{pmatrix}0.5000&0.3536&0&0&0\\0.3536&0.2500&0.3536&0.3536&0\\0&0.3536&0.5000&0&0\\0&0.3536&0&0.5000&0\\0&0&0&0&1.0000\end{pmatrix}.
```

| Entry | Calculation | Value | Meaning |
|---|---|---|---|
| $S_{00}=S_{22}=S_{33}$ | $1/\sqrt{2\cdot2}$ | 0.5 | weight of a leaf's own row |
| $S_{11}$ | $1/\sqrt{4\cdot4}$ | 0.25 | weight of the centre's own row |
| $S_{10}=S_{01}$ etc. | $1/\sqrt{2\cdot4}$ | 0.3536 | centre – leaf link |
| $S_{44}$ | $1/\sqrt{1\cdot1}$ | 1 | isolated node: only its own row |

There are 11 nonzero entries out of 25: 6 for the three edges (two directions each) and 5 self-loops. The row sums are $0.854;\ 1.311;\ 0.854;\ 0.854;\ 1$ – **this is not a mean**: for the centre the sum is greater than 1, for the leaves it is smaller.

## 4. Inputs of the layer (concrete values from the notebook)

The feature matrix, one row per node:

```math
X=\begin{pmatrix}-1.13&-0.01&-1.40\\1.44&-0.11&-0.84\\0.78&-0.55&1.24\\-0.14&2.25&1.81\\0.36&0.12&-0.33\end{pmatrix}\quad(5\times3).
```

The weight matrix and the bias:

```math
W=\begin{pmatrix}1.24&-1.23\\-0.49&0.13\\-0.07&1.04\end{pmatrix}\quad(3\times2),\qquad b=(-0.53;\ 0.62).
```

In a real model $X$ is, for example, the 1433 word features of a Cora paper, and $W$ and $b$ are found by training. Here all numbers are random (seed 1729), rounded to two decimal places, and the same in all checks.

### 4.1 Why 3 input and 2 output features

The sizes at stage 03 were chosen for convenience of checking and are not related to Cora. They are **different** so that a transposition error is visible at once: with $F_{\mathrm{in}}=F_{\mathrm{out}}$ the matrices $W$ and $W^\top$ would have the same shape, and substituting one for the other would not cause a size error. This matters because PyG stores the weights in transposed form (`lin.weight` of size $F_{\mathrm{out}}\times F_{\mathrm{in}}$). They are **small** so that every row can be recomputed by hand. There are **fewer** outputs than inputs, as in the first layer of a real model.

### 4.2 How the sizes are chosen in a real model

| Layer | $F_{\mathrm{in}}$ | $F_{\mathrm{out}}$ | Where it comes from |
|---|---|---|---|
| 1 | 1433 | 16 | input – the number of features of the dataset (words of the Cora vocabulary); output – the width of the hidden layer, a hyperparameter (16 in Kipf and Welling) |
| 2 | 16 | 7 | input – the output of the first layer; output – the number of Cora classes |

- $F_{\mathrm{in}}$ of the first layer is set by the **data**;
- $F_{\mathrm{out}}$ of the last layer is set by the **task** – the number of classes;
- the width of the hidden layer is the **researcher's choice**; it is tuned on the validation set.

For CiteSeer the same scheme gives $3703\to16\to6$, for PubMed $500\to16\to3$.

## 5. Computing the layer (formula 2 step by step)

### Step 1. Each node on its own: $H=XW$

The graph does not take part yet. Each row of $X$ (3 numbers) turns into a row of $H$ (2 numbers) by the same rule $W$. For node 0:

```math
h_{0,1}=-1.13\cdot1.24+(-0.01)(-0.49)+(-1.40)(-0.07)=-1.2983,
```
```math
h_{0,2}=-1.13\cdot(-1.23)+(-0.01)\cdot0.13+(-1.40)\cdot1.04=-0.0674.
```

| Node | $h_{u,1}$ | $h_{u,2}$ |
|---|---|---|
| 0 | −1.2983 | −0.0674 |
| 1 | 1.8983 | −2.6591 |
| 2 | 1.1499 | 0.2587 |
| 3 | −1.4028 | 2.3471 |
| 4 | 0.4107 | −0.7704 |

**Meaning of the step.** $W$ maps the description of each node from the space of 3 input features into the space of 2 output features. The same matrix is applied to all nodes – this is weight sharing (part 03).

### Step 2. The mixing recipe from $S$

Row $v$ of the matrix $S$ is a recipe: with which weights node $v$ takes its own row and the rows of its neighbours.

| Node | Recipe $z_v=\sum_uS_{vu}h_u$ |
|---|---|
| 0 | $z_0=\tfrac12h_0+\tfrac1{\sqrt8}h_1$ |
| 1 | $z_1=\tfrac14h_1+\tfrac1{\sqrt8}(h_0+h_2+h_3)$ |
| 2 | $z_2=\tfrac12h_2+\tfrac1{\sqrt8}h_1$ |
| 3 | $z_3=\tfrac12h_3+\tfrac1{\sqrt8}h_1$ |
| 4 | $z_4=h_4$ |

**Meaning of the step.** The new representation of a node is a weighted sum of its own row and the rows of its neighbours. The weight of a link decreases as the degree of each of its endpoints grows: the centre is connected to three leaves, so each leaf receives weight $0.354$ from it, not $0.5$ as with an ordinary mean. The isolated node has only the self-loop, and its row does not change.

### Step 3. Aggregation: $SH$

Substitute the numbers. Node 0:

```math
z_{0,1}=0.5\cdot(-1.2983)+0.3536\cdot1.8983=-0.6492+0.6712=0.0220,
```
```math
z_{0,2}=0.5\cdot(-0.0674)+0.3536\cdot(-2.6591)=-0.0337-0.9401=-0.9738.
```

Node 1 (the centre):

```math
z_1=0.25\cdot(1.8983; -2.6591)+0.3536\cdot\big[(-1.2983; -0.0674)+(1.1499; 0.2587)+(-1.4028; 2.3471)\big]=(-0.0739;\ 0.2327).
```

The full result without bias:

| Node | $(SH)_{v,1}$ | $(SH)_{v,2}$ | Comment |
|---|---|---|---|
| 0 | 0.0220 | −0.9738 | its own −1.30 is almost cancelled by the centre's contribution +0.67 |
| 1 | −0.0739 | 0.2327 | the centre mixed four rows |
| 2 | 1.2461 | −0.8108 | |
| 3 | −0.0302 | 0.2334 | |
| 4 | 0.4107 | −0.7704 | unchanged: $z_4=h_4$ |

**How this is computed in code.** The aggregation is performed by `torch.sparse.mm(S, H)`. **mm** is short for *matrix multiplication*, the product of two matrices; `torch.sparse.mm` multiplies a sparse matrix by a dense one. The result is mathematically equal to the ordinary $SH$, but it is computed differently: $S$ is stored in COO format (only 11 nonzero entries out of 25), and each entry $S_{vu}$ adds the row $H_u$ multiplied by $S_{vu}$ to row $v$ of the result. Zeros are not processed, so the cost is on the order of $\mathrm{nnz}(S)\cdot F$ instead of $N^2F$ (for Cora – 13,264 entries instead of 7.3 million cells). The matrix $S$ is fixed and not trained. The dense product $XW$ in step 1 is performed by the ordinary operator `X @ W`.

### Step 4. Bias: $Z=SH+b$

The same $b=(-0.53; 0.62)$ is added to every row:

| Node | $Z_{v,1}$ | $Z_{v,2}$ |
|---|---|---|
| 0 | −0.5080 | −0.3538 |
| 1 | −0.6039 | 0.8527 |
| 2 | 0.7161 | −0.1908 |
| 3 | −0.5602 | 0.8534 |
| 4 | −0.1193 | −0.1504 |

The bias is added **after** aggregation. If it were added to $H$ before multiplication by $S$, it would be multiplied by the row sums of $S$: the centre would get $1.311 b$, the leaves $0.854 b$.

### Step 5. Nonlinearity (outside the layer): $\mathrm{ReLU}(Z)$

Negative values are replaced by zeros:

| Node | 1 | 2 |
|---|---|---|
| 0 | 0 | 0 |
| 1 | 0 | 0.8527 |
| 2 | 0.7161 | 0 |
| 3 | 0 | 0.8534 |
| 4 | 0 | 0 |

At stage 03 ReLU is not part of the checked layer: all comparisons are made for the linear output $Z$.

## 6. What this example shows

1. **The isolated node behaves like an ordinary neural network.** $z_4=h_4+b=X_4W+b$: without neighbours a GCN layer is a linear layer (check C5).
2. **The graph mixes only connected nodes.** Changing the features of nodes 0–3 does not change the row of node 4 (check C6).
3. **The centre is mixed the most.** Its row includes four vectors, a leaf's row two.
4. **The weights depend on the degrees of both endpoints.** The centre – leaf link weighs $1/\sqrt8$ in both directions; the centre's self-loop $1/4$, a leaf's self-loop $1/2$.
5. **The numbering does not matter.** If the nodes are renumbered, the rows of $Z$ are simply permuted (check C8).

## 7. What a second layer gives

The two-layer model of Kipf and Welling is steps 1–5 repeated twice with the same $S$:

```math
Z=\mathrm{softmax}\!\left(S \mathrm{ReLU}(S XW^{(0)}) W^{(1)}\right).
```

Ignoring the weights and ReLU, two layers give $S^2$:

```math
S^2\approx\begin{pmatrix}0.375&0.265&0.125&0.125&0\\0.265&0.438&0.265&0.265&0\\0.125&0.265&0.375&0.125&0\\0.125&0.265&0.125&0.375&0\\0&0&0&0&1\end{pmatrix}.
```

In $S$ the entry $(0,2)$ was zero; in $S^2$ it equals $0.125$: after two layers the features of the leaves reach each other's outputs through the centre. The output of the isolated node still depends only on its own row. This is the receptive field – two layers cover neighbours at a distance of up to two steps (part 04).

## 8. What exactly is aggregated

### 8.1 The neighbours' features, not their labels

During aggregation a node receives the **features** of its neighbours, not their **labels**. In Cora the features of a paper are 1433 zeros and ones (whether a vocabulary word occurs in the paper), the label is one of 7 topics. The GCN forward pass does not use labels at all: the model does not know which topic a neighbour is assigned to. The labels of the labelled nodes take part only in the loss function during training (section 9, part 07). This is how GCN differs from label propagation, where it is precisely the labels that spread over the graph (appendix AA, section 2.1).

### 8.2 $SX$ – a weighted set of neighbourhood features

By associativity $S(XW)=(SX)W$, so the layer can be read in two steps:

1. $SX$ – aggregation of the original features:
   ```math
   (SX)_v=\frac{1}{\widetilde d_v}X_v+\sum_{u\in\mathcal N(v)}\frac{1}{\sqrt{\widetilde d_v\widetilde d_u}}X_u ;
   ```
2. multiplication by $W$ – mapping the aggregated features to the output ones.

For Cora the row $(SX)_v$ is the words of the paper itself plus the words of the papers it cites and that cite it, each with a weight from $S$. If a paper has few words or they are ambiguous, the neighbours' words complement the description.

In code the order is the reverse, $S(XW)$: $F_{\mathrm{out}}$ columns are propagated over the graph instead of $F_{\mathrm{in}}$, and the result is the same. On the stage 03 inputs:

```math
SX\approx\begin{pmatrix}-0.0559&-0.0439&-0.9970\\0.1868&0.5700&0.3734\\0.8991&-0.3139&0.3230\\0.4391&1.0861&0.6080\\0.3600&0.1200&-0.3300\end{pmatrix},
```

and $(SX)W$ gives the same table as step 3 of section 5.

### 8.3 An illustration with binary features

The stage 03 inputs are random, so the meaning of aggregation is better seen on a made-up example in the style of Cora. Suppose graph C1 has three word features: "network", "learning", "protein" (this is an illustration, not the notebook data).

| Node | "network" | "learning" | "protein" |
|---|---|---|---|
| 0 | 1 | 0 | 0 |
| 1 | 1 | 1 | 0 |
| 2 | 0 | 1 | 0 |
| 3 | 1 | 1 | 0 |
| 4 | 0 | 0 | 1 |

After the aggregation $SX$:

| Node | "network" | "learning" | "protein" |
|---|---|---|---|
| 0 | 0.854 | 0.354 | 0 |
| 1 | 0.957 | 0.957 | 0 |
| 2 | 0.354 | 0.854 | 0 |
| 3 | 0.854 | 0.854 | 0 |
| 4 | 0 | 0 | 1 |

Paper 0 does not contain the word "learning", but after aggregation it receives it with weight $0.354$ – from the centre 1. Paper 2 similarly receives the word "network". The isolated node 4 keeps its own word "protein": it has no neighbours that could add anything.

### 8.4 Properties of the aggregation weights

- **Fixed by the graph.** $S_{vu}$ depends only on the degrees of the nodes, not on the content of the papers, and is not trained. A neighbour "on another topic" receives the same weight as a neighbour "on the same topic" with the same degree. Computing weights from the content is what the attention mechanism of GAT can do (part 08, section 7).
- **The same for all features.** A neighbour enters the sum as a whole row with a single coefficient.
- **Useful under homophily.** In Cora about 81% of the links connect papers of the same class (part 07, section 2), so the neighbours' words usually belong to the same topic. Under low homophily aggregation tends to mix features of different classes (part 08, section 2).
- **In the second layer hidden features are aggregated.** The input of the second layer is no longer words but the 16 features of the first layer, which after training encode the similarity of a paper to the topics. After two layers the output of a paper depends on its neighbourhood of radius two steps (section 7).

## 9. Where the values of $W$ come from

**At stage 03** the values of $W$ and $b$ are random (seed 1729, rounded to two decimal places). Meaningful weights are not needed to check that the formula is correct – it only matters that all references receive the same numbers.

**In a real model** $W$ and $b$ are the trainable parameters of the layer. They start from random values and are then fitted during training so that the predictions on the labelled nodes match their labels. Three consequences matter for how GCN works:

- **only $W$ and $b$ are trained.** The matrix $S$ is given by the graph and does not change; the graph determines *whose* features are mixed, and the trained weights determine *how* they are transformed;
- **one $W$ for all nodes.** After training it is applied to every paper, so the model gives a prediction for all 2708 Cora nodes, not only for the 140 labelled ones;
- **neighbours also influence training.** The output of a labelled node contains the features of its neighbours (section 8.2), so the features of unlabelled papers also take part in fitting $W$.

How training works – the loss function, gradients, the optimizer, regularization – is covered in part 07.

## 10. Connection to the notebook and the guide

| What is in the appendix | Where in the stage 03 notebook | Where in the guide |
|---|---|---|
| graph C1, `edge_index`, $X$, $W$, $b$ | section 4 | part 02 |
| $\widetilde A$, $\widetilde d$, $S$, row sums | check C1 | parts 02, 04 |
| the hand-computed row $z_1$ and $z_4=h_4$ | check C1 | part 04, section 3 |
| the full $Z$ without and with bias | check C2 | part 03 |
| ReLU outside the layer | the cell after C2 | part 03, section 5 |
| $SX$ as aggregation of features | – | part 04, section 2 |
| derivation of formula 1 from spectral convolution | – | part 06 |

## Self-check questions

1. How many columns will `edge_index` have if the edge $(3,4)$ is added?
2. How will $\widetilde d$ and $S_{33}$, $S_{44}$ change after adding the edge $(3,4)$?
3. Why is $S_{11}=1/4$, while $S_{00}=1/2$?
4. What is the row $z_4$ for any features of the other nodes?
5. Compute $z_{2,1}$ by hand using the recipe from step 2.
6. Why is the result of step 3 for node 0 almost zero in the first column?
7. What will change in $Z$ if the numbers of nodes 0 and 2 are swapped?
8. After how many layers will the features of node 0 reach the output of node 3?
9. Are the neighbours' labels used in the GCN forward pass?
10. Which word will paper 2 receive in the example of section 8.3, and with what weight?
11. Which quantities in a GCN layer are trained, and which are given by the graph?

## Answers

1. 8: $(3,4)$ and $(4,3)$ are added to the six columns.
2. $\widetilde d=[2,4,2,3,2]$; $S_{33}=1/3$, $S_{44}=1/2$, new entries $S_{34}=S_{43}=1/\sqrt6\approx0.408$; also $S_{13}=S_{31}=1/\sqrt{4\cdot3}\approx0.289$ changes.
3. $S_{vv}=1/\widetilde d_v$: the centre has $\widetilde d=4$, a leaf $\widetilde d=2$.
4. $z_4=h_4+b=X_4W+b$: the isolated node has no neighbours.
5. $0.5\cdot1.1499+0.3536\cdot1.8983=0.5750+0.6712\approx1.2461$.
6. Its own contribution $0.5\cdot(-1.2983)=-0.649$ and the centre's contribution $0.3536\cdot1.8983=+0.671$ almost balance each other.
7. Rows 0 and 2 of $Z$ are swapped, the others do not change (equivariance).
8. After two: the path $0\to1\to3$ has length 2, and the nonzero entry $(3,0)$ appears only in $S^2$.
9. No: only features are aggregated; the labels of the labelled nodes enter only the loss function.
10. "Network" with weight $1/\sqrt8\approx0.354$ – from the centre 1.
11. $W$ and $b$ are trained; the matrix $S$ is given by the graph and does not change.

## Sources

- The stage 03 notebook of the gcn-core project, `03_gcn_layer_check.ipynb`: graph C1, inputs, outputs of checks C1–C2.
- T. N. Kipf, M. Welling, *Semi-Supervised Classification with Graph Convolutional Networks*, ICLR 2017: <https://arxiv.org/abs/1609.02907>

---

[Contents](README.md) | [01. Course map](01_linear_algebra.md) | [04. The GCN layer as message passing](04_message_passing.md) | [AA. A history of GCN](AA_gcn_history.md)
