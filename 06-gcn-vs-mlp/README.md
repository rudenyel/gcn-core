# Stage 06. A custom GCN versus an MLP on Cora, CiteSeer, PubMed and Roman-empire

This guide to the notebook [06_gcn_vs_mlp.ipynb](./06_gcn_vs_mlp.ipynb) is written for a reader who knows Python and PyTorch (tensors, `torch.nn.Module`, `loss.backward()`, optimizers) but is working through graph convolution for the first time. From it you will learn:

- why a GCN is compared with an MLP, what the two models of one pair have in common and where the 25 pairs and 50 training runs come from;
- how the features, labels, edges and masks of the four graphs are organized and how the preparation of Planetoid differs from that of Roman-empire;
- how the graph operator $S$ works: self-loops, symmetric normalization, sparse multiplication and propagation over the graph;
- how the formulas of both models correspond to the code of the custom GCN layer and of `torch.nn.Linear`;
- how cross-entropy, gradients, Adam and weight decay train the models and why the features of neighbours affect the gradients of the GCN;
- how the validation loss and patience select the checkpoint and why there is exactly one test evaluation;
- how to read the tables, means, sample standard deviations, differences in percentage points and training curves;
- what follows from the results and what remains a hypothesis.

### Results in one table

On the three citation graphs the GCN is more accurate than the MLP in all fifteen pairs; on Roman-empire the MLP is more accurate than the GCN in all ten pairs:

| Dataset | Pairs | GCN, % | MLP, % | $\Delta$ = GCN − MLP, p.p. | Pairs with $\Delta > 0$ |
|---|---:|---:|---:|---:|---:|
| Cora | 5 | 82.24 ± 0.50 | 58.22 ± 0.80 | +24.02 ± 0.84 | 5/5 |
| CiteSeer | 5 | 70.62 ± 0.18 | 55.48 ± 0.54 | +15.14 ± 0.61 | 5/5 |
| PubMed | 5 | 79.46 ± 0.27 | 72.80 ± 0.65 | +6.66 ± 0.64 | 5/5 |
| Roman-empire | 10 | 45.22 ± 0.94 | 61.02 ± 0.43 | −15.80 ± 1.01 | 0/10 |

Each entry is "mean ± sample standard deviation" over the pairs. How to read these numbers and what cannot be concluded from them is discussed in sections [8](#8-per-pair-results-and-summary) and [10](#10-what-can-be-concluded-and-where-the-limits-are).

### The model for comparison

The stage answers the question: **does mixing the features of neighbouring nodes help to classify nodes?** To this end, two models are compared in one given configuration: the GCN and a model that is built and trained in the same way but does not see the graph. A two-layer perceptron (MLP) serves as such a model.

- A **GCN** (graph convolutional network, [Kipf, Welling, 2017](https://arxiv.org/abs/1609.02907)) multiplies the intermediate representation by the normalized graph operator $S$ in every layer. The output for a node therefore depends on its own features and on the features of its neighbours.
- An **MLP** applies one and the same function to the feature row of each node separately. The edges do not enter its computation at all.

Within a pair the following conditions are fixed and shared by both models: the dataset, the features, labels and masks, the seed, the layer sizes, the initialization scheme, dropout, the loss function, the optimizer with its learning rate and weight decay, the stopping rule and the checkpoint selection. The only planned difference is whether the graph operator $S$ is used. If, for example, the width of the hidden layer or the number of epochs differed, the difference in accuracy would mix the effect of the graph with the effect of these settings. Shared settings are not guaranteed to suit both models equally well; this limitation is discussed in [section 10](#10-what-can-be-concluded-and-where-the-limits-are).

### What is shared within a pair and what differs

A **pair** is one GCN and one MLP trained on the same dataset with the same features $X$, labels $y$, masks and seed. The result of a pair is the difference $\Delta$ of their test accuracies in percentage points.

| | GCN | MLP |
|---|---|---|
| Features $X$, labels $y$, train/val/test masks | the same | the same |
| Seed of the pair | the same | the same |
| Architecture | $F_{\mathrm{in}} \to 16 \to C$, ReLU, dropout 0.5 | the same |
| Initialization | Xavier uniform for weights, zeros for biases | the same scheme |
| Training and checkpoint selection | Adam, lr 0.01, weight decay of the first layer, validation loss, patience 100 | the same |
| Graph operator $S$ | enters every layer | not passed |

Each model receives the following information:

- both see the features of **all** $N$ nodes, while only the labels of the training nodes enter the loss function;
- the GCN additionally sees the structure of the graph through $S$, that is, it knows which nodes are connected;
- the labels of the validation nodes affect only the checkpoint selection and the stopping;
- the final metric – accuracy on the test mask – is computed once, after the checkpoint is restored;
- the loader reads the whole label vector once, and only to compute the number of classes $C$.

The Planetoid masks cover only part of the nodes. Nodes outside the masks take part neither in training nor in evaluation through their labels; the GCN uses only their features and edges, and for the MLP they play no role. See [section 2](#2-the-task-features-labels-and-masks) for details.

### Where 25 pairs and 50 training runs come from

| Dataset | Splits | Seed | Pairs | Training runs |
|---|---|---|---:|---:|
| Cora | one public Planetoid split | 0, 1, 2, 3, 4 | 5 | 10 |
| CiteSeer | one public Planetoid split | 0, 1, 2, 3, 4 | 5 | 10 |
| PubMed | one public Planetoid split | 0, 1, 2, 3, 4 | 5 | 10 |
| Roman-empire | official splits 0–9 | seed $i$ for split $i$ | 10 | 20 |
| **Total** | | | **25** | **50** |

Each pair has two models, so there are twice as many training runs as pairs: $2 \cdot 25 = 50$. The final run of the notebook includes all 25 pairs and 50 training runs; after the checkpoint is restored, each model in each run receives exactly one test evaluation, 50 test accuracies in total.

## 1. Fixed protocol

### Imports

The import cell loads the standard modules, NumPy, Matplotlib, PyTorch and PyG. Only two data-reading classes are needed from PyG: `Planetoid` and `HeterophilousGraphDataset`. The graph convolution itself is written in plain PyTorch. Three calls of `warnings.filterwarnings` hide three known library notices (a deprecation note, a missing progress-bar widget and a note on sparse index checks): they would print local file paths and do not affect the computation. The variable `START_TIME` records the start time so that the last cell can print the total time.

### Settings

Section 1 fixes all settings before training. There is no hyperparameter tuning for either model. The settings are in a single cell:

```python
SEEDS = [0, 1, 2, 3, 4]                  # Planetoid: one pair per (dataset, seed) on the public masks
ROMAN_SPLITS = list(range(10))           # Roman-empire: one pair per official split i, trained with seed i

HIDDEN = 16
DROPOUT = 0.5
LR = 0.01
WEIGHT_DECAY_FIRST = 5e-4                # first-layer weight only
MAX_EPOCHS = 1000
PATIENCE = 100                           # epochs without a strict decrease of the validation cross-entropy
```

| Constant | Value | Where it is used |
|---|---|---|
| `HIDDEN` | 16 | width of the hidden layer $F_{\mathrm{hid}}$, [section 4](#4-two-models) |
| `DROPOUT` | 0.5 | dropout probability $p$ before both layers |
| `LR` | 0.01 | Adam learning rate $\eta$, [section 5](#5-loss-function-gradients-and-adam) |
| `WEIGHT_DECAY_FIRST` | 0.0005 | coefficient $\lambda$ for the first-layer weight only |
| `MAX_EPOCHS` | 1000 | epoch limit of one training run |
| `PATIENCE` | 100 | how many consecutive epochs to wait for an improvement of the validation loss, [section 6](#6-training-loop-and-checkpoint-selection) |

The width 16, dropout 0.5, learning rate 0.01 and weight decay 0.0005 on the first layer only correspond to the configuration of the two-layer GCN in the paper by Kipf and Welling; the stopping rule here is our own. All values are taken **without tuning** and applied in the same way to both models on all four graphs. For some model or dataset they may be suboptimal; this limitation is discussed in [section 10](#10-what-can-be-concluded-and-where-the-limits-are).

The computation runs on a CPU in `float32` in a single thread (`torch.set_num_threads(1)`). The number of threads can change the order in which floating-point numbers are summed, and hence the last digits of the results. A single thread keeps this order fixed.

The output of the cell prints the versions: Python 3.13.18, PyTorch 2.14.1+cpu, PyG 2.8.1, NumPy 2.4.6, Matplotlib 3.10.0. The outputs of the notebook were obtained in this Google Colab environment.

## 2. The task: features, labels and masks

### Node classification with partial labels

A graph has $N$ nodes. Node $i$ has a feature row $x_i^{\top}$ of length $F_{\mathrm{in}}$ and a label $y_i \in \lbrace 0, \ldots, C - 1 \rbrace$. All feature rows form the matrix $X \in \mathbb{R}^{N \times F_{\mathrm{in}}}$, and the labels form the vector $y$ of length $N$. The edges are known for the whole graph, but a model can learn only from the labels of some of the nodes. This setting is called semi-supervised node classification.

### Masks

Three disjoint boolean vectors of length $N$ select the sets $V_{\mathrm{train}}$, $V_{\mathrm{val}}$ and $V_{\mathrm{test}}$. Together they need not cover the whole graph: on Planetoid only part of the nodes belongs to a mask, on Roman-empire all nodes do. Each set has its own role:

| Set | What its labels are used for |
|---|---|
| $V_{\mathrm{train}}$ | they define the loss function and therefore the gradients |
| $V_{\mathrm{val}}$ | they decide which checkpoint to keep and when to stop |
| $V_{\mathrm{test}}$ | they are read once per training run, after the checkpoint is restored, for the final accuracy |

The forward pass always computes the output for all $N$ nodes. A mask only selects which rows enter the loss function or the accuracy. In code a mask is a tensor of type `torch.bool`, and `logits[mask]` keeps the rows of the selected nodes (an illustration, not a notebook cell):

```python
logits = model(*inputs)          # shape (N, C): outputs for all nodes
logits[mask]                     # shape (|V|, C): only the rows selected by the mask
```

The loaders read the whole label vector $y$ once, without a mask, but only to find the number of classes: $C$ equals the largest label plus one (`int(data.y.max()) + 1`). There is no other access to labels outside the masks. Test labels and test metrics take part neither in training, nor in checkpoint selection, nor in the stopping rule: the final accuracy is computed on the test mask only and only after the checkpoint is restored.

### Four datasets

- **Cora and CiteSeer** – scientific papers. The features are binary "bag-of-words" vectors: 1 if a vocabulary word occurs in the paper. The labels are topics, the edges are citations.
- **PubMed** – a graph of the same kind, but the features are TF/IDF word weights, that is, non-negative real numbers.
- **Public Planetoid masks** ([Yang, Cohen, Salakhutdinov, 2016](https://arxiv.org/abs/1603.08861)): 20 training nodes per class, 500 validation and 1000 test nodes. The masks are the same for all seeds. They cover only part of the nodes: on Cora $140 + 500 + 1000 = 1640$ of 2708, on CiteSeer 1620 of 3327, on PubMed 1560 of 19717. The remaining nodes belong to no mask: their labels are used neither for training, nor for checkpoint selection, nor for evaluation, but their features and edges take part in the forward pass of the GCN.
- **Roman-empire** ([Platonov et al., 2023](https://arxiv.org/abs/2302.11640)): one node for each occurrence of a word in the English Wikipedia article on the Roman Empire. The edges connect words that are adjacent in the text or syntactically related, and the labels are 18 syntactic roles. According to the authors of the dataset, the 300 features are fastText word vectors ([Grave et al., 2018](https://aclanthology.org/L18-1550/)), real numbers of both signs. The reader returns masks of shape $(N, 10)$: column $i$ is the official split $i$, in which 50 % of the nodes are assigned to training, 25 % to validation and 25 % to test. Together the three masks of a split cover all nodes: $11331 + 5665 + 5666 = 22662$ in split 0.

### Feature preparation: Planetoid and Roman-empire are treated differently

Both models of a pair always receive **the same** matrix $X$. The preparation rule depends only on the kind of features.

**Planetoid.** The non-negative features are normalized by the row sum. A row with sum zero stays zero (CiteSeer has such rows):

$$
\bar{X}_{ij} = \frac{X_{ij}}{\sum_k X_{ik}} \quad \text{if } \sum_k X_{ik} > 0, \qquad \bar{X}_{ij} = 0 \quad \text{otherwise}.
$$

After the normalization every non-zero row sums to 1. For a binary bag of words this means that a paper with 10 words and a paper with 30 words give rows of the same "mass": what matters is which words occur, not how many. The code:

```python
def row_normalize(X):
    # Divide every row by its sum; a row with sum 0 stays 0.
    row_sum = X.sum(dim=1, keepdim=True)
    scale = torch.where(row_sum > 0, 1.0 / row_sum, torch.zeros_like(row_sum))
    return X * scale
```

`torch.where` chooses the factor row by row: the reciprocal of the sum for a non-zero row and 0 for a row with sum zero. The expression `1.0 / row_sum` is evaluated for all rows before this choice, so for a zero row it gives an intermediate value that `torch.where` discards; the factor of such a row is 0, and the row stays zero.

**Roman-empire.** The 300 signed values are used exactly as the PyG reader returns them: `float32`, without scaling. Normalization by the row sum is meant for non-negative features. For a signed vector the sum can be close to zero or negative, and dividing by it would distort the data, so it is not applied here.

Neither rule is learned or uses labels. The preparation therefore does not depend on the split and is done once per graph.

### Loaders and pair keys

`load_planetoid` and `load_roman` read the graph with the standard PyG reader, prepare $X$ and build the operator $S$ once ([section 3](#3-the-graph-operator)). Each returns a dictionary `splits`: pair key → (seed, masks).

```python
"splits": {f"seed {s}": (s, masks) for s in SEEDS}}       # pair key -> (seed, the public masks)
```

```python
splits = {f"split {i}": (i, {part: data[f"{part}_mask"][:, i] for part in ("train", "val", "test")})
          for i in ROMAN_SPLITS}                                  # pair key -> (seed i, mask column i)
```

The first line is the last entry of the dictionary returned by `load_planetoid`, the second comes from `load_roman`.

These two lines show the main difference between the protocols:

- **Planetoid: repetitions with different seeds.** The masks are fixed, only the seed changes. The seed determines the initial weights and the dropout masks. The five Planetoid pairs differ only in the randomness of training.
- **Roman-empire: runs on different splits.** Pair $i$ takes column $i$ of the masks and seed $i$. From pair to pair both the composition of train/val/test and the randomness of training change.

This difference determines what the standard deviation in the summary means ([section 10](#10-what-can-be-concluded-and-where-the-limits-are)).

## 3. The graph operator

### 3.1 Self-loops and symmetric normalization

$A \in \lbrace 0, 1 \rbrace^{N \times N}$ is the adjacency matrix of a simple undirected graph: $A_{ij} = A_{ji} = 1$ if the distinct nodes $i$ and $j$ are connected, and $A_{ii} = 0$. Every node receives **exactly one self-loop**. Let $k_i$ be the number of neighbours of node $i$:

$$
\widetilde{A} = A + I, \qquad \widetilde{d}_i = \sum_{j} \widetilde{A}_{ij} = k_i + 1, \qquad S = \widetilde{D}^{-1/2} \widetilde{A} \widetilde{D}^{-1/2}, \qquad S_{ij} = \frac{\widetilde{A}_{ij}}{\sqrt{\widetilde{d}_i \widetilde{d}_j}},
$$

where $\widetilde{D}$ is the diagonal matrix of the degrees $\widetilde{d}_i$. Sizes: $A$, $I$, $\widetilde{A}$, $\widetilde{D}$ and $S$ are all $N \times N$.

Why each part is needed:

- **Self-loop.** Without it, row $i$ of the product $SM$ would consist only of the rows of the neighbours, and the node would lose its own features. With the self-loop $S_{ii} = 1/\widetilde{d}_i > 0$: every node keeps a share of its own row. Moreover, $\widetilde{d}_i \geq 1$, so $\widetilde{d}_i^{-1/2}$ is defined even for a node without neighbours.
- **Normalization.** Without it, row $i$ would be a sum of $k_i + 1$ rows, and nodes with a hundred neighbours would get values tens of times larger than nodes with one neighbour. The edge weight $1/\sqrt{\widetilde{d}_i \widetilde{d}_j}$ is small if at least one end has many neighbours, so a high-degree node does not dominate the mixture.
- **Symmetry.** $S$ is symmetric because $\widetilde{A}$ is symmetric. A row of $S$ does not sum to 1 in general, unlike the averaging operator $\widetilde{D}^{-1} \widetilde{A}$. This will be needed in [section 4.3](#43-order-of-multiplications-and-the-place-of-the-bias) and when deriving the gradients.

### 3.2 Propagation: receiver and source

For any matrix $M$ with $N$ rows

$$
(S M)_{ik} = \sum_{j} S_{ij} M_{jk}.
$$

Row $i$ of the result is a weighted sum of the rows of $M$ that belong to node $i$ itself and to its neighbours: only for them is $S_{ij} \neq 0$. The row index $i$ of $S$ is the **receiver**, the column index $j$ is the **source** whose row is sent. One multiplication by $S$ moves information one step along the graph. Each of the two layers contains one $S$, so the output of node $i$ depends on the nodes at most two steps away.

### 3.3 Code: `normalized_adjacency`

The PyG reader stores every undirected link as two directed records $(u, v)$ and $(v, u)$ in the tensor `edge_index` of shape $(2, E)$. The function turns them into $S$:

```python
def normalized_adjacency(edge_index, num_nodes):
    # S = D~^(-1/2) (A + I) D~^(-1/2) as a sparse COO tensor; row = receiver (dst), column = source (src).
    src, dst = edge_index
    keep = src != dst                                          # drop self-loops of the input
    keys = torch.unique(src[keep] * num_nodes + dst[keep])     # drop repeated records
    src, dst = keys // num_nodes, keys % num_nodes
    loops = torch.arange(num_nodes)
    src, dst = torch.cat([src, loops]), torch.cat([dst, loops])  # exactly one self-loop per node
    deg = torch.zeros(num_nodes, dtype=DTYPE).index_add_(0, dst, torch.ones(dst.numel(), dtype=DTYPE))
    inv_sqrt = deg.pow(-0.5)                                   # deg >= 1 because of the self-loops
    values = inv_sqrt[dst] * inv_sqrt[src]
    return torch.sparse_coo_tensor(torch.stack([dst, src]), values, (num_nodes, num_nodes)).coalesce()
```

Line by line:

1. `keep = src != dst` removes self-loops if the input data contained any. Otherwise a node would get two self-loops, and the diagonal of $S$ would be larger than the formula requires.
2. Each directed record is encoded as a single integer $uN + v$. `torch.unique` on this key removes repeated records, so each link remains exactly once in each direction. Integer division of the key by $N$ and the remainder recover `src` and `dst`.
3. One self-loop $(i, i)$ per node is added to the records: this is $\widetilde{A} = A + I$.
4. `index_add_(0, dst, ...)` adds 1 to `deg[dst]` for every record. This gives the row sums of $\widetilde{A}$, that is, $\widetilde{d}_i$.
5. The value $\widetilde{d}_i^{-1/2} \widetilde{d}_j^{-1/2}$ is stored at position `[dst, src]`: the first index (row) is the receiver, the second (column) is the source.
6. `torch.sparse_coo_tensor(...).coalesce()` creates a sparse matrix in COO format, which stores only the $\mathrm{nnz}(S)$ non-zero entries: their coordinates and values.

**Why a sparse matrix.** Roman-empire has $N = 22662$, and a dense $S$ would contain $N^2 \approx 5.1 \cdot 10^8$ numbers, almost all of them zeros. The sparse matrix stores 88516 values ([section 7](#7-runs)). The multiplication `torch.sparse.mm(S, M)` touches only the non-zero entries, and its cost is proportional to $\mathrm{nnz}(S)$ times the number of columns of $M$.

### 3.4 Example: the chain 0 – 1 – 2 – 3 – 4

The cell builds $S$ with the same function for a chain of five nodes. The end nodes have one neighbour and the inner nodes two, so with self-loops $\widetilde{d} = (2, 3, 3, 3, 2)$. Hence, for example, $S_{00} = 1/2$, $S_{01} = 1/\sqrt{2 \cdot 3} = 1/\sqrt{6} \approx 0.408$ and $S_{11} = 1/3$. The whole matrix:

$$
S = \begin{pmatrix}
\tfrac{1}{2} & \tfrac{1}{\sqrt{6}} & 0 & 0 & 0 \\
\tfrac{1}{\sqrt{6}} & \tfrac{1}{3} & \tfrac{1}{3} & 0 & 0 \\
0 & \tfrac{1}{3} & \tfrac{1}{3} & \tfrac{1}{3} & 0 \\
0 & 0 & \tfrac{1}{3} & \tfrac{1}{3} & \tfrac{1}{\sqrt{6}} \\
0 & 0 & 0 & \tfrac{1}{\sqrt{6}} & \tfrac{1}{2}
\end{pmatrix}.
$$

This is what the first part of the output prints:

```text
S (dense view of the sparse tensor):
[[0.5   0.408 0.    0.    0.   ]
 [0.408 0.333 0.333 0.    0.   ]
 [0.    0.333 0.333 0.333 0.   ]
 [0.    0.    0.333 0.333 0.408]
 [0.    0.    0.    0.408 0.5  ]]
```

Check the three properties from section 3.1 in the output: the matrix is symmetric, the diagonal is positive, and the row sums are not equal to 1 (row 0 sums to $1/2 + 1/\sqrt{6} \approx 0.908$, row 1 to $1/\sqrt{6} + 2/3 \approx 1.075$).

The cell then propagates the indicator $e_0$ of node 0 – a feature column equal to 1 at node 0 and 0 elsewhere:

```python
e0 = torch.zeros(5, 1)
e0[0] = 1.0
one_hop = torch.sparse.mm(S_toy, e0)
two_hops = torch.sparse.mm(S_toy, one_hop)
```

```text
S e0     : [0.5   0.408 0.    0.    0.   ]
S (S e0) : [0.417 0.34  0.136 0.    0.   ]
```

After one multiplication, $S e_0$ is simply column 0 of $S$: only node 0 itself and its neighbour 1 received a share of the signal. After the second multiplication the signal has reached node 2:

$$
(S^2 e_0)_0 = \tfrac{1}{2} \cdot \tfrac{1}{2} + \tfrac{1}{\sqrt{6}} \cdot \tfrac{1}{\sqrt{6}} = \tfrac{5}{12} \approx 0.417, \qquad (S^2 e_0)_1 = \tfrac{1}{\sqrt{6}} \cdot \tfrac{1}{2} + \tfrac{1}{3} \cdot \tfrac{1}{\sqrt{6}} = \tfrac{5}{6\sqrt{6}} \approx 0.340, \qquad (S^2 e_0)_2 = \tfrac{1}{3} \cdot \tfrac{1}{\sqrt{6}} \approx 0.136.
$$

Nodes 3 and 4 remain zero: they are three and four steps away. This is the two-step radius of a two-layer GCN.

## 4. Two models

### 4.1 Dimensions

With hidden width $F_{\mathrm{hid}} = 16$ the parameters of both models have the same sizes:

| Object | Size | Meaning |
|---|---|---|
| $W^{(1)}$ | $F_{\mathrm{in}} \times F_{\mathrm{hid}}$ | weight of the first layer |
| $b^{(1)}$ | $F_{\mathrm{hid}}$ | bias of the first layer |
| $W^{(2)}$ | $F_{\mathrm{hid}} \times C$ | weight of the second layer |
| $b^{(2)}$ | $C$ | bias of the second layer |
| $H$ | $N \times F_{\mathrm{hid}}$ | hidden representations, one row per node |
| $Z$ | $N \times C$ | logits, one row per node |

For Cora this is $1433 \to 16 \to 7$, for Roman-empire $300 \to 16 \to 18$. The number of trainable values $F_{\mathrm{in}} F_{\mathrm{hid}} + F_{\mathrm{hid}} + F_{\mathrm{hid}} C + C$ is the same for the GCN and the MLP: 23063 on Cora, 59366 on CiteSeer, 8067 on PubMed and 5122 on Roman-empire. $S$ and $X$ are inputs, not parameters: the operator $S$ does not add a single trainable value to the GCN.

### 4.2 Forward pass

$\mathbf{1} \in \mathbb{R}^{N}$ is the vector of ones, so $\mathbf{1} b^{\top}$ is an $N \times F$ matrix each row of which equals $b^{\top}$. Adding it means adding the bias to every row.

$$
\text{GCN:} \qquad H = \mathrm{ReLU}\left(S \mathrm{dropout}(X) W^{(1)} + \mathbf{1} b^{(1)\top}\right), \qquad Z = S \mathrm{dropout}(H) W^{(2)} + \mathbf{1} b^{(2)\top}
$$

$$
\text{MLP:} \qquad H = \mathrm{ReLU}\left(\mathrm{dropout}(X) W^{(1)} + \mathbf{1} b^{(1)\top}\right), \qquad Z = \mathrm{dropout}(H) W^{(2)} + \mathbf{1} b^{(2)\top}
$$

Check the dimensions of the first GCN layer: $S$ ($N \times N$) is multiplied by $\mathrm{dropout}(X)$ ($N \times F_{\mathrm{in}}$) and by $W^{(1)}$ ($F_{\mathrm{in}} \times F_{\mathrm{hid}}$), which gives $N \times F_{\mathrm{hid}}$, the size of $H$.

The only difference is the multiplication by $S$ in each layer. This is easy to see when the formulas are written for a single node. The MLP applies the same function to each row separately:

$$
h_i = \mathrm{ReLU}\left(W^{(1)\top} \mathrm{dropout}(x_i) + b^{(1)}\right), \qquad z_i = W^{(2)\top} \mathrm{dropout}(h_i) + b^{(2)},
$$

and $z_i$ depends only on $x_i$. In the GCN the first layer mixes the transformed rows of node $i$ and its neighbours:

$$
h_i = \mathrm{ReLU}\left(\sum_{j} S_{ij} W^{(1)\top} \mathrm{dropout}(x_j) + b^{(1)}\right).
$$

Non-zero $S_{ij}$ occur only for $j = i$ and for the neighbours of $i$. After the second layer $z_i$ depends on the features of all nodes within two steps, as in the chain example.

### 4.3 Order of multiplications and the place of the bias

The GCN layer computes `torch.sparse.mm(S, X @ W)` and then adds the bias. In exact arithmetic the order of the products does not matter:

$$
S (X W) = (S X) W.
$$

In `float32` the two orders round the last digits differently, and their costs differ a lot. Computing $XW$ first gives an $N \times F_{\mathrm{out}}$ matrix, and the sparse multiplication needs about $\mathrm{nnz}(S) F_{\mathrm{out}}$ multiplications instead of $\mathrm{nnz}(S) F_{\mathrm{in}}$. For the first layer on Cora this is 16 columns instead of 1433, so the sparse part is about 90 times cheaper.

The bias is added **after** the aggregation, once per node. If it were added before the multiplication by $S$, the result would be

$$
S (X W + \mathbf{1} b^{\top}) = S (X W) + (S \mathbf{1}) b^{\top}.
$$

$`(S \mathbf{1})_i = \sum_{j} S_{ij}`$ is the sum of row $i$, and in general it is not equal to 1. In the chain of section 3.4 it is 0.908 for node 0 and 1.075 for node 1. The bias would then enter different nodes with different degree-dependent factors, and that would be a different layer. In the chosen variant the bias acts on all nodes in the same way, as in the MLP.

### 4.4 ReLU, dropout and logits

- **ReLU** sets the negative entries of the first-layer output to zero: $\mathrm{ReLU}(u) = \max(u, 0)$ elementwise (`torch.relu`). Without a nonlinearity the two layers would collapse into a single linear map.
- **Dropout** acts only in training mode (`model.train()`). Each entry of the layer input is set to zero with probability $p = 0.5$, and the remaining entries are multiplied by $1/(1 - p) = 2$, so the expected value of each entry does not change. In evaluation mode (`model.eval()`) dropout is the identity map: this is how the call `F.dropout(..., training=self.training)` works. Both models apply dropout at the same two places: before the first and before the second layer.
- **Logits.** The second layer returns $Z$ without softmax. The loss function of section 5 applies the softmax itself. The predicted class of node $i$ is $\arg\max_c Z_{ic}$, and a softmax would not change it, because it preserves the order of the numbers in a row.

### 4.5 Code: custom GCN layer and `torch.nn.Linear`

The custom layer stores $W$ in the same form as in the formulas:

```python
class GCNLayer(torch.nn.Module):
    # Own GCN layer without nonlinearity: S (X W) + b, with W of shape (in_features, out_features).

    def __init__(self, in_features, out_features):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.empty(in_features, out_features))
        self.bias = torch.nn.Parameter(torch.zeros(out_features))
        torch.nn.init.xavier_uniform_(self.weight)

    def forward(self, S, X):
        return torch.sparse.mm(S, X @ self.weight) + self.bias   # aggregate first, then add the bias
```

`X @ self.weight` is $XW$ ($N \times F_{\mathrm{out}}$). `torch.sparse.mm(S, ...)` multiplies by the sparse $S$ from the left. `+ self.bias` adds a vector of length $F_{\mathrm{out}}$ to every row according to PyTorch broadcasting rules – this is exactly $\mathbf{1} b^{\top}$.

The MLP uses the library layer:

```python
def linear_layer(in_features, out_features):
    # torch.nn.Linear: weight of shape (out_features, in_features), output X @ weight.T + bias.
    layer = torch.nn.Linear(in_features, out_features, bias=True)
    torch.nn.init.xavier_uniform_(layer.weight)
    torch.nn.init.zeros_(layer.bias)
    return layer
```

`torch.nn.Linear` stores its weight **transposed**, with shape `(out_features, in_features)`, and computes `X @ weight.T + bias`. The role of $W$ from the formulas is therefore played by `weight.T`, and the layer computes $XW + \mathbf{1} b^{\top}$ without $S$. For example, in the first MLP layer on Cora `layer1.weight` has shape `(16, 1433)`, while in the first GCN layer it has shape `(1433, 16)`.

**Initialization.** Both layers are explicitly initialized with `torch.nn.init.xavier_uniform_` for the weight and with zeros for the bias ([Glorot, Bengio, 2010](https://proceedings.mlr.press/v9/glorot10a.html)). Xavier uniform draws numbers from $U(-a, a)$ with

$$
a = \sqrt{\frac{6}{F_{\mathrm{in}} + F_{\mathrm{out}}}}.
$$

The formula is symmetric in $F_{\mathrm{in}}$ and $F_{\mathrm{out}}$, so a matrix and its transpose get the same bound, and both models use the same distribution. For the first layer on Cora $a = \sqrt{6/1449} \approx 0.064$, for the second $a = \sqrt{6/23} \approx 0.511$.

**Assembling the models.** Both models have the same structure: dropout → layer 1 → ReLU → dropout → layer 2.

```python
class TwoLayerGCN(torch.nn.Module):
    def forward(self, S, X):
        h = F.dropout(X, p=DROPOUT, training=self.training)
        h = torch.relu(self.layer1(S, h))                  # H = ReLU(S dropout(X) W1 + 1 b1^T)
        h = F.dropout(h, p=DROPOUT, training=self.training)
        return self.layer2(S, h)                           # Z = S dropout(H) W2 + 1 b2^T


class TwoLayerMLP(torch.nn.Module):
    def forward(self, X):
        h = F.dropout(X, p=DROPOUT, training=self.training)
        h = torch.relu(self.layer1(h))                     # H = ReLU(dropout(X) W1 + 1 b1^T)
        h = F.dropout(h, p=DROPOUT, training=self.training)
        return self.layer2(h)                              # Z = dropout(H) W2 + 1 b2^T
```

(Only the `forward` methods are shown; the constructors create `layer1` and `layer2` of the required sizes.) The function `model_inputs` gives the GCN the tuple `(S, X)` and the MLP only `(X,)`. The `forward` method of the MLP does not even accept $S$, so the graph cannot reach the MLP by accident.

**A shared seed does not mean identical random numbers.** Before each model is created, the Python, NumPy and PyTorch generators are reset to the seed of the pair (the function `set_seed`, [section 6](#6-training-loop-and-checkpoint-selection)). Both models get the same initialization scheme and the same dropout, but their random numbers do not coincide. For example, the constructor of `torch.nn.Linear` itself fills the weights with random numbers before the explicit call of `xavier_uniform_` and thereby advances the generator, while `GCNLayer` creates its weight with `torch.empty` without drawing random numbers. In addition, the weight matrices of the two models have transposed shapes. A shared seed makes a run reproducible and sets equal conditions, but it does not give "identical initial weights".

## 5. Loss function, gradients and Adam

### 5.1 Cross-entropy on the training nodes

Softmax turns the logits $z_i$ of node $i$ into class probabilities. The loss function is the mean negative logarithm of the probability of the correct class over the training nodes:

$$
\hat{p}_{ic} = \frac{\exp(Z_{ic})}{\sum_{c'} \exp(Z_{ic'})}, \qquad \mathcal{L} = -\frac{1}{\lvert V_{\mathrm{train}} \rvert} \sum_{i \in V_{\mathrm{train}}} \log \hat{p}_{i y_i}.
$$

The code:

```python
def masked_cross_entropy(logits, y, mask):
    return F.cross_entropy(logits[mask], y[mask])          # mean over the selected nodes, softmax inside
```

`F.cross_entropy` takes logits, applies the softmax itself in a numerically stable form and averages over the selected rows. Only the labels selected by the training mask enter $\mathcal{L}$. The same function with the validation mask gives the validation loss of section 6.

A useful reference point: if the predicted probabilities are uniform over all $C$ classes, the cross-entropy equals $\ln C$; this gives a reference value for the start of training, $\mathcal{L} \approx \ln C$. For Cora this is $\ln 7 \approx 1.95$, for Roman-empire $\ln 18 \approx 2.89$. The saved loss curves in [section 9](#9-training-curves-and-paired-differences) start close to these values.

### 5.2 Parameter gradients

Let us name the intermediate matrices of a GCN training pass. $\widetilde{X} = \mathrm{dropout}(X)$ and $\widetilde{H} = \mathrm{dropout}(H)$ use the dropout masks drawn in this pass:

$$
P = S \widetilde{X} W^{(1)} + \mathbf{1} b^{(1)\top}, \qquad H = \mathrm{ReLU}(P), \qquad Z = S \widetilde{H} W^{(2)} + \mathbf{1} b^{(2)\top}.
$$

PyTorch autograd (`loss.backward()`) applies the chain rule from the loss function to the parameters. Let $e_{y_i}$ denote the indicator vector of class $y_i$. Then the gradient with respect to the logits has the rows

$$
\frac{\partial \mathcal{L}}{\partial z_i} = \frac{1}{\lvert V_{\mathrm{train}} \rvert} \left(\hat{p}_i - e_{y_i}\right) \quad \text{for } i \in V_{\mathrm{train}}, \qquad \frac{\partial \mathcal{L}}{\partial z_i} = 0 \quad \text{otherwise}.
$$

The meaning is simple: the gradient pushes the probability of the correct class up and the others down, and it is non-zero only for training nodes. Collect these rows into the matrix $G_Z \in \mathbb{R}^{N \times C}$. Backpropagation through the product $SM$ multiplies the gradient by $S^{\top}$, and $S^{\top} = S$, therefore

$$
\frac{\partial \mathcal{L}}{\partial W^{(2)}} = (S \widetilde{H})^{\top} G_Z, \qquad \frac{\partial \mathcal{L}}{\partial b^{(2)}} = G_Z^{\top} \mathbf{1}, \qquad G_{\widetilde{H}} = S G_Z W^{(2)\top}.
$$

Dimensions: $(S \widetilde{H})^{\top}$ has size $F_{\mathrm{hid}} \times N$, $G_Z$ is $N \times C$, and their product $F_{\mathrm{hid}} \times C$ matches the size of $W^{(2)}$. $G_{\widetilde{H}}$ has size $N \times F_{\mathrm{hid}}$, like $\widetilde{H}$.

Next, $G_P$ is obtained from $G_{\widetilde{H}}$ by elementwise multiplication with the same dropout mask, with factor 2, and with the ReLU derivative $[P > 0]$ (1 where $P > 0$ and 0 elsewhere). Finally,

$$
\frac{\partial \mathcal{L}}{\partial W^{(1)}} = (S \widetilde{X})^{\top} G_P = \sum_{i} \sum_{j} S_{ij} \widetilde{x}_j g_i^{\top}, \qquad \frac{\partial \mathcal{L}}{\partial b^{(1)}} = G_P^{\top} \mathbf{1},
$$

where $g_i^{\top}$ is row $i$ of $G_P$ and $`\widetilde{x}_j^{\top}`$ is row $`j`$ of $`\widetilde{X}`$. Each term $`\widetilde{x}_j g_i^{\top}`$ is an $`F_{\mathrm{in}} \times F_{\mathrm{hid}}`$ matrix, like $W^{(1)}$. For the MLP the same formulas hold with $S$ replaced by the identity matrix $I$. In `torch.nn.Linear` the stored gradient is transposed, in accordance with the shape of its weight.

**What this means.**

- **MLP.** $G_Z$ is non-zero only in the rows of training nodes, and without $S$ the rows are not mixed. Therefore $g_i \neq 0$ only for $i \in V_{\mathrm{train}}$, and $\partial \mathcal{L} / \partial W^{(1)} = \sum_{i \in V_{\mathrm{train}}} \widetilde{x}_i g_i^{\top}$. Only the features of the training nodes shape the gradients.
- **GCN.** $G_{\widetilde{H}} = S G_Z W^{(2)\top}$ carries the error signal of a training node to its neighbours, so $g_i$ can be non-zero for nodes one step away from a training node. In the sum $\sum_{i} \sum_{j} S_{ij} \widetilde{x}_j g_i^{\top}$ every such receiver $i$ adds the feature rows $\widetilde{x}_j$ of **its own** neighbours $j$. As a result, the parameter gradients are affected by the features of all nodes within **two steps** of the training nodes, although only the labels of the training nodes are used.
- **The features stay fixed.** $X$ and $S$ are inputs that do not require gradients: autograd does not compute their gradients, and the optimizer receives only $W^{(1)}, b^{(1)}, W^{(2)}, b^{(2)}$. Training changes the parameters, not the data. The features of neighbours act only through the parameter gradients.

### 5.3 Adam and weight decay

`optimizer.step()` updates each parameter tensor $\theta$ elementwise, using its gradient $g_t$ at step $t$ ([Kingma, Ba, 2015](https://arxiv.org/abs/1412.6980)):

$$
m_t = \beta_1 m_{t-1} + (1 - \beta_1) g_t, \qquad v_t = \beta_2 v_{t-1} + (1 - \beta_2) g_t^2, \qquad \theta_t = \theta_{t-1} - \eta \frac{m_t / (1 - \beta_1^t)}{\sqrt{v_t / (1 - \beta_2^t)} + \epsilon},
$$

with $\eta = 0.01$ and the PyTorch defaults $\beta_1 = 0.9$, $\beta_2 = 0.999$, $\epsilon = 10^{-8}$, $m_0 = v_0 = 0$. Here $g_t$ is the gradient of the current step, not a row of $G_P$ from section 5.2.

How to read the formula:

- $m_t$ is an exponential moving average of the gradient, an estimate of the first moment; $v_t$ is the same average of the squared gradient, an estimate of the uncentred second moment.
- The factors $1 - \beta_1^t$ and $1 - \beta_2^t$ correct the bias of both estimates towards zero caused by the zero start.
- Dividing the corrected first moment by the square root of the corrected second moment adapts the step of each entry separately. An entry with large gradients does not automatically get a large step. The step becomes small where the gradient often changes sign: its moving average is then small compared with its root-mean-square value.
- $\eta$ sets the overall scale of the updates, but it is not the size of each individual step.

**Weight decay.** For $W^{(1)}$ the optimizer first adds the term $\lambda W^{(1)}$ with $\lambda = 0.0005$ to $g_t$. This is the gradient of the penalty $\tfrac{\lambda}{2} \lVert W^{(1)} \rVert_F^2$, which pulls large weights towards zero. It is the classical L2 weight decay inside `torch.optim.Adam`, not the decoupled weight decay of AdamW. To make the penalty act only on the weight of the first layer, `make_optimizer` creates two parameter groups:

```python
def make_optimizer(model):
    return torch.optim.Adam([
        {"params": [model.layer1.weight], "weight_decay": WEIGHT_DECAY_FIRST},
        {"params": [model.layer1.bias, model.layer2.weight, model.layer2.bias], "weight_decay": 0.0},
    ], lr=LR)
```

The names `layer1` and `layer2` are the same in both models, so one function works for both the GCN and the MLP.

`set_seed(seed)` resets the `random`, `numpy` and `torch` generators to one number. It is called before each model is created.

### 5.4 Example: which features reach the gradient

The cell checks the conclusions of section 5.2 on the chain from section 3.4. There is a single training node, node 0. The features are random, of size $5 \times 3$, and the models are tiny: $3 \to 4 \to 2$.

```python
def grad_first_weight(kind, X):
    set_seed(0)                                             # the same toy parameters for every call
    model = MODEL_CLASSES[kind](3, 4, 2)
    model.eval()                                            # dropout off: an exact comparison
    inputs = (S_toy, X) if kind == "GCN" else (X,)
    masked_cross_entropy(model(*inputs), y_toy, train_toy).backward()
    return model.layer1.weight.grad.clone()
```

How the check works:

- `set_seed(0)` inside the function gives the same initial parameters at every call, so differences between gradients are caused only by the features.
- `model.eval()` turns dropout off. Otherwise random masks would make the comparison inexact.
- The cell adds 1 to the features of one node (1, 2, 3 or 4), recomputes $\partial \mathcal{L} / \partial W^{(1)}$ and compares it with the original using `torch.equal`, that is, exactly, down to the last bit.

The output:

```text
 changed node  hops from node 0  GCN gradient changes  MLP gradient changes
            1                 1                  True                 False
            2                 2                  True                 False
            3                 3                 False                 False
            4                 4                 False                 False

X requires grad: False | X has a gradient: False | X unchanged: True
```

How to read it (in the chain the node number equals the distance to node 0, so the first two columns coincide):

- **GCN, nodes 1 and 2.** The gradient changed, as section 5.2 predicts. $G_Z$ is non-zero only in row 0. The signal moves into rows 0 and 1 of $G_{\widetilde{H}}$, because $S_{10} \neq 0$. In the sum $\sum_{i} \sum_{j} S_{ij} \widetilde{x}_j g_i^{\top}$ receiver 1 adds the features of its neighbours, including node 2. The same radius is visible in the forward pass: $z_0$ depends on $h_0$ and $h_1$, and $h_1$ on $x_0$, $x_1$ and $x_2$.
- **GCN, nodes 3 and 4.** The gradient matched bit for bit: these nodes are more than two steps away, and their features enter neither the forward pass for $z_0$ nor the sum for the gradient.
- **MLP.** None of the changes affects the gradient: $z_0$ depends only on $x_0$.
- **The last line.** $X$ has no `requires_grad` flag, no gradient was computed for it, and the tensor itself did not change. The data are a fixed input.

## 6. Training loop and checkpoint selection

### One epoch

Both models are trained by the same loop `train_run`. The model inputs are passed to it as the tuple `inputs`. Each epoch is one step on the whole graph (full batch):

1. `model.train()`, `optimizer.zero_grad()`, a forward pass with dropout, $\mathcal{L}$ on the training mask. This value is stored as `train_loss_step`.
2. `loss.backward()` computes the gradients of section 5.2, and `optimizer.step()` performs the Adam step of section 5.3.
3. `evaluate`, in `model.eval()` mode and under `torch.no_grad()`, computes the loss and accuracy on the training nodes (`train_loss_eval`, `train_acc_eval`) and on the validation nodes (`val_loss`, `val_acc`). Dropout is off here, and no gradients are built.

```python
@torch.no_grad()
def evaluate(model, inputs, y, masks):
    model.eval()
    logits = model(*inputs)
    return {part: (masked_cross_entropy(logits, y, m).item(), accuracy(logits, y, m)) for part, m in masks.items()}
```

Accuracy is the share of the nodes of a mask for which $\arg\max_c Z_{ic}$ equals $y_i$:

```python
def accuracy(logits, y, mask):
    return (logits[mask].argmax(dim=1) == y[mask]).float().mean().item()
```

Note that `train_loss_step` is computed with dropout and **before** the optimizer step, while `train_loss_eval` is computed without dropout and **after** the step. This is why the training loss with dropout is noisy in the plots ([section 9](#9-training-curves-and-paired-differences)).

### Checkpoint selection by validation loss

Let $\ell_t$ be the validation cross-entropy after epoch $t$. An epoch is saved only if

$$
\ell_t < \min_{s < t} \ell_s,
$$

that is, only on a **strict** decrease. In case of a tie the earlier checkpoint is kept. The code:

```python
if ev["val"][0] < best_val:                          # strict decrease only; a tie keeps the earlier one
    best_val, best_epoch, wait = ev["val"][0], epoch, 0
    best_state = copy.deepcopy(model.state_dict())     # independent copy of the parameters
else:
    wait += 1
    if wait >= PATIENCE:
        break
```

After the loop:

```python
model.load_state_dict(best_state)                          # restore the selected checkpoint
```

The roles of the parts:

- **Validation loss, not validation accuracy.** Accuracy changes in steps (by 0.2 p.p. on the 500 validation nodes of Planetoid) and often stays flat. Cross-entropy is continuous and registers that the model has become more confident in its correct answers even if the number of correct answers has not changed.
- **`best_val`** starts at `math.inf`, so the first epoch is always saved.
- **`copy.deepcopy`.** `state_dict()` returns a dictionary of tensors that share memory with the live parameters of the model. Without a deep copy the next optimizer steps would overwrite the "saved" values. The copy is an independent snapshot of the four parameter tensors at the best epoch.
- **`wait` and patience.** The counter counts the epochs since the last save. When it reaches 100, training stops; otherwise it continues up to 1000 epochs. When training stops by patience, the number of epochs run is exactly 100 more than the best epoch: for example, `(607 / 707)` in the table of section 8.
- **Restoring.** `load_state_dict(best_state)` returns the weights of the best epoch to the model. The last 100 epochs (or fewer if the limit is reached) serve only to make sure that no further improvement comes; their weights are not used.

### The single test evaluation

`train_run` receives only the training and validation masks, so the test nodes are not accessible inside the loop. The test mask is used by `run_one`, exactly once, after the checkpoint is restored:

```python
def run_one(kind, graph, pair_key):
    seed, masks = graph["splits"][pair_key]
    set_seed(seed)                                             # the seed of the pair, before the model is created
    model = MODEL_CLASSES[kind](graph["X"].size(1), HIDDEN, graph["num_classes"])
    optimizer = make_optimizer(model)
    inputs = model_inputs(kind, graph)
    ...
    history, best_epoch = train_run(model, optimizer, inputs, graph["y"], masks["train"], masks["val"])
    ...
    ev = evaluate(model, inputs, graph["y"], {"val": masks["val"], "test": masks["test"]})  # the one test evaluation
```

(The ellipses replace the lines that measure time and assemble the result dictionary.) The order matters: seed → new model → new optimizer → training → restoring → one test evaluation. If the test accuracy were watched during training and used to pick the epoch, it would no longer be an honest estimate on unseen data. The history of the training and validation metrics is kept in memory for the plots of section 9.

## 7. Runs

### Graph sizes

First the four graphs are loaded, and $S$ is built once for each. The table shows the sizes that enter the formulas:

```text
dataset             N  F_in   C   nnz(S)  |V_train|  |V_val|  |V_test|  pairs
Cora             2708  1433   7    13264        140      500      1000  5
CiteSeer         3327  3703   6    12431        120      500      1000  5
PubMed          19717   500   3   108365         60      500      1000  5
Roman-empire    22662   300  18    88516      11331     5665      5666  10
```

What it shows:

- **$\mathrm{nnz}(S) = N + 2m$**, where $m$ is the number of undirected edges without self-loops: $N$ diagonal entries from the self-loops plus two entries per edge. Hence $m = (\mathrm{nnz}(S) - N)/2$: 5278 for Cora, 4552 for CiteSeer, 44324 for PubMed and 32927 for Roman-empire. The mean degree $2m/N$ of Roman-empire is about 2.9.
- **The labelled share differs strongly.** Planetoid has 20 training nodes per class: $140 = 20 \cdot 7$, $120 = 20 \cdot 6$, $60 = 20 \cdot 3$. This is about 5.2 % of the nodes of Cora, 3.6 % of CiteSeer and 0.3 % of PubMed. Roman-empire has 11331 training nodes, exactly half of the graph.
- For Roman-empire the mask sizes of the first split are printed; the other splits have their own node sets.

### Training runs

```python
RUNS = []
for name in DATASETS:
    g = GRAPHS[name]
    for pair_key in g["splits"]:
        for kind in MODELS:
            RUNS.append(run_one(kind, g, pair_key))
```

For each pair key the GCN and the MLP are trained in turn with the seed of the pair. The output:

```text
Cora: 10 runs in 10.3 min
CiteSeer: 10 runs in 47.2 min
PubMed: 10 runs in 19.1 min
Roman-empire: 20 runs in 69.3 min
total: 50 trainings, each with one test evaluation after the restore
```

The time depends on the machine. It does not indicate the size of a graph: CiteSeer took longer than PubMed although it has almost six times fewer nodes. The likely reasons are visible in the tables: the dense feature matrix of CiteSeer, $3327 \times 3703$, contains about 12.3 million numbers against about 9.9 million for PubMed ($19717 \times 500$), and the runs on CiteSeer go through more epochs ([section 8](#8-per-pair-results-and-summary)). The time of the individual parts of the computation was not measured separately.

## 8. Per-pair results and summary

### Difference in percentage points

For a pair with test accuracies $`\mathrm{acc}_{\mathrm{GCN}}`$ and $`\mathrm{acc}_{\mathrm{MLP}}`$ (fractions between 0 and 1) the difference in percentage points (p.p.) is

$$
\Delta = 100 \left(\mathrm{acc}_{\mathrm{GCN}} - \mathrm{acc}_{\mathrm{MLP}}\right).
$$

$\Delta > 0$ means that the GCN classified more test nodes correctly than the MLP of the same pair. Percentage points are a difference of percentages, not a relative change: 82 % against 57 % is +25 p.p., not "44 % better".

It helps to translate p.p. into numbers of nodes. Planetoid has 1000 test nodes, so 0.1 p.p. is one node, and $\Delta = +25.10$ means that the GCN classified 251 more nodes correctly. Roman-empire has about 5666 test nodes (that many in split 0), and one node is about 0.018 p.p.

### Per-pair table

In brackets: best epoch / number of epochs run:

| Dataset | Pair | GCN, % | GCN, epochs | MLP, % | MLP, epochs | $\Delta$, p.p. |
|---|---|---:|---:|---:|---:|---:|
| Cora | seed 0 | 82.00 | 607 / 707 | 56.90 | 312 / 412 | +25.10 |
| Cora | seed 1 | 83.10 | 532 / 632 | 58.50 | 449 / 549 | +24.60 |
| Cora | seed 2 | 82.20 | 647 / 747 | 59.00 | 267 / 367 | +23.20 |
| Cora | seed 3 | 81.80 | 570 / 670 | 58.60 | 359 / 459 | +23.20 |
| Cora | seed 4 | 82.10 | 690 / 790 | 58.10 | 242 / 342 | +24.00 |
| CiteSeer | seed 0 | 70.80 | 734 / 834 | 55.50 | 547 / 647 | +15.30 |
| CiteSeer | seed 1 | 70.50 | 969 / 1000 | 56.00 | 654 / 754 | +14.50 |
| CiteSeer | seed 2 | 70.40 | 796 / 896 | 55.80 | 721 / 821 | +14.60 |
| CiteSeer | seed 3 | 70.60 | 613 / 713 | 54.60 | 354 / 454 | +16.00 |
| CiteSeer | seed 4 | 70.80 | 579 / 679 | 55.50 | 494 / 594 | +15.30 |
| PubMed | seed 0 | 79.60 | 280 / 380 | 73.60 | 133 / 233 | +6.00 |
| PubMed | seed 1 | 79.80 | 312 / 412 | 72.50 | 166 / 266 | +7.30 |
| PubMed | seed 2 | 79.10 | 303 / 403 | 72.80 | 210 / 310 | +6.30 |
| PubMed | seed 3 | 79.50 | 268 / 368 | 73.20 | 174 / 274 | +6.30 |
| PubMed | seed 4 | 79.30 | 325 / 425 | 71.90 | 138 / 238 | +7.40 |
| Roman-empire | split 0 | 46.51 | 988 / 1000 | 61.12 | 902 / 1000 | −14.61 |
| Roman-empire | split 1 | 46.05 | 955 / 1000 | 61.31 | 549 / 649 | −15.27 |
| Roman-empire | split 2 | 44.79 | 999 / 1000 | 61.24 | 751 / 851 | −16.45 |
| Roman-empire | split 3 | 44.35 | 966 / 1000 | 60.66 | 671 / 771 | −16.31 |
| Roman-empire | split 4 | 43.63 | 976 / 1000 | 61.01 | 832 / 932 | −17.38 |
| Roman-empire | split 5 | 44.99 | 989 / 1000 | 61.26 | 879 / 979 | −16.27 |
| Roman-empire | split 6 | 45.31 | 986 / 1000 | 61.10 | 815 / 915 | −15.80 |
| Roman-empire | split 7 | 44.60 | 985 / 1000 | 61.35 | 884 / 984 | −16.75 |
| Roman-empire | split 8 | 45.50 | 999 / 1000 | 59.94 | 879 / 979 | −14.44 |
| Roman-empire | split 9 | 46.49 | 979 / 1000 | 61.17 | 828 / 928 | −14.68 |

How to read the epoch columns:

- **Epochs run = best + 100** – training was stopped by patience. All runs on Cora and PubMed ended this way.
- **Epochs run = 1000** – the epoch limit was reached. This applies to 12 of the 50 runs: all ten GCN runs on Roman-empire, one MLP run on Roman-empire (split 0) and one GCN run on CiteSeer (seed 1). For the ten GCN runs on Roman-empire the best epoch is 955–999, that is, the validation loss kept improving almost to the very end. What this means is discussed in [section 10](#10-what-can-be-concluded-and-where-the-limits-are).
- On Planetoid the MLP stops earlier than the GCN of the same pair in all fifteen pairs: its validation loss stops improving earlier.

### Summary: mean ± sample standard deviation

For each dataset the mean and the sample standard deviation (SD) are computed over its $n$ pairs:

$$
\bar{\Delta} = \frac{1}{n} \sum_{k=1}^{n} \Delta_k, \qquad s_{\Delta} = \sqrt{\frac{1}{n - 1} \sum_{k=1}^{n} \left(\Delta_k - \bar{\Delta}\right)^2}.
$$

The same divisor $n - 1$ (`ddof=1` in NumPy) is used for the accuracies as well:

```python
def mean_sd(values):
    a = np.asarray(values, dtype=np.float64)
    return a.mean(), a.std(ddof=1)
```

The divisor $n - 1$ instead of $n$ corrects the estimate of the variance: with the divisor $n$ it is systematically too low, and the more so the smaller $n$ is. The SD is obtained by taking the square root of this variance estimate. By default `np.std` divides by $n$, so `ddof=1` is set explicitly.

```text
Summary per dataset (mean ± sample SD, ddof=1)
dataset        pairs      GCN acc (%)      MLP acc (%)    Δ GCN − MLP (p.p.)  pairs Δ > 0
Cora               5     82.24 ± 0.50     58.22 ± 0.80        +24.02 ± 0.84        5/5
CiteSeer           5     70.62 ± 0.18     55.48 ± 0.54        +15.14 ± 0.61        5/5
PubMed             5     79.46 ± 0.27     72.80 ± 0.65         +6.66 ± 0.64        5/5
Roman-empire      10     45.22 ± 0.94     61.02 ± 0.43        -15.80 ± 1.01       0/10
```

Three remarks on reading it:

- **The mean $\Delta$ equals the difference of the mean accuracies**, because the mean is linear: $82.24 - 58.22 = 24.02$, $45.22 - 61.02 = -15.80$.
- **The SD of $\Delta$ is computed over the pairs, not from the SDs of the two models.** The variance of a difference equals $s_{\mathrm{GCN}}^2 + s_{\mathrm{MLP}}^2 - 2 \mathrm{cov}$ and depends on how the results of the two models of a pair are related. Therefore $s_{\Delta}$ is taken directly from the five or ten values $\Delta_k$.
- **The last column** counts the pairs with $\Delta > 0$. 5/5 and 0/10 mean that all pairs of a dataset gave a difference of the same sign. This describes these runs; it is not a statistical test.

## 9. Training curves and paired differences

### 9.1 Training and validation curves

For each dataset there is one figure with four panels showing all runs of both models. The GCN is drawn in blue, the MLP in orange, one thin line per seed or split.

| Panel | What it shows | History key |
|---|---|---|
| Top left | training loss with dropout, on which the step was made | `train_loss_step` |
| Top right | validation loss, by which the checkpoint is selected | `val_loss` |
| Bottom left | training accuracy without dropout | `train_acc_eval` |
| Bottom right | validation accuracy without dropout | `val_acc` |

A **dot** marks the selected epoch of a run: on the top-right panel it is the minimum of the validation-loss line. A line ends 100 epochs after its dot unless the run reached 1000 epochs. **There are no test curves:** the test nodes were not evaluated during training.

```python
ax.plot([r["best_epoch"]], [hist[r["best_epoch"] - 1][key]], "o", color=COLORS[r["model"]],
        markersize=3)
```

Epochs are numbered from 1 and the history list from 0, hence `best_epoch - 1`.

What the figures show (values read approximately from the plots):

- **Cora, CiteSeer, PubMed.** The training accuracy of both models quickly approaches 1.0: both models memorize the 60–140 training nodes. The difference appears on the validation nodes. The validation loss of the GCN goes much lower: on Cora about 0.65–0.7 against 1.25–1.35 for the MLP, on PubMed about 0.53 against 0.66–0.68. The validation accuracy of the GCN stays around 0.80 on Cora, 0.70 on CiteSeer and 0.80 on PubMed; for the MLP it is roughly 0.57–0.61, 0.55 and 0.71 respectively. That is, both models fit the training nodes equally well, but the GCN generalizes better to the other nodes.
- **Roman-empire.** The training accuracy of both models starts together at a low level. After the initial phase of the first few dozen epochs the MLP rises much faster, and from then on the training accuracy of the GCN stays clearly below that of the MLP until the end of the curves: roughly 0.46 against 0.62. The disadvantage of the GCN is visible already on the nodes it learns from. The validation loss of the GCN is still slowly decreasing at epoch 1000, and all blue dots lie at the right edge.
- **The noisy training loss** on the top-left panel is a consequence of dropout: every step sees its own random mask. The bottom panels are computed without dropout and are therefore smoother.
- The initial loss values are close to $\ln C$: about 1.95 for Cora, 1.79 for CiteSeer ($\ln 6$), 1.10 for PubMed ($\ln 3$) and 2.89 for Roman-empire ($\ln 18$).

### 9.2 Paired differences

The last plot shows one dot per pair: its difference $\Delta$ in p.p. The black bar is the mean $\bar{\Delta}$ of the dataset, and the red dashed line marks $\Delta = 0$. Dots above the line are pairs in which the GCN is more accurate.

The plot shows four compact clouds: Cora around +24, CiteSeer around +15, PubMed around +7 and Roman-empire around −16. The spread within each cloud (from the smallest to the largest difference, at most 2.94 p.p., for Roman-empire) is much smaller than the distance between the clouds and the distance to zero. This is why the sign of the difference is the same in all pairs of each dataset.

## 10. What can be concluded and where the limits are

All numbers below come from the outputs of sections 7 and 8.

### Observations

On the three Planetoid graphs the GCN is more accurate than the MLP in every pair; on Roman-empire the MLP is more accurate on all ten splits. Each mean difference is the gap between two mean accuracies:

| Dataset | GCN, % | MLP, % | $\bar{\Delta}$, p.p. |
|---|---:|---:|---:|
| Cora | 82.24 | 58.22 | +24.02 |
| CiteSeer | 70.62 | 55.48 | +15.14 |
| PubMed | 79.46 | 72.80 | +6.66 |
| Roman-empire | 45.22 | 61.02 | −15.80 |

### A smaller gain does not mean a weaker GCN

The gain $\bar{\Delta}$ is a difference of two numbers, so it depends both on the accuracy of the GCN and on the accuracy of the MLP. The difference between the gains of two datasets splits into a GCN contribution and an MLP contribution:

$$
\bar{\Delta}_{\mathrm{Cora}} - \bar{\Delta}_{\mathrm{PubMed}} = \left(\bar{a}^{\mathrm{GCN}}_{\mathrm{Cora}} - \bar{a}^{\mathrm{GCN}}_{\mathrm{PubMed}}\right) - \left(\bar{a}^{\mathrm{MLP}}_{\mathrm{Cora}} - \bar{a}^{\mathrm{MLP}}_{\mathrm{PubMed}}\right),
$$

where $\bar{a}$ is a mean test accuracy in percent. Substituting the numbers:

$$
24.02 - 6.66 = 17.36 = (82.24 - 79.46) - (58.22 - 72.80) = 2.78 - (-14.58).
$$

The GCN means on Cora and PubMed differ by only 2.78 p.p., while the MLP is 14.58 p.p. more accurate on PubMed than on Cora. So in the arithmetic decomposition about 84 % of the difference between the gains ($14.58 / 17.36$) comes from the higher accuracy of the MLP on PubMed, not from a weaker GCN. The GCN reaches almost the same accuracy on PubMed as on Cora; the gain is smaller because the MLP of the same configuration reaches 72.80 % on PubMed.

The same decomposition for the two other combinations:

| Comparison | Difference of $\bar{\Delta}$ | GCN contribution | MLP contribution (with minus sign) |
|---|---:|---:|---:|
| Cora − PubMed | 17.36 | 82.24 − 79.46 = 2.78 | −(58.22 − 72.80) = 14.58 |
| CiteSeer − PubMed | 8.48 | 70.62 − 79.46 = −8.84 | −(55.48 − 72.80) = 17.32 |
| Cora − CiteSeer | 8.88 | 82.24 − 70.62 = 11.62 | −(58.22 − 55.48) = −2.74 |

- **CiteSeer versus PubMed.** The GCN on CiteSeer is 8.84 p.p. **lower** than on PubMed, and yet the gain on CiteSeer is larger. The reason is that the MLP on CiteSeer is even lower, by 17.32 p.p.
- **Cora versus CiteSeer.** Here it is the other way round: the MLP is almost equally accurate on the two graphs (a difference of 2.74 p.p.), while the GCN is 11.62 p.p. more accurate on Cora. The difference between the gains of this pair comes mainly from the GCN side.

These are arithmetic identities: they show which parts the difference consists of, but they do not explain why one model is more accurate on one graph than on another.

### Why Roman-empire is interesting

Roman-empire is the only graph on which graph convolution in this configuration **hurts**. Observations:

- **Same sign on every split.** The difference GCN − MLP is negative on all ten official splits, while its magnitude varies: $\Delta$ ranged from −17.38 to −14.44 p.p., with $s_{\Delta} = 1.01$. The sign of the result does not depend on which official split is taken; its size does.
- **The disadvantage appears already on the training nodes.** The training accuracy of the GCN is roughly 0.46 against 0.62 for the MLP: the GCN lags behind already on the nodes it learns from. A lower training accuracy by itself does not establish the cause of this disadvantage and does not rule out overfitting.
- **Share of training nodes.** On Roman-empire half of the nodes belong to the training mask, a share two orders of magnitude larger than on PubMed. The experiment does not vary this share, so it cannot determine how the share of training nodes affected the difference between the models.
- **The node's own features are enough for a substantial accuracy.** The MLP reaches 61.02 % from the word vectors alone, against 45.22 % for the GCN. This is the accuracy of one particular model, not a measure of how much information about the syntactic role the features contain.

Beyond this begin the **hypotheses**, which this notebook does not test:

- **Low homophily.** The data overview of stage 05 of this project measured an edge homophily (the share of edges whose two ends have the same class) of 0.05 for Roman-empire against 0.74–0.81 for the Planetoid graphs. Averaging with neighbours of other classes plausibly hurts the GCN. The mechanism is visible in the formulas: for a node with the mean degree of about 2.9, its own row enters the mixture with weight $`S_{ii} = 1/\widetilde{d}_i`$, of the order of 1/4, and the rows of its neighbours with weights $`S_{ij} = 1/\sqrt{\widetilde{d}_i \widetilde{d}_j}`$. With symmetric normalization the weights of a row of $S$ can sum to a value other than one ([section 3](#3-the-graph-operator)), so they are not shares of one whole. Still, when the neighbours have comparable degrees, their total weight is clearly larger than the node's own weight, and the neighbours almost always belong to another class. However, the datasets also differ in the kind of features (bag of words, TF/IDF, fastText vectors), in how the graph was built, in the number of classes and in the labelled share (50 % of the nodes against 20 per class). The comparison of the four graphs therefore does not isolate homophily as the cause.
- **Oversmoothing** (the smoothing of features under repeated averaging). A low training accuracy by itself does not prove it, all the more in a model with only two layers. Other possible explanations: an untuned learning rate or width, the epoch budget, the averaging of features of neighbours with other labels. None of them was tested here.
- **Configuration.** The result refers to this fixed, simple two-layer GCN without tuned settings. Other architectures and tuned hyperparameters may give a different relation between the models on Roman-empire. The obtained difference cannot be carried over to graph neural networks in general.

### What the SD describes

- **Planetoid.** All pairs use one public mask, so the SD over seeds 0–4 describes only the effect of initialization and dropout. For example, on Cora the GCN SD of 0.50 p.p. is about five test nodes. These numbers say nothing about how much the result would depend on a different choice of train/val/test.
- **Roman-empire.** Split $i$ is trained with seed $i$, so split and seed change together, and their effects are combined in one SD. They cannot be separated with these runs.
- **In both cases** the SD describes the spread of these particular runs. No confidence intervals or significance tests were computed. With $n = 5$ the SD estimate itself is also imprecise.

### The epoch limit does not confirm convergence

12 of the 50 runs stopped at the limit of 1000 epochs rather than by patience: all ten GCN runs on Roman-empire, one MLP run on Roman-empire and one GCN run on CiteSeer. Stopping at the limit only means that the budget was used up, not that the model converged. For the GCN on Roman-empire the validation loss was still slowly decreasing at the end, and the best epoch is one of the last. For these runs the checkpoint is the best one **within this budget**. How much the accuracy would change with longer training, and whether the gap to the MLP would narrow, cannot be said from these data.

Stopping by patience does not prove that the best possible result was found either. It only records that the validation loss did not improve for 100 consecutive epochs.

### Shared settings and honest evaluation

- **One set of settings for both models** makes the comparison controlled, but it may be suboptimal for each model and each dataset. Nothing was tuned, and other settings could change $\Delta$.
- **Selection and test.** Every checkpoint was selected on validation cross-entropy only. Each of the 50 test accuracies was computed once, after the restore. No setting was changed after a test value became known. All 25 pairs are included in the results.

## References

- **GCN:** T. N. Kipf, M. Welling. *Semi-supervised classification with graph convolutional networks.* ICLR 2017, [arXiv:1609.02907](https://arxiv.org/abs/1609.02907).
- **Planetoid splits:** Z. Yang, W. W. Cohen, R. Salakhutdinov. *Revisiting semi-supervised learning with graph embeddings.* ICML 2016, [arXiv:1603.08861](https://arxiv.org/abs/1603.08861).
- **Roman-empire:** O. Platonov, D. Kuznedelev, M. Diskin, A. Babenko, L. Prokhorenkova. *A critical look at the evaluation of GNNs under heterophily: are we really making progress?* ICLR 2023, [arXiv:2302.11640](https://arxiv.org/abs/2302.11640).
- **fastText word vectors:** E. Grave, P. Bojanowski, P. Gupta, A. Joulin, T. Mikolov. *Learning word vectors for 157 languages.* LREC 2018, [ACL Anthology L18-1550](https://aclanthology.org/L18-1550/).
- **Xavier initialization:** X. Glorot, Y. Bengio. *Understanding the difficulty of training deep feedforward neural networks.* AISTATS 2010, [PMLR v9](https://proceedings.mlr.press/v9/glorot10a.html).
- **Optimizer:** D. P. Kingma, J. Ba. *Adam: a method for stochastic optimization.* ICLR 2015, [arXiv:1412.6980](https://arxiv.org/abs/1412.6980).
- **Data readers:** PyTorch Geometric 2.8.1, the classes `torch_geometric.datasets.Planetoid` and `torch_geometric.datasets.HeterophilousGraphDataset`, [documentation](https://pytorch-geometric.readthedocs.io/en/2.8.1/).

## Execution environment

The notebook was executed in Google Colab: Python 3.13.18, PyTorch 2.14.1+cpu, PyG 2.8.1, NumPy 2.4.6, Matplotlib 3.10.0; CPU, `float32`, one PyTorch thread. The total time is 146.2 minutes, printed by the last cell. The timer starts after the imports and includes dataset loading and training; the installation of PyG in the first cell happens before the timer starts. The final run includes all 25 pairs, 50 training runs and one test evaluation per model and run after the checkpoint is restored.

## Summary: what is established and what remains open

**Established in these runs.** With identical settings the two-layer GCN is more accurate than the two-layer MLP on Cora (+24.02 p.p.), CiteSeer (+15.14) and PubMed (+6.66) in all pairs, and less accurate on Roman-empire (−15.80) on all ten official splits. The arithmetic decomposition shows that the difference between the gains on the citation graphs consists to a large extent of the difference in MLP accuracy: for example, 14.58 of the 17.36 p.p. between Cora and PubMed. This is a decomposition of a difference, not a measurement: in this experiment the accuracy of the MLP does not measure how much information the features contain. On Roman-empire the GCN lags behind already on the training nodes; these runs do not establish the cause of this disadvantage.

**Remains open.** Why the GCN loses on Roman-empire: low homophily, properties of the features, untuned settings or the epoch budget. How the results would change with hyperparameter tuning, longer training or other Planetoid splits. What the spread of the results is beyond these 25 pairs: there are no confidence intervals or significance tests here.
