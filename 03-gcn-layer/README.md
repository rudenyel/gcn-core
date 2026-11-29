# Stage 03. The GCN layer: implementation and checks on small graphs

[English](README.md) | [Русский](03_gcn_layer_check.ru.md) | [Čeština](03_gcn_layer_check.cs.md)

A single GCN layer transforms node features taking their neighbourhood into account. In the [stage 03 notebook](03_gcn_layer_check.ipynb) ([Open in Colab](https://colab.research.google.com/drive/1FKgFk_neS68xgbTOaJ2efxwzKaGSD2R8)) this operation is implemented in PyTorch and checked on small graphs. Below we go through its mathematical meaning, the structure of the code, the derivatives and the checks C1–C10 in turn.

Stage 03 moves from describing the data to the first part of the model. Stages 01 and 02 established which features, labels and links are available in Cora, CiteSeer and PubMed. Here we implement one operation with which the model will transform features using the graph. No dataset is loaded; there is no training, no classification loss, no optimizer step and no accuracy. Agreement of the checks means that the operation and its derivatives are computed correctly, not that the graph is useful for classification.

## Theoretical background of the layer

### What one graph convolution layer does

In stages 01–02 each node was described by a feature row $x_v$: for Cora these are 1433 binary word indicators. A neural network layer turns such a row into a new numerical description of the node, a **representation**. An ordinary linear layer does this for each node separately: $h_v = x_v W$, where the weight matrix $W$ is shared by all nodes. The links between papers are not used.

A graph convolution layer, GCN, combines information from the neighbours and from the node itself with a shared linear transformation of the features. The graph determines **whose** features take part and with what coefficients, and the weight matrix W determines **how** their features are transformed. In the linear part considered here, mixing before multiplication by W and mixing after it are mathematically equivalent. The code first computes XW and then applies the graph operator. The same W is used at all nodes, including nodes in different components; message passing itself stays within a component. This distinction is also discussed in the [stage 02 guide](../02-citeseer-pubmed-overview/README.md).

One layer covers neighbours at a distance of one step. Two consecutive layers cover nodes at a distance of up to two steps – this is the receptive field described for Cora in section 9.1 of the [stage 01 guide](../01-cora-baseline/README.md). Stage 03 checks one layer; a two-layer model belongs to the next stage.

### Adjacency matrix, self-loops and degrees

An undirected graph of $N$ nodes can be written as an **adjacency matrix** $A$ of size $N \times N$: $A_{vu} = 1$ if nodes $u$ and $v$ are linked, and $0$ otherwise. For an undirected graph $A$ is symmetric. The loaded Planetoid data have no self-loops, so the diagonal of $A$ is zero.

If $A$ is multiplied by the feature matrix $X$, row $v$ of the result is the sum of the features of the neighbours of node $v$, but without the node's own features. The layer therefore adds one **self-loop** to each node: $\widetilde{A} = A + I$, where $I$ is the identity matrix. This is an operation of the model, not a correction of the data: in stages 01–02 the absence of self-loops was a property of the loaded graph, whereas here self-loops are introduced deliberately, exactly one per node.

The **degree** including the self-loop is $\widetilde{d}_v = \sum_u \widetilde{A}_{vu}$, that is, the number of neighbours plus one. An isolated node has $\widetilde{d}_v = 1$, not 0. This matters for the normalization: without self-loops the degree of an isolated node would be zero, and the coefficient $1/\sqrt{d_v}$ would be undefined.

### Why the normalization is symmetric

The scale of a plain sum can depend strongly on the number of neighbours. If all neighbours have the same scalar feature 1, a node with 168 neighbours gets the sum 168, and a node with one neighbour gets 1. For arbitrary features growth is not guaranteed: positive and negative terms can cancel. Normalization limits the influence of the number of links; it does not promise the same scale for every output. The layer of Kipf and Welling uses the **symmetric normalization**

$$
S = \widetilde{D}^{-1/2} \widetilde{A} \widetilde{D}^{-1/2}, \qquad S_{vu} = \frac{\widetilde{A}_{vu}}{\sqrt{\widetilde{d}_v \widetilde{d}_u}},
$$

where $\widetilde{D}$ is the diagonal degree matrix. In the notebook this matrix is denoted $S$; in the paper it is written as $\hat{A}$.

This normalization is easy to confuse with **row normalization** $\widetilde{D}^{-1}\widetilde{A}$, in which each row is divided by the degree of its node, and the result is the ordinary mean of the features of the node and its neighbours. In the symmetric variant the weight of a link depends on the degrees of **both** endpoints. The row sum of $S$ is therefore in general not equal to one, and $SX$ is not a mean but a degree-weighted combination. For the same receiving node, a neighbour with a larger degree gets a smaller coefficient, other things being equal; the contribution of the whole vector also depends on the neighbour's features themselves.

A conditional example: if the matrix degrees of nodes v and u after adding self-loops are 4 and 2, then under row normalization the contribution of $u$ to $v$ is $1/4$, and the contribution of $v$ to $u$ is $1/2$. Under symmetric normalization both are $1/\sqrt{4 \cdot 2} = 1/\sqrt 8 \approx 0.354$. Exactly these numbers will appear on the test graph of section 4.

In the spectral derivation of Kipf and Welling, after a first-order approximation and tying of the coefficients, the operator $I+D^{-1/2}AD^{-1/2}$ appears. Here D refers to the graph **before** self-loops are added; this form requires positive degrees or a separate convention for isolated nodes. Its spectrum lies in $[0,2]$, so repeated application can amplify some components of the signal. The authors replace it with the operator S, adding the self-loops before normalizing; this is the **renormalization trick**. The two formulas define different matrices, not two orders of computing one formula. See [the paper, section 2.2](https://arxiv.org/html/1609.02907#S2.SS2).

The connection with the Laplacian can be understood directly from the definition. The **Laplacian** of the graph with self-loops is here $\widetilde L=\widetilde D-\widetilde A$: the diagonal holds the row sums of the weights minus the self-loop, and the off-diagonal entries are the negative link weights. The normalized Laplacian

$$\widetilde L_{\mathrm{sym}}=\widetilde D^{-1/2}(\widetilde D-\widetilde A)\widetilde D^{-1/2}=I-S$$

relates the differences between neighbouring values to the action of the operator. For a vector f its quadratic form is

$$f^\top\widetilde L_{\mathrm{sym}}f=\frac12\sum_{v,u}\widetilde A_{vu}\left(\frac{f_v}{\sqrt{\widetilde d_v}}-\frac{f_u}{\sqrt{\widetilde d_u}}\right)^2.$$

The sum runs over ordered pairs, hence the coefficient 1/2; a self-loop gives a zero term. This is an algebraic explanation, not a separate computed experiment of the notebook. An eigenvector of the operator is a direction of the signal that S only multiplies by a number, the eigenvalue. In particular, $S\sqrt{\widetilde d}=\sqrt{\widetilde d}$, where the square root is taken elementwise. So the preserved direction is tied to the degrees; this is not a statement that the ordinary row mean is preserved. The normalized operator has its spectrum in $[-1,1]$, but it need not have only positive eigenvalues. Without additional conditions, nothing about the behaviour of a trainable network with W and nonlinearities can be derived from this. Eigenvectors are not computed here, and the effect of repeated smoothing is not studied.

Normalizing the adjacency and normalizing the features are different operations. The first sets the aggregation weights over the graph and is part of the layer. The second changes the rows of $X$ before they are fed to the model; it was discussed in stages 01–02, and it is not performed in this notebook.

### The layer as a formula

The linear part of the layer is

$$
Z = S (XW) + \mathbf{1} b^{\top},
$$

where $X$ has size $N \times F_{\mathrm{in}}$, $W$ has size $F_{\mathrm{in}} \times F_{\mathrm{out}}$, and the optional **bias** $b$ has length $F_{\mathrm{out}}$. The notation $\mathbf{1} b^{\top}$ means that the same vector $b$ is added to every row. The next representation is obtained with a nonlinearity, for example $H = \mathrm{ReLU}(Z)$; in the notebook it is applied outside the layer.

Mathematically $(SX)W=S(XW)$: this is the associativity of the matrix product for compatible sizes. If $F_{\mathrm{out}}<F_{\mathrm{in}}$, computing XW first is advantageous for the subsequent aggregation, because fewer columns are passed along the edges. For an example with Cora features the input width is 1433, but this is an explanation of sizes, not a run on Cora performed here. If the output width is larger than the input width, the compression argument no longer applies. Cost estimate of the chosen path: of the order of $NF_{\mathrm{in}}F_{\mathrm{out}}$ for the dense XW and $\mathrm{nnz}(S)F_{\mathrm{out}}$ for the sparse product; this is an estimate of the number of operations, not a time measurement. In finite precision, mathematically equal expressions can differ in the last digits.

It is convenient to read the notation by axes. N is the number of nodes; $F_{\mathrm{in}}$ is the number of input features, $F_{\mathrm{out}}$ the number of output features. In the test, X has shape 5×3, W 3×2, and XW and Z 5×2. For example, the first column of W defines one linear combination of the three input features, the second column another one; the same combination is applied to every node. After that, S collects weighted sums of rows. The vector b of length 2 is added to every node, that is, it changes the features but not the number of rows. The outputs here are not class probabilities: neither a softmax nor a classification task is defined.

### Sparse matrix and sparse multiplication

$S$ has a nonzero value only for pairs of linked nodes and on the diagonal. If the **canonicalized** `edge_index` has $E$ distinct columns without self-loops, then $S$ has exactly $E + N$ nonzero entries. For Cora this would be $10556 + 2708 = 13264$ out of $2708^2 \approx 7.3$ million cells – a value obtained by arithmetic from the results of stage 01, not computed by this notebook. A PyTorch sparse tensor in COO format stores only the coordinates and values of the nonzero entries, and `torch.sparse.mm` multiplies it by a dense matrix without creating a dense $S$. The same principle of sparse storage is discussed for the features in section 5.5 of the [stage 01 guide](../01-cora-baseline/README.md).

### What it means to check an implementation

A layer can be programmed incorrectly in such a way that it still produces plausible numbers of the right shape. The check therefore compares the result with **references** – other ways of obtaining the same answer. A reference is useful only if it is independent: comparing an implementation with its own intermediate result will agree under any error common to both.

The notebook uses three kinds of reference. The dense calculation builds the matrices anew from a separate description of the graph. The `GCNConv` layer from PyTorch Geometric provides a separate library implementation of the same formula. Numerical derivatives check the gradients without using automatic differentiation. In addition, properties are checked that must hold for any correct implementation: the behaviour without edges, on a disconnected graph and under a permutation of the nodes.

Floating-point numbers have finite precision. The distance from 1 to the next larger representable number is the **machine epsilon**: about $2.22\cdot10^{-16}$ for float64 and $1.19\cdot10^{-7}$ for float32. This is a property of the format near one, not a universal absolute error of any computation. The scale of the data, the length of sums, the order of operations and the subtraction of close numbers all affect the error. When a value a is compared with an expected element e, the condition $|a-e|\le\mathrm{atol}+\mathrm{rtol}|e|$ is used. The absolute part matters near zero, the relative part for large values. For example, at e=0 the relative part is zero, so rtol alone does not allow even a small nonzero absolute difference. The tolerances are set before the run and are not increased in order to obtain a PASS.

## 1. Setup: tools, reproducibility and precision

PyTorch provides the tensors, the sparse multiplication and automatic differentiation. PyG is used only in the reference checks, through `GCNConv`; the own layer is written in plain PyTorch. NumPy is used to record versions. A conditional cell installs PyG 2.8.1 only in Colab.

The installation cell and the import cell play different roles. The first makes sure the reference library is available in Colab, the second loads the classes that are used. The output of the import keeps one FutureWarning about the deprecated `torch.jit.script`; this is a message about an API, not a traceback and not a failure of a mathematical check. Warnings are not hidden. The set of libraries is recorded by separate outputs of the notebook, but a listing of the whole environment is not part of the theory of the layer.

The main computations run on the CPU in `float64`, the short check C9 in `float32`. Random inputs come from a generator with seed 1729. The tolerances are written in one cell before all checks: for `float64`, `atol` $= 10^{-10}$ and `rtol` $= 10^{-9}$; for `float32`, $10^{-6}$ and $10^{-5}$; for the numerical gradient, a step of $10^{-6}$ with `atol` $= 10^{-5}$ and `rtol` $= 10^{-3}$. A separate zero tolerance `EXACT` requires exact equality, for example for copied weights.

`float64` was chosen for the checks, not as a mandatory type for future training. Double precision makes it easier to separate small discrepancies from programming errors; by itself it does not guarantee a given error. It is especially important to distinguish a comparison of analytic results from numerical differentiation, where the error is amplified by division by a small step. The statement "any error of order 10⁻¹⁰ necessarily means a code defect" is wrong: in C4, errors of this order arise with a correct formula. The choice of type for a model on Cora belongs to a separate protocol; the loaded Cora features are float32.

A seed sets the initial state of a pseudo-random number generator. In the notebook the global `torch.manual_seed` controls the initialization of modules, while a separate `torch.Generator` with the same seed controls the sequence of inputs X/W/b/R. These are different generator states. For reproduction, both the order of calls and the actual inputs matter, so the matrices are printed. `torch.set_printoptions` changes only the display; rounding with `torch.round(..., decimals=2)` really changes the generated inputs before the computation.

## 2. The GCN layer: contract and formulas

### 2.1 Graph contract

A **contract** is an explicitly written set of conditions under which a function must work correctly, together with rules for all other inputs. The layer supports a simple, unweighted, undirected graph on $N \ge 1$ explicitly given nodes $0, \dots, N-1$.

A column `(u, v)` in `edge_index` is a message from the source `u` to the target `v`. In the matrix it corresponds to the entry $A_{vu}$: the row is the target, the column is the source. Then row $v$ of the product $SX$ collects the messages arriving at $v$. This is the same `source_to_target` convention as in PyG, and the same reading of columns as in stage 01, where the loaded columns are sorted by target.

Every link between different nodes must be present in both directions. Directed input is not silently symmetrized but raises an error, as does an index outside $[0, N)$. Repeated columns are treated as repetitions of one simple edge, not as a weight, and are removed. Input self-loops are removed too, after which exactly one self-loop is added to each node. The number of nodes is passed explicitly, so isolated nodes, including those with the largest indices, are not lost. The input `edge_index` is not modified in place.

Refusing silent symmetrization is a deliberate decision. If the layer appended reverse columns by itself, a directed graph supplied by mistake would turn into a different graph without any warning. For the Planetoid data checked in stages 01–02, all conditions of the contract hold: there are no self-loops or repeats, and every column has its reverse.

The symmetry of the input has a consequence for the checks: for a symmetric graph $S = S^{\top}$. So confusing rows and columns – $A$ instead of $A^{\top}$ – does not change the result on such graphs. The contract excludes directed graphs, and this limit of the checks coincides with the limit of the supported inputs.

For example, the column `(2, 1)` means a contribution of the row of node 2 to the row of node 1, that is, the entry A[1,2]. An undirected graph also has the reverse column, so A[1,2]=A[2,1]. For the own operator, values are set at the coordinates `(dst, src)`. The check of directed input here checks the refusal of an unsupported case; it does not check the correctness of a directed convolution.

### 2.2 Normalized adjacency

This section of the notebook writes down the formula of $S$ and stresses three of its properties. The normalization is symmetric, not by rows. The row sums of $S$ are in general not equal to one. The adjacency normalization is part of the layer and is not a normalization of the features. The theoretical meaning of these statements is discussed above, in "Theoretical background of the layer".

Normalization does not make all links equal. For a node with matrix degree $\widetilde d_v$, the self term gets the weight $1/\widetilde d_v$, and a neighbour u gets $1/\sqrt{\widetilde d_v\widetilde d_u}$. For an isolated node only its own self-loop remains, and S[v,v]=1. "Degree with self-loop" throughout this guide means the row sum of the matrix: a unit diagonal entry is counted once. This differs from the combinatorial convention under which a self-loop in an undirected graph adds two to the degree.

### 2.3 Layer, bias and nonlinearity

The own layer computes $Z = S(XW) + \mathbf{1}b^{\top}$. The product $XW$ is dense, the product with $S$ is sparse. The bias is added **after** the aggregation, as in `GCNConv`, so every node receives the same $b$, and an isolated node outputs $X_i W + b$. The formula of the paper corresponds to `bias=False`; the variant `bias=True` is checked separately because `GCNConv` uses a bias by default.

Strictly mathematically, with a nonzero b the map X→Z is affine: it consists of the linear part S(XW) and a constant shift. The phrase "linear block" in the description of the code denotes the stage before the nonlinearity and does not cancel this distinction.

If the bias were added before the aggregation, it would be multiplied by $S$, and nodes with different row sums would receive different shifts. So the position of the bias is not a stylistic detail but part of the definition of the layer, which has to be matched with the reference.

The nonlinearity is applied outside the layer: all numerical checks compare the linear output $Z$ and the gradients before the nonlinearity. $S$ is fixed: its values are not trained, do not require gradients and are not cached by the layer. The same $S$ is passed at every call.

This can be seen on C1. If b were added to all rows of XW **before** the multiplication by S, node 1 would receive $\left(\tfrac14+3/\sqrt8\right)b\approx1.31066b$, and a leaf $\left(\tfrac12+1/\sqrt8\right)b\approx0.85355b$. In the adopted definition, with the bias after the aggregation, each node receives exactly b. On a regular graph with row sums 1 the difference could stay hidden; the unequal degrees of C1 make it visible.

ReLU is defined as $\max(0,z)$ for each element. It allows a composition of layers to go beyond an affine map of the input. With fixed graph operators, a composition of blocks without nonlinearities remains an affine map of the whole matrix X. This does not mean that it equals one layer with the same S: even without bias, two layers contain S² and reach more distant neighbours. At the point z=0 ReLU has no ordinary two-sided derivative, so checking the smooth linear forward pass before ReLU separates errors of the layer from peculiarities of numerical differentiation at kink points.

## 3. Own implementation

The implementation consists of three functions and one PyTorch module. PyG is not used in this section.

`canonical_edge_index` checks the input against the contract and returns a simple edge list without self-loops, sorted, with both directions of each link. First it checks the type of `num_nodes`, the type `torch.long`, the shape $2 \times E$ and the index range. Then self-loops are dropped, and the pairs are encoded by the key $u \cdot N + v$ – the same technique as in section 3 of the [stage 01 guide](../01-cora-baseline/README.md). `torch.unique` on the keys removes repeats and sorts at the same time. Symmetry is checked by comparing the sorted keys with the sorted keys of the reversed pairs: the two sets coincide if and only if every column has its reverse.

`normalized_adjacency` calls the canonicalization, adds one self-loop `(i, i)` per node to the columns and computes the degrees with the operation `index_add_`: each entry adds one to the row of its target. These are the row sums of $\widetilde{A}$. Then `deg.pow(-0.5)` gives $\widetilde{d}^{-1/2}$; there is no division by zero, because after adding the self-loops every degree is at least one. The value of each entry equals the product $\widetilde{d}_v^{-1/2}\widetilde{d}_u^{-1/2}$ for its endpoints. From the coordinates and values, `torch.sparse_coo_tensor` creates a sparse matrix, and `coalesce` orders the coordinates.

The `coalesce` operation merges entries with identical coordinates by **summing** their values. That is why repeats are removed earlier, during canonicalization: otherwise identical coordinates would be summed as separate contributions, and the semantics of a simple graph would be lost. After normalization this does not necessarily mean that the final output doubles. The notebook shows this separately in check C7.

`gcn_layer` is the functional form of the layer. It requires a coalesced sparse COO tensor, a fixed S without gradient, and consistent shapes, dtype and device for X/W/b. Then it computes `torch.sparse.mm(S, X @ W)` and, if present, adds b. The word coalesced means that the COO coordinates are unique and in lexicographic order; it does not mean a "compressed matrix" in the CSR sense, nor a reduction of the N×N shape. A float32/float64 mismatch raises an explicit error rather than causing an implicit conversion.

`GCNLayer` stores W and b as parameters of a PyTorch module and calls `gcn_layer`. W uses the uniform Glorot (Xavier) initialization with gain=1: the bounds are $\pm\sqrt{6/(F_{\mathrm{in}}+F_{\mathrm{out}})}$. Its purpose is to match the initial variance to the numbers of inputs and outputs under standard assumptions about the signals; it does not guarantee that the scale of an arbitrary deep network is preserved. The bias is initialized with zeros. For the numerical comparisons in this notebook the random initialization is then replaced by an explicit copy of the same W and b, so the results of the checks do not depend on a chance coincidence of initial weights.

### How to read the tensor operations of the implementation

The key $k=uN+v$ uniquely encodes an ordered pair when $0\le u,v<N$. Decoding uses the integer part of k/N and the remainder: for N=5 the pair (1,3) gives 8, and the reverse pair (3,1) gives 16. So the symmetry check compares two sets of keys without requiring reverse columns to stand next to each other. Self-loops are removed with the mask `src != dst`; this selects columns and does not change their values. After canonicalization the pairs are ordered by source, then by target. The COO tensor after coalesce is ordered by row=target, then by column=source. These two orders are different, and each is consistent with its own representation.

`torch.arange(N)` creates the indices 0…N−1; two identical rows of these indices define the N diagonal positions. `torch.cat` appends them to the source and target lists. `index_add_(0, dst, ones)` runs over the targets: each entry increases the corresponding component of deg by 1. For the targets `[0,1,1,2]`, starting from a zero vector of length 3, the result is `[1,2,1]`. The trailing underscore means that the working tensor deg itself, created inside the function, is modified; the input edge_index is not touched.

COO separates **coordinates**, **values** and **shape**. A 3×3 matrix with a unit diagonal can be stored as the coordinates `[(0,0),(1,1),(2,2)]`, the values `[1,1,1]` and the shape `(3,3)`; the six zeros need not be stored explicitly. In a multiplication, each entry S[v,u] adds S[v,u]·H[u] to row v of the result. In the implementation, `check_invariants=True` explicitly enables the invariant check of the sparse constructor. It checks that the representation is valid, not that the chosen normalization is mathematically correct; separate comparisons are responsible for the formula.

`nn.Module` registers trainable tensors, and `nn.Parameter` marks W and b as parameters of the module. Parameters can receive gradients even without an optimizer. If the bias is disabled, the value None is registered in the module, so no addition takes place. The functional form takes W as an argument and is convenient for gradcheck; the module form stores it between calls and is convenient for building a network. Both use the same forward computation, which is why they are compared separately with external references.

## 4. Test graph and inputs

The main test graph C1 has $N = 5$ nodes and the links $(0,1)$, $(1,2)$, $(1,3)$. Node 1 is a hub with three neighbours, node 4 is isolated. With self-loops the degrees are $\widetilde{d} = [2, 4, 2, 2, 1]$, so

$$
S_{00} = S_{22} = S_{33} = \tfrac12,\qquad S_{11} = \tfrac14,\qquad S_{44} = 1,\qquad S_{10} = S_{12} = S_{13} = \tfrac{1}{\sqrt{2 \cdot 4}} = \tfrac{1}{\sqrt 8}.
$$

The graph is deliberately small: every value of $S$ can be checked by hand, and the dense references with loops over all pairs of nodes remain fast. It contains a hub, leaves and an isolated node – three different situations for the formula.

The graph is written down twice, independently: as a list of undirected pairs for the dense reference and as an `edge_index` literal with both directions for the own layer. If both calculations were built from one description, an error in that description would go unnoticed.

The inputs have $F_{\mathrm{in}}=3$ and $F_{\mathrm{out}}=2$. Different widths make a wrong transposition easier to detect. X/W/R consist of nonzero entries that are distinct within each matrix, with both signs present; for b the code separately checks that the two values are nonzero and different. The actual values of b also have different signs, but this is not required by a separate assertion. The inputs are drawn with seed 1729 and actually rounded to two decimals, so the printed values define the test that was used. Unequal numbers help to reveal a permutation or a lost term, but they do not guarantee that every possible error is detected.

For example, the first row $X_0=(-1.13, -0.01, -1.40)$ is multiplied by

```math
W =
\begin{pmatrix}
1.24 & -1.23 \\
-0.49 & 0.13 \\
-0.07 & 1.04
\end{pmatrix}.
```

Its first output before aggregation is $-1.13\cdot1.24+(-0.01)(-0.49)+(-1.40)(-0.07)=-1.2983$, and the second is $(-1.13)(-1.23)+(-0.01)(0.13)+(-1.40)(1.04)=-0.0674$. This is the arithmetic expansion of the same row h₀ that the notebook prints. The node has not yet gathered its neighbours: so far only XW has been computed.

## 5. Operator and forward pass: checks C1–C2

Three calculations are compared. The own layer uses the sparse $S$ and `gcn_layer`. The dense reference builds $A$, $\widetilde{A}$, the degrees and $S_{\mathrm{dense}}$ from a separate list of pairs with plain loops and indexing, and then computes $Z = S_{\mathrm{dense}}(XW) + b$ with dense products. It uses neither the own $S$ nor the normalization of PyG. The third calculation is PyG `GCNConv` with the explicitly set options `improved=False`, `cached=False`, `normalize=True`, `add_self_loops=True` and `flow="source_to_target"`.

The explicit settings of `GCNConv` are needed so that the reference computes the same formula, not a similar one. For example, `improved=True` adds a self-loop with weight 2 instead of 1. `GCNConv` receives the canonical edge list without self-loops and normalizes it itself. Its weights are copied explicitly: `lin.weight` is stored with shape $F_{\mathrm{out}} \times F_{\mathrm{in}}$, and by the `torch.nn.Linear` convention $xW^{\top}$ is computed, so $W^{\top}$ is written there.

Each check records the compared quantity, the maximal absolute error, the tolerance and the result, PASS or FAIL. The helper `check_close` calls `torch.testing.assert_close` and measures the error separately; `check_true` records a property without a numerical error. The summary table of section 9 collects all records.

### 5.1 C1 – the normalized adjacency matrix

The dense reference prints $\widetilde{A}$, the degrees $[2, 4, 2, 2, 1]$ and $S_{\mathrm{dense}}$ with the entries 0.5000, 0.2500, 1.0000 and 0.3536 at the expected positions. The row sums are 0.8536, 1.3107, 0.8536, 0.8536 and 1.0000. This is a direct illustration that symmetric normalization is not an ordinary mean: the sum is greater than one for the hub, less than one for the leaves and exactly one for the isolated node.

The own $S$ is a sparse COO tensor with unique ordered coordinates, of size $5 \times 5$, in `float64`, without gradient, with 11 nonzero entries. The number 11 is made up of the six directed entries of the three links and the five self-loops: $2 \cdot 3 + 5$. The C1 checks compare the degrees with the expected ones exactly, the own $S$ with the dense one, the diagonal with $[\tfrac12, \tfrac14, \tfrac12, \tfrac12, 1]$, the positions of the six off-diagonal entries with the expected set, and their values with $1/\sqrt 8$. The maximal printed C1 error is $1.11 \cdot10^{-16}$. This is a small absolute difference at this scale; the comparison with the machine epsilon serves as a guide, not as proof of where the error comes from.

Then one row of the output is written out by hand. Node 1 has the neighbours 0, 2 and 3, so without bias

$$
z_1 = \tfrac14 h_1 + \tfrac{1}{\sqrt 8} (h_0 + h_2 + h_3),\qquad z_4 = h_4,
$$

where $h_u = (XW)_u$. The rows $h_u$ are computed one at a time as $\sum_k X_{uk}W_{k\cdot}$, without any matrix of the graph. The hand-computed result $z_1 = (-0.0739,\ 0.2327)$ and $z_4 = h_4 = (0.4107,\ -0.7704)$ coincides with the output of the layer. This check is the most transparent one: it shows which neighbours enter the row and with which weights.

### 5.2 C2 – full outputs: own layer, dense formula, PyG

For `bias=False` and `bias=True`, the notebook checks the exact equality of the copied weights, the shape $(5, 2)$ and the finiteness of all values, and then three pairwise comparisons of $Z$: own layer with dense, own with PyG, and dense with PyG. In the saved output of C2 the maximal discrepancy is $1.11 \cdot 10^{-16}$.

The third pairwise comparison makes the diagnostics easier to read, even though in exact arithmetic equality is transitive. With tolerances, going from two agreements to the third requires taking the accumulated difference into account. If two implementations agree and the third differs, this does not yet localize the defect: the error may lie in the third implementation, in the input conventions, or in a fragment shared by the first two. The independent descriptions of the graph, the hand-computed row and the properties of the operation help to narrow down the cause. Agreement of three references on the chosen input strengthens the check, but does not prove correctness on all graphs.

After the checks the notebook separately shows $\mathrm{ReLU}(Z)$ for the output with bias. ReLU replaces negative values with zeros. This illustrates where the nonlinearity sits in the model; it is not itself checked, because the layer is defined without it.

## 6. Gradients: checks C3–C4

A **gradient** is the vector of partial derivatives of a scalar quantity with respect to parameters or inputs. In training, the parameters move in the direction that decreases the loss function, so a wrong gradient means wrong training even with a correct forward pass. PyTorch computes gradients by **automatic differentiation** (autograd): it records the operations performed and applies the chain rule in reverse order.

### 6.1 C3 – analytic gradients of three independent calculations

A check needs a scalar, but the output $Z$ is a matrix. The notebook takes a fixed non-uniform matrix $R$ and the scalar

$$
L = \sum_{v,j} Z_{vj} R_{vj}.
$$

The non-uniformity of R makes the test more sensitive to which element of Z enters L. If all elements of R were equal, the sum of the elements of Z would not change under a permutation of those elements, and some placement errors could stay hidden. The chosen R assigns different coefficients to the outputs. This is a test functional for checking derivatives, not the loss function of a classifier: there are no labels here.

For such an $L$ the derivatives can be written explicitly. Since $\partial L/\partial Z = R$,

$$
\frac{\partial L}{\partial W} = (SX)^{\top} R,\qquad
\frac{\partial L}{\partial X} = S^{\top} R W^{\top},\qquad
\frac{\partial L}{\partial b} = R^{\top}\mathbf{1}.
$$

The notebook does not print these formulas, but they explain the saved numbers. The gradient with respect to the bias is the column sums of $R$: $(-3.97,\ -1.11)$; it depends neither on the graph nor on $X$. The gradient with respect to $X$ is the same with and without bias, because the bias does not depend on $X$; this can be seen from the identical `dL/dX` matrices in the two output variants. The values of $L$ differ by $b \cdot R^{\top}\mathbf{1} = 1.4159$: $0.167247$ without bias and $1.583147$ with bias.

Each of the three calculations gets its own copies of $X$, $W$ and $b$ with the same starting values, and its own autograd graph. This rules out a shared or accumulated `.grad` – a typical error in which a second call of `backward` adds the gradient to an already existing one. The gradient of PyG with respect to `lin.weight` is transposed before the comparison with $\partial L/\partial W$. No optimizer step is taken. All gradients exist, are finite, are not entirely zero and agree between the three calculations, with a maximal printed C3 error of $8.88 \cdot10^{-16}$.

The dimensions of the derivatives repeat the dimensions of the variables: dL/dX is 5×3, dL/dW is 3×2, dL/db has length 2. To verify the first formula it is convenient to introduce H=SX. Then $dL=\sum_{v,j}R_{vj}\sum_k H_{vk} dW_{kj}$; the coefficient of $dW_{kj}$ is $\sum_v H_{vk}R_{vj}$, that is, an element of $H^\top R$. The same reasoning gives $S^\top R W^\top$ for X. This is a short mathematical explanation, not an additional backward pass in the notebook.

The own branch creates a new module and a new leaf X; the dense branch creates independent X/W/b; the PyG branch creates its own module and X. `.clone().requires_grad_()` produces a tensor with the required starting value that requires a derivative. `.backward()` on a scalar accumulates derivatives in the `.grad` of leaf tensors and parameters. `.detach()`, used when recording L or comparing results, separates the **obtained result** from the graph; this must not happen to the argument W inside the forward pass being checked. `torch.no_grad()` is acceptable during the initial copying of module weights: after copying, the parameters themselves still require gradients. If, however, inside the function given to gradcheck its argument W were replaced by an independent parameter through such copying, the dependence on the argument would disappear, and a different function would be checked.

### 6.2 C4 – numerical gradient check

C3 compares three calculations that all use autograd. If all three made the same differentiation error, such a comparison would not reveal it. The numerical check does not use autograd for the reference: the derivative is approximated by the **central difference**

$$
\frac{\partial f}{\partial \theta_k} \approx \frac{f(\theta + \varepsilon e_k) - f(\theta - \varepsilon e_k)}{2\varepsilon},
$$

where $e_k$ is the unit vector along coordinate $k$, and $\varepsilon = 10^{-6}$.

`torch.autograd.gradcheck` compares the analytic Jacobian matrix of the functional layer with such differences with respect to $X$, $W$ and, with bias, $b$. The Jacobian matrix contains the derivatives of every output element with respect to every input element, so the check covers all elements of $Z$, not one scalar $L$. The function uses its arguments directly, so the dependence on $W$ is not cut. $S$ enters as a constant.

In the mode used here, a successful gradcheck returns True; on failure it may raise an exception rather than simply return False. The notebook separately measures the maximal difference between the numerical and the autograd Jacobians: about $8.73\cdot10^{-11}$ for X, $1.19\cdot10^{-10}$ for W and $2.88\cdot10^{-11}$ for b. Both bias variants pass. With the other arguments fixed, the dependence on each of X/W/b is affine, so in exact arithmetic the central difference would coincide with the derivative here; jointly in X and W the function is bilinear. The numerical error arises, in particular, from subtracting close results and dividing by a small step. An estimate of the form "machine precision times the scale of the computed value, divided by the step" explains the order $10^{-10}$, but does not set a universal upper bound. From one larger error, without an analysis of scale and conditioning, one cannot automatically conclude that the code is wrong.

For a function with a 5×2 output, the derivatives with respect to X can be represented by a 10×15 matrix, those with respect to W by a 10×6 matrix and those with respect to b by a 10×2 matrix: the output and the corresponding input are thought of as unrolled into vectors. The Jacobian check covers exactly all such partial derivatives, whereas C3 checks one chosen linear combination of the outputs, through R. The additional function `max_jacobian_error` shifts one input coordinate at a time by ±eps and compares the difference with `torch.autograd.functional.jacobian`. S stays a constant; the indices and values of the graph are not covered by the derivatives.

For a general smooth nonlinear function, the central difference has an approximation error of order $\varepsilon^2$, given sufficient smoothness, and the rounding error is amplified when the step is too small. So decreasing eps indefinitely is useless. In this example, which is linear in each argument separately, the first source of error vanishes in exact arithmetic, but the second remains. The gradcheck tolerances refer to derivatives and are noticeably wider than the tolerances for comparing two analytic calculations; comparing the Jacobian error only with atol=10⁻¹⁰ would be wrong.

## 7. Boundary properties: checks C5–C9

Boundary cases check not individual numbers but properties that any correct implementation must have. An error that is invisible on the main graph often shows up precisely on an empty, disconnected or relabelled input.

### 7.1 C5 – graph without links

With an empty `edge_index` of shape $2 \times 0$ only the self-loops remain: $S = I$ and $Z = XW + b$. The layer must coincide with an ordinary linear layer `torch.nn.Linear` with the same weight $W^{\top}$ and bias, both in outputs and in gradients. The check is done for $N = 3$ and separately for $N = 1$; for $N = 1$ the output equals the first row of the $N = 3$ case, as it should for independent rows.

This is a comparison of one layer with equal weights, not of trained models. It shows that the graph layer generalizes the linear one: without edges the graph adds nothing. It is against a model without a graph, for example an MLP, that GCN can be compared in later stages to measure the contribution of the links.

### 7.2 C6 – disconnected graph

The five-node graph has the components $\{0, 1\}$, $\{2, 3\}$ and $\{4\}$. The largest index in `edge_index` is 3, so a number of nodes inferred from the edges would be 4, and node 4 would be lost. Here $N = 5$ is set explicitly.

Changing $X$ only in the first component changes rows 0–1 by up to 0.88 and leaves rows 2–4 exactly as they were. The isolated node outputs $X_4W + b$. The output coincides with the dense reference and with PyG. This is the numerical form of a statement from stages 01–02: one layer passes information only along edges, and components do not influence each other. Rows 0 and 1 of the output are identical because, for a pair of nodes with equal degrees, $z_0 = z_1 = \tfrac12(h_0 + h_1) + b$; the same holds for rows 2 and 3.

The independence of components in C6 refers to one forward pass with fixed shared W and b: changing X in one component does not affect the rows of another. During future training, the parameters could be updated from labelled nodes in different components and then used everywhere. So the absence of a path between components implies neither an absence of predictions nor an independent training of a separate model in each component. An isolated node without messages from neighbours still transforms its own feature row.

### 7.3 C7 – column order, repeated columns and input self-loops

All variants describe the same simple graph C1: permuted columns, repeated columns, input self-loops, and all of these together in shuffled order. After canonicalization they give the same edge list (the 15 columns of the last variant reduce to 6), the same $S$ with 11 nonzero entries, exactly $N$ of them diagonal, the same $Z$, and the input tensor stays unchanged.

The first lines of the cell show why repeats are removed before $S$ is built: `coalesce` of one entry given twice yields the value 2.0. Without canonicalization a repeat would be treated as extra weight of the original entry rather than as the same simple edge; after normalization the degrees change as well, so the final output does not have to double. The variant with self-loops shows that the self-loop is not doubled if a self-loop was already present in the input: first the self-loops are removed, then exactly one is added.

`GCNConv` behaves differently: repeated columns in its input are treated as separate entries and change the degrees and the sums of messages. Therefore, in all comparisons with PyG it receives the canonical edge list, and both calculations describe one simple graph. For the Planetoid data this difference does not show up: the loaded `edge_index` has no repeats.

### 7.4 C8 – relabelling the nodes

A node number is only a position in the tensors, not a property of the paper (section 2 of the [stage 01 guide](../01-cora-baseline/README.md)). Therefore relabelling the nodes must not change the substance of the result, only permute its rows. The fixed permutation $\pi = [3, 0, 4, 1, 2]$ defines new node $i$ as old node $\pi(i)$, and $P$ is the corresponding permutation matrix. Every index of `edge_index` is replaced by its new name, and the features are permuted: $X' = PX$.

A new forward pass on the relabelled inputs must give

$$
S' = P S P^{\top},\qquad Z' = P Z.
$$

This property is called **permutation equivariance**: a permutation of the input leads to the same permutation of the output. It is important that $S'$ and $Z'$ are computed anew rather than obtained by permuting the finished result. Otherwise the check would be trivially true.

The matrix form also explains the bias under a permutation: $P\mathbf1=\mathbf1$, so $S'X'W+\mathbf1b^\top=PSP^\top PXW+P\mathbf1b^\top=PZ$. This is **equivariance**, not invariance: the numerical rows of the result are permuted together with the nodes; they are not required to stay in their old positions. In the code, the array `new_name` stores the inverse mapping old→new; simply substituting perm into the edges instead of the inverse mapping would not be sufficient under this convention. The saved check requires a new forward pass on the relabelled graph.

### 7.5 C9 – `float32` and inputs outside the contract

A short single-precision check compares the forward pass on graph C1 with the dense reference and PyG. The maximal discrepancy with PyG is $5.96 \cdot10^{-8}$, within the given tolerance. Its smallness is consistent with finite-precision effects; a single error value does not by itself establish its cause. Gradients are not compared in `float32`; this is a limit of the check, named in the notebook.

Then four inputs outside the contract must raise an explicit error instead of silently changing the graph: a one-way edge $0 \to 1$, the index 5 with $N = 5$, the index $-1$, and a `float64` matrix $S$ together with `float32` features. All four raise `ValueError` with a clear message. The negative index is especially dangerous: ordinary tensor indexing accepts negative numbers and would silently pick a node from the end, so without an explicit check the error could go unnoticed.

## 8. A second graph with unequal weights: check C10

In graph C1 every link joins the hub of degree 4 to a leaf of degree 2. Therefore all six off-diagonal entries of $S$ are equal to $1/\sqrt 8$. On such a graph, swapping weights between existing off-diagonal positions stays invisible: all these values are the same. A difference is visible only on the diagonal. Check C10 repeats the comparisons of the operator, the output and the gradients on a graph where the normalized weights differ by position.

C10 is a path with an isolated node: $N = 5$, links $(0,1)$, $(1,2)$, $(2,3)$, node 4 isolated. With self-loops the degrees are $\widetilde{d} = [2, 3, 3, 2, 1]$, so

$$
S_{01} = S_{10} = S_{23} = S_{32} = \tfrac{1}{\sqrt{2 \cdot 3}} = \tfrac{1}{\sqrt 6} \approx 0.4082,\qquad
S_{12} = S_{21} = \tfrac{1}{\sqrt{3 \cdot 3}} = \tfrac13,\qquad
\mathrm{diag}(S) = \left[\tfrac12, \tfrac13, \tfrac13, \tfrac12, 1\right].
$$

As in C1, the graph is written down twice: as a list of pairs for the dense reference and as an `edge_index` literal for the own layer. The inputs $X$, $W$, $b$, $R$ and the tolerances are the same. Every calculation of C10 receives the new graph explicitly: the gradient helper of section 6.1 is tied to graph C1 and is not reused, and the new function `gradients_on_graph` takes the graph as an argument.

Separate checks confirm that the new graph is really used: the edge list differs from that of C1, and the largest difference between $S_{\mathrm{C10}}$ and $S_{\mathrm{C1}}$ is 0.408. Without such a check, an error in passing the graph could silently repeat C1. The off-diagonal entries are exactly at the six expected positions, and the value of each matches the weight of its position; there are exactly two different off-diagonal weights – $1/3$ and $1/\sqrt 6$.

The outputs without and with bias agree with the dense reference and PyG, with a maximal forward error of $1.11 \cdot10^{-16}$, and differ from the outputs on graph C1 by up to 1.06. The gradients of the three calculations agree within the given tolerances; the maximal printed C10 error, gradients included, is $8.88 \cdot10^{-16}$. The value of $L$ is 0.058455 without bias and 1.474355 with bias; the difference is again 1.4159, and the gradient with respect to the bias is again $(-3.97,\ -1.11)$, because the contribution of the bias does not depend on the graph.

C10 contains 43 checks in total. Together with C1–C3 they show that, with different weights, each weight sits at its own position of $S$, and the output and the gradients depend on this correctly. The new check closes a gap in the original set rather than duplicating it.

For node 1 of the new graph without bias, $z_1=h_0/\sqrt6+(h_1+h_2)/3$. Substituting the printed $h_0=(-1.2983, -0.0674)$, $h_1=(1.8983, -2.6591)$, $h_2=(1.1499, 0.2587)$ gives approximately $(0.4860, -0.8276)$, which matches the saved C10 row. This is an expanded arithmetic example for understanding the weight of each neighbour, not an additional notebook cell. After adding $b=(-0.53, 0.62)$ the row becomes approximately $(-0.0440, -0.2076)$.

For an undirected link, the two opposite entries have the same weight. Therefore C10 does not make all off-diagonal values unique: two different groups of weights are enough to check how they are bound to coordinates. Permutations between positions with equal values remain indistinguishable and do not change the matrix itself. The success of C10 closes a specific blind spot of the original set, but it does not turn a finite set of tests into a proof of correctness on every input.

## 9. Summary of the checks

The table lists every recorded check with its measured maximal absolute error and its tolerance; the sign "–" marks property checks without a numerical error. Totals by group: C1 – 9, C2 – 13, C3 – 18, C4 – 2, C5 – 12, C6 – 6, C7 – 20, C8 – 3, C9 – 8, C10 – 43, in total 134 of 134 PASS. The assertion at the end of the cell would have stopped execution if even one check had failed, or if one of the groups C1–C10 were missing from the records.

The measured errors make it possible to assess the margin relative to the chosen criteria. In this saved run, the maxima of the analytic float64 comparisons by group are: C1/C2 – $1.11\cdot10^{-16}$, C3 – $8.88\cdot10^{-16}$, C5 – $2.22\cdot10^{-16}$, C6/C7/C8 – 0, C10 – $8.88\cdot10^{-16}$. The numerical Jacobian of C4 gives up to $1.19\cdot10^{-10}$, the float32 forward pass of C9 up to $5.96\cdot10^{-8}$. These cannot be reduced to a single requirement: analytic comparison, finite differences and single precision have different sources of error. The actual margin to the tolerances is large, but that is no reason to tighten the criteria automatically for other inputs or environments. Each record refers to its own case and its own data scale.

The number of checks is not by itself a measure of reliability. A hundred checks on one graph with equal weights could miss an error that a single check on graph C10 would find. What matters more is which errors each check is able to detect; that is why the sections above state, for each check, what it distinguishes.

## 10. What this stage establishes

The own sparse operator $S = \widetilde{D}^{-1/2}(A + I)\widetilde{D}^{-1/2}$ and the layer $Z = S(XW) + b$ agree with a dense calculation from an independent description of the graph, with PyG `GCNConv` under explicitly matched conventions, and with a hand-written output row. The gradients with respect to $X$, $W$ and $b$ agree between the three calculations and with numerical derivatives. On the second graph C10 the weights $1/\sqrt 6$ and $1/3$ differ by position, and the operator, the outputs and the gradients agree with the references there as well: each weight sits at its own position of $S$.

The boundary properties agree with the theory. Without links the layer reduces to an ordinary linear layer. The components of a disconnected graph do not influence each other, and an isolated node outputs $X_iW + b$. Column order, repeats and input self-loops do not change the result. Relabelling the nodes relabels the operator and the output consistently.

The limits of the contract are also stated explicitly. Only simple, unweighted, undirected graphs with an explicit number of nodes are supported; directed input and indices outside $[0, N)$ are rejected, and edge weights are not supported. $S$ is fixed; there is no gradient with respect to the graph structure. The checks were run on the CPU, mainly in `float64`, on graphs of at most five nodes; the dense references are intended only for such graphs.

This stage does not establish the time and memory needed on a real graph of Cora's size, the classification quality, the benefit of the links compared with a model without a graph, or the choice of bias, dtype, dropout and feature preparation for training. For a model of several layers these decisions will require a separate protocol. What is established here is a narrower result: on the listed small graphs, the linear operation, its derivatives and its boundary properties agree with independent references.

## Sources

The layer formula and its spectral motivation are given in the paper below. The explanations of derivatives and matrix dimensions and the arithmetic expansions of the examples belong to the teaching exposition; they do not introduce any additional performed checks. Comparing the code with the documentation does not replace the saved checks C1–C10.

The layer operation and its spectral justification are described by Kipf and Welling, [Semi-Supervised Classification with Graph Convolutional Networks](https://arxiv.org/abs/1609.02907), ICLR 2017. The reference layer is [GCNConv in the PyG 2.8.1 documentation](https://pytorch-geometric.readthedocs.io/en/2.8.1/generated/torch_geometric.nn.conv.GCNConv.html); M. Fey, J. E. Lenssen, *Fast Graph Representation Learning with PyTorch Geometric*, 2019. Sparse multiplication and the numerical gradient check are described in the PyTorch documentation: [torch.sparse.mm](https://docs.pytorch.org/docs/2.14/generated/torch.sparse.mm.html) and [torch.autograd.gradcheck](https://docs.pytorch.org/docs/2.14/generated/torch.autograd.gradcheck.gradcheck.html).

The semantics of COO and of coalesced tensors are described in the [PyTorch section on sparse COO tensors](https://docs.pytorch.org/docs/2.14/sparse.html#sparse-coo-tensors). The term coalesced refers to unique ordered coordinates and the summation of duplicates, not to the CSR format. For the PyG documentation, the link with the path 2.8.1 displays the heading 2.8.0.post1; the exact conventions of the current layer were additionally checked against the code of the `GCNConv` that was used. This guide does not present the heading of a single web page as proof of which version is installed.

The properties of the loaded data on which section 2.1 relies are established in the [stage 01 guide](../01-cora-baseline/README.md) and the [stage 02 guide](../02-citeseer-pubmed-overview/README.md). This stage does not recheck them: it works only with artificial graphs.
