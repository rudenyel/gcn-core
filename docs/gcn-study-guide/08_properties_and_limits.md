# 08. Properties and limitations of GCN

[English](08_properties_and_limits.md) | [Русский](08_properties_and_limits.ru.md) | [Čeština](08_properties_and_limits.cs.md)

[Contents](README.md) | [← 07. Task and training](07_task_and_training.md) | Appendices: [AA. A history of GCN](AA_gcn_history.md), [AB. GCN on the example graph](AB_gcn_on_example.md)

## Why this part

To understand a method means to understand not only why it works but also when it does **not** work. Most limitations of GCN follow directly from what was covered in parts 04–06: the graph operator of the layer is fixed, preserves low frequencies and mixes the features of the neighbourhood with weights that depend only on the degrees. This part covers five limitations (oversmoothing, heterophily, expressive power, scalability, long-range dependencies), related models that work around them, and experiments with which these properties can be checked.

Needed: everything from parts 04–07, especially the spectrum of $S$ and its eigenvector $\sqrt{\widetilde d}$.

## 1. Oversmoothing

### 1.1 The phenomenon

Each GCN layer mixes the features of a node with the features of its neighbours (a weighted sum with smoothing properties). After many layers the representations of all nodes of one component become almost identical in direction – they differ only by a factor that depends on the degree – and the classifier can no longer tell them apart. Kipf and Welling (appendix B) observed that the best results are obtained with 2–3 layers; without residual connections, models deeper than about 7 layers are hard to train.

### 1.2 Explanation through the spectrum

Without weights and nonlinearities, $k$ layers are $S^kX$. By part 01 (functions of a matrix) $S^k=U \mathrm{diag}(\mu_i^k) U^\top$. The spectrum of $S$ lies in $(-1,1]$, and the value $\mu=1$ occurs exactly once for each connected component, with eigenvector $\sqrt{\widetilde d}$ (restricted to the component). All other $|\mu_i|<1$, so $\mu_i^k\to0$. In the limit only the projection onto these vectors remains:

```math
\left(S^kx\right)_v\ \xrightarrow{k\to\infty}\ \sqrt{\widetilde d_v}\cdot\frac{\sum_{u\in C}\sqrt{\widetilde d_u} x_u}{\sum_{u\in C}\widetilde d_u},
```

where $C$ is the component of node $v$. **The whole signal within a component reduces to a single number multiplied by $\sqrt{\widetilde d_v}$**: nodes differ only by their degree.

### 1.3 An example on graph C1

The signal $x=(1; -1; 2; 0; 3)$, repeated multiplication by $S$:

| $k$ | node 0 | node 1 | node 2 | node 3 | node 4 |
|---|---|---|---|---|---|
| 0 | 1 | −1 | 2 | 0 | 3 |
| 1 | 0.146 | 0.811 | 0.646 | −0.354 | 3 |
| 2 | 0.360 | 0.358 | 0.610 | 0.110 | 3 |
| 5 | 0.317 | 0.450 | 0.348 | 0.285 | 3 |
| 10 | 0.317 | 0.449 | 0.318 | 0.316 | 3 |
| 20 | 0.317 | 0.449 | 0.317 | 0.317 | 3 |

The limit by the formula: $\sqrt{\widetilde d}=(\sqrt2,2,\sqrt2,\sqrt2)$ on the star, $\sum\sqrt{\widetilde d_u}x_u=3\sqrt2-2\approx2.243$, $\sum\widetilde d_u=10$; the leaf nodes give $\sqrt2\cdot0.2243\approx0.317$, the centre $2\cdot0.2243\approx0.449$. The three leaves have become indistinguishable. The isolated node (a separate component) has not changed. The high-frequency component ($\mu=-0.25$) disappeared fastest, the medium one ($\mu=0.5$) more slowly.

For comparison: with row normalization, $(\widetilde D^{-1}\widetilde A)^k x$ converges to a **constant** value on the component (here 0.2) – the degree-weighted mean.

### 1.4 With weights and nonlinearities

The weight matrices $W$ can amplify the signal. ReLU itself does not increase the norm: $\lvert\max(0,z)\rvert\le\lvert z\rvert$ elementwise, it is 1-Lipschitz; but it changes the set of active coordinates and therefore complicates the spectral analysis. Because of this the rigorous result is harder. Oono and Suzuki (2020) showed that under certain conditions on the size of the weights, the outputs of a deep GCN approach exponentially fast a subspace in which the features are determined only by the degrees and the components – the model loses the ability to distinguish nodes.

### 1.5 What is done about it

The methods fall into several groups (only the names are given here for orientation):

- **residual connections**: $H^{(l+1)}=\sigma(SH^{(l)}W^{(l)})+H^{(l)}$ – already proposed in appendix B of Kipf and Welling; GCNII;
- **separating prediction and propagation**: APPNP (propagation by personalized PageRank with a "return" to the original features);
- **combining representations of different layers**: JKNet;
- **normalization and random edge removal**: PairNorm, DropEdge.

### 1.6 How to recognize oversmoothing

**A drop in accuracy with depth is not enough.** A deep GCN can work worse for other reasons as well: optimization is harder, gradients vanish or explode, the number of parameters and the overfitting grow. Therefore, besides accuracy, one needs a measure of how similar the node representations have become.

**Why not the Euclidean distance.** The mean pairwise Euclidean distance between the rows of $H$ is sensitive to scale. In the limit of symmetric normalization the rows within a component are proportional to $\sqrt{\widetilde d_v}$ (section 1.2): they point in the same direction but have different lengths, so the Euclidean distance does not tend to zero even in a completely "smoothed" state.

**The cosine distance between neighbours.** A convenient measure is the mean cosine distance between the representations of **neighbouring** nodes of the last hidden layer:

The cosine is undefined if one of the vectors is zero (for example, after ReLU all components of a representation can become zero). Therefore the mean is taken only over the edges both of whose endpoints have a nonzero representation:

```math
E_+=\left\{\{u,v\}\in E:\ \lVert h_u\rVert>0,\ \lVert h_v\rVert>0\right\},\qquad D_{\cos}=\frac{1}{\lvert E_+\rvert}\sum_{\{u,v\}\in E_+}\left(1-\frac{h_u^\top h_v}{\lVert h_u\rVert \lVert h_v\rVert}\right).
```

The cosine does not depend on the length of the vectors, so the factor $\sqrt{\widetilde d_v}$ does not affect it: if the limiting representation of a component is nonzero, then in the limit of oversmoothing $D_{\cos}\to0$. Caveats:

- **excluded edges** – together with $D_{\cos}$ one must report the fraction of edges not included in $E_+$; if $E_+$ is empty, the metric is undefined;
- **connected components** – the sum runs only over edges, so pairs from different components are not compared, and isolated nodes do not enter the measure.

A joint drop of accuracy and $D_{\cos}$ with increasing depth is evidence in favour of oversmoothing, but not proof: the other causes of degradation still need to be taken into account in the analysis.

## 2. Heterophily

### 2.1 The phenomenon

A **heterophilous** graph is one whose edges more often connect nodes of **different** classes (the edge homophily $h$ is low, part 07). Examples from the literature: networks of university web pages (Texas $h\approx0.11$, Wisconsin $\approx0.21$, Cornell $\approx0.30$), Wikipedia (Chameleon $\approx0.23$, Squirrel $\approx0.22$), an actor network (Actor $\approx0.22$). On such graphs GCN often loses even to an MLP, which does not see the graph.

### 2.2 Explanation

Under heterophily the indicator signals of the classes are **high-frequency** (part 05). A simple example: a path on which the classes alternate A, B, A, B. The GCN graph operator with the fixed response $1-\widetilde\lambda$ (part 06) weakens precisely the component that carries the label, and mixes the features of a node with the features of neighbours of another class. (This explanation is at the level of linear propagation; the full network with $W$ and ReLU can partly compensate for the effect, but the basic GCN usually loses on such graphs.)

### 2.3 What is done about it

- **separate the node's own features from the neighbours' features** (do not mix them into one sum): GraphSAGE with concatenation, H2GCN;
- **use distant neighbourhoods** (neighbours of neighbours may be of the same class);
- **learn the shape of the filter**, allowing high frequencies too: GPR-GNN, FAGCN. This is a return to the idea of ChebNet (part 06): trainable polynomial coefficients instead of a fixed response.

A caveat: it later turned out (Platonov et al., 2023) that some popular heterophilous datasets have problems (for example, duplicated nodes), and new datasets were proposed for evaluation. Conclusions about heterophily should be checked on several datasets.

## 3. Expressive power: the Weisfeiler–Leman test

### 3.1 The 1-WL algorithm

The **Weisfeiler–Leman test** (1-WL, color refinement) is a classical heuristic for checking graph isomorphism:

1. each node is assigned an initial "colour" (the same for all, or based on features);
2. at each step the new colour of a node = a hash of the pair (its own colour, the **multiset** of the neighbours' colours);
3. repeat until the partition into colours stops changing;
4. if the colour histograms of two graphs differ, the graphs are certainly non-isomorphic; if they coincide, the test gives no answer.

This is the same "neighbour aggregation + update" scheme as in message passing (part 04). In appendix A Kipf and Welling describe the GCN layer as a differentiable parameterized generalization of a 1-WL step.

### 3.2 The result of Xu et al. (2019)

- Any message-passing GNN distinguishes graphs **no better** than 1-WL.
- Exactly the level of 1-WL is reached by a model with **injective** aggregation – a sum followed by an MLP: **GIN**, $h_v'=\mathrm{MLP}\big((1+\varepsilon)h_v+\sum_{u\in\mathcal N(v)}h_u\big)$.
- Aggregations such as the mean or the maximum lose information about the multiset: for example, the mean does not distinguish the neighbours $\{a,b\}$ from $\{a,a,b,b\}$. The normalized sum of GCN is also not injective in general, so GCN is in general weaker than 1-WL.

### 3.3 An example where none of this helps

Two graphs on 6 nodes: two separate triangles and one cycle of six nodes. Every node has exactly two neighbours. With identical initial features 1-WL will never separate the colours, and GCN will produce identical outputs at all nodes of both graphs: in a regular graph $S\mathbf 1=\mathbf 1$ (all degrees equal 3 with the self-loop, all row sums equal 1). Yet the graphs are obviously different: one has triangles, the other does not.

**How much this matters for node classification.** In Planetoid the nodes have rich features (thousands of words), and they distinguish the nodes better than the structure does. The 1-WL limitation shows up more strongly in tasks on whole graphs (molecules), where there are few features and the structure decides everything.

## 4. Scalability

- **Full-batch training**: every step requires the whole $S$ and the representations of all nodes at each layer. For Cora this is a trifle; for graphs with millions of nodes it does not fit into GPU memory.
- **Neighbourhood explosion**: when training on mini-batches of nodes, $L$ layers require the whole $L$-neighbourhood of each node in the batch, and it grows roughly as (mean degree)$^L$.

Approaches: **neighbour sampling** (GraphSAGE – a fixed number of random neighbours at each level), **partitioning the graph into clusters** (Cluster-GCN), **subgraph sampling** (GraphSAINT), **precomputing** the propagation (SGC: $S^KX$ is computed once in advance).

## 5. Long-range dependencies and over-squashing

For nodes at distance $r$ to influence each other, at least $r$ layers are needed, and many layers lead to oversmoothing. In addition, information from an exponentially growing neighbourhood is compressed into a vector of fixed length, especially at the "bottlenecks" of the graph (bridges between communities). Alon and Yahav (2021) called this **over-squashing**. Oversmoothing and over-squashing together limit the ability of GCN to use long-range structure.

## 6. Other limitations of the basic GCN

- **The graph is fixed**: the structure is not learned; the model cannot correct noisy or missing edges.
- **Edge weights and edge features**: the basic formula works with an unweighted graph. (`GCNConv` in PyG allows scalar edge weights, but not edge feature vectors.)
- **Directed graphs**: the derivation relies on the symmetric Laplacian; the layer contract of stage 03 rejects directed input.
- **The same treatment of all neighbours**: the weights depend only on the degrees, not on the content (part 04, isotropy).

## 7. Related models

| Model | Idea | Which limitation of GCN it addresses |
|---|---|---|
| **SGC** (Wu et al., 2019) | remove the nonlinearities: $\mathrm{softmax}(S^KXW)$, precompute $S^KX$ | shows that the main strength of GCN lies in low-pass smoothing; scalability |
| **GraphSAGE** (Hamilton et al., 2017) | neighbour sampling, concatenation of the node and the aggregate | scalability, inductiveness, heterophily |
| **GAT** (Veličković et al., 2018) | neighbour weights are computed by attention over the features | isotropy, fixed weights |
| **GIN** (Xu et al., 2019) | sum + MLP | expressive power up to the level of 1-WL |
| **APPNP** (Gasteiger et al., 2019) | propagation by personalized PageRank | oversmoothing, long-range dependencies |
| **ChebNet** (Defferrard et al., 2016) | a trainable polynomial filter of degree $K$ | the fixed shape of the filter |
| **graph transformers** | attention between all pairs of nodes, positional encodings from the eigenvectors of the Laplacian | long-range dependencies, over-squashing (full attention between all pairs costs on the order of $N^2$; scalable variants use approximate attention) |

Graph transformers combine the ideas of parts 04 and 05: local message passing and spectral coordinates of the nodes. Dwivedi and Bresson (2020) proposed using the eigenvectors of the Laplacian as positional encodings; GraphGPS (Rampášek et al., 2022) combines local message passing with global attention and specifically considers scalable attention variants with linear complexity.

## 8. How to check these properties experimentally

Some of the claims of this part can be checked on Planetoid with a small experiment. The 1-WL limitations, scalability and the general role of heterophily require other data and settings (sections 2–4). The table gives examples of possible experiments, not the plan of a specific project.

| Claim | Experiment | What is expected |
|---|---|---|
| the graph helps | GCN versus MLP on the same features and split | GCN noticeably higher on homophilous graphs |
| the main strength is smoothing | GCN versus SGC ($K=2$) | similar accuracy |
| oversmoothing | accuracy and the cosine distance between neighbours $D_{\cos}$ at different depths | maximum accuracy at 2–3 layers, then a joint drop of accuracy and $D_{\cos}$ |
| the role of normalization | symmetric versus row normalization | a small difference |
| the role of self-loops | $S$ versus $D^{-1/2}AD^{-1/2}$ without self-loops | worse or less stable without self-loops |
| robustness of the result | several seeds and random splits | a spread of the order of a percent |
| homophily | compute $h$ for Cora, CiteSeer, PubMed | on the order of 0.74–0.81 |
| structure without features | GCN with the identity matrix instead of $X$ | lower than with features |

## 9. Connection to the project

| Property | Where it shows up in stage 03 |
|---|---|
| components are independent, the isolated node keeps itself | check C6 and the oversmoothing example (node 4) |
| the eigenvector $\sqrt{\widetilde d}$ | the section "Why the normalization is symmetric" of the stage 03 guide |
| composition without nonlinearity = $S^2XW$ | section 2.3 of the stage 03 guide (the basis of SGC) |
| directed graphs are not supported | check C9, the graph contract |

## Self-check questions

1. What is oversmoothing, and what does $S^kx$ converge to on a connected component?
2. Why do nodes differ only by their degree in the limit?
3. How does the limit with symmetric normalization differ from the limit with row normalization?
4. Why does GCN work poorly on heterophilous graphs? Explain in frequency terms.
5. Describe one step of the 1-WL algorithm.
6. Why can a message-passing GNN not distinguish graphs better than 1-WL?
7. Why does GCN not distinguish two triangles from a hexagon when the features are identical?
8. What is neighbourhood explosion?
9. How does over-squashing differ from oversmoothing?
10. Which experiment will show that the graph really helps?
11. What do ChebNet, GPR-GNN and graph transformers have in common from the point of view of part 05?

## Answers

1. The convergence of the features of all nodes of a component after many layers; $S^kx\to$ a vector proportional to $\sqrt{\widetilde d}$ on the component.
2. Only the eigenvalue 1 with eigenvector $\sqrt{\widetilde d}$ survives; there is one coefficient per component.
3. Symmetric normalization gives a vector proportional to $\sqrt{\widetilde d}$; row normalization gives a constant vector on the component.
4. Under heterophily, the indicator signals of the classes may contain a substantial high-frequency component. The linear graph operator $S$ mixes the features of neighbours of different classes and may weaken useful differences. Its response $g(\widetilde\lambda)=1-\widetilde\lambda$ is not monotone in modulus, so one cannot claim that every higher frequency is suppressed more strongly than every lower one. This explanation concerns the operator $S$; the behaviour of the whole GCN with trainable $W$ and ReLU requires separate caveats.
5. New colour of a node = hash(its own colour, the multiset of the neighbours' colours).
6. If 1-WL has given two nodes the same colours, their rooted neighbourhood trees are identical, and any message-passing GNN will compute identical representations for them.
7. Both graphs are 2-regular; with identical features $S\mathbf 1=\mathbf 1$, and all nodes have identical inputs at every layer.
8. The growth of the number of nodes needed to compute the output of one node, roughly as (mean degree)$^L$ with the number of layers $L$.
9. Oversmoothing is the loss of differences between node representations under repeated propagation. In the linear model $S^kX$ the limiting rows within a component are determined by its common vector and the factor $\sqrt{\widetilde d_v}$; when the common vector is nonzero, they coincide in direction but not necessarily in value. Over-squashing is the compression of information from a large neighbourhood into a representation of fixed dimension, especially when it passes through bottlenecks of the graph. These are different mechanisms; a drop in accuracy by itself proves neither of them.
10. A comparison of GCN with an MLP on the same features and split, with hyperparameters tuned for both models.
11. All of them use the spectrum of the Laplacian more flexibly than GCN: they learn the shape of the filter or use the eigenvectors as node coordinates.

## Sources

- T. N. Kipf, M. Welling, *Semi-Supervised Classification with Graph Convolutional Networks*, ICLR 2017, appendices A–B: <https://arxiv.org/abs/1609.02907>
- Q. Li, Z. Han, X.-M. Wu, *Deeper Insights into Graph Convolutional Networks for Semi-Supervised Learning*, AAAI 2018: <https://arxiv.org/abs/1801.07606>
- K. Oono, T. Suzuki, *Graph Neural Networks Exponentially Lose Expressive Power for Node Classification*, ICLR 2020: <https://arxiv.org/abs/1905.10947>
- K. Xu et al., *How Powerful are Graph Neural Networks?* (GIN), ICLR 2019: <https://arxiv.org/abs/1810.00826>
- J. Zhu et al., *Beyond Homophily in Graph Neural Networks*, NeurIPS 2020: <https://arxiv.org/abs/2006.11468>
- O. Platonov et al., *A Critical Look at the Evaluation of GNNs under Heterophily: Are We Really Making Progress?*, ICLR 2023: <https://arxiv.org/abs/2302.11640>
- U. Alon, E. Yahav, *On the Bottleneck of Graph Neural Networks and its Practical Implications*, ICLR 2021: <https://arxiv.org/abs/2006.05205>
- F. Wu et al., *Simplifying Graph Convolutional Networks*, ICML 2019: <https://arxiv.org/abs/1902.07153>
- J. Gasteiger (Klicpera), A. Bojchevski, S. Günnemann, *Predict then Propagate: Graph Neural Networks meet Personalized PageRank* (APPNP), ICLR 2019: <https://arxiv.org/abs/1810.05997>
- V. P. Dwivedi, X. Bresson, *A Generalization of Transformer Networks to Graphs*, 2020: <https://arxiv.org/abs/2012.09699>
- L. Rampášek et al., *Recipe for a General, Powerful, Scalable Graph Transformer* (GraphGPS), NeurIPS 2022: <https://arxiv.org/abs/2205.12454>
- W. L. Hamilton, R. Ying, J. Leskovec, *Inductive Representation Learning on Large Graphs*, NeurIPS 2017: <https://arxiv.org/abs/1706.02216>
- P. Veličković et al., *Graph Attention Networks*, ICLR 2018: <https://arxiv.org/abs/1710.10903>

---

[Contents](README.md) | [← 07. Task and training](07_task_and_training.md) | Appendices: [AA. A history of GCN](AA_gcn_history.md), [AB. GCN on the example graph](AB_gcn_on_example.md)
