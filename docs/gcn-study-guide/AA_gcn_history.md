# Appendix AA. A history of GCN

[English](AA_gcn_history.md) | [Русский](AA_gcn_history.ru.md) | [Čeština](AA_gcn_history.cs.md)

[Contents](README.md) | [01. Course map](01_linear_algebra.md) | [06. Deriving the GCN formula](06_gcn_derivation.md) | [07. Task and training](07_task_and_training.md)

## Why this appendix

The main guide (parts 01–08) covers the theory of GCN topic by topic. This appendix answers two other questions: **how** GCN came about – which methods for working with graphs existed earlier and why they were unsuitable for large graphs – and **what exactly** was done in the paper by Kipf and Welling (2017), with which GCN became a standard neural-network layer. The first part is history, the second is a walkthrough of the paper: its content, results, limitations and what the paper does not claim.

# Part I. How GCN came about

## 1. What the main problem was

Representing a graph by an adjacency matrix, and hence by a tensor, was possible long before GCN. Neural networks on graphs also already existed. The main difficulty lay elsewhere: **through what** the convolution on a graph was computed. Spectral convolutional networks defined the convolution through the **full** basis of eigenvectors of the Laplacian – a dense matrix $U$ of size $N\times N$. It has to be computed (on the order of $N^3$ operations), stored ($N^2$ numbers), and the signal has to be multiplied by it on every pass (on the order of $N^2$ operations). (Methods that need only a few eigenvectors do not need the full basis – see section 2.1.)

The decisive technique – replacing a function of the eigenvalues with **a polynomial of the sparse matrix itself** – appeared before Kipf and Welling (Hammond et al., 2011; Defferrard et al., 2016). Kipf and Welling pushed this technique to its limit, removed the amplification of the norm in the graph operator and turned the result into a simple layer.

### Timeline

| Years | Direction | Works | Limitation |
|---|---|---|---|
| 2000–2006 | spectral and graph-based ML methods | spectral clustering, Laplacian eigenmaps, label propagation, manifold regularization | different limitations: separate stages without representation learning, only the graph without features, or an $N\times N$ kernel matrix |
| 2005–2009 | the first graph neural networks | Gori et al.; Scarselli et al. | iterations to a fixed point, expensive and difficult training |
| 2011 | signal processing on graphs | Hammond et al. | approximation by Chebyshev polynomials – without eigendecomposition |
| 2014 | spectral CNN | Bruna et al. | eigendecomposition, $N$ parameters per filter, non-locality |
| 2014–2016 | node embeddings | DeepWalk, LINE, node2vec, Planetoid | DeepWalk, LINE, node2vec: two stages, no features; Planetoid: features and labels, but not a convolutional architecture |
| 2015–2016 | spatial models | Duvenaud et al.; Atwood, Towsley; Niepert et al. | poor scalability or $O(N^2)$ |
| 2016 | ChebNet | Defferrard et al. | the first fast spectral network, $O(K\lvert E\rvert)$ |
| 2016–2017 | **GCN** | **Kipf, Welling** | one step over the graph per layer, an operator without norm amplification, end-to-end training |
| 2017–2019 | generalizations | MPNN, GraphSAGE, GAT, GIN, SGC, PyG, DGL | – |

## 2. What existed before GCN

### 2.1 Purely mathematical methods (2000s)

- **Spectral clustering** (Shi, Malik, 2000; Ng, Jordan, Weiss, 2002) and **Laplacian eigenmaps** (Belkin, Niyogi, 2003): the first eigenvectors of the Laplacian are used as node coordinates (part 05). A full decomposition of a dense matrix would cost on the order of $N^3$ operations, but usually only a few leading eigenvectors of a sparse matrix are needed, and they are computed much more cheaply by iterative methods (for example, the Lanczos method). The main limitation is elsewhere: this is a separate stage without learning, and node features are not taken into account.
- **Label propagation** (Zhu et al., 2003): known labels "spread" along the edges. The iterative version is cheap but uses only the graph, without features. The exact solution requires a matrix inversion – again on the order of $N^3$.
- **Manifold regularization** (Belkin et al., 2006): kernel methods with a penalty $f^\top Lf$ for non-smoothness (part 05); the standard setting uses an $N\times N$ kernel matrix that has to be inverted.
- **Graph kernels** (for example, the Weisfeiler–Leman kernel, Shervashidze et al., 2011) – for classifying whole graphs. Graphs are compared pairwise, so the cost is quadratic in their number.

These methods have different limitations, and they should not be reduced to one. A full dense spectral basis does cost $N^2$ memory and $N^3$ time; partial spectral methods make do with a few eigenvectors and scale better. What many of them have in common is that the graph and the features are used separately: the graph provides coordinates or a penalty, and the node representations are not learned together with the classifier.

### 2.2 The first neural networks on graphs

Gori et al. (2005) and Scarselli et al. (2009) proposed the original "graph neural network" (Graph Neural Network): node states are updated repeatedly from the neighbours by a contraction mapping until they converge to a fixed point. Each pass consists of iterations until convergence, and a contractivity constraint is imposed on the weights. Such networks are expensive and hard to train.

Later models (2015–2016): the convolutions of Duvenaud et al. for molecules use separate weights for each node degree and scale poorly; the diffusion model of Atwood and Towsley has complexity $O(N^2)$; the model of Niepert et al. turns node neighbourhoods into ordered sequences for a one-dimensional CNN.

### 2.3 Node embeddings (2014–2016)

**DeepWalk** (Perozzi et al., 2014) generates random walks on the graph and trains the skip-gram model from word2vec (Mikolov et al., 2013) on them, as if the walks were sentences and the nodes were words. Developments: LINE (Tang et al., 2015), node2vec (Grover, Leskovec, 2016). These methods are fast but work in **two separate stages**: first embeddings from the graph structure alone, then a separate classifier; node features and labels do not take part in building the embeddings. **Planetoid** (Yang et al., 2016) is organized differently: it uses both features and labels, training the embeddings jointly with the classifier; in its inductive variant the node embedding is computed from the features. The difference between GCN and Planetoid is not in the use of features but in the architecture: the graph enters the layer directly as an aggregation operator. The standard split of Cora, CiteSeer and PubMed is taken from the Planetoid work.

### 2.4 Spectral convolutional networks

Bruna et al. (2014) carried convolution over to graphs through the frequency domain (parts 05–06):

```math
g_\theta\star x=U g_\theta(\Lambda) U^\top x .
```

This is already a neural network on tensors, but with three problems:

- an eigendecomposition on the order of $N^3$;
- multiplication by the dense $U$ on every pass, on the order of $N^2$;
- $N$ parameters per filter and non-locality: the output of a node depends on the whole graph.

## 3. Where the main optimization happened

### 3.1 Step 1. A polynomial instead of eigenvectors (Hammond, 2011 → Defferrard, 2016)

The key identity (part 01, section 7):

```math
U p(\Lambda) U^\top=p(L).
```

If the filter is a polynomial of degree $K$ in the eigenvalue, it can be applied **without computing $U$**: it is enough to multiply the signal by the sparse $L$ $K$ times. Hammond et al. proposed using Chebyshev polynomials – they are numerically stable on the interval $[-1,1]$. Defferrard et al. built on this the convolutional network **ChebNet** with fast localized filters. The cost dropped from $N^2$–$N^3$ to the order of $K\lvert E\rvert$, and the filter became $K$-local.

**This is exactly where the graph stopped requiring dense matrices.**

### 3.2 Step 2. Simplification to the limit (Kipf, Welling, 2016–2017)

Kipf and Welling did three things (part 06):

1. **$K=1$ and one weight matrix per layer.** A layer is one multiplication by a sparse matrix and one by a dense one. Wide coverage is gained through depth – a stack of layers.
2. **Renormalization trick.** The operator $I+D^{-1/2}AD^{-1/2}$ with spectrum $[0,2]$ blows up or damps the values when applied repeatedly. It was replaced by $S=\widetilde D^{-1/2}(A+I)\widetilde D^{-1/2}$ with spectrum $(-1,1]$: the graph operator no longer amplifies the norm, which improves numerical stability. This does not guarantee stable training of a deep network – that also depends on the weights $W$ (part 06, section 6.4).
3. **End-to-end training on features and graph at once.** The graph is fed directly into the model $f(X,A)$ rather than being used only as a penalty for non-smoothness or as a separate embedding stage. The model learns only from the labels, but features and links are used for all nodes.

The result is the layer $Z=S X \Theta$ with complexity on the order of $\lvert E\rvert FC$, linear in the number of edges.

## 4. The scale of the gain

| Method | Time | Memory per graph | Cora ($N=2708$) | PubMed ($N=19\ 717$) |
|---|---|---|---|---|
| full eigendecomposition (spectral CNN) | $\sim N^3$ once | dense $U$, $N^2$ numbers | $\sim2\cdot10^{10}$ operations | $\sim7.7\cdot10^{12}$ operations |
| multiplication by the dense $U$ | $\sim N^2F$ per pass | $N^2$ numbers | 7.3 million numbers | 389 million numbers, about 3.1 GB in float64 |
| ChebNet | $\sim K(\lvert E\rvert+N)F$ | sparse | – | – |
| GCN, one layer | $\sim(\lvert E\rvert+N)F$ | sparse | 13,264 nonzeros | about 108 thousand nonzeros |

For PubMed the dense matrix takes gigabytes, the sparse one about a megabyte. Hence the linear scalability of GCN.

## 5. Why GCN, and not ChebNet, became the standard

In terms of cost, ChebNet had already solved the main problem. GCN won through simplicity and quality.

- **Quality.** In the comparison of layer variants in the paper itself (section 10.2 below), Chebyshev with $K=3$ gives 79.5% on Cora, with $K=2$ 81.2%, and GCN 81.5%; on PubMed the difference is larger: 74.4 and 73.8% against 79.0%. A simpler model with fewer parameters overfits less when labels are scarce.
- **Implementation.** A layer is two standard tensor operations (`sparse @ dense` and `dense @ dense`). Automatic differentiation and GPUs work "out of the box", without eigendecomposition and without iterations until convergence. The authors' code was open, and the result was easy to reproduce.
- **Clarity.** The same layer can be read without spectral theory: each node adds up its own features and the features of its neighbours with weights that depend on the degrees, and multiplies the result by the shared $W$ (part 04).

## 6. What came after

- **A general framework.** Gilmer et al. (2017) described models of this type as **message passing**: message – aggregation – update. GCN became a special case (part 04).
- **Generalizations of the layer.** GraphSAGE (Hamilton et al., 2017) – neighbour sampling and inductive learning; GAT (Veličković et al., 2018) – neighbour weights are computed by an attention mechanism; GIN (Xu et al., 2019) – maximal expressive power within the Weisfeiler–Leman test; SGC (Wu et al., 2019) – GCN without nonlinearities with almost the same accuracy.
- **Libraries.** PyTorch Geometric (Fey, Lenssen, 2019) and DGL (Wang et al., 2019) made graph layers standard components; the reference `GCNConv` in the gcn-core project is taken from PyG.
- **Study of limitations.** Oversmoothing (Li, Han, Wu, 2018), heterophily, expressive power, fair evaluation (Shchur et al., 2018) – part 08.
- **Graph transformers** (since 2020, for example Dwivedi, Bresson, 2020): attention between all nodes and positional encodings from the eigenvectors of the Laplacian – a return of spectral ideas in a new form.

## 7. Summary of part I

The computational breakthrough – the move from eigenvectors to polynomials of a sparse matrix – was made by Hammond et al. (2011) and Defferrard et al. (2016). The contribution of Kipf and Welling was to take this technique down to one step over the graph per layer, to remove the amplification of the norm in the graph operator through the renormalization trick, and to show that a simple two-layer network trained end to end on features and graph outperforms all previous approaches. After this, graph convolution became an ordinary neural-network layer, just like a linear or a convolutional one.

# Part II. The paper by Kipf and Welling (ICLR 2017)

## 8. The task and the main idea

**The task.** A graph is given; features are known for all nodes, labels for only a small part of them. The labels of the remaining nodes must be predicted. This is semi-supervised transductive node classification (part 07).

**The starting point.** Before GCN, the graph was usually used as a penalty for non-smooth predictions (Laplacian regularization, part 05):

```math
\mathcal L=\mathcal L_0+\lambda \operatorname{tr}\!\left(F^\top LF\right),\qquad F=f(X).
```

(The paper writes $f(X)^\top\Delta f(X)$; for several output channels the scalar penalty is the trace of this matrix, part 07, section 3.1.)

The authors note that such an approach assumes that an edge means only similarity, and the model $f$ itself does not see the graph.

**The idea of the paper.** Feed the graph directly into the model, $f(X,A)$, and train it only on the labels of the labelled nodes. The layer of the model is obtained from spectral convolution on a graph by a first-order approximation. The result as stated in the abstract:

- a scalable semi-supervised method based on a graph convolutional network;
- the architecture is motivated by a localized first-order approximation of spectral convolutions;
- the running time grows linearly with the number of edges;
- the hidden layers encode both the graph structure and the node features.

## 9. Content by section

### 9.1 Section 2: fast approximate convolutions on graphs

The chain of derivation (in detail – part 06):

| Eq. | Formula | Step |
|---|---|---|
| 3 | $g_\theta\star x=U g_\theta U^\top x$ | spectral convolution over the eigenvectors of $L_{\mathrm{sym}}=I-D^{-1/2}AD^{-1/2}$ |
| 4–5 | $g_{\theta'}\star x\approx\sum_{k=0}^{K}\theta_k'T_k(\bar L) x$, $\bar L=\frac{2}{\lambda_{\max}}L_{\mathrm{sym}}-I$ | Chebyshev polynomials, complexity $O(\lvert E\rvert)$ |
| 6 | $\theta_0'x-\theta_1'D^{-1/2}AD^{-1/2}x$ | $K=1$, $\lambda_{\max}\approx2$ |
| 7 | $\theta (I+D^{-1/2}AD^{-1/2}) x$ | $\theta=\theta_0'=-\theta_1'$ |
| – | $I+D^{-1/2}AD^{-1/2}\ \to\ \widetilde D^{-1/2}\widetilde A\widetilde D^{-1/2}$ | renormalization trick, $\widetilde A=A+I$ |
| 8 | $Z=\widetilde D^{-1/2}\widetilde A\widetilde D^{-1/2}X\Theta$, $\Theta\in\mathbb R^{C\times F}$ | many channels, complexity $O(\lvert E\rvert FC)$ |

(In the paper the rescaled Laplacian is denoted $\tilde L$; in this guide it is $\bar L$, so as not to confuse it with the graph with self-loops.)

The propagation rule of one layer with which the paper begins (equation 2):

```math
H^{(l+1)}=\sigma\!\left(\widetilde D^{-1/2}\widetilde A\widetilde D^{-1/2}H^{(l)}W^{(l)}\right).
```

### 9.2 Section 3: semi-supervised node classification

The two-layer model (equation 9), with $\hat A=\widetilde D^{-1/2}\widetilde A\widetilde D^{-1/2}$ computed in advance:

```math
Z=\mathrm{softmax}\!\left(\hat A \mathrm{ReLU}\!\left(\hat AXW^{(0)}\right)W^{(1)}\right).
```

The loss function is the cross-entropy over the labelled nodes $\mathcal Y_L$ only (equation 10):

```math
\mathcal L=-\sum_{l\in\mathcal Y_L}\sum_{f=1}^{F}Y_{lf}\ln Z_{lf}.
```

Training is full-batch: the whole graph is used at every step.

### 9.3 Section 4: related work

A review of two directions – semi-supervised learning on graphs and neural networks on graphs. Their content is presented in part I of this appendix (sections 2–3).

### 9.4 Section 5: experiments

**Data.**

| Dataset | Type | Nodes | Edges | Classes | Features | Label rate |
|---|---|---|---|---|---|---|
| CiteSeer | citation | 3,327 | 4,732 | 6 | 3,703 | 0.036 |
| Cora | citation | 2,708 | 5,429 | 7 | 1,433 | 0.052 |
| PubMed | citation | 19,717 | 44,338 | 3 | 500 | 0.003 |
| NELL | knowledge graph | 65,755 | 266,144 | 210 | 5,414 | 0.001 |

The citation networks are taken from the work of Sen et al. (2008), the split from Planetoid (Yang et al., 2016): 20 labelled nodes per class, 500 for validation, 1000 for testing. NELL is obtained from the knowledge graph of Carlson et al. (2010); it has one labelled example per class.

(The number of Cora edges in the paper is 5,429; the data loaded with PyG have 10,556 directed columns, that is, 5,278 undirected links. The gcn-core project relies on the data actually loaded.)

**Hyperparameters** (citation datasets):

| Parameter | Value |
|---|---|
| layers | 2 |
| hidden units | 16 (64 for NELL) |
| dropout | 0.5 (0.1 for NELL) |
| L2, first layer only | $5\cdot10^{-4}$ ($10^{-5}$ for NELL) |
| optimizer | Adam, learning rate 0.01 |
| epochs | up to 200; early stopping on the validation loss with a window of 10 epochs (the text says "10 epochs without improvement", the code compares with the mean of the 10 previous values) |
| initialization | Glorot |
| features | row-normalized |

The hyperparameters were tuned on the Cora validation set and transferred unchanged to CiteSeer and PubMed.

### 9.5 Sections 6–7: results and discussion

The results are in section 10, the conclusions and limitations in section 11 of this appendix.

### 9.6 Appendices of the paper

- **A. Relation to the Weisfeiler–Leman algorithm.** The GCN propagation rule is a differentiable parameterized generalization of the one-dimensional WL algorithm; with normalizing coefficients $c_{ij}=\sqrt{d_id_j}$ one obtains the GCN rule. An untrained three-layer GCN with random weights produces embeddings for the karate club comparable to DeepWalk; with training on only four labelled nodes, the communities become linearly separable (part 08, section 3).
- **B. Model depth.** In 5-fold cross-validation on the three citation datasets with all labels, models with 2–3 layers turn out best. Residual connections are added for deep models; without them, models deeper than about 7 layers are hard to train, and overfitting grows with the number of parameters (part 08, section 1).

## 10. Results

### 10.1 Comparison with other methods (table 2, accuracy, %)

| Method | What it is | CiteSeer | Cora | PubMed | NELL |
|---|---|---|---|---|---|
| ManiReg | Laplacian regularization | 60.1 | 59.5 | 70.7 | 21.8 |
| SemiEmb | semi-supervised embeddings | 59.6 | 59.0 | 71.1 | 26.7 |
| LP | label propagation | 45.3 | 68.0 | 63.0 | 26.5 |
| DeepWalk | random-walk embeddings | 43.2 | 67.2 | 65.3 | 58.1 |
| ICA | iterative classification | 69.1 | 75.1 | 73.9 | 23.1 |
| Planetoid | label-aware embeddings | 64.7 | 75.7 | 77.2 | 61.9 |
| **GCN** | this paper | **70.3** | **81.5** | **79.0** | **66.0** |
| GCN, 10 random splits | mean ± standard error | 67.9 ± 0.5 | 80.1 ± 0.5 | 78.9 ± 0.7 | 58.4 ± 1.7 |

The GCN row is the mean accuracy over 100 runs with random weight initialization on the standard split. The random-splits row is the mean and the standard error (not the standard deviation) over 10 random splits. GCN training time: 7, 4, 38 and 48 seconds respectively.

### 10.2 Comparison of layer variants (table 3, accuracy, %)

Each row is a step of the derivation from section 2 of the paper, tested experimentally.

| Variant | Propagation model | CiteSeer | Cora | PubMed |
|---|---|---|---|---|
| Chebyshev, $K=3$ | $\sum_{k=0}^{3}T_k(\bar L)X\Theta_k$ | 69.8 | 79.5 | 74.4 |
| Chebyshev, $K=2$ | $\sum_{k=0}^{2}T_k(\bar L)X\Theta_k$ | 69.6 | 81.2 | 73.8 |
| first order (eq. 6) | $X\Theta_0+D^{-1/2}AD^{-1/2}X\Theta_1$ | 68.3 | 80.0 | 77.5 |
| single parameter (eq. 7) | $(I+D^{-1/2}AD^{-1/2})X\Theta$ | 69.3 | 79.2 | 77.4 |
| **renormalization trick (eq. 8)** | $\widetilde D^{-1/2}\widetilde A\widetilde D^{-1/2}X\Theta$ | **70.3** | **81.5** | **79.0** |
| neighbours only | $D^{-1/2}AD^{-1/2}X\Theta$ | 68.7 | 80.5 | 77.8 |
| MLP | $X\Theta$ | 46.5 | 55.1 | 71.4 |

### 10.3 Scalability (section 6.3 of the paper)

The epoch time was measured on random graphs ($N$ nodes, $2N$ random edges, identity features) on GPU and CPU. With a sparse $A$ the memory grows as $O(\lvert E\rvert)$; the results are shown in figure 2 of the paper.

### 10.4 How to read the results

1. **The graph gives the main gain.** On Cora the MLP gets 55.1%, GCN 81.5%: a difference of 26 points. The differences between the layer variants are a few points.
2. **The simplifications of the derivation do not hurt quality.** The final variant with the renormalization trick is the best on all three datasets. The more expressive Chebyshev with $K=2,3$ is noticeably worse on PubMed – probably overfitting with a very small label rate (this is an interpretation, not a claim of the authors).
3. **The advantage over predecessors comes mainly from combining features and graph.** LP and DeepWalk use only the graph; ManiReg and SemiEmb use the graph only as a regularizer.
4. **One split is one sample.** On random splits with the same number of labels the accuracy is lower and has a spread; this matters when comparing with new models (part 07, section 10).
5. **81.5% is a mean, not the result of a single run.** A separate run with a different seed can give a noticeably different value; the correct thing to compare with this number is a mean over several runs.

## 11. Conclusions and limitations named by the authors

**Conclusions.**

- The proposed layer propagates information over the graph efficiently, and its derivation from spectral convolution yields a simple and scalable model.
- GCN outperforms previous methods of semi-supervised classification on all four datasets, and training takes seconds to tens of seconds.
- The renormalization trick outperforms both the naive first-order model and higher-order Chebyshev models.

**Limitations and future work (section 7.2 of the paper).**

| Limitation | What the authors say | Where in the guide |
|---|---|---|
| memory | full-batch training: memory grows with the size of the data; mini-batches that take into account the $K$-neighbourhood of a $K$-layer network are needed | part 08, section 4 |
| directed edges and edge features | not supported directly; for NELL the graph was converted into an undirected bipartite graph with edge nodes | part 08, section 6 |
| locality | the model depends only on the $K$-neighbourhood | part 08, section 5 |
| equal weight of the self-loop and the neighbours | a parameter $\lambda$ in $\widetilde A=A+\lambda I$, trainable by gradient descent, is proposed | part 04 |

## 12. What the paper does not claim

So as not to attribute more to the paper than it contains:

- the spectral derivation is a **motivation** for the architecture, not a proof of its optimality (part 06, section 11);
- the experiments were carried out on one standard split plus a short check on random ones; there is no systematic comparison on many splits with hyperparameter tuning for all models – it appeared later (Shchur et al., 2018);
- behaviour on heterophilous graphs is not studied – this topic appeared later (part 08, section 2);
- the explanation of degradation with depth through oversmoothing was given later by other authors (Li, Han, Wu, 2018); the paper contains only the experiment of appendix B.

## Sources

**The paper and the code**

- T. N. Kipf, M. Welling, *Semi-Supervised Classification with Graph Convolutional Networks*, ICLR 2017: <https://arxiv.org/abs/1609.02907>; the authors' code: <https://github.com/tkipf/gcn>

**Methods before GCN**

- J. Shi, J. Malik, *Normalized Cuts and Image Segmentation*, IEEE TPAMI, 2000.
- A. Y. Ng, M. I. Jordan, Y. Weiss, *On Spectral Clustering: Analysis and an Algorithm*, NeurIPS 2002.
- M. Belkin, P. Niyogi, *Laplacian Eigenmaps for Dimensionality Reduction and Data Representation*, Neural Computation, 2003.
- X. Zhu, Z. Ghahramani, J. Lafferty, *Semi-Supervised Learning Using Gaussian Fields and Harmonic Functions*, ICML 2003.
- M. Belkin, P. Niyogi, V. Sindhwani, *Manifold Regularization: A Geometric Framework for Learning from Labeled and Unlabeled Examples*, JMLR 2006.
- N. Shervashidze et al., *Weisfeiler-Lehman Graph Kernels*, JMLR 2011.
- J. Weston, F. Ratle, H. Mobahi, R. Collobert, *Deep Learning via Semi-Supervised Embedding*, in *Neural Networks: Tricks of the Trade*, 2012.
- Q. Lu, L. Getoor, *Link-based Classification* (ICA), ICML 2003.

**The first graph neural networks and spatial models**

- M. Gori, G. Monfardini, F. Scarselli, *A New Model for Learning in Graph Domains*, IJCNN 2005.
- F. Scarselli et al., *The Graph Neural Network Model*, IEEE Transactions on Neural Networks, 2009.
- D. Duvenaud et al., *Convolutional Networks on Graphs for Learning Molecular Fingerprints*, NeurIPS 2015: <https://arxiv.org/abs/1509.09292>
- J. Atwood, D. Towsley, *Diffusion-Convolutional Neural Networks*, NeurIPS 2016: <https://arxiv.org/abs/1511.02136>
- M. Niepert, M. Ahmed, K. Kutzkov, *Learning Convolutional Neural Networks for Graphs*, ICML 2016: <https://arxiv.org/abs/1605.05273>

**Node embeddings**

- T. Mikolov et al., *Distributed Representations of Words and Phrases and their Compositionality*, NeurIPS 2013: <https://arxiv.org/abs/1310.4546>
- B. Perozzi, R. Al-Rfou, S. Skiena, *DeepWalk: Online Learning of Social Representations*, KDD 2014: <https://arxiv.org/abs/1403.6652>
- J. Tang et al., *LINE: Large-scale Information Network Embedding*, WWW 2015: <https://arxiv.org/abs/1503.03578>
- A. Grover, J. Leskovec, *node2vec: Scalable Feature Learning for Networks*, KDD 2016: <https://arxiv.org/abs/1607.00653>
- Z. Yang, W. Cohen, R. Salakhutdinov, *Revisiting Semi-Supervised Learning with Graph Embeddings* (Planetoid), ICML 2016: <https://arxiv.org/abs/1603.08861>

**The spectral line**

- D. K. Hammond, P. Vandergheynst, R. Gribonval, *Wavelets on Graphs via Spectral Graph Theory*, Applied and Computational Harmonic Analysis, 2011: <https://arxiv.org/abs/0912.3848>
- J. Bruna, W. Zaremba, A. Szlam, Y. LeCun, *Spectral Networks and Locally Connected Networks on Graphs*, ICLR 2014: <https://arxiv.org/abs/1312.6203>
- M. Defferrard, X. Bresson, P. Vandergheynst, *Convolutional Neural Networks on Graphs with Fast Localized Spectral Filtering* (ChebNet), NeurIPS 2016: <https://arxiv.org/abs/1606.09375>

**After GCN**

- J. Gilmer et al., *Neural Message Passing for Quantum Chemistry*, ICML 2017: <https://arxiv.org/abs/1704.01212>
- W. L. Hamilton, R. Ying, J. Leskovec, *Inductive Representation Learning on Large Graphs* (GraphSAGE), NeurIPS 2017: <https://arxiv.org/abs/1706.02216>
- P. Veličković et al., *Graph Attention Networks*, ICLR 2018: <https://arxiv.org/abs/1710.10903>
- K. Xu et al., *How Powerful are Graph Neural Networks?* (GIN), ICLR 2019: <https://arxiv.org/abs/1810.00826>
- F. Wu et al., *Simplifying Graph Convolutional Networks* (SGC), ICML 2019: <https://arxiv.org/abs/1902.07153>
- M. Fey, J. E. Lenssen, *Fast Graph Representation Learning with PyTorch Geometric*, 2019: <https://arxiv.org/abs/1903.02428>
- M. Wang et al., *Deep Graph Library: A Graph-Centric, Highly-Performant Package for Graph Neural Networks*, 2019: <https://arxiv.org/abs/1909.01315>
- Q. Li, Z. Han, X.-M. Wu, *Deeper Insights into Graph Convolutional Networks for Semi-Supervised Learning*, AAAI 2018: <https://arxiv.org/abs/1801.07606>
- O. Shchur et al., *Pitfalls of Graph Neural Network Evaluation*, 2018: <https://arxiv.org/abs/1811.05868>
- V. P. Dwivedi, X. Bresson, *A Generalization of Transformer Networks to Graphs*, 2020: <https://arxiv.org/abs/2012.09699>

**Data and training**

- P. Sen et al., *Collective Classification in Network Data*, AI Magazine, 2008.
- A. Carlson et al., *Toward an Architecture for Never-Ending Language Learning*, AAAI 2010.
- X. Glorot, Y. Bengio, *Understanding the Difficulty of Training Deep Feedforward Neural Networks*, AISTATS 2010.
- D. P. Kingma, J. Ba, *Adam: A Method for Stochastic Optimization*, ICLR 2015: <https://arxiv.org/abs/1412.6980>

---

[Contents](README.md) | [01. Course map](01_linear_algebra.md) | [06. Deriving the GCN formula](06_gcn_derivation.md) | [07. Task and training](07_task_and_training.md)
