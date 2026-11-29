# 03. Neural network: the forward pass

[English](03_neural_network_forward.md) | [Русский](03_neural_network_forward.ru.md) | [Čeština](03_neural_network_forward.cs.md)

[Contents](README.md) | [← 02. A graph and its matrices](02_graphs_and_matrices.md) | [04. The GCN layer as message passing →](04_message_passing.md)

## Why this part

GCN is an ordinary neural network with one graph factor added. If the graph is removed, a GCN layer turns into an ordinary linear layer (check C5), and a two-layer GCN into a two-layer perceptron (MLP). This part explains the neural-network half of the formula $H'=\sigma(S H W+b)$: what $W$, $b$ and $\sigma$ are, why nonlinearity is needed and how the initial weights are chosen. Training (the loss function, gradients) is covered in part 07.

Needed from part 01: the matrix product, transposition.

## 1. An object as a feature vector

A neural network works with numbers, so every object is described by a **feature vector** $x\in\mathbb R^{F}$. In Cora a paper is described by 1433 binary features: $x_k=1$ if the $k$-th word of the vocabulary occurs in the paper ("bag of words"). For $N$ objects the vectors are stacked into the rows of a matrix $X\in\mathbb R^{N\times F}$.

The network turns the original description into a new one – a **representation** (embedding). A good representation makes the task simple: for example, papers of the same class end up close to each other.

## 2. Linear layer

### 2.1 Formula

A linear layer with weight matrix $W\in\mathbb R^{F_{\mathrm{in}}\times F_{\mathrm{out}}}$ maps a row $x$ to a row $h=xW$ of length $F_{\mathrm{out}}$:

```math
h_j=\sum_{k=1}^{F_{\mathrm{in}}}x_kW_{kj}.
```

Each output is a weighted sum of all inputs; column $j$ of the matrix $W$ is the set of weights of the $j$-th output. For all nodes at once: $H=XW$, of size $N\times F_{\mathrm{out}}$.

### 2.2 An example from the stage 03 notebook

The row $X_0=(-1.13; -0.01; -1.40)$ and

```math
W=\begin{pmatrix}1.24&-1.23\\-0.49&0.13\\-0.07&1.04\end{pmatrix}.
```

First output: $-1.13\cdot1.24+(-0.01)(-0.49)+(-1.40)(-0.07)=-1.2983$. Second: $(-1.13)(-1.23)+(-0.01)\cdot0.13+(-1.40)\cdot1.04=-0.0674$. The result is the row $h_0=(-1.2983; -0.0674)$ – exactly what the notebook prints.

### 2.3 The PyTorch convention

Papers (and the project) use the notation $xW$, where $x$ is a row. The module `torch.nn.Linear` stores the weight in transposed form `weight` of size $F_{\mathrm{out}}\times F_{\mathrm{in}}$ and computes $xW^\top$. Therefore, when the weights are copied into the reference `GCNConv`, $W^\top$ is written into `lin.weight`.

## 3. Bias and the affine map

The **bias** $b\in\mathbb R^{F_{\mathrm{out}}}$ is added to every row:

```math
H=XW+\mathbf 1b^\top .
```

Without a bias a zero input always gives a zero output; the bias makes it possible to shift the result. Strictly speaking, the map $x\mapsto xW+b$ with $b\ne0$ is not linear but **affine** (linear plus a constant shift). In neural networks it is nevertheless often called a "linear layer".

In a GCN layer the bias is added **after** aggregation over the graph: $Z=S(XW)+\mathbf 1b^\top$. If it were added before aggregation, it would be multiplied by $S$, and nodes with different row sums of $S$ would receive different shifts (stage 03 guide, section 2.3).

## 4. Weight sharing

The same matrix $W$ is applied to **every** row of $X$. This is called **weight sharing**. Consequences:

- the number of parameters does not depend on the number of nodes $N$: a model for Cora (2708 nodes) and for PubMed (19,717) with the same $F_{\mathrm{in}}$, $F_{\mathrm{out}}$ has the same $W$;
- nodes are processed by one rule, and the numbering of nodes does not matter;
- parameters trained on labelled nodes are applied to all the others.

In GCN weight sharing is preserved: the graph decides **whose** features are mixed, and the shared $W$ decides **how** they are transformed.

## 5. Why nonlinearity is needed

### 5.1 A composition of linear layers is linear

Two linear layers in a row:

```math
(XW_1)W_2=X(W_1W_2)=XW',
```

that is, they are equivalent to one layer with matrix $W'=W_1W_2$. No matter how many linear layers you stack, the model stays linear and can separate classes only by hyperplanes. Depth without nonlinearity adds nothing.

### 5.2 Activation functions

This is why an elementwise nonlinear **activation function** $\sigma$ is placed between layers:

| Function | Formula | Features |
|---|---|---|
| **ReLU** | $\max(0,z)$ | simple, derivative 0 or 1, the default in GCN |
| sigmoid | $1/(1+e^{-z})$ | values in $(0,1)$, the gradient vanishes at the edges |
| tanh | $\tanh z$ | values in $(-1,1)$ |

**ReLU** zeroes negative values and passes positive ones through. An example from the notebook: the output of a layer with bias

```math
Z=\begin{pmatrix}-0.5080&-0.3538\\-0.6039&0.8527\\0.7161&-0.1908\\-0.5602&0.8534\\-0.1193&-0.1504\end{pmatrix}\ \xrightarrow{\ \mathrm{ReLU}\ }\ \begin{pmatrix}0&0\\0&0.8527\\0.7161&0\\0&0.8534\\0&0\end{pmatrix}.
```

At the point $z=0$ ReLU has no ordinary derivative (a kink); in practice 0 or 1 is used.

### 5.3 A specific feature of GCN

In GCN the graph operator $S$ appears in every layer. Without nonlinearity a two-layer model gives $S(SXW_1)W_2=S^2XW'$. This is still a linear map of $X$, but **not** a single layer: $S^2$ covers neighbours at distance 2. The SGC model (part 08) is built exactly this way – and works almost as well as GCN. Nonlinearity adds expressive power over the features, while the coverage of neighbours is added by the powers of $S$.

## 6. Multilayer perceptron (MLP)

An **MLP** is a chain of "linear + activation" layers:

```math
H^{(1)}=\sigma(XW^{(0)}+b^{(0)}),\qquad Z=H^{(1)}W^{(1)}+b^{(1)}.
```

- a **hidden layer** is an intermediate one; its width (for example, 16) is a hyperparameter;
- **depth** is the number of layers;
- the output of the last layer for classification is the **logits**, one number per class; softmax turns them into probabilities (part 07).

The universal approximation theorem states that an MLP with one sufficiently wide hidden layer can approximate a broad class of continuous functions on a bounded domain arbitrarily well. This is a statement about what is possible, not that such a network is easy to train on a small number of examples.

An MLP is applied to each node **independently** and does not see the graph. Therefore an MLP on the features $X$ is a natural baseline: the difference in accuracy between GCN and MLP shows how much the graph contributes.

## 7. How many parameters a two-layer GCN for Cora has

The Kipf and Welling architecture: $1433\to16\to7$.

| Layer | Weights | Bias | Total |
|---|---|---|---|
| 1 | $1433\cdot16=22\ 928$ | 16 | 22,944 |
| 2 | $16\cdot7=112$ | 7 | 119 |
| total | | | **23,063** |

(The paper's formula is written without a bias; `GCNConv` in PyG adds one by default. Without bias there are 23,040 parameters.) Yet the model is trained on 140 labelled nodes – there are far more parameters than examples. This is why regularization is so important in part 07.

The graph operator $S$ adds no parameters: it is fixed and not trained.

## 8. Weight initialization

Before training, the weights must be given initial values.

- **Zeros do not work**: all outputs of the layer would be identical, so would the gradients, and the neurons would never become different (the symmetry problem).
- **Too large** random weights blow up the values from layer to layer, **too small** ones damp them.

**Glorot (Xavier) initialization** draws the weights uniformly from the interval

```math
\left[-\sqrt{\frac{6}{F_{\mathrm{in}}+F_{\mathrm{out}}}},\ \sqrt{\frac{6}{F_{\mathrm{in}}+F_{\mathrm{out}}}}\right].
```

The idea is to keep the variance of the signal consistent in the forward and backward passes under standard assumptions about the inputs. Examples of the bounds: for $3\times2$ it is $\pm\sqrt{6/5}\approx\pm1.095$; for the first Cora layer $1433\times16$ it is $\pm\sqrt{6/1449}\approx\pm0.064$. The bias is usually initialized with zeros. Kipf and Welling use exactly Glorot; `GCNLayer` in the stage 03 notebook is built the same way.

## 9. Node representations

The output of the hidden layer $H^{(1)}\in\mathbb R^{N\times16}$ is the **representations** (embeddings) of the nodes: each node is described by 16 numbers instead of 1433. They can be visualized (for example, with t-SNE in 2D) to see whether the classes separate. In GCN these representations take into account both the features of a node and the features of its neighbourhood.

## 10. Connection to the project

| Concept | Where it appears |
|---|---|
| $XW$, weight sharing | `gcn_layer`: `X @ W` |
| bias after aggregation | section 2.3 of the stage 03 guide |
| `nn.Linear` and $W^\top$ | copying the weights into `GCNConv`, check C5 |
| ReLU outside the layer | the cell after C2 |
| Glorot | `torch.nn.init.xavier_uniform_` in the `GCNLayer` constructor |
| a graph without edges = a linear layer | check C5 |

## Self-check questions

1. What is the size of $W$ if the input has 1433 features and the output 16?
2. Why are two linear layers without activation equivalent to one?
3. How does an affine map differ from a linear one?
4. Why is the bias in GCN added after multiplication by $S$?
5. What is weight sharing, and why does the number of parameters not depend on $N$?
6. Why can't all weights be initialized with zeros?
7. What is the Glorot initialization bound for a $16\times7$ layer?
8. What does comparing GCN with an MLP on the same features give?
9. How does the model $S^2XW$ differ from $SXW$, even though both are linear in $X$?

## Answers

1. $1433\times16$.
2. $(XW_1)W_2=X(W_1W_2)$ by associativity.
3. An affine map contains a constant shift $b$: $f(0)=b\ne0$.
4. So that every node receives the same $b$; otherwise the shift would be multiplied by the row sums of $S$, which differ between nodes.
5. One $W$ is applied to all nodes; its size depends only on $F_{\mathrm{in}}$ and $F_{\mathrm{out}}$.
6. All neurons of the layer would compute the same thing and receive identical gradients.
7. $\pm\sqrt{6/23}\approx\pm0.511$.
8. An estimate of the contribution of the graph: an MLP sees only the node's features.
9. $S^2$ mixes features at distances of up to two steps, $S$ only up to one.

## Sources

- I. Goodfellow, Y. Bengio, A. Courville, *Deep Learning*, chapter 6: <https://www.deeplearningbook.org/contents/mlp.html>
- M. Nielsen, *Neural Networks and Deep Learning* (a simple introduction): <http://neuralnetworksanddeeplearning.com/>
- X. Glorot, Y. Bengio, *Understanding the difficulty of training deep feedforward neural networks*, AISTATS 2010.
- PyTorch documentation, `torch.nn.Linear`: <https://docs.pytorch.org/docs/stable/generated/torch.nn.Linear.html>
- The stage 03 guide of the gcn-core project.

---

[Contents](README.md) | [← 02. A graph and its matrices](02_graphs_and_matrices.md) | [04. The GCN layer as message passing →](04_message_passing.md)
