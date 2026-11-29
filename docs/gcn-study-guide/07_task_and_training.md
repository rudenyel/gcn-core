# 07. The GCN task and training

[English](07_task_and_training.md) | [Русский](07_task_and_training.ru.md) | [Čeština](07_task_and_training.cs.md)

[Contents](README.md) | [← 06. Deriving the GCN formula](06_gcn_derivation.md) | [08. Properties and limitations of GCN →](08_properties_and_limits.md)

## Why this part

Parts 04–06 describe the **layer**. But GCN in the paper by Kipf and Welling is also a **problem setting** (semi-supervised node classification), a **loss function** by which the model learns, and a set of **regularization techniques** without which a model with 23 thousand parameters trained on 140 labelled nodes would simply memorize the answers. This part collects everything needed to understand how GCN is trained and to evaluate the result honestly.

Needed: MLP, logits, initialization (part 03); the GCN layer and the receptive field (part 04); the quadratic form of the Laplacian (part 05).

## 1. The setting: semi-supervised node classification

We are given a graph with $N$ nodes, features $X$ for **all** nodes and class labels for only a small part of the nodes – the set $\mathcal Y_L$. The task is to predict the labels of the rest.

- **Node classification** – an answer is needed for each node, not for the graph as a whole.
- **Semi-supervised**: training uses both labelled data (the labels $\mathcal Y_L$) and unlabelled data (the features and links of all nodes).
- **Transductive** setting: the graph and the features of the test nodes are available during training; only their labels are hidden. Unlike the **inductive** setting, where new nodes or graphs appear at test time (GraphSAGE).

### 1.1 The standard Planetoid split

Kipf and Welling use the split of Yang, Cohen, Salakhutdinov (2016):

| | Cora | CiteSeer | PubMed |
|---|---|---|---|
| labelled for training (20 per class) | 140 | 120 | 60 |
| validation | 500 | 500 | 500 |
| test | 1000 | 1000 | 1000 |
| fraction of labelled nodes (label rate) | 0.052 | 0.036 | 0.003 |

The **validation** set is needed for choosing hyperparameters and for early stopping; the **test** set only for the final evaluation.

## 2. The main assumption: homophily

**Homophily** – connected nodes tend to have the same labels. The simplest measure is **edge homophily**:

```math
h=\frac{|\{(u,v)\in E:\ y_u=y_v\}|}{\lvert E\rvert},
```

the fraction of edges connecting nodes of the same class. For Cora $h\approx0.81$, CiteSeer $\approx0.74$, PubMed $\approx0.80$ (Zhu et al., 2020). In the language of part 05: the indicator signals of the classes (the columns of the label matrix in one-hot encoding) are **low-frequency** in a homophilous graph. The GCN graph operator preserves low frequencies and weakens the rest (part 06), so these two facts agree. What happens with low homophily – part 08.

## 3. How the task was solved before GCN

### 3.1 Laplacian regularization

The classical approach (Kipf and Welling, equation 1): train an ordinary classifier $f(X)$ on the labelled nodes and add a penalty for non-smooth predictions over the graph:

```math
\mathcal L=\mathcal L_0+\lambda \mathcal L_{\mathrm{reg}},\qquad\mathcal L_{\mathrm{reg}}=\sum_{i,j}A_{ij} \lVert f(X_i)-f(X_j)\rVert^2 .
```

If $F=f(X)$ is an $N\times K$ matrix with $K$ output channels, then $F^\top LF$ is a $K\times K$ matrix, and the scalar penalty is its trace:

```math
\operatorname{tr}\!\left(F^\top LF\right)=\frac12\sum_{i,j}A_{ij} \lVert F_i-F_j\rVert^2,
```

where the factor $\tfrac12$ accounts for each pair of nodes entering the sum twice. In the paper this is written as $f(X)^\top\Delta f(X)$ without the trace and without the factor. For one channel this is exactly the quadratic form of the Laplacian from part 05. Limitation: it is assumed that an edge means **only** similarity, and the model $f$ itself does not see the graph.

Kipf and Welling propose something different: feed the graph directly into the model, $f(X,A)$, and train it only on the label loss $\mathcal L_0$. The graph then influences the representations, not only the penalty.

### 3.2 Label propagation

The labels of the labelled nodes repeatedly "spread" along the edges (by averaging over neighbours), while the labelled nodes are held at their values. Node features are not used. This is a strong baseline on homophilous graphs.

## 4. The model

```math
Z=\mathrm{softmax}\!\left(S \mathrm{ReLU}\!\left(S X W^{(0)}\right)W^{(1)}\right)
```

(equation 9). $S$ is computed once in advance. Sizes for Cora:

| Step | Size |
|---|---|
| $X$ | $2708\times1433$ |
| $XW^{(0)}$, $W^{(0)}\in\mathbb R^{1433\times16}$ | $2708\times16$ |
| $H=\mathrm{ReLU}(S XW^{(0)})$ | $2708\times16$ |
| $S HW^{(1)}$, $W^{(1)}\in\mathbb R^{16\times7}$ | $2708\times7$ – logits |
| $Z=\mathrm{softmax}(\cdot)$ row-wise | $2708\times7$ – class probabilities |

Two layers – the 2-neighbourhood of each node (part 04). The prediction is built for **all** nodes at once.

## 5. Softmax: from logits to probabilities

For a row of logits $o=(o_1,\dots,o_K)$:

```math
\mathrm{softmax}(o)_k=\frac{e^{o_k}}{\sum_je^{o_j}}.
```

All values are positive and sum to 1. Example: $o=(2,1,0)$, $e^o\approx(7.389;\ 2.718;\ 1)$, the sum is $11.107$, the probabilities are $\approx(0.665;\ 0.245;\ 0.090)$. Adding the same constant to all logits does not change the probabilities.

The predicted class is the index of the largest probability (which is also the index of the largest logit).

## 6. Cross-entropy over the labelled nodes

Labels are written **one-hot**: $Y_{lk}=1$ if node $l$ belongs to class $k$, otherwise 0. The loss function (equation 10):

```math
\mathcal L=-\sum_{l\in\mathcal Y_L}\sum_{k=1}^{K}Y_{lk}\ln Z_{lk}.
```

For each labelled node a single term remains, $-\ln(\text{probability of the correct class})$. In the example above: if the correct class is the 1st, the loss is $-\ln0.665\approx0.41$; if the 3rd, $-\ln0.090\approx2.41$. A confident mistake is punished heavily.

**The key point:** the sum runs only over $\mathcal Y_L$. In code this is done with a mask: the model computes $Z$ for all nodes, and only the rows in `train_mask` are taken into the loss. In the authors' code the cross-entropy is **averaged** over the training nodes, and the L2 penalty (section 9.2) is added to it separately. Switching from a sum to a mean changes not only the step scale: with an unchanged L2 coefficient the relative weight of the regularization also changes.

## 7. Why unlabelled nodes still help

The loss contains only 140 Cora nodes, but:

- the output of a labelled node $v$ depends on the features of **all** nodes of its 2-neighbourhood, including unlabelled ones;
- therefore the gradient updates $W^{(0)}$, $W^{(1)}$ taking the features of unlabelled nodes into account;
- the trained $W$ (shared by all nodes, part 03) are then applied to all nodes, and each node gets a prediction from its own neighbourhood.

The graph is the channel through which information from a few labels reaches the other nodes.

## 8. Training: gradients and the optimizer

### 8.1 Gradient descent

The parameters $\theta$ (all $W$ and $b$) are updated in the direction that decreases the loss:

```math
\theta\leftarrow\theta-\eta \nabla_\theta\mathcal L,
```

where $\eta$ is the **learning rate**. One pass over the data is an **epoch**. In GCN the whole graph fits in memory, so each epoch is one step over the whole graph (**full-batch** training).

**Adam** is a popular modification: each parameter has its own adaptive step size that takes the history of gradients into account. Kipf and Welling use Adam with $\eta=0.01$.

### 8.2 Where gradients come from: backpropagation

**The chain rule**: if $\mathcal L$ depends on $Z$ and $Z$ depends on $W$, then $\partial\mathcal L/\partial W$ is assembled from $\partial\mathcal L/\partial Z$ and $\partial Z/\partial W$. **Backpropagation** applies this rule layer by layer from the output to the input; PyTorch **autograd** does it automatically.

Connection to stage 03. There the function $L=\sum Z_{vj}R_{vj}$ had $\partial L/\partial Z=R$, and

```math
\frac{\partial L}{\partial W}=(SX)^\top R,\qquad\frac{\partial L}{\partial X}=S^\top RW^\top .
```

In real training the role of $R$ is played by the gradient of the cross-entropy with respect to the logits. For the softmax + cross-entropy combination it is very simple:

```math
\frac{\partial\mathcal L}{\partial o_l}=Z_l-Y_l\quad\text{for }l\in\mathcal Y_L,\qquad 0\ \text{for the other nodes}.
```

That is, "predicted probabilities minus the correct answer", and only in the rows of labelled nodes. The factor $S^\top$ in the backward pass spreads this gradient over the neighbours – symmetrically to how the forward pass collected the features. This is exactly why the gradient checks C3–C4 of stage 03 matter: training uses the same formula, only with a different $R$.

## 9. Overfitting and regularization

**Overfitting** – the model describes the training examples well but generalizes poorly to new ones. A GCN for Cora has about 23 thousand parameters (part 03) and only 140 labels – the risk is huge. Three techniques from the paper:

### 9.1 Dropout

During training each element of a layer's input is zeroed with probability $p$, and the remaining ones are multiplied by $1/(1-p)$ so that the mean does not change. The network cannot rely on individual features and learns robust combinations. During evaluation dropout is turned off. In GCN $p=0.5$, applied to the input of each layer.

### 9.2 L2 regularization (weight decay)

A term $\lambda\sum w^2$ is added to the loss – a penalty for large weights that pulls them towards zero. Kipf and Welling use $\lambda=5\cdot10^{-4}$, and only for the first layer (which holds almost all the parameters).

### 9.3 Early stopping

Training runs for up to 200 epochs and stops earlier when the **validation** loss stops improving. This prevents the model from "training on" until it memorizes the training labels.

The sources describe the rule differently. The text of the paper: stop if the validation loss does not decrease for 10 consecutive epochs. The authors' published code (`train.py`): stop if the current validation loss is greater than the **mean** of the ten previous values. Before reproducing, one of the rules must be explicitly chosen and fixed.

### 9.4 Summary of the Kipf and Welling hyperparameters (citation datasets)

| Parameter | Value |
|---|---|
| layers | 2 |
| hidden units | 16 |
| dropout | 0.5 |
| L2 (first layer) | $5\cdot10^{-4}$ |
| optimizer, learning rate | Adam, 0.01 |
| epochs (maximum) | 200 |
| early stopping | a window of 10 epochs on the validation loss (the paper text and the code differ, section 9.3) |
| initialization | Glorot |
| features | row-normalized |

The hyperparameters were tuned on the Cora validation set and used unchanged for CiteSeer and PubMed.

## 10. Evaluation and results

**The metric** is accuracy on 1000 test nodes: the fraction of correct predictions.

Results from table 2 of the paper (accuracy, %). The GCN row is the mean accuracy over 100 runs with random weight initialization on the standard split; the "random splits" row is the mean and the **standard error** over 10 random splits.

| Method | CiteSeer | Cora | PubMed |
|---|---|---|---|
| ManiReg (Laplacian regularization) | 60.1 | 59.5 | 70.7 |
| LP (label propagation) | 45.3 | 68.0 | 63.0 |
| DeepWalk (embeddings without features) | 43.2 | 67.2 | 65.3 |
| Planetoid | 64.7 | 75.7 | 77.2 |
| **GCN** | **70.3** | **81.5** | **79.0** |
| GCN, 10 random splits (mean ± std. error) | 67.9 ± 0.5 | 80.1 ± 0.5 | 78.9 ± 0.7 |

How to read this honestly:

- **One split is one sample.** The "random splits" row shows that on other splits with the same number of labels the accuracy is lower and has a spread.
- **Randomness of initialization and dropout.** The result of one run depends on the seed; it is correct to average over several runs and report the spread. The number 81.5% is the mean over 100 runs, so it cannot be treated as a requirement for a single run.
- **Standard error and standard deviation are different quantities.** The deviation describes the spread of individual results, the standard error the uncertainty of the mean; it is smaller than the deviation by a factor of about $\sqrt n$ for $n$ repetitions.
- **Comparison under equal conditions.** Shchur et al. (2018) showed that the ranking of models can change when the split changes and hyperparameters are tuned fairly for all models.
- **Controlling the contribution of the graph.** An MLP on the same features (without the graph) is a mandatory baseline: the difference GCN − MLP shows how much the structure contributes (part 03).

## 11. Connection to the project

| Concept | Where in the project |
|---|---|
| datasets, features, labels, masks | stages 01–02 |
| row normalization of features | discussed at stages 01–02, not performed in the layer |
| the layer $S(XW)+b$ | stage 03 |
| gradients and their checks | stage 03, checks C3–C4 |
| two-layer model, loss, optimizer, accuracy | the next stages |

## Self-check questions

1. What makes the setting "semi-supervised" and "transductive"?
2. How many labelled nodes are there in the standard Cora split, and why?
3. What is edge homophily, and why is it important for GCN?
4. How does the approach of Kipf and Welling differ from Laplacian regularization?
5. Compute the softmax of the logits $(0,0,0)$.
6. Why is the cross-entropy summed only over the labelled nodes, while all nodes receive predictions?
7. How do unlabelled nodes influence training?
8. What is the gradient of the cross-entropy with respect to the logits of a labelled node? Of an unlabelled one?
9. Why are dropout, L2 and early stopping needed? What does each of them limit?
10. Why are separate validation and test sets used for evaluation?
11. Why is the accuracy of a single run on a single split insufficient evidence?

## Answers

1. Both the labels of some nodes and the features/links of all nodes are used; the test nodes are present in the graph during training, only their labels are hidden.
2. 140: 20 for each of the 7 classes.
3. The fraction of edges between nodes of the same class; with high homophily the indicator signals of the classes are smooth (low-frequency), and the GCN graph operator preserves low frequencies.
4. The graph is fed into the model itself, $f(X,A)$, rather than being used only in a penalty for non-smoothness; the loss is only over the labels.
5. $(1/3,1/3,1/3)$.
6. Only they have labels; but the model computes $Z$ for all nodes, and the trained shared $W$ give predictions to all.
7. Their features enter the outputs of the labelled nodes through the receptive field and therefore affect the gradients with respect to $W$.
8. $Z_l-Y_l$ for a labelled node; zero for an unlabelled one (at the output level; further on, $S^\top$ spreads the gradient over the neighbours).
9. They limit overfitting: dropout limits the reliance on individual features, L2 the size of the weights, early stopping the duration of fitting to the training labels.
10. The validation set is used for decisions (hyperparameters, stopping), so the estimate on it is optimistic; the test set remains untouched for an honest final evaluation.
11. The result depends on the seed and on the particular split; one needs the spread over runs and splits and a comparison with baselines under the same conditions.

## Sources

- T. N. Kipf, M. Welling, *Semi-Supervised Classification with Graph Convolutional Networks*, ICLR 2017, sections 1, 3, 5 and table 2: <https://arxiv.org/abs/1609.02907>
- Z. Yang, W. Cohen, R. Salakhutdinov, *Revisiting Semi-Supervised Learning with Graph Embeddings* (Planetoid), ICML 2016: <https://arxiv.org/abs/1603.08861>
- J. Zhu et al., *Beyond Homophily in Graph Neural Networks: Current Limitations and Effective Designs*, NeurIPS 2020: <https://arxiv.org/abs/2006.11468>
- O. Shchur et al., *Pitfalls of Graph Neural Network Evaluation*, 2018: <https://arxiv.org/abs/1811.05868>
- N. Srivastava et al., *Dropout: A Simple Way to Prevent Neural Networks from Overfitting*, JMLR 2014.
- D. P. Kingma, J. Ba, *Adam: A Method for Stochastic Optimization*, ICLR 2015: <https://arxiv.org/abs/1412.6980>
- The stage 03 guide of the gcn-core project, section 6.

---

[Contents](README.md) | [← 06. Deriving the GCN formula](06_gcn_derivation.md) | [08. Properties and limitations of GCN →](08_properties_and_limits.md)
