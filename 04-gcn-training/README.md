# Stage 04. Training the own two-layer GCN on Cora, CiteSeer and PubMed

This guide accompanies [04_gcn_training.ipynb](04_gcn_training.ipynb). The notebook is written in English and remains the main executable material; the guide explains the theory needed to read it and goes through all sections of the notebook in the same order. All numbers below come from a previous local run of this study with the same protocol on a CPU and from the files that run wrote to the outputs folder. The distributed notebook is saved without cell outputs; its source was checked against a saved run in Google Colab on a CPU runtime, which is compared with the local results at the end of section 9. In a new run the times and the last digits of the numbers can differ.

This stage continues three earlier guides. The [stage 01 guide](../01-cora-baseline/README.md) describes how Cora is built, the public split and the transductive setting. The [stage 02 guide](../02-citeseer-pubmed-overview/README.md) compares Cora with CiteSeer and PubMed and discusses feature row normalization as a possible operation that had not yet been chosen. The [stage 03 guide](../03-gcn-layer/README.md) implements and checks one GCN layer on small graphs. Here a model is trained for the first time: two own layers of stage 03 are stacked into a network that classifies the nodes of the three Planetoid graphs. The next [stage 05 guide](../05-roman-overview/README.md) describes the fourth graph of the project, Roman-empire, without training.

From this guide the reader will learn:

- how semi-supervised transductive node classification works and how knowing the whole graph differs from using test labels;
- how two layers, ReLU, dropout and logits form the model and what sizes its matrices have;
- how feature row normalization differs from the adjacency normalization $S$;
- how the masked cross-entropy, the Adam step and weight decay on the first-layer weights only work;
- how the validation cross-entropy selects the checkpoint, why a deep copy is needed and why the test accuracy is computed once at the end;
- what five seeds and the sample standard deviation measure, and how to read the tables and training curves.

The introductory cell of the notebook states the goal, scope and contents of the stage. The goal is to train a two-layer GCN built from the own layer of stage 03 on three citation graphs in the order Cora → CiteSeer → PubMed, with five seeds per graph, selecting the model only on the validation nodes and computing the test accuracy exactly once per run after the selected checkpoint has been restored. The scope is limited to the public split, the CPU and the type `float32`; the data are the Planetoid files in the folder `data/Planetoid` of the project, and PyTorch Geometric downloads missing files on the first run. One short smoke run on Cora without test checks the training loop before the 15 final runs (3 graphs × 5 seeds). There is no hyperparameter search: all settings are fixed in section 1 before training. Other models, such as an MLP, other datasets and deeper networks belong to later stages. A separate paragraph warns that Run all performs the whole study, including the 15 final trainings; in the previous local run on a four-core CPU the whole notebook took about 34 minutes. The last paragraph of the cell lists the 12 sections and the closing cells with references and versions; below they are discussed in the same order.

## Theoretical background of training

### The task: semi-supervised transductive node classification

Each node of a Planetoid graph is a scientific paper. A node has a feature row (the words of the paper), citation links to other nodes and a label – the number of its topic class. The task of **node classification** is to predict the label of every node.

The setting is **semi-supervised**: only a small part of the nodes is labelled. In the public Planetoid split there are 140 training nodes in Cora, 120 in CiteSeer and 60 in PubMed, that is 20 per class. Another 500 nodes form the validation set and 1000 the test set. The remaining nodes belong to no mask but stay in the graph with their features and links.

The setting is **transductive**: during training the whole graph is available – the features and links of all nodes, including the validation and test nodes. This distinction is discussed in detail in the section "Transductive and inductive settings" of the [stage 01 guide](../01-cora-baseline/README.md). In one pass the model computes outputs for all $N$ nodes, because a GCN layer mixes the features of neighbours, and the neighbours of a training node can belong to the test set.

Knowing the graph does not mean knowing the test labels. The three groups of nodes are used differently:

| Mask | What is used from it | When |
|---|---|---|
| train | the labels enter the loss function and determine the gradients | at every training step |
| validation | the labels are used only for evaluation, without gradients; they select the checkpoint and the stopping moment | after every step |
| test | the labels are read once per run | only after the selected checkpoint has been restored |

A mask is a boolean vector of length $N$: the value True at a node means that the node belongs to the group. The masks of the three groups do not overlap. If the test labels influenced the choice of the epoch or of the settings, the test accuracy would no longer be an estimate on previously unused data: it would become part of the tuning and give an inflated picture. Therefore the protocol of the notebook forbids reading the test labels before the end of each run.

### From one layer of stage 03 to a two-layer model

Stage 03 implemented one GCN layer. Its operator is the normalized adjacency matrix with one self-loop per node:

$$
S = \widetilde{D}^{-1/2} (A + I) \widetilde{D}^{-1/2}, \qquad S_{vu} = \frac{(A + I)_{vu}}{\sqrt{\widetilde{d}_v \widetilde{d}_u}}.
$$

Here $A$ is the adjacency matrix of size $N \times N$ without self-loops, $I$ is the identity matrix, $\widetilde{d}_v$ is the degree of node $v$ after adding the self-loop, that is the number of neighbours plus one, and $\widetilde{D}$ is the diagonal matrix of these degrees. The normalization is **symmetric**: the weight of a link depends on the degrees of both ends. Therefore the row sums of $S$ are in general not equal to one, and $SX$ is not a plain average of the neighbours' features but a degree-weighted combination. A detailed derivation and an example with the weights $1/4$, $1/2$ and $1/\sqrt{8}$ are given in the section "Why the normalization is symmetric" of the [stage 03 guide](../03-gcn-layer/README.md). $S$ is fixed: it is built once from the graph and is not trained.

One layer computes $Z = S (XW) + \mathbf{1} b^{\top}$: the weight matrix $W$ is shared by all nodes, and the bias $b$ is added to every row **after** the aggregation. The two-layer model of stage 04 applies two such layers with a nonlinearity between them:

$$
H = \mathrm{ReLU}\left(S \mathrm{dropout}(\bar{X}) W^{(1)} + \mathbf{1} b^{(1)\top}\right),
$$

$$
Z = S \mathrm{dropout}(H) W^{(2)} + \mathbf{1} b^{(2)\top}.
$$

Notation and sizes:

| Symbol | Meaning | Size |
|---|---|---|
| $\bar{X}$ | features after row normalization (see below) | $N \times F$ |
| $W^{(1)}$, $b^{(1)}$ | weights and bias of the first layer | $F \times 16$ and a vector of length 16 |
| $H$ | hidden node representation after ReLU | $N \times 16$ |
| $W^{(2)}$, $b^{(2)}$ | weights and bias of the second layer | $16 \times C$ and a vector of length $C$ |
| $Z$ | logits – one number per node and class | $N \times C$ |
| $\mathbf{1}$ | a column of $N$ ones | $N \times 1$ |

$F$ is the number of features (1433 in Cora, 3703 in CiteSeer, 500 in PubMed), $C$ is the number of classes (7, 6 and 3). Row $i$ of the matrix $H$ holds the 16 numbers with which the network describes node $i$ after the first layer. Column $c$ of the matrix $Z$ holds the scores of class $c$ for all nodes.

**ReLU** replaces negative values with zero: $\mathrm{ReLU}(z) = \max(0, z)$ elementwise. Without it, with dropout switched off (as in evaluation mode) and a fixed $S$, the two layers would collapse into one affine map:

$$
Z = S^2 \bar{X} W^{(1)} W^{(2)} + (S \mathbf{1}) \left(b^{(1)\top} W^{(2)}\right) + \mathbf{1} b^{(2)\top}.
$$

The operator $S^2$ belongs to the part that is linear in $\bar{X}$. The biases give a term that does not depend on $\bar{X}$, but this is not the common bias of a single ordinary GCN layer: the vector $S \mathbf{1}$ of row sums of $S$ in general does not consist of ones, so the contribution of $b^{(1)}$ after the second aggregation differs between nodes. During training dropout places random masks between the two applications of $S$, and this formula does not apply to that mode. The nonlinearity lets the model build nonlinear boundaries between classes. Two applications of $S$ mean that the output of a node depends on nodes up to two steps away – the receptive field discussed for Cora in section 9 of the [stage 01 guide](../01-cora-baseline/README.md).

**Logits** are the outputs of the second layer before any transformation into probabilities. They can be arbitrary real numbers. The predicted class of a node is the index of the largest logit in its row.

The number of trainable parameters follows from the sizes: for Cora $1433 \cdot 16 + 16 + 16 \cdot 7 + 7 = 23063$, for CiteSeer 59366, for PubMed 8067. This is arithmetic on the parameter shapes, not a separate output of the notebook; it explains why the CiteSeer checkpoint files are larger than the others.

### Feature normalization by the row sum and adjacency normalization

The Planetoid features are non-negative: in Cora and CiteSeer they are binary word indicators, in PubMed TF/IDF weights (see the [stage 02 guide](../02-citeseer-pubmed-overview/README.md), section "Sum, Euclidean norm and row normalization"). Before training the notebook divides each feature row by its sum:

$$
\bar{X}_{ij} = \frac{X_{ij}}{\sum_k X_{ik}} \quad \text{if } \sum_k X_{ik} > 0, \qquad \bar{X}_{ij} = 0 \quad \text{otherwise}.
$$

After this the sum of every nonzero row equals one. For a binary row with $k$ active words, each active word gets the value $1/k$. A row of zeros stays zero: division by a zero sum is impossible, and the rule explicitly sets zero for such a row. Such rows exist only in CiteSeer – the 15 nodes without provided features described in stage 02.

The rule is not trained and does not use labels. It is defined **only for the non-negative features of these three graphs**: if a negative value occurred in the data, the notebook would stop with an error instead of shifting the values. With negative entries the row sum can be close to zero or negative, and dividing by it loses its meaning. Therefore the rule does not carry over automatically to Roman-empire, where about half of the feature entries are negative (see the [stage 05 guide](../05-roman-overview/README.md)).

Feature normalization and adjacency normalization are different operations:

| | Feature row normalization | Adjacency normalization |
|---|---|---|
| What changes | the rows of the matrix $X$, before they enter the model | the aggregation weights over the graph inside each layer |
| Formula | division of a row of $X$ by its sum | $S = \widetilde{D}^{-1/2} (A + I) \widetilde{D}^{-1/2}$ |
| Row sums of the result | 1 for nonzero rows | in general not 1 |
| Where it is defined | section 5 of the notebook | section 3 of the notebook, code of stage 03 |

### Logits, softmax and the masked cross-entropy

To compare the logits with the correct label, they are turned into probabilities by the **softmax** function:

$$
p_{ic} = \frac{\exp(Z_{ic})}{\sum_{c'} \exp(Z_{ic'})}.
$$

The numbers $p_{i1}, \dots, p_{iC}$ are positive and sum to 1. Softmax preserves the order of the logits, so the predicted class is the same for $Z$ and for $p$.

The **cross-entropy** (CE) of node $i$ with the correct class $y_i$ equals $-\log p_{i y_i}$. It is small when the model confidently assigns a high probability to the correct class and large for a confident mistake. The loss function of the notebook is the mean over the training nodes $V_{\mathrm{train}}$:

$$
\mathcal{L} = -\frac{1}{\lvert V_{\mathrm{train}} \rvert} \sum_{i \in V_{\mathrm{train}}} \log \frac{\exp(Z_{i y_i})}{\sum_{c} \exp(Z_{ic})}.
$$

`F.cross_entropy` receives the logits themselves and applies softmax internally in a numerically stable form; a separate softmax before it is not needed and would be a mistake. **Masking** means that only the training rows enter the sum: `logits[mask]` and `y[mask]` select them before the loss is computed. The labels of the other nodes do not affect the gradient, although logits are computed for all nodes.

A useful reference point: if the model knows nothing yet and gives every class the same probability $1/C$, the CE of each node equals $\ln C$. For $C = 7$, 6 and 3 this is about 1.946, 1.792 and 1.099. The saved validation losses after the first epoch are about 1.94 (Cora), 1.79 (CiteSeer) and 1.10 (PubMed) in all five seeds, so training indeed starts from nearly uniform guessing. This is explanatory arithmetic, not a check performed by the notebook.

The **accuracy** metric is the share of nodes of a mask whose largest logit is at the correct class:

$$
\mathrm{acc} = \frac{1}{\lvert V \rvert} \sum_{i \in V} [\arg\max_c Z_{ic} = y_i].
$$

The square brackets equal 1 when the condition holds and 0 otherwise. In the notebook the accuracy is stored as a fraction from 0 to 1 and converted to percent in the summary table. With 1000 test nodes, one correctly classified paper changes the test accuracy by 0.001, that is by 0.1 percentage points; with 500 validation nodes the step is 0.002.

CE and accuracy measure different things. Accuracy depends only on which class wins; CE also takes the confidence into account. Two models with the same accuracy can have different CE, and CE can decrease while the accuracy stays unchanged.

### Dropout: training and evaluation modes

**Dropout** randomly sets elements to zero during training. The notebook applies it with probability $p = 0.5$ to the input of the first layer ($\bar{X}$) and to the input of the second layer ($H$). Each element is set to zero independently with probability 0.5, and in the PyTorch implementation the kept elements are multiplied by $1/(1-p) = 2$, so that the mean value of the input does not change. At every step the dropout mask is new. Dropout keeps the model from relying on individual features and acts as regularization; its benefit was not measured separately here.

Dropout works only in **training mode**. `model.train()` switches this mode on, and `model.eval()` switches to evaluation mode, in which dropout becomes the identity. In the code this is passed as the argument `training=self.training` of the function `F.dropout`. Hence there are two different kinds of training loss:

- `train_loss_step` – the loss with dropout that drove the optimizer step; it is computed before the step and is random because of the dropout mask;
- `train_loss_eval` and `train_acc_eval` – the loss and accuracy on the same training nodes after the step, without dropout.

The validation metrics are also computed after the step, without dropout and without gradients. The curve of `train_loss_step` is therefore noisier than the others: part of its fluctuations is the randomness of dropout, not a change of the model.

### The Adam optimizer step and weight decay of the first layer

Training repeats one step many times. The notebook works with the **full batch**: every epoch is one pass over the whole graph and one parameter update. The word "epoch" here means exactly one optimizer step.

A step consists of three parts: compute the training loss in training mode, obtain the gradients by back-propagation (`loss.backward()`), and update the parameters (`optimizer.step()`). The optimizer is **Adam** with learning rate $\eta = 0.01$. For each parameter $\theta$ with gradient $g_t$ at step $t$, Adam keeps moving averages of the gradient and of its square:

$$
m_t = \beta_1 m_{t-1} + (1 - \beta_1) g_t, \qquad v_t = \beta_2 v_{t-1} + (1 - \beta_2) g_t^2,
$$

corrects their bias at the beginning of training and makes the step

$$
\hat{m}_t = \frac{m_t}{1 - \beta_1^t}, \qquad \hat{v}_t = \frac{v_t}{1 - \beta_2^t}, \qquad \theta_t = \theta_{t-1} - \eta \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon}.
$$

All operations are elementwise. Dividing by $\sqrt{\hat{v}_t}$ makes the step size of each element roughly comparable to $\eta$ regardless of the scale of its gradient. The notebook does not set the coefficients $\beta_1$, $\beta_2$ and $\epsilon$, so the defaults of `torch.optim.Adam` apply; they are not recorded in config.json. The method comes from the paper by Kingma and Ba listed in the section "Sources"; to read the notebook it is enough to understand that the step is determined by accumulated gradients, not only by the current one.

**Weight decay** in `torch.optim.Adam` adds $\lambda \theta$ to the gradient of a parameter before $m_t$ and $v_t$ are computed. For the first-layer weights with $\lambda = 0.0005$ the gradient

$$
g = \nabla_{W^{(1)}} \mathcal{L} + \lambda W^{(1)},
$$

is used, which coincides with the gradient of the penalty $\tfrac{\lambda}{2} \lVert W^{(1)} \rVert_F^2$ added to $\mathcal{L}$. The losses recorded in the history are the plain CE without this penalty: the decay acts only through the optimizer step. This is the variant of Adam with an L2 term added to the gradient, not AdamW with a separate weight shrinkage.

**Only** $W^{(1)}$ receives decay. The parameters are split into two groups: the first contains `layer1.weight` with weight decay 0.0005, the second `layer1.bias`, `layer2.weight` and `layer2.bias` with weight decay 0. This is part of the fixed protocol; this stage does not compare it with other decay variants.

### Checkpoint selection by validation and the role of test

The network is trained for at most 1000 epochs. After each epoch the validation cross-entropy is computed. A **checkpoint** is a saved state of all model parameters. The selection rule:

1. if the validation CE is **strictly smaller** than the best value so far, the current state is saved as the best one and the waiting counter is reset to zero;
2. on a tie or an increase the counter grows by 1; on a tie the earlier checkpoint is kept;
3. when the counter reaches 100 (**patience**), training stops;
4. if patience is not reached, training ends at epoch 1000 (`max_epochs`).

Therefore, when training stops by patience, the number of executed epochs equals the selected epoch plus 100: in Cora seed 0 epoch 607 is selected and 707 epochs are executed. At the end the selected checkpoint is restored, and only it is used further.

The selection uses CE, not accuracy, because this was fixed before training. CE is a continuous quantity, while the accuracy on 500 nodes changes in steps of 0.002 and often repeats; the rule "strictly smaller" on such a quantity would produce many ties. This explains the choice of criterion; it does not claim that CE is necessarily better for the test accuracy.

**Deep copy.** In PyTorch `model.state_dict()` returns a dictionary whose tensors share memory with the live model parameters. If it were saved without copying, the next optimizer step would also change the "saved" state, and after training the last epoch rather than the best one would be restored. `copy.deepcopy(model.state_dict())` creates independent copies of the tensors. In the notebook the deep copy is made in `train_run` at every new minimum of the validation CE, and `restore_and_verify` checks after training that the restored state reproduces the metrics of the selected epoch.

**Test** is completely absent from this loop. The training function receives only the training and validation masks. The test accuracy is computed by a separate function once per run, after the checkpoint has been restored, and each of its calls is recorded in a counter. Thus the choice of the epoch cannot depend on the test set.

### Seeds, repeated runs and the sample standard deviation

Training contains randomness: the initial weights (uniform Xavier/Glorot initialization) and the dropout masks at every step. A pseudo-random number generator is fully determined by its initial value, the **seed**. Before each run the notebook resets the Python, NumPy and PyTorch generators with the function `set_seed` and creates a new model and a new optimizer. The same seed on the same system gives the same sequence of random numbers.

For each graph five runs with seeds 0–4 were performed. All five use the same graph and the same public masks. Their spread shows only the influence of the initialization and of dropout. It does not measure how the result would change with a different split of the nodes, other settings, other hardware or other data.

The spread is described by the **sample standard deviation** with the divisor $n - 1$ (in NumPy `ddof=1`):

$$
s = \sqrt{\frac{1}{n - 1} \sum_{k=1}^{n} (a_k - \bar{a})^2}, \qquad \bar{a} = \frac{1}{n} \sum_{k=1}^{n} a_k.
$$

For the Cora test accuracy the values of the five seeds are 0.8200, 0.8310, 0.8220, 0.8190 and 0.8210. The mean is $\bar{a} = 0.8226$, the deviations are −0.0026, 0.0084, −0.0006, −0.0036 and −0.0016, and the sum of their squares is $93.2 \cdot 10^{-6}$. Dividing by $n - 1 = 4$ and taking the root gives $s \approx 0.00483$, that is 0.48 percentage points – exactly the value of the summary table. Five numbers are a small sample, and $s$ itself is imprecise; the notebook therefore does not build a confidence interval from it.

## 1. Setup and fixed protocol

The first markdown cell of the section lists the protocol that was fixed before any training and was not changed after the results were seen: the model $F \to 16 \to C$ with a bias in both layers and Xavier uniform weight initialization, dropout 0.5 before each layer during training only, ReLU after the first layer and logits at the output; CE on the training nodes only; Adam with lr 0.01 and weight decay 0.0005 on the first-layer weights only; at most 1000 epochs, strict minimum of the validation CE, patience 100 and restoring the best checkpoint; seeds 0–4 with the generators reset; test only after restoring. Each item is discussed in the theoretical part above.

At the end of this markdown cell it is stated that the next code cell installs PyTorch Geometric 2.8.1 only in Google Colab. This is the same cell as in the notebooks of stages 01–02: `import sys` and, if the module `google.colab` is loaded, the command `%pip install torch_geometric==2.8.1`; the other libraries are already installed in Colab. Nothing is installed in the local project environment.

The next code cell imports the libraries and records the start time. `copy` is needed for the deep copy of the checkpoint, `hashlib` for the SHA-256 fingerprints, `csv` and `json` for writing the results, and `random`, `numpy` and `torch` as the three sources of randomness that the seed resets. `torch_geometric` is used only to read the data with the class `Planetoid`; no PyG layers take part in the model.

In the previous local run the import output contained two warnings: a TqdmWarning about missing progress widgets and a FutureWarning about the deprecated `torch.jit.script`. Both arise when the libraries are imported, are not errors and do not affect the computations. The text of the warnings shows the path to the Python environment in which the notebook was run; the code does not depend on this path.

Then a code cell defines all protocol constants in one place: the order of the graphs Cora → CiteSeer → PubMed, the expected numbers of classes and the sizes of the public split (140/500/1000, 120/500/1000, 60/500/1000), `HIDDEN = 16`, `DROPOUT = 0.5`, `LR = 0.01`, `WEIGHT_DECAY_FIRST = 5e-4`, `MAX_EPOCHS = 1000`, `PATIENCE = 100`, seeds 0–4, the parameters of the smoke run (Cora, seed 0, at most 10 epochs), the CPU device and the type `float32`. `CHECK_TOL = 1e-6` is the tolerance within which the restored checkpoint must reproduce the recorded metrics of its epoch. In the previous local run the cell printed the versions Python 3.12.15, PyTorch 2.14.1+cpu, PyG 2.8.1, NumPy 2.5.4, Matplotlib 3.11.2, as well as 4 torch threads and all protocol values. There is no hyperparameter tuning: each value was chosen before training.

## 2. Data paths

All paths of the notebook are relative to the project root. The function `find_project_root` takes as the root the folder that contains the stage folder `04-gcn-training`: this is the current folder if the notebook is started from the project root, or the folder one level up if it is started from its own folder `04-gcn-training`. In both cases the same `data` and `outputs` are used. In a fresh Google Colab runtime there is no such folder, and the current folder of the runtime (`/content`) serves as the root. Absolute paths are neither used nor stored.

The Planetoid files are kept in `data/Planetoid` below the root. If they are already present – for example, after stages 01–02 – the reader of section 5 reads them; it downloads and processes the missing files on the first run. The results are written to `04-gcn-training/outputs`.

The cell prints the root relative to the working folder, as well as the data and results paths. In the previous local run the root was `'..'`: the notebook was started from its own folder.

## 3. Own operator and layer

The code cell of this section is copied character for character from the accepted notebook of stage 03 (the code cell with index 7). The markdown cell gives the SHA-256 of its source, `6da8be10…9707`; the same hash is recorded in config.json together with a note that the code was not changed. Hence the contract of stage 03 holds: a simple unweighted undirected graph; repeated columns and input self-loops are removed and exactly one self-loop per node is added; directed input is rejected with an error instead of being symmetrized.

The cell contains four definitions, discussed in detail in section 3 of the [stage 03 guide](../03-gcn-layer/README.md):

- `canonical_edge_index` checks and canonicalizes the edge list: it encodes a pair by the key $uN + v$, removes self-loops and repeats, and checks that every link has its reverse direction;
- `normalized_adjacency` builds $S$ as a sparse coalesced COO tensor, adding the self-loops and computing the degrees $\widetilde{d}$ with `index_add_`;
- `gcn_layer` computes `torch.sparse.mm(S, X @ W)` and adds $b$ after the aggregation;
- `GCNLayer` holds $W$ (Xavier uniform initialization) and $b$ (zeros) as parameters of a PyTorch module.

The definitions take the data type as an argument, `float64` by default. Stage 04 explicitly passes `dtype=torch.float32` to `normalized_adjacency` and `GCNLayer`, so no adapter to the code of stage 03 is needed. The type `float32` is chosen for training: it needs half the memory and matches the type of the loaded features, while the high precision of `float64` was needed in stage 03 for checks with small tolerances.

## 4. Model, loss and optimizer

The markdown cell writes down the formulas of the model $H$ and $Z$, the loss function $\mathcal{L}$ and the effect of weight decay – they are discussed in the theoretical part. An essential detail: dropout is active only in `model.train()`, in `model.eval()` it is the identity; $S$ is a constant input, not a parameter.

The code cell defines five elements:

- `TwoLayerGCN` – the model of two `GCNLayer` modules. The method `forward` follows the formula: input dropout → first layer → ReLU → dropout → second layer → logits. The module receives $S$ at every call and does not store it.
- `masked_cross_entropy(logits, y, mask)` – the single line `F.cross_entropy(logits[mask], y[mask])`: the mask selects the rows before the loss is computed.
- `make_optimizer` creates Adam with two parameter groups: `layer1.weight` with weight decay 0.0005 and the other three tensors with weight decay 0. The common `lr=LR` applies to both groups.
- `set_seed` resets the generators of `random`, `numpy` and `torch`.
- `new_model` creates a model with the sizes of the current graph: the number of features is taken from $\bar{X}$, the number of classes from the prepared data.

The cell only defines functions; there is no training here and no output.

## 5. Data preparation and fingerprints

The markdown cell describes three things: loading the data, checking them and the feature normalization rule. The data are read by the standard class `Planetoid` from PyG: existing files in `data/Planetoid` are used, missing ones are downloaded and processed on the first run. `split="public"` keeps the published masks unchanged. All tensors are cloned right away, and only the clones are used further, so the normalization and the construction of $S$ do not change the loaded data.

The first code cell of the section defines the functions, the second applies them to the three graphs.

`row_normalize` implements the formula for $\bar{X}$. First it checks that there are no negative values. Then it computes the row sums, the reciprocals for nonzero sums, and keeps the factor 0 for zero sums. The function returns the normalized features and a boolean vector of the nonzero rows.

`prepare(name)` loads a graph and checks: the feature type `float32` and the label type `int64`; the number of classes 7/6/3; boolean masks that do not overlap pairwise; the sizes of the public split; the result of the normalization – the sums of nonzero rows differ from 1 by at most $10^{-5}$, and zero rows remained zero. Then $S$ is built by the function of stage 03 – it would stop if any edge had no reverse direction. These checks do not repeat the data overview of stages 01–02: they only confirm that exactly the data the protocol is designed for have been loaded.

**Fingerprints** are SHA-256 hashes of the raw bytes of the tensors: the three masks as `uint8` (one byte per node), the labels as `int64`, the normalized features as `float32` and $S$ as its indices (`int64`) together with its values (`float32`). A change of a single element would change the hash, so the fingerprints identify exactly the data on which training ran. The same mask hashes were obtained independently in [stage 05](../05-roman-overview/README.md) – this confirms that both stages worked with the same public masks.

Output of the second cell:

| Graph | Nodes | Features | Classes | train | val | test | Zero rows | nnz $S$ | max deviation of row sum from 1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Cora | 2708 | 1433 | 7 | 140 | 500 | 1000 | 0 | 13264 | 1.19e-07 |
| CiteSeer | 3327 | 3703 | 6 | 120 | 500 | 1000 | 15 | 12431 | 2.38e-07 |
| PubMed | 19717 | 500 | 3 | 60 | 500 | 1000 | 0 | 108365 | 2.38e-07 |

How to read the table:

- The number of nonzero entries of $S$ equals the number of edge records plus $N$ self-loops: for Cora $10556 + 2708 = 13264$, for CiteSeer $9104 + 3327 = 12431$, for PubMed $88648 + 19717 = 108365$. The numbers of edge records (two per undirected link) were established in stages 01–02 and measured again in the [stage 05 guide](../05-roman-overview/README.md).
- The 15 zero rows of CiteSeer stay zero after the normalization. For these nodes the first layer receives own features equal to zero; their representation is built only from the features of the neighbours and the bias.
- The deviations 1.19e-07 and 2.38e-07 correspond to one or two units of the machine epsilon of `float32` near one (it is explained in the section "What it means to check an implementation" of the [stage 03 guide](../03-gcn-layer/README.md)). This is a rounding error of summation in `float32`, not an error of the rule.

The fingerprints themselves are not printed: they are read not by eye but by comparison with other records, so they are saved in data_fingerprints.json (section 11).

## 6. Training loop

The markdown cell describes one epoch and the meaning of the history columns, and the code cell defines the training and evaluation functions.

`accuracy` compares the argmax of the logits with the labels inside a mask and returns the share of matches. `evaluate` switches the model to `eval()` and, under the decorator `torch.no_grad()` (without building a gradient graph), computes the loss and accuracy for the given masks – here only training and validation.

`train_run` performs up to `max_epochs` epochs. In each of them:

1. `model.train()`, zeroing the gradients, the loss with dropout on the training nodes;
2. a check that the loss is finite; `backward()`; a check that the gradients of all parameters are finite;
3. `optimizer.step()`;
4. `evaluate` on training and validation; a history row of six numbers (`epoch`, `train_loss_step`, `train_loss_eval`, `train_acc_eval`, `val_loss`, `val_acc`) and a check that they are finite;
5. the selection rule: on a strict decrease of `val_loss` the epoch and a deep copy of the state are remembered, otherwise the counter is increased and training stops when patience is reached.

The function returns the history, the selected epoch, the best validation CE, the saved state, the number of epochs and the reason for stopping (`patience` or `max_epochs`). Any non-numeric value would stop the notebook with the error `FloatingPointError` instead of producing a corrupted result.

`restore_and_verify` loads the saved state, recomputes the training and validation metrics and compares them with the row of the selected epoch. If the difference exceeds `CHECK_TOL` or the best CE does not match the record, the notebook stops. This proves that exactly the selected checkpoint, not the last one, has been restored.

`final_test_accuracy` is the only place where the test mask is read. Before the computation the function appends the run identifier to the list `TEST_EVALUATIONS`, so every call is counted. The test mask is not passed to the training functions at all.

## 7. Smoke run without test

The smoke run checks the whole training path – the step, the history record, the selection and the restoring – before the final runs. It runs on Cora with seed 0, for at most 10 epochs, and does not compute the test accuracy. Afterwards the model is deleted, and the final runs reset the generators again.

The output is a table of ten epochs. The validation loss decreases from 1.9413 to 1.8989, the validation accuracy grows from 0.3360 to 0.5340, and the training accuracy without dropout from 0.4071 to 0.8071. Every epoch gives a new minimum of the validation CE, so epoch 10 is selected. The restored checkpoint reproduced its metrics with a maximum difference of 0.0e+00; the number of test evaluations is 0; the duration is 1.09 s. The assertion at the end of the cell requires exactly 10 epochs and zero test evaluations.

The smoke run confirms that the code works, but it is not a result: 10 epochs are only the beginning of training, which lasts hundreds of epochs in the final runs.

## 8. Fifteen final trainings

For each graph in the order Cora → CiteSeer → PubMed and each seed 0–4 the notebook resets the generators, creates a new model and optimizer, trains until patience or 1000 epochs, restores and verifies the selected checkpoint, measures its training and validation metrics, and only after that computes the test accuracy once. No run was repeated or discarded.

| Run | Selected epoch | Epochs | Stop | train loss | train acc | val loss | val acc | test acc |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| Cora seed 0 | 607 | 707 | patience | 0.0810 | 1.0000 | 0.6762 | 0.7920 | 0.8200 |
| Cora seed 1 | 532 | 632 | patience | 0.0895 | 1.0000 | 0.6729 | 0.8020 | 0.8310 |
| Cora seed 2 | 647 | 747 | patience | 0.0698 | 1.0000 | 0.6579 | 0.7920 | 0.8220 |
| Cora seed 3 | 570 | 670 | patience | 0.0847 | 1.0000 | 0.6630 | 0.8000 | 0.8190 |
| Cora seed 4 | 690 | 790 | patience | 0.0673 | 1.0000 | 0.6503 | 0.8020 | 0.8210 |
| CiteSeer seed 0 | 734 | 834 | patience | 0.1065 | 1.0000 | 0.9326 | 0.6980 | 0.7080 |
| CiteSeer seed 1 | 969 | 1000 | max_epochs | 0.0852 | 1.0000 | 0.9211 | 0.7040 | 0.7050 |
| CiteSeer seed 2 | 796 | 896 | patience | 0.1106 | 1.0000 | 0.9403 | 0.6940 | 0.7040 |
| CiteSeer seed 3 | 613 | 713 | patience | 0.1215 | 1.0000 | 0.9196 | 0.7080 | 0.7060 |
| CiteSeer seed 4 | 579 | 679 | patience | 0.1366 | 1.0000 | 0.9419 | 0.7140 | 0.7080 |
| PubMed seed 0 | 280 | 380 | patience | 0.0790 | 1.0000 | 0.5333 | 0.8000 | 0.7960 |
| PubMed seed 1 | 312 | 412 | patience | 0.0762 | 1.0000 | 0.5240 | 0.8020 | 0.7980 |
| PubMed seed 2 | 303 | 403 | patience | 0.0734 | 1.0000 | 0.5535 | 0.7980 | 0.7910 |
| PubMed seed 3 | 268 | 368 | patience | 0.0875 | 1.0000 | 0.5274 | 0.8020 | 0.7950 |
| PubMed seed 4 | 325 | 425 | patience | 0.0923 | 1.0000 | 0.5359 | 0.8040 | 0.7930 |

Accuracy in this table is a fraction from 0 to 1. The training and validation loss and accuracy refer to the restored checkpoint and were measured in evaluation mode. The notebook output also has a column of training seconds: from 59.72 s (Cora seed 1) to 275.94 s (CiteSeer seed 1); in total the final trainings took about 2018 s.

How to read the table:

- **Selected epoch** is the epoch of the strict minimum of the validation CE; **epochs** is how many were actually executed. In 14 runs training stopped by patience exactly 100 epochs after the selected one.
- **CiteSeer seed 1** selected epoch 969 and ended at epoch 1000 by the `max_epochs` limit: after 969 only 31 epochs passed, and patience was not reached. This is a correct outcome of a protocol with a limited budget. The best checkpoint within 1000 epochs was selected; the protocol does not provide for continuing the training, and such a result does not indicate an error or undertraining that would need fixing.
- **train acc 1.0000** in all runs: the selected models classify all training nodes correctly without dropout. With 60–140 training nodes and thousands of parameters this is expected; the quality on unlabelled nodes is shown by validation and test.
- **The minima of the validation CE come late**: in Cora at epochs 532–690, in CiteSeer 579–969, in PubMed 268–325. Why exactly this happens is not established by this run; a late CE minimum does not mean that the accuracy kept growing all that time (see section 10).
- The final line `final runs: 15 | test evaluations: 15 (one per run, after restore)` and an assertion of the code confirm that the list of test evaluations matches the list of runs in the same order – one evaluation per run.

## 9. Results

The summary per graph over the five seeds is the mean and the sample standard deviation (`ddof=1`). The function `mean_sd` computes them in `float64`.

| Graph | test accuracy, % (mean ± SD) | validation accuracy, % (mean ± SD) | selected epoch (mean ± SD) | executed epochs |
|---|---:|---:|---:|---:|
| Cora | 82.26 ± 0.48 | 79.76 ± 0.52 | 609.2 ± 62.2 | 632–790 |
| CiteSeer | 70.62 ± 0.18 | 70.36 ± 0.79 | 738.2 ± 156.2 | 679–1000 |
| PubMed | 79.46 ± 0.27 | 80.12 ± 0.23 | 297.6 ± 23.3 | 368–425 |

In summary.json the same quantities are stored as fractions: for example, the Cora test accuracy 0.8226 and the SD 0.00483; the notebook table multiplies them by 100. The SD here is expressed in percentage points.

How to understand the numbers:

- **The spread is small** compared with the differences between the graphs, but it refers only to the seeds on one fixed split. It is not the uncertainty of the model's quality in general.
- **Validation and test are close** but not equal: for Cora the test accuracy is 2.5 points above validation, for PubMed 0.7 below. These are different sets of nodes; neither of them is the "true" accuracy.
- **The spread of the selected epochs is large** for CiteSeer (SD 156.2) because of seed 1 with epoch 969. A different number of epochs does not make the runs incomparable: each was selected by the same rule.

The markdown cell of the section gives literature reference points: Kipf and Welling (2017) report 81.5 (Cora), 70.3 (CiteSeer) and 79.0 (PubMed) percent test accuracy for their GCN. The notebook explicitly calls them context, not a target of the stage, and notes that the protocol of the paper is not reproduced here; the details of that protocol were not checked against the original source within the project. Comparing the own numbers with the literature values does not establish superiority or inferiority: the protocols, the implementation and the number of runs differ.

### Comparison with the saved Colab run

The same notebook source was also run in Google Colab on a CPU runtime, and the executed notebook and its output files were saved. That run is a separate result: the tables above, the curves of section 10 and the other numbers of this guide come from the previous local run, and no value in them is replaced by a Colab value.

| Graph | test accuracy, % (mean ± SD), saved Colab run | test accuracy, % (mean ± SD), previous local run |
|---|---:|---:|
| Cora | 82.24 ± 0.50 | 82.26 ± 0.48 |
| CiteSeer | 70.62 ± 0.18 | 70.62 ± 0.18 |
| PubMed | 79.46 ± 0.27 | 79.46 ± 0.27 |

The saved Colab run follows the same protocol: one smoke run without test, 15 final runs and exactly 15 test evaluations after restoring. Its data fingerprints match the local ones, and the selected epochs of all 15 runs are the same; CiteSeer seed 1 again reached the limit of 1000 epochs with the checkpoint of epoch 969. In Cora seed 3 the test accuracy differs by one test node out of 1000 (0.819 locally, 0.818 in Colab), which moves the Cora mean by 0.02 percentage points; some losses differ by small amounts. The environments differ (Colab: Python 3.13.18, PyTorch 2.14.1+cpu, PyG 2.8.1, NumPy 2.4.6, Matplotlib 3.10.0, Linux, 2 logical CPUs and 1 torch thread), and bitwise equality is not claimed (section 12); the cause of this particular difference was not investigated separately. In Colab the whole notebook took about 2666 s (44.4 minutes), against about 2026 s (34 minutes) in the previous local run; these are observed times of two environments, not a performance guarantee.

## 10. Training curves

For each graph a figure of four panels with five curves – one per seed – is saved; a dot marks the selected epoch. The horizontal axis is the epoch number. There are no test curves: the test nodes were not evaluated during training. The figures shown below are those of the previous local run.

- **training loss (with dropout, before the step)** – `train_loss_step`, the loss with dropout that drove the step;
- **validation loss** – the validation CE by which the checkpoint is selected;
- **training accuracy (no dropout)** – `train_acc_eval`;
- **validation accuracy** – `val_acc`.

![Training curves for Cora](outputs/figures/curves_Cora.png)

![Training curves for CiteSeer](outputs/figures/curves_CiteSeer.png)

![Training curves for PubMed](outputs/figures/curves_PubMed.png)

What the saved figures show:

- The loss curves (training and validation loss) start near $\ln C$ – about 1.95 for Cora, 1.79 for CiteSeer and 1.10 for PubMed, as expected for an untrained model. This reference point does not apply to the accuracy curves.
- The validation loss falls quickly in the first 100–200 epochs, then decreases very slowly and fluctuates; the dots of the selected epochs lie in this long flat part. The minimum is found late, but it differs little from the values hundreds of epochs earlier.
- The validation accuracy reaches a plateau much earlier: for Cora roughly by epoch 100, after which it fluctuates around 0.79–0.80. The further decrease of the validation CE is not accompanied by a noticeable growth of the accuracy.
- The training accuracy reaches 1.0 within the first 100–300 epochs and hardly drops afterwards; the training loss with dropout keeps decreasing slowly and is visibly noisy because of the random masks.
- On the CiteSeer panel the orange curve of seed 1 is the only one that reaches epoch 1000; its dot is at epoch 969.

A late CE minimum must not be read as a continuous growth of accuracy. For example, in the saved history of CiteSeer seed 1 the validation accuracy reached 0.732 at epoch 343, while at the selected checkpoint of epoch 969 it equals 0.704; in all 15 histories the highest validation accuracy occurs before the selected epoch. This is not an argument for selecting the epoch by the maximum validation accuracy: the rule was fixed in advance, and the maximum of a noisy quantity on 500 nodes is itself inflated by chance. The observation only shows that CE and accuracy are different criteria. The cause of the late minima – for example, the role of the learning rate, weight decay or the long patience – was not examined in this stage.

## 11. Saved outputs

The markdown cell lists the files, and the code cell writes them. Everything is in `04-gcn-training/outputs`; the folder is created if needed. A repeated full run replaces exactly these files with new results and leaves other files in the folder untouched:

| File | Contents |
|---|---|
| `checkpoints/<graph>_seed<k>.pt` | the 15 selected `state_dict`s – only weights and biases, without a copy of the data |
| `histories/<graph>_seed<k>.csv` | the per-epoch history of each final run: the six columns of section 6 |
| `runs.csv`, `runs.json` | one row per final run: epochs, stopping reason, checkpoint metrics, test accuracy, time, checkpoint hash |
| `summary.csv`, `summary.json` | mean and sample SD per graph (fractions, not percent) |
| `smoke.json` | the smoke run with its history |
| `config.json` | protocol, reader and data split, versions, processor, time, source of the reused definitions |
| `data_fingerprints.json` | sizes, counts and SHA-256 of the masks, labels, features and $S$ |
| `figures/curves_<graph>.png` | the three figures of section 10 |

`state_sha256` computes a **content hash** of a checkpoint: SHA-256 over the parameter names and the raw bytes of the tensors in `state_dict` order. Unlike the hash of the `.pt` file, it does not depend on the container format in which PyTorch packs the tensors and identifies exactly the parameter values. `write_json` and `write_csv` write the files in UTF-8 with the line ending `\n`.

The cell prints a short line about the written files: 15 checkpoints, 15 histories, tables and JSON; the figures were written in section 10. In the previous local run the checkpoint sizes – 94715 bytes for Cora, 239971 for CiteSeer and 34767 for PubMed – agreed with the numbers of parameters from the theoretical part: 4 bytes per `float32` number plus the overhead of the file.

## 12. Limits of interpretation

The section was written before training and lists what the results do not mean.

- **One split per graph.** Five seeds on the fixed public masks measure only the influence of the initialization and dropout. The sample SD over five values is itself imprecise, and no confidence interval is built from it.
- **Selection.** The checkpoint and the stopping epoch depend only on the validation CE. Each test accuracy was computed once, after restoring; no setting was changed after seeing it, and no run was repeated or discarded.
- **Comparing graphs.** The three graphs differ in size, features, number of classes and label rate; the differences in accuracy between them are descriptive and are not explained by a single property.
- **Literature.** The published values of section 9 were obtained with a different protocol and serve as context, not as a target.
- **Reproducibility.** The runs use the CPU in `float32`. Bitwise equality on other hardware, with another number of threads or other library versions is not claimed.

Two consequences of the design of the stage should be added. Without a model that ignores the graph, for example an MLP on the same features, it is impossible to say which part of the accuracy is due to the graph aggregation: the comparison with an MLP belongs to the next stage of the project. And the observed properties of training – late CE minima, train accuracy 1.0 – are described, but their causes were not investigated here.

## Sources

The References cell of the notebook lists four sources; within the stage the external links were not opened or checked.

- GCN: T. N. Kipf, M. Welling. *Semi-supervised classification with graph convolutional networks.* ICLR 2017, [arXiv:1609.02907](https://arxiv.org/abs/1609.02907). The source of the layer architecture and of the literature reference points of section 9.
- Planetoid splits: Z. Yang, W. W. Cohen, R. Salakhutdinov. *Revisiting semi-supervised learning with graph embeddings.* ICML 2016, [arXiv:1603.08861](https://arxiv.org/abs/1603.08861).
- Data reader: PyTorch Geometric 2.8.1, class [torch_geometric.datasets.Planetoid](https://pytorch-geometric.readthedocs.io/en/2.8.1/generated/torch_geometric.datasets.Planetoid.html).
- Optimizer: D. P. Kingma, J. Ba. *Adam: a method for stochastic optimization.* ICLR 2015, [arXiv:1412.6980](https://arxiv.org/abs/1412.6980).

The formulas of softmax, cross-entropy, the Adam step and the sample SD and the arithmetic examples of this guide are explanations of the notebook code for study purposes; they do not add any performed checks.

## Library versions and environment

The last code cell prints the execution environment; in the previous local run these were Python 3.12.15, PyTorch 2.14.1+cpu, PyG 2.8.1, NumPy 2.5.4, Matplotlib 3.11.2; Windows 11, an Intel64 processor with 4 logical cores, 4 torch threads; CPU, `float32`, seeds 0–4. The full notebook time was 2026.3 s, almost all of it spent on the 15 final trainings. This information is needed for reproduction and is not part of the scientific result; on another system the times and the last digits of the numbers can differ. The environment of the saved Colab run is given at the end of section 9.

## Summary: what is established and what remains open

**Established by measurements (previous local run).** The own two-layer GCN, built without changes from the layer of stage 03, was trained by a protocol fixed in advance on three Planetoid graphs with five seeds. The checkpoint selection depended only on the validation cross-entropy, and the test accuracy was computed exactly 15 times – once per run after restoring. The smoke run did without test. The restored checkpoints reproduced their metrics with zero difference in all runs.

Test accuracy, mean ± sample SD over five seeds:

| Graph | test accuracy, % |
|---|---:|
| Cora | 82.26 ± 0.48 |
| CiteSeer | 70.62 ± 0.18 |
| PubMed | 79.46 ± 0.27 |

**Remains open.** The stage does not establish the benefit of graph aggregation compared with a model without the graph, the robustness of the result to other splits, the influence of individual settings (dropout, weight decay, patience, feature normalization) or the cause of the late minima of the validation CE. The accuracy is not compared with the literature as a target. The saved Colab run of the same source, compared at the end of section 9, agrees with these results up to one Cora test node and does not answer these open questions.

**How the result is used further.** According to the scientific plan of the project, the GCN results of this stage are to be reused with the unchanged protocol in the comparison of the own GCN with an own MLP; this comparison has not been performed yet. Before it, [stage 05](../05-roman-overview/README.md) describes Roman-empire – a graph to whose features the normalization rule of this stage is not applicable.
