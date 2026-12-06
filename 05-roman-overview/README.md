# Stage 05. Roman-empire and the three Planetoid graphs: a compact data overview

This guide accompanies the notebook [05_roman_overview.ipynb](05_roman_overview.ipynb). The notebook is written in English and is the main executable material; the guide explains the theory needed to read it and goes through all sections of the notebook in the same order. The notebook was run in Google Colab on a CPU runtime and is saved together with its cell outputs; the folder [outputs](outputs) holds the files written by the same run. All numbers, tables and figures of this guide are taken from this saved run – from the cell outputs of the notebook and from the files in `outputs`.

Stages 01 and 02 described the three Planetoid citation graphs – Cora, CiteSeer and PubMed ([stage 01 guide](../01-cora-baseline/README.md), [stage 02 guide](../02-citeseer-pubmed-overview/README.md)). Stage 03 implemented a GCN layer ([stage 03 guide](../03-gcn-layer/README.md)), and stage 04 trained a custom two-layer GCN on these graphs ([stage 04 guide](../04-gcn-training/README.md)). Stage 05 introduces the fourth dataset of the project, Roman-empire, and compares it with the three Planetoid graphs **before** any model is trained on it.

The stage only describes the data. There is no model, loss function, optimizer, inference or accuracy. The features are described as stored; the way to prepare them for a future model is not chosen here. The labels of all nodes enter the homophily statistics and the class matrix – this is a fixed description of the datasets, not a model setting and not a test evaluation.

From this guide the reader will learn:

- what is known about Roman-empire from its source and what cannot be inferred from it;
- how a completely zero feature row differs from a zero entry and why the signs of the features matter for Roman-empire;
- how one undirected link relates to the edge records in `edge_index`, and what $m$, $2m$, a degree and an isolated node are;
- how edge homophily and degree-adjusted homophily are computed and why the adjustment uses the degree volumes $D_c$ rather than the shares of nodes;
- how the class matrix $K$ and its row-normalized version $P$ are built, and why $P$ is not symmetric;
- how the ten official splits of Roman-empire differ from the single public split of Planetoid.

## Opening and running the notebook

There are two ways to use the notebook.

- **Read the saved run.** Open [05_roman_overview.ipynb](05_roman_overview.ipynb) on GitHub: every code cell shows the output it produced in Colab, including the tables and the three figures. The files of the [outputs](outputs) folder can be opened next to it.
- **Run it yourself.** Open the notebook in Google Colab with the link [Open in Colab](https://colab.research.google.com/drive/13dw9O5J5bJWQO0ZFYpzZv9kmnOQJwJXq?usp=drive_link), choose **File → Save a copy in Drive** to work in your own copy, keep a CPU runtime (**Runtime → Change runtime type**) and choose **Runtime → Run all**. Alternatively, download the notebook file from GitHub, choose **File → Upload notebook** in Colab and select the downloaded file. The first code cell installs PyTorch Geometric 2.8.1 in Colab; the readers of section 4 download the Planetoid files into `data/Planetoid` and the Roman-empire files into `data/HeterophilousGraphDataset`, and the results are written to `05-roman-overview/outputs` below the current folder of the runtime. These files stay in the runtime; download them if you want to keep them.

The overview trains no models and runs quickly. The saved run reports a total time of 9.2 s; its output contains the `Processing...` and `Done!` messages of the Roman-empire reader but no download messages, and the saved outputs do not establish which data files were already present in the runtime before the run. Downloading missing files, the files already kept by the readers and the state of the runtime can all affect the running time, so 9.2 s is not a guaranteed time for a fresh runtime. Details are given in the section "Library versions and environment". Running the notebook locally is described in the [root README](../README.md).

## The introductory cell of the notebook

The introductory cell states the goal: to describe Roman-empire next to Cora, CiteSeer and PubMed – size and edges, raw features (zeros, signs, row norms), degrees, class frequencies, two kinds of homophily, the class matrix and the ten official splits. The scope is the description of the data only: nothing is trained or evaluated, no normalization for a future model is chosen, and in particular the row normalization rule of stage 04 is not applied to the signed Roman-empire features. The data paragraph says that all four graphs are read with standard PyG readers: Planetoid from `data/Planetoid` with the public split, Roman-empire with the class `HeterophilousGraphDataset` from `data/HeterophilousGraphDataset`, with data from the official repository of Platonov et al. (2023); on the first run each reader downloads its missing files and then keeps its raw and processed files. A separate paragraph gives an indicative running time once the data are present. The last paragraph lists the 13 sections and the closing cells; below they are discussed in the same order.

## Theoretical background of the overview

### What is known about Roman-empire from the paper and repository

Roman-empire is one of the datasets of the paper by Platonov and co-authors (ICLR 2023) on evaluating graph neural networks on heterophilous graphs. The data are published in the official repository yandex-research/heterophilous-graphs; the notebook obtains them with the standard PyG reader `HeterophilousGraphDataset`. The README of the repository (cited here at commit `a431395582e929d88271309716bea4fe24ce6318`) describes Roman-empire as a word dependency graph built from the Roman Empire article of the English Wikipedia and gives the summary: 22662 nodes, 32927 edges, 300 node features, 18 classes. It also states that the datasets are stored as undirected, with each edge written once in the source archive. The PyG reader downloads the file from the main branch of the repository, not from a fixed commit, and its `edge_index` lists both orientations of every edge; this is a property of the representation format, not of the graph itself.

**Feature provenance and graph meaning.** In section 4, pp. 6–7, [Platonov et al. (2023)](https://arxiv.org/pdf/2302.11640v1#page=6) describe each node as one occurrence of a word in the Roman Empire article of the English Wikipedia: repeated occurrences of the same word are separate nodes. An edge connects words that are consecutive in the text or linked in the dependency tree of a sentence. The target is the syntactic role of the word: the 17 most frequent roles form separate classes, and the remaining roles form the 18th class. The node features are **fastText word embeddings**, with [Grave et al. (2018)](https://aclanthology.org/L18-1550/) cited for the embeddings. The 300 columns are the embedding coordinates. This identifies Roman-empire as a dataset with word embeddings as node features; their provenance is established by the paper, while the notebook measures the arrays loaded by PyG and does not generate the embeddings.

The repository README does not explain how the features were obtained; that omission does not make their origin unknown in the paper. The cited dataset description does not identify the exact fastText vector file or checkpoint, the token/OOV handling, or the mapping from numeric class IDs 0–17 to individual role names. The notebook therefore displays class IDs, without reconstructing that mapping. The license file of the repository states the MIT License and Copyright (c) 2023-present Yandex Research; the README does not specify whether this license covers the data files, and no conclusion about the rights to the data is drawn here.

### Features as stored: zeros, signs, norms and quantiles

The feature matrix $X$ has size $N \times F$: a row is a node, a column is a feature. For Roman-empire this is $22662 \times 300$, type `float32`, with the values returned by the PyG reader. The notebook describes it without any normalization.

**A zero entry and a zero row are different things.** A zero entry is a single coordinate exactly equal to 0. A zero row is a node whose **all** coordinates are exactly 0, that is a node without any information from the features. The binary features of Cora have about 98.73 percent zero entries, because each paper contains only a small part of the vocabulary, but there are no zero rows. Roman-empire, on the contrary, has very few zero entries but 62 completely zero rows. The word "zero" in the notebook table always means exact equality to zero, not a small value.

**Signs.** The Planetoid features are non-negative: binary word indicators in Cora and CiteSeer, TF/IDF weights in PubMed. The Roman-empire features are real-valued and signed: about 50.09 percent of the entries are negative. This leads to a practical limitation: the rule of stage 04 "divide a row by its sum" is not defined for them, since the sum of a signed row can be close to zero or negative. The notebook keeps the negative values as they are and chooses no preparation rule.

The **Euclidean norm of a row** is the length of the feature vector of a node:

$$
\lVert x_i \rVert_2 = \sqrt{\sum_{j=1}^{F} X_{ij}^2}.
$$

For a binary row with $k$ ones it equals $\sqrt{k}$; for signed features negative values also increase the norm, because they enter squared. The notebook converts the features to `float64` only to compute the norms, so that the sum of squares loses less precision; the original `float32` array is not changed. The norms of different datasets are not compared directly: binary indicators, TF/IDF weights and real-valued vectors have different scales, and a larger norm in one dataset does not mean "more information" than a smaller one in another.

**Quantiles.** The distributions of degrees and norms are described by the minimum, the quantiles 0.25, 0.5 (median) and 0.75, the maximum and the mean. The quantile of level $p$ is the value below which a share $p$ of the ordered data lies. For a finite sample it can be defined in different ways; the notebook uses NumPy's `linear` rule. If $n \ge 1$ values are ordered as $x_{(0)} \le \dots \le x_{(n-1)}$ (indices starting at zero), then for $p \in [0, 1]$ and $h = (n - 1) p$

$$
Q(p) = x_{(\lfloor h \rfloor)} + (h - \lfloor h \rfloor) \left(x_{(\lceil h \rceil)} - x_{(\lfloor h \rfloor)}\right),
$$

that is, a linear interpolation between two neighbouring ordered values is taken. Therefore a quantile of an integer degree can be fractional. Since $0 \le h \le n - 1$, both indices lie between 0 and $n - 1$. If $h$ is an integer, then $\lfloor h \rfloor = \lceil h \rceil$ and the quantile equals the value $x_{(h)}$ itself: the level $p = 0$ gives the minimum $x_{(0)}$, the level $p = 1$ the maximum $x_{(n-1)}$, and with $n = 1$ every level gives the only value $x_{(0)}$.

### Edges: edge_index records, unordered pairs and degrees

A PyG graph stores its links as `edge_index`, an integer array of shape (2, E): column $j$ is one directed record $(u, v)$ – source $u$, target $v$. Both readers of this notebook return every undirected link as two columns, $(u, v)$ and $(v, u)$. For Roman-empire the source archive writes each edge once, and the PyG reader adds the reverse orientation, so its `edge_index` also lists each edge twice. The number of records therefore describes the format, not the graph: with another loader the same graph could give half as many records.

Therefore the notebook reduces each graph to one **overview graph**: input self-loops $(u, u)$ are dropped, and the records $(u, v)$, $(v, u)$ and their repeats become one unordered pair $\lbrace u,v \rbrace$ with $u<v$. The number of such pairs is $m$, the number of edges of the overview graph. The **degree** $d_i$ of node $i$ is the number of pairs in which it takes part. Each pair adds one to each of its two ends, so the sum of all degrees equals $2m$. An **isolated** node has degree 0. The data obtained from the readers are not changed by this: the overview graph is a derived representation for counting.

The overview graph differs from the operator $S$ of the stage 04 model. In $S$ exactly one self-loop is added to every node, so the degree there equals $\widetilde{d}_i = d_i + 1$, and even an isolated node has $\widetilde{d}_i = 1$. In the overview of stage 05 no self-loops are added anywhere. The relation between the two representations is visible in the number of nonzero entries: $S$ contains $2m + N$ nonzero values. For Cora this is $10556 + 2708 = 13264$ – exactly the number printed in section 5 of the [stage 04 guide](../04-gcn-training/README.md).

### Edge homophily and the adjustment for degree volumes

**Homophily** is the tendency of linked nodes to belong to the same class. The simplest measure is **edge homophily**, the share of edges with the same class at both ends:

$$
h_{\mathrm{edge}} = \frac{1}{m} \sum_{\lbrace u,v \rbrace \in E} [y_u = y_v].
$$

Here $E$ is the set of pairs of the overview graph, $y_u$ is the class of node $u$, and the square brackets give 1 when the classes coincide and 0 otherwise. The value 1 means that all edges connect nodes of the same class, 0 that none does.

$h_{\mathrm{edge}}$ has a drawback: it depends on the composition of the classes. If almost all nodes belong to one class, most edges will be within a class even without any tendency towards "own" nodes. Therefore an adjustment is introduced. For a class $c$ one defines:

$$
D_c = \sum_{i:\ y_i = c} d_i, \qquad q_c = \frac{D_c}{2m}, \qquad b = \sum_c q_c^2, \qquad h_{\mathrm{adj}} = \frac{h_{\mathrm{edge}} - b}{1 - b}.
$$

$D_c$ is the **degree volume** of class $c$: how many edge ends belong to nodes of this class. $q_c$ is the share of edge ends of class $c$ among all $2m$ ends; the sum of $q_c$ over the classes equals 1. $b$ is the value with which $h_{\mathrm{edge}}$ is compared, and $h_{\mathrm{adj}}$ is the **degree-adjusted homophily**.

The meaning of $b$ is easiest to understand through a thought model. Suppose each of the two ends of an edge independently belonged to class $c$ with probability $q_c$. Then both ends would be in the same class with probability $\sum_c q_c^2 = b$. Hence $h_{\mathrm{adj}} = 0$ means "there are as many within-class edges as such a model would give", $h_{\mathrm{adj}} = 1$ means that all edges are within a class, and a negative value means that there are **fewer** within-class edges than in this model. This is an explanation of the formula; the notebook performs no random permutations of edges, and the word "random" here does not describe a performed experiment.

**Why $q_c$ and not $n_c/N$.** The share of nodes $n_c/N$ answers the question of how often a class occurs among the nodes. The share of edge ends $q_c$ also takes into account how well connected the nodes of this class are. In Roman-empire class 0 makes up 4.17 percent of the nodes but 6.25 percent of the edge ends (the mean degree of its nodes is $4119/944 \approx 4.4$), while class 3 makes up 11.04 percent of the nodes and only 9.32 percent of the ends ($6137/2502 \approx 2.5$). Since $h_{\mathrm{edge}}$ is computed over edges, it should be compared with a quantity of the same kind, that is one built from edge ends.

**Degenerate cases.** If there are no edges ($m = 0$), the share $h_{\mathrm{edge}}$ is undefined: there is nothing to divide by. If all edge ends belong to one class, $b = 1$ and the denominator $1 - b$ is zero, so $h_{\mathrm{adj}}$ is undefined. The notebook stores such values as null, not as 0: zero would be a false number. Negative values of $h_{\mathrm{adj}}$ are kept unchanged.

### The class matrix K and the row-normalized P

Homophily is one number per graph. The **class matrix** $K$ of size $C \times C$ shows which classes are linked with which. Each pair $\lbrace u,v \rbrace$ adds 1 to $K_{y_u y_v}$ and 1 to $K_{y_v y_u}$. Hence an edge between classes 1 and 2 adds one to the cells $(1,2)$ and $(2,1)$, and an edge within class 1 adds **two** to the diagonal cell $(1,1)$ – one from each end. This gives the properties:

- $K$ is symmetric: $K_{cd} = K_{dc}$;
- the sum of all entries equals $2m$ – each end of each edge is counted once;
- the sum of row $c$ equals $D_c$;
- the trace (the sum of the diagonal) equals twice the number of within-class pairs, so $h_{\mathrm{edge}} = \mathrm{tr}(K)/(2m)$.

The **row-normalized matrix** divides each row by its sum:

$$
P_{cd} = \frac{K_{cd}}{D_c}, \qquad D_c > 0.
$$

$P_{cd}$ answers the question: among the edge ends that belong to nodes of class $c$, what share leads to a neighbour of class $d$? Each row of $P$ sums to 1. The diagonal entry $P_{cc}$ is the share of "own" neighbours of class $c$. The definitions imply the explanatory identity $h_{\mathrm{edge}} = \sum_c q_c P_{cc}$: the overall homophily is the $q_c$-weighted average of the diagonal of $P$.

**$P$ is in general not symmetric**, although $K$ is symmetric, because the rows are divided by different $D_c$. In Roman-empire $K_{12} = K_{21} = 4018$, but $D_1 = 9988$ and $D_2 = 9440$, so $P_{12} = 4018/9988 \approx 0.402$, while $P_{21} = 4018/9440 \approx 0.426$. The notebook keeps $P$ non-symmetric and does not symmetrize it.

If a class had no edge ends ($D_c = 0$), its row of $P$ would be undefined; the notebook would record it as NaN rather than as zeros, because a zero row would mean "all shares equal zero", which contradicts the sum 1. Roman-empire has no such classes.

### Splits: ten official ones versus one public split

Each Planetoid graph has one **public split**: 20 training nodes per class, 500 validation and 1000 test nodes; the remaining nodes belong to no mask. Roman-empire has ten **official splits**, and each divides all 22662 nodes into train, validation and test in proportions of about 50/25/25 percent. Ten splits make it possible to evaluate a future model on different sets of nodes rather than on one. The PyG reader returns the masks `train_mask`, `val_mask` and `test_mask` of shape (N, 10): split $i$ is column $i$ of the three masks. The notebook reads the masks by columns and does not change them.

Each mask is identified by the SHA-256 of its values as `uint8` (one byte per node in node order) – the same format as in the fingerprints of stage 04. Equal hashes mean that the masks are equal element by element.

In this stage the masks are only described: no model is trained or evaluated on them. Using the labels of **all** nodes for homophily and the class matrix is a descriptive statistic of the dataset, unrelated to these masks. Choosing the feature preparation, architecture, seed or split by it would be wrong, and the notebook does not do so.

## 1. Setup

The markdown cell sets three conventions. The expected sizes are reference values of the input protocol (for Roman-empire from the dataset README and the PyG reader); if a measured value differs, the notebook stops instead of accepting it silently. Quantiles are computed with NumPy's `linear` rule. The class names of the Planetoid graphs are those of the notebooks of stages 01 (Cora) and 02 (CiteSeer, PubMed); the loaded Roman-empire labels are numeric IDs without a role-name mapping in the notebook, so its classes are shown only by number. The paper identifies their meaning as syntactic roles; this is distinct from recovering the name associated with each ID.

At the end of this markdown cell it is stated that the next code cell installs PyTorch Geometric 2.8.1 only in Google Colab. This is the same cell as in the notebooks of stages 01–02: `import sys` and, if the module `google.colab` is loaded, the command `%pip install torch_geometric==2.8.1`; PyTorch, NumPy and Matplotlib are already installed in Colab. Nothing is installed in a local project environment. In the saved run pip reported that `torch_geometric==2.8.1` and all its dependencies were already installed in the Colab Python installation (`/usr/local/lib/python3.13/dist-packages`).

The next code cell imports the libraries – including the classes `Planetoid` and `HeterophilousGraphDataset` from `torch_geometric.datasets` – and records the start time used for the total time at the end of the notebook. In the saved run this cell printed nothing.

Then a code cell defines the constants:

- `EXPECTED` – the expected $(N, F, C)$: Cora (2708, 1433, 7), CiteSeer (3327, 3703, 6), PubMed (19717, 500, 3), Roman-empire (22662, 300, 18); `EXPECTED_ROMAN_UNIQUE_EDGES = 32927`;
- `ROMAN_PYG_KEYS` – the six expected attributes of the `Data` object returned by the reader: `edge_index`, `test_mask`, `train_mask`, `val_mask`, `x`, `y`;
- `ROMAN_READER` – the reader class `torch_geometric.datasets.HeterophilousGraphDataset`, the dataset name `Roman-empire` and the address of the official repository; the notebook neither sets nor checks the size and SHA-256 of the archive;
- `QUANTILES` and `QUANTILE_METHOD = "linear"`;
- `FEATURE_KIND` – a description of the kind of features: a binary bag of words over 1433 and 3703 words (Cora, CiteSeer), a TF/IDF vector over 500 words (PubMed), and "300 real-valued node features as returned by the PyG reader, with the values of the official archive" (Roman-empire). This describes the loaded array, not an embedding computation. According to Platonov et al. (2023), its features are fastText word embeddings; the notebook reads the stored vectors and does not train or apply fastText;
- `CLASS_NAMES` – the class names of the Planetoid graphs and `None` for Roman-empire.

In the saved run the cell printed the library versions (Python 3.13.18, NumPy 2.4.6, PyTorch 2.14.1+cpu, PyG 2.8.1, Matplotlib 3.10.0), the list of graphs, the quantiles with the rule `linear`, and the Roman-empire reader together with the address from which it downloads missing files: `https://github.com/yandex-research/heterophilous-graphs/raw/main/data`.

## 2. Data paths

All paths are relative to the project root. The function `find_project_root` takes as the root the folder that contains the stage folder `05-roman-overview`: the current folder when started from the project root, or the folder one level up when started from `05-roman-overview`. In both cases the same `data` and `outputs` are used. In a fresh Google Colab runtime the current folder (`/content`) serves as the root. Absolute paths are not used.

Both sets of files are read in section 4: Planetoid from `data/Planetoid`, Roman-empire from `data/HeterophilousGraphDataset` (the reader keeps there the folder `roman_empire` with the subfolders `raw` and `processed`). Each reader downloads missing files on the first run, and on later runs uses the existing raw and processed files (`force_reload=False`). The notebook has no download of its own, no pinning of a commit and no check of the size or SHA-256 of the archive: the data actually used are recorded by the fingerprints written in section 12. The results are written to `05-roman-overview/outputs`.

The cell prints the project root, the data folder and the results folder. In the saved Colab run the root was `'.'`, the data folder `data` and the results folder `05-roman-overview/outputs`.

## 3. Definitions and a hand-checked example

The markdown cell writes down the definitions of the theoretical part: the overview graph, $h_{\mathrm{edge}}$, $D_c$, $q_c$, $b$, $h_{\mathrm{adj}}$, the matrices $K$ and $P$. The code cell implements them and checks them on a small example with results computed by hand.

### Functions

- `canonical_pairs(src, dst, n)` builds the pairs of the overview graph. Self-loops are dropped with the mask `src == dst`. Each record is encoded by the key $\min(s,t) \cdot n + \max(s,t)$, which is the same for $(u, v)$ and $(v, u)$; `np.unique` on the keys removes repeats and sorts the pairs. The same technique of encoding a pair as a number is used in stages 01 and 03. The function also counts the structure of the records: all records, self-loops, repeated directed records, pairs written in both orientations and in only one. The inverse operation – the integer part and the remainder of dividing the key by $n$ – gives the ends $u<v$.
- `degrees(a, b, n)` – `np.bincount` over the union of the ends of all pairs: each end adds one to its node. `minlength=n` keeps isolated nodes with degree 0.
- `homophily(a, b, y, d, C)` computes $D_c$ with `np.bincount` weighted by the degrees, then $h_{\mathrm{edge}}$, $q_c$, $b$ and $h_{\mathrm{adj}}$. The sum $\sum_c D_c^2$ and $(2m)^2$ are computed as exact Python integers, so the case $b = 1$ is recognized by exact comparison, without rounding error. For $m = 0$ or $1 - b = 0$ the function returns null and the reason.
- `class_counts` builds $K$ with two calls of `np.add.at`: one adds 1 to the cells $(y_u, y_v)$, the second to $(y_v, y_u)$. `np.add.at` correctly accounts for repeated indices, unlike ordinary indexed assignment.
- `row_normalize_counts` divides the rows of $K$ by their sums; rows with a zero sum stay NaN.
- `describe` computes the minimum, quantiles, maximum and mean in `float64` with the `linear` rule.

### Example

A graph of four nodes with the input records $(0,1)$, $(1,0)$, $(1,2)$, $(2,3)$, $(3,3)$ and the classes $(0,0,1,1)$:

1. The self-loop $(3,3)$ is dropped. The records $(0,1)$ and $(1,0)$ give one pair; the pairs $\lbrace 0,1 \rbrace$, $\lbrace 1,2 \rbrace$, $\lbrace 2,3 \rbrace$ remain, that is $m = 3$. One pair is written in both orientations, two in one.
2. The degrees are $(1,2,2,1)$, their sum is $6 = 2m$.
3. The pairs $\lbrace 0,1 \rbrace$ and $\lbrace 2,3 \rbrace$ connect nodes of the same class, $\lbrace 1,2 \rbrace$ of different classes: $h_{\mathrm{edge}} = 2/3$.
4. $D_0 = 1 + 2 = 3$ and $D_1 = 2 + 1 = 3$, so $q = (1/2, 1/2)$ and $b = 1/4 + 1/4 = 1/2$.
5. $h_{\mathrm{adj}} = (2/3 - 1/2)/(1 - 1/2) = 1/3$.
6. The pair inside class 0 adds 2 to $K_{00}$, the pair between the classes adds 1 to $K_{01}$ and to $K_{10}$, and the pair inside class 1 adds 2 to $K_{11}$:

$$
K = \begin{pmatrix}
2 & 1 \\
1 & 2
\end{pmatrix}.
$$

The row sums $3$ and $3$ equal $D_0$ and $D_1$, the sum of all entries is $6 = 2m$, the trace is $4$, and $4/6 = 2/3 = h_{\mathrm{edge}}$. Row normalization gives

$$
P = \begin{pmatrix}
2/3 & 1/3 \\
1/3 & 2/3
\end{pmatrix}.
$$

Here $P$ is symmetric only because $D_0 = D_1$; in Roman-empire this is not the case.

Two degenerate graphs check the undefined cases. If all four nodes are assigned to one class, $q = (1)$, $b = 1$ and $h_{\mathrm{adj}}$ is undefined (`1 - b = 0`). If there are no edges, $h_{\mathrm{edge}}$ is undefined (`m = 0`). Assertions in the code compare all these values. The saved output consists of two lines: `hand-checked example: m 3, degrees [1, 2, 2, 1], h_edge 2/3, D [3, 3], b 1/2, h_adj 1/3, K [[2, 1], [1, 2]] - all match` and `degenerate cases: one class -> h_adj None (1 - b = 0); no edges -> h_edge None (m = 0)`. The example checks that the functions compute exactly what is written in the definitions, before they are applied to the real graphs.

## 4. Loading and schema checks

**Planetoid** is loaded in the same way as in stage 04: the standard class `Planetoid` with `split="public"` reads the existing files and downloads the missing ones on the first run. Only the stored tensors are used: the raw features **before** the normalization of stage 04, the labels, `edge_index` and the public masks. All arrays are copied.

**Roman-empire** is loaded with the standard PyG class `HeterophilousGraphDataset(root=..., name="Roman-empire", force_reload=False)`. The reader obtains the source archive itself, processes it into its processed file and returns a `Data` object with six attributes: the features `x` (N, 300), the labels `y` (N), the edge records `edge_index` (2, E) with both orientations of every edge, and the masks `train_mask`, `val_mask`, `test_mask` of shape (N, 10), one column per official split. The notebook takes these six arrays and copies them into NumPy arrays; there is no separate reading of the archive in the notebook. `as_boolean` accepts masks of type bool and converts masks of 0 and 1 to bool; any other values would stop the notebook.

Checks for Roman-empire: the exact set of attributes of `Data`; the shape of `edge_index` (2, E) with an integer type; the labels are an integer vector of length $N$; masks of shape ($N$, number of splits), the same number of splits for train, validation and test, and exactly 10 splits. For all four graphs: $(N, F, C)$ equal to the expected values; non-negative labels; finite features; non-overlapping masks within each split.

In the saved run the Roman-empire reader printed `Processing...` and `Done!` on the standard error stream; the saved output of the cell contains no download messages. The printed summary:

| Graph | $N$ | $F$ | $C$ | Features | Labels | Edge format | Splits |
|---|---:|---:|---:|---|---|---|---:|
| Cora | 2708 | 1433 | 7 | float32 | int64 | `edge_index` (2, E), int64 | 1 |
| CiteSeer | 3327 | 3703 | 6 | float32 | int64 | `edge_index` (2, E), int64 | 1 |
| PubMed | 19717 | 500 | 3 | float32 | int64 | `edge_index` (2, E), int64 | 1 |
| Roman-empire | 22662 | 300 | 18 | float32 | int64 | `edge_index` (2, E), int64 | 10 |

Below it the cell prints the Roman-empire data as returned by the reader:

| Attribute | Shape | dtype |
|---|---|---|
| `edge_index` | (2, 65854) | int64 |
| `test_mask` | (22662, 10) | bool |
| `train_mask` | (22662, 10) | bool |
| `val_mask` | (22662, 10) | bool |
| `x` | (22662, 300) | float32 |
| `y` | (22662,) | int64 |

The last line states that the masks have shape (N, 10), that split $i$ is column $i$, and that they are of type bool and read as boolean. The 65854 columns of `edge_index` are records, not edges: section 5 shows that they describe 32927 unique undirected edges.

## 5. Edges and degrees

For each graph `canonical_pairs` builds the overview graph and `degrees` the degrees; the code checks that the sum of the degrees equals $2m$ and that Roman-empire has exactly 32927 unique edges. The markdown cell explains why the table separates the records returned by the readers from the pairs $m$. The printed table of the saved run:

| Graph | PyG records | Self-loops | Repeats | $m$ | $2m$ | In both orientations | In one | Isolated |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Cora | 10556 | 0 | 0 | 5278 | 10556 | 5278 | 0 | 0 |
| CiteSeer | 9104 | 0 | 0 | 4552 | 9104 | 4552 | 0 | 48 |
| PubMed | 88648 | 0 | 0 | 44324 | 88648 | 44324 | 0 | 0 |
| Roman-empire | 65854 | 0 | 0 | 32927 | 65854 | 32927 | 0 | 0 |

How to read the table:

- All graphs have exactly $2m$ records, and every pair is written in both orientations; there are no self-loops or repeated records. For Roman-empire 65854 records give 32927 pairs: the reader lists each edge twice, but there are still 32927 edges, the reference value of the protocol.
- After the reduction to pairs all graphs share the same definition of $m$, so the statistics based on $m$ do not depend on the record format.
- CiteSeer has 48 isolated nodes – a known property of this graph discussed in [stage 02](../02-citeseer-pubmed-overview/README.md). Roman-empire has no isolated nodes.

The edge format matters for a future model: the function `canonical_edge_index` of stage 03 rejects input without reverse records with an error instead of silently symmetrizing it. The `edge_index` returned by the Roman-empire reader already contains both orientations of every edge, as this function requires. In this stage $S$ is not built for Roman-empire.

Degrees of the overview graph (`linear` quantiles), as printed:

| Graph | min | Q25 | median | Q75 | max | mean |
|---|---:|---:|---:|---:|---:|---:|
| Cora | 1 | 2.00 | 3.00 | 5.00 | 168 | 3.898 |
| CiteSeer | 0 | 1.00 | 2.00 | 3.00 | 99 | 2.736 |
| PubMed | 1 | 1.00 | 2.00 | 4.00 | 171 | 4.496 |
| Roman-empire | 2 | 2.00 | 3.00 | 3.00 | 14 | 2.906 |

The mean degree equals $2m/N$: for Roman-empire $65854/22662 \approx 2.906$. Planetoid has **hubs** – nodes with degree 99–171 at a median of 2–3; the distribution is strongly skewed. In Roman-empire the degrees lie in the narrow range 2–14: every node has at least two neighbours, and with a minimum of 2 and Q75 = 3 about three quarters of the nodes or more have degree exactly 2 or 3.

## 6. Raw features

Statistics of the features as returned by the readers, without normalization ("raw" here means "before any normalization for a model"): the share of exactly zero entries, the number of completely zero rows, the share of negative entries, whether only the values 0 and 1 occur, the minimum and maximum value, and the Euclidean norm of the rows in `float64`. The printed table of the saved run:

| Graph | dtype | Share of zero entries | Zero rows | Share of negative entries | Only 0 and 1 | min value | max value |
|---|---|---:|---:|---:|---|---:|---:|
| Cora | float32 | 0.9873 | 0 | 0.0000 | yes | 0.0000 | 1.0000 |
| CiteSeer | float32 | 0.9915 | 15 | 0.0000 | yes | 0.0000 | 1.0000 |
| PubMed | float32 | 0.8998 | 0 | 0.0000 | no | 0.0000 | 1.2633 |
| Roman-empire | float32 | 0.0027 | 62 | 0.5009 | no | −1.7648 | 2.0824 |

How to read the table:

- The Planetoid features are sparse: 90–99 percent of the entries are zero. The Roman-empire features are dense: 0.27 percent of the entries are zero.
- Roman-empire has 62 zero rows, that is $62 \cdot 300 = 18600$ zero entries. In dataset_summary.json there are exactly 18600 zero entries out of 6798600, so outside these 62 rows the array has no exact zeros. The zero rows are kept as they are: the notebook neither removes nor replaces them.
- The 15 zero rows of CiteSeer are the nodes without provided features described in stage 02; in stage 04 they stay zero after the row normalization.
- The share of negative entries of Roman-empire is 0.5009 (3405561 out of 6798600), the range is from −1.7648 to 2.0824. The negative values are kept; no preparation rule – division by the row sum, column standardization, division by the row norm – is chosen or applied here.
- The columns min and max describe single **entries** of the feature matrix: the largest PubMed entry is 1.2633. This is not the largest row norm, which is a property of a whole row and is shown in the next table.

Euclidean norms of the rows (`linear` quantiles):

| Graph | min | Q25 | median | Q75 | max | mean |
|---|---:|---:|---:|---:|---:|---:|
| Cora | 1.0000 | 4.1231 | 4.4721 | 4.6904 | 5.4772 | 4.1836 |
| CiteSeer | 0.0000 | 5.2915 | 5.6569 | 6.0000 | 7.3485 | 5.5833 |
| PubMed | 0.2011 | 0.3151 | 0.3707 | 0.4437 | 1.2907 | 0.3895 |
| Roman-empire | 0.0000 | 0.7633 | 1.0652 | 1.5259 | 6.8186 | 1.4137 |

For binary features the norm equals the square root of the number of ones, so the norms of Cora and CiteSeer are roots of integers. For example, the Cora median $4.4721 \approx \sqrt{20}$: the median paper has 20 vocabulary words; the minimum 1.0000 is a row with one word. The minimum 0 of CiteSeer and Roman-empire comes from the zero rows. The norms of PubMed and Roman-empire are not equal to the root of a number of words: their values are not binary. For PubMed the largest row norm is 1.2907, slightly above the largest single entry 1.2633 of the previous table: a norm adds the squares of all entries of a row. The last lines of the output repeat the descriptions of the feature kinds from section 1. The scales of the four datasets differ, and the norms are compared only within their own dataset.

## 7. Official splits

For each split the notebook computes the sizes and shares of train, validation and test, the coverage (how many nodes are in at least one mask), the number of nodes outside the masks, the overlaps and the SHA-256 of each mask in `uint8` format. `mask_sha256` turns a boolean vector into bytes 0 and 1 and hashes them. The masks are used as returned by the readers: they are not regenerated, shuffled or selected. For Roman-empire the split `split_i` consists of columns $i$ of the three masks of shape (N, 10); the hash is computed over the bytes of this column in node order. The printed table of the saved run, with the ten Roman-empire rows combined:

| Graph | Split | train | val | test | train, % | val, % | test, % | Covered | Outside masks |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Cora | public | 140 | 500 | 1000 | 5.17 | 18.46 | 36.93 | 1640 | 1068 |
| CiteSeer | public | 120 | 500 | 1000 | 3.61 | 15.03 | 30.06 | 1620 | 1707 |
| PubMed | public | 60 | 500 | 1000 | 0.30 | 2.54 | 5.07 | 1560 | 18157 |
| Roman-empire | each of split_0 – split_9 | 11331 | 5665 | 5666 | 50.00 | 25.00 | 25.00 | 22662 | 0 |

In the notebook output Roman-empire takes ten rows with the same numbers and different hashes; next to each row the first 12 characters of the SHA-256 of the train, validation and test masks are printed. For example, split_0 has the train mask hash beginning with `19ae266aed73` and split_1 with `9262fc7acb69`.

How to read the table:

- In Planetoid 0.3–5.2 percent of the nodes are labelled for training, and most nodes of PubMed belong to no mask at all. In Roman-empire half of the nodes are train nodes, and every split covers all nodes.
- There are no overlaps in any split.
- All ten train masks of Roman-empire are different (`distinct train masks 10`), while the triple of sizes is the same (`distinct (train, val, test) count triples 1`). The splits are different sets of nodes of the same size.
- The hashes of the public Planetoid masks coincide with the fingerprints of stage 04: for example, the Cora train mask starts with `b211325c561d` in both notebooks, and all nine public masks are equal in split_summary.csv of this stage and data_fingerprints.json of stage 04. Hence the overview and the training use the same masks.

The masks are part of the data. In this stage no model is trained or evaluated on them; the absence of training in stage 05 does not change the fact that the data have train, validation and test sets.

## 8. Class frequencies and homophily

The frequencies $n_c$ and shares $n_c/N$ are computed over all nodes. Homophily is computed on the overview graph of section 5 with the $D_c$ and $q_c$ of section 3. The markdown cell reminds that class 0 of CiteSeer contains the 15 featureless nodes that Planetoid stores with label 0 (stage 02 notes that they have no class in the original release); they are kept as stored. The printed table of the saved run:

| Graph | $m$ | Within-class pairs | $h_{\mathrm{edge}}$ | $b$ | $h_{\mathrm{adj}}$ |
|---|---:|---:|---:|---:|---:|
| Cora | 5278 | 4275 | 0.8100 | 0.1698 | 0.7711 |
| CiteSeer | 4552 | 3348 | 0.7355 | 0.1969 | 0.6707 |
| PubMed | 44324 | 35565 | 0.8024 | 0.3706 | 0.6860 |
| Roman-empire | 32927 | 1544 | 0.0469 | 0.0895 | −0.0468 |

For Roman-empire $h_{\mathrm{edge}} = 1544/32927$, and dataset_summary.json stores the exact integers $\sum_c D_c^2 = 387992160$ and $(2m)^2 = 4336749316$, whose ratio gives $b$. With rounded values:

$$
h_{\mathrm{adj}} \approx \frac{0.0469 - 0.0895}{1 - 0.0895} \approx -0.0468.
$$

How to understand the numbers:

- In the three Planetoid graphs about 74–81 percent of the edges connect papers of the same class, and after the adjustment a high homophily of 0.67–0.77 remains. The adjustment is larger for PubMed ($b = 0.3706$), because it has only three classes and the edge ends are concentrated in two large ones.
- In Roman-empire only 1544 of the 32927 edges, about 4.7 percent, connect nodes of the same class. The value $b = 0.0895$ is what the thought model of independent ends would give; the actual share is lower, so $h_{\mathrm{adj}}$ is slightly negative. In Roman-empire linked nodes belong to the same class less often than would be expected from the degree volumes of the classes.
- The dataset README gives the rounded edge homophily 0.05 and adjusted homophily −0.05. The values of the notebook agree with them after rounding; the notebook does not establish that the definitions of the literature source coincide with those of section 3.

A negative $h_{\mathrm{adj}}$ is a description of the graph, not a forecast of model quality. It does not prove that a GCN on Roman-empire will necessarily lose to a model without the graph: the features, the degree distribution and the structure of links between specific classes also influence the result. This has to be measured separately.

Further below the output prints, for each graph and class, $n_c$, $n_c/N$, $D_c$, $q_c$ and the class names of Planetoid. For Roman-empire:

| Class | $n_c$ | $n_c/N$ | $D_c$ | $q_c$ |
|---:|---:|---:|---:|---:|
| 0 | 944 | 0.0417 | 4119 | 0.0625 |
| 1 | 3163 | 0.1396 | 9988 | 0.1517 |
| 2 | 3133 | 0.1382 | 9440 | 0.1433 |
| 3 | 2502 | 0.1104 | 6137 | 0.0932 |
| 4 | 2487 | 0.1097 | 5541 | 0.0841 |
| 5 | 1359 | 0.0600 | 4836 | 0.0734 |
| 6 | 1244 | 0.0549 | 3579 | 0.0543 |
| 7 | 1080 | 0.0477 | 2569 | 0.0390 |
| 8 | 852 | 0.0376 | 2900 | 0.0440 |
| 9 | 789 | 0.0348 | 1778 | 0.0270 |
| 10 | 717 | 0.0316 | 1489 | 0.0226 |
| 11 | 445 | 0.0196 | 1019 | 0.0155 |
| 12 | 428 | 0.0189 | 1293 | 0.0196 |
| 13 | 365 | 0.0161 | 792 | 0.0120 |
| 14 | 329 | 0.0145 | 1136 | 0.0173 |
| 15 | 319 | 0.0141 | 812 | 0.0123 |
| 16 | 312 | 0.0138 | 1348 | 0.0205 |
| 17 | 2194 | 0.0968 | 7078 | 0.1075 |

The classes of Roman-empire differ strongly in size: from 312 nodes (class 16) to 3163 (class 1). The sums of $n_c$ equal $N$, the sums of $D_c$ equal $2m$; the code checks the first explicitly. For Planetoid the output prints similar rows with names: for example, the largest class of Cora is Neural_Networks (818 nodes, $q_c = 0.2689$), and that of PubMed is Diabetes Mellitus Type 1 (7875 nodes, $q_c = 0.4362$).

## 9. Roman-empire class matrix

The code cell builds $K$ of size $18 \times 18$ and $P$ for Roman-empire and checks six arithmetic properties that must hold exactly. The labels in the first column are the names printed by the notebook:

| Check, as printed | What it confirms |
|---|---|
| `K symmetric` | each edge is counted in both directions |
| `sum K = 2m` | each end of each edge is counted exactly once |
| `row sums of K = D_c` | the rows agree with the degree volumes of section 8 |
| `rows of P with D_c > 0 sum to 1` | the row normalization is done correctly (tolerance $10^{-12}$) |
| `trace(K) / 2m = h_edge` | the diagonal agrees with the number of within-class pairs |
| `b recomputed from K row sums` | $b$ from the rows of $K$ coincides with $b$ of section 8 |

In the saved run all six are PASS, and the line `classes with D_c = 0 (undefined row of P): []` shows that all rows of $P$ are defined. The agreement of $K$ with the independently computed $D_c$, $h_{\mathrm{edge}}$ and $b$ links three sections of the notebook: an error in one function would break at least one equality. In particular, the trace of $K$ in roman_class_counts.csv equals 3088 – twice the 1544 within-class pairs.

Then for each class the notebook prints $n_c/N$, $q_c$, $D_c$, the diagonal entry $P_{cc}$ and the largest off-diagonal share with the class number of the neighbour. Observations:

- **The diagonal is small for all classes**: $P_{cc}$ from 0.000 to 0.180. The largest share of "own" neighbours belongs to class 17 (0.180), followed by class 5 (0.137). The value 0.000 after rounding does not always mean an exact zero: classes 0 and 3 have one within-class pair each ($K_{cc} = 2$), while classes 7, 13, 14 and 16 have no within-class edges at all.
- **The links are concentrated between certain pairs of classes.** Class 2 sends 42.6 percent of its edge ends to class 1, and class 1 sends 40.2 percent to class 2; class 7 sends 32.7 percent to class 5; class 11 sends 29.6 percent to class 17. Low homophily does not mean that the neighbours are random: $P$ shows a pronounced structure between different classes.
- **The asymmetry of $P$** is visible on the same pair: $P_{12} \approx 0.402$, $P_{21} \approx 0.426$ with $K_{12} = K_{21} = 4018$.
- **The class size and the number of edge ends differ**: class 0 has $n_c/N = 0.0417$ but $q_c = 0.0625$; class 3 has $0.1104$ and $0.0932$. Therefore both shares are printed next to each row.

The full matrix $K$ is saved in roman_class_counts.csv, and $P$ in roman_class_row_normalized.csv; $P$ is also shown in the third figure of section 10. There is no need to reprint all 324 cells here: the figure and the CSV are easier to read.

## 10. Figures

Three figures are drawn in the notebook and saved as PNG in `outputs/figures`. They illustrate the tables of sections 5, 6 and 9 and are not evidence of the quality of a future classification. The figures below are the files written by the saved run.

### Row norms of the features

![Distributions of the row norms of the raw features](outputs/figures/feature_norms.png)

Four histograms, one per graph: the horizontal axis is the Euclidean norm of a row of the raw features, the vertical axis is the number of nodes (50 bins, linear axes). Each graph has its own scale: the numbers on the axes of different panels are not comparable. The number of zero rows is printed in the upper right corner of each panel.

- Cora shows separate bars: the norms of binary rows are roots of integers, so the values are discrete. The bulk lies around 4–5, with a few rows between 1 and 3.5.
- CiteSeer shows a small bar at zero on the left – the 15 zero rows; the bulk lies around 5–6.5.
- The PubMed distribution is continuous and concentrated around 0.3–0.5, with a thin tail to the right; rows near the maximum norm 1.2907 are too few to be visible.
- In Roman-empire the bulk lies between about 0.3 and 2, with a separate peak near 3 and rare values further right up to the maximum 6.8186; the 62 zero rows form a small bar at zero.

### Degree distributions

![Degree distributions of the overview graphs](outputs/figures/degree_distributions.png)

For each graph a point shows a degree value (horizontal axis) and the number of nodes with this degree (vertical axis); both axes are logarithmic. Zero cannot be placed on a logarithmic axis: $\log 0$ is undefined. Therefore isolated nodes are not drawn as points, and their number is written separately in each panel: 48 for CiteSeer and 0 for the others.

- In the three Planetoid graphs the points descend from hundreds (Cora) or thousands (CiteSeer, PubMed) of nodes with small degree to single nodes with degree around 100–170: a long tail of hubs.
- In Roman-empire the points start at degree 2 and end at 14; there is no tail of hubs. The two leftmost points, at degrees 2 and 3, lie near $10^4$ nodes. The tick labels of the horizontal axis of this panel partly overlap (around 3 and 4); this is a feature of the saved figure and does not affect the values of the points.

### Matrix P of Roman-empire

![Row-normalized class matrix of Roman-empire](outputs/figures/roman_class_matrix.png)

A row is the class $c$ of a node, a column the class $d$ of a neighbour; each cell shows $P_{cd}$ with two decimals. The row labels contain the class number and, in parentheses, the number of its nodes $n_c$. The colour scale runs from 0 to 1 (`viridis`): dark means a small share, light a large one. The largest values are about 0.4, so almost all cells are dark, and the cells of classes 1 and 2 (0.40 and 0.43) stand out, followed by 0.33 for class 7 → 5 and 0.30 for class 11 → 17. Each row sums to 1, the columns do not. The diagonal is dark almost everywhere, which corresponds to the low homophily. The title reminds that the matrix is row-normalized and not symmetric.

## 11. Summary table

One row per graph with the main numbers of sections 5–8. For Roman-empire the sizes of train, validation and test are given only because they are the same in all ten splits; otherwise the entry would be null. The printed table of the saved run, in the same order of rows:

| Quantity | Cora | CiteSeer | PubMed | Roman-empire |
|---|---:|---:|---:|---:|
| $N$ | 2708 | 3327 | 19717 | 22662 |
| $m$ | 5278 | 4552 | 44324 | 32927 |
| $F$ | 1433 | 3703 | 500 | 300 |
| $C$ | 7 | 6 | 3 | 18 |
| official splits | 1 | 1 | 1 | 10 |
| train / val / test | 140 / 500 / 1000 | 120 / 500 / 1000 | 60 / 500 / 1000 | 11331 / 5665 / 5666 |
| share of zero entries | 0.9873 | 0.9915 | 0.8998 | 0.0027 |
| zero rows | 0 | 15 | 0 | 62 |
| share of negative entries | 0.0000 | 0.0000 | 0.0000 | 0.5009 |
| median row norm | 4.4721 | 5.6569 | 0.3707 | 1.0652 |
| mean degree | 3.8981 | 2.7364 | 4.4960 | 2.9059 |
| median degree | 3 | 2 | 2 | 3 |
| isolated nodes | 0 | 48 | 0 | 0 |
| $h_{\mathrm{edge}}$ | 0.8100 | 0.7355 | 0.8024 | 0.0469 |
| $b$ | 0.1698 | 0.1969 | 0.3706 | 0.0895 |
| $h_{\mathrm{adj}}$ | 0.7711 | 0.6707 | 0.6860 | −0.0468 |

The table collects numbers that have already been discussed. Roman-empire stands out by several properties at once: signed dense features, a narrow degree distribution, a large number of classes, a large share of labelled nodes and low homophily. Therefore a later difference between models on it cannot be attributed to any single one of these properties.

## 12. Saved artifacts

The code cell writes the following files to `05-roman-overview/outputs`; a repeated full run replaces exactly these files, and other files in the folder are left untouched. The [outputs](outputs) folder next to this guide contains the files written by the saved run:

| File | Contents |
|---|---|
| `dataset_summary.csv`, `dataset_summary.json` | the summary of section 11; the JSON additionally contains the full edge, feature and homophily data, including the exact $\sum_c D_c^2$ and $(2m)^2$ |
| `class_frequencies.csv`, `class_frequencies.json` | $n_c$, $n_c/N$, $D_c$, $q_c$ and the class names for all graphs |
| `split_summary.csv`, `split_summary.json` | all 13 splits: sizes, shares, coverage, overlaps and the full SHA-256 of the masks |
| `fingerprints.json` | SHA-256 of the feature, label and `edge_index` arrays as returned by the readers, of the unique pairs and of the masks; the shape and dtype of each `edge_index`; the schema of the Roman-empire PyG data |
| `roman_class_counts.csv` | the matrix $K$ with the row sums, $n_c$ and $q_c$ |
| `roman_class_row_normalized.csv` | the matrix $P$ and $D_c$ |
| `config.json` | definitions, data readers and their download addresses, the quantile rule, the results of the checks of $K$, versions, processor, time |
| `figures/*.png` | the three figures of section 10 |

In fingerprints.json the field `format` states how the hashes are computed (the bytes of each array as returned by the PyG reader, C order; masks as `uint8`). The block `roman_pyg_data` records the reader, the dataset name, the relative root and the schema of the six attributes, and for every graph the block `edge_index_pyg` records the layout, shape, dtype and hash of `edge_index`, next to the hash of the unique pairs `unique_pairs_u_lt_v_int64`. In config.json the block `data_readers` records, for both readers, the class, the relative root and the download address `reader_download_base_url`, with a note that these are branch addresses without a fixed revision.

The notebook saves no copies of the features, labels, edges and masks: the fingerprints record which data were actually used and make it possible to detect a difference at the next run, but do not guarantee its absence. The cell prints a short line about the written files. config.json explicitly records `"training": false`.

## 13. Limits of interpretation

The section lists what the results do not mean.

- **Description, not evaluation.** All statistics describe the datasets. Using all labels for homophily and the class matrix is a fixed descriptive analysis; it chooses no feature preparation, architecture, seed or split and says nothing about the accuracy of a future model.
- **Homophily is one property among many.** The graphs also differ in size, degree distribution, kind of features and share of labelled nodes; a later difference between models on them cannot be attributed to homophily alone.
- **No claims of significance.** Edges are not independent observations; there are no tests, intervals or bootstrap.
- **Feature scales.** Binary bag of words, TF/IDF weights and the real-valued features of Roman-empire have different scales; their norms are not directly comparable. How to prepare the Roman-empire features for a model is decided in the next stage, not here.
- **Literature.** The dataset README gives rounded statistics; the values here are measured on the data returned by the PyG reader with the definitions of section 3 and are not adjusted to any published rounding.
- **Environment and data.** The overview runs on the CPU and uses the data described in section 2. The readers download missing files from the official repositories at a branch, not at a fixed revision; `fingerprints.json` records the data actually used, so a later difference can be detected but is not excluded in advance.

## Sources

The References cell of the notebook lists three sources:

- Roman-empire: O. Platonov, D. Kuznedelev, M. Diskin, A. Babenko, L. Prokhorenkova. *A critical look at the evaluation of GNNs under heterophily: are we really making progress?* ICLR 2023, [arXiv:2302.11640](https://arxiv.org/abs/2302.11640); data and README: [yandex-research/heterophilous-graphs](https://github.com/yandex-research/heterophilous-graphs).
- Planetoid splits: Z. Yang, W. W. Cohen, R. Salakhutdinov. *Revisiting semi-supervised learning with graph embeddings.* ICML 2016, [arXiv:1603.08861](https://arxiv.org/abs/1603.08861).
- Data reading: PyTorch Geometric 2.8.1, classes [torch_geometric.datasets.Planetoid](https://pytorch-geometric.readthedocs.io/en/2.8.1/generated/torch_geometric.datasets.Planetoid.html) and [torch_geometric.datasets.HeterophilousGraphDataset](https://pytorch-geometric.readthedocs.io/en/2.8.1/generated/torch_geometric.datasets.HeterophilousGraphDataset.html).

This guide additionally cites E. Grave, P. Bojanowski, P. Gupta, A. Joulin, T. Mikolov. *Learning Word Vectors for 157 Languages.* LREC 2018, [ACL Anthology](https://aclanthology.org/L18-1550/), the embedding reference cited by Platonov et al. The notebook References cell itself remains the three-source list above.

The Roman-empire data are obtained by the standard PyG reader from the official repository; the notebook neither pins a commit nor checks the archive by size and SHA-256. The paper by Platonov et al. (2023), section 4, establishes the graph construction, syntactic-role targets and fastText feature provenance; its reference for the embeddings is Grave et al. (2018). The repository README and license file at the commit cited above and the PyG 2.8.1 reader describe the released data and their loading. The literature attribution is separate from the measurements performed by the notebook. The formulas of the quantile, homophily and the matrices $K$ and $P$, the thought model for $b$ and the arithmetic examples are explanations of the notebook code for study purposes; they do not add any performed checks.

## Library versions and environment

The last code cell prints the execution environment. In the saved Colab run these were Python 3.13.18, NumPy 2.4.6, PyTorch 2.14.1+cpu, PyG 2.8.1 and Matplotlib 3.10.0; the platform `Linux-6.6.159+-x86_64-with-glibc2.39`, processor `x86_64`, 2 logical CPUs. The saved run reports a total time of 9.2 s; its output contains the `Processing...` and `Done!` messages of the Roman-empire reader but no download messages, and the saved outputs do not establish which data files were already present in the runtime before the run. The total time is measured from the import cell; config.json records 9.196 s until the outputs were written. Downloading missing files, the files already kept by the readers and the state of the runtime can all affect the running time, so 9.2 s is not a guaranteed time for a fresh runtime. Colab runtimes differ in their hardware and software, so on another runtime or machine the times can differ. This information is needed for reproduction and is not part of the scientific result.

## Summary: what is established and what remains open

**Established by the saved run.** Roman-empire, as returned by the PyG reader, contains $N = 22662$ nodes, $F = 300$ features and $C = 18$ classes; its `edge_index` of shape (2, 65854) lists every edge in both orientations and describes $m = 32927$ unique undirected edges without self-loops or repeats. The degrees lie in the range 2–14, there are no isolated nodes. The features are dense and signed: about 50.09 percent of the entries are negative, 62 rows are completely zero, and there are no exact zeros outside these rows. The edge homophily of about 0.0469 and the degree-adjusted homophily of about −0.0468 contrast with 0.74–0.81 and 0.67–0.77 for Cora, CiteSeer and PubMed. The matrix $P$ shows a small diagonal and pronounced links between certain pairs of different classes. The ten official splits of 11331/5665/5666 nodes are different, do not overlap and cover all nodes. The public masks of Planetoid coincide with the masks of stage 04.

**Established by the paper.** The 300 node features are fastText word embeddings (Grave et al., 2018); the classes represent syntactic roles. These are literature facts, not computations of the saved run.

**Remains open.** The exact fastText vector file or checkpoint and token/OOV handling, and the mapping from numeric class IDs to individual syntactic-role names, are not established by the cited dataset description and notebook; whether the repository license applies to the data has not been established. The preparation of the signed features for a model has not been chosen. Whether the definition of adjusted homophily is identical to the one in the literature is not established by the notebook. The overview does not say how a GCN or other models will behave on Roman-empire: low homophily is one property among many, and this stage does not establish its causal role.

**How the result is used further.** According to the scientific plan of the project, the next stage compares the custom GCN with a custom MLP on the three Planetoid graphs and Roman-empire, using the ten official splits of Roman-empire. This will require a separate definition of the preparation of the Roman-empire features, identical within the compared pair; the reverse edge records needed to build $S$ are already present in the `edge_index` returned by the reader. This comparison is not part of the present stage. The model and protocol of stage 04 are described in the [stage 04 guide](../04-gcn-training/README.md).
