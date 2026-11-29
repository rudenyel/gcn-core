# Stage 01. How Cora is built: from files to a graph

[English](README.md) | [Русский](01_cora_data_check.ru.md) | [Čeština](01_cora_data_check.cs.md)

This guide accompanies [01_cora_data_check.ipynb](01_cora_data_check.ipynb) ([Open in Colab](https://colab.research.google.com/drive/1aSnxOKviDIXvcYxp-2mX75mObVc6iJ5a)). It explains the data structures and the meaning of the calculations and of the saved results. The numbering follows the notebook, including the detailed inspection of the Planetoid files in Section 2. All numerical observations refer to the public split and to the data without user-defined transformations examined in the notebook.

The task is node classification: predict the topic of a scientific paper from its word features and its links to other papers. Here Cora means a specific selection of 2708 machine learning papers, not the entire original Cora collection. The notebook describes this selection; no model is trained, classification accuracy is not measured, and the usefulness of graph information for predictions is not established.

## Theoretical background

### Classifying a paper and classifying a node

Classification means choosing one category from a predefined set. For example, a paper about a method for training a neural network should receive one of the seven Cora labels. A model receives a numerical description of an object and returns scores of membership in the classes; the target label gives the known correct answer. The number 3 in a label does not mean that a paper is three times closer to some topic than a paper of class 1: it is only a category code.

In ordinary classification of a table, rows are often treated as separate examples. In node classification, a graph of relations between the objects is known in addition. One answer is still required for each paper, but both its own features and information about its neighbours can be used. This differs from classifying whole graphs, where one answer is assigned to an entire graph, for example to one molecule.

A link between two papers does not guarantee that their topics coincide. It provides additional structure whose usefulness depends on the data and the model. In Cora the examples considered do link papers of the same class, but a property of the whole network cannot be inferred from a few examples.

### Supervised, unsupervised and semi-supervised learning

In supervised learning, target answers are given for the training examples that are used. The model fits its parameters so that its predictions agree better with these answers. This does not mean that answers must be known for all objects the model will ever encounter: test answers are not used for fitting.

In unsupervised learning, the task does not rely on target class labels during fitting. For example, one can look for groups of papers by feature similarity without telling the algorithm the names of the topic categories. Such groups need not coincide with the seven Cora classes.

Semi-supervised learning uses both data that are labelled and data that are unlabelled with respect to the training task. In the public Cora setting, the labels of only 140 of the 2708 nodes are available for optimization. The features and links of the remaining nodes are available. The word "unlabelled" here describes the permitted use of the data: the true labels of many of these papers are physically present in the files but are not part of training.

Imagine a library where topics are marked for only a small fraction of the papers, while words and links are known for all of them. Similar words and relations between papers provide structure for building representations. A standard GCN aggregates features and their learned representations; target labels should not be pictured as ready answers that are automatically passed along edges. Train labels influence the learning of shared parameters through the loss function.

### Transductive and inductive settings

The transductive setting concerns whether the objects being evaluated are available during training. In Cora all nodes, their features and their links are known, including the test nodes; test labels take no part in optimization or model selection. Answers are predicted for nodes already present in the graph.

Inductive evaluation tests transfer to objects that were absent from the training task, for example new papers or new graphs. A specific protocol must define which nodes, features and links are available at each step. Using one shared weight matrix does not by itself make an experiment inductive: what matters are the conditions of data access.

Semi-supervised and transductive are therefore not synonyms. The first term characterizes the combination of labelled and unlabelled data, the second the availability of the objects for which an answer is required. Here Cora is considered both with partial training labels and transductively. The prefix `ind.` in the file names does not by itself determine the setting of our experiment.

### Planetoid as a method, a data format and a loader

The name Planetoid comes from the work of Yang, Cohen and Salakhutdinov, "Revisiting Semi-Supervised Learning with Graph Embeddings", ICML 2016. It describes a representation learning method for node classification. The authors' repository published prepared Cora, CiteSeer and PubMed data. Our notebook uses their data format, but the Planetoid method itself is neither implemented nor trained.

The class `torch_geometric.datasets.Planetoid` is a software loader for these data. It obtains the original files, converts them into tensors and creates the split masks. Thus the method from the paper, the dataset files and the Python class are three different objects sharing one name. The meaning of the original objects is described in the [Planetoid repository](https://github.com/kimiyoung/planetoid).

The public split defines a fixed set of training and test nodes; the validation rule used here corresponds to the reference GCN implementation. For Cora this gives twenty training examples per class, 500 validation and 1000 test nodes. A fixed split reduces differences between experiments caused by the choice of nodes. For a correct comparison of results, preprocessing, the available information, training, hyperparameter tuning and the reporting procedure also matter. Matching masks alone do not guarantee that any two published numbers are comparable.

## 1. Setup: tools and the meaning of the saved run

PyTorch represents numerical data as tensors. PyTorch Geometric (PyG) provides the Planetoid loader and a graph container. NumPy and SciPy support work with arrays and sparse graph structures; Matplotlib and NetworkX are used for figures. These roles differ: loading data through PyG does not mean that a PyG neural network is trained in the notebook.

The setup cell installs PyG 2.8.1 only when Google Colab is detected. No installation is performed in a local environment.

## 2. Loading Cora: how the data representation is assembled

`Planetoid(..., name="Cora", split="public")` creates a dataset containing one graph. Accessing `dataset[0]` extracts this graph as a `Data` object. Thus the 2708 papers are nodes of one object, not 2708 independent graph examples. No user transform is specified. Copies of the loaded tensors are saved for the final check that they remain unchanged.

### 2.1 Files on disk

The path `data/Planetoid` is relative to the working directory of the running notebook. In the Cora directory, the `raw` folder contains the eight Planetoid input files, and `processed` contains the serialized result of loading them. The cache avoids repeating the conversion on every access. Its size includes the serialization and several tensors, so it cannot be taken as the size of a single matrix.

Serialization means writing the structure of an object and its contents to a file for later reading. A pickle is therefore not a text table of values but a way of saving a Python object. Among the eight files, it is `test.index` that is a text list.

The difference between `raw` and `processed` is visible in their sizes. In the saved output `data.pt` occupies 15723733 bytes, whereas the original matrices are stored sparsely. After reading, the features become a dense tensor that also stores the zeros. The auxiliary files `pre_filter.pt` and `pre_transform.pt` belong to the bookkeeping of cache processing; their existence does not mean that feature normalization was performed here. When a suitable cache exists, the loader can read it without repeating the download and processing.

### 2.2 The dataset and the graph are different objects

The dataset object reports that it contains one graph with seven classes and 1433 features per node. It also knows the names of the input files and the cache directories. The `Data` object stores the graph tensors themselves. This distinction explains why `dataset.num_features` describes the structure of the data, whereas `data.x` contains concrete values.

The general PyG interface allows datasets with many graphs: for example, a separate graph for each object. The index in `dataset[i]` selects a graph from the collection, whereas the index in `data.x[i]` selects the features of a node of the already selected graph. For Planetoid `len(dataset)` equals one, but the single graph contains thousands of nodes. The zero in `dataset[0]` does not mean selecting paper number 0.

### 2.3 Original storage: sparse matrices and one-hot labels

Seven files contain Python 2 pickle objects; `test.index` is a text file. The original feature file `x` is a SciPy CSR sparse matrix of size 140 by 1433. CSR stores the non-zero values and information about their positions instead of all the zeros. Hence the 2647 non-zero elements describe the active features of the labelled training papers, not 2647 papers.

The original `y` is a NumPy array of size 140 by 7. The row `[0, 0, 0, 1, 0, 0, 0]` encodes class 3: exactly one 1 indicates the category. This is one-hot encoding of the label. It must not be confused with a word feature vector, which can have many active positions. `encoding="latin1"` is used to read the old pickle representation.

Inside CSR, the values, their column indices and the row boundary pointers are stored separately. The pointers determine which portion of the value and index arrays belongs to each row. A matrix can therefore have 1433 columns without storing 1433 numbers for each paper. The format describes where the values are located, not the meaning of the vocabulary positions.

### 2.4 The eight files through the PyG reader

The paired files play matching roles. `x` and `y` describe 140 labelled training examples; `allx` and `ally` contain 1708 examples outside the test group, including these 140; `tx` and `ty` contain 1000 test examples. The feature matrices have 1433 columns, the one-hot label matrices seven. The remaining files are the neighbour dictionary `graph` and `test.index`, which gives the positions of the test examples in the graph.

The function `read_file` converts the sparse matrices and label arrays into dense floating-point tensors. The graph dictionary is returned separately, and the index file is read as an integer tensor. This is an intermediate representation: the final `data.y` will be a one-dimensional integer tensor, not a floating-point one-hot matrix.

The full names have the form `ind.cora.x`, `ind.cora.y` and so on. For `x`, `allx` and `tx` the original type is a sparse feature matrix; for `y`, `ally` and `ty` it is an array of one-hot labels. The sizes within each pair agree in the number of rows: 140 × 1433 and 140 × 7, 1708 × 1433 and 1708 × 7, 1000 × 1433 and 1000 × 7. The feature and label matrices have different contents and different numbers of columns.

The `graph` dictionary stores links independently of how the papers are distributed among the blocks. The original eight files do not contain the three ready-made PyG Boolean masks: the loader creates them from index rules. The source of a row and its role in the experiment are therefore related but different properties. Having a label in `ally` does not make a node a training node.

The correspondence between files and indices can be traced completely. Nodes 0–139 take rows from the beginning of `allx` and `ally`, which coincide with `x` and `y`, and belong to train. Nodes 140–639 also take rows from `allx` and `ally` but belong to validation. Nodes 640–1707 have features and labels in the same files but lie outside the masks. The test nodes 1708–2707 receive the rows of `tx` and `ty` after reordering. Links from `graph` can connect any of these groups; a matrix block boundary is not a boundary of a graph component.

### 2.5 Why `x` must not be appended to `allx`

The notebook compares `raw["x"]` with the first 140 rows of `raw["allx"]` and performs the analogous comparison of labels. Both equalities hold. If `x`, `allx` and `tx` were concatenated, the training rows would be counted twice. The full matrix is assembled from `allx` and `tx` only.

Here `num_labelled` means the number of rows in `raw["x"]`. It equals 140, whereas the final `data.y` contains 2708 elements. A statement about the number of training labels must clearly distinguish these objects.

### 2.6 Neighbour lists, duplicates and self-loops

The graph dictionary maps each node index to a list of neighbours. A list may contain duplicates: for example, node 4 lists neighbour 2176 twice. In total the lists contain 10858 directed occurrences. There are 10556 distinct ordered pairs. The difference, 302, is the number of extra occurrences, not the number of nodes with duplicates.

A self-loop is an entry from a node to itself. These Cora files contain no self-loops. When building `edge_index`, PyG removes self-loops and merges repeated pairs. Symmetry is checked separately: the fact that all neighbours of node 0 mention it back does not yet prove that the whole graph is symmetric. Section 3 checks this for the entire loaded graph.

The first rows of the dictionary show the structure of the data directly:

```text
0: [633, 1862, 2582]
1: [2, 652, 654]
2: [1986, 332, 1666, 1, 1454]
3: [2544]
4: [2176, 1016, 2176, 1761, 1256, 2175]
```

The row with key 0 gives three occurrences: `(0, 633)`, `(0, 1862)` and `(0, 2582)`. The list of neighbour 633 supplies the reverse `(633, 0)`. These are two different directed entries of one undirected link, whereas the repetition of `(4, 2176)` within one list is an extra entry in the same direction. Reverse directions are kept; identical entries in one direction are merged.

Node 2's neighbours are not listed in increasing order, and node 3 has only one neighbour. The order of the original list is not a measure of closeness or importance. When creating `edge_index`, the loader enumerates the pairs, removes self-loops, merges duplicates and sorts the columns. The first column of the finished tensor therefore need not correspond to the first pair read.

### 2.7 Test positions are not listed in order

`test.index` holds 1000 distinct indices that fill the positions from 1708 to 2707, but the order of the rows is not increasing. The first value is 2692. The test rows must therefore be placed at the indicated positions. If one assumes that the storage order of `tx` already matches increasing node order, features and labels will be attached to the wrong papers.

### 2.8 Rebuilding features and labels

The reconstruction first concatenates `allx` and `tx` by rows. Before reordering, the test rows occupy the block of sorted test positions. The assignment `x_rebuilt[test_index] = x_rebuilt[sorted_test_index]` moves them to the positions listed in the file. For Cora, which has no gaps, row `k` of `tx` ends up at node `test_index[k]`.

Labels are assembled from `ally` and `ty`; `argmax` turns each one-hot row into an integer category, and the same reordering aligns the labels with the nodes. Both rebuilt tensors equal the loaded ones. The operations are performed on separate tensors. This simple reconstruction is deliberately limited to Cora: CiteSeer requires additional rows in place of the gaps in the index range.

Denote the final feature matrix by $X$, the aligned one-hot label array by $Y$, and the number in row $k$ of the index file by $t_k$. For Cora the rule is

$$
X[i]=\mathrm{allx}[i],\quad Y[i]=\mathrm{ally}[i],\qquad 0\leq i<1708,
$$

$$
X[t_k]=\mathrm{tx}[k],\quad Y[t_k]=\mathrm{ty}[k],\qquad 0\leq k<1000.
$$

Here $Y$ denotes the one-hot representation used to explain the row correspondence. The final `data.y` already stores the index of the 1 in each row. The first test index is 2692: row 0 of `tx` must go to `X[2692]` rather than stay in `X[1708]`. The second index is 2532, so row 1 goes to `X[2532]`.

The reordering mechanism is easiest to understand on an artificial example. Suppose there are three non-test nodes and the test indices are listed as `[5, 3, 4]`. Call the rows of test features `A`, `B`, `C`. After concatenation they temporarily sit at positions 3, 4, 5. The sorted indices are `[3, 4, 5]`; the assignment reads `A`, `B`, `C` from there and writes them to positions `[5, 3, 4]`. As a result, node 5 receives `A`, node 3 receives `B`, and node 4 receives `C`. The labels are reordered consistently; otherwise the correct answer would belong to a different paper.

`torch.cat` joins existing rows along the chosen dimension: 1708 and 1000 rows give 2708. `argmax(dim=1)` scans the seven values of each one-hot row and returns the position of the maximum, for example 3 for `[0, 0, 0, 1, 0, 0, 0]`. The comparison `torch.equal` checks exact equality of the shapes and values of the rebuilt and loaded tensors. This is an explanation of the loader, not a change to the split or feature preprocessing for a model.

### 2.9 Summary of the raw files

The summary combines the observations using definitions shared with Stage 02. The number of feature rows is 1708 + 1000 = 2708 and matches the number of nodes in the dictionary. There are no missing test positions and no self-loops; merging the 302 repeated occurrences leaves 10556 distinct entries without self-loops. This explains the conversion of the files rather than merely repeating the sizes of the finished graph.

### 2.10 The final `Data` object

`data.x` has shape `(2708, 1433)` and type `float32`: row `i` describes node `i`, column `j` describes position `j` in the vocabulary. `data.y` has shape `(2708,)` and type `int64`: element `i` contains the category ID of that node. `edge_index` has shape `(2, 10556)` and type `int64`: each column contains two node indices.

The three masks are Boolean vectors of length 2708. A true value at position `i` selects the node for the corresponding role in the split. All six tensors use the same node indexing. The PyG property `num_edges` counts the columns of `edge_index`; it does not automatically count each undirected link once.

The **shape** of a tensor describes the number of elements along each axis, and the **type** describes how a single element is stored. `float32` uses 32 bits, that is four bytes, per floating-point number. `int64` uses eight bytes per integer; it is suitable for indices and class codes. `bool` stores the logical values `True` and `False`. Binary features can be stored in `float32`: the meaning "only 0 and 1" does not require a Boolean type, especially when further numerical transformations follow.

In the shape `(2708, 1433)`, axis 0 numbers the papers and axis 1 the features. Selecting `data.x[0]` leaves the feature vector of one paper, of length 1433, while `data.x[:, 19]` gives the column of one vocabulary position across all papers. In `edge_index` the axes mean something else: the rows correspond to sources and targets, the columns to entries. The same axis number does not denote the same kind of entity in different tensors.

## 3. The graph: directed entries and undirected links

A column `(u, v)` in `edge_index` represents a directed entry from source `u` to target `v`. An undirected link is an unordered pair `{u, v}`. With symmetric storage, one link corresponds to both `(u, v)` and `(v, u)`. The direction of citation cannot be recovered from such a representation: neither the order of the nodes nor the position of the column tells which paper originally cited the other.

The checking cell first verifies dimensions, types and the allowed ranges of indices. Encoding a pair as the number `u * N + v` is unambiguous for indices from 0 to `N - 1`; it makes it possible to find duplicates and reverse pairs with tensor operations. A separate tensor `links` replaces the pairs with `(min(u,v), max(u,v))`, excludes self-loops and keeps the distinct columns.

The loaded graph has no self-loops, no repeated columns and no entries without a reverse pair. Only after these checks is the equality 10556 / 2 = 5278 undirected links justified. Dividing an arbitrary number of raw occurrences by two does not establish the number of distinct links.

`assert` expresses a condition without which further computation loses its meaning. An index outside 0–2707 does not point to an existing node, and an incorrect mask length breaks the correspondence with papers. If the condition is false, normal execution of the cell stops with a diagnostic message. At the same time, properties such as the presence of duplicates are first measured with counters: they cannot be declared absent merely because such a result is expected.

A pair key can be understood as the number of a cell in a square table. With ten nodes, the pair `(3, 7)` gives key 37 and `(7, 3)` gives 73. For each existing column, the key of the expected reverse column is also computed. `torch.isin(reverse_keys, keys)` checks whether each such key is present among all entries; negating the result marks missing reverse directions. The uniqueness of the formula depends on the correct index range. The integer type must also be able to hold the computed keys, which is the case for the sizes of Cora.

`torch.unique(keys)` keeps the distinct directed pairs. The difference between the original count and the number of unique keys counts the extra occurrences. For the undirected count, `minimum` and `maximum` put the smaller endpoint first: `(3, 7)` and `(7, 3)` become the same pair `(3, 7)`. After removing self-loops, `torch.stack` creates a two-row tensor from the two endpoint vectors. Unlike `cat`, which extends an existing axis, `stack` adds a new one. `unique(..., dim=1)` then selects distinct whole columns, keeping each pair intact.

### 3.1–3.2 Reading the columns and their order

The first column `(633, 0)` means source 633 and target 0. In the output of this loader the targets are sorted, but the sources are not. The order is created by the operation that merges duplicates, not by the mathematical definition of `edge_index`. The reverse entry can be far away: `(0, 633)` is in column 2569.

### 3.3–3.4 Neighbours and additional checks

Selecting targets for source 0 finds the outgoing neighbours; selecting sources for target 0 finds the incoming ones. Both lists equal `[633, 1862, 2582]`, as expected for a symmetric graph. PyG utilities separately confirm that the graph is undirected and has no self-loops and no isolated nodes. The number of columns with `source < target` equals 5278 precisely because symmetry and the absence of duplicates were verified earlier.

## 4. Categories: integer IDs and distributions

Planetoid does not store class names as strings. The notebook refers to an established correspondence with the original LINQS selection: 0 – Theory, 1 – Reinforcement Learning, 2 – Genetic Algorithms, 3 – Neural Networks, 4 – Probabilistic Methods, 5 – Case Based, 6 – Rule Learning. An ID is a category code, not a numerical rank or a distance between topics.

Counting `y` gives 351, 217, 418, 818, 426, 298 and 180 papers respectively. Figure A shows these values with fixed category colours. Neural Networks accounts for 30.2% of the nodes, Rule Learning for 6.6%. Public train, however, contains exactly 20 examples of each class. Equal training counts do not reproduce the proportions of the full graph and do not guarantee that predictions are unbiased.

This section also defines a fourth group, `outside masks`, as the complement of the union of train, validation and test. The function `group_of` checks that each node belongs to exactly one group. The grouping is reused in all subsequent sections.

The function `category(label)` converts a code into a name and replaces underscores with spaces for display. The names refer to theory, reinforcement learning, genetic algorithms, neural networks, probabilistic methods, case-based reasoning and rule learning. Fixed colours help to recognize a class across figures, but colour is not an input feature of a model.

`torch.bincount` is convenient to think of as a set of counters, one per integer code. For the illustrative vector `[0, 2, 2, 1]` the result `[1, 1, 2]` means one object of class 0, one of class 1 and two of class 2. `minlength=num_classes` keeps a position even for a class that is absent from the selected group. The expression `y[mask]` first keeps the labels of the nodes where the mask is `True`; the same counting then gives the frequencies within the group.

An absolute count and a proportion answer different questions. The test set has 319 Neural Networks papers out of 1000, so the proportion is 31.9%. The whole graph has 818 such papers out of 2708, or 30.2%. The denominator must match the group: one cannot divide the test count by the size of the full graph and call the result the class proportion in the test set.

### Why equal training counts do not reproduce the graph distribution

The largest class, Neural Networks, is about 4.5 times larger than Rule Learning: 818 versus 180. With a proportional allocation of the 140 training labels, one would expect about 42 Neural Networks examples, 22 Probabilistic Methods, 22 Genetic Algorithms, 18 Theory, 15 Case Based, 11 Reinforcement Learning and nine Rule Learning. These are illustrative roundings, not another split created by the notebook. In public train every class is allotted twenty.

Equal allocation ensures that every class is present in the same number and does not spend most of a small budget on the largest classes. At the same time, the training share of Rule Learning is 14.3%, whereas in the whole graph it is 6.6%; for Neural Networks these are 14.3% and 30.2%. Consequently, the class distributions of the training nodes and of the evaluated nodes differ. Equal counts by themselves are not enough to guarantee the absence of bias or good quality for each class; the usefulness of a given number of examples also depends on the features and the model.

**Accuracy**, the proportion of correct answers, equals the number of correctly classified nodes divided by the number of evaluated nodes. With the same error rate within classes, a more numerous class produces more errors in absolute numbers. Overall accuracy can be expressed as the sum of the within-class accuracies, each weighted by that class's share among the evaluated nodes. Here within-class accuracy means the proportion of correct answers among objects of that true class. A single overall number therefore does not reveal differences between rare and frequent classes. The notebook does not compute model quality: it shows the distributions needed to understand such an evaluation.

### 4.1 Meaning of the largest-class statistic

The largest class of the full graph is Neural Networks; among the test nodes its proportion is 31.9%. Always answering with this class would give that proportion of correct answers. This is a descriptive statistic of the available labels, not a trained baseline and not a guaranteed lower bound on the quality of another model. It is not a rule for choosing a class from test labels in an experiment.

## 5. Features: the contents of the node matrix

The features of this Cora are binary bag-of-words indicators. A one denotes the presence of a vocabulary word, a zero its absence in this representation. Word order and the number of repeated occurrences are lost. In general a bag of words can use counts or weights, but for this matrix the notebook verifies that only the values 0 and 1 occur. Planetoid provides vector positions, not the words themselves or the texts of the papers.

The expression `x != 0` creates a Boolean matrix of active cells. Summing within a row counts the distinct active vocabulary features of a paper; summing within a column counts the papers that have that feature. Neither quantity equals the total number of words in a paper.

49216 of 3880564 cells are active, that is 1.27%. A row has from 1 to 30 active features, with mean 18.2 and median 20. There are no all-zero rows. `torch.median` is used: with an even number of observations it returns the smaller of the two middle values.

### How to read a binary bag of words, and how a vocabulary is prepared

Imagine a toy vocabulary of four positions: "graph", "network", "learning", "probability". For the illustrative text "network learning network" the binary vector is `[0, 1, 1, 0]`. Two occurrences of "network" give a single one. If the word were repeated twelve times, the cell would still equal one. Permuting the words does not change the vector either. This is an artificial example; the actual words of four, or of all 1433, Planetoid positions are not known from the notebook's data.

A fixed vocabulary means that a column has the same meaning for all rows. A word outside the vocabulary does not receive its own coordinate. Different texts can therefore have identical vectors: differences in order, repetitions and out-of-vocabulary words are lost. This loss of information is a property of the representation and does not prove that the remaining features suffice for error-free classification.

**Stemming** reduces some forms of a word to a common stem. Different forms may receive one vocabulary position; the specific result depends on the algorithm and need not be a full word of the language. This differs from removing repeated occurrences of an already chosen feature. **Stop words** are words from a given list that are excluded during text preparation, for example some frequent function words. The exclusion is determined by the preparation rule, not by the idea that such a word never carries meaning.

**Document frequency** counts the documents that contain a word at least once. If a word occurs twelve times in one paper and never in the others, its document frequency is one, not twelve. A filter on this frequency can remove rare vocabulary positions. The concept is directly related to counting columns in 5.1. General principles of text processing are described in the [scikit-learn documentation](https://scikit-learn.org/stable/modules/feature_extraction.html#text-feature-extraction); the link explains the concepts and does not claim that Cora was prepared with this library.

Stemming and stop-word removal belong to the vocabulary preparation of the original release described in the README of [LINQS Cora](https://linqs-data.soe.ucsc.edu/public/lbc/cora.tgz). The notebook receives already prepared numerical features and does not perform these operations again. The distinction matters: from a finished row one cannot recover the removed words, their order or their original forms.

The filter "at least ten documents" depends on the corpus on which document frequency is computed. It cannot automatically be considered a property of every derived selection. The Cora counts confirm 1433 columns, including 465 with a frequency below ten, one of which is zero, but they do not reconstruct the historical corpus or the whole filtering process. These observations do not give an unambiguous explanation of why rare columns ended up in the final matrix. The theoretical meaning of frequency-based selection should be kept separate from a historical hypothesis about the origin of particular features.

### What the axes and the feature checks mean

In `nonzero = x != 0`, each numerical cell corresponds to a logical answer about whether its value is non-zero. When summing, `True` counts as one and `False` as zero. `nonzero.sum(dim=1)` collapses the column axis and leaves 2708 counts of active features – one per paper. `nonzero.sum(dim=0)` collapses the row axis and leaves 1433 counts of papers – one per vocabulary position. The `dim` number indicates the axis that disappears, not the axis of the retained result.

For example, for a matrix with rows `[1, 0, 1]` and `[0, 1, 1]`, counting within rows gives `[2, 2]` and counting by columns gives `[1, 1, 2]`. In the binary case these are also ordinary sums of values; for real-valued weights, sums and non-zero counts differ. That is why the notebook counts non-zero features in a way that also works for other formats.

`torch.isfinite(x).all()` checks for the absence of infinite values and of `NaN`, the special "not a number" values. `.all()` requires the condition to hold for every cell. The check `((x == 0) | (x == 1)).all()` separately establishes that the matrix is binary. Finiteness, binarity and the absence of zero rows are different properties: a finite matrix can be weighted, and a binary one can contain an empty row.

### 5.1 Vocabulary columns

One column is zero for all papers. In total, 465 columns occur in fewer than ten papers, including the zero column; the most frequent one occurs in 1083. These are observations about the loaded selection. They do not establish on which corpus the vocabulary was historically filtered and do not explain why a particular rare column was kept.

### 5.2 Distribution across papers

The printed histogram keeps all observed numbers of active features. 397 papers have 1–12, and 2311 have 13–30. A smaller peak falls at five features, the main one at 20–21. This describes the uneven distribution behind the mean; it does not identify document types or prove a cause of the two peaks.

The mean is obtained by adding the values and dividing by the number of papers. The median is determined after sorting and describes the central position. For the counts `[1, 2, 20, 20, 21]` the mean is 12.8 and the median 20: a few small values pull the mean down. With an even number of observations, the usual definition of the median often averages the two middle values, but `torch.median` chooses the smaller one. For `[1, 2, 20, 21]` its result is two, whereas the average of the two middle values is eleven. The convention must be stated for the statistic to be reproducible.

Peaks at different numbers of features show that the mean of 18.2 does not describe the whole shape of the distribution. They do not prove the existence of two types of papers. The histogram answers a question about the frequencies of observed values; the causes of the groups require a separate study of the original documents and of the data preparation.

### 5.3–5.4 Extreme rows and per-category means

Node 2234 is the only row with one active feature; it is a Theory test node. Node 677, outside the masks, is the only row with 30 features, category Probabilistic Methods. In case of ties, the smaller node index would be chosen. The per-category means lie between 17.7 and 19.2. Their closeness does not prove statistical independence of the number of features from the class: only the means are compared.

### 5.5 Dense and sparse storage

A dense `float32` matrix uses four bytes per cell, 15522256 bytes in total. The demonstrated COO representation stores, for each active cell, a value and two `int64` coordinates. The volume of tensor data is 49216 × (4 + 8 + 8) = 984320 bytes, or 6.3% of the dense volume. The calculation excludes container and allocator overhead and refers to the compared formats. Converting a separate tensor for the example does not change `data.x`.

Sparse storage can be seen on a matrix with rows `[0, 5, 0]` and `[2, 0, 0]`. In COO it is enough to store the coordinates `(0, 1)` with value 5 and `(1, 0)` with value 2, plus the overall shape `(2, 3)`. Unspecified cells are taken to be zero. In CSR the same data are organized by rows: values `[5, 2]`, columns `[1, 0]`, boundary pointers `[0, 1, 2]`. The last pointer marks the end of the last row. These are examples of storage formats, not new Cora features.

A sparse format is not always smaller than a dense one: each stored value needs indices. For Cora the advantage comes from the large number of zeros. It is useful to distinguish the feature matrix of size $N\times F$ from the adjacency matrix of size $N\times N$. In the first, a zero means the absence of an active vocabulary feature; in the second, the absence of a link. `edge_index` stores the coordinates of links and does not replace the feature matrix.

### Why the question of row scale arises

A binary row with thirty ones has sum thirty; a row with a single one has sum one. This is a difference in the number of active vocabulary features, not necessarily in the length of the full text. Under a linear transformation or aggregation, differences in scale can affect the magnitude of representations. However, the contribution also depends on the active coordinates, the weights and the graph operator: one cannot claim that any row with thirty features always has exactly thirty times more influence.

One possible way to change the scale is to divide a row by the sum of its values. In a binary row with three ones, they would become three values of $1/3$, and the sum would become one. For a zero row, division requires a separate rule. This is an illustration of what normalization means, not an operation of the notebook and not a policy chosen for the project. Feature preparation and link normalization concern different objects: the former changes $X$, the latter the weights of graph aggregation.

## 6. The public split and transductive learning

Train labels are intended for optimizing parameters, validation labels for model selection and early stopping, and test labels for the final evaluation. In the transductive setting the features and links of all nodes are available. A node outside the training mask is therefore not necessarily excluded from the model's computation. A mask determines which labels enter the loss function; it does not remove nodes or links.

The terms semi-supervised and transductive describe different aspects of the setting. Learning is semi-supervised because only part of the node labels is used for fitting. The setting is transductive because the evaluated nodes, their features and their links are already available in the graph. This differs from evaluating new nodes that were absent during training.

The masks do not overlap. Train contains 140 nodes with indices 0–139, validation 500 with indices 140–639, test 1000 with indices 1708–2707. Their union covers 1640 nodes. The remaining 1068, with indices 640–1707, lie outside all three masks. The four groups form a partition of the graph; only 5.2% of the nodes have training labels. The presence of `data.y` for exploration does not permit using validation, test or outside labels to optimize a model.

A mask is convenient to read as an index-aligned list of yes/no answers. If an illustrative mask is `[True, False, True]`, indexing with it selects the first and third elements, preserving their order. For the full graph, the Boolean vector must have length 2708; otherwise the positional correspondence with nodes is broken.

In `outside = ~(train_mask | val_mask | test_mask)`, the operation `|` performs element-wise "or" and `~` element-wise negation. For one node this reads as "it belongs to none of the three groups". The intersection `train_mask & test_mask` uses element-wise "and" and marks an inadmissible combination of training and test roles. Counting `True` in the intersection gives the number of such nodes, not merely the fact that an intersection exists.

`torch.stack(list(groups.values())).sum(dim=0)` adds up the four masks for each node. If the result is one everywhere, each node is included in exactly one group. The sum of the group sizes alone would not suffice: one missing node and one node counted twice could cancel out in the total. Contiguity of the index range, marked `contiguous`, is yet another property; it does not mean that these nodes are connected in the graph.

The **loss function** expresses numerically the disagreement between predictions and target answers. During training, parameters change according to the derivatives of the chosen loss function. A model can compute predictions for all 2708 nodes but use for the loss only the predictions and labels selected by `train_mask`. The features of test nodes may take part in the permitted transductive computations, but test labels are not inserted into the training loss.

Validation makes it possible to compare model variants and to monitor training. **Early stopping** usually tracks a chosen validation metric, for example loss or accuracy, and stops training when there is no improvement according to a given rule. A waiting period and restoring the best state are possible. This is a means of control, not a guarantee that there is no overfitting at all. There is no training loop here, so early stopping is not performed either.

### 6.1 Why nodes outside the masks matter

Of the 638 directed entries starting in train, 233 end outside the masks. A separate filter then counts what would happen if the outside nodes were removed: 13 training and 138 test nodes would be left without neighbours. Nothing is actually removed. The calculation shows the structural participation of nodes whose labels are not used, but it does not measure their contribution to accuracy.

Outside nodes play several related roles. Their features can enter the representations of their neighbours. Their links preserve paths between other nodes. They themselves receive intermediate representations that can take part in further aggregation. These roles do not require using their target labels in the loss function.

On the artificial path `a – b – c`, let `a` be train, `b` outside and `c` test. One local layer can include the features of `b` in the representation of `c`; two layers can include information from the features of `a` via `b`. Removing `b` breaks the path. This explains a possible flow of representations; it does not follow that the label of `a` becomes an input feature of `c` or that the quality for `c` necessarily improves.

For context, aggregation can be written as

$$
h'_v=\sigma\!\left(\sum_{u\in\mathcal N(v)\cup\{v\}}\alpha_{vu}h_uW\right).
$$

Here $h_u$ is the current representation of a node, $W$ the shared trainable weights, $\alpha_{vu}$ the coefficients of the neighbours' contributions, and $\sigma$ a nonlinear transformation. This is a general textbook form of a local layer that includes the node's own contribution. In the standard symmetric GCN normalization, the coefficient for a linked pair is $1/\sqrt{\widetilde d_v\widetilde d_u}$, where the degrees $\widetilde d$ account for the added self-connections. Therefore the result in general does not coincide with a plain average. This connection to local aggregation is described by [Kipf and Welling](https://arxiv.org/abs/1609.02907). The notebook examines the available features and links without computing this layer.

At the input of the first layer, $h_u$ can be the row of original features $x_u$; after the layer it is a new numerical description of the node. The matrix $W$ maps the features into a space of a new dimension and is one and the same for different nodes. The features of a particular node and the shared model parameters are therefore different objects. This also explains why trained parameters can be applied in a component that has no train node of its own.

In Cora, 233 of the 638 outgoing train entries make up about 36.5%. The denominator refers to entries starting in train, not to all links of the graph. The percentage cannot be labelled as the share of all edges leading outside. The count of 13 train and 138 test nodes without neighbours after the imagined removal of outside nodes shows a change in structure, not a comparison of trained models.

## 7. Degrees and connectivity

Degree is the number of distinct neighbours in a simple undirected graph. Counting both endpoints of each pair in `links` creates a degree vector of length 2708. The explicitly specified length would also keep zero-degree nodes if they existed. An independent count of outgoing entries gives the same vector.

An adjacency matrix represents the same graph with a one at position `(u, v)` if there is a link and a zero otherwise. For this undirected graph the matrix is symmetric, and the sum of a row equals the node's degree. Each link contributes to two degrees, so the mean degree equals `2 * number_of_links / number_of_nodes`, which agrees with 10556 / 2708 ≈ 3.90. The sparse matrix used for components stores the links without a dense square array.

The minimum degree is 1, the median 3, the mean 3.90 and the maximum 168. Figure B uses bins of doubling width, for example 2–3 and 4–7, and a separate bin for zero. The heights are numbers of papers, not probability densities. A long right tail and 96 nodes with degree above ten do not by themselves establish a power-law distribution.

The mean number of neighbours is checked by the two-endpoint rule: the sum of degrees equals twice the number of undirected links. `bincount` is applied to the concatenation of the vectors of first and second endpoints of `links`, so each link adds one to two nodes. `minlength=num_nodes` keeps places also for nodes that do not occur among the endpoints. This is especially important for graphs with isolated nodes.

Unequal histogram bins make it possible to show small and large degrees compactly. With a separate bar for each degree from 0 to 168, the figure would be overloaded with rare values. Here, after zero, come the bins 1, 2–3, 4–7, 8–15 and so on. The widths differ, but in the figure these are categories with a number of papers, so the height cannot be read as a frequency per unit of degree. A check of the sum of the counts makes sure that all 2708 nodes are accounted for.

In Cora, 485 papers have exactly one neighbour and 1136 have two or three. Together that is 1621 papers, about 60% of the graph. Low degree is typical for the majority, even though there is a node with 168 neighbours. For example, in the artificial set of degrees `[1, 2, 2, 3, 20]` the mean of 5.6 is noticeably above the median of two because of one large value. This explains the influence of the right tail without claiming a specific distribution law for Cora.

### 7.1–7.2 Hubs and split groups

The maximum degree belongs to node 1358, category Genetic Algorithms, outside the masks. A stable sort places smaller indices first when degrees are equal. The mean degrees are 4.56 in train, 3.90 in validation, 3.71 in test and 3.99 outside the masks; all four medians equal three. These numbers describe position in the graph. Degree in the undirected representation is neither the number of citations received nor a measure of scientific significance.

### 7.3 Connected components

A connected component is a maximal set of nodes connected by paths. SciPy determines components from a separate sparse adjacency matrix built from `links` in both directions. Cora has 78 components. The largest contains 2485 nodes, or 91.8%; the remaining 223 form 77 components of size 2–26, including 57 pairs. A large dominant component does not make the whole graph connected.

85 test nodes lie outside the largest component, but only 59 test nodes lie in components without a single train node. The other 26 share a smaller component with training nodes. These are different structural questions. Ordinary local message passing does not cross component boundaries. However, the trained weights are shared across nodes, so a model can make predictions even in a component without training nodes. Component membership by itself determines neither accuracy nor the distance reachable within a fixed number of layers.

In a small example the difference between components is visible without an algorithm. Suppose there is a chain `0 – 1 – 2`, a separate pair `3 – 4` and a node 5 without links. This gives three components of sizes three, two and one. There is a path from 0 to 2 via 1, although there is no direct edge; there is no path from 0 to 3. Node 5 is isolated and forms a component of size one. The absence of a direct edge alone does not mean different components.

For components, the notebook takes `links`, adds the reverse directions and builds a SciPy sparse matrix. Converting COO to CSR organizes the entries by rows for processing. `connected_components` returns the number of components and the component code of each node. This code does not coincide with the topic class `y`: a component can contain different classes, and one class can occur in different components. Counting the frequencies of the component codes gives their sizes.

A separate logical array `has_train` marks components with at least one train node. For a test node, a property of the whole component is checked, not only the presence of a direct train neighbour. Therefore, the absence of a training neighbour one step away is a weaker condition than the absence of training nodes in the whole component. Even a train node in the same component does not guarantee reachability within two layers: the shortest path may be longer than two hops.

## 8. Concrete nodes, feature rows and links

The rule for examples selects the smallest index in each group: 0, 140, 1708 and 640. This avoids being limited to train, which is what would happen if the first few indices were selected. The examples combine category, group, active features and degree, but do not claim to be a representative sample.

Node 0 has nine active positions in its 1433-dimensional vector. The output shows only the first eight, starting from position 19. A feature position is not a paper ID or a recovered word. Similarly, the first five lexicographically ordered links illustrate the storage of pairs and membership in groups. All five connect nodes of the same class but do not measure global homophily – the tendency of linked nodes to belong to the same class.

Choosing extreme or first indices is reproducible: another reader can find the same nodes. Reproducibility is not the same as statistical representativeness. Estimating the proportion of same-class pairs over edges would require counting over a defined set of links, not looking at the first five. Likewise, the first eight active positions are not the complete list of the nine features of node 0: a limit on the output is different from the absence of the remaining data.

### 8.1 The row with one active feature

Node 2234 has a single neighbour, 1515, a Theory node outside the masks with four active features and degree two. The example shows where information from neighbouring features could come from. It does not prove that the central paper cannot be classified by its own features, that the neighbour improves the prediction, or that the two rows contain five different words: active positions may coincide.

## 9. The local neighbourhood and its interpretation

The figure uses node 0, its direct neighbours and all links among the selected nodes. Neighbours are ordered by index and limited to twelve; if the limit were exceeded, a truncation warning would be printed. A fixed layout seed reproduces the placement, but geometric distances in the figure are not distances between document features.

For Cora, nodes 0, 633, 1862 and 2582 are selected. Four links are visible: three with the centre and an additional one between 1862 and 2582. All four nodes belong to Neural Networks. The colour pattern describes only this selected neighbourhood.

Building the figure starts with choosing a centre, not with a random sample of papers. If node 0 were isolated, the rule would choose the smallest index of a non-isolated node. For the centre, neighbours are found through both endpoints of `links`, repeated indices are excluded and up to twelve of the smallest are selected. Then, from the full list of links, the pairs whose both endpoints are in the selected set are kept. This is the induced subgraph of the selected nodes: it includes links between neighbours as well, not only rays from the centre.

In Cora there are three direct neighbours, so the limit of twelve cuts nothing off. The link 1862–2582 is included thanks to the check that both endpoints lie in the selected set. Additional neighbours of node 1862 outside the set are not drawn. A degree label refers to the full graph, and the visible number of lines around a node may be smaller than this degree.

`NetworkX` stores a separate graph for the figure, and `spring_layout` computes two-dimensional coordinates. The notional spring model helps to place linked nodes, but the axes do not measure the similarity of papers and the length of a line does not encode a citation weight. The colour is taken from the class, the number is the paper's index in Planetoid; the larger size of the centre highlights its role. A fixed seed makes the placement reproducible under comparable conditions of the function's operation, without turning the figure into an independent scientific criterion.

### 9.1 Exactly two steps versus at most two steps

The calculation takes the neighbours of all direct neighbours and then excludes the centre and the direct neighbours. The remaining nodes 926, 1166, 1701 and 1866 are exactly two steps away. Together with the centre and the three direct neighbours, this gives eight nodes at a distance of at most two steps. The full neighbour lists are used, not the potentially truncated figure.

In a GCN with local message passing, two layers can combine feature information from a distance of up to two hops. The existence of an arbitrarily long path within a component does not make its endpoint accessible to two layers. The example explains the receptive field without applying a GCN and without feeding target labels in as features.

For the chain `a – b – c – d`, the only direct neighbour of `a` is `b`, `c` is exactly two steps away, and `d` requires three. If there is additionally a link `a – c`, node `c` is already a direct neighbour, although the path of length two via `b` remains. The existence of a path of length two therefore does not always mean that the shortest distance is two. Excluding the centre and the direct neighbours from the union of the neighbours of neighbours gives exactly the new nodes at distance two.

When neighbours are linked to each other, one node can be encountered several times during traversal. A set removes repeated indices: the number of reached nodes is not equal to the number of traversed routes. A representation can receive contributions along several paths, but in the list of reachable nodes each index is counted once.

## 10. Summary and preservation of the data

The `cora` dictionary collects fourteen fields about sizes, features, masks, degrees and connectivity. Its schema matches the CiteSeer and PubMed summaries. The printed Python literal rounds the mean number of active features to one decimal place and the mean degree to two; the computed values are kept in memory. The distinction matters when comparing printed numbers with a full-precision calculation.

At the end, `x`, `y`, `edge_index` and the three masks are checked for equality with the copies made after loading. The saved output confirms that they are unchanged. The rebuilt features, the sparse storage example and the filtered graphs used for counting are separate objects, not preprocessing of the dataset.

The summary stores the results under meaningful names. `nodes`, `entries`, `links`, `features` and `classes` give the sizes and the number of categories. `binary`, `nnz_mean` and `zero_rows` describe the format and filling of the features. `masks` stores four counts in the order train, validation, test, outside; `train_per_class` contains the distinct numbers of training nodes per class that occur. Hence `[20]` means the same twenty for all classes, not a list of length one in place of seven classes. `degree` stores the minimum, median, mean and maximum; `isolated`, `components` and `largest` are connectivity characteristics. The fourteen fields serve for a consistent reading of the results, not for storing all intermediate tensors.

A `clone()` copy keeps separate tensor values as of the moment of loading. Simply assigning another name to the same object would give no such protection against later changes. At the end, `torch.equal` compares the values with the copies. Success means that the listed tensors were preserved in this execution, but does not prove the correctness of any interpretation of the statistics. This is a separate check that the data exploration did not turn into an undeclared transformation of the data.

## 11. What this study establishes

The notebook connects the original files to a consistent graph representation and defines the meaning of the tensors. It establishes sparse binary features, unequal full class sizes despite equal training counts, and an undirected graph with uneven degrees and several components. It shows why nodes outside the evaluation masks can participate structurally in the computation.

These observations describe the data and the node classification task. They do not provide model quality, a global estimate of homophily, proof of the usefulness of neighbour aggregation, or a decision on feature normalization. The absence of self-loops refers to the loaded data; the self-connections introduced by the GCN operator are a separate operation of the model.

## Sources

The file format is described in the [original Planetoid repository](https://github.com/kimiyoung/planetoid) and the [reference GCN loader](https://github.com/tkipf/gcn/blob/master/gcn/utils.py). The [PyG Planetoid documentation](https://pytorch-geometric.readthedocs.io/en/latest/generated/torch_geometric.datasets.Planetoid.html) describes the interface, but its current version may differ from the saved run. The [PyG reader source](https://github.com/pyg-team/pytorch_geometric/blob/2.8.0/torch_geometric/io/planetoid.py) shows the conversion operations. The original selection is distributed in the [LINQS Cora archive](https://linqs-data.soe.ucsc.edu/public/lbc/cora.tgz).

The connection between local neighbourhoods and the GCN receptive field follows the work of Kipf and Welling, [Semi-Supervised Classification with Graph Convolutional Networks](https://arxiv.org/abs/1609.02907), ICLR 2017. Here it is used to interpret the graph structure, without reporting a model experiment.
