# Stage 02. Differences between Cora, CiteSeer and PubMed

[English](README.md) | [Русский](02_citeseer_pubmed_data_check.ru.md) | [Čeština](02_citeseer_pubmed_data_check.cs.md)

This guide accompanies [02_citeseer_pubmed_data_check.ipynb](02_citeseer_pubmed_data_check.ipynb) ([Open in Colab](https://colab.research.google.com/drive/1SWRS49rCZ3_rRd0LlwucmyKv5OMez96O)). Its sections follow the notebook and explain the calculations and the differences they reveal. The main focus is on data representation, the meaning of the features, the training labels and the structure of the graphs. The numerical observations refer to the saved examination of the Planetoid data without user-supplied transforms, with the public split.

All three datasets describe citation networks, but they are not interchangeable samples of one task. Cora contains machine learning papers, CiteSeer contains papers in six topic categories, and PubMed here means the Pubmed-Diabetes selection, labelled by the diabetes category addressed in the publication. A paper is a node; its target label, its row of word features, its links and its group membership describe different aspects of that node.

The notebook examines CiteSeer and PubMed in detail and compares them with the established Cora summary. There is no trained model and no classification result. The comparison explains properties that can affect a graph model, but it does not rank the datasets by difficulty or predict a difference in accuracy.

## Theoretical basis of the comparison

### What carries over from Cora to the two other datasets

Node classification means that each paper has to be assigned one of a set of predefined categories. Features describe the content of a paper numerically, the label gives the target answer, and the graph links papers to one another. These three sources of information are not interchangeable: the presence of a link does not yet determine the class, and the index of a vocabulary position is not a topic label.

All three cases use the transductive setting: the whole graph and the features of all nodes are available, but optimization may rely only on the training labels. Partial labelling means that a small number of training answers is used, not that the remaining labels are missing from the file. Validation serves model selection and monitoring of training, test serves the final evaluation. Nodes outside the masks remain in the graph and can participate through their features and links, although their labels do not enter the loss or the metrics on the given masks.

Planetoid here is a common format for prepared data and a PyG loader, not a model trained in this notebook. The identical `Data` form makes it possible to apply the same computations to all three graphs. It does not make the vocabularies, classes or feature weights equivalent in meaning. For example, column 19 in CiteSeer cannot be identified with column 19 in Cora: these are different vocabularies.

### How to compare properties that change simultaneously

The number of nodes characterizes the scale of the set of objects. The number of links and the degree distribution characterize the relationships between them. The number of feature columns sets the dimensionality of the description of one object. The number of classes characterizes the space of target answers, and the train fraction the available training labels. An increase in one number does not determine the direction in which the others change.

It is therefore useful to read the comparison as several related questions. What changed in the features: the dimensionality, the type of values or the scale of the rows? Did the availability of training labels change? What limits propagation over the graph: a small number of neighbours, a split into components, or distances within a component? Such an analysis explains the differences in the data without turning them into an unsupported ranking of task difficulty.

The guide repeats the necessary definitions so that it can be read on its own. A detailed reconstruction of Cora and basic tensor examples are given in the [Stage 01 guide](../01-cora-baseline/README.md); here the same concepts are applied to the differences between datasets.

## 1. Setup and the saved environment

PyTorch stores tensors, PyG loads graphs, SciPy finds components from sparse matrices, and Matplotlib and NetworkX produce figures. The conditional installation cell requests PyG 2.8.1 in Colab and installs nothing locally.

## 2. Loading three graphs for different purposes

Each `Planetoid` dataset contains one graph, obtained through `dataset[0]`. The parameter `split="public"` selects the fixed masks. No transform is specified. All loaded tensors are copied for a preservation check.

The `Data` object aligns information by node index: `x` contains one feature row per node, `y` one integer label, `edge_index` two rows of node indices, and each mask one Boolean element per node. An index is a position in the tensors, not the original paper identifier or its title.

Cora is loaded for the raw-file summary in Section 3 and for the final preservation check. The detailed Cora column in Section 7 is taken from the saved Stage 01 summary. Loading Cora therefore does not mean repeating the detailed analysis of Stage 01 or executing its notebook.

For the matrix `x`, the shape `(N, F)` means $N$ papers with $F$ features each. For CiteSeer this is `(3327, 3703)`, for PubMed `(19717, 500)`. Labels have shape `(N,)`, and `edge_index` has shape `(2, E)`, where $E$ denotes the number of directed storage entries. The `float32` type of the features allows both zeros and ones and real-valued weights; the type itself does not establish binarity. The integer `int64` type of the indices and classes stores numbers, and the `bool` type of the masks stores answers about group membership.

The call `dataset[0]` selects the single graph of the dataset, not paper number 0. A node is selected within its tensors, for example by the row `data.x[0]`. The names in the `datasets` and `graphs` dictionaries make it possible to pass specifically CiteSeer or PubMed to a shared function without rewriting the computations.

## 3. How the Planetoid files become a graph

Each dataset uses eight files. The paired `x` and `y` contain the features and one-hot labels of the labelled training examples; `allx` and `ally` include them in a larger non-test block; `tx` and `ty` contain the test rows. `graph` stores neighbour lists, and `test.index` specifies the test positions. Feature matrices are read as floating-point tensors. After alignment, one-hot labels become integer category IDs. The training mask selects the first rows of the original labelled block, validation the next 500, and test the indices from `test.index`.

It is important to distinguish the raw label matrix from the final `data.y`. The raw labelled blocks of Cora, CiteSeer and PubMed contain 140, 120 and 60 rows, respectively. The final labels cover 2708, 3327 and 19717 nodes. The number of training labels means the size of the raw block, not the length of the final tensor.

The summary function reads the raw objects and uses identical counting definitions. Cora has 1708 non-test rows and 1000 test rows; PubMed has 18717 and 1000. The sums match the number of nodes, and there are no gaps in the test ranges. CiteSeer has 2312 non-test rows and 1000 test rows, but its dictionary contains 3327 nodes. The fifteen missing rows require special handling.

### CiteSeer: absent rows as a property of the format

The thousand CiteSeer test indices lie in the range 2312–3326, which contains 1015 positions. Fifteen positions are absent. The loader expands the test block, inserts zero feature and label rows, and aligns the rows with the graph positions. The index of the maximum of an all-zero label row is zero, so the final `y` contains fifteen placeholder zeros without genuine class annotations. The indices and links of these vertices already exist in the graph; the loader fills in the missing tensor rows.

These fifteen nodes are outside all public masks. The placeholder zero does not mean membership in AI. A gap inside the range of test indices also does not mean membership in test: the mask includes only the listed indices.

The gap is easier to see on a hypothetical range 100–104. Suppose the test positions are listed as 100, 101, 103 and 104: node 102 exists among the graph indices, but there is no corresponding test row for it. The expansion creates a slot for it as well, so that row indices agree with the graph. The test mask, however, remains true only for the four listed positions; the filled row 102 does not become a test example. This is a teaching example of an index gap, not additional CiteSeer data.

An ordinary one-hot row for class 2 out of six looks like `[0, 0, 1, 0, 0, 0]`. The placeholder row `[0, 0, 0, 0, 0, 0]` has no such one. The operation that selects the position of the maximum returns the first index when all values are equal, but this is a numerical result of the operation, not a recovered annotation. The presence of a valid integer 0 in `y` therefore does not by itself prove that the label is genuine.

The numbers help to check the meaning of the expansion: $2312+1000=3312$ supplied rows, whereas there are 3327 nodes; the difference of fifteen matches the $1015-1000$ missing positions. This is an arithmetic reconciliation of the file structure. It is not new proof that each Planetoid node corresponds to a specific missing ID of the original release: the notebook keeps this limit of evidence as well.

### Raw occurrences and distinct relationships

The Cora lists contain 10858 entries, with no self-loops and 302 repeated occurrences. CiteSeer has 9464 entries, including 248 self-loop occurrences and 236 repeats. PubMed has 88676, including six self-loop occurrences and 25 repeats. The self-loop and repeat counts can overlap, so in general both cannot simply be subtracted from the total.

The loader removes self-loops and merges repeated ordered pairs. It does not create reverse entries: symmetry is checked on the loaded data. The result is 10556, 9104 and 88648 distinct non-loop entries. In CiteSeer, 48 raw neighbour lists contain only the node itself; after self-loops are removed, these nodes have no neighbours. This is a different peculiarity from the fifteen absent feature rows.

The notebook also separates the citation records of the original release from the cleaned graph. The cited LINQS releases contain 4732 CiteSeer records, including 124 self-citations, and 44338 PubMed records, including three self-citations. The number of source records, the number of directed storage entries and the number of distinct undirected links answer different questions. They cannot be compared as one unit of measurement.

A self-loop describes a connection of a node to itself in the graph representation. A self-citation here means a record in which the identifiers of the citing and the cited paper coincide. It must not be confused with the other use of the word "self-citation" – an author citing another of their own works. This analysis checks pairs of paper identifiers.

To see how the counters overlap, take the four entries `(5, 5)`, `(5, 5)`, `(5, 8)`, `(8, 5)`. There are four entries in total, one repeated occurrence and two self-loop occurrences. After merging the repeat, three distinct pairs remain; after removing the loop, two directed entries of one link remain. Mechanical subtraction $4-1-2$ would give one, because one repeat of a loop is counted twice.

For CiteSeer, of the $9464-236=9228$ distinct entries, 124 are distinct loops: $9228-9104=124$. For PubMed this gives $88676-25=88651$ distinct entries and $88651-88648=3$ distinct loops. The numbers 248 and six refer to loop occurrences before merging, while 124 and three refer to distinct pairs with identical endpoints. These counting units explain the summary without double subtraction.

Removing a loop does not remove the node itself. If it also had other neighbours, it stays connected to them. Only if all its entries pointed to itself does its degree become zero after loops are removed. The number of loops is therefore not equal to the number of nodes that become isolated: CiteSeer has 124 distinct loops but 48 isolated nodes.

## 4. Shared definitions and analysis functions

An `edge_index` entry is one directed column `(source, target)`. An undirected link is a distinct unordered pair of different nodes. The number of columns may be divided by two only if every column has a reverse entry and there are no loops or repeats. The checking function controls shapes and ranges, encodes pairs as `u * N + v` to find repeats and reverse entries, and creates a separate `links` tensor with endpoints `u < v`.

Degree counts distinct neighbours in this simple undirected graph. It does not count received citations: the citation direction is lost. A connected component is a maximal set of nodes connected by paths; an isolated node has degree zero and forms a component of size one. Sparse adjacency matrices are built for the components without allocating a dense square matrix.

For features, `x != 0` marks active cells independently of their values. Counting within a row gives the number of active vocabulary positions. This works both for binary indicators and for weights; the sum of values has a different meaning in these formats. The median follows `torch.median`: for an even number of values, the smaller of the two middle values is chosen.

The helper functions also define the four disjoint groups, print class and mask counts, select examples and draw figures. `outside masks` is the complement of train, validation and test. The mask check controls the Boolean type, disjointness and complete coverage by the four groups. Identical degree intervals and neighbourhood selection rules help to compare the datasets.

### Why shared functions are used

A function defines a computation once, and a call passes it specific data. In the step-by-step treatment of Cora, many operations appear as separate blocks; here, repeating them for two graphs would create two copies that are easy to change inconsistently. Shared functions reduce this risk and make the measurement definitions identical. This does not remove the need to check that the functions themselves are correct or that the input data are comparable in meaning.

`check_sizes_and_edges` checks shapes and the validity of indices and class codes, counts loops, repeats and entries without a reverse direction, and returns `links`. The code `u * N + v` turns a pair into the number of a cell in a square table: different valid pairs give different keys. The reverse pair has the key `v * N + u`; `isin` checks whether such keys are present, and `unique` keeps the distinct ones. After the endpoints are ordered via minimum and maximum, both directed entries become one pair for undirected counting.

`describe_features` first checks that the values are finite, then measures binarity, active positions and zero rows. The branch for non-binary features additionally examines weights, sums and norms. It is this branch that makes the difference of PubMed visible without a separate definition of what counts as an active feature. Detecting a floating-point type is not enough: the tensor of binary CiteSeer also has a floating-point type.

`groups_of`, `group_of` and `check_masks` define the four groups and check their correspondence to the nodes. `category_table` counts code frequencies with `bincount`, including within masks; `plot_categories` draws the counts and highlights placeholder rows. This highlighting matters because a plain sum of `y == 0` does not distinguish a genuine AI annotation from a placeholder.

`example_nodes`, `show_active_features` and `example_edges` select reproducible examples. `structure` computes degrees and components, `plot_degrees` shows the degree distribution, and `component_table` shows component sizes and the position of the groups relative to the largest component. `neighbourhood_center` selects the centre, and `plot_neighbourhood` draws the local figure. The helper `finish` formats axes, grid and frames and does not compute graph properties.

The function `raw_planetoid_summary` is defined earlier, in Section 3: it examines the raw files, not the finished `edge_index`. This separates two levels of checking. First, it is established which peculiarities are present in the source and what the loader changes; then the final representation is examined with one common set of functions.

`assert` stops normal execution when a mandatory condition is violated, for example a wrong tensor shape. Counters of graph properties make it possible to see the size of a deviation first, rather than assume that there are no loops or repeats. The transformations needed for counting are performed on separate objects. Copies of the original tensors and the final comparison check that this analytical work has not replaced the loaded data.

## 5. CiteSeer: sparse binary features and a fragmented graph

### 5.1 Sizes and integrity

The graph has 3327 nodes, 3703 features per node and six class IDs, 0–5. `x` has type `float32`, labels and edge indices `int64`. `edge_index` has 9104 columns. The checks find no loops, no repeats and no entries without a reverse pair; this gives 4552 distinct undirected links. More nodes than in Cora do not mean more links: Cora has 5278.

### 5.2 Features

CiteSeer uses binary word-presence indicators. 105165 of the 12319881 cells are active, that is 0.85%; the matrix is sparser than Cora's with its 1.27%. A row has on average 31.6 active positions, median 32, maximum 54. These are distinct vocabulary features, not document lengths. Planetoid contains neither the vocabulary strings nor the full texts.

The minimum is zero because of the fifteen rows filled in by the loader. These are not fifteen documented papers that happened to contain no vocabulary words. The distinction affects the interpretation of the feature distribution and of the classes. The notebook leaves these rows unchanged.

For a binary bag-of-words, a row such as `[0, 1, 1, 0]` means the presence of two vocabulary features. It does not tell which word appeared first or how many times each was repeated. The row sum equals the number of active vocabulary positions, but not the length of the full text: words outside the vocabulary are not represented at all.

The description of the CiteSeer release links the construction of the 3703-position vocabulary to stemming, stop-word removal and filtering by document frequency. Stemming merges some word forms by their stem, the stop list excludes selected words, and document frequency counts the documents with at least one occurrence of a word. This is the preparation history of the original features; in the notebook the finished matrix is read without repeating these operations. The threshold of ten documents from the release description is not checked here by a separate examination of the columns.

The density of the matrix is defined as $\mathrm{nnz}(X)/(N F)$: the number of non-zero cells divided by the number of all cells. The mean number of active features per node equals $\mathrm{nnz}(X)/N$, so the density equals this mean divided by $F$. For CiteSeer it is about $31.6/3703\approx0.85\%$, for Cora $18.2/1433\approx1.27\%$. Thus more active positions per paper can go together with a lower density of the whole matrix because of a larger vocabulary.

### 5.3 Category IDs and the placeholder-label caveat

The codes are 0 for AI, 1 for ML, 2 for IR, 3 for DB, 4 for Agents and 5 for HCI. The abbreviations are taken from the original release. The ID correspondence was established by feature matching and is described in the notebook; it was not derived by sorting the names. Of the 3312 nodes with supplied features, 3292 are uniquely matched to a source paper; for twenty, the vector coincides with several papers. This is not equivalent to a unique correspondence for every vertex.

The counts of the final `y` by ID are 264, 590, 668, 701, 596 and 508. The first number contains fifteen placeholder labels; there are only 249 genuine supplied AI annotations. In Figure 1 the placeholder part is marked with hatching. The largest class is DB. Train has exactly twenty examples of each class, or 16.7%, while the full counts are unequal. The class shares in validation and test describe those masks and are not used for model selection.

The usual reading of the abbreviations is AI as artificial intelligence, ML as machine learning, IR as information retrieval, DB as databases, HCI as human–computer interaction, and Agents as agent-related topics. In the original release README these are category names, not definitions of the boundaries of each research field. The same numeric ID in Cora and CiteSeer does not denote the same topic. Colour is also tied to the code within a dataset: matching colours on different plots do not mean matching classes across datasets.

Here it is useful to distinguish the distribution of `y` codes from the distribution of genuine annotations. The number 264 and the share of 7.9% correctly describe the positions with code 0 among 3327 nodes, but fifteen of them are placeholders. Among the 3312 supplied annotations, AI has 249 papers, about 7.5%. Different denominators answer different questions. The notebook keeps all 3327 nodes and shows the placeholders separately; this caveat does not propose removing them from the graph.

In train, every class has the share $20/120=16.7\%$. For AI this is more than its share among genuine annotations, for DB it is less. Such a difference describes distributions, but does not establish the sign of a model's error. In the frequency figure, the hatching of the placeholder segment does not denote a separate seventh class: there are still six target categories.

### 5.4 Public split and training labels

Train contains 120 nodes, 0–119; validation 500 nodes, 120–619; test the 1000 listed positions within 2312–3326. The masks do not overlap. The remaining 1707 nodes are outside the masks, including all fifteen placeholder labels. The training fraction is 3.6%, the outside fraction 51.3%.

In transductive learning, the whole graph and the features of all nodes are available, but parameter updates are controlled only by the train labels. Validation is intended for model selection, test for the final evaluation. Excluding a label from the loss function is different from removing the node and its edges. In particular, the featureless nodes outside the masks remain neighbours of labelled nodes.

The outside group contains two different situations: 1692 nodes with original labels that are not used in public training and evaluation, and fifteen nodes without genuine labels. Having no role in the masks does not always mean having no annotation in the file. For completeness of the split, it is checked not only that $120+500+1000+1707=3327$, but also that each index belongs to exactly one group.

The range from the minimum to the maximum test index is not the test mask. If the mask were replaced by a check of falling within this range, the fifteen placeholder nodes would wrongly enter the evaluation. In Cora such an error would not be visible from the number of selected nodes, because its test range has no gaps. CiteSeer shows why the rule must be read as a selection of listed indices, not simply of an interval.

### 5.5 Example nodes and features

The rule selects the minimal index of each group: 0, 120, 2312 and 620. Node 0 is a DB training example with 31 active features and one neighbour; the other examples have 29, 34 and 36 active positions and degrees two, four and nine. This brings together different characteristics of one node without claiming that the sample is representative.

The first eight displayed active positions of node 0 start at 184, and each value equals 1. These are feature coordinates, not the names of words in the paper. The function `structure` is already called here to obtain degrees and component information, although their interpretation is given in 5.7.

### 5.6 Example links

The first five lexicographically ordered links show the classes and groups of their endpoints. The link `{0, 628}` is stored as `(628, 0)` in column 0 and as `(0, 628)` in column 1801. Two columns encode one link. All five examples connect nodes of the same class, but the deterministic rule that selects them does not measure the fraction of such links over the graph.

### 5.7 Degrees, isolated nodes and components

The median degree is two, the mean 2.74, and the maximum 99 at node 1422. There are 1331 nodes of degree one, or 40.0%; 81 have degree above ten. The histogram uses intervals of doubling width and a grey bar for zero. Heights are counts, not densities; the presence of a tail does not prove a particular statistical law.

Among the 48 isolated nodes, six are in validation, twelve in test and thirty outside; none is in train. They have non-zero features. Conversely, none of the fifteen featureless nodes is isolated: fourteen have degree one and one has degree two. Missing attributes and missing links are different properties, not two descriptions of the same anomaly.

The neighbourhood figure shows node 0 and its only neighbour 628, both DB. They form a separate pair component. A fixed seed controls the placement in the drawing, not the data; this is one local example. The general rule includes all links among the centre and at most twelve direct neighbours, marking truncation when necessary.

CiteSeer has 438 components. The largest contains 2120 nodes, or 63.7%; the remaining 1207 form 437 components of size at most eighteen, including 249 pairs and 48 single nodes. Only 38 components contain a train node. Of the thousand test nodes, 337 are outside the largest component, but 310 are in components without training nodes. The remaining 27 lie in smaller components where train is present. The twelve isolated test nodes are already included in the 310; they must not be added again.

These counts distinguish lying outside the dominant component from the absence of training nodes in a component. Ordinary local message passing does not cross component boundaries. Nevertheless, a GCN applies shared learned parameters everywhere, including components without train nodes. These 310 nodes receive predictions whose accuracy is not determined by the count. An isolated node also uses its own features if the model includes self-connections, although it receives no information from neighbours.

The final CiteSeer dictionary stores the sizes and the feature, mask, degree and component statistics for Section 7.

### Why missing features and missing neighbours impose different limitations

Consider a hypothetical connected node $v$ with a zero row $x_v$. In the first layer, its own feature contribution is zero, but the terms from its neighbours can be non-zero. The new representation $h_v$ can therefore become non-zero and participate in the next layer. The result depends on the weights and the nonlinearity, so non-zero neighbours do not guarantee a non-zero output, but a permanently zero signal does not follow from a zero input either.

For an isolated node with non-zero features the situation is the opposite: attribute information is present, neighbour information is not. When the model adds self-connections, a standard local GCN can transform the node's own vector with the shared learned weights. This does not make a prediction impossible, although the node receives no additional information from other papers. The six validation and twelve test nodes among the isolated nodes still enter the corresponding evaluations.

Keeping a node with zero features is different from removing it. Its existing links take part in the degrees and the normalization coefficients; in subsequent layers the node can have a new representation. The description "a zero neighbour simply dilutes the average" is therefore too narrow: a GCN does not necessarily use an arithmetic mean, and the effect depends on the layer and the chosen operator. This notebook shows that such nodes are present without measuring their effect on a trained model.

### How to distinguish a component, its size and its mask composition

The number of components counts separate connected parts. The number of nodes outside the largest component counts objects, not parts. For example, the 249 pair components contain 498 nodes, about 15% of CiteSeer; the 48 single-node components contain 48 nodes. The largest component contains 2120 nodes, and all the others together 1207. Therefore the same share of the largest component does not yet determine the size distribution of the others.

A small component can contain both train and test nodes. In a hypothetical separate chain of three nodes, one train node lets two test nodes belong to a component with a training node, despite lying outside the largest part of the graph. In another separate pair of two test nodes, there are no training nodes. These cases explain why the number of test nodes outside the largest component cannot be substituted for the number of test nodes without train in their component.

In Cora there are 59 such test nodes without train, or 5.9% of the test set; in CiteSeer 310, or 31.0%. For CiteSeer it is also known separately that 337 test nodes are outside the largest component and $337-310=27$ are in smaller components with train. The number 38 refers to components containing train, and the number 310 to test nodes in components without train. These are different units and different properties. In the final notebook they have already been computed; this is not a missing future check.

The model parameters are shared across components. Training on train determines these parameters, and applying them to another component uses that component's own features and local links. No path between components arises in the process. One should distinguish transferring the learned transformation from passing representations along edges: the former is possible without a graph path, the latter is limited by connectivity.

## 6. PubMed: weighted features, little supervision and one component

### 6.1 Sizes and integrity

PubMed has 19717 nodes, 500 features and three class IDs, 0–2. Its 88648 columns contain no loops or repeats, and each has a reverse, so there are 44324 undirected links. The original 44338 citation records are a different quantity: three are self-citations, and eleven more repeat an unordered pair already counted, in either direction. This reconciles the source count with the measured simple graph.

### 6.2 What weighted word features mean

The release describes the features as TF/IDF vectors. Term frequency characterizes the presence or frequency of a word in a document; inverse document frequency reduces the relative emphasis on words common to many documents. A common conceptual form is `tf(t,d) * log(N / df(t))`, where `df(t)` counts the documents containing the word `t`. Variants of frequency scaling, smoothing and normalization differ. The formula explains the idea but does not reconstruct the exact PubMed recipe: the cited description of the preparation does not specify it completely.

The [scikit-learn explanation of TF/IDF](https://scikit-learn.org/stable/modules/feature_extraction.html#tfidf-term-weighting) gives examples of such conventions. It is reference material about the representation, not evidence that PubMed was prepared with scikit-learn or its default settings.

PubMed is not binary. Its 988031 active cells contain 173169 distinct values; the positive weights lie approximately between 0.001247 and 1.263, with median 0.02703. A weight can exceed one because it is not a probability. For example, node 0 has weight 0.00499937 at position 7 and 0.0480492 at position 11. The coordinates still mean vocabulary positions, not available word strings.

The matrix density is 10.02%, substantially higher than CiteSeer's despite the smaller number of columns. Rows contain 5–122 active positions, with mean 50.1 and median 50; there are no zero rows. A sum of TF/IDF weights is not a number of words. Row sums lie between 1.272 and 2.901, Euclidean norms between 0.201 and 1.291. The rows therefore do not share a common sum or unit length. The notebook does not normalize them and does not choose an experimental preprocessing policy.

### TF and IDF in a toy example

In a hypothetical corpus of four documents, consider two words. The first occurs in all four, the second in only one. For the illustrative rule $\mathrm{IDF}(t)=\log(N/\mathrm{df}(t))$, the first receives $\log(4/4)=0$, the second $\log(4/1)=\log4$. With equal TF, the second receives a larger weight because it is rarer across the corpus. If TF is taken as the number of occurrences in a document, three occurrences multiply this IDF by three. Other TF conventions may divide the frequency by the document length or transform it with a logarithm.

This explains two different levels of counting. TF refers to a specific paper, document frequency to the number of papers containing the word. Repeating a word ten times in one paper does not increase its document frequency by ten. Smoothing and additive constants can change zero and non-zero weights, so the formula of the toy example cannot be used to reverse-engineer the exact PubMed recipe.

A larger TF/IDF value means a larger numerical weight under the chosen rule, not guaranteed usefulness of the word for predicting the required class. A very rare coordinate may reflect a specific topic, but also an accidental peculiarity. The fact that PubMed has 500 selected features does not prove that each of them is superior to any binary feature of another dataset.

The difference is visible when rows are compared. For a hypothetical binary vector `[0, 1, 1, 0]`, the sum of two coincides with the number of active positions. For the weighted `[0, 0.2, 0.8, 0]`, there are also two active positions, but the sum is one. This is why the function counts `x != 0` rather than using the sum as the number of words. For PubMed both positions and values are shown: the mask of active coordinates alone is not enough to recover the numerical vector.

### Sum, Euclidean norm and row normalization

The sum of non-negative values $s(x)=\sum_j x_j$ characterizes their overall numerical scale. The Euclidean norm is defined as

```math
\lVert x\rVert_2 = \sqrt{\sum_j x_j^2}.
```

It computes a different quantity, taking into account how the weight is distributed across coordinates. It can be understood as the length of the vector from the origin. This is the numerical length of the representation, not the length of the text and not the magnitude of a medical attribute.

For the artificial vector $x=(3,4,0)$, the sum is seven and the norm five. Dividing by the sum gives $(3/7,4/7,0)$ with sum one but norm $5/7$. Dividing by the norm gives $(0.6,0.8,0)$ with unit norm and sum 1.4. Hence scaling to unit sum and scaling to unit Euclidean length are different operations; the word "normalization" alone does not specify a particular algorithm.

In a binary row with $k$ active positions, the sum equals $k$ and the Euclidean norm $\sqrt{k}$. For TF/IDF there are no such equalities with the number of active features. Two rows with the same number of non-zero coordinates can have different sums and norms. This is exactly why the additional PubMed statistics give information that is not contained in the single mean of 50.1 active positions.

In the saved data, the PubMed sums of 1.272–2.901 and norms of 0.201–1.291 rule out the claim that all rows have the same sum or unit length. They do not prove the absence of any historical processing: TF/IDF is already a prepared representation. The notebook simply performs no additional normalization. When discussing one, the formula and the handling of zero rows must be specified, especially if the rule is also to be applied to CiteSeer.

Rescaling by a positive sum or norm does not change the non-zero positions, but it changes the numerical values fed to the model. This is a possible experimental operation, not an automatic correction of the dataset. No decision about it is made in this guide.

### 6.3 Category correspondence and its limits

Planetoid ID 0 means Diabetes Mellitus, Experimental; ID 1 means Diabetes Mellitus Type 2; ID 2 means Diabetes Mellitus Type 1. This is not the numeric order of the original release minus one. The notebook describes two sources of justification: feature matching for the transition from Planetoid IDs to release numbers, and a small PubMed MeSH sample for the meaning of those numbers.

When comparing to five decimal places, 17687 vectors had a single candidate, seven had several, and 2023 had none. The unexplained mismatches are not turned into a claim of exact correspondence. The class correspondence relies on the unique matches, and the MeSH check covers three papers per release number, not all publications. This guide uses the documented correspondence without repeating the earlier investigation.

Class counts are 4103 Experimental, 7739 Type 2 and 7875 Type 1. In Figure 4, Experimental is about half the size of each of the other classes. Train has twenty nodes of each class, that is 33.3% each. Equal training allocation and unequal evaluation proportions are different characteristics. Neither the number of classes, three, nor the balance of train establishes that the task is easier than CiteSeer.

**MeSH**, Medical Subject Headings, is the controlled, hierarchically organized vocabulary of medical subject headings of the US National Library of Medicine. It is used for indexing and searching biomedical publications, including the subject headings of MEDLINE/PubMed records. This is described in the [NLM MeSH reference](https://www.nlm.nih.gov/mesh/meshhome.html).

The subject heading of a publication record, the code of the original release and the numeric Planetoid label belong to different levels of description. The presence of an English name in the release README does not automatically determine the order of the numeric codes. For PubMed, the accepted mapping is Planetoid 0 → release number 1 → Experimental, 1 → 3 → Type 2, 2 → 2 → Type 1. Simply subtracting one would swap the last two categories.

The label here characterizes the class of a publication in the selected dataset. It is not a patient diagnosis, and the graph does not represent a network of patients. The historical MeSH check justifies the reading of the names on a small sample of publications; it does not replace a full audit of all medical annotations.

Vector similarity also has limits. For binary features, different papers can have completely identical rows; one vector then gives several candidates. For real-valued features, the comparison result also depends on numerical precision. Rounding to five decimal places defines the matching rule but does not make the rows exact copies in all digits. The numbers of unique, ambiguous and missing candidates must therefore be kept separately. The unexplained 2023 cases are not given an invented reason such as "this is certainly a different normalization".

### 6.4 Public split

Train occupies 0–59, validation 60–559, test 18717–19716: 60, 500 and 1000 nodes respectively, with no overlaps. The remaining 18157 nodes, 560–18716, are outside the masks. Consequently, 92.1% of the graph is outside them, and only about 0.3% of the nodes carry training labels. All three datasets have twenty labels per class, so a smaller number of classes and a much larger graph give a particularly small fraction of labelled training nodes here.

The outside nodes remain part of the transductive graph. Their features and links take part in computations without their labels being included in optimization or in evaluation on the public masks. The availability of all labels in `y` for describing the data is kept separate from their permitted use during training.

The training fraction is given by the formula $20C/N$, where $C$ is the number of classes and $N$ the number of nodes. For Cora this is $140/2708\approx5.2\%$, for CiteSeer $120/3327\approx3.6\%$, for PubMed $60/19717\approx0.3\%$. The common rule of "twenty per class" does not mean the same total label budget or the same fraction of labelled objects. A comparison by percentage alone is also incomplete: the absolute number of training examples matters too.

Equal validation and test sizes also cover different fractions of the graph. A thousand test nodes are about 36.9% of Cora, 30.1% of CiteSeer and 5.1% of PubMed. These percentages say nothing about model quality, but they help to read the split: test is a selected set of evaluated nodes, not the whole part of the graph left after train. In PubMed, most nodes lie outside the evaluation masks while keeping their structural role.

### 6.5 Example nodes

The minimal indices of the groups are 0 in train, 60 in validation, 18717 in test and 560 outside the masks. Their active-feature counts are 57, 48, 66 and 43, and their degrees five, 25, seventeen and one. A moderate number of features can go together with different local connectivity. The examples illustrate the definitions but do not estimate correlations over the whole dataset.

With the same selection rule, the meaning of the output of the two datasets can be compared. In CiteSeer the values of the displayed active features equal one, so the positions describe the non-zero part of the row almost completely. In PubMed the positions must be read together with the weights. The line `first 8` means a display limit, not that there are only eight features: PubMed node 0 has 57 of them.

The displayed degrees refer to the full graph, while the number of active features refers to a row of $X$. These are independent characteristics: a node with one link can have dozens of active vocabulary coordinates. The four selected examples cannot be used to estimate a relationship between degree and the informativeness of the text, but they help one learn not to mix these numbers.

### 6.6 Example links

The first five links connect node 0 with its five neighbours, all of them Type 2 nodes outside the masks. The pair `{0, 1378}` is stored in columns 0 and 6278 in opposite directions. This connects the distinction between an entry and a link to concrete tensor positions, without establishing the direction of the original citation or global class agreement along edges.

### 6.7 Structure and connectivity

The median degree is two, as in CiteSeer, but the mean is 4.50 and the maximum 171 at node 11450. There are 9094 nodes of degree one, or 46.1%, and 2328 nodes above degree ten, or 11.8%. These facts explain why a higher mean does not mean that a typical paper has many neighbours. A comparatively substantial share of high degrees raises the mean.

The local figure contains node 0 and five neighbours, with eight links among the six nodes. Three of them connect neighbours to one another. All neighbours are outside the masks, and their degrees are 20–36. The figure includes only their links within the selected set, not all of their neighbours in the full graph.

All 19717 nodes belong to one component; there are no isolated nodes. Every pair is connected by some path, but not necessarily within one or two steps. A local GCN with a fixed number of layers has a limited receptive field: connectedness does not make the information of every train node directly available everywhere in a shallow network.

The PubMed dictionary completes the common summary. The subsequent checks compare all tensors of the three datasets with their original copies and control the attribute sets. The saved output confirms that all three graphs were preserved. The sparse analysis objects and figures have not replaced or normalized the loaded data.

With the same median of two, CiteSeer and PubMed are not structured in the same way. In PubMed the share of nodes with exactly one neighbour is even larger, 46.1% versus 40.0%, while at the same time the share of degrees above ten is substantially higher, 11.8% versus 2.4%. Hence a larger mean degree does not mean that every node has more neighbours. It reflects the entire distribution, including the comparatively numerous large degrees. Calling PubMed the most heterogeneous by every possible criterion on the basis of these numbers alone would be too strong a conclusion: what is shown here are specific characteristics of the tail, not a universal measure of heterogeneity.

The figure rule is the same as for CiteSeer, but the result is different. In CiteSeer the centre and its only neighbour make up an entire separate component. In PubMed the six selected nodes are only a small part of a connected network. The neighbour degrees of 20–36 exceed the number of lines shown: most of their neighbours are not included in the selected figure. This illustrates the difference between the full graph and the induced subgraph of the selected nodes.

The links between the PubMed centre's neighbours – 1378–1544, 1544–6092 and 7636–14442 – are added to the five links with the centre, giving eight lines in total. A fixed layout seed gives a reproducible placement, but the position on the plane is not a topical distance. The figure uses classes for colour and indices for labels; masks are described separately. The fact that all selected nodes have one colour does not turn the figure into an assessment of the whole dataset.

### What the final tensor comparison checks

For each of the three graphs, `clone()` copies of the tensors were saved after loading. At the end, the attribute set is checked, and then the equality of each attribute's values with its original copy. This is stronger than checking only that the sizes match: values could change while the shape stays the same. Simply assigning another name to the same tensor would not create an independent copy for such a check.

The successful check also applies to Cora, although its detailed characteristics are not recomputed here. It confirms the preservation of the loaded object, but does not update the fixed Cora literal in the comparison table. Preservation of the input, correctness of the computations and the provenance of the table values are three separate aspects of checking.

## 7. Reading the three-dataset comparison

The Cora column is the literal `CORA_STAGE_01`, exported from Section 10 of Stage 01. The mean number of active features and the mean degree are rounded to one and two decimals. CiteSeer and PubMed are computed here. The definitions of links, degrees, components and groups are consistent, but the table is not an automatic new check of Stage 01.

PubMed has roughly seven times as many nodes and eight times as many links as Cora. CiteSeer has more nodes, but fewer links and a lower mean degree. Feature dimensionality gives a different ordering: CiteSeer has 3703 binary columns, Cora 1433 binary columns, PubMed 500 weighted columns. A larger vocabulary is not equivalent to a denser matrix, a longer document or more predictive information.

Connectivity differs sharply: Cora has 78 components with 91.8% of nodes in the largest, CiteSeer 438 with 63.7%, PubMed one. Among these loaded graphs, only CiteSeer has fifteen featureless nodes and 48 isolated nodes. The common rule of twenty training labels per class gives fractions of 5.2%, 3.6% and 0.3%, not comparable percentages of all nodes.

Published edge counts must be read with their definitions in mind. For Cora, 5429 equals the 10858 raw occurrences divided by two. Removing the 302 repeated directed occurrences gives 10556 / 2 = 5278 distinct links. Such a numerical reconciliation does not establish the historical algorithm used to compile the paper's table. The CiteSeer number 4732 and the PubMed number 44338 refer to the release citation records, whereas the notebook counts 4552 and 44324 distinct undirected links.

### Three different meanings of the word "density"

The density of the feature matrix counts active cells among the $N F$ possible ones. For CiteSeer it is about 0.85%, for Cora 1.27%, for PubMed 10.02%. The mean degree of a graph equals $2L/N$, where $L$ is the number of distinct undirected links. It shows the average number of neighbours of a paper: 2.74, 3.90 and 4.50, respectively. The vocabulary size does not enter this formula.

The density of a simple undirected graph is the fraction of existing links among all possible pairs of different nodes:

$$
\rho_G=\frac{L}{N(N-1)/2}=\frac{2L}{N(N-1)}.
$$

This is yet another quantity. From the saved numbers of nodes and links, it is approximately 0.144% for Cora, 0.0823% for CiteSeer and 0.0228% for PubMed. These percentages are obtained by the formula from the notebook totals; the notebooks do not print them as a new statistic. PubMed has more links and a higher mean degree, but a smaller fraction of all possible pairs, because the number of potential pairs grows quadratically with the number of nodes.

Consequently, the phrase "the sparsest dataset" is ambiguous without specifying the object and the metric. CiteSeer has the sparsest feature matrix and the lowest mean degree of the three, while PubMed has the lower density by fraction of possible graph pairs. For understanding local aggregation the distribution of neighbours is useful, for storage the actual number of entries, for comparison with a complete graph $\rho_G$. No single measure replaces all the others.

### Supervision, class distribution and accuracy

PubMed has fewer classes, but only 60 training nodes instead of 120 or 140. A larger amount of unlabelled graph information can provide opportunities for building representations, but it is not equivalent to a larger number of training answers. The number of classes, the overall size of the graph and the train fraction must therefore be considered together, without automatically deriving task difficulty from them.

The class distribution in train is balanced by counts; in the other groups it is not. Overall accuracy weights correct answers by the actual number of evaluated nodes, so the result on a numerous class is reflected more strongly in the overall number than the same percentage shift on a rare class. This is the meaning of the metric, not proof of a particular model bias.

Class frequencies also explain the limitation of a constant answer. For Cora, Neural Networks makes up 31.9% of test, for CiteSeer DB 23.1%, for PubMed Type 2 41.3%. These shares describe answers that would always return the corresponding class. They are not a guaranteed lower bound for a trained model and do not permit choosing a prediction or hyperparameters by test labels. In PubMed the largest full class, Type 1, and the largest test class, Type 2, differ, so choosing a class by the full graph and by test are different procedures.

### What the common summary schema provides

The result dictionaries keep the same meaningful fields: graph and feature sizes, binarity, the mean number of active positions and zero rows, the number of classes, the four group sizes, train counts per class, degrees and connectivity. A table row therefore compares one defined quantity rather than superficially similar numbers from different calculations. The separately labelled provenance of Cora warns about the fixed snapshot and the rounding of the two means.

Identical library versions in the saved runs reduce one of the differences between environments, but do not prove that any two executions are identical. In the table itself, Cora is not recomputed automatically. The source of the values, the measurement rule and the precision of presentation matter to the reader even when the software versions coincide.

## 8. What the differences mean for a graph model

Feature dimensionality sets the input width of the first learned transformation. The values and scales of the rows determine its numerical input. Binary presence and TF/IDF weights therefore require different interpretation, but by themselves they do not establish whether or how to normalize. The number of classes and the label fractions characterize the target distribution and the available training signal, not just the size of the graph.

The graph operator has a different storage problem. A dense `float32` PubMed matrix would contain 19717 squared cells, about 1.6 GB in decimal units. The two-row `int64` index tensor with 88648 columns takes about 1.4 MB of actual indices. A sparse weighted operator also needs values and auxiliary indices, but not storage of all absent links. Sparsity of the graph and sparsity of the features are related storage ideas applied to different matrices.

For context: a common variant of GCN uses the operator

```math
\widetilde{D}^{-1/2}(A + I)\widetilde{D}^{-1/2},
```

where $\widetilde{D}$ contains the degrees after adding self-connections. It aggregates feature representations with degree-dependent weights; in general it is not an ordinary arithmetic mean. The notebook neither builds nor applies this operator. The raw self-loops must be distinguished from the self-connections introduced by a model.

An all-zero row gives no initial feature signal of its own, but a connected node can obtain a non-zero representation from its neighbours; bias terms can also matter. The node affects normalization through its connectivity, so its presence is not equivalent to its removal. An isolated node with non-zero features, conversely, has attribute information even without neighbours. None of these observations determines the sign or size of a change in accuracy.

The study establishes what information is available to a model and the conditions for a correct comparison. It does not establish the benefit of the graph, an accuracy ordering, global homophily or an experimental normalization policy. Components describe the possible paths of local propagation, but shared learned parameters allow predictions to be obtained in separate components as well.

### Feature dimensionality and memory

If a linear transformation maps $F$ input features to $H$ new ones, its weight matrix has shape $F\times H$, and the product $XW$ has shape $N\times H$. For CiteSeer the first dimension is 3703, for PubMed 500. This explains the link between the vocabulary and the number of parameters of such a transformation, but does not determine the chosen architecture. The number of output categories is a separate dimension: six or three. Shared weights mean the same parameters for different nodes within a model; this does not imply using one and the same trained matrix on the different vocabularies of the datasets.

The dense PubMed features contain $19717\times500=9858500$ cells, whereas a dense adjacency matrix would contain $19717^2=388760089$. In `float32` this is about 39.4 MB and 1.56 GB of payload, respectively. A small vocabulary therefore does not remove the problem of the square link matrix. The existing `edge_index` requires $2\times88648\times8=1418368$ bytes of integer indices. The comparison refers to the payload of the tensors; a weighted sparse operator would also need values, and a real process additional memory.

These quantities explain the motivation for sparse storage of links. They are not a measurement of the peak memory use of training, where intermediate representations, gradients and optimizer states can appear. In the notebook, the adjacency matrix for the components is built sparsely, and no full dense PubMed matrix is allocated.

### Homophily and the limits of structural inference

Homophily in the context of labels means the tendency of linked nodes to belong to the same category. A simple characteristic is the fraction of links with identical labels at both ends. A meaningful count requires defining the set of links and the rules for handling unknown labels: the CiteSeer placeholder zero cannot be taken as a proven AI category. The number of components and the mean degree alone do not replace such a count.

A graph can be connected and link many different classes; a fragmented graph can have single-coloured local components. Neither picture by itself determines the quality of a model. Connectivity determines whether paths exist, the depth of the local operator the reachable distance, the features the content of the propagated representations, and the learned weights their transformation. It is useful to relate the differences between datasets to these separate mechanisms, keeping the boundary between describing the data and an experimental result.

## Sources

The [original Planetoid](https://github.com/kimiyoung/planetoid), the [reference GCN loader](https://github.com/tkipf/gcn/blob/master/gcn/utils.py) and the [PyG reader](https://github.com/pyg-team/pytorch_geometric/blob/2.8.0/torch_geometric/io/planetoid.py) explain the format and the conversions. The [current PyG Planetoid documentation](https://pytorch-geometric.readthedocs.io/en/latest/generated/torch_geometric.datasets.Planetoid.html) describes the public interface; its version may differ from the saved run.

The original selections are available in the LINQS archives [CiteSeer](https://linqs-data.soe.ucsc.edu/public/lbc/citeseer.tgz) and [Pubmed-Diabetes](https://linqs-data.soe.ucsc.edu/public/Pubmed-Diabetes.tgz). The notebook cites Sen et al., *Collective Classification in Network Data* (2008), and Namata et al., *Query-driven Active Surveying for Collective Classification* (2012), for context and preparation. GCN propagation is described by Kipf and Welling, [Semi-Supervised Classification with Graph Convolutional Networks](https://arxiv.org/abs/1609.02907), ICLR 2017.
