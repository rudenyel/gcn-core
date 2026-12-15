# gcn-core

Graph convolutional networks for node classification: the contribution of graph structure and the effect of oversmoothing.

The project aims to implement a graph convolutional network (GCN, Kipf & Welling, 2017) from scratch in PyTorch, using sparse matrix operations, and to study it on standard citation graphs (Cora, CiteSeer, PubMed) and Roman-empire:

- comparing the GCN with a multilayer perceptron (MLP) that sees only node features, to estimate the contribution of the graph structure;
- studying how accuracy and the distinguishability of node representations change as the network gets deeper (oversmoothing).

PyTorch Geometric is used to load the datasets and as a reference implementation for checking the custom GCN layer.

This `main` branch contains the notebooks of all stages and the English documentation. Each stage folder holds the notebook of the stage and its study guide (`README.md`). The notebooks are saved with their cell outputs. The saved notebooks of stages 04, 05 and 06 come from runs in Google Colab. The folders for stages 04 and 05 also contain `outputs/` with files written by those runs.

Study guide: [GCN Study Guide: Foundations, Derivation, and Limitations](docs/gcn-study-guide/README.md).

## Completed stages

### 01 – Cora data overview

Inspect the raw files, node features, paper categories, public split, citation links and connected components of Cora, with summary statistics and example neighbourhoods.

- Notebook: [Cora data check](01-cora-baseline/01_cora_data_check.ipynb)
- Study guide: [How Cora is built: from files to a graph](01-cora-baseline/README.md)
- [Open in Colab](https://colab.research.google.com/drive/1aSnxOKviDIXvcYxp-2mX75mObVc6iJ5a)

### 02 – CiteSeer and PubMed data overview

Inspect CiteSeer and PubMed using the public Planetoid splits, compare their features and graph structure, and summarise the three datasets. The CiteSeer analysis distinguishes test nodes outside the largest component from test nodes in components without training nodes.

- Notebook: [CiteSeer and PubMed data check](02-citeseer-pubmed-overview/02_citeseer_pubmed_data_check.ipynb)
- Study guide: [Differences between Cora, CiteSeer and PubMed](02-citeseer-pubmed-overview/README.md)
- [Open in Colab](https://colab.research.google.com/drive/1SWRS49rCZ3_rRd0LlwucmyKv5OMez96O)

### 03 – GCN layer: implementation and checks on small graphs

Implement a custom GCN layer in PyTorch with sparse matrix operations and check it on small artificial graphs against an independent dense calculation, the PyTorch Geometric `GCNConv` layer and numerical derivatives. No dataset is loaded and no model is trained in this stage.

- Notebook: [GCN layer check](03-gcn-layer/03_gcn_layer_check.ipynb)
- Study guide: [The GCN layer: implementation and checks on small graphs](03-gcn-layer/README.md)
- [Open in Colab](https://colab.research.google.com/drive/1FKgFk_neS68xgbTOaJ2efxwzKaGSD2R8)

### 04 – Training a custom two-layer GCN on Cora, CiteSeer and PubMed

Train a custom two-layer GCN on the three Planetoid graphs with five seeds per graph. Select checkpoints only by validation cross-entropy and evaluate test accuracy once per run after restoring the selected checkpoint.

- Notebook: [GCN training](04-gcn-training/04_gcn_training.ipynb)
- Study guide: [Training a two-layer GCN](04-gcn-training/README.md)
- Saved outputs: [outputs](04-gcn-training/outputs)
- [Open in Colab](https://colab.research.google.com/drive/1dyQPVLzw8AttrWTCWKfom3JOh71q7jUK?usp=sharing)

### 05 – Roman-empire and the three Planetoid graphs

Describe the raw features, graph structure, official splits, homophily and class matrix of Roman-empire alongside the three Planetoid graphs. No model is trained or evaluated in this stage.

- Notebook: [Roman-empire overview](05-roman-overview/05_roman_overview.ipynb)
- Study guide: [Roman-empire data overview](05-roman-overview/README.md)
- Saved outputs: [outputs](05-roman-overview/outputs)
- [Open in Colab](https://colab.research.google.com/drive/13dw9O5J5bJWQO0ZFYpzZv9kmnOQJwJXq?usp=drive_link)

### 06 – Comparing a custom GCN with an MLP

Compare a custom two-layer GCN with a two-layer MLP that uses node features alone. The experiment uses five paired seeds per Planetoid graph and ten official Roman-empire splits. In the saved run, the GCN is more accurate in every Planetoid pair, while the MLP is more accurate on every Roman-empire split.

- Notebook: [GCN versus MLP](06-gcn-vs-mlp/06_gcn_vs_mlp.ipynb)
- Study guide: [GCN versus MLP on Cora, CiteSeer, PubMed and Roman-empire](06-gcn-vs-mlp/README.md)
- [Open in Colab](https://colab.research.google.com/github/rudenyel/gcn-core/blob/main/06-gcn-vs-mlp/06_gcn_vs_mlp.ipynb)

## Running in Google Colab

Google Colab is the main way to run the notebooks of all stages; a CPU runtime is sufficient. Each notebook installs what it needs in its first cells.

1. Open the Colab link of the stage.
2. Choose **File → Save a copy in Drive** to work in your own copy.
3. Choose **Runtime → Run all** to run all cells from top to bottom.

Alternatively, a notebook can be run from a downloaded file: download the notebook file from the **Notebook** link of the stage, choose **File → Upload notebook** in Colab and select the downloaded file, select a CPU runtime under **Runtime → Change runtime type**, and then choose **Runtime → Run all**.

## Running locally (optional)

`pyproject.toml` and `uv.lock` define the dependencies for running the notebooks locally. Colab uses its own runtime and the setup cells inside the notebooks, not `uv.lock`, so the two environments are not identical.

1. Install [uv](https://docs.astral.sh/uv/).
2. From the root of the downloaded or cloned project, run:

   ```bash
   uv sync --locked
   ```

3. Open the notebook of a stage in VS Code with the Python and Jupyter extensions.
4. Select the kernel of the project environment `.venv`.
5. Run all cells.

Stages 01, 02 and 04 read the Planetoid graphs; stages 05 and 06 read the Planetoid graphs and Roman-empire, which they obtain through the PyG reader `HeterophilousGraphDataset`. Each reader downloads its missing files on the first run: stages 01 and 02 into `data/Planetoid`, relative to the working directory of the kernel; stage 04 into `data/Planetoid` and stage 05 into `data/Planetoid` and `data/HeterophilousGraphDataset`, below the project root. Stage 06 uses `data/Planetoid` and `data/HeterophilousGraphDataset` relative to the working directory of its kernel. Stage 03 uses small artificial graphs and downloads no dataset.

Running all cells of stage 04 performs 15 final training runs (three graphs with five seeds each); the saved Colab run of this stage took about 44.4 minutes on a CPU runtime, an observed time rather than a guarantee. Stage 05 is a data overview and trains no models. Stage 06 runs 25 pairs (50 training runs), and its saved Colab run took about 146.2 minutes on a CPU.
