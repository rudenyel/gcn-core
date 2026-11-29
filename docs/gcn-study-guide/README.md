# GCN Study Guide: Foundations, Derivation, and Limitations

[English](README.md) | [Русский](README.ru.md) | [Čeština](README.cs.md)

## Purpose

This guide collects the theory behind graph convolutional networks (GCN) used in the gcn-core project: the linear algebra and graph matrices the layer is built from, the neural-network part of the layer, the spatial (message passing) and spectral views, the derivation of the layer formula by Kipf and Welling, the training setting, and the properties and limitations of GCN. All parts use one running example – graph C1 from the stage 03 notebook: five nodes, edges $(0,1)$, $(1,2)$, $(1,3)$, node 4 is isolated.

## Reading order

1. Read chapters 01–08 in order: each chapter relies only on the previous ones and links to the next one.
2. Appendix AB works through one GCN layer on graph C1 with concrete numbers; it can be read after chapter 04 or used as a reference at any point.
3. Appendix AA covers the history of GCN and a walkthrough of the Kipf and Welling (2017) paper; it builds on chapters 06–07.

## Contents

| No. | Document | What it covers |
|---|---|---|
| 01 | [Linear algebra for GCN](01_linear_algebra.md) | matrices, eigenvectors, spectral decomposition |
| 02 | [A graph and its matrices](02_graphs_and_matrices.md) | adjacency, degrees, paths, components, `edge_index` |
| 03 | [Neural network: the forward pass](03_neural_network_forward.md) | linear layer, bias, ReLU, MLP, initialization |
| 04 | [The GCN layer as message passing](04_message_passing.md) | neighbour aggregation, normalization, receptive field, equivariance |
| 05 | [Spectral graph theory](05_spectral_graph_theory.md) | Laplacian, graph frequencies, graph Fourier transform, filters |
| 06 | [Deriving the GCN formula](06_gcn_derivation.md) | from spectral convolution through Chebyshev polynomials to $S=\widetilde D^{-1/2}\widetilde A\widetilde D^{-1/2}$ |
| 07 | [Task and training](07_task_and_training.md) | semi-supervised classification, softmax, cross-entropy, regularization |
| 08 | [Properties and limitations of GCN](08_properties_and_limits.md) | oversmoothing, heterophily, the Weisfeiler–Leman test, related models |
| AA | [Appendix: a history of GCN](AA_gcn_history.md) | methods before GCN, the key optimization, a walkthrough of the Kipf and Welling (2017) paper |
| AB | [Appendix: GCN on the example graph](AB_gcn_on_example.md) | layer diagram, graph C1, matrices $A$, $D$, $S$, a step-by-step layer computation on concrete numbers |

## Project stages referred to in the guide

| Stage | Guide | Notebook |
|---|---|---|
| 01 | [How Cora is built: from files to a graph](../../01-cora-baseline/README.md) | [01_cora_data_check.ipynb](../../01-cora-baseline/01_cora_data_check.ipynb) |
| 02 | [Differences between Cora, CiteSeer and PubMed](../../02-citeseer-pubmed-overview/README.md) | [02_citeseer_pubmed_data_check.ipynb](../../02-citeseer-pubmed-overview/02_citeseer_pubmed_data_check.ipynb) |
| 03 | [The GCN layer: implementation and checks on small graphs](../../03-gcn-layer/README.md) | [03_gcn_layer_check.ipynb](../../03-gcn-layer/03_gcn_layer_check.ipynb) |
