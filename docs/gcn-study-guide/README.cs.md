# Studijní příručka ke GCN: základy, odvození a omezení

[English](README.md) | [Русский](README.ru.md) | [Čeština](README.cs.md)

## Cíl

Příručka shrnuje teorii grafových konvolučních sítí (GCN), o kterou se opírá projekt gcn-core: lineární algebru a matice grafu, z nichž se vrstva skládá, neuronovou část vrstvy, prostorový pohled (předávání zpráv) a spektrální pohled, odvození vzorce vrstvy Kipfa a Wellinga, formulaci trénování a také vlastnosti a omezení GCN. Ve všech částech se používá jeden průběžný příklad – graf C1 z notebooku etapy 03: pět uzlů, hrany $(0,1)$, $(1,2)$, $(1,3)$, uzel 4 je izolovaný.

## Pořadí čtení

1. Kapitoly 01–08 čtěte popořadě: každá se opírá jen o předchozí a odkazuje na následující.
2. Příloha AB rozebírá krok za krokem jednu vrstvu GCN na grafu C1 na konkrétních číslech; lze ji číst po kapitole 04 nebo ji kdykoli použít jako referenci.
3. Příloha AA je věnována historii GCN a rozboru článku Kipfa a Wellinga (2017); opírá se o kapitoly 06–07.

## Obsah

| Č. | Dokument | O čem |
|---|---|---|
| 01 | [Lineární algebra pro GCN](01_linear_algebra.cs.md) | matice, vlastní vektory, spektrální rozklad |
| 02 | [Graf a jeho matice](02_graphs_and_matrices.cs.md) | sousednost, stupně, cesty, komponenty, `edge_index` |
| 03 | [Neuronová síť: dopředný průchod](03_neural_network_forward.cs.md) | lineární vrstva, bias, ReLU, MLP, inicializace |
| 04 | [Vrstva GCN jako předávání zpráv](04_message_passing.cs.md) | agregace sousedů, normalizace, receptivní pole, ekvivariance |
| 05 | [Spektrální teorie grafů](05_spectral_graph_theory.cs.md) | laplacián, frekvence grafu, grafová Fourierova transformace, filtry |
| 06 | [Odvození vzorce GCN](06_gcn_derivation.cs.md) | od spektrální konvoluce přes Čebyševovy polynomy k $S=\widetilde D^{-1/2}\widetilde A\widetilde D^{-1/2}$ |
| 07 | [Úloha a trénování](07_task_and_training.cs.md) | semi-supervizovaná klasifikace, softmax, křížová entropie, regularizace |
| 08 | [Vlastnosti a omezení GCN](08_properties_and_limits.cs.md) | přehlazování, heterofilie, Weisfeilerův–Lemanův test, příbuzné modely |
| AA | [Příloha: historie GCN](AA_gcn_history.cs.md) | metody před GCN, hlavní optimalizace, rozbor článku Kipfa a Wellinga (2017) |
| AB | [Příloha: GCN na výukovém grafu](AB_gcn_on_example.cs.md) | schéma vrstvy, graf C1, matice $A$, $D$, $S$, výpočet vrstvy krok za krokem na konkrétních číslech |

## Etapy projektu, na které příručka odkazuje

| Etapa | Průvodce | Notebook |
|---|---|---|
| 01 | [Jak je sestavena Cora: od souborů ke grafu](../../01-cora-baseline/01_cora_data_check.cs.md) | [01_cora_data_check.ipynb](../../01-cora-baseline/01_cora_data_check.ipynb) |
| 02 | [Rozdíly mezi Cora, CiteSeer a PubMed](../../02-citeseer-pubmed-overview/02_citeseer_pubmed_data_check.cs.md) | [02_citeseer_pubmed_data_check.ipynb](../../02-citeseer-pubmed-overview/02_citeseer_pubmed_data_check.ipynb) |
| 03 | [Vrstva GCN: implementace a kontroly na malých grafech](../../03-gcn-layer/03_gcn_layer_check.cs.md) | [03_gcn_layer_check.ipynb](../../03-gcn-layer/03_gcn_layer_check.ipynb) |
