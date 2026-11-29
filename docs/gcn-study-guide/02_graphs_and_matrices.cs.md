# 02. Graf a jeho matice

[English](02_graphs_and_matrices.md) | [Русский](02_graphs_and_matrices.ru.md) | [Čeština](02_graphs_and_matrices.cs.md)

[Obsah](README.cs.md) | [← 01. Lineární algebra](01_linear_algebra.cs.md) | [03. Neuronová síť: dopředný průchod →](03_neural_network_forward.cs.md)

## Proč tato část

GCN nepracuje s „obrázkem“ grafu, ale s jeho maticemi. Tato část převádí intuitivní pojmy (sousedé, souvislost, vzdálenost) do jazyka matic $A$, $D$, $\widetilde A$ a ukazuje, že mocniny matice sousednosti popisují sledy v grafu. Odtud v části 04 vyplyne receptivní pole vrstvy a v části 05 laplacián.

Z části 01 je potřeba: součin matic po řádcích, diagonální matice, permutační matice.

## 1. Graf

**Graf** $G=(V,E)$ je množina **uzlů** (vrcholů) $V$ a množina **hran** (spojení) $E$ mezi nimi. Počet uzlů se značí $N=|V|$. Uzly se číslují $0,1,\dots,N-1$.

V Coře je uzel vědecký článek a hrana citace jednoho článku jiným. Citace je svým významem orientovaná, ale v datech Planetoid je každé spojení zapsáno v obou směrech a graf se považuje za neorientovaný.

### 1.1 Druhy grafů

| Druh | Co znamená | V projektu |
|---|---|---|
| **neorientovaný** | spojení $u$–$v$ je symetrické | ano |
| **orientovaný** | hrana $u\to v$ neznamená $v\to u$ | odmítnut kontraktem vrstvy |
| **vážený** | hrana má číselnou váhu | nepodporuje se |
| **prostý** | žádné smyčky ani opakované hrany | ano |
| **smyčka** | hrana uzlu se sebou samým | ve vstupu se odstraňují, poté se přidává právě jedna |
| **multihrana** | několik hran mezi jednou dvojicí | opakování se počítají jako jedna hrana |

### 1.2 Průběžný příklad: graf C1

$N=5$, hrany $(0,1)$, $(1,2)$, $(1,3)$. Uzel 1 je střed („hub“) se třemi sousedy, uzly 0, 2, 3 jsou listy, uzel 4 je izolovaný.

```
  0       2
   \     /
    \   /
      1        4
      |
      3
```

## 2. Sousedé a stupeň

**Sousedé** uzlu $v$ jsou množina $\mathcal N(v)$ uzlů, které jsou s ním spojeny hranou. **Stupeň** $d_v=|\mathcal N(v)|$ je počet sousedů.

V C1: $\mathcal N(1)=\{0,2,3\}$, stupně $d=[1,3,1,1,0]$.

**Lemma o podávání rukou**: $\sum_vd_v=2\lvert E\rvert$, protože každá neorientovaná hrana přispívá jedničkou oběma koncům. V C1: $1+3+1+1+0=6=2\cdot3$.

**Izolovaný uzel** je uzel stupně 0. Nemá sousedy, ale má vlastní příznaky a vrstva GCN je i nadále transformuje.

## 3. Sledy, vzdálenosti, komponenty

**Sled** (walk) délky $k$ je posloupnost uzlů $v_0,v_1,\dots,v_k$, v níž jsou po sobě jdoucí uzly spojeny hranami; uzly se mohou opakovat. **Cesta** je sled bez opakování uzlů. **Vzdálenost** $\mathrm{dist}(u,v)$ je délka nejkratší cesty.

**$k$-okolí** uzlu $v$ tvoří všechny uzly ve vzdálenosti nejvýše $k$. V C1 je 1-okolí uzlu 0 $\{0,1\}$, 2-okolí $\{0,1,2,3\}$.

Graf je **souvislý**, jestliže mezi libovolnými dvěma uzly existuje cesta. Maximální souvislé části grafu se nazývají **komponenty souvislosti**. V C1 jsou dvě komponenty: $\{0,1,2,3\}$ a $\{4\}$. Izolovaný uzel je samostatná komponenta o jednom uzlu.

Informace se v GCN předává pouze po hranách, proto uzly různých komponent nikdy neovlivňují výstupy jeden druhého v dopředném průchodu (kontrola C6).

## 4. Matice sousednosti

**Matice sousednosti** $A\in\{0,1\}^{N\times N}$:

```math
A_{vu}=\begin{cases}1,&\text{jsou-li }u\text{ a }v\text{ spojeny},\\0,&\text{jinak.}\end{cases}
```

Konvence projektu (i PyG): **řádek je příjemce, sloupec je zdroj**. Pak řádek $v$ součinu $AX$ sbírá to, co přichází do $v$. Pro neorientovaný graf $A=A^\top$ a tato konvence výsledek neovlivňuje, pro orientovaný by jej však ovlivňovala.

Pro C1:

```math
A=\begin{pmatrix}0&1&0&0&0\\1&0&1&1&0\\0&1&0&0&0\\0&1&0&0&0\\0&0&0&0&0\end{pmatrix}.
```

Vlastnosti, které jsou vidět ihned:

- je symetrická (graf je neorientovaný);
- diagonála je nulová (žádné smyčky);
- součet řádku $v$ je roven stupni $d_v$: $d=A\mathbf 1$, kde $\mathbf 1$ je vektor jedniček;
- řádek izolovaného uzlu je celý nulový.

### 4.1 Matice stupňů

$D=\mathrm{diag}(d_0,\dots,d_{N-1})$. Pro C1 $D=\mathrm{diag}(1,3,1,1,0)$. Izolovaný uzel má $d=0$, proto pro něj $D^{-1/2}$ není definována. To je jeden z důvodů, proč GCN nejprve přidává smyčky.

### 4.2 Matice s vlastními spojeními

```math
\widetilde A=A+I,\qquad\widetilde d_v=\sum_u\widetilde A_{vu}=d_v+1,\qquad\widetilde D=\mathrm{diag}(\widetilde d).
```

Pro C1 $\widetilde d=[2,4,2,2,1]$. Všechny stupně jsou alespoň 1 a $\widetilde D^{-1/2}$ je vždy definována.

Důležitá konvence: „stupeň se smyčkou“ je zde **součet řádku matice** a jednička na diagonále se počítá jednou. V klasické teorii grafů smyčka někdy přidává ke stupni 2; v GCN se používá právě součet řádku.

## 5. Násobení maticí $A$: součet přes sousedy

Je-li $x$ sloupec, kde $x_u$ je číslo zapsané v uzlu $u$ (signál na grafu), pak

```math
(Ax)_v=\sum_uA_{vu}x_u=\sum_{u\in\mathcal N(v)}x_u .
```

Násobení maticí $A$ nahrazuje hodnotu v každém uzlu součtem hodnot sousedů. **Hodnota signálu v samotném uzlu se přitom ztrácí** – proto GCN používá $\widetilde A=A+I$:

```math
(\widetilde Ax)_v=x_v+\sum_{u\in\mathcal N(v)}x_u .
```

Pro matici příznaků $X$ se totéž děje s každým řádkem jako celkem: $(AX)_v=\sum_{u\in\mathcal N(v)}X_u$.

## 6. Mocniny matice sousednosti a sledy

**Tvrzení.** $(A^k)_{vu}$ je rovno počtu sledů délky $k$ z $u$ do $v$.

Proč: $(A^2)_{vu}=\sum_wA_{vw}A_{wu}$ a sčítanec je roven 1 právě tehdy, když existuje krok $u\to w$ a krok $w\to v$. Dále indukcí.

Pro C1:

```math
A^2=\begin{pmatrix}1&0&1&1&0\\0&3&0&0&0\\1&0&1&1&0\\1&0&1&1&0\\0&0&0&0&0\end{pmatrix},\qquad (A^3)_{10}=3 .
```

Jak to číst:

- $(A^2)_{11}=3$: z uzlu 1 se do něj lze za dva kroky vrátit třemi sledy ($1\to0\to1$, $1\to2\to1$, $1\to3\to1$); na diagonále $A^2$ jsou stupně;
- $(A^2)_{02}=1$: sled $2\to1\to0$, listy se „vidí“ navzájem přes střed;
- $(A^2)_{01}=0$: z 1 do 0 neexistuje sled délky přesně 2 (graf C1 je bipartitní, oddíl 8);
- $(A^3)_{10}=3$: sledy $0\to1\to0\to1$, $0\to1\to2\to1$, $0\to1\to3\to1$.

**Důsledek pro okolí.** $(\widetilde A^k)_{vu}\ne0$ právě tehdy, když $\mathrm{dist}(u,v)\le k$: smyčky umožňují „stát na místě“ a sled délky přesně $k$ se smyčkami nahrazuje libovolnou cestu délky $\le k$. Totéž platí pro $S^k$, protože $S$ má stejný vzor nenulových prvků jako $\widetilde A$. Proto $L$ vrstev GCN pokrývá $L$-okolí uzlu (část 04).

## 7. Jak je graf uložen v kódu

| Reprezentace | Co ukládá | Paměť |
|---|---|---|
| hustá matice $A$ | všech $N^2$ buněk | $O(N^2)$ |
| seznam sousedů | pro každý uzel – jeho sousedy | $O(N+\lvert E\rvert)$ |
| seznam hran `edge_index` | tenzor $2\times E$ dvojic (zdroj, příjemce) | $O(\lvert E\rvert)$ |
| řídká COO | souřadnice a hodnoty nenulových prvků | $O(\mathrm{nnz})$ |

`edge_index` grafu C1:

```
[[0, 1, 1, 2, 1, 3],   # zdroj
 [1, 0, 2, 1, 3, 1]]   # příjemce
```

Šest sloupců – po dvou směrech pro každé ze tří spojení. Sloupec $(u,v)$ odpovídá prvku $A_{vu}$. V Coře má `edge_index` 10 556 sloupců, tedy 5 278 neorientovaných spojení. (V tabulce článku Kipfa a Wellinga je pro Coru uvedeno 5 429 hran; v etapě 01 se projekt opírá o skutečně načtená data.)

## 8. Bipartitní grafy

Graf je **bipartitní**, jestliže lze jeho uzly rozdělit do dvou skupin tak, že každá hrana spojuje uzly z různých skupin. Komponenta $\{0,1,2,3\}$ grafu C1 je bipartitní: skupiny $\{1\}$ a $\{0,2,3\}$. Cesta je také bipartitní graf.

V bipartitním grafu má sled mezi uzly téže skupiny vždy sudou délku a mezi různými skupinami lichou. Proto má $A^2$ pro C1 nuly na místech hran. V části 05 se bipartitnost projeví ve spektru: normalizovaný laplacián bipartitní komponenty má vlastní číslo přesně 2. Smyčky $A+I$ bipartitnost ruší – a to je jeden z důvodů, proč renormalization trick zlepšuje spektrum (část 06).

## 9. Přečíslování uzlů a izomorfismus

Číslo uzlu je jen pozice v tenzorech, nikoli vlastnost článku. Přečíslování je dáno permutační maticí $P$:

```math
A'=PAP^\top,\qquad X'=PX .
```

Dva grafy se nazývají **izomorfní**, jestliže jeden vznikne z druhého přečíslováním. Každý rozumný grafový model musí pro izomorfní grafy dávat „stejné“ odpovědi až na totéž přečíslování (část 04, ekvivariance). Otázka, zda model dokáže **rozlišit** neizomorfní grafy, je otázkou jeho vyjadřovací síly (část 08, Weisfeilerův–Lemanův test).

## 10. Data Planetoid v těchto pojmech

| Označení | Cora | CiteSeer | PubMed |
|---|---|---|---|
| $N$ (uzlů) | 2 708 | 3 327 | 19 717 |
| $F$ (příznaků) | 1 433 | 3 703 | 500 |
| tříd | 7 | 6 | 3 |

Graf určuje $A$, příznaky $X\in\mathbb R^{N\times F}$, štítky jsou vektor tříd. Podrobně jsou tato data rozebrána v průvodcích etapami 01–02.

## 11. Souvislost s projektem

| Pojem | Kde se vyskytuje |
|---|---|
| `edge_index`, zdroj/příjemce | oddíl 2.1 průvodce etapou 03, kontrakt grafu |
| smyčky, opakování, symetrie | `canonical_edge_index`, kontrola C7 |
| $\widetilde A$, $\widetilde d$ | `normalized_adjacency`, kontrola C1 |
| komponenty, izolované uzly | kontrola C6, explicitní $N$ |
| přečíslování | kontrola C8 |
| receptivní pole přes $A^k$ | oddíl 9.1 průvodce etapou 01 |

## Otázky k samostatnému ověření

1. Kolik sloupců má `edge_index` neorientovaného prostého grafu se 7 spojeními?
2. Proč se počet uzlů předává vrstvě explicitně a nepočítá se jako největší index plus jedna?
3. Čemu se rovná součet řádku $v$ matice $\widetilde A$?
4. Co znamená $(A^2)_{02}=1$ v grafu C1?
5. Které uzly budou ve 2-okolí uzlu 4 v grafu C1?
6. Proč je $(\widetilde A^2)_{01}\ne0$, přestože $(A^2)_{01}=0$?
7. Proč pro izolovaný uzel není definována $D^{-1/2}$, ale $\widetilde D^{-1/2}$ ano?
8. Je graf-trojúhelník bipartitní?
9. Jak zapsat přečíslování uzlů pro matici sousednosti a pro matici příznaků?

## Odpovědi

1. 14 – po dvou směrech pro každé spojení.
2. Izolované uzly s největšími čísly se v `edge_index` nevyskytují a ztratily by se (kontrola C6).
3. $\widetilde d_v=d_v+1$.
4. Existuje právě jeden sled délky 2 z uzlu 2 do uzlu 0 – přes střed 1.
5. Pouze samotný uzel 4: nemá sousedy.
6. $(\widetilde A^2)_{01}=\sum_w\widetilde A_{0w}\widetilde A_{w1}$ zahrnuje sledy se smyčkou, například $1\to1\to0$ a $1\to0\to0$.
7. $d=0$ vede k dělení nulou; po přidání smyčky $\widetilde d=1$.
8. Ne: obsahuje cyklus liché délky 3, jeho uzly nelze rozdělit do dvou skupin.
9. $A'=PAP^\top$, $X'=PX$.

## Zdroje

- W. L. Hamilton, *Graph Representation Learning*, kapitoly 1–2 (volně dostupná kniha): <https://www.cs.mcgill.ca/~wlh/grl_book/>
- M. Newman, *Networks*, Oxford University Press, kapitoly o maticové reprezentaci grafů.
- T. N. Kipf, M. Welling, *Semi-Supervised Classification with Graph Convolutional Networks*, ICLR 2017, tabulka 1: <https://arxiv.org/abs/1609.02907>
- Průvodci etapami 01–03 projektu gcn-core.

---

[Obsah](README.cs.md) | [← 01. Lineární algebra](01_linear_algebra.cs.md) | [03. Neuronová síť: dopředný průchod →](03_neural_network_forward.cs.md)
