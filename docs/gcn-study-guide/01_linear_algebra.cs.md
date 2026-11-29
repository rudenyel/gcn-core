# 01. Lineární algebra pro GCN

[English](01_linear_algebra.md) | [Русский](01_linear_algebra.ru.md) | [Čeština](01_linear_algebra.cs.md)

[Obsah](README.cs.md) | [02. Graf a jeho matice →](02_graphs_and_matrices.cs.md)

## Mapa kurzu

Teoretické základy GCN jsou rozděleny do osmi částí. Každá se opírá pouze o předchozí.

| Č. | Téma | O čem |
|---|---|---|
| 01 | Lineární algebra | matice, vlastní vektory, spektrální rozklad |
| 02 | [Graf a jeho matice](02_graphs_and_matrices.cs.md) | sousednost, stupně, cesty, komponenty, `edge_index` |
| 03 | [Neuronová síť: dopředný průchod](03_neural_network_forward.cs.md) | lineární vrstva, bias, ReLU, MLP, inicializace |
| 04 | [Vrstva GCN jako předávání zpráv](04_message_passing.cs.md) | agregace sousedů, normalizace, receptivní pole, ekvivariance |
| 05 | [Spektrální teorie grafů](05_spectral_graph_theory.cs.md) | laplacián, frekvence grafu, grafová Fourierova transformace, filtry |
| 06 | [Odvození vzorce GCN](06_gcn_derivation.cs.md) | od spektrální konvoluce přes Čebyševovy polynomy k $S=\widetilde D^{-1/2}\widetilde A\widetilde D^{-1/2}$ |
| 07 | [Úloha a trénování](07_task_and_training.cs.md) | semi-supervizovaná klasifikace, softmax, křížová entropie, regularizace |
| 08 | [Vlastnosti a omezení GCN](08_properties_and_limits.cs.md) | přehlazování, heterofilie, Weisfeilerův–Lemanův test, příbuzné modely |
| AA | [Příloha: historie GCN](AA_gcn_history.cs.md) | metody před GCN, hlavní optimalizace, rozbor článku Kipfa a Wellinga (2017) |
| AB | [Příloha: GCN na výukovém grafu](AB_gcn_on_example.cs.md) | schéma vrstvy, graf C1, matice $A$, $D$, $S$, výpočet vrstvy krok za krokem na konkrétních číslech |

Ve všech částech se používá jeden průběžný příklad – graf C1 z notebooku etapy 03: pět uzlů, hrany $(0,1)$, $(1,2)$, $(1,3)$, uzel 4 je izolovaný.

## Proč tato část

Vrstva GCN je jediný maticový výraz $Z = S X W$. Abychom rozuměli tomu, co dělá, musíme umět číst součin matic „po řádcích“. Abychom rozuměli tomu, **odkud** se vzal (část 06) a proč hluboké GCN vyhlazují příznaky (část 08), potřebujeme vlastní vektory a spektrální rozklad symetrické matice. Tato část shrnuje jen to minimum lineární algebry, které se dále skutečně používá.

## 1. Vektory a matice: konvence

**Vektor** je uspořádaná n-tice čísel. **Matice** je obdélníková tabulka čísel; zápis $M \in \mathbb{R}^{m\times n}$ znamená $m$ řádků a $n$ sloupců, $M_{ij}$ je prvek v řádku $i$ a sloupci $j$.

V grafových neuronových sítích platí konvence: **řádek je objekt (uzel), sloupec je příznak**. Matice příznaků $X \in \mathbb{R}^{N\times F}$ má $N$ řádků (uzlů) a $F$ sloupců (příznaků). Řádek $X_v$ je popis uzlu $v$. Pro Coru $N=2708$, $F=1433$.

Řádkové a sloupcové vektory se liší: je-li $x$ sloupec délky $n$, pak $x^\top$ je řádek. Ve vzorcích, kde se vektor násobí maticí zprava ($x W$), je $x$ řádek.

## 2. Součin matic

### 2.1 Definice

Jestliže $A\in\mathbb{R}^{m\times n}$ a $B\in\mathbb{R}^{n\times p}$, pak $C=AB\in\mathbb{R}^{m\times p}$ a

```math
C_{ij}=\sum_{k=1}^{n}A_{ik}B_{kj}.
```

Vnitřní rozměry se musí shodovat ($n$), vnější dávají rozměr výsledku ($m\times p$). Kontrola rozměrů je nejrychlejší způsob, jak najít chybu ve vzorci: $(N\times F_{\mathrm{in}})\cdot(F_{\mathrm{in}}\times F_{\mathrm{out}}) = N\times F_{\mathrm{out}}$.

### 2.2 Tři způsoby, jak číst součin

1. **Po prvcích**: $C_{ij}$ je skalární součin řádku $i$ matice $A$ a sloupce $j$ matice $B$.
2. **Po řádcích**: řádek $i$ výsledku je lineární kombinace **řádků** $B$ s koeficienty z řádku $i$ matice $A$:
   ```math
   C_i=\sum_k A_{ik} B_k .
   ```
3. **Po sloupcích**: sloupec $j$ výsledku je lineární kombinace **sloupců** $A$ s koeficienty ze sloupce $j$ matice $B$.

Pro GCN je hlavní druhý způsob. Ve výrazu $SH$ je řádek $v$ výsledku roven $\sum_u S_{vu} H_u$: uzel $v$ sbírá řádky ostatních uzlů s vahami $S_{vu}$. Je-li $S_{vu}=0$, uzel $u$ se neúčastní. Celá „grafovost“ vrstvy spočívá v tom, které $S_{vu}$ jsou nenulové.

Ve výrazu $XW$ funguje třetí způsob: každý sloupec $W$ určuje jednu lineární kombinaci vstupních příznaků a ta se aplikuje na každý řádek (uzel) stejně.

### 2.3 Příklad

```math
\begin{pmatrix}1&2\\0&1\end{pmatrix}\begin{pmatrix}3&0\\1&4\end{pmatrix}=\begin{pmatrix}1\cdot3+2\cdot1 & 1\cdot0+2\cdot4\\ 0\cdot3+1\cdot1 & 0\cdot0+1\cdot4\end{pmatrix}=\begin{pmatrix}5&8\\1&4\end{pmatrix}.
```

Po řádcích: první řádek výsledku $=1\cdot(3,0)+2\cdot(1,4)=(5,8)$.

### 2.4 Vlastnosti

- **Asociativita**: $(AB)C=A(BC)$. Proto $(SX)W=S(XW)$ je jedna a táž matice. Pořadí výpočtu ovlivňuje pouze cenu (oddíl 10).
- **Nekomutativita**: obecně $AB\ne BA$ a často jeden ze součinů není kvůli rozměrům vůbec definován.
- **Distributivita**: $A(B+C)=AB+AC$.

## 3. Transpozice a symetrické matice

**Transpozice** zaměňuje řádky a sloupce: $(M^\top)_{ij}=M_{ji}$. Pravidlo pro součin:

```math
(AB)^\top=B^\top A^\top
```

(pořadí se obrací). Neustále se objevuje ve vzorcích gradientů, například $\partial L/\partial W=(SX)^\top R$ z průvodce etapou 03.

Matice je **symetrická**, jestliže $M=M^\top$, tedy $M_{ij}=M_{ji}$. Matice sousednosti neorientovaného grafu je symetrická; normalizovaná matice $S$ vrstvy GCN také. Symetrie není ozdoba: právě ona zaručuje dobré spektrální vlastnosti (oddíl 6).

## 4. Zvláštní matice

### 4.1 Jednotková matice

$I$ je čtvercová matice s jedničkami na diagonále a nulami mimo ni. $IM=MI=M$. V GCN $\widetilde A=A+I$ přidává každému uzlu spojení se sebou samým.

### 4.2 Diagonální matice

$D=\mathrm{diag}(d_1,\dots,d_n)$ má nenulové prvky pouze na diagonále. Násobení touto maticí je velmi jednoduché:

- **zleva** $DM$ násobí řádek $i$ matice $M$ číslem $d_i$;
- **zprava** $MD$ násobí sloupec $j$ číslem $d_j$.

Mocnina diagonální matice se počítá po prvcích: $D^{k}=\mathrm{diag}(d_1^{k},\dots,d_n^{k})$, včetně $D^{-1/2}=\mathrm{diag}(1/\sqrt{d_1},\dots,1/\sqrt{d_n})$ (pokud jsou všechna $d_i>0$).

Odtud ihned plyne vzorec pro prvek normalizované matice:

```math
\left(D^{-1/2}AD^{-1/2}\right)_{ij}=\frac{1}{\sqrt{d_i}} A_{ij} \frac{1}{\sqrt{d_j}}.
```

Levý činitel škáluje řádek $i$, pravý sloupec $j$. To je přesně $S_{vu}=\widetilde A_{vu}/\sqrt{\widetilde d_v\widetilde d_u}$ z notebooku etapy 03.

### 4.3 Permutační matice

**Permutační matice** $P$ vzniká z $I$ permutací řádků. V každém řádku i každém sloupci je právě jedna jednička. Vlastnosti:

- $PX$ permutuje řádky $X$;
- $P^\top P=PP^\top=I$, tedy $P^{-1}=P^\top$;
- $PMP^\top$ permutuje současně řádky i sloupce $M$ touž permutací.

Poslední vlastnost je matematický zápis přečíslování uzlů grafu: $A'=PAP^\top$. Na ní je postavena kontrola C8 (ekvivariance vůči permutaci, část 04).

## 5. Vlastní vektory a vlastní čísla

### 5.1 Definice

Nenulový vektor $u$ se nazývá **vlastní vektor** čtvercové matice $M$, jestliže

```math
Mu=\lambda u
```

pro nějaké číslo $\lambda$, které se nazývá **vlastní číslo**. Význam: matice působí na tento směr jako prosté natažení (nebo stlačení, nebo zrcadlení při $\lambda<0$), aniž by jej otáčela.

Množina všech vlastních čísel se nazývá **spektrum** matice. Odtud slovo „spektrální“ ve všech následujících částech.

### 5.2 Příklad

```math
M=\begin{pmatrix}2&1\\1&2\end{pmatrix}.
```

- $u_1=\tfrac{1}{\sqrt2}(1,1)^\top$: $Mu_1=\tfrac{1}{\sqrt2}(3,3)^\top=3u_1$, tedy $\lambda_1=3$.
- $u_2=\tfrac{1}{\sqrt2}(1,-1)^\top$: $Mu_2=\tfrac{1}{\sqrt2}(1,-1)^\top=1\cdot u_2$, tedy $\lambda_2=1$.

Směr „oba stejné“ se zesiluje třikrát, směr „opačné“ se zachovává. Pro graf ze dvou spojených uzlů s maticí sousednosti $A=\begin{pmatrix}0&1\\1&0\end{pmatrix}$ je to $M=A+2I$: hodnota v samotném uzlu s vahou 2 plus hodnota souseda. (Pro srovnání, $A+I=\begin{pmatrix}1&1\\1&1\end{pmatrix}$ má vlastní čísla 2 a 0.) Souhlasný signál se zesiluje víc než nesouhlasný. To je první náznak toho, že grafové operace fungují jako filtr, který signál vyhlazuje.

Vlastní čísla se hledají z rovnice $\det(M-\lambda I)=0$ (charakteristický polynom); pro matice větší než $3\times3$ se počítají numericky (`numpy.linalg.eigh`, `torch.linalg.eigh`).

## 6. Spektrální věta pro symetrické matice

To je hlavní věta celé části.

> Je-li $M$ reálná symetrická matice $n\times n$, pak
> 1. všechna její vlastní čísla jsou reálná;
> 2. lze zvolit $n$ vlastních vektorů $u_1,\dots,u_n$, které jsou po dvou ortogonální a mají jednotkovou délku (ortonormální báze);
> 3. $M=U\Lambda U^\top$, kde sloupce $U$ jsou tyto vektory a $\Lambda=\mathrm{diag}(\lambda_1,\dots,\lambda_n)$.

Matice $U$ je **ortogonální**: $U^\top U=UU^\top=I$. Zápis $M=U\Lambda U^\top$ se nazývá **spektrální rozklad**. Ekvivalentní tvar:

```math
M=\sum_{i=1}^{n}\lambda_i u_iu_i^\top .
```

### 6.1 Jak to číst

Libovolný vektor $x$ lze rozložit do vlastních vektorů:

```math
x=\sum_i c_i u_i,\qquad c=U^\top x\quad(c_i=u_i^\top x).
```

Působení matice je pak prostě vynásobení každé souřadnice jejím vlastním číslem:

```math
Mx=\sum_i \lambda_i c_i u_i .
```

Tři kroky: **přejít do báze vlastních vektorů** ($U^\top x$), **vynásobit souřadnice čísly $\lambda_i$** ($\Lambda$), **vrátit se zpět** ($U$). V části 05 dostane první krok jméno „grafová Fourierova transformace“ a v části 06 bude celá konvoluce na grafu definována právě takto.

## 7. Funkce matice

Z $M=U\Lambda U^\top$ a $U^\top U=I$ plyne

```math
M^2=U\Lambda U^\top U\Lambda U^\top=U\Lambda^2U^\top,\qquad M^k=U\Lambda^kU^\top .
```

Tedy pro libovolný polynom $p(t)=\theta_0+\theta_1t+\dots+\theta_Kt^K$

```math
p(M)=\theta_0I+\theta_1M+\dots+\theta_KM^K=U p(\Lambda) U^\top,
```

kde $p(\Lambda)=\mathrm{diag}(p(\lambda_1),\dots,p(\lambda_n))$. **Polynom matice působí na každý vlastní směr jako tentýž polynom vlastního čísla.** To je klíč k části 06: polynomiální filtr lze aplikovat bez výpočtu vlastních vektorů, stačí několikrát násobit maticí $M$.

### 7.1 Mocniny matice a dominantní směr

Příklad z 5.2: $x=(1,0)^\top=\tfrac{1}{\sqrt2}(u_1+u_2)$. Pak

```math
M^kx=\tfrac{1}{\sqrt2}\left(3^ku_1+1^ku_2\right)=\tfrac12\left(3^k+1,\;3^k-1\right)^\top .
```

Pro $k=1$: $(2,1)$; pro $k=5$: $(122,121)$. S rostoucím $k$ míří vektor stále více podél $u_1$, směru s největším $|\lambda|$, a jeho délka roste jako $3^k$. Dva závěry, které budou později potřeba:

- je-li největší $|\lambda|$ větší než 1 a má-li vektor nenulovou složku podél příslušného vlastního směru, opakované násobení vektor nafukuje; jsou-li všechna $|\lambda|<1$, tlumí jej (část 06: proč je potřeba renormalization trick);
- je-li $\lambda=1$ jediné vlastní číslo s největší absolutní hodnotou, opakované násobení převádí vektor na jediný směr (část 08: přehlazování). Je-li naopak jediná dominantní hodnota rovna $-1$, složka podél ní neutlumuje, ale v každém kroku mění znaménko: vektor osciluje, místo aby konvergoval.

## 8. Kvadratická forma a pozitivní semidefinitnost

Pro symetrickou $M$ a vektor $x$ se číslo

```math
x^\top Mx=\sum_{i,j}M_{ij}x_ix_j
```

nazývá **kvadratická forma**. Ve spektrální bázi vypadá jednoduše: $x^\top Mx=\sum_i\lambda_ic_i^2$.

Matice je **pozitivně semidefinitní** (PSD), jestliže $x^\top Mx\ge0$ pro každé $x$. Pro symetrickou matici je to ekvivalentní tomu, že všechna $\lambda_i\ge0$. Laplacián grafu (část 05) je PSD matice a jeho kvadratická forma měří, jak silně se signál mění mezi sousedy.

**Rayleighův podíl** $\dfrac{x^\top Mx}{x^\top x}$ leží vždy mezi nejmenším a největším vlastním číslem; minimum se nabývá na vlastním vektoru s $\lambda_{\min}$, maximum na vlastním vektoru s $\lambda_{\max}$. V části 05 to dává interpretaci: vlastní vektory laplaciánu s malými $\lambda$ jsou „nejhladší“ signály na grafu.

## 9. Norma a spektrální poloměr

**Délka** (eukleidovská norma) vektoru: $\lVert x\rVert=\sqrt{\sum_ix_i^2}$. Pro symetrickou $M$

```math
\lVert Mx\rVert\le\rho(M) \lVert x\rVert,\qquad\rho(M)=\max_i|\lambda_i|,
```

kde $\rho(M)$ je **spektrální poloměr**. Leží-li spektrum v $[-1,1]$, násobení maticí $M$ nikdy nezvětšuje délku vektoru. Spektrum matice $S$ vrstvy GCN leží v $(-1,1]$ (část 06), proto opakované použití $S$ nevede k explozi hodnot.

## 10. Řídké matice

Matice je **řídká**, jestliže jsou téměř všechny její prvky nulové. **nnz** (number of non-zeros) je počet nenulových prvků. Pro graf C1 má matice $S$ rozměru $5\times5$ 11 nenulových prvků z 25; pro Coru by to bylo $13264$ z $\approx7{,}3$ mil.

Formát **COO** (coordinate) ukládá pouze trojice „řádek, sloupec, hodnota“. Součin řídké $S$ s hustou $H\in\mathbb{R}^{N\times F}$ vyžaduje řádově $\mathrm{nnz}(S)\cdot F$ operací místo $N^2F$ pro hustou. Právě proto GCN škáluje lineárně s počtem hran.

Cena volby pořadí $(SX)W$ nebo $S(XW)$: husté $XW$ stojí $\sim NF_{\mathrm{in}}F_{\mathrm{out}}$, řídké násobení $\sim\mathrm{nnz}(S)\cdot(\text{počet sloupců})$. Je-li $F_{\mathrm{out}}<F_{\mathrm{in}}$, je výhodnější nejprve $XW$: po grafu se předává méně sloupců.

## 11. Souvislost s projektem

| Pojem | Kde se vyskytuje v notebooku etapy 03 |
|---|---|
| řádkové čtení $SH$ | ručně spočtený řádek $z_1=\tfrac14h_1+\tfrac1{\sqrt8}(h_0+h_2+h_3)$ v C1 |
| asociativita | implementace počítá $S(XW)$, vzorec článku je zapsán jako $(SX)W$ |
| diagonální normalizace | $S_{vu}=\widetilde A_{vu}/\sqrt{\widetilde d_v\widetilde d_u}$ |
| transpozice | `lin.weight` v PyG ukládá $W^\top$; gradienty C3 |
| permutační matice | C8: $S'=PSP^\top$, $Z'=PZ$ |
| řídkost, COO | `torch.sparse_coo_tensor`, `torch.sparse.mm`, nnz 11 |

## Otázky k samostatnému ověření

1. Jaký rozměr má $S(XW)$, je-li $S$ $5\times5$, $X$ $5\times3$, $W$ $3\times2$?
2. Řádek 1 matice $S$ grafu C1 je $(0{,}354;\ 0{,}25;\ 0{,}354;\ 0{,}354;\ 0)$. Které řádky $H$ se účastní řádku 1 součinu $SH$ a s jakými vahami?
3. Čemu se rovná $(XW)^\top$ vyjádřené pomocí $X^\top$ a $W^\top$?
4. Co dělá násobení matice diagonální maticí zleva a zprava?
5. Proč lze u symetrické matice mluvit o „souřadnicích v bázi vlastních vektorů“ bez ztráty informace?
6. Matice má vlastní čísla $1$, $0{,}5$, $-0{,}25$. Co se stane se složkami vektoru podél odpovídajících směrů po 10 násobeních?
7. Jak spočítat $p(M)=2I-3M+M^2$, je-li znám spektrální rozklad $M$?
8. Proč je kvadratická forma PSD matice nezáporná?
9. Kolik operací přibližně vyžaduje $SH$ pro řídkou $S$ s nnz $=13264$ a $H$ šířky 16?

## Odpovědi

1. $5\times2$: $XW$ má rozměr $5\times2$, násobení maticí $5\times5$ jej zachovává.
2. Řádky $H_0$, $H_2$, $H_3$ s vahou $1/\sqrt8\approx0{,}354$ a $H_1$ s vahou $1/4$; $H_4$ se neúčastní.
3. $(XW)^\top=W^\top X^\top$.
4. Zleva škáluje řádky, zprava škáluje sloupce.
5. Podle spektrální věty tvoří vlastní vektory ortonormální bázi: $c=U^\top x$ a $x=Uc$ jednoznačně převádějí vektor tam i zpět.
6. Složka s $\lambda=1$ se zachová, složka s $0{,}5$ se zmenší $2^{10}\approx1000$ krát, složka s $-0{,}25$ se zmenší přibližně $10^6$ krát (a znaménko se bude v každém kroku střídat).
7. $p(M)=U \mathrm{diag}(2-3\lambda_i+\lambda_i^2) U^\top$.
8. $x^\top Mx=\sum_i\lambda_ic_i^2$ a všechna $\lambda_i\ge0$ i $c_i^2\ge0$.
9. Řádově $13264\cdot16\approx2{,}1\cdot10^5$ násobení a sčítání.

## Zdroje

- G. Strang, *Introduction to Linear Algebra* a kurz MIT 18.06: <https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/>
- 3Blue1Brown, *Essence of Linear Algebra* (názorná videa o maticích a vlastních vektorech): <https://www.3blue1brown.com/topics/linear-algebra>
- I. Goodfellow, Y. Bengio, A. Courville, *Deep Learning*, kapitola 2: <https://www.deeplearningbook.org/contents/linear_algebra.html>

---

[Obsah](README.cs.md) | [02. Graf a jeho matice →](02_graphs_and_matrices.cs.md)
