# Příloha AA. Historie GCN

[English](AA_gcn_history.md) | [Русский](AA_gcn_history.ru.md) | [Čeština](AA_gcn_history.cs.md)

[Obsah](README.cs.md) | [01. Mapa kurzu](01_linear_algebra.cs.md) | [06. Odvození vzorce GCN](06_gcn_derivation.cs.md) | [07. Úloha a trénování](07_task_and_training.cs.md)

## Proč tato příloha

Hlavní průvodce (části 01–08) rozebírá teorii GCN podle témat. Tato příloha odpovídá na dvě jiné otázky: **jak** se ke GCN došlo – jaké metody práce s grafy existovaly dříve a proč se pro velké grafy nehodily – a **co přesně** bylo uděláno v článku Kipfa a Wellinga (2017), díky němuž se GCN stala standardní vrstvou neuronové sítě. První část je historie, druhá rozbor článku: obsah, výsledky, omezení a to, co článek netvrdí.

# Část I. Jak vznikla GCN

## 1. V čem byl hlavní problém

Reprezentovat graf maticí sousednosti, a tedy i tenzorem, se umělo dávno před GCN. Neuronové sítě na grafech také už existovaly. Hlavní potíž byla jinde: **pomocí čeho** se počítala konvoluce na grafu. Spektrální konvoluční sítě definovaly konvoluci přes **úplnou** bázi vlastních vektorů laplaciánu – hustou matici $U$ rozměru $N\times N$. Tu je třeba spočítat (řádově $N^3$ operací), uložit ($N^2$ čísel) a při každém průchodu jí násobit signál (řádově $N^2$ operací). (Metody, které potřebují jen několik vlastních vektorů, úplnou bázi nepotřebují – viz oddíl 2.1.)

Rozhodující postup – nahradit funkci vlastních čísel **polynomem samotné řídké matice** – se objevil před Kipfem a Wellingem (Hammond a spol., 2011; Defferrard a spol., 2016). Kipf a Welling dovedli tento postup na hranici, odstranili zesilování normy v grafovém operátoru a z výsledku udělali jednoduchou vrstvu.

### Chronologie

| Roky | Směr | Práce | Omezení |
|---|---|---|---|
| 2000–2006 | spektrální a grafové metody ML | spektrální shlukování, Laplacian eigenmaps, šíření štítků, manifold regularization | různá omezení: samostatné fáze bez učení reprezentací, jen graf bez příznaků nebo jádrová matice $N\times N$ |
| 2005–2009 | první grafové neuronové sítě | Gori a spol.; Scarselli a spol. | iterace k pevnému bodu, drahé a obtížné trénování |
| 2011 | zpracování signálů na grafech | Hammond a spol. | aproximace Čebyševovými polynomy – bez vlastního rozkladu |
| 2014 | spektrální CNN | Bruna a spol. | vlastní rozklad, $N$ parametrů na filtr, nelokálnost |
| 2014–2016 | embeddingy uzlů | DeepWalk, LINE, node2vec, Planetoid | DeepWalk, LINE, node2vec: dvě fáze, bez příznaků; Planetoid: příznaky a štítky, ale ne konvoluční architektura |
| 2015–2016 | prostorové modely | Duvenaud a spol.; Atwood, Towsley; Niepert a spol. | špatná škálovatelnost nebo $O(N^2)$ |
| 2016 | ChebNet | Defferrard a spol. | první rychlá spektrální síť, $O(K\lvert E\rvert)$ |
| 2016–2017 | **GCN** | **Kipf, Welling** | jeden krok po grafu na vrstvu, operátor bez zesilování normy, end-to-end trénování |
| 2017–2019 | zobecnění | MPNN, GraphSAGE, GAT, GIN, SGC, PyG, DGL | – |

## 2. Co bylo před GCN

### 2.1 Čistě matematické metody (2000. léta)

- **Spektrální shlukování** (Shi, Malik, 2000; Ng, Jordan, Weiss, 2002) a **Laplacian eigenmaps** (Belkin, Niyogi, 2003): první vlastní vektory laplaciánu se používají jako souřadnice uzlů (část 05). Úplný rozklad husté matice by stál řádově $N^3$ operací, obvykle je však potřeba jen několik prvních vlastních vektorů řídké matice, a ty se počítají iteračními metodami (například Lanczosovou metodou) mnohem levněji. Hlavní omezení je jinde: je to samostatná fáze bez učení, příznaky uzlů se nezohledňují.
- **Šíření štítků** (Zhu a spol., 2003): známé štítky se „rozlévají“ po hranách. Iterační varianta je levná, ale používá jen graf, bez příznaků. Přesné řešení vyžaduje inverzi matice – opět řádově $N^3$.
- **Manifold regularization** (Belkin a spol., 2006): jádrové metody s penalizací $f^\top Lf$ za nehladkost (část 05); ve standardní formulaci se používá jádrová matice $N\times N$, kterou je třeba invertovat.
- **Grafová jádra** (například Weisfeilerovo–Lemanovo jádro, Shervashidze a spol., 2011) – pro klasifikaci celých grafů. Grafy se porovnávají po dvojicích, proto je cena kvadratická v jejich počtu.

Tyto metody mají různá omezení a není dobré je svádět na jedno. Úplná hustá spektrální báze skutečně stojí $N^2$ paměti a $N^3$ času; částečné spektrální metody si vystačí s několika vlastními vektory a škálují lépe. Mnohé z nich mají společné to, že graf a příznaky se používají odděleně: graf určuje souřadnice nebo penalizaci a reprezentace uzlů se neučí spolu s klasifikátorem.

### 2.2 První neuronové sítě na grafech

Gori a spol. (2005) a Scarselli a spol. (2009) navrhli původní „grafovou neuronovou síť“ (Graph Neural Network): stavy uzlů se opakovaně aktualizují podle sousedů kontrakčním zobrazením, dokud nezkonvergují k pevnému bodu. Každý průchod znamená iterace až do konvergence a na váhy se klade podmínka kontraktivity. Takové sítě jsou drahé a obtížně se trénují.

Pozdější modely (2015–2016): konvoluce Duvenauda a spol. pro molekuly používají samostatné váhy pro každý stupeň uzlu a špatně škálují; difuzní model Atwooda a Towsleyho má složitost $O(N^2)$; model Nieperta a spol. převádí okolí uzlů na uspořádané posloupnosti pro jednorozměrnou CNN.

### 2.3 Embeddingy uzlů (2014–2016)

**DeepWalk** (Perozzi a spol., 2014) generuje náhodné procházky po grafu a trénuje na nich model skip-gram z word2vec (Mikolov a spol., 2013), jako by procházky byly věty a uzly slova. Pokračování: LINE (Tang a spol., 2015), node2vec (Grover, Leskovec, 2016). Tyto metody jsou rychlé, ale pracují ve **dvou oddělených fázích**: nejprve embeddingy jen ze struktury grafu, potom samostatný klasifikátor; příznaky uzlů a štítky se na tvorbě embeddingů nepodílejí. **Planetoid** (Yang a spol., 2016) je uspořádán jinak: používá příznaky i štítky a trénuje embeddingy společně s klasifikátorem; v jeho induktivní variantě se embedding uzlu počítá z příznaků. Rozdíl GCN od Planetoidu není ve využití příznaků, ale v architektuře: graf vstupuje přímo do vrstvy jako operátor agregace. Z práce Planetoid je převzato standardní rozdělení Cory, CiteSeeru a PubMedu.

### 2.4 Spektrální konvoluční sítě

Bruna a spol. (2014) přenesli konvoluci na grafy přes frekvenční oblast (části 05–06):

```math
g_\theta\star x=U g_\theta(\Lambda) U^\top x .
```

To je už neuronová síť na tenzorech, ale se třemi problémy:

- vlastní rozklad řádově $N^3$;
- násobení hustou $U$ při každém průchodu, řádově $N^2$;
- $N$ parametrů na filtr a nelokálnost: výstup uzlu závisí na celém grafu.

## 3. Kde došlo k hlavní optimalizaci

### 3.1 Krok 1. Polynom místo vlastních vektorů (Hammond, 2011 → Defferrard, 2016)

Klíčová identita (část 01, oddíl 7):

```math
U p(\Lambda) U^\top=p(L).
```

Je-li filtr polynomem stupně $K$ ve vlastním čísle, lze jej aplikovat **bez výpočtu $U$**: stačí $K$-krát vynásobit signál řídkou maticí $L$. Hammond a spol. navrhli použít Čebyševovy polynomy – jsou numericky stabilní na intervalu $[-1,1]$. Defferrard a spol. na tom postavili konvoluční síť **ChebNet** s rychlými lokalizovanými filtry. Cena klesla z $N^2$–$N^3$ na řádově $K\lvert E\rvert$ a filtr se stal $K$-lokálním.

**Právě zde graf přestal vyžadovat husté matice.**

### 3.2 Krok 2. Zjednodušení na hranici (Kipf, Welling, 2016–2017)

Kipf a Welling udělali tři věci (část 06):

1. **$K=1$ a jedna matice vah na vrstvu.** Vrstva je jedno násobení řídkou maticí a jedno hustou. Široký dosah se získává hloubkou – stohem vrstev.
2. **Renormalization trick.** Operátor $I+D^{-1/2}AD^{-1/2}$ se spektrem $[0,2]$ při opakované aplikaci hodnoty nafukuje nebo tlumí. Byl nahrazen maticí $S=\widetilde D^{-1/2}(A+I)\widetilde D^{-1/2}$ se spektrem $(-1,1]$: grafový operátor už nezesiluje normu, což zlepšuje numerickou stabilitu. Stabilitu trénování hluboké sítě to nezaručuje – závisí i na vahách $W$ (část 06, oddíl 6.4).
3. **End-to-end trénování na příznacích a grafu zároveň.** Graf se vkládá přímo do modelu $f(X,A)$, a nepoužívá se jen jako penalizace za nehladkost nebo jako samostatná fáze embeddingů. Model se učí jen podle štítků, ale příznaky a spojení se používají pro všechny uzly.

Výsledkem je vrstva $Z=S X \Theta$ se složitostí řádově $\lvert E\rvert FC$, lineární v počtu hran.

## 4. Rozsah zisku

| Metoda | Čas | Paměť na graf | Cora ($N=2708$) | PubMed ($N=19\ 717$) |
|---|---|---|---|---|
| úplný vlastní rozklad (spektrální CNN) | $\sim N^3$ jednou | hustá $U$, $N^2$ čísel | $\sim2\cdot10^{10}$ operací | $\sim7{,}7\cdot10^{12}$ operací |
| násobení hustou $U$ | $\sim N^2F$ na průchod | $N^2$ čísel | 7,3 mil. čísel | 389 mil. čísel, asi 3,1 GB ve float64 |
| ChebNet | $\sim K(\lvert E\rvert+N)F$ | řídká | – | – |
| GCN, jedna vrstva | $\sim(\lvert E\rvert+N)F$ | řídká | 13 264 nenulových | asi 108 tisíc nenulových |

Pro PubMed zabírá hustá matice gigabajty, řídká asi megabajt. Odtud lineární škálovatelnost GCN.

## 5. Proč se standardem stala GCN, a ne ChebNet

Co do ceny už ChebNet hlavní problém vyřešil. GCN zvítězila jednoduchostí a kvalitou.

- **Kvalita.** Ve srovnání variant vrstvy v samotném článku (oddíl 10.2 níže) dává Čebyšev s $K=3$ na Coře 79,5 %, s $K=2$ 81,2 % a GCN 81,5 %; na PubMedu je rozdíl větší: 74,4 a 73,8 % proti 79,0 %. Jednodušší model s menším počtem parametrů se přeučuje méně, když je štítků málo.
- **Implementace.** Vrstva jsou dvě standardní tenzorové operace (`sparse @ dense` a `dense @ dense`). Automatické derivování a GPU fungují „bez dalšího“, bez vlastního rozkladu a bez iterací do konvergence. Kód autorů byl otevřený a výsledek se dal snadno reprodukovat.
- **Srozumitelnost.** Tutéž vrstvu lze číst bez spektrální teorie: každý uzel sečte své příznaky a příznaky sousedů s vahami závislými na stupních a výsledek vynásobí společnou $W$ (část 04).

## 6. Co bylo potom

- **Obecný rámec.** Gilmer a spol. (2017) popsali modely tohoto typu jako **předávání zpráv** (message passing): zpráva – agregace – aktualizace. GCN se stala speciálním případem (část 04).
- **Zobecnění vrstvy.** GraphSAGE (Hamilton a spol., 2017) – vzorkování sousedů a induktivní učení; GAT (Veličković a spol., 2018) – váhy sousedů se počítají mechanismem pozornosti; GIN (Xu a spol., 2019) – maximální vyjadřovací síla v rámci Weisfeilerova–Lemanova testu; SGC (Wu a spol., 2019) – GCN bez nelinearit s téměř stejnou přesností.
- **Knihovny.** PyTorch Geometric (Fey, Lenssen, 2019) a DGL (Wang a spol., 2019) udělaly z grafových vrstev standardní komponenty; referenční `GCNConv` v projektu gcn-core je převzat z PyG.
- **Výzkum omezení.** Přehlazování (Li, Han, Wu, 2018), heterofilie, vyjadřovací síla, poctivé hodnocení (Shchur a spol., 2018) – část 08.
- **Grafové transformery** (od roku 2020, například Dwivedi, Bresson, 2020): pozornost mezi všemi uzly a poziční kódování z vlastních vektorů laplaciánu – návrat spektrálních myšlenek v nové podobě.

## 7. Shrnutí části I

Výpočetní průlom – přechod od vlastních vektorů k polynomům řídké matice – udělali Hammond a spol. (2011) a Defferrard a spol. (2016). Přínosem Kipfa a Wellinga bylo dovést tento postup k jednomu kroku po grafu na vrstvu, odstranit zesilování normy v grafovém operátoru pomocí renormalization trick a ukázat, že jednoduchá dvouvrstvá síť trénovaná end-to-end na příznacích a grafu překonává všechny předchozí přístupy. Poté se grafová konvoluce stala obyčejnou vrstvou neuronové sítě, stejně jako lineární nebo konvoluční.

# Část II. Článek Kipfa a Wellinga (ICLR 2017)

## 8. Úloha a hlavní myšlenka

**Úloha.** Je dán graf, příznaky jsou známy u všech uzlů, štítky jen u malé části. Je třeba předpovědět štítky ostatních uzlů. Jde o semi-supervizovanou transduktivní klasifikaci uzlů (část 07).

**Výchozí bod.** Před GCN se graf obvykle používal jako penalizace za nehladkost předpovědí (laplaceovská regularizace, část 05):

```math
\mathcal L=\mathcal L_0+\lambda \operatorname{tr}\!\left(F^\top LF\right),\qquad F=f(X).
```

(V článku je zapsáno $f(X)^\top\Delta f(X)$; pro několik výstupních kanálů je skalární penalizace stopou této matice, část 07, oddíl 3.1.)

Autoři upozorňují, že takový přístup předpokládá, že hrana znamená jen podobnost, a samotný model $f$ graf nevidí.

**Myšlenka článku.** Vkládat graf přímo do modelu, $f(X,A)$, a trénovat jej jen podle štítků označených uzlů. Vrstva modelu se získá ze spektrální konvoluce na grafu aproximací prvního řádu. Výsledek uvedený v abstraktu:

- škálovatelná semi-supervizovaná metoda založená na grafové konvoluční síti;
- architektura je motivována lokalizovanou aproximací prvního řádu spektrálních konvolucí;
- doba běhu roste lineárně s počtem hran;
- skryté vrstvy kódují jak strukturu grafu, tak příznaky uzlů.

## 9. Obsah po oddílech

### 9.1 Oddíl 2: rychlé přibližné konvoluce na grafech

Řetězec odvození (podrobně – část 06):

| Rov. | Vzorec | Krok |
|---|---|---|
| 3 | $g_\theta\star x=U g_\theta U^\top x$ | spektrální konvoluce přes vlastní vektory $L_{\mathrm{sym}}=I-D^{-1/2}AD^{-1/2}$ |
| 4–5 | $g_{\theta'}\star x\approx\sum_{k=0}^{K}\theta_k'T_k(\bar L) x$, $\bar L=\frac{2}{\lambda_{\max}}L_{\mathrm{sym}}-I$ | Čebyševovy polynomy, složitost $O(\lvert E\rvert)$ |
| 6 | $\theta_0'x-\theta_1'D^{-1/2}AD^{-1/2}x$ | $K=1$, $\lambda_{\max}\approx2$ |
| 7 | $\theta (I+D^{-1/2}AD^{-1/2}) x$ | $\theta=\theta_0'=-\theta_1'$ |
| – | $I+D^{-1/2}AD^{-1/2}\ \to\ \widetilde D^{-1/2}\widetilde A\widetilde D^{-1/2}$ | renormalization trick, $\widetilde A=A+I$ |
| 8 | $Z=\widetilde D^{-1/2}\widetilde A\widetilde D^{-1/2}X\Theta$, $\Theta\in\mathbb R^{C\times F}$ | mnoho kanálů, složitost $O(\lvert E\rvert FC)$ |

(V článku je škálovaný laplacián označen $\tilde L$; v průvodci $\bar L$, aby se nepletl s grafem se smyčkami.)

Pravidlo šíření jedné vrstvy, jímž článek začíná (rovnice 2):

```math
H^{(l+1)}=\sigma\!\left(\widetilde D^{-1/2}\widetilde A\widetilde D^{-1/2}H^{(l)}W^{(l)}\right).
```

### 9.2 Oddíl 3: semi-supervizovaná klasifikace uzlů

Dvouvrstvý model (rovnice 9), $\hat A=\widetilde D^{-1/2}\widetilde A\widetilde D^{-1/2}$ se počítá předem:

```math
Z=\mathrm{softmax}\!\left(\hat A \mathrm{ReLU}\!\left(\hat AXW^{(0)}\right)W^{(1)}\right).
```

Ztrátová funkce je křížová entropie jen přes označené uzly $\mathcal Y_L$ (rovnice 10):

```math
\mathcal L=-\sum_{l\in\mathcal Y_L}\sum_{f=1}^{F}Y_{lf}\ln Z_{lf}.
```

Trénování je full-batch: v každém kroku se používá celý graf.

### 9.3 Oddíl 4: související práce

Přehled dvou směrů – semi-supervizovaného učení na grafech a neuronových sítí na grafech. Jejich obsah je vyložen v části I této přílohy (oddíly 2–3).

### 9.4 Oddíl 5: experimenty

**Data.**

| Datová sada | Typ | Uzlů | Hran | Tříd | Příznaků | Podíl štítků |
|---|---|---|---|---|---|---|
| CiteSeer | citace | 3 327 | 4 732 | 6 | 3 703 | 0,036 |
| Cora | citace | 2 708 | 5 429 | 7 | 1 433 | 0,052 |
| PubMed | citace | 19 717 | 44 338 | 3 | 500 | 0,003 |
| NELL | znalostní graf | 65 755 | 266 144 | 210 | 5 414 | 0,001 |

Citační sítě jsou převzaty z práce Sena a spol. (2008), rozdělení z Planetoidu (Yang a spol., 2016): 20 označených uzlů na třídu, 500 pro validaci, 1000 pro test. NELL je získán ze znalostního grafu Carlsona a spol. (2010); má jeden označený příklad na třídu.

(Počet hran Cory v článku je 5 429; v datech načtených přes PyG je 10 556 orientovaných sloupců, tedy 5 278 neorientovaných spojení. Projekt gcn-core se opírá o skutečně načtená data.)

**Hyperparametry** (citační datové sady):

| Parametr | Hodnota |
|---|---|
| vrstev | 2 |
| skrytých jednotek | 16 (pro NELL 64) |
| dropout | 0,5 (pro NELL 0,1) |
| L2, jen první vrstva | $5\cdot10^{-4}$ (pro NELL $10^{-5}$) |
| optimalizátor | Adam, krok 0,01 |
| epoch | až 200; včasné zastavení podle validační ztráty s oknem 10 epoch (v textu „10 epoch bez zlepšení“, v kódu srovnání s průměrem 10 předchozích hodnot) |
| inicializace | Glorot |
| příznaky | normalizované po řádcích |

Hyperparametry byly laděny na validaci Cory a beze změn přeneseny na CiteSeer a PubMed.

### 9.5 Oddíly 6–7: výsledky a diskuse

Výsledky jsou v oddílu 10, závěry a omezení v oddílu 11 této přílohy.

### 9.6 Přílohy článku

- **A. Souvislost s algoritmem Weisfeilera–Lemana.** Pravidlo šíření GCN je diferencovatelné parametrizované zobecnění jednorozměrného algoritmu WL; při normovacích koeficientech $c_{ij}=\sqrt{d_id_j}$ vychází pravidlo GCN. Netrénovaná třívrstvá GCN s náhodnými vahami dává pro klub karate embeddingy srovnatelné s DeepWalk; při trénování jen na čtyřech označených uzlech se komunity stávají lineárně separovatelnými (část 08, oddíl 3).
- **B. Hloubka modelu.** V 5násobné křížové validaci na třech citačních datových sadách se všemi štítky vycházejí nejlépe modely o 2–3 vrstvách. Pro hluboké modely jsou přidána reziduální spojení; bez nich se modely hlubší než asi 7 vrstev obtížně trénují a s rostoucím počtem parametrů roste přeučení (část 08, oddíl 1).

## 10. Výsledky

### 10.1 Srovnání s jinými metodami (tabulka 2, přesnost, %)

| Metoda | Co to je | CiteSeer | Cora | PubMed | NELL |
|---|---|---|---|---|---|
| ManiReg | laplaceovská regularizace | 60,1 | 59,5 | 70,7 | 21,8 |
| SemiEmb | semi-supervizované embeddingy | 59,6 | 59,0 | 71,1 | 26,7 |
| LP | šíření štítků | 45,3 | 68,0 | 63,0 | 26,5 |
| DeepWalk | embeddingy náhodných procházek | 43,2 | 67,2 | 65,3 | 58,1 |
| ICA | iterativní klasifikace | 69,1 | 75,1 | 73,9 | 23,1 |
| Planetoid | embeddingy se zohledněním štítků | 64,7 | 75,7 | 77,2 | 61,9 |
| **GCN** | tento článek | **70,3** | **81,5** | **79,0** | **66,0** |
| GCN, 10 náhodných rozdělení | průměr ± standardní chyba | 67,9 ± 0,5 | 80,1 ± 0,5 | 78,9 ± 0,7 | 58,4 ± 1,7 |

Řádek GCN je průměrná přesnost přes 100 běhů s náhodnou inicializací vah na standardním rozdělení. Řádek náhodných rozdělení je průměr a standardní chyba (nikoli směrodatná odchylka) přes 10 náhodných rozdělení. Doba trénování GCN: 7, 4, 38 a 48 sekund v uvedeném pořadí.

### 10.2 Srovnání variant vrstvy (tabulka 3, přesnost, %)

Každý řádek je krok odvození z oddílu 2 článku ověřený experimentem.

| Varianta | Model šíření | CiteSeer | Cora | PubMed |
|---|---|---|---|---|
| Čebyšev, $K=3$ | $\sum_{k=0}^{3}T_k(\bar L)X\Theta_k$ | 69,8 | 79,5 | 74,4 |
| Čebyšev, $K=2$ | $\sum_{k=0}^{2}T_k(\bar L)X\Theta_k$ | 69,6 | 81,2 | 73,8 |
| první řád (rov. 6) | $X\Theta_0+D^{-1/2}AD^{-1/2}X\Theta_1$ | 68,3 | 80,0 | 77,5 |
| jeden parametr (rov. 7) | $(I+D^{-1/2}AD^{-1/2})X\Theta$ | 69,3 | 79,2 | 77,4 |
| **renormalization trick (rov. 8)** | $\widetilde D^{-1/2}\widetilde A\widetilde D^{-1/2}X\Theta$ | **70,3** | **81,5** | **79,0** |
| jen sousedé | $D^{-1/2}AD^{-1/2}X\Theta$ | 68,7 | 80,5 | 77,8 |
| MLP | $X\Theta$ | 46,5 | 55,1 | 71,4 |

### 10.3 Škálovatelnost (oddíl 6.3 článku)

Doba epochy se měřila na náhodných grafech ($N$ uzlů, $2N$ náhodných hran, jednotkové příznaky) na GPU a CPU. S řídkou $A$ roste paměť jako $O(\lvert E\rvert)$; výsledky jsou uvedeny na obrázku 2 článku.

### 10.4 Jak číst výsledky

1. **Hlavní přírůstek dává graf.** Na Coře má MLP 55,1 %, GCN 81,5 %: rozdíl 26 bodů. Rozdíly mezi variantami vrstvy jsou jednotky bodů.
2. **Zjednodušení odvození kvalitu nezhoršují.** Výsledná varianta s renormalization trick je nejlepší na všech třech datových sadách. Výrazově bohatší Čebyšev s $K=2,3$ je na PubMedu znatelně horší – pravděpodobně přeučení při velmi malém podílu štítků (to je interpretace, nikoli tvrzení autorů).
3. **Převaha nad předchůdci plyne hlavně ze spojení příznaků a grafu.** LP a DeepWalk používají jen graf, ManiReg a SemiEmb používají graf jen jako regularizátor.
4. **Jedno rozdělení je jeden vzorek.** Na náhodných rozděleních se stejným počtem štítků je přesnost nižší a má rozptyl; to je důležité při srovnání s novými modely (část 07, oddíl 10).
5. **81,5 % je průměr, nikoli výsledek jednoho běhu.** Samostatný běh s jiným seedem může dát znatelně jinou hodnotu; s tímto číslem je korektní srovnávat průměr přes několik běhů.

## 11. Závěry a omezení uvedená autory

**Závěry.**

- Navržená vrstva účinně šíří informaci po grafu a její odvození ze spektrální konvoluce dává jednoduchý a škálovatelný model.
- GCN překonává předchozí metody semi-supervizované klasifikace na všech čtyřech datových sadách a trénování trvá sekundy až desítky sekund.
- Renormalization trick překonává jak naivní první řád, tak vyšší řády Čebyševa.

**Omezení a budoucí práce (oddíl 7.2 článku).**

| Omezení | Co říkají autoři | Kde v průvodci |
|---|---|---|
| paměť | full-batch trénování: paměť roste s velikostí dat; jsou potřeba minidávky zohledňující $K$-okolí $K$-vrstvé sítě | část 08, oddíl 4 |
| orientované hrany a příznaky hran | přímo se nepodporují; pro NELL byl graf převeden na neorientovaný bipartitní graf s uzly-hranami | část 08, oddíl 6 |
| lokalita | model závisí jen na $K$-okolí | část 08, oddíl 5 |
| stejná váha smyčky a sousedů | navržen parametr $\lambda$ v $\widetilde A=A+\lambda I$, trénovatelný gradientním sestupem | část 04 |

## 12. Co článek netvrdí

Abychom článku nepřipisovali víc, než v něm je:

- spektrální odvození je **motivace** architektury, nikoli důkaz její optimality (část 06, oddíl 11);
- experimenty byly provedeny na jednom standardním rozdělení plus krátká kontrola na náhodných; systematické srovnání na mnoha rozděleních s laděním hyperparametrů pro všechny modely chybí – objevilo se později (Shchur a spol., 2018);
- chování na heterofilních grafech se nezkoumá – toto téma se objevilo později (část 08, oddíl 2);
- vysvětlení zhoršování s hloubkou přes přehlazování podali později jiní autoři (Li, Han, Wu, 2018); v článku je jen experiment přílohy B.

## Zdroje

**Článek a kód**

- T. N. Kipf, M. Welling, *Semi-Supervised Classification with Graph Convolutional Networks*, ICLR 2017: <https://arxiv.org/abs/1609.02907>; kód autorů: <https://github.com/tkipf/gcn>

**Metody před GCN**

- J. Shi, J. Malik, *Normalized Cuts and Image Segmentation*, IEEE TPAMI, 2000.
- A. Y. Ng, M. I. Jordan, Y. Weiss, *On Spectral Clustering: Analysis and an Algorithm*, NeurIPS 2002.
- M. Belkin, P. Niyogi, *Laplacian Eigenmaps for Dimensionality Reduction and Data Representation*, Neural Computation, 2003.
- X. Zhu, Z. Ghahramani, J. Lafferty, *Semi-Supervised Learning Using Gaussian Fields and Harmonic Functions*, ICML 2003.
- M. Belkin, P. Niyogi, V. Sindhwani, *Manifold Regularization: A Geometric Framework for Learning from Labeled and Unlabeled Examples*, JMLR 2006.
- N. Shervashidze a spol., *Weisfeiler-Lehman Graph Kernels*, JMLR 2011.
- J. Weston, F. Ratle, H. Mobahi, R. Collobert, *Deep Learning via Semi-Supervised Embedding*, ve sb. *Neural Networks: Tricks of the Trade*, 2012.
- Q. Lu, L. Getoor, *Link-based Classification* (ICA), ICML 2003.

**První grafové neuronové sítě a prostorové modely**

- M. Gori, G. Monfardini, F. Scarselli, *A New Model for Learning in Graph Domains*, IJCNN 2005.
- F. Scarselli a spol., *The Graph Neural Network Model*, IEEE Transactions on Neural Networks, 2009.
- D. Duvenaud a spol., *Convolutional Networks on Graphs for Learning Molecular Fingerprints*, NeurIPS 2015: <https://arxiv.org/abs/1509.09292>
- J. Atwood, D. Towsley, *Diffusion-Convolutional Neural Networks*, NeurIPS 2016: <https://arxiv.org/abs/1511.02136>
- M. Niepert, M. Ahmed, K. Kutzkov, *Learning Convolutional Neural Networks for Graphs*, ICML 2016: <https://arxiv.org/abs/1605.05273>

**Embeddingy uzlů**

- T. Mikolov a spol., *Distributed Representations of Words and Phrases and their Compositionality*, NeurIPS 2013: <https://arxiv.org/abs/1310.4546>
- B. Perozzi, R. Al-Rfou, S. Skiena, *DeepWalk: Online Learning of Social Representations*, KDD 2014: <https://arxiv.org/abs/1403.6652>
- J. Tang a spol., *LINE: Large-scale Information Network Embedding*, WWW 2015: <https://arxiv.org/abs/1503.03578>
- A. Grover, J. Leskovec, *node2vec: Scalable Feature Learning for Networks*, KDD 2016: <https://arxiv.org/abs/1607.00653>
- Z. Yang, W. Cohen, R. Salakhutdinov, *Revisiting Semi-Supervised Learning with Graph Embeddings* (Planetoid), ICML 2016: <https://arxiv.org/abs/1603.08861>

**Spektrální linie**

- D. K. Hammond, P. Vandergheynst, R. Gribonval, *Wavelets on Graphs via Spectral Graph Theory*, Applied and Computational Harmonic Analysis, 2011: <https://arxiv.org/abs/0912.3848>
- J. Bruna, W. Zaremba, A. Szlam, Y. LeCun, *Spectral Networks and Locally Connected Networks on Graphs*, ICLR 2014: <https://arxiv.org/abs/1312.6203>
- M. Defferrard, X. Bresson, P. Vandergheynst, *Convolutional Neural Networks on Graphs with Fast Localized Spectral Filtering* (ChebNet), NeurIPS 2016: <https://arxiv.org/abs/1606.09375>

**Po GCN**

- J. Gilmer a spol., *Neural Message Passing for Quantum Chemistry*, ICML 2017: <https://arxiv.org/abs/1704.01212>
- W. L. Hamilton, R. Ying, J. Leskovec, *Inductive Representation Learning on Large Graphs* (GraphSAGE), NeurIPS 2017: <https://arxiv.org/abs/1706.02216>
- P. Veličković a spol., *Graph Attention Networks*, ICLR 2018: <https://arxiv.org/abs/1710.10903>
- K. Xu a spol., *How Powerful are Graph Neural Networks?* (GIN), ICLR 2019: <https://arxiv.org/abs/1810.00826>
- F. Wu a spol., *Simplifying Graph Convolutional Networks* (SGC), ICML 2019: <https://arxiv.org/abs/1902.07153>
- M. Fey, J. E. Lenssen, *Fast Graph Representation Learning with PyTorch Geometric*, 2019: <https://arxiv.org/abs/1903.02428>
- M. Wang a spol., *Deep Graph Library: A Graph-Centric, Highly-Performant Package for Graph Neural Networks*, 2019: <https://arxiv.org/abs/1909.01315>
- Q. Li, Z. Han, X.-M. Wu, *Deeper Insights into Graph Convolutional Networks for Semi-Supervised Learning*, AAAI 2018: <https://arxiv.org/abs/1801.07606>
- O. Shchur a spol., *Pitfalls of Graph Neural Network Evaluation*, 2018: <https://arxiv.org/abs/1811.05868>
- V. P. Dwivedi, X. Bresson, *A Generalization of Transformer Networks to Graphs*, 2020: <https://arxiv.org/abs/2012.09699>

**Data a trénování**

- P. Sen a spol., *Collective Classification in Network Data*, AI Magazine, 2008.
- A. Carlson a spol., *Toward an Architecture for Never-Ending Language Learning*, AAAI 2010.
- X. Glorot, Y. Bengio, *Understanding the Difficulty of Training Deep Feedforward Neural Networks*, AISTATS 2010.
- D. P. Kingma, J. Ba, *Adam: A Method for Stochastic Optimization*, ICLR 2015: <https://arxiv.org/abs/1412.6980>

---

[Obsah](README.cs.md) | [01. Mapa kurzu](01_linear_algebra.cs.md) | [06. Odvození vzorce GCN](06_gcn_derivation.cs.md) | [07. Úloha a trénování](07_task_and_training.cs.md)
