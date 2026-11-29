# 07. Úloha a trénování GCN

[English](07_task_and_training.md) | [Русский](07_task_and_training.ru.md) | [Čeština](07_task_and_training.cs.md)

[Obsah](README.cs.md) | [← 06. Odvození vzorce GCN](06_gcn_derivation.cs.md) | [08. Vlastnosti a omezení GCN →](08_properties_and_limits.cs.md)

## Proč tato část

Části 04–06 popisují **vrstvu**. GCN v článku Kipfa a Wellinga je však také **formulace úlohy** (semi-supervizovaná klasifikace uzlů), **ztrátová funkce**, podle níž se model učí, a sada **regularizačních technik**, bez nichž by si model s 23 tisíci parametry na 140 označených uzlech prostě zapamatoval odpovědi. Tato část shrnuje vše, co je potřeba k pochopení trénování GCN a k poctivému hodnocení výsledku.

Je potřeba: MLP, logity, inicializace (část 03); vrstva GCN a receptivní pole (část 04); kvadratická forma laplaciánu (část 05).

## 1. Formulace: semi-supervizovaná klasifikace uzlů

Je dán graf s $N$ uzly, příznaky $X$ pro **všechny** uzly a štítky tříd jen pro malou část uzlů – množinu $\mathcal Y_L$. Úkolem je předpovědět štítky ostatních.

- **Klasifikace uzlů** – odpověď je potřeba pro každý uzel, nikoli pro graf jako celek.
- **Semi-supervizovaná** (semi-supervised): při trénování se používají označená data (štítky $\mathcal Y_L$) i neoznačená (příznaky a spojení všech uzlů).
- **Transduktivní** formulace: graf a příznaky testovacích uzlů jsou během trénování k dispozici, skryty jsou jen jejich štítky. Na rozdíl od **induktivní**, kde se při testu objevují nové uzly nebo grafy (GraphSAGE).

### 1.1 Standardní rozdělení Planetoid

Kipf a Welling používají rozdělení Yanga, Cohena a Salakhutdinova (2016):

| | Cora | CiteSeer | PubMed |
|---|---|---|---|
| označených pro trénování (20 na třídu) | 140 | 120 | 60 |
| validace | 500 | 500 | 500 |
| test | 1000 | 1000 | 1000 |
| podíl označených (label rate) | 0,052 | 0,036 | 0,003 |

**Validační** množina slouží k volbě hyperparametrů a k včasnému zastavení; **testovací** jen k závěrečnému hodnocení.

## 2. Hlavní předpoklad: homofilie

**Homofilie** – spojené uzly mají sklon mít stejné štítky. Nejjednodušší mírou je **hranová homofilie**:

```math
h=\frac{|\{(u,v)\in E:\ y_u=y_v\}|}{\lvert E\rvert},
```

podíl hran spojujících uzly téže třídy. Pro Coru $h\approx0{,}81$, CiteSeer $\approx0{,}74$, PubMed $\approx0{,}80$ (Zhu a spol., 2020). V jazyce části 05: indikátorové signály tříd (sloupce matice štítků v kódování one-hot) jsou v homofilním grafu **nízkofrekvenční**. Grafový operátor GCN zachovává nízké frekvence a ostatní zeslabuje (část 06), proto jsou tyto dva fakty v souladu. Co se děje při nízké homofilii – část 08.

## 3. Jak se úloha řešila před GCN

### 3.1 Laplaceovská regularizace

Klasický přístup (Kipf a Welling, rovnice 1): trénovat obyčejný klasifikátor $f(X)$ na označených uzlech a přidat penalizaci za nehladkost předpovědí na grafu:

```math
\mathcal L=\mathcal L_0+\lambda \mathcal L_{\mathrm{reg}},\qquad\mathcal L_{\mathrm{reg}}=\sum_{i,j}A_{ij} \lVert f(X_i)-f(X_j)\rVert^2 .
```

Je-li $F=f(X)$ matice $N\times K$ s $K$ výstupními kanály, pak $F^\top LF$ je matice $K\times K$ a skalární penalizace je její stopa:

```math
\operatorname{tr}\!\left(F^\top LF\right)=\frac12\sum_{i,j}A_{ij} \lVert F_i-F_j\rVert^2,
```

kde činitel $\tfrac12$ zohledňuje, že každá dvojice uzlů vstupuje do součtu dvakrát. V článku je to zapsáno jako $f(X)^\top\Delta f(X)$ bez stopy a bez činitele. Pro jeden kanál je to přesně kvadratická forma laplaciánu z části 05. Omezení: předpokládá se, že hrana znamená **pouze** podobnost, a samotný model $f$ graf nevidí.

Kipf a Welling navrhují něco jiného: vkládat graf přímo do modelu, $f(X,A)$, a učit jej jen podle štítků $\mathcal L_0$. Graf pak ovlivňuje reprezentace, a ne jen penalizaci.

### 3.2 Šíření štítků (label propagation)

Štítky označených uzlů se opakovaně „rozlévají“ po hranách (průměrováním přes sousedy), zatímco označené uzly se drží na svých hodnotách. Příznaky uzlů se přitom nepoužívají. Je to silný základní model na homofilních grafech.

## 4. Model

```math
Z=\mathrm{softmax}\!\left(S \mathrm{ReLU}\!\left(S X W^{(0)}\right)W^{(1)}\right)
```

(rovnice 9). $S$ se spočítá jednou předem. Rozměry pro Coru:

| Krok | Rozměr |
|---|---|
| $X$ | $2708\times1433$ |
| $XW^{(0)}$, $W^{(0)}\in\mathbb R^{1433\times16}$ | $2708\times16$ |
| $H=\mathrm{ReLU}(S XW^{(0)})$ | $2708\times16$ |
| $S HW^{(1)}$, $W^{(1)}\in\mathbb R^{16\times7}$ | $2708\times7$ – logity |
| $Z=\mathrm{softmax}(\cdot)$ po řádcích | $2708\times7$ – pravděpodobnosti tříd |

Dvě vrstvy – 2-okolí každého uzlu (část 04). Předpověď se vytváří pro **všechny** uzly najednou.

## 5. Softmax: od logitů k pravděpodobnostem

Pro řádek logitů $o=(o_1,\dots,o_K)$:

```math
\mathrm{softmax}(o)_k=\frac{e^{o_k}}{\sum_je^{o_j}}.
```

Všechny hodnoty jsou kladné a v součtu dávají 1. Příklad: $o=(2,1,0)$, $e^o\approx(7{,}389;\ 2{,}718;\ 1)$, součet $11{,}107$, pravděpodobnosti $\approx(0{,}665;\ 0{,}245;\ 0{,}090)$. Přičtení téže konstanty ke všem logitům pravděpodobnosti nemění.

Předpovězená třída je index největší pravděpodobnosti (a zároveň index největšího logitu).

## 6. Křížová entropie přes označené uzly

Štítky se zapisují **one-hot**: $Y_{lk}=1$, patří-li uzel $l$ do třídy $k$, jinak 0. Ztrátová funkce (rovnice 10):

```math
\mathcal L=-\sum_{l\in\mathcal Y_L}\sum_{k=1}^{K}Y_{lk}\ln Z_{lk}.
```

Pro každý označený uzel zůstane jediný sčítanec $-\ln(\text{pravděpodobnost správné třídy})$. V příkladu výše: je-li správná třída 1., ztráta je $-\ln0{,}665\approx0{,}41$; je-li 3., $-\ln0{,}090\approx2{,}41$. Sebejistá chyba je trestána silně.

**Klíčový moment:** součet je jen přes $\mathcal Y_L$. V kódu se to dělá maskou: model počítá $Z$ pro všechny uzly a do ztráty se berou jen řádky `train_mask`. V kódu autorů se křížová entropie **průměruje** přes trénovací uzly a L2 penalizace (oddíl 9.2) se k ní přičítá zvlášť. Přechod od součtu k průměru nemění jen měřítko kroku: při nezměněném koeficientu L2 se mění i relativní váha regularizace.

## 7. Proč neoznačené uzly přesto pomáhají

Ztráta obsahuje jen 140 uzlů Cory, ale:

- výstup označeného uzlu $v$ závisí na příznacích **všech** uzlů jeho 2-okolí, včetně neoznačených;
- proto gradient aktualizuje $W^{(0)}$, $W^{(1)}$ s ohledem na příznaky neoznačených uzlů;
- natrénované $W$ (společné pro všechny uzly, část 03) se pak aplikují na všechny uzly a každý dostane předpověď ze svého okolí.

Graf je kanál, jímž se informace z několika štítků dostává k ostatním uzlům.

## 8. Trénování: gradienty a optimalizátor

### 8.1 Gradientní sestup

Parametry $\theta$ (všechny $W$ a $b$) se aktualizují ve směru poklesu ztráty:

```math
\theta\leftarrow\theta-\eta \nabla_\theta\mathcal L,
```

kde $\eta$ je **krok učení** (learning rate). Jeden průchod daty je **epocha**. V GCN se celý graf vejde do paměti, proto je každá epocha jedním krokem přes celý graf (**full-batch** trénování).

**Adam** je oblíbená modifikace: každý parametr má vlastní adaptivní velikost kroku, která zohledňuje historii gradientů. Kipf a Welling používají Adam s $\eta=0{,}01$.

### 8.2 Odkud se berou gradienty: zpětné šíření

**Řetízkové pravidlo**: závisí-li $\mathcal L$ na $Z$ a $Z$ na $W$, pak se $\partial\mathcal L/\partial W$ skládá z $\partial\mathcal L/\partial Z$ a $\partial Z/\partial W$. **Zpětné šíření** (backpropagation) aplikuje toto pravidlo vrstvu po vrstvě od výstupu ke vstupu; **autograd** PyTorch to dělá automaticky.

Souvislost s etapou 03. Tam měla funkce $L=\sum Z_{vj}R_{vj}$ derivaci $\partial L/\partial Z=R$ a

```math
\frac{\partial L}{\partial W}=(SX)^\top R,\qquad\frac{\partial L}{\partial X}=S^\top RW^\top .
```

Při skutečném trénování hraje roli $R$ gradient křížové entropie podle logitů. Pro spojení softmax + křížová entropie je velmi jednoduchý:

```math
\frac{\partial\mathcal L}{\partial o_l}=Z_l-Y_l\quad\text{pro }l\in\mathcal Y_L,\qquad 0\ \text{pro ostatní uzly}.
```

Tedy „předpovězené pravděpodobnosti minus správná odpověď“, a jen v řádcích označených uzlů. Činitel $S^\top$ při zpětném průchodu rozvádí tento gradient po sousedech – symetricky k tomu, jak dopředný průchod sbíral příznaky. Právě proto jsou kontroly gradientů C3–C4 etapy 03 důležité: při trénování funguje tentýž vzorec, jen s jinou $R$.

## 9. Přeučení a regularizace

**Přeučení** – model dobře popisuje trénovací příklady, ale špatně zobecňuje na nové. GCN pro Coru má asi 23 tisíc parametrů (část 03) a jen 140 štítků – riziko je obrovské. Tři techniky z článku:

### 9.1 Dropout

Během trénování se každý prvek vstupu vrstvy s pravděpodobností $p$ vynuluje a ostatní se vynásobí $1/(1-p)$, aby se průměr nezměnil. Síť se nemůže spoléhat na jednotlivé příznaky a učí se robustní kombinace. Při hodnocení je dropout vypnutý. V GCN $p=0{,}5$, aplikuje se na vstup každé vrstvy.

### 9.2 L2 regularizace (weight decay)

Ke ztrátě se přičítá $\lambda\sum w^2$ – penalizace za velké váhy, která je táhne k nule. U Kipfa a Wellinga $\lambda=5\cdot10^{-4}$, a to jen pro první vrstvu (tam je téměř všech parametrů).

### 9.3 Včasné zastavení

Trénování probíhá až 200 epoch a zastaví se dříve, jakmile se ztráta na **validaci** přestane zlepšovat. To modelu nedovolí „dotrénovat se“ až k zapamatování trénovacích štítků.

Zdroje popisují pravidlo různě. V textu článku – zastavení, jestliže validační ztráta neklesá 10 epoch po sobě. V publikovaném kódu autorů (`train.py`) – zastavení, je-li aktuální validační ztráta větší než **průměr** deseti předchozích hodnot. Před reprodukcí je třeba výslovně zvolit a zafixovat jedno z pravidel.

### 9.4 Přehled hyperparametrů Kipfa a Wellinga (citační datové sady)

| Parametr | Hodnota |
|---|---|
| vrstev | 2 |
| skrytých jednotek | 16 |
| dropout | 0,5 |
| L2 (první vrstva) | $5\cdot10^{-4}$ |
| optimalizátor, krok | Adam, 0,01 |
| epoch (maximum) | 200 |
| včasné zastavení | okno 10 epoch podle validační ztráty (text článku a kód se liší, oddíl 9.3) |
| inicializace | Glorot |
| příznaky | normalizované po řádcích |

Hyperparametry byly laděny na validaci Cory a bez změn použity pro CiteSeer a PubMed.

## 10. Hodnocení a výsledky

**Metrikou** je přesnost (accuracy) na 1000 testovacích uzlech: podíl správných předpovědí.

Výsledky z tabulky 2 článku (přesnost, %). Řádek GCN je průměrná přesnost přes 100 běhů s náhodnou inicializací vah na standardním rozdělení; řádek „náhodná rozdělení“ je průměr a **standardní chyba** přes 10 náhodných rozdělení.

| Metoda | CiteSeer | Cora | PubMed |
|---|---|---|---|
| ManiReg (laplaceovská regularizace) | 60,1 | 59,5 | 70,7 |
| LP (šíření štítků) | 45,3 | 68,0 | 63,0 |
| DeepWalk (embeddingy bez příznaků) | 43,2 | 67,2 | 65,3 |
| Planetoid | 64,7 | 75,7 | 77,2 |
| **GCN** | **70,3** | **81,5** | **79,0** |
| GCN, 10 náhodných rozdělení (průměr ± stand. chyba) | 67,9 ± 0,5 | 80,1 ± 0,5 | 78,9 ± 0,7 |

Jak číst poctivě:

- **Jedno rozdělení je jeden vzorek.** Řádek „náhodná rozdělení“ ukazuje, že na jiných rozděleních se stejným počtem štítků je přesnost nižší a má rozptyl.
- **Náhodnost inicializace a dropoutu.** Výsledek jednoho běhu závisí na seedu; korektní je průměrovat přes několik běhů a uvádět rozptyl. Číslo 81,5 % je průměr přes 100 běhů, proto je nelze považovat za požadavek na jeden běh.
- **Standardní chyba a směrodatná odchylka jsou různé veličiny.** Odchylka popisuje rozptyl jednotlivých výsledků, standardní chyba nejistotu průměru; je menší než odchylka přibližně $\sqrt n$ krát při $n$ opakováních.
- **Srovnání za stejných podmínek.** Shchur a spol. (2018) ukázali, že pořadí modelů se může změnit při změně rozdělení a poctivém ladění hyperparametrů pro všechny modely.
- **Kontrola přínosu grafu.** MLP na týchž příznacích (bez grafu) je povinný základní model: rozdíl GCN − MLP ukazuje, kolik přináší struktura (část 03).

## 11. Souvislost s projektem

| Pojem | Kde v projektu |
|---|---|
| datové sady, příznaky, štítky, masky | etapy 01–02 |
| normalizace příznaků po řádcích | diskutována v etapách 01–02, ve vrstvě se neprovádí |
| vrstva $S(XW)+b$ | etapa 03 |
| gradienty a jejich kontrola | etapa 03, kontroly C3–C4 |
| dvouvrstvý model, ztráta, optimalizátor, přesnost | další etapy |

## Otázky k samostatnému ověření

1. Co činí formulaci „semi-supervizovanou“ a „transduktivní“?
2. Kolik označených uzlů je ve standardním rozdělení Cory a proč?
3. Co je hranová homofilie a proč je pro GCN důležitá?
4. Čím se přístup Kipfa a Wellinga liší od laplaceovské regularizace?
5. Spočítejte softmax pro logity $(0,0,0)$.
6. Proč se křížová entropie sčítá jen přes označené uzly, zatímco předpovědi dostávají všechny?
7. Jakým způsobem ovlivňují trénování neoznačené uzly?
8. Čemu se rovná gradient křížové entropie podle logitů označeného uzlu? Neoznačeného?
9. K čemu slouží dropout, L2 a včasné zastavení? Co každý z nich omezuje?
10. Proč se k hodnocení používají oddělené validační a testovací množiny?
11. Proč je přesnost jednoho běhu na jednom rozdělení nedostatečným důkazem?

## Odpovědi

1. Používají se štítky části uzlů i příznaky/spojení všech; testovací uzly jsou při trénování v grafu přítomny, skryty jsou jen jejich štítky.
2. 140: po 20 pro každou ze 7 tříd.
3. Podíl hran mezi uzly téže třídy; při vysoké homofilii jsou indikátorové signály tříd hladké (nízkofrekvenční) a grafový operátor GCN zachovává nízké frekvence.
4. Graf se vkládá do samotného modelu $f(X,A)$, a nepoužívá se jen v penalizaci za nehladkost; ztráta je jen podle štítků.
5. $(1/3,1/3,1/3)$.
6. Štítky mají jen ony; model však počítá $Z$ pro všechny uzly a natrénované společné $W$ dávají předpovědi všem.
7. Jejich příznaky vstupují do výstupů označených uzlů přes receptivní pole, a proto ovlivňují gradienty podle $W$.
8. $Z_l-Y_l$ pro označený; nula pro neoznačený (na úrovni výstupu; dále $S^\top$ rozvádí gradient po sousedech).
9. Omezují přeučení: dropout závislost na jednotlivých příznacích, L2 velikost vah, včasné zastavení dobu přizpůsobování trénovacím štítkům.
10. Validace se používá k rozhodnutím (hyperparametry, zastavení), proto je odhad na ní optimistický; test zůstává nedotčený pro poctivé závěrečné hodnocení.
11. Výsledek závisí na seedu a konkrétním rozdělení; je potřeba rozptyl přes běhy a rozdělení a srovnání se základními modely za stejných podmínek.

## Zdroje

- T. N. Kipf, M. Welling, *Semi-Supervised Classification with Graph Convolutional Networks*, ICLR 2017, oddíly 1, 3, 5 a tabulka 2: <https://arxiv.org/abs/1609.02907>
- Z. Yang, W. Cohen, R. Salakhutdinov, *Revisiting Semi-Supervised Learning with Graph Embeddings* (Planetoid), ICML 2016: <https://arxiv.org/abs/1603.08861>
- J. Zhu a spol., *Beyond Homophily in Graph Neural Networks: Current Limitations and Effective Designs*, NeurIPS 2020: <https://arxiv.org/abs/2006.11468>
- O. Shchur a spol., *Pitfalls of Graph Neural Network Evaluation*, 2018: <https://arxiv.org/abs/1811.05868>
- N. Srivastava a spol., *Dropout: A Simple Way to Prevent Neural Networks from Overfitting*, JMLR 2014.
- D. P. Kingma, J. Ba, *Adam: A Method for Stochastic Optimization*, ICLR 2015: <https://arxiv.org/abs/1412.6980>
- Průvodce etapou 03 projektu gcn-core, oddíl 6.

---

[Obsah](README.cs.md) | [← 06. Odvození vzorce GCN](06_gcn_derivation.cs.md) | [08. Vlastnosti a omezení GCN →](08_properties_and_limits.cs.md)
