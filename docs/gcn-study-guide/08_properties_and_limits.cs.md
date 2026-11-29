# 08. Vlastnosti a omezení GCN

[English](08_properties_and_limits.md) | [Русский](08_properties_and_limits.ru.md) | [Čeština](08_properties_and_limits.cs.md)

[Obsah](README.cs.md) | [← 07. Úloha a trénování](07_task_and_training.cs.md) | Přílohy: [AA. Historie GCN](AA_gcn_history.cs.md), [AB. GCN na výukovém grafu](AB_gcn_on_example.cs.md)

## Proč tato část

Pochopit metodu znamená rozumět nejen tomu, proč funguje, ale i tomu, kdy **nefunguje**. Většina omezení GCN plyne přímo z toho, co bylo rozebráno v částech 04–06: grafový operátor vrstvy je pevný, zachovává nízké frekvence a mísí příznaky okolí s vahami závislými jen na stupních. Tato část rozebírá pět omezení (přehlazování, heterofilie, vyjadřovací síla, škálovatelnost, vzdálené závislosti), příbuzné modely, které je obcházejí, a experimenty, jimiž lze tyto vlastnosti ověřit.

Je potřeba: vše z částí 04–07, zejména spektrum $S$ a jeho vlastní vektor $\sqrt{\widetilde d}$.

## 1. Přehlazování (oversmoothing)

### 1.1 Jev

Každá vrstva GCN mísí příznaky uzlu s příznaky sousedů (vážený součet s vyhlazovacími vlastnostmi). Po mnoha vrstvách se reprezentace všech uzlů jedné komponenty stanou téměř stejnými co do směru – liší se jen činitelem závislým na stupni – a klasifikátor je už nedokáže rozlišit. Kipf a Welling (příloha B) pozorovali, že nejlepší výsledky dávají 2–3 vrstvy; bez reziduálních spojení se modely hlubší než asi 7 vrstev obtížně trénují.

### 1.2 Vysvětlení přes spektrum

Bez vah a nelinearit je $k$ vrstev rovno $S^kX$. Podle části 01 (funkce matice) $S^k=U \mathrm{diag}(\mu_i^k) U^\top$. Spektrum $S$ leží v $(-1,1]$ a hodnota $\mu=1$ se vyskytuje právě jednou pro každou komponentu souvislosti, s vlastním vektorem $\sqrt{\widetilde d}$ (omezeným na komponentu). Všechna ostatní $|\mu_i|<1$, proto $\mu_i^k\to0$. V limitě zůstává jen projekce na tyto vektory:

```math
\left(S^kx\right)_v\ \xrightarrow{k\to\infty}\ \sqrt{\widetilde d_v}\cdot\frac{\sum_{u\in C}\sqrt{\widetilde d_u} x_u}{\sum_{u\in C}\widetilde d_u},
```

kde $C$ je komponenta uzlu $v$. **Celý signál uvnitř komponenty se redukuje na jedno číslo vynásobené $\sqrt{\widetilde d_v}$**: uzly se liší jen stupněm.

### 1.3 Příklad na grafu C1

Signál $x=(1; -1; 2; 0; 3)$, opakované násobení maticí $S$:

| $k$ | uzel 0 | uzel 1 | uzel 2 | uzel 3 | uzel 4 |
|---|---|---|---|---|---|
| 0 | 1 | −1 | 2 | 0 | 3 |
| 1 | 0,146 | 0,811 | 0,646 | −0,354 | 3 |
| 2 | 0,360 | 0,358 | 0,610 | 0,110 | 3 |
| 5 | 0,317 | 0,450 | 0,348 | 0,285 | 3 |
| 10 | 0,317 | 0,449 | 0,318 | 0,316 | 3 |
| 20 | 0,317 | 0,449 | 0,317 | 0,317 | 3 |

Limita podle vzorce: $\sqrt{\widetilde d}=(\sqrt2,2,\sqrt2,\sqrt2)$ na hvězdě, $\sum\sqrt{\widetilde d_u}x_u=3\sqrt2-2\approx2{,}243$, $\sum\widetilde d_u=10$; listové uzly $\sqrt2\cdot0{,}2243\approx0{,}317$, střed $2\cdot0{,}2243\approx0{,}449$. Tři listy se staly nerozlišitelnými. Izolovaný uzel (samostatná komponenta) se nezměnil. Nejrychleji zmizela vysokofrekvenční složka ($\mu=-0{,}25$), pomaleji střední ($\mu=0{,}5$).

Pro srovnání: při normalizaci po řádcích konverguje $(\widetilde D^{-1}\widetilde A)^k x$ ke **konstantní** hodnotě na komponentě (zde 0,2) – k průměru váženému stupni.

### 1.4 S vahami a nelinearitami

Signál mohou zesilovat matice vah $W$. ReLU sama normu nezvětšuje: $\lvert\max(0,z)\rvert\le\lvert z\rvert$ po prvcích, je 1-lipschitzovská; mění však množinu aktivních souřadnic, a tím komplikuje spektrální analýzu. Proto je rigorózní výsledek složitější. Oono a Suzuki (2020) ukázali, že za určitých podmínek na velikost vah se výstupy hluboké GCN exponenciálně rychle přibližují k podprostoru, kde jsou příznaky určeny jen stupni a komponentami – model ztrácí schopnost rozlišovat uzly.

### 1.5 Co se s tím dělá

Metody se dělí do několika skupin (zde jen názvy pro orientaci):

- **reziduální spojení** (residual): $H^{(l+1)}=\sigma(SH^{(l)}W^{(l)})+H^{(l)}$ – navržená už v příloze B Kipfa a Wellinga; GCNII;
- **oddělení předpovědi a šíření**: APPNP (šíření podle personalizovaného PageRanku s „návratem“ k původním příznakům);
- **kombinace reprezentací různých vrstev**: JKNet;
- **normalizace a náhodné odstraňování hran**: PairNorm, DropEdge.

### 1.6 Jak přehlazování rozpoznat

**Pokles přesnosti s hloubkou nestačí.** Hluboká GCN může fungovat hůře i z jiných důvodů: obtížnější optimalizace, zanikající nebo explodující gradienty, roste počet parametrů a přeučení. Proto je kromě přesnosti potřeba míra toho, nakolik se reprezentace uzlů staly podobnými.

**Proč ne eukleidovská vzdálenost.** Průměrná párová eukleidovská vzdálenost mezi řádky $H$ je citlivá na měřítko. V limitě symetrické normalizace jsou řádky uvnitř komponenty úměrné $\sqrt{\widetilde d_v}$ (oddíl 1.2): míří stejným směrem, ale mají různou délku, proto eukleidovská vzdálenost nekonverguje k nule ani v úplně „vyhlazeném“ stavu.

**Kosinová vzdálenost mezi sousedy.** Pohodlnou mírou je průměrná kosinová vzdálenost mezi reprezentacemi **sousedních** uzlů poslední skryté vrstvy:

Kosinus není definován, je-li jeden z vektorů nulový (například po ReLU se mohou všechny složky reprezentace vynulovat). Proto se průměr bere jen přes hrany, jejichž oba konce mají nenulovou reprezentaci:

```math
E_+=\left\{\{u,v\}\in E:\ \lVert h_u\rVert>0,\ \lVert h_v\rVert>0\right\},\qquad D_{\cos}=\frac{1}{\lvert E_+\rvert}\sum_{\{u,v\}\in E_+}\left(1-\frac{h_u^\top h_v}{\lVert h_u\rVert \lVert h_v\rVert}\right).
```

Kosinus nezávisí na délce vektorů, proto jej činitel $\sqrt{\widetilde d_v}$ neovlivňuje: je-li limitní reprezentace komponenty nenulová, v limitě přehlazování $D_{\cos}\to0$. Výhrady:

- **vyloučené hrany** – spolu s $D_{\cos}$ je třeba uvádět podíl hran, které nevešly do $E_+$; je-li $E_+$ prázdná, metrika není definována;
- **komponenty souvislosti** – součet probíhá jen přes hrany, proto se dvojice z různých komponent neporovnávají a izolované uzly do míry nevstupují.

Společný pokles přesnosti a $D_{\cos}$ s rostoucí hloubkou je svědectvím ve prospěch přehlazování, nikoli důkazem: ostatní příčiny zhoršení je při analýze stále třeba zohlednit.

## 2. Heterofilie

### 2.1 Jev

**Heterofilní** graf – hrany častěji spojují uzly **různých** tříd (hranová homofilie $h$ je nízká, část 07). Příklady z literatury: sítě webových stránek univerzit (Texas $h\approx0{,}11$, Wisconsin $\approx0{,}21$, Cornell $\approx0{,}30$), Wikipedie (Chameleon $\approx0{,}23$, Squirrel $\approx0{,}22$), síť herců (Actor $\approx0{,}22$). Na takových grafech GCN nezřídka prohrává i s MLP, který graf nevidí.

### 2.2 Vysvětlení

Při heterofilii jsou indikátorové signály tříd **vysokofrekvenční** (část 05). Jednoduchý příklad: cesta, na níž se třídy střídají A, B, A, B. Grafový operátor GCN s pevnou charakteristikou $1-\widetilde\lambda$ (část 06) zeslabuje právě tu složku, která nese štítek, a mísí příznaky uzlu s příznaky sousedů jiné třídy. (Je to vysvětlení na úrovni lineárního šíření; úplná síť s $W$ a ReLU může efekt částečně kompenzovat, ale základní GCN na takových grafech obvykle prohrává.)

### 2.3 Co se s tím dělá

- **oddělovat vlastní příznaky od příznaků sousedů** (nemísit je do jednoho součtu): GraphSAGE s konkatenací, H2GCN;
- **využívat vzdálená okolí** (sousedé sousedů mohou být téže třídy);
- **učit tvar filtru** a povolit i vysoké frekvence: GPR-GNN, FAGCN. Je to návrat k myšlence ChebNet (část 06): trénovatelné koeficienty polynomu místo pevné charakteristiky.

Výhrada: později (Platonov a spol., 2023) se ukázalo, že část populárních heterofilních datových sad má problémy (například opakující se uzly), a pro hodnocení byly navrženy nové sady. Závěry o heterofilii je vhodné ověřovat na několika datových sadách.

## 3. Vyjadřovací síla: Weisfeilerův–Lemanův test

### 3.1 Algoritmus 1-WL

**Weisfeilerův–Lemanův test** (1-WL, color refinement) je klasická heuristika pro ověřování izomorfismu grafů:

1. každému uzlu se přiřadí počáteční „barva“ (stejná nebo podle příznaků);
2. v každém kroku je nová barva uzlu = hash dvojice (vlastní barva, **multimnožina** barev sousedů);
3. opakovat, dokud se rozdělení do barev nepřestane měnit;
4. liší-li se histogramy barev dvou grafů, grafy jistě nejsou izomorfní; shodují-li se, test odpověď nedává.

Je to totéž schéma „agregace sousedů + aktualizace“ jako při předávání zpráv (část 04). Kipf a Welling v příloze A popisují vrstvu GCN jako diferencovatelné parametrizované zobecnění kroku 1-WL.

### 3.2 Výsledek Xu a spol. (2019)

- Jakákoli GNN s předáváním zpráv rozlišuje grafy **ne lépe** než 1-WL.
- Právě úrovně 1-WL dosahuje model s **injektivní** agregací – součtem s následným MLP: **GIN**, $h_v'=\mathrm{MLP}\big((1+\varepsilon)h_v+\sum_{u\in\mathcal N(v)}h_u\big)$.
- Agregace typu průměru nebo maxima ztrácejí informaci o multimnožině: například průměr nerozliší sousedy $\{a,b\}$ od $\{a,a,b,b\}$. Normalizovaný součet GCN také obecně není injektivní, proto je GCN obecně slabší než 1-WL.

### 3.3 Příklad, kde nepomůže nic z toho

Dva grafy na 6 uzlech: dva oddělené trojúhelníky a jeden cyklus o šesti uzlech. Každý uzel má právě dva sousedy. Při stejných počátečních příznacích 1-WL barvy nikdy nerozdělí a GCN vydá stejné výstupy ve všech uzlech obou grafů: v regulárním grafu $S\mathbf 1=\mathbf 1$ (všechny stupně se smyčkou jsou 3, všechny součty řádků jsou 1). Přitom jsou grafy zjevně různé: v jednom jsou trojúhelníky, ve druhém ne.

**Nakolik je to důležité pro klasifikaci uzlů.** V Planetoid mají uzly bohaté příznaky (tisíce slov) a ty rozlišují uzly lépe než struktura. Omezení 1-WL se silněji projevuje v úlohách na celých grafech (molekuly), kde je příznaků málo a struktura rozhoduje o všem.

## 4. Škálovatelnost

- **Full-batch trénování**: každý krok vyžaduje celou $S$ a reprezentace všech uzlů v každé vrstvě. Pro Coru je to maličkost, pro grafy s miliony uzlů se to do paměti GPU nevejde.
- **Exploze okolí**: trénujeme-li po minidávkách uzlů, je pro $L$ vrstev potřeba celé $L$-okolí každého uzlu dávky, a to roste přibližně jako (průměrný stupeň)$^L$.

Přístupy: **vzorkování sousedů** (GraphSAGE – pevný počet náhodných sousedů na každé úrovni), **rozdělení grafu na shluky** (Cluster-GCN), **vzorkování podgrafů** (GraphSAINT), **předvýpočet** šíření (SGC: $S^KX$ se spočítá jednou předem).

## 5. Vzdálené závislosti a over-squashing

Aby se uzly ve vzdálenosti $r$ navzájem ovlivnily, je potřeba nejméně $r$ vrstev, a mnoho vrstev vede k přehlazování. Kromě toho se informace z exponenciálně rostoucího okolí stlačuje do vektoru pevné délky, zejména v „úzkých místech“ grafu (mostech mezi komunitami). Alon a Yahav (2021) to nazvali **over-squashing**. Přehlazování a over-squashing společně omezují schopnost GCN využívat vzdálenou strukturu.

## 6. Další omezení základní GCN

- **Graf je pevný**: struktura se neučí; zašuměné nebo chybějící hrany model opravit nedokáže.
- **Váhy a příznaky hran**: základní vzorec pracuje s neváženým grafem. (`GCNConv` v PyG připouští skalární váhy hran, ale ne vektory příznaků hran.)
- **Orientované grafy**: odvození se opírá o symetrický laplacián; kontrakt vrstvy etapy 03 orientovaný vstup odmítá.
- **Stejný přístup ke všem sousedům**: váhy závisejí jen na stupních, ne na obsahu (část 04, izotropie).

## 7. Příbuzné modely

| Model | Myšlenka | Kterého omezení GCN se týká |
|---|---|---|
| **SGC** (Wu a spol., 2019) | odstranit nelinearity: $\mathrm{softmax}(S^KXW)$, $S^KX$ předpočítat | ukazuje, že hlavní síla GCN je v nízkofrekvenčním vyhlazování; škálovatelnost |
| **GraphSAGE** (Hamilton a spol., 2017) | vzorkování sousedů, konkatenace sebe a agregátu | škálovatelnost, induktivnost, heterofilie |
| **GAT** (Veličković a spol., 2018) | váhy sousedů se počítají pozorností podle příznaků | izotropie, pevné váhy |
| **GIN** (Xu a spol., 2019) | součet + MLP | vyjadřovací síla až na úroveň 1-WL |
| **APPNP** (Gasteiger a spol., 2019) | šíření podle personalizovaného PageRanku | přehlazování, vzdálené závislosti |
| **ChebNet** (Defferrard a spol., 2016) | trénovatelný polynomiální filtr stupně $K$ | pevný tvar filtru |
| **grafové transformery** | pozornost mezi všemi dvojicemi uzlů, poziční kódování z vlastních vektorů laplaciánu | vzdálené závislosti, over-squashing (úplná pozornost mezi všemi dvojicemi stojí řádově $N^2$; škálovatelné varianty používají přibližnou pozornost) |

Grafové transformery spojují myšlenky částí 04 a 05: lokální předávání zpráv a spektrální souřadnice uzlů. Dwivedi a Bresson (2020) navrhli používat vlastní vektory laplaciánu jako poziční kódování; GraphGPS (Rampášek a spol., 2022) kombinuje lokální předávání zpráv s globální pozorností a zvlášť se zabývá škálovatelnými variantami pozornosti s lineární složitostí.

## 8. Jak tyto vlastnosti ověřit experimentálně

Část tvrzení této části lze ověřit na Planetoid malým experimentem. Omezení 1-WL, škálovatelnost a obecná role heterofilie vyžadují jiná data a formulace (oddíly 2–4). Tabulka obsahuje příklady možných experimentů, nikoli plán konkrétního projektu.

| Tvrzení | Experiment | Co se očekává |
|---|---|---|
| graf pomáhá | GCN proti MLP na týchž příznacích a rozdělení | GCN znatelně výše na homofilních grafech |
| hlavní síla je ve vyhlazování | GCN proti SGC ($K=2$) | blízká přesnost |
| přehlazování | přesnost a kosinová vzdálenost mezi sousedy $D_{\cos}$ při různé hloubce | maximum přesnosti při 2–3 vrstvách, poté společný pokles přesnosti a $D_{\cos}$ |
| role normalizace | symetrická proti normalizaci po řádcích | malý rozdíl |
| role smyček | $S$ proti $D^{-1/2}AD^{-1/2}$ bez smyček | hůře nebo méně stabilně bez smyček |
| stabilita výsledku | několik seedů a náhodná rozdělení | rozptyl řádově procento |
| homofilie | spočítat $h$ pro Coru, CiteSeer, PubMed | řádově 0,74–0,81 |
| struktura bez příznaků | GCN s jednotkovou maticí místo $X$ | nižší než s příznaky |

## 9. Souvislost s projektem

| Vlastnost | Kde se projevuje v etapě 03 |
|---|---|
| komponenty jsou nezávislé, izolovaný uzel si zachovává sebe | kontrola C6 a příklad přehlazování (uzel 4) |
| vlastní vektor $\sqrt{\widetilde d}$ | oddíl „Proč je normalizace symetrická“ průvodce etapou 03 |
| složení bez nelinearity = $S^2XW$ | oddíl 2.3 průvodce etapou 03 (základ SGC) |
| orientované grafy se nepodporují | kontrola C9, kontrakt grafu |

## Otázky k samostatnému ověření

1. Co je přehlazování a k čemu konverguje $S^kx$ na souvislé komponentě?
2. Proč se uzly v limitě liší jen stupněm?
3. Čím se limita při symetrické normalizaci liší od limity při normalizaci po řádcích?
4. Proč GCN funguje špatně na heterofilních grafech? Vysvětlete ve frekvenčních pojmech.
5. Popište jeden krok algoritmu 1-WL.
6. Proč GNN s předáváním zpráv nemůže rozlišovat grafy lépe než 1-WL?
7. Proč GCN nerozliší dva trojúhelníky a šestiúhelník při stejných příznacích?
8. Co je exploze okolí?
9. Čím se over-squashing liší od přehlazování?
10. Jaký experiment ukáže, že graf skutečně pomáhá?
11. Co mají ChebNet, GPR-GNN a grafové transformery společného z hlediska části 05?

## Odpovědi

1. Sbližování příznaků všech uzlů komponenty při mnoha vrstvách; $S^kx\to$ vektor úměrný $\sqrt{\widetilde d}$ na komponentě.
2. Přežívá jen vlastní číslo 1 s vlastním vektorem $\sqrt{\widetilde d}$; koeficient je jeden na komponentu.
3. Symetrická dává vektor úměrný $\sqrt{\widetilde d}$; po řádcích konstantní vektor na komponentě.
4. Při heterofilii mohou indikátorové signály tříd obsahovat podstatnou vysokofrekvenční složku. Lineární grafový operátor $S$ mísí příznaky sousedů různých tříd a může zeslabovat užitečné rozdíly. Jeho charakteristika $g(\widetilde\lambda)=1-\widetilde\lambda$ není v absolutní hodnotě monotónní, proto nelze tvrdit, že každá vyšší frekvence je potlačena silněji než každá nižší. Toto vysvětlení se týká operátoru $S$; chování celé GCN s trénovatelnými $W$ a ReLU vyžaduje samostatné výhrady.
5. Nová barva uzlu = hash(vlastní barva, multimnožina barev sousedů).
6. Dal-li 1-WL dvěma uzlům stejné barvy, jsou jejich zakořeněné stromy okolí stejné a jakákoli GNN s předáváním zpráv pro ně vypočítá stejné reprezentace.
7. Oba grafy jsou 2-regulární; při stejných příznacích $S\mathbf 1=\mathbf 1$ a všechny uzly mají v každé vrstvě stejné vstupy.
8. Růst počtu uzlů potřebných k výpočtu výstupu jednoho uzlu, přibližně jako (průměrný stupeň)$^L$ s počtem vrstev $L$.
9. Přehlazování je ztráta rozdílů mezi reprezentacemi uzlů při opakovaném šíření. V lineárním modelu $S^kX$ jsou limitní řádky uvnitř komponenty určeny jejím společným vektorem a činitelem $\sqrt{\widetilde d_v}$; při nenulovém společném vektoru se shodují směrem, ale ne nutně hodnotou. Over-squashing je stlačení informace z velkého okolí do reprezentace pevné dimenze, zejména při přenosu přes úzká místa grafu. Jsou to různé mechanismy; pokles přesnosti sám o sobě nedokazuje ani jeden z nich.
10. Srovnání GCN s MLP na týchž příznacích a rozdělení a s laděním hyperparametrů pro oba modely.
11. Všechny využívají spektrum laplaciánu pružněji než GCN: učí tvar filtru nebo používají vlastní vektory jako souřadnice uzlů.

## Zdroje

- T. N. Kipf, M. Welling, *Semi-Supervised Classification with Graph Convolutional Networks*, ICLR 2017, přílohy A–B: <https://arxiv.org/abs/1609.02907>
- Q. Li, Z. Han, X.-M. Wu, *Deeper Insights into Graph Convolutional Networks for Semi-Supervised Learning*, AAAI 2018: <https://arxiv.org/abs/1801.07606>
- K. Oono, T. Suzuki, *Graph Neural Networks Exponentially Lose Expressive Power for Node Classification*, ICLR 2020: <https://arxiv.org/abs/1905.10947>
- K. Xu a spol., *How Powerful are Graph Neural Networks?* (GIN), ICLR 2019: <https://arxiv.org/abs/1810.00826>
- J. Zhu a spol., *Beyond Homophily in Graph Neural Networks*, NeurIPS 2020: <https://arxiv.org/abs/2006.11468>
- O. Platonov a spol., *A Critical Look at the Evaluation of GNNs under Heterophily: Are We Really Making Progress?*, ICLR 2023: <https://arxiv.org/abs/2302.11640>
- U. Alon, E. Yahav, *On the Bottleneck of Graph Neural Networks and its Practical Implications*, ICLR 2021: <https://arxiv.org/abs/2006.05205>
- F. Wu a spol., *Simplifying Graph Convolutional Networks*, ICML 2019: <https://arxiv.org/abs/1902.07153>
- J. Gasteiger (Klicpera), A. Bojchevski, S. Günnemann, *Predict then Propagate: Graph Neural Networks meet Personalized PageRank* (APPNP), ICLR 2019: <https://arxiv.org/abs/1810.05997>
- V. P. Dwivedi, X. Bresson, *A Generalization of Transformer Networks to Graphs*, 2020: <https://arxiv.org/abs/2012.09699>
- L. Rampášek a spol., *Recipe for a General, Powerful, Scalable Graph Transformer* (GraphGPS), NeurIPS 2022: <https://arxiv.org/abs/2205.12454>
- W. L. Hamilton, R. Ying, J. Leskovec, *Inductive Representation Learning on Large Graphs*, NeurIPS 2017: <https://arxiv.org/abs/1706.02216>
- P. Veličković a spol., *Graph Attention Networks*, ICLR 2018: <https://arxiv.org/abs/1710.10903>

---

[Obsah](README.cs.md) | [← 07. Úloha a trénování](07_task_and_training.cs.md) | Přílohy: [AA. Historie GCN](AA_gcn_history.cs.md), [AB. GCN na výukovém grafu](AB_gcn_on_example.cs.md)
