# Etapa 03. Vrstva GCN: implementace a kontroly na malých grafech

[English](README.md) | [Русский](03_gcn_layer_check.ru.md) | [Čeština](03_gcn_layer_check.cs.md)

Jedna vrstva GCN transformuje příznaky uzlů s ohledem na jejich okolí. V [notebooku etapy 03](03_gcn_layer_check.ipynb) ([Otevřít v Colabu](https://colab.research.google.com/drive/1FKgFk_neS68xgbTOaJ2efxwzKaGSD2R8)) je tato operace implementována v PyTorch a ověřena na malých grafech. Níže postupně probereme její matematický význam, strukturu kódu, derivace a kontroly C1–C10.

Etapa 03 přechází od popisu dat k první části modelu. Etapy 01 a 02 zjistily, které příznaky, štítky a odkazy jsou v Cora, CiteSeer a PubMed k dispozici. Zde implementujeme jednu operaci, kterou bude model transformovat příznaky s využitím grafu. Žádný dataset se nenačítá; není zde trénování, klasifikační ztráta, krok optimalizátoru ani přesnost. Shoda kontrol znamená, že operace a její derivace jsou počítány správně, nikoli že je graf užitečný pro klasifikaci.

## Teoretický základ vrstvy

### Co dělá jedna vrstva grafové konvoluce

V etapách 01–02 byl každý uzel popsán řádkem příznaků $x_v$: pro Cora jde o 1433 binárních indikátorů slov. Vrstva neuronové sítě převádí takový řádek na nový číselný popis uzlu, **reprezentaci**. Obyčejná lineární vrstva to dělá pro každý uzel zvlášť: $h_v = x_v W$, kde matice vah $W$ je sdílena všemi uzly. Odkazy mezi články se nepoužívají.

Vrstva grafové konvoluce, GCN, kombinuje informace od sousedů a od samotného uzlu se sdílenou lineární transformací příznaků. Graf určuje, **čí** příznaky se účastní a s jakými koeficienty, a matice vah W určuje, **jak** se jejich příznaky transformují. V lineární části, o které je zde řeč, je míchání před násobením W a míchání po něm matematicky ekvivalentní. Kód nejprve spočítá XW a poté použije grafový operátor. Stejná W se používá ve všech uzlech, včetně uzlů v různých komponentách; samotné předávání zpráv zůstává uvnitř komponenty. Toto rozlišení probírá také [průvodce etapou 02](../02-citeseer-pubmed-overview/02_citeseer_pubmed_data_check.cs.md).

Jedna vrstva pokrývá sousedy ve vzdálenosti jednoho kroku. Dvě po sobě jdoucí vrstvy pokrývají uzly ve vzdálenosti až dvou kroků – to je receptivní pole popsané pro Cora v oddílu 9.1 [průvodce etapou 01](../01-cora-baseline/01_cora_data_check.cs.md). Etapa 03 ověřuje jednu vrstvu; dvouvrstvý model patří do další etapy.

### Matice sousednosti, smyčky a stupně

Neorientovaný graf o $N$ uzlech lze zapsat jako **matici sousednosti** $A$ o rozměru $N \times N$: $A_{vu} = 1$, jsou-li uzly $u$ a $v$ propojeny, a $0$ jinak. Pro neorientovaný graf je $A$ symetrická. Načtená data Planetoid nemají smyčky, takže diagonála $A$ je nulová.

Vynásobí-li se $A$ maticí příznaků $X$, je řádek $v$ výsledku součtem příznaků sousedů uzlu $v$, avšak bez vlastních příznaků uzlu. Vrstva proto ke každému uzlu přidá jednu **smyčku**: $\widetilde{A} = A + I$, kde $I$ je jednotková matice. Jde o operaci modelu, nikoli o opravu dat: v etapách 01–02 byla absence smyček vlastností načteného grafu, zatímco zde se smyčky zavádějí záměrně, přesně jedna na uzel.

**Stupeň** včetně smyčky je $\widetilde{d}_v = \sum_u \widetilde{A}_{vu}$, tedy počet sousedů plus jedna. Izolovaný uzel má $\widetilde{d}_v = 1$, nikoli 0. To je důležité pro normalizaci: bez smyček by stupeň izolovaného uzlu byl nulový a koeficient $1/\sqrt{d_v}$ by nebyl definován.

### Proč je normalizace symetrická

Měřítko prostého součtu může silně záviset na počtu sousedů. Mají-li všichni sousedé stejný skalární příznak 1, dostane uzel se 168 sousedy součet 168 a uzel s jedním sousedem 1. U libovolných příznaků růst zaručen není: kladné a záporné členy se mohou vyrušit. Normalizace omezuje vliv počtu odkazů; neslibuje stejné měřítko pro každý výstup. Vrstva Kipfa a Wellinga používá **symetrickou normalizaci**

```math
S = \widetilde{D}^{-1/2} \widetilde{A} \widetilde{D}^{-1/2}, \qquad S_{vu} = \frac{\widetilde{A}_{vu}}{\sqrt{\widetilde{d}_v \widetilde{d}_u}},
```

kde $\widetilde{D}$ je diagonální matice stupňů. V notebooku se tato matice značí $S$; v článku je zapsána jako $\hat{A}$.

Tuto normalizaci lze snadno zaměnit s **normalizací po řádcích** $\widetilde{D}^{-1}\widetilde{A}$, při níž se každý řádek dělí stupněm svého uzlu a výsledkem je obyčejný průměr příznaků uzlu a jeho sousedů. V symetrické variantě závisí váha odkazu na stupních **obou** koncových uzlů. Součet řádku $S$ se proto obecně nerovná jedné a $SX$ není průměr, ale kombinace vážená stupni. Pro tentýž přijímající uzel dostane soused s větším stupněm za jinak stejných podmínek menší koeficient; příspěvek celého vektoru závisí také na samotných příznacích souseda.

Podmíněný příklad: jsou-li maticové stupně uzlů v a u po přidání smyček 4 a 2, pak při normalizaci po řádcích je příspěvek $u$ k $v$ roven $1/4$ a příspěvek $v$ k $u$ roven $1/2$. Při symetrické normalizaci jsou oba rovny $1/\sqrt{4 \cdot 2} = 1/\sqrt 8 \approx 0.354$. Právě tato čísla se objeví na testovacím grafu oddílu 4.

Ve spektrálním odvození Kipfa a Wellinga se po aproximaci prvního řádu a svázání koeficientů objeví operátor $I+D^{-1/2}AD^{-1/2}$. Zde se D vztahuje ke grafu **před** přidáním smyček; tento tvar vyžaduje kladné stupně nebo zvláštní konvenci pro izolované uzly. Jeho spektrum leží v $[0,2]$, takže opakované použití může některé složky signálu zesilovat. Autoři jej nahrazují operátorem S, v němž se smyčky přidávají před normalizací; to je **renormalization trick** (renormalizační trik). Oba vzorce definují různé matice, nikoli dvě pořadí výpočtu jednoho vzorce. Viz [článek, oddíl 2.2](https://arxiv.org/html/1609.02907#S2.SS2).

Souvislost s laplaciánem lze pochopit přímo z definice. **Laplacián** grafu se smyčkami je zde $\widetilde L=\widetilde D-\widetilde A$: na diagonále jsou součty vah řádků bez smyčky a mimo diagonálu záporné váhy odkazů. Normalizovaný laplacián

```math
\widetilde L_{\mathrm{sym}}=\widetilde D^{-1/2}(\widetilde D-\widetilde A)\widetilde D^{-1/2}=I-S
```

dává do souvislosti rozdíly mezi sousedními hodnotami s působením operátoru. Pro vektor f je jeho kvadratická forma

```math
f^\top\widetilde L_{\mathrm{sym}}f=\frac12\sum_{v,u}\widetilde A_{vu}\left(\frac{f_v}{\sqrt{\widetilde d_v}}-\frac{f_u}{\sqrt{\widetilde d_u}}\right)^2.
```

Součet běží přes uspořádané dvojice, odtud koeficient 1/2; smyčka dává nulový člen. Jde o algebraické vysvětlení, nikoli o samostatný vypočtený experiment notebooku. Vlastní vektor operátoru je směr signálu, který S pouze násobí číslem, vlastním číslem. Zejména $S\sqrt{\widetilde d}=\sqrt{\widetilde d}$, kde se odmocnina bere po prvcích. Zachovávaný směr je tedy vázán na stupně; nejde o tvrzení, že se zachovává obyčejný průměr řádků. Normalizovaný operátor má spektrum v $[-1,1]$, nemusí však mít jen kladná vlastní čísla. Bez dalších předpokladů z toho nelze odvodit nic o chování trénovatelné sítě s W a nelinearitami. Vlastní vektory se zde nepočítají a účinek opakovaného vyhlazování se nezkoumá.

Normalizace sousednosti a normalizace příznaků jsou různé operace. První určuje váhy agregace po grafu a je součástí vrstvy. Druhá mění řádky $X$ před jejich předáním modelu; probíraly ji etapy 01–02 a v tomto notebooku se neprovádí.

### Vrstva jako vzorec

Lineární část vrstvy je

```math
Z = S (XW) + \mathbf{1} b^{\top},
```

kde $X$ má rozměr $N \times F_{\mathrm{in}}$, $W$ má rozměr $F_{\mathrm{in}} \times F_{\mathrm{out}}$ a volitelný **posun** (bias) $b$ má délku $F_{\mathrm{out}}$. Zápis $\mathbf{1} b^{\top}$ znamená, že se stejný vektor $b$ přičte ke každému řádku. Další reprezentace se získá nelinearitou, například $H = \mathrm{ReLU}(Z)$; v notebooku se používá mimo vrstvu.

Matematicky platí $(SX)W=S(XW)$: jde o asociativitu maticového součinu pro kompatibilní rozměry. Je-li $F_{\mathrm{out}}<F_{\mathrm{in}}$, je pro následnou agregaci výhodné nejprve spočítat XW, protože se po hranách předává méně sloupců. Pro příklad s příznaky Cora je vstupní šířka 1433, jde však o vysvětlení rozměrů, nikoli o běh na Cora provedený zde. Je-li výstupní šířka větší než vstupní, argument o kompresi už neplatí. Odhad nákladů zvolené cesty: řádově $NF_{\mathrm{in}}F_{\mathrm{out}}$ pro husté XW a $\mathrm{nnz}(S)F_{\mathrm{out}}$ pro řídký součin; jde o odhad počtu operací, nikoli o měření času. V konečné přesnosti se matematicky rovné výrazy mohou lišit v posledních číslicích.

Zápis je vhodné číst podle os. N je počet uzlů; $F_{\mathrm{in}}$ je počet vstupních příznaků, $F_{\mathrm{out}}$ počet výstupních příznaků. V testu má X tvar 5×3, W 3×2 a XW i Z 5×2. Například první sloupec W definuje jednu lineární kombinaci tří vstupních příznaků, druhý sloupec jinou; stejná kombinace se použije na každý uzel. Poté S sbírá vážené součty řádků. Vektor b délky 2 se přičte ke každému uzlu, tj. mění příznaky, nikoli počet řádků. Výstupy zde nejsou pravděpodobnosti tříd: není definován softmax ani klasifikační úloha.

### Řídká matice a řídké násobení

$S$ má nenulovou hodnotu jen pro dvojice propojených uzlů a na diagonále. Má-li **kanonizovaný** `edge_index` $E$ různých sloupců bez smyček, má $S$ přesně $E + N$ nenulových prvků. Pro Cora by to bylo $10556 + 2708 = 13264$ z $2708^2 \approx 7.3$ milionu buněk – hodnota získaná aritmetikou z výsledků etapy 01, nikoli vypočtená tímto notebookem. Řídký tenzor PyTorch ve formátu COO ukládá jen souřadnice a hodnoty nenulových prvků a `torch.sparse.mm` jej násobí hustou maticí, aniž by vytvářel husté $S$. Stejný princip řídkého ukládání probírá pro příznaky oddíl 5.5 [průvodce etapou 01](../01-cora-baseline/01_cora_data_check.cs.md).

### Co znamená ověřit implementaci

Vrstvu lze naprogramovat chybně tak, že přesto dává věrohodná čísla správného tvaru. Kontrola proto porovnává výsledek s **referencemi** – jinými způsoby, jak získat tutéž odpověď. Reference je užitečná jen tehdy, je-li nezávislá: porovnání implementace s jejím vlastním mezivýsledkem se shoduje při jakékoli chybě, která je oběma společná.

Notebook používá tři druhy referencí. Hustý výpočet sestavuje matice znovu ze samostatného popisu grafu. Vrstva `GCNConv` z PyTorch Geometric poskytuje samostatnou knihovní implementaci téhož vzorce. Numerické derivace ověřují gradienty bez použití automatického derivování. Kromě toho se kontrolují vlastnosti, které musí platit pro každou správnou implementaci: chování bez hran, na nesouvislém grafu a při permutaci uzlů.

Čísla s pohyblivou řádovou čárkou mají konečnou přesnost. Vzdálenost od 1 k nejbližšímu většímu reprezentovatelnému číslu je **strojové epsilon**: asi $2.22\cdot10^{-16}$ pro float64 a $1.19\cdot10^{-7}$ pro float32. Jde o vlastnost formátu v okolí jedničky, nikoli o univerzální absolutní chybu libovolného výpočtu. Na chybu má vliv měřítko dat, délka součtů, pořadí operací i odečítání blízkých čísel. Při porovnání hodnoty a s očekávaným prvkem e se používá podmínka $|a-e|\le\mathrm{atol}+\mathrm{rtol}|e|$. Absolutní část je důležitá v blízkosti nuly, relativní u velkých hodnot. Například při e=0 je relativní část nulová, takže samotné rtol nepřipustí ani malý nenulový absolutní rozdíl. Tolerance se stanoví před během a nezvyšují se kvůli dosažení PASS.

## 1. Příprava: nástroje, reprodukovatelnost a přesnost

PyTorch poskytuje tenzory, řídké násobení a automatické derivování. PyG se používá jen v referenčních kontrolách, prostřednictvím `GCNConv`; vlastní vrstva je napsána v čistém PyTorch. NumPy slouží k zaznamenání verzí. Podmíněná buňka instaluje PyG 2.8.1 pouze v Colabu.

Instalační buňka a buňka s importy hrají různé role. První zajišťuje, že je referenční knihovna v Colabu k dispozici, druhá načítá používané třídy. Výstup importu uchovává jedno FutureWarning o zastaralém `torch.jit.script`; jde o zprávu o API, nikoli o traceback ani selhání matematické kontroly. Varování se neskrývají. Sada knihoven je zaznamenána samostatnými výstupy notebooku, výpis celého prostředí však není součástí teorie vrstvy.

Hlavní výpočty probíhají na CPU ve `float64`, krátká kontrola C9 ve `float32`. Náhodné vstupy pocházejí z generátoru se semínkem (seed) 1729. Tolerance jsou zapsány v jedné buňce před všemi kontrolami: pro `float64` `atol` $= 10^{-10}$ a `rtol` $= 10^{-9}$; pro `float32` $10^{-6}$ a $10^{-5}$; pro numerický gradient krok $10^{-6}$ s `atol` $= 10^{-5}$ a `rtol` $= 10^{-3}$. Samostatná nulová tolerance `EXACT` vyžaduje přesnou rovnost, například u zkopírovaných vah.

`float64` byl zvolen pro kontroly, nikoli jako povinný typ pro budoucí trénování. Dvojitá přesnost usnadňuje oddělit malé odchylky od programátorských chyb; sama o sobě nezaručuje danou chybu. Je zvlášť důležité odlišovat porovnání analytických výsledků od numerického derivování, kde se chyba zesiluje dělením malým krokem. Tvrzení „každá chyba řádu 10⁻¹⁰ nutně znamená vadu kódu“ je mylné: v C4 vznikají chyby tohoto řádu i při správném vzorci. Volba typu pro model na Cora patří do samostatného protokolu; načtené příznaky Cora jsou float32.

Semínko určuje počáteční stav generátoru pseudonáhodných čísel. V notebooku řídí globální `torch.manual_seed` inicializaci modulů, zatímco samostatný `torch.Generator` se stejným semínkem řídí posloupnost vstupů X/W/b/R. Jde o různé stavy generátorů. Pro reprodukci záleží na pořadí volání i na skutečných vstupech, proto se matice vypisují. `torch.set_printoptions` mění jen zobrazení; zaokrouhlení pomocí `torch.round(..., decimals=2)` skutečně mění vygenerované vstupy před výpočtem.

## 2. Vrstva GCN: kontrakt a vzorce

### 2.1 Kontrakt grafu

**Kontrakt** je explicitně zapsaná sada podmínek, za nichž musí funkce pracovat správně, spolu s pravidly pro všechny ostatní vstupy. Vrstva podporuje jednoduchý, nevážený, neorientovaný graf na $N \ge 1$ explicitně zadaných uzlech $0, \dots, N-1$.

Sloupec `(u, v)` v `edge_index` je zpráva od zdroje `u` k cíli `v`. V matici mu odpovídá prvek $A_{vu}$: řádek je cíl, sloupec je zdroj. Řádek $v$ součinu $SX$ pak sbírá zprávy přicházející do $v$. Jde o stejnou konvenci `source_to_target` jako v PyG a o stejné čtení sloupců jako v etapě 01, kde jsou načtené sloupce seřazeny podle cíle.

Každý odkaz mezi různými uzly musí být přítomen v obou směrech. Orientovaný vstup se tiše nesymetrizuje, ale vyvolá chybu, stejně jako index mimo $[0, N)$. Opakované sloupce se považují za opakování jedné jednoduché hrany, nikoli za váhu, a odstraňují se. Vstupní smyčky se také odstraní, načež se ke každému uzlu přidá přesně jedna smyčka. Počet uzlů se předává explicitně, takže izolované uzly, včetně těch s největšími indexy, se neztratí. Vstupní `edge_index` se na místě nemění.

Odmítnutí tiché symetrizace je záměrné rozhodnutí. Kdyby vrstva sama připisovala opačné sloupce, omylem dodaný orientovaný graf by se bez varování proměnil v jiný graf. Pro data Planetoid ověřená v etapách 01–02 platí všechny podmínky kontraktu: nejsou žádné smyčky ani opakování a každý sloupec má svůj opačný.

Symetrie vstupu má pro kontroly důsledek: pro symetrický graf platí $S = S^{\top}$. Záměna řádků a sloupců – $A$ místo $A^{\top}$ – tedy na takových grafech výsledek nezmění. Kontrakt vylučuje orientované grafy a tato mez kontrol se shoduje s mezí podporovaných vstupů.

Například sloupec `(2, 1)` znamená příspěvek řádku uzlu 2 k řádku uzlu 1, tedy prvek A[1,2]. Neorientovaný graf má i opačný sloupec, takže A[1,2]=A[2,1]. Pro vlastní operátor se hodnoty zadávají na souřadnicích `(dst, src)`. Kontrola orientovaného vstupu zde ověřuje odmítnutí nepodporovaného případu; neověřuje správnost orientované konvoluce.

### 2.2 Normalizovaná sousednost

Tento oddíl notebooku zapisuje vzorec $S$ a zdůrazňuje tři jeho vlastnosti. Normalizace je symetrická, nikoli po řádcích. Součty řádků $S$ se obecně nerovnají jedné. Normalizace sousednosti je součástí vrstvy a není normalizací příznaků. Teoretický význam těchto tvrzení je probrán výše, v části „Teoretický základ vrstvy“.

Normalizace nečiní všechny odkazy rovnými. Pro uzel s maticovým stupněm $\widetilde d_v$ dostane vlastní člen váhu $1/\widetilde d_v$ a soused u váhu $1/\sqrt{\widetilde d_v\widetilde d_u}$. U izolovaného uzlu zůstává jen jeho vlastní smyčka a S[v,v]=1. „Stupeň se smyčkou“ znamená v celém tomto průvodci součet řádku matice: jednotkový diagonální prvek se počítá jednou. To se liší od kombinatorické konvence, podle níž smyčka v neorientovaném grafu přidává ke stupni dvě.

### 2.3 Vrstva, posun a nelinearita

Vlastní vrstva počítá $Z = S(XW) + \mathbf{1}b^{\top}$. Součin $XW$ je hustý, součin s $S$ řídký. Posun se přičítá **po** agregaci, jako v `GCNConv`, takže každý uzel dostane stejné $b$ a izolovaný uzel vydá $X_i W + b$. Vzorec článku odpovídá `bias=False`; varianta `bias=True` se ověřuje zvlášť, protože `GCNConv` ve výchozím nastavení posun používá.

Přísně matematicky je při nenulovém b zobrazení X→Z afinní: skládá se z lineární části S(XW) a konstantního posunu. Výraz „lineární blok“ v popisu kódu označuje fázi před nelinearitou a toto rozlišení neruší.

Kdyby se posun přičítal před agregací, násobil by se maticí $S$ a uzly s různými součty řádků by dostaly různé posuny. Poloha posunu tedy není stylistický detail, ale součást definice vrstvy, kterou je třeba sladit s referencí.

Nelinearita se používá mimo vrstvu: všechny numerické kontroly porovnávají lineární výstup $Z$ a gradienty před nelinearitou. $S$ je pevná: její hodnoty se netrénují, nevyžadují gradienty a vrstva je neukládá do mezipaměti. Při každém volání se předává stejná $S$.

Je to vidět na C1. Kdyby se b přičetlo ke všem řádkům XW **před** násobením maticí S, dostal by uzel 1 hodnotu $\left(\tfrac14+3/\sqrt8\right)b\approx1.31066b$ a list $\left(\tfrac12+1/\sqrt8\right)b\approx0.85355b$. V přijaté definici, s posunem po agregaci, dostane každý uzel přesně b. Na regulárním grafu se součty řádků 1 by rozdíl mohl zůstat skrytý; nestejné stupně C1 jej zviditelňují.

ReLU je definována jako $\max(0,z)$ pro každý prvek. Umožňuje, aby složení vrstev překročilo afinní zobrazení vstupu. Při pevných grafových operátorech zůstává složení bloků bez nelinearit afinním zobrazením celé matice X. To neznamená, že se rovná jedné vrstvě se stejnou S: i bez posunu obsahují dvě vrstvy S² a dosahují vzdálenějších sousedů. V bodě z=0 nemá ReLU obvyklou oboustrannou derivaci, takže kontrola hladkého lineárního dopředného průchodu před ReLU odděluje chyby vrstvy od zvláštností numerického derivování v bodech zlomu.

## 3. Vlastní implementace

Implementace se skládá ze tří funkcí a jednoho modulu PyTorch. PyG se v tomto oddílu nepoužívá.

`canonical_edge_index` kontroluje vstup vůči kontraktu a vrací jednoduchý seznam hran bez smyček, seřazený, s oběma směry každého odkazu. Nejprve kontroluje typ `num_nodes`, typ `torch.long`, tvar $2 \times E$ a rozsah indexů. Poté se zahodí smyčky a dvojice se zakódují klíčem $u \cdot N + v$ – stejnou technikou jako v oddílu 3 [průvodce etapou 01](../01-cora-baseline/01_cora_data_check.cs.md). `torch.unique` na klíčích zároveň odstraní opakování a seřadí. Symetrie se kontroluje porovnáním seřazených klíčů se seřazenými klíči opačných dvojic: obě množiny se shodují právě tehdy, když má každý sloupec svůj opačný.

`normalized_adjacency` zavolá kanonizaci, přidá ke sloupcům jednu smyčku `(i, i)` na uzel a spočítá stupně operací `index_add_`: každý záznam přidá jedničku k řádku svého cíle. Jde o součty řádků $\widetilde{A}$. Poté `deg.pow(-0.5)` dává $\widetilde{d}^{-1/2}$; k dělení nulou nedochází, protože po přidání smyček je každý stupeň alespoň jedna. Hodnota každého záznamu se rovná součinu $\widetilde{d}_v^{-1/2}\widetilde{d}_u^{-1/2}$ pro jeho koncové uzly. Ze souřadnic a hodnot vytvoří `torch.sparse_coo_tensor` řídkou matici a `coalesce` seřadí souřadnice.

Operace `coalesce` slučuje záznamy se shodnými souřadnicemi **sečtením** jejich hodnot. Proto se opakování odstraňují dříve, během kanonizace: jinak by se shodné souřadnice sečetly jako samostatné příspěvky a sémantika jednoduchého grafu by se ztratila. Po normalizaci to nemusí nutně znamenat, že se výsledný výstup zdvojnásobí. Notebook to samostatně ukazuje v kontrole C7.

`gcn_layer` je funkcionální podoba vrstvy. Vyžaduje sloučený (coalesced) řídký tenzor COO, pevnou S bez gradientu a konzistentní tvary, dtype a zařízení pro X/W/b. Poté spočítá `torch.sparse.mm(S, X @ W)` a případně přičte b. Slovo coalesced znamená, že souřadnice COO jsou jedinečné a v lexikografickém pořadí; neznamená „komprimovanou matici“ ve smyslu CSR ani zmenšení tvaru N×N. Nesoulad float32/float64 vyvolá explicitní chybu místo implicitního převodu.

`GCNLayer` ukládá W a b jako parametry modulu PyTorch a volá `gcn_layer`. W používá rovnoměrnou inicializaci Glorot (Xavier) s gain=1: meze jsou $\pm\sqrt{6/(F_{\mathrm{in}}+F_{\mathrm{out}})}$. Jejím účelem je sladit počáteční rozptyl s počty vstupů a výstupů za standardních předpokladů o signálech; nezaručuje zachování měřítka libovolné hluboké sítě. Posun se inicializuje nulami. Pro numerická porovnání v tomto notebooku se pak náhodná inicializace nahradí explicitní kopií stejných W a b, takže výsledky kontrol nezávisejí na náhodné shodě počátečních vah.

### Jak číst tenzorové operace implementace

Klíč $k=uN+v$ jednoznačně kóduje uspořádanou dvojici, platí-li $0\le u,v<N$. Dekódování používá celou část k/N a zbytek: pro N=5 dává dvojice (1,3) hodnotu 8 a opačná dvojice (3,1) hodnotu 16. Kontrola symetrie tak porovnává dvě množiny klíčů, aniž by vyžadovala, aby opačné sloupce stály vedle sebe. Smyčky se odstraňují maskou `src != dst`; tím se vybírají sloupce, jejich hodnoty se nemění. Po kanonizaci jsou dvojice seřazeny podle zdroje, poté podle cíle. Tenzor COO po coalesce je seřazen podle row=target, poté podle column=source. Tato dvě pořadí se liší a každé je konzistentní se svou reprezentací.

`torch.arange(N)` vytvoří indexy 0…N−1; dva shodné řádky těchto indexů definují N diagonálních pozic. `torch.cat` je připojí k seznamům zdrojů a cílů. `index_add_(0, dst, ones)` prochází cíle: každý záznam zvýší odpovídající složku deg o 1. Pro cíle `[0,1,1,2]` dává výchozí nulový vektor délky 3 výsledek `[1,2,1]`. Podtržítko na konci znamená, že se mění samotný pracovní tenzor deg vytvořený uvnitř funkce; vstupní edge_index se nemění.

COO odděluje **souřadnice**, **hodnoty** a **tvar**. Matici 3×3 s jednotkovou diagonálou lze uložit jako souřadnice `[(0,0),(1,1),(2,2)]`, hodnoty `[1,1,1]` a tvar `(3,3)`; šest nul není nutné ukládat explicitně. Při násobení přidá každý záznam S[v,u] hodnotu S[v,u]·H[u] k řádku v výsledku. V implementaci `check_invariants=True` explicitně zapíná kontrolu invariantů konstruktoru řídkého tenzoru. Ta kontroluje platnost reprezentace, nikoli matematickou správnost zvolené normalizace; za vzorec odpovídají samostatná porovnání.

`nn.Module` registruje trénovatelné tenzory a `nn.Parameter` označuje W a b jako parametry modulu. Parametry mohou dostávat gradienty i bez optimalizátoru. Je-li posun vypnut, registruje se v modulu hodnota None, takže k přičtení nedochází. Funkcionální podoba přijímá W jako argument a hodí se pro gradcheck; modulová podoba jej uchovává mezi voláními a hodí se pro sestavení sítě. Obě používají stejný dopředný výpočet, a proto se samostatně porovnávají s externími referencemi.

## 4. Testovací graf a vstupy

Hlavní testovací graf C1 má $N = 5$ uzlů a odkazy $(0,1)$, $(1,2)$, $(1,3)$. Uzel 1 je centrální uzel (hub) se třemi sousedy, uzel 4 je izolovaný. Se smyčkami jsou stupně $\widetilde{d} = [2, 4, 2, 2, 1]$, takže

```math
S_{00} = S_{22} = S_{33} = \tfrac12,\qquad S_{11} = \tfrac14,\qquad S_{44} = 1,\qquad S_{10} = S_{12} = S_{13} = \tfrac{1}{\sqrt{2 \cdot 4}} = \tfrac{1}{\sqrt 8}.
```

Graf je záměrně malý: každou hodnotu $S$ lze ověřit ručně a husté reference s cykly přes všechny dvojice uzlů zůstávají rychlé. Obsahuje centrální uzel, listy a izolovaný uzel – tři různé situace pro vzorec.

Graf je zapsán dvakrát, nezávisle: jako seznam neorientovaných dvojic pro hustou referenci a jako literál `edge_index` s oběma směry pro vlastní vrstvu. Kdyby se oba výpočty sestavovaly z jednoho popisu, chyba v tomto popisu by zůstala nepovšimnuta.

Vstupy mají $F_{\mathrm{in}}=3$ a $F_{\mathrm{out}}=2$. Různé šířky usnadňují odhalení chybné transpozice. X/W/R se skládají z nenulových prvků, které jsou v rámci každé matice různé, a vyskytují se mezi nimi obě znaménka; pro b kód samostatně kontroluje, že obě hodnoty jsou nenulové a různé. Skutečné hodnoty b mají také různá znaménka, to však samostatná aserce nevyžaduje. Vstupy jsou vylosovány se semínkem 1729 a skutečně zaokrouhleny na dvě desetinná místa, takže vypsané hodnoty definují použitý test. Nestejná čísla pomáhají odhalit permutaci nebo ztracený člen, nezaručují však odhalení každé možné chyby.

Například první řádek $X_0=(-1.13, -0.01, -1.40)$ se násobí maticí

```math
W =
\begin{pmatrix}
1.24 & -1.23 \\
-0.49 & 0.13 \\
-0.07 & 1.04
\end{pmatrix}.
```

Jeho první výstup před agregací je $-1.13\cdot1.24+(-0.01)(-0.49)+(-1.40)(-0.07)=-1.2983$ a druhý $(-1.13)(-1.23)+(-0.01)(0.13)+(-1.40)(1.04)=-0.0674$. Jde o aritmetické rozepsání téhož řádku h₀, který notebook vypisuje. Uzel ještě nesebral své sousedy: zatím bylo spočítáno jen XW.

## 5. Operátor a dopředný průchod: kontroly C1–C2

Porovnávají se tři výpočty. Vlastní vrstva používá řídkou $S$ a `gcn_layer`. Hustá reference sestavuje $A$, $\widetilde{A}$, stupně a $S_{\mathrm{dense}}$ ze samostatného seznamu dvojic pomocí obyčejných cyklů a indexování a poté počítá $Z = S_{\mathrm{dense}}(XW) + b$ hustými součiny. Nepoužívá vlastní $S$ ani normalizaci PyG. Třetím výpočtem je PyG `GCNConv` s explicitně nastavenými volbami `improved=False`, `cached=False`, `normalize=True`, `add_self_loops=True` a `flow="source_to_target"`.

Explicitní nastavení `GCNConv` jsou nutná, aby reference počítala tentýž vzorec, nikoli podobný. Například `improved=True` přidává smyčku s váhou 2 místo 1. `GCNConv` dostává kanonický seznam hran bez smyček a normalizuje jej sám. Jeho váhy se kopírují explicitně: `lin.weight` je uložena s tvarem $F_{\mathrm{out}} \times F_{\mathrm{in}}$ a podle konvence `torch.nn.Linear` se počítá $xW^{\top}$, proto se tam zapisuje $W^{\top}$.

Každá kontrola zaznamenává porovnávanou veličinu, maximální absolutní chybu, toleranci a výsledek, PASS nebo FAIL. Pomocná funkce `check_close` volá `torch.testing.assert_close` a chybu měří samostatně; `check_true` zaznamenává vlastnost bez číselné chyby. Souhrnná tabulka oddílu 9 shromažďuje všechny záznamy.

### 5.1 C1 – normalizovaná matice sousednosti

Hustá reference vypíše $\widetilde{A}$, stupně $[2, 4, 2, 2, 1]$ a $S_{\mathrm{dense}}$ s prvky 0,5000, 0,2500, 1,0000 a 0,3536 na očekávaných pozicích. Součty řádků jsou 0,8536, 1,3107, 0,8536, 0,8536 a 1,0000. Jde o přímou ilustraci toho, že symetrická normalizace není obyčejný průměr: součet je větší než jedna pro centrální uzel, menší než jedna pro listy a přesně jedna pro izolovaný uzel.

Vlastní $S$ je řídký tenzor COO s jedinečnými seřazenými souřadnicemi, o rozměru $5 \times 5$, ve `float64`, bez gradientu, s 11 nenulovými prvky. Číslo 11 se skládá ze šesti orientovaných záznamů tří odkazů a pěti smyček: $2 \cdot 3 + 5$. Kontroly C1 porovnávají stupně s očekávanými přesně, vlastní $S$ s hustou, diagonálu s $[\tfrac12, \tfrac14, \tfrac12, \tfrac12, 1]$, pozice šesti mimodiagonálních prvků s očekávanou množinou a jejich hodnoty s $1/\sqrt 8$. Maximální vypsaná chyba C1 je $1.11 \cdot10^{-16}$. Jde o malý absolutní rozdíl v tomto měřítku; srovnání se strojovým epsilon slouží jako vodítko, nikoli jako důkaz původu chyby.

Poté se jeden řádek výstupu rozepíše ručně. Uzel 1 má sousedy 0, 2 a 3, takže bez posunu

```math
z_1 = \tfrac14 h_1 + \tfrac{1}{\sqrt 8} (h_0 + h_2 + h_3),\qquad z_4 = h_4,
```

kde $h_u = (XW)_u$. Řádky $h_u$ se počítají po jednom jako $\sum_k X_{uk}W_{k\cdot}$, bez jakékoli matice grafu. Ručně spočtený výsledek $z_1 = (-0.0739,\ 0.2327)$ a $z_4 = h_4 = (0.4107,\ -0.7704)$ se shoduje s výstupem vrstvy. Tato kontrola je nejprůhlednější: ukazuje, kteří sousedé vstupují do řádku a s jakými vahami.

### 5.2 C2 – úplné výstupy: vlastní vrstva, hustý vzorec, PyG

Pro `bias=False` a `bias=True` notebook kontroluje přesnou rovnost zkopírovaných vah, tvar $(5, 2)$ a konečnost všech hodnot a poté tři párová porovnání $Z$: vlastní vrstva s hustou, vlastní s PyG a hustá s PyG. V uloženém výstupu C2 je maximální odchylka $1.11 \cdot 10^{-16}$.

Třetí párové porovnání usnadňuje čtení diagnostiky, přestože v přesné aritmetice je rovnost tranzitivní. S tolerancemi vyžaduje přechod od dvou shod ke třetí zohlednit nahromaděný rozdíl. Shodují-li se dvě implementace a třetí se liší, ještě to nelokalizuje vadu: chyba může být ve třetí implementaci, ve vstupních konvencích nebo ve fragmentu společném prvním dvěma. Nezávislé popisy grafu, ručně spočtený řádek a vlastnosti operace pomáhají příčinu zúžit. Shoda tří referencí na zvoleném vstupu kontrolu posiluje, nedokazuje však správnost na všech grafech.

Po kontrolách notebook samostatně ukazuje $\mathrm{ReLU}(Z)$ pro výstup s posunem. ReLU nahrazuje záporné hodnoty nulami. Ilustruje to, kde v modelu leží nelinearita; sama se nekontroluje, protože vrstva je definována bez ní.

## 6. Gradienty: kontroly C3–C4

**Gradient** je vektor parciálních derivací skalární veličiny podle parametrů nebo vstupů. Při trénování se parametry posouvají ve směru, který snižuje ztrátovou funkci, takže chybný gradient znamená chybné trénování i při správném dopředném průchodu. PyTorch počítá gradienty **automatickým derivováním** (autograd): zaznamenává provedené operace a aplikuje řetízkové pravidlo v opačném pořadí.

### 6.1 C3 – analytické gradienty tří nezávislých výpočtů

Kontrola potřebuje skalár, výstup $Z$ je však matice. Notebook vezme pevnou nehomogenní matici $R$ a skalár

```math
L = \sum_{v,j} Z_{vj} R_{vj}.
```

Nehomogenita R činí test citlivějším na to, který prvek Z vstupuje do L. Kdyby byly všechny prvky R stejné, součet prvků Z by se při permutaci těchto prvků neměnil a některé chyby umístění by mohly zůstat skryty. Zvolená R přiřazuje výstupům různé koeficienty. Jde o testovací funkcionál pro kontrolu derivací, nikoli o ztrátovou funkci klasifikátoru: nejsou zde žádné štítky.

Pro takové $L$ lze derivace zapsat explicitně. Protože $\partial L/\partial Z = R$,

```math
\frac{\partial L}{\partial W} = (SX)^{\top} R,\qquad
\frac{\partial L}{\partial X} = S^{\top} R W^{\top},\qquad
\frac{\partial L}{\partial b} = R^{\top}\mathbf{1}.
```

Notebook tyto vzorce nevypisuje, vysvětlují však uložená čísla. Gradient podle posunu jsou součty sloupců $R$: $(-3.97,\ -1.11)$; nezávisí ani na grafu, ani na $X$. Gradient podle $X$ je stejný s posunem i bez něj, protože posun nezávisí na $X$; je to vidět na shodných maticích `dL/dX` v obou variantách výstupu. Hodnoty $L$ se liší o $b \cdot R^{\top}\mathbf{1} = 1.4159$: $0.167247$ bez posunu a $1.583147$ s posunem.

Každý ze tří výpočtů dostane vlastní kopie $X$, $W$ a $b$ se stejnými počátečními hodnotami a vlastní graf autogradu. Tím se vylučuje sdílené nebo nahromaděné `.grad` – typická chyba, při níž druhé volání `backward` přičte gradient k již existujícímu. Gradient PyG podle `lin.weight` se před porovnáním s $\partial L/\partial W$ transponuje. Žádný krok optimalizátoru se neprovádí. Všechny gradienty existují, jsou konečné, nejsou celé nulové a shodují se mezi třemi výpočty, s maximální vypsanou chybou C3 $8.88 \cdot10^{-16}$.

Rozměry derivací opakují rozměry proměnných: dL/dX je 5×3, dL/dW je 3×2, dL/db má délku 2. K ověření prvního vzorce je vhodné zavést H=SX. Pak $dL=\sum_{v,j}R_{vj}\sum_k H_{vk} dW_{kj}$; koeficient u $dW_{kj}$ je $\sum_v H_{vk}R_{vj}$, tedy prvek $H^\top R$. Stejná úvaha dává pro X výraz $S^\top R W^\top$. Jde o krátké matematické vysvětlení, nikoli o další zpětný průchod v notebooku.

Vlastní větev vytvoří nový modul a nový listový X; hustá větev vytvoří nezávislé X/W/b; větev PyG vytvoří vlastní modul a X. `.clone().requires_grad_()` vytvoří tenzor s požadovanou počáteční hodnotou, který vyžaduje derivaci. `.backward()` na skaláru akumuluje derivace v `.grad` listových tenzorů a parametrů. `.detach()`, používané při zaznamenávání L nebo porovnávání výsledků, odděluje **získaný výsledek** od grafu; to se nesmí stát argumentu W uvnitř kontrolovaného dopředného průchodu. `torch.no_grad()` je přípustné při počátečním kopírování vah modulů: po zkopírování samotné parametry stále vyžadují gradienty. Kdyby však uvnitř funkce předané gradcheck byl její argument W takovým kopírováním nahrazen nezávislým parametrem, závislost na argumentu by zmizela a kontrolovala by se jiná funkce.

### 6.2 C4 – numerická kontrola gradientu

C3 porovnává tři výpočty, které všechny používají autograd. Kdyby se všechny tři dopustily stejné chyby derivování, takové porovnání by ji neodhalilo. Numerická kontrola pro referenci autograd nepoužívá: derivace se aproximuje **centrální diferencí**

```math
\frac{\partial f}{\partial \theta_k} \approx \frac{f(\theta + \varepsilon e_k) - f(\theta - \varepsilon e_k)}{2\varepsilon},
```

kde $e_k$ je jednotkový vektor ve směru souřadnice $k$ a $\varepsilon = 10^{-6}$.

`torch.autograd.gradcheck` porovnává analytickou Jacobiho matici funkcionální vrstvy s takovými diferencemi podle $X$, $W$ a, s posunem, podle $b$. Jacobiho matice obsahuje derivace každého prvku výstupu podle každého prvku vstupu, takže kontrola pokrývá všechny prvky $Z$, nikoli jeden skalár $L$. Funkce používá své argumenty přímo, takže závislost na $W$ není přerušena. $S$ vstupuje jako konstanta.

V použitém režimu vrací úspěšný gradcheck True; při selhání může vyvolat výjimku, místo aby jen vrátil False. Notebook samostatně měří maximální rozdíl mezi numerickou a autogradovou Jacobiho maticí: asi $8.73\cdot10^{-11}$ pro X, $1.19\cdot10^{-10}$ pro W a $2.88\cdot10^{-11}$ pro b. Obě varianty posunu projdou. Při pevných ostatních argumentech je závislost na každém z X/W/b afinní, takže v přesné aritmetice by se zde centrální diference shodovala s derivací; společně v X a W je funkce bilineární. Numerická chyba vzniká zejména odečítáním blízkých výsledků a dělením malým krokem. Odhad tvaru „strojová přesnost krát měřítko vypočtené hodnoty, děleno krokem“ vysvětluje řád $10^{-10}$, nestanovuje však univerzální horní mez. Z jedné větší chyby nelze bez analýzy měřítka a podmíněnosti automaticky usoudit, že je kód chybný.

Pro funkci s výstupem 5×2 lze derivace podle X reprezentovat maticí 10×15, podle W maticí 10×6 a podle b maticí 10×2: výstup a odpovídající vstup si představujeme rozvinuté do vektorů. Kontrola Jacobiho matice pokrývá přesně všechny takové parciální derivace, zatímco C3 kontroluje jednu zvolenou lineární kombinaci výstupů, prostřednictvím R. Doplňková funkce `max_jacobian_error` posouvá vždy jednu souřadnici vstupu o ±eps a rozdíl porovnává s `torch.autograd.functional.jacobian`. S zůstává konstantou; indexy a hodnoty grafu derivace nepokrývají.

U obecné hladké nelineární funkce má centrální diference při dostatečné hladkosti chybu aproximace řádu $\varepsilon^2$ a zaokrouhlovací chyba se zesiluje, je-li krok příliš malý. Zmenšovat eps donekonečna je proto zbytečné. V tomto příkladu, který je lineární v každém argumentu zvlášť, první zdroj chyby v přesné aritmetice mizí, druhý však zůstává. Tolerance gradcheck se týkají derivací a jsou znatelně širší než tolerance pro porovnání dvou analytických výpočtů; porovnávat chybu Jacobiho matice jen s atol=10⁻¹⁰ by bylo chybné.

## 7. Okrajové vlastnosti: kontroly C5–C9

Okrajové případy nekontrolují jednotlivá čísla, ale vlastnosti, které musí mít každá správná implementace. Chyba neviditelná na hlavním grafu se často projeví právě na prázdném, nesouvislém nebo přečíslovaném vstupu.

### 7.1 C5 – graf bez odkazů

Při prázdném `edge_index` tvaru $2 \times 0$ zůstávají jen smyčky: $S = I$ a $Z = XW + b$. Vrstva se musí shodovat s obyčejnou lineární vrstvou `torch.nn.Linear` se stejnou váhou $W^{\top}$ a posunem, a to ve výstupech i v gradientech. Kontrola se provádí pro $N = 3$ a samostatně pro $N = 1$; pro $N = 1$ se výstup rovná prvnímu řádku případu $N = 3$, jak má být u nezávislých řádků.

Jde o porovnání jedné vrstvy se stejnými vahami, nikoli natrénovaných modelů. Ukazuje, že grafová vrstva zobecňuje lineární: bez hran graf nic nepřidává. Právě s modelem bez grafu, například MLP, lze v pozdějších etapách GCN porovnávat, aby se změřil příspěvek odkazů.

### 7.2 C6 – nesouvislý graf

Pětiuzlový graf má komponenty $\{0, 1\}$, $\{2, 3\}$ a $\{4\}$. Největší index v `edge_index` je 3, takže počet uzlů odvozený z hran by byl 4 a uzel 4 by se ztratil. Zde je $N = 5$ zadáno explicitně.

Změna $X$ jen v první komponentě změní řádky 0–1 nejvýše o 0,88 a řádky 2–4 ponechá přesně takové, jaké byly. Izolovaný uzel vydá $X_4W + b$. Výstup se shoduje s hustou referencí i s PyG. Jde o číselnou podobu tvrzení z etap 01–02: jedna vrstva předává informace jen po hranách a komponenty se navzájem neovlivňují. Řádky 0 a 1 výstupu jsou shodné, protože pro dvojici uzlů se stejnými stupni platí $z_0 = z_1 = \tfrac12(h_0 + h_1) + b$; totéž platí pro řádky 2 a 3.

Nezávislost komponent v C6 se týká jednoho dopředného průchodu s pevnými sdílenými W a b: změna X v jedné komponentě neovlivní řádky jiné. Při budoucím trénování by se parametry mohly aktualizovat podle označených uzlů v různých komponentách a pak se používat všude. Absence cesty mezi komponentami tedy neznamená ani absenci předpovědí, ani nezávislé trénování samostatného modelu v každé komponentě. Izolovaný uzel bez zpráv od sousedů stále transformuje svůj vlastní řádek příznaků.

### 7.3 C7 – pořadí sloupců, opakované sloupce a vstupní smyčky

Všechny varianty popisují tentýž jednoduchý graf C1: permutované sloupce, opakované sloupce, vstupní smyčky a vše dohromady v zamíchaném pořadí. Po kanonizaci dávají stejný seznam hran (15 sloupců poslední varianty se zredukuje na 6), stejnou $S$ s 11 nenulovými prvky, z nichž přesně $N$ je diagonálních, stejné $Z$ a vstupní tenzor zůstane nezměněn.

První řádky buňky ukazují, proč se opakování odstraňují před sestavením $S$: `coalesce` jednoho dvakrát zadaného záznamu dává hodnotu 2,0. Bez kanonizace by se opakování považovalo za dodatečnou váhu původního záznamu, nikoli za tutéž jednoduchou hranu; po normalizaci se mění i stupně, takže výsledný výstup se nemusí zdvojnásobit. Varianta se smyčkami ukazuje, že smyčka se nezdvojí, pokud již ve vstupu byla: nejprve se smyčky odstraní, poté se přidá přesně jedna.

`GCNConv` se chová jinak: opakované sloupce v jeho vstupu se považují za samostatné záznamy a mění stupně i součty zpráv. Ve všech porovnáních s PyG proto dostává kanonický seznam hran a oba výpočty popisují jeden jednoduchý graf. U dat Planetoid se tento rozdíl neprojeví: načtený `edge_index` nemá opakování.

### 7.4 C8 – přečíslování uzlů

Číslo uzlu je jen pozice v tenzorech, nikoli vlastnost článku (oddíl 2 [průvodce etapou 01](../01-cora-baseline/01_cora_data_check.cs.md)). Přečíslování uzlů proto nesmí změnit podstatu výsledku, pouze permutovat jeho řádky. Pevná permutace $\pi = [3, 0, 4, 1, 2]$ definuje nový uzel $i$ jako starý uzel $\pi(i)$ a $P$ je odpovídající permutační matice. Každý index `edge_index` se nahradí svým novým jménem a příznaky se permutují: $X' = PX$.

Nový dopředný průchod na přečíslovaných vstupech musí dát

```math
S' = P S P^{\top},\qquad Z' = P Z.
```

Tato vlastnost se nazývá **ekvivariance vůči permutaci**: permutace vstupu vede ke stejné permutaci výstupu. Je důležité, že $S'$ a $Z'$ se počítají znovu, a nezískávají se permutací hotového výsledku. Jinak by kontrola byla triviálně pravdivá.

Maticový zápis vysvětluje i posun při permutaci: $P\mathbf1=\mathbf1$, takže $S'X'W+\mathbf1b^\top=PSP^\top PXW+P\mathbf1b^\top=PZ$. Jde o **ekvivarianci**, nikoli invarianci: číselné řádky výsledku se permutují spolu s uzly; nevyžaduje se, aby zůstaly na původních pozicích. V kódu ukládá pole `new_name` inverzní zobrazení old→new; prosté dosazení perm do hran místo inverzního zobrazení by při této konvenci nestačilo. Uložená kontrola vyžaduje nový dopředný průchod na přečíslovaném grafu.

### 7.5 C9 – `float32` a vstupy mimo kontrakt

Krátká kontrola v jednoduché přesnosti porovnává dopředný průchod na grafu C1 s hustou referencí a PyG. Maximální odchylka od PyG je $5.96 \cdot10^{-8}$, v rámci dané tolerance. Její malost je v souladu s efekty konečné přesnosti; jediná hodnota chyby sama o sobě neurčuje její příčinu. Gradienty se ve `float32` neporovnávají; jde o mez kontroly, kterou notebook uvádí.

Poté musí čtyři vstupy mimo kontrakt vyvolat explicitní chybu místo tiché změny grafu: jednosměrná hrana $0 \to 1$, index 5 při $N = 5$, index $-1$ a matice $S$ ve `float64` spolu s příznaky ve `float32`. Všechny čtyři vyvolají `ValueError` se srozumitelnou zprávou. Záporný index je zvlášť nebezpečný: běžné indexování tenzorů záporná čísla přijímá a tiše by vybralo uzel od konce, takže bez explicitní kontroly by chyba mohla zůstat nepovšimnuta.

## 8. Druhý graf s nestejnými vahami: kontrola C10

V grafu C1 spojuje každý odkaz centrální uzel stupně 4 s listem stupně 2. Všech šest mimodiagonálních prvků $S$ se proto rovná $1/\sqrt 8$. Na takovém grafu zůstává záměna vah mezi existujícími mimodiagonálními pozicemi neviditelná: všechny tyto hodnoty jsou stejné. Rozdíl je vidět jen na diagonále. Kontrola C10 opakuje porovnání operátoru, výstupu a gradientů na grafu, kde se normalizované váhy liší podle pozice.

C10 je cesta s izolovaným uzlem: $N = 5$, odkazy $(0,1)$, $(1,2)$, $(2,3)$, uzel 4 izolovaný. Se smyčkami jsou stupně $\widetilde{d} = [2, 3, 3, 2, 1]$, takže

```math
S_{01} = S_{10} = S_{23} = S_{32} = \tfrac{1}{\sqrt{2 \cdot 3}} = \tfrac{1}{\sqrt 6} \approx 0.4082,\qquad
S_{12} = S_{21} = \tfrac{1}{\sqrt{3 \cdot 3}} = \tfrac13,\qquad
\mathrm{diag}(S) = \left[\tfrac12, \tfrac13, \tfrac13, \tfrac12, 1\right].
```

Stejně jako u C1 je graf zapsán dvakrát: jako seznam dvojic pro hustou referenci a jako literál `edge_index` pro vlastní vrstvu. Vstupy $X$, $W$, $b$, $R$ a tolerance jsou stejné. Každý výpočet C10 dostává nový graf explicitně: pomocná funkce pro gradienty z oddílu 6.1 je vázána na graf C1 a znovu se nepoužívá a nová funkce `gradients_on_graph` přijímá graf jako argument.

Samostatné kontroly potvrzují, že se skutečně používá nový graf: seznam hran se liší od seznamu C1 a největší rozdíl mezi $S_{\mathrm{C10}}$ a $S_{\mathrm{C1}}$ je 0,408. Bez takové kontroly by chyba při předání grafu mohla tiše zopakovat C1. Mimodiagonální prvky jsou přesně na šesti očekávaných pozicích a hodnota každého odpovídá váze jeho pozice; různé mimodiagonální váhy jsou přesně dvě – $1/3$ a $1/\sqrt 6$.

Výstupy bez posunu i s posunem se shodují s hustou referencí a PyG, s maximální chybou dopředného průchodu $1.11 \cdot10^{-16}$, a od výstupů na grafu C1 se liší nejvýše o 1,06. Gradienty tří výpočtů se shodují v rámci daných tolerancí; maximální vypsaná chyba C10 včetně gradientů je $8.88 \cdot10^{-16}$. Hodnota $L$ je 0,058455 bez posunu a 1,474355 s posunem; rozdíl je opět 1,4159 a gradient podle posunu je opět $(-3.97,\ -1.11)$, protože příspěvek posunu nezávisí na grafu.

C10 obsahuje celkem 43 kontrol. Spolu s C1–C3 ukazují, že při různých vahách stojí každá váha na své pozici v $S$ a výstup i gradienty na tom správně závisejí. Nová kontrola uzavírá mezeru v původní sadě, nikoli ji duplikuje.

Pro uzel 1 nového grafu bez posunu platí $z_1=h_0/\sqrt6+(h_1+h_2)/3$. Dosazení vypsaných $h_0=(-1.2983, -0.0674)$, $h_1=(1.8983, -2.6591)$, $h_2=(1.1499, 0.2587)$ dává přibližně $(0.4860, -0.8276)$, což odpovídá uloženému řádku C10. Jde o rozepsaný aritmetický příklad pro pochopení váhy každého souseda, nikoli o další buňku notebooku. Po přičtení $b=(-0.53, 0.62)$ se řádek změní přibližně na $(-0.0440, -0.2076)$.

U neorientovaného odkazu mají oba opačné prvky stejnou váhu. C10 proto nečiní všechny mimodiagonální hodnoty jedinečnými: k ověření jejich vazby na souřadnice stačí dvě různé skupiny vah. Permutace mezi pozicemi se stejnými hodnotami zůstávají nerozlišitelné a samotnou matici nemění. Úspěch C10 uzavírá konkrétní slepé místo původní sady, nemění však konečnou sadu testů v důkaz správnosti na každém vstupu.

## 9. Souhrn kontrol

Tabulka uvádí každou zaznamenanou kontrolu s naměřenou maximální absolutní chybou a tolerancí; znak „–“ označuje kontroly vlastností bez číselné chyby. Součty podle skupin: C1 – 9, C2 – 13, C3 – 18, C4 – 2, C5 – 12, C6 – 6, C7 – 20, C8 – 3, C9 – 8, C10 – 43, celkem 134 ze 134 PASS. Aserce na konci buňky by provádění zastavila, kdyby selhala byť jediná kontrola nebo kdyby v záznamech chyběla některá ze skupin C1–C10.

Naměřené chyby umožňují posoudit rezervu vůči zvoleným kritériím. V tomto uloženém běhu jsou maxima analytických porovnání ve float64 podle skupin: C1/C2 – $1.11\cdot10^{-16}$, C3 – $8.88\cdot10^{-16}$, C5 – $2.22\cdot10^{-16}$, C6/C7/C8 – 0, C10 – $8.88\cdot10^{-16}$. Numerická Jacobiho matice C4 dává až $1.19\cdot10^{-10}$, dopředný průchod C9 ve float32 až $5.96\cdot10^{-8}$. Nelze je zredukovat na jediný požadavek: analytické porovnání, konečné diference a jednoduchá přesnost mají různé zdroje chyb. Skutečná rezerva vůči tolerancím je velká, to však není důvod automaticky zpřísňovat kritéria pro jiné vstupy nebo prostředí. Každý záznam se týká svého případu a svého měřítka dat.

Počet kontrol sám o sobě není mírou spolehlivosti. Sto kontrol na jednom grafu se stejnými vahami by mohlo přehlédnout chybu, kterou by našla jediná kontrola na grafu C10. Důležitější je, které chyby je každá kontrola schopna odhalit; proto výše uvedené oddíly u každé kontroly uvádějí, co rozlišuje.

## 10. Co tato etapa zjišťuje

Vlastní řídký operátor $S = \widetilde{D}^{-1/2}(A + I)\widetilde{D}^{-1/2}$ a vrstva $Z = S(XW) + b$ se shodují s hustým výpočtem z nezávislého popisu grafu, s PyG `GCNConv` při explicitně sladěných konvencích a s ručně zapsaným řádkem výstupu. Gradienty podle $X$, $W$ a $b$ se shodují mezi třemi výpočty i s numerickými derivacemi. Na druhém grafu C10 se váhy $1/\sqrt 6$ a $1/3$ liší podle pozice a operátor, výstupy i gradienty se i zde shodují s referencemi: každá váha stojí na své pozici v $S$.

Okrajové vlastnosti souhlasí s teorií. Bez odkazů se vrstva redukuje na obyčejnou lineární vrstvu. Komponenty nesouvislého grafu se navzájem neovlivňují a izolovaný uzel vydá $X_iW + b$. Pořadí sloupců, opakování a vstupní smyčky výsledek nemění. Přečíslování uzlů konzistentně přečísluje operátor i výstup.

Meze kontraktu jsou rovněž uvedeny explicitně. Podporovány jsou jen jednoduché, nevážené, neorientované grafy s explicitním počtem uzlů; orientovaný vstup a indexy mimo $[0, N)$ se odmítají a váhy hran se nepodporují. $S$ je pevná; gradient podle struktury grafu neexistuje. Kontroly byly provedeny na CPU, převážně ve `float64`, na grafech s nejvýše pěti uzly; husté reference jsou určeny jen pro takové grafy.

Tato etapa nezjišťuje čas a paměť potřebné na reálném grafu velikosti Cora, kvalitu klasifikace, přínos odkazů ve srovnání s modelem bez grafu ani volbu posunu, dtype, dropoutu a přípravy příznaků pro trénování. Pro model o několika vrstvách budou tato rozhodnutí vyžadovat samostatný protokol. Zjištěn je zde užší výsledek: na uvedených malých grafech se lineární operace, její derivace a okrajové vlastnosti shodují s nezávislými referencemi.

## Zdroje

Vzorec vrstvy a jeho spektrální motivace jsou uvedeny v článku níže. Vysvětlení derivací a maticových rozměrů a aritmetická rozepsání příkladů patří k výukovému výkladu; nezavádějí žádné další provedené kontroly. Porovnání kódu s dokumentací nenahrazuje uložené kontroly C1–C10.

Operaci vrstvy a její spektrální zdůvodnění popisují Kipf a Welling, [Semi-Supervised Classification with Graph Convolutional Networks](https://arxiv.org/abs/1609.02907), ICLR 2017. Referenční vrstvou je [GCNConv v dokumentaci PyG 2.8.1](https://pytorch-geometric.readthedocs.io/en/2.8.1/generated/torch_geometric.nn.conv.GCNConv.html); M. Fey, J. E. Lenssen, *Fast Graph Representation Learning with PyTorch Geometric*, 2019. Řídké násobení a numerickou kontrolu gradientu popisuje dokumentace PyTorch: [torch.sparse.mm](https://docs.pytorch.org/docs/2.14/generated/torch.sparse.mm.html) a [torch.autograd.gradcheck](https://docs.pytorch.org/docs/2.14/generated/torch.autograd.gradcheck.gradcheck.html).

Sémantiku COO a sloučených (coalesced) tenzorů popisuje [oddíl PyTorch o řídkých tenzorech COO](https://docs.pytorch.org/docs/2.14/sparse.html#sparse-coo-tensors). Termín coalesced označuje jedinečné seřazené souřadnice a sčítání duplicit, nikoli formát CSR. U dokumentace PyG zobrazuje odkaz s cestou 2.8.1 nadpis 2.8.0.post1; přesné konvence aktuální vrstvy byly navíc ověřeny podle kódu použitého `GCNConv`. Tento průvodce nevydává nadpis jediné webové stránky za důkaz o tom, která verze je nainstalována.

Vlastnosti načtených dat, o které se opírá oddíl 2.1, jsou zjištěny v [průvodci etapou 01](../01-cora-baseline/01_cora_data_check.cs.md) a [průvodci etapou 02](../02-citeseer-pubmed-overview/02_citeseer_pubmed_data_check.cs.md). Tato etapa je znovu neověřuje: pracuje jen s umělými grafy.
