# Etapa 01. Jak je sestavena Cora: od souborů ke grafu

[English](README.md) | [Русский](01_cora_data_check.ru.md) | [Čeština](01_cora_data_check.cs.md)

Tento průvodce doprovází [01_cora_data_check.ipynb](01_cora_data_check.ipynb) ([Otevřít v Colabu](https://colab.research.google.com/drive/1aSnxOKviDIXvcYxp-2mX75mObVc6iJ5a)). Vysvětluje datové struktury, smysl výpočtů a uložených výsledků. Číslování odpovídá notebooku, včetně podrobného zkoumání souborů Planetoid v oddílu 2. Všechna číselná pozorování se týkají veřejného rozdělení (public split) a dat bez uživatelských transformací, která notebook zkoumá.

Úlohou je klasifikace uzlů: předpovědět téma vědeckého článku podle jeho slovních příznaků a odkazů na jiné články. Cora zde znamená konkrétní výběr 2708 článků o strojovém učení, nikoli celou původní sbírku Cora. Notebook tento výběr popisuje; žádný model se netrénuje, přesnost klasifikace se neměří a užitečnost grafové informace pro předpovědi se nezjišťuje.

## Teoretický základ

### Klasifikace článku a klasifikace uzlu

Klasifikace znamená výběr jedné kategorie z předem dané množiny. Například článek o metodě trénování neuronové sítě má dostat jeden ze sedmi štítků Cora. Model dostává číselný popis objektu a vrací skóre příslušnosti ke třídám; cílový štítek udává známou správnou odpověď. Číslo 3 ve štítku neznamená, že je článek třikrát blíže nějakému tématu než článek třídy 1: je to jen kód kategorie.

Při běžné klasifikaci tabulky se řádky často považují za samostatné příklady. Při klasifikaci uzlů je navíc znám graf vztahů mezi objekty. Pro každý článek se stále požaduje jedna odpověď, lze však využít jak jeho vlastní příznaky, tak informace o jeho sousedech. To se liší od klasifikace celých grafů, kde se jedna odpověď přiřazuje celému grafu, například jedné molekule.

Odkaz mezi dvěma články nezaručuje, že se jejich témata shodují. Poskytuje dodatečnou strukturu, jejíž užitečnost závisí na datech a modelu. V Cora uvažované příklady skutečně spojují články stejné třídy, z několika příkladů však nelze odvodit vlastnost celé sítě.

### Učení s učitelem, bez učitele a s částečnými štítky

Při učení s učitelem (supervised learning) jsou pro použité trénovací příklady zadány cílové odpovědi. Model upravuje své parametry tak, aby jeho předpovědi s těmito odpověďmi lépe souhlasily. To neznamená, že musí být známy odpovědi pro všechny objekty, se kterými se model kdy setká: testovací odpovědi se k přizpůsobení nepoužívají.

Při učení bez učitele (unsupervised learning) se úloha během přizpůsobení neopírá o cílové štítky tříd. Lze například hledat skupiny článků podle podobnosti příznaků, aniž by se algoritmu sdělily názvy tematických kategorií. Takové skupiny se nemusejí shodovat se sedmi třídami Cora.

Učení s částečnými štítky (semi-supervised learning) využívá data, která jsou vzhledem k trénovací úloze označená i neoznačená. Ve veřejném nastavení Cora jsou pro optimalizaci k dispozici štítky pouze 140 z 2708 uzlů. Příznaky a odkazy ostatních uzlů jsou k dispozici. Slovo „neoznačený“ zde popisuje povolené použití dat: skutečné štítky mnoha z těchto článků jsou v souborech fyzicky přítomny, nejsou však součástí trénování.

Představte si knihovnu, kde jsou témata vyznačena jen u malé části článků, zatímco slova a odkazy jsou známy u všech. Podobná slova a vztahy mezi články poskytují strukturu pro vytváření reprezentací. Standardní GCN agreguje příznaky a jejich naučené reprezentace; cílové štítky si nelze představovat jako hotové odpovědi, které se automaticky předávají po hranách. Trénovací štítky ovlivňují učení sdílených parametrů prostřednictvím ztrátové funkce.

### Transduktivní a induktivní nastavení

Transduktivní nastavení se týká toho, zda jsou hodnocené objekty k dispozici během trénování. V Cora jsou známy všechny uzly, jejich příznaky i odkazy, včetně testovacích uzlů; testovací štítky se neúčastní optimalizace ani výběru modelu. Odpovědi se předpovídají pro uzly, které již v grafu jsou.

Induktivní hodnocení testuje přenos na objekty, které v trénovací úloze chyběly, například na nové články nebo nové grafy. Konkrétní protokol musí určit, které uzly, příznaky a odkazy jsou v každém kroku k dispozici. Použití jedné sdílené matice vah samo o sobě experiment induktivním nečiní: rozhodují podmínky přístupu k datům.

Semi-supervised a transduktivní proto nejsou synonyma. První termín charakterizuje kombinaci označených a neoznačených dat, druhý dostupnost objektů, pro které se požaduje odpověď. Cora se zde posuzuje zároveň s částečnými trénovacími štítky i transduktivně. Předpona `ind.` v názvech souborů sama o sobě neurčuje nastavení našeho experimentu.

### Planetoid jako metoda, datový formát a zavaděč

Název Planetoid pochází z práce Yanga, Cohena a Salakhutdinova „Revisiting Semi-Supervised Learning with Graph Embeddings“, ICML 2016. Popisuje metodu učení reprezentací pro klasifikaci uzlů. V repozitáři autorů byla zveřejněna připravená data Cora, CiteSeer a PubMed. Náš notebook používá jejich datový formát, samotná metoda Planetoid se však neimplementuje ani netrénuje.

Třída `torch_geometric.datasets.Planetoid` je softwarový zavaděč těchto dat. Získá původní soubory, převede je na tenzory a vytvoří masky rozdělení. Metoda z článku, soubory datasetu a třída Pythonu jsou tedy tři různé objekty se společným názvem. Význam původních objektů popisuje [repozitář Planetoid](https://github.com/kimiyoung/planetoid).

Veřejné rozdělení (public split) určuje pevnou množinu trénovacích a testovacích uzlů; zde použité pravidlo pro validaci odpovídá referenční implementaci GCN. Pro Cora to dává dvacet trénovacích příkladů na třídu, 500 validačních a 1000 testovacích uzlů. Pevné rozdělení snižuje rozdíly mezi experimenty způsobené výběrem uzlů. Pro korektní srovnání výsledků jsou navíc důležité předzpracování, dostupné informace, trénování, ladění hyperparametrů a způsob vykazování výsledků. Samotná shoda masek nezaručuje, že jsou libovolná dvě publikovaná čísla srovnatelná.

## 1. Příprava: nástroje a smysl uloženého běhu

PyTorch reprezentuje číselná data jako tenzory. PyTorch Geometric (PyG) poskytuje zavaděč Planetoid a kontejner grafu. NumPy a SciPy podporují práci s poli a řídkými grafovými strukturami; Matplotlib a NetworkX slouží k tvorbě obrázků. Tyto role se liší: načtení dat přes PyG neznamená, že se v notebooku trénuje neuronová síť z PyG.

Přípravná buňka instaluje PyG 2.8.1 pouze tehdy, když je detekován Google Colab. V lokálním prostředí se nic neinstaluje.

## 2. Načtení Cora: jak se sestavuje reprezentace dat

`Planetoid(..., name="Cora", split="public")` vytvoří dataset obsahující jeden graf. Přístup `dataset[0]` tento graf vyjme jako objekt `Data`. Jde tedy o 2708 článků jako uzly jediného objektu, nikoli o 2708 nezávislých příkladů grafů. Žádná uživatelská transformace (transform) není zadána. Kopie načtených tenzorů se ukládají pro závěrečnou kontrolu, že zůstaly nezměněny.

### 2.1 Soubory na disku

Cesta `data/Planetoid` je relativní k pracovnímu adresáři běžícího notebooku. V adresáři Cora obsahuje složka `raw` osm vstupních souborů Planetoid a `processed` serializovaný výsledek jejich načtení. Mezipaměť (cache) umožňuje neopakovat převod při každém přístupu. Její velikost zahrnuje serializaci a několik tenzorů, proto ji nelze považovat za velikost jediné matice.

Serializace znamená zápis struktury objektu a jeho obsahu do souboru pro pozdější čtení. Pickle tedy není textová tabulka hodnot, ale způsob uložení objektu Pythonu. Mezi osmi soubory je textovým seznamem právě `test.index`.

Rozdíl mezi `raw` a `processed` je patrný z velikostí. V uloženém výstupu zabírá `data.pt` 15723733 bajtů, zatímco původní matice jsou uloženy řídce. Po načtení se z příznaků stane hustý tenzor, který ukládá i nuly. Pomocné soubory `pre_filter.pt` a `pre_transform.pt` patří k evidenci zpracování mezipaměti; jejich existence neznamená, že zde byla provedena normalizace příznaků. Pokud vhodná mezipaměť existuje, zavaděč ji může načíst, aniž by opakoval stažení a zpracování.

### 2.2 Dataset a graf jsou různé objekty

Objekt datasetu uvádí, že obsahuje jeden graf se sedmi třídami a 1433 příznaky na uzel. Zná také názvy vstupních souborů a adresáře mezipaměti. Objekt `Data` ukládá samotné tenzory grafu. Toto rozlišení vysvětluje, proč `dataset.num_features` popisuje strukturu dat, zatímco `data.x` obsahuje konkrétní hodnoty.

Obecné rozhraní PyG připouští datasety s mnoha grafy: například samostatný graf pro každý objekt. Index v `dataset[i]` vybírá graf z kolekce, zatímco index v `data.x[i]` vybírá příznaky uzlu již vybraného grafu. Pro Planetoid se `len(dataset)` rovná jedné, jediný graf však obsahuje tisíce uzlů. Nula v `dataset[0]` neznamená výběr článku číslo 0.

### 2.3 Původní uložení: řídké matice a štítky one-hot

Sedm souborů obsahuje objekty pickle z Pythonu 2; `test.index` je textový soubor. Původní soubor příznaků `x` je řídká matice SciPy CSR o rozměru 140 krát 1433. CSR ukládá místo všech nul nenulové hodnoty a informace o jejich pozicích. 2647 nenulových prvků proto popisuje aktivní příznaky označených trénovacích článků, nikoli 2647 článků.

Původní `y` je pole NumPy o rozměru 140 krát 7. Řádek `[0, 0, 0, 1, 0, 0, 0]` kóduje třídu 3: kategorii určuje právě jedna 1. Jde o kódování štítku one-hot. Nesmí se zaměňovat se slovním vektorem příznaků, který může mít mnoho aktivních pozic. Ke čtení staré reprezentace pickle se používá `encoding="latin1"`.

Uvnitř CSR se odděleně ukládají hodnoty, indexy jejich sloupců a ukazatele hranic řádků. Ukazatele určují, která část polí hodnot a indexů patří ke každému řádku. Matice tak může mít 1433 sloupců, aniž by pro každý článek ukládala 1433 čísel. Formát popisuje, kde se hodnoty nacházejí, nikoli význam pozic ve slovníku.

### 2.4 Osm souborů přes čtečku PyG

Párové soubory plní odpovídající role. `x` a `y` popisují 140 označených trénovacích příkladů; `allx` a `ally` obsahují 1708 příkladů mimo testovací skupinu, včetně těchto 140; `tx` a `ty` obsahují 1000 testovacích příkladů. Matice příznaků mají 1433 sloupců, matice štítků one-hot sedm. Zbývajícími soubory jsou slovník sousedů `graph` a `test.index`, který udává pozice testovacích příkladů v grafu.

Funkce `read_file` převádí řídké matice a pole štítků na husté tenzory s pohyblivou řádovou čárkou. Slovník grafu se vrací zvlášť a indexový soubor se čte jako celočíselný tenzor. Jde o mezilehlou reprezentaci: konečné `data.y` bude jednorozměrný celočíselný tenzor, nikoli matice one-hot s pohyblivou řádovou čárkou.

Úplné názvy mají tvar `ind.cora.x`, `ind.cora.y` a tak dále. U `x`, `allx` a `tx` je původním typem řídká matice příznaků, u `y`, `ally` a `ty` pole štítků one-hot. Rozměry v rámci každé dvojice souhlasí v počtu řádků: 140 × 1433 a 140 × 7, 1708 × 1433 a 1708 × 7, 1000 × 1433 a 1000 × 7. Matice příznaků a štítků mají různý obsah a různý počet sloupců.

Slovník `graph` ukládá odkazy nezávisle na tom, jak jsou články rozděleny do bloků. Původních osm souborů neobsahuje tři hotové booleovské masky PyG: zavaděč je vytváří z indexových pravidel. Původ řádku a jeho role v experimentu jsou proto související, ale odlišné vlastnosti. To, že má uzel štítek v `ally`, z něj nedělá trénovací uzel.

Vztah mezi soubory a indexy lze vysledovat úplně. Uzly 0–139 berou řádky ze začátku `allx` a `ally`, které se shodují s `x` a `y`, a patří do train. Uzly 140–639 rovněž berou řádky z `allx` a `ally`, patří však do validace. Uzly 640–1707 mají příznaky a štítky ve stejných souborech, leží však mimo masky. Testovací uzly 1708–2707 dostávají řádky `tx` a `ty` po přeuspořádání. Odkazy z `graph` mohou spojovat kterékoli z těchto skupin; hranice bloku matice není hranicí komponenty grafu.

### 2.5 Proč se `x` nesmí připojit k `allx`

Notebook porovnává `raw["x"]` s prvními 140 řádky `raw["allx"]` a provádí obdobné porovnání štítků. Obě rovnosti platí. Kdyby se spojily `x`, `allx` a `tx`, trénovací řádky by se započítaly dvakrát. Úplná matice se sestavuje pouze z `allx` a `tx`.

Zde `num_labelled` znamená počet řádků v `raw["x"]`. Rovná se 140, zatímco konečné `data.y` obsahuje 2708 prvků. Tvrzení o počtu trénovacích štítků musí tyto objekty jasně rozlišovat.

### 2.6 Seznamy sousedů, duplicity a smyčky

Slovník grafu přiřazuje každému indexu uzlu seznam sousedů. Seznam může obsahovat duplicity: například uzel 4 uvádí souseda 2176 dvakrát. Celkem seznamy obsahují 10858 orientovaných výskytů. Různých uspořádaných dvojic je 10556. Rozdíl 302 je počet nadbytečných výskytů, nikoli počet uzlů s duplicitami.

Smyčka je záznam z uzlu do sebe sama. Tyto soubory Cora žádné smyčky neobsahují. Při sestavování `edge_index` PyG smyčky odstraňuje a slučuje opakované dvojice. Symetrie se kontroluje zvlášť: to, že všichni sousedé uzlu 0 jej uvádějí zpětně, ještě nedokazuje symetrii celého grafu. Oddíl 3 to ověřuje pro celý načtený graf.

První řádky slovníku ukazují strukturu dat přímo:

```text
0: [633, 1862, 2582]
1: [2, 652, 654]
2: [1986, 332, 1666, 1, 1454]
3: [2544]
4: [2176, 1016, 2176, 1761, 1256, 2175]
```

Řádek s klíčem 0 dává tři výskyty: `(0, 633)`, `(0, 1862)` a `(0, 2582)`. Seznam souseda 633 dodává opačný záznam `(633, 0)`. Jde o dva různé orientované záznamy jednoho neorientovaného odkazu, zatímco opakování `(4, 2176)` v rámci jednoho seznamu je nadbytečný záznam ve stejném směru. Opačné směry se zachovávají; shodné záznamy v jednom směru se slučují.

Sousedé uzlu 2 nejsou uvedeni ve vzestupném pořadí a uzel 3 má jen jednoho souseda. Pořadí v původním seznamu není mírou blízkosti ani důležitosti. Při vytváření `edge_index` zavaděč projde dvojice, odstraní smyčky, sloučí duplicity a seřadí sloupce. První sloupec hotového tenzoru proto nemusí odpovídat první načtené dvojici.

### 2.7 Testovací pozice nejsou uvedeny popořadě

`test.index` obsahuje 1000 různých indexů, které vyplňují pozice od 1708 do 2707, pořadí řádků však není vzestupné. První hodnota je 2692. Testovací řádky je proto třeba umístit na uvedené pozice. Pokud se předpokládá, že pořadí uložení `tx` již odpovídá vzestupnému pořadí uzlů, přiřadí se příznaky a štítky nesprávným článkům.

### 2.8 Rekonstrukce příznaků a štítků

Rekonstrukce nejprve spojí `allx` a `tx` po řádcích. Před přeuspořádáním zabírají testovací řádky blok seřazených testovacích pozic. Přiřazení `x_rebuilt[test_index] = x_rebuilt[sorted_test_index]` je přesune na pozice uvedené v souboru. Pro Cora, která nemá mezery, skončí řádek `k` z `tx` u uzlu `test_index[k]`.

Štítky se sestavují z `ally` a `ty`; `argmax` převede každý řádek one-hot na celočíselnou kategorii a stejné přeuspořádání sladí štítky s uzly. Oba rekonstruované tenzory se rovnají načteným. Operace se provádějí na samostatných tenzorech. Tato jednoduchá rekonstrukce je záměrně omezena na Cora: CiteSeer vyžaduje dodatečné řádky na místě mezer v rozsahu indexů.

Označme výslednou matici příznaků $X$, srovnané pole štítků one-hot $Y$ a číslo v řádku $k$ indexového souboru $t_k$. Pro Cora platí pravidlo

```math
X[i]=\mathrm{allx}[i],\quad Y[i]=\mathrm{ally}[i],\qquad 0\leq i<1708,
```

```math
X[t_k]=\mathrm{tx}[k],\quad Y[t_k]=\mathrm{ty}[k],\qquad 0\leq k<1000.
```

Zde $Y$ označuje reprezentaci one-hot použitou k vysvětlení vztahu řádků. Výsledné `data.y` již ukládá index hodnoty 1 v každém řádku. První testovací index je 2692: řádek 0 z `tx` musí přejít do `X[2692]`, místo aby zůstal v `X[1708]`. Druhý index je 2532, takže řádek 1 přejde do `X[2532]`.

Mechanismus přeuspořádání se nejsnáze pochopí na umělém příkladu. Předpokládejme, že existují tři netestovací uzly a testovací indexy jsou uvedeny jako `[5, 3, 4]`. Řádky testovacích příznaků nazvěme `A`, `B`, `C`. Po spojení dočasně leží na pozicích 3, 4, 5. Seřazené indexy jsou `[3, 4, 5]`; přiřazení odtud přečte `A`, `B`, `C` a zapíše je na pozice `[5, 3, 4]`. Výsledkem je, že uzel 5 dostane `A`, uzel 3 dostane `B` a uzel 4 dostane `C`. Štítky se přeuspořádají shodně; jinak by správná odpověď patřila jinému článku.

`torch.cat` spojuje existující řádky podél zvolené dimenze: 1708 a 1000 řádků dává 2708. `argmax(dim=1)` projde sedm hodnot každého řádku one-hot a vrátí pozici maxima, například 3 pro `[0, 0, 0, 1, 0, 0, 0]`. Porovnání `torch.equal` kontroluje přesnou shodu tvarů a hodnot rekonstruovaných a načtených tenzorů. Jde o vysvětlení zavaděče, nikoli o změnu rozdělení nebo předzpracování příznaků pro model.

### 2.9 Souhrn původních souborů

Souhrn spojuje pozorování pomocí definic společných s etapou 02. Počet řádků příznaků je 1708 + 1000 = 2708 a odpovídá počtu uzlů ve slovníku. Nechybějí žádné testovací pozice a nejsou žádné smyčky; sloučení 302 opakovaných výskytů ponechá 10556 různých záznamů bez smyček. Tím se vysvětluje převod souborů, nikoli jen opakují rozměry hotového grafu.

### 2.10 Výsledný objekt `Data`

`data.x` má tvar `(2708, 1433)` a typ `float32`: řádek `i` popisuje uzel `i`, sloupec `j` popisuje pozici `j` ve slovníku. `data.y` má tvar `(2708,)` a typ `int64`: prvek `i` obsahuje ID kategorie daného uzlu. `edge_index` má tvar `(2, 10556)` a typ `int64`: každý sloupec obsahuje dva indexy uzlů.

Tři masky jsou booleovské vektory délky 2708. Pravdivá hodnota na pozici `i` vybírá uzel pro odpovídající roli v rozdělení. Všech šest tenzorů používá stejné indexování uzlů. Vlastnost PyG `num_edges` počítá sloupce `edge_index`; automaticky nepočítá každý neorientovaný odkaz jednou.

**Tvar** tenzoru popisuje počet prvků podél každé osy a **typ** popisuje, jak je uložen jednotlivý prvek. `float32` používá 32 bitů, tedy čtyři bajty, na jedno číslo s pohyblivou řádovou čárkou. `int64` používá osm bajtů na celé číslo; hodí se pro indexy a kódy tříd. `bool` ukládá logické hodnoty `True` a `False`. Binární příznaky lze ukládat ve `float32`: význam „pouze 0 a 1“ nevyžaduje booleovský typ, zejména když následují další číselné transformace.

Ve tvaru `(2708, 1433)` čísluje osa 0 články a osa 1 příznaky. Výběr `data.x[0]` ponechá vektor příznaků jednoho článku délky 1433, zatímco `data.x[:, 19]` dává sloupec jedné pozice slovníku přes všechny články. V `edge_index` znamenají osy něco jiného: řádky odpovídají zdrojům a cílům, sloupce záznamům. Stejné číslo osy neoznačuje v různých tenzorech stejný druh entity.

## 3. Graf: orientované záznamy a neorientované odkazy

Sloupec `(u, v)` v `edge_index` představuje orientovaný záznam ze zdroje `u` do cíle `v`. Neorientovaný odkaz je neuspořádaná dvojice `{u, v}`. Při symetrickém uložení odpovídají jednomu odkazu `(u, v)` i `(v, u)`. Směr citace nelze z takové reprezentace obnovit: ani pořadí uzlů, ani pozice sloupce neříká, který článek původně citoval ten druhý.

Kontrolní buňka nejprve ověří rozměry, typy a povolené rozsahy indexů. Kódování dvojice číslem `u * N + v` je jednoznačné pro indexy od 0 do `N - 1`; umožňuje hledat duplicity a opačné dvojice tenzorovými operacemi. Samostatný tenzor `links` nahradí dvojice za `(min(u,v), max(u,v))`, vyloučí smyčky a ponechá různé sloupce.

Načtený graf nemá žádné smyčky, žádné opakované sloupce a žádné záznamy bez opačné dvojice. Teprve po těchto kontrolách je rovnost 10556 / 2 = 5278 neorientovaných odkazů opodstatněná. Vydělení libovolného počtu surových výskytů dvěma počet různých odkazů neurčuje.

`assert` vyjadřuje podmínku, bez níž další výpočet ztrácí smysl. Index mimo 0–2707 neukazuje na existující uzel a nesprávná délka masky narušuje přiřazení k článkům. Je-li podmínka nepravdivá, běžné provádění buňky se zastaví s diagnostickou zprávou. Vlastnosti, jako je přítomnost duplicit, se přitom nejprve měří čítači: nelze je prohlásit za nepřítomné jen proto, že se takový výsledek očekává.

Klíč dvojice lze chápat jako číslo políčka ve čtvercové tabulce. Při deseti uzlech dává dvojice `(3, 7)` klíč 37 a `(7, 3)` klíč 73. Pro každý existující sloupec se také vypočte klíč očekávaného opačného sloupce. `torch.isin(reverse_keys, keys)` kontroluje, zda se každý takový klíč vyskytuje mezi všemi záznamy; negace výsledku označí chybějící opačné směry. Jednoznačnost vzorce závisí na správném rozsahu indexů. Celočíselný typ musí také pojmout vypočtené klíče, což pro velikosti Cora platí.

`torch.unique(keys)` ponechá různé orientované dvojice. Rozdíl mezi původním počtem a počtem jedinečných klíčů udává nadbytečné výskyty. Pro neorientovaný počet dají `minimum` a `maximum` menší koncový uzel na první místo: `(3, 7)` a `(7, 3)` se stanou stejnou dvojicí `(3, 7)`. Po odstranění smyček vytvoří `torch.stack` ze dvou vektorů koncových uzlů dvouřádkový tenzor. Na rozdíl od `cat`, který prodlužuje existující osu, `stack` přidává novou. `unique(..., dim=1)` pak vybere různé celé sloupce, takže každá dvojice zůstane neporušená.

### 3.1–3.2 Čtení sloupců a jejich pořadí

První sloupec `(633, 0)` znamená zdroj 633 a cíl 0. Ve výstupu tohoto zavaděče jsou cíle seřazeny, zdroje však ne. Pořadí vzniká operací, která slučuje duplicity, nikoli matematickou definicí `edge_index`. Opačný záznam může být daleko: `(0, 633)` je ve sloupci 2569.

### 3.3–3.4 Sousedé a dodatečné kontroly

Výběr cílů pro zdroj 0 najde odchozí sousedy; výběr zdrojů pro cíl 0 najde příchozí. Oba seznamy se rovnají `[633, 1862, 2582]`, jak se u symetrického grafu očekává. Nástroje PyG samostatně potvrzují, že graf je neorientovaný a nemá smyčky ani izolované uzly. Počet sloupců s `source < target` je 5278 právě proto, že symetrie a absence duplicit byly ověřeny dříve.

## 4. Kategorie: celočíselná ID a rozdělení

Planetoid neukládá názvy tříd jako řetězce. Notebook odkazuje na zavedenou korespondenci s původním výběrem LINQS: 0 – Theory, 1 – Reinforcement Learning, 2 – Genetic Algorithms, 3 – Neural Networks, 4 – Probabilistic Methods, 5 – Case Based, 6 – Rule Learning. ID je kód kategorie, nikoli číselné pořadí nebo vzdálenost mezi tématy.

Spočítání `y` dává postupně 351, 217, 418, 818, 426, 298 a 180 článků. Obrázek A ukazuje tyto hodnoty s pevnými barvami kategorií. Na Neural Networks připadá 30,2 % uzlů, na Rule Learning 6,6 %. Veřejná trénovací množina (public train) však obsahuje přesně 20 příkladů každé třídy. Stejné trénovací počty nereprodukují poměry celého grafu a nezaručují, že předpovědi nejsou zkreslené.

Tento oddíl také definuje čtvrtou skupinu, `outside masks`, jako doplněk sjednocení train, validation a test. Funkce `group_of` kontroluje, že každý uzel patří právě do jedné skupiny. Toto seskupení se znovu používá ve všech následujících oddílech.

Funkce `category(label)` převádí kód na název a pro zobrazení nahrazuje podtržítka mezerami. Názvy označují teorii, posilované učení, genetické algoritmy, neuronové sítě, pravděpodobnostní metody, usuzování na základě případů a učení pravidel. Pevné barvy pomáhají rozpoznat třídu na různých obrázcích, barva však není vstupním příznakem modelu.

`torch.bincount` je vhodné chápat jako sadu čítačů, jeden pro každý celočíselný kód. Pro ilustrativní vektor `[0, 2, 2, 1]` znamená výsledek `[1, 1, 2]` jeden objekt třídy 0, jeden třídy 1 a dva třídy 2. `minlength=num_classes` zachová pozici i pro třídu, která ve vybrané skupině chybí. Výraz `y[mask]` nejprve ponechá štítky uzlů, kde je maska `True`; stejné počítání pak dává četnosti uvnitř skupiny.

Absolutní počet a podíl odpovídají na různé otázky. Testovací množina obsahuje 319 článků Neural Networks z 1000, podíl je tedy 31,9 %. Celý graf obsahuje 818 takových článků z 2708, tedy 30,2 %. Jmenovatel musí odpovídat skupině: nelze vydělit testovací počet velikostí celého grafu a výsledek nazvat podílem třídy v testovací množině.

### Proč stejné trénovací počty nereprodukují rozdělení grafu

Největší třída, Neural Networks, je asi 4,5krát větší než Rule Learning: 818 oproti 180. Při úměrném rozdělení 140 trénovacích štítků by se dalo očekávat asi 42 příkladů Neural Networks, 22 Probabilistic Methods, 22 Genetic Algorithms, 18 Theory, 15 Case Based, 11 Reinforcement Learning a devět Rule Learning. Jde o ilustrativní zaokrouhlení, nikoli o jiné rozdělení vytvořené notebookem. Ve veřejné trénovací množině připadá na každou třídu dvacet.

Rovnoměrné přidělení zajišťuje, že každá třída je zastoupena stejným počtem, a nespotřebovává většinu malého rozpočtu na největší třídy. Trénovací podíl Rule Learning je přitom 14,3 %, zatímco v celém grafu 6,6 %; pro Neural Networks jde o 14,3 % a 30,2 %. Rozdělení tříd trénovacích uzlů a hodnocených uzlů se tedy liší. Samotné stejné počty nestačí k zaručení absence zkreslení nebo dobré kvality pro každou třídu; užitečnost daného počtu příkladů závisí také na příznacích a modelu.

**Přesnost (accuracy)**, podíl správných odpovědí, se rovná počtu správně klasifikovaných uzlů vydělenému počtem hodnocených uzlů. Při stejné míře chyb uvnitř tříd vytvoří početnější třída více chyb v absolutních číslech. Celkovou přesnost lze vyjádřit jako součet přesností uvnitř tříd, z nichž každá je vážena podílem dané třídy mezi hodnocenými uzly. Přesností uvnitř třídy se zde rozumí podíl správných odpovědí mezi objekty této skutečné třídy. Jediné celkové číslo proto neodhalí rozdíly mezi vzácnými a častými třídami. Notebook kvalitu modelu nepočítá: ukazuje rozdělení potřebná k porozumění takovému hodnocení.

### 4.1 Význam statistiky největší třídy

Největší třídou celého grafu je Neural Networks; mezi testovacími uzly je její podíl 31,9 %. Kdybychom vždy odpovídali touto třídou, dostali bychom tento podíl správných odpovědí. Jde o popisnou statistiku dostupných štítků, nikoli o natrénovaný základní model (baseline) ani o zaručenou dolní mez kvality jiného modelu. Není to pravidlo pro výběr třídy podle testovacích štítků v experimentu.

## 5. Příznaky: obsah matice uzlů

Příznaky této Cora jsou binární indikátory typu bag-of-words (pytel slov). Jednička označuje přítomnost slova ze slovníku, nula jeho nepřítomnost v této reprezentaci. Pořadí slov a počet opakovaných výskytů se ztrácejí. Obecně může pytel slov používat počty nebo váhy, pro tuto matici však notebook ověřuje, že se vyskytují pouze hodnoty 0 a 1. Planetoid poskytuje pozice vektoru, nikoli samotná slova ani texty článků.

Výraz `x != 0` vytvoří booleovskou matici aktivních buněk. Součet v řádku počítá různé aktivní příznaky slovníku v článku; součet ve sloupci počítá články, které daný příznak mají. Ani jedna veličina se nerovná celkovému počtu slov v článku.

Aktivních je 49216 z 3880564 buněk, tedy 1,27 %. Řádek má od 1 do 30 aktivních příznaků, s průměrem 18,2 a mediánem 20. Žádné řádky nejsou celé nulové. Používá se `torch.median`: při sudém počtu pozorování vrací menší ze dvou prostředních hodnot.

### Jak číst binární pytel slov a jak se připravuje slovník

Představte si cvičný slovník o čtyřech pozicích: „graph“, „network“, „learning“, „probability“. Pro ilustrativní text „network learning network“ je binární vektor `[0, 1, 1, 0]`. Dva výskyty „network“ dávají jedinou jedničku. Kdyby se slovo opakovalo dvanáctkrát, buňka by se stále rovnala jedné. Ani přeházení slov vektor nezmění. Jde o umělý příklad; skutečná slova čtyř, nebo všech 1433, pozic Planetoid nejsou z dat notebooku známa.

Pevný slovník znamená, že sloupec má pro všechny řádky stejný význam. Slovo mimo slovník nedostane vlastní souřadnici. Různé texty proto mohou mít shodné vektory: rozdíly v pořadí, opakováních a slovech mimo slovník se ztrácejí. Tato ztráta informace je vlastností reprezentace a nedokazuje, že zbývající příznaky postačují k bezchybné klasifikaci.

**Stemming** převádí některé tvary slova na společný kmen. Různé tvary mohou dostat jednu pozici ve slovníku; konkrétní výsledek závisí na algoritmu a nemusí to být plnohodnotné slovo jazyka. To se liší od odstranění opakovaných výskytů již zvoleného příznaku. **Stop slova** (stop words) jsou slova ze zadaného seznamu, která se při přípravě textu vylučují, například některá častá funkční slova. O vyloučení rozhoduje pravidlo přípravy, nikoli představa, že takové slovo nikdy nenese význam.

**Dokumentová frekvence** (document frequency) počítá dokumenty, které slovo obsahují alespoň jednou. Vyskytuje-li se slovo dvanáctkrát v jednom článku a v ostatních nikdy, je jeho dokumentová frekvence jedna, nikoli dvanáct. Filtr podle této frekvence může odstranit vzácné pozice slovníku. Pojem přímo souvisí s počítáním sloupců v 5.1. Obecné principy zpracování textu popisuje [dokumentace scikit-learn](https://scikit-learn.org/stable/modules/feature_extraction.html#text-feature-extraction); odkaz vysvětluje pojmy a netvrdí, že Cora byla připravena touto knihovnou.

Stemming a odstranění stop slov patří k přípravě slovníku původního vydání, které popisuje README [LINQS Cora](https://linqs-data.soe.ucsc.edu/public/lbc/cora.tgz). Notebook dostává již připravené číselné příznaky a tyto operace znovu neprovádí. Rozlišení je důležité: z hotového řádku nelze obnovit odstraněná slova, jejich pořadí ani jejich původní tvary.

Filtr „alespoň deset dokumentů“ závisí na korpusu, na kterém se dokumentová frekvence počítá. Nelze jej automaticky považovat za vlastnost každého odvozeného výběru. Počty Cora potvrzují 1433 sloupců, z toho 465 s frekvencí nižší než deset, z nichž jeden je nulový, nerekonstruují však historický korpus ani celý proces filtrování. Tato pozorování nedávají jednoznačné vysvětlení, proč se vzácné sloupce dostaly do výsledné matice. Teoretický význam výběru podle frekvence je třeba oddělovat od historické hypotézy o původu konkrétních příznaků.

### Co znamenají osy a kontroly příznaků

V `nonzero = x != 0` odpovídá každé číselné buňce logická odpověď na otázku, zda je její hodnota nenulová. Při sčítání se `True` počítá jako jedna a `False` jako nula. `nonzero.sum(dim=1)` sbalí osu sloupců a ponechá 2708 počtů aktivních příznaků – jeden na článek. `nonzero.sum(dim=0)` sbalí osu řádků a ponechá 1433 počtů článků – jeden na pozici slovníku. Číslo `dim` udává osu, která zmizí, nikoli osu ponechaného výsledku.

Například pro matici s řádky `[1, 0, 1]` a `[0, 1, 1]` dává počítání v řádcích `[2, 2]` a počítání po sloupcích `[1, 1, 2]`. V binárním případě jde zároveň o obyčejné součty hodnot; u reálných vah se součty a počty nenulových hodnot liší. Proto notebook počítá nenulové příznaky způsobem, který funguje i pro jiné formáty.

`torch.isfinite(x).all()` kontroluje nepřítomnost nekonečných hodnot a hodnot `NaN`, speciálních hodnot „není číslo“. `.all()` vyžaduje, aby podmínka platila pro každou buňku. Kontrola `((x == 0) | (x == 1)).all()` samostatně zjišťuje, že matice je binární. Konečnost, binárnost a absence nulových řádků jsou různé vlastnosti: konečná matice může být vážená a binární může obsahovat prázdný řádek.

### 5.1 Sloupce slovníku

Jeden sloupec je nulový pro všechny články. Celkem se 465 sloupců vyskytuje v méně než deseti článcích, včetně nulového sloupce; nejčastější se vyskytuje v 1083. Jde o pozorování načteného výběru. Neurčují, na jakém korpusu byl slovník historicky filtrován, a nevysvětlují, proč byl ponechán konkrétní vzácný sloupec.

### 5.2 Rozdělení napříč články

Vytištěný histogram zachovává všechny pozorované počty aktivních příznaků. 397 článků jich má 1–12 a 2311 má 13–30. Menší vrchol připadá na pět příznaků, hlavní na 20–21. Popisuje to nerovnoměrné rozdělení skryté za průměrem; neurčuje to typy dokumentů ani nedokazuje příčinu dvou vrcholů.

Průměr se získá sečtením hodnot a vydělením počtem článků. Medián se určuje po seřazení a popisuje centrální polohu. Pro počty `[1, 2, 20, 20, 21]` je průměr 12,8 a medián 20: několik malých hodnot stahuje průměr dolů. Při sudém počtu pozorování obvyklá definice mediánu často průměruje dvě prostřední hodnoty, `torch.median` však volí menší z nich. Pro `[1, 2, 20, 21]` je jeho výsledek dvě, zatímco průměr dvou prostředních hodnot je jedenáct. Konvenci je nutné uvést, aby byla statistika reprodukovatelná.

Vrcholy při různých počtech příznaků ukazují, že průměr 18,2 nepopisuje celý tvar rozdělení. Nedokazují existenci dvou typů článků. Histogram odpovídá na otázku o četnostech pozorovaných hodnot; příčiny skupin vyžadují samostatné studium původních dokumentů a přípravy dat.

### 5.3–5.4 Krajní řádky a průměry podle kategorií

Uzel 2234 je jediný řádek s jedním aktivním příznakem; jde o testovací uzel Theory. Uzel 677 mimo masky je jediný řádek s 30 příznaky, kategorie Probabilistic Methods. Při shodě by se zvolil menší index uzlu. Průměry podle kategorií leží mezi 17,7 a 19,2. Jejich blízkost nedokazuje statistickou nezávislost počtu příznaků na třídě: porovnávají se pouze průměry.

### 5.5 Husté a řídké uložení

Hustá matice `float32` používá čtyři bajty na buňku, celkem 15522256 bajtů. Předvedená reprezentace COO ukládá pro každou aktivní buňku hodnotu a dvě souřadnice `int64`. Objem tenzorových dat je 49216 × (4 + 8 + 8) = 984320 bajtů, tedy 6,3 % hustého objemu. Výpočet nezahrnuje režii kontejneru a alokátoru a týká se porovnávaných formátů. Převod samostatného tenzoru pro příklad nemění `data.x`.

Řídké uložení je vidět na matici s řádky `[0, 5, 0]` a `[2, 0, 0]`. V COO stačí uložit souřadnice `(0, 1)` s hodnotou 5 a `(1, 0)` s hodnotou 2 a navíc celkový tvar `(2, 3)`. Nezadané buňky se považují za nulové. V CSR jsou stejná data uspořádána po řádcích: hodnoty `[5, 2]`, sloupce `[1, 0]`, ukazatele hranic `[0, 1, 2]`. Poslední ukazatel označuje konec posledního řádku. Jde o příklady formátů uložení, nikoli o nové příznaky Cora.

Řídký formát není vždy menší než hustý: každá uložená hodnota potřebuje indexy. U Cora výhoda plyne z velkého počtu nul. Je užitečné rozlišovat matici příznaků o rozměru $N\times F$ od matice sousednosti o rozměru $N\times N$. V první znamená nula nepřítomnost aktivního příznaku slovníku, ve druhé nepřítomnost odkazu. `edge_index` ukládá souřadnice odkazů a matici příznaků nenahrazuje.

### Proč vzniká otázka měřítka řádků

Binární řádek se třiceti jedničkami má součet třicet; řádek s jedinou jedničkou má součet jedna. Jde o rozdíl v počtu aktivních příznaků slovníku, nikoli nutně v délce celého textu. Při lineární transformaci nebo agregaci se rozdíly v měřítku mohou projevit ve velikosti reprezentací. Příspěvek však závisí také na aktivních souřadnicích, vahách a grafovém operátoru: nelze tvrdit, že libovolný řádek se třiceti příznaky má vždy přesně třicetkrát větší vliv.

Jedním z možných způsobů, jak měřítko změnit, je vydělit řádek součtem jeho hodnot. V binárním řádku se třemi jedničkami by se z nich staly tři hodnoty $1/3$ a součet by se rovnal jedné. Pro nulový řádek vyžaduje dělení samostatné pravidlo. Jde o ilustraci toho, co normalizace znamená, nikoli o operaci notebooku ani o politiku zvolenou pro projekt. Příprava příznaků a normalizace odkazů se týkají různých objektů: první mění $X$, druhá váhy grafové agregace.

## 6. Veřejné rozdělení a transduktivní učení

Trénovací štítky jsou určeny k optimalizaci parametrů, validační k výběru modelu a předčasnému zastavení a testovací ke konečnému hodnocení. V transduktivním nastavení jsou k dispozici příznaky a odkazy všech uzlů. Uzel mimo trénovací masku proto není nutně vyloučen z výpočtu modelu. Maska určuje, které štítky vstupují do ztrátové funkce; neodstraňuje uzly ani odkazy.

Termíny semi-supervised a transduktivní popisují různé stránky nastavení. Učení probíhá s částečnými štítky, protože se k přizpůsobení používá jen část štítků uzlů. Nastavení je transduktivní, protože hodnocené uzly, jejich příznaky a odkazy jsou v grafu již k dispozici. To se liší od hodnocení nových uzlů, které během trénování chyběly.

Masky se nepřekrývají. Train obsahuje 140 uzlů s indexy 0–139, validace 500 s indexy 140–639, test 1000 s indexy 1708–2707. Jejich sjednocení pokrývá 1640 uzlů. Zbývajících 1068, s indexy 640–1707, leží mimo všechny tři masky. Čtyři skupiny tvoří rozklad grafu; trénovací štítky má jen 5,2 % uzlů. Přítomnost `data.y` pro průzkum neopravňuje používat validační, testovací ani vnější (outside) štítky k optimalizaci modelu.

Masku je vhodné číst jako seznam odpovědí ano/ne zarovnaný s indexy. Je-li ilustrativní maska `[True, False, True]`, indexování jí vybere první a třetí prvek a zachová jejich pořadí. Pro celý graf musí mít booleovský vektor délku 2708; jinak se poziční přiřazení k uzlům naruší.

V `outside = ~(train_mask | val_mask | test_mask)` provádí operace `|` prvkové „nebo“ a `~` prvkovou negaci. Pro jeden uzel se to čte jako „nepatří do žádné ze tří skupin“. Průnik `train_mask & test_mask` používá prvkové „a“ a označuje nepřípustnou kombinaci trénovací a testovací role. Spočítání `True` v průniku dává počet takových uzlů, nikoli jen skutečnost, že průnik existuje.

`torch.stack(list(groups.values())).sum(dim=0)` sečte čtyři masky pro každý uzel. Je-li výsledek všude jedna, je každý uzel zařazen právě do jedné skupiny. Samotný součet velikostí skupin by nestačil: jeden chybějící uzel a jeden dvakrát započtený uzel by se v součtu mohly vyrušit. Souvislost rozsahu indexů, označená `contiguous`, je ještě jiná vlastnost; neznamená, že tyto uzly jsou v grafu propojeny.

**Ztrátová funkce** (loss function) číselně vyjadřuje nesoulad mezi předpověďmi a cílovými odpověďmi. Během trénování se parametry mění podle derivací zvolené ztrátové funkce. Model může vypočítat předpovědi pro všech 2708 uzlů, pro ztrátu však použít jen předpovědi a štítky vybrané pomocí `train_mask`. Příznaky testovacích uzlů se mohou účastnit povolených transduktivních výpočtů, testovací štítky se však do trénovací ztráty nevkládají.

Validace umožňuje porovnávat varianty modelu a sledovat trénování. **Předčasné zastavení** (early stopping) obvykle sleduje zvolenou validační metriku, například ztrátu nebo přesnost, a zastaví trénování, když podle daného pravidla nedochází ke zlepšení. Je možná čekací doba a obnovení nejlepšího stavu. Jde o prostředek kontroly, nikoli o záruku, že k přeučení vůbec nedojde. Žádná trénovací smyčka zde není, takže se ani předčasné zastavení neprovádí.

### 6.1 Proč záleží na uzlech mimo masky

Z 638 orientovaných záznamů začínajících v train jich 233 končí mimo masky. Samostatný filtr pak spočítá, co by se stalo, kdyby se vnější uzly odstranily: 13 trénovacích a 138 testovacích uzlů by zůstalo bez sousedů. Nic se ve skutečnosti neodstraňuje. Výpočet ukazuje strukturní účast uzlů, jejichž štítky se nepoužívají, neměří však jejich příspěvek k přesnosti.

Vnější uzly hrají několik souvisejících rolí. Jejich příznaky mohou vstupovat do reprezentací jejich sousedů. Jejich odkazy zachovávají cesty mezi jinými uzly. Samy dostávají mezilehlé reprezentace, které se mohou účastnit další agregace. Tyto role nevyžadují použití jejich cílových štítků ve ztrátové funkci.

Na umělé cestě `a – b – c` nechť je `a` trénovací, `b` vnější a `c` testovací. Jedna lokální vrstva může zahrnout příznaky `b` do reprezentace `c`; dvě vrstvy mohou zahrnout informaci z příznaků `a` přes `b`. Odstranění `b` cestu přeruší. To vysvětluje možný tok reprezentací; neplyne z toho, že se štítek `a` stane vstupním příznakem `c` nebo že se kvalita pro `c` nutně zlepší.

Pro kontext lze agregaci zapsat jako

```math
h'_v=\sigma\!\left(\sum_{u\in\mathcal N(v)\cup\{v\}}\alpha_{vu}h_uW\right).
```

Zde $h_u$ je aktuální reprezentace uzlu, $W$ sdílené trénovatelné váhy, $\alpha_{vu}$ koeficienty příspěvků sousedů a $\sigma$ nelineární transformace. Jde o obecný učebnicový tvar lokální vrstvy, který zahrnuje vlastní příspěvek uzlu. Ve standardní symetrické normalizaci GCN je koeficient pro propojenou dvojici $1/\sqrt{\widetilde d_v\widetilde d_u}$, kde stupně $\widetilde d$ zohledňují přidaná vlastní spojení. Výsledek se proto obecně neshoduje s prostým průměrem. Toto spojení s lokální agregací popisují [Kipf a Welling](https://arxiv.org/abs/1609.02907). Notebook zkoumá dostupné příznaky a odkazy, aniž by tuto vrstvu počítal.

Na vstupu první vrstvy může být $h_u$ řádek původních příznaků $x_u$; po vrstvě jde o nový číselný popis uzlu. Matice $W$ zobrazuje příznaky do prostoru nové dimenze a je pro různé uzly jedna a táž. Příznaky konkrétního uzlu a sdílené parametry modelu jsou tedy různé objekty. To také vysvětluje, proč lze natrénované parametry použít i v komponentě, která nemá vlastní trénovací uzel.

V Cora tvoří 233 z 638 odchozích trénovacích záznamů asi 36,5 %. Jmenovatel se vztahuje k záznamům začínajícím v train, nikoli ke všem odkazům grafu. Procento nelze označit jako podíl všech hran vedoucích ven. Počet 13 trénovacích a 138 testovacích uzlů bez sousedů po představeném odstranění vnějších uzlů ukazuje změnu struktury, nikoli srovnání natrénovaných modelů.

## 7. Stupně a souvislost

Stupeň je počet různých sousedů v jednoduchém neorientovaném grafu. Spočítáním obou koncových uzlů každé dvojice v `links` vznikne vektor stupňů délky 2708. Explicitně zadaná délka by zachovala i uzly s nulovým stupněm, kdyby existovaly. Nezávislé spočítání odchozích záznamů dává stejný vektor.

Matice sousednosti reprezentuje stejný graf jedničkou na pozici `(u, v)`, pokud existuje odkaz, a nulou jinak. Pro tento neorientovaný graf je matice symetrická a součet řádku se rovná stupni uzlu. Každý odkaz přispívá ke dvěma stupňům, takže průměrný stupeň se rovná `2 * number_of_links / number_of_nodes`, což souhlasí s 10556 / 2708 ≈ 3,90. Řídká matice použitá pro komponenty ukládá odkazy bez hustého čtvercového pole.

Minimální stupeň je 1, medián 3, průměr 3,90 a maximum 168. Obrázek B používá intervaly zdvojnásobující se šířky, například 2–3 a 4–7, a samostatný interval pro nulu. Výšky jsou počty článků, nikoli hustoty pravděpodobnosti. Dlouhý pravý chvost a 96 uzlů se stupněm vyšším než deset samy o sobě neprokazují mocninné rozdělení.

Průměrný počet sousedů se kontroluje pravidlem dvou koncových uzlů: součet stupňů se rovná dvojnásobku počtu neorientovaných odkazů. `bincount` se použije na spojení vektorů prvních a druhých koncových uzlů `links`, takže každý odkaz přidá jedničku dvěma uzlům. `minlength=num_nodes` zachová místa i pro uzly, které se mezi koncovými uzly nevyskytují. To je zvlášť důležité pro grafy s izolovanými uzly.

Nestejné intervaly histogramu umožňují kompaktně ukázat malé i velké stupně. Se samostatným sloupcem pro každý stupeň od 0 do 168 by byl obrázek přeplněn vzácnými hodnotami. Zde po nule následují intervaly 1, 2–3, 4–7, 8–15 a tak dále. Šířky se liší, na obrázku jde však o kategorie s počtem článků, takže výšku nelze číst jako četnost na jednotku stupně. Kontrola součtu počtů zajišťuje, že je započteno všech 2708 uzlů.

V Cora má 485 článků právě jednoho souseda a 1136 dva nebo tři. Dohromady je to 1621 článků, asi 60 % grafu. Nízký stupeň je typický pro většinu, přestože existuje uzel se 168 sousedy. Například v umělé množině stupňů `[1, 2, 2, 3, 20]` je průměr 5,6 znatelně nad mediánem dvě kvůli jediné velké hodnotě. To vysvětluje vliv pravého chvostu, aniž by se pro Cora tvrdil konkrétní zákon rozdělení.

### 7.1–7.2 Huby a skupiny rozdělení

Maximální stupeň má uzel 1358, kategorie Genetic Algorithms, mimo masky. Stabilní řazení při shodných stupních umístí menší indexy jako první. Průměrné stupně jsou 4,56 v train, 3,90 ve validaci, 3,71 v testu a 3,99 mimo masky; všechny čtyři mediány se rovnají třem. Tato čísla popisují polohu v grafu. Stupeň v neorientované reprezentaci není počtem získaných citací ani mírou vědeckého významu.

### 7.3 Komponenty souvislosti

Komponenta souvislosti je maximální množina uzlů spojených cestami. SciPy určuje komponenty ze samostatné řídké matice sousednosti sestavené z `links` v obou směrech. Cora má 78 komponent. Největší obsahuje 2485 uzlů, tedy 91,8 %; zbývajících 223 tvoří 77 komponent o velikosti 2–26, včetně 57 dvojic. Velká dominantní komponenta nečiní celý graf souvislým.

Mimo největší komponentu leží 85 testovacích uzlů, ale jen 59 testovacích uzlů leží v komponentách bez jediného trénovacího uzlu. Zbývajících 26 sdílí menší komponentu s trénovacími uzly. Jde o různé strukturní otázky. Běžné lokální předávání zpráv nepřekračuje hranice komponent. Natrénované váhy jsou však sdíleny mezi uzly, takže model může předpovídat i v komponentě bez trénovacích uzlů. Příslušnost ke komponentě sama o sobě neurčuje přesnost ani vzdálenost dosažitelnou v pevném počtu vrstev.

Na malém příkladu je rozdíl mezi komponentami vidět i bez algoritmu. Předpokládejme řetězec `0 – 1 – 2`, samostatnou dvojici `3 – 4` a uzel 5 bez odkazů. To dává tři komponenty o velikostech tři, dva a jedna. Z 0 do 2 vede cesta přes 1, ačkoli přímá hrana neexistuje; z 0 do 3 žádná cesta nevede. Uzel 5 je izolovaný a tvoří komponentu velikosti jedna. Samotná absence přímé hrany neznamená různé komponenty.

Pro komponenty notebook vezme `links`, přidá opačné směry a sestaví řídkou matici SciPy. Převod z COO na CSR uspořádá záznamy po řádcích pro zpracování. `connected_components` vrací počet komponent a kód komponenty každého uzlu. Tento kód se neshoduje s tematickou třídou `y`: komponenta může obsahovat různé třídy a jedna třída se může vyskytovat v různých komponentách. Spočítáním četností kódů komponent se získají jejich velikosti.

Samostatné logické pole `has_train` označuje komponenty s alespoň jedním trénovacím uzlem. U testovacího uzlu se kontroluje vlastnost celé komponenty, nikoli jen přítomnost přímého trénovacího souseda. Absence trénovacího souseda ve vzdálenosti jednoho kroku je proto slabší podmínka než absence trénovacích uzlů v celé komponentě. Ani trénovací uzel ve stejné komponentě nezaručuje dosažitelnost během dvou vrstev: nejkratší cesta může být delší než dva přechody.

## 8. Konkrétní uzly, řádky příznaků a odkazy

Pravidlo pro příklady vybírá nejmenší index v každé skupině: 0, 140, 1708 a 640. Tím se předchází omezení na train, k němuž by došlo při výběru prvních několika indexů. Příklady kombinují kategorii, skupinu, aktivní příznaky a stupeň, nečiní si však nárok na reprezentativní vzorek.

Uzel 0 má ve svém 1433rozměrném vektoru devět aktivních pozic. Výstup ukazuje jen prvních osm, počínaje pozicí 19. Pozice příznaku není ID článku ani obnovené slovo. Podobně prvních pět lexikograficky seřazených odkazů ilustruje ukládání dvojic a příslušnost ke skupinám. Všech pět spojuje uzly stejné třídy, neměří však globální homofilii – sklon propojených uzlů patřit do stejné třídy.

Výběr krajních nebo prvních indexů je reprodukovatelný: jiný čtenář najde stejné uzly. Reprodukovatelnost není totéž co statistická reprezentativnost. Odhad podílu dvojic stejné třídy na hranách by vyžadoval počítání přes definovanou množinu odkazů, nikoli pohled na prvních pět. Stejně tak prvních osm aktivních pozic není úplným seznamem devíti příznaků uzlu 0: omezení výstupu je něco jiného než absence zbývajících dat.

### 8.1 Řádek s jedním aktivním příznakem

Uzel 2234 má jediného souseda, 1515, uzel Theory mimo masky se čtyřmi aktivními příznaky a stupněm dva. Příklad ukazuje, odkud by mohla pocházet informace ze sousedních příznaků. Nedokazuje, že centrální článek nelze klasifikovat podle jeho vlastních příznaků, že soused předpověď zlepšuje, ani že dva řádky obsahují pět různých slov: aktivní pozice se mohou shodovat.

## 9. Lokální okolí a jeho interpretace

Obrázek používá uzel 0, jeho přímé sousedy a všechny odkazy mezi vybranými uzly. Sousedé jsou seřazeni podle indexu a omezeni na dvanáct; při překročení limitu by se vypsalo varování o zkrácení. Pevné semínko (seed) rozložení reprodukuje umístění, geometrické vzdálenosti na obrázku však nejsou vzdálenostmi mezi příznaky dokumentů.

Pro Cora jsou vybrány uzly 0, 633, 1862 a 2582. Viditelné jsou čtyři odkazy: tři se středem a jeden další mezi 1862 a 2582. Všechny čtyři uzly patří do Neural Networks. Barevný vzor popisuje jen toto vybrané okolí.

Sestavení obrázku začíná výběrem středu, nikoli náhodným vzorkem článků. Kdyby byl uzel 0 izolovaný, pravidlo by zvolilo nejmenší index neizolovaného uzlu. Pro střed se sousedé najdou přes oba koncové uzly `links`, opakované indexy se vyloučí a vybere se až dvanáct nejmenších. Poté se z úplného seznamu odkazů ponechají dvojice, jejichž oba koncové uzly leží ve vybrané množině. Jde o indukovaný podgraf vybraných uzlů: zahrnuje i odkazy mezi sousedy, nejen paprsky ze středu.

V Cora jsou přímí sousedé tři, takže limit dvanáct nic neodřízne. Odkaz 1862–2582 je zahrnut díky kontrole, že oba koncové uzly leží ve vybrané množině. Další sousedé uzlu 1862 mimo tuto množinu se nekreslí. Popisek stupně se vztahuje k celému grafu a viditelný počet čar kolem uzlu může být menší než tento stupeň.

`NetworkX` ukládá samostatný graf pro obrázek a `spring_layout` počítá dvourozměrné souřadnice. Pomyslný model pružin pomáhá umístit propojené uzly, osy však neměří podobnost článků a délka čáry nekóduje váhu citace. Barva je převzata z třídy, číslo je index článku v Planetoid; větší velikost středu zdůrazňuje jeho roli. Pevné semínko činí umístění reprodukovatelným za srovnatelných podmínek běhu funkce, aniž by se z obrázku stalo nezávislé vědecké kritérium.

### 9.1 Přesně dva kroky versus nejvýše dva kroky

Výpočet vezme sousedy všech přímých sousedů a poté vyloučí střed a přímé sousedy. Zbývající uzly 926, 1166, 1701 a 1866 jsou vzdáleny přesně dva kroky. Spolu se středem a třemi přímými sousedy to dává osm uzlů ve vzdálenosti nejvýše dvou kroků. Používají se úplné seznamy sousedů, nikoli potenciálně zkrácený obrázek.

V GCN s lokálním předáváním zpráv mohou dvě vrstvy kombinovat informaci z příznaků ze vzdálenosti až dvou přechodů. Existence libovolně dlouhé cesty uvnitř komponenty nečiní její koncový uzel dostupným pro dvě vrstvy. Příklad vysvětluje receptivní pole bez použití GCN a bez dodávání cílových štítků jako příznaků.

V řetězci `a – b – c – d` je jediným přímým sousedem `a` uzel `b`, `c` je vzdálen přesně dva kroky a `d` vyžaduje tři. Existuje-li navíc odkaz `a – c`, je uzel `c` již přímým sousedem, ačkoli cesta délky dva přes `b` zůstává. Existence cesty délky dva tedy nemusí vždy znamenat, že nejkratší vzdálenost je dva. Vyloučení středu a přímých sousedů ze sjednocení sousedů sousedů dává přesně nové uzly ve vzdálenosti dva.

Jsou-li sousedé propojeni navzájem, lze během procházení narazit na jeden uzel několikrát. Množina odstraní opakované indexy: počet dosažených uzlů se nerovná počtu prošlých tras. Reprezentace může dostávat příspěvky po několika cestách, v seznamu dosažitelných uzlů se však každý index počítá jednou.

## 10. Souhrn a zachování dat

Slovník `cora` shromažďuje čtrnáct polí o velikostech, příznacích, maskách, stupních a souvislosti. Jeho schéma odpovídá souhrnům CiteSeer a PubMed. Vytištěný literál Pythonu zaokrouhluje průměrný počet aktivních příznaků na jedno desetinné místo a průměrný stupeň na dvě; vypočtené hodnoty zůstávají v paměti. Rozlišení je důležité při porovnávání vytištěných čísel s výpočtem v plné přesnosti.

Na konci se `x`, `y`, `edge_index` a tři masky kontrolují na shodu s kopiemi pořízenými po načtení. Uložený výstup potvrzuje, že jsou nezměněny. Rekonstruované příznaky, příklad řídkého uložení a filtrované grafy použité k počítání jsou samostatné objekty, nikoli předzpracování datasetu.

Souhrn ukládá výsledky pod smysluplnými názvy. `nodes`, `entries`, `links`, `features` a `classes` udávají velikosti a počet kategorií. `binary`, `nnz_mean` a `zero_rows` popisují formát a zaplnění příznaků. `masks` ukládá čtyři počty v pořadí train, validation, test, outside; `train_per_class` obsahuje různé vyskytující se počty trénovacích uzlů na třídu. `[20]` proto znamená stejných dvacet pro všechny třídy, nikoli seznam délky jedna místo sedmi tříd. `degree` ukládá minimum, medián, průměr a maximum; `isolated`, `components` a `largest` jsou charakteristiky souvislosti. Čtrnáct polí slouží ke konzistentnímu čtení výsledků, nikoli k ukládání všech mezilehlých tenzorů.

Kopie `clone()` uchovává samostatné hodnoty tenzoru z okamžiku načtení. Pouhé přiřazení dalšího jména témuž objektu by takovou ochranu před pozdějšími změnami neposkytlo. Na konci `torch.equal` porovná hodnoty s kopiemi. Úspěch znamená, že uvedené tenzory byly při tomto běhu zachovány, nedokazuje však správnost libovolné interpretace statistik. Jde o samostatnou kontrolu, že se průzkum dat nezměnil v nedeklarovanou transformaci dat.

## 11. Co tato studie zjišťuje

Notebook propojuje původní soubory s konzistentní grafovou reprezentací a definuje význam tenzorů. Zjišťuje řídké binární příznaky, nestejné celkové velikosti tříd navzdory stejným trénovacím počtům a neorientovaný graf s nerovnoměrnými stupni a několika komponentami. Ukazuje, proč se uzly mimo hodnoticí masky mohou strukturně účastnit výpočtu.

Tato pozorování popisují data a úlohu klasifikace uzlů. Neposkytují kvalitu modelu, globální odhad homofilie, důkaz užitečnosti agregace sousedů ani rozhodnutí o normalizaci příznaků. Absence smyček se týká načtených dat; vlastní spojení zaváděná operátorem GCN jsou samostatnou operací modelu.

## Zdroje

Formát souborů popisuje [původní repozitář Planetoid](https://github.com/kimiyoung/planetoid) a [referenční zavaděč GCN](https://github.com/tkipf/gcn/blob/master/gcn/utils.py). [Dokumentace PyG Planetoid](https://pytorch-geometric.readthedocs.io/en/latest/generated/torch_geometric.datasets.Planetoid.html) popisuje rozhraní, její aktuální verze se však může od uloženého běhu lišit. [Zdrojový kód čtečky PyG](https://github.com/pyg-team/pytorch_geometric/blob/2.8.0/torch_geometric/io/planetoid.py) ukazuje operace převodu. Původní výběr je distribuován v [archivu LINQS Cora](https://linqs-data.soe.ucsc.edu/public/lbc/cora.tgz).

Souvislost mezi lokálními okolími a receptivním polem GCN vychází z práce Kipfa a Wellinga [Semi-Supervised Classification with Graph Convolutional Networks](https://arxiv.org/abs/1609.02907), ICLR 2017. Zde se používá k interpretaci struktury grafu, aniž by se uváděl experiment s modelem.
