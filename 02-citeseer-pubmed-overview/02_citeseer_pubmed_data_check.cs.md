# Etapa 02. Rozdíly mezi Cora, CiteSeer a PubMed

[English](README.md) | [Русский](02_citeseer_pubmed_data_check.ru.md) | [Čeština](02_citeseer_pubmed_data_check.cs.md)

Tento průvodce doprovází [02_citeseer_pubmed_data_check.ipynb](02_citeseer_pubmed_data_check.ipynb) ([Otevřít v Colabu](https://colab.research.google.com/drive/1SWRS49rCZ3_rRd0LlwucmyKv5OMez96O)). Jeho oddíly sledují notebook a vysvětlují výpočty a rozdíly, které odhalují. Hlavní pozornost je věnována reprezentaci dat, významu příznaků, trénovacím štítkům a struktuře grafů. Číselná pozorování se týkají uloženého zkoumání dat Planetoid bez uživatelských transformací, s veřejným rozdělením (public split).

Všechny tři datasety popisují citační sítě, nejsou však zaměnitelnými vzorky jedné úlohy. Cora obsahuje články o strojovém učení, CiteSeer články v šesti tematických kategoriích a PubMed zde znamená výběr Pubmed-Diabetes, označený podle kategorie diabetu, kterou se publikace zabývá. Článek je uzel; jeho cílový štítek, řádek slovních příznaků, odkazy a příslušnost ke skupině popisují různé stránky tohoto uzlu.

Notebook podrobně zkoumá CiteSeer a PubMed a porovnává je se zavedeným souhrnem Cora. Žádný natrénovaný model ani výsledek klasifikace zde není. Srovnání vysvětluje vlastnosti, které mohou ovlivnit grafový model, neřadí však datasety podle obtížnosti ani nepředpovídá rozdíl v přesnosti.

## Teoretický základ srovnání

### Co se přenáší z Cora na další dva datasety

Klasifikace uzlů znamená, že každému článku je třeba přiřadit jednu z množiny předem daných kategorií. Příznaky číselně popisují obsah článku, štítek udává cílovou odpověď a graf navzájem propojuje články. Tyto tři zdroje informací nejsou zaměnitelné: přítomnost odkazu ještě neurčuje třídu a index pozice ve slovníku není štítkem tématu.

Ve všech třech případech se používá transduktivní nastavení: celý graf a příznaky všech uzlů jsou k dispozici, optimalizace se však smí opírat jen o trénovací štítky. Částečné označení znamená, že se použije malý počet trénovacích odpovědí, nikoli že zbývající štítky v souboru chybějí. Validace slouží k výběru modelu a sledování trénování, test ke konečnému hodnocení. Uzly mimo masky zůstávají v grafu a mohou se účastnit prostřednictvím svých příznaků a odkazů, i když jejich štítky nevstupují do ztráty ani do metrik na daných maskách.

Planetoid je zde společný formát připravených dat a zavaděč PyG, nikoli model trénovaný v tomto notebooku. Shodná podoba `Data` umožňuje použít stejné výpočty na všechny tři grafy. Nečiní však slovníky, třídy ani váhy příznaků významově rovnocennými. Například sloupec 19 v CiteSeer nelze ztotožnit se sloupcem 19 v Cora: jde o různé slovníky.

### Jak porovnávat vlastnosti, které se mění současně

Počet uzlů charakterizuje velikost množiny objektů. Počet odkazů a rozdělení stupňů charakterizují vztahy mezi nimi. Počet sloupců příznaků určuje dimenzi popisu jednoho objektu. Počet tříd charakterizuje prostor cílových odpovědí a podíl train dostupné trénovací štítky. Nárůst jednoho čísla neurčuje směr, kterým se změní ostatní.

Srovnání je proto užitečné číst jako několik souvisejících otázek. Co se změnilo v příznacích: dimenze, typ hodnot, nebo měřítko řádků? Změnila se dostupnost trénovacích štítků? Co omezuje šíření po grafu: malý počet sousedů, rozpad na komponenty, nebo vzdálenosti uvnitř komponenty? Taková analýza vysvětluje rozdíly v datech, aniž by je měnila v nepodložené pořadí obtížnosti úloh.

Průvodce opakuje potřebné definice, aby jej bylo možné číst samostatně. Podrobná rekonstrukce Cora a základní příklady tenzorů jsou uvedeny v [průvodci etapou 01](../01-cora-baseline/01_cora_data_check.cs.md); zde se tytéž pojmy uplatňují na rozdíly mezi datasety.

## 1. Příprava a uložené prostředí

PyTorch ukládá tenzory, PyG načítá grafy, SciPy hledá komponenty z řídkých matic a Matplotlib a NetworkX vytvářejí obrázky. Buňka s podmíněnou instalací vyžaduje v Colabu PyG 2.8.1 a lokálně nic neinstaluje.

## 2. Načtení tří grafů pro různé účely

Každý dataset `Planetoid` obsahuje jeden graf, získaný přes `dataset[0]`. Parametr `split="public"` volí pevné masky. Žádná transformace (transform) není zadána. Všechny načtené tenzory se kopírují pro kontrolu zachování.

Objekt `Data` zarovnává informace podle indexu uzlu: `x` obsahuje jeden řádek příznaků na uzel, `y` jeden celočíselný štítek, `edge_index` dva řádky indexů uzlů a každá maska jeden booleovský prvek na uzel. Index je pozice v tenzorech, nikoli původní identifikátor článku ani jeho název.

Cora se načítá pro souhrn surových souborů v oddílu 3 a pro závěrečnou kontrolu zachování. Podrobný sloupec Cora v oddílu 7 je převzat z uloženého souhrnu etapy 01. Načtení Cora proto neznamená opakování podrobné analýzy etapy 01 ani spuštění jejího notebooku.

Pro matici `x` znamená tvar `(N, F)` $N$ článků s $F$ příznaky každý. Pro CiteSeer je to `(3327, 3703)`, pro PubMed `(19717, 500)`. Štítky mají tvar `(N,)` a `edge_index` tvar `(2, E)`, kde $E$ označuje počet orientovaných záznamů uložení. Typ příznaků `float32` připouští nuly a jedničky i reálné váhy; samotný typ binárnost neurčuje. Celočíselný typ `int64` indexů a tříd ukládá čísla a typ masek `bool` ukládá odpovědi o příslušnosti ke skupině.

Volání `dataset[0]` vybírá jediný graf datasetu, nikoli článek číslo 0. Uzel se vybírá uvnitř jeho tenzorů, například řádkem `data.x[0]`. Názvy ve slovnících `datasets` a `graphs` umožňují předat sdílené funkci právě CiteSeer nebo PubMed, aniž by se výpočty přepisovaly.

## 3. Jak se ze souborů Planetoid stává graf

Každý dataset používá osm souborů. Párové `x` a `y` obsahují příznaky a štítky one-hot označených trénovacích příkladů; `allx` a `ally` je zahrnují do většího netestovacího bloku; `tx` a `ty` obsahují testovací řádky. `graph` ukládá seznamy sousedů a `test.index` určuje testovací pozice. Matice příznaků se čtou jako tenzory s pohyblivou řádovou čárkou. Po zarovnání se ze štítků one-hot stanou celočíselná ID kategorií. Trénovací maska vybírá první řádky původního označeného bloku, validační dalších 500 a testovací indexy z `test.index`.

Je důležité rozlišovat surovou matici štítků od výsledného `data.y`. Surové označené bloky Cora, CiteSeer a PubMed obsahují postupně 140, 120 a 60 řádků. Výsledné štítky pokrývají 2708, 3327 a 19717 uzlů. Počtem trénovacích štítků se rozumí velikost surového bloku, nikoli délka výsledného tenzoru.

Souhrnná funkce čte surové objekty a používá shodné definice počítání. Cora má 1708 netestovacích a 1000 testovacích řádků; PubMed 18717 a 1000. Součty odpovídají počtu uzlů a v testovacích rozsazích nejsou mezery. CiteSeer má 2312 netestovacích a 1000 testovacích řádků, jeho slovník však obsahuje 3327 uzlů. Patnáct chybějících řádků vyžaduje zvláštní zacházení.

### CiteSeer: chybějící řádky jako vlastnost formátu

Tisíc testovacích indexů CiteSeer leží v rozsahu 2312–3326, který obsahuje 1015 pozic. Patnáct pozic chybí. Zavaděč rozšíří testovací blok, vloží nulové řádky příznaků a štítků a zarovná řádky s pozicemi v grafu. Index maxima zcela nulového řádku štítků je nula, takže výsledné `y` obsahuje patnáct zástupných nul bez skutečných anotací tříd. Indexy a odkazy těchto vrcholů již v grafu existují; zavaděč doplní chybějící řádky tenzorů.

Těchto patnáct uzlů leží mimo všechny veřejné masky. Zástupná nula neznamená příslušnost k AI. Mezera uvnitř rozsahu testovacích indexů také neznamená příslušnost k testu: maska zahrnuje jen uvedené indexy.

Mezeru je snazší vidět na hypotetickém rozsahu 100–104. Předpokládejme, že testovací pozice jsou uvedeny jako 100, 101, 103 a 104: uzel 102 mezi indexy grafu existuje, neexistuje však pro něj odpovídající testovací řádek. Rozšíření vytvoří místo i pro něj, aby indexy řádků souhlasily s grafem. Testovací maska však zůstává pravdivá jen pro čtyři uvedené pozice; vyplněný řádek 102 se nestane testovacím příkladem. Jde o cvičný příklad mezery v indexech, nikoli o další data CiteSeer.

Běžný řádek one-hot pro třídu 2 ze šesti vypadá jako `[0, 0, 1, 0, 0, 0]`. Zástupný řádek `[0, 0, 0, 0, 0, 0]` takovou jedničku nemá. Operace, která vybírá pozici maxima, vrací při shodě všech hodnot první index, jde však o číselný výsledek operace, nikoli o obnovenou anotaci. Přítomnost platného celého čísla 0 v `y` proto sama o sobě nedokazuje, že je štítek skutečný.

Čísla pomáhají ověřit smysl rozšíření: $2312+1000=3312$ dodaných řádků, zatímco uzlů je 3327; rozdíl patnácti odpovídá $1015-1000$ chybějícím pozicím. Jde o aritmetické sladění struktury souborů. Není to nový důkaz, že každý uzel Planetoid odpovídá konkrétnímu chybějícímu ID původního vydání: notebook zachovává i tuto mez důkazů.

### Surové výskyty a různé vztahy

Seznamy Cora obsahují 10858 záznamů, bez smyček a s 302 opakovanými výskyty. CiteSeer má 9464 záznamů, z toho 248 výskytů smyček a 236 opakování. PubMed má 88676, z toho šest výskytů smyček a 25 opakování. Počty smyček a opakování se mohou překrývat, takže obecně nelze obojí jednoduše odečíst od celku.

Zavaděč odstraňuje smyčky a slučuje opakované uspořádané dvojice. Opačné záznamy nevytváří: symetrie se kontroluje na načtených datech. Výsledkem je 10556, 9104 a 88648 různých záznamů bez smyček. V CiteSeer obsahuje 48 surových seznamů sousedů jen samotný uzel; po odstranění smyček nemají tyto uzly žádné sousedy. Jde o jinou zvláštnost než patnáct chybějících řádků příznaků.

Notebook také odděluje citační záznamy původního vydání od vyčištěného grafu. Citovaná vydání LINQS obsahují 4732 záznamů CiteSeer, z toho 124 sebecitací, a 44338 záznamů PubMed, z toho tři sebecitace. Počet zdrojových záznamů, počet orientovaných záznamů uložení a počet různých neorientovaných odkazů odpovídají na různé otázky. Nelze je porovnávat jako jednu měrnou jednotku.

Smyčka popisuje spojení uzlu se sebou samým v grafové reprezentaci. Sebecitace zde znamená záznam, ve kterém se identifikátory citujícího a citovaného článku shodují. Nesmí se zaměňovat s jiným užitím slova „sebecitace“ – když autor cituje jinou ze svých vlastních prací. Tato analýza kontroluje dvojice identifikátorů článků.

Abychom viděli, jak se čítače překrývají, vezměme čtyři záznamy `(5, 5)`, `(5, 5)`, `(5, 8)`, `(8, 5)`. Celkem jsou zde čtyři záznamy, jeden opakovaný výskyt a dva výskyty smyček. Po sloučení opakování zbudou tři různé dvojice; po odstranění smyčky zbudou dva orientované záznamy jednoho odkazu. Mechanické odečtení $4-1-2$ by dalo jedna, protože jedno opakování smyčky se započítá dvakrát.

Pro CiteSeer je z $9464-236=9228$ různých záznamů 124 různých smyček: $9228-9104=124$. Pro PubMed to dává $88676-25=88651$ různých záznamů a $88651-88648=3$ různé smyčky. Čísla 248 a šest se týkají výskytů smyček před sloučením, zatímco 124 a tři se týkají různých dvojic se shodnými koncovými uzly. Tyto jednotky počítání vysvětlují souhrn bez dvojího odečítání.

Odstranění smyčky neodstraní samotný uzel. Pokud měl i jiné sousedy, zůstane s nimi propojen. Jen pokud všechny jeho záznamy ukazovaly na něj samotný, stane se po odstranění smyček jeho stupeň nulovým. Počet smyček se proto nerovná počtu uzlů, které se stanou izolovanými: CiteSeer má 124 různých smyček, ale 48 izolovaných uzlů.

## 4. Společné definice a analytické funkce

Záznam `edge_index` je jeden orientovaný sloupec `(source, target)`. Neorientovaný odkaz je různá neuspořádaná dvojice různých uzlů. Počet sloupců lze dělit dvěma jen tehdy, má-li každý sloupec opačný záznam a nejsou-li žádné smyčky ani opakování. Kontrolní funkce ověřuje tvary a rozsahy, kóduje dvojice jako `u * N + v`, aby našla opakování a opačné záznamy, a vytváří samostatný tenzor `links` s koncovými uzly `u < v`.

Stupeň počítá různé sousedy v tomto jednoduchém neorientovaném grafu. Nepočítá získané citace: směr citace je ztracen. Komponenta souvislosti je maximální množina uzlů spojených cestami; izolovaný uzel má stupeň nula a tvoří komponentu velikosti jedna. Pro komponenty se sestavují řídké matice sousednosti bez alokace husté čtvercové matice.

U příznaků označuje `x != 0` aktivní buňky nezávisle na jejich hodnotách. Počítání v řádku dává počet aktivních pozic slovníku. Funguje to pro binární indikátory i pro váhy; součet hodnot má v těchto formátech jiný význam. Medián se řídí `torch.median`: při sudém počtu hodnot se volí menší ze dvou prostředních.

Pomocné funkce také definují čtyři disjunktní skupiny, vypisují počty tříd a masek, vybírají příklady a kreslí obrázky. `outside masks` je doplněk train, validation a test. Kontrola masek ověřuje booleovský typ, disjunktnost a úplné pokrytí čtyřmi skupinami. Shodné intervaly stupňů a pravidla výběru okolí pomáhají datasety porovnávat.

### Proč se používají sdílené funkce

Funkce definuje výpočet jednou a volání mu předá konkrétní data. V podrobném výkladu Cora se mnoho operací objevuje jako samostatné bloky; jejich opakování pro dva grafy by zde vytvořilo dvě kopie, které se snadno změní nekonzistentně. Sdílené funkce toto riziko snižují a činí definice měření shodnými. Neodstraňuje to potřebu ověřit, že jsou samotné funkce správné a že vstupní data jsou významově srovnatelná.

`check_sizes_and_edges` kontroluje tvary a platnost indexů a kódů tříd, počítá smyčky, opakování a záznamy bez opačného směru a vrací `links`. Kód `u * N + v` mění dvojici na číslo políčka ve čtvercové tabulce: různé platné dvojice dávají různé klíče. Opačná dvojice má klíč `v * N + u`; `isin` kontroluje, zda jsou takové klíče přítomny, a `unique` ponechá různé. Po seřazení koncových uzlů pomocí minima a maxima se z obou orientovaných záznamů stane jedna dvojice pro neorientované počítání.

`describe_features` nejprve ověří, že hodnoty jsou konečné, poté měří binárnost, aktivní pozice a nulové řádky. Větev pro nebinární příznaky navíc zkoumá váhy, součty a normy. Právě tato větev zviditelní odlišnost PubMed, aniž by bylo nutné samostatně definovat, co se počítá jako aktivní příznak. Zjištění typu s pohyblivou řádovou čárkou nestačí: tenzor binárního CiteSeer má také typ s pohyblivou řádovou čárkou.

`groups_of`, `group_of` a `check_masks` definují čtyři skupiny a kontrolují jejich přiřazení k uzlům. `category_table` počítá četnosti kódů pomocí `bincount`, včetně uvnitř masek; `plot_categories` vykresluje počty a zvýrazňuje zástupné řádky. Toto zvýraznění je důležité, protože prostý součet `y == 0` nerozliší skutečnou anotaci AI od zástupné hodnoty.

`example_nodes`, `show_active_features` a `example_edges` vybírají reprodukovatelné příklady. `structure` počítá stupně a komponenty, `plot_degrees` ukazuje rozdělení stupňů a `component_table` ukazuje velikosti komponent a polohu skupin vůči největší komponentě. `neighbourhood_center` vybírá střed a `plot_neighbourhood` kreslí lokální obrázek. Pomocná funkce `finish` formátuje osy, mřížku a rámečky a nepočítá vlastnosti grafu.

Funkce `raw_planetoid_summary` je definována dříve, v oddílu 3: zkoumá surové soubory, nikoli hotový `edge_index`. Tím se oddělují dvě úrovně kontroly. Nejprve se zjistí, jaké zvláštnosti jsou ve zdroji přítomny a co zavaděč mění; poté se výsledná reprezentace zkoumá jednou společnou sadou funkcí.

`assert` zastaví běžné provádění, je-li porušena povinná podmínka, například nesprávný tvar tenzoru. Čítače vlastností grafu umožňují nejprve vidět velikost odchylky, místo aby se předpokládalo, že smyčky ani opakování neexistují. Transformace potřebné k počítání se provádějí na samostatných objektech. Kopie původních tenzorů a závěrečné porovnání ověřují, že tato analytická práce nenahradila načtená data.

## 5. CiteSeer: řídké binární příznaky a roztříštěný graf

### 5.1 Velikosti a integrita

Graf má 3327 uzlů, 3703 příznaků na uzel a šest ID tříd, 0–5. `x` má typ `float32`, štítky a indexy hran `int64`. `edge_index` má 9104 sloupců. Kontroly nenacházejí žádné smyčky, opakování ani záznamy bez opačné dvojice; to dává 4552 různých neorientovaných odkazů. Více uzlů než v Cora neznamená více odkazů: Cora jich má 5278.

### 5.2 Příznaky

CiteSeer používá binární indikátory přítomnosti slov. Aktivních je 105165 z 12319881 buněk, tedy 0,85 %; matice je řidší než u Cora s jejími 1,27 %. Řádek má v průměru 31,6 aktivních pozic, medián 32, maximum 54. Jde o různé příznaky slovníku, nikoli o délky dokumentů. Planetoid neobsahuje řetězce slovníku ani úplné texty.

Minimum je nulové kvůli patnácti řádkům doplněným zavaděčem. Nejde o patnáct zdokumentovaných článků, které náhodou neobsahovaly žádná slova ze slovníku. Toto rozlišení ovlivňuje interpretaci rozdělení příznaků i tříd. Notebook tyto řádky ponechává beze změny.

U binárního pytle slov znamená řádek jako `[0, 1, 1, 0]` přítomnost dvou příznaků slovníku. Neříká, které slovo se objevilo první ani kolikrát se které opakovalo. Součet řádku se rovná počtu aktivních pozic slovníku, nikoli však délce celého textu: slova mimo slovník nejsou reprezentována vůbec.

Popis vydání CiteSeer spojuje sestavení slovníku o 3703 pozicích se stemmingem, odstraněním stop slov a filtrováním podle dokumentové frekvence. Stemming slučuje některé tvary slov podle kmene, seznam stop slov vylučuje vybraná slova a dokumentová frekvence počítá dokumenty s alespoň jedním výskytem slova. Jde o historii přípravy původních příznaků; v notebooku se hotová matice čte bez opakování těchto operací. Práh deseti dokumentů z popisu vydání se zde samostatným zkoumáním sloupců neověřuje.

Hustota matice je definována jako $\mathrm{nnz}(X)/(N F)$: počet nenulových buněk vydělený počtem všech buněk. Průměrný počet aktivních příznaků na uzel se rovná $\mathrm{nnz}(X)/N$, takže hustota se rovná tomuto průměru vydělenému $F$. Pro CiteSeer je to asi $31.6/3703\approx0.85\%$, pro Cora $18.2/1433\approx1.27\%$. Více aktivních pozic na článek tak může jít ruku v ruce s nižší hustotou celé matice kvůli většímu slovníku.

### 5.3 ID kategorií a výhrada k zástupným štítkům

Kódy jsou 0 pro AI, 1 pro ML, 2 pro IR, 3 pro DB, 4 pro Agents a 5 pro HCI. Zkratky jsou převzaty z původního vydání. Korespondence ID byla stanovena porovnáním příznaků a je popsána v notebooku; nebyla odvozena seřazením názvů. Z 3312 uzlů s dodanými příznaky je 3292 jednoznačně přiřazeno ke zdrojovému článku; u dvaceti se vektor shoduje s několika články. To není totéž co jednoznačná korespondence pro každý vrchol.

Počty výsledného `y` podle ID jsou 264, 590, 668, 701, 596 a 508. První číslo obsahuje patnáct zástupných štítků; skutečných dodaných anotací AI je jen 249. Na obrázku 1 je zástupná část vyznačena šrafováním. Největší třídou je DB. Train má přesně dvacet příkladů každé třídy, tedy 16,7 %, zatímco celkové počty jsou nestejné. Podíly tříd ve validaci a testu popisují tyto masky a k výběru modelu se nepoužívají.

Obvyklé čtení zkratek je AI jako umělá inteligence, ML jako strojové učení, IR jako vyhledávání informací, DB jako databáze, HCI jako interakce člověka s počítačem a Agents jako témata týkající se agentů. V README původního vydání jde o názvy kategorií, nikoli o definice hranic jednotlivých výzkumných oborů. Stejné číselné ID v Cora a CiteSeer neoznačuje stejné téma. Také barva je vázána na kód v rámci datasetu: shodné barvy v různých grafech neznamenají shodné třídy napříč datasety.

Zde je užitečné rozlišovat rozdělení kódů `y` od rozdělení skutečných anotací. Číslo 264 a podíl 7,9 % správně popisují pozice s kódem 0 mezi 3327 uzly, patnáct z nich jsou však zástupné hodnoty. Mezi 3312 dodanými anotacemi má AI 249 článků, asi 7,5 %. Různé jmenovatele odpovídají na různé otázky. Notebook ponechává všech 3327 uzlů a zástupné hodnoty ukazuje zvlášť; tato výhrada nenavrhuje jejich odstranění z grafu.

V train má každá třída podíl $20/120=16.7\%$. Pro AI je to více než její podíl mezi skutečnými anotacemi, pro DB méně. Takový rozdíl popisuje rozdělení, neurčuje však znaménko chyby modelu. Na obrázku četností neoznačuje šrafování zástupného segmentu samostatnou sedmou třídu: cílových kategorií je stále šest.

### 5.4 Veřejné rozdělení a trénovací štítky

Train obsahuje 120 uzlů, 0–119; validace 500 uzlů, 120–619; test 1000 uvedených pozic v rozsahu 2312–3326. Masky se nepřekrývají. Zbývajících 1707 uzlů leží mimo masky, včetně všech patnácti zástupných štítků. Trénovací podíl je 3,6 %, vnější podíl 51,3 %.

Při transduktivním učení jsou k dispozici celý graf a příznaky všech uzlů, aktualizace parametrů však řídí jen trénovací štítky. Validace je určena k výběru modelu, test ke konečnému hodnocení. Vyloučení štítku ze ztrátové funkce je něco jiného než odstranění uzlu a jeho hran. Zejména uzly bez příznaků mimo masky zůstávají sousedy označených uzlů.

Vnější skupina obsahuje dvě různé situace: 1692 uzlů s původními štítky, které se ve veřejném trénování a hodnocení nepoužívají, a patnáct uzlů bez skutečných štítků. Žádná role v maskách nemusí vždy znamenat žádnou anotaci v souboru. Pro úplnost rozdělení se kontroluje nejen to, že $120+500+1000+1707=3327$, ale také to, že každý index patří právě do jedné skupiny.

Rozsah od minimálního po maximální testovací index není testovací maskou. Kdyby se maska nahradila kontrolou příslušnosti k tomuto rozsahu, patnáct zástupných uzlů by chybně vstoupilo do hodnocení. U Cora by taková chyba podle počtu vybraných uzlů nebyla vidět, protože její testovací rozsah nemá mezery. CiteSeer ukazuje, proč je třeba pravidlo číst jako výběr uvedených indexů, nikoli prostě intervalu.

### 5.5 Příklady uzlů a příznaků

Pravidlo vybírá minimální index každé skupiny: 0, 120, 2312 a 620. Uzel 0 je trénovací příklad DB s 31 aktivními příznaky a jedním sousedem; ostatní příklady mají 29, 34 a 36 aktivních pozic a stupně dva, čtyři a devět. Tím se spojují různé charakteristiky jednoho uzlu, aniž by se tvrdilo, že vzorek je reprezentativní.

Prvních osm zobrazených aktivních pozic uzlu 0 začíná na 184 a každá hodnota se rovná 1. Jde o souřadnice příznaků, nikoli o názvy slov v článku. Funkce `structure` se zde volá již k získání stupňů a informací o komponentách, ačkoli jejich interpretace je uvedena v 5.7.

### 5.6 Příklady odkazů

Prvních pět lexikograficky seřazených odkazů ukazuje třídy a skupiny jejich koncových uzlů. Odkaz `{0, 628}` je uložen jako `(628, 0)` ve sloupci 0 a jako `(0, 628)` ve sloupci 1801. Dva sloupce kódují jeden odkaz. Všech pět příkladů spojuje uzly stejné třídy, deterministické pravidlo, které je vybírá, však neměří podíl takových odkazů v grafu.

### 5.7 Stupně, izolované uzly a komponenty

Medián stupně je dva, průměr 2,74 a maximum 99 u uzlu 1422. Uzlů se stupněm jedna je 1331, tedy 40,0 %; 81 jich má stupeň vyšší než deset. Histogram používá intervaly zdvojnásobující se šířky a šedý sloupec pro nulu. Výšky jsou počty, nikoli hustoty; přítomnost chvostu nedokazuje konkrétní statistický zákon.

Mezi 48 izolovanými uzly je šest ve validaci, dvanáct v testu a třicet mimo masky; žádný v train. Mají nenulové příznaky. Naopak žádný z patnácti uzlů bez příznaků není izolovaný: čtrnáct má stupeň jedna a jeden stupeň dva. Chybějící atributy a chybějící odkazy jsou různé vlastnosti, nikoli dva popisy téže anomálie.

Obrázek okolí ukazuje uzel 0 a jeho jediného souseda 628, oba DB. Tvoří samostatnou komponentu – dvojici. Pevné semínko řídí umístění na obrázku, nikoli data; jde o jeden lokální příklad. Obecné pravidlo zahrnuje všechny odkazy mezi středem a nejvýše dvanácti přímými sousedy a v případě potřeby vyznačí zkrácení.

CiteSeer má 438 komponent. Největší obsahuje 2120 uzlů, tedy 63,7 %; zbývajících 1207 tvoří 437 komponent o velikosti nejvýše osmnáct, včetně 249 dvojic a 48 samostatných uzlů. Pouze 38 komponent obsahuje alespoň jeden trénovací uzel. Z tisíce testovacích uzlů leží 337 mimo největší komponentu, 310 jich však leží v komponentách bez trénovacích uzlů. Zbývajících 27 leží v menších komponentách, kde train přítomen je. Dvanáct izolovaných testovacích uzlů je již zahrnuto v 310; nesmí se přičítat znovu.

Tyto počty rozlišují polohu mimo dominantní komponentu od absence trénovacích uzlů v komponentě. Běžné lokální předávání zpráv nepřekračuje hranice komponent. GCN přesto používá sdílené naučené parametry všude, včetně komponent bez trénovacích uzlů. Těchto 310 uzlů dostane předpovědi, jejichž přesnost není počtem určena. Izolovaný uzel také využívá své vlastní příznaky, pokud model zahrnuje vlastní spojení, ačkoli od sousedů žádnou informaci nedostává.

Závěrečný slovník CiteSeer ukládá velikosti a statistiky příznaků, masek, stupňů a komponent pro oddíl 7.

### Proč chybějící příznaky a chybějící sousedé ukládají různá omezení

Uvažujme hypotetický propojený uzel $v$ s nulovým řádkem $x_v$. V první vrstvě je jeho vlastní příspěvek příznaků nulový, členy od jeho sousedů však mohou být nenulové. Nová reprezentace $h_v$ se proto může stát nenulovou a účastnit se další vrstvy. Výsledek závisí na vahách a nelinearitě, takže nenuloví sousedé nezaručují nenulový výstup, z nulového vstupu však neplyne ani trvale nulový signál.

U izolovaného uzlu s nenulovými příznaky je situace opačná: informace o atributech je přítomna, informace od sousedů ne. Když model přidává vlastní spojení, může standardní lokální GCN transformovat vlastní vektor uzlu sdílenými naučenými vahami. Předpověď to neznemožňuje, i když uzel nedostává žádnou dodatečnou informaci od jiných článků. Šest validačních a dvanáct testovacích uzlů mezi izolovanými stále vstupuje do příslušných hodnocení.

Ponechání uzlu s nulovými příznaky je něco jiného než jeho odstranění. Jeho existující odkazy se podílejí na stupních a normalizačních koeficientech; v dalších vrstvách může mít uzel novou reprezentaci. Popis „nulový soused jen zřeďuje průměr“ je proto příliš úzký: GCN nemusí nutně používat aritmetický průměr a účinek závisí na vrstvě a zvoleném operátoru. Tento notebook ukazuje, že takové uzly existují, aniž by měřil jejich vliv na natrénovaný model.

### Jak rozlišit komponentu, její velikost a složení podle masek

Počet komponent počítá samostatné souvislé části. Počet uzlů mimo největší komponentu počítá objekty, nikoli části. Například 249 dvouuzlových komponent obsahuje 498 uzlů, asi 15 % CiteSeer; 48 jednouzlových komponent obsahuje 48 uzlů. Největší komponenta obsahuje 2120 uzlů a všechny ostatní dohromady 1207. Stejný podíl největší komponenty proto ještě neurčuje rozdělení velikostí ostatních.

Malá komponenta může obsahovat trénovací i testovací uzly. V hypotetickém samostatném řetězci tří uzlů umožní jeden trénovací uzel, aby dva testovací uzly patřily do komponenty s trénovacím uzlem, přestože leží mimo největší část grafu. V jiné samostatné dvojici dvou testovacích uzlů žádné trénovací uzly nejsou. Tyto případy vysvětlují, proč nelze počet testovacích uzlů mimo největší komponentu zaměnit za počet testovacích uzlů bez train v jejich komponentě.

V Cora je takových testovacích uzlů bez train 59, tedy 5,9 % testovací množiny; v CiteSeer 310, tedy 31,0 %. U CiteSeer je také samostatně známo, že 337 testovacích uzlů leží mimo největší komponentu a $337-310=27$ v menších komponentách s train. Číslo 38 se vztahuje ke komponentám obsahujícím train a číslo 310 k testovacím uzlům v komponentách bez train. Jde o různé jednotky a různé vlastnosti. Ve výsledném notebooku jsou již vypočteny; nejde o chybějící budoucí kontrolu.

Parametry modelu jsou sdíleny napříč komponentami. Trénování na train tyto parametry určí a jejich použití na jinou komponentu využívá vlastní příznaky a lokální odkazy této komponenty. Žádná cesta mezi komponentami přitom nevzniká. Je třeba odlišovat přenos naučené transformace od předávání reprezentací po hranách: první je možný bez cesty v grafu, druhé je omezeno souvislostí.

## 6. PubMed: vážené příznaky, málo štítků a jedna komponenta

### 6.1 Velikosti a integrita

PubMed má 19717 uzlů, 500 příznaků a tři ID tříd, 0–2. Jeho 88648 sloupců neobsahuje smyčky ani opakování a každý má opačný záznam, takže neorientovaných odkazů je 44324. Původních 44338 citačních záznamů je jiná veličina: tři jsou sebecitace a dalších jedenáct opakuje neuspořádanou dvojici již započtenou, v libovolném směru. Tím se sladí zdrojový počet s naměřeným jednoduchým grafem.

### 6.2 Co znamenají vážené slovní příznaky

Vydání popisuje příznaky jako vektory TF/IDF. Četnost termínu (term frequency) charakterizuje přítomnost nebo četnost slova v dokumentu; inverzní dokumentová frekvence (inverse document frequency) snižuje relativní důraz na slova společná mnoha dokumentům. Běžná koncepční podoba je

```math
\mathrm{tf}(t,d)\log\bigl(N/\mathrm{df}(t)\bigr)
```

kde $\mathrm{df}(t)$ počítá dokumenty obsahující slovo $t$. Varianty škálování četnosti, vyhlazování a normalizace se liší. Vzorec vysvětluje myšlenku, nerekonstruuje však přesný recept PubMed: citovaný popis přípravy jej úplně neurčuje.

[Vysvětlení TF/IDF ve scikit-learn](https://scikit-learn.org/stable/modules/feature_extraction.html#tfidf-term-weighting) uvádí příklady takových konvencí. Jde o referenční materiál o reprezentaci, nikoli o důkaz, že PubMed byl připraven pomocí scikit-learn nebo jeho výchozího nastavení.

PubMed není binární. Jeho 988031 aktivních buněk obsahuje 173169 různých hodnot; kladné váhy leží přibližně mezi 0,001247 a 1,263, s mediánem 0,02703. Váha může přesáhnout jedničku, protože nejde o pravděpodobnost. Například uzel 0 má váhu 0,00499937 na pozici 7 a 0,0480492 na pozici 11. Souřadnice stále znamenají pozice ve slovníku, nikoli dostupné řetězce slov.

Hustota matice je 10,02 %, podstatně vyšší než u CiteSeer navzdory menšímu počtu sloupců. Řádky obsahují 5–122 aktivních pozic, s průměrem 50,1 a mediánem 50; nulové řádky nejsou. Součet vah TF/IDF není počet slov. Součty řádků leží mezi 1,272 a 2,901, eukleidovské normy mezi 0,201 a 1,291. Řádky tedy nemají společný součet ani jednotkovou délku. Notebook je nenormalizuje a nevolí politiku experimentálního předzpracování.

### TF a IDF na cvičném příkladu

V hypotetickém korpusu čtyř dokumentů uvažujme dvě slova. První se vyskytuje ve všech čtyřech, druhé jen v jednom. Pro ilustrativní pravidlo $\mathrm{IDF}(t)=\log(N/\mathrm{df}(t))$ dostane první $\log(4/4)=0$, druhé $\log(4/1)=\log4$. Při stejném TF dostane druhé větší váhu, protože je v korpusu vzácnější. Bere-li se TF jako počet výskytů v dokumentu, tři výskyty vynásobí tento IDF třemi. Jiné konvence TF mohou četnost dělit délkou dokumentu nebo ji transformovat logaritmem.

To vysvětluje dvě různé úrovně počítání. TF se vztahuje ke konkrétnímu článku, dokumentová frekvence k počtu článků, které slovo obsahují. Desetinásobné opakování slova v jednom článku nezvýší jeho dokumentovou frekvenci o deset. Vyhlazování a aditivní konstanty mohou měnit nulové i nenulové váhy, takže vzorec cvičného příkladu nelze použít ke zpětné rekonstrukci přesného receptu PubMed.

Větší hodnota TF/IDF znamená větší číselnou váhu podle zvoleného pravidla, nikoli zaručenou užitečnost slova pro předpověď požadované třídy. Velmi vzácná souřadnice může odrážet specifické téma, ale také náhodnou zvláštnost. To, že PubMed má 500 vybraných příznaků, nedokazuje, že každý z nich je lepší než libovolný binární příznak jiného datasetu.

Rozdíl je vidět při porovnání řádků. U hypotetického binárního vektoru `[0, 1, 1, 0]` se součet dva shoduje s počtem aktivních pozic. U váženého `[0, 0.2, 0.8, 0]` jsou aktivní pozice také dvě, součet je však jedna. Proto funkce počítá `x != 0`, místo aby používala součet jako počet slov. U PubMed se ukazují pozice i hodnoty: samotná maska aktivních souřadnic k obnovení číselného vektoru nestačí.

### Součet, eukleidovská norma a normalizace řádku

Součet nezáporných hodnot $s(x)=\sum_j x_j$ charakterizuje jejich celkové číselné měřítko. Eukleidovská norma je definována jako

```math
\lVert x\rVert_2 = \sqrt{\sum_j x_j^2}.
```

Počítá jinou veličinu, která zohledňuje, jak je váha rozložena mezi souřadnice. Lze ji chápat jako délku vektoru od počátku. Jde o číselnou délku reprezentace, nikoli o délku textu ani o velikost lékařského atributu.

Pro umělý vektor $x=(3,4,0)$ je součet sedm a norma pět. Dělení součtem dává $(3/7,4/7,0)$ se součtem jedna, ale normou $5/7$. Dělení normou dává $(0.6,0.8,0)$ s jednotkovou normou a součtem 1,4. Škálování na jednotkový součet a škálování na jednotkovou eukleidovskou délku jsou tedy různé operace; samotné slovo „normalizace“ neurčuje konkrétní algoritmus.

V binárním řádku s $k$ aktivními pozicemi se součet rovná $k$ a eukleidovská norma $\sqrt{k}$. Pro TF/IDF takové rovnosti s počtem aktivních příznaků neplatí. Dva řádky se stejným počtem nenulových souřadnic mohou mít různé součty i normy. Právě proto dodatečné statistiky PubMed poskytují informaci, která není obsažena v jediném průměru 50,1 aktivních pozic.

V uložených datech vylučují součty PubMed 1,272–2,901 a normy 0,201–1,291 tvrzení, že všechny řádky mají stejný součet nebo jednotkovou délku. Nedokazují absenci jakéhokoli historického zpracování: TF/IDF je již připravená reprezentace. Notebook pouze neprovádí žádnou další normalizaci. Při jejím zvažování je nutné uvést vzorec a zacházení s nulovými řádky, zvláště má-li se pravidlo použít i na CiteSeer.

Přeškálování kladným součtem nebo normou nemění nenulové pozice, mění však číselné hodnoty předávané modelu. Jde o možnou experimentální operaci, nikoli o automatickou opravu datasetu. Žádné rozhodnutí o ní se v tomto průvodci nečiní.

### 6.3 Korespondence kategorií a její meze

Planetoid ID 0 znamená Diabetes Mellitus, Experimental; ID 1 znamená Diabetes Mellitus Type 2; ID 2 znamená Diabetes Mellitus Type 1. Nejde o číselné pořadí původního vydání minus jedna. Notebook popisuje dva zdroje zdůvodnění: porovnání příznaků pro přechod od ID Planetoid k číslům vydání a malý vzorek PubMed MeSH pro význam těchto čísel.

Při porovnání na pět desetinných míst mělo 17687 vektorů jediného kandidáta, sedm několik a 2023 žádného. Nevysvětlené neshody se neproměňují v tvrzení o přesné korespondenci. Korespondence tříd se opírá o jednoznačné shody a kontrola MeSH pokrývá tři články na každé číslo vydání, nikoli všechny publikace. Tento průvodce používá zdokumentovanou korespondenci bez opakování dřívějšího zkoumání.

Počty tříd jsou 4103 Experimental, 7739 Type 2 a 7875 Type 1. Na obrázku 4 je Experimental asi poloviční oproti každé z ostatních tříd. Train má dvacet uzlů každé třídy, tedy po 33,3 %. Rovnoměrné trénovací přidělení a nestejné hodnoticí poměry jsou různé charakteristiky. Ani počet tříd, tři, ani vyváženost train neprokazují, že je úloha snazší než CiteSeer.

**MeSH**, Medical Subject Headings, je řízený, hierarchicky uspořádaný slovník lékařských předmětových hesel Národní lékařské knihovny USA. Používá se k indexování a vyhledávání biomedicínských publikací, včetně předmětových hesel záznamů MEDLINE/PubMed. Popisuje to [referenční stránka NLM o MeSH](https://www.nlm.nih.gov/mesh/meshhome.html).

Předmětové heslo záznamu publikace, kód původního vydání a číselný štítek Planetoid patří k různým úrovním popisu. Přítomnost anglického názvu v README vydání automaticky neurčuje pořadí číselných kódů. Pro PubMed je přijaté přiřazení Planetoid 0 → číslo vydání 1 → Experimental, 1 → 3 → Type 2, 2 → 2 → Type 1. Prosté odečtení jedničky by zaměnilo poslední dvě kategorie.

Štítek zde charakterizuje třídu publikace ve vybraném datasetu. Není to diagnóza pacienta a graf nepředstavuje síť pacientů. Historická kontrola MeSH zdůvodňuje čtení názvů na malém vzorku publikací; nenahrazuje úplný audit všech lékařských anotací.

Podobnost vektorů má také své meze. U binárních příznaků mohou mít různé články zcela shodné řádky; jeden vektor pak dává několik kandidátů. U reálných příznaků závisí výsledek porovnání také na číselné přesnosti. Zaokrouhlení na pět desetinných míst definuje pravidlo porovnání, nečiní však z řádků přesné kopie ve všech číslicích. Počty jednoznačných, nejednoznačných a chybějících kandidátů je proto třeba vést odděleně. Nevysvětleným 2023 případům se nepřisuzuje vymyšlený důvod typu „jde jistě o jinou normalizaci“.

### 6.4 Veřejné rozdělení

Train zabírá 0–59, validace 60–559, test 18717–19716: postupně 60, 500 a 1000 uzlů, bez překryvů. Zbývajících 18157 uzlů, 560–18716, leží mimo masky. Mimo ně tedy leží 92,1 % grafu a trénovací štítky nese jen asi 0,3 % uzlů. Všechny tři datasety mají dvacet štítků na třídu, takže menší počet tříd a mnohem větší graf zde dávají zvlášť malý podíl označených trénovacích uzlů.

Vnější uzly zůstávají součástí transduktivního grafu. Jejich příznaky a odkazy se účastní výpočtů, aniž by byly jejich štítky zahrnuty do optimalizace nebo hodnocení na veřejných maskách. Dostupnost všech štítků v `y` pro popis dat se drží odděleně od jejich povoleného použití při trénování.

Trénovací podíl je dán vzorcem $20C/N$, kde $C$ je počet tříd a $N$ počet uzlů. Pro Cora je to $140/2708\approx5.2\%$, pro CiteSeer $120/3327\approx3.6\%$, pro PubMed $60/19717\approx0.3\%$. Společné pravidlo „dvacet na třídu“ neznamená stejný celkový rozpočet štítků ani stejný podíl označených objektů. Srovnání pouze podle procenta je také neúplné: záleží i na absolutním počtu trénovacích příkladů.

Stejné velikosti validace a testu také pokrývají různé podíly grafu. Tisíc testovacích uzlů představuje asi 36,9 % Cora, 30,1 % CiteSeer a 5,1 % PubMed. Tato procenta nic neříkají o kvalitě modelu, pomáhají však číst rozdělení: test je vybraná množina hodnocených uzlů, nikoli celá část grafu, která zbyla po train. V PubMed leží většina uzlů mimo hodnoticí masky, přičemž si zachovává svou strukturní roli.

### 6.5 Příklady uzlů

Minimální indexy skupin jsou 0 v train, 60 ve validaci, 18717 v testu a 560 mimo masky. Jejich počty aktivních příznaků jsou 57, 48, 66 a 43 a stupně pět, 25, sedmnáct a jedna. Střední počet příznaků může jít ruku v ruce s různou lokální propojeností. Příklady ilustrují definice, neodhadují však korelace v celém datasetu.

Při stejném pravidle výběru lze porovnat význam výstupu obou datasetů. V CiteSeer se hodnoty zobrazených aktivních příznaků rovnají jedné, takže pozice téměř úplně popisují nenulovou část řádku. V PubMed je třeba pozice číst spolu s vahami. Řádek `first 8` znamená limit zobrazení, nikoli to, že příznaků je jen osm: uzel 0 v PubMed jich má 57.

Zobrazené stupně se vztahují k celému grafu, zatímco počet aktivních příznaků k řádku $X$. Jde o nezávislé charakteristiky: uzel s jedním odkazem může mít desítky aktivních souřadnic slovníku. Čtyři vybrané příklady nelze použít k odhadu vztahu mezi stupněm a informativností textu, pomáhají však naučit se tato čísla nezaměňovat.

### 6.6 Příklady odkazů

Prvních pět odkazů spojuje uzel 0 s jeho pěti sousedy, všemi uzly Type 2 mimo masky. Dvojice `{0, 1378}` je uložena ve sloupcích 0 a 6278 v opačných směrech. Tím se rozlišení mezi záznamem a odkazem propojuje s konkrétními pozicemi v tenzoru, aniž by se určoval směr původní citace nebo globální shoda tříd podél hran.

### 6.7 Struktura a souvislost

Medián stupně je dva, stejně jako u CiteSeer, průměr je však 4,50 a maximum 171 u uzlu 11450. Uzlů se stupněm jedna je 9094, tedy 46,1 %, a uzlů se stupněm nad deset 2328, tedy 11,8 %. Tato fakta vysvětlují, proč vyšší průměr neznamená, že typický článek má mnoho sousedů. Průměr zvyšuje poměrně značný podíl vysokých stupňů.

Lokální obrázek obsahuje uzel 0 a pět sousedů, s osmi odkazy mezi šesti uzly. Tři z nich spojují sousedy navzájem. Všichni sousedé leží mimo masky a jejich stupně jsou 20–36. Obrázek zahrnuje jen jejich odkazy uvnitř vybrané množiny, nikoli všechny jejich sousedy v celém grafu.

Všech 19717 uzlů patří do jedné komponenty; izolované uzly nejsou. Každá dvojice je spojena nějakou cestou, nikoli však nutně během jednoho nebo dvou kroků. Lokální GCN s pevným počtem vrstev má omezené receptivní pole: souvislost nečiní informaci každého trénovacího uzlu v mělké síti přímo dostupnou všude.

Slovník PubMed doplňuje společný souhrn. Následné kontroly porovnávají všechny tenzory tří datasetů s jejich původními kopiemi a kontrolují sady atributů. Uložený výstup potvrzuje, že všechny tři grafy byly zachovány. Řídké analytické objekty a obrázky načtená data nenahradily ani nenormalizovaly.

Při stejném mediánu dva nejsou CiteSeer a PubMed uspořádány stejně. V PubMed je podíl uzlů s právě jedním sousedem ještě větší, 46,1 % oproti 40,0 %, a současně je podíl stupňů nad deset podstatně vyšší, 11,8 % oproti 2,4 %. Větší průměrný stupeň tedy neznamená, že každý uzel má více sousedů. Odráží celé rozdělení, včetně poměrně početných velkých stupňů. Označit PubMed jen na základě těchto čísel za nejheterogennější podle všech možných kritérií by byl příliš silný závěr: ukázány jsou zde konkrétní charakteristiky chvostu, nikoli univerzální míra heterogenity.

Pravidlo obrázku je stejné jako u CiteSeer, výsledek je však jiný. V CiteSeer tvoří střed a jeho jediný soused celou samostatnou komponentu. V PubMed je šest vybraných uzlů jen malou částí souvislé sítě. Stupně sousedů 20–36 přesahují počet zobrazených čar: většina jejich sousedů do vybraného obrázku nepatří. To ilustruje rozdíl mezi celým grafem a indukovaným podgrafem vybraných uzlů.

Odkazy mezi sousedy středu v PubMed – 1378–1544, 1544–6092 a 7636–14442 – se přidávají k pěti odkazům se středem, takže čar je celkem osm. Pevné semínko rozložení dává reprodukovatelné umístění, poloha v rovině však není tematickou vzdáleností. Obrázek používá třídy pro barvu a indexy pro popisky; masky jsou popsány zvlášť. To, že všechny vybrané uzly mají jednu barvu, nečiní z obrázku hodnocení celého datasetu.

### Co kontroluje závěrečné porovnání tenzorů

Pro každý ze tří grafů byly po načtení uloženy kopie tenzorů `clone()`. Na konci se kontroluje sada atributů a poté shoda hodnot každého atributu s jeho původní kopií. To je silnější než kontrola pouhé shody velikostí: hodnoty by se mohly změnit při stejném tvaru. Pouhé přiřazení dalšího jména témuž tenzoru by pro takovou kontrolu nevytvořilo nezávislou kopii.

Úspěšná kontrola platí i pro Cora, ačkoli její podrobné charakteristiky se zde znovu nepočítají. Potvrzuje zachování načteného objektu, neaktualizuje však pevný literál Cora ve srovnávací tabulce. Zachování vstupu, správnost výpočtů a původ hodnot v tabulce jsou tři samostatné stránky kontroly.

## 7. Čtení srovnání tří datasetů

Sloupec Cora je literál `CORA_STAGE_01`, exportovaný z oddílu 10 etapy 01. Průměrný počet aktivních příznaků a průměrný stupeň jsou zaokrouhleny na jedno a dvě desetinná místa. CiteSeer a PubMed se počítají zde. Definice odkazů, stupňů, komponent a skupin jsou konzistentní, tabulka však není automatickou novou kontrolou etapy 01.

PubMed má zhruba sedmkrát více uzlů a osmkrát více odkazů než Cora. CiteSeer má více uzlů, ale méně odkazů a nižší průměrný stupeň. Dimenze příznaků dává jiné pořadí: CiteSeer má 3703 binárních sloupců, Cora 1433 binárních sloupců, PubMed 500 vážených sloupců. Větší slovník není totéž co hustší matice, delší dokument nebo více prediktivní informace.

Souvislost se výrazně liší: Cora má 78 komponent s 91,8 % uzlů v největší, CiteSeer 438 s 63,7 %, PubMed jednu. Mezi těmito načtenými grafy má jen CiteSeer patnáct uzlů bez příznaků a 48 izolovaných uzlů. Společné pravidlo dvaceti trénovacích štítků na třídu dává podíly 5,2 %, 3,6 % a 0,3 %, nikoli srovnatelná procenta všech uzlů.

Publikované počty hran je třeba číst s ohledem na jejich definice. Pro Cora se 5429 rovná 10858 surovým výskytům vyděleným dvěma. Odstranění 302 opakovaných orientovaných výskytů dává 10556 / 2 = 5278 různých odkazů. Takové číselné sladění neurčuje historický algoritmus použitý k sestavení tabulky v článku. Číslo CiteSeer 4732 a číslo PubMed 44338 se týkají citačních záznamů vydání, zatímco notebook počítá 4552 a 44324 různých neorientovaných odkazů.

### Tři různé významy slova „hustota“

Hustota matice příznaků počítá aktivní buňky mezi $N F$ možnými. Pro CiteSeer je asi 0,85 %, pro Cora 1,27 %, pro PubMed 10,02 %. Průměrný stupeň grafu se rovná $2L/N$, kde $L$ je počet různých neorientovaných odkazů. Ukazuje průměrný počet sousedů článku: postupně 2,74, 3,90 a 4,50. Velikost slovníku do tohoto vzorce nevstupuje.

Hustota jednoduchého neorientovaného grafu je podíl existujících odkazů mezi všemi možnými dvojicemi různých uzlů:

```math
\rho_G=\frac{L}{N(N-1)/2}=\frac{2L}{N(N-1)}.
```

Jde o další veličinu. Z uložených počtů uzlů a odkazů vychází přibližně 0,144 % pro Cora, 0,0823 % pro CiteSeer a 0,0228 % pro PubMed. Tato procenta jsou získána vzorcem ze souhrnů notebooků; notebooky je jako novou statistiku nevypisují. PubMed má více odkazů a vyšší průměrný stupeň, ale menší podíl všech možných dvojic, protože počet potenciálních dvojic roste s počtem uzlů kvadraticky.

Spojení „nejřidší dataset“ je proto bez určení objektu a metriky nejednoznačné. CiteSeer má z těchto tří nejřidší matici příznaků a nejnižší průměrný stupeň, zatímco PubMed má nižší hustotu podle podílu možných dvojic v grafu. K pochopení lokální agregace je užitečné rozdělení sousedů, pro ukládání skutečný počet záznamů, pro srovnání s úplným grafem $\rho_G$. Žádná jednotlivá míra nenahrazuje všechny ostatní.

### Štítky, rozdělení tříd a přesnost

PubMed má méně tříd, ale jen 60 trénovacích uzlů místo 120 nebo 140. Větší množství neoznačené grafové informace může poskytovat příležitosti pro vytváření reprezentací, není však totéž co větší počet trénovacích odpovědí. Počet tříd, celkovou velikost grafu a podíl train je proto třeba posuzovat společně, aniž by se z nich automaticky odvozovala obtížnost úlohy.

Rozdělení tříd v train je vyvážené podle počtů, v ostatních skupinách nikoli. Celková přesnost váží správné odpovědi skutečným počtem hodnocených uzlů, takže výsledek na početné třídě se v celkovém čísle projeví silněji než stejný procentní posun na vzácné třídě. Jde o význam metriky, nikoli o důkaz konkrétního zkreslení modelu.

Četnosti tříd také vysvětlují omezení konstantní odpovědi. V Cora tvoří Neural Networks 31,9 % testu, v CiteSeer DB 23,1 %, v PubMed Type 2 41,3 %. Tyto podíly popisují odpovědi, které by vždy vracely příslušnou třídu. Nejsou zaručenou dolní mezí pro natrénovaný model a neopravňují volit předpověď ani hyperparametry podle testovacích štítků. V PubMed se největší celková třída, Type 1, a největší testovací třída, Type 2, liší, takže výběr třídy podle celého grafu a podle testu jsou různé postupy.

### Co poskytuje společné schéma souhrnu

Slovníky výsledků uchovávají stejná smysluplná pole: velikosti grafu a příznaků, binárnost, průměrný počet aktivních pozic a nulové řádky, počet tříd, čtyři velikosti skupin, počty train na třídu, stupně a souvislost. Řádek tabulky tedy porovnává jednu definovanou veličinu, nikoli povrchně podobná čísla z různých výpočtů. Samostatně označený původ Cora upozorňuje na pevný snímek a zaokrouhlení dvou průměrů.

Shodné verze knihoven v uložených bězích snižují jeden z rozdílů mezi prostředími, nedokazují však, že jsou libovolná dvě spuštění totožná. V samotné tabulce se Cora automaticky nepřepočítává. Zdroj hodnot, pravidlo měření a přesnost prezentace jsou pro čtenáře důležité i tehdy, když se verze softwaru shodují.

## 8. Co rozdíly znamenají pro grafový model

Dimenze příznaků určuje vstupní šířku první naučené transformace. Hodnoty a měřítka řádků určují její číselný vstup. Binární přítomnost a váhy TF/IDF proto vyžadují různou interpretaci, samy o sobě však neurčují, zda a jak normalizovat. Počet tříd a podíly štítků charakterizují cílové rozdělení a dostupný trénovací signál, nikoli jen velikost grafu.

Grafový operátor má jiný problém s ukládáním. Hustá matice PubMed `float32` by obsahovala 19717 na druhou buněk, asi 1,6 GB v desítkových jednotkách. Dvouřádkový tenzor indexů `int64` s 88648 sloupci zabírá asi 1,4 MB samotných indexů. Řídký vážený operátor potřebuje také hodnoty a pomocné indexy, nikoli však ukládání všech chybějících odkazů. Řídkost grafu a řídkost příznaků jsou příbuzné myšlenky ukládání, uplatněné na různé matice.

Pro kontext: běžná varianta GCN používá operátor

```math
\widetilde{D}^{-1/2}(A + I)\widetilde{D}^{-1/2},
```

kde $\widetilde{D}$ obsahuje stupně po přidání vlastních spojení. Agreguje reprezentace příznaků s vahami závislými na stupních; obecně nejde o obyčejný aritmetický průměr. Notebook tento operátor nesestavuje ani nepoužívá. Surové smyčky je třeba odlišovat od vlastních spojení zaváděných modelem.

Zcela nulový řádek nedává žádný vlastní počáteční signál příznaků, propojený uzel však může získat nenulovou reprezentaci od svých sousedů; význam mohou mít i členy bias. Uzel ovlivňuje normalizaci svou propojeností, takže jeho přítomnost není rovnocenná jeho odstranění. Izolovaný uzel s nenulovými příznaky má naopak informaci o atributech i bez sousedů. Žádné z těchto pozorování neurčuje znaménko ani velikost změny přesnosti.

Studie zjišťuje, jaké informace má model k dispozici, a podmínky korektního srovnání. Nezjišťuje přínos grafu, pořadí přesnosti, globální homofilii ani politiku experimentální normalizace. Komponenty popisují možné cesty lokálního šíření, sdílené naučené parametry však umožňují získat předpovědi i v samostatných komponentách.

### Dimenze příznaků a paměť

Zobrazuje-li lineární transformace $F$ vstupních příznaků na $H$ nových, má její matice vah tvar $F\times H$ a součin $XW$ tvar $N\times H$. Pro CiteSeer je první rozměr 3703, pro PubMed 500. To vysvětluje vazbu mezi slovníkem a počtem parametrů takové transformace, neurčuje to však zvolenou architekturu. Počet výstupních kategorií je samostatný rozměr: šest nebo tři. Sdílené váhy znamenají stejné parametry pro různé uzly v rámci modelu; neplyne z toho použití jedné a téže natrénované matice na různé slovníky datasetů.

Husté příznaky PubMed obsahují $19717\times500=9858500$ buněk, zatímco hustá matice sousednosti by obsahovala $19717^2=388760089$. Ve `float32` je to postupně asi 39,4 MB a 1,56 GB užitečných dat. Malý slovník tedy problém čtvercové matice odkazů neodstraňuje. Existující `edge_index` vyžaduje $2\times88648\times8=1418368$ bajtů celočíselných indexů. Srovnání se týká užitečného objemu tenzorů; vážený řídký operátor by potřeboval také hodnoty a skutečný proces další paměť.

Tyto veličiny vysvětlují motivaci řídkého ukládání odkazů. Nejsou měřením špičkové spotřeby paměti při trénování, kde se mohou objevit mezilehlé reprezentace, gradienty a stavy optimalizátoru. V notebooku se matice sousednosti pro komponenty sestavuje řídce a žádná úplná hustá matice PubMed se nealokuje.

### Homofilie a meze strukturního usuzování

Homofilie v kontextu štítků znamená sklon propojených uzlů patřit do stejné kategorie. Jednoduchou charakteristikou je podíl odkazů se shodnými štítky na obou koncích. Smysluplné počítání vyžaduje definovat množinu odkazů a pravidla pro zacházení s neznámými štítky: zástupnou nulu CiteSeer nelze považovat za prokázanou kategorii AI. Samotný počet komponent a průměrný stupeň takové počítání nenahrazují.

Graf může být souvislý a propojovat mnoho různých tříd; roztříštěný graf může mít jednobarevné lokální komponenty. Žádný z těchto obrazů sám o sobě neurčuje kvalitu modelu. Souvislost určuje, zda cesty existují, hloubka lokálního operátoru dosažitelnou vzdálenost, příznaky obsah šířených reprezentací a naučené váhy jejich transformaci. Je užitečné vztahovat rozdíly mezi datasety k těmto samostatným mechanismům a zachovávat hranici mezi popisem dat a experimentálním výsledkem.

## Zdroje

[Původní Planetoid](https://github.com/kimiyoung/planetoid), [referenční zavaděč GCN](https://github.com/tkipf/gcn/blob/master/gcn/utils.py) a [čtečka PyG](https://github.com/pyg-team/pytorch_geometric/blob/2.8.0/torch_geometric/io/planetoid.py) vysvětlují formát a převody. [Aktuální dokumentace PyG Planetoid](https://pytorch-geometric.readthedocs.io/en/latest/generated/torch_geometric.datasets.Planetoid.html) popisuje veřejné rozhraní; její verze se může od uloženého běhu lišit.

Původní výběry jsou k dispozici v archivech LINQS [CiteSeer](https://linqs-data.soe.ucsc.edu/public/lbc/citeseer.tgz) a [Pubmed-Diabetes](https://linqs-data.soe.ucsc.edu/public/Pubmed-Diabetes.tgz). Notebook cituje Sen et al., *Collective Classification in Network Data* (2008), a Namata et al., *Query-driven Active Surveying for Collective Classification* (2012), kvůli kontextu a přípravě. Šíření v GCN popisují Kipf a Welling, [Semi-Supervised Classification with Graph Convolutional Networks](https://arxiv.org/abs/1609.02907), ICLR 2017.
