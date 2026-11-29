# Příloha AB. Jak funguje GCN na výukovém grafu etapy 03

[English](AB_gcn_on_example.md) | [Русский](AB_gcn_on_example.ru.md) | [Čeština](AB_gcn_on_example.cs.md)

[Obsah](README.cs.md) | [01. Mapa kurzu](01_linear_algebra.cs.md) | [04. Vrstva GCN jako předávání zpráv](04_message_passing.cs.md) | [AA. Historie GCN](AA_gcn_history.cs.md)

## Proč tato příloha

Části 01–08 vysvětlují GCN obecnými vzorci. Zde je tatáž vrstva rozebrána krok za krokem na malém grafu z notebooku etapy 03, s konkrétními čísly v každé matici a každém vektoru. Všechny hodnoty jsou převzaty z notebooku `03_gcn_layer_check.ipynb` nebo přepočítány z jeho vstupů; lze je ověřit ručně na kalkulačce.

Vrstva etapy 03 je popsána dvěma vzorci:

```math
\text{Vzorec 1:}\quad S=\widetilde D^{-1/2}(A+I) \widetilde D^{-1/2},
```

```math
\text{Vzorec 2:}\quad Z=S (XW)+b .
```

První se sestavuje jen z grafu, druhý je samotná vrstva. V článku Kipfa a Wellinga jsou zapsány jedním pravidlem $H^{(l+1)}=\sigma(\hat AH^{(l)}W^{(l)})$, kde $\hat A$ je naše $S$ a $\sigma$ je ReLU.

## 1. Schéma vrstvy

```mermaid
graph TD
  E["edge_index<br/>graf: dvojice zdroj → příjemce"] --> C["canonical_edge_index<br/>kontrola kontraktu, bez smyček"]
  C --> N["normalized_adjacency<br/>A + I, stupně, normalizace"]
  N --> S["S<br/>řídká COO, netrénuje se"]
  X["X<br/>příznaky uzlů, N × F_in"] --> XW["X @ W<br/>W – trénovatelný parametr"]
  XW --> H["H = XW<br/>N × F_out, bez grafu"]
  S --> M["torch.sparse.mm(S, H)<br/>agregace: uzel + sousedé"]
  H --> M
  M --> B["+ b<br/>bias po agregaci"]
  B --> Z["Z<br/>výstup vrstvy, N × F_out"]
  Z -.-> R["ReLU – mimo vrstvu"]
  classDef f1 fill:#E1F5EE,stroke:#0F6E56,color:#085041
  classDef f2 fill:#EEEDFE,stroke:#534AB7,color:#3C3489
  class E,C,N,S f1
  class X,XW,H,M,B,Z f2
```

| Větev | Vzorec | Co dělá | Trénuje se? | Kontroly etapy 03 |
|---|---|---|---|---|
| levá (graf) | 1 | převádí seznam hran na matici vah $S$ | ne, počítá se jednou | C1, C7, C10 |
| pravá (příznaky a vrstva) | 2 | transformuje příznaky a mísí je po grafu | ano: $W$ a $b$ | C2, C3, C4, C5, C6, C8 |

## 2. Výukový graf C1

```mermaid
graph LR
  n0((0)) --- n1((1))
  n1 --- n2((2))
  n1 --- n3((3))
  n4((4))
```

Pět uzlů, tři hrany: $(0,1)$, $(1,2)$, $(1,3)$. Graf je zvolen tak, aby obsahoval tři různé situace: střed, listy a izolovaný uzel.

| Uzel | Role | Sousedé | Stupeň $d$ | Stupeň se smyčkou $\widetilde d=d+1$ |
|---|---|---|---|---|
| 0 | list | 1 | 1 | 2 |
| 1 | střed | 0, 2, 3 | 3 | 4 |
| 2 | list | 1 | 1 | 2 |
| 3 | list | 1 | 1 | 2 |
| 4 | izolovaný | – | 0 | 1 |

| Parametr | Hodnota |
|---|---|
| uzlů $N$ | 5 |
| neorientovaných hran | 3 |
| sloupců `edge_index` | 6 (každá hrana v obou směrech) |
| komponent souvislosti | 2: $\{0,1,2,3\}$ a $\{4\}$ |
| vstupních příznaků $F_{\mathrm{in}}$ | 3 |
| výstupních příznaků $F_{\mathrm{out}}$ | 2 |

`edge_index` – takto se graf předává kódu:

```
[[0, 1, 1, 2, 1, 3],   # zdroj
 [1, 0, 2, 1, 3, 1]]   # příjemce
```

Sloupec $(u,v)$ znamená „zpráva od $u$ k $v$“ a odpovídá prvku $A_{vu}$: řádek je příjemce, sloupec je zdroj.

## 3. Matice grafu (vzorec 1 krok za krokem)

### 3.1 Matice sousednosti $A$

$A_{vu}=1$, jsou-li uzly spojeny:

```math
A=\begin{pmatrix}0&1&0&0&0\\1&0&1&1&0\\0&1&0&0&0\\0&1&0&0&0\\0&0&0&0&0\end{pmatrix}.
```

Matice je symetrická (graf je neorientovaný), diagonála je nulová (smyčky nejsou), řádek izolovaného uzlu 4 je celý nulový. Součet řádku je stupeň uzlu.

### 3.2 Matice stupňů $D$

```math
D=\mathrm{diag}(1, 3, 1, 1, 0).
```

Uzel 4 má stupeň 0, proto pro něj $D^{-1/2}$ není definována ($1/\sqrt0$). To je jeden z důvodů, proč GCN nejprve přidává smyčky.

### 3.3 Přidáváme smyčky: $\widetilde A=A+I$

```math
\widetilde A=\begin{pmatrix}1&1&0&0&0\\1&1&1&1&0\\0&1&1&0&0\\0&1&0&1&0\\0&0&0&0&1\end{pmatrix},\qquad\widetilde D=\mathrm{diag}(2, 4, 2, 2, 1).
```

Nyní do agregace každého uzlu vstupuje i jeho vlastní řádek a izolovaný uzel má stupeň 1.

### 3.4 Normovací činitel $\widetilde D^{-1/2}$

```math
\widetilde D^{-1/2}=\mathrm{diag}\!\left(\tfrac1{\sqrt2},\ \tfrac12,\ \tfrac1{\sqrt2},\ \tfrac1{\sqrt2},\ 1\right)\approx\mathrm{diag}(0{,}7071;\ 0{,}5;\ 0{,}7071;\ 0{,}7071;\ 1).
```

### 3.5 Výsledek: matice $S$

Každý nenulový prvek $\widetilde A$ se dělí odmocninou ze součinu stupňů obou koncových uzlů: $S_{vu}=\widetilde A_{vu}/\sqrt{\widetilde d_v\widetilde d_u}$.

```math
S=\begin{pmatrix}\tfrac12&\tfrac1{\sqrt8}&0&0&0\\\tfrac1{\sqrt8}&\tfrac14&\tfrac1{\sqrt8}&\tfrac1{\sqrt8}&0\\0&\tfrac1{\sqrt8}&\tfrac12&0&0\\0&\tfrac1{\sqrt8}&0&\tfrac12&0\\0&0&0&0&1\end{pmatrix}\approx\begin{pmatrix}0{,}5000&0{,}3536&0&0&0\\0{,}3536&0{,}2500&0{,}3536&0{,}3536&0\\0&0{,}3536&0{,}5000&0&0\\0&0{,}3536&0&0{,}5000&0\\0&0&0&0&1{,}0000\end{pmatrix}.
```

| Prvek | Výpočet | Hodnota | Význam |
|---|---|---|---|
| $S_{00}=S_{22}=S_{33}$ | $1/\sqrt{2\cdot2}$ | 0,5 | váha vlastního řádku listu |
| $S_{11}$ | $1/\sqrt{4\cdot4}$ | 0,25 | váha vlastního řádku středu |
| $S_{10}=S_{01}$ atd. | $1/\sqrt{2\cdot4}$ | 0,3536 | spojení střed – list |
| $S_{44}$ | $1/\sqrt{1\cdot1}$ | 1 | izolovaný uzel: jen vlastní řádek |

Nenulových prvků je 11 z 25: 6 pro tři hrany (po dvou směrech) a 5 smyček. Součty řádků: $0{,}854;\ 1{,}311;\ 0{,}854;\ 0{,}854;\ 1$ – **to není průměr**, u středu je součet větší než 1, u listů menší.

## 4. Vstupy vrstvy (konkrétní hodnoty z notebooku)

Matice příznaků, jeden řádek na uzel:

```math
X=\begin{pmatrix}-1{,}13&-0{,}01&-1{,}40\\1{,}44&-0{,}11&-0{,}84\\0{,}78&-0{,}55&1{,}24\\-0{,}14&2{,}25&1{,}81\\0{,}36&0{,}12&-0{,}33\end{pmatrix}\quad(5\times3).
```

Matice vah a bias:

```math
W=\begin{pmatrix}1{,}24&-1{,}23\\-0{,}49&0{,}13\\-0{,}07&1{,}04\end{pmatrix}\quad(3\times2),\qquad b=(-0{,}53;\ 0{,}62).
```

Ve skutečném modelu je $X$ například 1433 slovních příznaků článku Cory a $W$ a $b$ se získají trénováním. Zde jsou všechna čísla náhodná (seed 1729), zaokrouhlená na dvě desetinná místa a stejná ve všech kontrolách.

### 4.1 Proč 3 vstupní a 2 výstupní příznaky

Rozměry v etapě 03 byly zvoleny kvůli pohodlnému ověřování a s Corou nesouvisejí. Jsou **různé**, aby chyba transpozice byla vidět ihned: při $F_{\mathrm{in}}=F_{\mathrm{out}}$ by matice $W$ a $W^\top$ měly stejný tvar a záměna jedné za druhou by nevyvolala chybu rozměrů. To je důležité, protože PyG ukládá váhy v transponovaném tvaru (`lin.weight` rozměru $F_{\mathrm{out}}\times F_{\mathrm{in}}$). Jsou **malé**, aby bylo možné každý řádek přepočítat ručně. Výstupů je **méně** než vstupů, stejně jako v první vrstvě skutečného modelu.

### 4.2 Jak se rozměry volí ve skutečném modelu

| Vrstva | $F_{\mathrm{in}}$ | $F_{\mathrm{out}}$ | Odkud se bere |
|---|---|---|---|
| 1 | 1433 | 16 | vstup – počet příznaků datové sady (slov slovníku Cory); výstup – šířka skryté vrstvy, hyperparametr (u Kipfa a Wellinga 16) |
| 2 | 16 | 7 | vstup – výstup první vrstvy; výstup – počet tříd Cory |

- $F_{\mathrm{in}}$ první vrstvy určují **data**;
- $F_{\mathrm{out}}$ poslední vrstvy určuje **úloha** – počet tříd;
- šířka skryté vrstvy je **volbou výzkumníka**, ladí se na validační množině.

Pro CiteSeer dává totéž schéma $3703\to16\to6$, pro PubMed $500\to16\to3$.

## 5. Výpočet vrstvy (vzorec 2 krok za krokem)

### Krok 1. Každý uzel sám za sebe: $H=XW$

Graf se zatím neúčastní. Každý řádek $X$ (3 čísla) se mění v řádek $H$ (2 čísla) podle téhož pravidla $W$. Pro uzel 0:

```math
h_{0,1}=-1{,}13\cdot1{,}24+(-0{,}01)(-0{,}49)+(-1{,}40)(-0{,}07)=-1{,}2983,
```
```math
h_{0,2}=-1{,}13\cdot(-1{,}23)+(-0{,}01)\cdot0{,}13+(-1{,}40)\cdot1{,}04=-0{,}0674.
```

| Uzel | $h_{u,1}$ | $h_{u,2}$ |
|---|---|---|
| 0 | −1,2983 | −0,0674 |
| 1 | 1,8983 | −2,6591 |
| 2 | 1,1499 | 0,2587 |
| 3 | −1,4028 | 2,3471 |
| 4 | 0,4107 | −0,7704 |

**Smysl kroku.** $W$ převádí popis každého uzlu z prostoru 3 vstupních příznaků do prostoru 2 výstupních. Táž matice se aplikuje na všechny uzly – to je sdílení vah (část 03).

### Krok 2. Recept mísení z $S$

Řádek $v$ matice $S$ je recept: s jakými vahami uzel $v$ bere svůj řádek a řádky sousedů.

| Uzel | Recept $z_v=\sum_uS_{vu}h_u$ |
|---|---|
| 0 | $z_0=\tfrac12h_0+\tfrac1{\sqrt8}h_1$ |
| 1 | $z_1=\tfrac14h_1+\tfrac1{\sqrt8}(h_0+h_2+h_3)$ |
| 2 | $z_2=\tfrac12h_2+\tfrac1{\sqrt8}h_1$ |
| 3 | $z_3=\tfrac12h_3+\tfrac1{\sqrt8}h_1$ |
| 4 | $z_4=h_4$ |

**Smysl kroku.** Nová reprezentace uzlu je vážený součet jeho vlastního řádku a řádků sousedů. Váha spojení klesá s rostoucím stupněm každého z jeho koncových uzlů: střed je spojen se třemi listy, proto od něj každý list dostává váhu $0{,}354$, nikoli $0{,}5$ jako při obyčejném průměru. Izolovaný uzel má jen smyčku a jeho řádek se nemění.

### Krok 3. Agregace: $SH$

Dosadíme čísla. Uzel 0:

```math
z_{0,1}=0{,}5\cdot(-1{,}2983)+0{,}3536\cdot1{,}8983=-0{,}6492+0{,}6712=0{,}0220,
```
```math
z_{0,2}=0{,}5\cdot(-0{,}0674)+0{,}3536\cdot(-2{,}6591)=-0{,}0337-0{,}9401=-0{,}9738.
```

Uzel 1 (střed):

```math
z_1=0{,}25\cdot(1{,}8983; -2{,}6591)+0{,}3536\cdot\big[(-1{,}2983; -0{,}0674)+(1{,}1499; 0{,}2587)+(-1{,}4028; 2{,}3471)\big]=(-0{,}0739;\ 0{,}2327).
```

Úplný výsledek bez biasu:

| Uzel | $(SH)_{v,1}$ | $(SH)_{v,2}$ | Komentář |
|---|---|---|---|
| 0 | 0,0220 | −0,9738 | vlastní −1,30 téměř vyrušeno příspěvkem středu +0,67 |
| 1 | −0,0739 | 0,2327 | střed smísil čtyři řádky |
| 2 | 1,2461 | −0,8108 | |
| 3 | −0,0302 | 0,2334 | |
| 4 | 0,4107 | −0,7704 | nezměnil se: $z_4=h_4$ |

**Jak se to počítá v kódu.** Agregaci provádí `torch.sparse.mm(S, H)`. **mm** je zkratka *matrix multiplication*, součin dvou matic; `torch.sparse.mm` násobí řídkou matici hustou. Výsledek se matematicky rovná obyčejnému $SH$, ale počítá se jinak: $S$ je uložena ve formátu COO (jen 11 nenulových záznamů z 25) a každý záznam $S_{vu}$ přičte k řádku $v$ výsledku řádek $H_u$ vynásobený $S_{vu}$. Nuly se nezpracovávají, proto je cena řádově $\mathrm{nnz}(S)\cdot F$ místo $N^2F$ (pro Coru 13 264 záznamů místo 7,3 mil. buněk). Matice $S$ je přitom pevná a netrénuje se. Hustý součin $XW$ v kroku 1 se provádí obyčejným operátorem `X @ W`.

### Krok 4. Bias: $Z=SH+b$

Ke všem řádkům se přičte totéž $b=(-0{,}53; 0{,}62)$:

| Uzel | $Z_{v,1}$ | $Z_{v,2}$ |
|---|---|---|
| 0 | −0,5080 | −0,3538 |
| 1 | −0,6039 | 0,8527 |
| 2 | 0,7161 | −0,1908 |
| 3 | −0,5602 | 0,8534 |
| 4 | −0,1193 | −0,1504 |

Bias se přičítá **po** agregaci. Kdybychom jej přičetli k $H$ před násobením maticí $S$, vynásobil by se součty řádků $S$: střed by dostal $1{,}311 b$, listy $0{,}854 b$.

### Krok 5. Nelinearita (mimo vrstvu): $\mathrm{ReLU}(Z)$

Záporné hodnoty se nahradí nulami:

| Uzel | 1 | 2 |
|---|---|---|
| 0 | 0 | 0 |
| 1 | 0 | 0,8527 |
| 2 | 0,7161 | 0 |
| 3 | 0 | 0,8534 |
| 4 | 0 | 0 |

V etapě 03 není ReLU součástí ověřované vrstvy: všechna srovnání se provádějí pro lineární výstup $Z$.

## 6. Co je na tomto příkladu vidět

1. **Izolovaný uzel se chová jako obyčejná neuronová síť.** $z_4=h_4+b=X_4W+b$: bez sousedů je vrstva GCN lineární vrstvou (kontrola C5).
2. **Graf mísí jen spojené uzly.** Změna příznaků uzlů 0–3 nemění řádek uzlu 4 (kontrola C6).
3. **Nejsilněji se mísí střed.** Do jeho řádku vstupují čtyři vektory, do řádku listu dva.
4. **Váhy závisejí na stupních obou koncových uzlů.** Spojení střed – list váží $1/\sqrt8$ v obou směrech; smyčka středu $1/4$, smyčka listu $1/2$.
5. **Na číslování nezáleží.** Přečíslujeme-li uzly, řádky $Z$ se jen přeskupí (kontrola C8).

## 7. Co dá druhá vrstva

Dvouvrstvý model Kipfa a Wellinga tvoří kroky 1–5 zopakované dvakrát s touž $S$:

```math
Z=\mathrm{softmax}\!\left(S \mathrm{ReLU}(S XW^{(0)}) W^{(1)}\right).
```

Bez ohledu na váhy a ReLU dávají dvě vrstvy $S^2$:

```math
S^2\approx\begin{pmatrix}0{,}375&0{,}265&0{,}125&0{,}125&0\\0{,}265&0{,}438&0{,}265&0{,}265&0\\0{,}125&0{,}265&0{,}375&0{,}125&0\\0{,}125&0{,}265&0{,}125&0{,}375&0\\0&0&0&0&1\end{pmatrix}.
```

V $S$ byl prvek $(0,2)$ nulový, v $S^2$ je roven $0{,}125$: po dvou vrstvách se příznaky listů dostávají do výstupů ostatních listů přes střed. Výstup izolovaného uzlu stále závisí jen na jeho vlastním řádku. To je receptivní pole – dvě vrstvy pokrývají sousedy ve vzdálenosti až dvou kroků (část 04).

## 8. Co přesně se agreguje

### 8.1 Příznaky sousedů, nikoli jejich štítky

Při agregaci dostává uzel **příznaky** sousedů, nikoli jejich **štítky**. V Coře jsou příznaky článku 1433 nul a jedniček (zda se slovo slovníku v článku vyskytuje), štítek je jedno ze 7 témat. V dopředném průchodu GCN se štítky vůbec nepoužívají: model neví, ke kterému tématu je soused přiřazen. Štítky označených uzlů se účastní jen ztrátové funkce při trénování (oddíl 9, část 07). Tím se GCN liší od šíření štítků, kde se po grafu rozlévají právě štítky (příloha AA, oddíl 2.1).

### 8.2 $SX$ – vážená sada příznaků okolí

Díky asociativitě $S(XW)=(SX)W$, proto lze vrstvu číst ve dvou krocích:

1. $SX$ – agregace původních příznaků:
   ```math
   (SX)_v=\frac{1}{\widetilde d_v}X_v+\sum_{u\in\mathcal N(v)}\frac{1}{\sqrt{\widetilde d_v\widetilde d_u}}X_u ;
   ```
2. násobení maticí $W$ – převod agregovaných příznaků na výstupní.

Pro Coru je řádek $(SX)_v$ tvořen slovy samotného článku plus slovy článků, které cituje a které citují jej, každý s vahou z $S$. Má-li článek málo slov nebo jsou nejednoznačná, slova sousedů popis doplňují.

V kódu je pořadí opačné, $S(XW)$: po grafu se předává $F_{\mathrm{out}}$ sloupců místo $F_{\mathrm{in}}$ a výsledek je stejný. Na vstupech etapy 03:

```math
SX\approx\begin{pmatrix}-0{,}0559&-0{,}0439&-0{,}9970\\0{,}1868&0{,}5700&0{,}3734\\0{,}8991&-0{,}3139&0{,}3230\\0{,}4391&1{,}0861&0{,}6080\\0{,}3600&0{,}1200&-0{,}3300\end{pmatrix},
```

a $(SX)W$ dává tutéž tabulku jako krok 3 oddílu 5.

### 8.3 Ilustrace na binárních příznacích

Vstupy etapy 03 jsou náhodné, proto je smysl agregace lépe vidět na smyšleném příkladu ve stylu Cory. Nechť má graf C1 tři slovní příznaky: „síť“, „učení“, „protein“ (je to ilustrace, nikoli data notebooku).

| Uzel | „síť“ | „učení“ | „protein“ |
|---|---|---|---|
| 0 | 1 | 0 | 0 |
| 1 | 1 | 1 | 0 |
| 2 | 0 | 1 | 0 |
| 3 | 1 | 1 | 0 |
| 4 | 0 | 0 | 1 |

Po agregaci $SX$:

| Uzel | „síť“ | „učení“ | „protein“ |
|---|---|---|---|
| 0 | 0,854 | 0,354 | 0 |
| 1 | 0,957 | 0,957 | 0 |
| 2 | 0,354 | 0,854 | 0 |
| 3 | 0,854 | 0,854 | 0 |
| 4 | 0 | 0 | 1 |

Článek 0 slovo „učení“ neobsahuje, ale po agregaci je dostane s vahou $0{,}354$ – od středu 1. Článek 2 obdobně dostane slovo „síť“. Izolovaný uzel 4 zůstává se svým slovem „protein“: nemá sousedy, kteří by mohli něco přidat.

### 8.4 Vlastnosti vah agregace

- **Pevně dány grafem.** $S_{vu}$ závisí jen na stupních uzlů, ne na obsahu článků, a netrénuje se. Soused „z jiného tématu“ dostane stejnou váhu jako soused „ze stejného tématu“ se stejným stupněm. Počítat váhy podle obsahu umí mechanismus pozornosti GAT (část 08, oddíl 7).
- **Stejné pro všechny příznaky.** Soused vstupuje do součtu celým řádkem s jedním koeficientem.
- **Užitečné při homofilii.** V Coře spojuje asi 81 % hran články téže třídy (část 07, oddíl 2), proto slova sousedů obvykle patří k témuž tématu. Při nízké homofilii agregace spíše mísí příznaky různých tříd (část 08, oddíl 2).
- **Ve druhé vrstvě se agregují skryté příznaky.** Na vstup druhé vrstvy už nepřicházejí slova, ale 16 příznaků první vrstvy, které po natrénování kódují podobnost článku s tématy. Přes dvě vrstvy závisí výstup článku na jeho okolí o poloměru dvou kroků (oddíl 7).

## 9. Odkud se berou hodnoty $W$

**V etapě 03** jsou hodnoty $W$ a $b$ náhodné (seed 1729, zaokrouhlení na dvě desetinná místa). K ověření správnosti vzorce smysluplné váhy potřeba nejsou – důležité je jen, aby všechny reference dostaly stejná čísla.

**Ve skutečném modelu** jsou $W$ a $b$ trénovatelné parametry vrstvy. Začínají náhodnými hodnotami a pak se při trénování nastavují tak, aby se předpovědi na označených uzlech shodovaly s jejich štítky. Pro fungování GCN jsou důležité tři důsledky:

- **trénují se jen $W$ a $b$.** Matice $S$ je dána grafem a nemění se; graf určuje, *čí* příznaky se mísí, a natrénované váhy, *jak* se transformují;
- **jedna $W$ pro všechny uzly.** Po natrénování se aplikuje na každý článek, proto model dává předpověď pro všech 2708 uzlů Cory, a ne jen pro 140 označených;
- **sousedé ovlivňují i trénování.** Výstup označeného uzlu obsahuje příznaky jeho sousedů (oddíl 8.2), proto se příznaky neoznačených článků také podílejí na nastavení $W$.

Jak je uspořádáno trénování – ztrátová funkce, gradienty, optimalizátor, regularizace – je rozebráno v části 07.

## 10. Souvislost s notebookem a průvodcem

| Co je v příloze | Kde v notebooku etapy 03 | Kde v průvodci |
|---|---|---|
| graf C1, `edge_index`, $X$, $W$, $b$ | oddíl 4 | část 02 |
| $\widetilde A$, $\widetilde d$, $S$, součty řádků | kontrola C1 | části 02, 04 |
| ručně spočtený řádek $z_1$ a $z_4=h_4$ | kontrola C1 | část 04, oddíl 3 |
| úplné $Z$ bez biasu a s biasem | kontrola C2 | část 03 |
| ReLU mimo vrstvu | buňka po C2 | část 03, oddíl 5 |
| $SX$ jako agregace příznaků | – | část 04, oddíl 2 |
| odvození vzorce 1 ze spektrální konvoluce | – | část 06 |

## Otázky k samostatnému ověření

1. Kolik sloupců bude mít `edge_index`, přidáme-li hranu $(3,4)$?
2. Jak se změní $\widetilde d$ a $S_{33}$, $S_{44}$ po přidání hrany $(3,4)$?
3. Proč je $S_{11}=1/4$, ale $S_{00}=1/2$?
4. Čemu se rovná řádek $z_4$ při libovolných příznacích ostatních uzlů?
5. Spočítejte ručně $z_{2,1}$ podle receptu z kroku 2.
6. Proč je výsledek kroku 3 pro uzel 0 v prvním sloupci téměř nulový?
7. Co se změní v $Z$, prohodíme-li čísla uzlů 0 a 2?
8. Po kolika vrstvách se příznaky uzlu 0 dostanou do výstupu uzlu 3?
9. Používají se v dopředném průchodu GCN štítky sousedů?
10. Jaké slovo dostane článek 2 v příkladu z oddílu 8.3 a s jakou vahou?
11. Které veličiny ve vrstvě GCN se trénují a které jsou dány grafem?

## Odpovědi

1. 8: k šesti sloupcům přibudou $(3,4)$ a $(4,3)$.
2. $\widetilde d=[2,4,2,3,2]$; $S_{33}=1/3$, $S_{44}=1/2$, nové prvky $S_{34}=S_{43}=1/\sqrt6\approx0{,}408$; změní se také $S_{13}=S_{31}=1/\sqrt{4\cdot3}\approx0{,}289$.
3. $S_{vv}=1/\widetilde d_v$: střed má $\widetilde d=4$, list $\widetilde d=2$.
4. $z_4=h_4+b=X_4W+b$: izolovaný uzel nemá sousedy.
5. $0{,}5\cdot1{,}1499+0{,}3536\cdot1{,}8983=0{,}5750+0{,}6712\approx1{,}2461$.
6. Vlastní příspěvek $0{,}5\cdot(-1{,}2983)=-0{,}649$ a příspěvek středu $0{,}3536\cdot1{,}8983=+0{,}671$ se téměř vyrovnaly.
7. Řádky 0 a 2 v $Z$ se prohodí, ostatní se nezmění (ekvivariance).
8. Po dvou: cesta $0\to1\to3$ má délku 2, nenulový prvek $(3,0)$ se objevuje až v $S^2$.
9. Ne: agregují se jen příznaky; štítky označených uzlů vstupují jen do ztrátové funkce.
10. „Síť“ s vahou $1/\sqrt8\approx0{,}354$ – od středu 1.
11. Trénují se $W$ a $b$; matice $S$ je dána grafem a nemění se.

## Zdroje

- Notebook etapy 03 projektu gcn-core, `03_gcn_layer_check.ipynb`: graf C1, vstupy, výstupy kontrol C1–C2.
- T. N. Kipf, M. Welling, *Semi-Supervised Classification with Graph Convolutional Networks*, ICLR 2017: <https://arxiv.org/abs/1609.02907>

---

[Obsah](README.cs.md) | [01. Mapa kurzu](01_linear_algebra.cs.md) | [04. Vrstva GCN jako předávání zpráv](04_message_passing.cs.md) | [AA. Historie GCN](AA_gcn_history.cs.md)
