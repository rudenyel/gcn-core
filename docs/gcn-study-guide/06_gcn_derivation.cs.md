# 06. Odvození vzorce GCN: od spektrální konvoluce k $S$

[English](06_gcn_derivation.md) | [Русский](06_gcn_derivation.ru.md) | [Čeština](06_gcn_derivation.cs.md)

[Obsah](README.cs.md) | [← 05. Spektrální teorie grafů](05_spectral_graph_theory.cs.md) | [07. Úloha a trénování →](07_task_and_training.cs.md)

## Proč tato část

Vzorec vrstvy

```math
H^{(l+1)}=\sigma\!\left(\widetilde D^{-1/2}\widetilde A\widetilde D^{-1/2}H^{(l)}W^{(l)}\right)
```

si Kipf a Welling nevymysleli „z hlavy“. V oddílu 2 článku je získán řetězcem zjednodušení spektrální konvoluce z části 05. Každé zjednodušení řeší konkrétní problém a něčím za to platí. Tato část prochází řetězec krok za krokem a vysvětluje, odkud se ve vzorci berou smyčky a symetrická normalizace a proč spektrum $S$ leží v $(-1,1]$.

Je potřeba: funkce matice $p(M)=U p(\Lambda)U^\top$ (část 01), $A^k$ a okolí (část 02), spektrální filtr $U g(\Lambda)U^\top$, $L_{\mathrm{sym}}$, $\widetilde L_{\mathrm{sym}}=I-S$ (část 05).

## 0. Mapa odvození

| Krok | Vzorec filtru | Co řeší | Čím platí |
|---|---|---|---|
| 1. Spektrální konvoluce | $U g_\theta(\Lambda) U^\top x$ | definice konvoluce na grafu | drahá, nelokální, $N$ parametrů |
| 2. Polynomiální filtr | $\sum_k\theta_kL^k x$ | žádný vlastní rozklad, lokalita | numericky nevhodná báze |
| 3. Čebyšev (ChebNet) | $\sum_k\theta_k'T_k(\bar L) x$ | stabilita, cena $O(K\lvert E\rvert)$ | $K+1$ parametrů na filtr |
| 4. $K=1$, $\lambda_{\max}\approx2$ | $\theta_0'x-\theta_1'D^{-1/2}AD^{-1/2}x$ | jeden krok po grafu | úzký dosah, aproximace $\lambda_{\max}$ |
| 5. Svázání parametrů | $\theta(I+D^{-1/2}AD^{-1/2})x$ | méně parametrů | tvar filtru je pevný |
| 6. Renormalization trick | $\theta \widetilde D^{-1/2}\widetilde A\widetilde D^{-1/2}x$ | grafový operátor nezesiluje normu, izolované uzly | jiný operátor, nikoli přesná rovnost |
| 7. Mnoho kanálů | $Z=SX\Theta$ | maticový tvar vrstvy | – |

## 1. Krok 1. Spektrální konvoluce

V části 05 byla konvoluce signálu $x\in\mathbb R^N$ s filtrem definována přes frekvenční oblast:

```math
g_\theta\star x=U g_\theta(\Lambda) U^\top x,
```

kde $L_{\mathrm{sym}}=I-D^{-1/2}AD^{-1/2}=U\Lambda U^\top$ (rovnice 3 u Kipfa a Wellinga). V nejobecnější variantě (Bruna a spol., 2014) je filtr libovolná diagonální matice $g_\theta=\mathrm{diag}(\theta_1,\dots,\theta_N)$: vlastní trénovatelný činitel pro každou frekvenci.

Problémy:

1. **Cena.** Je potřeba vlastní rozklad $L$ – řádově $N^3$ operací. Násobení hustou $U$ stojí řádově $N^2$ pro každý signál. Pro graf s miliony uzlů je to nemožné.
2. **Nelokálnost.** Libovolná sada činitelů přes frekvence dává operátor $U g_\theta U^\top$, který je obecně hustý: výstup uzlu závisí na všech uzlech grafu, nikoli na okolí.
3. **Počet parametrů.** $N$ parametrů na jeden filtr – mnoho a snadno dojde k přeučení.
4. **Vázanost na graf.** Báze $U$ je u každého grafu jiná; filtr zadaný čísly přes frekvence jednoho grafu nelze přenést na jiný.

## 2. Krok 2. Polynomiální filtr

Omezme filtr na polynom stupně $K$ ve vlastním čísle:

```math
g_\theta(\lambda)=\sum_{k=0}^{K}\theta_k\lambda^k .
```

Podle pravidla pro funkce matice (část 01):

```math
U g_\theta(\Lambda) U^\top=\sum_{k=0}^K\theta_k U\Lambda^kU^\top=\sum_{k=0}^K\theta_kL^k .
```

**Vlastní vektory už nejsou potřeba**: stačí $K$-krát vynásobit signál řídkou maticí $L$.

**Lokalita.** Nenulové prvky $L$ jsou jen tam, kde jsou nenulové prvky $A+I$, proto $(L^k)_{vu}=0$, je-li $\mathrm{dist}(u,v)>k$ (část 02). Filtr stupně $K$ mísí jen uzly ve vzdálenosti $\le K$ – je **$K$-lokální**, jako konvoluční jádro velikosti $K$ na obrázku.

**Parametrů** je $K+1$ místo $N$ a filtr je zadán jako funkce $L$, nikoli čísly na konkrétních frekvencích.

Zbývá problém: monomy $\lambda^k$ jsou špatná báze. Při velkých $k$ hodnoty $\lambda^k$ rychle rostou a grafy $\lambda^k$ a $\lambda^{k+1}$ mají téměř stejný tvar. Hledání koeficientů je numericky nestabilní.

## 3. Krok 3. Čebyševovy polynomy (ChebNet)

### 3.1 Čebyševovy polynomy

Definují se rekurentně:

```math
T_0(x)=1,\qquad T_1(x)=x,\qquad T_k(x)=2x T_{k-1}(x)-T_{k-2}(x).
```

Například $T_2(x)=2x^2-1$, $T_3(x)=4x^3-3x$. Hlavní vlastnost: **na intervalu $[-1,1]$ jsou všechna $|T_k(x)|\le1$**, přičemž $T_k(\cos t)=\cos kt$. Je to dobře podmíněná báze pro aproximaci funkcí na $[-1,1]$.

| $x$ | −1 | −0,5 | 0 | 0,5 | 1 |
|---|---|---|---|---|---|
| $T_0$ | 1 | 1 | 1 | 1 | 1 |
| $T_1$ | −1 | −0,5 | 0 | 0,5 | 1 |
| $T_2$ | 1 | −0,5 | −1 | −0,5 | 1 |
| $T_3$ | −1 | 1 | 0 | −1 | 1 |

### 3.2 Škálování spektra

Spektrum $L_{\mathrm{sym}}$ leží v $[0,2]$, zatímco Čebyšev je dobrý na $[-1,1]$. Proto se zavádí

```math
\bar L=\frac{2}{\lambda_{\max}}L_{\mathrm{sym}}-I,
```

jejíž spektrum leží v $[-1,1]$. (U Kipfa a Wellinga je tato matice označena $\tilde L$; zde $\bar L$, aby se nepletla s grafem se smyčkami.)

### 3.3 Filtr

```math
g_{\theta'}\star x\approx\sum_{k=0}^{K}\theta_k' T_k(\bar L) x .
```

To jsou rovnice 4–5 článku; postup navrhli Hammond a spol. (2011) pro vlnky na grafech a Defferrard a spol. (2016) na něm postavili konvoluční síť **ChebNet**.

Výpočet probíhá touž rekurzí přímo nad vektory: $\bar x_0=x$, $\bar x_1=\bar Lx$, $\bar x_k=2\bar L\bar x_{k-1}-\bar x_{k-2}$. Každý krok je jedno násobení řídkou maticí, celkem řádově $K\lvert E\rvert$ operací. Filtr je $K$-lokální, má $K+1$ parametrů a **tvar** frekvenční charakteristiky se učí.

## 4. Krok 4. První řád: $K=1$, $\lambda_{\max}\approx2$

Kipf a Welling provádějí radikální zjednodušení: berou $K=1$ a aproximují $\lambda_{\max}\approx2$ (horní mez spektra $L_{\mathrm{sym}}$). Pak

```math
\bar L=L_{\mathrm{sym}}-I=-D^{-1/2}AD^{-1/2},\qquad T_0(\bar L)=I,\quad T_1(\bar L)=\bar L,
```

a

```math
g_{\theta'}\star x\approx\theta_0'x-\theta_1'D^{-1/2}AD^{-1/2}x
```

(rovnice 6). Čte se prostorově: hodnota signálu v samotném uzlu s vahou $\theta_0'$ plus normovaný součet sousedů s vahou $-\theta_1'$. Je to filtr **lineární v $\lambda$** a dívá se jen na sousedy ve vzdálenosti 1.

**Proč to není příliš hrubé.**

- Široký dosah se vrací přes **hloubku**: $L$ vrstev po jednom kroku pokrývá $L$-okolí a nelinearity mezi vrstvami dávají víc pružnosti než jediný polynom stupně $L$.
- Podle argumentu autorů omezení na jeden krok snižuje přeučení na lokální strukturu v grafech s velmi nerovnoměrnými stupni (některé uzly mají jednotky sousedů, jiné stovky).
- Aproximace $\lambda_{\max}\approx2$ odstraňuje potřebu jej počítat; chybu měřítka mohou kompenzovat trénovatelné parametry.

## 5. Krok 5. Jeden parametr na filtr

Další zjednodušení: položit $\theta=\theta_0'=-\theta_1'$. Pak

```math
g_\theta\star x\approx\theta\left(I+D^{-1/2}AD^{-1/2}\right)x
```

(rovnice 7). Jeden parametr místo dvou: méně přeučení a méně operací.

**Frekvenční charakteristika.** Protože $I+D^{-1/2}AD^{-1/2}=2I-L_{\mathrm{sym}}$, je filtr ve spektrální oblasti roven

```math
g(\lambda)=\theta (2-\lambda),\qquad\lambda\in[0,2].
```

To je už **dolní propust**: frekvence $\lambda=0$ se násobí $2\theta$, nejvyšší $\lambda=2$ nulou. Tvar charakteristiky je však nyní pevný, učí se jen měřítko $\theta$.

## 6. Krok 6. Renormalization trick

### 6.1 Problém

Vlastní čísla operátoru $I+D^{-1/2}AD^{-1/2}$ leží v $[0,2]$. Při opakované aplikaci v hluboké síti se složky s vlastním číslem blízkým 2 násobí $2^k$ a složky s vlastním číslem blízkým 0 konvergují k nule. Hodnoty a gradienty explodují nebo zanikají; trénování se stává numericky nestabilním.

Na komponentě-hvězdě grafu C1 je spektrum tohoto operátoru $\{0,1,1,2\}$ a spektrální norma jeho $k$-té mocniny je rovna $2^k$:

| $k$ | 1 | 5 | 10 |
|---|---|---|---|
| norma $(I+D^{-1/2}AD^{-1/2})^k$ | 2 | 32 | 1024 |
| norma $S^k$ | 1 | 1 | 1 |

Kromě toho pro izolovaný uzel není $D^{-1/2}$ definována.

### 6.2 Řešení

Nahradit $I+D^{-1/2}AD^{-1/2}$ maticí

```math
\widetilde D^{-1/2}\widetilde A\widetilde D^{-1/2},\qquad\widetilde A=A+I,\quad\widetilde D_{vv}=\sum_u\widetilde A_{vu}.
```

Tedy přidat smyčku **před** normalizací, a ne přičítat $I$ až po ní. To je právě **renormalization trick**.

Důležité: jsou to **různé matice**, nikoli dva způsoby zápisu téže. Pro list 0 grafu C1: ve starém operátoru je diagonála 1 a váha spojení se středem $1/\sqrt{1\cdot3}\approx0{,}577$; v $S$ je diagonála $1/2$ a váha spojení $1/\sqrt{2\cdot4}\approx0{,}354$.

### 6.3 Proč to pomáhá

$S=I-\widetilde L_{\mathrm{sym}}$, kde $\widetilde L_{\mathrm{sym}}$ je normalizovaný laplacián grafu se smyčkami. Jeho spektrum leží v $[0,2)$: hodnota 2 je možná jen pro bipartitní komponentu a graf se smyčkami bipartitní nikdy není (část 05). Tudíž:

- spektrum $S$ leží v $(-1,1]$, spektrální poloměr je roven 1 a opakované násobení **samotnou $S$** hodnoty nenafukuje;
- pro C1 je spektrum $S$ rovno $\{1,1,0{,}5,0{,}5,-0{,}25\}$;
- všechny stupně jsou $\ge1$, izolované uzly se zpracovávají bez zvláštních případů ($S_{vv}=1$).

Wu a spol. (2019, SGC) navíc ukázali, že přidání smyček **zmenšuje** největší vlastní číslo normalizovaného laplaciánu. Proto $S$ funguje jako „čistší“ dolní propust: záporná část charakteristiky se v absolutní hodnotě zmenšuje.

### 6.4 Co renormalization trick nezaručuje

Z $\lVert S\rVert_2=1$ plyne jen to, že **grafový operátor** nezesiluje normu. V trénovatelné vrstvě bez biasu je ještě matice vah:

```math
\lVert S H W\rVert_F\le\lVert S\rVert_2 \lVert H\rVert_F \lVert W\rVert_2=\lVert H\rVert_F \lVert W\rVert_2 .
```

Je-li $\lVert W\rVert_2>1$, může vrstva zesilovat signál a při zpětném průchodu gradienty; při malých $\lVert W\rVert_2$ je zeslabovat. Korektní formulace proto zní: renormalization trick odstraňuje určitý zdroj zesílení **v grafovém operátoru** a zlepšuje numerickou stabilitu, ale **nezaručuje** stabilní trénování hluboké GCN. Trénování hlubokých modelů závisí také na vahách, nelinearitách a optimalizaci (část 08).

## 7. Krok 7. Mnoho kanálů a úplná vrstva

Na vstupu není jeden signál, ale $C$ kanálů: $X\in\mathbb R^{N\times C}$. Potřebujeme $F$ výstupních kanálů. Každá dvojice (vstupní kanál $c$, výstupní $f$) dostane vlastní parametr $\theta_{cf}$ a výstupy se sčítají přes vstupní kanály:

```math
Z=S X \Theta,\qquad\Theta\in\mathbb R^{C\times F}
```

(rovnice 8), s cenou řádově $\lvert E\rvert FC$. Matice $\Theta$ je právě $W$ vrstvy. Přidáme-li nelinearitu a vrstvy poskládáme, dostaneme GCN:

```math
H^{(l+1)}=\sigma\!\left(S H^{(l)}W^{(l)}\right).
```

## 8. Co vyšlo ve frekvenčních pojmech

Označme $\widetilde\lambda\in[0,2)$ frekvence grafu se smyčkami (vlastní čísla $\widetilde L_{\mathrm{sym}}$). Vrstva aplikuje na každý kanál filtr

```math
g(\widetilde\lambda)=1-\widetilde\lambda
```

s trénovatelným měřítkem $W_{cf}$.

| $\widetilde\lambda$ | 0 | 0,5 | 1 | 1,25 (max. v C1) | $\to2$ |
|---|---|---|---|---|---|
| $g=1-\widetilde\lambda$ | 1 | 0,5 | 0 | −0,25 | $\to-1$ |

- nejnižší frekvence procházejí beze změny;
- střední se zeslabují, $\widetilde\lambda=1$ se potlačí úplně;
- vysoké mění znaménko, ale v absolutní hodnotě jsou menší než 1;
- po $k$ aplikacích $S$ (bez ohledu na $W$ a nelinearity) je charakteristika $(1-\widetilde\lambda)^k$: přežívají jen frekvence blízko nuly.

**Charakteristika není monotónní.** Absolutní hodnota $\lvert1-\widetilde\lambda\rvert$ klesá k nule při $\widetilde\lambda=1$ a pak opět roste. Proto jeden krok $S$ nemusí potlačit každou vyšší frekvenci silněji než libovolnou nižší. Porovnáme-li hodnoty samotné charakteristiky ve dvou bodech, $g(1)=0$, zatímco $g(1{,}25)=-0{,}25$: frekvence 1 by se potlačila úplně, kdežto vyšší frekvence 1,25 si zachovává činitel $0{,}25$ v absolutní hodnotě. (Jsou to body funkce $g$, ne spektrum konkrétního grafu: frekvence C1 jsou $0, 0, 0{,}5, 0{,}5, 1{,}25$ a frekvence 1 mezi nimi není.) „Dolní propust“ zde znamená, že se zachovává okolí $\widetilde\lambda=0$ a všechny ostatní frekvence se zeslabují, i když ne v pořadí rostoucí frekvence.

**Hlavní závěr – s výhradami.** V jednotlivé základní vrstvě je **grafový operátor pevný**: jeho charakteristika $1-\widetilde\lambda$ se neučí, učí se mísení kanálů $W$. ChebNet naopak učí tvar filtru ($K+1$ koeficientů na dvojici kanálů). Celá síť s ReLU a trénovatelnými $W$ však už není popsána jedním pevným lineárním filtrem. Spektrální popis je přesný pro $S$ a pro lineární šíření $S^KX$ (tak se analyzuje SGC, část 08); na úplnou GCN jej lze přenášet jen jako intuici. V tomto smyslu je pochopitelné, proč GCN obvykle funguje dobře, když je užitečná informace nízkofrekvenční (homofilie), a hůře, když není (část 08).

## 9. Tentýž výsledek v prostorových pojmech

Li, Han a Wu (2018) si všimli, že vrstva GCN je speciálním případem **laplaceovského vyhlazování**:

```math
y=(I-\gamma\widetilde L) x .
```

Při $\gamma=1$ a $\widetilde L=\widetilde L_{\mathrm{rw}}=I-\widetilde D^{-1}\widetilde A$ vychází obyčejný průměr $\widetilde D^{-1}\widetilde Ax$; při $\widetilde L=\widetilde L_{\mathrm{sym}}$ přesně $Sx$. Ve druhém případě je výsledkem **lokální vážený součet** hodnot uzlu a sousedů s vyhlazovacími vlastnostmi, nikoli však průměr: součty řádků $S$ se mohou od 1 lišit (část 04, oddíl 2.5). Průměrovací interpretaci získává symetrická normalizace po substituci $x_v'=x_v/\sqrt{\widetilde d_v}$: pak $(Sx)_v/\sqrt{\widetilde d_v}=\sum_u\frac{\widetilde A_{vu}}{\widetilde d_v} x_u'$ – obyčejný průměr škálovaných hodnot.

Oba pohledy se setkávají: **operátor zachovávající nízké frekvence je lokální vážený součet s vyhlazovacími vlastnostmi**. Spektrální odvození vysvětluje, proč právě takové váhy a proč opakování vede k vyhlazování; prostorové – co konkrétně se děje s každým uzlem (část 04).

## 10. Co odvození vysvětluje v praxi

| Detail vzorce nebo chování | Vysvětlení z odvození |
|---|---|
| smyčky $A+I$ | renormalization trick: grafový operátor nezesiluje normu, izolované uzly se zpracovávají bez zvláštních případů |
| symetrická normalizace | zděděna od $L_{\mathrm{sym}}$ ve spektrální konvoluci |
| jeden krok po grafu na vrstvu | $K=1$ |
| jedna matice $W$ na vrstvu | svázání $\theta_0'=-\theta_1'$ plus mnoho kanálů |
| 2–3 vrstvy jsou optimální | jedna z možných příčin: opakovaná aplikace $S$ vyhlazuje příznaky; roli hraje také optimalizace a přeučení |
| dobře na homofilních grafech | štítky jsou nízkofrekvenční |
| lineární složitost v počtu hran | polynom řídké matice, bez $U$ |

## 11. Poctivé výhrady

- Odvození je **motivace**, nikoli důkaz optimality. Aproximace $\lambda_{\max}\approx2$, svázání parametrů a záměna operátoru jsou inženýrská rozhodnutí. Výsledná $S$ se přesně nerovná žádnému z mezilehlých filtrů.
- Sami autoři v příloze A navrhují jinou motivaci – přes algoritmus Weisfeilera–Lemana: vrstvu GCN lze chápat jako diferencovatelné parametrizované zobecnění jeho kroku (část 08).
- Vrstvu lze pochopit i čistě prostorově, zcela bez spektrální teorie – jako speciální případ předávání zpráv (část 04). Mnoho pozdějších modelů (GraphSAGE, GAT, GIN) bylo postaveno právě takto.

## 12. Souvislost s projektem

Notebook etapy 03 implementuje výsledek kroků 6–7: $Z=S(XW)+b$ s $S=\widetilde D^{-1/2}\widetilde A\widetilde D^{-1/2}$. Oddíl „Proč je normalizace symetrická“ průvodce etapou 03 stručně zmiňuje kroky 4–6 (operátor $I+D^{-1/2}AD^{-1/2}$, spektrum $[0,2]$, renormalization trick). Kroky 1–3 v průvodci rozebrány nejsou – popsány jsou jen zde. Čísla pro C1 (spektrum, normy mocnin) byla získána samostatným výpočtem v NumPy.

## Otázky k samostatnému ověření

1. Proč je spektrální konvoluce s libovolným $g_\theta$ pro velké grafy nepoužitelná? Uveďte čtyři důvody.
2. Jak se polynomiální filtr zbavuje vlastního rozkladu?
3. Proč je filtr $\sum_{k\le K}\theta_kL^k$ $K$-lokální?
4. Proč přecházet od monomů k Čebyševovým polynomům a proč škálovat spektrum?
5. Odvoďte vzorec kroku 4 z kroku 3 při $K=1$, $\lambda_{\max}=2$.
6. Jaká je frekvenční charakteristika operátoru $I+D^{-1/2}AD^{-1/2}$ a proč je jeho opakovaná aplikace nestabilní?
7. Co je renormalization trick? Je to totéž co $I+D^{-1/2}AD^{-1/2}$?
8. Proč spektrum $S$ nemůže obsahovat $-1$?
9. Co se v GCN učí a co je ve frekvenčních pojmech pevné?
10. Jak vypadá vrstva GCN v pojmech laplaceovského vyhlazování?
11. Proč se odvození nazývá motivací, a ne důkazem?
12. Zaručuje renormalization trick stabilní trénování hluboké GCN?

## Odpovědi

1. Vlastní rozklad řádově $N^3$; násobení hustou $U$ řádově $N^2$; nelokálnost; $N$ parametrů a vázanost na bázi konkrétního grafu.
2. $U p(\Lambda) U^\top=p(L)$ a $p(L)x$ se počítá opakovaným násobením řídkou $L$.
3. $L^k$ má nenulové prvky jen pro dvojice ve vzdálenosti $\le k$.
4. Monomy jsou numericky špatně podmíněné; Čebyševovy polynomy jsou na $[-1,1]$ v absolutní hodnotě omezeny jedničkou, proto se spektrum převádí do $[-1,1]$.
5. $\bar L=L_{\mathrm{sym}}-I=-D^{-1/2}AD^{-1/2}$; $\theta_0'T_0(\bar L)x+\theta_1'T_1(\bar L)x=\theta_0'x-\theta_1'D^{-1/2}AD^{-1/2}x$.
6. $g(\lambda)=\theta(2-\lambda)$ na $[0,2]$; vlastní čísla až do 2 dávají růst $2^k$, hodnoty blízko 0 útlum.
7. Přidání smyček před normalizací: $\widetilde D^{-1/2}(A+I)\widetilde D^{-1/2}$. Je to jiná matice s jinými prvky a spektrem $(-1,1]$.
8. $-1$ u $S$ odpovídá $\widetilde\lambda=2$ u $\widetilde L_{\mathrm{sym}}$, a to je možné jen pro bipartitní komponentu; graf se smyčkami není bipartitní.
9. V jednotlivé vrstvě je pevný grafový operátor s charakteristikou $1-\widetilde\lambda$; učí se koeficienty mísení kanálů $W$. Celá síť s ReLU se nedá převést na jeden pevný lineární filtr.
10. $y=(I-\gamma\widetilde L_{\mathrm{sym}})x$ při $\gamma=1$, tedy $Sx$.
11. Mezilehlé aproximace a výsledná záměna operátoru se neodvozují rigorózně; jsou zdůvodněny pohodlím, stabilitou a experimenty.
12. Ne. Zaručuje jen, že grafový operátor $S$ nezesiluje normu. Vrstva $SHW$ může zesilovat signál i gradienty při $\lVert W\rVert_2>1$; stabilita hluboké sítě závisí také na vahách, nelinearitách a optimalizaci.

## Zdroje

- T. N. Kipf, M. Welling, *Semi-Supervised Classification with Graph Convolutional Networks*, ICLR 2017, oddíl 2 a přílohy A–B: <https://arxiv.org/abs/1609.02907>
- J. Bruna, W. Zaremba, A. Szlam, Y. LeCun, *Spectral Networks and Locally Connected Networks on Graphs*, ICLR 2014: <https://arxiv.org/abs/1312.6203>
- D. K. Hammond, P. Vandergheynst, R. Gribonval, *Wavelets on Graphs via Spectral Graph Theory*, Applied and Computational Harmonic Analysis, 2011: <https://arxiv.org/abs/0912.3848>
- M. Defferrard, X. Bresson, P. Vandergheynst, *Convolutional Neural Networks on Graphs with Fast Localized Spectral Filtering* (ChebNet), NeurIPS 2016: <https://arxiv.org/abs/1606.09375>
- F. Wu a spol., *Simplifying Graph Convolutional Networks* (SGC), ICML 2019: <https://arxiv.org/abs/1902.07153>
- Q. Li, Z. Han, X.-M. Wu, *Deeper Insights into Graph Convolutional Networks for Semi-Supervised Learning*, AAAI 2018: <https://arxiv.org/abs/1801.07606>

---

[Obsah](README.cs.md) | [← 05. Spektrální teorie grafů](05_spectral_graph_theory.cs.md) | [07. Úloha a trénování →](07_task_and_training.cs.md)
