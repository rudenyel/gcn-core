# 05. Spektrální teorie grafů

[English](05_spectral_graph_theory.md) | [Русский](05_spectral_graph_theory.ru.md) | [Čeština](05_spectral_graph_theory.cs.md)

[Obsah](README.cs.md) | [← 04. Vrstva GCN jako předávání zpráv](04_message_passing.cs.md) | [06. Odvození vzorce GCN →](06_gcn_derivation.cs.md)

## Proč tato část

Slovo „konvoluce“ v názvu GCN pochází ze zpracování signálů: konvoluce je filtr, který některé frekvence propouští a jiné potlačuje. U obrázku nebo zvuku je jasné, co je frekvence. U grafu nikoli: uzly nemají „čas“ ani „souřadnici“. Spektrální teorie grafů dává grafu analogii frekvencí prostřednictvím vlastních vektorů **laplaciánu**. Konvoluci pak lze definovat jako filtr ve frekvenční oblasti a z této definice se v části 06 odvozuje vzorec vrstvy GCN.

Z části 01 je potřeba: vlastní vektory, spektrální věta, funkce matice, kvadratická forma. Z části 02: $A$, $D$, komponenty, bipartitnost.

## 1. Signál na grafu

**Signál na grafu** je funkce $f:V\to\mathbb R$, tedy jedno číslo v každém uzlu. Zapisuje se jako sloupcový vektor $f\in\mathbb R^N$. Každý sloupec matice příznaků $X$ je samostatný signál; $X$ s $F$ sloupci představuje $F$ signálů (**kanálů**) na jednom grafu.

Hlavní otázka: je signál **hladký**? Hladký znamená, že spojené uzly mají blízké hodnoty. Je-li graf homofilní, jsou štítky tříd hladký signál: sousedé mají obvykle stejnou třídu. Štítky přitom nelze reprezentovat čísly tříd (číslo je libovolný kód, rozdíl „třída 5 minus třída 2“ nemá smysl), ale **indikátorovými signály**: pro každou třídu $k$ vlastní signál $y^{(k)}$, kde $y^{(k)}_v=1$, patří-li uzel $v$ do třídy $k$, a 0 jinak. To jsou sloupce matice štítků v kódování one-hot.

## 2. Laplacián grafu

### 2.1 Definice

```math
L=D-A.
```

Pro graf C1 (bez smyček):

```math
L=\begin{pmatrix}1&-1&0&0&0\\-1&3&-1&-1&0\\0&-1&1&0&0\\0&-1&0&1&0\\0&0&0&0&0\end{pmatrix}.
```

Na diagonále jsou stupně, mimo diagonálu $-1$ na místech hran. Součty řádků jsou nulové.

### 2.2 Co dělá násobení maticí $L$

```math
(Lf)_v=d_vf_v-\sum_{u\in\mathcal N(v)}f_u=\sum_{u\in\mathcal N(v)}(f_v-f_u).
```

Je to součet rozdílů uzlu od jeho sousedů. Shoduje-li se signál v uzlu se všemi sousedy, $(Lf)_v=0$.

**Analogie.** Na cestě $\dots,v-1,v,v+1,\dots$

```math
(Lf)_v=2f_v-f_{v-1}-f_{v+1}=-(f_{v+1}-2f_v+f_{v-1}),
```

a $f_{v+1}-2f_v+f_{v-1}$ je diferenční druhá derivace. Laplacián grafu je zobecněním (záporně vzaté) druhé derivace, tedy Laplaceova operátoru z fyziky. Odtud název.

## 3. Kvadratická forma: míra nehladkosti

```math
f^\top Lf=\sum_{\{u,v\}\in E}(f_u-f_v)^2 .
```

Součet probíhá přes neorientované hrany (každou jednou). Odvození: $f^\top Lf=\sum_vd_vf_v^2-\sum_{u,v}A_{vu}f_vf_u$; každá hrana vstupuje do prvního součtu jako $f_u^2+f_v^2$, do druhého jako $2f_uf_v$, dohromady $(f_u-f_v)^2$.

Důsledky:

- $f^\top Lf\ge0$ pro každé $f$: $L$ je pozitivně semidefinitní, všechna její vlastní čísla jsou $\ge0$;
- čím větší hodnota, tím silněji se signál mění mezi sousedy.

**Příklad na cestě P4** ($0-1-2-3$, tři hrany):

| Signál | $f^\top Lf$ | Charakter |
|---|---|---|
| $(1,2,3,4)$ | $1+1+1=3$ | plynulý růst |
| $(1,-1,1,-1)$ | $4+4+4=12$ | změna znaménka na každé hraně |
| $(5,5,5,5)$ | $0$ | konstantní |

## 4. Spektrum laplaciánu

$L$ je symetrická, proto (část 01) $L=U\Lambda U^\top$ s reálnými $0\le\lambda_1\le\lambda_2\le\dots\le\lambda_N$ a ortonormálními vlastními vektory $u_1,\dots,u_N$.

**Vlastnost 1.** $\lambda_1=0$, vlastní vektor je konstantní: $L\mathbf 1=D\mathbf 1-A\mathbf 1=d-d=0$.

**Vlastnost 2.** Počet nulových vlastních čísel je roven počtu komponent souvislosti. Proč: $f^\top Lf=0$ právě tehdy, když $f_u=f_v$ na každé hraně, tedy $f$ je konstantní na každé komponentě. Takových nezávislých vektorů je tolik, kolik je komponent.

Pro C1 je spektrum $L$ rovno $\{0, 0, 1, 1, 4\}$: dvě nuly – dvě komponenty ($\{0,1,2,3\}$ a $\{4\}$).

## 5. Vlastní vektory jako frekvence

Pro vlastní vektor $u_i$ jednotkové délky

```math
\lambda_i=u_i^\top Lu_i=\sum_{\{u,v\}\in E}\big(u_i(u)-u_i(v)\big)^2 .
```

**Vlastní číslo je rovno nehladkosti vlastního vektoru.** Malé $\lambda$ – vektor se po grafu mění plynule (**nízká frekvence**), velké – prudce (**vysoká frekvence**).

### 5.1 Cesta P4

| $k$ | $\lambda_k=2-2\cos\frac{\pi k}{4}$ | vlastní vektor (až na znaménko) | změn znaménka |
|---|---|---|---|
| 0 | 0 | $(0{,}5;\ 0{,}5;\ 0{,}5;\ 0{,}5)$ | 0 |
| 1 | 0,586 | $(0{,}653;\ 0{,}271;\ -0{,}271;\ -0{,}653)$ | 1 |
| 2 | 2 | $(0{,}5;\ -0{,}5;\ -0{,}5;\ 0{,}5)$ | 2 |
| 3 | 3,414 | $(0{,}271;\ -0{,}653;\ 0{,}653;\ -0{,}271)$ | 3 |

Jsou to diskrétní kosiny $\cos\frac{\pi k(v+1/2)}{4}$ s rostoucí frekvencí – jako harmonické tóny struny.

### 5.2 Souvislost s klasickou Fourierovou analýzou

Na **cyklu** o $N$ uzlech jsou vlastní vektory laplaciánu siny a kosiny $2\pi kv/N$, tedy přesně báze diskrétní Fourierovy transformace, s vlastními čísly $2-2\cos(2\pi k/N)$. Klasická Fourierova analýza je speciálním případem spektrální teorie grafů pro graf-cyklus. To ospravedlňuje přenesení slova „frekvence“ na libovolné grafy.

### 5.3 Fiedlerův vektor

Vlastní vektor $u_2$ (nejmenší nenulové $\lambda$ souvislého grafu) se nazývá **Fiedlerův vektor**. Jeho znaménka dělí graf na dvě „přirozené“ části: pro P4 – $\{0,1\}$ a $\{2,3\}$. Na tom je postaveno spektrální shlukování.

## 6. Grafová Fourierova transformace

**Přímá transformace** – souřadnice signálu v bázi vlastních vektorů:

```math
\hat f=U^\top f,\qquad\hat f_i=u_i^\top f .
```

**Zpětná:** $f=U\hat f=\sum_i\hat f_iu_i$.

$\hat f_i$ ukazuje, kolik „frekvence“ $\lambda_i$ signál obsahuje. Protože je $U$ ortogonální, energie se zachovává: $\lVert\hat f\rVert=\lVert f\rVert$ (Parsevalova rovnost).

**Příklad na P4** (báze z tabulky 5.1):

| Signál | $\hat f_0$ | $\hat f_1$ | $\hat f_2$ | $\hat f_3$ |
|---|---|---|---|---|
| $(1,2,3,4)$ | 5 | −2,23 | 0 | −0,16 |
| $(1,-1,1,-1)$ | 0 | 0,77 | 0 | 1,85 |

Plynulý signál je soustředěn na nízkých frekvencích, střídavý na vysokých. Kontrola energie pro první: $25+4{,}97+0+0{,}03\approx30=1+4+9+16$.

## 7. Spektrální filtry

**Filtr** je funkce $g(\lambda)$, která říká, kolikrát vynásobit každou frekvenci:

```math
y=U g(\Lambda) U^\top f .
```

Tři kroky: Fourierova transformace, vynásobení $\hat f_i$ číslem $g(\lambda_i)$, zpětná transformace. $g$ se nazývá **frekvenční charakteristika**.

| Filtr | $g(\lambda)$ | Působení |
|---|---|---|
| dolní propust (low-pass) | velká při malých $\lambda$, malá při velkých | vyhlazuje |
| horní propust (high-pass) | naopak | zvýrazňuje prudké skoky |
| identický | $g\equiv1$ | nic nemění |

**Příklad.** Ideální dolní propust na P4, která ponechává frekvence $k=0,1$: signál $f=(1; -1; 3; 2)$, $\hat f=(2{,}5; -1{,}74; 0{,}5; 2{,}34)$, po filtru

```math
y=2{,}5 u_0-1{,}74 u_1=(0{,}12;\ 0{,}78;\ 1{,}72;\ 2{,}38).
```

Skoky zmizely, zůstal plynulý růst.

**Proč se filtru říká konvoluce.** V klasickém zpracování signálů platí **věta o konvoluci**: konvoluce v čase je rovna součinu po prvcích ve frekvenční oblasti. Na grafu neexistuje operace „posunu“, proto konvoluci nelze definovat přímo, ale přes frekvenční oblast ano. Spektrální konvoluce grafového signálu s filtrem $g$ je z definice rovna $U g(\Lambda) U^\top f$. Touto definicí začíná část 06.

## 8. Normalizované laplaciány

Obyčejný $L$ závisí na měřítku stupňů: hub má velké diagonální prvky. Proto se používají normalizované varianty.

| Laplacián | Vzorec | Vlastnosti |
|---|---|---|
| kombinatorický | $L=D-A$ | spektrum v $[0,2d_{\max}]$ |
| symetrický normalizovaný | $L_{\mathrm{sym}}=D^{-1/2}LD^{-1/2}=I-D^{-1/2}AD^{-1/2}$ | symetrický, spektrum v $[0,2]$ |
| náhodné procházky | $L_{\mathrm{rw}}=D^{-1}L=I-D^{-1}A$ | nesymetrický, stejné spektrum jako $L_{\mathrm{sym}}$ |

Vlastnosti $L_{\mathrm{sym}}$:

- kvadratická forma s normovanými rozdíly: $f^\top L_{\mathrm{sym}}f=\sum_{\{u,v\}\in E}\left(\dfrac{f_u}{\sqrt{d_u}}-\dfrac{f_v}{\sqrt{d_v}}\right)^2$;
- vlastní číslo 0 s vlastním vektorem $D^{1/2}\mathbf 1$ (ne konstantním, ale úměrným $\sqrt{d_v}$);
- vlastní číslo 2 existuje právě tehdy, když má graf bipartitní komponentu (s alespoň jednou hranou).

Pro izolovaný uzel není $D^{-1/2}$ definována a různí autoři používají různé konvence. Proto vezmeme příklad pro komponentu-hvězdu $\{0,1,2,3\}$ grafu C1: spektrum $L_{\mathrm{sym}}$ je $\{0, 1, 1, 2\}$. Dvojka se objevila proto, že hvězda je bipartitní (část 02).

## 9. Laplacián grafu se smyčkami – to, co používá GCN

Přidejme smyčky: $\widetilde A=A+I$, $\widetilde D$. Pak

```math
\widetilde L_{\mathrm{sym}}=I-\widetilde D^{-1/2}\widetilde A\widetilde D^{-1/2}=I-S .
```

**Matice vrstvy GCN je jednotková matice minus normalizovaný laplacián grafu se smyčkami.** $S$ a $\widetilde L_{\mathrm{sym}}$ mají společné vlastní vektory a vlastní čísla jsou svázána vztahem $\mu=1-\widetilde\lambda$.

Pro C1 (všech 5 uzlů, izolovaný uzel už není problém):

| $\widetilde\lambda$ (frekvence) | $\mu=1-\widetilde\lambda$ (vlastní číslo $S$) | vlastní vektor | význam |
|---|---|---|---|
| 0 | 1 | $\propto(\sqrt2, 2, \sqrt2, \sqrt2, 0)$ | „konstantní“ signál hvězdy vážený podle $\sqrt{\widetilde d}$ |
| 0 | 1 | $(0,0,0,0,1)$ | izolovaný uzel |
| 0,5 | 0,5 | listy se liší, střed 0 | střední frekvence |
| 0,5 | 0,5 | (druhý stejný) | střední frekvence |
| 1,25 | −0,25 | $(0{,}37; -0{,}77; 0{,}37; 0{,}37; 0)$ | střed proti listům – nejvyšší frekvence |

Všimněte si: největší frekvence je nyní $1{,}25<2$. Smyčky zrušily bipartitnost a spektrum $\widetilde L_{\mathrm{sym}}$ leží v $[0,2)$, zatímco spektrum $S$ v $(-1,1]$. Proč je to důležité, vyjde najevo v části 06.

Kontrola z průvodce etapou 03: $S\sqrt{\widetilde d}=\sqrt{\widetilde d}$, kde odmocnina se bere po prvcích. Pro C1: $\sqrt{\widetilde d}=(1{,}414; 2; 1{,}414; 1{,}414; 1)$ a násobení maticí $S$ jej nemění.

## 10. Intuice difuze

Rovnice vedení tepla na grafu: $\dfrac{df}{dt}=-Lf$. Každý uzel „chladne“ nebo „se ohřívá“ směrem k průměru sousedů. Řešení:

```math
f(t)=e^{-tL}f(0)=U e^{-t\Lambda} U^\top f(0),
```

tedy filtr s charakteristikou $g(\lambda)=e^{-t\lambda}$: vysoké frekvence zanikají rychleji než nízké. Při $t\to\infty$ zůstávají jen frekvence $\lambda=0$ – signál se stává konstantním na každé komponentě.

Vrstva GCN je jeden diskrétní krok podobného vyhlazování. Opakujeme-li jej mnohokrát, dostaneme totéž „vyrovnání teploty“ – to je právě přehlazování (část 08).

## 11. Proč je to důležité pro strojové učení

- **Hladkost štítků.** V homofilním grafu jsou indikátorové signály tříd (oddíl 1) nízkofrekvenční. Nízkofrekvenční filtrace příznaků je přibližuje štítkům a potlačuje šum.
- **Laplaceovská regularizace.** Před GCN semi-supervizované učení na grafech často přidávalo ke ztrátové funkci penalizaci $f^\top Lf$ za nehladkost předpovědí (pro několik výstupních kanálů $\operatorname{tr}(F^\top LF)$, část 07).
- **Spektrální shlukování** používá první vlastní vektory $L$ jako souřadnice uzlů.
- **Poziční kódování.** V grafových transformerech se vlastní vektory laplaciánu používají jako „souřadnice“ uzlů (část 08).

## 12. Souvislost s projektem

V notebooku etapy 03 se vlastní vektory nepočítají. Spektrální vlastnosti jsou zmíněny v oddílu „Proč je normalizace symetrická“ průvodce etapou 03: vzorec $\widetilde L_{\mathrm{sym}}=I-S$, kvadratická forma, vlastní vektor $\sqrt{\widetilde d}$, spektrum $S$ v $[-1,1]$. Čísla této části (spektrum C1, příklady na P4) byla získána samostatným výpočtem v NumPy a snadno se reprodukují funkcí `numpy.linalg.eigh`.

## Otázky k samostatnému ověření

1. Co je signál na grafu? Kolik signálů obsahuje matice příznaků Cory?
2. Proč jsou součty řádků $L$ nulové?
3. Čemu se rovná $f^\top Lf$ pro $f=(0,1,0,0,0)$ na grafu C1?
4. Proč je počet nulových vlastních čísel $L$ roven počtu komponent?
5. Co znamená „vysokofrekvenční vlastní vektor“ na grafu?
6. Co je grafová Fourierova transformace a transformace k ní zpětná?
7. Signál $(1,2,3,4)$ na P4 po ideální horní propusti ($k=2,3$): co zůstane?
8. Proč má $L_{\mathrm{sym}}$ hvězdy vlastní číslo 2, ale $\widetilde L_{\mathrm{sym}}$ grafu C1 nikoli?
9. Jak spolu souvisejí vlastní čísla $S$ a $\widetilde L_{\mathrm{sym}}$?
10. Proč je při $t\to\infty$ řešení rovnice vedení tepla konstantní na komponentách?

## Odpovědi

1. Funkce „uzel → číslo“, vektor délky $N$. Matice Cory obsahuje 1433 signálů.
2. $L\mathbf 1=d-A\mathbf 1=d-d=0$.
3. Signál 1 ve středu, 0 u jeho tří sousedů: $3\cdot(1-0)^2=3$.
4. $f^\top Lf=0$ právě tehdy, když je $f$ konstantní na každé komponentě; dimenze prostoru takových vektorů je rovna počtu komponent.
5. Vektor, jehož hodnoty mezi sousedy často mění znaménko; má velké vlastní číslo (velkou nehladkost).
6. $\hat f=U^\top f$ – souřadnice v bázi vlastních vektorů laplaciánu; $f=U\hat f$.
7. $\hat f_2u_2+\hat f_3u_3=0\cdot u_2-0{,}16 u_3\approx(-0{,}04;\ 0{,}10;\ -0{,}10;\ 0{,}04)$ – malé kmity.
8. Hvězda je bipartitní; smyčky vytvářejí „cykly délky 1“ a graf se smyčkami přestává být bipartitní.
9. $\mu=1-\widetilde\lambda$; vlastní vektory jsou společné.
10. Činitel $e^{-t\lambda}$ konverguje k nule pro všechna $\lambda>0$; zůstávají jen složky s $\lambda=0$, a to jsou vektory konstantní na komponentách.

## Zdroje

- F. R. K. Chung, *Spectral Graph Theory*, AMS, 1997 (klasická učebnice; kapitola 1 – normalizovaný laplacián).
- D. I. Shuman a spol., *The Emerging Field of Signal Processing on Graphs*, IEEE Signal Processing Magazine, 2013: <https://arxiv.org/abs/1211.0053>
- U. von Luxburg, *A Tutorial on Spectral Clustering*, 2007: <https://arxiv.org/abs/0711.0189>
- W. L. Hamilton, *Graph Representation Learning*, kapitoly 2 a 7: <https://www.cs.mcgill.ca/~wlh/grl_book/>
- Průvodce etapou 03 projektu gcn-core, oddíl „Proč je normalizace symetrická“.

---

[Obsah](README.cs.md) | [← 04. Vrstva GCN jako předávání zpráv](04_message_passing.cs.md) | [06. Odvození vzorce GCN →](06_gcn_derivation.cs.md)
