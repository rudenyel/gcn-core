# 04. Vrstva GCN jako předávání zpráv

[English](04_message_passing.md) | [Русский](04_message_passing.ru.md) | [Čeština](04_message_passing.cs.md)

[Obsah](README.cs.md) | [← 03. Neuronová síť: dopředný průchod](03_neural_network_forward.cs.md) | [05. Spektrální teorie grafů →](05_spectral_graph_theory.cs.md)

## Proč tato část

Na vrstvu GCN se lze dívat dvěma způsoby. **Prostorový** (spatial) pohled: každý uzel sbírá příznaky sousedů i své vlastní, váží je a transformuje společnou maticí $W$. **Spektrální** pohled: vrstva je filtr, který potlačuje „vysoké frekvence“ signálu na grafu. Tato část rozebírá první pohled – je názorný a přímo odpovídá kódu. Druhý je rozebrán v částech 05–06 a na konci se oba setkají.

Je potřeba: řádkové čtení součinu $SH$ (část 01), $\widetilde A$, stupně, $A^k$ (část 02), $XW$, bias, ReLU (část 03).

## 1. Myšlenka: uzel se podobá svým sousedům

Články, které se navzájem citují, obvykle patří k jednomu tématu. Tato vlastnost se nazývá **homofilie** (podrobně v části 07). Pokud platí, je užitečné popisovat uzel nejen jeho vlastními příznaky, ale i příznaky okolí: u článku s chudou sadou slov mohou sousedé téma „napovědět“.

Odtud základní operace grafové neuronové sítě – **agregace**: nová reprezentace uzlu se skládá z reprezentací sousedů a jeho samotného.

## 2. Agregace krok za krokem

Nechť $H=XW$ jsou příznaky po lineární transformaci (řádek $h_u$ pro uzel $u$). Pro názornost vezměme jen první sloupec $H$ z notebooku etapy 03:

```math
h_{\cdot,1}=(-1{,}2983;\ 1{,}8983;\ 1{,}1499;\ -1{,}4028;\ 0{,}4107).
```

### 2.1 Pokus 1: součet sousedů $AH$

$(AH)_v=\sum_{u\in\mathcal N(v)}h_u$. Dva problémy:

- vlastní příznaky uzlu se ztrácejí a izolovaný uzel dostane nulu;
- měřítko závisí na počtu sousedů: uzel se 168 sousedy dostane součet 168 sčítanců, uzel s jedním sousedem součet jednoho.

### 2.2 Pokus 2: součet včetně sebe $\widetilde AH$

$\widetilde A=A+I$ vrací vlastní příznaky (smyčka se přidává záměrně, jedna na uzel). Problém měřítka zůstává.

### 2.3 Pokus 3: průměr $\widetilde D^{-1}\widetilde AH$

Dělení řádku číslem $\widetilde d_v$ dává obyčejný průměr přes uzel a jeho sousedy; součty řádků operátoru jsou rovny 1. To je **normalizace po řádcích** (row normalization).

### 2.4 Varianta GCN: symetrická normalizace

```math
S=\widetilde D^{-1/2}\widetilde A\widetilde D^{-1/2},\qquad S_{vu}=\frac{\widetilde A_{vu}}{\sqrt{\widetilde d_v\widetilde d_u}}.
```

Zpráva od $u$ se při odeslání dělí $\sqrt{\widetilde d_u}$ a při přijetí $\sqrt{\widetilde d_v}$.

### 2.5 Srovnání na grafu C1

Stupně $\widetilde d=[2,4,2,2,1]$.

| Uzel | součet $\widetilde AH$ | průměr $\widetilde D^{-1}\widetilde AH$ | symetrická $SH$ |
|---|---|---|---|
| 0 (list) | 0,6000 | 0,3000 | 0,0220 |
| 1 (střed) | 0,3471 | 0,0868 | −0,0739 |
| 2 (list) | 3,0482 | 1,5241 | 1,2461 |
| 4 (izolovaný) | 0,4107 | 0,4107 | 0,4107 |

| Součet řádku operátoru | uzel 0 | uzel 1 | uzel 4 |
|---|---|---|---|
| součet | 2 | 4 | 1 |
| průměr | 1 | 1 | 1 |
| symetrická | 0,854 | 1,311 | 1 |

Jak to číst:

- u izolovaného uzlu se všechny tři varianty shodují: má jen smyčku;
- symetrická normalizace **není průměr**: u středu je součet řádku větší než 1, u listů menší;
- váha zprávy střed → list: průměr dává $1/2$, symetrická $1/\sqrt8\approx0{,}354$ (méně); list → střed: průměr $1/4$, symetrická $0{,}354$ (více).

### 2.6 Proč symetrická

Tři argumenty různé úrovně.

1. **Intuice.** Uzel s velkým stupněm rozesílá svou zprávu mnoha uzlům, proto je každá kopie zeslabena. Zpráva od „populárního“ článku, který cituje každý, je pro konkrétního příjemce méně specifická.
2. **Algebra.** $S$ je symetrická ($S=S^\top$), $\widetilde D^{-1}\widetilde A$ nikoli. Podle spektrální věty (část 01) má symetrická matice reálné spektrum a ortonormální bázi vlastních vektorů. Díky tomu je chování opakovaných aplikací $S$ předvídatelné.
3. **Odvození.** Právě $S$ vychází ze spektrální konvoluce po zjednodušeních Kipfa a Wellinga (část 06). Symetrická normalizace není libovolná volba, ale výsledek odvození plus renormalization trick.

V praxi obě normalizace fungují podobně; volba mezi nimi je také předmětem experimentů. GraphSAGE například používá průměr.

## 3. Úplná vrstva

```math
H^{(l+1)}=\sigma\!\left(S H^{(l)}W^{(l)}+\mathbf 1b^{(l)\top}\right).
```

Pořadí operací v kódu:

1. $H^{(l)}W^{(l)}$ – lineární transformace každého uzlu (husté násobení);
2. $S\cdot(\dots)$ – agregace přes graf (řídké násobení);
3. $+ b$ – bias, stejný pro všechny uzly;
4. $\sigma$ – nelinearita (v notebooku etapy 03 mimo vrstvu).

Díky asociativitě $(SH)W=S(HW)$; nejprve $HW$ je výhodnější, je-li $F_{\mathrm{out}}<F_{\mathrm{in}}$.

**Příklad – jeden řádek.** Uzel 1 grafu C1, bez biasu:

```math
z_1=\tfrac14h_1+\tfrac1{\sqrt8}(h_0+h_2+h_3)=(-0{,}0739;\ 0{,}2327).
```

Vlastní příspěvek s vahou $1/\widetilde d_1=1/4$, každý soused $1/\sqrt{4\cdot2}$. Izolovaný uzel: $z_4=h_4$.

## 4. Obecné schéma předávání zpráv

Gilmer a spol. (2017) navrhli obecný rámec **message passing neural network (MPNN)**. Vrstva se skládá ze tří kroků:

```math
m_{u\to v}=\psi(h_v,h_u)\quad\text{(zpráva)},
```
```math
m_v=\bigoplus_{u\in\mathcal N(v)}m_{u\to v}\quad\text{(agregace)},
```
```math
h_v'=\phi(h_v,m_v)\quad\text{(aktualizace)}.
```

Agregace $\bigoplus$ nesmí záviset na pořadí sousedů: součet, průměr, maximum.

GCN v tomto rámci: vlastní spojení se počítá jako jeden ze sousedů, zpráva $m_{u\to v}=h_uW/\sqrt{\widetilde d_v\widetilde d_u}$, agregace je součet, aktualizace $\sigma(m_v+b)$.

| Model | Zpráva | Agregace | Aktualizace |
|---|---|---|---|
| GCN | $h_uW/\sqrt{\widetilde d_v\widetilde d_u}$ | součet (se smyčkou) | $\sigma(\cdot+b)$ |
| GraphSAGE-mean | $h_u$ | průměr přes sousedy | $\sigma([h_v \Vert m_v]W)$ |
| GAT | $\alpha_{vu}h_uW$, váha $\alpha_{vu}$ se učí | součet | $\sigma(\cdot)$ |
| GIN | $h_u$ | součet | $\mathrm{MLP}((1+\varepsilon)h_v+m_v)$ |

($\Vert$ je spojení vektorů.) V GCN jsou váhy spojení **pevně dány** grafem, v GAT se počítají z příznaků. Podrobněji o příbuzných modelech v části 08.

## 5. Receptivní pole

Jedna vrstva: výstup uzlu závisí na jeho 1-okolí. Dvě vrstvy: $S \sigma(SXW_0)W_1$ – závislost na 2-okolí, protože nenulové prvky $S^2$ odpovídají dvojicím ve vzdálenosti $\le2$ (část 02). Pro C1:

```math
S^2=\begin{pmatrix}0{,}375&0{,}265&0{,}125&0{,}125&0\\0{,}265&0{,}438&0{,}265&0{,}265&0\\0{,}125&0{,}265&0{,}375&0{,}125&0\\0{,}125&0{,}265&0{,}125&0{,}375&0\\0&0&0&0&1\end{pmatrix}.
```

V $S$ je prvek $(0,2)$ nulový, v $S^2$ je $0{,}125$: po dvou vrstvách se listy „vidí“ navzájem přes střed. Izolovaný uzel stále vidí jen sebe.

Je pohodlné představit si **výpočetní strom**: abychom získali výstup uzlu po $L$ vrstvách, je třeba rozvinout jeho sousedy, jejich sousedy a tak dále až do hloubky $L$. Každý uzel stromu používá na své úrovni touž $W^{(l)}$.

Kipf a Welling používají **dvě** vrstvy. Více vrstev znamená větší dosah, ale silnější vyhlazování (část 08).

## 6. Ekvivariance vůči permutaci

Čísla uzlů jsou libovolná. Přečíslujeme-li uzly maticí $P$ ($X'=PX$, $\widetilde A'=P\widetilde AP^\top$), stupně se jen přeskupí, $\widetilde D'=P\widetilde DP^\top$, a

```math
S'=PSP^\top,\qquad Z'=S'X'W+\mathbf 1b^\top=PSP^\top PXW+P\mathbf 1b^\top=PZ,
```

protože $P^\top P=I$ a $P\mathbf 1=\mathbf 1$. Výstup se permutuje spolu s uzly – to je **ekvivariance**. Vyžaduje se od každého modelu na uzlech: předpověď pro článek nesmí záviset na tom, pod jakým číslem je uložen v souboru.

Pro úlohy na celých grafech (například klasifikaci molekuly) je potřeba **invariance**: jedna odpověď pro celý graf, nezávislá na číslování. Získá se aplikací invariantní operace čtení (readout) na výstupy uzlů: součtu, průměru nebo maxima přes uzly.

Uvnitř jednoho uzlu agregace také nezávisí na pořadí sousedů: součet je komutativní. To odlišuje grafovou konvoluci od konvoluce na obrázcích.

## 7. Srovnání s konvolucí na obrázcích

Obrázek je mřížkový graf: pixel je spojen se sousedy. Konvoluční vrstva CNN:

- je **lokální**: dívá se na okno $3\times3$;
- **sdílí váhy**: jedno jádro pro všechny pozice;
- **rozlišuje sousedy podle polohy**: horní, levý atd. soused má vlastní váhu jádra.

GCN zachovává první dvě vlastnosti. Třetí je nemožná: uzly grafu mají různý počet sousedů a žádné kanonické pořadí „nahoře/vlevo“. Proto GCN používá **jednu** váhu $W$ pro všechny sousedy a rozlišuje je jen číselným koeficientem $S_{vu}$ závislým na stupních. Takový filtr se nazývá **izotropní**. Toto zjednodušení je jednou z příčin omezené vyjadřovací síly GCN (část 08).

## 8. Složitost

| Krok | Cena |
|---|---|
| $HW$ (husté) | $\sim N F_{\mathrm{in}}F_{\mathrm{out}}$ |
| $S\cdot(HW)$ (řídké) | $\sim\mathrm{nnz}(S) F_{\mathrm{out}}=(\lvert E\rvert+N)F_{\mathrm{out}}$ |

Čas vrstvy roste lineárně s počtem hran. Kipf a Welling to zapisují jako $O(\lvert E\rvert FC)$. Paměť pro celý graf je potřeba najednou (full-batch trénování); pro velmi velké grafy je to omezení (část 08).

## 9. Souvislost s projektem

| Pojem | Kontrola v notebooku etapy 03 |
|---|---|
| ručně spočtený řádek $z_1$ | C1 |
| shoda vlastní implementace, husté formule a PyG | C2 |
| bez hran se vrstva rovná `nn.Linear` | C5 |
| komponenty se navzájem neovlivňují | C6 |
| opakované hrany a smyčky ve vstupu nemění $S$ | C7 |
| ekvivariance $Z'=PZ$ | C8 |
| různé váhy $1/\sqrt6$ a $1/3$ na svých pozicích | C10 |

## Otázky k samostatnému ověření

1. Proč se prostý součet $AH$ pro agregaci špatně hodí?
2. Proč přidávat k $A$ jednotkovou matici?
3. Čím se normalizace po řádcích liší od symetrické? Která z nich dává průměr?
4. Čemu se rovná součet řádku středu v $S$ grafu C1 a proč je větší než 1?
5. Jak zapsat vrstvu GCN v rámci „zpráva – agregace – aktualizace“?
6. Kolik vrstev je potřeba, aby se listy C1 navzájem ovlivnily?
7. Dokažte, že $Z'=PZ$ při přečíslování uzlů.
8. Čím se ekvivariance liší od invariance?
9. Kterou vlastnost konvoluce na obrázcích GCN ztrácí a proč?
10. Proč jsou v GCN váhy spojení pevné a v GAT nikoli?

## Odpovědi

1. Ztrácejí se vlastní příznaky a měřítko výsledku roste s počtem sousedů.
2. Aby uzel zohledňoval vlastní příznaky a aby izolované uzly měly stupeň 1, nikoli 0.
3. Po řádcích – dělí řádek číslem $\widetilde d_v$, součty řádků jsou rovny 1, to je průměr. Symetrická dělí $\sqrt{\widetilde d_v\widetilde d_u}$, součty řádků obecně nejsou rovny 1.
4. $1/4+3/\sqrt8\approx1{,}311$; sousední listy mají menší stupeň než střed, proto každý dostává váhu $1/\sqrt8>1/4$.
5. Zpráva $h_uW/\sqrt{\widetilde d_v\widetilde d_u}$, agregace je součet přes sousedy a smyčku, aktualizace $\sigma(m_v+b)$.
6. Dvě: nenulový prvek $(0,2)$ se objevuje až v $S^2$.
7. Viz oddíl 6: $PSP^\top PXW+P\mathbf 1b^\top=P(SXW+\mathbf 1b^\top)$.
8. Ekvivariantní výstup se permutuje spolu s uzly; invariantní se nemění vůbec.
9. Rozlišování sousedů podle polohy: uzly grafu nemají pořadí sousedů a jejich počet se liší.
10. V GCN jsou koeficienty $S_{vu}$ určeny jen stupni; v GAT se počítají mechanismem pozornosti z příznaků koncových uzlů.

## Zdroje

- T. N. Kipf, M. Welling, *Semi-Supervised Classification with Graph Convolutional Networks*, ICLR 2017: <https://arxiv.org/abs/1609.02907>
- J. Gilmer a spol., *Neural Message Passing for Quantum Chemistry*, ICML 2017: <https://arxiv.org/abs/1704.01212>
- W. L. Hamilton, *Graph Representation Learning*, kapitola 5: <https://www.cs.mcgill.ca/~wlh/grl_book/>
- W. L. Hamilton, R. Ying, J. Leskovec, *Inductive Representation Learning on Large Graphs* (GraphSAGE), NeurIPS 2017: <https://arxiv.org/abs/1706.02216>
- P. Veličković a spol., *Graph Attention Networks*, ICLR 2018: <https://arxiv.org/abs/1710.10903>
- Průvodce etapou 03 projektu gcn-core.

---

[Obsah](README.cs.md) | [← 03. Neuronová síť: dopředný průchod](03_neural_network_forward.cs.md) | [05. Spektrální teorie grafů →](05_spectral_graph_theory.cs.md)
