# 03. Neuronová síť: dopředný průchod

[English](03_neural_network_forward.md) | [Русский](03_neural_network_forward.ru.md) | [Čeština](03_neural_network_forward.cs.md)

[Obsah](README.cs.md) | [← 02. Graf a jeho matice](02_graphs_and_matrices.cs.md) | [04. Vrstva GCN jako předávání zpráv →](04_message_passing.cs.md)

## Proč tato část

GCN je obyčejná neuronová síť, do které je přidán jeden grafový činitel. Pokud graf odstraníme, vrstva GCN se změní v obyčejnou lineární vrstvu (kontrola C5) a dvouvrstvá GCN ve dvouvrstvý perceptron (MLP). Tato část vysvětluje neuronovou polovinu vzorce $H'=\sigma(S H W+b)$: co jsou $W$, $b$ a $\sigma$, proč je potřeba nelinearita a jak se volí počáteční váhy. Trénování (ztrátová funkce, gradienty) je rozebráno v části 07.

Z části 01 je potřeba: součin matic, transpozice.

## 1. Objekt jako vektor příznaků

Neuronová síť pracuje s čísly, proto je každý objekt popsán **vektorem příznaků** $x\in\mathbb R^{F}$. V Coře je článek popsán 1433 binárními příznaky: $x_k=1$, jestliže se $k$-té slovo slovníku v článku vyskytuje („pytel slov“, bag of words). Pro $N$ objektů se vektory skládají do řádků matice $X\in\mathbb R^{N\times F}$.

Síť převádí původní popis na nový – **reprezentaci** (representation, embedding). Dobrá reprezentace činí úlohu jednoduchou: například články téže třídy se ocitnou blízko sebe.

## 2. Lineární vrstva

### 2.1 Vzorec

Lineární vrstva s maticí vah $W\in\mathbb R^{F_{\mathrm{in}}\times F_{\mathrm{out}}}$ převádí řádek $x$ na řádek $h=xW$ délky $F_{\mathrm{out}}$:

```math
h_j=\sum_{k=1}^{F_{\mathrm{in}}}x_kW_{kj}.
```

Každý výstup je vážený součet všech vstupů, sloupec $j$ matice $W$ je sada vah $j$-tého výstupu. Pro všechny uzly najednou: $H=XW$, rozměr $N\times F_{\mathrm{out}}$.

### 2.2 Příklad z notebooku etapy 03

Řádek $X_0=(-1{,}13; -0{,}01; -1{,}40)$ a

```math
W=\begin{pmatrix}1{,}24&-1{,}23\\-0{,}49&0{,}13\\-0{,}07&1{,}04\end{pmatrix}.
```

První výstup: $-1{,}13\cdot1{,}24+(-0{,}01)(-0{,}49)+(-1{,}40)(-0{,}07)=-1{,}2983$. Druhý: $(-1{,}13)(-1{,}23)+(-0{,}01)\cdot0{,}13+(-1{,}40)\cdot1{,}04=-0{,}0674$. Vyšel řádek $h_0=(-1{,}2983; -0{,}0674)$ – přesně ten notebook vypisuje.

### 2.3 Konvence PyTorch

V článcích (i v projektu) se používá zápis $xW$, kde $x$ je řádek. Modul `torch.nn.Linear` ukládá váhu v transponovaném tvaru `weight` rozměru $F_{\mathrm{out}}\times F_{\mathrm{in}}$ a počítá $xW^\top$. Proto se při kopírování vah do referenčního `GCNConv` do `lin.weight` zapisuje $W^\top$.

## 3. Bias a afinní zobrazení

**Bias** (posun) $b\in\mathbb R^{F_{\mathrm{out}}}$ se přičítá ke každému řádku:

```math
H=XW+\mathbf 1b^\top .
```

Bez biasu dává nulový vstup vždy nulový výstup; bias umožňuje výsledek posunout. Přesně vzato, zobrazení $x\mapsto xW+b$ při $b\ne0$ není lineární, ale **afinní** (lineární plus konstantní posun). V neuronových sítích se mu přesto často říká „lineární vrstva“.

Ve vrstvě GCN se bias přičítá **po** agregaci přes graf: $Z=S(XW)+\mathbf 1b^\top$. Kdybychom jej přičetli před agregací, vynásobil by se maticí $S$ a uzly s různými součty řádků $S$ by dostaly různé posuny (průvodce etapou 03, oddíl 2.3).

## 4. Sdílení vah

Táž matice $W$ se aplikuje na **každý** řádek $X$. Tomu se říká **sdílení vah** (weight sharing). Důsledky:

- počet parametrů nezávisí na počtu uzlů $N$: model pro Coru (2708 uzlů) i pro PubMed (19 717) se stejnými $F_{\mathrm{in}}$, $F_{\mathrm{out}}$ má stejnou $W$;
- uzly se zpracovávají podle jednoho pravidla a na číslování uzlů nezáleží;
- parametry natrénované na označených uzlech se aplikují na všechny ostatní.

V GCN se sdílení vah zachovává: graf rozhoduje, **čí** příznaky se mísí, a společná $W$ rozhoduje, **jak** se transformují.

## 5. Proč je potřeba nelinearita

### 5.1 Složení lineárních vrstev je lineární

Dvě lineární vrstvy za sebou:

```math
(XW_1)W_2=X(W_1W_2)=XW',
```

tedy jsou ekvivalentní jedné vrstvě s maticí $W'=W_1W_2$. Ať vrstvíme lineárních vrstev kolik chceme, model zůstává lineární a dokáže oddělovat třídy jen nadrovinami. Hloubka bez nelinearity nic nepřidává.

### 5.2 Aktivační funkce

Proto se mezi vrstvy vkládá nelineární **aktivační funkce** $\sigma$ působící po prvcích:

| Funkce | Vzorec | Zvláštnosti |
|---|---|---|
| **ReLU** | $\max(0,z)$ | jednoduchá, derivace 0 nebo 1, výchozí v GCN |
| sigmoida | $1/(1+e^{-z})$ | hodnoty v $(0,1)$, gradient na okrajích zaniká |
| tanh | $\tanh z$ | hodnoty v $(-1,1)$ |

**ReLU** nuluje záporné hodnoty a propouští kladné. Příklad z notebooku: výstup vrstvy s biasem

```math
Z=\begin{pmatrix}-0{,}5080&-0{,}3538\\-0{,}6039&0{,}8527\\0{,}7161&-0{,}1908\\-0{,}5602&0{,}8534\\-0{,}1193&-0{,}1504\end{pmatrix}\ \xrightarrow{\ \mathrm{ReLU}\ }\ \begin{pmatrix}0&0\\0&0{,}8527\\0{,}7161&0\\0&0{,}8534\\0&0\end{pmatrix}.
```

V bodě $z=0$ nemá ReLU obvyklou derivaci (zlom); v praxi se bere 0 nebo 1.

### 5.3 Zvláštnost GCN

V GCN je grafový operátor $S$ v každé vrstvě. Bez nelinearity dává dvouvrstvý model $S(SXW_1)W_2=S^2XW'$. To je stále lineární zobrazení $X$, ale **ne** jedna vrstva: $S^2$ zahrnuje sousedy ve vzdálenosti 2. Model SGC (část 08) je postaven právě takto – a funguje téměř stejně dobře jako GCN. Nelinearita přidává vyjadřovací sílu v příznacích, zatímco dosah na sousedy přidávají mocniny $S$.

## 6. Vícevrstvý perceptron (MLP)

**MLP** je řetězec vrstev „lineární + aktivace“:

```math
H^{(1)}=\sigma(XW^{(0)}+b^{(0)}),\qquad Z=H^{(1)}W^{(1)}+b^{(1)}.
```

- **skrytá vrstva** je mezilehlá, její šířka (například 16) je hyperparametr;
- **hloubka** je počet vrstev;
- výstup poslední vrstvy pro klasifikaci jsou **logity**, jedno číslo na třídu; na pravděpodobnosti je převádí softmax (část 07).

Věta o univerzální aproximaci tvrdí, že MLP s jednou dostatečně širokou skrytou vrstvou může libovolně přesně aproximovat širokou třídu spojitých funkcí na omezené oblasti. To je tvrzení o možnosti, nikoli o tom, že takovou síť je snadné natrénovat na malém počtu příkladů.

MLP se aplikuje na každý uzel **nezávisle** a graf nevidí. Proto je MLP na příznacích $X$ přirozený základní model: rozdíl v přesnosti GCN a MLP ukazuje, kolik přináší graf.

## 7. Kolik parametrů má dvouvrstvá GCN pro Coru

Architektura Kipfa a Wellinga: $1433\to16\to7$.

| Vrstva | Váhy | Bias | Celkem |
|---|---|---|---|
| 1 | $1433\cdot16=22\ 928$ | 16 | 22 944 |
| 2 | $16\cdot7=112$ | 7 | 119 |
| celkem | | | **23 063** |

(Vzorec článku je zapsán bez biasu; `GCNConv` v PyG jej ve výchozím nastavení přidává. Bez biasu je parametrů 23 040.) Model se přitom trénuje na 140 označených uzlech – parametrů je mnohem víc než příkladů. Proto je v části 07 tak důležitá regularizace.

Grafový operátor $S$ parametry nepřidává: je pevný a netrénuje se.

## 8. Inicializace vah

Před trénováním je třeba vahám přiřadit počáteční hodnoty.

- **Nuly se nehodí**: všechny výstupy vrstvy budou stejné, gradienty také a neurony se nikdy nestanou odlišnými (problém symetrie).
- **Příliš velké** náhodné váhy hodnoty z vrstvy na vrstvu nafukují, **příliš malé** je tlumí.

**Inicializace Glorot (Xavier)** bere váhy rovnoměrně z intervalu

```math
\left[-\sqrt{\frac{6}{F_{\mathrm{in}}+F_{\mathrm{out}}}},\ \sqrt{\frac{6}{F_{\mathrm{in}}+F_{\mathrm{out}}}}\right].
```

Myšlenkou je sladit rozptyl signálu při dopředném a zpětném průchodu za standardních předpokladů o vstupech. Příklady mezí: pro $3\times2$ je to $\pm\sqrt{6/5}\approx\pm1{,}095$; pro první vrstvu Cory $1433\times16$ je to $\pm\sqrt{6/1449}\approx\pm0{,}064$. Bias se obvykle inicializuje nulami. Kipf a Welling používají právě Glorot; stejně je postavena `GCNLayer` v notebooku etapy 03.

## 9. Reprezentace uzlů

Výstup skryté vrstvy $H^{(1)}\in\mathbb R^{N\times16}$ jsou **reprezentace** (embeddingy) uzlů: každý uzel je popsán 16 čísly místo 1433. Lze je vizualizovat (například metodou t-SNE ve 2D) a podívat se, zda se třídy oddělují. V GCN tyto reprezentace zohledňují jak příznaky uzlu, tak příznaky jeho okolí.

## 10. Souvislost s projektem

| Pojem | Kde se vyskytuje |
|---|---|
| $XW$, sdílení vah | `gcn_layer`: `X @ W` |
| bias po agregaci | oddíl 2.3 průvodce etapou 03 |
| `nn.Linear` a $W^\top$ | kopírování vah do `GCNConv`, kontrola C5 |
| ReLU mimo vrstvu | buňka po C2 |
| Glorot | `torch.nn.init.xavier_uniform_` v konstruktoru `GCNLayer` |
| graf bez hran = lineární vrstva | kontrola C5 |

## Otázky k samostatnému ověření

1. Jaký rozměr má $W$, má-li vstup 1433 příznaků a výstup 16?
2. Proč jsou dvě lineární vrstvy bez aktivace ekvivalentní jedné?
3. Čím se afinní zobrazení liší od lineárního?
4. Proč se v GCN bias přičítá po násobení maticí $S$?
5. Co je sdílení vah a proč počet parametrů nezávisí na $N$?
6. Proč nelze inicializovat všechny váhy nulami?
7. Jaká je mez inicializace Glorot pro vrstvu $16\times7$?
8. Co dává srovnání GCN s MLP na týchž příznacích?
9. Čím se model $S^2XW$ liší od $SXW$, ačkoli oba jsou lineární v $X$?

## Odpovědi

1. $1433\times16$.
2. $(XW_1)W_2=X(W_1W_2)$ díky asociativitě.
3. Afinní obsahuje konstantní posun $b$: $f(0)=b\ne0$.
4. Aby každý uzel dostal totéž $b$; jinak by se posun vynásobil součty řádků $S$, které se u uzlů liší.
5. Jedna $W$ se aplikuje na všechny uzly; její rozměr závisí jen na $F_{\mathrm{in}}$ a $F_{\mathrm{out}}$.
6. Všechny neurony vrstvy by počítaly totéž a dostávaly stejné gradienty.
7. $\pm\sqrt{6/23}\approx\pm0{,}511$.
8. Odhad přínosu grafu: MLP vidí jen příznaky uzlu.
9. $S^2$ mísí příznaky ve vzdálenosti až dvou kroků, $S$ jen do jednoho.

## Zdroje

- I. Goodfellow, Y. Bengio, A. Courville, *Deep Learning*, kapitola 6: <https://www.deeplearningbook.org/contents/mlp.html>
- M. Nielsen, *Neural Networks and Deep Learning* (jednoduchý úvod): <http://neuralnetworksanddeeplearning.com/>
- X. Glorot, Y. Bengio, *Understanding the difficulty of training deep feedforward neural networks*, AISTATS 2010.
- Dokumentace PyTorch, `torch.nn.Linear`: <https://docs.pytorch.org/docs/stable/generated/torch.nn.Linear.html>
- Průvodce etapou 03 projektu gcn-core.

---

[Obsah](README.cs.md) | [← 02. Graf a jeho matice](02_graphs_and_matrices.cs.md) | [04. Vrstva GCN jako předávání zpráv →](04_message_passing.cs.md)
