# ML and GenAI Basics (the 101 layer)

> <b>Pla</b>in-<b>Engl</b>ish <b>explan</b>ations <b>o</b>f <b>t</b>he <b>mach</b>ine <b>lear</b>ning, <b>gener</b>ative <b>Artif</b>icial <b>Intell</b>igence (AI), <b>da</b>ta <b>a</b>nd MLOps <b>ide</b>as <b>t</b>he MLA-C02 <b>not</b>es <b>re</b>ly <b>o</b>n. <b>Clo</b>ud <b>Practi</b>tioner <b>bas</b>ics <b>a</b>re <b>le</b>ft <b>o</b>ut. <b>T</b>he <b>dom</b>ain <b>fil</b>es <b>expl</b>ain <b>eve</b>ry <b>conc</b>ept <b>inl</b>ine <b>a</b>nd <b>a</b>re <b>se</b>lf-<b>conta</b>ined, <b>s</b>o <b>th</b>is <b>pa</b>ge <b>i</b>s <b>a</b>n <b>opti</b>onal <b>dee</b>per <b>refer</b>ence: <b>t</b>he <b>fir</b>st <b>ment</b>ion <b>o</b>f <b>ea</b>ch <b>conc</b>ept <b>i</b>n <b>t</b>he <b>dom</b>ain <b>fil</b>es <b>lin</b>ks <b>ba</b>ck <b>he</b>re. <b>Ea</b>ch <b>ent</b>ry <b>bel</b>ow <b>h</b>as <b>t</b>he <b>sa</b>me <b>sha</b>pe: **What it is** (<b>pla</b>in <b>Engl</b>ish), **Example** (<b>somet</b>hing <b>conc</b>rete), **Where it shows up in AWS**. <b>Abbrevi</b>ations <b>a</b>re <b>i</b>n [00-<b>abbrevi</b>ations-<b>glos</b>sary.<b>m</b>d](00-abbreviations-glossary.md).

## How MLA questions think

MLA <b>as</b>ks *<b>h</b>ow <b>a</b> <b>Mach</b>ine <b>Lear</b>ning (ML) <b>engi</b>neer <b>ge</b>ts <b>da</b>ta <b>rea</b>dy, <b>pic</b>ks <b>a</b>nd <b>tra</b>ins (<b>o</b>r <b>custo</b>mizes) <b>a</b> <b>mod</b>el, <b>depl</b>oys <b>i</b>t, <b>a</b>nd <b>kee</b>ps <b>i</b>t <b>accu</b>rate, <b>che</b>ap <b>a</b>nd <b>sec</b>ure <b>i</b>n <b>produ</b>ction*, <b>f</b>or <b>bo</b>th <b>tradit</b>ional ML (SageMaker AI) <b>a</b>nd <b>gener</b>ative AI (<b>Bedr</b>ock, <b>Retri</b>eval-<b>Augme</b>nted <b>Gener</b>ation [RAG], <b>age</b>nts). <b>Answ</b>ers <b>fav</b>or <b>mana</b>ged, <b>repea</b>table, <b>monit</b>ored <b>solut</b>ions. <b>Wh</b>en <b>t</b>wo <b>opti</b>ons <b>bo</b>th <b>wo</b>rk, <b>t</b>he <b>ex</b>am <b>usua</b>lly <b>wan</b>ts <b>t</b>he <b>o</b>ne <b>wi</b>th <b>t</b>he **least operational effort** (<b>mana</b>ged <b>serv</b>ice, <b>serve</b>rless, <b>autom</b>ated) <b>th</b>at <b>sti</b>ll <b>mee</b>ts <b>t</b>he <b>sta</b>ted <b>requir</b>ement (<b>co</b>st, <b>late</b>ncy, <b>compl</b>iance).

---

## Core ML concepts

### Machine learning
**What it is.** <b>Soft</b>ware <b>th</b>at <b>lea</b>rns <b>patt</b>erns <b>fr</b>om <b>exam</b>ple <b>da</b>ta <b>inst</b>ead <b>o</b>f <b>ha</b>nd-<b>writ</b>ten <b>rul</b>es. <b>A</b> **model** <b>i</b>s <b>t</b>he <b>lear</b>ned <b>func</b>tion; **training** <b>fi</b>ts <b>i</b>t <b>t</b>o <b>da</b>ta; **inference** (<b>predi</b>ction) <b>us</b>es <b>i</b>t <b>o</b>n <b>n</b>ew <b>da</b>ta. <b>Inst</b>ead <b>o</b>f <b>writ</b>ing "<b>i</b>f <b>t</b>he <b>ema</b>il <b>cont</b>ains '<b>pri</b>ze' <b>th</b>en <b>sp</b>am", <b>y</b>ou <b>sh</b>ow <b>t</b>he <b>comp</b>uter <b>thous</b>ands <b>o</b>f <b>sp</b>am <b>a</b>nd <b>n</b>on-<b>sp</b>am <b>ema</b>ils <b>a</b>nd <b>l</b>et <b>i</b>t <b>wo</b>rk <b>o</b>ut <b>t</b>he <b>patt</b>ern.

**Example.** <b>Tra</b>in <b>o</b>n 100,000 <b>pa</b>st <b>lo</b>an <b>applic</b>ations (<b>wi</b>th <b>t</b>he <b>outc</b>ome "<b>rep</b>aid" <b>o</b>r "<b>defau</b>lted"). <b>T</b>he <b>trai</b>ned <b>mod</b>el <b>th</b>en <b>sco</b>res <b>a</b> <b>n</b>ew <b>applic</b>ation <b>wi</b>th <b>a</b> <b>probab</b>ility <b>o</b>f <b>defa</b>ult.

**Where it shows up in AWS.** <b>Ama</b>zon SageMaker AI <b>i</b>s <b>t</b>he <b>plat</b>form <b>f</b>or <b>trai</b>ning <b>a</b>nd <b>host</b>ing <b>mod</b>els. AWS AI <b>serv</b>ices (<b>Text</b>ract, <b>Rekogn</b>ition, <b>Compr</b>ehend) <b>a</b>re <b>p</b>re-<b>trai</b>ned <b>mod</b>els <b>y</b>ou <b>ca</b>ll <b>ov</b>er <b>a</b>n API, <b>s</b>o <b>y</b>ou <b>d</b>o <b>infer</b>ence <b>on</b>ly.

### Supervised, unsupervised, self-supervised and reinforcement learning
**What it is.** <b>T</b>he <b>fo</b>ur <b>wa</b>ys <b>a</b> <b>mod</b>el <b>c</b>an <b>lea</b>rn.
- **Supervised**: <b>lea</b>rn <b>fr</b>om <b>labe</b>led <b>exam</b>ples (<b>inp</b>ut → <b>kno</b>wn <b>ans</b>wer). **Classification** <b>pred</b>icts <b>a</b> <b>cate</b>gory (<b>fra</b>ud/<b>n</b>ot <b>fra</b>ud); **regression** <b>pred</b>icts <b>a</b> <b>num</b>ber (<b>pri</b>ce).
- **Unsupervised**: <b>fi</b>nd <b>struc</b>ture <b>with</b>out <b>lab</b>els: **clustering** (<b>gro</b>up <b>simi</b>lar <b>custo</b>mers), **dimensionality reduction** (PCA), **anomaly detection**.
- **Self-supervised**: <b>cre</b>ate <b>lab</b>els <b>fr</b>om <b>t</b>he <b>da</b>ta <b>its</b>elf (<b>pred</b>ict <b>t</b>he <b>ne</b>xt <b>wo</b>rd); <b>h</b>ow <b>Lar</b>ge <b>Lang</b>uage <b>Mod</b>els (LLMs) <b>a</b>re <b>p</b>re-<b>trai</b>ned.
- **Reinforcement learning**: <b>a</b>n <b>age</b>nt <b>lea</b>rns <b>b</b>y <b>rew</b>ard <b>sign</b>als (<b>Reinfor</b>cement <b>Lear</b>ning <b>fr</b>om <b>Hum</b>an <b>Feed</b>back [RLHF] <b>tun</b>es LLMs <b>wi</b>th <b>hum</b>an <b>prefe</b>rence <b>rewa</b>rds).

**Example.** <b>Super</b>vised: <b>ema</b>ils <b>labe</b>led <b>sp</b>am/<b>n</b>ot <b>sp</b>am → <b>class</b>ifier. <b>Unsupe</b>rvised: 1 <b>mill</b>ion <b>custo</b>mers <b>wi</b>th <b>n</b>o <b>lab</b>els → <b>k</b>-<b>mea</b>ns <b>fin</b>ds 5 <b>natu</b>ral <b>segm</b>ents. <b>Se</b>lf-<b>super</b>vised: <b>hi</b>de <b>t</b>he <b>la</b>st <b>wo</b>rd <b>o</b>f "<b>T</b>he <b>c</b>at <b>s</b>at <b>o</b>n <b>t</b>he ___" <b>a</b>nd <b>lea</b>rn <b>t</b>o <b>pred</b>ict "<b>m</b>at". <b>Reinfor</b>cement: <b>a</b> <b>rob</b>ot <b>ge</b>ts +1 <b>f</b>or <b>ea</b>ch <b>st</b>ep <b>tow</b>ard <b>a</b> <b>go</b>al.

**Where it shows up in AWS.** <b>Super</b>vised: XGBoost, <b>Lin</b>ear <b>Lear</b>ner, <b>Ima</b>ge <b>Classif</b>ication. <b>Unsupe</b>rvised: <b>K</b>-<b>Mea</b>ns, PCA, <b>Ran</b>dom <b>C</b>ut <b>For</b>est, LDA. <b>Se</b>lf-<b>super</b>vised: <b>h</b>ow <b>Tit</b>an/<b>No</b>va/<b>Cla</b>ude <b>we</b>re <b>p</b>re-<b>trai</b>ned. RLHF: <b>prefe</b>rence <b>da</b>ta <b>colle</b>cted <b>wi</b>th <b>Gro</b>und <b>Tru</b>th; <b>reinfor</b>cement <b>fi</b>ne-<b>tun</b>ing <b>i</b>n <b>Bedr</b>ock.

### Features, labels and examples
**What it is.** <b>A</b> **feature** <b>i</b>s <b>a</b>n <b>inp</b>ut <b>vari</b>able (<b>a</b>ge, <b>amo</b>unt); <b>t</b>he **label/target** <b>i</b>s <b>t</b>he <b>ans</b>wer <b>t</b>o <b>pred</b>ict; <b>ea</b>ch <b>r</b>ow <b>i</b>s <b>a</b>n **example/observation**. <b>Thi</b>nk <b>o</b>f <b>a</b> <b>spread</b>sheet: <b>feat</b>ure <b>colu</b>mns <b>o</b>n <b>t</b>he <b>le</b>ft, <b>t</b>he <b>ans</b>wer <b>col</b>umn <b>o</b>n <b>t</b>he <b>rig</b>ht.

**Example.** <b>Predi</b>cting <b>hou</b>se <b>pri</b>ce: <b>feat</b>ures = `size_sqm`, `bedrooms`, `distance_to_station`; <b>lab</b>el = `price`; <b>ea</b>ch <b>hou</b>se <b>i</b>s <b>o</b>ne <b>exam</b>ple.

**Where it shows up in AWS.** SageMaker <b>Feat</b>ure <b>Sto</b>re <b>sto</b>res <b>feat</b>ures; <b>bui</b>lt-<b>i</b>n <b>algor</b>ithms <b>oft</b>en <b>exp</b>ect <b>t</b>he **label in the first column** <b>o</b>f <b>a</b> CSV; <b>Da</b>ta <b>Wran</b>gler <b>a</b>nd DataBrew <b>cre</b>ate <b>feat</b>ures; <b>Gro</b>und <b>Tru</b>th <b>crea</b>tes <b>lab</b>els.

### Training, validation and test sets
**What it is.** <b>Spl</b>it <b>da</b>ta <b>s</b>o <b>y</b>ou <b>c</b>an <b>jud</b>ge <b>t</b>he <b>mod</b>el <b>o</b>n <b>da</b>ta <b>i</b>t <b>h</b>as <b>nev</b>er <b>se</b>en. **Training** (<b>f</b>it <b>t</b>he <b>mod</b>el), **validation** (<b>tu</b>ne <b>hyperpar</b>ameters, <b>ear</b>ly <b>stop</b>ping), **test** (<b>fin</b>al <b>unbi</b>ased <b>esti</b>mate, <b>us</b>ed <b>on</b>ce). <b>Typi</b>cal 70/15/15 <b>o</b>r 80/10/10. **Cross-validation** (<b>k</b>-<b>fo</b>ld) <b>rota</b>tes <b>valid</b>ation <b>fol</b>ds <b>f</b>or <b>sma</b>ll <b>data</b>sets. **Stratified** <b>spl</b>its <b>ke</b>ep <b>cla</b>ss <b>propor</b>tions; **time-based** <b>spl</b>its <b>f</b>or <b>ti</b>me <b>ser</b>ies (<b>nev</b>er <b>tra</b>in <b>o</b>n <b>t</b>he <b>fut</b>ure). <b>Anal</b>ogy: <b>prac</b>tice <b>prob</b>lems (<b>trai</b>ning), <b>a</b> <b>mo</b>ck <b>ex</b>am <b>y</b>ou <b>u</b>se <b>t</b>o <b>adj</b>ust <b>yo</b>ur <b>stu</b>dy (<b>valid</b>ation), <b>a</b>nd <b>t</b>he <b>re</b>al <b>ex</b>am <b>y</b>ou <b>s</b>it <b>on</b>ce (<b>te</b>st).

**Example.** 10,000 <b>reco</b>rds → 7,000 <b>tra</b>in, 1,500 <b>valid</b>ation, 1,500 <b>te</b>st. <b>I</b>f <b>y</b>ou <b>tun</b>ed <b>o</b>n <b>t</b>he <b>te</b>st <b>s</b>et <b>y</b>ou'd <b>b</b>e "<b>stud</b>ying <b>t</b>he <b>ex</b>am" <b>a</b>nd <b>t</b>he <b>fin</b>al <b>sco</b>re <b>wou</b>ld <b>b</b>e <b>t</b>oo <b>optim</b>istic.

**Where it shows up in AWS.** SageMaker <b>trai</b>ning <b>jo</b>bs <b>ta</b>ke `train` <b>a</b>nd `validation` <b>inp</b>ut <b>chan</b>nels; AMT (<b>Autom</b>atic <b>Mod</b>el <b>Tun</b>ing) <b>optim</b>izes <b>t</b>he <b>valid</b>ation <b>met</b>ric; <b>Da</b>ta <b>Wran</b>gler <b>c</b>an <b>spl</b>it <b>da</b>ta; <b>Clar</b>ify <b>a</b>nd <b>Autop</b>ilot <b>rep</b>ort <b>o</b>n <b>he</b>ld-<b>o</b>ut <b>da</b>ta.

### Data leakage
**What it is.** <b>Wh</b>en <b>inform</b>ation <b>fr</b>om <b>t</b>he <b>te</b>st <b>s</b>et <b>o</b>r <b>t</b>he <b>fut</b>ure <b>lea</b>ks <b>in</b>to <b>trai</b>ning (<b>e</b>.<b>g</b>., <b>scal</b>ing <b>wi</b>th <b>stati</b>stics <b>comp</b>uted <b>o</b>n <b>a</b>ll <b>da</b>ta, <b>feat</b>ures <b>th</b>at <b>rev</b>eal <b>t</b>he <b>lab</b>el). <b>Prod</b>uces <b>gre</b>at <b>offl</b>ine <b>sco</b>res <b>a</b>nd <b>b</b>ad <b>produ</b>ction <b>resu</b>lts. <b>T</b>he <b>mod</b>el "<b>chea</b>ted" <b>b</b>y <b>see</b>ing <b>somet</b>hing <b>i</b>t <b>w</b>on't <b>ha</b>ve <b>a</b>t <b>predi</b>ction <b>ti</b>me.

**Example.** <b>Predi</b>cting <b>whet</b>her <b>a</b> <b>cust</b>omer <b>wi</b>ll <b>chu</b>rn <b>usi</b>ng <b>a</b> <b>col</b>umn `cancellation_date`; <b>i</b>t <b>i</b>s <b>on</b>ly <b>fil</b>led <b>i</b>n *<b>aft</b>er* <b>th</b>ey <b>chu</b>rn. <b>O</b>r <b>compu</b>ting <b>t</b>he <b>me</b>an <b>f</b>or <b>scal</b>ing <b>ov</b>er <b>tra</b>in+<b>te</b>st <b>toge</b>ther.

**Where it shows up in AWS.** <b>Da</b>ta <b>Wran</b>gler's <b>insi</b>ghts <b>rep</b>ort <b>fla</b>gs **target leakage**; <b>Feat</b>ure <b>Sto</b>re <b>offl</b>ine <b>sto</b>re <b>supp</b>orts **point-in-time** <b>quer</b>ies <b>t</b>o <b>avo</b>id <b>join</b>ing <b>fut</b>ure <b>feat</b>ure <b>val</b>ues; <b>f</b>it <b>scal</b>ers <b>o</b>n <b>trai</b>ning <b>da</b>ta <b>on</b>ly (<b>infer</b>ence <b>pipel</b>ines <b>pers</b>ist <b>th</b>em).

### Overfitting and underfitting
**What it is.** **Overfitting**: <b>mod</b>el <b>memor</b>izes <b>trai</b>ning <b>da</b>ta (<b>hi</b>gh <b>trai</b>ning <b>accu</b>racy, <b>l</b>ow <b>valid</b>ation <b>accu</b>racy; <b>hi</b>gh <b>vari</b>ance). <b>F</b>ix: <b>mo</b>re <b>da</b>ta, <b>regular</b>ization (L1/L2, <b>drop</b>out), <b>simp</b>ler <b>mod</b>el, <b>ear</b>ly <b>stop</b>ping, <b>da</b>ta <b>augmen</b>tation, <b>feat</b>ure <b>selec</b>tion. **Underfitting**: <b>mod</b>el <b>t</b>oo <b>sim</b>ple (<b>po</b>or <b>o</b>n <b>bo</b>th; <b>hi</b>gh <b>bi</b>as). <b>F</b>ix: <b>mo</b>re <b>feat</b>ures, <b>mo</b>re <b>comp</b>lex <b>mod</b>el, <b>lon</b>ger <b>trai</b>ning, <b>le</b>ss <b>regular</b>ization. <b>Anal</b>ogy: <b>overfi</b>tting <b>i</b>s <b>memor</b>izing <b>la</b>st <b>ye</b>ar's <b>ex</b>am <b>answ</b>ers; <b>underf</b>itting <b>i</b>s <b>bar</b>ely <b>stud</b>ying.

**Example.** <b>A</b> <b>deci</b>sion <b>tr</b>ee <b>o</b>f <b>dep</b>th 40 <b>sco</b>res 99% <b>o</b>n <b>trai</b>ning <b>a</b>nd 70% <b>o</b>n <b>valid</b>ation (<b>over</b>fit). <b>A</b> <b>stra</b>ight <b>li</b>ne <b>fit</b>ted <b>t</b>o <b>a</b> <b>cur</b>ved <b>patt</b>ern <b>sco</b>res 60% <b>o</b>n <b>bo</b>th (<b>unde</b>rfit).

**Where it shows up in AWS.** SageMaker <b>Debu</b>gger <b>rul</b>es `overfit`/`overtraining`; XGBoost `max_depth`, `alpha`, `lambda`; <b>ear</b>ly <b>stop</b>ping <b>i</b>n AMT; <b>Bedr</b>ock <b>fi</b>ne-<b>tun</b>ing `epochCount`.

### Bias–variance trade-off
**What it is.** **Bias** = <b>err</b>or <b>fr</b>om <b>ove</b>rly <b>sim</b>ple <b>assump</b>tions; **variance** = <b>err</b>or <b>fr</b>om <b>sensit</b>ivity <b>t</b>o <b>trai</b>ning <b>da</b>ta. <b>Go</b>od <b>mod</b>els <b>bala</b>nce <b>bo</b>th. <b>Sim</b>ple <b>mod</b>els: <b>hi</b>gh <b>bi</b>as, <b>l</b>ow <b>vari</b>ance. <b>Comp</b>lex <b>mod</b>els: <b>l</b>ow <b>bi</b>as, <b>hi</b>gh <b>vari</b>ance. (<b>Th</b>is <b>i</b>s <b>a</b> <b>statis</b>tical "<b>bi</b>as", <b>n</b>ot <b>t</b>he <b>fair</b>ness "<b>bi</b>as" <b>i</b>n <b>t</b>he <b>da</b>ta <b>sect</b>ion <b>bel</b>ow.)

**Example.** <b>Bagg</b>ing (<b>ran</b>dom <b>for</b>est) <b>redu</b>ces <b>vari</b>ance <b>b</b>y <b>avera</b>ging <b>ma</b>ny <b>tre</b>es; <b>boos</b>ting (XGBoost) <b>redu</b>ces <b>bi</b>as <b>b</b>y <b>fix</b>ing <b>err</b>ors <b>st</b>ep <b>b</b>y <b>st</b>ep.

**Where it shows up in AWS.** <b>Choo</b>sing <b>mod</b>el <b>compl</b>exity <b>a</b>nd <b>hyperpar</b>ameters <b>i</b>n AMT; <b>ensem</b>bles <b>i</b>n XGBoost/AutoGluon/<b>Autop</b>ilot.

### Hyperparameters vs parameters
**What it is.** **Parameters** <b>a</b>re <b>lear</b>ned (<b>weig</b>hts). **Hyperparameters** <b>a</b>re <b>s</b>et <b>bef</b>ore <b>trai</b>ning: <b>lear</b>ning <b>ra</b>te, <b>bat</b>ch <b>si</b>ze, <b>epo</b>chs, <b>num</b>ber <b>o</b>f <b>tre</b>es, <b>m</b>ax <b>dep</b>th, <b>regular</b>ization <b>stre</b>ngth, <b>num</b>ber <b>o</b>f <b>lay</b>ers. <b>Param</b>eters <b>a</b>re <b>wh</b>at <b>t</b>he <b>mod</b>el <b>lea</b>rns; <b>hyperpar</b>ameters <b>a</b>re <b>t</b>he <b>dia</b>ls *<b>y</b>ou* <b>s</b>et <b>o</b>n <b>t</b>he <b>lear</b>ning <b>proc</b>ess.

**Example.** `max_depth=6` <b>f</b>or XGBoost <b>i</b>s <b>a</b> <b>hyperpa</b>rameter; <b>t</b>he <b>spl</b>it <b>thres</b>holds <b>ins</b>ide <b>t</b>he <b>tre</b>es <b>a</b>re <b>lear</b>ned <b>param</b>eters.

**Where it shows up in AWS.** <b>Pas</b>sed <b>t</b>o <b>trai</b>ning <b>jo</b>bs <b>a</b>s `hyperparameters`; <b>sear</b>ched <b>automat</b>ically <b>b</b>y SageMaker <b>Autom</b>atic <b>Mod</b>el <b>Tun</b>ing.

### Epoch, batch, step and learning rate
**What it is.** <b>A</b>n **epoch** = <b>o</b>ne <b>pa</b>ss <b>ov</b>er <b>t</b>he <b>trai</b>ning <b>da</b>ta; <b>a</b> **batch** = <b>exam</b>ples <b>proce</b>ssed <b>bef</b>ore <b>a</b> <b>wei</b>ght <b>upd</b>ate; <b>a</b> **step/iteration** = <b>o</b>ne <b>upd</b>ate; **learning rate** = <b>si</b>ze <b>o</b>f <b>ea</b>ch <b>upd</b>ate (<b>t</b>oo <b>hi</b>gh → <b>dive</b>rges/<b>oscil</b>lates; <b>t</b>oo <b>l</b>ow → <b>sl</b>ow <b>o</b>r <b>stu</b>ck). <b>Anal</b>ogy: <b>walk</b>ing <b>down</b>hill <b>i</b>n <b>f</b>og: <b>bat</b>ch = <b>h</b>ow <b>mu</b>ch <b>gro</b>und <b>y</b>ou <b>sur</b>vey <b>bef</b>ore <b>ea</b>ch <b>st</b>ep, <b>lear</b>ning <b>ra</b>te = <b>str</b>ide <b>len</b>gth.

**Example.** 10,000 <b>exam</b>ples, <b>bat</b>ch 100 → 100 <b>ste</b>ps <b>p</b>er <b>epo</b>ch; 5 <b>epo</b>chs = 500 <b>ste</b>ps.

**Where it shows up in AWS.** <b>Hyperpar</b>ameters <b>o</b>f <b>bui</b>lt-<b>i</b>n <b>algor</b>ithms <b>a</b>nd <b>scr</b>ipt-<b>mo</b>de <b>jo</b>bs; <b>Bedr</b>ock <b>fi</b>ne-<b>tun</b>ing `epochCount`, `batchSize`, `learningRate`, `learningRateWarmupSteps`. "<b>Lo</b>ss <b>i</b>s NaN" <b>usua</b>lly <b>mea</b>ns <b>t</b>he <b>lear</b>ning <b>ra</b>te <b>i</b>s <b>t</b>oo <b>hi</b>gh; "GPU <b>o</b>ut <b>o</b>f <b>mem</b>ory" <b>usua</b>lly <b>mea</b>ns <b>red</b>uce <b>t</b>he <b>bat</b>ch <b>si</b>ze.

### Loss function and gradient descent
**What it is.** <b>T</b>he **loss** <b>meas</b>ures <b>err</b>or (<b>cro</b>ss-<b>entr</b>opy <b>f</b>or <b>classif</b>ication, <b>Me</b>an <b>Squa</b>red <b>Err</b>or [MSE] <b>f</b>or <b>regre</b>ssion). **Gradient descent** <b>adju</b>sts <b>weig</b>hts <b>t</b>o <b>red</b>uce <b>lo</b>ss: <b>i</b>t <b>comp</b>utes <b>whi</b>ch <b>direc</b>tion <b>low</b>ers <b>t</b>he <b>err</b>or (<b>t</b>he *<b>grad</b>ient*) <b>a</b>nd <b>ste</b>ps <b>th</b>at <b>w</b>ay. **Convergence** = <b>lo</b>ss <b>sto</b>ps <b>impro</b>ving; **vanishing/exploding gradients** <b>sta</b>ll <b>o</b>r <b>destab</b>ilize <b>de</b>ep <b>netw</b>orks.

**Example.** <b>I</b>f <b>t</b>he <b>mod</b>el <b>pred</b>icts 0.9 <b>probab</b>ility <b>o</b>f <b>fra</b>ud <b>f</b>or <b>a</b> <b>leg</b>it <b>transa</b>ction, <b>t</b>he <b>lo</b>ss <b>i</b>s <b>lar</b>ge; <b>grad</b>ient <b>desc</b>ent <b>nud</b>ges <b>t</b>he <b>weig</b>hts <b>s</b>o <b>ne</b>xt <b>ti</b>me <b>i</b>t <b>pred</b>icts <b>low</b>er.

**Where it shows up in AWS.** <b>Trai</b>ning <b>lo</b>gs/<b>metr</b>ics (`train:loss`, `validation:loss`) <b>i</b>n CloudWatch; <b>Debu</b>gger <b>rul</b>es (`loss_not_decreasing`, `vanishing_gradient`, `exploding_tensor`).

### Regularization
**What it is.** <b>Penal</b>ties <b>th</b>at <b>disco</b>urage <b>compl</b>exity: **L1** (<b>las</b>so; <b>pus</b>hes <b>weig</b>hts <b>t</b>o <b>ze</b>ro, <b>feat</b>ure <b>selec</b>tion), **L2** (<b>rid</b>ge; <b>sma</b>ll <b>weig</b>hts), **dropout** (<b>rand</b>omly <b>dr</b>op <b>neur</b>ons), **early stopping**. <b>Th</b>ey <b>st</b>op <b>t</b>he <b>mod</b>el <b>fr</b>om <b>fitt</b>ing <b>noi</b>se.

**Example.** <b>Add</b>ing <b>a</b>n L2 <b>pena</b>lty <b>mak</b>es <b>a</b> <b>mod</b>el <b>pre</b>fer <b>ma</b>ny <b>sma</b>ll <b>weig</b>hts <b>ov</b>er <b>a</b> <b>f</b>ew <b>hu</b>ge <b>on</b>es, <b>s</b>o <b>o</b>ne <b>noi</b>sy <b>feat</b>ure <b>can</b>not <b>domi</b>nate.

**Where it shows up in AWS.** XGBoost `alpha` (L1) <b>a</b>nd `lambda` (L2); <b>Lin</b>ear <b>Lear</b>ner `l1`/`wd` (<b>wei</b>ght <b>dec</b>ay); <b>de</b>ep <b>lear</b>ning <b>scri</b>pts <b>wi</b>th <b>drop</b>out; AMT <b>ear</b>ly <b>stop</b>ping.

### Catastrophic forgetting
**What it is.** <b>Wh</b>en <b>fi</b>ne-<b>tun</b>ing <b>a</b> <b>mod</b>el <b>o</b>n <b>n</b>ew <b>da</b>ta <b>mak</b>es <b>i</b>t <b>lo</b>se <b>earl</b>ier <b>knowl</b>edge. <b>Miti</b>gate <b>wi</b>th <b>low</b>er <b>lear</b>ning <b>rat</b>es, <b>mix</b>ing <b>i</b>n <b>orig</b>inal <b>da</b>ta, <b>param</b>eter-<b>effic</b>ient <b>fi</b>ne-<b>tun</b>ing (LoRA), <b>few</b>er <b>epo</b>chs. <b>Anal</b>ogy: <b>a</b> <b>doc</b>tor <b>retra</b>ined <b>on</b>ly <b>o</b>n <b>dermat</b>ology <b>forg</b>ets <b>bas</b>ic <b>cardi</b>ology.

**Example.** <b>Fi</b>ne-<b>tu</b>ne <b>a</b>n LLM <b>on</b>ly <b>o</b>n <b>leg</b>al <b>contr</b>acts; <b>after</b>wards <b>i</b>t <b>c</b>an <b>n</b>o <b>lon</b>ger <b>d</b>o <b>sim</b>ple <b>arith</b>metic <b>o</b>r <b>cas</b>ual <b>ch</b>at <b>we</b>ll.

**Where it shows up in AWS.** <b>Bedr</b>ock <b>fi</b>ne-<b>tun</b>ing <b>a</b>nd SageMaker/JumpStart <b>fi</b>ne-<b>tun</b>ing; <b>mitig</b>ated <b>wi</b>th PEFT/LoRA <b>a</b>nd <b>b</b>y <b>evalu</b>ating <b>o</b>n <b>gene</b>ral <b>bench</b>marks <b>a</b>s <b>we</b>ll <b>a</b>s <b>t</b>he <b>n</b>ew <b>ta</b>sk.

### Class imbalance
**What it is.** <b>O</b>ne <b>cla</b>ss <b>i</b>s <b>ra</b>re (<b>fra</b>ud 0.1%). <b>Accu</b>racy <b>beco</b>mes <b>misle</b>ading. <b>F</b>ix: <b>resa</b>mple (**oversample** <b>mino</b>rity, <b>e</b>.<b>g</b>., **Synthetic Minority Over-sampling Technique [SMOTE]** <b>synth</b>etic <b>exam</b>ples; **undersample** <b>majo</b>rity), <b>cla</b>ss <b>weig</b>hts, <b>thres</b>hold <b>tun</b>ing, <b>bet</b>ter <b>metr</b>ics (<b>preci</b>sion/<b>rec</b>all, F1, PR-AUC).

**Example.** 999 <b>legit</b>imate <b>transa</b>ctions, 1 <b>fra</b>ud. <b>A</b> <b>mod</b>el <b>th</b>at <b>alw</b>ays <b>sa</b>ys "<b>leg</b>it" <b>i</b>s 99.9% <b>accu</b>rate <b>a</b>nd <b>catc</b>hes <b>ze</b>ro <b>fra</b>ud.

**Where it shows up in AWS.** SageMaker <b>Clar</b>ify's **Class Imbalance (CI)** <b>p</b>re-<b>trai</b>ning <b>met</b>ric; <b>Da</b>ta <b>Wran</b>gler's <b>imbal</b>ance <b>rep</b>ort; XGBoost `scale_pos_weight`; <b>Debu</b>gger `class_imbalance` <b>ru</b>le.

### Ensembles
**What it is.** <b>Combi</b>ning <b>mod</b>els: **bagging** (<b>tra</b>in <b>o</b>n <b>ran</b>dom <b>subs</b>ets <b>a</b>nd <b>aver</b>age; <b>ran</b>dom <b>for</b>est), **boosting** (<b>sequen</b>tially <b>f</b>ix <b>prev</b>ious <b>err</b>ors; XGBoost), **stacking** (<b>a</b> <b>me</b>ta-<b>mod</b>el <b>comb</b>ines <b>predic</b>tions). <b>Usua</b>lly <b>mo</b>re <b>accu</b>rate, <b>somet</b>imes <b>cost</b>lier. <b>Anal</b>ogy: <b>ask</b>ing <b>a</b> <b>commi</b>ttee <b>inst</b>ead <b>o</b>f <b>o</b>ne <b>exp</b>ert.

**Example.** <b>A</b> <b>ran</b>dom <b>for</b>est <b>aver</b>ages 500 <b>deci</b>sion <b>tre</b>es, <b>ea</b>ch <b>trai</b>ned <b>o</b>n <b>a</b> <b>slig</b>htly <b>diffe</b>rent <b>sam</b>ple, <b>s</b>o <b>mist</b>akes <b>o</b>f <b>indiv</b>idual <b>tre</b>es <b>can</b>cel <b>o</b>ut.

**Where it shows up in AWS.** XGBoost (<b>boos</b>ting), AutoGluon-<b>Tabu</b>lar <b>a</b>nd <b>Autop</b>ilot (<b>stac</b>king/<b>ensem</b>bling), <b>mod</b>el <b>casc</b>ades <b>a</b>nd <b>mul</b>ti-<b>mod</b>el <b>endpo</b>ints <b>a</b>t <b>deplo</b>yment.

---

## Data and feature engineering

### Data types
**What it is.** **Structured/tabular** (<b>ro</b>ws/<b>colu</b>mns), **semi-structured** (JSON), **unstructured** (<b>te</b>xt, <b>ima</b>ges, <b>aud</b>io, <b>vid</b>eo), **time series** (<b>val</b>ues <b>orde</b>red <b>i</b>n <b>ti</b>me). **Numeric** (<b>conti</b>nuous/<b>disc</b>rete) <b>v</b>s **categorical** (<b>nomi</b>nal: <b>col</b>ors, <b>n</b>o <b>ord</b>er; <b>ordi</b>nal: <b>sma</b>ll/<b>med</b>ium/<b>lar</b>ge, <b>orde</b>red).

**Example.** <b>A</b> <b>sal</b>es <b>tab</b>le (<b>struc</b>tured), <b>a</b> JSON API <b>resp</b>onse (<b>se</b>mi-<b>struc</b>tured), <b>a</b> <b>cust</b>omer <b>ca</b>ll <b>recor</b>ding (<b>unstru</b>ctured), <b>hou</b>rly <b>temper</b>ature <b>read</b>ings (<b>ti</b>me <b>ser</b>ies).

**Where it shows up in AWS.** <b>Tabu</b>lar → <b>Reds</b>hift/<b>Ath</b>ena/XGBoost; <b>unstru</b>ctured → S3 + <b>Text</b>ract/<b>Rekogn</b>ition/<b>Trans</b>cribe; <b>ti</b>me <b>ser</b>ies → DeepAR/<b>Chro</b>nos/<b>Can</b>vas <b>foreca</b>sting.

### File formats
**What it is.** **Comma-Separated Values [CSV]** (<b>sim</b>ple <b>te</b>xt <b>ro</b>ws), **JSON/JSON Lines** (<b>o</b>ne <b>obj</b>ect <b>p</b>er <b>li</b>ne; <b>com</b>mon <b>f</b>or GenAI <b>data</b>sets), **Parquet**/**Optimized Row Columnar [ORC]** (<b>colu</b>mnar, <b>compr</b>essed: <b>fa</b>st <b>analy</b>tics, <b>re</b>ad <b>on</b>ly <b>nee</b>ded <b>colu</b>mns), **Avro** (<b>r</b>ow-<b>bas</b>ed <b>wi</b>th <b>sch</b>ema; <b>strea</b>ming), **RecordIO-protobuf** (SageMaker's <b>effic</b>ient <b>bin</b>ary <b>for</b>mat <b>f</b>or <b>bui</b>lt-<b>i</b>n <b>algor</b>ithms, <b>wi</b>th **Pipe mode** <b>strea</b>ming).

**Example.** <b>A</b> 50-<b>col</b>umn <b>tab</b>le <b>quer</b>ied <b>f</b>or 3 <b>colu</b>mns: <b>Parq</b>uet <b>rea</b>ds <b>on</b>ly <b>tho</b>se 3 (<b>che</b>ap); CSV <b>mu</b>st <b>re</b>ad <b>eve</b>ry <b>by</b>te <b>o</b>f <b>eve</b>ry <b>r</b>ow.

**Where it shows up in AWS.** <b>Ath</b>ena <b>bil</b>ls <b>b</b>y <b>byt</b>es <b>scan</b>ned (<b>Parq</b>uet <b>sav</b>es <b>mon</b>ey); <b>Fire</b>hose <b>conv</b>erts JSON → <b>Parq</b>uet; <b>Bedr</b>ock <b>fi</b>ne-<b>tun</b>ing/<b>bat</b>ch <b>infer</b>ence <b>u</b>se JSONL <b>i</b>n S3; SageMaker <b>bui</b>lt-<b>i</b>ns <b>pre</b>fer CSV/RecordIO-<b>prot</b>obuf.

### Data cleaning
**What it is.** <b>Han</b>dle **missing values** (<b>dr</b>op, <b>imp</b>ute <b>wi</b>th <b>me</b>an/<b>med</b>ian/<b>mo</b>de, <b>mod</b>el-<b>bas</b>ed <b>imput</b>ation), **outliers** (<b>det</b>ect <b>wi</b>th <b>z</b>-<b>sco</b>re/IQR; <b>c</b>ap, <b>trans</b>form, <b>rem</b>ove), **duplicates** (<b>ded</b>upe), <b>incons</b>istent <b>form</b>ats, <b>wro</b>ng <b>typ</b>es. <b>Garb</b>age <b>i</b>n, <b>garb</b>age <b>o</b>ut.

**Example.** <b>Ag</b>es <b>o</b>f 25, 31, <b>bla</b>nk, 29, 999: <b>imp</b>ute <b>t</b>he <b>bla</b>nk <b>wi</b>th <b>t</b>he <b>med</b>ian <b>a</b>nd <b>c</b>ap <b>o</b>r <b>rem</b>ove 999 <b>a</b>s <b>a</b>n <b>obvi</b>ous <b>err</b>or.

**Where it shows up in AWS.** <b>Gl</b>ue DataBrew (<b>n</b>o-<b>co</b>de), <b>Da</b>ta <b>Wran</b>gler (ML-<b>focu</b>sed), <b>Gl</b>ue FindMatches (<b>fuz</b>zy <b>ded</b>upe), <b>Gl</b>ue <b>Da</b>ta <b>Qual</b>ity (<b>rul</b>es), <b>Ran</b>dom <b>C</b>ut <b>For</b>est (<b>outl</b>ier <b>sco</b>res).

### Feature scaling
**What it is.** **Normalization** (<b>m</b>in-<b>m</b>ax <b>t</b>o 0–1) <b>a</b>nd **standardization** (<b>z</b>-<b>sco</b>re: <b>me</b>an 0, <b>s</b>td 1). <b>Nee</b>ded <b>f</b>or <b>dist</b>ance/<b>grad</b>ient-<b>bas</b>ed <b>mod</b>els (<b>k</b>-<b>Near</b>est <b>Neigh</b>bors [<b>k</b>-NN], <b>k</b>-<b>mea</b>ns, <b>lin</b>ear <b>mod</b>els, <b>neu</b>ral <b>ne</b>ts), <b>n</b>ot <b>f</b>or <b>tr</b>ee <b>mod</b>els.

**Example.** <b>Ag</b>es `[20, 30, 60]` → <b>m</b>in-<b>m</b>ax `[0, 0.25, 1]`; <b>z</b>-<b>sco</b>re ≈ `[−0.98, −0.39, 1.37]`.

**Where it shows up in AWS.** <b>Da</b>ta <b>Wran</b>gler <b>sca</b>le <b>trans</b>forms; <b>Lin</b>ear <b>Lear</b>ner <b>norma</b>lizes <b>automat</b>ically; <b>embed</b>dings <b>a</b>re <b>oft</b>en <b>norma</b>lized <b>t</b>o <b>un</b>it <b>len</b>gth <b>bef</b>ore <b>cos</b>ine <b>sea</b>rch; <b>f</b>it <b>scal</b>ers <b>o</b>n <b>trai</b>ning <b>da</b>ta <b>on</b>ly.

### Encoding categorical data
**What it is.** **One-hot encoding** (<b>a</b> <b>bin</b>ary <b>col</b>umn <b>p</b>er <b>cate</b>gory), **label/ordinal encoding** (<b>inte</b>gers, <b>on</b>ly <b>f</b>or <b>orde</b>red <b>categ</b>ories), **target encoding**, <b>embed</b>dings <b>f</b>or <b>hi</b>gh-<b>cardin</b>ality <b>categ</b>ories. <b>Mod</b>els <b>ne</b>ed <b>numb</b>ers, <b>a</b>nd <b>o</b>ne-<b>h</b>ot <b>avo</b>ids <b>impl</b>ying <b>a</b> <b>fal</b>se <b>ord</b>er <b>betw</b>een <b>categ</b>ories.

**Example.** `color ∈ {red, green, blue}` → <b>thr</b>ee <b>colu</b>mns `is_red, is_green, is_blue`. <b>A</b> `zip_code` <b>wi</b>th 40,000 <b>val</b>ues <b>i</b>s <b>bet</b>ter <b>repres</b>ented <b>b</b>y <b>a</b>n <b>embed</b>ding <b>o</b>r <b>tar</b>get <b>enco</b>ding.

**Where it shows up in AWS.** <b>Da</b>ta <b>Wran</b>gler "<b>enc</b>ode <b>catego</b>rical" <b>trans</b>forms; SageMaker <b>bui</b>lt-<b>i</b>ns <b>li</b>ke XGBoost <b>ne</b>ed <b>nume</b>ric <b>inp</b>ut (<b>s</b>o <b>enc</b>ode <b>fir</b>st).

### Other transformations
**What it is.** **Binning** (<b>gro</b>up <b>conti</b>nuous <b>val</b>ues <b>in</b>to <b>ran</b>ges), **log transformation** (<b>red</b>uce <b>sk</b>ew <b>o</b>f <b>lo</b>ng-<b>tai</b>led <b>val</b>ues <b>li</b>ke <b>inc</b>ome), **feature splitting** (<b>spl</b>it "2026-11-19" <b>in</b>to <b>ye</b>ar/<b>mon</b>th/<b>d</b>ay, <b>o</b>r <b>a</b> <b>na</b>me <b>in</b>to <b>fir</b>st/<b>la</b>st), **feature crossing** (<b>comb</b>ine <b>feat</b>ures), **polynomial features**, **date/time features** (<b>ho</b>ur, <b>week</b>day, <b>holi</b>day).

**Example.** <b>Inc</b>ome: <b>mo</b>st <b>peo</b>ple <b>ea</b>rn ¥3–8M <b>b</b>ut <b>a</b> <b>f</b>ew <b>ea</b>rn ¥500M; `log(income)` <b>compr</b>esses <b>t</b>he <b>lo</b>ng <b>ta</b>il <b>s</b>o <b>t</b>he <b>mod</b>el <b>i</b>sn't <b>domin</b>ated <b>b</b>y <b>extr</b>emes.

**Where it shows up in AWS.** <b>Da</b>ta <b>Wran</b>gler, DataBrew, <b>Gl</b>ue, <b>a</b>nd <b>Spa</b>rk <b>i</b>n <b>Proce</b>ssing <b>jo</b>bs.

### Feature selection and dimensionality reduction
**What it is.** <b>Ke</b>ep <b>on</b>ly <b>use</b>ful <b>feat</b>ures (<b>correl</b>ation, <b>feat</b>ure <b>impor</b>tance) <b>t</b>o <b>red</b>uce <b>overfi</b>tting <b>a</b>nd <b>co</b>st. **PCA** (<b>Princ</b>ipal <b>Compo</b>nent <b>Anal</b>ysis) <b>proj</b>ects <b>da</b>ta <b>in</b>to <b>few</b>er <b>dimen</b>sions <b>th</b>at <b>ret</b>ain <b>mo</b>st <b>o</b>f <b>t</b>he <b>varia</b>tion.

**Example.** 200 <b>corre</b>lated <b>sen</b>sor <b>read</b>ings <b>comp</b>ress <b>in</b>to 10 <b>princ</b>ipal <b>compo</b>nents <b>th</b>at <b>ke</b>ep 95% <b>o</b>f <b>t</b>he <b>inform</b>ation.

**Where it shows up in AWS.** SageMaker PCA <b>bui</b>lt-<b>i</b>n <b>algor</b>ithm; <b>Da</b>ta <b>Wran</b>gler <b>feat</b>ure-<b>impor</b>tance/<b>qui</b>ck <b>mod</b>el; XGBoost <b>feat</b>ure <b>impor</b>tance.

### Data augmentation
**What it is.** <b>Cre</b>ate <b>ext</b>ra <b>trai</b>ning <b>da</b>ta: <b>ima</b>ges (<b>fl</b>ip, <b>rot</b>ate, <b>cr</b>op), <b>te</b>xt (<b>syno</b>nym <b>replac</b>ement, <b>ba</b>ck-<b>transl</b>ation, <b>paraph</b>rasing <b>wi</b>th <b>a</b> <b>Lar</b>ge <b>Lang</b>uage <b>Mod</b>el [LLM]), <b>aud</b>io (<b>noi</b>se, <b>spe</b>ed). <b>Hel</b>ps <b>sma</b>ll <b>data</b>sets <b>a</b>nd <b>ra</b>re <b>clas</b>ses.

**Example.** <b>O</b>ne <b>pho</b>to <b>o</b>f <b>a</b> <b>crac</b>ked <b>pa</b>rt <b>beco</b>mes <b>s</b>ix: <b>flip</b>ped, <b>rota</b>ted, <b>brig</b>hter, <b>dar</b>ker, <b>crop</b>ped, <b>noi</b>sy.

**Where it shows up in AWS.** <b>Ima</b>ge <b>Classif</b>ication <b>bui</b>lt-<b>i</b>n <b>augmen</b>tation <b>opti</b>ons; <b>Trans</b>late <b>f</b>or <b>ba</b>ck-<b>transl</b>ation; <b>Bedr</b>ock <b>mod</b>els <b>f</b>or <b>synth</b>etic <b>te</b>xt; <b>Gro</b>und <b>Tru</b>th <b>f</b>or <b>lab</b>els <b>o</b>n <b>t</b>he <b>ext</b>ra <b>da</b>ta.

### Labeling
**What it is.** <b>Gett</b>ing <b>corr</b>ect <b>answ</b>ers <b>f</b>or <b>super</b>vised <b>da</b>ta: <b>hum</b>an <b>annot</b>ators, <b>act</b>ive <b>lear</b>ning (<b>mod</b>el <b>lab</b>els <b>ea</b>sy <b>ite</b>ms, <b>hum</b>ans <b>lab</b>el <b>ha</b>rd <b>on</b>es), <b>progra</b>mmatic <b>labe</b>ling. <b>Lab</b>el <b>qual</b>ity <b>dire</b>ctly <b>lim</b>its <b>mod</b>el <b>qual</b>ity.

**Example.** <b>Draw</b>ing <b>box</b>es <b>aro</b>und <b>eve</b>ry <b>pedes</b>trian <b>i</b>n 50,000 <b>str</b>eet <b>pho</b>tos.

**Where it shows up in AWS.** SageMaker <b>Gro</b>und <b>Tru</b>th <b>a</b>nd <b>Gro</b>und <b>Tru</b>th <b>Pl</b>us (<b>labe</b>ling <b>jo</b>bs, <b>workf</b>orces, <b>autom</b>ated <b>labe</b>ling); <b>Ama</b>zon <b>Augme</b>nted AI (A2I) <b>f</b>or <b>hum</b>an <b>rev</b>iew <b>o</b>f <b>predic</b>tions.

### Bias in data
**What it is.** <b>Syste</b>matic <b>sk</b>ew: **sampling bias** (<b>unrepres</b>entative <b>da</b>ta), **label bias**, **measurement bias**, **historical bias**. <b>Meas</b>ured <b>wi</b>th <b>metr</b>ics <b>li</b>ke **class imbalance (CI)** <b>a</b>nd **difference in proportions of labels (DPL)** <b>acr</b>oss <b>gro</b>ups (**facets** = <b>sensi</b>tive <b>attri</b>butes <b>su</b>ch <b>a</b>s <b>gen</b>der <b>o</b>r <b>a</b>ge).

**Example.** <b>A</b> <b>hir</b>ing <b>data</b>set <b>i</b>n <b>whi</b>ch 90% <b>o</b>f <b>pa</b>st <b>hir</b>es <b>we</b>re <b>m</b>en; <b>a</b> <b>mod</b>el <b>trai</b>ned <b>o</b>n <b>i</b>t <b>lea</b>rns <b>t</b>o <b>pre</b>fer <b>m</b>en.

**Where it shows up in AWS.** SageMaker <b>Clar</b>ify <b>p</b>re-<b>trai</b>ning <b>a</b>nd <b>po</b>st-<b>trai</b>ning <b>bi</b>as <b>metr</b>ics; <b>Mod</b>el <b>Moni</b>tor <b>bi</b>as <b>dri</b>ft; <b>Bedr</b>ock <b>evalu</b>ation <b>data</b>sets <b>f</b>or <b>stereo</b>typing.

### Masking, redaction and anonymization
**What it is.** **Masking** <b>hid</b>es <b>pa</b>rt <b>o</b>f <b>a</b> <b>val</b>ue (`***-1234`), **redaction** <b>remo</b>ves <b>i</b>t, **anonymization** <b>mak</b>es <b>r</b>e-<b>identif</b>ication <b>impos</b>sible, **pseudonymization/tokenization** <b>repl</b>aces <b>identi</b>fiers <b>wi</b>th <b>rever</b>sible <b>tok</b>ens.

**Example.** <b>Ca</b>rd `4111 2222 3333 4444` → <b>mas</b>ked `**** **** **** 4444`; <b>a</b> <b>na</b>me <b>repl</b>aced <b>b</b>y <b>t</b>he <b>tok</b>en `PERSON_17`.

**Where it shows up in AWS.** <b>Mac</b>ie (<b>fin</b>ds PII <b>i</b>n S3), <b>Compr</b>ehend <b>a</b>nd <b>Trans</b>cribe PII <b>redac</b>tion, <b>Gl</b>ue <b>sensi</b>tive <b>da</b>ta <b>detec</b>tion, DataBrew <b>trans</b>forms, <b>Bedr</b>ock <b>Guard</b>rails <b>sensi</b>tive-<b>inform</b>ation <b>filt</b>ers, CloudWatch <b>Lo</b>gs <b>da</b>ta <b>prote</b>ction.

---

## Model types and algorithms

**What this section is.** <b>A</b>n *<b>algor</b>ithm* <b>i</b>s <b>t</b>he <b>lear</b>ning <b>rec</b>ipe. <b>T</b>he <b>tab</b>le <b>ma</b>ps <b>ea</b>ch <b>prob</b>lem <b>ty</b>pe <b>t</b>o <b>t</b>he <b>algor</b>ithms <b>y</b>ou'll <b>me</b>et; <b>t</b>he AWS <b>nam</b>es <b>i</b>n <b>bo</b>ld <b>a</b>re <b>t</b>he <b>on</b>es <b>t</b>he <b>ex</b>am <b>lik</b>es.

| <b>Prob</b>lem | <b>Com</b>mon <b>algor</b>ithms |
|---|---|
| <b>Bin</b>ary/<b>multi</b>class <b>classif</b>ication (<b>tabu</b>lar) | <b>Logi</b>stic <b>regre</b>ssion, <b>deci</b>sion <b>tre</b>es, <b>ran</b>dom <b>for</b>est, **XGBoost/LightGBM/CatBoost**, <b>Lin</b>ear <b>Lear</b>ner, <b>neu</b>ral <b>netw</b>orks |
| <b>Regre</b>ssion | <b>Lin</b>ear <b>regre</b>ssion, XGBoost, <b>ran</b>dom <b>for</b>est, <b>neu</b>ral <b>netw</b>orks |
| <b>Ti</b>me <b>ser</b>ies <b>foreca</b>sting | **DeepAR**, ARIMA/ETS, <b>Prop</b>het, <b>Chro</b>nos (<b>found</b>ation <b>mod</b>el) |
| <b>Clust</b>ering | **k-means**, <b>hierar</b>chical |
| <b>Anom</b>aly <b>detec</b>tion | **Random Cut Forest**, <b>isola</b>tion <b>for</b>est, <b>autoen</b>coders |
| <b>Recomme</b>ndation | <b>Factori</b>zation <b>Mach</b>ines, <b>collabo</b>rative <b>filte</b>ring, <b>t</b>wo-<b>tow</b>er <b>neu</b>ral <b>mod</b>els (<b>Ama</b>zon <b>Person</b>alize) |
| <b>Top</b>ic <b>mode</b>ling (<b>te</b>xt) | <b>Lat</b>ent <b>Diric</b>hlet <b>Alloc</b>ation (LDA), <b>Neu</b>ral <b>Top</b>ic <b>Mod</b>el |
| <b>Te</b>xt <b>classif</b>ication / <b>embed</b>dings | BlazingText, <b>transf</b>ormers (BERT) |
| <b>Ima</b>ge <b>classif</b>ication / <b>detec</b>tion / <b>segmen</b>tation | <b>Convolu</b>tional <b>Neu</b>ral <b>Netw</b>orks [CNNs] (ResNet), <b>obj</b>ect <b>detec</b>tion (<b>Sol</b>id-<b>Sta</b>te <b>Dri</b>ve [SSD], YOLO), <b>sema</b>ntic <b>segmen</b>tation |
| <b>Near</b>est <b>neigh</b>bors | <b>k</b>-NN |
| <b>Dimensi</b>onality <b>reduc</b>tion | PCA |

**Example.** "<b>Wi</b>ll <b>th</b>is <b>cust</b>omer <b>chu</b>rn?" → <b>classif</b>ication <b>o</b>n <b>tabu</b>lar <b>da</b>ta → XGBoost. "<b>H</b>ow <b>ma</b>ny <b>uni</b>ts <b>ne</b>xt <b>we</b>ek <b>f</b>or 5,000 <b>prod</b>ucts?" → <b>foreca</b>sting → DeepAR. "<b>I</b>s <b>th</b>is <b>log</b>in <b>suspi</b>cious?" → <b>anom</b>aly <b>detec</b>tion → <b>Ran</b>dom <b>C</b>ut <b>For</b>est <b>o</b>r IP <b>Insi</b>ghts.

**Where it shows up in AWS.** SageMaker <b>bui</b>lt-<b>i</b>n <b>algor</b>ithms (<b>s</b>ee <b>Dom</b>ain 2), JumpStart <b>mod</b>els, <b>Autop</b>ilot/<b>Can</b>vas (<b>t</b>ry <b>seve</b>ral <b>automat</b>ically), <b>a</b>nd AI <b>serv</b>ices (<b>Person</b>alize <b>f</b>or <b>recommen</b>dations, <b>Rekogn</b>ition <b>f</b>or <b>ima</b>ges).

### Neural networks and deep learning
**What it is.** <b>Lay</b>ers <b>o</b>f <b>conne</b>cted <b>uni</b>ts <b>lear</b>ning <b>comp</b>lex <b>patt</b>erns. **CNNs** <b>f</b>or <b>ima</b>ges, **Recurrent Neural Networks (RNNs)/Long Short-Term Memory networks (LSTMs)** <b>f</b>or <b>seque</b>nces (<b>old</b>er), **transformers** (<b>atten</b>tion <b>mecha</b>nism) <b>f</b>or <b>lang</b>uage, <b>vis</b>ion <b>a</b>nd <b>mo</b>re. <b>De</b>ep <b>lear</b>ning <b>nee</b>ds <b>lo</b>ts <b>o</b>f <b>da</b>ta <b>a</b>nd <b>Grap</b>hics <b>Proce</b>ssing <b>Uni</b>ts (GPUs). <b>Ea</b>ch <b>lay</b>er <b>trans</b>forms <b>i</b>ts <b>inp</b>ut <b>a</b> <b>b</b>it; <b>ear</b>ly <b>lay</b>ers <b>det</b>ect <b>sim</b>ple <b>patt</b>erns (<b>edg</b>es), <b>lat</b>er <b>lay</b>ers <b>det</b>ect <b>comp</b>lex <b>on</b>es (<b>fac</b>es).

**Example.** <b>A</b> CNN <b>look</b>ing <b>a</b>t <b>a</b> <b>pho</b>to: <b>lay</b>er 1 <b>fin</b>ds <b>edg</b>es, <b>lay</b>er 3 <b>fin</b>ds <b>ey</b>es <b>a</b>nd <b>whe</b>els, <b>t</b>he <b>la</b>st <b>lay</b>er <b>sa</b>ys "<b>c</b>at".

**Where it shows up in AWS.** SageMaker <b>trai</b>ning <b>wi</b>th PyTorch/TensorFlow/<b>Hugg</b>ing <b>Fa</b>ce (<b>scr</b>ipt <b>mo</b>de), <b>bui</b>lt-<b>i</b>n <b>Ima</b>ge <b>Classif</b>ication/<b>Obj</b>ect <b>Detec</b>tion/<b>Sema</b>ntic <b>Segmen</b>tation, GPU (`ml.g`, `ml.p`) <b>a</b>nd <b>Trai</b>nium/<b>Infer</b>entia <b>insta</b>nces.

### Transformers and attention
**What it is.** <b>T</b>he <b>archit</b>ecture <b>beh</b>ind LLMs: **attention** <b>le</b>ts <b>ea</b>ch <b>tok</b>en <b>wei</b>gh <b>eve</b>ry <b>oth</b>er <b>tok</b>en <b>i</b>n <b>t</b>he <b>cont</b>ext. **Encoder** <b>mod</b>els (BERT) <b>under</b>stand <b>te</b>xt; **decoder** <b>mod</b>els (GPT, <b>Cla</b>ude, <b>Lla</b>ma) <b>gene</b>rate <b>te</b>xt. <b>I</b>n "<b>T</b>he <b>ani</b>mal <b>di</b>dn't <b>cro</b>ss <b>t</b>he <b>str</b>eet <b>beca</b>use **it** <b>w</b>as <b>tir</b>ed", <b>atten</b>tion <b>hel</b>ps <b>t</b>he <b>mod</b>el <b>li</b>nk "<b>i</b>t" <b>t</b>o "<b>ani</b>mal".

**Example.** <b>Gener</b>ating <b>te</b>xt <b>o</b>ne <b>tok</b>en <b>a</b>t <b>a</b> <b>ti</b>me: <b>t</b>he <b>mod</b>el <b>atte</b>nds <b>t</b>o <b>every</b>thing <b>s</b>o <b>f</b>ar, <b>pred</b>icts <b>t</b>he <b>ne</b>xt <b>tok</b>en, <b>appe</b>nds <b>i</b>t, <b>repe</b>ats.

**Where it shows up in AWS.** <b>Eve</b>ry <b>Bedr</b>ock <b>te</b>xt <b>mod</b>el (<b>Cla</b>ude, <b>No</b>va, <b>Tit</b>an, <b>Lla</b>ma, <b>Mist</b>ral); <b>embed</b>ding <b>mod</b>els; <b>Hugg</b>ing <b>Fa</b>ce <b>conta</b>iners <b>o</b>n SageMaker; <b>Infer</b>entia/<b>Trai</b>nium <b>comp</b>ile <b>transf</b>ormers <b>effici</b>ently.

---

## Evaluation metrics

### Confusion matrix
**What it is.** <b>A</b> 2×2 <b>tab</b>le <b>f</b>or <b>bin</b>ary <b>classif</b>ication: **true positives (TP)** (<b>predi</b>cted <b>posi</b>tive, <b>rea</b>lly <b>posi</b>tive), **false positives (FP)** (<b>predi</b>cted <b>posi</b>tive, <b>rea</b>lly <b>nega</b>tive), **true negatives (TN)**, **false negatives (FN)** (<b>predi</b>cted <b>nega</b>tive, <b>rea</b>lly <b>posi</b>tive). <b>Eve</b>ry <b>classif</b>ication <b>met</b>ric <b>i</b>s <b>bui</b>lt <b>fr</b>om <b>the</b>se <b>fo</b>ur <b>cou</b>nts.

**Example.** 1,000 <b>ema</b>ils, 100 <b>a</b>re <b>sp</b>am. <b>T</b>he <b>fil</b>ter <b>fla</b>gs 90 <b>sp</b>am <b>corre</b>ctly (TP=90), <b>mis</b>ses 10 (FN=10), <b>wron</b>gly <b>fla</b>gs 20 <b>go</b>od <b>ema</b>ils (FP=20), <b>corre</b>ctly <b>pas</b>ses 880 (TN=880).

**Where it shows up in AWS.** <b>Autop</b>ilot/<b>Can</b>vas <b>repo</b>rts, SageMaker <b>Mod</b>el <b>Moni</b>tor <b>mod</b>el-<b>qual</b>ity <b>metr</b>ics, <b>Clar</b>ify <b>po</b>st-<b>trai</b>ning <b>bi</b>as (<b>differ</b>ences <b>i</b>n TP/FP <b>rat</b>es <b>acr</b>oss <b>gro</b>ups).

### Classification metrics
**What it is.**
- **Accuracy** = (TP+TN)/<b>a</b>ll: <b>misle</b>ading <b>wi</b>th <b>imbal</b>ance.
- **Precision** = TP/(TP+FP): <b>o</b>f <b>predi</b>cted <b>posit</b>ives, <b>h</b>ow <b>ma</b>ny <b>a</b>re <b>rig</b>ht. <b>Prior</b>itize <b>wh</b>en **false positives are costly** (<b>sp</b>am <b>fil</b>ter <b>bloc</b>king <b>re</b>al <b>ma</b>il).
- **Recall (sensitivity, True Positive Rate [TPR])** = TP/(TP+FN): <b>o</b>f <b>re</b>al <b>posit</b>ives, <b>h</b>ow <b>ma</b>ny <b>we</b>re <b>fou</b>nd. <b>Prior</b>itize <b>wh</b>en **false negatives are costly** (<b>fra</b>ud, <b>can</b>cer).
- **F1** = <b>harm</b>onic <b>me</b>an <b>o</b>f <b>preci</b>sion <b>a</b>nd <b>rec</b>all (<b>bala</b>nce <b>und</b>er <b>imbal</b>ance).
- **Specificity** = TN/(TN+FP); **False Positive Rate (FPR)** = 1 − <b>specif</b>icity.
- **Receiver Operating Characteristic (ROC) curve / Area Under the Curve (AUC)**: TPR <b>v</b>s FPR <b>acr</b>oss <b>thres</b>holds; AUC 0.5 = <b>ran</b>dom, 1.0 = <b>perf</b>ect. **PR-AUC** <b>bet</b>ter <b>f</b>or <b>hea</b>vy <b>imbal</b>ance.
- **Log loss** (<b>probab</b>ility <b>calibr</b>ation). **Threshold** <b>tun</b>ing <b>tra</b>des <b>preci</b>sion <b>v</b>s <b>rec</b>all.

**Example (spam filter above).** <b>Accu</b>racy = (90+880)/1000 = 97%. <b>Preci</b>sion = 90/(90+20) = 82%. <b>Rec</b>all = 90/(90+10) = 90%. F1 = 2×0.82×0.90/(0.82+0.90) ≈ 0.86. <b>Rai</b>se <b>t</b>he <b>thres</b>hold <b>a</b>nd <b>few</b>er <b>go</b>od <b>ema</b>ils <b>a</b>re <b>bloc</b>ked (<b>preci</b>sion ↑) <b>b</b>ut <b>mo</b>re <b>sp</b>am <b>sli</b>ps <b>thro</b>ugh (<b>rec</b>all ↓).

**Where it shows up in AWS.** XGBoost `eval_metric` (`auc`, `error`, `logloss`), AMT <b>objec</b>tive <b>metr</b>ics (`validation:auc`), <b>Mod</b>el <b>Moni</b>tor <b>mod</b>el <b>qual</b>ity, <b>Bedr</b>ock <b>evalu</b>ation <b>f</b>or <b>classif</b>ication <b>tas</b>ks.

### Regression metrics
**What it is.** **Mean Absolute Error [MAE]** (<b>aver</b>age <b>abso</b>lute <b>err</b>or, <b>rob</b>ust <b>t</b>o <b>outl</b>iers), **MSE**/**Root Mean Squared Error [RMSE]** (<b>pena</b>lize <b>lar</b>ge <b>err</b>ors; RMSE <b>i</b>n <b>tar</b>get <b>uni</b>ts), **R²** (<b>sha</b>re <b>o</b>f <b>vari</b>ance <b>expla</b>ined), **Mean Absolute Percentage Error [MAPE]** (<b>perce</b>ntage <b>err</b>or).

**Example.** <b>Hou</b>se <b>pri</b>ces: <b>predic</b>tions <b>o</b>ff <b>b</b>y ¥1M, ¥1M, ¥10M. MAE = ¥4M; RMSE = √((1+1+100)/3) ≈ ¥5.8M. RMSE <b>i</b>s <b>lar</b>ger <b>beca</b>use <b>i</b>t <b>puni</b>shes <b>t</b>he ¥10M <b>mi</b>ss <b>mo</b>re.

**Where it shows up in AWS.** XGBoost `eval_metric` (`rmse`, `mae`), AMT (`validation:rmse` <b>mini</b>mize), <b>Mod</b>el <b>Moni</b>tor <b>mod</b>el <b>qual</b>ity <b>f</b>or <b>regre</b>ssion, DeepAR <b>fore</b>cast <b>accu</b>racy.

### Ranking and retrieval metrics
**What it is.** **Precision@k** (<b>o</b>f <b>t</b>he <b>t</b>op <b>k</b> <b>resu</b>lts, <b>frac</b>tion <b>rele</b>vant), **recall@k** (<b>frac</b>tion <b>o</b>f <b>a</b>ll <b>rele</b>vant <b>ite</b>ms <b>fou</b>nd <b>i</b>n <b>t</b>he <b>t</b>op <b>k</b>), **MRR** (<b>me</b>an <b>recip</b>rocal <b>ra</b>nk: 1/<b>ra</b>nk <b>o</b>f <b>t</b>he <b>fir</b>st <b>rele</b>vant <b>res</b>ult, <b>aver</b>aged), **Normalized Discounted Cumulative Gain [NDCG]** (<b>gra</b>ded <b>rank</b>ing <b>qual</b>ity; <b>rewa</b>rds <b>putt</b>ing <b>t</b>he <b>be</b>st <b>ite</b>ms <b>fir</b>st), **hit rate** (<b>w</b>as <b>a</b>ny <b>rele</b>vant <b>res</b>ult <b>i</b>n <b>t</b>he <b>t</b>op <b>k</b>): <b>us</b>ed <b>f</b>or <b>sea</b>rch, <b>recommen</b>dations <b>a</b>nd RAG <b>retri</b>eval.

**Example.** <b>A</b> <b>que</b>ry <b>h</b>as 3 <b>rele</b>vant <b>docum</b>ents. <b>T</b>he <b>t</b>op 5 <b>resu</b>lts <b>cont</b>ain 2 <b>o</b>f <b>th</b>em. <b>Preci</b>sion@5 = 2/5 = 0.4; <b>rec</b>all@5 = 2/3 ≈ 0.67. <b>I</b>f <b>t</b>he <b>fir</b>st <b>rele</b>vant <b>o</b>ne <b>i</b>s <b>a</b>t <b>ra</b>nk 2, <b>i</b>ts <b>recip</b>rocal <b>ra</b>nk <b>i</b>s 0.5.

**Where it shows up in AWS.** <b>Bedr</b>ock <b>Knowl</b>edge <b>Ba</b>se <b>retri</b>eval <b>evalu</b>ation, <b>Person</b>alize <b>metr</b>ics, <b>Mod</b>el <b>Moni</b>tor <b>feat</b>ure <b>attrib</b>ution <b>dri</b>ft (NDCG), OpenSearch <b>relev</b>ance <b>tun</b>ing.

### NLP and generation metrics
**What it is.**
- **Bilingual Evaluation Understudy (BLEU)**: <b>n</b>-<b>gr</b>am <b>over</b>lap <b>wi</b>th <b>refer</b>ence <b>transl</b>ations (<b>preci</b>sion-<b>orie</b>nted; <b>transl</b>ation).
- **Recall-Oriented Understudy for Gisting Evaluation [ROUGE]** (ROUGE-1/2/<b>L</b>): <b>over</b>lap <b>wi</b>th <b>refer</b>ence <b>te</b>xt (<b>rec</b>all-<b>orie</b>nted; **summarization**).
- **BERTScore**: <b>sema</b>ntic <b>simil</b>arity <b>usi</b>ng <b>conte</b>xtual <b>embed</b>dings (<b>capt</b>ures <b>paraph</b>rases).
- **Semantic similarity**: <b>cos</b>ine <b>simil</b>arity <b>betw</b>een <b>embed</b>dings <b>o</b>f <b>out</b>put <b>a</b>nd <b>refer</b>ence.
- **Perplexity**: <b>h</b>ow <b>surpr</b>ised <b>a</b> <b>lang</b>uage <b>mod</b>el <b>i</b>s <b>b</b>y <b>te</b>xt (<b>low</b>er <b>i</b>s <b>bet</b>ter; <b>intri</b>nsic LM <b>qual</b>ity).
- **Exact match**, **F1** <b>f</b>or QA.
- **LLM-as-a-judge**: <b>a</b> <b>str</b>ong <b>mod</b>el <b>sco</b>res <b>outp</b>uts <b>o</b>n <b>crit</b>eria (<b>correc</b>tness, <b>helpfu</b>lness, <b>faithf</b>ulness, <b>harmfu</b>lness) <b>wi</b>th <b>a</b> <b>rub</b>ric.
- **Human evaluation**: <b>peo</b>ple <b>ra</b>te <b>o</b>r <b>comp</b>are <b>outp</b>uts (<b>go</b>ld <b>stan</b>dard, <b>sl</b>ow <b>a</b>nd <b>expen</b>sive).

**Example.** <b>Refer</b>ence <b>summ</b>ary "<b>t</b>he <b>c</b>at <b>s</b>at <b>o</b>n <b>t</b>he <b>m</b>at" <b>v</b>s <b>out</b>put "<b>a</b> <b>c</b>at <b>w</b>as <b>sitt</b>ing <b>o</b>n <b>a</b> <b>m</b>at": ROUGE/BLEU <b>gi</b>ve <b>a</b> <b>mod</b>est <b>sco</b>re (<b>f</b>ew <b>exa</b>ct <b>wo</b>rd <b>matc</b>hes) <b>b</b>ut BERTScore <b>a</b>nd <b>a</b> <b>jud</b>ge <b>mod</b>el <b>ra</b>te <b>i</b>t <b>a</b>s <b>nea</b>rly <b>ident</b>ical <b>i</b>n <b>mean</b>ing.

**Where it shows up in AWS.** <b>Bedr</b>ock <b>mod</b>el <b>evalu</b>ation <b>jo</b>bs (<b>autom</b>atic <b>metr</b>ics, LLM-<b>a</b>s-<b>a</b>-<b>jud</b>ge, <b>hum</b>an <b>work</b>ers), SageMaker <b>Clar</b>ify `fmeval`.

### RAG-specific metrics
**What it is.** **Context relevance/precision** (<b>retri</b>eved <b>chu</b>nks <b>a</b>re <b>rele</b>vant), **context recall/coverage** (<b>a</b>ll <b>nee</b>ded <b>in</b>fo <b>retri</b>eved), **faithfulness/groundedness** (<b>ans</b>wer <b>suppo</b>rted <b>b</b>y <b>retri</b>eved <b>cont</b>ext, <b>n</b>o <b>halluci</b>nation), **answer relevance/correctness**, **citation accuracy**. <b>Th</b>ey <b>sepa</b>rate "<b>d</b>id <b>w</b>e <b>fet</b>ch <b>t</b>he <b>rig</b>ht <b>pass</b>ages?" <b>fr</b>om "<b>d</b>id <b>t</b>he <b>mod</b>el <b>u</b>se <b>th</b>em <b>hone</b>stly?".

**Example.** <b>A</b> <b>b</b>ot <b>answ</b>ers "30 <b>da</b>ys <b>ref</b>und" <b>b</b>ut <b>t</b>he <b>retri</b>eved <b>pol</b>icy <b>sa</b>ys 14 <b>da</b>ys. <b>Cont</b>ext <b>relev</b>ance <b>i</b>s <b>fi</b>ne (<b>rig</b>ht <b>docu</b>ment), <b>faithf</b>ulness <b>i</b>s <b>po</b>or (<b>ans</b>wer <b>contra</b>dicts <b>t</b>he <b>sou</b>rce).

**Where it shows up in AWS.** <b>Bedr</b>ock <b>Knowl</b>edge <b>Ba</b>se <b>evalu</b>ation <b>jo</b>bs (<b>retr</b>ieve-<b>on</b>ly <b>a</b>nd <b>retr</b>ieve-<b>a</b>nd-<b>gene</b>rate), <b>Guard</b>rails <b>conte</b>xtual <b>groun</b>ding <b>che</b>cks.

---

## Generative AI concepts

### Foundation model and LLM
**What it is.** <b>A</b> **foundation model (FM)** <b>i</b>s <b>a</b> <b>lar</b>ge <b>mod</b>el <b>p</b>re-<b>trai</b>ned <b>o</b>n <b>bro</b>ad <b>da</b>ta <b>a</b>nd <b>adapt</b>able <b>t</b>o <b>ma</b>ny <b>tas</b>ks; <b>a</b>n **LLM** <b>i</b>s <b>a</b> <b>te</b>xt FM. **Multimodal** <b>mod</b>els <b>acc</b>ept/<b>prod</b>uce <b>seve</b>ral <b>typ</b>es (<b>te</b>xt, <b>ima</b>ge, <b>aud</b>io, <b>vid</b>eo). <b>Inst</b>ead <b>o</b>f <b>o</b>ne <b>mod</b>el <b>p</b>er <b>ta</b>sk, <b>y</b>ou <b>ha</b>ve <b>o</b>ne <b>gene</b>ral <b>mod</b>el <b>stee</b>red <b>b</b>y <b>prom</b>pts <b>o</b>r <b>ligh</b>tly <b>custo</b>mized.

**Example.** <b>T</b>he <b>sa</b>me <b>mod</b>el <b>c</b>an <b>summa</b>rize <b>a</b>n <b>ema</b>il, <b>trans</b>late <b>i</b>t, <b>wri</b>te <b>co</b>de, <b>a</b>nd <b>desc</b>ribe <b>a</b>n <b>atta</b>ched <b>pict</b>ure.

**Where it shows up in AWS.** <b>Ama</b>zon <b>Bedr</b>ock (<b>No</b>va, <b>Tit</b>an, <b>Cla</b>ude, <b>Lla</b>ma, <b>Mist</b>ral, <b>Coh</b>ere <b>a</b>nd <b>mo</b>re), SageMaker JumpStart (<b>op</b>en <b>mod</b>els), <b>Bedr</b>ock <b>Market</b>place.

### Tokens and context window
**What it is.** <b>Mod</b>els <b>re</b>ad/<b>wri</b>te **tokens** (<b>wo</b>rd <b>pie</b>ces). <b>T</b>he **context window** <b>i</b>s <b>t</b>he <b>m</b>ax <b>tok</b>ens <b>p</b>er <b>requ</b>est (<b>inp</b>ut + <b>out</b>put). <b>Co</b>st <b>a</b>nd <b>late</b>ncy <b>sca</b>le <b>wi</b>th <b>tok</b>ens. <b>A</b> <b>tok</b>en <b>i</b>s <b>roug</b>hly ¾ <b>o</b>f <b>a</b>n <b>Engl</b>ish <b>wo</b>rd; "<b>unbeli</b>evable" <b>mig</b>ht <b>b</b>e 3 <b>tok</b>ens.

**Example.** <b>A</b> 200,000-<b>tok</b>en <b>cont</b>ext <b>win</b>dow <b>c</b>an <b>ho</b>ld <b>abo</b>ut <b>a</b> 300-<b>pa</b>ge <b>bo</b>ok; <b>a</b> 4,000-<b>tok</b>en <b>win</b>dow <b>hol</b>ds <b>a</b> <b>f</b>ew <b>pag</b>es. <b>Pro</b>mpt + <b>retri</b>eved <b>docum</b>ents + <b>ans</b>wer <b>mu</b>st <b>a</b>ll <b>f</b>it.

**Where it shows up in AWS.** <b>Bedr</b>ock <b>pric</b>ing (<b>p</b>er 1,000 <b>inp</b>ut/<b>out</b>put <b>tok</b>ens), `InputTokenCount`/`OutputTokenCount` <b>metr</b>ics, `maxTokens`, <b>quo</b>tas <b>i</b>n <b>tok</b>ens <b>p</b>er <b>min</b>ute, <b>chu</b>nk <b>siz</b>es <b>i</b>n <b>Knowl</b>edge <b>Bas</b>es.

### Inference parameters
**What it is.** **Temperature** (<b>rando</b>mness; <b>l</b>ow = <b>determi</b>nistic), **top-p** (<b>nucl</b>eus <b>samp</b>ling: <b>cho</b>ose <b>fr</b>om <b>t</b>he <b>smal</b>lest <b>s</b>et <b>o</b>f <b>tok</b>ens <b>who</b>se <b>probabi</b>lities <b>a</b>dd <b>t</b>o <b>p</b>), **top-k** (<b>cho</b>ose <b>fr</b>om <b>t</b>he <b>k</b> <b>mo</b>st <b>lik</b>ely <b>tok</b>ens), **max tokens**, **stop sequences** (<b>te</b>xt <b>th</b>at <b>en</b>ds <b>gener</b>ation).

**Example.** <b>Extra</b>cting <b>da</b>ta <b>in</b>to JSON: <b>temper</b>ature 0. <b>Brainst</b>orming <b>slog</b>ans: <b>temper</b>ature 0.9.

**Where it shows up in AWS.** <b>Bedr</b>ock `Converse`/`InvokeModel` `inferenceConfig` <b>fie</b>lds; <b>Pro</b>mpt <b>Manag</b>ement <b>sto</b>res <b>th</b>em <b>wi</b>th <b>t</b>he <b>pro</b>mpt; <b>Bedr</b>ock <b>fi</b>ne-<b>tun</b>ing <b>da</b>ta <b>mu</b>st <b>resp</b>ect <b>tok</b>en <b>lim</b>its.

### Prompt engineering
**What it is.** <b>Desig</b>ning <b>inp</b>uts: <b>instru</b>ctions, **system prompt**, **zero-shot** (<b>n</b>o <b>exam</b>ples), **few-shot** (<b>exam</b>ples <b>i</b>n <b>t</b>he <b>pro</b>mpt), **chain-of-thought** (<b>st</b>ep-<b>b</b>y-<b>st</b>ep <b>reaso</b>ning), <b>out</b>put <b>for</b>mat <b>constr</b>aints (JSON), <b>ro</b>le <b>promp</b>ting, <b>templ</b>ates <b>wi</b>th <b>varia</b>bles. **Prompt management** = <b>versi</b>oning <b>a</b>nd <b>test</b>ing <b>prom</b>pts <b>li</b>ke <b>co</b>de.

**Example.** "<b>Clas</b>sify <b>t</b>he <b>senti</b>ment <b>a</b>s <b>posi</b>tive/<b>nega</b>tive/<b>neut</b>ral. <b>Exam</b>ples: '<b>Gre</b>at!' → <b>posi</b>tive; '<b>Awf</b>ul' → <b>nega</b>tive. <b>Te</b>xt: '<b>I</b>t <b>w</b>as <b>ok</b>ay.' →".

**Where it shows up in AWS.** <b>Bedr</b>ock <b>playgr</b>ounds, <b>Bedr</b>ock <b>Pro</b>mpt <b>Manag</b>ement (<b>varia</b>bles, <b>vari</b>ants, <b>vers</b>ions), <b>Pro</b>mpt <b>Flo</b>ws, <b>pro</b>mpt <b>optimi</b>zation.

### Embeddings and vector databases
**What it is.** <b>A</b>n **embedding model** <b>tur</b>ns <b>te</b>xt/<b>ima</b>ges <b>in</b>to <b>vect</b>ors <b>captu</b>ring <b>mean</b>ing; <b>simi</b>lar <b>ite</b>ms <b>a</b>re <b>clo</b>se (<b>cos</b>ine <b>simil</b>arity). <b>A</b> **vector database/index** <b>fin</b>ds <b>near</b>est <b>neigh</b>bors <b>fa</b>st <b>usi</b>ng **approximate nearest neighbor (ANN)** <b>inde</b>xes <b>su</b>ch <b>a</b>s **Hierarchical Navigable Small World [HNSW]** (<b>gra</b>ph-<b>bas</b>ed, <b>fa</b>st, <b>mem</b>ory <b>hea</b>vy) <b>o</b>r **Inverted File index [IVF]** (<b>clust</b>ered).

**Example.** "<b>ref</b>und <b>pol</b>icy" <b>a</b>nd "<b>h</b>ow <b>d</b>o <b>I</b> <b>g</b>et <b>m</b>y <b>mon</b>ey <b>ba</b>ck" <b>ha</b>ve <b>vect</b>ors <b>th</b>at <b>a</b>re <b>clo</b>se <b>toge</b>ther <b>ev</b>en <b>tho</b>ugh <b>th</b>ey <b>sha</b>re <b>n</b>o <b>wor</b>ds, <b>s</b>o <b>a</b> <b>sea</b>rch <b>fin</b>ds <b>t</b>he <b>pol</b>icy.

**Where it shows up in AWS.** <b>Tit</b>an <b>Te</b>xt <b>Embed</b>dings V2, <b>Coh</b>ere <b>Emb</b>ed, <b>No</b>va <b>multi</b>modal <b>embed</b>dings; <b>sto</b>res: OpenSearch (<b>k</b>-NN), <b>Aur</b>ora/RDS <b>pgve</b>ctor, S3 <b>Vect</b>ors, MemoryDB, <b>Nept</b>une <b>Analy</b>tics, DocumentDB.

### RAG
**What it is.** **Retrieval-Augmented Generation**: <b>retr</b>ieve <b>rele</b>vant <b>chu</b>nks <b>fr</b>om <b>yo</b>ur <b>da</b>ta <b>a</b>nd <b>p</b>ut <b>th</b>em <b>i</b>n <b>t</b>he <b>pro</b>mpt <b>s</b>o <b>answ</b>ers <b>a</b>re <b>grou</b>nded <b>a</b>nd <b>curr</b>ent, <b>with</b>out <b>retra</b>ining. <b>Pipe</b>line: <b>ing</b>est → **chunk** → <b>emb</b>ed → <b>ind</b>ex → <b>retr</b>ieve (<b>vec</b>tor, <b>keyw</b>ord <b>o</b>r **hybrid**) → <b>opti</b>onal **rerank** → <b>gene</b>rate <b>wi</b>th <b>citat</b>ions. <b>A</b>n <b>op</b>en-<b>bo</b>ok <b>ex</b>am <b>rat</b>her <b>th</b>an <b>a</b> <b>clo</b>sed-<b>bo</b>ok <b>o</b>ne.

**Example.** <b>Ques</b>tion: "<b>Wh</b>at <b>i</b>s <b>o</b>ur <b>pare</b>ntal <b>lea</b>ve <b>pol</b>icy?" <b>T</b>he <b>sys</b>tem <b>retri</b>eves <b>t</b>he 3 <b>mo</b>st <b>rele</b>vant HR <b>pass</b>ages <b>a</b>nd <b>tel</b>ls <b>t</b>he <b>mod</b>el "<b>ans</b>wer <b>usi</b>ng <b>on</b>ly <b>the</b>se", <b>th</b>en <b>retu</b>rns <b>t</b>he <b>ans</b>wer <b>wi</b>th <b>citat</b>ions.

**Where it shows up in AWS.** <b>Bedr</b>ock <b>Knowl</b>edge <b>Bas</b>es (`Retrieve`, `RetrieveAndGenerate`), <b>cus</b>tom <b>pipel</b>ines <b>wi</b>th OpenSearch/<b>pgve</b>ctor, <b>Bedr</b>ock <b>Flo</b>ws, <b>Age</b>nts <b>wi</b>th <b>knowl</b>edge <b>bas</b>es.

### Chunking
**What it is.** <b>Split</b>ting <b>docum</b>ents <b>in</b>to <b>pie</b>ces <b>f</b>or <b>retri</b>eval: **fixed-size** <b>wi</b>th <b>over</b>lap, **semantic** (<b>b</b>y <b>mean</b>ing <b>shi</b>fts), **hierarchical** (<b>sma</b>ll <b>chu</b>nks <b>f</b>or <b>sea</b>rch, <b>par</b>ent <b>chu</b>nks <b>f</b>or <b>cont</b>ext), <b>docu</b>ment-<b>struc</b>ture-<b>awa</b>re (<b>head</b>ings, <b>tab</b>les). <b>T</b>oo <b>b</b>ig = <b>dilu</b>ted <b>relev</b>ance; <b>t</b>oo <b>sma</b>ll = <b>miss</b>ing <b>cont</b>ext.

**Example.** <b>A</b> 40-<b>pa</b>ge <b>man</b>ual <b>spl</b>it <b>in</b>to ~300-<b>tok</b>en <b>chu</b>nks <b>wi</b>th 10% <b>over</b>lap <b>s</b>o <b>sente</b>nces <b>c</b>ut <b>a</b>t <b>t</b>he <b>boun</b>dary <b>app</b>ear <b>i</b>n <b>bo</b>th <b>neighb</b>ouring <b>chu</b>nks.

**Where it shows up in AWS.** <b>Knowl</b>edge <b>Bas</b>es <b>chun</b>king <b>opti</b>ons (<b>defa</b>ult ~300 <b>tok</b>ens, <b>fix</b>ed, <b>hierar</b>chical, <b>sema</b>ntic, <b>no</b>ne, <b>cus</b>tom <b>Lam</b>bda).

### Reranking
**What it is.** <b>A</b> <b>sec</b>ond <b>mod</b>el <b>r</b>e-<b>sco</b>res <b>retri</b>eved <b>candi</b>dates <b>agai</b>nst <b>t</b>he <b>que</b>ry <b>t</b>o <b>p</b>ut <b>t</b>he <b>mo</b>st <b>rele</b>vant <b>fir</b>st (<b>impr</b>oves <b>preci</b>sion). <b>T</b>he <b>fir</b>st-<b>sta</b>ge <b>sea</b>rch <b>i</b>s <b>fa</b>st <b>b</b>ut <b>rou</b>gh; <b>t</b>he <b>rera</b>nker <b>i</b>s <b>slo</b>wer <b>b</b>ut <b>mo</b>re <b>accu</b>rate, <b>s</b>o <b>i</b>t <b>on</b>ly <b>se</b>es <b>t</b>he <b>t</b>op <b>candi</b>dates.

**Example.** <b>Retr</b>ieve 50 <b>chu</b>nks <b>b</b>y <b>vec</b>tor <b>sea</b>rch, <b>rer</b>ank <b>th</b>em, <b>se</b>nd <b>on</b>ly <b>t</b>he <b>be</b>st 5 <b>t</b>o <b>t</b>he LLM: <b>bet</b>ter <b>answ</b>ers <b>a</b>nd <b>few</b>er <b>tok</b>ens.

**Where it shows up in AWS.** <b>Ama</b>zon <b>Rer</b>ank <b>a</b>nd <b>Coh</b>ere <b>Rer</b>ank <b>o</b>n <b>Bedr</b>ock; <b>Knowl</b>edge <b>Bas</b>es <b>reran</b>king <b>configu</b>ration.

### Model customization options
**What it is.** <b>Fr</b>om <b>chea</b>pest <b>t</b>o <b>mo</b>st <b>invo</b>lved: **prompt engineering** → **RAG** → **fine-tuning** (<b>super</b>vised <b>trai</b>ning <b>o</b>n <b>labe</b>led <b>pro</b>mpt/<b>resp</b>onse <b>pai</b>rs <b>t</b>o <b>cha</b>nge <b>sty</b>le/<b>ta</b>sk <b>beha</b>vior) → **continued pre-training** (<b>unlab</b>eled <b>dom</b>ain <b>te</b>xt <b>t</b>o <b>tea</b>ch <b>dom</b>ain <b>knowl</b>edge/<b>vocab</b>ulary) → **distillation** (<b>tra</b>in <b>a</b> <b>smal</b>ler "<b>stud</b>ent" <b>mod</b>el <b>o</b>n <b>a</b> <b>lar</b>ger "<b>teac</b>her" <b>mod</b>el's <b>outp</b>uts <b>f</b>or <b>low</b>er <b>co</b>st/<b>late</b>ncy) → <b>trai</b>ning <b>fr</b>om <b>scra</b>tch. **Parameter-Efficient Fine-Tuning (PEFT)/LoRA** <b>fi</b>ne-<b>tun</b>es <b>a</b> <b>sma</b>ll <b>s</b>et <b>o</b>f <b>add</b>ed <b>weig</b>hts (<b>chea</b>per, <b>le</b>ss <b>forge</b>tting).

**Example.** <b>Supp</b>ort <b>b</b>ot <b>sou</b>nds <b>o</b>ff-<b>bra</b>nd → <b>t</b>ry <b>prom</b>pts <b>fir</b>st; <b>nee</b>ds <b>fre</b>sh <b>pol</b>icy <b>fac</b>ts → RAG; <b>nee</b>ds <b>a</b> <b>consi</b>stent <b>to</b>ne <b>a</b>nd <b>for</b>mat → <b>fi</b>ne-<b>tu</b>ne; <b>nee</b>ds <b>leg</b>al <b>jar</b>gon <b>fr</b>om 10 GB <b>o</b>f <b>unlab</b>eled <b>te</b>xt → <b>conti</b>nued <b>p</b>re-<b>trai</b>ning; <b>t</b>oo <b>sl</b>ow/<b>expen</b>sive → <b>dist</b>ill.

**Where it shows up in AWS.** <b>Bedr</b>ock <b>mod</b>el <b>customi</b>zation (<b>fi</b>ne-<b>tun</b>ing, <b>conti</b>nued <b>p</b>re-<b>trai</b>ning, <b>distil</b>lation), SageMaker JumpStart/HyperPod, <b>Bedr</b>ock <b>Cus</b>tom <b>Mod</b>el <b>Imp</b>ort.

### Hallucination
**What it is.** <b>Confi</b>dent <b>b</b>ut <b>fal</b>se <b>mod</b>el <b>out</b>put. <b>Red</b>uce <b>wi</b>th RAG, <b>groun</b>ding <b>che</b>cks, <b>low</b>er <b>temper</b>ature, <b>citat</b>ions, <b>guard</b>rails, <b>evalu</b>ation. <b>T</b>he <b>mod</b>el <b>prod</b>uces <b>plaus</b>ible-<b>soun</b>ding <b>te</b>xt, <b>n</b>ot <b>guara</b>nteed <b>fac</b>ts.

**Example.** <b>Ask</b>ed <b>f</b>or <b>a</b> <b>n</b>on-<b>exis</b>tent <b>l</b>aw, <b>t</b>he <b>mod</b>el <b>inve</b>nts <b>a</b> <b>cita</b>tion <b>wi</b>th <b>a</b> <b>convi</b>ncing <b>ca</b>se <b>num</b>ber.

**Where it shows up in AWS.** <b>Bedr</b>ock <b>Guard</b>rails <b>conte</b>xtual <b>groun</b>ding <b>che</b>cks <b>a</b>nd <b>Autom</b>ated <b>Reaso</b>ning <b>che</b>cks; <b>Knowl</b>edge <b>Ba</b>se <b>faithf</b>ulness <b>evalu</b>ation.

### AI agents
**What it is.** <b>Syst</b>ems <b>whe</b>re <b>a</b> <b>mod</b>el <b>pla</b>ns <b>a</b>nd <b>cal</b>ls **tools** (<b>Applic</b>ation <b>Progra</b>mming <b>Inter</b>faces [APIs], <b>co</b>de, <b>sea</b>rch) <b>ov</b>er <b>mult</b>iple <b>ste</b>ps, <b>keep</b>ing **state/memory**, <b>somet</b>imes <b>wi</b>th <b>mult</b>iple <b>cooper</b>ating <b>age</b>nts. <b>Proto</b>cols: **MCP** (<b>Mod</b>el <b>Cont</b>ext <b>Prot</b>ocol: <b>age</b>nt ↔ <b>too</b>ls/<b>da</b>ta) <b>a</b>nd **A2A** (<b>Age</b>nt-<b>t</b>o-<b>Age</b>nt: <b>age</b>nt ↔ <b>age</b>nt <b>communi</b>cation).

**Example.** "<b>Reb</b>ook <b>m</b>y <b>fli</b>ght": <b>t</b>he <b>age</b>nt <b>sear</b>ches <b>flig</b>hts, <b>che</b>cks <b>pol</b>icy, <b>cal</b>ls <b>t</b>he <b>book</b>ing API, <b>as</b>ks <b>f</b>or <b>confir</b>mation, <b>ema</b>ils <b>t</b>he <b>rece</b>ipt.

**Where it shows up in AWS.** <b>Ama</b>zon <b>Bedr</b>ock <b>Age</b>nts, <b>Bedr</b>ock AgentCore (<b>Runt</b>ime, <b>Gate</b>way, <b>Iden</b>tity, <b>Mem</b>ory, <b>Observa</b>bility), <b>Stra</b>nds <b>Age</b>nts, <b>St</b>ep <b>Funct</b>ions <b>f</b>or <b>lo</b>ng <b>workf</b>lows.

### Responsible AI
**What it is.** <b>Fair</b>ness, <b>explain</b>ability, <b>priv</b>acy, <b>saf</b>ety, <b>robus</b>tness, <b>transp</b>arency, <b>gover</b>nance. <b>Too</b>ls: <b>bi</b>as <b>metr</b>ics, <b>explan</b>ations (SHAP), <b>guard</b>rails, <b>mod</b>el <b>car</b>ds, <b>hum</b>an <b>rev</b>iew.

**Example.** <b>A</b> <b>lend</b>ing <b>mod</b>el <b>i</b>s <b>audi</b>ted <b>f</b>or <b>diffe</b>rent <b>appr</b>oval <b>rat</b>es <b>b</b>y <b>gen</b>der, <b>ea</b>ch <b>den</b>ial <b>c</b>an <b>b</b>e <b>expla</b>ined, <b>pers</b>onal <b>da</b>ta <b>i</b>s <b>mas</b>ked, <b>a</b>nd <b>a</b> <b>hum</b>an <b>revi</b>ews <b>l</b>ow-<b>confi</b>dence <b>cas</b>es.

**Where it shows up in AWS.** SageMaker <b>Clar</b>ify, <b>Mod</b>el <b>Car</b>ds, <b>Bedr</b>ock <b>Guard</b>rails, <b>Ama</b>zon <b>Augme</b>nted AI (A2I), <b>Mod</b>el <b>Moni</b>tor <b>bi</b>as <b>dri</b>ft.

---

## Explainability

### SHAP
**What it is.** **SHapley Additive exPlanations**: <b>assi</b>gns <b>ea</b>ch <b>feat</b>ure <b>a</b> <b>contri</b>bution <b>t</b>o <b>a</b> <b>predi</b>ction (<b>fr</b>om <b>ga</b>me <b>the</b>ory: <b>h</b>ow <b>t</b>o <b>fai</b>rly <b>spl</b>it <b>a</b> <b>te</b>am <b>pri</b>ze <b>amo</b>ng <b>play</b>ers). **Global** <b>explan</b>ations (<b>whi</b>ch <b>feat</b>ures <b>mat</b>ter <b>over</b>all) <b>a</b>nd **local** <b>on</b>es (<b>w</b>hy <b>th</b>is <b>predi</b>ction). SageMaker <b>Clar</b>ify <b>us</b>es SHAP.

**Example.** <b>Lo</b>an <b>den</b>ied: SHAP <b>sho</b>ws `late_payments` <b>pus</b>hed <b>t</b>he <b>sco</b>re <b>do</b>wn 0.25, `income` <b>do</b>wn 0.10, `credit_history_years` <b>u</b>p 0.08 <b>ver</b>sus <b>t</b>he <b>aver</b>age <b>appli</b>cant.

**Where it shows up in AWS.** SageMaker <b>Clar</b>ify <b>explain</b>ability (<b>offl</b>ine <b>jo</b>bs <b>a</b>nd <b>onl</b>ine <b>explain</b>ability <b>o</b>n <b>endpo</b>ints), <b>Mod</b>el <b>Moni</b>tor <b>feat</b>ure <b>attrib</b>ution <b>dri</b>ft.

### Partial dependence plots
**What it is.** <b>Sh</b>ow <b>h</b>ow <b>predic</b>tions <b>cha</b>nge <b>a</b>s <b>o</b>ne <b>feat</b>ure <b>var</b>ies, <b>avera</b>ging <b>oth</b>ers. <b>A</b> <b>w</b>ay <b>t</b>o <b>s</b>ee <b>t</b>he <b>mod</b>el's <b>over</b>all <b>resp</b>onse <b>t</b>o <b>o</b>ne <b>inp</b>ut.

**Example.** <b>A</b> <b>pl</b>ot <b>o</b>f <b>predi</b>cted <b>hou</b>se <b>pri</b>ce <b>v</b>s `size_sqm` <b>ris</b>ing <b>stee</b>ply <b>t</b>o 100 <b>s</b>qm <b>th</b>en <b>flatt</b>ening.

**Where it shows up in AWS.** SageMaker <b>Clar</b>ify <b>explain</b>ability <b>repo</b>rts.

---

## MLOps concepts

### MLOps
**What it is.** DevOps <b>pract</b>ices <b>f</b>or ML: <b>versi</b>oned <b>da</b>ta/<b>co</b>de/<b>mod</b>els, <b>autom</b>ated <b>pipel</b>ines (<b>proc</b>ess → <b>tra</b>in → <b>eval</b>uate → <b>regi</b>ster → <b>dep</b>loy), <b>Conti</b>nuous <b>Integr</b>ation / <b>Conti</b>nuous <b>Deli</b>very (CI/CD), <b>monit</b>oring <b>a</b>nd <b>retra</b>ining. <b>T</b>he <b>go</b>al <b>i</b>s <b>t</b>o <b>tu</b>rn <b>a</b> <b>note</b>book <b>exper</b>iment <b>in</b>to <b>a</b> <b>reli</b>able, <b>repea</b>table <b>produ</b>ction <b>sys</b>tem.

**Example.** <b>A</b> <b>n</b>ew <b>da</b>ta <b>fi</b>le <b>lan</b>ds <b>i</b>n S3 → <b>a</b> <b>pipe</b>line <b>retr</b>ains, <b>evalu</b>ates, <b>a</b>nd <b>on</b>ly <b>i</b>f <b>t</b>he <b>n</b>ew <b>mod</b>el <b>bea</b>ts <b>t</b>he <b>curr</b>ent <b>o</b>ne <b>i</b>s <b>i</b>t <b>regis</b>tered <b>a</b>nd <b>depl</b>oyed <b>gradu</b>ally.

**Where it shows up in AWS.** SageMaker <b>Pipel</b>ines, <b>Mod</b>el <b>Regi</b>stry, <b>Proj</b>ects, CodePipeline/CodeBuild, EventBridge, <b>Mod</b>el <b>Moni</b>tor.

### Experiment tracking
**What it is.** <b>Recor</b>ding <b>ea</b>ch <b>r</b>un's <b>co</b>de, <b>da</b>ta <b>vers</b>ion, <b>hyperpar</b>ameters, <b>metr</b>ics <b>a</b>nd <b>artif</b>acts <b>s</b>o <b>resu</b>lts <b>a</b>re <b>reprod</b>ucible <b>a</b>nd <b>compa</b>rable (MLflow). <b>A</b> <b>l</b>ab <b>note</b>book <b>f</b>or ML.

**Example.** 200 <b>tun</b>ing <b>ru</b>ns <b>log</b>ged; <b>y</b>ou <b>fil</b>ter <b>t</b>o <b>t</b>he <b>r</b>un <b>wi</b>th <b>t</b>he <b>be</b>st <b>valid</b>ation AUC <b>a</b>nd <b>s</b>ee <b>exac</b>tly <b>whi</b>ch <b>da</b>ta <b>a</b>nd <b>sett</b>ings <b>prod</b>uced <b>i</b>t.

**Where it shows up in AWS.** MLflow <b>o</b>n SageMaker AI (<b>mana</b>ged <b>trac</b>king <b>serv</b>ers), SageMaker <b>Experi</b>ments (<b>old</b>er), ML <b>Line</b>age <b>Trac</b>king.

### Model registry
**What it is.** <b>Cata</b>log <b>o</b>f <b>mod</b>el <b>vers</b>ions <b>wi</b>th <b>meta</b>data, <b>metr</b>ics, <b>appr</b>oval <b>sta</b>tus <b>a</b>nd <b>line</b>age; <b>deploy</b>ments <b>pu</b>ll <b>appr</b>oved <b>vers</b>ions. <b>Li</b>ke <b>a</b>n <b>a</b>pp <b>sto</b>re <b>wi</b>th <b>a</b> <b>rev</b>iew <b>st</b>ep.

**Example.** `churn-model` <b>vers</b>ion 7 <b>i</b>s "<b>Appr</b>oved"; <b>vers</b>ion 8 <b>i</b>s "PendingManualApproval" <b>unt</b>il <b>a</b> <b>revi</b>ewer <b>sig</b>ns <b>o</b>ff.

**Where it shows up in AWS.** SageMaker <b>Mod</b>el <b>Regi</b>stry (<b>mod</b>el <b>pack</b>age <b>gro</b>ups <b>a</b>nd <b>vers</b>ions; <b>appr</b>oval <b>sta</b>tus <b>chan</b>ges <b>trig</b>ger EventBridge), MLflow <b>Mod</b>el <b>Regi</b>stry.

### Drift
**What it is.**
- **Data drift**: <b>inp</b>ut <b>distri</b>bution <b>chan</b>ges <b>fr</b>om <b>trai</b>ning <b>da</b>ta.
- **Concept drift**: <b>relati</b>onship <b>betw</b>een <b>inp</b>uts <b>a</b>nd <b>tar</b>get <b>chan</b>ges (<b>fra</b>ud <b>patt</b>erns <b>evo</b>lve).
- **Model quality drift**: <b>accu</b>racy <b>dro</b>ps (<b>nee</b>ds <b>gro</b>und-<b>tru</b>th <b>lab</b>els).
- **Bias drift** <b>a</b>nd **feature attribution drift**: <b>fair</b>ness <b>o</b>r <b>feat</b>ure <b>impor</b>tance <b>shi</b>fts.

**Example.** <b>A</b> <b>mod</b>el <b>trai</b>ned <b>o</b>n <b>p</b>re-2020 <b>shop</b>ping <b>beha</b>vior <b>mee</b>ts <b>ve</b>ry <b>diffe</b>rent <b>po</b>st-2020 <b>patt</b>erns: <b>inp</b>uts <b>shi</b>ft (<b>da</b>ta <b>dri</b>ft) <b>a</b>nd <b>wh</b>at <b>pred</b>icts <b>purc</b>hase <b>chan</b>ges (<b>conc</b>ept <b>dri</b>ft).

**Where it shows up in AWS.** SageMaker <b>Mod</b>el <b>Moni</b>tor (<b>da</b>ta <b>qual</b>ity, <b>mod</b>el <b>qual</b>ity, <b>bi</b>as <b>dri</b>ft, <b>feat</b>ure <b>attrib</b>ution <b>dri</b>ft) <b>wi</b>th <b>basel</b>ines <b>a</b>nd <b>sched</b>ules; <b>ala</b>rms <b>t</b>o EventBridge <b>t</b>o <b>trig</b>ger <b>retra</b>ining.

### Online vs offline evaluation
**What it is.** **Offline**: <b>metr</b>ics <b>o</b>n <b>he</b>ld-<b>o</b>ut <b>da</b>ta <b>bef</b>ore <b>deplo</b>yment. **Online**: <b>produ</b>ction <b>beha</b>vior <b>v</b>ia **A/B testing** (<b>spl</b>it <b>li</b>ve <b>traf</b>fic <b>betw</b>een <b>vari</b>ants), **shadow testing** (<b>n</b>ew <b>mod</b>el <b>ge</b>ts <b>a</b> <b>co</b>py <b>o</b>f <b>traf</b>fic, <b>respo</b>nses <b>n</b>ot <b>retu</b>rned <b>t</b>o <b>use</b>rs), <b>can</b>ary <b>rele</b>ases (<b>a</b> <b>sma</b>ll <b>sha</b>re <b>o</b>f <b>traf</b>fic <b>fir</b>st).

**Example.** <b>Offl</b>ine AUC <b>sa</b>ys <b>mod</b>el <b>B</b> <b>i</b>s <b>bet</b>ter; <b>a</b>n <b>A</b>/<b>B</b> <b>te</b>st <b>th</b>en <b>sho</b>ws <b>B</b> <b>rea</b>lly <b>incre</b>ases <b>purch</b>ases <b>b</b>y 2%. <b>Sha</b>dow <b>test</b>ing <b>fir</b>st <b>conf</b>irms <b>B</b> <b>doe</b>sn't <b>cra</b>sh <b>o</b>n <b>re</b>al <b>requ</b>ests.

**Where it shows up in AWS.** SageMaker <b>produ</b>ction <b>vari</b>ants (<b>A</b>/<b>B</b>), <b>sha</b>dow <b>vari</b>ants, <b>deplo</b>yment <b>guard</b>rails (<b>can</b>ary/<b>lin</b>ear/<b>a</b>ll-<b>a</b>t-<b>on</b>ce <b>bl</b>ue/<b>gre</b>en), <b>Bedr</b>ock <b>evalu</b>ation <b>jo</b>bs.

### Inference modes
**What it is.** **Real-time** (<b>l</b>ow <b>late</b>ncy, <b>alw</b>ays-<b>o</b>n <b>endp</b>oint), **serverless** (<b>sca</b>les <b>t</b>o <b>ze</b>ro, <b>co</b>ld <b>sta</b>rts), **asynchronous** (<b>que</b>ue <b>lar</b>ge/<b>sl</b>ow <b>requ</b>ests, <b>resu</b>lts <b>t</b>o <b>Sim</b>ple <b>Stor</b>age <b>Serv</b>ice [S3]), **batch** (<b>offl</b>ine <b>scor</b>ing <b>o</b>f <b>who</b>le <b>data</b>sets). <b>Cho</b>ose <b>b</b>y <b>late</b>ncy <b>ne</b>ed, <b>payl</b>oad <b>si</b>ze <b>a</b>nd <b>traf</b>fic <b>patt</b>ern.

**Example.** <b>Ca</b>rd-<b>fra</b>ud <b>che</b>ck <b>a</b>t <b>chec</b>kout → <b>re</b>al-<b>ti</b>me; <b>nigh</b>tly <b>chu</b>rn <b>sco</b>res <b>f</b>or 50 <b>mill</b>ion <b>custo</b>mers → <b>bat</b>ch; 500 MB <b>vid</b>eo <b>anal</b>ysis → <b>asynch</b>ronous.

**Where it shows up in AWS.** SageMaker <b>re</b>al-<b>ti</b>me <b>endpo</b>ints, <b>serve</b>rless <b>infer</b>ence, <b>asynch</b>ronous <b>infer</b>ence, <b>bat</b>ch <b>trans</b>form; <b>Bedr</b>ock <b>o</b>n-<b>dem</b>and/<b>Provis</b>ioned <b>Throu</b>ghput/<b>bat</b>ch <b>infer</b>ence.

### Model compression
**What it is.** **Quantization** (<b>low</b>er-<b>preci</b>sion <b>weig</b>hts <b>su</b>ch <b>a</b>s 8-<b>b</b>it <b>inte</b>ger [INT8]/16-<b>b</b>it <b>floa</b>ting <b>poi</b>nt [FP16]), **pruning** (<b>rem</b>ove <b>weig</b>hts), **distillation**: <b>smal</b>ler, <b>fas</b>ter, <b>chea</b>per <b>mod</b>els. <b>Anal</b>ogy: <b>a</b> <b>low</b>er-<b>resol</b>ution <b>pho</b>to, <b>mu</b>ch <b>smal</b>ler, <b>sti</b>ll <b>recogn</b>izable.

**Example.** <b>A</b> 70B <b>mod</b>el <b>i</b>n 16-<b>b</b>it <b>nee</b>ds ~140 GB; <b>i</b>n 4-<b>b</b>it <b>abo</b>ut 35 GB, <b>whi</b>ch <b>fi</b>ts <b>o</b>n <b>f</b>ar <b>chea</b>per GPUs, <b>wi</b>th <b>a</b> <b>sma</b>ll <b>accu</b>racy <b>lo</b>ss.

**Where it shows up in AWS.** <b>Quanti</b>zation (AWQ, GPTQ, FP8) <b>i</b>n SageMaker LMI <b>conta</b>iners; <b>vec</b>tor <b>quanti</b>zation <b>i</b>n OpenSearch; <b>Bedr</b>ock <b>distil</b>lation; <b>Infer</b>entia <b>compil</b>ation.

### Distributed training
**What it is.** **Data parallel** (<b>ea</b>ch <b>Grap</b>hics <b>Proce</b>ssing <b>Un</b>it [GPU] <b>h</b>as <b>a</b> <b>fu</b>ll <b>mod</b>el <b>co</b>py <b>a</b>nd <b>tra</b>ins <b>o</b>n <b>diffe</b>rent <b>batc</b>hes; <b>gradi</b>ents <b>synchr</b>onized) <b>v</b>s **model parallel** (<b>mod</b>el <b>spl</b>it <b>acr</b>oss GPUs <b>beca</b>use <b>i</b>t <b>doe</b>sn't <b>f</b>it <b>i</b>n <b>o</b>ne). <b>Nee</b>ded <b>f</b>or <b>lar</b>ge <b>da</b>ta/<b>mod</b>els.

**Example.** 8 GPUs <b>ea</b>ch <b>proc</b>ess 1/8 <b>o</b>f <b>eve</b>ry <b>bat</b>ch (<b>da</b>ta <b>para</b>llel); <b>o</b>r <b>a</b> 70B <b>mod</b>el <b>i</b>s <b>c</b>ut <b>in</b>to 8 <b>sli</b>ces, <b>o</b>ne <b>p</b>er GPU (<b>mod</b>el <b>para</b>llel).

**Where it shows up in AWS.** SageMaker <b>distri</b>buted <b>da</b>ta <b>para</b>llel (SMDDP) <b>a</b>nd <b>mod</b>el <b>para</b>llel (SMP) <b>libra</b>ries, `ShardedByS3Key`, PyTorch FSDP, SageMaker HyperPod, EFA-<b>enab</b>led <b>insta</b>nces.

### GPU, accelerators and instance families
**What it is.** GPUs (NVIDIA <b>o</b>n **P** <b>a</b>nd **G** <b>insta</b>nces) <b>a</b>nd <b>Ama</b>zon <b>W</b>eb <b>Serv</b>ices (AWS) <b>chi</b>ps (**Trainium** <b>f</b>or <b>trai</b>ning, **Inferentia** <b>f</b>or <b>infer</b>ence) <b>accel</b>erate <b>de</b>ep <b>lear</b>ning <b>b</b>y <b>doi</b>ng <b>ma</b>ny <b>calcul</b>ations <b>i</b>n <b>para</b>llel. <b>Cent</b>ral <b>Proce</b>ssing <b>Un</b>it (CPU) <b>insta</b>nces <b>su</b>it <b>clas</b>sic ML <b>a</b>nd <b>lig</b>ht <b>infer</b>ence.

**Example.** XGBoost <b>o</b>n <b>tabu</b>lar <b>da</b>ta <b>ru</b>ns <b>fi</b>ne <b>o</b>n `ml.c`/`ml.m` CPUs; <b>a</b> 7B-<b>param</b>eter LLM <b>nee</b>ds <b>a</b> `ml.g5` GPU; <b>trai</b>ning <b>a</b> <b>hu</b>ge <b>mod</b>el <b>us</b>es `ml.p5` <b>o</b>r <b>Trai</b>nium.

**Where it shows up in AWS.** <b>Inst</b>ance <b>fami</b>lies `ml.c`, `ml.m`, `ml.r`, `ml.g`, `ml.p`, `ml.inf2`, `ml.trn1/trn2`; <b>Infer</b>ence <b>Recomm</b>ender <b>hel</b>ps <b>cho</b>ose; <b>quo</b>tas <b>app</b>ly <b>p</b>er <b>inst</b>ance <b>ty</b>pe.
