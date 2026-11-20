# ML and GenAI Basics (the 101 layer)

> <b>Pla</b>in-<b>Engl</b>ish <b>explan</b>ations <b>o</b>f <b>t</b>he <b>mach</b>ine <b>lear</b>ning, <b>gener</b>ative <b>Artif</b>icial <b>Intell</b>igence (AI), <b>da</b>ta <b>a</b>nd <b>MLO</b>ps <b>ide</b>as <b>t</b>he MLA-C02 <b>not</b>es <b>re</b>ly <b>o</b>n. <b>Clo</b>ud <b>Practi</b>tioner <b>bas</b>ics <b>a</b>re <b>le</b>ft <b>o</b>ut. <b>T</b>he <b>fir</b>st <b>ment</b>ion <b>o</b>f <b>ea</b>ch <b>conc</b>ept <b>i</b>n <b>t</b>he <b>dom</b>ain <b>fil</b>es <b>lin</b>ks <b>ba</b>ck <b>he</b>re. <b>Abbrevi</b>ations <b>a</b>re <b>i</b>n [00-abbreviations-glossary.md](00-abbreviations-glossary.md).

## How MLA questions think

MLA <b>as</b>ks *<b>h</b>ow <b>a</b> <b>Mach</b>ine <b>Lear</b>ning (ML) <b>engi</b>neer <b>ge</b>ts <b>da</b>ta <b>rea</b>dy, <b>pic</b>ks <b>a</b>nd <b>tra</b>ins (<b>o</b>r <b>custo</b>mizes) <b>a</b> <b>mod</b>el, <b>depl</b>oys <b>i</b>t, <b>a</b>nd <b>kee</b>ps <b>i</b>t <b>accu</b>rate, <b>che</b>ap <b>a</b>nd <b>sec</b>ure <b>i</b>n <b>produ</b>ction*, <b>f</b>or <b>bo</b>th <b>tradit</b>ional ML (<b>SageM</b>aker AI) <b>a</b>nd <b>gener</b>ative AI (<b>Bedr</b>ock, <b>Retri</b>eval-<b>Augme</b>nted <b>Gener</b>ation [RAG], <b>age</b>nts). <b>Answ</b>ers <b>fav</b>or <b>mana</b>ged, <b>repea</b>table, <b>monit</b>ored <b>solut</b>ions.

---

## Core ML concepts

### Machine learning
<b>Soft</b>ware <b>th</b>at <b>lea</b>rns <b>patt</b>erns <b>fr</b>om <b>exam</b>ple <b>da</b>ta <b>inst</b>ead <b>o</b>f <b>ha</b>nd-<b>writ</b>ten <b>rul</b>es. <b>A</b> **model** <b>i</b>s <b>t</b>he <b>lear</b>ned <b>func</b>tion; **training** <b>fi</b>ts <b>i</b>t <b>t</b>o <b>da</b>ta; **inference** (<b>predi</b>ction) <b>us</b>es <b>i</b>t <b>o</b>n <b>n</b>ew <b>da</b>ta.

### Supervised, unsupervised, self-supervised and reinforcement learning
- **Supervised**: <b>lea</b>rn <b>fr</b>om <b>labe</b>led <b>exam</b>ples (<b>inp</b>ut → <b>kno</b>wn <b>ans</b>wer). **Classification** <b>pred</b>icts <b>a</b> <b>cate</b>gory (<b>fra</b>ud/<b>n</b>ot <b>fra</b>ud); **regression** <b>pred</b>icts <b>a</b> <b>num</b>ber (<b>pri</b>ce).
- **Unsupervised**: <b>fi</b>nd <b>struc</b>ture <b>with</b>out <b>lab</b>els: **clustering** (<b>gro</b>up <b>simi</b>lar <b>custo</b>mers), **dimensionality reduction** (PCA), **anomaly detection**.
- **Self-supervised**: <b>cre</b>ate <b>lab</b>els <b>fr</b>om <b>t</b>he <b>da</b>ta <b>its</b>elf (<b>pred</b>ict <b>t</b>he <b>ne</b>xt <b>wo</b>rd); <b>h</b>ow <b>Lar</b>ge <b>Lang</b>uage <b>Mod</b>els (LLMs) <b>a</b>re <b>p</b>re-<b>trai</b>ned.
- **Reinforcement learning**: <b>a</b>n <b>age</b>nt <b>lea</b>rns <b>b</b>y <b>rew</b>ard <b>sign</b>als (<b>Reinfor</b>cement <b>Lear</b>ning <b>fr</b>om <b>Hum</b>an <b>Feed</b>back [RLHF] <b>tun</b>es LLMs <b>wi</b>th <b>hum</b>an <b>prefe</b>rence <b>rewa</b>rds).

### Features, labels and examples
<b>A</b> **feature** <b>i</b>s <b>a</b>n <b>inp</b>ut <b>vari</b>able (<b>a</b>ge, <b>amo</b>unt); <b>t</b>he **label/target** <b>i</b>s <b>t</b>he <b>ans</b>wer <b>t</b>o <b>pred</b>ict; <b>ea</b>ch <b>r</b>ow <b>i</b>s <b>a</b>n **example/observation**.

### Training, validation and test sets
<b>Spl</b>it <b>da</b>ta: **training** (<b>f</b>it <b>t</b>he <b>mod</b>el), **validation** (<b>tu</b>ne <b>hyperpar</b>ameters, <b>ear</b>ly <b>stop</b>ping), **test** (<b>fin</b>al <b>unbi</b>ased <b>esti</b>mate, <b>us</b>ed <b>on</b>ce). <b>Typi</b>cal 70/15/15 <b>o</b>r 80/10/10. **Cross-validation** (<b>k</b>-<b>fo</b>ld) <b>rota</b>tes <b>valid</b>ation <b>fol</b>ds <b>f</b>or <b>sma</b>ll <b>data</b>sets. **Stratified** <b>spl</b>its <b>ke</b>ep <b>cla</b>ss <b>propor</b>tions; **time-based** <b>spl</b>its <b>f</b>or <b>ti</b>me <b>ser</b>ies (<b>nev</b>er <b>tra</b>in <b>o</b>n <b>t</b>he <b>fut</b>ure).

### Data leakage
<b>Wh</b>en <b>inform</b>ation <b>fr</b>om <b>t</b>he <b>te</b>st <b>s</b>et <b>o</b>r <b>t</b>he <b>fut</b>ure <b>lea</b>ks <b>in</b>to <b>trai</b>ning (<b>e</b>.g., <b>scal</b>ing <b>wi</b>th <b>stati</b>stics <b>comp</b>uted <b>o</b>n <b>a</b>ll <b>da</b>ta, <b>feat</b>ures <b>th</b>at <b>rev</b>eal <b>t</b>he <b>lab</b>el). <b>Prod</b>uces <b>gre</b>at <b>offl</b>ine <b>sco</b>res <b>a</b>nd <b>b</b>ad <b>produ</b>ction <b>resu</b>lts.

### Overfitting and underfitting
**Overfitting**: <b>mod</b>el <b>memor</b>izes <b>trai</b>ning <b>da</b>ta (<b>hi</b>gh <b>trai</b>ning <b>accu</b>racy, <b>l</b>ow <b>valid</b>ation <b>accu</b>racy; <b>hi</b>gh <b>vari</b>ance). <b>F</b>ix: <b>mo</b>re <b>da</b>ta, <b>regular</b>ization (L1/L2, <b>drop</b>out), <b>simp</b>ler <b>mod</b>el, <b>ear</b>ly <b>stop</b>ping, <b>da</b>ta <b>augmen</b>tation, <b>feat</b>ure <b>selec</b>tion. **Underfitting**: <b>mod</b>el <b>t</b>oo <b>sim</b>ple (<b>po</b>or <b>o</b>n <b>bo</b>th; <b>hi</b>gh <b>bi</b>as). <b>F</b>ix: <b>mo</b>re <b>feat</b>ures, <b>mo</b>re <b>comp</b>lex <b>mod</b>el, <b>lon</b>ger <b>trai</b>ning, <b>le</b>ss <b>regular</b>ization.

### Bias–variance trade-off
**Bias** = <b>err</b>or <b>fr</b>om <b>ove</b>rly <b>sim</b>ple <b>assump</b>tions; **variance** = <b>err</b>or <b>fr</b>om <b>sensit</b>ivity <b>t</b>o <b>trai</b>ning <b>da</b>ta. <b>Go</b>od <b>mod</b>els <b>bala</b>nce <b>bo</b>th.

### Hyperparameters vs parameters
**Parameters** <b>a</b>re <b>lear</b>ned (<b>weig</b>hts). **Hyperparameters** <b>a</b>re <b>s</b>et <b>bef</b>ore <b>trai</b>ning: <b>lear</b>ning <b>ra</b>te, <b>bat</b>ch <b>si</b>ze, <b>epo</b>chs, <b>num</b>ber <b>o</b>f <b>tre</b>es, <b>m</b>ax <b>dep</b>th, <b>regular</b>ization <b>stre</b>ngth, <b>num</b>ber <b>o</b>f <b>lay</b>ers.

### Epoch, batch, step and learning rate
<b>A</b>n **epoch** = <b>o</b>ne <b>pa</b>ss <b>ov</b>er <b>t</b>he <b>trai</b>ning <b>da</b>ta; <b>a</b> **batch** = <b>exam</b>ples <b>proce</b>ssed <b>bef</b>ore <b>a</b> <b>wei</b>ght <b>upd</b>ate; <b>a</b> **step/iteration** = <b>o</b>ne <b>upd</b>ate; **learning rate** = <b>si</b>ze <b>o</b>f <b>ea</b>ch <b>upd</b>ate (<b>t</b>oo <b>hi</b>gh → <b>dive</b>rges/<b>oscil</b>lates; <b>t</b>oo <b>l</b>ow → <b>sl</b>ow <b>o</b>r <b>stu</b>ck).

### Loss function and gradient descent
<b>T</b>he **loss** <b>meas</b>ures <b>err</b>or (<b>cro</b>ss-<b>entr</b>opy <b>f</b>or <b>classif</b>ication, <b>Me</b>an <b>Squa</b>red <b>Err</b>or [MSE] <b>f</b>or <b>regre</b>ssion). **Gradient descent** <b>adju</b>sts <b>weig</b>hts <b>t</b>o <b>red</b>uce <b>lo</b>ss. **Convergence** = <b>lo</b>ss <b>sto</b>ps <b>impro</b>ving; **vanishing/exploding gradients** <b>sta</b>ll <b>o</b>r <b>destab</b>ilize <b>de</b>ep <b>netw</b>orks.

### Regularization
<b>Penal</b>ties <b>th</b>at <b>disco</b>urage <b>compl</b>exity: **L1** (<b>las</b>so; <b>pus</b>hes <b>weig</b>hts <b>t</b>o <b>ze</b>ro, <b>feat</b>ure <b>selec</b>tion), **L2** (<b>rid</b>ge; <b>sma</b>ll <b>weig</b>hts), **dropout** (<b>rand</b>omly <b>dr</b>op <b>neur</b>ons), **early stopping**.

### Catastrophic forgetting
<b>Wh</b>en <b>fi</b>ne-<b>tun</b>ing <b>a</b> <b>mod</b>el <b>o</b>n <b>n</b>ew <b>da</b>ta <b>mak</b>es <b>i</b>t <b>lo</b>se <b>earl</b>ier <b>knowl</b>edge. <b>Miti</b>gate <b>wi</b>th <b>low</b>er <b>lear</b>ning <b>rat</b>es, <b>mix</b>ing <b>i</b>n <b>orig</b>inal <b>da</b>ta, <b>param</b>eter-<b>effic</b>ient <b>fi</b>ne-<b>tun</b>ing (<b>Lo</b>RA), <b>few</b>er <b>epo</b>chs.

### Class imbalance
<b>O</b>ne <b>cla</b>ss <b>i</b>s <b>ra</b>re (<b>fra</b>ud 0.1%). <b>Accu</b>racy <b>beco</b>mes <b>misle</b>ading. <b>F</b>ix: <b>resa</b>mple (**oversample** <b>mino</b>rity, <b>e</b>.g., **Synthetic Minority Over-sampling Technique [SMOTE]** <b>synth</b>etic <b>exam</b>ples; **undersample** <b>majo</b>rity), <b>cla</b>ss <b>weig</b>hts, <b>thres</b>hold <b>tun</b>ing, <b>bet</b>ter <b>metr</b>ics (<b>preci</b>sion/<b>rec</b>all, F1, PR-AUC).

### Ensembles
<b>Combi</b>ning <b>mod</b>els: **bagging** (<b>tra</b>in <b>o</b>n <b>ran</b>dom <b>subs</b>ets <b>a</b>nd <b>aver</b>age; <b>ran</b>dom <b>for</b>est), **boosting** (<b>sequen</b>tially <b>f</b>ix <b>prev</b>ious <b>err</b>ors; <b>XGBo</b>ost), **stacking** (<b>a</b> <b>me</b>ta-<b>mod</b>el <b>comb</b>ines <b>predic</b>tions). <b>Usua</b>lly <b>mo</b>re <b>accu</b>rate, <b>somet</b>imes <b>cost</b>lier.

---

## Data and feature engineering

### Data types
**Structured/tabular** (<b>ro</b>ws/<b>colu</b>mns), **semi-structured** (JSON), **unstructured** (<b>te</b>xt, <b>ima</b>ges, <b>aud</b>io, <b>vid</b>eo), **time series**. **Numeric** (<b>conti</b>nuous/<b>disc</b>rete) <b>v</b>s **categorical** (<b>nomi</b>nal: <b>col</b>ors; <b>ordi</b>nal: <b>sma</b>ll/<b>med</b>ium/<b>lar</b>ge).

### File formats
**Comma-Separated Values [CSV]** (<b>sim</b>ple <b>te</b>xt <b>ro</b>ws), **JSON/JSON Lines** (<b>o</b>ne <b>obj</b>ect <b>p</b>er <b>li</b>ne; <b>com</b>mon <b>f</b>or <b>Gen</b>AI <b>data</b>sets), **Parquet**/**Optimized Row Columnar [ORC]** (<b>colu</b>mnar, <b>compr</b>essed: <b>fa</b>st <b>analy</b>tics, <b>re</b>ad <b>on</b>ly <b>nee</b>ded <b>colu</b>mns), **Avro** (<b>r</b>ow-<b>bas</b>ed <b>wi</b>th <b>sch</b>ema; <b>strea</b>ming), **RecordIO-protobuf** (<b>SageMa</b>ker's <b>effic</b>ient <b>bin</b>ary <b>for</b>mat <b>f</b>or <b>bui</b>lt-<b>i</b>n <b>algor</b>ithms, <b>wi</b>th **Pipe mode** <b>strea</b>ming).

### Data cleaning
<b>Han</b>dle **missing values** (<b>dr</b>op, <b>imp</b>ute <b>wi</b>th <b>me</b>an/<b>med</b>ian/<b>mo</b>de, <b>mod</b>el-<b>bas</b>ed <b>imput</b>ation), **outliers** (<b>det</b>ect <b>wi</b>th <b>z</b>-<b>sco</b>re/IQR; <b>c</b>ap, <b>trans</b>form, <b>rem</b>ove), **duplicates** (<b>ded</b>upe), <b>incons</b>istent <b>form</b>ats, <b>wro</b>ng <b>typ</b>es.

### Feature scaling
**Normalization** (<b>m</b>in-<b>m</b>ax <b>t</b>o 0–1) <b>a</b>nd **standardization** (<b>z</b>-<b>sco</b>re: <b>me</b>an 0, <b>s</b>td 1). <b>Nee</b>ded <b>f</b>or <b>dist</b>ance/<b>grad</b>ient-<b>bas</b>ed <b>mod</b>els (<b>k</b>-<b>Near</b>est <b>Neigh</b>bors [<b>k</b>-NN], <b>k</b>-<b>mea</b>ns, <b>lin</b>ear <b>mod</b>els, <b>neu</b>ral <b>ne</b>ts), <b>n</b>ot <b>f</b>or <b>tr</b>ee <b>mod</b>els.

### Encoding categorical data
**One-hot encoding** (<b>a</b> <b>bin</b>ary <b>col</b>umn <b>p</b>er <b>cate</b>gory), **label/ordinal encoding** (<b>inte</b>gers, <b>on</b>ly <b>f</b>or <b>orde</b>red <b>categ</b>ories), **target encoding**, <b>embed</b>dings <b>f</b>or <b>hi</b>gh-<b>cardin</b>ality <b>categ</b>ories.

### Other transformations
**Binning** (<b>gro</b>up <b>conti</b>nuous <b>val</b>ues <b>in</b>to <b>ran</b>ges), **log transformation** (<b>red</b>uce <b>sk</b>ew <b>o</b>f <b>lo</b>ng-<b>tai</b>led <b>val</b>ues <b>li</b>ke <b>inc</b>ome), **feature splitting** (<b>spl</b>it "2026-11-19" <b>in</b>to <b>ye</b>ar/<b>mon</b>th/<b>d</b>ay, <b>o</b>r <b>a</b> <b>na</b>me <b>in</b>to <b>fir</b>st/<b>la</b>st), **feature crossing** (<b>comb</b>ine <b>feat</b>ures), **polynomial features**, **date/time features** (<b>ho</b>ur, <b>week</b>day, <b>holi</b>day).

### Feature selection and dimensionality reduction
<b>Ke</b>ep <b>on</b>ly <b>use</b>ful <b>feat</b>ures (<b>correl</b>ation, <b>feat</b>ure <b>impor</b>tance) <b>t</b>o <b>red</b>uce <b>overfi</b>tting <b>a</b>nd <b>co</b>st. **PCA** <b>proj</b>ects <b>da</b>ta <b>in</b>to <b>few</b>er <b>dimen</b>sions.

### Data augmentation
<b>Cre</b>ate <b>ext</b>ra <b>trai</b>ning <b>da</b>ta: <b>ima</b>ges (<b>fl</b>ip, <b>rot</b>ate, <b>cr</b>op), <b>te</b>xt (<b>syno</b>nym <b>replac</b>ement, <b>ba</b>ck-<b>transl</b>ation, <b>paraph</b>rasing <b>wi</b>th <b>a</b> <b>Lar</b>ge <b>Lang</b>uage <b>Mod</b>el [LLM]), <b>aud</b>io (<b>noi</b>se, <b>spe</b>ed).

### Labeling
<b>Gett</b>ing <b>corr</b>ect <b>answ</b>ers <b>f</b>or <b>super</b>vised <b>da</b>ta: <b>hum</b>an <b>annot</b>ators, <b>act</b>ive <b>lear</b>ning (<b>mod</b>el <b>lab</b>els <b>ea</b>sy <b>ite</b>ms, <b>hum</b>ans <b>lab</b>el <b>ha</b>rd <b>on</b>es), <b>progra</b>mmatic <b>labe</b>ling. <b>Lab</b>el <b>qual</b>ity <b>dire</b>ctly <b>lim</b>its <b>mod</b>el <b>qual</b>ity.

### Bias in data
<b>Syste</b>matic <b>sk</b>ew: **sampling bias** (<b>unrepres</b>entative <b>da</b>ta), **label bias**, **measurement bias**, **historical bias**. <b>Meas</b>ured <b>wi</b>th <b>metr</b>ics <b>li</b>ke **class imbalance (CI)** <b>a</b>nd **difference in proportions of labels (DPL)** <b>acr</b>oss <b>gro</b>ups (**facets** = <b>sensi</b>tive <b>attri</b>butes <b>su</b>ch <b>a</b>s <b>gen</b>der <b>o</b>r <b>a</b>ge).

### Masking, redaction and anonymization
**Masking** <b>hid</b>es <b>pa</b>rt <b>o</b>f <b>a</b> <b>val</b>ue (`***-1234`), **redaction** <b>remo</b>ves <b>i</b>t, **anonymization** <b>mak</b>es <b>r</b>e-<b>identif</b>ication <b>impos</b>sible, **pseudonymization/tokenization** <b>repl</b>aces <b>identi</b>fiers <b>wi</b>th <b>rever</b>sible <b>tok</b>ens.

---

## Model types and algorithms

| <b>Prob</b>lem | <b>Com</b>mon <b>algor</b>ithms |
|---|---|
| <b>Bin</b>ary/<b>multi</b>class <b>classif</b>ication (<b>tabu</b>lar) | <b>Logi</b>stic <b>regre</b>ssion, <b>deci</b>sion <b>tre</b>es, <b>ran</b>dom <b>for</b>est, **XGBoost/LightGBM/CatBoost**, <b>Lin</b>ear <b>Lear</b>ner, <b>neu</b>ral <b>netw</b>orks |
| <b>Regre</b>ssion | <b>Lin</b>ear <b>regre</b>ssion, <b>XGBo</b>ost, <b>ran</b>dom <b>for</b>est, <b>neu</b>ral <b>netw</b>orks |
| <b>Ti</b>me <b>ser</b>ies <b>foreca</b>sting | **DeepAR**, ARIMA/ETS, <b>Prop</b>het, <b>Chro</b>nos (<b>found</b>ation <b>mod</b>el) |
| <b>Clust</b>ering | **k-means**, <b>hierar</b>chical |
| <b>Anom</b>aly <b>detec</b>tion | **Random Cut Forest**, <b>isola</b>tion <b>for</b>est, <b>autoen</b>coders |
| <b>Recomme</b>ndation | <b>Factori</b>zation <b>Mach</b>ines, <b>collabo</b>rative <b>filte</b>ring, <b>t</b>wo-<b>tow</b>er <b>neu</b>ral <b>mod</b>els (<b>Ama</b>zon <b>Person</b>alize) |
| <b>Top</b>ic <b>mode</b>ling (<b>te</b>xt) | <b>Lat</b>ent <b>Diric</b>hlet <b>Alloc</b>ation (LDA), <b>Neu</b>ral <b>Top</b>ic <b>Mod</b>el |
| <b>Te</b>xt <b>classif</b>ication / <b>embed</b>dings | <b>Blazin</b>gText, <b>transf</b>ormers (BERT) |
| <b>Ima</b>ge <b>classif</b>ication / <b>detec</b>tion / <b>segmen</b>tation | <b>Convolu</b>tional <b>Neu</b>ral <b>Netw</b>orks [CNNs] (<b>Res</b>Net), <b>obj</b>ect <b>detec</b>tion (<b>Sol</b>id-<b>Sta</b>te <b>Dri</b>ve [SSD], YOLO), <b>sema</b>ntic <b>segmen</b>tation |
| <b>Near</b>est <b>neigh</b>bors | <b>k</b>-NN |
| <b>Dimensi</b>onality <b>reduc</b>tion | PCA |

### Neural networks and deep learning
<b>Lay</b>ers <b>o</b>f <b>conne</b>cted <b>uni</b>ts <b>lear</b>ning <b>comp</b>lex <b>patt</b>erns. **CNNs** <b>f</b>or <b>ima</b>ges, **Recurrent Neural Networks (RNNs)/Long Short-Term Memory networks (LSTMs)** <b>f</b>or <b>seque</b>nces (<b>old</b>er), **transformers** (<b>atten</b>tion <b>mecha</b>nism) <b>f</b>or <b>lang</b>uage, <b>vis</b>ion <b>a</b>nd <b>mo</b>re. <b>De</b>ep <b>lear</b>ning <b>nee</b>ds <b>lo</b>ts <b>o</b>f <b>da</b>ta <b>a</b>nd <b>Grap</b>hics <b>Proce</b>ssing <b>Uni</b>ts (GPUs).

### Transformers and attention
<b>T</b>he <b>archit</b>ecture <b>beh</b>ind LLMs: **attention** <b>le</b>ts <b>ea</b>ch <b>tok</b>en <b>wei</b>gh <b>eve</b>ry <b>oth</b>er <b>tok</b>en <b>i</b>n <b>t</b>he <b>cont</b>ext. **Encoder** <b>mod</b>els (BERT) <b>under</b>stand <b>te</b>xt; **decoder** <b>mod</b>els (GPT, <b>Cla</b>ude, <b>Lla</b>ma) <b>gene</b>rate <b>te</b>xt.

---

## Evaluation metrics

### Confusion matrix
<b>F</b>or <b>bin</b>ary <b>classif</b>ication: **true positives (TP)**, **false positives (FP)**, **true negatives (TN)**, **false negatives (FN)**.

### Classification metrics
- **Accuracy** = (TP+TN)/<b>a</b>ll: <b>misle</b>ading <b>wi</b>th <b>imbal</b>ance.
- **Precision** = TP/(TP+FP): <b>o</b>f <b>predi</b>cted <b>posit</b>ives, <b>h</b>ow <b>ma</b>ny <b>a</b>re <b>rig</b>ht. <b>Prior</b>itize <b>wh</b>en **false positives are costly** (<b>sp</b>am <b>fil</b>ter <b>bloc</b>king <b>re</b>al <b>ma</b>il).
- **Recall (sensitivity, True Positive Rate [TPR])** = TP/(TP+FN): <b>o</b>f <b>re</b>al <b>posit</b>ives, <b>h</b>ow <b>ma</b>ny <b>we</b>re <b>fou</b>nd. <b>Prior</b>itize <b>wh</b>en **false negatives are costly** (<b>fra</b>ud, <b>can</b>cer).
- **F1** = <b>harm</b>onic <b>me</b>an <b>o</b>f <b>preci</b>sion <b>a</b>nd <b>rec</b>all (<b>bala</b>nce <b>und</b>er <b>imbal</b>ance).
- **Specificity** = TN/(TN+FP); **False Positive Rate (FPR)** = 1 − <b>specif</b>icity.
- **Receiver Operating Characteristic (ROC) curve / Area Under the Curve (AUC)**: TPR <b>v</b>s FPR <b>acr</b>oss <b>thres</b>holds; AUC 0.5 = <b>ran</b>dom, 1.0 = <b>perf</b>ect. **PR-AUC** <b>bet</b>ter <b>f</b>or <b>hea</b>vy <b>imbal</b>ance.
- **Log loss** (<b>probab</b>ility <b>calibr</b>ation). **Threshold** <b>tun</b>ing <b>tra</b>des <b>preci</b>sion <b>v</b>s <b>rec</b>all.

### Regression metrics
**Mean Absolute Error [MAE]** (<b>aver</b>age <b>abso</b>lute <b>err</b>or, <b>rob</b>ust <b>t</b>o <b>outl</b>iers), **MSE**/**Root Mean Squared Error [RMSE]** (<b>pena</b>lize <b>lar</b>ge <b>err</b>ors; RMSE <b>i</b>n <b>tar</b>get <b>uni</b>ts), **R²** (<b>sha</b>re <b>o</b>f <b>vari</b>ance <b>expla</b>ined), **Mean Absolute Percentage Error [MAPE]** (<b>perce</b>ntage <b>err</b>or).

### Ranking and retrieval metrics
**Precision@k**, **recall@k**, **MRR** (<b>me</b>an <b>recip</b>rocal <b>ra</b>nk), **Normalized Discounted Cumulative Gain [NDCG]** (<b>gra</b>ded <b>rank</b>ing <b>qual</b>ity), **hit rate**: <b>us</b>ed <b>f</b>or <b>sea</b>rch, <b>recommen</b>dations <b>a</b>nd RAG <b>retri</b>eval.

### NLP and generation metrics
- **Bilingual Evaluation Understudy (BLEU)**: <b>n</b>-<b>gr</b>am <b>over</b>lap <b>wi</b>th <b>refer</b>ence <b>transl</b>ations (<b>preci</b>sion-<b>orie</b>nted; <b>transl</b>ation).
- **Recall-Oriented Understudy for Gisting Evaluation [ROUGE]** (ROUGE-1/2/<b>L</b>): <b>over</b>lap <b>wi</b>th <b>refer</b>ence <b>te</b>xt (<b>rec</b>all-<b>orie</b>nted; **summarization**).
- **BERTScore**: <b>sema</b>ntic <b>simil</b>arity <b>usi</b>ng <b>conte</b>xtual <b>embed</b>dings (<b>capt</b>ures <b>paraph</b>rases).
- **Semantic similarity**: <b>cos</b>ine <b>simil</b>arity <b>betw</b>een <b>embed</b>dings <b>o</b>f <b>out</b>put <b>a</b>nd <b>refer</b>ence.
- **Perplexity**: <b>h</b>ow <b>surpr</b>ised <b>a</b> <b>lang</b>uage <b>mod</b>el <b>i</b>s <b>b</b>y <b>te</b>xt (<b>low</b>er <b>i</b>s <b>bet</b>ter; <b>intri</b>nsic LM <b>qual</b>ity).
- **Exact match**, **F1** <b>f</b>or QA.
- **LLM-as-a-judge**: <b>a</b> <b>str</b>ong <b>mod</b>el <b>sco</b>res <b>outp</b>uts <b>o</b>n <b>crit</b>eria (<b>correc</b>tness, <b>helpfu</b>lness, <b>faithf</b>ulness, <b>harmfu</b>lness) <b>wi</b>th <b>a</b> <b>rub</b>ric.
- **Human evaluation**: <b>peo</b>ple <b>ra</b>te <b>o</b>r <b>comp</b>are <b>outp</b>uts (<b>go</b>ld <b>stan</b>dard, <b>sl</b>ow <b>a</b>nd <b>expen</b>sive).

### RAG-specific metrics
**Context relevance/precision** (<b>retri</b>eved <b>chu</b>nks <b>a</b>re <b>rele</b>vant), **context recall/coverage** (<b>a</b>ll <b>nee</b>ded <b>in</b>fo <b>retri</b>eved), **faithfulness/groundedness** (<b>ans</b>wer <b>suppo</b>rted <b>b</b>y <b>retri</b>eved <b>cont</b>ext, <b>n</b>o <b>halluci</b>nation), **answer relevance/correctness**, **citation accuracy**.

---

## Generative AI concepts

### Foundation model and LLM
<b>A</b> **foundation model (FM)** <b>i</b>s <b>a</b> <b>lar</b>ge <b>mod</b>el <b>p</b>re-<b>trai</b>ned <b>o</b>n <b>bro</b>ad <b>da</b>ta <b>a</b>nd <b>adapt</b>able <b>t</b>o <b>ma</b>ny <b>tas</b>ks; <b>a</b>n **LLM** <b>i</b>s <b>a</b> <b>te</b>xt FM. **Multimodal** <b>mod</b>els <b>acc</b>ept/<b>prod</b>uce <b>seve</b>ral <b>typ</b>es (<b>te</b>xt, <b>ima</b>ge, <b>aud</b>io, <b>vid</b>eo).

### Tokens and context window
<b>Mod</b>els <b>re</b>ad/<b>wri</b>te **tokens** (<b>wo</b>rd <b>pie</b>ces). <b>T</b>he **context window** <b>i</b>s <b>t</b>he <b>m</b>ax <b>tok</b>ens <b>p</b>er <b>requ</b>est (<b>inp</b>ut + <b>out</b>put). <b>Co</b>st <b>a</b>nd <b>late</b>ncy <b>sca</b>le <b>wi</b>th <b>tok</b>ens.

### Inference parameters
**Temperature** (<b>rando</b>mness; <b>l</b>ow = <b>determi</b>nistic), **top-p** (<b>nucl</b>eus <b>samp</b>ling), **top-k**, **max tokens**, **stop sequences**.

### Prompt engineering
<b>Desig</b>ning <b>inp</b>uts: <b>instru</b>ctions, **system prompt**, **zero-shot**, **few-shot** (<b>exam</b>ples <b>i</b>n <b>t</b>he <b>pro</b>mpt), **chain-of-thought** (<b>st</b>ep-<b>b</b>y-<b>st</b>ep <b>reaso</b>ning), <b>out</b>put <b>for</b>mat <b>constr</b>aints (JSON), <b>ro</b>le <b>promp</b>ting, <b>templ</b>ates <b>wi</b>th <b>varia</b>bles. **Prompt management** = <b>versi</b>oning <b>a</b>nd <b>test</b>ing <b>prom</b>pts <b>li</b>ke <b>co</b>de.

### Embeddings and vector databases
<b>A</b>n **embedding model** <b>tur</b>ns <b>te</b>xt/<b>ima</b>ges <b>in</b>to <b>vect</b>ors <b>captu</b>ring <b>mean</b>ing; <b>simi</b>lar <b>ite</b>ms <b>a</b>re <b>clo</b>se (<b>cos</b>ine <b>simil</b>arity). <b>A</b> **vector database/index** <b>fin</b>ds <b>near</b>est <b>neigh</b>bors <b>fa</b>st <b>usi</b>ng **approximate nearest neighbor (ANN)** <b>inde</b>xes <b>su</b>ch <b>a</b>s **Hierarchical Navigable Small World [HNSW]** (<b>gra</b>ph-<b>bas</b>ed, <b>fa</b>st, <b>mem</b>ory <b>hea</b>vy) <b>o</b>r **Inverted File index [IVF]** (<b>clust</b>ered).

### RAG
**Retrieval-Augmented Generation**: <b>retr</b>ieve <b>rele</b>vant <b>chu</b>nks <b>fr</b>om <b>yo</b>ur <b>da</b>ta <b>a</b>nd <b>p</b>ut <b>th</b>em <b>i</b>n <b>t</b>he <b>pro</b>mpt <b>s</b>o <b>answ</b>ers <b>a</b>re <b>grou</b>nded <b>a</b>nd <b>curr</b>ent, <b>with</b>out <b>retra</b>ining. <b>Pipe</b>line: <b>ing</b>est → **chunk** → <b>emb</b>ed → <b>ind</b>ex → <b>retr</b>ieve (<b>vec</b>tor, <b>keyw</b>ord <b>o</b>r **hybrid**) → <b>opti</b>onal **rerank** → <b>gene</b>rate <b>wi</b>th <b>citat</b>ions.

### Chunking
<b>Split</b>ting <b>docum</b>ents <b>in</b>to <b>pie</b>ces <b>f</b>or <b>retri</b>eval: **fixed-size** <b>wi</b>th <b>over</b>lap, **semantic** (<b>b</b>y <b>mean</b>ing <b>shi</b>fts), **hierarchical** (<b>sma</b>ll <b>chu</b>nks <b>f</b>or <b>sea</b>rch, <b>par</b>ent <b>chu</b>nks <b>f</b>or <b>cont</b>ext), <b>docu</b>ment-<b>struc</b>ture-<b>awa</b>re (<b>head</b>ings, <b>tab</b>les). <b>T</b>oo <b>b</b>ig = <b>dilu</b>ted <b>relev</b>ance; <b>t</b>oo <b>sma</b>ll = <b>miss</b>ing <b>cont</b>ext.

### Reranking
<b>A</b> <b>sec</b>ond <b>mod</b>el <b>r</b>e-<b>sco</b>res <b>retri</b>eved <b>candi</b>dates <b>agai</b>nst <b>t</b>he <b>que</b>ry <b>t</b>o <b>p</b>ut <b>t</b>he <b>mo</b>st <b>rele</b>vant <b>fir</b>st (<b>impr</b>oves <b>preci</b>sion).

### Model customization options
<b>Fr</b>om <b>chea</b>pest <b>t</b>o <b>mo</b>st <b>invo</b>lved: **prompt engineering** → **RAG** → **fine-tuning** (<b>super</b>vised <b>trai</b>ning <b>o</b>n <b>labe</b>led <b>pro</b>mpt/<b>resp</b>onse <b>pai</b>rs <b>t</b>o <b>cha</b>nge <b>sty</b>le/<b>ta</b>sk <b>beha</b>vior) → **continued pre-training** (<b>unlab</b>eled <b>dom</b>ain <b>te</b>xt <b>t</b>o <b>tea</b>ch <b>dom</b>ain <b>knowl</b>edge/<b>vocab</b>ulary) → **distillation** (<b>tra</b>in <b>a</b> <b>smal</b>ler "<b>stud</b>ent" <b>mod</b>el <b>o</b>n <b>a</b> <b>lar</b>ger "<b>teac</b>her" <b>mode</b>l's <b>outp</b>uts <b>f</b>or <b>low</b>er <b>co</b>st/<b>late</b>ncy) → <b>trai</b>ning <b>fr</b>om <b>scra</b>tch. **Parameter-Efficient Fine-Tuning (PEFT)/LoRA** <b>fi</b>ne-<b>tun</b>es <b>a</b> <b>sma</b>ll <b>s</b>et <b>o</b>f <b>add</b>ed <b>weig</b>hts (<b>chea</b>per, <b>le</b>ss <b>forge</b>tting).

### Hallucination
<b>Confi</b>dent <b>b</b>ut <b>fal</b>se <b>mod</b>el <b>out</b>put. <b>Red</b>uce <b>wi</b>th RAG, <b>groun</b>ding <b>che</b>cks, <b>low</b>er <b>temper</b>ature, <b>citat</b>ions, <b>guard</b>rails, <b>evalu</b>ation.

### AI agents
<b>Syst</b>ems <b>whe</b>re <b>a</b> <b>mod</b>el <b>pla</b>ns <b>a</b>nd <b>cal</b>ls **tools** (<b>Applic</b>ation <b>Progra</b>mming <b>Inter</b>faces [APIs], <b>co</b>de, <b>sea</b>rch) <b>ov</b>er <b>mult</b>iple <b>ste</b>ps, <b>keep</b>ing **state/memory**, <b>somet</b>imes <b>wi</b>th <b>mult</b>iple <b>cooper</b>ating <b>age</b>nts. <b>Proto</b>cols: **MCP** (<b>Mod</b>el <b>Cont</b>ext <b>Prot</b>ocol: <b>age</b>nt ↔ <b>too</b>ls/<b>da</b>ta) <b>a</b>nd **A2A** (<b>Age</b>nt-<b>t</b>o-<b>Age</b>nt: <b>age</b>nt ↔ <b>age</b>nt <b>communi</b>cation).

### Responsible AI
<b>Fair</b>ness, <b>explain</b>ability, <b>priv</b>acy, <b>saf</b>ety, <b>robus</b>tness, <b>transp</b>arency, <b>gover</b>nance. <b>Too</b>ls: <b>bi</b>as <b>metr</b>ics, <b>explan</b>ations (SHAP), <b>guard</b>rails, <b>mod</b>el <b>car</b>ds, <b>hum</b>an <b>rev</b>iew.

---

## Explainability

### SHAP
**SHapley Additive exPlanations**: <b>assi</b>gns <b>ea</b>ch <b>feat</b>ure <b>a</b> <b>contri</b>bution <b>t</b>o <b>a</b> <b>predi</b>ction (<b>fr</b>om <b>ga</b>me <b>the</b>ory). **Global** <b>explan</b>ations (<b>whi</b>ch <b>feat</b>ures <b>mat</b>ter <b>over</b>all) <b>a</b>nd **local** <b>on</b>es (<b>w</b>hy <b>th</b>is <b>predi</b>ction). <b>SageM</b>aker <b>Clar</b>ify <b>us</b>es SHAP.

### Partial dependence plots
<b>Sh</b>ow <b>h</b>ow <b>predic</b>tions <b>cha</b>nge <b>a</b>s <b>o</b>ne <b>feat</b>ure <b>var</b>ies, <b>avera</b>ging <b>oth</b>ers.

---

## MLOps concepts

### MLOps
<b>Dev</b>Ops <b>pract</b>ices <b>f</b>or ML: <b>versi</b>oned <b>da</b>ta/<b>co</b>de/<b>mod</b>els, <b>autom</b>ated <b>pipel</b>ines (<b>proc</b>ess → <b>tra</b>in → <b>eval</b>uate → <b>regi</b>ster → <b>dep</b>loy), <b>Conti</b>nuous <b>Integr</b>ation / <b>Conti</b>nuous <b>Deli</b>very (CI/CD), <b>monit</b>oring <b>a</b>nd <b>retra</b>ining.

### Experiment tracking
<b>Recor</b>ding <b>ea</b>ch <b>run</b>'s <b>co</b>de, <b>da</b>ta <b>vers</b>ion, <b>hyperpar</b>ameters, <b>metr</b>ics <b>a</b>nd <b>artif</b>acts <b>s</b>o <b>resu</b>lts <b>a</b>re <b>reprod</b>ucible <b>a</b>nd <b>compa</b>rable (<b>MLf</b>low).

### Model registry
<b>Cata</b>log <b>o</b>f <b>mod</b>el <b>vers</b>ions <b>wi</b>th <b>meta</b>data, <b>metr</b>ics, <b>appr</b>oval <b>sta</b>tus <b>a</b>nd <b>line</b>age; <b>deploy</b>ments <b>pu</b>ll <b>appr</b>oved <b>vers</b>ions.

### Drift
- **Data drift**: <b>inp</b>ut <b>distri</b>bution <b>chan</b>ges <b>fr</b>om <b>trai</b>ning <b>da</b>ta.
- **Concept drift**: <b>relati</b>onship <b>betw</b>een <b>inp</b>uts <b>a</b>nd <b>tar</b>get <b>chan</b>ges (<b>fra</b>ud <b>patt</b>erns <b>evo</b>lve).
- **Model quality drift**: <b>accu</b>racy <b>dro</b>ps (<b>nee</b>ds <b>gro</b>und-<b>tru</b>th <b>lab</b>els).
- **Bias drift** <b>a</b>nd **feature attribution drift**: <b>fair</b>ness <b>o</b>r <b>feat</b>ure <b>impor</b>tance <b>shi</b>fts.

### Online vs offline evaluation
**Offline**: <b>metr</b>ics <b>o</b>n <b>he</b>ld-<b>o</b>ut <b>da</b>ta <b>bef</b>ore <b>deplo</b>yment. **Online**: <b>produ</b>ction <b>beha</b>vior <b>v</b>ia **A/B testing** (<b>spl</b>it <b>li</b>ve <b>traf</b>fic <b>betw</b>een <b>vari</b>ants), **shadow testing** (<b>n</b>ew <b>mod</b>el <b>ge</b>ts <b>a</b> <b>co</b>py <b>o</b>f <b>traf</b>fic, <b>respo</b>nses <b>n</b>ot <b>retu</b>rned <b>t</b>o <b>use</b>rs), <b>can</b>ary <b>rele</b>ases.

### Inference modes
**Real-time** (<b>l</b>ow <b>late</b>ncy, <b>alw</b>ays-<b>o</b>n <b>endp</b>oint), **serverless** (<b>sca</b>les <b>t</b>o <b>ze</b>ro, <b>co</b>ld <b>sta</b>rts), **asynchronous** (<b>que</b>ue <b>lar</b>ge/<b>sl</b>ow <b>requ</b>ests, <b>resu</b>lts <b>t</b>o <b>Sim</b>ple <b>Stor</b>age <b>Serv</b>ice [S3]), **batch** (<b>offl</b>ine <b>scor</b>ing <b>o</b>f <b>who</b>le <b>data</b>sets).

### Model compression
**Quantization** (<b>low</b>er-<b>preci</b>sion <b>weig</b>hts <b>su</b>ch <b>a</b>s 8-<b>b</b>it <b>inte</b>ger [INT8]/16-<b>b</b>it <b>floa</b>ting <b>poi</b>nt [FP16]), **pruning** (<b>rem</b>ove <b>weig</b>hts), **distillation**: <b>smal</b>ler, <b>fas</b>ter, <b>chea</b>per <b>mod</b>els.

### Distributed training
**Data parallel** (<b>ea</b>ch <b>Grap</b>hics <b>Proce</b>ssing <b>Un</b>it [GPU] <b>h</b>as <b>a</b> <b>fu</b>ll <b>mod</b>el <b>co</b>py <b>a</b>nd <b>tra</b>ins <b>o</b>n <b>diffe</b>rent <b>batc</b>hes; <b>gradi</b>ents <b>synchr</b>onized) <b>v</b>s **model parallel** (<b>mod</b>el <b>spl</b>it <b>acr</b>oss GPUs <b>beca</b>use <b>i</b>t <b>does</b>n't <b>f</b>it <b>i</b>n <b>o</b>ne). <b>Nee</b>ded <b>f</b>or <b>lar</b>ge <b>da</b>ta/<b>mod</b>els.

### GPU, accelerators and instance families
GPUs (NVIDIA <b>o</b>n **P** <b>a</b>nd **G** <b>insta</b>nces) <b>a</b>nd <b>Ama</b>zon <b>W</b>eb <b>Serv</b>ices (AWS) <b>chi</b>ps (**Trainium** <b>f</b>or <b>trai</b>ning, **Inferentia** <b>f</b>or <b>infer</b>ence) <b>accel</b>erate <b>de</b>ep <b>lear</b>ning. <b>Cent</b>ral <b>Proce</b>ssing <b>Un</b>it (CPU) <b>insta</b>nces <b>su</b>it <b>clas</b>sic ML <b>a</b>nd <b>lig</b>ht <b>infer</b>ence.
