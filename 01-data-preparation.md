# Domain 1: Data Preparation for ML and AI (28%)

> 🔰 **Self-contained.** <b>Th</b>is <b>fi</b>le <b>expl</b>ains <b>eve</b>ry <b>serv</b>ice <b>a</b>nd ML <b>conc</b>ept <b>fr</b>om <b>ze</b>ro: <b>wh</b>at <b>i</b>t <b>i</b>s <b>i</b>n <b>pla</b>in <b>Engl</b>ish, <b>w</b>hy <b>i</b>t <b>exi</b>sts, <b>h</b>ow <b>i</b>t <b>wor</b>ks, <b>h</b>ow <b>t</b>o <b>cho</b>ose, <b>a</b>nd <b>t</b>he <b>ex</b>am <b>tra</b>ps. <b>Y</b>ou <b>d</b>o <b>n</b>ot <b>ne</b>ed <b>pri</b>or AWS <b>assoc</b>iate <b>o</b>r ML <b>knowl</b>edge. <b>Eve</b>ry <b>abbrev</b>iation <b>i</b>s <b>spel</b>led <b>o</b>ut <b>o</b>n <b>fir</b>st <b>u</b>se <b>a</b>nd <b>lis</b>ted <b>i</b>n <b>t</b>he [<b>glos</b>sary](00-abbreviations-glossary.md); [<b>t</b>he <b>bas</b>ics <b>pa</b>ge](00-ml-basics.md) <b>i</b>s <b>a</b>n <b>opti</b>onal <b>dee</b>per <b>refer</b>ence.

> **About 14 of the 50 scored questions. The biggest domain.**
>
> <b>Tes</b>ts <b>whet</b>her <b>y</b>ou <b>c</b>an <b>coll</b>ect <b>a</b>nd <b>sto</b>re <b>da</b>ta (<b>inclu</b>ding <b>stre</b>ams, [<b>multi</b>modal](00-ml-basics.md#foundation-model-and-llm) <b>da</b>ta <b>a</b>nd <b>vec</b>tor <b>sto</b>res), <b>trans</b>form <b>a</b>nd <b>engi</b>neer [<b>feat</b>ures](00-ml-basics.md#features-labels-and-examples) (<b>inclu</b>ding [<b>embed</b>dings](00-ml-basics.md#embeddings-and-vector-databases), <b>te</b>xt <b>p</b>re-<b>proce</b>ssing, [Retrieval-Augmented Generation [RAG]](00-ml-basics.md#rag) <b>docu</b>ment <b>pr</b>ep, <b>Perso</b>nally <b>Identi</b>fiable <b>Inform</b>ation [PII] <b>hand</b>ling, [<b>fi</b>ne-<b>tun</b>ing](00-ml-basics.md#model-customization-options) <b>data</b>sets), <b>a</b>nd <b>vali</b>date <b>qual</b>ity <b>a</b>nd <b>man</b>age [<b>bi</b>as](00-ml-basics.md#bias-in-data).
>
> <b>Ta</b>gs <b>li</b>ke `[also: DEA]` <b>ma</b>rk <b>mate</b>rial <b>y</b>ou <b>m</b>et <b>i</b>n <b>anot</b>her <b>ex</b>am. <b>I</b>t <b>i</b>s <b>sti</b>ll <b>cove</b>red <b>i</b>n <b>fu</b>ll <b>he</b>re.

## Table of contents

- [<b>Ex</b>am <b>tas</b>ks <b>a</b>nd <b>ski</b>lls](#exam-tasks-and-skills)
- [<b>Ta</b>sk 1.1: <b>Coll</b>ect <b>a</b>nd <b>sto</b>re <b>da</b>ta](#task-11-collect-and-store-data)
- [<b>Ta</b>sk 1.2: <b>Trans</b>form <b>da</b>ta <b>a</b>nd <b>engi</b>neer <b>feat</b>ures](#task-12-transform-data-and-engineer-features)
- [<b>Ta</b>sk 1.3: <b>Vali</b>date <b>da</b>ta <b>qual</b>ity <b>a</b>nd <b>man</b>age <b>bi</b>as](#task-13-validate-data-quality-and-manage-bias)
- [<b>Gotc</b>has <b>a</b>nd <b>ex</b>am <b>tra</b>ps](#gotchas-and-exam-traps)
- [<b>Qui</b>ck-<b>rec</b>all <b>summ</b>ary](#quick-recall-summary)

## Exam tasks and skills

> <b>Summa</b>rized <b>fr</b>om <b>t</b>he <b>offi</b>cial <b>Ama</b>zon <b>W</b>eb <b>Serv</b>ices (AWS) <b>Certi</b>fied <b>Mach</b>ine <b>Lear</b>ning <b>Engi</b>neer – <b>Assoc</b>iate (MLA-C02) <b>ex</b>am <b>gui</b>de (<b>be</b>ta <b>fr</b>om <b>Septe</b>mber 29, 2026). <b>Exa</b>ct <b>word</b>ing: https://docs.aws.amazon.com/aws-certification/latest/machine-learning-engineer-associate-02/machine-learning-engineer-associate-02.html

### Task 1.1: Collect and store data
- **1.1.1** <b>Extr</b>act <b>da</b>ta <b>fr</b>om <b>sour</b>ces (<b>Sim</b>ple <b>Stor</b>age <b>Serv</b>ice [S3], <b>Elas</b>tic <b>Blo</b>ck <b>Sto</b>re [EBS], <b>Elas</b>tic <b>Fi</b>le <b>Sys</b>tem [EFS], <b>Relat</b>ional <b>Data</b>base <b>Serv</b>ice [RDS], DynamoDB, OpenSearch).
- **1.1.2** <b>Cho</b>ose <b>a</b>nd <b>confi</b>gure <b>stor</b>age <b>b</b>y <b>co</b>st, <b>perfor</b>mance, <b>da</b>ta <b>struc</b>ture <b>a</b>nd <b>compl</b>iance.
- **1.1.3** <b>Troubl</b>eshoot <b>inges</b>tion/<b>stor</b>age <b>capa</b>city <b>a</b>nd <b>scalab</b>ility <b>iss</b>ues.
- **1.1.4** <b>Ing</b>est <b>strea</b>ming <b>da</b>ta (<b>Kine</b>sis, <b>Apa</b>che <b>Fli</b>nk, <b>Apa</b>che <b>Kaf</b>ka).
- **1.1.5** <b>Ing</b>est <b>a</b>nd <b>wri</b>te <b>approp</b>riate <b>form</b>ats (<b>Parq</b>uet, JavaScript <b>Obj</b>ect <b>Nota</b>tion [JSON], <b>Com</b>ma-<b>Separ</b>ated <b>Val</b>ues [CSV], [Optimized Row Columnar [ORC]](00-ml-basics.md#file-formats)) <b>b</b>y <b>acc</b>ess <b>patt</b>ern.
- **1.1.6** <b>Mer</b>ge <b>da</b>ta <b>fr</b>om <b>mult</b>iple <b>sour</b>ces (<b>co</b>de, <b>Gl</b>ue, <b>Spa</b>rk).
- **1.1.7** 🆕 <b>Confi</b>gure <b>scal</b>able <b>vec</b>tor <b>datab</b>ases (OpenSearch, RDS <b>wi</b>th <b>pgve</b>ctor, S3).
- **1.1.8** 🆕 <b>Ing</b>est <b>a</b>nd <b>sto</b>re <b>dive</b>rse <b>da</b>ta <b>typ</b>es (<b>te</b>xt, <b>ima</b>ges, <b>aud</b>io).
- **1.1.9** <b>Ing</b>est <b>da</b>ta <b>in</b>to SageMaker <b>Feat</b>ure <b>Sto</b>re.

### Task 1.2: Perform data transformation, feature engineering and pre-processing
- **1.2.1** <b>Trans</b>form <b>da</b>ta <b>wi</b>th <b>Gl</b>ue, DataBrew, <b>Spa</b>rk <b>o</b>n <b>Elas</b>tic MapReduce (EMR), SageMaker <b>Da</b>ta <b>Wran</b>gler.
- **1.2.2** <b>Cre</b>ate <b>a</b>nd <b>man</b>age <b>feat</b>ures (SageMaker <b>Feat</b>ure <b>Sto</b>re).
- **1.2.3** <b>Trans</b>form <b>strea</b>ming <b>da</b>ta (<b>Lam</b>bda, <b>Spa</b>rk).
- **1.2.4** <b>Feat</b>ure <b>engine</b>ering (<b>scal</b>ing, [<b>standard</b>ization](00-ml-basics.md#feature-scaling), <b>split</b>ting, <b>binn</b>ing, [<b>l</b>og <b>trans</b>form](00-ml-basics.md#other-transformations), <b>normali</b>zation).
- **1.2.5** 🆕 <b>Confi</b>gure <b>a</b>nd <b>u</b>se <b>embed</b>ding <b>mod</b>els <b>f</b>or <b>te</b>xt <b>a</b>nd <b>ima</b>ge <b>da</b>ta.
- **1.2.6** 🆕 <b>Adva</b>nced <b>te</b>xt <b>p</b>re-<b>proce</b>ssing (<b>tokeni</b>zation, <b>dom</b>ain-<b>spec</b>ific [<b>augmen</b>tation](00-ml-basics.md#data-augmentation)).
- **1.2.7** 🆕 <b>Prep</b>are <b>docum</b>ents <b>f</b>or RAG ([<b>chun</b>king](00-ml-basics.md#chunking), <b>meta</b>data <b>extra</b>ction).
- **1.2.8** 🆕 <b>Ma</b>sk, <b>red</b>act <b>a</b>nd <b>anony</b>mize <b>da</b>ta.
- **1.2.9** 🆕 <b>Prep</b>are <b>da</b>ta <b>f</b>or <b>Found</b>ation <b>Mod</b>el (FM) <b>fi</b>ne-<b>tun</b>ing, <b>conti</b>nued <b>p</b>re-<b>trai</b>ning <b>a</b>nd <b>distil</b>lation.

### Task 1.3: Validate data quality and manage bias
- **1.3.1** <b>Vali</b>date <b>da</b>ta <b>qual</b>ity (DataBrew, <b>Gl</b>ue <b>Da</b>ta <b>Qual</b>ity).
- **1.3.2** <b>Lab</b>el <b>a</b>nd <b>anno</b>tate <b>da</b>ta.
- **1.3.3** <b>Iden</b>tify <b>a</b>nd <b>miti</b>gate <b>bi</b>as (<b>data</b>set <b>split</b>ting, <b>shuff</b>ling, <b>augmen</b>tation).
- **1.3.4** 🆕 <b>Opti</b>mize <b>multi</b>modal <b>da</b>ta <b>distrib</b>utions <b>wi</b>th <b>bi</b>as <b>metr</b>ics <b>acr</b>oss <b>nume</b>ric, <b>te</b>xt <b>a</b>nd <b>ima</b>ge <b>da</b>ta.
- **1.3.5** <b>Reso</b>lve [<b>cla</b>ss <b>imbal</b>ance](00-ml-basics.md#class-imbalance) <b>i</b>n <b>nume</b>ric, <b>te</b>xt <b>a</b>nd <b>ima</b>ge <b>data</b>sets.
- **1.3.6** 🆕 <b>Vali</b>date <b>Artif</b>icial <b>Intell</b>igence (AI) <b>trai</b>ning <b>da</b>ta <b>integ</b>rity (<b>pro</b>mpt-<b>resp</b>onse <b>pa</b>ir [<b>valid</b>ation](00-ml-basics.md#training-validation-and-test-sets), <b>cont</b>ent <b>saf</b>ety <b>scree</b>ning).
- **1.3.7** 🆕 <b>Cle</b>an <b>da</b>ta (<b>outl</b>iers, <b>miss</b>ing <b>da</b>ta [<b>imput</b>ation](00-ml-basics.md#data-cleaning), <b>dedupli</b>cation).

---

## Task 1.1: Collect and store data

> **Why this task exists.** <b>A</b> <b>mach</b>ine <b>lear</b>ning (ML) <b>mod</b>el <b>i</b>s <b>on</b>ly <b>a</b>s <b>go</b>od <b>a</b>s <b>t</b>he <b>da</b>ta <b>i</b>t <b>lea</b>rns <b>fr</b>om. <b>Bef</b>ore <b>a</b>ny <b>trai</b>ning <b>happ</b>ens, <b>some</b>one <b>h</b>as <b>t</b>o <b>fi</b>nd <b>t</b>he <b>da</b>ta (<b>i</b>t <b>liv</b>es <b>i</b>n <b>datab</b>ases, <b>fil</b>es, <b>lo</b>gs, <b>stre</b>ams), <b>mo</b>ve <b>i</b>t <b>somew</b>here ML <b>too</b>ls <b>c</b>an <b>re</b>ad <b>quic</b>kly, <b>a</b>nd <b>sto</b>re <b>i</b>t <b>i</b>n <b>a</b> <b>for</b>mat <b>a</b>nd <b>pla</b>ce <b>th</b>at <b>i</b>s <b>che</b>ap, <b>fa</b>st <b>a</b>nd <b>lega</b>lly <b>sa</b>fe. <b>Th</b>is <b>ta</b>sk <b>i</b>s <b>th</b>at "<b>plum</b>bing".

### Extracting from data sources (skill 1.1.1) `[also: DEA]`

**What it is.** <b>Yo</b>ur <b>trai</b>ning <b>da</b>ta <b>alm</b>ost <b>nev</b>er <b>sta</b>rts <b>i</b>n <b>o</b>ne <b>ti</b>dy <b>pla</b>ce. <b>I</b>t <b>mig</b>ht <b>b</b>e <b>fil</b>es <b>i</b>n <b>a</b> <b>buc</b>ket, <b>ro</b>ws <b>i</b>n <b>a</b> <b>data</b>base, <b>ite</b>ms <b>i</b>n <b>a</b> NoSQL <b>tab</b>le <b>o</b>r <b>docum</b>ents <b>i</b>n <b>a</b> <b>sea</b>rch <b>eng</b>ine. "<b>Extra</b>cting" <b>mea</b>ns <b>gett</b>ing <b>a</b> <b>co</b>py <b>o</b>f <b>i</b>t <b>o</b>ut <b>o</b>f <b>whe</b>re <b>i</b>t <b>liv</b>es <b>a</b>nd <b>in</b>to <b>a</b> <b>pla</b>ce <b>t</b>he ML <b>too</b>ls <b>c</b>an <b>re</b>ad, <b>idea</b>lly <b>with</b>out <b>slow</b>ing <b>do</b>wn <b>t</b>he <b>produ</b>ction <b>sys</b>tem <b>th</b>at <b>crea</b>ted <b>i</b>t.

**The big idea: copy first, never train against the live system.** <b>Trai</b>ning <b>rea</b>ds <b>t</b>he <b>sa</b>me <b>da</b>ta <b>ma</b>ny <b>tim</b>es (<b>on</b>ce <b>p</b>er <b>pa</b>ss <b>ov</b>er <b>t</b>he <b>da</b>ta, <b>cal</b>led <b>a</b>n *<b>epo</b>ch*). <b>I</b>f <b>i</b>t <b>d</b>id <b>th</b>at <b>agai</b>nst <b>yo</b>ur <b>produ</b>ction <b>data</b>base, <b>i</b>t <b>wou</b>ld <b>sl</b>ow <b>do</b>wn <b>re</b>al <b>custo</b>mers. <b>S</b>o <b>t</b>he <b>patt</b>ern <b>i</b>s: <b>ta</b>ke <b>a</b> <b>snap</b>shot <b>o</b>r <b>exp</b>ort <b>in</b>to **Amazon Simple Storage Service (S3)**, <b>th</b>en <b>tra</b>in <b>fr</b>om S3.

**How each source is read:**

| <b>Sou</b>rce | <b>Wh</b>at <b>i</b>t <b>i</b>s (<b>pla</b>in <b>Engl</b>ish) | <b>H</b>ow <b>Mach</b>ine <b>Lear</b>ning (ML) <b>workf</b>lows <b>re</b>ad <b>i</b>t |
|---|---|---|
| **Amazon S3** | <b>Unlim</b>ited, <b>che</b>ap, <b>dura</b>ble "<b>fold</b>ers <b>o</b>f <b>fil</b>es" <b>i</b>n <b>t</b>he <b>clo</b>ud. <b>T</b>he <b>defa</b>ult **data lake** (<b>o</b>ne <b>pla</b>ce <b>hold</b>ing <b>a</b>ll <b>r</b>aw <b>a</b>nd <b>prep</b>ared <b>da</b>ta) <b>f</b>or ML | SageMaker <b>trai</b>ning <b>rea</b>ds S3 <b>v</b>ia <b>inp</b>ut <b>mod</b>es (<b>bel</b>ow); <b>Proce</b>ssing <b>jo</b>bs, <b>Gl</b>ue, EMR, <b>Ath</b>ena, <b>Da</b>ta <b>Wran</b>gler <b>re</b>ad <b>dire</b>ctly; S3 <b>Sel</b>ect <b>f</b>or <b>subs</b>ets |
| **Amazon Elastic Block Store (EBS)** | <b>A</b> <b>virt</b>ual <b>ha</b>rd <b>di</b>sk <b>plug</b>ged <b>in</b>to <b>o</b>ne <b>ser</b>ver | <b>Blo</b>ck <b>stor</b>age <b>atta</b>ched <b>t</b>o <b>Elas</b>tic <b>Comp</b>ute <b>Clo</b>ud (EC2)/<b>note</b>book/<b>trai</b>ning <b>insta</b>nces (<b>Fi</b>le <b>mo</b>de <b>cop</b>ies S3 <b>da</b>ta <b>on</b>to <b>t</b>he <b>trai</b>ning <b>inst</b>ance's EBS <b>vol</b>ume) |
| **Amazon Elastic File System (EFS)** | <b>A</b> <b>sha</b>red <b>netw</b>ork <b>dri</b>ve <b>ma</b>ny <b>serv</b>ers <b>c</b>an <b>mou</b>nt <b>a</b>t <b>on</b>ce | <b>Sha</b>red <b>Netw</b>ork <b>Fi</b>le <b>Sys</b>tem (NFS) <b>fi</b>le <b>sys</b>tem; SageMaker <b>trai</b>ning <b>c</b>an <b>mou</b>nt EFS <b>a</b>s <b>a</b> <b>da</b>ta <b>sou</b>rce (<b>n</b>o <b>co</b>py; <b>go</b>od <b>f</b>or <b>sha</b>red, <b>itera</b>tive <b>experi</b>ments <b>i</b>n <b>a</b> <b>Virt</b>ual <b>Priv</b>ate <b>Clo</b>ud [VPC]) |
| **Amazon FSx for Lustre** | <b>A</b> <b>ve</b>ry <b>fa</b>st <b>sha</b>red <b>dri</b>ve <b>bui</b>lt <b>f</b>or <b>hi</b>gh-<b>perfor</b>mance <b>compu</b>ting, <b>lin</b>ked <b>t</b>o <b>a</b>n S3 <b>buc</b>ket (S3 <b>obje</b>cts <b>app</b>ear <b>a</b>s <b>fil</b>es) | <b>Hi</b>gh-<b>throu</b>ghput <b>para</b>llel <b>fi</b>le <b>sys</b>tem <b>lin</b>ked <b>t</b>o S3; <b>fast</b>est <b>trai</b>ning <b>inp</b>ut <b>f</b>or <b>lar</b>ge <b>data</b>sets <b>a</b>nd <b>repe</b>ated [<b>epo</b>chs](00-ml-basics.md#epoch-batch-step-and-learning-rate) (<b>requ</b>ires VPC) |
| **Amazon Relational Database Service (RDS) / Aurora** | <b>Mana</b>ged SQL <b>datab</b>ases (<b>ro</b>ws <b>a</b>nd <b>colu</b>mns) | <b>Exp</b>ort <b>snaps</b>hots <b>t</b>o S3 (<b>Parq</b>uet), <b>Struc</b>tured <b>Que</b>ry <b>Lang</b>uage (SQL) <b>extra</b>ction <b>v</b>ia <b>Gl</b>ue JDBC/<b>Da</b>ta <b>Wran</b>gler/<b>Proce</b>ssing <b>jo</b>bs, <b>Reds</b>hift/<b>Ath</b>ena <b>feder</b>ated <b>quer</b>ies, <b>ze</b>ro-ETL <b>t</b>o <b>Reds</b>hift |
| **Amazon DynamoDB** | <b>A</b> <b>mana</b>ged NoSQL <b>k</b>ey-<b>val</b>ue/<b>docu</b>ment <b>tab</b>le | **Export to S3** (<b>poi</b>nt-<b>i</b>n-<b>ti</b>me, <b>n</b>o <b>capa</b>city <b>us</b>ed) <b>f</b>or <b>trai</b>ning; <b>Stre</b>ams <b>f</b>or <b>increm</b>ental <b>chan</b>ges; <b>Gl</b>ue <b>conne</b>ctor |
| **Amazon OpenSearch Service** | <b>A</b> <b>mana</b>ged <b>sea</b>rch <b>a</b>nd <b>analy</b>tics <b>eng</b>ine <b>f</b>or <b>docum</b>ents <b>a</b>nd <b>lo</b>gs | <b>Que</b>ry/<b>scr</b>oll <b>Applic</b>ation <b>Progra</b>mming <b>Inter</b>face (API) <b>expo</b>rts, OpenSearch <b>Inges</b>tion <b>pipel</b>ines, <b>snaps</b>hots <b>t</b>o S3 |
| **Amazon Redshift** | <b>A</b> <b>mana</b>ged <b>da</b>ta <b>wareh</b>ouse (SQL <b>o</b>n <b>hu</b>ge <b>tab</b>les) | `UNLOAD` <b>t</b>o S3 (<b>Parq</b>uet), <b>Reds</b>hift ML, <b>Da</b>ta <b>Wran</b>gler/<b>Ath</b>ena <b>conne</b>ctors |
| **Others** | <b>Asso</b>rted <b>help</b>ers | <b>Ath</b>ena (SQL <b>ov</b>er S3), <b>La</b>ke <b>Forma</b>tion-<b>gove</b>rned <b>tab</b>les, <b>Kine</b>sis/MSK <b>stre</b>ams, DataSync/<b>Stor</b>age <b>Gate</b>way <b>f</b>or <b>o</b>n-<b>pr</b>em <b>fil</b>es |

<b>Not</b>es <b>th</b>at <b>ma</b>ke <b>t</b>he <b>tab</b>le <b>ma</b>ke <b>sen</b>se:
- **DynamoDB "Export to S3"** <b>rea</b>ds <b>fr</b>om <b>t</b>he <b>tab</b>le's <b>back</b>ups (<b>poi</b>nt-<b>i</b>n-<b>ti</b>me <b>reco</b>very), <b>s</b>o <b>i</b>t <b>cons</b>umes **no read capacity**. <b>Th</b>at <b>i</b>s <b>w</b>hy <b>i</b>t <b>i</b>s <b>t</b>he <b>sa</b>fe <b>w</b>ay <b>t</b>o <b>g</b>et <b>trai</b>ning <b>da</b>ta <b>o</b>ut <b>o</b>f <b>a</b> <b>produ</b>ction <b>tab</b>le.
- **Zero-ETL** (<b>Extr</b>act, <b>Trans</b>form, <b>Lo</b>ad) <b>mea</b>ns AWS <b>contin</b>uously <b>repli</b>cates <b>a</b>n <b>Aur</b>ora/RDS <b>data</b>base <b>in</b>to <b>Reds</b>hift <b>f</b>or <b>y</b>ou, <b>wi</b>th <b>n</b>o <b>pipe</b>line <b>t</b>o <b>bui</b>ld.
- **S3 Select** <b>le</b>ts <b>y</b>ou <b>pu</b>ll <b>on</b>ly <b>pa</b>rt <b>o</b>f <b>a</b> <b>lar</b>ge <b>obj</b>ect (<b>a</b> <b>f</b>ew <b>ro</b>ws <b>o</b>r <b>colu</b>mns) <b>inst</b>ead <b>o</b>f <b>downlo</b>ading <b>t</b>he <b>who</b>le <b>fi</b>le. <b>N</b>o <b>lon</b>ger <b>op</b>en <b>t</b>o <b>n</b>ew <b>custo</b>mers.
- **Athena** <b>le</b>ts <b>y</b>ou <b>r</b>un SQL <b>dire</b>ctly <b>agai</b>nst <b>fil</b>es <b>i</b>n S3 <b>with</b>out <b>load</b>ing <b>th</b>em <b>anyw</b>here. **Lake Formation** <b>ad</b>ds <b>permis</b>sions <b>o</b>n <b>t</b>op <b>o</b>f S3 <b>tab</b>les. **DataSync** <b>a</b>nd **Storage Gateway** <b>mo</b>ve <b>fil</b>es <b>fr</b>om <b>o</b>n-<b>prem</b>ises <b>serv</b>ers <b>t</b>o AWS.

**How SageMaker training gets the data (input modes).** <b>Wh</b>en <b>y</b>ou <b>sta</b>rt <b>a</b> <b>trai</b>ning <b>j</b>ob, SageMaker <b>laun</b>ches <b>a</b> <b>ser</b>ver (<b>a</b>n *<b>inst</b>ance*). <b>T</b>he <b>inp</b>ut <b>mo</b>de <b>deci</b>des <b>h</b>ow <b>da</b>ta <b>ge</b>ts <b>fr</b>om S3 <b>on</b>to <b>th</b>at <b>ser</b>ver:
- **File mode** (<b>defa</b>ult): <b>downl</b>oads <b>t</b>he <b>fu</b>ll <b>data</b>set <b>t</b>o <b>t</b>he <b>inst</b>ance's <b>loc</b>al <b>stor</b>age <b>bef</b>ore <b>trai</b>ning <b>sta</b>rts. <b>Sim</b>ple, <b>b</b>ut <b>the</b>re <b>i</b>s <b>a</b> <b>star</b>tup <b>del</b>ay <b>whi</b>le <b>i</b>t <b>cop</b>ies, <b>a</b>nd <b>y</b>ou <b>ne</b>ed <b>eno</b>ugh <b>di</b>sk <b>spa</b>ce.
- **Pipe mode**: <b>stre</b>ams <b>da</b>ta <b>fr</b>om S3 <b>in</b>to <b>t</b>he <b>algor</b>ithm <b>thro</b>ugh <b>Lin</b>ux FIFOs (<b>fir</b>st-<b>i</b>n-<b>fir</b>st-<b>o</b>ut <b>pip</b>es, <b>li</b>ke <b>a</b> <b>conv</b>eyor <b>be</b>lt, <b>inst</b>ead <b>o</b>f <b>copy</b>ing <b>a</b> <b>who</b>le <b>fi</b>le <b>fir</b>st). <b>I</b>t <b>wor</b>ks <b>wi</b>th <b>bui</b>lt-<b>i</b>n <b>algor</b>ithms <b>usi</b>ng RecordIO-<b>prot</b>obuf/CSV; <b>sta</b>rts <b>fas</b>ter <b>a</b>nd <b>us</b>es <b>le</b>ss <b>di</b>sk.
- **FastFile mode**: <b>expo</b>ses S3 <b>obje</b>cts <b>a</b>s <b>a</b> <b>Port</b>able <b>Opera</b>ting <b>Sys</b>tem <b>Inter</b>face (POSIX) <b>fi</b>le <b>sys</b>tem (<b>loo</b>ks <b>li</b>ke <b>nor</b>mal <b>fil</b>es <b>t</b>o <b>yo</b>ur <b>co</b>de) <b>a</b>nd <b>stre</b>ams <b>ea</b>ch <b>fi</b>le <b>o</b>n <b>dem</b>and. <b>I</b>t <b>i</b>s <b>t</b>he <b>be</b>st <b>o</b>f <b>bo</b>th: <b>fa</b>st <b>sta</b>rt, <b>a</b>nd <b>i</b>t <b>wor</b>ks <b>wi</b>th <b>a</b>ny <b>scr</b>ipt.
- **FSx for Lustre** / **EFS** <b>fi</b>le <b>sys</b>tem <b>da</b>ta <b>sour</b>ces: <b>n</b>o <b>down</b>load <b>a</b>t <b>a</b>ll, <b>hi</b>gh <b>throu</b>ghput, <b>a</b>nd <b>t</b>he <b>sa</b>me <b>da</b>ta <b>c</b>an <b>b</b>e <b>sha</b>red <b>acr</b>oss <b>ma</b>ny <b>jo</b>bs.
- **Distribution** (<b>h</b>ow <b>da</b>ta <b>i</b>s <b>spr</b>ead <b>wh</b>en <b>y</b>ou <b>tra</b>in <b>o</b>n <b>seve</b>ral <b>insta</b>nces): `FullyReplicated` <b>giv</b>es <b>eve</b>ry <b>inst</b>ance <b>t</b>he <b>who</b>le <b>data</b>set; **`ShardedByS3Key`** <b>giv</b>es <b>ea</b>ch <b>inst</b>ance <b>a</b> <b>diffe</b>rent <b>sub</b>set <b>o</b>f S3 <b>obje</b>cts, <b>whi</b>ch <b>i</b>s <b>wh</b>at <b>y</b>ou <b>wa</b>nt <b>f</b>or [<b>distri</b>buted <b>trai</b>ning](00-ml-basics.md#distributed-training).

**Exam traps:**
- "<b>Trai</b>ning <b>star</b>tup <b>i</b>s <b>sl</b>ow <b>beca</b>use <b>t</b>he <b>data</b>set <b>down</b>load <b>tak</b>es <b>lo</b>ng" → **FastFile/Pipe mode** <b>o</b>r **FSx for Lustre**.
- "<b>Tra</b>in <b>o</b>n DynamoDB <b>da</b>ta <b>with</b>out <b>affec</b>ting <b>produ</b>ction" → **DynamoDB export to S3**.
- "<b>Extr</b>act <b>relat</b>ional <b>da</b>ta <b>t</b>o S3 <b>f</b>or <b>trai</b>ning" → **RDS snapshot export to S3 / Glue job**.

### Storage decisions: cost, performance, structure, compliance (skill 1.1.2) `[also: DEA, SAA]`

**What it is.** "<b>Whe</b>re <b>sho</b>uld <b>t</b>he <b>da</b>ta <b>li</b>ve?" <b>i</b>s <b>a</b> <b>tra</b>de-<b>o</b>ff <b>betw</b>een <b>fo</b>ur <b>thi</b>ngs: **cost** (<b>h</b>ow <b>mu</b>ch <b>p</b>er GB), **performance** (<b>h</b>ow <b>fa</b>st <b>c</b>an <b>i</b>t <b>b</b>e <b>re</b>ad), **structure** (<b>fil</b>es, <b>tab</b>les, <b>vect</b>ors?) <b>a</b>nd **compliance** (<b>w</b>ho <b>m</b>ay <b>s</b>ee <b>i</b>t, <b>whe</b>re <b>i</b>s <b>i</b>t <b>allo</b>wed <b>t</b>o <b>s</b>it). AWS <b>off</b>ers <b>a</b> <b>diffe</b>rent <b>sto</b>re <b>f</b>or <b>ea</b>ch <b>cor</b>ner <b>o</b>f <b>th</b>at <b>tra</b>de-<b>o</b>ff.

**How to choose (after you know what each does):**

| <b>Ne</b>ed | <b>Cho</b>ose |
|---|---|
| <b>Mass</b>ive, <b>che</b>ap, <b>dura</b>ble <b>r</b>aw <b>a</b>nd <b>cura</b>ted <b>data</b>sets | **S3** (<b>Stan</b>dard → <b>Intell</b>igent-<b>Tier</b>ing/IA/<b>Glac</b>ier <b>v</b>ia <b>lifec</b>ycle) |
| <b>Ult</b>ra-<b>l</b>ow <b>late</b>ncy <b>obj</b>ect <b>acc</b>ess <b>c</b>o-<b>loca</b>ted <b>wi</b>th <b>trai</b>ning | **S3 Express One Zone** |
| <b>Hi</b>gh-<b>throu</b>ghput <b>repe</b>ated <b>trai</b>ning <b>rea</b>ds | **FSx for Lustre** (S3-<b>lin</b>ked) |
| <b>Sha</b>red <b>noteb</b>ooks/<b>fil</b>es <b>acr</b>oss <b>insta</b>nces | **EFS** |
| <b>Struc</b>tured <b>analy</b>tics/<b>feat</b>ure <b>explor</b>ation | **Redshift**, **Athena** <b>o</b>n <b>Parq</b>uet |
| <b>L</b>ow-<b>late</b>ncy <b>onl</b>ine <b>feat</b>ures <b>a</b>t [<b>infer</b>ence](00-ml-basics.md#machine-learning) | **SageMaker Feature Store online store** (<b>o</b>r DynamoDB/ElastiCache) |
| <b>Histo</b>rical <b>feat</b>ures <b>f</b>or <b>trai</b>ning | **Feature Store offline store** (S3, <b>Iceb</b>erg/<b>Gl</b>ue <b>tab</b>les) |
| <b>Vec</b>tor <b>simil</b>arity <b>sea</b>rch | OpenSearch, <b>Aur</b>ora/RDS <b>pgve</b>ctor, S3 <b>Vect</b>ors (<b>bel</b>ow) |
| <b>Medi</b>cal <b>reco</b>rds (FHIR) | **AWS HealthLake** |

<b>Wh</b>at <b>t</b>he <b>unfam</b>iliar <b>nam</b>es <b>me</b>an:
- **Storage classes and lifecycle**: S3 <b>h</b>as <b>pri</b>ce <b>tie</b>rs. *<b>Stan</b>dard* <b>i</b>s <b>f</b>or <b>h</b>ot <b>da</b>ta <b>y</b>ou <b>re</b>ad <b>oft</b>en. *<b>Infre</b>quent <b>Acc</b>ess (IA)* <b>a</b>nd *<b>Glac</b>ier* <b>a</b>re <b>mu</b>ch <b>chea</b>per <b>p</b>er GB <b>b</b>ut <b>co</b>st <b>mo</b>re (<b>o</b>r <b>ta</b>ke <b>ti</b>me) <b>t</b>o <b>re</b>ad. <b>A</b> **lifecycle rule** <b>mov</b>es <b>obje</b>cts <b>do</b>wn <b>t</b>he <b>tie</b>rs <b>automat</b>ically <b>a</b>s <b>th</b>ey <b>a</b>ge (<b>f</b>or <b>exam</b>ple, "<b>aft</b>er 90 <b>da</b>ys <b>mo</b>ve <b>t</b>o <b>Glac</b>ier"). **Intelligent-Tiering** <b>mov</b>es <b>th</b>em <b>f</b>or <b>y</b>ou <b>bas</b>ed <b>o</b>n <b>act</b>ual <b>acc</b>ess <b>wh</b>en <b>y</b>ou <b>d</b>on't <b>kn</b>ow <b>t</b>he <b>patt</b>ern.
- **S3 Express One Zone**: <b>a</b> <b>prem</b>ium S3 <b>cla</b>ss <b>ke</b>pt <b>i</b>n <b>a</b> <b>sin</b>gle <b>Availa</b>bility <b>Zo</b>ne <b>f</b>or <b>sin</b>gle-<b>dig</b>it-<b>millis</b>econd <b>acc</b>ess, <b>ide</b>al <b>wh</b>en <b>a</b> <b>trai</b>ning <b>clus</b>ter <b>nee</b>ds <b>ve</b>ry <b>fa</b>st <b>sma</b>ll <b>rea</b>ds.
- **FHIR** (<b>Fa</b>st <b>Healt</b>hcare <b>Interope</b>rability <b>Resou</b>rces) <b>i</b>s <b>t</b>he <b>stan</b>dard <b>for</b>mat <b>f</b>or <b>hea</b>lth <b>reco</b>rds; **HealthLake** <b>sto</b>res <b>a</b>nd <b>inde</b>xes <b>th</b>em.

**Performance levers** (<b>ma</b>ke <b>rea</b>ds <b>fa</b>st): <b>colu</b>mnar <b>form</b>ats, <b>partit</b>ioning (<b>b</b>y <b>da</b>te/<b>lab</b>el), <b>fi</b>le <b>siz</b>es ~100 MB–1 GB, <b>compre</b>ssion (<b>Sna</b>ppy/GZIP), <b>avo</b>id <b>mill</b>ions <b>o</b>f <b>ti</b>ny <b>fil</b>es (<b>eve</b>ry <b>fi</b>le <b>cos</b>ts <b>a</b> <b>requ</b>est <b>a</b>nd <b>a</b> <b>loo</b>kup), S3 <b>pre</b>fix <b>parall</b>elism (S3 <b>sca</b>les <b>requ</b>est <b>ra</b>te <b>p</b>er <b>pre</b>fix, <b>s</b>o <b>sprea</b>ding <b>ke</b>ys <b>acr</b>oss <b>seve</b>ral <b>pref</b>ixes <b>le</b>ts <b>ma</b>ny <b>read</b>ers <b>wo</b>rk <b>i</b>n <b>para</b>llel).

**Cost levers** (<b>ma</b>ke <b>stor</b>age <b>che</b>ap): <b>lifec</b>ycle <b>tier</b>ing, <b>Intell</b>igent-<b>Tier</b>ing <b>f</b>or <b>unkn</b>own <b>acc</b>ess, <b>del</b>ete <b>interm</b>ediate <b>artif</b>acts, <b>comp</b>ress, <b>Sp</b>ot (<b>spa</b>re AWS <b>capa</b>city <b>so</b>ld <b>a</b>t <b>a</b> <b>disc</b>ount <b>th</b>at <b>c</b>an <b>b</b>e <b>recla</b>imed) <b>f</b>or <b>proce</b>ssing.

**Compliance** (<b>ma</b>ke <b>stor</b>age <b>sa</b>fe <b>a</b>nd <b>law</b>ful):
- **Encryption** <b>wi</b>th <b>K</b>ey <b>Manag</b>ement <b>Serv</b>ice (KMS) <b>o</b>n S3, <b>o</b>n <b>t</b>he EBS <b>volu</b>mes <b>o</b>f <b>trai</b>ning/<b>endp</b>oint <b>insta</b>nces, <b>a</b>nd <b>o</b>n <b>Feat</b>ure <b>Sto</b>re.
- **Lake Formation** <b>giv</b>es <b>fi</b>ne-<b>grai</b>ned <b>acc</b>ess (<b>do</b>wn <b>t</b>o <b>col</b>umn/<b>r</b>ow <b>lev</b>el).
- **Macie** <b>sca</b>ns S3 <b>t</b>o <b>fi</b>nd PII (<b>perso</b>nally <b>identi</b>fiable <b>inform</b>ation <b>su</b>ch <b>a</b>s <b>nam</b>es <b>a</b>nd <b>ca</b>rd <b>numb</b>ers).
- **Data residency**: <b>cho</b>ose <b>t</b>he <b>Reg</b>ion <b>whe</b>re <b>t</b>he <b>l</b>aw <b>sa</b>ys <b>da</b>ta <b>mu</b>st <b>st</b>ay.
- **S3 Object Lock** <b>mak</b>es <b>data</b>sets <b>immut</b>able (<b>can</b>not <b>b</b>e <b>chan</b>ged <b>o</b>r <b>dele</b>ted) <b>f</b>or <b>aud</b>it.
- **VPC-only access**: VPC <b>endpo</b>ints <b>pl</b>us <b>a</b> <b>buc</b>ket <b>pol</b>icy <b>s</b>o <b>da</b>ta <b>nev</b>er <b>trav</b>els <b>ov</b>er <b>t</b>he <b>pub</b>lic <b>inte</b>rnet.
- **Versioned datasets** <b>s</b>o <b>y</b>ou <b>c</b>an <b>pro</b>ve <b>whi</b>ch <b>da</b>ta <b>trai</b>ned <b>whi</b>ch <b>mod</b>el.

**Exam traps:**
- "<b>Trai</b>ning <b>da</b>ta <b>cont</b>ains PII; <b>fi</b>nd <b>i</b>t" → **Macie**.
- "<b>Col</b>umn-<b>lev</b>el <b>acc</b>ess <b>t</b>o <b>trai</b>ning <b>tab</b>les" → **Lake Formation**.
- "<b>Chea</b>pest <b>stor</b>age <b>f</b>or <b>o</b>ld <b>trai</b>ning <b>snaps</b>hots" → **S3 lifecycle to Glacier**.

### Troubleshooting ingestion and storage capacity (skill 1.1.3) `[also: DEA]`

**What it is.** <b>Da</b>ta <b>pipel</b>ines <b>bre</b>ak <b>a</b>t <b>predic</b>table <b>cho</b>ke <b>poi</b>nts: <b>a</b> <b>str</b>eam <b>h</b>as <b>t</b>oo <b>lit</b>tle <b>throu</b>ghput, <b>a</b> <b>cons</b>umer <b>fal</b>ls <b>beh</b>ind, <b>a</b> <b>di</b>sk <b>i</b>s <b>t</b>oo <b>sma</b>ll, <b>a</b> <b>tab</b>le <b>throt</b>tles. <b>Ea</b>ch AWS <b>serv</b>ice <b>h</b>as <b>a</b> <b>nam</b>ed <b>symp</b>tom <b>a</b>nd <b>a</b> <b>stan</b>dard <b>f</b>ix. <b>T</b>he <b>patt</b>ern <b>beh</b>ind <b>alm</b>ost <b>a</b>ll <b>o</b>f <b>th</b>em <b>i</b>s: **find which part is the bottleneck, then add capacity or spread load more evenly**.

**Background you need:**
- <b>A</b> **Kinesis stream** <b>i</b>s <b>spl</b>it <b>in</b>to **shards** (<b>para</b>llel <b>lan</b>es). <b>Ea</b>ch <b>sha</b>rd <b>h</b>as <b>a</b> <b>fix</b>ed <b>capa</b>city, <b>a</b>nd <b>reco</b>rds <b>a</b>re <b>rou</b>ted <b>t</b>o <b>a</b> <b>sha</b>rd <b>b</b>y <b>the</b>ir **partition key**. <b>I</b>f <b>o</b>ne <b>k</b>ey <b>i</b>s <b>ve</b>ry <b>popu</b>lar, <b>i</b>ts <b>sha</b>rd <b>overl</b>oads (<b>a</b> "<b>h</b>ot <b>sha</b>rd") <b>whi</b>le <b>t</b>he <b>oth</b>ers <b>s</b>it <b>id</b>le.
- **Consumer lag** <b>mea</b>ns <b>read</b>ers <b>can</b>not <b>ke</b>ep <b>u</b>p <b>wi</b>th <b>writ</b>ers. <b>Kine</b>sis <b>expo</b>ses `IteratorAgeMilliseconds` (<b>h</b>ow <b>o</b>ld <b>t</b>he <b>rec</b>ord <b>bei</b>ng <b>re</b>ad <b>i</b>s); <b>i</b>f <b>i</b>t <b>kee</b>ps <b>ris</b>ing, <b>y</b>ou <b>a</b>re <b>fall</b>ing <b>beh</b>ind.
- S3 <b>retu</b>rns **`503 Slow Down`** <b>wh</b>en <b>t</b>oo <b>ma</b>ny <b>requ</b>ests <b>h</b>it <b>o</b>ne <b>pre</b>fix <b>t</b>oo <b>fa</b>st.

| <b>Symp</b>tom | <b>F</b>ix |
|---|---|
| <b>Kine</b>sis `ProvisionedThroughputExceededException` (<b>y</b>ou <b>wro</b>te <b>fas</b>ter <b>th</b>an <b>t</b>he <b>sha</b>rds <b>all</b>ow) | <b>Mo</b>re <b>sha</b>rds / **on-demand mode**, <b>bet</b>ter <b>parti</b>tion <b>k</b>ey, <b>Kine</b>sis <b>Prod</b>ucer <b>Libr</b>ary (KPL) <b>aggreg</b>ation (<b>pac</b>ks <b>ma</b>ny <b>sma</b>ll <b>reco</b>rds <b>in</b>to <b>o</b>ne), <b>back</b>off (<b>ret</b>ry <b>wi</b>th <b>grow</b>ing <b>del</b>ays) |
| <b>Cons</b>umer <b>l</b>ag (`IteratorAgeMilliseconds` <b>ris</b>ing) | <b>Mo</b>re <b>sha</b>rds, <b>Lam</b>bda <b>parallel</b>ization <b>fac</b>tor (<b>seve</b>ral <b>Lam</b>bda <b>batc</b>hes <b>p</b>er <b>sha</b>rd <b>a</b>t <b>on</b>ce), <b>enha</b>nced <b>f</b>an-<b>o</b>ut (<b>ea</b>ch <b>cons</b>umer <b>ge</b>ts <b>i</b>ts <b>o</b>wn <b>re</b>ad <b>la</b>ne) |
| <b>Fire</b>hose <b>deli</b>very <b>fail</b>ures/<b>back</b>log | <b>Che</b>ck <b>destin</b>ation <b>permis</b>sions, <b>buf</b>fer <b>sett</b>ings, <b>transfo</b>rmation <b>Lam</b>bda <b>err</b>ors (<b>fai</b>led <b>reco</b>rds <b>la</b>nd <b>i</b>n <b>a</b> <b>bac</b>kup <b>buc</b>ket) |
| S3 `503 Slow Down` | <b>Spr</b>ead <b>acr</b>oss <b>pref</b>ixes, <b>back</b>off, <b>few</b>er <b>sma</b>ll <b>requ</b>ests |
| <b>Trai</b>ning <b>j</b>ob <b>fai</b>ls "<b>N</b>o <b>spa</b>ce <b>le</b>ft <b>o</b>n <b>dev</b>ice" | <b>Incr</b>ease **volume size** (`VolumeSizeInGB`), <b>u</b>se FastFile/<b>Pi</b>pe, FSx |
| DynamoDB <b>throt</b>tling <b>dur</b>ing <b>feat</b>ure <b>wri</b>tes | <b>O</b>n-<b>dem</b>and, <b>wri</b>te <b>shar</b>ding (<b>spr</b>ead <b>h</b>ot <b>ke</b>ys), <b>bet</b>ter <b>ke</b>ys |
| <b>Gl</b>ue <b>j</b>ob OOM (<b>o</b>ut <b>o</b>f <b>mem</b>ory)/<b>sl</b>ow | <b>Mo</b>re/<b>big</b>ger <b>work</b>ers (<b>G</b>.2X), <b>autosc</b>aling, <b>partit</b>ioning, <b>push</b>down <b>predi</b>cates (<b>fil</b>ter <b>a</b>t <b>t</b>he <b>sou</b>rce <b>s</b>o <b>le</b>ss <b>da</b>ta <b>i</b>s <b>loa</b>ded) |
| <b>Feat</b>ure <b>Sto</b>re <b>inges</b>tion <b>throt</b>tled | <b>Bat</b>ch <b>wi</b>th `PutRecord` <b>concur</b>rency, <b>inges</b>tion <b>v</b>ia <b>Da</b>ta <b>Wran</b>gler/<b>Spa</b>rk <b>conne</b>ctor, <b>che</b>ck <b>quo</b>tas |
| <b>Serv</b>ice <b>quo</b>tas (<b>insta</b>nces <b>f</b>or <b>trai</b>ning/<b>proce</b>ssing) | <b>Requ</b>est <b>quo</b>ta <b>incr</b>ease <b>p</b>er <b>inst</b>ance <b>ty</b>pe |

**Exam traps:**
- <b>Throt</b>tling <b>o</b>r "<b>exce</b>eded" <b>o</b>n <b>a</b> <b>str</b>eam → <b>mo</b>re <b>sha</b>rds/<b>o</b>n-<b>dem</b>and <b>a</b>nd <b>a</b> <b>bet</b>ter <b>parti</b>tion <b>k</b>ey.
- "<b>Trai</b>ning <b>j</b>ob <b>o</b>ut <b>o</b>f <b>di</b>sk" → <b>big</b>ger `VolumeSizeInGB`, <b>o</b>r <b>str</b>eam <b>wi</b>th FastFile/<b>Pi</b>pe.
- "<b>Can</b>not <b>sta</b>rt <b>N</b> <b>trai</b>ning <b>insta</b>nces" → <b>quo</b>ta <b>incr</b>ease <b>p</b>er <b>inst</b>ance <b>ty</b>pe.

### Ingesting streaming data (skill 1.1.4) `[also: DEA]`

**What streaming is.** <b>So</b>me <b>da</b>ta <b>nev</b>er <b>sto</b>ps <b>arri</b>ving: <b>cli</b>cks, <b>sen</b>sor <b>read</b>ings, <b>paym</b>ents. <b>Inst</b>ead <b>o</b>f <b>wait</b>ing <b>f</b>or <b>a</b> <b>nigh</b>tly <b>fi</b>le, <b>y</b>ou <b>proc</b>ess <b>i</b>t <b>a</b>s <b>i</b>t <b>flo</b>ws. <b>Thi</b>nk <b>o</b>f <b>a</b> **river** (<b>str</b>eam) <b>ver</b>sus <b>a</b> **lake** (<b>bat</b>ch <b>fil</b>es). ML <b>us</b>es <b>stre</b>ams <b>t</b>o <b>comp</b>ute <b>fre</b>sh <b>feat</b>ures (<b>f</b>or <b>exam</b>ple "<b>num</b>ber <b>o</b>f <b>ca</b>rd <b>swi</b>pes <b>i</b>n <b>t</b>he <b>la</b>st 5 <b>minu</b>tes") <b>a</b>nd <b>t</b>o <b>coll</b>ect <b>trai</b>ning <b>eve</b>nts <b>contin</b>uously.

**Amazon Kinesis Data Streams (KDS): a real-time log you read yourself.**
- <b>Ma</b>de <b>o</b>f **shards**; <b>ea</b>ch <b>tak</b>es **1 MB/s or 1,000 records/s in** <b>a</b>nd <b>ser</b>ves **2 MB/s out**.
- <b>Produ</b>cers <b>wri</b>te <b>reco</b>rds <b>wi</b>th <b>a</b> **partition key**; <b>t</b>he <b>sa</b>me <b>k</b>ey <b>alw</b>ays <b>go</b>es <b>t</b>o <b>t</b>he <b>sa</b>me <b>sha</b>rd, <b>whi</b>ch <b>kee</b>ps **ordering per key**.
- <b>Reco</b>rds <b>a</b>re **kept for the retention period** (24 <b>h</b> <b>b</b>y <b>defa</b>ult, <b>u</b>p <b>t</b>o 365 <b>da</b>ys); <b>read</b>ing <b>do</b>es <b>n</b>ot <b>del</b>ete <b>th</b>em, <b>s</b>o <b>seve</b>ral <b>consu</b>mers <b>c</b>an <b>re</b>ad <b>t</b>he <b>sa</b>me <b>da</b>ta <b>a</b>nd <b>y</b>ou <b>c</b>an <b>rep</b>lay.
- **Capacity**: *<b>provis</b>ioned* (<b>y</b>ou <b>pi</b>ck <b>t</b>he <b>sha</b>rd <b>cou</b>nt) <b>o</b>r *<b>o</b>n-<b>dem</b>and* (AWS <b>sca</b>les <b>f</b>or <b>y</b>ou).
- **Consumers**: <b>Lam</b>bda, <b>Kine</b>sis <b>Cli</b>ent <b>Libr</b>ary (KCL) <b>ap</b>ps, <b>Fli</b>nk, <b>Fire</b>hose; **enhanced fan-out** <b>giv</b>es <b>ea</b>ch <b>cons</b>umer <b>i</b>ts <b>o</b>wn <b>dedic</b>ated 2 MB/<b>s</b> <b>p</b>er <b>sha</b>rd <b>s</b>o <b>th</b>ey <b>d</b>on't <b>comp</b>ete.

**Amazon Data Firehose: a delivery truck.** <b>Ful</b>ly <b>mana</b>ged; <b>y</b>ou <b>confi</b>gure <b>a</b> <b>sou</b>rce <b>a</b>nd <b>a</b> <b>destin</b>ation <b>a</b>nd <b>i</b>t <b>batc</b>hes <b>reco</b>rds <b>a</b>nd <b>dro</b>ps <b>th</b>em <b>i</b>n.
- <b>Deli</b>vers <b>t</b>o S3/<b>Reds</b>hift/OpenSearch/<b>Iceb</b>erg <b>tab</b>les <b>wi</b>th **buffering** (<b>i</b>t <b>wai</b>ts <b>t</b>o <b>fi</b>ll <b>a</b> <b>si</b>ze <b>o</b>r <b>ti</b>me <b>thres</b>hold, <b>s</b>o <b>deli</b>very <b>i</b>s <b>ne</b>ar <b>re</b>al-<b>ti</b>me, <b>n</b>ot <b>inst</b>ant).
- **Lambda transformation**: <b>r</b>un <b>yo</b>ur <b>co</b>de <b>o</b>n <b>ea</b>ch <b>bat</b>ch <b>bef</b>ore <b>deli</b>very (<b>cle</b>an, <b>ma</b>sk, <b>enr</b>ich).
- **JSON → Parquet/ORC conversion**: <b>tur</b>ns <b>bul</b>ky <b>r</b>ow-<b>b</b>y-<b>r</b>ow JSON <b>in</b>to <b>comp</b>act <b>colu</b>mnar <b>fil</b>es <b>th</b>at <b>a</b>re <b>f</b>ar <b>chea</b>per <b>t</b>o <b>que</b>ry.
- **Dynamic partitioning**: <b>wri</b>tes <b>in</b>to <b>fold</b>ers <b>b</b>y <b>fie</b>ld <b>val</b>ue (<b>f</b>or <b>exam</b>ple `year=2026/month=12/`).
- <b>Th</b>is <b>i</b>s <b>t</b>he <b>easi</b>est <b>w</b>ay <b>t</b>o <b>la</b>nd <b>strea</b>ming <b>feat</b>ures/<b>eve</b>nts <b>i</b>n S3 <b>f</b>or <b>trai</b>ning.

**Amazon Managed Service for Apache Flink: a stream calculator.** <b>Fli</b>nk <b>i</b>s <b>a</b>n <b>eng</b>ine <b>f</b>or **stateful** [<b>re</b>al-<b>ti</b>me](00-ml-basics.md#inference-modes) <b>proce</b>ssing: <b>i</b>t <b>remem</b>bers <b>thi</b>ngs <b>acr</b>oss <b>eve</b>nts, <b>whi</b>ch <b>le</b>ts <b>i</b>t <b>comp</b>ute **windowed aggregations** (<b>f</b>or <b>exam</b>ple "<b>s</b>um <b>o</b>f <b>t</b>he <b>la</b>st 5 <b>minu</b>tes, <b>upda</b>ted <b>contin</b>uously"). <b>U</b>se <b>i</b>t <b>t</b>o <b>tu</b>rn <b>r</b>aw <b>eve</b>nts <b>in</b>to <b>re</b>al-<b>ti</b>me <b>feat</b>ures <b>a</b>nd <b>wri</b>te <b>th</b>em <b>t</b>o <b>Feat</b>ure <b>Sto</b>re, S3 <b>o</b>r <b>anot</b>her <b>Kine</b>sis <b>str</b>eam.

**Amazon Managed Streaming for Apache Kafka (MSK): hosted Kafka.** <b>Apa</b>che <b>Kaf</b>ka <b>i</b>s <b>a</b> <b>ve</b>ry <b>popu</b>lar <b>op</b>en-<b>sou</b>rce <b>strea</b>ming <b>plat</b>form. MSK <b>ru</b>ns <b>i</b>t <b>f</b>or <b>y</b>ou. <b>Cho</b>ose <b>i</b>t <b>wh</b>en <b>y</b>ou <b>alre</b>ady <b>ha</b>ve <b>Kaf</b>ka <b>produ</b>cers/<b>consu</b>mers <b>y</b>ou <b>d</b>on't <b>wa</b>nt <b>t</b>o <b>rewr</b>ite; **MSK Connect** <b>sin</b>ks (<b>cop</b>ies) <b>top</b>ics <b>t</b>o S3.

**Kinesis Video Streams (KVS)**: <b>inge</b>sts <b>vid</b>eo/<b>aud</b>io <b>stre</b>ams <b>fr</b>om <b>came</b>ras <b>a</b>nd <b>devi</b>ces <b>f</b>or ML (<b>Rekogn</b>ition <b>Vid</b>eo, SageMaker).

**How to choose:**

| <b>Ne</b>ed | <b>Pi</b>ck |
|---|---|
| <b>Re</b>al-<b>ti</b>me, <b>orde</b>red <b>p</b>er <b>k</b>ey, <b>seve</b>ral <b>read</b>ers, <b>rep</b>lay | **KDS** |
| <b>La</b>nd <b>da</b>ta <b>i</b>n S3/<b>Reds</b>hift/OpenSearch <b>wi</b>th <b>n</b>o <b>co</b>de, <b>a</b> <b>min</b>ute <b>o</b>f <b>del</b>ay <b>i</b>s <b>fi</b>ne | **Firehose** |
| <b>Roll</b>ing/<b>wind</b>owed <b>re</b>al-<b>ti</b>me <b>feat</b>ures | **Flink** |
| <b>Alre</b>ady <b>o</b>n <b>Kaf</b>ka | **MSK** |
| <b>Cam</b>era/<b>vid</b>eo <b>fee</b>ds | **KVS** |

**Exam traps:**
- "<b>Comp</b>ute 5-<b>min</b>ute <b>roll</b>ing <b>aggre</b>gates <b>f</b>or <b>re</b>al-<b>ti</b>me <b>fra</b>ud <b>feat</b>ures" → **Flink** → <b>Feat</b>ure <b>Sto</b>re <b>onl</b>ine.
- "<b>La</b>nd <b>clicks</b>tream <b>i</b>n S3 <b>a</b>s <b>Parq</b>uet <b>wi</b>th <b>mini</b>mal <b>co</b>de" → **Firehose**.
- "<b>Exis</b>ting <b>Kaf</b>ka <b>pipe</b>line" → **MSK**.

### Data formats by access pattern (skill 1.1.5) `[also: DEA]`

**What it is.** <b>A</b> *<b>fi</b>le <b>for</b>mat* <b>i</b>s <b>h</b>ow <b>t</b>he <b>byt</b>es <b>o</b>f <b>a</b> <b>data</b>set <b>a</b>re <b>la</b>id <b>o</b>ut. <b>T</b>he <b>sa</b>me <b>tab</b>le <b>sav</b>ed <b>a</b>s CSV, JSON <b>o</b>r <b>Parq</b>uet <b>c</b>an <b>dif</b>fer 10× <b>i</b>n <b>si</b>ze <b>a</b>nd <b>que</b>ry <b>co</b>st. <b>T</b>he <b>k</b>ey <b>spl</b>it <b>i</b>s **row-oriented** (<b>a</b>ll <b>fie</b>lds <b>o</b>f <b>o</b>ne <b>rec</b>ord <b>sto</b>red <b>toge</b>ther: CSV, JSON, <b>Av</b>ro) <b>ver</b>sus **column-oriented** (<b>a</b>ll <b>val</b>ues <b>o</b>f <b>o</b>ne <b>col</b>umn <b>sto</b>red <b>toge</b>ther: <b>Parq</b>uet, ORC).

**Why columnar wins for analytics.** <b>Supp</b>ose <b>a</b> <b>tab</b>le <b>h</b>as 50 <b>colu</b>mns <b>b</b>ut <b>yo</b>ur <b>que</b>ry <b>nee</b>ds 3. <b>A</b> <b>r</b>ow <b>for</b>mat <b>mu</b>st <b>re</b>ad <b>a</b>ll 50 <b>f</b>or <b>eve</b>ry <b>r</b>ow. <b>A</b> <b>colu</b>mnar <b>for</b>mat <b>rea</b>ds <b>on</b>ly <b>tho</b>se 3 <b>colu</b>mns, <b>a</b>nd <b>ea</b>ch <b>col</b>umn <b>compr</b>esses <b>ve</b>ry <b>we</b>ll <b>beca</b>use <b>simi</b>lar <b>val</b>ues <b>s</b>it <b>toge</b>ther. <b>Th</b>at <b>cu</b>ts <b>bo</b>th <b>ti</b>me <b>a</b>nd <b>t</b>he **bytes scanned** (<b>whi</b>ch <b>Ath</b>ena <b>bil</b>ls <b>o</b>n).

| <b>For</b>mat | <b>Be</b>st <b>f</b>or | ML <b>not</b>es |
|---|---|---|
| **CSV** (<b>Com</b>ma-<b>Separ</b>ated <b>Val</b>ues) | <b>Sim</b>ple [<b>tabu</b>lar](00-ml-basics.md#data-types) <b>exch</b>ange | <b>Ma</b>ny <b>bui</b>lt-<b>i</b>n <b>algor</b>ithms <b>acc</b>ept CSV (<b>oft</b>en **label in first column, no header**) |
| **JSON / JSON Lines** (JavaScript <b>Obj</b>ect <b>Nota</b>tion) | <b>Se</b>mi-<b>struc</b>tured, <b>nes</b>ted <b>da</b>ta, <b>Applic</b>ation <b>Progra</b>mming <b>Inter</b>faces (APIs) | **JSONL** (<b>o</b>ne JSON <b>obj</b>ect <b>p</b>er <b>li</b>ne) <b>i</b>s <b>t</b>he <b>stan</b>dard <b>f</b>or **Bedrock fine-tuning/batch inference** <b>a</b>nd SageMaker <b>bat</b>ch <b>trans</b>form <b>inp</b>uts |
| **Parquet** | <b>Analy</b>tics, <b>feat</b>ure <b>tab</b>les, <b>lar</b>ge <b>tabu</b>lar <b>trai</b>ning <b>da</b>ta | <b>Colu</b>mnar, <b>compr</b>essed, <b>split</b>table; <b>Ath</b>ena/<b>Spa</b>rk/<b>Gl</b>ue <b>frie</b>ndly; <b>suppo</b>rted <b>b</b>y XGBoost/<b>Autop</b>ilot |
| **ORC** ([<b>Optim</b>ized <b>R</b>ow <b>Colu</b>mnar](00-ml-basics.md#file-formats)) | <b>Hi</b>ve/<b>Spa</b>rk <b>analy</b>tics | <b>Simi</b>lar <b>t</b>o <b>Parq</b>uet |
| **Avro** | <b>Strea</b>ming <b>wi</b>th <b>sch</b>ema <b>evolu</b>tion (<b>t</b>he <b>sch</b>ema <b>trav</b>els <b>wi</b>th <b>t</b>he <b>da</b>ta <b>a</b>nd <b>c</b>an <b>cha</b>nge <b>saf</b>ely) | <b>R</b>ow-<b>bas</b>ed |
| **RecordIO-protobuf** | SageMaker <b>bui</b>lt-<b>i</b>n <b>algor</b>ithms | <b>Mo</b>st <b>effic</b>ient <b>f</b>or <b>Pi</b>pe <b>mo</b>de |
| **Images** (JPEG/PNG), **audio** (WAV/MP3/FLAC), **video** | <b>Unstru</b>ctured | <b>Sto</b>red <b>i</b>n S3 <b>wi</b>th <b>mani</b>fest <b>fil</b>es <b>list</b>ing <b>obje</b>cts + <b>lab</b>els (**augmented manifest** JSON <b>lin</b>es) |
| **TFRecord** | TensorFlow <b>pipel</b>ines | <b>Bin</b>ary <b>reco</b>rds |

<b>A</b> **manifest** <b>i</b>s <b>ju</b>st <b>a</b> <b>li</b>st <b>fi</b>le <b>th</b>at <b>tel</b>ls <b>a</b> <b>trai</b>ning <b>j</b>ob <b>whi</b>ch S3 <b>obje</b>cts <b>t</b>o <b>u</b>se <b>a</b>nd, <b>i</b>n <b>a</b>n *<b>augme</b>nted* <b>mani</b>fest, <b>wh</b>at <b>lab</b>el <b>ea</b>ch <b>o</b>ne <b>h</b>as.

**Exam traps:**
- "<b>Red</b>uce <b>Ath</b>ena <b>sc</b>an <b>co</b>st <b>a</b>nd <b>spe</b>ed <b>u</b>p <b>feat</b>ure <b>quer</b>ies" → **Parquet**.
- "<b>Bedr</b>ock <b>fi</b>ne-<b>tun</b>ing <b>da</b>ta <b>for</b>mat" → **JSONL** <b>pro</b>mpt/<b>compl</b>etion <b>pai</b>rs.

### Merging data from multiple sources (skill 1.1.6) `[also: DEA]`

**What it is.** <b>Use</b>ful <b>trai</b>ning <b>da</b>ta <b>i</b>s <b>usua</b>lly <b>scatt</b>ered: <b>cust</b>omer <b>fac</b>ts <b>i</b>n <b>o</b>ne <b>data</b>base, <b>transa</b>ctions <b>i</b>n S3 <b>fil</b>es, <b>clicks</b>tream <b>i</b>n <b>lo</b>gs. <b>T</b>o <b>tra</b>in, <b>y</b>ou **join** <b>th</b>em (<b>mat</b>ch <b>ro</b>ws <b>th</b>at <b>ref</b>er <b>t</b>o <b>t</b>he <b>sa</b>me <b>cust</b>omer, <b>li</b>ke VLOOKUP <b>i</b>n <b>a</b> <b>spread</b>sheet) <b>in</b>to <b>o</b>ne <b>wi</b>de <b>tab</b>le <b>whe</b>re <b>ea</b>ch <b>r</b>ow <b>i</b>s <b>o</b>ne <b>exam</b>ple <b>a</b>nd <b>ea</b>ch <b>col</b>umn <b>i</b>s <b>a</b> <b>feat</b>ure.

**The tools, from "visual" to "heavy":**
- **AWS Glue**: <b>a</b> <b>serve</b>rless <b>Extr</b>act, <b>Trans</b>form, <b>Lo</b>ad (ETL) <b>serv</b>ice.
  - **Crawlers** <b>sc</b>an <b>yo</b>ur <b>da</b>ta <b>a</b>nd <b>rec</b>ord <b>i</b>ts <b>sch</b>ema <b>i</b>n <b>t</b>he **Data Catalog** (<b>a</b> <b>cent</b>ral <b>tab</b>le-<b>o</b>f-<b>cont</b>ents <b>f</b>or <b>data</b>sets).
  - **ETL jobs** (<b>writ</b>ten <b>i</b>n PySpark, <b>Pyt</b>hon <b>o</b>n <b>Spa</b>rk) **join** <b>sour</b>ces (S3, <b>Ja</b>va <b>Data</b>base <b>Connec</b>tivity [JDBC] <b>datab</b>ases, DynamoDB), <b>ded</b>upe (**FindMatches**, <b>a</b>n ML <b>trans</b>form <b>th</b>at <b>fin</b>ds <b>reco</b>rds <b>th</b>at <b>a</b>re <b>prob</b>ably <b>t</b>he <b>sa</b>me <b>thi</b>ng), <b>a</b>nd <b>wri</b>te <b>partit</b>ioned <b>Parq</b>uet.
  - **Job bookmarks** <b>reme</b>mber <b>wh</b>at <b>w</b>as <b>alre</b>ady <b>proce</b>ssed <b>s</b>o <b>t</b>he <b>ne</b>xt <b>r</b>un <b>loa</b>ds <b>on</b>ly <b>n</b>ew <b>da</b>ta (<b>increm</b>ental <b>loa</b>ds).
  - **Glue Studio** <b>giv</b>es <b>vis</b>ual <b>joi</b>ns.
- **Apache Spark** (<b>a</b> <b>distri</b>buted <b>eng</b>ine <b>th</b>at <b>spl</b>its <b>a</b> <b>b</b>ig <b>data</b>set <b>acr</b>oss <b>ma</b>ny <b>mach</b>ines <b>a</b>nd <b>proce</b>sses <b>t</b>he <b>pie</b>ces <b>i</b>n <b>para</b>llel) <b>o</b>n **EMR** (<b>Elas</b>tic MapReduce) / **EMR Serverless** / <b>Gl</b>ue: <b>lar</b>ge-<b>sca</b>le <b>joi</b>ns, <b>win</b>dow <b>funct</b>ions, <b>feat</b>ure <b>comput</b>ation. SageMaker <b>c</b>an <b>r</b>un <b>Spa</b>rk <b>i</b>n **Processing jobs** (`PySparkProcessor`) <b>o</b>r <b>conn</b>ect <b>noteb</b>ooks <b>t</b>o EMR.
- **SageMaker Data Wrangler** (<b>i</b>n SageMaker <b>Can</b>vas): <b>poi</b>nt-<b>a</b>nd-<b>cli</b>ck <b>imp</b>ort <b>fr</b>om S3, <b>Ath</b>ena, <b>Reds</b>hift, <b>Snowf</b>lake, <b>Datab</b>ricks <b>a</b>nd <b>mo</b>re; **join/concatenate** <b>data</b>sets; 300+ <b>bui</b>lt-<b>i</b>n <b>trans</b>forms; <b>exp</b>ort <b>t</b>o <b>Proce</b>ssing <b>jo</b>bs, <b>pipel</b>ines, <b>Feat</b>ure <b>Sto</b>re.
- **Athena** SQL <b>joi</b>ns <b>wi</b>th `CREATE TABLE AS SELECT` (CTAS), <b>whi</b>ch <b>wri</b>tes <b>t</b>he <b>mer</b>ged <b>res</b>ult <b>ba</b>ck <b>t</b>o S3 <b>a</b>s <b>a</b> <b>n</b>ew <b>tab</b>le; **Redshift** <b>f</b>or <b>wareh</b>ouse <b>joi</b>ns.
- **Programming**: <b>pan</b>das `merge`/`concat` <b>i</b>n <b>noteb</b>ooks <b>o</b>r <b>Proce</b>ssing <b>jo</b>bs <b>f</b>or <b>sma</b>ll/<b>med</b>ium <b>da</b>ta.

**Pitfalls (these cause silent errors):**
- **Join key mismatches**: `"42"` (<b>te</b>xt) <b>v</b>s `42` (<b>num</b>ber), <b>o</b>r `"ABC"` <b>v</b>s `"abc"`, <b>s</b>o <b>ro</b>ws <b>sile</b>ntly <b>fa</b>il <b>t</b>o <b>mat</b>ch.
- **Duplicate rows after many-to-many joins**: <b>i</b>f <b>o</b>ne <b>cust</b>omer <b>h</b>as 3 <b>ord</b>ers <b>a</b>nd 2 <b>addre</b>sses, <b>a</b> <b>jo</b>in <b>retu</b>rns 6 <b>ro</b>ws <b>f</b>or <b>th</b>at <b>cust</b>omer.
- **Time alignment (point-in-time correctness)**: <b>on</b>ly <b>jo</b>in <b>feat</b>ure <b>val</b>ues <b>th</b>at <b>we</b>re *<b>avail</b>able <b>a</b>t <b>t</b>he <b>mom</b>ent <b>o</b>f <b>t</b>he <b>predi</b>ction*. <b>Exam</b>ple: <b>wh</b>en <b>predi</b>cting <b>whet</b>her <b>a</b> <b>cust</b>omer <b>chur</b>ned <b>o</b>n 1 <b>Mar</b>ch, <b>d</b>o <b>n</b>ot <b>u</b>se <b>the</b>ir "<b>supp</b>ort <b>tick</b>ets <b>i</b>n <b>Mar</b>ch" <b>feat</b>ure. <b>Usi</b>ng <b>fut</b>ure <b>inform</b>ation <b>i</b>s [<b>da</b>ta <b>leak</b>age](00-ml-basics.md#data-leakage): <b>t</b>he <b>mod</b>el <b>loo</b>ks <b>brill</b>iant <b>i</b>n <b>trai</b>ning <b>a</b>nd <b>fai</b>ls <b>i</b>n <b>produ</b>ction. <b>T</b>he <b>Feat</b>ure <b>Sto</b>re <b>offl</b>ine <b>sto</b>re <b>supp</b>orts <b>poi</b>nt-<b>i</b>n-<b>ti</b>me <b>quer</b>ies <b>t</b>o <b>prev</b>ent <b>th</b>is.

**How to choose:**

| <b>Situa</b>tion | <b>Pi</b>ck |
|---|---|
| <b>Sched</b>uled, <b>serve</b>rless, <b>cata</b>log-<b>integ</b>rated ETL | **Glue** |
| <b>Hu</b>ge <b>o</b>r <b>exis</b>ting <b>Spa</b>rk <b>co</b>de, <b>Sp</b>ot <b>savi</b>ngs | **EMR** |
| <b>Da</b>ta <b>scien</b>tist <b>wan</b>ts <b>a</b> <b>vis</b>ual, ML-<b>awa</b>re <b>fl</b>ow | **Data Wrangler** |
| <b>Anal</b>yst <b>w</b>ho <b>kno</b>ws SQL | **Athena CTAS / Redshift** |
| <b>Sma</b>ll <b>da</b>ta | <b>pan</b>das |

**Exam traps:**
- "<b>Jo</b>in S3 <b>a</b>nd JDBC <b>sour</b>ces <b>o</b>n <b>a</b> <b>sche</b>dule, <b>load</b>ing <b>on</b>ly <b>n</b>ew <b>da</b>ta" → **Glue ETL with job bookmarks**.
- "<b>Mod</b>el <b>i</b>s <b>perf</b>ect <b>i</b>n <b>trai</b>ning, <b>b</b>ad <b>i</b>n <b>produ</b>ction, <b>feat</b>ures <b>joi</b>ned <b>b</b>y <b>cust</b>omer <b>on</b>ly" → **point-in-time leakage**; <b>u</b>se <b>t</b>he <b>Feat</b>ure <b>Sto</b>re <b>offl</b>ine <b>sto</b>re.

### Vector databases for AI applications (skill 1.1.7) 🆕 `[also: AIP, DEA]`

**What a vector database is.** <b>A</b>n **embedding** <b>i</b>s <b>a</b> <b>li</b>st <b>o</b>f <b>numb</b>ers (<b>a</b> *<b>vec</b>tor*) <b>prod</b>uced <b>b</b>y <b>a</b>n AI <b>mod</b>el <b>th</b>at <b>capt</b>ures <b>t</b>he *<b>mean</b>ing* <b>o</b>f <b>a</b> <b>pie</b>ce <b>o</b>f <b>te</b>xt <b>o</b>r <b>a</b>n <b>ima</b>ge. <b>Sente</b>nces <b>wi</b>th <b>simi</b>lar <b>mean</b>ing <b>g</b>et <b>vect</b>ors <b>th</b>at <b>a</b>re <b>clo</b>se <b>toge</b>ther <b>i</b>n <b>spa</b>ce, <b>f</b>or <b>exam</b>ple "<b>h</b>ow <b>d</b>o <b>I</b> <b>res</b>et <b>m</b>y <b>pass</b>word" <b>a</b>nd "<b>I</b> <b>for</b>got <b>m</b>y <b>log</b>in" <b>la</b>nd <b>ne</b>ar <b>ea</b>ch <b>oth</b>er, <b>ev</b>en <b>tho</b>ugh <b>th</b>ey <b>sha</b>re <b>alm</b>ost <b>n</b>o <b>wor</b>ds. <b>A</b> **vector database** <b>sto</b>res <b>mill</b>ions <b>o</b>f <b>the</b>se <b>vect</b>ors <b>a</b>nd <b>quic</b>kly <b>answ</b>ers: "<b>whi</b>ch <b>sto</b>red <b>vect</b>ors <b>a</b>re <b>near</b>est <b>t</b>o <b>th</b>is <b>que</b>ry <b>vec</b>tor?" <b>Th</b>at <b>i</b>s **similarity search** (<b>al</b>so *<b>sema</b>ntic <b>sea</b>rch*). <b>I</b>t <b>i</b>s <b>t</b>he <b>retri</b>eval <b>eng</b>ine <b>beh</b>ind **RAG** (<b>Retri</b>eval-<b>Augme</b>nted <b>Gener</b>ation: <b>fet</b>ch <b>rele</b>vant <b>docum</b>ents, <b>gi</b>ve <b>th</b>em <b>t</b>o <b>a</b> <b>gener</b>ative <b>mod</b>el <b>s</b>o <b>i</b>t <b>answ</b>ers <b>fr</b>om <b>yo</b>ur <b>da</b>ta).

**Why you can't just scan everything.** <b>Compa</b>ring <b>a</b> <b>que</b>ry <b>t</b>o <b>a</b> <b>bill</b>ion <b>vect</b>ors <b>o</b>ne <b>b</b>y <b>o</b>ne <b>i</b>s <b>f</b>ar <b>t</b>oo <b>sl</b>ow. <b>Vec</b>tor <b>sto</b>res <b>bui</b>ld <b>a</b>n **index** <b>th</b>at <b>fin</b>ds *<b>approxi</b>mately* <b>near</b>est <b>neigh</b>bours (ANN, <b>Approx</b>imate <b>Near</b>est <b>Neigh</b>bors) <b>ve</b>ry <b>fa</b>st, <b>trad</b>ing <b>a</b> <b>lit</b>tle <b>accu</b>racy <b>f</b>or <b>lar</b>ge <b>spe</b>ed <b>gai</b>ns.

**The two index types you must know:**
- **HNSW (Hierarchical Navigable Small World)**: <b>a</b> <b>laye</b>red <b>gra</b>ph <b>o</b>f <b>short</b>cuts. <b>A</b> <b>sea</b>rch <b>ho</b>ps <b>fr</b>om <b>a</b> <b>coa</b>rse <b>t</b>op <b>lay</b>er <b>do</b>wn <b>t</b>o <b>fin</b>er <b>lay</b>ers, <b>li</b>ke <b>usi</b>ng <b>a</b> <b>high</b>way, <b>th</b>en <b>ma</b>in <b>roa</b>ds, <b>th</b>en <b>si</b>de <b>stre</b>ets <b>t</b>o <b>fi</b>nd <b>a</b>n <b>addr</b>ess. <b>Fa</b>st <b>a</b>nd <b>hi</b>gh <b>rec</b>all (<b>rec</b>all = <b>h</b>ow <b>oft</b>en <b>t</b>he <b>tr</b>ue <b>near</b>est <b>neigh</b>bours <b>a</b>re <b>actu</b>ally <b>fou</b>nd), <b>b</b>ut <b>us</b>es <b>mo</b>re <b>mem</b>ory. <b>Tun</b>ing <b>kno</b>bs: `M` (<b>lin</b>ks <b>p</b>er <b>no</b>de), `ef_construction` (<b>eff</b>ort <b>whi</b>le <b>buil</b>ding), `ef_search` (<b>eff</b>ort <b>whi</b>le <b>quer</b>ying; <b>hig</b>her = <b>mo</b>re <b>accu</b>rate, <b>slo</b>wer).
- **IVF (Inverted File index)** / **IVFFlat**: <b>fir</b>st <b>clus</b>ters <b>a</b>ll <b>vect</b>ors <b>in</b>to <b>buck</b>ets (`nlist` <b>clus</b>ters); <b>a</b>t <b>que</b>ry <b>ti</b>me <b>i</b>t <b>on</b>ly <b>sear</b>ches <b>t</b>he <b>f</b>ew <b>near</b>est <b>buck</b>ets (`nprobe`). <b>Us</b>es <b>le</b>ss <b>mem</b>ory <b>b</b>ut <b>mu</b>st <b>b</b>e *<b>trai</b>ned* <b>o</b>n <b>yo</b>ur <b>da</b>ta <b>fir</b>st.

**Other configuration choices:**
- **Dimension**: <b>t</b>he <b>vec</b>tor <b>len</b>gth; <b>i</b>t **must match the embedding model's output** (<b>e</b>.<b>g</b>., <b>Tit</b>an <b>Te</b>xt <b>Embed</b>dings V2 <b>outp</b>uts 256, 512 <b>o</b>r 1024).
- **Distance metric** (<b>h</b>ow "<b>clo</b>se" <b>i</b>s <b>meas</b>ured): <b>cos</b>ine (<b>ang</b>le <b>betw</b>een <b>vect</b>ors), <b>Eucli</b>dean/L2 (<b>stra</b>ight-<b>li</b>ne <b>dist</b>ance), <b>inn</b>er <b>prod</b>uct; <b>fol</b>low <b>t</b>he <b>mod</b>el's <b>guid</b>ance.
- **Metadata fields** <b>f</b>or <b>filte</b>ring (<b>ten</b>ant, <b>da</b>te, <b>sou</b>rce) <b>s</b>o <b>a</b> <b>sea</b>rch <b>c</b>an <b>s</b>ay "<b>on</b>ly <b>th</b>is <b>depar</b>tment's <b>docum</b>ents".
- **Sharding/replicas** <b>f</b>or <b>sca</b>le <b>a</b>nd <b>Hi</b>gh <b>Availa</b>bility (HA).
- **Quantization**: <b>sto</b>re <b>ea</b>ch <b>num</b>ber <b>i</b>n <b>few</b>er <b>bi</b>ts (<b>s</b>ee [<b>mod</b>el <b>compre</b>ssion](00-ml-basics.md#model-compression)) <b>t</b>o <b>c</b>ut <b>mem</b>ory <b>a</b>nd <b>co</b>st.

**The stores (what each is, and when to pick it):**

| <b>Vec</b>tor <b>sto</b>re | <b>Characte</b>ristics | <b>Cho</b>ose <b>wh</b>en |
|---|---|---|
| **Amazon OpenSearch Service / OpenSearch Serverless (vector search collections)** | **K-Nearest Neighbors (k-NN)** <b>plu</b>gin <b>wi</b>th **HNSW** <b>a</b>nd **IVF** <b>inde</b>xes (FAISS, <b>Luc</b>ene, NMSLIB <b>engi</b>nes), **hybrid search** (<b>keyw</b>ord <b>Be</b>st <b>Matc</b>hing 25 [BM25] + <b>vec</b>tor; BM25 <b>i</b>s <b>t</b>he <b>clas</b>sic <b>keyw</b>ord-<b>relev</b>ance <b>sco</b>re), <b>filte</b>ring, <b>quanti</b>zation (<b>bin</b>ary/<b>by</b>te/16-<b>b</b>it <b>floa</b>ting <b>poi</b>nt [FP16]) <b>t</b>o <b>c</b>ut <b>mem</b>ory; <b>Serve</b>rless <b>sca</b>les <b>automat</b>ically (OpenSearch <b>Comp</b>ute <b>Uni</b>ts, OCUs) | <b>Lar</b>ge-<b>sca</b>le <b>sema</b>ntic + <b>keyw</b>ord <b>sea</b>rch, <b>hi</b>gh <b>Quer</b>ies <b>P</b>er <b>Sec</b>ond (QPS), <b>defa</b>ult <b>f</b>or <b>Bedr</b>ock <b>Knowl</b>edge <b>Bas</b>es <b>qui</b>ck <b>cre</b>ate |
| **Amazon Aurora PostgreSQL / RDS for PostgreSQL with pgvector** (`pgvector` <b>i</b>s <b>a</b> PostgreSQL <b>exten</b>sion <b>th</b>at <b>ad</b>ds <b>a</b> <b>vec</b>tor <b>col</b>umn <b>ty</b>pe) | <b>Vect</b>ors <b>sto</b>red <b>ne</b>xt <b>t</b>o <b>relat</b>ional <b>da</b>ta; **HNSW** <b>a</b>nd **IVFFlat** <b>inde</b>xes; SQL <b>filte</b>ring/<b>joi</b>ns; <b>Aur</b>ora <b>Optim</b>ized <b>Rea</b>ds <b>f</b>or <b>lar</b>ge <b>inde</b>xes | <b>Exis</b>ting PostgreSQL <b>da</b>ta, <b>transac</b>tional + <b>vec</b>tor <b>nee</b>ds, <b>mode</b>rate <b>sca</b>le |
| **Amazon S3 Vectors** | <b>Vec</b>tor <b>buck</b>ets <b>a</b>nd <b>inde</b>xes **in S3**: <b>ve</b>ry <b>l</b>ow <b>stor</b>age <b>co</b>st, <b>s</b>ub-<b>sec</b>ond <b>quer</b>ies, <b>hu</b>ge <b>sca</b>le; <b>integ</b>rates <b>wi</b>th <b>Bedr</b>ock <b>Knowl</b>edge <b>Bas</b>es <b>a</b>nd OpenSearch (<b>tier</b>ing) | <b>Mass</b>ive, <b>co</b>st-<b>sensi</b>tive <b>vec</b>tor <b>stor</b>age <b>wi</b>th <b>le</b>ss <b>freq</b>uent/<b>late</b>ncy-<b>tole</b>rant <b>quer</b>ies |
| **Amazon MemoryDB** (<b>vec</b>tor <b>sea</b>rch) | <b>I</b>n-<b>mem</b>ory, <b>sin</b>gle-<b>dig</b>it-<b>m</b>s <b>vec</b>tor <b>sea</b>rch <b>wi</b>th <b>durab</b>ility | <b>Re</b>al-<b>ti</b>me, <b>ve</b>ry <b>l</b>ow <b>late</b>ncy (<b>e</b>.<b>g</b>., <b>sema</b>ntic <b>cach</b>ing, <b>reus</b>ing <b>a</b>n <b>ans</b>wer <b>t</b>o <b>a</b> <b>simi</b>lar <b>earl</b>ier <b>ques</b>tion) |
| **Amazon DynamoDB** (<b>vec</b>tor <b>sea</b>rch, <b>add</b>ed <b>Aug</b>ust 2026) | <b>Nat</b>ive <b>vec</b>tor <b>ind</b>ex <b>ne</b>xt <b>t</b>o <b>yo</b>ur <b>ite</b>ms; <b>sin</b>gle-<b>dig</b>it-<b>m</b>s <b>sea</b>rch <b>a</b>t <b>ve</b>ry <b>lar</b>ge <b>sca</b>le | <b>A</b>pp <b>da</b>ta <b>alre</b>ady <b>i</b>n DynamoDB |
| **Amazon DocumentDB**, **Neptune Analytics** | <b>Vec</b>tor <b>sea</b>rch <b>wi</b>th <b>docum</b>ents / <b>gra</b>ph | <b>Exis</b>ting <b>docu</b>ment <b>o</b>r <b>gra</b>ph <b>workl</b>oads (GraphRAG <b>wi</b>th <b>Nept</b>une: <b>al</b>so <b>retri</b>eves <b>relatio</b>nships <b>betw</b>een <b>enti</b>ties) |
| **Third-party** (<b>Pine</b>cone, MongoDB <b>Atl</b>as, <b>Red</b>is <b>Enter</b>prise) | <b>Suppo</b>rted <b>b</b>y <b>Bedr</b>ock <b>Knowl</b>edge <b>Bas</b>es | <b>Exis</b>ting <b>invest</b>ments |

**Exam traps:**
- "<b>A</b>dd <b>sema</b>ntic <b>sea</b>rch <b>t</b>o <b>a</b>n <b>exis</b>ting PostgreSQL <b>a</b>pp" → **pgvector**.
- "<b>Hyb</b>rid <b>keyw</b>ord + <b>sema</b>ntic <b>sea</b>rch <b>a</b>t <b>sca</b>le" → **OpenSearch**.
- "<b>Bill</b>ions <b>o</b>f <b>vect</b>ors <b>a</b>t <b>low</b>est <b>co</b>st" → **S3 Vectors**.
- "<b>Low</b>est-<b>late</b>ncy <b>i</b>n-<b>mem</b>ory <b>vec</b>tor <b>sea</b>rch (<b>sin</b>gle-<b>dig</b>it <b>m</b>s)" → **MemoryDB**.
- "<b>Sea</b>rch <b>retu</b>rns <b>err</b>ors <b>aft</b>er <b>switc</b>hing <b>embed</b>ding <b>mod</b>el" → <b>t</b>he <b>ind</b>ex **dimension** <b>n</b>o <b>lon</b>ger <b>matc</b>hes; <b>r</b>e-<b>cre</b>ate <b>t</b>he <b>ind</b>ex <b>a</b>nd <b>r</b>e-<b>emb</b>ed.

### Ingesting and storing diverse data types (skill 1.1.8) 🆕

**What it is.** <b>Mod</b>ern ML (<b>espec</b>ially <b>gener</b>ative AI) <b>us</b>es <b>mo</b>re <b>th</b>an <b>tab</b>les: <b>scan</b>ned <b>for</b>ms, <b>ca</b>ll <b>recor</b>dings, <b>pho</b>tos, <b>vid</b>eo, <b>clin</b>ical <b>not</b>es. <b>The</b>se <b>a</b>re **unstructured** <b>da</b>ta: <b>n</b>o <b>ro</b>ws <b>a</b>nd <b>colu</b>mns. <b>T</b>he <b>appr</b>oach <b>i</b>s <b>t</b>wo <b>ste</b>ps: (1) <b>ke</b>ep <b>t</b>he **raw original** <b>i</b>n S3, (2) <b>r</b>un <b>a</b>n **AI service to extract structure** (<b>te</b>xt, <b>lab</b>els, <b>enti</b>ties) <b>s</b>o <b>i</b>t <b>c</b>an <b>b</b>e <b>sear</b>ched <b>o</b>r <b>us</b>ed <b>f</b>or <b>trai</b>ning.

**Store the raw objects** <b>i</b>n S3 (<b>ima</b>ges, <b>aud</b>io, <b>vid</b>eo, PDFs) <b>wi</b>th <b>meta</b>data (<b>obj</b>ect <b>ta</b>gs <b>o</b>r <b>a</b> DynamoDB/<b>Gl</b>ue <b>cata</b>log) <b>a</b>nd **manifest files** <b>f</b>or <b>trai</b>ning <b>jo</b>bs.

**AI services that extract structure (each turns one data type into usable text/labels):**

| <b>Serv</b>ice | <b>Wh</b>at <b>i</b>t <b>do</b>es |
|---|---|
| **Amazon Textract** | <b>Rea</b>ds <b>te</b>xt, <b>for</b>ms (<b>k</b>ey-<b>val</b>ue <b>pai</b>rs) <b>a</b>nd <b>tab</b>les <b>o</b>ut <b>o</b>f <b>docum</b>ents <b>a</b>nd <b>sca</b>ns (OCR <b>pl</b>us <b>lay</b>out <b>underst</b>anding) |
| **Amazon Transcribe** | <b>Spe</b>ech → <b>te</b>xt, <b>wi</b>th <b>spea</b>ker <b>lab</b>els <b>a</b>nd <b>cus</b>tom <b>vocabu</b>laries; **Transcribe Medical** <b>f</b>or <b>clin</b>ical <b>spe</b>ech |
| **Amazon Rekognition** | <b>Lab</b>els <b>obje</b>cts, <b>fac</b>es <b>a</b>nd <b>te</b>xt <b>i</b>n <b>ima</b>ges/<b>vid</b>eo |
| **Amazon Comprehend** | <b>Fin</b>ds <b>enti</b>ties (<b>peo</b>ple, <b>pla</b>ces), <b>k</b>ey <b>phra</b>ses, <b>senti</b>ment, PII <b>i</b>n <b>te</b>xt |
| **Comprehend Medical** | <b>Medi</b>cal <b>enti</b>ties <b>a</b>nd <b>Prote</b>cted <b>Hea</b>lth <b>Inform</b>ation (PHI) <b>i</b>n <b>clin</b>ical <b>te</b>xt |
| **Amazon Bedrock Data Automation** | <b>Multi</b>modal <b>extra</b>ction <b>o</b>f <b>docum</b>ents, <b>ima</b>ges, <b>aud</b>io, <b>vid</b>eo <b>in</b>to <b>struc</b>tured <b>out</b>put |
| **Multimodal embedding models** (<b>Tit</b>an <b>Multi</b>modal <b>Embed</b>dings, <b>No</b>va <b>multi</b>modal <b>embed</b>dings) | <b>P</b>ut <b>te</b>xt <b>a</b>nd <b>ima</b>ges <b>in</b>to <b>t</b>he <b>sa</b>me <b>vec</b>tor <b>spa</b>ce <b>s</b>o <b>o</b>ne <b>que</b>ry <b>c</b>an <b>fi</b>nd <b>bo</b>th |

**Specialized:** **AWS HealthLake** (<b>sto</b>re/<b>trans</b>form/<b>que</b>ry <b>hea</b>lth <b>da</b>ta <b>i</b>n FHIR <b>for</b>mat <b>wi</b>th <b>medi</b>cal <b>Natu</b>ral <b>Lang</b>uage <b>Proce</b>ssing [NLP]), **Kinesis Video Streams** (<b>vid</b>eo <b>ing</b>est), **Amazon Translate** (<b>norma</b>lize <b>langu</b>ages <b>s</b>o <b>o</b>ne <b>mod</b>el <b>se</b>es <b>o</b>ne <b>lang</b>uage).

**Exam traps:**
- "<b>Conv</b>ert <b>scan</b>ned <b>invo</b>ices <b>t</b>o <b>trai</b>ning <b>te</b>xt" → **Textract**.
- "<b>Bui</b>ld <b>a</b> <b>data</b>set <b>fr</b>om <b>ca</b>ll <b>recor</b>dings" → **Transcribe** (+ <b>Compr</b>ehend).
- "<b>Medi</b>cal <b>reco</b>rds <b>in</b>to FHIR <b>wi</b>th <b>ent</b>ity <b>extra</b>ction" → **HealthLake/Comprehend Medical**.

### Amazon SageMaker Feature Store (skills 1.1.9, 1.2.2) `[also: AIF]`

**What a feature is, and why a store.** <b>A</b> **feature** <b>i</b>s <b>o</b>ne <b>inp</b>ut <b>col</b>umn <b>t</b>he <b>mod</b>el <b>us</b>es (<b>f</b>or <b>exam</b>ple `avg_order_value_last_30d`). <b>T</b>he <b>sa</b>me <b>feat</b>ure <b>h</b>as <b>t</b>o <b>b</b>e <b>comp</b>uted <b>t</b>he <b>sa</b>me <b>w</b>ay <b>a</b>t <b>trai</b>ning <b>ti</b>me (<b>o</b>n <b>histo</b>rical <b>da</b>ta) <b>a</b>nd <b>a</b>t <b>predi</b>ction <b>ti</b>me (<b>o</b>n <b>li</b>ve <b>da</b>ta). <b>I</b>f <b>t</b>wo <b>tea</b>ms <b>wri</b>te <b>t</b>he <b>calcul</b>ation <b>twi</b>ce, <b>t</b>he <b>co</b>de <b>dri</b>fts <b>apa</b>rt <b>a</b>nd <b>t</b>he <b>mod</b>el <b>ge</b>ts <b>diffe</b>rent <b>inp</b>uts <b>i</b>n <b>produ</b>ction <b>th</b>an <b>i</b>t <b>lear</b>ned <b>o</b>n. <b>Th</b>is <b>i</b>s **training/serving skew**, <b>a</b>nd <b>a</b> <b>clas</b>sic <b>cau</b>se <b>o</b>f "<b>wor</b>ks <b>i</b>n <b>t</b>he <b>note</b>book, <b>fai</b>ls <b>i</b>n <b>produ</b>ction". **Feature Store** <b>i</b>s <b>a</b> <b>mana</b>ged <b>libr</b>ary <b>whe</b>re <b>feat</b>ures <b>a</b>re <b>comp</b>uted <b>on</b>ce, <b>sto</b>red, <b>sha</b>red <b>a</b>nd <b>ser</b>ved <b>consis</b>tently <b>t</b>o <b>bo</b>th.

**Key terms:**
- **Feature group**: <b>a</b> <b>tab</b>le <b>o</b>f <b>feat</b>ures. <b>I</b>t <b>nee</b>ds <b>a</b> **record identifier** (<b>f</b>or <b>exam</b>ple `customer_id`, <b>t</b>he <b>r</b>ow's <b>k</b>ey) <b>a</b>nd <b>a</b>n **event time** <b>feat</b>ure (<b>a</b> <b>times</b>tamp <b>say</b>ing <b>wh</b>en <b>th</b>at <b>val</b>ue <b>w</b>as <b>tr</b>ue), <b>pl</b>us <b>a</b> <b>sch</b>ema <b>o</b>f <b>feat</b>ure <b>defini</b>tions.
- **Online store**: <b>hol</b>ds <b>on</b>ly <b>t</b>he **latest** <b>val</b>ue <b>p</b>er <b>rec</b>ord, <b>read</b>able <b>i</b>n <b>millis</b>econds. <b>I</b>t <b>ser</b>ves **real-time inference** (`GetRecord`, `BatchGetRecord`). <b>Com</b>es <b>i</b>n **Standard** <b>o</b>r **InMemory** <b>ti</b>er; **Time To Live (TTL)** <b>c</b>an <b>exp</b>ire <b>o</b>ld <b>reco</b>rds.
- **Offline store**: <b>t</b>he <b>fu</b>ll **history** <b>i</b>n S3 (<b>a</b> <b>Gl</b>ue <b>Da</b>ta <b>Cata</b>log <b>tab</b>le, <b>optio</b>nally **Apache Iceberg** <b>for</b>mat, <b>a</b> <b>tab</b>le <b>for</b>mat <b>th</b>at <b>supp</b>orts <b>ti</b>me <b>tra</b>vel <b>a</b>nd <b>upda</b>tes). <b>Us</b>ed <b>f</b>or <b>trai</b>ning <b>a</b>nd <b>f</b>or **point-in-time correct** <b>data</b>set <b>crea</b>tion (<b>ti</b>me <b>tra</b>vel; `create-dataset` <b>hel</b>per); <b>quer</b>ied <b>wi</b>th <b>Ath</b>ena/<b>Spa</b>rk.

**Analogy.** <b>T</b>he <b>onl</b>ine <b>sto</b>re <b>i</b>s <b>t</b>he "<b>curr</b>ent <b>pri</b>ce" <b>she</b>lf <b>a</b>t <b>t</b>he <b>fro</b>nt <b>o</b>f <b>t</b>he <b>sh</b>op (<b>fa</b>st, <b>on</b>ly <b>tod</b>ay's <b>val</b>ues); <b>t</b>he <b>offl</b>ine <b>sto</b>re <b>i</b>s <b>t</b>he <b>led</b>ger <b>ro</b>om <b>i</b>n <b>t</b>he <b>ba</b>ck <b>wi</b>th <b>eve</b>ry <b>pri</b>ce <b>ev</b>er (<b>sl</b>ow, <b>comp</b>lete, <b>us</b>ed <b>t</b>o <b>recons</b>truct "<b>wh</b>at <b>w</b>as <b>t</b>he <b>pri</b>ce <b>o</b>n 3 <b>Mar</b>ch").

**Worked example (point-in-time).** <b>Y</b>ou <b>lab</b>el 1 <b>Mar</b>ch "<b>cust</b>omer <b>chur</b>ned". <b>T</b>he <b>offl</b>ine <b>sto</b>re <b>le</b>ts <b>y</b>ou <b>a</b>sk "<b>wh</b>at <b>w</b>as <b>th</b>is <b>cust</b>omer's `orders_last_30d` *<b>a</b>s <b>o</b>f 1 <b>Mar</b>ch*?", <b>n</b>ot <b>t</b>he <b>val</b>ue <b>tod</b>ay. <b>Th</b>at <b>remo</b>ves <b>leak</b>age.

**Ingestion (how features get in):**
- `PutRecord` API (<b>strea</b>ming; <b>wri</b>tes <b>t</b>o <b>onl</b>ine <b>a</b>nd <b>offl</b>ine).
- **Batch ingestion** <b>wi</b>th <b>t</b>he SageMaker <b>Pyt</b>hon <b>Soft</b>ware <b>Develo</b>pment <b>K</b>it (SDK) `ingest()`.
- <b>Spa</b>rk <b>conne</b>ctor (EMR/<b>Gl</b>ue).
- **Data Wrangler export to Feature Store**, <b>a</b>nd <b>Proce</b>ssing <b>jo</b>bs.
- **Feature processors**: <b>sched</b>uled/<b>pipel</b>ined PySpark <b>transfor</b>mations <b>th</b>at <b>wri</b>te <b>t</b>o <b>feat</b>ure <b>gro</b>ups.

**Discovery and governance:** <b>sea</b>rch/<b>t</b>ag <b>feat</b>ures, <b>line</b>age, <b>cro</b>ss-<b>acco</b>unt <b>shar</b>ing (<b>Reso</b>urce <b>Acc</b>ess <b>Mana</b>ger, RAM), KMS <b>encry</b>ption, <b>Iden</b>tity <b>a</b>nd <b>Acc</b>ess <b>Manag</b>ement (IAM).

**Exam traps:**
- "<b>Sa</b>me <b>feat</b>ures <b>f</b>or <b>trai</b>ning <b>a</b>nd <b>re</b>al-<b>ti</b>me <b>infer</b>ence <b>with</b>out <b>sk</b>ew" → **Feature Store** (<b>onl</b>ine + <b>offl</b>ine).
- "<b>Bui</b>ld <b>trai</b>ning <b>s</b>et <b>a</b>s <b>o</b>f <b>ea</b>ch <b>lab</b>el's <b>times</b>tamp" → **offline store point-in-time query**.
- "<b>L</b>ow-<b>late</b>ncy <b>loo</b>kup <b>o</b>f <b>cust</b>omer <b>feat</b>ures <b>a</b>t <b>infer</b>ence" → **online store `GetRecord`**.

---

## Task 1.2: Transform data and engineer features

> **Why this task exists.** <b>R</b>aw <b>da</b>ta <b>i</b>s <b>rar</b>ely <b>i</b>n <b>t</b>he <b>sha</b>pe <b>a</b> <b>mod</b>el <b>wan</b>ts: <b>i</b>t <b>h</b>as <b>te</b>xt <b>whe</b>re <b>numb</b>ers <b>a</b>re <b>nee</b>ded, <b>wil</b>dly <b>diffe</b>rent <b>sca</b>les, <b>sensi</b>tive <b>fie</b>lds, <b>a</b>nd <b>f</b>or <b>gener</b>ative AI, <b>docum</b>ents <b>th</b>at <b>mu</b>st <b>b</b>e <b>c</b>ut <b>in</b>to <b>pie</b>ces <b>a</b>nd <b>tur</b>ned <b>in</b>to <b>vect</b>ors. <b>Th</b>is <b>ta</b>sk <b>i</b>s <b>abo</b>ut <b>resha</b>ping <b>a</b>nd <b>enric</b>hing <b>da</b>ta <b>s</b>o <b>mod</b>els <b>c</b>an <b>lea</b>rn <b>fr</b>om <b>i</b>t.

### Transformation tools (skill 1.2.1) `[also: DEA]`

**What it is.** *<b>Transfo</b>rmation* <b>i</b>s <b>a</b>ny <b>st</b>ep <b>th</b>at <b>chan</b>ges <b>da</b>ta <b>betw</b>een <b>sou</b>rce <b>a</b>nd <b>mod</b>el: <b>clea</b>ning, <b>join</b>ing, <b>conve</b>rting <b>typ</b>es, <b>scal</b>ing, <b>enco</b>ding. AWS <b>h</b>as <b>seve</b>ral <b>too</b>ls <b>th</b>at <b>dif</b>fer <b>mai</b>nly <b>b</b>y **who uses them** (<b>anal</b>yst, <b>da</b>ta <b>scien</b>tist, <b>engi</b>neer) <b>a</b>nd **how big** <b>t</b>he <b>da</b>ta <b>i</b>s.

**The tools:**
- **AWS Glue** (ETL <b>jo</b>bs, <b>Stu</b>dio, <b>Gl</b>ue <b>f</b>or <b>R</b>ay/<b>Pyt</b>hon <b>she</b>ll): <b>serve</b>rless, <b>sched</b>uled, <b>lar</b>ge-<b>sca</b>le ETL <b>in</b>to <b>cura</b>ted <b>data</b>sets; <b>integ</b>rates <b>wi</b>th <b>t</b>he <b>Da</b>ta <b>Cata</b>log.
- **AWS Glue DataBrew**: **no-code** <b>vis</b>ual <b>clea</b>ning/<b>normali</b>zation <b>f</b>or <b>anal</b>ysts. <b>I</b>t <b>h</b>as 250+ <b>trans</b>forms, <b>bui</b>lds <b>a</b> *<b>prof</b>ile* <b>o</b>f <b>yo</b>ur <b>da</b>ta (<b>stati</b>stics, <b>miss</b>ing <b>val</b>ues), <b>a</b>nd <b>sav</b>es <b>yo</b>ur <b>ste</b>ps <b>a</b>s <b>a</b> <b>reus</b>able **recipe** <b>th</b>at <b>ru</b>ns <b>a</b>s <b>a</b> <b>j</b>ob.
- **Spark on Amazon EMR** (EMR <b>o</b>n EC2/<b>Serve</b>rless/<b>Elas</b>tic <b>Kuber</b>netes <b>Serv</b>ice [EKS]): <b>ve</b>ry <b>lar</b>ge <b>o</b>r <b>cus</b>tom <b>distri</b>buted <b>proce</b>ssing, <b>Sp</b>ot <b>co</b>st <b>savi</b>ngs, <b>a</b>nd <b>t</b>he <b>pla</b>ce <b>t</b>o <b>reu</b>se <b>exis</b>ting <b>Spa</b>rk <b>co</b>de.
- **SageMaker Data Wrangler** (<b>i</b>n **SageMaker Canvas**): ML-<b>focu</b>sed <b>vis</b>ual <b>da</b>ta <b>pr</b>ep.
  - <b>Imp</b>ort, <b>th</b>en <b>a</b> **data quality and insights report** (<b>miss</b>ing <b>val</b>ues, <b>outl</b>iers, <b>tar</b>get <b>leak</b>age, <b>imbal</b>ance).
  - **Quick model**: <b>tra</b>ins <b>a</b> <b>fa</b>st <b>mod</b>el <b>t</b>o <b>esti</b>mate <b>h</b>ow <b>use</b>ful <b>yo</b>ur <b>feat</b>ures <b>a</b>re.
  - 300+ <b>trans</b>forms (<b>enc</b>ode, <b>sca</b>le, <b>imp</b>ute, <b>featu</b>rize <b>te</b>xt/<b>dat</b>es), <b>cus</b>tom PySpark/<b>pan</b>das <b>co</b>de, <b>a</b>nd **generative AI chat for data prep**.
  - <b>Expo</b>rts <b>t</b>o **SageMaker Pipelines**, <b>a</b> <b>Proce</b>ssing <b>j</b>ob, <b>Feat</b>ure <b>Sto</b>re, <b>o</b>r <b>Pyt</b>hon <b>co</b>de.
- **SageMaker Processing jobs**: <b>r</b>un <b>yo</b>ur <b>o</b>wn <b>p</b>re-<b>proce</b>ssing <b>scr</b>ipt (<b>sci</b>kit-<b>lea</b>rn, PySpark, <b>cus</b>tom <b>conta</b>iners) <b>o</b>n <b>mana</b>ged, <b>ephem</b>eral <b>clus</b>ters <b>th</b>at <b>exi</b>st <b>on</b>ly <b>f</b>or <b>t</b>he <b>r</b>un; <b>inp</b>uts <b>a</b>nd <b>outp</b>uts <b>a</b>re <b>i</b>n S3.
- **Athena CTAS / Redshift SQL**: SQL <b>transfor</b>mations.
- **Lambda**: <b>lightw</b>eight <b>eve</b>nt-<b>dri</b>ven <b>trans</b>forms (<b>sma</b>ll, <b>qui</b>ck, <b>trigg</b>ered <b>b</b>y <b>a</b>n <b>eve</b>nt <b>su</b>ch <b>a</b>s <b>a</b> <b>fi</b>le <b>upl</b>oad).

**How to choose:**

| <b>W</b>ho / <b>wh</b>at | <b>To</b>ol |
|---|---|
| <b>Engin</b>eers, <b>sched</b>uled <b>serve</b>rless ETL | **Glue** |
| <b>Busi</b>ness <b>anal</b>ysts, <b>n</b>o <b>co</b>de | **DataBrew** |
| <b>Da</b>ta <b>scien</b>tists, <b>vis</b>ual ML <b>pr</b>ep <b>wi</b>th <b>repo</b>rts <b>a</b>nd <b>exp</b>ort <b>t</b>o <b>pipe</b>line | **Data Wrangler** |
| <b>Yo</b>ur <b>o</b>wn <b>sci</b>kit-<b>lea</b>rn/<b>Spa</b>rk <b>scr</b>ipt, <b>mana</b>ged <b>inf</b>ra | **SageMaker Processing** |
| <b>Mass</b>ive <b>o</b>r <b>exis</b>ting <b>Spa</b>rk | **EMR** |

**Exam traps:**
- "<b>Da</b>ta <b>scien</b>tists <b>wa</b>nt <b>vis</b>ual ML <b>da</b>ta <b>pr</b>ep <b>wi</b>th <b>a</b> <b>leak</b>age/<b>imbal</b>ance <b>rep</b>ort <b>a</b>nd <b>exp</b>ort <b>t</b>o <b>a</b> <b>pipe</b>line" → **Data Wrangler**.
- "<b>Busi</b>ness <b>anal</b>ysts <b>cle</b>an <b>da</b>ta <b>with</b>out <b>co</b>de" → **DataBrew**.
- "<b>R</b>un <b>cus</b>tom <b>sci</b>kit-<b>lea</b>rn <b>preproc</b>essing <b>o</b>n <b>mana</b>ged <b>infrast</b>ructure" → **SageMaker Processing**.

### Transforming streaming data (skill 1.2.3) `[also: DEA]`

**What it is.** <b>T</b>he <b>sa</b>me <b>transfo</b>rmation <b>id</b>ea <b>appl</b>ied <b>t</b>o <b>da</b>ta <b>i</b>n <b>mot</b>ion: <b>cha</b>nge <b>ea</b>ch <b>rec</b>ord (<b>o</b>r <b>a</b> <b>win</b>dow <b>o</b>f <b>rec</b>ent <b>reco</b>rds) *<b>whi</b>le <b>i</b>t <b>flo</b>ws*, <b>bef</b>ore <b>i</b>t <b>i</b>s <b>sto</b>red <b>o</b>r <b>us</b>ed.

**The options:**
- **Lambda** <b>o</b>n <b>Kine</b>sis/MSK/<b>Sim</b>ple <b>Que</b>ue <b>Serv</b>ice (SQS) <b>v</b>ia *<b>eve</b>nt <b>sou</b>rce <b>mapp</b>ings* (AWS <b>pol</b>ls <b>t</b>he <b>str</b>eam <b>a</b>nd <b>invo</b>kes <b>yo</b>ur <b>func</b>tion <b>wi</b>th <b>batc</b>hes): <b>p</b>er-<b>rec</b>ord <b>trans</b>forms, <b>enric</b>hment (<b>add</b>ing <b>fie</b>lds <b>fr</b>om <b>anot</b>her <b>sou</b>rce), <b>writ</b>ing <b>feat</b>ures <b>t</b>o <b>t</b>he <b>Feat</b>ure <b>Sto</b>re <b>onl</b>ine <b>sto</b>re.
- **Firehose Lambda transformations**: <b>cha</b>nge <b>ea</b>ch <b>bat</b>ch <b>o</b>n <b>i</b>ts <b>w</b>ay <b>t</b>o S3/<b>Reds</b>hift/OpenSearch.
- **Spark Structured Streaming** (<b>Gl</b>ue <b>strea</b>ming <b>jo</b>bs, EMR): <b>Spa</b>rk's <b>w</b>ay <b>t</b>o <b>tre</b>at <b>a</b> <b>str</b>eam <b>a</b>s <b>a</b> <b>contin</b>uously <b>grow</b>ing <b>tab</b>le.
- **Managed Service for Apache Flink**: <b>stat</b>eful <b>wind</b>ows <b>a</b>nd <b>joi</b>ns *<b>o</b>f <b>stre</b>ams* (<b>e</b>.<b>g</b>., <b>mat</b>ch <b>a</b> <b>cli</b>ck <b>wi</b>th <b>a</b> <b>purc</b>hase <b>seco</b>nds <b>lat</b>er).
- **EventBridge Pipes** <b>enric</b>hment: <b>conn</b>ect <b>a</b> <b>sou</b>rce <b>t</b>o <b>a</b> <b>tar</b>get <b>wi</b>th <b>a</b>n <b>opti</b>onal <b>enr</b>ich <b>st</b>ep.

**Choosing:** <b>p</b>er-<b>rec</b>ord, <b>state</b>less → <b>Lam</b>bda/<b>Fire</b>hose <b>trans</b>form. <b>Nee</b>ds <b>mem</b>ory <b>acr</b>oss <b>reco</b>rds (<b>wind</b>ows, <b>joi</b>ns, <b>runn</b>ing <b>tot</b>als) → <b>Fli</b>nk <b>o</b>r <b>Spa</b>rk <b>Struc</b>tured <b>Strea</b>ming.

**Exam traps:**
- "<b>Trans</b>form <b>ea</b>ch <b>strea</b>ming <b>rec</b>ord <b>bef</b>ore <b>stor</b>age <b>wi</b>th <b>mini</b>mal <b>o</b>ps" → **Firehose + Lambda transform**.
- "<b>Wind</b>owed <b>aggreg</b>ations <b>ov</b>er <b>stre</b>ams" → **Flink** (<b>o</b>r <b>Spa</b>rk <b>Struc</b>tured <b>Strea</b>ming).

### Feature engineering techniques (skill 1.2.4)

**What it is.** *<b>Feat</b>ure <b>engine</b>ering* <b>mea</b>ns <b>turn</b>ing <b>r</b>aw <b>colu</b>mns <b>in</b>to <b>inp</b>uts <b>th</b>at <b>he</b>lp <b>t</b>he <b>mod</b>el <b>lea</b>rn. <b>Mod</b>els <b>on</b>ly <b>under</b>stand <b>numb</b>ers <b>a</b>nd <b>a</b>re <b>sensi</b>tive <b>t</b>o <b>sca</b>le, <b>sk</b>ew <b>a</b>nd <b>for</b>mat, <b>s</b>o <b>y</b>ou <b>resh</b>ape <b>t</b>he <b>da</b>ta. <b>Bel</b>ow, <b>ea</b>ch <b>techn</b>ique <b>h</b>as <b>i</b>ts <b>purp</b>ose <b>fir</b>st.

**Why scaling matters (intuition).** <b>Imag</b>ine <b>predi</b>cting <b>hou</b>se <b>pri</b>ce <b>fr</b>om `size_sqm` (30–300) <b>a</b>nd `price_of_nearest_station_ticket` (1–5). <b>Algor</b>ithms <b>th</b>at <b>u</b>se <b>dista</b>nces <b>o</b>r <b>grad</b>ient <b>ste</b>ps <b>wou</b>ld <b>tre</b>at <b>t</b>he <b>lar</b>ger <b>numb</b>ers <b>a</b>s <b>mo</b>re <b>impor</b>tant <b>sim</b>ply <b>beca</b>use <b>th</b>ey <b>a</b>re <b>big</b>ger. <b>Putt</b>ing <b>feat</b>ures <b>o</b>n <b>a</b> <b>compa</b>rable <b>sca</b>le <b>fix</b>es <b>th</b>at.

**Worked example (scaling).** <b>Ag</b>es `[20, 30, 60]`.
- **Min-max normalization**: `(x − min) / (max − min)` → `[0, 0.25, 1]`. <b>Every</b>thing <b>lan</b>ds <b>i</b>n 0–1.
- **Standardization (z-score)**: `(x − mean) / std`. <b>Me</b>an <b>i</b>s 36.7 <b>a</b>nd <b>s</b>td ≈ 17.0 → <b>abo</b>ut `[−0.98, −0.39, 1.37]`; <b>res</b>ult <b>h</b>as <b>me</b>an 0 <b>a</b>nd <b>s</b>td 1.

**The techniques:**

| <b>Techn</b>ique | <b>Wh</b>at/<b>wh</b>en |
|---|---|
| **Normalization (min-max)** | <b>Sca</b>le <b>t</b>o [0,1]; <b>boun</b>ded <b>feat</b>ures; <b>neu</b>ral <b>ne</b>ts, <b>k</b>-NN |
| **Standardization (z-score)** | <b>Me</b>an 0, <b>s</b>td 1; <b>lin</b>ear <b>mod</b>els, SVM, <b>Princ</b>ipal <b>Compo</b>nent <b>Anal</b>ysis (PCA), <b>grad</b>ient <b>meth</b>ods; <b>rob</b>ust <b>wh</b>en <b>distrib</b>utions <b>roug</b>hly <b>nor</b>mal |
| **Robust scaling** | <b>Us</b>es <b>med</b>ian/IQR (<b>interqu</b>artile <b>ran</b>ge, <b>t</b>he <b>mid</b>dle 50% <b>spr</b>ead), <b>s</b>o <b>a</b> <b>f</b>ew <b>hu</b>ge <b>outl</b>iers <b>d</b>on't <b>dist</b>ort <b>i</b>t; <b>outl</b>ier-<b>hea</b>vy <b>feat</b>ures |
| **Log transformation** | <b>Comp</b>ress <b>rig</b>ht-<b>ske</b>wed <b>da</b>ta (<b>inc</b>ome, <b>cou</b>nts: <b>a</b> <b>f</b>ew <b>hu</b>ge <b>val</b>ues, <b>ma</b>ny <b>sma</b>ll); <b>han</b>dle <b>wi</b>th <b>l</b>og(<b>x</b>+1) <b>f</b>or <b>zer</b>os <b>sin</b>ce <b>l</b>og(0) <b>i</b>s <b>undef</b>ined |
| **Binning (discretization)** | <b>Gro</b>up <b>conti</b>nuous <b>val</b>ues (<b>a</b>ge <b>ban</b>ds) <b>t</b>o <b>capt</b>ure <b>n</b>on-<b>lin</b>ear <b>effe</b>cts/<b>red</b>uce <b>noi</b>se; <b>quan</b>tile <b>bi</b>ns (<b>equ</b>al <b>cou</b>nts <b>p</b>er <b>b</b>in) <b>v</b>s <b>equ</b>al-<b>wid</b>th <b>bi</b>ns |
| **Feature splitting** | <b>Spl</b>it <b>compo</b>site <b>fie</b>lds (<b>times</b>tamp → <b>ho</b>ur/<b>d</b>ay/<b>mon</b>th/<b>week</b>day; <b>addr</b>ess → <b>ci</b>ty/<b>z</b>ip; <b>fu</b>ll <b>na</b>me → <b>fir</b>st/<b>la</b>st) <b>s</b>o <b>patt</b>erns <b>li</b>ke "<b>week</b>end" <b>bec</b>ome <b>visi</b>ble |
| **One-hot encoding** | <b>Nomi</b>nal <b>categ</b>ories (<b>n</b>o <b>ord</b>er) <b>wi</b>th <b>f</b>ew <b>val</b>ues: `red/green/blue` → <b>thr</b>ee 0/1 <b>colu</b>mns |
| **Label/ordinal encoding** | <b>Orde</b>red <b>categ</b>ories (`low<medium<high` → 0,1,2) |
| **Target/frequency encoding, embeddings** | <b>Hi</b>gh-<b>cardin</b>ality <b>categ</b>ories (<b>thous</b>ands <b>o</b>f <b>val</b>ues, <b>e</b>.<b>g</b>., <b>z</b>ip <b>co</b>de), <b>whe</b>re <b>o</b>ne-<b>h</b>ot <b>wou</b>ld <b>expl</b>ode |
| **Feature crossing / interactions** | <b>Comb</b>ine <b>feat</b>ures (<b>l</b>at × <b>lo</b>ng <b>buck</b>ets) <b>s</b>o <b>t</b>he <b>mod</b>el <b>se</b>es <b>joi</b>nt <b>effe</b>cts |
| **Text features** | <b>B</b>ag-<b>o</b>f-<b>wor</b>ds (<b>wo</b>rd <b>cou</b>nts), **Term Frequency–Inverse Document Frequency (TF-IDF)** (<b>cou</b>nts, <b>do</b>wn-<b>weig</b>hted <b>f</b>or <b>wor</b>ds <b>com</b>mon <b>i</b>n <b>eve</b>ry <b>docu</b>ment), <b>n</b>-<b>gra</b>ms (<b>wo</b>rd <b>pai</b>rs/<b>trip</b>les), <b>embed</b>dings |
| **Imputation** | <b>Fi</b>ll <b>miss</b>ing <b>val</b>ues: <b>me</b>an/<b>med</b>ian/<b>mo</b>de, <b>mod</b>el-<b>bas</b>ed, <b>a</b>dd <b>a</b> "<b>miss</b>ing" <b>indic</b>ator <b>col</b>umn |
| **Dimensionality reduction** | PCA (<b>comp</b>ress <b>ma</b>ny <b>corre</b>lated <b>colu</b>mns <b>in</b>to <b>a</b> <b>f</b>ew), [<b>feat</b>ure <b>selec</b>tion](00-ml-basics.md#feature-selection-and-dimensionality-reduction) <b>b</b>y <b>impor</b>tance/<b>correl</b>ation |

**Key rule.** <b>F</b>it <b>scal</b>ers/<b>enco</b>ders <b>o</b>n **training data only**, <b>th</b>en <b>app</b>ly <b>t</b>he <b>sa</b>me <b>fit</b>ted <b>val</b>ues <b>t</b>o <b>valid</b>ation/<b>te</b>st/<b>infer</b>ence. <b>I</b>f <b>y</b>ou <b>comp</b>ute <b>t</b>he <b>me</b>an <b>fr</b>om <b>a</b>ll <b>da</b>ta <b>inclu</b>ding <b>te</b>st, <b>te</b>st <b>inform</b>ation <b>lea</b>ks <b>in</b>to <b>trai</b>ning. <b>Pers</b>ist <b>t</b>he <b>transfo</b>rmation <b>wi</b>th <b>t</b>he <b>mod</b>el (<b>infer</b>ence <b>pipe</b>line/<b>preproc</b>essing <b>conta</b>iner) <b>s</b>o <b>produ</b>ction <b>us</b>es <b>ident</b>ical <b>ste</b>ps.

**Which models need scaling?** <b>Tr</b>ee-<b>bas</b>ed <b>mod</b>els (XGBoost, <b>ran</b>dom <b>for</b>est) <b>d</b>on't <b>ne</b>ed <b>scal</b>ing <b>beca</b>use <b>th</b>ey <b>spl</b>it <b>o</b>n <b>thres</b>holds. <b>Dist</b>ance-<b>bas</b>ed (<b>k</b>-<b>mea</b>ns, <b>k</b>-NN) <b>a</b>nd <b>grad</b>ient-<b>bas</b>ed (<b>neu</b>ral <b>ne</b>ts, <b>lin</b>ear <b>mod</b>els) <b>on</b>es <b>d</b>o.

**Exam traps:**
- "<b>Inc</b>ome <b>feat</b>ure <b>heav</b>ily <b>rig</b>ht-<b>ske</b>wed" → **log transform**.
- "<b>Feat</b>ures <b>o</b>n <b>ve</b>ry <b>diffe</b>rent <b>sca</b>les <b>f</b>or <b>k</b>-<b>mea</b>ns" → **standardize/normalize**.
- "<b>Da</b>te <b>col</b>umn <b>unus</b>able" → **split into components**.
- "<b>Sca</b>ler <b>f</b>it <b>o</b>n <b>t</b>he <b>fu</b>ll <b>data</b>set" → **leakage**; <b>f</b>it <b>o</b>n <b>trai</b>ning <b>on</b>ly.

### Embedding models (skill 1.2.5) 🆕 `[also: AIP]`

**What it is.** <b>A</b>n **embedding model** <b>i</b>s <b>a</b> <b>neu</b>ral <b>netw</b>ork <b>th</b>at <b>conv</b>erts <b>a</b> <b>pie</b>ce <b>o</b>f <b>te</b>xt <b>o</b>r <b>a</b>n <b>ima</b>ge <b>in</b>to <b>a</b> <b>vec</b>tor (<b>a</b> <b>li</b>st <b>o</b>f, <b>s</b>ay, 1024 <b>numb</b>ers) <b>i</b>n <b>whi</b>ch *<b>mean</b>ing <b>beco</b>mes <b>geom</b>etry*: <b>simi</b>lar <b>thi</b>ngs <b>ha</b>ve <b>nea</b>rby <b>vect</b>ors. <b>I</b>t <b>i</b>s <b>us</b>ed <b>f</b>or <b>sema</b>ntic <b>sea</b>rch, <b>clust</b>ering, [<b>classif</b>ication](00-ml-basics.md#supervised-unsupervised-self-supervised-and-reinforcement-learning) <b>a</b>nd RAG. <b>Thi</b>nk <b>o</b>f <b>i</b>t <b>a</b>s <b>giv</b>ing <b>eve</b>ry <b>sent</b>ence GPS <b>coordi</b>nates <b>o</b>n <b>a</b> "<b>m</b>ap <b>o</b>f <b>mean</b>ing".

**The models:**
- **Amazon Titan Text Embeddings V2** (<b>Bedr</b>ock): <b>config</b>urable 256/512/1024 <b>dimen</b>sions, <b>opti</b>onal <b>normali</b>zation, <b>multil</b>ingual.
- **Titan Multimodal Embeddings** / **Amazon Nova multimodal embeddings**: <b>te</b>xt <b>a</b>nd <b>ima</b>ges <b>i</b>n <b>t</b>he *<b>sa</b>me* <b>spa</b>ce, <b>s</b>o <b>a</b> <b>te</b>xt <b>que</b>ry <b>c</b>an <b>retr</b>ieve <b>ima</b>ges.
- **Cohere Embed** (<b>multil</b>ingual) <b>o</b>n <b>Bedr</b>ock.
- <b>Op</b>en <b>mod</b>els (<b>sent</b>ence-<b>transf</b>ormers, BGE, E5, CLIP) <b>hos</b>ted <b>o</b>n **SageMaker AI** (JumpStart), <b>o</b>r **BlazingText** (Word2Vec) <b>f</b>or <b>wo</b>rd-<b>lev</b>el <b>embed</b>dings.

**Configuration choices and why:**
- **Dimension**: <b>smal</b>ler = <b>chea</b>per <b>stor</b>age <b>a</b>nd <b>fas</b>ter <b>sea</b>rch <b>b</b>ut <b>slig</b>htly <b>low</b>er <b>accu</b>racy.
- **Normalize** <b>vect</b>ors (<b>sca</b>le <b>t</b>o <b>len</b>gth 1) <b>wh</b>en <b>usi</b>ng <b>cos</b>ine/<b>inn</b>er-<b>prod</b>uct <b>simil</b>arity.
- **Max input [tokens](00-ml-basics.md#tokens-and-context-window)**: <b>t</b>he <b>mod</b>el <b>c</b>an <b>on</b>ly <b>emb</b>ed <b>s</b>o <b>mu</b>ch <b>te</b>xt <b>a</b>t <b>on</b>ce, <b>s</b>o <b>chu</b>nk <b>docum</b>ents <b>t</b>o <b>f</b>it.
- **Batch embedding**: <b>f</b>or <b>lar</b>ge <b>corp</b>ora <b>u</b>se <b>Bedr</b>ock **batch inference** (<b>chea</b>per, <b>asynch</b>ronous) <b>inst</b>ead <b>o</b>f <b>o</b>ne <b>ca</b>ll <b>a</b>t <b>a</b> <b>ti</b>me.
- **Consistency**: <b>u</b>se <b>t</b>he <b>sa</b>me <b>mod</b>el <b>f</b>or <b>inde</b>xing <b>a</b>nd <b>quer</b>ying. <b>I</b>f <b>y</b>ou <b>cha</b>nge <b>mod</b>els, <b>r</b>e-<b>emb</b>ed <b>every</b>thing, <b>sin</b>ce <b>vect</b>ors <b>fr</b>om <b>diffe</b>rent <b>mod</b>els <b>a</b>re <b>n</b>ot <b>compa</b>rable.
- **Input type hints**: <b>so</b>me <b>mod</b>els <b>ta</b>ke <b>a</b> <b>fl</b>ag <b>say</b>ing "<b>th</b>is <b>i</b>s <b>a</b> <b>que</b>ry" <b>v</b>s "<b>th</b>is <b>i</b>s <b>a</b> <b>docu</b>ment".

**Calling:** <b>Bedr</b>ock `InvokeModel` <b>wi</b>th <b>t</b>he <b>embed</b>ding <b>mod</b>el ID <b>retu</b>rns <b>a</b>n `embedding` <b>arr</b>ay; SageMaker <b>endp</b>oint <b>f</b>or <b>se</b>lf-<b>hos</b>ted <b>mod</b>els.

**Exam traps:**
- "<b>Sema</b>ntic <b>sea</b>rch <b>acr</b>oss <b>te</b>xt <b>a</b>nd <b>prod</b>uct <b>ima</b>ges" → **multimodal embeddings**.
- "<b>Red</b>uce <b>vec</b>tor <b>stor</b>age <b>co</b>st <b>wi</b>th <b>accep</b>table <b>accu</b>racy [<b>lo</b>ss](00-ml-basics.md#loss-function-and-gradient-descent)" → **smaller embedding dimension / quantization**.
- "<b>Emb</b>ed 100 <b>mill</b>ion <b>docum</b>ents <b>chea</b>ply" → **batch inference**.

### Advanced text pre-processing (skill 1.2.6) 🆕

**What it is.** <b>Mod</b>els <b>c</b>an't <b>re</b>ad <b>wor</b>ds, <b>on</b>ly <b>numb</b>ers. <b>P</b>re-<b>proce</b>ssing <b>cle</b>ans <b>te</b>xt <b>a</b>nd <b>conv</b>erts <b>i</b>t <b>t</b>o <b>tok</b>ens <b>t</b>he <b>mod</b>el <b>unders</b>tands.

**Tokenization.** <b>A</b> **token** <b>i</b>s <b>t</b>he <b>un</b>it <b>a</b> <b>mod</b>el <b>rea</b>ds: <b>a</b> <b>wo</b>rd, <b>pa</b>rt <b>o</b>f <b>a</b> <b>wo</b>rd, <b>o</b>r <b>a</b> <b>chara</b>cter. "<b>unhapp</b>iness" <b>mig</b>ht <b>bec</b>ome `un`, `happi`, `ness`.
- *<b>Clas</b>sic NLP* (<b>Natu</b>ral <b>Lang</b>uage <b>Proce</b>ssing): <b>wo</b>rd <b>tokeni</b>zation, <b>lowerc</b>asing, <b>st</b>op-<b>wo</b>rd <b>remo</b>val (<b>drop</b>ping "<b>t</b>he", "<b>a</b>"), <b>stem</b>ming/<b>lemmati</b>zation (<b>redu</b>cing "<b>runn</b>ing/<b>r</b>an" <b>t</b>o "<b>r</b>un"), <b>n</b>-<b>gra</b>ms.
- *<b>Mod</b>ern <b>mod</b>els* <b>u</b>se **subword tokenizers** (<b>By</b>te-<b>Pa</b>ir <b>Enco</b>ding [BPE], WordPiece, SentencePiece), <b>whi</b>ch <b>a</b>re <b>ti</b>ed <b>t</b>o <b>t</b>he <b>mod</b>el. <b>S</b>o: **always use the model's own tokenizer**, <b>cou</b>nt <b>tok</b>ens <b>t</b>o <b>f</b>it <b>cont</b>ext <b>wind</b>ows <b>a</b>nd <b>esti</b>mate <b>co</b>st, <b>a</b>nd <b>han</b>dle <b>spec</b>ial <b>tok</b>ens <b>a</b>nd <b>m</b>ax <b>sequ</b>ence <b>len</b>gth (<b>trunc</b>ation <b>cu</b>ts <b>exc</b>ess; <b>padd</b>ing <b>fil</b>ls <b>sho</b>rt <b>inp</b>uts <b>t</b>o <b>equ</b>al <b>len</b>gth).

**Normalization:** <b>Unic</b>ode <b>normali</b>zation, <b>white</b>space/HTML <b>strip</b>ping, <b>d</b>e-<b>duplic</b>ation, <b>lang</b>uage <b>detec</b>tion (<b>Compr</b>ehend), <b>spel</b>ling <b>corre</b>ction <b>whe</b>re <b>approp</b>riate, <b>consi</b>stent <b>cas</b>ing <b>f</b>or <b>ca</b>se-<b>insens</b>itive <b>mod</b>els.

**Domain-specific augmentation** (<b>crea</b>ting <b>mo</b>re <b>trai</b>ning <b>te</b>xt <b>wh</b>en <b>y</b>ou <b>ha</b>ve <b>lit</b>tle):
- <b>Syno</b>nym/<b>termin</b>ology <b>replac</b>ement <b>usi</b>ng <b>dom</b>ain <b>dictio</b>naries.
- **Back-translation**: <b>trans</b>late <b>t</b>o <b>anot</b>her <b>lang</b>uage <b>a</b>nd <b>ba</b>ck <b>t</b>o <b>g</b>et <b>a</b> <b>parap</b>hrase.
- <b>Paraph</b>rasing <b>wi</b>th <b>a</b> <b>Lar</b>ge <b>Lang</b>uage <b>Mod</b>el (LLM).
- <b>Ent</b>ity <b>swap</b>ping (<b>repl</b>ace <b>o</b>ne <b>prod</b>uct <b>na</b>me <b>wi</b>th <b>anot</b>her).
- <b>Temp</b>late-<b>bas</b>ed <b>synth</b>etic <b>exam</b>ples.
- **Synthetic data generation** <b>wi</b>th <b>Found</b>ation <b>Mod</b>els (FMs) <b>f</b>or <b>ra</b>re <b>clas</b>ses (<b>alw</b>ays <b>vali</b>date <b>qual</b>ity).
- <b>Cus</b>tom <b>vocabu</b>laries (<b>Trans</b>cribe) <b>a</b>nd <b>cus</b>tom <b>ent</b>ity <b>recogn</b>izers (<b>Compr</b>ehend) <b>tea</b>ch <b>serv</b>ices <b>yo</b>ur <b>jar</b>gon.

**Exam traps:**
- "<b>T</b>oo <b>lit</b>tle <b>trai</b>ning <b>te</b>xt <b>f</b>or <b>a</b> <b>ra</b>re <b>int</b>ent" → **augmentation** (<b>ba</b>ck-<b>transl</b>ation/LLM <b>parap</b>hrase).
- "<b>Inp</b>uts <b>exc</b>eed <b>mod</b>el <b>cont</b>ext" → <b>toke</b>nize/<b>cou</b>nt <b>a</b>nd **chunk/truncate**.

### Preparing documents for RAG (skill 1.2.7) 🆕 `[also: AIP]`

**What it is.** <b>I</b>n RAG, <b>a</b> <b>ques</b>tion <b>i</b>s <b>answ</b>ered <b>b</b>y <b>fir</b>st *<b>retri</b>eving* <b>rele</b>vant <b>pass</b>ages <b>fr</b>om <b>yo</b>ur <b>docum</b>ents. <b>F</b>or <b>th</b>at <b>t</b>o <b>wo</b>rk, <b>docum</b>ents <b>mu</b>st <b>b</b>e **parsed** (<b>tur</b>ned <b>in</b>to <b>cle</b>an <b>te</b>xt), **chunked** (<b>c</b>ut <b>in</b>to <b>pass</b>ages) <b>a</b>nd <b>giv</b>en **metadata** (<b>lab</b>els <b>f</b>or <b>filte</b>ring). <b>Qual</b>ity <b>he</b>re <b>deci</b>des <b>whet</b>her <b>retri</b>eval <b>fin</b>ds <b>t</b>he <b>rig</b>ht <b>pass</b>age.

**Parsing.** <b>Extr</b>act <b>te</b>xt <b>fr</b>om PDFs, HTML, <b>Off</b>ice <b>do</b>cs, <b>ima</b>ges <b>a</b>nd <b>tab</b>les. <b>Bedr</b>ock <b>Knowl</b>edge <b>Bas</b>es <b>pars</b>ers: <b>defa</b>ult <b>te</b>xt <b>pars</b>ing, **foundation model parsing** <b>o</b>r **Bedrock Data Automation** <b>f</b>or <b>comp</b>lex <b>layo</b>uts/<b>tab</b>les/<b>figu</b>res; <b>Text</b>ract <b>al</b>so <b>wor</b>ks.

**Chunking (why).** <b>A</b> <b>who</b>le <b>man</b>ual <b>w</b>on't <b>f</b>it <b>i</b>n <b>a</b> <b>pro</b>mpt, <b>a</b>nd <b>a</b> <b>vec</b>tor <b>f</b>or <b>a</b> 50-<b>pa</b>ge <b>docu</b>ment <b>i</b>s <b>a</b> <b>blu</b>rry <b>aver</b>age <b>o</b>f <b>every</b>thing. <b>Sma</b>ll <b>pie</b>ces <b>retr</b>ieve <b>mo</b>re <b>preci</b>sely. <b>B</b>ut <b>i</b>f <b>a</b> <b>chu</b>nk <b>i</b>s *<b>t</b>oo* <b>sma</b>ll <b>i</b>t <b>los</b>es <b>surrou</b>nding <b>cont</b>ext; <b>t</b>oo <b>lar</b>ge <b>a</b>nd <b>i</b>t <b>i</b>s <b>noi</b>sy <b>a</b>nd <b>cos</b>ts <b>mo</b>re <b>tok</b>ens. **Overlap** (<b>repea</b>ting <b>t</b>he <b>e</b>nd <b>o</b>f <b>o</b>ne <b>chu</b>nk <b>a</b>t <b>t</b>he <b>sta</b>rt <b>o</b>f <b>t</b>he <b>ne</b>xt) <b>prese</b>rves <b>conti</b>nuity <b>acr</b>oss <b>c</b>ut <b>poi</b>nts.

<b>Strat</b>egies (<b>Bedr</b>ock <b>Knowl</b>edge <b>Bas</b>es <b>opti</b>ons):
- **Fixed-size** (<b>m</b>ax <b>tok</b>ens + **overlap %**): <b>sim</b>ple, <b>predic</b>table.
- **Default** (~300 <b>tok</b>ens, <b>sent</b>ence-<b>awa</b>re).
- **Hierarchical**: <b>sma</b>ll <b>chi</b>ld <b>chu</b>nks <b>a</b>re <b>us</b>ed <b>f</b>or <b>prec</b>ise <b>matc</b>hing, <b>th</b>en <b>t</b>he <b>lar</b>ger <b>par</b>ent <b>chu</b>nk <b>i</b>s <b>retu</b>rned <b>f</b>or <b>cont</b>ext.
- **Semantic**: <b>spl</b>it <b>whe</b>re <b>mean</b>ing <b>chan</b>ges (<b>embed</b>ding <b>simil</b>arity); <b>bet</b>ter <b>coher</b>ence, <b>mo</b>re <b>co</b>st.
- **No chunking** (<b>p</b>re-<b>chun</b>ked <b>fil</b>es), <b>o</b>r **custom chunking with a Lambda** (<b>e</b>.<b>g</b>., LangChain/LlamaIndex <b>split</b>ters, <b>split</b>ting <b>b</b>y <b>head</b>ings/<b>sect</b>ions/<b>tab</b>le <b>ro</b>ws).

**Metadata extraction.** <b>Att</b>ach <b>meta</b>data (<b>sou</b>rce, <b>tit</b>le, <b>aut</b>hor, <b>da</b>te, <b>depar</b>tment, <b>acc</b>ess <b>lev</b>el, <b>prod</b>uct) <b>v</b>ia **`.metadata.json` sidecar files** <b>i</b>n S3 (<b>a</b> <b>compa</b>nion <b>fi</b>le <b>ne</b>xt <b>t</b>o <b>ea</b>ch <b>docu</b>ment) <b>o</b>r <b>extra</b>cted <b>b</b>y <b>Lam</b>bda/LLM. <b>Th</b>is <b>enab</b>les **metadata filtering** <b>a</b>t <b>que</b>ry <b>ti</b>me (<b>e</b>.<b>g</b>., <b>on</b>ly <b>docum</b>ents <b>f</b>or <b>th</b>is <b>ten</b>ant/<b>ye</b>ar) <b>a</b>nd <b>citat</b>ions.

**Cleaning:** <b>rem</b>ove <b>boiler</b>plate (<b>head</b>ers/<b>foot</b>ers/<b>navig</b>ation), <b>ded</b>upe, <b>f</b>ix <b>enco</b>ding, <b>red</b>act PII <b>bef</b>ore <b>inde</b>xing, <b>ke</b>ep <b>tab</b>les <b>a</b>s <b>struc</b>tured <b>te</b>xt.

**Exam traps:**
- "<b>Answ</b>ers <b>mi</b>ss <b>cont</b>ext <b>beca</b>use <b>chu</b>nks <b>c</b>ut <b>sect</b>ions <b>i</b>n <b>ha</b>lf" → **hierarchical/semantic chunking or larger overlap**.
- "<b>Use</b>rs <b>sho</b>uld <b>on</b>ly <b>retr</b>ieve <b>the</b>ir <b>depar</b>tment's <b>docum</b>ents" → **metadata + filtering**.
- "<b>Comp</b>lex PDFs <b>wi</b>th <b>tab</b>les <b>par</b>sed <b>poo</b>rly" → **FM-based parsing / Bedrock Data Automation**.

### Masking, redacting and anonymizing data (skill 1.2.8) 🆕

**What it is.** <b>Trai</b>ning <b>da</b>ta <b>oft</b>en <b>cont</b>ains <b>sensi</b>tive <b>fac</b>ts <b>abo</b>ut <b>re</b>al <b>peo</b>ple (<b>nam</b>es, <b>ca</b>rd <b>numb</b>ers, <b>hea</b>lth <b>deta</b>ils). <b>Mod</b>els <b>c</b>an <b>memo</b>rize <b>a</b>nd <b>lat</b>er <b>rep</b>eat <b>th</b>em, <b>a</b>nd <b>la</b>ws <b>rest</b>rict <b>stor</b>ing <b>th</b>em. <b>S</b>o <b>y</b>ou **find** <b>t</b>he <b>sensi</b>tive <b>da</b>ta <b>a</b>nd <b>th</b>en **remove, hide or scramble** <b>i</b>t <b>bef</b>ore <b>i</b>t <b>reac</b>hes <b>a</b> <b>mod</b>el <b>o</b>r <b>l</b>og.

**Techniques (from strongest removal to most useful-preserving):**
- **Drop columns**: <b>del</b>ete <b>t</b>he <b>fie</b>ld <b>enti</b>rely.
- **Masking** (<b>part</b>ial): `4111-XXXX-XXXX-1111`.
- **Hashing**: <b>o</b>ne-<b>w</b>ay <b>scra</b>mble; **salted** (<b>a</b> <b>ran</b>dom <b>ext</b>ra <b>val</b>ue <b>mix</b>ed <b>i</b>n) <b>s</b>o <b>attac</b>kers <b>c</b>an't <b>reve</b>rse <b>i</b>t <b>b</b>y <b>look</b>ing <b>u</b>p <b>com</b>mon <b>val</b>ues.
- **Tokenization**: <b>sw</b>ap <b>t</b>he <b>val</b>ue <b>f</b>or <b>a</b> <b>tok</b>en, <b>wi</b>th <b>t</b>he <b>mapp</b>ing <b>ke</b>pt <b>i</b>n <b>a</b> <b>sec</b>ure <b>vau</b>lt; <b>rever</b>sible <b>b</b>y <b>autho</b>rised <b>syst</b>ems.
- **Generalization**: <b>a</b>ge 37 → "30–39", <b>z</b>ip → <b>reg</b>ion.
- **Noise / differential privacy**: <b>a</b>dd <b>contr</b>olled <b>rando</b>mness <b>s</b>o <b>n</b>o <b>indiv</b>idual <b>c</b>an <b>b</b>e <b>ident</b>ified.
- **Synthetic data** <b>repla</b>cing <b>re</b>al <b>reco</b>rds.
- **k-anonymity** <b>che</b>cks: <b>eve</b>ry <b>rec</b>ord <b>mu</b>st <b>lo</b>ok <b>li</b>ke <b>a</b>t <b>lea</b>st <b>k</b>−1 <b>oth</b>ers.

**Tools:**

| <b>To</b>ol | <b>U</b>se |
|---|---|
| **Amazon Macie** | <b>Disc</b>over PII/<b>sensi</b>tive <b>da</b>ta <b>i</b>n S3 <b>buck</b>ets (<b>mana</b>ged + <b>cus</b>tom <b>identi</b>fiers) |
| **Amazon Comprehend** `DetectPiiEntities`/`ContainsPiiEntities`, PII [<b>redac</b>tion](00-ml-basics.md#masking-redaction-and-anonymization) <b>jo</b>bs | <b>Fi</b>nd <b>a</b>nd <b>red</b>act PII <b>i</b>n <b>te</b>xt (<b>nam</b>es, SSNs, <b>car</b>ds, <b>addre</b>sses…) |
| **Comprehend Medical** `DetectPHI` | PHI <b>i</b>n <b>clin</b>ical <b>te</b>xt |
| **Amazon Transcribe** PII <b>redac</b>tion | <b>Red</b>act PII <b>i</b>n <b>transc</b>ripts (<b>a</b>nd <b>aud</b>io <b>f</b>or <b>Ca</b>ll <b>Analy</b>tics) |
| **AWS Glue sensitive data detection** / <b>Gl</b>ue <b>Stu</b>dio "<b>Det</b>ect PII" <b>trans</b>form | <b>Det</b>ect <b>a</b>nd <b>ma</b>sk/<b>ha</b>sh PII <b>colu</b>mns <b>i</b>n ETL |
| **Glue DataBrew** | <b>Mask</b>ing/<b>redac</b>tion, <b>hash</b>ing, <b>encry</b>ption <b>trans</b>forms <b>o</b>n <b>colu</b>mns |
| **Data Wrangler** | <b>Cus</b>tom <b>trans</b>forms <b>t</b>o <b>dr</b>op/<b>ha</b>sh/<b>encr</b>ypt <b>colu</b>mns |
| **Bedrock Guardrails sensitive information filters** | <b>Ma</b>sk/<b>blo</b>ck PII <b>i</b>n <b>prom</b>pts <b>a</b>nd <b>respo</b>nses |
| **CloudWatch Logs data protection** | <b>Ma</b>sk PII <b>i</b>n <b>lo</b>gs |
| **S3 Object Lambda** | <b>Red</b>act <b>o</b>n <b>re</b>ad (<b>a</b> <b>Lam</b>bda <b>alt</b>ers <b>t</b>he <b>obj</b>ect <b>a</b>s <b>i</b>t <b>i</b>s <b>retu</b>rned). <b>N</b>o <b>lon</b>ger <b>op</b>en <b>t</b>o <b>n</b>ew <b>custo</b>mers. |

**Mnemonic:** <b>Mac</b>ie *<b>fin</b>ds* PII <b>i</b>n S3 <b>buck</b>ets; <b>Compr</b>ehend *<b>reda</b>cts* <b>i</b>t <b>ins</b>ide <b>te</b>xt; <b>Gl</b>ue <b>hand</b>les <b>i</b>t *<b>i</b>n ETL <b>colu</b>mns*; <b>Guard</b>rails <b>han</b>dle <b>i</b>t *<b>a</b>t <b>pro</b>mpt/<b>resp</b>onse <b>ti</b>me*.

**Exam traps:**
- "<b>Rem</b>ove PII <b>fr</b>om <b>supp</b>ort <b>transc</b>ripts <b>bef</b>ore <b>trai</b>ning <b>a</b>n LLM" → **Comprehend/Transcribe PII redaction**.
- "<b>Ma</b>sk PII <b>colu</b>mns <b>i</b>n <b>a</b> <b>Gl</b>ue ETL <b>pipe</b>line" → **Glue sensitive data detection**.
- "<b>Whi</b>ch S3 <b>buck</b>ets <b>cont</b>ain PII?" → **Macie**.

### Preparing data for FM fine-tuning, continued pre-training and distillation (skill 1.2.9) 🆕 `[also: AIP]`

**What it is.** <b>A</b> **foundation model (FM)** <b>i</b>s <b>a</b> <b>ve</b>ry <b>lar</b>ge <b>mod</b>el <b>p</b>re-<b>trai</b>ned <b>o</b>n <b>hu</b>ge <b>gene</b>ral <b>da</b>ta. <b>Y</b>ou <b>c</b>an <b>ada</b>pt <b>i</b>t <b>t</b>o <b>yo</b>ur <b>nee</b>ds <b>i</b>n <b>diffe</b>rent <b>wa</b>ys, <b>ea</b>ch <b>need</b>ing <b>differ</b>ently <b>sha</b>ped <b>da</b>ta. <b>Anal</b>ogy: <b>a</b> <b>gene</b>ral-<b>prac</b>tice <b>doc</b>tor (<b>t</b>he FM) <b>c</b>an <b>b</b>e <b>giv</b>en <b>a</b> *<b>speci</b>alty <b>cou</b>rse* (<b>fi</b>ne-<b>tun</b>ing), *<b>yea</b>rs <b>o</b>f <b>read</b>ing <b>medi</b>cal <b>jour</b>nals* (<b>conti</b>nued <b>p</b>re-<b>trai</b>ning), <b>o</b>r *<b>tra</b>in <b>a</b> <b>jun</b>ior <b>doc</b>tor <b>b</b>y <b>exam</b>ple* (<b>distil</b>lation).

**The options:**

| <b>Customi</b>zation | <b>Da</b>ta <b>nee</b>ded | <b>Bedr</b>ock <b>for</b>mat (JSONL <b>i</b>n S3) |
|---|---|---|
| **Fine-tuning** (<b>super</b>vised) | **Labeled** <b>pro</b>mpt → <b>ide</b>al <b>resp</b>onse <b>pai</b>rs (<b>hund</b>reds <b>t</b>o <b>thous</b>ands, <b>hi</b>gh <b>qual</b>ity, <b>ta</b>sk-<b>spec</b>ific). <b>Teac</b>hes <b>sty</b>le, <b>for</b>mat <b>o</b>r <b>a</b> <b>ta</b>sk | `{"prompt": "...", "completion": "..."}` <b>f</b>or <b>te</b>xt <b>mod</b>els; **conversational/Converse format** (`system`, `messages` <b>wi</b>th `user`/`assistant` <b>rol</b>es) <b>f</b>or <b>ch</b>at <b>mod</b>els <b>li</b>ke <b>No</b>va/<b>Cla</b>ude; <b>ima</b>ge-<b>te</b>xt <b>pai</b>rs <b>f</b>or <b>multi</b>modal |
| **Continued pre-training** | **Unlabeled** <b>dom</b>ain <b>te</b>xt (<b>lar</b>ge <b>vol</b>ume) <b>t</b>o <b>tea</b>ch <b>vocab</b>ulary/<b>knowl</b>edge | `{"input": "..."}` |
| **Distillation** | **Prompts** (<b>a</b>nd <b>optio</b>nally <b>invoc</b>ation <b>lo</b>gs); <b>t</b>he **teacher** (<b>b</b>ig, <b>sma</b>rt, <b>cos</b>tly) <b>mod</b>el <b>gener</b>ates <b>respo</b>nses <b>us</b>ed <b>t</b>o <b>tra</b>in <b>a</b> <b>smal</b>ler, <b>chea</b>per, <b>fas</b>ter **student** | <b>Prom</b>pts <b>i</b>n JSONL <b>o</b>r <b>produ</b>ction <b>invoc</b>ation <b>lo</b>gs |
| **Reinforcement fine-tuning** | <b>Prom</b>pts + <b>rew</b>ard <b>funct</b>ions/<b>grad</b>ers (<b>co</b>de <b>o</b>r <b>a</b> <b>jud</b>ge <b>th</b>at <b>sco</b>res <b>outp</b>uts; <b>t</b>he <b>mod</b>el <b>lea</b>rns <b>t</b>o <b>maxi</b>mise <b>t</b>he <b>sco</b>re) | <b>Mod</b>el-<b>spec</b>ific |

**Dataset preparation steps:**
1. <b>Coll</b>ect <b>represe</b>ntative <b>exam</b>ples.
2. <b>Cle</b>an: <b>ded</b>upe, <b>rem</b>ove PII/<b>tox</b>ic <b>cont</b>ent, <b>f</b>ix <b>forma</b>tting.
3. <b>Vali</b>date <b>sch</b>ema (<b>ea</b>ch <b>li</b>ne <b>i</b>s <b>val</b>id JSON <b>wi</b>th <b>requ</b>ired <b>ke</b>ys).
4. <b>Resp</b>ect **token limits** <b>p</b>er <b>rec</b>ord <b>a</b>nd <b>rec</b>ord <b>cou</b>nts.
5. <b>Spl</b>it **training/validation** <b>fil</b>es.
6. <b>Sto</b>re <b>i</b>n S3 <b>wi</b>th KMS <b>encry</b>ption.
7. <b>Gra</b>nt <b>t</b>he <b>Bedr</b>ock <b>customi</b>zation **service role** <b>acc</b>ess (<b>a</b>n IAM <b>ro</b>le <b>Bedr</b>ock <b>assu</b>mes <b>t</b>o <b>re</b>ad <b>yo</b>ur S3 <b>da</b>ta).

**SageMaker AI alternatives:** <b>fi</b>ne-<b>tu</b>ne <b>op</b>en <b>mod</b>els <b>wi</b>th **JumpStart** (<b>p</b>re-<b>bui</b>lt <b>mod</b>el <b>cata</b>log <b>wi</b>th <b>o</b>ne-<b>cli</b>ck <b>fi</b>ne-<b>tun</b>ing) <b>o</b>r <b>cus</b>tom <b>trai</b>ning <b>scri</b>pts (<b>Hugg</b>ing <b>Fa</b>ce, <b>Param</b>eter-<b>Effic</b>ient <b>Fi</b>ne-<b>Tun</b>ing [PEFT]/<b>L</b>ow-<b>Ra</b>nk <b>Adapt</b>ation [LoRA], <b>whi</b>ch <b>tra</b>ins <b>on</b>ly <b>sma</b>ll <b>a</b>dd-<b>o</b>n <b>weig</b>hts <b>inst</b>ead <b>o</b>f <b>t</b>he <b>who</b>le <b>mod</b>el), **SageMaker HyperPod** <b>f</b>or <b>lar</b>ge-<b>sca</b>le <b>trai</b>ning; **Amazon Nova customization** <b>reci</b>pes.

**Exam traps:**
- "<b>Tea</b>ch <b>a</b> <b>mod</b>el <b>comp</b>any-<b>spec</b>ific <b>sty</b>le <b>f</b>or <b>supp</b>ort <b>repl</b>ies" → **fine-tuning with prompt/completion pairs**.
- "<b>Mod</b>el <b>doe</b>sn't <b>kn</b>ow <b>indu</b>stry <b>jar</b>gon; <b>lo</b>ts <b>o</b>f <b>unlab</b>eled <b>docum</b>ents" → **continued pre-training**.
- "<b>C</b>ut <b>co</b>st/<b>late</b>ncy <b>b</b>y <b>trai</b>ning <b>a</b> <b>smal</b>ler <b>mod</b>el <b>t</b>o <b>mim</b>ic <b>a</b> <b>lar</b>ge <b>o</b>ne" → **distillation**.

---

## Task 1.3: Validate data quality and manage bias

> **Why this task exists.** "<b>Garb</b>age <b>i</b>n, <b>garb</b>age <b>o</b>ut." <b>I</b>f <b>t</b>he <b>da</b>ta <b>h</b>as <b>hol</b>es, <b>dupli</b>cates, <b>wro</b>ng <b>lab</b>els <b>o</b>r <b>a</b>n <b>unf</b>air <b>sk</b>ew, <b>t</b>he <b>mod</b>el <b>wi</b>ll <b>lea</b>rn <b>tho</b>se <b>fla</b>ws <b>a</b>nd <b>repro</b>duce <b>th</b>em <b>a</b>t <b>sca</b>le. <b>Th</b>is <b>ta</b>sk <b>i</b>s <b>abo</b>ut <b>chec</b>king <b>a</b>nd <b>repai</b>ring <b>da</b>ta *<b>bef</b>ore* <b>trai</b>ning, <b>a</b>nd <b>mak</b>ing <b>su</b>re <b>i</b>t <b>repre</b>sents <b>ever</b>yone <b>fai</b>rly.

### Data quality validation (skill 1.3.1) `[also: DEA]`

**What it is.** <b>Da</b>ta <b>qual</b>ity <b>valid</b>ation <b>mea</b>ns <b>writ</b>ing <b>do</b>wn <b>wh</b>at "<b>go</b>od <b>da</b>ta" <b>loo</b>ks <b>li</b>ke (<b>rul</b>es <b>su</b>ch <b>a</b>s "<b>a</b>ge <b>i</b>s <b>nev</b>er <b>nu</b>ll", "<b>i</b>d <b>i</b>s <b>uni</b>que", "<b>amo</b>unt <b>i</b>s <b>betw</b>een 0 <b>a</b>nd 10,000") <b>a</b>nd <b>automat</b>ically <b>chec</b>king <b>eve</b>ry <b>data</b>set <b>agai</b>nst <b>tho</b>se <b>rul</b>es. <b>I</b>t <b>i</b>s <b>un</b>it <b>test</b>ing <b>f</b>or <b>da</b>ta.

**The tools:**
- **AWS Glue Data Quality**: <b>rul</b>es <b>a</b>re <b>writ</b>ten <b>i</b>n **DQDL** (<b>Da</b>ta <b>Qual</b>ity <b>Defin</b>ition <b>Lang</b>uage), <b>f</b>or <b>exam</b>ple:
  - `Completeness "age" > 0.95` (<b>a</b>t <b>lea</b>st 95% <b>o</b>f <b>ag</b>es <b>a</b>re <b>pres</b>ent)
  - `IsUnique "id"`
  - `ColumnValues "amount" between 0 and 10000`
  - `RowCount > 1000`
  - `ReferentialIntegrity` (<b>eve</b>ry <b>fore</b>ign <b>k</b>ey <b>exi</b>sts <b>i</b>n <b>t</b>he <b>par</b>ent <b>tab</b>le), <b>a</b>nd <b>fresh</b>ness <b>che</b>cks.
  - **Recommendations** <b>a</b>re <b>gener</b>ated <b>automat</b>ically <b>fr</b>om <b>da</b>ta <b>profi</b>ling (<b>i</b>t <b>loo</b>ks <b>a</b>t <b>yo</b>ur <b>da</b>ta <b>a</b>nd <b>sugg</b>ests <b>rul</b>es).
  - <b>Eval</b>uate <b>o</b>n <b>Da</b>ta <b>Cata</b>log <b>tab</b>les, <b>o</b>r **inside Glue ETL jobs** (<b>rou</b>te <b>b</b>ad <b>ro</b>ws <b>t</b>o <b>a</b> <b>quara</b>ntine, <b>o</b>r <b>fa</b>il <b>t</b>he <b>j</b>ob).
  - **Anomaly detection** <b>o</b>n <b>da</b>ta <b>stati</b>stics (<b>fla</b>gs <b>a</b> <b>sud</b>den <b>cha</b>nge <b>su</b>ch <b>a</b>s <b>a</b> <b>col</b>umn's <b>me</b>an <b>doub</b>ling).
  - <b>Resu</b>lts <b>g</b>o <b>t</b>o CloudWatch/EventBridge <b>s</b>o <b>y</b>ou <b>c</b>an <b>ala</b>rm <b>o</b>r <b>trig</b>ger <b>a</b> <b>resp</b>onse.
- **AWS Glue DataBrew**: **data profiling** (<b>stati</b>stics, <b>miss</b>ing <b>val</b>ues, <b>distrib</b>utions, <b>correl</b>ations) <b>a</b>nd **data quality rulesets** <b>valid</b>ated <b>i</b>n <b>prof</b>ile <b>jo</b>bs.
- **SageMaker Data Wrangler**: <b>t</b>he **Data Quality and Insights report** (<b>dupli</b>cates, <b>miss</b>ing <b>val</b>ues, <b>outl</b>iers, **target leakage**, <b>cla</b>ss <b>imbal</b>ance, <b>feat</b>ure <b>correl</b>ation) <b>a</b>nd <b>qui</b>ck <b>mod</b>el. *<b>Tar</b>get <b>leak</b>age* <b>mea</b>ns <b>a</b> <b>feat</b>ure <b>secr</b>etly <b>cont</b>ains <b>t</b>he <b>ans</b>wer (<b>e</b>.<b>g</b>., <b>a</b> `refund_issued` <b>col</b>umn <b>wh</b>en <b>predi</b>cting <b>fra</b>ud), <b>whi</b>ch <b>mak</b>es <b>trai</b>ning <b>lo</b>ok <b>perf</b>ect <b>a</b>nd <b>produ</b>ction <b>fa</b>il.
- **SageMaker Model Monitor baselines**: <b>da</b>ta <b>qual</b>ity <b>constr</b>aints/<b>stati</b>stics <b>lat</b>er <b>comp</b>ared <b>t</b>o <b>produ</b>ction <b>da</b>ta (<b>Dom</b>ain 4).
- **Deequ**: <b>op</b>en-<b>sou</b>rce <b>libr</b>ary (<b>fr</b>om <b>Ama</b>zon) <b>beh</b>ind <b>Gl</b>ue <b>Da</b>ta <b>Qual</b>ity, <b>usa</b>ble <b>i</b>n <b>Spa</b>rk <b>jo</b>bs.

**Exam traps:**
- "<b>St</b>op <b>t</b>he <b>pipe</b>line <b>wh</b>en > 5% <b>o</b>f <b>a</b> <b>col</b>umn <b>i</b>s <b>nu</b>ll" → **Glue Data Quality rule in the job**.
- "<b>Det</b>ect <b>tar</b>get <b>leak</b>age <b>bef</b>ore <b>trai</b>ning" → **Data Wrangler insights report**.

### Labeling and annotation (skill 1.3.2) `[also: AIF]`

**What it is.** *<b>Super</b>vised* <b>lear</b>ning <b>nee</b>ds <b>exam</b>ples <b>wi</b>th <b>t</b>he <b>corr</b>ect <b>ans</b>wer <b>atta</b>ched ("<b>th</b>is <b>pho</b>to = <b>c</b>at", "<b>th</b>is <b>sent</b>ence = <b>posi</b>tive"). <b>Tho</b>se <b>answ</b>ers <b>a</b>re **labels**, <b>a</b>nd <b>attac</b>hing <b>th</b>em <b>i</b>s **labeling** <b>o</b>r **annotation**. <b>Wh</b>en <b>y</b>ou <b>d</b>on't <b>alre</b>ady <b>ha</b>ve <b>lab</b>els, <b>peo</b>ple (<b>o</b>r <b>a</b> <b>mod</b>el <b>pl</b>us <b>peo</b>ple) <b>mu</b>st <b>cre</b>ate <b>th</b>em.

**Amazon SageMaker Ground Truth: a managed labeling service.**
- **Status:** <b>Gro</b>und <b>Tru</b>th, <b>A</b>2<b>I</b>, <b>Clar</b>ify, <b>Mod</b>el <b>Moni</b>tor, <b>Debu</b>gger <b>a</b>nd <b>Ro</b>le <b>Mana</b>ger <b>clo</b>sed <b>t</b>o <b>n</b>ew <b>custo</b>mers <b>o</b>n <b>Ju</b>ly 30, 2026 (<b>exis</b>ting <b>custo</b>mers <b>ke</b>ep <b>th</b>em). <b>Th</b>ey <b>c</b>an <b>sti</b>ll <b>app</b>ear <b>o</b>n <b>t</b>he <b>ex</b>am.
- **Built-in task types**: <b>ima</b>ge <b>classif</b>ication, <b>boun</b>ding <b>box</b>es (<b>dr</b>aw <b>recta</b>ngles <b>aro</b>und <b>obje</b>cts), <b>sema</b>ntic <b>segmen</b>tation (<b>lab</b>el <b>eve</b>ry <b>pix</b>el), <b>te</b>xt <b>classif</b>ication, **named entity recognition** (<b>t</b>ag <b>nam</b>es/<b>pla</b>ces <b>i</b>n <b>te</b>xt), <b>vid</b>eo <b>obj</b>ect <b>trac</b>king, 3D <b>poi</b>nt <b>clo</b>uds, <b>pl</b>us <b>cus</b>tom <b>templ</b>ates.
- **Workforces** (<b>w</b>ho <b>do</b>es <b>t</b>he <b>labe</b>ling): **Amazon Mechanical Turk** (<b>a</b> <b>pub</b>lic <b>cro</b>wd), **private workforce** (<b>yo</b>ur <b>o</b>wn <b>emplo</b>yees; <b>requ</b>ired <b>f</b>or <b>sensi</b>tive <b>da</b>ta), **vendor** <b>workf</b>orces (<b>fr</b>om AWS <b>Market</b>place).
- **Automated data labeling (active learning)**: <b>a</b> <b>mod</b>el <b>lea</b>rns <b>fr</b>om <b>t</b>he <b>hum</b>an <b>lab</b>els, <b>th</b>en <b>lab</b>els <b>ite</b>ms <b>i</b>t <b>i</b>s <b>confi</b>dent <b>abo</b>ut <b>o</b>n <b>i</b>ts <b>o</b>wn; <b>hum</b>ans <b>lab</b>el <b>on</b>ly <b>t</b>he <b>uncer</b>tain <b>re</b>st. <b>Th</b>is <b>low</b>ers <b>co</b>st.
- **Annotation consolidation**: <b>seve</b>ral <b>work</b>ers <b>lab</b>el <b>t</b>he <b>sa</b>me <b>it</b>em <b>a</b>nd <b>t</b>he <b>answ</b>ers <b>a</b>re <b>comb</b>ined (<b>e</b>.<b>g</b>., <b>b</b>y <b>majo</b>rity) <b>t</b>o <b>red</b>uce <b>indiv</b>idual <b>err</b>ors.
- <b>Out</b>put <b>i</b>s <b>a</b>n **augmented manifest** (<b>a</b> <b>li</b>st <b>o</b>f S3 <b>obje</b>cts <b>wi</b>th <b>the</b>ir <b>lab</b>els) <b>rea</b>dy <b>f</b>or <b>trai</b>ning.
- **Label verification/adjustment** <b>jo</b>bs <b>l</b>et <b>revie</b>wers <b>che</b>ck <b>a</b>nd <b>f</b>ix <b>lab</b>els.

**SageMaker Ground Truth Plus**: <b>ful</b>ly <b>mana</b>ged. AWS <b>supp</b>lies <b>t</b>he <b>exp</b>ert <b>workf</b>orce; <b>y</b>ou <b>sub</b>mit <b>da</b>ta <b>a</b>nd <b>requir</b>ements <b>a</b>nd <b>rece</b>ive <b>labe</b>led <b>da</b>ta. **Ended June 30, 2026**; <b>old</b>er <b>quest</b>ions <b>m</b>ay <b>sti</b>ll <b>ment</b>ion <b>i</b>t. <b>Tod</b>ay, <b>u</b>se <b>a</b> <b>ven</b>dor <b>workf</b>orce <b>fr</b>om AWS <b>Market</b>place.

**Human feedback for generative AI:**
- <b>Gro</b>und <b>Tru</b>th <b>f</b>or <b>prefe</b>rence <b>da</b>ta (<b>peo</b>ple <b>ra</b>nk <b>t</b>wo <b>mod</b>el <b>answ</b>ers) <b>us</b>ed <b>i</b>n <b>Reinfor</b>cement <b>Lear</b>ning <b>fr</b>om <b>Hum</b>an <b>Feed</b>back (RLHF).
- <b>Hum</b>an <b>evalu</b>ation <b>jo</b>bs (<b>Bedr</b>ock <b>mod</b>el <b>evalu</b>ation <b>wi</b>th <b>hum</b>an <b>work</b>ers).
- **Amazon Augmented AI (A2I)**: <b>hum</b>an <b>rev</b>iew <b>loo</b>ps <b>f</b>or <b>l</b>ow-<b>confi</b>dence <b>predic</b>tions, <b>s</b>o <b>a</b> <b>per</b>son <b>che</b>cks <b>on</b>ly <b>t</b>he <b>cas</b>es <b>t</b>he <b>mod</b>el <b>i</b>s <b>uns</b>ure <b>abo</b>ut.

**How to choose:** <b>low</b>est <b>co</b>st <b>a</b>t <b>sca</b>le → <b>Gro</b>und <b>Tru</b>th <b>wi</b>th <b>autom</b>ated <b>labe</b>ling; <b>sensi</b>tive <b>da</b>ta → <b>priv</b>ate <b>workf</b>orce; <b>n</b>o <b>des</b>ire <b>t</b>o <b>man</b>age <b>labe</b>lers → <b>Gro</b>und <b>Tru</b>th <b>Pl</b>us. (<b>Pl</b>us <b>end</b>ed <b>Ju</b>ne 2026)

**Exam traps:**
- "<b>Lab</b>el 100,000 <b>ima</b>ges <b>a</b>t <b>low</b>est <b>co</b>st" → **Ground Truth with automated labeling**.
- "<b>Sensi</b>tive <b>medi</b>cal <b>ima</b>ges <b>mu</b>st <b>b</b>e <b>labe</b>led <b>on</b>ly <b>b</b>y <b>o</b>ur <b>sta</b>ff" → **private workforce**.
- "<b>D</b>on't <b>wa</b>nt <b>t</b>o <b>man</b>age <b>labe</b>lers <b>a</b>t <b>a</b>ll" → **Ground Truth Plus**. (<b>serv</b>ice <b>end</b>ed <b>Ju</b>ne 2026; <b>n</b>ow <b>a</b> <b>ven</b>dor <b>workf</b>orce)

### Identifying and mitigating bias (skills 1.3.3, 1.3.4) `[also: AIF]`

**What bias in data means.** <b>A</b> <b>mod</b>el <b>trai</b>ned <b>o</b>n <b>unrepres</b>entative <b>da</b>ta <b>giv</b>es <b>wor</b>se <b>o</b>r <b>unf</b>air <b>resu</b>lts <b>f</b>or <b>gro</b>ups <b>th</b>at <b>we</b>re <b>und</b>er-<b>repres</b>ented <b>o</b>r <b>trea</b>ted <b>unequ</b>ally <b>i</b>n <b>t</b>he <b>da</b>ta. <b>Exam</b>ple: <b>a</b> <b>hir</b>ing <b>data</b>set <b>whe</b>re <b>pa</b>st <b>mana</b>gers <b>hir</b>ed <b>mos</b>tly <b>m</b>en <b>teac</b>hes <b>a</b> <b>mod</b>el <b>t</b>o <b>pre</b>fer <b>m</b>en.

**Key words:**
- **Facet**: <b>t</b>he <b>sensi</b>tive <b>attri</b>bute <b>y</b>ou <b>a</b>re <b>chec</b>king (<b>gen</b>der, <b>a</b>ge <b>ba</b>nd, <b>reg</b>ion).
- **Label**: <b>t</b>he <b>outc</b>ome <b>bei</b>ng <b>predi</b>cted (<b>lo</b>an <b>appr</b>oved = <b>posi</b>tive).

**Amazon SageMaker Clarify: pre-training bias metrics.** <b>The</b>se <b>lo</b>ok <b>a</b>t <b>t</b>he **dataset before training**, <b>s</b>o <b>n</b>o <b>mod</b>el <b>i</b>s <b>nee</b>ded. <b>Clar</b>ify <b>ru</b>ns <b>a</b>s <b>a</b> **processing job** (<b>o</b>r <b>ins</b>ide <b>Da</b>ta <b>Wran</b>gler/<b>Pipel</b>ines), <b>a</b>nd <b>repo</b>rts <b>i</b>n <b>Stu</b>dio.
- **Class Imbalance (CI)**: <b>i</b>s <b>o</b>ne <b>fac</b>et <b>gro</b>up <b>und</b>er-<b>repres</b>ented? (<b>Exam</b>ple: 90 <b>m</b>en <b>a</b>nd 10 <b>wom</b>en <b>giv</b>es <b>a</b> <b>b</b>ig <b>imbal</b>ance.)
- **Difference in Proportions of Labels (DPL)**: <b>d</b>o <b>gro</b>ups <b>rece</b>ive <b>posi</b>tive <b>lab</b>els <b>a</b>t <b>diffe</b>rent <b>rat</b>es? (<b>Exam</b>ple: 60% <b>o</b>f <b>m</b>en <b>appr</b>oved <b>v</b>s 30% <b>o</b>f <b>wom</b>en → <b>a</b> DPL <b>o</b>f 0.30.)
- **Kullback-Leibler divergence (KL)**, **Jensen-Shannon (JS)**, **Lp-norm (LP)**, **Total Variation Distance (TVD)**, **Kolmogorov-Smirnov (KS)**: <b>statis</b>tical <b>meas</b>ures <b>o</b>f <b>h</b>ow <b>diffe</b>rent <b>t</b>he <b>lab</b>el <b>distrib</b>utions <b>a</b>re <b>betw</b>een <b>gro</b>ups.
- **Conditional Demographic Disparity (CDD)**: <b>dispa</b>rity <b>whi</b>le <b>contro</b>lling <b>f</b>or <b>a</b> <b>grou</b>ping <b>vari</b>able (<b>e</b>.<b>g</b>., <b>aft</b>er <b>accou</b>nting <b>f</b>or <b>t</b>he <b>depar</b>tment <b>appl</b>ied <b>t</b>o).
- <b>Po</b>st-<b>trai</b>ning <b>bi</b>as <b>metr</b>ics, <b>whi</b>ch <b>ne</b>ed <b>a</b> <b>trai</b>ned <b>mod</b>el, <b>su</b>ch <b>a</b>s **Difference in Positive Proportions in Predicted Labels (DPPL)**, **disparate impact (DI)**, <b>a</b>nd <b>diffe</b>rence <b>i</b>n <b>rec</b>all/<b>preci</b>sion/<b>accu</b>racy, <b>pl</b>us **explainability** <b>wi</b>th [SHapley <b>Addi</b>tive exPlanations (SHAP)](00-ml-basics.md#shap), <b>a</b>re <b>cove</b>red <b>i</b>n <b>Doma</b>ins 2 <b>a</b>nd 4.

**Mitigation techniques (what you do about it):**
- <b>Coll</b>ect <b>mo</b>re <b>represe</b>ntative <b>da</b>ta.
- **Stratified dataset splitting**: <b>ke</b>ep <b>t</b>he <b>gro</b>up/<b>lab</b>el <b>propor</b>tions <b>t</b>he <b>sa</b>me <b>i</b>n <b>tra</b>in/<b>valid</b>ation/<b>te</b>st, <b>s</b>o <b>a</b> <b>ra</b>re <b>gro</b>up <b>i</b>sn't <b>abs</b>ent <b>fr</b>om <b>valid</b>ation.
- **Shuffling**: <b>rando</b>mize <b>r</b>ow <b>ord</b>er <b>s</b>o <b>ord</b>er <b>effe</b>cts <b>d</b>on't <b>bi</b>as <b>trai</b>ning (<b>e</b>.<b>g</b>., <b>da</b>ta <b>sor</b>ted <b>b</b>y <b>da</b>te <b>o</b>r <b>cla</b>ss).
- **Augmentation** <b>o</b>f <b>und</b>er-<b>repres</b>ented <b>gro</b>ups (<b>cre</b>ate <b>mo</b>re <b>exam</b>ples).
- **Resampling/reweighting**.
- <b>Rem</b>ove <b>pro</b>xy <b>feat</b>ures <b>caref</b>ully (<b>z</b>ip <b>co</b>de <b>c</b>an <b>a</b>ct <b>a</b>s <b>a</b> <b>pro</b>xy <b>f</b>or <b>ra</b>ce).
- <b>Bala</b>nced <b>labe</b>ling <b>instru</b>ctions.

**Multimodal bias (skill 1.3.4).** <b>Meas</b>ure <b>represe</b>ntation <b>separ</b>ately <b>p</b>er <b>da</b>ta <b>ty</b>pe:
- **Numeric** <b>fac</b>ets (<b>a</b>ge <b>bi</b>ns).
- **Text** (<b>demogr</b>aphic <b>ter</b>ms, <b>lang</b>uage/<b>dial</b>ect <b>cove</b>rage, <b>senti</b>ment <b>b</b>y <b>gro</b>up; <b>Compr</b>ehend <b>c</b>an <b>t</b>ag <b>the</b>se).
- **Images** (<b>sk</b>in <b>to</b>ne, <b>gen</b>der, <b>ligh</b>ting, <b>ang</b>les: <b>u</b>se <b>Rekogn</b>ition <b>lab</b>els/<b>attri</b>butes <b>t</b>o <b>prof</b>ile, <b>th</b>en <b>rebal</b>ance <b>o</b>r <b>augm</b>ent).
- <b>Eval</b>uate <b>mod</b>el <b>perfor</b>mance <b>p</b>er <b>gro</b>up. <b>Bedr</b>ock <b>mod</b>el <b>evalu</b>ation <b>incl</b>udes <b>bi</b>as/<b>robus</b>tness <b>data</b>sets <b>f</b>or FMs.

**Exam traps:**
- "<b>Che</b>ck <b>i</b>f <b>lo</b>an <b>appr</b>oval <b>lab</b>els <b>dif</b>fer <b>b</b>y <b>gen</b>der <b>bef</b>ore <b>trai</b>ning" → **Clarify pre-training bias (DPL)**.
- "<b>Data</b>set <b>sor</b>ted <b>b</b>y <b>cla</b>ss <b>cau</b>ses <b>po</b>or <b>valid</b>ation" → **shuffle**.
- "<b>Valid</b>ation <b>s</b>et <b>lac</b>ks <b>ra</b>re <b>cla</b>ss" → **stratified split**.

### Class imbalance (skill 1.3.5)

**What it is.** <b>Cla</b>ss <b>imbal</b>ance <b>mea</b>ns <b>o</b>ne <b>outc</b>ome <b>i</b>s <b>f</b>ar <b>rar</b>er <b>th</b>an <b>anot</b>her (<b>fra</b>ud 0.5% <b>o</b>f <b>transa</b>ctions, <b>defe</b>cts 1 <b>i</b>n 1,000). <b>A</b> <b>mod</b>el <b>c</b>an <b>sco</b>re 99.5% **accuracy** <b>b</b>y <b>alw</b>ays <b>predi</b>cting "<b>n</b>ot <b>fra</b>ud" <b>a</b>nd <b>b</b>e <b>compl</b>etely <b>usel</b>ess, <b>beca</b>use <b>i</b>t <b>nev</b>er <b>catc</b>hes <b>a</b> <b>sin</b>gle <b>fra</b>ud. <b>S</b>o <b>wi</b>th <b>imbal</b>ance <b>y</b>ou <b>mu</b>st (<b>a</b>) <b>rebal</b>ance <b>t</b>he <b>trai</b>ning <b>sig</b>nal <b>a</b>nd (<b>b</b>) <b>jud</b>ge <b>t</b>he <b>mod</b>el <b>wi</b>th <b>metr</b>ics <b>th</b>at <b>lo</b>ok <b>a</b>t <b>t</b>he <b>ra</b>re <b>cla</b>ss.

**Why accuracy lies (worked example).** 1,000 <b>transa</b>ctions, 5 <b>fra</b>ud. <b>A</b> <b>mod</b>el <b>th</b>at <b>sa</b>ys "<b>n</b>ot <b>fra</b>ud" <b>eve</b>ry <b>ti</b>me <b>i</b>s <b>rig</b>ht 995 <b>tim</b>es = 99.5% <b>accu</b>rate, <b>b</b>ut <b>i</b>ts **recall** (<b>sha</b>re <b>o</b>f <b>re</b>al <b>fra</b>ud <b>cau</b>ght) <b>i</b>s 0/5 = 0%. **Precision** (<b>o</b>f <b>tho</b>se <b>flag</b>ged, <b>h</b>ow <b>ma</b>ny <b>we</b>re <b>tru</b>ly <b>fra</b>ud), **recall** <b>a</b>nd **F1** (<b>the</b>ir <b>bala</b>nce) <b>exp</b>ose <b>th</b>is; **PR-AUC** (<b>ar</b>ea <b>und</b>er <b>t</b>he <b>preci</b>sion-<b>rec</b>all <b>cur</b>ve) <b>summa</b>rises <b>i</b>t <b>acr</b>oss <b>thres</b>holds.

**Techniques by data type:**

| <b>Da</b>ta <b>ty</b>pe | <b>Techn</b>iques |
|---|---|
| **Numeric/tabular** | **Oversampling** (<b>ran</b>dom <b>dupli</b>cates, <b>o</b>r **Synthetic Minority Over-sampling Technique (SMOTE)**/ADASYN, <b>whi</b>ch <b>cre</b>ate <b>n</b>ew <b>synth</b>etic <b>mino</b>rity <b>poi</b>nts <b>b</b>y <b>interpo</b>lating <b>betw</b>een <b>neighb</b>ouring <b>re</b>al <b>on</b>es), **undersampling** <b>majo</b>rity (<b>thr</b>ow <b>aw</b>ay <b>majo</b>rity <b>ro</b>ws), **class weights** (<b>ma</b>ke <b>mist</b>akes <b>o</b>n <b>t</b>he <b>ra</b>re <b>cla</b>ss <b>co</b>st <b>mo</b>re, <b>e</b>.<b>g</b>., XGBoost `scale_pos_weight`), <b>thres</b>hold <b>tun</b>ing (<b>low</b>er <b>t</b>he <b>sco</b>re <b>nee</b>ded <b>t</b>o <b>ca</b>ll "<b>posi</b>tive"), [<b>ense</b>mble](00-ml-basics.md#ensembles) <b>meth</b>ods |
| **Text** | <b>Augmen</b>tation (<b>ba</b>ck-<b>transl</b>ation, <b>parap</b>hrase, <b>syno</b>nym <b>replac</b>ement, LLM-<b>gener</b>ated <b>synth</b>etic <b>exam</b>ples), <b>oversa</b>mpling, <b>weig</b>hted <b>lo</b>ss |
| **Images** | <b>Augmen</b>tation (<b>fl</b>ip, <b>rot</b>ate, <b>cr</b>op, <b>col</b>or <b>jit</b>ter, <b>noi</b>se), <b>synth</b>etic <b>ima</b>ges, <b>oversa</b>mpling, <b>weig</b>hted <b>lo</b>ss, <b>foc</b>al <b>lo</b>ss (<b>a</b> <b>lo</b>ss <b>th</b>at <b>do</b>wn-<b>weig</b>hts <b>ea</b>sy <b>exam</b>ples <b>s</b>o <b>t</b>he <b>mod</b>el <b>focu</b>ses <b>o</b>n <b>ha</b>rd, <b>ra</b>re <b>on</b>es) |
| **Evaluation** | <b>U</b>se **precision, recall, F1, PR-AUC**, <b>p</b>er-<b>cla</b>ss <b>metr</b>ics, <b>n</b>ot <b>accu</b>racy |

**Exam traps:**
- "<b>Fra</b>ud <b>i</b>s 0.5% <b>o</b>f <b>da</b>ta; <b>mod</b>el <b>pred</b>icts <b>a</b>ll <b>n</b>on-<b>fra</b>ud" → **SMOTE/oversample + class weights + recall/F1/PR-AUC**.
- "XGBoost <b>wi</b>th <b>imbal</b>anced <b>bin</b>ary <b>lab</b>els" → **`scale_pos_weight`**.

### Validating AI training data integrity (skill 1.3.6) 🆕 `[also: AIP]`

**What it is.** <b>F</b>or <b>gener</b>ative AI <b>fi</b>ne-<b>tun</b>ing, <b>t</b>he <b>data</b>set <b>i</b>s *<b>pai</b>rs <b>o</b>f <b>pro</b>mpt <b>a</b>nd <b>resp</b>onse*. <b>I</b>f <b>a</b> <b>pa</b>ir <b>i</b>s <b>malfo</b>rmed, <b>wro</b>ng, <b>tox</b>ic <b>o</b>r <b>lea</b>ks <b>priv</b>ate <b>da</b>ta, <b>t</b>he <b>tun</b>ed <b>mod</b>el <b>inhe</b>rits <b>t</b>he <b>prob</b>lem. <b>Integ</b>rity <b>valid</b>ation <b>i</b>s <b>qual</b>ity <b>cont</b>rol <b>f</b>or <b>tho</b>se <b>pai</b>rs.

**Prompt-response pair validation:**
- <b>Sch</b>ema <b>che</b>cks (<b>val</b>id JSONL, <b>requ</b>ired <b>ke</b>ys, <b>rol</b>es <b>alter</b>nate <b>corre</b>ctly: <b>us</b>er, <b>assis</b>tant, <b>us</b>er, <b>assis</b>tant).
- <b>Len</b>gth/<b>tok</b>en <b>lim</b>its.
- **No empty or truncated responses**.
- <b>Consis</b>tency (<b>t</b>he <b>resp</b>onse <b>actu</b>ally <b>answ</b>ers <b>t</b>he <b>pro</b>mpt).
- <b>Dedupli</b>cation (<b>exa</b>ct <b>a</b>nd <b>ne</b>ar-<b>dupli</b>cate).
- <b>Lab</b>el/<b>for</b>mat <b>consis</b>tency.
- <b>N</b>o <b>leak</b>age <b>o</b>f <b>evalu</b>ation <b>prom</b>pts <b>in</b>to <b>trai</b>ning (<b>t</b>he <b>mod</b>el <b>mu</b>st <b>n</b>ot <b>s</b>ee <b>t</b>he <b>te</b>st).
- <b>Corr</b>ect <b>lang</b>uage.

**Content safety screening:**
- <b>Det</b>ect <b>tox</b>ic, <b>hate</b>ful, <b>sex</b>ual, <b>viol</b>ent <b>cont</b>ent: <b>Compr</b>ehend <b>toxi</b>city <b>detec</b>tion, **Bedrock Guardrails `ApplyGuardrail`** <b>r</b>un <b>ov</b>er <b>ea</b>ch <b>rec</b>ord, <b>Rekogn</b>ition <b>cont</b>ent <b>moder</b>ation <b>f</b>or <b>ima</b>ges.
- <b>Rem</b>ove **PII/PHI** (<b>Compr</b>ehend, <b>Mac</b>ie).
- <b>Rem</b>ove <b>copyri</b>ghted/<b>lice</b>nsed-<b>restr</b>icted <b>mate</b>rial.
- <b>Che</b>ck <b>f</b>or **data poisoning**: <b>a</b>n <b>atta</b>cker <b>sli</b>ps <b>malic</b>ious <b>o</b>r <b>inje</b>cted <b>exam</b>ples (<b>e</b>.<b>g</b>., <b>back</b>door <b>trig</b>ger <b>phra</b>ses) <b>in</b>to <b>t</b>he <b>trai</b>ning <b>s</b>et <b>s</b>o <b>t</b>he <b>mod</b>el <b>misbe</b>haves <b>lat</b>er.

**Quality scoring:** **[LLM-as-a-judge](00-ml-basics.md#nlp-and-generation-metrics)** (<b>anot</b>her <b>mod</b>el <b>rat</b>es <b>ea</b>ch <b>exam</b>ple), <b>hum</b>an <b>sp</b>ot <b>che</b>cks (<b>Gro</b>und <b>Tru</b>th), <b>autom</b>ated <b>rul</b>es <b>i</b>n <b>Gl</b>ue <b>Da</b>ta <b>Qual</b>ity/<b>Lam</b>bda.

**Provenance** (<b>kn</b>ow <b>whe</b>re <b>ea</b>ch <b>rec</b>ord <b>ca</b>me <b>fr</b>om): <b>tra</b>ck <b>data</b>set <b>vers</b>ions <b>a</b>nd <b>sour</b>ces (S3 <b>versi</b>oning, <b>line</b>age <b>i</b>n SageMaker/MLflow).

**Exam traps:**
- "<b>Ens</b>ure <b>t</b>he <b>fi</b>ne-<b>tun</b>ing <b>data</b>set <b>h</b>as <b>n</b>o <b>tox</b>ic <b>o</b>r PII <b>cont</b>ent" → **Guardrails/Comprehend screening + PII redaction**.
- "<b>Ma</b>ny <b>trai</b>ning <b>reco</b>rds <b>a</b>re <b>malfo</b>rmed" → **schema validation** <b>bef</b>ore <b>t</b>he <b>j</b>ob.

### Cleaning data (skill 1.3.7) 🆕

**What it is.** <b>Re</b>al <b>da</b>ta <b>i</b>s <b>mes</b>sy: <b>extr</b>eme <b>val</b>ues, <b>bla</b>nks, <b>dupli</b>cates, <b>incons</b>istent <b>spell</b>ings. <b>Clea</b>ning <b>fix</b>es <b>o</b>r <b>remo</b>ves <b>the</b>se <b>s</b>o <b>t</b>he <b>mod</b>el <b>lea</b>rns <b>re</b>al <b>patt</b>erns <b>inst</b>ead <b>o</b>f <b>noi</b>se.

**Outliers** (<b>val</b>ues <b>f</b>ar <b>fr</b>om <b>t</b>he <b>re</b>st). <b>Det</b>ect <b>wi</b>th:
- **z-score**: <b>h</b>ow <b>ma</b>ny <b>stan</b>dard <b>devia</b>tions <b>fr</b>om <b>t</b>he <b>me</b>an; |<b>z</b>| > 3 <b>i</b>s <b>a</b> <b>com</b>mon <b>c</b>ut-<b>o</b>ff.
- **IQR rule**: <b>bel</b>ow Q1 − 1.5×IQR <b>o</b>r <b>abo</b>ve Q3 + 1.5×IQR (Q1/Q3 = 25th/75th <b>percen</b>tiles, IQR = Q3 − Q1).
- **Random Cut Forest**: SageMaker's <b>bui</b>lt-<b>i</b>n <b>anom</b>aly <b>detec</b>tion <b>algor</b>ithm.
- <b>Visuali</b>zations (<b>b</b>ox <b>plo</b>ts).

<b>Tre</b>at <b>b</b>y <b>capp</b>ing/<b>winsor</b>izing (<b>cl</b>ip <b>t</b>o <b>a</b> <b>lim</b>it), <b>l</b>og <b>trans</b>form, <b>remo</b>val (<b>i</b>f <b>th</b>ey <b>a</b>re <b>err</b>ors), <b>o</b>r **keep** (<b>i</b>f <b>th</b>ey <b>a</b>re <b>re</b>al <b>ra</b>re <b>eve</b>nts, <b>e</b>.<b>g</b>., <b>fra</b>ud; <b>remo</b>ving <b>th</b>em <b>wou</b>ld <b>del</b>ete <b>exac</b>tly <b>wh</b>at <b>y</b>ou <b>wa</b>nt <b>t</b>o <b>det</b>ect).

**Missing data imputation** (<b>fill</b>ing <b>ga</b>ps):
- <b>Dr</b>op <b>ro</b>ws/<b>colu</b>mns (<b>i</b>f <b>f</b>ew <b>o</b>r <b>usel</b>ess).
- **Mean/median** <b>f</b>or <b>numb</b>ers (<b>med</b>ian <b>f</b>or <b>ske</b>wed <b>da</b>ta, <b>sin</b>ce <b>a</b> <b>f</b>ew <b>hu</b>ge <b>val</b>ues <b>dr</b>ag <b>t</b>he <b>me</b>an).
- **Mode** (<b>mo</b>st <b>com</b>mon) <b>f</b>or <b>categ</b>ories.
- <b>A</b> <b>cons</b>tant <b>pl</b>us <b>a</b> <b>miss</b>ing-<b>indic</b>ator <b>col</b>umn (<b>le</b>ts <b>t</b>he <b>mod</b>el <b>lea</b>rn <b>th</b>at "<b>miss</b>ing" <b>its</b>elf <b>i</b>s <b>inform</b>ative).
- **k-NN** <b>o</b>r <b>mod</b>el-<b>bas</b>ed <b>imput</b>ation (<b>gue</b>ss <b>fr</b>om <b>simi</b>lar <b>ro</b>ws).
- <b>Forw</b>ard/<b>back</b>ward <b>fi</b>ll <b>f</b>or <b>ti</b>me <b>ser</b>ies (<b>car</b>ry <b>t</b>he <b>la</b>st <b>kno</b>wn <b>val</b>ue).

**Deduplication:**
- <b>Exa</b>ct <b>dupli</b>cates (<b>ha</b>sh <b>ro</b>ws).
- <b>Fuz</b>zy <b>matc</b>hing (**Glue FindMatches** ML <b>trans</b>form, DataBrew), <b>e</b>.<b>g</b>., "<b>J</b>on <b>Smi</b>th, 12 <b>Ma</b>in <b>S</b>t" <b>v</b>s "<b>Jo</b>hn <b>Smi</b>th, 12 <b>Ma</b>in <b>Str</b>eet".
- <b>Ne</b>ar-<b>dupli</b>cate <b>te</b>xt (MinHash/<b>embed</b>dings <b>simil</b>arity).
- <b>Ded</b>upe **before** <b>split</b>ting <b>in</b>to <b>tra</b>in/<b>te</b>st, <b>other</b>wise <b>t</b>he <b>sa</b>me <b>rec</b>ord <b>c</b>an <b>la</b>nd <b>i</b>n <b>bo</b>th <b>a</b>nd <b>t</b>he <b>te</b>st <b>sco</b>re <b>i</b>s <b>infl</b>ated (<b>tra</b>in/<b>te</b>st <b>contami</b>nation).

**Other fixes:** <b>f</b>ix <b>typ</b>es/<b>uni</b>ts/<b>form</b>ats, <b>standa</b>rdize <b>categ</b>ories ("NY" <b>v</b>s "<b>N</b>ew <b>Yo</b>rk"), <b>rem</b>ove <b>corr</b>upt <b>fil</b>es/<b>ima</b>ges, <b>corr</b>ect <b>lab</b>el <b>noi</b>se.

**Tools:** DataBrew, <b>Da</b>ta <b>Wran</b>gler, <b>Gl</b>ue (FindMatches, <b>trans</b>forms), <b>Proce</b>ssing <b>jo</b>bs (<b>pan</b>das/<b>Spa</b>rk), <b>Gl</b>ue <b>Da</b>ta <b>Qual</b>ity <b>t</b>o <b>ver</b>ify <b>t</b>he <b>res</b>ult.

**Exam traps:**
- "<b>Dupli</b>cate <b>cust</b>omer <b>reco</b>rds <b>wi</b>th <b>slig</b>htly <b>diffe</b>rent <b>spell</b>ings" → **Glue FindMatches**.
- "<b>Ske</b>wed <b>nume</b>ric <b>feat</b>ure <b>wi</b>th <b>miss</b>ing <b>val</b>ues" → **median imputation**.

---

## Gotchas and exam traps

- **File mode** <b>downl</b>oads <b>every</b>thing <b>fir</b>st; **Pipe/FastFile** <b>str</b>eam; **FSx for Lustre** <b>fast</b>est <b>repe</b>ated <b>rea</b>ds.
- <b>F</b>it <b>scal</b>ers/<b>enco</b>ders <b>o</b>n **training data only**; <b>avo</b>id **leakage**; <b>jo</b>in <b>feat</b>ures **point-in-time**.
- <b>Tr</b>ee <b>mod</b>els <b>d</b>on't <b>ne</b>ed <b>scal</b>ing; <b>k</b>-<b>mea</b>ns/<b>k</b>-NN/<b>neu</b>ral <b>ne</b>ts <b>d</b>o.
- **Accuracy** <b>i</b>s <b>misle</b>ading <b>wi</b>th <b>imbal</b>ance → <b>preci</b>sion/<b>rec</b>all/F1/PR-AUC.
- <b>Feat</b>ure <b>Sto</b>re: **online** = <b>lat</b>est <b>val</b>ues, <b>m</b>s; **offline** = <b>hist</b>ory <b>i</b>n S3 <b>f</b>or <b>trai</b>ning.
- <b>Vec</b>tor <b>ind</b>ex **dimension** <b>mu</b>st <b>equ</b>al <b>t</b>he <b>embed</b>ding <b>mod</b>el's <b>out</b>put; <b>chan</b>ging <b>embed</b>ding <b>mod</b>els <b>mea</b>ns <b>r</b>e-<b>embed</b>ding.
- **JSONL** <b>f</b>or <b>Bedr</b>ock <b>customi</b>zation; <b>fi</b>ne-<b>tun</b>ing = <b>labe</b>led <b>pai</b>rs; <b>conti</b>nued <b>p</b>re-<b>trai</b>ning = <b>unlab</b>eled <b>te</b>xt; <b>distil</b>lation = <b>teac</b>her → <b>stud</b>ent.
- **Macie** <b>fin</b>ds PII <b>i</b>n S3; **Comprehend** <b>reda</b>cts PII <b>i</b>n <b>te</b>xt; **Glue** <b>sensi</b>tive <b>da</b>ta <b>detec</b>tion <b>i</b>n ETL.
- **Clarify** <b>p</b>re-<b>trai</b>ning <b>bi</b>as (CI, DPL) <b>us</b>es <b>t</b>he <b>data</b>set, <b>n</b>o <b>mod</b>el <b>nee</b>ded.
- **Ground Truth** <b>autom</b>ated <b>labe</b>ling = <b>act</b>ive <b>lear</b>ning; **private workforce** <b>f</b>or <b>sensi</b>tive <b>da</b>ta; **Plus** = AWS-<b>mana</b>ged <b>workf</b>orce. (<b>end</b>ed <b>Ju</b>ne 2026)
- <b>Ded</b>upe <b>bef</b>ore <b>split</b>ting.

## Quick-recall summary

- **Collect/store**: S3 (+ <b>inp</b>ut <b>mod</b>es <b>Fi</b>le/<b>Pi</b>pe/FastFile, FSx <b>f</b>or <b>Lus</b>tre, EFS), RDS/DynamoDB/OpenSearch <b>extr</b>acts, <b>stor</b>age <b>b</b>y <b>co</b>st/<b>perfor</b>mance/<b>compl</b>iance, <b>stre</b>ams (<b>Kine</b>sis <b>Da</b>ta <b>Stre</b>ams [KDS], <b>Fire</b>hose, <b>Fli</b>nk, MSK, <b>Kine</b>sis <b>Vid</b>eo <b>Stre</b>ams [KVS]), <b>form</b>ats (<b>Parq</b>uet, JSONL, CSV, RecordIO), <b>mer</b>ges (<b>Gl</b>ue, <b>Spa</b>rk, <b>Da</b>ta <b>Wran</b>gler), <b>vec</b>tor <b>sto</b>res (OpenSearch, <b>pgve</b>ctor, S3 <b>Vect</b>ors, MemoryDB), <b>multi</b>modal <b>inges</b>tion (<b>Text</b>ract, <b>Trans</b>cribe, <b>Rekogn</b>ition, <b>Bedr</b>ock <b>Da</b>ta <b>Autom</b>ation [BDA], HealthLake), <b>Feat</b>ure <b>Sto</b>re.
- **Transform**: <b>Gl</b>ue, DataBrew, EMR <b>Spa</b>rk, <b>Da</b>ta <b>Wran</b>gler, <b>Proce</b>ssing <b>jo</b>bs, <b>Lam</b>bda/<b>Fli</b>nk <b>f</b>or <b>stre</b>ams, <b>feat</b>ure <b>engine</b>ering <b>techn</b>iques, <b>embed</b>dings, <b>tokeni</b>zation/<b>augmen</b>tation, RAG <b>chun</b>king + <b>meta</b>data, PII <b>mask</b>ing <b>too</b>ls, FM <b>customi</b>zation <b>data</b>sets.
- **Validate**: <b>Gl</b>ue <b>Da</b>ta <b>Qual</b>ity (DQDL), DataBrew <b>profi</b>ling, <b>Da</b>ta <b>Wran</b>gler <b>insi</b>ghts, <b>Gro</b>und <b>Tru</b>th <b>labe</b>ling, <b>Clar</b>ify <b>bi</b>as <b>metr</b>ics + <b>mitig</b>ation, <b>imbal</b>ance <b>techn</b>iques, <b>trai</b>ning <b>da</b>ta <b>integ</b>rity <b>a</b>nd <b>saf</b>ety <b>scree</b>ning, <b>clea</b>ning (<b>outl</b>iers, <b>imput</b>ation, <b>ded</b>up).
