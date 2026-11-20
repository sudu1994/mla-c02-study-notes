# Domain 1: Data Preparation for ML and AI (28%)

> 🔰 <b>N</b>ew <b>t</b>o <b>a</b> <b>te</b>rm? <b>Conc</b>epts <b>li</b>nk <b>t</b>o <b>pla</b>in-<b>Engl</b>ish <b>explan</b>ations <b>i</b>n [<b>t</b>he <b>bas</b>ics <b>pa</b>ge](00-ml-basics.md) <b>o</b>n <b>fir</b>st <b>ment</b>ion, <b>a</b>nd <b>eve</b>ry <b>abbrev</b>iation <b>i</b>s <b>spel</b>led <b>o</b>ut <b>o</b>n <b>fir</b>st <b>u</b>se <b>a</b>nd <b>lis</b>ted <b>i</b>n <b>t</b>he [<b>glos</b>sary](00-abbreviations-glossary.md).

> **About 14 of the 50 scored questions. The biggest domain.**
>
> <b>Tes</b>ts <b>whet</b>her <b>y</b>ou <b>c</b>an <b>coll</b>ect <b>a</b>nd <b>sto</b>re <b>da</b>ta (<b>inclu</b>ding <b>stre</b>ams, [<b>multi</b>modal](00-ml-basics.md#foundation-model-and-llm) <b>da</b>ta <b>a</b>nd <b>vec</b>tor <b>sto</b>res), <b>trans</b>form <b>a</b>nd <b>engi</b>neer [<b>feat</b>ures](00-ml-basics.md#features-labels-and-examples) (<b>inclu</b>ding [<b>embed</b>dings](00-ml-basics.md#embeddings-and-vector-databases), <b>te</b>xt <b>p</b>re-<b>proce</b>ssing, [<b>Retri</b>eval-<b>Augme</b>nted <b>Gener</b>ation [RAG]](00-ml-basics.md#rag) <b>docu</b>ment <b>pr</b>ep, <b>Perso</b>nally <b>Identi</b>fiable <b>Inform</b>ation [PII] <b>hand</b>ling, [<b>fi</b>ne-<b>tun</b>ing](00-ml-basics.md#model-customization-options) <b>data</b>sets), <b>a</b>nd <b>vali</b>date <b>qual</b>ity <b>a</b>nd <b>man</b>age [<b>bi</b>as](00-ml-basics.md#bias-in-data).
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
- **1.1.1** <b>Extr</b>act <b>da</b>ta <b>fr</b>om <b>sour</b>ces (<b>Sim</b>ple <b>Stor</b>age <b>Serv</b>ice [S3], <b>Elas</b>tic <b>Blo</b>ck <b>Sto</b>re [EBS], <b>Elas</b>tic <b>Fi</b>le <b>Sys</b>tem [EFS], <b>Relat</b>ional <b>Data</b>base <b>Serv</b>ice [RDS], <b>Dyna</b>moDB, <b>OpenS</b>earch).
- **1.1.2** <b>Cho</b>ose <b>a</b>nd <b>confi</b>gure <b>stor</b>age <b>b</b>y <b>co</b>st, <b>perfor</b>mance, <b>da</b>ta <b>struc</b>ture <b>a</b>nd <b>compl</b>iance.
- **1.1.3** <b>Troubl</b>eshoot <b>inges</b>tion/<b>stor</b>age <b>capa</b>city <b>a</b>nd <b>scalab</b>ility <b>iss</b>ues.
- **1.1.4** <b>Ing</b>est <b>strea</b>ming <b>da</b>ta (<b>Kine</b>sis, <b>Apa</b>che <b>Fli</b>nk, <b>Apa</b>che <b>Kaf</b>ka).
- **1.1.5** <b>Ing</b>est <b>a</b>nd <b>wri</b>te <b>approp</b>riate <b>form</b>ats (<b>Parq</b>uet, <b>JavaS</b>cript <b>Obj</b>ect <b>Nota</b>tion [JSON], <b>Com</b>ma-<b>Separ</b>ated <b>Val</b>ues [CSV], [<b>Optim</b>ized <b>R</b>ow <b>Colu</b>mnar [ORC]](00-ml-basics.md#file-formats)) <b>b</b>y <b>acc</b>ess <b>patt</b>ern.
- **1.1.6** <b>Mer</b>ge <b>da</b>ta <b>fr</b>om <b>mult</b>iple <b>sour</b>ces (<b>co</b>de, <b>Gl</b>ue, <b>Spa</b>rk).
- **1.1.7** 🆕 <b>Confi</b>gure <b>scal</b>able <b>vec</b>tor <b>datab</b>ases (<b>OpenS</b>earch, RDS <b>wi</b>th <b>pgve</b>ctor, S3).
- **1.1.8** 🆕 <b>Ing</b>est <b>a</b>nd <b>sto</b>re <b>dive</b>rse <b>da</b>ta <b>typ</b>es (<b>te</b>xt, <b>ima</b>ges, <b>aud</b>io).
- **1.1.9** <b>Ing</b>est <b>da</b>ta <b>in</b>to <b>SageM</b>aker <b>Feat</b>ure <b>Sto</b>re.

### Task 1.2: Perform data transformation, feature engineering and pre-processing
- **1.2.1** <b>Trans</b>form <b>da</b>ta <b>wi</b>th <b>Gl</b>ue, <b>Data</b>Brew, <b>Spa</b>rk <b>o</b>n <b>Elas</b>tic <b>MapRe</b>duce (EMR), <b>SageM</b>aker <b>Da</b>ta <b>Wran</b>gler.
- **1.2.2** <b>Cre</b>ate <b>a</b>nd <b>man</b>age <b>feat</b>ures (<b>SageM</b>aker <b>Feat</b>ure <b>Sto</b>re).
- **1.2.3** <b>Trans</b>form <b>strea</b>ming <b>da</b>ta (<b>Lam</b>bda, <b>Spa</b>rk).
- **1.2.4** <b>Feat</b>ure <b>engine</b>ering (<b>scal</b>ing, [<b>standard</b>ization](00-ml-basics.md#feature-scaling), <b>split</b>ting, <b>binn</b>ing, [<b>l</b>og <b>trans</b>form](00-ml-basics.md#other-transformations), <b>normali</b>zation).
- **1.2.5** 🆕 <b>Confi</b>gure <b>a</b>nd <b>u</b>se <b>embed</b>ding <b>mod</b>els <b>f</b>or <b>te</b>xt <b>a</b>nd <b>ima</b>ge <b>da</b>ta.
- **1.2.6** 🆕 <b>Adva</b>nced <b>te</b>xt <b>p</b>re-<b>proce</b>ssing (<b>tokeni</b>zation, <b>dom</b>ain-<b>spec</b>ific [<b>augmen</b>tation](00-ml-basics.md#data-augmentation)).
- **1.2.7** 🆕 <b>Prep</b>are <b>docum</b>ents <b>f</b>or RAG ([<b>chun</b>king](00-ml-basics.md#chunking), <b>meta</b>data <b>extra</b>ction).
- **1.2.8** 🆕 <b>Ma</b>sk, <b>red</b>act <b>a</b>nd <b>anony</b>mize <b>da</b>ta.
- **1.2.9** 🆕 <b>Prep</b>are <b>da</b>ta <b>f</b>or <b>Found</b>ation <b>Mod</b>el (FM) <b>fi</b>ne-<b>tun</b>ing, <b>conti</b>nued <b>p</b>re-<b>trai</b>ning <b>a</b>nd <b>distil</b>lation.

### Task 1.3: Validate data quality and manage bias
- **1.3.1** <b>Vali</b>date <b>da</b>ta <b>qual</b>ity (<b>Data</b>Brew, <b>Gl</b>ue <b>Da</b>ta <b>Qual</b>ity).
- **1.3.2** <b>Lab</b>el <b>a</b>nd <b>anno</b>tate <b>da</b>ta.
- **1.3.3** <b>Iden</b>tify <b>a</b>nd <b>miti</b>gate <b>bi</b>as (<b>data</b>set <b>split</b>ting, <b>shuff</b>ling, <b>augmen</b>tation).
- **1.3.4** 🆕 <b>Opti</b>mize <b>multi</b>modal <b>da</b>ta <b>distrib</b>utions <b>wi</b>th <b>bi</b>as <b>metr</b>ics <b>acr</b>oss <b>nume</b>ric, <b>te</b>xt <b>a</b>nd <b>ima</b>ge <b>da</b>ta.
- **1.3.5** <b>Reso</b>lve [<b>cla</b>ss <b>imbal</b>ance](00-ml-basics.md#class-imbalance) <b>i</b>n <b>nume</b>ric, <b>te</b>xt <b>a</b>nd <b>ima</b>ge <b>data</b>sets.
- **1.3.6** 🆕 <b>Vali</b>date <b>Artif</b>icial <b>Intell</b>igence (AI) <b>trai</b>ning <b>da</b>ta <b>integ</b>rity (<b>pro</b>mpt-<b>resp</b>onse <b>pa</b>ir [<b>valid</b>ation](00-ml-basics.md#training-validation-and-test-sets), <b>cont</b>ent <b>saf</b>ety <b>scree</b>ning).
- **1.3.7** 🆕 <b>Cle</b>an <b>da</b>ta (<b>outl</b>iers, <b>miss</b>ing <b>da</b>ta [<b>imput</b>ation](00-ml-basics.md#data-cleaning), <b>dedupli</b>cation).

---

## Task 1.1: Collect and store data

### Extracting from data sources (skill 1.1.1) `[also: DEA]`

| <b>Sou</b>rce | <b>H</b>ow <b>Mach</b>ine <b>Lear</b>ning (ML) <b>workf</b>lows <b>re</b>ad <b>i</b>t |
|---|---|
| **Amazon S3** | <b>T</b>he <b>defa</b>ult ML <b>da</b>ta <b>la</b>ke. <b>SageM</b>aker <b>trai</b>ning <b>rea</b>ds S3 <b>v</b>ia <b>inp</b>ut <b>mod</b>es (<b>bel</b>ow); <b>Proce</b>ssing <b>jo</b>bs, <b>Gl</b>ue, EMR, <b>Ath</b>ena, <b>Da</b>ta <b>Wran</b>gler <b>re</b>ad <b>dire</b>ctly; S3 <b>Sel</b>ect <b>f</b>or <b>subs</b>ets |
| **Amazon EBS** | <b>Blo</b>ck <b>stor</b>age <b>atta</b>ched <b>t</b>o <b>Elas</b>tic <b>Comp</b>ute <b>Clo</b>ud (EC2)/<b>note</b>book/<b>trai</b>ning <b>insta</b>nces (<b>Fi</b>le <b>mo</b>de <b>cop</b>ies S3 <b>da</b>ta <b>on</b>to <b>t</b>he <b>trai</b>ning <b>insta</b>nce's EBS <b>vol</b>ume) |
| **Amazon EFS** | <b>Sha</b>red <b>Netw</b>ork <b>Fi</b>le <b>Sys</b>tem (NFS) <b>fi</b>le <b>sys</b>tem; <b>SageM</b>aker <b>trai</b>ning <b>c</b>an <b>mou</b>nt EFS <b>a</b>s <b>a</b> <b>da</b>ta <b>sou</b>rce (<b>n</b>o <b>co</b>py; <b>go</b>od <b>f</b>or <b>sha</b>red, <b>itera</b>tive <b>experi</b>ments <b>i</b>n <b>a</b> <b>Virt</b>ual <b>Priv</b>ate <b>Clo</b>ud [VPC]) |
| **Amazon FSx for Lustre** | <b>Hi</b>gh-<b>throu</b>ghput <b>para</b>llel <b>fi</b>le <b>sys</b>tem <b>lin</b>ked <b>t</b>o S3; <b>fast</b>est <b>trai</b>ning <b>inp</b>ut <b>f</b>or <b>lar</b>ge <b>data</b>sets <b>a</b>nd <b>repe</b>ated [<b>epo</b>chs](00-ml-basics.md#epoch-batch-step-and-learning-rate) (<b>requ</b>ires VPC) |
| **Amazon RDS / Aurora** | <b>Exp</b>ort <b>snaps</b>hots <b>t</b>o S3 (<b>Parq</b>uet), <b>Struc</b>tured <b>Que</b>ry <b>Lang</b>uage (SQL) <b>extra</b>ction <b>v</b>ia <b>Gl</b>ue JDBC/<b>Da</b>ta <b>Wran</b>gler/<b>Proce</b>ssing <b>jo</b>bs, <b>Reds</b>hift/<b>Ath</b>ena <b>feder</b>ated <b>quer</b>ies, <b>ze</b>ro-ETL <b>t</b>o <b>Reds</b>hift |
| **Amazon DynamoDB** | **Export to S3** (<b>poi</b>nt-<b>i</b>n-<b>ti</b>me, <b>n</b>o <b>capa</b>city <b>us</b>ed) <b>f</b>or <b>trai</b>ning; <b>Stre</b>ams <b>f</b>or <b>increm</b>ental <b>chan</b>ges; <b>Gl</b>ue <b>conne</b>ctor |
| **Amazon OpenSearch Service** | <b>Que</b>ry/<b>scr</b>oll <b>Applic</b>ation <b>Progra</b>mming <b>Inter</b>face (API) <b>expo</b>rts, <b>OpenS</b>earch <b>Inges</b>tion <b>pipel</b>ines, <b>snaps</b>hots <b>t</b>o S3 |
| **Amazon Redshift** | `UNLOAD` <b>t</b>o S3 (<b>Parq</b>uet), <b>Reds</b>hift ML, <b>Da</b>ta <b>Wran</b>gler/<b>Ath</b>ena <b>conne</b>ctors |
| **Others** | <b>Ath</b>ena (SQL <b>ov</b>er S3), <b>La</b>ke <b>Forma</b>tion-<b>gove</b>rned <b>tab</b>les, <b>Kine</b>sis/MSK <b>stre</b>ams, <b>Data</b>Sync/<b>Stor</b>age <b>Gate</b>way <b>f</b>or <b>o</b>n-<b>pr</b>em <b>fil</b>es |

- **SageMaker training input modes:**
  - **File mode** (<b>defa</b>ult): <b>downl</b>oads <b>t</b>he <b>fu</b>ll <b>data</b>set <b>t</b>o <b>t</b>he <b>insta</b>nce's <b>loc</b>al <b>stor</b>age <b>bef</b>ore <b>trai</b>ning <b>sta</b>rts (<b>star</b>tup <b>del</b>ay; <b>nee</b>ds <b>di</b>sk <b>spa</b>ce).
  - **Pipe mode**: <b>stre</b>ams <b>da</b>ta <b>fr</b>om S3 <b>in</b>to <b>t</b>he <b>algor</b>ithm <b>v</b>ia <b>Lin</b>ux FIFOs (<b>bui</b>lt-<b>i</b>n <b>algor</b>ithms <b>wi</b>th <b>Reco</b>rdIO-<b>prot</b>obuf/CSV; <b>fas</b>ter <b>sta</b>rt, <b>le</b>ss <b>di</b>sk).
  - **FastFile mode**: <b>expo</b>ses S3 <b>obje</b>cts <b>a</b>s <b>a</b> <b>Port</b>able <b>Opera</b>ting <b>Sys</b>tem <b>Inter</b>face (POSIX) <b>fi</b>le <b>sys</b>tem <b>a</b>nd <b>stre</b>ams <b>o</b>n <b>dem</b>and (<b>be</b>st <b>o</b>f <b>bo</b>th; <b>wor</b>ks <b>wi</b>th <b>a</b>ny <b>scr</b>ipt).
  - **FSx for Lustre** / **EFS** <b>fi</b>le <b>sys</b>tem <b>da</b>ta <b>sour</b>ces: <b>n</b>o <b>down</b>load, <b>hi</b>gh <b>throu</b>ghput, <b>sha</b>red <b>acr</b>oss <b>jo</b>bs.
  - **Distribution**: `FullyReplicated` <b>v</b>s **`ShardedByS3Key`** (<b>ea</b>ch <b>inst</b>ance <b>ge</b>ts <b>a</b> <b>sub</b>set, <b>f</b>or [<b>distri</b>buted <b>trai</b>ning](00-ml-basics.md#distributed-training)).
- **Exam triggers:** "<b>trai</b>ning <b>star</b>tup <b>sl</b>ow <b>beca</b>use <b>data</b>set <b>down</b>load <b>tak</b>es <b>lo</b>ng" → **FastFile/Pipe mode** <b>o</b>r **FSx for Lustre**. "<b>Tra</b>in <b>o</b>n <b>Dyna</b>moDB <b>da</b>ta <b>with</b>out <b>affec</b>ting <b>produ</b>ction" → **DynamoDB export to S3**. "<b>Extr</b>act <b>relat</b>ional <b>da</b>ta <b>t</b>o S3 <b>f</b>or <b>trai</b>ning" → **RDS snapshot export to S3 / Glue job**.

### Storage decisions: cost, performance, structure, compliance (skill 1.1.2) `[also: DEA, SAA]`

| <b>Ne</b>ed | <b>Cho</b>ose |
|---|---|
| <b>Mass</b>ive, <b>che</b>ap, <b>dura</b>ble <b>r</b>aw <b>a</b>nd <b>cura</b>ted <b>data</b>sets | **S3** (<b>Stan</b>dard → <b>Intell</b>igent-<b>Tier</b>ing/IA/<b>Glac</b>ier <b>v</b>ia <b>lifec</b>ycle) |
| <b>Ult</b>ra-<b>l</b>ow <b>late</b>ncy <b>obj</b>ect <b>acc</b>ess <b>c</b>o-<b>loca</b>ted <b>wi</b>th <b>trai</b>ning | **S3 Express One Zone** |
| <b>Hi</b>gh-<b>throu</b>ghput <b>repe</b>ated <b>trai</b>ning <b>rea</b>ds | **FSx for Lustre** (S3-<b>lin</b>ked) |
| <b>Sha</b>red <b>noteb</b>ooks/<b>fil</b>es <b>acr</b>oss <b>insta</b>nces | **EFS** |
| <b>Struc</b>tured <b>analy</b>tics/<b>feat</b>ure <b>explor</b>ation | **Redshift**, **Athena** <b>o</b>n <b>Parq</b>uet |
| <b>L</b>ow-<b>late</b>ncy <b>onl</b>ine <b>feat</b>ures <b>a</b>t [<b>infer</b>ence](00-ml-basics.md#machine-learning) | **SageMaker Feature Store online store** (<b>o</b>r <b>Dyna</b>moDB/<b>Elasti</b>Cache) |
| <b>Histo</b>rical <b>feat</b>ures <b>f</b>or <b>trai</b>ning | **Feature Store offline store** (S3, <b>Iceb</b>erg/<b>Gl</b>ue <b>tab</b>les) |
| <b>Vec</b>tor <b>simil</b>arity <b>sea</b>rch | <b>OpenS</b>earch, <b>Aur</b>ora/RDS <b>pgve</b>ctor, S3 <b>Vect</b>ors (<b>bel</b>ow) |
| <b>Medi</b>cal <b>reco</b>rds (FHIR) | **AWS HealthLake** |

- **Performance levers**: <b>colu</b>mnar <b>form</b>ats, <b>partit</b>ioning (<b>b</b>y <b>da</b>te/<b>lab</b>el), <b>fi</b>le <b>siz</b>es ~100 MB–1 GB, <b>compre</b>ssion (<b>Sna</b>ppy/GZIP), <b>avo</b>id <b>mill</b>ions <b>o</b>f <b>ti</b>ny <b>fil</b>es, S3 <b>pre</b>fix <b>parall</b>elism.
- **Cost levers**: <b>lifec</b>ycle <b>tier</b>ing, <b>Intell</b>igent-<b>Tier</b>ing <b>f</b>or <b>unkn</b>own <b>acc</b>ess, <b>del</b>ete <b>interm</b>ediate <b>artif</b>acts, <b>comp</b>ress, <b>Sp</b>ot <b>f</b>or <b>proce</b>ssing.
- **Compliance**: <b>encry</b>ption <b>wi</b>th <b>K</b>ey <b>Manag</b>ement <b>Serv</b>ice [KMS] (S3, EBS <b>volu</b>mes <b>o</b>f <b>trai</b>ning/<b>endp</b>oint <b>insta</b>nces, <b>Feat</b>ure <b>Sto</b>re), **Lake Formation** <b>fi</b>ne-<b>grai</b>ned <b>acc</b>ess, **Macie** <b>t</b>o <b>fi</b>nd PII, <b>da</b>ta <b>resid</b>ency (<b>Reg</b>ion <b>cho</b>ice), S3 <b>Obj</b>ect <b>Lo</b>ck <b>f</b>or <b>immut</b>able <b>data</b>sets, VPC-<b>on</b>ly <b>acc</b>ess (VPC <b>endpo</b>ints + <b>buc</b>ket <b>pol</b>icy), <b>versi</b>oned <b>data</b>sets <b>f</b>or <b>aud</b>it.
- **Exam triggers:** "<b>trai</b>ning <b>da</b>ta <b>cont</b>ains PII; <b>fi</b>nd <b>i</b>t" → **Macie**. "<b>Col</b>umn-<b>lev</b>el <b>acc</b>ess <b>t</b>o <b>trai</b>ning <b>tab</b>les" → **Lake Formation**. "<b>Chea</b>pest <b>stor</b>age <b>f</b>or <b>o</b>ld <b>trai</b>ning <b>snaps</b>hots" → **S3 lifecycle to Glacier**.

### Troubleshooting ingestion and storage capacity (skill 1.1.3) `[also: DEA]`

| <b>Symp</b>tom | <b>F</b>ix |
|---|---|
| <b>Kine</b>sis `ProvisionedThroughputExceededException` | <b>Mo</b>re <b>sha</b>rds / **on-demand mode**, <b>bet</b>ter <b>parti</b>tion <b>k</b>ey, <b>Kine</b>sis <b>Prod</b>ucer <b>Libr</b>ary (KPL) <b>aggreg</b>ation, <b>back</b>off |
| <b>Cons</b>umer <b>l</b>ag (`IteratorAgeMilliseconds` <b>ris</b>ing) | <b>Mo</b>re <b>sha</b>rds, <b>Lam</b>bda <b>parallel</b>ization <b>fac</b>tor, <b>enha</b>nced <b>f</b>an-<b>o</b>ut |
| <b>Fire</b>hose <b>deli</b>very <b>fail</b>ures/<b>back</b>log | <b>Che</b>ck <b>destin</b>ation <b>permis</b>sions, <b>buf</b>fer <b>sett</b>ings, <b>transfo</b>rmation <b>Lam</b>bda <b>err</b>ors (<b>bac</b>kup <b>buc</b>ket) |
| S3 `503 Slow Down` | <b>Spr</b>ead <b>acr</b>oss <b>pref</b>ixes, <b>back</b>off, <b>few</b>er <b>sma</b>ll <b>requ</b>ests |
| <b>Trai</b>ning <b>j</b>ob <b>fai</b>ls "<b>N</b>o <b>spa</b>ce <b>le</b>ft <b>o</b>n <b>dev</b>ice" | <b>Incr</b>ease **volume size** (`VolumeSizeInGB`), <b>u</b>se <b>Fast</b>File/<b>Pi</b>pe, <b>F</b>Sx |
| <b>Dyna</b>moDB <b>throt</b>tling <b>dur</b>ing <b>feat</b>ure <b>wri</b>tes | <b>O</b>n-<b>dem</b>and, <b>wri</b>te <b>shar</b>ding, <b>bet</b>ter <b>ke</b>ys |
| <b>Gl</b>ue <b>j</b>ob OOM/<b>sl</b>ow | <b>Mo</b>re/<b>big</b>ger <b>work</b>ers (<b>G</b>.2X), <b>autosc</b>aling, <b>partit</b>ioning, <b>push</b>down <b>predi</b>cates |
| <b>Feat</b>ure <b>Sto</b>re <b>inges</b>tion <b>throt</b>tled | <b>Bat</b>ch <b>wi</b>th `PutRecord` <b>concur</b>rency, <b>inges</b>tion <b>v</b>ia <b>Da</b>ta <b>Wran</b>gler/<b>Spa</b>rk <b>conne</b>ctor, <b>che</b>ck <b>quo</b>tas |
| <b>Serv</b>ice <b>quo</b>tas (<b>insta</b>nces <b>f</b>or <b>trai</b>ning/<b>proce</b>ssing) | <b>Requ</b>est <b>quo</b>ta <b>incr</b>ease <b>p</b>er <b>inst</b>ance <b>ty</b>pe |

### Ingesting streaming data (skill 1.1.4) `[also: DEA]`

- **Amazon Kinesis Data Streams**: <b>sha</b>rds (1 MB/<b>s</b> <b>o</b>r 1,000 <b>reco</b>rds/<b>s</b> <b>i</b>n, 2 MB/<b>s</b> <b>o</b>ut), <b>o</b>n-<b>dem</b>and <b>o</b>r <b>provis</b>ioned, <b>reten</b>tion 24 <b>h</b>–365 <b>da</b>ys, <b>parti</b>tion <b>ke</b>ys <b>f</b>or <b>orde</b>ring, <b>consu</b>mers (<b>Lam</b>bda, <b>Kine</b>sis <b>Cli</b>ent <b>Libr</b>ary [KCL], <b>Fli</b>nk, <b>Fire</b>hose, <b>enha</b>nced <b>f</b>an-<b>o</b>ut).
- **Amazon Data Firehose**: <b>mana</b>ged <b>deli</b>very <b>t</b>o S3/<b>Reds</b>hift/<b>OpenS</b>earch/<b>Iceb</b>erg <b>wi</b>th <b>buffe</b>ring, **Lambda transformation**, **JSON → Parquet/ORC conversion**, <b>dyna</b>mic <b>partit</b>ioning: <b>easi</b>est <b>w</b>ay <b>t</b>o <b>la</b>nd <b>strea</b>ming <b>feat</b>ures/<b>eve</b>nts <b>i</b>n S3 <b>f</b>or <b>trai</b>ning.
- **Amazon Managed Service for Apache Flink**: <b>stat</b>eful [<b>re</b>al-<b>ti</b>me](00-ml-basics.md#inference-modes) <b>proce</b>ssing (<b>wind</b>owed <b>aggreg</b>ations → <b>re</b>al-<b>ti</b>me <b>feat</b>ures), <b>wri</b>tes <b>t</b>o <b>Feat</b>ure <b>Sto</b>re/S3/<b>Kine</b>sis.
- **Amazon Managed Streaming for Apache Kafka [MSK] (Apache Kafka)**: <b>f</b>or <b>exis</b>ting <b>Kaf</b>ka <b>produ</b>cers/<b>consu</b>mers; MSK <b>Conn</b>ect <b>sin</b>ks <b>t</b>o S3.
- **Kinesis Video Streams**: <b>ing</b>est <b>vid</b>eo/<b>aud</b>io <b>stre</b>ams <b>fr</b>om <b>devi</b>ces <b>f</b>or ML (<b>Rekogn</b>ition <b>Vid</b>eo, <b>SageM</b>aker).
- **Exam triggers:** "<b>comp</b>ute 5-<b>min</b>ute <b>roll</b>ing <b>aggre</b>gates <b>f</b>or <b>re</b>al-<b>ti</b>me <b>fra</b>ud <b>feat</b>ures" → **Flink** → <b>Feat</b>ure <b>Sto</b>re <b>onl</b>ine. "<b>La</b>nd <b>clicks</b>tream <b>i</b>n S3 <b>a</b>s <b>Parq</b>uet <b>wi</b>th <b>mini</b>mal <b>co</b>de" → **Firehose**. "<b>Exis</b>ting <b>Kaf</b>ka <b>pipe</b>line" → **MSK**.

### Data formats by access pattern (skill 1.1.5) `[also: DEA]`

| <b>For</b>mat | <b>Be</b>st <b>f</b>or | ML <b>not</b>es |
|---|---|---|
| **CSV** | <b>Sim</b>ple [<b>tabu</b>lar](00-ml-basics.md#data-types) <b>exch</b>ange | <b>Ma</b>ny <b>bui</b>lt-<b>i</b>n <b>algor</b>ithms <b>acc</b>ept CSV (<b>oft</b>en **label in first column, no header**) |
| **JSON / JSON Lines** | <b>Se</b>mi-<b>struc</b>tured, <b>nes</b>ted <b>da</b>ta, <b>Applic</b>ation <b>Progra</b>mming <b>Inter</b>faces (APIs) | **JSONL** <b>i</b>s <b>t</b>he <b>stan</b>dard <b>f</b>or **Bedrock fine-tuning/batch inference** <b>a</b>nd <b>SageM</b>aker <b>bat</b>ch <b>trans</b>form <b>inp</b>uts |
| **Parquet** | <b>Analy</b>tics, <b>feat</b>ure <b>tab</b>les, <b>lar</b>ge <b>tabu</b>lar <b>trai</b>ning <b>da</b>ta | <b>Colu</b>mnar, <b>compr</b>essed, <b>split</b>table; <b>Ath</b>ena/<b>Spa</b>rk/<b>Gl</b>ue <b>frie</b>ndly; <b>suppo</b>rted <b>b</b>y <b>XGBo</b>ost/<b>Autop</b>ilot |
| **ORC** | <b>Hi</b>ve/<b>Spa</b>rk <b>analy</b>tics | <b>Simi</b>lar <b>t</b>o <b>Parq</b>uet |
| **Avro** | <b>Strea</b>ming <b>wi</b>th <b>sch</b>ema <b>evolu</b>tion | <b>R</b>ow-<b>bas</b>ed |
| **RecordIO-protobuf** | <b>SageM</b>aker <b>bui</b>lt-<b>i</b>n <b>algor</b>ithms | <b>Mo</b>st <b>effic</b>ient <b>f</b>or <b>Pi</b>pe <b>mo</b>de |
| **Images** (JPEG/PNG), **audio** (WAV/MP3/FLAC), **video** | <b>Unstru</b>ctured | <b>Sto</b>red <b>i</b>n S3 <b>wi</b>th <b>mani</b>fest <b>fil</b>es <b>list</b>ing <b>obje</b>cts + <b>lab</b>els (**augmented manifest** JSON <b>lin</b>es) |
| **TFRecord** | <b>Tenso</b>rFlow <b>pipel</b>ines | <b>Bin</b>ary <b>reco</b>rds |

- **Exam triggers:** "<b>red</b>uce <b>Ath</b>ena <b>sc</b>an <b>co</b>st <b>a</b>nd <b>spe</b>ed <b>u</b>p <b>feat</b>ure <b>quer</b>ies" → **Parquet**. "<b>Bedr</b>ock <b>fi</b>ne-<b>tun</b>ing <b>da</b>ta <b>for</b>mat" → **JSONL** <b>pro</b>mpt/<b>compl</b>etion <b>pai</b>rs.

### Merging data from multiple sources (skill 1.1.6) `[also: DEA]`

- **AWS Glue**: <b>craw</b>lers → <b>Da</b>ta <b>Cata</b>log; <b>Extr</b>act, <b>Trans</b>form, <b>Lo</b>ad (ETL) <b>jo</b>bs (<b>PySp</b>ark) <b>t</b>o **join** <b>sour</b>ces (S3, <b>Ja</b>va <b>Data</b>base <b>Connec</b>tivity [JDBC] <b>datab</b>ases, <b>Dyna</b>moDB), <b>ded</b>upe (<b>FindMa</b>tches), <b>wri</b>te <b>partit</b>ioned <b>Parq</b>uet; <b>j</b>ob <b>bookm</b>arks <b>f</b>or <b>increm</b>ental <b>loa</b>ds; <b>Gl</b>ue <b>Stu</b>dio <b>vis</b>ual <b>joi</b>ns.
- **Apache Spark on EMR / EMR Serverless / Glue**: <b>lar</b>ge-<b>sca</b>le <b>joi</b>ns, <b>win</b>dow <b>funct</b>ions, <b>feat</b>ure <b>comput</b>ation; <b>SageM</b>aker <b>c</b>an <b>r</b>un <b>Spa</b>rk <b>i</b>n **Processing jobs** (<b>PySparkP</b>rocessor) <b>o</b>r <b>conn</b>ect <b>noteb</b>ooks <b>t</b>o EMR.
- **SageMaker Data Wrangler** (<b>i</b>n <b>SageM</b>aker <b>Can</b>vas): <b>vis</b>ual <b>imp</b>ort <b>fr</b>om S3, <b>Ath</b>ena, <b>Reds</b>hift, <b>Snowf</b>lake, <b>Datab</b>ricks <b>a</b>nd <b>mo</b>re; **join/concatenate** <b>data</b>sets; 300+ <b>trans</b>forms; <b>exp</b>ort <b>t</b>o <b>Proce</b>ssing <b>jo</b>bs, <b>pipel</b>ines, <b>Feat</b>ure <b>Sto</b>re.
- **Athena** SQL <b>joi</b>ns <b>wi</b>th CREATE TABLE AS SELECT (CTAS) <b>t</b>o <b>materi</b>alize <b>mer</b>ged <b>data</b>sets; **Redshift** <b>f</b>or <b>wareh</b>ouse <b>joi</b>ns.
- **Programming**: <b>pan</b>das `merge`/`concat` <b>i</b>n <b>noteb</b>ooks <b>o</b>r <b>Proce</b>ssing <b>jo</b>bs <b>f</b>or <b>sma</b>ll/<b>med</b>ium <b>da</b>ta.
- **Pitfalls**: <b>jo</b>in <b>k</b>ey <b>misma</b>tches (<b>typ</b>es, <b>ca</b>se), <b>dupli</b>cate <b>ro</b>ws <b>aft</b>er <b>ma</b>ny-<b>t</b>o-<b>ma</b>ny <b>joi</b>ns, <b>ti</b>me <b>align</b>ment (<b>poi</b>nt-<b>i</b>n-<b>ti</b>me <b>correc</b>tness: <b>on</b>ly <b>jo</b>in <b>feat</b>ure <b>val</b>ues <b>avail</b>able <b>a</b>t <b>predi</b>ction <b>ti</b>me → <b>avo</b>ids [<b>leak</b>age](00-ml-basics.md#data-leakage); <b>Feat</b>ure <b>Sto</b>re <b>offl</b>ine <b>sto</b>re <b>supp</b>orts <b>poi</b>nt-<b>i</b>n-<b>ti</b>me <b>quer</b>ies).

### Vector databases for AI applications (skill 1.1.7) 🆕 `[also: AIP, DEA]`

| <b>Vec</b>tor <b>sto</b>re | <b>Characte</b>ristics | <b>Cho</b>ose <b>wh</b>en |
|---|---|---|
| **Amazon OpenSearch Service / OpenSearch Serverless (vector search collections)** | **K-Nearest Neighbors (k-NN)** <b>plu</b>gin <b>wi</b>th **Hierarchical Navigable Small World (HNSW)** <b>a</b>nd **Inverted File index (IVF)** <b>inde</b>xes (FAISS, <b>Luc</b>ene, NMSLIB <b>engi</b>nes), **hybrid search** (<b>keyw</b>ord <b>Be</b>st <b>Matc</b>hing 25 [BM25] + <b>vec</b>tor), <b>filte</b>ring, [<b>quanti</b>zation](00-ml-basics.md#model-compression) (<b>bin</b>ary/<b>by</b>te/16-<b>b</b>it <b>floa</b>ting <b>poi</b>nt [FP16]) <b>t</b>o <b>c</b>ut <b>mem</b>ory; <b>Serve</b>rless <b>sca</b>les <b>automat</b>ically (OCUs) | <b>Lar</b>ge-<b>sca</b>le <b>sema</b>ntic + <b>keyw</b>ord <b>sea</b>rch, <b>hi</b>gh <b>Quer</b>ies <b>P</b>er <b>Sec</b>ond (QPS), <b>defa</b>ult <b>f</b>or <b>Bedr</b>ock <b>Knowl</b>edge <b>Bas</b>es <b>qui</b>ck <b>cre</b>ate |
| **Amazon Aurora PostgreSQL / RDS for PostgreSQL with pgvector** | <b>Vect</b>ors <b>sto</b>red <b>ne</b>xt <b>t</b>o <b>relat</b>ional <b>da</b>ta; **HNSW** <b>a</b>nd **IVFFlat** <b>inde</b>xes; SQL <b>filte</b>ring/<b>joi</b>ns; <b>Aur</b>ora <b>Optim</b>ized <b>Rea</b>ds <b>f</b>or <b>lar</b>ge <b>inde</b>xes | <b>Exis</b>ting <b>Postg</b>reSQL <b>da</b>ta, <b>transac</b>tional + <b>vec</b>tor <b>nee</b>ds, <b>mode</b>rate <b>sca</b>le |
| **Amazon S3 Vectors** | <b>Vec</b>tor <b>buck</b>ets <b>a</b>nd <b>inde</b>xes **in S3**: <b>ve</b>ry <b>l</b>ow <b>stor</b>age <b>co</b>st, <b>s</b>ub-<b>sec</b>ond <b>quer</b>ies, <b>hu</b>ge <b>sca</b>le; <b>integ</b>rates <b>wi</b>th <b>Bedr</b>ock <b>Knowl</b>edge <b>Bas</b>es <b>a</b>nd <b>OpenS</b>earch (<b>tier</b>ing) | <b>Mass</b>ive, <b>co</b>st-<b>sensi</b>tive <b>vec</b>tor <b>stor</b>age <b>wi</b>th <b>le</b>ss <b>freq</b>uent/<b>late</b>ncy-<b>tole</b>rant <b>quer</b>ies |
| **Amazon MemoryDB** (<b>vec</b>tor <b>sea</b>rch) | <b>I</b>n-<b>mem</b>ory, <b>sin</b>gle-<b>dig</b>it-<b>m</b>s <b>vec</b>tor <b>sea</b>rch <b>wi</b>th <b>durab</b>ility | <b>Re</b>al-<b>ti</b>me, <b>ve</b>ry <b>l</b>ow <b>late</b>ncy (<b>e</b>.g., <b>sema</b>ntic <b>cach</b>ing) |
| **Amazon DocumentDB**, **Neptune Analytics** | <b>Vec</b>tor <b>sea</b>rch <b>wi</b>th <b>docum</b>ents / <b>gra</b>ph | <b>Exis</b>ting <b>docu</b>ment <b>o</b>r <b>gra</b>ph <b>workl</b>oads (<b>Grap</b>hRAG <b>wi</b>th <b>Nept</b>une) |
| **Third-party** (<b>Pine</b>cone, <b>Mong</b>oDB <b>Atl</b>as, <b>Red</b>is <b>Enter</b>prise) | <b>Suppo</b>rted <b>b</b>y <b>Bedr</b>ock <b>Knowl</b>edge <b>Bas</b>es | <b>Exis</b>ting <b>invest</b>ments |

- **Configuration choices (by specification)**: **dimension** <b>mu</b>st <b>mat</b>ch <b>t</b>he <b>embed</b>ding <b>mod</b>el (<b>e</b>.g., <b>Tit</b>an <b>Te</b>xt <b>Embed</b>dings V2: 256/512/1024), **distance metric** (<b>cos</b>ine, <b>Eucli</b>dean/L2, <b>inn</b>er <b>prod</b>uct) <b>p</b>er <b>mod</b>el <b>guid</b>ance, **index type** (HNSW: <b>fa</b>st, <b>hi</b>gh [<b>rec</b>all](00-ml-basics.md#classification-metrics), <b>mo</b>re <b>mem</b>ory; <b>tu</b>ne `M`, `ef_construction`, `ef_search`; IVF: <b>le</b>ss <b>mem</b>ory, <b>nee</b>ds <b>trai</b>ning, <b>tu</b>ne `nlist`/`nprobe`), **metadata fields** <b>f</b>or <b>filte</b>ring (<b>ten</b>ant, <b>da</b>te, <b>sou</b>rce), **sharding/replicas** <b>f</b>or <b>sca</b>le <b>a</b>nd <b>Hi</b>gh <b>Availa</b>bility (HA), <b>quanti</b>zation <b>t</b>o <b>red</b>uce <b>co</b>st.
- **Exam triggers:** "<b>a</b>dd <b>sema</b>ntic <b>sea</b>rch <b>t</b>o <b>a</b>n <b>exis</b>ting <b>Postg</b>reSQL <b>a</b>pp" → **pgvector**. "<b>Hyb</b>rid <b>keyw</b>ord + <b>sema</b>ntic <b>sea</b>rch <b>a</b>t <b>sca</b>le" → **OpenSearch**. "<b>Bill</b>ions <b>o</b>f <b>vect</b>ors <b>a</b>t <b>low</b>est <b>co</b>st" → **S3 Vectors**. "<b>Micros</b>econd-<b>late</b>ncy <b>vec</b>tor <b>look</b>ups" → **MemoryDB**.

### Ingesting and storing diverse data types (skill 1.1.8) 🆕

- **Store raw objects in S3** (<b>ima</b>ges, <b>aud</b>io, <b>vid</b>eo, PDFs) <b>wi</b>th <b>meta</b>data (<b>obj</b>ect <b>ta</b>gs <b>o</b>r <b>a</b> <b>Dyna</b>moDB/<b>Gl</b>ue <b>cata</b>log) <b>a</b>nd **manifest files** <b>f</b>or <b>trai</b>ning <b>jo</b>bs.
- **Extract structure with AI services**: **Amazon Textract** (<b>te</b>xt, <b>for</b>ms, <b>tab</b>les <b>fr</b>om <b>docum</b>ents/<b>sca</b>ns), **Amazon Transcribe** (<b>spe</b>ech → <b>te</b>xt, <b>spea</b>ker <b>lab</b>els, <b>cus</b>tom <b>vocabu</b>laries; **Transcribe Medical**), **Amazon Rekognition** (<b>lab</b>els, <b>fac</b>es, <b>te</b>xt <b>i</b>n <b>ima</b>ges/<b>vid</b>eo), **Amazon Comprehend** (<b>enti</b>ties, <b>k</b>ey <b>phra</b>ses, PII), **Comprehend Medical** (<b>medi</b>cal <b>enti</b>ties, <b>Prote</b>cted <b>Hea</b>lth <b>Inform</b>ation [PHI]), **Amazon Bedrock Data Automation** (<b>multi</b>modal <b>extra</b>ction <b>o</b>f <b>docum</b>ents, <b>ima</b>ges, <b>aud</b>io, <b>vid</b>eo <b>in</b>to <b>struc</b>tured <b>out</b>put), <b>multi</b>modal <b>embed</b>ding <b>mod</b>els (<b>Tit</b>an <b>Multi</b>modal <b>Embed</b>dings, <b>No</b>va <b>multi</b>modal <b>embed</b>dings).
- **Specialized**: **AWS HealthLake** (<b>sto</b>re/<b>trans</b>form/<b>que</b>ry <b>hea</b>lth <b>da</b>ta <b>i</b>n FHIR <b>for</b>mat <b>wi</b>th <b>medi</b>cal <b>Natu</b>ral <b>Lang</b>uage <b>Proce</b>ssing [NLP]), **Kinesis Video Streams** (<b>vid</b>eo <b>ing</b>est), **Amazon Translate** (<b>norma</b>lize <b>langu</b>ages).
- **Exam triggers:** "<b>conv</b>ert <b>scan</b>ned <b>invo</b>ices <b>t</b>o <b>trai</b>ning <b>te</b>xt" → **Textract**. "<b>Bui</b>ld <b>a</b> <b>data</b>set <b>fr</b>om <b>ca</b>ll <b>recor</b>dings" → **Transcribe** (+ <b>Compr</b>ehend). "<b>Medi</b>cal <b>reco</b>rds <b>in</b>to FHIR <b>wi</b>th <b>ent</b>ity <b>extra</b>ction" → **HealthLake/Comprehend Medical**.

### Amazon SageMaker Feature Store (skills 1.1.9, 1.2.2) `[also: AIF]`

- **What it is & key terms:** <b>a</b> <b>mana</b>ged <b>repos</b>itory <b>t</b>o **create, store, share and serve ML features** <b>consis</b>tently <b>f</b>or <b>trai</b>ning <b>a</b>nd <b>infer</b>ence (<b>avo</b>ids <b>trai</b>ning/<b>serv</b>ing <b>sk</b>ew).
  - **Feature group**: <b>a</b> <b>tab</b>le <b>o</b>f <b>feat</b>ures <b>wi</b>th <b>a</b> **record identifier** (<b>e</b>.g., `customer_id`) <b>a</b>nd <b>a</b>n **event time** <b>feat</b>ure (<b>times</b>tamp) <b>p</b>er <b>rec</b>ord; <b>sch</b>ema <b>o</b>f <b>feat</b>ure <b>defini</b>tions.
  - **Online store**: <b>l</b>ow-<b>late</b>ncy (<b>m</b>s) <b>lat</b>est <b>feat</b>ure <b>val</b>ues <b>f</b>or **real-time inference** (`GetRecord`, `BatchGetRecord`); **Standard** <b>o</b>r **InMemory** <b>ti</b>er; **Time To Live (TTL)** <b>t</b>o <b>exp</b>ire <b>reco</b>rds.
  - **Offline store**: <b>fu</b>ll **history** <b>i</b>n S3 (<b>Gl</b>ue <b>Da</b>ta <b>Cata</b>log <b>tab</b>le, <b>optio</b>nally **Apache Iceberg** <b>for</b>mat) <b>f</b>or <b>trai</b>ning <b>a</b>nd **point-in-time correct** <b>data</b>set <b>crea</b>tion (<b>ti</b>me <b>tra</b>vel; `create-dataset` <b>hel</b>per); <b>quer</b>ied <b>wi</b>th <b>Ath</b>ena/<b>Spa</b>rk.
  - **Ingestion**: `PutRecord` API (<b>strea</b>ming, <b>wri</b>tes <b>t</b>o <b>onl</b>ine + <b>offl</b>ine), **batch ingestion** <b>wi</b>th <b>t</b>he <b>SageM</b>aker <b>Pyt</b>hon <b>Soft</b>ware <b>Develo</b>pment <b>K</b>it (SDK) `ingest()`, <b>Spa</b>rk <b>conne</b>ctor (EMR/<b>Gl</b>ue), **Data Wrangler export to Feature Store**, <b>Proce</b>ssing <b>jo</b>bs; **feature processors** (<b>sched</b>uled/<b>pipel</b>ined <b>PySp</b>ark <b>transfor</b>mations <b>th</b>at <b>wri</b>te <b>t</b>o <b>feat</b>ure <b>gro</b>ups).
  - **Discovery and governance**: <b>sea</b>rch/<b>t</b>ag <b>feat</b>ures, <b>line</b>age, <b>cro</b>ss-<b>acco</b>unt <b>shar</b>ing (RAM), KMS <b>encry</b>ption, <b>Iden</b>tity <b>a</b>nd <b>Acc</b>ess <b>Manag</b>ement (IAM).
- **Exam triggers:** "<b>sa</b>me <b>feat</b>ures <b>f</b>or <b>trai</b>ning <b>a</b>nd <b>re</b>al-<b>ti</b>me <b>infer</b>ence <b>with</b>out <b>sk</b>ew" → **Feature Store** (<b>onl</b>ine + <b>offl</b>ine). "<b>Bui</b>ld <b>trai</b>ning <b>s</b>et <b>a</b>s <b>o</b>f <b>ea</b>ch <b>labe</b>l's <b>times</b>tamp" → **offline store point-in-time query**. "<b>L</b>ow-<b>late</b>ncy <b>loo</b>kup <b>o</b>f <b>cust</b>omer <b>feat</b>ures <b>a</b>t <b>infer</b>ence" → **online store `GetRecord`**.

---

## Task 1.2: Transform data and engineer features

### Transformation tools (skill 1.2.1) `[also: DEA]`

| <b>To</b>ol | <b>Be</b>st <b>f</b>or |
|---|---|
| **AWS Glue** (ETL <b>jo</b>bs, <b>Stu</b>dio, <b>Gl</b>ue <b>f</b>or <b>R</b>ay/<b>Pyt</b>hon <b>she</b>ll) | <b>Serve</b>rless, <b>sched</b>uled, <b>lar</b>ge-<b>sca</b>le ETL <b>in</b>to <b>cura</b>ted <b>data</b>sets; <b>cata</b>log <b>integr</b>ation |
| **AWS Glue DataBrew** | **No-code** <b>vis</b>ual <b>clea</b>ning/<b>normali</b>zation (250+ <b>trans</b>forms), <b>profi</b>ling, <b>reci</b>pes <b>r</b>un <b>a</b>s <b>jo</b>bs; <b>f</b>or <b>anal</b>ysts |
| **Spark on Amazon EMR** (EMR <b>o</b>n EC2/<b>Serve</b>rless/<b>Elas</b>tic <b>Kuber</b>netes <b>Serv</b>ice [EKS]) | <b>Ve</b>ry <b>lar</b>ge/<b>cus</b>tom <b>distri</b>buted <b>proce</b>ssing, <b>Sp</b>ot <b>co</b>st <b>savi</b>ngs, <b>exis</b>ting <b>Spa</b>rk <b>co</b>de |
| **SageMaker Data Wrangler** (<b>i</b>n **SageMaker Canvas**) | ML-<b>focu</b>sed <b>vis</b>ual <b>da</b>ta <b>pr</b>ep: <b>imp</b>ort, **data quality and insights report** (<b>miss</b>ing <b>val</b>ues, <b>outl</b>iers, <b>tar</b>get <b>leak</b>age, <b>imbal</b>ance), **quick model** <b>t</b>o <b>esti</b>mate <b>feat</b>ure <b>usefu</b>lness, 300+ <b>trans</b>forms (<b>enc</b>ode, <b>sca</b>le, <b>imp</b>ute, <b>featu</b>rize <b>te</b>xt/<b>dat</b>es), <b>cus</b>tom <b>PySp</b>ark/<b>pan</b>das, **generative AI chat for data prep**; <b>exp</b>ort <b>t</b>o **SageMaker Pipelines**, <b>Proce</b>ssing <b>j</b>ob, <b>Feat</b>ure <b>Sto</b>re, <b>Pyt</b>hon <b>co</b>de |
| **SageMaker Processing jobs** | <b>R</b>un <b>yo</b>ur <b>o</b>wn <b>p</b>re-<b>proce</b>ssing <b>scri</b>pts (<b>sci</b>kit-<b>lea</b>rn, <b>PySp</b>ark, <b>cus</b>tom <b>conta</b>iners) <b>o</b>n <b>mana</b>ged, <b>ephem</b>eral <b>clus</b>ters; <b>inp</b>uts/<b>outp</b>uts <b>i</b>n S3 |
| **Athena CTAS / Redshift SQL** | SQL <b>transfor</b>mations |
| **Lambda** | <b>Lightw</b>eight <b>eve</b>nt-<b>dri</b>ven <b>trans</b>forms |

- **Exam triggers:** "<b>da</b>ta <b>scien</b>tists <b>wa</b>nt <b>vis</b>ual ML <b>da</b>ta <b>pr</b>ep <b>wi</b>th <b>a</b> <b>leak</b>age/<b>imbal</b>ance <b>rep</b>ort <b>a</b>nd <b>exp</b>ort <b>t</b>o <b>a</b> <b>pipe</b>line" → **Data Wrangler**. "<b>Busi</b>ness <b>anal</b>ysts <b>cle</b>an <b>da</b>ta <b>with</b>out <b>co</b>de" → **DataBrew**. "<b>R</b>un <b>cus</b>tom <b>sci</b>kit-<b>lea</b>rn <b>preproc</b>essing <b>o</b>n <b>mana</b>ged <b>infrast</b>ructure" → **SageMaker Processing**.

### Transforming streaming data (skill 1.2.3) `[also: DEA]`

- **Lambda** <b>o</b>n <b>Kine</b>sis/MSK/<b>Sim</b>ple <b>Que</b>ue <b>Serv</b>ice (SQS) <b>eve</b>nt <b>sou</b>rce <b>mapp</b>ings (<b>p</b>er-<b>rec</b>ord <b>trans</b>forms, <b>enric</b>hment, <b>writ</b>ing <b>feat</b>ures <b>t</b>o <b>Feat</b>ure <b>Sto</b>re <b>onl</b>ine <b>sto</b>re), **Firehose Lambda transformations**, **Spark Structured Streaming** (<b>Gl</b>ue <b>strea</b>ming <b>jo</b>bs, EMR), **Managed Service for Apache Flink** (<b>stat</b>eful <b>wind</b>ows, <b>joi</b>ns <b>o</b>f <b>stre</b>ams), <b>EventB</b>ridge <b>Pip</b>es <b>enric</b>hment.
- **Exam triggers:** "<b>trans</b>form <b>ea</b>ch <b>strea</b>ming <b>rec</b>ord <b>bef</b>ore <b>stor</b>age <b>wi</b>th <b>mini</b>mal <b>o</b>ps" → **Firehose + Lambda transform**. "<b>Wind</b>owed <b>aggreg</b>ations <b>ov</b>er <b>stre</b>ams" → **Flink** (<b>o</b>r <b>Spa</b>rk <b>Struc</b>tured <b>Strea</b>ming).

### Feature engineering techniques (skill 1.2.4)

| <b>Techn</b>ique | <b>Wh</b>at/<b>wh</b>en |
|---|---|
| **Normalization (min-max)** | <b>Sca</b>le <b>t</b>o [0,1]; <b>boun</b>ded <b>feat</b>ures; <b>neu</b>ral <b>ne</b>ts, <b>k</b>-NN |
| **Standardization (z-score)** | <b>Me</b>an 0, <b>s</b>td 1; <b>lin</b>ear <b>mod</b>els, SVM, <b>Princ</b>ipal <b>Compo</b>nent <b>Anal</b>ysis (PCA), <b>grad</b>ient <b>meth</b>ods; <b>rob</b>ust <b>wh</b>en <b>distrib</b>utions <b>roug</b>hly <b>nor</b>mal |
| **Robust scaling** | <b>Us</b>es <b>med</b>ian/IQR; <b>outl</b>ier-<b>hea</b>vy <b>feat</b>ures |
| **Log transformation** | <b>Comp</b>ress <b>rig</b>ht-<b>ske</b>wed <b>da</b>ta (<b>inc</b>ome, <b>cou</b>nts); <b>han</b>dle <b>wi</b>th <b>l</b>og(<b>x</b>+1) <b>f</b>or <b>zer</b>os |
| **Binning (discretization)** | <b>Gro</b>up <b>conti</b>nuous <b>val</b>ues (<b>a</b>ge <b>ban</b>ds) <b>t</b>o <b>capt</b>ure <b>n</b>on-<b>lin</b>ear <b>effe</b>cts/<b>red</b>uce <b>noi</b>se; <b>quan</b>tile <b>v</b>s <b>equ</b>al-<b>wid</b>th <b>bi</b>ns |
| **Feature splitting** | <b>Spl</b>it <b>compo</b>site <b>fie</b>lds (<b>times</b>tamp → <b>ho</b>ur/<b>d</b>ay/<b>mon</b>th/<b>week</b>day; <b>addr</b>ess → <b>ci</b>ty/<b>z</b>ip; <b>fu</b>ll <b>na</b>me → <b>fir</b>st/<b>la</b>st) |
| **[One-hot](00-ml-basics.md#encoding-categorical-data) encoding** | <b>Nomi</b>nal <b>categ</b>ories <b>wi</b>th <b>f</b>ew <b>val</b>ues |
| **Label/ordinal encoding** | <b>Orde</b>red <b>categ</b>ories |
| **Target/frequency encoding, embeddings** | <b>Hi</b>gh-<b>cardin</b>ality <b>categ</b>ories |
| **Feature crossing / interactions** | <b>Comb</b>ine <b>feat</b>ures (<b>l</b>at <b>×</b> <b>lo</b>ng <b>buck</b>ets) |
| **Text features** | <b>B</b>ag-<b>o</b>f-<b>wor</b>ds, **Term Frequency–Inverse Document Frequency (TF-IDF)**, <b>n</b>-<b>gra</b>ms, <b>embed</b>dings |
| **Imputation** | <b>Me</b>an/<b>med</b>ian/<b>mo</b>de, <b>mod</b>el-<b>bas</b>ed, <b>a</b>dd "<b>miss</b>ing" <b>indic</b>ator |
| **Dimensionality reduction** | PCA, [<b>feat</b>ure <b>selec</b>tion](00-ml-basics.md#feature-selection-and-dimensionality-reduction) <b>b</b>y <b>impor</b>tance/<b>correl</b>ation |

- **Key rule**: <b>f</b>it <b>scal</b>ers/<b>enco</b>ders <b>o</b>n **training data only**, <b>th</b>en <b>app</b>ly <b>t</b>o <b>valid</b>ation/<b>te</b>st/<b>infer</b>ence (<b>avo</b>id <b>leak</b>age); <b>pers</b>ist <b>t</b>he <b>transfo</b>rmation <b>wi</b>th <b>t</b>he <b>mod</b>el (<b>infer</b>ence <b>pipe</b>line/<b>preproc</b>essing <b>conta</b>iner).
- <b>Tr</b>ee-<b>bas</b>ed <b>mod</b>els (<b>XGBo</b>ost, <b>ran</b>dom <b>for</b>est) <b>don</b>'t <b>ne</b>ed <b>scal</b>ing; <b>dist</b>ance-<b>bas</b>ed <b>a</b>nd <b>grad</b>ient-<b>bas</b>ed <b>on</b>es <b>d</b>o.
- **Exam triggers:** "<b>inc</b>ome <b>feat</b>ure <b>heav</b>ily <b>rig</b>ht-<b>ske</b>wed" → **log transform**. "<b>Feat</b>ures <b>o</b>n <b>ve</b>ry <b>diffe</b>rent <b>sca</b>les <b>f</b>or <b>k</b>-<b>mea</b>ns" → **standardize/normalize**. "<b>Da</b>te <b>col</b>umn <b>unus</b>able" → **split into components**.

### Embedding models (skill 1.2.5) 🆕 `[also: AIP]`

- **What**: <b>mod</b>els <b>th</b>at <b>tu</b>rn <b>te</b>xt/<b>ima</b>ges <b>in</b>to <b>den</b>se <b>vect</b>ors <b>f</b>or <b>sea</b>rch, <b>clust</b>ering, [<b>classif</b>ication](00-ml-basics.md#supervised-unsupervised-self-supervised-and-reinforcement-learning) <b>a</b>nd RAG. <b>Opti</b>ons: **Amazon Titan Text Embeddings V2** (<b>config</b>urable 256/512/1024 <b>dimen</b>sions, <b>normali</b>zation, <b>multil</b>ingual), **Titan Multimodal Embeddings** / **Amazon Nova multimodal embeddings** (<b>te</b>xt + <b>ima</b>ge <b>i</b>n <b>t</b>he <b>sa</b>me <b>spa</b>ce), **Cohere Embed** (<b>multil</b>ingual) <b>o</b>n <b>Bedr</b>ock; <b>op</b>en <b>mod</b>els (<b>sent</b>ence-<b>transf</b>ormers, BGE, E5, CLIP) <b>hos</b>ted <b>o</b>n **SageMaker AI** (<b>JumpS</b>tart) <b>o</b>r **BlazingText** (Word2Vec) <b>f</b>or <b>wo</b>rd <b>embed</b>dings.
- **Configuration**: <b>cho</b>ose <b>dimen</b>sion (<b>smal</b>ler = <b>chea</b>per <b>stor</b>age/<b>fas</b>ter <b>sea</b>rch, <b>slig</b>htly <b>low</b>er <b>accu</b>racy), **normalize** <b>vect</b>ors <b>wh</b>en <b>usi</b>ng <b>cos</b>ine/<b>inn</b>er <b>prod</b>uct, <b>m</b>ax <b>inp</b>ut [<b>tok</b>ens](00-ml-basics.md#tokens-and-context-window) (<b>chu</b>nk <b>t</b>o <b>f</b>it), <b>bat</b>ch <b>embed</b>ding (<b>Bedr</b>ock **batch inference** <b>f</b>or <b>lar</b>ge <b>corp</b>ora), <b>consi</b>stent <b>mod</b>el <b>f</b>or <b>inde</b>xing <b>a</b>nd <b>quer</b>ying (<b>r</b>e-<b>emb</b>ed <b>every</b>thing <b>i</b>f <b>y</b>ou <b>cha</b>nge <b>mod</b>els), <b>inp</b>ut <b>ty</b>pe <b>hin</b>ts (<b>que</b>ry <b>v</b>s <b>docu</b>ment <b>f</b>or <b>so</b>me <b>mod</b>els).
- **Calling**: <b>Bedr</b>ock `InvokeModel` <b>wi</b>th <b>t</b>he <b>embed</b>ding <b>mod</b>el ID (<b>retu</b>rns `embedding` <b>arr</b>ay); <b>SageM</b>aker <b>endp</b>oint <b>f</b>or <b>se</b>lf-<b>hos</b>ted <b>mod</b>els.
- **Exam triggers:** "<b>sema</b>ntic <b>sea</b>rch <b>acr</b>oss <b>te</b>xt <b>a</b>nd <b>prod</b>uct <b>ima</b>ges" → **multimodal embeddings**. "<b>Red</b>uce <b>vec</b>tor <b>stor</b>age <b>co</b>st <b>wi</b>th <b>accep</b>table <b>accu</b>racy [<b>lo</b>ss](00-ml-basics.md#loss-function-and-gradient-descent)" → **smaller embedding dimension / quantization**. "<b>Emb</b>ed 100 <b>mill</b>ion <b>docum</b>ents <b>chea</b>ply" → **batch inference**.

### Advanced text pre-processing (skill 1.2.6) 🆕

- **Tokenization**: <b>split</b>ting <b>te</b>xt <b>in</b>to <b>tok</b>ens. <b>Clas</b>sic NLP: <b>wo</b>rd <b>tokeni</b>zation, <b>lowerc</b>asing, <b>st</b>op-<b>wo</b>rd <b>remo</b>val, <b>stem</b>ming/<b>lemmati</b>zation, <b>n</b>-<b>gra</b>ms. <b>Mod</b>ern <b>mod</b>els <b>u</b>se **subword tokenizers** (<b>By</b>te-<b>Pa</b>ir <b>Enco</b>ding [BPE], <b>WordP</b>iece, <b>Sentenc</b>ePiece) <b>ti</b>ed <b>t</b>o <b>t</b>he <b>mod</b>el: <b>alw</b>ays <b>u</b>se <b>t</b>he <b>mode</b>l's <b>o</b>wn <b>token</b>izer, <b>cou</b>nt <b>tok</b>ens <b>t</b>o <b>f</b>it <b>cont</b>ext <b>wind</b>ows/<b>co</b>st, <b>han</b>dle <b>spec</b>ial <b>tok</b>ens <b>a</b>nd <b>m</b>ax <b>sequ</b>ence <b>len</b>gth (<b>trunc</b>ation/<b>padd</b>ing).
- **Normalization**: <b>Unic</b>ode <b>normali</b>zation, <b>white</b>space/HTML <b>strip</b>ping, <b>d</b>e-<b>duplic</b>ation, <b>lang</b>uage <b>detec</b>tion (<b>Compr</b>ehend), <b>spel</b>ling <b>corre</b>ction <b>whe</b>re <b>approp</b>riate, <b>consi</b>stent <b>cas</b>ing <b>f</b>or <b>ca</b>se-<b>insens</b>itive <b>mod</b>els.
- **Domain-specific augmentation**: <b>syno</b>nym/<b>termin</b>ology <b>replac</b>ement <b>usi</b>ng <b>dom</b>ain <b>dictio</b>naries, **back-translation** (<b>Trans</b>late <b>t</b>o <b>anot</b>her <b>lang</b>uage <b>a</b>nd <b>ba</b>ck), <b>paraph</b>rasing <b>wi</b>th <b>a</b> <b>Lar</b>ge <b>Lang</b>uage <b>Mod</b>el (LLM), <b>ent</b>ity <b>swap</b>ping, <b>temp</b>late-<b>bas</b>ed <b>synth</b>etic <b>exam</b>ples, **synthetic data generation** <b>wi</b>th <b>Found</b>ation <b>Mod</b>els (FMs) <b>f</b>or <b>ra</b>re <b>clas</b>ses (<b>vali</b>date <b>qual</b>ity); <b>cus</b>tom <b>vocabu</b>laries (<b>Trans</b>cribe), <b>cus</b>tom <b>ent</b>ity <b>recogn</b>izers (<b>Compr</b>ehend).
- **Exam triggers:** "<b>t</b>oo <b>lit</b>tle <b>trai</b>ning <b>te</b>xt <b>f</b>or <b>a</b> <b>ra</b>re <b>int</b>ent" → **augmentation** (<b>ba</b>ck-<b>transl</b>ation/LLM <b>parap</b>hrase). "<b>Inp</b>uts <b>exc</b>eed <b>mod</b>el <b>cont</b>ext" → <b>toke</b>nize/<b>cou</b>nt <b>a</b>nd **chunk/truncate**.

### Preparing documents for RAG (skill 1.2.7) 🆕 `[also: AIP]`

- **Parsing**: <b>extr</b>act <b>te</b>xt <b>fr</b>om PDFs, HTML, <b>Off</b>ice <b>do</b>cs, <b>ima</b>ges <b>a</b>nd <b>tab</b>les (<b>Bedr</b>ock <b>Knowl</b>edge <b>Bas</b>es <b>pars</b>ers: <b>defa</b>ult <b>te</b>xt <b>pars</b>ing, **foundation model parsing** <b>o</b>r **Bedrock Data Automation** <b>f</b>or <b>comp</b>lex <b>layo</b>uts/<b>tab</b>les/<b>figu</b>res; <b>Text</b>ract).
- **Chunking strategies** (<b>Bedr</b>ock <b>Knowl</b>edge <b>Bas</b>es <b>opti</b>ons):
  - **Fixed-size** (<b>m</b>ax <b>tok</b>ens + **overlap %**): <b>sim</b>ple, <b>predic</b>table.
  - **Default** (~300 <b>tok</b>ens, <b>sent</b>ence-<b>awa</b>re).
  - **Hierarchical**: <b>sma</b>ll <b>chi</b>ld <b>chu</b>nks <b>f</b>or <b>prec</b>ise <b>retri</b>eval, <b>lar</b>ger <b>par</b>ent <b>chu</b>nks <b>retu</b>rned <b>f</b>or <b>cont</b>ext.
  - **Semantic**: <b>spl</b>it <b>whe</b>re <b>mean</b>ing <b>chan</b>ges (<b>embed</b>ding <b>simil</b>arity), <b>bet</b>ter <b>coher</b>ence, <b>mo</b>re <b>co</b>st.
  - **No chunking** (<b>p</b>re-<b>chun</b>ked <b>fil</b>es), <b>o</b>r **custom chunking with a Lambda** (<b>e</b>.g., <b>LangC</b>hain/<b>Llama</b>Index <b>split</b>ters, <b>split</b>ting <b>b</b>y <b>head</b>ings/<b>sect</b>ions/<b>tab</b>le <b>ro</b>ws).
  - <b>Tra</b>de-<b>of</b>fs: <b>sma</b>ll <b>chu</b>nks = <b>prec</b>ise <b>b</b>ut <b>lo</b>se <b>cont</b>ext; <b>lar</b>ge = <b>cont</b>ext <b>b</b>ut <b>noi</b>sy <b>a</b>nd <b>tok</b>en-<b>cos</b>tly; <b>over</b>lap <b>prese</b>rves <b>conti</b>nuity.
- **Metadata extraction**: <b>att</b>ach <b>meta</b>data (<b>sou</b>rce, <b>tit</b>le, <b>aut</b>hor, <b>da</b>te, <b>depar</b>tment, <b>acc</b>ess <b>lev</b>el, <b>prod</b>uct) <b>v</b>ia **`.metadata.json` sidecar files** <b>i</b>n S3 <b>o</b>r <b>extra</b>cted <b>b</b>y <b>Lam</b>bda/LLM; <b>enab</b>les **metadata filtering** <b>a</b>t <b>que</b>ry <b>ti</b>me (<b>e</b>.g., <b>on</b>ly <b>docum</b>ents <b>f</b>or <b>th</b>is <b>ten</b>ant/<b>ye</b>ar) <b>a</b>nd <b>citat</b>ions.
- **Cleaning**: <b>rem</b>ove <b>boiler</b>plate (<b>head</b>ers/<b>foot</b>ers/<b>navig</b>ation), <b>ded</b>upe, <b>f</b>ix <b>enco</b>ding, <b>red</b>act PII <b>bef</b>ore <b>inde</b>xing, <b>ke</b>ep <b>tab</b>les <b>a</b>s <b>struc</b>tured <b>te</b>xt.
- **Exam triggers:** "<b>answ</b>ers <b>mi</b>ss <b>cont</b>ext <b>beca</b>use <b>chu</b>nks <b>c</b>ut <b>sect</b>ions <b>i</b>n <b>ha</b>lf" → **hierarchical/semantic chunking or larger overlap**. "<b>Use</b>rs <b>sho</b>uld <b>on</b>ly <b>retr</b>ieve <b>the</b>ir <b>depart</b>ment's <b>docum</b>ents" → **metadata + filtering**. "<b>Comp</b>lex PDFs <b>wi</b>th <b>tab</b>les <b>par</b>sed <b>poo</b>rly" → **FM-based parsing / Bedrock Data Automation**.

### Masking, redacting and anonymizing data (skill 1.2.8) 🆕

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
| **S3 Object Lambda** | <b>Red</b>act <b>o</b>n <b>re</b>ad |

- **Techniques**: <b>dr</b>op <b>colu</b>mns, **masking** (<b>part</b>ial), **hashing** (<b>o</b>ne-<b>w</b>ay, <b>sal</b>ted <b>t</b>o <b>res</b>ist <b>loo</b>kup), **tokenization** (<b>rever</b>sible <b>mapp</b>ing <b>i</b>n <b>a</b> <b>sec</b>ure <b>vau</b>lt), **generalization** (<b>a</b>ge → <b>a</b>ge <b>ba</b>nd, <b>z</b>ip → <b>reg</b>ion), **noise/differential privacy**, **synthetic data** <b>repla</b>cing <b>re</b>al <b>reco</b>rds, <b>k</b>-<b>anony</b>mity <b>che</b>cks.
- **Exam triggers:** "<b>rem</b>ove PII <b>fr</b>om <b>supp</b>ort <b>transc</b>ripts <b>bef</b>ore <b>trai</b>ning <b>a</b>n LLM" → **Comprehend/Transcribe PII redaction**. "<b>Ma</b>sk PII <b>colu</b>mns <b>i</b>n <b>a</b> <b>Gl</b>ue ETL <b>pipe</b>line" → **Glue sensitive data detection**. "<b>Whi</b>ch S3 <b>buck</b>ets <b>cont</b>ain PII?" → **Macie**.

### Preparing data for FM fine-tuning, continued pre-training and distillation (skill 1.2.9) 🆕 `[also: AIP]`

| <b>Customi</b>zation | <b>Da</b>ta <b>nee</b>ded | <b>Bedr</b>ock <b>for</b>mat (JSONL <b>i</b>n S3) |
|---|---|---|
| **Fine-tuning** (<b>super</b>vised) | **Labeled** <b>pro</b>mpt → <b>ide</b>al <b>resp</b>onse <b>pai</b>rs (<b>hund</b>reds <b>t</b>o <b>thous</b>ands, <b>hi</b>gh <b>qual</b>ity, <b>ta</b>sk-<b>spec</b>ific) | `{"prompt": "...", "completion": "..."}` <b>f</b>or <b>te</b>xt <b>mod</b>els; **conversational/Converse format** (`system`, `messages` <b>wi</b>th `user`/`assistant` <b>rol</b>es) <b>f</b>or <b>ch</b>at <b>mod</b>els <b>li</b>ke <b>No</b>va/<b>Cla</b>ude; <b>ima</b>ge-<b>te</b>xt <b>pai</b>rs <b>f</b>or <b>multi</b>modal |
| **Continued pre-training** | **Unlabeled** <b>dom</b>ain <b>te</b>xt (<b>lar</b>ge <b>vol</b>ume) <b>t</b>o <b>tea</b>ch <b>vocab</b>ulary/<b>knowl</b>edge | `{"input": "..."}` |
| **Distillation** | **Prompts** (<b>a</b>nd <b>optio</b>nally <b>invoc</b>ation <b>lo</b>gs); <b>t</b>he **teacher** <b>mod</b>el <b>gener</b>ates <b>respo</b>nses <b>us</b>ed <b>t</b>o <b>tra</b>in <b>a</b> <b>smal</b>ler **student** | <b>Prom</b>pts <b>i</b>n JSONL <b>o</b>r <b>produ</b>ction <b>invoc</b>ation <b>lo</b>gs |
| **Reinforcement fine-tuning** | <b>Prom</b>pts + <b>rew</b>ard <b>funct</b>ions/<b>grad</b>ers | <b>Mod</b>el-<b>spec</b>ific |

- **Dataset preparation steps**: <b>coll</b>ect <b>represe</b>ntative <b>exam</b>ples → <b>cle</b>an (<b>ded</b>upe, <b>rem</b>ove PII/<b>tox</b>ic <b>cont</b>ent, <b>f</b>ix <b>forma</b>tting) → <b>vali</b>date <b>sch</b>ema (<b>ea</b>ch <b>li</b>ne <b>val</b>id JSON <b>wi</b>th <b>requ</b>ired <b>ke</b>ys) → <b>resp</b>ect **token limits** <b>p</b>er <b>rec</b>ord <b>a</b>nd <b>rec</b>ord <b>cou</b>nts → <b>spl</b>it **training/validation** <b>fil</b>es → <b>sto</b>re <b>i</b>n S3 <b>wi</b>th KMS <b>encry</b>ption → <b>gra</b>nt <b>t</b>he <b>Bedr</b>ock <b>customi</b>zation **service role** <b>acc</b>ess.
- **SageMaker AI** <b>altern</b>atives: <b>fi</b>ne-<b>tu</b>ne <b>op</b>en <b>mod</b>els <b>wi</b>th **JumpStart** <b>o</b>r <b>cus</b>tom <b>trai</b>ning <b>scri</b>pts (<b>Hugg</b>ing <b>Fa</b>ce, <b>Param</b>eter-<b>Effic</b>ient <b>Fi</b>ne-<b>Tun</b>ing [PEFT]/<b>L</b>ow-<b>Ra</b>nk <b>Adapt</b>ation [<b>Lo</b>RA]), **SageMaker HyperPod** <b>f</b>or <b>lar</b>ge-<b>sca</b>le <b>trai</b>ning; **Amazon Nova customization** <b>reci</b>pes.
- **Exam triggers:** "<b>tea</b>ch <b>a</b> <b>mod</b>el <b>comp</b>any-<b>spec</b>ific <b>sty</b>le <b>f</b>or <b>supp</b>ort <b>repl</b>ies" → **fine-tuning with prompt/completion pairs**. "<b>Mod</b>el <b>does</b>n't <b>kn</b>ow <b>indu</b>stry <b>jar</b>gon; <b>lo</b>ts <b>o</b>f <b>unlab</b>eled <b>docum</b>ents" → **continued pre-training**. "<b>C</b>ut <b>co</b>st/<b>late</b>ncy <b>b</b>y <b>trai</b>ning <b>a</b> <b>smal</b>ler <b>mod</b>el <b>t</b>o <b>mim</b>ic <b>a</b> <b>lar</b>ge <b>o</b>ne" → **distillation**.

---

## Task 1.3: Validate data quality and manage bias

### Data quality validation (skill 1.3.1) `[also: DEA]`

- **AWS Glue Data Quality**: <b>rul</b>es <b>i</b>n **DQDL** (<b>Da</b>ta <b>Qual</b>ity <b>Defin</b>ition <b>Lang</b>uage), <b>e</b>.g., `Completeness "age" > 0.95`, `IsUnique "id"`, `ColumnValues "amount" between 0 and 10000`, `RowCount > 1000`, `ReferentialIntegrity`, <b>fresh</b>ness; **recommendations** <b>gener</b>ated <b>fr</b>om <b>da</b>ta <b>profi</b>ling; <b>eval</b>uate <b>o</b>n <b>Da</b>ta <b>Cata</b>log <b>tab</b>les <b>o</b>r **inside Glue ETL jobs** (<b>rou</b>te <b>b</b>ad <b>ro</b>ws, <b>fa</b>il <b>t</b>he <b>j</b>ob); **anomaly detection** <b>o</b>n <b>da</b>ta <b>stati</b>stics; <b>resu</b>lts <b>t</b>o <b>Cloud</b>Watch/<b>EventB</b>ridge.
- **AWS Glue DataBrew**: **data profiling** (<b>stati</b>stics, <b>miss</b>ing <b>val</b>ues, <b>distrib</b>utions, <b>correl</b>ations), **data quality rulesets** <b>valid</b>ated <b>i</b>n <b>prof</b>ile <b>jo</b>bs.
- **SageMaker Data Wrangler**: **Data Quality and Insights report** (<b>dupli</b>cates, <b>miss</b>ing <b>val</b>ues, <b>outl</b>iers, **target leakage**, <b>cla</b>ss <b>imbal</b>ance, <b>feat</b>ure <b>correl</b>ation), <b>qui</b>ck <b>mod</b>el.
- **SageMaker Model Monitor baselines** (<b>da</b>ta <b>qual</b>ity <b>constr</b>aints/<b>stati</b>stics <b>f</b>or <b>produ</b>ction <b>da</b>ta, <b>Dom</b>ain 4).
- **Deequ** (<b>op</b>en-<b>sou</b>rce <b>libr</b>ary <b>beh</b>ind <b>Gl</b>ue DQ) <b>i</b>n <b>Spa</b>rk <b>jo</b>bs.
- **Exam triggers:** "<b>st</b>op <b>t</b>he <b>pipe</b>line <b>wh</b>en > 5% <b>o</b>f <b>a</b> <b>col</b>umn <b>i</b>s <b>nu</b>ll" → **Glue Data Quality rule in the job**. "<b>Det</b>ect <b>tar</b>get <b>leak</b>age <b>bef</b>ore <b>trai</b>ning" → **Data Wrangler insights report**.

### Labeling and annotation (skill 1.3.2) `[also: AIF]`

- **Amazon SageMaker Ground Truth**: <b>mana</b>ged **labeling jobs** <b>wi</b>th **built-in task types** (<b>ima</b>ge <b>classif</b>ication, <b>boun</b>ding <b>box</b>es, <b>sema</b>ntic <b>segmen</b>tation, <b>te</b>xt <b>classif</b>ication, **named entity recognition**, <b>vid</b>eo <b>obj</b>ect <b>trac</b>king, 3D <b>poi</b>nt <b>clo</b>uds, <b>cus</b>tom <b>templ</b>ates); <b>workf</b>orces: **Amazon Mechanical Turk** (<b>pub</b>lic), **private workforce** (<b>yo</b>ur <b>emplo</b>yees; <b>requ</b>ired <b>f</b>or <b>sensi</b>tive <b>da</b>ta), **vendor** <b>workf</b>orces (AWS <b>Market</b>place); **automated data labeling (active learning)**: <b>a</b> <b>mod</b>el <b>lab</b>els <b>confi</b>dent <b>ite</b>ms, <b>hum</b>ans <b>lab</b>el <b>t</b>he <b>re</b>st (<b>low</b>er <b>co</b>st); **[annotation](00-ml-basics.md#labeling) consolidation** (<b>mult</b>iple <b>work</b>ers <b>p</b>er <b>it</b>em); <b>out</b>put **augmented manifest** <b>f</b>or <b>trai</b>ning; **label verification/adjustment** <b>jo</b>bs.
- **SageMaker Ground Truth Plus**: <b>ful</b>ly <b>mana</b>ged, <b>exp</b>ert <b>workf</b>orce <b>prov</b>ided <b>b</b>y AWS (<b>y</b>ou <b>ju</b>st <b>sub</b>mit <b>da</b>ta <b>a</b>nd <b>requir</b>ements).
- **Human feedback for GenAI**: <b>Gro</b>und <b>Tru</b>th <b>f</b>or <b>prefe</b>rence <b>da</b>ta/<b>Reinfor</b>cement <b>Lear</b>ning <b>fr</b>om <b>Hum</b>an <b>Feed</b>back (RLHF), <b>hum</b>an <b>evalu</b>ation <b>jo</b>bs (<b>Bedr</b>ock <b>mod</b>el <b>evalu</b>ation <b>wi</b>th <b>hum</b>an <b>work</b>ers), <b>Ama</b>zon <b>Augme</b>nted AI (A2I) <b>hum</b>an <b>rev</b>iew <b>loo</b>ps <b>f</b>or <b>l</b>ow-<b>confi</b>dence <b>predic</b>tions.
- **Exam triggers:** "<b>lab</b>el 100,000 <b>ima</b>ges <b>a</b>t <b>low</b>est <b>co</b>st" → **Ground Truth with automated labeling**. "<b>Sensi</b>tive <b>medi</b>cal <b>ima</b>ges <b>mu</b>st <b>b</b>e <b>labe</b>led <b>on</b>ly <b>b</b>y <b>o</b>ur <b>sta</b>ff" → **private workforce**. "<b>Don</b>'t <b>wa</b>nt <b>t</b>o <b>man</b>age <b>labe</b>lers <b>a</b>t <b>a</b>ll" → **Ground Truth Plus**.

### Identifying and mitigating bias (skills 1.3.3, 1.3.4) `[also: AIF]`

- **Amazon SageMaker Clarify** (<b>p</b>re-<b>trai</b>ning <b>bi</b>as <b>metr</b>ics <b>o</b>n <b>t</b>he <b>data</b>set, <b>bef</b>ore <b>trai</b>ning): <b>cho</b>ose <b>t</b>he **facet** (<b>sensi</b>tive <b>attri</b>bute) <b>a</b>nd <b>lab</b>el:
  - **Class Imbalance (CI)**: <b>i</b>s <b>o</b>ne <b>fac</b>et <b>gro</b>up <b>und</b>er-<b>repres</b>ented?
  - **Difference in Proportions of Labels (DPL)**: <b>d</b>o <b>gro</b>ups <b>g</b>et <b>posi</b>tive <b>lab</b>els <b>a</b>t <b>diffe</b>rent <b>rat</b>es?
  - **Kullback-Leibler divergence (KL) divergence (KL)**, **Jensen-Shannon (JS)**, **Lp-norm (LP)**, **Total Variation Distance (TVD)**, **Kolmogorov-Smirnov (KS)**: <b>differ</b>ences <b>i</b>n <b>lab</b>el <b>distrib</b>utions <b>betw</b>een <b>gro</b>ups.
  - **Conditional Demographic Disparity (CDD)**: <b>dispa</b>rity <b>contro</b>lling <b>f</b>or <b>a</b> <b>gro</b>up/<b>str</b>ata <b>vari</b>able.
  - (<b>Po</b>st-<b>trai</b>ning <b>bi</b>as <b>metr</b>ics <b>su</b>ch <b>a</b>s **Difference in Positive Proportions in Predicted Labels [DPPL]**, **disparate impact [DI]**, <b>diffe</b>rence <b>i</b>n <b>rec</b>all/<b>preci</b>sion/<b>accu</b>racy, <b>a</b>nd **explainability** <b>wi</b>th [<b>SHap</b>ley <b>Addi</b>tive <b>exPlan</b>ations [SHAP]](00-ml-basics.md#shap) <b>a</b>re <b>i</b>n <b>Dom</b>ain 2/4.)
  - <b>Ru</b>ns <b>a</b>s <b>a</b> **Clarify processing job** (<b>o</b>r <b>ins</b>ide <b>Da</b>ta <b>Wran</b>gler/<b>Pipel</b>ines); <b>repo</b>rts <b>i</b>n <b>Stu</b>dio.
- **Mitigation techniques**: <b>coll</b>ect <b>mo</b>re <b>represe</b>ntative <b>da</b>ta, **stratified dataset splitting** (<b>ke</b>ep <b>gro</b>up/<b>lab</b>el <b>propor</b>tions <b>i</b>n <b>tra</b>in/<b>v</b>al/<b>te</b>st), **shuffling** (<b>avo</b>id <b>ord</b>er <b>effe</b>cts, <b>e</b>.g., <b>da</b>ta <b>sor</b>ted <b>b</b>y <b>da</b>te <b>o</b>r <b>cla</b>ss), **augmentation** <b>o</b>f <b>und</b>er-<b>repres</b>ented <b>gro</b>ups, **resampling/reweighting**, <b>remo</b>ving <b>pro</b>xy <b>feat</b>ures (<b>z</b>ip <b>co</b>de <b>a</b>s <b>pro</b>xy <b>f</b>or <b>ra</b>ce) <b>caref</b>ully, <b>bala</b>nced <b>labe</b>ling <b>instru</b>ctions.
- **Multimodal bias (skill 1.3.4)**: <b>meas</b>ure <b>represe</b>ntation <b>acr</b>oss **numeric** <b>fac</b>ets (<b>a</b>ge <b>bi</b>ns), **text** (<b>demogr</b>aphic <b>ter</b>ms, <b>lang</b>uage/<b>dial</b>ect <b>cove</b>rage, <b>senti</b>ment <b>b</b>y <b>gro</b>up; <b>Compr</b>ehend <b>t</b>o <b>t</b>ag), **images** (<b>sk</b>in <b>to</b>ne, <b>gen</b>der, <b>ligh</b>ting, <b>ang</b>les: <b>Rekogn</b>ition <b>lab</b>els/<b>attri</b>butes <b>t</b>o <b>prof</b>ile, <b>th</b>en <b>rebal</b>ance <b>o</b>r <b>augm</b>ent), <b>a</b>nd <b>eval</b>uate <b>mod</b>el <b>perfor</b>mance <b>p</b>er <b>gro</b>up; <b>Bedr</b>ock <b>mod</b>el <b>evalu</b>ation <b>incl</b>udes <b>bi</b>as/<b>robus</b>tness <b>data</b>sets <b>f</b>or FMs.
- **Exam triggers:** "<b>che</b>ck <b>i</b>f <b>lo</b>an <b>appr</b>oval <b>lab</b>els <b>dif</b>fer <b>b</b>y <b>gen</b>der <b>bef</b>ore <b>trai</b>ning" → **Clarify pre-training bias (DPL)**. "<b>Data</b>set <b>sor</b>ted <b>b</b>y <b>cla</b>ss <b>cau</b>ses <b>po</b>or <b>valid</b>ation" → **shuffle**. "<b>Valid</b>ation <b>s</b>et <b>lac</b>ks <b>ra</b>re <b>cla</b>ss" → **stratified split**.

### Class imbalance (skill 1.3.5)

| <b>Da</b>ta <b>ty</b>pe | <b>Techn</b>iques |
|---|---|
| **Numeric/tabular** | **Oversampling** (<b>ran</b>dom, **Synthetic Minority Over-sampling Technique [SMOTE]**/ADASYN <b>synth</b>etic <b>poi</b>nts), **undersampling** <b>majo</b>rity, **class weights** (<b>e</b>.g., <b>XGBo</b>ost `scale_pos_weight`), <b>thres</b>hold <b>tun</b>ing, [<b>ense</b>mble](00-ml-basics.md#ensembles) <b>meth</b>ods |
| **Text** | <b>Augmen</b>tation (<b>ba</b>ck-<b>transl</b>ation, <b>parap</b>hrase, <b>syno</b>nym <b>replac</b>ement, LLM-<b>gener</b>ated <b>synth</b>etic <b>exam</b>ples), <b>oversa</b>mpling, <b>weig</b>hted <b>lo</b>ss |
| **Images** | <b>Augmen</b>tation (<b>fl</b>ip, <b>rot</b>ate, <b>cr</b>op, <b>col</b>or <b>jit</b>ter, <b>noi</b>se), <b>synth</b>etic <b>ima</b>ges, <b>oversa</b>mpling, <b>weig</b>hted <b>lo</b>ss, <b>foc</b>al <b>lo</b>ss |
| **Evaluation** | <b>U</b>se **precision, recall, F1, PR-AUC**, <b>p</b>er-<b>cla</b>ss <b>metr</b>ics, <b>n</b>ot <b>accu</b>racy |

- **Exam triggers:** "<b>fra</b>ud <b>i</b>s 0.5% <b>o</b>f <b>da</b>ta; <b>mod</b>el <b>pred</b>icts <b>a</b>ll <b>n</b>on-<b>fra</b>ud" → **SMOTE/oversample + class weights + recall/F1/PR-AUC**. "<b>XGBo</b>ost <b>wi</b>th <b>imbal</b>anced <b>bin</b>ary <b>lab</b>els" → **`scale_pos_weight`**.

### Validating AI training data integrity (skill 1.3.6) 🆕 `[also: AIP]`

- **Prompt-response pair validation**: <b>sch</b>ema <b>che</b>cks (<b>val</b>id JSONL, <b>requ</b>ired <b>ke</b>ys, <b>rol</b>es <b>alter</b>nate <b>corre</b>ctly), <b>len</b>gth/<b>tok</b>en <b>lim</b>its, **no empty or truncated responses**, <b>consis</b>tency (<b>resp</b>onse <b>actu</b>ally <b>answ</b>ers <b>pro</b>mpt), <b>dedupli</b>cation (<b>exa</b>ct <b>a</b>nd <b>ne</b>ar-<b>dupli</b>cate), <b>lab</b>el/<b>for</b>mat <b>consis</b>tency, <b>n</b>o <b>leak</b>age <b>o</b>f <b>evalu</b>ation <b>prom</b>pts <b>in</b>to <b>trai</b>ning, <b>corr</b>ect <b>lang</b>uage.
- **Content safety screening**: <b>det</b>ect <b>tox</b>ic, <b>hate</b>ful, <b>sex</b>ual, <b>viol</b>ent <b>cont</b>ent (<b>Compr</b>ehend <b>toxi</b>city <b>detec</b>tion, **Bedrock Guardrails `ApplyGuardrail`** <b>ov</b>er <b>ea</b>ch <b>rec</b>ord, <b>Rekogn</b>ition <b>cont</b>ent <b>moder</b>ation <b>f</b>or <b>ima</b>ges), <b>rem</b>ove **PII/PHI** (<b>Compr</b>ehend, <b>Mac</b>ie), <b>rem</b>ove <b>copyri</b>ghted/<b>lice</b>nsed-<b>restr</b>icted <b>mate</b>rial, <b>che</b>ck <b>f</b>or **data poisoning** (<b>malic</b>ious/<b>inje</b>cted <b>exam</b>ples, <b>back</b>door <b>trig</b>gers).
- **Quality scoring**: **[LLM-as-a-judge](00-ml-basics.md#nlp-and-generation-metrics)** <b>t</b>o <b>ra</b>te <b>exam</b>ples, <b>hum</b>an <b>sp</b>ot <b>che</b>cks (<b>Gro</b>und <b>Tru</b>th), <b>autom</b>ated <b>rul</b>es <b>i</b>n <b>Gl</b>ue <b>Da</b>ta <b>Qual</b>ity/<b>Lam</b>bda.
- **Provenance**: <b>tra</b>ck <b>data</b>set <b>vers</b>ions <b>a</b>nd <b>sour</b>ces (S3 <b>versi</b>oning, <b>line</b>age <b>i</b>n <b>SageM</b>aker/<b>MLf</b>low).
- **Exam triggers:** "<b>ens</b>ure <b>t</b>he <b>fi</b>ne-<b>tun</b>ing <b>data</b>set <b>h</b>as <b>n</b>o <b>tox</b>ic <b>o</b>r PII <b>cont</b>ent" → **Guardrails/Comprehend screening + PII redaction**. "<b>Ma</b>ny <b>trai</b>ning <b>reco</b>rds <b>a</b>re <b>malfo</b>rmed" → **schema validation** <b>bef</b>ore <b>t</b>he <b>j</b>ob.

### Cleaning data (skill 1.3.7) 🆕

- **Outliers**: <b>det</b>ect <b>wi</b>th <b>z</b>-<b>sco</b>re (|<b>z</b>| > 3), IQR <b>ru</b>le (<b>bel</b>ow Q1 − 1.5×IQR <b>o</b>r <b>abo</b>ve Q3 + 1.5×IQR), **Random Cut Forest** (<b>SageM</b>aker <b>bui</b>lt-<b>i</b>n <b>anom</b>aly <b>detec</b>tion), <b>visuali</b>zations; <b>tre</b>at <b>b</b>y <b>capp</b>ing/<b>winsor</b>izing, <b>l</b>og <b>trans</b>form, <b>remo</b>val (<b>i</b>f <b>err</b>ors), <b>o</b>r <b>ke</b>ep (<b>i</b>f <b>re</b>al <b>ra</b>re <b>eve</b>nts, <b>e</b>.g., <b>fra</b>ud).
- **Missing data imputation**: <b>dr</b>op <b>ro</b>ws/<b>colu</b>mns (<b>i</b>f <b>f</b>ew/<b>usel</b>ess), **mean/median** (<b>nume</b>ric; <b>med</b>ian <b>f</b>or <b>ske</b>wed), **mode** (<b>catego</b>rical), <b>cons</b>tant + <b>miss</b>ing-<b>indic</b>ator <b>col</b>umn, **k-NN** <b>o</b>r <b>mod</b>el-<b>bas</b>ed <b>imput</b>ation, <b>forw</b>ard/<b>back</b>ward <b>fi</b>ll (<b>ti</b>me <b>ser</b>ies).
- **Deduplication**: <b>exa</b>ct <b>dupli</b>cates (<b>ha</b>sh <b>ro</b>ws), <b>fuz</b>zy <b>matc</b>hing (**Glue FindMatches** ML <b>trans</b>form, <b>Data</b>Brew), <b>ne</b>ar-<b>dupli</b>cate <b>te</b>xt (<b>MinH</b>ash/<b>embed</b>dings <b>simil</b>arity); <b>ded</b>upe **before** <b>split</b>ting <b>t</b>o <b>avo</b>id <b>tra</b>in/<b>te</b>st <b>contami</b>nation.
- **Other**: <b>f</b>ix <b>typ</b>es/<b>uni</b>ts/<b>form</b>ats, <b>standa</b>rdize <b>categ</b>ories ("NY" <b>v</b>s "<b>N</b>ew <b>Yo</b>rk"), <b>rem</b>ove <b>corr</b>upt <b>fil</b>es/<b>ima</b>ges, <b>corr</b>ect <b>lab</b>el <b>noi</b>se.
- **Tools**: <b>Data</b>Brew, <b>Da</b>ta <b>Wran</b>gler, <b>Gl</b>ue (<b>FindMa</b>tches, <b>trans</b>forms), <b>Proce</b>ssing <b>jo</b>bs (<b>pan</b>das/<b>Spa</b>rk), <b>Gl</b>ue <b>Da</b>ta <b>Qual</b>ity <b>t</b>o <b>ver</b>ify.
- **Exam triggers:** "<b>dupli</b>cate <b>cust</b>omer <b>reco</b>rds <b>wi</b>th <b>slig</b>htly <b>diffe</b>rent <b>spell</b>ings" → **Glue FindMatches**. "<b>Ske</b>wed <b>nume</b>ric <b>feat</b>ure <b>wi</b>th <b>miss</b>ing <b>val</b>ues" → **median imputation**.

---

## Gotchas and exam traps

- **File mode** <b>downl</b>oads <b>every</b>thing <b>fir</b>st; **Pipe/FastFile** <b>str</b>eam; **FSx for Lustre** <b>fast</b>est <b>repe</b>ated <b>rea</b>ds.
- <b>F</b>it <b>scal</b>ers/<b>enco</b>ders <b>o</b>n **training data only**; <b>avo</b>id **leakage**; <b>jo</b>in <b>feat</b>ures **point-in-time**.
- <b>Tr</b>ee <b>mod</b>els <b>don</b>'t <b>ne</b>ed <b>scal</b>ing; <b>k</b>-<b>mea</b>ns/<b>k</b>-NN/<b>neu</b>ral <b>ne</b>ts <b>d</b>o.
- **Accuracy** <b>i</b>s <b>misle</b>ading <b>wi</b>th <b>imbal</b>ance → <b>preci</b>sion/<b>rec</b>all/F1/PR-AUC.
- <b>Feat</b>ure <b>Sto</b>re: **online** = <b>lat</b>est <b>val</b>ues, <b>m</b>s; **offline** = <b>hist</b>ory <b>i</b>n S3 <b>f</b>or <b>trai</b>ning.
- <b>Vec</b>tor <b>ind</b>ex **dimension** <b>mu</b>st <b>equ</b>al <b>t</b>he <b>embed</b>ding <b>mode</b>l's <b>out</b>put; <b>chan</b>ging <b>embed</b>ding <b>mod</b>els <b>mea</b>ns <b>r</b>e-<b>embed</b>ding.
- **JSONL** <b>f</b>or <b>Bedr</b>ock <b>customi</b>zation; <b>fi</b>ne-<b>tun</b>ing = <b>labe</b>led <b>pai</b>rs; <b>conti</b>nued <b>p</b>re-<b>trai</b>ning = <b>unlab</b>eled <b>te</b>xt; <b>distil</b>lation = <b>teac</b>her → <b>stud</b>ent.
- **Macie** <b>fin</b>ds PII <b>i</b>n S3; **Comprehend** <b>reda</b>cts PII <b>i</b>n <b>te</b>xt; **Glue** <b>sensi</b>tive <b>da</b>ta <b>detec</b>tion <b>i</b>n ETL.
- **Clarify** <b>p</b>re-<b>trai</b>ning <b>bi</b>as (CI, DPL) <b>us</b>es <b>t</b>he <b>data</b>set, <b>n</b>o <b>mod</b>el <b>nee</b>ded.
- **Ground Truth** <b>autom</b>ated <b>labe</b>ling = <b>act</b>ive <b>lear</b>ning; **private workforce** <b>f</b>or <b>sensi</b>tive <b>da</b>ta; **Plus** = AWS-<b>mana</b>ged <b>workf</b>orce.
- <b>Ded</b>upe <b>bef</b>ore <b>split</b>ting.

## Quick-recall summary

- **Collect/store**: S3 (+ <b>inp</b>ut <b>mod</b>es <b>Fi</b>le/<b>Pi</b>pe/<b>Fast</b>File, <b>F</b>Sx <b>f</b>or <b>Lus</b>tre, EFS), RDS/<b>Dyna</b>moDB/<b>OpenS</b>earch <b>extr</b>acts, <b>stor</b>age <b>b</b>y <b>co</b>st/<b>perfor</b>mance/<b>compl</b>iance, <b>stre</b>ams (<b>Kine</b>sis <b>Da</b>ta <b>Stre</b>ams [KDS], <b>Fire</b>hose, <b>Fli</b>nk, MSK, <b>Kine</b>sis <b>Vid</b>eo <b>Stre</b>ams [KVS]), <b>form</b>ats (<b>Parq</b>uet, JSONL, CSV, <b>Reco</b>rdIO), <b>mer</b>ges (<b>Gl</b>ue, <b>Spa</b>rk, <b>Da</b>ta <b>Wran</b>gler), <b>vec</b>tor <b>sto</b>res (<b>OpenS</b>earch, <b>pgve</b>ctor, S3 <b>Vect</b>ors, <b>Memo</b>ryDB), <b>multi</b>modal <b>inges</b>tion (<b>Text</b>ract, <b>Trans</b>cribe, <b>Rekogn</b>ition, <b>Bedr</b>ock <b>Da</b>ta <b>Autom</b>ation [BDA], <b>Healt</b>hLake), <b>Feat</b>ure <b>Sto</b>re.
- **Transform**: <b>Gl</b>ue, <b>Data</b>Brew, EMR <b>Spa</b>rk, <b>Da</b>ta <b>Wran</b>gler, <b>Proce</b>ssing <b>jo</b>bs, <b>Lam</b>bda/<b>Fli</b>nk <b>f</b>or <b>stre</b>ams, <b>feat</b>ure <b>engine</b>ering <b>techn</b>iques, <b>embed</b>dings, <b>tokeni</b>zation/<b>augmen</b>tation, RAG <b>chun</b>king + <b>meta</b>data, PII <b>mask</b>ing <b>too</b>ls, FM <b>customi</b>zation <b>data</b>sets.
- **Validate**: <b>Gl</b>ue <b>Da</b>ta <b>Qual</b>ity (DQDL), <b>Data</b>Brew <b>profi</b>ling, <b>Da</b>ta <b>Wran</b>gler <b>insi</b>ghts, <b>Gro</b>und <b>Tru</b>th <b>labe</b>ling, <b>Clar</b>ify <b>bi</b>as <b>metr</b>ics + <b>mitig</b>ation, <b>imbal</b>ance <b>techn</b>iques, <b>trai</b>ning <b>da</b>ta <b>integ</b>rity <b>a</b>nd <b>saf</b>ety <b>scree</b>ning, <b>clea</b>ning (<b>outl</b>iers, <b>imput</b>ation, <b>ded</b>up).
