# Domain 3: Deployment and Orchestration of ML and AI Workflows (24%)

> 🔰 **Self-contained.** <b>Th</b>is <b>fi</b>le <b>expl</b>ains <b>eve</b>ry <b>serv</b>ice <b>a</b>nd ML <b>conc</b>ept <b>fr</b>om <b>ze</b>ro: <b>wh</b>at <b>i</b>t <b>i</b>s <b>i</b>n <b>pla</b>in <b>Engl</b>ish, <b>w</b>hy <b>i</b>t <b>exi</b>sts, <b>h</b>ow <b>i</b>t <b>wor</b>ks, <b>h</b>ow <b>t</b>o <b>cho</b>ose, <b>a</b>nd <b>t</b>he <b>ex</b>am <b>tra</b>ps. <b>Y</b>ou <b>d</b>o <b>n</b>ot <b>ne</b>ed <b>pri</b>or AWS <b>assoc</b>iate <b>o</b>r ML <b>knowl</b>edge. <b>Eve</b>ry <b>abbrev</b>iation <b>i</b>s <b>spel</b>led <b>o</b>ut <b>o</b>n <b>fir</b>st <b>u</b>se <b>a</b>nd <b>lis</b>ted <b>i</b>n <b>t</b>he [<b>glos</b>sary](00-abbreviations-glossary.md); [<b>t</b>he <b>bas</b>ics <b>pa</b>ge](00-ml-basics.md) <b>i</b>s <b>a</b>n <b>opti</b>onal <b>dee</b>per <b>refer</b>ence.

> **About 12 of the 50 scored questions.**
>
> <b>Tes</b>ts <b>whet</b>her <b>y</b>ou <b>c</b>an <b>cho</b>ose <b>whe</b>re <b>a</b>nd <b>h</b>ow <b>mod</b>els <b>r</b>un (<b>endpo</b>ints, <b>bat</b>ch, [<b>serve</b>rless](00-ml-basics.md#inference-modes), <b>Found</b>ation <b>Mod</b>els [FMs], <b>age</b>nts, [<b>Retri</b>eval-<b>Augme</b>nted <b>Gener</b>ation [RAG]](00-<b>m</b>l-<b>bas</b>ics.<b>m</b>d#<b>r</b>ag)), <b>provi</b>sion <b>a</b>nd <b>sca</b>le <b>th</b>at <b>infrast</b>ructure (<b>inclu</b>ding [<b>Grap</b>hics <b>Proce</b>ssing <b>Uni</b>ts [GPUs]](00-<b>m</b>l-<b>bas</b>ics.<b>m</b>d#<b>g</b>pu-<b>accele</b>rators-<b>a</b>nd-<b>inst</b>ance-<b>fami</b>lies), <b>Virt</b>ual <b>Priv</b>ate <b>Clo</b>uds [VPCs], <b>conta</b>iners, <b>knowl</b>edge <b>bas</b>es), <b>a</b>nd <b>auto</b>mate <b>every</b>thing <b>wi</b>th [MLOps](00-ml-basics.md#mlops) <b>pipel</b>ines <b>a</b>nd <b>Conti</b>nuous <b>Integr</b>ation / <b>Conti</b>nuous <b>Deli</b>very (CI/CD).
>
> <b>Ta</b>gs <b>li</b>ke `[also: DOP]` <b>ma</b>rk <b>mate</b>rial <b>y</b>ou <b>m</b>et <b>i</b>n <b>anot</b>her <b>ex</b>am. <b>I</b>t <b>i</b>s <b>sti</b>ll <b>cove</b>red <b>i</b>n <b>fu</b>ll <b>he</b>re.

## Table of contents

- [<b>Ex</b>am <b>tas</b>ks <b>a</b>nd <b>ski</b>lls](#exam-tasks-and-skills)
- [<b>Ta</b>sk 3.1: <b>Man</b>age <b>deplo</b>yment <b>infrast</b>ructure](#task-31-manage-deployment-infrastructure)
- [<b>Ta</b>sk 3.2: <b>Provi</b>sion <b>a</b>nd <b>confi</b>gure <b>resou</b>rces](#task-32-provision-and-configure-resources)
- [<b>Ta</b>sk 3.3: <b>Orchest</b>ration <b>a</b>nd CI/CD <b>f</b>or MLOps](#task-33-orchestration-and-cicd-for-mlops)
- [<b>Gotc</b>has <b>a</b>nd <b>ex</b>am <b>tra</b>ps](#gotchas-and-exam-traps)
- [<b>Qui</b>ck-<b>rec</b>all <b>summ</b>ary](#quick-recall-summary)

## Exam tasks and skills

> <b>Summa</b>rized <b>fr</b>om <b>t</b>he <b>offi</b>cial MLA-C02 <b>ex</b>am <b>gui</b>de. <b>Exa</b>ct <b>word</b>ing: https://docs.aws.amazon.com/aws-certification/latest/machine-learning-engineer-associate-02/machine-learning-engineer-associate-02.html

### Task 3.1: Manage deployment infrastructure for ML and AI model types
- **3.1.1** <b>Sel</b>ect <b>comp</b>ute <b>enviro</b>nments <b>a</b>nd <b>deplo</b>yment <b>targ</b>ets.
- **3.1.2** <b>Sel</b>ect <b>orchest</b>rators <b>a</b>nd <b>mul</b>ti-<b>mod</b>el <b>o</b>r <b>mul</b>ti-<b>conta</b>iner <b>deplo</b>yment <b>strat</b>egies.
- **3.1.3** <b>Sel</b>ect [<b>infer</b>ence](00-ml-basics.md#machine-learning) <b>strat</b>egies (<b>re</b>al-<b>ti</b>me, <b>bat</b>ch).
- **3.1.4** 🆕 <b>Sel</b>ect <b>Found</b>ation <b>Mod</b>el (FM) <b>deplo</b>yment <b>opti</b>ons.
- **3.1.5** 🆕 <b>Dep</b>loy <b>mod</b>els <b>bui</b>lt <b>outs</b>ide <b>Ama</b>zon <b>W</b>eb <b>Serv</b>ices [AWS] (SageMaker <b>Artif</b>icial <b>Intell</b>igence [AI], <b>Bedr</b>ock <b>Cus</b>tom <b>Mod</b>el <b>Imp</b>ort).
- **3.1.6** 🆕 <b>Dep</b>loy <b>a</b>nd <b>confi</b>gure <b>age</b>nts (<b>tas</b>ks, <b>to</b>ol/<b>serv</b>ice <b>integr</b>ation, <b>age</b>nt <b>communi</b>cation <b>proto</b>cols).
- **3.1.7** 🆕 <b>Confi</b>gure FM <b>deplo</b>yment, <b>mod</b>el <b>host</b>ing <b>a</b>nd <b>reso</b>urce <b>alloc</b>ation.
- **3.1.8** 🆕 <b>App</b>ly RAG <b>configu</b>rations (<b>retri</b>eval <b>strat</b>egies, [<b>reran</b>king](00-ml-basics.md#reranking)).

### Task 3.2: Provision and configure resources for ML and AI workloads
- **3.2.1** <b>Bala</b>nce <b>o</b>n-<b>dem</b>and <b>v</b>s <b>provis</b>ioned <b>resou</b>rces <b>f</b>or <b>perfor</b>mance <b>a</b>nd <b>co</b>st.
- **3.2.2** <b>Auto</b>mate <b>comp</b>ute <b>provis</b>ioning <b>wi</b>th <b>communi</b>cation <b>betw</b>een <b>sta</b>cks <b>a</b>nd <b>orchest</b>ration <b>serv</b>ices.
- **3.2.3** <b>Bui</b>ld <b>a</b>nd <b>main</b>tain <b>conta</b>iners <b>f</b>or <b>Mach</b>ine <b>Lear</b>ning (ML) <b>a</b>nd AI.
- **3.2.4** <b>Confi</b>gure SageMaker AI <b>endpo</b>ints <b>wit</b>hin VPCs.
- **3.2.5** <b>Dep</b>loy <b>a</b>nd <b>ho</b>st <b>mod</b>els <b>programm</b>atically (SageMaker <b>Pyt</b>hon <b>Soft</b>ware <b>Develo</b>pment <b>K</b>it [SDK], <b>Comm</b>and <b>Li</b>ne <b>Inter</b>face [CLI], Boto3).
- **3.2.6** <b>Sel</b>ect <b>metr</b>ics <b>f</b>or <b>au</b>to <b>scal</b>ing.
- **3.2.7** 🆕 <b>Cre</b>ate <b>a</b>nd <b>man</b>age <b>Bedr</b>ock <b>knowl</b>edge <b>bas</b>es (<b>vec</b>tor <b>sto</b>re <b>configu</b>ration, <b>docu</b>ment <b>inde</b>xing, <b>retri</b>eval <b>optimi</b>zation).
- **3.2.8** 🆕 <b>Imple</b>ment <b>retri</b>eval <b>pipel</b>ines.
- **3.2.9** 🆕 <b>Imple</b>ment <b>age</b>nt <b>sta</b>te <b>manag</b>ement.
- **3.2.10** 🆕 <b>Imple</b>ment AI-<b>spec</b>ific <b>Grap</b>hics <b>Proce</b>ssing <b>Un</b>it (GPU) <b>reso</b>urce <b>scal</b>ing.
- **3.2.11** 🆕 <b>Dep</b>loy [<b>agen</b>tic](00-ml-basics.md#ai-agents) <b>work</b>flow <b>infrast</b>ructure.

### Task 3.3: Automated orchestration and CI/CD for MLOps and AI
- **3.3.1** <b>Autom</b>ated <b>deplo</b>yment <b>strat</b>egies <b>a</b>nd <b>roll</b>back.
- **3.3.2** <b>Confi</b>gure <b>a</b>nd <b>troubl</b>eshoot CodeBuild, CodeCommit, CodeDeploy, CodePipeline, CodeConnections.
- **3.3.3** <b>Confi</b>gure <b>trai</b>ning <b>a</b>nd <b>infer</b>ence <b>jo</b>bs.
- **3.3.4** <b>Autom</b>ated <b>test</b>ing <b>i</b>n CI/CD <b>f</b>or ML <b>a</b>nd AI.
- **3.3.5** <b>Bui</b>ld <b>mecha</b>nisms <b>t</b>o <b>retr</b>ain <b>mod</b>els.
- **3.3.6** <b>Man</b>age <b>mod</b>el <b>vers</b>ions (SageMaker [<b>Mod</b>el <b>Regi</b>stry](00-ml-basics.md#model-registry), MLflow).
- **3.3.7** 🆕 <b>Man</b>age <b>prom</b>pts (<b>Bedr</b>ock <b>Pro</b>mpt <b>Manag</b>ement).
- **3.3.8** 🆕 <b>Autom</b>ated <b>age</b>nt <b>deplo</b>yment <b>pipel</b>ines <b>a</b>nd <b>age</b>nt <b>vers</b>ion <b>manag</b>ement.
- **3.3.9** 🆕 AI <b>mod</b>el <b>test</b>ing <b>frame</b>works, <b>inclu</b>ding <b>pro</b>mpt <b>test</b>ing.
- **3.3.10** 🆕 FM <b>deplo</b>yment <b>autom</b>ation <b>wi</b>th <b>fi</b>ne-<b>tun</b>ed <b>mod</b>el <b>versi</b>oning.
- **3.3.11** 🆕 <b>Pipe</b>line <b>orchest</b>ration <b>f</b>or RAG <b>upda</b>tes <b>a</b>nd <b>knowl</b>edge <b>ba</b>se <b>refr</b>esh <b>cyc</b>les.

---

## Task 3.1: Manage deployment infrastructure

> **Why this task exists.** <b>A</b> <b>trai</b>ned <b>mod</b>el <b>i</b>s <b>ju</b>st <b>a</b> <b>fi</b>le <b>unt</b>il <b>somet</b>hing <b>ser</b>ves <b>i</b>t. *<b>Deplo</b>yment* <b>mea</b>ns <b>putt</b>ing <b>t</b>he <b>mod</b>el <b>whe</b>re <b>applic</b>ations <b>c</b>an <b>se</b>nd <b>i</b>t <b>da</b>ta <b>a</b>nd <b>g</b>et <b>predic</b>tions <b>ba</b>ck. <b>T</b>he <b>chall</b>enge: <b>pi</b>ck <b>t</b>he <b>host</b>ing <b>sty</b>le <b>th</b>at <b>matc</b>hes <b>yo</b>ur <b>traf</b>fic, <b>payl</b>oad <b>si</b>ze, <b>late</b>ncy <b>ne</b>ed <b>a</b>nd <b>bud</b>get, <b>th</b>en <b>r</b>un <b>i</b>t <b>reli</b>ably.

### Compute environments and deployment targets (skill 3.1.1)

**Key words first.**
- **Inference** = <b>usi</b>ng <b>a</b> <b>trai</b>ned <b>mod</b>el <b>t</b>o <b>ma</b>ke <b>predic</b>tions <b>o</b>n <b>n</b>ew <b>da</b>ta.
- <b>A</b>n **endpoint** <b>i</b>s <b>a</b> <b>netw</b>ork <b>addr</b>ess <b>th</b>at <b>applic</b>ations <b>ca</b>ll <b>t</b>o <b>g</b>et <b>a</b> <b>predi</b>ction (<b>li</b>ke <b>a</b> <b>resta</b>urant's <b>ord</b>er <b>win</b>dow).
- **Cold start** = <b>t</b>he <b>del</b>ay <b>wh</b>en <b>a</b> <b>serv</b>ice <b>th</b>at <b>w</b>as <b>id</b>le <b>h</b>as <b>t</b>o <b>sp</b>in <b>u</b>p <b>resou</b>rces <b>bef</b>ore <b>i</b>t <b>c</b>an <b>ans</b>wer.
- **Scale to zero** = <b>n</b>o <b>insta</b>nces <b>runn</b>ing (<b>a</b>nd <b>n</b>o <b>bi</b>ll) <b>wh</b>en <b>the</b>re's <b>n</b>o <b>traf</b>fic.

**The core question: what does your traffic look like?** <b>Cons</b>tant <b>a</b>nd <b>late</b>ncy-<b>sensi</b>tive? <b>Occas</b>ional? <b>Hu</b>ge <b>fil</b>es? <b>Who</b>le <b>data</b>sets <b>overn</b>ight? <b>Ea</b>ch <b>ans</b>wer <b>poi</b>nts <b>t</b>o <b>a</b> <b>diffe</b>rent <b>tar</b>get.

**How each target works:**
- **SageMaker AI real-time endpoint**: <b>alw</b>ays-<b>o</b>n <b>insta</b>nces <b>beh</b>ind <b>a</b> <b>sta</b>ble <b>addr</b>ess; <b>answ</b>ers <b>i</b>n <b>millis</b>econds. <b>Requ</b>est <b>payl</b>oad <b>u</b>p <b>t</b>o 6 MB <b>a</b>nd 60 <b>s</b> <b>proce</b>ssing <b>ti</b>me <b>p</b>er <b>requ</b>est (<b>u</b>se <b>asy</b>nc <b>f</b>or <b>big</b>ger/<b>lon</b>ger).
- **SageMaker AI serverless inference**: <b>n</b>o <b>insta</b>nces <b>t</b>o <b>man</b>age; AWS <b>spi</b>ns <b>capa</b>city <b>u</b>p <b>o</b>n <b>dem</b>and. <b>Acce</b>pts **cold starts**; <b>mem</b>ory 1–6 GB, <b>a</b> <b>m</b>ax <b>concur</b>rency <b>p</b>er <b>endp</b>oint; **no GPUs**; <b>p</b>ay <b>p</b>er <b>u</b>se.
- **SageMaker AI asynchronous inference**: <b>requ</b>ests <b>g</b>o <b>in</b>to <b>a</b> <b>que</b>ue <b>a</b>nd <b>a</b>re <b>proce</b>ssed <b>o</b>ne <b>b</b>y <b>o</b>ne. <b>Payl</b>oads <b>u</b>p <b>t</b>o **1 GB**, <b>proce</b>ssing <b>u</b>p <b>t</b>o **1 hour**, **scale to zero** <b>wh</b>en <b>id</b>le; <b>resu</b>lts <b>a</b>re <b>writ</b>ten <b>t</b>o <b>Sim</b>ple <b>Stor</b>age <b>Serv</b>ice (S3) <b>a</b>nd <b>Sim</b>ple <b>Notifi</b>cation <b>Serv</b>ice (SNS) <b>notific</b>ations <b>te</b>ll <b>y</b>ou <b>i</b>t's <b>do</b>ne.
- **SageMaker AI batch transform**: <b>sco</b>res <b>a</b>n <b>ent</b>ire <b>data</b>set <b>i</b>n S3 <b>i</b>n <b>o</b>ne <b>j</b>ob, <b>th</b>en <b>shu</b>ts <b>do</b>wn. <b>N</b>o <b>persi</b>stent <b>endp</b>oint. <b>Spl</b>its <b>da</b>ta <b>in</b>to <b>mi</b>ni-<b>batc</b>hes; <b>sett</b>ings `SplitType`, `BatchStrategy`; <b>c</b>an <b>jo</b>in <b>inp</b>ut <b>wi</b>th <b>predic</b>tions.
- **Amazon Bedrock**: <b>mana</b>ged FMs (<b>o</b>n-<b>dem</b>and, <b>Provis</b>ioned <b>Throu</b>ghput, <b>bat</b>ch), <b>cus</b>tom/<b>impo</b>rted <b>mod</b>els.
- **Amazon Elastic Kubernetes Service (EKS) / Elastic Container Service (ECS)**: <b>r</b>un <b>conta</b>iners <b>your</b>self; <b>f</b>or <b>tea</b>ms <b>standa</b>rdized <b>o</b>n <b>Kuber</b>netes/<b>conta</b>iners, <b>cus</b>tom <b>serv</b>ing <b>sta</b>cks (vLLM, <b>Tri</b>ton, KServe), <b>mul</b>ti-<b>ten</b>ant <b>platf</b>orms.
- **AWS Lambda**: <b>sma</b>ll <b>mod</b>els/<b>lig</b>ht <b>infer</b>ence, <b>eve</b>nt-<b>dri</b>ven (<b>Cent</b>ral <b>Proce</b>ssing <b>Un</b>it [CPU] <b>on</b>ly, 10 GB <b>mem</b>ory, 15 <b>m</b>in).
- **Amazon Elastic Compute Cloud (EC2)**: <b>r</b>aw <b>serv</b>ers; <b>fu</b>ll <b>cont</b>rol, <b>cus</b>tom <b>Ama</b>zon <b>Mach</b>ine <b>Ima</b>ges (AMIs) <b>su</b>ch <b>a</b>s <b>De</b>ep <b>Lear</b>ning AMIs, <b>spec</b>ial <b>hard</b>ware.
- **AWS Batch**: <b>que</b>ues <b>lar</b>ge <b>bat</b>ch <b>infer</b>ence/<b>trai</b>ning <b>jo</b>bs <b>o</b>n <b>conta</b>iners <b>wi</b>th <b>Sp</b>ot.

**How to choose:**

| <b>Tar</b>get | <b>U</b>se <b>wh</b>en |
|---|---|
| **Real-time endpoint** | <b>L</b>ow-<b>late</b>ncy, <b>ste</b>ady/<b>alw</b>ays-<b>o</b>n <b>traf</b>fic |
| **Serverless inference** | <b>Interm</b>ittent/<b>unpredi</b>ctable <b>traf</b>fic, <b>c</b>an <b>tole</b>rate <b>co</b>ld <b>sta</b>rts, <b>sma</b>ll <b>mod</b>el, <b>n</b>o GPU |
| **Asynchronous inference** | <b>Lar</b>ge <b>payl</b>oads <b>o</b>r <b>lo</b>ng <b>proce</b>ssing; <b>resu</b>lts <b>c</b>an <b>arr</b>ive <b>lat</b>er; <b>wa</b>nt <b>sca</b>le <b>t</b>o <b>ze</b>ro |
| **Batch transform** | <b>Offl</b>ine <b>scor</b>ing <b>o</b>f <b>who</b>le <b>data</b>sets |
| **Bedrock** | <b>Y</b>ou <b>wa</b>nt <b>a</b> <b>found</b>ation <b>mod</b>el <b>wi</b>th <b>n</b>o <b>infrast</b>ructure |
| **EKS/ECS** | <b>Y</b>ou <b>alre</b>ady <b>r</b>un <b>Kuber</b>netes/<b>conta</b>iners <b>o</b>r <b>ne</b>ed <b>a</b> <b>cus</b>tom <b>serv</b>ing <b>sta</b>ck |
| **Lambda** | <b>Ti</b>ny <b>mod</b>el, <b>eve</b>nt-<b>dri</b>ven |
| **EC2** | <b>Maxi</b>mum <b>cont</b>rol |
| **AWS Batch** | <b>B</b>ig <b>bat</b>ch <b>jo</b>bs <b>o</b>n <b>conta</b>iners <b>wi</b>th <b>Sp</b>ot |

**Exam traps:**
- "<b>Infer</b>ence <b>requ</b>ests <b>eve</b>ry <b>f</b>ew <b>minu</b>tes, <b>co</b>st-<b>sensi</b>tive, <b>co</b>ld <b>sta</b>rts OK" → **serverless inference**.
- "500 MB <b>vid</b>eo <b>anal</b>yzed <b>p</b>er <b>requ</b>est, <b>minu</b>tes <b>p</b>er <b>j</b>ob" → **asynchronous inference**.
- "<b>Sco</b>re 50 <b>mill</b>ion <b>reco</b>rds <b>nigh</b>tly" → **batch transform**.
- "<b>S</b>ub-100 <b>m</b>s <b>predic</b>tions 24/7" → **real-time endpoint**.

### Orchestrators and multi-model/multi-container strategies (skill 3.1.2) `[also: DOP]`

**Two different ideas share this skill.**
1. **Orchestrators** <b>r</b>un <b>a</b> <b>mul</b>ti-<b>st</b>ep ML *<b>work</b>flow* (<b>prep</b>are <b>da</b>ta → <b>tra</b>in → <b>eval</b>uate → <b>dep</b>loy) <b>automat</b>ically, <b>li</b>ke <b>a</b>n <b>asse</b>mbly-<b>li</b>ne <b>super</b>visor.
2. **Multi-model / multi-container deployment** <b>pac</b>ks *<b>seve</b>ral <b>mod</b>els <b>on</b>to <b>sha</b>red <b>serv</b>ers* <b>t</b>o <b>sa</b>ve <b>mon</b>ey.

**Orchestrators:**
- **SageMaker Pipelines**: <b>nat</b>ive ML <b>workf</b>lows. <b>St</b>ep <b>typ</b>es: <b>proce</b>ssing, <b>trai</b>ning, <b>tun</b>ing, <b>evalu</b>ation, <b>condi</b>tion, <b>mod</b>el <b>regist</b>ration, <b>deplo</b>yment, <b>Lam</b>bda/<b>Elas</b>tic MapReduce (EMR)/<b>Note</b>book/<b>Fa</b>il. <b>Off</b>ers <b>cach</b>ing (<b>sk</b>ip <b>uncha</b>nged <b>ste</b>ps), <b>line</b>age, <b>a</b>nd <b>serve</b>rless <b>orchest</b>ration.
- **AWS Step Functions**: <b>gene</b>ral <b>workf</b>lows <b>th</b>at <b>integ</b>rate SageMaker <b>a</b>nd 200+ <b>serv</b>ices, <b>wi</b>th <b>hum</b>an <b>appr</b>oval.
- **Amazon Managed Workflows for Apache Airflow (MWAA)**: <b>Airf</b>low DAGs (<b>dire</b>cted <b>acyc</b>lic <b>gra</b>phs <b>o</b>f <b>tas</b>ks) <b>wi</b>th SageMaker <b>opera</b>tors; <b>f</b>or <b>tea</b>ms <b>alre</b>ady <b>usi</b>ng <b>Airf</b>low.
- **EventBridge**: <b>eve</b>nt <b>trig</b>gers.
- <b>Kube</b>flow <b>o</b>n EKS.

**Packing models onto shared infrastructure:**
- **Multi-model endpoints (MME)**: *<b>ma</b>ny <b>mod</b>els <b>o</b>f <b>t</b>he <b>sa</b>me <b>frame</b>work/<b>conta</b>iner <b>o</b>n <b>sha</b>red <b>insta</b>nces*. <b>Mod</b>els <b>a</b>re <b>loa</b>ded <b>fr</b>om S3 <b>o</b>n <b>dem</b>and <b>a</b>nd <b>cac</b>hed (<b>t</b>he <b>lea</b>st <b>rece</b>ntly <b>us</b>ed <b>a</b>re <b>unlo</b>aded). <b>Y</b>ou <b>pi</b>ck <b>o</b>ne <b>wi</b>th `TargetModel="model-123.tar.gz"`. <b>Perf</b>ect <b>f</b>or <b>thous</b>ands <b>o</b>f <b>rar</b>ely-<b>us</b>ed, <b>simi</b>lar <b>mod</b>els (<b>a</b> <b>mod</b>el <b>p</b>er <b>cust</b>omer); <b>fir</b>st <b>ca</b>ll <b>t</b>o <b>a</b> <b>mod</b>el <b>h</b>as <b>a</b> <b>co</b>ld-<b>lo</b>ad <b>late</b>ncy; <b>supp</b>orts CPU <b>a</b>nd GPU (<b>Tri</b>ton).
- **Multi-container endpoints**: <b>u</b>p <b>t</b>o **15 different containers** (<b>diffe</b>rent <b>frame</b>works) <b>o</b>n <b>o</b>ne <b>endp</b>oint; <b>inv</b>oke **directly** (`TargetContainerHostname`) <b>o</b>r <b>a</b>s <b>a</b> **serial inference pipeline**.
- **Inference pipelines**: 2–15 <b>conta</b>iners <b>i</b>n **sequence** (<b>prepr</b>ocess → <b>mod</b>el → <b>postpr</b>ocess) <b>beh</b>ind <b>o</b>ne <b>endp</b>oint <b>o</b>r <b>bat</b>ch <b>trans</b>form. <b>Th</b>is <b>kee</b>ps <b>t</b>he <b>trai</b>ning-<b>ti</b>me <b>feat</b>ure <b>transfor</b>mations <b>ident</b>ical <b>a</b>t <b>infer</b>ence.
- **Inference components**: <b>dep</b>loy **multiple models on one endpoint with per-model resource allocation** (CPU <b>cor</b>es/<b>accele</b>rators/<b>mem</b>ory <b>a</b>nd <b>co</b>py <b>cou</b>nts), <b>a</b>nd <b>sca</b>le <b>ea</b>ch <b>mod</b>el <b>indepen</b>dently (<b>inclu</b>ding **to zero copies**). <b>Be</b>st <b>f</b>or <b>pack</b>ing FMs/LLMs.

**How to choose between them:**

| <b>Ne</b>ed | <b>Pi</b>ck |
|---|---|
| <b>Thous</b>ands <b>o</b>f <b>simi</b>lar, <b>sporad</b>ically <b>us</b>ed <b>mod</b>els | **MME** |
| <b>Diffe</b>rent <b>frame</b>works <b>o</b>n <b>o</b>ne <b>endp</b>oint | **Multi-container (direct)** |
| <b>Prepr</b>ocess → <b>mod</b>el → <b>postpr</b>ocess <b>i</b>n <b>ord</b>er | **Inference pipeline** |
| <b>Seve</b>ral <b>b</b>ig <b>mod</b>els <b>wi</b>th <b>p</b>er-<b>mod</b>el GPU/<b>mem</b>ory <b>a</b>nd <b>indepe</b>ndent <b>scal</b>ing | **Inference components** |

**Exam traps:**
- "10,000 <b>p</b>er-<b>ten</b>ant <b>mod</b>els <b>wi</b>th <b>spor</b>adic <b>traf</b>fic" → **multi-model endpoint**.
- "<b>Sci</b>kit-<b>lea</b>rn <b>preproc</b>essing <b>th</b>en XGBoost <b>o</b>n <b>o</b>ne <b>endp</b>oint" → **inference pipeline**.
- "<b>Ho</b>st <b>seve</b>ral [<b>Lar</b>ge <b>Lang</b>uage <b>Mod</b>els (LLMs)](00-ml-basics.md#foundation-model-and-llm) <b>o</b>n <b>sha</b>red GPUs <b>wi</b>th <b>indepe</b>ndent <b>scal</b>ing" → **inference components**.
- "<b>Nat</b>ive ML <b>work</b>flow <b>wi</b>th <b>mod</b>el <b>regi</b>stry <b>a</b>nd <b>line</b>age" → **SageMaker Pipelines**.

### Inference strategies (skill 3.1.3)

**What it is.** <b>T</b>he <b>sa</b>me <b>mod</b>el <b>c</b>an <b>b</b>e <b>ser</b>ved <b>i</b>n <b>seve</b>ral *<b>mod</b>es*, <b>diffe</b>ring <b>i</b>n <b>h</b>ow <b>fa</b>st <b>t</b>he <b>ans</b>wer <b>mu</b>st <b>co</b>me <b>ba</b>ck <b>a</b>nd <b>h</b>ow <b>t</b>he <b>wo</b>rk <b>i</b>s <b>bil</b>led.

| <b>Stra</b>tegy | <b>Late</b>ncy | <b>Co</b>st <b>patt</b>ern | <b>Exam</b>ple |
|---|---|---|---|
| **Real-time (synchronous)** (<b>cal</b>ler <b>wai</b>ts <b>f</b>or <b>t</b>he <b>ans</b>wer) | <b>m</b>s | <b>Alw</b>ays-<b>o</b>n <b>insta</b>nces (<b>au</b>to <b>sca</b>le) | <b>Fra</b>ud <b>che</b>ck <b>a</b>t <b>chec</b>kout |
| **Serverless** | <b>m</b>s + <b>co</b>ld <b>sta</b>rts | <b>P</b>er <b>requ</b>est/<b>dura</b>tion | <b>Inte</b>rnal <b>to</b>ol <b>us</b>ed <b>occasi</b>onally |
| **Asynchronous** (<b>sub</b>mit, <b>g</b>et <b>noti</b>fied) | <b>Seco</b>nds–<b>minu</b>tes | <b>Sca</b>le <b>t</b>o <b>ze</b>ro, <b>que</b>ue | <b>Docu</b>ment/<b>vid</b>eo <b>proce</b>ssing |
| **Batch** (<b>who</b>le <b>data</b>set, <b>offl</b>ine) | <b>Minu</b>tes–<b>hou</b>rs | <b>P</b>er <b>j</b>ob | <b>Nigh</b>tly <b>chu</b>rn <b>sco</b>res |
| **Streaming responses** (<b>tok</b>ens <b>arr</b>ive <b>a</b>s <b>th</b>ey're <b>gener</b>ated) | <b>Tok</b>en <b>strea</b>ming | <b>P</b>er <b>requ</b>est | <b>Lar</b>ge <b>Lang</b>uage <b>Mod</b>el (LLM) <b>ch</b>at (`InvokeEndpointWithResponseStream`, <b>Bedr</b>ock `ConverseStream`) |
| **Edge** (<b>o</b>n <b>t</b>he <b>dev</b>ice) | <b>Loc</b>al | <b>Dev</b>ice | (<b>Ed</b>ge <b>optimi</b>zation <b>li</b>ke SageMaker <b>N</b>eo <b>w</b>as <b>remo</b>ved <b>fr</b>om C02 <b>sco</b>pe) |

**Exam traps:**
- "<b>Resu</b>lts <b>nee</b>ded <b>wit</b>hin <b>seco</b>nds <b>b</b>ut <b>payl</b>oads <b>a</b>re 500 MB" → **async**.
- "<b>N</b>o <b>ne</b>ed <b>f</b>or <b>re</b>al-<b>ti</b>me; <b>who</b>le <b>data</b>set <b>a</b>t <b>on</b>ce" → **batch**.

### Foundation model deployment options (skill 3.1.4) 🆕 `[also: AIP]`

**What it is.** <b>Found</b>ation <b>mod</b>els <b>a</b>re <b>hu</b>ge, <b>s</b>o *<b>whe</b>re <b>th</b>ey <b>r</b>un* <b>matt</b>ers. <b>Y</b>ou <b>c</b>an <b>re</b>nt <b>th</b>em <b>a</b>s <b>a</b> <b>serv</b>ice (<b>Bedr</b>ock) <b>o</b>r <b>ho</b>st <b>t</b>he <b>weig</b>hts <b>o</b>n <b>yo</b>ur <b>o</b>wn GPU <b>insta</b>nces (SageMaker, EKS). <b>Thi</b>nk <b>o</b>f **taxi vs leasing a car**: <b>o</b>n-<b>dem</b>and <b>i</b>s <b>a</b> <b>ta</b>xi (<b>p</b>ay <b>p</b>er <b>ri</b>de, <b>n</b>o <b>commi</b>tment, <b>m</b>ay <b>b</b>e <b>bu</b>sy <b>a</b>t <b>ru</b>sh <b>ho</b>ur); <b>Provis</b>ioned <b>Throu</b>ghput <b>i</b>s <b>leas</b>ing (<b>rese</b>rved <b>capa</b>city, <b>fix</b>ed <b>pri</b>ce).

| <b>Opt</b>ion | <b>Characte</b>ristics |
|---|---|
| **Bedrock on-demand** | <b>Serve</b>rless, <b>p</b>ay <b>p</b>er <b>tok</b>en, <b>quo</b>tas ([<b>tok</b>ens](00-ml-basics.md#tokens-and-context-window)/<b>requ</b>ests <b>p</b>er <b>min</b>ute); **cross-Region inference profiles** <b>f</b>or <b>throu</b>ghput |
| **Bedrock Provisioned Throughput** | <b>Purch</b>ased **model units** (<b>n</b>o <b>commi</b>tment, 1-<b>mon</b>th <b>o</b>r 6-<b>mon</b>th <b>ter</b>ms) <b>f</b>or <b>guara</b>nteed <b>throu</b>ghput; **required for many custom (fine-tuned) models** |
| **Bedrock batch inference** | [JSONL](00-ml-basics.md#file-formats) <b>i</b>n S3 → <b>asy</b>nc <b>j</b>ob → <b>outp</b>uts <b>i</b>n S3; ~50% <b>chea</b>per |
| **Bedrock Custom Model Import** | <b>Bri</b>ng <b>yo</b>ur <b>o</b>wn <b>fi</b>ne-<b>tun</b>ed <b>weig</b>hts (<b>suppo</b>rted <b>op</b>en <b>archite</b>ctures) → <b>serve</b>rless <b>o</b>n-<b>dem</b>and <b>invoc</b>ation |
| **Bedrock Marketplace** | 100+ <b>specia</b>lized <b>mod</b>els <b>depl</b>oyed <b>t</b>o <b>mana</b>ged <b>endpo</b>ints (<b>y</b>ou <b>cho</b>ose <b>insta</b>nces), <b>us</b>ed <b>v</b>ia <b>Bedr</b>ock <b>Applic</b>ation <b>Progra</b>mming <b>Inter</b>faces (APIs) |
| **SageMaker JumpStart** | <b>O</b>ne-<b>cli</b>ck <b>dep</b>loy <b>o</b>f <b>op</b>en/<b>propri</b>etary <b>mod</b>els <b>t</b>o SageMaker <b>endpo</b>ints <b>y</b>ou <b>cont</b>rol (<b>inst</b>ance <b>cho</b>ice, <b>Virt</b>ual <b>Priv</b>ate <b>Clo</b>ud [VPC], <b>scal</b>ing) |
| **SageMaker real-time endpoint with LMI/TGI/vLLM containers** | <b>Fu</b>ll <b>cont</b>rol <b>ov</b>er <b>serv</b>ing (<b>ten</b>sor <b>parall</b>elism, [<b>quanti</b>zation](00-ml-basics.md#model-compression), <b>batc</b>hing), GPU/<b>Infer</b>entia <b>insta</b>nces |
| **SageMaker HyperPod inference / EKS** | <b>Lar</b>ge-<b>sca</b>le <b>se</b>lf-<b>mana</b>ged <b>serv</b>ing <b>o</b>n <b>clus</b>ters |

**Choosing:** <b>serve</b>rless <b>simpl</b>icity <b>a</b>nd <b>n</b>o <b>inf</b>ra → <b>Bedr</b>ock <b>o</b>n-<b>dem</b>and; <b>ste</b>ady <b>hi</b>gh <b>vol</b>ume/<b>cus</b>tom <b>mod</b>els → <b>Provis</b>ioned <b>Throu</b>ghput <b>o</b>r SageMaker <b>endpo</b>ints; <b>str</b>ict <b>netw</b>ork/<b>hard</b>ware <b>cont</b>rol <b>o</b>r <b>unsupp</b>orted <b>mod</b>el → SageMaker/EKS; <b>offl</b>ine → <b>bat</b>ch.

**Exam traps:**
- "<b>Inv</b>oke <b>o</b>ur <b>fi</b>ne-<b>tun</b>ed <b>Bedr</b>ock <b>mod</b>el" → **Provisioned Throughput** (<b>o</b>r <b>o</b>n-<b>dem</b>and <b>whe</b>re <b>suppo</b>rted).
- "<b>R</b>un <b>a</b> <b>mod</b>el <b>n</b>ot <b>offe</b>red <b>i</b>n <b>Bedr</b>ock <b>wi</b>th VPC <b>isola</b>tion" → **SageMaker JumpStart/endpoint**.
- "<b>Throt</b>tled <b>a</b>t <b>pe</b>ak <b>o</b>n-<b>dem</b>and" → **cross-Region inference / Provisioned Throughput**.

### Deploying models built outside AWS (skill 3.1.5) 🆕

**What it is.** <b>Y</b>ou <b>trai</b>ned <b>a</b> <b>mod</b>el <b>elsew</b>here (<b>a</b> <b>lap</b>top, <b>anot</b>her <b>clo</b>ud, <b>o</b>n-<b>prem</b>ises) <b>a</b>nd <b>n</b>ow <b>wa</b>nt AWS <b>t</b>o <b>ho</b>st <b>i</b>t. <b>The</b>re <b>a</b>re <b>t</b>wo <b>rou</b>tes <b>depen</b>ding <b>o</b>n <b>whet</b>her <b>y</b>ou <b>wa</b>nt <b>t</b>o <b>man</b>age <b>serv</b>ers.

**Route 1: SageMaker AI (you choose instances, you control serving).**
1. <b>Pack</b>age <b>t</b>he <b>artif</b>acts <b>a</b>s **`model.tar.gz`** <b>i</b>n S3. <b>F</b>or PyTorch <b>th</b>at <b>mea</b>ns `model.pth` <b>pl</b>us `code/inference.py` <b>conta</b>ining <b>fo</b>ur <b>hand</b>ler <b>funct</b>ions: `model_fn` (<b>lo</b>ad <b>t</b>he <b>mod</b>el), `input_fn` (<b>par</b>se <b>t</b>he <b>requ</b>est), `predict_fn` (<b>r</b>un <b>t</b>he <b>mod</b>el), `output_fn` (<b>for</b>mat <b>t</b>he <b>resp</b>onse).
2. <b>Cre</b>ate <b>a</b> **Model** <b>wi</b>th <b>a</b> <b>frame</b>work <b>conta</b>iner, <b>o</b>r **bring your own container** <b>fr</b>om <b>Elas</b>tic <b>Conta</b>iner <b>Regi</b>stry (ECR) <b>th</b>at <b>imple</b>ments `/ping` <b>a</b>nd `/invocations` <b>o</b>n <b>po</b>rt 8080.
3. <b>Cre</b>ate <b>t</b>he <b>endp</b>oint <b>con</b>fig, <b>th</b>en <b>t</b>he <b>endp</b>oint.
- **ModelBuilder** (SDK) <b>au</b>to-<b>dete</b>cts <b>t</b>he <b>frame</b>work <b>a</b>nd <b>bui</b>lds <b>t</b>he <b>deplo</b>yable <b>mod</b>el; <b>Hugg</b>ing <b>Fa</b>ce <b>mod</b>els <b>dep</b>loy <b>v</b>ia <b>t</b>he <b>Hugg</b>ing <b>Fa</b>ce/LMI <b>conta</b>iners <b>b</b>y <b>mod</b>el ID; ONNX/<b>Tri</b>ton <b>f</b>or <b>port</b>able <b>form</b>ats.

**Route 2: Amazon Bedrock Custom Model Import (serverless).** <b>Imp</b>ort **weights in Hugging Face format (safetensors)** <b>f</b>or <b>suppo</b>rted <b>archite</b>ctures (<b>e</b>.<b>g</b>., <b>Lla</b>ma, <b>Mist</b>ral, <b>Mixt</b>ral, <b>Fl</b>an-T5, <b>Qw</b>en <b>a</b>nd <b>oth</b>ers) <b>fr</b>om **S3** <b>o</b>r <b>a</b> SageMaker <b>mod</b>el. <b>I</b>t <b>beco</b>mes <b>a</b>n **imported model** <b>y</b>ou <b>ca</b>ll <b>wi</b>th `InvokeModel` <b>server</b>lessly (<b>bil</b>led <b>b</b>y <b>act</b>ive <b>mod</b>el <b>cop</b>ies/<b>comp</b>ute <b>uni</b>ts), <b>wi</b>th <b>n</b>o <b>infrast</b>ructure <b>manag</b>ement.

**Exam traps:**
- "<b>W</b>e <b>fi</b>ne-<b>tun</b>ed <b>Lla</b>ma <b>o</b>n-<b>pr</b>em; <b>ser</b>ve <b>i</b>t <b>server</b>lessly <b>thro</b>ugh <b>Bedr</b>ock" → **Custom Model Import**.
- "<b>Dep</b>loy <b>a</b> <b>sci</b>kit-<b>lea</b>rn <b>mod</b>el <b>trai</b>ned <b>o</b>n <b>a</b> <b>lap</b>top" → **model.tar.gz + SageMaker scikit-learn container**.
- "<b>Cus</b>tom <b>serv</b>ing <b>sta</b>ck" → **Bring Your Own Container (BYOC)**.

### Deploying and configuring agents (skill 3.1.6) 🆕 `[also: AIP]`

**What an agent is.** <b>A</b> <b>pla</b>in LLM <b>on</b>ly <b>prod</b>uces <b>te</b>xt. <b>A</b>n **agent** <b>wra</b>ps <b>a</b>n LLM <b>wi</b>th <b>t</b>he <b>abil</b>ity <b>t</b>o *<b>pl</b>an <b>a</b>nd <b>ta</b>ke <b>acti</b>ons*: <b>ca</b>ll APIs (<b>cal</b>led **tools**), <b>lo</b>ok <b>thi</b>ngs <b>u</b>p, <b>reme</b>mber <b>t</b>he <b>conver</b>sation, <b>a</b>nd <b>rep</b>eat <b>unt</b>il <b>t</b>he <b>j</b>ob <b>i</b>s <b>do</b>ne. <b>Exam</b>ple: "<b>Can</b>cel <b>m</b>y <b>ord</b>er #123" → <b>t</b>he <b>age</b>nt <b>loo</b>ks <b>u</b>p <b>t</b>he <b>ord</b>er, <b>cal</b>ls <b>t</b>he <b>can</b>cel API, <b>conf</b>irms. <b>Thi</b>nk <b>o</b>f <b>t</b>he LLM <b>a</b>s <b>t</b>he <b>bra</b>in <b>a</b>nd <b>too</b>ls <b>a</b>s <b>han</b>ds.

**Amazon Bedrock Agents (managed, no code framework needed).** <b>Y</b>ou <b>def</b>ine:
- **Instructions** <b>a</b>nd <b>a</b> <b>found</b>ation <b>mod</b>el.
- **Action groups**: <b>t</b>he <b>too</b>ls. <b>Descr</b>ibed <b>b</b>y <b>a</b>n OpenAPI <b>sch</b>ema (<b>a</b> <b>stan</b>dard API <b>descri</b>ption) <b>o</b>r <b>func</b>tion <b>deta</b>ils, <b>a</b>nd <b>exec</b>uted <b>b</b>y <b>a</b> **Lambda** <b>func</b>tion <b>o</b>r <b>v</b>ia **return of control** (<b>t</b>he <b>age</b>nt <b>han</b>ds <b>t</b>he <b>requ</b>est <b>ba</b>ck <b>t</b>o <b>yo</b>ur <b>a</b>pp <b>t</b>o <b>exec</b>ute).
- **Knowledge bases** (<b>retri</b>eval <b>o</b>f <b>docum</b>ents).
- **Memory** (<b>sess</b>ion <b>summa</b>ries <b>ke</b>pt <b>acr</b>oss <b>sess</b>ions).
- **Guardrails**, **code interpretation**, **user confirmation**.
- **Multi-agent collaboration**: <b>a</b> <b>super</b>visor <b>age</b>nt <b>rou</b>tes <b>wo</b>rk <b>t</b>o <b>collab</b>orator <b>age</b>nts.
- <b>Lifec</b>ycle: <b>prep</b>are → **version** → **alias**; <b>inv</b>oke <b>wi</b>th `InvokeAgent` (<b>sess</b>ion ID, <b>sess</b>ion <b>attri</b>butes).

**Amazon Bedrock AgentCore (run any agent framework at scale).** <b>Buil</b>ding <b>blo</b>cks:
- **Runtime**: <b>serve</b>rless, <b>sess</b>ion-<b>isol</b>ated microVMs (<b>ea</b>ch <b>us</b>er <b>sess</b>ion <b>ge</b>ts <b>i</b>ts <b>o</b>wn <b>lightw</b>eight <b>isol</b>ated VM), <b>lo</b>ng-<b>runn</b>ing <b>u</b>p <b>t</b>o <b>hou</b>rs, <b>supp</b>orts **Model Context Protocol (MCP)** <b>serv</b>ers <b>a</b>nd <b>t</b>he **Agent-to-Agent (A2A)** <b>prot</b>ocol.
- **Gateway**: <b>conv</b>erts APIs/<b>Lam</b>bda/OpenAPI/<b>Smi</b>thy <b>in</b>to **MCP tools**, <b>wi</b>th <b>sema</b>ntic <b>to</b>ol <b>sea</b>rch.
- **Identity**: <b>inbo</b>und <b>au</b>th <b>v</b>ia IAM/OAuth; <b>outb</b>ound OAuth/API <b>k</b>ey <b>crede</b>ntial <b>vau</b>lt <b>f</b>or <b>too</b>ls.
- **Memory**, **Code Interpreter**, **Browser**, **Observability**, <b>pol</b>icy <b>cont</b>rols.

**Agent frameworks:** <b>Stra</b>nds <b>Age</b>nts (AWS <b>op</b>en-<b>sou</b>rce SDK), LangGraph, CrewAI, LlamaIndex; <b>mod</b>els <b>fr</b>om <b>Bedr</b>ock <b>o</b>r <b>elsew</b>here.

**Communication protocols (how agents talk):**
- **MCP**: <b>t</b>he <b>stan</b>dard <b>f</b>or <b>age</b>nts ↔ <b>too</b>ls/<b>da</b>ta <b>serv</b>ers; <b>too</b>ls <b>a</b>re <b>disco</b>vered <b>wi</b>th <b>sche</b>mas ("USB-<b>C</b> <b>f</b>or <b>too</b>ls").
- **A2A**: <b>age</b>nt ↔ <b>age</b>nt, <b>usi</b>ng <b>age</b>nt <b>car</b>ds <b>th</b>at <b>desc</b>ribe <b>capabi</b>lities, <b>pl</b>us <b>tas</b>ks/<b>mess</b>ages.
- <b>Dir</b>ect <b>Applic</b>ation <b>Progra</b>mming <b>Inter</b>face (API) <b>cal</b>ls/<b>Lam</b>bda; <b>eve</b>nt-<b>dri</b>ven <b>integr</b>ation <b>v</b>ia EventBridge/SQS.

**Configuration for a task:** <b>lea</b>st-<b>privi</b>lege <b>Iden</b>tity <b>a</b>nd <b>Acc</b>ess <b>Manag</b>ement (IAM) <b>p</b>er <b>to</b>ol, <b>cle</b>ar <b>instru</b>ctions, <b>to</b>ol <b>descri</b>ptions/<b>sche</b>mas, <b>guard</b>rails, <b>time</b>outs/<b>itera</b>tion <b>lim</b>its (<b>st</b>op <b>runa</b>way <b>loo</b>ps), <b>sess</b>ion/<b>mem</b>ory <b>sett</b>ings, <b>hum</b>an <b>appr</b>oval <b>f</b>or <b>sensi</b>tive <b>too</b>ls.

**Exam traps:**
- "<b>Age</b>nt <b>mu</b>st <b>ca</b>ll <b>o</b>ur <b>ord</b>er API <b>a</b>nd <b>que</b>ry <b>poli</b>cies" → **Bedrock Agent with action group (Lambda) + knowledge base** (<b>o</b>r AgentCore <b>Gate</b>way <b>too</b>ls).
- "<b>Ho</b>st <b>a</b> LangGraph <b>age</b>nt <b>wi</b>th <b>p</b>er-<b>us</b>er <b>sess</b>ion <b>isola</b>tion" → **AgentCore Runtime**.
- "<b>Exp</b>ose <b>exis</b>ting <b>Represen</b>tational <b>Sta</b>te <b>Tran</b>sfer (REST) APIs <b>t</b>o <b>age</b>nts <b>a</b>s <b>too</b>ls" → **AgentCore Gateway (MCP)**.
- "<b>Age</b>nts <b>fr</b>om <b>diffe</b>rent <b>tea</b>ms <b>mu</b>st <b>collab</b>orate" → **multi-agent collaboration / A2A**.

### FM deployment, hosting and resource allocation (skill 3.1.7) 🆕

**What it is.** <b>Se</b>lf-<b>host</b>ing <b>a</b>n LLM <b>mea</b>ns <b>siz</b>ing GPUs <b>corre</b>ctly <b>a</b>nd <b>tun</b>ing <b>t</b>he <b>serv</b>ing <b>soft</b>ware. <b>T</b>he <b>ma</b>in <b>const</b>raint <b>i</b>s **GPU memory**: <b>t</b>he <b>mod</b>el's **weights** (<b>t</b>he <b>bill</b>ions <b>o</b>f <b>numb</b>ers) *<b>pl</b>us* <b>t</b>he **Key-Value (KV) cache** (<b>work</b>ing <b>mem</b>ory <b>th</b>at <b>gro</b>ws <b>wi</b>th <b>t</b>he <b>len</b>gth <b>o</b>f <b>ea</b>ch <b>conver</b>sation) <b>mu</b>st <b>f</b>it.

**Rule of thumb / instance selection:**
- 7–8B-<b>param</b>eter <b>mod</b>els <b>o</b>n **g5/g6** (24 GB GPUs).
- 70B <b>mod</b>els <b>o</b>n **p4d/p5** <b>o</b>r <b>mul</b>ti-GPU g6e/p5.
- **Inferentia2 (inf2)** <b>f</b>or <b>co</b>st-<b>effic</b>ient <b>infer</b>ence <b>wi</b>th <b>t</b>he <b>Neu</b>ron SDK; **Trainium/Inferentia** <b>ne</b>ed <b>comp</b>iled <b>mod</b>els.

**Serving containers:** **Large Model Inference (LMI) containers** (DJL <b>Serv</b>ing <b>wi</b>th **vLLM**, **TensorRT-LLM**, **LMI-Dist**, <b>Neu</b>ron <b>back</b>ends) <b>a</b>nd **Hugging Face Text Generation Inference (TGI)** <b>conta</b>iners. <b>Sett</b>ings:
- **Tensor parallel degree** (<b>spl</b>it <b>t</b>he <b>mod</b>el <b>acr</b>oss GPUs: `OPTION_TENSOR_PARALLEL_DEGREE`).
- **Max model length**.
- **Continuous/rolling batching** (`OPTION_MAX_ROLLING_BATCH_SIZE`): <b>n</b>ew <b>requ</b>ests <b>jo</b>in <b>a</b>n <b>i</b>n-<b>prog</b>ress <b>bat</b>ch <b>inst</b>ead <b>o</b>f <b>wait</b>ing <b>f</b>or <b>i</b>t <b>t</b>o <b>fin</b>ish, <b>s</b>o <b>t</b>he GPU <b>sta</b>ys <b>bu</b>sy <b>a</b>nd <b>throu</b>ghput <b>ris</b>es.
- **Quantization** (<b>Activ</b>ation-<b>awa</b>re <b>Wei</b>ght <b>Quanti</b>zation [AWQ], <b>Gener</b>ative <b>P</b>re-<b>trai</b>ned <b>Transf</b>ormer <b>Quanti</b>zation [GPTQ], 8-<b>b</b>it <b>floa</b>ting <b>poi</b>nt [FP8]) <b>shri</b>nks <b>weig</b>hts <b>t</b>o <b>f</b>it <b>smal</b>ler GPUs.
- **Speculative decoding**: <b>a</b> <b>sma</b>ll <b>dra</b>ft <b>mod</b>el <b>gues</b>ses <b>seve</b>ral <b>tok</b>ens <b>ahe</b>ad <b>a</b>nd <b>t</b>he <b>b</b>ig <b>mod</b>el <b>veri</b>fies <b>th</b>em <b>i</b>n <b>o</b>ne <b>g</b>o, <b>spee</b>ding <b>gener</b>ation.

**SageMaker inference components:** <b>p</b>er-<b>mod</b>el **number of accelerators/CPU cores/memory**, **copy count**, <b>mana</b>ged <b>inst</b>ance <b>scal</b>ing, **scale to zero**; **Fast Model Loader** (<b>stre</b>ams <b>weig</b>hts <b>fr</b>om S3 <b>t</b>o GPUs) <b>a</b>nd **container caching** <b>t</b>o <b>c</b>ut <b>sca</b>le-<b>o</b>ut <b>ti</b>me.

**Endpoint settings:** `ModelDataDownloadTimeoutInSeconds`, `ContainerStartupHealthCheckTimeoutInSeconds` (<b>lar</b>ge <b>mod</b>els <b>ne</b>ed <b>lon</b>ger <b>t</b>o <b>lo</b>ad), `VolumeSizeInGB`, <b>rout</b>ing <b>stra</b>tegy (<b>lea</b>st <b>outsta</b>nding <b>requ</b>ests <b>v</b>s <b>ran</b>dom).

**Bedrock:** <b>Provis</b>ioned <b>Throu</b>ghput <b>mod</b>el <b>uni</b>ts <b>siz</b>ed <b>fr</b>om <b>expe</b>cted <b>tok</b>ens/<b>min</b>ute; <b>quo</b>tas; <b>infer</b>ence <b>prof</b>iles.

**Exam traps:**
- "LLM <b>t</b>oo <b>lar</b>ge <b>f</b>or <b>o</b>ne GPU" → **tensor parallelism across GPUs**.
- "<b>F</b>it <b>mod</b>el <b>o</b>n <b>chea</b>per GPU" → **quantization**.
- "<b>Endp</b>oint <b>crea</b>tion <b>fai</b>ls: <b>hea</b>lth <b>che</b>ck <b>time</b>out <b>f</b>or <b>lar</b>ge <b>mod</b>el" → <b>rai</b>se **startup/download timeouts**.
- "<b>Incr</b>ease <b>throu</b>ghput <b>p</b>er GPU" → **continuous batching**.

### RAG system configuration (skill 3.1.8) 🆕 `[also: AIP]`

**What it is.** <b>On</b>ce <b>a</b> <b>knowl</b>edge <b>ba</b>se <b>exi</b>sts, <b>retri</b>eval <b>behav</b>iour <b>i</b>s <b>s</b>et <b>b</b>y *<b>configu</b>ration*, <b>n</b>ot <b>co</b>de. <b>The</b>se <b>a</b>re <b>t</b>he <b>dia</b>ls.

**Bedrock Knowledge Bases retrieval configuration** (`vectorSearchConfiguration`):
- `numberOfResults` (<b>t</b>op-<b>k</b>): <b>h</b>ow <b>ma</b>ny <b>chu</b>nks <b>t</b>o <b>fet</b>ch.
- **`overrideSearchType`: `HYBRID` or `SEMANTIC`**. <b>Hyb</b>rid <b>mix</b>es <b>keyw</b>ord <b>a</b>nd <b>vec</b>tor <b>matc</b>hing (<b>avail</b>able <b>f</b>or OpenSearch <b>a</b>nd <b>so</b>me <b>sto</b>res).
- **Metadata `filter`**: <b>opera</b>tors <b>equ</b>als, <b>i</b>n, greaterThan, startsWith, andAll/orAll; **implicit filtering** <b>le</b>ts <b>t</b>he <b>mod</b>el <b>der</b>ive <b>t</b>he <b>filt</b>ers <b>fr</b>om <b>t</b>he <b>ques</b>tion.
- **Reranking configuration**: <b>Bedr</b>ock <b>rera</b>nker <b>mod</b>els <b>su</b>ch <b>a</b>s <b>Ama</b>zon <b>Rer</b>ank <b>o</b>r <b>Coh</b>ere <b>Rer</b>ank; <b>h</b>ow <b>ma</b>ny <b>rera</b>nked <b>resu</b>lts <b>t</b>o <b>ke</b>ep.
- **Query decomposition**: <b>orchest</b>ration <b>bre</b>aks <b>comp</b>lex <b>quer</b>ies <b>in</b>to <b>s</b>ub-<b>quer</b>ies.
- **Generation configuration**: <b>pro</b>mpt <b>temp</b>late (<b>wi</b>th <b>t</b>he `$search_results$` <b>placeh</b>older <b>whe</b>re <b>retri</b>eved <b>te</b>xt <b>i</b>s <b>inse</b>rted), <b>mod</b>el, <b>infer</b>ence <b>par</b>ams, <b>guard</b>rail; <b>citat</b>ions.

**Custom RAG pipelines:** LangChain/LlamaIndex <b>o</b>n <b>Lam</b>bda/ECS <b>wi</b>th OpenSearch/<b>pgve</b>ctor; <b>que</b>ry <b>rewri</b>ting, <b>mul</b>ti-<b>que</b>ry <b>retri</b>eval, <b>par</b>ent-<b>docu</b>ment <b>retri</b>eval, <b>maxi</b>mal <b>marg</b>inal <b>relev</b>ance (<b>r</b>e-<b>pi</b>ck <b>resu</b>lts <b>t</b>o <b>a</b>dd <b>diver</b>sity <b>rat</b>her <b>th</b>an <b>ne</b>ar-<b>dupli</b>cates), <b>cont</b>ext <b>compre</b>ssion (<b>tr</b>im <b>retri</b>eved <b>te</b>xt <b>t</b>o <b>wh</b>at <b>matt</b>ers), <b>sema</b>ntic <b>cach</b>ing.

**Exam traps:**
- "<b>Keyw</b>ord <b>matc</b>hes <b>mis</b>sed <b>b</b>y <b>sema</b>ntic <b>retri</b>eval" → **`HYBRID` search**.
- "<b>Impr</b>ove <b>orde</b>ring <b>o</b>f <b>retri</b>eved <b>pass</b>ages" → **reranking**.
- "<b>Rest</b>rict <b>retri</b>eval <b>t</b>o <b>t</b>he <b>us</b>er's <b>reg</b>ion <b>docum</b>ents" → **metadata filter**.

---

## Task 3.2: Provision and configure resources

> **Why this task exists.** <b>Host</b>ing <b>a</b> <b>mod</b>el <b>mea</b>ns <b>buy</b>ing <b>t</b>he <b>rig</b>ht <b>capa</b>city, <b>wir</b>ing <b>i</b>t <b>in</b>to <b>yo</b>ur <b>netw</b>ork <b>secu</b>rely, <b>autom</b>ating <b>t</b>he <b>s</b>et-<b>u</b>p <b>s</b>o <b>i</b>t's <b>repea</b>table, <b>a</b>nd <b>scal</b>ing <b>i</b>t <b>wi</b>th <b>dem</b>and.

### On-demand vs provisioned resources (skill 3.2.1)

**What it is.** <b>T</b>he <b>old</b>est <b>tra</b>de-<b>o</b>ff <b>i</b>n <b>clo</b>ud: **on-demand** (<b>p</b>ay <b>a</b>s <b>y</b>ou <b>u</b>se, <b>n</b>o <b>commi</b>tment, <b>c</b>an <b>b</b>e <b>pric</b>ier <b>o</b>r <b>throt</b>tled <b>a</b>t <b>pe</b>ak) <b>v</b>s **provisioned/reserved** (<b>com</b>mit <b>t</b>o <b>capa</b>city <b>o</b>r <b>spe</b>nd <b>i</b>n <b>exch</b>ange <b>f</b>or <b>a</b> <b>disc</b>ount <b>o</b>r <b>a</b> <b>guara</b>ntee). <b>Mat</b>ch <b>i</b>t <b>t</b>o <b>h</b>ow <b>predic</b>table <b>yo</b>ur <b>work</b>load <b>i</b>s.

| <b>Work</b>load | <b>Co</b>st/<b>perfor</b>mance <b>cho</b>ice |
|---|---|
| <b>Spi</b>ky/<b>interm</b>ittent <b>traf</b>fic | **Serverless inference**, <b>Bedr</b>ock **on-demand**, <b>asy</b>nc <b>wi</b>th <b>sca</b>le <b>t</b>o <b>ze</b>ro |
| <b>Ste</b>ady <b>hi</b>gh <b>throu</b>ghput | <b>Re</b>al-<b>ti</b>me <b>endpo</b>ints <b>wi</b>th <b>au</b>to <b>scal</b>ing + **SageMaker Savings Plans** (<b>com</b>mit <b>t</b>o <b>a</b> <b>spe</b>nd <b>p</b>er <b>ho</b>ur <b>f</b>or ~<b>a</b> 1- <b>o</b>r 3-<b>ye</b>ar <b>te</b>rm <b>i</b>n <b>ret</b>urn <b>f</b>or <b>a</b> <b>disc</b>ount); <b>Bedr</b>ock **Provisioned Throughput** |
| <b>Predic</b>table <b>lar</b>ge <b>trai</b>ning <b>ru</b>ns | **SageMaker Training Plans** / <b>rese</b>rved <b>capa</b>city (GPU <b>availa</b>bility), <b>Savi</b>ngs <b>Pla</b>ns |
| <b>Fau</b>lt-<b>tole</b>rant <b>trai</b>ning | **Managed Spot Training** (<b>checkp</b>oints) |
| <b>Offl</b>ine <b>infer</b>ence | **Batch transform** / <b>Bedr</b>ock **batch inference** |
| <b>Intera</b>ctive <b>noteb</b>ooks | <b>St</b>op <b>id</b>le <b>Stu</b>dio <b>ap</b>ps (<b>lifec</b>ycle <b>conf</b>igs/<b>id</b>le <b>shut</b>down) |
| <b>Serve</b>rless <b>provis</b>ioned <b>concur</b>rency | **Serverless inference provisioned concurrency** <b>kee</b>ps <b>so</b>me <b>capa</b>city <b>wa</b>rm <b>t</b>o <b>avo</b>id <b>co</b>ld <b>sta</b>rts <b>f</b>or <b>predic</b>table <b>pea</b>ks |

**Exam traps:**
- "<b>Unpredi</b>ctable LLM <b>traf</b>fic, <b>n</b>o <b>commi</b>tment" → **Bedrock on-demand**.
- "<b>Guara</b>nteed <b>tok</b>ens/<b>min</b>ute <b>f</b>or <b>a</b> <b>cus</b>tom <b>mod</b>el" → **Provisioned Throughput**.
- "<b>Ste</b>ady <b>endp</b>oint <b>usa</b>ge <b>f</b>or <b>a</b> <b>ye</b>ar" → **SageMaker Savings Plan**.

### Automating provisioning across stacks and orchestration (skill 3.2.2) `[also: DOP]`

**What it is.** <b>Clic</b>king <b>i</b>n <b>t</b>he <b>cons</b>ole <b>doe</b>sn't <b>sca</b>le <b>o</b>r <b>rep</b>eat. **Infrastructure as Code (IaC)** <b>descr</b>ibes <b>resou</b>rces <b>i</b>n <b>te</b>xt <b>fil</b>es <b>th</b>at <b>too</b>ls <b>cre</b>ate <b>f</b>or <b>y</b>ou <b>identi</b>cally <b>eve</b>ry <b>ti</b>me. <b>Re</b>al <b>syst</b>ems <b>a</b>re <b>spl</b>it <b>in</b>to <b>seve</b>ral *<b>sta</b>cks* (<b>a</b> <b>netw</b>ork <b>sta</b>ck, <b>a</b>n ML <b>sta</b>ck), <b>s</b>o <b>sta</b>cks <b>ne</b>ed <b>wa</b>ys <b>t</b>o <b>sha</b>re <b>val</b>ues.

**IaC tools:**
- **CloudFormation** <b>resou</b>rces: `AWS::SageMaker::Model`, `EndpointConfig`, `Endpoint`, `Pipeline`, `ModelPackageGroup`, `Domain`; `AWS::Bedrock::KnowledgeBase`, `DataSource`, `Agent`, `AgentAlias`, `Guardrail`, `Prompt`.
- **AWS CDK** (<b>wri</b>te <b>t</b>he <b>infrast</b>ructure <b>i</b>n <b>a</b> <b>re</b>al <b>progra</b>mming <b>lang</b>uage; <b>i</b>t <b>gener</b>ates CloudFormation) <b>const</b>ructs.
- <b>Terra</b>form (<b>thi</b>rd-<b>par</b>ty IaC).

**Communication between stacks (passing values):**
- **Outputs/Exports + `Fn::ImportValue`**: <b>t</b>he <b>netw</b>ork <b>sta</b>ck *<b>expo</b>rts* VPC/<b>sub</b>net IDs; <b>t</b>he ML <b>sta</b>ck *<b>impo</b>rts* <b>th</b>em.
- **Systems Manager (SSM) Parameter Store**: <b>o</b>ne <b>sta</b>ck <b>wri</b>tes <b>a</b> <b>val</b>ue, <b>anot</b>her <b>rea</b>ds <b>i</b>t.
- **Nested stacks** (<b>a</b> <b>par</b>ent <b>temp</b>late <b>th</b>at <b>incl</b>udes <b>chi</b>ld <b>templ</b>ates); CDK <b>cro</b>ss-<b>sta</b>ck <b>refer</b>ences.
- **StackSets**: <b>ro</b>ll <b>t</b>he <b>sa</b>me <b>sta</b>ck <b>o</b>ut <b>t</b>o <b>mult</b>iple <b>acco</b>unts (<b>d</b>ev/<b>te</b>st/<b>pr</b>od ML <b>acco</b>unts).

**Orchestration integration:**
- SageMaker <b>Pipel</b>ines <b>ste</b>ps <b>cre</b>ate <b>mod</b>els/<b>endpo</b>ints.
- <b>St</b>ep <b>Funct</b>ions <b>ca</b>ll SageMaker (`.sync` <b>wai</b>ts <b>f</b>or <b>trai</b>ning/<b>trans</b>form <b>jo</b>bs <b>t</b>o <b>fin</b>ish) <b>a</b>nd CloudFormation.
- EventBridge <b>trig</b>gers <b>o</b>n <b>Mod</b>el <b>Regi</b>stry <b>appr</b>oval → CodePipeline <b>depl</b>oys <b>endpo</b>ints <b>v</b>ia CloudFormation.
- **SageMaker Projects**: MLOps <b>templ</b>ates <b>v</b>ia <b>Serv</b>ice <b>Cata</b>log; <b>bui</b>ld <b>pipe</b>line + <b>dep</b>loy <b>pipe</b>line <b>wi</b>th CodePipeline/CloudFormation.

**Exam traps:**
- "ML <b>endp</b>oint <b>sta</b>ck <b>nee</b>ds <b>t</b>he VPC IDs <b>fr</b>om <b>t</b>he <b>netw</b>ork <b>sta</b>ck" → **exports/ImportValue** (<b>o</b>r <b>Param</b>eter <b>Sto</b>re).
- "<b>Dep</b>loy <b>endp</b>oint <b>automat</b>ically <b>wh</b>en <b>a</b> <b>mod</b>el <b>i</b>s <b>appr</b>oved" → **Model Registry approval → EventBridge → CodePipeline/CloudFormation**.

### Building and maintaining ML containers (skill 3.2.3) `[also: DOP]`

**What a container is.** <b>A</b> **container** <b>i</b>s <b>a</b> <b>sea</b>led <b>pack</b>age <b>hold</b>ing <b>yo</b>ur <b>co</b>de <b>pl</b>us <b>every</b>thing <b>i</b>t <b>nee</b>ds (<b>libra</b>ries, <b>runt</b>ime), <b>s</b>o <b>i</b>t <b>ru</b>ns <b>identi</b>cally <b>anyw</b>here, <b>li</b>ke <b>a</b> <b>ship</b>ping <b>conta</b>iner <b>f</b>or <b>soft</b>ware. SageMaker <b>ru</b>ns <b>trai</b>ning <b>a</b>nd <b>infer</b>ence *<b>ins</b>ide <b>conta</b>iners*. AWS <b>prov</b>ides <b>rea</b>dy-<b>ma</b>de <b>on</b>es; <b>y</b>ou <b>ext</b>end <b>o</b>r <b>bui</b>ld <b>yo</b>ur <b>o</b>wn <b>wh</b>en <b>nee</b>ded.

**Prebuilt images:** SageMaker <b>frame</b>work <b>conta</b>iners <b>a</b>nd **AWS Deep Learning Containers (DLC)** (PyTorch, TensorFlow, <b>Hugg</b>ing <b>Fa</b>ce, LMI, <b>Tri</b>ton), <b>pl</b>us <b>bui</b>lt-<b>i</b>n <b>algor</b>ithm <b>ima</b>ges. <b>Ext</b>end <b>th</b>em (`FROM <DLC image>` + <b>yo</b>ur <b>pack</b>ages) <b>rat</b>her <b>th</b>an <b>buil</b>ding <b>fr</b>om <b>scra</b>tch.

**The SageMaker container contract (the folder/port rules a container must follow):**
- *<b>Trai</b>ning*: <b>rea</b>ds <b>da</b>ta <b>fr</b>om `/opt/ml/input/data/<channel>`; [<b>hyperpar</b>ameters](00-ml-basics.md#hyperparameters-vs-parameters) <b>fr</b>om `/opt/ml/input/config/hyperparameters.json`; <b>wri</b>tes <b>t</b>he <b>mod</b>el <b>t</b>o **`/opt/ml/model`**.
- *<b>Infer</b>ence*: <b>ser</b>ves <b>Hyper</b>text <b>Tran</b>sfer <b>Prot</b>ocol (HTTP) <b>o</b>n **port 8080** <b>wi</b>th **`GET /ping`** (<b>hea</b>lth <b>che</b>ck) <b>a</b>nd **`POST /invocations`** (<b>predi</b>ction); <b>mod</b>el <b>artif</b>acts <b>a</b>re <b>unpa</b>cked <b>t</b>o `/opt/ml/model`.
- **SageMaker Training Toolkit/Inference Toolkit** <b>libra</b>ries <b>he</b>lp <b>imple</b>ment <b>th</b>is.

**Maintain:**
- <b>Sto</b>re <b>i</b>n **ECR** (<b>vulnera</b>bility <b>scan</b>ning <b>wi</b>th <b>Inspe</b>ctor, <b>lifec</b>ycle <b>poli</b>cies, <b>immut</b>able <b>ta</b>gs).
- <b>Rebu</b>ild <b>f</b>or <b>patc</b>hes (CodeBuild <b>pipel</b>ines); <b>p</b>in <b>vers</b>ions.
- <b>Ke</b>ep <b>ima</b>ges <b>sl</b>im (<b>mul</b>ti-<b>sta</b>ge <b>bui</b>lds).
- GPU <b>ba</b>se <b>ima</b>ges <b>mu</b>st <b>mat</b>ch CUDA/<b>dri</b>ver <b>vers</b>ions.
- <b>Te</b>st <b>loca</b>lly <b>wi</b>th SageMaker <b>loc</b>al <b>mo</b>de.

**Exam traps:**
- "<b>Ne</b>ed <b>ext</b>ra <b>libr</b>ary <b>i</b>n <b>t</b>he PyTorch <b>conta</b>iner" → **extend the DLC** (<b>o</b>r `requirements.txt` <b>i</b>n <b>scr</b>ipt <b>mo</b>de).
- "<b>Endp</b>oint <b>hea</b>lth <b>che</b>ck <b>fai</b>ls" → <b>conta</b>iner <b>mu</b>st <b>ans</b>wer **`/ping` on 8080** <b>wit</b>hin <b>star</b>tup <b>time</b>out.

### SageMaker AI endpoints in VPCs (skill 3.2.4) `[also: SAA]`

**What it is.** <b>B</b>y <b>defa</b>ult, SageMaker <b>mod</b>el <b>conta</b>iners <b>r</b>un <b>i</b>n <b>a</b>n AWS-<b>mana</b>ged <b>netw</b>ork. <b>A</b> **Virtual Private Cloud (VPC)** <b>i</b>s <b>yo</b>ur <b>o</b>wn <b>priv</b>ate <b>netw</b>ork <b>sect</b>ion <b>i</b>n AWS. <b>Putt</b>ing <b>a</b>n <b>endp</b>oint "<b>i</b>n <b>yo</b>ur VPC" <b>le</b>ts <b>i</b>t <b>rea</b>ch <b>priv</b>ate <b>resou</b>rces, <b>a</b>nd <b>le</b>ts <b>y</b>ou <b>cont</b>rol, <b>o</b>r <b>blo</b>ck, <b>wh</b>at <b>traf</b>fic <b>c</b>an <b>g</b>o <b>i</b>n <b>a</b>nd <b>o</b>ut. <b>Secu</b>rity <b>tea</b>ms <b>requ</b>ire <b>i</b>t <b>f</b>or <b>sensi</b>tive <b>da</b>ta.

**The pieces:**
- **VPC config** <b>o</b>n <b>t</b>he <b>mod</b>el (`VpcConfig`: <b>priv</b>ate <b>subn</b>ets <b>i</b>n ≥ 2 <b>Availa</b>bility <b>Zon</b>es [AZs] + <b>secu</b>rity <b>gro</b>ups). <b>T</b>he <b>conta</b>iner <b>ge</b>ts <b>Elas</b>tic <b>Netw</b>ork <b>Inter</b>faces (ENIs, <b>virt</b>ual <b>netw</b>ork <b>car</b>ds) <b>i</b>n <b>yo</b>ur VPC <b>t</b>o <b>rea</b>ch <b>priv</b>ate <b>resou</b>rces <b>su</b>ch <b>a</b>s <b>Relat</b>ional <b>Data</b>base <b>Serv</b>ice (RDS), <b>Feat</b>ure <b>Sto</b>re <b>onl</b>ine <b>v</b>ia <b>a</b>n <b>endp</b>oint, <b>o</b>r <b>inte</b>rnal APIs.
- **Network isolation** (`EnableNetworkIsolation=true`): <b>t</b>he <b>conta</b>iner <b>h</b>as **no outbound network access** <b>a</b>t <b>a</b>ll (SageMaker <b>sti</b>ll <b>downl</b>oads <b>artif</b>acts). <b>U</b>se <b>f</b>or <b>untru</b>sted <b>thi</b>rd-<b>par</b>ty <b>mod</b>els/<b>market</b>place <b>algor</b>ithms.
- **Private access to SageMaker APIs without the internet** <b>v</b>ia **VPC endpoints** (<b>priv</b>ate <b>door</b>ways <b>t</b>o AWS <b>serv</b>ices): **interface endpoints** <b>f</b>or `sagemaker.api` (<b>cont</b>rol <b>pla</b>ne), **`sagemaker.runtime`** (<b>inv</b>oke <b>endpo</b>ints), `sagemaker.featurestore-runtime`, <b>Stu</b>dio; <b>pl</b>us <b>a</b>n **S3 gateway endpoint** (<b>artif</b>acts, <b>da</b>ta), ECR <b>endpo</b>ints (<b>ima</b>ge <b>pul</b>ls <b>f</b>or VPC-<b>on</b>ly <b>trai</b>ning/<b>proce</b>ssing), CloudWatch <b>Lo</b>gs, <b>Secu</b>rity <b>Tok</b>en <b>Serv</b>ice (STS), <b>K</b>ey <b>Manag</b>ement <b>Serv</b>ice (KMS) <b>endpo</b>ints.
- **Endpoint policies** <b>rest</b>rict <b>wh</b>at <b>t</b>he <b>door</b>way <b>all</b>ows; IAM <b>condi</b>tion `aws:SourceVpce` <b>for</b>ces <b>invoc</b>ation <b>t</b>o <b>co</b>me <b>thro</b>ugh <b>t</b>he VPC <b>endp</b>oint.
- **Studio in VPC-only mode** (<b>n</b>o <b>dir</b>ect <b>inte</b>rnet), **inter-container traffic encryption** <b>f</b>or [<b>distri</b>buted <b>trai</b>ning](00-ml-basics.md#distributed-training), **KMS encryption** <b>o</b>f <b>endp</b>oint <b>stor</b>age <b>volu</b>mes.

**Exam traps:**
- "<b>Inv</b>oke <b>endp</b>oint <b>fr</b>om <b>priv</b>ate <b>sub</b>net <b>with</b>out <b>inte</b>rnet" → **`sagemaker.runtime` interface endpoint**.
- "<b>Mod</b>el <b>conta</b>iner <b>mu</b>st <b>n</b>ot <b>ma</b>ke <b>outb</b>ound <b>cal</b>ls" → **network isolation**.
- "<b>Trai</b>ning <b>i</b>n VPC <b>c</b>an't <b>re</b>ad S3" → **S3 gateway endpoint**.

### Deploying and hosting programmatically (skill 3.2.5)

**What it is.** <b>Deplo</b>ying <b>thro</b>ugh <b>co</b>de (<b>n</b>ot <b>t</b>he <b>cons</b>ole) <b>s</b>o <b>i</b>t's <b>repea</b>table <b>a</b>nd <b>automa</b>table. <b>T</b>wo <b>lay</b>ers: <b>t</b>he <b>hi</b>gh-<b>lev</b>el **SageMaker Python Software Development Kit (SDK)** (<b>conve</b>nient) <b>a</b>nd <b>t</b>he <b>l</b>ow-<b>lev</b>el **Boto3**/AWS CLI API <b>cal</b>ls (<b>expl</b>icit, <b>thr</b>ee <b>ste</b>ps).

**Why three steps.** SageMaker <b>separ</b>ates *<b>wh</b>at* (<b>t</b>he <b>Mod</b>el: <b>conta</b>iner + <b>arti</b>fact), *<b>h</b>ow* (<b>t</b>he <b>endp</b>oint <b>con</b>fig: <b>inst</b>ance <b>ty</b>pe/<b>cou</b>nt, <b>vari</b>ants) <b>a</b>nd *<b>whe</b>re* (<b>t</b>he <b>Endp</b>oint: <b>t</b>he <b>li</b>ve <b>addr</b>ess). <b>Th</b>is <b>le</b>ts <b>y</b>ou <b>sw</b>ap <b>conf</b>igs <b>with</b>out <b>redef</b>ining <b>t</b>he <b>mod</b>el.

**SageMaker Python SDK:**
- `estimator.deploy(initial_instance_count=1, instance_type="ml.m5.xlarge")` → <b>predi</b>ctor.
- `Model(image_uri, model_data, role).deploy(...)`.
- `ServerlessInferenceConfig(memory_size_in_mb=..., max_concurrency=...)`.
- `AsyncInferenceConfig(output_path=...)`.
- `model.transformer(...).transform(...)` <b>f</b>or <b>bat</b>ch.
- `predictor.predict(payload)`; <b>serial</b>izers/<b>deseria</b>lizers (<b>Com</b>ma-<b>Separ</b>ated <b>Val</b>ues [CSV], JavaScript <b>Obj</b>ect <b>Nota</b>tion [JSON], NumPy).
- `ModelBuilder`/`SchemaBuilder` <b>f</b>or <b>autom</b>atic <b>packa</b>ging.

**Boto3 / AWS CLI (low-level, three steps):**
1. `create_model` (ModelName, ExecutionRoleArn, PrimaryContainer: <b>Ima</b>ge + ModelDataUrl, VpcConfig).
2. `create_endpoint_config` (ProductionVariants: ModelName, VariantName, InstanceType, InitialInstanceCount, InitialVariantWeight; <b>o</b>r ServerlessConfig; AsyncInferenceConfig; DataCaptureConfig; ShadowProductionVariants; KmsKeyId).
3. `create_endpoint` (EndpointName, EndpointConfigName) → <b>wa</b>it <b>f</b>or `InService`; <b>upd</b>ate <b>wi</b>th `update_endpoint` (<b>n</b>ew <b>con</b>fig, <b>bl</b>ue/<b>gre</b>en <b>wi</b>th <b>deplo</b>yment <b>guard</b>rails).

**Invoke:** `sagemaker-runtime invoke_endpoint` (ContentType, <b>Bo</b>dy, TargetVariant/TargetModel), `invoke_endpoint_async`, `invoke_endpoint_with_response_stream`.

**Exam traps:**
- "<b>Dep</b>loy <b>usi</b>ng <b>t</b>he <b>l</b>ow-<b>lev</b>el API" → **create_model → create_endpoint_config → create_endpoint**.
- "<b>Cha</b>nge <b>inst</b>ance <b>ty</b>pe <b>with</b>out <b>down</b>time" → <b>n</b>ew <b>endp</b>oint <b>con</b>fig + **`update_endpoint`**.

### Auto scaling metrics (skill 3.2.6)

**What it is.** **Auto scaling** <b>ad</b>ds <b>o</b>r <b>remo</b>ves <b>insta</b>nces <b>a</b>s <b>lo</b>ad <b>chan</b>ges, <b>keep</b>ing <b>late</b>ncy <b>ste</b>ady <b>a</b>nd <b>co</b>st <b>l</b>ow. <b>Y</b>ou <b>cho</b>ose <b>a</b> **metric** <b>t</b>o <b>wat</b>ch <b>a</b>nd <b>a</b> **target value** (<b>e</b>.<b>g</b>., "<b>ke</b>ep 100 <b>requ</b>ests <b>p</b>er <b>inst</b>ance <b>p</b>er <b>min</b>ute"); <b>th</b>is <b>i</b>s **target tracking**, <b>li</b>ke <b>a</b> <b>therm</b>ostat. SageMaker <b>us</b>es **Application Auto Scaling** <b>o</b>n <b>t</b>he <b>endp</b>oint **variant** (`sagemaker:variant:DesiredInstanceCount`) <b>o</b>r **inference component** (`DesiredCopyCount`).

**Which metric (match to the bottleneck):**
- **`SageMakerVariantInvocationsPerInstance`**: <b>prede</b>fined <b>tar</b>get <b>trac</b>king; <b>requ</b>ests <b>p</b>er <b>min</b>ute <b>p</b>er <b>inst</b>ance. <b>T</b>he <b>mo</b>st <b>com</b>mon.
- **CPUUtilization / GPUUtilization / GPUMemoryUtilization / MemoryUtilization**: <b>cus</b>tom <b>tar</b>get <b>trac</b>king <b>o</b>n `/aws/sagemaker/Endpoints` <b>metr</b>ics, <b>f</b>or <b>comp</b>ute-<b>hea</b>vy <b>mod</b>els.
- **`ConcurrentRequestsPerModel` / `ConcurrentRequestsPerCopy`**: <b>hi</b>gh-<b>resol</b>ution, <b>concur</b>rency-<b>bas</b>ed <b>scal</b>ing, <b>fas</b>ter <b>f</b>or LLMs (<b>requ</b>ests <b>la</b>st <b>lo</b>ng, <b>s</b>o <b>coun</b>ting <b>requ</b>ests <b>p</b>er <b>min</b>ute <b>rea</b>cts <b>t</b>oo <b>slo</b>wly); <b>infer</b>ence <b>compo</b>nents.
- **`ApproximateBacklogSizePerInstance`** / `ApproximateBacklogSize` <b>f</b>or **asynchronous** <b>endpo</b>ints (<b>a</b>nd `HasBacklogWithoutCapacity` <b>t</b>o <b>sca</b>le <b>fr</b>om <b>ze</b>ro).
- `ModelLatency`, `OverheadLatency` <b>f</b>or <b>anal</b>ysis; <b>sched</b>uled <b>scal</b>ing <b>f</b>or <b>kno</b>wn <b>pea</b>ks; <b>st</b>ep <b>scal</b>ing <b>f</b>or <b>fi</b>ne <b>cont</b>rol.

**Settings:**
- <b>M</b>in/<b>m</b>ax <b>capa</b>city.
- **Cooldowns**: <b>wait</b>ing <b>peri</b>ods <b>betw</b>een <b>scal</b>ing <b>acti</b>ons (<b>sca</b>le-<b>i</b>n <b>lon</b>ger <b>th</b>an <b>sca</b>le-<b>o</b>ut, <b>s</b>o <b>y</b>ou <b>a</b>dd <b>quic</b>kly <b>b</b>ut <b>rem</b>ove <b>cauti</b>ously).
- <b>Tar</b>get <b>val</b>ue <b>fr</b>om <b>lo</b>ad <b>test</b>ing (**SageMaker Inference Recommender** <b>fin</b>ds <b>inst</b>ance <b>typ</b>es <b>a</b>nd <b>m</b>ax <b>invoca</b>tions <b>p</b>er <b>inst</b>ance).

**Exam traps:**
- "<b>Sca</b>le <b>endp</b>oint <b>wi</b>th <b>requ</b>est <b>vol</b>ume" → **`InvocationsPerInstance` target tracking**.
- "<b>Asy</b>nc <b>endp</b>oint <b>sho</b>uld <b>sca</b>le <b>t</b>o <b>ze</b>ro <b>a</b>nd <b>ba</b>ck" → **backlog metrics**, <b>m</b>in <b>capa</b>city 0.
- "GPU-<b>bou</b>nd LLM <b>endp</b>oint <b>scal</b>ing <b>la</b>gs" → **concurrency-based metrics**.
- "<b>Pi</b>ck <b>inst</b>ance <b>ty</b>pe <b>a</b>nd <b>scal</b>ing <b>tar</b>get" → **Inference Recommender**.

### Bedrock Knowledge Bases: creation and management (skill 3.2.7) 🆕 `[also: AIP]`

**What it is.** <b>A</b> **Bedrock Knowledge Base** <b>i</b>s <b>a</b> <b>mana</b>ged RAG <b>pipe</b>line: <b>y</b>ou <b>poi</b>nt <b>i</b>t <b>a</b>t <b>yo</b>ur <b>docum</b>ents <b>a</b>nd <b>i</b>t <b>hand</b>les <b>pars</b>ing, <b>chun</b>king, <b>embed</b>ding <b>a</b>nd <b>stor</b>ing <b>th</b>em <b>i</b>n <b>a</b> <b>vec</b>tor <b>data</b>base, <b>th</b>en <b>ser</b>ves <b>retri</b>eval (<b>a</b>nd <b>optio</b>nally <b>gener</b>ation). <b>I</b>t <b>sav</b>es <b>y</b>ou <b>buil</b>ding <b>t</b>he <b>pipe</b>line <b>your</b>self.

**Components (in the order data flows):**
1. **Data sources**: S3, <b>w</b>eb <b>craw</b>ler, <b>Confl</b>uence, SharePoint, <b>Sales</b>force, <b>cus</b>tom <b>conne</b>ctor <b>v</b>ia API; **structured stores** <b>li</b>ke <b>Reds</b>hift <b>f</b>or <b>te</b>xt-<b>t</b>o-SQL; <b>Ken</b>dra GenAI <b>ind</b>ex.
2. **Parsing**: <b>defa</b>ult, FM-<b>bas</b>ed, <b>Bedr</b>ock <b>Da</b>ta <b>Autom</b>ation.
3. **[Chunking](00-ml-basics.md#chunking)**: <b>fix</b>ed, <b>hierar</b>chical, <b>sema</b>ntic, <b>no</b>ne, <b>cus</b>tom <b>Lam</b>bda.
4. **[Embedding model](00-ml-basics.md#embeddings-and-vector-databases)**: <b>Tit</b>an, <b>Coh</b>ere, <b>No</b>va <b>multi</b>modal.
5. **Vector store**: OpenSearch <b>Serve</b>rless/<b>mana</b>ged <b>clus</b>ter, <b>Aur</b>ora PostgreSQL <b>pgve</b>ctor, **S3 Vectors**, <b>Nept</b>une <b>Analy</b>tics (GraphRAG), <b>Pine</b>cone, MongoDB <b>Atl</b>as, <b>Red</b>is <b>Enter</b>prise.
6. <b>A</b> <b>serv</b>ice <b>ro</b>le (<b>permis</b>sions <b>Bedr</b>ock <b>us</b>es) <b>a</b>nd KMS <b>k</b>ey.

**Indexing (keeping it current):**
- **Ingestion jobs** (`StartIngestionJob`) <b>sy</b>nc <b>da</b>ta <b>sou</b>rce <b>chan</b>ges <b>increme</b>ntally (<b>ad</b>ds, <b>upda</b>tes, <b>dele</b>tes).
- <b>Dir</b>ect <b>inges</b>tion API (`IngestKnowledgeBaseDocuments`) <b>f</b>or <b>immed</b>iate <b>a</b>dd/<b>del</b>ete <b>o</b>f <b>spec</b>ific <b>docum</b>ents.
- <b>Meta</b>data <b>fil</b>es <b>f</b>or <b>filte</b>ring.
- <b>Moni</b>tor <b>inges</b>tion <b>j</b>ob <b>stati</b>stics/<b>fail</b>ures (CloudWatch <b>lo</b>gs <b>deli</b>very <b>f</b>or KB).

**Retrieval optimization:** <b>hyb</b>rid <b>sea</b>rch, <b>t</b>op-<b>k</b>, <b>reran</b>king, <b>meta</b>data/<b>impl</b>icit <b>filte</b>ring, <b>que</b>ry <b>decompo</b>sition, <b>chun</b>king <b>choi</b>ces, <b>pro</b>mpt <b>temp</b>late <b>tun</b>ing; <b>eval</b>uate <b>wi</b>th **RAG evaluation jobs**.

**Exam traps:**
- "<b>N</b>ew <b>docum</b>ents <b>add</b>ed <b>t</b>o S3 <b>sho</b>uld <b>bec</b>ome <b>searc</b>hable" → **ingestion job (sync)**.
- "GraphRAG" → **Neptune Analytics** <b>vec</b>tor <b>sto</b>re.
- "<b>Chea</b>pest <b>lar</b>ge <b>vec</b>tor <b>sto</b>re <b>f</b>or KB" → **S3 Vectors**.

### Retrieval pipelines (skill 3.2.8) 🆕

**What it is.** <b>Betw</b>een <b>a</b> <b>us</b>er's <b>ques</b>tion <b>a</b>nd <b>t</b>he <b>mod</b>el's <b>ans</b>wer <b>si</b>ts <b>a</b> <b>cha</b>in <b>o</b>f <b>ste</b>ps. <b>Desig</b>ning <b>th</b>at <b>cha</b>in <b>t</b>o <b>f</b>it <b>t</b>he <b>busi</b>ness <b>ne</b>ed (<b>spe</b>ed, <b>accu</b>racy, <b>ten</b>ant <b>isola</b>tion) <b>i</b>s <b>th</b>is <b>ski</b>ll.

**Stages:**
1. **Query understanding**: <b>rewr</b>ite/<b>exp</b>and/<b>decom</b>pose; <b>clas</b>sify <b>int</b>ent; <b>extr</b>act <b>filt</b>ers.
2. **Retrieval**: <b>vec</b>tor/<b>hyb</b>rid; <b>mult</b>iple <b>inde</b>xes/<b>sour</b>ces; <b>struc</b>tured <b>Struc</b>tured <b>Que</b>ry <b>Lang</b>uage (SQL).
3. **Rerank**.
4. **Filter/dedupe**.
5. **Context assembly**: <b>f</b>it <b>t</b>he <b>tok</b>en <b>bud</b>get, <b>ord</b>er, <b>ci</b>te.
6. **Generation**.
7. **Post-processing**: <b>guard</b>rails, <b>groun</b>ding <b>che</b>ck, <b>cita</b>tion <b>forma</b>tting.
8. **Logging/feedback**.

**Implementation choices (more control as you go down):**
- **`RetrieveAndGenerate`**: <b>ful</b>ly <b>mana</b>ged, <b>o</b>ne <b>ca</b>ll.
- **`Retrieve`** + <b>yo</b>ur <b>o</b>wn <b>pro</b>mpt/<b>orchest</b>ration: <b>mo</b>re <b>cont</b>rol.
- **Bedrock Flows**: <b>vis</b>ual <b>pipel</b>ines <b>wi</b>th KB/<b>pro</b>mpt/<b>Lam</b>bda <b>nod</b>es.
- <b>Lam</b>bda/<b>St</b>ep <b>Funct</b>ions/LangChain <b>o</b>n ECS.
- <b>Age</b>nts <b>doi</b>ng <b>agen</b>tic <b>retri</b>eval.

**Business needs mapping:**

| <b>Ne</b>ed | <b>D</b>o |
|---|---|
| <b>L</b>ow <b>late</b>ncy | <b>Few</b>er <b>ste</b>ps, <b>cach</b>ing |
| <b>Hi</b>gh <b>accu</b>racy | <b>Reran</b>king/<b>hyb</b>rid/<b>decompo</b>sition |
| <b>Mul</b>ti-<b>ten</b>ant | <b>Meta</b>data <b>filt</b>ers + <b>p</b>er-<b>ten</b>ant <b>inde</b>xes |
| <b>Fresh</b>ness | <b>Freq</b>uent <b>inges</b>tion |
| <b>Compl</b>iance | <b>Guard</b>rails + <b>citat</b>ions |

**Exam traps:**
- "<b>Ne</b>ed <b>cus</b>tom <b>pro</b>mpt <b>a</b>nd <b>po</b>st-<b>proce</b>ssing <b>aro</b>und <b>retri</b>eval" → **`Retrieve` API + own generation**.
- "<b>Vis</b>ual <b>n</b>o-<b>co</b>de <b>retri</b>eval <b>work</b>flow" → **Bedrock Flows**.

### Agent state management (skill 3.2.9) 🆕 `[also: AIP]`

**What it is.** <b>A</b>n LLM <b>i</b>s *<b>state</b>less*: <b>eve</b>ry <b>ca</b>ll <b>sta</b>rts <b>bla</b>nk. <b>F</b>or <b>a</b>n <b>age</b>nt <b>t</b>o <b>ho</b>ld <b>a</b> <b>conver</b>sation <b>o</b>r <b>fin</b>ish <b>a</b> <b>mul</b>ti-<b>st</b>ep <b>ta</b>sk, *<b>y</b>ou* <b>mu</b>st <b>sto</b>re <b>a</b>nd <b>r</b>e-<b>sup</b>ply <b>wh</b>at <b>happ</b>ened <b>s</b>o <b>f</b>ar. <b>Th</b>at <b>sto</b>red <b>inform</b>ation <b>i</b>s **state**.

**Session state (this conversation):** <b>hist</b>ory <b>a</b>nd <b>work</b>ing <b>varia</b>bles <b>p</b>er <b>sess</b>ion: <b>Bedr</b>ock <b>Age</b>nts **`sessionId`** <b>wi</b>th **session attributes** (<b>pers</b>ist <b>acr</b>oss <b>tur</b>ns) <b>a</b>nd **prompt session attributes** (<b>sin</b>gle <b>tu</b>rn); **AgentCore Runtime** <b>sess</b>ion <b>isola</b>tion <b>wi</b>th <b>p</b>er-<b>sess</b>ion <b>sta</b>te.

**Memory:**
- **Short-term**: <b>rec</b>ent <b>tur</b>ns <b>wit</b>hin <b>a</b> <b>sess</b>ion.
- **Long-term**: <b>fac</b>ts, <b>prefer</b>ences, <b>summa</b>ries <b>acr</b>oss <b>sess</b>ions.
- <b>Implemen</b>tations: **Bedrock Agents memory** (<b>sess</b>ion <b>summa</b>ries, <b>reten</b>tion <b>da</b>ys); **AgentCore Memory** (<b>sho</b>rt-<b>te</b>rm <b>eve</b>nts + <b>lo</b>ng-<b>te</b>rm <b>extra</b>cted <b>insi</b>ghts <b>wi</b>th <b>strat</b>egies <b>su</b>ch <b>a</b>s <b>sema</b>ntic <b>fac</b>ts, <b>us</b>er <b>prefer</b>ences, <b>summa</b>ries; <b>names</b>paces <b>p</b>er <b>us</b>er/<b>act</b>or).

**Custom state stores:**
- **DynamoDB**: <b>conver</b>sation/<b>sta</b>te <b>tab</b>les <b>key</b>ed <b>b</b>y <b>sess</b>ion/<b>us</b>er, <b>Ti</b>me <b>T</b>o <b>Li</b>ve (TTL) <b>f</b>or <b>autom</b>atic <b>exp</b>iry.
- **ElastiCache/MemoryDB**: <b>fa</b>st <b>sess</b>ion <b>cac</b>he.
- **S3**: <b>lar</b>ge <b>artif</b>acts.
- **Step Functions**: <b>work</b>flow <b>sta</b>te <b>f</b>or <b>lo</b>ng-<b>runn</b>ing <b>age</b>nt <b>tas</b>ks.

**Concerns:** <b>isola</b>tion <b>betw</b>een <b>use</b>rs/<b>tena</b>nts, <b>reten</b>tion/TTL <b>a</b>nd <b>priv</b>acy (<b>Perso</b>nally <b>Identi</b>fiable <b>Inform</b>ation [PII] <b>i</b>n <b>mem</b>ory), <b>si</b>ze <b>lim</b>its (<b>summa</b>rize <b>o</b>ld <b>cont</b>ext <b>t</b>o <b>f</b>it <b>cont</b>ext <b>wind</b>ows), <b>consis</b>tency <b>f</b>or <b>concu</b>rrent <b>requ</b>ests, <b>checkpo</b>inting <b>lo</b>ng <b>tas</b>ks.

**Exam traps:**
- "<b>Age</b>nt <b>sho</b>uld <b>reme</b>mber <b>us</b>er <b>prefer</b>ences <b>acr</b>oss <b>sess</b>ions" → **long-term memory (AgentCore Memory / Bedrock agent memory)**.
- "<b>Sto</b>re <b>conver</b>sation <b>sta</b>te <b>chea</b>ply <b>wi</b>th <b>autom</b>atic <b>exp</b>iry" → **DynamoDB + TTL**.

### GPU resource scaling for AI (skill 3.2.10) 🆕

**What it is.** GPUs <b>a</b>re <b>expen</b>sive <b>a</b>nd <b>sca</b>rce. <b>Scal</b>ing <b>th</b>em <b>we</b>ll <b>mea</b>ns <b>matc</b>hing GPU <b>cou</b>nt <b>t</b>o <b>dem</b>and, <b>fa</b>st, <b>with</b>out <b>pay</b>ing <b>f</b>or <b>id</b>le GPUs.

**SageMaker:**
- **Inference components** <b>sca</b>le <b>cop</b>ies <b>p</b>er <b>mod</b>el <b>a</b>nd <b>t</b>he <b>insta</b>nces <b>under</b>neath (**managed instance scaling**), <b>wi</b>th **scale to zero** <b>f</b>or <b>id</b>le <b>mod</b>els.
- <b>Concur</b>rency-<b>bas</b>ed <b>au</b>to <b>scal</b>ing.
- **Fast Model Loader** <b>a</b>nd **container caching** <b>shor</b>ten GPU <b>sca</b>le-<b>o</b>ut (<b>load</b>ing <b>a</b> <b>b</b>ig <b>mod</b>el <b>i</b>s <b>t</b>he <b>sl</b>ow <b>pa</b>rt).
- <b>Cho</b>ose GPU <b>siz</b>es <b>s</b>o <b>mult</b>iple <b>mod</b>els <b>sha</b>re <b>a</b> GPU <b>inst</b>ance; <b>Infer</b>ence <b>Recomm</b>ender.
- **Multi-model endpoints on GPU** (<b>Tri</b>ton); <b>asy</b>nc <b>endpo</b>ints <b>scal</b>ing <b>t</b>o <b>ze</b>ro.

**Training:** HyperPod (<b>au</b>to-<b>res</b>ume, <b>clus</b>ter <b>autosc</b>aling <b>o</b>n EKS), <b>Trai</b>ning <b>Pla</b>ns <b>f</b>or <b>rese</b>rved GPU <b>capa</b>city, <b>Sp</b>ot <b>wi</b>th <b>checkp</b>oints, <b>distri</b>buted <b>strat</b>egies.

**EKS:**
- **Karpenter** <b>provi</b>sions GPU <b>nod</b>es <b>o</b>n <b>dem</b>and (NodePools <b>wi</b>th GPU <b>inst</b>ance <b>typ</b>es).
- NVIDIA <b>dev</b>ice <b>plu</b>gin (<b>le</b>ts <b>Kuber</b>netes <b>s</b>ee GPUs).
- <b>Kuber</b>netes <b>Eve</b>nt-<b>Dri</b>ven <b>Autosc</b>aling (KEDA)/HPA (<b>Horiz</b>ontal <b>P</b>od <b>Autos</b>caler) <b>o</b>n <b>que</b>ue <b>dep</b>th <b>o</b>r GPU <b>metr</b>ics.
- <b>Ti</b>me-<b>slic</b>ing/<b>Mul</b>ti-<b>Inst</b>ance GPU (MIG) <b>t</b>o <b>sha</b>re <b>o</b>ne GPU <b>amo</b>ng <b>workl</b>oads.

**Monitoring signals:** `GPUUtilization`, `GPUMemoryUtilization`, <b>concur</b>rency, <b>que</b>ue <b>back</b>log, <b>late</b>ncy; **service quotas** <b>f</b>or GPU <b>inst</b>ance <b>typ</b>es <b>p</b>er <b>Reg</b>ion (<b>requ</b>est <b>incre</b>ases <b>ahe</b>ad <b>o</b>f <b>laun</b>ches).

**Exam traps:**
- "LLM <b>endpo</b>ints <b>id</b>le <b>a</b>t <b>nig</b>ht <b>b</b>ut GPUs <b>co</b>st <b>mon</b>ey" → **inference components scale to zero** (<b>o</b>r <b>asy</b>nc <b>sca</b>le <b>t</b>o <b>ze</b>ro).
- "<b>N</b>ew GPU <b>insta</b>nces <b>ta</b>ke <b>t</b>oo <b>lo</b>ng <b>t</b>o <b>ser</b>ve" → **Fast Model Loader/container caching**, <b>wa</b>rm <b>mini</b>mum <b>capa</b>city.
- "<b>C</b>an't <b>lau</b>nch p5 <b>insta</b>nces" → **service quota / capacity reservation (Training Plans)**.

### Agentic workflow infrastructure (skill 3.2.11) 🆕 `[also: AIP]`

**What it is.** <b>A</b> <b>produ</b>ction <b>age</b>nt <b>i</b>s <b>mo</b>re <b>th</b>an <b>a</b> <b>mod</b>el: <b>i</b>t <b>nee</b>ds <b>host</b>ing, <b>too</b>ls, <b>mem</b>ory, <b>secu</b>rity, <b>observa</b>bility <b>a</b>nd <b>a</b> <b>w</b>ay <b>t</b>o <b>r</b>un <b>lo</b>ng <b>tas</b>ks. <b>Th</b>is <b>ski</b>ll <b>i</b>s <b>know</b>ing <b>whi</b>ch AWS <b>serv</b>ice <b>fil</b>ls <b>ea</b>ch <b>sl</b>ot.

**Building blocks:**

| <b>Sl</b>ot | <b>Serv</b>ices |
|---|---|
| <b>Mod</b>el <b>acc</b>ess | <b>Bedr</b>ock |
| <b>Age</b>nt <b>runt</b>ime | **AgentCore Runtime** <b>o</b>r <b>Bedr</b>ock <b>Age</b>nts; ECS/EKS/<b>Lam</b>bda <b>f</b>or <b>cus</b>tom |
| <b>Too</b>ls | <b>Lam</b>bda <b>funct</b>ions, APIs <b>v</b>ia **AgentCore Gateway**/API <b>Gate</b>way, MCP <b>serv</b>ers |
| <b>Knowl</b>edge | <b>Bedr</b>ock <b>Knowl</b>edge <b>Bas</b>es |
| <b>Mem</b>ory | AgentCore <b>Mem</b>ory/DynamoDB |
| <b>Iden</b>tity | AgentCore <b>Iden</b>tity, <b>Cogn</b>ito, IAM |
| <b>Orchest</b>ration <b>f</b>or <b>mul</b>ti-<b>st</b>ep/<b>lo</b>ng <b>workf</b>lows | **Step Functions**, <b>Bedr</b>ock <b>Flo</b>ws, EventBridge, <b>Sim</b>ple <b>Que</b>ue <b>Serv</b>ice (SQS) <b>f</b>or <b>asy</b>nc <b>tas</b>ks |
| <b>Guard</b>rails | <b>Bedr</b>ock <b>Guard</b>rails |
| <b>Observa</b>bility | **AgentCore Observability** + CloudWatch, <b>X</b>-<b>R</b>ay/OpenTelemetry |
| <b>Netwo</b>rking | VPC, PrivateLink <b>endpo</b>ints <b>f</b>or <b>Bedr</b>ock/AgentCore |
| IaC | CloudFormation/CDK <b>f</b>or <b>age</b>nts, <b>alia</b>ses, <b>gate</b>ways |

**Patterns:**
- <b>Sin</b>gle <b>age</b>nt <b>wi</b>th <b>too</b>ls.
- <b>Super</b>visor + <b>speci</b>alist <b>age</b>nts (<b>mul</b>ti-<b>age</b>nt <b>collabo</b>ration/A2A).
- <b>Hum</b>an-<b>i</b>n-<b>t</b>he-<b>lo</b>op <b>appr</b>oval <b>v</b>ia <b>St</b>ep <b>Funct</b>ions <b>ta</b>sk <b>tok</b>ens (<b>t</b>he <b>work</b>flow <b>pau</b>ses <b>unt</b>il <b>a</b> <b>per</b>son <b>resp</b>onds) <b>o</b>r <b>ret</b>urn <b>o</b>f <b>cont</b>rol.
- <b>Eve</b>nt-<b>dri</b>ven <b>age</b>nts <b>trigg</b>ered <b>b</b>y EventBridge/SQS.

**Exam traps:**
- "<b>Dep</b>loy <b>a</b> <b>produ</b>ction <b>age</b>nt <b>plat</b>form <b>wi</b>th <b>too</b>ls, <b>mem</b>ory, <b>au</b>th <b>a</b>nd <b>trac</b>ing <b>wi</b>th <b>mini</b>mal <b>cus</b>tom <b>inf</b>ra" → **AgentCore (Runtime + Gateway + Memory + Identity + Observability)**.

---

## Task 3.3: Orchestration and CI/CD for MLOps

> **Why this task exists.** **MLOps** <b>i</b>s DevOps <b>appl</b>ied <b>t</b>o ML: <b>auto</b>mate <b>buil</b>ding, <b>test</b>ing, <b>deplo</b>ying <b>a</b>nd <b>retra</b>ining <b>s</b>o <b>rele</b>ases <b>a</b>re <b>sa</b>fe, <b>repea</b>table <b>a</b>nd <b>rever</b>sible. **CI/CD** (<b>Conti</b>nuous <b>Integr</b>ation / <b>Conti</b>nuous <b>Deli</b>very) <b>mea</b>ns <b>eve</b>ry <b>cha</b>nge <b>i</b>s <b>automat</b>ically <b>bui</b>lt, <b>tes</b>ted <b>a</b>nd (<b>i</b>f <b>i</b>t <b>pas</b>ses) <b>ship</b>ped. <b>I</b>n ML, <b>t</b>he "<b>co</b>de" <b>y</b>ou <b>vers</b>ion <b>incl</b>udes <b>da</b>ta, <b>mod</b>els <b>a</b>nd, <b>f</b>or GenAI, <b>prom</b>pts <b>a</b>nd <b>age</b>nts.

### Automated deployment strategies and rollback (skill 3.3.1) `[also: DOP]`

**What it is.** <b>Repla</b>cing <b>a</b> <b>li</b>ve <b>mod</b>el <b>i</b>s <b>ris</b>ky: <b>t</b>he <b>n</b>ew <b>o</b>ne <b>mig</b>ht <b>b</b>e <b>slo</b>wer <b>o</b>r <b>wor</b>se. <b>Deplo</b>yment <b>strat</b>egies <b>lim</b>it <b>t</b>he <b>dam</b>age <b>b</b>y <b>shif</b>ting <b>traf</b>fic <b>gradu</b>ally <b>a</b>nd <b>watc</b>hing <b>ala</b>rms, <b>wi</b>th <b>a</b>n <b>autom</b>atic <b>w</b>ay <b>ba</b>ck. <b>Anal</b>ogy: <b>open</b>ing <b>a</b> <b>n</b>ew <b>chec</b>kout <b>la</b>ne <b>f</b>or <b>a</b> <b>f</b>ew <b>custo</b>mers <b>fir</b>st.

**SageMaker deployment guardrails** (<b>us</b>ed <b>o</b>n `update_endpoint`):
- **Blue/green**: <b>r</b>un <b>t</b>he <b>n</b>ew <b>fle</b>et ("<b>gre</b>en") <b>bes</b>ide <b>t</b>he <b>o</b>ld ("<b>bl</b>ue"), <b>th</b>en <b>mo</b>ve <b>traf</b>fic. <b>Traf</b>fic-<b>shif</b>ting <b>mod</b>es:
  - **All at once**: <b>swi</b>tch <b>every</b>thing <b>immedi</b>ately, <b>th</b>en <b>ke</b>ep <b>bl</b>ue <b>dur</b>ing <b>a</b> <b>ba</b>ke <b>per</b>iod.
  - **Canary**: <b>se</b>nd <b>a</b> <b>sma</b>ll <b>perce</b>ntage <b>fir</b>st; <b>i</b>f <b>heal</b>thy, <b>se</b>nd <b>t</b>he <b>re</b>st <b>aft</b>er <b>a</b> **bake period** (<b>a</b> <b>wat</b>ch <b>ti</b>me).
  - **Linear**: <b>shi</b>ft <b>i</b>n <b>equ</b>al <b>ste</b>ps (<b>e</b>.<b>g</b>., 10% <b>a</b>t <b>a</b> <b>ti</b>me).
- **Rolling deployments**: <b>upd</b>ate <b>insta</b>nces <b>i</b>n <b>batc</b>hes; <b>nee</b>ds <b>le</b>ss <b>ext</b>ra <b>capa</b>city, <b>go</b>od <b>f</b>or <b>lar</b>ge/GPU <b>fle</b>ets.
- **Auto-rollback** <b>wh</b>en <b>speci</b>fied **CloudWatch alarms** <b>fi</b>re <b>dur</b>ing <b>t</b>he <b>ba</b>ke <b>per</b>iod; <b>a</b> <b>termin</b>ation <b>wa</b>it <b>kee</b>ps <b>t</b>he <b>o</b>ld <b>fle</b>et <b>aro</b>und.

**Other mechanisms:**
- **[Shadow testing](00-ml-basics.md#online-vs-offline-evaluation)** <b>bef</b>ore <b>promo</b>tion; **A/B production variants** <b>wi</b>th <b>weig</b>hts (`update_endpoint_weights_and_capacities`).
- **Bedrock**: <b>swi</b>tch <b>age</b>nt **aliases** <b>t</b>o <b>n</b>ew <b>vers</b>ions (<b>ro</b>ll <b>ba</b>ck <b>b</b>y <b>repoi</b>nting), <b>Provis</b>ioned <b>Throu</b>ghput <b>assoc</b>iated <b>wi</b>th <b>mod</b>el <b>vers</b>ions, <b>pro</b>mpt <b>vers</b>ions <b>i</b>n <b>Pro</b>mpt <b>Manag</b>ement.
- **CodeDeploy/CloudFormation** <b>roll</b>back <b>f</b>or <b>surrou</b>nding <b>a</b>pp <b>infrast</b>ructure; CodePipeline <b>sta</b>ge <b>roll</b>back.

**Exam traps:**
- "<b>Shi</b>ft 10% <b>o</b>f <b>endp</b>oint <b>traf</b>fic <b>t</b>o <b>t</b>he <b>n</b>ew <b>mod</b>el, <b>ro</b>ll <b>ba</b>ck <b>automat</b>ically <b>o</b>n <b>err</b>or <b>ala</b>rm" → **deployment guardrails canary + alarms**.
- "<b>Upd</b>ate <b>a</b> <b>hu</b>ge GPU <b>fle</b>et <b>with</b>out <b>doub</b>ling <b>capa</b>city" → **rolling deployment**.

### AWS developer tools for MLOps (skill 3.3.2) `[also: DOP]`

**What it is.** AWS's CI/CD <b>tool</b>set, <b>ea</b>ch <b>wi</b>th <b>o</b>ne <b>j</b>ob, <b>chai</b>ned <b>in</b>to <b>a</b> <b>pipe</b>line.

| <b>To</b>ol | <b>J</b>ob |
|---|---|
| **CodeConnections** | <b>Lin</b>ks <b>t</b>o GitHub/GitLab/<b>Bitbu</b>cket <b>s</b>o <b>pipel</b>ines <b>c</b>an <b>re</b>ad <b>yo</b>ur <b>re</b>po |
| **CodeCommit** | AWS-<b>hos</b>ted <b>G</b>it <b>reposi</b>tories (<b>f</b>or <b>exis</b>ting <b>custo</b>mers) |
| **CodeBuild** | <b>Ru</b>ns <b>bui</b>ld/<b>te</b>st <b>comm</b>ands <b>defi</b>ned <b>i</b>n `buildspec.yml`: <b>un</b>it <b>tes</b>ts, <b>li</b>nt, <b>bui</b>ld <b>conta</b>iners, <b>sta</b>rt SageMaker <b>pipel</b>ines <b>v</b>ia SDK. <b>Opti</b>ons: <b>privi</b>leged <b>mo</b>de <b>f</b>or <b>Doc</b>ker, VPC <b>con</b>fig, <b>e</b>nv <b>fr</b>om <b>Secr</b>ets <b>Mana</b>ger/<b>Param</b>eter <b>Sto</b>re |
| **CodePipeline** | <b>T</b>he <b>conv</b>eyor <b>be</b>lt: <b>sou</b>rce → <b>bui</b>ld → <b>dep</b>loy-<b>stag</b>ing → <b>te</b>st → <b>man</b>ual <b>appr</b>oval → <b>dep</b>loy-<b>pr</b>od. <b>Us</b>es CloudFormation <b>dep</b>loy <b>acti</b>ons; <b>cro</b>ss-<b>acco</b>unt <b>rol</b>es + <b>a</b> KMS <b>k</b>ey <b>f</b>or <b>artif</b>acts |
| **CodeDeploy** | <b>Bl</b>ue/<b>gre</b>en <b>deploy</b>ments <b>f</b>or <b>Lam</b>bda/ECS/EC2 <b>par</b>ts <b>o</b>f ML <b>ap</b>ps |

**SageMaker Projects** <b>templ</b>ates <b>provi</b>sion <b>the</b>se <b>f</b>or <b>mod</b>el <b>bui</b>ld <b>a</b>nd <b>dep</b>loy <b>rep</b>os.

**Troubleshooting checklist:**
- <b>Pipe</b>line <b>sou</b>rce <b>permis</b>sions (CodeConnections <b>authori</b>zation).
- CodeBuild <b>ro</b>le <b>lac</b>ks `sagemaker:*` <b>o</b>r `iam:PassRole` <b>f</b>or <b>t</b>he SageMaker <b>execu</b>tion <b>ro</b>le (**`iam:PassRole`** <b>le</b>ts <b>o</b>ne <b>serv</b>ice <b>ha</b>nd <b>a</b> <b>ro</b>le <b>t</b>o <b>anot</b>her; <b>with</b>out <b>i</b>t, <b>star</b>ting <b>a</b> SageMaker <b>j</b>ob <b>fai</b>ls).
- <b>Arti</b>fact <b>buc</b>ket/KMS <b>cro</b>ss-<b>acco</b>unt <b>acc</b>ess.
- `buildspec` <b>err</b>ors (<b>che</b>ck CloudWatch <b>lo</b>gs).
- CloudFormation <b>sta</b>ck <b>eve</b>nts <b>f</b>or <b>endp</b>oint <b>fail</b>ures (`CREATE_FAILED` <b>wi</b>th <b>a</b> <b>rea</b>son, <b>e</b>.<b>g</b>., <b>ima</b>ge <b>n</b>ot <b>fou</b>nd, <b>quo</b>ta <b>exce</b>eded, <b>hea</b>lth <b>che</b>ck <b>fail</b>ure).

**Exam traps:**
- "CodeBuild <b>fai</b>ls <b>star</b>ting <b>a</b> SageMaker <b>trai</b>ning <b>j</b>ob: AccessDenied <b>i</b>am:PassRole" → <b>gra</b>nt **`iam:PassRole`** <b>o</b>n <b>t</b>he <b>execu</b>tion <b>ro</b>le.
- "<b>Dep</b>loy <b>mod</b>els <b>t</b>o <b>a</b> <b>pr</b>od <b>acco</b>unt <b>fr</b>om <b>a</b> <b>too</b>ls <b>acco</b>unt" → **cross-account CodePipeline + CloudFormation**.

### Configuring training and inference jobs (skill 3.3.3)

**What it is.** <b>Eve</b>ry SageMaker <b>j</b>ob <b>i</b>s <b>descr</b>ibed <b>b</b>y <b>a</b> <b>configu</b>ration; <b>mo</b>st <b>ex</b>am <b>quest</b>ions <b>a</b>re "<b>whi</b>ch <b>sett</b>ing <b>fix</b>es <b>th</b>is?".

**Training jobs:**
- <b>Algor</b>ithm/<b>ima</b>ge, <b>hyperpar</b>ameters, <b>inp</b>ut <b>chan</b>nels <b>a</b>nd <b>mod</b>es, <b>out</b>put <b>pa</b>th, <b>inst</b>ance <b>ty</b>pe/<b>cou</b>nt, <b>vol</b>ume <b>si</b>ze.
- **`MaxRuntimeInSeconds`**: <b>ha</b>rd <b>ti</b>me <b>lim</b>it (<b>defa</b>ult 24 <b>hou</b>rs; <b>a</b> <b>j</b>ob <b>runn</b>ing <b>lon</b>ger <b>i</b>s <b>stop</b>ped).
- **Spot**: `EnableManagedSpotTraining`, `MaxWaitTimeInSeconds`, <b>check</b>point S3 URI.
- VPC; <b>encry</b>ption (<b>vol</b>ume KMS <b>k</b>ey, <b>out</b>put KMS <b>k</b>ey, <b>int</b>er-<b>conta</b>iner <b>encry</b>ption); **network isolation**.
- <b>Met</b>ric <b>defini</b>tions, <b>Debu</b>gger/<b>Prof</b>iler <b>conf</b>igs, **warm pools**, <b>ta</b>gs, <b>enviro</b>nment <b>varia</b>bles, <b>distri</b>bution <b>sett</b>ings.

**Processing jobs** (<b>prepr</b>ocess/<b>eval</b>uate) <b>a</b>nd **batch transform jobs**:
- `MaxPayloadInMB`, `MaxConcurrentTransforms`.
- `BatchStrategy` (SingleRecord/MultiRecord).
- `SplitType` (<b>Li</b>ne/RecordIO): <b>h</b>ow <b>t</b>o <b>c</b>ut <b>t</b>he <b>inp</b>ut <b>fi</b>le <b>in</b>to <b>reco</b>rds.
- `AssembleWith`: <b>h</b>ow <b>t</b>o <b>comb</b>ine <b>outp</b>uts.
- `JoinSource=Input` <b>kee</b>ps <b>t</b>he <b>inp</b>ut (<b>li</b>ke <b>a</b>n ID <b>col</b>umn) <b>bes</b>ide <b>ea</b>ch <b>predi</b>ction.
- `InputFilter`/`OutputFilter` (JSONPath <b>expres</b>sions <b>choo</b>sing <b>whi</b>ch <b>fie</b>lds <b>g</b>o <b>i</b>n <b>a</b>nd <b>o</b>ut).

**Inference endpoints:** <b>endp</b>oint <b>conf</b>igs (<b>vari</b>ants, <b>inst</b>ance <b>typ</b>es, <b>da</b>ta <b>capt</b>ure, <b>asy</b>nc/<b>serve</b>rless <b>con</b>fig), <b>conta</b>iner <b>enviro</b>nment, <b>time</b>outs.

**Exam traps:**
- "<b>Bat</b>ch <b>trans</b>form <b>out</b>put <b>mu</b>st <b>incl</b>ude <b>t</b>he <b>rec</b>ord ID <b>fr</b>om <b>inp</b>ut" → **`JoinSource=Input` + filters**.
- "<b>Trai</b>ning <b>j</b>ob <b>kil</b>led <b>aft</b>er 24 <b>hou</b>rs" → **`MaxRuntimeInSeconds`**.

### Automated testing in ML/AI CI/CD (skill 3.3.4)

**What it is.** <b>I</b>n <b>ordi</b>nary <b>soft</b>ware, <b>tes</b>ts <b>gua</b>rd <b>t</b>he <b>co</b>de. <b>I</b>n ML <b>the</b>re <b>a</b>re *<b>thr</b>ee* <b>thi</b>ngs <b>t</b>o <b>gua</b>rd: <b>t</b>he <b>co</b>de, <b>t</b>he <b>da</b>ta <b>a</b>nd <b>t</b>he <b>mod</b>el. <b>A</b> <b>pipe</b>line <b>sho</b>uld <b>ref</b>use <b>t</b>o <b>sh</b>ip <b>anyt</b>hing <b>th</b>at <b>fai</b>ls <b>i</b>ts <b>tes</b>ts.

**Code tests:** <b>un</b>it <b>tes</b>ts <b>f</b>or <b>preproc</b>essing/<b>feat</b>ure <b>co</b>de, <b>infer</b>ence <b>hand</b>ler <b>tes</b>ts, <b>conta</b>iner <b>tes</b>ts (<b>loc</b>al <b>mo</b>de), IaC <b>tes</b>ts (<b>c</b>fn-<b>li</b>nt, CDK <b>asser</b>tions).

**Data tests:** <b>sch</b>ema <b>a</b>nd <b>qual</b>ity <b>che</b>cks (<b>Gl</b>ue <b>Da</b>ta <b>Qual</b>ity, <b>Gre</b>at <b>Expect</b>ations/<b>Dee</b>qu), [<b>dri</b>ft](00-ml-basics.md#drift) <b>v</b>s <b>trai</b>ning <b>da</b>ta.

**Model tests:**
- <b>Evalu</b>ation <b>metr</b>ics <b>v</b>s <b>thres</b>holds: **SageMaker Pipelines `ConditionStep`** <b>rea</b>ds <b>t</b>he <b>evalu</b>ation <b>rep</b>ort <b>a</b>nd <b>on</b>ly <b>regis</b>ters/<b>depl</b>oys <b>i</b>f, <b>e</b>.<b>g</b>., <b>Ar</b>ea <b>Und</b>er <b>t</b>he <b>Cur</b>ve (AUC) ≥ <b>base</b>line.
- [<b>Bi</b>as](00-ml-basics.md#bias-in-data) <b>che</b>cks (<b>Clar</b>ify <b>st</b>ep), <b>explain</b>ability <b>che</b>cks.
- [<b>Regre</b>ssion](00-ml-basics.md#supervised-unsupervised-self-supervised-and-reinforcement-learning) <b>tes</b>ts <b>o</b>n <b>gol</b>den <b>data</b>sets (<b>a</b> "<b>regre</b>ssion" <b>he</b>re <b>mea</b>ns <b>a</b> <b>n</b>ew <b>vers</b>ion <b>scor</b>ing *<b>wor</b>se* <b>th</b>an <b>bef</b>ore <b>o</b>n <b>a</b> <b>fix</b>ed <b>trus</b>ted <b>data</b>set).
- <b>Perfor</b>mance/<b>lo</b>ad <b>tes</b>ts (<b>Infer</b>ence <b>Recomm</b>ender <b>lo</b>ad <b>tes</b>ts), **shadow tests**.
- <b>Integr</b>ation <b>tes</b>ts <b>agai</b>nst <b>stag</b>ing <b>endpo</b>ints (<b>inv</b>oke <b>a</b>nd <b>vali</b>date <b>respo</b>nses).
- <b>Secu</b>rity <b>sca</b>ns (<b>Inspe</b>ctor <b>f</b>or <b>ima</b>ges).

**GenAI tests:** <b>pro</b>mpt <b>regre</b>ssion <b>sui</b>tes, [LLM-<b>a</b>s-<b>a</b>-<b>jud</b>ge](00-ml-basics.md#nlp-and-generation-metrics) <b>scor</b>ing, <b>guard</b>rail <b>tes</b>ts (<b>r</b>ed-<b>te</b>am <b>prom</b>pts), RAG <b>evalu</b>ation <b>o</b>n <b>gol</b>den <b>Q</b>&<b>A</b> (<b>Dom</b>ain 2).

**Exam traps:**
- "<b>On</b>ly <b>dep</b>loy <b>mod</b>els <b>th</b>at <b>be</b>at <b>t</b>he <b>curr</b>ent <b>mod</b>el's AUC" → **Pipelines ConditionStep + evaluation step**.
- "<b>Ver</b>ify <b>stag</b>ing <b>endp</b>oint <b>bef</b>ore <b>pr</b>od" → **integration test stage + manual approval**.

### Retraining mechanisms (skill 3.3.5)

**What it is.** <b>Mod</b>els <b>g</b>o <b>sta</b>le <b>a</b>s <b>t</b>he <b>wor</b>ld <b>chan</b>ges (<b>s</b>ee <b>dri</b>ft). *<b>Retra</b>ining* <b>automat</b>ically <b>refre</b>shes <b>th</b>em. <b>Y</b>ou <b>ne</b>ed <b>a</b> **trigger** (<b>wh</b>en), <b>a</b>nd <b>a</b> **pipeline** (<b>wh</b>at).

**Triggers:**
- **Scheduled**: EventBridge <b>Sched</b>uler → `StartPipelineExecution`.
- **Data arrival**: S3 <b>eve</b>nt/EventBridge <b>o</b>n <b>a</b> <b>n</b>ew <b>da</b>ta <b>parti</b>tion.
- **Drift/quality alarms**: <b>Mod</b>el <b>Moni</b>tor <b>viola</b>tions → CloudWatch <b>ala</b>rm/EventBridge → <b>Lam</b>bda → <b>sta</b>rt <b>retra</b>ining <b>pipe</b>line.
- **Performance decline** <b>meas</b>ured <b>wi</b>th <b>gro</b>und-<b>tru</b>th [<b>lab</b>els](00-ml-basics.md#features-labels-and-examples).
- <b>Man</b>ual.

**Pipeline:** <b>proc</b>ess <b>n</b>ew <b>da</b>ta → <b>tra</b>in (<b>wa</b>rm <b>sta</b>rt/<b>increm</b>ental <b>whe</b>re <b>suppo</b>rted) → <b>eval</b>uate <b>v</b>s <b>curr</b>ent <b>mod</b>el → <b>condit</b>ional <b>regi</b>ster (<b>pend</b>ing <b>appr</b>oval) → <b>appr</b>oval (<b>man</b>ual <b>o</b>r <b>autom</b>atic) → <b>dep</b>loy <b>v</b>ia <b>guard</b>rails.

**Exam traps:**
- "<b>Retr</b>ain <b>automat</b>ically <b>wh</b>en <b>Mod</b>el <b>Moni</b>tor <b>dete</b>cts <b>dri</b>ft" → **Model Monitor → CloudWatch alarm/EventBridge → SageMaker Pipelines**.

### Model versioning: SageMaker Model Registry and MLflow (skill 3.3.6)

**What it is.** <b>A</b> **model registry** <b>i</b>s <b>a</b> <b>catal</b>ogue <b>o</b>f <b>eve</b>ry <b>mod</b>el <b>vers</b>ion <b>wi</b>th <b>i</b>ts <b>metr</b>ics <b>a</b>nd <b>appr</b>oval <b>sta</b>tus, <b>li</b>ke <b>a</b> <b>libr</b>ary <b>wi</b>th <b>che</b>ck-<b>o</b>ut <b>reco</b>rds. <b>I</b>t <b>answ</b>ers "<b>whi</b>ch <b>mod</b>el <b>i</b>s <b>i</b>n <b>produ</b>ction, <b>w</b>ho <b>appr</b>oved <b>i</b>t, <b>a</b>nd <b>wh</b>at <b>prod</b>uced <b>i</b>t?".

**SageMaker Model Registry:**
- **Model package groups**: <b>o</b>ne <b>p</b>er ML <b>prob</b>lem; <b>ea</b>ch <b>cont</b>ains **model package versions** <b>wi</b>th <b>artif</b>acts, <b>conta</b>iner <b>ima</b>ge, <b>metr</b>ics, <b>Clar</b>ify <b>repo</b>rts, <b>mod</b>el <b>ca</b>rd, <b>line</b>age.
- **Approval status**: `PendingManualApproval` → `Approved`/`Rejected`. <b>Sta</b>tus <b>chan</b>ges <b>em</b>it **EventBridge** <b>eve</b>nts, <b>us</b>ed <b>t</b>o <b>trig</b>ger <b>deplo</b>yment.
- <b>Cro</b>ss-<b>acco</b>unt <b>shar</b>ing (<b>reso</b>urce <b>poli</b>cies), <b>stag</b>ing <b>meta</b>data, **model collections** <b>f</b>or <b>organi</b>zation.

**MLflow on SageMaker AI:** MLflow <b>Mod</b>el <b>Regi</b>stry <b>vers</b>ions/<b>alia</b>ses, <b>syn</b>ced <b>t</b>o SageMaker <b>Mod</b>el <b>Regi</b>stry <b>f</b>or <b>deplo</b>yment.

**Audit/repeatability:** <b>line</b>age <b>trac</b>king (<b>da</b>ta, <b>co</b>de, <b>jo</b>bs → <b>mod</b>el → <b>endp</b>oint), <b>mod</b>el <b>car</b>ds <b>f</b>or <b>gover</b>nance, **SageMaker Model Dashboard** (<b>a</b>ll <b>mod</b>els/<b>endpo</b>ints <b>wi</b>th <b>monit</b>oring <b>sta</b>tus).

**Exam traps:**
- "<b>Dep</b>loy <b>on</b>ly <b>appr</b>oved <b>mod</b>els <b>a</b>nd <b>ke</b>ep <b>aud</b>it <b>tra</b>il <b>o</b>f <b>vers</b>ions" → **Model Registry with approval status + EventBridge**.
- "<b>Fi</b>nd <b>whi</b>ch <b>data</b>set <b>prod</b>uced <b>mod</b>el v7" → **lineage**.

### Managing prompts (skill 3.3.7) 🆕 `[also: AIP]`

**What it is.** <b>F</b>or <b>gener</b>ative <b>ap</b>ps <b>t</b>he *<b>pro</b>mpt <b>i</b>s <b>co</b>de*: <b>chan</b>ging <b>a</b> <b>wo</b>rd <b>c</b>an <b>cha</b>nge <b>behav</b>iour. <b>Ha</b>rd-<b>cod</b>ing <b>prom</b>pts <b>i</b>n <b>t</b>he <b>a</b>pp <b>mea</b>ns <b>a</b> <b>rede</b>ploy <b>f</b>or <b>eve</b>ry <b>twe</b>ak <b>a</b>nd <b>n</b>o <b>hist</b>ory. **Bedrock Prompt Management** <b>sto</b>res <b>prom</b>pts <b>centr</b>ally, <b>wi</b>th <b>vers</b>ions.

**Features:**
- <b>Prom</b>pts <b>wi</b>th **variables** (`{{customer_name}}`), <b>mod</b>el <b>a</b>nd <b>infer</b>ence <b>configu</b>ration, <b>sys</b>tem <b>instru</b>ctions, <b>to</b>ol <b>configu</b>ration.
- **Variants**: <b>comp</b>are <b>mod</b>els/<b>word</b>ings <b>si</b>de <b>b</b>y <b>si</b>de.
- **Versions**: <b>immut</b>able <b>snaps</b>hots <b>refer</b>enced <b>b</b>y <b>Ama</b>zon <b>Reso</b>urce <b>Na</b>me (ARN) <b>fr</b>om <b>ap</b>ps (`Converse` <b>wi</b>th <b>pro</b>mpt ARN), <b>Bedr</b>ock <b>Flo</b>ws <b>a</b>nd <b>age</b>nts.
- **Prompt optimization**: <b>rewr</b>ites <b>prom</b>pts <b>f</b>or <b>a</b> <b>cho</b>sen <b>mod</b>el.
- IAM <b>cont</b>rol <b>a</b>nd <b>tagg</b>ing.

**Practices:** <b>ke</b>ep <b>prom</b>pts <b>i</b>n <b>vers</b>ion <b>cont</b>rol <b>a</b>s <b>co</b>de <b>t</b>oo, <b>r</b>un <b>pro</b>mpt <b>regre</b>ssion <b>tes</b>ts <b>bef</b>ore <b>promo</b>ting <b>a</b> <b>vers</b>ion, <b>enviro</b>nment-<b>spec</b>ific <b>vers</b>ions (<b>d</b>ev → <b>pr</b>od), <b>aud</b>it <b>w</b>ho <b>chan</b>ged <b>wh</b>at.

**Exam traps:**
- "<b>Upd</b>ate <b>chat</b>bot <b>pro</b>mpt <b>with</b>out <b>redepl</b>oying <b>t</b>he <b>a</b>pp, <b>wi</b>th <b>roll</b>back" → **Prompt Management versions** <b>refer</b>enced <b>b</b>y <b>t</b>he <b>a</b>pp.
- "<b>Comp</b>are <b>t</b>wo <b>pro</b>mpt <b>word</b>ings <b>acr</b>oss <b>mod</b>els" → **prompt variants**.

### Agent deployment pipelines and version management (skill 3.3.8) 🆕 `[also: AIP]`

**What it is.** <b>Age</b>nts <b>ha</b>ve <b>configu</b>ration (<b>instru</b>ctions, <b>too</b>ls, <b>knowl</b>edge) <b>th</b>at <b>mu</b>st <b>b</b>e <b>rele</b>ased <b>a</b>nd <b>rol</b>led <b>ba</b>ck <b>li</b>ke <b>soft</b>ware. <b>T</b>he <b>patt</b>ern: **immutable versions** <b>pl</b>us **movable aliases/endpoints** <b>th</b>at <b>poi</b>nt <b>t</b>o <b>a</b> <b>vers</b>ion.

**Bedrock Agents:**
- <b>Work</b>ing <b>dra</b>ft → **prepare** → <b>cre</b>ate **version** (<b>immut</b>able <b>snap</b>shot <b>o</b>f <b>con</b>fig, <b>act</b>ion <b>gro</b>ups, KBs).
- <b>A</b>n **alias** <b>poi</b>nts <b>t</b>o <b>a</b> <b>vers</b>ion (<b>e</b>.<b>g</b>., `prod`, `staging`); <b>ap</b>ps <b>ca</b>ll <b>t</b>he <b>ali</b>as.
- <b>Prom</b>ote <b>b</b>y <b>upda</b>ting <b>ali</b>as <b>rout</b>ing; <b>ro</b>ll <b>ba</b>ck <b>b</b>y <b>repoi</b>nting.
- IaC <b>wi</b>th CloudFormation (`AWS::Bedrock::Agent`, `AgentAlias`).

**AgentCore Runtime:**
- <b>Age</b>nt <b>co</b>de <b>pack</b>aged <b>a</b>s <b>conta</b>iner (ECR) <b>o</b>r <b>co</b>de <b>bun</b>dle.
- <b>Runt</b>ime **versions** <b>a</b>re <b>crea</b>ted <b>o</b>n <b>upd</b>ate; **endpoints** <b>poi</b>nt <b>t</b>o <b>vers</b>ions (<b>t</b>he DEFAULT <b>endp</b>oint <b>us</b>es <b>t</b>he <b>lat</b>est; <b>cus</b>tom <b>endpo</b>ints <b>p</b>in <b>vers</b>ions).
- <b>Dep</b>loy <b>v</b>ia CLI/SDK/IaC; <b>Gate</b>way <b>targ</b>ets <b>versi</b>oned <b>wi</b>th APIs.

**Pipeline:** <b>G</b>it → CodeBuild (<b>un</b>it <b>tes</b>ts <b>f</b>or <b>too</b>ls, <b>li</b>nt, <b>conta</b>iner <b>bui</b>ld, <b>pro</b>mpt/<b>age</b>nt <b>evalu</b>ation <b>tes</b>ts) → <b>dep</b>loy <b>t</b>o <b>stag</b>ing <b>ali</b>as/<b>endp</b>oint → <b>autom</b>ated <b>evalu</b>ation (<b>ta</b>sk <b>succ</b>ess <b>ra</b>te, <b>to</b>ol-<b>ca</b>ll <b>correc</b>tness, <b>guard</b>rail <b>tes</b>ts) → <b>appr</b>oval → <b>upd</b>ate <b>pr</b>od <b>ali</b>as/<b>endp</b>oint → <b>moni</b>tor (AgentCore <b>Observa</b>bility) → <b>roll</b>back <b>o</b>n <b>ala</b>rms.

**Exam traps:**
- "<b>Ro</b>ll <b>ba</b>ck <b>a</b>n <b>age</b>nt <b>t</b>o <b>i</b>ts <b>prev</b>ious <b>configu</b>ration <b>insta</b>ntly" → **point alias to previous version**.
- "<b>Auto</b>mate <b>age</b>nt <b>rele</b>ases <b>wi</b>th <b>tes</b>ts" → **CodePipeline + evaluation stage + alias update**.

### AI model testing frameworks and prompt testing (skill 3.3.9) 🆕 `[also: AIP]`

**What it is.** <b>Test</b>ing <b>gener</b>ative <b>out</b>put <b>i</b>s <b>har</b>der <b>th</b>an <b>test</b>ing <b>co</b>de <b>beca</b>use <b>answ</b>ers <b>va</b>ry. <b>Y</b>ou <b>te</b>st *<b>prope</b>rties* <b>o</b>f <b>t</b>he <b>out</b>put <b>o</b>n <b>a</b> <b>fix</b>ed <b>s</b>et <b>o</b>f <b>inp</b>uts, <b>a</b>nd <b>y</b>ou <b>r</b>e-<b>r</b>un <b>i</b>t <b>o</b>n <b>eve</b>ry <b>cha</b>nge.

**Prompt testing:**
- **Golden datasets**: <b>inp</b>uts <b>pl</b>us <b>expe</b>cted <b>prope</b>rties.
- <b>Asser</b>tions: <b>cont</b>ains/<b>reg</b>ex/JSON <b>sch</b>ema <b>vali</b>dity/<b>len</b>gth.
- <b>Sema</b>ntic <b>simil</b>arity <b>t</b>o <b>refer</b>ences; **LLM-as-a-judge** <b>rubr</b>ics.
- <b>Saf</b>ety <b>tes</b>ts (<b>jailb</b>reak, <b>pro</b>mpt <b>injec</b>tion, PII [<b>leak</b>age](00-ml-basics.md#data-leakage) <b>pro</b>bes).
- <b>Co</b>st/<b>late</b>ncy <b>budg</b>ets <b>p</b>er <b>pro</b>mpt.
- <b>R</b>un <b>o</b>n <b>eve</b>ry <b>pro</b>mpt/<b>mod</b>el <b>cha</b>nge <b>i</b>n CI (CodeBuild) <b>usi</b>ng <b>Bedr</b>ock APIs <b>o</b>r **Bedrock evaluation jobs**; <b>comp</b>are <b>vers</b>ions/<b>vari</b>ants.

**Model testing:** <b>Bedr</b>ock **model evaluation** (<b>autom</b>atic/<b>hum</b>an/<b>jud</b>ge), **fmeval** (<b>Clar</b>ify FM <b>evalu</b>ation <b>libr</b>ary: <b>accu</b>racy, <b>robus</b>tness, <b>toxi</b>city, <b>stereo</b>typing), RAG <b>evalu</b>ation, <b>regre</b>ssion <b>v</b>s <b>base</b>line, <b>A</b>/<b>B</b> <b>i</b>n <b>produ</b>ction.

**Exam traps:**
- "<b>Prev</b>ent <b>pro</b>mpt <b>chan</b>ges <b>fr</b>om <b>degra</b>ding <b>ans</b>wer <b>qual</b>ity" → **automated prompt regression tests with LLM-as-a-judge in CI**.

### FM deployment automation with fine-tuned model versioning (skill 3.3.10) 🆕

**What it is.** <b>Fi</b>ne-<b>tun</b>ing <b>prod</b>uces <b>a</b> <b>n</b>ew <b>mod</b>el <b>vers</b>ion <b>ea</b>ch <b>ti</b>me. <b>Autom</b>ation <b>sho</b>uld <b>tra</b>in, <b>te</b>st <b>a</b>nd <b>prom</b>ote <b>i</b>t, <b>a</b>nd <b>ke</b>ep <b>t</b>he <b>o</b>ld <b>o</b>ne <b>f</b>or <b>roll</b>back.

**Bedrock flow:**
1. <b>Customi</b>zation <b>j</b>ob (`CreateModelCustomizationJob`) <b>prod</b>uces <b>a</b> **custom model**, <b>versi</b>oned <b>b</b>y <b>na</b>me/ARN <b>wi</b>th <b>j</b>ob <b>meta</b>data (<b>ba</b>se <b>mod</b>el, <b>hyperpar</b>ameters, <b>trai</b>ning <b>da</b>ta).
2. <b>Eval</b>uate <b>i</b>t.
3. **Create Provisioned Throughput** (<b>o</b>r <b>u</b>se <b>o</b>n-<b>dem</b>and <b>whe</b>re <b>suppo</b>rted) <b>f</b>or <b>t</b>he <b>n</b>ew <b>cus</b>tom <b>mod</b>el.
4. <b>Upd</b>ate <b>applic</b>ation <b>configu</b>ration (<b>Param</b>eter <b>Sto</b>re/AppConfig) <b>t</b>o <b>t</b>he <b>n</b>ew <b>mod</b>el ARN.
5. <b>Ke</b>ep <b>t</b>he <b>prev</b>ious <b>mod</b>el/PT <b>f</b>or <b>roll</b>back.
- <b>Orches</b>trate <b>wi</b>th <b>St</b>ep <b>Funct</b>ions/SageMaker <b>Pipel</b>ines/CodePipeline; <b>t</b>ag <b>mod</b>els; <b>tra</b>ck <b>i</b>n MLflow/<b>Mod</b>el <b>Regi</b>stry.

**SageMaker flow:** <b>fi</b>ne-<b>tun</b>ing <b>trai</b>ning <b>j</b>ob → <b>regi</b>ster <b>i</b>n **Model Registry** (<b>pack</b>age <b>vers</b>ion) → <b>appr</b>oval → <b>dep</b>loy <b>t</b>o <b>endp</b>oint/<b>infer</b>ence <b>compo</b>nent <b>wi</b>th <b>deplo</b>yment <b>guard</b>rails; [<b>L</b>ow-<b>Ra</b>nk <b>Adapt</b>ation (LoRA)](00-ml-basics.md#model-customization-options) <b>adap</b>ters <b>a</b>s <b>sepa</b>rate <b>infer</b>ence <b>compo</b>nents <b>o</b>n <b>a</b> <b>sha</b>red <b>ba</b>se <b>mod</b>el.

**Exam traps:**
- "<b>Automat</b>ically <b>fi</b>ne-<b>tu</b>ne <b>mont</b>hly, <b>eval</b>uate, <b>a</b>nd <b>swi</b>tch <b>produ</b>ction <b>on</b>ly <b>i</b>f <b>bet</b>ter" → **pipeline: customization job → evaluation → conditional Provisioned Throughput (PT) creation + config switch**.

### RAG update and knowledge base refresh orchestration (skill 3.3.11) 🆕 `[also: AIP]`

**What it is.** <b>A</b> <b>knowl</b>edge <b>ba</b>se <b>i</b>s <b>on</b>ly <b>a</b>s <b>go</b>od <b>a</b>s <b>h</b>ow <b>fre</b>sh <b>i</b>t <b>i</b>s. <b>I</b>f <b>a</b> <b>pol</b>icy <b>chan</b>ges <b>b</b>ut <b>t</b>he <b>ind</b>ex <b>sti</b>ll <b>hol</b>ds <b>t</b>he <b>o</b>ld <b>te</b>xt, <b>t</b>he <b>b</b>ot <b>confid</b>ently <b>giv</b>es <b>t</b>he <b>o</b>ld <b>ans</b>wer. <b>Refr</b>esh <b>orchest</b>ration <b>kee</b>ps <b>t</b>he <b>ind</b>ex <b>curr</b>ent.

**Refresh triggers:**
- **Scheduled**: EventBridge <b>Sched</b>uler → <b>Lam</b>bda/<b>St</b>ep <b>Funct</b>ions → `StartIngestionJob`.
- **Event-driven**: S3 <b>Eve</b>nt <b>Notific</b>ations/EventBridge <b>o</b>n <b>n</b>ew <b>o</b>r <b>chan</b>ged <b>docum</b>ents → <b>inges</b>tion <b>j</b>ob <b>o</b>r <b>dir</b>ect `IngestKnowledgeBaseDocuments`.
- <b>Upst</b>ream <b>Extr</b>act, <b>Trans</b>form, <b>Lo</b>ad (ETL) <b>compl</b>etion (<b>Gl</b>ue <b>j</b>ob <b>sta</b>te <b>cha</b>nge → <b>sy</b>nc).

**Workflow (Step Functions):** <b>prepr</b>ocess (<b>par</b>se, <b>red</b>act PII, <b>extr</b>act <b>meta</b>data) → <b>upl</b>oad <b>t</b>o S3 → <b>sta</b>rt <b>inges</b>tion <b>j</b>ob → <b>po</b>ll <b>sta</b>tus (`GetIngestionJob`) → <b>eval</b>uate <b>wi</b>th <b>gol</b>den <b>quer</b>ies (RAG <b>evalu</b>ation) → <b>not</b>ify/<b>ale</b>rt <b>o</b>n <b>fail</b>ures.
- <b>Han</b>dle <b>dele</b>tes (<b>sy</b>nc <b>remo</b>ves <b>dele</b>ted S3 <b>obje</b>cts).
- <b>Avo</b>id <b>concu</b>rrent <b>inges</b>tion <b>jo</b>bs <b>o</b>n <b>t</b>he <b>sa</b>me <b>da</b>ta <b>sou</b>rce.
- <b>R</b>e-<b>emb</b>ed <b>every</b>thing <b>wh</b>en <b>chan</b>ging <b>t</b>he <b>embed</b>ding <b>mod</b>el (<b>n</b>ew KB/<b>ind</b>ex, <b>th</b>en <b>swi</b>tch).

**Monitoring:** <b>inges</b>tion <b>j</b>ob <b>stati</b>stics (<b>scan</b>ned/<b>inde</b>xed/<b>fai</b>led <b>docum</b>ents), CloudWatch <b>lo</b>gs <b>f</b>or KB, <b>fresh</b>ness <b>metr</b>ics.

**Exam traps:**
- "<b>Knowl</b>edge <b>ba</b>se <b>mu</b>st <b>refl</b>ect <b>dai</b>ly <b>docu</b>ment <b>upda</b>tes <b>automat</b>ically" → **EventBridge schedule → StartIngestionJob**.
- "<b>Ind</b>ex <b>n</b>ew <b>docum</b>ents <b>wit</b>hin <b>minu</b>tes <b>o</b>f <b>upl</b>oad" → **S3 event → ingestion/direct ingestion API**.

---


### Building and maintaining ML containers (skill 3.2.3) `[also: DOP]`

**What a container is.** <b>A</b> **container** <b>i</b>s <b>a</b> <b>sea</b>led <b>pack</b>age <b>hold</b>ing <b>yo</b>ur <b>co</b>de <b>pl</b>us <b>every</b>thing <b>i</b>t <b>nee</b>ds (<b>libra</b>ries, <b>runt</b>ime), <b>s</b>o <b>i</b>t <b>ru</b>ns <b>identi</b>cally <b>anyw</b>here, <b>li</b>ke <b>a</b> <b>ship</b>ping <b>conta</b>iner <b>f</b>or <b>soft</b>ware. SageMaker <b>ru</b>ns <b>trai</b>ning <b>a</b>nd <b>infer</b>ence *<b>ins</b>ide <b>conta</b>iners*. AWS <b>prov</b>ides <b>rea</b>dy-<b>ma</b>de <b>on</b>es; <b>y</b>ou <b>ext</b>end <b>o</b>r <b>bui</b>ld <b>yo</b>ur <b>o</b>wn <b>wh</b>en <b>nee</b>ded.

**Prebuilt images:** SageMaker <b>frame</b>work <b>conta</b>iners <b>a</b>nd **AWS Deep Learning Containers (DLC)** (PyTorch, TensorFlow, <b>Hugg</b>ing <b>Fa</b>ce, LMI, <b>Tri</b>ton), <b>pl</b>us <b>bui</b>lt-<b>i</b>n <b>algor</b>ithm <b>ima</b>ges. <b>Ext</b>end <b>th</b>em (`FROM <DLC image>` + <b>yo</b>ur <b>pack</b>ages) <b>rat</b>her <b>th</b>an <b>buil</b>ding <b>fr</b>om <b>scra</b>tch.

**The SageMaker container contract (the folder/port rules a container must follow):**
- *<b>Trai</b>ning*: <b>rea</b>ds <b>da</b>ta <b>fr</b>om `/opt/ml/input/data/<channel>`; [<b>hyperpar</b>ameters](00-ml-basics.md#hyperparameters-vs-parameters) <b>fr</b>om `/opt/ml/input/config/hyperparameters.json`; <b>wri</b>tes <b>t</b>he <b>mod</b>el <b>t</b>o **`/opt/ml/model`**.
- *<b>Infer</b>ence*: <b>ser</b>ves <b>Hyper</b>text <b>Tran</b>sfer <b>Prot</b>ocol (HTTP) <b>o</b>n **port 8080** <b>wi</b>th **`GET /ping`** (<b>hea</b>lth <b>che</b>ck) <b>a</b>nd **`POST /invocations`** (<b>predi</b>ction); <b>mod</b>el <b>artif</b>acts <b>a</b>re <b>unpa</b>cked <b>t</b>o `/opt/ml/model`.
- **SageMaker Training Toolkit/Inference Toolkit** <b>libra</b>ries <b>he</b>lp <b>imple</b>ment <b>th</b>is.

**Maintain:**
- <b>Sto</b>re <b>i</b>n **ECR** (<b>vulnera</b>bility <b>scan</b>ning <b>wi</b>th <b>Inspe</b>ctor, <b>lifec</b>ycle <b>poli</b>cies, <b>immut</b>able <b>ta</b>gs).
- <b>Rebu</b>ild <b>f</b>or <b>patc</b>hes (CodeBuild <b>pipel</b>ines); <b>p</b>in <b>vers</b>ions.
- <b>Ke</b>ep <b>ima</b>ges <b>sl</b>im (<b>mul</b>ti-<b>sta</b>ge <b>bui</b>lds).
- GPU <b>ba</b>se <b>ima</b>ges <b>mu</b>st <b>mat</b>ch CUDA/<b>dri</b>ver <b>vers</b>ions.
- <b>Te</b>st <b>loca</b>lly <b>wi</b>th SageMaker <b>loc</b>al <b>mo</b>de.

**Exam traps:**
- "<b>Ne</b>ed <b>ext</b>ra <b>libr</b>ary <b>i</b>n <b>t</b>he PyTorch <b>conta</b>iner" → **extend the DLC** (<b>o</b>r `requirements.txt` <b>i</b>n <b>scr</b>ipt <b>mo</b>de).
- "<b>Endp</b>oint <b>hea</b>lth <b>che</b>ck <b>fai</b>ls" → <b>conta</b>iner <b>mu</b>st <b>ans</b>wer **`/ping` on 8080** <b>wit</b>hin <b>star</b>tup <b>time</b>out.

### SageMaker AI endpoints in VPCs (skill 3.2.4) `[also: SAA]`

**What it is.** <b>B</b>y <b>defa</b>ult, SageMaker <b>mod</b>el <b>conta</b>iners <b>r</b>un <b>i</b>n <b>a</b>n AWS-<b>mana</b>ged <b>netw</b>ork. <b>A</b> **Virtual Private Cloud (VPC)** <b>i</b>s <b>yo</b>ur <b>o</b>wn <b>priv</b>ate <b>netw</b>ork <b>sect</b>ion <b>i</b>n AWS. <b>Putt</b>ing <b>a</b>n <b>endp</b>oint "<b>i</b>n <b>yo</b>ur VPC" <b>le</b>ts <b>i</b>t <b>rea</b>ch <b>priv</b>ate <b>resou</b>rces, <b>a</b>nd <b>le</b>ts <b>y</b>ou <b>cont</b>rol, <b>o</b>r <b>blo</b>ck, <b>wh</b>at <b>traf</b>fic <b>c</b>an <b>g</b>o <b>i</b>n <b>a</b>nd <b>o</b>ut. <b>Secu</b>rity <b>tea</b>ms <b>requ</b>ire <b>i</b>t <b>f</b>or <b>sensi</b>tive <b>da</b>ta.

**The pieces:**
- **VPC config** <b>o</b>n <b>t</b>he <b>mod</b>el (`VpcConfig`: <b>priv</b>ate <b>subn</b>ets <b>i</b>n ≥ 2 <b>Availa</b>bility <b>Zon</b>es [AZs] + <b>secu</b>rity <b>gro</b>ups). <b>T</b>he <b>conta</b>iner <b>ge</b>ts <b>Elas</b>tic <b>Netw</b>ork <b>Inter</b>faces (ENIs, <b>virt</b>ual <b>netw</b>ork <b>car</b>ds) <b>i</b>n <b>yo</b>ur VPC <b>t</b>o <b>rea</b>ch <b>priv</b>ate <b>resou</b>rces <b>su</b>ch <b>a</b>s <b>Relat</b>ional <b>Data</b>base <b>Serv</b>ice (RDS), <b>Feat</b>ure <b>Sto</b>re <b>onl</b>ine <b>v</b>ia <b>a</b>n <b>endp</b>oint, <b>o</b>r <b>inte</b>rnal APIs.
- **Network isolation** (`EnableNetworkIsolation=true`): <b>t</b>he <b>conta</b>iner <b>h</b>as **no outbound network access** <b>a</b>t <b>a</b>ll (SageMaker <b>sti</b>ll <b>downl</b>oads <b>artif</b>acts). <b>U</b>se <b>f</b>or <b>untru</b>sted <b>thi</b>rd-<b>par</b>ty <b>mod</b>els/<b>market</b>place <b>algor</b>ithms.
- **Private access to SageMaker APIs without the internet** <b>v</b>ia **VPC endpoints** (<b>priv</b>ate <b>door</b>ways <b>t</b>o AWS <b>serv</b>ices): **interface endpoints** <b>f</b>or `sagemaker.api` (<b>cont</b>rol <b>pla</b>ne), **`sagemaker.runtime`** (<b>inv</b>oke <b>endpo</b>ints), `sagemaker.featurestore-runtime`, <b>Stu</b>dio; <b>pl</b>us <b>a</b>n **S3 gateway endpoint** (<b>artif</b>acts, <b>da</b>ta), ECR <b>endpo</b>ints (<b>ima</b>ge <b>pul</b>ls <b>f</b>or VPC-<b>on</b>ly <b>trai</b>ning/<b>proce</b>ssing), CloudWatch <b>Lo</b>gs, <b>Secu</b>rity <b>Tok</b>en <b>Serv</b>ice (STS), <b>K</b>ey <b>Manag</b>ement <b>Serv</b>ice (KMS) <b>endpo</b>ints.
- **Endpoint policies** <b>rest</b>rict <b>wh</b>at <b>t</b>he <b>door</b>way <b>all</b>ows; IAM <b>condi</b>tion `aws:SourceVpce` <b>for</b>ces <b>invoc</b>ation <b>t</b>o <b>co</b>me <b>thro</b>ugh <b>t</b>he VPC <b>endp</b>oint.
- **Studio in VPC-only mode** (<b>n</b>o <b>dir</b>ect <b>inte</b>rnet), **inter-container traffic encryption** <b>f</b>or [<b>distri</b>buted <b>trai</b>ning](00-ml-basics.md#distributed-training), **KMS encryption** <b>o</b>f <b>endp</b>oint <b>stor</b>age <b>volu</b>mes.

**Exam traps:**
- "<b>Inv</b>oke <b>endp</b>oint <b>fr</b>om <b>priv</b>ate <b>sub</b>net <b>with</b>out <b>inte</b>rnet" → **`sagemaker.runtime` interface endpoint**.
- "<b>Mod</b>el <b>conta</b>iner <b>mu</b>st <b>n</b>ot <b>ma</b>ke <b>outb</b>ound <b>cal</b>ls" → **network isolation**.
- "<b>Trai</b>ning <b>i</b>n VPC <b>c</b>an't <b>re</b>ad S3" → **S3 gateway endpoint**.

### Deploying and hosting programmatically (skill 3.2.5)

**What it is.** <b>Deplo</b>ying <b>thro</b>ugh <b>co</b>de (<b>n</b>ot <b>t</b>he <b>cons</b>ole) <b>s</b>o <b>i</b>t's <b>repea</b>table <b>a</b>nd <b>automa</b>table. <b>T</b>wo <b>lay</b>ers: <b>t</b>he <b>hi</b>gh-<b>lev</b>el **SageMaker Python Software Development Kit (SDK)** (<b>conve</b>nient) <b>a</b>nd <b>t</b>he <b>l</b>ow-<b>lev</b>el **Boto3**/AWS CLI API <b>cal</b>ls (<b>expl</b>icit, <b>thr</b>ee <b>ste</b>ps).

**Why three steps.** SageMaker <b>separ</b>ates *<b>wh</b>at* (<b>t</b>he <b>Mod</b>el: <b>conta</b>iner + <b>arti</b>fact), *<b>h</b>ow* (<b>t</b>he <b>endp</b>oint <b>con</b>fig: <b>inst</b>ance <b>ty</b>pe/<b>cou</b>nt, <b>vari</b>ants) <b>a</b>nd *<b>whe</b>re* (<b>t</b>he <b>Endp</b>oint: <b>t</b>he <b>li</b>ve <b>addr</b>ess). <b>Th</b>is <b>le</b>ts <b>y</b>ou <b>sw</b>ap <b>conf</b>igs <b>with</b>out <b>redef</b>ining <b>t</b>he <b>mod</b>el.

**SageMaker Python SDK:**
- `estimator.deploy(initial_instance_count=1, instance_type="ml.m5.xlarge")` → <b>predi</b>ctor.
- `Model(image_uri, model_data, role).deploy(...)`.
- `ServerlessInferenceConfig(memory_size_in_mb=..., max_concurrency=...)`.
- `AsyncInferenceConfig(output_path=...)`.
- `model.transformer(...).transform(...)` <b>f</b>or <b>bat</b>ch.
- `predictor.predict(payload)`; <b>serial</b>izers/<b>deseria</b>lizers (<b>Com</b>ma-<b>Separ</b>ated <b>Val</b>ues [CSV], JavaScript <b>Obj</b>ect <b>Nota</b>tion [JSON], NumPy).
- `ModelBuilder`/`SchemaBuilder` <b>f</b>or <b>autom</b>atic <b>packa</b>ging.

**Boto3 / AWS CLI (low-level, three steps):**
1. `create_model` (ModelName, ExecutionRoleArn, PrimaryContainer: <b>Ima</b>ge + ModelDataUrl, VpcConfig).
2. `create_endpoint_config` (ProductionVariants: ModelName, VariantName, InstanceType, InitialInstanceCount, InitialVariantWeight; <b>o</b>r ServerlessConfig; AsyncInferenceConfig; DataCaptureConfig; ShadowProductionVariants; KmsKeyId).
3. `create_endpoint` (EndpointName, EndpointConfigName) → <b>wa</b>it <b>f</b>or `InService`; <b>upd</b>ate <b>wi</b>th `update_endpoint` (<b>n</b>ew <b>con</b>fig, <b>bl</b>ue/<b>gre</b>en <b>wi</b>th <b>deplo</b>yment <b>guard</b>rails).

**Invoke:** `sagemaker-runtime invoke_endpoint` (ContentType, <b>Bo</b>dy, TargetVariant/TargetModel), `invoke_endpoint_async`, `invoke_endpoint_with_response_stream`.

**Exam traps:**
- "<b>Dep</b>loy <b>usi</b>ng <b>t</b>he <b>l</b>ow-<b>lev</b>el API" → **create_model → create_endpoint_config → create_endpoint**.
- "<b>Cha</b>nge <b>inst</b>ance <b>ty</b>pe <b>with</b>out <b>down</b>time" → <b>n</b>ew <b>endp</b>oint <b>con</b>fig + **`update_endpoint`**.

### Auto scaling metrics (skill 3.2.6)

**What it is.** **Auto scaling** <b>ad</b>ds <b>o</b>r <b>remo</b>ves <b>insta</b>nces <b>a</b>s <b>lo</b>ad <b>chan</b>ges, <b>keep</b>ing <b>late</b>ncy <b>ste</b>ady <b>a</b>nd <b>co</b>st <b>l</b>ow. <b>Y</b>ou <b>cho</b>ose <b>a</b> **metric** <b>t</b>o <b>wat</b>ch <b>a</b>nd <b>a</b> **target value** (<b>e</b>.<b>g</b>., "<b>ke</b>ep 100 <b>requ</b>ests <b>p</b>er <b>inst</b>ance <b>p</b>er <b>min</b>ute"); <b>th</b>is <b>i</b>s **target tracking**, <b>li</b>ke <b>a</b> <b>therm</b>ostat. SageMaker <b>us</b>es **Application Auto Scaling** <b>o</b>n <b>t</b>he <b>endp</b>oint **variant** (`sagemaker:variant:DesiredInstanceCount`) <b>o</b>r **inference component** (`DesiredCopyCount`).

**Which metric (match to the bottleneck):**
- **`SageMakerVariantInvocationsPerInstance`**: <b>prede</b>fined <b>tar</b>get <b>trac</b>king; <b>requ</b>ests <b>p</b>er <b>min</b>ute <b>p</b>er <b>inst</b>ance. <b>T</b>he <b>mo</b>st <b>com</b>mon.
- **CPUUtilization / GPUUtilization / GPUMemoryUtilization / MemoryUtilization**: <b>cus</b>tom <b>tar</b>get <b>trac</b>king <b>o</b>n `/aws/sagemaker/Endpoints` <b>metr</b>ics, <b>f</b>or <b>comp</b>ute-<b>hea</b>vy <b>mod</b>els.
- **`ConcurrentRequestsPerModel` / `ConcurrentRequestsPerCopy`**: <b>hi</b>gh-<b>resol</b>ution, <b>concur</b>rency-<b>bas</b>ed <b>scal</b>ing, <b>fas</b>ter <b>f</b>or LLMs (<b>requ</b>ests <b>la</b>st <b>lo</b>ng, <b>s</b>o <b>coun</b>ting <b>requ</b>ests <b>p</b>er <b>min</b>ute <b>rea</b>cts <b>t</b>oo <b>slo</b>wly); <b>infer</b>ence <b>compo</b>nents.
- **`ApproximateBacklogSizePerInstance`** / `ApproximateBacklogSize` <b>f</b>or **asynchronous** <b>endpo</b>ints (<b>a</b>nd `HasBacklogWithoutCapacity` <b>t</b>o <b>sca</b>le <b>fr</b>om <b>ze</b>ro).
- `ModelLatency`, `OverheadLatency` <b>f</b>or <b>anal</b>ysis; <b>sched</b>uled <b>scal</b>ing <b>f</b>or <b>kno</b>wn <b>pea</b>ks; <b>st</b>ep <b>scal</b>ing <b>f</b>or <b>fi</b>ne <b>cont</b>rol.

**Settings:**
- <b>M</b>in/<b>m</b>ax <b>capa</b>city.
- **Cooldowns**: <b>wait</b>ing <b>peri</b>ods <b>betw</b>een <b>scal</b>ing <b>acti</b>ons (<b>sca</b>le-<b>i</b>n <b>lon</b>ger <b>th</b>an <b>sca</b>le-<b>o</b>ut, <b>s</b>o <b>y</b>ou <b>a</b>dd <b>quic</b>kly <b>b</b>ut <b>rem</b>ove <b>cauti</b>ously).
- <b>Tar</b>get <b>val</b>ue <b>fr</b>om <b>lo</b>ad <b>test</b>ing (**SageMaker Inference Recommender** <b>fin</b>ds <b>inst</b>ance <b>typ</b>es <b>a</b>nd <b>m</b>ax <b>invoca</b>tions <b>p</b>er <b>inst</b>ance).

**Exam traps:**
- "<b>Sca</b>le <b>endp</b>oint <b>wi</b>th <b>requ</b>est <b>vol</b>ume" → **`InvocationsPerInstance` target tracking**.
- "<b>Asy</b>nc <b>endp</b>oint <b>sho</b>uld <b>sca</b>le <b>t</b>o <b>ze</b>ro <b>a</b>nd <b>ba</b>ck" → **backlog metrics**, <b>m</b>in <b>capa</b>city 0.
- "GPU-<b>bou</b>nd LLM <b>endp</b>oint <b>scal</b>ing <b>la</b>gs" → **concurrency-based metrics**.
- "<b>Pi</b>ck <b>inst</b>ance <b>ty</b>pe <b>a</b>nd <b>scal</b>ing <b>tar</b>get" → **Inference Recommender**.

### Bedrock Knowledge Bases: creation and management (skill 3.2.7) 🆕 `[also: AIP]`

**What it is.** <b>A</b> **Bedrock Knowledge Base** <b>i</b>s <b>a</b> <b>mana</b>ged RAG <b>pipe</b>line: <b>y</b>ou <b>poi</b>nt <b>i</b>t <b>a</b>t <b>yo</b>ur <b>docum</b>ents <b>a</b>nd <b>i</b>t <b>hand</b>les <b>pars</b>ing, <b>chun</b>king, <b>embed</b>ding <b>a</b>nd <b>stor</b>ing <b>th</b>em <b>i</b>n <b>a</b> <b>vec</b>tor <b>data</b>base, <b>th</b>en <b>ser</b>ves <b>retri</b>eval (<b>a</b>nd <b>optio</b>nally <b>gener</b>ation). <b>I</b>t <b>sav</b>es <b>y</b>ou <b>buil</b>ding <b>t</b>he <b>pipe</b>line <b>your</b>self.

**Components (in the order data flows):**
1. **Data sources**: S3, <b>w</b>eb <b>craw</b>ler, <b>Confl</b>uence, SharePoint, <b>Sales</b>force, <b>cus</b>tom <b>conne</b>ctor <b>v</b>ia API; **structured stores** <b>li</b>ke <b>Reds</b>hift <b>f</b>or <b>te</b>xt-<b>t</b>o-SQL; <b>Ken</b>dra GenAI <b>ind</b>ex.
2. **Parsing**: <b>defa</b>ult, FM-<b>bas</b>ed, <b>Bedr</b>ock <b>Da</b>ta <b>Autom</b>ation.
3. **[Chunking](00-ml-basics.md#chunking)**: <b>fix</b>ed, <b>hierar</b>chical, <b>sema</b>ntic, <b>no</b>ne, <b>cus</b>tom <b>Lam</b>bda.
4. **[Embedding model](00-ml-basics.md#embeddings-and-vector-databases)**: <b>Tit</b>an, <b>Coh</b>ere, <b>No</b>va <b>multi</b>modal.
5. **Vector store**: OpenSearch <b>Serve</b>rless/<b>mana</b>ged <b>clus</b>ter, <b>Aur</b>ora PostgreSQL <b>pgve</b>ctor, **S3 Vectors**, <b>Nept</b>une <b>Analy</b>tics (GraphRAG), <b>Pine</b>cone, MongoDB <b>Atl</b>as, <b>Red</b>is <b>Enter</b>prise.
6. <b>A</b> <b>serv</b>ice <b>ro</b>le (<b>permis</b>sions <b>Bedr</b>ock <b>us</b>es) <b>a</b>nd KMS <b>k</b>ey.

**Indexing (keeping it current):**
- **Ingestion jobs** (`StartIngestionJob`) <b>sy</b>nc <b>da</b>ta <b>sou</b>rce <b>chan</b>ges <b>increme</b>ntally (<b>ad</b>ds, <b>upda</b>tes, <b>dele</b>tes).
- <b>Dir</b>ect <b>inges</b>tion API (`IngestKnowledgeBaseDocuments`) <b>f</b>or <b>immed</b>iate <b>a</b>dd/<b>del</b>ete <b>o</b>f <b>spec</b>ific <b>docum</b>ents.
- <b>Meta</b>data <b>fil</b>es <b>f</b>or <b>filte</b>ring.
- <b>Moni</b>tor <b>inges</b>tion <b>j</b>ob <b>stati</b>stics/<b>fail</b>ures (CloudWatch <b>lo</b>gs <b>deli</b>very <b>f</b>or KB).

**Retrieval optimization:** <b>hyb</b>rid <b>sea</b>rch, <b>t</b>op-<b>k</b>, <b>reran</b>king, <b>meta</b>data/<b>impl</b>icit <b>filte</b>ring, <b>que</b>ry <b>decompo</b>sition, <b>chun</b>king <b>choi</b>ces, <b>pro</b>mpt <b>temp</b>late <b>tun</b>ing; <b>eval</b>uate <b>wi</b>th **RAG evaluation jobs**.

**Exam traps:**
- "<b>N</b>ew <b>docum</b>ents <b>add</b>ed <b>t</b>o S3 <b>sho</b>uld <b>bec</b>ome <b>searc</b>hable" → **ingestion job (sync)**.
- "GraphRAG" → **Neptune Analytics** <b>vec</b>tor <b>sto</b>re.
- "<b>Chea</b>pest <b>lar</b>ge <b>vec</b>tor <b>sto</b>re <b>f</b>or KB" → **S3 Vectors**.

### Retrieval pipelines (skill 3.2.8) 🆕

**What it is.** <b>Betw</b>een <b>a</b> <b>us</b>er's <b>ques</b>tion <b>a</b>nd <b>t</b>he <b>mod</b>el's <b>ans</b>wer <b>si</b>ts <b>a</b> <b>cha</b>in <b>o</b>f <b>ste</b>ps. <b>Desig</b>ning <b>th</b>at <b>cha</b>in <b>t</b>o <b>f</b>it <b>t</b>he <b>busi</b>ness <b>ne</b>ed (<b>spe</b>ed, <b>accu</b>racy, <b>ten</b>ant <b>isola</b>tion) <b>i</b>s <b>th</b>is <b>ski</b>ll.

**Stages:**
1. **Query understanding**: <b>rewr</b>ite/<b>exp</b>and/<b>decom</b>pose; <b>clas</b>sify <b>int</b>ent; <b>extr</b>act <b>filt</b>ers.
2. **Retrieval**: <b>vec</b>tor/<b>hyb</b>rid; <b>mult</b>iple <b>inde</b>xes/<b>sour</b>ces; <b>struc</b>tured <b>Struc</b>tured <b>Que</b>ry <b>Lang</b>uage (SQL).
3. **Rerank**.
4. **Filter/dedupe**.
5. **Context assembly**: <b>f</b>it <b>t</b>he <b>tok</b>en <b>bud</b>get, <b>ord</b>er, <b>ci</b>te.
6. **Generation**.
7. **Post-processing**: <b>guard</b>rails, <b>groun</b>ding <b>che</b>ck, <b>cita</b>tion <b>forma</b>tting.
8. **Logging/feedback**.

**Implementation choices (more control as you go down):**
- **`RetrieveAndGenerate`**: <b>ful</b>ly <b>mana</b>ged, <b>o</b>ne <b>ca</b>ll.
- **`Retrieve`** + <b>yo</b>ur <b>o</b>wn <b>pro</b>mpt/<b>orchest</b>ration: <b>mo</b>re <b>cont</b>rol.
- **Bedrock Flows**: <b>vis</b>ual <b>pipel</b>ines <b>wi</b>th KB/<b>pro</b>mpt/<b>Lam</b>bda <b>nod</b>es.
- <b>Lam</b>bda/<b>St</b>ep <b>Funct</b>ions/LangChain <b>o</b>n ECS.
- <b>Age</b>nts <b>doi</b>ng <b>agen</b>tic <b>retri</b>eval.

**Business needs mapping:**

| <b>Ne</b>ed | <b>D</b>o |
|---|---|
| <b>L</b>ow <b>late</b>ncy | <b>Few</b>er <b>ste</b>ps, <b>cach</b>ing |
| <b>Hi</b>gh <b>accu</b>racy | <b>Reran</b>king/<b>hyb</b>rid/<b>decompo</b>sition |
| <b>Mul</b>ti-<b>ten</b>ant | <b>Meta</b>data <b>filt</b>ers + <b>p</b>er-<b>ten</b>ant <b>inde</b>xes |
| <b>Fresh</b>ness | <b>Freq</b>uent <b>inges</b>tion |
| <b>Compl</b>iance | <b>Guard</b>rails + <b>citat</b>ions |

**Exam traps:**
- "<b>Ne</b>ed <b>cus</b>tom <b>pro</b>mpt <b>a</b>nd <b>po</b>st-<b>proce</b>ssing <b>aro</b>und <b>retri</b>eval" → **`Retrieve` API + own generation**.
- "<b>Vis</b>ual <b>n</b>o-<b>co</b>de <b>retri</b>eval <b>work</b>flow" → **Bedrock Flows**.

### Agent state management (skill 3.2.9) 🆕 `[also: AIP]`

**What it is.** <b>A</b>n LLM <b>i</b>s *<b>state</b>less*: <b>eve</b>ry <b>ca</b>ll <b>sta</b>rts <b>bla</b>nk. <b>F</b>or <b>a</b>n <b>age</b>nt <b>t</b>o <b>ho</b>ld <b>a</b> <b>conver</b>sation <b>o</b>r <b>fin</b>ish <b>a</b> <b>mul</b>ti-<b>st</b>ep <b>ta</b>sk, *<b>y</b>ou* <b>mu</b>st <b>sto</b>re <b>a</b>nd <b>r</b>e-<b>sup</b>ply <b>wh</b>at <b>happ</b>ened <b>s</b>o <b>f</b>ar. <b>Th</b>at <b>sto</b>red <b>inform</b>ation <b>i</b>s **state**.

**Session state (this conversation):** <b>hist</b>ory <b>a</b>nd <b>work</b>ing <b>varia</b>bles <b>p</b>er <b>sess</b>ion: <b>Bedr</b>ock <b>Age</b>nts **`sessionId`** <b>wi</b>th **session attributes** (<b>pers</b>ist <b>acr</b>oss <b>tur</b>ns) <b>a</b>nd **prompt session attributes** (<b>sin</b>gle <b>tu</b>rn); **AgentCore Runtime** <b>sess</b>ion <b>isola</b>tion <b>wi</b>th <b>p</b>er-<b>sess</b>ion <b>sta</b>te.

**Memory:**
- **Short-term**: <b>rec</b>ent <b>tur</b>ns <b>wit</b>hin <b>a</b> <b>sess</b>ion.
- **Long-term**: <b>fac</b>ts, <b>prefer</b>ences, <b>summa</b>ries <b>acr</b>oss <b>sess</b>ions.
- <b>Implemen</b>tations: **Bedrock Agents memory** (<b>sess</b>ion <b>summa</b>ries, <b>reten</b>tion <b>da</b>ys); **AgentCore Memory** (<b>sho</b>rt-<b>te</b>rm <b>eve</b>nts + <b>lo</b>ng-<b>te</b>rm <b>extra</b>cted <b>insi</b>ghts <b>wi</b>th <b>strat</b>egies <b>su</b>ch <b>a</b>s <b>sema</b>ntic <b>fac</b>ts, <b>us</b>er <b>prefer</b>ences, <b>summa</b>ries; <b>names</b>paces <b>p</b>er <b>us</b>er/<b>act</b>or).

**Custom state stores:**
- **DynamoDB**: <b>conver</b>sation/<b>sta</b>te <b>tab</b>les <b>key</b>ed <b>b</b>y <b>sess</b>ion/<b>us</b>er, <b>Ti</b>me <b>T</b>o <b>Li</b>ve (TTL) <b>f</b>or <b>autom</b>atic <b>exp</b>iry.
- **ElastiCache/MemoryDB**: <b>fa</b>st <b>sess</b>ion <b>cac</b>he.
- **S3**: <b>lar</b>ge <b>artif</b>acts.
- **Step Functions**: <b>work</b>flow <b>sta</b>te <b>f</b>or <b>lo</b>ng-<b>runn</b>ing <b>age</b>nt <b>tas</b>ks.

**Concerns:** <b>isola</b>tion <b>betw</b>een <b>use</b>rs/<b>tena</b>nts, <b>reten</b>tion/TTL <b>a</b>nd <b>priv</b>acy (<b>Perso</b>nally <b>Identi</b>fiable <b>Inform</b>ation [PII] <b>i</b>n <b>mem</b>ory), <b>si</b>ze <b>lim</b>its (<b>summa</b>rize <b>o</b>ld <b>cont</b>ext <b>t</b>o <b>f</b>it <b>cont</b>ext <b>wind</b>ows), <b>consis</b>tency <b>f</b>or <b>concu</b>rrent <b>requ</b>ests, <b>checkpo</b>inting <b>lo</b>ng <b>tas</b>ks.

**Exam traps:**
- "<b>Age</b>nt <b>sho</b>uld <b>reme</b>mber <b>us</b>er <b>prefer</b>ences <b>acr</b>oss <b>sess</b>ions" → **long-term memory (AgentCore Memory / Bedrock agent memory)**.
- "<b>Sto</b>re <b>conver</b>sation <b>sta</b>te <b>chea</b>ply <b>wi</b>th <b>autom</b>atic <b>exp</b>iry" → **DynamoDB + TTL**.

### GPU resource scaling for AI (skill 3.2.10) 🆕

**What it is.** GPUs <b>a</b>re <b>expen</b>sive <b>a</b>nd <b>sca</b>rce. <b>Scal</b>ing <b>th</b>em <b>we</b>ll <b>mea</b>ns <b>matc</b>hing GPU <b>cou</b>nt <b>t</b>o <b>dem</b>and, <b>fa</b>st, <b>with</b>out <b>pay</b>ing <b>f</b>or <b>id</b>le GPUs.

**SageMaker:**
- **Inference components** <b>sca</b>le <b>cop</b>ies <b>p</b>er <b>mod</b>el <b>a</b>nd <b>t</b>he <b>insta</b>nces <b>under</b>neath (**managed instance scaling**), <b>wi</b>th **scale to zero** <b>f</b>or <b>id</b>le <b>mod</b>els.
- <b>Concur</b>rency-<b>bas</b>ed <b>au</b>to <b>scal</b>ing.
- **Fast Model Loader** <b>a</b>nd **container caching** <b>shor</b>ten GPU <b>sca</b>le-<b>o</b>ut (<b>load</b>ing <b>a</b> <b>b</b>ig <b>mod</b>el <b>i</b>s <b>t</b>he <b>sl</b>ow <b>pa</b>rt).
- <b>Cho</b>ose GPU <b>siz</b>es <b>s</b>o <b>mult</b>iple <b>mod</b>els <b>sha</b>re <b>a</b> GPU <b>inst</b>ance; <b>Infer</b>ence <b>Recomm</b>ender.
- **Multi-model endpoints on GPU** (<b>Tri</b>ton); <b>asy</b>nc <b>endpo</b>ints <b>scal</b>ing <b>t</b>o <b>ze</b>ro.

**Training:** HyperPod (<b>au</b>to-<b>res</b>ume, <b>clus</b>ter <b>autosc</b>aling <b>o</b>n EKS), <b>Trai</b>ning <b>Pla</b>ns <b>f</b>or <b>rese</b>rved GPU <b>capa</b>city, <b>Sp</b>ot <b>wi</b>th <b>checkp</b>oints, <b>distri</b>buted <b>strat</b>egies.

**EKS:**
- **Karpenter** <b>provi</b>sions GPU <b>nod</b>es <b>o</b>n <b>dem</b>and (NodePools <b>wi</b>th GPU <b>inst</b>ance <b>typ</b>es).
- NVIDIA <b>dev</b>ice <b>plu</b>gin (<b>le</b>ts <b>Kuber</b>netes <b>s</b>ee GPUs).
- <b>Kuber</b>netes <b>Eve</b>nt-<b>Dri</b>ven <b>Autosc</b>aling (KEDA)/HPA (<b>Horiz</b>ontal <b>P</b>od <b>Autos</b>caler) <b>o</b>n <b>que</b>ue <b>dep</b>th <b>o</b>r GPU <b>metr</b>ics.
- <b>Ti</b>me-<b>slic</b>ing/<b>Mul</b>ti-<b>Inst</b>ance GPU (MIG) <b>t</b>o <b>sha</b>re <b>o</b>ne GPU <b>amo</b>ng <b>workl</b>oads.

**Monitoring signals:** `GPUUtilization`, `GPUMemoryUtilization`, <b>concur</b>rency, <b>que</b>ue <b>back</b>log, <b>late</b>ncy; **service quotas** <b>f</b>or GPU <b>inst</b>ance <b>typ</b>es <b>p</b>er <b>Reg</b>ion (<b>requ</b>est <b>incre</b>ases <b>ahe</b>ad <b>o</b>f <b>laun</b>ches).

**Exam traps:**
- "LLM <b>endpo</b>ints <b>id</b>le <b>a</b>t <b>nig</b>ht <b>b</b>ut GPUs <b>co</b>st <b>mon</b>ey" → **inference components scale to zero** (<b>o</b>r <b>asy</b>nc <b>sca</b>le <b>t</b>o <b>ze</b>ro).
- "<b>N</b>ew GPU <b>insta</b>nces <b>ta</b>ke <b>t</b>oo <b>lo</b>ng <b>t</b>o <b>ser</b>ve" → **Fast Model Loader/container caching**, <b>wa</b>rm <b>mini</b>mum <b>capa</b>city.
- "<b>C</b>an't <b>lau</b>nch p5 <b>insta</b>nces" → **service quota / capacity reservation (Training Plans)**.

### Agentic workflow infrastructure (skill 3.2.11) 🆕 `[also: AIP]`

**What it is.** <b>A</b> <b>produ</b>ction <b>age</b>nt <b>i</b>s <b>mo</b>re <b>th</b>an <b>a</b> <b>mod</b>el: <b>i</b>t <b>nee</b>ds <b>host</b>ing, <b>too</b>ls, <b>mem</b>ory, <b>secu</b>rity, <b>observa</b>bility <b>a</b>nd <b>a</b> <b>w</b>ay <b>t</b>o <b>r</b>un <b>lo</b>ng <b>tas</b>ks. <b>Th</b>is <b>ski</b>ll <b>i</b>s <b>know</b>ing <b>whi</b>ch AWS <b>serv</b>ice <b>fil</b>ls <b>ea</b>ch <b>sl</b>ot.

**Building blocks:**

| <b>Sl</b>ot | <b>Serv</b>ices |
|---|---|
| <b>Mod</b>el <b>acc</b>ess | <b>Bedr</b>ock |
| <b>Age</b>nt <b>runt</b>ime | **AgentCore Runtime** <b>o</b>r <b>Bedr</b>ock <b>Age</b>nts; ECS/EKS/<b>Lam</b>bda <b>f</b>or <b>cus</b>tom |
| <b>Too</b>ls | <b>Lam</b>bda <b>funct</b>ions, APIs <b>v</b>ia **AgentCore Gateway**/API <b>Gate</b>way, MCP <b>serv</b>ers |
| <b>Knowl</b>edge | <b>Bedr</b>ock <b>Knowl</b>edge <b>Bas</b>es |
| <b>Mem</b>ory | AgentCore <b>Mem</b>ory/DynamoDB |
| <b>Iden</b>tity | AgentCore <b>Iden</b>tity, <b>Cogn</b>ito, IAM |
| <b>Orchest</b>ration <b>f</b>or <b>mul</b>ti-<b>st</b>ep/<b>lo</b>ng <b>workf</b>lows | **Step Functions**, <b>Bedr</b>ock <b>Flo</b>ws, EventBridge, <b>Sim</b>ple <b>Que</b>ue <b>Serv</b>ice (SQS) <b>f</b>or <b>asy</b>nc <b>tas</b>ks |
| <b>Guard</b>rails | <b>Bedr</b>ock <b>Guard</b>rails |
| <b>Observa</b>bility | **AgentCore Observability** + CloudWatch, <b>X</b>-<b>R</b>ay/OpenTelemetry |
| <b>Netwo</b>rking | VPC, PrivateLink <b>endpo</b>ints <b>f</b>or <b>Bedr</b>ock/AgentCore |
| IaC | CloudFormation/CDK <b>f</b>or <b>age</b>nts, <b>alia</b>ses, <b>gate</b>ways |

**Patterns:**
- <b>Sin</b>gle <b>age</b>nt <b>wi</b>th <b>too</b>ls.
- <b>Super</b>visor + <b>speci</b>alist <b>age</b>nts (<b>mul</b>ti-<b>age</b>nt <b>collabo</b>ration/A2A).
- <b>Hum</b>an-<b>i</b>n-<b>t</b>he-<b>lo</b>op <b>appr</b>oval <b>v</b>ia <b>St</b>ep <b>Funct</b>ions <b>ta</b>sk <b>tok</b>ens (<b>t</b>he <b>work</b>flow <b>pau</b>ses <b>unt</b>il <b>a</b> <b>per</b>son <b>resp</b>onds) <b>o</b>r <b>ret</b>urn <b>o</b>f <b>cont</b>rol.
- <b>Eve</b>nt-<b>dri</b>ven <b>age</b>nts <b>trigg</b>ered <b>b</b>y EventBridge/SQS.

**Exam traps:**
- "<b>Dep</b>loy <b>a</b> <b>produ</b>ction <b>age</b>nt <b>plat</b>form <b>wi</b>th <b>too</b>ls, <b>mem</b>ory, <b>au</b>th <b>a</b>nd <b>trac</b>ing <b>wi</b>th <b>mini</b>mal <b>cus</b>tom <b>inf</b>ra" → **AgentCore (Runtime + Gateway + Memory + Identity + Observability)**.

---

## Task 3.3: Orchestration and CI/CD for MLOps

> **Why this task exists.** **MLOps** <b>i</b>s DevOps <b>appl</b>ied <b>t</b>o ML: <b>auto</b>mate <b>buil</b>ding, <b>test</b>ing, <b>deplo</b>ying <b>a</b>nd <b>retra</b>ining <b>s</b>o <b>rele</b>ases <b>a</b>re <b>sa</b>fe, <b>repea</b>table <b>a</b>nd <b>rever</b>sible. **CI/CD** (<b>Conti</b>nuous <b>Integr</b>ation / <b>Conti</b>nuous <b>Deli</b>very) <b>mea</b>ns <b>eve</b>ry <b>cha</b>nge <b>i</b>s <b>automat</b>ically <b>bui</b>lt, <b>tes</b>ted <b>a</b>nd (<b>i</b>f <b>i</b>t <b>pas</b>ses) <b>ship</b>ped. <b>I</b>n ML, <b>t</b>he "<b>co</b>de" <b>y</b>ou <b>vers</b>ion <b>incl</b>udes <b>da</b>ta, <b>mod</b>els <b>a</b>nd, <b>f</b>or GenAI, <b>prom</b>pts <b>a</b>nd <b>age</b>nts.

### Automated deployment strategies and rollback (skill 3.3.1) `[also: DOP]`

**What it is.** <b>Repla</b>cing <b>a</b> <b>li</b>ve <b>mod</b>el <b>i</b>s <b>ris</b>ky: <b>t</b>he <b>n</b>ew <b>o</b>ne <b>mig</b>ht <b>b</b>e <b>slo</b>wer <b>o</b>r <b>wor</b>se. <b>Deplo</b>yment <b>strat</b>egies <b>lim</b>it <b>t</b>he <b>dam</b>age <b>b</b>y <b>shif</b>ting <b>traf</b>fic <b>gradu</b>ally <b>a</b>nd <b>watc</b>hing <b>ala</b>rms, <b>wi</b>th <b>a</b>n <b>autom</b>atic <b>w</b>ay <b>ba</b>ck. <b>Anal</b>ogy: <b>open</b>ing <b>a</b> <b>n</b>ew <b>chec</b>kout <b>la</b>ne <b>f</b>or <b>a</b> <b>f</b>ew <b>custo</b>mers <b>fir</b>st.

**SageMaker deployment guardrails** (<b>us</b>ed <b>o</b>n `update_endpoint`):
- **Blue/green**: <b>r</b>un <b>t</b>he <b>n</b>ew <b>fle</b>et ("<b>gre</b>en") <b>bes</b>ide <b>t</b>he <b>o</b>ld ("<b>bl</b>ue"), <b>th</b>en <b>mo</b>ve <b>traf</b>fic. <b>Traf</b>fic-<b>shif</b>ting <b>mod</b>es:
  - **All at once**: <b>swi</b>tch <b>every</b>thing <b>immedi</b>ately, <b>th</b>en <b>ke</b>ep <b>bl</b>ue <b>dur</b>ing <b>a</b> <b>ba</b>ke <b>per</b>iod.
  - **Canary**: <b>se</b>nd <b>a</b> <b>sma</b>ll <b>perce</b>ntage <b>fir</b>st; <b>i</b>f <b>heal</b>thy, <b>se</b>nd <b>t</b>he <b>re</b>st <b>aft</b>er <b>a</b> **bake period** (<b>a</b> <b>wat</b>ch <b>ti</b>me).
  - **Linear**: <b>shi</b>ft <b>i</b>n <b>equ</b>al <b>ste</b>ps (<b>e</b>.<b>g</b>., 10% <b>a</b>t <b>a</b> <b>ti</b>me).
- **Rolling deployments**: <b>upd</b>ate <b>insta</b>nces <b>i</b>n <b>batc</b>hes; <b>nee</b>ds <b>le</b>ss <b>ext</b>ra <b>capa</b>city, <b>go</b>od <b>f</b>or <b>lar</b>ge/GPU <b>fle</b>ets.
- **Auto-rollback** <b>wh</b>en <b>speci</b>fied **CloudWatch alarms** <b>fi</b>re <b>dur</b>ing <b>t</b>he <b>ba</b>ke <b>per</b>iod; <b>a</b> <b>termin</b>ation <b>wa</b>it <b>kee</b>ps <b>t</b>he <b>o</b>ld <b>fle</b>et <b>aro</b>und.

**Other mechanisms:**
- **[Shadow testing](00-ml-basics.md#online-vs-offline-evaluation)** <b>bef</b>ore <b>promo</b>tion; **A/B production variants** <b>wi</b>th <b>weig</b>hts (`update_endpoint_weights_and_capacities`).
- **Bedrock**: <b>swi</b>tch <b>age</b>nt **aliases** <b>t</b>o <b>n</b>ew <b>vers</b>ions (<b>ro</b>ll <b>ba</b>ck <b>b</b>y <b>repoi</b>nting), <b>Provis</b>ioned <b>Throu</b>ghput <b>assoc</b>iated <b>wi</b>th <b>mod</b>el <b>vers</b>ions, <b>pro</b>mpt <b>vers</b>ions <b>i</b>n <b>Pro</b>mpt <b>Manag</b>ement.
- **CodeDeploy/CloudFormation** <b>roll</b>back <b>f</b>or <b>surrou</b>nding <b>a</b>pp <b>infrast</b>ructure; CodePipeline <b>sta</b>ge <b>roll</b>back.

**Exam traps:**
- "<b>Shi</b>ft 10% <b>o</b>f <b>endp</b>oint <b>traf</b>fic <b>t</b>o <b>t</b>he <b>n</b>ew <b>mod</b>el, <b>ro</b>ll <b>ba</b>ck <b>automat</b>ically <b>o</b>n <b>err</b>or <b>ala</b>rm" → **deployment guardrails canary + alarms**.
- "<b>Upd</b>ate <b>a</b> <b>hu</b>ge GPU <b>fle</b>et <b>with</b>out <b>doub</b>ling <b>capa</b>city" → **rolling deployment**.

### AWS developer tools for MLOps (skill 3.3.2) `[also: DOP]`

**What it is.** AWS's CI/CD <b>tool</b>set, <b>ea</b>ch <b>wi</b>th <b>o</b>ne <b>j</b>ob, <b>chai</b>ned <b>in</b>to <b>a</b> <b>pipe</b>line.

| <b>To</b>ol | <b>J</b>ob |
|---|---|
| **CodeConnections** | <b>Lin</b>ks <b>t</b>o GitHub/GitLab/<b>Bitbu</b>cket <b>s</b>o <b>pipel</b>ines <b>c</b>an <b>re</b>ad <b>yo</b>ur <b>re</b>po |
| **CodeCommit** | AWS-<b>hos</b>ted <b>G</b>it <b>reposi</b>tories (<b>f</b>or <b>exis</b>ting <b>custo</b>mers) |
| **CodeBuild** | <b>Ru</b>ns <b>bui</b>ld/<b>te</b>st <b>comm</b>ands <b>defi</b>ned <b>i</b>n `buildspec.yml`: <b>un</b>it <b>tes</b>ts, <b>li</b>nt, <b>bui</b>ld <b>conta</b>iners, <b>sta</b>rt SageMaker <b>pipel</b>ines <b>v</b>ia SDK. <b>Opti</b>ons: <b>privi</b>leged <b>mo</b>de <b>f</b>or <b>Doc</b>ker, VPC <b>con</b>fig, <b>e</b>nv <b>fr</b>om <b>Secr</b>ets <b>Mana</b>ger/<b>Param</b>eter <b>Sto</b>re |
| **CodePipeline** | <b>T</b>he <b>conv</b>eyor <b>be</b>lt: <b>sou</b>rce → <b>bui</b>ld → <b>dep</b>loy-<b>stag</b>ing → <b>te</b>st → <b>man</b>ual <b>appr</b>oval → <b>dep</b>loy-<b>pr</b>od. <b>Us</b>es CloudFormation <b>dep</b>loy <b>acti</b>ons; <b>cro</b>ss-<b>acco</b>unt <b>rol</b>es + <b>a</b> KMS <b>k</b>ey <b>f</b>or <b>artif</b>acts |
| **CodeDeploy** | <b>Bl</b>ue/<b>gre</b>en <b>deploy</b>ments <b>f</b>or <b>Lam</b>bda/ECS/EC2 <b>par</b>ts <b>o</b>f ML <b>ap</b>ps |

**SageMaker Projects** <b>templ</b>ates <b>provi</b>sion <b>the</b>se <b>f</b>or <b>mod</b>el <b>bui</b>ld <b>a</b>nd <b>dep</b>loy <b>rep</b>os.

**Troubleshooting checklist:**
- <b>Pipe</b>line <b>sou</b>rce <b>permis</b>sions (CodeConnections <b>authori</b>zation).
- CodeBuild <b>ro</b>le <b>lac</b>ks `sagemaker:*` <b>o</b>r `iam:PassRole` <b>f</b>or <b>t</b>he SageMaker <b>execu</b>tion <b>ro</b>le (**`iam:PassRole`** <b>le</b>ts <b>o</b>ne <b>serv</b>ice <b>ha</b>nd <b>a</b> <b>ro</b>le <b>t</b>o <b>anot</b>her; <b>with</b>out <b>i</b>t, <b>star</b>ting <b>a</b> SageMaker <b>j</b>ob <b>fai</b>ls).
- <b>Arti</b>fact <b>buc</b>ket/KMS <b>cro</b>ss-<b>acco</b>unt <b>acc</b>ess.
- `buildspec` <b>err</b>ors (<b>che</b>ck CloudWatch <b>lo</b>gs).
- CloudFormation <b>sta</b>ck <b>eve</b>nts <b>f</b>or <b>endp</b>oint <b>fail</b>ures (`CREATE_FAILED` <b>wi</b>th <b>a</b> <b>rea</b>son, <b>e</b>.<b>g</b>., <b>ima</b>ge <b>n</b>ot <b>fou</b>nd, <b>quo</b>ta <b>exce</b>eded, <b>hea</b>lth <b>che</b>ck <b>fail</b>ure).

**Exam traps:**
- "CodeBuild <b>fai</b>ls <b>star</b>ting <b>a</b> SageMaker <b>trai</b>ning <b>j</b>ob: AccessDenied <b>i</b>am:PassRole" → <b>gra</b>nt **`iam:PassRole`** <b>o</b>n <b>t</b>he <b>execu</b>tion <b>ro</b>le.
- "<b>Dep</b>loy <b>mod</b>els <b>t</b>o <b>a</b> <b>pr</b>od <b>acco</b>unt <b>fr</b>om <b>a</b> <b>too</b>ls <b>acco</b>unt" → **cross-account CodePipeline + CloudFormation**.

### Configuring training and inference jobs (skill 3.3.3)

**What it is.** <b>Eve</b>ry SageMaker <b>j</b>ob <b>i</b>s <b>descr</b>ibed <b>b</b>y <b>a</b> <b>configu</b>ration; <b>mo</b>st <b>ex</b>am <b>quest</b>ions <b>a</b>re "<b>whi</b>ch <b>sett</b>ing <b>fix</b>es <b>th</b>is?".

**Training jobs:**
- <b>Algor</b>ithm/<b>ima</b>ge, <b>hyperpar</b>ameters, <b>inp</b>ut <b>chan</b>nels <b>a</b>nd <b>mod</b>es, <b>out</b>put <b>pa</b>th, <b>inst</b>ance <b>ty</b>pe/<b>cou</b>nt, <b>vol</b>ume <b>si</b>ze.
- **`MaxRuntimeInSeconds`**: <b>ha</b>rd <b>ti</b>me <b>lim</b>it (<b>defa</b>ult 24 <b>hou</b>rs; <b>a</b> <b>j</b>ob <b>runn</b>ing <b>lon</b>ger <b>i</b>s <b>stop</b>ped).
- **Spot**: `EnableManagedSpotTraining`, `MaxWaitTimeInSeconds`, <b>check</b>point S3 URI.
- VPC; <b>encry</b>ption (<b>vol</b>ume KMS <b>k</b>ey, <b>out</b>put KMS <b>k</b>ey, <b>int</b>er-<b>conta</b>iner <b>encry</b>ption); **network isolation**.
- <b>Met</b>ric <b>defini</b>tions, <b>Debu</b>gger/<b>Prof</b>iler <b>conf</b>igs, **warm pools**, <b>ta</b>gs, <b>enviro</b>nment <b>varia</b>bles, <b>distri</b>bution <b>sett</b>ings.

**Processing jobs** (<b>prepr</b>ocess/<b>eval</b>uate) <b>a</b>nd **batch transform jobs**:
- `MaxPayloadInMB`, `MaxConcurrentTransforms`.
- `BatchStrategy` (SingleRecord/MultiRecord).
- `SplitType` (<b>Li</b>ne/RecordIO): <b>h</b>ow <b>t</b>o <b>c</b>ut <b>t</b>he <b>inp</b>ut <b>fi</b>le <b>in</b>to <b>reco</b>rds.
- `AssembleWith`: <b>h</b>ow <b>t</b>o <b>comb</b>ine <b>outp</b>uts.
- `JoinSource=Input` <b>kee</b>ps <b>t</b>he <b>inp</b>ut (<b>li</b>ke <b>a</b>n ID <b>col</b>umn) <b>bes</b>ide <b>ea</b>ch <b>predi</b>ction.
- `InputFilter`/`OutputFilter` (JSONPath <b>expres</b>sions <b>choo</b>sing <b>whi</b>ch <b>fie</b>lds <b>g</b>o <b>i</b>n <b>a</b>nd <b>o</b>ut).

**Inference endpoints:** <b>endp</b>oint <b>conf</b>igs (<b>vari</b>ants, <b>inst</b>ance <b>typ</b>es, <b>da</b>ta <b>capt</b>ure, <b>asy</b>nc/<b>serve</b>rless <b>con</b>fig), <b>conta</b>iner <b>enviro</b>nment, <b>time</b>outs.

**Exam traps:**
- "<b>Bat</b>ch <b>trans</b>form <b>out</b>put <b>mu</b>st <b>incl</b>ude <b>t</b>he <b>rec</b>ord ID <b>fr</b>om <b>inp</b>ut" → **`JoinSource=Input` + filters**.
- "<b>Trai</b>ning <b>j</b>ob <b>kil</b>led <b>aft</b>er 24 <b>hou</b>rs" → **`MaxRuntimeInSeconds`**.

### Automated testing in ML/AI CI/CD (skill 3.3.4)

**What it is.** <b>I</b>n <b>ordi</b>nary <b>soft</b>ware, <b>tes</b>ts <b>gua</b>rd <b>t</b>he <b>co</b>de. <b>I</b>n ML <b>the</b>re <b>a</b>re *<b>thr</b>ee* <b>thi</b>ngs <b>t</b>o <b>gua</b>rd: <b>t</b>he <b>co</b>de, <b>t</b>he <b>da</b>ta <b>a</b>nd <b>t</b>he <b>mod</b>el. <b>A</b> <b>pipe</b>line <b>sho</b>uld <b>ref</b>use <b>t</b>o <b>sh</b>ip <b>anyt</b>hing <b>th</b>at <b>fai</b>ls <b>i</b>ts <b>tes</b>ts.

**Code tests:** <b>un</b>it <b>tes</b>ts <b>f</b>or <b>preproc</b>essing/<b>feat</b>ure <b>co</b>de, <b>infer</b>ence <b>hand</b>ler <b>tes</b>ts, <b>conta</b>iner <b>tes</b>ts (<b>loc</b>al <b>mo</b>de), IaC <b>tes</b>ts (<b>c</b>fn-<b>li</b>nt, CDK <b>asser</b>tions).

**Data tests:** <b>sch</b>ema <b>a</b>nd <b>qual</b>ity <b>che</b>cks (<b>Gl</b>ue <b>Da</b>ta <b>Qual</b>ity, <b>Gre</b>at <b>Expect</b>ations/<b>Dee</b>qu), [<b>dri</b>ft](00-ml-basics.md#drift) <b>v</b>s <b>trai</b>ning <b>da</b>ta.

**Model tests:**
- <b>Evalu</b>ation <b>metr</b>ics <b>v</b>s <b>thres</b>holds: **SageMaker Pipelines `ConditionStep`** <b>rea</b>ds <b>t</b>he <b>evalu</b>ation <b>rep</b>ort <b>a</b>nd <b>on</b>ly <b>regis</b>ters/<b>depl</b>oys <b>i</b>f, <b>e</b>.<b>g</b>., <b>Ar</b>ea <b>Und</b>er <b>t</b>he <b>Cur</b>ve (AUC) ≥ <b>base</b>line.
- [<b>Bi</b>as](00-ml-basics.md#bias-in-data) <b>che</b>cks (<b>Clar</b>ify <b>st</b>ep), <b>explain</b>ability <b>che</b>cks.
- [<b>Regre</b>ssion](00-ml-basics.md#supervised-unsupervised-self-supervised-and-reinforcement-learning) <b>tes</b>ts <b>o</b>n <b>gol</b>den <b>data</b>sets (<b>a</b> "<b>regre</b>ssion" <b>he</b>re <b>mea</b>ns <b>a</b> <b>n</b>ew <b>vers</b>ion <b>scor</b>ing *<b>wor</b>se* <b>th</b>an <b>bef</b>ore <b>o</b>n <b>a</b> <b>fix</b>ed <b>trus</b>ted <b>data</b>set).
- <b>Perfor</b>mance/<b>lo</b>ad <b>tes</b>ts (<b>Infer</b>ence <b>Recomm</b>ender <b>lo</b>ad <b>tes</b>ts), **shadow tests**.
- <b>Integr</b>ation <b>tes</b>ts <b>agai</b>nst <b>stag</b>ing <b>endpo</b>ints (<b>inv</b>oke <b>a</b>nd <b>vali</b>date <b>respo</b>nses).
- <b>Secu</b>rity <b>sca</b>ns (<b>Inspe</b>ctor <b>f</b>or <b>ima</b>ges).

**GenAI tests:** <b>pro</b>mpt <b>regre</b>ssion <b>sui</b>tes, [LLM-<b>a</b>s-<b>a</b>-<b>jud</b>ge](00-ml-basics.md#nlp-and-generation-metrics) <b>scor</b>ing, <b>guard</b>rail <b>tes</b>ts (<b>r</b>ed-<b>te</b>am <b>prom</b>pts), RAG <b>evalu</b>ation <b>o</b>n <b>gol</b>den <b>Q</b>&<b>A</b> (<b>Dom</b>ain 2).

**Exam traps:**
- "<b>On</b>ly <b>dep</b>loy <b>mod</b>els <b>th</b>at <b>be</b>at <b>t</b>he <b>curr</b>ent <b>mod</b>el's AUC" → **Pipelines ConditionStep + evaluation step**.
- "<b>Ver</b>ify <b>stag</b>ing <b>endp</b>oint <b>bef</b>ore <b>pr</b>od" → **integration test stage + manual approval**.

### Retraining mechanisms (skill 3.3.5)

**What it is.** <b>Mod</b>els <b>g</b>o <b>sta</b>le <b>a</b>s <b>t</b>he <b>wor</b>ld <b>chan</b>ges (<b>s</b>ee <b>dri</b>ft). *<b>Retra</b>ining* <b>automat</b>ically <b>refre</b>shes <b>th</b>em. <b>Y</b>ou <b>ne</b>ed <b>a</b> **trigger** (<b>wh</b>en), <b>a</b>nd <b>a</b> **pipeline** (<b>wh</b>at).

**Triggers:**
- **Scheduled**: EventBridge <b>Sched</b>uler → `StartPipelineExecution`.
- **Data arrival**: S3 <b>eve</b>nt/EventBridge <b>o</b>n <b>a</b> <b>n</b>ew <b>da</b>ta <b>parti</b>tion.
- **Drift/quality alarms**: <b>Mod</b>el <b>Moni</b>tor <b>viola</b>tions → CloudWatch <b>ala</b>rm/EventBridge → <b>Lam</b>bda → <b>sta</b>rt <b>retra</b>ining <b>pipe</b>line.
- **Performance decline** <b>meas</b>ured <b>wi</b>th <b>gro</b>und-<b>tru</b>th [<b>lab</b>els](00-ml-basics.md#features-labels-and-examples).
- <b>Man</b>ual.

**Pipeline:** <b>proc</b>ess <b>n</b>ew <b>da</b>ta → <b>tra</b>in (<b>wa</b>rm <b>sta</b>rt/<b>increm</b>ental <b>whe</b>re <b>suppo</b>rted) → <b>eval</b>uate <b>v</b>s <b>curr</b>ent <b>mod</b>el → <b>condit</b>ional <b>regi</b>ster (<b>pend</b>ing <b>appr</b>oval) → <b>appr</b>oval (<b>man</b>ual <b>o</b>r <b>autom</b>atic) → <b>dep</b>loy <b>v</b>ia <b>guard</b>rails.

**Exam traps:**
- "<b>Retr</b>ain <b>automat</b>ically <b>wh</b>en <b>Mod</b>el <b>Moni</b>tor <b>dete</b>cts <b>dri</b>ft" → **Model Monitor → CloudWatch alarm/EventBridge → SageMaker Pipelines**.

### Model versioning: SageMaker Model Registry and MLflow (skill 3.3.6)

**What it is.** <b>A</b> **model registry** <b>i</b>s <b>a</b> <b>catal</b>ogue <b>o</b>f <b>eve</b>ry <b>mod</b>el <b>vers</b>ion <b>wi</b>th <b>i</b>ts <b>metr</b>ics <b>a</b>nd <b>appr</b>oval <b>sta</b>tus, <b>li</b>ke <b>a</b> <b>libr</b>ary <b>wi</b>th <b>che</b>ck-<b>o</b>ut <b>reco</b>rds. <b>I</b>t <b>answ</b>ers "<b>whi</b>ch <b>mod</b>el <b>i</b>s <b>i</b>n <b>produ</b>ction, <b>w</b>ho <b>appr</b>oved <b>i</b>t, <b>a</b>nd <b>wh</b>at <b>prod</b>uced <b>i</b>t?".

**SageMaker Model Registry:**
- **Model package groups**: <b>o</b>ne <b>p</b>er ML <b>prob</b>lem; <b>ea</b>ch <b>cont</b>ains **model package versions** <b>wi</b>th <b>artif</b>acts, <b>conta</b>iner <b>ima</b>ge, <b>metr</b>ics, <b>Clar</b>ify <b>repo</b>rts, <b>mod</b>el <b>ca</b>rd, <b>line</b>age.
- **Approval status**: `PendingManualApproval` → `Approved`/`Rejected`. <b>Sta</b>tus <b>chan</b>ges <b>em</b>it **EventBridge** <b>eve</b>nts, <b>us</b>ed <b>t</b>o <b>trig</b>ger <b>deplo</b>yment.
- <b>Cro</b>ss-<b>acco</b>unt <b>shar</b>ing (<b>reso</b>urce <b>poli</b>cies), <b>stag</b>ing <b>meta</b>data, **model collections** <b>f</b>or <b>organi</b>zation.

**MLflow on SageMaker AI:** MLflow <b>Mod</b>el <b>Regi</b>stry <b>vers</b>ions/<b>alia</b>ses, <b>syn</b>ced <b>t</b>o SageMaker <b>Mod</b>el <b>Regi</b>stry <b>f</b>or <b>deplo</b>yment.

**Audit/repeatability:** <b>line</b>age <b>trac</b>king (<b>da</b>ta, <b>co</b>de, <b>jo</b>bs → <b>mod</b>el → <b>endp</b>oint), <b>mod</b>el <b>car</b>ds <b>f</b>or <b>gover</b>nance, **SageMaker Model Dashboard** (<b>a</b>ll <b>mod</b>els/<b>endpo</b>ints <b>wi</b>th <b>monit</b>oring <b>sta</b>tus).

**Exam traps:**
- "<b>Dep</b>loy <b>on</b>ly <b>appr</b>oved <b>mod</b>els <b>a</b>nd <b>ke</b>ep <b>aud</b>it <b>tra</b>il <b>o</b>f <b>vers</b>ions" → **Model Registry with approval status + EventBridge**.
- "<b>Fi</b>nd <b>whi</b>ch <b>data</b>set <b>prod</b>uced <b>mod</b>el v7" → **lineage**.

### Managing prompts (skill 3.3.7) 🆕 `[also: AIP]`

**What it is.** <b>F</b>or <b>gener</b>ative <b>ap</b>ps <b>t</b>he *<b>pro</b>mpt <b>i</b>s <b>co</b>de*: <b>chan</b>ging <b>a</b> <b>wo</b>rd <b>c</b>an <b>cha</b>nge <b>behav</b>iour. <b>Ha</b>rd-<b>cod</b>ing <b>prom</b>pts <b>i</b>n <b>t</b>he <b>a</b>pp <b>mea</b>ns <b>a</b> <b>rede</b>ploy <b>f</b>or <b>eve</b>ry <b>twe</b>ak <b>a</b>nd <b>n</b>o <b>hist</b>ory. **Bedrock Prompt Management** <b>sto</b>res <b>prom</b>pts <b>centr</b>ally, <b>wi</b>th <b>vers</b>ions.

**Features:**
- <b>Prom</b>pts <b>wi</b>th **variables** (`{{customer_name}}`), <b>mod</b>el <b>a</b>nd <b>infer</b>ence <b>configu</b>ration, <b>sys</b>tem <b>instru</b>ctions, <b>to</b>ol <b>configu</b>ration.
- **Variants**: <b>comp</b>are <b>mod</b>els/<b>word</b>ings <b>si</b>de <b>b</b>y <b>si</b>de.
- **Versions**: <b>immut</b>able <b>snaps</b>hots <b>refer</b>enced <b>b</b>y <b>Ama</b>zon <b>Reso</b>urce <b>Na</b>me (ARN) <b>fr</b>om <b>ap</b>ps (`Converse` <b>wi</b>th <b>pro</b>mpt ARN), <b>Bedr</b>ock <b>Flo</b>ws <b>a</b>nd <b>age</b>nts.
- **Prompt optimization**: <b>rewr</b>ites <b>prom</b>pts <b>f</b>or <b>a</b> <b>cho</b>sen <b>mod</b>el.
- IAM <b>cont</b>rol <b>a</b>nd <b>tagg</b>ing.

**Practices:** <b>ke</b>ep <b>prom</b>pts <b>i</b>n <b>vers</b>ion <b>cont</b>rol <b>a</b>s <b>co</b>de <b>t</b>oo, <b>r</b>un <b>pro</b>mpt <b>regre</b>ssion <b>tes</b>ts <b>bef</b>ore <b>promo</b>ting <b>a</b> <b>vers</b>ion, <b>enviro</b>nment-<b>spec</b>ific <b>vers</b>ions (<b>d</b>ev → <b>pr</b>od), <b>aud</b>it <b>w</b>ho <b>chan</b>ged <b>wh</b>at.

**Exam traps:**
- "<b>Upd</b>ate <b>chat</b>bot <b>pro</b>mpt <b>with</b>out <b>redepl</b>oying <b>t</b>he <b>a</b>pp, <b>wi</b>th <b>roll</b>back" → **Prompt Management versions** <b>refer</b>enced <b>b</b>y <b>t</b>he <b>a</b>pp.
- "<b>Comp</b>are <b>t</b>wo <b>pro</b>mpt <b>word</b>ings <b>acr</b>oss <b>mod</b>els" → **prompt variants**.

### Agent deployment pipelines and version management (skill 3.3.8) 🆕 `[also: AIP]`

**What it is.** <b>Age</b>nts <b>ha</b>ve <b>configu</b>ration (<b>instru</b>ctions, <b>too</b>ls, <b>knowl</b>edge) <b>th</b>at <b>mu</b>st <b>b</b>e <b>rele</b>ased <b>a</b>nd <b>rol</b>led <b>ba</b>ck <b>li</b>ke <b>soft</b>ware. <b>T</b>he <b>patt</b>ern: **immutable versions** <b>pl</b>us **movable aliases/endpoints** <b>th</b>at <b>poi</b>nt <b>t</b>o <b>a</b> <b>vers</b>ion.

**Bedrock Agents:**
- <b>Work</b>ing <b>dra</b>ft → **prepare** → <b>cre</b>ate **version** (<b>immut</b>able <b>snap</b>shot <b>o</b>f <b>con</b>fig, <b>act</b>ion <b>gro</b>ups, KBs).
- <b>A</b>n **alias** <b>poi</b>nts <b>t</b>o <b>a</b> <b>vers</b>ion (<b>e</b>.<b>g</b>., `prod`, `staging`); <b>ap</b>ps <b>ca</b>ll <b>t</b>he <b>ali</b>as.
- <b>Prom</b>ote <b>b</b>y <b>upda</b>ting <b>ali</b>as <b>rout</b>ing; <b>ro</b>ll <b>ba</b>ck <b>b</b>y <b>repoi</b>nting.
- IaC <b>wi</b>th CloudFormation (`AWS::Bedrock::Agent`, `AgentAlias`).

**AgentCore Runtime:**
- <b>Age</b>nt <b>co</b>de <b>pack</b>aged <b>a</b>s <b>conta</b>iner (ECR) <b>o</b>r <b>co</b>de <b>bun</b>dle.
- <b>Runt</b>ime **versions** <b>a</b>re <b>crea</b>ted <b>o</b>n <b>upd</b>ate; **endpoints** <b>poi</b>nt <b>t</b>o <b>vers</b>ions (<b>t</b>he DEFAULT <b>endp</b>oint <b>us</b>es <b>t</b>he <b>lat</b>est; <b>cus</b>tom <b>endpo</b>ints <b>p</b>in <b>vers</b>ions).
- <b>Dep</b>loy <b>v</b>ia CLI/SDK/IaC; <b>Gate</b>way <b>targ</b>ets <b>versi</b>oned <b>wi</b>th APIs.

**Pipeline:** <b>G</b>it → CodeBuild (<b>un</b>it <b>tes</b>ts <b>f</b>or <b>too</b>ls, <b>li</b>nt, <b>conta</b>iner <b>bui</b>ld, <b>pro</b>mpt/<b>age</b>nt <b>evalu</b>ation <b>tes</b>ts) → <b>dep</b>loy <b>t</b>o <b>stag</b>ing <b>ali</b>as/<b>endp</b>oint → <b>autom</b>ated <b>evalu</b>ation (<b>ta</b>sk <b>succ</b>ess <b>ra</b>te, <b>to</b>ol-<b>ca</b>ll <b>correc</b>tness, <b>guard</b>rail <b>tes</b>ts) → <b>appr</b>oval → <b>upd</b>ate <b>pr</b>od <b>ali</b>as/<b>endp</b>oint → <b>moni</b>tor (AgentCore <b>Observa</b>bility) → <b>roll</b>back <b>o</b>n <b>ala</b>rms.

**Exam traps:**
- "<b>Ro</b>ll <b>ba</b>ck <b>a</b>n <b>age</b>nt <b>t</b>o <b>i</b>ts <b>prev</b>ious <b>configu</b>ration <b>insta</b>ntly" → **point alias to previous version**.
- "<b>Auto</b>mate <b>age</b>nt <b>rele</b>ases <b>wi</b>th <b>tes</b>ts" → **CodePipeline + evaluation stage + alias update**.

### AI model testing frameworks and prompt testing (skill 3.3.9) 🆕 `[also: AIP]`

**What it is.** <b>Test</b>ing <b>gener</b>ative <b>out</b>put <b>i</b>s <b>har</b>der <b>th</b>an <b>test</b>ing <b>co</b>de <b>beca</b>use <b>answ</b>ers <b>va</b>ry. <b>Y</b>ou <b>te</b>st *<b>prope</b>rties* <b>o</b>f <b>t</b>he <b>out</b>put <b>o</b>n <b>a</b> <b>fix</b>ed <b>s</b>et <b>o</b>f <b>inp</b>uts, <b>a</b>nd <b>y</b>ou <b>r</b>e-<b>r</b>un <b>i</b>t <b>o</b>n <b>eve</b>ry <b>cha</b>nge.

**Prompt testing:**
- **Golden datasets**: <b>inp</b>uts <b>pl</b>us <b>expe</b>cted <b>prope</b>rties.
- <b>Asser</b>tions: <b>cont</b>ains/<b>reg</b>ex/JSON <b>sch</b>ema <b>vali</b>dity/<b>len</b>gth.
- <b>Sema</b>ntic <b>simil</b>arity <b>t</b>o <b>refer</b>ences; **LLM-as-a-judge** <b>rubr</b>ics.
- <b>Saf</b>ety <b>tes</b>ts (<b>jailb</b>reak, <b>pro</b>mpt <b>injec</b>tion, PII [<b>leak</b>age](00-ml-basics.md#data-leakage) <b>pro</b>bes).
- <b>Co</b>st/<b>late</b>ncy <b>budg</b>ets <b>p</b>er <b>pro</b>mpt.
- <b>R</b>un <b>o</b>n <b>eve</b>ry <b>pro</b>mpt/<b>mod</b>el <b>cha</b>nge <b>i</b>n CI (CodeBuild) <b>usi</b>ng <b>Bedr</b>ock APIs <b>o</b>r **Bedrock evaluation jobs**; <b>comp</b>are <b>vers</b>ions/<b>vari</b>ants.

**Model testing:** <b>Bedr</b>ock **model evaluation** (<b>autom</b>atic/<b>hum</b>an/<b>jud</b>ge), **fmeval** (<b>Clar</b>ify FM <b>evalu</b>ation <b>libr</b>ary: <b>accu</b>racy, <b>robus</b>tness, <b>toxi</b>city, <b>stereo</b>typing), RAG <b>evalu</b>ation, <b>regre</b>ssion <b>v</b>s <b>base</b>line, <b>A</b>/<b>B</b> <b>i</b>n <b>produ</b>ction.

**Exam traps:**
- "<b>Prev</b>ent <b>pro</b>mpt <b>chan</b>ges <b>fr</b>om <b>degra</b>ding <b>ans</b>wer <b>qual</b>ity" → **automated prompt regression tests with LLM-as-a-judge in CI**.

### FM deployment automation with fine-tuned model versioning (skill 3.3.10) 🆕

**What it is.** <b>Fi</b>ne-<b>tun</b>ing <b>prod</b>uces <b>a</b> <b>n</b>ew <b>mod</b>el <b>vers</b>ion <b>ea</b>ch <b>ti</b>me. <b>Autom</b>ation <b>sho</b>uld <b>tra</b>in, <b>te</b>st <b>a</b>nd <b>prom</b>ote <b>i</b>t, <b>a</b>nd <b>ke</b>ep <b>t</b>he <b>o</b>ld <b>o</b>ne <b>f</b>or <b>roll</b>back.

**Bedrock flow:**
1. <b>Customi</b>zation <b>j</b>ob (`CreateModelCustomizationJob`) <b>prod</b>uces <b>a</b> **custom model**, <b>versi</b>oned <b>b</b>y <b>na</b>me/ARN <b>wi</b>th <b>j</b>ob <b>meta</b>data (<b>ba</b>se <b>mod</b>el, <b>hyperpar</b>ameters, <b>trai</b>ning <b>da</b>ta).
2. <b>Eval</b>uate <b>i</b>t.
3. **Create Provisioned Throughput** (<b>o</b>r <b>u</b>se <b>o</b>n-<b>dem</b>and <b>whe</b>re <b>suppo</b>rted) <b>f</b>or <b>t</b>he <b>n</b>ew <b>cus</b>tom <b>mod</b>el.
4. <b>Upd</b>ate <b>applic</b>ation <b>configu</b>ration (<b>Param</b>eter <b>Sto</b>re/AppConfig) <b>t</b>o <b>t</b>he <b>n</b>ew <b>mod</b>el ARN.
5. <b>Ke</b>ep <b>t</b>he <b>prev</b>ious <b>mod</b>el/PT <b>f</b>or <b>roll</b>back.
- <b>Orches</b>trate <b>wi</b>th <b>St</b>ep <b>Funct</b>ions/SageMaker <b>Pipel</b>ines/CodePipeline; <b>t</b>ag <b>mod</b>els; <b>tra</b>ck <b>i</b>n MLflow/<b>Mod</b>el <b>Regi</b>stry.

**SageMaker flow:** <b>fi</b>ne-<b>tun</b>ing <b>trai</b>ning <b>j</b>ob → <b>regi</b>ster <b>i</b>n **Model Registry** (<b>pack</b>age <b>vers</b>ion) → <b>appr</b>oval → <b>dep</b>loy <b>t</b>o <b>endp</b>oint/<b>infer</b>ence <b>compo</b>nent <b>wi</b>th <b>deplo</b>yment <b>guard</b>rails; [<b>L</b>ow-<b>Ra</b>nk <b>Adapt</b>ation (LoRA)](00-ml-basics.md#model-customization-options) <b>adap</b>ters <b>a</b>s <b>sepa</b>rate <b>infer</b>ence <b>compo</b>nents <b>o</b>n <b>a</b> <b>sha</b>red <b>ba</b>se <b>mod</b>el.

**Exam traps:**
- "<b>Automat</b>ically <b>fi</b>ne-<b>tu</b>ne <b>mont</b>hly, <b>eval</b>uate, <b>a</b>nd <b>swi</b>tch <b>produ</b>ction <b>on</b>ly <b>i</b>f <b>bet</b>ter" → **pipeline: customization job → evaluation → conditional Provisioned Throughput (PT) creation + config switch**.

### RAG update and knowledge base refresh orchestration (skill 3.3.11) 🆕 `[also: AIP]`

**What it is.** <b>A</b> <b>knowl</b>edge <b>ba</b>se <b>i</b>s <b>on</b>ly <b>a</b>s <b>go</b>od <b>a</b>s <b>h</b>ow <b>fre</b>sh <b>i</b>t <b>i</b>s. <b>I</b>f <b>a</b> <b>pol</b>icy <b>chan</b>ges <b>b</b>ut <b>t</b>he <b>ind</b>ex <b>sti</b>ll <b>hol</b>ds <b>t</b>he <b>o</b>ld <b>te</b>xt, <b>t</b>he <b>b</b>ot <b>confid</b>ently <b>giv</b>es <b>t</b>he <b>o</b>ld <b>ans</b>wer. <b>Refr</b>esh <b>orchest</b>ration <b>kee</b>ps <b>t</b>he <b>ind</b>ex <b>curr</b>ent.

**Refresh triggers:**
- **Scheduled**: EventBridge <b>Sched</b>uler → <b>Lam</b>bda/<b>St</b>ep <b>Funct</b>ions → `StartIngestionJob`.
- **Event-driven**: S3 <b>Eve</b>nt <b>Notific</b>ations/EventBridge <b>o</b>n <b>n</b>ew <b>o</b>r <b>chan</b>ged <b>docum</b>ents → <b>inges</b>tion <b>j</b>ob <b>o</b>r <b>dir</b>ect `IngestKnowledgeBaseDocuments`.
- <b>Upst</b>ream <b>Extr</b>act, <b>Trans</b>form, <b>Lo</b>ad (ETL) <b>compl</b>etion (<b>Gl</b>ue <b>j</b>ob <b>sta</b>te <b>cha</b>nge → <b>sy</b>nc).

**Workflow (Step Functions):** <b>prepr</b>ocess (<b>par</b>se, <b>red</b>act PII, <b>extr</b>act <b>meta</b>data) → <b>upl</b>oad <b>t</b>o S3 → <b>sta</b>rt <b>inges</b>tion <b>j</b>ob → <b>po</b>ll <b>sta</b>tus (`GetIngestionJob`) → <b>eval</b>uate <b>wi</b>th <b>gol</b>den <b>quer</b>ies (RAG <b>evalu</b>ation) → <b>not</b>ify/<b>ale</b>rt <b>o</b>n <b>fail</b>ures.
- <b>Han</b>dle <b>dele</b>tes (<b>sy</b>nc <b>remo</b>ves <b>dele</b>ted S3 <b>obje</b>cts).
- <b>Avo</b>id <b>concu</b>rrent <b>inges</b>tion <b>jo</b>bs <b>o</b>n <b>t</b>he <b>sa</b>me <b>da</b>ta <b>sou</b>rce.
- <b>R</b>e-<b>emb</b>ed <b>every</b>thing <b>wh</b>en <b>chan</b>ging <b>t</b>he <b>embed</b>ding <b>mod</b>el (<b>n</b>ew KB/<b>ind</b>ex, <b>th</b>en <b>swi</b>tch).

**Monitoring:** <b>inges</b>tion <b>j</b>ob <b>stati</b>stics (<b>scan</b>ned/<b>inde</b>xed/<b>fai</b>led <b>docum</b>ents), CloudWatch <b>lo</b>gs <b>f</b>or KB, <b>fresh</b>ness <b>metr</b>ics.

**Exam traps:**
- "<b>Knowl</b>edge <b>ba</b>se <b>mu</b>st <b>refl</b>ect <b>dai</b>ly <b>docu</b>ment <b>upda</b>tes <b>automat</b>ically" → **EventBridge schedule → StartIngestionJob**.
- "<b>Ind</b>ex <b>n</b>ew <b>docum</b>ents <b>wit</b>hin <b>minu</b>tes <b>o</b>f <b>upl</b>oad" → **S3 event → ingestion/direct ingestion API**.

---

## Gotchas and exam traps

- **Serverless inference**: <b>n</b>o GPUs, <b>co</b>ld <b>sta</b>rts; **async**: <b>u</b>p <b>t</b>o 1 GB/1 <b>ho</b>ur, <b>sca</b>le <b>t</b>o <b>ze</b>ro; **batch transform**: <b>n</b>o <b>endp</b>oint.
- **MME** = <b>ma</b>ny <b>simi</b>lar <b>mod</b>els <b>shar</b>ing <b>insta</b>nces (`TargetModel`); **multi-container** = <b>diffe</b>rent <b>frame</b>works; **inference pipeline** = <b>seque</b>ntial <b>conta</b>iners; **inference components** = <b>p</b>er-<b>mod</b>el <b>resou</b>rces <b>a</b>nd <b>scal</b>ing.
- <b>Fi</b>ne-<b>tun</b>ed <b>Bedr</b>ock <b>mod</b>els <b>gener</b>ally <b>ne</b>ed **Provisioned Throughput**.
- **Custom Model Import** = <b>bri</b>ng <b>Hugg</b>ing <b>Fa</b>ce <b>weig</b>hts <b>f</b>or <b>suppo</b>rted <b>archite</b>ctures, <b>serve</b>rless.
- <b>Conta</b>iner <b>cont</b>ract: **`/ping` + `/invocations` on 8080**, <b>mod</b>el <b>i</b>n `/opt/ml/model`.
- <b>Priv</b>ate <b>invoc</b>ation <b>nee</b>ds **`sagemaker.runtime` interface endpoint**; **network isolation** <b>blo</b>cks <b>a</b>ll <b>conta</b>iner <b>egr</b>ess.
- <b>L</b>ow-<b>lev</b>el <b>dep</b>loy: **create_model → create_endpoint_config → create_endpoint**; <b>upda</b>tes <b>v</b>ia <b>n</b>ew <b>con</b>fig + `update_endpoint`.
- <b>Scal</b>ing <b>met</b>ric <b>defa</b>ult: **`InvocationsPerInstance`**; <b>asy</b>nc <b>us</b>es **backlog**; LLMs <b>u</b>se **concurrency**.
- <b>Deplo</b>yment <b>guard</b>rails = **blue/green (all at once/canary/linear) or rolling** + <b>ala</b>rm <b>roll</b>back.
- `iam:PassRole` <b>i</b>s <b>requ</b>ired <b>t</b>o <b>sta</b>rt SageMaker <b>jo</b>bs <b>fr</b>om CI.
- <b>Mod</b>el <b>Regi</b>stry **approval status change → EventBridge** → <b>deplo</b>yment.
- KB <b>upda</b>tes <b>ne</b>ed **ingestion jobs** (<b>sy</b>nc); <b>chan</b>ging <b>t</b>he <b>embed</b>ding <b>mod</b>el <b>mea</b>ns <b>r</b>e-<b>inde</b>xing.

## Quick-recall summary

- **Where models run**: <b>re</b>al-<b>ti</b>me, <b>serve</b>rless, <b>asy</b>nc, <b>bat</b>ch, <b>Bedr</b>ock (<b>o</b>n-<b>dem</b>and, PT, <b>bat</b>ch, <b>Cus</b>tom <b>Mod</b>el <b>Imp</b>ort, <b>Market</b>place), JumpStart/LMI <b>conta</b>iners, EKS/ECS/<b>Lam</b>bda/EC2; MME/<b>mul</b>ti-<b>conta</b>iner/<b>infer</b>ence <b>pipel</b>ines/<b>infer</b>ence <b>compo</b>nents; <b>age</b>nts (<b>Bedr</b>ock <b>Age</b>nts, AgentCore; MCP/A2A); FM <b>host</b>ing (<b>insta</b>nces, <b>ten</b>sor <b>parall</b>elism, <b>quanti</b>zation, <b>batc</b>hing, <b>time</b>outs); RAG <b>configu</b>ration (<b>hyb</b>rid, <b>reran</b>king, <b>filt</b>ers).
- **Provisioning**: <b>o</b>n-<b>dem</b>and <b>v</b>s <b>provis</b>ioned/<b>Savi</b>ngs <b>Pla</b>ns/<b>Sp</b>ot; IaC <b>wi</b>th <b>cro</b>ss-<b>sta</b>ck <b>expo</b>rts <b>a</b>nd <b>Param</b>eter <b>Sto</b>re; ML <b>conta</b>iners <b>a</b>nd <b>cont</b>ract; VPC <b>endpo</b>ints <b>a</b>nd <b>netw</b>ork <b>isola</b>tion; SDK/Boto3 <b>deplo</b>yment; <b>au</b>to <b>scal</b>ing <b>metr</b>ics; <b>knowl</b>edge <b>bas</b>es (<b>sour</b>ces, <b>pars</b>ing, <b>chun</b>king, <b>embed</b>dings, <b>vec</b>tor <b>sto</b>res, <b>inges</b>tion); <b>retri</b>eval <b>pipel</b>ines; <b>age</b>nt <b>sta</b>te/<b>mem</b>ory; GPU <b>scal</b>ing; <b>age</b>nt <b>platf</b>orms.
- **MLOps**: <b>deplo</b>yment <b>guard</b>rails <b>a</b>nd <b>roll</b>back; <b>Co</b>de* <b>too</b>ls <b>a</b>nd <b>troubles</b>hooting; <b>j</b>ob <b>configu</b>ration; <b>autom</b>ated <b>tes</b>ts; <b>retra</b>ining <b>trig</b>gers; <b>Mod</b>el <b>Regi</b>stry/MLflow; <b>Pro</b>mpt <b>Manag</b>ement; <b>age</b>nt <b>vers</b>ions/<b>alia</b>ses; <b>pro</b>mpt <b>test</b>ing; <b>fi</b>ne-<b>tun</b>ed FM <b>deplo</b>yment <b>autom</b>ation; KB <b>refr</b>esh <b>orchest</b>ration.
