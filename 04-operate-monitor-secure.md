# Domain 4: Operating, Monitoring, and Securing ML and AI Solutions (24%)

> 🔰 **Self-contained.** <b>Th</b>is <b>fi</b>le <b>expl</b>ains <b>eve</b>ry <b>serv</b>ice <b>a</b>nd ML <b>conc</b>ept <b>fr</b>om <b>ze</b>ro: <b>wh</b>at <b>i</b>t <b>i</b>s <b>i</b>n <b>pla</b>in <b>Engl</b>ish, <b>w</b>hy <b>i</b>t <b>exi</b>sts, <b>h</b>ow <b>i</b>t <b>wor</b>ks, <b>h</b>ow <b>t</b>o <b>cho</b>ose, <b>a</b>nd <b>t</b>he <b>ex</b>am <b>tra</b>ps. <b>Y</b>ou <b>d</b>o <b>n</b>ot <b>ne</b>ed <b>pri</b>or AWS <b>assoc</b>iate <b>o</b>r ML <b>knowl</b>edge. <b>Eve</b>ry <b>abbrev</b>iation <b>i</b>s <b>spel</b>led <b>o</b>ut <b>o</b>n <b>fir</b>st <b>u</b>se <b>a</b>nd <b>lis</b>ted <b>i</b>n <b>t</b>he [<b>glos</b>sary](00-abbreviations-glossary.md); [<b>t</b>he <b>bas</b>ics <b>pa</b>ge](00-ml-basics.md) <b>i</b>s <b>a</b>n <b>opti</b>onal <b>dee</b>per <b>refer</b>ence.

> **About 12 of the 50 scored questions.**
>
> <b>Tes</b>ts <b>whet</b>her <b>y</b>ou <b>c</b>an <b>moni</b>tor <b>mod</b>els, <b>Found</b>ation <b>Mod</b>els (FMs) <b>a</b>nd <b>age</b>nts <b>i</b>n <b>produ</b>ction (<b>qual</b>ity, [<b>dri</b>ft](00-ml-basics.md#drift), [<b>A</b>/<b>B</b>](00-ml-basics.md#online-vs-offline-evaluation), <b>evalua</b>tions), <b>cont</b>rol <b>infrast</b>ructure <b>co</b>st <b>a</b>nd <b>perfor</b>mance (<b>insta</b>nces, <b>capa</b>city, [<b>tok</b>ens](00-ml-basics.md#tokens-and-context-window), <b>dashb</b>oards), <b>a</b>nd <b>sec</b>ure ML/AI <b>workl</b>oads <b>e</b>nd <b>t</b>o <b>e</b>nd (<b>Iden</b>tity <b>a</b>nd <b>Acc</b>ess <b>Manag</b>ement [IAM], <b>Virt</b>ual <b>Priv</b>ate <b>Clo</b>ud [VPC], <b>encry</b>ption, <b>scan</b>ning, <b>audi</b>ting, <b>guard</b>rails).
>
> <b>Ta</b>gs <b>li</b>ke `[also: DOP]` <b>ma</b>rk <b>mate</b>rial <b>y</b>ou <b>m</b>et <b>i</b>n <b>anot</b>her <b>ex</b>am. <b>I</b>t <b>i</b>s <b>sti</b>ll <b>cove</b>red <b>i</b>n <b>fu</b>ll <b>he</b>re.

## Table of contents

- [<b>Ex</b>am <b>tas</b>ks <b>a</b>nd <b>ski</b>lls](#exam-tasks-and-skills)
- [<b>Ta</b>sk 4.1: <b>Moni</b>tor <b>mod</b>el <b>infer</b>ence <b>a</b>nd <b>perfor</b>mance](#task-41-monitor-model-inference-and-performance)
- [<b>Ta</b>sk 4.2: <b>Opti</b>mize <b>infrast</b>ructure <b>co</b>st <b>a</b>nd <b>perfor</b>mance](#task-42-optimize-infrastructure-cost-and-performance)
- [<b>Ta</b>sk 4.3: <b>Sec</b>ure ML <b>a</b>nd AI <b>workl</b>oads](#task-43-secure-ml-and-ai-workloads)
- [<b>Gotc</b>has <b>a</b>nd <b>ex</b>am <b>tra</b>ps](#gotchas-and-exam-traps)
- [<b>Qui</b>ck-<b>rec</b>all <b>summ</b>ary](#quick-recall-summary)

## Exam tasks and skills

> <b>Summa</b>rized <b>fr</b>om <b>t</b>he <b>offi</b>cial MLA-C02 <b>ex</b>am <b>gui</b>de. <b>Exa</b>ct <b>word</b>ing: https://docs.aws.amazon.com/aws-certification/latest/machine-learning-engineer-associate-02/machine-learning-engineer-associate-02.html

### Task 4.1: Monitor ML and AI model inference and performance
- **4.1.1** <b>Moni</b>tor <b>produ</b>ction <b>mod</b>el <b>perfor</b>mance (CloudWatch <b>gener</b>ative <b>Artif</b>icial <b>Intell</b>igence [AI] <b>observa</b>bility, <b>Bedr</b>ock <b>Mod</b>el <b>Evalu</b>ation, <b>dri</b>ft <b>detec</b>tion <b>pipel</b>ines).
- **4.1.2** <b>Moni</b>tor <b>workf</b>lows <b>f</b>or <b>anoma</b>lies/<b>err</b>ors <b>i</b>n <b>da</b>ta <b>proce</b>ssing <b>o</b>r [<b>infer</b>ence](00-ml-basics.md#machine-learning).
- **4.1.3** <b>Det</b>ect <b>da</b>ta <b>distri</b>bution <b>chan</b>ges <b>th</b>at <b>aff</b>ect <b>perfor</b>mance.
- **4.1.4** <b>Moni</b>tor <b>produ</b>ction <b>perfor</b>mance <b>wi</b>th <b>A</b>/<b>B</b> <b>test</b>ing.
- **4.1.5** 🆕 <b>Moni</b>tor <b>a</b>nd <b>auto</b>mate <b>manag</b>ement <b>o</b>f <b>age</b>nt <b>perfor</b>mance <b>a</b>nd <b>coordi</b>nation (<b>coordi</b>nation <b>fail</b>ures, <b>trunc</b>ated <b>strea</b>ming, <b>to</b>ol <b>fail</b>ures).
- **4.1.6** 🆕 <b>Confi</b>gure AI-<b>spec</b>ific <b>Found</b>ation <b>Mod</b>el (FM) <b>perfor</b>mance <b>monit</b>oring (<b>Bedr</b>ock <b>evalua</b>tions).

### Task 4.2: Optimize and manage ML and AI infrastructure costs and performance
- **4.2.1** <b>Sel</b>ect <b>infer</b>ence <b>inst</b>ance <b>fami</b>lies <b>f</b>or <b>perfor</b>mance <b>a</b>nd <b>co</b>st.
- **4.2.2** <b>U</b>se <b>too</b>ls <b>t</b>o <b>troubl</b>eshoot <b>a</b>nd <b>anal</b>yze <b>resou</b>rces (CloudWatch, <b>Bedr</b>ock AgentCore <b>Observa</b>bility, <b>X</b>-<b>R</b>ay).
- **4.2.3** <b>S</b>et <b>u</b>p <b>perfor</b>mance <b>dashb</b>oards.
- **4.2.4** <b>Opti</b>mize <b>capa</b>city <b>f</b>or <b>co</b>st, <b>perfor</b>mance <b>a</b>nd <b>reliab</b>ility.
- **4.2.5** <b>Opti</b>mize <b>cos</b>ts <b>a</b>nd <b>s</b>et <b>co</b>st <b>quo</b>tas <b>wi</b>th <b>co</b>st <b>manag</b>ement <b>too</b>ls.
- **4.2.6** <b>Opti</b>mize <b>cos</b>ts <b>wi</b>th <b>purch</b>asing <b>opti</b>ons.
- **4.2.7** 🆕 <b>Eval</b>uate <b>co</b>st <b>implic</b>ations <b>o</b>f FMs <b>i</b>n <b>produ</b>ction <b>infer</b>ence.
- **4.2.8** 🆕 <b>Moni</b>tor <b>age</b>nt <b>reso</b>urce <b>consum</b>ption.
- **4.2.9** 🆕 <b>Man</b>age FM <b>infer</b>ence <b>cos</b>ts <b>wi</b>th <b>usa</b>ge <b>optimi</b>zation.
- **4.2.10** 🆕 <b>Moni</b>tor AI-<b>spec</b>ific <b>co</b>st <b>patt</b>erns (<b>tok</b>en <b>usa</b>ge, <b>embed</b>ding <b>comput</b>ation, <b>vec</b>tor <b>stor</b>age).

### Task 4.3: Secure ML and AI workloads and endpoints
- **4.3.1** 🆕 <b>Sec</b>ure <b>Conti</b>nuous <b>Integr</b>ation / <b>Conti</b>nuous <b>Deli</b>very (CI/CD) <b>b</b>y <b>scan</b>ning <b>co</b>de <b>a</b>nd <b>ima</b>ges (CodeGuru, <b>Inspe</b>ctor).
- **4.3.2** <b>Lea</b>st <b>privi</b>lege <b>acc</b>ess <b>t</b>o <b>Mach</b>ine <b>Lear</b>ning (ML) <b>a</b>nd AI <b>artif</b>acts.
- **4.3.3** IAM <b>poli</b>cies <b>a</b>nd <b>rol</b>es <b>f</b>or <b>use</b>rs <b>a</b>nd <b>applic</b>ations.
- **4.3.4** <b>Monit</b>oring, <b>audi</b>ting, <b>compl</b>iance <b>a</b>nd <b>logg</b>ing (CloudTrail, <b>Con</b>fig).
- **4.3.5** <b>Troubl</b>eshoot <b>a</b>nd <b>deb</b>ug <b>secu</b>rity <b>iss</b>ues.
- **4.3.6** <b>Isol</b>ate ML/AI <b>syst</b>ems <b>wi</b>th <b>Virt</b>ual <b>Priv</b>ate <b>Clo</b>uds (VPCs), <b>subn</b>ets <b>a</b>nd <b>secu</b>rity <b>gro</b>ups.
- **4.3.7** <b>Iden</b>tify <b>a</b>nd <b>miti</b>gate <b>secu</b>rity <b>ris</b>ks <b>a</b>nd <b>vulnerab</b>ilities.
- **4.3.8** 🆕 <b>Sel</b>ect <b>crede</b>ntial <b>typ</b>es <b>f</b>or FM <b>acc</b>ess (<b>Bedr</b>ock <b>Applic</b>ation <b>Progra</b>mming <b>Inter</b>face [API] <b>ke</b>ys <b>v</b>s IAM <b>creden</b>tials).
- **4.3.9** 🆕 <b>Imple</b>ment <b>safeg</b>uards <b>a</b>nd <b>sensi</b>tive <b>da</b>ta <b>prote</b>ction (<b>Bedr</b>ock <b>Guard</b>rails) <b>f</b>or [<b>respon</b>sible AI](00-ml-basics.md#responsible-ai).

---

## Task 4.1: Monitor model inference and performance

> **Why this task exists.** <b>Deplo</b>ying <b>i</b>s <b>n</b>ot <b>t</b>he <b>fin</b>ish <b>li</b>ne. <b>Re</b>al-<b>wor</b>ld <b>da</b>ta <b>chan</b>ges, <b>traf</b>fic <b>spi</b>kes, <b>co</b>de <b>bre</b>aks, <b>a</b>nd <b>gener</b>ative <b>mod</b>els <b>dri</b>ft <b>i</b>n <b>qual</b>ity <b>o</b>r <b>co</b>st. <b>Monit</b>oring <b>i</b>s <b>h</b>ow <b>y</b>ou *<b>not</b>ice* <b>bef</b>ore <b>custo</b>mers (<b>o</b>r <b>t</b>he <b>bi</b>ll) <b>d</b>o. <b>K</b>ey <b>id</b>ea: ML <b>syst</b>ems <b>c</b>an <b>fa</b>il <b>sile</b>ntly: <b>t</b>he <b>endp</b>oint <b>retu</b>rns HTTP 200 <b>whi</b>le <b>t</b>he <b>predic</b>tions <b>a</b>re <b>gett</b>ing <b>stea</b>dily <b>wor</b>se.

### Production model monitoring (skills 4.1.1, 4.1.3) `[also: AIF]`

**What it is.** *<b>Mod</b>el <b>dri</b>ft* <b>i</b>s <b>t</b>he <b>sl</b>ow <b>dec</b>ay <b>o</b>f <b>a</b> <b>mod</b>el's <b>usefu</b>lness <b>aft</b>er <b>deplo</b>yment <b>beca</b>use <b>t</b>he <b>wor</b>ld <b>n</b>o <b>lon</b>ger <b>matc</b>hes <b>t</b>he <b>trai</b>ning <b>da</b>ta. <b>Exam</b>ple: <b>a</b> <b>mod</b>el <b>trai</b>ned <b>bef</b>ore <b>a</b> <b>pand</b>emic <b>pred</b>icts <b>shop</b>ping <b>hab</b>its <b>th</b>at <b>n</b>o <b>lon</b>ger <b>exi</b>st. **Monitoring** <b>comp</b>ares <b>wh</b>at <b>t</b>he <b>mod</b>el <b>se</b>es <b>a</b>nd <b>do</b>es <b>i</b>n <b>produ</b>ction <b>agai</b>nst <b>a</b> <b>refer</b>ence ("<b>base</b>line") <b>capt</b>ured <b>a</b>t <b>trai</b>ning <b>ti</b>me.

**Status:** <b>Gro</b>und <b>Tru</b>th, <b>A</b>2<b>I</b>, <b>Clar</b>ify, <b>Mod</b>el <b>Moni</b>tor, <b>Debu</b>gger <b>a</b>nd <b>Ro</b>le <b>Mana</b>ger <b>clo</b>sed <b>t</b>o <b>n</b>ew <b>custo</b>mers <b>o</b>n <b>Ju</b>ly 30, 2026 (<b>exis</b>ting <b>custo</b>mers <b>ke</b>ep <b>th</b>em). <b>Th</b>ey <b>c</b>an <b>sti</b>ll <b>app</b>ear <b>o</b>n <b>t</b>he <b>ex</b>am.

**SageMaker Model Monitor: the workflow, step by step.**
1. **Enable data capture** <b>o</b>n <b>t</b>he <b>endp</b>oint (`DataCaptureConfig`: <b>samp</b>ling %, <b>requ</b>est/<b>resp</b>onse, <b>K</b>ey <b>Manag</b>ement <b>Serv</b>ice [KMS] <b>encry</b>ption) <b>o</b>r [<b>bat</b>ch <b>trans</b>form](00-ml-basics.md#inference-modes). <b>A</b> <b>co</b>py <b>o</b>f <b>li</b>ve <b>requ</b>ests/<b>respo</b>nses <b>i</b>s <b>sav</b>ed <b>t</b>o <b>Sim</b>ple <b>Stor</b>age <b>Serv</b>ice (S3).
2. <b>R</b>un <b>a</b> **baselining job** <b>o</b>n <b>trai</b>ning <b>da</b>ta, <b>produ</b>cing `statistics.json` (<b>wh</b>at <b>nor</b>mal <b>da</b>ta <b>loo</b>ks <b>li</b>ke) <b>a</b>nd `constraints.json` (<b>t</b>he <b>rul</b>es).
3. <b>Cre</b>ate **monitoring schedules** (<b>hou</b>rly/<b>dai</b>ly, <b>o</b>r <b>o</b>ne-<b>ti</b>me). <b>A</b> <b>sched</b>uled <b>j</b>ob <b>comp</b>ares <b>capt</b>ured <b>da</b>ta <b>t</b>o <b>t</b>he <b>base</b>line. <b>The</b>re <b>a</b>re **four types**:
   - **Data quality**: <b>sch</b>ema/<b>stati</b>stics <b>viola</b>tions <b>a</b>nd **data drift** <b>v</b>s <b>t</b>he <b>base</b>line ([<b>miss</b>ing <b>val</b>ues](00-ml-basics.md#data-cleaning), <b>ty</b>pe <b>misma</b>tches, <b>distri</b>bution <b>dist</b>ance). <b>Nee</b>ds <b>n</b>o <b>lab</b>els.
   - **Model quality**: <b>comp</b>ares <b>predic</b>tions <b>t</b>o **ground truth [labels](00-ml-basics.md#features-labels-and-examples)** <b>y</b>ou <b>upl</b>oad <b>lat</b>er (<b>a</b> *<b>mer</b>ge <b>j</b>ob* <b>joi</b>ns <b>th</b>em <b>t</b>o <b>t</b>he <b>capt</b>ured <b>predic</b>tions) → <b>accu</b>racy/<b>preci</b>sion/<b>rec</b>all/[<b>Ro</b>ot <b>Me</b>an <b>Squa</b>red <b>Err</b>or (RMSE)](00-ml-basics.md#regression-metrics) <b>dri</b>ft. <b>Gro</b>und <b>tru</b>th <b>oft</b>en <b>arri</b>ves <b>la</b>te (<b>e</b>.<b>g</b>., <b>whet</b>her <b>a</b> <b>cust</b>omer <b>actu</b>ally <b>chur</b>ned).
   - **Bias drift** (<b>Clar</b>ify): <b>po</b>st-<b>trai</b>ning [<b>bi</b>as](00-ml-basics.md#bias-in-data) <b>metr</b>ics <b>chan</b>ging <b>ov</b>er <b>ti</b>me.
   - **Feature attribution drift** (<b>Clar</b>ify): <b>t</b>he SHAP-<b>bas</b>ed <b>impor</b>tance <b>rank</b>ing <b>o</b>f <b>feat</b>ures <b>chan</b>ges, <b>meas</b>ured <b>wi</b>th <b>a</b>n [NDCG (<b>Norma</b>lized <b>Disco</b>unted <b>Cumul</b>ative <b>Ga</b>in)](00-ml-basics.md#ranking-and-retrieval-metrics) <b>sco</b>re.
4. **Violations** <b>a</b>re <b>writ</b>ten <b>a</b>s <b>a</b> <b>rep</b>ort <b>t</b>o S3 <b>a</b>nd <b>a</b>s **CloudWatch metrics** → <b>ala</b>rms → EventBridge → <b>retra</b>ining (<b>Dom</b>ain 3) <b>o</b>r <b>notific</b>ations.

**Distribution change detection (skill 4.1.3).** <b>Detec</b>ting <b>th</b>at *<b>t</b>he <b>inp</b>ut <b>da</b>ta's <b>statis</b>tical <b>sha</b>pe <b>chan</b>ged*:
- <b>Statis</b>tical <b>tes</b>ts <b>a</b>nd <b>dista</b>nces: <b>Kolmo</b>gorov-<b>Smir</b>nov (KS), <b>Popul</b>ation <b>Stabi</b>lity <b>Ind</b>ex (PSI), <b>Kull</b>back-<b>Leib</b>ler <b>diver</b>gence (KL)/<b>Jen</b>sen-<b>Shan</b>non <b>diver</b>gence (JS), <b>L</b>-<b>infi</b>nity (<b>t</b>he <b>larg</b>est <b>sin</b>gle <b>diffe</b>rence <b>betw</b>een <b>t</b>wo <b>distrib</b>utions).
- <b>Moni</b>tor <b>inp</b>ut <b>feat</b>ures *<b>a</b>nd* <b>t</b>he <b>predi</b>ction <b>distri</b>bution. **Prediction drift needs no labels**, <b>s</b>o <b>i</b>t's <b>a</b>n <b>ear</b>ly <b>warn</b>ing.
- <b>Segm</b>ent-<b>lev</b>el <b>monit</b>oring (<b>a</b> <b>prob</b>lem <b>i</b>n <b>o</b>ne <b>cust</b>omer <b>segm</b>ent <b>c</b>an <b>hi</b>de <b>i</b>n <b>t</b>he <b>aver</b>age); <b>season</b>ality <b>aware</b>ness (<b>Dece</b>mber <b>traf</b>fic <b>i</b>sn't "<b>dri</b>ft").
- <b>F</b>or <b>te</b>xt/<b>embed</b>dings: <b>embed</b>ding <b>cent</b>roid <b>dri</b>ft (<b>t</b>he <b>aver</b>age <b>vec</b>tor <b>mov</b>es), <b>top</b>ic <b>shi</b>fts, <b>o</b>ut-<b>o</b>f-<b>vocab</b>ulary <b>rat</b>es.

**CloudWatch generative AI observability:** <b>o</b>ut-<b>o</b>f-<b>t</b>he-<b>b</b>ox <b>dashb</b>oards <b>a</b>nd <b>tra</b>ces <b>f</b>or GenAI <b>ap</b>ps <b>a</b>nd <b>age</b>nts (<b>Bedr</b>ock <b>invoca</b>tions, AgentCore <b>age</b>nts, <b>oth</b>er <b>frame</b>works <b>v</b>ia OpenTelemetry, <b>a</b>n <b>op</b>en <b>stan</b>dard <b>f</b>or <b>tra</b>ces/<b>metr</b>ics): <b>late</b>ncy, <b>tok</b>en <b>usa</b>ge, <b>err</b>ors, <b>invoc</b>ation <b>deta</b>ils, <b>e</b>nd-<b>t</b>o-<b>e</b>nd <b>tra</b>ces <b>o</b>f <b>mod</b>el/<b>to</b>ol <b>cal</b>ls.

**Bedrock Model Evaluation for production samples:** <b>period</b>ically <b>eval</b>uate <b>log</b>ged <b>prom</b>pts/<b>respo</b>nses <b>wi</b>th **[LLM-as-a-judge](00-ml-basics.md#nlp-and-generation-metrics)** <b>o</b>r <b>autom</b>atic <b>metr</b>ics <b>t</b>o <b>tra</b>ck <b>qual</b>ity <b>ov</b>er <b>ti</b>me; [<b>Retri</b>eval-<b>Augme</b>nted <b>Gener</b>ation (RAG)](00-ml-basics.md#rag) <b>evalu</b>ation <b>f</b>or <b>knowl</b>edge <b>bas</b>es.

**Drift detection pipelines:** <b>sched</b>uled SageMaker <b>Pipel</b>ines/<b>St</b>ep <b>Funct</b>ions <b>jo</b>bs <b>th</b>at <b>comp</b>ute <b>dri</b>ft <b>metr</b>ics <b>o</b>n <b>capt</b>ured <b>da</b>ta, <b>publ</b>ish <b>t</b>o CloudWatch, <b>a</b>nd <b>ala</b>rm.

**Exam traps:**
- "<b>Det</b>ect <b>wh</b>en <b>produ</b>ction <b>inp</b>uts <b>dif</b>fer <b>fr</b>om <b>trai</b>ning <b>da</b>ta" → **Model Monitor data quality**.
- "<b>Mod</b>el <b>accu</b>racy <b>drop</b>ping; <b>lab</b>els <b>arr</b>ive <b>wee</b>kly" → **model quality monitor with ground truth merge**.
- "<b>Feat</b>ure <b>impor</b>tance <b>chan</b>ging" → **feature attribution drift**.
- "<b>Tra</b>ce <b>tok</b>en <b>usa</b>ge <b>a</b>nd <b>late</b>ncy <b>acr</b>oss <b>a</b>n <b>age</b>nt's <b>mod</b>el <b>a</b>nd <b>to</b>ol <b>cal</b>ls" → **CloudWatch generative AI observability**.

### Monitoring workflows for anomalies and errors (skill 4.1.2) `[also: DOP]`

**What it is.** <b>Besi</b>des <b>mod</b>el <b>qual</b>ity, <b>t</b>he *<b>plum</b>bing* <b>c</b>an <b>fa</b>il: <b>a</b> <b>pipe</b>line <b>st</b>ep <b>cras</b>hes, <b>a</b> <b>da</b>ta <b>j</b>ob <b>err</b>ors <b>o</b>ut, <b>a</b>n <b>endp</b>oint <b>sta</b>rts <b>thro</b>wing 5XX <b>err</b>ors. <b>Y</b>ou <b>ne</b>ed <b>ale</b>rts <b>f</b>or <b>bo</b>th <b>j</b>ob <b>fail</b>ures <b>a</b>nd <b>unus</b>ual <b>metr</b>ics.

**Pipelines/jobs:**
- SageMaker <b>Pipel</b>ines <b>execu</b>tion <b>sta</b>tus <b>a</b>nd <b>st</b>ep <b>fail</b>ures (EventBridge <b>eve</b>nts: `SageMaker Model Building Pipeline Execution Status Change`, <b>trai</b>ning/<b>proce</b>ssing <b>j</b>ob <b>sta</b>te <b>cha</b>nge).
- <b>St</b>ep <b>Funct</b>ions <b>execu</b>tion <b>fail</b>ures; <b>Gl</b>ue <b>j</b>ob <b>fail</b>ures/<b>Da</b>ta <b>Qual</b>ity <b>resu</b>lts; <b>Fire</b>hose/<b>Kine</b>sis <b>err</b>ors.
- CloudWatch <b>Lo</b>gs <b>f</b>or <b>jo</b>bs (`/aws/sagemaker/TrainingJobs`, `ProcessingJobs`, `Endpoints/<name>`).

**Inference errors (metrics to know):**
- SageMaker <b>endp</b>oint: `Invocations`, **`Invocation4XXErrors`** (<b>cli</b>ent <b>err</b>ors: <b>b</b>ad <b>requ</b>ests), **`Invocation5XXErrors`** (<b>ser</b>ver <b>err</b>ors: <b>yo</b>ur <b>mod</b>el/<b>conta</b>iner <b>fai</b>led), **`ModelLatency`** (<b>ti</b>me <b>ins</b>ide <b>t</b>he <b>mod</b>el <b>conta</b>iner), **`OverheadLatency`** (SageMaker/<b>netw</b>ork <b>over</b>head <b>aro</b>und <b>i</b>t), `InvocationModelErrors`, `CPUUtilization`/`GPUUtilization`/`MemoryUtilization`, `ModelSetupTime` (<b>serve</b>rless <b>co</b>ld <b>sta</b>rts), <b>asy</b>nc `ApproximateBacklogSize`, `InvocationsFailed`.
- <b>Bedr</b>ock: `InvocationClientErrors`, `InvocationServerErrors`, `InvocationThrottles`, `InvocationLatency`.

**Anomaly detection:**
- CloudWatch **anomaly detection alarms**: CloudWatch <b>lea</b>rns <b>a</b> <b>met</b>ric's <b>nor</b>mal <b>ba</b>nd (<b>inclu</b>ding <b>dai</b>ly/<b>wee</b>kly <b>patt</b>erns) <b>a</b>nd <b>ala</b>rms <b>wh</b>en <b>i</b>t <b>lea</b>ves <b>th</b>at <b>ba</b>nd. <b>N</b>o <b>fix</b>ed <b>thres</b>hold <b>t</b>o <b>gue</b>ss.
- **Amazon DevOps Guru**: ML-<b>dete</b>cted <b>operat</b>ional <b>anoma</b>lies <b>wi</b>th <b>insi</b>ghts.
- <b>Look</b>out-<b>sty</b>le <b>statis</b>tical <b>che</b>cks <b>i</b>n <b>pipel</b>ines; <b>Ran</b>dom <b>C</b>ut <b>For</b>est <b>o</b>n <b>met</b>ric <b>stre</b>ams; <b>l</b>og <b>anom</b>aly <b>detec</b>tion.

**Exam traps:**
- "<b>Ale</b>rt <b>wh</b>en <b>t</b>he <b>endp</b>oint's <b>err</b>or <b>ra</b>te <b>o</b>r <b>late</b>ncy <b>beco</b>mes <b>unus</b>ual" → **CloudWatch anomaly detection alarm** <b>o</b>n `Invocation5XXErrors`/`ModelLatency`.
- "<b>Not</b>ify <b>wh</b>en <b>a</b> <b>trai</b>ning <b>pipe</b>line <b>fai</b>ls" → **EventBridge rule on pipeline status → Simple Notification Service (SNS)**.

### A/B testing in production (skill 4.1.4)

**What it is.** <b>A</b>n **A/B test** <b>sho</b>ws <b>t</b>wo <b>gro</b>ups <b>o</b>f <b>re</b>al <b>use</b>rs <b>t</b>wo <b>diffe</b>rent <b>vers</b>ions (<b>A</b> <b>a</b>nd <b>B</b>) <b>a</b>t <b>t</b>he <b>sa</b>me <b>ti</b>me <b>a</b>nd <b>comp</b>ares <b>t</b>he <b>outc</b>ome. <b>Offl</b>ine <b>metr</b>ics <b>s</b>ay "<b>B</b> <b>i</b>s <b>mo</b>re <b>accu</b>rate"; <b>on</b>ly <b>a</b>n <b>A</b>/<b>B</b> <b>te</b>st <b>sho</b>ws "<b>B</b> <b>ear</b>ns <b>mo</b>re <b>mon</b>ey".

**SageMaker production variants:**
- <b>Mult</b>iple <b>mod</b>els <b>beh</b>ind **one endpoint** <b>wi</b>th **traffic weights** (<b>e</b>.<b>g</b>., 80/20); <b>p</b>er-<b>vari</b>ant CloudWatch <b>metr</b>ics.
- <b>Adj</b>ust <b>weig</b>hts <b>wi</b>th `UpdateEndpointWeightsAndCapacities` *<b>with</b>out <b>redepl</b>oying*.
- <b>Clie</b>nts <b>c</b>an <b>for</b>ce <b>a</b> <b>vari</b>ant <b>wi</b>th `TargetVariant` (<b>e</b>.<b>g</b>., <b>f</b>or <b>test</b>ers).

**Measure:** <b>busi</b>ness KPIs (<b>conve</b>rsion, <b>cli</b>ck-<b>thro</b>ugh) <b>log</b>ged <b>wi</b>th <b>t</b>he <b>vari</b>ant <b>na</b>me, <b>mod</b>el <b>qual</b>ity <b>wi</b>th <b>gro</b>und <b>tru</b>th, <b>late</b>ncy/<b>co</b>st <b>p</b>er <b>vari</b>ant, <b>a</b>nd **statistical significance** (<b>eno</b>ugh <b>da</b>ta <b>th</b>at <b>t</b>he <b>diffe</b>rence <b>i</b>sn't <b>cha</b>nce) <b>bef</b>ore <b>promo</b>ting <b>t</b>he <b>win</b>ner.

**Other options:** **shadow testing** (<b>n</b>o <b>us</b>er <b>imp</b>act), <b>Bedr</b>ock <b>age</b>nt <b>alia</b>ses/<b>pro</b>mpt <b>vers</b>ions <b>spl</b>it <b>a</b>t <b>t</b>he <b>applic</b>ation <b>lev</b>el, <b>feat</b>ure <b>fla</b>gs <b>i</b>n <b>a</b>pp <b>co</b>de (AppConfig; CloudWatch <b>Evide</b>ntly-<b>sty</b>le).

**Exam traps:**
- "<b>Comp</b>are <b>busi</b>ness <b>imp</b>act <b>o</b>f <b>t</b>wo <b>mod</b>els <b>o</b>n <b>li</b>ve <b>use</b>rs" → **production variants with weights**.
- "<b>Gradu</b>ally <b>mo</b>ve <b>traf</b>fic <b>t</b>o <b>t</b>he <b>win</b>ner" → **update weights**.

### Monitoring agent performance and coordination (skill 4.1.5) 🆕 `[also: AIP]`

**What it is.** <b>A</b>n <b>age</b>nt <b>tak</b>es <b>ma</b>ny <b>ste</b>ps (<b>pl</b>an, <b>ca</b>ll <b>too</b>ls, <b>re</b>ad <b>resu</b>lts, <b>ret</b>ry), <b>s</b>o <b>i</b>t <b>c</b>an <b>fa</b>il <b>i</b>n <b>ma</b>ny <b>pla</b>ces <b>th</b>at <b>a</b> <b>sim</b>ple <b>mod</b>el <b>ca</b>ll <b>c</b>an't: <b>a</b> <b>to</b>ol <b>tim</b>es <b>o</b>ut, <b>t</b>wo <b>age</b>nts <b>wa</b>it <b>o</b>n <b>ea</b>ch <b>oth</b>er <b>fore</b>ver, <b>o</b>r <b>t</b>he <b>ans</b>wer <b>i</b>s <b>c</b>ut <b>o</b>ff <b>m</b>id-<b>sent</b>ence.

**Signals to watch:**
- <b>Ta</b>sk <b>succ</b>ess/<b>fail</b>ure <b>ra</b>te, <b>ste</b>ps <b>p</b>er <b>ta</b>sk.
- **Tool call errors/timeouts**, <b>to</b>ol <b>late</b>ncy, <b>retr</b>ies.
- <b>Guard</b>rail <b>interve</b>ntions, <b>mod</b>el <b>err</b>ors/<b>throt</b>tles.
- <b>Tok</b>en <b>usa</b>ge <b>p</b>er <b>sess</b>ion, <b>sess</b>ion <b>dura</b>tion.
- **Coordination failures**: <b>a</b> <b>super</b>visor <b>misro</b>uting <b>a</b> <b>ta</b>sk, <b>age</b>nts <b>wait</b>ing <b>o</b>n <b>ea</b>ch <b>oth</b>er, <b>loo</b>ps/<b>exces</b>sive <b>itera</b>tions, <b>hand</b>off <b>fail</b>ures <b>i</b>n <b>mul</b>ti-<b>age</b>nt <b>o</b>r [<b>Age</b>nt-<b>t</b>o-<b>Age</b>nt (A2A)](00-ml-basics.md#ai-agents) <b>set</b>ups.
- **Truncated streaming**: <b>respo</b>nses <b>c</b>ut <b>o</b>ff <b>b</b>y `max_tokens` (`stopReason=max_tokens`), <b>cli</b>ent <b>time</b>outs, <b>conne</b>ction <b>dro</b>ps.
- <b>Mem</b>ory <b>retri</b>eval <b>fail</b>ures.

**Tools:**
- **AgentCore Observability**: OpenTelemetry <b>tra</b>ces/<b>spa</b>ns <b>f</b>or <b>ea</b>ch <b>age</b>nt <b>st</b>ep, <b>mod</b>el <b>ca</b>ll <b>a</b>nd <b>to</b>ol <b>ca</b>ll; <b>metr</b>ics <b>a</b>nd <b>dashb</b>oards <b>i</b>n CloudWatch.
- **Bedrock Agents trace** (`enableTrace`): <b>sho</b>ws <b>orchest</b>ration <b>reaso</b>ning, <b>act</b>ion <b>gro</b>up <b>invoca</b>tions, KB <b>look</b>ups, <b>guard</b>rail <b>resu</b>lts.
- CloudWatch <b>gener</b>ative AI <b>observa</b>bility, <b>X</b>-<b>R</b>ay, <b>Lam</b>bda <b>metr</b>ics <b>f</b>or <b>to</b>ol <b>funct</b>ions, <b>struc</b>tured <b>lo</b>gs.

**Automated management (self-healing):**
- <b>Ala</b>rms <b>o</b>n <b>to</b>ol <b>err</b>or <b>rat</b>es/<b>late</b>ncy → EventBridge → <b>Lam</b>bda (<b>disa</b>ble <b>a</b> <b>fail</b>ing <b>to</b>ol, <b>swi</b>tch <b>t</b>o <b>a</b> <b>fall</b>back <b>mod</b>el/<b>to</b>ol, <b>pa</b>ge <b>o</b>n-<b>ca</b>ll).
- **Circuit breakers** (<b>st</b>op <b>call</b>ing <b>a</b> <b>fail</b>ing <b>depen</b>dency <b>f</b>or <b>a</b> <b>whi</b>le) <b>a</b>nd <b>retr</b>ies <b>wi</b>th <b>back</b>off <b>i</b>n <b>too</b>ls.
- **Max iteration/timeouts** <b>t</b>o <b>st</b>op <b>loo</b>ps.
- <b>Incr</b>ease `maxTokens` <b>o</b>r <b>a</b>sk <b>f</b>or <b>shor</b>ter <b>outp</b>uts <b>wh</b>en <b>trunc</b>ation <b>i</b>s <b>dete</b>cted; <b>contin</b>uation <b>log</b>ic <b>f</b>or <b>trunc</b>ated <b>stre</b>ams.
- <b>Hea</b>lth <b>che</b>cks <b>o</b>n <b>Mod</b>el <b>Cont</b>ext <b>Prot</b>ocol (MCP) <b>serv</b>ers/<b>to</b>ol <b>endpo</b>ints.
- <b>Au</b>to-<b>roll</b>back <b>o</b>f <b>t</b>he <b>age</b>nt <b>ali</b>as <b>o</b>n <b>degr</b>aded <b>succ</b>ess <b>rat</b>es.

**Exam traps:**
- "<b>Age</b>nt <b>respo</b>nses <b>somet</b>imes <b>st</b>op <b>m</b>id-<b>sent</b>ence" → **truncation (`max_tokens`) or stream timeout** → <b>rai</b>se <b>m</b>ax <b>tok</b>ens/<b>han</b>dle <b>contin</b>uation, <b>che</b>ck <b>cli</b>ent <b>time</b>outs.
- "<b>Fi</b>nd <b>whi</b>ch <b>to</b>ol <b>ca</b>ll <b>cau</b>ses <b>age</b>nt <b>fail</b>ures" → **AgentCore Observability traces / agent trace**.
- "<b>Det</b>ect <b>age</b>nts <b>stu</b>ck <b>i</b>n <b>loo</b>ps" → <b>itera</b>tion <b>metr</b>ics + <b>lim</b>its.

### AI-specific FM performance monitoring (skill 4.1.6) 🆕 `[also: AIP]`

**What it is.** <b>F</b>or <b>a</b> <b>found</b>ation <b>mod</b>el <b>y</b>ou <b>moni</b>tor <b>t</b>wo <b>thi</b>ngs: *<b>opera</b>tions* (<b>i</b>s <b>i</b>t <b>fa</b>st, <b>avail</b>able, <b>wit</b>hin <b>quo</b>ta?) <b>a</b>nd *<b>qual</b>ity* (<b>a</b>re <b>t</b>he <b>answ</b>ers <b>sti</b>ll <b>go</b>od, <b>grou</b>nded <b>a</b>nd <b>sa</b>fe?).

**Operational metrics** (CloudWatch <b>names</b>pace `AWS/Bedrock`): `Invocations`, `InvocationLatency`, **time to first token**, `InputTokenCount`, `OutputTokenCount`, `InvocationThrottles`, <b>cli</b>ent/<b>ser</b>ver <b>err</b>ors, <b>p</b>er <b>mod</b>el ID <b>a</b>nd <b>infer</b>ence <b>prof</b>ile; <b>guard</b>rail <b>metr</b>ics (`InvocationsIntervened`).

**Quality metrics:**
- <b>Sched</b>uled **Bedrock model evaluation** / RAG <b>evalu</b>ation <b>jo</b>bs <b>o</b>n <b>samp</b>led <b>produ</b>ction <b>traf</b>fic (<b>correc</b>tness, [<b>faithf</b>ulness](00-ml-basics.md#rag-specific-metrics), <b>helpfu</b>lness, <b>harmfu</b>lness).
- <b>Us</b>er <b>feed</b>back (<b>thu</b>mbs).
- [<b>Halluci</b>nation](00-ml-basics.md#hallucination) <b>indic</b>ators (<b>conte</b>xtual <b>groun</b>ding <b>sco</b>res).
- <b>Refu</b>sal <b>rat</b>es, <b>for</b>mat <b>vali</b>dity <b>rat</b>es.

**Model invocation logging** <b>t</b>o CloudWatch <b>Lo</b>gs/S3 (<b>prom</b>pts, <b>respo</b>nses, <b>meta</b>data) <b>i</b>s <b>t</b>he <b>da</b>ta <b>sou</b>rce <b>f</b>or <b>evalu</b>ation (<b>prot</b>ect <b>Perso</b>nally <b>Identi</b>fiable <b>Inform</b>ation [PII]; <b>s</b>ee 4.3.9).

**Exam traps:**
- "<b>Contin</b>uously <b>che</b>ck <b>whet</b>her <b>t</b>he FM's <b>ans</b>wer <b>qual</b>ity <b>decl</b>ines" → **scheduled Bedrock evaluations (LLM-as-a-judge) on logged invocations**.
- "<b>Ale</b>rt <b>wh</b>en <b>throt</b>tling <b>incre</b>ases" → **`InvocationThrottles` alarm**.

---

## Task 4.2: Optimize infrastructure cost and performance

> **Why this task exists.** GPUs <b>a</b>nd <b>found</b>ation <b>mod</b>el <b>tok</b>ens <b>a</b>re <b>expen</b>sive. <b>T</b>he <b>sa</b>me <b>predi</b>ction <b>c</b>an <b>co</b>st 10× <b>mo</b>re <b>o</b>n <b>t</b>he <b>wro</b>ng <b>inst</b>ance, <b>t</b>he <b>wro</b>ng <b>pric</b>ing <b>mod</b>el, <b>o</b>r <b>wi</b>th <b>a</b> <b>bloa</b>ted <b>pro</b>mpt. <b>Th</b>is <b>ta</b>sk <b>i</b>s <b>abo</b>ut <b>spen</b>ding <b>on</b>ly <b>wh</b>at <b>t</b>he <b>work</b>load <b>nee</b>ds <b>whi</b>le <b>stay</b>ing <b>fa</b>st <b>a</b>nd <b>reli</b>able.

### Selecting inference instance families (skill 4.2.1)

**What it is.** <b>A</b>n *<b>inst</b>ance* <b>i</b>s <b>a</b> <b>ren</b>ted <b>ser</b>ver. <b>Inst</b>ance **families** <b>a</b>re <b>hard</b>ware <b>flav</b>ours: <b>so</b>me <b>ha</b>ve <b>lo</b>ts <b>o</b>f CPU, <b>so</b>me <b>lo</b>ts <b>o</b>f <b>mem</b>ory, <b>so</b>me GPUs, <b>so</b>me <b>cus</b>tom AWS AI <b>chi</b>ps. <b>T</b>he <b>let</b>ter <b>aft</b>er `ml.` <b>tel</b>ls <b>y</b>ou <b>t</b>he <b>flav</b>our. <b>T</b>he <b>rig</b>ht <b>fam</b>ily <b>depe</b>nds <b>o</b>n <b>t</b>he <b>mod</b>el: <b>a</b> <b>sma</b>ll XGBoost <b>mod</b>el <b>gai</b>ns <b>noth</b>ing <b>fr</b>om <b>a</b> GPU; <b>a</b> <b>lar</b>ge <b>transf</b>ormer <b>i</b>s <b>painf</b>ully <b>sl</b>ow <b>with</b>out <b>o</b>ne.

| <b>Fam</b>ily | <b>U</b>se |
|---|---|
| **ml.c** (<b>comp</b>ute <b>optim</b>ized: c5, c6i, c7g <b>Grav</b>iton) | <b>Cent</b>ral <b>Proce</b>ssing <b>Un</b>it (CPU) <b>infer</b>ence <b>f</b>or <b>clas</b>sic ML (XGBoost, <b>sci</b>kit-<b>lea</b>rn), <b>lig</b>ht <b>Natu</b>ral <b>Lang</b>uage <b>Proce</b>ssing (NLP) |
| **ml.m** (<b>gene</b>ral <b>purp</b>ose) | <b>Bala</b>nced, <b>sma</b>ll <b>mod</b>els, <b>p</b>re/<b>po</b>st-<b>proce</b>ssing |
| **ml.r** (<b>mem</b>ory <b>optim</b>ized) | <b>Lar</b>ge <b>i</b>n-<b>mem</b>ory <b>mod</b>els/<b>feat</b>ure <b>look</b>ups |
| **ml.g** (g4dn T4, g5 A10G, g6 L4, g6e L40S <b>Grap</b>hics <b>Proce</b>ssing <b>Uni</b>ts [GPUs]) | <b>Co</b>st-<b>effec</b>tive [GPU](00-ml-basics.md#gpu-accelerators-and-instance-families) <b>infer</b>ence <b>f</b>or [<b>de</b>ep <b>lear</b>ning](00-ml-basics.md#neural-networks-and-deep-learning)/[<b>Lar</b>ge <b>Lang</b>uage <b>Mod</b>els (LLMs)](00-ml-basics.md#foundation-model-and-llm) <b>u</b>p <b>t</b>o <b>med</b>ium <b>si</b>ze |
| **ml.p** (p4d A100, p5 H100/H200) | <b>Larg</b>est <b>mod</b>els, <b>high</b>est <b>throu</b>ghput, <b>trai</b>ning |
| **ml.inf2** (<b>Ama</b>zon <b>W</b>eb <b>Serv</b>ices [AWS] Inferentia2) | <b>Low</b>est <b>co</b>st <b>p</b>er <b>infer</b>ence <b>f</b>or <b>suppo</b>rted <b>de</b>ep <b>lear</b>ning/LLM <b>mod</b>els (<b>Neu</b>ron <b>Soft</b>ware <b>Develo</b>pment <b>K</b>it [SDK] <b>compil</b>ation: <b>t</b>he <b>mod</b>el <b>mu</b>st <b>b</b>e <b>comp</b>iled <b>f</b>or <b>t</b>he <b>ch</b>ip) |
| **ml.trn1/trn2** (<b>Trai</b>nium) | <b>Trai</b>ning (<b>al</b>so <b>infer</b>ence <b>o</b>n <b>t</b>rn) <b>co</b>st-<b>effici</b>ently |
| **Serverless inference** | CPU <b>on</b>ly; <b>interm</b>ittent <b>traf</b>fic |

**Tools that decide for you:**
- **SageMaker Inference Recommender**: <b>lo</b>ad-<b>tes</b>ts <b>candi</b>date <b>inst</b>ance <b>typ</b>es/<b>conf</b>igs <b>a</b>nd <b>repo</b>rts <b>late</b>ncy, <b>throu</b>ghput <b>a</b>nd <b>co</b>st <b>p</b>er <b>infer</b>ence (<b>defa</b>ult <b>a</b>nd <b>adva</b>nced <b>jo</b>bs).
- <b>Comp</b>ute <b>Optim</b>izer, CloudWatch <b>utiliz</b>ation.

**Exam traps:**
- "<b>Low</b>est <b>co</b>st <b>p</b>er <b>infer</b>ence <b>f</b>or <b>a</b> <b>transf</b>ormer <b>mod</b>el <b>a</b>t <b>sca</b>le" → **Inferentia2 (inf2)**.
- "<b>Sma</b>ll XGBoost <b>mod</b>el, <b>re</b>al-<b>ti</b>me" → **ml.c CPU**.
- "<b>Cho</b>ose <b>inst</b>ance <b>ty</b>pe <b>wi</b>th <b>da</b>ta-<b>dri</b>ven <b>bench</b>marks" → **Inference Recommender**.

### Troubleshooting and analysis tools (skill 4.2.2) `[also: DOP]`

**What it is.** <b>Wh</b>en <b>somet</b>hing <b>i</b>s <b>sl</b>ow, <b>fail</b>ing <b>o</b>r <b>expen</b>sive, <b>whi</b>ch <b>to</b>ol <b>sho</b>ws *<b>whe</b>re*? <b>Ea</b>ch <b>to</b>ol <b>se</b>es <b>a</b> <b>diffe</b>rent <b>lay</b>er.

- **Amazon CloudWatch**: <b>endp</b>oint/<b>j</b>ob <b>metr</b>ics, <b>Lo</b>gs <b>Insi</b>ghts (<b>que</b>ry <b>conta</b>iner <b>lo</b>gs), <b>ala</b>rms, <b>anom</b>aly <b>detec</b>tion, **Container/Lambda Insights**, <b>gener</b>ative AI <b>observa</b>bility, <b>Applic</b>ation <b>Sign</b>als.
- **Amazon Bedrock AgentCore Observability**: <b>tra</b>ces <b>o</b>f <b>age</b>nt <b>sess</b>ions (<b>mod</b>el <b>cal</b>ls, <b>to</b>ol <b>invoca</b>tions, <b>mem</b>ory <b>opera</b>tions), <b>metr</b>ics (<b>late</b>ncy, <b>err</b>ors, <b>tok</b>en <b>usa</b>ge, <b>sess</b>ion <b>cou</b>nts), <b>dashb</b>oards <b>i</b>n CloudWatch, OpenTelemetry-<b>compa</b>tible <b>f</b>or <b>thi</b>rd-<b>par</b>ty <b>too</b>ls.
- **AWS X-Ray**: <b>distri</b>buted <b>tra</b>ces (<b>t</b>he <b>pa</b>th <b>o</b>f <b>o</b>ne <b>requ</b>est <b>acr</b>oss <b>serv</b>ices) <b>su</b>ch <b>a</b>s API <b>Gate</b>way → <b>Lam</b>bda → SageMaker <b>endp</b>oint/<b>Bedr</b>ock <b>cal</b>ls; <b>fin</b>ds <b>late</b>ncy <b>hots</b>pots.
- **SageMaker tools**: **Debugger/Profiler** (<b>trai</b>ning <b>bottle</b>necks), **Model Monitor**, **Model Dashboard**, **Inference Recommender**, <b>a</b>nd <b>endp</b>oint `ModelLatency` <b>v</b>s `OverheadLatency` (<b>mod</b>el <b>comp</b>ute <b>v</b>s SageMaker <b>over</b>head/<b>netw</b>ork).
- **Other**: CloudTrail (API <b>err</b>ors/<b>permis</b>sions), <b>Co</b>st <b>Expl</b>orer (<b>co</b>st <b>spi</b>kes), <b>Trus</b>ted <b>Advi</b>sor, <b>Comp</b>ute <b>Optim</b>izer, DevOps <b>Gu</b>ru.

**Exam traps:**
- "<b>Late</b>ncy <b>hi</b>gh: <b>i</b>s <b>i</b>t <b>t</b>he <b>mod</b>el <b>o</b>r <b>t</b>he <b>netw</b>ork/<b>over</b>head?" → <b>comp</b>are **`ModelLatency` vs `OverheadLatency`**.
- "<b>Whi</b>ch <b>age</b>nt <b>st</b>ep <b>i</b>s <b>sl</b>ow?" → **AgentCore Observability traces**.

### Performance dashboards (skill 4.2.3) `[also: DOP]`

**What it is.** <b>A</b> *<b>dashb</b>oard* <b>i</b>s <b>o</b>ne <b>scr</b>een <b>o</b>f <b>cha</b>rts <b>s</b>o <b>hum</b>ans <b>c</b>an <b>s</b>ee <b>hea</b>lth <b>a</b>t <b>a</b> <b>gla</b>nce.

- **CloudWatch dashboards** <b>combi</b>ning <b>endp</b>oint <b>metr</b>ics (<b>invoca</b>tions, <b>late</b>ncy p50/p90/p99 (<b>t</b>he <b>late</b>ncy <b>und</b>er <b>whi</b>ch 50/90/99% <b>o</b>f <b>requ</b>ests <b>fa</b>ll; p99 <b>reve</b>als <b>t</b>he <b>sl</b>ow <b>ta</b>il), <b>err</b>ors, <b>utiliz</b>ation, <b>inst</b>ance <b>cou</b>nt), <b>Bedr</b>ock <b>metr</b>ics (<b>tok</b>ens, <b>late</b>ncy, <b>throt</b>tles), <b>Mod</b>el <b>Moni</b>tor <b>viola</b>tion <b>metr</b>ics, <b>pipe</b>line <b>sta</b>tus, <b>co</b>st <b>metr</b>ics (<b>bill</b>ing/<b>estim</b>ated <b>char</b>ges). <b>Cro</b>ss-<b>acco</b>unt/<b>cro</b>ss-<b>Reg</b>ion <b>dashb</b>oards; <b>autom</b>atic <b>dashb</b>oards <b>f</b>or SageMaker/<b>Bedr</b>ock; <b>gener</b>ative AI <b>observa</b>bility <b>dashb</b>oards.
- **SageMaker Model Dashboard**: <b>gover</b>nance <b>vi</b>ew <b>o</b>f <b>mod</b>els, <b>endpo</b>ints, <b>monit</b>oring <b>sta</b>tus.
- **SageMaker Studio** <b>exper</b>iment/<b>j</b>ob <b>vie</b>ws; **MLflow** <b>Us</b>er <b>Inter</b>face (UI) <b>f</b>or <b>trai</b>ning <b>metr</b>ics.
- **Amazon Quick (QuickSight)** <b>f</b>or <b>busi</b>ness-<b>fac</b>ing <b>mod</b>el KPIs (<b>fr</b>om <b>lo</b>gs <b>i</b>n S3/<b>Ath</b>ena).
- <b>Ama</b>zon <b>Mana</b>ged <b>Graf</b>ana (<b>o</b>ut <b>o</b>f <b>sco</b>pe <b>f</b>or MLA <b>b</b>ut <b>com</b>mon).

**Exam traps:**
- "<b>Sin</b>gle <b>vi</b>ew <b>o</b>f <b>late</b>ncy, <b>err</b>ors <b>a</b>nd <b>tok</b>en <b>usa</b>ge <b>f</b>or <b>a</b>ll GenAI <b>ap</b>ps" → **CloudWatch dashboard/generative AI observability**.

### Optimizing capacity: cost, performance, reliability (skill 4.2.4)

**What it is.** <b>Thr</b>ee <b>goa</b>ls <b>pu</b>ll <b>agai</b>nst <b>ea</b>ch <b>oth</b>er: <b>che</b>ap (<b>f</b>ew <b>insta</b>nces), <b>fa</b>st (<b>eno</b>ugh <b>insta</b>nces), <b>reli</b>able (<b>spa</b>re <b>insta</b>nces <b>i</b>f <b>o</b>ne <b>fai</b>ls). <b>Capa</b>city <b>optimi</b>zation <b>fin</b>ds <b>t</b>he <b>bala</b>nce.

- **Right-size and auto scale** <b>endpo</b>ints: <b>tar</b>get <b>trac</b>king <b>o</b>n <b>invoca</b>tions/<b>concur</b>rency; <b>sched</b>uled <b>scal</b>ing <b>f</b>or <b>kno</b>wn <b>pea</b>ks. <b>Ke</b>ep <b>mini</b>mum <b>insta</b>nces ≥ 2 <b>acr</b>oss <b>Availa</b>bility <b>Zon</b>es (AZs) <b>f</b>or **reliability** <b>o</b>f <b>re</b>al-<b>ti</b>me <b>endpo</b>ints (SageMaker <b>spre</b>ads <b>insta</b>nces <b>acr</b>oss AZs, <b>s</b>o <b>i</b>f <b>o</b>ne AZ <b>fai</b>ls, <b>anot</b>her <b>sti</b>ll <b>ser</b>ves).
- **Consolidate**: <b>mul</b>ti-<b>mod</b>el <b>endpo</b>ints, <b>infer</b>ence <b>compo</b>nents, <b>mul</b>ti-<b>conta</b>iner <b>endpo</b>ints; **serverless/async with scale to zero** <b>f</b>or <b>l</b>ow <b>traf</b>fic; <b>bat</b>ch <b>f</b>or <b>offl</b>ine.
- **Model optimization**: [<b>quanti</b>zation](00-ml-basics.md#model-compression), <b>compil</b>ation (<b>Neu</b>ron <b>f</b>or <b>Infer</b>entia), [<b>distil</b>lation](00-ml-basics.md#model-customization-options) <b>t</b>o <b>smal</b>ler <b>mod</b>els, <b>effic</b>ient <b>serv</b>ing <b>conta</b>iners (<b>conti</b>nuous <b>batc</b>hing).
- **Capacity reservations**: <b>Trai</b>ning <b>Pla</b>ns/<b>rese</b>rved <b>capa</b>city <b>f</b>or <b>sca</b>rce GPUs; <b>serv</b>ice <b>quo</b>ta <b>incre</b>ases <b>i</b>n <b>adva</b>nce; <b>Bedr</b>ock <b>Provis</b>ioned <b>Throu</b>ghput <b>f</b>or <b>guara</b>nteed FM <b>capa</b>city; <b>cro</b>ss-<b>Reg</b>ion <b>infer</b>ence <b>f</b>or <b>resil</b>ience.

**Exam traps:**
- "<b>Endp</b>oint <b>mu</b>st <b>surv</b>ive <b>a</b>n AZ <b>fail</b>ure" → **≥ 2 instances** (SageMaker <b>distri</b>butes <b>acr</b>oss AZs).
- "<b>Ma</b>ny <b>l</b>ow-<b>traf</b>fic <b>mod</b>els" → **Multi-Model Endpoint (MME)/inference components**.

### Cost management tools and cost quotas (skill 4.2.5) `[also: DOP]`

**What it is.** <b>Y</b>ou <b>c</b>an't <b>cont</b>rol <b>wh</b>at <b>y</b>ou <b>c</b>an't <b>s</b>ee. AWS <b>off</b>ers <b>too</b>ls <b>t</b>o *<b>s</b>ee, <b>attri</b>bute, <b>ale</b>rt <b>o</b>n <b>a</b>nd <b>c</b>ap* <b>spe</b>nd.

- **AWS Budgets**: <b>co</b>st/<b>usa</b>ge <b>budg</b>ets <b>p</b>er <b>serv</b>ice, <b>t</b>ag <b>o</b>r <b>acco</b>unt; <b>ale</b>rts <b>o</b>n <b>act</b>ual/<b>fore</b>cast; **budget actions** <b>t</b>o <b>app</b>ly IAM/SCP <b>restri</b>ctions <b>o</b>r <b>st</b>op <b>resou</b>rces.
- **Cost Explorer**: <b>anal</b>yze <b>b</b>y <b>serv</b>ice/<b>t</b>ag/<b>usa</b>ge <b>ty</b>pe; <b>forec</b>asts; <b>Savi</b>ngs <b>Pla</b>ns <b>recommen</b>dations.
- **AWS Billing and Cost Management**: <b>co</b>st <b>alloc</b>ation <b>ta</b>gs, <b>Co</b>st <b>Categ</b>ories, **Cost Anomaly Detection** (ML <b>fla</b>gs <b>unus</b>ual <b>spe</b>nd), <b>Da</b>ta <b>Expo</b>rts/<b>Co</b>st <b>a</b>nd <b>Usa</b>ge <b>Rep</b>ort (CUR).
- **SageMaker cost allocation via tags** (<b>jo</b>bs, <b>endpo</b>ints, <b>Stu</b>dio <b>use</b>rs/<b>spa</b>ces).
- <b>Bedr</b>ock **application inference profiles** <b>wi</b>th <b>ta</b>gs <b>t</b>o <b>attri</b>bute FM <b>cos</b>ts <b>p</b>er <b>a</b>pp/<b>te</b>am.

**Quotas as cost controls (limits that prevent surprise bills):**
- **Service Quotas** <b>f</b>or SageMaker <b>inst</b>ance <b>typ</b>es <b>p</b>er <b>acco</b>unt (<b>lim</b>it <b>h</b>ow <b>ma</b>ny GPU <b>insta</b>nces <b>c</b>an <b>b</b>e <b>laun</b>ched).
- <b>Bedr</b>ock <b>tok</b>ens-<b>p</b>er-<b>min</b>ute <b>quo</b>tas.
- SCPs (<b>Serv</b>ice <b>Cont</b>rol <b>Poli</b>cies, <b>organi</b>zation-<b>wi</b>de <b>permi</b>ssion <b>guard</b>rails)/IAM <b>condi</b>tions <b>restri</b>cting <b>allo</b>wed <b>inst</b>ance <b>typ</b>es (`sagemaker:InstanceTypes`).
- <b>Stu</b>dio <b>lifec</b>ycle <b>conf</b>igs <b>t</b>o <b>sh</b>ut <b>do</b>wn <b>id</b>le <b>ap</b>ps.

**Exam traps:**
- "<b>Ale</b>rt <b>da</b>ta <b>scie</b>nce <b>te</b>am <b>wh</b>en <b>mont</b>hly SageMaker <b>spe</b>nd <b>fore</b>cast <b>exce</b>eds $10K" → **AWS Budgets**.
- "<b>Prev</b>ent <b>use</b>rs <b>fr</b>om <b>launc</b>hing p5 <b>insta</b>nces" → **SCP/IAM condition on `sagemaker:InstanceTypes`**.
- "<b>Attri</b>bute <b>Bedr</b>ock <b>spe</b>nd <b>t</b>o <b>ea</b>ch <b>applic</b>ation" → **application inference profiles + tags**.

### Purchasing options (skill 4.2.6)

**What it is.** <b>T</b>he <b>sa</b>me <b>ser</b>ver <b>c</b>an <b>b</b>e <b>bou</b>ght <b>diffe</b>rent <b>wa</b>ys. <b>P</b>ay-<b>a</b>s-<b>y</b>ou-<b>g</b>o <b>i</b>s <b>flex</b>ible <b>a</b>nd <b>pric</b>iest; <b>commit</b>ments <b>a</b>nd <b>spa</b>re <b>capa</b>city <b>a</b>re <b>chea</b>per <b>b</b>ut <b>const</b>rain <b>y</b>ou.

- **SageMaker Savings Plans**: 1 <b>o</b>r 3 <b>yea</b>rs, <b>a</b> $/<b>ho</b>ur <b>commi</b>tment, <b>u</b>p <b>t</b>o ~64% <b>o</b>ff; <b>app</b>ly <b>acr</b>oss <b>inst</b>ance <b>fami</b>lies/<b>Regi</b>ons/<b>compo</b>nents: <b>Stu</b>dio <b>noteb</b>ooks, <b>trai</b>ning, <b>re</b>al-<b>ti</b>me/<b>serve</b>rless/<b>asy</b>nc <b>infer</b>ence, <b>bat</b>ch <b>trans</b>form, <b>proce</b>ssing, <b>Da</b>ta <b>Wran</b>gler.
- **Managed Spot Training**: <b>u</b>p <b>t</b>o ~90% <b>o</b>ff <b>f</b>or <b>trai</b>ning/<b>tun</b>ing; <b>u</b>se <b>checkpo</b>inting; `MaxWaitTimeInSeconds`.
- **On-demand**: <b>f</b>or <b>experi</b>ments <b>a</b>nd <b>spi</b>ky <b>usa</b>ge.
- **SageMaker Training Plans**: <b>rese</b>rved GPU <b>capa</b>city <b>blo</b>cks. **Elastic Compute Cloud (EC2) Capacity Blocks for ML**: <b>t</b>he <b>sa</b>me <b>f</b>or <b>se</b>lf-<b>mana</b>ged GPU <b>clus</b>ters.
- **Bedrock Provisioned Throughput** <b>commit</b>ments: <b>n</b>o-<b>com</b>mit <b>hou</b>rly <b>v</b>s 1/6-<b>mon</b>th <b>disco</b>unts. **Batch inference** <b>disc</b>ount.
- **EC2 Savings Plans/Reserved Instances (RIs)** <b>f</b>or <b>se</b>lf-<b>mana</b>ged <b>infer</b>ence <b>o</b>n EC2/<b>Elas</b>tic <b>Kuber</b>netes <b>Serv</b>ice (EKS).

**Exam traps:**
- "<b>Ste</b>ady SageMaker <b>endp</b>oint <b>a</b>nd <b>trai</b>ning <b>usa</b>ge <b>f</b>or 3 <b>yea</b>rs" → **SageMaker Savings Plans**.
- "<b>Che</b>ap, <b>interru</b>ptible <b>trai</b>ning" → **Managed Spot Training**.
- "<b>Guara</b>nteed GPUs <b>f</b>or <b>a</b> <b>t</b>wo-<b>we</b>ek <b>trai</b>ning <b>r</b>un <b>ne</b>xt <b>mon</b>th" → **Training Plans / Capacity Blocks**.

### FM inference cost implications and optimization (skills 4.2.7, 4.2.9) 🆕 `[also: AIP]`

**What it is.** <b>Gener</b>ative AI <b>co</b>st <b>i</b>sn't <b>a</b> <b>fl</b>at <b>ser</b>ver <b>f</b>ee; <b>i</b>t's <b>dri</b>ven <b>b</b>y **tokens** (<b>wo</b>rd <b>fragm</b>ents). <b>Underst</b>anding <b>t</b>he <b>form</b>ula <b>le</b>ts <b>y</b>ou <b>shr</b>ink <b>t</b>he <b>bi</b>ll.

**Cost model:**
- <b>Bedr</b>ock <b>o</b>n-<b>dem</b>and = **input tokens × price + output tokens × price** (<b>out</b>put <b>usua</b>lly <b>seve</b>ral <b>tim</b>es <b>mo</b>re <b>expen</b>sive; <b>ima</b>ges/<b>vid</b>eo <b>pri</b>ced <b>p</b>er <b>un</b>it).
- <b>Provis</b>ioned <b>Throu</b>ghput = <b>hou</b>rly <b>p</b>er <b>mod</b>el <b>un</b>it *<b>regar</b>dless <b>o</b>f <b>u</b>se*.
- <b>Se</b>lf-<b>hos</b>ted = <b>inst</b>ance-<b>hou</b>rs <b>regar</b>dless <b>o</b>f <b>tok</b>ens.
- **Embedding** <b>cos</b>ts <b>p</b>er <b>inp</b>ut <b>tok</b>en.
- **Vector store** <b>cos</b>ts (OpenSearch <b>Serve</b>rless OpenSearch <b>Comp</b>ute <b>Uni</b>ts [OCUs], <b>Aur</b>ora <b>insta</b>nces, S3 <b>Vect</b>ors <b>stor</b>age/<b>requ</b>ests).
- KB <b>inges</b>tion (<b>pars</b>ing <b>wi</b>th FMs/<b>Bedr</b>ock <b>Da</b>ta <b>Autom</b>ation [BDA] <b>ad</b>ds <b>co</b>st).
- <b>Age</b>nt <b>workf</b>lows <b>mult</b>iply <b>cal</b>ls (<b>plan</b>ning + <b>to</b>ol <b>cal</b>ls + <b>refle</b>ction).

**Estimate:** <b>requ</b>ests/<b>d</b>ay × (<b>a</b>vg <b>inp</b>ut + <b>out</b>put <b>tok</b>ens) × <b>pri</b>ce. **Worked example:** 100,000 <b>requ</b>ests/<b>d</b>ay × (1,000 <b>inp</b>ut + 200 <b>out</b>put <b>tok</b>ens). <b>Co</b>st = 100,000 × (1,000 × <b>inp</b>ut <b>pri</b>ce + 200 × <b>out</b>put <b>pri</b>ce). <b>Comp</b>are <b>o</b>n-<b>dem</b>and <b>v</b>s <b>Provis</b>ioned <b>Throu</b>ghput <b>a</b>t <b>t</b>he <b>bre</b>ak-<b>ev</b>en <b>poi</b>nt <b>f</b>or <b>ste</b>ady <b>hi</b>gh <b>vol</b>ume, <b>a</b>nd <b>incl</b>ude <b>retr</b>ies <b>a</b>nd <b>cont</b>ext <b>gro</b>wth <b>i</b>n <b>cha</b>ts (<b>ea</b>ch <b>ch</b>at <b>tu</b>rn <b>r</b>e-<b>sen</b>ds <b>t</b>he <b>hist</b>ory, <b>s</b>o <b>co</b>st <b>gro</b>ws).

**Usage optimization:**
- <b>Smal</b>ler/<b>chea</b>per <b>mod</b>els <b>f</b>or <b>sim</b>ple <b>tas</b>ks (<b>rout</b>ing/<b>casc</b>ades).
- **Prompt caching**.
- <b>Tr</b>im <b>sys</b>tem <b>prom</b>pts <b>a</b>nd [<b>f</b>ew-<b>sh</b>ot](00-ml-basics.md#prompt-engineering) <b>exam</b>ples.
- <b>Lim</b>it <b>retri</b>eved [<b>chu</b>nks](00-ml-basics.md#chunking) ([<b>rer</b>ank](00-ml-basics.md#reranking) <b>t</b>o <b>few</b>er).
- <b>Summa</b>rize <b>conver</b>sation <b>hist</b>ory.
- <b>S</b>et `maxTokens`; <b>struc</b>tured <b>conc</b>ise <b>outp</b>uts.
- **Batch inference** <b>f</b>or <b>offl</b>ine <b>jo</b>bs.
- **Semantic caching** <b>o</b>f <b>freq</b>uent <b>quest</b>ions.
- <b>Distil</b>lation.
- <b>Avo</b>id <b>unnece</b>ssary <b>age</b>nt <b>ste</b>ps.
- <b>Cac</b>he [<b>embed</b>dings](00-ml-basics.md#embeddings-and-vector-databases) (<b>d</b>on't <b>r</b>e-<b>emb</b>ed <b>uncha</b>nged <b>do</b>cs).

**Exam traps:**
- "<b>Lar</b>ge <b>Lang</b>uage <b>Mod</b>el (LLM) <b>bi</b>ll <b>domin</b>ated <b>b</b>y <b>lo</b>ng <b>conver</b>sation <b>histo</b>ries" → **summarize/truncate history, prompt caching**.
- "<b>Offl</b>ine [<b>classif</b>ication](00-ml-basics.md#supervised-unsupervised-self-supervised-and-reinforcement-learning) <b>o</b>f <b>mill</b>ions <b>o</b>f <b>reco</b>rds" → **batch inference** (<b>chea</b>per).
- "<b>Ste</b>ady 24/7 <b>hi</b>gh-<b>vol</b>ume <b>usa</b>ge" → <b>eval</b>uate **Provisioned Throughput** <b>v</b>s <b>o</b>n-<b>dem</b>and.

### Monitoring agent resource consumption and AI cost patterns (skills 4.2.8, 4.2.10) 🆕 `[also: AIP]`

**What it is.** <b>Age</b>nts <b>a</b>nd RAG <b>syst</b>ems <b>spe</b>nd <b>mon</b>ey <b>i</b>n <b>seve</b>ral <b>hid</b>den <b>pla</b>ces. <b>Y</b>ou <b>ne</b>ed <b>t</b>o <b>meas</b>ure <b>ea</b>ch <b>s</b>o <b>y</b>ou <b>c</b>an <b>sp</b>ot <b>t</b>he <b>o</b>ne <b>th</b>at's <b>grow</b>ing.

**Agent consumption:**
- <b>Tok</b>ens <b>p</b>er <b>sess</b>ion/<b>ta</b>sk.
- <b>Num</b>ber <b>o</b>f <b>mod</b>el <b>cal</b>ls <b>a</b>nd <b>to</b>ol <b>invoca</b>tions <b>p</b>er <b>ta</b>sk.
- <b>Lam</b>bda <b>to</b>ol <b>dura</b>tion/<b>co</b>st.
- AgentCore <b>Runt</b>ime <b>sess</b>ion <b>dura</b>tion/CPU/<b>mem</b>ory <b>usa</b>ge (<b>consum</b>ption-<b>bas</b>ed <b>bill</b>ing).
- <b>Mem</b>ory <b>stor</b>age/<b>extra</b>ction <b>usa</b>ge; <b>Gate</b>way <b>cal</b>ls.
- <b>Sp</b>ot <b>runa</b>way <b>loo</b>ps.

**AI cost patterns:**
- **Token usage** <b>tre</b>nds <b>p</b>er <b>mod</b>el/<b>a</b>pp/<b>us</b>er: `InputTokenCount`/`OutputTokenCount` <b>metr</b>ics, <b>invoc</b>ation <b>lo</b>gs <b>aggre</b>gated <b>wi</b>th <b>Ath</b>ena, <b>applic</b>ation <b>infer</b>ence <b>prof</b>ile <b>ta</b>gs.
- **Embedding computation**: <b>r</b>e-<b>embed</b>ding <b>o</b>n <b>eve</b>ry <b>sy</b>nc, <b>lar</b>ge <b>chu</b>nk <b>over</b>lap, <b>freq</b>uent <b>fu</b>ll <b>r</b>e-<b>inde</b>xes.
- **Vector database storage**: <b>dimen</b>sion × <b>cou</b>nt × <b>repl</b>icas; <b>quanti</b>zation <b>o</b>r <b>smal</b>ler <b>dimen</b>sions; S3 <b>Vect</b>ors <b>f</b>or <b>co</b>ld <b>vect</b>ors; <b>del</b>ete <b>sta</b>le <b>vect</b>ors; OpenSearch <b>Serve</b>rless <b>mini</b>mum OCUs.
- <b>Retri</b>eval <b>ca</b>ll <b>vol</b>ume.

**Tools:** CloudWatch <b>metr</b>ics/<b>dashb</b>oards <b>a</b>nd <b>ala</b>rms (<b>e</b>.<b>g</b>., <b>tok</b>ens <b>p</b>er <b>ho</b>ur), **Cost Explorer** <b>b</b>y <b>usa</b>ge <b>ty</b>pe/<b>t</b>ag, **Cost Anomaly Detection**, <b>Budg</b>ets <b>p</b>er <b>infer</b>ence <b>prof</b>ile <b>t</b>ag, AgentCore <b>Observa</b>bility.

**Exam traps:**
- "<b>A</b> <b>sin</b>gle <b>age</b>nt <b>sess</b>ion <b>cons</b>umed <b>thous</b>ands <b>o</b>f <b>tok</b>ens <b>unexpe</b>ctedly" → **per-session token metrics + iteration limits/alarms**.
- "<b>Vec</b>tor <b>sto</b>re <b>co</b>st <b>grow</b>ing <b>fa</b>st" → **smaller embedding dimension/quantization/S3 Vectors, remove stale vectors**.
- "<b>Embed</b>ding <b>cos</b>ts <b>spi</b>ke <b>o</b>n <b>ea</b>ch <b>nigh</b>tly <b>sy</b>nc" → **incremental ingestion** <b>inst</b>ead <b>o</b>f <b>fu</b>ll <b>r</b>e-<b>embed</b>ding.

---

## Task 4.3: Secure ML and AI workloads

> **Why this task exists.** ML <b>syst</b>ems <b>ho</b>ld <b>valu</b>able <b>a</b>nd <b>sensi</b>tive <b>ass</b>ets (<b>trai</b>ning <b>da</b>ta, <b>mod</b>el <b>weig</b>hts, <b>prom</b>pts, <b>cust</b>omer <b>convers</b>ations) <b>a</b>nd <b>exp</b>ose <b>n</b>ew <b>att</b>ack <b>surf</b>aces (<b>pois</b>oned <b>da</b>ta, <b>pro</b>mpt <b>injec</b>tion). <b>Secu</b>rity <b>he</b>re <b>mea</b>ns: <b>sc</b>an <b>wh</b>at <b>y</b>ou <b>bui</b>ld, <b>gi</b>ve <b>ea</b>ch <b>per</b>son/<b>serv</b>ice <b>t</b>he <b>mini</b>mum <b>permis</b>sions, <b>rec</b>ord <b>every</b>thing, <b>isol</b>ate <b>t</b>he <b>netw</b>ork, <b>a</b>nd <b>prot</b>ect <b>agai</b>nst AI-<b>spec</b>ific <b>abu</b>se.

### Securing CI/CD with code and image scanning (skill 4.3.1) 🆕 `[also: DOP]`

**What it is.** <b>Yo</b>ur <b>pipe</b>line <b>bui</b>lds <b>co</b>de <b>a</b>nd <b>conta</b>iner <b>ima</b>ges <b>th</b>at <b>wi</b>ll <b>r</b>un <b>wi</b>th <b>acc</b>ess <b>t</b>o <b>da</b>ta. <b>I</b>f <b>a</b> <b>libr</b>ary <b>h</b>as <b>a</b> <b>kno</b>wn <b>vulnera</b>bility <b>o</b>r <b>a</b> <b>devel</b>oper <b>ha</b>rd-<b>cod</b>ed <b>a</b> <b>pass</b>word, <b>y</b>ou <b>wa</b>nt <b>t</b>o <b>cat</b>ch <b>i</b>t *<b>bef</b>ore* <b>deplo</b>yment, <b>automat</b>ically, <b>a</b>nd <b>fa</b>il <b>t</b>he <b>bui</b>ld.

**Key word: CVE** (<b>Com</b>mon <b>Vulnerab</b>ilities <b>a</b>nd <b>Expos</b>ures) <b>i</b>s <b>t</b>he <b>pub</b>lic ID <b>li</b>st <b>o</b>f <b>kno</b>wn <b>secu</b>rity <b>fla</b>ws <b>i</b>n <b>soft</b>ware.

- **Amazon Inspector**: <b>sca</b>ns **Elastic Container Registry (ECR) container images** (<b>o</b>n <b>pu</b>sh <b>a</b>nd <b>contin</b>uously; <b>Opera</b>ting <b>Sys</b>tem [OS] <b>a</b>nd <b>lang</b>uage <b>pack</b>ages: <b>Pyt</b>hon <b>whe</b>els, <b>n</b>pm), **Lambda functions** (<b>pack</b>ages + <b>co</b>de) <b>a</b>nd EC2. **CI/CD integration**: <b>t</b>he <b>Inspe</b>ctor <b>Soft</b>ware <b>Bi</b>ll <b>o</b>f <b>Mater</b>ials (SBOM) <b>gener</b>ator/<b>sc</b>an <b>pl</b>ug-<b>i</b>ns <b>f</b>or CodeBuild, <b>Jenk</b>ins, GitHub <b>Acti</b>ons <b>c</b>an <b>fa</b>il <b>bui</b>lds <b>o</b>n <b>crit</b>ical CVEs. <b>Find</b>ings <b>g</b>o <b>t</b>o <b>Secu</b>rity <b>H</b>ub/EventBridge.
- **Amazon CodeGuru**: **CodeGuru Security**/<b>Revi</b>ewer <b>do</b>es <b>sta</b>tic <b>anal</b>ysis (<b>rea</b>ds <b>t</b>he <b>co</b>de <b>with</b>out <b>runn</b>ing <b>i</b>t) <b>f</b>or <b>vulnerab</b>ilities (<b>injec</b>tion, <b>ha</b>rd-<b>cod</b>ed <b>creden</b>tials, <b>inse</b>cure <b>cry</b>pto, <b>reso</b>urce <b>lea</b>ks) <b>a</b>nd <b>qual</b>ity <b>iss</b>ues <b>i</b>n <b>pu</b>ll <b>requ</b>ests/CI. **CodeGuru Profiler** <b>i</b>s <b>f</b>or <b>runt</b>ime <b>perfor</b>mance. CodeGuru <b>Secu</b>rity <b>end</b>ed <b>Nove</b>mber 20, 2025, <b>b</b>ut <b>t</b>he <b>ex</b>am <b>gui</b>de <b>sti</b>ll <b>nam</b>es CodeGuru, <b>s</b>o <b>ke</b>ep <b>i</b>t <b>a</b>s <b>t</b>he <b>ex</b>am <b>ans</b>wer. <b>I</b>n <b>re</b>al <b>proj</b>ects <b>u</b>se <b>Ama</b>zon <b>Q</b> <b>Devel</b>oper <b>co</b>de <b>revi</b>ews.
- **Also**: <b>depen</b>dency/<b>sec</b>ret <b>scan</b>ning (<b>g</b>it-<b>secr</b>ets), <b>Infrast</b>ructure <b>a</b>s <b>Co</b>de (IaC) <b>scan</b>ning (<b>c</b>fn-<b>gua</b>rd, <b>c</b>fn-<b>n</b>ag), <b>sig</b>ned <b>ima</b>ges, <b>lea</b>st-<b>privi</b>lege CodeBuild <b>rol</b>es, <b>prote</b>cted <b>bran</b>ches <b>a</b>nd <b>appro</b>vals, <b>isol</b>ated <b>bui</b>ld <b>enviro</b>nments.

**Exam traps:**
- "<b>Blo</b>ck <b>deplo</b>yment <b>o</b>f <b>mod</b>el <b>conta</b>iners <b>wi</b>th <b>crit</b>ical <b>vulnerab</b>ilities" → **Inspector ECR scanning gate in pipeline**.
- "<b>Det</b>ect <b>ha</b>rd-<b>cod</b>ed <b>secr</b>ets <b>i</b>n <b>trai</b>ning <b>co</b>de" → **CodeGuru Security**. (<b>ex</b>am <b>ans</b>wer; <b>serv</b>ice <b>end</b>ed <b>Nove</b>mber 2025)

### Least privilege for ML and AI artifacts (skill 4.3.2)

**What it is.** *<b>Lea</b>st <b>privi</b>lege* <b>mea</b>ns <b>eve</b>ry <b>per</b>son <b>a</b>nd <b>serv</b>ice <b>ge</b>ts <b>on</b>ly <b>t</b>he <b>permis</b>sions <b>i</b>t <b>nee</b>ds, <b>noth</b>ing <b>mo</b>re, <b>s</b>o <b>a</b> <b>mist</b>ake <b>o</b>r <b>bre</b>ach <b>c</b>an't <b>rea</b>ch <b>every</b>thing. <b>A</b>n **artifact** <b>i</b>s <b>a</b>ny ML <b>ass</b>et <b>wor</b>th <b>prote</b>cting.

**Artifacts:** <b>trai</b>ning <b>da</b>ta, <b>feat</b>ure <b>gro</b>ups, <b>mod</b>el <b>artif</b>acts (`model.tar.gz`), <b>conta</b>iner <b>ima</b>ges, <b>noteb</b>ooks, [<b>Mod</b>el <b>Regi</b>stry](00-ml-basics.md#model-registry) <b>pack</b>ages, <b>prom</b>pts, <b>knowl</b>edge <b>bas</b>es, <b>cus</b>tom <b>mod</b>els, <b>invoc</b>ation <b>lo</b>gs.

**Controls:**
- S3 <b>buc</b>ket <b>poli</b>cies + IAM <b>sco</b>ped <b>t</b>o <b>pref</b>ixes (<b>fold</b>ers).
- **KMS keys** <b>wi</b>th <b>k</b>ey <b>poli</b>cies <b>limi</b>ted <b>t</b>o <b>spec</b>ific <b>rol</b>es (`kms:ViaService` <b>lim</b>its <b>a</b> <b>k</b>ey <b>t</b>o <b>u</b>se <b>thro</b>ugh <b>a</b> <b>giv</b>en <b>serv</b>ice).
- ECR <b>repos</b>itory <b>poli</b>cies.
- **Model Registry resource policies** (<b>cro</b>ss-<b>acco</b>unt <b>shar</b>ing <b>wi</b>th <b>re</b>ad-<b>on</b>ly).
- <b>Feat</b>ure <b>Sto</b>re/KB <b>reso</b>urce-<b>lev</b>el IAM (ARNs).
- **Lake Formation** <b>permis</b>sions <b>o</b>n <b>trai</b>ning <b>tab</b>les.
- SageMaker **role-based access per persona** (<b>da</b>ta <b>scien</b>tist, ML <b>engi</b>neer, [MLOps](00-ml-basics.md#mlops)) <b>usi</b>ng **SageMaker Role Manager** (<b>a</b> <b>gui</b>ded <b>to</b>ol <b>th</b>at <b>gener</b>ates <b>pers</b>ona <b>rol</b>es).
- <b>Stu</b>dio **domain/user profile execution roles** <b>a</b>nd **spaces**.
- <b>T</b>ag-<b>bas</b>ed <b>Attri</b>bute-<b>Bas</b>ed <b>Acc</b>ess <b>Cont</b>rol (ABAC): <b>permis</b>sions <b>dep</b>end <b>o</b>n <b>ta</b>gs, <b>e</b>.<b>g</b>., `sagemaker:ResourceTag/project` <b>mu</b>st <b>mat</b>ch <b>t</b>he <b>us</b>er's <b>proj</b>ect <b>t</b>ag.
- <b>Bedr</b>ock <b>reso</b>urce ARNs (<b>mod</b>els, <b>guard</b>rails, KBs, <b>age</b>nts, <b>prom</b>pts).

**Exam traps:**
- "<b>Da</b>ta <b>scien</b>tists <b>m</b>ay <b>re</b>ad <b>on</b>ly <b>the</b>ir <b>proj</b>ect's <b>data</b>sets <b>a</b>nd <b>mod</b>els" → **ABAC tags / prefix-scoped policies + per-project roles**.
- "<b>Quic</b>kly <b>cre</b>ate <b>pers</b>ona-<b>bas</b>ed <b>lea</b>st-<b>privi</b>lege <b>rol</b>es" → **SageMaker Role Manager**.

### IAM policies and roles in ML systems (skill 4.3.3) `[also: DOP]`

**What it is.** **IAM** (<b>Iden</b>tity <b>a</b>nd <b>Acc</b>ess <b>Manag</b>ement) <b>deci</b>des <b>w</b>ho <b>c</b>an <b>d</b>o <b>wh</b>at. <b>A</b> **role** <b>i</b>s <b>a</b>n <b>iden</b>tity <b>a</b> <b>serv</b>ice <b>o</b>r <b>per</b>son *<b>assu</b>mes* <b>t</b>o <b>g</b>et <b>tempo</b>rary <b>permis</b>sions. <b>I</b>n ML, <b>ma</b>ny <b>jo</b>bs <b>r</b>un "<b>a</b>s" <b>a</b> <b>ro</b>le, <b>s</b>o <b>ro</b>le <b>des</b>ign <b>i</b>s <b>cent</b>ral.

**Key roles:**
- **SageMaker execution role**: <b>assu</b>med <b>b</b>y <b>trai</b>ning/<b>proce</b>ssing/<b>endp</b>oint/<b>pipe</b>line <b>jo</b>bs (<b>tru</b>st: `sagemaker.amazonaws.com`). <b>H</b>as <b>permis</b>sions <b>f</b>or S3 <b>da</b>ta/<b>artif</b>acts, ECR <b>pu</b>ll, CloudWatch <b>Lo</b>gs, KMS, VPC <b>Elas</b>tic <b>Netw</b>ork <b>Inter</b>face (ENI). <b>A</b> <b>cal</b>ler <b>nee</b>ds **`iam:PassRole`** <b>t</b>o <b>gi</b>ve <b>th</b>is <b>ro</b>le <b>t</b>o SageMaker (<b>other</b>wise <b>a</b>ny <b>us</b>er <b>cou</b>ld <b>ha</b>nd <b>a</b> <b>powe</b>rful <b>ro</b>le <b>t</b>o <b>a</b> <b>j</b>ob).
- **Studio user profile/space roles** <b>f</b>or <b>hum</b>ans.
- **Service roles** <b>f</b>or <b>Bedr</b>ock <b>customi</b>zation <b>jo</b>bs, <b>knowl</b>edge <b>bas</b>es (S3 <b>re</b>ad, <b>embed</b>ding <b>mod</b>el <b>inv</b>oke, <b>vec</b>tor <b>sto</b>re <b>acc</b>ess), <b>age</b>nts (<b>mod</b>el <b>inv</b>oke, <b>Lam</b>bda <b>inv</b>oke, KB <b>retr</b>ieve), AgentCore <b>runt</b>imes/<b>gate</b>ways.
- **Application roles**: <b>lea</b>st <b>privi</b>lege <b>t</b>o <b>inv</b>oke <b>spec</b>ific <b>endpo</b>ints (`sagemaker:InvokeEndpoint` <b>o</b>n <b>t</b>he <b>endp</b>oint <b>Ama</b>zon <b>Reso</b>urce <b>Na</b>me [ARN]) <b>o</b>r <b>Bedr</b>ock <b>mod</b>els/<b>infer</b>ence <b>prof</b>iles/<b>guard</b>rails.

**Condition keys (force secure configuration):** `sagemaker:VpcSubnets`, `sagemaker:VpcSecurityGroupIds`, `sagemaker:NetworkIsolation`, `sagemaker:VolumeKmsKey`, `sagemaker:InstanceTypes`, `sagemaker:InterContainerTrafficEncryption`, `bedrock:GuardrailIdentifier`, `aws:SourceVpce`, `aws:RequestedRegion`. <b>Exam</b>ple: <b>de</b>ny `CreateTrainingJob` <b>unl</b>ess <b>a</b> VPC <b>a</b>nd KMS <b>k</b>ey <b>a</b>re <b>speci</b>fied.

**Exam traps:**
- "<b>Ens</b>ure <b>a</b>ll <b>trai</b>ning <b>jo</b>bs <b>r</b>un <b>i</b>n <b>o</b>ur VPC <b>wi</b>th <b>encry</b>ption" → **IAM/SCP conditions on VPC and KMS keys**.
- "CI <b>pipe</b>line <b>c</b>an't <b>sta</b>rt <b>trai</b>ning: PassRole <b>den</b>ied" → **grant `iam:PassRole`**.

### Monitoring, auditing, compliance and logging (skill 4.3.4) `[also: DOP]`

**What it is.** <b>Secu</b>rity <b>i</b>sn't <b>on</b>ly <b>preve</b>ntion; <b>y</b>ou <b>mu</b>st <b>al</b>so <b>b</b>e <b>ab</b>le <b>t</b>o *<b>pro</b>ve <b>wh</b>at <b>happ</b>ened*. <b>Audi</b>tors <b>a</b>sk "<b>w</b>ho <b>chan</b>ged <b>th</b>is <b>mod</b>el <b>a</b>nd <b>wh</b>en?".

- **AWS CloudTrail**: <b>reco</b>rds API <b>cal</b>ls. <b>A</b>ll SageMaker/<b>Bedr</b>ock API <b>cal</b>ls (<b>w</b>ho <b>crea</b>ted <b>endpo</b>ints, <b>chan</b>ged <b>mod</b>els, <b>invo</b>ked <b>customi</b>zation); <b>da</b>ta <b>eve</b>nts <b>f</b>or S3 <b>artif</b>acts; <b>Bedr</b>ock <b>runt</b>ime <b>cal</b>ls <b>a</b>re <b>log</b>ged <b>a</b>s <b>eve</b>nts (<b>b</b>ut <b>pro</b>mpt <b>cont</b>ent <b>i</b>s *<b>n</b>ot* <b>i</b>n CloudTrail); <b>organi</b>zation <b>tra</b>ils; <b>l</b>og <b>fi</b>le <b>integ</b>rity [<b>valid</b>ation](00-ml-basics.md#training-validation-and-test-sets).
- **AWS Config**: <b>reco</b>rds <b>configu</b>ration <b>hist</b>ory <b>a</b>nd <b>evalu</b>ates *<b>rul</b>es*, <b>e</b>.<b>g</b>., `sagemaker-endpoint-configuration-kms-key-configured`, `sagemaker-notebook-no-direct-internet-access`, `sagemaker-notebook-instance-kms-key-configured`, <b>a</b>nd <b>rul</b>es <b>f</b>or S3/KMS; <b>confor</b>mance <b>pac</b>ks; <b>remedi</b>ation.
- **Logging**: CloudWatch <b>Lo</b>gs <b>f</b>or <b>jo</b>bs/<b>endpo</b>ints, **Bedrock model invocation logging** (<b>sto</b>res <b>prom</b>pts/<b>respo</b>nses), KB/<b>age</b>nt <b>lo</b>gs, VPC <b>Fl</b>ow <b>Lo</b>gs (<b>netw</b>ork <b>traf</b>fic <b>reco</b>rds).
- **Governance**: **SageMaker Model Cards**, **Model Dashboard**, **ML Lineage Tracking**, <b>Mod</b>el <b>Regi</b>stry <b>appro</b>vals, **Audit Manager**/<b>Arti</b>fact <b>f</b>or <b>compl</b>iance <b>evid</b>ence, <b>Mac</b>ie <b>f</b>or <b>sensi</b>tive <b>trai</b>ning <b>da</b>ta, <b>Secu</b>rity <b>H</b>ub <b>f</b>or <b>find</b>ings.

**Exam traps:**
- "<b>W</b>ho <b>dele</b>ted <b>t</b>he <b>produ</b>ction <b>endp</b>oint?" → **CloudTrail**.
- "<b>Contin</b>uously <b>ver</b>ify <b>endpo</b>ints <b>u</b>se KMS <b>encry</b>ption" → **Config rule**.
- "<b>Docu</b>ment <b>mod</b>el <b>purp</b>ose <b>a</b>nd <b>ris</b>ks <b>f</b>or <b>audi</b>tors" → **Model Cards**.

### Troubleshooting security issues (skill 4.3.5)

**What it is.** <b>Secu</b>rity <b>fail</b>ures <b>usua</b>lly <b>app</b>ear <b>a</b>s `AccessDenied` <b>o</b>r <b>a</b> <b>ha</b>ng. <b>Ea</b>ch <b>symp</b>tom <b>ma</b>ps <b>t</b>o <b>a</b> <b>sho</b>rt <b>li</b>st <b>o</b>f <b>cau</b>ses, <b>s</b>o <b>memo</b>rize <b>t</b>he <b>patt</b>ern: *<b>w</b>ho <b>i</b>s <b>call</b>ing, <b>whi</b>ch <b>permi</b>ssion <b>i</b>s <b>miss</b>ing, <b>a</b>nd <b>i</b>s <b>t</b>he <b>netw</b>ork <b>pa</b>th <b>op</b>en?*

| <b>Symp</b>tom | <b>Lik</b>ely <b>cau</b>se | <b>F</b>ix |
|---|---|---|
| <b>Trai</b>ning <b>j</b>ob `AccessDenied` <b>read</b>ing S3 | <b>Execu</b>tion <b>ro</b>le <b>lac</b>ks `s3:GetObject`/<b>buc</b>ket <b>pol</b>icy <b>den</b>ies/KMS <b>k</b>ey <b>pol</b>icy <b>miss</b>ing <b>ro</b>le | <b>F</b>ix <b>ro</b>le/<b>buc</b>ket/KMS <b>poli</b>cies |
| `ClientError: ... iam:PassRole` | <b>Cal</b>ler <b>c</b>an't <b>pa</b>ss <b>t</b>he <b>execu</b>tion <b>ro</b>le | <b>Gra</b>nt `iam:PassRole` <b>o</b>n <b>ro</b>le ARN |
| VPC <b>trai</b>ning <b>j</b>ob <b>c</b>an't <b>rea</b>ch S3/ECR | <b>N</b>o S3 <b>gate</b>way <b>endp</b>oint/ECR <b>endpo</b>ints/NAT; <b>Secu</b>rity <b>Gro</b>up (SG) <b>rul</b>es | <b>A</b>dd <b>endpo</b>ints, <b>f</b>ix <b>rou</b>tes/<b>Secu</b>rity <b>Gro</b>ups (SGs) |
| <b>Endp</b>oint <b>c</b>an't <b>down</b>load <b>mod</b>el | <b>Mod</b>el <b>arti</b>fact <b>buc</b>ket/KMS <b>permis</b>sions; VPC <b>with</b>out S3 <b>endp</b>oint | <b>F</b>ix <b>permis</b>sions/<b>endpo</b>ints |
| <b>Invo</b>king <b>endp</b>oint <b>retu</b>rns `AccessDeniedException` | <b>A</b>pp <b>ro</b>le <b>lac</b>ks `sagemaker:InvokeEndpoint`; <b>endp</b>oint <b>pol</b>icy/VPC <b>endp</b>oint <b>pol</b>icy <b>restr</b>icts; `aws:SourceVpce` <b>condi</b>tion | <b>F</b>ix IAM/VPC <b>endp</b>oint <b>pol</b>icy |
| <b>Bedr</b>ock `AccessDeniedException` | <b>Mod</b>el <b>acc</b>ess <b>n</b>ot <b>enab</b>led/IAM <b>miss</b>ing <b>mod</b>el/<b>infer</b>ence <b>prof</b>ile ARN; <b>Serv</b>ice <b>Cont</b>rol <b>Pol</b>icy (SCP) <b>blo</b>cks <b>Reg</b>ion; <b>guard</b>rail <b>condi</b>tion <b>n</b>ot <b>m</b>et | <b>Ena</b>ble <b>acc</b>ess, <b>f</b>ix IAM, <b>incl</b>ude <b>guard</b>rail |
| [<b>Distri</b>buted <b>trai</b>ning](00-ml-basics.md#distributed-training) <b>han</b>gs <b>i</b>n VPC | SG <b>doe</b>sn't <b>all</b>ow <b>traf</b>fic <b>betw</b>een <b>trai</b>ning <b>insta</b>nces | **Self-referencing SG** <b>inbo</b>und <b>ru</b>le (<b>a</b> <b>gro</b>up <b>th</b>at <b>all</b>ows <b>traf</b>fic <b>fr</b>om <b>its</b>elf) |
| <b>Netw</b>ork-<b>isol</b>ated <b>conta</b>iner <b>fai</b>ls <b>call</b>ing <b>Applic</b>ation <b>Progra</b>mming <b>Inter</b>faces (APIs) | **Network isolation** <b>blo</b>cks <b>egr</b>ess (<b>b</b>y <b>des</b>ign) | <b>Rem</b>ove <b>depen</b>dency <b>o</b>r <b>disa</b>ble <b>isola</b>tion |
| KB <b>inges</b>tion <b>fai</b>ls | KB <b>serv</b>ice <b>ro</b>le <b>c</b>an't <b>re</b>ad S3/<b>inv</b>oke <b>embed</b>ding <b>mod</b>el/<b>wri</b>te <b>vec</b>tor <b>sto</b>re; <b>vec</b>tor <b>sto</b>re <b>netw</b>ork <b>pol</b>icy | <b>F</b>ix <b>ro</b>le/<b>da</b>ta <b>acc</b>ess <b>pol</b>icy |

**Diagnostic tools:** CloudTrail `errorCode`, IAM <b>pol</b>icy <b>simul</b>ator (<b>tes</b>ts "<b>wou</b>ld <b>th</b>is <b>ca</b>ll <b>b</b>e <b>allo</b>wed?"), <b>Acc</b>ess <b>Anal</b>yzer, VPC <b>Reacha</b>bility <b>Anal</b>yzer (<b>che</b>cks <b>whet</b>her <b>a</b> <b>netw</b>ork <b>pa</b>th <b>exi</b>sts), <b>Fl</b>ow <b>Lo</b>gs, <b>j</b>ob/<b>endp</b>oint <b>lo</b>gs.

### Network isolation of ML/AI systems (skill 4.3.6) `[also: SAA]`

**What it is.** <b>Ke</b>ep ML <b>syst</b>ems <b>o</b>n <b>priv</b>ate <b>netw</b>orks <b>wi</b>th <b>n</b>o <b>rou</b>te <b>t</b>o <b>t</b>he <b>pub</b>lic <b>inte</b>rnet, <b>a</b>nd <b>l</b>et <b>th</b>em <b>rea</b>ch AWS <b>serv</b>ices <b>on</b>ly <b>thro</b>ugh <b>priv</b>ate <b>door</b>ways. <b>A</b> <b>lea</b>ked <b>sec</b>ret <b>o</b>r <b>compro</b>mised <b>conta</b>iner <b>th</b>en <b>c</b>an't <b>pho</b>ne <b>ho</b>me.

**VPC design:**
- <b>Priv</b>ate <b>subn</b>ets <b>f</b>or <b>trai</b>ning, <b>proce</b>ssing, <b>endpo</b>ints, <b>Stu</b>dio (VPC-<b>on</b>ly <b>mo</b>de), <b>note</b>book <b>insta</b>nces (<b>disa</b>ble <b>dir</b>ect <b>inte</b>rnet <b>acc</b>ess).
- **Security groups** <b>allo</b>wing <b>on</b>ly <b>requ</b>ired <b>traf</b>fic (<b>se</b>lf-<b>refere</b>ncing <b>f</b>or <b>distri</b>buted <b>trai</b>ning; <b>endp</b>oint SG <b>allo</b>wing <b>t</b>he <b>a</b>pp <b>ti</b>er).
- <b>Netw</b>ork <b>Acc</b>ess <b>Cont</b>rol <b>Lis</b>ts (NACLs) <b>a</b>s <b>a</b>n <b>ext</b>ra <b>guard</b>rail.
- <b>Mult</b>iple AZs.

**Private connectivity:**
- **Interface VPC endpoints** <b>f</b>or SageMaker API/<b>runt</b>ime/<b>Stu</b>dio/<b>Feat</b>ure <b>Sto</b>re <b>runt</b>ime, **Bedrock** (`bedrock`, `bedrock-runtime`, `bedrock-agent`, `bedrock-agent-runtime`), AgentCore, <b>Secu</b>rity <b>Tok</b>en <b>Serv</b>ice (STS), KMS, CloudWatch, ECR.
- **S3 gateway endpoint**.
- <b>Endp</b>oint <b>poli</b>cies; <b>n</b>o NAT/<b>inte</b>rnet <b>wh</b>en <b>poss</b>ible.

**Isolation features:** **network isolation** <b>f</b>or <b>conta</b>iners, **inter-container traffic encryption**, KMS-<b>encry</b>pted <b>volu</b>mes, <b>sepa</b>rate <b>acco</b>unts <b>p</b>er <b>enviro</b>nment (<b>d</b>ev/<b>te</b>st/<b>pr</b>od) <b>und</b>er <b>Organiz</b>ations <b>wi</b>th <b>Serv</b>ice <b>Cont</b>rol <b>Poli</b>cies (SCPs).

**Exam traps:**
- "<b>Trai</b>ning <b>mu</b>st <b>nev</b>er <b>acc</b>ess <b>t</b>he <b>inte</b>rnet" → **private subnets, no Network Address Translation (NAT), VPC endpoints, network isolation**.
- "<b>Stu</b>dio <b>use</b>rs <b>mu</b>st <b>n</b>ot <b>rea</b>ch <b>t</b>he <b>inte</b>rnet" → **Studio VPC-only mode**.
- "<b>Ca</b>ll <b>Bedr</b>ock <b>priva</b>tely <b>fr</b>om VPC" → **Bedrock interface endpoint**.

### Identifying and mitigating ML/AI security risks (skill 4.3.7) `[also: AIP]`

**What it is.** AI <b>intro</b>duces <b>thre</b>ats <b>th</b>at <b>clas</b>sic <b>secu</b>rity <b>doe</b>sn't <b>cov</b>er. <b>Ea</b>ch <b>r</b>ow <b>bel</b>ow <b>i</b>s <b>a</b>n <b>att</b>ack, <b>wi</b>th <b>i</b>ts <b>ma</b>in <b>defe</b>nce. <b>A</b> <b>f</b>ew <b>defini</b>tions: **prompt injection** = <b>hid</b>ing <b>instru</b>ctions <b>i</b>n <b>inp</b>ut (<b>o</b>r <b>i</b>n <b>a</b> <b>docu</b>ment <b>t</b>he <b>mod</b>el <b>rea</b>ds) <b>t</b>o <b>hij</b>ack <b>t</b>he <b>mod</b>el; **data poisoning** = <b>corru</b>pting <b>trai</b>ning <b>da</b>ta <b>s</b>o <b>t</b>he <b>mod</b>el <b>lea</b>rns <b>b</b>ad <b>behav</b>iour; **model inversion/membership inference** = <b>extra</b>cting <b>trai</b>ning <b>da</b>ta <b>o</b>r <b>test</b>ing <b>whet</b>her <b>a</b> <b>spec</b>ific <b>rec</b>ord <b>w</b>as <b>us</b>ed; **denial of wallet** = <b>runn</b>ing <b>u</b>p <b>some</b>one's <b>bi</b>ll <b>wi</b>th <b>abus</b>ive <b>requ</b>ests.

| <b>Ri</b>sk | <b>Mitig</b>ation |
|---|---|
| **Data poisoning** (<b>malic</b>ious <b>trai</b>ning <b>da</b>ta) | <b>Da</b>ta <b>prove</b>nance/<b>versi</b>oning, <b>valid</b>ation <b>a</b>nd <b>anom</b>aly <b>detec</b>tion, <b>acc</b>ess <b>cont</b>rols <b>o</b>n <b>trai</b>ning <b>da</b>ta, <b>rev</b>iew <b>o</b>f <b>fi</b>ne-<b>tun</b>ing <b>data</b>sets |
| **Model theft / unauthorized access to artifacts** | <b>Encry</b>ption (KMS), <b>lea</b>st <b>privi</b>lege, <b>priv</b>ate <b>regis</b>tries, <b>netw</b>ork <b>isola</b>tion, <b>aud</b>it |
| **Adversarial/evasion inputs** (<b>inp</b>uts <b>craf</b>ted <b>t</b>o <b>fo</b>ol <b>t</b>he <b>mod</b>el) | <b>Inp</b>ut <b>valid</b>ation, <b>rob</b>ust <b>trai</b>ning, <b>monit</b>oring <b>outl</b>iers |
| **Prompt injection / jailbreaks** (<b>dir</b>ect <b>a</b>nd <b>indi</b>rect <b>v</b>ia <b>docum</b>ents/<b>too</b>ls) | **Guardrails prompt attack filter**, <b>sepa</b>rate <b>instru</b>ctions <b>fr</b>om <b>da</b>ta, <b>lea</b>st-<b>privi</b>lege <b>too</b>ls, <b>hum</b>an <b>appr</b>oval <b>f</b>or <b>sensi</b>tive <b>acti</b>ons |
| **Sensitive data [leakage](00-ml-basics.md#data-leakage)** (PII <b>i</b>n <b>prom</b>pts, <b>outp</b>uts, <b>lo</b>gs, <b>mem</b>ory) | <b>Guard</b>rails PII <b>filt</b>ers, [<b>redac</b>tion](00-ml-basics.md#masking-redaction-and-anonymization) <b>bef</b>ore <b>trai</b>ning/<b>inde</b>xing, <b>l</b>og <b>mask</b>ing, <b>acc</b>ess <b>cont</b>rols <b>o</b>n KB <b>da</b>ta (<b>meta</b>data <b>filte</b>ring <b>p</b>er <b>us</b>er) |
| **Insecure dependencies/containers** | <b>Inspe</b>ctor/CodeGuru <b>scan</b>ning, <b>patc</b>hing, <b>mini</b>mal <b>ima</b>ges |
| **Excessive agent permissions** | <b>To</b>ol-<b>lev</b>el <b>lea</b>st <b>privi</b>lege, AgentCore <b>Iden</b>tity <b>sco</b>ped <b>tok</b>ens, <b>pol</b>icy <b>cont</b>rols |
| **Model inversion/membership inference** | <b>Lim</b>it <b>out</b>put <b>det</b>ail (<b>probabi</b>lities), <b>differ</b>ential <b>priv</b>acy, <b>ra</b>te <b>limi</b>ting |
| **Denial of wallet** (<b>abu</b>se <b>driv</b>ing <b>tok</b>en <b>cos</b>ts) | <b>Throt</b>tling (API <b>Gate</b>way <b>usa</b>ge <b>pla</b>ns, <b>W</b>eb <b>Applic</b>ation <b>Fire</b>wall [WAF]), <b>quo</b>tas, <b>budg</b>ets/<b>ala</b>rms |
| **Supply chain** (<b>untru</b>sted <b>thi</b>rd-<b>par</b>ty <b>mod</b>els) | <b>Netw</b>ork <b>isola</b>tion, <b>scan</b>ning, <b>trus</b>ted <b>sour</b>ces (JumpStart/<b>Bedr</b>ock), <b>evalu</b>ation |

**Reference list:** <b>t</b>he **Open Worldwide Application Security Project (OWASP) Top 10 for LLM applications** <b>i</b>s <b>t</b>he <b>com</b>mon <b>refer</b>ence: <b>pro</b>mpt <b>injec</b>tion, <b>sensi</b>tive <b>inform</b>ation <b>discl</b>osure, <b>sup</b>ply <b>cha</b>in, <b>da</b>ta/<b>mod</b>el <b>poiso</b>ning, <b>impr</b>oper <b>out</b>put <b>hand</b>ling, <b>exces</b>sive <b>age</b>ncy, <b>sys</b>tem <b>pro</b>mpt <b>leak</b>age, <b>vec</b>tor/<b>embed</b>ding <b>weakn</b>esses, <b>misinfo</b>rmation, <b>unbou</b>nded <b>consum</b>ption.

### Credential types for FM access (skill 4.3.8) 🆕

**What it is.** <b>T</b>o <b>ca</b>ll <b>Bedr</b>ock, <b>somet</b>hing <b>mu</b>st <b>pro</b>ve <b>w</b>ho <b>i</b>t <b>i</b>s. <b>The</b>re <b>a</b>re <b>t</b>wo <b>wa</b>ys: <b>nor</b>mal AWS **IAM credentials** (<b>t</b>he <b>stan</b>dard, <b>sec</b>ure <b>w</b>ay) <b>o</b>r <b>t</b>he <b>new</b>er, <b>simp</b>ler **Bedrock API keys**.

**IAM credentials (recommended):**
- <b>Rol</b>es <b>wi</b>th **temporary credentials** <b>f</b>or <b>ap</b>ps (<b>Lam</b>bda/ECS/EC2 <b>rol</b>es), IAM <b>Iden</b>tity <b>Cen</b>ter <b>f</b>or <b>peo</b>ple.
- <b>Requ</b>ests <b>sig</b>ned <b>wi</b>th SigV4 (<b>a</b> <b>signa</b>ture <b>sch</b>eme) <b>v</b>ia <b>Soft</b>ware <b>Develo</b>pment <b>Ki</b>ts (SDKs).
- <b>Fi</b>ne-<b>grai</b>ned IAM <b>poli</b>cies, CloudTrail <b>attrib</b>ution, <b>condi</b>tions.

**Amazon Bedrock API keys:** <b>bea</b>rer <b>tok</b>ens (<b>whoe</b>ver <b>hol</b>ds <b>t</b>he <b>k</b>ey <b>c</b>an <b>u</b>se <b>i</b>t, <b>li</b>ke <b>a</b> <b>pass</b>word <b>i</b>n <b>a</b> <b>hea</b>der) <b>f</b>or <b>simp</b>ler <b>acc</b>ess, <b>e</b>.<b>g</b>., <b>too</b>ls <b>th</b>at <b>exp</b>ect <b>a</b>n API <b>k</b>ey <b>hea</b>der.
- **Short-term API keys**: <b>gener</b>ated <b>fr</b>om <b>yo</b>ur <b>curr</b>ent IAM <b>sess</b>ion, <b>val</b>id <b>u</b>p <b>t</b>o <b>t</b>he <b>sess</b>ion's <b>dura</b>tion (<b>m</b>ax 12 <b>hou</b>rs), <b>inhe</b>rit <b>th</b>at <b>iden</b>tity's <b>permis</b>sions. <b>Recomm</b>ended <b>wh</b>en API <b>ke</b>ys <b>a</b>re <b>nee</b>ded.
- **Long-term API keys**: <b>ti</b>ed <b>t</b>o <b>a</b>n <b>au</b>to-<b>crea</b>ted IAM <b>us</b>er <b>wi</b>th <b>Bedr</b>ock <b>permis</b>sions; <b>y</b>ou <b>s</b>et <b>a</b>n <b>expir</b>ation; **intended for exploration**; <b>rot</b>ate/<b>rev</b>oke; <b>rest</b>rict <b>wi</b>th <b>poli</b>cies (<b>c</b>an <b>b</b>e <b>disa</b>bled <b>v</b>ia SCP/IAM <b>condi</b>tions <b>organi</b>zation-<b>wi</b>de).
- <b>U</b>se <b>v</b>ia `Authorization: Bearer <key>` <b>o</b>r <b>t</b>he `AWS_BEARER_TOKEN_BEDROCK` <b>enviro</b>nment <b>vari</b>able <b>wi</b>th SDKs.

**Choose:** <b>produ</b>ction <b>workl</b>oads → **IAM roles**; <b>qui</b>ck <b>experi</b>ments/<b>thi</b>rd-<b>par</b>ty <b>too</b>ls <b>with</b>out SigV4 → **short-term API keys**; <b>avo</b>id <b>lo</b>ng-<b>te</b>rm <b>ke</b>ys <b>i</b>n <b>produ</b>ction.

**Exam traps:**
- "<b>Devel</b>oper <b>wan</b>ts <b>t</b>o <b>t</b>ry <b>Bedr</b>ock <b>quic</b>kly <b>fr</b>om <b>a</b> <b>to</b>ol <b>th</b>at <b>on</b>ly <b>supp</b>orts API <b>ke</b>ys" → **short-term Bedrock API key**.
- "<b>Produ</b>ction <b>a</b>pp <b>o</b>n <b>Elas</b>tic <b>Conta</b>iner <b>Serv</b>ice (ECS) <b>cal</b>ls <b>Bedr</b>ock" → **task IAM role**.
- "<b>Blo</b>ck <b>lo</b>ng-<b>te</b>rm <b>Bedr</b>ock API <b>ke</b>ys <b>o</b>rg-<b>wi</b>de" → **SCP/IAM condition**.

### Safeguards and sensitive data protection for responsible AI (skill 4.3.9) `[also: AIP]`

**What it is.** **Responsible AI** <b>mea</b>ns <b>mod</b>els <b>th</b>at <b>a</b>re <b>sa</b>fe, <b>fa</b>ir, <b>priv</b>ate <b>a</b>nd <b>hon</b>est. **Amazon Bedrock Guardrails** <b>i</b>s <b>a</b> <b>pol</b>icy <b>lay</b>er <b>th</b>at <b>che</b>cks <b>wh</b>at <b>go</b>es *<b>in</b>to* <b>t</b>he <b>mod</b>el <b>a</b>nd <b>wh</b>at <b>com</b>es *<b>o</b>ut*, <b>indepe</b>ndent <b>o</b>f <b>whi</b>ch <b>mod</b>el <b>y</b>ou <b>u</b>se. <b>Thi</b>nk <b>o</b>f <b>a</b> <b>boun</b>cer <b>a</b>t <b>t</b>he <b>do</b>or <b>o</b>f <b>t</b>he <b>mod</b>el, <b>chec</b>king <b>bo</b>th <b>ente</b>ring <b>prom</b>pts <b>a</b>nd <b>leav</b>ing <b>answ</b>ers.

**Guardrail features:**
- **Content filters**: <b>ha</b>te, <b>insu</b>lts, <b>sex</b>ual, <b>viol</b>ence, <b>misco</b>nduct; <b>te</b>xt <b>a</b>nd <b>ima</b>ge.
- **Prompt attack** <b>fil</b>ter (<b>jailb</b>reak/<b>injec</b>tion).
- **Denied topics**: <b>subj</b>ects <b>t</b>he <b>b</b>ot <b>mu</b>st <b>ref</b>use (<b>e</b>.<b>g</b>., <b>inves</b>tment <b>adv</b>ice).
- **Word filters** (<b>cus</b>tom + <b>profa</b>nity).
- **Sensitive information filters**: PII <b>enti</b>ties <b>a</b>nd <b>cus</b>tom <b>reg</b>ex → **block** <b>o</b>r **mask/anonymize**.
- **Contextual grounding checks**: <b>groun</b>ding <b>a</b>nd <b>relev</b>ance <b>thres</b>holds <b>agai</b>nst <b>sour</b>ces (<b>catc</b>hes <b>halluc</b>inated <b>cla</b>ims <b>i</b>n RAG).
- **Automated Reasoning checks**: <b>ver</b>ify <b>respo</b>nses <b>agai</b>nst <b>for</b>mal <b>poli</b>cies (<b>mathem</b>atical <b>log</b>ic <b>rul</b>es).
- <b>Appl</b>ied <b>o</b>n <b>inp</b>ut <b>a</b>nd/<b>o</b>r <b>out</b>put; <b>vers</b>ions.
- <b>U</b>se <b>wi</b>th `Converse`/`InvokeModel`, <b>Age</b>nts, <b>Knowl</b>edge <b>Bas</b>es, <b>o</b>r *<b>a</b>ny <b>mod</b>el* (<b>ev</b>en <b>se</b>lf-<b>hos</b>ted) <b>v</b>ia **`ApplyGuardrail`**.
- <b>Enfo</b>rce <b>wi</b>th IAM `bedrock:GuardrailIdentifier` (<b>a</b> <b>pol</b>icy <b>c</b>an <b>requ</b>ire <b>th</b>at <b>cal</b>ls <b>spec</b>ify <b>a</b>n <b>appr</b>oved <b>guard</b>rail); <b>metr</b>ics <b>o</b>n <b>interve</b>ntions.

**Other protections:**
- PII <b>redac</b>tion <b>bef</b>ore <b>trai</b>ning/<b>inde</b>xing (<b>Compr</b>ehend, <b>Mac</b>ie, <b>Gl</b>ue).
- <b>Invoc</b>ation <b>l</b>og <b>encry</b>ption <b>a</b>nd **CloudWatch Logs data protection** <b>mask</b>ing.
- KB <b>meta</b>data-<b>bas</b>ed <b>acc</b>ess <b>filte</b>ring.
- <b>Hum</b>an <b>rev</b>iew (A2I) <b>f</b>or <b>hi</b>gh-<b>ri</b>sk <b>outp</b>uts.
- <b>Mod</b>el <b>car</b>ds <b>a</b>nd <b>transp</b>arency; <b>bi</b>as <b>monit</b>oring (<b>Clar</b>ify).
- <b>Waterm</b>arking/<b>cont</b>ent <b>creden</b>tials <b>f</b>or <b>gener</b>ated <b>med</b>ia (<b>Tit</b>an/<b>No</b>va <b>ima</b>ges <b>incl</b>ude <b>invis</b>ible <b>water</b>marks).

**Exam traps:**
- "<b>Ma</b>sk <b>cust</b>omer <b>pho</b>ne <b>numb</b>ers <b>i</b>n <b>chat</b>bot <b>respo</b>nses" → **Guardrails sensitive info filter (mask)**.
- "<b>Red</b>uce <b>halluci</b>nations <b>i</b>n RAG <b>answ</b>ers" → **contextual grounding check**.
- "<b>Sa</b>me <b>saf</b>ety <b>pol</b>icy <b>f</b>or <b>a</b> <b>se</b>lf-<b>hos</b>ted <b>mod</b>el" → **`ApplyGuardrail`**.
- "<b>Ens</b>ure <b>eve</b>ry <b>a</b>pp <b>us</b>es <b>t</b>he <b>appr</b>oved <b>guard</b>rail" → **IAM condition**.

---

## Gotchas and exam traps

- <b>Mod</b>el <b>Moni</b>tor <b>nee</b>ds **data capture** + **baseline**; **model quality** <b>monit</b>oring <b>nee</b>ds **ground truth labels**.
- <b>Fo</b>ur <b>moni</b>tor <b>typ</b>es: <b>da</b>ta <b>qual</b>ity, <b>mod</b>el <b>qual</b>ity, <b>bi</b>as <b>dri</b>ft, <b>feat</b>ure <b>attrib</b>ution <b>dri</b>ft.
- **Production variants** = <b>A</b>/<b>B</b> (<b>use</b>rs <b>affe</b>cted); **shadow** = <b>co</b>py <b>traf</b>fic (<b>n</b>o <b>imp</b>act).
- `ModelLatency` (<b>mod</b>el) <b>v</b>s `OverheadLatency` (SageMaker).
- **Inferentia2** = <b>chea</b>pest <b>transf</b>ormer <b>infer</b>ence; **Inference Recommender** <b>pic</b>ks <b>insta</b>nces.
- **SageMaker Savings Plans** <b>cov</b>er <b>trai</b>ning + <b>infer</b>ence + <b>noteb</b>ooks; <b>Sp</b>ot <b>nee</b>ds <b>checkp</b>oints.
- <b>Out</b>put <b>tok</b>ens <b>co</b>st <b>mo</b>re <b>th</b>an <b>inp</b>ut; **prompt caching** <b>a</b>nd **batch** <b>c</b>ut <b>co</b>st.
- <b>Re</b>al-<b>ti</b>me <b>endpo</b>ints: **≥ 2 instances** <b>f</b>or AZ <b>resil</b>ience.
- `iam:PassRole` <b>f</b>or SageMaker <b>jo</b>bs; **self-referencing SG** <b>f</b>or <b>distri</b>buted <b>trai</b>ning <b>i</b>n VPC.
- **Network isolation** <b>blo</b>cks <b>a</b>ll <b>conta</b>iner <b>egr</b>ess.
- **Inspector** = CVEs <b>i</b>n <b>ima</b>ges/<b>Lam</b>bda; **CodeGuru Security** = <b>co</b>de <b>vulnerab</b>ilities. (<b>end</b>ed <b>Nove</b>mber 2025; <b>sti</b>ll <b>i</b>n <b>t</b>he <b>ex</b>am <b>gui</b>de)
- <b>Pre</b>fer **IAM roles** <b>ov</b>er <b>Bedr</b>ock API <b>ke</b>ys; <b>sho</b>rt-<b>te</b>rm <b>ke</b>ys ≤ 12 <b>h</b>; <b>lo</b>ng-<b>te</b>rm <b>ke</b>ys <b>f</b>or <b>explor</b>ation <b>on</b>ly.
- <b>Guard</b>rails: <b>cont</b>ent, <b>pro</b>mpt <b>att</b>ack, <b>den</b>ied <b>top</b>ics, <b>wor</b>ds, **PII mask/block**, **grounding**, <b>autom</b>ated <b>reaso</b>ning; `ApplyGuardrail` <b>f</b>or <b>a</b>ny <b>mod</b>el.

## Quick-recall summary

- **Monitor**: <b>Mod</b>el <b>Moni</b>tor (<b>capt</b>ure, <b>base</b>line, 4 <b>moni</b>tor <b>typ</b>es, <b>viola</b>tions → <b>ala</b>rms), <b>dri</b>ft <b>stati</b>stics, CloudWatch <b>gener</b>ative AI <b>observa</b>bility, <b>Bedr</b>ock <b>evalua</b>tions <b>o</b>n <b>produ</b>ction <b>samp</b>les, <b>work</b>flow/<b>infer</b>ence <b>err</b>or <b>metr</b>ics <b>a</b>nd <b>anom</b>aly <b>detec</b>tion, <b>A</b>/<b>B</b> <b>vari</b>ants, <b>age</b>nt <b>monit</b>oring (<b>to</b>ol <b>fail</b>ures, <b>coordi</b>nation, <b>trunc</b>ation) <b>a</b>nd <b>autom</b>ated <b>respo</b>nses, FM <b>metr</b>ics (<b>tok</b>ens, <b>late</b>ncy, <b>throt</b>tles, <b>Ti</b>me <b>T</b>o <b>Fir</b>st <b>Tok</b>en [TTFT]).
- **Cost/performance**: <b>inst</b>ance <b>fami</b>lies (<b>c</b>/<b>m</b>/<b>r</b>/<b>g</b>/<b>p</b>/inf2/<b>t</b>rn), <b>Infer</b>ence <b>Recomm</b>ender, CloudWatch/AgentCore <b>Observa</b>bility/<b>X</b>-<b>R</b>ay, <b>dashb</b>oards, <b>capa</b>city <b>optimi</b>zation (<b>au</b>to <b>scal</b>ing, MME/<b>infer</b>ence <b>compo</b>nents, <b>sca</b>le <b>t</b>o <b>ze</b>ro, <b>mul</b>ti-AZ), <b>Budg</b>ets/<b>Co</b>st <b>Expl</b>orer/<b>anom</b>aly <b>detec</b>tion/<b>quo</b>tas, <b>Savi</b>ngs <b>Pla</b>ns/<b>Sp</b>ot/<b>Trai</b>ning <b>Pla</b>ns/<b>Provis</b>ioned <b>Throu</b>ghput, FM <b>co</b>st <b>mod</b>el <b>a</b>nd <b>tok</b>en <b>optimi</b>zation, <b>age</b>nt <b>a</b>nd AI <b>co</b>st <b>patt</b>erns.
- **Security**: <b>Inspe</b>ctor + CodeGuru <b>i</b>n CI/CD, <b>lea</b>st-<b>privi</b>lege <b>artif</b>acts (KMS, ABAC, <b>Ro</b>le <b>Mana</b>ger), <b>execu</b>tion <b>rol</b>es <b>a</b>nd <b>condi</b>tion <b>ke</b>ys, CloudTrail/<b>Con</b>fig/<b>Mod</b>el <b>Car</b>ds/<b>line</b>age, <b>troubles</b>hooting <b>tab</b>le, VPC <b>isola</b>tion <b>a</b>nd <b>endpo</b>ints, AI <b>thr</b>eat <b>mitiga</b>tions (OWASP LLM <b>T</b>op 10), IAM <b>v</b>s <b>Bedr</b>ock API <b>ke</b>ys, <b>Guard</b>rails <b>a</b>nd <b>sensi</b>tive <b>da</b>ta <b>prote</b>ction.
