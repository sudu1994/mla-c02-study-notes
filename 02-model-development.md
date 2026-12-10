# Domain 2: ML Model and Foundation Model (FM) Development (24%)

> 🔰 **Self-contained.** <b>Th</b>is <b>fi</b>le <b>expl</b>ains <b>eve</b>ry <b>serv</b>ice <b>a</b>nd ML <b>conc</b>ept <b>fr</b>om <b>ze</b>ro: <b>wh</b>at <b>i</b>t <b>i</b>s <b>i</b>n <b>pla</b>in <b>Engl</b>ish, <b>w</b>hy <b>i</b>t <b>exi</b>sts, <b>h</b>ow <b>i</b>t <b>wor</b>ks, <b>h</b>ow <b>t</b>o <b>cho</b>ose, <b>a</b>nd <b>t</b>he <b>ex</b>am <b>tra</b>ps. <b>Y</b>ou <b>d</b>o <b>n</b>ot <b>ne</b>ed <b>pri</b>or AWS <b>assoc</b>iate <b>o</b>r ML <b>knowl</b>edge. <b>Eve</b>ry <b>abbrev</b>iation <b>i</b>s <b>spel</b>led <b>o</b>ut <b>o</b>n <b>fir</b>st <b>u</b>se <b>a</b>nd <b>lis</b>ted <b>i</b>n <b>t</b>he [<b>glos</b>sary](00-abbreviations-glossary.md); [<b>t</b>he <b>bas</b>ics <b>pa</b>ge](00-ml-basics.md) <b>i</b>s <b>a</b>n <b>opti</b>onal <b>dee</b>per <b>refer</b>ence.

> **About 12 of the 50 scored questions.**
>
> <b>Tes</b>ts <b>whet</b>her <b>y</b>ou <b>c</b>an <b>pi</b>ck <b>t</b>he <b>rig</b>ht <b>mode</b>ling <b>appr</b>oach (<b>Artif</b>icial <b>Intell</b>igence [AI] <b>serv</b>ice, [<b>found</b>ation <b>mod</b>el](00-ml-basics.md#foundation-model-and-llm), [Retrieval-Augmented Generation [RAG]](00-ml-basics.md#rag), <b>bui</b>lt-<b>i</b>n <b>algor</b>ithm <b>o</b>r <b>cus</b>tom <b>mod</b>el), <b>tra</b>in/<b>tu</b>ne/<b>custo</b>mize <b>i</b>t <b>effici</b>ently, <b>a</b>nd <b>eval</b>uate <b>i</b>t <b>prop</b>erly <b>f</b>or <b>bo</b>th <b>tradit</b>ional <b>Mach</b>ine <b>Lear</b>ning (ML) <b>a</b>nd <b>gener</b>ative AI.
>
> <b>Ta</b>gs <b>li</b>ke `[also: AIP]` <b>ma</b>rk <b>mate</b>rial <b>y</b>ou <b>m</b>et <b>i</b>n <b>anot</b>her <b>ex</b>am. <b>I</b>t <b>i</b>s <b>sti</b>ll <b>cove</b>red <b>i</b>n <b>fu</b>ll <b>he</b>re.

## Table of contents

- [<b>Ex</b>am <b>tas</b>ks <b>a</b>nd <b>ski</b>lls](#exam-tasks-and-skills)
- [<b>Ta</b>sk 2.1: <b>Cho</b>ose <b>mode</b>ling <b>appro</b>aches](#task-21-choose-modeling-approaches)
- [<b>Ta</b>sk 2.2: <b>Tra</b>in, <b>fi</b>ne-<b>tu</b>ne <b>a</b>nd <b>custo</b>mize <b>mod</b>els](#task-22-train-fine-tune-and-customize-models)
- [<b>Ta</b>sk 2.3: <b>Anal</b>yze <b>a</b>nd <b>eval</b>uate <b>perfor</b>mance](#task-23-analyze-and-evaluate-performance)
- [<b>Gotc</b>has <b>a</b>nd <b>ex</b>am <b>tra</b>ps](#gotchas-and-exam-traps)
- [<b>Qui</b>ck-<b>rec</b>all <b>summ</b>ary](#quick-recall-summary)

## Exam tasks and skills

> <b>Summa</b>rized <b>fr</b>om <b>t</b>he <b>offi</b>cial MLA-C02 <b>ex</b>am <b>gui</b>de. <b>Exa</b>ct <b>word</b>ing: https://docs.aws.amazon.com/aws-certification/latest/machine-learning-engineer-associate-02/machine-learning-engineer-associate-02.html

### Task 2.1: Choose appropriate modeling approaches
- **2.1.1** 🆕 <b>Eval</b>uate <b>a</b>nd <b>sel</b>ect <b>Bedr</b>ock <b>Found</b>ation <b>Mod</b>els (FMs) <b>b</b>y <b>ta</b>sk <b>requir</b>ements <b>a</b>nd <b>perfor</b>mance <b>crit</b>eria.
- **2.1.2** 🆕 <b>Iden</b>tify [<b>fi</b>ne-<b>tun</b>ing](00-ml-basics.md#model-customization-options) <b>strat</b>egies <b>f</b>or <b>p</b>re-<b>trai</b>ned FMs.
- **2.1.3** <b>Comp</b>are/<b>sel</b>ect ML <b>mod</b>els, GenAI <b>mod</b>els, <b>algor</b>ithms <b>a</b>nd <b>solu</b>tion <b>templ</b>ates (<b>interpre</b>tability, <b>dom</b>ain <b>perfor</b>mance, <b>late</b>ncy).
- **2.1.4** 🆕 <b>Eval</b>uate <b>tra</b>de-<b>of</b>fs: <b>cus</b>tom <b>solut</b>ions <b>v</b>s <b>mana</b>ged <b>serv</b>ices <b>v</b>s <b>p</b>re-<b>trai</b>ned <b>mod</b>els <b>v</b>s FMs.
- **2.1.5** 🆕 <b>Sel</b>ect RAG <b>archit</b>ecture <b>patt</b>erns <b>b</b>y <b>u</b>se <b>ca</b>se.
- **2.1.6** <b>Ass</b>ess <b>tra</b>de-<b>of</b>fs <b>betw</b>een ML <b>mod</b>el <b>perfor</b>mance, <b>trai</b>ning <b>ti</b>me <b>a</b>nd <b>co</b>st.
- **2.1.7** 🆕 <b>Ass</b>ess <b>tra</b>de-<b>of</b>fs <b>betw</b>een AI <b>mod</b>el <b>perfor</b>mance, <b>late</b>ncy <b>a</b>nd <b>co</b>st.
- **2.1.8** <b>App</b>ly <b>Ama</b>zon <b>W</b>eb <b>Serv</b>ices (AWS) AI <b>serv</b>ices <b>t</b>o <b>busi</b>ness <b>prob</b>lems (<b>Text</b>ract, <b>Rekogn</b>ition, <b>Compr</b>ehend, <b>Trans</b>cribe).

### Task 2.2: Train, fine-tune and customize models
- **2.2.1** <b>App</b>ly SageMaker AI <b>bui</b>lt-<b>i</b>n <b>algor</b>ithms <b>a</b>nd <b>com</b>mon ML <b>libra</b>ries.
- **2.2.2** <b>Confi</b>gure SageMaker AI <b>scr</b>ipt <b>mo</b>de <b>wi</b>th <b>suppo</b>rted <b>frame</b>works.
- **2.2.3** <b>Imple</b>ment <b>hyperpa</b>rameter <b>optimi</b>zation (<b>Autom</b>atic <b>Mod</b>el <b>Tun</b>ing [AMT]).
- **2.2.4** <b>Red</b>uce <b>trai</b>ning <b>ti</b>me (<b>ear</b>ly <b>stop</b>ping, [<b>distri</b>buted <b>trai</b>ning](00-ml-basics.md#distributed-training)).
- **2.2.5** <b>Prev</b>ent <b>overfi</b>tting, [<b>underf</b>itting](00-ml-basics.md#overfitting-and-underfitting) <b>a</b>nd [<b>catast</b>rophic <b>forge</b>tting](00-ml-basics.md#catastrophic-forgetting).
- **2.2.6** <b>Comb</b>ine <b>mult</b>iple <b>mod</b>els <b>t</b>o <b>impr</b>ove <b>perfor</b>mance <b>o</b>r <b>red</b>uce <b>co</b>st.
- **2.2.7** <b>Adj</b>ust <b>fundam</b>ental [<b>hyperpar</b>ameters](00-ml-basics.md#hyperparameters-vs-parameters) (<b>epo</b>chs, <b>ste</b>ps, [<b>bat</b>ch <b>si</b>ze](00-ml-basics.md#epoch-batch-step-and-learning-rate)).
- **2.2.8** 🆕 <b>App</b>ly <b>customi</b>zation <b>techn</b>iques <b>f</b>or AI (<b>ta</b>sk-<b>spec</b>ific [<b>pro</b>mpt <b>engine</b>ering](00-ml-basics.md#prompt-engineering), <b>fi</b>ne-<b>tun</b>ing).
- **2.2.9** 🆕 <b>Opti</b>mize <b>retri</b>eval <b>compo</b>nents <b>a</b>nd <b>embed</b>ding <b>mod</b>els.

### Task 2.3: Analyze and evaluate ML and AI performance
- **2.3.1** <b>R</b>un [<b>reprod</b>ucible](00-ml-basics.md#experiment-tracking) <b>experi</b>ments (MLflow <b>o</b>n SageMaker AI, <b>Bedr</b>ock <b>evalua</b>tions, <b>Bedr</b>ock <b>Pro</b>mpt <b>Manag</b>ement).
- **2.3.2** <b>Cre</b>ate <b>perfor</b>mance <b>basel</b>ines <b>a</b>nd [<b>dri</b>ft](00-ml-basics.md#drift) <b>detec</b>tion.
- **2.3.3** <b>Comp</b>are <b>sha</b>dow <b>vari</b>ants <b>wi</b>th <b>produ</b>ction <b>vari</b>ants.
- **2.3.4** <b>Expl</b>ain <b>mod</b>el <b>outp</b>uts.
- **2.3.5** <b>Deb</b>ug <b>mod</b>el [<b>conver</b>gence](00-ml-basics.md#loss-function-and-gradient-descent) <b>iss</b>ues.
- **2.3.6** <b>App</b>ly <b>compreh</b>ensive <b>evalu</b>ation <b>f</b>or <b>tradit</b>ional ML <b>a</b>nd GenAI.
- **2.3.7** 🆕 <b>Imple</b>ment <b>hum</b>an <b>evalu</b>ation <b>frame</b>works (<b>hum</b>an-<b>i</b>n-<b>t</b>he-<b>lo</b>op, <b>te</b>xt <b>qual</b>ity <b>asses</b>sment).
- **2.3.8** 🆕 <b>App</b>ly <b>Natu</b>ral <b>Lang</b>uage <b>Proce</b>ssing (NLP) <b>evalu</b>ation <b>metr</b>ics (<b>Bilin</b>gual <b>Evalu</b>ation <b>Under</b>study [BLEU], [Recall-Oriented Understudy for Gisting Evaluation [ROUGE]](00-ml-basics.md#nlp-and-generation-metrics), BERTScore, <b>sema</b>ntic <b>simil</b>arity).
- **2.3.9** 🆕 <b>Perf</b>orm AI <b>evalu</b>ation (<b>out</b>put <b>asses</b>sment, <b>cont</b>ent <b>qual</b>ity, [<b>bi</b>as](00-ml-basics.md#bias-in-data) <b>detec</b>tion, LLM-<b>a</b>s-<b>a</b>-<b>jud</b>ge).
- **2.3.10** 🆕 <b>Confi</b>gure RAG <b>sys</b>tem <b>monit</b>oring <b>inclu</b>ding <b>retri</b>eval <b>accu</b>racy.

---

## Task 2.1: Choose modeling approaches

> **Why this task exists.** <b>Bef</b>ore <b>trai</b>ning <b>anyt</b>hing, <b>y</b>ou <b>dec</b>ide *<b>wh</b>at <b>ki</b>nd <b>o</b>f <b>solu</b>tion* <b>t</b>o <b>bui</b>ld. AWS <b>giv</b>es <b>y</b>ou <b>a</b> <b>spec</b>trum <b>fr</b>om "<b>ca</b>ll <b>a</b> <b>rea</b>dy-<b>ma</b>de API" <b>t</b>o "<b>wri</b>te <b>yo</b>ur <b>o</b>wn <b>neu</b>ral <b>netw</b>ork". <b>T</b>he <b>rig</b>ht <b>cho</b>ice <b>depe</b>nds <b>o</b>n <b>t</b>he <b>prob</b>lem, <b>yo</b>ur <b>da</b>ta, <b>yo</b>ur <b>bud</b>get <b>a</b>nd <b>yo</b>ur <b>dead</b>line. <b>Mo</b>st <b>wro</b>ng <b>ex</b>am <b>answ</b>ers <b>a</b>re <b>ov</b>er-<b>engin</b>eered: <b>th</b>ey <b>bui</b>ld <b>wh</b>en <b>th</b>ey <b>sho</b>uld <b>b</b>uy.

### Build-vs-buy ladder (skill 2.1.4) 🆕 `[also: AIF, AIP]`

**What it is.** <b>Thi</b>nk <b>o</b>f <b>gett</b>ing <b>a</b> <b>me</b>al: <b>y</b>ou <b>c</b>an *<b>ord</b>er <b>deli</b>very* (<b>che</b>ap, <b>inst</b>ant, <b>lit</b>tle <b>cho</b>ice), *<b>b</b>uy <b>a</b> <b>me</b>al <b>k</b>it* (<b>so</b>me <b>cook</b>ing), <b>o</b>r *<b>co</b>ok <b>fr</b>om <b>r</b>aw <b>ingred</b>ients* (<b>fu</b>ll <b>cont</b>rol, <b>mo</b>st <b>wo</b>rk). ML <b>solut</b>ions <b>wo</b>rk <b>t</b>he <b>sa</b>me <b>w</b>ay. <b>Sta</b>rt <b>a</b>t <b>t</b>he <b>t</b>op <b>o</b>f <b>t</b>he <b>lad</b>der <b>a</b>nd <b>on</b>ly <b>mo</b>ve <b>do</b>wn <b>wh</b>en <b>t</b>he <b>hig</b>her <b>ru</b>ng <b>can</b>not <b>me</b>et <b>t</b>he <b>requir</b>ement.

**Why it exists.** <b>Cus</b>tom ML <b>nee</b>ds <b>labe</b>led <b>da</b>ta, ML <b>ski</b>lls, <b>trai</b>ning <b>ti</b>me, <b>host</b>ing <b>a</b>nd <b>monit</b>oring. <b>I</b>f <b>a</b> <b>mana</b>ged <b>serv</b>ice <b>alre</b>ady <b>do</b>es <b>t</b>he <b>j</b>ob, <b>usi</b>ng <b>i</b>t <b>i</b>s <b>fas</b>ter, <b>chea</b>per <b>a</b>nd <b>le</b>ss <b>ris</b>ky.

**The ladder (top = least effort):**

| <b>Opt</b>ion | <b>Wh</b>at <b>i</b>t <b>rea</b>lly <b>i</b>s | <b>Eff</b>ort / <b>cont</b>rol | <b>U</b>se <b>wh</b>en |
|---|---|---|---|
| **AWS AI services** (<b>Text</b>ract, <b>Rekogn</b>ition, <b>Compr</b>ehend, <b>Trans</b>cribe, <b>Trans</b>late, <b>Pol</b>ly, <b>L</b>ex, <b>Person</b>alize) | <b>Rea</b>dy-<b>ma</b>de APIs <b>f</b>or <b>o</b>ne <b>j</b>ob <b>ea</b>ch (<b>re</b>ad <b>docum</b>ents, <b>recog</b>nise <b>ima</b>ges, <b>anal</b>yse <b>te</b>xt, <b>conv</b>ert <b>spe</b>ech...). <b>Y</b>ou <b>se</b>nd <b>da</b>ta, <b>g</b>et <b>resu</b>lts; <b>n</b>o <b>mod</b>el <b>t</b>o <b>tra</b>in | <b>Low</b>est <b>eff</b>ort, <b>lea</b>st <b>cont</b>rol | <b>Com</b>mon <b>ta</b>sk <b>matc</b>hes <b>a</b> <b>serv</b>ice; <b>n</b>o ML <b>te</b>am; <b>fa</b>st <b>ti</b>me <b>t</b>o <b>val</b>ue |
| **Foundation models via Amazon Bedrock** (<b>promp</b>ting) | <b>A</b> <b>b</b>ig <b>p</b>re-<b>trai</b>ned <b>gene</b>ral <b>mod</b>el <b>y</b>ou <b>ca</b>ll <b>ov</b>er <b>a</b>n API <b>a</b>nd <b>ste</b>er <b>b</b>y <b>writ</b>ing <b>instru</b>ctions (<b>a</b> *<b>pro</b>mpt*) | <b>L</b>ow <b>eff</b>ort; [<b>serve</b>rless](00-ml-basics.md#inference-modes) (<b>n</b>o <b>serv</b>ers <b>t</b>o <b>r</b>un); <b>p</b>ay <b>p</b>er <b>tok</b>en (<b>tok</b>en = <b>a</b> <b>sma</b>ll <b>chu</b>nk <b>o</b>f <b>te</b>xt, <b>roug</b>hly <b>a</b> <b>wo</b>rd <b>frag</b>ment) | <b>Gener</b>ative <b>tas</b>ks (<b>summa</b>rize, <b>ch</b>at, <b>extr</b>act, <b>clas</b>sify) <b>wi</b>th <b>gene</b>ral <b>knowl</b>edge |
| **Bedrock + RAG (Knowledge Bases)** | <b>T</b>he <b>sa</b>me <b>mod</b>el, <b>b</b>ut <b>ea</b>ch <b>ques</b>tion <b>i</b>s <b>fir</b>st <b>matc</b>hed <b>agai</b>nst <b>yo</b>ur <b>docum</b>ents <b>a</b>nd <b>t</b>he <b>be</b>st <b>pass</b>ages <b>a</b>re <b>pas</b>ted <b>in</b>to <b>t</b>he <b>pro</b>mpt | <b>L</b>ow–<b>med</b>ium | <b>Answ</b>ers <b>mu</b>st <b>u</b>se <b>priv</b>ate/<b>curr</b>ent <b>da</b>ta, <b>wi</b>th <b>citat</b>ions |
| **Bedrock customization** (<b>fi</b>ne-<b>tu</b>ne, <b>conti</b>nued <b>p</b>re-<b>trai</b>ning, <b>distil</b>lation) <b>o</b>r **SageMaker JumpStart** <b>fi</b>ne-<b>tun</b>ing | <b>Actu</b>ally <b>chan</b>ging <b>t</b>he <b>mod</b>el's <b>inte</b>rnal <b>weig</b>hts <b>wi</b>th <b>yo</b>ur <b>da</b>ta | <b>Med</b>ium | <b>Sty</b>le/<b>for</b>mat/<b>dom</b>ain <b>beha</b>vior <b>prom</b>pts <b>c</b>an't <b>achi</b>eve; <b>co</b>st <b>reduc</b>tion <b>v</b>ia <b>smal</b>ler <b>mod</b>els |
| **SageMaker AI built-in algorithms / AutoML (Autopilot, Canvas)** | <b>Clas</b>sic ML <b>trai</b>ned <b>o</b>n *<b>yo</b>ur* <b>labe</b>led <b>tab</b>le/<b>ima</b>ges; AutoML <b>tri</b>es <b>ma</b>ny <b>algor</b>ithms <b>automat</b>ically | <b>Med</b>ium | <b>Tabu</b>lar/<b>ti</b>me <b>ser</b>ies/<b>vis</b>ion <b>prob</b>lems <b>wi</b>th <b>yo</b>ur <b>labe</b>led <b>da</b>ta |
| **Custom training (script mode, own containers, HyperPod)** | <b>Y</b>ou <b>wri</b>te <b>t</b>he <b>trai</b>ning <b>co</b>de | <b>High</b>est <b>eff</b>ort, <b>fu</b>ll <b>cont</b>rol | <b>Nov</b>el <b>archite</b>ctures, <b>spec</b>ial <b>requir</b>ements, <b>rese</b>arch, <b>lar</b>ge-<b>sca</b>le <b>p</b>re-<b>trai</b>ning |

**Trade-off factors:** <b>ti</b>me <b>t</b>o <b>mar</b>ket, <b>accu</b>racy <b>nee</b>ds, <b>da</b>ta <b>availa</b>bility (<b>d</b>o <b>y</b>ou <b>ha</b>ve [<b>lab</b>els](00-ml-basics.md#features-labels-and-examples)?), <b>customi</b>zation, <b>explain</b>ability/<b>regul</b>ation, <b>late</b>ncy, <b>co</b>st (<b>p</b>er <b>requ</b>est <b>v</b>s <b>p</b>er <b>inst</b>ance-<b>ho</b>ur), <b>operat</b>ional <b>bur</b>den, <b>da</b>ta <b>priv</b>acy (<b>mana</b>ged <b>serv</b>ices <b>ke</b>ep <b>da</b>ta <b>i</b>n <b>yo</b>ur <b>acco</b>unt/<b>Reg</b>ion; <b>Bedr</b>ock <b>doe</b>sn't <b>tra</b>in <b>o</b>n <b>yo</b>ur <b>da</b>ta).

**Exam traps:**
- "<b>Extr</b>act <b>fie</b>lds <b>fr</b>om <b>for</b>ms <b>wi</b>th <b>n</b>o ML <b>exper</b>tise" → **Textract**.
- "<b>Chat</b>bot <b>answe</b>ring <b>fr</b>om <b>inte</b>rnal <b>poli</b>cies" → **Bedrock + Knowledge Bases**.
- "<b>Pred</b>ict <b>chu</b>rn <b>fr</b>om [<b>tabu</b>lar](00-ml-basics.md#data-types) <b>da</b>ta <b>quic</b>kly <b>wi</b>th <b>lit</b>tle <b>co</b>de" → **SageMaker Canvas/Autopilot** <b>o</b>r XGBoost <b>bui</b>lt-<b>i</b>n.
- "<b>Uni</b>que [<b>de</b>ep <b>lear</b>ning](00-ml-basics.md#neural-networks-and-deep-learning) <b>archit</b>ecture" → **script mode/custom container**.

### Selecting Bedrock foundation models (skill 2.1.1) 🆕 `[also: AIP]`

**What it is.** **Amazon Bedrock** <b>i</b>s <b>a</b> <b>serv</b>ice <b>th</b>at <b>off</b>ers <b>ma</b>ny <b>found</b>ation <b>mod</b>els (FMs) <b>fr</b>om <b>diffe</b>rent <b>compa</b>nies <b>thro</b>ugh <b>o</b>ne API. <b>Pick</b>ing <b>amo</b>ng <b>th</b>em <b>i</b>s <b>li</b>ke <b>hir</b>ing: <b>ea</b>ch <b>candi</b>date <b>h</b>as <b>diffe</b>rent <b>stren</b>gths, <b>spe</b>ed <b>a</b>nd <b>pri</b>ce. <b>Y</b>ou <b>cho</b>ose <b>b</b>y *<b>test</b>ing <b>o</b>n <b>yo</b>ur <b>o</b>wn <b>ta</b>sk*, <b>n</b>ot <b>b</b>y <b>reput</b>ation.

**Selection criteria (what to compare):**
- **Task fit**: <b>te</b>xt <b>gener</b>ation, <b>ch</b>at, <b>co</b>de, <b>summari</b>zation, [<b>embed</b>dings](00-ml-basics.md#embeddings-and-vector-databases), <b>ima</b>ge <b>gener</b>ation, <b>multi</b>modal <b>underst</b>anding.
- **Quality on your task**: <b>bench</b>mark <b>wi</b>th **Bedrock model evaluation**.
- **[Context window](00-ml-basics.md#tokens-and-context-window)**: <b>t</b>he <b>maxi</b>mum <b>te</b>xt (<b>i</b>n <b>tok</b>ens) <b>t</b>he <b>mod</b>el <b>c</b>an <b>cons</b>ider <b>a</b>t <b>on</b>ce, <b>cove</b>ring <b>yo</b>ur <b>pro</b>mpt, <b>docum</b>ents <b>a</b>nd <b>i</b>ts <b>rep</b>ly.
- **Latency**: <b>ti</b>me <b>t</b>o <b>fir</b>st <b>tok</b>en <b>a</b>nd <b>tok</b>ens <b>p</b>er <b>sec</b>ond; <b>the</b>re <b>i</b>s <b>al</b>so <b>late</b>ncy-<b>optim</b>ized [<b>infer</b>ence](00-ml-basics.md#machine-learning) <b>f</b>or <b>suppo</b>rted <b>mod</b>els.
- **Cost**: <b>inp</b>ut <b>a</b>nd <b>out</b>put <b>tok</b>en <b>pri</b>ces; <b>smal</b>ler <b>mod</b>els <b>a</b>re <b>chea</b>per.
- **Modalities** (<b>te</b>xt, <b>ima</b>ge, <b>aud</b>io, <b>vid</b>eo) <b>a</b>nd **languages**.
- **Customization support**: <b>whi</b>ch <b>mod</b>els <b>all</b>ow <b>fi</b>ne-<b>tun</b>ing/<b>distil</b>lation.
- **Region availability** <b>a</b>nd <b>cro</b>ss-<b>Reg</b>ion <b>infer</b>ence <b>prof</b>iles; **throughput quotas**; <b>lice</b>nse/<b>ter</b>ms; <b>to</b>ol <b>u</b>se <b>a</b>nd <b>struc</b>tured <b>out</b>put <b>supp</b>ort; <b>saf</b>ety.

**Model families (examples):**
- **Amazon Nova**: <b>Mic</b>ro (<b>te</b>xt-<b>on</b>ly, <b>fa</b>st, <b>che</b>ap); <b>Li</b>te/<b>P</b>ro (<b>multi</b>modal); <b>Prem</b>ier (<b>mo</b>st <b>capa</b>ble); <b>Can</b>vas (<b>ima</b>ges); <b>Re</b>el (<b>vid</b>eo); <b>Son</b>ic (<b>spe</b>ech).
- **Amazon Titan**: <b>embed</b>dings, <b>te</b>xt, <b>ima</b>ge.
- **Anthropic Claude**: <b>reaso</b>ning, <b>cod</b>ing, <b>lo</b>ng <b>cont</b>ext.
- **Meta Llama**, **Mistral**, **Cohere** (<b>Comm</b>and, <b>Emb</b>ed, <b>Rer</b>ank), **AI21 Jamba**, **DeepSeek**, **OpenAI open-weight** <b>mod</b>els, **Stability AI** (<b>ima</b>ges).
- **Bedrock Marketplace** <b>mod</b>els (<b>depl</b>oyed <b>o</b>n <b>mana</b>ged <b>endpo</b>ints).

**Tools to decide:**
- <b>Bedr</b>ock **playgrounds**: <b>t</b>ry <b>prom</b>pts <b>a</b>nd <b>comp</b>are <b>mod</b>els <b>si</b>de <b>b</b>y <b>si</b>de.
- **Model evaluation jobs**: <b>autom</b>atic <b>metr</b>ics, <b>hum</b>an <b>rat</b>ers, <b>o</b>r LLM-<b>a</b>s-<b>a</b>-<b>jud</b>ge (<b>anot</b>her <b>mod</b>el <b>scor</b>ing <b>t</b>he <b>answ</b>ers).
- **Intelligent Prompt Routing**: <b>sen</b>ds <b>ea</b>ch <b>requ</b>est <b>t</b>o <b>a</b> <b>chea</b>per <b>o</b>r <b>stro</b>nger <b>mod</b>el <b>wit</b>hin <b>a</b> <b>fam</b>ily <b>accor</b>ding <b>t</b>o <b>predi</b>cted <b>qual</b>ity <b>a</b>nd <b>co</b>st.

**Exam traps:**
- "<b>Chea</b>pest <b>mod</b>el <b>th</b>at <b>mee</b>ts <b>accu</b>racy <b>f</b>or <b>sim</b>ple [<b>classif</b>ication](00-ml-basics.md#supervised-unsupervised-self-supervised-and-reinforcement-learning)" → <b>eval</b>uate **smaller models** (<b>e</b>.<b>g</b>., <b>No</b>va <b>Mic</b>ro/<b>Li</b>te) <b>wi</b>th <b>mod</b>el <b>evalu</b>ation.
- "<b>Ne</b>ed 200K-<b>tok</b>en <b>docum</b>ents <b>i</b>n <b>o</b>ne <b>pro</b>mpt" → <b>lo</b>ng-<b>cont</b>ext <b>mod</b>el.
- "<b>Rou</b>te <b>ea</b>sy <b>prom</b>pts <b>t</b>o <b>chea</b>per <b>mod</b>el <b>automat</b>ically" → **Intelligent Prompt Routing**.

### Fine-tuning strategies for pre-trained FMs (skill 2.1.2) 🆕 `[also: AIP]`

**What it is.** <b>A</b> <b>p</b>re-<b>trai</b>ned FM <b>alre</b>ady "<b>kno</b>ws" <b>lang</b>uage. *<b>Custom</b>izing* <b>i</b>t <b>mea</b>ns <b>choo</b>sing <b>h</b>ow <b>dee</b>ply <b>t</b>o <b>cha</b>nge <b>i</b>t. <b>Thi</b>nk <b>o</b>f <b>a</b> <b>n</b>ew <b>empl</b>oyee: <b>y</b>ou <b>c</b>an <b>gi</b>ve <b>a</b> *<b>check</b>list* (<b>pro</b>mpt), <b>a</b> *<b>refer</b>ence <b>bin</b>der <b>th</b>ey <b>lo</b>ok <b>thi</b>ngs <b>u</b>p <b>i</b>n* (RAG), <b>o</b>r <b>se</b>nd <b>th</b>em <b>o</b>n *<b>trai</b>ning* (<b>fi</b>ne-<b>tun</b>ing). <b>Chea</b>per, <b>rever</b>sible <b>opti</b>ons <b>co</b>me <b>fir</b>st.

**Key idea: weights.** <b>A</b> <b>mod</b>el's <b>behav</b>iour <b>liv</b>es <b>i</b>n <b>bill</b>ions <b>o</b>f <b>numb</b>ers <b>cal</b>led **weights**. <b>Trai</b>ning <b>nud</b>ges <b>t</b>he <b>weig</b>hts. <b>So</b>me <b>strat</b>egies <b>cha</b>nge <b>no</b>ne, <b>so</b>me <b>cha</b>nge <b>a</b> <b>f</b>ew, <b>so</b>me <b>cha</b>nge <b>th</b>em <b>a</b>ll.

| <b>Stra</b>tegy | <b>Wh</b>at <b>i</b>t <b>chan</b>ges | <b>Wh</b>en |
|---|---|---|
| **Prompt engineering / few-shot** (<b>incl</b>ude <b>a</b> <b>f</b>ew <b>wor</b>ked <b>exam</b>ples <b>i</b>n <b>t</b>he <b>pro</b>mpt) | <b>Noth</b>ing <b>i</b>n <b>t</b>he <b>mod</b>el | <b>Fir</b>st <b>t</b>ry; <b>qui</b>ck <b>itera</b>tion |
| **RAG** | <b>Noth</b>ing; <b>ad</b>ds <b>knowl</b>edge <b>a</b>t <b>runt</b>ime | <b>Knowl</b>edge <b>chan</b>ges <b>oft</b>en; <b>ne</b>ed <b>citat</b>ions |
| **Supervised fine-tuning (SFT) / instruction tuning** | <b>Mod</b>el <b>weig</b>hts <b>o</b>n <b>labe</b>led <b>pro</b>mpt-<b>resp</b>onse <b>pai</b>rs | <b>Consi</b>stent <b>sty</b>le/<b>for</b>mat, <b>ta</b>sk <b>special</b>ization, <b>shor</b>ter <b>prom</b>pts |
| **Parameter-efficient fine-tuning (PEFT: Low-Rank Adaptation [LoRA], Quantized Low-Rank Adaptation [QLoRA], adapters)** | <b>Sma</b>ll <b>add</b>ed <b>wei</b>ght <b>matr</b>ices; <b>ba</b>se <b>fro</b>zen | <b>Chea</b>per, <b>fas</b>ter, <b>le</b>ss **catastrophic forgetting**; <b>ma</b>ny <b>adap</b>ters <b>p</b>er <b>ba</b>se <b>mod</b>el |
| **Full fine-tuning** | <b>A</b>ll <b>weig</b>hts | <b>Maxi</b>mum <b>adapt</b>ation; <b>expen</b>sive; <b>forge</b>tting <b>ri</b>sk |
| **Continued pre-training (domain adaptation)** | <b>Weig</b>hts <b>o</b>n <b>unlab</b>eled <b>dom</b>ain <b>te</b>xt | <b>N</b>ew <b>vocab</b>ulary/<b>dom</b>ain <b>knowl</b>edge (<b>leg</b>al, <b>medi</b>cal, <b>inte</b>rnal <b>jar</b>gon) |
| **Distillation** | <b>Tra</b>in <b>a</b> <b>sma</b>ll <b>stud</b>ent <b>o</b>n <b>a</b> <b>lar</b>ge <b>teac</b>her's <b>outp</b>uts | <b>Low</b>er <b>late</b>ncy/<b>co</b>st <b>wi</b>th <b>ne</b>ar-<b>teac</b>her <b>qual</b>ity <b>o</b>n <b>yo</b>ur <b>ta</b>sk |
| **Preference alignment (Reinforcement Learning from Human Feedback [RLHF], Direct Preference Optimization [DPO]), reinforcement fine-tuning** | <b>Weig</b>hts <b>usi</b>ng <b>prefe</b>rence/<b>rew</b>ard <b>sign</b>als (<b>hum</b>ans <b>s</b>ay <b>whi</b>ch <b>o</b>f <b>t</b>wo <b>answ</b>ers <b>i</b>s <b>bet</b>ter) | <b>Ali</b>gn <b>to</b>ne, <b>helpfu</b>lness, <b>saf</b>ety, <b>reaso</b>ning <b>t</b>o <b>prefer</b>ences |

**Why PEFT/LoRA helps.** <b>Inst</b>ead <b>o</b>f <b>rewri</b>ting <b>a</b> <b>hu</b>ge <b>wei</b>ght <b>mat</b>rix, LoRA <b>kee</b>ps <b>t</b>he <b>orig</b>inal <b>fro</b>zen <b>a</b>nd <b>tra</b>ins <b>t</b>wo <b>ti</b>ny <b>matr</b>ices <b>who</b>se <b>prod</b>uct <b>i</b>s <b>add</b>ed <b>t</b>o <b>i</b>t. <b>F</b>ar <b>few</b>er <b>numb</b>ers <b>t</b>o <b>tra</b>in (<b>che</b>ap, <b>qui</b>ck), <b>a</b>nd <b>beca</b>use <b>t</b>he <b>orig</b>inal <b>i</b>s <b>untou</b>ched <b>t</b>he <b>mod</b>el <b>forg</b>ets <b>le</b>ss. **QLoRA** <b>al</b>so <b>sto</b>res <b>t</b>he <b>fro</b>zen <b>ba</b>se <b>i</b>n <b>compr</b>essed (<b>quant</b>ized) <b>fo</b>rm <b>t</b>o <b>sa</b>ve <b>mem</b>ory.

**Where to do it:**
- **Bedrock model customization**: <b>mana</b>ged <b>jo</b>bs; <b>t</b>he <b>out</b>put <b>i</b>s <b>a</b> <b>cus</b>tom <b>mod</b>el <b>y</b>ou <b>u</b>se <b>wi</b>th **Provisioned Throughput** <b>o</b>r <b>o</b>n-<b>dem</b>and <b>f</b>or <b>suppo</b>rted <b>mod</b>els.
- **SageMaker JumpStart**: <b>o</b>ne-<b>cli</b>ck <b>fi</b>ne-<b>tun</b>ing <b>o</b>f <b>op</b>en <b>mod</b>els.
- **SageMaker training jobs/HyperPod**: <b>cus</b>tom <b>reci</b>pes, <b>No</b>va <b>customi</b>zation.
- **Bedrock Custom Model Import**: <b>bri</b>ng <b>weig</b>hts <b>y</b>ou <b>fi</b>ne-<b>tun</b>ed <b>elsew</b>here.

**Exam traps:**
- "<b>Limi</b>ted <b>bud</b>get, <b>pres</b>erve <b>gene</b>ral <b>abili</b>ties <b>whi</b>le <b>adap</b>ting" → **PEFT/LoRA**.
- "<b>Mod</b>el <b>mu</b>st <b>lea</b>rn <b>inte</b>rnal <b>termin</b>ology <b>fr</b>om 10 GB <b>o</b>f <b>docum</b>ents" → **continued pre-training**.
- "<b>Dep</b>loy <b>a</b> <b>smal</b>ler, <b>chea</b>per <b>mod</b>el <b>wi</b>th <b>simi</b>lar <b>qual</b>ity" → **distillation**.

### Comparing ML models, algorithms and solution templates (skill 2.1.3)

**What it is.** <b>Wh</b>en <b>y</b>ou <b>d</b>o <b>bui</b>ld <b>wi</b>th <b>clas</b>sic ML, <b>y</b>ou <b>mu</b>st <b>pi</b>ck <b>t</b>he *<b>algor</b>ithm* (<b>t</b>he <b>lear</b>ning <b>rec</b>ipe). <b>N</b>o <b>sin</b>gle <b>algor</b>ithm <b>wi</b>ns <b>every</b>where; <b>t</b>he <b>da</b>ta <b>ty</b>pe <b>a</b>nd <b>t</b>he <b>requir</b>ements <b>dec</b>ide.

**Interpretability** (<b>c</b>an <b>y</b>ou <b>expl</b>ain <b>w</b>hy <b>i</b>t <b>deci</b>ded?):
- <b>Lin</b>ear/<b>logi</b>stic <b>regre</b>ssion <b>a</b>nd <b>deci</b>sion <b>tre</b>es <b>a</b>re <b>ea</b>sy <b>t</b>o <b>expl</b>ain.
- <b>Tr</b>ee <b>ensem</b>bles <b>c</b>an <b>b</b>e <b>expla</b>ined <b>wi</b>th [SHapley <b>Addi</b>tive exPlanations (SHAP)](00-ml-basics.md#shap) (<b>a</b> <b>met</b>hod <b>th</b>at <b>assi</b>gns <b>ea</b>ch <b>feat</b>ure <b>a</b> <b>sha</b>re <b>o</b>f <b>cre</b>dit <b>f</b>or <b>o</b>ne <b>predi</b>ction).
- <b>De</b>ep <b>ne</b>ts <b>a</b>nd <b>Lar</b>ge <b>Lang</b>uage <b>Mod</b>els (LLMs) <b>a</b>re <b>lea</b>st <b>interpr</b>etable.
- <b>Regul</b>ated <b>decis</b>ions (<b>cre</b>dit) <b>fav</b>or <b>interpr</b>etable <b>mod</b>els + <b>Clar</b>ify <b>explan</b>ations.

**Best algorithm by data/problem (domain-specific performance):**
- **Tabular** (<b>ro</b>ws <b>a</b>nd <b>colu</b>mns): <b>grad</b>ient-<b>boos</b>ted <b>tre</b>es (XGBoost/LightGBM/CatBoost) <b>usua</b>lly <b>w</b>in.
- **Images**: <b>Convolu</b>tional <b>Neu</b>ral <b>Netw</b>orks (CNNs)/<b>vis</b>ion [<b>transf</b>ormers](00-ml-basics.md#transformers-and-attention) (<b>Ima</b>ge <b>Classif</b>ication, <b>Obj</b>ect <b>Detec</b>tion <b>algor</b>ithms, JumpStart <b>vis</b>ion <b>mod</b>els).
- **Text**: <b>transf</b>ormers/<b>embed</b>dings; BlazingText <b>f</b>or <b>fa</b>st <b>classif</b>ication.
- **Time series** (<b>val</b>ues <b>ov</b>er <b>ti</b>me): **DeepAR**, <b>Chro</b>nos, <b>Can</b>vas <b>foreca</b>sting.
- **Anomaly detection**: **Random Cut Forest**, <b>Inte</b>rnet <b>Prot</b>ocol (IP) <b>Insi</b>ghts (<b>suspi</b>cious IP <b>usa</b>ge).
- **Recommendations**: **Factorization Machines**, <b>Ama</b>zon <b>Person</b>alize.
- **Clustering** (<b>gro</b>up <b>simi</b>lar <b>ite</b>ms <b>with</b>out <b>lab</b>els): <b>k</b>-<b>mea</b>ns.

**Latency:** <b>sma</b>ll <b>mod</b>els/<b>tre</b>es <b>f</b>or <b>re</b>al-<b>ti</b>me; <b>lar</b>ge <b>mod</b>els <b>ne</b>ed [GPUs](00-ml-basics.md#gpu-accelerators-and-instance-families) <b>o</b>r <b>bat</b>ch; <b>distil</b>lation/<b>quanti</b>zation <b>f</b>or <b>spe</b>ed.

**Solution templates (starting points):**
- **SageMaker JumpStart**: <b>p</b>re-<b>trai</b>ned <b>mod</b>els + <b>exam</b>ple <b>solut</b>ions, <b>o</b>ne-<b>cli</b>ck <b>dep</b>loy/<b>fi</b>ne-<b>tu</b>ne.
- **SageMaker Autopilot/Canvas** (AutoML): <b>tri</b>es <b>algor</b>ithms <b>f</b>or <b>y</b>ou, <b>prod</b>uces <b>a</b> <b>leader</b>board, <b>explain</b>ability <b>a</b>nd <b>noteb</b>ooks.
- **SageMaker project templates**: [MLOps](00-ml-basics.md#mlops) <b>Conti</b>nuous <b>Integr</b>ation / <b>Conti</b>nuous <b>Deli</b>very (CI/CD) <b>templ</b>ates.

**Exam traps:**
- "<b>Mu</b>st <b>expl</b>ain <b>indiv</b>idual <b>cre</b>dit <b>decis</b>ions" → <b>interpr</b>etable <b>mod</b>el (+ **Clarify SHAP**).
- "<b>High</b>est <b>accu</b>racy <b>o</b>n <b>tabu</b>lar <b>chu</b>rn <b>da</b>ta" → **XGBoost**.
- "<b>Fore</b>cast <b>dem</b>and <b>f</b>or <b>thous</b>ands <b>o</b>f <b>rela</b>ted <b>prod</b>ucts" → **DeepAR**.
- "<b>Det</b>ect <b>anoma</b>lies <b>i</b>n <b>strea</b>ming <b>metr</b>ics" → **Random Cut Forest**.

### RAG architecture patterns (skill 2.1.5) 🆕 `[also: AIP]`

**What RAG is.** <b>A</b>n LLM <b>on</b>ly <b>kno</b>ws <b>i</b>ts <b>trai</b>ning <b>da</b>ta. **Retrieval-Augmented Generation (RAG)** <b>fix</b>es <b>th</b>at: <b>a</b>t <b>ques</b>tion <b>ti</b>me, *<b>retr</b>ieve* <b>t</b>he <b>mo</b>st <b>rele</b>vant <b>pass</b>ages <b>fr</b>om <b>yo</b>ur <b>docum</b>ents (<b>usi</b>ng <b>vec</b>tor <b>simil</b>arity <b>sea</b>rch) <b>a</b>nd *<b>pas</b>te <b>th</b>em <b>in</b>to <b>t</b>he <b>pro</b>mpt* <b>s</b>o <b>t</b>he <b>mod</b>el <b>answ</b>ers <b>fr</b>om <b>th</b>em, <b>wi</b>th <b>citat</b>ions. <b>I</b>t's <b>a</b>n <b>op</b>en-<b>bo</b>ok <b>ex</b>am <b>inst</b>ead <b>o</b>f <b>a</b> <b>mem</b>ory <b>te</b>st. <b>Beca</b>use <b>t</b>he <b>knowl</b>edge <b>liv</b>es <b>i</b>n <b>a</b> <b>data</b>base, <b>n</b>ot <b>i</b>n <b>t</b>he <b>mod</b>el, <b>upda</b>ting <b>a</b> <b>docu</b>ment <b>i</b>s <b>inst</b>ant: <b>n</b>o <b>retra</b>ining.

**Basic flow:** <b>emb</b>ed <b>t</b>he <b>ques</b>tion → <b>sea</b>rch <b>t</b>he <b>vec</b>tor <b>sto</b>re <b>f</b>or <b>t</b>op-<b>k</b> <b>simi</b>lar <b>chu</b>nks → <b>bui</b>ld <b>a</b> <b>pro</b>mpt <b>wi</b>th <b>tho</b>se <b>chu</b>nks → <b>t</b>he LLM <b>wri</b>tes <b>t</b>he <b>ans</b>wer. <b>Ea</b>ch <b>patt</b>ern <b>bel</b>ow <b>fix</b>es <b>a</b> <b>spec</b>ific <b>weak</b>ness <b>o</b>f <b>th</b>at <b>bas</b>ic <b>fl</b>ow.

| <b>Patt</b>ern | <b>Descri</b>ption | <b>U</b>se <b>wh</b>en |
|---|---|---|
| **Basic (naive) RAG** | <b>Emb</b>ed <b>que</b>ry → <b>vec</b>tor <b>sea</b>rch <b>t</b>op-<b>k</b> → <b>stu</b>ff <b>in</b>to <b>pro</b>mpt | <b>Sim</b>ple <b>Q</b>&<b>A</b> <b>ov</b>er <b>docum</b>ents |
| **Hybrid search RAG** | <b>Comb</b>ine <b>keyw</b>ord (BM25) <b>a</b>nd <b>vec</b>tor <b>resu</b>lts (<b>vec</b>tor <b>sea</b>rch <b>c</b>an <b>mi</b>ss <b>exa</b>ct <b>stri</b>ngs <b>li</b>ke <b>pa</b>rt <b>numb</b>ers) | <b>Quer</b>ies <b>wi</b>th <b>exa</b>ct <b>ter</b>ms (<b>prod</b>uct <b>cod</b>es, <b>nam</b>es) + <b>seman</b>tics |
| **RAG with [reranking](00-ml-basics.md#reranking)** | <b>Retr</b>ieve <b>mo</b>re <b>candi</b>dates, <b>th</b>en <b>a</b> <b>sec</b>ond <b>mod</b>el <b>r</b>e-<b>sco</b>res <b>th</b>em (<b>Coh</b>ere <b>Rer</b>ank, <b>Ama</b>zon <b>Rer</b>ank <b>v</b>ia <b>Bedr</b>ock), <b>ke</b>ep <b>be</b>st | [<b>Preci</b>sion](00-ml-basics.md#classification-metrics) <b>matt</b>ers; <b>lo</b>ng <b>noi</b>sy <b>corp</b>ora |
| **Query transformation** | <b>Rewr</b>ite, <b>exp</b>and <b>o</b>r **decompose** <b>comp</b>lex <b>quest</b>ions <b>in</b>to <b>s</b>ub-<b>quer</b>ies; HyDE (<b>hypoth</b>etical <b>docu</b>ment <b>embed</b>ding: <b>ha</b>ve <b>t</b>he <b>mod</b>el <b>dra</b>ft <b>a</b> <b>fa</b>ke <b>ans</b>wer <b>a</b>nd <b>sea</b>rch <b>wi</b>th *<b>th</b>at*) | <b>Mul</b>ti-<b>pa</b>rt <b>o</b>r <b>vag</b>ue <b>quest</b>ions |
| **Metadata-filtered RAG** | <b>Fil</b>ter <b>b</b>y <b>ten</b>ant/<b>da</b>te/<b>cate</b>gory <b>bef</b>ore/<b>wi</b>th <b>vec</b>tor <b>sea</b>rch | <b>Mul</b>ti-<b>ten</b>ant, <b>acc</b>ess <b>cont</b>rol, <b>fresh</b>ness |
| **Hierarchical/parent-child RAG** | <b>Sea</b>rch <b>sma</b>ll [<b>chu</b>nks](00-ml-basics.md#chunking), <b>ret</b>urn <b>par</b>ent <b>cont</b>ext | <b>Lo</b>ng <b>struc</b>tured <b>docum</b>ents |
| **GraphRAG** | <b>Knowl</b>edge <b>gra</b>ph + <b>vect</b>ors (<b>Nept</b>une <b>Analy</b>tics <b>wi</b>th <b>Bedr</b>ock <b>Knowl</b>edge <b>Bas</b>es) | <b>Relati</b>onship-<b>hea</b>vy <b>quest</b>ions <b>acr</b>oss <b>enti</b>ties |
| **Structured data RAG (text-to-SQL)** | <b>Knowl</b>edge <b>Bas</b>es <b>gene</b>rate <b>Struc</b>tured <b>Que</b>ry <b>Lang</b>uage (SQL) <b>ov</b>er <b>Reds</b>hift/<b>Gl</b>ue <b>Da</b>ta <b>Cata</b>log | <b>Quest</b>ions <b>ov</b>er <b>tab</b>les/<b>wareh</b>ouses |
| **Multimodal RAG** | <b>Ind</b>ex <b>ima</b>ges/<b>cha</b>rts/<b>aud</b>io <b>wi</b>th <b>multi</b>modal <b>embed</b>dings <b>o</b>r <b>par</b>sed <b>descri</b>ptions | <b>Vis</b>ual <b>docum</b>ents, <b>sli</b>des, <b>diag</b>rams |
| **[Agentic](00-ml-basics.md#ai-agents) RAG** | <b>A</b>n <b>age</b>nt (<b>a</b>n LLM <b>th</b>at <b>c</b>an <b>pl</b>an <b>a</b>nd <b>ca</b>ll <b>too</b>ls) <b>deci</b>des <b>wh</b>en/<b>whe</b>re <b>t</b>o <b>retr</b>ieve, <b>iter</b>ates | <b>Comp</b>lex <b>rese</b>arch <b>tas</b>ks, <b>mult</b>iple <b>sour</b>ces |
| **Conversational RAG** | <b>Cond</b>ense <b>ch</b>at <b>hist</b>ory <b>in</b>to <b>stand</b>alone <b>quer</b>ies; <b>sess</b>ion <b>mem</b>ory | <b>Chat</b>bots |

**Managed implementation: Amazon Bedrock Knowledge Bases.**
- `Retrieve` <b>retu</b>rns <b>chu</b>nks; `RetrieveAndGenerate` <b>retu</b>rns <b>a</b> <b>grou</b>nded <b>ans</b>wer <b>wi</b>th <b>citat</b>ions.
- <b>Supp</b>orts <b>hyb</b>rid <b>sea</b>rch <b>f</b>or OpenSearch, <b>meta</b>data <b>filte</b>ring, <b>reran</b>king, <b>que</b>ry <b>decompo</b>sition, <b>cus</b>tom/<b>sema</b>ntic/<b>hierar</b>chical <b>chun</b>king, <b>multi</b>modal <b>pars</b>ing, <b>struc</b>tured <b>da</b>ta <b>sto</b>res, <b>a</b>nd GraphRAG <b>wi</b>th <b>Nept</b>une.

**Exam traps:**
- "<b>Answ</b>ers <b>mu</b>st <b>refl</b>ect <b>docum</b>ents <b>upda</b>ted <b>dai</b>ly <b>with</b>out <b>retra</b>ining" → **RAG**.
- "<b>Exa</b>ct <b>pa</b>rt <b>numb</b>ers <b>ar</b>en't <b>fou</b>nd <b>b</b>y <b>sema</b>ntic <b>sea</b>rch" → **hybrid search**.
- "<b>Retri</b>eved <b>chu</b>nks <b>rele</b>vant <b>b</b>ut <b>i</b>n <b>wro</b>ng <b>ord</b>er" → **reranking**.
- "<b>Quest</b>ions <b>abo</b>ut <b>relatio</b>nships <b>betw</b>een <b>enti</b>ties <b>acr</b>oss <b>docum</b>ents" → **GraphRAG**.
- "<b>Natu</b>ral-<b>lang</b>uage <b>quest</b>ions <b>ov</b>er <b>Reds</b>hift <b>tab</b>les" → **structured data KB (text-to-SQL)**.

### Performance vs training time vs cost (skill 2.1.6)

**What it is.** <b>I</b>n ML <b>y</b>ou <b>c</b>an <b>alm</b>ost <b>alw</b>ays <b>b</b>uy <b>mo</b>re <b>accu</b>racy <b>wi</b>th <b>mo</b>re <b>comp</b>ute, <b>da</b>ta <b>o</b>r <b>ti</b>me, <b>b</b>ut <b>wi</b>th *<b>dimini</b>shing <b>retu</b>rns*: <b>t</b>he <b>fir</b>st <b>ho</b>ur <b>o</b>f <b>trai</b>ning <b>giv</b>es <b>b</b>ig <b>gai</b>ns, <b>t</b>he <b>hundr</b>edth <b>giv</b>es <b>a</b> <b>sli</b>ver. <b>T</b>he <b>ski</b>ll <b>i</b>s <b>spen</b>ding <b>on</b>ly <b>a</b>s <b>mu</b>ch <b>a</b>s <b>t</b>he <b>requir</b>ement <b>nee</b>ds.

**Bigger model / more data / more epochs** → <b>potent</b>ially <b>hig</b>her <b>accu</b>racy <b>b</b>ut <b>lon</b>ger <b>a</b>nd <b>cost</b>lier <b>trai</b>ning.

**Levers that cut time or cost:**
- **Instance type**: <b>Grap</b>hics <b>Proce</b>ssing <b>Un</b>it (GPU) <b>f</b>or <b>de</b>ep <b>lear</b>ning (<b>i</b>t <b>do</b>es <b>thous</b>ands <b>o</b>f <b>sma</b>ll <b>calcul</b>ations <b>i</b>n <b>para</b>llel), <b>Cent</b>ral <b>Proce</b>ssing <b>Un</b>it (CPU) <b>f</b>or XGBoost/<b>lin</b>ear <b>mod</b>els; <b>mem</b>ory-<b>optim</b>ized <b>f</b>or <b>lar</b>ge <b>da</b>ta.
- **Managed Spot Training**: <b>us</b>es <b>spa</b>re AWS <b>capa</b>city <b>a</b>t <b>u</b>p <b>t</b>o ~90% <b>disc</b>ount. AWS <b>c</b>an <b>ta</b>ke <b>i</b>t <b>ba</b>ck <b>m</b>id-<b>j</b>ob, <b>s</b>o <b>wri</b>te **checkpoints** (<b>peri</b>odic <b>sav</b>es <b>o</b>f <b>trai</b>ning <b>prog</b>ress) <b>t</b>o <b>Sim</b>ple <b>Stor</b>age <b>Serv</b>ice (S3) <b>t</b>o <b>res</b>ume <b>aft</b>er <b>a</b>n <b>interr</b>uption; <b>s</b>et `max_wait` (<b>h</b>ow <b>lo</b>ng <b>y</b>ou'll <b>wa</b>it <b>f</b>or <b>capa</b>city).
- **Distributed training** <b>a</b>nd **early stopping** (<b>st</b>op <b>wh</b>en <b>n</b>o <b>lon</b>ger <b>impro</b>ving).
- **Smaller hyperparameter search**: <b>Baye</b>sian/<b>Hyper</b>band <b>inst</b>ead <b>o</b>f <b>gr</b>id; **warm start** <b>tun</b>ing (<b>sta</b>rt <b>fr</b>om <b>earl</b>ier <b>tun</b>ing <b>resu</b>lts).
- **Transfer learning**: <b>sta</b>rt <b>fr</b>om <b>a</b> <b>p</b>re-<b>trai</b>ned <b>mod</b>el <b>a</b>nd <b>fi</b>ne-<b>tu</b>ne <b>inst</b>ead <b>o</b>f <b>trai</b>ning <b>fr</b>om <b>scra</b>tch (<b>nee</b>ds <b>f</b>ar <b>le</b>ss <b>da</b>ta <b>a</b>nd <b>ti</b>me).
- **Sample data** <b>f</b>or <b>experi</b>ments <b>bef</b>ore <b>runn</b>ing <b>o</b>n <b>every</b>thing.
- **SageMaker Training Plans** / <b>rese</b>rved <b>capa</b>city <b>f</b>or <b>lar</b>ge GPU <b>jo</b>bs.
- **Efficient input modes** (FastFile/<b>Pi</b>pe/FSx).

**Exam traps:**
- "<b>Red</b>uce <b>trai</b>ning <b>co</b>st <b>f</b>or <b>a</b> <b>fau</b>lt-<b>tole</b>rant <b>j</b>ob" → **Managed Spot Training + checkpointing**.
- "<b>G</b>et <b>go</b>od <b>mod</b>el <b>fas</b>ter <b>wi</b>th <b>few</b>er <b>tun</b>ing <b>jo</b>bs" → **Bayesian/Hyperband AMT + early stopping**.
- "<b>Lit</b>tle <b>labe</b>led <b>da</b>ta" → **transfer learning**.

### AI model performance vs latency vs cost (skill 2.1.7) 🆕 `[also: AIP]`

**What it is.** <b>F</b>or <b>gener</b>ative <b>mod</b>els <b>y</b>ou <b>p</b>ay **per token** (<b>inp</b>ut <b>tok</b>ens <b>y</b>ou <b>se</b>nd + <b>out</b>put <b>tok</b>ens <b>i</b>t <b>wri</b>tes) <b>a</b>nd <b>wa</b>it <b>whi</b>le <b>i</b>t <b>gener</b>ates <b>o</b>ne <b>tok</b>en <b>a</b>t <b>a</b> <b>ti</b>me. <b>S</b>o <b>co</b>st <b>a</b>nd <b>late</b>ncy <b>bo</b>th <b>gr</b>ow <b>wi</b>th <b>pro</b>mpt <b>len</b>gth, <b>ans</b>wer <b>len</b>gth <b>a</b>nd <b>mod</b>el <b>si</b>ze. <b>Th</b>is <b>ski</b>ll <b>i</b>s <b>know</b>ing <b>t</b>he <b>kno</b>bs.

**Why output costs more.** <b>Out</b>put <b>tok</b>ens <b>a</b>re <b>pri</b>ced <b>hig</b>her <b>th</b>an <b>inp</b>ut <b>tok</b>ens, <b>a</b>nd <b>ea</b>ch <b>out</b>put <b>tok</b>en <b>mu</b>st <b>b</b>e <b>gener</b>ated <b>sequen</b>tially, <b>s</b>o <b>lo</b>ng <b>answ</b>ers <b>a</b>re <b>sl</b>ow *<b>a</b>nd* <b>expen</b>sive.

| <b>Lev</b>er | <b>Eff</b>ect |
|---|---|
| <b>Smal</b>ler/<b>fas</b>ter <b>mod</b>el (<b>No</b>va <b>Mic</b>ro/<b>Li</b>te, <b>Hai</b>ku-<b>cla</b>ss), <b>distil</b>lation | <b>Low</b>er <b>late</b>ncy <b>a</b>nd <b>co</b>st; <b>poss</b>ible <b>qual</b>ity <b>lo</b>ss |
| <b>Pro</b>mpt <b>len</b>gth (<b>shor</b>ter <b>prom</b>pts, <b>few</b>er <b>f</b>ew-<b>sh</b>ot <b>exam</b>ples, <b>few</b>er <b>retri</b>eved <b>chu</b>nks) | <b>Few</b>er <b>inp</b>ut <b>tok</b>ens → <b>low</b>er <b>co</b>st/<b>late</b>ncy |
| `maxTokens`, <b>conc</b>ise <b>out</b>put <b>instru</b>ctions | <b>Few</b>er <b>out</b>put <b>tok</b>ens (<b>out</b>put <b>tok</b>ens <b>a</b>re <b>pric</b>ier) |
| **Prompt caching** | <b>Reu</b>se <b>lo</b>ng <b>sta</b>tic <b>pref</b>ixes (<b>e</b>.<b>g</b>., <b>a</b> <b>b</b>ig <b>sys</b>tem <b>pro</b>mpt) <b>inst</b>ead <b>o</b>f <b>reproc</b>essing <b>th</b>em <b>ea</b>ch <b>ca</b>ll → <b>low</b>er <b>late</b>ncy/<b>co</b>st |
| **Streaming** | <b>Wor</b>ds <b>app</b>ear <b>a</b>s <b>th</b>ey <b>a</b>re <b>gener</b>ated: <b>bet</b>ter <b>perce</b>ived <b>late</b>ncy (<b>ti</b>me <b>t</b>o <b>fir</b>st <b>tok</b>en) |
| **Batch inference** | <b>Sub</b>mit <b>ma</b>ny <b>requ</b>ests <b>a</b>s <b>o</b>ne <b>asynch</b>ronous <b>j</b>ob; ~50% <b>chea</b>per <b>f</b>or <b>n</b>on-<b>re</b>al-<b>ti</b>me <b>workl</b>oads |
| **Provisioned Throughput** | <b>Rese</b>rve <b>mod</b>el <b>capa</b>city: <b>guara</b>nteed <b>throu</b>ghput/<b>late</b>ncy <b>f</b>or <b>ste</b>ady <b>hi</b>gh <b>vol</b>ume (<b>commi</b>tment) |
| **Latency-optimized inference** | <b>Fas</b>ter <b>respo</b>nses <b>f</b>or <b>suppo</b>rted <b>mod</b>els (<b>prem</b>ium) |
| **Cross-Region inference profiles** | <b>Spr</b>ead <b>requ</b>ests <b>acr</b>oss <b>Regi</b>ons: <b>hig</b>her <b>throu</b>ghput/<b>availa</b>bility |
| **Intelligent Prompt Routing** | <b>Chea</b>per <b>mod</b>el <b>f</b>or <b>ea</b>sy <b>prom</b>pts |
| <b>Sema</b>ntic <b>cach</b>ing (<b>cac</b>he <b>answ</b>ers <b>t</b>o <b>simi</b>lar <b>quest</b>ions) | <b>Avo</b>id <b>repe</b>ated <b>infer</b>ence |
| <b>Se</b>lf-<b>host</b>ing <b>o</b>n SageMaker (<b>Infer</b>entia/GPU, [<b>quanti</b>zation](00-ml-basics.md#model-compression)) | <b>Cont</b>rol <b>a</b>t <b>ste</b>ady <b>hi</b>gh <b>vol</b>ume; <b>operat</b>ional <b>bur</b>den |

**Exam traps:**
- "<b>Red</b>uce <b>co</b>st <b>o</b>f <b>a</b> <b>supp</b>ort <b>b</b>ot <b>who</b>se <b>prom</b>pts <b>sha</b>re <b>a</b> <b>lo</b>ng <b>sys</b>tem <b>pro</b>mpt" → **prompt caching**.
- "<b>Nigh</b>tly <b>summari</b>zation <b>o</b>f 1M <b>tick</b>ets" → **batch inference**.
- "<b>Use</b>rs <b>comp</b>lain <b>respo</b>nses <b>fe</b>el <b>sl</b>ow" → **streaming**/<b>smal</b>ler <b>mod</b>el.

### Applying AWS AI services (skill 2.1.8) `[also: AIF]`

**What it is.** <b>The</b>se <b>a</b>re <b>p</b>re-<b>trai</b>ned, <b>ta</b>sk-<b>spec</b>ific APIs: <b>y</b>ou <b>se</b>nd <b>a</b>n <b>ima</b>ge, <b>docu</b>ment, <b>aud</b>io <b>o</b>r <b>te</b>xt <b>a</b>nd <b>g</b>et <b>struc</b>tured <b>resu</b>lts. <b>N</b>o <b>mod</b>el <b>trai</b>ning, <b>n</b>o <b>serv</b>ers. <b>T</b>he <b>ex</b>am <b>as</b>ks <b>y</b>ou <b>t</b>o <b>mat</b>ch <b>a</b> <b>busi</b>ness <b>prob</b>lem <b>t</b>o <b>t</b>he <b>rig</b>ht <b>serv</b>ice.

| <b>Serv</b>ice | <b>Busi</b>ness <b>prob</b>lem |
|---|---|
| **Amazon Textract** | <b>Extr</b>act <b>prin</b>ted/<b>handwr</b>itten <b>te</b>xt, **forms (key-value)**, **tables**, <b>quer</b>ies ("<b>Wh</b>at <b>i</b>s <b>t</b>he <b>invo</b>ice <b>tot</b>al?"), **AnalyzeExpense** (<b>invo</b>ices/<b>rece</b>ipts), **AnalyzeID** (IDs), **AnalyzeLending**; <b>sy</b>nc <b>f</b>or <b>sin</b>gle <b>pag</b>es, <b>asy</b>nc <b>f</b>or <b>mul</b>ti-<b>pa</b>ge PDFs |
| **Amazon Rekognition** | <b>Ima</b>ge/<b>vid</b>eo: <b>lab</b>els, <b>fac</b>es (<b>det</b>ect, <b>comp</b>are, <b>sea</b>rch <b>collec</b>tions), <b>celebr</b>ities, **text in images**, **content moderation**, <b>Pers</b>onal <b>Prote</b>ctive <b>Equip</b>ment (PPE) <b>detec</b>tion, **Custom Labels** (<b>tra</b>in <b>cus</b>tom <b>ima</b>ge <b>classi</b>fiers/<b>detec</b>tors <b>wi</b>th <b>f</b>ew <b>hund</b>red <b>ima</b>ges), <b>fa</b>ce <b>live</b>ness, <b>strea</b>ming <b>vid</b>eo <b>eve</b>nts |
| **Amazon Comprehend** | NLP: <b>senti</b>ment, <b>enti</b>ties, <b>k</b>ey <b>phra</b>ses, <b>lang</b>uage, <b>syn</b>tax, <b>top</b>ics, **Personally Identifiable Information (PII) detection/redaction**, <b>toxi</b>city, **custom classification** <b>a</b>nd **custom entity recognition**; <b>re</b>al-<b>ti</b>me <b>endpo</b>ints <b>o</b>r <b>asy</b>nc <b>bat</b>ch |
| **Amazon Comprehend Medical** | <b>Medi</b>cal <b>enti</b>ties, <b>relatio</b>nships, <b>Prote</b>cted <b>Hea</b>lth <b>Inform</b>ation (PHI), <b>onto</b>logy <b>link</b>ing (<b>Interna</b>tional <b>Classif</b>ication <b>o</b>f <b>Dise</b>ases, 10th <b>revi</b>sion [ICD-10], RxNorm, SNOMED) |
| **Amazon Transcribe** | <b>Spe</b>ech-<b>t</b>o-<b>te</b>xt: <b>bat</b>ch/<b>strea</b>ming, <b>spea</b>ker <b>diariz</b>ation (<b>w</b>ho <b>spo</b>ke <b>wh</b>en), **custom vocabulary**/<b>cus</b>tom <b>lang</b>uage <b>mod</b>els, PII [<b>redac</b>tion](00-ml-basics.md#masking-redaction-and-anonymization), **Call Analytics**, **Transcribe Medical** |
| **Amazon Translate** | <b>Neu</b>ral <b>transl</b>ation; **custom terminology** (<b>for</b>ce <b>spec</b>ific <b>te</b>rm <b>transl</b>ations), <b>para</b>llel <b>da</b>ta (<b>act</b>ive <b>cus</b>tom <b>transl</b>ation), <b>bat</b>ch |
| **Amazon Polly** | <b>Te</b>xt-<b>t</b>o-<b>spe</b>ech, <b>neu</b>ral/<b>gener</b>ative <b>voi</b>ces, <b>Spe</b>ech <b>Synth</b>esis <b>Mar</b>kup <b>Lang</b>uage (SSML) <b>t</b>o <b>cont</b>rol <b>pronunc</b>iation, <b>lexi</b>cons |
| **Amazon Lex** | <b>Chat</b>bots/<b>voi</b>ce <b>bo</b>ts: *<b>inte</b>nts* (<b>wh</b>at <b>t</b>he <b>us</b>er <b>wan</b>ts), *<b>slo</b>ts* (<b>deta</b>ils <b>nee</b>ded, <b>li</b>ke <b>a</b> <b>da</b>te), <b>fulfil</b>lment <b>Lam</b>bda; <b>gener</b>ative AI <b>feat</b>ures |
| **Amazon Personalize** | <b>Recommen</b>dations (<b>us</b>er <b>personal</b>ization, <b>simi</b>lar <b>ite</b>ms, <b>person</b>alized <b>rank</b>ing, <b>tren</b>ding), <b>re</b>al-<b>ti</b>me <b>a</b>nd <b>bat</b>ch, <b>us</b>er <b>segmen</b>tation |
| **Amazon CodeGuru** | <b>Co</b>de <b>revi</b>ews/<b>secu</b>rity <b>scan</b>ning (<b>Revi</b>ewer), <b>runt</b>ime <b>profi</b>ling (<b>Prof</b>iler); CodeGuru <b>Secu</b>rity <b>end</b>ed <b>Nove</b>mber 2025 |
| **Amazon DevOps Guru** | ML-<b>dete</b>cted <b>operat</b>ional <b>anoma</b>lies <b>a</b>nd <b>insi</b>ghts (<b>in</b>cl. <b>Relat</b>ional <b>Data</b>base <b>Serv</b>ice [RDS]) |
| **AWS HealthLake** | <b>Fa</b>st <b>Healt</b>hcare <b>Interope</b>rability <b>Resou</b>rces (FHIR) <b>da</b>ta <b>sto</b>re <b>wi</b>th <b>medi</b>cal NLP |
| **Kinesis Video Streams** | <b>Vid</b>eo <b>inges</b>tion <b>f</b>or ML |

**Exam traps:**
- "<b>Clas</b>sify <b>supp</b>ort <b>tick</b>ets <b>in</b>to <b>o</b>ur 20 <b>cus</b>tom <b>categ</b>ories <b>with</b>out <b>buil</b>ding <b>a</b> <b>mod</b>el" → **Comprehend custom classification**.
- "<b>Det</b>ect <b>o</b>ur <b>prod</b>uct <b>log</b>os <b>i</b>n <b>ima</b>ges <b>wi</b>th <b>f</b>ew <b>trai</b>ning <b>ima</b>ges" → **Rekognition Custom Labels**.
- "<b>Recommen</b>dations <b>fr</b>om <b>us</b>er <b>intera</b>ction <b>da</b>ta" → **Personalize**.
- "<b>Indu</b>stry-<b>spec</b>ific <b>ter</b>ms <b>transc</b>ribed <b>wron</b>gly" → **Transcribe custom vocabulary**.

---

## Task 2.2: Train, fine-tune and customize models

> **Why this task exists.** <b>On</b>ce <b>y</b>ou <b>ha</b>ve <b>cho</b>sen <b>t</b>o <b>bui</b>ld, <b>y</b>ou <b>mu</b>st <b>actu</b>ally <b>tra</b>in: <b>pi</b>ck <b>a</b>n <b>algor</b>ithm, <b>r</b>un <b>t</b>he <b>trai</b>ning <b>j</b>ob, <b>tu</b>ne <b>i</b>t, <b>ma</b>ke <b>i</b>t <b>fa</b>st <b>a</b>nd <b>che</b>ap, <b>a</b>nd <b>st</b>op <b>i</b>t <b>fr</b>om <b>lear</b>ning <b>t</b>he <b>wro</b>ng <b>less</b>ons.

### SageMaker AI built-in algorithms and common libraries (skill 2.2.1) `[also: AIF]`

**What it is.** **Amazon SageMaker AI** <b>i</b>s AWS's <b>mana</b>ged ML <b>plat</b>form. <b>I</b>t <b>shi</b>ps <b>a</b> <b>s</b>et <b>o</b>f **built-in algorithms**: <b>rea</b>dy-<b>ma</b>de, <b>optim</b>ized <b>trai</b>ning <b>reci</b>pes <b>y</b>ou <b>u</b>se <b>b</b>y <b>nam</b>ing <b>th</b>em <b>a</b>nd <b>poin</b>ting <b>a</b>t <b>yo</b>ur <b>da</b>ta <b>i</b>n S3. <b>N</b>o <b>algor</b>ithm <b>co</b>de <b>t</b>o <b>wri</b>te. <b>Ea</b>ch <b>i</b>s <b>bui</b>lt <b>f</b>or <b>a</b> <b>prob</b>lem <b>ty</b>pe. <b>T</b>he <b>ex</b>am <b>i</b>s <b>mos</b>tly "<b>whi</b>ch <b>algor</b>ithm <b>f</b>or <b>whi</b>ch <b>prob</b>lem".

**Problem types in one line each:** *<b>super</b>vised* = <b>lea</b>rn <b>fr</b>om <b>labe</b>led <b>exam</b>ples (<b>classif</b>ication <b>pred</b>icts <b>a</b> <b>cate</b>gory; <b>regre</b>ssion <b>pred</b>icts <b>a</b> <b>num</b>ber); *<b>unsupe</b>rvised* = <b>fi</b>nd <b>struc</b>ture <b>with</b>out <b>lab</b>els (<b>clust</b>ering, <b>anoma</b>lies, <b>top</b>ics).

| <b>Algor</b>ithm | <b>Ty</b>pe | <b>Not</b>es / <b>inp</b>uts |
|---|---|---|
| **XGBoost** | <b>Super</b>vised (<b>classif</b>ication/<b>regre</b>ssion/<b>rank</b>ing) | <b>Grad</b>ient-<b>boos</b>ted <b>tre</b>es (<b>ma</b>ny <b>sma</b>ll <b>deci</b>sion <b>tre</b>es, <b>ea</b>ch <b>corre</b>cting <b>t</b>he <b>prev</b>ious <b>on</b>es' <b>err</b>ors); <b>Com</b>ma-<b>Separ</b>ated <b>Val</b>ues [CSV] (<b>lab</b>el <b>fir</b>st, <b>n</b>o <b>hea</b>der), LibSVM, [<b>Parq</b>uet](00-ml-basics.md#file-formats), RecordIO; CPU <b>o</b>r GPU; <b>hyperpar</b>ameters `num_round`, `max_depth`, `eta`, `subsample`, `colsample_bytree`, `objective`, `eval_metric`, `scale_pos_weight` |
| **Linear Learner** | <b>Super</b>vised (<b>bin</b>ary/<b>multi</b>class/<b>regre</b>ssion) | <b>Norma</b>lizes <b>da</b>ta; <b>tun</b>es <b>mult</b>iple <b>mod</b>els <b>i</b>n <b>para</b>llel; RecordIO/CSV |
| **K-Nearest Neighbors (k-NN)** | <b>Super</b>vised (<b>classif</b>ication/<b>regre</b>ssion) | <b>Pred</b>icts <b>fr</b>om <b>t</b>he <b>clos</b>est <b>trai</b>ning <b>exam</b>ples; <b>ind</b>ex-<b>bas</b>ed; <b>dimen</b>sion <b>reduc</b>tion <b>opt</b>ion |
| **Factorization Machines** | <b>Super</b>vised (<b>spa</b>rse <b>da</b>ta: <b>mos</b>tly-<b>ze</b>ro <b>tab</b>les <b>li</b>ke <b>us</b>er × <b>it</b>em <b>cli</b>cks) | <b>Recommen</b>dations/<b>cli</b>ck <b>predi</b>ction; RecordIO-<b>prot</b>obuf <b>wi</b>th Float32 |
| **DeepAR** | <b>Super</b>vised (<b>ti</b>me <b>ser</b>ies <b>foreca</b>sting) | <b>Recur</b>rent <b>Neu</b>ral <b>Netw</b>ork (RNN); <b>tra</b>ins <b>acr</b>oss <b>ma</b>ny <b>rela</b>ted <b>ser</b>ies; <b>probabi</b>listic <b>forec</b>asts (<b>ran</b>ges, <b>n</b>ot <b>sin</b>gle <b>numb</b>ers); JavaScript <b>Obj</b>ect <b>Nota</b>tion (JSON) <b>Lin</b>es |
| **Object2Vec** | <b>Embed</b>dings <b>o</b>f <b>pai</b>rs (<b>sent</b>ence, <b>us</b>er-<b>it</b>em) | <b>Lea</b>rns <b>vect</b>ors <b>th</b>at <b>capt</b>ure <b>h</b>ow <b>t</b>wo <b>thi</b>ngs <b>rel</b>ate |
| **BlazingText** | Word2Vec <b>embed</b>dings / <b>te</b>xt <b>classif</b>ication | <b>Ve</b>ry <b>fa</b>st; <b>super</b>vised <b>a</b>nd <b>unsupe</b>rvised <b>mod</b>es |
| **Sequence-to-Sequence** | <b>Transl</b>ation/<b>summari</b>zation (<b>leg</b>acy) | |
| **Image Classification**, **Object Detection**, **Semantic Segmentation** | <b>Comp</b>uter <b>vis</b>ion | <b>Clas</b>sify <b>a</b> <b>who</b>le <b>ima</b>ge / <b>fi</b>nd <b>a</b>nd <b>b</b>ox <b>obje</b>cts / <b>lab</b>el <b>eve</b>ry <b>pix</b>el; MXNet/TensorFlow <b>vari</b>ants; GPU; RecordIO <b>o</b>r <b>ima</b>ge + <b>augme</b>nted <b>mani</b>fest; <b>tran</b>sfer <b>lear</b>ning |
| **K-Means** | <b>Unsupe</b>rvised <b>clust</b>ering | <b>Spec</b>ify `k` (<b>num</b>ber <b>o</b>f <b>gro</b>ups); <b>sca</b>le <b>feat</b>ures |
| **Principal Component Analysis (PCA)** | <b>Unsupe</b>rvised [<b>dimensi</b>onality <b>reduc</b>tion](00-ml-basics.md#feature-selection-and-dimensionality-reduction) | <b>Regu</b>lar <b>v</b>s <b>rando</b>mized <b>mo</b>de |
| **Random Cut Forest (RCF)** | <b>Unsupe</b>rvised <b>anom</b>aly <b>detec</b>tion | <b>Anom</b>aly <b>sco</b>res; <b>strea</b>ming/<b>ti</b>me <b>ser</b>ies |
| **IP Insights** | <b>Unsupe</b>rvised | <b>Lea</b>rns IP ↔ <b>ent</b>ity <b>associ</b>ations; <b>fla</b>gs <b>anoma</b>lous <b>log</b>ins |
| **Latent Dirichlet Allocation (LDA)**, **Neural Topic Model (NTM)** | <b>Unsupe</b>rvised <b>top</b>ic <b>mode</b>ling | <b>Disco</b>vers <b>the</b>mes <b>i</b>n <b>a</b> <b>pi</b>le <b>o</b>f <b>docum</b>ents |
| **TabTransformer, AutoGluon-Tabular, CatBoost, LightGBM** | <b>Tabu</b>lar (JumpStart <b>bui</b>lt-<b>i</b>ns) | |

**Common libraries/frameworks** (<b>preb</b>uilt SageMaker <b>conta</b>iners): **scikit-learn**, **XGBoost**, **PyTorch**, **TensorFlow**, **Hugging Face Transformers**, MXNet (<b>leg</b>acy), <b>Spa</b>rk ML; **Deep Learning Containers**.

**Anatomy of a training job** (<b>wh</b>at <b>y</b>ou <b>confi</b>gure <b>wh</b>en <b>y</b>ou <b>sta</b>rt <b>o</b>ne):
- <b>Algor</b>ithm <b>o</b>r <b>conta</b>iner <b>ima</b>ge (<b>a</b> <b>pack</b>aged <b>runt</b>ime).
- <b>Inp</b>ut <b>chan</b>nels (`train`, `validation`) <b>fr</b>om S3/FSx/<b>Elas</b>tic <b>Fi</b>le <b>Sys</b>tem (EFS).
- **Output path**: <b>t</b>he <b>mod</b>el <b>arti</b>fact `model.tar.gz` <b>i</b>s <b>sav</b>ed <b>t</b>o S3.
- **Instance type/count** <b>a</b>nd <b>vol</b>ume <b>si</b>ze.
- <b>Stop</b>ping <b>condi</b>tion (`MaxRuntimeInSeconds`).
- <b>Hyperpar</b>ameters.
- <b>Iden</b>tity <b>a</b>nd <b>Acc</b>ess <b>Manag</b>ement (IAM) <b>execu</b>tion <b>ro</b>le (<b>t</b>he <b>permis</b>sions <b>t</b>he <b>j</b>ob <b>ru</b>ns <b>wi</b>th).
- <b>Virt</b>ual <b>Priv</b>ate <b>Clo</b>ud (VPC) <b>con</b>fig (<b>netw</b>ork <b>isola</b>tion).
- <b>Sp</b>ot <b>sett</b>ings <b>a</b>nd <b>checkp</b>oints.
- <b>Metr</b>ics <b>defini</b>tions (<b>reg</b>ex <b>patt</b>erns <b>th</b>at <b>pu</b>ll <b>metr</b>ics <b>o</b>ut <b>o</b>f <b>t</b>he <b>lo</b>gs) → CloudWatch.

**Exam traps:**
- "<b>Bui</b>lt-<b>i</b>n <b>algor</b>ithm <b>f</b>or <b>cli</b>ck-<b>thro</b>ugh <b>predi</b>ction <b>o</b>n <b>spa</b>rse <b>da</b>ta" → **Factorization Machines**.
- "<b>Det</b>ect <b>unus</b>ual <b>log</b>in IP <b>addre</b>sses (IPs)" → **IP Insights**.
- "<b>Top</b>ic <b>disco</b>very" → **LDA/NTM**.
- "<b>Wo</b>rd <b>embed</b>dings <b>fa</b>st" → **BlazingText**.

### Script mode with supported frameworks (skill 2.2.2)

**What it is.** <b>Wh</b>en <b>n</b>o <b>bui</b>lt-<b>i</b>n <b>algor</b>ithm <b>fi</b>ts, <b>y</b>ou <b>wri</b>te <b>yo</b>ur <b>o</b>wn <b>trai</b>ning <b>co</b>de <b>b</b>ut <b>sti</b>ll <b>l</b>et AWS <b>r</b>un <b>i</b>t. **Script mode** <b>mea</b>ns: <b>y</b>ou <b>sup</b>ply <b>a</b> <b>Pyt</b>hon **training script** (<b>e</b>.<b>g</b>., `train.py`), <b>a</b>nd SageMaker <b>ru</b>ns <b>i</b>t <b>ins</b>ide <b>a</b>n **AWS-managed framework container** (PyTorch, TensorFlow, <b>sci</b>kit-<b>lea</b>rn, XGBoost, <b>Hugg</b>ing <b>Fa</b>ce) <b>th</b>at <b>alre</b>ady <b>h</b>as <b>t</b>he <b>frame</b>work <b>insta</b>lled. <b>Y</b>ou <b>nev</b>er <b>bui</b>ld <b>a</b> <b>Doc</b>ker <b>ima</b>ge.

**How you launch it.** <b>Wi</b>th <b>t</b>he SageMaker <b>Pyt</b>hon <b>Soft</b>ware <b>Develo</b>pment <b>K</b>it (SDK):

`PyTorch(entry_point="train.py", source_dir="src", role=role, framework_version="2.x", py_version="py3x", instance_type="ml.g5.xlarge", instance_count=1, hyperparameters={...}, distribution={...})` → `.fit({"train": "s3://..."})`

- `entry_point` = <b>yo</b>ur <b>scr</b>ipt; `source_dir` = <b>fol</b>der <b>o</b>f <b>co</b>de; <b>a</b> `requirements.txt` <b>i</b>n `source_dir` <b>inst</b>alls <b>ext</b>ra <b>pack</b>ages.
- <b>T</b>he <b>new</b>er SDK's **ModelTrainer** <b>cla</b>ss <b>off</b>ers <b>a</b> <b>simpl</b>ified <b>inter</b>face.

**What your script sees inside the container (the contract):**
- <b>Hyperpar</b>ameters <b>arr</b>ive <b>a</b>s <b>comm</b>and-<b>li</b>ne <b>argum</b>ents.
- <b>Enviro</b>nment <b>varia</b>bles <b>te</b>ll <b>y</b>ou <b>whe</b>re <b>thi</b>ngs <b>a</b>re: **`SM_CHANNEL_TRAIN`** (<b>loc</b>al <b>pa</b>th <b>o</b>f <b>t</b>he `train` <b>chan</b>nel, `/opt/ml/input/data/train`), **`SM_MODEL_DIR`** (`/opt/ml/model`; <b>what</b>ever <b>y</b>ou <b>sa</b>ve <b>he</b>re <b>i</b>s <b>uplo</b>aded <b>t</b>o S3 <b>a</b>s `model.tar.gz` <b>a</b>t <b>t</b>he <b>e</b>nd), `SM_OUTPUT_DATA_DIR`, `SM_NUM_GPUS`, `SM_HOSTS`, `SM_CURRENT_HOST`.
- <b>Checkp</b>oints <b>writ</b>ten <b>t</b>o `/opt/ml/checkpoints` <b>a</b>re <b>syn</b>ced <b>t</b>o S3.

**Developer-speed features:**
- **Local mode** (`instance_type="local"`): <b>r</b>un <b>t</b>he <b>j</b>ob <b>o</b>n <b>yo</b>ur <b>o</b>wn <b>mach</b>ine/<b>note</b>book <b>t</b>o <b>deb</b>ug.
- **Warm pools** (`keep_alive_period_in_seconds`): <b>ke</b>ep <b>insta</b>nces <b>ali</b>ve <b>betw</b>een <b>jo</b>bs <b>s</b>o <b>t</b>he <b>ne</b>xt <b>r</b>un <b>sta</b>rts <b>insta</b>ntly (<b>fa</b>st <b>itera</b>tion).
- **@remote decorator**: <b>tu</b>rn <b>a</b> <b>loc</b>al <b>Pyt</b>hon <b>func</b>tion <b>in</b>to <b>a</b> SageMaker <b>trai</b>ning <b>j</b>ob.

**When to bring your own container (BYOC):** <b>wh</b>en <b>yo</b>ur <b>frame</b>work <b>o</b>r <b>sys</b>tem <b>libra</b>ries <b>ar</b>en't <b>suppo</b>rted. <b>Y</b>ou <b>bui</b>ld <b>a</b> <b>cus</b>tom <b>ima</b>ge, <b>sto</b>re <b>i</b>t <b>i</b>n <b>Elas</b>tic <b>Conta</b>iner <b>Regi</b>stry (ECR), <b>a</b>nd <b>imple</b>ment <b>t</b>he `/opt/ml` <b>cont</b>ract (<b>t</b>he <b>fol</b>der <b>lay</b>out <b>abo</b>ve).

**Exam traps:**
- "<b>Reu</b>se <b>exis</b>ting PyTorch <b>trai</b>ning <b>co</b>de <b>wi</b>th <b>mini</b>mal <b>chan</b>ges" → **script mode**.
- "<b>Iter</b>ate <b>quic</b>kly <b>with</b>out <b>wait</b>ing <b>f</b>or <b>inst</b>ance <b>provis</b>ioning" → **warm pools/local mode**.

### Hyperparameter optimization: SageMaker Automatic Model Tuning (skill 2.2.3)

**What hyperparameters are.** *<b>Param</b>eters* <b>a</b>re <b>wh</b>at <b>t</b>he <b>mod</b>el <b>lea</b>rns (<b>weig</b>hts). **Hyperparameters** <b>a</b>re <b>t</b>he <b>sett</b>ings *<b>y</b>ou* <b>cho</b>ose <b>bef</b>ore <b>trai</b>ning (<b>lear</b>ning <b>ra</b>te, <b>tr</b>ee <b>dep</b>th, <b>num</b>ber <b>o</b>f <b>epo</b>chs). <b>Go</b>od <b>val</b>ues <b>cha</b>nge <b>accu</b>racy <b>a</b> <b>l</b>ot, <b>a</b>nd <b>nob</b>ody <b>c</b>an <b>gue</b>ss <b>th</b>em. **Automatic Model Tuning (AMT)** <b>autom</b>ates <b>t</b>he <b>sea</b>rch: <b>i</b>t <b>laun</b>ches <b>ma</b>ny <b>trai</b>ning <b>jo</b>bs <b>wi</b>th <b>diffe</b>rent <b>sett</b>ings <b>a</b>nd <b>kee</b>ps <b>t</b>he <b>be</b>st.

**How it works.** <b>Y</b>ou <b>def</b>ine:
- <b>A</b>n **objective metric** (<b>e</b>.<b>g</b>., `validation:auc` <b>t</b>o <b>maxi</b>mize, `validation:rmse` <b>t</b>o <b>mini</b>mize).
- <b>Hyperpa</b>rameter **ranges**: <b>conti</b>nuous, <b>inte</b>ger, <b>o</b>r <b>catego</b>rical. <b>U</b>se **linear vs logarithmic scaling**: <b>l</b>og <b>scal</b>ing <b>f</b>or <b>val</b>ues <b>span</b>ning <b>ord</b>ers <b>o</b>f <b>magni</b>tude (<b>a</b> <b>lear</b>ning <b>ra</b>te <b>betw</b>een 0.0001 <b>a</b>nd 0.1: <b>lin</b>ear <b>wou</b>ld <b>sam</b>ple <b>mos</b>tly 0.01–0.1, <b>l</b>og <b>samp</b>les <b>ea</b>ch <b>dec</b>ade <b>eve</b>nly).
- **Max training jobs** <b>a</b>nd **max parallel jobs**.
- <b>A</b> **strategy**:
  - **Bayesian** (<b>defa</b>ult): <b>bui</b>lds <b>a</b> <b>mod</b>el <b>o</b>f "<b>whi</b>ch <b>sett</b>ings <b>ga</b>ve <b>go</b>od <b>resu</b>lts" <b>a</b>nd <b>pic</b>ks <b>promi</b>sing <b>ne</b>xt <b>on</b>es. <b>I</b>t <b>lea</b>rns <b>fr</b>om <b>prev</b>ious <b>resu</b>lts, <b>s</b>o <b>few</b>er <b>para</b>llel <b>jo</b>bs <b>ma</b>ke <b>i</b>t <b>wo</b>rk <b>bet</b>ter (<b>i</b>t <b>nee</b>ds <b>resu</b>lts <b>t</b>o <b>lea</b>rn <b>fr</b>om).
  - **Random**: <b>pic</b>ks <b>sett</b>ings <b>a</b>t <b>ran</b>dom; <b>jo</b>bs <b>a</b>re <b>ful</b>ly <b>indepe</b>ndent <b>s</b>o <b>every</b>thing <b>c</b>an <b>r</b>un <b>i</b>n <b>para</b>llel; <b>sim</b>ple.
  - **Grid**: <b>tri</b>es <b>eve</b>ry <b>combin</b>ation; <b>catego</b>rical <b>on</b>ly; <b>exhau</b>stive.
  - **Hyperband** (<b>mul</b>ti-<b>fide</b>lity): <b>sta</b>rts <b>ma</b>ny <b>configu</b>rations <b>wi</b>th <b>sma</b>ll <b>budg</b>ets <b>a</b>nd <b>sto</b>ps <b>po</b>or <b>on</b>es <b>ear</b>ly; <b>fast</b>est <b>f</b>or <b>de</b>ep <b>lear</b>ning <b>wi</b>th <b>ma</b>ny <b>epo</b>chs.

**More features:**
- **Early stopping** <b>o</b>f <b>underper</b>forming <b>trai</b>ning <b>jo</b>bs (`TrainingJobEarlyStoppingType=Auto`).
- **Warm start**: <b>reu</b>se <b>prev</b>ious <b>tun</b>ing <b>resu</b>lts (<b>ident</b>ical <b>da</b>ta <b>a</b>nd <b>algor</b>ithm, <b>o</b>r <b>tran</b>sfer <b>lear</b>ning).
- **Autotune**: SageMaker <b>pic</b>ks <b>ran</b>ges <b>f</b>or <b>y</b>ou.
- **Completion criteria**: <b>tar</b>get <b>objec</b>tive <b>val</b>ue, <b>o</b>r <b>n</b>o <b>improv</b>ement.

**Best practices:** <b>tu</b>ne <b>a</b> <b>f</b>ew <b>mo</b>st <b>impac</b>tful <b>hyperpar</b>ameters, <b>u</b>se <b>sens</b>ible <b>ran</b>ges, <b>l</b>og <b>scal</b>ing <b>f</b>or <b>lear</b>ning <b>ra</b>te/<b>regular</b>ization, <b>lim</b>it <b>parall</b>elism <b>f</b>or <b>Baye</b>sian.

**Exam traps:**
- "<b>Fi</b>nd <b>be</b>st <b>lear</b>ning <b>ra</b>te <b>betw</b>een 0.0001 <b>a</b>nd 0.1" → **logarithmic scaling**.
- "<b>Red</b>uce <b>tun</b>ing <b>co</b>st" → **Bayesian/Hyperband + early stopping + warm start**.
- "<b>Mu</b>st <b>r</b>un <b>a</b>ll <b>jo</b>bs <b>i</b>n <b>para</b>llel <b>quic</b>kly" → **random search**.

### Reducing training time (skill 2.2.4)

**What it is.** <b>Trai</b>ning <b>b</b>ig <b>mod</b>els <b>c</b>an <b>ta</b>ke <b>da</b>ys. <b>Spee</b>ding <b>i</b>t <b>u</b>p <b>usua</b>lly <b>mea</b>ns (<b>a</b>) <b>n</b>ot <b>wast</b>ing <b>ti</b>me <b>o</b>n <b>unne</b>eded <b>pas</b>ses (<b>ear</b>ly <b>stop</b>ping), (<b>b</b>) <b>usi</b>ng <b>ma</b>ny <b>mach</b>ines <b>a</b>t <b>on</b>ce (<b>distri</b>buted <b>trai</b>ning), <b>o</b>r (<b>c</b>) <b>remo</b>ving <b>bottle</b>necks.

**Early stopping:** <b>st</b>op <b>wh</b>en <b>t</b>he [<b>valid</b>ation](00-ml-basics.md#training-validation-and-test-sets) <b>met</b>ric <b>sto</b>ps <b>impro</b>ving (<b>frame</b>work <b>callb</b>acks; <b>bui</b>lt-<b>i</b>n <b>algor</b>ithms' <b>ear</b>ly <b>stop</b>ping <b>param</b>eters; AMT <b>ear</b>ly <b>stop</b>ping). <b>I</b>t <b>al</b>so <b>gua</b>rds <b>agai</b>nst <b>overfi</b>tting.

**Distributed training (two flavors):**
- **Data parallelism**: <b>eve</b>ry GPU <b>hol</b>ds <b>a</b> *<b>fu</b>ll <b>co</b>py* <b>o</b>f <b>t</b>he <b>mod</b>el <b>a</b>nd <b>proce</b>sses <b>a</b> *<b>diffe</b>rent <b>sli</b>ce <b>o</b>f <b>ea</b>ch <b>bat</b>ch*. <b>Aft</b>er <b>ea</b>ch <b>st</b>ep <b>th</b>ey <b>comb</b>ine (**all-reduce**) <b>the</b>ir <b>gradi</b>ents (<b>t</b>he "<b>h</b>ow <b>t</b>o <b>adj</b>ust <b>t</b>he <b>weig</b>hts" <b>sign</b>als) <b>s</b>o <b>a</b>ll <b>cop</b>ies <b>st</b>ay <b>ident</b>ical. <b>U</b>se <b>wh</b>en <b>t</b>he *<b>data</b>set <b>i</b>s <b>lar</b>ge*. <b>Too</b>ls: **SageMaker distributed data parallel library (SMDDP)**, PyTorch <b>Distri</b>buted <b>Da</b>ta <b>Para</b>llel (DDP), <b>Horo</b>vod.
- **Model parallelism**: <b>t</b>he *<b>mod</b>el <b>its</b>elf <b>i</b>s <b>spl</b>it* <b>acr</b>oss GPUs (<b>lay</b>ers <b>o</b>r <b>tens</b>ors), <b>beca</b>use <b>i</b>t <b>i</b>s <b>t</b>oo <b>b</b>ig <b>f</b>or <b>o</b>ne GPU's <b>mem</b>ory. <b>Too</b>ls: **SageMaker model parallel library (SMP)**, <b>ten</b>sor/<b>pipe</b>line <b>parall</b>elism, **Fully Sharded Data Parallel (FSDP)** <b>shar</b>ding (<b>spl</b>its <b>weig</b>hts, <b>gradi</b>ents <b>a</b>nd <b>optim</b>izer <b>sta</b>te <b>acr</b>oss GPUs).
- <b>Confi</b>gure <b>wi</b>th `instance_count > 1` <b>a</b>nd `distribution={"smdistributed": {"dataparallel": {"enabled": True}}}` <b>o</b>r `torch_distributed`; <b>u</b>se **Elastic Fabric Adapter (EFA)**-<b>enab</b>led <b>insta</b>nces (p4d/p5, trn1) <b>f</b>or <b>fa</b>st <b>interc</b>onnect <b>betw</b>een <b>mach</b>ines.
- **SageMaker HyperPod**: <b>persi</b>stent, <b>resil</b>ient <b>clus</b>ters <b>f</b>or <b>lar</b>ge-<b>sca</b>le <b>Found</b>ation <b>Mod</b>el (FM) <b>trai</b>ning (<b>autom</b>atic <b>no</b>de <b>hea</b>lth <b>che</b>cks <b>a</b>nd <b>replac</b>ement, <b>check</b>point <b>res</b>ume), <b>Slu</b>rm <b>o</b>r <b>Elas</b>tic <b>Kuber</b>netes <b>Serv</b>ice (EKS) <b>orchest</b>ration.

**Other speed-ups:**
- <b>Fas</b>ter <b>inp</b>ut (FastFile/<b>Pi</b>pe/FSx <b>f</b>or <b>Lus</b>tre).
- <b>Rig</b>ht <b>inst</b>ance (GPU <b>v</b>s CPU).
- **Mixed precision**: <b>d</b>o <b>ma</b>th <b>i</b>n 16-<b>b</b>it <b>floa</b>ting <b>poi</b>nt (FP16)/bfloat16 (<b>bra</b>in <b>floa</b>ting <b>poi</b>nt, BF16), <b>whi</b>ch <b>i</b>s <b>fas</b>ter <b>a</b>nd <b>us</b>es <b>le</b>ss <b>mem</b>ory.
- <b>Lar</b>ger <b>bat</b>ch <b>wi</b>th <b>lear</b>ning-<b>ra</b>te <b>scal</b>ing.
- **Heterogeneous clusters**: <b>che</b>ap CPU <b>insta</b>nces <b>f</b>or <b>da</b>ta <b>load</b>ing + GPU <b>insta</b>nces <b>f</b>or <b>trai</b>ning.
- <b>Prof</b>ile <b>wi</b>th **SageMaker Debugger/Profiler** <b>t</b>o <b>fi</b>nd <b>bottle</b>necks (<b>da</b>ta <b>load</b>ing, CPU-<b>bou</b>nd, <b>l</b>ow GPU <b>utiliz</b>ation).
- <b>Trai</b>nium <b>insta</b>nces (AWS <b>trai</b>ning <b>chi</b>ps); <b>smal</b>ler <b>represe</b>ntative <b>samp</b>les <b>f</b>or <b>experi</b>ments.

**Exam traps:**
- "<b>Data</b>set <b>t</b>oo <b>lar</b>ge <b>f</b>or <b>o</b>ne GPU's <b>throu</b>ghput" → **data parallel**.
- "<b>Mod</b>el <b>doe</b>sn't <b>f</b>it <b>i</b>n GPU <b>mem</b>ory" → **model parallel/FSDP**.
- "GPU <b>utiliz</b>ation <b>l</b>ow <b>dur</b>ing <b>trai</b>ning" → <b>da</b>ta <b>load</b>ing <b>bottl</b>eneck → <b>fas</b>ter <b>inp</b>ut <b>mo</b>de, <b>mo</b>re <b>da</b>ta <b>loa</b>der <b>work</b>ers, <b>heterog</b>eneous <b>clus</b>ter.

### Preventing overfitting, underfitting and catastrophic forgetting (skill 2.2.5)

**The three problems, in plain English.**
- **Overfitting**: <b>t</b>he <b>mod</b>el <b>memor</b>izes <b>t</b>he <b>trai</b>ning <b>da</b>ta (<b>inclu</b>ding <b>i</b>ts <b>noi</b>se) <b>inst</b>ead <b>o</b>f <b>lear</b>ning <b>t</b>he <b>gene</b>ral <b>patt</b>ern, <b>li</b>ke <b>a</b> <b>stud</b>ent <b>w</b>ho <b>memor</b>izes <b>pa</b>st <b>ex</b>am <b>answ</b>ers <b>a</b>nd <b>fai</b>ls <b>n</b>ew <b>quest</b>ions. <b>Trai</b>ning <b>sco</b>re <b>gre</b>at, <b>n</b>ew-<b>da</b>ta <b>sco</b>re <b>po</b>or.
- **Underfitting**: <b>t</b>he <b>mod</b>el <b>i</b>s <b>t</b>oo <b>sim</b>ple <b>o</b>r <b>und</b>er-<b>trai</b>ned <b>t</b>o <b>capt</b>ure <b>t</b>he <b>patt</b>ern, <b>s</b>o <b>i</b>t <b>i</b>s <b>b</b>ad <b>o</b>n *<b>bo</b>th* <b>trai</b>ning <b>a</b>nd <b>n</b>ew <b>da</b>ta.
- **Catastrophic forgetting**: <b>wh</b>en <b>y</b>ou <b>fi</b>ne-<b>tu</b>ne <b>a</b> <b>mod</b>el <b>o</b>n <b>a</b> <b>nar</b>row <b>n</b>ew <b>ta</b>sk, <b>i</b>t <b>overw</b>rites <b>weig</b>hts <b>th</b>at <b>sto</b>red <b>i</b>ts <b>earl</b>ier <b>gene</b>ral <b>ski</b>lls <b>a</b>nd "<b>forg</b>ets" <b>th</b>em.

**How to read the learning curves.** <b>Pl</b>ot <b>lo</b>ss (<b>err</b>or) <b>o</b>n <b>trai</b>ning <b>da</b>ta <b>a</b>nd <b>valid</b>ation <b>da</b>ta <b>acr</b>oss <b>epo</b>chs. <b>Bo</b>th <b>fall</b>ing = <b>heal</b>thy. <b>Trai</b>ning <b>lo</b>ss <b>fall</b>ing <b>whi</b>le <b>valid</b>ation <b>lo</b>ss *<b>ris</b>es* = <b>overfi</b>tting. <b>Bo</b>th <b>stu</b>ck <b>hi</b>gh = <b>underf</b>itting.

| <b>Prob</b>lem | <b>Sig</b>ns | <b>Fix</b>es |
|---|---|---|
| **Overfitting** | <b>Trai</b>ning <b>lo</b>ss ↓, <b>valid</b>ation <b>lo</b>ss ↑; <b>hi</b>gh <b>tra</b>in <b>accu</b>racy, <b>l</b>ow <b>valid</b>ation | <b>Mo</b>re/<b>augme</b>nted <b>da</b>ta, **[regularization](00-ml-basics.md#regularization)** (<b>a</b> <b>pena</b>lty <b>th</b>at <b>discou</b>rages <b>lar</b>ge/<b>comp</b>lex <b>weig</b>hts: L1/L2: `alpha`/`lambda` <b>i</b>n XGBoost; <b>wei</b>ght <b>dec</b>ay), **dropout** (<b>rand</b>omly <b>swi</b>tch <b>o</b>ff <b>neur</b>ons <b>dur</b>ing <b>trai</b>ning <b>s</b>o <b>no</b>ne <b>beco</b>mes <b>ove</b>rly <b>rel</b>ied <b>o</b>n), **early stopping**, <b>simp</b>ler <b>mod</b>el (`max_depth` ↓, <b>few</b>er <b>lay</b>ers), <b>feat</b>ure <b>selec</b>tion, <b>cro</b>ss-<b>valid</b>ation, <b>ensem</b>bles ([<b>bagg</b>ing](00-ml-basics.md#ensembles)) |
| **Underfitting** | <b>Bo</b>th <b>los</b>ses <b>hi</b>gh | <b>Mo</b>re <b>feat</b>ures/<b>feat</b>ure <b>engine</b>ering, <b>mo</b>re <b>comp</b>lex <b>mod</b>el, <b>tra</b>in <b>lon</b>ger, <b>red</b>uce <b>regular</b>ization, <b>tu</b>ne <b>lear</b>ning <b>ra</b>te |
| **Catastrophic forgetting** (<b>fi</b>ne-<b>tun</b>ing) | <b>Mod</b>el <b>los</b>es <b>gene</b>ral <b>ski</b>lls <b>aft</b>er <b>fi</b>ne-<b>tun</b>ing | **PEFT/LoRA** (<b>fre</b>eze <b>ba</b>se), <b>low</b>er <b>lear</b>ning <b>ra</b>te, <b>few</b>er <b>epo</b>chs, <b>m</b>ix <b>gene</b>ral <b>da</b>ta <b>wi</b>th <b>dom</b>ain <b>da</b>ta (**rehearsal/replay**), <b>regular</b>ization <b>tow</b>ard <b>orig</b>inal <b>weig</b>hts, <b>eval</b>uate <b>o</b>n <b>gene</b>ral <b>bench</b>marks <b>t</b>oo |

**Exam traps:**
- "<b>Valid</b>ation <b>lo</b>ss <b>ris</b>es <b>whi</b>le <b>trai</b>ning <b>lo</b>ss <b>fal</b>ls" → **overfitting** → <b>ear</b>ly <b>stop</b>ping/<b>regular</b>ization.
- "<b>Fi</b>ne-<b>tun</b>ed <b>mod</b>el <b>n</b>ow <b>fai</b>ls <b>gene</b>ral <b>quest</b>ions" → **catastrophic forgetting** → LoRA/<b>mix</b>ed <b>da</b>ta.

### Combining multiple models (skill 2.2.6)

**What it is.** <b>O</b>ne <b>mod</b>el <b>c</b>an <b>b</b>e <b>impr</b>oved, <b>o</b>r <b>ma</b>de <b>chea</b>per <b>t</b>o <b>r</b>un, <b>b</b>y <b>combi</b>ning <b>i</b>t <b>wi</b>th <b>oth</b>ers. <b>T</b>wo <b>diffe</b>rent <b>goa</b>ls: **accuracy** (<b>ensem</b>bles: <b>a</b> <b>commi</b>ttee <b>bea</b>ts <b>a</b>n <b>indiv</b>idual) <b>a</b>nd **cost/latency** (<b>u</b>se <b>che</b>ap <b>mod</b>els <b>f</b>or <b>ea</b>sy <b>cas</b>es).

**Ensembles for accuracy:**
- **Bagging** (<b>e</b>.<b>g</b>., <b>ran</b>dom <b>for</b>est): <b>tra</b>in <b>ma</b>ny <b>mod</b>els <b>o</b>n <b>ran</b>dom <b>samp</b>les <b>o</b>f <b>t</b>he <b>da</b>ta <b>a</b>nd <b>aver</b>age <b>th</b>em; <b>redu</b>ces **variance** (<b>instab</b>ility).
- **Boosting** (<b>e</b>.<b>g</b>., XGBoost): <b>tra</b>in <b>mod</b>els <b>o</b>ne <b>aft</b>er <b>anot</b>her, <b>ea</b>ch <b>focu</b>sing <b>o</b>n <b>t</b>he <b>prev</b>ious <b>on</b>es' <b>mist</b>akes; <b>redu</b>ces **bias** (<b>syste</b>matic <b>err</b>or).
- **Stacking**: <b>a</b> *<b>me</b>ta-<b>lear</b>ner* <b>mod</b>el <b>lea</b>rns <b>h</b>ow <b>be</b>st <b>t</b>o <b>comb</b>ine <b>t</b>he <b>ba</b>se <b>mod</b>els' <b>predic</b>tions (AutoGluon/<b>Autop</b>ilot <b>ensem</b>bling).
- **Voting/averaging**: <b>ta</b>ke <b>t</b>he <b>majo</b>rity <b>ans</b>wer <b>o</b>r <b>t</b>he <b>aver</b>age.

**Combining for cost/latency:**
- **Model cascades**: <b>che</b>ap <b>mod</b>el <b>fir</b>st, <b>esca</b>late <b>uncer</b>tain <b>cas</b>es <b>t</b>o <b>a</b>n <b>expen</b>sive <b>mod</b>el/<b>Lar</b>ge <b>Lang</b>uage <b>Mod</b>el (LLM) <b>o</b>r <b>a</b> <b>hum</b>an.
- **Routing**: <b>Bedr</b>ock <b>Intell</b>igent <b>Pro</b>mpt <b>Rout</b>ing, <b>o</b>r <b>a</b> <b>class</b>ifier <b>th</b>at <b>rou</b>tes <b>t</b>o <b>speci</b>alist <b>mod</b>els.
- **Distillation**: <b>repl</b>ace <b>a</b>n <b>ense</b>mble <b>wi</b>th <b>o</b>ne <b>sma</b>ll <b>stud</b>ent <b>mod</b>el.
- **Inference pipelines**: <b>preproc</b>essing + <b>mod</b>el + <b>postpro</b>cessing <b>conta</b>iners <b>chai</b>ned <b>i</b>n <b>o</b>ne <b>endp</b>oint.
- **Multi-model endpoints**: <b>ma</b>ny <b>mod</b>els <b>sha</b>re <b>o</b>ne <b>s</b>et <b>o</b>f <b>serv</b>ers.

**Exam traps:**
- "<b>Impr</b>ove <b>accu</b>racy <b>bey</b>ond <b>a</b>ny <b>sin</b>gle <b>mod</b>el" → **stacking/ensemble**.
- "<b>Se</b>nd <b>on</b>ly <b>ha</b>rd <b>cas</b>es <b>t</b>o <b>t</b>he <b>expen</b>sive <b>mod</b>el" → **cascade/routing**.

### Fundamental hyperparameters (skill 2.2.7)

**The training loop in one paragraph.** <b>T</b>he <b>mod</b>el <b>se</b>es <b>a</b> **batch** <b>o</b>f <b>exam</b>ples, <b>mak</b>es <b>predic</b>tions, <b>meas</b>ures <b>t</b>he <b>err</b>or (<b>lo</b>ss), <b>a</b>nd <b>adju</b>sts <b>weig</b>hts <b>a</b> <b>lit</b>tle (<b>o</b>ne **step**) <b>i</b>n <b>t</b>he <b>direc</b>tion <b>th</b>at <b>redu</b>ces <b>err</b>or. <b>O</b>ne <b>fu</b>ll <b>pa</b>ss <b>thro</b>ugh <b>t</b>he <b>data</b>set <b>i</b>s <b>a</b>n **epoch**. <b>T</b>he **learning rate** <b>i</b>s <b>h</b>ow <b>b</b>ig <b>ea</b>ch <b>adjus</b>tment <b>i</b>s.

**Worked example.** 10,000 <b>exam</b>ples, <b>bat</b>ch <b>si</b>ze 100 → 100 <b>ste</b>ps <b>p</b>er <b>epo</b>ch. <b>Tra</b>in 5 <b>epo</b>chs → 500 <b>ste</b>ps <b>tot</b>al (<b>ste</b>ps = <b>epo</b>chs × <b>exam</b>ples ÷ <b>bat</b>ch <b>si</b>ze).

| <b>Hyperpa</b>rameter | <b>Eff</b>ect |
|---|---|
| **Epochs** | <b>Mo</b>re <b>pas</b>ses → <b>bet</b>ter <b>f</b>it <b>unt</b>il <b>overfi</b>tting; <b>u</b>se <b>ear</b>ly <b>stop</b>ping |
| **Batch size** | <b>Lar</b>ger = <b>fas</b>ter <b>p</b>er <b>epo</b>ch, <b>mo</b>re <b>mem</b>ory, <b>smoo</b>ther <b>b</b>ut <b>somet</b>imes <b>wor</b>se <b>general</b>ization (<b>m</b>ay <b>ne</b>ed <b>hig</b>her <b>lear</b>ning <b>ra</b>te); <b>smal</b>ler = <b>nois</b>ier <b>upda</b>tes, <b>regula</b>rizing <b>eff</b>ect, <b>le</b>ss <b>mem</b>ory |
| **Steps/iterations** | <b>Num</b>ber <b>o</b>f <b>wei</b>ght <b>upda</b>tes (= <b>epo</b>chs × <b>exam</b>ples ÷ <b>bat</b>ch <b>si</b>ze) |
| **Learning rate** | <b>T</b>oo <b>hi</b>gh → <b>lo</b>ss <b>oscil</b>lates/<b>dive</b>rges (NaN, "<b>n</b>ot <b>a</b> <b>num</b>ber": <b>t</b>he <b>ma</b>th <b>bl</b>ew <b>u</b>p); <b>t</b>oo <b>l</b>ow → <b>sl</b>ow/<b>stu</b>ck; <b>u</b>se <b>sched</b>ules/<b>wa</b>rm-<b>u</b>p (<b>sta</b>rt <b>sma</b>ll, <b>ra</b>mp <b>u</b>p) |
| **Tree depth, number of trees (`num_round`), `eta`, `subsample`** (XGBoost) | <b>Compl</b>exity <b>v</b>s <b>overfi</b>tting; <b>low</b>er `eta` (<b>t</b>he <b>lear</b>ning <b>ra</b>te <b>f</b>or <b>tre</b>es) <b>wi</b>th <b>mo</b>re <b>rou</b>nds |
| **Regularization (`alpha`, `lambda`, dropout, weight decay)** | <b>Cont</b>rol <b>overfi</b>tting |
| **FM fine-tuning (Bedrock)** | `epochCount`, `batchSize`, `learningRate`, `learningRateWarmupSteps` |

**Exam traps:**
- "<b>Lo</b>ss <b>beco</b>mes NaN" → **learning rate too high** (<b>o</b>r <b>explo</b>ding <b>gradi</b>ents → <b>grad</b>ient <b>clip</b>ping).
- "GPU <b>o</b>ut <b>o</b>f <b>mem</b>ory" → **reduce batch size** (<b>o</b>r <b>grad</b>ient <b>accumu</b>lation, <b>mix</b>ed <b>preci</b>sion).

### Customization techniques for AI solutions (skill 2.2.8) 🆕 `[also: AIP]`

**What it is.** <b>Gett</b>ing <b>a</b> <b>found</b>ation <b>mod</b>el <b>t</b>o <b>beh</b>ave <b>t</b>he <b>w</b>ay <b>yo</b>ur <b>applic</b>ation <b>nee</b>ds. <b>T</b>he <b>chea</b>pest, <b>fast</b>est <b>lev</b>er <b>i</b>s <b>t</b>he **prompt**; <b>t</b>he <b>mo</b>st <b>expen</b>sive <b>i</b>s <b>chan</b>ging <b>t</b>he <b>weig</b>hts.

**Task-specific prompt engineering (techniques):**
- <b>Cle</b>ar <b>instru</b>ctions <b>a</b>nd <b>a</b> <b>ro</b>le.
- **System prompts** (<b>stan</b>ding <b>instru</b>ctions <b>t</b>he <b>us</b>er <b>doe</b>sn't <b>s</b>ee).
- **Few-shot examples** <b>represe</b>ntative <b>o</b>f <b>t</b>he <b>ta</b>sk.
- **Chain-of-thought** <b>o</b>r "<b>thi</b>nk <b>st</b>ep <b>b</b>y <b>st</b>ep" <b>f</b>or <b>reaso</b>ning.
- **Structured output** (JSON <b>sch</b>ema, <b>o</b>r <b>to</b>ol <b>u</b>se <b>f</b>or <b>guara</b>nteed <b>struc</b>ture).
- <b>Delim</b>iters/XML <b>ta</b>gs <b>t</b>o <b>sepa</b>rate <b>instru</b>ctions <b>fr</b>om <b>da</b>ta.
- **Prompt templates** <b>wi</b>th <b>varia</b>bles, <b>mana</b>ged <b>i</b>n **Bedrock Prompt Management** (<b>vers</b>ions, <b>vari</b>ants, <b>comp</b>are).
- <b>Pro</b>mpt <b>optimi</b>zation (<b>Bedr</b>ock <b>c</b>an <b>rewr</b>ite <b>prom</b>pts <b>f</b>or <b>a</b> <b>tar</b>get <b>mod</b>el).
- **Prompt chaining** (<b>Bedr</b>ock <b>Flo</b>ws/<b>St</b>ep <b>Funct</b>ions: <b>out</b>put <b>o</b>f <b>o</b>ne <b>pro</b>mpt <b>fee</b>ds <b>t</b>he <b>ne</b>xt).
- <b>Guard</b>rails.

**Fine-tuning** (<b>Ta</b>sk 2.1.2/1.2.9): <b>wh</b>en <b>prom</b>pts <b>a</b>re <b>t</b>oo <b>lo</b>ng/<b>cos</b>tly <b>o</b>r <b>beha</b>vior <b>c</b>an't <b>b</b>e <b>reac</b>hed <b>b</b>y <b>promp</b>ting; <b>eval</b>uate <b>bef</b>ore <b>a</b>nd <b>aft</b>er.

**Decision order:** <b>pro</b>mpt <b>engine</b>ering → RAG → <b>fi</b>ne-<b>tun</b>ing/<b>conti</b>nued <b>p</b>re-<b>trai</b>ning → <b>distil</b>lation <b>f</b>or <b>co</b>st.

**Exam traps:**
- "<b>Outp</b>uts <b>incons</b>istent <b>for</b>mat" → **structured output/tool use + few-shot**.
- "<b>Ke</b>ep <b>impro</b>ving <b>prom</b>pts <b>wi</b>th <b>vers</b>ion <b>hist</b>ory <b>a</b>nd [<b>A</b>/<b>B</b>](00-ml-basics.md#online-vs-offline-evaluation) <b>compa</b>rison" → **Prompt Management**.

### Optimizing retrieval components and embedding models (skill 2.2.9) 🆕 `[also: AIP]`

**What it is.** <b>I</b>n RAG, <b>ans</b>wer <b>qual</b>ity <b>i</b>s <b>cap</b>ped <b>b</b>y <b>retri</b>eval <b>qual</b>ity: <b>i</b>f <b>t</b>he <b>rig</b>ht <b>pass</b>age <b>i</b>sn't <b>fetc</b>hed, <b>t</b>he <b>mod</b>el <b>c</b>an't <b>u</b>se <b>i</b>t. <b>Th</b>is <b>ski</b>ll <b>i</b>s <b>tun</b>ing <b>t</b>he <b>retri</b>eval <b>si</b>de.

**Retrieval tuning knobs:**
- **Chunk size/overlap/strategy**.
- **Number of results (top-k)**: <b>mo</b>re = <b>bet</b>ter <b>rec</b>all, <b>mo</b>re <b>noi</b>se <b>a</b>nd <b>tok</b>ens.
- **Hybrid search** (<b>keyw</b>ord + <b>sema</b>ntic).
- **Reranking** <b>mod</b>el.
- **Metadata filtering** (<b>a</b>nd <b>impl</b>icit <b>filte</b>ring, <b>whe</b>re <b>t</b>he <b>mod</b>el <b>extr</b>acts <b>filt</b>ers <b>fr</b>om <b>t</b>he <b>que</b>ry).
- **Query reformulation/decomposition**.
- <b>Simil</b>arity <b>thres</b>hold; <b>dedu</b>ping <b>resu</b>lts.
- **Embedding dimension** <b>a</b>nd **index parameters** (<b>Hierar</b>chical <b>Navig</b>able <b>Sma</b>ll <b>Wor</b>ld [HNSW] `ef_search` <b>tra</b>des <b>rec</b>all <b>f</b>or <b>late</b>ncy).
- **Quantization**.

**Embedding model optimization:**
- <b>Cho</b>ose <b>a</b> <b>mod</b>el <b>sui</b>ted <b>t</b>o <b>dom</b>ain/<b>lang</b>uage (<b>bench</b>mark <b>retri</b>eval <b>metr</b>ics).
- **Fine-tune embedding models** <b>o</b>n <b>dom</b>ain <b>que</b>ry–<b>docu</b>ment <b>pai</b>rs (SageMaker, <b>sent</b>ence-<b>transf</b>ormers) <b>t</b>o <b>impr</b>ove <b>rec</b>all.
- <b>U</b>se <b>instru</b>ction/<b>que</b>ry <b>pref</b>ixes <b>t</b>he <b>mod</b>el <b>requ</b>ires.
- <b>Consi</b>stent [<b>normali</b>zation](00-ml-basics.md#feature-scaling).
- <b>R</b>e-<b>emb</b>ed <b>o</b>n <b>mod</b>el <b>cha</b>nge.

**Measure it:**
- <b>Retri</b>eval **[precision@k](00-ml-basics.md#ranking-and-retrieval-metrics)** (<b>o</b>f <b>t</b>he <b>t</b>op <b>k</b> <b>resu</b>lts, <b>t</b>he <b>frac</b>tion <b>rele</b>vant) / **recall@k** (<b>frac</b>tion <b>o</b>f <b>a</b>ll <b>rele</b>vant <b>docum</b>ents <b>fou</b>nd <b>i</b>n <b>t</b>he <b>t</b>op <b>k</b>) / **MRR** / **NDCG**.
- <b>Bedr</b>ock **Knowledge Base evaluation** ([<b>cont</b>ext <b>relev</b>ance](00-ml-basics.md#rag-specific-metrics), <b>cove</b>rage).
- <b>E</b>nd-<b>t</b>o-<b>e</b>nd <b>ans</b>wer <b>correc</b>tness/<b>faithf</b>ulness.

**Exam traps:**
- "<b>Rele</b>vant <b>docum</b>ents <b>ra</b>nk <b>l</b>ow" → **reranking**.
- "<b>Dom</b>ain <b>jar</b>gon <b>retri</b>eved <b>poo</b>rly" → **fine-tune embedding model / hybrid search**.
- "<b>T</b>oo <b>mu</b>ch <b>irrel</b>evant <b>cont</b>ext, <b>hi</b>gh <b>tok</b>en <b>co</b>st" → <b>low</b>er <b>t</b>op-<b>k</b> + <b>reran</b>king + <b>smal</b>ler <b>chu</b>nks.

---

## Task 2.3: Analyze and evaluate performance

> **Why this task exists.** <b>A</b> <b>mod</b>el <b>th</b>at "<b>see</b>ms <b>fi</b>ne" <b>c</b>an <b>quie</b>tly <b>b</b>e <b>wro</b>ng, <b>unf</b>air <b>o</b>r <b>gett</b>ing <b>wor</b>se. <b>Y</b>ou <b>ne</b>ed <b>repea</b>table <b>experi</b>ments, <b>hon</b>est <b>measur</b>ements, <b>compar</b>isons <b>o</b>n <b>li</b>ve <b>traf</b>fic, <b>explan</b>ations <b>o</b>f <b>decis</b>ions, <b>a</b>nd <b>debug</b>ging <b>too</b>ls <b>wh</b>en <b>trai</b>ning <b>misbe</b>haves.

### Reproducible experiments (skill 2.3.1)

**What it is.** <b>Reproduc</b>ibility <b>mea</b>ns <b>y</b>ou <b>c</b>an <b>ans</b>wer "<b>exac</b>tly <b>whi</b>ch <b>da</b>ta, <b>co</b>de <b>a</b>nd <b>sett</b>ings <b>prod</b>uced <b>th</b>is <b>mod</b>el?" <b>a</b>nd <b>r</b>e-<b>r</b>un <b>t</b>o <b>g</b>et <b>t</b>he <b>sa</b>me <b>res</b>ult. <b>With</b>out <b>i</b>t <b>y</b>ou <b>can</b>not <b>comp</b>are <b>experi</b>ments <b>fai</b>rly <b>o</b>r <b>sati</b>sfy <b>a</b>n <b>audi</b>tor. **Experiment tracking** <b>i</b>s <b>a</b> <b>l</b>ab <b>note</b>book <b>th</b>at <b>wri</b>tes <b>its</b>elf.

**MLflow on SageMaker AI** (<b>mana</b>ged MLflow <b>trac</b>king <b>serv</b>ers, <b>a</b>nd <b>serve</b>rless MLflow <b>ap</b>ps):
- <b>Lo</b>gs **parameters, metrics, artifacts, code versions, datasets** <b>f</b>or <b>eve</b>ry <b>r</b>un.
- <b>Comp</b>are <b>ru</b>ns <b>i</b>n <b>t</b>he MLflow <b>Us</b>er <b>Inter</b>face (UI).
- **MLflow [Model Registry](00-ml-basics.md#model-registry)** <b>syn</b>cs <b>wi</b>th **SageMaker Model Registry**.
- <b>Wor</b>ks <b>fr</b>om <b>Stu</b>dio <b>noteb</b>ooks, <b>trai</b>ning <b>jo</b>bs <b>a</b>nd <b>pipel</b>ines.
- (SageMaker <b>Experi</b>ments' <b>o</b>wn <b>trac</b>king <b>i</b>s <b>t</b>he <b>old</b>er <b>opt</b>ion.)

**Reproducibility practices:**
- <b>Vers</b>ion <b>da</b>ta (S3 <b>versi</b>oning/<b>data</b>set <b>snaps</b>hots, <b>Feat</b>ure <b>Sto</b>re <b>poi</b>nt-<b>i</b>n-<b>ti</b>me).
- <b>Vers</b>ion <b>co</b>de (<b>G</b>it).
- <b>F</b>ix **random seeds** (<b>t</b>he <b>star</b>ting <b>poi</b>nt <b>o</b>f <b>ran</b>dom <b>num</b>ber <b>gener</b>ators, <b>s</b>o <b>shuf</b>fles <b>a</b>nd <b>init</b>ial <b>weig</b>hts <b>rep</b>eat).
- <b>P</b>in <b>frame</b>work/<b>conta</b>iner <b>vers</b>ions.
- <b>Rec</b>ord <b>hyperpar</b>ameters <b>a</b>nd <b>inst</b>ance <b>typ</b>es.
- <b>U</b>se **SageMaker Pipelines** <b>f</b>or <b>repea</b>table <b>workf</b>lows.
- **ML Lineage Tracking**: <b>lin</b>ks <b>da</b>ta → <b>jo</b>bs → <b>mod</b>els → <b>endpo</b>ints.

**Generative AI side:**
- **Amazon Bedrock evaluations**: <b>mod</b>el <b>evalu</b>ation <b>a</b>nd RAG <b>evalu</b>ation <b>jo</b>bs <b>wi</b>th <b>sto</b>red <b>configu</b>rations <b>a</b>nd <b>resu</b>lts (<b>repea</b>table <b>compar</b>isons <b>o</b>f <b>mod</b>els/<b>prom</b>pts/<b>knowl</b>edge <b>bas</b>es).
- **Amazon Bedrock Prompt Management**: <b>versi</b>oned <b>prom</b>pts <b>wi</b>th <b>varia</b>bles <b>a</b>nd <b>vari</b>ants; <b>comp</b>are <b>vari</b>ants <b>si</b>de <b>b</b>y <b>si</b>de; <b>refer</b>ence <b>pro</b>mpt <b>vers</b>ions <b>fr</b>om <b>ap</b>ps/<b>Flo</b>ws <b>f</b>or <b>reproduc</b>ibility.

**Exam traps:**
- "<b>Tra</b>ck <b>a</b>nd <b>comp</b>are <b>hund</b>reds <b>o</b>f <b>trai</b>ning <b>ru</b>ns" → **MLflow on SageMaker**.
- "<b>Repro</b>duce <b>exac</b>tly <b>whi</b>ch <b>da</b>ta <b>a</b>nd <b>co</b>de <b>prod</b>uced <b>a</b> <b>mod</b>el" → **lineage + versioned data/code + pipelines**.

### Baselines and drift detection (skill 2.3.2)

**What it is.** <b>A</b> **baseline** <b>i</b>s <b>t</b>he <b>refer</b>ence "<b>nor</b>mal": <b>t</b>he <b>sco</b>re <b>t</b>o <b>be</b>at, <b>a</b>nd <b>t</b>he <b>da</b>ta <b>prof</b>ile <b>trai</b>ning <b>s</b>aw. **Drift** <b>i</b>s <b>wh</b>en <b>real</b>ity <b>mov</b>es <b>aw</b>ay <b>fr</b>om <b>th</b>at <b>refer</b>ence <b>aft</b>er <b>deplo</b>yment: <b>custo</b>mers <b>cha</b>nge <b>behav</b>iour, <b>a</b> <b>sen</b>sor <b>i</b>s <b>recali</b>brated, <b>a</b> <b>n</b>ew <b>prod</b>uct <b>appe</b>ars. <b>T</b>he <b>mod</b>el <b>w</b>as <b>trai</b>ned <b>o</b>n <b>yeste</b>rday's <b>wor</b>ld <b>a</b>nd <b>slo</b>wly <b>ge</b>ts <b>wor</b>se, <b>with</b>out <b>a</b>ny <b>err</b>or <b>mess</b>age.

**Performance baseline:** <b>metr</b>ics <b>o</b>f <b>t</b>he <b>curr</b>ent <b>produ</b>ction <b>mod</b>el (<b>a</b>nd <b>a</b> <b>sim</b>ple <b>heuri</b>stic/<b>prev</b>ious <b>mod</b>el) <b>o</b>n <b>a</b> <b>fix</b>ed <b>evalu</b>ation <b>s</b>et; <b>n</b>ew <b>mod</b>els <b>mu</b>st <b>be</b>at <b>i</b>t.

**SageMaker Model Monitor baselines:**
- <b>R</b>un <b>a</b> **baselining job** <b>o</b>n <b>t</b>he <b>trai</b>ning <b>data</b>set. <b>I</b>t <b>wri</b>tes `statistics.json` (<b>wh</b>at <b>t</b>he <b>da</b>ta <b>loo</b>ked <b>li</b>ke) <b>a</b>nd `constraints.json` (<b>rul</b>es: <b>da</b>ta <b>typ</b>es, <b>comple</b>teness, <b>ran</b>ges, <b>distrib</b>utions).
- <b>Monit</b>oring <b>sched</b>ules <b>comp</b>are <b>capt</b>ured <b>produ</b>ction <b>da</b>ta <b>agai</b>nst <b>tho</b>se <b>fil</b>es (<b>Dom</b>ain 4).

**Kinds of drift:**
- **Data quality drift**: <b>inp</b>ut <b>da</b>ta <b>n</b>o <b>lon</b>ger <b>loo</b>ks <b>li</b>ke <b>t</b>he <b>trai</b>ning <b>da</b>ta.
- **Model quality drift**: <b>accu</b>racy <b>fal</b>ls (<b>nee</b>ds <b>gro</b>und-<b>tru</b>th <b>lab</b>els <b>mer</b>ged <b>wi</b>th <b>predic</b>tions, <b>whi</b>ch <b>arr</b>ive <b>lat</b>er).
- **Bias drift** <b>a</b>nd **feature attribution drift** (<b>Clar</b>ify).
- <b>Dist</b>ance <b>metr</b>ics <b>t</b>o <b>quan</b>tify <b>i</b>t: <b>Kolmo</b>gorov-<b>Smir</b>nov (KS) <b>te</b>st, <b>Popul</b>ation <b>Stabi</b>lity <b>Ind</b>ex (PSI), <b>Kull</b>back-<b>Leib</b>ler <b>diver</b>gence (KL)/<b>Jen</b>sen-<b>Shan</b>non <b>diver</b>gence (JS).

**Exam traps:**
- "<b>Det</b>ect <b>wh</b>en <b>produ</b>ction <b>feat</b>ure <b>distrib</b>utions <b>dive</b>rge <b>fr</b>om <b>trai</b>ning" → **Model Monitor data quality baseline + schedule**.

### Shadow variants vs production variants (skill 2.3.3)

**What it is.** <b>Offl</b>ine <b>tes</b>ts <b>o</b>n <b>histo</b>rical <b>da</b>ta <b>d</b>on't <b>te</b>ll <b>y</b>ou <b>h</b>ow <b>a</b> <b>n</b>ew <b>mod</b>el <b>beha</b>ves <b>o</b>n *<b>li</b>ve* <b>traf</b>fic. <b>T</b>wo <b>wa</b>ys <b>t</b>o <b>fi</b>nd <b>o</b>ut <b>saf</b>ely, <b>diffe</b>ring <b>i</b>n <b>whet</b>her <b>re</b>al <b>use</b>rs <b>s</b>ee <b>t</b>he <b>n</b>ew <b>mod</b>el's <b>answ</b>ers.

- **SageMaker shadow testing**: <b>dep</b>loy <b>a</b> **shadow variant** <b>ne</b>xt <b>t</b>o <b>t</b>he **production variant** <b>o</b>n <b>t</b>he <b>sa</b>me <b>endp</b>oint. <b>A</b> <b>perce</b>ntage (<b>u</b>p <b>t</b>o 100%) <b>o</b>f <b>requ</b>ests <b>i</b>s **copied** <b>t</b>o <b>t</b>he <b>sha</b>dow. **Only production responses go back to callers**, <b>s</b>o <b>use</b>rs <b>a</b>re <b>unaff</b>ected. <b>Y</b>ou <b>comp</b>are <b>late</b>ncy, <b>err</b>ors <b>a</b>nd <b>outp</b>uts <b>i</b>n <b>t</b>he <b>cons</b>ole <b>dashb</b>oard, <b>th</b>en <b>prom</b>ote <b>t</b>he <b>sha</b>dow <b>wh</b>en <b>satis</b>fied. <b>Thi</b>nk <b>o</b>f <b>a</b> <b>trai</b>nee <b>pil</b>ot <b>fly</b>ing <b>i</b>n <b>t</b>he <b>simul</b>ator <b>o</b>n <b>re</b>al <b>fli</b>ght <b>da</b>ta: <b>th</b>ey <b>nev</b>er <b>tou</b>ch <b>t</b>he <b>cont</b>rols.
- **Production variants / A/B testing**: <b>mult</b>iple <b>vari</b>ants <b>beh</b>ind <b>o</b>ne <b>endp</b>oint <b>wi</b>th **traffic weights** (<b>e</b>.<b>g</b>., 90/10) <b>whe</b>re *<b>bo</b>th <b>ser</b>ve <b>re</b>al <b>use</b>rs*; <b>o</b>r <b>tar</b>get <b>a</b> <b>vari</b>ant <b>expli</b>citly <b>wi</b>th `TargetVariant`.

**Difference:** <b>sha</b>dow = <b>ze</b>ro <b>us</b>er <b>imp</b>act, <b>valid</b>ates <b>operat</b>ional <b>beha</b>vior (<b>late</b>ncy, <b>err</b>ors, <b>out</b>put <b>san</b>ity). <b>A</b>/<b>B</b> = <b>re</b>al <b>us</b>er <b>imp</b>act, <b>meas</b>ures <b>busi</b>ness <b>outc</b>omes (<b>conve</b>rsion, <b>cli</b>cks).

**Exam traps:**
- "<b>Vali</b>date <b>a</b> <b>n</b>ew <b>mod</b>el <b>o</b>n <b>li</b>ve <b>traf</b>fic <b>with</b>out <b>affec</b>ting <b>use</b>rs" → **shadow test**.
- "<b>Meas</b>ure <b>conve</b>rsion <b>diffe</b>rence <b>betw</b>een <b>mod</b>els" → **A/B with production variants**.

### Explaining model outputs (skill 2.3.4) `[also: AIF]`

**What it is.** *<b>Explain</b>ability* <b>answ</b>ers "<b>w</b>hy <b>d</b>id <b>t</b>he <b>mod</b>el <b>s</b>ay <b>th</b>at?" <b>Nee</b>ded <b>f</b>or <b>regul</b>ators, <b>debug</b>ging, <b>a</b>nd <b>tru</b>st. **SHAP** <b>expl</b>ains <b>b</b>y <b>ask</b>ing <b>h</b>ow <b>mu</b>ch <b>ea</b>ch <b>feat</b>ure <b>pus</b>hed <b>th</b>is <b>predi</b>ction <b>u</b>p <b>o</b>r <b>do</b>wn <b>rela</b>tive <b>t</b>o <b>a</b>n <b>aver</b>age <b>predi</b>ction. <b>Exam</b>ple: <b>a</b> <b>lo</b>an <b>i</b>s <b>den</b>ied; SHAP <b>sa</b>ys "<b>inc</b>ome −0.30, <b>rec</b>ent <b>la</b>te <b>paym</b>ents −0.25, <b>lo</b>ng <b>cre</b>dit <b>hist</b>ory +0.10".

**SageMaker Clarify explainability:**
- **SHAP** <b>feat</b>ure <b>attrib</b>utions: **global** (<b>feat</b>ure <b>impor</b>tance <b>acr</b>oss <b>a</b> <b>data</b>set) <b>a</b>nd **local** (<b>o</b>ne <b>predi</b>ction).
- **[Partial dependence](00-ml-basics.md#partial-dependence-plots) plots**: <b>h</b>ow <b>t</b>he <b>predi</b>ction <b>chan</b>ges <b>a</b>s <b>o</b>ne <b>feat</b>ure <b>var</b>ies, <b>oth</b>er <b>thi</b>ngs <b>he</b>ld <b>cons</b>tant.
- <b>Wor</b>ks <b>f</b>or <b>tabu</b>lar, NLP (<b>tok</b>en-<b>lev</b>el) <b>a</b>nd <b>comp</b>uter <b>vis</b>ion (<b>ima</b>ge <b>regi</b>ons).
- **Online explainability** <b>o</b>n <b>re</b>al-<b>ti</b>me <b>endpo</b>ints (<b>explan</b>ations <b>retu</b>rned <b>wi</b>th <b>predic</b>tions).
- **Feature attribution drift** <b>monit</b>oring.

**Model cards** (SageMaker <b>Mod</b>el <b>Car</b>ds) <b>docu</b>ment <b>inte</b>nded <b>u</b>se, <b>trai</b>ning <b>deta</b>ils, <b>evalu</b>ation <b>resu</b>lts, <b>ris</b>ks.

**For LLMs:** <b>citat</b>ions/<b>attrib</b>utions <b>fr</b>om RAG, <b>a</b>sk <b>f</b>or <b>reaso</b>ning (<b>wi</b>th <b>caut</b>ion: <b>sta</b>ted <b>reaso</b>ning <b>i</b>sn't <b>alw</b>ays <b>t</b>he <b>re</b>al <b>cau</b>se), <b>Bedr</b>ock <b>Age</b>nts <b>tra</b>ces, <b>Guard</b>rails <b>tra</b>ce, <b>conte</b>xtual <b>groun</b>ding <b>che</b>cks.

**Exam traps:**
- "<b>Regul</b>ator <b>as</b>ks <b>w</b>hy <b>a</b>n <b>appli</b>cant <b>w</b>as <b>den</b>ied" → **Clarify SHAP local explanation**.
- "<b>Whi</b>ch <b>feat</b>ures <b>dri</b>ve <b>t</b>he <b>mod</b>el <b>over</b>all?" → **global SHAP**.

### Debugging convergence issues (skill 2.3.5)

**What it is.** *<b>Conver</b>gence* <b>mea</b>ns <b>trai</b>ning <b>lo</b>ss <b>sett</b>les <b>tow</b>ard <b>a</b> <b>l</b>ow <b>val</b>ue. <b>Wh</b>en <b>i</b>t <b>doe</b>sn't (<b>sta</b>ys <b>fl</b>at, <b>jum</b>ps <b>aro</b>und, <b>beco</b>mes NaN), <b>trai</b>ning <b>i</b>s <b>bro</b>ken. **Gradients** <b>a</b>re <b>t</b>he <b>sign</b>als <b>th</b>at <b>te</b>ll <b>ea</b>ch <b>wei</b>ght <b>whi</b>ch <b>w</b>ay <b>t</b>o <b>mo</b>ve; <b>i</b>f <b>th</b>ey <b>shr</b>ink <b>t</b>o ~0 (**vanishing**) <b>t</b>he <b>ear</b>ly <b>lay</b>ers <b>st</b>op <b>lear</b>ning, <b>a</b>nd <b>i</b>f <b>th</b>ey <b>bl</b>ow <b>u</b>p (**exploding**) <b>t</b>he <b>numb</b>ers <b>over</b>flow.

**Status:** <b>Gro</b>und <b>Tru</b>th, <b>A</b>2<b>I</b>, <b>Clar</b>ify, <b>Mod</b>el <b>Moni</b>tor, <b>Debu</b>gger <b>a</b>nd <b>Ro</b>le <b>Mana</b>ger <b>clo</b>sed <b>t</b>o <b>n</b>ew <b>custo</b>mers <b>o</b>n <b>Ju</b>ly 30, 2026 (<b>exis</b>ting <b>custo</b>mers <b>ke</b>ep <b>th</b>em). <b>Th</b>ey <b>c</b>an <b>sti</b>ll <b>app</b>ear <b>o</b>n <b>t</b>he <b>ex</b>am.

**SageMaker Debugger:**
- <b>Capt</b>ures **tensors** (<b>weig</b>hts, <b>gradi</b>ents, <b>los</b>ses) <b>dur</b>ing <b>trai</b>ning <b>a</b>nd <b>ru</b>ns **built-in rules**: `vanishing_gradient`, `exploding_tensor`, `loss_not_decreasing`, `overfit`, `overtraining`, `poor_weight_initialization`, `saturated_activation`, `dead_relu`, `class_imbalance`, `tensor_variance`.
- <b>Ru</b>le <b>acti</b>ons: <b>st</b>op <b>trai</b>ning, <b>not</b>ify <b>v</b>ia <b>Sim</b>ple <b>Notifi</b>cation <b>Serv</b>ice (SNS)/EventBridge.
- <b>Intera</b>ctive <b>anal</b>ysis <b>wi</b>th `smdebug`.
- **Profiler/SageMaker Profiler**: <b>sys</b>tem <b>metr</b>ics (GPU/CPU <b>utiliz</b>ation, <b>I</b>/<b>O</b> <b>bottle</b>necks).

**Symptoms → fixes:**
- <b>Lo</b>ss <b>n</b>ot <b>decre</b>asing → <b>lear</b>ning <b>ra</b>te <b>t</b>oo <b>l</b>ow/<b>hi</b>gh, <b>b</b>ad <b>initial</b>ization, <b>da</b>ta/<b>lab</b>els <b>wro</b>ng, <b>feat</b>ures <b>unsc</b>aled.
- <b>Lo</b>ss NaN/<b>explo</b>ding → <b>low</b>er <b>lear</b>ning <b>ra</b>te, <b>grad</b>ient <b>clip</b>ping (<b>c</b>ap <b>grad</b>ient <b>si</b>ze), <b>che</b>ck <b>inp</b>uts <b>f</b>or NaN/<b>i</b>nf.
- <b>Vanis</b>hing <b>gradi</b>ents → ReLU <b>activ</b>ation, <b>bat</b>ch <b>no</b>rm, <b>resi</b>dual <b>connec</b>tions, <b>bet</b>ter <b>initial</b>ization.
- <b>Oscill</b>ating <b>lo</b>ss → <b>low</b>er <b>lear</b>ning <b>ra</b>te, <b>lar</b>ger <b>bat</b>ch.
- <b>Plat</b>eau → <b>lear</b>ning <b>ra</b>te <b>sche</b>dule.

**Exam traps:**
- "<b>Automat</b>ically <b>st</b>op <b>trai</b>ning <b>wh</b>en <b>gradi</b>ents <b>van</b>ish" → **Debugger built-in rule + action**.
- "<b>Trai</b>ning <b>sl</b>ow <b>wi</b>th <b>l</b>ow GPU <b>utiliz</b>ation" → **Profiler** → <b>da</b>ta <b>load</b>ing <b>bottl</b>eneck.

### Comprehensive evaluation for ML and GenAI (skill 2.3.6)

**What it is.** "<b>Accu</b>racy" <b>alo</b>ne <b>i</b>s <b>rar</b>ely <b>eno</b>ugh. <b>A</b> <b>pro</b>per <b>evalu</b>ation <b>che</b>cks <b>seve</b>ral <b>ang</b>les: <b>over</b>all <b>qual</b>ity, <b>err</b>ors <b>th</b>at <b>mat</b>ter <b>mo</b>st <b>t</b>o <b>t</b>he <b>busi</b>ness, <b>perfor</b>mance <b>p</b>er <b>gro</b>up, <b>robus</b>tness, <b>a</b>nd <b>f</b>or GenAI, <b>helpfu</b>lness <b>a</b>nd <b>saf</b>ety.

**Traditional ML:**
- <b>Ho</b>ld-<b>o</b>ut/<b>cro</b>ss-<b>valid</b>ation (<b>te</b>st <b>o</b>n <b>da</b>ta <b>t</b>he <b>mod</b>el <b>nev</b>er <b>s</b>aw; <b>cro</b>ss-<b>valid</b>ation <b>rota</b>tes <b>whi</b>ch <b>sli</b>ce <b>i</b>s <b>he</b>ld <b>o</b>ut).
- [<b>Confu</b>sion <b>mat</b>rix](00-ml-basics.md#confusion-matrix), <b>preci</b>sion/<b>rec</b>all/F1/<b>Ar</b>ea <b>Und</b>er <b>t</b>he <b>Cur</b>ve (AUC) <b>f</b>or <b>classif</b>ication.
- <b>Ro</b>ot <b>Me</b>an <b>Squa</b>red <b>Err</b>or (RMSE)/[<b>Me</b>an <b>Abso</b>lute <b>Err</b>or (MAE)](00-ml-basics.md#regression-metrics)/<b>R</b>² <b>f</b>or <b>regre</b>ssion.
- <b>Busi</b>ness <b>metr</b>ics (<b>co</b>st <b>o</b>f <b>a</b> <b>fal</b>se <b>posi</b>tive <b>v</b>s <b>a</b> <b>fal</b>se <b>nega</b>tive).
- <b>P</b>er-<b>segm</b>ent <b>metr</b>ics (<b>fair</b>ness), <b>calibr</b>ation (<b>d</b>o "80% <b>confi</b>dent" <b>predic</b>tions <b>co</b>me <b>tr</b>ue 80% <b>o</b>f <b>t</b>he <b>ti</b>me?), <b>thres</b>hold <b>selec</b>tion.
- **SageMaker Autopilot/Canvas** <b>repo</b>rts.
- **Clarify post-training bias**: <b>Diffe</b>rence <b>i</b>n <b>Posi</b>tive <b>Propor</b>tions <b>i</b>n <b>Predi</b>cted <b>Lab</b>els (DPPL), <b>dispa</b>rate <b>imp</b>act, <b>rec</b>all/<b>accu</b>racy <b>differ</b>ences.
- <b>Robus</b>tness <b>tes</b>ts.

**GenAI:**
- <b>Ta</b>sk <b>metr</b>ics (ROUGE/BLEU/BERTScore/<b>exa</b>ct <b>mat</b>ch).
- **Bedrock model evaluation**: <b>autom</b>atic <b>tas</b>ks (<b>gene</b>ral <b>te</b>xt <b>gener</b>ation, <b>summari</b>zation, <b>Q</b>&<b>A</b>, <b>classif</b>ication); <b>dimen</b>sions **accuracy, robustness, toxicity**; <b>bui</b>lt-<b>i</b>n <b>o</b>r <b>cus</b>tom <b>pro</b>mpt <b>data</b>sets.
- **LLM-as-a-judge** (<b>correc</b>tness, <b>comple</b>teness, <b>faithf</b>ulness, <b>helpfu</b>lness, <b>harmfu</b>lness, <b>refu</b>sal).
- **Human evaluation**.
- RAG <b>evalu</b>ation.
- <b>Late</b>ncy/<b>co</b>st <b>measur</b>ements; <b>r</b>ed-<b>team</b>ing/<b>saf</b>ety <b>tes</b>ts (<b>delibe</b>rately <b>try</b>ing <b>t</b>o <b>ma</b>ke <b>t</b>he <b>mod</b>el <b>misbe</b>have).

**Exam traps:**
- "<b>Comp</b>are <b>thr</b>ee FMs <b>o</b>n <b>o</b>ur <b>summari</b>zation <b>da</b>ta <b>automat</b>ically" → **Bedrock automatic model evaluation (ROUGE etc.) or LLM-as-a-judge**.
- "<b>Che</b>ck <b>mod</b>el <b>accu</b>racy <b>f</b>or <b>ea</b>ch <b>demogr</b>aphic <b>gro</b>up" → **Clarify post-training bias**.

### Human evaluation frameworks (skill 2.3.7) 🆕 `[also: AIP]`

**What it is.** <b>So</b>me <b>quali</b>ties (<b>to</b>ne, <b>helpfu</b>lness, <b>bra</b>nd <b>voi</b>ce) <b>a</b>re <b>subje</b>ctive <b>a</b>nd <b>ha</b>rd <b>f</b>or <b>autom</b>atic <b>metr</b>ics. <b>Hum</b>ans <b>ra</b>te <b>t</b>he <b>outp</b>uts. <b>A</b> *<b>frame</b>work* <b>mak</b>es <b>th</b>at <b>rat</b>ing <b>consi</b>stent <b>a</b>nd <b>repea</b>table.

- **Bedrock model evaluation with human workers**: <b>yo</b>ur <b>o</b>wn <b>te</b>am (**bring your own work team**, <b>a</b> <b>priv</b>ate <b>workf</b>orce <b>v</b>ia SageMaker <b>Gro</b>und <b>Tru</b>th) <b>o</b>r <b>a</b>n **AWS-managed team**. <b>Rat</b>ing <b>meth</b>ods: <b>thu</b>mbs <b>u</b>p/<b>do</b>wn, <b>Lik</b>ert <b>sca</b>les (<b>e</b>.<b>g</b>., 1–5 <b>agree</b>ment), <b>ordi</b>nal <b>rank</b>ing, <b>compa</b>rison (<b>A</b> <b>v</b>s <b>B</b>). <b>Cus</b>tom <b>metr</b>ics (<b>e</b>.<b>g</b>., "<b>bra</b>nd <b>voi</b>ce").
- **Amazon Augmented AI (A2I)**: **human review loops** <b>trigg</b>ered <b>f</b>or <b>l</b>ow-<b>confi</b>dence <b>predic</b>tions (<b>bui</b>lt-<b>i</b>n <b>f</b>or <b>Text</b>ract <b>a</b>nd <b>Rekogn</b>ition; <b>cus</b>tom <b>f</b>or <b>a</b>ny <b>mod</b>el) → <b>hum</b>an <b>work</b>flow → <b>resu</b>lts <b>t</b>o S3.
- **SageMaker Ground Truth**: [<b>labe</b>ling](00-ml-basics.md#labeling)/<b>rat</b>ing <b>jo</b>bs <b>f</b>or <b>prefe</b>rence <b>da</b>ta (RLHF), <b>te</b>xt <b>gener</b>ation <b>qual</b>ity <b>rati</b>ngs.
- **Design**: <b>cle</b>ar <b>rubr</b>ics, <b>mult</b>iple <b>rat</b>ers + <b>agree</b>ment <b>meas</b>ures, <b>bli</b>nd <b>compar</b>isons (<b>rat</b>ers <b>d</b>on't <b>kn</b>ow <b>whi</b>ch <b>mod</b>el <b>prod</b>uced <b>whi</b>ch <b>ans</b>wer), <b>sam</b>ple <b>represe</b>ntative <b>prom</b>pts, <b>comb</b>ine <b>wi</b>th <b>autom</b>ated <b>metr</b>ics.

**Exam traps:**
- "<b>Subje</b>ctive <b>qual</b>ity (<b>to</b>ne, <b>helpfu</b>lness) <b>mu</b>st <b>b</b>e <b>jud</b>ged <b>b</b>y <b>peo</b>ple" → **Bedrock human evaluation job**.
- "<b>Se</b>nd <b>l</b>ow-<b>confi</b>dence <b>extrac</b>tions <b>t</b>o <b>revie</b>wers" → **A2I**.

### NLP evaluation metrics (skill 2.3.8) 🆕

**What it is.** <b>H</b>ow <b>d</b>o <b>y</b>ou <b>gi</b>ve <b>a</b> <b>num</b>ber <b>t</b>o "<b>th</b>is <b>transl</b>ation/<b>summ</b>ary <b>i</b>s <b>go</b>od"? <b>The</b>se <b>metr</b>ics <b>comp</b>are <b>t</b>he <b>mod</b>el's <b>te</b>xt <b>t</b>o <b>o</b>ne <b>o</b>r <b>mo</b>re <b>hum</b>an-<b>writ</b>ten **reference** <b>tex</b>ts <b>b</b>y <b>coun</b>ting <b>over</b>lap.

**Key intuition: precision vs recall of words.** *<b>Preci</b>sion-<b>sty</b>le*: <b>o</b>f <b>t</b>he <b>wor</b>ds <b>t</b>he <b>mod</b>el <b>prod</b>uced, <b>h</b>ow <b>ma</b>ny <b>app</b>ear <b>i</b>n <b>t</b>he <b>refer</b>ence? *<b>Rec</b>all-<b>sty</b>le*: <b>o</b>f <b>t</b>he <b>wor</b>ds <b>i</b>n <b>t</b>he <b>refer</b>ence, <b>h</b>ow <b>ma</b>ny <b>d</b>id <b>t</b>he <b>mod</b>el <b>capt</b>ure?

**Worked example.** <b>Refer</b>ence: "<b>t</b>he <b>c</b>at <b>s</b>at <b>o</b>n <b>t</b>he <b>m</b>at" (6 <b>wor</b>ds). <b>Mod</b>el: "<b>t</b>he <b>c</b>at <b>s</b>at" (3 <b>wor</b>ds, <b>a</b>ll <b>i</b>n <b>refer</b>ence). <b>Preci</b>sion = 3/3 = 100%, <b>b</b>ut <b>rec</b>all = 3/6 = 50% (<b>i</b>t <b>le</b>ft <b>thi</b>ngs <b>o</b>ut). BLEU <b>wou</b>ld <b>app</b>ly <b>a</b> **brevity penalty** <b>t</b>o <b>pun</b>ish <b>su</b>ch <b>sho</b>rt <b>out</b>put; ROUGE (<b>rec</b>all-<b>orie</b>nted) <b>wou</b>ld <b>sco</b>re <b>i</b>t <b>a</b>s <b>on</b>ly 50%.

| <b>Met</b>ric | <b>Meas</b>ures | <b>Be</b>st <b>f</b>or |
|---|---|---|
| **BLEU** (<b>Bilin</b>gual <b>Evalu</b>ation <b>Under</b>study) | <b>n</b>-<b>gr</b>am **precision** <b>over</b>lap <b>wi</b>th <b>refer</b>ences (<b>wi</b>th <b>brev</b>ity <b>pena</b>lty) | **Machine translation** |
| **ROUGE-N / ROUGE-L** (<b>Rec</b>all-<b>Orie</b>nted <b>Under</b>study <b>f</b>or <b>Gist</b>ing <b>Evalu</b>ation) | <b>n</b>-<b>gr</b>am/<b>long</b>est <b>com</b>mon <b>subseq</b>uence **recall** <b>over</b>lap | **Summarization** |
| **BERTScore** | <b>Sema</b>ntic <b>simil</b>arity <b>o</b>f <b>tok</b>ens <b>usi</b>ng <b>conte</b>xtual <b>embed</b>dings | <b>Parap</b>hrase-<b>tole</b>rant <b>gener</b>ation <b>qual</b>ity |
| **Semantic similarity** (<b>cos</b>ine <b>o</b>f <b>embed</b>dings) | <b>Mean</b>ing <b>close</b>ness | <b>Op</b>en-<b>end</b>ed <b>answ</b>ers, <b>retri</b>eval |
| **Metric for Evaluation of Translation with Explicit ORdering (METEOR)** | <b>Align</b>ment <b>wi</b>th <b>syno</b>nyms/<b>stem</b>ming | <b>Transl</b>ation |
| **Perplexity** | <b>Lang</b>uage <b>mod</b>el <b>f</b>it (<b>low</b>er <b>bet</b>ter; <b>h</b>ow "<b>surpr</b>ised" <b>t</b>he <b>mod</b>el <b>i</b>s <b>b</b>y <b>re</b>al <b>te</b>xt) | <b>Intri</b>nsic LM <b>qual</b>ity |
| **Exact match / F1** | <b>Tok</b>en <b>over</b>lap <b>wi</b>th <b>go</b>ld <b>answ</b>ers | <b>Extra</b>ctive QA |
| **Accuracy/F1** | <b>Classif</b>ication <b>outp</b>uts | <b>Te</b>xt <b>classif</b>ication |

<b>Lexi</b>cal <b>metr</b>ics (BLEU/ROUGE) <b>pena</b>lize <b>val</b>id <b>paraph</b>rases ("<b>b</b>ig" <b>v</b>s "<b>lar</b>ge" <b>cou</b>nts <b>a</b>s <b>a</b> <b>mi</b>ss), <b>s</b>o <b>compl</b>ement <b>th</b>em <b>wi</b>th BERTScore/<b>sema</b>ntic <b>simil</b>arity/LLM-<b>a</b>s-<b>a</b>-<b>jud</b>ge/<b>hum</b>an <b>ev</b>al.

**Exam traps:**
- "<b>Eval</b>uate <b>summa</b>ries <b>agai</b>nst <b>refer</b>ences" → **ROUGE**.
- "<b>Eval</b>uate <b>transl</b>ations" → **BLEU**.
- "<b>Outp</b>uts <b>a</b>re <b>paraph</b>rases <b>o</b>f <b>refer</b>ences" → **BERTScore/semantic similarity**.

### AI evaluation: output assessment, quality, bias, LLM-as-a-judge (skill 2.3.9) 🆕 `[also: AIP]`

**What it is.** <b>Judg</b>ing <b>op</b>en-<b>end</b>ed <b>gener</b>ative <b>out</b>put <b>a</b>t <b>sca</b>le, <b>whe</b>re <b>the</b>re's <b>n</b>o <b>sin</b>gle <b>rig</b>ht <b>ans</b>wer.

**LLM-as-a-judge.** <b>A</b>n <b>evalu</b>ator <b>mod</b>el <b>sco</b>res <b>respo</b>nses <b>agai</b>nst <b>a</b> <b>rub</b>ric (<b>correc</b>tness, <b>comple</b>teness, **faithfulness** = <b>t</b>he <b>ans</b>wer <b>sti</b>cks <b>t</b>o <b>t</b>he <b>sou</b>rce, <b>helpfu</b>lness, <b>coher</b>ence, <b>relev</b>ance, <b>harmfu</b>lness, <b>stereo</b>typing, <b>refu</b>sal). <b>I</b>t <b>i</b>s <b>che</b>ap <b>a</b>nd <b>scal</b>able, <b>li</b>ke <b>hav</b>ing <b>a</b> <b>fa</b>st <b>mar</b>ker <b>wi</b>th <b>a</b> <b>ma</b>rk <b>sch</b>eme.
- <b>U</b>se **Bedrock model evaluation with LLM-as-a-judge** (<b>bui</b>lt-<b>i</b>n <b>a</b>nd <b>cus</b>tom <b>metr</b>ics) <b>a</b>nd **RAG evaluation**.
- <b>Jud</b>ges <b>ha</b>ve <b>bia</b>ses: **position bias** (<b>favo</b>ring <b>t</b>he <b>fir</b>st <b>ans</b>wer <b>sho</b>wn) <b>a</b>nd **verbosity bias** (<b>favo</b>ring <b>lon</b>ger <b>answ</b>ers). <b>Miti</b>gate <b>wi</b>th <b>randomi</b>zation, <b>rubr</b>ics, <b>a</b>nd <b>calibr</b>ation <b>agai</b>nst <b>hum</b>an <b>lab</b>els.

**Content quality validation:** <b>for</b>mat/<b>sch</b>ema <b>che</b>cks, <b>factu</b>ality <b>agai</b>nst <b>sour</b>ces (<b>conte</b>xtual <b>groun</b>ding), <b>toxi</b>city/<b>saf</b>ety <b>che</b>cks (<b>Guard</b>rails, <b>Compr</b>ehend <b>toxi</b>city), PII [<b>leak</b>age](00-ml-basics.md#data-leakage) <b>che</b>cks.

**Bias detection for GenAI:**
- <b>Eval</b>uate <b>outp</b>uts <b>acr</b>oss <b>demogr</b>aphic <b>varia</b>tions <b>o</b>f <b>prom</b>pts (*<b>counter</b>factual <b>test</b>ing*: <b>sa</b>me <b>pro</b>mpt, <b>sw</b>ap <b>t</b>he <b>na</b>me/<b>gen</b>der <b>a</b>nd <b>comp</b>are).
- <b>Bedr</b>ock <b>evalu</b>ation <b>data</b>sets <b>f</b>or <b>bi</b>as/<b>stereo</b>typing (<b>e</b>.<b>g</b>., BOLD).
- <b>Clar</b>ify **foundation model evaluations** (`fmeval` <b>libr</b>ary: <b>accu</b>racy, <b>robus</b>tness, <b>toxi</b>city, <b>stereo</b>typing).

**Exam traps:**
- "<b>Eval</b>uate <b>thous</b>ands <b>o</b>f <b>chat</b>bot <b>answ</b>ers <b>f</b>or <b>helpfu</b>lness <b>chea</b>ply" → **LLM-as-a-judge**.
- "<b>Che</b>ck <b>mod</b>el <b>f</b>or <b>stereo</b>typed <b>outp</b>uts" → **Bedrock/Clarify FM evaluation (stereotyping)**.

### RAG system monitoring and retrieval accuracy (skill 2.3.10) 🆕 `[also: AIP]`

**What it is.** <b>A</b> RAG <b>sys</b>tem <b>c</b>an <b>fa</b>il <b>i</b>n <b>t</b>wo <b>pla</b>ces: *<b>retri</b>eval* (<b>wro</b>ng <b>pass</b>ages <b>fetc</b>hed) <b>o</b>r *<b>gener</b>ation* (<b>rig</b>ht <b>pass</b>ages, <b>b</b>ut <b>t</b>he <b>mod</b>el <b>igno</b>res <b>o</b>r <b>inve</b>nts <b>bey</b>ond <b>th</b>em). <b>Monit</b>oring <b>meas</b>ures <b>ea</b>ch <b>pa</b>rt <b>separ</b>ately.

**Bedrock Knowledge Base (RAG) evaluation jobs**, <b>usi</b>ng LLM-<b>a</b>s-<b>a</b>-<b>jud</b>ge <b>wi</b>th <b>gro</b>und-<b>tru</b>th <b>data</b>sets:
- **Retrieve-only**: <b>cont</b>ext <b>relev</b>ance, <b>cont</b>ext <b>cove</b>rage (<b>d</b>id <b>t</b>he <b>retri</b>eved <b>te</b>xt <b>cont</b>ain <b>wh</b>at's <b>nee</b>ded?).
- **Retrieve-and-generate**: <b>correc</b>tness, <b>comple</b>teness, <b>helpfu</b>lness, <b>logi</b>cal <b>coher</b>ence, **faithfulness**, <b>cita</b>tion <b>preci</b>sion/<b>cove</b>rage, <b>harmfu</b>lness.

**Retrieval accuracy metrics** <b>o</b>n <b>labe</b>led <b>que</b>ry → <b>docu</b>ment <b>se</b>ts: <b>rec</b>all@<b>k</b>, <b>preci</b>sion@<b>k</b>, <b>Me</b>an <b>Recip</b>rocal <b>Ra</b>nk (MRR; <b>rewa</b>rds <b>t</b>he <b>rig</b>ht <b>docu</b>ment <b>appea</b>ring <b>ne</b>ar <b>t</b>he <b>t</b>op), <b>Norma</b>lized <b>Disco</b>unted <b>Cumul</b>ative <b>Ga</b>in (NDCG; <b>rewa</b>rds <b>go</b>od <b>rank</b>ing <b>ord</b>er), <b>h</b>it <b>ra</b>te (<b>w</b>as *<b>a</b>ny* <b>rig</b>ht <b>docu</b>ment <b>i</b>n <b>t</b>he <b>t</b>op <b>k</b>).

**Production monitoring:**
- <b>L</b>og <b>quer</b>ies, <b>retri</b>eved <b>chu</b>nk IDs/<b>sco</b>res, <b>answ</b>ers, <b>us</b>er <b>feed</b>back (<b>thu</b>mbs), "<b>n</b>o <b>ans</b>wer" <b>rat</b>es.
- CloudWatch <b>metr</b>ics/<b>dashb</b>oards (<b>late</b>ncy <b>p</b>er <b>sta</b>ge, <b>tok</b>en <b>usa</b>ge, <b>retri</b>eval <b>cou</b>nt).
- **Guardrails contextual grounding** <b>sco</b>res.
- <b>Peri</b>odic <b>offl</b>ine <b>evalu</b>ation <b>o</b>n <b>gol</b>den <b>se</b>ts (<b>a</b> <b>fix</b>ed <b>s</b>et <b>o</b>f <b>trus</b>ted <b>ques</b>tion-<b>ans</b>wer <b>pai</b>rs); <b>ale</b>rt <b>o</b>n <b>dro</b>ps.
- <b>Det</b>ect <b>sta</b>le <b>inde</b>xes (<b>sy</b>nc <b>j</b>ob <b>sta</b>tus/<b>inges</b>tion <b>fail</b>ures).

**Exam traps:**
- "<b>Meas</b>ure <b>whet</b>her <b>retri</b>eved <b>chu</b>nks <b>a</b>re <b>rele</b>vant" → **retrieve-only KB evaluation (context relevance)**.
- "<b>Answ</b>ers <b>incl</b>ude <b>cla</b>ims <b>n</b>ot <b>i</b>n <b>sour</b>ces" → **faithfulness evaluation / contextual grounding check**.

---

## Gotchas and exam traps

- <b>Lad</b>der: AI <b>serv</b>ice → <b>Bedr</b>ock <b>promp</b>ting → RAG → <b>fi</b>ne-<b>tun</b>ing → <b>cus</b>tom <b>trai</b>ning.
- **RAG** <b>f</b>or <b>chan</b>ging <b>knowl</b>edge; **fine-tuning** <b>f</b>or <b>sty</b>le/<b>beha</b>vior; **continued pre-training** <b>f</b>or <b>dom</b>ain <b>vocab</b>ulary; **distillation** <b>f</b>or <b>co</b>st.
- **PEFT/LoRA** <b>redu</b>ces <b>co</b>st <b>a</b>nd <b>catast</b>rophic <b>forge</b>tting.
- **Hybrid search** <b>f</b>or <b>exa</b>ct <b>ter</b>ms; **reranking** <b>f</b>or <b>orde</b>ring.
- **Spot training needs checkpoints**.
- **Bayesian** (<b>defa</b>ult, <b>effic</b>ient), **random** (<b>para</b>llel), **grid** (<b>catego</b>rical), **Hyperband** (<b>ear</b>ly-<b>sto</b>ps); <b>l</b>og <b>sca</b>le <b>f</b>or <b>lear</b>ning <b>rat</b>es.
- <b>Da</b>ta <b>para</b>llel = <b>b</b>ig <b>da</b>ta; <b>mod</b>el <b>para</b>llel = <b>b</b>ig <b>mod</b>el.
- <b>Over</b>fit → <b>regul</b>arize/<b>ear</b>ly <b>st</b>op; <b>unde</b>rfit → <b>mo</b>re <b>capa</b>city.
- <b>Lo</b>ss NaN → <b>lear</b>ning <b>ra</b>te <b>t</b>oo <b>hi</b>gh; GPU OOM → <b>smal</b>ler <b>bat</b>ch.
- **Shadow** = <b>co</b>py <b>traf</b>fic, <b>n</b>o <b>us</b>er <b>imp</b>act; **A/B** = <b>spl</b>it <b>re</b>al <b>traf</b>fic.
- **Clarify** = <b>bi</b>as + SHAP; **Debugger** = <b>tens</b>ors/<b>rul</b>es; **Profiler** = <b>reso</b>urce <b>bottle</b>necks.
- BLEU = <b>transl</b>ation (<b>preci</b>sion), ROUGE = <b>summari</b>zation (<b>rec</b>all), BERTScore = <b>sema</b>ntic.
- `SM_MODEL_DIR` → `/opt/ml/model` → `model.tar.gz` <b>i</b>n S3.

## Quick-recall summary

- **Choose**: <b>bui</b>ld-<b>v</b>s-<b>b</b>uy <b>lad</b>der, <b>Bedr</b>ock <b>mod</b>el <b>selec</b>tion <b>crit</b>eria <b>a</b>nd <b>too</b>ls, <b>fi</b>ne-<b>tun</b>ing <b>strat</b>egies (SFT, PEFT, <b>conti</b>nued <b>p</b>re-<b>trai</b>ning, <b>distil</b>lation, <b>align</b>ment), <b>algor</b>ithm <b>selec</b>tion <b>b</b>y <b>prob</b>lem/<b>interpre</b>tability/<b>late</b>ncy, RAG <b>patt</b>erns, <b>trai</b>ning <b>a</b>nd <b>infer</b>ence <b>tra</b>de-<b>of</b>fs, AI <b>serv</b>ices.
- **Train**: <b>bui</b>lt-<b>i</b>n <b>algor</b>ithms, <b>scr</b>ipt <b>mo</b>de (`SM_*` <b>varia</b>bles, <b>loc</b>al <b>mo</b>de, <b>wa</b>rm <b>poo</b>ls), AMT <b>strat</b>egies, <b>distri</b>buted <b>trai</b>ning/HyperPod, <b>f</b>it <b>prob</b>lems <b>a</b>nd <b>fix</b>es, <b>ensem</b>bles/<b>casc</b>ades, <b>hyperpar</b>ameters, <b>pro</b>mpt <b>engine</b>ering <b>a</b>nd <b>Pro</b>mpt <b>Manag</b>ement, <b>retri</b>eval/<b>embed</b>ding <b>optimi</b>zation.
- **Evaluate**: MLflow + <b>line</b>age, <b>basel</b>ines <b>a</b>nd <b>dri</b>ft, <b>sha</b>dow <b>v</b>s <b>A</b>/<b>B</b>, <b>Clar</b>ify <b>explan</b>ations, <b>Debu</b>gger/<b>Prof</b>iler, ML <b>a</b>nd GenAI <b>evalu</b>ation (<b>metr</b>ics, <b>Bedr</b>ock <b>evalua</b>tions, LLM-<b>a</b>s-<b>a</b>-<b>jud</b>ge, <b>hum</b>an <b>evalu</b>ation, A2I), NLP <b>metr</b>ics, RAG <b>evalu</b>ation <b>a</b>nd <b>monit</b>oring.
