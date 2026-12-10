# MLA-C02 Cheat Sheet

> 🔰 <b>N</b>ew <b>t</b>o <b>a</b> <b>te</b>rm? <b>Conc</b>epts <b>li</b>nk <b>t</b>o <b>pla</b>in-<b>Engl</b>ish <b>explan</b>ations <b>i</b>n [<b>t</b>he <b>bas</b>ics <b>pa</b>ge](00-ml-basics.md) <b>o</b>n <b>fir</b>st <b>ment</b>ion, <b>a</b>nd <b>eve</b>ry <b>abbrev</b>iation <b>i</b>s <b>spel</b>led <b>o</b>ut <b>o</b>n <b>fir</b>st <b>u</b>se <b>a</b>nd <b>lis</b>ted <b>i</b>n <b>t</b>he [<b>glos</b>sary](00-abbreviations-glossary.md).

> <b>Rap</b>id <b>rev</b>iew: "<b>i</b>f <b>t</b>he <b>scen</b>ario <b>sa</b>ys <b>X</b> → <b>d</b>o <b>Y</b>," <b>tra</b>ps <b>a</b>nd <b>numb</b>ers. <b>Doma</b>ins: <b>Da</b>ta <b>Prepar</b>ation 28%, <b>Mod</b>el & <b>Found</b>ation <b>Mod</b>el (FM) <b>Develo</b>pment 24%, <b>Deplo</b>yment & <b>Orchest</b>ration 24%, <b>Oper</b>ate/<b>Moni</b>tor/<b>Sec</b>ure 24%. <b>Sco</b>red <b>cont</b>ent 50 <b>quest</b>ions + 15 <b>unsc</b>ored <b>a</b>t GA (<b>t</b>he <b>be</b>ta <b>fo</b>rm <b>i</b>s 85 <b>quest</b>ions / 170 <b>minu</b>tes); <b>pa</b>ss 720/1000.

## Keyword → answer decoder

### Data preparation

| <b>I</b>f <b>t</b>he <b>scen</b>ario <b>sa</b>ys… | <b>D</b>o… |
|---|---|
| <b>Trai</b>ning <b>wai</b>ts <b>f</b>or <b>data</b>set <b>down</b>load | **FastFile/Pipe mode** <b>o</b>r **FSx for Lustre** |
| <b>Sha</b>red <b>fil</b>es <b>acr</b>oss <b>trai</b>ning/<b>noteb</b>ooks | **Elastic File System (EFS)** |
| <b>Tra</b>in <b>o</b>n <b>Dyna</b>moDB <b>da</b>ta | **Export to Simple Storage Service (S3)** |
| [<b>Re</b>al-<b>ti</b>me](00-ml-basics.md#inference-modes) <b>wind</b>owed [<b>feat</b>ures](00-ml-basics.md#features-labels-and-examples) | **Managed Service for Apache Flink** → <b>Feat</b>ure <b>Sto</b>re <b>onl</b>ine |
| <b>Str</b>eam <b>t</b>o S3 <b>a</b>s [<b>Parq</b>uet](00-ml-basics.md#file-formats), <b>lea</b>st <b>co</b>de | **Data Firehose** (<b>for</b>mat <b>conve</b>rsion) |
| <b>Exis</b>ting <b>Kaf</b>ka | **Managed Streaming for Apache Kafka (MSK)** |
| <b>Colu</b>mnar, <b>che</b>ap <b>analy</b>tics | **Parquet** |
| <b>Bedr</b>ock [<b>fi</b>ne-<b>tun</b>ing](00-ml-basics.md#model-customization-options) <b>da</b>ta | **JSONL** <b>pro</b>mpt/<b>compl</b>etion <b>o</b>r <b>conver</b>sation <b>for</b>mat |
| <b>Vis</b>ual <b>Mach</b>ine <b>Lear</b>ning (ML) <b>da</b>ta <b>pr</b>ep + [<b>leak</b>age](00-ml-basics.md#data-leakage)/<b>imbal</b>ance <b>rep</b>ort | **Data Wrangler** |
| <b>N</b>o-<b>co</b>de <b>clea</b>ning <b>f</b>or <b>anal</b>ysts | **Glue DataBrew** |
| <b>Cus</b>tom <b>preproc</b>essing <b>scri</b>pts <b>mana</b>ged | **SageMaker Processing** |
| <b>Sa</b>me <b>feat</b>ures <b>f</b>or <b>trai</b>ning <b>a</b>nd [<b>infer</b>ence](00-ml-basics.md#machine-learning) | **Feature Store** (<b>onl</b>ine + <b>offl</b>ine) |
| <b>Poi</b>nt-<b>i</b>n-<b>ti</b>me <b>trai</b>ning <b>s</b>et | **Offline store** <b>ti</b>me <b>tra</b>vel |
| <b>Sema</b>ntic <b>sea</b>rch <b>i</b>n <b>Postg</b>reSQL | **pgvector** |
| <b>Hyb</b>rid <b>keyw</b>ord + <b>vec</b>tor <b>a</b>t <b>sca</b>le | **OpenSearch** |
| <b>Chea</b>pest <b>hu</b>ge <b>vec</b>tor <b>stor</b>age | **S3 Vectors** |
| <b>Te</b>xt/<b>ima</b>ges <b>i</b>n <b>o</b>ne <b>vec</b>tor <b>spa</b>ce | **[Multimodal](00-ml-basics.md#foundation-model-and-llm) [embeddings](00-ml-basics.md#embeddings-and-vector-databases)** |
| <b>Scan</b>ned <b>do</b>cs → <b>te</b>xt | **Textract**; <b>aud</b>io → **Transcribe** |
| <b>Chu</b>nks <b>lo</b>se <b>cont</b>ext | **Hierarchical/semantic [chunking](00-ml-basics.md#chunking)**, <b>over</b>lap |
| <b>Rest</b>rict <b>retri</b>eval <b>b</b>y <b>depar</b>tment | **Metadata + filters** |
| <b>Fi</b>nd <b>Perso</b>nally <b>Identi</b>fiable <b>Inform</b>ation (PII) <b>i</b>n S3 | **Macie**; <b>red</b>act <b>te</b>xt → **Comprehend** |
| <b>Tea</b>ch <b>sty</b>le/<b>for</b>mat | **Fine-tuning** (<b>labe</b>led <b>pai</b>rs) |
| <b>Tea</b>ch <b>dom</b>ain <b>vocab</b>ulary | **Continued pre-training** (<b>unlab</b>eled) |
| <b>Smal</b>ler <b>chea</b>per <b>mod</b>el | **Distillation** |
| <b>St</b>op <b>pipe</b>line <b>o</b>n <b>b</b>ad <b>da</b>ta | **Glue Data Quality (DQDL)** |
| <b>Lab</b>el <b>ima</b>ges <b>chea</b>ply | **Ground Truth + automated [labeling](00-ml-basics.md#labeling)** |
| <b>Sensi</b>tive <b>da</b>ta <b>labe</b>led <b>b</b>y <b>sta</b>ff | **Private workforce** |
| <b>Ful</b>ly <b>mana</b>ged <b>labe</b>ling | **Ground Truth Plus** (<b>end</b>ed <b>Ju</b>ne 2026) |
| <b>Lab</b>el [<b>bi</b>as](00-ml-basics.md#bias-in-data) <b>bef</b>ore <b>trai</b>ning | **Clarify pre-training (CI, Difference in Proportions of Labels [DPL])** |
| <b>Ra</b>re <b>cla</b>ss | **Synthetic Minority Over-sampling Technique (SMOTE)/oversample, class weights**, [F1](00-ml-basics.md#classification-metrics)/PR-AUC |
| <b>Ske</b>wed <b>nume</b>ric <b>feat</b>ure | **Log transform** |
| <b>Diffe</b>rent <b>sca</b>les <b>f</b>or <b>k</b>-<b>mea</b>ns | **Standardize/normalize** |
| <b>Fuz</b>zy <b>dupli</b>cates | **Glue FindMatches** |

### Model development

| <b>I</b>f <b>t</b>he <b>scen</b>ario <b>sa</b>ys… | <b>D</b>o… |
|---|---|
| <b>Com</b>mon <b>ta</b>sk, <b>n</b>o ML <b>te</b>am | **Artificial Intelligence (AI) service** (<b>Text</b>ract, <b>Compr</b>ehend, <b>Rekogn</b>ition…) |
| <b>Answ</b>ers <b>fr</b>om <b>priv</b>ate, <b>chan</b>ging <b>do</b>cs | **[Retrieval-Augmented Generation [RAG]](00-ml-basics.md#rag) (Knowledge Bases)** |
| <b>Chea</b>pest <b>adeq</b>uate FM | **Bedrock model evaluation** <b>o</b>f <b>smal</b>ler <b>mod</b>els |
| <b>Rou</b>te <b>ea</b>sy <b>prom</b>pts <b>t</b>o <b>che</b>ap <b>mod</b>el | **Intelligent Prompt Routing** |
| <b>Ada</b>pt FM <b>chea</b>ply, <b>ke</b>ep <b>gene</b>ral <b>ski</b>lls | **Parameter-Efficient Fine-Tuning (PEFT)/Low-Rank Adaptation (LoRA)** |
| <b>Exa</b>ct <b>cod</b>es <b>mis</b>sed <b>b</b>y <b>retri</b>eval | **Hybrid search** |
| <b>Wro</b>ng <b>orde</b>ring <b>o</b>f <b>chu</b>nks | **[Reranking](00-ml-basics.md#reranking)** |
| <b>Relati</b>onship <b>quest</b>ions | **GraphRAG (Neptune Analytics)** |
| <b>Quest</b>ions <b>ov</b>er <b>wareh</b>ouse <b>tab</b>les | **Structured data KB (text-to-SQL)** |
| <b>Explai</b>nable <b>cre</b>dit <b>decis</b>ions | <b>Interpr</b>etable <b>mod</b>el + **Clarify [SHapley Additive exPlanations [SHAP]](00-ml-basics.md#shap)** |
| <b>Tabu</b>lar <b>accu</b>racy | **XGBoost** |
| <b>Ma</b>ny <b>rela</b>ted <b>ti</b>me <b>ser</b>ies | **DeepAR** |
| <b>Anoma</b>lies | **Random Cut Forest**; <b>suspi</b>cious IP <b>addre</b>sses (IPs) → **Internet Protocol (IP) Insights** |
| <b>Spa</b>rse <b>cli</b>ck <b>da</b>ta | **Factorization Machines** |
| <b>Exis</b>ting <b>PyTo</b>rch <b>co</b>de | **Script mode** |
| [<b>Lear</b>ning <b>ra</b>te](00-ml-basics.md#epoch-batch-step-and-learning-rate) <b>ran</b>ge 1e-5–1e-1 | **Log scaling** <b>i</b>n <b>Autom</b>atic <b>Mod</b>el <b>Tun</b>ing (AMT) |
| <b>Effic</b>ient <b>tun</b>ing | **Bayesian/Hyperband + early stopping + warm start** |
| <b>Che</b>ap <b>trai</b>ning | **Managed Spot + checkpoints** |
| <b>B</b>ig <b>da</b>ta | **Data parallel**; <b>b</b>ig <b>mod</b>el → **[model parallel](00-ml-basics.md#distributed-training)/Fully Sharded Data Parallel (FSDP)** |
| <b>V</b>al [<b>lo</b>ss](00-ml-basics.md#loss-function-and-gradient-descent) ↑ <b>tra</b>in <b>lo</b>ss ↓ | **[Overfitting](00-ml-basics.md#overfitting-and-underfitting)** → <b>regul</b>arize/<b>ear</b>ly <b>st</b>op |
| <b>Lo</b>ss NaN | **Lower learning rate**/<b>cl</b>ip <b>gradi</b>ents |
| [<b>Grap</b>hics <b>Proce</b>ssing <b>Un</b>it [GPU]](00-ml-basics.md#gpu-accelerators-and-instance-families) OOM | **Smaller batch**, <b>mix</b>ed <b>preci</b>sion |
| <b>Fi</b>ne-<b>tun</b>ed <b>mod</b>el <b>for</b>got <b>bas</b>ics | **[Catastrophic forgetting](00-ml-basics.md#catastrophic-forgetting)** → LoRA/<b>mix</b>ed <b>da</b>ta |
| <b>Tra</b>ck <b>ru</b>ns | **MLflow on SageMaker** |
| <b>Vali</b>date <b>o</b>n <b>li</b>ve <b>traf</b>fic <b>w</b>/<b>o</b> <b>imp</b>act | **Shadow test** |
| <b>St</b>op <b>trai</b>ning <b>o</b>n <b>vanis</b>hing <b>gradi</b>ents | **Debugger rule** |
| <b>L</b>ow GPU <b>utiliz</b>ation | **Profiler** → <b>da</b>ta <b>load</b>ing |
| <b>Summa</b>ries <b>v</b>s <b>refer</b>ences | **Recall-Oriented Understudy for Gisting Evaluation (ROUGE)**; <b>transl</b>ation → **[Bilingual Evaluation Understudy [BLEU]](00-ml-basics.md#nlp-and-generation-metrics)**; <b>paraph</b>rases → **BERTScore** |
| <b>Jud</b>ge <b>qual</b>ity <b>a</b>t <b>sca</b>le | **LLM-as-a-judge** |
| <b>Subje</b>ctive <b>qual</b>ity <b>b</b>y <b>peo</b>ple | **Bedrock human evaluation** |
| <b>L</b>ow-<b>confi</b>dence → <b>hum</b>an <b>rev</b>iew | **Amazon Augmented AI (A2I)** |
| <b>Meas</b>ure <b>retri</b>eval <b>qual</b>ity | **KB retrieve-only evaluation** |
| <b>Vers</b>ion/<b>comp</b>are <b>prom</b>pts | **Prompt Management** |

### Deployment and orchestration

| <b>I</b>f <b>t</b>he <b>scen</b>ario <b>sa</b>ys… | <b>D</b>o… |
|---|---|
| <b>Interm</b>ittent <b>traf</b>fic, <b>co</b>ld <b>sta</b>rts OK | **Serverless inference** |
| <b>Lar</b>ge <b>payl</b>oad, <b>lo</b>ng <b>proce</b>ssing, <b>sca</b>le <b>t</b>o <b>ze</b>ro | **Async inference** |
| <b>Sco</b>re <b>who</b>le <b>data</b>set <b>offl</b>ine | **Batch transform** |
| <b>Thous</b>ands <b>o</b>f <b>p</b>er-<b>ten</b>ant <b>mod</b>els | **Multi-model endpoint** |
| <b>Prepr</b>ocess + <b>mod</b>el <b>i</b>n <b>o</b>ne <b>endp</b>oint | **Inference pipeline** |
| <b>Seve</b>ral <b>Lar</b>ge <b>Lang</b>uage <b>Mod</b>els (LLMs) <b>shar</b>ing <b>Grap</b>hics <b>Proce</b>ssing <b>Uni</b>ts (GPUs), <b>indepe</b>ndent <b>scal</b>ing | **Inference components** |
| <b>Fi</b>ne-<b>tun</b>ed <b>Bedr</b>ock <b>mod</b>el <b>invoc</b>ation | **Provisioned Throughput** (<b>unl</b>ess <b>o</b>n-<b>dem</b>and <b>suppo</b>rted) |
| <b>Bri</b>ng <b>Lla</b>ma <b>weig</b>hts, <b>serve</b>rless | **Bedrock Custom Model Import** |
| <b>Age</b>nt <b>wi</b>th <b>Applic</b>ation <b>Progra</b>mming <b>Inter</b>faces (APIs) + KB | **Bedrock Agents** (<b>act</b>ion <b>gro</b>ups) (<b>Clas</b>sic); <b>n</b>ew <b>bui</b>lds: **AgentCore** |
| <b>Ho</b>st <b>a</b>ny-<b>frame</b>work <b>age</b>nt <b>wi</b>th <b>sess</b>ion <b>isola</b>tion | **AgentCore Runtime** |
| APIs <b>a</b>s <b>age</b>nt <b>too</b>ls | **AgentCore Gateway ([MCP](00-ml-basics.md#ai-agents))** |
| <b>Age</b>nt-<b>t</b>o-<b>age</b>nt <b>collabo</b>ration | **Multi-agent collaboration / Agent-to-Agent protocol (A2A)** |
| <b>Lar</b>ge <b>Lang</b>uage <b>Mod</b>el (LLM) <b>does</b>n't <b>f</b>it <b>o</b>ne GPU | **Tensor parallelism**; <b>chea</b>per GPU → **[quantization](00-ml-basics.md#model-compression)** |
| ML <b>work</b>flow <b>wi</b>th <b>regi</b>stry/<b>line</b>age | **SageMaker Pipelines** |
| <b>Cro</b>ss-<b>sta</b>ck <b>val</b>ues | **Exports/ImportValue** <b>o</b>r <b>Param</b>eter <b>Sto</b>re |
| <b>Ext</b>ra <b>libr</b>ary <b>i</b>n <b>frame</b>work <b>conta</b>iner | **Extend Deep Learning Container (DLC)** / <b>requir</b>ements.txt |
| <b>Inv</b>oke <b>endp</b>oint <b>priva</b>tely | **`sagemaker.runtime` interface endpoint** |
| <b>N</b>o <b>conta</b>iner <b>egr</b>ess | **Network isolation** |
| <b>L</b>ow-<b>lev</b>el <b>dep</b>loy | <b>cre</b>ate_model → <b>cre</b>ate_endpoint_config → <b>cre</b>ate_endpoint |
| <b>Sca</b>le <b>re</b>al-<b>ti</b>me <b>endp</b>oint | **`InvocationsPerInstance`** <b>tar</b>get <b>trac</b>king |
| <b>Asy</b>nc <b>sca</b>le <b>fr</b>om <b>ze</b>ro | **Backlog metrics** |
| <b>Pi</b>ck <b>inst</b>ance + <b>scal</b>ing <b>tar</b>get | **Inference Recommender** |
| <b>N</b>ew <b>do</b>cs <b>searc</b>hable | **KB ingestion job** |
| <b>Age</b>nt <b>remem</b>bers <b>prefer</b>ences | **AgentCore Memory / agent memory** |
| <b>Id</b>le GPU <b>mod</b>els | **Scale to zero** (<b>infer</b>ence <b>compo</b>nents/<b>asy</b>nc) |
| <b>Can</b>ary <b>wi</b>th <b>au</b>to-<b>roll</b>back | **Deployment guardrails + alarms** |
| <b>Hu</b>ge GPU <b>fle</b>et <b>upd</b>ate | **Rolling deployment** |
| CI <b>can</b>'t <b>sta</b>rt <b>trai</b>ning <b>j</b>ob | **`iam:PassRole`** |
| <b>Dep</b>loy <b>on</b>ly <b>bet</b>ter <b>mod</b>els | **ConditionStep** <b>o</b>n <b>evalu</b>ation |
| <b>Retr</b>ain <b>o</b>n [<b>dri</b>ft](00-ml-basics.md#drift) | **Model Monitor → EventBridge → Pipelines** |
| <b>Appr</b>oved <b>mod</b>els <b>on</b>ly | **[Model Registry](00-ml-basics.md#model-registry) approval → EventBridge** |
| <b>Ro</b>ll <b>ba</b>ck <b>age</b>nt | **Repoint alias** |
| <b>Dai</b>ly KB <b>refr</b>esh | **EventBridge → StartIngestionJob** |

### Operate, monitor, secure

| <b>I</b>f <b>t</b>he <b>scen</b>ario <b>sa</b>ys… | <b>D</b>o… |
|---|---|
| <b>Inp</b>ut <b>dri</b>ft | **Model Monitor data quality** |
| <b>Accu</b>racy <b>dri</b>ft (<b>lab</b>els <b>lat</b>er) | **Model quality monitor** + <b>gro</b>und <b>tru</b>th |
| <b>Feat</b>ure <b>impor</b>tance <b>chan</b>ged | **Feature attribution drift** |
| GenAI <b>late</b>ncy/<b>tok</b>ens/<b>tra</b>ces | **CloudWatch generative AI observability** |
| <b>Age</b>nt <b>to</b>ol <b>fail</b>ures/<b>loo</b>ps | **AgentCore Observability**, <b>itera</b>tion <b>lim</b>its, <b>ala</b>rms |
| <b>Respo</b>nses <b>c</b>ut <b>o</b>ff | **`max_tokens` truncation**/<b>str</b>eam <b>time</b>out |
| <b>Busi</b>ness [<b>A</b>/<b>B</b>](00-ml-basics.md#online-vs-offline-evaluation) <b>te</b>st | **Production variants weights** |
| <b>Mod</b>el <b>v</b>s <b>over</b>head <b>late</b>ncy | **`ModelLatency` vs `OverheadLatency`** |
| <b>Chea</b>pest <b>transf</b>ormer <b>infer</b>ence | **Inferentia2** |
| <b>Availa</b>bility <b>Zo</b>ne (AZ) <b>resil</b>ience | **≥ 2 instances** |
| <b>Spe</b>nd <b>ale</b>rts | **Budgets**; <b>p</b>er-<b>a</b>pp FM <b>co</b>st → **application inference profiles + tags** |
| <b>Blo</b>ck <b>expen</b>sive <b>inst</b>ance <b>typ</b>es | **IAM/Service Control Policy (SCP) `sagemaker:InstanceTypes`** |
| <b>Lo</b>ng-<b>te</b>rm <b>SageM</b>aker <b>usa</b>ge | **SageMaker Savings Plans** |
| <b>Rese</b>rved GPUs <b>f</b>or <b>a</b> <b>r</b>un | **Training Plans / Capacity Blocks** |
| <b>Lo</b>ng <b>ch</b>at <b>histo</b>ries <b>cos</b>tly | **Summarize/truncate, prompt caching** |
| <b>Offl</b>ine LLM <b>j</b>ob | **Batch inference** |
| <b>Vec</b>tor <b>co</b>st <b>grow</b>ing | **Smaller dims/quantization/S3 Vectors** |
| <b>Ima</b>ge <b>Com</b>mon <b>Vulnerab</b>ilities <b>a</b>nd <b>Expos</b>ures <b>entr</b>ies (CVEs) <b>i</b>n <b>pipe</b>line | **Inspector** |
| <b>Co</b>de <b>vulnerab</b>ilities | **CodeGuru Security** (<b>end</b>ed; <b>sti</b>ll <b>i</b>n <b>ex</b>am <b>gui</b>de) |
| <b>Pers</b>ona <b>lea</b>st-<b>privi</b>lege <b>rol</b>es | **SageMaker Role Manager** |
| <b>Enfo</b>rce VPC/<b>K</b>ey <b>Manag</b>ement <b>Serv</b>ice (KMS) <b>o</b>n <b>jo</b>bs | **IAM/SCP condition keys** |
| <b>W</b>ho <b>dele</b>ted <b>endp</b>oint | **CloudTrail**; <b>con</b>fig <b>compl</b>iance → **Config** |
| <b>Distri</b>buted <b>trai</b>ning <b>han</b>gs <b>i</b>n <b>Virt</b>ual <b>Priv</b>ate <b>Clo</b>ud (VPC) | **Self-referencing Security Group (SG)** |
| <b>Qui</b>ck <b>Bedr</b>ock <b>acc</b>ess <b>fr</b>om <b>a</b> <b>k</b>ey-<b>on</b>ly <b>to</b>ol | **Short-term Bedrock Application Programming Interface (API) key** |
| <b>Produ</b>ction <b>Bedr</b>ock <b>acc</b>ess | **Identity and Access Management (IAM) role** |
| <b>Ma</b>sk PII / <b>blo</b>ck <b>injec</b>tion / <b>red</b>uce [<b>halluci</b>nation](00-ml-basics.md#hallucination) | **Guardrails** (<b>sensi</b>tive <b>in</b>fo, <b>pro</b>mpt <b>att</b>ack, <b>groun</b>ding) |

## Top traps

1. <b>Fi</b>le <b>mo</b>de <b>downl</b>oads <b>a</b>ll <b>da</b>ta; <b>Pi</b>pe/<b>Fast</b>File <b>str</b>eam.
2. <b>F</b>it <b>transfor</b>mations <b>o</b>n <b>trai</b>ning <b>da</b>ta <b>on</b>ly (<b>leak</b>age).
3. <b>Accu</b>racy <b>misl</b>eads <b>wi</b>th [<b>imbal</b>ance](00-ml-basics.md#class-imbalance).
4. <b>Vec</b>tor <b>dimen</b>sion = <b>embed</b>ding <b>mod</b>el <b>out</b>put; <b>chan</b>ging <b>mod</b>els → <b>r</b>e-<b>emb</b>ed.
5. <b>Fi</b>ne-<b>tun</b>ing = <b>labe</b>led; <b>conti</b>nued <b>p</b>re-<b>trai</b>ning = <b>unlab</b>eled.
6. <b>Sp</b>ot <b>trai</b>ning <b>nee</b>ds <b>checkp</b>oints.
7. <b>Serve</b>rless <b>infer</b>ence <b>h</b>as <b>n</b>o GPUs.
8. <b>Mul</b>ti-<b>Mod</b>el <b>Endp</b>oint (MME) = <b>sa</b>me <b>frame</b>work; <b>mul</b>ti-<b>conta</b>iner = <b>diffe</b>rent <b>frame</b>works.
9. <b>Conta</b>iner <b>mu</b>st <b>ser</b>ve `/ping` <b>a</b>nd `/invocations` <b>o</b>n 8080.
10. <b>Mod</b>el <b>qual</b>ity <b>monit</b>oring <b>nee</b>ds <b>gro</b>und <b>tru</b>th.
11. <b>Sha</b>dow ≠ <b>A</b>/<b>B</b>.
12. `iam:PassRole` <b>f</b>or <b>SageM</b>aker <b>jo</b>bs.
13. <b>Netw</b>ork <b>isola</b>tion <b>blo</b>cks <b>a</b>ll <b>egr</b>ess.
14. <b>Pre</b>fer IAM <b>rol</b>es <b>ov</b>er <b>Bedr</b>ock API <b>ke</b>ys.
15. BLEU = <b>transl</b>ation, ROUGE = <b>summari</b>zation.

## Numbers

| <b>It</b>em | <b>Val</b>ue |
|---|---|
| <b>Re</b>al-<b>ti</b>me <b>endp</b>oint | 25 MB <b>payl</b>oad, 60 <b>s</b> <b>p</b>er <b>requ</b>est (8 <b>m</b>in <b>strea</b>ming) |
| <b>Asy</b>nc <b>infer</b>ence | <b>u</b>p <b>t</b>o 1 GB <b>payl</b>oad, 1 <b>ho</b>ur <b>proce</b>ssing, <b>sca</b>le <b>t</b>o <b>ze</b>ro |
| <b>Serve</b>rless <b>infer</b>ence | 1–6 GB <b>mem</b>ory, <b>Cent</b>ral <b>Proce</b>ssing <b>Un</b>it (CPU) <b>on</b>ly, <b>m</b>ax <b>concur</b>rency <b>p</b>er <b>endp</b>oint |
| <b>Mul</b>ti-<b>conta</b>iner <b>endp</b>oint | <b>u</b>p <b>t</b>o 15 <b>conta</b>iners |
| <b>Kine</b>sis <b>sha</b>rd | 1 MB/<b>s</b> <b>o</b>r 1,000 <b>r</b>ec/<b>s</b> <b>i</b>n, 2 MB/<b>s</b> <b>o</b>ut |
| <b>Bedr</b>ock <b>bat</b>ch <b>infer</b>ence | ~50% <b>chea</b>per <b>th</b>an <b>o</b>n-<b>dem</b>and |
| <b>Sho</b>rt-<b>te</b>rm <b>Bedr</b>ock API <b>k</b>ey | ≤ 12 <b>h</b> (<b>sess</b>ion <b>len</b>gth) |
| <b>SageM</b>aker <b>Savi</b>ngs <b>Pla</b>ns | 1 <b>o</b>r 3 <b>yea</b>rs, <b>u</b>p <b>t</b>o ~64% |
| <b>Mana</b>ged <b>Sp</b>ot <b>Trai</b>ning | <b>u</b>p <b>t</b>o ~90% |
| <b>Mod</b>el <b>Moni</b>tor | <b>da</b>ta <b>qual</b>ity, <b>mod</b>el <b>qual</b>ity, <b>bi</b>as <b>dri</b>ft, <b>feat</b>ure <b>attrib</b>ution <b>dri</b>ft |
| <b>Clar</b>ify <b>p</b>re-<b>trai</b>ning <b>bi</b>as | CI, DPL, <b>Kull</b>back-<b>Leib</b>ler <b>diver</b>gence (KL), <b>Jen</b>sen-<b>Shan</b>non <b>diver</b>gence (JS), LP, <b>Tot</b>al <b>Varia</b>tion <b>Dist</b>ance (TVD), <b>Kolmo</b>gorov-<b>Smir</b>nov (KS), <b>Condit</b>ional <b>Demogr</b>aphic <b>Dispa</b>rity (CDD) |
