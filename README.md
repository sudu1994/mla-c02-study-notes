# AWS Certified Machine Learning Engineer – Associate (MLA-C02) Study Notes

<b>Se</b>lf-<b>conta</b>ined <b>stu</b>dy <b>not</b>es <b>f</b>or **MLA-C02**, <b>t</b>he <b>upda</b>ted ML <b>Engi</b>neer <b>Assoc</b>iate <b>ex</b>am (<b>be</b>ta <b>fr</b>om <b>Septe</b>mber 29, 2026; MLA-C01 <b>reti</b>red <b>i</b>n <b>Engl</b>ish <b>o</b>n <b>Septe</b>mber 28, 2026). <b>Bui</b>lt <b>fr</b>om <b>t</b>he <b>offi</b>cial MLA-C02 <b>ex</b>am <b>gui</b>de <b>a</b>nd <b>i</b>ts <b>i</b>n-<b>sco</b>pe <b>serv</b>ice <b>li</b>st. C02 <b>kee</b>ps <b>t</b>he <b>sa</b>me <b>fo</b>ur <b>doma</b>ins <b>b</b>ut <b>ad</b>ds <b>gener</b>ative AI (<b>Bedr</b>ock, RAG, <b>age</b>nts, FM <b>customi</b>zation <b>a</b>nd <b>evalu</b>ation) <b>throu</b>ghout. <b>Eve</b>ry <b>te</b>rm <b>i</b>s <b>defi</b>ned <b>whe</b>re <b>i</b>t's <b>us</b>ed.

## How to study with this repo

1. **Start with the four domain files, in order (01 → 04).** <b>Th</b>ey <b>a</b>re **self-contained and explain everything from zero**: <b>n</b>o <b>pri</b>or AWS <b>assoc</b>iate <b>o</b>r ML <b>knowl</b>edge <b>i</b>s <b>nee</b>ded. <b>Eve</b>ry <b>serv</b>ice <b>a</b>nd ML <b>conc</b>ept <b>i</b>s <b>expla</b>ined <b>i</b>n <b>pla</b>in <b>Engl</b>ish (<b>wh</b>at <b>i</b>t <b>i</b>s, <b>w</b>hy <b>i</b>t <b>exi</b>sts, <b>h</b>ow <b>i</b>t <b>wor</b>ks), <b>th</b>en <b>h</b>ow <b>t</b>o <b>cho</b>ose <b>betw</b>een <b>opti</b>ons, <b>th</b>en <b>t</b>he **exam traps** (<b>scen</b>ario <b>wor</b>ds → <b>ans</b>wer). <b>Ea</b>ch <b>fi</b>le <b>sta</b>rts <b>wi</b>th <b>a</b>ll <b>offi</b>cial <b>ski</b>lls (🆕 = <b>add</b>ed <b>i</b>n C02), <b>a</b>nd <b>en</b>ds <b>wi</b>th <b>gotc</b>has <b>a</b>nd <b>a</b> <b>qui</b>ck-<b>rec</b>all <b>summ</b>ary.
2. **Use [00-ml-basics.md](00-ml-basics.md) as an optional deeper reference.** <b>Ea</b>ch <b>ent</b>ry <b>giv</b>es <b>wh</b>at <b>t</b>he <b>conc</b>ept <b>i</b>s, <b>a</b>n <b>exam</b>ple, <b>a</b>nd <b>whe</b>re <b>i</b>t <b>sho</b>ws <b>u</b>p <b>i</b>n AWS (<b>spl</b>its, <b>overfi</b>tting, <b>metr</b>ics, <b>feat</b>ure <b>engine</b>ering, <b>algor</b>ithms, GenAI, <b>explain</b>ability, MLOps). <b>Dom</b>ain <b>fil</b>es <b>li</b>nk <b>t</b>o <b>i</b>t, <b>b</b>ut <b>y</b>ou <b>d</b>o <b>n</b>ot <b>ne</b>ed <b>t</b>o <b>re</b>ad <b>i</b>t <b>fir</b>st.
3. **Review [05-cheat-sheet.md](05-cheat-sheet.md)** <b>bef</b>ore <b>t</b>he <b>ex</b>am.
4. **Look up abbreviations in [00-abbreviations-glossary.md](00-abbreviations-glossary.md).** <b>Ea</b>ch <b>i</b>s <b>al</b>so <b>spel</b>led <b>o</b>ut <b>o</b>n <b>fir</b>st <b>u</b>se <b>i</b>n <b>eve</b>ry <b>fi</b>le; <b>ins</b>ide <b>brac</b>kets <b>t</b>he <b>abbrev</b>iation <b>us</b>es <b>squ</b>are <b>brac</b>kets.

## Files

| <b>Fi</b>le | <b>Dom</b>ain | <b>Wei</b>ght |
|---|---|---|
| [00-<b>m</b>l-<b>bas</b>ics.<b>m</b>d](00-ml-basics.md) | <b>T</b>he 101 <b>lay</b>er <b>f</b>or ML <b>a</b>nd GenAI | — |
| [01-<b>da</b>ta-<b>prepar</b>ation.<b>m</b>d](01-data-preparation.md) | <b>Dom</b>ain 1: <b>Da</b>ta <b>Prepar</b>ation <b>f</b>or ML <b>a</b>nd AI | 28% |
| [02-<b>mod</b>el-<b>develo</b>pment.<b>m</b>d](02-model-development.md) | <b>Dom</b>ain 2: ML <b>Mod</b>el <b>a</b>nd FM <b>Develo</b>pment | 24% |
| [03-<b>deplo</b>yment-<b>orchest</b>ration.<b>m</b>d](03-deployment-orchestration.md) | <b>Dom</b>ain 3: <b>Deplo</b>yment <b>a</b>nd <b>Orchest</b>ration <b>o</b>f ML <b>a</b>nd AI <b>Workf</b>lows | 24% |
| [04-<b>oper</b>ate-<b>moni</b>tor-<b>sec</b>ure.<b>m</b>d](04-operate-monitor-secure.md) | <b>Dom</b>ain 4: <b>Opera</b>ting, <b>Monit</b>oring, <b>a</b>nd <b>Secu</b>ring ML <b>a</b>nd AI <b>Solut</b>ions | 24% |
| [05-<b>che</b>at-<b>she</b>et.<b>m</b>d](05-cheat-sheet.md) | <b>Deci</b>sion <b>tab</b>les, <b>tra</b>ps, <b>numb</b>ers | — |
| [00-<b>abbrevi</b>ations-<b>glos</b>sary.<b>m</b>d](00-abbreviations-glossary.md) | <b>A</b>–<b>Z</b> <b>abbrevi</b>ations | — |

## Overlap tags

`[also: AIP]` (<b>Gener</b>ative AI <b>Devel</b>oper <b>Profes</b>sional), `[also: AIF]` (AI <b>Practi</b>tioner), `[also: DEA]` (<b>Da</b>ta <b>Engi</b>neer <b>Assoc</b>iate), `[also: DOP]` (DevOps <b>Engi</b>neer <b>Profes</b>sional), `[also: SAA]` <b>ma</b>rk <b>sha</b>red <b>mate</b>rial. <b>Every</b>thing <b>i</b>s <b>sti</b>ll <b>cove</b>red <b>i</b>n <b>fu</b>ll <b>he</b>re.

## Exam at a glance

- GA <b>for</b>mat <b>p</b>er <b>t</b>he <b>gui</b>de: 50 <b>sco</b>red + 15 <b>unsc</b>ored <b>quest</b>ions, <b>pass</b>ing <b>sco</b>re 720/1000, <b>mult</b>iple <b>cho</b>ice <b>a</b>nd <b>mult</b>iple <b>resp</b>onse. <b>T</b>he <b>be</b>ta <b>fo</b>rm <b>i</b>s 85 <b>quest</b>ions <b>i</b>n 170 <b>minu</b>tes. <b>Ex</b>am <b>co</b>de <b>prin</b>ted <b>o</b>n <b>t</b>he <b>land</b>ing <b>pa</b>ge: ME1-C02.
- <b>Remo</b>ved <b>fr</b>om C01: <b>N</b>eo/<b>ed</b>ge <b>optimi</b>zation, BYOC <b>a</b>s <b>a</b> <b>nam</b>ed <b>ski</b>ll, <b>mod</b>el <b>si</b>ze <b>reduc</b>tion <b>a</b>s <b>a</b> <b>nam</b>ed <b>ski</b>ll, EventBridge <b>infrast</b>ructure <b>monit</b>oring, <b>provis</b>ioned <b>concur</b>rency/<b>quo</b>ta <b>troubles</b>hooting.
- <b>Offi</b>cial <b>gui</b>de: https://docs.aws.amazon.com/aws-certification/latest/machine-learning-engineer-associate-02/machine-learning-engineer-associate-02.html

> <b>New</b>er <b>serv</b>ices (S3 <b>Vect</b>ors, AgentCore, <b>Bedr</b>ock API <b>ke</b>ys, <b>Cus</b>tom <b>Mod</b>el <b>Imp</b>ort, <b>gener</b>ative AI <b>observa</b>bility) <b>a</b>re <b>descr</b>ibed <b>a</b>s <b>f</b>ar <b>a</b>s AWS's <b>offi</b>cial <b>documen</b>tation <b>descr</b>ibes <b>th</b>em; <b>che</b>ck <b>t</b>he <b>cons</b>ole <b>f</b>or <b>t</b>he <b>lat</b>est <b>lim</b>its.

## Service status (checked December 11, 2026)

AWS <b>h</b>as <b>clo</b>sed <b>seve</b>ral <b>serv</b>ices <b>th</b>at <b>the</b>se <b>not</b>es <b>cov</b>er. <b>Th</b>ey <b>c</b>an <b>sti</b>ll <b>b</b>e <b>ex</b>am <b>answ</b>ers, <b>s</b>o <b>lea</b>rn <b>th</b>em.

| <b>Serv</b>ice | <b>Sta</b>tus |
|---|---|
| **Bedrock Agents** | <b>N</b>ow "<b>Clas</b>sic", <b>clo</b>sed <b>t</b>o <b>n</b>ew <b>custo</b>mers <b>Ju</b>ly 30, 2026; <b>u</b>se **AgentCore** |
| **Ground Truth, A2I, Clarify, Model Monitor, Debugger, Role Manager** | <b>Clo</b>sed <b>t</b>o <b>n</b>ew <b>custo</b>mers <b>Ju</b>ly 30, 2026 |
| **Amazon Kendra** | <b>Clo</b>sed <b>t</b>o <b>n</b>ew <b>custo</b>mers <b>Ju</b>ly 30, 2026 |
| **Ground Truth Plus** | <b>End</b>ed <b>Ju</b>ne 30, 2026 |
| **CodeGuru Security** | <b>End</b>ed <b>Nove</b>mber 20, 2025 |
| **S3 Select, S3 Object Lambda** | <b>Clo</b>sed <b>t</b>o <b>n</b>ew <b>custo</b>mers |
