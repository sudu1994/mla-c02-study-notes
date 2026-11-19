# MLA-C02 Cheat Sheet

> 🔰 New to a term? Concepts link to plain-English explanations in [the basics page](00-ml-basics.md) on first mention, and every abbreviation is spelled out on first use and listed in the [glossary](00-abbreviations-glossary.md).

> Rapid review: "if the scenario says X → do Y," traps and numbers. Domains: Data Preparation 28%, Model & Foundation Model (FM) Development 24%, Deployment & Orchestration 24%, Operate/Monitor/Secure 24%. Scored content 50 questions + 15 unscored at GA (the beta form is 85 questions / 170 minutes); pass 720/1000.

## Keyword → answer decoder

### Data preparation

| If the scenario says… | Do… |
|---|---|
| Training waits for dataset download | **FastFile/Pipe mode** or **FSx for Lustre** |
| Shared files across training/notebooks | **Elastic File System (EFS)** |
| Train on DynamoDB data | **Export to Simple Storage Service (S3)** |
| [Real-time](00-ml-basics.md#inference-modes) windowed [features](00-ml-basics.md#features-labels-and-examples) | **Managed Service for Apache Flink** → Feature Store online |
| Stream to S3 as [Parquet](00-ml-basics.md#file-formats), least code | **Data Firehose** (format conversion) |
| Existing Kafka | **Managed Streaming for Apache Kafka (MSK)** |
| Columnar, cheap analytics | **Parquet** |
| Bedrock [fine-tuning](00-ml-basics.md#model-customization-options) data | **JSONL** prompt/completion or conversation format |
| Visual Machine Learning (ML) data prep + [leakage](00-ml-basics.md#data-leakage)/imbalance report | **Data Wrangler** |
| No-code cleaning for analysts | **Glue DataBrew** |
| Custom preprocessing scripts managed | **SageMaker Processing** |
| Same features for training and [inference](00-ml-basics.md#machine-learning) | **Feature Store** (online + offline) |
| Point-in-time training set | **Offline store** time travel |
| Semantic search in PostgreSQL | **pgvector** |
| Hybrid keyword + vector at scale | **OpenSearch** |
| Cheapest huge vector storage | **S3 Vectors** |
| Text/images in one vector space | **[Multimodal](00-ml-basics.md#foundation-model-and-llm) [embeddings](00-ml-basics.md#embeddings-and-vector-databases)** |
| Scanned docs → text | **Textract**; audio → **Transcribe** |
| Chunks lose context | **Hierarchical/semantic [chunking](00-ml-basics.md#chunking)**, overlap |
| Restrict retrieval by department | **Metadata + filters** |
| Find Personally Identifiable Information (PII) in S3 | **Macie**; redact text → **Comprehend** |
| Teach style/format | **Fine-tuning** (labeled pairs) |
| Teach domain vocabulary | **Continued pre-training** (unlabeled) |
| Smaller cheaper model | **Distillation** |
| Stop pipeline on bad data | **Glue Data Quality (DQDL)** |
| Label images cheaply | **Ground Truth + automated [labeling](00-ml-basics.md#labeling)** |
| Sensitive data labeled by staff | **Private workforce** |
| Fully managed labeling | **Ground Truth Plus** |
| Label [bias](00-ml-basics.md#bias-in-data) before training | **Clarify pre-training (CI, Difference in Proportions of Labels [DPL])** |
| Rare class | **Synthetic Minority Over-sampling Technique (SMOTE)/oversample, class weights**, [F1](00-ml-basics.md#classification-metrics)/PR-AUC |
| Skewed numeric feature | **Log transform** |
| Different scales for k-means | **Standardize/normalize** |
| Fuzzy duplicates | **Glue FindMatches** |

### Model development

| If the scenario says… | Do… |
|---|---|
| Common task, no ML team | **Artificial Intelligence (AI) service** (Textract, Comprehend, Rekognition…) |
| Answers from private, changing docs | **[Retrieval-Augmented Generation [RAG]](00-ml-basics.md#rag) (Knowledge Bases)** |
| Cheapest adequate FM | **Bedrock model evaluation** of smaller models |
| Route easy prompts to cheap model | **Intelligent Prompt Routing** |
| Adapt FM cheaply, keep general skills | **Parameter-Efficient Fine-Tuning (PEFT)/Low-Rank Adaptation (LoRA)** |
| Exact codes missed by retrieval | **Hybrid search** |
| Wrong ordering of chunks | **[Reranking](00-ml-basics.md#reranking)** |
| Relationship questions | **GraphRAG (Neptune Analytics)** |
| Questions over warehouse tables | **Structured data KB (text-to-SQL)** |
| Explainable credit decisions | Interpretable model + **Clarify [SHapley Additive exPlanations [SHAP]](00-ml-basics.md#shap)** |
| Tabular accuracy | **XGBoost** |
| Many related time series | **DeepAR** |
| Anomalies | **Random Cut Forest**; suspicious IP addresses (IPs) → **Internet Protocol (IP) Insights** |
| Sparse click data | **Factorization Machines** |
| Existing PyTorch code | **Script mode** |
| [Learning rate](00-ml-basics.md#epoch-batch-step-and-learning-rate) range 1e-5–1e-1 | **Log scaling** in Automatic Model Tuning (AMT) |
| Efficient tuning | **Bayesian/Hyperband + early stopping + warm start** |
| Cheap training | **Managed Spot + checkpoints** |
| Big data | **Data parallel**; big model → **[model parallel](00-ml-basics.md#distributed-training)/Fully Sharded Data Parallel (FSDP)** |
| Val [loss](00-ml-basics.md#loss-function-and-gradient-descent) ↑ train loss ↓ | **[Overfitting](00-ml-basics.md#overfitting-and-underfitting)** → regularize/early stop |
| Loss NaN | **Lower learning rate**/clip gradients |
| [Graphics Processing Unit [GPU]](00-ml-basics.md#gpu-accelerators-and-instance-families) OOM | **Smaller batch**, mixed precision |
| Fine-tuned model forgot basics | **[Catastrophic forgetting](00-ml-basics.md#catastrophic-forgetting)** → LoRA/mixed data |
| Track runs | **MLflow on SageMaker** |
| Validate on live traffic w/o impact | **Shadow test** |
| Stop training on vanishing gradients | **Debugger rule** |
| Low GPU utilization | **Profiler** → data loading |
| Summaries vs references | **Recall-Oriented Understudy for Gisting Evaluation (ROUGE)**; translation → **[Bilingual Evaluation Understudy [BLEU]](00-ml-basics.md#nlp-and-generation-metrics)**; paraphrases → **BERTScore** |
| Judge quality at scale | **LLM-as-a-judge** |
| Subjective quality by people | **Bedrock human evaluation** |
| Low-confidence → human review | **Amazon Augmented AI (A2I)** |
| Measure retrieval quality | **KB retrieve-only evaluation** |
| Version/compare prompts | **Prompt Management** |

### Deployment and orchestration

| If the scenario says… | Do… |
|---|---|
| Intermittent traffic, cold starts OK | **Serverless inference** |
| Large payload, long processing, scale to zero | **Async inference** |
| Score whole dataset offline | **Batch transform** |
| Thousands of per-tenant models | **Multi-model endpoint** |
| Preprocess + model in one endpoint | **Inference pipeline** |
| Several Large Language Models (LLMs) sharing Graphics Processing Units (GPUs), independent scaling | **Inference components** |
| Fine-tuned Bedrock model invocation | **Provisioned Throughput** (unless on-demand supported) |
| Bring Llama weights, serverless | **Bedrock Custom Model Import** |
| Agent with Application Programming Interfaces (APIs) + KB | **Bedrock Agents** (action groups) |
| Host any-framework agent with session isolation | **AgentCore Runtime** |
| APIs as agent tools | **AgentCore Gateway ([MCP](00-ml-basics.md#ai-agents))** |
| Agent-to-agent collaboration | **Multi-agent collaboration / Agent-to-Agent protocol (A2A)** |
| Large Language Model (LLM) doesn't fit one GPU | **Tensor parallelism**; cheaper GPU → **[quantization](00-ml-basics.md#model-compression)** |
| ML workflow with registry/lineage | **SageMaker Pipelines** |
| Cross-stack values | **Exports/ImportValue** or Parameter Store |
| Extra library in framework container | **Extend Deep Learning Container (DLC)** / requirements.txt |
| Invoke endpoint privately | **`sagemaker.runtime` interface endpoint** |
| No container egress | **Network isolation** |
| Low-level deploy | create_model → create_endpoint_config → create_endpoint |
| Scale real-time endpoint | **`InvocationsPerInstance`** target tracking |
| Async scale from zero | **Backlog metrics** |
| Pick instance + scaling target | **Inference Recommender** |
| New docs searchable | **KB ingestion job** |
| Agent remembers preferences | **AgentCore Memory / agent memory** |
| Idle GPU models | **Scale to zero** (inference components/async) |
| Canary with auto-rollback | **Deployment guardrails + alarms** |
| Huge GPU fleet update | **Rolling deployment** |
| CI can't start training job | **`iam:PassRole`** |
| Deploy only better models | **ConditionStep** on evaluation |
| Retrain on [drift](00-ml-basics.md#drift) | **Model Monitor → EventBridge → Pipelines** |
| Approved models only | **[Model Registry](00-ml-basics.md#model-registry) approval → EventBridge** |
| Roll back agent | **Repoint alias** |
| Daily KB refresh | **EventBridge → StartIngestionJob** |

### Operate, monitor, secure

| If the scenario says… | Do… |
|---|---|
| Input drift | **Model Monitor data quality** |
| Accuracy drift (labels later) | **Model quality monitor** + ground truth |
| Feature importance changed | **Feature attribution drift** |
| GenAI latency/tokens/traces | **CloudWatch generative AI observability** |
| Agent tool failures/loops | **AgentCore Observability**, iteration limits, alarms |
| Responses cut off | **`max_tokens` truncation**/stream timeout |
| Business [A/B](00-ml-basics.md#online-vs-offline-evaluation) test | **Production variants weights** |
| Model vs overhead latency | **`ModelLatency` vs `OverheadLatency`** |
| Cheapest transformer inference | **Inferentia2** |
| Availability Zone (AZ) resilience | **≥ 2 instances** |
| Spend alerts | **Budgets**; per-app FM cost → **application inference profiles + tags** |
| Block expensive instance types | **IAM/Service Control Policy (SCP) `sagemaker:InstanceTypes`** |
| Long-term SageMaker usage | **SageMaker Savings Plans** |
| Reserved GPUs for a run | **Training Plans / Capacity Blocks** |
| Long chat histories costly | **Summarize/truncate, prompt caching** |
| Offline LLM job | **Batch inference** |
| Vector cost growing | **Smaller dims/quantization/S3 Vectors** |
| Image Common Vulnerabilities and Exposures entries (CVEs) in pipeline | **Inspector** |
| Code vulnerabilities | **CodeGuru Security** |
| Persona least-privilege roles | **SageMaker Role Manager** |
| Enforce VPC/Key Management Service (KMS) on jobs | **IAM/SCP condition keys** |
| Who deleted endpoint | **CloudTrail**; config compliance → **Config** |
| Distributed training hangs in Virtual Private Cloud (VPC) | **Self-referencing Security Group (SG)** |
| Quick Bedrock access from a key-only tool | **Short-term Bedrock Application Programming Interface (API) key** |
| Production Bedrock access | **Identity and Access Management (IAM) role** |
| Mask PII / block injection / reduce [hallucination](00-ml-basics.md#hallucination) | **Guardrails** (sensitive info, prompt attack, grounding) |

## Top traps

1. File mode downloads all data; Pipe/FastFile stream.
2. Fit transformations on training data only (leakage).
3. Accuracy misleads with [imbalance](00-ml-basics.md#class-imbalance).
4. Vector dimension = embedding model output; changing models → re-embed.
5. Fine-tuning = labeled; continued pre-training = unlabeled.
6. Spot training needs checkpoints.
7. Serverless inference has no GPUs.
8. Multi-Model Endpoint (MME) = same framework; multi-container = different frameworks.
9. Container must serve `/ping` and `/invocations` on 8080.
10. Model quality monitoring needs ground truth.
11. Shadow ≠ A/B.
12. `iam:PassRole` for SageMaker jobs.
13. Network isolation blocks all egress.
14. Prefer IAM roles over Bedrock API keys.
15. BLEU = translation, ROUGE = summarization.

## Numbers

| Item | Value |
|---|---|
| Real-time endpoint | 6 MB payload, 60 s per request |
| Async inference | up to 1 GB payload, 1 hour processing, scale to zero |
| Serverless inference | 1–6 GB memory, Central Processing Unit (CPU) only, max concurrency per endpoint |
| Multi-container endpoint | up to 15 containers |
| Kinesis shard | 1 MB/s or 1,000 rec/s in, 2 MB/s out |
| Bedrock batch inference | ~50% cheaper than on-demand |
| Short-term Bedrock API key | ≤ 12 h (session length) |
| SageMaker Savings Plans | 1 or 3 years, up to ~64% |
| Managed Spot Training | up to ~90% |
| Model Monitor | data quality, model quality, bias drift, feature attribution drift |
| Clarify pre-training bias | CI, DPL, Kullback-Leibler divergence (KL), Jensen-Shannon divergence (JS), LP, Total Variation Distance (TVD), Kolmogorov-Smirnov (KS), Conditional Demographic Disparity (CDD) |
