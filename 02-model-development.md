# Domain 2: ML Model and Foundation Model (FM) Development (24%)

> 🔰 New to a term? Concepts link to plain-English explanations in [the basics page](00-ml-basics.md) on first mention, and every abbreviation is spelled out on first use and listed in the [glossary](00-abbreviations-glossary.md).

> **About 12 of the 50 scored questions.**
>
> Tests whether you can pick the right modeling approach (Artificial Intelligence [AI] service, [foundation model](00-ml-basics.md#foundation-model-and-llm), [Retrieval-Augmented Generation [RAG]](00-ml-basics.md#rag), built-in algorithm or custom model), train/tune/customize it efficiently, and evaluate it properly for both traditional Machine Learning (ML) and generative AI.
>
> Tags like `[also: AIP]` mark material you met in another exam. It is still covered in full here.

## Table of contents

- [Exam tasks and skills](#exam-tasks-and-skills)
- [Task 2.1: Choose modeling approaches](#task-21-choose-modeling-approaches)
- [Task 2.2: Train, fine-tune and customize models](#task-22-train-fine-tune-and-customize-models)
- [Task 2.3: Analyze and evaluate performance](#task-23-analyze-and-evaluate-performance)
- [Gotchas and exam traps](#gotchas-and-exam-traps)
- [Quick-recall summary](#quick-recall-summary)

## Exam tasks and skills

> Summarized from the official MLA-C02 exam guide. Exact wording: https://docs.aws.amazon.com/aws-certification/latest/machine-learning-engineer-associate-02/machine-learning-engineer-associate-02.html

### Task 2.1: Choose appropriate modeling approaches
- **2.1.1** 🆕 Evaluate and select Bedrock Foundation Models (FMs) by task requirements and performance criteria.
- **2.1.2** 🆕 Identify [fine-tuning](00-ml-basics.md#model-customization-options) strategies for pre-trained FMs.
- **2.1.3** Compare/select ML models, GenAI models, algorithms and solution templates (interpretability, domain performance, latency).
- **2.1.4** 🆕 Evaluate trade-offs: custom solutions vs managed services vs pre-trained models vs FMs.
- **2.1.5** 🆕 Select RAG architecture patterns by use case.
- **2.1.6** Assess trade-offs between ML model performance, training time and cost.
- **2.1.7** 🆕 Assess trade-offs between AI model performance, latency and cost.
- **2.1.8** Apply Amazon Web Services (AWS) AI services to business problems (Textract, Rekognition, Comprehend, Transcribe).

### Task 2.2: Train, fine-tune and customize models
- **2.2.1** Apply SageMaker AI built-in algorithms and common ML libraries.
- **2.2.2** Configure SageMaker AI script mode with supported frameworks.
- **2.2.3** Implement hyperparameter optimization (Automatic Model Tuning [AMT]).
- **2.2.4** Reduce training time (early stopping, [distributed training](00-ml-basics.md#distributed-training)).
- **2.2.5** Prevent overfitting, [underfitting](00-ml-basics.md#overfitting-and-underfitting) and [catastrophic forgetting](00-ml-basics.md#catastrophic-forgetting).
- **2.2.6** Combine multiple models to improve performance or reduce cost.
- **2.2.7** Adjust fundamental [hyperparameters](00-ml-basics.md#hyperparameters-vs-parameters) (epochs, steps, [batch size](00-ml-basics.md#epoch-batch-step-and-learning-rate)).
- **2.2.8** 🆕 Apply customization techniques for AI (task-specific [prompt engineering](00-ml-basics.md#prompt-engineering), fine-tuning).
- **2.2.9** 🆕 Optimize retrieval components and embedding models.

### Task 2.3: Analyze and evaluate ML and AI performance
- **2.3.1** Run [reproducible](00-ml-basics.md#experiment-tracking) experiments (MLflow on SageMaker AI, Bedrock evaluations, Bedrock Prompt Management).
- **2.3.2** Create performance baselines and [drift](00-ml-basics.md#drift) detection.
- **2.3.3** Compare shadow variants with production variants.
- **2.3.4** Explain model outputs.
- **2.3.5** Debug model [convergence](00-ml-basics.md#loss-function-and-gradient-descent) issues.
- **2.3.6** Apply comprehensive evaluation for traditional ML and GenAI.
- **2.3.7** 🆕 Implement human evaluation frameworks (human-in-the-loop, text quality assessment).
- **2.3.8** 🆕 Apply Natural Language Processing (NLP) evaluation metrics (Bilingual Evaluation Understudy [BLEU], [Recall-Oriented Understudy for Gisting Evaluation [ROUGE]](00-ml-basics.md#nlp-and-generation-metrics), BERTScore, semantic similarity).
- **2.3.9** 🆕 Perform AI evaluation (output assessment, content quality, [bias](00-ml-basics.md#bias-in-data) detection, LLM-as-a-judge).
- **2.3.10** 🆕 Configure RAG system monitoring including retrieval accuracy.

---

## Task 2.1: Choose modeling approaches

### Build-vs-buy ladder (skill 2.1.4) 🆕 `[also: AIF, AIP]`

| Option | Effort / control | Use when |
|---|---|---|
| **AWS AI services** (Textract, Rekognition, Comprehend, Transcribe, Translate, Polly, Lex, Personalize) | Lowest effort, least control | Common task matches a service; no ML team; fast time to value |
| **Foundation models via Amazon Bedrock** (prompting) | Low effort; [serverless](00-ml-basics.md#inference-modes); pay per token | Generative tasks (summarize, chat, extract, classify) with general knowledge |
| **Bedrock + RAG (Knowledge Bases)** | Low–medium | Answers must use private/current data, with citations |
| **Bedrock customization** (fine-tune, continued pre-training, distillation) or **SageMaker JumpStart** fine-tuning | Medium | Style/format/domain behavior prompts can't achieve; cost reduction via smaller models |
| **SageMaker AI built-in algorithms / AutoML (Autopilot, Canvas)** | Medium | Tabular/time series/vision problems with your labeled data |
| **Custom training (script mode, own containers, HyperPod)** | Highest effort, full control | Novel architectures, special requirements, research, large-scale pre-training |

- **Trade-off factors**: time to market, accuracy needs, data availability ([labels](00-ml-basics.md#features-labels-and-examples)?), customization, explainability/regulation, latency, cost (per request vs per instance-hour), operational burden, data privacy (managed services keep data in your account/Region; Bedrock doesn't train on your data).
- **Exam triggers:** "extract fields from forms with no ML expertise" → **Textract**. "Chatbot answering from internal policies" → **Bedrock + Knowledge Bases**. "Predict churn from [tabular](00-ml-basics.md#data-types) data quickly with little code" → **SageMaker Canvas/Autopilot** or XGBoost built-in. "Unique [deep learning](00-ml-basics.md#neural-networks-and-deep-learning) architecture" → **script mode/custom container**.

### Selecting Bedrock foundation models (skill 2.1.1) 🆕 `[also: AIP]`

- **Selection criteria**: **task fit** (text generation, chat, code, summarization, [embeddings](00-ml-basics.md#embeddings-and-vector-databases), image generation, multimodal understanding), **quality** on your task (benchmark with **Bedrock model evaluation**), **[context window](00-ml-basics.md#tokens-and-context-window)** size, **latency** (time to first token, tokens/s; latency-optimized [inference](00-ml-basics.md#machine-learning)), **cost** (input/output token prices; smaller models cheaper), **modalities**, **languages**, **customization support** (which models support fine-tuning/distillation), **Region availability** and cross-Region inference profiles, **throughput quotas**, license/terms, tool use and structured output support, safety.
- **Model families (examples)**: **Amazon Nova** (Micro text-only fast/cheap; Lite/Pro multimodal; Premier most capable; Canvas images; Reel video; Sonic speech), **Amazon Titan** (embeddings, text, image), **Anthropic Claude** (reasoning, coding, long context), **Meta Llama**, **Mistral**, **Cohere** (Command, Embed, Rerank), **AI21 Jamba**, **DeepSeek**, **OpenAI open-weight** models, **Stability AI** (images), **Bedrock Marketplace** models (deploy on managed endpoints).
- **Tools**: Bedrock **playgrounds** (compare side by side), **model evaluation jobs** (automatic, human, LLM-as-a-judge), **Intelligent Prompt Routing** (routes each request between models in a family by predicted quality/cost).
- **Exam triggers:** "cheapest model that meets accuracy for simple [classification](00-ml-basics.md#supervised-unsupervised-self-supervised-and-reinforcement-learning)" → evaluate **smaller models** (e.g., Nova Micro/Lite) with model evaluation. "Need 200K-token documents in one prompt" → long-context model. "Route easy prompts to cheaper model automatically" → **Intelligent Prompt Routing**.

### Fine-tuning strategies for pre-trained FMs (skill 2.1.2) 🆕 `[also: AIP]`

| Strategy | What it changes | When |
|---|---|---|
| **Prompt engineering / few-shot** | Nothing in the model | First try; quick iteration |
| **RAG** | Nothing; adds knowledge at runtime | Knowledge changes often; need citations |
| **Supervised fine-tuning (SFT) / instruction tuning** | Model weights on labeled prompt-response pairs | Consistent style/format, task specialization, shorter prompts |
| **Parameter-efficient fine-tuning (PEFT: Low-Rank Adaptation [LoRA], Quantized Low-Rank Adaptation [QLoRA], adapters)** | Small added weight matrices; base frozen | Cheaper, faster, less **catastrophic forgetting**; many adapters per base model |
| **Full fine-tuning** | All weights | Maximum adaptation; expensive; forgetting risk |
| **Continued pre-training (domain adaptation)** | Weights on unlabeled domain text | New vocabulary/domain knowledge (legal, medical, internal jargon) |
| **Distillation** | Train a small student on a large teacher's outputs | Lower latency/cost with near-teacher quality on your task |
| **Preference alignment (Reinforcement Learning from Human Feedback [RLHF], Direct Preference Optimization [DPO]), reinforcement fine-tuning** | Weights using preference/reward signals | Align tone, helpfulness, safety, reasoning to preferences |

- **Where**: **Bedrock model customization** (managed jobs; output a custom model → use with **Provisioned Throughput** or on-demand for supported models), **SageMaker JumpStart** (one-click fine-tuning of open models), **SageMaker training jobs/HyperPod** (custom recipes, Nova customization), **Bedrock Custom Model Import** (bring weights fine-tuned elsewhere).
- **Exam triggers:** "limited budget, preserve general abilities while adapting" → **PEFT/LoRA**. "Model must learn internal terminology from 10 GB of documents" → **continued pre-training**. "Deploy a smaller, cheaper model with similar quality" → **distillation**.

### Comparing ML models, algorithms and solution templates (skill 2.1.3)

- **Interpretability**: linear/logistic regression and decision trees are explainable; tree ensembles explainable with [SHapley Additive exPlanations [SHAP]](00-ml-basics.md#shap); deep nets and Large Language Models (LLMs) least interpretable → regulated decisions (credit) favor interpretable models + Clarify explanations.
- **Domain-specific performance**: tabular → gradient-boosted trees (XGBoost/LightGBM/CatBoost) usually win; images → Convolutional Neural Networks (CNNs)/vision [transformers](00-ml-basics.md#transformers-and-attention) (Image Classification, Object Detection algorithms, JumpStart vision models); text → transformers/embeddings, BlazingText for fast classification; time series → **DeepAR**, Chronos, Canvas forecasting; anomaly → **Random Cut Forest**, Internet Protocol (IP) Insights (suspicious IP usage); recommendations → **Factorization Machines**, Amazon Personalize; clustering → k-means.
- **Latency**: small models/trees for real-time; large models need [GPUs](00-ml-basics.md#gpu-accelerators-and-instance-families)/batch; distillation/quantization for speed.
- **Solution templates**: **SageMaker JumpStart** (pre-trained models + example solutions, one-click deploy/fine-tune), **SageMaker Autopilot/Canvas** (AutoML: explores algorithms, produces leaderboard + explainability, notebooks), **SageMaker project templates** ([MLOps](00-ml-basics.md#mlops) Continuous Integration / Continuous Delivery [CI/CD] templates).
- **Exam triggers:** "must explain individual credit decisions" → interpretable model (+ **Clarify SHAP**). "Highest accuracy on tabular churn data" → **XGBoost**. "Forecast demand for thousands of related products" → **DeepAR**. "Detect anomalies in streaming metrics" → **Random Cut Forest**.

### RAG architecture patterns (skill 2.1.5) 🆕 `[also: AIP]`

| Pattern | Description | Use when |
|---|---|---|
| **Basic (naive) RAG** | Embed query → vector search top-k → stuff into prompt | Simple Q&A over documents |
| **Hybrid search RAG** | Combine keyword (BM25) and vector results | Queries with exact terms (product codes, names) + semantics |
| **RAG with [reranking](00-ml-basics.md#reranking)** | Retrieve more candidates, rerank (Cohere Rerank, Amazon Rerank via Bedrock), keep best | [Precision](00-ml-basics.md#classification-metrics) matters; long noisy corpora |
| **Query transformation** | Rewrite, expand or **decompose** complex questions into sub-queries; HyDE (hypothetical answer embedding) | Multi-part or vague questions |
| **Metadata-filtered RAG** | Filter by tenant/date/category before/with vector search | Multi-tenant, access control, freshness |
| **Hierarchical/parent-child RAG** | Search small [chunks](00-ml-basics.md#chunking), return parent context | Long structured documents |
| **GraphRAG** | Knowledge graph + vectors (Neptune Analytics with Bedrock Knowledge Bases) | Relationship-heavy questions across entities |
| **Structured data RAG (text-to-SQL)** | Knowledge Bases generate Structured Query Language (SQL) over Redshift/Glue Data Catalog | Questions over tables/warehouses |
| **Multimodal RAG** | Index images/charts/audio with multimodal embeddings or parsed descriptions | Visual documents, slides, diagrams |
| **[Agentic](00-ml-basics.md#ai-agents) RAG** | An agent decides when/where to retrieve, iterates, uses tools | Complex research tasks, multiple sources |
| **Conversational RAG** | Condense chat history into standalone queries; session memory | Chatbots |

- **Managed implementation**: **Amazon Bedrock Knowledge Bases** (`Retrieve` returns chunks; `RetrieveAndGenerate` returns grounded answer with citations; supports hybrid search for OpenSearch, metadata filtering, reranking, query decomposition, custom/semantic/hierarchical chunking, multimodal parsing, structured data stores, GraphRAG with Neptune).
- **Exam triggers:** "answers must reflect documents updated daily without retraining" → **RAG**. "Exact part numbers aren't found by semantic search" → **hybrid search**. "Retrieved chunks relevant but in wrong order" → **reranking**. "Questions about relationships between entities across documents" → **GraphRAG**. "Natural-language questions over Redshift tables" → **structured data KB (text-to-SQL)**.

### Performance vs training time vs cost (skill 2.1.6)

- **Bigger model/more data/more epochs** → potentially higher accuracy but longer and costlier training; diminishing returns.
- **Levers**: instance type (Graphics Processing Unit [GPU] for deep learning, Central Processing Unit [CPU] for XGBoost/linear; memory-optimized for large data), **Managed Spot Training** (up to ~90% cheaper; use **checkpoints** to Simple Storage Service [S3] for interruptions; set `max_wait`), distributed training, early stopping, smaller hyperparameter search (Bayesian/Hyperband vs grid), **warm start** tuning, transfer learning (fine-tune pre-trained instead of training from scratch), sample data for experiments, **SageMaker Training Plans** / reserved capacity for large GPU jobs, efficient input modes.
- **Exam triggers:** "reduce training cost for a fault-tolerant job" → **Managed Spot Training + checkpointing**. "Get good model faster with fewer tuning jobs" → **Bayesian/Hyperband AMT + early stopping**. "Little labeled data" → **transfer learning**.

### AI model performance vs latency vs cost (skill 2.1.7) 🆕 `[also: AIP]`

| Lever | Effect |
|---|---|
| Smaller/faster model (Nova Micro/Lite, Haiku-class), distillation | Lower latency and cost; possible quality loss |
| Prompt length (shorter prompts, fewer few-shot examples, fewer retrieved chunks) | Fewer input tokens → lower cost/latency |
| `maxTokens`, concise output instructions | Fewer output tokens (output tokens are pricier) |
| **Prompt caching** | Reuse long static prefixes → lower latency/cost |
| **Streaming** | Better perceived latency (time to first token) |
| **Batch inference** | ~50% cheaper for non-real-time workloads |
| **Provisioned Throughput** | Guaranteed capacity/latency for steady high volume (commitment) |
| **Latency-optimized inference** | Faster responses for supported models (premium) |
| **Cross-Region inference profiles** | Higher throughput/availability |
| **Intelligent Prompt Routing** | Cheaper model for easy prompts |
| Semantic caching (cache answers to similar questions) | Avoid repeated inference |
| Self-hosting on SageMaker (Inferentia/GPU, [quantization](00-ml-basics.md#model-compression)) | Control at steady high volume; operational burden |

- **Exam triggers:** "reduce cost of a support bot whose prompts share a long system prompt" → **prompt caching**. "Nightly summarization of 1M tickets" → **batch inference**. "Users complain responses feel slow" → **streaming**/smaller model.

### Applying AWS AI services (skill 2.1.8) `[also: AIF]`

| Service | Business problem |
|---|---|
| **Amazon Textract** | Extract printed/handwritten text, **forms (key-value)**, **tables**, queries ("What is the invoice total?"), **AnalyzeExpense** (invoices/receipts), **AnalyzeID** (IDs), **AnalyzeLending**; sync for single pages, async for multi-page PDFs |
| **Amazon Rekognition** | Image/video: labels, faces (detect, compare, search collections), celebrities, **text in images**, **content moderation**, Personal Protective Equipment (PPE) detection, **Custom Labels** (train custom image classifiers/detectors with few hundred images), face liveness, streaming video events |
| **Amazon Comprehend** | NLP: sentiment, entities, key phrases, language, syntax, topics, **Personally Identifiable Information (PII) detection/redaction**, toxicity, **custom classification** and **custom entity recognition**; real-time endpoints or async batch |
| **Amazon Comprehend Medical** | Medical entities, relationships, Protected Health Information (PHI), ontology linking (International Classification of Diseases, 10th revision [ICD-10], RxNorm, SNOMED) |
| **Amazon Transcribe** | Speech-to-text: batch/streaming, speaker diarization, **custom vocabulary**/custom language models, PII [redaction](00-ml-basics.md#masking-redaction-and-anonymization), **Call Analytics**, **Transcribe Medical** |
| **Amazon Translate** | Neural translation; **custom terminology**, parallel data (active custom translation), batch |
| **Amazon Polly** | Text-to-speech, neural/generative voices, Speech Synthesis Markup Language (SSML), lexicons |
| **Amazon Lex** | Chatbots/voice bots: intents, slots, fulfillment Lambda; generative AI features |
| **Amazon Personalize** | Recommendations (user personalization, similar items, personalized ranking, trending), real-time and batch, user segmentation |
| **Amazon CodeGuru** | Code reviews/security scanning (Reviewer), runtime profiling (Profiler) |
| **Amazon DevOps Guru** | ML-detected operational anomalies and insights (incl. Relational Database Service [RDS]) |
| **AWS HealthLake** | Fast Healthcare Interoperability Resources (FHIR) data store with medical NLP |
| **Kinesis Video Streams** | Video ingestion for ML |

- **Exam triggers:** "classify support tickets into our 20 custom categories without building a model" → **Comprehend custom classification**. "Detect our product logos in images with few training images" → **Rekognition Custom Labels**. "Recommendations from user interaction data" → **Personalize**. "Industry-specific terms transcribed wrongly" → **Transcribe custom vocabulary**.

---

## Task 2.2: Train, fine-tune and customize models

### SageMaker AI built-in algorithms and common libraries (skill 2.2.1) `[also: AIF]`

| Algorithm | Type | Notes / inputs |
|---|---|---|
| **XGBoost** | Supervised (classification/regression/ranking) | Gradient-boosted trees; Comma-Separated Values [CSV] (label first, no header), LibSVM, [Parquet](00-ml-basics.md#file-formats), RecordIO; CPU or GPU; hyperparameters `num_round`, `max_depth`, `eta`, `subsample`, `colsample_bytree`, `objective`, `eval_metric`, `scale_pos_weight` |
| **Linear Learner** | Supervised (binary/multiclass/regression) | Normalizes data; tunes multiple models in parallel; RecordIO/CSV |
| **K-Nearest Neighbors (k-NN)** | Supervised (classification/regression) | Index-based; dimension reduction option |
| **Factorization Machines** | Supervised (sparse data) | Recommendations/click prediction; RecordIO-protobuf with Float32 |
| **DeepAR** | Supervised (time series forecasting) | Recurrent Neural Network (RNN); trains across many related series; probabilistic forecasts; JavaScript Object Notation (JSON) Lines |
| **Object2Vec** | Embeddings of pairs (sentence, user-item) | |
| **BlazingText** | Word2Vec embeddings / text classification | Very fast; supervised and unsupervised modes |
| **Sequence-to-Sequence** | Translation/summarization (legacy) | |
| **Image Classification**, **Object Detection**, **Semantic Segmentation** | Computer vision | MXNet/TensorFlow variants; GPU; RecordIO or image + augmented manifest; transfer learning |
| **K-Means** | Unsupervised clustering | Specify `k`; scale features |
| **Principal Component Analysis (PCA)** | Unsupervised [dimensionality reduction](00-ml-basics.md#feature-selection-and-dimensionality-reduction) | Regular vs randomized mode |
| **Random Cut Forest (RCF)** | Unsupervised anomaly detection | Anomaly scores; streaming/time series |
| **IP Insights** | Unsupervised | Learns IP ↔ entity associations; flags anomalous logins |
| **Latent Dirichlet Allocation (LDA)**, **Neural Topic Model (NTM)** | Unsupervised topic modeling | |
| **TabTransformer, AutoGluon-Tabular, CatBoost, LightGBM** | Tabular (JumpStart built-ins) | |

- **Common libraries/frameworks** (prebuilt SageMaker containers): **scikit-learn**, **XGBoost**, **PyTorch**, **TensorFlow**, **Hugging Face Transformers**, MXNet (legacy), Spark ML; **Deep Learning Containers**.
- **Training job anatomy**: algorithm or container image, input channels (`train`, `validation`) from S3/FSx/Elastic File System (EFS), **output path** (model artifact `model.tar.gz` in S3), **instance type/count**, volume size, stopping condition (`MaxRuntimeInSeconds`), hyperparameters, Identity and Access Management (IAM) execution role, Virtual Private Cloud (VPC) config, Spot settings, checkpoints, metrics definitions (regex on logs) → CloudWatch.
- **Exam triggers:** "built-in algorithm for click-through prediction on sparse data" → **Factorization Machines**. "Detect unusual login IP addresses (IPs)" → **IP Insights**. "Topic discovery" → **LDA/NTM**. "Word embeddings fast" → **BlazingText**.

### Script mode with supported frameworks (skill 2.2.2)

- **What it is:** bring your own **training script** (e.g., `train.py`) and run it in an **AWS-managed framework container** (PyTorch, TensorFlow, scikit-learn, XGBoost, Hugging Face) without building a container.
- **SageMaker Python Software Development Kit (SDK)**: `PyTorch(entry_point="train.py", source_dir="src", role=role, framework_version="2.x", py_version="py3x", instance_type="ml.g5.xlarge", instance_count=1, hyperparameters={...}, distribution={...})` → `.fit({"train": "s3://..."})`; `requirements.txt` in `source_dir` installs extra packages. **ModelTrainer** class (newer SDK) offers a simplified interface.
- **Inside the container**: hyperparameters arrive as command-line args; environment variables **`SM_CHANNEL_TRAIN`** (local path of the train channel, `/opt/ml/input/data/train`), **`SM_MODEL_DIR`** (`/opt/ml/model`, saved to S3 as `model.tar.gz` at the end), `SM_OUTPUT_DATA_DIR`, `SM_NUM_GPUS`, `SM_HOSTS`, `SM_CURRENT_HOST`; checkpoints in `/opt/ml/checkpoints` synced to S3.
- **Local mode** (`instance_type="local"`) to debug on your machine/notebook; **warm pools** (`keep_alive_period_in_seconds`) to reuse instances between jobs for fast iteration; **@remote decorator** to run local Python functions as training jobs.
- **When to bring your own container (BYOC)**: unsupported frameworks/system libraries (custom image in Elastic Container Registry [ECR] implementing `/opt/ml` contract).
- **Exam triggers:** "reuse existing PyTorch training code with minimal changes" → **script mode**. "Iterate quickly without waiting for instance provisioning" → **warm pools/local mode**.

### Hyperparameter optimization: SageMaker Automatic Model Tuning (skill 2.2.3)

- **What it is:** runs many training jobs with different hyperparameters to optimize an **objective metric** (e.g., `validation:auc` maximize, `validation:rmse` minimize).
- **Configuration**: hyperparameter **ranges** (continuous, integer, categorical; **linear vs logarithmic scaling** (log for learning rates spanning orders of magnitude)), objective metric, **max training jobs** and **max parallel jobs**, strategy:
  - **Bayesian** (default; learns from previous results; fewer parallel jobs → better use of results),
  - **Random** (fully parallel, simple),
  - **Grid** (categorical only, exhaustive),
  - **Hyperband** (multi-fidelity; stops poor configurations early; fastest for deep learning with many epochs).
- **Early stopping** of underperforming training jobs (`TrainingJobEarlyStoppingType=Auto`), **warm start** (reuse previous tuning results: identical data and algorithm, or transfer learning), **autotune** (SageMaker picks ranges), completion criteria (target objective value, no improvement).
- **Best practices**: tune a few most impactful hyperparameters, sensible ranges, log scaling for learning rate/regularization, limit parallelism for Bayesian.
- **Exam triggers:** "find best learning rate between 0.0001 and 0.1" → **logarithmic scaling**. "Reduce tuning cost" → **Bayesian/Hyperband + early stopping + warm start**. "Must run all jobs in parallel quickly" → **random search**.

### Reducing training time (skill 2.2.4)

- **Early stopping**: stop when [validation](00-ml-basics.md#training-validation-and-test-sets) metric stops improving (framework callbacks; built-in algorithms' early stopping parameters; AMT early stopping).
- **Distributed training**:
  - **Data parallelism**: model replica on each GPU, batches split, gradients all-reduced (**SageMaker distributed data parallel library (SMDDP)**, PyTorch Distributed Data Parallel [DDP], Horovod); scale with large datasets.
  - **Model parallelism**: split model layers/tensors across Graphics Processing Units [GPUs] (**SageMaker model parallel library (SMP)**, tensor/pipeline parallelism, **Fully Sharded Data Parallel [FSDP]** sharding); for models too big for one GPU.
  - Configure with `instance_count > 1` and `distribution={"smdistributed": {"dataparallel": {"enabled": True}}}` or `torch_distributed`; use **Elastic Fabric Adapter (EFA)**-enabled instances (p4d/p5, trn1) for fast interconnect.
  - **SageMaker HyperPod**: persistent, resilient clusters for large-scale Foundation Model (FM) training (automatic node health checks and replacement, checkpoint resume), Slurm or Elastic Kubernetes Service (EKS) orchestration.
- **Other**: faster input (FastFile/Pipe/FSx for Lustre), right instance (GPU vs CPU), mixed precision (16-bit floating point [FP16]/bfloat16 (brain floating point) [BF16]), larger batch with learning-rate scaling, **heterogeneous clusters** (CPU instances for data loading + GPU for training), profiling with **SageMaker Debugger/Profiler** to find bottlenecks (data loading, CPU-bound, low GPU utilization), Trainium instances, smaller representative samples for experiments.
- **Exam triggers:** "dataset too large for one GPU's throughput" → **data parallel**. "Model doesn't fit in GPU memory" → **model parallel/FSDP**. "GPU utilization low during training" → data loading bottleneck → faster input mode, more data loader workers, heterogeneous cluster.

### Preventing overfitting, underfitting and catastrophic forgetting (skill 2.2.5)

| Problem | Signs | Fixes |
|---|---|---|
| **Overfitting** | Training loss ↓, validation loss ↑; high train accuracy, low validation | More/augmented data, **[regularization](00-ml-basics.md#regularization)** (L1/L2: `alpha`/`lambda` in XGBoost; weight decay), **dropout**, **early stopping**, simpler model (`max_depth` ↓, fewer layers), feature selection, cross-validation, ensembles ([bagging](00-ml-basics.md#ensembles)) |
| **Underfitting** | Both losses high | More features/feature engineering, more complex model, train longer, reduce regularization, tune learning rate |
| **Catastrophic forgetting** (fine-tuning) | Model loses general skills after fine-tuning | **PEFT/LoRA** (freeze base), lower learning rate, fewer epochs, mix general data with domain data (**rehearsal/replay**), regularization toward original weights, evaluate on general benchmarks too |

- **Exam triggers:** "validation loss rises while training loss falls" → **overfitting** → early stopping/regularization. "Fine-tuned model now fails general questions" → **catastrophic forgetting** → LoRA/mixed data.

### Combining multiple models (skill 2.2.6)

- **Ensembles for accuracy**: **bagging** (random forest; reduces variance), **boosting** (XGBoost; reduces bias), **stacking** (meta-learner over base models; AutoGluon/Autopilot ensembling), **voting/averaging**.
- **Combining for cost/latency**: **model cascades** (cheap model first, escalate uncertain cases to an expensive model/Large Language Model [LLM] or human), **routing** (Bedrock Intelligent Prompt Routing; classifier routes to specialist models), **distillation** (replace ensemble with one small model), **inference pipelines** (preprocessing + model + postprocessing containers in one endpoint), **multi-model endpoints** to share infrastructure.
- **Exam triggers:** "improve accuracy beyond any single model" → **stacking/ensemble**. "Send only hard cases to the expensive model" → **cascade/routing**.

### Fundamental hyperparameters (skill 2.2.7)

| Hyperparameter | Effect |
|---|---|
| **Epochs** | More passes → better fit until overfitting; use early stopping |
| **Batch size** | Larger = faster per epoch, more memory, smoother but sometimes worse generalization (may need higher learning rate); smaller = noisier updates, regularizing effect, less memory |
| **Steps/iterations** | Number of weight updates (= epochs × examples ÷ batch size) |
| **Learning rate** | Too high → loss oscillates/diverges (NaN); too low → slow/stuck; use schedules/warm-up |
| **Tree depth, number of trees (`num_round`), `eta`, `subsample`** (XGBoost) | Complexity vs overfitting; lower `eta` with more rounds |
| **Regularization (`alpha`, `lambda`, dropout, weight decay)** | Control overfitting |
| **FM fine-tuning (Bedrock)** | `epochCount`, `batchSize`, `learningRate`, `learningRateWarmupSteps` |

- **Exam triggers:** "loss becomes NaN" → **learning rate too high** (or exploding gradients → gradient clipping). "GPU out of memory" → **reduce batch size** (or gradient accumulation, mixed precision).

### Customization techniques for AI solutions (skill 2.2.8) 🆕 `[also: AIP]`

- **Task-specific prompt engineering**: clear instructions and role, **system prompts**, **few-shot examples** representative of the task, **chain-of-thought** or "think step by step" for reasoning, **structured output** (JSON schema, tool use for guaranteed structure), delimiters/XML tags to separate instructions from data, **prompt templates** with variables managed in **Bedrock Prompt Management** (versions, variants, compare), prompt optimization (Bedrock can rewrite prompts for a target model), **prompt chaining** (Bedrock Flows/Step Functions), guardrails.
- **Fine-tuning** (Task 2.1.2/1.2.9): when prompts are too long/costly or behavior can't be reached by prompting; evaluate before/after.
- **Decision order**: prompt engineering → RAG → fine-tuning/continued pre-training → distillation for cost.
- **Exam triggers:** "outputs inconsistent format" → **structured output/tool use + few-shot**. "Keep improving prompts with version history and [A/B](00-ml-basics.md#online-vs-offline-evaluation) comparison" → **Prompt Management**.

### Optimizing retrieval components and embedding models (skill 2.2.9) 🆕 `[also: AIP]`

- **Retrieval tuning knobs**: **chunk size/overlap/strategy**, **number of results (top-k)**, **hybrid search** (keyword + semantic), **reranking** model, **metadata filtering** (and implicit filtering where the model extracts filters from the query), **query reformulation/decomposition**, similarity threshold, deduping results, **embedding dimension** and **index parameters** (Hierarchical Navigable Small World [HNSW] `ef_search` for recall vs latency), **quantization**.
- **Embedding model optimization**: choose a model suited to domain/language (benchmark retrieval metrics), **fine-tune embedding models** on domain query–document pairs (SageMaker, sentence-transformers) to improve recall, use instruction/query prefixes required by the model, consistent [normalization](00-ml-basics.md#feature-scaling), re-embed on model change.
- **Measure**: retrieval **[precision@k](00-ml-basics.md#ranking-and-retrieval-metrics)/recall@k/MRR/NDCG**, Bedrock **Knowledge Base evaluation** ([context relevance](00-ml-basics.md#rag-specific-metrics), coverage), end-to-end answer correctness/faithfulness.
- **Exam triggers:** "relevant documents rank low" → **reranking**. "Domain jargon retrieved poorly" → **fine-tune embedding model / hybrid search**. "Too much irrelevant context, high token cost" → lower top-k + reranking + smaller chunks.

---

## Task 2.3: Analyze and evaluate performance

### Reproducible experiments (skill 2.3.1)

- **MLflow on SageMaker AI** (managed MLflow tracking servers, and serverless MLflow apps): log **parameters, metrics, artifacts, code versions, datasets** per run; compare runs in the MLflow User Interface (UI); **MLflow [Model Registry](00-ml-basics.md#model-registry)** synced with **SageMaker Model Registry**; works from Studio notebooks, training jobs and pipelines. (SageMaker Experiments' own tracking is the older option.)
- **Reproducibility practices**: version data (S3 versioning/dataset snapshots, Feature Store point-in-time), version code (Git), fix **random seeds**, pin framework/container versions, record hyperparameters and instance types, use **SageMaker Pipelines** for repeatable workflows, lineage tracking (**ML Lineage Tracking**) linking data → jobs → models → endpoints.
- **Amazon Bedrock evaluations**: model evaluation and RAG evaluation jobs with stored configurations and results (repeatable comparisons of models/prompts/knowledge bases).
- **Amazon Bedrock Prompt Management**: versioned prompts with variables and variants; compare variants side by side; reference prompt versions from apps/Flows for reproducibility.
- **Exam triggers:** "track and compare hundreds of training runs" → **MLflow on SageMaker**. "Reproduce exactly which data and code produced a model" → **lineage + versioned data/code + pipelines**.

### Baselines and drift detection (skill 2.3.2)

- **Performance baseline**: metrics of the current production model (and a simple heuristic/previous model) on a fixed evaluation set; new models must beat it.
- **SageMaker Model Monitor baselines**: run a **baselining job** on the training dataset → `statistics.json` and `constraints.json` (data types, completeness, ranges, distributions); monitoring schedules compare captured production data against them (Domain 4).
- **Drift detection**: data quality drift, **model quality** drift (needs ground truth labels merged with predictions), **bias drift** and **feature attribution drift** (Clarify); distribution distance metrics (Kolmogorov-Smirnov [KS] test, Population Stability Index [PSI], Kullback-Leibler divergence [KL]/Jensen-Shannon divergence [JS] divergence).
- **Exam triggers:** "detect when production feature distributions diverge from training" → **Model Monitor data quality baseline + schedule**.

### Shadow variants vs production variants (skill 2.3.3)

- **SageMaker shadow testing**: deploy a **shadow variant** next to the **production variant** on the same endpoint; a percentage (up to 100%) of requests is **copied** to the shadow; **only production responses go back to callers**; compare latency, errors and outputs in the console dashboard; promote the shadow when satisfied.
- **Production variants / A/B testing**: multiple variants behind one endpoint with **traffic weights** (e.g., 90/10) where both serve real users; or target a variant explicitly with `TargetVariant`.
- **Difference**: shadow = zero user impact, validates operational behavior; A/B = real user impact, measures business outcomes.
- **Exam triggers:** "validate a new model on live traffic without affecting users" → **shadow test**. "Measure conversion difference between models" → **A/B with production variants**.

### Explaining model outputs (skill 2.3.4) `[also: AIF]`

- **SageMaker Clarify explainability**: **SHAP** feature attributions (global feature importance across a dataset, local per prediction), **[partial dependence](00-ml-basics.md#partial-dependence-plots) plots**, explanations for tabular, NLP (token-level) and computer vision (image regions); **online explainability** on real-time endpoints (explanations returned with predictions); **feature attribution drift** monitoring.
- **Model cards** (SageMaker Model Cards) document intended use, training details, evaluation results, risks.
- **For LLMs**: citations/attributions from RAG, ask for reasoning (with caution), Bedrock Agents traces, Guardrails trace, contextual grounding checks.
- **Exam triggers:** "regulator asks why an applicant was denied" → **Clarify SHAP local explanation**. "Which features drive the model overall?" → **global SHAP**.

### Debugging convergence issues (skill 2.3.5)

- **SageMaker Debugger**: captures **tensors** (weights, gradients, losses) during training and runs **built-in rules**: `vanishing_gradient`, `exploding_tensor`, `loss_not_decreasing`, `overfit`, `overtraining`, `poor_weight_initialization`, `saturated_activation`, `dead_relu`, `class_imbalance`, `tensor_variance`; rule actions (stop training, notify via Simple Notification Service [SNS]/EventBridge); interactive analysis with `smdebug`. **Profiler/SageMaker Profiler** for system metrics (GPU/CPU utilization, I/O bottlenecks).
- **Symptoms → fixes**: loss not decreasing (learning rate too low/high, bad initialization, data/labels wrong, features unscaled), loss NaN/exploding (lower learning rate, gradient clipping, check inputs for NaN/inf), vanishing gradients (ReLU, batch norm, residual connections, better init), oscillating loss (lower learning rate, larger batch), plateau (learning rate schedule).
- **Exam triggers:** "automatically stop training when gradients vanish" → **Debugger built-in rule + action**. "Training slow with low GPU utilization" → **Profiler** → data loading bottleneck.

### Comprehensive evaluation for ML and GenAI (skill 2.3.6)

- **Traditional ML**: hold-out/cross-validation, [confusion matrix](00-ml-basics.md#confusion-matrix), precision/recall/F1/Area Under the Curve [AUC] (classification), Root Mean Squared Error (RMSE)/[Mean Absolute Error [MAE]](00-ml-basics.md#regression-metrics)/R² (regression), business metrics (cost of FP vs FN), per-segment metrics (fairness), calibration, threshold selection, **SageMaker Autopilot/Canvas** reports, **Clarify post-training bias** (Difference in Positive Proportions in Predicted Labels [DPPL], disparate impact, recall/accuracy differences), robustness tests.
- **GenAI**: task metrics (ROUGE/BLEU/BERTScore/exact match), **Bedrock model evaluation** (automatic tasks: general text generation, summarization, Q&A, classification; dimensions **accuracy, robustness, toxicity**; built-in or custom prompt datasets), **LLM-as-a-judge** (correctness, completeness, faithfulness, helpfulness, harmfulness, refusal), **human evaluation**, RAG evaluation, latency/cost measurements, red-teaming/safety tests.
- **Exam triggers:** "compare three FMs on our summarization data automatically" → **Bedrock automatic model evaluation (ROUGE etc.) or LLM-as-a-judge**. "Check model accuracy for each demographic group" → **Clarify post-training bias**.

### Human evaluation frameworks (skill 2.3.7) 🆕 `[also: AIP]`

- **Bedrock model evaluation with human workers**: your team (**bring your own work team**, private workforce via SageMaker Ground Truth) or **AWS-managed team**; rating methods: thumbs up/down, Likert scales, ordinal ranking, comparison (A vs B); custom metrics (e.g., "brand voice").
- **Amazon Augmented AI (A2I)**: **human review loops** triggered for low-confidence predictions (built-in for Textract and Rekognition; custom for any model) → human workflow → results to S3.
- **SageMaker Ground Truth**: [labeling](00-ml-basics.md#labeling)/rating jobs for preference data (RLHF), text generation quality ratings.
- **Design**: clear rubrics, multiple raters + agreement, blind comparisons, sample representative prompts, combine with automated metrics.
- **Exam triggers:** "subjective quality (tone, helpfulness) must be judged by people" → **Bedrock human evaluation job**. "Send low-confidence extractions to reviewers" → **A2I**.

### NLP evaluation metrics (skill 2.3.8) 🆕

| Metric | Measures | Best for |
|---|---|---|
| **BLEU** | n-gram **precision** overlap with references (with brevity penalty) | **Machine translation** |
| **ROUGE-N / ROUGE-L** | n-gram/longest common subsequence **recall** overlap | **Summarization** |
| **BERTScore** | Semantic similarity of tokens using contextual embeddings | Paraphrase-tolerant generation quality |
| **Semantic similarity** (cosine of embeddings) | Meaning closeness | Open-ended answers, retrieval |
| **Metric for Evaluation of Translation with Explicit ORdering (METEOR)** | Alignment with synonyms/stemming | Translation |
| **Perplexity** | Language model fit (lower better) | Intrinsic LM quality |
| **Exact match / F1** | Token overlap with gold answers | Extractive QA |
| **Accuracy/F1** | Classification outputs | Text classification |

- Lexical metrics (BLEU/ROUGE) penalize valid paraphrases → complement with BERTScore/semantic similarity/LLM-as-a-judge/human eval.
- **Exam triggers:** "evaluate summaries against references" → **ROUGE**. "Evaluate translations" → **BLEU**. "Outputs are paraphrases of references" → **BERTScore/semantic similarity**.

### AI evaluation: output assessment, quality, bias, LLM-as-a-judge (skill 2.3.9) 🆕 `[also: AIP]`

- **LLM-as-a-judge**: an evaluator model scores responses against a rubric (correctness, completeness, **faithfulness**, helpfulness, coherence, relevance, harmfulness, stereotyping, refusal); **Bedrock model evaluation with LLM-as-a-judge** (built-in and custom metrics) and **RAG evaluation**; mitigate judge bias (position bias, verbosity bias) with randomization, rubrics, calibration against human labels.
- **Content quality validation**: format/schema checks, factuality against sources (contextual grounding), toxicity/safety checks (Guardrails, Comprehend toxicity), PII [leakage](00-ml-basics.md#data-leakage) checks.
- **Bias detection for GenAI**: evaluate outputs across demographic variations of prompts (counterfactual testing), Bedrock evaluation datasets for bias/stereotyping (e.g., BOLD), Clarify **foundation model evaluations** (fmeval library: accuracy, robustness, toxicity, stereotyping).
- **Exam triggers:** "evaluate thousands of chatbot answers for helpfulness cheaply" → **LLM-as-a-judge**. "Check model for stereotyped outputs" → **Bedrock/Clarify FM evaluation (stereotyping)**.

### RAG system monitoring and retrieval accuracy (skill 2.3.10) 🆕 `[also: AIP]`

- **Bedrock Knowledge Base (RAG) evaluation jobs**: **retrieve-only** (context relevance, context coverage) or **retrieve-and-generate** (correctness, completeness, helpfulness, logical coherence, **faithfulness**, citation precision/coverage, harmfulness) using LLM-as-a-judge, with ground-truth datasets.
- **Retrieval accuracy metrics**: recall@k, precision@k, Mean Reciprocal Rank (MRR), Normalized Discounted Cumulative Gain (NDCG), hit rate on labeled query→document sets.
- **Production monitoring**: log queries, retrieved chunk IDs/scores, answers, user feedback (thumbs), "no answer" rates; CloudWatch metrics/dashboards (latency per stage, token usage, retrieval count), **Guardrails contextual grounding** scores, periodic offline evaluation on golden sets, alert on drops; detect stale indexes (sync job status/ingestion failures).
- **Exam triggers:** "measure whether retrieved chunks are relevant" → **retrieve-only KB evaluation (context relevance)**. "Answers include claims not in sources" → **faithfulness evaluation / contextual grounding check**.

---

## Gotchas and exam traps

- Ladder: AI service → Bedrock prompting → RAG → fine-tuning → custom training.
- **RAG** for changing knowledge; **fine-tuning** for style/behavior; **continued pre-training** for domain vocabulary; **distillation** for cost.
- **PEFT/LoRA** reduces cost and catastrophic forgetting.
- **Hybrid search** for exact terms; **reranking** for ordering.
- **Spot training needs checkpoints**.
- **Bayesian** (default, efficient), **random** (parallel), **grid** (categorical), **Hyperband** (early-stops); log scale for learning rates.
- Data parallel = big data; model parallel = big model.
- Overfit → regularize/early stop; underfit → more capacity.
- Loss NaN → learning rate too high; GPU OOM → smaller batch.
- **Shadow** = copy traffic, no user impact; **A/B** = split real traffic.
- **Clarify** = bias + SHAP; **Debugger** = tensors/rules; **Profiler** = resource bottlenecks.
- BLEU = translation (precision), ROUGE = summarization (recall), BERTScore = semantic.
- `SM_MODEL_DIR` → `/opt/ml/model` → `model.tar.gz` in S3.

## Quick-recall summary

- **Choose**: build-vs-buy ladder, Bedrock model selection criteria and tools, fine-tuning strategies (SFT, PEFT, continued pre-training, distillation, alignment), algorithm selection by problem/interpretability/latency, RAG patterns, training and inference trade-offs, AI services.
- **Train**: built-in algorithms, script mode (`SM_*` variables, local mode, warm pools), AMT strategies, distributed training/HyperPod, fit problems and fixes, ensembles/cascades, hyperparameters, prompt engineering and Prompt Management, retrieval/embedding optimization.
- **Evaluate**: MLflow + lineage, baselines and drift, shadow vs A/B, Clarify explanations, Debugger/Profiler, ML and GenAI evaluation (metrics, Bedrock evaluations, LLM-as-a-judge, human evaluation, A2I), NLP metrics, RAG evaluation and monitoring.
