# Domain 3: Deployment and Orchestration of ML and AI Workflows (24%)

> 🔰 New to a term? Concepts link to plain-English explanations in [the basics page](00-ml-basics.md) on first mention, and every abbreviation is spelled out on first use and listed in the [glossary](00-abbreviations-glossary.md).

> **About 12 of the 50 scored questions.**
>
> Tests whether you can choose where and how models run (endpoints, batch, [serverless](00-ml-basics.md#inference-modes), Foundation Models [FMs], agents, [Retrieval-Augmented Generation [RAG]](00-ml-basics.md#rag)), provision and scale that infrastructure (including [Graphics Processing Units [GPUs]](00-ml-basics.md#gpu-accelerators-and-instance-families), Virtual Private Clouds [VPCs], containers, knowledge bases), and automate everything with [MLOps](00-ml-basics.md#mlops) pipelines and Continuous Integration / Continuous Delivery (CI/CD).
>
> Tags like `[also: DOP]` mark material you met in another exam. It is still covered in full here.

## Table of contents

- [Exam tasks and skills](#exam-tasks-and-skills)
- [Task 3.1: Manage deployment infrastructure](#task-31-manage-deployment-infrastructure)
- [Task 3.2: Provision and configure resources](#task-32-provision-and-configure-resources)
- [Task 3.3: Orchestration and CI/CD for MLOps](#task-33-orchestration-and-cicd-for-mlops)
- [Gotchas and exam traps](#gotchas-and-exam-traps)
- [Quick-recall summary](#quick-recall-summary)

## Exam tasks and skills

> Summarized from the official MLA-C02 exam guide. Exact wording: https://docs.aws.amazon.com/aws-certification/latest/machine-learning-engineer-associate-02/machine-learning-engineer-associate-02.html

### Task 3.1: Manage deployment infrastructure for ML and AI model types
- **3.1.1** Select compute environments and deployment targets.
- **3.1.2** Select orchestrators and multi-model or multi-container deployment strategies.
- **3.1.3** Select [inference](00-ml-basics.md#machine-learning) strategies (real-time, batch).
- **3.1.4** 🆕 Select Foundation Model (FM) deployment options.
- **3.1.5** 🆕 Deploy models built outside Amazon Web Services [AWS] (SageMaker Artificial Intelligence [AI], Bedrock Custom Model Import).
- **3.1.6** 🆕 Deploy and configure agents (tasks, tool/service integration, agent communication protocols).
- **3.1.7** 🆕 Configure FM deployment, model hosting and resource allocation.
- **3.1.8** 🆕 Apply RAG configurations (retrieval strategies, [reranking](00-ml-basics.md#reranking)).

### Task 3.2: Provision and configure resources for ML and AI workloads
- **3.2.1** Balance on-demand vs provisioned resources for performance and cost.
- **3.2.2** Automate compute provisioning with communication between stacks and orchestration services.
- **3.2.3** Build and maintain containers for Machine Learning (ML) and AI.
- **3.2.4** Configure SageMaker AI endpoints within VPCs.
- **3.2.5** Deploy and host models programmatically (SageMaker Python Software Development Kit [SDK], Command Line Interface [CLI], Boto3).
- **3.2.6** Select metrics for auto scaling.
- **3.2.7** 🆕 Create and manage Bedrock knowledge bases (vector store configuration, document indexing, retrieval optimization).
- **3.2.8** 🆕 Implement retrieval pipelines.
- **3.2.9** 🆕 Implement agent state management.
- **3.2.10** 🆕 Implement AI-specific Graphics Processing Unit (GPU) resource scaling.
- **3.2.11** 🆕 Deploy [agentic](00-ml-basics.md#ai-agents) workflow infrastructure.

### Task 3.3: Automated orchestration and CI/CD for MLOps and AI
- **3.3.1** Automated deployment strategies and rollback.
- **3.3.2** Configure and troubleshoot CodeBuild, CodeCommit, CodeDeploy, CodePipeline, CodeConnections.
- **3.3.3** Configure training and inference jobs.
- **3.3.4** Automated testing in CI/CD for ML and AI.
- **3.3.5** Build mechanisms to retrain models.
- **3.3.6** Manage model versions (SageMaker [Model Registry](00-ml-basics.md#model-registry), MLflow).
- **3.3.7** 🆕 Manage prompts (Bedrock Prompt Management).
- **3.3.8** 🆕 Automated agent deployment pipelines and agent version management.
- **3.3.9** 🆕 AI model testing frameworks, including prompt testing.
- **3.3.10** 🆕 FM deployment automation with fine-tuned model versioning.
- **3.3.11** 🆕 Pipeline orchestration for RAG updates and knowledge base refresh cycles.

---

## Task 3.1: Manage deployment infrastructure

### Compute environments and deployment targets (skill 3.1.1)

| Target | Use when |
|---|---|
| **SageMaker AI real-time endpoint** | Low-latency, steady/always-on traffic; request payload up to 6 MB and 60 s processing time per request (use async for bigger/longer) |
| **SageMaker AI serverless inference** | Intermittent/unpredictable traffic, can tolerate **cold starts**; memory 1–6 GB, max concurrency per endpoint; **no GPUs**; pay per use |
| **SageMaker AI asynchronous inference** | Large payloads (up to **1 GB**), long processing (up to **1 hour**), queue requests, **scale to zero** when idle; results to Simple Storage Service (S3) + Simple Notification Service (SNS) notifications |
| **SageMaker AI batch transform** | Offline scoring of entire datasets in S3; no persistent endpoint; mini-batches, `SplitType`, `BatchStrategy`, join input with predictions |
| **Amazon Bedrock** | Managed FMs (on-demand, Provisioned Throughput, batch), custom/imported models |
| **Amazon Elastic Kubernetes Service (EKS) / Elastic Container Service (ECS)** | Teams standardized on Kubernetes/containers, custom serving stacks (vLLM, Triton, KServe), multi-tenant platforms |
| **AWS Lambda** | Small models/light inference, event-driven (Central Processing Unit [CPU] only, 10 GB memory, 15 min) |
| **Amazon Elastic Compute Cloud (EC2)** | Full control, custom Amazon Machine Images [AMIs] (Deep Learning AMIs), special hardware |
| **AWS Batch** | Large batch inference/training jobs on containers with Spot |

- **Exam triggers:** "inference requests every few minutes, cost-sensitive, cold starts OK" → **serverless inference**. "500 MB video analyzed per request, minutes per job" → **asynchronous inference**. "Score 50 million records nightly" → **batch transform**. "Sub-100 ms predictions 24/7" → **real-time endpoint**.

### Orchestrators and multi-model/multi-container strategies (skill 3.1.2) `[also: DOP]`

- **Orchestrators**: **SageMaker Pipelines** (native ML workflows: processing, training, tuning, evaluation, condition, model registration, deployment, Lambda/Elastic MapReduce [EMR]/Notebook/Fail steps; caching; lineage; serverless orchestration), **AWS Step Functions** (general workflows integrating SageMaker and 200+ services, human approval), **Amazon Managed Workflows for Apache Airflow [MWAA]** (Airflow DAGs with SageMaker operators; teams already using Airflow), **EventBridge** (event triggers), Kubeflow on EKS.
- **Multi-model endpoints (MME)**: **many models (same framework/container) on shared instances**; models loaded from S3 on demand and cached (LRU unload); invoke with `TargetModel="model-123.tar.gz"`; huge cost savings for thousands of rarely used, similar models (per-customer models); cold-load latency on first call; supports CPU and GPU (Triton).
- **Multi-container endpoints**: up to **15 different containers** (different frameworks) on one endpoint; invoke **directly** (`TargetContainerHostname`) or as a **serial inference pipeline**.
- **Inference pipelines**: 2–15 containers in **sequence** (preprocess → model → postprocess) behind one endpoint or batch transform; keeps training-time feature transformations identical at inference.
- **Inference components**: deploy **multiple models on one endpoint with per-model resource allocation** (CPU cores/accelerators/memory and copy counts), scale each model independently (including **to zero copies**), best for FMs/LLMs packing.
- **Exam triggers:** "10,000 per-tenant models with sporadic traffic" → **multi-model endpoint**. "Scikit-learn preprocessing then XGBoost on one endpoint" → **inference pipeline**. "Host several [Large Language Models [LLMs]](00-ml-basics.md#foundation-model-and-llm) on shared GPUs with independent scaling" → **inference components**. "Native ML workflow with model registry and lineage" → **SageMaker Pipelines**.

### Inference strategies (skill 3.1.3)

| Strategy | Latency | Cost pattern | Example |
|---|---|---|---|
| **Real-time (synchronous)** | ms | Always-on instances (auto scale) | Fraud check at checkout |
| **Serverless** | ms + cold starts | Per request/duration | Internal tool used occasionally |
| **Asynchronous** | Seconds–minutes | Scale to zero, queue | Document/video processing |
| **Batch** | Minutes–hours | Per job | Nightly churn scores |
| **Streaming responses** | Token streaming | Per request | Large Language Model (LLM) chat (`InvokeEndpointWithResponseStream`, Bedrock `ConverseStream`) |
| **Edge** | Local | Device | (Edge optimization like SageMaker Neo was removed from C02 scope) |

- **Exam triggers:** "results needed within seconds but payloads are 500 MB" → **async**. "No need for real-time; whole dataset at once" → **batch**.

### Foundation model deployment options (skill 3.1.4) 🆕 `[also: AIP]`

| Option | Characteristics |
|---|---|
| **Bedrock on-demand** | Serverless, pay per token, quotas ([tokens](00-ml-basics.md#tokens-and-context-window)/requests per minute); **cross-Region inference profiles** for throughput |
| **Bedrock Provisioned Throughput** | Purchased **model units** (no commitment, 1-month or 6-month terms) for guaranteed throughput; **required for many custom (fine-tuned) models** |
| **Bedrock batch inference** | [JSONL](00-ml-basics.md#file-formats) in S3 → async job → outputs in S3; ~50% cheaper |
| **Bedrock Custom Model Import** | Bring your own fine-tuned weights (supported open architectures) → serverless on-demand invocation |
| **Bedrock Marketplace** | 100+ specialized models deployed to managed endpoints (you choose instances), used via Bedrock Application Programming Interfaces (APIs) |
| **SageMaker JumpStart** | One-click deploy of open/proprietary models to SageMaker endpoints you control (instance choice, Virtual Private Cloud [VPC], scaling) |
| **SageMaker real-time endpoint with LMI/TGI/vLLM containers** | Full control over serving (tensor parallelism, [quantization](00-ml-basics.md#model-compression), batching), GPU/Inferentia instances |
| **SageMaker HyperPod inference / EKS** | Large-scale self-managed serving on clusters |

- **Choosing**: serverless simplicity and no infra → Bedrock on-demand; steady high volume/custom models → Provisioned Throughput or SageMaker endpoints; strict network/hardware control or unsupported model → SageMaker/EKS; offline → batch.
- **Exam triggers:** "invoke our fine-tuned Bedrock model" → **Provisioned Throughput** (or on-demand where supported). "Run a model not offered in Bedrock with VPC isolation" → **SageMaker JumpStart/endpoint**. "Throttled at peak on-demand" → **cross-Region inference / Provisioned Throughput**.

### Deploying models built outside AWS (skill 3.1.5) 🆕

- **SageMaker AI**: package artifacts as **`model.tar.gz`** in S3 (e.g., PyTorch `model.pth` + `code/inference.py` with `model_fn`, `input_fn`, `predict_fn`, `output_fn`), create a **Model** with a framework container (or **bring your own container** from Elastic Container Registry [ECR] implementing `/ping` and `/invocations` on port 8080), then endpoint config + endpoint. **ModelBuilder** (SDK) auto-detects the framework and builds the deployable model; Hugging Face models deploy via the Hugging Face/LMI containers by model ID. ONNX/Triton for portable formats.
- **Amazon Bedrock Custom Model Import**: import **weights in Hugging Face format (safetensors)** for supported architectures (e.g., Llama, Mistral, Mixtral, Flan-T5, Qwen and others) from **S3** or a SageMaker model → becomes an **imported model** invocable with `InvokeModel` serverlessly (billed by active model copies/compute units); no infrastructure management.
- **Exam triggers:** "we fine-tuned Llama on-prem; serve it serverlessly through Bedrock" → **Custom Model Import**. "Deploy a scikit-learn model trained on a laptop" → **model.tar.gz + SageMaker scikit-learn container**. "Custom serving stack" → **Bring Your Own Container (BYOC)**.

### Deploying and configuring agents (skill 3.1.6) 🆕 `[also: AIP]`

- **Amazon Bedrock Agents** (managed agent definition): instructions, foundation model, **action groups** (OpenAPI schema or function details → **Lambda** executor or **return of control**), **knowledge bases**, **memory** (session summaries across sessions), **guardrails**, **code interpretation**, **user confirmation**, **multi-agent collaboration** (supervisor agent routing to collaborator agents); prepare → **version** → **alias**; invoke with `InvokeAgent` (session ID, session attributes).
- **Amazon Bedrock AgentCore** (run any agent framework at scale): **Runtime** (serverless, session-isolated microVMs, long-running up to hours, supports **Model Context Protocol [MCP]** servers and **Agent-to-Agent protocol [A2A]** protocol), **Gateway** (convert APIs/Lambda/OpenAPI/Smithy into **MCP tools**, with semantic tool search), **Identity** (inbound auth via IAM/OAuth; outbound OAuth/API key credential vault for tools), **Memory**, **Code Interpreter**, **Browser**, **Observability**, policy controls.
- **Agent frameworks**: Strands Agents (AWS open-source SDK), LangGraph, CrewAI, LlamaIndex; models from Bedrock or elsewhere.
- **Communication protocols**: **MCP** (agents ↔ tools/data servers; tools discovered with schemas), **A2A** (agent ↔ agent: agent cards describing capabilities, tasks/messages), direct Application Programming Interface (API) calls/Lambda; event-driven integration via EventBridge/SQS.
- **Configuration for a task**: least-privilege Identity and Access Management (IAM) per tool, clear instructions, tool descriptions/schemas, guardrails, timeouts/iteration limits, session/memory settings, human approval for sensitive tools.
- **Exam triggers:** "agent must call our order API and query policies" → **Bedrock Agent with action group (Lambda) + knowledge base** (or AgentCore Gateway tools). "Host a LangGraph agent with per-user session isolation" → **AgentCore Runtime**. "Expose existing Representational State Transfer (REST) APIs to agents as tools" → **AgentCore Gateway (MCP)**. "Agents from different teams must collaborate" → **multi-agent collaboration / A2A**.

### FM deployment, hosting and resource allocation (skill 3.1.7) 🆕

- **Instance selection**: GPU memory must fit weights + Key-Value (KV) cache: e.g., 7–8B models on **g5/g6** (24 GB GPUs), 70B models on **p4d/p5** or multi-GPU g6e/p5, **Inferentia2 (inf2)** for cost-efficient inference with Neuron SDK; **Trainium/Inferentia** need compiled models.
- **Large Model Inference (LMI) containers** (DJL Serving with **vLLM**, **TensorRT-LLM**, **LMI-Dist**, Neuron backends) and **Hugging Face Text Generation Inference (TGI)** containers: configure **tensor parallel degree** (split model across GPUs: `OPTION_TENSOR_PARALLEL_DEGREE`), **max model length**, **continuous/rolling batching** (`OPTION_MAX_ROLLING_BATCH_SIZE`), **quantization** (Activation-aware Weight Quantization [AWQ], Generative Pre-trained Transformer Quantization [GPTQ], 8-bit floating point [FP8]) to fit smaller GPUs, **speculative decoding**.
- **SageMaker inference components**: per-model **number of accelerators/CPU cores/memory**, **copy count**, managed instance scaling, **scale to zero**; **Fast Model Loader** (stream weights from S3 to GPUs) and **container caching** to cut scale-out time.
- **Endpoint settings**: `ModelDataDownloadTimeoutInSeconds`, `ContainerStartupHealthCheckTimeoutInSeconds` (large models need longer), `VolumeSizeInGB`, routing strategy (least outstanding requests vs random).
- **Bedrock**: Provisioned Throughput model units sized from expected tokens/minute; quotas; inference profiles.
- **Exam triggers:** "LLM too large for one GPU" → **tensor parallelism across GPUs**. "Fit model on cheaper GPU" → **quantization**. "Endpoint creation fails: health check timeout for large model" → raise **startup/download timeouts**. "Increase throughput per GPU" → **continuous batching**.

### RAG system configuration (skill 3.1.8) 🆕 `[also: AIP]`

- **Bedrock Knowledge Bases retrieval configuration** (`vectorSearchConfiguration`): `numberOfResults` (top-k), **`overrideSearchType`: `HYBRID` or `SEMANTIC`** (hybrid for OpenSearch and some stores), **metadata `filter`** (equals, in, greaterThan, startsWith, andAll/orAll) and **implicit filtering** (model derives filters from the query), **reranking configuration** (Bedrock reranker models such as Amazon Rerank or Cohere Rerank; number of reranked results), **query decomposition** (orchestration breaks complex queries into sub-queries), generation configuration (prompt template with `$search_results$`, model, inference params, guardrail), citations.
- **Custom RAG pipelines**: LangChain/LlamaIndex on Lambda/ECS with OpenSearch/pgvector; query rewriting, multi-query retrieval, parent-document retrieval, maximal marginal relevance (diversity), context compression, semantic caching.
- **Exam triggers:** "keyword matches missed by semantic retrieval" → **`HYBRID` search**. "Improve ordering of retrieved passages" → **reranking**. "Restrict retrieval to the user's region documents" → **metadata filter**.

---

## Task 3.2: Provision and configure resources

### On-demand vs provisioned resources (skill 3.2.1)

| Workload | Cost/performance choice |
|---|---|
| Spiky/intermittent traffic | **Serverless inference**, Bedrock **on-demand**, async with scale to zero |
| Steady high throughput | Real-time endpoints with auto scaling + **SageMaker Savings Plans**; Bedrock **Provisioned Throughput** |
| Predictable large training runs | **SageMaker Training Plans** / reserved capacity (GPU availability), Savings Plans |
| Fault-tolerant training | **Managed Spot Training** (checkpoints) |
| Offline inference | **Batch transform** / Bedrock **batch inference** |
| Interactive notebooks | Stop idle Studio apps (lifecycle configs/idle shutdown) |
| Serverless provisioned concurrency | **Serverless inference provisioned concurrency** to avoid cold starts for predictable peaks |

- **Exam triggers:** "unpredictable LLM traffic, no commitment" → **Bedrock on-demand**. "Guaranteed tokens/minute for a custom model" → **Provisioned Throughput**. "Steady endpoint usage for a year" → **SageMaker Savings Plan**.

### Automating provisioning across stacks and orchestration (skill 3.2.2) `[also: DOP]`

- **Infrastructure as Code (IaC)**: CloudFormation (`AWS::SageMaker::Model`, `EndpointConfig`, `Endpoint`, `Pipeline`, `ModelPackageGroup`, `Domain`; `AWS::Bedrock::KnowledgeBase`, `DataSource`, `Agent`, `AgentAlias`, `Guardrail`, `Prompt`), **AWS CDK** constructs, Terraform.
- **Communication between stacks**: **Outputs/Exports + `Fn::ImportValue`** (e.g., network stack exports VPC/subnet IDs used by the ML stack), **Systems Manager (SSM) Parameter Store** values written by one stack and read by another, **nested stacks**, CDK cross-stack references, **StackSets** for multi-account (dev/test/prod ML accounts).
- **Orchestration integration**: SageMaker Pipelines steps create models/endpoints; Step Functions call SageMaker (`.sync` for training/transform jobs) and CloudFormation; EventBridge triggers on Model Registry approval → CodePipeline deploys endpoints via CloudFormation; **SageMaker Projects** (MLOps templates via Service Catalog: build pipeline + deploy pipeline with CodePipeline/CloudFormation).
- **Exam triggers:** "ML endpoint stack needs the VPC IDs from the network stack" → **exports/ImportValue** (or Parameter Store). "Deploy endpoint automatically when a model is approved" → **Model Registry approval → EventBridge → CodePipeline/CloudFormation**.

### Building and maintaining ML containers (skill 3.2.3) `[also: DOP]`

- **Prebuilt images**: SageMaker framework containers and **AWS Deep Learning Containers** (PyTorch, TensorFlow, Hugging Face, LMI, Triton), built-in algorithm images; extend them (`FROM <DLC image>` + your packages) rather than building from scratch.
- **SageMaker container contract**: training reads `/opt/ml/input/data/<channel>`, [hyperparameters](00-ml-basics.md#hyperparameters-vs-parameters) from `/opt/ml/input/config/hyperparameters.json`, writes model to **`/opt/ml/model`**; inference serves Hypertext Transfer Protocol (HTTP) on **port 8080** with **`GET /ping`** (health) and **`POST /invocations`**; model artifacts unpacked to `/opt/ml/model`. **SageMaker Training Toolkit/Inference Toolkit** help implement this.
- **Maintain**: store in **ECR** (scanning with Inspector, lifecycle policies, immutable tags), rebuild for patches (CodeBuild pipelines), pin versions, keep images slim (multi-stage builds), GPU base images matching CUDA/driver versions, test locally with SageMaker local mode.
- **Exam triggers:** "need extra library in the PyTorch container" → **extend the Deep Learning Container [DLC]** (or `requirements.txt` in script mode). "Endpoint health check fails" → container must answer **`/ping` on 8080** within startup timeout.

### SageMaker AI endpoints in VPCs (skill 3.2.4) `[also: SAA]`

- **VPC config** on the model (`VpcConfig`: private subnets in ≥ 2 Availability Zones [AZs] + security groups): model containers get Elastic Network Interfaces (ENIs) in your VPC to reach private resources (Relational Database Service [RDS], Feature Store online via endpoint, internal APIs).
- **Network isolation** (`EnableNetworkIsolation=true`): container has **no outbound network access** at all (artifacts still downloaded by SageMaker) → for untrusted third-party models/marketplace algorithms.
- **Private access to SageMaker APIs**: **interface VPC endpoints** for `sagemaker.api` (control plane), **`sagemaker.runtime`** (invoke endpoints), `sagemaker.featurestore-runtime`, Studio; plus **S3 gateway endpoint** (artifacts, data), ECR endpoints (image pulls for VPC-only training/processing), CloudWatch Logs, Security Token Service (STS), Key Management Service (KMS) endpoints; endpoint policies; IAM condition `aws:SourceVpce` to force invocation through the VPC endpoint.
- **Studio in VPC-only mode** (no direct internet), **inter-container traffic encryption** for [distributed training](00-ml-basics.md#distributed-training), **KMS encryption** of endpoint storage volumes.
- **Exam triggers:** "invoke endpoint from private subnet without internet" → **`sagemaker.runtime` interface endpoint**. "Model container must not make outbound calls" → **network isolation**. "Training in VPC can't read S3" → **S3 gateway endpoint**.

### Deploying and hosting programmatically (skill 3.2.5)

- **SageMaker Python SDK**: `estimator.deploy(initial_instance_count=1, instance_type="ml.m5.xlarge")` → predictor; `Model(image_uri, model_data, role).deploy(...)`; `ServerlessInferenceConfig(memory_size_in_mb=..., max_concurrency=...)`; `AsyncInferenceConfig(output_path=...)`; `model.transformer(...).transform(...)` for batch; `predictor.predict(payload)`; serializers/deserializers (Comma-Separated Values [CSV], JavaScript Object Notation [JSON], NumPy); `ModelBuilder`/`SchemaBuilder` for automatic packaging.
- **Boto3 / AWS CLI (low-level, three steps)**:
  1. `create_model` (ModelName, ExecutionRoleArn, PrimaryContainer: Image + ModelDataUrl, VpcConfig).
  2. `create_endpoint_config` (ProductionVariants: ModelName, VariantName, InstanceType, InitialInstanceCount, InitialVariantWeight; or ServerlessConfig; AsyncInferenceConfig; DataCaptureConfig; ShadowProductionVariants; KmsKeyId).
  3. `create_endpoint` (EndpointName, EndpointConfigName) → wait for `InService`; update with `update_endpoint` (new config, blue/green with deployment guardrails).
  - Invoke: `sagemaker-runtime invoke_endpoint` (ContentType, Body, TargetVariant/TargetModel), `invoke_endpoint_async`, `invoke_endpoint_with_response_stream`.
- **Exam triggers:** "deploy using the low-level API" → **create_model → create_endpoint_config → create_endpoint**. "Change instance type without downtime" → new endpoint config + **`update_endpoint`**.

### Auto scaling metrics (skill 3.2.6)

- **Application Auto Scaling** on the endpoint **variant** (`sagemaker:variant:DesiredInstanceCount`) or **inference component** (`DesiredCopyCount`).
- **Metrics**:
  - **`SageMakerVariantInvocationsPerInstance`** (predefined, target tracking; requests per minute per instance): most common.
  - **CPUUtilization / GPUUtilization / GPUMemoryUtilization / MemoryUtilization** (custom target tracking on `/aws/sagemaker/Endpoints` metrics) for compute-heavy models.
  - **`ConcurrentRequestsPerModel` / `ConcurrentRequestsPerCopy`** (high-resolution concurrency-based scaling, faster for LLMs; inference components).
  - **`ApproximateBacklogSizePerInstance`** / `ApproximateBacklogSize` for **asynchronous** endpoints (and `HasBacklogWithoutCapacity` to scale from zero).
  - `ModelLatency`, `OverheadLatency` for analysis; scheduled scaling for known peaks; step scaling for fine control.
- **Settings**: min/max capacity, **cooldowns** (scale-in longer than scale-out), target value from load testing (**SageMaker Inference Recommender** finds instance types and max invocations per instance).
- **Exam triggers:** "scale endpoint with request volume" → **`InvocationsPerInstance` target tracking**. "Async endpoint should scale to zero and back" → **backlog metrics**, min capacity 0. "GPU-bound LLM endpoint scaling lags" → **concurrency-based metrics**. "Pick instance type and scaling target" → **Inference Recommender**.

### Bedrock Knowledge Bases: creation and management (skill 3.2.7) 🆕 `[also: AIP]`

- **Components**: **data sources** (S3, web crawler, Confluence, SharePoint, Salesforce, custom connector via API; **structured stores** like Redshift for text-to-SQL; Kendra GenAI index), **parsing** (default, FM-based, Bedrock Data Automation), **[chunking](00-ml-basics.md#chunking)** (fixed, hierarchical, semantic, none, custom Lambda), **[embedding model](00-ml-basics.md#embeddings-and-vector-databases)** (Titan, Cohere, Nova multimodal), **vector store** (OpenSearch Serverless/managed cluster, Aurora PostgreSQL pgvector, **S3 Vectors**, Neptune Analytics (GraphRAG), Pinecone, MongoDB Atlas, Redis Enterprise), service role, KMS key.
- **Indexing**: **ingestion jobs** (`StartIngestionJob`) sync data source changes incrementally (adds, updates, deletes); direct ingestion API (`IngestKnowledgeBaseDocuments`) for immediate add/delete of specific docs; metadata files for filtering; monitor ingestion job statistics/failures (CloudWatch logs delivery for KB).
- **Retrieval optimization**: hybrid search, top-k, reranking, metadata/implicit filtering, query decomposition, chunking choices, prompt template tuning; evaluate with **RAG evaluation jobs**.
- **Exam triggers:** "new documents added to S3 should become searchable" → **ingestion job (sync)**. "GraphRAG" → **Neptune Analytics** vector store. "Cheapest large vector store for KB" → **S3 Vectors**.

### Retrieval pipelines (skill 3.2.8) 🆕

- **Stages**: query understanding (rewrite/expand/decompose; classify intent; extract filters) → retrieval (vector/hybrid; multiple indexes/sources; structured Structured Query Language [SQL]) → **rerank** → filter/dedupe → context assembly (fit token budget, order, cite) → generation → post-processing (guardrails, grounding check, citation formatting) → logging/feedback.
- **Implementation choices**: **`RetrieveAndGenerate`** (fully managed), **`Retrieve`** + your own prompt/orchestration (more control), **Bedrock Flows** (visual pipelines with KB/prompt/Lambda nodes), Lambda/Step Functions/LangChain on ECS, agents doing agentic retrieval.
- **Business needs mapping**: low latency → fewer steps, caching; high accuracy → reranking/hybrid/decomposition; multi-tenant → metadata filters + per-tenant indexes; freshness → frequent ingestion; compliance → guardrails + citations.
- **Exam triggers:** "need custom prompt and post-processing around retrieval" → **`Retrieve` API + own generation**. "Visual no-code retrieval workflow" → **Bedrock Flows**.

### Agent state management (skill 3.2.9) 🆕 `[also: AIP]`

- **Session state**: conversation history and working variables per session: Bedrock Agents **`sessionId`** with **session attributes** (persist across turns) and **prompt session attributes** (single turn); **AgentCore Runtime** session isolation with per-session state.
- **Memory**: **short-term** (recent turns within a session) and **long-term** (facts, preferences, summaries across sessions): **Bedrock Agents memory** (session summaries, retention days), **AgentCore Memory** (short-term events + long-term extracted insights with strategies such as semantic facts, user preferences, summaries; namespaces per user/actor).
- **Custom state stores**: **DynamoDB** (conversation/state tables keyed by session/user, Time To Live [TTL] for expiry), **ElastiCache/MemoryDB** (fast session cache), S3 (large artifacts), Step Functions (workflow state for long-running agent tasks).
- **Concerns**: isolation between users/tenants, retention/TTL and privacy (Personally Identifiable Information [PII] in memory), size limits (summarize old context to fit context windows), consistency for concurrent requests, checkpointing long tasks.
- **Exam triggers:** "agent should remember user preferences across sessions" → **long-term memory (AgentCore Memory / Bedrock agent memory)**. "Store conversation state cheaply with automatic expiry" → **DynamoDB + TTL**.

### GPU resource scaling for AI (skill 3.2.10) 🆕

- **SageMaker**: **inference components** scaling copies per model and instances underneath (**managed instance scaling**), **scale to zero** for idle models, concurrency-based auto scaling, **Fast Model Loader** and **container caching** to shorten GPU scale-out, choosing GPU sizes (multiple models per GPU instance), Inference Recommender, **multi-model endpoints on GPU** (Triton), async endpoints scaling to zero.
- **Training**: HyperPod (auto-resume, cluster autoscaling on EKS), Training Plans for reserved GPU capacity, Spot with checkpoints, distributed strategies.
- **EKS**: **Karpenter** to provision GPU nodes on demand (NodePools with GPU instance types), NVIDIA device plugin, Kubernetes Event-Driven Autoscaling (KEDA)/HPA on queue depth or GPU metrics, time-slicing/Multi-Instance GPU (MIG) to share GPUs.
- **Monitoring signals**: `GPUUtilization`, `GPUMemoryUtilization`, concurrency, queue backlog, latency; **service quotas** for GPU instance types per Region (request increases ahead of launches).
- **Exam triggers:** "LLM endpoints idle at night but GPUs cost money" → **inference components scale to zero** (or async scale to zero). "New GPU instances take too long to serve" → **Fast Model Loader/container caching**, warm minimum capacity. "Can't launch p5 instances" → **service quota / capacity reservation (Training Plans)**.

### Agentic workflow infrastructure (skill 3.2.11) 🆕 `[also: AIP]`

- **Building blocks**: model access (Bedrock), agent runtime (**AgentCore Runtime** or Bedrock Agents; ECS/EKS/Lambda for custom), tools (Lambda functions, APIs via **AgentCore Gateway**/API Gateway, MCP servers), knowledge (Bedrock Knowledge Bases), memory (AgentCore Memory/DynamoDB), identity (AgentCore Identity, Cognito, IAM), orchestration for multi-step/long workflows (**Step Functions**, Bedrock Flows, EventBridge, Simple Queue Service [SQS] for async tasks), guardrails, observability (**AgentCore Observability** + CloudWatch, X-Ray/OpenTelemetry), networking (VPC, PrivateLink endpoints for Bedrock/AgentCore), IaC (CloudFormation/CDK for agents, aliases, gateways).
- **Patterns**: single agent with tools; supervisor + specialist agents (multi-agent collaboration/A2A); human-in-the-loop approval via Step Functions task tokens or return of control; event-driven agents triggered by EventBridge/SQS.
- **Exam triggers:** "deploy a production agent platform with tools, memory, auth and tracing with minimal custom infra" → **AgentCore (Runtime + Gateway + Memory + Identity + Observability)**.

---

## Task 3.3: Orchestration and CI/CD for MLOps

### Automated deployment strategies and rollback (skill 3.3.1) `[also: DOP]`

- **SageMaker deployment guardrails** (on `update_endpoint`): **blue/green** traffic shifting with modes **all at once**, **canary** (small % first, then rest after bake period), **linear** (equal steps), plus **rolling deployments** (update instances in batches, less extra capacity, good for large/GPU fleets); **auto-rollback** when specified **CloudWatch alarms** fire during the bake period; termination wait.
- **[Shadow testing](00-ml-basics.md#online-vs-offline-evaluation)** before promotion; **A/B production variants** with weights (`update_endpoint_weights_and_capacities`).
- **Bedrock**: switch agent **aliases** to new versions (roll back by repointing), Provisioned Throughput associated with model versions, prompt versions in Prompt Management.
- **CodeDeploy/CloudFormation** rollback for surrounding app infrastructure; CodePipeline stage rollback.
- **Exam triggers:** "shift 10% of endpoint traffic to the new model, roll back automatically on error alarm" → **deployment guardrails canary + alarms**. "Update a huge GPU fleet without doubling capacity" → **rolling deployment**.

### AWS developer tools for MLOps (skill 3.3.2) `[also: DOP]`

- **CodeConnections** (GitHub/GitLab/Bitbucket links), **CodeCommit** (Git repos for existing customers), **CodeBuild** (`buildspec.yml`: run unit tests, lint, build containers, start SageMaker pipelines via SDK; privileged mode for Docker; VPC config; env from Secrets Manager/Parameter Store), **CodePipeline** (source → build → deploy-staging → test → manual approval → deploy-prod; CloudFormation deploy actions; cross-account roles + KMS key for artifacts), **CodeDeploy** (blue/green for Lambda/ECS/EC2 parts of ML apps).
- **SageMaker Projects** templates provision these for model build and deploy repos.
- **Troubleshooting**: pipeline source permissions (CodeConnections authorization), CodeBuild role lacks `sagemaker:*`/`iam:PassRole` for the SageMaker execution role, artifact bucket/KMS cross-account access, buildspec errors (check CloudWatch logs), CloudFormation stack events for endpoint failures (`CREATE_FAILED` with reason, e.g., image not found, quota exceeded, health check failure).
- **Exam triggers:** "CodeBuild fails starting a SageMaker training job: AccessDenied iam:PassRole" → grant **`iam:PassRole`** on the execution role. "Deploy models to a prod account from a tools account" → **cross-account CodePipeline + CloudFormation**.

### Configuring training and inference jobs (skill 3.3.3)

- **Training jobs**: algorithm/image, hyperparameters, input channels and modes, output path, instance type/count, volume size, **`MaxRuntimeInSeconds`**, **Spot** (`EnableManagedSpotTraining`, `MaxWaitTimeInSeconds`, checkpoint S3 URI), VPC, encryption (volume KMS key, output KMS key, inter-container encryption), **network isolation**, metric definitions, Debugger/Profiler configs, **warm pools**, tags, environment variables, distribution settings.
- **Processing jobs** (preprocess/evaluate) and **batch transform jobs** (`MaxPayloadInMB`, `MaxConcurrentTransforms`, `BatchStrategy` SingleRecord/MultiRecord, `SplitType` Line/RecordIO, `AssembleWith`, `JoinSource=Input` to keep IDs, `InputFilter`/`OutputFilter` JSONPath).
- **Inference endpoints**: endpoint configs (variants, instance types, data capture, async/serverless config), container environment, timeouts.
- **Exam triggers:** "batch transform output must include the record ID from input" → **`JoinSource=Input` + filters**. "Training job killed after 24 hours" → **`MaxRuntimeInSeconds`**.

### Automated testing in ML/AI CI/CD (skill 3.3.4)

- **Code tests**: unit tests for preprocessing/feature code, inference handler tests, container tests (local mode), IaC tests (cfn-lint, CDK assertions).
- **Data tests**: schema and quality checks (Glue Data Quality, Great Expectations/Deequ), [drift](00-ml-basics.md#drift) vs training data.
- **Model tests**: evaluation metrics vs thresholds (**SageMaker Pipelines `ConditionStep`** on evaluation report: only register/deploy if Area Under the Curve [AUC] ≥ baseline), [bias](00-ml-basics.md#bias-in-data) checks (Clarify step), explainability checks, [regression](00-ml-basics.md#supervised-unsupervised-self-supervised-and-reinforcement-learning) tests on golden datasets, performance/load tests (Inference Recommender load tests), **shadow tests**, integration tests against staging endpoints (invoke and validate responses), security scans (Inspector for images).
- **GenAI tests**: prompt regression suites, [LLM-as-a-judge](00-ml-basics.md#nlp-and-generation-metrics) scoring, guardrail tests (red-team prompts), RAG evaluation on golden Q&A (Domain 2).
- **Exam triggers:** "only deploy models that beat the current model's AUC" → **Pipelines ConditionStep + evaluation step**. "Verify staging endpoint before prod" → **integration test stage + manual approval**.

### Retraining mechanisms (skill 3.3.5)

- **Triggers**: **scheduled** (EventBridge Scheduler → `StartPipelineExecution`), **data arrival** (S3 event/EventBridge on new data partition), **drift/quality alarms** (Model Monitor violations → CloudWatch alarm/EventBridge → Lambda → start retraining pipeline), **performance decline** with ground truth [labels](00-ml-basics.md#features-labels-and-examples), manual.
- **Pipeline**: process new data → train (warm start/incremental where supported) → evaluate vs current model → conditional register (pending approval) → approval (manual or automatic) → deploy via guardrails.
- **Exam triggers:** "retrain automatically when Model Monitor detects drift" → **Model Monitor → CloudWatch alarm/EventBridge → SageMaker Pipelines**.

### Model versioning: SageMaker Model Registry and MLflow (skill 3.3.6)

- **SageMaker Model Registry**: **model package groups** (one per ML problem) containing **model package versions** with artifacts, container image, metrics, Clarify reports, model card, lineage; **approval status** (`PendingManualApproval` → `Approved`/`Rejected`) whose changes emit **EventBridge** events used to trigger deployment; cross-account sharing (resource policies), staging metadata, **model collections** for organization.
- **MLflow on SageMaker AI**: MLflow Model Registry versions/aliases, synced to SageMaker Model Registry for deployment.
- **Audit/repeatability**: lineage tracking (data, code, jobs → model → endpoint), model cards for governance, **SageMaker Model Dashboard** (all models/endpoints with monitoring status).
- **Exam triggers:** "deploy only approved models and keep audit trail of versions" → **Model Registry with approval status + EventBridge**. "Find which dataset produced model v7" → **lineage**.

### Managing prompts (skill 3.3.7) 🆕 `[also: AIP]`

- **Amazon Bedrock Prompt Management**: create prompts with **variables** (`{{customer_name}}`), model and inference configuration, system instructions, tool configuration; **variants** to compare models/wordings side by side; **versions** (immutable snapshots) referenced by Amazon Resource Name (ARN) from apps (`Converse` with prompt ARN), Bedrock Flows and agents; **prompt optimization** rewrites prompts for a chosen model; IAM control and tagging.
- **Practices**: prompts in version control as code too, prompt regression testing before promoting a version, environment-specific versions (dev → prod), audit who changed what.
- **Exam triggers:** "update chatbot prompt without redeploying the app, with rollback" → **Prompt Management versions** referenced by the app. "Compare two prompt wordings across models" → **prompt variants**.

### Agent deployment pipelines and version management (skill 3.3.8) 🆕 `[also: AIP]`

- **Bedrock Agents**: working draft → **prepare** → create **version** (immutable snapshot of config, action groups, KBs) → **alias** points to a version (e.g., `prod`, `staging`); apps call the alias; promote by updating alias routing; roll back by repointing; IaC with CloudFormation (`AWS::Bedrock::Agent`, `AgentAlias`).
- **AgentCore Runtime**: agent code packaged as container (ECR) or code bundle; runtime **versions** created on update and **endpoints** pointing to versions (DEFAULT endpoint uses latest; custom endpoints pin versions); deploy via CLI/SDK/IaC; Gateway targets versioned with APIs.
- **Pipeline**: Git → CodeBuild (unit tests for tools, lint, container build, prompt/agent evaluation tests) → deploy to staging alias/endpoint → automated evaluation (task success rate, tool-call correctness, guardrail tests) → approval → update prod alias/endpoint → monitor (AgentCore Observability) → rollback on alarms.
- **Exam triggers:** "roll back an agent to its previous configuration instantly" → **point alias to previous version**. "Automate agent releases with tests" → **CodePipeline + evaluation stage + alias update**.

### AI model testing frameworks and prompt testing (skill 3.3.9) 🆕 `[also: AIP]`

- **Prompt testing**: golden datasets of inputs + expected properties; assertions (contains/regex/JSON schema validity/length), semantic similarity to references, **LLM-as-a-judge** rubrics, safety tests (jailbreak/prompt injection/PII [leakage](00-ml-basics.md#data-leakage) probes), cost/latency budgets per prompt; run on every prompt/model change in CI (CodeBuild) using Bedrock APIs or **Bedrock evaluation jobs**; compare versions/variants.
- **Model testing**: Bedrock **model evaluation** (automatic/human/judge), **fmeval** (Clarify FM evaluation library: accuracy, robustness, toxicity, stereotyping), RAG evaluation, regression vs baseline, A/B in production.
- **Exam triggers:** "prevent prompt changes from degrading answer quality" → **automated prompt regression tests with LLM-as-a-judge in CI**.

### FM deployment automation with fine-tuned model versioning (skill 3.3.10) 🆕

- **Bedrock**: customization job (`CreateModelCustomizationJob`) produces a **custom model** (versioned by name/ARN with job metadata: base model, hyperparameters, training data) → evaluate → **create Provisioned Throughput** (or on-demand where supported) for the new custom model → update application configuration (Parameter Store/AppConfig) to the new model ARN → keep previous model/PT for rollback; orchestrate with Step Functions/SageMaker Pipelines/CodePipeline; tag models; track in MLflow/Model Registry.
- **SageMaker**: fine-tuning training job → register in **Model Registry** (package version) → approval → deploy to endpoint/inference component with deployment guardrails; [Low-Rank Adaptation [LoRA]](00-ml-basics.md#model-customization-options) adapters as separate inference components on a shared base model.
- **Exam triggers:** "automatically fine-tune monthly, evaluate, and switch production only if better" → **pipeline: customization job → evaluation → conditional Provisioned Throughput (PT) creation + config switch**.

### RAG update and knowledge base refresh orchestration (skill 3.3.11) 🆕 `[also: AIP]`

- **Refresh triggers**: **scheduled** (EventBridge Scheduler → Lambda/Step Functions → `StartIngestionJob`), **event-driven** (S3 Event Notifications/EventBridge on new or changed documents → ingestion job or direct `IngestKnowledgeBaseDocuments`), upstream Extract, Transform, Load (ETL) completion (Glue job state change → sync).
- **Workflow (Step Functions)**: preprocess (parse, redact PII, extract metadata) → upload to S3 → start ingestion job → poll status (`GetIngestionJob`) → evaluate with golden queries (RAG evaluation) → notify/alert on failures; handle deletes (sync removes deleted S3 objects); avoid concurrent ingestion jobs on the same data source; re-embed everything when changing the embedding model (new KB/index, then switch).
- **Monitoring**: ingestion job statistics (scanned/indexed/failed documents), CloudWatch logs for KB, freshness metrics.
- **Exam triggers:** "knowledge base must reflect daily document updates automatically" → **EventBridge schedule → StartIngestionJob**. "Index new documents within minutes of upload" → **S3 event → ingestion/direct ingestion API**.

---

## Gotchas and exam traps

- **Serverless inference**: no GPUs, cold starts; **async**: up to 1 GB/1 hour, scale to zero; **batch transform**: no endpoint.
- **MME** = many similar models sharing instances (`TargetModel`); **multi-container** = different frameworks; **inference pipeline** = sequential containers; **inference components** = per-model resources and scaling.
- Fine-tuned Bedrock models generally need **Provisioned Throughput**.
- **Custom Model Import** = bring Hugging Face weights for supported architectures, serverless.
- Container contract: **`/ping` + `/invocations` on 8080**, model in `/opt/ml/model`.
- Private invocation needs **`sagemaker.runtime` interface endpoint**; **network isolation** blocks all container egress.
- Low-level deploy: **create_model → create_endpoint_config → create_endpoint**; updates via new config + `update_endpoint`.
- Scaling metric default: **`InvocationsPerInstance`**; async uses **backlog**; LLMs use **concurrency**.
- Deployment guardrails = **blue/green (all at once/canary/linear) or rolling** + alarm rollback.
- `iam:PassRole` is required to start SageMaker jobs from CI.
- Model Registry **approval status change → EventBridge** → deployment.
- KB updates need **ingestion jobs** (sync); changing the embedding model means re-indexing.

## Quick-recall summary

- **Where models run**: real-time, serverless, async, batch, Bedrock (on-demand, PT, batch, Custom Model Import, Marketplace), JumpStart/LMI containers, EKS/ECS/Lambda/EC2; MME/multi-container/inference pipelines/inference components; agents (Bedrock Agents, AgentCore; MCP/A2A); FM hosting (instances, tensor parallelism, quantization, batching, timeouts); RAG configuration (hybrid, reranking, filters).
- **Provisioning**: on-demand vs provisioned/Savings Plans/Spot; IaC with cross-stack exports and Parameter Store; ML containers and contract; VPC endpoints and network isolation; SDK/Boto3 deployment; auto scaling metrics; knowledge bases (sources, parsing, chunking, embeddings, vector stores, ingestion); retrieval pipelines; agent state/memory; GPU scaling; agent platforms.
- **MLOps**: deployment guardrails and rollback; Code* tools and troubleshooting; job configuration; automated tests; retraining triggers; Model Registry/MLflow; Prompt Management; agent versions/aliases; prompt testing; fine-tuned FM deployment automation; KB refresh orchestration.
