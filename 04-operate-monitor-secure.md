# Domain 4: Operating, Monitoring, and Securing ML and AI Solutions (24%)

> 🔰 New to a term? Concepts link to plain-English explanations in [the basics page](00-ml-basics.md) on first mention, and every abbreviation is spelled out on first use and listed in the [glossary](00-abbreviations-glossary.md).

> **About 12 of the 50 scored questions.**
>
> Tests whether you can monitor models, Foundation Models (FMs) and agents in production (quality, [drift](00-ml-basics.md#drift), [A/B](00-ml-basics.md#online-vs-offline-evaluation), evaluations), control infrastructure cost and performance (instances, capacity, [tokens](00-ml-basics.md#tokens-and-context-window), dashboards), and secure ML/AI workloads end to end (Identity and Access Management [IAM], Virtual Private Cloud [VPC], encryption, scanning, auditing, guardrails).
>
> Tags like `[also: DOP]` mark material you met in another exam. It is still covered in full here.

## Table of contents

- [Exam tasks and skills](#exam-tasks-and-skills)
- [Task 4.1: Monitor model inference and performance](#task-41-monitor-model-inference-and-performance)
- [Task 4.2: Optimize infrastructure cost and performance](#task-42-optimize-infrastructure-cost-and-performance)
- [Task 4.3: Secure ML and AI workloads](#task-43-secure-ml-and-ai-workloads)
- [Gotchas and exam traps](#gotchas-and-exam-traps)
- [Quick-recall summary](#quick-recall-summary)

## Exam tasks and skills

> Summarized from the official MLA-C02 exam guide. Exact wording: https://docs.aws.amazon.com/aws-certification/latest/machine-learning-engineer-associate-02/machine-learning-engineer-associate-02.html

### Task 4.1: Monitor ML and AI model inference and performance
- **4.1.1** Monitor production model performance (CloudWatch generative Artificial Intelligence [AI] observability, Bedrock Model Evaluation, drift detection pipelines).
- **4.1.2** Monitor workflows for anomalies/errors in data processing or [inference](00-ml-basics.md#machine-learning).
- **4.1.3** Detect data distribution changes that affect performance.
- **4.1.4** Monitor production performance with A/B testing.
- **4.1.5** 🆕 Monitor and automate management of agent performance and coordination (coordination failures, truncated streaming, tool failures).
- **4.1.6** 🆕 Configure AI-specific Foundation Model (FM) performance monitoring (Bedrock evaluations).

### Task 4.2: Optimize and manage ML and AI infrastructure costs and performance
- **4.2.1** Select inference instance families for performance and cost.
- **4.2.2** Use tools to troubleshoot and analyze resources (CloudWatch, Bedrock AgentCore Observability, X-Ray).
- **4.2.3** Set up performance dashboards.
- **4.2.4** Optimize capacity for cost, performance and reliability.
- **4.2.5** Optimize costs and set cost quotas with cost management tools.
- **4.2.6** Optimize costs with purchasing options.
- **4.2.7** 🆕 Evaluate cost implications of FMs in production inference.
- **4.2.8** 🆕 Monitor agent resource consumption.
- **4.2.9** 🆕 Manage FM inference costs with usage optimization.
- **4.2.10** 🆕 Monitor AI-specific cost patterns (token usage, embedding computation, vector storage).

### Task 4.3: Secure ML and AI workloads and endpoints
- **4.3.1** 🆕 Secure Continuous Integration / Continuous Delivery (CI/CD) by scanning code and images (CodeGuru, Inspector).
- **4.3.2** Least privilege access to Machine Learning (ML) and AI artifacts.
- **4.3.3** IAM policies and roles for users and applications.
- **4.3.4** Monitoring, auditing, compliance and logging (CloudTrail, Config).
- **4.3.5** Troubleshoot and debug security issues.
- **4.3.6** Isolate ML/AI systems with Virtual Private Clouds (VPCs), subnets and security groups.
- **4.3.7** Identify and mitigate security risks and vulnerabilities.
- **4.3.8** 🆕 Select credential types for FM access (Bedrock Application Programming Interface [API] keys vs IAM credentials).
- **4.3.9** 🆕 Implement safeguards and sensitive data protection (Bedrock Guardrails) for [responsible AI](00-ml-basics.md#responsible-ai).

---

## Task 4.1: Monitor model inference and performance

### Production model monitoring (skills 4.1.1, 4.1.3) `[also: AIF]`

- **SageMaker Model Monitor**:
  1. Enable **data capture** on the endpoint (`DataCaptureConfig`: sampling %, request/response, Key Management Service [KMS]) or [batch transform](00-ml-basics.md#inference-modes) → captured data in Simple Storage Service (S3).
  2. Run a **baselining job** on training data → `statistics.json` + `constraints.json`.
  3. Create **monitoring schedules** (hourly/daily, or one-time) of four types:
     - **Data quality**: schema/statistics violations and **data drift** vs baseline ([missing values](00-ml-basics.md#data-cleaning), type mismatches, distribution distance).
     - **Model quality**: compares predictions to **ground truth [labels](00-ml-basics.md#features-labels-and-examples)** you upload later (merge job) → accuracy/precision/recall/[Root Mean Squared Error [RMSE]](00-ml-basics.md#regression-metrics) drift.
     - **Bias drift** (Clarify): post-training [bias](00-ml-basics.md#bias-in-data) metrics changing over time.
     - **Feature attribution drift** (Clarify): SHAP-based importance ranking changes ([Normalized Discounted Cumulative Gain [NDCG]](00-ml-basics.md#ranking-and-retrieval-metrics) score).
  4. **Violations** report in S3 + **CloudWatch metrics** → alarms → EventBridge → retraining (Domain 3) or notifications.
- **Distribution change detection (skill 4.1.3)**: statistical tests and distances (Kolmogorov-Smirnov [KS], Population Stability Index [PSI], Kullback-Leibler divergence [KL]/Jensen-Shannon divergence [JS] divergence, L-infinity), monitor input features and prediction distribution (prediction drift doesn't need labels), segment-level monitoring, seasonality awareness; for text/embeddings: embedding centroid drift, topic shifts, out-of-vocabulary rates.
- **CloudWatch generative AI observability**: out-of-the-box dashboards and traces for GenAI apps and agents (Bedrock invocations, AgentCore agents, other frameworks via OpenTelemetry): latency, token usage, errors, invocation details, end-to-end traces of model/tool calls.
- **Bedrock Model Evaluation** for production samples: periodically evaluate logged prompts/responses with **[LLM-as-a-judge](00-ml-basics.md#nlp-and-generation-metrics)** or automatic metrics to track quality over time; [Retrieval-Augmented Generation [RAG]](00-ml-basics.md#rag) evaluation for knowledge bases.
- **Drift detection pipelines**: scheduled SageMaker Pipelines/Step Functions jobs computing drift metrics on captured data, publishing to CloudWatch, alarming.
- **Exam triggers:** "detect when production inputs differ from training data" → **Model Monitor data quality**. "Model accuracy dropping; labels arrive weekly" → **model quality monitor with ground truth merge**. "Feature importance changing" → **feature attribution drift**. "Trace token usage and latency across an agent's model and tool calls" → **CloudWatch generative AI observability**.

### Monitoring workflows for anomalies and errors (skill 4.1.2) `[also: DOP]`

- **Pipelines/jobs**: SageMaker Pipelines execution status and step failures (EventBridge events: `SageMaker Model Building Pipeline Execution Status Change`, training/processing job state change), Step Functions execution failures, Glue job failures/Data Quality results, Firehose/Kinesis errors; CloudWatch Logs for jobs (`/aws/sagemaker/TrainingJobs`, `ProcessingJobs`, `Endpoints/<name>`).
- **Inference errors**: endpoint metrics `Invocations`, **`Invocation4XXErrors`**, **`Invocation5XXErrors`**, **`ModelLatency`**, **`OverheadLatency`**, `InvocationModelErrors`, `CPUUtilization`/`GPUUtilization`/`MemoryUtilization`, `ModelSetupTime` (serverless cold starts), async `ApproximateBacklogSize`, `InvocationsFailed`; Bedrock `InvocationClientErrors`, `InvocationServerErrors`, `InvocationThrottles`, `InvocationLatency`.
- **Anomaly detection**: CloudWatch **anomaly detection alarms** on metrics, **Amazon DevOps Guru** (ML-detected operational anomalies with insights), **Lookout-style** statistical checks in pipelines, Random Cut Forest on metric streams, log anomaly detection.
- **Exam triggers:** "alert when the endpoint's error rate or latency becomes unusual" → **CloudWatch anomaly detection alarm** on `Invocation5XXErrors`/`ModelLatency`. "Notify when a training pipeline fails" → **EventBridge rule on pipeline status → Simple Notification Service (SNS)**.

### A/B testing in production (skill 4.1.4)

- **SageMaker production variants**: multiple models behind one endpoint with **traffic weights** (e.g., 80/20); per-variant CloudWatch metrics; adjust weights with `UpdateEndpointWeightsAndCapacities` without redeploying; clients can force a variant with `TargetVariant` (e.g., for testers).
- **Measure**: business KPIs (conversion, click-through) logged with variant name, model quality with ground truth, latency/cost per variant; statistical significance before promoting.
- **Other options**: **shadow testing** (no user impact), Bedrock agent aliases/prompt versions split at the application level, CloudWatch Evidently-style feature flags in app code (AppConfig).
- **Exam triggers:** "compare business impact of two models on live users" → **production variants with weights**. "Gradually move traffic to the winner" → **update weights**.

### Monitoring agent performance and coordination (skill 4.1.5) 🆕 `[also: AIP]`

- **Signals**: task success/failure rate, steps per task, **tool call errors/timeouts**, tool latency, retries, guardrail interventions, model errors/throttles, token usage per session, session duration, **coordination failures** (supervisor misrouting, agents waiting on each other, loops/excessive iterations, handoff failures in multi-agent or [Agent-to-Agent protocol [A2A]](00-ml-basics.md#ai-agents) setups), **truncated streaming** (responses cut off by `max_tokens`/`stopReason=max_tokens`, client timeouts, connection drops), memory retrieval failures.
- **Tools**: **AgentCore Observability** (OpenTelemetry traces/spans for each agent step, model and tool call; metrics and dashboards in CloudWatch), **Bedrock Agents trace** (`enableTrace` shows orchestration reasoning, action group invocations, KB lookups, guardrail results), CloudWatch generative AI observability, X-Ray, Lambda metrics for tool functions, structured logs.
- **Automated management**: alarms on tool error rates/latency → EventBridge → Lambda (disable a failing tool, switch to fallback model/tool, page on-call), **circuit breakers** and retries with backoff in tools, **max iteration/timeouts** to stop loops, increase `maxTokens` or ask for shorter outputs when truncation detected, continuation logic for truncated streams, health checks on Model Context Protocol (MCP) servers/tool endpoints, auto-rollback of agent alias on degraded success rates.
- **Exam triggers:** "agent responses sometimes stop mid-sentence" → **truncation (`max_tokens`) or stream timeout** → raise max tokens/handle continuation, check client timeouts. "Find which tool call causes agent failures" → **AgentCore Observability traces / agent trace**. "Detect agents stuck in loops" → iteration metrics + limits.

### AI-specific FM performance monitoring (skill 4.1.6) 🆕 `[also: AIP]`

- **Operational metrics** (CloudWatch `AWS/Bedrock`): `Invocations`, `InvocationLatency`, **time to first token**, `InputTokenCount`, `OutputTokenCount`, `InvocationThrottles`, client/server errors, per model ID and inference profile; guardrail metrics (`InvocationsIntervened`).
- **Quality metrics**: scheduled **Bedrock model evaluation** / RAG evaluation jobs on sampled production traffic (correctness, [faithfulness](00-ml-basics.md#rag-specific-metrics), helpfulness, harmfulness), user feedback (thumbs), [hallucination](00-ml-basics.md#hallucination) indicators (contextual grounding scores), refusal rates, format validity rates.
- **Model invocation logging** to CloudWatch Logs/S3 (prompts, responses, metadata) as the data source for evaluation (with Personally Identifiable Information [PII] protection, see 4.3.9).
- **Exam triggers:** "continuously check whether the FM's answer quality declines" → **scheduled Bedrock evaluations (LLM-as-a-judge) on logged invocations**. "Alert when throttling increases" → **`InvocationThrottles` alarm**.

---

## Task 4.2: Optimize infrastructure cost and performance

### Selecting inference instance families (skill 4.2.1)

| Family | Use |
|---|---|
| **ml.c** (compute optimized: c5, c6i, c7g Graviton) | Central Processing Unit (CPU) inference for classic ML (XGBoost, scikit-learn), light Natural Language Processing (NLP) |
| **ml.m** (general purpose) | Balanced, small models, pre/post-processing |
| **ml.r** (memory optimized) | Large in-memory models/feature lookups |
| **ml.g** (g4dn T4, g5 A10G, g6 L4, g6e L40S Graphics Processing Units [GPUs]) | Cost-effective [Graphics Processing Unit [GPU]](00-ml-basics.md#gpu-accelerators-and-instance-families) inference for [deep learning](00-ml-basics.md#neural-networks-and-deep-learning)/[Large Language Models [LLMs]](00-ml-basics.md#foundation-model-and-llm) up to medium size |
| **ml.p** (p4d A100, p5 H100/H200) | Largest models, highest throughput, training |
| **ml.inf2** (Amazon Web Services [AWS] Inferentia2) | Lowest cost per inference for supported deep learning/LLM models (Neuron Software Development Kit [SDK] compilation) |
| **ml.trn1/trn2** (Trainium) | Training (also inference on trn) cost-efficiently |
| **Serverless inference** | CPU only; intermittent traffic |

- **Tools**: **SageMaker Inference Recommender** (load tests candidate instance types/configs, reports latency, throughput and cost per inference; default and advanced jobs), Compute Optimizer, CloudWatch utilization.
- **Exam triggers:** "lowest cost per inference for a transformer model at scale" → **Inferentia2 (inf2)**. "Small XGBoost model, real-time" → **ml.c CPU**. "Choose instance type with data-driven benchmarks" → **Inference Recommender**.

### Troubleshooting and analysis tools (skill 4.2.2) `[also: DOP]`

- **Amazon CloudWatch**: endpoint/job metrics, Logs Insights on container logs, alarms, anomaly detection, **Container/Lambda Insights**, generative AI observability, Application Signals.
- **Amazon Bedrock AgentCore Observability**: traces of agent sessions (model calls, tool invocations, memory operations), metrics (latency, errors, token usage, session counts), dashboards in CloudWatch, OpenTelemetry-compatible for third-party tools.
- **AWS X-Ray**: distributed traces across API Gateway → Lambda → SageMaker endpoint/Bedrock calls; find latency hotspots.
- **SageMaker tools**: **Debugger/Profiler** (training bottlenecks), **Model Monitor**, **Model Dashboard**, **Inference Recommender**, endpoint `ModelLatency` vs `OverheadLatency` (model compute vs SageMaker overhead/network).
- **Other**: CloudTrail (API errors/permissions), Cost Explorer (cost spikes), Trusted Advisor, Compute Optimizer, DevOps Guru.
- **Exam triggers:** "latency high: is it the model or the network/overhead?" → compare **`ModelLatency` vs `OverheadLatency`**. "Which agent step is slow?" → **AgentCore Observability traces**.

### Performance dashboards (skill 4.2.3) `[also: DOP]`

- **CloudWatch dashboards** combining endpoint metrics (invocations, latency p50/p90/p99, errors, utilization, instance count), Bedrock metrics (tokens, latency, throttles), Model Monitor violation metrics, pipeline status, cost metrics (billing/estimated charges); cross-account/cross-Region dashboards; automatic dashboards for SageMaker/Bedrock; generative AI observability dashboards.
- **SageMaker Model Dashboard** (governance view of models, endpoints, monitoring status), **SageMaker Studio** experiment/job views, **MLflow** User Interface (UI) for training metrics, **Amazon Quick (QuickSight)** for business-facing model KPIs (from logs in S3/Athena), Amazon Managed Grafana (out of scope for MLA but common).
- **Exam triggers:** "single view of latency, errors and token usage for all GenAI apps" → **CloudWatch dashboard/generative AI observability**.

### Optimizing capacity: cost, performance, reliability (skill 4.2.4)

- **Right-size and auto scale** endpoints (target tracking on invocations/concurrency; scheduled scaling for known peaks; minimum instances ≥ 2 across Availability Zones [AZs] for **reliability** of real-time endpoints; SageMaker spreads instances across AZs).
- **Consolidate**: multi-model endpoints, inference components, multi-container endpoints; **serverless/async with scale to zero** for low traffic; batch for offline.
- **Model optimization**: [quantization](00-ml-basics.md#model-compression), compilation (Neuron for Inferentia), [distillation](00-ml-basics.md#model-customization-options) to smaller models, efficient serving containers (continuous batching).
- **Capacity reservations**: Training Plans/reserved capacity for scarce GPUs; service quota increases in advance; Bedrock Provisioned Throughput for guaranteed FM capacity; cross-Region inference for resilience.
- **Exam triggers:** "endpoint must survive an Availability Zone (AZ) failure" → **≥ 2 instances** (SageMaker distributes across AZs). "Many low-traffic models" → **Multi-Model Endpoint (MME)/inference components**.

### Cost management tools and cost quotas (skill 4.2.5) `[also: DOP]`

- **AWS Budgets** (cost/usage budgets per service, tag or account; alerts on actual/forecast; **budget actions** to apply IAM/SCP restrictions or stop resources), **Cost Explorer** (analyze by service/tag/usage type; forecasts; Savings Plans recommendations), **AWS Billing and Cost Management** (cost allocation tags, Cost Categories, **Cost Anomaly Detection**, Data Exports/Cost and Usage Report [CUR]), **SageMaker cost allocation via tags** (jobs, endpoints, Studio users/spaces), Bedrock **application inference profiles** with tags to attribute FM costs per app/team.
- **Quotas as cost controls**: **Service Quotas** for SageMaker instance types per account (limit how many GPU instances can be launched), Bedrock tokens-per-minute quotas, SCPs/IAM conditions restricting allowed instance types (`sagemaker:InstanceTypes`), Studio lifecycle configs to shut down idle apps.
- **Exam triggers:** "alert data science team when monthly SageMaker spend forecast exceeds $10K" → **AWS Budgets**. "Prevent users from launching p5 instances" → **SCP/IAM condition on `sagemaker:InstanceTypes`**. "Attribute Bedrock spend to each application" → **application inference profiles + tags**.

### Purchasing options (skill 4.2.6)

- **SageMaker Savings Plans** (1 or 3 years, $/hour commitment, up to ~64% off; apply across instance families/Regions/components: Studio notebooks, training, real-time/serverless/async inference, batch transform, processing, Data Wrangler).
- **Managed Spot Training** (up to ~90% off for training/tuning; checkpointing; `MaxWaitTimeInSeconds`).
- **On-demand** for experiments and spiky usage; **SageMaker Training Plans** for reserved GPU capacity blocks; **Elastic Compute Cloud (EC2) Capacity Blocks for ML** for self-managed GPU clusters; **Bedrock Provisioned Throughput** commitments (no-commit hourly vs 1/6-month discounts); **batch inference** discount; **EC2 Savings Plans/Reserved Instances (RIs)** for self-managed inference on EC2/Elastic Kubernetes Service (EKS).
- **Exam triggers:** "steady SageMaker endpoint and training usage for 3 years" → **SageMaker Savings Plans**. "Cheap, interruptible training" → **Managed Spot Training**. "Guaranteed GPUs for a two-week training run next month" → **Training Plans / Capacity Blocks**.

### FM inference cost implications and optimization (skills 4.2.7, 4.2.9) 🆕 `[also: AIP]`

- **Cost model**: Bedrock on-demand = **input tokens × price + output tokens × price** (output usually several times more expensive; images/video priced per unit); Provisioned Throughput = hourly per model unit regardless of use; self-hosted = instance-hours regardless of tokens; **embedding** costs per input token; **vector store** costs (OpenSearch Serverless OpenSearch Compute Units [OCUs], Aurora instances, S3 Vectors storage/requests); KB ingestion (parsing with FMs/Bedrock Data Automation [BDA] adds cost); agent workflows multiply calls (planning + tool calls + reflection).
- **Estimate**: requests/day × (avg input + output tokens) × price; compare on-demand vs Provisioned Throughput break-even at steady high volume; include retries and context growth in chats.
- **Usage optimization**: smaller/cheaper models for simple tasks (routing/cascades), **prompt caching**, trim system prompts and [few-shot](00-ml-basics.md#prompt-engineering) examples, limit retrieved [chunks](00-ml-basics.md#chunking) ([rerank](00-ml-basics.md#reranking) to fewer), summarize conversation history, set `maxTokens`, structured concise outputs, **batch inference** for offline jobs, **semantic caching** of frequent questions, distillation, avoid unnecessary agent steps, cache [embeddings](00-ml-basics.md#embeddings-and-vector-databases) (don't re-embed unchanged docs).
- **Exam triggers:** "Large Language Model (LLM) bill dominated by long conversation histories" → **summarize/truncate history, prompt caching**. "Offline [classification](00-ml-basics.md#supervised-unsupervised-self-supervised-and-reinforcement-learning) of millions of records" → **batch inference** (cheaper). "Steady 24/7 high-volume usage" → evaluate **Provisioned Throughput** vs on-demand.

### Monitoring agent resource consumption and AI cost patterns (skills 4.2.8, 4.2.10) 🆕 `[also: AIP]`

- **Agent consumption**: tokens per session/task, number of model calls and tool invocations per task, Lambda tool duration/cost, AgentCore Runtime session duration/CPU/memory usage (consumption-based billing), memory storage/extraction usage, Gateway calls; spot runaway loops.
- **AI cost patterns**: **token usage** trends per model/app/user (`InputTokenCount`/`OutputTokenCount` metrics, invocation logs aggregated with Athena, application inference profile tags), **embedding computation** (re-embedding on every sync, large chunk overlap, frequent full re-indexes), **vector database storage** (dimension × count × replicas; quantization or smaller dimensions; S3 Vectors for cold vectors; delete stale vectors; OpenSearch Serverless minimum OCUs), retrieval call volume.
- **Tools**: CloudWatch metrics/dashboards and alarms (e.g., tokens per hour), **Cost Explorer** by usage type/tag, **Cost Anomaly Detection**, Budgets per inference profile tag, AgentCore Observability.
- **Exam triggers:** "a single agent session consumed thousands of tokens unexpectedly" → **per-session token metrics + iteration limits/alarms**. "Vector store cost growing fast" → **smaller embedding dimension/quantization/S3 Vectors, remove stale vectors**. "Embedding costs spike on each nightly sync" → **incremental ingestion** instead of full re-embedding.

---

## Task 4.3: Secure ML and AI workloads

### Securing CI/CD with code and image scanning (skill 4.3.1) 🆕 `[also: DOP]`

- **Amazon Inspector**: scans **Elastic Container Registry (ECR) container images** (on push + continuous, Operating System [OS] and language packages: Python wheels, npm), **Lambda functions** (packages + code), EC2; **CI/CD integration** (Inspector Software Bill of Materials [SBOM] generator/scan plug-ins for CodeBuild, Jenkins, GitHub Actions) to fail builds on critical Common Vulnerabilities and Exposures entries (CVEs); findings to Security Hub/EventBridge.
- **Amazon CodeGuru**: **CodeGuru Security**/Reviewer: static analysis of code for vulnerabilities (injection, hard-coded credentials, insecure crypto, resource leaks) and quality issues in pull requests/CI; **CodeGuru Profiler** for runtime performance.
- **Also**: dependency/secret scanning (git-secrets), Infrastructure as Code (IaC) scanning (cfn-guard, cfn-nag), signed images, least-privilege CodeBuild roles, protected branches and approvals, isolated build environments.
- **Exam triggers:** "block deployment of model containers with critical vulnerabilities" → **Inspector ECR scanning gate in pipeline**. "Detect hard-coded secrets in training code" → **CodeGuru Security**.

### Least privilege for ML and AI artifacts (skill 4.3.2)

- **Artifacts**: training data, feature groups, model artifacts (`model.tar.gz`), container images, notebooks, [Model Registry](00-ml-basics.md#model-registry) packages, prompts, knowledge bases, custom models, invocation logs.
- **Controls**: S3 bucket policies + IAM scoped to prefixes, **KMS keys** with key policies limited to specific roles (`kms:ViaService`), ECR repository policies, **Model Registry resource policies** (cross-account sharing with read-only), Feature Store/KB resource-level IAM (ARNs), **Lake Formation** permissions on training tables, SageMaker **role-based access per persona** (data scientist, ML engineer, [MLOps](00-ml-basics.md#mlops)) using **SageMaker Role Manager**, Studio **domain/user profile execution roles** and **spaces**, tag-based Attribute-Based Access Control [ABAC] (`sagemaker:ResourceTag/project`), Bedrock resource ARNs (models, guardrails, KBs, agents, prompts).
- **Exam triggers:** "data scientists may read only their project's datasets and models" → **ABAC tags / prefix-scoped policies + per-project roles**. "Quickly create persona-based least-privilege roles" → **SageMaker Role Manager**.

### IAM policies and roles in ML systems (skill 4.3.3) `[also: DOP]`

- **SageMaker execution role**: assumed by training/processing/endpoint/pipeline jobs (`sagemaker.amazonaws.com` trust): S3 data/artifacts, ECR pull, CloudWatch Logs, KMS, VPC Elastic Network Interface (ENI) permissions. Callers need **`iam:PassRole`** to give it to SageMaker.
- **Studio user profile/space roles** for humans; **service roles** for Bedrock customization jobs, knowledge bases (S3 read, embedding model invoke, vector store access), agents (model invoke, Lambda invoke, KB retrieve), AgentCore runtimes/gateways.
- **Application roles**: least privilege to invoke specific endpoints (`sagemaker:InvokeEndpoint` on endpoint Amazon Resource Name [ARN]) or Bedrock models/inference profiles/guardrails.
- **Condition keys**: `sagemaker:VpcSubnets`, `sagemaker:VpcSecurityGroupIds`, `sagemaker:NetworkIsolation`, `sagemaker:VolumeKmsKey`, `sagemaker:InstanceTypes`, `sagemaker:InterContainerTrafficEncryption`, `bedrock:GuardrailIdentifier`, `aws:SourceVpce`, `aws:RequestedRegion` → enforce secure configurations (e.g., deny training jobs without VPC/KMS).
- **Exam triggers:** "ensure all training jobs run in our VPC with encryption" → **IAM/SCP conditions on VPC and KMS keys**. "CI pipeline can't start training: PassRole denied" → **grant `iam:PassRole`**.

### Monitoring, auditing, compliance and logging (skill 4.3.4) `[also: DOP]`

- **AWS CloudTrail**: all SageMaker/Bedrock API calls (who created endpoints, changed models, invoked customization); data events for S3 artifacts; Bedrock runtime calls are logged as events (prompt content is not in CloudTrail); organization trails; integrity [validation](00-ml-basics.md#training-validation-and-test-sets).
- **AWS Config**: configuration history and rules for SageMaker (e.g., `sagemaker-endpoint-configuration-kms-key-configured`, `sagemaker-notebook-no-direct-internet-access`, `sagemaker-notebook-instance-kms-key-configured`) and S3/KMS; conformance packs; remediation.
- **Logging**: CloudWatch Logs for jobs/endpoints, **Bedrock model invocation logging**, KB/agent logs, VPC Flow Logs.
- **Governance**: **SageMaker Model Cards**, **Model Dashboard**, **ML Lineage Tracking**, Model Registry approvals, **Audit Manager**/Artifact for compliance evidence, Macie for sensitive training data, Security Hub for findings.
- **Exam triggers:** "who deleted the production endpoint?" → **CloudTrail**. "Continuously verify endpoints use KMS encryption" → **Config rule**. "Document model purpose and risks for auditors" → **Model Cards**.

### Troubleshooting security issues (skill 4.3.5)

| Symptom | Likely cause | Fix |
|---|---|---|
| Training job `AccessDenied` reading S3 | Execution role lacks `s3:GetObject`/bucket policy denies/KMS key policy missing role | Fix role/bucket/KMS policies |
| `ClientError: ... iam:PassRole` | Caller can't pass the execution role | Grant `iam:PassRole` on role ARN |
| VPC training job can't reach S3/ECR | No S3 gateway endpoint/ECR endpoints/NAT; Security Group (SG) rules | Add endpoints, fix routes/Security Groups (SGs) |
| Endpoint can't download model | Model artifact bucket/KMS permissions; VPC without S3 endpoint | Fix permissions/endpoints |
| Invoking endpoint returns `AccessDeniedException` | App role lacks `sagemaker:InvokeEndpoint`; endpoint policy/VPC endpoint policy restricts; `aws:SourceVpce` condition | Fix IAM/VPC endpoint policy |
| Bedrock `AccessDeniedException` | Model access not enabled/IAM missing model/inference profile ARN; Service Control Policy (SCP) blocks Region; guardrail condition not met | Enable access, fix IAM, include guardrail |
| [Distributed training](00-ml-basics.md#distributed-training) hangs in VPC | SG doesn't allow traffic between training instances | **Self-referencing SG** inbound rule |
| Network-isolated container fails calling Application Programming Interfaces (APIs) | **Network isolation** blocks egress (by design) | Remove dependency or disable isolation |
| KB ingestion fails | KB service role can't read S3/invoke embedding model/write vector store; vector store network policy | Fix role/data access policy |

- **Tools**: CloudTrail `errorCode`, IAM policy simulator, Access Analyzer, VPC Reachability Analyzer, Flow Logs, job/endpoint logs.

### Network isolation of ML/AI systems (skill 4.3.6) `[also: SAA]`

- **VPC design**: private subnets for training, processing, endpoints, Studio (VPC-only mode), notebook instances (disable direct internet access); **security groups** allowing only required traffic (self-referencing for distributed training, endpoint SG allowing app tier); Network Access Control Lists (NACLs) as extra guardrail; multiple AZs.
- **Private connectivity**: **interface VPC endpoints** for SageMaker API/runtime/Studio/Feature Store runtime, **Bedrock** (`bedrock`, `bedrock-runtime`, `bedrock-agent`, `bedrock-agent-runtime`), AgentCore, Security Token Service (STS), KMS, CloudWatch, ECR; **S3 gateway endpoint**; endpoint policies; no NAT/internet when possible.
- **Isolation features**: **network isolation** for containers, **inter-container traffic encryption**, KMS-encrypted volumes, separate accounts per environment (dev/test/prod) under Organizations with Service Control Policies (SCPs).
- **Exam triggers:** "training must never access the internet" → **private subnets, no Network Address Translation (NAT), VPC endpoints, network isolation**. "Studio users must not reach the internet" → **Studio VPC-only mode**. "Call Bedrock privately from VPC" → **Bedrock interface endpoint**.

### Identifying and mitigating ML/AI security risks (skill 4.3.7) `[also: AIP]`

| Risk | Mitigation |
|---|---|
| **Data poisoning** (malicious training data) | Data provenance/versioning, validation and anomaly detection, access controls on training data, review of fine-tuning datasets |
| **Model theft / unauthorized access to artifacts** | Encryption (KMS), least privilege, private registries, network isolation, audit |
| **Adversarial/evasion inputs** | Input validation, robust training, monitoring outliers |
| **Prompt injection / jailbreaks** (direct and indirect via documents/tools) | **Guardrails prompt attack filter**, separate instructions from data, least-privilege tools, human approval for sensitive actions |
| **Sensitive data [leakage](00-ml-basics.md#data-leakage)** (PII in prompts, outputs, logs, memory) | Guardrails PII filters, [redaction](00-ml-basics.md#masking-redaction-and-anonymization) before training/indexing, log masking, access controls on KB data (metadata filtering per user) |
| **Insecure dependencies/containers** | Inspector/CodeGuru scanning, patching, minimal images |
| **Excessive agent permissions** | Tool-level least privilege, AgentCore Identity scoped tokens, policy controls |
| **Model inversion/membership inference** | Limit output detail (probabilities), differential privacy, rate limiting |
| **Denial of wallet** (abuse driving token costs) | Throttling (API Gateway usage plans, Web Application Firewall [WAF]), quotas, budgets/alarms |
| **Supply chain** (untrusted third-party models) | Network isolation, scanning, trusted sources (JumpStart/Bedrock), evaluation |

- **Open Worldwide Application Security Project (OWASP) Top 10 for LLM applications** is the common reference list (prompt injection, sensitive information disclosure, supply chain, data/model poisoning, improper output handling, excessive agency, system prompt leakage, vector/embedding weaknesses, misinformation, unbounded consumption).

### Credential types for FM access (skill 4.3.8) 🆕

- **IAM credentials (recommended)**: roles with **temporary credentials** for apps (Lambda/ECS/EC2 roles), IAM Identity Center for people; SigV4-signed requests via Software Development Kits (SDKs); fine-grained IAM policies, CloudTrail attribution, conditions.
- **Amazon Bedrock API keys**: bearer tokens for simpler access (e.g., tools that expect an API key header):
  - **Short-term API keys**: generated from your current IAM session, valid up to the session's duration (max 12 hours), inherit that identity's permissions; recommended when API keys are needed.
  - **Long-term API keys**: tied to an auto-created IAM user with Bedrock permissions; set an expiration; **intended for exploration**, rotate/revoke, restrict with policies (can be disabled via SCP/IAM conditions organization-wide).
  - Use via `Authorization: Bearer <key>` or `AWS_BEARER_TOKEN_BEDROCK` environment variable with SDKs.
- **Choose**: production workloads → **IAM roles**; quick experiments/third-party tools without SigV4 → **short-term API keys**; avoid long-term keys in production.
- **Exam triggers:** "developer wants to try Bedrock quickly from a tool that only supports API keys" → **short-term Bedrock API key**. "Production app on Elastic Container Service (ECS) calls Bedrock" → **task IAM role**. "Block long-term Bedrock API keys org-wide" → **SCP/IAM condition**.

### Safeguards and sensitive data protection for responsible AI (skill 4.3.9) `[also: AIP]`

- **Amazon Bedrock Guardrails**: **content filters** (hate, insults, sexual, violence, misconduct; text and image), **prompt attack** filter, **denied topics**, **word filters** (custom + profanity), **sensitive information filters** (PII entities and custom regex → **block** or **mask/anonymize**), **contextual grounding checks** (grounding and relevance thresholds against sources), **Automated Reasoning checks** (verify responses against formal policies); apply on input and/or output; versions; use with `Converse`/`InvokeModel`, Agents, Knowledge Bases, or any model via **`ApplyGuardrail`**; enforce with IAM `bedrock:GuardrailIdentifier`; metrics on interventions.
- **Other protections**: PII redaction before training/indexing (Comprehend, Macie, Glue), invocation log encryption and **CloudWatch Logs data protection** masking, KB metadata-based access filtering, human review (A2I) for high-risk outputs, model cards and transparency, bias monitoring (Clarify), watermarking/content credentials for generated media (Titan/Nova images include invisible watermarks).
- **Exam triggers:** "mask customer phone numbers in chatbot responses" → **Guardrails sensitive info filter (mask)**. "Reduce hallucinations in RAG answers" → **contextual grounding check**. "Same safety policy for a self-hosted model" → **`ApplyGuardrail`**. "Ensure every app uses the approved guardrail" → **IAM condition**.

---

## Gotchas and exam traps

- Model Monitor needs **data capture** + **baseline**; **model quality** monitoring needs **ground truth labels**.
- Four monitor types: data quality, model quality, bias drift, feature attribution drift.
- **Production variants** = A/B (users affected); **shadow** = copy traffic (no impact).
- `ModelLatency` (model) vs `OverheadLatency` (SageMaker).
- **Inferentia2** = cheapest transformer inference; **Inference Recommender** picks instances.
- **SageMaker Savings Plans** cover training + inference + notebooks; Spot needs checkpoints.
- Output tokens cost more than input; **prompt caching** and **batch** cut cost.
- Real-time endpoints: **≥ 2 instances** for AZ resilience.
- `iam:PassRole` for SageMaker jobs; **self-referencing SG** for distributed training in VPC.
- **Network isolation** blocks all container egress.
- **Inspector** = CVEs in images/Lambda; **CodeGuru Security** = code vulnerabilities.
- Prefer **IAM roles** over Bedrock API keys; short-term keys ≤ 12 h; long-term keys for exploration only.
- Guardrails: content, prompt attack, denied topics, words, **PII mask/block**, **grounding**, automated reasoning; `ApplyGuardrail` for any model.

## Quick-recall summary

- **Monitor**: Model Monitor (capture, baseline, 4 monitor types, violations → alarms), drift statistics, CloudWatch generative AI observability, Bedrock evaluations on production samples, workflow/inference error metrics and anomaly detection, A/B variants, agent monitoring (tool failures, coordination, truncation) and automated responses, FM metrics (tokens, latency, throttles, Time To First Token [TTFT]).
- **Cost/performance**: instance families (c/m/r/g/p/inf2/trn), Inference Recommender, CloudWatch/AgentCore Observability/X-Ray, dashboards, capacity optimization (auto scaling, MME/inference components, scale to zero, multi-AZ), Budgets/Cost Explorer/anomaly detection/quotas, Savings Plans/Spot/Training Plans/Provisioned Throughput, FM cost model and token optimization, agent and AI cost patterns.
- **Security**: Inspector + CodeGuru in CI/CD, least-privilege artifacts (KMS, ABAC, Role Manager), execution roles and condition keys, CloudTrail/Config/Model Cards/lineage, troubleshooting table, VPC isolation and endpoints, AI threat mitigations (OWASP LLM Top 10), IAM vs Bedrock API keys, Guardrails and sensitive data protection.
