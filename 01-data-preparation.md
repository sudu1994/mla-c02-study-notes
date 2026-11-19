# Domain 1: Data Preparation for ML and AI (28%)

> 🔰 New to a term? Concepts link to plain-English explanations in [the basics page](00-ml-basics.md) on first mention, and every abbreviation is spelled out on first use and listed in the [glossary](00-abbreviations-glossary.md).

> **About 14 of the 50 scored questions. The biggest domain.**
>
> Tests whether you can collect and store data (including streams, [multimodal](00-ml-basics.md#foundation-model-and-llm) data and vector stores), transform and engineer [features](00-ml-basics.md#features-labels-and-examples) (including [embeddings](00-ml-basics.md#embeddings-and-vector-databases), text pre-processing, [Retrieval-Augmented Generation [RAG]](00-ml-basics.md#rag) document prep, Personally Identifiable Information [PII] handling, [fine-tuning](00-ml-basics.md#model-customization-options) datasets), and validate quality and manage [bias](00-ml-basics.md#bias-in-data).
>
> Tags like `[also: DEA]` mark material you met in another exam. It is still covered in full here.

## Table of contents

- [Exam tasks and skills](#exam-tasks-and-skills)
- [Task 1.1: Collect and store data](#task-11-collect-and-store-data)
- [Task 1.2: Transform data and engineer features](#task-12-transform-data-and-engineer-features)
- [Task 1.3: Validate data quality and manage bias](#task-13-validate-data-quality-and-manage-bias)
- [Gotchas and exam traps](#gotchas-and-exam-traps)
- [Quick-recall summary](#quick-recall-summary)

## Exam tasks and skills

> Summarized from the official Amazon Web Services (AWS) Certified Machine Learning Engineer – Associate (MLA-C02) exam guide (beta from September 29, 2026). Exact wording: https://docs.aws.amazon.com/aws-certification/latest/machine-learning-engineer-associate-02/machine-learning-engineer-associate-02.html

### Task 1.1: Collect and store data
- **1.1.1** Extract data from sources (Simple Storage Service [S3], Elastic Block Store [EBS], Elastic File System [EFS], Relational Database Service [RDS], DynamoDB, OpenSearch).
- **1.1.2** Choose and configure storage by cost, performance, data structure and compliance.
- **1.1.3** Troubleshoot ingestion/storage capacity and scalability issues.
- **1.1.4** Ingest streaming data (Kinesis, Apache Flink, Apache Kafka).
- **1.1.5** Ingest and write appropriate formats (Parquet, JavaScript Object Notation [JSON], Comma-Separated Values [CSV], [Optimized Row Columnar [ORC]](00-ml-basics.md#file-formats)) by access pattern.
- **1.1.6** Merge data from multiple sources (code, Glue, Spark).
- **1.1.7** 🆕 Configure scalable vector databases (OpenSearch, RDS with pgvector, S3).
- **1.1.8** 🆕 Ingest and store diverse data types (text, images, audio).
- **1.1.9** Ingest data into SageMaker Feature Store.

### Task 1.2: Perform data transformation, feature engineering and pre-processing
- **1.2.1** Transform data with Glue, DataBrew, Spark on Elastic MapReduce (EMR), SageMaker Data Wrangler.
- **1.2.2** Create and manage features (SageMaker Feature Store).
- **1.2.3** Transform streaming data (Lambda, Spark).
- **1.2.4** Feature engineering (scaling, [standardization](00-ml-basics.md#feature-scaling), splitting, binning, [log transform](00-ml-basics.md#other-transformations), normalization).
- **1.2.5** 🆕 Configure and use embedding models for text and image data.
- **1.2.6** 🆕 Advanced text pre-processing (tokenization, domain-specific [augmentation](00-ml-basics.md#data-augmentation)).
- **1.2.7** 🆕 Prepare documents for RAG ([chunking](00-ml-basics.md#chunking), metadata extraction).
- **1.2.8** 🆕 Mask, redact and anonymize data.
- **1.2.9** 🆕 Prepare data for Foundation Model (FM) fine-tuning, continued pre-training and distillation.

### Task 1.3: Validate data quality and manage bias
- **1.3.1** Validate data quality (DataBrew, Glue Data Quality).
- **1.3.2** Label and annotate data.
- **1.3.3** Identify and mitigate bias (dataset splitting, shuffling, augmentation).
- **1.3.4** 🆕 Optimize multimodal data distributions with bias metrics across numeric, text and image data.
- **1.3.5** Resolve [class imbalance](00-ml-basics.md#class-imbalance) in numeric, text and image datasets.
- **1.3.6** 🆕 Validate Artificial Intelligence (AI) training data integrity (prompt-response pair [validation](00-ml-basics.md#training-validation-and-test-sets), content safety screening).
- **1.3.7** 🆕 Clean data (outliers, missing data [imputation](00-ml-basics.md#data-cleaning), deduplication).

---

## Task 1.1: Collect and store data

### Extracting from data sources (skill 1.1.1) `[also: DEA]`

| Source | How Machine Learning (ML) workflows read it |
|---|---|
| **Amazon S3** | The default ML data lake. SageMaker training reads S3 via input modes (below); Processing jobs, Glue, EMR, Athena, Data Wrangler read directly; S3 Select for subsets |
| **Amazon EBS** | Block storage attached to Elastic Compute Cloud (EC2)/notebook/training instances (File mode copies S3 data onto the training instance's EBS volume) |
| **Amazon EFS** | Shared Network File System (NFS) file system; SageMaker training can mount EFS as a data source (no copy; good for shared, iterative experiments in a Virtual Private Cloud [VPC]) |
| **Amazon FSx for Lustre** | High-throughput parallel file system linked to S3; fastest training input for large datasets and repeated [epochs](00-ml-basics.md#epoch-batch-step-and-learning-rate) (requires VPC) |
| **Amazon RDS / Aurora** | Export snapshots to S3 (Parquet), Structured Query Language (SQL) extraction via Glue JDBC/Data Wrangler/Processing jobs, Redshift/Athena federated queries, zero-ETL to Redshift |
| **Amazon DynamoDB** | **Export to S3** (point-in-time, no capacity used) for training; Streams for incremental changes; Glue connector |
| **Amazon OpenSearch Service** | Query/scroll Application Programming Interface (API) exports, OpenSearch Ingestion pipelines, snapshots to S3 |
| **Amazon Redshift** | `UNLOAD` to S3 (Parquet), Redshift ML, Data Wrangler/Athena connectors |
| **Others** | Athena (SQL over S3), Lake Formation-governed tables, Kinesis/MSK streams, DataSync/Storage Gateway for on-prem files |

- **SageMaker training input modes:**
  - **File mode** (default): downloads the full dataset to the instance's local storage before training starts (startup delay; needs disk space).
  - **Pipe mode**: streams data from S3 into the algorithm via Linux FIFOs (built-in algorithms with RecordIO-protobuf/CSV; faster start, less disk).
  - **FastFile mode**: exposes S3 objects as a Portable Operating System Interface (POSIX) file system and streams on demand (best of both; works with any script).
  - **FSx for Lustre** / **EFS** file system data sources: no download, high throughput, shared across jobs.
  - **Distribution**: `FullyReplicated` vs **`ShardedByS3Key`** (each instance gets a subset, for [distributed training](00-ml-basics.md#distributed-training)).
- **Exam triggers:** "training startup slow because dataset download takes long" → **FastFile/Pipe mode** or **FSx for Lustre**. "Train on DynamoDB data without affecting production" → **DynamoDB export to S3**. "Extract relational data to S3 for training" → **RDS snapshot export to S3 / Glue job**.

### Storage decisions: cost, performance, structure, compliance (skill 1.1.2) `[also: DEA, SAA]`

| Need | Choose |
|---|---|
| Massive, cheap, durable raw and curated datasets | **S3** (Standard → Intelligent-Tiering/IA/Glacier via lifecycle) |
| Ultra-low latency object access co-located with training | **S3 Express One Zone** |
| High-throughput repeated training reads | **FSx for Lustre** (S3-linked) |
| Shared notebooks/files across instances | **EFS** |
| Structured analytics/feature exploration | **Redshift**, **Athena** on Parquet |
| Low-latency online features at [inference](00-ml-basics.md#machine-learning) | **SageMaker Feature Store online store** (or DynamoDB/ElastiCache) |
| Historical features for training | **Feature Store offline store** (S3, Iceberg/Glue tables) |
| Vector similarity search | OpenSearch, Aurora/RDS pgvector, S3 Vectors (below) |
| Medical records (FHIR) | **AWS HealthLake** |

- **Performance levers**: columnar formats, partitioning (by date/label), file sizes ~100 MB–1 GB, compression (Snappy/GZIP), avoid millions of tiny files, S3 prefix parallelism.
- **Cost levers**: lifecycle tiering, Intelligent-Tiering for unknown access, delete intermediate artifacts, compress, Spot for processing.
- **Compliance**: encryption with Key Management Service [KMS] (S3, EBS volumes of training/endpoint instances, Feature Store), **Lake Formation** fine-grained access, **Macie** to find PII, data residency (Region choice), S3 Object Lock for immutable datasets, VPC-only access (VPC endpoints + bucket policy), versioned datasets for audit.
- **Exam triggers:** "training data contains PII; find it" → **Macie**. "Column-level access to training tables" → **Lake Formation**. "Cheapest storage for old training snapshots" → **S3 lifecycle to Glacier**.

### Troubleshooting ingestion and storage capacity (skill 1.1.3) `[also: DEA]`

| Symptom | Fix |
|---|---|
| Kinesis `ProvisionedThroughputExceededException` | More shards / **on-demand mode**, better partition key, Kinesis Producer Library (KPL) aggregation, backoff |
| Consumer lag (`IteratorAgeMilliseconds` rising) | More shards, Lambda parallelization factor, enhanced fan-out |
| Firehose delivery failures/backlog | Check destination permissions, buffer settings, transformation Lambda errors (backup bucket) |
| S3 `503 Slow Down` | Spread across prefixes, backoff, fewer small requests |
| Training job fails "No space left on device" | Increase **volume size** (`VolumeSizeInGB`), use FastFile/Pipe, FSx |
| DynamoDB throttling during feature writes | On-demand, write sharding, better keys |
| Glue job OOM/slow | More/bigger workers (G.2X), autoscaling, partitioning, pushdown predicates |
| Feature Store ingestion throttled | Batch with `PutRecord` concurrency, ingestion via Data Wrangler/Spark connector, check quotas |
| Service quotas (instances for training/processing) | Request quota increase per instance type |

### Ingesting streaming data (skill 1.1.4) `[also: DEA]`

- **Amazon Kinesis Data Streams**: shards (1 MB/s or 1,000 records/s in, 2 MB/s out), on-demand or provisioned, retention 24 h–365 days, partition keys for ordering, consumers (Lambda, Kinesis Client Library [KCL], Flink, Firehose, enhanced fan-out).
- **Amazon Data Firehose**: managed delivery to S3/Redshift/OpenSearch/Iceberg with buffering, **Lambda transformation**, **JSON → Parquet/ORC conversion**, dynamic partitioning: easiest way to land streaming features/events in S3 for training.
- **Amazon Managed Service for Apache Flink**: stateful [real-time](00-ml-basics.md#inference-modes) processing (windowed aggregations → real-time features), writes to Feature Store/S3/Kinesis.
- **Amazon Managed Streaming for Apache Kafka [MSK] (Apache Kafka)**: for existing Kafka producers/consumers; MSK Connect sinks to S3.
- **Kinesis Video Streams**: ingest video/audio streams from devices for ML (Rekognition Video, SageMaker).
- **Exam triggers:** "compute 5-minute rolling aggregates for real-time fraud features" → **Flink** → Feature Store online. "Land clickstream in S3 as Parquet with minimal code" → **Firehose**. "Existing Kafka pipeline" → **MSK**.

### Data formats by access pattern (skill 1.1.5) `[also: DEA]`

| Format | Best for | ML notes |
|---|---|---|
| **CSV** | Simple [tabular](00-ml-basics.md#data-types) exchange | Many built-in algorithms accept CSV (often **label in first column, no header**) |
| **JSON / JSON Lines** | Semi-structured, nested data, Application Programming Interfaces (APIs) | **JSONL** is the standard for **Bedrock fine-tuning/batch inference** and SageMaker batch transform inputs |
| **Parquet** | Analytics, feature tables, large tabular training data | Columnar, compressed, splittable; Athena/Spark/Glue friendly; supported by XGBoost/Autopilot |
| **ORC** | Hive/Spark analytics | Similar to Parquet |
| **Avro** | Streaming with schema evolution | Row-based |
| **RecordIO-protobuf** | SageMaker built-in algorithms | Most efficient for Pipe mode |
| **Images** (JPEG/PNG), **audio** (WAV/MP3/FLAC), **video** | Unstructured | Stored in S3 with manifest files listing objects + labels (**augmented manifest** JSON lines) |
| **TFRecord** | TensorFlow pipelines | Binary records |

- **Exam triggers:** "reduce Athena scan cost and speed up feature queries" → **Parquet**. "Bedrock fine-tuning data format" → **JSONL** prompt/completion pairs.

### Merging data from multiple sources (skill 1.1.6) `[also: DEA]`

- **AWS Glue**: crawlers → Data Catalog; Extract, Transform, Load (ETL) jobs (PySpark) to **join** sources (S3, Java Database Connectivity [JDBC] databases, DynamoDB), dedupe (FindMatches), write partitioned Parquet; job bookmarks for incremental loads; Glue Studio visual joins.
- **Apache Spark on EMR / EMR Serverless / Glue**: large-scale joins, window functions, feature computation; SageMaker can run Spark in **Processing jobs** (PySparkProcessor) or connect notebooks to EMR.
- **SageMaker Data Wrangler** (in SageMaker Canvas): visual import from S3, Athena, Redshift, Snowflake, Databricks and more; **join/concatenate** datasets; 300+ transforms; export to Processing jobs, pipelines, Feature Store.
- **Athena** SQL joins with CREATE TABLE AS SELECT (CTAS) to materialize merged datasets; **Redshift** for warehouse joins.
- **Programming**: pandas `merge`/`concat` in notebooks or Processing jobs for small/medium data.
- **Pitfalls**: join key mismatches (types, case), duplicate rows after many-to-many joins, time alignment (point-in-time correctness: only join feature values available at prediction time → avoids [leakage](00-ml-basics.md#data-leakage); Feature Store offline store supports point-in-time queries).

### Vector databases for AI applications (skill 1.1.7) 🆕 `[also: AIP, DEA]`

| Vector store | Characteristics | Choose when |
|---|---|---|
| **Amazon OpenSearch Service / OpenSearch Serverless (vector search collections)** | **K-Nearest Neighbors (k-NN)** plugin with **Hierarchical Navigable Small World (HNSW)** and **Inverted File index (IVF)** indexes (FAISS, Lucene, NMSLIB engines), **hybrid search** (keyword Best Matching 25 [BM25] + vector), filtering, [quantization](00-ml-basics.md#model-compression) (binary/byte/16-bit floating point [FP16]) to cut memory; Serverless scales automatically (OCUs) | Large-scale semantic + keyword search, high Queries Per Second (QPS), default for Bedrock Knowledge Bases quick create |
| **Amazon Aurora PostgreSQL / RDS for PostgreSQL with pgvector** | Vectors stored next to relational data; **HNSW** and **IVFFlat** indexes; SQL filtering/joins; Aurora Optimized Reads for large indexes | Existing PostgreSQL data, transactional + vector needs, moderate scale |
| **Amazon S3 Vectors** | Vector buckets and indexes **in S3**: very low storage cost, sub-second queries, huge scale; integrates with Bedrock Knowledge Bases and OpenSearch (tiering) | Massive, cost-sensitive vector storage with less frequent/latency-tolerant queries |
| **Amazon MemoryDB** (vector search) | In-memory, single-digit-ms vector search with durability | Real-time, very low latency (e.g., semantic caching) |
| **Amazon DocumentDB**, **Neptune Analytics** | Vector search with documents / graph | Existing document or graph workloads (GraphRAG with Neptune) |
| **Third-party** (Pinecone, MongoDB Atlas, Redis Enterprise) | Supported by Bedrock Knowledge Bases | Existing investments |

- **Configuration choices (by specification)**: **dimension** must match the embedding model (e.g., Titan Text Embeddings V2: 256/512/1024), **distance metric** (cosine, Euclidean/L2, inner product) per model guidance, **index type** (HNSW: fast, high [recall](00-ml-basics.md#classification-metrics), more memory; tune `M`, `ef_construction`, `ef_search`; IVF: less memory, needs training, tune `nlist`/`nprobe`), **metadata fields** for filtering (tenant, date, source), **sharding/replicas** for scale and High Availability (HA), quantization to reduce cost.
- **Exam triggers:** "add semantic search to an existing PostgreSQL app" → **pgvector**. "Hybrid keyword + semantic search at scale" → **OpenSearch**. "Billions of vectors at lowest cost" → **S3 Vectors**. "Microsecond-latency vector lookups" → **MemoryDB**.

### Ingesting and storing diverse data types (skill 1.1.8) 🆕

- **Store raw objects in S3** (images, audio, video, PDFs) with metadata (object tags or a DynamoDB/Glue catalog) and **manifest files** for training jobs.
- **Extract structure with AI services**: **Amazon Textract** (text, forms, tables from documents/scans), **Amazon Transcribe** (speech → text, speaker labels, custom vocabularies; **Transcribe Medical**), **Amazon Rekognition** (labels, faces, text in images/video), **Amazon Comprehend** (entities, key phrases, PII), **Comprehend Medical** (medical entities, Protected Health Information [PHI]), **Amazon Bedrock Data Automation** (multimodal extraction of documents, images, audio, video into structured output), multimodal embedding models (Titan Multimodal Embeddings, Nova multimodal embeddings).
- **Specialized**: **AWS HealthLake** (store/transform/query health data in FHIR format with medical Natural Language Processing [NLP]), **Kinesis Video Streams** (video ingest), **Amazon Translate** (normalize languages).
- **Exam triggers:** "convert scanned invoices to training text" → **Textract**. "Build a dataset from call recordings" → **Transcribe** (+ Comprehend). "Medical records into FHIR with entity extraction" → **HealthLake/Comprehend Medical**.

### Amazon SageMaker Feature Store (skills 1.1.9, 1.2.2) `[also: AIF]`

- **What it is & key terms:** a managed repository to **create, store, share and serve ML features** consistently for training and inference (avoids training/serving skew).
  - **Feature group**: a table of features with a **record identifier** (e.g., `customer_id`) and an **event time** feature (timestamp) per record; schema of feature definitions.
  - **Online store**: low-latency (ms) latest feature values for **real-time inference** (`GetRecord`, `BatchGetRecord`); **Standard** or **InMemory** tier; **Time To Live (TTL)** to expire records.
  - **Offline store**: full **history** in S3 (Glue Data Catalog table, optionally **Apache Iceberg** format) for training and **point-in-time correct** dataset creation (time travel; `create-dataset` helper); queried with Athena/Spark.
  - **Ingestion**: `PutRecord` API (streaming, writes to online + offline), **batch ingestion** with the SageMaker Python Software Development Kit (SDK) `ingest()`, Spark connector (EMR/Glue), **Data Wrangler export to Feature Store**, Processing jobs; **feature processors** (scheduled/pipelined PySpark transformations that write to feature groups).
  - **Discovery and governance**: search/tag features, lineage, cross-account sharing (RAM), KMS encryption, Identity and Access Management (IAM).
- **Exam triggers:** "same features for training and real-time inference without skew" → **Feature Store** (online + offline). "Build training set as of each label's timestamp" → **offline store point-in-time query**. "Low-latency lookup of customer features at inference" → **online store `GetRecord`**.

---

## Task 1.2: Transform data and engineer features

### Transformation tools (skill 1.2.1) `[also: DEA]`

| Tool | Best for |
|---|---|
| **AWS Glue** (ETL jobs, Studio, Glue for Ray/Python shell) | Serverless, scheduled, large-scale ETL into curated datasets; catalog integration |
| **AWS Glue DataBrew** | **No-code** visual cleaning/normalization (250+ transforms), profiling, recipes run as jobs; for analysts |
| **Spark on Amazon EMR** (EMR on EC2/Serverless/Elastic Kubernetes Service [EKS]) | Very large/custom distributed processing, Spot cost savings, existing Spark code |
| **SageMaker Data Wrangler** (in **SageMaker Canvas**) | ML-focused visual data prep: import, **data quality and insights report** (missing values, outliers, target leakage, imbalance), **quick model** to estimate feature usefulness, 300+ transforms (encode, scale, impute, featurize text/dates), custom PySpark/pandas, **generative AI chat for data prep**; export to **SageMaker Pipelines**, Processing job, Feature Store, Python code |
| **SageMaker Processing jobs** | Run your own pre-processing scripts (scikit-learn, PySpark, custom containers) on managed, ephemeral clusters; inputs/outputs in S3 |
| **Athena CTAS / Redshift SQL** | SQL transformations |
| **Lambda** | Lightweight event-driven transforms |

- **Exam triggers:** "data scientists want visual ML data prep with a leakage/imbalance report and export to a pipeline" → **Data Wrangler**. "Business analysts clean data without code" → **DataBrew**. "Run custom scikit-learn preprocessing on managed infrastructure" → **SageMaker Processing**.

### Transforming streaming data (skill 1.2.3) `[also: DEA]`

- **Lambda** on Kinesis/MSK/Simple Queue Service (SQS) event source mappings (per-record transforms, enrichment, writing features to Feature Store online store), **Firehose Lambda transformations**, **Spark Structured Streaming** (Glue streaming jobs, EMR), **Managed Service for Apache Flink** (stateful windows, joins of streams), EventBridge Pipes enrichment.
- **Exam triggers:** "transform each streaming record before storage with minimal ops" → **Firehose + Lambda transform**. "Windowed aggregations over streams" → **Flink** (or Spark Structured Streaming).

### Feature engineering techniques (skill 1.2.4)

| Technique | What/when |
|---|---|
| **Normalization (min-max)** | Scale to [0,1]; bounded features; neural nets, k-NN |
| **Standardization (z-score)** | Mean 0, std 1; linear models, SVM, Principal Component Analysis (PCA), gradient methods; robust when distributions roughly normal |
| **Robust scaling** | Uses median/IQR; outlier-heavy features |
| **Log transformation** | Compress right-skewed data (income, counts); handle with log(x+1) for zeros |
| **Binning (discretization)** | Group continuous values (age bands) to capture non-linear effects/reduce noise; quantile vs equal-width bins |
| **Feature splitting** | Split composite fields (timestamp → hour/day/month/weekday; address → city/zip; full name → first/last) |
| **[One-hot](00-ml-basics.md#encoding-categorical-data) encoding** | Nominal categories with few values |
| **Label/ordinal encoding** | Ordered categories |
| **Target/frequency encoding, embeddings** | High-cardinality categories |
| **Feature crossing / interactions** | Combine features (lat × long buckets) |
| **Text features** | Bag-of-words, **Term Frequency–Inverse Document Frequency (TF-IDF)**, n-grams, embeddings |
| **Imputation** | Mean/median/mode, model-based, add "missing" indicator |
| **Dimensionality reduction** | PCA, [feature selection](00-ml-basics.md#feature-selection-and-dimensionality-reduction) by importance/correlation |

- **Key rule**: fit scalers/encoders on **training data only**, then apply to validation/test/inference (avoid leakage); persist the transformation with the model (inference pipeline/preprocessing container).
- Tree-based models (XGBoost, random forest) don't need scaling; distance-based and gradient-based ones do.
- **Exam triggers:** "income feature heavily right-skewed" → **log transform**. "Features on very different scales for k-means" → **standardize/normalize**. "Date column unusable" → **split into components**.

### Embedding models (skill 1.2.5) 🆕 `[also: AIP]`

- **What**: models that turn text/images into dense vectors for search, clustering, [classification](00-ml-basics.md#supervised-unsupervised-self-supervised-and-reinforcement-learning) and RAG. Options: **Amazon Titan Text Embeddings V2** (configurable 256/512/1024 dimensions, normalization, multilingual), **Titan Multimodal Embeddings** / **Amazon Nova multimodal embeddings** (text + image in the same space), **Cohere Embed** (multilingual) on Bedrock; open models (sentence-transformers, BGE, E5, CLIP) hosted on **SageMaker AI** (JumpStart) or **BlazingText** (Word2Vec) for word embeddings.
- **Configuration**: choose dimension (smaller = cheaper storage/faster search, slightly lower accuracy), **normalize** vectors when using cosine/inner product, max input [tokens](00-ml-basics.md#tokens-and-context-window) (chunk to fit), batch embedding (Bedrock **batch inference** for large corpora), consistent model for indexing and querying (re-embed everything if you change models), input type hints (query vs document for some models).
- **Calling**: Bedrock `InvokeModel` with the embedding model ID (returns `embedding` array); SageMaker endpoint for self-hosted models.
- **Exam triggers:** "semantic search across text and product images" → **multimodal embeddings**. "Reduce vector storage cost with acceptable accuracy [loss](00-ml-basics.md#loss-function-and-gradient-descent)" → **smaller embedding dimension / quantization**. "Embed 100 million documents cheaply" → **batch inference**.

### Advanced text pre-processing (skill 1.2.6) 🆕

- **Tokenization**: splitting text into tokens. Classic NLP: word tokenization, lowercasing, stop-word removal, stemming/lemmatization, n-grams. Modern models use **subword tokenizers** (Byte-Pair Encoding [BPE], WordPiece, SentencePiece) tied to the model: always use the model's own tokenizer, count tokens to fit context windows/cost, handle special tokens and max sequence length (truncation/padding).
- **Normalization**: Unicode normalization, whitespace/HTML stripping, de-duplication, language detection (Comprehend), spelling correction where appropriate, consistent casing for case-insensitive models.
- **Domain-specific augmentation**: synonym/terminology replacement using domain dictionaries, **back-translation** (Translate to another language and back), paraphrasing with a Large Language Model (LLM), entity swapping, template-based synthetic examples, **synthetic data generation** with Foundation Models (FMs) for rare classes (validate quality); custom vocabularies (Transcribe), custom entity recognizers (Comprehend).
- **Exam triggers:** "too little training text for a rare intent" → **augmentation** (back-translation/LLM paraphrase). "Inputs exceed model context" → tokenize/count and **chunk/truncate**.

### Preparing documents for RAG (skill 1.2.7) 🆕 `[also: AIP]`

- **Parsing**: extract text from PDFs, HTML, Office docs, images and tables (Bedrock Knowledge Bases parsers: default text parsing, **foundation model parsing** or **Bedrock Data Automation** for complex layouts/tables/figures; Textract).
- **Chunking strategies** (Bedrock Knowledge Bases options):
  - **Fixed-size** (max tokens + **overlap %**): simple, predictable.
  - **Default** (~300 tokens, sentence-aware).
  - **Hierarchical**: small child chunks for precise retrieval, larger parent chunks returned for context.
  - **Semantic**: split where meaning changes (embedding similarity), better coherence, more cost.
  - **No chunking** (pre-chunked files), or **custom chunking with a Lambda** (e.g., LangChain/LlamaIndex splitters, splitting by headings/sections/table rows).
  - Trade-offs: small chunks = precise but lose context; large = context but noisy and token-costly; overlap preserves continuity.
- **Metadata extraction**: attach metadata (source, title, author, date, department, access level, product) via **`.metadata.json` sidecar files** in S3 or extracted by Lambda/LLM; enables **metadata filtering** at query time (e.g., only documents for this tenant/year) and citations.
- **Cleaning**: remove boilerplate (headers/footers/navigation), dedupe, fix encoding, redact PII before indexing, keep tables as structured text.
- **Exam triggers:** "answers miss context because chunks cut sections in half" → **hierarchical/semantic chunking or larger overlap**. "Users should only retrieve their department's documents" → **metadata + filtering**. "Complex PDFs with tables parsed poorly" → **FM-based parsing / Bedrock Data Automation**.

### Masking, redacting and anonymizing data (skill 1.2.8) 🆕

| Tool | Use |
|---|---|
| **Amazon Macie** | Discover PII/sensitive data in S3 buckets (managed + custom identifiers) |
| **Amazon Comprehend** `DetectPiiEntities`/`ContainsPiiEntities`, PII [redaction](00-ml-basics.md#masking-redaction-and-anonymization) jobs | Find and redact PII in text (names, SSNs, cards, addresses…) |
| **Comprehend Medical** `DetectPHI` | PHI in clinical text |
| **Amazon Transcribe** PII redaction | Redact PII in transcripts (and audio for Call Analytics) |
| **AWS Glue sensitive data detection** / Glue Studio "Detect PII" transform | Detect and mask/hash PII columns in ETL |
| **Glue DataBrew** | Masking/redaction, hashing, encryption transforms on columns |
| **Data Wrangler** | Custom transforms to drop/hash/encrypt columns |
| **Bedrock Guardrails sensitive information filters** | Mask/block PII in prompts and responses |
| **CloudWatch Logs data protection** | Mask PII in logs |
| **S3 Object Lambda** | Redact on read |

- **Techniques**: drop columns, **masking** (partial), **hashing** (one-way, salted to resist lookup), **tokenization** (reversible mapping in a secure vault), **generalization** (age → age band, zip → region), **noise/differential privacy**, **synthetic data** replacing real records, k-anonymity checks.
- **Exam triggers:** "remove PII from support transcripts before training an LLM" → **Comprehend/Transcribe PII redaction**. "Mask PII columns in a Glue ETL pipeline" → **Glue sensitive data detection**. "Which S3 buckets contain PII?" → **Macie**.

### Preparing data for FM fine-tuning, continued pre-training and distillation (skill 1.2.9) 🆕 `[also: AIP]`

| Customization | Data needed | Bedrock format (JSONL in S3) |
|---|---|---|
| **Fine-tuning** (supervised) | **Labeled** prompt → ideal response pairs (hundreds to thousands, high quality, task-specific) | `{"prompt": "...", "completion": "..."}` for text models; **conversational/Converse format** (`system`, `messages` with `user`/`assistant` roles) for chat models like Nova/Claude; image-text pairs for multimodal |
| **Continued pre-training** | **Unlabeled** domain text (large volume) to teach vocabulary/knowledge | `{"input": "..."}` |
| **Distillation** | **Prompts** (and optionally invocation logs); the **teacher** model generates responses used to train a smaller **student** | Prompts in JSONL or production invocation logs |
| **Reinforcement fine-tuning** | Prompts + reward functions/graders | Model-specific |

- **Dataset preparation steps**: collect representative examples → clean (dedupe, remove PII/toxic content, fix formatting) → validate schema (each line valid JSON with required keys) → respect **token limits** per record and record counts → split **training/validation** files → store in S3 with KMS encryption → grant the Bedrock customization **service role** access.
- **SageMaker AI** alternatives: fine-tune open models with **JumpStart** or custom training scripts (Hugging Face, Parameter-Efficient Fine-Tuning [PEFT]/Low-Rank Adaptation [LoRA]), **SageMaker HyperPod** for large-scale training; **Amazon Nova customization** recipes.
- **Exam triggers:** "teach a model company-specific style for support replies" → **fine-tuning with prompt/completion pairs**. "Model doesn't know industry jargon; lots of unlabeled documents" → **continued pre-training**. "Cut cost/latency by training a smaller model to mimic a large one" → **distillation**.

---

## Task 1.3: Validate data quality and manage bias

### Data quality validation (skill 1.3.1) `[also: DEA]`

- **AWS Glue Data Quality**: rules in **DQDL** (Data Quality Definition Language), e.g., `Completeness "age" > 0.95`, `IsUnique "id"`, `ColumnValues "amount" between 0 and 10000`, `RowCount > 1000`, `ReferentialIntegrity`, freshness; **recommendations** generated from data profiling; evaluate on Data Catalog tables or **inside Glue ETL jobs** (route bad rows, fail the job); **anomaly detection** on data statistics; results to CloudWatch/EventBridge.
- **AWS Glue DataBrew**: **data profiling** (statistics, missing values, distributions, correlations), **data quality rulesets** validated in profile jobs.
- **SageMaker Data Wrangler**: **Data Quality and Insights report** (duplicates, missing values, outliers, **target leakage**, class imbalance, feature correlation), quick model.
- **SageMaker Model Monitor baselines** (data quality constraints/statistics for production data, Domain 4).
- **Deequ** (open-source library behind Glue DQ) in Spark jobs.
- **Exam triggers:** "stop the pipeline when > 5% of a column is null" → **Glue Data Quality rule in the job**. "Detect target leakage before training" → **Data Wrangler insights report**.

### Labeling and annotation (skill 1.3.2) `[also: AIF]`

- **Amazon SageMaker Ground Truth**: managed **labeling jobs** with **built-in task types** (image classification, bounding boxes, semantic segmentation, text classification, **named entity recognition**, video object tracking, 3D point clouds, custom templates); workforces: **Amazon Mechanical Turk** (public), **private workforce** (your employees; required for sensitive data), **vendor** workforces (AWS Marketplace); **automated data labeling (active learning)**: a model labels confident items, humans label the rest (lower cost); **[annotation](00-ml-basics.md#labeling) consolidation** (multiple workers per item); output **augmented manifest** for training; **label verification/adjustment** jobs.
- **SageMaker Ground Truth Plus**: fully managed, expert workforce provided by AWS (you just submit data and requirements).
- **Human feedback for GenAI**: Ground Truth for preference data/Reinforcement Learning from Human Feedback (RLHF), human evaluation jobs (Bedrock model evaluation with human workers), Amazon Augmented AI (A2I) human review loops for low-confidence predictions.
- **Exam triggers:** "label 100,000 images at lowest cost" → **Ground Truth with automated labeling**. "Sensitive medical images must be labeled only by our staff" → **private workforce**. "Don't want to manage labelers at all" → **Ground Truth Plus**.

### Identifying and mitigating bias (skills 1.3.3, 1.3.4) `[also: AIF]`

- **Amazon SageMaker Clarify** (pre-training bias metrics on the dataset, before training): choose the **facet** (sensitive attribute) and label:
  - **Class Imbalance (CI)**: is one facet group under-represented?
  - **Difference in Proportions of Labels (DPL)**: do groups get positive labels at different rates?
  - **Kullback-Leibler divergence (KL) divergence (KL)**, **Jensen-Shannon (JS)**, **Lp-norm (LP)**, **Total Variation Distance (TVD)**, **Kolmogorov-Smirnov (KS)**: differences in label distributions between groups.
  - **Conditional Demographic Disparity (CDD)**: disparity controlling for a group/strata variable.
  - (Post-training bias metrics such as **Difference in Positive Proportions in Predicted Labels [DPPL]**, **disparate impact [DI]**, difference in recall/precision/accuracy, and **explainability** with [SHapley Additive exPlanations [SHAP]](00-ml-basics.md#shap) are in Domain 2/4.)
  - Runs as a **Clarify processing job** (or inside Data Wrangler/Pipelines); reports in Studio.
- **Mitigation techniques**: collect more representative data, **stratified dataset splitting** (keep group/label proportions in train/val/test), **shuffling** (avoid order effects, e.g., data sorted by date or class), **augmentation** of under-represented groups, **resampling/reweighting**, removing proxy features (zip code as proxy for race) carefully, balanced labeling instructions.
- **Multimodal bias (skill 1.3.4)**: measure representation across **numeric** facets (age bins), **text** (demographic terms, language/dialect coverage, sentiment by group; Comprehend to tag), **images** (skin tone, gender, lighting, angles: Rekognition labels/attributes to profile, then rebalance or augment), and evaluate model performance per group; Bedrock model evaluation includes bias/robustness datasets for FMs.
- **Exam triggers:** "check if loan approval labels differ by gender before training" → **Clarify pre-training bias (DPL)**. "Dataset sorted by class causes poor validation" → **shuffle**. "Validation set lacks rare class" → **stratified split**.

### Class imbalance (skill 1.3.5)

| Data type | Techniques |
|---|---|
| **Numeric/tabular** | **Oversampling** (random, **Synthetic Minority Over-sampling Technique [SMOTE]**/ADASYN synthetic points), **undersampling** majority, **class weights** (e.g., XGBoost `scale_pos_weight`), threshold tuning, [ensemble](00-ml-basics.md#ensembles) methods |
| **Text** | Augmentation (back-translation, paraphrase, synonym replacement, LLM-generated synthetic examples), oversampling, weighted loss |
| **Images** | Augmentation (flip, rotate, crop, color jitter, noise), synthetic images, oversampling, weighted loss, focal loss |
| **Evaluation** | Use **precision, recall, F1, PR-AUC**, per-class metrics, not accuracy |

- **Exam triggers:** "fraud is 0.5% of data; model predicts all non-fraud" → **SMOTE/oversample + class weights + recall/F1/PR-AUC**. "XGBoost with imbalanced binary labels" → **`scale_pos_weight`**.

### Validating AI training data integrity (skill 1.3.6) 🆕 `[also: AIP]`

- **Prompt-response pair validation**: schema checks (valid JSONL, required keys, roles alternate correctly), length/token limits, **no empty or truncated responses**, consistency (response actually answers prompt), deduplication (exact and near-duplicate), label/format consistency, no leakage of evaluation prompts into training, correct language.
- **Content safety screening**: detect toxic, hateful, sexual, violent content (Comprehend toxicity detection, **Bedrock Guardrails `ApplyGuardrail`** over each record, Rekognition content moderation for images), remove **PII/PHI** (Comprehend, Macie), remove copyrighted/licensed-restricted material, check for **data poisoning** (malicious/injected examples, backdoor triggers).
- **Quality scoring**: **[LLM-as-a-judge](00-ml-basics.md#nlp-and-generation-metrics)** to rate examples, human spot checks (Ground Truth), automated rules in Glue Data Quality/Lambda.
- **Provenance**: track dataset versions and sources (S3 versioning, lineage in SageMaker/MLflow).
- **Exam triggers:** "ensure the fine-tuning dataset has no toxic or PII content" → **Guardrails/Comprehend screening + PII redaction**. "Many training records are malformed" → **schema validation** before the job.

### Cleaning data (skill 1.3.7) 🆕

- **Outliers**: detect with z-score (|z| > 3), IQR rule (below Q1 − 1.5×IQR or above Q3 + 1.5×IQR), **Random Cut Forest** (SageMaker built-in anomaly detection), visualizations; treat by capping/winsorizing, log transform, removal (if errors), or keep (if real rare events, e.g., fraud).
- **Missing data imputation**: drop rows/columns (if few/useless), **mean/median** (numeric; median for skewed), **mode** (categorical), constant + missing-indicator column, **k-NN** or model-based imputation, forward/backward fill (time series).
- **Deduplication**: exact duplicates (hash rows), fuzzy matching (**Glue FindMatches** ML transform, DataBrew), near-duplicate text (MinHash/embeddings similarity); dedupe **before** splitting to avoid train/test contamination.
- **Other**: fix types/units/formats, standardize categories ("NY" vs "New York"), remove corrupt files/images, correct label noise.
- **Tools**: DataBrew, Data Wrangler, Glue (FindMatches, transforms), Processing jobs (pandas/Spark), Glue Data Quality to verify.
- **Exam triggers:** "duplicate customer records with slightly different spellings" → **Glue FindMatches**. "Skewed numeric feature with missing values" → **median imputation**.

---

## Gotchas and exam traps

- **File mode** downloads everything first; **Pipe/FastFile** stream; **FSx for Lustre** fastest repeated reads.
- Fit scalers/encoders on **training data only**; avoid **leakage**; join features **point-in-time**.
- Tree models don't need scaling; k-means/k-NN/neural nets do.
- **Accuracy** is misleading with imbalance → precision/recall/F1/PR-AUC.
- Feature Store: **online** = latest values, ms; **offline** = history in S3 for training.
- Vector index **dimension** must equal the embedding model's output; changing embedding models means re-embedding.
- **JSONL** for Bedrock customization; fine-tuning = labeled pairs; continued pre-training = unlabeled text; distillation = teacher → student.
- **Macie** finds PII in S3; **Comprehend** redacts PII in text; **Glue** sensitive data detection in ETL.
- **Clarify** pre-training bias (CI, DPL) uses the dataset, no model needed.
- **Ground Truth** automated labeling = active learning; **private workforce** for sensitive data; **Plus** = AWS-managed workforce.
- Dedupe before splitting.

## Quick-recall summary

- **Collect/store**: S3 (+ input modes File/Pipe/FastFile, FSx for Lustre, EFS), RDS/DynamoDB/OpenSearch extracts, storage by cost/performance/compliance, streams (Kinesis Data Streams [KDS], Firehose, Flink, MSK, Kinesis Video Streams [KVS]), formats (Parquet, JSONL, CSV, RecordIO), merges (Glue, Spark, Data Wrangler), vector stores (OpenSearch, pgvector, S3 Vectors, MemoryDB), multimodal ingestion (Textract, Transcribe, Rekognition, Bedrock Data Automation [BDA], HealthLake), Feature Store.
- **Transform**: Glue, DataBrew, EMR Spark, Data Wrangler, Processing jobs, Lambda/Flink for streams, feature engineering techniques, embeddings, tokenization/augmentation, RAG chunking + metadata, PII masking tools, FM customization datasets.
- **Validate**: Glue Data Quality (DQDL), DataBrew profiling, Data Wrangler insights, Ground Truth labeling, Clarify bias metrics + mitigation, imbalance techniques, training data integrity and safety screening, cleaning (outliers, imputation, dedup).
