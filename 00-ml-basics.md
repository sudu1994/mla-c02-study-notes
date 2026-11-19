# ML and GenAI Basics (the 101 layer)

> Plain-English explanations of the machine learning, generative Artificial Intelligence (AI), data and MLOps ideas the MLA-C02 notes rely on. Cloud Practitioner basics are left out. The first mention of each concept in the domain files links back here. Abbreviations are in [00-abbreviations-glossary.md](00-abbreviations-glossary.md).

## How MLA questions think

MLA asks *how a Machine Learning (ML) engineer gets data ready, picks and trains (or customizes) a model, deploys it, and keeps it accurate, cheap and secure in production*, for both traditional ML (SageMaker AI) and generative AI (Bedrock, Retrieval-Augmented Generation [RAG], agents). Answers favor managed, repeatable, monitored solutions.

---

## Core ML concepts

### Machine learning
Software that learns patterns from example data instead of hand-written rules. A **model** is the learned function; **training** fits it to data; **inference** (prediction) uses it on new data.

### Supervised, unsupervised, self-supervised and reinforcement learning
- **Supervised**: learn from labeled examples (input → known answer). **Classification** predicts a category (fraud/not fraud); **regression** predicts a number (price).
- **Unsupervised**: find structure without labels: **clustering** (group similar customers), **dimensionality reduction** (PCA), **anomaly detection**.
- **Self-supervised**: create labels from the data itself (predict the next word); how Large Language Models (LLMs) are pre-trained.
- **Reinforcement learning**: an agent learns by reward signals (Reinforcement Learning from Human Feedback [RLHF] tunes LLMs with human preference rewards).

### Features, labels and examples
A **feature** is an input variable (age, amount); the **label/target** is the answer to predict; each row is an **example/observation**.

### Training, validation and test sets
Split data: **training** (fit the model), **validation** (tune hyperparameters, early stopping), **test** (final unbiased estimate, used once). Typical 70/15/15 or 80/10/10. **Cross-validation** (k-fold) rotates validation folds for small datasets. **Stratified** splits keep class proportions; **time-based** splits for time series (never train on the future).

### Data leakage
When information from the test set or the future leaks into training (e.g., scaling with statistics computed on all data, features that reveal the label). Produces great offline scores and bad production results.

### Overfitting and underfitting
**Overfitting**: model memorizes training data (high training accuracy, low validation accuracy; high variance). Fix: more data, regularization (L1/L2, dropout), simpler model, early stopping, data augmentation, feature selection. **Underfitting**: model too simple (poor on both; high bias). Fix: more features, more complex model, longer training, less regularization.

### Bias–variance trade-off
**Bias** = error from overly simple assumptions; **variance** = error from sensitivity to training data. Good models balance both.

### Hyperparameters vs parameters
**Parameters** are learned (weights). **Hyperparameters** are set before training: learning rate, batch size, epochs, number of trees, max depth, regularization strength, number of layers.

### Epoch, batch, step and learning rate
An **epoch** = one pass over the training data; a **batch** = examples processed before a weight update; a **step/iteration** = one update; **learning rate** = size of each update (too high → diverges/oscillates; too low → slow or stuck).

### Loss function and gradient descent
The **loss** measures error (cross-entropy for classification, Mean Squared Error [MSE] for regression). **Gradient descent** adjusts weights to reduce loss. **Convergence** = loss stops improving; **vanishing/exploding gradients** stall or destabilize deep networks.

### Regularization
Penalties that discourage complexity: **L1** (lasso; pushes weights to zero, feature selection), **L2** (ridge; small weights), **dropout** (randomly drop neurons), **early stopping**.

### Catastrophic forgetting
When fine-tuning a model on new data makes it lose earlier knowledge. Mitigate with lower learning rates, mixing in original data, parameter-efficient fine-tuning (LoRA), fewer epochs.

### Class imbalance
One class is rare (fraud 0.1%). Accuracy becomes misleading. Fix: resample (**oversample** minority, e.g., **Synthetic Minority Over-sampling Technique [SMOTE]** synthetic examples; **undersample** majority), class weights, threshold tuning, better metrics (precision/recall, F1, PR-AUC).

### Ensembles
Combining models: **bagging** (train on random subsets and average; random forest), **boosting** (sequentially fix previous errors; XGBoost), **stacking** (a meta-model combines predictions). Usually more accurate, sometimes costlier.

---

## Data and feature engineering

### Data types
**Structured/tabular** (rows/columns), **semi-structured** (JSON), **unstructured** (text, images, audio, video), **time series**. **Numeric** (continuous/discrete) vs **categorical** (nominal: colors; ordinal: small/medium/large).

### File formats
**Comma-Separated Values [CSV]** (simple text rows), **JSON/JSON Lines** (one object per line; common for GenAI datasets), **Parquet**/**Optimized Row Columnar [ORC]** (columnar, compressed: fast analytics, read only needed columns), **Avro** (row-based with schema; streaming), **RecordIO-protobuf** (SageMaker's efficient binary format for built-in algorithms, with **Pipe mode** streaming).

### Data cleaning
Handle **missing values** (drop, impute with mean/median/mode, model-based imputation), **outliers** (detect with z-score/IQR; cap, transform, remove), **duplicates** (dedupe), inconsistent formats, wrong types.

### Feature scaling
**Normalization** (min-max to 0–1) and **standardization** (z-score: mean 0, std 1). Needed for distance/gradient-based models (k-Nearest Neighbors [k-NN], k-means, linear models, neural nets), not for tree models.

### Encoding categorical data
**One-hot encoding** (a binary column per category), **label/ordinal encoding** (integers, only for ordered categories), **target encoding**, embeddings for high-cardinality categories.

### Other transformations
**Binning** (group continuous values into ranges), **log transformation** (reduce skew of long-tailed values like income), **feature splitting** (split "2026-11-19" into year/month/day, or a name into first/last), **feature crossing** (combine features), **polynomial features**, **date/time features** (hour, weekday, holiday).

### Feature selection and dimensionality reduction
Keep only useful features (correlation, feature importance) to reduce overfitting and cost. **PCA** projects data into fewer dimensions.

### Data augmentation
Create extra training data: images (flip, rotate, crop), text (synonym replacement, back-translation, paraphrasing with a Large Language Model [LLM]), audio (noise, speed).

### Labeling
Getting correct answers for supervised data: human annotators, active learning (model labels easy items, humans label hard ones), programmatic labeling. Label quality directly limits model quality.

### Bias in data
Systematic skew: **sampling bias** (unrepresentative data), **label bias**, **measurement bias**, **historical bias**. Measured with metrics like **class imbalance (CI)** and **difference in proportions of labels (DPL)** across groups (**facets** = sensitive attributes such as gender or age).

### Masking, redaction and anonymization
**Masking** hides part of a value (`***-1234`), **redaction** removes it, **anonymization** makes re-identification impossible, **pseudonymization/tokenization** replaces identifiers with reversible tokens.

---

## Model types and algorithms

| Problem | Common algorithms |
|---|---|
| Binary/multiclass classification (tabular) | Logistic regression, decision trees, random forest, **XGBoost/LightGBM/CatBoost**, Linear Learner, neural networks |
| Regression | Linear regression, XGBoost, random forest, neural networks |
| Time series forecasting | **DeepAR**, ARIMA/ETS, Prophet, Chronos (foundation model) |
| Clustering | **k-means**, hierarchical |
| Anomaly detection | **Random Cut Forest**, isolation forest, autoencoders |
| Recommendation | Factorization Machines, collaborative filtering, two-tower neural models (Amazon Personalize) |
| Topic modeling (text) | Latent Dirichlet Allocation (LDA), Neural Topic Model |
| Text classification / embeddings | BlazingText, transformers (BERT) |
| Image classification / detection / segmentation | Convolutional Neural Networks [CNNs] (ResNet), object detection (Solid-State Drive [SSD], YOLO), semantic segmentation |
| Nearest neighbors | k-NN |
| Dimensionality reduction | PCA |

### Neural networks and deep learning
Layers of connected units learning complex patterns. **CNNs** for images, **Recurrent Neural Networks (RNNs)/Long Short-Term Memory networks (LSTMs)** for sequences (older), **transformers** (attention mechanism) for language, vision and more. Deep learning needs lots of data and Graphics Processing Units (GPUs).

### Transformers and attention
The architecture behind LLMs: **attention** lets each token weigh every other token in the context. **Encoder** models (BERT) understand text; **decoder** models (GPT, Claude, Llama) generate text.

---

## Evaluation metrics

### Confusion matrix
For binary classification: **true positives (TP)**, **false positives (FP)**, **true negatives (TN)**, **false negatives (FN)**.

### Classification metrics
- **Accuracy** = (TP+TN)/all: misleading with imbalance.
- **Precision** = TP/(TP+FP): of predicted positives, how many are right. Prioritize when **false positives are costly** (spam filter blocking real mail).
- **Recall (sensitivity, True Positive Rate [TPR])** = TP/(TP+FN): of real positives, how many were found. Prioritize when **false negatives are costly** (fraud, cancer).
- **F1** = harmonic mean of precision and recall (balance under imbalance).
- **Specificity** = TN/(TN+FP); **False Positive Rate (FPR)** = 1 − specificity.
- **Receiver Operating Characteristic (ROC) curve / Area Under the Curve (AUC)**: TPR vs FPR across thresholds; AUC 0.5 = random, 1.0 = perfect. **PR-AUC** better for heavy imbalance.
- **Log loss** (probability calibration). **Threshold** tuning trades precision vs recall.

### Regression metrics
**Mean Absolute Error [MAE]** (average absolute error, robust to outliers), **MSE**/**Root Mean Squared Error [RMSE]** (penalize large errors; RMSE in target units), **R²** (share of variance explained), **Mean Absolute Percentage Error [MAPE]** (percentage error).

### Ranking and retrieval metrics
**Precision@k**, **recall@k**, **MRR** (mean reciprocal rank), **Normalized Discounted Cumulative Gain [NDCG]** (graded ranking quality), **hit rate**: used for search, recommendations and RAG retrieval.

### NLP and generation metrics
- **Bilingual Evaluation Understudy (BLEU)**: n-gram overlap with reference translations (precision-oriented; translation).
- **Recall-Oriented Understudy for Gisting Evaluation [ROUGE]** (ROUGE-1/2/L): overlap with reference text (recall-oriented; **summarization**).
- **BERTScore**: semantic similarity using contextual embeddings (captures paraphrases).
- **Semantic similarity**: cosine similarity between embeddings of output and reference.
- **Perplexity**: how surprised a language model is by text (lower is better; intrinsic LM quality).
- **Exact match**, **F1** for QA.
- **LLM-as-a-judge**: a strong model scores outputs on criteria (correctness, helpfulness, faithfulness, harmfulness) with a rubric.
- **Human evaluation**: people rate or compare outputs (gold standard, slow and expensive).

### RAG-specific metrics
**Context relevance/precision** (retrieved chunks are relevant), **context recall/coverage** (all needed info retrieved), **faithfulness/groundedness** (answer supported by retrieved context, no hallucination), **answer relevance/correctness**, **citation accuracy**.

---

## Generative AI concepts

### Foundation model and LLM
A **foundation model (FM)** is a large model pre-trained on broad data and adaptable to many tasks; an **LLM** is a text FM. **Multimodal** models accept/produce several types (text, image, audio, video).

### Tokens and context window
Models read/write **tokens** (word pieces). The **context window** is the max tokens per request (input + output). Cost and latency scale with tokens.

### Inference parameters
**Temperature** (randomness; low = deterministic), **top-p** (nucleus sampling), **top-k**, **max tokens**, **stop sequences**.

### Prompt engineering
Designing inputs: instructions, **system prompt**, **zero-shot**, **few-shot** (examples in the prompt), **chain-of-thought** (step-by-step reasoning), output format constraints (JSON), role prompting, templates with variables. **Prompt management** = versioning and testing prompts like code.

### Embeddings and vector databases
An **embedding model** turns text/images into vectors capturing meaning; similar items are close (cosine similarity). A **vector database/index** finds nearest neighbors fast using **approximate nearest neighbor (ANN)** indexes such as **Hierarchical Navigable Small World [HNSW]** (graph-based, fast, memory heavy) or **Inverted File index [IVF]** (clustered).

### RAG
**Retrieval-Augmented Generation**: retrieve relevant chunks from your data and put them in the prompt so answers are grounded and current, without retraining. Pipeline: ingest → **chunk** → embed → index → retrieve (vector, keyword or **hybrid**) → optional **rerank** → generate with citations.

### Chunking
Splitting documents into pieces for retrieval: **fixed-size** with overlap, **semantic** (by meaning shifts), **hierarchical** (small chunks for search, parent chunks for context), document-structure-aware (headings, tables). Too big = diluted relevance; too small = missing context.

### Reranking
A second model re-scores retrieved candidates against the query to put the most relevant first (improves precision).

### Model customization options
From cheapest to most involved: **prompt engineering** → **RAG** → **fine-tuning** (supervised training on labeled prompt/response pairs to change style/task behavior) → **continued pre-training** (unlabeled domain text to teach domain knowledge/vocabulary) → **distillation** (train a smaller "student" model on a larger "teacher" model's outputs for lower cost/latency) → training from scratch. **Parameter-Efficient Fine-Tuning (PEFT)/LoRA** fine-tunes a small set of added weights (cheaper, less forgetting).

### Hallucination
Confident but false model output. Reduce with RAG, grounding checks, lower temperature, citations, guardrails, evaluation.

### AI agents
Systems where a model plans and calls **tools** (Application Programming Interfaces [APIs], code, search) over multiple steps, keeping **state/memory**, sometimes with multiple cooperating agents. Protocols: **MCP** (Model Context Protocol: agent ↔ tools/data) and **A2A** (Agent-to-Agent: agent ↔ agent communication).

### Responsible AI
Fairness, explainability, privacy, safety, robustness, transparency, governance. Tools: bias metrics, explanations (SHAP), guardrails, model cards, human review.

---

## Explainability

### SHAP
**SHapley Additive exPlanations**: assigns each feature a contribution to a prediction (from game theory). **Global** explanations (which features matter overall) and **local** ones (why this prediction). SageMaker Clarify uses SHAP.

### Partial dependence plots
Show how predictions change as one feature varies, averaging others.

---

## MLOps concepts

### MLOps
DevOps practices for ML: versioned data/code/models, automated pipelines (process → train → evaluate → register → deploy), Continuous Integration / Continuous Delivery (CI/CD), monitoring and retraining.

### Experiment tracking
Recording each run's code, data version, hyperparameters, metrics and artifacts so results are reproducible and comparable (MLflow).

### Model registry
Catalog of model versions with metadata, metrics, approval status and lineage; deployments pull approved versions.

### Drift
- **Data drift**: input distribution changes from training data.
- **Concept drift**: relationship between inputs and target changes (fraud patterns evolve).
- **Model quality drift**: accuracy drops (needs ground-truth labels).
- **Bias drift** and **feature attribution drift**: fairness or feature importance shifts.

### Online vs offline evaluation
**Offline**: metrics on held-out data before deployment. **Online**: production behavior via **A/B testing** (split live traffic between variants), **shadow testing** (new model gets a copy of traffic, responses not returned to users), canary releases.

### Inference modes
**Real-time** (low latency, always-on endpoint), **serverless** (scales to zero, cold starts), **asynchronous** (queue large/slow requests, results to Simple Storage Service [S3]), **batch** (offline scoring of whole datasets).

### Model compression
**Quantization** (lower-precision weights such as 8-bit integer [INT8]/16-bit floating point [FP16]), **pruning** (remove weights), **distillation**: smaller, faster, cheaper models.

### Distributed training
**Data parallel** (each Graphics Processing Unit [GPU] has a full model copy and trains on different batches; gradients synchronized) vs **model parallel** (model split across GPUs because it doesn't fit in one). Needed for large data/models.

### GPU, accelerators and instance families
GPUs (NVIDIA on **P** and **G** instances) and Amazon Web Services (AWS) chips (**Trainium** for training, **Inferentia** for inference) accelerate deep learning. Central Processing Unit (CPU) instances suit classic ML and light inference.
