# AWS Certified Machine Learning Engineer – Associate (MLA-C02) Study Notes

Self-contained study notes for **MLA-C02**, the updated ML Engineer Associate exam (beta from September 29, 2026; MLA-C01 retired in English on September 28, 2026). Built from the official MLA-C02 exam guide and its in-scope service list. C02 keeps the same four domains but adds generative AI (Bedrock, RAG, agents, FM customization and evaluation) throughout. Every term is defined where it's used.

## How to study with this repo

1. **Skim [00-ml-basics.md](00-ml-basics.md)**: ML fundamentals (splits, overfitting, metrics, feature engineering, algorithms), GenAI (FMs, tokens, embeddings, RAG, chunking, customization options, agents), explainability and MLOps concepts. Domain files link back to it.
2. **Work through the four domain files.** Each starts with all official skills (🆕 = added in C02), then covers every service and technique with what it is, how to use it, and **exam triggers** (scenario words → answer). Each ends with gotchas and a quick-recall summary.
3. **Review [05-cheat-sheet.md](05-cheat-sheet.md)** before the exam.
4. **Look up abbreviations in [00-abbreviations-glossary.md](00-abbreviations-glossary.md).** Each is also spelled out on first use in every file; inside brackets the abbreviation uses square brackets.

## Files

| File | Domain | Weight |
|---|---|---|
| [00-ml-basics.md](00-ml-basics.md) | The 101 layer for ML and GenAI | — |
| [01-data-preparation.md](01-data-preparation.md) | Domain 1: Data Preparation for ML and AI | 28% |
| [02-model-development.md](02-model-development.md) | Domain 2: ML Model and FM Development | 24% |
| [03-deployment-orchestration.md](03-deployment-orchestration.md) | Domain 3: Deployment and Orchestration of ML and AI Workflows | 24% |
| [04-operate-monitor-secure.md](04-operate-monitor-secure.md) | Domain 4: Operating, Monitoring, and Securing ML and AI Solutions | 24% |
| [05-cheat-sheet.md](05-cheat-sheet.md) | Decision tables, traps, numbers | — |
| [00-abbreviations-glossary.md](00-abbreviations-glossary.md) | A–Z abbreviations | — |

## Overlap tags

`[also: AIP]` (Generative AI Developer Professional), `[also: AIF]` (AI Practitioner), `[also: DEA]` (Data Engineer Associate), `[also: DOP]` (DevOps Engineer Professional), `[also: SAA]` mark shared material. Everything is still covered in full here.

## Exam at a glance

- GA format per the guide: 50 scored + 15 unscored questions, passing score 720/1000, multiple choice and multiple response. The beta form is 85 questions in 170 minutes. Exam code printed on the landing page: ME1-C02.
- Removed from C01: Neo/edge optimization, BYOC as a named skill, model size reduction as a named skill, EventBridge infrastructure monitoring, provisioned concurrency/quota troubleshooting.
- Official guide: https://docs.aws.amazon.com/aws-certification/latest/machine-learning-engineer-associate-02/machine-learning-engineer-associate-02.html

> Newer services (S3 Vectors, AgentCore, Bedrock API keys, Custom Model Import, generative AI observability) are described as far as AWS's official documentation describes them; check the console for the latest limits.
