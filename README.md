# Agints Sovereign LLM Trainer Lite

Open-source **QLoRA / LoRA fine-tuning harness**, **Google Colab GPU notebook**, **PII & cloud-egress guardrail engine**, and **reproducible benchmark evaluator** for training in-house open-weights models (`Qwen2.5-7B`, `Mistral-7B`, `Llama-3.1-8B`) without sending agency data to external cloud APIs.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Agints/agints-llm-trainer-lite/blob/main/notebooks/train_civic_triage_lora.ipynb)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

- **Live Interactive Harness:** https://agints.com/model-trainer/
- **Full Portfolio:** https://agints.com/products/

---

## Why Agencies Train Models In-House

Most public agencies cannot send citizen SSNs, FOIA records, police SOPs, or utility telemetry to third-party SaaS model endpoints. This Lite Edition demonstrates Agints' open-weights training pipeline end-to-end:

| Stage | Module | Guarantee |
| :--- | :--- | :--- |
| **1. PII Scrub & Egress Gate** | `src/guardrails.py` | Strips SSN, phone, email, DOB, and utility/medical IDs before tokenization; rejects outbound cloud API endpoints; emits a SHA-256 audit hash per record. |
| **2. QLoRA Fine-Tuning** | `src/train_lora.py` & `notebooks/train_civic_triage_lora.ipynb` | 4-bit NF4 QLoRA (`r=16`, `alpha=32`, cosine schedule, gradient checkpointing) runnable on a single Google Colab T4/L4 GPU or an air-gapped on-prem node (`--offline`). |
| **3. Evaluation Gate** | `src/eval_harness.py` | Verifies strict JSON schema validity (`>= 95%`), statutory citation precision (`>= 90%`), and zero PII leakage (`100%`) before any checkpoint can be promoted. |

---

## Quick Start (Local CPU Dry-Run & Tests)

```bash
# 1. Run deterministic unit tests (guardrails, dataset scrubbing, eval gate)
python3 -m unittest discover -s tests -v

# 2. Dry-run the training pipeline without a GPU (scrubs JSONL + writes signed manifest)
python3 src/train_lora.py --dry-run --offline --output-dir /tmp/civic-lora-dryrun

# 3. Run the evaluation harness against the synthetic civic/FOIA eval suite
python3 src/eval_harness.py --eval-file data/civic_triage_eval.jsonl --out /tmp/eval_report.json
```

## Run Full GPU Fine-Tuning on Google Colab

Click the **Open in Colab** badge above to open [`notebooks/train_civic_triage_lora.ipynb`](notebooks/train_civic_triage_lora.ipynb) directly on a Colab T4 / L4 / A100 GPU, or execute headless on an agency GPU server:

```bash
pip install -r requirements.txt
python3 src/train_lora.py \
  --base-model Qwen/Qwen2.5-7B-Instruct \
  --train-file data/civic_triage_train.jsonl \
  --output-dir checkpoints/civic-triage-lora \
  --lora-r 16 --epochs 3
```

---

## Lite Edition Boundary

This repository is the clean **Apache 2.0 Lite Edition** maintained by [Agints](https://agints.com/) (`GESHA LLC`, SAM.gov UEI `MNDBBR59FNG5`). Production enterprise connectors (multi-GPU DeepSpeed/FSDP orchestration, agency Entra ID/OIDC RBAC, vLLM air-gapped serving, and domain-specific compliance corpora) are delivered under dedicated agency SOWs.
