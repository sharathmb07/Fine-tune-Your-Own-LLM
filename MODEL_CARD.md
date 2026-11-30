---
language:
  - kn
base_model: google/gemma-3-4b-it
license: gemma
tags:
  - qlora
  - unsloth
  - kannada
  - question-answering
  - abstention
  - karnataka
metrics:
  - chrf
---

# Kannada Seva Q&A LoRA (`gemma-3-4b-it`)

## Model Summary
A 4-bit QLoRA adapter trained on **`google/gemma-3-4b-it`** (via `unsloth/gemma-3-4b-it-unsloth-bnb-4bit`) for hybrid context-grounded and closed-book Kannada Q&A covering Karnataka's five Guarantee Schemes (*Gruha Jyothi, Gruha Lakshmi, Shakti, Anna Bhagya, Yuva Nidhi*) and *Seva Sindhu* procedures, with explicit abstention training on unanswerable, out-of-domain, dynamic/personal, and false-premise queries.

## Training Configuration
- **Hardware:** Google Colab Free Tesla T4 (16 GB VRAM)
- **Framework:** Unsloth `FastModel` (`finetune_vision_layers=False`, `finetune_language_layers=True`) + TRL `SFTTrainer` + `train_on_responses_only`
- **Adapter Hyperparameters:** `[TBD — insert winning config from configs/run_*.yaml]`
- **Peak VRAM / Runtime:** `[TBD — from results/metrics/*_train_log.json]`

## Evaluation Results (Locked Test Set, `N=150`)
`[TBD — mirror exact metrics table from results/metrics/comparison_summary.json and human_audit.json]`

## Intended Use & Out-of-Scope Limitations
- **Intended Use:** Portfolio demonstration and informational Q&A in Kannada over documented static rules of the covered Karnataka citizen schemes as of the snapshot date.
- **Out of Scope & Risks:** Does **not** verify live application status, ration card status, or DBT payments; may become stale if Government of Karnataka revises eligibility or benefits after the dataset `source_date`. Always verify directly on `sevasindhugs.karnataka.gov.in`.
