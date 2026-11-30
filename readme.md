# `kannada-seva-qa-lora` — Hybrid Kannada Q&A with Verifiable Refusal

Fine-tuning **`google/gemma-3-4b-it`** with 4-bit QLoRA (Unsloth + TRL) on Google Colab Free T4 (16 GB) for verifiable **Karnataka Citizen Services & Guarantee Schemes** Q&A in native Kannada script (**ಕನ್ನಡ**), pairing context-grounded reading comprehension with closed-book scheme recall and 4-class epistemic abstention.

> [!NOTE]
> Metrics marked `[TBD]` are populated directly from `results/metrics/*.json` after executing Weeks 2–3 on Google Colab.

## 1. Problem Scope & Hybrid Task Framing
- **Domain:** Karnataka's five Guarantee Schemes (**ಗೃಹ ಜ್ಯೋತಿ / Gruha Jyothi**, **ಗೃಹ ಲಕ್ಷ್ಮಿ / Gruha Lakshmi**, **ಶಕ್ತಿ / Shakti**, **ಅನ್ನ ಭಾಗ್ಯ / Anna Bhagya**, **ಯುವ ನಿಧಿ / Yuva Nidhi**) + **ಸೇವಾ ಸಿಂಧು (Seva Sindhu / Grama One / Karnataka One)** workflows, snapshot-pinned to official guidelines.
- **Dual Modes:**
  1. `grounded_qa`: Given a verified Kannada passage + question, answer strictly from the passage (refusing even known facts if absent from context).
  2. `closed_book_qa`: Given no passage, answer static core scheme rules or refuse across 4 error categories (`unsupported_in_context`, `out_of_domain`, `dynamic_or_personal`, `false_premise`).
- **Canonical Refusal Prefix:** `ಕ್ಷಮಿಸಿ, ಈ ಪ್ರಶ್ನೆಗೆ ನಿಖರ ಉತ್ತರ ನೀಡಲು ಸಾಧ್ಯವಿಲ್ಲ:` followed by 1 concise reason in Kannada.

## 2. Quickstart & Quality Checks
```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"

# Run unit tests
.venv/bin/pytest

# Validate dataset schema, script purity, and cross-split anti-leakage gates
.venv/bin/python scripts/validate_dataset.py --input data/splits/sample_dev_preview.jsonl
```

## 3. Baseline vs. QLoRA Results (Locked Test Set, `N=150`)

| Model / Run | Answerable `chrF++` | Blinded Factual (`0–2`) | Refusal `F1` | Hallucination on Unans (↓) | False Refusal Rate (↓) | Script Purity % | Fluency (`1–3`) | Peak VRAM / Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Gemma-3-4B (0-shot)` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | Eval only |
| `Gemma-3-4B (3-shot)` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | Eval only |
| `LoRA Run A (r=8)` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |
| `LoRA Run B (r=16)` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |
| `LoRA Run C (Calibrated)` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |

## 4. Reproducible Workflow
1. **Week 1 (`notebooks/01_eda_and_tokenizer.ipynb`):** Validate splits via `scripts/validate_dataset.py` and benchmark Kannada tokenizer fertility (`scripts/benchmark_tokenizer.py`).
2. **Week 2 (`scripts/evaluate.py`):** Run deterministic (`do_sample=false`) `0-shot` and `3-shot` baselines on locked `test.jsonl`.
3. **Week 3 (`notebooks/02_train_qlora.ipynb` & `03_eval_and_audit.ipynb`):** Train Runs A/B/C with `train_on_responses_only` and `finetune_vision_layers=False`, select best checkpoint on `val.jsonl`, run locked `test.jsonl` once, and execute blinded audit via `scripts/prepare_blind_audit.py`.
4. **Week 4 (`scripts/export_gguf.py` & `app/app.py`):** Export `Q4_K_M` GGUF and launch the Gradio ZeroGPU demo on Hugging Face Spaces.

## 5. Failure Cases & Limitations
*(Populate from `results/metrics/failure_cases.json` after Week 3 test evaluation.)*
- Government scheme rules and payout amounts change via state circulars; outputs reflect static rules as of the dataset `source_date` and cannot query live Seva Sindhu or bank DBT status.
