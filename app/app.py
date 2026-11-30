"""Gradio ZeroGPU inference demo for Kannada Citizen Services & Guarantee Schemes Q&A."""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from typing import Tuple

import gradio as gr

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from kannada_qa.metrics import detect_refusal
from kannada_qa.prompt_builder import SYSTEM_PROMPT_KN, format_user_prompt
from kannada_qa.text_utils import compute_script_purity, normalize_nfc

try:
    import spaces

    gpu_decorator = spaces.GPU(duration=30)
except ImportError:

    def gpu_decorator(fn):  # type: ignore[misc]
        return fn


MODEL_ID = os.getenv("KANNADA_QA_MODEL_ID", "google/gemma-3-4b-it")
ADAPTER_ID = os.getenv("KANNADA_QA_ADAPTER_ID", "")

_MODEL = None
_TOKENIZER = None


def _load_pipeline():
    global _MODEL, _TOKENIZER
    if _MODEL is not None and _TOKENIZER is not None:
        return _MODEL, _TOKENIZER

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    base_model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype=dtype,
        device_map="auto",
    )
    model = PeftModel.from_pretrained(base_model, ADAPTER_ID) if ADAPTER_ID else base_model
    model.eval()
    _MODEL, _TOKENIZER = model, tokenizer
    return _MODEL, _TOKENIZER


@gpu_decorator
def answer_question(mode_label: str, context_kn: str, question_kn: str) -> Tuple[str, str]:
    """Generate a Kannada response and compute script-purity & refusal telemetry."""
    import torch

    if not question_kn or not question_kn.strip():
        return "ದಯವಿಟ್ಟು ಕನ್ನಡದಲ್ಲಿ ಪ್ರಶ್ನೆಯನ್ನು ನಮೂದಿಸಿ.", "No input provided"

    mode = "grounded_qa" if mode_label.startswith("Context-Grounded") else "closed_book_qa"
    if mode == "grounded_qa" and (not context_kn or not context_kn.strip()):
        return "ಸಂದರ್ಭ ಆಧಾರಿತ ಮೋಡ್‌ಗೆ ದಯವಿಟ್ಟು ಕನ್ನಡ ಪಠ್ಯ (Context) ನೀಡಿ.", "Missing context"

    model, tokenizer = _load_pipeline()
    user_text = format_user_prompt(
        question_kn=question_kn,
        mode=mode,
        context_kn=context_kn if mode == "grounded_qa" else None,
    )
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT_KN},
        {"role": "user", "content": user_text},
    ]
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    prompt_len = inputs["input_ids"].shape[-1]

    t0 = time.perf_counter()
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=192,
            do_sample=False,
            repetition_penalty=1.05,
        )
    latency_ms = (time.perf_counter() - t0) * 1000.0
    answer = normalize_nfc(tokenizer.decode(outputs[0][prompt_len:], skip_special_tokens=True))

    purity, _, _ = compute_script_purity(answer)
    refused = detect_refusal(answer)
    telemetry = (
        f"Mode: `{mode}` | Refusal Triggered: **{'Yes' if refused else 'No'}** | "
        f"Kannada Script Purity: **{purity * 100:.1f}%** | Latency: **{latency_ms:.0f} ms**"
    )
    return answer, telemetry


EXAMPLES = [
    [
        "Context-Grounded (ಸಂದರ್ಭ ಆಧಾರಿತ)",
        "ಗೃಹ ಜ್ಯೋತಿ ಯೋಜನೆಯಡಿ ಕರ್ನಾಟಕದ ಗೃಹಬಳಕೆಯ ವಿದ್ಯುತ್ ಗ್ರಾಹಕರಿಗೆ ತಿಂಗಳಿಗೆ ಗರಿಷ್ಠ 200 ಯೂನಿಟ್‌ಗಳವರೆಗೆ ಉಚಿತ ವಿದ್ಯುತ್ ಸೌಲಭ್ಯ ದೊರೆಯುತ್ತದೆ. ವಾಣಿಜ್ಯ ಅಥವಾ ಕೈಗಾರಿಕಾ ಸಂಪರ್ಕಗಳಿಗೆ ಈ ಯೋಜನೆ ಅನ್ವಯಿಸುವುದಿಲ್ಲ.",
        "ಗೃಹ ಜ್ಯೋತಿ ಯೋಜನೆಯಡಿ ವಾಣಿಜ್ಯ ಅಂಗಡಿಗಳಿಗೆ ಉಚಿತ ವಿದ್ಯುತ್ ಸಿಗುತ್ತದೆಯೇ?",
    ],
    [
        "Context-Grounded (ಸಂದರ್ಭ ಆಧಾರಿತ)",
        "ಅನ್ನ ಭಾಗ್ಯ ಯೋಜನೆಯು ಅಂತ್ಯೋದಯ ಅನ್ನ ಯೋಜನೆ (AAY) ಮತ್ತು BPL ಪಡಿತರ ಚೀಟಿ ಹೊಂದಿರುವ ಕುಟುಂಬಗಳಿಗೆ ಹೆಚ್ಚುವರಿ ಆಹಾರ ಧಾನ್ಯ ಸೌಲಭ್ಯವನ್ನು ಒದಗಿಸುತ್ತದೆ.",
        "ಅನ್ನ ಭಾಗ್ಯ ಯೋಜನೆಯ ಅರ್ಜಿ ಶುಲ್ಕ ಎಷ್ಟು?",
    ],
    [
        "Closed-Book (ಯೋಜನೆ ನಿಯಮಗಳು)",
        "",
        "ಯುವ ನಿಧಿ ಯೋಜನೆಯಲ್ಲಿ ಪದವೀಧರರಿಗೆ ತಿಂಗಳಿಗೆ ಎಷ್ಟು ಭತ್ಯೆ ನೀಡಲಾಗುತ್ತದೆ?",
    ],
    [
        "Closed-Book (ಯೋಜನೆ ನಿಯಮಗಳು)",
        "",
        "ನನ್ನ ಗೃಹ ಲಕ್ಷ್ಮಿ ಯೋಜನೆಯ ₹2,000 ಹಣ ಬ್ಯಾಂಕಿಗೆ ಜಮಾ ಆಗಿದೆಯೇ?",
    ],
]

with gr.Blocks(title="Kannada Seva Q&A (LoRA)") as demo:
    gr.Markdown(
        "# ಕರ್ನಾಟಕ ನಾಗರಿಕ ಸೇವೆಗಳ ಕನ್ನಡ ಪ್ರಶ್ನೋತ್ತರ (Kannada Seva Q&A)\n"
        "Fine-tuned QLoRA assistant for **Karnataka Guarantee Schemes** (*Gruha Jyothi, Gruha Lakshmi, Shakti, Anna Bhagya, Yuva Nidhi*) & **Seva Sindhu**. "
        "**Note:** Static snapshot rules only — verify live status or policy updates on `sevasindhugs.karnataka.gov.in`."
    )
    mode_radio = gr.Radio(
        choices=[
            "Context-Grounded (ಸಂದರ್ಭ ಆಧಾರಿತ)",
            "Closed-Book (ಯೋಜನೆ ನಿಯಮಗಳು)",
        ],
        value="Context-Grounded (ಸಂದರ್ಭ ಆಧಾರಿತ)",
        label="Operating Mode",
    )
    context_box = gr.Textbox(
        lines=4,
        label="ಸಂದರ್ಭ (Kannada Context — required only in Context-Grounded mode)",
        placeholder="ಕನ್ನಡ ಪಠ್ಯವನ್ನು ಇಲ್ಲಿ ಅಂಟಿಸಿ...",
    )
    question_box = gr.Textbox(
        lines=2,
        label="ಪ್ರಶ್ನೆ (Kannada Question)",
        placeholder="ನಿಮ್ಮ ಪ್ರಶ್ನೆಯನ್ನು ಕನ್ನಡದಲ್ಲಿ ಬರೆಯಿರಿ...",
    )
    submit_btn = gr.Button("ಉತ್ತರ ಪಡೆಯಿರಿ (Ask)", variant="primary")
    answer_box = gr.Textbox(lines=4, label="ಉತ್ತರ (Answer / Refusal)")
    telemetry_md = gr.Markdown("Telemetry will appear here after inference.")

    submit_btn.click(
        fn=answer_question,
        inputs=[mode_radio, context_box, question_box],
        outputs=[answer_box, telemetry_md],
    )
    gr.Examples(
        examples=EXAMPLES,
        inputs=[mode_radio, context_box, question_box],
        cache_examples=False,
    )

if __name__ == "__main__":
    demo.launch()
