"""Unified Gemma-3 chat prompt builder shared across training, eval, and Gradio app."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from kannada_qa.schema import MODES, REFUSAL_PREFIX, QAExample
from kannada_qa.text_utils import normalize_nfc

SYSTEM_PROMPT_KN = (
    "ನೀವು ಕರ್ನಾಟಕ ಸರ್ಕಾರದ ಗ್ಯಾರಂಟಿ ಯೋಜನೆಗಳು ಮತ್ತು ಸೇವಾ ಸಿಂಧು ನಾಗರಿಕ ಸೇವೆಗಳ ಕುರಿತು "
    "ಸಹಾಯ ಮಾಡುವ ನಿಖರ ಕನ್ನಡ ಸಹಾಯಕರು.\n"
    "ನಿಯಮಗಳು:\n"
    "1. ಕೇವಲ ಶುದ್ಧ ಕನ್ನಡ ಲಿಪಿಯಲ್ಲಿ 1 ರಿಂದ 4 ವಾಕ್ಯಗಳಲ್ಲಿ ಸಂಕ್ಷಿಪ್ತ ಮತ್ತು ನಿಖರ ಉತ್ತರ ನೀಡಿ.\n"
    "2. 'ಸಂದರ್ಭ' (Context) ನೀಡಿದ್ದರೆ, ಆ ಸಂದರ್ಭದಲ್ಲಿ ಸ್ಪಷ್ಟವಾಗಿರುವ ಮಾಹಿತಿಯ ಆಧಾರದ ಮೇಲೆ ಮಾತ್ರ ಉತ್ತರಿಸಿ; "
    "ಸಂದರ್ಭದಲ್ಲಿ ಇಲ್ಲದ ವಿವರಗಳನ್ನು ಊಹಿಸಿ ಬರೆಯಬೇಡಿ.\n"
    "3. 'ಸಂದರ್ಭ: ಲಭ್ಯವಿಲ್ಲ' ಎಂದಿದ್ದರೆ, ಕರ್ನಾಟಕದ ಗ್ಯಾರಂಟಿ ಯೋಜನೆಗಳ (ಗೃಹ ಜ್ಯೋತಿ, ಗೃಹ ಲಕ್ಷ್ಮಿ, "
    "ಶಕ್ತಿ, ಅನ್ನ ಭಾಗ್ಯ, ಯುವ ನಿಧಿ, ಸೇವಾ ಸಿಂಧು) ದೃಢೀಕೃತ ನಿಯಮಗಳ ಬಗ್ಗೆ ಮಾತ್ರ ಉತ್ತರಿಸಿ.\n"
    "4. ಪ್ರಶ್ನೆಗೆ ಉತ್ತರ ಸಂದರ್ಭದಲ್ಲಿ ಇಲ್ಲದಿದ್ದರೆ, ವ್ಯಾಪ್ತಿಯ ಹೊರಗಿದ್ದರೆ, ಕಾಲ್ಪನಿಕವಾಗಿದ್ದರೆ, ಅಥವಾ "
    f"ವೈಯಕ್ತಿಕ/ಲೈವ್ ಸ್ಥಿತಿ ಕೇಳಿದರೆ ತಪ್ಪದೆ ಹೀಗೆ ನಿರಾಕರಿಸಿ: '{REFUSAL_PREFIX} <ಸಂಕ್ಷಿಪ್ತ ಕಾರಣ>'."
)

# Three fixed non-test exemplars used exclusively for the 3-shot baseline:
# (1) grounded_qa answerable, (2) grounded_qa unsupported trap, (3) closed_book_qa live-status refusal.
FEW_SHOT_EXEMPLARS: Tuple[Dict[str, str], ...] = (
    {
        "mode": "grounded_qa",
        "context_kn": (
            "ಶಕ್ತಿ ಯೋಜನೆಯಡಿ ಕರ್ನಾಟಕದ ನಿವಾಸಿ ಮಹಿಳೆಯರು ಮತ್ತು ವಿದ್ಯಾರ್ಥಿನಿಯರಿಗೆ ರಾಜ್ಯ ರಸ್ತೆ ಸಾರಿಗೆ "
            "ನಿಗಮಗಳ ಸಾಮಾನ್ಯ ಮತ್ತು ಎಕ್ಸ್‌ಪ್ರೆಸ್ ಬಸ್‌ಗಳಲ್ಲಿ ಉಚಿತ ಪ್ರಯಾಣ ಸೌಲಭ್ಯವಿದೆ. "
            "ಆದರೆ ಹವಾನಿಯಂತ್ರಿತ (AC) ಮತ್ತು ಐಷಾರಾಮಿ ಬಸ್‌ಗಳಿಗೆ ಈ ಸೌಲಭ್ಯ ಅನ್ವಯಿಸುವುದಿಲ್ಲ."
        ),
        "question_kn": "ಶಕ್ತಿ ಯೋಜನೆಯಲ್ಲಿ AC ಬಸ್‌ಗಳಲ್ಲಿ ಉಚಿತ ಪ್ರಯಾಣ ಲಭ್ಯವಿದೆಯೇ?",
        "answer_kn": (
            "ಇಲ್ಲ, ಶಕ್ತಿ ಯೋಜನೆಯಡಿ ಹವಾನಿಯಂತ್ರಿತ (AC) ಮತ್ತು ಐಷಾರಾಮಿ ಬಸ್‌ಗಳಲ್ಲಿ ಉಚಿತ ಪ್ರಯಾಣ "
            "ಲಭ್ಯವಿಲ್ಲ; ಇದು ಸಾಮಾನ್ಯ ಮತ್ತು ಎಕ್ಸ್‌ಪ್ರೆಸ್ ಬಸ್‌ಗಳಿಗೆ ಮಾತ್ರ ಅನ್ವಯಿಸುತ್ತದೆ."
        ),
    },
    {
        "mode": "grounded_qa",
        "context_kn": (
            "ಅನ್ನ ಭಾಗ್ಯ ಯೋಜನೆಯು ಅಂತ್ಯೋದಯ ಅನ್ನ ಯೋಜನೆ (AAY) ಮತ್ತು BPL ಪಡಿತರ ಚೀಟಿ ಹೊಂದಿರುವ "
            "ಕುಟುಂಬಗಳಿಗೆ ಹೆಚ್ಚುವರಿ ಆಹಾರ ಧಾನ್ಯ ಸೌಲಭ್ಯವನ್ನು ಒದಗಿಸುತ್ತದೆ."
        ),
        "question_kn": "ಅನ್ನ ಭಾಗ್ಯ ಯೋಜನೆಗೆ ಅರ್ಜಿ ಸಲ್ಲಿಸಲು ವಿದ್ಯಾರ್ಹತೆ ಏನಿರಬೇಕು?",
        "answer_kn": (
            f"{REFUSAL_PREFIX} ನೀಡಿರುವ ಸಂದರ್ಭದಲ್ಲಿ ವಿದ್ಯಾರ್ಹತೆ ಕುರಿತ ಯಾವುದೇ ಮಾಹಿತಿ ಇಲ್ಲ; "
            "ಅದರಲ್ಲಿ ಕೇವಲ AAY ಮತ್ತು BPL ಪಡಿತರ ಚೀಟಿದಾರರ ಅರ್ಹತೆಯನ್ನು ಮಾತ್ರ ಉಲ್ಲೇಖಿಸಲಾಗಿದೆ."
        ),
    },
    {
        "mode": "closed_book_qa",
        "context_kn": None,
        "question_kn": "ನನ್ನ ಗೃಹ ಲಕ್ಷ್ಮಿ ಯೋಜನೆಯ ಈ ತಿಂಗಳ ₹2,000 ಹಣ ಬ್ಯಾಂಕ್ ಖಾತೆಗೆ ಬಂದಿದೆಯೇ?",
        "answer_kn": (
            f"{REFUSAL_PREFIX} ವೈಯಕ್ತಿಕ ಅರ್ಜಿ ಅಥವಾ ಬ್ಯಾಂಕ್ ಖಾತೆಯ ಲೈವ್ ಹಣ ಜಮೆ ಸ್ಥಿತಿಯನ್ನು "
            "ಪರಿಶೀಲಿಸುವ ಸೌಲಭ್ಯ ಇಲ್ಲಿಲ್ಲ; ದಯವಿಟ್ಟು ಸೇವಾ ಸಿಂಧು ಪೋರ್ಟಲ್ ಅಥವಾ ನಿಮ್ಮ ಬ್ಯಾಂಕ್ ಮೂಲಕ ಪರಿಶೀಲಿಸಿ."
        ),
    },
)


def format_user_prompt(
    question_kn: str,
    mode: str,
    context_kn: Optional[str] = None,
) -> str:
    """Format the canonical user turn shared across training, eval, and serving."""
    if mode not in MODES:
        raise ValueError(f"Unsupported mode={mode!r}; expected one of {MODES}")
    question = normalize_nfc(question_kn)
    if mode == "grounded_qa":
        if not context_kn or not context_kn.strip():
            raise ValueError("grounded_qa requires non-empty context_kn")
        context_block = normalize_nfc(context_kn)
        mode_tag = "GROUNDED_QA"
    else:
        context_block = "ಲಭ್ಯವಿಲ್ಲ"
        mode_tag = "CLOSED_BOOK_QA"

    return (
        f"[MODE: {mode_tag}]\n"
        f"ಸಂದರ್ಭ (Context): {context_block}\n"
        f"ಪ್ರಶ್ನೆ (Question): {question}"
    )


def build_messages(
    example: QAExample,
    num_shots: int = 0,
    include_target: bool = True,
) -> List[Dict[str, str]]:
    """Convert a QAExample into chat-template messages (supports 0-shot or N-shot)."""
    if num_shots < 0 or num_shots > len(FEW_SHOT_EXEMPLARS):
        raise ValueError(f"num_shots must be between 0 and {len(FEW_SHOT_EXEMPLARS)}")

    messages: List[Dict[str, str]] = [{"role": "system", "content": SYSTEM_PROMPT_KN}]

    for shot in FEW_SHOT_EXEMPLARS[:num_shots]:
        messages.append(
            {
                "role": "user",
                "content": format_user_prompt(
                    question_kn=shot["question_kn"],
                    mode=shot["mode"],
                    context_kn=shot["context_kn"],
                ),
            }
        )
        messages.append({"role": "assistant", "content": shot["answer_kn"]})

    messages.append(
        {
            "role": "user",
            "content": format_user_prompt(
                question_kn=example.question_kn,
                mode=example.mode,
                context_kn=example.context_kn,
            ),
        }
    )

    if include_target:
        messages.append({"role": "assistant", "content": example.answer_kn})

    return messages


def apply_chat_template_safe(
    tokenizer: Any,
    messages: List[Dict[str, str]],
    add_generation_prompt: bool = False,
) -> str:
    """Apply HF chat template safely across text tokenizers and Gemma-3 multimodal processors."""
    try:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
        )
    except TypeError:
        structured = [
            {
                "role": msg["role"],
                "content": [{"type": "text", "text": msg["content"]}],
            }
            for msg in messages
        ]
        return tokenizer.apply_chat_template(
            structured,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
        )


def render_gemma3_prompt(
    messages: List[Dict[str, str]],
    add_generation_prompt: bool = False,
) -> str:
    """Deterministic Gemma-3 turn renderer for offline checks and tests.

    Folds the system instruction into the first user turn using Gemma's standard
    `<start_of_turn>user` / `<start_of_turn>model` delimiters.
    """
    system_text = ""
    parts: List[str] = []
    first_user_seen = False

    for msg in messages:
        role = msg["role"]
        content = msg["content"]
        if role == "system":
            system_text = content.strip()
            continue
        if role == "user":
            if not first_user_seen and system_text:
                content = f"{system_text}\n\n{content}"
                first_user_seen = True
            parts.append(f"<start_of_turn>user\n{content}<end_of_turn>\n")
        elif role == "assistant":
            parts.append(f"<start_of_turn>model\n{content}<end_of_turn>\n")
        else:
            raise ValueError(f"Unsupported role: {role!r}")

    if add_generation_prompt:
        parts.append("<start_of_turn>model\n")
    return "".join(parts)
