"""Unit tests for unified Gemma-3 prompt formatting across train, eval, and app."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from kannada_qa.prompt_builder import (
    FEW_SHOT_EXEMPLARS,
    apply_chat_template_safe,
    build_messages,
    format_user_prompt,
    render_gemma3_prompt,
)
from kannada_qa.schema import load_jsonl


class TestPromptBuilder(unittest.TestCase):
    def setUp(self) -> None:
        self.samples = load_jsonl(REPO_ROOT / "data" / "splits" / "sample_dev_preview.jsonl")

    def test_format_user_prompt_modes(self) -> None:
        grounded = format_user_prompt(
            question_kn="ಪ್ರಶ್ನೆ?",
            mode="grounded_qa",
            context_kn="ಸಂದರ್ಭ ಪಠ್ಯ",
        )
        self.assertIn("[MODE: GROUNDED_QA]", grounded)
        self.assertIn("ಸಂದರ್ಭ ಪಠ್ಯ", grounded)

        closed = format_user_prompt(question_kn="ಪ್ರಶ್ನೆ?", mode="closed_book_qa")
        self.assertIn("[MODE: CLOSED_BOOK_QA]", closed)
        self.assertIn("ಲಭ್ಯವಿಲ್ಲ", closed)

        with self.assertRaises(ValueError):
            format_user_prompt(question_kn="ಪ್ರಶ್ನೆ?", mode="grounded_qa", context_kn="")

        with self.assertRaises(ValueError):
            format_user_prompt(question_kn="ಪ್ರಶ್ನೆ?", mode="unknown_mode")

    def test_build_messages_zero_and_three_shot(self) -> None:
        ex = self.samples[0]
        zero_shot = build_messages(ex, num_shots=0, include_target=True)
        self.assertEqual([m["role"] for m in zero_shot], ["system", "user", "assistant"])

        three_shot_eval = build_messages(
            ex,
            num_shots=len(FEW_SHOT_EXEMPLARS),
            include_target=False,
        )
        # 1 system + 3*(user + assistant) + 1 final user = 8 messages
        self.assertEqual(len(three_shot_eval), 8)
        self.assertEqual(three_shot_eval[-1]["role"], "user")

    def test_render_gemma3_delimiters_match_training_masking(self) -> None:
        ex = self.samples[0]
        msgs = build_messages(ex, num_shots=0, include_target=True)
        rendered = render_gemma3_prompt(msgs, add_generation_prompt=False)
        self.assertIn("<start_of_turn>user\n", rendered)
        self.assertIn("<start_of_turn>model\n", rendered)
        self.assertIn(ex.answer_kn, rendered)

        eval_rendered = render_gemma3_prompt(
            build_messages(ex, num_shots=0, include_target=False),
            add_generation_prompt=True,
        )
        self.assertTrue(eval_rendered.endswith("<start_of_turn>model\n"))

    def test_apply_chat_template_safe_supports_multimodal_processor(self) -> None:
        class _TextTok:
            def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=False):
                return f"text:{len(msgs)}:{add_generation_prompt}"

        class _MultimodalProc:
            def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=False):
                if isinstance(msgs[0]["content"], str):
                    raise TypeError("expected list of content blocks")
                return f"proc:{msgs[0]['content'][0]['type']}:{len(msgs)}"

        msgs = build_messages(self.samples[0], num_shots=0, include_target=True)
        self.assertEqual(apply_chat_template_safe(_TextTok(), msgs, True), "text:3:True")
        self.assertEqual(apply_chat_template_safe(_MultimodalProc(), msgs, False), "proc:text:3")


if __name__ == "__main__":
    unittest.main()
