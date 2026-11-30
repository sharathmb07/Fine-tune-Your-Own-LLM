"""Unit tests for dataset schema invariants and validation gates."""

from __future__ import annotations

import dataclasses
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from kannada_qa.schema import REFUSAL_PREFIX, QAExample, load_jsonl
from validate_dataset import validate_records


class TestSchemaAndValidation(unittest.TestCase):
    def setUp(self) -> None:
        self.sample_path = REPO_ROOT / "data" / "splits" / "sample_dev_preview.jsonl"
        self.samples = load_jsonl(self.sample_path)

    def test_sample_dev_preview_passes_all_gates(self) -> None:
        report = validate_records(self.samples)
        self.assertTrue(report.passed, msg=f"Unexpected errors: {report.errors}")
        self.assertEqual(report.total_records, 6)
        self.assertEqual(report.split_counts, {"train": 2, "val": 2, "test": 2})

    def test_schema_rejects_missing_context_or_bad_refusal_prefix(self) -> None:
        grounded_ans = self.samples[0]
        bad_missing_ctx = dataclasses.replace(grounded_ans, context_kn=None)
        self.assertTrue(any("context_kn" in err for err in bad_missing_ctx.validate()))

        bad_answer_with_refusal = dataclasses.replace(
            grounded_ans,
            answer_kn=f"{REFUSAL_PREFIX} ತಪ್ಪು ನಿರಾಕರಣೆ",
        )
        self.assertTrue(any("REFUSAL_PREFIX" in err for err in bad_answer_with_refusal.validate()))

        unans = self.samples[1]
        bad_unans_no_prefix = dataclasses.replace(unans, answer_kn="ಮಾಹಿತಿ ಇಲ್ಲ.")
        self.assertTrue(any("must start with" in err for err in bad_unans_no_prefix.validate()))

    def test_cross_split_passage_and_question_leakage_detected(self) -> None:
        train_rec = self.samples[0]
        leaked_test = dataclasses.replace(
            self.samples[5],
            id="leaked_001",
            passage_group_id=train_rec.passage_group_id,
            question_kn=train_rec.question_kn,
        )
        report = validate_records([train_rec, leaked_test])
        self.assertFalse(report.passed)
        joined = "\n".join(report.errors)
        self.assertIn("passage_group_id leakage", joined)
        self.assertIn("Near-duplicate question", joined)

    def test_key_fact_missing_from_context_fails_gate(self) -> None:
        grounded_ans = self.samples[0]
        bad_fact = dataclasses.replace(grounded_ans, key_facts=["9999"])
        report = validate_records([bad_fact])
        self.assertFalse(report.passed)
        self.assertTrue(any("key_fact number" in err for err in report.errors))

    def test_low_script_purity_fails_gate(self) -> None:
        grounded_ans = self.samples[0]
        english_q = dataclasses.replace(
            grounded_ans,
            question_kn="How many free units are covered under Gruha Jyothi?",
        )
        report = validate_records([english_q])
        self.assertFalse(report.passed)
        self.assertTrue(any("script purity" in err for err in report.errors))


if __name__ == "__main__":
    unittest.main()
