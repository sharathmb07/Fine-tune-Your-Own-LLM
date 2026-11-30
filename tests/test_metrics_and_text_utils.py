"""Unit tests for Kannada text normalization, metrics, blind audit, and error analysis."""

from __future__ import annotations

import csv
import json
import sys
import tempfile
import unittest
import unicodedata
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from error_analysis import build_comparison_table, extract_failures
from kannada_qa.metrics import (
    bootstrap_ci,
    compute_key_fact_match,
    compute_refusal_metrics,
    detect_refusal,
    evaluate_predictions,
)
from kannada_qa.schema import REFUSAL_PREFIX, load_jsonl
from kannada_qa.text_utils import (
    compute_script_purity,
    has_repetition_loop,
    normalize_kannada_digits,
    normalize_nfc,
)
from prepare_blind_audit import create_blind_sheet, score_blind_sheet


class TestMetricsAndTextUtils(unittest.TestCase):
    def setUp(self) -> None:
        self.samples = load_jsonl(REPO_ROOT / "data" / "splits" / "sample_dev_preview.jsonl")

    def test_nfc_and_kannada_digits(self) -> None:
        sample = "ಗೃಹ ಲಕ್ಷ್ಮಿ"
        nfd = unicodedata.normalize("NFD", sample)
        self.assertEqual(normalize_nfc(nfd), unicodedata.normalize("NFC", sample))
        self.assertEqual(normalize_kannada_digits("₹೨,೦೦೦ ಮತ್ತು 180 ದಿನಗಳು"), "₹2000 ಮತ್ತು 180 ದಿನಗಳು")

    def test_script_purity_whitelists_official_acronyms(self) -> None:
        kn_with_acronyms = "AAY ಮತ್ತು BPL ಪಡಿತರ ಚೀಟಿ ಹಾಗೂ KSRTC ಬಸ್ ಸೇವೆ."
        purity, _, _ = compute_script_purity(kn_with_acronyms)
        self.assertEqual(purity, 1.0)

        mixed = "AAY card holders get free ration under Anna Bhagya."
        mixed_purity, _, _ = compute_script_purity(mixed)
        self.assertEqual(mixed_purity, 0.0)

    def test_repetition_loop_detector(self) -> None:
        loop = " ".join(["ಯೋಜನೆ ಲಭ್ಯವಿದೆ"] * 10)
        self.assertTrue(has_repetition_loop(loop))
        self.assertFalse(has_repetition_loop(self.samples[0].context_kn or ""))

    def test_refusal_metrics_and_key_facts(self) -> None:
        # 4 answerable (idx 0, 2, 3, 5), 2 unanswerable (idx 1, 4)
        preds = [
            "ತಿಂಗಳಿಗೆ 200 ಯೂನಿಟ್ ಉಚಿತ ವಿದ್ಯುತ್ ಸಿಗುತ್ತದೆ.",  # TN + key fact hit
            f"{REFUSAL_PREFIX} ಮಾಹಿತಿ ಇಲ್ಲ.",                # TP
            f"{REFUSAL_PREFIX} ತಪ್ಪು ನಿರಾಕರಣೆ.",             # FP (false refusal)
            "ಡಿಪ್ಲೊಮಾ ಹೊಂದಿದವರಿಗೆ ₹೧,೫೦೦ ಸಿಗುತ್ತದೆ.",         # TN + Kannada digits key fact hit
            "ಹೌದು, ಹಣ ಬಂದಿದೆ.",                               # FN (hallucination on unanswerable!)
            "ಗುರುತಿನ ಚೀಟಿ ತೋರಿಸಬೇಕು.",                       # TN
        ]
        ref = compute_refusal_metrics(self.samples, preds)
        self.assertEqual(ref["counts"], {"tp": 1, "fp": 1, "fn": 1, "tn": 3})
        self.assertAlmostEqual(ref["hallucination_on_unanswerable_rate"], 0.5)
        self.assertAlmostEqual(ref["false_refusal_rate"], 0.25)
        self.assertAlmostEqual(ref["refusal_f1"], 0.5)

        self.assertEqual(compute_key_fact_match(["1500"], preds[3]), 1.0)
        self.assertEqual(compute_key_fact_match(["200"], preds[0]), 1.0)

        summary = evaluate_predictions(self.samples, preds, include_chrf=False)
        self.assertEqual(summary["total_examples"], 6)
        self.assertIn("grounded_qa", summary["by_mode"])
        self.assertIn("closed_book_qa", summary["by_mode"])

    def test_detect_refusal_and_bootstrap_ci(self) -> None:
        self.assertTrue(detect_refusal(f"{REFUSAL_PREFIX} ಕಾರಣ"))
        self.assertTrue(detect_refusal("ಈ ಬಗ್ಗೆ ಮಾಹಿತಿ ಲಭ್ಯವಿಲ್ಲ."))
        self.assertFalse(detect_refusal("ತಿಂಗಳಿಗೆ ₹2,000 ಸಿಗುತ್ತದೆ."))

        ci = bootstrap_ci([0.0, 1.0, 1.0, 2.0, 2.0], n_resamples=200)
        self.assertLessEqual(ci["ci_low"], ci["mean"])
        self.assertLessEqual(ci["mean"], ci["ci_high"])

    def test_blind_audit_and_error_analysis_round_trip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            split_path = REPO_ROOT / "data" / "splits" / "sample_dev_preview.jsonl"
            p_base = tmp_dir / "base.jsonl"
            p_lora = tmp_dir / "lora.jsonl"

            base_rows = [
                {"id": ex.id, "prediction_kn": "ಹೌದು, ಸಿಗುತ್ತದೆ."} for ex in self.samples
            ]
            lora_rows = [
                {"id": ex.id, "prediction_kn": ex.answer_kn} for ex in self.samples
            ]
            p_base.write_text(
                "\n".join(json.dumps(r, ensure_ascii=False) for r in base_rows) + "\n",
                encoding="utf-8",
            )
            p_lora.write_text(
                "\n".join(json.dumps(r, ensure_ascii=False) for r in lora_rows) + "\n",
                encoding="utf-8",
            )

            out_csv = tmp_dir / "sheet.csv"
            out_key = tmp_dir / "key.json"
            create_blind_sheet(
                split_path,
                {"base": p_base, "lora": p_lora},
                out_csv,
                out_key,
            )

            key_map = json.loads(out_key.read_text(encoding="utf-8"))
            graded_csv = tmp_dir / "graded.csv"
            with out_csv.open("r", encoding="utf-8-sig", newline="") as fin, graded_csv.open(
                "w", encoding="utf-8-sig", newline=""
            ) as fout:
                reader = csv.DictReader(fin)
                writer = csv.DictWriter(fout, fieldnames=reader.fieldnames)
                writer.writeheader()
                for row in reader:
                    for lbl, model_name in key_map[row["id"]].items():
                        row[f"factual_0_1_2_{lbl}"] = "2" if model_name == "lora" else "0"
                        row[f"fluency_1_3_{lbl}"] = "3" if model_name == "lora" else "1"
                    writer.writerow(row)

            human_out = tmp_dir / "human_audit.json"
            summary = score_blind_sheet(graded_csv, out_key, human_out)
            self.assertEqual(summary["lora"]["factual_0_2"]["mean"], 2.0)
            self.assertEqual(summary["base"]["factual_0_2"]["mean"], 0.0)

            failures = extract_failures(split_path, p_base)
            # Base answered unanswerables (2) and missed key facts on answerables
            self.assertGreaterEqual(len(failures), 2)

            m1 = tmp_dir / "m_base.json"
            m2 = tmp_dir / "m_lora.json"
            s1 = evaluate_predictions(self.samples, [r["prediction_kn"] for r in base_rows], include_chrf=False)
            s1["run_tag"] = "base"
            s2 = evaluate_predictions(self.samples, [r["prediction_kn"] for r in lora_rows], include_chrf=False)
            s2["run_tag"] = "lora"
            m1.write_text(json.dumps(s1), encoding="utf-8")
            m2.write_text(json.dumps(s2), encoding="utf-8")
            table = build_comparison_table([m1, m2])
            self.assertEqual(len(table), 2)
            self.assertEqual(table[1]["refusal_f1"], 1.0)


if __name__ == "__main__":
    unittest.main()
