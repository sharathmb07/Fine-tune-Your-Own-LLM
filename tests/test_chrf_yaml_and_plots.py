"""Integration tests for sacrebleu chrF++, YAML configs, offline evaluate.py, and matplotlib plots."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
import unicodedata
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from _common import load_yaml
from error_analysis import build_comparison_table
from evaluate import main as evaluate_main
from kannada_qa.metrics import compute_chrfpp, evaluate_predictions
from kannada_qa.schema import load_jsonl
from plot_results import plot_comparison, plot_refusal_breakdown, plot_tokenizer_fertility


class TestChrfYamlAndPlots(unittest.TestCase):
    def setUp(self) -> None:
        self.samples = load_jsonl(REPO_ROOT / "data" / "splits" / "sample_dev_preview.jsonl")

    def test_chrfpp_exact_and_nfc_invariant(self) -> None:
        ref = ["ಗೃಹ ಜ್ಯೋತಿ ಯೋಜನೆಯಡಿ ತಿಂಗಳಿಗೆ ಗರಿಷ್ಠ 200 ಯೂನಿಟ್ ಉಚಿತ ವಿದ್ಯುತ್ ಸಿಗುತ್ತದೆ."]
        nfd_pred = [unicodedata.normalize("NFD", ref[0])]
        score = compute_chrfpp(nfd_pred, ref)
        self.assertAlmostEqual(score, 100.0, places=2)

        partial = ["ಗೃಹ ಜ್ಯೋತಿ ಯೋಜನೆಯಡಿ ಉಚಿತ ವಿದ್ಯುತ್ ಸಿಗುತ್ತದೆ."]
        partial_score = compute_chrfpp(partial, ref)
        self.assertGreater(partial_score, 40.0)
        self.assertLess(partial_score, 100.0)

    def test_all_yaml_configs_load_cleanly(self) -> None:
        base_cfg = load_yaml(REPO_ROOT / "configs" / "base_eval.yaml")
        self.assertFalse(base_cfg["do_sample"])

        for name in ("run_a_r8.yaml", "run_b_r16.yaml", "run_c_calibrated.yaml"):
            cfg = load_yaml(REPO_ROOT / "configs" / name)
            self.assertIn("lora", cfg)
            self.assertIn("training", cfg)
            self.assertFalse(cfg["lora"]["finetune_vision_layers"])
            self.assertTrue(cfg["lora"]["finetune_language_layers"])

    def test_offline_evaluate_and_plot_generation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            preds_file = tmp_dir / "sample_preds.jsonl"
            rows = [
                {"id": ex.id, "prediction_kn": ex.answer_kn, "latency_ms": 120.0}
                for ex in self.samples
            ]
            preds_file.write_text(
                "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
                encoding="utf-8",
            )

            out_dir = tmp_dir / "results"
            rc = evaluate_main(
                [
                    "--split-file",
                    str(REPO_ROOT / "data" / "splits" / "sample_dev_preview.jsonl"),
                    "--run-tag",
                    "dry_run_gold",
                    "--from-preds",
                    str(preds_file),
                    "--output-dir",
                    str(out_dir),
                ]
            )
            self.assertEqual(rc, 0)

            metrics_json = out_dir / "metrics" / "dry_run_gold.json"
            summary = json.loads(metrics_json.read_text(encoding="utf-8"))
            self.assertAlmostEqual(summary["answerable_chrfpp"], 100.0, places=2)
            self.assertEqual(summary["refusal"]["refusal_f1"], 1.0)

            # Build comparison summary & tokenizer mock JSON and generate all PNG plots
            comp_json = tmp_dir / "comparison.json"
            comp_json.write_text(
                json.dumps({"runs": build_comparison_table([metrics_json])}),
                encoding="utf-8",
            )
            tok_json = tmp_dir / "tok.json"
            tok_json.write_text(
                json.dumps(
                    {
                        "models": [
                            {"model_id": "google/gemma-3-4b-it", "tokens_per_word": 1.85},
                            {"model_id": "google/gemma-2-2b-it", "tokens_per_word": 2.40},
                        ]
                    }
                ),
                encoding="utf-8",
            )

            p1 = tmp_dir / "tok.png"
            p2 = tmp_dir / "comp.png"
            p3 = tmp_dir / "ref.png"
            plot_tokenizer_fertility(tok_json, p1)
            plot_comparison(comp_json, p2)
            plot_refusal_breakdown(metrics_json, p3)
            for img in (p1, p2, p3):
                self.assertTrue(img.exists())
                self.assertTrue(img.read_bytes().startswith(b"\x89PNG"))


if __name__ == "__main__":
    unittest.main()
