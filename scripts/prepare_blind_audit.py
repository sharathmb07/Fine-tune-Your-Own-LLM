"""Create and unblind randomized human grading sheets for factual & fluency evaluation."""

from __future__ import annotations

import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from _common import ensure_src_on_path, load_json, save_json

ensure_src_on_path()

from kannada_qa.metrics import bootstrap_ci
from kannada_qa.schema import load_jsonl


def _read_preds_map(path: Path) -> Dict[str, str]:
    preds: Dict[str, str] = {}
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                preds[row["id"]] = row["prediction_kn"]
    return preds


def create_blind_sheet(
    split_file: Path,
    labeled_preds: Dict[str, Path],
    output_csv: Path,
    output_key: Path,
    seed: int = 3407,
) -> None:
    """Shuffle model predictions anonymously into Candidate A/B/C columns for unbiased grading."""
    examples = load_jsonl(split_file)
    model_names = sorted(labeled_preds.keys())
    preds_by_model = {name: _read_preds_map(path) for name, path in labeled_preds.items()}

    rng = random.Random(seed)
    labels = [chr(ord("A") + idx) for idx in range(len(model_names))]
    key_map: Dict[str, Dict[str, str]] = {}

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "id",
        "mode",
        "scheme",
        "is_answerable",
        "refusal_type",
        "context_kn",
        "question_kn",
        "gold_answer_kn",
    ]
    for lbl in labels:
        fieldnames.extend([f"pred_{lbl}", f"factual_0_1_2_{lbl}", f"fluency_1_3_{lbl}"])
    fieldnames.append("notes")

    with output_csv.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for ex in examples:
            shuffled = list(model_names)
            rng.shuffle(shuffled)
            row_key = {lbl: model for lbl, model in zip(labels, shuffled)}
            key_map[ex.id] = row_key

            row = {
                "id": ex.id,
                "mode": ex.mode,
                "scheme": ex.scheme,
                "is_answerable": ex.is_answerable,
                "refusal_type": ex.refusal_type or "",
                "context_kn": ex.context_kn or "",
                "question_kn": ex.question_kn,
                "gold_answer_kn": ex.answer_kn,
                "notes": "",
            }
            for lbl, model in row_key.items():
                row[f"pred_{lbl}"] = preds_by_model[model].get(ex.id, "")
                row[f"factual_0_1_2_{lbl}"] = ""
                row[f"fluency_1_3_{lbl}"] = ""
            writer.writerow(row)

    save_json(output_key, key_map)


def score_blind_sheet(graded_csv: Path, key_json: Path, output_json: Path) -> Dict[str, Dict]:
    """Aggregate completed human 0/1/2 factual and 1-3 fluency ratings back to model names."""
    key_map: Dict[str, Dict[str, str]] = load_json(key_json)
    factual_scores: Dict[str, List[float]] = defaultdict(list)
    fluency_scores: Dict[str, List[float]] = defaultdict(list)

    with graded_csv.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            rec_id = row["id"]
            if rec_id not in key_map:
                raise KeyError(f"Missing id={rec_id!r} in blind audit key {key_json}")
            for lbl, model in key_map[rec_id].items():
                f_raw = (row.get(f"factual_0_1_2_{lbl}") or "").strip()
                fl_raw = (row.get(f"fluency_1_3_{lbl}") or "").strip()
                if not f_raw or not fl_raw:
                    raise ValueError(f"Incomplete grade for {rec_id} candidate {lbl}")
                f_val = float(f_raw)
                fl_val = float(fl_raw)
                if f_val not in (0.0, 1.0, 2.0):
                    raise ValueError(f"Invalid factual score {f_val} (must be 0, 1, or 2)")
                if fl_val not in (1.0, 2.0, 3.0):
                    raise ValueError(f"Invalid fluency score {fl_val} (must be 1, 2, or 3)")
                factual_scores[model].append(f_val)
                fluency_scores[model].append(fl_val)

    summary = {
        model: {
            "count": len(factual_scores[model]),
            "factual_0_2": bootstrap_ci(factual_scores[model]),
            "fluency_1_3": bootstrap_ci(fluency_scores[model]),
        }
        for model in sorted(factual_scores.keys())
    }
    save_json(output_json, summary)
    return summary


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare or unblind human audit CSVs.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_create = sub.add_parser("create", help="Create blinded grading CSV.")
    p_create.add_argument("--split-file", type=Path, required=True)
    p_create.add_argument(
        "--preds",
        nargs="+",
        required=True,
        help="Pairs formatted as model_tag=path/to/preds.jsonl",
    )
    p_create.add_argument("--out-csv", type=Path, default=Path("results/audit/blind_audit_sheet.csv"))
    p_create.add_argument("--out-key", type=Path, default=Path("results/audit/blind_audit_key.json"))
    p_create.add_argument("--seed", type=int, default=3407)

    p_score = sub.add_parser("score", help="Unblind and summarize completed grading CSV.")
    p_score.add_argument("--graded-csv", type=Path, required=True)
    p_score.add_argument("--key-json", type=Path, required=True)
    p_score.add_argument("--out-json", type=Path, default=Path("results/metrics/human_audit.json"))

    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if args.cmd == "create":
        labeled = {}
        for item in args.preds:
            if "=" not in item:
                raise ValueError(f"Expected model_tag=path format, got {item!r}")
            tag, path = item.split("=", 1)
            labeled[tag] = Path(path)
        create_blind_sheet(args.split_file, labeled, args.out_csv, args.out_key, seed=args.seed)
        print(f"Created blind audit CSV: {args.out_csv}")
    else:
        summary = score_blind_sheet(args.graded_csv, args.key_json, args.out_json)
        for model, vals in summary.items():
            print(
                f"{model}: factual={vals['factual_0_2']['mean']:.3f} | "
                f"fluency={vals['fluency_1_3']['mean']:.3f}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
