"""Dataset schema, canonical constants, and JSONL I/O utilities."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from kannada_qa.text_utils import normalize_nfc

SPLITS: Tuple[str, ...] = ("train", "val", "test")
MODES: Tuple[str, ...] = ("grounded_qa", "closed_book_qa")
SCHEMES: Tuple[str, ...] = (
    "gruha_jyothi",
    "gruha_lakshmi",
    "shakti",
    "anna_bhagya",
    "yuva_nidhi",
    "seva_sindhu",
    "out_of_scope",
)
CATEGORIES: Tuple[str, ...] = (
    "eligibility",
    "benefit_amount",
    "documents",
    "application_process",
    "exclusions",
    "refusal",
)
REFUSAL_TYPES: Tuple[str, ...] = (
    "unsupported_in_context",
    "out_of_domain",
    "dynamic_or_personal",
    "false_premise",
)

REFUSAL_PREFIX = "ಕ್ಷಮಿಸಿ, ಈ ಪ್ರಶ್ನೆಗೆ ನಿಖರ ಉತ್ತರ ನೀಡಲು ಸಾಧ್ಯವಿಲ್ಲ:"

DATE_PATTERN = re.compile(r"^\d{4}-\d{2}-\d{2}$")


@dataclass
class QAExample:
    """Single canonical record in the Kannada Q&A dataset."""

    id: str
    split: str
    mode: str
    scheme: str
    category: str
    is_answerable: bool
    refusal_type: Optional[str]
    context_kn: Optional[str]
    question_kn: str
    answer_kn: str
    key_facts: List[str] = field(default_factory=list)
    passage_group_id: Optional[str] = None
    source_url: str = ""
    source_date: str = ""
    verified_by: str = ""

    def __post_init__(self) -> None:
        self.id = self.id.strip()
        self.question_kn = normalize_nfc(self.question_kn)
        self.answer_kn = normalize_nfc(self.answer_kn)
        if self.context_kn is not None:
            cleaned = normalize_nfc(self.context_kn)
            self.context_kn = cleaned if cleaned else None
        self.key_facts = [normalize_nfc(str(item)) for item in self.key_facts]

    def validate(self) -> List[str]:
        """Return a list of schema validation errors (empty if valid)."""
        errors: List[str] = []
        if not self.id:
            errors.append("id must be non-empty")
        if self.split not in SPLITS:
            errors.append(f"invalid split={self.split!r}; expected one of {SPLITS}")
        if self.mode not in MODES:
            errors.append(f"invalid mode={self.mode!r}; expected one of {MODES}")
        if self.scheme not in SCHEMES:
            errors.append(f"invalid scheme={self.scheme!r}; expected one of {SCHEMES}")
        if self.category not in CATEGORIES:
            errors.append(f"invalid category={self.category!r}; expected one of {CATEGORIES}")
        if not isinstance(self.is_answerable, bool):
            errors.append("is_answerable must be a boolean")
        if not self.question_kn:
            errors.append("question_kn must be non-empty")
        if not self.answer_kn:
            errors.append("answer_kn must be non-empty")

        if self.mode == "grounded_qa":
            if not self.context_kn:
                errors.append("grounded_qa requires non-empty context_kn")
            if not self.passage_group_id:
                errors.append("grounded_qa requires passage_group_id for group splitting")
        elif self.mode == "closed_book_qa" and self.context_kn is not None:
            errors.append("closed_book_qa must have context_kn=null")

        if self.is_answerable:
            if self.refusal_type is not None:
                errors.append("answerable example must have refusal_type=null")
            if self.category == "refusal":
                errors.append("answerable example cannot have category='refusal'")
            if self.answer_kn.startswith(REFUSAL_PREFIX):
                errors.append("answerable example cannot begin with REFUSAL_PREFIX")
        else:
            if self.refusal_type not in REFUSAL_TYPES:
                errors.append(
                    f"unanswerable example needs refusal_type in {REFUSAL_TYPES}; got {self.refusal_type!r}"
                )
            if self.category != "refusal":
                errors.append("unanswerable example must have category='refusal'")
            if not self.answer_kn.startswith(REFUSAL_PREFIX):
                errors.append(f"unanswerable example must start with {REFUSAL_PREFIX!r}")

        if self.source_date and not DATE_PATTERN.match(self.source_date):
            errors.append(f"source_date must be YYYY-MM-DD; got {self.source_date!r}")
        if not self.verified_by:
            errors.append("verified_by must be non-empty")
        return errors

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "QAExample":
        """Construct a QAExample from a parsed JSON object."""
        required_keys = {
            "id",
            "split",
            "mode",
            "scheme",
            "category",
            "is_answerable",
            "refusal_type",
            "context_kn",
            "question_kn",
            "answer_kn",
        }
        missing = sorted(required_keys - set(raw.keys()))
        if missing:
            raise ValueError(f"Missing required fields: {missing}")
        return cls(
            id=str(raw["id"]),
            split=str(raw["split"]),
            mode=str(raw["mode"]),
            scheme=str(raw["scheme"]),
            category=str(raw["category"]),
            is_answerable=raw["is_answerable"],
            refusal_type=raw.get("refusal_type"),
            context_kn=raw.get("context_kn"),
            question_kn=str(raw["question_kn"]),
            answer_kn=str(raw["answer_kn"]),
            key_facts=list(raw.get("key_facts") or []),
            passage_group_id=raw.get("passage_group_id"),
            source_url=str(raw.get("source_url") or ""),
            source_date=str(raw.get("source_date") or ""),
            verified_by=str(raw.get("verified_by") or ""),
        )

    def to_dict(self) -> Dict[str, Any]:
        """Serialize record as a JSON-compatible dictionary."""
        return asdict(self)


def load_jsonl(path: Path) -> List[QAExample]:
    """Load and parse QAExample records from a UTF-8 JSONL file."""
    records: List[QAExample] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                raw = json.loads(stripped)
                records.append(QAExample.from_dict(raw))
            except (json.JSONDecodeError, ValueError) as exc:
                raise ValueError(f"{path}:{line_no}: {exc}") from exc
    return records


def save_jsonl(path: Path, records: List[QAExample]) -> None:
    """Write QAExample records to a UTF-8 JSONL file."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as handle:
        for rec in records:
            handle.write(json.dumps(rec.to_dict(), ensure_ascii=False) + "\n")
