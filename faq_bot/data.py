import json
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class FaqItem:
    id: str
    question: str
    answer: str
    alt_questions: list[str] = field(default_factory=list)

    def questions(self) -> list[str]:
        return [self.question, *self.alt_questions]


@dataclass
class Persona:
    name: str
    role: str
    style_rules: list[str]
    fallback_answer: str
    examples: list[dict] = field(default_factory=list)  # [{"user": ..., "reply": ...}]


def load_faq(path: Path) -> list[FaqItem]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    items, seen = [], set()
    for n, entry in enumerate(raw, start=1):
        for key in ("id", "question", "answer"):
            if not str(entry.get(key, "")).strip():
                raise ValueError(f"{path.name}: entry #{n} is missing '{key}'")
        if entry["id"] in seen:
            raise ValueError(f"{path.name}: duplicate id '{entry['id']}'")
        seen.add(entry["id"])
        items.append(FaqItem(
            id=entry["id"],
            question=entry["question"].strip(),
            answer=entry["answer"].strip(),
            alt_questions=[q.strip() for q in entry.get("alt_questions", []) if q.strip()],
        ))
    if not items:
        raise ValueError(f"{path.name}: no FAQ entries")
    return items


def load_persona(path: Path) -> Persona:
    raw = json.loads(path.read_text(encoding="utf-8"))
    for key in ("name", "role", "fallback_answer"):
        if not str(raw.get(key, "")).strip():
            raise ValueError(f"{path.name}: missing '{key}'")
    return Persona(
        name=raw["name"],
        role=raw["role"],
        style_rules=raw.get("style_rules", []),
        fallback_answer=raw["fallback_answer"],
        examples=raw.get("examples", []),
    )


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if line.strip():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise ValueError(f"{path.name}: line {n} is not valid JSON ({e})") from e
    return rows
