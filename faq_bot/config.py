import json
from dataclasses import dataclass, fields
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


@dataclass
class Config:
    ollama_url: str = "http://localhost:11434"
    chat_model: str = "gemma3:12b"
    embed_model: str = "bge-m3"
    top_k: int = 3
    # A FAQ entry only counts as a match above this similarity. The two
    # retrieval backends score on different scales, so each has its own.
    min_score_embed: float = 0.55
    min_score_ngram: float = 0.4
    temperature: float = 0.4
    history_turns: int = 4
    faq_path: str = "data/faq.json"
    persona_path: str = "data/persona.json"
    index_path: str = "index/faq_index.json"

    def path(self, value: str) -> Path:
        p = Path(value)
        return p if p.is_absolute() else ROOT / p


def load_config(path: Path | None = None) -> Config:
    path = path or ROOT / "config.json"
    if not path.exists():
        return Config()
    raw = json.loads(path.read_text(encoding="utf-8"))
    raw = {k: v for k, v in raw.items() if not k.startswith("_")}
    unknown = set(raw) - {f.name for f in fields(Config)}
    if unknown:
        raise ValueError(f"{path.name}: unknown keys {sorted(unknown)}")
    return Config(**raw)
