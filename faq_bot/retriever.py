"""Find the FAQ entries that best match a question.

Two backends:
- "embed": multilingual embeddings from Ollama (bge-m3). Understands meaning,
  so "কবে পাবো" can match "ডেলিভারি কত দিন". Vectors are cached on disk.
- "ngram": character n-gram TF-IDF. Needs nothing installed; used when the
  embedding model is unavailable. Matches on shared spelling only.
"""
import hashlib
import json
import math
import unicodedata
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from .config import Config
from .data import FaqItem
from .llm import Ollama, OllamaError


@dataclass
class Hit:
    item: FaqItem
    score: float
    matched: str  # which text of the FAQ entry matched best


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFC", text).casefold()
    out = []
    for ch in text:
        cat = unicodedata.category(ch)
        if cat == "Cf":  # zero-width joiners etc.
            continue
        # Keep letters, digits and combining marks (Bangla vowel signs are marks).
        out.append(" " if cat[0] in "PSZC" else ch)
    return " ".join("".join(out).split())


def char_ngrams(text: str, sizes=(2, 3)) -> list[str]:
    grams = []
    for word in normalize(text).split():
        padded = f" {word} "
        for n in sizes:
            grams.extend(padded[i:i + n] for i in range(len(padded) - n + 1))
    return grams


def _unit(vec: list[float]) -> list[float]:
    norm = math.sqrt(sum(x * x for x in vec)) or 1.0
    return [x / norm for x in vec]


class NgramIndex:
    def __init__(self, texts: list[str]):
        docs = [Counter(char_ngrams(t)) for t in texts]
        df = Counter(g for d in docs for g in d)
        n = len(texts)
        self.idf = {g: math.log((1 + n) / (1 + c)) + 1 for g, c in df.items()}
        self.unseen_idf = math.log(1 + n) + 1
        self.vecs = [self._weigh(d) for d in docs]

    def _weigh(self, counts: Counter) -> dict[str, float]:
        v = {g: (1 + math.log(c)) * self.idf.get(g, self.unseen_idf) for g, c in counts.items()}
        norm = math.sqrt(sum(w * w for w in v.values())) or 1.0
        return {g: w / norm for g, w in v.items()}

    def scores(self, query: str) -> list[float]:
        q = self._weigh(Counter(char_ngrams(query)))
        return [sum(w * d.get(g, 0.0) for g, w in q.items()) for d in self.vecs]


class EmbeddingIndex:
    def __init__(self, client: Ollama, model: str, texts: list[str], cache_path: Path):
        self.client, self.model = client, model
        cache = {"model": model, "vectors": {}}
        if cache_path.exists():
            loaded = json.loads(cache_path.read_text(encoding="utf-8"))
            if loaded.get("model") == model:
                cache = loaded
        vectors: dict = cache["vectors"]

        keys = [hashlib.sha1(t.encode("utf-8")).hexdigest() for t in texts]
        missing = [(k, t) for k, t in dict(zip(keys, texts)).items() if k not in vectors]
        for start in range(0, len(missing), 32):
            batch = missing[start:start + 32]
            for (k, _), vec in zip(batch, client.embed(model, [t for _, t in batch])):
                vectors[k] = [round(x, 6) for x in _unit(vec)]

        stale = set(vectors) - set(keys)
        for k in stale:
            del vectors[k]
        if missing or stale:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(json.dumps(cache), encoding="utf-8")
        self.vecs = [vectors[k] for k in keys]

    def scores(self, query: str) -> list[float]:
        q = _unit(self.client.embed(self.model, [query])[0])
        return [sum(a * b for a, b in zip(q, v)) for v in self.vecs]


class Retriever:
    def __init__(self, items: list[FaqItem], cfg: Config, client: Ollama | None):
        self.items = items
        self.warning = ""
        self.backend = "ngram"

        if client is not None:
            # Questions plus "question + answer", so a query can also match
            # something that is only mentioned inside an answer.
            texts, owners = self._texts(include_answer=True)
            try:
                self.index = EmbeddingIndex(client, cfg.embed_model, texts, cfg.path(cfg.index_path))
                self.backend, self.min_score = "embed", cfg.min_score_embed
            except OllamaError as e:
                self.warning = f"Embedding model unavailable, using n-gram matching instead. ({e})"

        if self.backend == "ngram":
            texts, owners = self._texts(include_answer=False)
            self.index = NgramIndex(texts)
            self.min_score = cfg.min_score_ngram
        self.texts, self.owners = texts, owners

    def _texts(self, include_answer: bool):
        texts, owners = [], []
        for i, item in enumerate(self.items):
            for q in item.questions():
                texts.append(q)
                owners.append(i)
            if include_answer:
                texts.append(f"{item.question}\n{item.answer}")
                owners.append(i)
        return texts, owners

    def search(self, queries: str | list[str], k: int) -> list[Hit]:
        """Best k FAQ entries; with several queries, each entry keeps its best score."""
        if isinstance(queries, str):
            queries = [queries]
        best: dict[int, tuple[float, str]] = {}
        for query in queries:
            for score, owner, text in zip(self.index.scores(query), self.owners, self.texts):
                if owner not in best or score > best[owner][0]:
                    best[owner] = (score, text)
        ranked = sorted(best.items(), key=lambda kv: kv[1][0], reverse=True)[:k]
        return [Hit(self.items[i], s, t) for i, (s, t) in ranked]

    def relevant(self, hits: list[Hit]) -> list[Hit]:
        return [h for h in hits if h.score >= self.min_score]
