"""Minimal Ollama HTTP client (standard library only)."""
import json
import urllib.error
import urllib.request
from collections.abc import Iterator


class OllamaError(RuntimeError):
    pass


def _full_name(model: str) -> str:
    return model if ":" in model else f"{model}:latest"


class Ollama:
    def __init__(self, base_url: str, timeout: float = 300):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def _open(self, path: str, payload: dict | None = None):
        data = None if payload is None else json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            self.base_url + path, data=data, headers={"Content-Type": "application/json"}
        )
        try:
            return urllib.request.urlopen(req, timeout=self.timeout)
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", "replace")
            raise OllamaError(f"Ollama {path} -> HTTP {e.code}: {body}") from e
        except (urllib.error.URLError, OSError) as e:
            raise OllamaError(f"Cannot reach Ollama at {self.base_url} ({e})") from e

    def _json(self, path: str, payload: dict | None = None) -> dict:
        with self._open(path, payload) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def models(self) -> set[str]:
        return {_full_name(m["name"]) for m in self._json("/api/tags").get("models", [])}

    def has_model(self, model: str) -> bool:
        return _full_name(model) in self.models()

    def embed(self, model: str, texts: list[str]) -> list[list[float]]:
        out = self._json("/api/embed", {"model": model, "input": texts})
        vectors = out.get("embeddings")
        if not vectors or len(vectors) != len(texts):
            raise OllamaError(f"Unexpected /api/embed response for model {model}")
        return vectors

    def chat_stream(self, model: str, messages: list[dict], temperature: float) -> Iterator[str]:
        payload = {
            "model": model,
            "messages": messages,
            "stream": True,
            "options": {"temperature": temperature},
        }
        with self._open("/api/chat", payload) as resp:
            for line in resp:
                if not line.strip():
                    continue
                chunk = json.loads(line.decode("utf-8"))
                if "error" in chunk:
                    raise OllamaError(chunk["error"])
                text = chunk.get("message", {}).get("content", "")
                if text:
                    yield text
                if chunk.get("done"):
                    break
