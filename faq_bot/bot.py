from collections.abc import Iterator

from .config import Config
from .data import load_faq, load_persona
from .llm import Ollama, OllamaError
from .prompt import build_messages
from .retriever import Hit, Retriever


class FaqBot:
    def __init__(self, cfg: Config, use_llm: bool = True):
        self.cfg = cfg
        self.persona = load_persona(cfg.path(cfg.persona_path))
        self.items = load_faq(cfg.path(cfg.faq_path))
        self.client = Ollama(cfg.ollama_url)
        self.history: list[dict] = []
        self.last_hits: list[Hit] = []
        self.notes: list[str] = []

        ollama_up = False
        if use_llm:
            try:
                available = self.client.models()
                ollama_up = True
            except OllamaError as e:
                self.notes.append(str(e))

        self.llm_ok = ollama_up and self._full(cfg.chat_model) in available
        if ollama_up and not self.llm_ok:
            self.notes.append(f"Chat model '{cfg.chat_model}' not found. Run: ollama pull {cfg.chat_model}")
        if not self.llm_ok:
            self.notes.append("Running without the LLM: replies are the raw FAQ answer.")

        self.retriever = Retriever(self.items, cfg, self.client if ollama_up else None)
        if self.retriever.warning:
            self.notes.append(self.retriever.warning)

    @staticmethod
    def _full(model: str) -> str:
        return model if ":" in model else f"{model}:latest"

    def reset(self) -> None:
        self.history.clear()

    def reply(self, question: str) -> Iterator[str]:
        """Yields the reply in chunks (streamed when the LLM is used)."""
        # Follow-ups like "আর ঢাকার বাইরে?" only make sense with the previous
        # question, so also search with both together.
        queries = [question]
        last_user = next((m["content"] for m in reversed(self.history) if m["role"] == "user"), None)
        if last_user:
            queries.append(f"{last_user} {question}")
        self.last_hits = self.retriever.search(queries, self.cfg.top_k)
        relevant = self.retriever.relevant(self.last_hits)

        if not self.llm_ok:
            text = relevant[0].item.answer if relevant else self.persona.fallback_answer
            self._remember(question, text)
            yield text
            return

        messages = build_messages(self.persona, [h.item for h in relevant], self.history, question)
        parts = []
        try:
            for chunk in self.client.chat_stream(self.cfg.chat_model, messages, self.cfg.temperature):
                parts.append(chunk)
                yield chunk
        except OllamaError as e:
            raise RuntimeError(f"LLM call failed: {e}") from e
        self._remember(question, "".join(parts).strip())

    def _remember(self, question: str, answer: str) -> None:
        self.history += [
            {"role": "user", "content": question},
            {"role": "assistant", "content": answer},
        ]
        self.history = self.history[-2 * self.cfg.history_turns:]
