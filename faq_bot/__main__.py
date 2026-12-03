"""Command line entry point.

    python -m faq_bot                 interactive chat
    python -m faq_bot --ask "..."     answer one question
    python -m faq_bot --search "..."  show which FAQ entries match (debugging)
    python -m faq_bot --check         check Ollama and the models
"""
import argparse
import sys

from .bot import FaqBot
from .config import load_config


def _utf8_console() -> None:
    for stream in (sys.stdin, sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")


def _print_hits(bot: FaqBot) -> None:
    r = bot.retriever
    print(f"  [retrieval: {r.backend}, threshold {r.min_score:.2f}]")
    for h in bot.last_hits:
        mark = "✓" if h.score >= r.min_score else " "
        print(f"  {mark} {h.score:.3f}  {h.item.id}  ← {h.matched.splitlines()[0]}")


def _answer(bot: FaqBot, question: str, debug: bool) -> None:
    print(f"{bot.persona.name}: ", end="", flush=True)
    for chunk in bot.reply(question):
        print(chunk, end="", flush=True)
    print()
    if debug:
        _print_hits(bot)


def main() -> int:
    _utf8_console()
    p = argparse.ArgumentParser(prog="faq_bot", description="Local Bangla FAQ bot")
    p.add_argument("--ask", metavar="TEXT", help="answer one question and exit")
    p.add_argument("--search", metavar="TEXT", help="show matching FAQ entries and scores")
    p.add_argument("--check", action="store_true", help="check Ollama, models and data files")
    p.add_argument("--no-llm", action="store_true", help="skip the LLM, reply with raw FAQ answers")
    p.add_argument("--debug", action="store_true", help="show matched FAQ entries after each reply")
    args = p.parse_args()

    cfg = load_config()
    bot = FaqBot(cfg, use_llm=not args.no_llm)
    for note in bot.notes:
        print(f"[note] {note}", file=sys.stderr)

    if args.check:
        print(f"FAQ entries : {len(bot.items)}")
        print(f"Persona     : {bot.persona.name}")
        print(f"Retrieval   : {bot.retriever.backend}")
        print(f"Chat model  : {cfg.chat_model} ({'ready' if bot.llm_ok else 'NOT ready'})")
        return 0 if bot.llm_ok and bot.retriever.backend == "embed" else 1

    if args.search:
        bot.last_hits = bot.retriever.search(args.search, cfg.top_k)
        _print_hits(bot)
        return 0

    if args.ask:
        _answer(bot, args.ask, args.debug)
        return 0

    print(f"{bot.persona.name} এর সাথে চ্যাট। Commands: /reset  /debug  /exit")
    debug = args.debug
    while True:
        try:
            question = input("\nআপনি: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if not question:
            continue
        if question in ("/exit", "/quit"):
            return 0
        if question == "/reset":
            bot.reset()
            print("(history cleared)")
            continue
        if question == "/debug":
            debug = not debug
            print(f"(debug {'on' if debug else 'off'})")
            continue
        try:
            _answer(bot, question, debug)
        except RuntimeError as e:
            print(f"\n[error] {e}", file=sys.stderr)


if __name__ == "__main__":
    sys.exit(main())
