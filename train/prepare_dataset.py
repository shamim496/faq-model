"""Phase 2 step 1: turn the FAQ and the person's real replies into chat-format
training data for LoRA fine-tuning.

    python train/prepare_dataset.py

Writes train/out/train.jsonl and train/out/val.jsonl, one {"messages": [...]}
per line (the format Unsloth / TRL / most fine-tuning tools accept).

Every example uses the same system prompt the bot uses at run time, with the
matching FAQ entry inside it, so the model learns to take facts from the FAQ
section and the style from the person.
"""
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from faq_bot.config import load_config  # noqa: E402
from faq_bot.data import load_faq, load_jsonl, load_persona  # noqa: E402
from faq_bot.prompt import build_system_prompt  # noqa: E402

VAL_FRACTION = 0.1
SEED = 42


def example(system: str, user: str, reply: str) -> dict:
    return {"messages": [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
        {"role": "assistant", "content": reply},
    ]}


def main() -> int:
    cfg = load_config()
    persona = load_persona(cfg.path(cfg.persona_path))
    items = load_faq(cfg.path(cfg.faq_path))
    by_id = {item.id: item for item in items}
    samples_path = cfg.path("data/style_samples.jsonl")
    samples = load_jsonl(samples_path)

    rows = []
    # 1) The person's real replies: these teach the style.
    for n, s in enumerate(samples, start=1):
        if not s.get("user") or not s.get("reply"):
            print(f"skip style sample #{n}: needs 'user' and 'reply'", file=sys.stderr)
            continue
        faq_id = s.get("faq_id")
        if faq_id and faq_id not in by_id:
            print(f"skip style sample #{n}: unknown faq_id '{faq_id}'", file=sys.stderr)
            continue
        context = [by_id[faq_id]] if faq_id else []
        rows.append(example(build_system_prompt(persona, context), s["user"], s["reply"]))
    n_style = len(rows)

    # 2) Every FAQ question wording -> its answer: these teach grounding.
    #    Write FAQ answers in the person's voice for best results.
    for item in items:
        system = build_system_prompt(persona, [item])
        for q in item.questions():
            rows.append(example(system, q, item.answer))

    random.Random(SEED).shuffle(rows)
    n_val = max(1, int(len(rows) * VAL_FRACTION)) if len(rows) >= 10 else 0
    out = Path(__file__).resolve().parent / "out"
    out.mkdir(exist_ok=True)
    for name, part in (("val.jsonl", rows[:n_val]), ("train.jsonl", rows[n_val:])):
        with open(out / name, "w", encoding="utf-8") as f:
            for row in part:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"style samples : {n_style}")
    print(f"FAQ examples  : {len(rows) - n_style}")
    print(f"written       : {len(rows) - n_val} train, {n_val} val -> {out}")
    if n_style < 200:
        print(f"note: {n_style} style samples. Aim for 200+ real replies before fine-tuning.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
