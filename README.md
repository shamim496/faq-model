# FAQ Model: local Bangla FAQ bot

Ekta local AI bot: kono website er FAQ mone rakhbe, ar ekjon nirdishto manusher style e
Bangla te reply dibe. Sob kichu tomar nijer PC te chole, kono cloud API lage na.

## Kivabe kaj kore

```
customer er proshno
   │
   ▼
Retrieval: faq.json theke sobcheye mil thaka entry khuje ber kore (bge-m3 embedding)
   │
   ▼
Local LLM (Ollama): FAQ er facts + persona style diye Bangla reply likhe
```

- **Phase 1 (ekhon):** RAG + persona prompt. FAQ change korle sathe sathe kaj kore, training lage na.
- **Phase 2 (pore):** oi manusher ashol reply diye LoRA fine-tune, dekho [train/README.md](train/README.md).

FAQ "mone rakhar" jonno training er cheye retrieval valo: facts bhul banay na, ar FAQ
update korle abar train korte hoy na. Training lagbe shudhu style er jonno.

## Setup

Phase 1 e kono pip package lage na, shudhu Python ar Ollama.

1. Ollama install koro: <https://ollama.com/download> theke, othoba

   ```powershell
   winget install Ollama.Ollama
   ```

2. Model duita namao (chat model ~8GB, embedding ~1.2GB):

   ```powershell
   ollama pull gemma3:12b
   ```

   ```powershell
   ollama pull bge-m3
   ```

3. Check koro:

   ```powershell
   python -m faq_bot --check
   ```

4. Chat koro:

   ```powershell
   python -m faq_bot
   ```

Ollama chara-o chalano jay (`--no-llm`): tokhon bot shudhu mil thaka FAQ answer ta hubohu dey.

## Commands

| Command | Kaj |
|---|---|
| `python -m faq_bot` | chat (`/reset`, `/debug`, `/exit`) |
| `python -m faq_bot --ask "ডেলিভারি চার্জ কত?"` | ekta proshner uttor |
| `python -m faq_bot --search "delivery koto din"` | kon FAQ match korche, score soho |
| `python -m faq_bot --check` | Ollama, model, data check |
| `python train/prepare_dataset.py` | Phase 2 er training data banay |

## Nijer data dao

Ekhon `data/` folder e **sample** data ache (ekta kalponik kaporer shop, "রাহাত"). Bodlao:

| File | Ki thake |
|---|---|
| `data/faq.json` | site er FAQ: `id`, `question`, `answer`, `alt_questions` (Banglish wording o dao) |
| `data/persona.json` | manush ta ke, kivabe kotha bole (`style_rules`), na janle ki bolbe, kichu example reply |
| `data/style_samples.jsonl` | oi manusher ashol reply, Phase 2 training er jonno |
| `config.json` | model er nam, kotota FAQ khujbe, threshold, temperature |

`style_rules` English ba Bangla, jekono bhasay likhte paro.

## Folder

```
faq_bot/        bot er code (retrieval, prompt, Ollama client, CLI)
data/           FAQ, persona, style samples
train/          Phase 2 (fine-tuning) er script ar guide
index/          embedding cache (auto toiri hoy)
```
