# Phase 2: LoRA fine-tuning (pore korbo)

Phase 1 e model "style" ta shudhu prompt + kichu example theke nakol kore. Phase 2 te
oi manusher ashol reply diye model ke train korle style ta anek beshi natural hobe.
FAQ er facts tokhono retrieval theke ashbe, tai FAQ change korle abar train korte hobe na.

## 1. Data jogar koro (sobcheye important)

`data/style_samples.jsonl` e oi manusher **ashol** reply rakho, ek line e ekta:

```json
{"user": "customer er message", "reply": "oi manush ja reply dichilo", "faq_id": "delivery-charge"}
```

- `faq_id` optional: reply ta jodi kono FAQ entry er facts use kore, tar id dao.
- Kom kore **200+** reply, valo hoy 500-1000+. Messenger / WhatsApp export theke nite paro.
- Phone number, address er moto private info muche dao.
- `data/faq.json` er `answer` gula o oi manusher bhasay likhe dile style aro pakka hobe.

## 2. Dataset banao

```powershell
python train/prepare_dataset.py
```

`train/out/train.jsonl` ar `val.jsonl` toiri hobe.

## 3. Train (jokhon data ready)

Tomar RTX 4070 Ti SUPER (16GB) e QLoRA diye 8B-12B model train kora jay. Plan:

- Alada venv, **Python 3.11 ba 3.12** (PyTorch/Unsloth Python 3.14 e na-o chalte pare)
- Unsloth diye base model (jei model `config.json` er `chat_model` e use korcho, tar HF version) + LoRA
- Train shesh e GGUF e export → `Modelfile` → `ollama create my-persona -f Modelfile`
- `config.json` e `"chat_model": "my-persona"` set koro

Data ready hole training script ta ekhane banano hobe.
