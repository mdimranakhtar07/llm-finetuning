# llm-finetuning

My LoRA / QLoRA fine-tuning experiments on open LLMs (Llama-3.2, Qwen2.5, Phi-3). Focus is instruction tuning and small-domain adaptation on consumer hardware.

## What's here
- `scripts/train_lora.py` — PEFT LoRA fine-tuning with HF Trainer
- `scripts/train_qlora.py` — 4-bit quantized base + LoRA
- `scripts/merge_and_save.py` — fold LoRA weights into base and save
- `scripts/generate.py` — quick sampling from a fine-tuned adapter
- `configs/*.yaml` — per-experiment configs
- `NOTES.md` — what worked, what didn't

## Setup
```
pip install -r requirements.txt
```
