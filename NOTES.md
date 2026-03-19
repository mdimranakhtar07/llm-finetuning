# Lessons from fine-tuning small LLMs

## Memory
- **Always use bf16** if your GPU supports it. fp16 is more likely to overflow with big batches.
- **Gradient checkpointing** saves ~30% memory at ~20% throughput cost. Good tradeoff on consumer GPUs.
- **QLoRA** is magic for consumer hardware. 7B on 16GB is doable.

## LoRA hyperparameters
- `r=8..32` is plenty for instruction tuning. Bigger doesn't help unless the task shifts the model a lot.
- `alpha = 2*r` is a fine default. It's the "scaling factor" for the lora update.
- **Target modules**: attention-only is enough for style/instruction tuning. Include MLPs (up/down/gate) for domain adaptation.

## Data
- Instruction tuning: 1-10k well-curated examples often beats 100k noisy ones.
- Tokenize with the base model's chat template, not your own ad-hoc format. Mismatch is a silent killer.

## Debugging
- **Loss not going down**: check the tokenizer padding side. Many instruct models need `left` padding for generation, `right` for training.
- **Model forgets base knowledge**: too high LR or too many epochs. Typical fix: `lr=1e-4` or `2e-4` with 1 epoch.
- **Adapter doesn't seem to do anything at generation time**: you probably didn't load it or forgot `model.eval()`.

## What I'd try next
- ORPO (preference optimization without a reference model)
- Full fine-tuning with DeepSpeed ZeRO-3 on a multi-GPU box
