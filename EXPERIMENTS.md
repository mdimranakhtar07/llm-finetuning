# Experiments

## Exp 1: Llama-3.2-1B + LoRA on Alpaca
- Config: `configs/llama32_1b_lora.yaml`
- r=16, alpha=32, 1 epoch on ~52k examples
- Trainable params: 0.5% of total (5.6M / 1.2B)
- Peak GPU memory: 7.5 GB on A10
- Result: qualitatively better instruction-following than base. Base sometimes continues the prompt instead of answering; adapter fixes that.

## Exp 2: Same config but r=64
- Trainable params: ~2% of total
- Peak GPU memory: 8.3 GB
- Result: no meaningful improvement over r=16 on this dataset size. Overkill.

## Exp 3: QLoRA on Qwen2.5-0.5B
- NF4 base + r=32 lora on all linear modules
- Peak GPU memory: 3.1 GB (!)
- Result: trains on a 4 GB GPU. Loss converges fine. Inference throughput ~5% slower than base due to dequantization.

## Exp 4: Llama-3.2-3B QLoRA (same config)
- Peak GPU memory: 8.9 GB on A10
- Result: better instruction quality than 1B (as expected). Still fast enough for iteration.

## Next experiments
- DPO on a preference dataset (see `nlp-research` repo)
- Domain adaptation on a small code dataset
- Comparing LoRA targets: attention-only vs attention + MLP
