"""Quick qualitative eval: generate on a fixed prompt set before/after fine-tuning."""
import argparse
import json
from pathlib import Path
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


PROMPTS = [
    "Explain why overfitting happens in your own words.",
    "Write a Python function to reverse a linked list.",
    "Summarize the Chinchilla scaling law.",
    "Give me 3 study tips for preparing for an ML interview.",
]


def generate(model, tok, prompt, max_new_tokens=200):
    ids = tok(prompt, return_tensors="pt").input_ids
    with torch.no_grad():
        out = model.generate(ids, max_new_tokens=max_new_tokens, do_sample=False)
    return tok.decode(out[0], skip_special_tokens=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.base)
    model = AutoModelForCausalLM.from_pretrained(args.base, torch_dtype=torch.bfloat16)
    if args.adapter:
        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()

    results = []
    for p in PROMPTS:
        results.append({"prompt": p, "response": generate(model, tok, p)})

    Path(args.out).write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
