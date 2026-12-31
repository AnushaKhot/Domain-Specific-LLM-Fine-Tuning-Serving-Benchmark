import argparse
import json
import os
import time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.prompts import format_chat_messages
from src.metrics import score_prediction, aggregate_scores


def load_model(base_model: str, adapter_path: str | None = None, load_in_4bit: bool = True):
    bnb_config = None
    if load_in_4bit and torch.cuda.is_available():
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
    )
    if adapter_path:
        model = PeftModel.from_pretrained(model, adapter_path)
    model.eval()
    return model


def run_eval(model, tokenizer, eval_rows: list[dict], max_new_tokens: int = 256) -> dict:
    scores = []
    latencies = []
    for row in eval_rows:
        messages = format_chat_messages(row["incident"])
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        t0 = time.perf_counter()
        with torch.no_grad():
            out = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
        latencies.append(time.perf_counter() - t0)
        gen_tokens = out[0][inputs["input_ids"].shape[1]:]
        text = tokenizer.decode(gen_tokens, skip_special_tokens=True)
        scores.append(score_prediction(text, row["target"]))

    agg = aggregate_scores(scores)
    agg["avg_latency_sec"] = round(sum(latencies) / len(latencies), 4) if latencies else 0.0
    return agg


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", type=str, required=True)
    parser.add_argument("--adapter-path", type=str, default=None)
    parser.add_argument("--eval-file", type=str, default="data/sample_eval.jsonl")
    parser.add_argument("--output-file", type=str, default="results/eval_comparison.json")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    args = parser.parse_args()

    with open(args.eval_file, "r", encoding="utf-8") as f:
        eval_rows = [json.loads(line) for line in f if line.strip()]

    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print("Evaluating baseline model...")
    base_model = load_model(args.base_model, adapter_path=None)
    baseline_metrics = run_eval(base_model, tokenizer, eval_rows, args.max_new_tokens)
    del base_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    results = {"num_samples": len(eval_rows), "baseline": baseline_metrics}

    if args.adapter_path:
        print(f"Evaluating fine-tuned model with adapter: {args.adapter_path}")
        ft_model = load_model(args.base_model, adapter_path=args.adapter_path)
        ft_metrics = run_eval(ft_model, tokenizer, eval_rows, args.max_new_tokens)
        results["fine_tuned"] = ft_metrics
        results["delta"] = {
            k: round(ft_metrics[k] - baseline_metrics[k], 4)
            for k in baseline_metrics
        }

    os.makedirs(os.path.dirname(args.output_file) or ".", exist_ok=True)
    with open(args.output_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
