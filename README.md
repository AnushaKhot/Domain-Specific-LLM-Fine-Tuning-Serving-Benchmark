# Domain-Specific LLM Fine-Tuning & Serving Benchmark

End-to-end pipeline to fine-tune a compact open-source LLM (`Qwen/Qwen2.5-3B-Instruct` by default, configurable to Llama/Mistral/Phi) using **QLoRA (PEFT)** on technical troubleshooting and structured JSON-output data, benchmark **Baseline vs. Fine-Tuned** accuracy and JSON reliability, and serve the merged model behind **vLLM + FastAPI + Docker** with latency, throughput (tokens/sec), and memory profiling.

## Project Structure

## Project Structure

```text
llm-finetune-serving-benchmark/
├── configs/
│   ├── train_qlora.yaml        # LoRA/QLoRA hyperparameters & training config
│   └── eval_config.yaml        # Evaluation model & decoding settings
├── data/
│   ├── sample_train.jsonl      # Ready-to-use training split (troubleshooting -> JSON)
│   └── sample_eval.jsonl       # Held-out evaluation split
├── results/
│   ├── eval_comparison.json    # Baseline vs. Fine-Tuned evaluation metrics
│   └── serving_benchmark.json  # Serving throughput, latency, and reliability metrics
├── scripts/
│   ├── generate_dataset.py     # Generate larger synthetic troubleshooting datasets
│   ├── train_qlora.py          # QLoRA fine-tuning with PyTorch, Transformers, PEFT, TRL
│   ├── merge_and_export.py     # Merge LoRA adapter into base weights for vLLM serving
│   ├── evaluate.py             # Benchmark baseline vs fine-tuned (JSON validity, schema, F1)
│   └── benchmark_serving.py    # Load test FastAPI/vLLM: tokens/sec, p50/p95/p99, VRAM/RAM
├── src/
│   ├── schemas.py              # Pydantic schema for structured troubleshooting output
│   ├── prompts.py              # System/user prompt formatting templates
│   └── metrics.py              # JSON parsing, schema validation, field accuracy metrics
├── serving/
│   └── app.py                  # FastAPI service wrapping vLLM (or Transformers fallback)
├── Dockerfile                  # CUDA-ready container image
├── docker-compose.yml          # One-command serving stack
├── Makefile                    # Convenient shortcuts
└── requirements.txt
```



## Quickstart

### 1. Setup Environment
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r requirements.txt

### 2. (Optional) Generate a Larger Synthetic Dataset
python scripts/generate_dataset.py --train-size 200 --eval-size 50 --out-dir data

### 3. Fine-Tune with QLoRA
python scripts/train_qlora.py --config configs/train_qlora.yaml

### 4. Merge Adapter into Standalone Model
python scripts/merge_and_export.py \
  --base-model Qwen/Qwen2.5-3B-Instruct \
  --adapter-path outputs/qwen2.5-3b-troubleshoot-qlora \
  --output-dir outputs/merged-model

### 5. Evaluate Baseline vs. Fine-Tuned
python scripts/evaluate.py \
  --base-model Qwen/Qwen2.5-3B-Instruct \
  --adapter-path outputs/qwen2.5-3b-troubleshoot-qlora \
  --eval-file data/sample_eval.jsonl \
  --output-file results/eval_comparison.json

### 6. Serve with FastAPI + Docker (vLLM)
MODEL_PATH=outputs/merged-model uvicorn serving.app:app --host 0.0.0.0 --port 8000
# Or via Docker Compose (GPU required):
docker compose up --build

### 7. Profile Serving Performance (Throughput, Latency, Memory)
python scripts/benchmark_serving.py \
  --url http://localhost:8000/v1/diagnose \
  --eval-file data/sample_eval.jsonl \
  --concurrency 4 \
  --num-requests 20 \
  --output-file results/serving_benchmark.json

## Metrics Tracked
- **Evaluation (`evaluate.py`)**: Valid JSON rate, Pydantic schema conformance, severity accuracy, category accuracy, root-cause token F1, exact match on `requires_escalation`.
- **Serving (`benchmark_serving.py`)**: Throughput (`tokens/sec`), requests/sec, latency percentiles (`p50`, `p95`, `p99`), and GPU/host memory footprint.

## Benchmark Results (Held-Out Evaluation Set, n = 18)

| Metric | Baseline (`Qwen2.5-3B-Instruct`) | Fine-Tuned (QLoRA) | Delta |
|---|---:|---:|---:|
| Valid JSON Rate | 100.0% | 100.0% | +0.0% |
| Schema Valid Rate (Pydantic) | 77.78% | 100.0% | +22.22% |
| Category Accuracy | 66.67% | 100.0% | +33.33% |
| Severity Accuracy | 27.78% | 100.0% | +72.22% |
| Escalation Accuracy | 61.11% | 100.0% | +38.89% |
| Root Cause Token F1 | 0.1642 | 0.6795 | +0.5153 |
| Avg. Generation Latency (s) | 5.38s | 12.55s | +7.17s |

*Note: Eval latency reflects unmerged PEFT adapter inference on a Colab T4 GPU (`bitsandbytes` 4-bit); merging the adapter for serving reduced p50 latency to 8.26s.*

## Serving Benchmark Results (T4 GPU, `transformers` backend)

| Metric | Value |
|---|---|
| Model | `outputs/merged-model` (Qwen2.5-3B-Instruct + QLoRA) |
| GPU VRAM Allocated | 5,885.96 MB |
| Host RSS Memory | 985.70 MB |
| Valid JSON Rate | 100.0% (10/10) |
| Throughput | 19.04 tokens/sec (0.24 req/sec) |
| Latency (p50 / p95 / p99) | 8.26s / 9.34s / 9.53s |
