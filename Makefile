.PHONY: dataset train merge eval serve bench

dataset:
	python scripts/generate_dataset.py --train-size 200 --eval-size 50 --out-dir data

train:
	python scripts/train_qlora.py --config configs/train_qlora.yaml

merge:
	python scripts/merge_and_export.py --base-model Qwen/Qwen2.5-3B-Instruct --adapter-path outputs/qwen2.5-3b-troubleshoot-qlora --output-dir outputs/merged-model

eval:
	python scripts/evaluate.py --base-model Qwen/Qwen2.5-3B-Instruct --adapter-path outputs/qwen2.5-3b-troubleshoot-qlora --eval-file data/sample_eval.jsonl --output-file results/eval_comparison.json

serve:
	uvicorn serving.app:app --host 0.0.0.0 --port 8000

bench:
	python scripts/benchmark_serving.py --url http://localhost:8000/v1/diagnose --eval-file data/sample_eval.jsonl --concurrency 4 --num-requests 20 --output-file results/serving_benchmark.json
