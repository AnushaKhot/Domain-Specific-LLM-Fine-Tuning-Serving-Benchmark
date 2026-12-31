import argparse
import asyncio
import json
import os
import time
import numpy as np
import httpx


async def send_request(client: httpx.AsyncClient, url: str, incident: str) -> dict:
    t0 = time.perf_counter()
    resp = await client.post(url, json={"incident": incident}, timeout=120.0)
    elapsed = time.perf_counter() - t0
    resp.raise_for_status()
    data = resp.json()
    return {
        "latency_ms": elapsed * 1000.0,
        "output_tokens": data.get("output_tokens", 0),
        "valid_json": data.get("valid_json", False),
    }


async def run_benchmark(url: str, incidents: list[str], concurrency: int, num_requests: int) -> dict:
    sem = asyncio.Semaphore(concurrency)
    results = []

    async with httpx.AsyncClient() as client:
        async def worker(idx: int):
            async with sem:
                return await send_request(client, url, incidents[idx % len(incidents)])

        t_start = time.perf_counter()
        tasks = [asyncio.create_task(worker(i)) for i in range(num_requests)]
        results = await asyncio.gather(*tasks)
        total_time = time.perf_counter() - t_start

    latencies = [r["latency_ms"] for r in results]
    total_tokens = sum(r["output_tokens"] for r in results)
    valid_json_rate = sum(1 for r in results if r["valid_json"]) / len(results)

    return {
        "num_requests": num_requests,
        "concurrency": concurrency,
        "total_time_sec": round(total_time, 3),
        "requests_per_sec": round(num_requests / total_time, 2),
        "tokens_per_sec": round(total_tokens / total_time, 2),
        "valid_json_rate": round(valid_json_rate, 4),
        "latency_p50_ms": round(float(np.percentile(latencies, 50)), 2),
        "latency_p95_ms": round(float(np.percentile(latencies, 95)), 2),
        "latency_p99_ms": round(float(np.percentile(latencies, 99)), 2),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", type=str, default="http://localhost:8000/v1/diagnose")
    parser.add_argument("--eval-file", type=str, default="data/sample_eval.jsonl")
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--num-requests", type=int, default=20)
    parser.add_argument("--output-file", type=str, default="results/serving_benchmark.json")
    args = parser.parse_args()

    with open(args.eval_file, "r", encoding="utf-8") as f:
        incidents = [json.loads(line)["incident"] for line in f if line.strip()]

    summary = asyncio.run(run_benchmark(args.url, incidents, args.concurrency, args.num_requests))
    os.makedirs(os.path.dirname(args.output_file) or ".", exist_ok=True)
    with open(args.output_file, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
