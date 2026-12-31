import argparse
import json
import os
import random

TEMPLATES = [
    {
        "category": "kubernetes",
        "severity": "high",
        "incident": "Pod {svc} in namespace {ns} enters CrashLoopBackOff with exit code 137 (OOMKilled). Memory limit is {mem}Mi.",
        "root_cause": "Container memory limit exceeded by {svc} process, triggering kernel OOM killer.",
        "recommended_actions": [
            "Inspect memory usage trends for {svc} in monitoring.",
            "Increase memory limit above {mem}Mi in deployment manifest.",
            "Profile heap allocation to check for memory leaks."
        ],
        "requires_escalation": True,
    },
    {
        "category": "database",
        "severity": "critical",
        "incident": "PostgreSQL primary for {svc} reports 'remaining connection slots are reserved' and API requests return HTTP 500.",
        "root_cause": "Database connection pool exhausted due to high concurrency or leaked connections.",
        "recommended_actions": [
            "Terminate idle connections via pg_stat_activity.",
            "Deploy or tune PgBouncer connection pooling.",
            "Audit {svc} for unclosed database sessions."
        ],
        "requires_escalation": True,
    },
    {
        "category": "network",
        "severity": "medium",
        "incident": "Intermittent DNS resolution failures observed when {svc} connects to external webhook endpoint in {ns}.",
        "root_cause": "CoreDNS latency spike or transient upstream DNS timeout.",
        "recommended_actions": [
            "Check CoreDNS pod logs and resource throttling.",
            "Verify ndots configuration in pod DNS settings.",
            "Enable NodeLocal DNSCache if issue persists."
        ],
        "requires_escalation": False,
    },
    {
        "category": "auth",
        "severity": "high",
        "incident": "Users calling {svc} suddenly receive 401 Unauthorized after signing-key rotation.",
        "root_cause": "Stale JWKS cache in {svc} rejecting tokens signed with the newly rotated key.",
        "recommended_actions": [
            "Force refresh of JWKS cache on {svc} instances.",
            "Ensure dual-key overlap window during rotation.",
            "Verify identity provider public key endpoint."
        ],
        "requires_escalation": True,
    },
    {
        "category": "storage",
        "severity": "medium",
        "incident": "Node hosting {svc} logs 'no space left on device' on /var/lib/containerd.",
        "root_cause": "Accumulated unused container images and unrotated logs filled root disk.",
        "recommended_actions": [
            "Prune unused container images and stopped containers.",
            "Configure log rotation for {svc} workloads.",
            "Set kubelet image garbage collection thresholds."
        ],
        "requires_escalation": False,
    },
    {
        "category": "performance",
        "severity": "low",
        "incident": "Dashboard queries on {svc} increased from 120ms to 480ms p95 after adding a new filter.",
        "root_cause": "Missing composite index causing sequential table scans on filtered queries.",
        "recommended_actions": [
            "Run EXPLAIN ANALYZE on the slow query.",
            "Add an appropriate composite index for the filter columns.",
            "Monitor p95 latency after index creation."
        ],
        "requires_escalation": False,
    },
]

SERVICES = ["billing-api", "auth-gateway", "order-worker", "search-svc", "analytics-api", "user-profile"]
NAMESPACES = ["prod-core", "prod-payments", "staging-app", "default", "eu-west-prod"]
MEMS = ["256", "512", "1024"]


def build_samples(count: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    samples = []
    for _ in range(count):
        t = rng.choice(TEMPLATES)
        svc = rng.choice(SERVICES)
        ns = rng.choice(NAMESPACES)
        mem = rng.choice(MEMS)
        samples.append({
            "incident": t["incident"].format(svc=svc, ns=ns, mem=mem),
            "target": {
                "category": t["category"],
                "severity": t["severity"],
                "root_cause": t["root_cause"].format(svc=svc, ns=ns, mem=mem),
                "recommended_actions": [a.format(svc=svc, ns=ns, mem=mem) for a in t["recommended_actions"]],
                "requires_escalation": t["requires_escalation"],
            },
        })
    return samples


def write_jsonl(path: str, rows: list[dict]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-size", type=int, default=200)
    parser.add_argument("--eval-size", type=int, default=50)
    parser.add_argument("--out-dir", type=str, default="data")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    write_jsonl(os.path.join(args.out_dir, "sample_train.jsonl"), build_samples(args.train_size, seed=42))
    write_jsonl(os.path.join(args.out_dir, "sample_eval.jsonl"), build_samples(args.eval_size, seed=999))
    print(f"Generated {args.train_size} train and {args.eval_size} eval examples in {args.out_dir}/")


if __name__ == "__main__":
    main()
