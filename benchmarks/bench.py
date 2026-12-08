"""Reproducible benchmark suite for Zap compression & round-trip latency."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from zap import pack, tok_info, unpack  # noqa: E402


def _build_corpus() -> list[tuple[str, str, str]]:
    json_payload = json.dumps(
        {
            "service": "payment-gateway-production",
            "region": "us-east-1",
            "endpoints": [
                {
                    "url": f"https://api.payments.internal.company.com/v2/transactions/{op}",
                    "timeout_ms": 5000,
                    "retry_policy": "exponential_backoff",
                    "headers": {"Authorization": "Bearer ${PAYMENT_API_TOKEN}"},
                }
                for op in ("authorize", "capture", "refund", "void", "status", "settle")
            ],
        },
        indent=2,
    )

    logs_payload = "\n".join(
        f"2026-12-08T18:30:{i:02d}Z WARN [services/worker_pool/src/executor_pipeline.py] "
        f"timeout_waiting_for_downstream_cluster_node node=cluster_worker_node_{i % 4} "
        "retry_policy=exponential_backoff status=RETRYING"
        for i in range(18)
    )

    spec_payload = "\n".join(
        f"Endpoint {i}: POST https://api.enterprise.example.com/v3/workspaces/default/deployments "
        "must validate authorization_bearer_token_claims and enforce schema_validation_policy_v2 "
        "in order to guarantee zero_downtime_rollout_safety across all cluster_worker_nodes."
        for i in range(1, 16)
    )

    rag_payload = "\n\n".join(
        f"### Module `src/auth/jwt_session_validator.py` (Section {i})\n"
        "Verify `Authorization: Bearer <token>` against `customer_authentication_service` "
        "before dispatching requests to `downstream_billing_service` or `audit_event_pipeline`."
        for i in range(1, 10)
    )

    short_prompt = (
        "https://www.instagram.com/reels/DfkAMx-Nulr/ use this reference and create an exact "
        "reel like this use more photos and the transitions should look good and perfect and "
        "the video should be in the highest qualtiy"
    )

    return [
        ("JSON tool config (indent=2)", json_payload, "exact"),
        ("Service log stream (18 lines)", logs_payload, "uni"),
        ("API spec (15 endpoints)", spec_payload, "auto"),
        ("RAG docs (9 sections)", rag_payload, "exact"),
        ("Short natural prompt", short_prompt, "auto"),
    ]


def run_benchmarks(iterations: int = 5) -> dict:
    backend = tok_info()
    rows: list[dict] = []

    for label, text, mode in _build_corpus():
        t0 = time.perf_counter()
        res = pack(text, mode=mode)
        for _ in range(iterations - 1):
            res = pack(text, mode=mode)
        pack_ms = (time.perf_counter() - t0) / iterations * 1000.0

        t1 = time.perf_counter()
        unpacked = unpack(res.out)
        for _ in range(iterations - 1):
            unpacked = unpack(res.out)
        unpack_ms = (time.perf_counter() - t1) / iterations * 1000.0

        rows.append(
            {
                "workload": label,
                "mode_requested": mode,
                "mode_used": res.mode,
                "src_tok": res.src_tok,
                "out_tok": res.out_tok,
                "saved_tok": res.saved,
                "pct": round(res.pct, 2),
                "byte_ok": res.byte_ok and (unpacked.out == text if res.byte_ok else True),
                "sem_ok": res.sem_ok,
                "pack_ms": round(pack_ms, 2),
                "unpack_ms": round(unpack_ms, 3),
            }
        )

    return {"tokenizer": backend, "results": rows}


def _print_markdown(data: dict) -> None:
    print(f"Tokenizer backend: `{data['tokenizer']}`\n")
    print("| Workload | Mode | Input Tokens | Packed Tokens | Saved | Verified | Pack (ms) |")
    print("| --- | --- | ---: | ---: | ---: | --- | ---: |")
    for r in data["results"]:
        ver = "Byte SHA-256" if r["byte_ok"] else ("Meaning OK" if r["sem_ok"] else "Failed")
        print(
            f"| {r['workload']} | `{r['mode_used']}` | {r['src_tok']} | {r['out_tok']} "
            f"| {r['pct']:.2f}% ({r['saved_tok']}) | {ver} | {r['pack_ms']:.2f} |"
        )


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Zap compression & latency benchmarks.")
    parser.add_argument("--json", action="store_true", help="Emit JSON output.")
    parser.add_argument("--markdown", action="store_true", help="Emit Markdown table.")
    parser.add_argument("--iters", type=int, default=5, help="Iterations per workload.")
    args = parser.parse_args()

    data = run_benchmarks(iterations=max(1, args.iters))
    if args.json:
        print(json.dumps(data, indent=2))
    else:
        _print_markdown(data)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
